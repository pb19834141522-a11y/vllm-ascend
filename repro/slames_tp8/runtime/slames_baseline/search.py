"""Token-matched proxy lookup, deterministic budget DP and native KL checks."""

import json
import time

import numpy as np
import torch

from .capture import save_tensors
from .data import ROOT
from .io import sha256_file, write_json
from .policy import route_order


def budget_candidates(costs, rates, target, units=10000, maximum=8):
    costs, rates = np.asarray(costs), np.asarray(rates)
    layers, choices = costs.shape
    shifts = np.rint(rates * units).astype(np.int32)
    values = np.full(units + 1, np.inf)
    values[0] = 0
    parents = np.full((layers, units + 1), -1, dtype=np.int16)
    for layer in range(layers):
        updated = np.full_like(values, np.inf)
        for choice in range(choices):
            shift = shifts[layer, choice]
            if shift > units:
                continue
            proposed = values[: units + 1 - shift] + costs[layer, choice]
            improve = proposed < updated[shift:]
            updated[shift:][improve] = proposed[improve]
            parents[layer, shift:][improve] = choice
        values = updated
    near, fallback = [], []
    for final in np.flatnonzero(np.isfinite(values)):
        state, selected = int(final), []
        for layer in reversed(range(layers)):
            choice = int(parents[layer, state])
            if choice < 0:
                raise RuntimeError("Broken budget DP backtrace")
            selected.append(choice)
            state -= int(shifts[layer, choice])
        selected.reverse()
        rate = sum(float(rates[layer, choice]) for layer, choice in enumerate(selected))
        item = {
            "indices": selected,
            "predicted_skip_rate": rate,
            "proxy_cost": float(values[final]),
            "budget_error": abs(rate - target),
        }
        fallback.append(item)
        if item["budget_error"] <= 0.005 + 1e-12:
            near.append(item)
    pool = (
        sorted(near, key=lambda r: (r["proxy_cost"], r["budget_error"], r["indices"]))
        if near
        else sorted(
            fallback, key=lambda r: (r["budget_error"], r["proxy_cost"], r["indices"])
        )
    )
    result, seen = [], set()
    for item in pool:
        identity = tuple(item["indices"])
        if identity in seen:
            continue
        seen.add(identity)
        result.append(item)
        if len(result) == maximum:
            break
    if not result:
        raise RuntimeError("No reachable budget configuration")
    return result


def build_lookup(output, samples):
    tables = [
        torch.load(output / "tables" / f"{sample['sample_id']}.pt", weights_only=True)
        for sample in samples
    ]
    weights = torch.cat([table["weights"] for table in tables], dim=1)
    delta = torch.cat([table["delta"] for table in tables], dim=1)
    n = weights.shape[1]
    prompt = torch.cat(
        [
            torch.arange(len(sample["full_token_ids"])) < sample["prompt_len"]
            for sample in samples
        ]
    )
    raw = json.loads((output / "global_summary.json").read_text())
    c_hat = torch.tensor(
        [
            sum(row["answer_sum"] for row in raw if row["layer"] == layer)
            / sum(row["answer_count"] for row in raw if row["layer"] == layer)
            for layer in range(40)
        ],
        dtype=torch.float64,
    )
    if (
        not torch.isfinite(c_hat).all()
        or (c_hat < -1e-7).any()
        or float(c_hat.sum()) <= 0
    ):
        raise ValueError("Invalid global KL sensitivity normalization")
    c = c_hat.clamp_min(0) / c_hat.clamp_min(0).sum()
    d = delta.double().mean(1)
    means = torch.empty(40, dtype=torch.float32)
    thresholds = torch.linspace(0, 1.01, 100, dtype=torch.float32)
    costs, rates = np.zeros((40, 100)), np.zeros((40, 100))
    lookup = []
    for layer in range(40):
        normalized, _, cumulative = route_order(weights[layer])
        means[layer] = normalized.max(-1).values.double().mean().float()
        counts = (cumulative[None, :, :] <= thresholds[:, None, None]).sum(-1)
        protect = normalized.max(-1).values > means[layer]
        counts = torch.where(protect[None, :], counts.clamp_max(5), counts)
        native_positive_mass = weights[layer].sum(-1) > 0
        counts = torch.where(native_positive_mass[None, :], counts, 0)
        selected = (
            delta[layer]
            .unsqueeze(0)
            .expand(100, -1, -1)
            .gather(2, counts.unsqueeze(-1))
            .squeeze(-1)
        )
        costs[layer] = (selected.double().mean(-1) * c[layer]).numpy()
        rates[layer] = counts.double().sum(-1).numpy() / (n * 40 * 6)
        quantiles = torch.quantile(selected, torch.tensor([0.5, 0.9, 0.99]), dim=1)
        lookup.append(
            {
                "layer": layer,
                "mu": float(means[layer]),
                "native_zero_mass_tokens": int((~native_positive_mass).sum()),
                "c_hat": float(c_hat[layer]),
                "c": float(c[layer]),
                "d": d[layer].tolist(),
                "S": (d[layer] * c[layer]).tolist(),
                "prompt_d": delta[layer, prompt].double().mean(0).tolist(),
                "answer_d": delta[layer, ~prompt].double().mean(0).tolist(),
                "thresholds": thresholds.tolist(),
                "proxy_costs": costs[layer].tolist(),
                "skip_rate_contributions": rates[layer].tolist(),
                "skip_histograms": torch.stack(
                    [(counts == q).sum(-1) for q in range(7)], -1
                ).tolist(),
                "matched_damage_quantiles_p50_p90_p99": quantiles.T.tolist(),
                "matched_damage_maximum": selected.max(-1).values.tolist(),
            }
        )
    save_tensors(
        output / "search" / "statistics.pt",
        {
            "c_hat": c_hat,
            "c": c,
            "d": d,
            "S": c[:, None] * d,
            "mu": means,
            "threshold_grid": thresholds,
        },
    )
    write_json(
        output / "search" / "lookup.json",
        {
            "input_tokens_per_layer": n,
            "layers": lookup,
            "cost_scope": "token-matched mean local proxy; not end-to-end KL",
            "q0_reference": 0,
            "top1_protection": "strict Top1 > FP32 mu; stable original-slot ties",
            "weight_policy": "native weights; no retained-weight renormalization",
            "zero_native_mass_policy": (
                "retain all six; normalized Top1 recorded as zero"
            ),
        },
    )
    return costs, rates, thresholds, means


def search_and_evaluate(llm, output, samples, continue_after=True):
    from vllm import SamplingParams

    write_json(
        output / "status.json", {"phase": "building_lookup", "samples": len(samples)}
    )
    costs, rates, grid, means = build_lookup(output, samples)
    candidates = []
    for target in (0.25, 0.50, 0.75):
        for candidate in budget_candidates(costs, rates, target):
            candidate.update(
                target=target,
                thresholds=[float(grid[j]) for j in candidate["indices"]],
                candidate_id=len(candidates),
            )
            candidates.append(candidate)
    write_json(output / "search" / "candidates.json", candidates)
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
    evaluated = []
    for candidate in candidates:
        start = time.monotonic()
        cid = candidate["candidate_id"]
        directory = output / "candidates" / f"candidate_{cid:02d}"
        summaries, histogram = [], np.zeros((40, 7), dtype=np.int64)
        for index, sample in enumerate(samples):
            sid = sample["sample_id"]
            write_json(
                output / "status.json",
                {
                    "phase": "candidate_evaluation",
                    "candidate": cid,
                    "candidates": len(candidates),
                    "sample_index": index,
                    "sample_id": sid,
                },
            )
            llm.collective_rpc(
                "slames_calibration_policy",
                args=(sample, candidate["thresholds"], means.tolist()),
            )
            temporary = directory / "temporary"
            llm.collective_rpc("slames_reference_arm", args=(str(temporary), sample))
            llm.generate(
                [{"prompt_token_ids": sample["full_token_ids"]}],
                sampling,
                use_tqdm=False,
            )
            states = llm.collective_rpc("slames_reference_disable")
            if any(row.get("finite") is False for row in states):
                raise RuntimeError("Non-finite candidate representation")
            counts = llm.collective_rpc("slames_calibration_policy_statistics")
            histogram += np.asarray(counts).sum(0)
            hidden = temporary / sid / "final_hidden.pt"
            comparisons = llm.collective_rpc(
                "slames_calibration_kl",
                args=(
                    str(output / "captures" / sid / "tp_00/final_hidden.pt"),
                    str(hidden),
                    sample,
                    str(directory / "kl" / f"{sid}.pt"),
                ),
            )
            summaries.append({"sample_id": sid, **comparisons[0]})
            hidden.unlink()
        denominators = histogram.sum(-1)
        expected = sum(len(s["full_token_ids"]) for s in samples)
        if not np.all(denominators == expected):
            raise RuntimeError(
                "Candidate actual routing counts miss or duplicate tokens"
            )
        actual = float((histogram * np.arange(7)).sum() / (histogram.sum() * 6))
        result = {
            **candidate,
            "actual_skip_rate": actual,
            "actual_budget_error": abs(actual - candidate["target"]),
            "answer_kl_mean": sum(s["answer_sum"] for s in summaries)
            / sum(s["answer_count"] for s in summaries),
            "skip_histogram_per_layer": histogram.tolist(),
            "seconds": time.monotonic() - start,
        }
        write_json(directory / "summary.json", result)
        write_json(directory / "qa_statistics.json", summaries)
        evaluated.append(result)
        write_json(output / "search" / "evaluated.json", evaluated)
        print(
            json.dumps(
                {
                    key: result[key]
                    for key in (
                        "candidate_id",
                        "target",
                        "actual_skip_rate",
                        "answer_kl_mean",
                        "seconds",
                    )
                }
            ),
            flush=True,
        )
    selected = []
    for target in (0.25, 0.50, 0.75):
        matching = [row for row in evaluated if row["target"] == target]
        feasible = [row for row in matching if row["actual_budget_error"] <= 0.01]
        chosen = (
            min(
                feasible,
                key=lambda row: (
                    row["answer_kl_mean"],
                    row["actual_budget_error"],
                    row["candidate_id"],
                ),
            )
            if feasible
            else min(
                matching,
                key=lambda row: (
                    row["actual_budget_error"],
                    row["answer_kl_mean"],
                    row["candidate_id"],
                ),
            )
        )
        artifact = {
            "schema_version": 1,
            "model": json.loads((ROOT / "data/manifest.json").read_text()),
            "model_weight_inventory_sha256": sha256_file(
                ROOT / "provenance/weight_inventory.json"
            ),
            "calibration_data_sha256": sha256_file(ROOT / "data/calibration.jsonl"),
            "layers": list(range(40)),
            "num_experts": 384,
            "top_k": 6,
            "target_skip_rate": target,
            "actual_calibration_skip_rate": chosen["actual_skip_rate"],
            "budget_hit": bool(feasible),
            "thresholds": chosen["thresholds"],
            "layer_means": means.tolist(),
            "candidate_id": chosen["candidate_id"],
            "answer_kl_mean": chosen["answer_kl_mean"],
            "routing_rule": (
                "stable ascending cumulative FP32 mass <= tau; "
                "protect last ordered Top1 iff Top1 > mu; no renormalization"
            ),
            "acceptance": (
                "numerical reference calibration; "
                "production and free-generation acceptance pending"
            ),
            "full_prefill_incremental_check": "pending",
            "zero_native_mass_policy": (
                "retain all six; normalized Top1 recorded as zero"
            ),
        }
        write_json(
            output / "thresholds" / f"skip_{int(target * 100):02d}.json", artifact
        )
        selected.append(
            {
                "target": target,
                "candidate_id": chosen["candidate_id"],
                "actual_skip_rate": chosen["actual_skip_rate"],
                "answer_kl_mean": chosen["answer_kl_mean"],
                "budget_hit": bool(feasible),
            }
        )
    write_json(output / "search" / "selected.json", selected)
    write_json(
        output / "status.json",
        {
            "phase": "calibration_and_search_complete",
            "samples": len(samples),
            "selected": selected,
            "formal_acceptance": "pending execution and production checks",
            "independent_validation_used": False,
        },
    )
    # An explicit per-run request can keep this model available for the next
    # acceptance checks. It does not change calibration or candidate selection.
    from .continuation import continue_if_requested

    if continue_after:
        continue_if_requested(llm, output, samples)
