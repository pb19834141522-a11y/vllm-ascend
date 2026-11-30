"""Localize complete-prefill versus prompt-prefill numeric differences."""

import torch

from .io import write_json
from .route_diagnostic import allow_diagnostic
from .rpc import call
from .verify import verify_sample


def merge(directory, layer, length):
    collected = {}
    for rank in range(8):
        item = torch.load(
            directory / f"tp_{rank:02d}/layer_{layer:02d}.pt", weights_only=True
        )
        mapping = item["mapping"]
        keep = mapping["valid"] & (mapping["positions"] < length)
        positions = mapping["positions"][keep]
        values = {
            "x": item["x"],
            "y": item["y"],
            "router_input": item["call_arguments"]["hidden_states_fp32"],
        }
        route = item["routes"]
        route_keep = route["mapping"]["valid"] & (
            route["mapping"]["positions"] < length
        )
        route_positions = route["mapping"]["positions"][route_keep]
        for name, tensor in values.items():
            if name not in collected:
                collected[name] = torch.empty(
                    (length, *tensor.shape[1:]), dtype=tensor.dtype
                )
            collected[name][positions] = tensor[keep]
        for name, tensor in (("ids", route["ids"]), ("weights", route["weights_fp32"])):
            if name not in collected:
                collected[name] = torch.empty(
                    (length, *tensor.shape[1:]), dtype=tensor.dtype
                )
            collected[name][route_positions] = tensor[route_keep]
    return collected


def distance(a, b):
    same = torch.equal(a, b)
    af, bf = a.float(), b.float()
    rows = (a != b).reshape(len(a), -1).any(-1)
    return {
        "bitwise_equal": same,
        "different_rows": int(rows.sum()),
        "first_different_position": int(rows.nonzero()[0]) if rows.any() else None,
        "nrmse": float((af - bf).norm() / af.norm().clamp_min(1e-30)),
        "max_abs": float((af - bf).abs().max()),
    }


def run(llm, output, samples):
    from vllm import SamplingParams

    call(llm, allow_diagnostic, args=(True,))
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    reports = []
    for original in samples[:2]:
        p = original["prompt_len"]
        sample = dict(
            original,
            sample_id=original["sample_id"] + "_prompt_only_diagnostic",
            full_token_ids=original["prompt_token_ids"],
            prompt_len=p - 1,
            answer_prediction_positions=[p - 2],
            prompt_prediction_positions=list(range(p - 2)),
            valid_positions=list(range(p)),
            num_tokens=p,
        )
        llm.collective_rpc("slames_baseline_arm", args=(sample,))
        llm.generate(
            [{"prompt_token_ids": sample["full_token_ids"]}],
            SamplingParams(temperature=0, seed=0, max_tokens=1),
            use_tqdm=False,
        )
        verify_sample(output / "captures", sample)
        full = output / "captures" / original["sample_id"]
        prompt = output / "captures" / sample["sample_id"]
        layers = []
        for layer in range(40):
            a, b = merge(full, layer, p), merge(prompt, layer, p)
            layers.append(
                {"layer": layer, **{key: distance(a[key], b[key]) for key in a}}
            )
        prompt_hidden = torch.load(prompt / "tp_00/final_hidden.pt", weights_only=True)[
            "hidden"
        ]
        incremental = torch.load(
            output
            / "execution_acceptance/baseline"
            / original["sample_id"]
            / "incremental.pt",
            weights_only=True,
        )["hidden"][:p]
        result = {
            "sample_id": original["sample_id"],
            "prompt_tokens": p,
            "full_tokens": original["num_tokens"],
            "prompt_only_vs_incremental_initial_prompt": distance(
                prompt_hidden, incremental
            ),
            "layers": layers,
            "diagnostic_metadata": (
                "Prompt-only collector boundary is synthetic; "
                "excluded from calibration/search"
            ),
        }
        reports.append(result)
        write_json(
            output / "prefix_diagnostic" / f"{original['sample_id']}.json", result
        )
    call(llm, allow_diagnostic, args=(False,))
    write_json(output / "prefix_diagnostic/summary.json", reports)
    return [
        {
            "sample_id": r["sample_id"],
            "first_layer": next(
                (
                    layer
                    for layer in r["layers"]
                    if not all(
                        layer[key]["bitwise_equal"]
                        for key in ("x", "y", "router_input", "ids", "weights")
                    )
                ),
                None,
            ),
            "prompt_only_vs_incremental_initial_prompt": r[
                "prompt_only_vs_incremental_initial_prompt"
            ],
        }
        for r in reports
    ]
