"""Compare full prefill with one-token teacher forcing using real cached decode."""

import json
from pathlib import Path

from .io import write_json
from .rpc import call


def worker_arm(worker, sample, output):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import cpu_copy

    runner = worker.model_runner
    if hasattr(runner, "_slames_incremental"):
        raise RuntimeError("Incremental check already armed")
    if runner.speculator is not None:
        raise ValueError("Incremental acceptance requires ordinary eager generation")
    state = {
        "sample": sample,
        "output": output,
        "rank": get_tensor_model_parallel_rank(),
        "chunks": [],
        "sample_calls": 0,
        "original_prepare": runner.prepare_inputs,
        "original_sample": runner.sample,
        "had_prepare": "prepare_inputs" in vars(runner),
        "had_sample": "sample" in vars(runner),
    }
    answer = sample["full_token_ids"][sample["prompt_len"] :]

    def prepare(*args, **kwargs):
        batch = state["original_prepare"](*args, **kwargs)
        if batch.num_reqs != 1:
            raise ValueError("Teacher-forcing acceptance expects one real request")
        state["batch"] = batch
        return batch

    def capture(hidden, batch):
        n = batch.num_tokens
        if not isinstance(hidden, torch.Tensor) or len(hidden) < n:
            raise ValueError("Unexpected incremental final hidden layout")
        if state["rank"] == 0:
            state["chunks"].append(
                (
                    cpu_copy(batch.positions[:n]),
                    cpu_copy(batch.input_ids[:n]),
                    cpu_copy(hidden[:n]),
                )
            )

    def sample_tokens(hidden, batch, grammar):
        # Sampling runs outside model graphs, so this also observes genuine
        # graph-replay outputs rather than only their capture-time tensors.
        capture(hidden, batch)
        result, num_sampled, num_rejected = state["original_sample"](
            hidden, batch, grammar
        )
        index = state["sample_calls"]
        # The final continuation token is discarded. It is never evaluated as
        # model input; the preceding step evaluates the gold EOS itself.
        forced = answer[index] if index < len(answer) else 0
        result.sampled_token_ids.fill_(forced)
        state["sample_calls"] += 1
        return result, num_sampled, num_rejected

    runner.prepare_inputs = prepare
    runner.sample = sample_tokens
    runner._slames_incremental = state
    return {"armed": True, "rank": state["rank"]}


def worker_finish(worker):
    import torch

    from .capture import save_tensors

    runner = worker.model_runner
    state = runner._slames_incremental
    for name in ("prepare_inputs", "sample"):
        if state[f"had_{'prepare' if name == 'prepare_inputs' else 'sample'}"]:
            setattr(
                runner,
                name,
                state[
                    f"original_{'prepare' if name == 'prepare_inputs' else 'sample'}"
                ],
            )
        else:
            delattr(runner, name)
    del runner._slames_incremental
    sample = state["sample"]
    n = len(sample["full_token_ids"])
    expected_calls = n - sample["prompt_len"] + 1
    if state["sample_calls"] != expected_calls:
        raise ValueError("Teacher-forcing steps do not cover the complete answer")
    result = {"rank": state["rank"], "sample_calls": state["sample_calls"]}
    if state["rank"] == 0:
        positions = torch.cat([chunk[0] for chunk in state["chunks"]])
        ids = torch.cat([chunk[1] for chunk in state["chunks"]])
        hidden = torch.cat([chunk[2] for chunk in state["chunks"]])
        order = positions.argsort(stable=True)
        positions, ids, hidden = positions[order], ids[order], hidden[order]
        if positions.tolist() != list(range(n)):
            raise ValueError("Incremental positions are missing or duplicated")
        if ids.tolist() != sample["full_token_ids"]:
            raise ValueError("Incremental input IDs differ from Prompt+gold answer")
        if not torch.isfinite(hidden).all():
            raise ValueError("Non-finite incremental final representation")
        save_tensors(
            Path(state["output"]),
            {
                "hidden": hidden,
                "full_token_ids": ids,
                "positions": positions,
                "execution": (
                    "one prompt prefill followed by one gold token "
                    "per cached decode step"
                ),
            },
        )
        result.update(tokens=n, finite=True, exact_token_alignment=True)
    return result


def worker_compare(worker, baseline, incremental, sample, output):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import save_tensors, tiled_kl

    a = torch.load(baseline, weights_only=True)["hidden"]
    b = torch.load(incremental, weights_only=True)["hidden"]
    af, bf = a.float(), b.float()
    delta = af - bf
    nrmse = float(delta.norm() / af.norm())
    cosine = 1 - torch.nn.functional.cosine_similarity(af, bf, dim=-1).clamp(-1, 1)
    result = {
        "hidden_bitwise_equal": bool(torch.equal(a, b)),
        "nrmse": nrmse,
        "mean_cosine_distance": float(cosine.mean()),
        "max_cosine_distance": float(cosine.max()),
        "technical_tolerance_passed": nrmse <= 0.005 and float(cosine.mean()) <= 1e-5,
        "prediction_distribution": "original LM head, FP32 log_softmax, temperature 1",
    }
    with torch.inference_mode():
        kl = tiled_kl(
            a.to(worker.model_runner.device),
            b.to(worker.model_runner.device),
            list(range(len(a) - 1)),
            worker.model_runner.model.compute_logits,
        )
    if kl is not None:
        result["answer_kl_mean"] = float(
            kl[sample["answer_prediction_positions"]].mean()
        )
        result["prompt_kl_mean"] = float(
            kl[sample["prompt_prediction_positions"]].mean()
        )
        if get_tensor_model_parallel_rank() == 0:
            save_tensors(Path(output), {"cosine_distance": cosine, "kl": kl})
    return result


def run(llm, output, samples):
    from vllm import SamplingParams

    directory = output / "execution_acceptance"
    artifact = json.loads((output / "thresholds/skip_50.json").read_text())
    reports = []
    for policy in ("baseline", "threshold_50"):
        for sample in samples[:2]:
            sid = sample["sample_id"]
            result_dir = directory / policy / sid
            result_dir.mkdir(parents=True, exist_ok=False)
            if policy == "baseline":
                llm.collective_rpc("slames_calibration_mode", args=("idle",))
                baseline = output / "captures" / sid / "tp_00/final_hidden.pt"
            else:
                llm.collective_rpc(
                    "slames_calibration_policy",
                    args=(sample, artifact["thresholds"], artifact["layer_means"]),
                )
                llm.collective_rpc(
                    "slames_reference_arm", args=(str(result_dir / "full"), sample)
                )
                llm.generate(
                    [{"prompt_token_ids": sample["full_token_ids"]}],
                    SamplingParams(temperature=0, seed=0, max_tokens=1),
                    use_tqdm=False,
                )
                llm.collective_rpc("slames_reference_disable")
                baseline = result_dir / "full" / sid / "final_hidden.pt"
            incremental = result_dir / "incremental.pt"
            call(llm, worker_arm, args=(sample, str(incremental)))
            try:
                p = sample["prompt_len"]
                answer = sample["full_token_ids"][p:]
                outputs = llm.generate(
                    [{"prompt_token_ids": sample["full_token_ids"][:p]}],
                    SamplingParams(
                        temperature=0,
                        seed=0,
                        max_tokens=len(answer) + 1,
                        ignore_eos=True,
                    ),
                    use_tqdm=False,
                )
                if list(outputs[0].outputs[0].token_ids)[:-1] != answer:
                    raise ValueError(
                        "Generated teacher-forcing trajectory differs from gold"
                    )
            finally:
                states = call(llm, worker_finish)
            compared = call(
                llm,
                worker_compare,
                args=(
                    str(baseline),
                    str(incremental),
                    sample,
                    str(result_dir / "distances.pt"),
                ),
            )
            record = {
                "policy": policy,
                "sample_id": sid,
                "capture": states,
                "comparison": compared[0],
            }
            reports.append(record)
            write_json(result_dir / "summary.json", record)
            write_json(directory / "summary.json", {"comparisons": reports})
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    passed = all(row["comparison"]["technical_tolerance_passed"] for row in reports)
    result = {
        "comparisons": reports,
        "technical_tolerance_passed": passed,
        "scope": (
            "cached incremental teacher forcing against complete prefill; "
            "numerical reference route masking"
        ),
        "production_bucket_phase_and_graphs": "pending",
    }
    write_json(directory / "summary.json", result)
    return result
