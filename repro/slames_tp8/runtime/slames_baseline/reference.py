"""Small reference capture with all per-layer baseline hooks disabled."""

from pathlib import Path

import torch

from .capture import cpu_copy, save_tensors, tiled_kl
from .io import write_json


def arm_reference(runner, output, sample, rank):
    if sample is None and isinstance(output, dict):
        if output.get("rpc") != "slames_experiment_v1":
            raise ValueError("Unknown reference control envelope")
        from .rpc import execute

        return execute(runner, output)
    previous = getattr(runner, "_slames_reference", None)
    if previous is not None:
        previous["handle"].remove()
    directory = Path(output) / sample["sample_id"]
    state = {"calls": 0, "rank": rank, "sample_id": sample["sample_id"], "finite": None}

    def capture(module, args, kwargs, result):
        state["calls"] += 1
        if state["calls"] != 1:
            raise RuntimeError("Reference capture expected one fresh full prefill")
        hidden = result[0] if isinstance(result, tuple) else result
        n = len(sample["full_token_ids"])
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2 or len(hidden) < n:
            raise ValueError("Unexpected final reference representation")
        if rank == 0:
            saved_hidden = cpu_copy(hidden[:n])
            invalid = ~torch.isfinite(saved_hidden).all(-1)
            state["finite"] = not bool(invalid.any())
            state["nonfinite_positions"] = invalid.nonzero().flatten().tolist()
            save_tensors(
                directory / "final_hidden.pt",
                {
                    "hidden": saved_hidden,
                    "full_token_ids": torch.tensor(sample["full_token_ids"]),
                    "boundary": "root model forward output; per-layer hooks disabled",
                },
            )

    state["handle"] = runner.model.register_forward_hook(capture, with_kwargs=True)
    runner._slames_reference = state
    return {key: value for key, value in state.items() if key != "handle"}


def disable_reference(runner):
    state = runner._slames_reference
    state["handle"].remove()
    runner._slames_reference = None
    if state["calls"] != 1:
        raise RuntimeError("Reference hook did not execute exactly once")
    return {key: value for key, value in state.items() if key != "handle"}


def compare_reference(runner, reference, captured, sample, rank):
    reference = Path(reference) / sample["sample_id"] / "final_hidden.pt"
    captured = Path(captured) / sample["sample_id"]
    bare = torch.load(reference, weights_only=True)
    baseline = torch.load(captured / "tp_00/final_hidden.pt", weights_only=True)
    if bare["full_token_ids"].tolist() != sample["full_token_ids"]:
        raise ValueError("Reference and capture QA tokens differ")
    a, b = bare["hidden"], baseline["hidden"]
    equal = torch.equal(a, b)
    af, bf = a.float(), b.float()
    nrmse = float(torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(af))
    cosine = (
        torch.zeros(len(a))
        if equal
        else 1 - torch.nn.functional.cosine_similarity(af, bf)
    )
    result = {
        "sample_id": sample["sample_id"],
        "hidden_bitwise_equal": equal,
        "nrmse": nrmse,
        "mean_cosine_distance": float(cosine.mean()),
        "max_cosine_distance": float(cosine.max()),
        "technical_tolerance_passed": nrmse <= 0.005 and float(cosine.mean()) <= 1e-5,
    }
    with torch.inference_mode():
        kl = tiled_kl(
            a.to(runner.device),
            b.to(runner.device),
            sample["answer_prediction_positions"],
            runner.model.compute_logits,
        )
    if kl is not None:
        result.update(
            {"answer_kl_mean": float(kl.mean()), "answer_kl_max": float(kl.max())}
        )
        if rank == 0:
            save_tensors(
                captured / "reference_answer_kl.pt",
                {
                    "positions": torch.tensor(sample["answer_prediction_positions"]),
                    "kl": kl,
                    "direction": "reference || captured",
                },
            )
    if rank == 0:
        write_json(captured / "reference_comparison.json", result)
    return result
