"""Investigate a native zero-mass route without accepting it as calibration."""

from pathlib import Path

from .io import write_json
from .rpc import call


def allow_diagnostic(worker, enabled):
    import importlib

    from . import rpc

    importlib.reload(rpc)
    if enabled:
        from . import calibration_worker, policy

        # Controls execute between forwards. Refresh only this experiment's
        # route-count policy; native routing/operators and model values stay put.
        calibration_worker.skip_counts = importlib.reload(policy).skip_counts
    collector = getattr(worker.model_runner, "_slames_baseline", None)
    if collector is not None:
        collector.diagnostic_allow_zero_mass = enabled
    elif enabled:
        raise ValueError("Zero-route diagnostic capture requires a collector")
    return {"diagnostic_allow_zero_mass": enabled}


def inspect_routes(worker, directory):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import save_tensors

    rank = get_tensor_model_parallel_rank()
    anomalies = []
    for path in sorted(Path(directory).glob(f"*/tp_{rank:02d}/route_anomaly*.pt")):
        if path.stem.endswith("_gate_analysis"):
            continue
        payload = torch.load(path, weights_only=True)
        layer = payload["layer"]
        moe = next(
            m
            for m in worker.model_runner.model.modules()
            if type(m).__name__ == "DeepseekV41MoE" and m.layer_idx == layer
        )
        gate = moe.gate.weight.detach().float().cpu()
        arguments = payload["call_arguments"]
        inputs = arguments.get("hidden_states_fp32")
        if inputs is None:
            inputs = payload["baseline_input"].float()
        logits = torch.nn.functional.linear(inputs.float(), gate)
        selected_logits = logits.gather(1, payload["ids"].long())
        scores = torch.nn.functional.softplus(selected_logits).sqrt()
        naive_scores = (selected_logits.exp() + 1).log().sqrt()
        save_tensors(
            path.with_name(path.stem + "_gate_analysis.pt"),
            {
                "gate_weight": gate,
                "cpu_recomputed_logits": logits,
                "selected_logits": selected_logits,
                "cpu_sqrtsoftplus": scores,
                "cpu_exp_add_one_log_sqrt": naive_scores,
                "scope": "FP32 CPU diagnostic; not an operator replacement",
            },
        )
        anomalies.append(
            {
                "file": str(path),
                "layer": layer,
                "positions": payload["zero_mass_positions"].tolist(),
                "logit_min": float(logits.min()),
                "logit_max": float(logits.max()),
                "selected_logit_min": float(selected_logits.min()),
                "selected_logit_max": float(selected_logits.max()),
            }
        )
    return {"rank": rank, "anomalies": anomalies}


def run(llm, output, samples):
    from vllm import SamplingParams

    from .verify import verify_sample

    sample = samples[65]
    captures = output / "captures"
    call(llm, allow_diagnostic, args=(True,))
    records = []
    for name, mode in (
        ("native_a", "idle"),
        ("native_b", "idle"),
        ("local_replays", "capture"),
    ):
        current = dict(sample, sample_id=sample["sample_id"] + "_" + name)
        llm.collective_rpc("slames_calibration_mode", args=(mode,))
        if mode == "capture":
            llm.collective_rpc(
                "slames_calibration_arm",
                args=(current, str(output / "diagnostic_local"), True),
            )
        else:
            llm.collective_rpc("slames_baseline_arm", args=(current,))
        write_json(captures / current["sample_id"] / "sample.json", current)
        llm.generate(
            [{"prompt_token_ids": current["full_token_ids"]}],
            SamplingParams(temperature=0, seed=0, max_tokens=1),
            use_tqdm=False,
        )
        verify_sample(captures, current)
        reports = call(llm, inspect_routes, args=(str(captures),))
        records.append({"condition": name, "routes": reports})
        write_json(output / "route_diagnostic/summary.json", records)
    call(llm, allow_diagnostic, args=(False,))
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    return records
