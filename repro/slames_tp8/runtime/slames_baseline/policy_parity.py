"""Compare frozen-threshold decisions on identical CPU and NPU route weights."""

import json
from pathlib import Path

from .io import write_json
from .rpc import call


def worker_check(worker, output, sample_ids):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    from .policy import skip_counts

    rank = get_tensor_model_parallel_rank()
    if rank != 0:
        return {"rank": rank, "scope": "pure policy requires no TP collectives"}
    output = Path(output)
    artifacts = [
        json.loads((output / "thresholds" / f"skip_{target}.json").read_text())
        for target in (25, 50, 75)
    ]
    checked, mismatches = 0, []
    for sid in sample_ids:
        table = torch.load(output / "tables" / f"{sid}.pt", weights_only=True)
        weights = table["weights"]
        for layer in range(40):
            device_weights = weights[layer].to(worker.model_runner.device)
            for artifact in artifacts:
                threshold = artifact["thresholds"][layer]
                mean = artifact["layer_means"][layer]
                cpu = skip_counts(weights[layer], threshold, mean)
                device = skip_counts(device_weights, threshold, mean).cpu()
                different = (cpu != device).nonzero().flatten()
                checked += len(cpu)
                if different.numel():
                    mismatches.append(
                        {
                            "sample_id": sid,
                            "layer": layer,
                            "target": artifact["target_skip_rate"],
                            "positions": different.tolist(),
                            "cpu_counts": cpu[different].tolist(),
                            "npu_counts": device[different].tolist(),
                        }
                    )
    result = {
        "checked_token_layer_threshold_decisions": checked,
        "mismatches": mismatches,
        "passed": not mismatches,
    }
    write_json(output / "policy_parity/summary.json", result)
    return result


def run(llm, output, samples):
    reports = call(
        llm, worker_check, args=(str(output), [s["sample_id"] for s in samples])
    )
    if not reports[0]["passed"]:
        raise ValueError("CPU and NPU threshold decisions differ; see policy_parity")
    return reports[0]
