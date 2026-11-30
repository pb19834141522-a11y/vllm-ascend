"""Verify a new resident session against the frozen calibration baselines."""

from .execution_acceptance import worker_compare
from .io import write_json
from .rpc import call


def run(llm, output, samples, label):
    from vllm import SamplingParams

    directory = output / "resident_controls" / label
    reports = []
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    for sample in samples[:8]:
        sid = sample["sample_id"]
        llm.collective_rpc(
            "slames_reference_arm", args=(str(directory / "temporary"), sample)
        )
        llm.generate(
            [{"prompt_token_ids": sample["full_token_ids"]}],
            SamplingParams(temperature=0, seed=0, max_tokens=1),
            use_tqdm=False,
        )
        llm.collective_rpc("slames_reference_disable")
        changed = directory / "temporary" / sid / "final_hidden.pt"
        compared = call(
            llm,
            worker_compare,
            args=(
                str(output / "captures" / sid / "tp_00/final_hidden.pt"),
                str(changed),
                sample,
                str(directory / f"{sid}.pt"),
            ),
        )
        reports.append({"sample_id": sid, **compared[0]})
        write_json(directory / "summary.json", reports)
        if not all(row["hidden_bitwise_equal"] for row in compared):
            raise ValueError("New session changed the frozen native model baseline")
    return {"samples": len(reports), "all_final_hidden_bitwise_equal": True}
