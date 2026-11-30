"""Verify logical-position stage masks during cached teacher forcing."""

import json

import numpy as np

from .execution_acceptance import worker_arm, worker_compare
from .execution_acceptance import worker_finish as finish_incremental
from .io import write_json
from .online_acceptance import worker_finish as finish_online
from .online_acceptance import worker_setup, worker_status
from .rpc import call


def run(llm, output, samples):
    from vllm import SamplingParams

    online = json.loads((output / "online_acceptance/summary.json").read_text())
    if not online.get("reference_and_bucket_eager_passed"):
        raise ValueError("Reserved-bucket acceptance must pass before stage checks")
    directory = output / "phase_acceptance"
    reports = []
    thresholds = str(output / "thresholds/skip_50.json")
    for phase in ("prefill", "decode", "both"):
        for sample in samples[:8]:
            sid, p = sample["sample_id"], sample["prompt_len"]
            answer = sample["full_token_ids"][p:]
            states = {}
            for mode in ("reference", "bucket"):
                target = directory / phase / sid / mode
                target.mkdir(parents=True, exist_ok=False)
                hidden = target / "incremental.pt"
                llm.collective_rpc("slames_calibration_mode", args=("idle",))
                call(llm, worker_setup, args=(thresholds, phase, mode, None, None))
                call(llm, worker_arm, args=(sample, str(hidden)))
                generated = llm.generate(
                    [{"prompt_token_ids": sample["prompt_token_ids"]}],
                    SamplingParams(
                        temperature=0,
                        seed=0,
                        max_tokens=len(answer) + 1,
                        ignore_eos=True,
                    ),
                    use_tqdm=False,
                )
                captured = call(llm, finish_incremental)
                statistics = call(llm, worker_status)
                call(llm, finish_online)
                if list(generated[0].outputs[0].token_ids)[:-1] != answer:
                    raise ValueError("Stage check deviated from the gold trajectory")
                histogram = np.asarray([s["histogram"] for s in statistics]).sum(0)
                if any(s["bad_routes"] for s in statistics):
                    raise ValueError("Non-finite or negative native route weights")
                expected = np.asarray([p, len(answer)])
                if not np.all(histogram.sum(-1) == expected[None, :]):
                    raise ValueError(
                        "Stage histograms miss or duplicate logical input positions"
                    )
                if phase == "prefill" and histogram[:, 1, 1:].sum():
                    raise ValueError(
                        "Prefill-only pruning touched a generated position"
                    )
                if phase == "decode" and histogram[:, 0, 1:].sum():
                    raise ValueError("Decode-only pruning touched a prompt position")
                if phase in ("prefill", "both") and not histogram[:, 0, 1:].sum():
                    raise ValueError("No intended prefill routes were pruned")
                if phase in ("decode", "both") and not histogram[:, 1, 1:].sum():
                    raise ValueError("No intended decode routes were pruned")
                states[mode] = {"histogram": histogram.tolist(), "capture": captured}
                write_json(target / "statistics.json", states[mode])
            compared = call(
                llm,
                worker_compare,
                args=(
                    str(directory / phase / sid / "reference/incremental.pt"),
                    str(directory / phase / sid / "bucket/incremental.pt"),
                    sample,
                    str(directory / phase / sid / "distances.pt"),
                ),
            )
            record = {
                "phase": phase,
                "sample_id": sid,
                "comparison": compared[0],
                "states": states,
            }
            reports.append(record)
            write_json(directory / "summary.json", {"samples": reports})
            if not all(c["technical_tolerance_passed"] for c in compared):
                raise ValueError("Stage-controlled bucket and reference paths differ")
    result = {
        "samples": reports,
        "logical_position_phase_control_passed": True,
        "reference_and_bucket_incremental_passed": True,
        "padding_excluded": True,
        "graph_and_speculative_checks": "pending",
    }
    write_json(directory / "summary.json", result)
    return {key: value for key, value in result.items() if key != "samples"}


def run_mixed(llm, output, samples):
    """Exercise different prompt boundaries in one real scheduler batch."""
    from vllm import SamplingParams

    reports = []
    for phase in ("prefill", "decode", "both"):
        call(
            llm,
            worker_setup,
            args=(str(output / "thresholds/skip_50.json"), phase, "bucket", None, None),
        )
        try:
            generated = llm.generate(
                [{"prompt_token_ids": s["prompt_token_ids"]} for s in samples[:2]],
                SamplingParams(temperature=0, seed=0, max_tokens=8, ignore_eos=True),
                use_tqdm=False,
            )
            states = call(llm, worker_status)
        finally:
            call(llm, finish_online)
        histogram = np.asarray([s["histogram"] for s in states]).sum(0)
        expected = [sum(s["prompt_len"] for s in samples[:2]), 2 * 7]
        if not np.all(histogram.sum(-1) == np.asarray(expected)[None, :]):
            raise ValueError("Mixed-batch logical positions were missed or duplicated")
        if any(s["bad_routes"] for s in states):
            raise ValueError("Invalid mixed-batch native routes")
        if phase == "prefill" and histogram[:, 1, 1:].sum():
            raise ValueError("Mixed-batch prefill mask touched decode")
        if phase == "decode" and histogram[:, 0, 1:].sum():
            raise ValueError("Mixed-batch decode mask touched prefill")
        if len(generated) != 2 or any(
            len(g.outputs[0].token_ids) != 8 for g in generated
        ):
            raise ValueError("Mixed-batch check did not finish its fixed workload")
        reports.append(
            {"phase": phase, "histogram": histogram.tolist(), "expected": expected}
        )
    write_json(
        output / "phase_acceptance/mixed_batch.json",
        {"passed": True, "conditions": reports},
    )
    return {"mixed_batch_phase_control_passed": True}
