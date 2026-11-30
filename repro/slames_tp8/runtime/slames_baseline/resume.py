"""Validate and reuse completed QA records, then finish sensitivity collection."""

import json
import os
import shutil
import time
from pathlib import Path

from .calibrate import compact_sample
from .data import ROOT
from .execution_acceptance import worker_compare
from .io import sha256_file, write_json
from .rpc import call
from .verify import verify_sample


def link_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def run(llm, output, samples, source, allow_zero_mass=False):
    from vllm import SamplingParams

    from .route_diagnostic import allow_diagnostic
    from .search import search_and_evaluate

    source = Path(source)
    original = json.loads((source / "run.json").read_text())
    if original["dataset_sha256"] != sha256_file(ROOT / "data/calibration.jsonl"):
        raise ValueError("Cannot resume different calibration data")
    timings = json.loads((source / "timings.json").read_text())
    count = len(timings)
    if [row["sample_id"] for row in timings] != [
        s["sample_id"] for s in samples[:count]
    ]:
        raise ValueError("Completed QA records are not the frozen contiguous prefix")
    global_rows = json.loads((source / "global_summary.json").read_text())
    if len(global_rows) != 40 * count:
        raise ValueError("Source global sensitivity records are incomplete")
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    # Validate every reused baseline, rather than only the original first-eight
    # controls, against fresh independent forwards with all collectors inactive.
    controls = []
    for index, sample in enumerate(samples[:count]):
        sid = sample["sample_id"]
        write_json(
            output / "resume_status.json",
            {"phase": "checking_reused_baselines", "index": index, "total": count},
        )
        temporary = output / "resume_controls" / "temporary"
        llm.collective_rpc("slames_reference_arm", args=(str(temporary), sample))
        llm.generate(
            [{"prompt_token_ids": sample["full_token_ids"]}], sampling, use_tqdm=False
        )
        llm.collective_rpc("slames_reference_disable")
        changed = temporary / sid / "final_hidden.pt"
        baseline = source / "captures" / sid / "tp_00/final_hidden.pt"
        comparisons = call(
            llm,
            worker_compare,
            args=(
                str(baseline),
                str(changed),
                sample,
                str(output / "resume_controls" / f"{sid}.pt"),
            ),
        )
        if not all(row["hidden_bitwise_equal"] for row in comparisons):
            write_json(
                output / "resume_controls/failed.json",
                {"sample_id": sid, "comparison": comparisons},
            )
            raise ValueError(
                "A reused baseline differs from the independent native forward"
            )
        controls.append({"sample_id": sid, **comparisons[0]})
        changed.unlink()
    write_json(
        output / "resume_controls/summary.json",
        {"all_bitwise_equal": True, "comparisons": controls},
    )
    for sample in samples[:count]:
        sid = sample["sample_id"]
        table = source / "tables" / f"{sid}.pt"
        expected = json.loads((source / "tables" / f"{sid}.json").read_text())[
            "table_sha256"
        ]
        if sha256_file(table) != expected:
            raise ValueError(f"Source token table changed: {sid}")
        for path in (
            source / "tables" / f"{sid}.pt",
            source / "tables" / f"{sid}.json",
        ):
            link_file(path, output / path.relative_to(source))
        for path in (source / "global" / sid).glob("*"):
            if path.is_file():
                link_file(path, output / path.relative_to(source))
        for path in (source / "captures" / sid).rglob("*"):
            if path.is_file():
                link_file(path, output / path.relative_to(source))
    write_json(output / "global_summary.json", global_rows)
    write_json(output / "timings.json", timings)
    write_json(
        output / "resume_lineage.json",
        {
            "source": str(source),
            "reused_QA": count,
            "all_reused_baselines_bitwise_equal": True,
            "source_run_sha256": sha256_file(source / "run.json"),
            "diagnostic_allow_zero_mass": allow_zero_mass,
        },
    )
    call(llm, allow_diagnostic, args=(allow_zero_mass,))
    for index, sample in enumerate(samples[count:], start=count):
        sid = sample["sample_id"]
        start = time.monotonic()
        write_json(
            output / "resume_status.json",
            {"phase": "baseline_and_local", "index": index, "sample_id": sid},
        )
        # Fresh collector directories never reuse the failed request's KV state.
        llm.collective_rpc(
            "slames_calibration_arm",
            args=(sample, str(output / "local"), index == count),
        )
        write_json(output / "captures" / sid / "sample.json", sample)
        llm.generate(
            [{"prompt_token_ids": sample["full_token_ids"]}], sampling, use_tqdm=False
        )
        states = llm.collective_rpc("slames_calibration_status")
        if any(
            state["local_layers"] != list(range(40)) or state["replaying"]
            for state in states
        ):
            raise RuntimeError("Resumed local replays are incomplete")
        verify_sample(output / "captures", sample)
        local_done = time.monotonic()
        for layer in range(40):
            write_json(
                output / "resume_status.json",
                {
                    "phase": "global_perturbation",
                    "index": index,
                    "sample_id": sid,
                    "layer": layer,
                },
            )
            llm.collective_rpc("slames_calibration_mode", args=("global", layer))
            temporary = output / "temporary" / f"layer_{layer:02d}"
            llm.collective_rpc("slames_reference_arm", args=(str(temporary), sample))
            llm.generate(
                [{"prompt_token_ids": sample["full_token_ids"]}],
                sampling,
                use_tqdm=False,
            )
            states = llm.collective_rpc("slames_reference_disable")
            if any(s.get("finite") is False for s in states):
                raise ValueError("Non-finite resumed global perturbation")
            changed = temporary / sid / "final_hidden.pt"
            comparisons = llm.collective_rpc(
                "slames_calibration_kl",
                args=(
                    str(output / "captures" / sid / "tp_00/final_hidden.pt"),
                    str(changed),
                    sample,
                    str(output / "global" / sid / f"layer_{layer:02d}.pt"),
                ),
            )
            row = {"sample_id": sid, "layer": layer, **comparisons[0]}
            if row.get("minimum", 0) < -1e-5:
                raise ValueError("Materially negative resumed KL")
            global_rows.append(row)
            changed.unlink()
        llm.collective_rpc("slames_calibration_mode", args=("idle",))
        compact_sample(output, sample, keep_activations=index == count)
        timings.append(
            {
                "sample_id": sid,
                "index": index,
                "baseline_and_local_seconds": local_done - start,
                "global_and_compaction_seconds": time.monotonic() - local_done,
                "total_seconds": time.monotonic() - start,
            }
        )
        write_json(output / "timings.json", timings)
        write_json(output / "global_summary.json", global_rows)
    call(llm, allow_diagnostic, args=(False,))
    search_and_evaluate(llm, output, samples, continue_after=False)
    return {"samples": len(timings), "threshold_search": "complete"}
