"""Remeasure the interrupted wave with the same resident model and workers."""

import json
import runpy
import shutil
import statistics
import time

from .data import ROOT
from .io import write_json


def summarize(rows):
    expected = {
        f"{arm}/wave_{number:02d}"
        for arm in ("disabled", "skip50")
        for number in range(1, 11)
    }
    if len(rows) != 20 or {row["name"] for row in rows} != expected:
        raise ValueError("Exactly ten distinct waves per condition are required")
    result = {}
    for arm in ("disabled", "skip50"):
        selected = [row for row in rows if row["name"].startswith(arm + "/")]
        total_rows = sum(row["routing"].get("token_layer_rows", 0) for row in selected)
        skipped = sum(row["routing"].get("skipped_assignments", 0) for row in selected)
        wall = sum(row["wall_seconds"] for row in selected)
        output_tokens = sum(row["requests"] * row["output_length"] for row in selected)
        result[arm] = {
            "waves": 10,
            "mean_plateau_tokens_per_second": statistics.mean(
                row["plateau_tokens_per_second"] for row in selected
            ),
            "stdev_plateau_tokens_per_second": statistics.stdev(
                row["plateau_tokens_per_second"] for row in selected
            ),
            "mean_wall_tokens_per_second": statistics.mean(
                row["output_tokens_per_second"] for row in selected
            ),
            "aggregate_wall_tokens_per_second": output_tokens / wall,
            "total_wall_seconds": wall,
            "total_output_tokens": output_tokens,
            "avg_routed_experts": 6 - skipped / total_rows if total_rows else 6.0,
        }
    for key, field in (
        ("plateau_speed_ratio", "mean_plateau_tokens_per_second"),
        ("end_to_end_speed_ratio", "aggregate_wall_tokens_per_second"),
    ):
        result[key] = result["skip50"][field] / result["disabled"][field]
    return result


def run(llm, output, samples):
    from .matched_profile import worker_control
    from .rpc import call

    requirement = json.loads((output / "remeasurement_required.json").read_text())
    arm, number = requirement["arm"], requirement["wave"]
    name = f"{arm}/wave_{number:02d}"
    active = arm == "skip50"
    reports = llm.collective_rpc("slames_online_report", args=(True,))
    if any(row["active"] != active for row in reports):
        call(llm, worker_control, args=("switch", {"active": active}))
    driver = runpy.run_path(str(ROOT / "scripts/run_matched_sharegpt.py"))
    manifest = json.loads((output / "sample_manifest.json").read_text())
    prompts = [
        {"prompt_token_ids": llm.get_tokenizer().encode(row["prompt"])}
        for row in manifest[(number - 1) * 32 : number * 32]
    ]
    write_json(
        output / "status.json",
        {"phase": "remeasuring_paused_wave", "arm": arm, "wave": number},
    )
    driver["wave"](llm, output, "pause_recovery_warmup", prompts, 256, active)
    archive = output / f"attempts/paused_wave_{int(time.time())}"
    archive.mkdir(parents=True)
    shutil.move(str(output / name), str(archive / "interrupted_wave"))
    for filename in ("waves.json", "summary.json"):
        shutil.copy2(output / filename, archive / filename)
    replacement = driver["wave"](llm, output, name, prompts, 2048, active)
    rows = json.loads((output / "waves.json").read_text())
    if sum(row["name"] == name for row in rows) != 1:
        raise ValueError("Interrupted wave must occur exactly once")
    rows = [replacement if row["name"] == name else row for row in rows]
    summary = summarize(rows)
    write_json(output / "waves.json", rows)
    write_json(output / "summary.json", summary)
    write_json(
        output / "paused_wave_repair_complete.json",
        {"wave": name, "discarded": str(archive), "same_resident_model": True},
    )
    write_json(
        output / "status.json",
        {"phase": "measurement_and_profiles_complete", "summary": summary},
    )
    return {"replaced": name, "same_resident_model": True}
