"""Audit paired wave data and describe committed versus verified work."""

import json
from collections import Counter

import numpy as np

from .io import write_json


def analyse(root):
    waves = []
    phases = {name: {"rows": 0, "skipped": 0} for name in ("prefill", "decode")}
    worker_pids = None
    for number in range(1, 11):
        prompt_hash = None
        for arm in ("disabled", "skip50"):
            directory = root / arm / f"wave_{number:02d}"
            result = json.loads((directory / "result.json").read_text())
            outputs = json.loads((directory / "outputs.json").read_text())
            execution = json.loads((directory / "tp_00/execution.json").read_text())
            assert len(outputs) == 32
            assert result["output_length"] == 2048
            if prompt_hash is not None:
                assert prompt_hash == result["prompt_hash"]
            prompt_hash = result["prompt_hash"]
            pids = {row["rank"]: row["pid"] for row in result["workers"]}
            if worker_pids is not None:
                assert pids == worker_pids
            worker_pids = pids
            commits = Counter()
            for row in outputs.values():
                assert row["finished"] and len(row["ids"]) == 2048
                assert sum(row["counts"]) == 2048 and len(row["times"]) > 1
                assert len(row["times"]) == len(row["counts"])
                assert row["times"] == sorted(row["times"])
                commits.update(row["counts"])
            steps = execution["steps"]
            target = sum(row["scheduled_tokens"] for row in steps)
            prefill = sum(row["prefill_tokens"] for row in steps)
            full = [
                row
                for row in steps
                if row["requests"] == 32 and row["prefill_tokens"] == 0
            ]
            route = result["routing"]
            if arm == "skip50":
                assert route["token_layer_rows"] == target * 40
                for phase in phases:
                    value = route["phase"][phase]
                    phases[phase]["rows"] += value["token_layer_rows"]
                    phases[phase]["skipped"] += round(
                        value["skip_rate"] * 6 * value["token_layer_rows"]
                    )
                assignments = target * 40 * 6 - route["skipped_assignments"]
            else:
                assignments = target * 40 * 6
            waves.append(
                {
                    "arm": arm,
                    "wave": number,
                    "wall_seconds": result["wall_seconds"],
                    "plateau_tokens_per_second": result["plateau_tokens_per_second"],
                    "output_tokens": 65536,
                    "emitting_rounds": sum(commits.values()),
                    "committed_tokens_per_emitting_round": 65536
                    / sum(commits.values()),
                    "committed_chunk_histogram": dict(sorted(commits.items())),
                    "target_tokens_evaluated": target,
                    "prefill_tokens": prefill,
                    "generation_verification_tokens": target - prefill,
                    "routed_assignments": assignments,
                    "worker_iterations": len(steps),
                    "target_graph_calls": execution["graphs"]["calls"],
                    "target_graph_reserved_capacity_tokens": sum(
                        int(size) * count
                        for size, count in execution["graphs"]["sizes"].items()
                    ),
                    "decode_iterations_below_28_requests": sum(
                        row["prefill_tokens"] == 0 and row["requests"] < 28
                        for row in steps
                    ),
                    "full_batch_decode_steps": len(full),
                    "full_batch_scheduled_tokens": sum(
                        row["scheduled_tokens"] for row in full
                    ),
                    "full_batch_draft_candidates": sum(
                        row["draft_candidates"] for row in full
                    ),
                }
            )
    arms = {}
    for arm in ("disabled", "skip50"):
        rows = [row for row in waves if row["arm"] == arm]
        output = sum(row["output_tokens"] for row in rows)
        target = sum(row["target_tokens_evaluated"] for row in rows)
        arms[arm] = {
            "committed_tokens_per_emitting_round": output
            / sum(row["emitting_rounds"] for row in rows),
            "target_tokens_per_committed_token": target / output,
            "generation_verification_tokens_per_committed_token": sum(
                row["generation_verification_tokens"] for row in rows
            )
            / output,
            "routed_assignments_per_committed_token": sum(
                row["routed_assignments"] for row in rows
            )
            / output,
            "mean_routed_experts_per_evaluated_token_layer": sum(
                row["routed_assignments"] for row in rows
            )
            / (40 * target),
            "worker_iterations": sum(row["worker_iterations"] for row in rows),
            "target_graph_calls": sum(row["target_graph_calls"] for row in rows),
            "target_graph_reserved_capacity_tokens": sum(
                row["target_graph_reserved_capacity_tokens"] for row in rows
            ),
            "decode_iterations_below_28_requests": sum(
                row["decode_iterations_below_28_requests"] for row in rows
            ),
        }
    random = np.random.default_rng(0)
    draws = random.integers(0, 10, size=(10000, 10))
    ordered = {
        arm: sorted(
            (row for row in waves if row["arm"] == arm), key=lambda row: row["wave"]
        )
        for arm in arms
    }
    wall = {
        arm: np.array([row["wall_seconds"] for row in rows])
        for arm, rows in ordered.items()
    }
    plateau = {
        arm: np.array([row["plateau_tokens_per_second"] for row in rows])
        for arm, rows in ordered.items()
    }
    wall_ratio = wall["disabled"][draws].sum(1) / wall["skip50"][draws].sum(1)
    plateau_ratio = plateau["skip50"][draws].mean(1) / plateau["disabled"][draws].mean(
        1
    )
    result = {
        "same_worker_pids_all_twenty_waves": worker_pids,
        "waves": waves,
        "arms": arms,
        "skip50_phase_experts": {
            phase: {
                "avg_routed_experts": 6 - values["skipped"] / values["rows"],
                "token_layer_rows": values["rows"],
            }
            for phase, values in phases.items()
        },
        "paired_bootstrap": {
            "seed": 0,
            "resamples": 10000,
            "end_to_end_speed_ratio_95pct": np.quantile(
                wall_ratio, [0.025, 0.975]
            ).tolist(),
            "plateau_speed_ratio_95pct": np.quantile(
                plateau_ratio, [0.025, 0.975]
            ).tolist(),
            "scope": (
                "Exploratory across ten paired prompt waves; "
                "does not estimate all shared-host variation"
            ),
        },
        "limits": [
            (
                "Emitting rounds include initial prefill output and the final "
                "truncated chunk; this is not a draft-token acceptance rate"
            ),
            (
                "Verified target token counts include rejected speculative positions; "
                "routed assignments describe effective routes, not matrix-tile FLOPs"
            ),
        ],
    }
    write_json(root / "analysis/wave_diagnostics.json", result)
    return result
