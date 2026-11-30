"""Export and compare all eight historical Target-to-Target traces per arm."""

import argparse
import bisect
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def analyse_rank(name, directory):
    db = sqlite3.connect(next(directory.glob("ascend_pytorch_profiler_*.db")))
    graphs = db.execute("""SELECT t.modelId,t.streamId,count(*) FROM TASK t
        JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
        JOIN STRING_IDS n ON c.opType=n.id
        WHERE n.value='DispatchFFNCombineW4A8'
        GROUP BY t.modelId,t.streamId ORDER BY count(*) DESC""").fetchall()
    target_id, target_stream, _ = graphs[0]
    draft_id, draft_stream, _ = graphs[1]
    launches = [
        s
        for (s,) in db.execute("""SELECT t.startNs FROM TASK t
        JOIN STRING_IDS n ON t.taskType=n.id
        WHERE n.value='MODEL_EXECUTE' ORDER BY t.startNs""")
    ]
    groups = defaultdict(list)
    for start, end in db.execute(
        "SELECT startNs,endNs FROM TASK WHERE streamId=? ORDER BY startNs",
        (target_stream,),
    ):
        groups[bisect.bisect_right(launches, start) - 1].append((start, end))
    groups.pop(-1, None)  # Any preceding partial replay tail.
    groups = [v for _, v in sorted(groups.items())]
    assert len(groups) == 30, (name, directory, len(groups))
    intervals = [(min(s for s, _ in g), max(e for _, e in g)) for g in groups]
    draft = list(
        db.execute(
            "SELECT startNs,endNs FROM TASK WHERE streamId=? ORDER BY startNs",
            (draft_stream,),
        )
    )
    cycles = []
    for index in range(29):
        start, end = intervals[index]
        stop = intervals[index + 1][0]
        draft_tasks = [(s, e) for s, e in draft if end <= s < stop]
        assert draft_tasks
        ffn = db.execute(
            """SELECT count(*),sum(t.endNs-t.startNs)/1e6
            FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
            JOIN STRING_IDS n ON c.opType=n.id WHERE t.modelId=?
            AND n.value='DispatchFFNCombineW4A8' AND t.startNs>=? AND t.startNs<?""",
            (target_id, start, end),
        ).fetchone()
        assert ffn[0] == 40
        draft_ms = (
            max(e for _, e in draft_tasks) - min(s for s, _ in draft_tasks)
        ) / 1e6
        cycles.append(
            {
                "cycle_ms": (stop - start) / 1e6,
                "target_ms": (end - start) / 1e6,
                "outside_target_ms": (stop - end) / 1e6,
                "draft_ms": draft_ms,
                "outside_both_ms": (stop - end) / 1e6 - draft_ms,
                "target_ffn_ms": ffn[1],
            }
        )
    operators = defaultdict(lambda: defaultdict(lambda: {"calls": 0, "ms": 0.0}))
    # Use the same 29 complete target-to-target windows for all operators.
    for model, opname, kind, count, ns in db.execute(
        """SELECT t.modelId,n.value,
        o.value,count(*),sum(t.endNs-t.startNs) FROM TASK t
        JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
        LEFT JOIN STRING_IDS n ON c.name=n.id
        LEFT JOIN STRING_IDS o ON c.opType=o.id
        WHERE t.startNs>=? AND t.startNs<? GROUP BY t.modelId,n.value,o.value""",
        (intervals[0][0], intervals[-1][0]),
    ):
        op = opname if kind in (None, "N/A", "") else kind
        scope = (
            "target"
            if model == target_id
            else "draft"
            if model == draft_id
            else "unbound"
        )
        for selected in (scope, "all"):
            operators[selected][op]["calls"] += count / 29
            operators[selected][op]["ms"] += ns / 29e6
    config = json.loads(
        next(directory.parent.glob("profiler_info_*.json")).read_text()
    )["config"]
    db.close()
    return {
        "target_model_id": target_id,
        "target_stream": target_stream,
        "draft_model_id": draft_id,
        "draft_stream": draft_stream,
        "cycles": cycles,
        "means": {k: statistics.mean(c[k] for c in cycles) for k in cycles[0]},
        "operators": {k: dict(v) for k, v in operators.items()},
        "profiler_config": config,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Profile collection output")
    parser.add_argument("--analysis-dir", type=Path, help="Defaults to OUTPUT/analysis")
    parser.add_argument("--already-exported", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    analysis = args.analysis_dir or root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    traces = []
    for arm in ("disabled", "skip50"):
        arm_traces = sorted((root / "profiles" / arm).glob("*_ascend_pt"))
        if len(arm_traces) != 8:
            raise ValueError(f"Expected 8 Torch-NPU traces in {arm}; got {len(arm_traces)}")
        traces.extend(arm_traces)
    if not args.already_exported:
        from torch_npu.profiler.profiler import analyse

        for trace in traces:
            directory = trace / "ASCEND_PROFILER_OUTPUT"
            if not (list(directory.glob("ascend_pytorch_profiler_*.db")) and
                    (directory / "kernel_details.csv").is_file()):
                print(f"Exporting {trace}", flush=True)
                analyse(str(trace), max_process_number=1, export_type=["db", "text"])
            if not (directory / "kernel_details.csv").is_file():
                raise RuntimeError(f"Missing hardware kernel_details.csv for {trace}")
    cases = {}
    profiler_config = None
    for arm in ("disabled", "skip50"):
        ranks = []
        for trace in sorted((root / "profiles" / arm).glob("*_ascend_pt")):
            info = next(trace.glob("profiler_info_*.json"))
            rank = int(info.stem.rsplit("_", 1)[1])
            row = analyse_rank(arm, trace / "ASCEND_PROFILER_OUTPUT")
            if profiler_config is None:
                profiler_config = row["profiler_config"]
            assert row.pop("profiler_config") == profiler_config
            ranks.append({"rank": rank, "trace": str(trace), **row})
        assert sorted(r["rank"] for r in ranks) == list(range(8))
        assert all(len(r["cycles"]) == 29 for r in ranks)
        scopes = {}
        for scope in ("target", "draft", "unbound", "all"):
            names = set().union(*(r["operators"].get(scope, {}) for r in ranks))
            scopes[scope] = {
                op: {
                    key: statistics.mean(
                        r["operators"].get(scope, {}).get(op, {}).get(key, 0)
                        for r in ranks
                    )
                    for key in ("calls", "ms")
                }
                for op in sorted(names)
            }
        cases[arm] = {
            "ranks": ranks,
            "means": {
                key: statistics.mean(r["means"][key] for r in ranks)
                for key in ranks[0]["means"]
            },
            "operators": scopes,
        }
        ops = scopes["target"]
        assert ops["DispatchFFNCombineW4A8"]["calls"] == 40
        assert scopes["draft"]["DispatchFFNCombineW4A8"]["calls"] == 3
        assert ops["DynamicQuant"]["calls"] == 132
        assert scopes["draft"]["DynamicQuant"]["calls"] == 12
        assert scopes["all"].get("_bias_kernel", {}).get("calls", 0) == 0
        assert ops.get("_slames_route", {}).get("calls", 0) == (
            40 if arm == "skip50" else 0
        )
        reports = json.loads((root / arm / "routing.json").read_text())
        rows = sum(sum(v) for r in reports for v in r["phase_rows"])
        skipped = sum(sum(v) for r in reports for v in r["phase_skipped"])
        cases[arm]["request_scope_avg_routed_experts"] = (
            6 - skipped / rows if rows else 6
        )
        cases[arm]["request_scope_phase_experts"] = {}
        for index, name in enumerate(("prefill", "decode")):
            count = sum(v[index] for r in reports for v in r["phase_rows"])
            q = sum(v[index] for r in reports for v in r["phase_skipped"])
            cases[arm]["request_scope_phase_experts"][name] = (
                6 - q / count if count else 6
            )
    flags = [
        json.loads((root / f"worker_flags_{stage}.json").read_text())
        for stage in ("initial", "final")
    ]
    assert {r["rank"]: r["pid"] for r in flags[0]} == {
        r["rank"]: r["pid"] for r in flags[1]
    }
    for group in flags:
        assert all(
            not r["deterministic_algorithms"] and all(r["attention_overlap"])
            for r in group
        )
    result = {
        "cases": cases,
        "gates_passed": True,
        "profiler_config": profiler_config,
        "scope": "Eight ranks, 29 complete Target-to-Target cycles per rank",
    }
    (analysis / "restored_profile_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({arm: case["means"] for arm, case in cases.items()}, indent=2))


if __name__ == "__main__":
    main()
