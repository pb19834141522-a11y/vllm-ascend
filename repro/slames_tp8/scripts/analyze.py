#!/usr/bin/env python3
"""Bind retained expert counts to native Target replay tasks and summarize paired runs."""

import argparse
import csv
import json
import math
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

import numpy as np


ARMS = ("baseline", "skip50")
RANKS, LAYERS, EXPERTS, TOP_K, SPEC = 8, 40, 48, 6, 7
FFN = "DispatchFFNCombineW4A8"
PMU_FIELDS = (
    "aic_mac_time", "aic_mte1_time", "aic_mte2_time", "aic_scalar_time",
    "aic_fixpipe_time", "aic_total_time", "aiv_vec_time", "aiv_scalar_time",
    "aiv_mte2_time", "aiv_mte3_time", "aiv_total_time",
)
PMU_METRICS = tuple(name.removesuffix("_time") + "_us" for name in PMU_FIELDS)
BIN_NAMES = (
    "experts_0", "experts_1_to_8", "experts_9_to_16", "experts_17_to_32",
    "experts_33_to_64", "experts_65_to_128", "experts_129_plus",
)
COUNT_METRICS = (
    "assignments", "first_m_tiles", "extra_m_tiles", "outer_m_tiles",
    "expanded_m_rows", "rounded_m_rows", "padded_tile_m_rows", "transport_proxy",
    *BIN_NAMES,
)
MATCHED_METRICS = (*COUNT_METRICS, "ffn_wall_us", *PMU_METRICS)
GRAPH_METRICS = ("t2t_us", "target_us", "draft_us", "outside_both_us")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def tile_metrics(counts):
    """Count one GMM's outer M tiles and rounded M rows for a destination rank."""
    assignments = int(counts.sum(dtype=np.int64))
    first = int(np.count_nonzero(counts))
    outer = int(np.sum((counts + 63) // 64, dtype=np.int64))
    cutoffs = [int(np.count_nonzero(counts <= limit)) for limit in (0, 8, 16, 32, 64, 128)]
    bins = np.diff([0, *cutoffs, counts.size]).tolist()
    return {
        "assignments": assignments,
        "first_m_tiles": first,
        "extra_m_tiles": outer - first,
        "outer_m_tiles": outer,
        "expanded_m_rows": 2 * assignments,
        "rounded_m_rows": 16 * int(np.sum((counts + 7) // 8, dtype=np.int64)),
        "padded_tile_m_rows": 128 * outer,
        "transport_proxy": assignments + 128 * outer,
        **dict(zip(BIN_NAMES, bins, strict=True)),
    }


def graph_enqueues(db):
    launches = db.execute("""SELECT t.startNs, t.connectionId,
                                    a.startNs, a.endNs, a.globalTid
        FROM TASK t JOIN STRING_IDS n ON n.id=t.taskType
        LEFT JOIN CANN_API a ON a.connectionId=t.connectionId
        WHERE n.value='MODEL_EXECUTE' ORDER BY t.startNs""").fetchall()
    require(launches, "The DB contains no native MODEL_EXECUTE tasks")
    require(len({row[0] for row in launches}) == len(launches),
            "MODEL_EXECUTE timestamps are not unique")
    return launches


def resolve_markers(db, launches, steps):
    """Follow same-thread host marker -> CANN enqueue -> native MODEL_EXECUTE."""
    marker_rows = defaultdict(list)
    for name, start, end, thread in db.execute("""SELECT n.value, p.startNs, p.endNs, p.globalTid
        FROM PYTORCH_API p JOIN STRING_IDS n ON n.id=p.name
        WHERE n.value GLOB 'slames_tile_*/*'"""):
        marker_rows[name].append((int(start), int(end), thread))

    def interval(name):
        found = marker_rows[name]
        require(len(found) == 1, f"Expected one CPU range for {name}, found {len(found)}")
        return found[0]

    resolved = []
    for step in steps:
        low, high, thread = interval(step["profile_marker"])
        replay = []
        marker_end = low
        for key in ("target_marker", "snapshot_marker", "draft_marker"):
            if key == "snapshot_marker" and key not in step:
                continue
            start, end, tid = interval(step[key])
            require(tid == thread and low <= marker_end <= start < end <= high,
                    f"{step[key]} is outside its step or out of order")
            marker_end = end
            if key == "snapshot_marker":
                continue
            candidates = [index for index, (_, _, a, b, t) in enumerate(launches)
                          if t == tid and a is not None and start <= a < b <= end]
            require(len(candidates) == 1,
                    f"Expected one native enqueue in {step[key]}, found {len(candidates)}")
            replay.append(candidates[0])
        resolved.append(tuple(replay))
    launch_order = [i for pair in resolved for i in pair]
    require(launch_order == list(range(launch_order[0], launch_order[0] + 2 * len(steps))),
            "Target/Draft device launches are not a contiguous alternating window")
    return resolved


def native_tasks(db, launch_starts, selected):
    grouped = defaultdict(list)
    for row in db.execute("""SELECT t.startNs, t.endNs, t.globalTaskId, t.taskId,
                  t.modelId, t.streamId, c.blockNum, c.mixBlockNum, shape.value
        FROM TASK t JOIN COMPUTE_TASK_INFO c USING(globalTaskId)
        JOIN STRING_IDS n ON n.id=c.opType
        LEFT JOIN STRING_IDS shape ON shape.id=c.inputShapes
        WHERE n.value=? ORDER BY t.startNs""", (FFN,)):
        launch = bisect_right(launch_starts, row[0]) - 1
        if launch in selected:
            grouped[launch].append(row)
    return grouped


def graph_bounds(db, launch_starts, graph_keys):
    pairs = {(model, stream) for model, stream in graph_keys.values()}
    spans = {}
    for model, stream in sorted(pairs):
        for start, end in db.execute("""SELECT startNs, endNs FROM TASK
            WHERE modelId=? AND streamId=? ORDER BY startNs""", (model, stream)):
            launch = bisect_right(launch_starts, start) - 1
            if graph_keys.get(launch) == (model, stream):
                low, high = spans.get(launch, (start, end))
                spans[launch] = min(low, start), max(high, end)
    require(spans.keys() == graph_keys.keys(), "Missing native graph bounds")
    return spans


def read_pmu(db, selected_tasks):
    """Match reused globalTaskIds by chronological occurrence, not a many-to-many join."""
    gids = sorted({row[2] for row in selected_tasks})
    require(gids, "No Target fusion tasks to match")
    starts_by_id = defaultdict(list)
    gid_sql = ",".join("?" for _ in gids)
    for gid, start in db.execute(f"""SELECT globalTaskId, startNs FROM TASK
        WHERE globalTaskId IN ({gid_sql}) ORDER BY startNs""", gids):
        starts_by_id[gid].append(start)
    metrics_by_id = defaultdict(list)
    pmu_sql = ",".join("?" for _ in PMU_FIELDS)
    for gid, metric, value in db.execute(f"""SELECT p.globalTaskId, n.value, p.value
        FROM TASK_PMU_INFO p JOIN STRING_IDS n ON n.id=p.name
        WHERE p.globalTaskId IN ({gid_sql}) AND n.value IN ({pmu_sql}) ORDER BY p.rowid""",
            (*gids, *PMU_FIELDS)):
        metrics_by_id[gid, metric].append(float(value) / 1000)
    offsets = {}
    for gid, starts in starts_by_id.items():
        for metric in PMU_FIELDS:
            values = metrics_by_id[gid, metric]
            require(len(values) == len(starts),
                    f"PMU occurrence count for {gid}/{metric}: {len(values)} vs {len(starts)}")
            require(all(math.isfinite(v) and v >= 0 for v in values),
                    f"Invalid PMU measurement for {gid}/{metric}")
        offsets[gid] = {start: ordinal for ordinal, start in enumerate(starts)}
        require(len(offsets[gid]) == len(starts), f"Duplicate TASK occurrence for {gid}")
    matched = {}
    for start, _, gid, *_ in selected_tasks:
        row = {label: metrics_by_id[gid, counter][offsets[gid][start]]
               for label, counter in zip(PMU_METRICS, PMU_FIELDS, strict=True)}
        matched[gid, start] = row
    return matched


def read_pmu_csv(path, selected_tasks):
    """Use the exporter timestamp when a pre-window partial task lacks DB PMU."""
    aliases = {"aic_total_time": "aicore_time", "aiv_total_time": "aiv_time"}
    selected = {(model, stream, task_id, start): (gid, end)
                for start, end, gid, task_id, model, stream, *_ in selected_tasks}
    require(len(selected) == len(selected_tasks), "Duplicate physical Target FFN key")
    matched = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["Name"] != FFN:
                continue
            start = int(Decimal(row["Start Time(us)"].strip()) * 1000)
            key = (int(row["Model ID"]), int(row["Stream ID"]), int(row["Task ID"]), start)
            if key not in selected:
                continue
            gid, end = selected[key]
            require((gid, start) not in matched, f"Duplicate exporter kernel key {key}")
            wall = (end - start) / 1000
            require(abs(float(row["Duration(us)"]) - wall) < 0.002, f"Exporter duration mismatch for {key}")
            matched[gid, start] = {
                name: float(row[aliases.get(counter, counter) + "(us)"])
                for name, counter in zip(PMU_METRICS, PMU_FIELDS, strict=True)
            }
    require(len(matched) == len(selected_tasks), f"Incomplete timestamp match in {path}")
    return matched


def validate_pmu(matched, tasks):
    differences = []
    for start, end, gid, *_ in tasks:
        row = matched[gid, start]
        wall = (end - start) / 1000
        require(wall > 0 and row["aiv_total_us"] > 0, "Nonpositive FFN wall or AIV total")
        require(all(math.isfinite(v) and v >= 0 for v in row.values()), "Invalid FFN PMU measurement")
        differences.append(abs(wall - row["aiv_total_us"]) / wall)
    require(median(differences) < 0.05 and np.quantile(differences, 0.95) < 0.10,
            "AIV total does not agree with native FFN wall; inspect PMU occurrence alignment")


def read_trace(db, steps, local_rows, kernel_details):
    launches = graph_enqueues(db)
    launch_starts = [row[0] for row in launches]
    resolved = resolve_markers(db, launches, steps)
    grouped = native_tasks(db, launch_starts, {i for pair in resolved for i in pair})
    graph_keys = {}
    target_ids = []
    draft_ids = []
    for target, draft in resolved:
        for launch, expected in ((target, LAYERS), (draft, 3)):
            tasks = grouped[launch]
            require(len(tasks) == expected,
                    f"Launch {launch}: expected {expected} fused FFNs, found {len(tasks)}")
            keys = {(row[4], row[5]) for row in tasks}
            require(len(keys) == 1, f"Multiple graph models/streams for launch {launch}")
            graph_keys[launch] = keys.pop()
        for row in grouped[target]:
            require(row[6:8] == (24, 48) and (row[8] or "").lstrip('"').startswith(f"{local_rows},5120;{EXPERTS},"),
                    f"Unexpected Target FFN launch/shape for {local_rows} local rows: {row[6:]}")
        target_ids.append(tuple(row[2] for row in grouped[target]))
        draft_ids.append(tuple(row[2] for row in grouped[draft]))
    require(len(set(target_ids)) == 1 and len(set(target_ids[0])) == LAYERS,
            "Target FFN order does not identify the same 40 layers throughout the window")
    require(len(set(draft_ids)) == 1 and len(set(draft_ids[0])) == 3,
            "Draft FFN order is not stable across replays")
    spans = graph_bounds(db, launch_starts, graph_keys)
    # The final replay supplies a boundary for the previous cycle. PMU can be
    # truncated at profiler stop even when its native graph tasks are present.
    target_tasks = [row for target, _ in resolved[:-1] for row in grouped[target]]
    if kernel_details.is_file():
        pmu = read_pmu_csv(kernel_details, target_tasks)
        pmu_source = "kernel_details_timestamp"
    else:
        pmu = read_pmu(db, target_tasks)
        pmu_source = "db_occurrence"
    validate_pmu(pmu, target_tasks)
    return resolved, grouped, spans, pmu, pmu_source


def worker_identity(records, active):
    by_rank = {row["rank"]: row for row in records}
    require(len(records) == RANKS and set(by_rank) == set(range(RANKS)),
            "Expected all eight TP workers")
    require(all(row["active"] is active and row["phase"] == "decode" for row in records),
            "Worker policy state or Decode-only scope does not match protocol")
    pids = {rank: row["pid"] for rank, row in by_rank.items()}
    require(len(set(pids.values())) == RANKS, "Worker PID is repeated across ranks")
    return pids


def validate_protocol(session):
    protocol = read_json(session / "session.json")
    require(protocol["topology"] == {"tp": RANKS, "dp": 1, "ep": RANKS},
            "Expected TP8/DP1/EP8")
    require(protocol["speculative"] == {"method": "dspark", "draft_positions_per_request": SPEC, "adaptive": False},
            "Expected fixed DSpark7")
    require(protocol["capture_only"] is True and protocol["phase"] == "decode" and
            protocol["policy_sequence"] == list(ARMS), "Unexpected experiment protocol")
    require(protocol["capture_steps"] >= 2, "At least two replay markers are needed")
    initial = read_json(session / "workers_initial.json")
    switched = read_json(session / "switch.json")
    pids = worker_identity(initial, False)
    require(worker_identity(switched, True) == pids, "Service restarted at policy switch")
    for key in ("target_graph_shapes", "draft_graph_shapes"):
        before = {row["rank"]: row[key] for row in initial}
        after = {row["rank"]: row[key] for row in switched}
        require(before == after, f"Worker graph shapes changed at policy switch: {key}")
    if (session / "workers_final.json").is_file():
        require(worker_identity(read_json(session / "workers_final.json"), True) == pids,
                "Service restarted after policy switch")
    return protocol, pids


def read_rank_inputs(directory, rank, concurrency, active, protocol, pid, timing=True):
    root = directory / f"rank{rank}"
    manifest = read_json(root / "manifest.json")
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    count = protocol["capture_steps"]
    require(manifest["state"] == "complete" and manifest["captured_steps"] == count and
            manifest["capture_steps"] == count and manifest["warm_steps"] == protocol["warm_steps"],
            "Rank did not finish the requested capture window")
    require(manifest["rank"] == rank and manifest["pid"] == pid and manifest["active"] is active and
            manifest["phase"] == protocol["phase"] and manifest["expected_concurrency"] == concurrency,
            "Rank identity or policy differs from the paired experiment")
    require(manifest["top_k"] == TOP_K and manifest["layers"] == LAYERS and
            manifest["units"] == "received routed token-expert assignments", "Wrong native output definition")
    require(manifest["capture_start_ns"] < manifest["capture_end_ns"], "Nonpositive capture time")
    require([row["step"] for row in steps] == list(range(1, count + 1)), "Missing ordered snapshot rows")
    observed = [row["observed_step"] for row in steps]
    require(observed == list(range(observed[0], observed[0] + count)), "Capture steps are not contiguous")
    request_ids = set(steps[0]["request_ids"])
    require(len(request_ids) == concurrency, "Wrong request membership in first capture step")
    target_rows, draft_rows = (SPEC + 1) * concurrency, SPEC * concurrency
    for row in steps:
        require(row["requests"] == len(row["request_ids"]) == concurrency and
                set(row["request_ids"]) == request_ids and row["policy_active"] is active and
                all(row[name] == 0 for name in ("prefill_tokens", "preemptions", "finished")) and
                row["target_tokens"] == row["padded_target_tokens"] == row["target_graph_rows"] == target_rows and
                row["draft_tokens"] == row["draft_graph_rows"] == draft_rows and
                row["target_graph_replays"] == row["draft_graph_replays"] == 1,
                f"Step {row['step']} is not a full stable pure-Decode replay")
        require(len(row["scheduled_tokens"]) == concurrency and
                all(n == SPEC + 1 for n in row["scheduled_tokens"]), "Mixed verification lengths in capture")

    counts = np.load(root / "expert_counts.npy", mmap_mode="r", allow_pickle=False)
    expected_shape = (count, LAYERS, EXPERTS)
    require(counts.shape == expected_shape and tuple(manifest["counts_shape"]) == expected_shape and
            counts.dtype == np.dtype("int32") and manifest["counts_dtype"] == "int32",
            "Counts tensor has the wrong shape or type")
    received = counts.sum(axis=2, dtype=np.int64)
    require(np.all(counts >= 0) and np.all(received <= manifest["max_output_size"]) and
            np.all(received <= protocol["receive_cap"]), "Negative or capacity-clipped expert counts")
    placement = np.asarray(manifest["expert_global_ids"])
    require(placement.shape == (LAYERS, EXPERTS) and placement.dtype.kind in "iu",
            "Incomplete local-to-global expert mapping")

    profile = root / "profile"
    if timing:
        paths = sorted(profile.rglob("ascend_pytorch_profiler_*.db"))
        require(len(paths) == 1, f"Expected one exported native DB in {profile} (found {len(paths)})")
        database = paths[0]
    else:
        files = [path for path in profile.glob("*_ascend_pt/PROF*/device_*/data/*")
                 if path.is_file() and path.stat().st_size]
        require(files and not any(path.name.startswith(("ffts_profile.", "stars_soc.")) for path in files),
                f"Excluded rank {rank} must have a capture with missing FFTS/STARS raw streams in {profile}")
        database = None
    return manifest, steps, counts, received, placement, database


def rank_records(arm, rank, concurrency, steps, counts, database):
    db_uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db_uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        launches, grouped, spans, pmu, pmu_source = read_trace(db, steps, concurrency,
                                                               database.parent / "kernel_details.csv")
    calls, cycles = [], []
    for index, ((target, draft), (next_target, _)) in enumerate(zip(launches, launches[1:])):
        target_start, target_end = spans[target]
        draft_start, draft_end = spans[draft]
        next_start = spans[next_target][0]
        require(target_start < target_end <= draft_start < draft_end <= next_start,
                f"Overlapping Target/Draft graph boundaries at step {index + 1}")
        common = {"concurrency": concurrency, "arm": arm, "rank": rank, "step": steps[index]["step"],
                  "observed_step": steps[index]["observed_step"]}
        step_calls = []
        for layer, task in enumerate(grouped[target]):
            start, end, gid, task_id, model, stream, *_ = task
            require(target_start <= start < end <= target_end, "FFN call escapes its Target graph")
            step_calls.append({
                **common, "layer": layer, "model_id": model, "stream_id": stream,
                "task_id": task_id, "global_task_id": gid, "start_ns": start,
                "ffn_wall_us": (end - start) / 1000,
                "pmu_source": pmu_source, **tile_metrics(counts[index, layer]), **pmu[gid, start],
            })
        calls.extend(step_calls)
        cycles.append({
            **common, "target_start_ns": target_start, "target_end_ns": target_end,
            "draft_start_ns": draft_start, "draft_end_ns": draft_end,
            "t2t_us": (next_start - target_start) / 1000,
            "target_us": (target_end - target_start) / 1000,
            "draft_us": (draft_end - draft_start) / 1000,
            "outside_both_us": (next_start - target_end - (draft_end - draft_start)) / 1000,
            **{name: sum(row[name] for row in step_calls) for name in MATCHED_METRICS},
        })
    return calls, cycles


def read_arm(directory, concurrency, protocol, pids, prompts, timing_ranks):
    active = directory.name == ARMS[1]
    manifest = read_json(directory / "manifest.json")
    require(manifest["state"] == "complete" and manifest["active"] is active and
            manifest["concurrency"] == concurrency and manifest["drained"] is True and
            manifest["warm_steps"] == protocol["warm_steps"] and
            manifest["capture_steps"] == protocol["capture_steps"], "Arm manifest is not complete or matched")
    require({int(key): value for key, value in manifest["worker_pids"].items()} == pids,
            "Arm worker identity differs from the resident service")
    http = read_json(directory / "http.json")
    prompt_keys = ("index_in_wave", "prompt_sha256", "input_tokens")
    require(http["capture_complete_before_cancellation"] is True and
            [tuple(row[k] for k in prompt_keys) for row in http["requests"]] ==
            [tuple(row[k] for k in prompt_keys) for row in prompts[:concurrency]],
            "HTTP workload did not match the frozen prompt sequence")
    inputs = []
    for rank in range(RANKS):
        try:
            inputs.append(read_rank_inputs(directory, rank, concurrency, active, protocol, pids[rank],
                                          timing=rank in timing_ranks))
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"Rank {rank}: {error}") from error

    counts = np.sum([item[3] for item in inputs], axis=0, dtype=np.int64)
    expected = TOP_K * (SPEC + 1) * concurrency
    if active:
        require(np.all(counts <= expected) and np.any(counts < expected),
                "Dynamic assignments exceed the source budget or contain no skipping")
    else:
        require(np.all(counts == expected), "Baseline does not reconcile to six assignments per Target row")
    placement = np.concatenate([item[4] for item in inputs], axis=1)
    require(np.all(np.sort(placement, axis=1) == np.arange(EXPERTS * RANKS)),
            "Target layer placement does not cover 384 distinct experts")
    require({item[0]["ep_rank"] for item in inputs} == set(range(RANKS)), "Inconsistent physical EP ranks")
    require(max(item[0]["capture_start_ns"] for item in inputs) <
            min(item[0]["capture_end_ns"] for item in inputs), "No overlapping eight-rank capture interval")
    epoch = [(row["observed_step"], row["request_ids"]) for row in inputs[0][1]]
    route_calls, calls, cycles = [], [], []
    for rank, (_, steps, counts, _, _, database) in enumerate(inputs):
        require(epoch == [(row["observed_step"], row["request_ids"]) for row in steps],
                f"Rank {rank} is not observing the same replay steps as rank 0")
        for index, row in enumerate(steps[:-1]):
            for layer in range(LAYERS):
                route_calls.append({
                    "concurrency": concurrency, "arm": directory.name, "rank": rank,
                    "step": row["step"], "observed_step": row["observed_step"], "layer": layer,
                    **tile_metrics(counts[index, layer]),
                })
        if database is None:
            continue
        try:
            local_calls, local_cycles = rank_records(directory.name, rank, concurrency, steps, counts, database)
        except (ValueError, sqlite3.DatabaseError) as error:
            raise ValueError(f"Rank {rank}: {error}") from error
        calls.extend(local_calls)
        cycles.extend(local_cycles)
    return route_calls, calls, cycles, placement


def compare_means(concurrency, rank_count, scope, metric, baseline, skip50, medians=(None, None)):
    saved = baseline - skip50 if baseline is not None and skip50 is not None else None
    baseline_median, skip50_median = medians
    return {
        "concurrency": concurrency, "rank_count": rank_count, "scope": scope, "metric": metric,
        "baseline": baseline, "skip50": skip50, "saved": saved,
        "reduction_pct": 100 * saved / baseline if baseline and saved is not None else None,
        "baseline_median": baseline_median, "skip50_median": skip50_median,
        "median_reduction_pct": (100 * (baseline_median - skip50_median) / baseline_median
                                 if baseline_median and skip50_median is not None else None),
    }


def summarize_case(concurrency, steps, route_calls, calls, cycles, timing_ranks):
    by_arm = {arm: [row for row in cycles if row["arm"] == arm] for arm in ARMS}
    route_by_arm = {arm: [row for row in route_calls if row["arm"] == arm] for arm in ARMS}
    rank_count = len(timing_ranks)
    critical = []
    for arm in ARMS:
        by_step = defaultdict(list)
        for row in by_arm[arm]:
            by_step[row["step"]].append(row)
        require(len(by_step) == steps and all({row["rank"] for row in rows} == timing_ranks
                                             for rows in by_step.values()),
                "Missing rank in the cross-rank cycle summary")
        if rank_count == RANKS:
            for rows in by_step.values():
                critical.append(max(rows, key=lambda r: (r["t2t_us"], -r["rank"])))
    selected = {arm: [row for row in critical if row["arm"] == arm] for arm in ARMS}
    comparison = []
    for metric in (*GRAPH_METRICS, *MATCHED_METRICS):
        if metric in COUNT_METRICS:
            totals = [sum(row[metric] for row in route_by_arm[arm]) / steps for arm in ARMS]
            comparison.append(compare_means(concurrency, RANKS, "all_ranks_total_per_step", metric, *totals))
            comparison.append(compare_means(concurrency, RANKS, "mean_rank_per_step", metric,
                                             *(value / RANKS for value in totals)))
        else:
            samples = [[row[metric] for row in by_arm[arm]] for arm in ARMS]
            comparison.append(compare_means(concurrency, rank_count, "mean_timing_rank_per_step", metric,
                                             *map(mean, samples), medians=tuple(map(median, samples))))
        if rank_count == RANKS:
            samples = [[row[metric] for row in selected[arm]] for arm in ARMS]
            comparison.append(compare_means(concurrency, RANKS, "max_t2t_rank_per_step", metric,
                                             *map(mean, samples), medians=tuple(map(median, samples))))

    mean_ks = [sum(row["assignments"] for row in route_by_arm[arm]) /
               (steps * LAYERS * (SPEC + 1) * concurrency) for arm in ARMS]
    comparison.append(compare_means(concurrency, RANKS, "all_ranks_total_per_step", "mean_routed_experts", *mean_ks))
    fill = []
    for arm in ARMS:
        padded = sum(row["padded_tile_m_rows"] for row in route_by_arm[arm])
        fill.append(sum(row["expanded_m_rows"] for row in route_by_arm[arm]) / padded if padded else None)
    comparison.append(compare_means(concurrency, RANKS, "all_ranks_total_per_step", "m_tile_fill", *fill))

    call_layers = defaultdict(list)
    for row in calls:
        call_layers[row["layer"], row["arm"]].append(row)
    route_layers = defaultdict(list)
    for row in route_calls:
        route_layers[row["layer"], row["arm"]].append(row)
    layer_results = []
    for layer in range(LAYERS):
        for metric in MATCHED_METRICS:
            is_count = metric in COUNT_METRICS
            groups = route_layers if is_count else call_layers
            estimates = [mean(row[metric] for row in groups[layer, arm]) for arm in ARMS]
            layer_results.append({"layer": layer, **compare_means(
                concurrency, RANKS if is_count else rank_count,
                "mean_rank_per_layer_call" if is_count else "mean_timing_rank_per_layer_call",
                metric, *estimates)})
    return comparison, layer_results, critical


def write_csv(path, rows, fieldnames=None):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_text(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    temporary.replace(path)


def render_report(session, protocol, comparison, rejected, rank_coverage):
    cases = sorted({row["concurrency"] for row in comparison})
    index = {(row["concurrency"], row["scope"], row["metric"]): row for row in comparison}

    def cell(concurrency, scope, metric, scale=1, suffix=""):
        row = index.get((concurrency, scope, metric))
        if row is None:
            return "—"
        return f"{row['baseline' + suffix] / scale:,.2f} → {row['skip50' + suffix] / scale:,.2f}"

    lines = [
        "# TP8 SLaMES Decode 专家分块与设备耗时",
        "",
        f"同一服务内，原生 Top-6 与 Decode-only Skip50 共用 ShareGPT wave {protocol['wave']}、"
        f"固定 DSpark7 和图尺寸。每档跳过 {protocol['warm_steps']} 个满批纯 Decode 步，"
        f"采 {protocol['capture_steps']} 步，使用前 {protocol['capture_steps'] - 1} 个完整 Target-to-Target 周期。",
        "",
        "## 每步工作量，8 卡合计",
        "",
        "| 并发 | 平均 K | 路由分配 R | 首块 | 追加块 | 外层块 B | 对齐 M 行 H | R+128B |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for concurrency in cases:
        metrics = ("mean_routed_experts", "assignments", "first_m_tiles", "extra_m_tiles",
                   "outer_m_tiles", "rounded_m_rows", "transport_proxy")
        lines.append("| " + " | ".join([str(concurrency), *[
            cell(concurrency, "all_ranks_total_per_step", name) for name in metrics]]) + " |")
    lines.extend([
        "", "## 每步设备耗时，ms", "",
        "| 并发 | 设备 rank | T2T 均值 | T2T 中位数 | 最慢周期 rank T2T | 平均 rank Target | 平均 rank FFN | 最慢周期 rank FFN | AIC MTE2 | AIC MAC |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    scopes = [("mean_timing_rank_per_step", "t2t_us", ""), ("mean_timing_rank_per_step", "t2t_us", "_median"),
              ("max_t2t_rank_per_step", "t2t_us", ""), ("mean_timing_rank_per_step", "target_us", ""),
              ("mean_timing_rank_per_step", "ffn_wall_us", ""), ("max_t2t_rank_per_step", "ffn_wall_us", ""),
              ("mean_timing_rank_per_step", "aic_mte2_us", ""), ("mean_timing_rank_per_step", "aic_mac_us", "")]
    for concurrency in cases:
        coverage = rank_coverage[concurrency]
        absent = sorted(set(range(RANKS)) - set(coverage))
        label = f"{len(coverage)}/{RANKS}"
        if absent:
            label += "（缺 rank " + ", ".join(map(str, absent)) + "）"
        lines.append("| " + " | ".join([str(concurrency), label, *[
            cell(concurrency, scope, name, 1000, suffix) for scope, name, suffix in scopes]]) + " |")
    lines.extend([
        "",
        "`首块`为收到至少一个路由分配的专家数。`追加块`为每个专家第一块之后的 M 方向外层块；"
        "`B`为两者之和，`H`为按 16 行对齐的 W4 展开 M。`R+128B`是归一化搬运代理，单位是模型行数。"
        "块数口径是同一层、同一 GMM 的 M 方向分块，两次 GMM 共用此 M 布局。",
        "",
        "最慢周期 rank 按每个周期的原生 T2T 选择，随附 FFN 和 PMU 取同一个 rank。"
        "设备 trace 有缺失时，耗时和 PMU 仅使用两组共有且完整的 rank，全设备最慢周期留空。"
        "工作量统计始终覆盖八卡。"
        "PMU 是流水线活动时间，可能重叠。设备时间含诊断快照及 profiler 环境。"
        "两组的生成轨迹可以分叉，表中比较的是同请求负载下的统计差值。",
        "",
        f"输入会话 `{session}`。`matched_calls.csv` 提供算子与路由统计的逐次匹配，"
        "`expert_work_calls.csv` 保留八卡每次算子的工作量。完整逐专家数组仍在每组各 rank 的原始目录。",
    ])
    if rejected:
        lines.extend(["", "## 缺少有效配对的并发档", ""])
        for concurrency, reason in rejected.items():
            lines.append(f"- C{concurrency} · {reason}")
    return "\n".join(lines) + "\n"


def read_timing_overrides(values, concurrency_set):
    overrides = {}
    for value in values:
        size, sep, selection = value.partition(":")
        require(sep and size.isdecimal() and int(size) in concurrency_set, f"Invalid timing rank setting: {value}")
        ranks = set()
        for part in selection.split(","):
            low, dash, high = part.partition("-")
            require(low.isdecimal() and (not dash or high.isdecimal()), f"Invalid timing rank range: {part}")
            start, stop = int(low), int(high) if dash else int(low)
            require(0 <= start <= stop < RANKS, f"Rank outside TP8 in {part}")
            ranks.update(range(start, stop + 1))
        require(int(size) not in overrides, f"Repeated timing rank override for C{size}")
        overrides[int(size)] = ranks
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Defaults to SESSION/analysis")
    parser.add_argument("--timing-ranks", action="append", default=[], metavar="C:RANKS",
                        help="Use the same available ranks in both arms, e.g. 32:1-7. Omitted ranks must lack raw device streams.")
    args = parser.parse_args()
    session = args.session.resolve()
    output = (args.output or session / "analysis").resolve()
    protocol, pids = validate_protocol(session)
    prompts = read_json(session / "prompt_manifest.json")
    pairs = read_json(session / "pairs.json")
    require(set(pairs) == {str(n) for n in protocol["concurrency"]}, "Pair index differs from session protocol")
    require(len(prompts) == max(protocol["concurrency"]), "Incomplete source prompt manifest")
    raw_arms = [session / f"c{n:04d}" for n in protocol["concurrency"]]
    require(output != session and not any(output.is_relative_to(path) for path in raw_arms),
            "Analysis output must be separate from the capture inputs")

    overrides = read_timing_overrides(args.timing_ranks, set(protocol["concurrency"]))
    route_calls, calls, cycles, critical, comparison, layers = [], [], [], [], [], []
    rejected = {}
    coverage = {}
    errors = False
    for concurrency in sorted(protocol["concurrency"]):
        pair = pairs[str(concurrency)]
        if pair.get("paired") is not True:
            rejected[concurrency] = f"采集状态 {json.dumps(pair, ensure_ascii=False)}"
            continue
        try:
            require(all(pair.get(arm) == "complete" for arm in ARMS), "Pair status is inconsistent")
            pair_root = session / f"c{concurrency:04d}"
            timing = overrides.get(concurrency, set(range(RANKS)))
            baseline, skip50 = [read_arm(pair_root / arm, concurrency, protocol, pids, prompts, timing) for arm in ARMS]
            require(np.array_equal(baseline[3], skip50[3]), "Expert placement changed between conditions")
            local_routes = baseline[0] + skip50[0]
            local_calls = baseline[1] + skip50[1]
            local_cycles = baseline[2] + skip50[2]
            paired, layer_rows, max_rank = summarize_case(concurrency, protocol["capture_steps"] - 1,
                                                         local_routes, local_calls, local_cycles, timing)
        except (ValueError, KeyError, OSError, sqlite3.DatabaseError) as error:
            rejected[concurrency] = str(error)
            print(f"C{concurrency}: validation failed: {error}", flush=True)
            errors = True
            continue
        coverage[concurrency] = sorted(timing)
        route_calls.extend(local_routes)
        calls.extend(local_calls)
        cycles.extend(local_cycles)
        critical.extend(max_rank)
        comparison.extend(paired)
        layers.extend(layer_rows)
        print(f"C{concurrency}: matched {len(local_calls)} Target FFNs across {len(timing)}/{RANKS} ranks", flush=True)

    require(calls, f"No verified paired captures: {rejected}")
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("expert_work_calls", route_calls), ("matched_calls", calls), ("rank_cycles", cycles),
                       ("paired_summary", comparison), ("paired_layers", layers)):
        write_csv(output / f"{name}.csv", rows)
    write_csv(output / "critical_rank_cycles.csv", critical, list(cycles[0]))
    write_text(output / "report.md", render_report(session, protocol, comparison, rejected, coverage))
    write_text(output / "analysis.json", json.dumps({
        "completed": True, "session": str(session), "concurrencies": sorted({row["concurrency"] for row in calls}),
        "rejected": rejected, "worker_pids": pids, "first_tile_rows": 64, "outer_tile_m": 128,
        "timing_ranks": coverage, "expert_work_calls": len(route_calls), "matched_calls": len(calls),
        "rank_cycles": len(cycles), "validation_errors": errors,
    }, ensure_ascii=False, indent=2) + "\n")
    return int(errors)


if __name__ == "__main__":
    raise SystemExit(main())
