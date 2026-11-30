"""Export validated native traces as profiler databases for step attribution."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sqlite3


def export_trace(item):
    size, arm, rank, trace = item
    output = trace / "ASCEND_PROFILER_OUTPUT"
    db_files = list(output.glob("ascend_pytorch_profiler_*.db"))
    if not db_files:
        from torch_npu.profiler.profiler import analyse

        analyse(str(trace.resolve()), max_process_number=1, export_type=["db", "text"])
        db_files = list(output.glob("ascend_pytorch_profiler_*.db"))
    if len(db_files) != 1 or db_files[0].stat().st_size == 0:
        raise RuntimeError(f"Expected one nonempty profiler database for {trace}")
    uri = db_files[0].resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as database:
        tables = {row[0] for row in database.execute("SELECT name FROM sqlite_master")}
    has_device_tasks = {"TASK", "COMPUTE_TASK_INFO", "PYTORCH_API", "CANN_API"} <= tables
    result = db_files[0].name if has_device_tasks else "device tasks missing"
    print(f"C{size} {arm} rank {rank}: {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    pairs = json.loads((args.session / "pairs.json").read_text())
    traces = []
    for size, arms in pairs.items():
        for arm in ("baseline", "skip50"):
            if arms.get(arm) != "complete":
                continue
            run = args.session / f"c{int(size):04d}" / arm
            for rank in range(8):
                trace, = (run / f"rank{rank}/profile").glob("*_ascend_pt")
                traces.append((size, arm, rank, trace))
    if not traces:
        parser.error("No completed eight-rank captures")

    if args.jobs == 1:
        for trace in traces:
            export_trace(trace)
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as executor:
            list(executor.map(export_trace, traces))


if __name__ == "__main__":
    main()
