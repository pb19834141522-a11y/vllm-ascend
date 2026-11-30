"""Read-only telemetry for the eight selected chips during the evaluation."""

import argparse
import fcntl
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .io import write_json


def runtime_availability(container, pipeline, now=None):
    """Expose a stopped container or stale heartbeat even when its workers vanish."""
    now = now or datetime.now(UTC)
    observed = {"container": container}
    try:
        result = subprocess.run(
            ["docker", "inspect", "-f", "{{json .State}}", container],
            capture_output=True,
            text=True,
            timeout=12,
            check=True,
        )
        state = json.loads(result.stdout)
        observed["container_state"] = state
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError) as error:
        return {
            **observed,
            "availability": "container_query_failed",
            "error": str(error),
        }
    try:
        age = (now - datetime.fromisoformat(pipeline["at_utc"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        age = None
    observed["pipeline_heartbeat_age_seconds"] = age
    if not state.get("Running"):
        observed["availability"] = "container_not_running"
    elif age is None or age > 90:
        observed["availability"] = "pipeline_heartbeat_stale"
    else:
        observed["availability"] = "container_running_and_heartbeat_fresh"
    return observed


def read_chip(physical):
    board, chip = divmod(physical, 2)
    row = {"physical_device": physical, "board": board, "chip": chip}
    for kind in ("usages", "proc-mem", "health"):
        try:
            result = subprocess.run(
                ["npu-smi", "info", "-t", kind, "-i", str(board), "-c", str(chip)],
                capture_output=True,
                text=True,
                timeout=12,
            )
            row[kind] = {
                "exit_code": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        except subprocess.TimeoutExpired:
            row[kind] = {"error": "query exceeded twelve seconds"}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-output", required=True, type=Path)
    parser.add_argument("--devices", required=True)
    parser.add_argument(
        "--container",
        help="When run on the host, also inspect the experiment container",
    )
    args = parser.parse_args()
    devices = [int(d) for d in args.devices.split(",")]
    if (
        len(devices) != 8
        or len(set(devices)) != 8
        or any(d not in range(16) for d in devices)
    ):
        raise ValueError("Monitor exactly eight distinct selected physical devices")
    directory = args.experiment_output / "resource_telemetry"
    directory.mkdir(exist_ok=True)
    lock = (directory / "monitor.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("The resource monitor is already running") from None
    with (
        (directory / "observations.jsonl").open("a") as stream,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        deadline = time.monotonic() + 36 * 3600
        while time.monotonic() < deadline:
            try:
                state = json.loads(
                    (
                        args.experiment_output / "evaluation_pipeline_status.json"
                    ).read_text()
                )
            except (FileNotFoundError, json.JSONDecodeError):
                state = {}
            sample = {
                "at_utc": datetime.now(UTC).isoformat(),
                "pipeline": state,
                "chips": list(pool.map(read_chip, devices)),
                "actions": "read-only; does not evict or stop any process",
            }
            if args.container:
                sample["runtime_availability"] = runtime_availability(
                    args.container, state
                )
            stream.write(json.dumps(sample) + "\n")
            stream.flush()
            write_json(directory / "latest.json", sample)
            if (
                state.get("phase")
                == "quality_and_performance_matrix_complete_model_retained"
            ):
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
