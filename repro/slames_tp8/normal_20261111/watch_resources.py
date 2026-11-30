"""Record selected-card ownership during the bounded profiling acquisition."""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--container", required=True)
parser.add_argument("--devices", required=True)
parser.add_argument("--max-seconds", type=int, default=7200)
args = parser.parse_args()
selected = set(map(int, args.devices.split(",")))
args.output.mkdir(parents=True, exist_ok=True)
deadline = time.monotonic() + args.max_seconds
observations = 0
foreign_observations = 0
while time.monotonic() < deadline:
    processes = subprocess.run(
        ["docker", "top", args.container, "-eo", "pid"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    owned = {int(v) for v in processes.stdout.split() if v.isdecimal()}
    probe = subprocess.run(
        ["npu-smi", "info"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    board = None
    mapping = {}
    foreign = []
    for line in probe.stdout.splitlines():
        if match := re.match(r"^\|\s*(\d+)\s+Ascend\S*\s*\|", line):
            board = int(match[1])
        elif match := re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*[0-9a-fA-F]+:", line):
            slot, device = map(int, match.groups())
            mapping[board, slot] = device
        elif match := re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|", line):
            parent, chip, pid = map(int, match.groups())
            device = mapping.get((parent, chip))
            if device in selected and pid not in owned:
                foreign.append({"device": device, "pid": pid})
    if not selected.issubset(mapping.values()):
        raise RuntimeError("Failed to map all selected logical devices in npu-smi output")
    row = {
        "unix_time": time.time(),
        "monotonic": time.monotonic(),
        "foreign": foreign,
        "probe_exit": probe.returncode,
        "docker_top_exit": processes.returncode,
        "owned_pids": sorted(owned),
        "loadavg": Path("/proc/loadavg").read_text().strip(),
        "npu_smi": probe.stdout,
    }
    observations += 1
    foreign_observations += bool(foreign)
    with (args.output / "resource_history.jsonl").open("a") as output:
        output.write(json.dumps(row) + "\n")
    (args.output / "resource_latest.json").write_text(json.dumps(row, indent=2) + "\n")
    try:
        status = json.loads((args.output / "status.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        status = {}
    if status.get("phase") in {
        "profiles_collected_service_retained",
        "collection_failed_service_retained",
        "end_to_end_complete_service_retained",
        "end_to_end_failed_service_retained",
        "aime_complete_service_retained",
        "aime_failed_service_retained",
    }:
        break
    time.sleep(10)
(args.output / "resource_audit.json").write_text(
    json.dumps(
        {
            "observations": observations,
            "foreign_observations": foreign_observations,
            "service_not_stopped": True,
        },
        indent=2,
    )
    + "\n"
)
