"""Guard the assigned eight devices; preserve the explicitly approved context on card 8."""

import argparse
import os
import json
import re
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    args = parser.parse_args()
    info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=25)
    args.output.write_text(info)
    board = None
    devices = {}
    slots = {}
    processes = {}
    for line in info.splitlines():
        if match := re.match(r"^\|\s*(\d+)\s+Ascend\S*\s*\|\s*(\S+)", line):
            board, health = int(match[1]), match[2]
        elif match := re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*[0-9a-fA-F]+:", line):
            slot, physical = int(match[1]), int(match[2])
            memory = re.search(r"(\d+)\s*/\s*(65536)\s*\|", line)
            if board is not None and memory:
                devices[physical] = {"health": health, "used_mib": int(memory[1])}
                slots[board, slot] = physical
        elif match := re.match(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*(\d+)\s*\|\s*\S+\s*\|\s*(\d+)", line):
            physical = slots.get((int(match[1]), int(match[2])))
            processes.setdefault(physical, []).append((int(match[3]), int(match[4])))

    blocked = []
    selected = {}
    visible = tuple(map(int, os.environ.get("TP8_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")))
    if len(visible) != 8 or len(set(visible)) != 8:
        raise ValueError("Expected eight distinct device IDs")
    for device in visible:
        reading = devices.get(device, {})
        selected[device] = {**reading, "processes": processes.get(device, [])}
        if reading.get("health") != "OK":
            blocked.append(f"device {device} health")
        if reading.get("used_mib", 65536) > (1 - args.memory_fraction) * 65536:
            blocked.append(f"device {device} HBM above the requested startup headroom")
        for pid, mib in processes.get(device, []):
            blocked.append(f"device {device} has process {pid} ({mib} MiB)")
    print(json.dumps({
        "selected": selected,
        "blocked": blocked,
    }, indent=2))
    if blocked:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
