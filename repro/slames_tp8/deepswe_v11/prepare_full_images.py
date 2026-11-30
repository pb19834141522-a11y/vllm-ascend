"""Freeze official ECR manifests, then prepare a bounded batch on the local host."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import tomllib
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "upstream/deep-swe/tasks"
REPOSITORY = "d3j8x8q7/swe-bench-202605"
ORIGIN = "public.ecr.aws"
GIB = 1 << 30
ACCEPT = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))
ABI_REFERENCE = (
    ROOT / "reference/python_abi.json"
)
ABI_PROBE = """
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import sysconfig

binary = Path(sys.executable).resolve()
libpython = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("INSTSONAME")
print(json.dumps({
    "python": platform.python_version(),
    "bin": str(binary),
    "bin_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    "libpython_sha256": hashlib.sha256(libpython.read_bytes()).hexdigest(),
    "soabi": sysconfig.get_config_var("SOABI"),
    "libc": os.confstr("CS_GNU_LIBC_VERSION"),
    "prefix": sys.base_prefix,
    "uid": os.geteuid(),
    "home": os.environ["HOME"],
}))
"""


def official_tasks():
    tasks = {}
    for path in sorted(TASKS.glob("*/task.toml")):
        name = path.parent.name
        image = tomllib.loads(path.read_text())["environment"]["docker_image"]
        if not re.fullmatch(re.escape(f"{ORIGIN}/{REPOSITORY}:") + r"[a-z0-9.-]+", image):
            raise ValueError(f"Unexpected official image for {name}: {image}")
        tasks[name] = image
    if len(tasks) != 113:
        raise ValueError(f"Expected fixed DeepSWE v1.1 task set, found {len(tasks)}")
    return tasks


def read_json(url, *, token=None):
    headers = {"Accept": ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers), timeout=20) as response:
                body = response.read()
                digest = "sha256:" + hashlib.sha256(body).hexdigest()
                expected = response.headers.get("Docker-Content-Digest")
            if expected and expected != digest:
                raise ValueError("ECR returned an unexpected content digest")
            return json.loads(body), digest
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def collect_manifest(task, image, token):
    base = f"https://{ORIGIN}/v2/{REPOSITORY}"
    tag = image.split(":", 1)[1]
    manifest, digest = read_json(f"{base}/manifests/{tag}", token=token)
    if "manifests" in manifest:
        amd64 = [
            item["digest"]
            for item in manifest["manifests"]
            if item.get("platform", {}).get("os") == "linux"
            and item.get("platform", {}).get("architecture") == "amd64"
        ]
        if len(amd64) != 1:
            raise ValueError(f"{task}: expected one linux/amd64 image")
        manifest, digest = read_json(f"{base}/manifests/{amd64[0]}", token=token)
        if digest != amd64[0]:
            raise ValueError(f"{task}: manifest index digest mismatch")
    config_id = manifest["config"]["digest"]
    config, config_digest = read_json(f"{base}/blobs/{config_id}", token=token)
    if config_digest != config_id or (
        config.get("os"), config.get("architecture")
    ) != ("linux", "amd64"):
        raise ValueError(f"{task}: unexpected config digest or platform")
    layers = {layer["digest"]: layer["size"] for layer in manifest["layers"]}
    return {
        "task": task,
        "image": image,
        "manifest": f"{ORIGIN}/{REPOSITORY}@{digest}",
        "id": config_id,
        "layers": layers,
        "compressed_bytes": sum(layers.values()),
    }


def write_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inventory(path):
    if path.exists():
        raise FileExistsError(f"Keep existing frozen inventory; choose another path: {path}")
    tasks = official_tasks()
    params = urlencode({"service": ORIGIN, "scope": f"repository:{REPOSITORY}:pull"})
    credentials, _ = read_json(f"https://{ORIGIN}/token/?{params}")
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            task: executor.submit(collect_manifest, task, image, credentials["token"])
            for task, image in tasks.items()
        }
        records = {task: future.result() for task, future in futures.items()}
    layers = {digest: size for row in records.values() for digest, size in row["layers"].items()}
    write_atomic(path, records)
    print(f"{len(records)} verified official manifests; {sum(layers.values()) / GIB:.1f} GiB unique compressed layers")


def docker(*args, timeout=60, capture=True, check=True):
    return subprocess.run(
        ["docker", *args], timeout=timeout, check=check, capture_output=capture, text=True,
    )


def inspect_image(name):
    process = docker("image", "inspect", name, check=False)
    if process.returncode:
        if "No such image" in process.stderr or "No such object" in process.stderr:
            return None
        raise RuntimeError(f"Docker image inspection failed for {name}: {process.stderr.strip()}")
    return json.loads(process.stdout)[0]


def verify_image(image, record):
    if not image or (
        image["Id"], image["Os"], image["Architecture"]
    ) != (record["id"], "linux", "amd64"):
        raise RuntimeError(f"Official image ID/platform mismatch for {record['task']}")


def prepare_task(record, docker_root, reserve, probe_only):
    tag = record["image"]
    inspected = inspect_image(tag)
    if inspected is None:
        if probe_only:
            raise RuntimeError(f"Requested cached image is absent: {tag}")
        free = shutil.disk_usage(docker_root).free
        if free - record["compressed_bytes"] * 4 < reserve:
            raise RuntimeError(f"Disk headroom too low before {record['task']}: {free / GIB:.0f} GiB free")
        docker("pull", record["manifest"], timeout=1800, capture=False)
        verify_image(inspect_image(record["manifest"]), record)
        inspected = inspect_image(tag)
        if inspected is None:
            docker("tag", record["manifest"], tag)
            inspected = inspect_image(tag)
    verify_image(inspected, record)
    suffix = hashlib.sha256(record["task"].encode()).hexdigest()[:12]
    probe = docker(
        "run", "--rm", "--network", "none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--name", f"p00948912-deepswe-abi-{suffix}",
        "--entrypoint", "/usr/local/bin/python3", record["id"], "-I", "-c", ABI_PROBE,
        timeout=90,
    )
    return {
        "image": tag,
        "id": inspected["Id"],
        "manifest": record["manifest"],
        "image_size": inspected["Size"],
        "abi": json.loads(probe.stdout),
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }


def prepare(args):
    official = official_tasks()
    records = json.loads(args.inventory.read_text())
    if {task: row["image"] for task, row in records.items()} != official:
        raise ValueError("Frozen image inventory does not match upstream task list")
    reference = json.loads(ABI_REFERENCE.read_text())
    candidates = args.task or list(official)
    if len(candidates) != len(set(candidates)) or not set(candidates) <= set(official):
        raise ValueError("Choose unique official task names")
    selected = candidates[args.offset:args.offset + args.count]
    if not selected:
        raise ValueError("No tasks selected")
    docker_root = Path(docker("info", "--format", "{{.DockerRootDir}}").stdout.strip())
    if not docker_root.is_dir():
        raise RuntimeError("Run preparation on the Docker daemon host")
    reserve = args.min_free_gib * GIB
    args.state.parent.mkdir(parents=True, exist_ok=True)
    with args.state.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(args.state.read_text()) if args.state.exists() else {}
        for task in selected:
            free = shutil.disk_usage(docker_root).free
            if free < reserve:
                raise RuntimeError(f"Docker has {free / GIB:.1f} GiB free before {task}; "
                                   f"require {args.min_free_gib} GiB")
            row = prepare_task(records[task], docker_root, reserve, args.probe_only)
            row["compatible"] = row["abi"] == reference
            state[task] = row
            write_atomic(args.state, state)
            print(f"{task}: {row['id']} compatible={row['compatible']}", flush=True)
            if not row["compatible"]:
                raise RuntimeError(f"Do not use the shared agent venv on {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("inventory", help="Read public manifests only")
    plan.add_argument("--out", type=Path, required=True)
    batch = commands.add_parser("prepare", help="Prepare selected task images on the Docker host")
    batch.add_argument("--inventory", type=Path, required=True)
    batch.add_argument("--state", type=Path, required=True)
    batch.add_argument("--task", action="append")
    batch.add_argument("--offset", type=int, default=0)
    batch.add_argument("--count", type=int, default=6)
    batch.add_argument("--min-free-gib", type=int, default=900)
    batch.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    if args.command == "inventory":
        inventory(args.out)
    else:
        if args.offset < 0 or args.count < 1 or args.min_free_gib < 0:
            parser.error("offset and min-free-gib must be nonnegative and count positive")
        prepare(args)


if __name__ == "__main__":
    main()
