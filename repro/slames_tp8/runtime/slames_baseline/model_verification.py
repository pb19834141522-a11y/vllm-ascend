"""Verify relocated copies of the frozen model and record the checked files."""

import json
from pathlib import Path

from .io import sha256_file, write_json


def file_state(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def verify_weights(model, metadata, destination):
    model = Path(model).resolve()
    original = json.loads((metadata / "weight_inventory.json").read_text())
    expected = json.loads((metadata / "model_sha256.json").read_text())
    if expected.keys() != original["referenced_files"].keys():
        raise ValueError("Weight digest inventory does not cover the frozen model")
    if sha256_file(model / "model.safetensors.index.json") != original["index_sha256"]:
        raise ValueError("Model weight index does not match the frozen model")
    files = {}
    for index, (name, (size, digest)) in enumerate(expected.items(), 1):
        path = model / name
        before = file_state(path)
        if before[2] != size or size != original["referenced_files"][name]["bytes"]:
            raise ValueError(f"Unexpected model weight size: {name}")
        print(f"[{index}/{len(expected)}] {name}", flush=True)
        if sha256_file(path) != digest or file_state(path) != before:
            raise ValueError(f"Model weight digest mismatch or file changed: {name}")
        files[name] = before
    write_json(destination, {"model": str(model), "files": files})


def check_verified_weights(model, inputs, original):
    stamp = inputs / "verified_weights.json"
    if not stamp.is_file():
        raise ValueError(f"Model weights have not been verified. Expected {stamp}")
    verified = json.loads(stamp.read_text())
    if str(model.resolve()) != verified["model"] or verified["files"].keys() != original.keys():
        raise ValueError(f"Model path or weight set changed since verification: {stamp}")
    for name, facts in original.items():
        state = file_state(model / name)
        if state[2] != facts["bytes"] or state != verified["files"][name]:
            raise ValueError(f"Model weight changed after verification: {name}")
