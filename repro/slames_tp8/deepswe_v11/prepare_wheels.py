"""Fetch or verify the frozen amd64 Python wheelhouse from PyPI."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(output, verify_only):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "reference/agent_wheels.json").read_text())
    for entry in manifest:
        name, version, filename, digest = (entry[k] for k in ("name", "version", "file", "sha256"))
        path = output / filename
        if path.is_file() and sha256(path) == digest:
            continue
        if verify_only:
            raise ValueError(f"Missing or changed wheel: {path}")
        url = f"https://pypi.org/pypi/{quote(name, safe='')}/{quote(version, safe='')}/json"
        with urlopen(url, timeout=60) as source:
            candidates = json.load(source)["urls"]
        wheel, = [item for item in candidates
                  if item["filename"] == filename and item["digests"]["sha256"] == digest]
        partial = path.with_suffix(".part")
        try:
            with urlopen(wheel["url"], timeout=60) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target)
            if sha256(partial) != digest:
                raise ValueError(f"Wheel download hash mismatch: {filename}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
        print(f"Verified {filename}", flush=True)
    listed = {row["file"] for row in manifest}
    if extras := {p.name for p in output.glob("*.whl")} - listed:
        raise ValueError(f"Unexpected wheels in the managed directory: {sorted(extras)}")
    print(f"Verified {len(manifest)} wheel files in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    prepare(args.output, args.verify_only)


if __name__ == "__main__":
    main()
