"""Materialize the exact 320 measured and 32 warmup ShareGPT prompts."""

import argparse
import hashlib
import json
from pathlib import Path


REFERENCE = Path(__file__).resolve().parent / "reference/frozen_prompts.json"
FILENAMES = ("sample_manifest.json", "warmup_prompts.json")


def prepare(dataset, output):
    manifest = json.loads(REFERENCE.read_text())
    with dataset.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != manifest["dataset_sha256"]:
        raise ValueError(f"Unexpected source ShareGPT SHA-256: {digest}")
    with dataset.open(encoding="utf-8") as source:
        raw = json.load(source)
    payloads = {}
    for filename in FILENAMES:
        reference = manifest[filename]
        rows = reference["rows"]
        for row in rows:
            prompt = raw[row.pop("source_index")]["conversations"][0]["value"]
            encoded = json.dumps(prompt, ensure_ascii=False, separators=(",", ":")).encode()
            if hashlib.sha256(encoded).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"Prompt {row['request_id']} differs from the archived text")
            row["prompt"] = prompt
        content = (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()
        if hashlib.sha256(content).hexdigest() != reference["sha256"]:
            raise ValueError(f"Generated {filename} differs from the measured run")
        payloads[filename] = content
    output.mkdir(parents=True, exist_ok=True)
    for filename, content in payloads.items():
        path = output / filename
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Choose a new inputs directory: {path}")
    for filename, content in payloads.items():
        destination = output / filename
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(destination)
        print(f"{len(manifest[filename]['rows']):3d}  {manifest[filename]['sha256']}  {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.output)


if __name__ == "__main__":
    main()
