"""Recreate the measured ShareGPT wave and frozen calibration inputs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from slames_baseline.data import NativeChatTokenizer, prepare_dataset
from slames_baseline.io import sha256_file
from slames_baseline.model_verification import verify_weights


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "runtime/provenance"


def prepare_sharegpt(source, output):
    manifest = json.loads((METADATA / "sharegpt_wave1.json").read_text())
    if sha256_file(source) != manifest["dataset_sha256"]:
        raise ValueError("Source ShareGPT file differs from the archived dataset")
    data = json.loads(source.read_bytes())
    temporary = output.with_suffix(".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for index, (source_index, input_tokens, digest) in enumerate(manifest["rows"]):
                prompt = data[source_index]["conversations"][0]["value"]
                if hashlib.sha256(prompt.encode()).hexdigest() != digest:
                    raise ValueError(f"ShareGPT prompt {index} has changed")
                row = dict(
                    split="measurement", wave=1, index_in_wave=index,
                    source_index=source_index, input_tokens=input_tokens,
                    prompt_sha256=digest, prompt=prompt,
                )
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        if sha256_file(temporary) != manifest["wave_pool_sha256"]:
            raise ValueError("Generated ShareGPT pool differs from the measured wave")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_calibration(source, model, vllm, output):
    manifest = json.loads((ROOT / "runtime/data/manifest.json").read_text())
    if sha256_file(source) != manifest["source_sha256"]:
        raise ValueError("GSM8K train.jsonl differs from the frozen calibration source")
    if (output / "calibration.jsonl").exists():
        raise FileExistsError("Choose a new calibration directory to rebuild the inputs")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        staging = Path(directory)
        data = prepare_dataset(NativeChatTokenizer(model, vllm), source, staging)
        for name, expected in manifest["files"].items():
            if data["files"][name]["sha256"] != expected["sha256"]:
                raise ValueError(f"Generated {name} split differs from the frozen calibration input")
        for key in ("model_config_sha256", "tokenizer_sha256", "formatter_sha256"):
            if data[key] != manifest[key]:
                raise ValueError(f"Frozen calibration fingerprint differs: {key}")
        (staging / "calibration.jsonl").replace(output / "calibration.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    sharegpt = subcommands.add_parser("sharegpt")
    sharegpt.add_argument("dataset", type=Path)
    sharegpt.add_argument("output", type=Path)
    calibration = subcommands.add_parser("calibration")
    for name in ("train", "model", "vllm", "output"):
        calibration.add_argument(name, type=Path)
    weights = subcommands.add_parser("weights")
    weights.add_argument("model", type=Path)
    weights.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "sharegpt":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prepare_sharegpt(args.dataset, args.output)
    elif args.command == "calibration":
        prepare_calibration(args.train, args.model, args.vllm, args.output)
    else:
        verify_weights(args.model, METADATA, args.output)


if __name__ == "__main__":
    main()
