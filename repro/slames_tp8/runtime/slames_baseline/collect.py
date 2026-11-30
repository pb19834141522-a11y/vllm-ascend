"""Future NPU entry point. Default invocation only describes the prepared run."""

import argparse
import json
import os
from pathlib import Path

from .data import ROOT
from .io import read_jsonl, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-model", action="store_true")
    parser.add_argument("--limit", type=int, default=8, choices=range(1, 101))
    parser.add_argument("--output", type=Path, default=ROOT / "runs/baseline_smoke")
    args = parser.parse_args()
    settings = json.loads((ROOT / "configs/baseline_capture.json").read_text())
    records = read_jsonl(ROOT / "data/calibration.jsonl")[: args.limit]
    if not args.run_model:
        print(
            json.dumps(
                {
                    "status": "prepared_only; no model imports or NPU initialization",
                    "samples": len(records),
                    "output": str(args.output),
                    "requires": "eight free selected chips; fresh resource check",
                    "engine": settings,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",")
    if (
        len(devices) != 8
        or len(set(devices)) != 8
        or any(not device.isdigit() or not 0 <= int(device) < 16 for device in devices)
    ):
        raise RuntimeError(
            "Explicitly select eight checked physical chips before startup"
        )
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise RuntimeError("Baseline collector requires the V2 runner")
    if args.output.exists():
        raise FileExistsError(
            "Use a fresh output directory; captures cannot be overwritten"
        )
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    for filename, field in [
        ("tokenizer.json", "tokenizer_sha256"),
        ("config.json", "model_config_sha256"),
    ]:
        if sha256_file(Path(settings["model"]) / filename) != manifest[field]:
            raise ValueError(
                f"Runtime model file differs from frozen dataset: {filename}"
            )
    if (
        sha256_file(ROOT / "data/calibration.jsonl")
        != manifest["files"]["calibration"]["sha256"]
    ):
        raise ValueError("Calibration split differs from its frozen hash")
    args.output.mkdir(parents=True)
    # All model/torch/vLLM imports remain below the explicit launch gate.
    from vllm import LLM, SamplingParams

    from .verify import verify_sample

    llm = LLM(**settings)
    llm.collective_rpc("slames_baseline_setup", args=(str(args.output),))
    write_json(
        args.output / "run.json",
        {
            "config": settings,
            "dataset_manifest_sha256": sha256_file(ROOT / "data/manifest.json"),
            "sample_ids": [r["sample_id"] for r in records],
            "free_generation_evaluation": False,
            "numerical_model_checks": "not implied by successful file capture",
        },
    )
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
    for record in records:
        llm.collective_rpc("slames_baseline_arm", args=(record,))
        write_json(args.output / record["sample_id"] / "sample.json", record)
        generated = llm.generate(
            [{"prompt_token_ids": record["full_token_ids"]}],
            sampling,
            use_tqdm=False,
        )
        states = llm.collective_rpc("slames_baseline_status")
        write_json(args.output / record["sample_id"] / "worker_states.json", states)
        # The continuation token is diagnostic only and is never an answer score.
        write_json(
            args.output / record["sample_id"] / "discarded_continuation.json",
            {
                "token_ids": generated[0].outputs[0].token_ids,
                "usage": "discarded; triggers teacher-forcing prefill only",
            },
        )
        verify_sample(args.output, record)
    # Exceptions propagate immediately, preserving partial files and traceback.
    # Do not issue additional RPCs to workers after a possibly fatal forward.
    llm.collective_rpc("slames_baseline_teardown")


if __name__ == "__main__":
    main()
