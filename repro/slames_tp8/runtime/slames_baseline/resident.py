"""Load one native TP8 model for queued recovery and acceptance work."""

import argparse
import json
import os
from pathlib import Path

from .data import ROOT
from .io import read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # A continuation request and queued commands may be staged before loading.
    if (args.output / "run.json").exists():
        raise FileExistsError("Resident model output has already been used")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "status.json", {"phase": "loading"})
    from vllm import LLM

    from .continuation import continue_if_requested

    engine = json.loads(
        (ROOT / "configs/baseline_capture_deterministic_diagnostic.json").read_text()
    )
    engine["worker_extension_cls"] = (
        "slames_baseline.calibration_worker.CalibrationWorkerExtension"
    )
    llm = LLM(**engine)
    try:
        llm.collective_rpc("slames_diagnostic_determinism", args=(True, False))
        continuation = json.loads((args.output / "continuation.json").read_text())
        experiment_output = Path(
            continuation.get("experiment_output", str(args.output))
        )
        llm.collective_rpc(
            "slames_calibration_setup", args=(str(experiment_output / "captures"),)
        )
        write_json(
            args.output / "run.json",
            {"engine": engine, "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"]},
        )
        write_json(args.output / "status.json", {"phase": "resident_recovery"})
        continue_if_requested(
            llm, args.output, read_jsonl(ROOT / "data/calibration.jsonl")
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == "__main__":
    main()
