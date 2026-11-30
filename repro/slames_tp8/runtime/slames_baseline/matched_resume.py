"""Resume the paired acquisition after investigating a recording failure."""

import importlib
import json
import runpy
import shutil
import time

from .data import ROOT


def run(llm, output, samples):
    from . import sharegpt_metrics
    from .matched_profile import worker_control
    from .rpc import call

    engine = llm.llm_engine
    outstanding = list(engine.output_processor.request_states)
    if outstanding:
        engine.abort_request(outstanding, internal=True)
    call(llm, worker_control, args=("cleanup",))
    archive = output / f"attempts/resident_retry_{int(time.time())}"
    archive.mkdir(parents=True)
    for name in ("controls", "status.json", "postprocess_result.json"):
        path = output / name
        if path.exists():
            shutil.move(str(path), str(archive / name))
    importlib.reload(sharegpt_metrics)
    driver = runpy.run_path(str(ROOT / "scripts/run_matched_sharegpt.py"))
    records = json.loads((output / "sample_manifest.json").read_text())
    driver["run_loaded"](llm, output, records)
    return {"phase": "measurement_and_profiles_complete"}
