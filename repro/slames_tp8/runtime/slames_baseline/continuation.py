"""Continue acceptance work with the already loaded calibration model."""

import importlib
import json
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from .io import sha256_file, write_json


def continue_if_requested(llm, output, samples):
    request = output / "continuation.json"
    if not request.exists():
        return
    config = json.loads(request.read_text())
    if config.get("enabled") is not True:
        return
    directory = output / "continuation"
    work_output = Path(config.get("experiment_output", str(output)))
    directory.mkdir(exist_ok=True)
    commands = directory / "commands"
    commands.mkdir(exist_ok=True)
    last_check = None

    def publish(value):
        state = {
            **value,
            "active_session": str(output),
            "experiment_output": str(work_output),
            "last_check": last_check,
        }
        write_json(directory / "status.json", state)
        write_json(work_output / "pipeline_status.json", state)

    deadline = time.monotonic() + config.get("maximum_hours", 24) * 3600
    # Calibration has finished. Disable its route intervention while retaining
    # the weights and the worker extension for the following acceptance checks.
    if config.get("calibration_runtime", True):
        llm.collective_rpc("slames_calibration_mode", args=("idle",))
    write_json(
        directory / "started.json",
        {
            "at_utc": datetime.now(UTC).isoformat(),
            "request": config,
            "request_sha256": sha256_file(request),
            "model_reused": True,
            "calibration_and_threshold_files_frozen": True,
        },
    )
    while time.monotonic() < deadline:
        pending = [
            path
            for path in sorted(commands.glob("*.json"))
            if not (directory / "results" / path.name).exists()
        ]
        if not pending:
            publish(
                {
                    "phase": "model_resident_awaiting_next_check",
                    "at_utc": datetime.now(UTC).isoformat(),
                    "seconds_before_lease_expires": int(deadline - time.monotonic()),
                },
            )
            time.sleep(2)
            continue
        command = pending[0]
        spec = json.loads(command.read_text())
        if spec.get("action") == "release":
            write_json(
                directory / "results" / command.name,
                {"phase": "released", "at_utc": datetime.now(UTC).isoformat()},
            )
            publish(
                {
                    "phase": "released_for_handoff",
                    "at_utc": datetime.now(UTC).isoformat(),
                }
            )
            return
        module_name = spec["module"]
        if not module_name.startswith("slames_baseline."):
            raise ValueError("Continuation commands must use experiment modules")
        publish(
            {
                "phase": "executing_next_check",
                "command": command.name,
                "module": module_name,
                "at_utc": datetime.now(UTC).isoformat(),
            },
        )
        start = time.monotonic()
        try:
            module = importlib.import_module(module_name)
            module = importlib.reload(module)
            fingerprint = sha256_file(module.__file__)
            result = getattr(module, spec.get("function", "run"))(
                llm, work_output, samples, **spec.get("kwargs", {})
            )
            record = {
                "phase": "complete",
                "result": result,
                "module_sha256": fingerprint,
                "seconds": time.monotonic() - start,
            }
        except Exception as error:
            record = {
                "phase": "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
                "seconds": time.monotonic() - start,
                "model_retained_for_investigation": True,
            }
            print(record["traceback"], flush=True)
        write_json(directory / "results" / command.name, record)
        last_check = {
            "command": command.name,
            "phase": record["phase"],
            "error": record.get("error"),
        }
    publish(
        {"phase": "resident_lease_expired", "at_utc": datetime.now(UTC).isoformat()},
    )
