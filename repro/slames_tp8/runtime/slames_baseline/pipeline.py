"""Monitor ordinary-generation experiments and hand off prepared TP8 workers."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from .data import ROOT
from .evaluation import configurations
from .io import sha256_file, write_json


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def prepared(session):
    ranks = [load(session / "admission" / f"rank_{rank:02d}.json") for rank in range(8)]
    if not all(ranks):
        return False
    for rank, record in enumerate(ranks):
        if record.get("rank") != rank:
            raise ValueError("Prepared worker rank mapping is inconsistent")
        try:
            os.kill(record["pid"], 0)
        except ProcessLookupError:
            raise RuntimeError("A prepared worker exited before admission") from None
    return True


def launch(experiment, directory, condition, devices):
    session = directory / condition["name"]
    session.mkdir(parents=True, exist_ok=True)
    write_json(
        session / "continuation.json",
        {
            "enabled": True,
            "maximum_hours": 24,
            "experiment_output": str(experiment),
            "calibration_runtime": False,
        },
    )
    for name in ("implementation.json", "cpu_checks.json"):
        source = ROOT / "provenance" / name
        target = session / "provenance" / name
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            target.write_bytes(source.read_bytes())
    if not (session / "status.json").exists():
        log = session.with_suffix(".launcher.log").open("xb")
        process = subprocess.Popen(
            [
                "bash",
                str(ROOT / "scripts/start_prepared_generation.sh"),
                str(session),
                devices,
                str(experiment),
                condition["name"],
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        write_json(
            session / "launcher.json",
            {"pid": process.pid, "at_utc": datetime.now(UTC).isoformat()},
        )
        log.close()
    return session


def handoff(current, following, devices, publish):
    if (following / "admission/admitted.json").exists():
        # A controller restart can occur after admission but before its next
        # heartbeat. Do not mistake the new model's own HBM for another job.
        if not prepared(following):
            raise RuntimeError("Previously admitted model no longer has eight workers")
        return
    deadline = time.monotonic() + 480
    while not prepared(following):
        status = load(following / "status.json")
        if status.get("phase") == "failed" or time.monotonic() >= deadline:
            raise RuntimeError(
                f"Next model failed to prepare; current model retained: {status}"
            )
        publish(
            "preparing_next_model",
            current=str(current),
            following=str(following),
            prepared_ranks=len(list((following / "admission").glob("rank_*.json"))),
        )
        time.sleep(3)
    # A completed experiment retains its model until all eight new workers
    # have finished CPU preparation. Never terminate unrelated processes.
    command = current / "continuation/commands/999_release_to_next.json"
    write_json(command, {"action": "release"})
    publish("handoff_in_progress", current=str(current), following=str(following))
    deadline = time.monotonic() + 120
    environment = os.environ.copy()
    environment.update(
        {"ASCEND_RT_VISIBLE_DEVICES": devices, "SLAMES_ALLOW_SHARED_VALIDATION": "1"}
    )
    attempts = []
    while time.monotonic() < deadline:
        # Account for delayed HBM cleanup after the old workers exit. Every
        # attempt checks all selected chips and never evicts other jobs.
        check = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/check_selected_devices.py"),
                str(following / "devices_admission.json"),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=40,
        )
        attempts.append(
            {
                "at_utc": datetime.now(UTC).isoformat(),
                "exit_code": check.returncode,
                "stdout": check.stdout,
                "stderr": check.stderr,
            }
        )
        write_json(following / "admission_attempts.json", attempts)
        if check.returncode == 0:
            write_json(
                following / "admission/admitted.json",
                {
                    "at_utc": datetime.now(UTC).isoformat(),
                    "devices": devices,
                    "preflight_sha256": sha256_file(
                        following / "devices_admission.json"
                    ),
                },
            )
            return
        time.sleep(2)
    write_json(
        following / "admission/cancel.json",
        {"reason": "Health or occupancy admission failed"},
    )
    raise RuntimeError("Next model was not admitted: occupancy/health checks failed")


def post_checks(experiment, current, condition, publish):
    checks = []
    if not load(current / "generation_acceptance/summary.json").get("passed"):
        checks.append(
            ("010_generation_acceptance.json", "slames_baseline.generation_acceptance")
        )
    if condition["target"] in (None, 50):
        checks.append(
            ("100_representative_profiling.json", "slames_baseline.profiling")
        )
    for filename, module in checks:
        result = current / "continuation/results" / filename
        if not result.exists():
            write_json(
                current / "continuation/commands" / filename,
                {
                    "module": module,
                    "kwargs": {"session": str(current), "condition": condition},
                },
            )
        deadline = time.monotonic() + 900
        while not result.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Post-experiment check timed out: {module}")
            publish(
                "post_experiment_check",
                current=str(current),
                condition=condition,
                check=module,
            )
            time.sleep(3)
        if load(result).get("phase") != "complete":
            raise RuntimeError(
                f"Post-experiment check requires investigation: {load(result)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-output", required=True, type=Path)
    parser.add_argument("--initial-session", required=True, type=Path)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    experiment = args.experiment_output
    directory = experiment / "evaluation_20261106"
    directory.mkdir(exist_ok=True)
    controller_lock = (directory / "controller.lock").open("a")
    try:
        fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("The evaluation controller is already running") from None
    previous = (
        load(experiment / "evaluation_pipeline_status.json") if args.resume else {}
    )
    completed = previous.get("completed_configurations", [])

    def publish(phase, **extra):
        write_json(
            experiment / "evaluation_pipeline_status.json",
            {
                "phase": phase,
                "at_utc": datetime.now(UTC).isoformat(),
                "controller_pid": os.getpid(),
                "completed_configurations": completed,
                "devices": args.devices,
                **extra,
            },
        )

    current = Path(previous.get("current", str(args.initial_session)))
    try:
        graph = load(args.initial_session / "acceptance_retry/summary.json")
        instrumentation = load(
            experiment / "performance_instrumentation_check/summary.json"
        )
        if not graph.get("passed") or not instrumentation.get("passed"):
            raise ValueError("Graph and performance instrumentation checks must pass")
        # Each new model validates generation before scoring. Complete the
        # ordinary half before loading the first speculative configuration.
        for condition in configurations():
            if condition["name"] in completed:
                continue
            following = launch(experiment, directory, condition, args.devices)
            if following != current:
                handoff(current, following, args.devices, publish)
            current = following
            while True:
                status = load(current / "status.json")
                publish(
                    "configuration_running",
                    current=str(current),
                    condition=condition,
                    observed_status=status,
                )
                if status.get("phase") == "configuration_complete":
                    post_checks(experiment, current, condition, publish)
                    completed.append(condition["name"])
                    from .report import generate

                    generate(experiment)
                    break
                if status.get("phase") in ("failed", "configuration_failed"):
                    raise RuntimeError(
                        f"Configuration requires investigation: {status}"
                    )
                control = load(current / "continuation/status.json")
                if (control.get("last_check") or {}).get("phase") == "failed":
                    raise RuntimeError(
                        f"Recovery or acceptance control failed: {control}"
                    )
                time.sleep(5)
        publish(
            "analysis_running",
            current=str(current),
        )
        environment = os.environ.copy()
        environment.update(
            {
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                "ASCEND_RT_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "PYTHONPATH": str(ROOT),
            }
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "slames_baseline.risk_diagnostic",
                "--experiment-output",
                str(experiment),
            ],
            env=environment,
            check=True,
            timeout=600,
        )
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/analyse_profiles.py"),
                "--experiment-output",
                str(experiment),
            ],
            env=environment,
            check=True,
            timeout=7200,
        )
        subprocess.run(
            [
                str(ROOT / ".plot_venv/bin/python"),
                str(ROOT / "scripts/plot_results.py"),
                "--experiment-output",
                str(experiment),
            ],
            env=environment,
            check=True,
            timeout=120,
        )
        publish(
            "quality_and_performance_matrix_complete_model_retained",
            current=str(current),
            report=str(experiment / "REPORT.md"),
            next_step="Review the complete report and retained failures",
        )
    except Exception as error:
        import traceback

        publish(
            "needs_investigation",
            current=str(current),
            error=str(error),
            traceback=traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
