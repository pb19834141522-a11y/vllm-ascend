"""Run the pinned paired DeepSWE benchmark after smoke admission."""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from run_smoke import MODEL_RUNS, ROOT, TASKS, environment, load_model_control, read_json_or_empty, run_arm


ARMS = ("baseline", "skip50_decode")


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def smoke_gate(path, expected, parts=("first", "remaining")):
    for arm in ARMS:
        seen = {}
        for part in parts:
            directory = path / f"{part}_{arm}"
            scores = read_json_or_empty(directory / "rewards.json")
            if not scores:
                return False
            if set(scores) & set(seen) or not all(value in (0, 1) for value in scores.values()):
                raise RuntimeError(f"Invalid smoke results in {directory}")
            if read_json_or_empty(directory / "failures.json"):
                raise RuntimeError(f"Smoke infrastructure failures in {directory}")
            routing = read_json_or_empty(directory / "routing_summary.json")
            if not routing:
                return False
            expected_skip = arm == "skip50_decode"
            if (routing["skipped"][0] != 0 or (routing["skipped"][1] > 0) != expected_skip
                    or (expected_skip and routing["rows"][1] <= 0)):
                raise RuntimeError(f"Smoke routing did not match {arm} in {directory}")
            seen.update(scores)
        if set(seen) != expected:
            raise RuntimeError(f"Expected paired smoke tasks {sorted(expected)} for {arm}, got {sorted(seen)}")
    return True


def check_service(model_control, ready, model_run):
    workers = model_control.rpc("inspect")
    model_control.check_workers(workers)
    identity = sorted((row["rank"], row["pid"]) for row in workers)
    if identity != sorted((row["rank"], row["pid"]) for row in ready["workers"]):
        raise RuntimeError(f"{model_run} workers changed after admission")


def record_progress(run, state, task_ids, **progress):
    state.update(updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **progress)
    save(run / "progress.json", state)
    scores = state["scores"]
    baseline, dynamic = (scores[arm] for arm in ARMS)
    paired = sorted(set(baseline) & set(dynamic))
    summary = {
        "total_tasks": len(task_ids),
        "arms": {
            arm: {
                "resolved": sum(scores[arm].values()),
                "scored": len(scores[arm]),
                "unscored_after_retry": len(state["failures"][arm]),
                "resolved_over_113": sum(scores[arm].values()) / len(task_ids),
            }
            for arm in ARMS
        },
        "paired_scored": len(paired),
        "baseline_correct_dynamic_wrong": sum(baseline[task] == 1 and dynamic[task] == 0 for task in paired),
        "baseline_wrong_dynamic_correct": sum(baseline[task] == 0 and dynamic[task] == 1 for task in paired),
    }
    save(run / "summary.json", summary)
    temporary = run / "tasks.tmp"
    with temporary.open("w", newline="") as file:
        table = csv.writer(file)
        table.writerow(("task", *ARMS, "baseline_infrastructure_failure", "dynamic_infrastructure_failure"))
        for task in task_ids:
            table.writerow((task, baseline.get(task), dynamic.get(task),
                            *(state["failures"][arm].get(task) for arm in ARMS)))
    temporary.replace(run / "tasks.csv")
    print(state["updated"], state["stage"], state.get("batch"), state.get("arm"),
          {arm: len(scores[arm]) for arm in ARMS}, flush=True)


def run_attempts(directory, arm, task_ids, concurrency, model_run):
    results = {}
    failures = {}
    directory.mkdir(parents=True, exist_ok=True)
    for attempt in (1, 2):
        pending = [task for task in task_ids if task not in results]
        if not pending:
            break
        path = directory / f"attempt_{attempt}"
        resume = 0
        while path.exists() and not (path / "routing_summary.json").is_file():
            resume += 1
            path = directory / f"attempt_{attempt}_resume{resume}"
        if (path / "routing_summary.json").is_file():
            scores = read_json_or_empty(path / "rewards.json")
            failures = read_json_or_empty(path / "failures.json")
        else:
            scores, failures = run_arm(arm, path, pending, concurrency=concurrency,
                                       allow_incomplete=True, model_run=model_run)
        if (set(scores) & set(failures) or set(scores) | set(failures) != set(pending)
                or not all(value in (0, 1) for value in scores.values())):
            raise RuntimeError(f"Incomplete attempt bookkeeping in {path}")
        results.update(scores)
    return results, failures


def prepare_batch(batch, inventory, state_path, log_path, min_free_gib):
    command = [
        sys.executable, str(ROOT / "prepare_full_images.py"), "prepare",
        "--inventory", str(inventory), "--state", str(state_path),
        "--count", str(len(batch)), "--min-free-gib", str(min_free_gib),
    ]
    for task in batch:
        command.extend(("--task", task))
    with log_path.open("a") as log:
        subprocess.run(command, cwd=ROOT, env=environment(), stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def remove_finished_agent_images(batch_dir, task_ids, log_path):
    """Reclaim reproducible Compose agent images after both arms are recorded."""
    tags = set()
    for arm in ARMS:
        for attempt in (batch_dir / arm).glob("attempt_*"):
            if not (attempt / "routing_summary.json").is_file():
                continue
            for task, outcome in read_json_or_empty(attempt / "outcomes.json").items():
                trial = Path(outcome["trial_path"])
                if (task not in task_ids or trial.parent != attempt / "agent"
                        or not (trial / "result.json").is_file()):
                    continue
                name = read_json_or_empty(trial / "config.json").get("trial_name")
                if name == trial.name and re.fullmatch(re.escape(task) + r"__[a-zA-Z0-9]+", name):
                    tags.add(f"p00948912-{name.lower()}-main:latest")
    if not tags:
        return
    docker_env = environment()
    with log_path.open("a") as log:
        print(batch_dir.name, f"{len(tags)} completed agent image tags", file=log, flush=True)
        for tag in sorted(tags):
            log.write(tag + "\n")
            log.flush()
            subprocess.run(["docker", "image", "rm", tag], env=docker_env,
                           stdout=log, stderr=subprocess.STDOUT, check=False, timeout=60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--validated-smoke-task", required=True,
                        help="Use the official result of this finished paired smoke task")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--image-state", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=9)
    parser.add_argument("--model-run", choices=MODEL_RUNS, default="model")
    parser.add_argument("--min-free-gib", type=int, default=300)
    parser.add_argument("--discard-finished-agent-images", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 3 or args.batch_size < args.concurrency:
        parser.error("concurrency must be 1 to 3 and batch size at least concurrency")
    if args.min_free_gib < 1:
        parser.error("minimum free disk space must be positive")

    run = args.out.resolve()
    run.mkdir(parents=True, exist_ok=True)
    launch_lock = (run / "run.lock").open("a")
    fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    official = read_json_or_empty(ROOT / "upstream/deepswe_v1.1_tasks.json")
    task_ids = sorted(row["id"] for row in official["rows"])
    if len(task_ids) != 113 or {task.parent.name for task in TASKS.glob("*/task.toml")} != set(task_ids):
        raise RuntimeError("Pinned DeepSWE task manifest mismatch")
    expected_smoke = {args.validated_smoke_task}
    if not expected_smoke <= set(task_ids):
        parser.error("validated smoke task must belong to the pinned dataset")

    config = {
        "task_ids": task_ids, "smoke": str(args.smoke.resolve()),
        "concurrency": args.concurrency, "batch_size": args.batch_size,
        "agent_sha256": hashlib.sha256((ROOT / "agent.json").read_bytes()).hexdigest(),
        "job_sha256": hashlib.sha256((ROOT / "job.json").read_bytes()).hexdigest(),
        "inventory": str(args.inventory.resolve()),
    }
    config.update(model_run=args.model_run, min_free_gib=args.min_free_gib,
                  inventory_sha256=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
                  validated_smoke_task=args.validated_smoke_task,
                  discard_finished_agent_images=args.discard_finished_agent_images)
    config_path = run / "config.json"
    if config_path.exists() and read_json_or_empty(config_path) != config:
        raise RuntimeError("Full-run config changed on resume")
    save(config_path, config)
    state = read_json_or_empty(run / "progress.json") or {
        "scores": {arm: {} for arm in ARMS}, "failures": {arm: {} for arm in ARMS},
    }
    record_progress(run, state, task_ids, stage="waiting_for_smoke")
    if not smoke_gate(args.smoke, expected_smoke, ("first",)):
        raise RuntimeError("The completed paired smoke evidence is incomplete")

    model_lock = (ROOT / "gateway/run.lock").open("a")
    fcntl.flock(model_lock, fcntl.LOCK_EX)
    model_control = load_model_control(args.model_run)
    ready = read_json_or_empty(model_control.RUN / "provenance/service_ready_baseline.json")
    if not ready:
        raise RuntimeError(f"No model readiness record for {args.model_run}")
    check_service(model_control, ready, args.model_run)
    admission_path = run / "model_admission.json"
    previous = read_json_or_empty(admission_path)
    admission = {"model_run": args.model_run, "ready": ready}
    if previous and previous != admission:
        raise RuntimeError("Model admission changed. Use a fresh paired run after a service restart")
    save(admission_path, admission)
    record_progress(run, state, task_ids, stage="starting_full")
    for offset in range(0, len(task_ids), args.batch_size):
        batch = task_ids[offset:offset + args.batch_size]
        batch_name = f"batch_{offset // args.batch_size + 1:02d}"
        pending_arms = [
            arm for arm in ARMS
            if any(task not in state["scores"][arm] and task not in state["failures"][arm] for task in batch)
        ]
        if not pending_arms:
            continue
        record_progress(run, state, task_ids, stage="preparing_images", batch=batch_name, arm=None)
        prepare_batch(batch, args.inventory.resolve(), args.image_state.resolve(),
                      run / "image_prep.log", args.min_free_gib)
        for arm in pending_arms:
            check_service(model_control, ready, args.model_run)
            record_progress(run, state, task_ids, stage="running", batch=batch_name, arm=arm)
            scores, failures = run_attempts(run / batch_name / arm, arm, batch, args.concurrency,
                                           args.model_run)
            state["scores"][arm].update(scores)
            state["failures"][arm].update(failures)
            record_progress(run, state, task_ids, stage="batch_arm_recorded", batch=batch_name, arm=arm)
        if args.discard_finished_agent_images:
            remove_finished_agent_images(run / batch_name, batch, run / "image_cleanup.log")
    complete = all(len(state["scores"][arm]) == len(task_ids) for arm in ARMS)
    record_progress(run, state, task_ids, stage="complete" if complete else "complete_with_unscored_tasks",
                    batch=None, arm=None)


if __name__ == "__main__":
    main()
