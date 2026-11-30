"""Run DeepSWE tasks against the prepared local model and Docker service."""

import argparse
from http.client import HTTPConnection
from importlib import import_module
import json
import os
from pathlib import Path
import socket
import subprocess

ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "upstream/deep-swe/tasks"
MODEL_RUNS = ("model",)


def load_model_control(model_run):
    if model_run not in MODEL_RUNS:
        raise ValueError(f"Unknown model run: {model_run}")
    return import_module(f"{model_run}.model_control")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def environment():
    env = dict(os.environ)
    if directory := env.get("DEEPSWE_DOCKER_BIN_DIR"):
        env["PATH"] = directory + os.pathsep + env["PATH"]
    env["DOCKER_BUILDKIT"] = "0"
    env["COMPOSE_DOCKER_CLI_BUILD"] = "0"
    env["DEEPSWE_AGENT_PIP_VENV"] = "1"
    env["DEEPSWE_AGENT_WHEELHOUSE"] = str(ROOT / "bootstrap/wheelhouse-x86")
    env["DEEPSWE_GATEWAY_SOCKET"] = str(ROOT / "gateway/inference.sock")
    return env


def run_pier(root, task_ids, env, use_model, *, concurrency=1, allow_incomplete=False):
    name = "agent" if use_model else "nop"
    args = [str(ROOT / ".venv/bin/pier"), "run", "--jobs-dir", str(root), "-p", str(TASKS)]
    for task in task_ids:
        args.extend(("--include-task-name", task))
    if use_model:
        args.extend(("-c", "job.json", "--ae", "OPENAI_API_BASE=${OPENAI_API_BASE}",
                     "--ae", "OPENAI_API_KEY=${OPENAI_API_KEY}"))
    else:
        args.extend(("--agent", "nop"))
    args.extend(("-n", str(concurrency), "--no-delete", "--job-name", name, "--yes"))
    with (root / "pier.log").open("w") as stream:
        process = subprocess.run(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode and (not allow_incomplete or process.returncode in (130, 143)
                               or process.returncode < 0):
        process.check_returncode()
    rewards = {}
    failures = {task: "missing_trial" for task in task_ids}
    outcomes = {}
    for directory in sorted((root / name).glob("*__*")):
        task = directory.name.split("__", 1)[0]
        if task not in task_ids or task in outcomes:
            raise RuntimeError(f"Unexpected or duplicate task {directory}")
        trial = read_json_or_empty(directory / "result.json")
        trajectory = read_json_or_empty(directory / "agent/mini-swe-agent.trajectory.json")
        status = trajectory.get("info", {}).get("exit_status")
        exception = (trial.get("exception_info") or {}).get("exception_type")
        judge = read_json_or_empty(directory / "verifier/reward.json")
        reward = judge.get("reward")
        model_replies = sum(
            message.get("role") == "assistant" and bool(message.get("extra", {}).get("response"))
            for message in trajectory.get("messages", [])
        )
        outcome = {"status": status, "exception": exception, "model_replies": model_replies,
                   "verifier": judge, "trial_path": str(directory)}
        if use_model and allow_incomplete and (
            exception == "AgentTimeoutError" or status == "ContextWindowExceededError"
        ):
            rewards[task] = 0
            del failures[task]
        elif exception:
            failures[task] = exception
        elif use_model and (not model_replies or status in {
            "APIConnectionError", "AuthenticationError", "InternalServerError", "ServiceUnavailableError",
        }):
            failures[task] = f"inference_transport: {status}"
        elif reward in (0, 1):
            rewards[task] = reward
            del failures[task]
        else:
            failures[task] = "missing_or_invalid_reward"
        outcomes[task] = outcome
    write_json(root / "rewards.json", rewards)
    write_json(root / "failures.json", failures)
    write_json(root / "outcomes.json", outcomes)
    if failures and not allow_incomplete:
        raise RuntimeError(f"{name} invalid task results: {failures}")
    return rewards, failures


def read_json_or_empty(path):
    if not path.is_file():
        return {}
    content = path.read_text()
    return json.loads(content) if content.strip() else {}


def probe_gateway(env):
    payload = json.loads((ROOT / "agent.json").read_text())["model"]["model_kwargs"]
    payload.update(payload.pop("extra_body"))
    payload.pop("timeout", None)
    payload.pop("max_retries", None)
    payload.update({
        "model": "dsv41-restored-slames",
        "messages": [{"role": "user", "content": "Reply with a single word."}],
        "max_tokens": 32,
    })
    conn = HTTPConnection("localhost", timeout=90)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(90)
        client.connect(env["DEEPSWE_GATEWAY_SOCKET"])
        conn.sock = client
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + env["OPENAI_API_KEY"],
        })
        resp = conn.getresponse()
        assert resp.status == 200, (resp.status, resp.read().decode()[:300])
        assert json.load(resp)["choices"]


def run_arm(mode, root, tasks, *, concurrency=1, allow_incomplete=False,
            model_run="model"):
    env = environment()
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "tasks.json", tasks)
    if mode == "nop":
        return run_pier(root, tasks, env, use_model=False)

    model_control = load_model_control(model_run)
    active = mode == "skip50_decode"
    env["OPENAI_API_BASE"] = "http://127.0.0.1:18932/v1"
    env["OPENAI_API_KEY"] = (ROOT / "gateway/api-key").read_text().strip()
    workers = model_control.switch(active)
    write_json(root / "switch.json", workers)
    probe_gateway(env)
    model_control.wait_idle()
    model_control.check_workers(model_control.rpc("reset"), active)
    (root / "metrics_before.txt").write_text(model_control.request("/metrics"))
    try:
        outcome = run_pier(root, tasks, env, use_model=True,
                           concurrency=concurrency, allow_incomplete=allow_incomplete)
    finally:
        model_control.wait_idle()
        (root / "metrics_after.txt").write_text(model_control.request("/metrics"))
        report = model_control.rpc("report")
        model_control.check_workers(report, active)
        write_json(root / "routing.json", report)
    assert all(worker["bad_routes"] == 0 for worker in report), "Invalid routed experts"
    rows, skipped = [
        [sum(layer[phase] for worker in report for layer in worker[field]) for phase in (0, 1)]
        for field in ("phase_rows", "phase_skipped")
    ]
    assert skipped[0] == 0, "Decode-only run pruned prefill"
    if active and (outcome[0] or not allow_incomplete):
        assert rows[1] > 0 and skipped[1] > 0, "Decode skip did not execute"
    if not active:
        assert skipped[1] == 0, "Baseline pruned decode"
    write_json(root / "routing_summary.json", {
        "rows": rows, "skipped": skipped,
        "mean_routed_experts_prefill": 6,
        "mean_routed_experts_decode": 6 - skipped[1] / rows[1] if rows[1] else 6,
    })
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("nop", "baseline", "skip50_decode"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", action="append")
    args = parser.parse_args()
    smoke_ids = (ROOT / "smoke_tasks.txt").read_text().splitlines()
    tasks = args.task or (smoke_ids[:1] if args.mode == "nop" else smoke_ids)
    if not set(tasks) <= set(smoke_ids) or len(tasks) != len(set(tasks)):
        parser.error("select unique task IDs from smoke_tasks.txt")
    root = args.out.resolve()
    scope_path = root.parent / "smoke_scope.json"
    if scope_path.is_file():
        scope = json.loads(scope_path.read_text())
        if not scope or not set(scope) <= set(smoke_ids) or len(scope) != len(set(scope)):
            parser.error("smoke_scope.json must specify unique smoke task IDs")
        tasks = [task for task in tasks if task in scope]
    if tasks:
        run_arm(args.mode, root, tasks)


if __name__ == "__main__":
    main()
