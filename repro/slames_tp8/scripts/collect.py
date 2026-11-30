"""Capture paired TP8 Decode windows on one resident service."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import resource
import shutil
import socket
import statistics
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("TP8_INPUTS", ROOT / "inputs")).resolve()
SESSIONS = Path(os.environ.get("TP8_OUTPUT_ROOT", ROOT / "sessions")).resolve()
POOL = Path(os.environ.get("TP8_SHAREGPT_POOL", INPUTS / "sharegpt_wave1.jsonl"))
POOL_MANIFEST = ROOT / "runtime/provenance/sharegpt_wave1.json"
SIZES = (32, 64, 128, 256, 512, 640, 704, 768, 1024, 2048)
RANKS = range(8)
WARM_STEPS, CAPTURE_STEPS = 20, 30
METRIC = re.compile(
    r"^vllm:num_requests_(running|waiting)(?:\{[^\n]*\})?\s+([^\s]+)",
    re.MULTILINE,
)
CAPACITY_METRIC = re.compile(
    r"^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)"
    r"(?:\{[^\n]*\})?\s+([^\s]+).*$",
    re.MULTILINE,
)
REQUEST_ID_SUFFIX = re.compile(r"-([0-9a-f]{8})$")


class CapacityUnavailable(RuntimeError):
    """The frontend observed sustained KV exhaustion before the plateau."""


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_workload(path, wave, size):
    digest = hashlib.sha256()
    selected = {}
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            row = json.loads(line)
            if row["split"] != "measurement" or row["wave"] != wave:
                continue
            index = row["index_in_wave"]
            if not 0 <= index < size:
                continue
            if index in selected:
                raise ValueError(f"Duplicate ShareGPT index {index} in wave {wave}")
            if hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"ShareGPT hash mismatch at index {index}")
            if not 4 <= row["input_tokens"] <= 1024:
                raise ValueError(f"ShareGPT input length out of range at index {index}")
            selected[index] = row
    if set(selected) != set(range(size)):
        raise ValueError(f"ShareGPT wave {wave} is missing members of its first {size} prompts")
    samples = [selected[index] for index in range(size)]
    if len({sample["prompt_sha256"] for sample in samples}) != size:
        raise ValueError("Duplicate text in the selected ShareGPT prompts")
    return digest.hexdigest(), samples


def identities(records):
    result = {row["rank"]: row["pid"] for row in records}
    if len(records) != len(RANKS) or set(result) != set(RANKS) or len(set(result.values())) != len(RANKS):
        raise RuntimeError("Expected eight distinct TP/EP worker ranks")
    return result


def check_workers(records, identity, active):
    if identities(records) != identity:
        raise RuntimeError("Resident worker identity changed")
    if any(row["active"] is not active for row in records):
        raise RuntimeError(f"Expected all worker policies active={active}")


class Service:
    def __init__(self, session, url, rpc_timeout):
        self.session = session
        self.url = url
        self.rpc_timeout = rpc_timeout

    async def request(self, path, *, body=None, timeout=None):
        options = {} if timeout is None else {"timeout": timeout}
        response = (
            self.session.get(self.url + path, **options)
            if body is None
            else self.session.post(self.url + path, json=body, **options)
        )
        async with response as stream:
            if not 200 <= stream.status < 300:
                error = (await stream.content.read(512)).decode(errors="replace")
                raise RuntimeError(f"{path} HTTP {stream.status}: {error}")
            if stream.content_type == "application/json":
                return await stream.json()
            return await stream.text()

    async def rpc(self, method, *args, timeout=None):
        timeout = self.rpc_timeout if timeout is None else timeout
        payload = {"method": method, "args": list(args), "timeout": timeout}
        answer = await self.request("/collective_rpc", body=payload, timeout=timeout + 5)
        if not isinstance(answer, dict) or not isinstance(answer.get("results"), list):
            raise RuntimeError(f"Invalid /collective_rpc reply for {method}")
        return answer["results"]

    async def control(self, action, **options):
        return await self.rpc("slames_restored_control", json.dumps({"action": action, **options}))

    async def idle(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            metrics = await self.request("/metrics", timeout=min(15, timeout))
            counts = METRIC.findall(metrics)
            if {name for name, _ in counts} != {"running", "waiting"}:
                raise RuntimeError("The service does not expose both request queue gauges")
            if all(float(value) == 0 for _, value in counts):
                return metrics
            await asyncio.sleep(0.5)
        raise TimeoutError("Service did not drain running and queued requests")


async def request_prompt(service, model, sample, length, record):
    body = {
        "model": model,
        "prompt": sample["prompt"],
        "request_id": record["request_id"],
        "add_special_tokens": True,
        "max_tokens": length,
        "temperature": 0,
        "seed": 42,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    started = time.monotonic()
    record["state"] = "submitted"
    try:
        async with service.session.post(service.url + "/v1/completions", json=body) as response:
            record["http_status"] = response.status
            if response.status != 200:
                error = (await response.content.read(512)).decode(errors="replace")
                raise RuntimeError(f"Generation HTTP {response.status}: {error}")
            async for raw in response.content:
                line = raw.decode().strip()
                if line == "data: [DONE]":
                    break
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                if event.get("error"):
                    raise RuntimeError(f"Generation returned an SSE error: {event['error']}")
                if event.get("usage"):
                    record["usage"] = event["usage"]
                for choice in event.get("choices", []):
                    tokens = choice.get("token_ids")
                    if tokens:
                        record.setdefault("first_token_s", time.monotonic() - started)
                        record["received_tokens"] += len(tokens)
                    if choice.get("finish_reason") is not None:
                        record["finish_reason"] = choice["finish_reason"]
        usage = record.get("usage")
        if not usage or usage["completion_tokens"] != length:
            raise RuntimeError("Completed request did not report the fixed output length")
        if usage["prompt_tokens"] != sample["input_tokens"]:
            raise RuntimeError(
                f"Prompt length changed from {sample['input_tokens']} to {usage['prompt_tokens']}"
            )
        record["state"] = "finished"
    except asyncio.CancelledError:
        record["state"] = "client_cancelled"
        raise
    except Exception as error:
        record.update(state="failed", error=str(error))
        raise
    finally:
        record["elapsed_s"] = time.monotonic() - started


def request_id(directory, index):
    session, case = directory.parent.parent.name, directory.parent.name
    return f"{session}-{case}-{directory.name}-{index}"


def capacity_observation(metrics):
    matches = list(CAPACITY_METRIC.finditer(metrics))
    raw = [match.group() for match in matches]
    if len(matches) != 4 or len({match[1] for match in matches}) != 4:
        return {"metric_lines": raw, "error": "Expected four unambiguous DP1 metrics"}
    try:
        values = {match[1]: float(match[2]) for match in matches}
    except ValueError:
        return {"metric_lines": raw, "error": "Invalid DP1 metric value"}
    if not all(math.isfinite(value) and value >= 0 for value in values.values()):
        return {"metric_lines": raw, "error": "Invalid DP1 metric value"}
    return {"metric_lines": raw, **values}


def sustained_capacity_pressure(samples, concurrency):
    if len(samples) != 4:
        return False
    if any("error" in row or row["kv_cache_usage_perc"] <= 0.98
           or row["num_requests_running"] >= concurrency or row["num_requests_waiting"] <= 0
           for row in samples):
        return False
    if samples[-1]["num_requests_running"] > samples[0]["num_requests_running"]:
        return False
    previous, following = samples[:-1], samples[1:]
    preemptions = [b["num_preemptions_total"] - a["num_preemptions_total"]
                   for a, b in zip(previous, following)]
    return (
        all(b["elapsed_s"] - a["elapsed_s"] >= 5 for a, b in zip(previous, following))
        and all(delta >= 0 for delta in preemptions)
        and sum(delta > 0 for delta in preemptions) >= 2
    )


async def capture_wave(service, args, directory, model, samples, identity, active, start):
    records = [
        {
            "request_id": request_id(directory, index),
            "index_in_wave": sample["index_in_wave"],
            "prompt_sha256": sample["prompt_sha256"],
            "input_tokens": sample["input_tokens"],
            "received_tokens": 0,
        }
        for index, sample in enumerate(samples)
    ]
    dispatched_at = time.monotonic()
    tasks = [
        asyncio.create_task(request_prompt(service, model, sample, args.output_tokens, row))
        for sample, row in zip(samples, records)
    ]
    deadline = start + args.capacity_step_timeout
    complete = False
    status = {}
    next_capacity_probe = dispatched_at + 20 if len(samples) >= 512 else float("inf")
    capacity_samples = []
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Timed out waiting for a full, graph-only Decode plateau")
            # Manifests are published atomically after that rank stops its profiler.
            # A live collective RPC runs on the scheduler thread and can add a
            # host-side gap between otherwise identical graph replays.
            for rank in RANKS:
                manifest = directory / f"rank{rank}" / "manifest.json"
                if rank in status or not manifest.is_file():
                    continue
                row = json.loads(manifest.read_text())
                status[rank] = row
                write_json(directory / "status.json", list(status.values()))
                if (
                    row["rank"] != rank
                    or row["pid"] != identity[rank]
                    or row["active"] is not active
                    or row["expected_concurrency"] != len(samples)
                    or row["warm_steps"] != WARM_STEPS
                    or row["capture_steps"] != CAPTURE_STEPS
                ):
                    raise RuntimeError(f"Rank {rank} capture status differs from the armed request")
                if row["state"] == "failed":
                    raise RuntimeError(f"Rank {rank} plateau gate failed: {row['error']}")
                if row["state"] != "complete" or row["captured_steps"] != CAPTURE_STEPS:
                    raise RuntimeError(f"Rank {rank} published an incomplete capture")
            if len(status) == len(RANKS):
                complete = True
                return
            if any(task.done() and not task.cancelled() and task.exception() for task in tasks):
                raise RuntimeError("A generation request failed before the complete capture")
            if all(task.done() for task in tasks):
                raise RuntimeError("Requests completed before an 8-rank plateau was captured")
            if not status and time.monotonic() >= next_capacity_probe:
                try:
                    metrics = await service.request("/metrics", timeout=min(3, left))
                    observation = capacity_observation(metrics)
                except Exception as error:
                    observation = {"error": str(error)}
                sampled_at = time.monotonic()
                observation.update(elapsed_s=sampled_at - dispatched_at, unix=time.time())
                next_capacity_probe = sampled_at + 5
                capacity_samples = (capacity_samples + [observation])[-4:]
                with (directory / "capacity_probe.jsonl").open("a") as log:
                    log.write(json.dumps(observation) + "\n")
                if sustained_capacity_pressure(capacity_samples, len(samples)) and not any(
                    (directory / f"rank{rank}" / "manifest.json").is_file() for rank in RANKS
                ):
                    raise CapacityUnavailable(
                        "Four frontend samples showed >98% KV use, an underfilled non-growing "
                        "running set, queued requests and repeated preemptions"
                    )
            await asyncio.sleep(min(args.poll_interval, max(0, deadline - time.monotonic())))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        write_json(
            directory / "http.json",
            {
                "capture_complete_before_cancellation": complete,
                "elapsed_s": time.monotonic() - start,
                "semantics": "Capture-only HTTP requests; unfinished requests were cancelled before draining.",
                "requests": records,
            },
        )


def validate_artifacts(directory, samples, active, receive_cap, identity):
    import numpy as np

    concurrency = len(samples)
    target_rows, draft_rows = 8 * concurrency, 7 * concurrency
    identity_keys = ("observed_step", "target_graph_mode", "draft_graph_mode", "request_ids", "prompt_lengths")
    expected_prompts = {
        f"cmpl-{request_id(directory, index)}-0": sample["input_tokens"]
        for index, sample in enumerate(samples)
    }
    expected_steps = list(range(1, CAPTURE_STEPS + 1))
    route_totals = np.zeros((CAPTURE_STEPS, 40), dtype=np.int64)
    rank_artifacts, first_rank = [], None
    starts, stops, expert_maps = [], [], []
    for rank in RANKS:
        root = directory / f"rank{rank}"
        manifest_path = root / "manifest.json"
        steps = root / "steps.jsonl"
        counts = root / "expert_counts.npy"
        profile = root / "profile"
        if not profile.is_dir() or not any(path.is_file() for path in profile.rglob("*")):
            raise RuntimeError(f"Missing raw profile files for rank {rank}")
        rows = [json.loads(line) for line in steps.read_text().splitlines()]
        if [row["step"] for row in rows] != expected_steps:
            raise RuntimeError(f"Missing or unordered capture steps for rank {rank}")
        if any(
            row["policy_active"] is not active
            or row["requests"] != concurrency
            or row["target_tokens"] != target_rows
            or row["padded_target_tokens"] != target_rows
            or row["draft_tokens"] != draft_rows
            or row["target_graph_replays"] != 1
            or row["target_graph_rows"] != target_rows
            or row["draft_graph_replays"] != 1
            or row["draft_graph_rows"] != draft_rows
            or len(set(row["request_ids"])) != concurrency
            or any(row[name] != 0 for name in ("prefill_tokens", "preemptions", "finished"))
            for row in rows
        ):
            raise RuntimeError(f"Ineligible Decode step in rank {rank} capture")
        observed = [tuple(row[name] for name in identity_keys) for row in rows]
        if any(right[0] - left[0] != 1 for left, right in zip(observed, observed[1:])):
            raise RuntimeError(f"Capture steps are not consecutive on rank {rank}")
        if first_rank is None:
            first_rank = observed
            for _, _, _, request_ids, lengths in first_rank:
                prompt_lengths = {
                    REQUEST_ID_SUFFIX.sub("", key): length
                    for key, length in zip(request_ids, lengths, strict=True)
                }
                if prompt_lengths != expected_prompts:
                    raise RuntimeError("Captured request IDs or prompt lengths differ from the frozen workload")
        elif observed != first_rank:
            raise RuntimeError(f"Capture window differs on rank {rank}")
        worker = json.loads(manifest_path.read_text())
        if (
            worker["rank"] != rank
            or worker["pid"] != identity[rank]
            or worker["active"] is not active
            or worker["expected_concurrency"] != concurrency
            or worker["state"] != "complete"
            or worker["phase"] != "decode"
            or worker["max_output_size"] != receive_cap
            or len(worker["expert_global_ids"]) != 40
        ):
            raise RuntimeError(f"Native capture manifest mismatch on rank {rank}")
        starts.append(worker["capture_start_ns"])
        stops.append(worker["capture_end_ns"])
        expert_maps.append(worker["expert_global_ids"])
        values = np.load(counts, mmap_mode="r", allow_pickle=False)
        if values.shape != (CAPTURE_STEPS, 40, 48) or values.dtype != np.dtype("int32"):
            raise RuntimeError(f"Unexpected native expert count shape or dtype on rank {rank}")
        received = values.sum(axis=2, dtype=np.int64)
        if np.any(values < 0) or np.any(received > receive_cap):
            raise RuntimeError(f"Negative or overflow native expert counts on rank {rank}")
        route_totals += received
        rank_artifacts.append(
            {
                "rank": rank,
                "manifest": str(manifest_path.relative_to(directory)),
                "steps": str(steps.relative_to(directory)),
                "counts": str(counts.relative_to(directory)),
                "profile": str(profile.relative_to(directory)),
                "max_received_assignments": int(received.max()),
            }
        )
    if max(starts) >= min(stops):
        raise RuntimeError("The completed rank captures do not share a common time window")
    for layer in zip(*expert_maps, strict=True):
        if sorted(expert for rank_map in layer for expert in rank_map) != list(range(384)):
            raise RuntimeError("Native expert ownership does not partition all 384 experts")
    if np.any(route_totals > 6 * target_rows) or (not active and np.any(route_totals != 6 * target_rows)):
        raise RuntimeError("Native expert assignments do not match the Target routing budget")
    return {
        "target_positions_per_step": target_rows,
        "draft_positions_per_step": draft_rows,
        "observed_steps": [row[0] for row in first_rank],
        "expert_counts_shape": [CAPTURE_STEPS, 40, 48],
        "expert_counts_dtype": "int32",
        "mean_routed_experts": float(route_totals.mean() / target_rows),
        "common_capture_start_ns": max(starts),
        "common_capture_end_ns": min(stops),
        "rank_artifacts": rank_artifacts,
    }


async def capture_arm(service, args, model, samples, workers, identity, active):
    concurrency = len(samples)
    directory = args.session / f"c{concurrency:04d}" / ("skip50" if active else "baseline")
    directory.mkdir(parents=True)
    start = time.monotonic()
    result = {
        "concurrency": concurrency,
        "active": active,
        "worker_pids": identity,
        "warm_steps": WARM_STEPS,
        "capture_steps": CAPTURE_STEPS,
        "state": "failed",
        "started_unix": time.time(),
        "disk_free_bytes_before": shutil.disk_usage(directory).free,
    }
    missing = [
        row["rank"]
        for row in workers
        if 8 * concurrency not in row["target_graph_shapes"]
        or 7 * concurrency not in row["draft_graph_shapes"]
    ]
    if missing:
        result.update(
            state="unsupported_graph_shape",
            drained=True,
            error=f"Missing exact-shape Target or Draft graph on ranks {missing}",
        )
        write_json(directory / "manifest.json", result)
        print(f"{directory.name} C{concurrency}: {result['error']}", flush=True)
        return result
    attempted_arm = False
    try:
        (directory / "metrics_before.txt").write_text(await service.idle(args.drain_timeout))
        attempted_arm = True
        armed = await service.rpc(
            "slames_tile_profile_arm",
            {
                "run_dir": str(directory),
                "expected_concurrency": concurrency,
                "warm_steps": WARM_STEPS,
                "capture_steps": CAPTURE_STEPS,
            },
        )
        write_json(directory / "arm.json", armed)
        check_workers(armed, identity, active)
        if any(row["state"] != "waiting" for row in armed):
            raise RuntimeError("Expected all workers to be waiting for the plateau")
        await capture_wave(service, args, directory, model, samples, identity, active, start)
        result["state"] = "draining"
    except CapacityUnavailable as error:
        result.update(state="invalid_capacity", error=str(error), capacity_probe="capacity_probe.jsonl")
    except Exception as error:
        result["error"] = str(error)
    finally:
        try:
            metrics = await service.idle(args.drain_timeout)
            (directory / "metrics_after.txt").write_text(metrics)
            if attempted_arm:
                stopped = await service.rpc("slames_tile_profile_stop", timeout=args.drain_timeout)
                write_json(directory / "stop.json", stopped)
                check_workers(stopped, identity, active)
            await service.request("/health", timeout=15)
            result["drained"] = True
        except Exception as error:
            result.update(state="failed", drained=False, cleanup_error=str(error))
        if result["state"] == "draining":
            try:
                result.update(validate_artifacts(directory, samples, active, args.receive_cap, identity))
                result["state"] = "complete"
            except Exception as error:
                result.update(state="failed", error=str(error))
        result["elapsed_s"] = time.monotonic() - start
        write_json(directory / "manifest.json", result)
    print(
        f"{directory.name} C{concurrency}: {result['state']}"
        f"{' — ' + result['error'] if 'error' in result else ''}",
        flush=True,
    )
    return result


async def collect(args, samples, protocol):
    import aiohttp
    import numpy  # noqa: F401  # Verify validation dependencies before arming workers.

    soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft_limit != resource.RLIM_INFINITY and soft_limit < max(args.concurrency) + 32:
        raise RuntimeError("Client file descriptor limit is too low for simultaneous requests")
    args.session.mkdir(parents=True)
    results = {str(size): {"paired": False} for size in args.concurrency}
    write_json(args.session / "session.json", protocol)
    write_json(args.session / "pairs.json", results)
    write_json(
        args.session / "prompt_manifest.json",
        [
            {key: row[key] for key in ("index_in_wave", "source_index", "input_tokens", "prompt_sha256")}
            for row in samples
        ],
    )
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=args.capacity_step_timeout + args.drain_timeout)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, read_bufsize=256 * 1024) as session:
        service = Service(session, args.url.rstrip("/"), args.rpc_timeout)
        await service.request("/health", timeout=15)
        await service.idle(args.drain_timeout)
        defined_models = [row["id"] for row in (await service.request("/v1/models", timeout=15))["data"]]
        model = args.model or (defined_models[0] if len(defined_models) == 1 else None)
        if model not in defined_models:
            raise RuntimeError(f"Select a served model with --model. Available names: {defined_models}")
        write_json(args.session / "session.json", {**protocol, "model": model})
        initial = await service.control("inspect")
        identity = identities(initial)
        check_workers(initial, identity, False)
        if any(row["phase"] != "decode" or not row.get("native_expert_counts") for row in initial):
            raise RuntimeError("Expected Decode-only SLaMES and the native expert count extension")
        write_json(args.session / "workers_initial.json", initial)
        ready = []
        for size in args.concurrency:
            result = await capture_arm(service, args, model, samples[:size], initial, identity, False)
            results[str(size)]["baseline"] = result["state"]
            write_json(args.session / "pairs.json", results)
            if not result["drained"]:
                raise RuntimeError(f"Baseline C{size} did not drain. Preserve the partial session")
            if result["state"] == "complete":
                ready.append(size)
        if not ready:
            raise RuntimeError("No completed Baseline windows. Skip50 remains inactive")
        await service.idle(args.drain_timeout)
        switched = await service.control("switch", active=True)
        write_json(args.session / "switch.json", switched)
        check_workers(switched, identity, True)
        for key in ("target_graphs", "draft_graphs", "target_graph_shapes", "draft_graph_shapes"):
            before = {row["rank"]: row[key] for row in initial if key in row}
            after = {row["rank"]: row[key] for row in switched if key in row}
            if before and after and before != after:
                raise RuntimeError(f"Worker graph inventory changed on policy switch: {key}")
        for size in ready:
            result = await capture_arm(service, args, model, samples[:size], switched, identity, True)
            results[str(size)].update(skip50=result["state"], paired=result["state"] == "complete")
            write_json(args.session / "pairs.json", results)
            if not result["drained"]:
                raise RuntimeError(f"Skip50 C{size} did not drain. Preserve the partial session")
        final = await service.control("inspect")
        check_workers(final, identity, True)
        write_json(args.session / "workers_final.json", final)
    write_json(
        args.session / "completed.json",
        {
            "state": "complete" if all(row["paired"] for row in results.values()) else "partial",
            "paired_concurrencies": [int(size) for size, row in results.items() if row["paired"]],
            "policy_switches": 1,
            "service_processes_retained": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18932")
    parser.add_argument("--model")
    parser.add_argument("--pool", type=Path, default=POOL)
    parser.add_argument("--concurrency", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    parser.add_argument("--wave", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--output-tokens", type=int, default=2048)
    parser.add_argument("--capacity-step-timeout", type=float, default=300)
    parser.add_argument("--rpc-timeout", type=int, default=1800)
    parser.add_argument("--drain-timeout", type=float, default=60)
    parser.add_argument("--poll-interval", type=float, default=1)
    parser.add_argument("--receive-cap", type=int, default=65536)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.concurrency != sorted(set(args.concurrency)):
        parser.error("--concurrency must be strictly increasing")
    if min(args.capacity_step_timeout, args.rpc_timeout, args.drain_timeout, args.poll_interval, args.receive_cap) <= 0:
        parser.error("Timeouts, poll interval and receive cap must be positive")
    if args.output_tokens <= 8 * (WARM_STEPS + CAPTURE_STEPS):
        parser.error("--output-tokens must allow the complete 20+30 Decode window")
    args.session = args.session.resolve()
    if args.session.exists():
        parser.error("--session must be a fresh shared path")
    if not args.session.is_relative_to(SESSIONS) or args.session == SESSIONS:
        parser.error(f"--session must be below {SESSIONS}")
    pool_hash, samples = load_workload(args.pool, args.wave, max(args.concurrency))
    expected = json.loads(POOL_MANIFEST.read_text())
    if pool_hash not in (expected["full_pool_sha256"], expected["wave_pool_sha256"]):
        parser.error("The ShareGPT pool digest does not match the archived workload")
    protocol = {
        "host": socket.gethostname(),
        "service": args.url,
        "topology": {"tp": 8, "dp": 1, "ep": 8},
        "speculative": {"method": "dspark", "draft_positions_per_request": 7, "adaptive": False},
        "concurrency": args.concurrency,
        "policy_sequence": ["baseline", "skip50"],
        "phase": "decode",
        "pool": str(args.pool.resolve()),
        "pool_sha256": pool_hash,
        "wave": args.wave,
        "output_tokens_max": args.output_tokens,
        "prompt_tokens_mean": statistics.mean(row["input_tokens"] for row in samples),
        "temperature": 0,
        "seed": 42,
        "ignore_eos": True,
        "warm_steps": WARM_STEPS,
        "capture_steps": CAPTURE_STEPS,
        "receive_cap": args.receive_cap,
        "capture_only": True,
    }
    if not args.execute:
        print(json.dumps(protocol, indent=2))
        return
    asyncio.run(collect(args, samples, protocol))


if __name__ == "__main__":
    main()
