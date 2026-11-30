"""Fixed-work measurements with device events spanning complete engine steps."""

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .data import ROOT
from .evaluation import serializable
from .io import canonical_hash, read_jsonl, write_json
from .rpc import call


def worker_timing(worker, action, directory):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    runner = worker.model_runner
    if action == "arm":
        if hasattr(runner, "_slames_timing"):
            raise ValueError("Step timing is already armed")
        state = {"steps": [], "methods": {}}
        for name in ("prepare_inputs", "execute_model", "sample_tokens", "sample"):
            state["methods"][name] = (getattr(runner, name), name in vars(runner))

        def prepare(*args, **kwargs):
            batch = state["methods"]["prepare_inputs"][0](*args, **kwargs)
            prompts = runner.req_states.prompt_len.np[batch.idx_mapping_np]
            scheduled = batch.num_scheduled_tokens
            prefill = np.minimum(
                scheduled, np.maximum(prompts - batch.num_computed_tokens_np, 0)
            )
            state["current"]["batch"] = {
                "prefill_tokens": int(prefill.sum()),
                "decode_tokens": int(scheduled.sum() - prefill.sum()),
                "scheduled_tokens": batch.num_tokens,
                "requests": batch.num_reqs,
                "request_ids": list(batch.req_ids),
                "draft_candidates": batch.num_draft_tokens,
            }
            return batch

        def execute(*args, **kwargs):
            step = {"events": [torch.npu.Event(enable_timing=True) for _ in range(3)]}
            state["current"] = step
            step["events"][0].record()
            result = state["methods"]["execute_model"][0](*args, **kwargs)
            step["events"][1].record()
            return result

        def sample(*args, **kwargs):
            result = state["methods"]["sample_tokens"][0](*args, **kwargs)
            state["current"]["events"][2].record()
            state["steps"].append(state.pop("current"))
            return result

        def sample_logits(*args, **kwargs):
            result = state["methods"]["sample"][0](*args, **kwargs)
            # These are mutable device buffers; retain private copies and
            # transfer only after the complete measurement has finished.
            state["current"]["sampled"] = result[1].detach().clone()
            state["current"]["rejected"] = result[2].detach().clone()
            return result

        runner.prepare_inputs, runner.execute_model, runner.sample_tokens = (
            prepare,
            execute,
            sample,
        )
        runner.sample = sample_logits
        runner._slames_timing = state
        return {"armed": True}
    if action != "finish":
        raise ValueError("Unknown timing action")
    state = runner._slames_timing
    for name, (original, had_instance) in state["methods"].items():
        if had_instance:
            setattr(runner, name, original)
        else:
            delattr(runner, name)
    del runner._slames_timing
    torch.npu.synchronize()
    rows = []
    for step in state["steps"]:
        start, target, end = step["events"]
        rows.append(
            {
                **step["batch"],
                "sampled_per_request": step["sampled"].cpu().tolist(),
                "rejected_per_request": step["rejected"].cpu().tolist(),
                "target_execution_ms": start.elapsed_time(target),
                "complete_cycle_ms": start.elapsed_time(end),
            }
        )
    rank = get_tensor_model_parallel_rank()
    write_json(
        Path(directory) / f"tp_{rank:02d}.json",
        {
            "steps": rows,
            "clock": (
                "NPU events on the native execution stream; target includes "
                "preparation; full cycle includes sampling and draft; "
                "overlapping intervals are not added"
            ),
        },
    )
    return {"rank": rank, "steps": len(rows)}


def fixed_prompts(length, count):
    # Use frozen natural question tokens, repeated to the exact workload length.
    # These inputs are exclusively for speed measurements and have no gold answer.
    warmup = read_jsonl(ROOT / "data/warmup.jsonl")
    rows = []
    for i in range(count):
        source = warmup[i % len(warmup)]["prompt_token_ids"]
        ids = (source * ((length + len(source) - 1) // len(source)))[:length]
        rows.append({"prompt_token_ids": ids})
    return rows


def smoke(llm, output, samples):
    """Check timing instrumentation before any formal speed measurements."""
    from vllm import SamplingParams

    from .route_diagnostic import allow_diagnostic

    directory = output / "performance_instrumentation_check"
    call(llm, allow_diagnostic, args=(False,))
    llm.collective_rpc("slames_online_report", args=(True,))
    call(llm, worker_timing, args=("arm", str(directory)))
    generated = llm.generate(
        fixed_prompts(128, 2),
        SamplingParams(temperature=0, seed=0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )
    result = call(llm, worker_timing, args=("finish", str(directory)))
    states = llm.collective_rpc("slames_online_report", args=(True,))
    if any(len(g.outputs[0].token_ids) != 8 for g in generated):
        raise ValueError("Timing instrumentation changed the fixed workload")
    for rank in range(8):
        rows = json.loads((directory / f"tp_{rank:02d}.json").read_text())["steps"]
        if not rows or any(
            s["target_execution_ms"] < 0
            or s["complete_cycle_ms"] < s["target_execution_ms"]
            for s in rows
        ):
            raise ValueError("Invalid complete-cycle event timing")
        if (
            sum(s["prefill_tokens"] for s in rows) != 256
            or sum(s["decode_tokens"] for s in rows) != 14
        ):
            raise ValueError("Timing phase counts disagree with real work")
    write_json(
        directory / "summary.json",
        {
            "passed": True,
            "workers": result,
            "routing": states,
            "purpose": "functional check only; excluded from speed results",
        },
    )
    return {"performance_instrumentation_passed": True}


def run(llm, directory, condition):
    from vllm import SamplingParams

    directory = Path(directory)
    sampling = SamplingParams(
        temperature=0, seed=0, max_tokens=128, min_tokens=128, ignore_eos=True
    )
    reports = []
    for length in (128, 1024):
        for concurrency, requests in ((1, 8), (32, 64)):
            case = directory / f"input{length}_concurrency{concurrency}"
            prompts = fixed_prompts(length, requests)
            write_json(
                case / "inputs.json",
                {
                    "prompts": prompts,
                    "sha256": canonical_hash(prompts),
                    "output_tokens": 128,
                    "ignore_eos": True,
                    "requests": requests,
                    "concurrency": concurrency,
                },
            )
            llm.generate(prompts[:concurrency], sampling, use_tqdm=False)
            repetitions = []
            for repeat in range(3):
                target = case / f"repeat_{repeat}"
                llm.collective_rpc("slames_online_report", args=(True,))
                before = serializable(llm.get_metrics())
                call(llm, worker_timing, args=("arm", str(target)))
                at_utc = datetime.now(UTC).isoformat()
                started = time.perf_counter()
                generated = []
                # Fixed waves enforce the requested concurrency at both levels.
                for start in range(0, requests, concurrency):
                    generated.extend(
                        llm.generate(
                            prompts[start : start + concurrency],
                            sampling,
                            use_tqdm=False,
                        )
                    )
                seconds = time.perf_counter() - started
                timing = call(llm, worker_timing, args=("finish", str(target)))
                states = llm.collective_rpc("slames_online_report", args=(True,))
                if len(generated) != requests or any(
                    len(g.outputs[0].token_ids) != 128 for g in generated
                ):
                    raise ValueError("Fixed performance workload changed")
                if any(s.get("bad_routes", 0) for s in states):
                    raise ValueError("Invalid routes during performance measurement")
                # Device intervals come from rank 0; other ranks are also saved.
                steps = json.loads((target / "tp_00.json").read_text())["steps"]
                decode = [s for s in steps if s["prefill_tokens"] == 0]
                prefill = [
                    s
                    for s in steps
                    if s["prefill_tokens"] > 0 and s["decode_tokens"] == 0
                ]
                mixed = [
                    s
                    for s in steps
                    if s["prefill_tokens"] > 0 and s["decode_tokens"] > 0
                ]
                decode_seconds = sum(s["complete_cycle_ms"] for s in decode) / 1000
                committed, seen = 0, {}
                for step in steps:
                    amount = 0
                    for identity, count in zip(
                        step["request_ids"], step["sampled_per_request"], strict=True
                    ):
                        accepted = min(int(count), max(128 - seen.get(identity, 0), 0))
                        seen[identity] = seen.get(identity, 0) + accepted
                        amount += accepted
                    if step["prefill_tokens"] == 0:
                        committed += amount
                metrics = [g.metrics for g in generated]
                # Frontend arrival_time is wall-clock; first_token_ts is
                # monotonic. The native latency already handles this boundary.
                ttft = [m.first_token_latency for m in metrics if m is not None]
                tpot = [
                    (m.last_token_ts - m.first_token_ts) / 127
                    for m in metrics
                    if m is not None
                ]
                row = {
                    "repeat": repeat,
                    "started_at_utc": at_utc,
                    "finished_at_utc": datetime.now(UTC).isoformat(),
                    "wall_seconds": seconds,
                    "output_tokens": requests * 128,
                    "output_tokens_per_second": requests * 128 / seconds,
                    "engine_decode_cycle_seconds": decode_seconds,
                    "engine_decode_cycles": len(decode),
                    "committed_decode_tokens": committed,
                    "engine_committed_decode_tokens_per_second": committed
                    / decode_seconds
                    if decode_seconds
                    else None,
                    "mean_committed_tokens_per_decode_cycle": committed / len(decode)
                    if decode
                    else None,
                    "engine_prefill_target_seconds": sum(
                        s["target_execution_ms"] for s in prefill
                    )
                    / 1000,
                    "mixed_cycles": len(mixed),
                    "mean_ttft_seconds": statistics.mean(ttft) if ttft else None,
                    "mean_request_tpot_seconds": statistics.mean(tpot)
                    if tpot
                    else None,
                    "timing": timing,
                    "routing": states,
                    "metrics_before": before,
                    "metrics_after": serializable(llm.get_metrics()),
                    "request_metrics": serializable(metrics),
                }
                repetitions.append(row)
                write_json(target / "result.json", row)
            speeds = [r["output_tokens_per_second"] for r in repetitions]
            record = {
                "input_tokens": length,
                "concurrency": concurrency,
                "requests": requests,
                "median_output_tokens_per_second": statistics.median(speeds),
                "min_output_tokens_per_second": min(speeds),
                "max_output_tokens_per_second": max(speeds),
                "repetitions": repetitions,
            }
            reports.append(record)
            write_json(
                directory / "summary.json", {"condition": condition, "cases": reports}
            )
    return {"fixed_workload_complete": True, "cases": len(reports)}
