"""Collect a matched ten-wave benchmark or a two-arm native HTTP profile."""

import argparse
import contextlib
import hashlib
import json
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18911)
    parser.add_argument("--end-to-end", action="store_true")
    parser.add_argument("--inputs", type=Path, required=True, help="Output from prepare_sharegpt.py")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profile-raw", type=Path, help="The service's profile_raw directory")
    args = parser.parse_args()
    root = args.output.resolve()
    if any((root / arm).exists() for arm in ("disabled", "skip50")):
        parser.error("Choose an unused output directory")
    if not args.end_to_end:
        if args.profile_raw is None:
            parser.error("Pass the absolute service profile_raw directory for collection")
        if list(args.profile_raw.glob("*_ascend_pt")):
            parser.error("The service profile directory already contains captures")
    for name in ("sample_manifest.json", "warmup_prompts.json"):
        if not (args.inputs / name).is_file():
            parser.error(f"Missing frozen ShareGPT input: {args.inputs / name}")
    url = f"http://127.0.0.1:{args.port}"

    def status(phase, **extra):
        value = {
            "phase": phase,
            "time": datetime.now(timezone.utc).isoformat(),
            "service_url": url,
            "service_will_be_kept_running": True,
            **extra,
        }
        write(root / "status.json", value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def http(path, value=None, post=False, timeout=900):
        request = urllib.request.Request(
            url + path,
            data=json.dumps(value).encode() if value is not None else None,
            headers={"Content-Type": "application/json"},
            method="POST" if post or value is not None else "GET",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode()

    def rpc(action, **kwargs):
        body = {
            "method": "slames_restored_control",
            "args": [json.dumps({"action": action, **kwargs})],
            "timeout": 900,
        }
        return json.loads(http("/collective_rpc", body))["results"]

    def idle():
        deadline = time.monotonic() + 60
        while True:
            text = http("/metrics", timeout=10)
            activity = [
                line
                for line in text.splitlines()
                if not line.startswith("#")
                and any(
                    key in line
                    for key in (
                        "vllm:num_requests_running{",
                        "vllm:num_requests_waiting{",
                    )
                )
            ]
            if activity and all(float(s.rsplit(" ", 1)[-1]) == 0 for s in activity):
                return
            if time.monotonic() > deadline:
                raise RuntimeError(f"Service did not become idle: {activity}")
            time.sleep(0.5)

    try:
        status("waiting_for_service")
        deadline = time.monotonic() + 2700
        while True:
            try:
                http("/health", timeout=2)
                break
            except (OSError, urllib.error.URLError):
                if time.monotonic() > deadline:
                    raise TimeoutError("Service startup exceeded 45 minutes") from None
                time.sleep(2)
        idle()
        initial = rpc("flags")
        write(root / "worker_flags_initial.json", initial)
        assert len(initial) == 8
        assert all(
            not row["deterministic_algorithms"]
            and len(row["attention_overlap"]) == 40
            and all(row["attention_overlap"])
            for row in initial
        )
        identity = {r["rank"]: r["pid"] for r in initial}

        from vllm.entrypoints.serve.utils.api_utils import cli_env_setup

        cli_env_setup()
        import timeline_client as timeline
        timeline.install_collection()
        from vllm.benchmarks import serve
        from vllm.benchmarks.datasets import SampleRequest
        from vllm.benchmarks.lib import endpoint_request_func as endpoint
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        reference = json.loads((HERE / "reference/frozen_prompts.json").read_text())
        input_data = {}
        for name in ("sample_manifest.json", "warmup_prompts.json"):
            raw = (args.inputs / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference[name]["sha256"]:
                raise ValueError(f"The prepared ShareGPT input changed: {name}")
            input_data[name] = json.loads(raw)
        records = input_data["sample_manifest.json"]
        selected = [r for r in records if r["wave"] == 5]
        warmup = input_data["warmup_prompts.json"]
        assert len(selected) == len(warmup) == 32
        info = json.loads(http("/server_info?config_format=json"))["vllm_config"]
        parallel = info["parallel_config"]
        scheduler = info["scheduler_config"]
        spec_config = info["speculative_config"]
        compilation = info["compilation_config"]
        assert (parallel["tensor_parallel_size"], parallel["data_parallel_size"]) == (8, 1)
        assert parallel["enable_expert_parallel"] and scheduler["async_scheduling"]
        assert (scheduler["max_num_seqs"], scheduler["max_num_batched_tokens"]) == (128, 2048)
        assert scheduler["max_num_scheduled_tokens"] == 2048
        assert info["model_config"]["max_model_len"] == 8192
        assert info["cache_config"]["enable_prefix_caching"]
        assert info["cache_config"]["gpu_memory_utilization"] == 0.85
        assert (spec_config["method"], spec_config["num_speculative_tokens"]) == ("dspark", 7)
        assert not spec_config["enable_adaptive_verification"] and spec_config["enforce_eager"] is False
        assert compilation["cudagraph_mode"] == [2, 0]  # FULL_DECODE_ONLY
        assert compilation["cudagraph_capture_sizes"] == [224, 256, 448, 512, 672, 768, 896, 1024]
        additional = info["additional_config"]
        assert additional["enable_fused_mc2"] == 1
        assert additional["slames_config"]["phase"] == "both"
        profiler = info["profiler_config"]
        assert (profiler["profiler"], profiler["delay_iterations"], profiler["max_iterations"]) == ("torch", 100, 30)
        assert profiler["torch_profiler_record_shapes"] and not profiler["torch_profiler_with_stack"]
        assert profiler["ignore_frontend"]
        write(root / "server_config.json", {key: info[key] for key in (
            "parallel_config", "scheduler_config", "cache_config", "profiler_config", "additional_config",
        )})
        if args.end_to_end:
            assert len(records) == 320
            assert all(
                sum(r["wave"] == wave for r in records) == 32
                for wave in range(1, 11)
            )
            write(
                root / "protocol.json",
                {
                    "same_resident_service": True,
                    "waves_per_arm": 10,
                    "requests_per_wave": 32,
                    "output_tokens_per_request": 2048,
                    "temperature": 0,
                    "seed": 42,
                    "ignore_eos": True,
                    "min_tokens": 0,
                    "profiler_enabled": False,
                    "mask_phase": "both",
                    "policy": "frozen per-layer skip50 cumulative-weight thresholds",
                    "transport": "HTTP/SSE with exact returned token counts",
                    "prefix_cache_reset_before_each_wave": True,
                    "warmup_requests_per_arm": 32,
                    "warmup_output_tokens": 256,
                },
            )

        def benchmark(samples, length, directory, profile=False):
            directory.mkdir(parents=True, exist_ok=False)

            def fixed_samples(arguments, tokenizer):
                assert arguments.num_prompts == len(samples)
                return [
                    SampleRequest(
                        prompt=r["prompt"],
                        prompt_len=int(r["input_tokens"]),
                        expected_output_len=length,
                        request_id=r.get("request_id", f"restored_{i:02d}"),
                    )
                    for i, r in enumerate(samples)
                ]

            serve.get_samples = fixed_samples
            options = [
                "--backend",
                "vllm",
                "--endpoint",
                "/v1/completions",
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "--model",
                str(args.model_dir),
                "--served-model-name",
                "dsv41-restored-slames",
                "--tokenizer",
                str(args.model_dir),
                "--tokenizer-mode",
                "deepseek_v41",
                "--dataset-name",
                "sharegpt",
                "--dataset-path",
                str(args.dataset),
                "--num-prompts",
                str(len(samples)),
                "--max-concurrency",
                "32",
                "--request-rate",
                "inf",
                "--sharegpt-output-len",
                str(length),
                "--ignore-eos",
                "--temperature",
                "0",
                "--seed",
                "42",
                "--num-warmups",
                "0",
                "--ready-check-timeout-sec",
                "0",
                "--save-result",
                "--save-detailed",
                "--result-dir",
                str(directory),
                "--result-filename",
                "result.json",
            ]
            if profile:
                options.append("--profile")
            arguments_parser = FlexibleArgumentParser()
            serve.add_cli_args(arguments_parser)
            arguments = arguments_parser.parse_args(options)
            write(
                directory / "client_arguments.json",
                {"options": options, "profiler_enabled": profile},
            )
            endpoint._TOKEN_TIMELINES.clear()
            sys.argv = [str(Path(__file__)), *options]
            idle()
            write(
                directory / "prefix_cache_reset.json",
                json.loads(http("/reset_prefix_cache", post=True)),
            )
            (directory / "metrics_before.txt").write_text(http("/metrics"))
            started_unix = time.time()
            with (directory / "console.log").open("w", buffering=1) as output:
                with (
                    contextlib.redirect_stdout(output),
                    contextlib.redirect_stderr(output),
                ):
                    serve.main(arguments)
                    timeline.attach_timeline()
            write(
                directory / "workload_boundary.json",
                {"started_unix": started_unix, "finished_unix": time.time()},
            )
            idle()
            (directory / "metrics_after.txt").write_text(http("/metrics"))
            result = json.loads((directory / "result.json").read_text())
            assert result["completed"] == len(samples) and result["failed"] == 0
            assert all(n == length for n in result["output_lens"])
            assert result["total_output_tokens"] == len(samples) * length
            actual = json.loads((directory / "sampled_prompts.json").read_text())
            assert [row["prompt_sha256"] for row in actual] == [row["prompt_sha256"] for row in samples]
            assert result["input_lens"] == [row["input_tokens"] for row in samples]
            return result

        for arm, active in (("disabled", False), ("skip50", True)):
            idle()
            status("recapturing_target", arm=arm)
            switch = rpc("switch", active=active)
            write(root / arm / "switch.json", switch)
            assert {r["rank"]: r["pid"] for r in switch} == identity
            assert all(r["active"] is active and r["phase"] == "both" for r in switch)
            assert all(r["target_graphs"] == 8 and r["draft_graphs"] == 7 for r in switch)
            status("warming_up", arm=arm)
            benchmark(warmup, 256, root / arm / "warmup")
            if args.end_to_end:
                write(root / arm / "sample_manifest.json", records)
                for wave in range(1, 11):
                    rpc("reset")
                    status("measuring_end_to_end", arm=arm, wave=wave, waves=10)
                    directory = root / arm / f"wave_{wave:02d}"
                    samples = [r for r in records if r["wave"] == wave]
                    benchmark(samples, 2048, directory)
                    reports = rpc("report")
                    write(directory / "routing.json", reports)
                    assert all(r["bad_routes"] == 0 for r in reports)
                    if not active:
                        assert all(
                            not any(sum(v) for v in r["phase_rows"])
                            for r in reports
                        )
                    else:
                        assert sum(
                            sum(v) for r in reports for v in r["phase_rows"]
                        ) > 0
                    write(directory / "completed.json", {"requests": 32})
                continue
            rpc("reset")
            status("profiling_fixed_wave05", arm=arm)
            result = benchmark(selected, 2048, root / arm / "profile_request", True)
            reports = rpc("report")
            write(root / arm / "routing.json", reports)
            assert all(r["bad_routes"] == 0 for r in reports)
            if not active:
                assert all(
                    not any(sum(fields) for fields in r["phase_rows"]) for r in reports
                )
            raw = sorted(args.profile_raw.glob("*_ascend_pt"))
            assert len(raw) == 8, (arm, len(raw))
            destination = root / "profiles" / arm
            destination.mkdir(parents=True, exist_ok=False)
            for trace in raw:
                shutil.move(str(trace), str(destination / trace.name))
            write(
                root / arm / "completed.json",
                {
                    "requests": 32,
                    "output_tokens": result["total_output_tokens"],
                    "profile_traces": 8,
                    "service_retained": True,
                },
            )
        final = rpc("inspect")
        write(root / "worker_flags_final.json", final)
        assert {r["rank"]: r["pid"] for r in final} == identity
        http("/health")
        if args.end_to_end:
            status(
                "end_to_end_complete_service_retained", waves=20, active_arm="skip50"
            )
        else:
            status(
                "profiles_collected_service_retained", profiles=16, active_arm="skip50"
            )
    except Exception:
        status(
            "end_to_end_failed_service_retained"
            if args.end_to_end
            else "collection_failed_service_retained",
            error=traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
