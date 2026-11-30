"""Configure a TP8 service for the decode profiling sweep."""

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
INPUTS = Path(os.environ.get("TP8_INPUTS", ROOT / "inputs")).resolve()
SESSIONS = Path(os.environ.get("TP8_OUTPUT_ROOT", ROOT / "sessions")).resolve()
MODEL = Path(os.environ.get("MODEL_DIR", "/models/dsv41-1017-runtime")).resolve()
THRESHOLD_SHA = "94c373e53d4f19483353320e092c537bcbb9468768847003df0fc1428944e8f2"
TIERS = (32, 64, 128, 256, 512, 640, 704, 768, 1024, 2048)
DEVICES = os.environ.get("TP8_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")
SPECULATIVE_TOKENS = 7


def build_spec(
    session, port, capacity, check_imports=False, memory_fraction=0.85,
    prefill_headroom=0, text_only=False, graph_tiers=None,
):
    runtime = ROOT / "runtime"
    threshold = ROOT / "thresholds/skip_50.json"
    if hashlib.sha256(threshold.read_bytes()).hexdigest() != THRESHOLD_SHA:
        raise RuntimeError("Unexpected skip50 threshold fingerprint")
    target_width = SPECULATIVE_TOKENS + 1
    target_rows = capacity * target_width
    # DSpark parallel drafting reserves K-1 additional input slots per request.
    # The scheduler deducts these separately from the actual Target rows.
    input_slots = capacity * (target_width + SPECULATIVE_TOKENS - 1) + prefill_headroom
    graph_tiers = graph_tiers or tuple(size for size in TIERS if size <= capacity)
    sizes = sorted({size * width for size in graph_tiers
                    for width in (SPECULATIVE_TOKENS, target_width)})
    compilation = {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": sizes,
        "max_cudagraph_capture_size": target_rows,
    }
    speculative = {
        "method": "dspark",
        "num_speculative_tokens": SPECULATIVE_TOKENS,
        "enforce_eager": False,
        "enable_adaptive_verification": False,
    }
    config = json.loads((ROOT / "additional_config.json").read_text())
    config["slames_config"]["thresholds_path"] = str(threshold)
    if config["slames_config"]["phase"] != "decode":
        raise ValueError("Expected Decode-only mode")
    argv = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", str(MODEL),
        "--served-model-name", "dsv41-tp8-tiles", "--host", "127.0.0.1",
        "--port", str(port), "--tensor-parallel-size", "8", "--data-parallel-size", "1",
        "--enable-expert-parallel", "--max-model-len", "8192", "--max-num-seqs", str(capacity),
        "--max-num-batched-tokens", str(input_slots),
        "--max-num-scheduled-tokens", str(target_rows + prefill_headroom), "--no-enable-prefix-caching",
        "--gpu-memory-utilization", str(memory_fraction), "--block-size", "128", "--seed", "0",
        "--tokenizer-mode", "deepseek_v41", "--reasoning-parser", "deepseek_v41",
        "--tool-call-parser", "deepseek_v41", "--enable-auto-tool-choice",
        "--safetensors-load-strategy", "lazy", "--model-loader-extra-config",
        json.dumps({"enable_multithread_load": True, "num_threads": 32}),
        "--quantization", "ascend", "--engram-config", json.dumps({"cpu_offload": True}),
        "--speculative-config", json.dumps(speculative), "--compilation-config",
        json.dumps(compilation), "--async-scheduling", "--additional-config", json.dumps(config),
        "--worker-extension-cls", "slames_baseline.tile_profile.TileProfileWorkerExtension",
    ]
    if text_only:
        argv.extend(("--limit-mm-per-prompt", '{"image":0}'))
    updates = {
        "PYTHONPATH": os.pathsep.join(filter(None, (
            f"{runtime}:{REPO}", os.environ.get("VLLM_DIR"), os.environ.get("PYTHONPATH"),
        ))),
        "ASCEND_RT_VISIBLE_DEVICES": DEVICES,
        "SLAMES_STATIC_PLACEMENT": os.environ["SLAMES_STATIC_PLACEMENT"],
        "SLAMES_REPRO_INPUTS": str(INPUTS),
        "SLAMES_CAPTURE_ROOT": str(session / "capture"),
        "SLAMES_TILE_PROFILE": "1",
        "SLAMES_TILE_INITIAL_ACTIVE": "0",
        "SLAMES_TILE_SHARED_RECAPTURE": str(
            int(os.environ.get("TP8_SHARED_RECAPTURE") == "1")
        ),
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_DISABLE_COMPILE_CACHE": "1",
        "VLLM_CACHE_ROOT": str(session / "cache/vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(session / "cache/inductor"),
    }
    if check_imports:
        vllm_dir = os.environ.get("VLLM_DIR")
        if not vllm_dir:
            raise ValueError("Set VLLM_DIR to the pinned vLLM checkout")
        for required in (
            Path(vllm_dir) / "vllm/__init__.py",
            REPO / "vllm_ascend/__init__.py",
            INPUTS / "calibration.jsonl",
            INPUTS / "verified_weights.json",
        ):
            if not required.is_file():
                raise FileNotFoundError(required)
        if not (MODEL / "config.json").is_file():
            raise FileNotFoundError(MODEL / "config.json")
    return runtime, argv, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19028)
    parser.add_argument("--capacity", type=int, choices=TIERS, default=2048)
    parser.add_argument("--host-label", default=socket.gethostname())
    parser.add_argument("--memory-fraction", type=float, default=0.85)
    parser.add_argument("--prefill-headroom", type=int, default=0)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--graph-tiers", type=int, choices=TIERS, nargs="+")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    session = args.session.resolve()
    if not session.is_relative_to(SESSIONS) or session == SESSIONS:
        parser.error(f"Use a distinct path under {SESSIONS}")
    if not 0 < args.memory_fraction < 1:
        parser.error("--memory-fraction must be between 0 and 1")
    if args.prefill_headroom < 0:
        parser.error("--prefill-headroom must be nonnegative")
    graph_tiers = args.graph_tiers or [size for size in TIERS if size <= args.capacity]
    if graph_tiers != sorted(set(graph_tiers)) or graph_tiers[-1] != args.capacity:
        parser.error("--graph-tiers must be strictly increasing and end at --capacity")
    runtime, argv, updates = build_spec(
        session, args.port, args.capacity, args.execute, args.memory_fraction,
        args.prefill_headroom, args.text_only, graph_tiers,
    )
    manifest = {
        "host": args.host_label, "devices": DEVICES, "capacity": args.capacity,
        "memory_fraction": args.memory_fraction, "prefill_headroom": args.prefill_headroom,
        "text_only": args.text_only,
        "argv": argv, "environment": updates, "candidates": [
            {"concurrency": c, "target_rows": 8 * c, "draft_rows": 7 * c}
            for c in graph_tiers
        ],
        "warmup_steps": 20, "capture_steps": 30,
    }
    if not args.execute:
        print(json.dumps(manifest, indent=2))
        return
    if os.environ.get("HCCL_BUFFSIZE") != "1024" or os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise RuntimeError("Source the frozen model environment before launch")
    if not any((Path(part) / "acl.so").is_file() for part in updates["PYTHONPATH"].split(os.pathsep)):
        raise RuntimeError("CANN Python package directory is missing from the launch environment")
    with socket.socket() as probe:
        probe.settimeout(1)
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise RuntimeError(f"Port {args.port} is already in use")
    session.mkdir(parents=True, exist_ok=True)
    with (session / "launch.json").open("x") as handle:
        json.dump(manifest, handle, indent=2)
    (session / "service.pid").write_text(f"{os.getpid()}\n")
    env = dict(os.environ, **updates)
    os.chdir(runtime)
    os.execve(sys.executable, argv, env)


if __name__ == "__main__":
    main()
