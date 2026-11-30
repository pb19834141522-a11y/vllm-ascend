#!/usr/bin/env bash
set -euo pipefail

: "${REPRO:?Set REPRO to the runtime checkout repro/slames_tp8 directory}"
: "${MODEL_DIR:?Set MODEL_DIR to the verified W4A8 runtime model directory}"
: "${TP8_INPUTS:?Set TP8_INPUTS to the verified model and calibration input directory}"
source "$REPRO/scripts/model_environment.sh"
output=$(realpath -m "${1:?Pass a fresh output directory for the model service}")
port=${DEEPSWE_MODEL_PORT:-18931}
python=${TP8_PYTHON:-python3}
export ASCEND_RT_VISIBLE_DEVICES=${TP8_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export SLAMES_REPRO_INPUTS="$TP8_INPUTS"
export VLLM_SERVER_DEV_MODE=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_CACHE_ROOT="$output/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$output/cache/inductor"
unset SLAMES_STATIC_PLACEMENT SLAMES_TILE_PROFILE SLAMES_TILE_SHARED_RECAPTURE
unset SLAMES_TILE_INITIAL_ACTIVE SLAMES_DIAGNOSTIC_DETERMINISM

(
    cd "$repo"
    sha256sum -c "$REPRO/normal_20261111/runtime.sha256" > /dev/null
)
test -f "$MODEL_DIR/config.json"
test -f "$TP8_INPUTS/calibration.jsonl"
test -f "$TP8_INPUTS/verified_weights.json"
"$python" - "$port" <<'PYPORT'
import socket
import sys

with socket.socket() as listener:
    listener.bind(("127.0.0.1", int(sys.argv[1])))
PYPORT
mkdir -p "$(dirname "$output")"
mkdir "$output"
"$python" "$REPRO/scripts/check_devices.py" "$output/prelaunch_npu_smi.txt" \
    --memory-fraction .85 > "$output/device_guard.json"
additional=$("$python" - "$REPRO" <<'PYCONFIG'
import hashlib
import json
import sys
from pathlib import Path

repro = Path(sys.argv[1]).resolve()
threshold = repro / "thresholds/skip_50.json"
if hashlib.sha256(threshold.read_bytes()).hexdigest() != "94c373e53d4f19483353320e092c537bcbb9468768847003df0fc1428944e8f2":
    raise ValueError("Skip50 threshold differs from the archived artifact")
config = json.loads((repro / "additional_config.json").read_text())
config["slames_config"].update(phase="decode", thresholds_path=str(threshold))
print(json.dumps(config))
PYCONFIG
)
profiler=$("$python" - "$output/profile_raw" <<'PYPROFILE'
import json
import sys

print(json.dumps({
    "profiler": "torch",
    "torch_profiler_dir": sys.argv[1],
    "delay_iterations": 100,
    "max_iterations": 30,
    "torch_profiler_record_shapes": True,
    "torch_profiler_with_stack": False,
    "ignore_frontend": True,
}))
PYPROFILE
)
args=(
    -m vllm.entrypoints.cli.main serve "$MODEL_DIR"
    --served-model-name dsv41-restored-slames --host 127.0.0.1 --port "$port"
    --tensor-parallel-size 8 --data-parallel-size 1 --enable-expert-parallel
    --max-model-len 524288 --max-num-seqs 128 --max-num-batched-tokens 2048
    --no-enable-prefix-caching --gpu-memory-utilization 0.85 --block-size 128 --seed 0
    --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
    --tool-call-parser deepseek_v41 --enable-auto-tool-choice
    --safetensors-load-strategy lazy
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":32}'
    --quantization ascend --engram-config '{"cpu_offload":true}'
    --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":false,"enable_adaptive_verification":false}'
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[224,256,448,512,672,768,896,1024]}'
    --async-scheduling --additional-config "$additional" --profiler-config "$profiler"
    --worker-extension-cls slames_baseline.restored_profile.RestoredProfileWorkerExtension
)
printf '%s\n' "$python" "${args[@]}" > "$output/launch.args"
printf '%s\n' "$$" > "$output/service.pid"
exec "$python" "${args[@]}"
