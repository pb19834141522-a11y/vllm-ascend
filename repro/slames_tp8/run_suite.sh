#!/usr/bin/env bash
set -euo pipefail

# Run inside the prepared Ascend container.
root=$(cd "$(dirname "$0")" && pwd)
case_id=${1:?Pass a unique run identifier}
[[ "$case_id" =~ ^[a-zA-Z0-9_-]+$ ]]
shift
tiers=("$@")
if (( ${#tiers[@]} == 0 )); then
    tiers=(64 256 512)
fi
capacity=${tiers[-1]}
port=${TP8_PORT:-19038}
python=${TP8_PYTHON:-python3}
export TP8_VISIBLE_DEVICES=${TP8_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TP8_OUTPUT_ROOT=${TP8_OUTPUT_ROOT:-$root/sessions}
export TP8_INPUTS=${TP8_INPUTS:-$root/inputs}
export MODEL_DIR=${MODEL_DIR:?Set MODEL_DIR to the verified runtime model directory}
read -r -a layouts <<< "${TP8_STATIC_LAYOUTS:-identity hotspot24 balanced}"

source "$root/scripts/model_environment.sh"

# Validate the input pool and arguments before starting the service.
"$python" "$root/scripts/collect.py" --session "$TP8_OUTPUT_ROOT/${case_id}_${layouts[0]}/capture" \
    --concurrency "${tiers[@]}" > /dev/null

run_layout() (
    layout=$1
    session="$TP8_OUTPUT_ROOT/${case_id}_$layout"
    mkdir -p "$TP8_OUTPUT_ROOT"
    mkdir "$session"
    "$python" "$root/scripts/check_devices.py" "$session/prelaunch_npu_smi.txt" \
        --memory-fraction .90 > "$session/device_guard.json"

    export SLAMES_STATIC_PLACEMENT="$root/layouts/$layout.json"
    "$python" "$root/scripts/serve.py" --session "$session" --port "$port" \
        --capacity "$capacity" --graph-tiers "${tiers[@]}" --memory-fraction .90 \
        --prefill-headroom 1024 --text-only --execute > "$session/server.log" 2>&1 &
    service_pid=$!
    trap 'kill "$service_pid" 2>/dev/null || true; wait "$service_pid" || true' EXIT

    deadline=$((SECONDS + 1500))
    until [[ -s "$session/service.pid" ]] &&
        curl -fsS --max-time 3 "http://127.0.0.1:$port/health" > /dev/null 2>&1; do
        if (( SECONDS >= deadline )) || ! kill -0 "$service_pid" 2>/dev/null; then
            echo "Service did not become ready. See $session/server.log" >&2
            exit 1
        fi
        sleep 4
    done
    reference=()
    if [[ "$layout" != identity ]]; then
        reference=(--reference "${TP8_SMOKE_REFERENCE:-$TP8_OUTPUT_ROOT/${case_id}_identity/smoke.json}")
    fi
    if [[ ${TP8_SMOKE_NUMERIC:-0} == 1 ]]; then
        reference+=(--numeric)
    fi
    if [[ ${TP8_SMOKE_DETERMINISTIC:-0} == 1 ]]; then
        reference+=(--deterministic)
    fi
    "$python" "$root/smoke.py" "$port" "$session/smoke.json" "${reference[@]}"
    bash "$root/scripts/run_capture.sh" "$session" "$capacity" "$port" "${tiers[@]}" 2>&1 |
        tee "$session/capture_run.log"
)

for layout in "${layouts[@]}"; do
    case "$layout" in
        identity|hotspot24|balanced) ;;
        *) echo "Unknown layout: $layout" >&2; exit 2 ;;
    esac
    run_layout "$layout"
    sleep 10
done
