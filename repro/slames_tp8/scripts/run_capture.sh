#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
session=${1:?Pass the service session directory}
capacity=${2:-2048}
port=${3:-19028}
python=${TP8_PYTHON:-python3}
url=http://127.0.0.1:$port
tiers=()
if (( $# > 3 )); then
    tiers=("${@:4}")
else
    for size in 32 64 128 256 512 640 704 768 1024 2048; do
        if (( size <= capacity )); then
            tiers+=("$size")
        fi
    done
fi

[[ ${#tiers[@]} -gt 0 ]]
[[ ! -e "$session/capture" ]]
deadline=$((SECONDS + 90))
until [[ -s "$session/service.pid" ]]; do
    if (( SECONDS >= deadline )); then
        echo "Launcher did not publish its PID. See $session/server.log" >&2
        exit 1
    fi
    sleep 1
done
pid=$(< "$session/service.pid")
deadline=$((SECONDS + 1500))
echo "Waiting for service PID $pid on $url"
until curl -fs --max-time 3 "$url/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null; then
        echo "Service exited before readiness. See $session/server.log" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "Service health check timed out. See $session/server.log" >&2
        exit 1
    fi
    sleep 5
done

ulimit -n 8192
echo "Service ready. Profiling concurrency: ${tiers[*]}"
capture_status=0
"$python" "$root/scripts/collect.py" --session "$session/capture" \
    --url "$url" --model dsv41-tp8-tiles --concurrency "${tiers[@]}" \
    --capacity-step-timeout 600 --drain-timeout 120 --execute || capture_status=$?

if [[ ${TP8_PROF_EXPORT:-1} == 1 && -f "$session/capture/pairs.json" ]] &&
    "$python" -c 'import json, sys; sys.exit(not any(row["paired"] for row in json.load(open(sys.argv[1])).values()))' \
    "$session/capture/pairs.json"; then
    (
        source "$root/scripts/model_environment.sh"
        "$python" "$root/scripts/export_profiles.py" --session "$session/capture"
        "$python" "$root/scripts/analyze.py" --session "$session/capture"
    ) > "$session/analysis.log" 2>&1
fi
if (( capture_status == 0 )) && ! "$python" -c '
import json
import sys

with open(sys.argv[1]) as handle:
    sys.exit(json.load(handle)["state"] != "complete")
' "$session/capture/completed.json"; then
    echo "Incomplete paired capture. Outputs remain in $session/capture" >&2
    capture_status=1
fi
exit "$capture_status"
