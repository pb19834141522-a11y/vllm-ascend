"""Check or switch the mounted fused policy on the idle experiment service."""

import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener


URL = f"http://127.0.0.1:{int(os.environ.get('DEEPSWE_MODEL_PORT', '18931'))}"
OPENER = build_opener(ProxyHandler({}))
RUN = Path(__file__).resolve().parent


def request(path, payload=None, timeout=20):
    req = Request(URL + path, data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as response:
        return response.read().decode()


def rpc(action, **params):
    response = request("/collective_rpc", {"method": "slames_restored_control",
                       "args": [json.dumps({"action": action, **params})], "timeout": 120},
                       timeout=140)
    return json.loads(response)["results"]


def wait_idle(timeout=90):
    ends = time.monotonic() + timeout
    names = {"vllm:num_requests_running", "vllm:num_requests_waiting"}
    while time.monotonic() < ends:
        gauges = {}
        for line in request("/metrics").splitlines():
            if line and not line.startswith("#"):
                key = line.split()[0].split("{", 1)[0]
                if key in names:
                    gauges[key] = gauges.get(key, 0) + float(line.split()[1])
        if set(gauges) == names and not any(gauges.values()):
            return
        time.sleep(0.5)
    raise TimeoutError("Model has active or waiting requests")


def check_workers(workers, active=None):
    assert {w["rank"] for w in workers} == set(range(8)) and len(workers) == 8, workers
    assert all(w["phase"] == "decode" for w in workers), workers
    if active is not None:
        assert all(w["active"] is active for w in workers), workers


def switch(active):
    wait_idle()
    before = rpc("inspect")
    check_workers(before)
    if all(worker["active"] is active for worker in before):
        return before
    after = rpc("switch", active=active)
    check_workers(after, active)
    assert {(w["rank"], w["pid"]) for w in before} == {(w["rank"], w["pid"]) for w in after}
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ready-baseline", "baseline", "skip50_decode",
                                          "inspect", "report", "reset"))
    parser.add_argument("--wait-seconds", type=int, default=900)
    args = parser.parse_args()
    if args.action == "ready-baseline":
        expires = time.monotonic() + args.wait_seconds
        while time.monotonic() < expires:
            try:
                request("/health", timeout=5)
                models = json.loads(request("/v1/models"))
                assert any(m["id"] == "dsv41-restored-slames" for m in models["data"]), models
                break
            except (URLError, TimeoutError):
                time.sleep(3)
        else:
            raise TimeoutError("Model /health never became ready")
        workers = switch(False)
        result = {"endpoint": URL + "/v1", "time": time.time(), "model": models,
                  "workers": workers}
        (RUN / "provenance").mkdir(exist_ok=True)
        (RUN / "provenance/service_ready_baseline.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.action in ("baseline", "skip50_decode"):
        result = switch(args.action == "skip50_decode")
    else:
        wait_idle()
        result = rpc(args.action)
        check_workers(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
