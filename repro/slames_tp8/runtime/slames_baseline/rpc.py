"""Structured local experiment controls without serializing Python callables."""

import importlib
import traceback
import uuid
from types import SimpleNamespace

ALLOWED = {
    "slames_baseline.matched_profile": {"worker_control"},
    "slames_baseline.graph_acceptance": {"worker_graph_probe"},
    "slames_baseline.performance": {"worker_timing"},
    "slames_baseline.generation_acceptance": {"worker_probe"},
    "slames_baseline.profiling": {"worker_profile"},
    "slames_baseline.route_diagnostic": {"allow_diagnostic", "inspect_routes"},
    "slames_baseline.execution_acceptance": {
        "worker_arm",
        "worker_finish",
        "worker_compare",
    },
    "slames_baseline.online_acceptance": {
        "worker_setup",
        "worker_status",
        "worker_finish",
    },
    "slames_baseline.policy_parity": {"worker_check"},
    "slames_baseline.engram_diagnostic": {
        "worker_arm",
        "worker_finish",
        "worker_projection",
    },
}


def execute(runner, specification):
    # Always reply successfully at the transport level. The frozen executor
    # stops reading rank queues at the first transport exception, leaving later
    # ranks' old replies queued. Parent-side error handling happens only AFTER
    # every rank has returned its matching envelope.
    packet = {"rpc_id": specification.get("rpc_id")}
    try:
        module, function = specification["module"], specification["function"]
        if function not in ALLOWED.get(module, set()):
            raise ValueError("Unregistered experiment control")
        loaded = importlib.import_module(module)
        loaded = importlib.reload(loaded)
        packet["result"] = getattr(loaded, function)(
            SimpleNamespace(model_runner=runner), *specification.get("args", ())
        )
    except Exception as error:
        packet["error"] = str(error)
        packet["traceback"] = traceback.format_exc()
    return packet


def call(llm, function, args=()):
    specification = {
        "rpc": "slames_experiment_v1",
        "rpc_id": str(uuid.uuid4()),
        "module": function.__module__,
        "function": function.__name__,
        "args": list(args),
    }
    # The reference extension lazily imports its handler on every call. Its
    # explicit control envelope lets an already loaded model run new checks.
    # Ordinary reference captures retain their string-output/dict-sample API.
    packets = llm.collective_rpc("slames_reference_arm", args=(specification, None))
    if any(p.get("rpc_id") != specification["rpc_id"] for p in packets):
        raise RuntimeError("Experiment RPC reply sequence mismatch; stop this session")
    errors = [p for p in packets if "error" in p]
    if errors:
        raise RuntimeError(
            f"Experiment control failed after all ranks replied: {errors}"
        )
    return [packet["result"] for packet in packets]
