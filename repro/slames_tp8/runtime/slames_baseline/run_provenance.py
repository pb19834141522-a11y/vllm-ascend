"""Fingerprint the runtime implementation before a fresh engine is created."""

from datetime import UTC, datetime

from .data import ROOT
from .io import sha256_file, write_json


def capture(session):
    names = [
        "slames_baseline/policy.py",
        "slames_baseline/online.py",
        "slames_baseline/online_config.py",
        "slames_baseline/evaluation.py",
        "slames_baseline/generation.py",
        "slames_baseline/generation_acceptance.py",
        "slames_baseline/graph_acceptance.py",
        "slames_baseline/performance.py",
        "slames_baseline/integration.py",
        "slames_baseline/prepared_worker.py",
        "slames_baseline/rpc.py",
        "slames_baseline/profiling.py",
        "slames_baseline/pipeline.py",
        "slames_baseline/run_provenance.py",
        "src/vllm_ascend/worker/v2/model_runner.py",
        "src/vllm_ascend/ops/fused_moe/routed_experts.py",
        "src/vllm_ascend/ascend_config.py",
        "provenance/source_snapshot.json",
        "provenance/weight_inventory.json",
        "data/manifest.json",
    ]
    write_json(
        session / "provenance/runtime_at_engine_creation.json",
        {
            "at_utc": datetime.now(UTC).isoformat(),
            "files_sha256": {n: sha256_file(ROOT / n) for n in names},
            "native_binaries": "original frozen binaries; see source_snapshot.json",
        },
    )
