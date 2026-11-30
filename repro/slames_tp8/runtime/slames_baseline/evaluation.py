"""Frozen evaluation matrix and complete, auditable per-question records."""

import dataclasses
import enum
import json
from pathlib import Path

from .data import ROOT
from .io import canonical_hash
from .scoring import equal_numeric, extract_numeric


def configurations():
    # Complete ordinary generation before starting the speculative half.
    # The 50% settings also check graph execution before the other budgets.
    return [
        {
            "name": f"{mode}_{label}",
            "speculative": speculative,
            "phase": phase,
            "target": rate,
        }
        for mode, speculative in (("ordinary", False), ("dspark", True))
        for label, phase, rate in [
            ("baseline", "both", None),
            *[
                (f"{phase}_{rate}", phase, rate)
                for rate in (50, 25, 75)
                for phase in ("prefill", "decode", "both")
            ],
        ]
    ]


def engine_config(experiment, condition):
    engine = json.loads(
        (ROOT / "configs/baseline_capture_deterministic_diagnostic.json").read_text()
    )
    sizes = [8, 16, 32, 64, 128, 256] if condition["speculative"] else [8, 16, 32]
    engine.update(
        {
            "enforce_eager": False,
            "disable_log_stats": False,
            "worker_cls": "slames_baseline.prepared_worker.PreparedNPUWorker",
            "compilation_config": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": sizes,
            },
        }
    )
    engine["additional_config"].update(
        {
            "ascend_compilation_config": {
                "enable_npugraph_ex": True,
                "enable_static_kernel": False,
            },
            "slames_config": {
                "enabled": condition["target"] is not None,
                "phase": condition["phase"],
                "thresholds_path": str(
                    Path(experiment) / f"thresholds/skip_{condition['target']}.json"
                )
                if condition["target"] is not None
                else None,
            },
        }
    )
    if condition["speculative"]:
        engine["speculative_config"] = {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "enforce_eager": False,
            "enable_adaptive_verification": False,
        }
        engine["per_request_spec_decode_metrics"] = "detailed"
    return engine


def serializable(value):
    if dataclasses.is_dataclass(value):
        return serializable(dataclasses.asdict(value))
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [serializable(v) for v in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Unsupported evaluation metadata: {type(value)}")


def question_record(sample, result, attempt=1, error=None):
    record = {
        "sample_id": sample["sample_id"],
        "split": sample["split"],
        "source_row": sample["source_row"],
        "prompt_ids_sha256": sample["prompt_ids_sha256"],
        "reference_numeric": sample["reference_numeric"],
        "attempt": attempt,
        "runtime_error": error,
    }
    if error is not None:
        return {
            **record,
            "correct": False,
            "failed": True,
            "text": None,
            "token_ids": [],
            "finish_reason": "runtime_error",
            "extraction_failed": True,
            "truncated": False,
        }
    if list(result.prompt_token_ids) != sample["prompt_token_ids"]:
        raise ValueError("Quality input differs from the frozen question-only prompt")
    output = result.outputs[0]
    text, ids = output.text, list(output.token_ids)
    numeric = extract_numeric(text)
    return {
        **record,
        "request_id": result.request_id,
        "text": text,
        "token_ids": ids,
        "token_ids_sha256": canonical_hash(ids),
        "extracted_numeric": numeric,
        "correct": equal_numeric(numeric, sample["reference_numeric"]),
        "failed": False,
        "extraction_failed": numeric == "NULL",
        "output_tokens": len(ids),
        "finish_reason": output.finish_reason,
        "stop_reason": serializable(output.stop_reason),
        "truncated": output.finish_reason == "length",
        "metrics": serializable(result.metrics),
        "spec_decode_metrics": serializable(output.spec_decode_metrics),
    }


def summarize_questions(rows, expected):
    if len(rows) != expected or len({r["sample_id"] for r in rows}) != expected:
        raise ValueError(
            "Quality denominator must include every frozen QA exactly once"
        )
    return {
        "questions": expected,
        "correct": sum(r["correct"] for r in rows),
        "accuracy": sum(r["correct"] for r in rows) / expected,
        "failed": sum(r["failed"] for r in rows),
        "extraction_failed": sum(r["extraction_failed"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
    }
