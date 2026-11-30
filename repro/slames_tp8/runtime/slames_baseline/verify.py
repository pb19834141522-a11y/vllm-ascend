"""Check saved shards on CPU before declaring one QA capture complete."""

import json
from pathlib import Path

import torch

from .io import canonical_hash, write_json


def verify_sample(output, sample, tp_size=8, layers=40):
    directory = Path(output) / sample["sample_id"]
    ranks = [directory / f"tp_{rank:02d}" for rank in range(tp_size)]
    for rank, path in enumerate(ranks):
        status = json.loads((path / "status.json").read_text())
        if (
            status["phase"] != "complete"
            or status["tp_rank"] != rank
            or status["tp_size"] != tp_size
            or status["completed_layers"] != list(range(layers))
            or status["sample_id"] != sample["sample_id"]
            or status["sample_token_hash"] != canonical_hash(sample["full_token_ids"])
        ):
            raise ValueError(f"Incomplete or mismatched rank: {path}")
        tokens = torch.load(path / "tokens.pt", weights_only=True)
        n = len(sample["full_token_ids"])
        if tokens["input_ids"][:n].tolist() != sample["full_token_ids"]:
            raise ValueError("Saved runtime IDs differ from the frozen sample")
    expected = list(range(len(sample["full_token_ids"])))
    for layer in range(layers):
        routes, activations = [], []
        for rank, path in enumerate(ranks):
            data = torch.load(path / f"layer_{layer:02d}.pt", weights_only=True)
            if data["layer"] != layer or data["tp_rank"] != rank:
                raise ValueError("Saved layer/rank metadata differs from its file key")
            mapping = data["routes"]["mapping"]
            routes.extend(mapping["positions"][mapping["valid"]].tolist())
            if data["activation_owner"]:
                mapping = data["mapping"]
                activations.extend(mapping["positions"][mapping["valid"]].tolist())
                if data["x"].shape != data["y"].shape:
                    raise ValueError("Input/output activation shapes differ")
        if sorted(routes) != expected or sorted(activations) != expected:
            raise ValueError(f"Layer {layer}: missing or duplicated logical token rows")
    final = torch.load(ranks[0] / "final_hidden.pt", weights_only=True)
    if final["positions"].tolist() != expected or len(final["hidden"]) != len(expected):
        raise ValueError("Final representation positions differ from the dataset")
    result = {
        "schema_version": 1,
        "sample_id": sample["sample_id"],
        "tokens": len(expected),
        "layers": layers,
        "tp_size": tp_size,
        "status": "complete",
        "logical_token_coverage": "exactly once",
        "model_numerical_validation": "pending separate NPU checks",
        "usable_for_calibration": False,
    }
    write_json(directory / "complete.json", result)
    return result


def record_reference_validation(output, sample, comparisons, continuation_matches):
    """Persist a failed numerical gate alongside otherwise complete shards."""
    path = Path(output) / sample["sample_id"] / "complete.json"
    result = json.loads(path.read_text())
    if len(comparisons) != result["tp_size"]:
        raise ValueError("Reference comparison does not cover every TP rank")
    passed = continuation_matches and all(
        item["technical_tolerance_passed"] for item in comparisons
    )
    result.update(
        structural_capture="complete",
        status="complete" if passed else "invalid",
        model_numerical_validation="passed" if passed else "failed",
        continuation_token_matches=continuation_matches,
        usable_for_calibration=False,
    )
    write_json(path, result)
    return passed
