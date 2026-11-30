"""Post-hoc calibration tail diagnostics; never used to retune thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .evaluation import configurations
from .io import read_jsonl, write_json
from .policy import skip_counts


def generate(experiment):
    experiment = Path(experiment)
    stats = torch.load(experiment / "search/statistics.pt", weights_only=True)
    c = stats["c"]
    tables = [
        torch.load(p, weights_only=True)
        for p in sorted((experiment / "tables").glob("*.pt"))
    ]
    if len(tables) != 100:
        raise ValueError("Tail diagnostics require all one hundred frozen tables")
    q6 = torch.cat([t["delta"][:, :, 6] for t in tables], dim=1)
    q1 = torch.cat([t["delta"][:, :, 1] for t in tables], dim=1)
    high_q6 = torch.quantile(q6, 0.99, dim=1)
    high_q1 = torch.quantile(q1, 0.99, dim=1)
    report = {
        "scope": "Frozen teacher-forcing data; generation trajectories differ",
        "thresholds_retuned": False,
        "high_sensitivity_definition": (
            "Layer-wise q=1 or q=6 damage above its 99th percentile; descriptive"
        ),
        "conditions": {},
    }
    for rate in (25, 50, 75):
        artifact = json.loads((experiment / f"thresholds/skip_{rate}.json").read_text())
        tau, mu = artifact["thresholds"], artifact["layer_means"]
        qa, worst, selected_all = [], [], []
        high_counts = {"q1": 0, "q6": 0, "q1_pruned": 0, "q6_pruned": 0}
        for table in tables:
            n, p = len(table["positions"]), table["prompt_len"]
            q = torch.stack(
                [
                    skip_counts(table["weights"][layer], tau[layer], mu[layer])
                    for layer in range(40)
                ]
            )
            selected = table["delta"].gather(2, q.unsqueeze(-1)).squeeze(-1)
            selected_all.append(selected)
            risk = c[:, None] * selected
            qa.append(
                {
                    "sample_id": table["sample_id"],
                    "whole_sequence_proxy": float(risk.mean(1).sum()),
                    "prompt_proxy": float(risk[:, :p].mean(1).sum()),
                    "answer_proxy": float(risk[:, p:].mean(1).sum()),
                    "selected_damage_p99": float(torch.quantile(selected, 0.99)),
                    "selected_damage_max": float(selected.max()),
                    "actual_skip_rate": float(q.sum() / (40 * n * 6)),
                }
            )
            for label, reference in (("q1", high_q1), ("q6", high_q6)):
                damage = table["delta"][:, :, 1 if label == "q1" else 6]
                high = damage > reference[:, None]
                high_counts[label] += int(high.sum())
                high_counts[label + "_pruned"] += int((high & (q > 0)).sum())
            values, indices = torch.topk(selected.flatten(), min(8, selected.numel()))
            for value, index in zip(values.tolist(), indices.tolist(), strict=True):
                layer, position = divmod(index, n)
                worst.append(
                    {
                        "sample_id": table["sample_id"],
                        "layer": layer,
                        "input_position": position,
                        "region": "prompt" if position < p else "answer",
                        "q": int(q[layer, position]),
                        "cosine_distance": value,
                        "relative_l2": float(
                            table["relative_l2"][layer, position, q[layer, position]]
                        ),
                        "native_weights": table["weights"][layer, position].tolist(),
                    }
                )
        flat = torch.cat(selected_all, dim=1).flatten()
        correlations = []
        for condition in configurations():
            if condition["target"] != rate:
                continue
            directory = experiment / "evaluation_20261106" / condition["name"]
            path = directory / "quality/calibration/questions.jsonl"
            if not path.exists() or not (directory / "result.json").exists():
                continue
            generated = {r["sample_id"]: r for r in read_jsonl(path)}
            key = {
                "prefill": "prompt_proxy",
                "decode": "answer_proxy",
                "both": "whole_sequence_proxy",
            }[condition["phase"]]
            risks = np.asarray([r[key] for r in qa])
            wrong = np.asarray([not generated[r["sample_id"]]["correct"] for r in qa])
            correlation = (
                float(np.corrcoef(risks, wrong)[0, 1])
                if np.std(wrong) and np.std(risks)
                else None
            )
            correlations.append(
                {
                    "condition": condition["name"],
                    "proxy": key,
                    "pearson_proxy_vs_wrong": correlation,
                    "mean_proxy_wrong": float(risks[wrong].mean())
                    if wrong.any()
                    else None,
                    "mean_proxy_correct": float(risks[~wrong].mean())
                    if (~wrong).any()
                    else None,
                    "interpretation": (
                        "Descriptive association; no causal or predictor claim"
                    ),
                }
            )
        report["conditions"][str(rate)] = {
            "per_qa": qa,
            "high_sensitivity_counts": high_counts,
            "selected_damage_mean": float(flat.mean()),
            "selected_damage_p99": float(torch.quantile(flat, 0.99)),
            "selected_damage_max": float(flat.max()),
            "worst_64_positions": sorted(
                worst, key=lambda r: r["cosine_distance"], reverse=True
            )[:64],
            "generation_associations": correlations,
        }
    write_json(experiment / "analysis/calibration_risk_diagnostics.json", report)
    return {"risk_diagnostics_complete": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.experiment_output)))


if __name__ == "__main__":
    main()
