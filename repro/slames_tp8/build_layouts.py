"""Build static EP8 layouts from a complete C256 native Top-6 decode capture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONCURRENCY = 256
VERIFY_ROWS = 8 * CONCURRENCY
TOP_K = 6
LAYERS = 40
RANKS = 8
LOCAL_EXPERTS = 48
EXPERTS = RANKS * LOCAL_EXPERTS
HOT_EXPERTS = 24
M_BLOCK_ROWS = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_capture(capture):
    manifest = read_json(capture / "manifest.json")
    require(
        manifest["state"] == "complete"
        and manifest["active"] is False
        and manifest["concurrency"] == CONCURRENCY
        and manifest["target_positions_per_step"] == VERIFY_ROWS
        and manifest["mean_routed_experts"] == TOP_K,
        "Expected a completed C256 baseline capture with full Top-6",
    )
    step_count = manifest["capture_steps"]
    shape = (step_count, LAYERS, LOCAL_EXPERTS)
    require(step_count > 0 and tuple(manifest["expert_counts_shape"]) == shape,
            "Invalid capture shape")
    observed = manifest["observed_steps"]
    require(len(observed) == step_count
            and observed == list(range(observed[0], observed[0] + step_count)),
            "Capture steps must be contiguous")

    counts = np.empty((step_count, LAYERS, EXPERTS), dtype=np.int32)
    identity = [[] for _ in range(LAYERS)]
    hashes = {}
    reference_requests = None
    for rank in range(RANKS):
        root = capture / f"rank{rank}"
        rank_manifest = read_json(root / "manifest.json")
        require(
            rank_manifest["rank"] == rank_manifest["ep_rank"] == rank
            and rank_manifest["state"] == "complete"
            and rank_manifest["active"] is False
            and rank_manifest["phase"] == "decode"
            and rank_manifest["top_k"] == TOP_K
            and rank_manifest["expected_concurrency"] == CONCURRENCY
            and rank_manifest["units"] == "received routed token-expert assignments",
            f"Unexpected capture metadata for rank {rank}",
        )
        with (root / "steps.jsonl").open() as source:
            steps = [json.loads(line) for line in source]
        require(len(steps) == step_count, f"Wrong step count for rank {rank}")
        for index, (step, expected_step) in enumerate(zip(steps, observed), 1):
            require(
                step["step"] == index and step["observed_step"] == expected_step
                and step["policy_active"] is False and step["requests"] == CONCURRENCY
                and step["prefill_tokens"] == step["preemptions"] == step["finished"] == 0
                and step["target_tokens"] == step["padded_target_tokens"] == VERIFY_ROWS
                and step["target_graph_mode"] == "FULL" and step["target_graph_replays"] == 1
                and step["scheduled_tokens"] == [VERIFY_ROWS // CONCURRENCY] * CONCURRENCY,
                f"Rank {rank} step {index} is not a complete pure-decode replay",
            )
            requests = set(step["request_ids"])
            if reference_requests is None:
                reference_requests = requests
            require(len(requests) == CONCURRENCY and requests == reference_requests,
                    f"Request membership changed at rank {rank} step {index}")

        path = root / "expert_counts.npy"
        native = np.load(path, allow_pickle=False)
        require(native.shape == shape and native.dtype == np.int32 and np.all(native >= 0),
                f"Invalid native counts for rank {rank}")
        require(np.all(native.sum(axis=2, dtype=np.int64) <= rank_manifest["max_output_size"]),
                f"Counts exceed native receive capacity on rank {rank}")
        hashes[str(path.relative_to(capture))] = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_ids = list(range(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS))
        mapping = rank_manifest["expert_global_ids"]
        require(len(mapping) == LAYERS, f"Wrong expert map length for rank {rank}")
        for layer, logical_ids in enumerate(mapping):
            require(logical_ids == expected_ids, f"Nonlinear source layout at layer {layer}, rank {rank}")
            identity[layer].append(logical_ids)
            counts[:, layer, logical_ids] = native[:, layer, :]
    require(np.all(counts.sum(axis=2, dtype=np.int64) == VERIFY_ROWS * TOP_K),
            "Every source layer and step must reconcile to 12,288 native routes")
    return counts, identity, observed, hashes


def arrange(layer_counts, *, hotspot=False):
    totals = layer_counts.sum(axis=0, dtype=np.int64).tolist()
    experts = sorted(range(EXPERTS), key=lambda expert: (-totals[expert], expert))
    rows = [[] for _ in range(RANKS)]
    if hotspot:
        cold = sorted(experts[HOT_EXPERTS:], key=lambda expert: (totals[expert], expert))
        rows[0] = experts[:HOT_EXPERTS] + cold[:LOCAL_EXPERTS - HOT_EXPERTS]
    assigned = set(rows[0])
    loads = [sum(totals[expert] for expert in row) for row in rows]
    for expert in experts:
        if expert in assigned:
            continue
        available = [rank for rank, row in enumerate(rows) if len(row) < LOCAL_EXPERTS]
        rank = min(available, key=lambda candidate: (loads[candidate], len(rows[candidate]), candidate))
        rows[rank].append(expert)
        loads[rank] += totals[expert]
    return [sorted(row) for row in rows]


def describe(loads):
    peak = loads.max(axis=-1)
    rho = peak / loads.mean(axis=-1)
    return {
        "mean_rho": float(rho.mean()),
        "max_rho": float(rho.max()),
        "mean_busiest_rank": float(peak.mean()),
        "max_busiest_rank": int(peak.max()),
        "mean_per_rank": loads.mean(axis=0).tolist(),
    }


def predict(counts, layout):
    for rows in layout:
        require(len(rows) == RANKS and all(len(row) == LOCAL_EXPERTS for row in rows)
                and sorted(expert for row in rows for expert in row) == list(range(EXPERTS)),
                "Every layer must be an exact permutation of its 384 logical experts")
    relocated = np.stack([counts[:, layer, :][:, rows] for layer, rows in enumerate(layout)], axis=1)
    routes = relocated.sum(axis=-1, dtype=np.int64)
    tiles = ((relocated + M_BLOCK_ROWS - 1) // M_BLOCK_ROWS).sum(axis=-1, dtype=np.int64)
    metrics = {"routed_assignments": routes, "outer_m_tiles": tiles}
    return {
        "all_layer_steps": {name: describe(values.reshape(-1, RANKS)) for name, values in metrics.items()},
        "per_layer": [
            {"layer": layer, **{name: describe(values[:, layer, :]) for name, values in metrics.items()}}
            for layer in range(LAYERS)
        ],
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="path to capture/c0256/baseline")
    parser.add_argument("output", type=Path, help="destination for the layout JSON files")
    args = parser.parse_args()
    capture = args.capture.resolve()
    counts, identity, steps, hashes = read_capture(capture)
    layouts = {
        "identity": identity,
        "balanced": [arrange(counts[:, layer]) for layer in range(LAYERS)],
        "hotspot24": [arrange(counts[:, layer], hotspot=True) for layer in range(LAYERS)],
    }
    predictions = {name: predict(counts, layout) for name, layout in layouts.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    for name, layout in layouts.items():
        write_json(args.output / f"{name}.json", {"schema": 1, "layout": name, "layers": layout})
    write_json(args.output / "predictions.json", {
        "schema": 1,
        "capture": str(capture),
        "expert_counts_sha256": hashes,
        "observed_steps": steps,
        "hotspot_rank": 0,
        "hotspot_experts_per_layer": HOT_EXPERTS,
        "m_block_rows": M_BLOCK_ROWS,
        "layouts": predictions,
    })
    for name, summary in predictions.items():
        print(f"{name}: mean route rho {summary['all_layer_steps']['routed_assignments']['mean_rho']:.3f}")


if __name__ == "__main__":
    main()
