"""Stream fixed QA baselines, local replays and 40 full-model perturbations."""

import argparse
import json
import os
import time
from pathlib import Path

from .data import ROOT
from .io import read_jsonl, sha256_file, write_json


def compact_sample(output, sample, keep_activations):
    import torch

    from .capture import save_tensors

    sid, n = sample["sample_id"], len(sample["full_token_ids"])
    weights = torch.empty((40, n, 6), dtype=torch.float32)
    ids = torch.empty((40, n, 6), dtype=torch.int32)
    delta = torch.zeros((40, n, 7), dtype=torch.float32)
    relative = torch.zeros_like(delta)
    for layer in range(40):
        route_coverage, local_coverage = [], []
        for rank in range(8):
            capture = (
                output / "captures" / sid / f"tp_{rank:02d}" / f"layer_{layer:02d}.pt"
            )
            local_path = (
                output / "local" / sid / f"tp_{rank:02d}" / f"layer_{layer:02d}.pt"
            )
            baseline = torch.load(capture, weights_only=True)
            local = torch.load(local_path, weights_only=True)
            route = baseline["routes"]
            mask = route["mapping"]["valid"]
            positions = route["mapping"]["positions"][mask]
            local_positions = local["positions"]
            route_coverage.extend(positions.tolist())
            local_coverage.extend(local_positions.tolist())
            weights[layer, positions] = route["weights_fp32"][mask]
            ids[layer, positions] = route["ids"][mask]
            delta[layer, local_positions, 1:] = local["cosine_distance"]
            relative[layer, local_positions, 1:] = local["relative_l2"]
        if sorted(route_coverage) != list(range(n)) or sorted(local_coverage) != list(
            range(n)
        ):
            raise RuntimeError(f"Layer {layer}: incomplete token-matched local data")
    table = output / "tables" / f"{sid}.pt"
    save_tensors(
        table,
        {
            "sample_id": sid,
            "full_token_ids": torch.tensor(sample["full_token_ids"]),
            "prompt_len": sample["prompt_len"],
            "positions": torch.arange(n),
            "weights": weights,
            "ids": ids,
            "delta": delta,
            "relative_l2": relative,
            "q0": "zero reference; hardware checked on first eight QA",
        },
    )
    if not keep_activations:
        for root in (output / "captures" / sid, output / "local" / sid):
            for path in root.glob("tp_*/layer_*.pt"):
                path.unlink()
    write_json(
        output / "tables" / f"{sid}.json",
        {
            "sample_id": sid,
            "tokens": n,
            "layers": 40,
            "alignment": "exactly once by logical input position",
            "raw_activations_retained": keep_activations,
            "table_sha256": sha256_file(table),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100, choices=range(8, 101))
    parser.add_argument("--run-model", action="store_true")
    args = parser.parse_args()
    if not args.run_model:
        print("Prepared only; no device or model started")
        return
    if args.output.exists():
        raise FileExistsError("Use a fresh calibration directory")
    args.output.mkdir(parents=True)
    write_json(
        args.output / "status.json",
        {"phase": "loading", "samples_requested": args.limit},
    )
    from vllm import LLM, SamplingParams

    from .verify import verify_sample

    config_path = ROOT / "configs/baseline_capture_deterministic_diagnostic.json"
    engine = json.loads(config_path.read_text())
    engine["worker_extension_cls"] = (
        "slames_baseline.calibration_worker.CalibrationWorkerExtension"
    )
    samples = read_jsonl(ROOT / "data/calibration.jsonl")[: args.limit]
    llm, timings, global_rows = None, [], []
    frozen = ROOT / "runs/tp8_deterministic_smoke8_20261105/reference"
    try:
        llm = LLM(**engine)
        execution = llm.collective_rpc(
            "slames_diagnostic_determinism", args=(True, False)
        )
        llm.collective_rpc(
            "slames_calibration_setup", args=(str(args.output / "captures"),)
        )
        write_json(
            args.output / "run.json",
            {
                "engine": engine,
                "execution": execution,
                "devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "communication_ports": {
                    "npu": os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE"),
                    "host": os.environ.get("HCCL_HOST_SOCKET_PORT_RANGE"),
                },
                "dataset_sha256": sha256_file(ROOT / "data/calibration.jsonl"),
                "sample_ids": [s["sample_id"] for s in samples],
                "implementation": json.loads(
                    (ROOT / "provenance/implementation.json").read_text()
                ),
                "reference_path": "native IDs, zero weights; no acceleration claim",
                "sampling": {"temperature": 0, "seed": 0, "max_tokens": 1},
                "scope": "calibration, not free-generation quality or speed",
            },
        )
        sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
        # Separate fixed warmup set, no recorded calibration statistics.
        for sample in read_jsonl(ROOT / "data/warmup.jsonl"):
            llm.generate(
                [{"prompt_token_ids": sample["full_token_ids"]}],
                sampling,
                use_tqdm=False,
            )
        for index, sample in enumerate(samples):
            sid = sample["sample_id"]
            start = time.monotonic()
            write_json(
                args.output / "status.json",
                {
                    "phase": "baseline_and_local",
                    "index": index,
                    "sample_id": sid,
                    "samples_requested": args.limit,
                },
            )
            llm.collective_rpc(
                "slames_calibration_arm",
                args=(sample, str(args.output / "local"), index < 8),
            )
            write_json(args.output / "captures" / sid / "sample.json", sample)
            llm.generate(
                [{"prompt_token_ids": sample["full_token_ids"]}],
                sampling,
                use_tqdm=False,
            )
            states = llm.collective_rpc("slames_calibration_status")
            if any(
                state["local_layers"] != list(range(40)) or state["replaying"]
                for state in states
            ):
                raise RuntimeError("Incomplete or still-active local replay")
            verify_sample(args.output / "captures", sample)
            if index < 8:
                checks = llm.collective_rpc(
                    "slames_reference_compare",
                    args=(str(frozen), str(args.output / "captures"), sample),
                )
                write_json(
                    args.output / "checks" / f"{sid}.json",
                    {"local_status": states, "final_reference": checks},
                )
                if not all(row["hidden_bitwise_equal"] for row in checks):
                    raise RuntimeError("Local replays changed normal baseline output")
            local_done = time.monotonic()
            for layer in range(40):
                write_json(
                    args.output / "status.json",
                    {
                        "phase": "global_perturbation",
                        "index": index,
                        "sample_id": sid,
                        "layer": layer,
                        "samples_requested": args.limit,
                    },
                )
                llm.collective_rpc("slames_calibration_mode", args=("global", layer))
                temporary = args.output / "temporary" / f"layer_{layer:02d}"
                llm.collective_rpc(
                    "slames_reference_arm", args=(str(temporary), sample)
                )
                llm.generate(
                    [{"prompt_token_ids": sample["full_token_ids"]}],
                    sampling,
                    use_tqdm=False,
                )
                state = llm.collective_rpc("slames_reference_disable")
                if any(row.get("finite") is False for row in state):
                    raise RuntimeError("Non-finite global perturbation")
                hidden = temporary / sid / "final_hidden.pt"
                compared = llm.collective_rpc(
                    "slames_calibration_kl",
                    args=(
                        str(args.output / "captures" / sid / "tp_00/final_hidden.pt"),
                        str(hidden),
                        sample,
                        str(args.output / "global" / sid / f"layer_{layer:02d}.pt"),
                    ),
                )
                row = {"sample_id": sid, "layer": layer, **compared[0]}
                if row.get("minimum", 0) < -1e-5:
                    raise RuntimeError("Materially negative FP32 KL; investigate")
                global_rows.append(row)
                hidden.unlink()
            llm.collective_rpc("slames_calibration_mode", args=("idle",))
            compact_sample(args.output, sample, keep_activations=index < 8)
            timings.append(
                {
                    "sample_id": sid,
                    "index": index,
                    "baseline_and_local_seconds": local_done - start,
                    "global_and_compaction_seconds": time.monotonic() - local_done,
                    "total_seconds": time.monotonic() - start,
                }
            )
            write_json(args.output / "timings.json", timings)
            write_json(args.output / "global_summary.json", global_rows)
            if index == 7:
                write_json(
                    args.output / "functional_checks.json",
                    {
                        "samples": 8,
                        "all_q0_replays_equal": True,
                        "baseline_final_hidden_unchanged": True,
                        "all_40_global_perturbations_finite": True,
                        "full_prefill_vs_incremental": "pending separate check",
                        "production_bucket_phase_and_graphs": "pending",
                    },
                )
            print(json.dumps(timings[-1]), flush=True)
        write_json(
            args.output / "status.json",
            {
                "phase": "sensitivity_data_complete",
                "samples": len(samples),
                "tokens": sum(len(s["full_token_ids"]) for s in samples),
                "threshold_search": "pending",
                "formal_acceptance": "pending remaining execution-path checks",
            },
        )
        llm.collective_rpc("slames_calibration_mode", args=("idle",))
        # Keep model available for end-to-end candidate evaluation below.
        from .search import search_and_evaluate

        search_and_evaluate(llm, args.output, samples)
        llm.collective_rpc("slames_calibration_teardown")
    except Exception as error:
        write_json(
            args.output / "status.json",
            {
                "phase": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "samples_completed": len(timings),
            },
        )
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == "__main__":
    main()
