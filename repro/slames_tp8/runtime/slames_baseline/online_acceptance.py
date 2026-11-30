"""Check reference masks, the reserved expert bucket and real expert counts."""

import json
from pathlib import Path

import numpy as np

from .execution_acceptance import worker_compare
from .io import write_json
from .rpc import call


def worker_setup(worker, thresholds_path, phase, mode, force_count, capture):
    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import cpu_copy, save_tensors
    from .online import install

    runner = worker.model_runner
    if getattr(runner, "_slames_online", None) is not None:
        raise ValueError("Online runtime is already installed")
    runtime = install(
        runner,
        {
            "enabled": True,
            "phase": phase,
            "thresholds_path": thresholds_path,
            "diagnostics": True,
        },
    )
    runtime.mode, runtime.force_count = mode, force_count
    runtime.probe_handles = []
    runtime.native_counts = {}
    rank = get_tensor_model_parallel_rank()
    for module in runner.model.modules():
        if capture is None:
            break
        if type(module).__name__ != "DeepseekV41MoE":
            continue
        layer = module.layer_idx

        def capture_counts(module, args, kwargs, result, layer=layer):
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX

            counts = cpu_copy(_EXTRA_CTX.moe_comm_method.expert_token_nums)
            runtime.native_counts[layer] = counts.tolist()
            save_tensors(
                Path(capture) / f"tp_{rank:02d}" / f"layer_{layer:02d}.pt",
                {"expert_token_nums": counts, "moe_output": cpu_copy(result)},
            )

        runtime.probe_handles.append(
            module.register_forward_hook(capture_counts, with_kwargs=True)
        )
    runner._slames_online = runtime
    return {"installed": True, "rank": rank, "mode": mode, "force_count": force_count}


def worker_status(worker):
    runtime = worker.model_runner._slames_online
    return {
        "histogram": runtime.histogram.cpu().tolist(),
        "native_expert_counts": runtime.native_counts,
        "bad_routes": int(runtime.bad_routes.cpu()),
    }


def worker_finish(worker):
    runner = worker.model_runner
    runtime = runner._slames_online
    for handle in runtime.probe_handles:
        handle.remove()
    runtime.teardown()
    runner._slames_online = None
    return {"removed": True}


def run(llm, output, samples):
    from vllm import SamplingParams

    execution = json.loads((output / "execution_acceptance/summary.json").read_text())
    if not execution["technical_tolerance_passed"]:
        resolution = output / "execution_difference_resolution.json"
        if not resolution.exists() or not json.loads(resolution.read_text()).get(
            "native_shape_effect_investigated"
        ):
            raise ValueError(
                "Prefill/incremental differences require investigation before expansion"
            )
    thresholds = str(output / "thresholds/skip_50.json")
    directory = output / "online_acceptance"
    reports = []
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=1)
    conditions = (
        ("zero", "bucket", 0),
        ("half_reference", "reference", None),
        ("half_bucket", "bucket", None),
        ("empty_reference", "reference", 6),
        ("empty_bucket", "bucket", 6),
    )
    for sample in samples[:8]:
        sid = sample["sample_id"]
        results = {}
        for label, mode, count in conditions:
            condition = directory / sid / label
            condition.mkdir(parents=True, exist_ok=False)
            llm.collective_rpc("slames_calibration_mode", args=("idle",))
            call(
                llm,
                worker_setup,
                args=(thresholds, "both", mode, count, str(condition / "moe")),
            )
            try:
                llm.collective_rpc(
                    "slames_reference_arm", args=(str(condition / "final"), sample)
                )
                llm.generate(
                    [{"prompt_token_ids": sample["full_token_ids"]}],
                    sampling,
                    use_tqdm=False,
                )
                states = llm.collective_rpc("slames_reference_disable")
                if any(row.get("finite") is False for row in states):
                    raise ValueError("Non-finite reserved-bucket output")
                statistics = call(llm, worker_status)
                if any(row["bad_routes"] for row in statistics):
                    raise ValueError("Invalid native routes during online acceptance")
            finally:
                call(llm, worker_finish)
            histograms = np.asarray([s["histogram"] for s in statistics]).sum(0)
            native_counts = np.asarray(
                [
                    [
                        s["native_expert_counts"][str(layer)]
                        if str(layer) in s["native_expert_counts"]
                        else s["native_expert_counts"][layer]
                        for layer in range(40)
                    ]
                    for s in statistics
                ]
            )
            # Store both interpretations; q=0 identifies whether the extension
            # exposes per-expert counts or cumulative counts in this binary.
            record = {
                "histogram": histograms.tolist(),
                "native_counts_sum_per_layer": native_counts.sum(axis=(0, 2)).tolist(),
                "native_counts_last_per_layer": native_counts[:, :, -1].sum(0).tolist(),
                "final_hidden": str(condition / "final" / sid / "final_hidden.pt"),
            }
            write_json(condition / "statistics.json", record)
            results[label] = record
        comparisons = {}
        for label, base_label in (
            ("zero", None),
            ("half_bucket", "half_reference"),
            ("empty_bucket", "empty_reference"),
        ):
            baseline = (
                output / "captures" / sid / "tp_00/final_hidden.pt"
                if base_label is None
                else Path(results[base_label]["final_hidden"])
            )
            comparison = call(
                llm,
                worker_compare,
                args=(
                    str(baseline),
                    results[label]["final_hidden"],
                    sample,
                    str(directory / sid / f"{label}_distances.pt"),
                ),
            )
            comparisons[label] = comparison[0]
        expected = len(sample["full_token_ids"]) * 6
        if results["zero"]["native_counts_sum_per_layer"] == [expected] * 40:
            key = "native_counts_sum_per_layer"
        elif results["zero"]["native_counts_last_per_layer"] == [expected] * 40:
            key = "native_counts_last_per_layer"
        else:
            raise ValueError(
                "Native expert-count output does not match the complete q=0 work"
            )
        counts = results["half_bucket"][key]
        histogram = np.asarray(results["half_bucket"]["histogram"])
        expected_kept = (histogram * (6 - np.arange(7))).sum(axis=(1, 2)).tolist()
        real_work_matches = (
            counts == expected_kept and results["empty_bucket"][key] == [0] * 40
        )
        record = {
            "sample_id": sid,
            "comparisons": comparisons,
            "count_field": key,
            "real_expert_work_matches_masks": real_work_matches,
            "conditions": results,
        }
        reports.append(record)
        write_json(directory / "summary.json", {"samples": reports})
        if not comparisons["zero"]["hidden_bitwise_equal"]:
            raise ValueError("q=0 online hook changed the native baseline")
        if (
            not all(c["technical_tolerance_passed"] for c in comparisons.values())
            or not real_work_matches
        ):
            raise ValueError("Reserved-bucket numeric or real-work acceptance failed")
    result = {
        "samples": reports,
        "reference_and_bucket_eager_passed": True,
        "all_empty_routing_passed": True,
        "real_expert_assignment_reduction_verified": True,
        "phase_and_graph_acceptance": "pending",
        "prefill_incremental_technical_tolerance_passed": execution[
            "technical_tolerance_passed"
        ],
    }
    write_json(directory / "summary.json", result)
    return {key: value for key, value in result.items() if key != "samples"}
