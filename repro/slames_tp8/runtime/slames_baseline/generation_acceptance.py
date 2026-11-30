"""Check real generation positions, graph padding, and untouched draft MoEs."""

from pathlib import Path

import numpy as np

from .io import write_json
from .rpc import call


def worker_probe(worker, action, directory):
    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import cpu_copy

    runner = worker.model_runner
    rank = get_tensor_model_parallel_rank()
    if action == "arm":
        if hasattr(runner, "_slames_position_probe"):
            raise ValueError("Generation position probe is already armed")
        runtime = getattr(runner, "_slames_online", None)
        target_ids = {id(m[0]) for m in runtime.methods} if runtime else set()
        draft_moes = []
        if runner.speculator is not None:
            for module in runner.speculator.model.modules():
                if type(module).__name__ == "AscendRoutedExperts":
                    if id(module) in target_ids:
                        raise ValueError(
                            "A draft MoE shares the target masking wrapper"
                        )
                    method = module._select_experts
                    if "OnlineRuntime" in getattr(method, "__qualname__", ""):
                        raise ValueError("Expert skipping was installed on the draft")
                    draft_moes.append(type(module).__name__)
        state = {
            "original": runner.prepare_inputs,
            "had_instance": "prepare_inputs" in vars(runner),
            "steps": [],
            "draft_moes": draft_moes,
            "speculative": runner.speculator is not None,
        }

        def prepare(*args, **kwargs):
            batch = state["original"](*args, **kwargs)
            if rank == 0:
                n = batch.num_tokens
                prompt_lengths = runner.req_states.prompt_len.np[batch.idx_mapping_np]
                boundaries = np.repeat(prompt_lengths, batch.num_scheduled_tokens)[:n]
                positions = cpu_copy(batch.positions[:n]).tolist()
                padding = cpu_copy(batch.is_padding[:n]).tolist()
                phases = [
                    0 if pad else 1 if pos < boundary else 2
                    for pos, pad, boundary in zip(
                        positions, padding, boundaries, strict=True
                    )
                ]
                observed = (
                    cpu_copy(runtime.phases[:n]).tolist()
                    if runtime is not None and runtime.enabled
                    else None
                )
                phase_mismatches = (
                    sum(a != b for a, b in zip(phases, observed, strict=True))
                    if observed is not None
                    else 0
                )
                padding_nonzero = (
                    int(cpu_copy(runtime.phases[n:]).count_nonzero())
                    if runtime is not None and runtime.enabled
                    else 0
                )
                state["steps"].append(
                    {
                        "positions": positions,
                        "input_ids": cpu_copy(batch.input_ids[:n]).tolist(),
                        "phases": phases,
                        "observed_phases": observed,
                        "phase_mismatches": phase_mismatches,
                        "padding_nonzero": padding_nonzero,
                        "request_ids": list(batch.req_ids),
                        "scheduled_tokens": batch.num_scheduled_tokens.tolist(),
                        "draft_candidates": batch.num_draft_tokens,
                        "prefill": phases.count(1),
                        "decode": phases.count(2),
                    }
                )
            return batch

        runner.prepare_inputs = prepare
        runner._slames_position_probe = state
        return {
            "armed": True,
            "draft_moes": len(draft_moes),
            "draft_has_no_target_masks": True,
        }
    if action != "finish":
        raise ValueError("Unknown generation probe action")
    state = runner._slames_position_probe
    if state["had_instance"]:
        runner.prepare_inputs = state["original"]
    else:
        del runner.prepare_inputs
    del runner._slames_position_probe
    result = {
        "rank": rank,
        "speculative": state["speculative"],
        "draft_moes": len(state["draft_moes"]),
        "draft_has_no_target_masks": True,
    }
    if rank == 0:
        write_json(
            Path(directory) / "logical_positions.json", {"steps": state["steps"]}
        )
        result.update(
            {
                "prefill": sum(s["prefill"] for s in state["steps"]),
                "decode": sum(s["decode"] for s in state["steps"]),
                "draft_candidates": sum(s["draft_candidates"] for s in state["steps"]),
                "phase_mismatches": sum(s["phase_mismatches"] for s in state["steps"]),
                "padding_nonzero": sum(s["padding_nonzero"] for s in state["steps"]),
            }
        )
    return result


def run(llm, output, samples, session, condition):
    from vllm import SamplingParams

    from .graph_acceptance import worker_graph_probe
    from .route_diagnostic import allow_diagnostic

    call(llm, allow_diagnostic, args=(False,))
    directory = Path(session) / "generation_acceptance"
    reports = []
    # Six single-request cases plus one mixed batch cover all eight fixed
    # check samples. This workload is diagnostic and excluded from scoring.
    batches = [[s] for s in samples[:6]] + [samples[6:8]]
    for index, batch in enumerate(batches):
        target = directory / f"batch_{index:02d}"
        llm.collective_rpc("slames_online_report", args=(True,))
        installed = call(llm, worker_probe, args=("arm", str(target)))
        call(llm, worker_graph_probe, args=("arm",))
        generated = llm.generate(
            [{"prompt_token_ids": s["prompt_token_ids"]} for s in batch],
            SamplingParams(temperature=0, seed=0, max_tokens=16, ignore_eos=True),
            use_tqdm=False,
        )
        probes = call(llm, worker_probe, args=("finish", str(target)))
        graphs = call(llm, worker_graph_probe, args=("finish",))
        states = llm.collective_rpc("slames_online_report", args=(True,))
        if len(generated) != len(batch) or any(
            len(g.outputs[0].token_ids) != 16 for g in generated
        ):
            raise ValueError("Generation acceptance changed its fixed workload")
        if not all(p["calls"] > 0 for p in graphs):
            raise ValueError("Generation acceptance did not exercise real graph replay")
        enabled = [s for s in states if s["enabled"]]
        if condition["target"] is not None:
            if len(enabled) != 8 or any(s["bad_routes"] for s in enabled):
                raise ValueError("Missing masking runtime or invalid native routes")
            from .route_statistics import aggregate as aggregate_routes

            rows, skipped, _ = aggregate_routes(states)
            expected = np.asarray([probes[0]["prefill"], probes[0]["decode"]])
            if not np.all(rows == expected[None, :]):
                raise ValueError(
                    "Real generation route statistics disagree with logical positions"
                )
            phase = condition["phase"]
            if phase == "prefill" and skipped[:, 1].sum():
                raise ValueError(
                    "Prefill-only pruning touched generated verification positions"
                )
            if phase == "decode" and skipped[:, 0].sum():
                raise ValueError("Decode-only pruning touched prompt positions")
        elif enabled:
            raise ValueError("The baseline unexpectedly installed expert skipping")
        if condition["speculative"] and not probes[0]["draft_candidates"]:
            raise ValueError("DSpark acceptance did not verify any draft candidates")
        if condition["speculative"] and not all(p["draft_calls"] > 0 for p in graphs):
            raise ValueError("DSpark acceptance did not replay the draft graph")
        record = {
            "batch": index,
            "sample_ids": [s["sample_id"] for s in batch],
            "installed": installed,
            "probes": probes,
            "graphs": graphs,
            "routing": states,
            "outputs": [
                {"text": g.outputs[0].text, "token_ids": list(g.outputs[0].token_ids)}
                for g in generated
            ],
        }
        reports.append(record)
        write_json(
            directory / "summary.json", {"condition": condition, "batches": reports}
        )
    write_json(
        directory / "summary.json",
        {
            "condition": condition,
            "batches": reports,
            "passed": True,
            "padding_excluded": True,
            "draft_unpruned": True,
        },
    )
    return {"generation_acceptance_passed": True}
