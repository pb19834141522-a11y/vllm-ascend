"""Matched graph-mode controls; never toggle a Python branch under an old graph."""

import os
from pathlib import Path

from .io import write_json


def worker_control(worker, action, options=None):
    import torch

    from vllm.distributed import get_tensor_model_parallel_rank

    runner = worker.model_runner
    options = options or {}
    rank = get_tensor_model_parallel_rank()
    runtime = runner._slames_online
    if action == "cleanup":
        if hasattr(runner, "_matched_capture"):
            return worker_control(worker, "finish")
        return {"rank": rank, "observation_armed": False}
    if action == "switch":
        load = getattr(runtime, "load_recorder", None)
        if load is not None and load.armed:
            raise RuntimeError("Finish expert-load collection before switching/recapturing graphs")
        if load is not None and load.replay is not None and load.replay.armed:
            raise RuntimeError("Save the selected real MoE snapshot before switching graphs")
        import vllm.envs as vllm_envs

        # Disk compiler cache keys do not encode this runtime-only switch.
        # A cached enabled graph can otherwise be reused by the native arm.
        os.environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"
        vllm_envs.VLLM_DISABLE_COMPILE_CACHE = True
        from vllm.compilation.wrapper import (
            TorchCompileWithNoGuardsWrapper,
            reset_compile_wrapper,
        )
        from vllm.config import set_current_vllm_config

        active = options["active"]
        if type(active) is not bool:
            raise ValueError("active must be boolean")
        if hasattr(runner, "_matched_capture"):
            raise RuntimeError("Cannot switch while profiling")
        torch.npu.synchronize()
        draft_manager = getattr(runner.speculator, "query_cudagraph_manager", None)
        manager = runner.cudagraph_manager
        share_recapture_pool = (
            draft_manager is not None and os.getenv("SLAMES_TILE_SHARED_RECAPTURE") == "1"
        )
        manager.release_graphs()
        # torch_npu retires an emptied private pool. Reusing the old handle
        # triggers NPUCachingAllocator's use_count assertion on recapture.
        manager.pool = torch.npu.graph_pool_handle()
        if share_recapture_pool:
            # The original Target and Draft share one allocator pool. Releasing
            # both graphs here keeps Draft from pinning the retired Target pool.
            draft_manager.release_graphs()
            draft_manager.pool = manager.pool
            torch.npu.empty_cache()
        runtime.enabled = active
        implementation = options.get("implementation", runtime.implementation)
        if implementation not in ("fused", "reference"):
            raise ValueError("Unknown SLaMES implementation")
        runtime.implementation = implementation
        runtime.uses_compact = (
            implementation == "fused" and not runtime.config.diagnostics
        )
        runtime.clear()
        runtime.reset_statistics()
        models = [runner.model]
        # The draft never changes policy. Preserve its compiled model and graph
        # buffers rather than rebuilding it under the target compilation config.
        wrappers = []
        seen = set()
        for model in models:
            for module in model.modules():
                if isinstance(module, TorchCompileWithNoGuardsWrapper):
                    if id(module) not in seen:
                        seen.add(id(module))
                        wrappers.append(module)
        torch._dynamo.reset()
        for module in wrappers:
            with set_current_vllm_config(module.vllm_config):
                reset_compile_wrapper(module)
        original_draft_capture = runner.speculator.capture
        if not share_recapture_pool:
            runner.speculator.capture = lambda: None
        try:
            with set_current_vllm_config(runner.vllm_config):
                used = runner.capture_model()
        finally:
            runner.speculator.capture = original_draft_capture
        torch.npu.synchronize()
        if share_recapture_pool:
            torch.npu.empty_cache()
        return {
            "pid": os.getpid(),
            "rank": rank,
            "active": active,
            "implementation": implementation,
            "compile_cache_disabled": True,
            "target_graphs": len(runner.cudagraph_manager.graphs),
            "draft_graphs": len(draft_manager.graphs) if draft_manager else 0,
            "shared_graph_pool_recaptured": share_recapture_pool,
            "compile_wrappers_reset": len(wrappers),
            "capture_bytes": used,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        }
    if action == "arm":
        from .graph_acceptance import worker_graph_probe

        if hasattr(runner, "_matched_capture"):
            raise RuntimeError("Matched observation already armed")
        state = {"steps": [], "current": None, "methods": {}, "index": 0}
        directory = Path(options["directory"]) / f"tp_{rank:02d}"
        state["directory"] = directory
        state["profile"] = options.get("profile", False)
        state["delay"] = options.get("delay", 100)
        state["length"] = options.get("length", 30)
        state["captured"] = 0
        state["profile_active"] = False
        state["control_hidden"] = [] if options.get("control_hidden") else None
        if state["profile"]:
            from vllm.config import ProfilerConfig
            from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

            directory.mkdir(parents=True, exist_ok=True)
            state["profiler"] = TorchNPUProfilerWrapper._create_profiler(
                ProfilerConfig(
                    profiler="torch",
                    torch_profiler_dir=str(directory),
                    torch_profiler_record_shapes=True,
                    torch_profiler_with_stack=False,
                ),
                f"matched_{rank:02d}",
            )
        for name in ("prepare_inputs", "execute_model", "sample_tokens"):
            state["methods"][name] = (getattr(runner, name), name in vars(runner))
        if state["control_hidden"] is not None:
            state["methods"]["sample"] = (runner.sample, "sample" in vars(runner))

            def capture_sample(hidden, batch, grammar):
                if rank == 0 and state["current"]["prefill_tokens"]:
                    import numpy as np

                    lengths = runner.req_states.prompt_len.np[batch.idx_mapping_np]
                    n = batch.num_tokens
                    positions = batch.positions[:n].detach().cpu().clone()
                    inputs = batch.input_ids[:n].detach().cpu().clone()
                    prompt_lengths = torch.from_numpy(
                        np.repeat(lengths, batch.num_scheduled_tokens)
                    )
                    mask = positions < prompt_lengths
                    indices = [
                        int(req_id.rsplit(":", 1)[-1].split("-")[0])
                        for req_id in batch.req_ids
                    ]
                    request_indices = torch.from_numpy(
                        np.repeat(indices, batch.num_scheduled_tokens)
                    )
                    state["control_hidden"].append(
                        {
                            "hidden": hidden[:n].detach().cpu().clone()[mask],
                            "positions": positions[mask],
                            "inputs": inputs[mask],
                            "request_indices": request_indices[mask],
                        }
                    )
                return state["methods"]["sample"][0](hidden, batch, grammar)

            runner.sample = capture_sample

        def prepare(*args, **kwargs):
            batch = state["methods"]["prepare_inputs"][0](*args, **kwargs)
            import numpy as np

            prompts = runner.req_states.prompt_len.np[batch.idx_mapping_np]
            prefill = np.minimum(
                batch.num_scheduled_tokens,
                np.maximum(prompts - batch.num_computed_tokens_np, 0),
            )
            state["current"] = {
                "index": state["index"],
                "requests": batch.num_reqs,
                "prefill_tokens": int(prefill.sum()),
                "scheduled_tokens": batch.num_tokens,
                "draft_candidates": batch.num_draft_tokens,
            }
            return batch

        def execute(*args, **kwargs):
            dummy = kwargs.get("dummy_run", False) or kwargs.get("is_profile", False)
            if dummy:
                return state["methods"]["execute_model"][0](*args, **kwargs)
            state["index"] += 1
            if state["profile"] and state["index"] == state["delay"] + 1:
                torch.npu.synchronize()
                state["profiler"].start()
                state["profile_active"] = True
            return state["methods"]["execute_model"][0](*args, **kwargs)

        def sample(*args, **kwargs):
            result = state["methods"]["sample_tokens"][0](*args, **kwargs)
            row = state.pop("current")
            row["profiled"] = state["profile_active"]
            state["steps"].append(row)
            state["current"] = None
            if state["profile_active"]:
                state["captured"] += 1
                if state["captured"] == state["length"]:
                    torch.npu.synchronize()
                    state["profiler"].stop()
                    state["profile_active"] = False
            return result

        runner.prepare_inputs = prepare
        runner.execute_model = execute
        runner.sample_tokens = sample
        if state["profile"]:
            # Extra validation is installed only for the two untimed profiles.
            # Count actual graph launches within each recorded worker step.
            def profile_prepare(*args, **kwargs):
                batch = prepare(*args, **kwargs)
                probe = runner.cudagraph_manager._slames_probe
                state["current"]["target_graph_calls_before"] = probe["calls"]
                state["current"]["draft_graph_calls_before"] = probe["draft_calls"]
                return batch

            def profile_sample(*args, **kwargs):
                result = sample(*args, **kwargs)
                probe = runner.cudagraph_manager._slames_probe
                row = state["steps"][-1]
                row["target_graph_replays"] = probe["calls"] - row.pop(
                    "target_graph_calls_before"
                )
                row["draft_graph_replays"] = probe["draft_calls"] - row.pop(
                    "draft_graph_calls_before"
                )
                return result

            runner.prepare_inputs = profile_prepare
            runner.sample_tokens = profile_sample
        runner._matched_capture = state
        worker_graph_probe(worker, "arm")
        return {"rank": rank, "armed": True, "profile": state["profile"]}
    if action == "finish":
        from .graph_acceptance import worker_graph_probe

        state = runner._matched_capture
        if state["profile_active"]:
            torch.npu.synchronize()
            state["profiler"].stop()
        for name, (method, had_instance) in state["methods"].items():
            if had_instance:
                setattr(runner, name, method)
            else:
                delattr(runner, name)
        graphs = worker_graph_probe(worker, "finish")
        if rank == 0 and state["control_hidden"] is not None:
            chunks = state["control_hidden"]
            saved = {key: torch.cat([c[key] for c in chunks]) for key in chunks[0]}
            order = (saved["request_indices"] * 8192 + saved["positions"]).argsort()
            saved = {key: tensor[order] for key, tensor in saved.items()}
            state["directory"].mkdir(parents=True, exist_ok=True)
            torch.save(saved, state["directory"] / "control_prefill_hidden.pt")
        record = {
            "rank": rank,
            "pid": os.getpid(),
            "graphs": graphs,
            "active": runtime.enabled,
            "profile": state["profile"],
            "captured_steps": state["captured"],
            "steps": state["steps"],
            "collection": (
                "No MoE Python hooks; 100 real steps skipped, then 30 complete steps"
            ),
        }
        write_json(state["directory"] / "execution.json", record)
        del runner._matched_capture
        return {k: v for k, v in record.items() if k != "steps"}
    raise ValueError(f"Unknown matched profiling action: {action}")
