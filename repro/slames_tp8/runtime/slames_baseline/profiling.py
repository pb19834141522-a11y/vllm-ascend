"""Separate representative NPU traces; never included in formal speed results."""

from pathlib import Path

from .io import write_json
from .rpc import call


def worker_profile(worker, action, directory):
    import torch

    from vllm.config import ProfilerConfig
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

    runner = worker.model_runner
    rank = get_tensor_model_parallel_rank()
    target = Path(directory) / f"tp_{rank:02d}"
    if action == "start":
        if hasattr(runner, "_slames_profiler"):
            raise ValueError("Representative profiler is already active")
        target.mkdir(parents=True, exist_ok=True)
        config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=str(target),
            torch_profiler_record_shapes=True,
            torch_profiler_with_stack=False,
        )
        profiler = TorchNPUProfilerWrapper._create_profiler(
            config, f"slames_tp_{rank:02d}"
        )
        state = {"profiler": profiler, "counts": [], "hooks": []}
        for module in runner.model.modules():
            if type(module).__name__ != "DeepseekV41MoE":
                continue
            layer = module.layer_idx

            def counts(module, args, result, layer=layer):
                from vllm_ascend.ascend_forward_context import _EXTRA_CTX

                # Hooks observe eager prefills. Python hooks are not executed
                # on graph replay; label this scope explicitly in the artifact.
                native = _EXTRA_CTX.moe_comm_method.expert_token_nums
                state["counts"].append((layer, native.detach().clone()))

            state["hooks"].append(module.register_forward_hook(counts))
        torch.npu.synchronize()
        profiler.start()
        runner._slames_profiler = state
        return {"rank": rank, "started": True}
    if action != "stop":
        raise ValueError("Unknown profiling action")
    state = runner._slames_profiler
    for handle in state["hooks"]:
        handle.remove()
    torch.npu.synchronize()
    state["profiler"].stop()
    rows = [
        {"layer": layer, "expert_token_nums": tensor.cpu().tolist()}
        for layer, tensor in state["counts"]
    ]
    write_json(
        target / "native_expert_counts.json",
        {
            "scope": "Eager forwards only; graph replay uses captured operators",
            "forwards": rows,
        },
    )
    del runner._slames_profiler
    return {"rank": rank, "stopped": True, "eager_moe_forwards": len(rows)}


def run(llm, output, samples, session, condition):
    from vllm import SamplingParams

    from .performance import fixed_prompts
    from .route_diagnostic import allow_diagnostic

    call(llm, allow_diagnostic, args=(False,))
    directory = Path(session) / "profiling"
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=8, ignore_eos=True)
    # Profiling starts after every formal quality and speed run for this
    # configuration. Nothing from these diagnostic requests enters its scores.
    llm.collective_rpc("slames_online_report", args=(True,))
    started = call(llm, worker_profile, args=("start", str(directory)))
    try:
        for concurrency in (1, 32):
            result = llm.generate(
                fixed_prompts(128, concurrency), sampling, use_tqdm=False
            )
            if any(len(g.outputs[0].token_ids) != 8 for g in result):
                raise ValueError("Representative profiling workload changed")
    finally:
        stopped = call(llm, worker_profile, args=("stop", str(directory)))
    routing = llm.collective_rpc("slames_online_report", args=(True,))
    write_json(
        directory / "summary.json",
        {
            "condition": condition,
            "complete": True,
            "excluded_from_formal_timing": True,
            "input_tokens": 128,
            "output_tokens": 8,
            "concurrency": [1, 32],
            "started": started,
            "stopped": stopped,
            "routing": routing,
            "offline_analysis_required": True,
            "native_counter_observations": sum(
                s["eager_moe_forwards"] for s in stopped
            ),
        },
    )
    return {"representative_profiling_complete": True}
