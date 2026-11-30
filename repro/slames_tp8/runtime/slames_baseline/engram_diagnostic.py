"""Trace layer-one Engram boundaries across two prefill lengths."""

from pathlib import Path

import torch

from .io import write_json
from .prefill_prefix_diagnostic import distance
from .rpc import call


def worker_arm(worker, output, length):
    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import cpu_copy

    runner = worker.model_runner
    layer = next(
        m
        for m in runner.model.modules()
        if type(m).__name__ == "DeepseekV41DecoderLayer" and m.layer_idx == 1
    )
    rank = get_tensor_model_parallel_rank()
    values, handles = {}, []
    for label, module in (
        ("engram", layer.engram),
        ("wkv", layer.engram.wkv),
        ("layer", layer),
    ):

        def enter(module, args, kwargs, label=label):
            for index, item in enumerate(args):
                if label == "engram" and index == 3:
                    continue  # Immutable rotation weights have no token axis.
                if isinstance(item, torch.Tensor):
                    values[f"{label}.input.{index}"] = cpu_copy(item)

        def leave(module, args, kwargs, result, label=label):
            items = result if isinstance(result, tuple) else (result,)
            for index, item in enumerate(items):
                if isinstance(item, torch.Tensor):
                    values[f"{label}.output.{index}"] = cpu_copy(item)

        handles.append(module.register_forward_pre_hook(enter, with_kwargs=True))
        handles.append(module.register_forward_hook(leave, with_kwargs=True))
    runner._slames_engram_probe = (handles, values, output, length, rank)
    return {"armed": True, "rank": rank}


def worker_finish(worker):
    from .capture import save_tensors

    runner = worker.model_runner
    handles, values, output, length, rank = runner._slames_engram_probe
    for handle in handles:
        handle.remove()
    save_tensors(
        Path(output) / f"tp_{rank:02d}.pt", {"length": length, "values": values}
    )
    del runner._slames_engram_probe
    return {"rank": rank, "keys": list(values)}


def run(llm, output, samples):
    from vllm import SamplingParams

    from .route_diagnostic import allow_diagnostic

    call(llm, allow_diagnostic, args=(False,))
    sample = samples[0]
    directory = output / "engram_diagnostic"
    llm.collective_rpc("slames_calibration_mode", args=("idle",))
    for label, ids in (
        ("full", sample["full_token_ids"]),
        ("prompt", sample["prompt_token_ids"]),
    ):
        call(llm, worker_arm, args=(str(directory / label), len(ids)))
        llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(temperature=0, seed=0, max_tokens=1),
            use_tqdm=False,
        )
        call(llm, worker_finish)
    reports = {}
    p = sample["prompt_len"]
    keys = torch.load(directory / "full/tp_00.pt", weights_only=True)["values"].keys()
    for key in keys:
        tensors = []
        for label in ("full", "prompt"):
            pieces = []
            for rank in range(8):
                saved = torch.load(
                    directory / label / f"tp_{rank:02d}.pt", weights_only=True
                )
                tensor = saved["values"][key]
                if key == "layer.input.0":
                    if rank == 0:
                        pieces.append(tensor[:p])
                else:
                    local = (saved["length"] + 7) // 8
                    positions = torch.arange(rank * local, rank * local + len(tensor))
                    pieces.append(tensor[positions < p])
            tensors.append(torch.cat(pieces))
        reports[key] = distance(*tensors)
    write_json(directory / "summary.json", reports)
    return reports


def worker_projection(worker, output):
    import torch_npu

    from vllm.distributed import get_tensor_model_parallel_rank

    from .capture import cpu_copy, save_tensors

    rank = get_tensor_model_parallel_rank()
    if rank != 0:
        return {"rank": rank, "scope": "independent replicated Engram projection"}
    directory = Path(output) / "engram_diagnostic"
    full = torch.load(directory / "full/tp_00.pt", weights_only=True)["values"][
        "wkv.input.0"
    ]
    prefix = torch.load(directory / "prompt/tp_00.pt", weights_only=True)["values"][
        "wkv.input.0"
    ]
    if not torch.equal(full[: len(prefix)], prefix):
        raise ValueError("Projection isolation inputs do not match")
    layer = next(
        m
        for m in worker.model_runner.model.modules()
        if type(m).__name__ == "DeepseekV41DecoderLayer" and m.layer_idx == 1
    ).engram.wkv
    device = worker.model_runner.device
    a, b = full.to(device), prefix.to(device)
    with torch.inference_mode():
        full_outputs = [cpu_copy(layer(a)) for _ in range(3)]
        prompt_outputs = [cpu_copy(layer(b)) for _ in range(3)]
        n = len(b)
        if not hasattr(layer, "weight_scale"):
            result = {
                "full_rows": len(full),
                "prompt_rows": len(prefix),
                "weight_dtype": str(layer.weight.dtype),
                "parameter_layout": {
                    name: {"dtype": str(p.dtype), "shape": list(p.shape)}
                    for name, p in layer.named_parameters()
                },
                "method_class": type(layer.quant_method).__module__
                + "."
                + type(layer.quant_method).__name__,
                "full_repeats_bitwise_equal": all(
                    torch.equal(full_outputs[0], t) for t in full_outputs[1:]
                ),
                "prompt_repeats_bitwise_equal": all(
                    torch.equal(prompt_outputs[0], t) for t in prompt_outputs[1:]
                ),
                "whole_projection_row_shape_difference": distance(
                    full_outputs[0][:n], prompt_outputs[0]
                ),
                "quantized_gemm_probe": (
                    "not applied: this projection has no native weight_scale"
                ),
            }
            save_tensors(
                directory / "projection_isolation.pt",
                {"full_outputs": full_outputs, "prompt_outputs": prompt_outputs},
            )
            write_json(directory / "projection_isolation.json", result)
            return result
        qa, sa = torch_npu.npu_dynamic_quant(a, dst_type=torch.int8)
        qb, sb = torch_npu.npu_dynamic_quant(b, dst_type=torch.int8)
        n = len(b)
        # Hold both quantized activations and per-token scales fixed while only
        # changing the matrix's row count passed to the native quantized GEMM.
        ma = torch_npu.npu_quant_matmul(
            qa,
            layer.weight,
            layer.weight_scale,
            pertoken_scale=sa,
            bias=None,
            output_dtype=a.dtype,
        )
        mb = torch_npu.npu_quant_matmul(
            qa[:n].contiguous(),
            layer.weight,
            layer.weight_scale,
            pertoken_scale=sa[:n].contiguous(),
            bias=None,
            output_dtype=a.dtype,
        )
        qa, qb, sa, sb, ma, mb = [cpu_copy(t) for t in (qa, qb, sa, sb, ma, mb)]
    result = {
        "full_rows": len(full),
        "prompt_rows": len(prefix),
        "full_repeats_bitwise_equal": all(
            torch.equal(full_outputs[0], t) for t in full_outputs[1:]
        ),
        "prompt_repeats_bitwise_equal": all(
            torch.equal(prompt_outputs[0], t) for t in prompt_outputs[1:]
        ),
        "whole_projection_row_shape_difference": distance(
            full_outputs[0][:n], prompt_outputs[0]
        ),
        "quantized_activation_difference": distance(qa[:n], qb),
        "pertoken_scale_difference": distance(sa[:n], sb),
        "fixed_quantization_gemm_row_shape_difference": distance(ma[:n], mb),
    }
    save_tensors(
        directory / "projection_isolation.pt",
        {
            "full_outputs": full_outputs,
            "prompt_outputs": prompt_outputs,
            "full_quantized": qa,
            "prompt_quantized": qb,
            "full_scales": sa,
            "prompt_scales": sb,
            "full_fixed_quantization_gemm": ma,
            "prefix_fixed_quantization_gemm": mb,
        },
    )
    write_json(directory / "projection_isolation.json", result)
    return result


def isolate_projection(llm, output, samples):
    from .route_diagnostic import allow_diagnostic

    call(llm, allow_diagnostic, args=(False,))
    reports = call(llm, worker_projection, args=(str(output),))
    return reports[0]
