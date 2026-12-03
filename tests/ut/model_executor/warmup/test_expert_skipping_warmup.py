# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import HAS_TRITON

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton import expert_skipping
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel


def test_expert_skipping_registers_only_the_current_variant_in_the_registry_window():
    owner = expert_skipping._EXPERT_KEEP_MASK_KERNEL
    registry = make_registry()
    assert isinstance(owner, AscendTritonJitKernel)

    expert_skipping.register_expert_skipping_warmup(8, torch.float16)
    assert len(registry) == 0

    with registry.activate():
        expert_skipping.register_expert_skipping_warmup(6, torch.float32)
        expert_skipping.register_expert_skipping_warmup(6, torch.float32)
        expert_skipping.register_expert_skipping_warmup(0, torch.float32)
        expert_skipping.register_expert_skipping_warmup(17, torch.float32)
        expert_skipping.register_expert_skipping_warmup(6, torch.float64)

    expert_skipping.register_expert_skipping_warmup(8, torch.float16)
    assert len(registry) == 1
    ((args, kwargs),) = registry._registrations[owner]
    (key,) = owner.get_warmup_keys(*args, **kwargs)
    assert key == owner.CompileKey(top_k=6, dtype=torch.float32)


@pytest.mark.parametrize(
    "top_k,dtype",
    [(1, torch.bfloat16), (6, torch.float32), (16, torch.float16)],
)
def test_expert_skipping_warmup_inputs_use_metadata_for_the_selected_width(top_k, dtype):
    owner = expert_skipping._EXPERT_KEEP_MASK_KERNEL
    (key,) = owner.get_warmup_keys(top_k, dtype)
    assert key == owner.CompileKey(top_k=top_k, dtype=dtype)

    inputs = owner.warmup_inputs(key)
    assert set(inputs) == {"weights_ptr", "active_ptr", "threshold_ptr", "mean_ptr", "keep_ptr", "num_rows", "K"}
    assert inputs["K"] == top_k
    num_rows = inputs["num_rows"]
    assert num_rows > 0
    for name, shape, tensor_dtype in (
        ("weights_ptr", (num_rows, top_k), dtype),
        ("active_ptr", (num_rows,), torch.bool),
        ("threshold_ptr", (), torch.float32),
        ("mean_ptr", (), torch.float32),
        ("keep_ptr", (num_rows, top_k), torch.bool),
    ):
        tensor = inputs[name]
        assert isinstance(tensor, TritonWarmupTensor)
        assert tensor.shape == shape
        assert tensor.dtype == tensor_dtype
        assert tensor.data_ptr() == 0


@pytest.mark.skipif(not HAS_TRITON, reason="Triton is required for launch argument binding")
def test_expert_skipping_compile_binds_runtime_arguments_without_launching(monkeypatch):
    owner = type(expert_skipping._EXPERT_KEEP_MASK_KERNEL)()
    jit_kernel = Mock(arg_names=owner.kernel.arg_names)
    jit_kernel.__getitem__ = Mock()
    monkeypatch.setattr(owner, "kernel", jit_kernel)

    (key,) = owner.get_warmup_keys(6, torch.float32)
    inputs = owner.warmup_inputs(key)
    owner.compile(key)

    jit_kernel.warmup.assert_called_once_with(
        grid=(1,),
        **inputs,
        ROWS=inputs["num_rows"],
        BLOCK_K=8,
        LOG_BLOCK_K=3,
        enable_fp_fusion=False,
    )
    jit_kernel.__getitem__.assert_not_called()
