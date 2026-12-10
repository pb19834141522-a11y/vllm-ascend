# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm_ascend.ops.fused_moe import moe_comm_method, routed_experts
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import expert_skipping_runtime as runtime
from vllm_ascend.worker.v2.model_states.default import AscendModelState, DefaultModelState


def test_model_state_updates_the_captured_mask_for_real_and_dummy_batches(monkeypatch):
    monkeypatch.setattr(DefaultModelState, "prepare_inputs", lambda *_: {})
    monkeypatch.setattr(DefaultModelState, "prepare_dummy_inputs", lambda *_: {})
    monkeypatch.setattr(AscendModelState, "prepare_engram_inputs", lambda *_: {})
    monkeypatch.setattr(AscendModelState, "prepare_engram_dummy_inputs", lambda *_: {})
    state = AscendModelState.__new__(AscendModelState)
    rows = torch.zeros(8, dtype=torch.bool)
    state.expert_skipping = runtime.ExpertSkippingRuntime(rows)
    # The first request is recomputing a prefix. The third crosses the end of prefill.
    batch = SimpleNamespace(
        is_dummy=False,
        num_reqs=3,
        num_tokens=7,
        query_start_loc_np=np.array([0, 2, 4, 7]),
        prefill_len_np=np.array([5, 1, 2]),
        num_computed_prefill_tokens_np=np.array([3, 1, 1]),
    )
    state.prepare_inputs(batch, None)
    assert rows.tolist() == [False, False, True, True, False, True, True, False]
    layer = runtime.ExpertSkippingLayer(rows, 1, torch.tensor(1.01), 1.01)
    rank_padding = torch.tensor([True, True, False, True])
    assert layer.active_rows(4, 4, rank_padding).tolist() == [False, True, False, False]

    batch.is_dummy = True
    state.prepare_inputs(batch, None)
    assert not rows.any()
    batch.is_dummy = False
    state.prepare_inputs(batch, None)
    state.prepare_dummy_inputs(3, 8)
    assert not rows.any()


@pytest.mark.parametrize(
    ("mode", "quant_type", "hierarchy", "expected"),
    [
        (0, QuantType.W4A8, False, True),
        (1, QuantType.W4A8, False, True),
        (2, QuantType.W4A8, False, True),
        (0, QuantType.W8A8, False, True),
        (0, QuantType.W8A8, True, False),
        (1, QuantType.W8A8, False, True),
        (2, QuantType.W8A8, False, True),
        (2, QuantType.W8A8, True, False),
    ],
)
def test_bind_requires_supported_quantization_and_communication(
    tmp_path, monkeypatch, mode, quant_type, hierarchy, expected
):
    class Layer(nn.Module):
        layer_name = "model.layers.3.mlp.experts"
        moe_config = SimpleNamespace(ep_size=4)
        mix_placement = n_shared_experts = apply_router_weight_on_input = False
        router = SimpleNamespace()

    monkeypatch.setattr(routed_experts, "AscendRoutedExperts", Layer)
    monkeypatch.setattr(runtime, "get_ascend_device_type", lambda: runtime.AscendDeviceType.A3)
    monkeypatch.setattr(runtime, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(runtime, "use_cann_megamoe", lambda _: mode == 2)
    monkeypatch.setattr(
        runtime,
        "get_ascend_config",
        lambda: SimpleNamespace(
            megamoe_shared_expert_fusion=False,
            expert_offload_config=SimpleNamespace(enabled=False),
            enable_fused_mc2=min(mode, 1),
        ),
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_dbo=False,
    )
    dispatcher = SimpleNamespace(global_bs=0, mc2_comm_alg="hierarchy" if hierarchy else "fullmesh")
    monkeypatch.setattr(moe_comm_method, "get_moe_comm_method", lambda *_: SimpleNamespace(token_dispatcher=dispatcher))
    toolkit = tmp_path / "aarch64-linux"
    toolkit.mkdir()
    (toolkit / "ascend_ops_install.info").write_text("version=9.3.0.P256\n")
    monkeypatch.setenv("ASCEND_TOOLKIT_HOME", str(tmp_path))
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text('{"3": 1.01}')
    layer = Layer()
    layer.quant_type = quant_type
    model_state = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=parallel,
            lora_config=None,
            additional_config={"enable_fused_mc2": mode},
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=9),
        ),
        model=nn.Sequential(layer),
        max_num_tokens=8,
        device=torch.device("cpu"),
    )
    instance = runtime.ExpertSkippingRuntime.bind(model_state, str(thresholds))
    if expected:
        assert instance.decode_rows.shape == (12,)
        instance.decode_rows[:1] = True
        weights = torch.tensor([[0.2, 0.5, 0.3]])
        assert layer.expert_skipping_layer.keep_mask(weights, 1, None).tolist() == [[False, True, False]]
    else:
        assert instance is None
        assert not hasattr(layer, "expert_skipping_layer")
