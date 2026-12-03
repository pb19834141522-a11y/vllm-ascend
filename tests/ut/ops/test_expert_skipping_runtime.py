# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import expert_skipping_runtime


class CpuRoutedExperts(AscendRoutedExperts):
    def __init__(self, layer_name, *, experts_per_token=4, num_experts=128, quant_type=QuantType.W4A8):
        nn.Module.__init__(self)
        self.layer_name = layer_name
        self.moe_config = SimpleNamespace(
            experts_per_token=experts_per_token,
            num_logical_experts=num_experts,
            num_experts=num_experts + 8,
            ep_size=8,
            router_logits_dtype=torch.float32,
        )
        self._quant_type = quant_type
        self.mix_placement = False
        self.n_shared_experts = 0
        self.ascend_megamoe_shared_fusion = SimpleNamespace(weights=None)
        self.apply_router_weight_on_input = False
        self.router = SimpleNamespace(custom_routing_function=None)

    @property
    def quant_type(self) -> QuantType:
        return self._quant_type


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(
        expert_skipping_runtime, "get_ascend_device_type", lambda: expert_skipping_runtime.AscendDeviceType.A3
    )
    monkeypatch.setattr(expert_skipping_runtime, "get_tensor_model_parallel_rank", lambda: 3)
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=8,
                enable_expert_parallel=True,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            additional_config={},
        ),
        ascend_config=SimpleNamespace(megamoe_shared_expert_fusion=False),
        model=nn.ModuleList(
            [CpuRoutedExperts("model.layers.3.mlp.experts"), CpuRoutedExperts("model.layers.11.experts")]
        ),
        device=torch.device("cpu"),
        max_num_tokens=25,
    )


@pytest.fixture
def artifact():
    return {
        "schema_version": 1,
        "num_experts": 128,
        "top_k": 4,
        "layers": [11, 3],
        "thresholds": [0.25, 0.125],
        "layer_means": [0.5, 0.375],
    }


def _start_runtime(runner, artifact, tmp_path):
    thresholds_path = tmp_path / "thresholds.json"
    thresholds_path.write_text(json.dumps(artifact))
    return expert_skipping_runtime.ExpertSkippingRuntime(runner, str(thresholds_path))


def test_expert_skipping_attaches_sparse_layers_in_artifact_order(runner, artifact, tmp_path):
    runner.model.append(nn.Identity())
    instance = _start_runtime(runner, artifact, tmp_path)

    assert instance.decode_rows.shape == (32,)
    for layer, threshold, mean in ((runner.model[0], 0.125, 0.375), (runner.model[1], 0.25, 0.5)):
        state = layer.expert_skipping_layer
        assert state.decode_rows is instance.decode_rows
        assert state.tp_rank == 3
        assert state.threshold.item() == threshold
        assert state.top1_mean.item() == mean
    assert not hasattr(runner.model[2], "expert_skipping_layer")


@pytest.mark.parametrize(
    ("has_triton", "scoring_func", "expected_dtypes"),
    [
        (False, "softmax", ()),
        (True, "softmax", (torch.bfloat16, torch.float32)),
        (True, "sqrtsoftplus", (torch.float32,)),
    ],
)
def test_expert_skipping_warmup_registers_only_model_width(
    runner, artifact, tmp_path, monkeypatch, has_triton, scoring_func, expected_dtypes
):
    from vllm_ascend.ops.triton import expert_skipping as triton_expert_skipping

    registry = JitWarmupRegistry(runner.vllm_config)
    requested = []

    def register(top_k, dtype):
        requested.append((top_k, dtype))
        JitWarmupRegistry.register(triton_expert_skipping, top_k, dtype)

    monkeypatch.setattr(expert_skipping_runtime, "HAS_TRITON", has_triton)
    monkeypatch.setattr(triton_expert_skipping, "register_expert_skipping_warmup", register)
    for layer in runner.model:
        layer.moe_config.router_logits_dtype = torch.bfloat16
        layer.router = AscendFusedTopKRouter(top_k=4, global_num_experts=128, scoring_func=scoring_func)

    with registry.activate():
        _start_runtime(runner, artifact, tmp_path)

    assert len(registry) == len(expected_dtypes)
    assert requested == [(4, dtype) for dtype in expected_dtypes]


@pytest.mark.parametrize("enabled", [False, True])
def test_expert_skipping_load_model_opens_registry_only_when_configured(monkeypatch, enabled):
    from vllm_ascend.model_executor.warmup import nz_warmup
    from vllm_ascend.worker.v2 import model_runner

    runner = model_runner.NPUModelRunner.__new__(model_runner.NPUModelRunner)
    runner.vllm_config = SimpleNamespace()
    config = SimpleNamespace(thresholds_path="thresholds.json") if enabled else None
    runner.ascend_config = SimpleNamespace(expert_skipping_config=config)
    runner.expert_skipping_runtime = None
    runner.compilation_config = SimpleNamespace(cudagraph_mode=model_runner.CUDAGraphMode.NONE)
    runner.model_state = SimpleNamespace()
    runner.prompt_logprobs_worker = None
    registry = JitWarmupRegistry(runner.vllm_config)
    runner.jit_warmup_registry = registry
    activate = Mock(wraps=registry.activate)
    monkeypatch.setattr(registry, "activate", activate)

    def register(_runner, _thresholds_path):
        JitWarmupRegistry.register(expert_skipping_runtime)

    initialize = Mock(side_effect=register)
    monkeypatch.setattr(model_runner, "ExpertSkippingRuntime", initialize)
    monkeypatch.setattr(model_runner, "get_pd_dspark_aux_layer_ids", lambda _: ())
    monkeypatch.setattr(model_runner.GPUModelRunner, "load_model", Mock())
    monkeypatch.setattr(model_runner.expert_offload, "validate_loading", Mock())
    monkeypatch.setattr(model_runner.expert_offload, "initialize", Mock())
    monkeypatch.setattr(nz_warmup, "start_nz_warm_thread", Mock())
    monkeypatch.setattr(nz_warmup, "join_nz_warm_thread", Mock())

    runner.load_model()

    assert activate.call_count == int(enabled)
    assert len(registry) == int(enabled)
    if enabled:
        initialize.assert_called_once_with(runner, "thresholds.json")
    else:
        initialize.assert_not_called()


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("layers", [3, 3], "unique nonnegative integers"),
        ("layers", [3, 12], "must match the target model"),
        ("top_k", 6, "Top-6.*Top-4"),
        ("num_experts", 136, "136 experts.*128 experts"),
        ("thresholds", [0.25], "threshold and Top-1 mean"),
    ],
)
def test_expert_skipping_rejects_mismatched_artifact(runner, artifact, tmp_path, key, value, error):
    artifact[key] = value
    with pytest.raises(ValueError, match=error):
        _start_runtime(runner, artifact, tmp_path)
    assert all(not hasattr(layer, "expert_skipping_layer") for layer in runner.model)


@pytest.mark.parametrize(
    ("layer_name", "error"),
    [
        ("model.layers.3.another_expert", "Duplicate expert skipping layer ID 3"),
        ("model.layers.11.block.2.experts", "Cannot determine a unique expert skipping layer ID"),
    ],
)
def test_expert_skipping_rejects_ambiguous_model_layers(runner, artifact, tmp_path, layer_name, error):
    runner.model[1].layer_name = layer_name
    with pytest.raises(ValueError, match=error):
        _start_runtime(runner, artifact, tmp_path)
    assert all(not hasattr(layer, "expert_skipping_layer") for layer in runner.model)


@pytest.mark.parametrize(
    ("attribute", "value", "error"),
    [
        ("_quant_type", QuantType.NONE, "requires W4A8"),
        ("mix_placement", True, "requires separate shared experts"),
        ("n_shared_experts", 1, "requires separate shared experts"),
        ("ascend_megamoe_shared_fusion", SimpleNamespace(weights=object()), "requires separate shared experts"),
        ("apply_router_weight_on_input", True, "requires a standard router"),
        ("router", SimpleNamespace(custom_routing_function=object()), "requires a standard router"),
    ],
)
def test_expert_skipping_leaves_all_layers_unbound_on_unsupported_layer(
    runner, artifact, tmp_path, attribute, value, error
):
    setattr(runner.model[0], attribute, value)
    with pytest.raises(ValueError, match=error):
        _start_runtime(runner, artifact, tmp_path)
    assert all(not hasattr(layer, "expert_skipping_layer") for layer in runner.model)
