# SPDX-License-Identifier: Apache-2.0
"""Compare the dedicated A3 gate to the ordinary routing of each model family."""

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.expert_skipping import expert_keep_mask_reference
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize(
    ("norm_type", "hash_dtype", "with_vision", "reserved_expert"),
    [
        (2, None, False, False),
        (2, torch.int32, False, True),
        (2, torch.int64, False, False),
        (2, torch.int64, True, False),
        (2, None, True, True),
        (1, None, False, False),
        (1, None, False, True),
    ],
    ids=[
        "dsv41-top6",
        "dsv41-hash-int32",
        "dsv41-hash-int64",
        "dsv41-vl-hash",
        "dsv41-vl-score",
        "glm53-top8",
        "glm53-reserved-expert",
    ],
)
@pytest.mark.parametrize(("mode", "threshold"), [("eager", 0.4), ("graph", 1.01)])
def test_dedicated_gate_matches_real_model_routing(
    norm_type, hash_dtype, with_vision, reserved_expert, mode, threshold
):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("The dedicated expert-skipping gate requires A3")
    assert enable_custom_op()
    rows, experts, top_k = (33, 384, 6) if norm_type == 2 else (33, 256, 8)
    generator = torch.Generator().manual_seed(42)
    logits = torch.randn(rows, experts, generator=generator).npu()
    bias = (torch.rand(experts, generator=generator) * 0.15).npu() if hash_dtype is None or with_vision else None
    bias_vl = torch.rand(experts, generator=generator).npu() if with_vision else None
    image_sentinel_lo = 129261
    input_ids, tid2eid = None, None
    if hash_dtype is not None or with_vision:
        input_ids = (torch.arange(rows) % 11).to(hash_dtype or torch.int64)
        input_ids[0] = -1
        if with_vision:
            input_ids[1] = image_sentinel_lo
        input_ids = input_ids.npu()
    if hash_dtype is not None:
        tid2eid = torch.stack([torch.randperm(experts, generator=generator)[:top_k] for _ in range(11)])
        tid2eid = tid2eid.to(hash_dtype).npu()

    padding_id = experts if reserved_expert else -1
    active_rows = torch.zeros(rows, device=logits.device, dtype=torch.int8)
    op = torch.ops._C_ascend.moe_gating_top_k_with_expert_skipping
    stock_hash = torch.ops._C_ascend.moe_gating_top_k_hash
    assert "expert_skip" not in str(stock_hash.default._schema)

    def run():
        return op(
            logits,
            top_k,
            active_rows,
            threshold,
            padding_id,
            norm_type,
            bias,
            input_ids,
            tid2eid,
            1.5,
            bias_vl=bias_vl,
            image_sentinel_lo=image_sentinel_lo,
        )

    def stock_reference():
        if norm_type == 2:
            return stock_hash(
                logits,
                top_k,
                bias=bias,
                norm_type=norm_type,
                input_ids=input_ids,
                tid2eid=tid2eid,
                bias_vl=bias_vl,
                routed_scaling_factor=1.5,
                image_sentinel_lo=image_sentinel_lo,
            )
        return torch_npu.npu_moe_gating_top_k(
            logits,
            k=top_k,
            bias=bias,
            norm_type=norm_type,
            renorm=1,
            group_select_mode=1,
            routed_scaling_factor=1.5,
        )

    atol = 0 if norm_type == 2 else 2e-7

    if mode == "graph":
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            weights, ids = run()

    mixed = torch.arange(rows).remainder(3) == 1
    for index, current_mask in enumerate((torch.zeros_like(mixed), mixed, ~mixed)):
        if with_vision and index == 2:
            # Replay on the same storage with the vision row moved.
            input_ids[1] = 1
            input_ids[2] = image_sentinel_lo + 4
        ref_weights, ref_ids, _ = stock_reference()
        ref_weights, ref_ids = ref_weights.cpu(), ref_ids.cpu()
        active_rows.copy_(current_mask)
        if mode == "graph":
            graph.replay()
        else:
            weights, ids = run()

        keep = expert_keep_mask_reference(ref_weights, current_mask, threshold)
        assert keep.any(dim=1).all()
        torch.testing.assert_close(ids.cpu(), ref_ids.masked_fill(~keep, padding_id), rtol=0, atol=0)
        torch.testing.assert_close(weights.cpu(), ref_weights.masked_fill(~keep, 0), rtol=0, atol=atol)


def test_dedicated_gate_meta_has_two_outputs():
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("The dedicated expert-skipping gate requires A3")
    assert enable_custom_op()
    op = torch.ops._C_ascend.moe_gating_top_k_with_expert_skipping
    logits = torch.empty((3, 384), device="meta")
    mask = torch.empty((3,), device="meta", dtype=torch.int8)
    weights, ids = op(logits, 6, mask, 0.4, -1, 2)
    assert weights.shape == ids.shape == (3, 6)
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
