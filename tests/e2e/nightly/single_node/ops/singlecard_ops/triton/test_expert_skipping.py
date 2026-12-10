# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.expert_skipping import expert_keep_mask, expert_keep_mask_reference
from vllm_ascend.ops.triton import expert_skipping as triton_skipping

pytestmark = [
    pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3"),
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
]


@pytest.mark.parametrize(
    ("rows", "k", "dtype", "threshold_value"),
    [
        (17, 1, torch.float32, 0.6019191741943359),
        (27, 4, torch.bfloat16, 0.6019191741943359),
        (28, 6, torch.float32, 0.6019191741943359),
        (32, 6, torch.float32, 0.6019191741943359),
        (32, 6, torch.float32, 1.01),
        (33, 6, torch.bfloat16, 0.6019191741943359),
        (128, 6, torch.float16, 0.6019191741943359),
        (33, 8, torch.float32, 0.6019191741943359),
        (33, 8, torch.float32, 1.01),
        (17, 16, torch.float16, 0.6019191741943359),
    ],
)
def test_expert_keep_mask_matches_reference(rows, k, dtype, threshold_value):
    rng = torch.Generator().manual_seed(42)
    weights = torch.rand((rows, k), generator=rng, dtype=dtype)
    weights[0].fill_(0)
    weights[1].fill_(0.125)
    if k == 6:
        weights[2] = torch.tensor([0.0421939641, 0.2178889513, 0.2120382786, 0.1020246148, 0.1962236613, 0.5094859004])
    active = torch.arange(rows) % 4 != 3
    threshold = torch.tensor(threshold_value, dtype=torch.float32)
    expected = expert_keep_mask_reference(weights, active, threshold)

    with patch.object(
        triton_skipping, "triton_expert_keep_mask", wraps=triton_skipping.triton_expert_keep_mask
    ) as launch:
        actual = expert_keep_mask(weights.npu(), active.npu(), threshold.npu())
        launch.assert_called_once()

    torch.testing.assert_close(actual.cpu(), expected)


@pytest.mark.parametrize(("rows", "k"), [(1, 3), (37, 7), (1, 8), (37, 8), (17, 16)])
def test_expert_keep_mask_matches_npu_reference_at_threshold_boundaries(rows, k):
    rng = torch.Generator().manual_seed(42)
    weights = torch.rand((rows, k), generator=rng, dtype=torch.float32).npu()
    active = torch.ones(rows, dtype=torch.bool, device=weights.device)
    norm = weights / weights.sum(dim=1, keepdim=True)
    ordered = norm.sort(dim=1).values
    prefix = ordered.cumsum(dim=1)[0, k // 2 - 1].cpu()
    for boundary in (
        torch.nextafter(prefix, torch.zeros_like(prefix)),
        prefix,
        torch.nextafter(prefix, torch.ones_like(prefix)),
    ):
        threshold = boundary.npu()
        actual = triton_skipping.triton_expert_keep_mask(weights, active, threshold)
        expected = expert_keep_mask_reference(weights, active, threshold)
        torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("k", [6, 8])
def test_expert_keep_mask_aclgraph_replay(k):
    scores = torch.tensor([1, 1, 2, 2, 3, 3, 8, 12], dtype=torch.float32)[:k]
    weights = scores.repeat(32, 1).npu()
    active = torch.ones(32, dtype=torch.bool).npu()
    threshold = torch.tensor(0.25, dtype=torch.float32).npu()
    expert_keep_mask(weights, active, threshold)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        keep = expert_keep_mask(weights, active, threshold)

    for threshold_value, active_value in [(0.5, True), (1.0, False), (1.0, True), (1.01, True)]:
        threshold.fill_(threshold_value)
        active.fill_(active_value)
        graph.replay()
        expected = expert_keep_mask_reference(weights.cpu(), active.cpu(), threshold_value)
        torch.testing.assert_close(keep.cpu(), expected)
