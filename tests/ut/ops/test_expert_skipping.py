# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.expert_skipping import expert_keep_mask


def test_expert_skipping_mask_preserves_slot_order_weights_and_inactive_rows():
    weights = torch.tensor(
        [
            [0.125, 0.0625, 0.25, 0.125, 0.1875, 0.25],
            [0.125, 0.0625, 0.25, 0.125, 0.1875, 0.25],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bfloat16,
    )
    original_weights = weights.clone()
    active = torch.tensor([True, False, True])

    keep = expert_keep_mask(weights, active, 0.1875)

    expected = torch.ones_like(weights, dtype=torch.bool)
    expected[0, :2] = False
    torch.testing.assert_close(keep, expected)
    torch.testing.assert_close(weights, original_weights, atol=0, rtol=0)


@pytest.mark.parametrize("k", [1, 6, 8, 32])
@pytest.mark.parametrize("threshold", [1.0, 1.01])
def test_expert_skipping_keeps_top1_when_all_routes_fit_the_threshold(k, threshold):
    weights = torch.ones(4, k)
    weights[1, k // 2] = 3
    weights[3].zero_()
    active = torch.tensor([True, True, False, True])

    keep = expert_keep_mask(weights, active, threshold)

    expected = torch.ones_like(weights, dtype=torch.bool)
    expected[:2] = False
    expected[0, -1] = True  # Equal weights retain the last slot in stable ascending order.
    expected[1, k // 2] = True
    torch.testing.assert_close(keep, expected)


def test_expert_skipping_accepts_empty_routing_batches():
    weights = torch.empty((0, 6))
    active = torch.empty((0,), dtype=torch.bool)

    keep = expert_keep_mask(weights, active, 0.2)

    torch.testing.assert_close(keep, torch.empty((0, 6), dtype=torch.bool))


def test_expert_skipping_accepts_other_routing_widths():
    weights = torch.tensor([[1.0, 1.0, 2.0, 4.0], [4.0, 2.0, 1.0, 1.0]])
    keep = expert_keep_mask(weights, torch.tensor([True, True]), 0.25)
    torch.testing.assert_close(keep, torch.tensor([[False, False, True, True], [True, True, False, False]]))


@pytest.mark.parametrize("k", [1, 2, 3, 8, 16, 32])
def test_expert_skipping_reads_k_from_the_routes(k):
    weights = torch.ones(3, k)
    weights[2].zero_()
    active = torch.tensor([True, False, True])
    skip_count = k // 2
    threshold = (skip_count + 0.25) / k

    keep = expert_keep_mask(weights, active, threshold)

    expected = torch.ones_like(weights, dtype=torch.bool)
    expected[0, :skip_count] = False
    torch.testing.assert_close(keep, expected)


def test_expert_skipping_rejects_non_scalar_thresholds():
    with pytest.raises(ValueError, match="scalar threshold"):
        expert_keep_mask(torch.ones((1, 6)), torch.tensor([True]), torch.zeros(6))
