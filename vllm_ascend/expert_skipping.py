# SPDX-License-Identifier: Apache-2.0

import torch

# The specialized Triton kernel and its exact FP32 reference use this width.
TOP6_FAST_PATH_WIDTH = 6


def expert_keep_mask(
    topk_weights: torch.Tensor,
    active_rows: torch.Tensor,
    threshold: float | torch.Tensor,
    top1_mean: float | torch.Tensor,
) -> torch.Tensor:
    """Return the routes to keep in the original slots of each row.

    The routing width comes from the final dimension of topk_weights.
    Use normalized FP32 mass only for the skip decision. Ties preserve the
    original slot order. Inactive rows and rows with zero mass keep all slots.
    """
    if topk_weights.ndim != 2 or topk_weights.shape[1] == 0:
        raise ValueError("Expert skipping expects a matrix with at least one routing slot per row.")
    if (
        active_rows.shape != topk_weights.shape[:1]
        or active_rows.dtype != torch.bool
        or active_rows.device != topk_weights.device
    ):
        raise ValueError("Expert skipping expects one boolean activation value per row on the scores' device.")
    limits = (threshold, top1_mean)
    if any(isinstance(value, torch.Tensor) and value.ndim != 0 for value in limits):
        raise ValueError("Expert skipping expects scalar threshold and Top-1 mean values.")

    if (
        topk_weights.device.type == "npu"
        and topk_weights.is_contiguous()
        and active_rows.is_contiguous()
        and all(
            isinstance(value, torch.Tensor) and value.dtype == torch.float32 and value.device == topk_weights.device
            for value in limits
        )
    ):
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            from vllm_ascend.ops.triton.expert_skipping import supports_triton_expert_skipping, triton_expert_keep_mask

            if supports_triton_expert_skipping(topk_weights.shape[1], topk_weights.dtype):
                return triton_expert_keep_mask(topk_weights, active_rows, threshold, top1_mean)
    return expert_keep_mask_reference(topk_weights, active_rows, threshold, top1_mean)


def expert_keep_mask_reference(
    topk_weights: torch.Tensor,
    active_rows: torch.Tensor,
    threshold: float | torch.Tensor,
    top1_mean: float | torch.Tensor,
) -> torch.Tensor:
    """Torch implementation for arbitrary routing widths and layouts."""
    mass = topk_weights.float()
    k = mass.shape[1]
    if k == TOP6_FAST_PATH_WIDTH:
        # Preserve the original fused policy's FP32 rounding at thresholds.
        a, b, c, d, e, f = mass.unbind(1)
        total_mass = (((a + b) + (c + d)) + (e + f)).unsqueeze(1)
    else:
        total_mass = mass.sum(dim=-1, keepdim=True)
    normalized = mass / total_mass.clamp_min(torch.finfo(torch.float32).tiny)
    order = torch.argsort(normalized, dim=-1, stable=True)
    ordered = normalized.gather(1, order)
    if k == TOP6_FAST_PATH_WIDTH:
        a, b, c, d, e, f = ordered.unbind(1)
        ab = a + b
        abc = ab + c
        abcd = abc + d
        abcde = abcd + e
        cumulative = torch.stack((a, ab, abc, abcd, abcde, abcde + f), dim=1)
    else:
        cumulative = ordered.cumsum(dim=-1)
    skip_count = (cumulative <= threshold).sum(dim=-1)

    protect_top1 = normalized.max(dim=-1).values > top1_mean
    skip_count = torch.where(protect_top1, skip_count.clamp_max(k - 1), skip_count)
    skip_count = torch.where(active_rows & (total_mass.squeeze(-1) > 0), skip_count, 0)

    ranked_keep = torch.arange(k, device=topk_weights.device) >= skip_count.unsqueeze(1)
    return torch.zeros_like(ranked_keep).scatter(1, order, ranked_keep)
