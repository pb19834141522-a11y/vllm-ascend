"""One graph-safe operation for policy, route IO and block-owned counters."""

import torch

from .policy import route_order, skip_counts_from_route

ROWS_PER_BLOCK = 32


@torch.library.custom_op("slames::route", mutates_args=("weights", "ids", "counters"))
def fused_route(
    weights: torch.Tensor,
    ids: torch.Tensor,
    phases: torch.Tensor,
    thresholds: torch.Tensor,
    means: torch.Tensor,
    counters: torch.Tensor,
    layer: int,
    phase: int,
    local: int,
    offset: int,
    force: int = -1,
    reference: bool = False,
) -> None:
    n = weights.shape[0]
    if (
        weights.ndim != 2
        or weights.shape != ids.shape
        or weights.shape[1] != 6
        or weights.dtype != torch.float32
        or ids.dtype != torch.int32
        or not weights.is_contiguous()
        or not ids.is_contiguous()
        or counters.ndim != 2
        or counters.shape[1] != 8
        or counters.shape[0] < (n + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK
        or counters.dtype != torch.int64
        or phase not in (0, 1, 2)
        or not 0 <= layer < 40
        or not -1 <= force <= 6
        or min(local, offset) < 0
    ):
        raise ValueError("Incompatible fused SLaMES input or counter layout")
    if weights.device.type == "npu":
        from vllm_ascend.ops.triton.slames_route import fused_slames_route

        fused_slames_route(
            weights,
            ids,
            phases,
            thresholds,
            means,
            counters,
            layer,
            phase,
            local,
            offset,
            force,
            reference,
        )
        return
    row = torch.arange(n, device=weights.device)
    source = offset + row
    valid = (row < local) & (source < phases.numel())
    p = phases[source.clamp_max(phases.numel() - 1)]
    p = torch.where(valid, p, 0)
    bad = ~torch.isfinite(weights).all(-1) | (weights < 0).any(-1)
    normalized, order, cumulative = route_order(weights)
    q = skip_counts_from_route(
        weights, normalized, cumulative, thresholds[layer], means[layer]
    )
    if force >= 0:
        q.fill_(force)
    active = p > 0
    if phase:
        active &= p == phase
    q = torch.where(active, q, 0)
    remove = torch.zeros_like(weights, dtype=torch.bool).scatter(
        1, order, torch.arange(6, device=weights.device)[None, :] < q[:, None]
    )
    weights.masked_fill_(remove, 0)
    if not reference:
        ids.masked_fill_(remove, 384)
    for block in range((n + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK):
        span = slice(block * ROWS_PER_BLOCK, (block + 1) * ROWS_PER_BLOCK)
        for ph in (1, 2):
            use = p[span] == ph
            field = (ph - 1) * 3
            counters[block, field] += use.sum()
            counters[block, field + 1] += q[span][use].sum()
            counters[block, field + 2] += (bad[span] & use).sum()


@fused_route.register_fake
def _fused_route_fake(
    weights,
    ids,
    phases,
    thresholds,
    means,
    counters,
    layer,
    phase,
    local,
    offset,
    force=-1,
    reference=False,
):
    return None
