"""Shared FP32 cumulative-route policy for calibration and deployment."""

import torch


def route_order(weights):
    if weights.ndim != 2 or weights.shape[1] != 6:
        raise ValueError("Expected six native routing slots")
    mass = weights.float()
    denominator = mass.sum(-1, keepdim=True)
    normalized = mass / denominator.clamp_min(torch.finfo(torch.float32).tiny)
    order = torch.argsort(normalized, dim=-1, stable=True)
    cumulative = normalized.gather(1, order).cumsum(-1)
    return normalized, order, cumulative


def skip_counts_from_route(weights, normalized, cumulative, threshold, top1_mean):
    counts = (cumulative <= threshold).sum(-1)
    # Strict > is the paper's conditional protection. The last slot in the
    # stable ascending order is the deterministically selected Top-1.
    protected = normalized.max(-1).values > top1_mean
    counts = torch.where(protected, counts.clamp_max(5), counts)
    # The frozen sqrtsoftplus kernel can round every selected score to zero.
    # There is then no normalized mass: retain its native routes conservatively.
    return torch.where(weights.float().sum(-1) > 0, counts, 0)


def skip_counts(weights, threshold, top1_mean):
    normalized, _, cumulative = route_order(weights)
    return skip_counts_from_route(weights, normalized, cumulative, threshold, top1_mean)


def zero_lowest(weights, counts):
    _, order, _ = route_order(weights)
    if isinstance(counts, int):
        counts = torch.full_like(order[:, 0], counts)
    if counts.shape != weights.shape[:1]:
        raise ValueError("One skip count per routing row is required")
    remove = torch.arange(6, device=weights.device)[None, :] < counts[:, None]
    remove = torch.zeros_like(remove).scatter(1, order, remove)
    return weights.masked_fill(remove, 0)


def local_distances(base, changed, valid):
    a, b = base.float()[valid], changed.float()[valid]
    an, bn = a.norm(dim=-1), b.norm(dim=-1)
    if (
        not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
        or (an == 0).any()
        or (bn == 0).any()
    ):
        raise ValueError("Non-finite or zero-norm valid local representation")
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    return 1 - cosine, (a - b).norm(dim=-1) / an
