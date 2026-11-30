"""Read-only route observations; counters are the only mutated argument."""

import torch


@torch.library.custom_op("slames::observe_load", mutates_args=("counts",))
def observe_load(
    ids: torch.Tensor,
    phases: torch.Tensor,
    enabled: torch.Tensor,
    counts: torch.Tensor,
    local: int,
    offset: int,
    experts: int,
) -> None:
    if (ids.ndim != 2 or ids.shape[1] != 6 or ids.dtype != torch.int32
            or not ids.is_contiguous() or counts.shape != (experts + 3,)
            or counts.dtype != torch.int32 or phases.dtype != torch.int32
            or enabled.shape != (1,) or enabled.dtype != torch.int32
            or phases.numel() == 0 or min(local, offset) < 0):
        raise ValueError("Invalid route-load observation layout")
    if ids.device.type == "npu":
        from vllm_ascend.ops.triton.slames_load import observe_route_load

        observe_route_load(ids, phases, enabled, counts, local, offset, experts)
        return
    if not enabled.item():
        return
    row = torch.arange(ids.shape[0], device=ids.device)
    source = offset + row
    valid = (row < local) & (source < phases.numel())
    valid &= phases[source.clamp_max(phases.numel() - 1)] == 2
    selected = ids[valid].flatten().long()
    real = selected[(selected >= 0) & (selected < experts)]
    counts[:experts].add_(torch.bincount(real, minlength=experts).to(counts.dtype))
    counts[experts].add_(valid.sum().to(counts.dtype))
    counts[experts + 1].add_((selected == experts).sum().to(counts.dtype))
    counts[experts + 2].add_(((selected < 0) | (selected > experts)).sum().to(counts.dtype))


@observe_load.register_fake
def _observe_load_fake(ids, phases, enabled, counts, local, offset, experts):
    return None
