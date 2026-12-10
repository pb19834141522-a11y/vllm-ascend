# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import torch

# The specialized Triton kernel and its exact FP32 reference use this width.
TOP6_FAST_PATH_WIDTH = 6


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate expert skipping threshold field {key!r}")
        fields[key] = value
    return fields


def load_expert_skipping_thresholds(path: str) -> tuple[dict[int, float], tuple[int, int] | None]:
    """Load per-layer thresholds and, for legacy artifacts, the checked model dimensions."""
    artifact = json.loads(Path(path).read_text(), object_pairs_hook=_unique_json_fields)
    if not isinstance(artifact, dict) or not artifact:
        raise ValueError("Expert skipping expects a nonempty mapping from layer IDs to thresholds")

    legacy_shape = None
    if "schema_version" in artifact:
        version = artifact["schema_version"]
        if type(version) is not int or version != 1:
            raise ValueError("Unsupported expert skipping threshold schema version")
        layer_ids, thresholds = artifact.get("layers"), artifact.get("thresholds")
        if (
            not isinstance(layer_ids, list)
            or not layer_ids
            or any(type(index) is not int or index < 0 for index in layer_ids)
            or len(layer_ids) != len(set(layer_ids))
        ):
            raise ValueError("Expert skipping threshold layers must be unique nonnegative integers")
        if not isinstance(thresholds, list) or len(thresholds) != len(layer_ids):
            raise ValueError("Expert skipping requires one threshold for each layer")
        num_experts, top_k = artifact.get("num_experts"), artifact.get("top_k")
        if type(num_experts) is not int or type(top_k) is not int or not 1 <= top_k <= num_experts:
            raise ValueError("Expert skipping threshold artifact requires integers with 1 <= top_k <= num_experts")
        legacy_shape = (num_experts, top_k)
        artifact = dict(zip(map(str, layer_ids), thresholds, strict=True))

    per_layer = {}
    max_threshold = torch.finfo(torch.float32).max
    for key, value in artifact.items():
        if not key.isascii() or not key.isdecimal() or (len(key) > 1 and key.startswith("0")):
            raise ValueError(f"Invalid expert skipping layer ID {key!r}")
        if type(value) not in (int, float) or not 0 <= value <= max_threshold:
            raise ValueError(f"Expert skipping requires a finite nonnegative FP32 threshold for layer {key}")
        per_layer[int(key)] = float(value)
    return per_layer, legacy_shape


def expert_keep_mask(
    topk_weights: torch.Tensor,
    active_rows: torch.Tensor,
    threshold: float | torch.Tensor,
) -> torch.Tensor:
    """Return the routes to keep in the original slots of each row.

    The routing width comes from the final dimension of topk_weights.
    Use normalized FP32 mass only for the skip decision. Ties preserve the
    original slot order. Active rows keep at least the highest-ranked slot.
    Inactive rows and rows with zero mass keep all slots.
    """
    if topk_weights.ndim != 2 or topk_weights.shape[1] == 0:
        raise ValueError("Expert skipping expects a matrix with at least one routing slot per row.")
    if (
        active_rows.shape != topk_weights.shape[:1]
        or active_rows.dtype != torch.bool
        or active_rows.device != topk_weights.device
    ):
        raise ValueError("Expert skipping expects one boolean activation value per row on the scores' device.")
    if isinstance(threshold, torch.Tensor) and threshold.ndim != 0:
        raise ValueError("Expert skipping expects a scalar threshold.")

    if (
        topk_weights.device.type == "npu"
        and topk_weights.is_contiguous()
        and active_rows.is_contiguous()
        and isinstance(threshold, torch.Tensor)
        and threshold.dtype == torch.float32
        and threshold.device == topk_weights.device
    ):
        from vllm.triton_utils import HAS_TRITON

        if HAS_TRITON:
            from vllm_ascend.ops.triton.expert_skipping import supports_triton_expert_skipping, triton_expert_keep_mask

            if supports_triton_expert_skipping(topk_weights.shape[1], topk_weights.dtype):
                return triton_expert_keep_mask(topk_weights, active_rows, threshold)
    return expert_keep_mask_reference(topk_weights, active_rows, threshold)


def expert_keep_mask_reference(
    topk_weights: torch.Tensor,
    active_rows: torch.Tensor,
    threshold: float | torch.Tensor,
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
    skip_count = (cumulative <= threshold).sum(dim=-1).clamp_max(k - 1)
    skip_count = torch.where(active_rows & (total_mass.squeeze(-1) > 0), skip_count, 0)

    ranked_keep = torch.arange(k, device=topk_weights.device) >= skip_count.unsqueeze(1)
    return torch.zeros_like(ranked_keep).scatter(1, order, ranked_keep)
