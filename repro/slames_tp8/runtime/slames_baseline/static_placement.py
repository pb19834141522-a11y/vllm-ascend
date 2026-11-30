"""Load-time logical expert placement for the V4.1 TP8 experiment."""

import json
import os
from functools import lru_cache
from pathlib import Path


LAYERS = 40
RANKS = 8
SLOTS = 48
EXPERTS = RANKS * SLOTS


@lru_cache(maxsize=1)
def load_layout(path):
    layout = json.loads(Path(path).read_text())
    if not isinstance(layout, dict) or type(layout.get("schema")) is not int or layout["schema"] != 1:
        raise ValueError("Static expert placement requires schema 1")
    if not isinstance(layout.get("layout"), str) or not layout["layout"]:
        raise ValueError("Static expert placement requires a layout name")
    layers = layout.get("layers")
    if not isinstance(layers, list) or len(layers) != LAYERS:
        raise ValueError(f"Static expert placement requires {LAYERS} target layers")
    for layer, ranks in enumerate(layers):
        if not isinstance(ranks, list) or len(ranks) != RANKS:
            raise ValueError(f"Layer {layer} must contain {RANKS} expert ranks")
        if any(not isinstance(ids, list) or len(ids) != SLOTS for ids in ranks):
            raise ValueError(f"Layer {layer} must contain {SLOTS} experts per rank")
        ids = [expert for experts in ranks for expert in experts]
        if any(type(expert) is not int for expert in ids) or sorted(ids) != list(range(EXPERTS)):
            raise ValueError(f"Layer {layer} must place each of the {EXPERTS} experts exactly once")
    return layout["layout"], tuple(tuple(tuple(ids) for ids in ranks) for ranks in layers)


def placement_tables(layer_ranks, rank):
    logical_to_physical = [EXPERTS] * (EXPERTS + 1)
    logical_to_local = [-1] * EXPERTS
    for expert_rank, experts in enumerate(layer_ranks):
        for slot, expert in enumerate(experts):
            logical_to_physical[expert] = expert_rank * SLOTS + slot
            if expert_rank == rank:
                logical_to_local[expert] = slot
    return tuple(logical_to_local), logical_to_physical


def configure_target_moe(module, layer, vllm_config):
    path = os.environ.get("SLAMES_STATIC_PLACEMENT")
    if not path:
        return

    import torch
    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.quantization.quant_type import QuantType

    _, layout = load_layout(path)
    parallel = vllm_config.parallel_config
    ascend = get_ascend_config()
    if (
        not vllm_config.use_v2_model_runner
        or parallel.tensor_parallel_size != RANKS
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or not parallel.enable_expert_parallel
        or parallel.expert_placement_strategy != "linear"
        or parallel.enable_eplb
        or ascend.eplb_config.dynamic_eplb
        or ascend.eplb_config.expert_map_path is not None
        or module.is_fusion_moe_shared_experts_enabled
        or module.n_routed_experts != EXPERTS
        or module.n_local_physical_experts != SLOTS
        or module.n_redundant_experts
        or module.ep_size != RANKS
        or not 0 <= module.ep_rank < RANKS
        or ascend.enable_fused_mc2 != 1
    ):
        raise ValueError("Static expert placement requires V2 TP8/EP8/DP1/PP1 and non-EPLB fused MC2")
    if parallel.enable_ep_weight_filter or vllm_config.load_config.load_format not in ("auto", "safetensors"):
        raise ValueError("Static expert placement requires unfiltered safetensors loading")
    if not 0 <= layer < LAYERS:
        raise ValueError(f"Invalid target expert placement layer {layer}")

    routed = module.experts.routed_experts
    if routed.log2phy is not None or routed._spec_k_enabled or routed.quant_type is not QuantType.W4A8:
        raise ValueError("Static expert placement requires the native W4A8 routed expert method and SLaMES")
    local, physical = placement_tables(layout[layer], module.ep_rank)
    routed._slames_checkpoint_expert_map = local
    routed._slames_slot_logical_experts = layout[layer][module.ep_rank]
    routed.register_buffer(
        "_slames_logical_to_physical",
        torch.tensor(physical, dtype=torch.int32, device=routed.w13_weight.device),
        persistent=False,
    )
