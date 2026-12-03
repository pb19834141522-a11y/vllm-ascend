# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.expert_skipping import expert_keep_mask
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


@dataclass(frozen=True)
class ExpertSkippingLayer:
    decode_rows: torch.Tensor
    tp_rank: int
    threshold: torch.Tensor
    top1_mean: torch.Tensor
    gating_stats: tuple[float, float]

    def active_rows(
        self,
        num_rows: int,
        local_tokens: int,
        mc2_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        start = self.tp_rank * local_tokens
        rows = self.decode_rows[start : start + num_rows]
        if local_tokens < num_rows:
            rows = rows & (torch.arange(num_rows, device=rows.device) < local_tokens)
        if mc2_mask is not None:
            rows = rows & mc2_mask.to(torch.bool)
        return rows

    def keep_mask(
        self,
        weights: torch.Tensor,
        local_tokens: int,
        mc2_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        rows = self.active_rows(weights.shape[0], local_tokens, mc2_mask)
        return expert_keep_mask(weights, rows, self.threshold, self.top1_mean)


class ExpertSkippingRuntime:
    def __init__(self, runner: NPUModelRunner, thresholds_path: str) -> None:
        from vllm.model_executor.models.utils import extract_layer_index

        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

        parallel = runner.vllm_config.parallel_config
        if (
            get_ascend_device_type() != AscendDeviceType.A3
            or parallel.tensor_parallel_size != 8
            or not parallel.enable_expert_parallel
            or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or runner.ascend_config.megamoe_shared_expert_fusion
        ):
            raise ValueError(
                "Expert skipping requires A3 TP8/EP8 with separate shared experts and DP, PP, PCP and DCP set to 1"
            )

        if getattr(runner.vllm_config, "additional_config", {}).get("enable_fused_mc2", 0) == 2:
            if not use_cann_megamoe(runner.vllm_config):
                raise ValueError("Expert skipping with mode 2 requires an active MegaMoE backend")
            # The verified P256 A3 build removes -1 slots during dispatch and combine.
            toolkit = Path(os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/cann"))
            metadata = toolkit / "aarch64-linux" / "ascend_ops_install.info"
            if not metadata.is_file() or "version=9.3.0.P256" not in metadata.read_text().splitlines():
                raise ValueError("Expert skipping with mode 2 requires the verified CANN 9.3.0.P256 A3 ops package")

        if getattr(runner.vllm_config, "lora_config", None) is not None:
            raise ValueError("Expert skipping requires MC2 communication and does not support LoRA")

        artifact = json.loads(Path(thresholds_path).read_text())
        schema_version = artifact.get("schema_version") if isinstance(artifact, dict) else None
        if type(schema_version) is not int or schema_version != 1:
            raise ValueError("Expert skipping requires a schema-version 1 threshold artifact")
        layer_ids = artifact.get("layers")
        num_experts = artifact.get("num_experts")
        top_k = artifact.get("top_k")
        if (
            not isinstance(layer_ids, list)
            or not layer_ids
            or any(type(index) is not int or index < 0 for index in layer_ids)
            or len(layer_ids) != len(set(layer_ids))
        ):
            raise ValueError("Expert skipping threshold layers must be a nonempty list of unique nonnegative integers")
        if type(num_experts) is not int or type(top_k) is not int or not 1 <= top_k <= num_experts:
            raise ValueError("Expert skipping threshold artifact requires integers with 1 <= top_k <= num_experts")

        layers = {}
        for layer in runner.model.modules():
            if not isinstance(layer, AscendRoutedExperts):
                continue
            try:
                index = extract_layer_index(layer.layer_name)
            except (AssertionError, IndexError, ValueError) as exc:
                raise ValueError(
                    f"Cannot determine a unique expert skipping layer ID from {layer.layer_name!r}"
                ) from exc
            if index < 0:
                raise ValueError(f"Invalid expert skipping layer ID {index} in {layer.layer_name!r}")
            if index in layers:
                raise ValueError(
                    f"Duplicate expert skipping layer ID {index} in "
                    f"{layers[index].layer_name!r} and {layer.layer_name!r}"
                )
            layers[index] = layer
        if set(layers) != set(layer_ids):
            raise ValueError(
                f"Expert skipping threshold layers {layer_ids} must match "
                f"the target model's routed layers {sorted(layers)}"
            )

        for index in layer_ids:
            layer = layers[index]
            moe = layer.moe_config
            if moe.num_logical_experts != num_experts or moe.experts_per_token != top_k:
                raise ValueError(
                    f"Expert skipping thresholds specify {num_experts} experts and Top-{top_k}, but "
                    f"{layer.layer_name!r} has {moe.num_logical_experts} experts and Top-{moe.experts_per_token}"
                )
            if layer.quant_type != QuantType.W4A8 or moe.ep_size != 8:
                raise ValueError(f"Expert skipping requires W4A8 routed experts with EP8 in {layer.layer_name!r}")
            shared_fusion = getattr(layer, "ascend_megamoe_shared_fusion", None)
            if layer.mix_placement or layer.n_shared_experts or getattr(shared_fusion, "weights", None) is not None:
                raise ValueError(f"Expert skipping requires separate shared experts in {layer.layer_name!r}")
            if (
                layer.apply_router_weight_on_input
                or layer.router is None
                or getattr(layer.router, "custom_routing_function", None) is not None
            ):
                raise ValueError(
                    f"Expert skipping requires a standard router that weights expert outputs in {layer.layer_name!r}"
                )

        stats_error = "Expert skipping requires a threshold and Top-1 mean in [0, 1] for each layer"
        try:
            stats = np.asarray([artifact["thresholds"], artifact["layer_means"]], dtype=np.float32)
        except (KeyError, OverflowError, TypeError, ValueError) as exc:
            raise ValueError(stats_error) from exc
        if stats.shape != (2, len(layer_ids)) or not bool(np.all((stats >= 0) & (stats <= 1))):
            raise ValueError(stats_error)

        tp_size = parallel.tensor_parallel_size
        padded_capacity = (runner.max_num_tokens + tp_size - 1) // tp_size * tp_size
        self.decode_rows = torch.zeros(padded_capacity, dtype=torch.bool, device=runner.device)
        thresholds, means = torch.as_tensor(stats, device=runner.device).unbind(0)
        rank = get_tensor_model_parallel_rank()
        if HAS_TRITON:
            from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
            from vllm_ascend.ops.triton.expert_skipping import register_expert_skipping_warmup

            # Ungrouped native sqrtsoftplus returns FP32. Other routers may return their
            # configured logits dtype or promote the weights to FP32.
            score_dtypes = {torch.float32}
            for layer in layers.values():
                router = layer.router
                if (
                    type(router) is AscendFusedTopKRouter
                    and router.scoring_func == "sqrtsoftplus"
                    and router.num_expert_group in (None, 1)
                    and router.topk_group in (None, 1)
                ):
                    continue
                if layer.moe_config.router_logits_dtype is not None:
                    score_dtypes.add(layer.moe_config.router_logits_dtype)
            for dtype in sorted(score_dtypes, key=str):
                register_expert_skipping_warmup(top_k, dtype)
        for position, index in enumerate(layer_ids):
            gating_stats = (float(stats[0, position]), float(stats[1, position]))
            layers[index].expert_skipping_layer = ExpertSkippingLayer(
                self.decode_rows, rank, thresholds[position], means[position], gating_stats
            )

    def clear(self) -> None:
        self.decode_rows.zero_()

    def prepare(self, batch: AscendInputBatch, prompt_lengths: np.ndarray) -> None:
        active = np.zeros(self.decode_rows.numel(), dtype=np.bool_)
        for index in range(batch.num_reqs):
            start = int(batch.query_start_loc_np[index])
            end = min(int(batch.query_start_loc_np[index + 1]), batch.num_tokens)
            prefill_left = max(0, int(prompt_lengths[index]) - int(batch.num_computed_tokens_np[index]))
            active[start + prefill_left : end] = True
        async_tensor_h2d(active, out=self.decode_rows)
