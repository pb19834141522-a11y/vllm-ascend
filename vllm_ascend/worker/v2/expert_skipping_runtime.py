# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import MoECommType, use_cann_megamoe
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.expert_skipping import expert_keep_mask, load_expert_skipping_thresholds
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_states.default import AscendModelState


@dataclass(frozen=True)
class ExpertSkippingLayer:
    decode_rows: torch.Tensor
    tp_rank: int
    threshold: torch.Tensor
    gating_threshold: float

    def active_rows(self, num_rows: int, local_tokens: int, mc2_mask: torch.Tensor | None) -> torch.Tensor:
        start = self.tp_rank * local_tokens
        rows = self.decode_rows[start : start + num_rows]
        if rows.numel() != num_rows:
            return self.decode_rows.new_zeros(num_rows)
        if local_tokens < num_rows:
            rows = rows & (torch.arange(num_rows, device=rows.device) < local_tokens)
        return rows if mc2_mask is None else rows & mc2_mask.to(torch.bool)

    def keep_mask(self, weights: torch.Tensor, local_tokens: int, mc2_mask: torch.Tensor | None) -> torch.Tensor:
        return expert_keep_mask(weights, self.active_rows(weights.shape[0], local_tokens, mc2_mask), self.threshold)


@dataclass
class ExpertSkippingRuntime:
    decode_rows: torch.Tensor

    @classmethod
    def bind(cls, state: AscendModelState, thresholds_path: str) -> ExpertSkippingRuntime | None:
        """Bind target layers after loading their weights and routers."""
        from vllm.model_executor.models.utils import extract_layer_index

        from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts

        vllm_config = state.vllm_config
        ascend_config = get_ascend_config()
        parallel = vllm_config.parallel_config
        tp_size = parallel.tensor_parallel_size
        if (
            get_ascend_device_type() != AscendDeviceType.A3
            or not parallel.enable_expert_parallel
            or max(
                parallel.pipeline_parallel_size,
                parallel.data_parallel_size,
                parallel.prefill_context_parallel_size,
                parallel.decode_context_parallel_size,
            )
            > 1
            or parallel.enable_dbo
            or getattr(state.model, "decoder_replay_layers", None) is not None
            or ascend_config.megamoe_shared_expert_fusion
            or ascend_config.expert_offload_config.enabled
            or vllm_config.lora_config is not None
        ):
            logger.warning("Expert skipping is inactive for this hardware, parallel layout or expert placement")
            return None

        requested_mode = int((vllm_config.additional_config or {}).get("enable_fused_mc2", 0))
        use_megamoe = use_cann_megamoe(vllm_config)
        if requested_mode == 2:
            # The verified P256 A3 build removes -1 slots during dispatch and combine.
            toolkit = Path(os.environ.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/cann"))
            metadata = toolkit / "aarch64-linux" / "ascend_ops_install.info"
            if (
                not use_megamoe
                or not metadata.is_file()
                or "version=9.3.0.P256" not in metadata.read_text().splitlines()
            ):
                logger.warning("Expert skipping mode 2 requires the CANN 9.3.0.P256 A3 MegaMoE backend")
                return None

        layer_thresholds, legacy_shape = load_expert_skipping_thresholds(thresholds_path)
        layers = {}
        for layer in state.model.modules():
            if not isinstance(layer, AscendRoutedExperts):
                continue
            index = extract_layer_index(layer.layer_name)
            if index in layers:
                raise ValueError(f"Duplicate expert skipping layer ID {index} in {layer.layer_name!r}")
            layers[index] = layer
        if layers.keys() != layer_thresholds.keys():
            raise ValueError(
                f"Expert skipping threshold layers {sorted(layer_thresholds)} must match "
                f"the target model's routed layers {sorted(layers)}"
            )

        eligible_layers = {}
        comm_kind = MoECommType.FUSED_MC2 if ascend_config.enable_fused_mc2 else MoECommType.MC2
        for index, layer in layers.items():
            moe = layer.moe_config
            if legacy_shape is not None and legacy_shape != (moe.num_logical_experts, moe.experts_per_token):
                raise ValueError(f"Legacy expert skipping dimensions do not match {layer.layer_name!r}")
            comm = get_moe_comm_method(comm_kind, moe)
            if (
                moe.ep_size != tp_size
                or layer.quant_type not in (QuantType.W4A8, QuantType.W8A8)
                or (layer.quant_type == QuantType.W8A8 and not use_megamoe)
                or layer.mix_placement
                or layer.n_shared_experts
                or layer.apply_router_weight_on_input
                or layer.router is None
                or getattr(layer.router, "custom_routing_function", None) is not None
                or comm is None
                or (
                    (use_megamoe or comm_kind == MoECommType.MC2)
                    and (comm.token_dispatcher.global_bs != 0 or comm.token_dispatcher.mc2_comm_alg == "hierarchy")
                )
            ):
                continue
            eligible_layers[index] = layer

        if not eligible_layers:
            logger.warning("Expert skipping found no routed layers compatible with the active MC2 backend")
            return None
        if len(eligible_layers) != len(layers):
            logger.warning("Expert skipping enabled for %d of %d routed layers", len(eligible_layers), len(layers))

        capture_capacity = vllm_config.compilation_config.max_cudagraph_capture_size or 0
        capacity = max(state.max_num_tokens, capture_capacity)
        padded_capacity = (capacity + tp_size - 1) // tp_size * tp_size
        runtime = cls(torch.zeros(padded_capacity, dtype=torch.bool, device=state.device))
        rank = get_tensor_model_parallel_rank()
        host_thresholds = np.asarray([layer_thresholds[index] for index in eligible_layers], dtype=np.float32)
        thresholds = torch.as_tensor(host_thresholds, device=state.device)
        for position, layer in enumerate(eligible_layers.values()):
            layer.expert_skipping_layer = ExpertSkippingLayer(
                runtime.decode_rows, rank, thresholds[position], float(host_thresholds[position])
            )
        return runtime

    def clear(self) -> None:
        self.decode_rows.zero_()

    def prepare(self, batch: AscendInputBatch) -> None:
        active = np.zeros(self.decode_rows.numel(), dtype=np.bool_)
        prefill_left = np.maximum(batch.prefill_len_np - batch.num_computed_prefill_tokens_np, 0)
        for index in range(batch.num_reqs):
            start = int(batch.query_start_loc_np[index]) + int(prefill_left[index])
            end = min(int(batch.query_start_loc_np[index + 1]), batch.num_tokens)
            active[start:end] = True
        async_tensor_h2d(active, out=self.decode_rows)
