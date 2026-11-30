"""Device-side route masking with logical-position phase control."""

import os

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d

from .online_config import SlamesConfig
from .policy import route_order, skip_counts_from_route


def _copy_phase_values(source, destination, device):
    try:
        async_tensor_h2d(source, out=destination)
    except TypeError as error:
        if "out" not in str(error):
            raise
        if device.type == "cpu":
            destination.copy_(torch.as_tensor(source))
        else:
            destination.copy_(async_tensor_h2d(source, device=device))


def mask_routes(weights, ids, counts, reserved_bucket, order=None):
    if order is None:
        _, order, _ = route_order(weights)
    if weights.device.type == "npu":
        from vllm_ascend.spec_k import prune_fused_routes_ordered

        prune_fused_routes_ordered(weights, ids, order, counts, reserved_bucket)
        return weights, ids
    selected = torch.arange(6, device=weights.device)[None, :] < counts[:, None]
    selected = torch.zeros_like(selected).scatter(1, order, selected)
    return weights.masked_fill(selected, 0), ids.masked_fill(selected, reserved_bucket)


class OnlineRuntime:
    def __init__(self, runner, config, artifact):
        from vllm.distributed import get_tensor_model_parallel_rank

        if runner.ascend_config.spec_k_config.enabled:
            raise ValueError("SLAMES and Spec-K are mutually exclusive")
        if runner.vllm_config.parallel_config.tensor_parallel_size != 8:
            raise ValueError("This experiment's online path requires TP8")
        try:
            abi = torch.ops._C_ascend.spec_k_fused_route_abi_version()
        except (AttributeError, RuntimeError) as error:
            raise RuntimeError(
                "Reserved-bucket extension protocol is unavailable"
            ) from error
        if abi != 1:
            raise RuntimeError(f"Unsupported reserved-bucket ABI {abi}")
        self.runner, self.config = runner, config
        self.rank = get_tensor_model_parallel_rank()
        self.thresholds = torch.tensor(
            artifact["thresholds"], dtype=torch.float32, device=runner.device
        )
        self.means = torch.tensor(
            artifact["layer_means"], dtype=torch.float32, device=runner.device
        )
        self.bad_routes = torch.zeros((), dtype=torch.int64, device=runner.device)
        self.phases = torch.zeros(
            runner.max_num_tokens, dtype=torch.int32, device=runner.device
        )
        self.histogram = torch.zeros(
            (40, 2, 7), dtype=torch.int64, device=runner.device
        )
        from .fused_policy import ROWS_PER_BLOCK

        self.counters = torch.zeros(
            (40, (runner.max_num_tokens + ROWS_PER_BLOCK - 1) // ROWS_PER_BLOCK, 8),
            dtype=torch.int64,
            device=runner.device,
        )
        # Construct views once, outside model graphs; no per-layer indexing op.
        self.counter_views = tuple(self.counters.unbind(0))
        self.implementation = config.implementation
        self.uses_compact = self.implementation == "fused" and not config.diagnostics
        self.methods = []
        self.batch_tokens = 0
        self.mode, self.force_count = "bucket", None
        self.enabled = True
        tile_profile_enabled = os.environ.get("SLAMES_TILE_PROFILE") == "1"
        if tile_profile_enabled:
            from .tile_profile import NativeExpertCounts

            if os.environ.get("SLAMES_TILE_INITIAL_ACTIVE", "0") != "0":
                raise ValueError("The TP8 tile profiling service must start in baseline mode")
            if config.phase != "decode" or not self.uses_compact:
                raise ValueError("TP8 tile profiling requires compact, decode-only SLaMES")
            self.enabled = False
            self.tile_counts = NativeExpertCounts(runner)
        else:
            self.tile_counts = None
        from .load_recorder import create_recorder

        self.load_recorder = create_recorder(runner, self.rank, self.phases)
        if tile_profile_enabled and self.load_recorder is not None:
            raise ValueError("TP8 tile profiling cannot use the old load/replay recorder")
        for module in runner.model.modules():
            if type(module).__name__ != "DeepseekV41MoE":
                continue
            layer = module.layer_idx
            routed = next(
                m
                for m in module.experts.modules()
                if type(m).__name__ == "AscendRoutedExperts"
            )
            original = routed._select_experts
            if self.tile_counts is not None:
                self.tile_counts.register(layer, routed)
            if self.load_recorder is not None:
                self.load_recorder.register_layer(layer, routed)
            self.methods.append((routed, original, "_select_experts" in vars(routed)))

            def select(*args, original=original, layer=layer, routed=routed, **kwargs):
                from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

                weights, ids = original(*args, **kwargs)
                if _EXTRA_CTX.is_draft_model:
                    return weights, ids
                if self.load_recorder is not None:
                    preparation = _EXTRA_CTX.moe_comm_method.prepare_finalize
                    local = preparation.num_tokens if preparation.replace_allreduce else ids.shape[0]
                    offset = self.rank * local
                    self.load_recorder.observe(ids, layer, local, offset, 0)
                if not self.enabled:
                    if self.load_recorder is not None:
                        self.load_recorder.observe(ids, layer, local, offset, 1)
                    return weights, ids
                if (
                    _EXTRA_CTX.moe_comm_type is not MoECommType.FUSED_MC2
                    or _EXTRA_CTX.use_mega_moe
                ):
                    raise RuntimeError(
                        "SLAMES requires the reserved-bucket Fused-MC2 path"
                    )
                preparation = _EXTRA_CTX.moe_comm_method.prepare_finalize
                local = (
                    preparation.num_tokens
                    if preparation.replace_allreduce
                    else ids.shape[0]
                )
                offset = self.rank * local
                if self.uses_compact:
                    from .fused_policy import fused_route

                    fused_route(
                        weights,
                        ids,
                        self.phases,
                        self.thresholds,
                        self.means,
                        self.counter_views[layer],
                        layer,
                        {"both": 0, "prefill": 1, "decode": 2}[self.config.phase],
                        local,
                        offset,
                        -1 if self.force_count is None else self.force_count,
                        self.mode == "reference",
                    )
                    if self.load_recorder is not None:
                        self.load_recorder.observe(ids, layer, local, offset, 1)
                    return weights, ids
                # Source spans are defined by the native prepare/finalize object,
                # including sequence-parallel and MC2 padding independently.
                indices = torch.arange(ids.shape[0], device=ids.device) + offset
                valid = (torch.arange(ids.shape[0], device=ids.device) < local) & (
                    indices < self.phases.numel()
                )
                phases = self.phases[indices.clamp_max(self.phases.numel() - 1)]
                phases = torch.where(valid, phases, 0)
                self.bad_routes.add_(
                    (
                        (~torch.isfinite(weights).all(-1) | (weights < 0).any(-1))
                        & (phases > 0)
                    ).sum()
                )
                active = phases > 0
                if self.config.phase == "prefill":
                    active &= phases == 1
                elif self.config.phase == "decode":
                    active &= phases == 2
                normalized, order, cumulative = route_order(weights)
                counts = (
                    skip_counts_from_route(
                        weights,
                        normalized,
                        cumulative,
                        self.thresholds[layer],
                        self.means[layer],
                    )
                    if self.force_count is None
                    else torch.full_like(phases, self.force_count)
                )
                counts = torch.where(active, counts, 0)
                slots = torch.arange(7, device=ids.device)
                for phase in (1, 2):
                    self.histogram[layer, phase - 1].add_(
                        (
                            (counts[:, None] == slots[None, :])
                            & (phases[:, None] == phase)
                        ).sum(0)
                    )
                changed_weights, changed_ids = mask_routes(
                    weights,
                    ids.clone() if self.mode == "reference" else ids,
                    counts,
                    384,
                    order=order,
                )
                if self.mode == "reference":
                    if self.load_recorder is not None:
                        self.load_recorder.observe(ids, layer, local, offset, 1)
                    return changed_weights, ids
                if self.load_recorder is not None:
                    self.load_recorder.observe(changed_ids, layer, local, offset, 1)
                return changed_weights, changed_ids

            routed._select_experts = select
        if len(self.methods) != 40:
            raise ValueError("Expected forty routed MoEs")
        if self.tile_counts is not None:
            self.tile_counts.validate()
        if self.load_recorder is not None:
            self.load_recorder.install(self)

    def prepare(self, batch):
        if not getattr(self, "enabled", True) and not (
            self.load_recorder is not None and self.load_recorder.armed
        ):
            return
        n = batch.num_tokens_after_padding
        self.batch_tokens = n
        self.phases[n:].zero_()
        prompts = self.runner.req_states.prompt_len.np[batch.idx_mapping_np]
        if self.load_recorder is not None:
            self.load_recorder.describe(batch, prompts)
        # Each submission owns its source. The native helper stages this array
        # into pinned memory and records its async-copy lifetime. Reusing a
        # pinned source here could overwrite an earlier in-flight transfer.
        phase_values = np.zeros(n, dtype=np.int32)
        if not hasattr(batch, "query_start_loc_np"):
            boundaries = np.repeat(prompts, batch.num_scheduled_tokens)
            positions = batch.positions[: batch.num_tokens].cpu().numpy()
            phase_values[: batch.num_tokens] = np.where(
                positions < boundaries[: batch.num_tokens], 1, 2
            )
            _copy_phase_values(phase_values, self.phases[:n], self.runner.device)
            return
        query_start_loc = batch.query_start_loc_np
        computed_tokens = batch.num_computed_tokens_np
        real_tokens = batch.num_tokens
        for request_index in range(batch.num_reqs):
            start = int(query_start_loc[request_index])
            end = min(int(query_start_loc[request_index + 1]), real_tokens)
            if end <= start:
                continue
            positions = np.arange(end - start, dtype=np.int64)
            positions += int(computed_tokens[request_index])
            phase_values[start:end] = np.where(
                positions < prompts[request_index], 1, 2
            )
        _copy_phase_values(phase_values, self.phases[:n], self.runner.device)

    def clear(self):
        self.phases.zero_()
        self.batch_tokens = 0

    def reset_statistics(self):
        self.histogram.zero_()
        self.bad_routes.zero_()
        self.counters.zero_()

    def report(self, reset=False):
        if self.uses_compact:
            values = self.counters.cpu().numpy().sum(1)
            result = {
                "statistics_format": "compact",
                "histogram": None,
                "phase_rows": values[:, (0, 3)].tolist(),
                "phase_skipped": values[:, (1, 4)].tolist(),
                "bad_routes": int(values[:, (2, 5)].sum()),
            }
        else:
            result = {
                "statistics_format": "histogram",
                "histogram": self.histogram.cpu().tolist(),
                "bad_routes": int(self.bad_routes.cpu()),
            }
        result.update(
            enabled=True,
            active=self.enabled,
            phase=self.config.phase,
            implementation=self.implementation,
        )
        if reset:
            self.reset_statistics()
        return result

    def teardown(self):
        for routed, original, had_instance in self.methods:
            if had_instance:
                routed._select_experts = original
            else:
                del routed._select_experts


def install(runner, value):
    config = SlamesConfig.parse(value)
    if not config.enabled:
        return None
    artifact = config.load_artifact(runner.vllm_config.model_config)
    return OnlineRuntime(runner, config, artifact)
