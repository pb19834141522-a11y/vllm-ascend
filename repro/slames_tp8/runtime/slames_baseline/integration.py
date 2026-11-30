"""Worker extension installed only for explicitly requested calibration capture."""

import inspect

from .capture import BaselineCollector


def install_hooks(model, collector):
    """Return handles for deterministic teardown; never replace forward outputs."""
    handles, routed_modules, found, targets = [], [], [], []
    for module in model.modules():
        if type(module).__name__ != "DeepseekV41MoE":
            continue
        layer = module.layer_idx
        found.append(layer)
        candidates = [
            child
            for child in module.experts.modules()
            if type(child).__name__ == "AscendRoutedExperts"
        ]
        if len(candidates) != 1:
            raise RuntimeError(f"Layer {layer}: expected one AscendRoutedExperts")
        routed = candidates[0]
        if (
            getattr(routed, "_spec_k_enabled", False)
            or getattr(routed, "log2phy", None) is not None
            or getattr(routed, "mix_placement", False)
        ):
            raise ValueError(
                "Capture requires native routing without Spec-K/EPLB/mixing"
            )
        if hasattr(routed, "_slames_route_observer"):
            raise RuntimeError("Router already has a baseline observer")
        targets.append((module, routed))
    if sorted(found) != list(range(collector.layers)):
        raise ValueError(
            f"Expected exactly {collector.layers} target MoEs, got {found}"
        )
    for module, routed in targets:
        layer = module.layer_idx
        signature = inspect.signature(module.forward)

        def enter(mod, args, kwargs, layer=layer, signature=signature):
            if not collector.active:
                return
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            hidden = arguments.pop("hidden_states")
            collector.moe_enter(layer, hidden, arguments)

        def leave(mod, args, kwargs, output, layer=layer):
            collector.moe_exit(layer, output)

        handles.append(module.register_forward_pre_hook(enter, with_kwargs=True))
        handles.append(module.register_forward_hook(leave, with_kwargs=True))

        def observe(mod, weights, ids, mask, communication, layer=layer):
            if not collector.active:
                return
            if type(communication).__name__ != "FusedMC2CommImpl":
                raise RuntimeError("Baseline capture currently requires Fused-MC2")
            preparation = communication.prepare_finalize
            if preparation.replace_allreduce:
                real_rows = preparation.num_tokens
                offset = collector.rank * real_rows
            else:
                # Fused-MC2 pads to an equal TP token partition.
                real_rows = ids.shape[0]
                offset = collector.rank * real_rows
            collector.routes(layer, weights, ids, mask, offset, real_rows)
            collector.pending[layer]["routes"]["execution_layout"] = {
                "communication": type(communication).__name__,
                "prepare_finalize": type(preparation).__name__,
                "replace_allreduce": preparation.replace_allreduce,
                "original_prepare_rows": preparation.num_tokens,
                "dispatch_rows": ids.shape[0],
            }

        routed._slames_route_observer = observe
        routed_modules.append(routed)
    return handles, routed_modules


class SlamesBaselineWorkerExtension:
    def slames_online_toggle(self, enabled=True):
        """Toggle expert masking without rebuilding the resident model.

        The runtime stays installed so the enabled and disabled measurements use
        the same worker process, model state, caches, and compiled kernels.
        """
        runtime = getattr(self.model_runner, "_slames_online", None)
        if runtime is None:
            if enabled:
                raise RuntimeError("SLaMES online runtime is not installed")
            return {"installed": False, "active": False}
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        if (
            not self.model_runner.vllm_config.model_config.enforce_eager
            and enabled != runtime.enabled
        ):
            raise RuntimeError(
                "A Python toggle cannot change captured graphs. "
                "Use matched_profile.worker_control switch to reset compilation "
                "and recapture graphs while the service is idle."
            )
        runtime.enabled = enabled
        return {"installed": True, "active": runtime.enabled}

    def slames_online_report(self, reset=False):
        runtime = getattr(self.model_runner, "_slames_online", None)
        if runtime is None:
            return {"enabled": False}
        return runtime.report(reset=reset)

    def slames_diagnostic_determinism(self, enabled=True, attention_overlap=None):
        """Opt-in worker-local deterministic operators for repeat diagnostics."""
        import os

        import torch

        if not isinstance(enabled, bool) or (
            attention_overlap is not None and not isinstance(attention_overlap, bool)
        ):
            raise ValueError("Diagnostic execution flags must be boolean")
        torch.use_deterministic_algorithms(enabled)
        attention = []
        for module in self.model_runner.model.modules():
            if type(module).__name__ == "DeepseekV41Attention":
                implementation = module.v41_impl
                if attention_overlap is not None:
                    implementation.multistream_dsv4_dsa_overlap = attention_overlap
                attention.append(implementation.multistream_dsv4_dsa_overlap)
        return {
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "hccl_deterministic": os.environ.get("HCCL_DETERMINISTIC"),
            "lccl_deterministic": os.environ.get("LCCL_DETERMINISTIC"),
            "attention_overlap": attention,
        }

    def slames_reference_arm(self, output, sample):
        from vllm.distributed import get_tensor_model_parallel_rank

        from .reference import arm_reference

        return arm_reference(
            self.model_runner, output, sample, get_tensor_model_parallel_rank()
        )

    def slames_reference_disable(self):
        from .reference import disable_reference

        return disable_reference(self.model_runner)

    def slames_reference_compare(self, reference, captured, sample):
        from vllm.distributed import get_tensor_model_parallel_rank

        from .reference import compare_reference

        return compare_reference(
            self.model_runner,
            reference,
            captured,
            sample,
            get_tensor_model_parallel_rank(),
        )

    def slames_baseline_setup(self, output):
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        runner = self.model_runner
        if getattr(runner, "_slames_baseline", None) is not None:
            raise RuntimeError("Collector already installed")
        config = runner.vllm_config
        parallel = config.parallel_config
        if (
            parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.tensor_parallel_size != 8
            or not parallel.enable_expert_parallel
        ):
            raise ValueError("Calibration requires TP8/EP8/DP1/PP1")
        if not config.model_config.enforce_eager:
            raise ValueError("Capture requires enforce_eager=True")
        if config.speculative_config is not None:
            raise ValueError("Capture requires speculation disabled")
        if config.scheduler_config.async_scheduling:
            raise ValueError("Capture requires async scheduling disabled")
        if config.cache_config.enable_prefix_caching:
            raise ValueError("Capture requires prefix caching disabled")
        if parallel.enable_eplb:
            raise ValueError("Capture requires EPLB disabled")
        if runner.ascend_config.enable_force_eplb:
            raise ValueError("Capture requires forced load balancing disabled")
        hf = config.model_config.hf_text_config
        if (hf.num_hidden_layers, hf.n_routed_experts, hf.num_experts_per_tok) != (
            40,
            384,
            6,
        ):
            raise ValueError("Unexpected model topology")
        collector = BaselineCollector(
            output,
            get_tensor_model_parallel_rank(),
            get_tensor_model_parallel_world_size(),
        )
        handles, routed = install_hooks(runner.model, collector)
        runner._slames_baseline = collector
        runner._slames_baseline_hook_handles = handles
        runner._slames_baseline_routed_modules = routed
        return collector.status()

    def slames_baseline_arm(self, sample):
        return self.model_runner._slames_baseline.arm(sample)

    def slames_baseline_status(self):
        return self.model_runner._slames_baseline.status()

    def slames_baseline_teardown(self):
        runner = self.model_runner
        collector = runner._slames_baseline
        if collector.phase not in {"idle", "complete"}:
            raise RuntimeError("Cannot remove incomplete capture")
        for handle in runner._slames_baseline_hook_handles:
            handle.remove()
        for routed in runner._slames_baseline_routed_modules:
            del routed._slames_route_observer
        runner._slames_baseline = None
        return {"phase": "disabled"}
