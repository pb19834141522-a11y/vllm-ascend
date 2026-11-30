"""Opt-in eager calibration, with native valid-ID/zero-weight perturbations."""

from pathlib import Path

import torch

from .capture import cpu_copy, save_tensors, tiled_kl
from .integration import SlamesBaselineWorkerExtension
from .io import write_json
from .policy import local_distances, skip_counts, zero_lowest


def device_copy(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, copy=True)
    if isinstance(value, dict):
        return {key: device_copy(item, device) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return type(value)(device_copy(item, device) for item in value)
    return value


def replay_dispatch_index(context, layer_name):
    """Torch 2.10's custom MoE op consumes a context cursor, not its caller."""
    names = getattr(context, "all_moe_layers", None)
    if not names:
        return None
    index = context.moe_layer_index - 1
    if index < 0 or index >= len(names) or names[index] != layer_name:
        raise RuntimeError("Completed native MoE cursor does not match replay target")
    return index


class CalibrationRuntime:
    def __init__(self, runner):
        self.runner = runner
        self.mode, self.forced_layer = "idle", None
        self.thresholds, self.means = None, None
        self.locked, self.replaying = None, False
        self.zero_check, self.sample, self.output = False, None, None
        self.methods, self.handles, self.zero_results = [], [], []
        self.local_layers = set()
        for module in runner.model.modules():
            if type(module).__name__ != "DeepseekV41MoE":
                continue
            layer = module.layer_idx
            routed = next(
                child
                for child in module.experts.modules()
                if type(child).__name__ == "AscendRoutedExperts"
            )
            had_instance = "_select_experts" in vars(routed)
            original = routed._select_experts
            self.methods.append((routed, original, had_instance))

            def select(*args, layer=layer, original=original, **kwargs):
                weights, ids = original(*args, **kwargs)
                if self.locked is not None:
                    lock_layer, locked_weights, locked_ids = self.locked
                    if layer != lock_layer:
                        raise RuntimeError("Local replay entered another MoE")
                    if (
                        weights.shape != locked_weights.shape
                        or ids.shape != locked_ids.shape
                    ):
                        raise RuntimeError("Local replay changed native route layout")
                    return (
                        locked_weights.to(dtype=weights.dtype).clone(),
                        locked_ids.to(dtype=ids.dtype).clone(),
                    )
                if self.mode == "global" and layer == self.forced_layer:
                    return torch.zeros_like(weights), ids
                if self.mode == "policy":
                    count = skip_counts(
                        weights, self.thresholds[layer], self.means[layer]
                    )
                    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

                    preparation = _EXTRA_CTX.moe_comm_method.prepare_finalize
                    local = preparation.num_tokens
                    rank = self.runner._slames_baseline.rank
                    row = torch.arange(len(count), device=count.device)
                    valid = (row < local) & (
                        row + rank * local < len(self.sample["full_token_ids"])
                    )
                    self.policy_histogram[layer] += torch.bincount(
                        cpu_copy(count[valid]), minlength=7
                    )
                    return zero_lowest(weights, count), ids
                return weights, ids

            routed._select_experts = select

            def replay(mod, args, kwargs, result, layer=layer):
                if self.mode != "capture" or self.replaying:
                    return None
                collector = self.runner._slames_baseline
                if not collector.active or layer not in collector.completed:
                    return None
                return self.replay_layer(mod, result, layer, collector)

            self.handles.append(module.register_forward_hook(replay, with_kwargs=True))
        if len(self.methods) != 40:
            raise ValueError("Expected forty native routed MoEs")

    def arm(self, sample, output, zero_check):
        self.sample, self.output = sample, Path(output)
        self.zero_check, self.mode = zero_check, "capture"
        self.zero_results, self.local_layers = [], set()

    def replay_layer(self, module, result, layer, collector):
        from vllm.forward_context import get_forward_context
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        context = get_forward_context()
        context_state = dict(vars(context))
        dispatch_index = replay_dispatch_index(context, module.experts.layer_name)
        if isinstance(context_state.get("additional_kwargs"), dict):
            context_state["additional_kwargs"] = dict(
                context_state["additional_kwargs"]
            )
        communication = _EXTRA_CTX.moe_comm_method
        preparation = communication.prepare_finalize
        preparation_state = dict(vars(preparation))
        saved = torch.load(
            collector.directory / f"layer_{layer:02d}.pt", weights_only=True
        )
        baseline = result.detach().clone()
        x = device_copy(saved["x"], baseline.device)
        arguments = device_copy(saved["call_arguments"], baseline.device)
        weights = saved["routes"]["weights_fp32"].to(
            device=baseline.device,
            dtype=getattr(
                torch, saved["routes"]["original_weight_dtype"].split(".")[-1]
            ),
        )
        ids = device_copy(saved["routes"]["ids"], baseline.device)
        valid = device_copy(saved["mapping"]["valid"], baseline.device)
        positions = saved["mapping"]["positions"][saved["mapping"]["valid"]]
        distances, errors = [], []
        active = collector.active
        collector.active, self.replaying = False, True
        try:
            with torch.inference_mode():
                for count in range(0 if self.zero_check else 1, 7):
                    if dispatch_index is not None:
                        context.moe_layer_index = dispatch_index
                    self.locked = (layer, zero_lowest(weights, count), ids)
                    changed = module(
                        x.clone(), **device_copy(arguments, baseline.device)
                    )
                    if count == 0:
                        equal = bool(torch.equal(baseline[valid], changed[valid]))
                        self.zero_results.append(
                            {"layer": layer, "bitwise_equal": equal}
                        )
                        if not equal:
                            raise RuntimeError(f"Layer {layer}: q=0 replay differs")
                        continue
                    delta, relative = local_distances(baseline, changed, valid)
                    distances.append(cpu_copy(delta))
                    errors.append(cpu_copy(relative))
        finally:
            self.locked, self.replaying, collector.active = None, False, active
            vars(preparation).clear()
            vars(preparation).update(preparation_state)
            vars(context).clear()
            vars(context).update(context_state)
        save_tensors(
            self.output
            / self.sample["sample_id"]
            / f"tp_{collector.rank:02d}"
            / f"layer_{layer:02d}.pt",
            {
                "sample_id": self.sample["sample_id"],
                "layer": layer,
                "positions": positions,
                "q": torch.arange(1, 7),
                "cosine_distance": torch.stack(distances, -1),
                "relative_l2": torch.stack(errors, -1),
                "input_scope": "all valid Prompt+Answer tokens",
            },
        )
        self.local_layers.add(layer)
        # Native MoE scratch may be reused by replays. Preserve the original
        # baseline values for the enclosing residual/HC computation.
        return baseline

    def teardown(self):
        if self.replaying:
            raise RuntimeError("Cannot remove an active replay")
        for handle in self.handles:
            handle.remove()
        for routed, original, had_instance in self.methods:
            if had_instance:
                routed._select_experts = original
            else:
                del routed._select_experts


class CalibrationWorkerExtension(SlamesBaselineWorkerExtension):
    def slames_calibration_setup(self, captures):
        checked = self.slames_baseline_setup(captures)
        self._slames_calibration = CalibrationRuntime(self.model_runner)
        return checked

    def slames_calibration_arm(self, sample, local_output, zero_check=False):
        self._slames_calibration.arm(sample, local_output, zero_check)
        return self.slames_baseline_arm(sample)

    def slames_calibration_mode(self, mode, layer=None, thresholds=None, means=None):
        runtime = self._slames_calibration
        if mode not in {"idle", "capture", "global", "policy"}:
            raise ValueError("Unknown calibration mode")
        if mode == "global" and layer not in range(40):
            raise ValueError("A global perturbation selects exactly one MoE")
        runtime.mode, runtime.forced_layer = mode, layer
        runtime.thresholds, runtime.means = thresholds, means
        if mode == "policy":
            if len(thresholds) != 40 or len(means) != 40:
                raise ValueError("Forty thresholds and means are required")
            runtime.policy_histogram = torch.zeros((40, 7), dtype=torch.int64)
        return {"mode": mode, "layer": layer}

    def slames_calibration_policy(self, sample, thresholds, means):
        self._slames_calibration.sample = sample
        return self.slames_calibration_mode(
            "policy", thresholds=thresholds, means=means
        )

    def slames_calibration_policy_statistics(self):
        return self._slames_calibration.policy_histogram.tolist()

    def slames_calibration_status(self):
        runtime = self._slames_calibration
        return {
            "mode": runtime.mode,
            "local_layers": sorted(runtime.local_layers),
            "q0_checks": runtime.zero_results,
            "replaying": runtime.replaying,
        }

    def slames_calibration_kl(self, baseline, changed, sample, output):
        from vllm.distributed import get_tensor_model_parallel_rank

        base = torch.load(baseline, weights_only=True)["hidden"]
        perturbed = torch.load(changed, weights_only=True)
        if perturbed["full_token_ids"].tolist() != sample["full_token_ids"]:
            raise ValueError("Perturbed final representation token mismatch")
        with torch.inference_mode():
            values = tiled_kl(
                base.to(self.model_runner.device),
                perturbed["hidden"].to(self.model_runner.device),
                list(range(len(sample["full_token_ids"]) - 1)),
                self.model_runner.model.compute_logits,
            )
        result = {"rank": get_tensor_model_parallel_rank()}
        if values is not None:
            answer = sample["answer_prediction_positions"]
            prompt = sample["prompt_prediction_positions"]
            result.update(
                answer_sum=float(values[answer].sum()),
                answer_count=len(answer),
                prompt_sum=float(values[prompt].sum()),
                prompt_count=len(prompt),
                negative_count=int((values < 0).sum()),
                minimum=float(values.min()),
            )
            if result["rank"] == 0:
                save_tensors(
                    Path(output),
                    {
                        "kl": values,
                        "answer_positions": torch.tensor(answer),
                        "prompt_positions": torch.tensor(prompt),
                        "scope": "output-position impact; full-layer perturbation",
                        "direction": "baseline || perturbed",
                    },
                )
                write_json(Path(output).with_suffix(".json"), result)
        return result

    def slames_calibration_teardown(self):
        self._slames_calibration.teardown()
        self.slames_baseline_teardown()
        del self._slames_calibration
