"""Observe fixed-shape TP8 decode graph replays and native receiver loads."""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

from .restored_profile import RestoredProfileWorkerExtension

LAYERS = 40
LOCAL_EXPERTS = 48
TARGET_QUERY = 8
DRAFT_QUERY = 7


class NativeExpertCounts:
    """Stable writable output addresses for all Target graphs on this rank."""

    def __init__(self, runner):
        import torch

        parallel = runner.vllm_config.parallel_config
        if (
            parallel.tensor_parallel_size != 8
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or not parallel.enable_expert_parallel
            or runner.ascend_config.enable_fused_mc2 != 1
        ):
            raise ValueError("Native tile profiling requires TP8/EP8/DP1/PP1 and fused MC2")
        self.device = torch.empty((LAYERS, LOCAL_EXPERTS), dtype=torch.int32, device=runner.device)
        self.layers = tuple(self.device.unbind())
        self.global_ids = {}

    def register(self, layer, routed):
        if (
            not 0 <= layer < LAYERS
            or layer in self.global_ids
            or getattr(routed, "dynamic_eplb", False)
            or getattr(routed, "log2phy", None) is not None
            or getattr(routed, "mix_placement", False)
        ):
            raise ValueError(f"Invalid or non-static tile profile expert layout at layer {layer}")
        mapping = routed.ascend_expert_map
        if mapping is None or mapping.numel() != 384:
            raise ValueError(f"Expected a complete global-to-local map at layer {layer}")
        inverse = sorted((int(local_id), global_id) for global_id, local_id in
                         enumerate(mapping.detach().cpu().reshape(-1).tolist()) if local_id >= 0)
        if [slot for slot, _ in inverse] != list(range(LOCAL_EXPERTS)):
            raise ValueError(f"Expected 48 local routed experts at layer {layer}")
        placement = getattr(routed, "_slames_slot_logical_experts", None)
        self.global_ids[layer] = list(placement) if placement is not None else [expert for _, expert in inverse]
        routed._slames_native_expert_counts = self.layers[layer]

    def validate(self):
        if set(self.global_ids) != set(range(LAYERS)):
            raise ValueError("Missing native count output for one or more Target layers")


def scheduler_candidate(runner, scheduler, expected, previous):
    """Pre-screen the upcoming Target cycle using CPU-only scheduler state."""
    scheduled = scheduler.num_scheduled_tokens
    current = frozenset(scheduled)
    if (
        len(current) != expected
        or scheduler.total_num_scheduled_tokens != TARGET_QUERY * expected
        or scheduler.scheduled_new_reqs
        or scheduler.preempted_req_ids
        or scheduler.finished_req_ids
        or any(n != TARGET_QUERY for n in scheduled.values())
    ):
        return current, False
    cached = scheduler.scheduled_cached_reqs
    if len(cached.req_ids) != expected or set(cached.req_ids) != current:
        return current, False
    states = runner.req_states
    for request_id, computed in zip(cached.req_ids, cached.num_computed_tokens, strict=True):
        index = states.req_id_to_index.get(request_id)
        if index is None or computed < states.prompt_len.np[index]:
            return current, False
    return current, current == previous


def graph_inventory(runner):
    target = runner.cudagraph_manager.graphs
    draft_manager = getattr(runner.speculator, "query_cudagraph_manager", None)
    draft = draft_manager.graphs if draft_manager is not None else {}
    return {
        "target_graphs": len(target),
        "draft_graphs": len(draft),
        "target_graph_shapes": sorted({desc.num_tokens for desc in target}),
        "draft_graph_shapes": sorted({desc.num_tokens for desc in draft}),
    }


def atomic_write(path, contents):
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(contents)
    temporary.replace(path)


class TileProfile:
    def __init__(self, runner, config):
        import torch
        from vllm.config import ProfilerConfig
        from vllm.distributed import get_ep_group
        from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper

        if not isinstance(config, dict) or set(config) - {
            "run_dir", "expected_concurrency", "warm_steps", "capture_steps",
        }:
            raise ValueError("Invalid tile profile configuration")
        self.expected = config["expected_concurrency"]
        self.warm_steps = config.get("warm_steps", 20)
        self.capture_steps = config.get("capture_steps", 30)
        if (
            type(self.expected) is not int
            or not 1 <= self.expected <= runner.max_num_reqs
            or self.warm_steps != 20
            or self.capture_steps != 30
        ):
            raise ValueError("Capture requires 20 warm cycles, 30 samples and a configured concurrency")
        path = Path(config["run_dir"])
        allowed_root = Path(os.environ.get("SLAMES_CAPTURE_ROOT", "/home/p00948912")).resolve()
        if not path.is_absolute() or not path.resolve().is_relative_to(allowed_root):
            raise ValueError(f"Capture path must be absolute and inside {allowed_root}")
        runtime = runner._slames_online
        if runtime.tile_counts is None or runtime.load_recorder is not None:
            raise ValueError("Service has no native expert count outputs or uses the old recorder")
        draft = getattr(runner.speculator, "query_cudagraph_manager", None)
        spec = runner.vllm_config.speculative_config
        if (
            spec is None
            or spec.num_speculative_tokens != DRAFT_QUERY
            or draft is None
            or runner.adaptive_verification is not None
        ):
            raise ValueError("Tile profiling requires fixed DSpark7 Target and Draft graphs")
        graphs = graph_inventory(runner)
        if TARGET_QUERY * self.expected not in graphs["target_graph_shapes"] or (
            DRAFT_QUERY * self.expected not in graphs["draft_graph_shapes"]
        ):
            raise ValueError(f"No exact-shape Target or Draft graph available for C{self.expected}")
        self.rank = runtime.rank
        self.ep_rank = get_ep_group().rank_in_group
        if get_ep_group().world_size != 8:
            raise ValueError("Tile profiling requires eight expert ranks")
        self.runner = runner
        self.runtime = runtime
        self.counts = runtime.tile_counts
        self.active = runtime.enabled
        self.directory = path.resolve() / f"rank{self.rank}"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.profiler = TorchNPUProfilerWrapper._create_profiler(
            ProfilerConfig(
                profiler="torch",
                torch_profiler_dir=str(self.directory / "profile"),
                torch_profiler_record_shapes=True,
                torch_profiler_with_stack=False,
                torch_profiler_with_memory=False,
            ),
            f"tile_tp{self.rank:02d}",
        )
        self.device_log = torch.empty(
            (self.capture_steps, LAYERS, LOCAL_EXPERTS), dtype=torch.int32, device=runner.device
        )
        self.slots = tuple(self.device_log.unbind())
        self.hooks = []
        self.rows = []
        self.current = None
        self.previous = None
        self.audit_step = None
        self.observed = self.streak = 0
        self.state = "waiting"
        self.error = None
        self.capture_start_ns = self.capture_end_ns = None
        self.profiling = False
        self.install(runner, "execute_model", self.execute)
        self.install(runner, "prepare_inputs", self.prepare)
        self.install(runner, "sample_tokens", self.sample)
        self.install(runner.cudagraph_manager, "run_fullgraph", self.replay, "target")
        self.install(draft, "run_fullgraph", self.replay, "draft")

    def install(self, owner, name, hook, *extra):
        original = getattr(owner, name)
        self.hooks.append((owner, name, original, name in vars(owner)))

        def wrapped(*args, **kwargs):
            return hook(original, *extra, *args, **kwargs)

        setattr(owner, name, wrapped)

    def close_hooks(self):
        for owner, name, original, had_instance in reversed(self.hooks):
            if had_instance:
                setattr(owner, name, original)
            else:
                delattr(owner, name)
        self.hooks.clear()

    def status(self):
        return {
            "rank": self.rank,
            "state": self.state,
            "pid": os.getpid(),
            "active": self.active,
            "expected_concurrency": self.expected,
            "warm_steps": self.warm_steps,
            "capture_steps": self.capture_steps,
            "eligible_streak": self.streak,
            "captured_steps": len(self.rows),
            "observed_steps": self.observed,
            "error": self.error,
        }

    def export(self):
        import numpy as np
        import torch

        if self.profiling:
            try:
                torch.npu.synchronize()
                self.capture_end_ns = time.time_ns()
                self.profiler.stop()
            finally:
                self.profiling = False
        self.close_hooks()
        counts = self.device_log[:len(self.rows)].cpu().numpy()
        maximum = self.runner.ascend_config.mega_moe_max_tokens
        if (counts < 0).any() or (counts.sum(axis=2) > maximum).any():
            self.state = "failed"
            self.error = "Native counts are negative or a destination exceeded max_output_size"
        path = self.directory / "expert_counts.npy"
        temporary = path.with_suffix(".npy.tmp")
        with temporary.open("wb") as output:
            np.save(output, counts, allow_pickle=False)
        temporary.replace(path)
        atomic_write(self.directory / "steps.jsonl",
                     "".join(json.dumps(row) + "\n" for row in self.rows))
        manifest = {
            **self.status(),
            "schema_version": 1,
            "ep_rank": self.ep_rank,
            "phase": self.runtime.config.phase,
            "top_k": 6,
            "layers": LAYERS,
            "expert_global_ids": [self.counts.global_ids[layer] for layer in range(LAYERS)],
            "max_output_size": maximum,
            "units": "received routed token-expert assignments",
            "counts_shape": list(counts.shape),
            "counts_dtype": str(counts.dtype),
            "capture_start_ns": self.capture_start_ns,
            "capture_end_ns": self.capture_end_ns,
            "source": str(Path(__file__).resolve()),
        }
        atomic_write(self.directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")

    def fail(self, reason):
        self.state, self.error = "failed", reason
        self.current = None
        self.export()

    def start(self):
        import torch

        torch.npu.synchronize()
        self.profiler.start()
        self.profiling = True
        self.capture_start_ns = time.time_ns()
        self.state = "capturing"

    def audit_mixed(self, stage, **values):
        if self.expected != 128:
            return
        # Closing each record keeps it visible if the worker aborts in a native
        # collective. This is CPU metadata only, outside the accepted plateau.
        record = dict(stage=stage, observed_step=self.observed, rank=self.rank,
                      time_ns=time.time_ns(), active=self.active, **values)
        with (self.directory / "mixed_audit.jsonl").open("a") as output:
            output.write(json.dumps(record) + "\n")

    def execute(self, original, scheduler, *args, **kwargs):
        import torch

        if kwargs.get("is_profile", False):
            return original(scheduler, *args, **kwargs)
        if self.current is not None:
            self.fail("Previous Target cycle did not complete sampling")
            return original(scheduler, *args, **kwargs)
        self.observed += 1
        if kwargs.get("dummy_run", False) or scheduler.total_num_scheduled_tokens == 0:
            eligible = False
            self.previous = None
        else:
            self.previous, eligible = scheduler_candidate(
                self.runner, scheduler, self.expected, self.previous
            )
        if not eligible:
            self.streak = 0
            if self.state == "capturing":
                self.fail(f"Scheduler changed during capture at cycle {self.observed}")
            if self.expected == 128 and self.state == "waiting":
                scheduled = list(scheduler.num_scheduled_tokens.values())
                self.audit_step = self.observed
                self.audit_mixed(
                    "before_execute", requests=len(scheduled),
                    target_tokens=int(scheduler.total_num_scheduled_tokens),
                    scheduled_min=min(scheduled, default=0), scheduled_max=max(scheduled, default=0),
                    new_requests=len(scheduler.scheduled_new_reqs),
                    preemptions=len(scheduler.preempted_req_ids or ()),
                    finished=len(scheduler.finished_req_ids or ()),
                    dummy=bool(kwargs.get("dummy_run", False)),
                )
            try:
                return original(scheduler, *args, **kwargs)
            finally:
                self.audit_step = None
        if self.state == "waiting" and self.streak == self.warm_steps:
            self.start()
        recorded = self.state == "capturing"
        step = len(self.rows) + 1
        row = {
            "step": step,
            "observed_step": self.observed,
            "policy_active": self.active,
            "requests": self.expected,
            "preemptions": 0,
            "finished": 0,
            "target_graph_replays": 0,
            "draft_graph_replays": 0,
            "profile_marker": f"slames_tile_step/{step}",
            "target_marker": f"slames_tile_target/{step}",
            "draft_marker": f"slames_tile_draft/{step}",
            "snapshot_marker": f"slames_tile_snapshot/{step}",
            "begin_enqueue_time_ns": time.time_ns(),
        }
        self.current = row
        self.cycle_marker = torch.profiler.record_function(row["profile_marker"]) if recorded else nullcontext()
        self.cycle_marker.__enter__()
        try:
            result = original(scheduler, *args, **kwargs)
            if recorded and row["target_graph_replays"] == 1:
                with torch.profiler.record_function(row["snapshot_marker"]):
                    self.slots[step - 1].copy_(self.counts.device)
            if self.runner.execute_model_state is None:
                self.complete_cycle()
            return result
        except Exception:
            self.end_cycle()
            self.fail(f"Target cycle {self.observed} raised; see worker traceback")
            raise

    def prepare(self, original, *args, **kwargs):
        batch = original(*args, **kwargs)
        row = self.current
        if row is not None or self.audit_step is not None:
            import numpy as np

            prompts = self.runner.req_states.prompt_len.np[batch.idx_mapping_np]
            scheduled = batch.num_scheduled_tokens
            computed = batch.num_computed_tokens_np
            prefill = np.minimum(scheduled, np.maximum(prompts - computed, 0))
            actual = dict(
                requests=int(batch.num_reqs),
                target_tokens=int(batch.num_tokens),
                padded_target_tokens=int(batch.num_tokens_after_padding),
                draft_tokens=int(batch.num_draft_tokens),
                prefill_tokens=int(prefill.sum()),
            )
            if self.audit_step is not None:
                from vllm_ascend.ascend_forward_context import select_moe_comm_method

                desc = kwargs.get("batch_desc", args[2] if len(args) > 2 else None)
                inferred = select_moe_comm_method(actual["padded_target_tokens"], self.runner.vllm_config)
                self.audit_mixed(
                    "before_target", **actual, prefill_requests=int((prefill > 0).sum()),
                    graph_mode=desc.cg_mode.name if desc is not None else None,
                    graph_tokens=desc.num_tokens if desc is not None else None,
                    graph_requests=desc.num_reqs if desc is not None else None,
                    padded_mod_tp=actual["padded_target_tokens"] % 8,
                    selector_moe_comm=inferred.name if inferred is not None else None,
                )
            if row is not None:
                row.update(actual)
            if row is not None and self.state == "capturing":
                row.update(request_ids=list(batch.req_ids), scheduled_tokens=scheduled.tolist(),
                           computed_tokens=computed.tolist(), prompt_lengths=prompts.tolist())
        return batch

    def replay(self, original, phase, desc, *args, **kwargs):
        row = self.current
        if row is None:
            return original(desc, *args, **kwargs)
        import torch

        marker = (torch.profiler.record_function(row[f"{phase}_marker"])
                  if self.state == "capturing" else nullcontext())
        with marker:
            result = original(desc, *args, **kwargs)
        row[f"{phase}_graph_replays"] += 1
        row[f"{phase}_graph_rows"] = int(desc.num_tokens)
        row[f"{phase}_graph_mode"] = desc.cg_mode.name
        return result

    def end_cycle(self):
        row = self.current
        if row is not None:
            self.cycle_marker.__exit__(None, None, None)
            row["end_enqueue_time_ns"] = time.time_ns()
            self.current = None
        return row

    def complete_cycle(self):
        row = self.end_cycle()
        if row is None:
            return
        target, draft = TARGET_QUERY * self.expected, DRAFT_QUERY * self.expected
        valid = (
            row["requests"] == self.expected
            and row.get("prefill_tokens") == 0
            and row.get("target_tokens") == row.get("padded_target_tokens") == target
            and row.get("draft_tokens") == draft
            and row["target_graph_replays"] == row["draft_graph_replays"] == 1
            and row.get("target_graph_rows") == target
            and row.get("draft_graph_rows") == draft
        )
        if not valid:
            self.streak = 0
            if self.state == "capturing":
                keys = ("requests", "prefill_tokens", "target_tokens", "padded_target_tokens",
                        "draft_tokens", "target_graph_replays", "draft_graph_replays",
                        "target_graph_rows", "draft_graph_rows")
                self.fail("Observed graph geometry changed: " + str({key: row.get(key) for key in keys}))
            return
        if self.state == "waiting":
            self.streak += 1
            return
        self.rows.append(row)
        if len(self.rows) == self.capture_steps:
            self.state = "complete"
            self.export()

    def sample(self, original, *args, **kwargs):
        try:
            result = original(*args, **kwargs)
        except Exception:
            if self.current is not None:
                self.end_cycle()
                self.fail(f"Draft/sample cycle {self.observed} raised; see worker traceback")
            raise
        self.complete_cycle()
        return result


class TileProfileWorkerExtension(RestoredProfileWorkerExtension):
    def slames_tile_profile_arm(self, config):
        runner = self.model_runner
        previous = getattr(runner, "_slames_tile_capture", None)
        if previous is not None and previous.state in ("waiting", "capturing"):
            raise RuntimeError("Tile profile is already armed")
        runner._slames_tile_capture = TileProfile(runner, config)
        return runner._slames_tile_capture.status()

    def slames_tile_profile_status(self):
        state = getattr(self.model_runner, "_slames_tile_capture", None)
        if state is not None:
            return state.status()
        runtime = self.model_runner._slames_online
        return {"state": "idle", "rank": runtime.rank, "active": runtime.enabled, "pid": os.getpid()}

    def slames_tile_profile_stop(self):
        state = getattr(self.model_runner, "_slames_tile_capture", None)
        if state is not None and state.state in ("waiting", "capturing"):
            if state.current is not None:
                raise RuntimeError("Finish the current Target/Draft cycle before stopping")
            state.fail("Capture stopped before 30 complete eligible cycles")
        return self.slames_tile_profile_status()

    def slames_restored_control(self, request):
        runner = self.model_runner
        action = json.loads(request)
        if action["action"] == "switch":
            if action.get("active") is not True or runner._slames_online.enabled:
                raise ValueError("Only one switch from baseline to skip50 is allowed")
            if self.slames_tile_profile_status()["state"] in ("waiting", "capturing"):
                raise RuntimeError("Stop or complete the current capture before switching")
        result = super().slames_restored_control(request)
        if action["action"] in ("inspect", "switch"):
            result.update(graph_inventory(runner), native_expert_counts=True)
        return result
