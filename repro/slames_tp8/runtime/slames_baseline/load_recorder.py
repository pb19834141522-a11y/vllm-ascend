"""Opt-in, per-target-step route histograms for the frozen TP8 SLaMES runtime.

Histograms describe routing decisions, not HCCL bytes or measured receiver work.
All eight source ranks must be joined using their recorded expert ownership maps.
"""

import functools
import faulthandler
import inspect
import json
import os
from pathlib import Path
import queue
import re
import signal
import threading
import time

import torch

from .load_ops import observe_load


class LoadRecorder:
    def __init__(self, runner, config, rank, phases):
        unknown = set(config) - {"enabled", "output_dir", "max_pending", "defer_export", "buffer_steps"}
        if unknown or config.get("enabled") is not True:
            raise ValueError("Invalid enabled slames_load_config")
        directory = Path(config["output_dir"]).resolve()
        if not directory.is_relative_to(Path("/home/p00948912")):
            raise ValueError("Load output must stay under /home/p00948912")
        pending = config.get("max_pending", 16)
        if type(pending) is not int or not 2 <= pending <= 64:
            raise ValueError("max_pending must be an integer in [2, 64]")
        self.runner, self.rank, self.phases = runner, rank, phases
        self.directory = directory
        self.experts, self.layer_count = 384, 40
        self.counts = torch.zeros((40, 2, 387), dtype=torch.int32, device=runner.device)
        self.views = tuple(tuple(layer.unbind(0)) for layer in self.counts.unbind(0))
        self.enabled = torch.zeros(1, dtype=torch.int32, device=runner.device)
        self.layers = {}
        self.armed = False
        self.in_execute = False
        self.error = None
        self.serial = 0
        self.metadata = None
        self.marker = None
        self.free = queue.Queue()
        self.pending = queue.Queue()
        self.npu = runner.device.type == "npu"
        self.deferred = config.get("defer_export", self.npu)
        self.buffer_steps = config.get("buffer_steps", 2048)
        if type(self.deferred) is not bool or type(self.buffer_steps) is not int or not 1 <= self.buffer_steps <= 4096:
            raise ValueError("Invalid deferred-export buffer configuration")
        self.device_log = None
        self.metadata_log = []
        for _ in range(0 if self.deferred else pending):
            cpu = torch.empty(self.counts.shape, dtype=self.counts.dtype,
                              device="cpu", pin_memory=self.npu)
            done = torch.npu.Event() if self.npu else None
            self.free.put((None, cpu, None, done))
        self.writer = None
        self.path = None
        from .fused_replay import create_replay_capture
        self.replay = create_replay_capture(runner, rank)
        self.hang_timeout = int(os.environ.get("SLAMES_LOAD_DEBUG_HANG_SECONDS", "0")) if rank == 0 else 0
        self.debug_sequence = 0
        if self.hang_timeout:
            self.directory.mkdir(parents=True, exist_ok=True)
            faulthandler.register(signal.SIGUSR2, all_threads=True, chain=False)

    def _debug_progress(self, stage, **extra):
        if not self.hang_timeout:
            return
        self.debug_sequence += 1
        row = dict(stage=stage, sequence=self.debug_sequence, time_ns=time.time_ns(),
                   window_step=self.serial, armed=self.armed, **extra)
        path = self.directory / "debug_progress.tp00.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row) + "\n")
        temporary.replace(path)

    def _debug_enter(self, stage):
        if self.hang_timeout:
            self._debug_progress(stage + "_enter")
            faulthandler.dump_traceback_later(self.hang_timeout, repeat=True)

    def _debug_exit(self, stage, failed):
        if self.hang_timeout:
            faulthandler.cancel_dump_traceback_later()
            self._debug_progress(stage + "_exit", failed=failed)

    def register_layer(self, layer, routed):
        if getattr(routed, "dynamic_eplb", False) or getattr(routed, "log2phy", None) is not None:
            raise ValueError("Load observations require static, unreplicated logical experts")
        if getattr(routed, "mix_placement", False):
            raise ValueError("Shared/routed expert mixing is not supported by this recorder")
        mapping = routed.ascend_expert_map
        if mapping is None or mapping.numel() != self.experts:
            raise ValueError("A complete global-to-local expert ownership map is required")
        values = mapping.detach().cpu().flatten().tolist()
        local = [v for v in values if v >= 0]
        if len(local) != 48 or sorted(local) != list(range(48)):
            raise ValueError("Expected 48 distinct local experts for TP8 EP8")
        self.layers[layer] = values
        if self.replay is not None:
            self.replay.register(layer, routed, values)

    def observe(self, ids, layer, local, offset, stage):
        observe_load(ids, self.phases, self.enabled, self.views[layer][stage],
                     local, offset, self.experts)

    def check(self):
        if self.error is not None:
            raise RuntimeError("Expert-load writer failed; do not use this window") from self.error

    def begin(self):
        self.check()
        self.in_execute = True
        self.metadata = None
        if self.replay is not None:
            self.replay.begin()
        self.enabled.fill_(int(self.armed))
        if self.armed:
            self.counts.zero_()

    def describe(self, batch, prompts):
        if not self.armed:
            return
        if self.metadata is not None:
            raise RuntimeError("Multiple target input batches in one recorded execution")
        self.serial += 1
        self.metadata = dict(
            step=self.serial, requests=int(batch.num_reqs),
            target_tokens=int(batch.num_tokens),
            padded_target_tokens=int(batch.num_tokens_after_padding),
            request_ids=list(batch.req_ids),
            scheduled_tokens=batch.num_scheduled_tokens.tolist(),
            computed_tokens=batch.num_computed_tokens_np.tolist(),
            prompt_lengths=prompts.tolist(),
            policy_active=self.runtime.enabled,
            begin_enqueue_time_ns=time.time_ns(),
        )
        if self.replay is not None:
            self.replay.prepare(self.metadata)
        self.marker = torch.profiler.record_function(f"slames_load_step/{self.serial}")
        self.marker.__enter__()
        if self.hang_timeout:
            (self.directory / "debug_last_target.tp00.json").write_text(json.dumps(self.metadata) + "\n")
            self._debug_progress("target_prepared", requests=self.metadata["requests"],
                                 target_tokens=self.metadata["target_tokens"],
                                 padded_target_tokens=self.metadata["padded_target_tokens"])

    def finish_step(self, failed=False):
        try:
            if self.replay is not None:
                self.replay.end(failed)
            if self.marker is not None:
                self.marker.__exit__(None, None, None)
                self.marker = None
            self.enabled.zero_()
            if not self.armed or self.metadata is None or failed:
                return
            self.check()
            self.metadata["end_enqueue_time_ns"] = time.time_ns()
            if self.deferred:
                if len(self.metadata_log) >= self.buffer_steps:
                    self.error = RuntimeError("Expert-load device buffer exhausted; window is invalid")
                    raise self.error
                self.device_log[len(self.metadata_log)].copy_(self.counts)
                self.metadata_log.append(self.metadata)
                return
            try:
                slot = self.free.get_nowait()
            except queue.Empty as error:
                raise RuntimeError("Expert-load snapshot queue is full; window is invalid") from error
            _, cpu, _, done = slot
            if self.npu:
                # Keep DMA on the runner's registered stream. Its FIFO order
                # protects this snapshot from the next counts.zero_(). CPU
                # writing still waits asynchronously in the writer thread.
                cpu.copy_(self.counts, non_blocking=True)
                done.record(torch.npu.current_stream(self.runner.device))
            else:
                cpu.copy_(self.counts)
            self.pending.put((slot, self.metadata))
        finally:
            self.in_execute = False

    def _write(self, output):
        while True:
            item = self.pending.get()
            if item is None:
                self.pending.task_done()
                return
            slot, metadata = item
            try:
                _, cpu, _, done = slot
                if done is not None:
                    done.synchronize()
                if self.error is None:
                    layers = []
                    for layer, pair in enumerate(cpu.tolist()):
                        before, after = pair
                        if before[384] != after[384] or before[385] or before[386] or after[386]:
                            raise ValueError("Invalid IDs or unmatched route observation rows")
                        if sum(before[:384]) != before[384] * 6:
                            raise ValueError("Native routes do not contain six assignments per row")
                        if sum(after[:384]) + after[385] != after[384] * 6:
                            raise ValueError("Retained plus skipped routes do not conserve assignments")
                        if any(a > b for b, a in zip(before[:384], after[:384])):
                            raise ValueError("Observation increased an expert's assignment count")
                        layers.append(dict(layer=layer, decode_positions=before[384],
                                           before=before[:384], after=after[:384],
                                           skipped=after[385]))
                        self.observed_positions[layer] += before[384]
                        self.observed_skipped[layer] += after[385]
                    output.write(json.dumps(dict(record="step", source_rank=self.rank,
                                                 **metadata, layers=layers)) + "\n")
                    output.flush()
            except BaseException as error:
                self.error = error
            finally:
                if not self.deferred:
                    self.free.put(slot)
                self.pending.task_done()

    def control(self, action, label=None):
        if action != "finish":
            self.check()
        if self.in_execute:
            raise RuntimeError("Load controls require an idle model worker")
        if action == "arm":
            if self.armed or set(self.layers) != set(range(40)):
                raise RuntimeError("Recorder already armed or layer registration incomplete")
            if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
                raise ValueError("A safe, explicit window label is required")
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / f"{label}.tp{self.rank:02d}.jsonl"
            self.output = self.path.open("x")
            self.runtime.reset_statistics()
            self.observed_positions = [0] * 40
            self.observed_skipped = [0] * 40
            self.metadata_log = []
            if self.deferred and self.device_log is None:
                self.device_log = torch.empty((self.buffer_steps, *self.counts.shape),
                                              dtype=self.counts.dtype, device=self.runner.device)
            self.output.write(json.dumps(dict(
                record="schema", version=1, window_label=label, source_rank=self.rank, tp_size=8, ep_size=8,
                experts=384, top_k=6, layers=40,
                policy_active=self.runtime.enabled, phase=self.runtime.config.phase,
                implementation=self.runtime.implementation,
                export_mode="after_window" if self.deferred else "async_per_step",
                buffer_steps=self.buffer_steps if self.deferred else None,
                counts_unit="token-expert assignments",
                semantics="source route histogram; receiver load reconstructed offline, not measured",
                layer_global_to_local={str(k): v for k, v in self.layers.items()},
            )) + "\n")
            self.output.flush()
            self.serial = 0
            self.writer = threading.Thread(target=self._write, args=(self.output,), daemon=True)
            self.writer.start()
            self.armed = True
        elif action == "finish":
            if not self.armed:
                raise RuntimeError("Recorder is not armed")
            self.armed = False
            self.enabled.zero_()
            if self.deferred:
                try:
                    if self.npu:
                        torch.npu.synchronize(self.runner.device)
                    for start in range(0, len(self.metadata_log), 16):
                        metadata = self.metadata_log[start:start + 16]
                        chunk = self.device_log[start:start + len(metadata)].cpu()
                        for i, row in enumerate(metadata):
                            self.pending.put(((None, chunk[i], None, None), row))
                except BaseException as error:
                    self.error = error
            self.pending.join()
            self.pending.put(None)
            self.writer.join()
            policy_checked = False
            if self.error is None and self.runtime.enabled and self.runtime.uses_compact:
                report = self.runtime.report(reset=False)
                policy_checked = (
                    [p[1] for p in report["phase_rows"]] == self.observed_positions
                    and [p[1] for p in report["phase_skipped"]] == self.observed_skipped
                )
                if not policy_checked:
                    self.error = ValueError("Observed load disagrees with SLaMES policy counters")
            self.output.write(json.dumps(dict(record="summary", source_rank=self.rank,
                                              steps=self.serial, complete=self.error is None,
                                              dropped_snapshots=0,
                                              policy_counters_checked=policy_checked,
                                              error=str(self.error) if self.error else None)) + "\n")
            self.output.close()
            self.check()
        elif action != "status":
            raise ValueError("Unknown load control")
        return dict(rank=self.rank, armed=self.armed, path=str(self.path) if self.path else None,
                    steps=self.serial, writer_error=None, dropped_snapshots=0)

    def install(self, runtime):
        self.runtime = runtime
        original = self.runner.execute_model
        signature = inspect.signature(original)

        @functools.wraps(original)
        @torch.inference_mode()
        def execute(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            dummy = bound.arguments.get("dummy_run", False) or bound.arguments.get("is_profile", False)
            if dummy:
                self.enabled.zero_()
                return original(*args, **kwargs)
            # Start before begin(): even the zero/fill enqueues can block when
            # earlier device work has stalled. The old timer missed this case.
            self._debug_enter("execute_model")
            failed = True
            completed = False
            try:
                self.begin()
                try:
                    result = original(*args, **kwargs)
                    failed = False
                finally:
                    self.finish_step(failed)
                completed = True
                return result
            finally:
                self._debug_exit("execute_model", not completed)

        self.runner.execute_model = execute
        sampling = getattr(self.runner, "sample_tokens", None)
        if self.hang_timeout and callable(sampling):
            @functools.wraps(sampling)
            def sample(*args, **kwargs):
                self._debug_enter("sample_tokens_draft")
                failed = True
                try:
                    output = sampling(*args, **kwargs)
                    failed = False
                    return output
                finally:
                    self._debug_exit("sample_tokens_draft", failed)
            self.runner.sample_tokens = sample


def create_recorder(runner, rank, phases):
    config = (runner.vllm_config.additional_config or {}).get("slames_load_config", {})
    if not config or config.get("enabled") is False:
        return None
    return LoadRecorder(runner, config, rank, phases)
