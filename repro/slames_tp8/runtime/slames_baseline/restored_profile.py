"""Idle-only HTTP RPC controls for the restored native-performance service."""

import inspect
import json
import os

from .integration import SlamesBaselineWorkerExtension


class RestoredProfileWorkerExtension(SlamesBaselineWorkerExtension):
    def slames_restored_control(self, request):
        import torch

        from vllm.distributed import get_tensor_model_parallel_rank

        request = json.loads(request)
        action = request["action"]
        runner = self.model_runner
        runtime = runner._slames_online
        if action in ("replay_arm", "replay_save"):
            recorder = runtime.load_recorder
            if recorder is None or recorder.replay is None:
                raise RuntimeError("slames_replay_config is not enabled")
            if recorder.in_execute:
                raise RuntimeError("Replay controls require idle workers")
            if action == "replay_arm" and not recorder.armed:
                raise RuntimeError("Arm load metadata before selecting a real replay input")
            result = recorder.replay.control(action.removeprefix("replay_"), request.get("label"), request.get("requests"))
        elif action in ("load_arm", "load_finish", "load_status"):
            if runtime.load_recorder is None:
                raise RuntimeError("slames_load_config is not enabled in this service")
            result = runtime.load_recorder.control(action.removeprefix("load_"), request.get("label"))
        elif action == "switch":
            from .matched_profile import worker_control

            result = worker_control(
                self, "switch", {"active": request["active"], "implementation": "fused"}
            )
        elif action == "flags":
            result = self.slames_diagnostic_determinism(False, True)
        elif action == "reset":
            if runtime.load_recorder is not None and runtime.load_recorder.armed:
                raise RuntimeError("Finish expert-load collection before resetting policy counters")
            runtime.reset_statistics()
            result = {"reset": True}
        elif action == "report":
            result = runtime.report(reset=False)
        elif action == "inspect":
            result = {}
        else:
            raise ValueError(f"Unknown restored-profile action: {action}")
        result.update(
            pid=os.getpid(),
            rank=get_tensor_model_parallel_rank(),
            active=runtime.enabled,
            phase=runtime.config.phase,
            runtime_source=inspect.getfile(type(runtime)),
            extension_source=__file__,
            load_recorder_installed=getattr(runtime, 'load_recorder', None) is not None,
            replay_capture_installed=(getattr(runtime, 'load_recorder', None) is not None
                                      and runtime.load_recorder.replay is not None),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            attention_overlap=[
                m.v41_impl.multistream_dsv4_dsa_overlap
                for m in runner.model.modules()
                if type(m).__name__ == "DeepseekV41Attention"
            ],
        )
        return result
