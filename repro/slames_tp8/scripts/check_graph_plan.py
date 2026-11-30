"""Verify exact-shape graph descriptor selection using the frozen CPU planner."""

import json
import os
import sys
from types import SimpleNamespace

from serve import ROOT, TIERS, build_spec


def main():
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, os.environ["VLLM_DIR"])
    os.environ.setdefault("SLAMES_STATIC_PLACEMENT", str(ROOT / "layouts/identity.json"))
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

    all_shapes = {}
    for capacity in TIERS:
        _, argv, _ = build_spec(ROOT / "sessions/cpu_check", 19028, capacity)
        config = SimpleNamespace(**json.loads(argv[argv.index("--compilation-config") + 1]))
        shapes = {}
        for name, width in (("target", 8), ("draft", 7)):
            manager = CudaGraphManager.__new__(CudaGraphManager)
            manager.compilation_config = config
            manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            manager.decode_query_len = width
            manager.max_num_reqs = capacity
            manager.vllm_config = SimpleNamespace(speculative_config=None)
            manager.varlen_decode = False
            manager.lora_capture_cases = [0]
            manager.ubatch_runner = None
            manager._capture_descs = {}
            manager._candidates = {}
            manager._lora_dispatch_map = {}
            manager._max_lora_case = 0
            manager._init_candidates()
            manager._graphs_captured = True
            shapes[name] = []
            for concurrency in (size for size in TIERS if size <= capacity):
                rows = width * concurrency
                descriptor = manager.dispatch(concurrency, rows, width, 0)
                if (descriptor.cg_mode, descriptor.num_reqs, descriptor.num_tokens) != (
                    CUDAGraphMode.FULL, concurrency, rows
                ):
                    raise RuntimeError(f"{name} C{concurrency} selects {descriptor}")
                shapes[name].append(rows)
        all_shapes[capacity] = shapes
    print(json.dumps({"scope": "CPU descriptor selection", "capacities": all_shapes}, indent=2))


if __name__ == "__main__":
    main()
