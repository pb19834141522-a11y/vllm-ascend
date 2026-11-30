"""Prepare worker imports while the preceding experiment retains its model."""

import os
import time
from pathlib import Path

from vllm_ascend.worker.worker import NPUWorker

from .io import write_json


class PreparedNPUWorker(NPUWorker):
    def init_device(self):
        gate = os.environ.get("SLAMES_PREPARE_GATE")
        if gate:
            directory = Path(gate)
            write_json(
                directory / f"rank_{self.rank:02d}.json",
                {"pid": os.getpid(), "rank": self.rank, "ready_at_unix": time.time()},
            )
            deadline = time.monotonic() + 900
            while not (directory / "admitted.json").exists():
                if (directory / "cancel.json").exists():
                    raise RuntimeError("Prepared model launch was cancelled")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Prepared worker admission exceeded 900 seconds")
                time.sleep(0.2)
        return super().init_device()
