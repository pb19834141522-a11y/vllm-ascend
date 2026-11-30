"""Check actual graph replays against the same eager gold-token trajectory."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .data import ROOT
from .execution_acceptance import worker_arm, worker_compare, worker_finish
from .io import read_jsonl, write_json
from .rpc import call


def worker_graph_probe(worker, action):
    runner = worker.model_runner
    manager = runner.cudagraph_manager
    if action == "arm":
        if hasattr(manager, "_slames_probe"):
            raise ValueError("Graph replay probe already armed")
        state = {"original": manager.run_fullgraph, "calls": 0, "sizes": {}}

        def replay(desc, *args, **kwargs):
            result = state["original"](desc, *args, **kwargs)
            state["calls"] += 1
            size = str(desc.num_tokens)
            state["sizes"][size] = state["sizes"].get(size, 0) + 1
            return result

        manager._slames_probe = state
        manager.run_fullgraph = replay
        draft = getattr(runner.speculator, "query_cudagraph_manager", None)
        if draft is not None:
            state["draft_manager"] = draft
            state["draft_original"] = draft.run_fullgraph
            state["draft_calls"] = 0

            def draft_replay(*args, **kwargs):
                result = state["draft_original"](*args, **kwargs)
                state["draft_calls"] += 1
                return result

            draft.run_fullgraph = draft_replay
        return {"armed": True}
    if action != "finish":
        raise ValueError("Unknown graph probe action")
    state = manager._slames_probe
    manager.run_fullgraph = state["original"]
    if "draft_manager" in state:
        state["draft_manager"].run_fullgraph = state["draft_original"]
    del manager._slames_probe
    return {
        "calls": state["calls"],
        "sizes": state["sizes"],
        "draft_calls": state.get("draft_calls", 0),
    }


def run(llm, output, samples, directory):
    from vllm import SamplingParams

    directory = Path(directory)
    reports = []
    for sample in samples[:8]:
        sid, p = sample["sample_id"], sample["prompt_len"]
        answer = sample["full_token_ids"][p:]
        target = directory / sid
        target.mkdir(parents=True, exist_ok=False)
        llm.collective_rpc("slames_online_report", args=(True,))
        call(llm, worker_graph_probe, args=("arm",))
        call(llm, worker_arm, args=(sample, str(target / "incremental.pt")))
        generated = llm.generate(
            [{"prompt_token_ids": sample["prompt_token_ids"]}],
            SamplingParams(
                temperature=0, seed=0, max_tokens=len(answer) + 1, ignore_eos=True
            ),
            use_tqdm=False,
        )
        captured = call(llm, worker_finish)
        probes = call(llm, worker_graph_probe, args=("finish",))
        states = llm.collective_rpc("slames_online_report", args=(True,))
        if list(generated[0].outputs[0].token_ids)[:-1] != answer:
            raise ValueError("Graph acceptance left the gold trajectory")
        if any(s["calls"] != len(answer) for s in probes):
            raise ValueError(
                "Expected every gold decode input to use a real graph replay"
            )
        histogram = np.asarray([s["histogram"] for s in states]).sum(0)
        eager = output / "phase_acceptance/both" / sid / "bucket"
        expected = json.loads((eager / "statistics.json").read_text())["histogram"]
        compared = call(
            llm,
            worker_compare,
            args=(
                str(eager / "incremental.pt"),
                str(target / "incremental.pt"),
                sample,
                str(target / "distances.pt"),
            ),
        )
        record = {
            "sample_id": sid,
            "comparison": compared[0],
            "graphs": probes,
            "capture": captured,
            "histogram": histogram.tolist(),
            "histogram_exact": bool(np.array_equal(histogram, expected)),
        }
        reports.append(record)
        write_json(directory / "summary.json", {"samples": reports})
        if any(s["bad_routes"] for s in states):
            raise ValueError("Graph execution observed invalid native routes")
        if not record["histogram_exact"]:
            raise ValueError(
                "Graph/eager routing counts differ; investigate masks and padding"
            )
        if not all(c["technical_tolerance_passed"] for c in compared):
            raise ValueError("Graph/eager numerical differences require investigation")
    write_json(
        directory / "summary.json",
        {"samples": reports, "passed": True, "actual_replays_verified": True},
    )
    return {"graph_acceptance_passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "run.json").exists():
        raise FileExistsError("Use a new graph acceptance session")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "status.json", {"phase": "loading"})
    engine = json.loads(
        (ROOT / "configs/baseline_capture_deterministic_diagnostic.json").read_text()
    )
    engine.update(
        {
            "enforce_eager": False,
            "worker_cls": "slames_baseline.prepared_worker.PreparedNPUWorker",
            "compilation_config": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32],
            },
        }
    )
    engine["additional_config"].update(
        {
            "ascend_compilation_config": {
                "enable_npugraph_ex": True,
                "enable_static_kernel": False,
            },
            "slames_config": {
                "enabled": True,
                "diagnostics": True,
                "phase": "both",
                "thresholds_path": str(
                    args.experiment_output / "thresholds/skip_50.json"
                ),
            },
        }
    )
    from vllm import LLM

    llm = LLM(**engine)
    try:
        write_json(
            args.output / "run.json",
            {"engine": engine, "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"]},
        )
        write_json(args.output / "status.json", {"phase": "graph_acceptance_running"})
        samples = read_jsonl(ROOT / "data/calibration.jsonl")
        try:
            # The CLI executes this file as __main__. Import the canonical
            # module so structured worker controls carry its registered name.
            from .graph_acceptance import run as run_check

            result = run_check(
                llm, args.experiment_output, samples, args.output / "acceptance"
            )
            write_json(
                args.output / "status.json",
                {"phase": "graph_acceptance_complete", **result},
            )
        except Exception as error:
            import traceback

            write_json(
                args.output / "status.json",
                {
                    "phase": "graph_acceptance_failed",
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                },
            )
        # Keep this model available while subsequent experiment drivers are prepared.
        from .continuation import continue_if_requested

        continue_if_requested(llm, args.output, samples)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == "__main__":
    main()
