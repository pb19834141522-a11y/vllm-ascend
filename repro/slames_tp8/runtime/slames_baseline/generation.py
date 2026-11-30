"""Run one frozen configuration with durable QA records and fixed-work timing."""

import argparse
import os
import time
import traceback
from pathlib import Path

from .data import ROOT
from .evaluation import (
    configurations,
    engine_config,
    question_record,
    serializable,
    summarize_questions,
)
from .io import read_jsonl, write_json, write_jsonl
from .route_statistics import aggregate as aggregate_routes


def routing_summary(states):
    enabled = [s for s in states if s["enabled"]]
    if not enabled:
        return {"enabled": False, "actual_skip_rate": 0.0, "worker_reports": states}
    if len(enabled) != 8 or any(s["bad_routes"] for s in enabled):
        raise ValueError("Invalid native routes or incomplete TP statistics")
    rows, skipped_rows, histogram = aggregate_routes(enabled)
    counts, skipped = rows.sum(0), skipped_rows.sum(0)
    return {
        "enabled": True,
        "histogram": histogram.tolist() if histogram is not None else None,
        "phase_rows": rows.tolist(),
        "phase_skipped": skipped_rows.tolist(),
        "actual_skip_rate": float(skipped.sum() / (6 * counts.sum())),
        "phase_skip_rates": [
            float(s / (6 * n)) if n else None
            for s, n in zip(skipped, counts, strict=True)
        ],
        "bad_routes": 0,
        "worker_reports": states,
    }


def request_mapping(llm, identities, samples):
    # enqueue() returns internal IDs, whereas RequestOutput deliberately
    # restores the original externally supplied ID. Never infer this by
    # splitting on a dash: externally supplied IDs can themselves contain it.
    states = llm.llm_engine.output_processor.request_states
    mapping = {}
    for identity, sample in zip(identities, samples, strict=True):
        state = states[identity]
        if list(state.prompt_token_ids) != sample["prompt_token_ids"]:
            raise ValueError("Queued question metadata does not match its sample")
        if state.external_req_id in mapping:
            raise ValueError("Duplicate external request identifier")
        mapping[state.external_req_id] = sample
    return mapping


def quality(llm, directory, split, session, condition, attempt=1):
    from vllm import SamplingParams

    samples = read_jsonl(ROOT / f"data/{split}.jsonl")
    directory = Path(directory)
    rows, completed = [], set()
    llm.collective_rpc("slames_online_report", args=(True,))
    before = serializable(llm.get_metrics())
    params = SamplingParams(temperature=0, seed=0, max_tokens=8192, ignore_eos=False)
    # Only question prompts cross the engine boundary. Gold answers remain in
    # host-side scoring metadata and never enter a free-generation request.
    ids = llm.enqueue(
        [{"prompt_token_ids": s["prompt_token_ids"]} for s in samples],
        params,
        use_tqdm=False,
    )
    mapping = request_mapping(llm, ids, samples)
    start, heartbeat = time.perf_counter(), 0.0
    try:
        while llm.llm_engine.has_unfinished_requests():
            results = llm.llm_engine.step()
            for result in results:
                if not result.finished:
                    continue
                if result.request_id in completed:
                    raise ValueError("A QA completed more than once")
                record = question_record(
                    mapping[result.request_id], result, attempt=attempt
                )
                write_json(
                    directory / "questions" / f"{record['sample_id']}.json", record
                )
                rows.append(record)
                completed.add(result.request_id)
                if result.metrics is not None and result.metrics.is_corrupted:
                    raise ValueError("Generation produced non-finite logits")
            now = time.perf_counter()
            if results or now - heartbeat >= 5:
                state = {
                    "phase": "quality_running",
                    "condition": condition,
                    "split": split,
                    "completed": len(rows),
                    "total": len(samples),
                    "elapsed_seconds": now - start,
                }
                write_json(session / "status.json", state)
                write_json(directory / "progress.json", state)
                heartbeat = now
    except Exception as error:
        for identity, sample in mapping.items():
            if identity not in completed:
                record = question_record(
                    sample, None, attempt=attempt, error=str(error)
                )
                write_json(
                    directory / "questions" / f"{record['sample_id']}.json", record
                )
                rows.append(record)
        write_jsonl(
            directory / "questions.jsonl", sorted(rows, key=lambda r: r["source_row"])
        )
        write_json(
            directory / "summary.json",
            {
                **summarize_questions(rows, len(samples)),
                "interrupted": True,
                "error": str(error),
            },
        )
        raise
    seconds = time.perf_counter() - start
    states = llm.collective_rpc("slames_online_report", args=(True,))
    stats = routing_summary(states)
    ordered = {r["sample_id"]: r for r in rows}
    rows = [ordered[s["sample_id"]] for s in samples]
    write_jsonl(directory / "questions.jsonl", rows)
    summary = {
        **summarize_questions(rows, len(samples)),
        "wall_seconds": seconds,
        "observational_output_tokens_per_second": sum(
            r.get("output_tokens", 0) for r in rows
        )
        / seconds,
        "routing": stats,
        "metrics_before": before,
        "metrics_after": serializable(llm.get_metrics()),
        "sampling": {
            "temperature": 0,
            "seed": 0,
            "max_tokens": 8192,
            "ignore_eos": False,
        },
        "gold_answer_in_request": False,
    }
    write_json(directory / "summary.json", summary)
    return summary


def recover_recording(llm, output, samples, session):
    """Retry the initial recorder failure once, retaining its complete records."""
    session = Path(session)
    previous = session / "quality"
    archived = session / "quality_attempt_1_request_id_error"
    if archived.exists():
        raise FileExistsError("The initial recorder attempt has already been retried")
    states = llm.llm_engine.output_processor.request_states
    llm.llm_engine.abort_request(list(states), internal=True)
    previous.rename(archived)
    write_json(
        session / "recording_recovery.json",
        {
            "reason": "Internal enqueue IDs differ from external output IDs",
            "original_records": str(archived),
            "retry": 1,
            "same_model_parameters_and_prompts": True,
            "thresholds_unchanged": True,
        },
    )
    condition = next(c for c in configurations() if c["name"] == "ordinary_baseline")
    summaries = {}
    for split in ("calibration", "validation"):
        summaries[split] = quality(
            llm,
            session / "quality" / split,
            split,
            session,
            condition,
            attempt=2 if split == "calibration" else 1,
        )
    write_json(
        session / "status.json",
        {"phase": "performance_running", "condition": condition},
    )
    from .performance import run as run_performance

    performance = run_performance(llm, session / "performance", condition)
    write_json(
        session / "result.json",
        {
            "condition": condition,
            "quality": summaries,
            "performance": performance,
            "phase": "complete",
        },
    )
    write_json(
        session / "status.json",
        {"phase": "configuration_complete", "condition": condition},
    )
    return {"configuration_recovery_complete": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment-output", type=Path, required=True)
    parser.add_argument(
        "--condition", required=True, choices=[c["name"] for c in configurations()]
    )
    args = parser.parse_args()
    if (args.output / "run.json").exists():
        raise FileExistsError("Each quality configuration requires a fresh process")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "status.json", {"phase": "loading", "condition": args.condition}
    )
    condition = next(c for c in configurations() if c["name"] == args.condition)
    engine = engine_config(args.experiment_output, condition)
    from .run_provenance import capture

    capture(args.output)
    from vllm import LLM, SamplingParams

    llm = LLM(**engine)
    try:
        write_json(
            args.output / "run.json",
            {
                "condition": condition,
                "engine": engine,
                "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
            },
        )
        try:
            from .generation_acceptance import run as check_generation

            write_json(
                args.output / "status.json",
                {"phase": "generation_acceptance_running", "condition": condition},
            )
            check_generation(
                llm,
                args.experiment_output,
                read_jsonl(ROOT / "data/calibration.jsonl"),
                args.output,
                condition,
            )
            write_json(
                args.output / "status.json",
                {"phase": "warming_up", "condition": condition},
            )
            warmup = read_jsonl(ROOT / "data/warmup.jsonl")
            llm.generate(
                [{"prompt_token_ids": s["prompt_token_ids"]} for s in warmup],
                SamplingParams(temperature=0, seed=0, max_tokens=32, ignore_eos=False),
                use_tqdm=False,
            )
            summaries = {}
            for split in ("calibration", "validation"):
                summaries[split] = quality(
                    llm, args.output / "quality" / split, split, args.output, condition
                )
            write_json(
                args.output / "status.json",
                {"phase": "performance_running", "condition": condition},
            )
            from .performance import run as run_performance

            performance = run_performance(llm, args.output / "performance", condition)
            write_json(
                args.output / "result.json",
                {
                    "condition": condition,
                    "quality": summaries,
                    "performance": performance,
                    "phase": "complete",
                },
            )
            write_json(
                args.output / "status.json",
                {"phase": "configuration_complete", "condition": condition},
            )
        except Exception as error:
            write_json(
                args.output / "status.json",
                {
                    "phase": "configuration_failed",
                    "condition": condition,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "model_retained_for_investigation": True,
                },
            )
        from .continuation import continue_if_requested

        continue_if_requested(
            llm, args.output, read_jsonl(ROOT / "data/calibration.jsonl")
        )
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=10)


if __name__ == "__main__":
    main()
