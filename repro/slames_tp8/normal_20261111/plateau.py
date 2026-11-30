"""Audit each full32 decode window and summarize the fixed320-prompt Baseline."""
import json
import statistics

def load(path):
    return json.loads(path.read_text())


def describe(values):
    values = list(values)
    return {"mean": statistics.fmean(values), "sample_std": statistics.stdev(values),
            "min": min(values), "max": max(values), "waves": len(values)}


def analyze_wave(root, wave):
    directory = root / f"wave_{wave:02d}"
    data = load(directory / "result.json")
    assert data["completed"] == 32 and data["failed"] == 0
    assert all(n == 2048 for n in data["output_lens"])
    assert not load(directory / "client_arguments.json")["profiler_enabled"]
    assert load(directory / "token_timeline_validation.json")["passed"]
    times, counts = data["chunk_timestamps"], data["chunk_token_counts"]
    left, right = max(ts[0] for ts in times), min(ts[-1] for ts in times)
    assert left < right
    rows, per_request = [], []
    for index, (ts, ns) in enumerate(zip(times, counts, strict=True)):
        assert len(ts) == len(ns) and sum(ns) == 2048
        assert all(b > a for a,b in zip(ts, ts[1:]))
        inside = [(a,b,n) for a,b,n in zip(ts,ts[1:],ns[1:]) if left <= a < b < right]
        assert inside
        ms = sum((b-a)*1000 for a,b,n in inside)
        tokens = sum(n for a,b,n in inside)
        per_request.append({"request_index": index, "intervals": len(inside),
                            "interval_duration_ms": ms, "tokens": tokens, "tpot_ms": ms/tokens})
        rows.extend(inside)
    duration_ms = sum((b-a)*1000 for a,b,n in rows)
    tokens = sum(n for a,b,n in rows)
    emitted = sum(n for ts,ns in zip(times,counts,strict=True)
                  for t,n in zip(ts,ns,strict=True) if left <= t < right)
    gap, length, tpot = duration_ms/len(rows), tokens/len(rows), duration_ms/tokens
    assert abs(tpot*length-gap) < 1e-8
    manifest = [r for r in load(root / "sample_manifest.json") if r["wave"] == wave]
    actual = load(directory / "sampled_prompts.json")
    assert [r["prompt_sha256"] for r in manifest] == [r["prompt_sha256"] for r in actual]
    boundary = load(directory / "workload_boundary.json")
    if wave < 10 and (root / f"wave_{wave+1:02d}/result.json").exists():
        next_data = load(root / f"wave_{wave+1:02d}/result.json")
        assert min(next_data["start_times"]) > max(ts[-1] for ts in times)
    report = {"wave": wave, "source": str(directory), "requests": 32, "profiler_enabled": False,
              "topk": 6, "output_tokens": data["total_output_tokens"],
              "window": {"left_perf_s": left, "right_perf_s_exclusive": right, "duration_s": right-left,
                         "all32_started_generating": True, "no_replacement_requests": True,
                         "first_request_start_perf_s": min(data["start_times"]),
                         "last_request_end_perf_s": max(ts[-1] for ts in times)},
              "decode": {"tpot_token_weighted_ms": tpot,
                         "tpot_request_equal_ms": statistics.fmean(r["tpot_ms"] for r in per_request),
                         "mean_returned_tokens_including_bonus": length, "sse_mean_gap_ms": gap,
                         "output_throughput_tps": emitted/(right-left), "window_emitted_tokens": emitted,
                         "complete_intervals": len(rows), "interval_output_tokens": tokens,
                         "interval_duration_ms_sum": duration_ms,
                         "interval_coverage_of_full32_window": duration_ms/(32*(right-left)*1000)},
              "whole": {k: data[k] for k in ("duration", "output_throughput", "mean_tpot_ms", "mean_ttft_ms",
                        "spec_decode_num_drafts", "spec_decode_draft_tokens", "spec_decode_accepted_tokens",
                        "spec_decode_acceptance_rate", "spec_decode_acceptance_length")},
              "boundary": boundary, "per_request_decode": per_request}
    (directory / "decode_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
