"""Summarize paired HTTP/SSE waves with the historical plateau definition."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from plateau import analyze_wave, load


def describe(values):
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values),
        "sample_variance": statistics.variance(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    analysis = root / "analysis"
    analysis.mkdir(exist_ok=True)
    cases, waves = {}, []
    for arm in ("disabled", "skip50"):
        for wave in range(1, 11):
            old = analyze_wave(root / arm, wave)
            directory = root / arm / f"wave_{wave:02d}"
            data = load(directory / "result.json")
            assert data["spec_decode_draft_tokens"] == (
                7 * data["spec_decode_num_drafts"]
            )
            assert abs(
                data["spec_decode_acceptance_length"]
                - 1
                - data["spec_decode_accepted_tokens"] / data["spec_decode_num_drafts"]
            ) < 1e-8
            reports = load(directory / "routing.json")
            assert len(reports) == 8
            assert all(r["bad_routes"] == 0 for r in reports)
            phase_experts = {}
            rows, skipped = 0, 0
            for index, phase in enumerate(("prefill", "decode")):
                count = sum(v[index] for r in reports for v in r["phase_rows"])
                q = sum(v[index] for r in reports for v in r["phase_skipped"])
                if arm == "disabled":
                    assert count == q == 0
                else:
                    assert count > 0 and q > 0
                phase_experts[phase] = 6 - q / count if count else 6
                rows += count
                skipped += q
            all_ready_ms = (
                max(ts[0] for ts in data["chunk_timestamps"])
                - min(data["start_times"])
            ) * 1000
            metrics = {
                "wave_seconds": data["duration"],
                "output_tokens_per_second": data["output_throughput"],
                "ttft_mean_ms": data["mean_ttft_ms"],
                "tpot_mean_ms": data["mean_tpot_ms"],
                "all_first_tokens_ready_ms": all_ready_ms,
                "plateau_tokens_per_second": old["decode"]["output_throughput_tps"],
                "plateau_tpot_ms": old["decode"]["tpot_token_weighted_ms"],
                "plateau_returned_tokens": old["decode"][
                    "mean_returned_tokens_including_bonus"
                ],
                "plateau_cycle_estimate_ms": old["decode"]["sse_mean_gap_ms"],
                "draft_acceptance_pct": data["spec_decode_acceptance_rate"],
                "acceptance_length": data["spec_decode_acceptance_length"],
                "avg_routed_experts": 6 - skipped / rows if rows else 6,
                "prefill_avg_routed_experts": phase_experts["prefill"],
                "decode_avg_routed_experts": phase_experts["decode"],
            }
            assert abs(
                metrics["plateau_cycle_estimate_ms"]
                - metrics["plateau_tpot_ms"] * metrics["plateau_returned_tokens"]
            ) < 1e-8
            waves.append(
                {
                    "arm": arm,
                    "wave": wave,
                    "metrics": metrics,
                    "route_rows": rows,
                    "skipped_assignments": skipped,
                    "window": old["window"],
                }
            )
        group = [w for w in waves if w["arm"] == arm]
        cases[arm] = {
            "metrics": {
                key: describe([w["metrics"][key] for w in group])
                for key in group[0]["metrics"]
            },
            "aggregate_output_tokens_per_second": 655360
            / sum(w["metrics"]["wave_seconds"] for w in group),
            "pooled_avg_routed_experts": (
                6
                - sum(w["skipped_assignments"] for w in group)
                / sum(w["route_rows"] for w in group)
                if arm == "skip50"
                else 6
            ),
        }
    for wave in range(1, 11):
        paths = [root / arm / f"wave_{wave:02d}" for arm in ("disabled", "skip50")]
        prompts = [load(p / "sampled_prompts.json") for p in paths]
        assert [r["prompt_sha256"] for r in prompts[0]] == [
            r["prompt_sha256"] for r in prompts[1]
        ]
    identities = [
        {r["rank"]: r["pid"] for r in load(root / name)}
        for name in ("worker_flags_initial.json", "worker_flags_final.json")
    ]
    assert identities[0] == identities[1]
    resources = [
        json.loads(line)
        for line in (root / "resource_history.jsonl").read_text().splitlines()
    ]
    for wave in waves:
        boundary = load(
            root / wave["arm"] / f"wave_{wave['wave']:02d}" / "workload_boundary.json"
        )
        samples = [
            r
            for r in resources
            if boundary["started_unix"] <= r["unix_time"] <= boundary["finished_unix"]
        ]
        assert samples and all(
            not r["foreign"] and r["probe_exit"] == r["docker_top_exit"] == 0
            for r in samples
        ), (wave["arm"], wave["wave"])
    result = {
        "cases": cases,
        "waves": waves,
        "same_worker_pids": identities[0],
        "resource_samples": len(resources),
        "gates_passed": True,
        "statistical_scope": (
            "Ten fixed, distinct prompt groups per arm, paired by wave. Equal wave "
            "means, sample variance ddof=1. Variation includes prompt differences. "
            "Platform uses complete SSE intervals within the all32-active window. "
            "SSE cycle estimates measure client arrival gaps. DSpark acceptance "
            "uses whole-wave server counters. No profiler in performance waves."
        ),
    }
    (analysis / "end_to_end_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (analysis / "wave_metrics.csv").open("w") as output:
        writer = csv.DictWriter(
            output, fieldnames=["arm", "wave", *waves[0]["metrics"]]
        )
        writer.writeheader()
        for wave in waves:
            writer.writerow(
                {"arm": wave["arm"], "wave": wave["wave"], **wave["metrics"]}
            )
    labels = (
        ("output_tokens_per_second", "整波输出吞吐，token/s"),
        ("ttft_mean_ms", "TTFT，ms"),
        ("tpot_mean_ms", "请求 TPOT，ms/token"),
        ("all_first_tokens_ready_ms", "全批首 token 就绪，ms"),
        ("plateau_tokens_per_second", "平台输出吞吐，token/s"),
        ("plateau_tpot_ms", "平台 TPOT，ms/token"),
        ("plateau_returned_tokens", "平台每次返回 token 数，含 bonus"),
        ("plateau_cycle_estimate_ms", "平台周期估算，ms"),
        ("draft_acceptance_pct", "DSpark draft 采信率，%"),
        ("acceptance_length", "DSpark 接受长度，含 bonus"),
        ("avg_routed_experts", "平均路由专家数"),
        ("prefill_avg_routed_experts", "Prefill 平均路由专家数"),
        ("decode_avg_routed_experts", "Decode 平均路由专家数"),
    )
    lines = [
        "# ShareGPT 十波端到端结果",
        "",
        "同一 Docker、同一常驻服务和 8 个 worker。"
        "TP8/EP8、DSpark7、异步调度、Attention 多流重叠、FULL_DECODE_ONLY。"
        "每组复用 320 条 ShareGPT，10 波×32 请求，每条固定输出 2048 token，"
        "temperature=0、seed=42、ignore_eos=true、min_tokens=0。"
        "各组预热 32 条×256 token，各波前重置 prefix cache。"
        "动态组为冻结逐层 skip50 阈值，phase=both，保留共享专家和 draft 计算。",
        "",
        "全部正式计时关闭 profiler。每行先逐波计算，再对 10 波等权平均。"
        "± 后是轮间样本标准差，s² 是样本方差，分母为 9。"
        "10 波的提示词组不同，方差同时包含样本组差异。",
        "",
        "| 指标 | Baseline 均值 ± σ | s² | 动态均值 ± σ | s² | 动态相对变化 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in labels:
        a, b = [cases[arm]["metrics"][key] for arm in ("disabled", "skip50")]
        lines.append(
            f"| {label} | {a['mean']:.4f} ± {a['sample_std']:.4f} | "
            f"{a['sample_variance']:.6f} | {b['mean']:.4f} ± "
            f"{b['sample_std']:.4f} | {b['sample_variance']:.6f} | "
            f"{100 * (b['mean'] / a['mean'] - 1):+.2f}% |"
        )
    aggregate = [
        cases[arm]["aggregate_output_tokens_per_second"]
        for arm in ("disabled", "skip50")
    ]
    lines += [
        "",
        f"合并总输出/各波耗时之和的吞吐为 {aggregate[0]:.4f} → "
        f"{aggregate[1]:.4f} token/s，变化 "
        f"{100 * (aggregate[1] / aggregate[0] - 1):+.2f}%。",
        "",
        "平台窗口从 32 请求全部观察到首 token 开始，到最早请求结束之前。"
        "平台 TPOT 按窗口内完整 SSE 间隔的时间总和/真实返回 token 总数计算。"
        "逐波验证 平台TPOT×同窗口平均返回长度=平均SSE间隔，"
        "然后跨波求平均。该周期是客户端到达间隔估算。"
        "DSpark 采信率和接受长度来自整波服务计数，包含生成入口和尾段。"
        "平台建立时间通过全批首 token 就绪展示，TTFT 使用每条请求 HTTP 起点。",
        "",
        "逐层专家统计在各波正式计时结束后读回。专家均值先逐波计算再等权平均，"
        "另有 1 个共享专家。无效路由为 0。640 条正式请求全部完成，"
        "每条真实 token 数为 2048，同 wave 提示词哈希逐项匹配，"
        "两组 worker PID 一致，各正式波次资源监控均未观察到外部进程占用选定设备。",
        "",
        "原始结果位于本实验目录 disabled/wave_01…10 和 "
        "skip50/wave_01…10，包含 SSE 时间线、服务计数、专家统计与运行边界。"
        "",
    ]
    (analysis / "END_TO_END_REPORT.md").write_text("\n".join(lines))
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
