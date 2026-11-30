"""Recompute paired QA uncertainty and the experiment report from durable files."""
# Report paragraphs and Markdown table rows are kept as complete string literals.
# ruff: noqa: E501

import argparse
import json
from pathlib import Path

import numpy as np

from .data import ROOT
from .evaluation import configurations
from .io import read_jsonl, write_json
from .route_statistics import aggregate as aggregate_routes


def paired_bootstrap(reference, candidate, repetitions=10000, seed=0):
    if len(reference) != len(candidate) or not len(reference):
        raise ValueError("Paired analysis requires the same nonempty QA set")
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    draws = np.random.default_rng(seed).integers(
        0, len(reference), size=(repetitions, len(reference))
    )
    delta = candidate - reference
    distribution = delta[draws].mean(1)
    return {
        "accuracy_delta": float(delta.mean()),
        "paired_ci95": np.quantile(distribution, [0.025, 0.975]).tolist(),
        "regressions": int(((reference == 1) & (candidate == 0)).sum()),
        "improvements": int(((reference == 0) & (candidate == 1)).sum()),
        "repetitions": repetitions,
        "seed": seed,
    }


def aligned_answers(directory, split):
    rows = read_jsonl(directory / "quality" / split / "questions.jsonl")
    expected = read_jsonl(ROOT / f"data/{split}.jsonl")
    mapping = {r["sample_id"]: r for r in rows}
    if len(rows) != 100 or set(mapping) != {s["sample_id"] for s in expected}:
        raise ValueError("QA pairing or denominator differs from the frozen split")
    return [mapping[s["sample_id"]]["correct"] for s in expected]


def generate(experiment):
    experiment = Path(experiment)
    evaluation = experiment / "evaluation_20261106"
    available, quality_rows, performance_rows = [], [], []
    for condition in configurations():
        directory = evaluation / condition["name"]
        result = directory / "result.json"
        if not result.exists():
            continue
        recorded = json.loads(result.read_text())
        if recorded.get("phase") != "complete":
            continue
        available.append(condition["name"])
        baseline_name = (
            "dspark_baseline" if condition["speculative"] else "ordinary_baseline"
        )
        baseline_dir = evaluation / baseline_name
        for split in ("calibration", "validation"):
            candidate = aligned_answers(directory, split)
            reference = aligned_answers(baseline_dir, split)
            summary = recorded["quality"][split]
            quality_rows.append(
                {
                    "condition": condition["name"],
                    "split": split,
                    "accuracy": float(np.mean(candidate)),
                    "actual_skip_rate": summary["routing"]["actual_skip_rate"],
                    "phase_skip_rates": summary["routing"].get(
                        "phase_skip_rates", [0.0, 0.0]
                    ),
                    "failed": summary["failed"],
                    "truncated": summary["truncated"],
                    **paired_bootstrap(reference, candidate),
                }
            )
        perf = json.loads((directory / "performance/summary.json").read_text())
        for case in perf["cases"]:
            baseline_perf = json.loads(
                (baseline_dir / "performance/summary.json").read_text()
            )
            baseline_case = next(
                c
                for c in baseline_perf["cases"]
                if c["input_tokens"] == case["input_tokens"]
                and c["concurrency"] == case["concurrency"]
            )
            rate = case["median_output_tokens_per_second"]
            skipped, total = 0, 0
            for repetition in case["repetitions"]:
                for worker in repetition["routing"]:
                    if worker.get("enabled"):
                        rows, skipped_rows, _ = aggregate_routes([worker])
                        skipped += int(skipped_rows.sum())
                        total += int(rows.sum()) * 6
            performance_rows.append(
                {
                    "condition": condition["name"],
                    "input_tokens": case["input_tokens"],
                    "concurrency": case["concurrency"],
                    "median_output_tokens_per_second": rate,
                    "min_output_tokens_per_second": case[
                        "min_output_tokens_per_second"
                    ],
                    "max_output_tokens_per_second": case[
                        "max_output_tokens_per_second"
                    ],
                    "actual_skip_rate": skipped / total if total else 0.0,
                    "speedup_over_same_speculation_baseline": rate
                    / baseline_case["median_output_tokens_per_second"],
                }
            )
    report = {
        "complete": len(available) == 20,
        "completed_conditions": available,
        "quality": quality_rows,
        "performance": performance_rows,
        "uncertainty": "QA-paired bootstrap, seed 0, 10000 draws; exploratory independent validation n=100",
        "calibration_cost_is_not_end_to_end_kl": True,
        "same_target_label_is_not_same_actual_compute": True,
    }
    write_json(experiment / "analysis/results.json", report)
    lines = [
        "# dsv4.1-flash 专家跳过实验",
        "",
        f"已完成配置：{len(available)}／20。"
        + (
            "全部矩阵完成。"
            if report["complete"]
            else "当前为阶段报告，未完成的配置不参与比较。"
        ),
        "",
        "100 条 Prompt＋标准答案用于校准和搜索；另留 100 条数据只做独立验证。自由生成输入仅含问题。",
        "",
        "## 校准结果",
        "",
        "| 目标跳过率 | 校准实际跳过率 | 答案预测位置平均 KL |",
        "|---|---|---|",
    ]
    for rate in (25, 50, 75):
        artifact = json.loads((experiment / f"thresholds/skip_{rate}.json").read_text())
        # Artifacts record the selected candidate's real result. Use its
        # explicit schema rather than silently substituting a target budget.
        actual = artifact["actual_calibration_skip_rate"]
        kl = artifact["answer_kl_mean"]
        lines.append(f"| {rate}% | {100 * actual:.4f}% | {kl:.8f} |")
    lines.extend(
        [
            "",
            "局部测量保留逐 token、逐层、跳过 1～6 个专家的损伤；搜索先按该 token 的路由权重确定实际跳过数，再查其对应实测损伤。层级 c、d、S 与新增的逐 token 匹配搜索代价分开保存。该代理代价不能替代端到端 KL 或自由生成质量。",
            "",
            "原生 Router 在一个校准位置返回全零权重；已通过独立重复确认来源，保持原算子和权重，对全零质量位置采用零跳过。",
            "",
            "完整 Prefill 与逐 token Decode 的最终表示存在原生形状效应；相同形状重复可复现，差异已定位到 Engram 的 BF16 投影。该比较超过预设技术阈值的事实保留，未声明两条执行路径等价。实际保留桶与零权重参考、阶段控制及图重放另行验证。",
            "",
            "## 生成质量",
            "",
            "独立验证集不用于选择阈值。下表的跳过率统计所有真实目标模型分配；DSpark 包括被验证和重算的候选位置。各阶段采用同一目标标签时，实际计算预算可能不同。",
            "",
            "| 配置 | 数据集 | 准确率 | 对应基线差值及 95% 区间 | 实际跳过率 | 失败／截断 |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in quality_rows:
        low, high = row["paired_ci95"]
        lines.append(
            f"| {row['condition']} | {row['split']} | {100 * row['accuracy']:.1f}% | {100 * row['accuracy_delta']:+.1f} pp [{100 * low:+.1f}, {100 * high:+.1f}] | {100 * row['actual_skip_rate']:.2f}% | {row['failed']}／{row['truncated']} |"
        )
    lines.extend(
        [
            "",
            "准确率分母固定为 100，失败和截断均保留。100 条独立验证只提供探索性证据，不用于严格等效或普遍泛化结论。",
            "",
            "## 固定工作量速度",
            "",
            "输出固定 128 token，ignore_eos=true；并发 1／32 分别使用 8／64 个请求，每种条件重复三次。表中速度为三次中位数，相对同一投机状态、同卡新测基线。自然停止的质量任务吞吐不用于主要加速结论。",
            "",
            "| 配置 | 输入 token | 并发 | 输出 token/s | 相对速度 |",
            "|---|---|---|---|---|",
        ]
    )
    for row in performance_rows:
        lines.append(
            f"| {row['condition']} | {row['input_tokens']} | {row['concurrency']} | {row['median_output_tokens_per_second']:.2f} | {row['speedup_over_same_speculation_baseline']:.3f}× |"
        )
    lines.extend(
        [
            "",
            "设备事件保存目标执行和完整生成周期，重叠的异步分项不相加；纯 Decode 仅取无 Prefill 的引擎周期。混合周期和请求级 TTFT／TPOT 单独保留。代表性 profiling 在正式计时之后运行，结果不混入上述速度。专家分配减少与端到端提速分开报告。",
            "",
            "若 Decode 质量不佳，结论限定为本轮整序列校准的迁移效果；不自动追加 draft 轨迹校准或在线预测器。",
            "",
            "完整逐题结果、三次计时、逐层逐阶段分配直方图、异常和重试记录均保留在 evaluation_20261106 下。",
        ]
    )
    (experiment / "REPORT.md").write_text("\n".join(lines) + "\n")
    return {"report_complete": report["complete"], "conditions": len(available)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.experiment_output)))


if __name__ == "__main__":
    main()
