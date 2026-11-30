"""Report measured EP8 loads and fused durations for a static-placement suite."""

import argparse
from collections import defaultdict
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, quantiles


LAYOUTS = ("identity", "balanced", "hotspot24")
ARMS = ("baseline", "skip50")
RANKS = set(range(8))
LAYERS = set(range(40))


def read_matches(path):
    groups = defaultdict(dict)
    if path.is_file():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                size, step, layer, rank = (int(row[field]) for field in ("concurrency", "step", "layer", "rank"))
                arm = row["arm"]
                loads = int(row["assignments"])
                time = float(row["ffn_wall_us"])
                key = (size, arm, step, layer)
                if (size < 1 or step < 1 or layer not in LAYERS or rank not in RANKS or arm not in ARMS
                        or rank in groups[key] or loads < 0 or not isfinite(time) or time <= 0):
                    raise ValueError(f"Invalid or duplicate native timing row {key}, rank {rank} in {path}")
                groups[key][rank] = (loads, time)

    observations = defaultdict(dict)
    incomplete = defaultdict(int)
    for (size, arm, step, layer), ranks in groups.items():
        if ranks.keys() != RANKS:
            incomplete[size, arm] += 1
            continue
        loads, times = zip(*ranks.values())
        total = sum(loads)
        top6 = size * 8 * 6
        if total <= 0 or total > top6 or (arm == "baseline" and total != top6):
            raise ValueError(f"Invalid native load total {total} in {path} for C{size} {arm}, step {step}, layer {layer}")
        observations[size, arm][step, layer] = (max(loads) * len(RANKS) / total, max(times), mean(times))
    return observations, incomplete


def read_t2t(path):
    t2t = {}
    if path.is_file():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if (row["scope"] != "max_t2t_rank_per_step" or row["metric"] != "t2t_us"
                        or int(row["rank_count"]) != len(RANKS)):
                    continue
                size = int(row["concurrency"])
                values = {arm: float(row[arm]) / 1000 for arm in ARMS}
                if size in t2t or any(not isfinite(value) or value <= 0 for value in values.values()):
                    raise ValueError(f"Invalid or duplicate C{size} T2T value in {path}")
                t2t[size] = values
    return t2t


def pair_complete(pair, points, incomplete, size):
    if (pair.get("paired") is not True or any(pair.get(arm) != "complete" for arm in ARMS)
            or any(incomplete[size, arm] for arm in ARMS)):
        return False
    base = points[size, "baseline"].keys()
    if not base or base != points[size, "skip50"].keys():
        return False
    steps = {step for step, _ in base}
    return base == {(step, layer) for step in steps for layer in LAYERS}


def report(sessions, prefix, tiers):
    runs = {}
    sizes = set(tiers or [])
    for layout in LAYOUTS:
        session = sessions / f"{prefix}_{layout}"
        capture = session / "capture"
        pairs_path = capture / "pairs.json"
        pairs = {int(size): state for size, state in json.loads(pairs_path.read_text()).items()} if pairs_path.is_file() else {}
        points, incomplete = read_matches(capture / "analysis/matched_calls.csv")
        timings = read_t2t(capture / "analysis/paired_summary.csv")
        runs[layout] = session, pairs, points, incomplete, timings
        if tiers is None:
            sizes.update(pairs)
            sizes.update(size for size, _ in points.keys() | incomplete.keys())

    print("| 布局 | 并发 | 配对状态 |")
    print("|---|---:|---|")
    for layout, (session, pairs, points, incomplete, _) in runs.items():
        for size in sorted(sizes) or [None]:
            pair = pairs.get(size, {})
            has_points = any(points[size, arm] for arm in ARMS)
            if pair_complete(pair, points, incomplete, size):
                status = "采集完成，有八卡配对计时"
            elif not session.is_dir():
                status = "未找到会话目录"
            elif pair:
                status = ", ".join(f"{arm}={pair.get(arm, '未记录')}" for arm in ARMS)
                status += "，仅汇总已核对点" if has_points else "，暂无可用八卡计时"
            else:
                status = "未找到配对状态，汇总已核对点" if has_points else "暂无可用八卡计时"
            print(f"| {layout} | {size or '—'} | {status} |")

    print("\n每个点对应同一层和同一步。ρ 为最忙卡路由数除以八卡平均路由数。T2T 取每步最长的单卡周期，再对步数取平均。\n")
    print("| 布局 | 并发 | 组 | 八卡层步数 | 有效 rank 行数 | 排除缺 rank 点 | ρ 均值 | ρ P95 | 最长单卡融合中位 µs | 八卡平均融合均值 µs | 最慢卡 T2T 均值 ms |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    found = False
    for layout, (_, pairs, points, incomplete, timings) in runs.items():
        for size in sorted(sizes):
            t2t = timings.get(size, {}) if pair_complete(pairs.get(size, {}), points, incomplete, size) else {}
            for arm in ARMS:
                rows = points[size, arm]
                dropped = incomplete[size, arm]
                if rows:
                    found = True
                    rho, peak, average = zip(*rows.values())
                    p95 = quantiles(rho, n=20, method="inclusive")[18] if len(rho) > 1 else rho[0]
                    values = f"{mean(rho):.3f} | {p95:.3f} | {median(peak):.3f} | {mean(average):.3f}"
                elif dropped:
                    values = "— | — | — | —"
                else:
                    continue
                target = f"{t2t[arm]:.3f}" if arm in t2t else "—"
                print(f"| {layout} | {size} | {arm} | {len(rows)} | {len(rows) * len(RANKS)} | {dropped} | {values} | {target} |")
    if not found:
        print("\n本次检查未找到完整的八卡层步计时。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="run_suite case ID or full path to a session prefix")
    parser.add_argument("--sessions", type=Path, help="sessions directory when prefix is a case ID")
    parser.add_argument("--tiers", type=int, nargs="+", help="expected concurrency tiers; default uses recorded tiers")
    args = parser.parse_args()
    if args.sessions is not None and args.prefix.parent != Path("."):
        parser.error("Use either --sessions with a case ID or a path to a session prefix")
    if args.tiers is not None and any(size < 1 for size in args.tiers):
        parser.error("Concurrency tiers must be positive")
    parent = args.prefix.parent if args.prefix.parent != Path(".") else Path(__file__).resolve().parent / "sessions"
    try:
        report(args.sessions or parent, args.prefix.name, args.tiers)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
