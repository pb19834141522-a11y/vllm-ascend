"""Compare complete eight-rank timing groups from the static-placement suite."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

plt.switch_backend("Agg")

CONCURRENCY = (64, 256, 512)
LAYOUTS = {
    "balanced": ("Balanced", "#147d77"),
    "identity": ("Original", "#385f9b"),
    "hotspot24": ("Hotspot", "#b85047"),
}
ARMS = {
    "baseline": ("Baseline", "#315c80"),
    "skip50": ("Skip50", "#d16b30"),
}
METRICS = (
    ("rho_mean", "Measured load skew", "Mean ρ", ".2f"),
    ("rank_mean_us", "8-rank mean fusion duration", "µs", ",.0f"),
    ("rank_max_us", "8-rank longest fusion duration", "µs", ",.0f"),
)
TIMING_METRICS = tuple(metric[0] for metric in METRICS[1:])
POINT_FIELDS = ("rho", "rank_mean_us", "rank_max_us", "peak_outer_m_tiles", "total_routes")


def load_placement(layout, source):
    """Match per-rank profile wall times to native route counts for each layer and step."""
    groups = defaultdict(dict)
    with (source / "matched_calls.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            concurrency, step, layer, rank = map(
                int, (row["concurrency"], row["step"], row["layer"], row["rank"])
            )
            arm = row["arm"]
            key = concurrency, arm, step, layer
            if (rank not in range(8) or rank in groups[key]
                    or row["pmu_source"] != "kernel_details_timestamp"):
                raise ValueError(("Invalid kernel timing row", layout, key, rank))
            groups[key][rank] = (
                int(row["assignments"]), float(row["ffn_wall_us"]), int(row["outer_m_tiles"])
            )
    expected = {(c, arm, step, layer) for c in CONCURRENCY for arm in ARMS
                for step in range(1, 30) for layer in range(40)}
    if groups.keys() != expected or any(len(ranks) != 8 for ranks in groups.values()):
        raise ValueError(f"{layout}: expected all eight ranks and 29 x 40 points per group")
    points = defaultdict(list)
    for (c, arm, step, layer), ranks in sorted(groups.items()):
        routes, durations, tiles = zip(*ranks.values())
        total = sum(routes)
        if (min(routes) < 0 or not 0 < total <= 48 * c
                or (arm == "baseline" and total != 48 * c)
                or min(durations) <= 0 or not all(np.isfinite(durations))):
            raise ValueError(("Invalid route counts or duration", layout, c, arm, step, layer))
        points[c, layout, arm].append(dict(
            concurrency=c, layout=layout, arm=arm, step=step, layer=layer,
            rho=8 * max(routes) / total, rank_mean_us=mean(durations),
            rank_max_us=max(durations), peak_outer_m_tiles=max(tiles), total_routes=total,
        ))
    t2t = {}
    with (source / "paired_summary.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row["scope"], row["metric"], row["rank_count"]) == ("max_t2t_rank_per_step", "t2t_us", "8"):
                for arm in ARMS:
                    t2t[int(row["concurrency"]), layout, arm] = float(row[arm]) / 1000
    if len(t2t) != len(CONCURRENCY) * len(ARMS):
        raise ValueError(f"Missing verified 8-rank Target-to-Target values for {layout}")
    return points, t2t


def summarize(points, t2t):
    output = {}
    for key, rows in points.items():
        concurrency, layout, arm = key
        rho, avg, maximum, tiles, routes = (
            np.array([row[field] for row in rows]) for field in POINT_FIELDS
        )
        output[key] = dict(
            concurrency=concurrency, layout=layout, arm=arm, points=len(rows),
            rho_mean=rho.mean(), rho_p95=np.quantile(rho, .95),
            rank_mean_us=avg.mean(), rank_max_us=maximum.mean(),
            rank_max_median_us=np.median(maximum), rank_max_p95_us=np.quantile(maximum, .95),
            mean_peak_outer_m_tiles=tiles.mean(), mean_routed_experts=routes.mean() / (8 * concurrency),
            t2t_ms=t2t[key],
        )
    return output


def difference(a, b):
    """Percentage that b is larger than a."""
    return 100 * (b / a - 1)


def comparisons(points, summary):
    gains, penalties = [], []
    for c in CONCURRENCY:
        for layout in LAYOUTS:
            b, s = (summary[c, layout, arm] for arm in ARMS)
            gains.append(dict(concurrency=c, layout=layout, **{
                key + "_reduction_pct": -difference(b[key], s[key])
                for key in (*TIMING_METRICS, "rank_max_median_us", "t2t_ms")
            }))
        for arm in ARMS:
            balanced, original, hotspot = (summary[c, layout, arm] for layout in LAYOUTS)
            row = dict(concurrency=c, arm=arm)
            for metric in TIMING_METRICS:
                values = {
                    layout: np.array([r[metric] for r in points[c, layout, arm]]).reshape(29, 40).mean(axis=0)
                    for layout in LAYOUTS
                }
                b, o, h = (values[layout] for layout in LAYOUTS)
                row[metric + "_hotspot_vs_balanced_pct"] = difference(balanced[metric], hotspot[metric])
                row[metric + "_hotspot_vs_original_pct"] = difference(original[metric], hotspot[metric])
                row[metric + "_hotter_layers"] = int(np.count_nonzero(h > b))
                row[metric + "_ordered_layers"] = int(np.count_nonzero((b < o) & (o < h)))
            penalties.append(row)
    return gains, penalties


def style(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#a5b2bf")
    ax.tick_params(colors="#45596e", labelsize=9)
    ax.grid(axis="y", color="#dfe5ed", linewidth=.65)
    ax.set_axisbelow(True)


def save(fig, name, output):
    fig.savefig(output / f"{name}.png", dpi=180, facecolor="white")
    fig.savefig(output / f"{name}.pdf", dpi=180, facecolor="white")
    plt.close(fig)


def overview(summary, output):
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 9.0), sharey="row")
    fig.subplots_adjust(left=.112, right=.977, top=.84, bottom=.11, wspace=.29, hspace=.44)
    fig.text(.11, .95, "DSV4.1 TP8   /   Expert placement and fused MoE", fontsize=21,
             weight="bold", color="#172b3f")
    fig.legend(handles=[Patch(color=color, label=label) for label, color in ARMS.values()],
               loc="upper left", bbox_to_anchor=(.103, .922), frameon=False, ncols=2)
    x = np.arange(len(LAYOUTS))
    for j, c in enumerate(CONCURRENCY):
        for i, (metric, label, unit, fmt) in enumerate(METRICS):
            ax = axes[i, j]
            style(ax)
            for index, (arm, (_, color)) in enumerate(ARMS.items()):
                y = [summary[c, layout, arm][metric] for layout in LAYOUTS]
                bars = ax.bar(x + (index - .5) * .34, y, width=.31, color=color, zorder=2)
                ax.bar_label(bars, labels=[f"{number:{fmt}}" for number in y],
                             fontsize=8, padding=3, color="#2b3a49")
            ax.set_xticks(x, [label for label, _ in LAYOUTS.values()])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}" if i else "{x:g}"))
            ax.set_ylim(0, 1.19 * max(row[metric] for row in summary.values()))
            if j == 0:
                ax.set_ylabel(f"{label}\n({unit})", fontsize=9.5, labelpad=8)
            if i == 0:
                ax.set_title(f"C{c}", loc="left", weight="bold", color="#172b3f", pad=9)
    fig.text(.11, .031, "Each bar averages 1,160 complete layer × step observations. "
             "Durations are computed on each rank's own clock.", fontsize=9, color="#45596e")
    save(fig, "01_layout_comparison", output)


def savings(gains, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4.9))
    fig.subplots_adjust(left=.145, right=.82, top=.74, bottom=.17, wspace=.36)
    fig.text(.115, .92, "Skip50 fusion savings", weight="bold", fontsize=20, color="#172b3f")
    fig.text(.115, .84, "Compared with Baseline at the same concurrency and layout.",
             fontsize=10, color="#45596e")
    lookup = {(row["concurrency"], row["layout"]): row for row in gains}
    names = ("8-rank mean", "8-rank longest")
    vmax = 2 + max(row[f"{metric}_reduction_pct"] for row in gains for metric in TIMING_METRICS)
    for ax, title, metric in zip(axes, names, TIMING_METRICS):
        data = np.array([[lookup[c, layout][f"{metric}_reduction_pct"] for layout in LAYOUTS]
                         for c in CONCURRENCY])
        img = ax.imshow(data, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        ax.set_title(title, loc="left", weight="bold", fontsize=12, color="#172b3f", pad=10)
        ax.set_xticks(range(3), [label for label, _ in LAYOUTS.values()])
        ax.set_yticks(range(3), [f"C{c}" for c in CONCURRENCY])
        ax.tick_params(length=0, labelsize=9, pad=7)
        for i in range(3):
            for j in range(3):
                value = data[i, j]
                ax.text(j, i, f"{value:.1f}%", va="center", ha="center",
                        weight="bold", color="white" if value > .6 * vmax else "#172b3f")
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes([.86, .20, .019, .49])
    fig.colorbar(img, cax=cax, label="Duration reduction (%)")
    save(fig, "02_skip50_savings", output)


def scatter(points, summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.35), sharex=True, sharey="col")
    fig.subplots_adjust(left=.105, right=.974, top=.80, bottom=.126, wspace=.29, hspace=.37)
    fig.text(.105, .946, "Load skew vs. longest local fusion duration", fontsize=20,
             weight="bold", color="#172b3f")
    fig.legend(handles=[Line2D([], [], label=label, marker="o", linestyle="none", color=color)
                        for label, color in LAYOUTS.values()],
               loc="upper left", bbox_to_anchor=(.098, .914), ncols=3, frameon=False)
    for i, (arm, (arm_label, _)) in enumerate(ARMS.items()):
        for j, c in enumerate(CONCURRENCY):
            ax = axes[i, j]
            style(ax)
            for layout, (_, color) in LAYOUTS.items():
                rows = points[c, layout, arm]
                ax.scatter([r["rho"] for r in rows], [r["rank_max_us"] for r in rows], color=color,
                           s=6, alpha=.15, edgecolors="none", rasterized=True)
                mid = summary[c, layout, arm]
                ax.scatter(mid["rho_mean"], mid["rank_max_us"], color=color, s=100, marker="D",
                           edgecolors="white", linewidths=1., zorder=4)
            ax.set_title(f"C{c} · {arm_label}", loc="left", weight="bold", color="#172b3f", pad=8)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(labelbottom=True)
    fig.supylabel("8-rank longest fusion duration (µs)", x=.022, fontsize=11)
    fig.supxlabel("Measured load skew ρ", y=.061, fontsize=11)
    fig.text(.105, .024, "One dot per layer × step. Diamonds mark the mean for each layout. "
             "Both arms share the same vertical scale within each concurrency.", fontsize=9, color="#45596e")
    save(fig, "03_skew_vs_longest", output)


def write_csv(filename, rows, output):
    with (output / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    points, t2t = {}, {}
    for layout in LAYOUTS:
        analysis = args.sessions / f"{args.case_id}_{layout}/capture/analysis"
        new_points, new_t2t = load_placement(layout, analysis)
        points.update(new_points)
        t2t.update(new_t2t)
    summary = summarize(points, t2t)
    gains, penalties = comparisons(points, summary)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv("condition_summary.csv", list(summary.values()), args.output)
    write_csv("skip50_savings.csv", gains, args.output)
    write_csv("layout_penalty.csv", penalties, args.output)
    write_csv("layer_step_observations.csv", [row for rows in points.values() for row in rows], args.output)
    overview(summary, args.output)
    savings(gains, args.output)
    scatter(points, summary, args.output)


if __name__ == "__main__":
    main()
