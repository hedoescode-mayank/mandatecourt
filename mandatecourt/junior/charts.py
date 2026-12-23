"""Generate summary charts from results/results.json using matplotlib."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

_METHOD_LABELS = {
    "blame_the_provider": "Always blame provider",
    "most_common_cause": "Most common cause",
    "count_red_flags": "Count red flags",
    "bayes_without_replay": "Bayes, no replay",
    "gradient_boosting": "Gradient boosting",
    "mandatecourt": "MandateCourt",
}

_METHOD_COLORS = {
    "blame_the_provider": "#9ca3af",
    "most_common_cause": "#6b7280",
    "count_red_flags": "#60a5fa",
    "bayes_without_replay": "#3b82f6",
    "gradient_boosting": "#f59e0b",
    "mandatecourt": "#0f766e",
}


def _pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _save(fig: Figure, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    return out


def accuracy_chart(results: dict, out: Path) -> Path:
    """Plot grouped accuracy bars with 95% confidence-interval error bars."""
    worlds = [k for k, v in results.items() if isinstance(v, dict) and "accuracy" in v]
    methods = list(results[worlds[0]]["accuracy"].keys())
    n_worlds, n_methods = len(worlds), len(methods)

    fig = Figure(figsize=(max(8.5, 2.8 * n_worlds), 4.8))
    ax = fig.add_subplot(111)

    group_x = np.arange(n_worlds)
    group_width = 0.78
    bar_width = group_width / n_methods
    fallback_colors = ["#94a3b8", "#64748b", "#38bdf8", "#2563eb", "#d97706", "#0f766e"]

    for j, method in enumerate(methods):
        means = [results[w]["accuracy"][method][0] for w in worlds]
        errs = [
            0.0 if results[w]["accuracy"][method][1] is None else results[w]["accuracy"][method][1]
            for w in worlds
        ]
        offset = (j - (n_methods - 1) / 2.0) * bar_width
        color = _METHOD_COLORS.get(method, fallback_colors[j % len(fallback_colors)])
        ax.bar(
            group_x + offset,
            means,
            width=bar_width * 0.92,
            yerr=errs,
            capsize=2.5,
            error_kw={"ecolor": "#1f2937", "elinewidth": 1.0},
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=_METHOD_LABELS.get(method, _pretty(method)),
            zorder=3,
        )

    ax.set_xticks(group_x)
    ax.set_xticklabels([_pretty(w) for w in worlds], fontsize=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylabel("Accuracy (ties count)", fontsize=10)
    ax.set_title("Naming the main cause", fontsize=13, fontweight="bold", pad=32)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=min(3, n_methods),
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout()
    return _save(fig, out)


def records_chart(results: dict, out: Path) -> Path:
    """Plot per-world accuracy lost (in points) when each record type is dropped."""
    worlds = [k for k, v in results.items() if isinstance(v, dict) and "records" in v]
    n_worlds = len(worlds)

    all_drops = {}
    max_drop, min_drop = 0.0, 0.0
    for w in worlds:
        recs = results[w]["records"]
        base = recs["all_kept"][0]
        drops = sorted(
            ((name, (base - vals[0]) * 100.0) for name, vals in recs.items() if name != "all_kept"),
            key=lambda item: item[1],
            reverse=True,
        )
        all_drops[w] = drops
        for _, d in drops:
            max_drop = max(max_drop, d)
            min_drop = min(min_drop, d)

    fig = Figure(figsize=(max(9.5, 3.6 * n_worlds), 3.9))
    axes = fig.subplots(1, n_worlds, sharex=True)
    if n_worlds == 1:
        axes = [axes]

    span = max(max_drop - min_drop, 1.0)
    x_min = min(0.0, min_drop - 0.12 * span)
    x_max = max_drop + 0.24 * span

    for ax, w in zip(axes, worlds):
        drops = all_drops[w]
        labels = [_pretty(name) for name, _ in drops]
        values = [d for _, d in drops]
        y = np.arange(len(labels))
        colors = ["#dc2626" if v >= 5.0 else "#f97316" if v >= 1.5 else "#94a3b8" for v in values]

        ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(x_min, x_max)
        ax.axvline(0.0, color="#6b7280", linewidth=0.9, zorder=2)
        ax.grid(axis="x", color="#e5e7eb", linewidth=0.8, zorder=0)
        ax.set_title(_pretty(w), fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Points lost", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#9ca3af")
        ax.spines["bottom"].set_color("#9ca3af")

        pad = 0.025 * span
        for yi, val in zip(y, values):
            ha = "left" if val >= 0 else "right"
            offset = pad if val >= 0 else -pad
            ax.text(val + offset, yi, f"{val:.1f}", va="center", ha=ha, fontsize=8, color="#374151")

    fig.suptitle("Accuracy lost when a record is not kept", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save(fig, out)
