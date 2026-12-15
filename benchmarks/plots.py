"""Export the benchmark's figures as publication-ready vector graphics."""

from collections.abc import Iterable
from math import ceil, floor
from pathlib import Path


_INK = "#152631"
_MUTED = "#516573"
_GRID = "#dfe7ec"
_RAW = "#a34824"
_CALIBRATED = "#006c8b"
_STRATEGIES = {
    "system2": ("System 2 only", "#743c87", "D"),
    "semantic": ("Semantic Router", "#835c00", "s"),
    "system1": ("System 1 only", "#377454", "v"),
    "hybrid": ("Calibrated hybrid", _CALIBRATED, "o"),
}
_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": _INK,
    "axes.labelcolor": _INK,
    "axes.edgecolor": "#a0aeb8",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "jevgate",
}


def pareto_frontier(points: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Keep points that minimize cost and maximize accuracy, sorted by cost."""
    frontier = []
    best_accuracy = float("-inf")
    for cost, accuracy in sorted(set(points), key=lambda point: (point[0], -point[1])):
        if accuracy > best_accuracy:
            frontier.append((cost, accuracy))
            best_accuracy = accuracy
    return frontier


def _figure(title, subtitle, footer, *, width=9.2):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, 5.8), facecolor="white")
    figure.text(0.11, 0.94, title, fontsize=21, weight="bold")
    figure.text(0.11, 0.888, subtitle, fontsize=10, color=_MUTED)
    figure.text(0.11, 0.032, footer, fontsize=9, color=_MUTED)
    return figure


def _axis_style(axis, *, fixed_y=True):
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    axis.set_axisbelow(True)
    axis.grid(axis="y", color=_GRID, linewidth=0.8)
    axis.tick_params(length=3, pad=5)
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    if fixed_y:
        axis.set_ylim(0, 1)


def _limits(values):
    lower = max(0.0, floor((min(values) - 0.02) * 10) / 10)
    upper = min(1.0, ceil((max(values) + 0.02) * 10) / 10)
    return lower, upper


def _save(figure, output, name, description):
    figure.savefig(output / f"{name}.svg", metadata={
        "Date": None,
        "Creator": "jevgate",
        "Description": description,
    })
    figure.savefig(output / f"{name}.png", dpi=300, metadata={
        "Software": "jevgate",
        "Description": description,
    })


def _cost_accuracy(output, strategies, sweep):
    subtitle = "Lower simulated token cost and higher test accuracy are preferred"
    figure = _figure(
        "Cost and accuracy trade-off",
        subtitle,
        "Costs are normalized to System 2 only. Grey points represent threshold sweep settings.",
    )
    axis = figure.add_axes((0.11, 0.16, 0.84, 0.61))
    _axis_style(axis, fixed_y=False)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Simulated token cost (% of System 2 only)")
    axis.set_ylabel("Test accuracy")

    sweep_points = [(row["cost_ratio"], row["accuracy"]) for row in sweep]
    all_points = sweep_points + [
        (metrics["cost_ratio"], metrics["accuracy"]) for metrics in strategies.values()
    ]
    axis.set_ylim(*_limits([accuracy for _, accuracy in all_points]))
    if sweep_points:
        cost, accuracy = zip(*sweep_points)
        axis.scatter(cost, accuracy, s=18, color="#adbfc9", alpha=0.65, clip_on=False)
    cost, accuracy = zip(*pareto_frontier(all_points))
    axis.plot(cost, accuracy, "-o", color=_INK, linewidth=1.7, markersize=3,
              label="Pareto frontier", clip_on=False)
    for name, (label, color, marker) in _STRATEGIES.items():
        metrics = strategies[name]
        axis.scatter(metrics["cost_ratio"], metrics["accuracy"], s=60, marker=marker,
                     label=label, color=color, linewidth=0.9, edgecolors="white",
                     zorder=4, clip_on=False)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.10, 0.85),
                  ncols=5, columnspacing=1.2, handletextpad=0.45, fontsize=8.6)
    _save(figure, output, "cost_accuracy", subtitle)


def _reliability(output, reliability):
    subtitle = "System 1 confidence before and after temperature scaling"
    figure = _figure(
        "Reliability on the test set",
        subtitle,
        "Markers are confidence bins. The marker area increases with the number of test examples.",
    )
    axis = figure.add_axes((0.11, 0.16, 0.84, 0.61))
    _axis_style(axis)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Mean confidence within bin")
    axis.set_ylabel("Observed fraction correct")
    axis.plot((0, 1), (0, 1), "--", color="#7d8e97", linewidth=1.25,
              label="Perfect calibration")

    max_count = max((row["count"] for rows in reliability.values() for row in rows), default=1)
    for key, label, color, marker in (
        ("raw", "Raw", _RAW, "s"), ("calibrated", "Calibrated", _CALIBRATED, "o"),
    ):
        rows = sorted(reliability[key], key=lambda row: row["confidence"])
        if not rows:
            continue
        confidence = [row["confidence"] for row in rows]
        accuracy = [row["accuracy"] for row in rows]
        count = sum(row["count"] for row in rows)
        ece = sum(row["count"] * abs(row["accuracy"] - row["confidence"]) for row in rows) / count
        axis.plot(confidence, accuracy, linewidth=1.5, marker=marker, color=color,
                  markersize=4, label=f"{label} (ECE {ece:.1%})", clip_on=False)
        axis.scatter(confidence, accuracy, s=[28 + 125 * row["count"] / max_count for row in rows],
                     color=color, marker=marker, edgecolors="white", linewidth=0.8, alpha=0.8,
                     zorder=3, clip_on=False)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.10, 0.85), ncols=3,
                  columnspacing=1.7, handletextpad=0.55, fontsize=9)
    _save(figure, output, "reliability", subtitle)


def _threshold_sensitivity(output, sweep):
    subtitle = "Matched thresholds isolate the effect of temperature scaling on routing"
    figure = _figure(
        "Threshold sensitivity",
        subtitle,
        "Higher thresholds require more confidence to keep a request on System 1.",
    )
    accuracy_axis = figure.add_axes((0.11, 0.16, 0.37, 0.58))
    rate_axis = figure.add_axes((0.58, 0.16, 0.37, 0.58))
    axes = {"accuracy": accuracy_axis, "escalation_rate": rate_axis}
    for axis in axes.values():
        _axis_style(axis, fixed_y=axis is rate_axis)
        axis.set_xlim(0, 1)
        axis.set_xlabel("Routing threshold")
    accuracy_axis.set_title("Test accuracy", loc="left", pad=11, fontsize=11, weight="bold")
    rate_axis.set_title("System 2 escalation rate", loc="left", pad=11, fontsize=11, weight="bold")
    accuracy_axis.set_ylim(*_limits([row["accuracy"] for row in sweep]))

    for key, label, color, linestyle, marker in (
        ("raw", "Raw confidence", _RAW, "--", "s"),
        ("calibrated", "Calibrated confidence", _CALIBRATED, "-", "o"),
    ):
        rows = sorted((row for row in sweep if row["calibration"] == key),
                      key=lambda row: row["threshold"])
        thresholds = [row["threshold"] for row in rows]
        for metric, axis in axes.items():
            axis.plot(thresholds, [row[metric] for row in rows], color=color,
                      linewidth=1.6, linestyle=linestyle, marker=marker, markersize=3.7,
                      label=label, clip_on=False)
    handles, labels = accuracy_axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.10, 0.85),
                  ncols=2, columnspacing=1.7, handletextpad=0.55, fontsize=9)
    _save(figure, output, "threshold_sensitivity", subtitle)


def write_plots(output: Path, strategies: dict[str, dict], sweep: list[dict],
                reliability: dict[str, list[dict]]) -> None:
    """Write vector and 300 dpi versions of the three benchmark charts."""
    from matplotlib import rc_context

    output.mkdir(parents=True, exist_ok=True)
    with rc_context(_STYLE):
        _cost_accuracy(output, strategies, sweep)
        _reliability(output, reliability)
        _threshold_sensitivity(output, sweep)
