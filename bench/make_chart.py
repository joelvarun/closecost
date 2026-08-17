"""Draw docs/before_after.png from results/metrics.json.

Left panel: how often the structured output is schema valid under a token cap.
Right panel: how much of the model's content survives, which is what budget
aware closing pays for the guarantee.
"""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = {
    "truncate": "#2a78d6",
    "repair": "#eb6834",
    "closecost": "#1baf7a",
}
LABELS = {
    "truncate": "truncate at cap",
    "repair": "truncate, then repair",
    "closecost": "closecost",
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    with open(os.path.join(ROOT, "results", "metrics.json"), encoding="utf-8") as fh:
        return json.load(fh)


def style_axes(axes):
    axes.set_facecolor(SURFACE)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
        axes.spines[side].set_linewidth(0.8)
    axes.tick_params(colors=MUTED, labelsize=9, length=0)
    axes.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))


def main():
    data = load()
    caps = sorted(data["caps"], key=int)
    positions = range(len(caps))

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    figure.patch.set_facecolor(SURFACE)

    width = 0.26
    for offset, method in enumerate(("truncate", "repair", "closecost")):
        values = [data["caps"][cap][method]["schema_valid"] for cap in caps]
        left.bar(
            [p + (offset - 1) * width for p in positions],
            values,
            width=width * 0.92,
            color=SERIES[method],
            label=LABELS[method],
            linewidth=0,
        )
    style_axes(left)
    left.set_xticks(list(positions))
    left.set_xticklabels(caps)
    left.set_ylim(0, 1.08)
    left.set_xlabel("token cap (max_tokens)", color=SECONDARY, fontsize=10)
    left.set_ylabel("schema valid responses", color=SECONDARY, fontsize=10)
    left.set_title(
        "Structured output that passes schema validation",
        color=INK,
        fontsize=12,
        loc="left",
        pad=12,
    )

    marker = caps.index("128") if "128" in caps else 0
    baseline = data["caps"][caps[marker]]["truncate"]["schema_valid"]
    left.annotate(
        "%.0f%%" % (100 * baseline),
        xy=(marker - width, baseline),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        color=SERIES["truncate"],
        fontsize=9,
    )
    left.annotate(
        "100%",
        xy=(marker + width, 1.0),
        xytext=(0, 6),
        textcoords="offset points",
        ha="center",
        color=SERIES["closecost"],
        fontsize=9,
    )

    for method in ("repair", "closecost"):
        values = [data["caps"][cap][method]["content_fidelity"] for cap in caps]
        right.plot(
            list(positions),
            values,
            color=SERIES[method],
            linewidth=2,
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=LABELS[method],
        )
    style_axes(right)
    right.set_xticks(list(positions))
    right.set_xticklabels(caps)
    right.set_ylim(0, 1.08)
    right.set_xlabel("token cap (max_tokens)", color=SECONDARY, fontsize=10)
    right.set_ylabel("model content kept", color=SECONDARY, fontsize=10)
    right.set_title(
        "What the guarantee costs in content",
        color=INK,
        fontsize=12,
        loc="left",
        pad=12,
    )
    gap = (
        data["caps"][caps[marker]]["repair"]["content_fidelity"]
        - data["caps"][caps[marker]]["closecost"]["content_fidelity"]
    )
    right.annotate(
        "%.1f points apart at cap %s" % (100 * gap, caps[marker]),
        xy=(marker, data["caps"][caps[marker]]["repair"]["content_fidelity"]),
        xytext=(8, -22),
        textcoords="offset points",
        color=SECONDARY,
        fontsize=9,
    )

    handles, labels = left.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        labelcolor=SECONDARY,
        loc="lower center",
        ncol=3,
        handlelength=1.2,
        bbox_to_anchor=(0.5, 0.045),
    )

    figure.text(
        0.006,
        0.015,
        "%d documents per cap, three schemas, cl100k_base. "
        "Bars and lines are measured, not modelled."
        % (3 * data["config"]["samples"]),
        color=MUTED,
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    out_path = os.path.join(ROOT, "docs", "before_after.png")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    figure.savefig(out_path, dpi=170, facecolor=SURFACE)
    print("wrote %s" % out_path)


if __name__ == "__main__":
    main()
