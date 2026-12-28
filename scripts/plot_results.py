#!/usr/bin/env python3
"""Render the paper figures from public tables only. No checkpoints or network needed."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work/matplotlib"))

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

NAMES = {"students": "Student Dropout", "bank": "Bank Marketing",
         "beans": "Dry Bean", "htru2": "HTRU2"}
GROUPS = {**NAMES, "overall": "Four-dataset mean"}
STYLES = {"random": ("Random", "#345BA8", "o"), "rule_based": ("Rule-based", "#007362", "s"),
          "agent_driven": ("Qwen", "#BD4D12", "D")}
INK, MUTED, GRID = "#142E3D", "#475F6E", "#DBE3E7"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "svg.hashsalt": "foundry", "pdf.fonttype": 42,
})


def heading(fig, title, caption):
    fig.text(0.035, 0.95, title, fontsize=19, weight="bold", va="top")
    fig.text(0.035, 0.886, caption, color=MUTED, va="top")


def legend(fig, bars=False):
    handles = [Patch(color=color, label=name) if bars else
               Line2D([], [], color=color, marker=mark, label=name, lw=2, ms=7)
               for name, color, mark in STYLES.values()]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="upper left",
               bbox_to_anchor=(0.035, 0.833), borderaxespad=0, handlelength=1.7, columnspacing=2)


def grouped_axis(fig):
    ax = fig.add_axes([0.245, 0.109, 0.525, 0.642])
    ax.set_ylim(-0.47, 4.47)
    ax.set_yticks([])
    ax.grid(axis="x")
    for i, label in enumerate(GROUPS.values()):
        y = 4 - i
        ax.text(-0.40, y, label, transform=ax.get_yaxis_transform(),
                fontsize=11.5, weight="bold", va="center")
        if i:
            ax.axhline(y + 0.5, -0.40, 1.37, color=GRID, lw=1.5 if i == 4 else 0.7, clip_on=False)
    return ax


def effects(summary):
    fig = plt.figure(figsize=(11.5, 7.1))
    heading(fig, "Test macro F1 relative to pretrained TabPFN",
            "Points show the mean change across three seeds. Whiskers show ±1 sample standard deviation.")
    legend(fig)
    ax = grouped_axis(fig)
    ax.axvline(0, color=INK, lw=1.3)
    ax.set_xlabel("Change in macro F1 (× 100)", labelpad=10)
    ax.xaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
    ax.text(1.365, 1.03, "Change ± SD", transform=ax.transAxes, color=MUTED, ha="right", weight="bold")
    for i, key in enumerate(GROUPS):
        for j, (s, (_, color, mark)) in enumerate(STYLES.items()):
            row = summary.loc[key, s]
            x, sd = 100 * row.macro_f1_change, 100 * row.macro_f1_std
            y = 4 - i + (1 - j) * 0.253
            ax.errorbar(x, y, xerr=sd, color=color, fmt=mark, ms=7, elinewidth=1.8,
                        markeredgecolor="white", markeredgewidth=0.85, capsize=3.4)
            ax.text(1.365, y, f"{x:+.3f} ± {sd:.3f}".replace("-", "−"), ha="right",
                    color=color, transform=ax.get_yaxis_transform(), va="center", fontsize=10.8)
    ax.margins(x=0.08)
    return fig


def learning(rounds, tests):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    heading(fig, "Validation macro F1 over five rounds",
            "Lines show the mean across three seeds. Shading shows ±1 sample SD. Each panel has its own scale.")
    legend(fig)
    fig.subplots_adjust(left=0.095, right=0.968, top=0.702, bottom=0.097, hspace=0.54, wspace=0.25)
    for ax, (key, name) in zip(axes.flat, NAMES.items()):
        base = tests.loc[(tests.dataset == key) & (tests.strategy == "baseline"), "validation_f1"].item()
        ax.set_title(name, loc="left", fontsize=13, weight="bold", pad=10, color=INK)
        ax.grid(axis="y")
        ax.axhline(base, color=MUTED, lw=1, ls=(0, (4, 3)))
        for s, (_, color, mark) in STYLES.items():
            subset = rounds[(rounds.dataset == key) & (rounds.strategy == s)]
            by_round = subset.pivot(index="round", columns="seed", values="validation_f1")
            x = [0, *by_round.index]
            y = np.r_[base, by_round.mean(axis=1)]
            sd = np.r_[0, by_round.std(axis=1)]
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.09, linewidth=0)
            ax.plot(x, y, color=color, marker=mark, markevery=range(1, len(x)), ms=6, lw=2,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.scatter(0, base, color=MUTED, s=28, zorder=4)
        ax.set_xticks(range(6), ["Base", "1", "2", "3", "4", "5"])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
        ax.margins(x=0.04, y=0.12)
    fig.text(0.5, 0.025, "Fine-tuning round  ·  Dashed line marks the pretrained baseline", ha="center", color=MUTED)
    return fig


def timing(rounds):
    fig = plt.figure(figsize=(11.5, 7.1))
    heading(fig, "Selection and training time on Apple M2",
            "Mean seconds per five-round run. Solid bars show training. Hatched extensions show data selection.")
    legend(fig, bars=True)
    ax = grouped_axis(fig)
    ax.set_xlabel("Elapsed seconds, excluding evaluation", labelpad=10)
    ax.text(1.365, 1.03, "Fit + selection (s)", transform=ax.transAxes, color=MUTED, ha="right", weight="bold")
    costs = rounds.groupby(["dataset", "strategy", "seed"])[["training_seconds", "selection_seconds"]].sum()
    for i, key in enumerate(GROUPS):
        for j, (s, (_, color, _)) in enumerate(STYLES.items()):
            series = costs.xs(s, level="strategy")
            sample = series if key == "overall" else series.loc[key]
            fit, selection = sample.mean()
            y = 4 - i + (1 - j) * 0.253
            ax.barh(y, fit, height=0.178, color=color)
            ax.barh(y, selection, left=fit, height=0.178, hatch="////", facecolor="white",
                    edgecolor=color, linewidth=0.75)
            seconds = "<0.1" if selection < 0.05 else f"{selection:.1f}"
            ax.text(1.365, y, f"{fit:.1f} + {seconds}", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", color=color, fontsize=10.8)
    ax.set_xlim(left=0)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures")
    args = parser.parse_args()
    summary = pd.read_csv(args.results / "summary.csv").set_index(["dataset", "strategy"])
    rounds = pd.read_csv(args.results / "rounds.csv")
    tests = pd.read_csv(args.results / "test.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    pdf = ROOT / "work/figures.pdf"
    pdf.parent.mkdir(exist_ok=True)
    with PdfPages(pdf, metadata={"CreationDate": None, "Title": "Foundry benchmark"}) as pages:
        for name, fig in [("test-gains", effects(summary)), ("cost", timing(rounds)),
                          ("learning-curves", learning(rounds, tests))]:
            svg = args.output / f"{name}.svg"
            fig.savefig(svg, metadata={"Date": None, "Creator": "Foundry"})
            # Matplotlib wraps SVG paths after each command with trailing spaces.
            svg.write_text(svg.read_text().replace(" \n", " "))
            pages.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
