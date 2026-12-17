from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def setup_style():
    plt.rcParams.update({
        "font.sans-serif": ["Arial"],
        "font.family": "sans-serif",
        "axes.linewidth": 1.5,
        "axes.edgecolor": "#24292e",
        "xtick.major.width": 1.5,
        "ytick.major.width": 1.5,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.color": "#24292e",
        "ytick.color": "#24292e",
        "text.color": "#24292e",
        "axes.labelcolor": "#24292e",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "reports" / "speed_benchmark_breakdown_refined.png"))
    parser.add_argument("--output-pdf", default=str(ROOT / "reports" / "speed_benchmark_breakdown_refined.pdf"))
    args = parser.parse_args()

    lsm_direct = 6.9
    lsm_conserv = 267.0

    avg7_base = 124.6
    lnc7_base = 122.9
    lnc7_head = 2.3
    direct7_base = 115.5
    direct7_meta = 4.2
    conserv7_base = 134.0
    conserv7_meta = 5.8
    conserv7_ag_base_e = 70.3
    conserv7_ag_meta_corr = 14.2
    conserv7_ag_vjp = 70.0

    labels = [
        "LSM\nDirect",
        "LSM\nConserv.",
        "AVG-7",
        "LNC-7",
        "Ensemble\nDirect-7",
        "Ensemble\nConserv.-7",
    ]
    n = len(labels)
    x = np.arange(n)
    bar_width = 0.55

    c_fwd = "#1D4E89"
    c_meta = "#7DB2D9"
    c_ag_base = "#F4A261"
    c_ag_meta = "#E76F51"
    c_ag_vjp = "#9B2226"

    fwd      = [lsm_direct, lsm_conserv, avg7_base, lnc7_base, direct7_base, conserv7_base]
    meta     = [0, 0, 0, lnc7_head, direct7_meta, conserv7_meta]
    ag_base  = [0, 0, 0, 0, 0, conserv7_ag_base_e]
    ag_mcorr = [0, 0, 0, 0, 0, conserv7_ag_meta_corr]
    ag_vjp   = [0, 0, 0, 0, 0, conserv7_ag_vjp]

    totals = [f+m+a1+a2+a3 for f,m,a1,a2,a3 in zip(fwd,meta,ag_base,ag_mcorr,ag_vjp)]

    setup_style()
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300, constrained_layout=True)

    ax.grid(axis="y", color="#e1e4e8", linestyle="--", linewidth=1.2, zorder=0)

    bottoms = np.zeros(n)
    
    bar_kwargs = dict(width=bar_width, edgecolor="#ffffff", linewidth=1.2, zorder=3)

    ax.bar(x, fwd, bottom=bottoms, color=c_fwd, label="Base model forward", **bar_kwargs)
    bottoms += fwd

    ax.bar(x, meta, bottom=bottoms, color=c_meta, label="Meta model forward", **bar_kwargs)
    bottoms += meta

    ax.bar(x, ag_base, bottom=bottoms, color=c_ag_base, label="Autograd: base energy", **bar_kwargs)
    bottoms += ag_base

    ax.bar(x, ag_mcorr, bottom=bottoms, color=c_ag_meta, label="Autograd: meta correction", **bar_kwargs)
    bottoms += ag_mcorr

    ax.bar(x, ag_vjp, bottom=bottoms, color=c_ag_vjp, label="Autograd: force-feature VJP", **bar_kwargs)
    bottoms += ag_vjp

    for i, t in enumerate(totals):
        label_str = f"{t:.1f}" if t < 10 else f"{t:.0f}"
        
        ax.text(
            x[i], t + 6, label_str, 
            ha="center", va="bottom", 
            fontsize=11, fontweight="bold", color="#24292e",
            path_effects=[pe.withStroke(linewidth=3.5, foreground="white")],
            zorder=5
        )

    ag_total = conserv7_ag_base_e + conserv7_ag_meta_corr + conserv7_ag_vjp
    br_y_bottom = conserv7_base + conserv7_meta
    br_y_top = totals[5]
    br_x = x[5] - bar_width / 2 - 0.08
    tick_len = 0.06
    br_color = "#586069"

    ax.plot([br_x, br_x], [br_y_bottom, br_y_top], color=br_color, lw=1.5, clip_on=False, zorder=4)
    ax.plot([br_x, br_x + tick_len], [br_y_bottom, br_y_bottom], color=br_color, lw=1.5, clip_on=False, zorder=4)
    ax.plot([br_x, br_x + tick_len], [br_y_top, br_y_top], color=br_color, lw=1.5, clip_on=False, zorder=4)

    ax.text(
        br_x - 0.08, (br_y_bottom + br_y_top) / 2,
        f"Autograd Overhead\n{ag_total:.0f} ms",
        va="center", ha="right",
        fontsize=10.5, color=br_color, fontweight="bold", linespacing=1.3,
        clip_on=False
    )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#24292e")
        spine.set_linewidth(1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight="medium")
    ax.set_ylabel("Median Latency (ms / batch, bs=4)", fontsize=14, fontweight="bold", labelpad=12)
    ax.tick_params(axis="both", which="major", labelsize=12)
    
    ax.set_xlim(-0.6, 5.8)
    ax.set_ylim(0, max(totals) * 1.15)

    ax.legend(
        loc="upper center", 
        bbox_to_anchor=(0.50, 0.98), 
        ncol=2,
        frameon=True, 
        fancybox=False,
        facecolor="#ffffff",
        edgecolor="#24292e",
        framealpha=0.75,
        fontsize=11.5,
        borderpad=0.6,
        handlelength=1.5
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight", transparent=False)
    fig.savefig(args.output_pdf, dpi=300, bbox_inches="tight", transparent=False)
    print(f"✅ Saved aesthetically enhanced figure: {args.output}")
    print(f"✅ Saved aesthetically enhanced figure: {args.output_pdf}")


if __name__ == "__main__":
    main()
