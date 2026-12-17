from __future__ import annotations

import csv
import io
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np

CSV_DATA = """dataset,model_type,model_name,val_force_mae_eV_A
methanol,base,mace,0.0140
methanol,base,painn,0.0153
methanol,base,schnet,0.0184
methanol,base,soap,0.0289
methanol,base,mtp,0.0487
methanol,base,dp,0.0557
methanol,base,nep,0.0721
methanol,meta,direct,0.0082
methanol,meta,conserv,0.0073
peptide,base,schnet,0.1603
peptide,base,soap,0.1687
peptide,base,mtp,0.1870
peptide,base,nep,0.2308
peptide,meta,direct,0.1320
peptide,meta,conserv,0.1041"""

PRETTY_NAMES = {
    "mace": "MACE",
    "painn": "PaiNN",
    "schnet": "SchNet",
    "soap": "SOAP",
    "mtp": "MTP",
    "dp": "DP",
    "nep": "NEP",
    "direct": "Meta (Direct)",
    "conserv": "Meta (Conserv)",
}

COLOR_BASE = "#0366d6"
COLOR_META_DIR = "#e36209"
COLOR_META_CON = "#cb2431"
EDGE_COLOR = "#24292e"


def parse_data() -> dict[str, list[dict]]:
    reader = csv.DictReader(io.StringIO(CSV_DATA))
    data_by_dataset = {"methanol": [], "peptide": []}
    
    for row in reader:
        dataset = row["dataset"]
        data_by_dataset[dataset].append({
            "type": row["model_type"],
            "name": row["model_name"],
            "mae": float(row["val_force_mae_eV_A"])
        })
    return data_by_dataset


def sort_models(models: list[dict]) -> list[dict]:
    base_models = [m for m in models if m["type"] == "base"]
    meta_models = [m for m in models if m["type"] == "meta"]
    
    base_models.sort(key=lambda x: x["mae"], reverse=True)
    meta_models.sort(key=lambda x: 0 if x["name"] == "direct" else 1)
    
    return base_models + meta_models


def setup_style():
    plt.rcParams.update({
        "font.sans-serif": ["Arial"],
        "font.family": "sans-serif",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafbfc",
    })


def plot_single_panel(models: list[dict], output_path: Path):
    setup_style()
    
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300, constrained_layout=True)
    fig.patch.set_facecolor("white")
    
    models = sort_models(models)
    
    names = [PRETTY_NAMES.get(m["name"], m["name"]) for m in models]
    maes = [m["mae"] for m in models]
    
    colors = []
    for m in models:
        if m["type"] == "base":
            colors.append(COLOR_BASE)
        elif m["name"] == "direct":
            colors.append(COLOR_META_DIR)
        else:
            colors.append(COLOR_META_CON)

    x_pos = np.arange(len(names))
    
    ax.grid(axis="y", color="#e1e4e8", linestyle="--", linewidth=1.2, zorder=0)
    
    bars = ax.bar(
        x_pos, maes, 
        color=colors, 
        edgecolor=EDGE_COLOR, 
        linewidth=1.5, 
        alpha=0.9,
        width=0.65,
        zorder=3
    )

    for bar, mae in zip(bars, maes):
        ax.text(
            bar.get_x() + bar.get_width() / 2, 
            bar.get_height() + (max(maes) * 0.02),
            f"{mae:.4f}", 
            ha="center", va="bottom", 
            fontsize=11.5, fontweight="bold", color=EDGE_COLOR,
            path_effects=[pe.withStroke(linewidth=3.5, foreground="white")],
            zorder=4
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(EDGE_COLOR)
        spine.set_linewidth(1.8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=13, fontweight="medium")
    ax.set_ylabel("Validation Force MAE (eV/Å)", fontsize=15, fontweight="bold", labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=12, colors=EDGE_COLOR, width=1.5, length=6)
    
    ax.set_ylim(0, max(maes) * 1.15)

    fig.savefig(output_path, dpi=300, bbox_inches="tight", transparent=False)
    plt.close(fig)
    print(f"✅ 单面板图已保存至: {output_path.absolute()}")


def main():
    data_by_ds = parse_data()
    
    output_dir = Path("./reports/conservative_combo_metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plot_single_panel(
        data_by_ds["methanol"], 
        output_dir / "panel_methanol_mae.png"
    )
    plot_single_panel(
        data_by_ds["peptide"], 
        output_dir / "panel_peptide_mae.png"
    )


if __name__ == "__main__":
    main()
