#!/usr/bin/env python3
"""Draw the 8-model static + UniFFBench Borda ranking bar and aligned group-rank matrix."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GROUP_COLS = ["G0_static", "G1_MD_pass", "G2_MD_err", "G3_fine_struct", "G4_elastic"]
GROUP_LABELS = ["Static\n(50%)", "MD pass\n(12.5%)", "MD err.\n(12.5%)", "ρ & RDF\n(12.5%)", "Born\n(12.5%)"]
BLUE = "#6dc4fe"
RED = "#fea496"
GRAY = "#bdbdbd"
FULL_COLOR = "#d9d9d9"
FONT = "Times New Roman"
try:
    for f in Path("/mnt/c/Windows/Fonts").glob("times*.ttf"):
        font_manager.fontManager.addfont(str(f))
    font_manager.findfont(FONT, fallback_to_default=False)
except Exception:
    FONT = "DejaVu Serif"

mpl.rcParams.update({
    "font.family": FONT,
    "font.size": 8.3,
    "axes.labelsize": 9.0,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.95,
    "axes.labelpad": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.9,
    "xtick.major.size": 3.5,
    "xtick.minor.width": 0.65,
    "xtick.minor.size": 2,
    "xtick.major.pad": 2.6,
    "ytick.major.pad": 3.1,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.grid": False,
    "savefig.facecolor": "white",
})


def draw() -> None:
    df = pd.read_csv(RESULTS / "ranking_8models.csv", index_col=0)
    df = df.sort_values(["rank", "Borda"], ascending=[True, True])
    names = df.index.tolist()
    borda = df["Borda"].to_numpy(float)
    mat = df[GROUP_COLS].to_numpy(float)
    y = np.arange(len(names))

    fig = plt.figure(figsize=(183 / 25.4, 92 / 25.4))
    left = fig.add_axes([27 / 183, 14 / 92, 66 / 183, 73 / 92])
    right = fig.add_axes([97.5 / 183, 14 / 92, 82.5 / 183, 73 / 92])

    for ax, tag, title in (
        (left, "(a)", "Overall Borda score (lower is better)"),
        (right, "(b)", "Mean group rank (lower is better)"),
    ):
        ax.set_ylim(len(names) - 0.36, -1.9)
        ax.text(0.02, 0.915, tag, va="center", transform=ax.transAxes, fontsize=10.5, weight="bold")
        ax.text(0.55, 0.915, title, weight="bold", fontsize=8.8, transform=ax.transAxes, ha="center", va="center")

    left.set_xlim(0, 7.6)
    left.set_xticks([0, 2, 4, 6])
    left.xaxis.set_minor_locator(AutoMinorLocator(2))
    left.set_xlabel("Weighted Borda score")
    left.set_yticks(y, names, fontsize=7.9)
    left.tick_params(axis="y", length=0)

    colors = []
    for i, name in enumerate(names):
        if i == 0:
            colors.append(RED)
        elif name.startswith("Full"):
            colors.append(FULL_COLOR)
        elif name.startswith("Random"):
            colors.append(GRAY)
        else:
            colors.append(BLUE)
    left.barh(y, borda, color=colors, height=0.6, ec="black", lw=0.55)
    for i, (name, value) in enumerate(zip(names, borda)):
        if i == 0:
            left.get_yticklabels()[i].set_weight("bold")
        left.text(value + 0.11, i, f"{value:.3f}", va="center", fontsize=7.8, weight="bold" if i == 0 else "normal")

    right.set_xlim(-0.5, len(GROUP_COLS) - 0.5)
    right.set_xticks(range(len(GROUP_COLS)), GROUP_LABELS, fontsize=7.4)
    right.set_xlabel("Evaluation group")
    right.tick_params(axis="x", length=0)
    right.set_yticks([])

    for col, values in enumerate(mat.T):
        vmin, vmax = values.min(), values.max()
        span = max(vmax - vmin, 1e-12)
        for row, value in enumerate(values):
            best = abs(value - vmin) < 1e-12
            if best:
                face = RED
            else:
                norm = 1.0 - (value - vmin) / span
                rgb = np.array(mpl.colors.to_rgb(BLUE))
                face = 1.0 - (1.0 - rgb) * (0.85 * norm)
            right.add_patch(Rectangle(
                (col - 0.495, row - 0.49), 0.99, 0.98,
                facecolor=face, edgecolor="white", lw=0.46,
            ))
            right.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5, weight="bold" if best else "normal")

    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / "uniffbench_ranking"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf/.svg/.png")


if __name__ == "__main__":
    draw()
