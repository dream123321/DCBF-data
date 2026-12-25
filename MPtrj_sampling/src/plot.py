#!/usr/bin/env python3
"""Draw the six-framework ranking bar and aligned score matrix."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FRAMEWORKS = ["DCBF", "QUESTS", "CALM", "DIRECT", "MaxVol", "FPS"]
BLUE = "#6dc4fe"
RED = "#fea496"
FONT = "Times New Roman"
try:
    for f in Path('/mnt/c/Windows/Fonts').glob('times*.ttf'):
        font_manager.fontManager.addfont(str(f))
    font_manager.findfont(FONT, fallback_to_default=False)
except Exception:
    FONT = "DejaVu Serif"
mpl.rcParams.update({
    "font.family": FONT,
    "font.size": 8.3,
    "axes.labelsize": 9.2,
    "axes.labelweight": "bold",
    "axes.linewidth": 0.95,
    "axes.labelpad": 3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.9,
    "xtick.major.size": 3.7,
    "xtick.minor.width": 0.65,
    "xtick.minor.size": 2,
    "xtick.major.pad": 2.6,
    "ytick.major.pad": 3.1,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.grid": False,
    "savefig.facecolor": "white",
})


def draw():
    table = pd.read_csv(RESULTS / "ranking.csv", index_col=0)
    table = table.sort_values(["rank_6", "score_6"], ascending=[True, False])
    scores = table[FRAMEWORKS].to_numpy(float)
    names = table.index.to_list()
    y = np.arange(len(names))
    fig = plt.figure(figsize=(183 / 25.4, 84 / 25.4))
    left = fig.add_axes([24 / 183, 12.5 / 84, 69 / 183, 69 / 84])
    right = fig.add_axes([97.5 / 183, 12.5 / 84, 83.5 / 183, 69 / 84])
    for ax, tag, title in [
        (left, "(a)", "Six-framework ranking"),
        (right, "(b)", "Normalized framework scores"),
    ]:
        ax.set_ylim(len(names) - 0.36, -1.85)
        ax.text(0.027, 0.912, tag, va="center", transform=ax.transAxes,
                fontsize=10.5, weight="bold")
        ax.text(0.545, 0.91, title, weight="bold", fontsize=9,
                transform=ax.transAxes, ha="center", va="center")
    left.set_xlim(0, 0.91)
    ticks = np.arange(0, 0.9, 0.2)
    left.set_xticks(ticks, [f"{v:g}" for v in ticks])
    left.xaxis.set_minor_locator(AutoMinorLocator(2))
    left.set_xlabel("Composite score")
    left.set_yticks(y, names, fontsize=8.0)
    left.tick_params(axis="y", length=0)
    colors = [RED] + [BLUE] * (len(y) - 2) + ["#bdbdbd"]
    left.barh(y, table["score_6"], color=colors,
              height=0.59, ec="black", lw=0.55)
    for i, value in enumerate(table["score_6"]):
        if i == 0:
            left.get_yticklabels()[i].set_weight("bold")
        left.text(value + 0.014, i, f"{value:.5f}", va="center",
                  fontsize=7.9, weight="bold" if i == 0 else "normal")
    right.set_xlim(-0.5, 5.5)
    right.set_xticks(range(6), FRAMEWORKS, fontsize=7.55)
    right.set_xlabel("Evaluation framework")
    right.tick_params(axis="x", length=0)
    right.set_yticks([])
    for col, values in enumerate(scores.T):
        for row, value in enumerate(values):
            best = abs(value - values.max()) < 1e-12
            if best:
                face = RED
            else:
                rgb = np.array(mpl.colors.to_rgb(BLUE))
                face = 1 - (1 - rgb) * (0.88 * value)
            right.add_patch(Rectangle(
                (col - 0.495, row - 0.49), 0.99, 0.98,
                facecolor=face, edgecolor="white", lw=0.46
            ))
            right.text(col, row, f"{value:.4f}", ha="center", va="center",
                       fontsize=7.4, weight="bold" if best else "normal")
    fig.canvas.draw()
    for ax in (left, right):
        bounds = ax.get_tightbbox(fig.canvas.get_renderer())
        if bounds.xmin < 0 or bounds.ymin < 0:
            raise RuntimeError(f"Figure content is clipped: {bounds}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / "six_framework_ranking"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(RESULTS / "six_framework_ranking.preview.png", dpi=180,
                bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {stem}.pdf/.svg/.png and preview PNG")


if __name__ == "__main__":
    if len(sys.argv)>1: RESULTS=Path(sys.argv[1])
    draw()
