"""Draws the SmogWatch methodology pipeline (figures/fig_pipeline.png). Run: python -m src.make_pipeline_figure"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from . import config as C
from . import plotstyle as P

P.apply()

STAGES = [
    ("1. Google Earth Engine", ["Sentinel-5P NO₂", "ERA5-Land weather", "NASA FIRMS fires", "FAO GAUL districts"], P.SERIES[0]),
    ("2. Preprocessing", ["QC: ≥25% pixel coverage", "Unit conversion", "Gap filling: ≤2-day interp.", "+ training climatology"], P.SERIES[2]),
    ("3. Feature engineering", ["NO₂ lags & rolling stats", "★ Upwind fire index", "★ Stagnation indicators", "★ Spatial lag"], P.SERIES[1]),
    ("4. Modelling", ["Time split 2019–23 | 24 | 25", "TimeSeriesSplit CV tuning", "6 ML models + 2 baselines", "Regression & classification"], P.SERIES[6]),
    ("5. Evaluation", ["RMSE, MAE, R², skill", "Precision, recall, F1, AUC", "DM test, ablation, SHAP"], P.SERIES[3]),
    ("6. Application", ["District forecast maps", "High-NO₂ day warning", "Streamlit dashboard"], P.SERIES[7]),
]


def main():
    # 3 x 2 grid (reads well at single-column width); flow: row 1 left->right, row 2 left->right
    W, H, GX, GY = 3.0, 2.3, 0.55, 0.7
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 3 * W + 2 * GX + 0.2); ax.set_ylim(-0.5, 2 * H + GY + 0.2); ax.axis("off")
    for i, (title, items, color) in enumerate(STAGES):
        row, col = divmod(i, 3)
        x, y = 0.1 + col * (W + GX), (H + GY) * (1 - row) + 0.1
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="white", edgecolor=color, linewidth=2))
        ax.add_patch(FancyBboxPatch((x, y + H - 0.5), W, 0.5, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor=color, linewidth=2))
        ax.text(x + W / 2, y + H - 0.25, title, ha="center", va="center", color="white", fontsize=12.5, fontweight="bold")
        for k, line in enumerate(items):
            ax.text(x + 0.15, y + H - 0.8 - k * 0.38, line, ha="left", va="center", fontsize=11, color=P.INK)
        if col < 2:   # arrow to the right
            ax.annotate("", xy=(x + W + GX - 0.05, y + H / 2), xytext=(x + W + 0.05, y + H / 2),
                        arrowprops=dict(arrowstyle="-|>", color=P.INK2, lw=2))
    # arrow from end of row 1 down to start of row 2
    # routed through the gap between the rows: down from box 3, left, then down into box 4
    top_row_bottom = (H + GY) + 0.1
    bottom_row_top = 0.1 + H
    mid = (top_row_bottom + bottom_row_top) / 2
    x3, x4 = 0.1 + 2 * (W + GX) + W / 2, 0.1 + W / 2
    ax.plot([x3, x3, x4], [top_row_bottom - 0.04, mid, mid], color=P.INK2, lw=2, solid_capstyle="round")
    ax.annotate("", xy=(x4, bottom_row_top + 0.05), xytext=(x4, mid),
                arrowprops=dict(arrowstyle="-|>", color=P.INK2, lw=2))
    ax.text(0.1, -0.25, "★ = novel features proposed in this work", fontsize=10.5, color=P.INK2, va="center")
    fig.savefig(C.FIGURES / "fig_pipeline.png")
    print("saved figures/fig_pipeline.png")


if __name__ == "__main__":
    main()
