"""Single-panel versions of the multi-panel figures (JFCA: one graph per file).
    python figures_split.py OUT_DIR TURKEY_SCORES_CSV
TURKEY_SCORES_CSV: carb_turkey_scores.csv (columns FPro_orig, OFF_nova_group) from revision_carb.py."""
import os, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr
import figures as F

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
W = 3.5  # single column, inches


def scatter_density(out, name, x, y, xl, yl, colorbar=False):
    fig, ax = plt.subplots(figsize=(W, 3.1), layout="constrained")
    hb = F.density(ax, x, y, xl, yl)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    if colorbar:
        cb = fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Products per bin", fontsize=7); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
    F.save(fig, out, name)


def main(out, tr_csv):
    os.makedirs(out, exist_ok=True)
    s = pd.read_csv(os.path.join(RES, "grocerydb_validation_scores.csv"))
    c = pd.read_csv(os.path.join(RES, "grocerydb_validation_by_category.csv"), index_col=0)
    scatter_density(out, "Figure_1_reproduction", s.FPro_12P_ours.values, s.f_FPro.values,
                    "FPro, this study (12 nutrients)", "Published FPro (GroceryDB)", colorbar=True)
    six = s.dropna(subset=["FPro_6P"])
    scatter_density(out, "Figure_2_six_nutrients", six.FPro_6P.values, six.f_FPro.values,
                    "FPro, 6 label nutrients", "Published FPro (GroceryDB)", colorbar=True)
    fig, ax = plt.subplots(figsize=(W, 3.3), layout="constrained")
    ax.plot([0, 1], [0, 1], color=F.MUTED, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.scatter(c.median_6P, c.median_12P_published, s=14, color=F.BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    for name in (c.median_6P - c.median_12P_published).abs().sort_values(ascending=False).index[:4]:
        ax.annotate(F.pretty(name), (c.loc[name, "median_6P"], c.loc[name, "median_12P_published"]),
                    xytext=(-6, 3), textcoords="offset points", ha="right", va="bottom", fontsize=6.5)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Category median, 6 label nutrients",
           ylabel="Category median, published")
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_yticks([0, .25, .5, .75, 1])
    ax.text(0.97, 0.04, f"{len(c)} categories\nSpearman ρ = {spearmanr(c.median_6P, c.median_12P_published)[0]:.3f}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=7)
    F.save(fig, out, "Figure_3_category_medians")

    tr = pd.read_csv(tr_csv).rename(columns={"FPro_orig": "FPro"})
    fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
    ax.hist(tr.FPro, bins=np.linspace(0, 1, 41), color=F.BLUE, edgecolor="white", linewidth=0.4)
    med = tr.FPro.median(); ax.axvline(med, color=F.INK, linewidth=0.8)
    ax.text(med - 0.015, ax.get_ylim()[1] * 0.97, f"median {med:.2f}", ha="right", va="top", fontsize=7.5)
    ax.set(xlim=(0, 1), xlabel="FPro", ylabel="Products")
    ax.yaxis.grid(True, color=F.GRID, linewidth=0.5); ax.set_axisbelow(True)
    F.save(fig, out, "Figure_5_turkiye_distribution")
    fig, ax = plt.subplots(figsize=(W, 2.8), layout="constrained")
    groups = [(f"NOVA {k}", tr[tr.OFF_nova_group == k].FPro) for k in [1, 2, 3, 4]]
    groups.append(("No label", tr[tr.OFF_nova_group.isna()].FPro))
    groups = [(g, v) for g, v in groups if len(v)]
    F.boxes(ax, [v for _, v in groups]); ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{g}\n(n={len(v):,})" for g, v in groups], fontsize=6.5)
    ax.set(ylim=(0, 1), ylabel="FPro", xlabel="Open Food Facts NOVA group")
    ax.yaxis.grid(True, color=F.GRID, linewidth=0.5); ax.set_axisbelow(True)
    F.save(fig, out, "Figure_6_turkiye_by_off_nova")


if __name__ == "__main__":
    main(*sys.argv[1:])
