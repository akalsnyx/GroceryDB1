# Yayin sekilleri: 600 dpi PNG + TIFF ve vektor PDF
#   %run figures.py
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

DRIVE = "/content/drive/MyDrive"
RESULTS = ("https://raw.githubusercontent.com/akalsnyx/GroceryDB1/"
           "8ec2fb4a847de4ea98dca5fadec7953a3ce56fd9/results")
DPI = 600
MIN_N = 30

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, BLUE_LIGHT, BLUE_DARK = "#257de0", "#cce3fd", "#0e3d7e"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

COUNTRY = {"Türkiye": "Türkiye", "Almanya": "Germany", "Fransa": "France", "İspanya": "Spain",
           "İtalya": "Italy", "Birleşik Krallık": "United Kingdom", "ABD": "United States"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def pretty(name):
    name = str(name).split(" / ")[-1].replace("-", " ")
    return name[:1].upper() + name[1:]


def save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=DPI)
    fig.savefig(os.path.join(out_dir, name + ".tiff"), dpi=DPI, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    plt.close(fig)
    print("  ", name)


def panel_label(ax, letter):
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")


def boxes(ax, data, horizontal=False):
    kw = dict(showfliers=False, patch_artist=True, widths=0.6,
              boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE, linewidth=0.7),
              medianprops=dict(color=BLUE_DARK, linewidth=1.4),
              whiskerprops=dict(color=MUTED, linewidth=0.7), capprops=dict(color=MUTED, linewidth=0.7))
    if not horizontal:
        return ax.boxplot(data, **kw)
    try:
        return ax.boxplot(data, orientation="horizontal", **kw)
    except (TypeError, AttributeError):  # eski matplotlib
        return ax.boxplot(data, vert=False, **kw)


def density(ax, x, y, xlabel, ylabel):
    hb = ax.hexbin(x, y, gridsize=55, bins="log", cmap=SEQ, extent=(0, 1, 0, 1), mincnt=1, linewidths=0)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xlabel, ylabel=ylabel, aspect="equal")
    ax.text(0.97, 0.04, f"n = {len(x):,}\nSpearman ρ = {spearmanr(x, y)[0]:.3f}\nmean |Δ| = {np.abs(x - y).mean():.3f}",
            transform=ax.transAxes, va="bottom", ha="right", fontsize=7)
    return hb


def fig_validation(out_dir, results=RESULTS):
    s = pd.read_csv(f"{results}/grocerydb_validation_scores.csv")
    c = pd.read_csv(f"{results}/grocerydb_validation_by_category.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained")
    fig.get_layout_engine().set(wspace=0.08)
    ticks = [0, 0.25, 0.5, 0.75, 1]

    density(axes[0], s.FPro_12P_ours.values, s.f_FPro.values, "FPro, this study (12 nutrients)", "Published FPro (GroceryDB)")
    six = s.dropna(subset=["FPro_6P"])
    hb = density(axes[1], six.FPro_6P.values, six.f_FPro.values, "FPro, 6 label nutrients", "Published FPro (GroceryDB)")
    cb = fig.colorbar(hb, ax=axes[1], fraction=0.046, pad=0.03)
    cb.set_label("Products per bin", fontsize=7); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)

    ax = axes[2]
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.scatter(c.median_6P, c.median_12P_published, s=12, color=BLUE, edgecolor="white", linewidth=0.5, zorder=3)
    far = (c.median_6P - c.median_12P_published).abs().sort_values(ascending=False).index[:4]
    for name in far:
        x, y = c.loc[name, "median_6P"], c.loc[name, "median_12P_published"]
        ax.annotate(pretty(name), (x, y), xytext=(-6, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.5, color=INK)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Category median, 6 label nutrients",
           ylabel="Category median, published")
    rho = spearmanr(c.median_6P, c.median_12P_published)[0]
    ax.text(0.97, 0.04, f"{len(c)} categories\nSpearman ρ = {rho:.3f}", transform=ax.transAxes,
            va="bottom", ha="right", fontsize=7)
    for a, letter in zip(axes, "abc"):
        a.set_xticks(ticks); a.set_yticks(ticks)
        panel_label(a, letter)
    save(fig, out_dir, "Fig1_validation")


def fig_turkey_overview(out_dir, tr):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.28, width_ratios=[1, 1.1]))
    ax = axes[0]
    ax.hist(tr.FPro, bins=np.linspace(0, 1, 41), color=BLUE, edgecolor="white", linewidth=0.4)
    med = tr.FPro.median()
    ax.axvline(med, color=INK, linewidth=0.8)
    ax.text(med - 0.015, ax.get_ylim()[1] * 0.97, f"median {med:.2f}", ha="right", va="top", fontsize=7.5)
    ax.set(xlim=(0, 1), xlabel="FPro", ylabel="Products")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)

    ax = axes[1]
    groups = [(f"NOVA {k}", tr[tr.OFF_nova_group == k].FPro) for k in [1, 2, 3, 4]]
    groups.append(("No label", tr[tr.OFF_nova_group.isna()].FPro))
    groups = [(g, v) for g, v in groups if len(v)]
    boxes(ax, [v for _, v in groups])
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels([f"{g}\n(n={len(v):,})" for g, v in groups], fontsize=6.5)
    ax.set(ylim=(0, 1), ylabel="FPro", xlabel="Open Food Facts NOVA group")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for a, letter in zip(axes, "ab"):
        panel_label(a, letter)
    save(fig, out_dir, "Fig2_turkiye_overview")


def fig_turkey_subgroups(out_dir, cc):
    t = cc[(cc.country == "Türkiye") & cc.food_subgroup.notna()]
    g = t.groupby("food_subgroup")["FPro"]
    keep = g.size()[g.size() >= MIN_N].index
    order = g.median()[keep].sort_values().index
    fig, ax = plt.subplots(figsize=(4.6, 0.24 * len(order) + 0.8))
    boxes(ax, [t[t.food_subgroup == s].FPro for s in order], horizontal=True)
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([f"{pretty(s.replace('en:', ''))}  ({g.size()[s]})" for s in order])
    ax.set(xlim=(0, 1), xlabel="FPro")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    save(fig, out_dir, "Fig3_turkiye_food_subgroups")


def fig_countries(out_dir, ci, pivot):
    col = "6P_altgrup"
    parsed = ci[col].str.extract(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]").astype(float)
    parsed.columns = ["diff", "lo", "hi"]
    parsed = parsed.sort_values("diff")

    pv = pivot.drop(columns=[c for c in pivot.columns if c not in COUNTRY])
    pv = pv[~pv.index.str.contains("grup yok")].dropna(subset=["Türkiye"]).sort_values("Türkiye", ascending=False)
    cols = ["Türkiye"] + [c for c in parsed.index if c in pv.columns]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.22 * len(pv) + 1.3), gridspec_kw=dict(wspace=0.75, width_ratios=[0.8, 1.5]))
    ax = axes[0]
    y = np.arange(len(parsed))
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.hlines(y, parsed.lo, parsed.hi, color=BLUE, linewidth=1.4)
    ax.scatter(parsed["diff"], y, s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([COUNTRY[c] for c in parsed.index])
    ax.set_ylim(-0.6, len(parsed) - 0.4)
    ax.set_xlabel("Difference in mean FPro from Türkiye\n(standardised to Türkiye's food mix)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.text(0, len(parsed) - 0.45, " Türkiye", fontsize=7, color=MUTED, va="bottom", ha="left")

    ax = axes[1]
    vals = pv[cols].values.astype(float)
    im = ax.imshow(vals, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([COUNTRY[c] for c in cols], rotation=35, ha="right")
    ax.set_yticks(range(len(pv))); ax.set_yticklabels([pretty(i) for i in pv.index])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(pv)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2); ax.tick_params(which="minor", length=0)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not np.isnan(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=6.3,
                        color="white" if vals[i, j] > 0.62 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Median FPro", fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)
    for a, letter in zip(axes, "ab"):
        panel_label(a, letter)
    save(fig, out_dir, "Fig4_countries")


def main(drive=DRIVE, results=RESULTS):
    base = os.path.join(drive, "fpro_ulke")
    out_dir = os.path.join(base, "figures")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Sekiller ({DPI} dpi PNG ve TIFF, vektor PDF):")
    fig_validation(out_dir, results)
    fig_turkey_overview(out_dir, pd.read_csv(os.path.join(drive, "TurkishGroceryDB_FPro_7P.csv")))
    fig_turkey_subgroups(out_dir, pd.read_csv(os.path.join(base, "fpro_ulkeler.csv"), dtype={"code": str}))
    fig_countries(out_dir, pd.read_csv(os.path.join(base, "saglamlik_guven_araliklari.csv"), index_col=0),
                  pd.read_csv(os.path.join(base, "saglamlik_altgrup_x_ulke.csv"), index_col=0))
    print("->", out_dir)


if __name__ == "__main__":
    main()
