# -*- coding: utf-8 -*-
"""
Reviewer comments on classification and agreement:
  - 4x4 confusion matrix, macro-F1, balanced accuracy, Cohen's kappa, quadratic weighted kappa and the
    majority-class baseline, against Open Food Facts NOVA groups (Türkiye) and in grouped CV (FNDDS);
  - Bland-Altman limits of agreement and Lin's concordance correlation coefficient (CCC) for the reduced
    panels against the twelve-nutrient score, at product and category level;
  - an ordinal sensitivity score F_ord = (p2 + 2 p3 + 3 p4) / 3 next to FPro = (1 - p1 + p4) / 2.

    python revision_agreement.py <validation_scores.csv> <carb_dir> <off_turkey_raw.parquet> <repro_dir> <out_dir>
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

import turkish_grocerydb as tg

CAT = "harmonized single category"


def class_metrics(y, yhat, label):
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    p, r, f, n = precision_recall_fscore_support(y, yhat, labels=[1, 2, 3, 4], zero_division=0)
    maj = pd.Series(y).mode()[0]
    row = {"set": label, "n": len(y), "accuracy": (y == yhat).mean(), "majority_class": maj,
           "majority_baseline_accuracy": (y == maj).mean(), "balanced_accuracy": balanced_accuracy_score(y, yhat),
           "macro_F1": f1_score(y, yhat, average="macro", labels=[1, 2, 3, 4], zero_division=0),
           "cohen_kappa": cohen_kappa_score(y, yhat), "quadratic_weighted_kappa": cohen_kappa_score(y, yhat, weights="quadratic")}
    for k in range(4):
        row[f"precision_NOVA{k + 1}"], row[f"recall_NOVA{k + 1}"], row[f"F1_NOVA{k + 1}"], row[f"n_NOVA{k + 1}"] = p[k], r[k], f[k], n[k]
    cm = pd.DataFrame(confusion_matrix(y, yhat, labels=[1, 2, 3, 4]), index=[f"ref NOVA{k}" for k in range(1, 5)],
                      columns=[f"pred NOVA{k}" for k in range(1, 5)])
    return row, cm


def ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sxy = np.cov(x, y, bias=True)[0, 1]
    return 2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def bland_altman(a, b):
    """a = reduced panel, b = reference (12P). Also the slope of the difference on the mean (proportional bias)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, m = a - b, (a + b) / 2
    sd = d.std(ddof=1)
    slope = np.polyfit(m, d, 1)[0]
    return {"n": len(d), "bias": d.mean(), "sd_diff": sd, "LoA_low": d.mean() - 1.96 * sd, "LoA_high": d.mean() + 1.96 * sd,
            "share_outside_LoA": ((d < d.mean() - 1.96 * sd) | (d > d.mean() + 1.96 * sd)).mean(),
            "proportional_bias_slope": slope, "MAE": np.abs(d).mean(), "CCC": ccc(a, b),
            "pearson": np.corrcoef(a, b)[0, 1], "spearman": spearmanr(a, b)[0]}


def ordinal(P):
    P = np.asarray(P)
    return (P[:, 1] + 2 * P[:, 2] + 3 * P[:, 3]) / 3, (1 - P[:, 0] + P[:, 3]) / 2


def main(val_csv, carb_dir, tr_parquet, repro_dir, out):
    os.makedirs(out, exist_ok=True)
    # ---------- A. classification metrics ----------
    rows, cms = [], {}
    oof = np.load(f"{carb_dir}/carb_cv_oof.npz")
    for k in ["6P", "6P_H", "7P", "7P_H"]:
        r, cm = class_metrics(oof["y"], oof[k].argmax(1) + 1, f"FNDDS grouped CV, {k.replace('_', '-')}")
        rows.append(r); cms[r["set"]] = cm
    t = pd.read_csv(f"{carb_dir}/carb_turkey_scores.csv")
    lab = t[t.OFF_nova_group.between(1, 4)]
    for k, name in [("orig", "original panels"), ("harm", "harmonised panels")]:
        r, cm = class_metrics(lab.OFF_nova_group, lab[f"NOVA_{k}"], f"Türkiye vs Open Food Facts NOVA, {name}")
        rows.append(r); cms[r["set"]] = cm
    cls = pd.DataFrame(rows)
    cls.round(4).to_csv(f"{out}/classification_metrics.csv", index=False)
    with open(f"{out}/confusion_matrices.txt", "w") as fh:
        for k, cm in cms.items():
            fh.write(f"## {k}\n{cm.to_string()}\n\n")
    print(cls[["set", "n", "accuracy", "majority_baseline_accuracy", "balanced_accuracy", "macro_F1", "cohen_kappa",
               "quadratic_weighted_kappa"]].round(3).to_string(index=False))
    print(cms[f"Türkiye vs Open Food Facts NOVA, original panels"].to_string())
    # NOVA 3 error analysis: which categories are NOVA3 (OFF) predicted as NOVA4?
    e = lab[(lab.OFF_nova_group == 3)].copy()
    e["first_cat"] = e.category.fillna("").str.split("; ").str[-1]
    err = e.groupby("first_cat").apply(lambda g: pd.Series({"n": len(g), "pred_NOVA4": (g.NOVA_orig == 4).sum(),
                                                             "median_FPro": g.FPro_orig.median()}))
    err = err[err.n >= 5].sort_values("pred_NOVA4", ascending=False)
    err.to_csv(f"{out}/nova3_error_by_category.csv")
    print("\nOFF NOVA 3 products, most specific category (n>=5):\n", err.head(15).to_string())

    # ---------- B. agreement with the twelve-nutrient score ----------
    v = pd.read_csv(val_csv)
    ba = {}
    for k in ["FPro_7P", "FPro_6P"]:
        s = v.dropna(subset=[k, "f_FPro"])
        ba[f"GroceryDB products, {k[5:]} vs published 12P"] = bland_altman(s[k], s.f_FPro)
        cat = s.groupby(CAT).agg(n=("f_FPro", "size"), m12=("f_FPro", "median"), mr=(k, "median"))
        cat = cat[cat.n >= 50]
        ba[f"GroceryDB category medians, {k[5:]} vs published 12P"] = {
            **bland_altman(cat.mr, cat.m12), "max_abs_diff": (cat.mr - cat.m12).abs().max()}
    # Türkiye: reduced vs 12P on products declaring >= 10 nutrients
    raw = pd.read_parquet(tr_parquet)
    t2 = tg.build_nutrient_df(raw)
    t2 = t2[t2[tg.P6].notna().all(axis=1) & ~t2.implausible & (t2.n_nutrients >= 10)].copy()
    m12 = pickle.load(open(f"{repro_dir}/fpro_models.pkl", "rb"))
    m6 = pickle.load(open(f"{repro_dir}/fpro_models_6P.pkl", "rb"))
    m7 = pickle.load(open(f"{repro_dir}/fpro_models_7P.pkl", "rb"))
    f12 = tg.compute_fpro(t2, m12, tg.NUTRIENT_COLS).FPro.values
    has_f = t2["Fiber, total dietary"].notna().values
    fr = np.where(has_f, tg.compute_fpro(t2, m7, tg.P7).FPro.values, tg.compute_fpro(t2, m6, tg.P6).FPro.values)
    ba[f"Türkiye products declaring >=10 nutrients, reduced vs 12P"] = bland_altman(fr, f12)
    ag = pd.DataFrame(ba).T
    ag.round(4).to_csv(f"{out}/agreement_bland_altman_ccc.csv")
    print("\n", ag[["n", "bias", "LoA_low", "LoA_high", "proportional_bias_slope", "MAE", "CCC", "spearman"]].round(3).to_string())

    # Bland-Altman figure (GroceryDB products, 6P)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 75 / 25.4))
    for ax, k, lbl in [(axes[0], "FPro_6P", "a  Six-nutrient panel"), (axes[1], "FPro_7P", "b  Seven-nutrient panel")]:
        s = v.dropna(subset=[k, "f_FPro"]); a, b = s[k].values, s.f_FPro.values
        d, m = a - b, (a + b) / 2; mu, sd = d.mean(), d.std(ddof=1)
        ax.hexbin(m, d, gridsize=60, cmap="Blues", mincnt=1, bins="log", linewidths=0)
        for yv, ls in [(mu, "-"), (mu - 1.96 * sd, "--"), (mu + 1.96 * sd, "--")]:
            ax.axhline(yv, color="#f47230", lw=0.9, ls=ls)
        import matplotlib.patheffects as pe
        halo = [pe.withStroke(linewidth=2, foreground="white")]
        ax.text(0.02, mu + 1.96 * sd + 0.02, f"upper limit {mu + 1.96 * sd:.2f}", ha="left", va="bottom", fontsize=6, path_effects=halo)
        ax.text(0.02, mu - 1.96 * sd - 0.02, f"lower limit {mu - 1.96 * sd:.2f}", ha="left", va="top", fontsize=6, path_effects=halo)
        ax.text(0.02, mu + 0.02, f"bias {mu:+.3f}", ha="left", va="bottom", fontsize=6, path_effects=halo)
        ax.set(xlim=(0, 1), ylim=(-0.75, 0.75), xlabel="Mean of reduced-panel and published FPro",
               ylabel="Reduced-panel minus published FPro")
        ax.set_title(f"{lbl} (n = {len(d):,}; CCC = {ccc(a, b):.2f})", loc="left", fontsize=7.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ["png", "pdf", "tiff"]:
        fig.savefig(f"{out}/Fig_bland_altman.{ext}", dpi=600)

    # ---------- C. ordinal sensitivity score ----------
    rows = {}
    for k in ["6P", "7P"]:
        fo, fp = ordinal(oof[k])
        rows[f"FNDDS grouped CV, {k}"] = {"spearman_FPro_Ford": spearmanr(fo, fp)[0], "mean_abs_diff": np.abs(fo - fp).mean(),
                                         "max_abs_diff": np.abs(fo - fp).max(),
                                         "mean_abs_diff_true_NOVA2or3": np.abs(fo - fp)[np.isin(oof["y"], [2, 3])].mean()}
        Y = oof["y"]
        rows[f"FNDDS grouped CV, {k}"]["spearman_with_true_class_FPro"] = spearmanr(fp, Y)[0]
        rows[f"FNDDS grouped CV, {k}"]["spearman_with_true_class_Ford"] = spearmanr(fo, Y)[0]
    o = pd.DataFrame(rows).T
    o.round(4).to_csv(f"{out}/ordinal_sensitivity.csv")
    print("\n", o.round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:6])
