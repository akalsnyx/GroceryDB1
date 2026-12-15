# -*- coding: utf-8 -*-
"""
Reviewer comments on SMOTE, probability calibration and feature ablation.

Part 1 (calibration): grouped cross-validation (groups = food description) for 12P, 7P and 6P with
  SMOTE inside the training folds (main analysis), no resampling, and class-weighted forests.
  Reports accuracy, balanced accuracy, macro-F1, multi-class Brier score, log-loss and expected
  calibration error (top label, 15 bins), plus reliability curves for P(NOVA 4).

Part 2 (ablation): the six mandatory nutrients plus every subset of the six other nutrients of the
  original panel (2^6 = 64 panels, from 6P to 12P), and the six leave-one-out panels that drop one
  mandatory nutrient from 12P. Each panel is trained once on the full FNDDS table (SMOTE, one forest of
  500 trees, i.e. a lighter version of the five-forest ensemble) and scored on GroceryDB products;
  agreement with the published twelve-nutrient FPro is reported at product and category level.
  No panel is selected on these data, so no nested validation is needed: the results describe
  information loss, they do not choose a deployment panel.

    python revision_calibration_ablation.py <training_csv> <GroceryDB_foods.csv> <out_dir> [calib|ablation|all]
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

import turkish_grocerydb as tg

SEED = 42
EXTRA = ["Fiber, total dietary", "Calcium", "Iron", "Vitamin C", "Cholesterol", "Total Vitamin A"]
SHORT = {"Fiber, total dietary": "fibre", "Calcium": "Ca", "Iron": "Fe", "Vitamin C": "vitC", "Cholesterol": "chol",
         "Total Vitamin A": "vitA", "Protein": "protein", "Total Fat": "fat", "Carbohydrate": "carb",
         "Sugars, total": "sugars", "Sodium": "sodium", "Fatty acids, total saturated": "satfat"}
CAT = "harmonized single category"


def ece(P, y, bins=15):
    conf, pred = P.max(1), P.argmax(1) + 1
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def brier(P, y):
    Y = np.eye(4)[y - 1]
    return ((P - Y) ** 2).sum(1).mean()


def calibration(train, out):
    y, g = train.novaclass.astype(int).values, train["Main food description"].values
    rows, curves, fpros = [], {}, {}
    for pname, cols in [("12P", tg.NUTRIENT_COLS), ("7P", tg.P7), ("6P", tg.P6)]:
        X = train[cols].values
        for mode in ["SMOTE", "none", "class_weight"]:
            P = np.zeros((len(y), 4))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g):
                Xt, yt = (SMOTE(random_state=SEED).fit_resample(X[tr], y[tr]) if mode == "SMOTE" else (X[tr], y[tr]))
                rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", max_depth=260, random_state=SEED, n_jobs=-1,
                                            class_weight="balanced" if mode == "class_weight" else None)
                P[te] = rf.fit(Xt, yt).predict_proba(X[te])
            pred = P.argmax(1) + 1
            fp = (1 - P[:, 0] + P[:, 3]) / 2
            fpros[(pname, mode)] = fp
            rows.append({"panel": pname, "sampling": mode, "accuracy": (pred == y).mean(),
                         "balanced_accuracy": balanced_accuracy_score(y, pred),
                         "macro_F1": f1_score(y, pred, average="macro"), "brier": brier(P, y),
                         "log_loss": log_loss(y, np.clip(P, 1e-6, 1), labels=[1, 2, 3, 4]), "ECE": ece(P, y),
                         "mean_predicted_NOVA2": P[:, 1].mean(), "observed_NOVA2": (y == 2).mean(),
                         "mean_FPro": fp.mean()})
            # reliability curve for P(NOVA4)
            b = np.clip((P[:, 3] * 10).astype(int), 0, 9)
            curves[(pname, mode)] = pd.DataFrame({"p": P[:, 3], "obs": (y == 4), "bin": b}).groupby("bin").agg(
                mean_pred=("p", "mean"), obs=("obs", "mean"), n=("p", "size"))
            print(rows[-1]["panel"], mode, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)})
    res = pd.DataFrame(rows)
    for (pname, mode), fp in fpros.items():
        res.loc[(res.panel == pname) & (res.sampling == mode), "spearman_FPro_vs_SMOTE"] = spearmanr(fp, fpros[(pname, "SMOTE")])[0]
        res.loc[(res.panel == pname) & (res.sampling == mode), "mean_abs_FPro_diff_vs_SMOTE"] = np.abs(fp - fpros[(pname, "SMOTE")]).mean()
    res.round(4).to_csv(f"{out}/calibration_smote.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    col = {"SMOTE": "#257de0", "none": "#f47230", "class_weight": "#00b894"}
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 62 / 25.4), sharey=True)
    for ax, pname in zip(axes, ["12P", "7P", "6P"]):
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls="--")
        for mode in ["SMOTE", "none", "class_weight"]:
            c = curves[(pname, mode)]
            ax.plot(c.mean_pred, c.obs, marker="o", ms=3, lw=1.2, color=col[mode],
                    label={"SMOTE": "SMOTE (main)", "none": "No resampling", "class_weight": "Class weights"}[mode])
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted P(NOVA 4)", title=pname)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Observed share of NOVA 4")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout()
    for ext in ["png", "pdf", "tiff"]:
        fig.savefig(f"{out}/Fig_calibration.{ext}", dpi=600)
    print(res.round(3).to_string(index=False))


def ablation(train, foods_csv, out):
    d = pd.read_csv(foods_csv)
    d = d[d.f_FPro.notna()].copy()
    d[tg.NUTRIENT_COLS] = d[tg.NUTRIENT_COLS].where(d[tg.NUTRIENT_COLS] >= 0)
    d = d[d[tg.P6].notna().all(axis=1)].copy()
    y = train.novaclass.astype(int).values
    panels = [tuple(tg.P6) + s for r in range(len(EXTRA) + 1) for s in itertools.combinations(EXTRA, r)]
    panels += [tuple(c for c in tg.NUTRIENT_COLS if c != drop) for drop in tg.P6]   # leave one mandatory out of 12P
    rows, cat_mae = [], {}
    for cols in panels:
        cols = list(cols)
        X, yy = SMOTE(random_state=SEED).fit_resample(train[cols].values, y)
        rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", max_depth=260, random_state=SEED, n_jobs=-1).fit(X, yy)
        P = rf.predict_proba(tg.log_transform(d, cols).values)
        fp = (1 - P[:, 0] + P[:, 3]) / 2
        diff = fp - d.f_FPro.values
        added = [SHORT[c] for c in cols if c in EXTRA]
        dropped = [SHORT[c] for c in tg.NUTRIENT_COLS if c not in cols]
        key = "6P + " + ", ".join(added) if len(cols) <= 12 and set(tg.P6) <= set(cols) else "12P − " + ", ".join(dropped)
        if set(cols) == set(tg.NUTRIENT_COLS):
            key = "12P (all)"
        if cols == tg.P6:
            key = "6P"
        cm = pd.DataFrame({"c": d[CAT].values, "f": fp, "p": d.f_FPro.values}).groupby("c").agg(n=("f", "size"), f=("f", "median"), p=("p", "median"))
        cm = cm[cm.n >= 50]
        cat_mae[key] = (pd.DataFrame({"c": d[CAT].values, "a": np.abs(diff)}).groupby("c").a.mean())
        rows.append({"panel": key, "n_nutrients": len(cols), "MAE_product": np.abs(diff).mean(), "bias": diff.mean(),
                     "spearman_product": spearmanr(fp, d.f_FPro)[0], "share_abs_diff_gt_0.2": (np.abs(diff) > 0.2).mean(),
                     "MAE_category_median": (cm.f - cm.p).abs().mean(), "spearman_category_median": spearmanr(cm.f, cm.p)[0]})
        print(f"{key:45s} n={len(cols):2d} MAE {rows[-1]['MAE_product']:.3f} rho {rows[-1]['spearman_product']:.3f}", flush=True)
    res = pd.DataFrame(rows).sort_values(["n_nutrients", "MAE_product"])
    res.round(4).to_csv(f"{out}/ablation_panels.csv", index=False)
    cm = pd.DataFrame(cat_mae)
    cm.round(4).to_csv(f"{out}/ablation_category_MAE.csv")
    # best panel at each size (descriptive)
    print(res.loc[res.groupby("n_nutrients").MAE_product.idxmin()].round(3).to_string(index=False))
    # gain from adding each nutrient singly to 6P, by category
    gain = pd.DataFrame({SHORT[e]: cm["6P"] - cm[f"6P + {SHORT[e]}"] for e in EXTRA})
    gain.round(4).to_csv(f"{out}/ablation_single_addition_gain_by_category.csv")


if __name__ == "__main__":
    train_csv, foods, out = sys.argv[1:4]
    what = sys.argv[4] if len(sys.argv) > 4 else "all"
    os.makedirs(out, exist_ok=True)
    tr = pd.read_csv(train_csv)
    if what in ("calib", "all"):
        calibration(tr, out)
    if what in ("ablation", "all"):
        ablation(tr, foods, out)


def ablation_figure(out):
    """MAE against the published 12P score for every panel, by number of nutrients."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    a = pd.read_csv(f"{out}/ablation_panels.csv")
    sub = a[a.panel.str.startswith("6P") | (a.panel == "12P (all)")]
    loo = a[a.panel.str.startswith("12P −")]
    best = sub.loc[sub.groupby("n_nutrients").MAE_product.idxmin()].sort_values("n_nutrients")
    fig, ax = plt.subplots(figsize=(120 / 25.4, 80 / 25.4))
    rng = np.random.default_rng(0)
    ax.scatter(sub.n_nutrients + rng.uniform(-0.12, 0.12, len(sub)), sub.MAE_product, s=10, color="#9dc8f7", edgecolor="none",
               label="6P + any subset of the other six")
    ax.plot(best.n_nutrients, best.MAE_product, color="#257de0", lw=1.4, marker="o", ms=3.5, label="Best panel of each size")
    ax.scatter(loo.n_nutrients - 0.25, loo.MAE_product, s=14, color="#f47230", marker="D", edgecolor="none", label="12P minus one mandatory nutrient")
    halo = [pe.withStroke(linewidth=2, foreground="white")]
    prev = set()
    for _, r in best.iterrows():
        cur = set(r.panel.split("+ ")[-1].split(", ")) if "+" in r.panel else set()
        if 7 <= r.n_nutrients <= 11:
            txt = " ".join("+" + x for x in sorted(cur - prev)) + ("".join(" −" + x for x in sorted(prev - cur)))
            ax.text(r.n_nutrients + 0.12, r.MAE_product + 0.0015, txt, fontsize=6, path_effects=halo)
        prev = cur
    s = loo[loo.panel == "12P − sodium"].iloc[0]
    ax.text(s.n_nutrients - 0.35, s.MAE_product, "−sodium", ha="right", va="center", fontsize=6, path_effects=halo)
    ax.set(xlabel="Number of nutrients in the panel", ylabel="Mean absolute difference from published FPro",
           xticks=range(6, 13), ylim=(0, None))
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="lower left")
    fig.tight_layout()
    for ext in ["png", "pdf", "tiff"]:
        fig.savefig(f"{out}/Fig_ablation.{ext}", dpi=600)
