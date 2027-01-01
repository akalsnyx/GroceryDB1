# -*- coding: utf-8 -*-
"""
Controls for the product- and category-level agreement (Tables S7, S8, S9 and the score structure in Section 5).

    python revision_controls.py <training_csv> <grocerydb_foods_csv> <validation_scores_csv> <out_dir>

training_csv          : GroceryDB_training_dataset_SRFNDSS_2001_2018_NOVA123_multi_compositions_12Nutrients.csv
grocerydb_foods_csv   : GroceryDB_foods.csv
validation_scores_csv : results/grocerydb_validation_scores.csv

Table S7: reduced panels against the published scores and against the re-implemented 12P model.
Table S8: medians of random groups of the same sizes, and of equal samples per category.
Table S9: single nutrients added to the six-nutrient panel, one forest of 500 trees per panel,
          with resampling of products, brands and categories, and five random seeds.
The run takes about two minutes on a few cores.
"""
import os
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier

CAT = "harmonized single category"
P6 = ["Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Sodium", "Fatty acids, total saturated"]
# column order matters: the forests draw candidate features by position
P12 = ["Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Fiber, total dietary", "Calcium", "Iron",
       "Sodium", "Vitamin C", "Cholesterol", "Fatty acids, total saturated", "Total Vitamin A"]
PANELS = {"6P": P6, "6P+iron": P6 + ["Iron"], "6P+calcium": P6 + ["Calcium"],
          "6P+fibre": P6 + ["Fiber, total dietary"], "6P+vitamin A": P6 + ["Total Vitamin A"], "12P": P12}
SEEDS = (42, 1, 2, 3, 4)


def ccc(a, b):
    return 2 * np.cov(a, b, ddof=0)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def interval(x):
    return np.percentile(x, [2.5, 97.5], axis=0)


# ---------------------------------------------------------------- Table S7
def agreement(a, b, rng):
    n, d = len(a), a - b
    boot = []
    for _ in range(1000):
        i = rng.integers(0, n, n)
        boot.append(ccc(a[i], b[i]))
    lo, hi = interval(boot)
    sd = d.std(ddof=1)
    return {"n": n, "ccc": ccc(a, b), "ccc_lo": lo, "ccc_hi": hi, "spearman": spearmanr(a, b)[0],
            "mean_diff": d.mean(), "loa_lo": d.mean() - 1.96 * sd, "loa_hi": d.mean() + 1.96 * sd,
            "mean_abs_diff": np.abs(d).mean(), "pct_gt_0.10": 100 * (np.abs(d) > .1).mean(),
            "pct_gt_0.20": 100 * (np.abs(d) > .2).mean(), "slope": np.polyfit((a + b) / 2, d, 1)[0]}


# ---------------------------------------------------------------- Table S8
def median_agreement(codes, a, b):
    t = pd.DataFrame({"c": codes, "a": a, "b": b}).groupby("c").median()
    return spearmanr(t.a, t.b)[0], ccc(t.a.values, t.b.values), (t.a - t.b).abs().mean()


def aggregation_controls(v, rng):
    g = v[v[CAT].map(v[CAT].value_counts()) >= 50].copy()
    codes = pd.factorize(g[CAT])[0]
    a, rows = g.FPro_6P.values, []

    def add(reference, grouping, values):
        values = np.atleast_2d(values)
        row = {"reference": reference, "grouping": grouping}
        for j, m in enumerate(("spearman", "ccc", "mean_abs_diff")):
            row[m] = values[:, j].mean()
            if len(values) > 1:
                row[m + "_lo"], row[m + "_hi"] = interval(values[:, j])
        rows.append(row)

    for ref, name in (("f_FPro", "published 12P"), ("FPro_12P_ours", "re-implemented 12P")):
        b = g[ref].values
        add(name, "categories, all products", median_agreement(codes, a, b))
        add(name, "random groups of the same sizes",
            [median_agreement(rng.permutation(codes), a, b) for _ in range(1000)])
    b = g.f_FPro.values
    members = [np.where(codes == k)[0] for k in range(codes.max() + 1)]
    for m in (10, 25, 50):
        res = []
        for _ in range(1000):
            s = np.array([rng.choice(i, m, replace=False) for i in members])
            x, y = np.median(a[s], 1), np.median(b[s], 1)
            res.append((spearmanr(x, y)[0], ccc(x, y), np.abs(x - y).mean()))
        add("published 12P", f"categories, {m} products each", res)

    t = g.groupby(CAT).agg(n=("f_FPro", "size"), a=("FPro_6P", "median"), b=("f_FPro", "median"))
    rho, p = spearmanr(t.n, (t.a - t.b).abs())
    within = np.array([spearmanr(x.FPro_6P, x.f_FPro)[0] for _, x in g.groupby(CAT)])
    between = 1 - (g.f_FPro - g.groupby(CAT).f_FPro.transform("mean")).var() / g.f_FPro.var()
    notes = {"size_vs_abs_median_diff_rho": rho, "size_vs_abs_median_diff_p": p,
             "within_category_spearman_median": np.median(within), "within_category_spearman_min": within.min(),
             "within_category_spearman_max": within.max(), "between_category_variance_share": between}
    return pd.DataFrame(rows), pd.Series(notes, name="value")


# ---------------------------------------------------------------- Table S9
def fit_predict(train, y, cols, X, seed):
    Xs, ys = SMOTE(random_state=seed).fit_resample(train[cols].values, y)
    rf = RandomForestClassifier(500, max_features="sqrt", max_depth=260, random_state=seed, n_jobs=-1)
    return rf.fit(Xs, ys).predict_proba(X[cols].values)


def fpro(p):
    return (1 - p[:, 0] + p[:, 3]) / 2


def resample(d, rng, groups=None, B=2000):
    """Percentile interval of the mean, over products or over whole groups."""
    n = len(d)
    if groups is None:
        return interval([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    c = pd.factorize(groups)[0]
    s, m = np.bincount(c, d), np.bincount(c)
    k, out = len(m), []
    for _ in range(B):
        i = rng.integers(0, k, k)
        out.append(s[i].sum() / m[i].sum())
    return interval(out)


def single_nutrients(training_csv, foods_csv, rng):
    tr = pd.read_csv(training_csv)
    y = tr.novaclass.astype(int).values
    d = pd.read_csv(foods_csv, low_memory=False)
    d = d[d.f_FPro.notna()]
    raw = d[P12].where(d[P12] >= 0)
    ok = raw[P6].notna().all(axis=1)
    d, raw = d[ok].reset_index(drop=True), raw[ok].reset_index(drop=True)
    with np.errstate(divide="ignore"):
        X = np.log(raw.fillna(0)).replace(-np.inf, -20)
    pub, cat = d.f_FPro.values, d[CAT].values
    brand = np.where(d.brand.isna(), "NA_" + d.index.astype(str), d.brand.astype(str))

    prob = {k: fit_predict(tr, y, c, X, 42) for k, c in PANELS.items()}
    err = {k: np.abs(fpro(p) - pub) for k, p in prob.items()}
    rows = []
    for a, b in (("6P+calcium", "6P+iron"), ("6P+fibre", "6P+iron"), ("6P+vitamin A", "6P+iron"),
                 ("6P", "6P+iron"), ("6P", "6P+calcium")):
        diff = err[a] - err[b]
        row = {"comparison": f"{a} minus {b}", "estimate": diff.mean()}
        for name, g in (("products", None), ("brands", brand), ("categories", cat)):
            row[name + "_lo"], row[name + "_hi"] = resample(diff, rng, g)
        rows.append(row)
    contrast = pd.DataFrame(rows)

    gain = err["6P"] - err["6P+iron"]
    state = np.where(raw.Iron.isna(), "missing", np.where(raw.Iron == 0, "zero", "positive"))
    iron = pd.DataFrame({"iron_value": state, "gain": gain}).groupby("iron_value").gain.agg(["size", "mean", "sum"])
    iron["share_of_gain"] = iron["sum"] / gain.sum()
    by_cat = pd.DataFrame({"category": cat, "gain_iron": gain, "gain_calcium": err["6P"] - err["6P+calcium"]})
    by_cat = by_cat.groupby("category").agg(n=("gain_iron", "size"), gain_iron=("gain_iron", "mean"),
                                            gain_calcium=("gain_calcium", "mean"))
    by_cat = by_cat[by_cat.n >= 50]

    f6, c6 = fpro(prob["6P"]), prob["6P"].argmax(1) + 1
    mid = (f6 > .4) & (f6 < .6)
    structure = pd.Series(c6[mid]).value_counts().sort_index().rename_axis("predicted_NOVA").to_frame("products")
    structure["share"] = structure.products / mid.sum()

    seeds = []
    for s in SEEDS:
        row = {"seed": s}
        for k, c in PANELS.items():
            if k != "12P":
                e = err[k] if s == 42 else np.abs(fpro(fit_predict(tr, y, c, X, s)) - pub)
                row[k] = e.mean()
        row["calcium minus iron"] = row["6P+calcium"] - row["6P+iron"]
        seeds.append(row)
    no_cereal = gain[cat != "cereal"].mean()
    return {"S9_single_nutrient_contrasts": contrast, "S9_iron_gain_by_iron_value": iron.drop(columns="sum").reset_index(),
            "S9_gain_by_category": by_cat.reset_index(), "S9_five_seeds": pd.DataFrame(seeds),
            "fpro_0.4_to_0.6_predicted_class": structure.reset_index()}, no_cereal


def main(training_csv, foods_csv, scores_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    v = pd.read_csv(scores_csv).dropna(subset=["f_FPro", "FPro_12P_ours", "FPro_7P", "FPro_6P"]).reset_index(drop=True)
    rng = np.random.default_rng(42)
    s7 = pd.DataFrame([{"panel": p[5:], "reference": name, **agreement(v[p].values, v[ref].values, rng)}
                       for ref, name in (("f_FPro", "published 12P"), ("FPro_12P_ours", "re-implemented 12P"))
                       for p in ("FPro_7P", "FPro_6P")])
    s8, notes = aggregation_controls(v, rng)
    tables, no_cereal = single_nutrients(training_csv, foods_csv, np.random.default_rng(42))
    notes["iron_gain_without_breakfast_cereals"] = no_cereal
    tables = {"S7_agreement": s7, "S8_aggregation_controls": s8,
              "S8_S9_notes": notes.rename_axis("quantity").reset_index(), **tables}
    for name, t in tables.items():
        t.round(4).to_csv(os.path.join(out_dir, name + ".csv"), index=False)
        print("\n" + name + "\n" + t.round(4).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
