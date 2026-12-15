# -*- coding: utf-8 -*-
"""
Carbohydrate harmonisation (reviewer comment: US 'Total Carbohydrate' includes dietary fibre,
EU/Turkish 'carbohydrate' does not).

The FNDDS training data and GroceryDB (US labels) report total carbohydrate, so the original
6P/7P models expect fibre-inclusive carbohydrate, whereas Open Food Facts products sold in the EU
or Türkiye report available (fibre-free) carbohydrate.

Harmonised models (6P-H, 7P-H) are trained on available carbohydrate = total carbohydrate - fibre,
which is the EU definition, so EU/Turkish labels can be used without conversion.

    python revision_carb.py <training_csv> <GroceryDB_foods.csv> <off_turkey_raw.parquet> <out_dir>
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import label_binarize

import turkish_grocerydb as tg

C, F, CAV = "Carbohydrate", "Fiber, total dietary", "Carbohydrate (available)"
P6H = [CAV if c == C else c for c in tg.P6]
P7H = [CAV if c == C else c for c in tg.P7]
N_TREES_FINAL, N_TREES_CV, SEED = 1800, 300, 42


def add_available_carb_log(train):
    """Training table is in ln units, missing/zero = -20."""
    c = np.where(train[C] <= -19.9, 0.0, np.exp(train[C]))
    f = np.where(train[F] <= -19.9, 0.0, np.exp(train[F]))
    av = np.clip(c - f, 0, None)
    with np.errstate(divide="ignore"):
        train[CAV] = np.where(av > 0, np.log(av), -20.0)
    return train


def add_available_carb_raw(df, label_type):
    """g/100 g. US labels: available = total - fibre (needs fibre). EU/TR labels: available = reported."""
    if label_type == "US":
        df[CAV] = (df[C] - df[F]).clip(lower=0).where(df[F].notna())
    else:
        df[CAV] = df[C]
    return df


def train_models(train, cols, cache):
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    X, y = SMOTE(random_state=SEED).fit_resample(train[cols].values, train.novaclass.astype(int).values)
    models = []
    for tr, _ in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        models.append(RandomForestClassifier(n_estimators=N_TREES_FINAL, max_features="sqrt", max_depth=260,
                                             random_state=SEED, n_jobs=-1).fit(X[tr], y[tr]))
    pickle.dump(models, open(cache, "wb"))
    return models


def grouped_cv(train, cols):
    """Same protocol as Section 2.3: groups = food description, SMOTE inside training folds."""
    X, y, g = train[cols].values, train.novaclass.astype(int).values, train["Main food description"].values
    P = np.zeros((len(y), 4))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g):
        Xs, ys = SMOTE(random_state=SEED).fit_resample(X[tr], y[tr])
        P[te] = RandomForestClassifier(n_estimators=N_TREES_CV, max_features="sqrt", max_depth=260,
                                       random_state=SEED, n_jobs=-1).fit(Xs, ys).predict_proba(X[te])
    Y = label_binarize(y, classes=[1, 2, 3, 4])
    return {"accuracy": accuracy_score(y, P.argmax(1) + 1),
            **{f"AUC_NOVA{k + 1}": roc_auc_score(Y[:, k], P[:, k]) for k in range(4)}}, P


def agreement(a, b):
    d = a - b
    return {"n": len(a), "spearman": spearmanr(a, b)[0], "pearson": np.corrcoef(a, b)[0, 1],
            "mean_diff": d.mean(), "mean_abs_diff": d.abs().mean(), "share_abs_diff_gt_0.2": (d.abs() > 0.2).mean()}


def main(train_csv, foods_csv, tr_parquet, out):
    os.makedirs(out, exist_ok=True)
    train = add_available_carb_log(pd.read_csv(train_csv))

    # 1) grouped cross-validation, original vs harmonised panels
    cv_rows, oof = {}, {}
    for name, cols in [("6P", tg.P6), ("6P-H", P6H), ("7P", tg.P7), ("7P-H", P7H)]:
        cv_rows[name], oof[name] = grouped_cv(train, cols)
        print(name, {k: round(v, 3) for k, v in cv_rows[name].items()})
    pd.DataFrame(cv_rows).T.round(4).to_csv(f"{out}/carb_cv.csv")
    np.savez(f"{out}/carb_cv_oof.npz", **{k.replace("-", "_"): v for k, v in oof.items()}, y=train.novaclass.values)

    models = {k: train_models(train, cols, f"{out}/models_{k}.pkl") for k, cols in
              [("6P-H", P6H), ("7P-H", P7H)]}
    orig = {"6P": pickle.load(open(os.path.join(os.path.dirname(train_csv), "fpro_models_6P.pkl"), "rb")),
            "7P": pickle.load(open(os.path.join(os.path.dirname(train_csv), "fpro_models_7P.pkl"), "rb"))}

    # 2) GroceryDB (US labels): products with fibre, so total -> available is exact
    d = pd.read_csv(foods_csv)
    d = d[d.f_FPro.notna()].copy()
    d[tg.NUTRIENT_COLS] = d[tg.NUTRIENT_COLS].where(d[tg.NUTRIENT_COLS] >= 0)
    d = d[d[tg.P7].notna().all(axis=1)].copy()
    d = add_available_carb_raw(d, "US")
    rows = {}
    for k, cols, m in [("6P", tg.P6, orig["6P"]), ("6P-H", P6H, models["6P-H"]),
                       ("7P", tg.P7, orig["7P"]), ("7P-H", P7H, models["7P-H"])]:
        d[f"F_{k}"] = tg.compute_fpro(d, m, cols).FPro.values
        rows[k] = agreement(d[f"F_{k}"], d.f_FPro)
    gdb = pd.DataFrame(rows).T
    print("\nGroceryDB, products with fibre (US labels, available carb = total - fibre):\n", gdb.round(3).to_string())
    gdb.round(4).to_csv(f"{out}/carb_grocerydb.csv")

    # 3) Türkiye (EU-style labels): original models with reported carb vs harmonised models
    raw = pd.read_parquet(tr_parquet)
    t = tg.build_nutrient_df(raw)
    t = t[t[tg.P6].notna().all(axis=1) & ~t.implausible].copy()
    t = add_available_carb_raw(t, "EU")
    has_f = t[F].notna()
    res = pd.DataFrame(index=t.index)
    res["panel"] = np.where(has_f, "7P", "6P")
    for k, cols, m, mask in [("orig", tg.P7, orig["7P"], has_f), ("orig", tg.P6, orig["6P"], ~has_f),
                             ("harm", P7H, models["7P-H"], has_f), ("harm", P6H, models["6P-H"], ~has_f)]:
        r = tg.compute_fpro(t[mask], m, cols)
        res.loc[mask, f"FPro_{k}"] = r.FPro.values
        res.loc[mask, f"NOVA_{k}"] = r.NOVA_pred.values
    res["OFF_nova_group"] = t.OFF_nova_group
    res["original_ID"] = t.original_ID
    res["category"] = t.category
    res.to_csv(f"{out}/carb_turkey_scores.csv", index=False)
    s = {}
    for p in ["7P", "6P", "all"]:
        r = res if p == "all" else res[res.panel == p]
        dd = r.FPro_harm - r.FPro_orig
        s[p] = {"n": len(r), "mean_orig": r.FPro_orig.mean(), "mean_harm": r.FPro_harm.mean(),
                "median_orig": r.FPro_orig.median(), "median_harm": r.FPro_harm.median(),
                "mean_shift": dd.mean(), "mean_abs_shift": dd.abs().mean(), "share_abs_shift_gt_0.1": (dd.abs() > 0.1).mean(),
                "spearman": spearmanr(r.FPro_orig, r.FPro_harm)[0],
                "share_NOVA4_orig": (r.NOVA_orig == 4).mean(), "share_NOVA4_harm": (r.NOVA_harm == 4).mean()}
    s = pd.DataFrame(s).T
    print("\nTürkiye, original vs harmonised models:\n", s.round(3).to_string())
    s.round(4).to_csv(f"{out}/carb_turkey_summary.csv")


if __name__ == "__main__":
    main(*sys.argv[1:5])
