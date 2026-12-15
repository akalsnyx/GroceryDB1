# -*- coding: utf-8 -*-
"""
Reviewer comments on the country comparison and the additive analysis (run in Colab):

1. Carbohydrate harmonisation: EU/Turkish products scored with models trained on available
   carbohydrate (6P-H/7P-H); US products scored with the original models (total carbohydrate),
   so each label definition meets a model trained on the same definition. As in the paper, the
   main comparison uses the six-nutrient model for every product (FPro_6P / FPro_6P_H).
2. Standardisation scenarios:
     A  current: Türkiye weights over common sub-group strata, products without a food group as one stratum
     B  products without a food group excluded
     D  pooled weights of all seven countries (B strata)
     E  equal stratum weights (B strata)
3. Shared barcodes: number of products that appear in more than one country sample; differences
   recomputed without them, and a cluster bootstrap that resamples barcodes.
4. Additives: threshold matrix (FPro < 0.3/0.4/0.5/0.6 x additives >= 1/2/3/4) for Türkiye, all
   lists and well-recognised lists only; functional classes (E-number ranges) of the additives in the
   low-score products.

Colab (one cell):
    !pip -q install duckdb imbalanced-learn huggingface_hub
    %cd /content
    !rm -rf GroceryDB1 && git clone -q https://github.com/akalsnyx/GroceryDB1.git
    %cd /content/GroceryDB1/code
    !cp ../data/GroceryDB_training_dataset_SRFNDSS_2001_2018_NOVA123_multi_compositions_12Nutrients.csv training_data.csv
    %run revision_countries.py
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

import turkish_grocerydb as tg
from revision_carb import P6H, add_available_carb_log, add_available_carb_raw
from robustness import MIN_STRATUM

DRIVE = "/content/drive/MyDrive"
TR, US = "Türkiye", "ABD"
ORDER = [TR, "Almanya", "Fransa", "İspanya", "İtalya", "Birleşik Krallık", US]
N_BOOT = 1000
N_TREES = 500
NOGROUP = "(grup yok) / (alt grup yok)"


def common(df, stratum, exclude=()):
    n = df[~df[stratum].isin(exclude)].groupby([stratum, "country"]).size().unstack("country")
    return list(n.index[(n.reindex(columns=ORDER) >= MIN_STRATUM).all(axis=1)])


def std_means(df, value, strata, weights="TR"):
    d = df[df.stratum_sub.isin(strata)]
    m = d.groupby(["country", "stratum_sub"])[value].mean().unstack("stratum_sub")[strata]
    if weights == "TR":
        w = d[d.country == TR].stratum_sub.value_counts(normalize=True).reindex(strata)
    elif weights == "pooled":
        w = d.stratum_sub.value_counts(normalize=True).reindex(strata)
    else:
        w = pd.Series(1 / len(strata), index=strata)
    return (m * w).sum(axis=1).reindex(ORDER)


def cluster_boot(df, value, strata, seed=0):
    """Resample barcodes (clusters) jointly across countries; TR weights.
    Vectorised: each replicate gives every barcode a multinomial count, rows inherit it as a weight."""
    rng = np.random.default_rng(seed)
    d = df[df.stratum_sub.isin(strata)].reset_index(drop=True)
    code_id, codes = pd.factorize(d.code)
    cell_id, cells = pd.factorize(d.country + "||" + d.stratum_sub)
    v = d[value].values
    ctry = np.array([c.split("||")[0] for c in cells]); strt = np.array([c.split("||")[1] for c in cells])
    tr_cells = ctry == TR
    out = []
    for _ in range(N_BOOT):
        w = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)))[code_id].astype(float)
        n = np.bincount(cell_id, w, len(cells)); m = np.bincount(cell_id, w * v, len(cells)) / np.where(n > 0, n, np.nan)
        cell = pd.DataFrame({"c": ctry, "s": strt, "m": m, "n": n})
        wt = cell[tr_cells].set_index("s").n.reindex(strata).fillna(0); wt = wt / wt.sum()
        mm = cell.pivot(index="c", columns="s", values="m").reindex(columns=strata)
        r = (mm * wt).sum(axis=1).reindex(ORDER)
        out.append(r - r[TR])
    b = pd.DataFrame(out)
    return pd.DataFrame({"low": b.quantile(0.025), "high": b.quantile(0.975)})


def functional_class(tag):
    """Approximate functional class from the E-number (Codex INS ranges)."""
    try:
        n = int("".join(ch for ch in tag.split(":")[-1][1:] if ch.isdigit())[:4])
    except ValueError:
        return "other"
    if 100 <= n < 200: return "colours"
    if 200 <= n < 300: return "preservatives"
    if 300 <= n < 400: return "antioxidants and acidity regulators"
    if 400 <= n < 500: return "thickeners, stabilisers and emulsifiers"
    if 500 <= n < 600: return "acidity regulators and anti-caking agents"
    if 600 <= n < 700: return "flavour enhancers"
    if 950 <= n < 970: return "sweeteners"
    if 900 <= n < 1000: return "glazing agents, gases and other"
    if n >= 1000: return "modified starches and other"
    return "other"


def main(drive=DRIVE):
    out = os.path.join(drive, "fpro_ulke", "revizyon")
    os.makedirs(out, exist_ok=True)
    pd.set_option("display.width", 250)
    df = pd.read_csv(os.path.join(drive, "fpro_ulke", "fpro_ulkeler.csv"), dtype={"code": str})
    df["food_group"] = df.food_group.fillna("(grup yok)").str.replace("en:", "", regex=False)
    df["food_subgroup"] = df.food_subgroup.fillna("(alt grup yok)").str.replace("en:", "", regex=False)
    df["stratum_sub"] = df.food_group + " / " + df.food_subgroup

    # ---- 1) harmonised scores ----
    # Colab has ~12 GB RAM: two five-forest ensembles of 500 trees, kept in memory only (no pickles).
    # Both the original and the harmonised six-nutrient models are retrained here with the same
    # settings, so the comparison between them is internally consistent.
    from imblearn.over_sampling import SMOTE
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    import gc

    def fit(train, cols):
        X, y = SMOTE(random_state=42).fit_resample(train[cols].values, train.novaclass.astype(int).values)
        ms = []
        for k, (tr, _) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
            ms.append(RandomForestClassifier(n_estimators=N_TREES, max_features="sqrt", max_depth=260,
                                             random_state=42, n_jobs=-1).fit(X[tr], y[tr]))
            print(f"  {len(cols)} nutrients, forest {k}/5", flush=True)
        return ms

    cache = os.path.join(out, "scores_6P_6PH.csv")   # checkpoint: models are trained only once
    if os.path.exists(cache):
        print("Scores found on Drive, training skipped:", cache, flush=True)
        sc = pd.read_csv(cache, dtype={"code": str})
        df = df.merge(sc, on=["code", "country"], how="left")
    else:
        train = add_available_carb_log(pd.read_csv(tg.TRAINING_CSV))
        eu = df.country != US
        print("Training the original six-nutrient model...", flush=True)
        m6 = fit(train, tg.P6)
        df["FPro_6P"] = tg.compute_fpro(df, m6, tg.P6).FPro.values
        del m6; gc.collect()
        print("Training the harmonised six-nutrient model...", flush=True)
        m6h = fit(train, P6H)
        df["FPro_6P_H"] = df.FPro_6P
        x = add_available_carb_raw(df[eu].copy(), "EU")
        df.loc[eu, "FPro_6P_H"] = tg.compute_fpro(x, m6h, P6H).FPro.values
        del m6h, x, train; gc.collect()
        df[["code", "country", "FPro_6P", "FPro_6P_H"]].to_csv(cache, index=False)
        print("Scores saved:", cache, flush=True)
    shift = (df.FPro_6P_H - df.FPro_6P).groupby(df.country).agg(["mean", lambda s: s.abs().mean()]).reindex(ORDER)
    shift.columns = ["mean_shift", "mean_abs_shift"]
    print("Shift from harmonisation by country (US unchanged by design):\n", shift.round(4).to_string())
    shift.round(4).to_csv(os.path.join(out, "harmonisation_shift_by_country.csv"))

    # ---- 2) standardisation scenarios ----
    sA = common(df, "stratum_sub")
    sB = [s for s in sA if s != NOGROUP]
    tr = df[df.country == TR]
    print(f"\nStrata: A = {len(sA)} (Türkiye coverage {100 * tr.stratum_sub.isin(sA).mean():.0f}%), "
          f"no-group share of Türkiye in A: {100 * (tr.stratum_sub == NOGROUP).mean():.0f}%; B = {len(sB)} "
          f"(coverage {100 * tr.stratum_sub.isin(sB).mean():.0f}%)")
    rows = {}
    for val in ["FPro_6P", "FPro_6P_H", "FPro"]:
        for lab, strata, w in [("A_current", sA, "TR"), ("B_no_unclassified", sB, "TR"),
                               ("D_pooled_weights", sB, "pooled"), ("E_equal_weights", sB, "equal")]:
            s = std_means(df, val, strata, w)
            rows[(val, lab)] = s - s[TR]
    scen = pd.DataFrame(rows).T
    print("\nDifference from Türkiye under each scenario:\n", scen.round(3).to_string())
    scen.round(4).to_csv(os.path.join(out, "standardisation_scenarios.csv"))

    # ---- 3) shared barcodes ----
    nc = df.groupby("code").country.nunique()
    shared = set(nc[nc > 1].index)
    sh = df.assign(shared=df.code.isin(shared)).groupby("country").shared.mean().reindex(ORDER)
    print("\nShare of products whose barcode is also sampled in another country:\n", (100 * sh).round(1).to_string())
    alone = df[~df.code.isin(shared)]
    s_no = std_means(alone, "FPro_6P_H", common(alone, "stratum_sub", (NOGROUP,)))
    print(f"Cluster bootstrap ({N_BOOT} replicates)...", flush=True)
    ci = cluster_boot(df, "FPro_6P_H", sB)
    res = pd.DataFrame({"diff_A_6P_original": rows[("FPro_6P", "A_current")],
                        "diff_B_6P_harmonised": rows[("FPro_6P_H", "B_no_unclassified")],
                        "diff_without_shared_barcodes": s_no - s_no[TR],
                        "cluster_boot_low": ci.low, "cluster_boot_high": ci.high,
                        "shared_barcode_share_%": 100 * sh}).reindex(ORDER)
    print("\nMain revised comparison (6P, harmonised carbohydrate, no unclassified stratum):\n", res.round(3).to_string())
    res.round(4).to_csv(os.path.join(out, "country_main_revised.csv"))

    # ---- 4) additive threshold matrix (Türkiye) ----
    try:
        from ingredients_analysis import PARQUET, WELL, as_list, extract
        import ingredients_analysis as ia
        ia.DUCK_MEMORY = "3GB"
        ing = extract(df, PARQUET, cache=os.path.join(drive, "fpro_ulke", "off_ingredients_v2.parquet"))
        t = df[df.country == TR].merge(ing, on="code", how="left")
        t["additives_n"] = pd.to_numeric(t.additives_n, errors="coerce")
        t = t[pd.to_numeric(t.ingredients_n, errors="coerce") > 0]
        tags = t.ingredients_tags.map(as_list)
        t["well"] = tags.map(lambda x: np.mean([i.startswith("en:") for i in x]) if len(x) else np.nan) >= WELL
        for label, sub in [("all_lists", t), ("well_recognised", t[t.well])]:
            mat = pd.DataFrame({f">= {k} additives": [((sub.FPro_6P_H < c) & (sub.additives_n >= k)).sum() for c in (0.3, 0.4, 0.5, 0.6)]
                                for k in (1, 2, 3, 4)}, index=[f"FPro < {c}" for c in (0.3, 0.4, 0.5, 0.6)])
            mat.loc["n products"] = len(sub)
            print(f"\nAdditive threshold matrix, Türkiye, {label} (harmonised scores):\n", mat.to_string())
            mat.to_csv(os.path.join(out, f"additive_threshold_matrix_{label}.csv"))
        low = t[(t.FPro_6P_H < 0.5) & (t.additives_n >= 3)]
        # count each product once per class (a product with E202 and E211 is one preservative product)
        cls = Counter(c for tags in low.additives_tags for c in {functional_class(a) for a in as_list(tags)})
        ref = Counter(c for tags in t.additives_tags for c in {functional_class(a) for a in as_list(tags)})
        fc = pd.DataFrame({"low_score_many_additives_products": pd.Series(cls), "all_products": pd.Series(ref)}).fillna(0).astype(int)
        fc["share_low_%"] = (100 * fc.iloc[:, 0] / max(len(low), 1)).round(1)
        fc["share_all_%"] = (100 * fc.iloc[:, 1] / max(len(t), 1)).round(1)
        print("\nFunctional classes (products containing at least one additive of the class):\n",
              fc.sort_values("low_score_many_additives_products", ascending=False).to_string())
        fc.to_csv(os.path.join(out, "additive_functional_classes.csv"))
    except Exception as e:   # ingredient extraction needs the OFF dump; report and continue
        print("Additive part skipped:", repr(e))
    print(f"\nOutputs -> {out}\nBITTI / DONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
