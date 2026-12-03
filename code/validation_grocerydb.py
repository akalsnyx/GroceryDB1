# GroceryDB uzerinde iki dogrulama:
#   1) 12 besinli modelin yeniden uretimi: bizim puanlar ile yayimlanmis FPro
#   2) azaltilmis etiket (6 ve 7 besin) puanlari ile yayimlanmis 12 besinli FPro, kategori bazinda
#   python validation_grocerydb.py <GroceryDB_foods.csv> <cikti klasoru>
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from turkish_grocerydb import NUTRIENT_COLS, P6, P7, compute_fpro, train_fpro_model

CAT = "harmonized single category"


def agreement(a, b):
    diff = a - b
    return {"n": len(a), "spearman": spearmanr(a, b)[0], "pearson": np.corrcoef(a, b)[0, 1],
            "mean_diff": diff.mean(), "mean_abs_diff": diff.abs().mean(),
            "share_abs_diff_gt_0.2": (diff.abs() > 0.2).mean()}


def main(foods_csv, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    d = pd.read_csv(foods_csv)
    d = d[d.f_FPro.notna()].copy()
    # GroceryDB'de birkac negatif deger var; eksik sayilir
    d[NUTRIENT_COLS] = d[NUTRIENT_COLS].where(d[NUTRIENT_COLS] >= 0)

    r12 = compute_fpro(d, train_fpro_model(NUTRIENT_COLS, "fpro_models.pkl"), NUTRIENT_COLS)
    d["FPro_12P_ours"], d["NOVA_12P_ours"] = r12.FPro.values, r12.NOVA_pred.values
    core = d[P6].notna().all(axis=1)
    d.loc[core, "FPro_6P"] = compute_fpro(d[core], train_fpro_model(P6, "fpro_models_6P.pkl"), P6).FPro.values
    full = core & d["Fiber, total dietary"].notna()
    d.loc[full, "FPro_7P"] = compute_fpro(d[full], train_fpro_model(P7, "fpro_models_7P.pkl"), P7).FPro.values

    rows = {"12P yeniden uretim": agreement(d.FPro_12P_ours, d.f_FPro)}
    for k in ["FPro_7P", "FPro_6P"]:
        s = d.dropna(subset=[k])
        rows[f"{k[5:]} / yayimlanan 12P"] = agreement(s[k], s.f_FPro)
    overall = pd.DataFrame(rows).T
    overall.loc["12P yeniden uretim", "same_class"] = (d.NOVA_12P_ours == d.f_FPro_class + 1).mean()
    pd.set_option("display.width", 220)
    print(overall.round(4).to_string())
    print("\nMagazaya gore ortanca:")
    print(d.groupby("store")[["f_FPro", "FPro_12P_ours", "FPro_7P", "FPro_6P"]].median().round(3).to_string())

    s = d.dropna(subset=["FPro_6P"])
    by_cat = s.groupby(CAT).apply(lambda g: pd.Series({
        "n": len(g), "median_12P_published": g.f_FPro.median(), "median_6P": g.FPro_6P.median(),
        "median_7P": g.FPro_7P.median(), "mean_diff_6P": (g.FPro_6P - g.f_FPro).mean(),
        "mean_abs_diff_6P": (g.FPro_6P - g.f_FPro).abs().mean(),
        "spearman_within_6P": spearmanr(g.FPro_6P, g.f_FPro)[0] if len(g) > 5 else np.nan}))
    by_cat = by_cat[by_cat.n >= 50].sort_values("mean_diff_6P")
    print("\nKategoriye gore (en az 50 urun):")
    print(by_cat.round(3).to_string())
    print("\nKategori ortancalarinin siralama uyumu, 6P / 12P:",
          round(spearmanr(by_cat.median_12P_published, by_cat.median_6P)[0], 3), f"({len(by_cat)} kategori)")

    overall.round(5).to_csv(os.path.join(out_dir, "grocerydb_validation_overall.csv"))
    by_cat.round(5).to_csv(os.path.join(out_dir, "grocerydb_validation_by_category.csv"))
    d[["original_ID", "store", CAT, "f_FPro", "FPro_12P_ours", "FPro_7P", "FPro_6P"]].round(4).to_csv(
        os.path.join(out_dir, "grocerydb_validation_scores.csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
