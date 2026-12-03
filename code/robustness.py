# Saglamlik kontrolleri: panel (lif) etkisi, alt grup duzeyi, guven araliklari, uyumsuz urunler
#   %run robustness.py
import os

import numpy as np
import pandas as pd

from turkish_grocerydb import P6, compute_fpro, train_fpro_model

DRIVE = "/content/drive/MyDrive"
TR = "Türkiye"
MIN_STRATUM = 30
N_BOOT = 1000


def standardized(df, value, stratum, strata):
    """Her ulkenin katman ortalamalari, Turkiye'nin katman agirliklariyla."""
    d = df[df[stratum].isin(strata)]
    w = d[d.country == TR][stratum].value_counts(normalize=True)
    m = d.groupby(["country", stratum])[value].mean().unstack(stratum)
    return (m[w.index] * w).sum(axis=1)


def common_strata(df, stratum):
    n = df.groupby([stratum, "country"]).size().unstack("country")
    return n.index[(n >= MIN_STRATUM).all(axis=1)]


def bootstrap_diff(df, value, stratum, strata, order, seed=0):
    """Ulke - Turkiye farki (TR bilesimine standardize) icin %95 aralik; her ulke kendi icinde yeniden orneklenir."""
    rng = np.random.default_rng(seed)
    d = df[df[stratum].isin(strata)]
    codes = {s: i for i, s in enumerate(strata)}
    k = len(strata)
    arr = {c: (g[stratum].map(codes).values, g[value].values) for c, g in d.groupby("country")}

    def means(c, idx):
        s, v = arr[c]
        s, v = s[idx], v[idx]
        cnt = np.bincount(s, minlength=k)
        return np.bincount(s, weights=v, minlength=k) / np.maximum(cnt, 1), cnt

    out = {c: [] for c in order if c != TR}
    n_tr = len(arr[TR][0])
    for _ in range(N_BOOT):
        m_tr, cnt_tr = means(TR, rng.integers(0, n_tr, n_tr))
        w = cnt_tr / cnt_tr.sum()
        base = (m_tr * w).sum()
        for c in out:
            n = len(arr[c][0])
            m, cnt = means(c, rng.integers(0, n, n))
            ok = cnt > 0
            out[c].append((m[ok] * w[ok]).sum() / w[ok].sum() - base)
    return pd.DataFrame({c: np.percentile(v, [2.5, 97.5]) for c, v in out.items()}, index=["alt", "ust"]).T


def main(out_dir=os.path.join(DRIVE, "fpro_ulke")):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    df = pd.read_csv(os.path.join(out_dir, "fpro_ulkeler.csv"), dtype={"code": str})
    order = [c for c in [TR, "Almanya", "Fransa", "İspanya", "İtalya", "Birleşik Krallık", "ABD"] if c in set(df.country)]
    df["food_group"] = df["food_group"].fillna("(grup yok)").str.replace("en:", "", regex=False)
    df["food_subgroup"] = df["food_subgroup"].fillna("(alt grup yok)").str.replace("en:", "", regex=False)
    df["stratum_sub"] = df["food_group"] + " / " + df["food_subgroup"]

    # ---- 1) Panel etkisi: herkes 6 besinli modelle ----
    df["FPro_6P"] = compute_fpro(df, train_fpro_model(P6, "fpro_models_6P.pkl"), P6)["FPro"].values
    fib = df[df.panel == "7P"]
    print("=== 1) Lif/panel etkisi ===")
    print(f"Lif beyan eden {len(fib)} urunde 7P - 6P: ortalama fark {(fib.FPro - fib.FPro_6P).mean():+.3f}, "
          f"ort. mutlak fark {(fib.FPro - fib.FPro_6P).abs().mean():.3f}, Spearman {fib.FPro.corr(fib.FPro_6P, method='spearman'):.3f}")
    print("Ulkeye gore 7P - 6P ortalama farki (yalniz lif beyan edenler):")
    print((fib.FPro - fib.FPro_6P).groupby(fib.country).mean().reindex(order).round(3).to_string())

    g_strata = common_strata(df, "food_group")
    s_strata = common_strata(df, "stratum_sub")
    cover = lambda col, st: 100 * df[df.country == TR][col].isin(st).mean()
    print(f"\nOrtak katmanlar: {len(g_strata)} grup (Turkiye urunlerinin %{cover('food_group', g_strata):.0f}'i), "
          f"{len(s_strata)} alt grup (%{cover('stratum_sub', s_strata):.0f})")

    summary = pd.DataFrame({
        "lif_beyan_%": (100 * (df.panel == "7P").groupby(df.country).mean()),
        "karisik_grup": standardized(df, "FPro", "food_group", g_strata),
        "6P_grup": standardized(df, "FPro_6P", "food_group", g_strata),
        "karisik_altgrup": standardized(df, "FPro", "stratum_sub", s_strata),
        "6P_altgrup": standardized(df, "FPro_6P", "stratum_sub", s_strata),
    }).reindex(order)
    print("\n=== 2) Turkiye bilesimine standardize ortalama FPro: dort tanim ===")
    print("(karisik = lif varsa 7P yoksa 6P; 6P = herkes 6 besinli; grup / altgrup = standardizasyon katmani)")
    print(summary.round(3).to_string())
    print("\nSiralama (dusukten yuksege):")
    for c in summary.columns[1:]:
        print(f"  {c:16s}: " + " < ".join(summary[c].sort_values().index))

    # ---- 3) Guven araliklari ----
    print(f"\n=== 3) Ulke - Turkiye farki, %95 bootstrap araligi ({N_BOOT} tekrar) ===")
    rows = {}
    for label, value, stratum, strata in [("6P_altgrup", "FPro_6P", "stratum_sub", s_strata),
                                          ("karisik_grup", "FPro", "food_group", g_strata)]:
        ci = bootstrap_diff(df, value, stratum, list(strata), order)
        point = summary[label] - summary.loc[TR, label]
        rows[label] = pd.Series({c: f"{point[c]:+.3f} [{ci.loc[c, 'alt']:+.3f}, {ci.loc[c, 'ust']:+.3f}]" for c in ci.index})
    ci_table = pd.DataFrame(rows)
    print(ci_table.to_string())
    print("Aralik sifiri icermiyorsa fark orneklem gurultusunden buyuk; bu, taranan urunlerin yanliligini gidermez.")

    # ---- 4) Alt grup x ulke ----
    grp = df.groupby(["stratum_sub", "country"])["FPro_6P"].agg(["median", "size"])
    pivot = grp["median"].where(grp["size"] >= MIN_STRATUM).unstack("country").reindex(columns=order)
    pivot = pivot.dropna(subset=[TR])
    pivot["TR - digerlerinin ortancasi"] = pivot[TR] - pivot[[c for c in order if c != TR]].median(axis=1)
    pivot = pivot.sort_values("TR - digerlerinin ortancasi", ascending=False).round(3)
    print(f"\n=== 4) Alt grup x ulke: FPro (6P) ortancasi, en az {MIN_STRATUM} urun ===")
    print(pivot.to_string())

    summary.round(4).to_csv(os.path.join(out_dir, "saglamlik_ulke_ozet.csv"))
    ci_table.to_csv(os.path.join(out_dir, "saglamlik_guven_araliklari.csv"))
    pivot.to_csv(os.path.join(out_dir, "saglamlik_altgrup_x_ulke.csv"))

    # ---- 5) Turkiye: uyumsuz ve grupsuz urunler ----
    tr_path = os.path.join(DRIVE, "TurkishGroceryDB_FPro_7P.csv")
    if not os.path.exists(tr_path):
        print(f"\n{tr_path} bulunamadi; 5. ve 6. adim atlandi.")
        return
    tr = pd.read_csv(tr_path, dtype={"original_ID": str})
    tr["last_cat"] = tr["category"].fillna("").str.split("; ").str[-1].str.replace("en:", "", regex=False)

    odd = tr[(tr.OFF_nova_group == 4) & (tr.NOVA_pred == 1)].copy()
    print(f"\n=== 5) OFF: NOVA 4, model: NOVA 1 olan {len(odd)} urun ===")
    print("En sik kategoriler:")
    print(odd["last_cat"].replace("", "(kategori yok)").value_counts().head(12).to_string())
    print("\nBesin ortancalari (g/100 g): bu urunler | tum puanlanan urunler")
    cols = ["energy_kcal", "Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Sodium"]
    print(pd.DataFrame({"uyumsuz": odd[cols].median(), "tumu": tr[cols].median()}).round(2).to_string())
    kw = r"tatlandırıcı|aspartam|asesülfam|sukraloz|stevi|steviol|sakarin|siklamat|aroma|renklendirici|koruyucu|emülgatör|stabilizör|kıvam"
    has_ing = odd["ingredients"].fillna("") != ""
    hit = odd["ingredients"].fillna("").str.contains(kw, case=False, regex=True)
    print(f"\nIcindekiler listesi olan: {has_ing.sum()} | listesinde katki/aroma/tatlandirici gecen: {hit.sum()}")
    print("\nOrnek 25 urun:")
    show = odd.assign(icindekiler=odd["ingredients"].fillna("").str[:60])[
        ["name", "brand", "last_cat", "energy_kcal", "Sugars, total", "FPro", "icindekiler"]]
    print(show.head(25).to_string(index=False))
    odd.to_csv(os.path.join(out_dir, "uyumsuz_OFF4_model1.csv"), index=False)

    # ---- 6) Grupsuz urunler ----
    nogroup = set(df[(df.country == TR) & (df.food_group == "(grup yok)")]["code"])
    ng = tr[tr.original_ID.isin(nogroup)]
    print(f"\n=== 6) Gida grubu olmayan {len(ng)} Turkiye urunu ===")
    print(f"Hic kategori etiketi olmayan: {(ng['category'].fillna('') == '').sum()}")
    print("Kategori etiketi olanlarda en sik son etiketler:")
    print(ng[ng.last_cat != ""]["last_cat"].value_counts().head(25).to_string())
    print(f"\nFPro ortancasi: grupsuz {ng.FPro.median():.3f} | gruplu {tr[~tr.original_ID.isin(nogroup)].FPro.median():.3f}")
    print(f"\nTablolar -> {out_dir}")


if __name__ == "__main__":
    main()
