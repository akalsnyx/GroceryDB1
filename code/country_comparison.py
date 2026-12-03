# Ulke ve kategori karsilastirmasi: ayni 7P/6P FPro modeli, Open Food Facts dokumu
#   %run country_comparison.py                 -> varsayilan ulkeler, ulke basina en cok 20000 urun
#   %run country_comparison.py 50000
import os
import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from turkish_grocerydb import P6, P7, PANELS, compute_fpro, train_fpro_model

COUNTRIES = {
    "en:turkey": "Türkiye",
    "en:germany": "Almanya",
    "en:france": "Fransa",
    "en:spain": "İspanya",
    "en:italy": "İtalya",
    "en:united-kingdom": "Birleşik Krallık",
    "en:united-states": "ABD",
}
OFF_NAMES = {
    "Protein": "proteins", "Total Fat": "fat", "Carbohydrate": "carbohydrates", "Sugars, total": "sugars",
    "Sodium": "sodium", "Fatty acids, total saturated": "saturated-fat", "Fiber, total dietary": "fiber",
}
MIN_GROUP = 30  # bir ulke-kategori hucresini raporlamak icin en az urun


def nutrient_sql(off_name):
    # liste kavramasi: DuckDB surumleri arasinda degisen lambda yazimindan bagimsiz
    return f"""[x."100g" FOR x IN nutriments IF x.name = '{off_name}'][1]"""


def extract(parquet_path, cap, cache="off_countries.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    cols = ",\n".join(f'{nutrient_sql(off)} AS "{col}"' for col, off in OFF_NAMES.items())
    con = duckdb.connect()
    parts = []
    for tag, label in COUNTRIES.items():
        limit = "" if tag == "en:turkey" else f"ORDER BY hash(code) LIMIT {cap}"
        df = con.execute(f"""
            WITH t AS (
                SELECT code, brands, nova_group,
                       food_groups_tags[1] AS food_group, food_groups_tags[2] AS food_subgroup,
                       {cols},
                       {nutrient_sql('salt')} AS salt
                FROM read_parquet('{parquet_path}')
                WHERE list_contains(countries_tags, '{tag}')
            ), u AS (
                SELECT * REPLACE (coalesce("Sodium", salt / 2.5) AS "Sodium") FROM t
            )
            SELECT * FROM u
            WHERE {' AND '.join(f'"{c}" BETWEEN 0 AND 100' for c in P6)}
              AND ("Fiber, total dietary" IS NULL OR "Fiber, total dietary" BETWEEN 0 AND 100)
              AND "Protein" + "Total Fat" + "Carbohydrate" <= 105
              AND "Sugars, total" <= "Carbohydrate" + 1
              AND "Fatty acids, total saturated" <= "Total Fat" + 1
            {limit}
        """).df()
        df["country"] = label
        print(f"  {label}: {len(df)} puanlanabilir urun")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True).drop(columns=["salt"])
    out.to_parquet(cache, index=False)
    return out


def score(df):
    df = df.copy()
    df["panel"] = np.where(df["Fiber, total dietary"].notna(), "7P", "6P")
    for panel in ["7P", "6P"]:
        rows = df.index[df.panel == panel]
        if len(rows):
            res = compute_fpro(df.loc[rows], train_fpro_model(PANELS[panel], f"fpro_models_{panel}.pkl"), PANELS[panel])
            for c in ["FPro", "NOVA_pred"]:
                df.loc[rows, c] = res[c]
    df["NOVA_pred"] = df["NOVA_pred"].astype(int)
    df["nova_group"] = pd.to_numeric(df["nova_group"], errors="coerce").astype(float)
    return df


def summarize(df, out_dir):
    order = list(COUNTRIES.values())
    df["food_group"] = df["food_group"].fillna("(grup yok)").str.replace("en:", "", regex=False)

    by_country = df.groupby("country").agg(
        urun=("FPro", "size"), FPro_ortanca=("FPro", "median"),
        FPro_q25=("FPro", lambda s: s.quantile(.25)), FPro_q75=("FPro", lambda s: s.quantile(.75)),
        NOVA4_tahmin_yuzde=("NOVA_pred", lambda s: 100 * (s == 4).mean()),
        lif_beyan_yuzde=("panel", lambda s: 100 * (s == "7P").mean()),
        OFF_etiketli=("nova_group", "count"),
        OFF_NOVA4_yuzde=("nova_group", lambda s: 100 * (s.dropna() == 4).mean()),
    ).reindex(order).round(3)

    # kategori bilesimi farkini ayiklamak icin: her ulkenin kategori ortalamalari Turkiye'nin kategori agirliklariyla
    tr_w = df[df.country == "Türkiye"]["food_group"].value_counts(normalize=True)
    means = df.groupby(["country", "food_group"])["FPro"].agg(["mean", "size"])
    std = {}
    for c in order:
        m = means.loc[c]
        ok = m.index[(m["size"] >= MIN_GROUP)].intersection(tr_w.index)
        std[c] = (m.loc[ok, "mean"] * tr_w[ok]).sum() / tr_w[ok].sum() if len(ok) else np.nan
    by_country["FPro_ort"] = df.groupby("country")["FPro"].mean().reindex(order).round(3)
    by_country["FPro_ort_TR_bilesimiyle"] = pd.Series(std).round(3)

    grp = df.groupby(["food_group", "country"])["FPro"].agg(["median", "size"])
    pivot = grp["median"].where(grp["size"] >= MIN_GROUP).unstack("country").reindex(columns=order).round(3)
    pivot = pivot.sort_values("Türkiye", ascending=False)

    tr = df[df.country == "Türkiye"]
    tr_groups = tr.groupby(["food_group", "food_subgroup"], dropna=False).agg(
        urun=("FPro", "size"), FPro_ortanca=("FPro", "median"),
        NOVA4_tahmin_yuzde=("NOVA_pred", lambda s: 100 * (s == 4).mean()),
    ).round(3).sort_values("FPro_ortanca", ascending=False)

    by_country.to_csv(os.path.join(out_dir, "ulke_ozet.csv"))
    pivot.to_csv(os.path.join(out_dir, "kategori_x_ulke_FPro_ortanca.csv"))
    tr_groups.to_csv(os.path.join(out_dir, "turkiye_kategori.csv"))

    pd.set_option("display.width", 250)
    print("\n=== Ulke ozeti ===")
    print(by_country.to_string())
    print(f"\n=== Kategori x ulke: FPro ortancasi (en az {MIN_GROUP} urunlu hucreler) ===")
    print(pivot.to_string())
    print("\n=== Turkiye: kategori ve alt kategori ===")
    print(tr_groups[tr_groups.urun >= 10].to_string())

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.boxplot([df[df.country == c]["FPro"] for c in order], showfliers=False)
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
    ax.set_ylabel("FPro"); ax.set_title("Ülkelere göre FPro dağılımı (Open Food Facts, 6/7 besinli model)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_ulke_fpro.png"), dpi=200); plt.close(fig)

    g = tr.groupby("food_group")["FPro"]
    keep = g.size()[g.size() >= MIN_GROUP].index
    cats = g.median()[keep].sort_values().index
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(cats) + 1.5))
    data = [tr[tr.food_group == c]["FPro"] for c in cats]
    try:
        ax.boxplot(data, orientation="horizontal", showfliers=False)
    except (TypeError, AttributeError):  # eski matplotlib
        ax.boxplot(data, vert=False, showfliers=False)
    ax.set_yticks(range(1, len(cats) + 1)); ax.set_yticklabels([f"{c} (n={g.size()[c]})" for c in cats])
    ax.set_xlabel("FPro"); ax.set_title("Türkiye: kategorilere göre FPro")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_turkiye_kategori.png"), dpi=200); plt.close(fig)

    p = pivot.dropna(subset=["Türkiye"])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(p) + 1.5))
    im = ax.imshow(p.values.astype(float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_yticks(range(len(p))); ax.set_yticklabels(p.index)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            if not pd.isna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontsize=8)
    fig.colorbar(im, label="FPro ortancası"); ax.set_title("Kategori × ülke")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig_kategori_ulke.png"), dpi=200); plt.close(fig)


def main(cap=20000, parquet_path="/content/off/food.parquet", out_dir="/content/drive/MyDrive/fpro_ulke"):
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists("off_countries.parquet") and not os.path.exists(parquet_path):
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download("openfoodfacts/product-database", "food.parquet",
                                       repo_type="dataset", local_dir=os.path.dirname(parquet_path))
    df = score(extract(parquet_path, cap))
    df.to_csv(os.path.join(out_dir, "fpro_ulkeler.csv"), index=False)
    summarize(df, out_dir)
    print(f"\nTablolar ve sekiller -> {out_dir}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
