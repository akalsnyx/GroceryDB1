# Turkish GroceryDB - FPro pipeline (Colab)
#   !pip install duckdb pandas numpy scikit-learn imbalanced-learn

import os
import pickle

import duckdb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

OFF_PARQUET = "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
TRAINING_CSV = "training_data.csv"
N_TREES = 1800

# Open Food Facts nutriment name -> GroceryDB column (both in g per 100 g)
NUTRIENTS_MAP = {
    "proteins": "Protein",
    "fat": "Total Fat",
    "carbohydrates": "Carbohydrate",
    "sugars": "Sugars, total",
    "fiber": "Fiber, total dietary",
    "calcium": "Calcium",
    "iron": "Iron",
    "sodium": "Sodium",
    "vitamin-c": "Vitamin C",
    "cholesterol": "Cholesterol",
    "saturated-fat": "Fatty acids, total saturated",
    "vitamin-a": "Total Vitamin A",
}
NUTRIENT_COLS = list(NUTRIENTS_MAP.values())

# Turk/AB etiketi: lif zorunlu degil, bu yuzden lifli (7P) ve lifsiz (6P) iki panel
P6 = ["Protein", "Total Fat", "Carbohydrate", "Sugars, total", "Sodium", "Fatty acids, total saturated"]
P7 = P6 + ["Fiber, total dietary"]
PANELS = {"12P": NUTRIENT_COLS, "7P": P7, "6P": P6}


def fetch_turkey_products(cache_file="off_turkey_raw.parquet"):
    if os.path.exists(cache_file):
        df = pd.read_parquet(cache_file)
        if len(df) > 0:
            print(f"Cache bulundu: {cache_file} ({len(df)} urun)")
            return df
        os.remove(cache_file)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")
    print("Open Food Facts dokumu taraniyor (birkac dakika surebilir)...")
    df = con.execute(f"""
        SELECT code, product_name, brands, categories_tags, stores_tags,
               ingredients_text, nova_group, nutriments
        FROM read_parquet('{OFF_PARQUET}')
        WHERE list_contains(countries_tags, 'en:turkey')
    """).df()
    if df.empty:
        raise RuntimeError("Turkiye etiketli urun bulunamadi.")
    df.to_parquet(cache_file, index=False)
    print(f"{len(df)} urun indirildi -> {cache_file}")
    return df


def _seq(x):
    """DuckDB bos liste alanlarini NA/NaN olarak dondurur."""
    return x if isinstance(x, (list, tuple, np.ndarray)) else []


def _lang_text(items):
    """OFF text alanlari [{lang, text}, ...] listesidir; Turkce varsa onu, yoksa ana metni al."""
    by_lang = {d["lang"]: d["text"] for d in _seq(items) if d is not None and d.get("text")}
    return by_lang.get("tr") or by_lang.get("main") or next(iter(by_lang.values()), "")


def build_nutrient_df(raw_df):
    rows = []
    for row in raw_df.itertuples(index=False):
        rec = {
            "original_ID": row.code,
            "name": _lang_text(row.product_name),
            "brand": row.brands if isinstance(row.brands, str) else "",
            "store": "; ".join(_seq(row.stores_tags)),
            "category": "; ".join(_seq(row.categories_tags)),
            "ingredients": _lang_text(row.ingredients_text),
            "OFF_nova_group": row.nova_group,
            "energy_kcal": np.nan,
            "salt": np.nan,
        }
        rec.update({c: np.nan for c in NUTRIENT_COLS})
        for n in _seq(row.nutriments):
            if n is None:
                continue
            if n["name"] in NUTRIENTS_MAP:
                rec[NUTRIENTS_MAP[n["name"]]] = n["100g"]
            elif n["name"] == "energy-kcal":
                rec["energy_kcal"] = n["100g"]
            elif n["name"] == "salt":
                rec["salt"] = n["100g"]
        rows.append(rec)

    df = pd.DataFrame(rows)
    num = NUTRIENT_COLS + ["salt", "energy_kcal", "OFF_nova_group"]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    # negatif ya da 100 g'i asan degerler veri girisi hatasidir
    g = NUTRIENT_COLS + ["salt"]
    df[g] = df[g].where((df[g] >= 0) & (df[g] <= 100))
    df["Sodium"] = df["Sodium"].fillna(df["salt"] / 2.5)
    df["n_nutrients"] = df[NUTRIENT_COLS].notna().sum(axis=1)

    macros = df[["Protein", "Total Fat", "Carbohydrate"]].sum(axis=1, min_count=3)
    df["implausible"] = (macros > 105) | (df["Sugars, total"] > df["Carbohydrate"] + 1) | (
        df["Fatty acids, total saturated"] > df["Total Fat"] + 1)
    return df


def log_transform(df, cols, fill_val=-20):
    """GroceryDB ClassifyDB ile ayni: eksik -> 0, ln, sifir/eksik -> -20."""
    out = df[cols].astype(float).fillna(0)
    with np.errstate(divide="ignore"):
        out = np.log(out)
    return out.replace([np.inf, -np.inf], fill_val).fillna(fill_val)


def train_fpro_model(cols, model_cache, training_path=TRAINING_CSV):
    if os.path.exists(model_cache):
        print(f"Model cache bulundu: {model_cache}")
        with open(model_cache, "rb") as f:
            return pickle.load(f)

    train_df = pd.read_csv(training_path)
    # egitim dosyasindaki besin sutunlari zaten ln alinmis (eksikler -20); tekrar log alinmaz
    X = train_df[cols].values
    y = train_df["novaclass"].astype(int).values
    X, y = SMOTE(random_state=42).fit_resample(X, y)

    models = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, _) in enumerate(cv.split(X, y), 1):
        print(f"  {len(cols)} besin, fold {fold}/5 egitiliyor...")
        clf = RandomForestClassifier(n_estimators=N_TREES, max_features="sqrt", max_depth=260,
                                     random_state=42, n_jobs=-1)
        clf.fit(X[train_idx], y[train_idx])
        models.append(clf)

    with open(model_cache, "wb") as f:
        pickle.dump(models, f)
    return models


def compute_fpro(product_df, models, cols):
    """FPro = (1 - p(NOVA1) + p(NOVA4)) / 2, bes katin ortalamasi."""
    out = pd.DataFrame(index=product_df.index)
    X = log_transform(product_df, cols).values

    probs = np.stack([m.predict_proba(X) for m in models])  # (kat, urun, sinif)
    classes = list(models[0].classes_)
    p1, p4 = probs[:, :, classes.index(1)], probs[:, :, classes.index(4)]
    fpro = (1 - p1 + p4) / 2

    out["FPro"] = fpro.mean(axis=0)
    out["FPro_std"] = fpro.std(axis=0, ddof=1)
    mean_probs = probs.mean(axis=0)
    for i, c in enumerate(classes):
        out[f"p_NOVA{c}"] = mean_probs[:, i]
    out["NOVA_pred"] = np.array(classes)[mean_probs.argmax(axis=1)]
    return out


if __name__ == "__main__":
    raw = fetch_turkey_products()
    df = build_nutrient_df(raw)

    core = df[P6].notna().all(axis=1)
    df["panel"] = np.where(~core, "", np.where(df["Fiber, total dietary"].notna(), "7P", "6P"))
    scored = df[core & ~df["implausible"]].copy()
    print(f"Toplam urun: {len(df)}")
    print(f"  besin degeri hic olmayan: {(df.n_nutrients == 0).sum()}")
    print(f"  6 temel besini tam olan: {core.sum()}  (tutarsiz degerli, atilan: {(core & df.implausible).sum()})")
    print(f"  puanlanan: {len(scored)}  ->  7P: {(scored.panel == '7P').sum()}, 6P: {(scored.panel == '6P').sum()}")

    for panel in ["7P", "6P"]:
        rows = scored.index[scored.panel == panel]
        if len(rows):
            models = train_fpro_model(PANELS[panel], f"fpro_models_{panel}.pkl")
            res = compute_fpro(scored.loc[rows], models, PANELS[panel])
            for c in res.columns:
                scored.loc[rows, c] = res[c]

    # ozgun 12 besinli modelle karsilastirma: en az 10 besini olan urunler
    rich = scored.index[scored.n_nutrients >= 10]
    if len(rich):
        res12 = compute_fpro(scored.loc[rich], train_fpro_model(NUTRIENT_COLS, "fpro_models.pkl"), NUTRIENT_COLS)
        scored.loc[rich, "FPro_12P"] = res12["FPro"]
        scored.loc[rich, "NOVA_pred_12P"] = res12["NOVA_pred"]

    scored["NOVA_pred"] = scored["NOVA_pred"].astype(int)
    scored.drop(columns=["implausible"]).to_csv("TurkishGroceryDB_FPro.csv", index=False)
    print("\nSonuclar -> TurkishGroceryDB_FPro.csv")
    print("\n=== FPro dagilimi ===")
    print(scored["FPro"].describe().round(3).to_string())
    print("\n=== Tahmin edilen NOVA sinifi (urun, %) ===")
    vc = scored["NOVA_pred"].value_counts().sort_index()
    print(pd.DataFrame({"urun": vc, "%": (100 * vc / len(scored)).round(1)}).to_string())
    print("\n=== Model tahmini x Open Food Facts NOVA etiketi ===")
    print(pd.crosstab(scored["NOVA_pred"], scored["OFF_nova_group"], dropna=False).to_string())
    lab = scored.dropna(subset=["OFF_nova_group"])
    print(f"Etiketli {len(lab)} urunde ayni sinif: %{100 * (lab.NOVA_pred == lab.OFF_nova_group).mean():.1f}")
    print("OFF etiketine gore FPro ortancasi:", lab.groupby("OFF_nova_group")["FPro"].median().round(3).to_dict())
    if len(rich):
        r = scored.loc[rich]
        print(f"\n=== {len(r)} urunde 7P/6P ile 12P karsilastirmasi ===")
        print(f"FPro Spearman: {r['FPro'].corr(r['FPro_12P'], method='spearman'):.3f} | "
              f"ort. mutlak fark: {(r['FPro'] - r['FPro_12P']).abs().mean():.3f} | "
              f"ayni sinif: %{100 * (r.NOVA_pred == r.NOVA_pred_12P).mean():.1f}")
