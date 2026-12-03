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


def build_nutrient_df(raw_df, min_nutrients=10):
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
        }
        rec.update({c: np.nan for c in NUTRIENT_COLS})
        for n in _seq(row.nutriments):
            if n is None:
                continue
            if n["name"] in NUTRIENTS_MAP:
                rec[NUTRIENTS_MAP[n["name"]]] = n["100g"]
            elif n["name"] == "energy-kcal":
                rec["energy_kcal"] = n["100g"]
        rows.append(rec)

    df = pd.DataFrame(rows)
    df[NUTRIENT_COLS] = df[NUTRIENT_COLS].apply(pd.to_numeric, errors="coerce")
    df["OFF_nova_group"] = pd.to_numeric(df["OFF_nova_group"], errors="coerce")
    # negatif ya da 100 g'i asan degerler veri girisi hatasidir
    df[NUTRIENT_COLS] = df[NUTRIENT_COLS].where((df[NUTRIENT_COLS] >= 0) & (df[NUTRIENT_COLS] <= 100))
    df["n_nutrients"] = df[NUTRIENT_COLS].notna().sum(axis=1)
    out = df[df["n_nutrients"] >= min_nutrients].copy()
    print(f"Toplam urun: {len(df)} | >={min_nutrients} besin degeri olan: {len(out)}")
    print("Besin sayisi dagilimi:")
    print(df["n_nutrients"].value_counts().sort_index().to_string())
    return out


def log_transform(df, cols, fill_val=-20):
    """GroceryDB ClassifyDB ile ayni: eksik -> 0, ln, sifir/eksik -> -20."""
    out = df[cols].astype(float).fillna(0)
    with np.errstate(divide="ignore"):
        out = np.log(out)
    return out.replace([np.inf, -np.inf], fill_val).fillna(fill_val)


def train_fpro_model(training_path=TRAINING_CSV, model_cache="fpro_models.pkl"):
    if os.path.exists(model_cache):
        print(f"Model cache bulundu: {model_cache}")
        with open(model_cache, "rb") as f:
            return pickle.load(f)

    train_df = pd.read_csv(training_path)
    # egitim dosyasindaki besin sutunlari zaten ln alinmis (eksikler -20); tekrar log alinmaz
    X = train_df[NUTRIENT_COLS].values
    y = train_df["novaclass"].astype(int).values
    X, y = SMOTE(random_state=42).fit_resample(X, y)

    models = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, _) in enumerate(cv.split(X, y), 1):
        print(f"  Fold {fold}/5 egitiliyor...")
        clf = RandomForestClassifier(n_estimators=N_TREES, max_features="sqrt", max_depth=260,
                                     random_state=42, n_jobs=-1)
        clf.fit(X[train_idx], y[train_idx])
        models.append(clf)

    with open(model_cache, "wb") as f:
        pickle.dump(models, f)
    return models


def compute_fpro(product_df, models):
    """FPro = (1 - p(NOVA1) + p(NOVA4)) / 2, bes katin ortalamasi."""
    df = product_df.copy()
    X = log_transform(df, NUTRIENT_COLS).values

    probs = np.stack([m.predict_proba(X) for m in models])  # (kat, urun, sinif)
    classes = list(models[0].classes_)
    p1, p4 = probs[:, :, classes.index(1)], probs[:, :, classes.index(4)]
    fpro = (1 - p1 + p4) / 2

    df["FPro"] = fpro.mean(axis=0)
    df["FPro_std"] = fpro.std(axis=0, ddof=1)
    mean_probs = probs.mean(axis=0)
    for i, c in enumerate(classes):
        df[f"p_NOVA{c}"] = mean_probs[:, i]
    df["NOVA_pred"] = np.array(classes)[mean_probs.argmax(axis=1)]
    return df


if __name__ == "__main__":
    raw = fetch_turkey_products()
    products = build_nutrient_df(raw)
    models = train_fpro_model(TRAINING_CSV)
    results = compute_fpro(products, models)

    results.to_csv("TurkishGroceryDB_FPro.csv", index=False)
    print("\nSonuclar -> TurkishGroceryDB_FPro.csv")
    print("\n=== FPro dagilimi ===")
    print(results["FPro"].describe())
    print("\n=== Tahmin edilen NOVA sinifi ===")
    print(results["NOVA_pred"].value_counts().sort_index())
    print("\n=== Model tahmini x Open Food Facts NOVA etiketi ===")
    print(pd.crosstab(results["NOVA_pred"], results["OFF_nova_group"], dropna=False))
