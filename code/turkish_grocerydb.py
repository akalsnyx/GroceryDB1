# Turkish GroceryDB — FPro Pipeline
# Colab'da çalıştırmak için:
#   !pip install requests pandas numpy scikit-learn imbalanced-learn tqdm openpyxl

import requests
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
import pickle, os

NUTRIENTS_MAP = {
    "proteins_100g":              "Protein",
    "fat_100g":                   "Total Fat",
    "carbohydrates_100g":         "Carbohydrate",
    "sugars_100g":                "Sugars, total",
    "fiber_100g":                 "Fiber, total dietary",
    "calcium_100g":               "Calcium",
    "iron_100g":                  "Iron",
    "sodium_100g":                "Sodium",
    "vitamin-c_100g":             "Vitamin C",
    "cholesterol_100g":           "Cholesterol",
    "saturated-fat_100g":         "Fatty acids, total saturated",
    "vitamin-a_100g":             "Total Vitamin A",
}

NUTRIENT_COLS = list(NUTRIENTS_MAP.values())
TRAINING_CSV = "training_data.csv"


def fetch_turkey_products(max_pages=50, page_size=100, cache_file="off_turkey_raw.csv"):
    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file, low_memory=False)
        if len(df) > 0:
            print(f"Cache bulundu: {cache_file} ({len(df)} ürün)")
            return df
        else:
            print("Cache boş, yeniden indiriliyor...")
            os.remove(cache_file)

    base_url = "https://world.openfoodfacts.org/cgi/search.pl"
    headers = {"User-Agent": "TurkishGroceryDB-Research/1.0 (academic research project)"}
    all_products = []

    for page in tqdm(range(1, max_pages + 1), desc="Sayfa indiriliyor"):
        params = {
            "action": "process",
            "tagtype_0": "countries",
            "tag_contains_0": "contains",
            "tag_0": "turkey",
            "fields": ",".join([
                "code", "product_name", "brands", "categories_tags",
                "stores_tags", "ingredients_text",
                *NUTRIENTS_MAP.keys(),
                "energy-kcal_100g",
            ]),
            "json": 1,
            "page_size": page_size,
            "page": page,
        }
        try:
            r = requests.get(base_url, params=params, headers=headers, timeout=30)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            print(f"Sayfa {page} hata: {e}")
            import time; time.sleep(5)
            continue

        products = data.get("products", [])
        if not products:
            print(f"Sayfa {page}: ürün kalmadı.")
            break
        all_products.extend(products)

    if not all_products:
        raise RuntimeError("Hiç ürün indirilemedi. API erişimi engellenmiş olabilir.")

    df = pd.json_normalize(all_products)
    df.to_csv(cache_file, index=False)
    print(f"{len(df)} ürün indirildi → {cache_file}")
    return df


def build_nutrient_df(raw_df):
    rows = []
    for _, row in raw_df.iterrows():
        rec = {
            "original_ID": row.get("code", ""),
            "name": row.get("product_name", ""),
            "brand": row.get("brands", ""),
            "store": "; ".join(row.get("stores_tags", [])) if isinstance(row.get("stores_tags"), list) else "",
            "category": "; ".join(row.get("categories_tags", [])) if isinstance(row.get("categories_tags"), list) else "",
            "ingredients": row.get("ingredients_text", ""),
            "energy_kcal": pd.to_numeric(row.get("energy-kcal_100g"), errors="coerce"),
        }
        for off_col, gdb_col in NUTRIENTS_MAP.items():
            rec[gdb_col] = pd.to_numeric(row.get(off_col), errors="coerce")
        rows.append(rec)

    df = pd.DataFrame(rows)
    df["n_nutrients"] = df[NUTRIENT_COLS].notna().sum(axis=1)
    df_clean = df[df["n_nutrients"] >= 10].copy()
    print(f"Toplam ürün: {len(df)} | ≥10 besin değeri olan: {len(df_clean)}")
    return df_clean


def log_transform(df, cols, fill_val=-20):
    out = df[cols].copy().astype(float)
    out = out.apply(np.log).replace([np.inf, -np.inf], fill_val).fillna(fill_val)
    return out


def train_fpro_model(training_path=TRAINING_CSV, model_cache="fpro_models.pkl"):
    if os.path.exists(model_cache):
        print(f"Model cache bulundu: {model_cache}")
        with open(model_cache, "rb") as f:
            return pickle.load(f)

    print("Eğitim verisi yükleniyor...")
    train_df = pd.read_csv(training_path)
    train_df = train_df[train_df["novaclass"].isin([1, 2, 3, 4])].copy()
    train_df["novaclass"] = train_df["novaclass"].astype(int)

    X_log = log_transform(train_df, NUTRIENT_COLS).values
    y = train_df["novaclass"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    smote = SMOTE(random_state=42)
    model_per_fold = []

    for fold, (train_idx, _) in enumerate(cv.split(X_log, y), 1):
        print(f"  Fold {fold}/5 eğitiliyor...")
        X_tr, y_tr = X_log[train_idx], y[train_idx]
        X_tr, y_tr = smote.fit_resample(X_tr, y_tr)
        clf = RandomForestClassifier(
            n_estimators=1800, max_features="sqrt", max_depth=260,
            random_state=42, n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        model_per_fold.append(clf)

    with open(model_cache, "wb") as f:
        pickle.dump(model_per_fold, f)
    print(f"Modeller kaydedildi → {model_cache}")
    return model_per_fold


def compute_fpro(product_df, model_per_fold):
    df = product_df.copy()
    df[NUTRIENT_COLS] = df[NUTRIENT_COLS].fillna(0)
    X_log = log_transform(df, NUTRIENT_COLS).values

    fpro_folds = []
    for fold_idx, model in enumerate(model_per_fold, 1):
        probs = model.predict_proba(X_log)
        classes = list(model.classes_)
        p1 = probs[:, classes.index(1)]
        p4 = probs[:, classes.index(4)]
        fpro_fold = (1 - p1 + p4) / 2
        df[f"FPro_fold{fold_idx}"] = fpro_fold
        fpro_folds.append(fpro_fold)

    fpro_matrix = np.stack(fpro_folds, axis=1)
    df["FPro"] = fpro_matrix.mean(axis=1)
    df["FPro_std"] = fpro_matrix.std(axis=1)
    df["NOVA_class"] = pd.cut(
        df["FPro"],
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=[1, 2, 3, 4],
        include_lowest=True,
    ).astype(int)

    return df


if __name__ == "__main__":
    raw = fetch_turkey_products(max_pages=50, page_size=100)
    products = build_nutrient_df(raw)
    models = train_fpro_model(TRAINING_CSV)
    results = compute_fpro(products, models)

    out_cols = ["original_ID", "name", "brand", "store", "category",
                "ingredients", "energy_kcal", *NUTRIENT_COLS,
                "n_nutrients", "FPro", "FPro_std", "NOVA_class"]
    results[out_cols].to_csv("TurkishGroceryDB_FPro.csv", index=False)
    print("\nSonuçlar → TurkishGroceryDB_FPro.csv")
    print("\n=== FPro Dağılımı ===")
    print(results["FPro"].describe())
    print("\n=== NOVA Sınıf Dağılımı ===")
    print(results["NOVA_class"].value_counts().sort_index())
