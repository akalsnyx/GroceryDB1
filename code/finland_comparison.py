# -*- coding: utf-8 -*-
"""
Bagimsiz karsilastirma: Finlandiya modeli (Nedaei Janbesaraei vd., 2026, medRxiv) ile bizim 6P/7P FPro.

Tek basina calisir; diger betiklere ihtiyac yoktur. Colab'da tek hucrede:

    !pip -q install duckdb imbalanced-learn huggingface_hub
    !wget -q -O finland_comparison.py https://raw.githubusercontent.com/akalsnyx/GroceryDB1/main/code/finland_comparison.py
    %run finland_comparison.py

Ne yapar:
  1. Drive'daki iki dosyayi bulur: off_turkey_raw.parquet ve TurkishGroceryDB_FPro*.csv (bizim skorlar).
  2. Open Food Facts dokumunu (HF, ~7.7 GB) indirir; NOVA etiketi olan ve on besinin tamami dolu urunleri
     ceker. Turkiye etiketli urunler egitimden cikarilir, boylece karsilastirilan urunler modele hic gosterilmez.
  3. Finlandiya makalesinin on besinlik panelini ve ayarlarini kullanir: enerji (kJ), yag, doymus yag,
     karbonhidrat, seker, lif, sodyum, kalsiyum, demir, protein; 0 -> 1e-20, dogal log; RandomForest
     (1800 agac, max_depth 260, sqrt); SMOTE; 5 kat. Makalenin "balanced" duyarlilik kolu gibi
     sinif basina en fazla 7000 urun alinir (Colab'da dakikalar icinde biter). Yazarlar egitilmis modeli
     henuz paylasmadigi icin model burada yeniden egitilir.
  4. On besini tam olan Turk urunlerinde iki skoru karsilastirir: Spearman/Pearson, NOVA 4 uyumu,
     OFF NOVA etiketiyle uyum. Sonuclari ve 600 dpi sekli Drive'a yazar.
"""
import glob
import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- ayarlar
DRIVE_ROOT = "/content/drive/MyDrive"            # dosyalar bunun altinda herhangi bir yerde olabilir
OUT_SUBDIR = "fpro_ulke/finlandiya_karsilastirma"
PER_CLASS = 7000      # makalenin balanced kolu; None = tum veri (cok uzun surer)
N_TREES, MAX_DEPTH, SEED, N_FOLDS = 1800, 260, 42, 5
TRAIN_CACHE = "off_nova_10nutrient_train.parquet"

PANEL = ["energy-kj", "fat", "saturated-fat", "carbohydrates", "sugars",
         "fiber", "sodium", "calcium", "iron", "proteins"]
OFF_PARQUET_REPO = ("openfoodfacts/product-database", "food.parquet")


def find_file(pattern):
    hits = sorted(glob.glob(os.path.join(DRIVE_ROOT, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(f"Drive'da bulunamadi: {pattern} (DRIVE_ROOT={DRIVE_ROOT})")
    print(f"  {pattern} -> {hits[0]}")
    return hits[0]


def panel_sql(source, where):
    """nutriments listesinden on besini sutun olarak cikaran DuckDB sorgusu."""
    cols = []
    for n in PANEL:
        if n == "energy-kj":   # kJ yoksa kcal * 4.184
            cols.append("""coalesce([x."100g" FOR x IN nutriments IF x.name='energy-kj'][1],
                                    [x."100g" FOR x IN nutriments IF x.name='energy-kcal'][1] * 4.184) AS "energy-kj" """)
        else:
            cols.append(f"""[x."100g" FOR x IN nutriments IF x.name='{n}'][1] AS "{n}" """)
    return f"SELECT code, nova_group, {', '.join(cols)} FROM {source} WHERE {where}"


def clean(df):
    """Makaledeki adimlar: eksik ve negatif satirlari at, 0 -> 1e-20, dogal log."""
    df = df.dropna(subset=PANEL)
    df = df[(df[PANEL] >= 0).all(axis=1)].copy()
    X = np.log(df[PANEL].astype(float).replace(0, 1e-20))
    return df, X.values


def build_training_set():
    import duckdb
    if os.path.exists(TRAIN_CACHE):
        print(f"Egitim verisi onbellekten: {TRAIN_CACHE}")
        return pd.read_parquet(TRAIN_CACHE)
    from huggingface_hub import hf_hub_download
    print("Open Food Facts dokumu indiriliyor (~7.7 GB, bir kez)...")
    path = hf_hub_download(repo_id=OFF_PARQUET_REPO[0], filename=OFF_PARQUET_REPO[1], repo_type="dataset")
    print("NOVA etiketli ve on besini tam urunler cikariliyor...")
    q = panel_sql(f"read_parquet('{path}')",
                  "nova_group BETWEEN 1 AND 4 AND NOT list_contains(countries_tags, 'en:turkey')")
    df = duckdb.connect().execute(q).df()
    df = df.dropna(subset=PANEL)
    df.to_parquet(TRAIN_CACHE, index=False)
    print(f"  {len(df):,} urun (Finlandiya makalesi: 227,930; dokum tarihi farkli)")
    return df


def train(df):
    from imblearn.over_sampling import SMOTE
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold

    df, X = clean(df)
    y = df.nova_group.astype(int).values
    print("Sinif dagilimi:", pd.Series(y).value_counts().sort_index().to_dict())
    if PER_CLASS:
        rng = np.random.default_rng(SEED)
        keep = np.concatenate([rng.choice(np.where(y == c)[0], min(PER_CLASS, (y == c).sum()), replace=False)
                               for c in np.unique(y)])
        X, y = X[keep], y[keep]
    X, y = SMOTE(random_state=SEED).fit_resample(X, y)
    print(f"Egitim: {len(y):,} satir (SMOTE sonrasi), {N_FOLDS} orman x {N_TREES} agac")
    models, accs = [], []
    for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y)):
        m = RandomForestClassifier(n_estimators=N_TREES, max_depth=MAX_DEPTH, max_features="sqrt",
                                   random_state=SEED, n_jobs=-1).fit(X[tr], y[tr])
        accs.append((m.predict(X[te]) == y[te]).mean())
        print(f"  kat {k + 1}: dogruluk {accs[-1]:.3f}")
        models.append(m)
    print(f"Capraz dogrulama ortalamasi {np.mean(accs):.3f} (Finlandiya makalesi: 0.911; iyimser, SMOTE once)")
    return models


def score(models, X):
    probs = np.stack([m.predict_proba(X) for m in models])
    cls = list(models[0].classes_)
    fpro = ((1 - probs[:, :, cls.index(1)] + probs[:, :, cls.index(4)]) / 2).mean(axis=0)
    nova = np.array(cls)[probs.mean(axis=0).argmax(axis=1)]
    return fpro, nova


def main():
    import duckdb
    from scipy.stats import pearsonr, spearmanr

    if os.path.exists("/content") and not os.path.exists("/content/drive/MyDrive"):
        from google.colab import drive
        drive.mount("/content/drive")
    print("Dosyalar araniyor:")
    raw_path = find_file("off_turkey_raw.parquet")
    ours_path = find_file("TurkishGroceryDB_FPro*.csv")
    out_dir = os.path.join(os.path.dirname(ours_path), OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)

    models = train(build_training_set())

    tr = duckdb.connect().execute(panel_sql(f"read_parquet('{raw_path}')", "TRUE")).df()
    tr, Xtr = clean(tr)
    tr["FPro_FIN"], tr["NOVA_FIN"] = score(models, Xtr)

    ours = pd.read_csv(ours_path, dtype={"code": str, "original_ID": str})
    if "code" not in ours.columns:   # ana cikti barkodu original_ID olarak tutar
        ours = ours.rename(columns={"original_ID": "code"})
    keep = [c for c in ["code", "panel", "FPro", "NOVA_pred", "FPro_12P", "OFF_nova_group"] if c in ours.columns]
    m = tr.drop(columns=["nova_group"]).merge(ours[keep], on="code", how="inner")
    print(f"\nOn besini tam ve bizim tarafimizdan puanlanan Turk urunu: {len(m)}")

    rows = []
    def add(name, a, b):
        ok = a.notna() & b.notna()
        if ok.sum() >= 10:
            rows.append({"karsilastirma": name, "n": int(ok.sum()),
                         "spearman": spearmanr(a[ok], b[ok])[0], "pearson": pearsonr(a[ok], b[ok])[0],
                         "ort_fark": (a[ok] - b[ok]).mean()})
    add("FIN-10 vs bizim (6P/7P)", m.FPro_FIN, m.FPro)
    for p in ["7P", "6P"]:
        if "panel" in m:
            s = m[m.panel == p]
            add(f"FIN-10 vs bizim {p}", s.FPro_FIN, s.FPro)
    if "FPro_12P" in m:
        add("FIN-10 vs ozgun 12P", m.FPro_FIN, m.FPro_12P)
        add("bizim vs ozgun 12P", m.FPro, m.FPro_12P)
    summ = pd.DataFrame(rows).round(3)

    agree = {"NOVA4 ikili uyum (FIN vs bizim)": ((m.NOVA_FIN == 4) == (m.NOVA_pred == 4)).mean(),
             "dort sinif uyum (FIN vs bizim)": (m.NOVA_FIN == m.NOVA_pred).mean()}
    if "OFF_nova_group" in m:
        lab = m[m.OFF_nova_group.between(1, 4)]
        agree[f"OFF NOVA uyumu, FIN (n={len(lab)})"] = (lab.NOVA_FIN == lab.OFF_nova_group).mean()
        agree[f"OFF NOVA uyumu, bizim (n={len(lab)})"] = (lab.NOVA_pred == lab.OFF_nova_group).mean()
    agree = pd.Series(agree).round(3)

    print("\n=== FPro karsilastirmasi ===\n" + summ.to_string(index=False))
    print("\n=== NOVA uyumu ===\n" + agree.to_string())
    m.to_csv(os.path.join(out_dir, "finlandiya_vs_bizim_urunler.csv"), index=False)
    summ.to_csv(os.path.join(out_dir, "finlandiya_vs_bizim_ozet.csv"), index=False)
    agree.rename("oran").to_csv(os.path.join(out_dir, "finlandiya_vs_bizim_nova_uyum.csv"))

    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
    fig, ax = plt.subplots(figsize=(85 / 25.4, 85 / 25.4))
    groups = [(p, c) for p, c in [("7P", "#257de0"), ("6P", "#f47230")]
              if "panel" in m and (m.panel == p).sum() > 0]
    if len(groups) < 2:   # tek panel ya da panel sutunu yok: tek seri
        ax.scatter(m.FPro, m.FPro_FIN, s=9, alpha=0.55, color="#257de0", edgecolor="none")
    else:
        for p, c in groups:
            s = m[m.panel == p]
            ax.scatter(s.FPro, s.FPro_FIN, s=9, alpha=0.55, color=c, edgecolor="none", label=f"{p} (n={len(s)})")
        ax.legend(frameon=False, loc="lower right")
    ax.plot([0, 1], [0, 1], color="0.5", lw=0.8, ls="--")
    r = spearmanr(m.FPro, m.FPro_FIN)[0]
    ticks = [0, .25, .5, .75, 1]
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=ticks, yticks=ticks,
           xlabel="FPro, this study (mandatory label panel)",
           ylabel="FPro, ten-nutrient model\n(Nedaei Janbesaraei et al., 2026)")
    ax.text(0.03, 0.97, f"Spearman ρ = {r:.2f}\nn = {len(m)}", transform=ax.transAxes, va="top")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ["png", "pdf", "tiff"]:
        fig.savefig(os.path.join(out_dir, f"FigS1_finland_comparison.{ext}"), dpi=600)
    print(f"\nCiktilar -> {out_dir}")


if __name__ == "__main__":
    main()
