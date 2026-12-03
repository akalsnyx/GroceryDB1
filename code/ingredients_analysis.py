# Uc ek analiz: (A) katki maddesi sayisi, (B) malzeme birliktelik agi, (C) sade formulasyon payi
#   %run ingredients_analysis.py
import itertools
import os
from collections import Counter

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from figures import BLUE, COUNTRY, GRID, INK, MUTED, SEQ, panel_label, pretty, save
from robustness import common_strata, standardized

DRIVE = "/content/drive/MyDrive"
PARQUET = "/content/off/food.parquet"
TR = "Türkiye"
ORANGE = "#f47230"
MIN_ING = 20        # bir malzemenin aga girmesi icin en az urun
MIN_CO = 8          # bir kenar icin en az birlikte gorulme
MIN_NPMI = 0.25
MIN_N = 30


def extract(df, parquet_path, cache="off_ingredients_v2.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    if not os.path.exists(parquet_path):
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download("openfoodfacts/product-database", "food.parquet",
                                       repo_type="dataset", local_dir=os.path.dirname(parquet_path))
    con = duckdb.connect()
    con.register("codes", df[["code"]].drop_duplicates())
    out = con.execute(f"""
        SELECT code, additives_n, ingredients_n, additives_tags, ingredients_original_tags AS ingredients_tags
        FROM read_parquet('{parquet_path}') WHERE code IN (SELECT code FROM codes)
    """).df().drop_duplicates("code")
    out.to_parquet(cache, index=False)
    return out


def as_list(x):
    return [t for t in x if isinstance(t, str)] if isinstance(x, (list, tuple, np.ndarray)) else []


def additives(df, order, out_dir):
    print("=== A) Katki maddesi sayisi ===")
    d = df[df.ingredients_n > 0].copy()
    cov = (100 * df.assign(ok=df.ingredients_n > 0).groupby("country").ok.mean()).reindex(order)
    strata = common_strata(d, "stratum_sub")
    d["has_add"] = (d.additives_n >= 1).astype(float)
    d["many_add"] = (d.additives_n >= 5).astype(float)
    tab = pd.DataFrame({
        "icindekiler_var_%": cov,
        "urun": d.groupby("country").size(),
        "katki_ort": d.groupby("country").additives_n.mean(),
        "katki_ort_TR_bilesimiyle": standardized(d, "additives_n", "stratum_sub", strata),
        ">=1_katki_%_TR_bil": 100 * standardized(d, "has_add", "stratum_sub", strata),
        ">=5_katki_%_TR_bil": 100 * standardized(d, "many_add", "stratum_sub", strata),
        "FPro~katki_Spearman": pd.Series({c: spearmanr(g.FPro, g.additives_n)[0] for c, g in d.groupby("country")}),
    }).reindex(order).round(3)
    print(tab.to_string())

    d["FPro_bin"] = pd.cut(d.FPro, np.linspace(0, 1, 11), include_lowest=True)
    d["grp"] = np.where(d.country == TR, "Türkiye", "Other six countries")
    curve = d.groupby(["FPro_bin", "grp"], observed=True).additives_n.mean().unstack("grp")
    print("\nFPro dilimine gore ortalama katki sayisi:")
    print(curve.round(2).to_string())

    t = d[d.country == TR].copy()
    t["hidden"] = (t.FPro < 0.5) & (t.additives_n >= 3)
    print(f"\nTurkiye: FPro < 0.5 oldugu halde >= 3 katkili urun: {t.hidden.sum()} / {len(t)} (%{100 * t.hidden.mean():.1f}); "
          f"FPro < 0.5 olanlarin %{100 * t[t.FPro < 0.5].hidden.mean():.1f}'i")
    sub = t.groupby("food_subgroup").agg(urun=("FPro", "size"), FPro_ortanca=("FPro", "median"),
                                         katki_ort=("additives_n", "mean"), gizli=("hidden", "sum"),
                                         gizli_pct=("hidden", lambda s: 100 * s.mean()))
    sub = sub[sub.urun >= MIN_N].sort_values("gizli_pct", ascending=False).round(2)
    print("\nTurkiye alt gruplari (gizli = dusuk FPro, >= 3 katki):")
    print(sub.to_string())
    top = Counter(a for tags in t.additives_tags for a in set(as_list(tags)))
    hid = Counter(a for tags in t[t.hidden].additives_tags for a in set(as_list(tags)))
    print("\nTurkiye'de en sik katkilar (urun sayisi | 'gizli' urunlerde):")
    for a, n in top.most_common(15):
        print(f"  {a:14s} {n:5d} | {hid.get(a, 0)}")

    tab.to_csv(os.path.join(out_dir, "katki_ulke.csv")); sub.to_csv(os.path.join(out_dir, "katki_turkiye_altgrup.csv"))
    curve.to_csv(os.path.join(out_dir, "katki_fpro_egrisi.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(wspace=0.75, width_ratios=[1, 1.1]))
    ax = axes[0]
    x = np.linspace(0.05, 0.95, 10)[: len(curve)]
    for name, color in [("Other six countries", ORANGE), ("Türkiye", BLUE)]:
        if name in curve:
            ax.plot(x, curve[name].values, color=color, linewidth=1.6, marker="o", markersize=3.5, label=name)
    ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.6)
    ax.set(xlim=(0, 1), xlabel="FPro (bins of 0.1)", ylabel="Mean number of additives")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    ax = axes[1]
    s2 = sub[(sub.gizli_pct > 0) & ~sub.index.str.contains("yok")].sort_values("gizli_pct")
    ax.barh(range(len(s2)), s2.gizli_pct, color=BLUE, height=0.6)
    ax.set_yticks(range(len(s2))); ax.set_yticklabels([pretty(str(i).replace("en:", "")) for i in s2.index])
    ax.set_xlabel("Share of products with FPro < 0.5\nand ≥ 3 additives (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    for a, letter in zip(axes, "ab"):
        panel_label(a, letter)
    save(fig, os.path.join(out_dir, "figures"), "Fig5_additives")


def network(df, out_dir):
    print("\n=== B) Malzeme birliktelik agi (Turkiye) ===")
    t = df[df.country == TR].copy()
    t["ings"] = t.ingredients_tags.map(lambda x: sorted({i for i in as_list(x) if i.startswith("en:")}))
    all_tags = [i for x in t.ingredients_tags for i in as_list(x)]
    t = t[t.ings.map(len) >= 2]
    print(f"En az 2 taninan malzemesi olan urun: {len(t)} | taninan (en:) etiket orani: "
          f"%{100 * np.mean([i.startswith('en:') for i in all_tags]) if all_tags else 0:.0f}")
    n = len(t)
    freq = Counter(i for ings in t.ings for i in ings)
    keep = {i for i, c in freq.items() if c >= MIN_ING}
    overall = t.FPro.median()

    rows = []
    for ing in keep:
        f = t[t.ings.map(lambda s: ing in s)].FPro
        rows.append({"malzeme": ing.replace("en:", ""), "urun": len(f), "FPro_ortanca": f.median(), "fark": f.median() - overall})
    ing_tab = pd.DataFrame(rows).set_index("malzeme").sort_values("fark")
    print(f"\n{len(ing_tab)} malzeme (>= {MIN_ING} urun). Genel FPro ortancasi {overall:.3f}")
    print("En dusuk FPro ile birlikte gorulen 15 malzeme:"); print(ing_tab.head(15).round(3).to_string())
    print("\nEn yuksek FPro ile birlikte gorulen 15 malzeme:"); print(ing_tab.tail(15).iloc[::-1].round(3).to_string())

    co = Counter()
    for ings in t.ings:
        co.update(itertools.combinations([i for i in ings if i in keep], 2))
    G = nx.Graph()
    for (a, b), c in co.items():
        if c < MIN_CO:
            continue
        pxy, px, py = c / n, freq[a] / n, freq[b] / n
        npmi = np.log(pxy / (px * py)) / -np.log(pxy)
        if npmi >= MIN_NPMI:
            G.add_edge(a.replace("en:", ""), b.replace("en:", ""), weight=float(npmi), count=c)
    comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=42), key=len, reverse=True)
    mod = nx.community.modularity(G, comms, weight="weight")
    print(f"\nAg: {G.number_of_nodes()} dugum, {G.number_of_edges()} kenar (birliktelik >= {MIN_CO}, NPMI >= {MIN_NPMI}); "
          f"{len(comms)} topluluk, modulerlik {mod:.3f}")
    node_comm = {v: k for k, c in enumerate(comms) for v in c}
    t["comm"] = t.ings.map(lambda s: Counter(node_comm[i.replace("en:", "")] for i in s if i.replace("en:", "") in node_comm))
    t["comm"] = t.comm.map(lambda c: c.most_common(1)[0][0] if c else np.nan)
    crow = []
    for k, c in enumerate(comms):
        if len(c) < 3:
            continue
        members = sorted(c, key=lambda v: -freq["en:" + v])
        prod = t[t.comm == k]
        crow.append({"topluluk": k + 1, "malzeme_sayisi": len(c), "urun": len(prod),
                     "FPro_ortanca": prod.FPro.median() if len(prod) else np.nan,
                     "en_sik_malzemeler": ", ".join(members[:8])})
    ctab = pd.DataFrame(crow).set_index("topluluk")
    pd.set_option("display.max_colwidth", 120)
    print(ctab.round(3).to_string())

    ing_tab.round(4).to_csv(os.path.join(out_dir, "malzeme_fpro.csv")); ctab.to_csv(os.path.join(out_dir, "malzeme_topluluklar.csv"))
    nx.to_pandas_edgelist(G).to_csv(os.path.join(out_dir, "malzeme_agi_kenarlar.csv"), index=False)
    pd.DataFrame({"malzeme": list(G), "urun": [freq["en:" + v] for v in G], "topluluk": [node_comm[v] + 1 for v in G],
                  "FPro_ortanca": [ing_tab.FPro_ortanca.get(v, np.nan) for v in G]}).to_csv(
        os.path.join(out_dir, "malzeme_agi_dugumler.csv"), index=False)

    H = G.subgraph(max(nx.connected_components(G), key=len)) if G.number_of_nodes() else G
    pos = nx.spring_layout(H, weight="weight", seed=42, k=2.8 / np.sqrt(max(H.number_of_nodes(), 1)), iterations=300)
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    nx.draw_networkx_edges(H, pos, ax=ax, width=0.25, edge_color="#c9c9c9", alpha=0.6)
    vals = np.array([ing_tab.FPro_ortanca.get(v, overall) for v in H])
    sizes = np.array([freq["en:" + v] for v in H], dtype=float)
    sc = ax.scatter([pos[v][0] for v in H], [pos[v][1] for v in H], s=5 + 150 * sizes / sizes.max(), c=vals, cmap=SEQ,
                    vmin=0, vmax=1, edgecolor="white", linewidth=0.4, zorder=3)
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    for v in sorted(H, key=lambda v: -freq["en:" + v])[:28]:
        ax.text(pos[v][0], pos[v][1], "  " + pretty(v), fontsize=5.8, va="center", ha="left", color=INK, zorder=5,
                path_effects=halo)
    ax.set_axis_off()
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.01, shrink=0.6)
    cb.set_label("Median FPro of products containing the ingredient", fontsize=7.5); cb.outline.set_visible(False)
    save(fig, os.path.join(out_dir, "figures"), "Fig6_ingredient_network")


def simple_formulation(df, order, out_dir):
    print("\n=== C) Sade formulasyon payi (en cok 3 malzeme, katki yok) ===")
    d = df[df.ingredients_n > 0].copy()
    d["simple"] = ((d.ingredients_n <= 3) & (d.additives_n == 0)).astype(float)
    g = d.groupby(["stratum_sub", "country"]).simple.agg(["mean", "size"])
    pv = (100 * g["mean"]).where(g["size"] >= MIN_N).unstack("country").reindex(columns=order).dropna(subset=[TR])
    pv["TR - digerlerinin ortancasi"] = pv[TR] - pv[[c for c in order if c != TR]].median(axis=1)
    pv = pv.sort_values("TR - digerlerinin ortancasi", ascending=False).round(1)
    print("Alt grup x ulke, sade formulasyonlu urun yuzdesi:")
    print(pv.to_string())
    strata = common_strata(d, "stratum_sub")
    print("\nUlke geneli, Turkiye bilesimine standardize sade formulasyon %:")
    print((100 * standardized(d, "simple", "stratum_sub", strata)).reindex(order).round(1).to_string())
    t = d[d.country == TR]
    print("\nTurkiye'de sade ve sade olmayan urunlerin FPro ortancasi:",
          t.groupby("simple").FPro.median().round(3).rename({0.0: "sade degil", 1.0: "sade"}).to_dict())
    pv.to_csv(os.path.join(out_dir, "sade_formulasyon_altgrup_x_ulke.csv"))


def main(drive=DRIVE, parquet_path=PARQUET):
    out_dir = os.path.join(drive, "fpro_ulke")
    os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
    pd.set_option("display.width", 250)
    df = pd.read_csv(os.path.join(out_dir, "fpro_ulkeler.csv"), dtype={"code": str})
    ing = extract(df, parquet_path)
    df = df.merge(ing, on="code", how="left")
    df["additives_n"] = pd.to_numeric(df.additives_n, errors="coerce").fillna(0)
    df["ingredients_n"] = pd.to_numeric(df.ingredients_n, errors="coerce").fillna(0)
    df["food_group"] = df.food_group.fillna("(grup yok)").str.replace("en:", "", regex=False)
    df["food_subgroup"] = df.food_subgroup.fillna("(alt grup yok)").str.replace("en:", "", regex=False)
    df["stratum_sub"] = df.food_group + " / " + df.food_subgroup
    order = [c for c in COUNTRY if c in set(df.country)]
    additives(df, order, out_dir)
    network(df, out_dir)
    simple_formulation(df, order, out_dir)
    print(f"\nTablolar ve sekiller -> {out_dir}")


if __name__ == "__main__":
    main()
