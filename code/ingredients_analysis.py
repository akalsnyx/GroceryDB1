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
DUCK_MEMORY = "3GB"  # Colab RAM korumasi
WELL = 0.8         # listenin en az bu kadari OFF sozlugunde taniniyorsa 'iyi taninan'


def extract(df, parquet_path, cache="off_ingredients_v2.parquet"):
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    if not os.path.exists(parquet_path):
        from huggingface_hub import hf_hub_download
        parquet_path = hf_hub_download("openfoodfacts/product-database", "food.parquet",
                                       repo_type="dataset", local_dir=os.path.dirname(parquet_path))
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{DUCK_MEMORY}'; SET threads=2; SET preserve_insertion_order=false")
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
    # Turkce listelerde tanima dusuk oldugu icin egri yalnizca iyi taninan listelerle cizilir (bkz. D bolumu)
    g = d[d.well].groupby(["FPro_bin", "country"], observed=True).additives_n.agg(["mean", "size"])
    curve = g["mean"].where(g["size"] >= 15).unstack("country").reindex(columns=order)
    print(f"\nFPro dilimine gore ortalama katki sayisi, yalniz >= %{100 * WELL:.0f} taninan listeler (en az 15 urunlu hucreler):")
    print(curve.round(2).to_string())

    t = d[d.country == TR].copy()
    t["hidden"] = (t.FPro < 0.5) & (t.additives_n >= 3)
    print(f"\nTurkiye: FPro < 0.5 oldugu halde >= 3 katkili urun: {t.hidden.sum()} / {len(t)} (%{100 * t.hidden.mean():.1f}); "
          f"FPro < 0.5 olanlarin %{100 * t[t.FPro < 0.5].hidden.mean():.1f}'i")
    tw = t[t.well]
    print(f"  yalniz iyi taninan listelerde: {tw.hidden.sum()} / {len(tw)} (%{100 * tw.hidden.mean():.1f}); "
          f"FPro < 0.5 olanlarin %{100 * tw[tw.FPro < 0.5].hidden.mean():.1f}'i")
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

    x = np.array([iv.mid for iv in curve.index])
    others = [c for c in order if c != TR]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.32))
    for ax, c in zip(axes.ravel(), others):
        ax.plot(x, curve[TR].values, color=BLUE, linewidth=1.5, marker="o", markersize=2.8, label="Türkiye")
        ax.plot(x, curve[c].values, color=ORANGE, linewidth=1.5, marker="o", markersize=2.8, label="Comparison country")
        ax.set_title(COUNTRY[c], fontsize=8.5, loc="left")
        ax.set_xticks([0, 0.5, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, np.nanmax(curve.values) * 1.06)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.6)
    fig.supxlabel("FPro (bins of 0.1)", fontsize=8, y=0.01); fig.supylabel("Mean number of additives", fontsize=8, x=0.045)
    save(fig, os.path.join(out_dir, "figures"), "Fig5_additives_by_country")

    s2 = sub[(sub.gizli_pct > 0) & ~sub.index.str.contains("yok")].sort_values("gizli_pct")
    fig, ax = plt.subplots(figsize=(3.5, 0.26 * len(s2) + 0.9))
    ax.barh(range(len(s2)), s2.gizli_pct, color=BLUE, height=0.6)
    ax.set_yticks(range(len(s2))); ax.set_yticklabels([pretty(str(i).replace("en:", "")) for i in s2.index])
    ax.set_xlabel("Share of products with FPro < 0.5\nand ≥ 3 additives (%)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
    save(fig, os.path.join(out_dir, "figures"), "Fig7_low_fpro_many_additives")


def recognition_check(df, order, out_dir):
    """Icindekiler listesinin ne kadari OFF sozlugunde taniniyor; katki karsilastirmasi buna duyarli mi?"""
    print("\n=== D) Malzeme tanima orani ve katki karsilastirmasinin duyarliligi ===")
    d = df[(df.ingredients_n > 0) & df.recognised.notna()].copy()
    d["has_add"] = (d.additives_n >= 1).astype(float)

    rec = pd.DataFrame({
        "urun": d.groupby("country").size(),
        "taninan_ort_%": 100 * d.groupby("country").recognised.mean(),
        "taninan_ortanca_%": 100 * d.groupby("country").recognised.median(),
        ">=%80_taninan_urun_%": 100 * d.groupby("country").well.mean(),
    }).reindex(order).round(1)
    print(rec.to_string())

    d["rec_band"] = pd.cut(d.recognised, [0, 0.5, 0.8, 1.0], include_lowest=True, labels=["<=50%", "50-80%", ">80%"])
    band = d.groupby(["country", "rec_band"], observed=True).additives_n.mean().unstack("rec_band").reindex(order)
    print("\nTanima duzeyine gore ortalama katki sayisi (dusuk tanimada katki az ise eksik sayim var demektir):")
    print(band.round(2).to_string())

    rows = {}
    for label, sel in [("tum listeler", d), ("yalniz >=%80 taninan", d[d.well])]:
        strata = common_strata(sel, "food_group")
        rows[(label, "urun")] = sel.groupby("country").size()
        rows[(label, "katki_ort_TR_bil")] = standardized(sel, "additives_n", "food_group", strata)
        rows[(label, ">=1_katki_%_TR_bil")] = 100 * standardized(sel, "has_add", "food_group", strata)
    cmp_tab = pd.DataFrame(rows).reindex(order).round(2)
    print("\nKatki karsilastirmasi, gida grubu duzeyinde Turkiye bilesimine standardize:")
    print(cmp_tab.to_string())
    for label in ["tum listeler", "yalniz >=%80 taninan"]:
        print(f"  siralama ({label}): " + " < ".join(cmp_tab[(label, "katki_ort_TR_bil")].sort_values().index))
    rec.to_csv(os.path.join(out_dir, "tanima_orani_ulke.csv")); band.to_csv(os.path.join(out_dir, "tanima_duzeyi_katki.csv"))
    cmp_tab.to_csv(os.path.join(out_dir, "katki_duyarlilik.csv"))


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

    nodes = pd.DataFrame({"malzeme": list(G), "urun": [freq["en:" + v] for v in G],
                          "topluluk": [node_comm[v] + 1 for v in G],
                          "FPro_ortanca": [ing_tab.FPro_ortanca.get(v, overall) for v in G]})
    draw_network(nodes, nx.to_pandas_edgelist(G), ctab.FPro_ortanca.to_dict(), os.path.join(out_dir, "figures"))


def draw_network(nodes, edges, comm_fpro, fig_dir):
    """Topluluklar ayri kumeler halinde; dugum rengi o malzemeyi iceren urunlerin FPro ortancasi."""
    G = nx.from_pandas_edgelist(edges, "source", "target", edge_attr=["weight"])
    nodes = nodes[nodes.malzeme.isin(G)].set_index("malzeme")
    comm = nodes.topluluk.to_dict()
    sizes_by_comm = nodes.groupby("topluluk").size().sort_values(ascending=False)

    M = nx.Graph()
    M.add_nodes_from(sizes_by_comm.index)
    for u, v in G.edges():
        if comm[u] != comm[v]:
            w = M.get_edge_data(comm[u], comm[v], {"weight": 0})["weight"]
            M.add_edge(comm[u], comm[v], weight=w + 1)
    # topluluk merkezleri bir cember uzerinde; komsu yerlesim, aralarinda en cok kenar olanlar yan yana gelecek sekilde
    ring = [sizes_by_comm.index[0]]
    left = set(sizes_by_comm.index[1:])
    while left:
        nxt = max(left, key=lambda c: (M.get_edge_data(ring[-1], c, {"weight": 0})["weight"], sizes_by_comm[c]))
        ring.append(nxt); left.remove(nxt)
    angle = {c: 2 * np.pi * i / len(ring) + np.pi / 2 for i, c in enumerate(ring)}
    pos, radius, center = {}, {}, {}
    for c, n_c in sizes_by_comm.items():
        sub = G.subgraph([v for v in G if comm[v] == c])
        inner = nx.kamada_kawai_layout(sub, weight=None) if n_c > 2 else nx.circular_layout(sub)
        span = max(np.abs(np.array(list(inner.values()))).max(), 1e-9)
        inner = {v: xy / span for v, xy in inner.items()}
        radius[c] = 0.18 + 0.36 * np.sqrt(n_c / sizes_by_comm.max())
        center[c] = 1.35 * np.array([np.cos(angle[c]), np.sin(angle[c])])
        for v, xy in inner.items():
            pos[v] = center[c] + radius[c] * xy

    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    inside = [(u, v) for u, v in G.edges() if comm[u] == comm[v]]
    across = [(u, v) for u, v in G.edges() if comm[u] != comm[v]]
    nx.draw_networkx_edges(G, pos, edgelist=across, ax=ax, width=0.2, edge_color="#d9d9d9", alpha=0.45)
    nx.draw_networkx_edges(G, pos, edgelist=inside, ax=ax, width=0.3, edge_color="#b5b5b5", alpha=0.7)
    order = list(G)
    vmin = np.floor(nodes.FPro_ortanca.min() * 10) / 10
    sc = ax.scatter([pos[v][0] for v in order], [pos[v][1] for v in order],
                    s=6 + 130 * nodes.urun.reindex(order).values / nodes.urun.max(),
                    c=nodes.FPro_ortanca.reindex(order).values, cmap=SEQ, vmin=vmin, vmax=1,
                    edgecolor="white", linewidth=0.4, zorder=3)
    ax.set_axis_off(); ax.margins(0.14); ax.set_aspect("equal")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    placed = []
    for c in sizes_by_comm.index:
        out = center[c] / np.linalg.norm(center[c])
        xy = center[c] + out * (radius[c] + 0.12)
        label = f"C{c}" + (f"  ·  median FPro {comm_fpro[c]:.2f}" if c in comm_fpro and not pd.isna(comm_fpro[c]) else "")
        ha = "center" if abs(out[0]) < 0.5 else ("left" if out[0] > 0 else "right")
        t = ax.text(xy[0], xy[1], label, ha=ha, va="center", fontsize=6.8, color=MUTED, fontweight="bold",
                    zorder=6, path_effects=halo)
        placed.append(t.get_window_extent(renderer).expanded(1.05, 1.2))
    picks = [v for c in sizes_by_comm.index for v in nodes[nodes.topluluk == c].urun.nlargest(5).index]
    for v in sorted(picks, key=lambda v: -nodes.urun[v]):
        for dx, dy, ha, va in [(4, 0, "left", "center"), (-4, 0, "right", "center"), (0, 5, "center", "bottom"), (0, -5, "center", "top")]:
            t = ax.annotate(pretty(v), pos[v], xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=5.8, color=INK, zorder=5, path_effects=halo)
            box = t.get_window_extent(renderer).expanded(1.05, 1.15)
            if any(box.overlaps(b) for b in placed):
                t.remove()
                continue
            placed.append(box)
            break
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.03, pad=0.0, shrink=0.4)
    cb.set_label("Median FPro of products containing the ingredient", fontsize=7.5); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    save(fig, fig_dir, "Fig6_ingredient_network")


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
    w = d[d.well]
    gw = w.groupby(["stratum_sub", "country"]).simple.agg(["mean", "size"])
    pw = (100 * gw["mean"]).where(gw["size"] >= MIN_N).unstack("country").reindex(columns=order).dropna(subset=[TR])
    pw["TR - digerlerinin ortancasi"] = pw[TR] - pw[[c for c in order if c != TR]].median(axis=1)
    print(f"\nAyni tablo, yalniz >= %{100 * WELL:.0f} taninan listeler:")
    print(pw.sort_values("TR - digerlerinin ortancasi", ascending=False).round(1).to_string())
    gs = common_strata(w, "food_group")
    print("Ulke geneli (gida grubu duzeyinde standardize), iyi taninan listeler:")
    print((100 * standardized(w, "simple", "food_group", gs)).reindex(order).round(1).to_string())
    pw.to_csv(os.path.join(out_dir, "sade_formulasyon_iyi_taninan.csv"))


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
    tags = df.ingredients_tags.map(as_list)
    df["recognised"] = tags.map(lambda t: np.mean([i.startswith("en:") for i in t]) if len(t) else np.nan)
    df["well"] = df.recognised >= WELL
    order = [c for c in COUNTRY if c in set(df.country)]
    additives(df, order, out_dir)
    network(df, out_dir)
    simple_formulation(df, order, out_dir)
    recognition_check(df, order, out_dir)
    print(f"\nTablolar ve sekiller -> {out_dir}")


if __name__ == "__main__":
    main()
