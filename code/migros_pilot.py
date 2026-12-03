# Migros Sanal Market - deneme kazimasi (kucuk ornek, yavas, kaldigi yerden devam eder)
#   %run migros_pilot.py                       -> 300 urun
#   %run migros_pilot.py 1000 /content/drive/MyDrive/migros_pilot
import gzip
import hashlib
import html as htmllib
import json
import os
import random
import re
import sys
import time
from collections import Counter

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.migros.com.tr"
SITEMAP = BASE + "/hermes/api/sitemaps/sitemap.xml"
UA = {"User-Agent": "Mozilla/5.0 (academic research; packaged food label study)"}
DELAY = 1.5
PRODUCT_RE = re.compile(r"-p-[0-9a-f]+/?$")


def fetch(url):
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    body = r.content
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return body.decode("utf-8", errors="replace")


def product_urls(cache_path):
    if os.path.exists(cache_path):
        return json.load(open(cache_path))
    todo, seen, products = [SITEMAP], set(), set()
    while todo:
        url = todo.pop()
        if url in seen:
            continue
        seen.add(url)
        locs = [htmllib.unescape(x) for x in re.findall(r"<loc>\s*(.*?)\s*</loc>", fetch(url))]
        subs = [u for u in locs if ".xml" in u]
        todo.extend(subs)
        products.update(u for u in locs if PRODUCT_RE.search(u))
        print(f"  {url}: {len(locs)} adres, {len(subs)} alt harita, toplam urun {len(products)}")
        time.sleep(DELAY)
    urls = sorted(products)
    json.dump(urls, open(cache_path, "w"))
    return urls


def parse_product(page, url):
    soup = BeautifulSoup(page, "html.parser")
    rec = {"url": url, "name": "", "category_path": "", "price": None, "ingredients": "", "nutrients": {}}

    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        rec["name"] = rec["name"] or re.sub(r"\s*-\s*Migros\s*$", "", data.get("name", ""))
        crumbs = (data.get("breadcrumb") or {}).get("itemListElement") or []
        rec["category_path"] = " > ".join(c.get("item", {}).get("name", "") for c in crumbs)
        offers = (data.get("mainEntity") or {}).get("offers") or {}
        if isinstance(offers, dict):
            rec["price"] = offers.get("price") or offers.get("lowPrice")
        m = re.search(r"<strong>\s*İçindekiler\s*</strong>\s*(?:<br\s*/?>)?(.*?)</p>", data.get("description", ""), flags=re.S)
        if m:
            rec["ingredients"] = BeautifulSoup(m.group(1), "html.parser").get_text(" ", strip=True)

    for table in soup.find_all("table"):
        head = table.find("thead")
        if not head or "Besin Değeri" not in head.get_text():
            continue
        rec["nutrient_basis"] = head.get_text(" ", strip=True).replace("Besin Değeri", "").strip()
        for row in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in row.find_all("td")]
            if len(cells) >= 2 and cells[0]:
                rec["nutrients"][cells[0]] = cells[1]
    return rec


def main(n=300, out_dir="/content/drive/MyDrive/migros_pilot"):
    pages_dir = os.path.join(out_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)

    urls = product_urls(os.path.join(out_dir, "product_urls.json"))
    print(f"Site haritasinda {len(urls)} urun adresi var.")
    sample = random.Random(42).sample(urls, min(n, len(urls)))

    records, failures = [], 0
    for i, url in enumerate(sample, 1):
        path = os.path.join(pages_dir, hashlib.md5(url.encode()).hexdigest() + ".html")
        if os.path.exists(path):
            page = open(path, encoding="utf-8").read()
        else:
            try:
                page = fetch(url)
                failures = 0
            except Exception as e:
                failures += 1
                print(f"  hata ({failures}): {url} -> {e}")
                if failures >= 5:
                    print("Arka arkaya 5 hata: site erisimi kisitliyor olabilir, duruluyor.")
                    break
                time.sleep(30)
                continue
            open(path, "w", encoding="utf-8").write(page)
            time.sleep(DELAY)
        records.append(parse_product(page, url))
        if i % 25 == 0:
            print(f"  {i}/{len(sample)}")

    df = pd.DataFrame(records)
    df["n_nutrients"] = df["nutrients"].map(len)
    df["top_category"] = df["category_path"].str.split(" > ").str[0]
    out = df.assign(nutrients=df["nutrients"].map(lambda d: json.dumps(d, ensure_ascii=False)))
    out.to_csv(os.path.join(out_dir, "migros_pilot.csv"), index=False)

    print(f"\n{len(df)} urun okundu | besin tablosu olan: {(df.n_nutrients > 0).sum()} | icindekiler olan: {(df.ingredients != '').sum()}")
    print("\n=== Ust kategoriye gore (urun / besin tablosu olan) ===")
    print(df.groupby("top_category").agg(urun=("url", "size"), besin_tablosu=("n_nutrients", lambda s: (s > 0).sum()))
            .sort_values("urun", ascending=False).to_string())
    print("\n=== Besin tablosundaki satir adlari (kac urunde) ===")
    for name, count in Counter(k for d in df["nutrients"] for k in d).most_common(40):
        print(f"  {count:5d}  {name}")
    print("\n=== Olcu birimi basliklari ===")
    print(df.get("nutrient_basis", pd.Series(dtype=str)).value_counts().to_string())
    print("\n=== Ornek 3 urun ===")
    for r in df[df.n_nutrients > 0].head(3).to_dict("records"):
        print(json.dumps({k: r[k] for k in ["name", "category_path", "price", "ingredients", "nutrients"]}, ensure_ascii=False)[:700])


if __name__ == "__main__":
    args = sys.argv[1:]
    main(int(args[0]) if args else 300, args[1] if len(args) > 1 else "/content/drive/MyDrive/migros_pilot")
