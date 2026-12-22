"""Collect the TechnoSport public catalogue for a private try-on demo.

Reads only public product pages listed in https://www.technosport.in/products/sitemap.xml
(robots.txt allows these; /api/, /search, cart and account paths are never touched).
One request at a time with a delay. Resumable: already-fetched products are skipped.

Output (gitignored, private demo data - do not publish):
  data/products.jsonl   one JSON record per product colour page
  data/images/<id>.jpg  first product image, 900 px wide (with --images)

Usage:
  python scrape_catalog.py               # metadata for every product
  python scrape_catalog.py --images      # then download one image per product
  python scrape_catalog.py --limit 20    # quick trial
"""
import argparse
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "products.jsonl"
FAILED = DATA / "failed.jsonl"
SITEMAP = "https://www.technosport.in/products/sitemap.xml"
UA = "Mozilla/5.0 (compatible; catalog-demo-builder/1.0)"
DELAY = 1.0
LD = re.compile(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', re.S)


def get(url, binary=False, tries=4):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-IN"})
            with urllib.request.urlopen(req, timeout=40) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                raise
            wait = 30 if e.code == 429 else 3 * (attempt + 1)
        except Exception:
            wait = 3 * (attempt + 1)
        time.sleep(wait)
    raise RuntimeError("giving up on " + url)


def product_urls():
    xml = get(SITEMAP)
    urls = re.findall(r"<loc>([^<]+)</loc>", xml)
    return [u for u in urls if re.search(r"/products/[^/]+/\d+$", u)]


def parse(url, html):
    rec = {"url": url, "id": url.rsplit("/", 1)[1]}
    for block in LD.findall(html):
        try:
            d = json.loads(block)
        except ValueError:
            continue
        kind = d.get("@type")
        if kind == "BreadcrumbList":
            rec["breadcrumb"] = [i.get("name") for i in d.get("itemListElement", [])]
        elif kind == "Product":
            offer = d.get("offers") or {}
            if isinstance(offer, list):
                offer = offer[0] if offer else {}
            rating = d.get("aggregateRating") or {}
            group = d.get("isVariantOf") or {}
            rec.update({
                "name": d.get("name"), "description": d.get("description"),
                "sku": d.get("sku"), "color": d.get("color"), "category": d.get("category"),
                "keywords": d.get("keywords"), "material": d.get("material"),
                "group": group.get("productGroupID"),
                "attributes": {p.get("name"): p.get("value") for p in d.get("additionalProperty", [])},
                "price": offer.get("price"), "currency": offer.get("priceCurrency"),
                "availability": str(offer.get("availability", "")).rsplit("/", 1)[-1],
                "rating": rating.get("ratingValue"), "reviews": rating.get("reviewCount"),
                "images": [(i.get("url") if isinstance(i, dict) else i).split("?")[0]
                           for i in (d.get("image") or [])],
            })
    # MRP (strike-through price) is not in the structured data; keep it if the page exposes it.
    mrp = re.search(r'\\?"mrp\\?"\s*:\s*\\?"?(\d+(?:\.\d+)?)', html)
    if mrp:
        rec["mrp"] = float(mrp.group(1))
    return rec if rec.get("name") else None


def scrape(limit):
    DATA.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(l)["url"] for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()}
    urls = [u for u in product_urls() if u not in done]
    if limit:
        urls = urls[:limit]
    print(f"{len(done)} already saved, {len(urls)} to fetch", flush=True)
    with OUT.open("a", encoding="utf-8") as out, FAILED.open("a", encoding="utf-8") as bad:
        for n, url in enumerate(urls, 1):
            try:
                rec = parse(url, get(url))
                if rec:
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out.flush()
                else:
                    bad.write(json.dumps({"url": url, "error": "no product data"}) + "\n")
            except Exception as e:
                bad.write(json.dumps({"url": url, "error": str(e)[:200]}) + "\n")
            bad.flush()
            if n % 50 == 0:
                print(f"{n}/{len(urls)}", flush=True)
            time.sleep(DELAY)


# Upper-body garments the try-on handles best (Men/Women only; no kids, innerwear, bras, tights).
TRYON_SECTIONS = {"men", "women"}
TRYON_TYPES = {"t-shirts", "jackets", "sweatshirts", "shirts", "tank tops"}


def tryon_fit(rec):
    crumb = [str(c).lower() for c in rec.get("breadcrumb", [])]
    return len(crumb) > 2 and crumb[1] in TRYON_SECTIONS and crumb[2] in TRYON_TYPES


def images(only_tryon=False):
    folder = DATA / "images"
    folder.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(l) for l in OUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    if only_tryon:
        recs = [r for r in recs if tryon_fit(r)]
    todo = [r for r in recs if r.get("images") and not (folder / f"{r['id']}.jpg").exists()]
    print(f"{len(todo)} images to download", flush=True)
    for n, r in enumerate(todo, 1):
        try:
            data = get(r["images"][0] + "?tr=w-900,f-jpg,q-85", binary=True)
            (folder / f"{r['id']}.jpg").write_bytes(data)
        except Exception as e:
            print("image failed", r["id"], str(e)[:100], flush=True)
        if n % 100 == 0:
            print(f"images {n}/{len(todo)}", flush=True)
        time.sleep(DELAY / 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--tryon-only", action="store_true", help="images only for try-on suitable garments")
    a = ap.parse_args()
    if a.images:
        images(a.tryon_only)
    else:
        scrape(a.limit)
    sys.exit(0)
