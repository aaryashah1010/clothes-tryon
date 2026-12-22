"""Turn TechnoSport model photos into flat garment pictures with our existing OpenAI preparation step.

Uses cloud_modal/prep_core.py unchanged for the vision call (what garment is it) and the same
flat-garment prompt for the image-edit call, with quality fixed to a chosen level to control cost.
PAID. Always run with an explicit --limit. Resumable: finished products are skipped.

  python extract_garments.py --limit 12 --pilot      # balanced sample across garment types
  python extract_garments.py --limit 100             # next 100 try-on-suitable products
  python extract_garments.py --dry-run --limit 12    # list what would be sent, no network

Only the product photo is sent to OpenAI (a model wearing the garment, from the client's own
catalogue). The API key is read from tools/.env and is never printed or saved.
Output (gitignored): data/flat/<id>.png, data/flat/<id>.json (garment info + token usage).
"""
import argparse
import base64
import collections
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "cloud_modal"))
import prep_core  # noqa: E402

DATA = ROOT / "data"
FLAT = DATA / "flat"
QUALITY = "medium"
TYPES = ("t-shirts", "jackets", "sweatshirts", "shirts", "tank tops")


def key():
    env = ROOT.parents[1] / "tools" / ".env"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY="):
            value = line.split("=", 1)[1].strip()
            if value:
                return value
    raise SystemExit("No OPENAI_API_KEY in tools/.env")


def suitable():
    out = []
    for line in (DATA / "products.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        crumb = [str(c).lower() for c in r.get("breadcrumb", [])]
        if len(crumb) > 2 and crumb[1] in ("men", "women") and crumb[2] in TYPES and (DATA / "images" / f"{r['id']}.jpg").exists():
            r["_kind"] = (crumb[1], crumb[2])
            out.append(r)
    return out


def pilot_sample(recs, n):
    """Round-robin over (section, type) so the pilot covers every garment type."""
    groups = collections.defaultdict(list)
    for r in recs:
        groups[r["_kind"]].append(r)
    order, picked = sorted(groups), []
    while len(picked) < n and any(groups.values()):
        for k in order:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop(0))
    return picked


def flatten(photo, api_key, info):
    what = f"the {info['name'].lower()}" + (
        " (not the trousers or separate accessories; retain its own belt)" if info["kind"] == "top"
        else " (only the trousers/skirt, not the top)")
    prompt = prep_core.FLAT_PROMPT.format(what=what) + " " + prep_core.FLAT_FRONT_PROMPTS.get(
        info["front_state"], prep_core.FLAT_FRONT_PROMPTS["unknown"])
    body, boundary = prep_core._multipart(
        {"model": prep_core.IMAGE_MODEL, "prompt": prompt, "size": "1024x1024", "n": "1", "quality": QUALITY}, photo)
    res = prep_core._post(prep_core.EDIT_URL, api_key, body, f"multipart/form-data; boundary={boundary}", 300)
    return base64.b64decode(res["data"][0]["b64_json"]), res.get("usage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, required=True, help="maximum products to send (hard cap)")
    ap.add_argument("--pilot", action="store_true", help="balanced sample across garment types")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    FLAT.mkdir(parents=True, exist_ok=True)
    recs = suitable()
    todo = [r for r in (pilot_sample(recs, len(recs)) if a.pilot else recs) if not (FLAT / f"{r['id']}.png").exists()]
    todo = todo[:a.limit]
    print(f"{len(todo)} products selected (cap {a.limit}), quality={QUALITY}", flush=True)
    if a.dry_run:
        for r in todo:
            print(" ", r["id"], r["_kind"], r["name"][:60])
        return
    api_key, errors = key(), 0
    for n, r in enumerate(todo, 1):
        photo = (DATA / "images" / f"{r['id']}.jpg").read_bytes()
        try:
            info = prep_core.describe(photo, api_key)
            if not info["wearable"]:
                (FLAT / f"{r['id']}.json").write_text(json.dumps({"id": r["id"], "skipped": "not wearable", "info": info}))
                print(n, r["id"], "skipped (not wearable)", flush=True)
                continue
            png, usage = flatten(photo, api_key, info)
            (FLAT / f"{r['id']}.png").write_bytes(png)
            (FLAT / f"{r['id']}.json").write_text(json.dumps({"id": r["id"], "info": info, "usage": usage}))
            print(n, r["id"], info["name"], "ok", flush=True)
            errors = 0
        except Exception as e:  # stop early rather than keep paying for failures
            errors += 1
            print(n, r["id"], "FAILED:", str(e)[:120], flush=True)
            if errors >= 3:
                raise SystemExit("3 failures in a row - stopping")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
