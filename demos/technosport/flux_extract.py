"""Flat garment pictures from TechnoSport model photos, with our own FLUX.2-klein-4B in edit mode.

The model photo is the reference image; the prompt asks for only that garment, laid flat on plain grey.
No third-party AI API: runs on ONE Modal GPU (max_containers=1) against the model volume we already host.
PAID (GPU time). Several candidates (seeds) per garment are saved; picking the best is done locally
afterwards by select_flat.py, which is free and repeatable.

  modal run demos/technosport/flux_extract.py --dry-run              # list what would run, no GPU
  modal run demos/technosport/flux_extract.py --budget-min 120       # everything suitable, 3 seeds each

Input : data/products.jsonl + data/images/<id>.jpg   (private client data, gitignored)
Output: data/flat_flux2/<id>_s<seed>.jpg (1024x1024), data/flat_flux2/run_report.json
Resumable: products whose candidates already exist are skipped. Stops by itself when the time budget is
reached or the run finishes; the app then ends and the GPU is released.
Env   : MODAL_PROFILE selects the workspace.
"""
import io
import json
import pathlib
import re
import time

import modal

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "flat_flux2"
MODEL = "/models/FLUX.2-klein-4B"
SEEDS = (52, 7, 123)
CHUNK = 12
TOPS = ("t-shirts", "jackets", "sweatshirts", "shirts", "tank tops")
BOTTOMS = ("trackpants", "joggers", "cargo joggers", "cargo trackpants", "trousers", "pants", "shorts", "cargo shorts")

app = modal.App("fynd-tryon-ts-extract")
models = modal.Volume.from_name("fynd-tryon-models")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .apt_install("git")
    .pip_install("git+https://github.com/huggingface/diffusers.git")
    .pip_install("transformers", "accelerate", "sentencepiece", "protobuf", "safetensors", "pillow")
)

TOP_PROMPT = (
    "Show only {what} from this photo as a clean product picture: laid flat, front view, centred, filling most of the "
    "frame, on a plain light grey background. Remove the person, body, hands, hair, other clothes and the original "
    "background. Keep the exact colour, fabric texture, pattern, colour blocking, collar, zip length, seams, print, "
    "logo and lettering exactly as in the photo. Do not invent any text, logo, pocket, button or zip that is not "
    "visible in the photo. No shadow, no mannequin, no hanger."
)
BOTTOM_PROMPT = (
    "Show only {what} from this photo as a clean product picture: laid flat, front view, waistband at the top, both "
    "legs straight and fully visible, centred, on a plain light grey background. Remove the person, body, shoes, "
    "other clothes and the original background. Keep the exact colour, fabric texture, pattern, stripes, pockets, "
    "cuffs and drawstring exactly as in the photo. Do not invent any text, logo or pocket that is not visible in "
    "the photo. No shadow, no mannequin, no hanger."
)


def describe(rec):
    """e.g. 'black solid slim fit hooded jacket' from the catalogue name, colour and pattern fields."""
    name = re.sub(r"\s+with\s+.*$", "", rec["name"], flags=re.I)
    name = re.sub(r"^(men|women|kids|boys|girls)\s+", "", name, flags=re.I).strip()
    color = str(rec.get("color") or "").strip()
    text = f"{color} {name}".strip().lower()
    pattern = (rec.get("attributes") or {}).get("Pattern")
    if pattern and str(pattern).lower() not in ("solid", "none") and str(pattern).lower() not in text:
        text += f" ({str(pattern).lower()} pattern)"
    return "the " + text


@app.cls(image=image, gpu="L40S", volumes={"/models": models}, timeout=1200, max_containers=1, scaledown_window=300)
class Extractor:
    @modal.enter()
    def load(self):
        import torch
        from diffusers import Flux2KleinPipeline

        t0 = time.time()
        self.pipe = Flux2KleinPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to("cuda")
        self.load_s = round(time.time() - t0, 1)

    @modal.method()
    def run(self, items: list[tuple[str, bytes, str, str]], seeds: tuple[int, ...]) -> dict:
        import torch
        from PIL import Image

        out, seconds = {}, {}
        for pid, jpg, what, kind in items:
            photo = Image.open(io.BytesIO(jpg)).convert("RGB")
            prompt = (BOTTOM_PROMPT if kind == "bottom" else TOP_PROMPT).format(what=what)
            for seed in seeds:
                t1 = time.time()
                im = self.pipe(image=[photo], prompt=prompt, height=1024, width=1024, guidance_scale=1.0,
                               num_inference_steps=4, generator=torch.Generator(device="cuda").manual_seed(seed)).images[0]
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=92)
                out[f"{pid}_s{seed}"] = buf.getvalue()
                seconds[f"{pid}_s{seed}"] = round(time.time() - t1, 2)
        return {"jpg": out, "seconds": seconds, "model_load_s": self.load_s}


def select():
    recs = []
    for line in (DATA / "products.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        crumb = [str(c).lower() for c in r.get("breadcrumb", [])]
        if len(crumb) < 3 or crumb[1] not in ("men", "women") or not (DATA / "images" / f"{r['id']}.jpg").exists():
            continue
        kind = "top" if crumb[2] in TOPS else "bottom" if crumb[2] in BOTTOMS else None
        if kind and not all((OUT / f"{r['id']}_s{s}.jpg").exists() for s in SEEDS):
            r["_kind"] = kind
            recs.append(r)
    return recs


@app.local_entrypoint()
def main(budget_min: float = 120, dry_run: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    todo = select()
    n_top = sum(r["_kind"] == "top" for r in todo)
    print(f"{len(todo)} products ({n_top} tops, {len(todo) - n_top} bottoms), {len(SEEDS)} seeds each, budget {budget_min} min")
    if dry_run:
        for r in todo[:12]:
            print(" ", r["id"], r["_kind"], describe(r))
        return
    start, done, secs, load_s = time.time(), 0, [], None
    extractor = Extractor()
    for i in range(0, len(todo), CHUNK):
        if time.time() - start > budget_min * 60:
            print("time budget reached, stopping; rerun to resume")
            break
        batch = todo[i:i + CHUNK]
        items = [(r["id"], (DATA / "images" / f"{r['id']}.jpg").read_bytes(), describe(r), r["_kind"]) for r in batch]
        result = extractor.run.remote(items, SEEDS)
        for name, data in result["jpg"].items():
            (OUT / f"{name}.jpg").write_bytes(data)
        done += len(batch)
        secs += list(result["seconds"].values())
        load_s = result["model_load_s"]
        print(f"{done}/{len(todo)} products, {round((time.time() - start) / 60, 1)} min elapsed", flush=True)
    report = {"products_done": done, "images": len(secs), "mean_s_per_image": round(sum(secs) / max(1, len(secs)), 2),
              "model_load_s": load_s, "wall_min": round((time.time() - start) / 60, 1), "seeds": SEEDS}
    (OUT / "run_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
