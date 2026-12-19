"""Build private smoke-test inputs from existing repo photos. No network/GPU.

Calibration uses three outdoor source photos with three documented crop views
each. Evaluation uses the three separate studio source photos. This small set
is for functional testing; it is not evidence of general garment quality.
"""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def prepare_camera_frame(source, size):
    """Keep the whole garment/person visible when a portrait photo becomes wide."""
    from PIL import Image, ImageOps
    return ImageOps.pad(source, size, method=Image.Resampling.LANCZOS,
                        color=(128, 128, 128), centering=(0.5, 0.5))


def main():
    from PIL import Image, ImageOps
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "artifacts" / "smoke-inputs.zip")
    target = parser.parse_args().output.resolve()
    if target.exists():
        raise FileExistsError("Private input bundle already exists; preserve it for reproducibility")
    calibration = [ROOT / "people" / "cropped" / name for name in (
        "person1_plaid_shirt.png", "person2_black_shirt_headdown.png", "person3_sitting.png")]
    evaluation = [ROOT / "people" / "cropped" / f"img{i}.png" for i in (1, 2, 3)]
    config = json.loads((HERE / "experiment.json").read_text(encoding="utf-8"))
    config.update(mode="baseline", maps_path=None)
    manifest = {"purpose": "functional smoke test; not live FPS or temporal quality validation",
                "calibration_sources": [], "evaluation_sources": [],
                "augmentation": "Three top-aligned crop views per outdoor source: 0, 4 and 8 percent inset. Nine views, only three independent source photos.",
                "garment_id": "m-polo-stripe", "calibration_views": 9, "evaluation_views": 3,
                "normalization": "Aspect-preserving fit with neutral-gray padding; never crop portrait photos to a face-only wide strip."}
    entries = {}
    for group, paths in (("calibration", calibration), ("evaluation", evaluation)):
        for index, path in enumerate(paths):
            manifest[f"{group}_sources"].append({"file": path.relative_to(ROOT).as_posix(),
                                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
            with Image.open(path) as source:
                source = ImageOps.exif_transpose(source).convert("RGB")
                insets = (0.0, 0.04, 0.08) if group == "calibration" else (0.0,)
                for view, inset in enumerate(insets):
                    w, h = source.size
                    cropped = source.crop((int(w * inset), int(h * inset), int(w * (1 - inset)), h))
                    frame = prepare_camera_frame(cropped, (config["width"], config["height"]))
                    buffer = io.BytesIO()
                    frame.save(buffer, format="PNG")
                    entries[f"{group}/{index}-{view}.png"] = buffer.getvalue()
    garment = ROOT / "site/public/garments/m-polo-stripe.png"
    entries["garment.png"] = garment.read_bytes()
    manifest["garment_sha256"] = hashlib.sha256(entries["garment.png"]).hexdigest()
    # Existing tops instruction plus pattern constraint, without changing site prompts.
    prompt = ("Replace all upper-body clothing, collar, sleeves and every print, logo or text on the original shirt "
              "with ONLY the reference garment and its design. Keep face, pose and background unchanged. "
              "Match the reference garment's pattern, stripe/check count, size and placement.")
    entries["prompt.txt"] = prompt.encode("utf-8")
    entries["experiment.json"] = (json.dumps(config, indent=2) + "\n").encode()
    entries["manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    print(json.dumps({"bundle": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
                      "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
