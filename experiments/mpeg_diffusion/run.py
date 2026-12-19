"""Offline calibration/render entry point. These commands USE an existing GPU.

No provider SDK, deployments, API keys, live endpoints or model downloads.
Run manage inspect/syntax for free local engineering checks instead.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .config import ExperimentConfig
from .manage import HERE, check_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("parity", "calibrate", "compare"))
    parser.add_argument("--config", type=Path, default=HERE / "experiment.json")
    parser.add_argument("--source", type=Path, default=HERE / "upstream" / "FluxRT")
    parser.add_argument("--models", type=Path, required=True, help="Parent containing cached FLUX.2-klein-4B and taef2")
    parser.add_argument("--frames", type=Path, required=True, help="Private camera-frame directory (jpg/png); calibration and evaluation must use different folders")
    parser.add_argument("--garment", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory; never overwrites a run")
    parser.add_argument("--maps", type=Path, help="FLUX maps from an earlier calibration")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--cells", type=int, default=64, help="Calibration parent cells per frame/step")
    parser.add_argument("--ridge", type=float, default=0.01)
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        parser.error("GPU runtime requires Python 3.12+ to match FluxRT (manage.py stays dependency-free)")
    if not 1 <= args.limit <= 120 or not 32 <= args.cells <= 256:
        parser.error("limit must be 1..120; cells must be 32..256")
    if not args.frames.is_dir():
        parser.error("frames must be a directory")
    files = sorted(p for p in args.frames.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))[:args.limit]
    if not files:
        parser.error("No jpg/png camera frames found")
    if args.action == "calibrate" and len(files) < 8:
        parser.error("Use at least eight varied calibration frames; keep separate frames for evaluation")
    if not args.garment.is_file() or not args.prompt_file.is_file():
        parser.error("garment and prompt-file must exist")
    if args.output.exists():
        parser.error("output already exists; choose a new directory")
    source = check_source(args.source)
    config = ExperimentConfig.read(args.config)
    maps = args.maps.resolve() if args.maps else None
    if args.action == "compare":
        if maps is None:
            parser.error("compare requires --maps from a completed FLUX calibration")
        replace(config, mode="mixed", maps_path=str(maps)).require_maps()
    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    if not prompt or len(prompt) > 600:
        parser.error("Use the existing try-on prompt, 1..600 characters")
    sys.path.insert(0, str(args.source.resolve() / "src"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from PIL import Image, ImageOps
    from .engine import MixedResolutionPipeline
    from .loading import load_pipeline
    from .maps import RidgeMaps

    args.output.mkdir(parents=True, exist_ok=False)
    report_path = args.output / "report.json"
    report = {
        "status": "loading", "created_utc": datetime.now(timezone.utc).isoformat(),
        "action": args.action, "config": config.calibration_identity(), "source": source,
        "frame_hashes": [hashlib.sha256(path.read_bytes()).hexdigest() for path in files],
        "garment_sha256": hashlib.sha256(args.garment.read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        # Record the GPU identity as soon as we can observe it, so a later
        # crash still leaves evidence of which device the run actually used.
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "gpu_memory_gib": (
            torch.cuda.get_device_properties(0).total_memory // 1024**3
            if torch.cuda.is_available() else None
        ),
        "measurements": [], "native_baseline_parity_validated": False,
        "production_compiled_speedup_validated": False,
        # Explicit label so a report consumer cannot read "loading" as a
        # success signal.
        "cpu_preflight_only": False,
    }

    def save():
        report_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    save()
    try:
        base = load_pipeline(args.models, config)
        baseline = MixedResolutionPipeline(base, replace(config, mode="baseline", maps_path=None))
        text, _ = baseline.encode_prompt(prompt=prompt, device=base._execution_device,
                                     num_images_per_prompt=1, max_sequence_length=512,
                                     text_encoder_out_layers=(9, 18, 27))
        report["packages"] = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers", "safetensors", "accelerate")}
        # Refresh GPU name from the loaded pipeline's execution device for
        # multi-device safety; it should match the earlier record.
        report["gpu"] = torch.cuda.get_device_name()
        report["budget"] = baseline.plan.report(text.shape[1])
        report["status"] = "running"
        save()
        with Image.open(args.garment) as source_image:
            garment = ImageOps.exif_transpose(source_image).convert("RGBA")
            canvas = Image.new("RGBA", garment.size, "white")
            garment = Image.alpha_composite(canvas, garment).convert("RGB")
            garment = garment.resize((config.reference_width, config.reference_height), Image.Resampling.LANCZOS)

        def images(path):
            with Image.open(path) as source_image:
                camera = ImageOps.exif_transpose(source_image).convert("RGB")
                camera = ImageOps.fit(camera, (config.width, config.height), method=Image.Resampling.LANCZOS)
            return [camera, garment]

        if args.action == "parity":
            import numpy as np
            report["parity_thresholds"] = {"max_abs": 1 / 255, "mean_abs": 0.0001}
            for index, path in enumerate(files):
                pair = images(path)
                def arguments():
                    return dict(prompt_embeds=text, image=pair, height=config.height, width=config.width,
                                guidance_scale=1.0, num_inference_steps=config.steps, num_images_per_prompt=1,
                                generator=torch.Generator(device="cuda").manual_seed(config.seed), output_type="np")
                with torch.no_grad():
                    native = base(**arguments()).images[0]
                    adapted = baseline(**arguments()).images[0]
                difference = np.abs(native.astype(np.float32) - adapted.astype(np.float32))
                metrics = {"frame": index, "max_abs": float(difference.max()),
                           "mean_abs": float(difference.mean())}
                metrics["passed"] = (metrics["max_abs"] <= 1 / 255 and metrics["mean_abs"] <= 0.0001)
                report["measurements"].append(metrics)
                for label, array in (("native", native), ("eager-baseline", adapted)):
                    Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)).save(args.output / f"{index:03d}-{label}.png")
                save()
            report["native_baseline_parity_validated"] = all(m["passed"] for m in report["measurements"])
            if not report["native_baseline_parity_validated"]:
                raise ValueError("Native baseline parity failed; do not calibrate or interpret speed comparisons")
        elif args.action == "calibrate":
            fitter = RidgeMaps(config, base, ridge=args.ridge)
            for index, path in enumerate(files):
                baseline.calibrate_frame(images(path), text, fitter, seed=config.seed + index, cells=args.cells)
                report["completed_frames"] = index + 1
                save()
                print(f"Calibration frame {index + 1}/{len(files)}", flush=True)
            metadata = fitter.save(args.output / "maps.safetensors", frame_count=len(files))
            # Dataset identities let compare reject exact calibration/evaluation reuse.
            report["maps_metadata"] = metadata
        else:
            calibration_report = maps.parent / "report.json"
            if not calibration_report.is_file():
                raise ValueError("Keep the calibration report.json next to maps.safetensors")
            calibration = json.loads(calibration_report.read_text(encoding="utf-8"))
            if calibration.get("action") != "calibrate" or calibration.get("status") != "complete":
                raise ValueError("Calibration run is not complete")
            if calibration.get("maps_sha256") != hashlib.sha256(maps.read_bytes()).hexdigest():
                raise ValueError("Maps do not match the calibration report")
            if set(report["frame_hashes"]) & set(calibration.get("frame_hashes", [])):
                raise ValueError("Evaluation includes calibration frames; select a separate evaluation folder")
            mixed = MixedResolutionPipeline(base, replace(config, mode="mixed", maps_path=str(maps)))
            report["maps_sha256"] = hashlib.sha256(maps.read_bytes()).hexdigest()
            report["measurement_note"] = "Eager core pipeline only, no RIFE/JPEG/network/pose. Synchronised wall time includes preprocessing, reference VAE encoding, denoising, upscaler round trips, final decode and CPU transfer. Neither cold load nor first-use warmup is included. Compare to compiled native FluxRT separately before making deployment claims."

            def render(engine, pair):
                return engine(prompt_embeds=text, image=pair, height=config.height, width=config.width,
                              num_inference_steps=config.steps, guidance_scale=1.0,
                              generator=torch.Generator(device="cuda").manual_seed(config.seed), output_type="pil")

            # Explicitly label warmup; it is real GPU work and belongs in the paid window.
            for engine in (baseline, mixed):
                render(engine, images(files[0]))
            for index, path in enumerate(files):
                pair = images(path)
                order = (("baseline", baseline), ("mixed", mixed))
                if index % 2:
                    order = order[::-1]
                for label, engine in order:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    output = render(engine, pair)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    report["measurements"].append({
                        "frame": index, "mode": label, "pipeline_ms": elapsed * 1000,
                        "genuine_generated_fps": 1 / elapsed,
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                    })
                    output.images[0].save(args.output / f"{index:03d}-{label}.png")
                    save()
                print(f"Comparison frame {index + 1}/{len(files)}", flush=True)
            report["memory_note"] = "Both modes share one resident base model; fitted maps remain resident during both timings. These peaks do not estimate separate production processes."
        report["status"] = "complete"
        if args.action == "calibrate":
            report["maps_sha256"] = hashlib.sha256((args.output / "maps.safetensors").read_bytes()).hexdigest()
        save()
    except BaseException as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        # Preserve the fully qualified class name so a report reader can tell
        # a controller TimeoutError from a model crash without rewrapping.
        report["error_class"] = type(exc).__module__ + "." + type(exc).__name__
        save()
        raise


if __name__ == "__main__":
    main()
