"""Free local bookkeeping. No torch/Modal imports, model loading or GPU calls."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import FLUXRT_REVISION
from .config import ExperimentConfig, TokenPlan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SOURCE_FILES = (
    "src/fluxrt/stream_processor/transformer_flux2.py",
    "src/fluxrt/stream_processor/pipeline.py",
    "src/fluxrt/stream_processor/model_inference_subprocess.py",
    "src/fluxrt/stream_processor/stream_processor.py",
    "src/fluxrt/stream_processor/flux_tiny_vae.py",
)
BASELINE_FILES = (
    "server/live_server.py", "server/tryon_server.py", "cloud_modal/modal_app.py",
    "cloud_modal/launch_live.py", "tools/start_b200_session.py", "tools/warm_b200_session.py",
    "site/src/livegpu.ts", "site/src/share.ts", "site/src/garments.json", "site/share.html",
    "site/src/core/prompts.ts", "site/src/core/garmentRules.ts", "site/src/core/prepare.ts",
    "site/package.json", "site/package-lock.json",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(path):
    """Git checks out CRLF on this Windows PC and LF in the Linux container."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_source(source):
    source = Path(source).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != FLUXRT_REVISION:
        raise ValueError(f"FluxRT revision mismatch: {revision}")
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError("Experiment requires an unmodified pinned FluxRT checkout")
    lock_path = HERE / "source-lock.json"
    actual = {name: source_digest(source / name) for name in SOURCE_FILES}
    if lock_path.is_file():
        expected = json.loads(lock_path.read_text(encoding="utf-8"))
        if expected["files"] != actual:
            raise ValueError("Pinned FluxRT source hashes do not match source-lock.json")
    return {"revision": revision, "files": actual}


def snapshot():
    lock = HERE / "baseline-lock.json"
    if lock.exists():
        raise FileExistsError("baseline-lock.json already exists; preserve the original baseline")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    destination = HERE / "artifacts" / f"baseline-{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        "created_utc": stamp,
        "purpose": "Local pre-experiment baseline, including current uncommitted runtime/UI edits. No credentials.",
        "files": {},
        "settings": {"gpu": "B200", "region": "ap-south", "steps": 2,
                     "laptop": [768, 432], "phone": [432, 768], "tiny_vae": True,
                     "interp": 2, "jpeg_quality": 92, "send_fps": 20,
                     "reference": [512, 512], "spatial_cache": False},
        "deployment_note": "Settings record the last requested demo configuration, not a claim that every source default equals it. Last confirmed GPUs stopped; no remote state queried.",
    }
    paths = [ROOT / name for name in BASELINE_FILES]
    for directory in (ROOT / "site" / "src", ROOT / "site" / "public" / "garments"):
        paths.extend(p for p in directory.rglob("*") if p.is_file())
    # Copy only the actual share page, bundles and public assets, excluding private local HTML.
    built = ROOT / "site" / "dist-share"
    paths.extend(p for p in built.rglob("*") if p.is_file()
                 and not any(part.startswith(".") for part in p.relative_to(built).parts)
                 and (p.suffix != ".html" or p.relative_to(built).as_posix() == "share.html"))
    for path in sorted(set(paths)):
        if not path.is_file():
            raise FileNotFoundError(f"Baseline file missing: {path}")
        relative = path.relative_to(ROOT)
        if path.name.startswith(".env"):
            raise ValueError("Refusing to snapshot credentials")
        target = destination / "files" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest["files"][relative.as_posix()] = digest(path)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    public = {**manifest, "local_snapshot": str(destination.relative_to(HERE)).replace("\\", "/")}
    public["purpose"] = "Pre-experiment baseline hashes. Backup files are local and ignored; commit experiment source separately."
    lock.write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(manifest['files'])} files to {destination}")


def baseline_status():
    manifest = json.loads((HERE / "baseline-lock.json").read_text(encoding="utf-8"))
    changed = [name for name, sha in manifest["files"].items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != sha]
    backup = HERE / manifest["local_snapshot"]
    backup_changed = [name for name, sha in manifest["files"].items()
                      if not (backup / "files" / name).is_file()
                      or digest(backup / "files" / name) != sha]
    print(json.dumps({"baseline_files": len(manifest["files"]), "changed": changed,
                      "local_backup_exists": backup.is_dir(),
                      "backup_changed_or_missing": backup_changed}, indent=2))
    if changed or backup_changed:
        raise SystemExit(1)


def report_summary(path):
    """Read a saved run directory's report.json/summary.json and distil it.

    Pure local: no torch, no Modal, no provider SDK, no file writes. Intended
    for operators reviewing a finished trial before deciding what to do next.
    """
    path = Path(path).resolve()
    candidates = [path / "summary.json", path / "report.json"]
    if path.is_file():
        candidates = [path]
    chosen = next((p for p in candidates if p.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(f"No report.json or summary.json under {path}")
    data = json.loads(chosen.read_text(encoding="utf-8"))
    out = {
        "source": chosen.name,
        "status": data.get("status"),
        "gpu_allocated": data.get("gpu_allocated"),
        "gpu_identity_ok": data.get("gpu_identity_ok"),
        "gpu_requested": data.get("gpu_requested") or data.get("requested_gpus"),
        "actual_gpu": data.get("actual_gpu") or data.get("gpu"),
        "total_memory_gib": data.get("total_memory_gib") or data.get("gpu_memory_gib"),
        "phases_completed": data.get("phases_completed"),
        "error_type": data.get("error_type"),
        "error_class": data.get("error_class"),
        "likely_window": data.get("likely_window"),
        "native_baseline_parity_validated": data.get("native_baseline_parity_validated"),
        "production_compiled_speedup_validated": data.get("production_compiled_speedup_validated"),
    }
    # Strip Nones for readability.
    return {k: v for k, v in out.items() if v is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "baseline-status", "inspect",
                                           "lock-source", "syntax", "report"))
    parser.add_argument("--config", type=Path, default=HERE / "experiment.json")
    parser.add_argument("--source", type=Path, default=HERE / "upstream" / "FluxRT")
    parser.add_argument("--path", type=Path,
                        help="Result directory or report.json file (for 'report').")
    args = parser.parse_args()
    if args.action == "snapshot":
        snapshot()
    elif args.action == "baseline-status":
        baseline_status()
    elif args.action == "syntax":
        paths = sorted(p for p in HERE.glob("*.py"))
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        print(f"Parsed {len(paths)} Python files; no inference or tests run.")
    elif args.action == "report":
        if not args.path:
            parser.error("--path PATH is required for the report action")
        print(json.dumps(report_summary(args.path), indent=2))
    else:
        source = check_source(args.source)
        if args.action == "lock-source":
            path = HERE / "source-lock.json"
            if path.exists():
                raise FileExistsError("Preserve the existing source lock")
            path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
            print("Pinned source hashes saved.")
        else:
            config = ExperimentConfig.read(args.config)
            print(json.dumps({"source": source, "config_fingerprint": config.fingerprint(),
                              "mode": config.mode, "budget": TokenPlan(config).report(),
                              "gpu_requested": False}, indent=2))


if __name__ == "__main__":
    main()
