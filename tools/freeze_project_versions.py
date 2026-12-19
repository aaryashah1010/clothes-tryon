"""Create independent local version folders from recorded source bundles.

Standard library only. This script never imports a runtime, installs packages,
contacts Modal, deploys, starts a GPU, or copies credentials/model checkpoints.
Existing version directories are never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "versions"
H100_RUN = ROOT.parent / ".local_runs/full-lower-gpu-f4ee6c6c1b4a402ea7d6bfbc824c669e"
NORMAL_SETUP = ROOT / "benchmarks/gamingsamarth-setup"
REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
VERSION_IDS = ("v1_normal_b200", "v2_h100", "v3_weight_space")
TEXT_SUFFIXES = {".py", ".js", ".ts", ".json", ".html", ".css", ".md", ".txt", ".toml", ".yaml", ".yml"}
MODEL_SUFFIXES = {".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".bin"}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def normalized(relative: str) -> str:
    result = relative.replace("\\", "/")
    path = Path(result)
    if path.is_absolute() or ".." in path.parts or ":" in result:
        raise ValueError("Unsafe relative snapshot path")
    return path.as_posix()


def source_file(base: Path, relative: str) -> Path:
    path = base / normalized(relative)
    if path.is_symlink() or not path.resolve().is_relative_to(base.resolve()):
        raise ValueError("Snapshot source must be an ordinary in-tree file")
    if not path.is_file():
        raise FileNotFoundError("Snapshot file is missing: " + relative)
    return path


def allowed(relative: str) -> bool:
    path = Path(relative)
    if any(part.startswith(".") or part in {"__pycache__", "node_modules", "artifacts"} for part in path.parts):
        return False
    if path.suffix.lower() in MODEL_SUFFIXES | {".log", ".zip", ".pyc", ".mp4", ".webm"}:
        return False
    if path.suffix.lower() == ".html" and path.name != "share.html":
        return False
    if any(word in path.name.lower() for word in ("private_link", "private_access", "session", "phone_qr")):
        return False
    return True


def local_secret_values() -> list[bytes]:
    """Use local values only to reject accidental copies; never serialize them."""
    settings = ROOT / "tools/.env"
    values = []
    if settings.is_file():
        for raw in settings.read_text(encoding="utf-8-sig").splitlines():
            if raw.lstrip().startswith("#") or "=" not in raw:
                continue
            key, value = raw.split("=", 1)
            if any(word in key.upper() for word in ("TOKEN", "SECRET", "API_KEY", "PASSWORD")):
                value = value.strip().strip("\"'")
                if len(value) >= 10:
                    values.append(value.encode("utf-8"))
    return values


def reject_credentials(relative: str, data: bytes, secrets: list[bytes]) -> None:
    if Path(relative).suffix.lower() not in TEXT_SUFFIXES:
        return
    obvious = re.search(rb"(?<![A-Za-z0-9])(?:sk-(?:proj-)?[A-Za-z0-9_-]{24,}|a[ks]-[A-Za-z0-9]{18,})", data)
    if obvious or any(value in data for value in secrets):
        raise ValueError("Credential-like content refused in snapshot file: " + relative)


def recorded_payload(base: Path, plan_path: Path, key: str) -> tuple[dict[str, bytes], dict[str, str]]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    recorded = {normalized(name): sha for name, sha in plan[key].items()}
    payload = {}
    for relative, expected in recorded.items():
        data = source_file(base, relative).read_bytes()
        if digest(data) != expected:
            raise ValueError("Recorded source hash differs: " + relative)
        if allowed(relative):
            payload[relative] = data
    return payload, recorded


def h100_payload() -> tuple[dict[str, bytes], dict[str, str]]:
    base = H100_RUN / "clothes_tryon"
    payload, recorded = recorded_payload(base, H100_RUN / "source-plan.json", "source_sha256")
    extra_files = [
        "cloud_modal/experiment_phone_portal.py",
        "site/public/models/pose_landmarker_lite.task",
        "site/public/garments/tee-doodle-yellow.png",
        "site/public/garments/blazer-sage.png",
        "people/cropped/person1_plaid_shirt.png",
        "people/cropped/img1.png",
    ]
    # Retain the exact frontend shipped by this run and its local experiment docs.
    for directory in ("site/dist-share", "experiments/lower_gpu"):
        extra_files += [p.relative_to(base).as_posix() for p in (base / directory).rglob("*") if p.is_file()]
    for relative in extra_files:
        if allowed(relative):
            payload[relative] = source_file(base, relative).read_bytes()
    return payload, recorded


def legacy_sources() -> dict[str, str]:
    result = {}
    for directory in ("server", "cloud_modal", "experiments", "site/src", "tools"):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".ts", ".json"} and allowed(path.relative_to(ROOT).as_posix()):
                result[path.relative_to(ROOT).as_posix()] = digest(path.read_bytes())
    return result


def verify(version_id: str) -> dict:
    base = DEST / version_id
    manifest_data = (base / "manifest.json").read_bytes()
    manifest = json.loads(manifest_data)
    files = manifest["files_sha256"]
    missing, changed, extra, unsafe_links = [], [], [], []
    for relative, expected in files.items():
        path = base / normalized(relative)
        if not path.is_file():
            missing.append(relative)
        else:
            if path.is_symlink() or path.stat().st_nlink != 1:
                unsafe_links.append(relative)
            if digest(path.read_bytes()) != expected:
                changed.append(relative)
    actual = {p.relative_to(base).as_posix() for p in (base / "project").rglob("*") if p.is_file()}
    extra = sorted(actual - {name for name in files if name.startswith("project/")})
    readonly = all(not (path.stat().st_mode & stat.S_IWRITE) for path in base.rglob("*")
                   if path.is_file()) if version_id == VERSION_IDS[0] else None
    catalog = json.loads((DEST / "catalog.json").read_text(encoding="utf-8"))
    expected_manifest = next(row["manifest_sha256"] for row in catalog["versions"] if row["folder"] == version_id)
    manifest_matches_catalog = digest(manifest_data) == expected_manifest
    return {"version": version_id, "file_count": len(files), "missing": missing,
            "changed": changed, "extra_project_files": extra, "v1_files_readonly": readonly,
            "unsafe_links": unsafe_links, "manifest_matches_catalog": manifest_matches_catalog,
            "matches_snapshot": not (missing or changed or extra or unsafe_links) and manifest_matches_catalog,
            "cloud_requests": 0}


def create() -> None:
    if any((DEST / name).exists() for name in VERSION_IDS):
        raise SystemExit("A version folder already exists. Refusing overwrite; use verify.")
    normal, normal_recorded = recorded_payload(NORMAL_SETUP / "bundle", NORMAL_SETUP / "setup-plan.json", "files_sha256")
    h100, h100_recorded = h100_payload()
    secrets = local_secret_values()
    for payload in (normal, h100):
        for relative, data in payload.items():
            reject_credentials(relative, data, secrets)
    original_hashes = legacy_sources()
    created = datetime.now(timezone.utc).isoformat()
    specs = [
        (VERSION_IDS[0], "V1", "Normal B200 baseline", "frozen", "B200", normal, normal_recorded,
         "benchmarks/gamingsamarth-setup/bundle", None),
        (VERSION_IDS[1], "V2", "H100 offload and prompt cache", "reference", "H100", h100, h100_recorded,
         "../.local_runs/full-lower-gpu-f4ee6c6c1b4a402ea7d6bfbc824c669e/clothes_tryon", None),
        (VERSION_IDS[2], "V3", "Weight space experiments", "not_implemented", None, h100, h100_recorded,
         "versions/v2_h100/project", "v2_h100"),
    ]
    records = []
    for version_id, label, title, status, gpu, payload, recorded, source, parent in specs:
        base = DEST / version_id
        base.mkdir(parents=True)
        marker = base / "INCOMPLETE"
        marker.write_text("Local copy in progress; do not use this folder yet.\n", encoding="utf-8")
        files = {}
        for relative, data in sorted(payload.items()):
            name = "project/" + relative
            target = base / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)  # independent file; no links to the original
            files[name] = digest(data)
        config = {
            "version": label, "folder": version_id, "title": title, "status": status,
            "created_utc": created, "source": source, "parent_version": parent,
            "gpu": gpu, "region": "ap-south", "workspace": "gamingsamarth", "environment": "main",
            "fluxrt_revision": REVISION,
            "model": "black-forest-labs/FLUX.2-klein-4B",
            "weights_changed": False,
            "text_encoder_offload": "gpu_resident" if label == "V1" else "cpu_offload_cached",
            "quality": {"width": 768, "height": 432, "steps": 2, "reference": [512, 512],
                        "tiny_vae": True, "interpolation_exponent": 2, "jpeg_quality": 92,
                        "send_fps": 20, "int8": False, "spatial_cache": False},
            "deployment": {"new_deployment_created": False, "launcher_status": "not_configured",
                           "app_name_prefix_reserved": "fynd-tryon-" + label.lower() + "-",
                           "requires_fresh_cost_approval": True},
            "credentials_included": False, "large_generation_weights_included": False,
            "frontend": "recorded built site, not a reconstructed historical frontend source tree",
            "v3_inherited_h100_code_is_baseline_only": label == "V3",
        }
        (base / "version.json").write_bytes(json_bytes(config))
        files["version.json"] = digest((base / "version.json").read_bytes())
        manifest = {"version": label, "created_utc": created, "source": source,
                    "ordinary_copies_no_symlinks_or_hardlinks": True,
                    "source_recorded_file_count": len(recorded),
                    "source_recorded_sha256": recorded,
                    "files_sha256": files,
                    "total_payload_bytes": sum(len(data) for data in payload.values()),
                    "exclusions": ["credentials", "private links and QR images", "model checkpoints",
                                   "virtual environments", "node_modules", "logs and runtime state", "unrelated cloud apps"],
                    "v1_readonly_files": label == "V1"}
        (base / "manifest.json").write_bytes(json_bytes(manifest))
        marker.unlink()  # one known marker, never a recursive removal
        records.append({"version": label, "folder": version_id, "status": status,
                        "gpu": gpu, "project_files": len(payload),
                        "manifest_sha256": digest((base / "manifest.json").read_bytes())})
    if legacy_sources() != original_hashes:
        raise RuntimeError("An original source file changed during the local copy; inspect before using snapshots.")
    catalog = {"created_utc": created, "layout_revision": 1, "versions": records,
               "legacy_workspace_changed": False, "legacy_source_sha256": original_hashes,
               "credentials_copied": False, "cloud_requests": 0,
               "version_mapping": {"V1": "normal B200", "V2": "H100 optimization", "V3": "weight-space experiment"}}
    (DEST / "catalog.json").write_bytes(json_bytes(catalog))
    # Windows read-only attributes are a guardrail; the hash manifest detects edits.
    frozen = DEST / VERSION_IDS[0]
    for path in frozen.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)
    for version_id in VERSION_IDS:
        report = verify(version_id)
        if not report["matches_snapshot"]:
            raise RuntimeError("Snapshot copy did not verify: " + version_id)
        print(json.dumps(report))
    print("Created three independent local version folders. No runtime or cloud operation executed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("create", "verify", "list"))
    args = parser.parse_args()
    if args.action == "create":
        create()
    elif args.action == "list":
        value = json.loads((DEST / "catalog.json").read_text(encoding="utf-8"))
        print(json.dumps({"versions": value["versions"], "cloud_requests": 0}, indent=2))
    else:
        reports = [verify(name) for name in VERSION_IDS]
        print(json.dumps(reports, indent=2))
        if any(not row["matches_snapshot"] or row["v1_files_readonly"] is False for row in reports):
            sys.exit(1)


if __name__ == "__main__":
    main()
