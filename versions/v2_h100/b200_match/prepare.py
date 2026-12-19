"""Offline-only source build and independent transport bundle. No Modal import."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, shutil, subprocess, sys, uuid
from config import ROOT, load_profile

PROJECT = ROOT.parents[2]

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def protected_integrity():
    result = {}
    for version in ("v1_normal_b200", "v2_h100"):
        folder = PROJECT / "versions" / version
        manifest = json.loads((folder / "manifest.json").read_text())
        changed = []
        for relative, expected in manifest["files_sha256"].items():
            target = (folder / relative).resolve()
            if not target.is_relative_to(folder.resolve()):
                raise RuntimeError("Manifest path escapes its version")
            if not target.is_file() or digest(target) != expected:
                changed.append(relative)
        result[version] = {"files": len(manifest["files_sha256"]), "changed_or_missing": changed}
    if any(r["changed_or_missing"] for r in result.values()):
        raise RuntimeError("Protected initial payload differs: " + json.dumps(result))
    return result

def prepare(build=True):
    protected = protected_integrity()
    node = shutil.which("node")
    if build:
        if not node: raise RuntimeError("Node is required for the V2 frontend build")
        subprocess.run([node, str(PROJECT / "site/node_modules/typescript/bin/tsc"),
                        "--noEmit", "-p", str(ROOT / "site/tsconfig.json")], check=True, cwd=PROJECT)
        subprocess.run([node, str(PROJECT / "site/node_modules/vite/bin/vite.js"),
                        "build", "--config", str(ROOT / "site/vite.config.mjs")], check=True, cwd=PROJECT)
    if not (ROOT / "site/dist/share.html").is_file():
        raise RuntimeError("The V2 frontend has not been built")
    bundle = ROOT / "bundle" / uuid.uuid4().hex[:12]
    bundle.mkdir(parents=True)
    for name in ("config.py", "engine.py", "switches.py", "server_h100.py", "stability.py",
                 "launch.py", "bench_b200.py"):
        shutil.copy2(ROOT / name, bundle / name)
    shutil.copytree(ROOT / "profiles", bundle / "profiles")
    shutil.copytree(ROOT / "site/dist", bundle / "site")
    baseline = ROOT.parent / "project"
    for name in ("garments", "models", "mediapipe"):
        shutil.copytree(baseline / "site/dist-share" / name, bundle / "site" / name)
    experiments = bundle / "v2_baseline/experiments"
    experiments.mkdir(parents=True)
    (experiments / "__init__.py").write_text("")
    shutil.copytree(baseline / "experiments/lower_gpu", experiments / "lower_gpu",
        ignore=shutil.ignore_patterns("__pycache__", "test_*", "artifacts", "*.pyc"))
    # The exact fixtures of the frozen B200 reference run (same inputs, same hashes).
    fixtures = bundle / "bench_fixtures"
    (fixtures / "garments").mkdir(parents=True)
    (fixtures / "people").mkdir(parents=True)
    for garment in ("tee-doodle-yellow.png", "blazer-sage.png"):
        shutil.copy2(baseline / "site/dist-share/garments" / garment, fixtures / "garments" / garment)
    for person in ("img1.png", "person1_plaid_shirt.png"):
        source = PROJECT / "people/cropped" / person
        if not source.is_file():
            raise RuntimeError(f"Missing private bench fixture (local only, never committed): {source}")
        shutil.copy2(source, fixtures / "people" / person)
    hashes = {str(p.relative_to(bundle)).replace("\\", "/"): digest(p)
              for p in bundle.rglob("*") if p.is_file()}
    source_paths = list(ROOT.glob("*.py")) + list((ROOT / "profiles").glob("*.json")) + [ROOT / "site/share.html", ROOT / "site/vite.config.mjs", ROOT / "site/tsconfig.json"] + [p for p in (ROOT / "site/src").rglob("*") if p.is_file()]
    source_hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in source_paths}
    record = {"source_sha256": source_hashes, "created_utc": datetime.now(timezone.utc).isoformat(), "bundle": str(bundle),
        "protected_payloads": protected, "sha256": hashes,
        "tests_run": False, "gpu_started": False, "cloud_calls": False}
    (bundle / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    (ROOT / "BUILD.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"bundle": str(bundle), "files": len(hashes), "protected_payloads": protected,
                      "gpu_started": False, "tests_run": False}, indent=2))
    return bundle

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-build", action="store_true", help="Bundle the existing V2 dist without rebuilding")
    prepare(build=not ap.parse_args().reuse_build)
