"""Generate the V5 Modal operator locally. Does not import Modal or deploy."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from build_live import V2, edit
from stage import ROOT


TEMPLATES = {
    "cloud_watch.py": "bffd200e33721ae1428f31f1956981745945ad00ef66ce2fc412bba470a9b85f",
    "cloud_h100.py": "5b476bf9cd17f199ddf9aa02e6dde99e1f502c79b7274342c7ccb1132d5f7be9",
    "deadline_local.py": "9a7c87118e8a139c27a02c9a3427614d03caadb1f70ec185b8f58db258e4f863",
    "modal_manage.py": "91f57cb775ee6bda3770d18536d46753ce7d2dbcad2e3d0ec91e169cdd97f2c8",
}
APP = "fynd-tryon-v5-live-"


def verify(bundle):
    if bundle.parent != ROOT / ".local" or not bundle.name.startswith("worker-"):
        raise ValueError("Expected a V5 worker directory")
    manifest = bundle / "manifest.json"
    files = json.loads(manifest.read_text())
    files["manifest.json"] = sha256(manifest.read_bytes()).hexdigest()
    paths = list(bundle.rglob("*"))
    if any(p.is_symlink() for p in paths) or set(files) != {
            p.relative_to(bundle).as_posix() for p in paths if p.is_file()}:
        raise ValueError("Unexpected upload inventory")
    for rel, digest in files.items():
        path = bundle / rel
        if (not path.resolve().is_relative_to(bundle)
                or any(p.startswith(".") or p in ("people", "bench_fixtures", "__pycache__")
                       for p in Path(rel).parts)
                or path.suffix.lower() in (".mp4", ".env", ".pem", ".zip", ".pyc", ".txt")
                or sha256(path.read_bytes()).hexdigest() != digest):
            raise ValueError("Private or modified worker file")
    if '"v5_quality_first"' not in (bundle / "server_h100.py").read_text(encoding="utf-8"):
        raise ValueError("Not a V5 server")
    return files


def prepare(bundle):
    files = verify(bundle)
    home = bundle.parent / ("operator-" + bundle.name)
    ops = home / "modal_ops"
    ops.mkdir(parents=True)
    shutil.copyfile(bundle / "config.py", home / "config.py")
    shutil.copytree(bundle / "profiles", home / "profiles")
    for name, expected in TEMPLATES.items():
        source = V2 / "modal_ops" / name
        if sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Review changed template {name}")
        text = source.read_text(encoding="utf-8")
        text = text.replace("fynd-tryon-v2-b200match-", APP).replace("V2_", "V5_")
        text = text.replace("/app/v2_b200match", "/app/v5_quality_first")
        text = text.replace("v2-b200match-cache", "v5-quality-cache")
        text = text.replace("V2 ", "V5 ").replace("texel", "ycgqyay")
        (ops / name).write_text(text, encoding="utf-8")
    manager = ops / "modal_manage.py"
    edit(manager, [
        ('"plan", "prepare", "start"', '"plan", "start"'),
        ('    if args.action == "prepare":\n        from prepare import prepare\n        prepare();return\n', ''),
        ('    if args.action == "plan":', '''    if (args.modal_profile, args.workspace) != ("ycgqyay", "ycgqyay"):
        ap.error("V5 comparison is scoped to ycgqyay/main")
    if (args.profile, args.compile_mode, args.fade_default) != ("baseline", "default", "0"):
        ap.error("V5 requires baseline, default compile mode and zero fade")
    if args.action == "plan":'''),
        ('"fade / jpegmin / inflight / pacing via the link, per session"',
         '"Baseline or V5, paced 4x, 768x432, 20 FPS cap"'),
        ('if not bundle.is_relative_to((ROOT / "bundle").resolve()):',
         'if bundle != ROOT.parent / ROOT.name.removeprefix("operator-"):'),
        ('    for rel, expected in build["sha256"].items():', '''    paths = list(bundle.rglob("*"))
    if any(p.is_symlink() for p in paths) or {p.relative_to(bundle).as_posix() for p in paths if p.is_file()} != set(build["sha256"]):
        raise RuntimeError("Upload inventory changed")
    for rel, expected in build["sha256"].items():'''),
        ('if any(t["name"].startswith("fynd-tryon-v2-") for t in tasks):',
         'if tasks or any(a["name"].startswith("fynd-tryon-") for a in apps):'),
        ('        deploy("cloud_watch.py")', '''        subprocess.run([sys.executable, "-B", "-c", "import cloud_h100, cloud_watch"],
                       cwd=MODAL_DIR, env=env, check=True, timeout=60)
        deploy("cloud_watch.py")'''),
        # Keep the independent guard until the main deployment AND its tasks are gone.
        ('        for app in apps:\n            if app["name"] == name:', '''        target = name if any(i["name"] == name for i in apps + tasks) else name + "-watch"
        for app in apps:
            if app["name"] == target:'''),
        ('if not any(t["name"] == name for t in tasks) and not any(a["name"] == name for a in apps):',
         'if not any(i["name"] in (name, name + "-watch") for i in apps + tasks):'),
        ('print("V5 H100 app stopped; zero remaining scoped GPU tasks.")',
         'print("V5 app and guard stopped; workspace containers:", len(tasks))'),
        ('    name = validate_state(state)\n    import modal', '''    name = validate_state(state)
    if state.get("workspace") != "ycgqyay" or state_path.resolve() != PRIVATE / name / "state.json":
        raise ValueError("Invalid V5 shutdown scope")
    import modal'''),
    ])
    edit(ops / "cloud_h100.py", [
        ('"--pose-mode", "on_demand",', '"--scheduler-mode", "paced", "--pose-mode", "on_demand",'),
    ])
    for path in ops.glob("*.py"):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    sources = {p.relative_to(home).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in home.rglob("*") if p.is_file()}
    (home / "BUILD.json").write_text(json.dumps(
        dict(bundle=str(bundle), source_sha256=sources, sha256=files), indent=2))
    return manager


if __name__ == "__main__":
    print("Local operator:", prepare(Path(sys.argv[1]).resolve()))
