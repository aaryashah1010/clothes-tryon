"""Create a shutdown-scoped Modal operator outside the upload directory."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from prepare_live import ROOT, V2, replace_one


def prepare_operator(bundle):
    if bundle.parent != ROOT / ".local" or not bundle.name.startswith("live-"):
        raise ValueError("Use an isolated V4 live build")
    home = bundle.parent / ("operator-" + bundle.name)
    ops = home / "modal_ops"
    ops.mkdir(parents=True)
    shutil.copyfile(bundle / "config.py", home / "config.py")
    shutil.copytree(bundle / "profiles", home / "profiles")
    for name in ("modal_manage.py", "cloud_h100.py", "cloud_watch.py", "deadline_local.py"):
        text = (V2 / "modal_ops" / name).read_text(encoding="utf-8")
        text = text.replace("fynd-tryon-v2-b200match-", "fynd-tryon-v4-live-")
        text = text.replace("V2_RUN_ID", "V4_RUN_ID").replace("v2-b200match-cache", "v4-live-cache")
        text = text.replace("V2 b200match", "V4 live").replace("V2 H100", "V4 H100")
        (ops / name).write_text(text, encoding="utf-8")
    manager = ops / "modal_manage.py"
    replace_one(manager, 'if not bundle.is_relative_to((ROOT / "bundle").resolve()):',
                'if bundle != ROOT.parent / ROOT.name.removeprefix("operator-"):')
    replace_one(manager, 'if any(t["name"].startswith("fynd-tryon-v2-") for t in tasks):',
                'if tasks or any(a["name"].startswith("fynd-tryon-v4-live-") for a in apps):')
    replace_one(manager, "Another V2 run exists", "A running container or V4 deployment exists")
    replace_one(manager, "    configure(args)", '''    if args.action == "start" and (args.profile != "baseline" or args.compile_mode != "default"):
        ap.error("V4 requires baseline and default compile mode")
    configure(args)''')
    replace_one(manager, '    for rel, expected in build["sha256"].items():',
                '''    files = list(bundle.rglob("*"))
    if any(p.is_symlink() for p in files) or {p.relative_to(bundle).as_posix() for p in files if p.is_file()} != set(build["sha256"]):
        raise RuntimeError("Upload directory changed; rebuild V4")
    for rel, expected in build["sha256"].items():''')
    gpu = ops / "cloud_h100.py"
    replace_one(gpu, '.env({"PYTHONUNBUFFERED": "1"})',
                '''.pip_install("onnxruntime-gpu==1.23.2", "cupy-cuda12x==13.6.0")
        .env({"PYTHONUNBUFFERED": "1", "V4_TRACKER": "opencv"})''')
    # Modal web functions reject even retries=0. The single-attempt lease
    # prevents a second GPU startup. Validate decorators before arming the watch.
    replace_one(manager, '        deploy("cloud_watch.py")', '''        subprocess.run([sys.executable, "-B", "-c", "import cloud_h100, cloud_watch"],
                       cwd=MODAL_DIR, env=env, check=True, timeout=60)
        deploy("cloud_watch.py")''')
    for file in ops.glob("*.py"):
        compile(file.read_text(encoding="utf-8"), str(file), "exec")
    files = [p for p in bundle.rglob("*") if p.is_file()]
    for p in files:
        if (p.is_symlink() or any(part.startswith(".") or part in {"people", "bench_fixtures", "__pycache__"}
                                  for part in p.relative_to(bundle).parts)
                or p.suffix.lower() in {".mp4", ".env", ".pem", ".zip", ".pyc"}):
            raise ValueError("Unexpected private or generated file in V4 build")
    hashes = {p.relative_to(bundle).as_posix(): sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = json.dumps({"sha256": hashes}, indent=2)
    with (bundle / "manifest.json").open("x", encoding="utf-8") as out:
        out.write(manifest)
    hashes["manifest.json"] = sha256((bundle / "manifest.json").read_bytes()).hexdigest()
    sources = {p.relative_to(home).as_posix(): sha256(p.read_bytes()).hexdigest()
               for p in home.rglob("*") if p.is_file()}
    (home / "BUILD.json").write_text(json.dumps(
        dict(bundle=str(bundle), source_sha256=sources, sha256=hashes), indent=2))
    return manager


if __name__ == "__main__":
    print("Local operator only:", prepare_operator(Path(sys.argv[1]).resolve()))
