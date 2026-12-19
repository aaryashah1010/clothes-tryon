"""Build the on-premise zip from the verified V2 b200_match bundle. Offline; no cloud calls.

Only an explicit allowlist of files is copied (never a directory sweep of the
bundle), and the build FAILS LOUDLY if any forbidden path is requested or
found: bench_fixtures/ (contains real people's photos), any other `people`
folder, bench_b200.py, or compare_b200.py. A previous zip, if present, is kept
as a timestamped backup rather than overwritten.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import time
import zipfile

ONPREM = Path(__file__).resolve().parent
EXPERIMENT = ONPREM.parent / "b200_match"
OUT = ONPREM.parents[3] / "h100_onprem_release"
SECRET = re.compile(rb"rpa_[A-Za-z0-9]{10,}|(?<![A-Za-z])(?:sk|ak|as)-[A-Za-z0-9_-]{20,}|fynd-BhJE|\.modal\.run|proxy\.runpod\.net/share")
FORBIDDEN_NAME = re.compile(r"(^|/)(bench_fixtures|people)(/|$)")
FORBIDDEN_FILES = {"bench_b200.py", "compare_b200.py"}
APP_FILES = ("config.py", "engine.py", "switches.py", "server_h100.py", "stability.py")
BASELINE = ("experiments/__init__.py", *(f"experiments/lower_gpu/{n}.py"
            for n in ("__init__", "config", "offload", "prompt_cache", "runtime")))
TOP = ("DEPLOY.md", "install.sh", "download_models.py", "serve.py", "verify.py", "tryon.env.example",
       "fynd-tryon.service", "nginx.conf.example")


def refuse_forbidden(name):
    if name in FORBIDDEN_FILES or FORBIDDEN_NAME.search(name):
        raise AssertionError("Refusing to package a forbidden path: " + name)


def main():
    build = json.loads((EXPERIMENT / "BUILD.json").read_text())
    bundle = Path(build["bundle"])
    assert bundle.is_dir(), "Run b200_match/prepare.py first to produce a current bundle"
    for name in APP_FILES:
        refuse_forbidden(name)  # defence in depth, even though this list is hand-written
    files = {name: ONPREM / name for name in TOP}
    files["models.lock.json"] = EXPERIMENT / "runpod/models.lock.json"
    names = [*APP_FILES, *("v2_baseline/" + n for n in BASELINE)]
    names += sorted(p.relative_to(bundle).as_posix() for folder in ("profiles", "site")
                    for p in (bundle / folder).rglob("*") if p.is_file())
    for name in names:
        refuse_forbidden(name)
        source = bundle / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == build["sha256"][name], name
        files["app/" + name] = source
    # Positive check that the excluded content actually exists in the bundle
    # (proves the exclusion is doing something, not just absent by accident).
    assert (bundle / "bench_fixtures/people").is_dir(), "Expected bench_fixtures/people in the source bundle"
    assert (bundle / "bench_b200.py").is_file(), "Expected bench_b200.py in the source bundle"
    contents = {}
    for name, source in files.items():
        refuse_forbidden(name)
        data = source.read_bytes()
        if source.suffix in (".sh", ".py", ".service", ".example", ".md", ".json"):
            data = data.replace(b"\r\n", b"\n")
        assert not SECRET.search(data), "Possible credential or private address in " + name
        contents[name] = data
    # Final sweep: no path in the archive may match the forbidden patterns.
    for name in contents:
        refuse_forbidden(name)
    contents["SHA256SUMS"] = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n"
                                     for n, d in sorted(contents.items())).encode()
    OUT.mkdir(exist_ok=True)
    archive = OUT / "fynd-tryon-h100.zip"
    if archive.is_file():
        backup = OUT / f"fynd-tryon-h100.{time.strftime('%Y%m%d-%H%M%S')}.bak.zip"
        shutil.move(str(archive), str(backup))
        print("Kept previous zip as", backup.name)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name, data in sorted(contents.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 10, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            zipped.writestr(info, data)
    (OUT / "DEPLOY_H100_ONPREM.md").write_bytes(contents["DEPLOY.md"])
    print(json.dumps({"zip": str(archive), "files": len(contents), "MB": round(archive.stat().st_size / 1e6, 1),
                      "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "from_bundle": bundle.name}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
