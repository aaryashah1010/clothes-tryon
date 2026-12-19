"""Run a sealed V4 operator with exception locations, never exception messages."""
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import sys
import traceback


ROOT = Path(__file__).resolve().parent / ".local"


def verify(build_id):
    if not re.fullmatch(r"[0-9a-f]{10}", build_id):
        raise ValueError("Expected a V4 build ID")
    home = ROOT / ("operator-live-" + build_id)
    bundle = ROOT / ("live-" + build_id)
    record = json.loads((home / "BUILD.json").read_text())
    if Path(record["bundle"]).resolve() != bundle.resolve():
        raise ValueError("Bundle mismatch")
    files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if files != set(record["sha256"]):
        raise ValueError("Bundle inventory mismatch")
    for root, key in ((home, "source_sha256"), (bundle, "sha256")):
        for rel, digest in record[key].items():
            path = (root / rel).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Hash mismatch")
        print("V4 check:", key, len(record[key]), "verified", flush=True)
    return home / "modal_ops" / "modal_manage.py"


def report(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames = traceback.extract_tb(error.__traceback__)
        locations = [f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in frames
                     if Path(f.filename).name in ("diagnose_operator.py", "modal_manage.py")]
        if frames:
            locations.append(f"origin={Path(frames[-1].filename).name}:{frames[-1].lineno}")
        print("V4 failure:", type(error).__name__, *locations, file=sys.stderr, flush=True)
        error = error.__cause__ or error.__context__


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: diagnose_operator.py BUILD_ID [operator action and arguments]")
    try:
        manager = verify(sys.argv[1])
        # No action means strictly local integrity checks, without importing Modal.
        if len(sys.argv) > 2:
            sys.argv = [str(manager), *sys.argv[2:]]
            sys.path.insert(0, str(manager.parent))
            runpy.run_path(str(manager), run_name="__main__")
    except Exception as exc:
        report(exc)
        raise SystemExit(1) from None
