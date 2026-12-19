"""Publish only a CPU phone entry while preserving the approved GPU/deadline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-existing", action="store_true",
                        help="Explicitly repair this run's existing CPU entry; never restart its GPU")
    args = parser.parse_args()
    from tools.full_lower_gpu_test import modal_env, verify_workspace
    state_path = ROOT / "benchmarks/full-lower-gpu-gamingsamarth-current.json"
    state = json.loads(state_path.read_text())
    os.environ.update(modal_env(state["profile"]))
    verify_workspace(state["workspace"])
    import modal
    import time
    control = modal.Dict.from_name(state["app"] + "-control", environment_name="main")
    if control.get("closed", False) or state["deadline"] - time.time() < 120:
        raise SystemExit("The approved test is closed or nearly over; no repair deployed")
    name = "fynd-tryon-phone-entry-" + state["run_id"][:6]
    if state.get("phone_entry_app") and not args.update_existing:
        raise SystemExit("A phone repair already exists; no automatic redeploy")
    if args.update_existing and state.get("phone_entry_app") != name:
        raise SystemExit("Existing CPU entry does not match this exact approved run")
    frozen = Path(state["snapshot"])
    source = ROOT / "cloud_modal/experiment_phone_portal.py"
    shutil.copy2(source, frozen / "cloud_modal/experiment_phone_portal.py")
    parsed = urlsplit(state["private_link"])
    env = {**os.environ, "PHONE_TRIAL_APP": state["app"], "PHONE_PORTAL_APP": name,
           "PHONE_TRIAL_ORIGIN": parsed.scheme + "://" + parsed.netloc,
           "PHONE_VIEWER_ACCESS": state["private_access"]}
    print("Deploying a CPU-only phone entry. Existing GPU and absolute deadline remain unchanged.", flush=True)
    result = subprocess.run([sys.executable, "-m", "modal", "deploy", "--profile", state["profile"],
                             "--env", "main", "cloud_modal/experiment_phone_portal.py"],
                            cwd=frozen, env=env, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=min(300, max(1, state["deadline"]-time.time()-60)))
    output = (result.stdout + result.stderr).replace(state["private_access"], "[viewer-private]")
    log_name = "phone-entry-assets-deploy.log" if args.update_existing else "phone-entry-deploy.log"
    (frozen.parent / log_name).write_text(output, encoding="utf-8")
    if result.returncode:
        raise SystemExit("CPU entry repair failed; original GPU/deadline unchanged. Inspect redacted log.")
    origin = modal.Function.from_name(name, "web", environment_name="main").get_web_url()
    state.update(phone_entry_app=name, phone_entry_origin=origin,
                 phone_private_link=origin + "/open/" + state["private_access"],
                 phone_entry_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    (frozen.parent / "PHONE_PRIVATE_LINK.txt").write_text(state["phone_private_link"]+"\n", encoding="utf-8")
    print("CPU phone entry deployed; private link saved. No GPU redeploy, new allocation or deadline extension.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
