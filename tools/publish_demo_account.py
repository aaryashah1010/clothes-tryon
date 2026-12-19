"""Run the approved, CPU-only setup for the gamingsamarth demo account.

Never deploys or invokes the live/photo GPU app. Requires the explicit
setup-cost approval recorded in this session; the flag is an operator guard.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import ssl
import sys
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from prepare_demo_account import DEST, PROFILE, ROOT, RUNTIME_SETUP, WORKSPACE, read_settings


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-setup-usd", type=float, required=True, choices=(2.0,))
    parser.add_argument("--services-only", action="store_true",
                        help="Publish CPU prep/portal while independent CPU model/image jobs finish.")
    args = parser.parse_args()
    os.environ["MODAL_PROFILE"] = PROFILE
    os.environ["MODAL_ENVIRONMENT"] = "main"
    os.environ["PYTHONUTF8"] = "1"
    if any(os.environ.get(name) for name in (
        "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_OAUTH_REFRESH_TOKEN",
        "MODAL_OAUTH_CLIENT_ID", "MODAL_OAUTH_CLIENT_SECRET", "MODAL_OAUTH_JWT_KEY",
    )):
        raise SystemExit("Credential environment overrides are set; refusing an ambiguous workspace.")

    import modal
    import certifi
    from modal.config import _lookup_workspace, config

    workspace = asyncio.run(_lookup_workspace(
        config.get("server_url"), config.get("token_id"), config.get("token_secret"),
    ))
    if workspace.username != WORKSPACE:
        raise SystemExit("Authenticated workspace does not match the approved setup.")
    print("Verified target workspace:", workspace.username, flush=True)

    plan_path = DEST / "setup-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    bundle = Path(plan["bundle"]).resolve()
    if bundle != (DEST / "bundle").resolve():
        raise SystemExit("Unexpected snapshot path.")
    for relative, expected in plan["files_sha256"].items():
        candidate = bundle / relative
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise SystemExit("Prepared snapshot changed: " + relative)
    # This new CPU-only build entry does not register the imported GPU app.
    runtime_path = bundle / "cloud_modal/account_runtime.py"
    if runtime_path.exists() and runtime_path.read_text(encoding="utf-8") != RUNTIME_SETUP:
        raise SystemExit("Unexpected CPU runtime build entry.")
    runtime_path.write_text(RUNTIME_SETUP, encoding="utf-8")
    plan["files_sha256"]["cloud_modal/account_runtime.py"] = hashlib.sha256(
        runtime_path.read_bytes()
    ).hexdigest()
    settings = read_settings(ROOT / "tools/.env")
    required = (
        "OPENAI_API_KEY", "GAMINGSAMARTH_TRYON_TOKEN",
        "GAMINGSAMARTH_PREP_ACCESS_TOKEN", "GAMINGSAMARTH_MANAGER_ACCESS_TOKEN",
    )
    if not all(settings.get(name) for name in required):
        raise SystemExit("Required private setup settings are missing.")
    env = {
        **os.environ, "APP_NAME": "fynd-tryon", "LIVE_GPU": "B200",
        "REGION": "ap-south", "ROUTING_REGION": "ap-south", "LIVE_CPU": "8",
        "LIVE_IDLE_SECONDS": "1200", "LIVE_ARGS": plan["live_args"],
        "TRYON_TOKEN": settings["GAMINGSAMARTH_TRYON_TOKEN"],
        "FLUX_PROMPT": "",
        "FLUX_OVERRIDES": '{"enable_spatial_cache":false,"reference_image_resolution":{"height":512,"width":512}}',
        "MANAGER_ACCESS_TOKEN": settings["GAMINGSAMARTH_MANAGER_ACCESS_TOKEN"],
        "PREP_ACCESS_TOKEN": settings["GAMINGSAMARTH_PREP_ACCESS_TOKEN"],
    }
    redact_values = [value for value in settings.values() if len(value) >= 8]
    deadline = time.monotonic() + 30 * 60
    plan.update(cloud_setup_approved=True, setup_allowance_usd=args.approved_setup_usd,
                gpu_start_approved=False, status="cpu_setup_in_progress")

    def save():
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    def run(stage, arguments, extra_env=None):
        if stage in plan.get("completed_stages", []):
            print("CPU setup stage already recorded complete:", stage, flush=True)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("The approved CPU setup window ended.")
        save()
        print("CPU setup stage:", stage, flush=True)
        process = subprocess.run(
            [sys.executable, "-m", "modal", arguments[0], "--profile", PROFILE,
             "--env", "main", *arguments[1:]],
            cwd=bundle, env={**env, **(extra_env or {})}, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=remaining,
        )
        output = process.stdout + process.stderr
        for value in redact_values:
            output = output.replace(value, "[redacted]")
        log_path = DEST / (stage + ".log")
        log_path.write_text(output, encoding="utf-8")
        if process.returncode:
            print(output[-16000:], flush=True)
            raise RuntimeError("CPU setup stage failed: " + stage)
        plan.setdefault("completed_stages", []).append(stage)
        save()
        print(output[-5000:], flush=True)

    save()
    try:
        # Named secret contains only the API key, never the entire local .env.
        modal.Secret.objects.create(
            "openai-key", {"OPENAI_API_KEY": settings["OPENAI_API_KEY"]},
            environment_name="main", allow_existing=True,
        )
        print("AI preparation secret configured; no AI requests made.", flush=True)
        if not args.services_only:
            run("models", ["run", "cloud_modal/account_models.py::download"])
            run("runtime-image", ["run", "cloud_modal/account_runtime.py::build"])
        run("prepare-deploy", ["deploy", "cloud_modal/prepare_garment.py"], {
            "TRYON_TOKEN": settings["GAMINGSAMARTH_PREP_ACCESS_TOKEN"],
        })
        run("portal-deploy", ["deploy", "cloud_modal/manager_portal.py"])

        # Readiness request touches only the CPU portal, never a GPU URL.
        origin = plan["portal_url_expected"]
        tls = ssl.create_default_context(cafile=certifi.where())
        with urlopen(origin + "/health", context=tls, timeout=60) as response:
            health = json.load(response)
        if not health.get("ok") or health.get("gpu") != plan["gpu_url_expected"]:
            raise RuntimeError("Portal does not target the intended new GPU account.")
        private_url = origin + "/#" + urlencode({
            "t": settings["GAMINGSAMARTH_TRYON_TOKEN"],
            "prepToken": settings["GAMINGSAMARTH_MANAGER_ACCESS_TOKEN"],
        })
        env_path = ROOT / "tools/.env"
        original = env_path.read_text(encoding="utf-8")
        key = "GAMINGSAMARTH_MANAGER_TRYON_URL"
        lines = [line for line in original.splitlines() if line.split("=", 1)[0].strip() != key]
        lines.append(key + "=" + private_url)
        env_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        compute_ready = {"models", "runtime-image"}.issubset(plan.get("completed_stages", []))
        plan.update(status="cpu_setup_complete_gpu_unpublished" if compute_ready
                    else "cpu_services_ready_compute_pending", portal_health=health,
                    gpu_app_deployed=False, gpu_requested=False, ai_requests_made=False,
                    private_link_setting=key)
        save()
        print("CPU portal/setup services ready. Private link saved in ignored tools/.env.", flush=True)
        print("Live GPU app is intentionally unpublished; no GPU requested.", flush=True)
    except BaseException as error:
        plan.update(status="cpu_setup_incomplete", error_type=type(error).__name__,
                    gpu_app_deployed=False, gpu_requested=False)
        save()
        # No GPU app is deployed anywhere by this helper.
        # Stop only the two transient CPU build/download app names if still present.
        for app_name in ("fynd-tryon-account-setup", "fynd-tryon-runtime-image"):
            try:
                modal.App.lookup(app_name, environment_name="main").stop()
            except modal.exception.NotFoundError:
                pass
            except Exception as cleanup_error:
                print("CPU cleanup needs checking:", app_name, type(cleanup_error).__name__, flush=True)
        raise


if __name__ == "__main__":
    main()
