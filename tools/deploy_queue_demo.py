"""Deploy/start/stop the isolated B200 queue app using ignored local settings.

No GPU is invoked by deploy. Start incurs B200 charges for allocation/warm-up
and the full booked window. Obtain cost approval before running paid actions.
Access values are never printed or passed on the process command line.
"""

import argparse
import os
from pathlib import Path
import secrets
import subprocess
import sys
import re

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / "tools/.env"


def write_settings(updates: dict):
    # Re-read just before writing to preserve unrelated local credential edits.
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if line.split("=", 1)[0].strip() not in updates]
    lines += [f"{key}={value}" for key, value in updates.items()]
    ENV_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def check_no_running_window(profile: str, environment: str):
    """Read-only preflight in the selected CLI profile; never imports the GPU app."""
    script = (
        "import modal\n"
        "try:\n"
        f"    fn = modal.Function.from_name('fynd-tryon-queue-demo', 'demo_window', environment_name={environment!r})\n"
        "    stats = fn.get_current_stats()\n"
        "except modal.exception.NotFoundError:\n"
        "    pass\n"
        "else:\n"
        "    if stats.backlog or stats.num_total_runners or stats.num_running_inputs:\n"
        "        raise SystemExit('Stop the current queue window and verify zero GPU containers before redeploying.')\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                   env={**os.environ, "MODAL_PROFILE": profile, "MODAL_ENVIRONMENT": environment}, check=True)


def run_admin(action: str, args):
    # Resolve deployed functions directly. Stop must work even if tools/.env was
    # removed; neither action creates an ephemeral copy of the GPU application.
    script = (
        "import modal\n"
        "from datetime import datetime, timedelta, timezone\n"
        f"fn = modal.Function.from_name('fynd-tryon-queue-demo', {'open_window' if action == 'start' else 'close_window'!r}, environment_name={args.environment!r})\n"
    )
    if action == "start":
        script += (
            f"record = fn.remote({args.minutes}, {args.prewarm_minutes})\n"
            "ist = timezone(timedelta(hours=5, minutes=30))\n"
            "start = datetime.fromtimestamp(record['startsAt'], ist).strftime('%d %b %Y, %I:%M %p IST')\n"
            "end = datetime.fromtimestamp(record['endsAt'], ist).strftime('%d %b %Y, %I:%M %p IST')\n"
            "print(f\"One B200, {record['slots']} slot(s). Demo: {start} to {end}.\")\n"
        )
    else:
        script += "fn.remote()\nprint('Demo revoked and GPU cancellation requested. Verify zero GPU containers before another window.')\n"
    subprocess.run([sys.executable, "-c", script], cwd=ROOT,
                   env={**os.environ, "MODAL_PROFILE": args.profile, "MODAL_ENVIRONMENT": args.environment}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("deploy", "start", "stop"))
    parser.add_argument("--profile", default="aaryashah")
    parser.add_argument("--workspace", default="aaryashah", help="Workspace slug used in the portal hostname")
    parser.add_argument("--environment", default="main")
    parser.add_argument("--slots", type=int, choices=(1, 2), default=2)
    parser.add_argument("--landscape", action="store_true")
    parser.add_argument("--minutes", type=int, default=15)
    parser.add_argument("--prewarm-minutes", type=int, default=20)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.workspace):
        parser.error("Use the workspace slug, for example aaryashah.")
    if not 3 <= args.minutes <= 120 or not 0 <= args.prewarm_minutes <= 30:
        parser.error("Use 3-120 demo minutes and 0-30 prewarm minutes.")
    if args.action in ("start", "stop"):
        run_admin(args.action, args)
        return
    original = ENV_PATH.read_text(encoding="utf-8")
    values = {}
    for raw in original.splitlines():
        if raw.strip() and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    if not values.get("PREP_ACCESS_TOKEN"):
        raise SystemExit("PREP_ACCESS_TOKEN is missing from tools/.env.")
    origin = f"https://{args.workspace}--fynd-tryon-queue-demo-web.ap-south.modal.run"
    updates = {}
    if args.action == "deploy":
        built = ROOT / "site/dist-share"
        if not (built / "share.html").exists() or "btn-queue-accept" not in (built / "share.html").read_text(encoding="utf-8"):
            raise SystemExit("Build the current site first: cd site; npm run build")
        if not any("fynd-queue-resume" in asset.read_text(encoding="utf-8") for asset in (built / "assets").glob("share-*.js")):
            raise SystemExit("The built page is missing queue control. Rebuild site/dist-share first.")
        check_no_running_window(args.profile, args.environment)
        updates = {"QUEUE_DEMO_TOKEN": values.get("QUEUE_DEMO_TOKEN") or secrets.token_urlsafe(32),
                   "QUEUE_DEPLOYMENT_ID": secrets.token_urlsafe(18),
                   "QUEUE_SLOTS": str(args.slots), "QUEUE_WIDTH": "768" if args.landscape else "432",
                   "QUEUE_HEIGHT": "432" if args.landscape else "768", "QUEUE_PORTAL_ORIGIN": origin}
        values.update(updates)
        updates["QUEUE_DEMO_URL"] = origin + "/#t=" + values["QUEUE_DEMO_TOKEN"]
        # Keep the token even if deployment is interrupted, but replace window
        # metadata only after success so the existing app can still be stopped.
        write_settings({"QUEUE_DEMO_TOKEN": values["QUEUE_DEMO_TOKEN"]})
    if not values.get("QUEUE_DEPLOYMENT_ID") or not values.get("QUEUE_DEMO_TOKEN"):
        raise SystemExit("Deploy the queue demo once before starting or stopping its window.")
    env = {**os.environ, "PYTHONUTF8": "1", "TRYON_TOKEN": values["QUEUE_DEMO_TOKEN"],
           "PREP_ACCESS_TOKEN": values["PREP_ACCESS_TOKEN"]}
    for key in ("QUEUE_DEPLOYMENT_ID", "QUEUE_SLOTS", "QUEUE_WIDTH", "QUEUE_HEIGHT", "QUEUE_PORTAL_ORIGIN"):
        if key in values:
            env[key] = values[key]
    command = [sys.executable, "-m", "modal", "deploy", "cloud_modal/multi_user_trial.py",
               "--profile", args.profile, "--env", args.environment]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    if args.action == "deploy":
        write_settings(updates)
        print("Queue portal deployed. Private link is in tools/.env as QUEUE_DEMO_URL. No GPU requested.")


if __name__ == "__main__":
    main()
