"""Deploy the private phone portal without warming or invoking any GPU.

Uses the existing ignored tools/.env; no API keys or access tokens are printed.
The private link is saved there as MOBILE_TRIAL_URL after deployment succeeds.
"""

import os
import pathlib
import secrets
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / "tools" / ".env"
PROFILE = "aaryashah"
PORTAL_URL = "https://aaryashah--fynd-tryon-rtx-phone-web.ap-south.modal.run/"


def main():
    original = ENV_PATH.read_text(encoding="utf-8")
    values = {}
    for raw in original.splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    if not values.get("PREP_ACCESS_TOKEN"):
        raise SystemExit("PREP_ACCESS_TOKEN is missing in tools/.env.")
    access = values.get("MOBILE_TRYON_TOKEN") or "mobile-" + secrets.token_urlsafe(24)
    # Persist before deploy, so an interrupted deployment cannot lose its token.
    if not values.get("MOBILE_TRYON_TOKEN"):
        original = original.rstrip() + "\nMOBILE_TRYON_TOKEN=" + access + "\n"
        ENV_PATH.write_text(original, encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1", "TRYON_TOKEN": access,
           "PREP_ACCESS_TOKEN": values["PREP_ACCESS_TOKEN"]}
    subprocess.run(
        [sys.executable, "-m", "modal", "deploy", "cloud_modal/mobile_trial.py",
         "--profile", PROFILE, "--env", "main"],
        cwd=ROOT, env=env, check=True,
    )
    link = PORTAL_URL + "#t=" + access
    current = ENV_PATH.read_text(encoding="utf-8")
    lines = [line for line in current.splitlines() if not line.startswith("MOBILE_TRIAL_URL=")]
    ENV_PATH.write_text("\n".join(lines).rstrip() + "\nMOBILE_TRIAL_URL=" + link + "\n", encoding="utf-8")
    print("Private phone link saved in ignored tools/.env as MOBILE_TRIAL_URL. No GPU was requested.")


if __name__ == "__main__":
    main()
