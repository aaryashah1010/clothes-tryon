"""Publish a CPU-only HTTPS page for the existing texel B200 and cloud prep.

The user-facing private link is saved in ignored tools/.env as
MANAGER_TRYON_URL. No API key is published and this helper invokes no GPU.
"""

import os
from pathlib import Path
import secrets
import subprocess
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / "tools/.env"
ORIGIN = "https://texel--fynd-tryon-manager-web.ap-south.modal.run"


def write_settings(updates: dict):
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    lines = [line for line in lines if line.split("=", 1)[0].strip() not in updates]
    lines.extend(f"{key}={value}" for key, value in updates.items())
    ENV_PATH.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main():
    values = {}
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if raw.strip() and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    if not values.get("TEXEL_TRYON_TOKEN") or not values.get("PREP_ACCESS_TOKEN"):
        raise SystemExit("Texel viewer access or existing cloud preparation access is missing from tools/.env.")
    built = ROOT / "site/dist-share"
    if not (built / "share.html").is_file() or not any(
        "prepToken" in asset.read_text(encoding="utf-8") for asset in (built / "assets").glob("share-*.js")
    ):
        raise SystemExit("Build the current site before deploying the manager portal.")
    access = values.get("MANAGER_ACCESS_TOKEN") or secrets.token_urlsafe(32)
    write_settings({"MANAGER_ACCESS_TOKEN": access})
    env = {**os.environ, "PYTHONUTF8": "1", "MANAGER_ACCESS_TOKEN": access,
           "PREP_ACCESS_TOKEN": values["PREP_ACCESS_TOKEN"]}
    subprocess.run([sys.executable, "-m", "modal", "deploy", "cloud_modal/manager_portal.py",
                    "--profile", "texel", "--env", "main"], cwd=ROOT, env=env, check=True)
    link = ORIGIN + "/#" + urlencode({"t": values["TEXEL_TRYON_TOKEN"], "prepToken": access})
    write_settings({"MANAGER_TRYON_URL": link})
    print("Manager portal deployed. Private link saved as MANAGER_TRYON_URL in ignored tools/.env.")
    print("The existing texel B200 app was not redeployed or invoked by this helper.")


if __name__ == "__main__":
    main()
