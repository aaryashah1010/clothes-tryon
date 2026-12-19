"""Build the explicitly requested PRIVATE manager ZIP locally; no cloud requests.

Reads only the gamingsamarth token and required new-account demo settings.
Never prints secrets or copies the raw .env / OpenAI key into the artifact.
"""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "manager-handoff-private"

AGENT_GUIDE = """# Private Fynd manager demo

Read README_FIRST.txt. This is a prepared NORMAL baseline for gamingsamarth/main.
The manager has asked you to operate it using the terminal. Use RUN_DEMO.py;
do not invent commands from older texel/aaryashah project instructions.

## Workflow

1. Use Python 3.12 or 3.13. Run RUN_DEMO.py setup. Local installs and metadata
   checks are authorized. No GPU/deploy/AI request at this step.
2. Ask Mobile or Desktop. Quote: one Mumbai B200, twenty minutes total including
   deployment/startup/warmup; compute estimate $4.01-$4.39, allow $5 before tax
   for compute/setup, storage/network/AI upload charges extra. Explain timed
   shutdown is not a provider dollar cap. Wait for explicit yes for EACH run.
3. After approval use RUN_DEMO.py start --device mobile|desktop --minutes 20
   --approved-usd 5. Wait for Ready; then show/open OPEN_DEMO.html. The full
   copyable link lives in PRIVATE_LINK.txt and the phone QR is PHONE_QR.png.
   Give the human the complete link locally if asked; don't reveal other secrets.
4. Only one active device/viewer. No automatic paid retries or second app/GPU.
   Changing mode requires stop, cleanup, then a separately approved start.
5. When told stop or when done: RUN_DEMO.py stop; then status to confirm zero
   demo tasks. On startup failure confirm cleanup. Never claim success if it
   fails; direct the owner to the Modal dashboard and report the specific issue.

## Credentials and scope

private_access.json is an operator credential file. Let the launcher read it;
NEVER cat/read/quote/upload it, echo token environment variables, paste API keys
into chat, commit the extracted bundle, or put secret values in CLI arguments.
It contains workspace API access, not just viewer access. The raw OpenAI key
stays in the existing server-side Modal secret. Do not change default local
Modal profiles or account financial settings. Project/ is frozen; do not edit
servers, model, FPS/JPEG/settings or substitute experiments during a manager demo.
Do not run automated AI uploads. Manual uploads are separately charged.

## Known limits

CPU services/models already exist in the owner's workspace; setup on a new PC
only installs local dependencies and checks them. If cloud resources are missing,
stop and ask the owner to restore them with a new cost approval. No GPU has been
started to validate this handoff. Its first real run needs supervision. Ordinary
Claude web chat without a terminal cannot operate this file. If filesystem or
network approvals are needed, explain the concrete command and wait for them.
"""


def settings():
    values = {}
    for raw in (ROOT / "tools/.env").read_text(encoding="utf-8-sig").splitlines():
        if raw.strip() and not raw.lstrip().startswith("#") and "=" in raw:
            key, value = raw.split("=", 1)
            values[key.strip()] = value.strip().strip("\"'")
    return values


def normal_live_only(source):
    """Exclude the unused L40S endpoint so this handoff registers just one GPU."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "photo")
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
    del lines[start:node.end_lineno]
    if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
        doc = tree.body[0]
        lines[doc.lineno-1:doc.end_lineno] = [
            '\"\"\"Frozen live-only manager baseline. Operate through RUN_DEMO.py.\"\"\"\n']
    result = "".join(lines)
    # Keep the image/deployment code intact for reuse of the prebuilt CPU image.
    ast.parse(result)
    return result.encode("utf-8")


def main():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
    if "manager-handoff-private/" not in ignored.splitlines():
        raise SystemExit("Private artifact directory must be ignored before packaging.")
    plan = json.loads((ROOT / "benchmarks/gamingsamarth-setup/setup-plan.json").read_text(encoding="utf-8"))
    bundle = ROOT / "benchmarks/gamingsamarth-setup/bundle"
    if plan["status"] != "cpu_setup_complete_gpu_unpublished":
        raise SystemExit("Expected completed CPU-only account setup.")
    payload = {}
    for relative, expected in plan["files_sha256"].items():
        path = (bundle / relative).resolve()
        if not path.is_relative_to(bundle.resolve()) or any(p.startswith(".") for p in Path(relative).parts):
            raise SystemExit("Unexpected snapshot path.")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit("Snapshot changed: " + relative)
        if relative.endswith(".html") and Path(relative).name != "share.html":
            continue
        # These account-repair operators aren't needed on the manager's machine.
        if relative.startswith("cloud_modal/account_"):
            continue
        if relative == "cloud_modal/modal_app.py":
            data = normal_live_only(data.decode("utf-8"))
        payload["project/" + relative] = data
    payload["RUN_DEMO.py"] = (ROOT / "tools/manager_demo.py").read_bytes()
    payload["cloud_watchdog.py"] = (ROOT / "cloud_modal/manager_watchdog.py").read_bytes()
    payload["README_FIRST.txt"] = (ROOT / "tools/manager_handoff_readme.txt").read_bytes()
    payload["CLAUDE.md"] = AGENT_GUIDE.encode("utf-8")
    payload[".gitignore"] = ("private_access.json\n.manager-venv/\n.modal-manager.toml\n"
                             "SESSION.json\nPRIVATE_LINK.txt\nPHONE_QR.png\nOPEN_DEMO.html\n*.log\n").encode()
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "workspace": "gamingsamarth",
                "gpu_started": False, "live_tested": False, "garments": 198,
                "normal_baseline": True, "gpu_functions": ["live"],
                "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}}
    payload["manifest.json"] = json.dumps(manifest, indent=2).encode("utf-8")

    # Explicit current user authorization: export the necessary new-account
    # credentials into this local, ignored handoff. Never export other profiles.
    profiles = tomllib.loads((Path.home() / ".modal.toml").read_text(encoding="utf-8"))
    token = profiles["gamingsamarth"]
    values = settings()
    private = {"workspace": "gamingsamarth", "environment": "main",
               "modal_token_id": token["token_id"], "modal_token_secret": token["token_secret"],
               "viewer_token": values["GAMINGSAMARTH_TRYON_TOKEN"],
               "portal_token": values["GAMINGSAMARTH_MANAGER_ACCESS_TOKEN"]}
    if not all(private.values()):
        raise SystemExit("Required new-account credentials are missing.")
    payload["private_access.json"] = json.dumps(private, indent=2).encode("utf-8")
    # Local static inspection only. Don't import/execute cloud/runtime modules.
    for name, data in payload.items():
        if name.endswith(".py"):
            ast.parse(data, filename=name)
    for name, data in payload.items():
        if name == "private_access.json":
            continue
        for key in ("OPENAI_API_KEY", "GAMINGSAMARTH_PREP_ACCESS_TOKEN"):
            if values.get(key) and values[key].encode() in data:
                raise SystemExit("Unexpected backend credential in payload: " + name)
        for key in ("modal_token_id", "modal_token_secret", "viewer_token", "portal_token"):
            if private[key].encode() in data:
                raise SystemExit("Unexpected credential outside private settings: " + name)
    DEST.mkdir(exist_ok=True)
    target = DEST / "Fynd_Manager_Demo_PRIVATE.zip"
    partial = DEST / "Fynd_Manager_Demo_PRIVATE.zip.partial"
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(payload.items()):
            archive.writestr("Fynd_Manager_Demo/" + name, data)
    partial.replace(target)
    (DEST / "README_FIRST.txt").write_bytes(payload["README_FIRST.txt"])
    print("Private handoff created:", target)
    print("Files:", len(payload), "Archive MB:", round(target.stat().st_size / 1_000_000, 1))
    print("Local syntax/manifest inspected. No cloud deployment, GPU request or AI call.")


if __name__ == "__main__":
    main()
