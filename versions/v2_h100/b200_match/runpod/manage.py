"""V2 Runpod operator. prepare is offline; preflight is read-only; start needs fresh cost approval."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time
import uuid
import zipfile
import zlib
from api import Client, ApiError, DATA_CENTER, EXPERIMENT, GPU, ROOT, atomic_json, private_http, safe_pod, scoped_pod, terminate_owned, safe_error

RUNTIME = EXPERIMENT / ".runtime/runpod"
PREPARED = RUNTIME / "prepared"
IMAGE = "runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"
DISK_GB = 80
MAX_MINUTES = 35
GPU_PRICE_CAP = 4.39
DISK_PRICE_GB_MONTH = .10


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""): value.update(block)
    return value.hexdigest()


def prepare():
    # Explicit allowlist from the already prepared V2 build; never zip the project root.
    build = json.loads((EXPERIMENT / "BUILD.json").read_text())
    bundle = Path(build["bundle"]).resolve()
    if not bundle.is_relative_to((EXPERIMENT / "bundle").resolve()): raise RuntimeError("Unexpected prepared bundle location")
    for name, expected in build["source_sha256"].items():
        source = (EXPERIMENT / name).resolve()
        if not source.is_relative_to(EXPERIMENT.resolve()) or digest(source) != expected:
            raise RuntimeError("V2 source changed; rebuild the V2 bundle before preparing Runpod")
    sys.path.insert(0, str(EXPERIMENT))
    from prepare import protected_integrity
    protected = protected_integrity()
    files = {}
    for name, expected in build["sha256"].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle) or digest(path) != expected: raise RuntimeError("Prepared payload hash mismatch")
        files[name] = path
    files["manifest.json"] = bundle / "manifest.json"
    files["runpod_provision.py"] = ROOT / "provision.py"
    files["models.lock.json"] = ROOT / "models.lock.json"
    manifest = {"sha256": {name: digest(path) for name, path in files.items()}}
    PREPARED.mkdir(parents=True, exist_ok=True)
    archive = PREPARED / "payload.zip"
    temporary = archive.with_suffix(".new")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
        for name, path in sorted(files.items()):
            if path.is_symlink(): raise RuntimeError("Do not ship symlinks")
            zipped.write(path, name)
        zipped.writestr("transport-manifest.json", json.dumps(manifest))
    os.replace(temporary, archive)
    code_hashes = {p.name: digest(p) for p in ROOT.iterdir() if p.suffix in (".py", ".json")}
    record = {"created_utc": datetime.now(timezone.utc).isoformat(), "archive": str(archive),
        "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive), "payload_files": len(files),
        "provider_source_sha256": code_hashes, "v2_source_sha256": build["source_sha256"], "bundle": str(bundle),
        "protected_payloads": protected, "image": IMAGE, "data_center": DATA_CENTER, "gpu": GPU,
        "model_download_bytes": json.loads((ROOT / "models.lock.json").read_text())["download_bytes"],
        "cloud_calls": 0, "gpu_started": False, "tests_run": False}
    atomic_json(PREPARED / "plan.json", record)
    print(json.dumps({k: record[k] for k in ("archive_bytes", "payload_files", "model_download_bytes", "cloud_calls", "gpu_started", "tests_run")}, indent=2))
    return record


def load_plan():
    plan = json.loads((PREPARED / "plan.json").read_text())
    archive = Path(plan["archive"]).resolve()
    if archive != (PREPARED / "payload.zip").resolve() or digest(archive) != plan["archive_sha256"]:
        raise RuntimeError("Runpod archive changed; prepare again")
    for name, expected in plan["provider_source_sha256"].items():
        if digest(ROOT / name) != expected: raise RuntimeError("Runpod code changed; prepare again")
    for name, expected in plan["v2_source_sha256"].items():
        if digest(EXPERIMENT / name) != expected: raise RuntimeError("V2 source changed; rebuild/prepare before launch")
    sys.path.insert(0, str(EXPERIMENT))
    from prepare import protected_integrity
    protected_integrity()
    return plan


def preflight(client):
    balance = client.request("GET", "/billing/balance")
    limits = client.request("GET", "/account/limits")
    pods = client.pods()
    catalog = client.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD&count=1&cloud=SECURE&countryCodes=IN&minRamPerGpu=64&minVcpuCountPerGpu=8")
    matches = [g for g in catalog.get("gpus", []) if g.get("id") == GPU]
    gpu = matches[0] if matches else None
    dc = next((d for d in (gpu or {}).get("dataCenters", []) if d.get("id") == DATA_CENTER), None)
    rate = (gpu or {}).get("price", {}).get("secure")
    disk_rate = DISK_GB * DISK_PRICE_GB_MONTH / 720
    report = {"checked_utc": datetime.now(timezone.utc).isoformat(), "balance_usd": balance.get("balanceAmount"),
        "billing_mode": balance.get("billingMode"), "current_spend_rate": limits.get("spendRate", {}).get("current"),
        "pods": [safe_pod(p) for p in pods], "gpu": GPU, "data_center": DATA_CENTER,
        "availability": (dc or {}).get("availability", "NONE"), "gpu_usd_per_hour": rate,
        "ephemeral_disk_gb": DISK_GB, "disk_usd_per_hour_estimate": disk_rate,
        "twenty_minute_compute_disk_estimate_usd": ((rate + disk_rate) / 3) if rate is not None else None,
        "minimum_one_hour_credit_requirement_estimate_usd": rate + disk_rate if rate is not None else None,
        "cloud_resources_created": False}
    return report


def state_file(path):
    path = Path(path).resolve()
    if not path.is_relative_to(RUNTIME.resolve()) or path.name != "state.json":
        raise RuntimeError("Use an exact private Runpod state.json")
    return path


def watch(path):
    path = state_file(path)
    folder = path.parent
    client = Client()
    state = json.loads(path.read_text())
    if client.request("GET", "/account")["id"] != state["account_id"]: raise RuntimeError("Watch account mismatch")
    atomic_json(folder / "watch.json", {"armed": True, "deadline": state["deadline"], "pid": os.getpid()})
    while time.time() < state["deadline"] and not (folder / "CLOSE").exists():
        time.sleep(min(1, max(0, state["deadline"] - time.time())))
    # An uncertain create is never resubmitted. Keep reconciling this one unique name.
    verified = False
    last_error = None
    while time.time() < state["deadline"] + 180:
        try:
            state = json.loads(path.read_text())
            verified = terminate_owned(client, state)
            if verified and not state.get("create_uncertain"): break
        except Exception as error:
            verified = False
            last_error = type(error).__name__
        time.sleep(5 if state.get("create_uncertain") else 2)
    atomic_json(folder / "shutdown.json", {"shutdown_verified": verified, "checked_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": state["run_id"], "pod_name": state["name"], "error_type": last_error})


def spawn_watch(path):
    log = (path.parent / "watch.log").open("ab")
    try:
        process = subprocess.Popen([sys.executable, "-B", str(ROOT / "manage.py"), "watch", "--state", str(path)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, start_new_session=os.name != "nt")
    finally: log.close()
    end = time.time() + 10
    while time.time() < end:
        if (path.parent / "watch.json").is_file():
            status = json.loads((path.parent / "watch.json").read_text())
            if status.get("armed"): return process.pid
        if process.poll() is not None: break
        time.sleep(.2)
    raise RuntimeError("Independent local shutdown watcher did not arm; no Pod will be created")


def upload(control, state, plan):
    """Send the archive in 4 MiB pieces, resuming from the Pod's own offset after a network hiccup."""
    total, offset, failures, reported = plan["archive_bytes"], 0, 0, 0
    with Path(plan["archive"]).open("rb") as stream:
        while offset < total:
            if time.time() >= state["deadline"] - 90: raise RuntimeError("Upload exceeded approved setup time")
            stream.seek(offset)
            chunk = stream.read(4 * 1024 * 1024)
            try:
                value = private_http(control + "/bundle/" + str(offset), state["control_token"], "PUT", chunk)
                if value.get("uploaded") != offset + len(chunk): raise RuntimeError("Upload offset mismatch")
                offset += len(chunk)
                failures = 0
            except Exception:
                failures += 1
                if failures >= 6: raise
                time.sleep(2)
                try: offset = int(private_http(control + "/status", state["control_token"])["uploaded"])
                except Exception: pass
                continue
            if offset * 4 // total > reported:
                reported = offset * 4 // total
                print(json.dumps({"phase": "uploading", "percent": round(offset * 100 / total),
                                  "seconds_left": round(state["deadline"] - time.time())}), flush=True)


def download_results(control, token, destination):
    """Fetch every offline-benchmark artifact (PNGs, reports) BEFORE the Pod shuts down."""
    listing = private_http(control + "/results", token)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    from urllib.parse import quote
    saved = []
    for item in listing.get("files", []):
        relative = item["path"]
        if relative.startswith("/") or ".." in relative.split("/"):
            raise RuntimeError("Unsafe artifact path from Pod")
        data = private_http(control + "/artifact?p=" + quote(relative, safe=""), token, raw=True)
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise RuntimeError("Artifact hash mismatch: " + relative)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        saved.append(relative)
    return saved


def download_results_guarded(control, token, destination):
    """A failed image download is logged but must never cancel or delay the live window.

    Retry points, in order: the warming poll keeps trying while the server
    starts; a last pre-live attempt runs just before the link is written; if
    that also fails, retry_results_download runs again AFTER the live link is
    ready and once more just before the program exits. A run that still has no
    images prints results_never_downloaded so the loss is explicit before the
    Pod terminates.
    """
    try:
        return True, download_results(control, token, destination)
    except Exception as error:
        print(json.dumps({"phase": "results_download_failed",
                          "error_type": type(error).__name__,
                          "note": "continuing; the download is retried after the live link and before exit"}),
              flush=True)
        return False, []


def retry_results_download(state, path, folder, final=False):
    """Retry bringing the benchmark images home; never delays or cancels the live link.

    Called after the live link is ready and once more just before the program
    exits (final=True). A persistent failure on the final attempt is reported
    in plain words, because the images are lost when the Pod terminates.
    """
    control = state.get("control")
    ok, saved = (False, [])
    if control:
        ok, saved = download_results_guarded(control, state["control_token"], folder / "results-h100")
    if ok:
        state["results_downloaded"] = len(saved)
        atomic_json(path, state)
        print(json.dumps({"phase": "results_downloaded", "files": len(saved),
                          "folder": str(folder / "results-h100")}), flush=True)
    elif final:
        print(json.dumps({"phase": "results_never_downloaded",
            "message": "The H100 benchmark images could NOT be downloaded in any attempt; "
                       "they are lost when the Pod terminates. Inspect setup-tail.json and "
                       "state.json before approving another run."}), flush=True)
    return ok


def save_log(control, state, folder, previous_stage):
    """Keep the newest Pod log locally (so a failure leaves evidence) and report setup progress."""
    try:
        logs = private_http(control + "/logs", state["control_token"])
        atomic_json(folder / "setup-tail.json", logs)
        stages = [line for line in logs.get("tail", "").splitlines() if line.startswith('{"stage"')]
        if stages and stages[-1] != previous_stage:
            print(stages[-1][:300], flush=True)
            return stages[-1]
    except Exception:
        pass
    return previous_stage


def start(args):
    if not args.cost_approved: raise RuntimeError("Fresh quoted cost approval is required before creating a Pod")
    if not 1 <= args.minutes <= MAX_MINUTES:
        raise RuntimeError("This operator allows at most %d minutes including all setup" % MAX_MINUTES)
    # Import the final output check now: a missing local package must fail before any Pod exists.
    from smoke import check
    plan = load_plan()
    client = Client()
    checks = preflight(client)
    rate = checks["gpu_usd_per_hour"]
    if checks["availability"] not in ("LOW", "MEDIUM", "HIGH"): raise RuntimeError("India H100 has no available capacity")
    if rate is None or rate > GPU_PRICE_CAP: raise RuntimeError("H100 price exceeds the quoted cap; request fresh approval")
    expected = (rate + checks["disk_usd_per_hour_estimate"]) * args.minutes / 60
    if expected > args.max_total_usd or not 0 < args.max_total_usd <= 3:
        raise RuntimeError("Approved allowance must cover the bounded estimate and be at most $3")
    if checks["balance_usd"] < max(args.max_total_usd, checks["minimum_one_hour_credit_requirement_estimate_usd"]):
        raise RuntimeError("Balance is below allowance or Runpod's one-hour prepaid deployment requirement")
    if checks["current_spend_rate"] != 0 or any(p.get("status") not in ("EXITED", "TERMINATED") for p in checks["pods"]):
        raise RuntimeError("Another workload is active; refusing to create an additional GPU")
    run_id = uuid.uuid4().hex[:12]
    folder = RUNTIME / run_id
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "state.json"
    account_id = client.request("GET", "/account")["id"]
    state = {"run_id": run_id, "name": "fynd-tryon-v2-runpod-" + run_id, "account_id": account_id,
        "deadline": time.time() + args.minutes * 60, "phase": "arming", "pod_id": None,
        "create_attempted": False, "create_uncertain": False, "max_total_usd": args.max_total_usd,
        "viewer_token": secrets.token_urlsafe(24), "control_token": secrets.token_urlsafe(32),
        "bundle": plan["bundle"], "gpu_price_cap": GPU_PRICE_CAP, "data_center": DATA_CENTER,
        "quoted_checks": checks, "archive_sha256": plan["archive_sha256"]}
    atomic_json(path, state)
    active = False
    # With --skip-bench there are no benchmark images to fetch, so download
    # attempts (and their retries) are skipped entirely.
    results_downloaded = bool(getattr(args, "skip_bench", False))
    if results_downloaded:
        print(json.dumps({"phase": "bench_skipped",
                          "note": "offline B200 benchmark disabled for this run; the whole window is live time"}), flush=True)
    try:
        state["watch_pid"] = spawn_watch(path)
        code = "import base64,zlib;exec(compile(zlib.decompress(base64.b64decode(" + repr(base64.b64encode(zlib.compress((ROOT / "bootstrap.py").read_bytes())).decode()) + ")), '<v2-pod-bootstrap>', 'exec'))"
        body = {"name": state["name"], "image": IMAGE, "cloud": "SECURE", "dataCenterIds": [DATA_CENTER],
            "gpu": {"id": GPU, "count": 1, "minRamPerGpu": 64, "minVcpuCountPerGpu": 8, "minCudaVersion": "12.8"},
            "disk": DISK_GB, "mounts": {}, "ports": ["8000/http", "7860/http"], "entrypoint": ["python3", "-u", "-c"], "cmd": [code],
            "startSsh": False, "startJupyter": False,
            "env": {"V2_RUN_ID": run_id, "V2_DEADLINE": str(state["deadline"]), "TRYON_TOKEN": state["viewer_token"],
                "V2_CONTROL_TOKEN": state["control_token"], "V2_ARCHIVE_SHA256": plan["archive_sha256"],
                "V2_ARCHIVE_BYTES": str(plan["archive_bytes"]), "PYTHONUNBUFFERED": "1",
                **({"V2_SKIP_BENCH": "1"} if getattr(args, "skip_bench", False) else {})}}
        if len(json.dumps(body).encode()) >= 100000: raise RuntimeError("Pod request exceeds API request size limit")
        state.update(phase="creating", create_attempted=True, create_uncertain=True)
        atomic_json(path, state)
        # Exactly one create request. Any timeout is reconciled by unique name, never retried.
        try:
            pod = client.request("POST", "/pods", body)
        except ApiError as error:
            if error.status < 500:
                state["create_uncertain"] = False
                atomic_json(path, state)
            raise
        state.update(pod_id=pod["id"], create_uncertain=False, phase="provisioning")
        atomic_json(path, state)
        if (pod.get("name") != state["name"] or pod.get("gpu", {}).get("id") != GPU
                or pod.get("gpu", {}).get("count") != 1 or pod.get("dataCenterId") not in (None, DATA_CENTER)
                or pod.get("cloud") != "SECURE" or pod.get("cost", 1e9) > GPU_PRICE_CAP):
            raise RuntimeError("Allocated Pod differs from approved GPU/location/price")
        if any(value for value in pod.get("mounts", {}).values()):
            raise RuntimeError("Unexpected persistent mount; only ephemeral container disk is approved")
        import re
        if not re.fullmatch(r"[a-zA-Z0-9]+", pod["id"]): raise RuntimeError("Unexpected proxy Pod ID")
        control = "https://" + pod["id"] + "-8000.proxy.runpod.net"
        state["host"] = "https://" + pod["id"] + "-7860.proxy.runpod.net"
        state["control"] = control
        atomic_json(path, state)
        print(json.dumps({"phase": "provisioning", "state": str(path), "deadline_epoch": state["deadline"]}), flush=True)
        remote = None
        api_failures = 0
        while time.time() < state["deadline"] - 90:
            try:
                pod = scoped_pod(client, state)
                api_failures = 0
            except ApiError as error:
                api_failures += 1
                if error.status < 500 and error.status != 429 or api_failures >= 8: raise
                time.sleep(3)
                continue
            if pod is None or pod.get("status") in ("ERROR", "EXITED", "TERMINATED"):
                raise RuntimeError("Pod failed before bootstrap")
            if pod.get("dataCenterId") not in (None, DATA_CENTER):
                raise RuntimeError("Pod placed outside the approved India data center")
            if pod.get("status") == "RUNNING" and pod.get("dataCenterId") != DATA_CENTER:
                raise RuntimeError("Running Pod location is not confirmed")
            try: remote = private_http(control + "/status", state["control_token"])
            except Exception: remote = None
            if remote and remote.get("phase") in ("failed", "cleanup_unverified", "terminating"):
                raise RuntimeError("Pod bootstrap rejected setup: " + remote.get("error_type", remote["phase"]))
            if remote and remote.get("guard_ready"): break
            time.sleep(3)
        if not remote or not remote.get("guard_ready"): raise RuntimeError("Remote Pod termination guard did not arm in time")
        if remote.get("pod_id") != pod["id"]: raise RuntimeError("Bootstrap Pod identity mismatch")
        state["phase"] = "uploading"
        atomic_json(path, state)
        upload(control, state, plan)
        try:
            private_http(control + "/install", state["control_token"], "POST", b"")
        except Exception:
            # The Pod may have accepted it even if the reply was lost; never send a second install blindly.
            if private_http(control + "/status", state["control_token"]).get("phase") == "uploading": raise
        state["phase"] = "warming"
        atomic_json(path, state)
        previous_phase, previous_stage, lost, polls = None, None, 0, 0
        while time.time() < state["deadline"] - 75:
            try:
                remote = private_http(control + "/status", state["control_token"])
                lost = 0
            except Exception:
                lost += 1
                if lost >= 20: raise RuntimeError("Lost contact with the Pod during setup")
                time.sleep(3)
                continue
            polls += 1
            if polls % 5 == 1:
                previous_stage = save_log(control, state, folder, previous_stage)
            if not results_downloaded and polls % 3 == 1:
                # Priority (a): pull the saved H100 images home as soon as the offline
                # benchmark finishes, BEFORE the live window and any shutdown.
                try:
                    listing = private_http(control + "/results", state["control_token"])
                    if any(f["path"] == "bench-complete.json" for f in listing.get("files", [])):
                        saved = download_results(control, state["control_token"], folder / "results-h100")
                        results_downloaded = True
                        state["results_downloaded"] = len(saved)
                        atomic_json(path, state)
                        print(json.dumps({"phase": "results_downloaded", "files": len(saved),
                            "folder": str(folder / "results-h100")}), flush=True)
                except Exception as error:
                    print(json.dumps({"phase": "results_download_retrying",
                                      "error_type": type(error).__name__}), flush=True)
            if remote.get("phase") != previous_phase:
                previous_phase = remote.get("phase")
                print(json.dumps({"phase": previous_phase, "seconds_left": round(state["deadline"] - time.time())}),flush=True)
            if previous_phase in ("failed", "runtime_ended", "cleanup_unverified", "terminating"):
                raise RuntimeError("Runtime setup ended before readiness")
            try: health = private_http(state["host"] + "/health", "")
            except Exception: health = {}
            if health.get("engine_error"): raise RuntimeError("H100 engine reported an error")
            if health.get("engine_ready"): break
            time.sleep(3)
        else: raise RuntimeError("No H100 readiness before approved cutoff")
        if not results_downloaded:
            # Last pre-live attempt; a failure is logged and the live window still opens.
            ok, saved = download_results_guarded(control, state["control_token"], folder / "results-h100")
            if ok:
                results_downloaded = True
                state["results_downloaded"] = len(saved)
                atomic_json(path, state)
        link = state["host"] + "/share.html?bench=1#t=" + state["viewer_token"]
        (folder / "PRIVATE_LINK.txt").write_text(link + "\n")
        (folder / "PHONE_PRIVATE_LINK.txt").write_text(link + "\n")
        # Synthetic shapes only, no camera input/saved person photos. Disconnect before invitation.
        import asyncio
        asyncio.run(check(path))
        state.update(phase="active", actual_output_verified=True)
        atomic_json(path, state)
        active = True
        print(json.dumps({"phase":"active", "state":str(path), "private_phone_and_laptop_link_file":str(folder / "PRIVATE_LINK.txt"),
            "deadline_epoch":state["deadline"], "seconds_remaining":round(state["deadline"]-time.time()), "actual_output_verified":True}),flush=True)
        if not results_downloaded:
            # Post-link retry: the link above is already printed, so this cannot delay it.
            results_downloaded = retry_results_download(state, path, folder)
    except BaseException as error:
        state.update(phase="failed", error_type=type(error).__name__,
            error_message=safe_error(error, (client.key, state["viewer_token"], state["control_token"])))
        atomic_json(path, state)
        try:
            logs = private_http(state["control"] + "/logs", state["control_token"])
            atomic_json(folder / "setup-tail.json", logs)
        except Exception: pass
        print(json.dumps({"phase":"failed", "error_type":type(error).__name__, "state":str(path),
                          "message":"This attempt is closing; no automatic Pod retry."}),flush=True)
        raise
    finally:
        if not results_downloaded:
            # Pre-exit retry, on success and failure paths alike, BEFORE any termination.
            results_downloaded = retry_results_download(state, path, folder, final=True)
        if not active:
            (folder / "CLOSE").touch()
            try: terminate_owned(client, state)
            except Exception: pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("preflight")
    launch = commands.add_parser("start")
    launch.add_argument("--minutes", type=int, default=MAX_MINUTES)
    launch.add_argument("--max-total-usd", type=float, default=3)
    launch.add_argument("--cost-approved", action="store_true")
    launch.add_argument("--skip-bench", action="store_true",
                        help="off by default: skip the offline B200 benchmark so a shorter window is all live time")
    for name in ("watch", "status", "stop"):
        sub = commands.add_parser(name)
        sub.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare": prepare(); return
    if args.command == "preflight":
        print(json.dumps(preflight(Client()),indent=2)); return
    if args.command == "watch": watch(args.state); return
    if args.command == "start": start(args); return
    path = state_file(args.state)
    state = json.loads(path.read_text())
    client = Client()
    if args.command == "stop":
        (path.parent / "CLOSE").touch()
        verified = terminate_owned(client, state)
        atomic_json(path.parent / "manual-stop.json", {"shutdown_verified":verified,"checked_epoch":time.time()})
        print(json.dumps({"shutdown_verified":verified}))
        if not verified: raise RuntimeError("Termination not verified; inspect this exact Pod")
    else:
        pod = scoped_pod(client, state)
        print(json.dumps({"phase":state["phase"],"deadline_epoch":state["deadline"],"pod":safe_pod(pod) if pod else None,
            "local_shutdown_record_exists":(path.parent / "shutdown.json").is_file()},indent=2))

if __name__ == "__main__":
    try: main()
    except Exception as error:
        # Do not print a traceback that might include private URLs or response bodies.
        message = str(error) if isinstance(error, ApiError) else type(error).__name__ + ": operation did not complete; inspect private state"
        print(json.dumps({"ok":False,"error":message}),file=sys.stderr)
        raise SystemExit(1)
