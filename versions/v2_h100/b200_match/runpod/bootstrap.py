"""Stdlib-only Pod entrypoint. Control port is authenticated and separate from the live page.

No user Runpod API key is sent here. Remote cleanup uses Runpod's injected
Pod-scoped runpodctl credential. A separate local watcher covers image pull.
"""
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import zipfile
import ssl
import urllib.request
import urllib.error

WORK = Path(os.environ.get("V2_WORK_DIR", "/tmp/fynd-v2-runpod"))
RESULTS = WORK / "results-h100"  # the offline benchmark writes here; the operator downloads it
LOCK = threading.RLock()
STATUS = {"phase": "booting", "uploaded": 0, "guard_ready": False}
STOP = threading.Event()
DEADLINE = float(os.environ["V2_DEADLINE"])
RUN_ID = os.environ["V2_RUN_ID"]
CONTROL = os.environ["V2_CONTROL_TOKEN"]
EXPECTED_SIZE = int(os.environ["V2_ARCHIVE_BYTES"])
EXPECTED_HASH = os.environ["V2_ARCHIVE_SHA256"]
POD_ID = os.environ.get("RUNPOD_POD_ID", "")
CONTROL_PORT = int(os.environ.get("V2_CONTROL_PORT", "8000"))
# Startup/download rehearsal on a local machine only: Runpod always injects
# RUNPOD_POD_ID, so this branch can never activate on a real Pod.
LOCAL_REHEARSAL = os.environ.get("V2_LOCAL_REHEARSAL") == "1" and not POD_ID
CLI = shutil.which("runpodctl")
PROCESS = None
POD_KEY = ""
GUARD_METHOD = None

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs): return None

def pod_api(method):
    # Only this Pod's endpoint is reachable through this helper.
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    request = urllib.request.Request("https://api.runpod.io/v2/pods/" + POD_ID,
        method=method, headers={"Authorization": "Bearer " + POD_KEY, "Accept": "application/json"})
    try:
        with opener.open(request, timeout=12) as response:
            raw = response.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as error:
        if method == "DELETE" and error.code == 404: return None
        raise RuntimeError("Pod-scoped API returned HTTP " + str(error.code)) from None

def injected_key():
    # Runpod's injected credential, never a user account key supplied by this launcher.
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    config = Path.home() / ".runpod/config.toml"
    if not key and config.is_file():
        match = re.search(r"(?m)^\s*(?:apikey|api_key)\s*=\s*[\"']([^\"']+)[\"']", config.read_text())
        if match: key = match[1]
    return key

def update(**values):
    with LOCK: STATUS.update(values)

def remaining():
    value = DEADLINE - time.time()
    if value <= 0: raise RuntimeError("Approved deadline expired")
    return value

def guard():
    STOP.wait(max(0, DEADLINE - time.time()))
    update(phase="terminating")
    if PROCESS and PROCESS.poll() is None:
        try:
            if os.name == "nt": PROCESS.terminate()
            else: os.killpg(PROCESS.pid, signal.SIGTERM)
        except (ProcessLookupError, OSError): pass
    # This is the current Pod only, using Runpod's own injected Pod-scoped key.
    if POD_ID:
        for _ in range(10):
            try:
                if GUARD_METHOD == "rest-v2":
                    pod_api("DELETE")
                    return
                if CLI:
                    result = subprocess.run([CLI, "pod", "delete", POD_ID], capture_output=True, timeout=15)
                    if result.returncode == 0: return
            except Exception: pass
            time.sleep(2)
    update(phase="cleanup_unverified", guard_error="Remote termination failed; local watcher must verify")

def install():
    global PROCESS
    try:
        remaining()
        archive = WORK / "payload.zip"
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""): digest.update(block)
        if digest.hexdigest() != EXPECTED_HASH: raise RuntimeError("Archive SHA-256 mismatch")
        target = WORK / "app"
        target.mkdir()
        with zipfile.ZipFile(archive) as zipped:
            infos = zipped.infolist()
            names = [i.filename for i in infos]
            if len(names) != len(set(names)) or len(names) > 1000: raise RuntimeError("Invalid archive inventory")
            if sum(i.file_size for i in infos) > 400 * 1024 * 1024: raise RuntimeError("Archive too large")
            manifest = json.loads(zipped.read("transport-manifest.json"))
            if set(names) != set(manifest["sha256"]) | {"transport-manifest.json"}: raise RuntimeError("Archive manifest mismatch")
            for info in infos:
                path = PurePosixPath(info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if path.is_absolute() or ".." in path.parts or "\\" in info.filename or mode == stat.S_IFLNK:
                    raise RuntimeError("Unsafe archive path")
                if info.is_dir(): raise RuntimeError("Unexpected directory entry")
                data = zipped.read(info)
                if info.filename != "transport-manifest.json" and hashlib.sha256(data).hexdigest() != manifest["sha256"][info.filename]:
                    raise RuntimeError("Payload file hash mismatch")
                destination = target / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
        update(phase="installing")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        # The workload needs the viewer token, not the control token or Pod/API credentials.
        for name in list(env):
            if name.startswith(("RUNPOD_", "MODAL_", "OPENAI_")) or name == "V2_CONTROL_TOKEN": env.pop(name)
        with (WORK / "setup.log").open("wb") as log:
            PROCESS = subprocess.Popen([sys.executable, "-u", str(target / "runpod_provision.py")],
                cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt")
        while PROCESS.poll() is None:
            remaining()
            time.sleep(.5)
        update(phase="runtime_ended", runtime_exit_code=PROCESS.returncode)
    except BaseException as error:
        update(phase="failed", error_type=type(error).__name__, error=str(error)[:160])
    finally:
        # Give the operator a moment to read the log before this Pod terminates itself.
        # A /stop request or the deadline ends the wait immediately.
        STOP.wait(max(0, min(45, DEADLINE - time.time())))
        STOP.set()

class Handler(BaseHTTPRequestHandler):
    server_version = "FyndV2"
    def log_message(self, *args): pass
    def auth(self):
        return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + CONTROL)
    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if not self.auth(): return self.reply(401, {"error": "Unauthorized"})
        if self.path == "/status":
            with LOCK: value = dict(STATUS, remaining_seconds=max(0, DEADLINE - time.time()), pod_id=POD_ID)
            return self.reply(200, value)
        if self.path == "/logs":
            path = WORK / "setup.log"
            if not path.exists(): return self.reply(200, {"tail": ""})
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 16000))
                text = stream.read().decode("utf-8", "replace")
            for secret in (CONTROL, os.environ.get("TRYON_TOKEN", ""), os.environ.get("RUNPOD_API_KEY", ""), POD_KEY):
                if secret: text = text.replace(secret, "[REDACTED]")
            text = re.sub(r"(?i)([?&#](?:token|t)=)[^&\s\"']+", r"\1[REDACTED]", text)
            return self.reply(200, {"tail": text})
        if self.path == "/results":
            # Benchmark artifacts the operator downloads BEFORE the Pod shuts down.
            files = []
            if RESULTS.is_dir():
                for item in sorted(RESULTS.rglob("*")):
                    if item.is_file():
                        digest = hashlib.sha256(item.read_bytes()).hexdigest()
                        files.append({"path": item.relative_to(RESULTS).as_posix(),
                                      "bytes": item.stat().st_size, "sha256": digest})
            return self.reply(200, {"files": files})
        if self.path.startswith("/artifact?"):
            from urllib.parse import parse_qs, urlsplit
            relative = parse_qs(urlsplit(self.path).query).get("p", [""])[0]
            candidate = (RESULTS / PurePosixPath(relative)).resolve()
            if (not relative or ".." in PurePosixPath(relative).parts
                    or not candidate.is_relative_to(RESULTS.resolve()) or not candidate.is_file()
                    or candidate.stat().st_size > 64 * 1024 * 1024):
                return self.reply(404, {"error": "No such artifact"})
            payload = candidate.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.reply(404, {"error": "Not found"})
    def do_PUT(self):
        if not self.auth(): return self.reply(401, {"error": "Unauthorized"})
        match = re.fullmatch(r"/bundle/(\d+)", self.path)
        if not match: return self.reply(404, {"error": "Not found"})
        self.connection.settimeout(30)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            with LOCK:
                if STATUS["phase"] not in ("waiting_upload", "uploading") or not STATUS["guard_ready"]:
                    return self.reply(409, {"error": "Upload unavailable"})
                offset = STATUS["uploaded"]
                if int(match[1]) != offset or not 0 < size <= 4 * 1024 * 1024 or offset + size > EXPECTED_SIZE:
                    return self.reply(409, {"error": "Invalid offset or size"})
                remaining()
                data = self.rfile.read(size)
                if len(data) != size: raise RuntimeError("Incomplete upload")
                with (WORK / "payload.zip").open("ab") as stream: stream.write(data)
                STATUS.update(uploaded=offset + size, phase="uploading")
            return self.reply(200, {"uploaded": offset + size})
        except Exception as error: self.reply(400, {"error_type": type(error).__name__})
    def do_POST(self):
        if not self.auth(): return self.reply(401, {"error": "Unauthorized"})
        if self.path == "/stop":
            self.reply(202, {"stop_requested": True}); STOP.set(); return
        if self.path != "/install": return self.reply(404, {"error": "Not found"})
        with LOCK:
            if STATUS["phase"] != "uploading" or STATUS["uploaded"] != EXPECTED_SIZE or not STATUS["guard_ready"]:
                return self.reply(409, {"error": "Payload not ready or already consumed"})
            STATUS["phase"] = "verifying_payload"
        self.reply(202, {"accepted": True})
        threading.Thread(target=install, daemon=True).start()

def main():
    global POD_KEY, GUARD_METHOD
    WORK.mkdir(mode=0o700, parents=True, exist_ok=False)
    if not re.fullmatch(r"[0-9a-f]{12}", RUN_ID) or not 0 < remaining() <= 2100:
        raise RuntimeError("Invalid approved run identity/deadline")
    threading.Thread(target=guard, daemon=True).start()
    try:
        if LOCAL_REHEARSAL:
            # Local startup rehearsal only (no RUNPOD_POD_ID): no remote guard,
            # the deadline guard above still ends the process.
            GUARD_METHOD = "local-rehearsal"
            update(phase="waiting_upload", guard_ready=True, guard_method=GUARD_METHOD)
        else:
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", POD_ID):
                raise RuntimeError("Runpod Pod identity is unavailable")
            POD_KEY = injected_key()
            own = None
            if POD_KEY:
                try:
                    own = pod_api("GET")
                    GUARD_METHOD = "rest-v2"
                except Exception: pass
            if own is None and CLI:
                result = subprocess.run([CLI, "pod", "get", POD_ID], capture_output=True, text=True,
                    timeout=min(15, remaining()))
                if result.returncode == 0:
                    own = json.loads(result.stdout)
                    own = own.get("pod", own)
                    GUARD_METHOD = "runpodctl"
            if not own or own.get("id") != POD_ID or own.get("name") != "fynd-tryon-v2-runpod-" + RUN_ID:
                raise RuntimeError("Runpod-injected Pod-scoped control could not be verified")
            update(phase="waiting_upload", guard_ready=True, guard_method=GUARD_METHOD)
    except Exception as error:
        update(phase="failed", error_type=type(error).__name__, error=str(error)[:160])
        STOP.set()
    host = "127.0.0.1" if LOCAL_REHEARSAL else "0.0.0.0"
    server = ThreadingHTTPServer((host, CONTROL_PORT), Handler)
    server.daemon_threads = True
    threading.Thread(target=lambda: (STOP.wait(), server.shutdown()), daemon=True).start()
    server.serve_forever()

if __name__ == "__main__": main()
