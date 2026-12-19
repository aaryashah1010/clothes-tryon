"""Loopback rehearsal of every new Pod-side step, with a stand-in model.

Runs the REAL runpod/bootstrap.py as a subprocess on 127.0.0.1 (rehearsal mode
activates only when Runpod's own RUNPOD_POD_ID is absent), then exercises the
REAL operator code paths from runpod/manage.py: chunked upload, /install, a
stand-in provision that writes benchmark artifacts, the /results listing, the
artifact download WITH hash verification (the step that must succeed before
the Pod shuts down), traversal refusal, and /stop.

No network leaves this machine; the local test runner blocks non-loopback
connections. No Runpod API key is read anywhere in this test.
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNPOD = ROOT / "runpod"

PROVISION_STAND_IN = """\
import json, os
from pathlib import Path
work = Path(os.environ["V2_WORK_DIR"])
out = work / "results-h100"
(out / "paired_outputs" / "gpu_resident").mkdir(parents=True)
(out / "paired_outputs" / "gpu_resident" / "print-shirt_plain-tee.png").write_bytes(b"\\x89PNG-stand-in-" + b"x" * 5000)
(out / "bench_report.json").write_text(json.dumps({"stand_in": True, "pairs": 1}))
(out / "switch-report.json").write_text(json.dumps({"ran": False, "reason": "stand-in"}))
(out / "bench-complete.json").write_text(json.dumps({"stand_in": True}))
print(json.dumps({"stage": "bench_complete", "stand_in": True}), flush=True)
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class RunpodRehearsalTests(unittest.TestCase):
    def setUp(self):
        # ignore_cleanup_errors: on Windows the bootstrap child can hold the
        # directory for a moment after /stop; leftover temp files are harmless.
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.work = base / "pod-work"  # bootstrap creates it (exist_ok=False)
        archive = base / "payload.zip"
        names = {"runpod_provision.py": PROVISION_STAND_IN.encode()}
        manifest = {"sha256": {k: hashlib.sha256(v).hexdigest() for k, v in names.items()}}
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            for name, payload in names.items():
                zipped.writestr(name, payload)
            zipped.writestr("transport-manifest.json", json.dumps(manifest))
        self.archive = archive
        self.token = "rehearsal-" + uuid.uuid4().hex
        self.port = free_port()
        self.control = f"http://127.0.0.1:{self.port}"
        env = dict(os.environ,
                   V2_LOCAL_REHEARSAL="1", V2_WORK_DIR=str(self.work),
                   V2_CONTROL_PORT=str(self.port),
                   V2_DEADLINE=str(time.time() + 300), V2_RUN_ID="abcdefabcdef",
                   V2_CONTROL_TOKEN=self.token,
                   V2_ARCHIVE_BYTES=str(archive.stat().st_size),
                   V2_ARCHIVE_SHA256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                   PYTHONDONTWRITEBYTECODE="1")
        env.pop("RUNPOD_POD_ID", None)  # rehearsal mode requires its absence
        self.process = subprocess.Popen([sys.executable, "-B", str(RUNPOD / "bootstrap.py")],
                                        cwd=self.tmp.name, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(self.close)
        os.environ["V2_ALLOW_LOCAL_CONTROL"] = "1"
        self.addCleanup(os.environ.pop, "V2_ALLOW_LOCAL_CONTROL", None)
        sys.path.insert(0, str(RUNPOD))
        self.addCleanup(sys.path.remove, str(RUNPOD))
        import importlib
        self.api = importlib.import_module("api")
        self.manage = importlib.import_module("manage")
        self.status = lambda: self.api.private_http(self.control + "/status", self.token)
        self.wait_phase(("waiting_upload",))

    def close(self):
        if self.process.poll() is None:
            try:
                self.api.private_http(self.control + "/stop", self.token, "POST", b"")
            except Exception:
                pass
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process.stdout.close()

    def wait_phase(self, phases, seconds=30):
        end = time.monotonic() + seconds
        last = None
        while time.monotonic() < end:
            try:
                last = self.status()
                if last.get("phase") in phases:
                    return last
                if last.get("phase") == "failed":
                    raise AssertionError(f"bootstrap failed early: {last}")
            except (ConnectionError, OSError):
                pass
            time.sleep(0.2)
        raise AssertionError(f"phase {phases} not reached; last={last}")

    def test_full_rehearsal_upload_install_results_download_and_stop(self):
        status = self.status()
        self.assertTrue(status["guard_ready"])
        self.assertEqual(status["guard_method"], "local-rehearsal")
        # Real operator upload path (chunked, resumable).
        plan = {"archive": str(self.archive), "archive_bytes": self.archive.stat().st_size}
        state = {"deadline": time.time() + 300, "control_token": self.token}  # upload keeps a 90 s reserve
        self.manage.upload(self.control, state, plan)
        self.assertEqual(self.status()["uploaded"], plan["archive_bytes"])
        self.api.private_http(self.control + "/install", self.token, "POST", b"")
        self.wait_phase(("runtime_ended",), seconds=45)
        # Results appear and the marker file is present.
        listing = self.api.private_http(self.control + "/results", self.token)
        names = {f["path"] for f in listing["files"]}
        self.assertIn("bench-complete.json", names)
        self.assertIn("paired_outputs/gpu_resident/print-shirt_plain-tee.png", names)
        # THE step that matters: download everything home, hash-verified, pre-shutdown.
        destination = Path(self.tmp.name) / "downloaded"
        saved = self.manage.download_results(self.control, self.token, destination)
        self.assertEqual(set(saved), names)
        for item in listing["files"]:
            data = (destination / item["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"], item["path"])
        # Path traversal is refused.
        from urllib.error import HTTPError
        with self.assertRaises(HTTPError):
            self.api.private_http(self.control + "/artifact?p=..%2Fsetup.log", self.token, raw=True)
        # Wrong bearer is refused.
        with self.assertRaises(HTTPError):
            self.api.private_http(self.control + "/results", "wrong-token")
        # /stop ends the bootstrap process (the Pod would self-terminate here).
        self.api.private_http(self.control + "/stop", self.token, "POST", b"")
        self.process.wait(timeout=15)
        self.assertIsNotNone(self.process.poll())


if __name__ == "__main__":
    unittest.main()
