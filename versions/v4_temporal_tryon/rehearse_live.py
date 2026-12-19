"""In-process WebSocket check of a prepared V4 server. No network/GPU."""
import base64
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

import cv2
from fastapi.responses import HTMLResponse
from fastapi.testclient import TestClient
import numpy as np
import uvicorn


run_server = uvicorn.Server.run


def browser_check(server, sockets):
    """One loopback tab with Chrome's synthetic camera, no personal browser profile."""
    for sock in sockets:
        sock.close()
    app = server.config.app
    done = Event()
    passed = []

    @app.middleware("http")
    async def smoke(request, call_next):
        if request.url.path == "/smoke":
            print("Local Chrome opened")
            return HTMLResponse("""<iframe width="1100" height="700" src="/share.html?bench=1#t=TOKEN"></iframe>
<script>
const frame = document.querySelector("iframe");
frame.onload = async () => {
  const doc = frame.contentDocument;
  await fetch("/stage/loaded");
  doc.querySelector("#btn-start").click();
  let changed = false;
  for (let i=0; i<120; i++) {
    await new Promise(resolve => setTimeout(resolve, 250));
    const h = await (await fetch("/health")).json();
    const decoded = doc.querySelector("#live-status").dataset;
    if (!changed && decoded.decodedRevision === "1") {
      await fetch("/stage/decoded");
      doc.querySelector("#grid .gcard[role=option]:not(.is-selected)").click();
      changed = true;
    } else if (changed && decoded.decodedRevision === "2" && ["hold","warp"].includes(decoded.decodedMode)
               && h.v4_conditioned === 2 && h.v4_tracked && h.v4_sent >= 3) {
      doc.querySelector("#btn-stop").click();
      await fetch("/passed");
      window.close();
      return;
    }
  }
};
</script>""".replace("TOKEN", token))
        if request.url.path in ("/stage/loaded", "/stage/decoded"):
            print(request.url.path)
            return HTMLResponse("OK")
        if request.url.path == "/passed":
            passed.append(True)
            done.set()
            return HTMLResponse("OK")
        return await call_next(request)

    server.config.timeout_graceful_shutdown = 4
    with socket.socket() as listener, TemporaryDirectory(dir=profile_root, ignore_cleanup_errors=True) as profile:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        worker = Thread(target=run_server, args=(server, [listener]), daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 45
            while worker.is_alive() and not server.started and time.monotonic() < deadline:
                time.sleep(.1)
            assert server.started
            chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
            with subprocess.Popen([str(chrome), "--headless", "--no-first-run", "--no-default-browser-check",
                    "--disable-background-networking", "--disable-sync", "--no-proxy-server",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                    "--window-size=1200,800", "--user-data-dir=" + profile,
                    f"http://127.0.0.1:{port}/smoke"], stderr=subprocess.DEVNULL) as browser:
                try:
                    done.wait(65)
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                        health = json.load(response)
                        print({k: v for k, v in health.items() if k.startswith("v4_") or k in ("busy", "generated_total")})
                    assert passed and engine.disconnected.wait(3), "Browser smoke failed"
                finally:
                    try:
                        browser.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        browser.terminate()
        finally:
            server.should_exit = True
            worker.join(30)
            assert not worker.is_alive()


class StandIn:
    def __init__(self):
        self.session_epoch = self.generated = 0
        self.state = SimpleNamespace(requested_revision=SimpleNamespace(value=0))
        self.stopped = False
        self.disconnected = Event()

    def start(self): pass
    def stop(self): self.stopped = True
    def set_prompt(self, prompt): pass
    def get_resolution(self): return {"height": 432, "width": 768}
    def get_input_tensor(self): return None
    def get_output_tensor(self): return None

    def begin_session(self):
        self.session_epoch += 1
        self.state.requested_revision.value = 0
        self.result = None
        if self.session_epoch > 1:
            self.disconnected.set()
        return self.session_epoch

    def set_conditioning(self, image, prompt):
        self.state.requested_revision.value += 1
        return self.state.requested_revision.value

    def offer_frame(self, camera, ts, epoch):
        self.generated += 1
        self.result = np.full_like(camera, 170), dict(
            epoch=epoch, conditioning_revision=self.state.requested_revision.value,
            generated_seq=self.generated, output_seq=self.generated, input_seq=self.generated,
            previous_input_seq=self.generated, interpolation_count=4, interpolation_index=3,
            stability_applied=0, stability_ms=0, pipeline_ms=10, interpolation_ms=2,
            source_ts=ts, previous_source_ts=ts, previous_source_oldest_ts=ts,
            source_oldest_ts=ts, generated_at=time.perf_counter(), published_at=time.perf_counter())
        return True

    def read_result(self):
        return self.result

    def counters(self):
        return dict(engine_error=None, engine_ready=True, generated_total=self.generated,
                    scheduler_mode="immediate_original")


def segment(camera):
    mask = np.zeros(camera.shape[:2], np.uint8)
    mask[100:300, 260:510] = 255
    return mask


def exchange(ws, kind):
    for _ in range(30):
        message = ws.receive()
        if message.get("bytes"):
            if kind == "frame":
                raw = message["bytes"]
                magic, header, pose = struct.unpack("<4sII", raw[:12])
                assert magic == b"FV2\0" and pose == 528
                image = cv2.imdecode(np.frombuffer(raw[12+header+pose:], np.uint8), cv2.IMREAD_COLOR)
                return json.loads(raw[12:12+header]), image
        else:
            data = json.loads(message["text"])
            if data["type"] == kind:
                return data
            assert data["type"] != "error", data["message"]
    raise AssertionError(f"Missing {kind}")


def check(server, sockets):
    for sock in sockets:
        sock.close()
    with TestClient(server.config.app) as client:
        assert client.get("/?bench=1").url.path == "/share.html"
        assert client.get("/share.html").status_code == 200
        assert client.get("/health").json()["engine_ready"]
        with client.websocket_connect("/ws") as denied:
            assert denied.receive_json()["type"] == "error"
        with client.websocket_connect("/ws?token=" + token) as ws:
            assert exchange(ws, "ready")["info"]["experiment"] == "v4_temporal_tryon"
            time.sleep(1.1)  # camera permission / slow garment fetch
            ws.send_json(dict(type="ping", t=1))
            assert exchange(ws, "pong")["t"] == 1
            with client.websocket_connect("/ws?token=" + token + "&sid=second") as second:
                assert second.receive_json()["type"] == "busy"
            jpeg = cv2.imencode(".jpg", np.full((432, 768, 3), 60, np.uint8))[1].tobytes()
            for rev in (1, 2):
                ws.send_json(dict(type="conditioning", request_id=rev, text="test",
                                  image=base64.b64encode(jpeg).decode()))
                assert exchange(ws, "conditioning_ok")["revision"] == rev
                ts = rev * 1000
                ws.send_bytes(struct.pack("<d", ts) + jpeg)
                meta, image = exchange(ws, "frame")
                assert meta["v4_mode"] == "flux" and meta["conditioning_revision"] == rev
                assert image[10, 10, 0] > 160
                ws.send_bytes(struct.pack("<d", ts + 100) + jpeg)
                meta, image = exchange(ws, "frame")
                assert meta["v4_mode"] == "hold" and meta["conditioning_revision"] == rev
                assert meta["garment_ts"] == ts and meta["source_ts"] == ts + 100
                assert image[150, 320, 0] > 160 and image[10, 10, 0] < 65
            # Let the ASGI handler finish its session reset before TestClient
            # cancels the WebSocket task on context exit.
            ws.close()
            assert engine.disconnected.wait(5)
            assert engine.result is None
        h = client.get("/health").json()
        assert not h["busy"] and not h["v4_session_errors"]
        assert h["v4_denied"] == h["v4_busy"] == h["v4_ready"] == 1
        assert h["v4_conditioning"] == h["v4_conditioned"] == 2
        assert h["v4_binary"] == h["v4_offered"] == h["v4_submitted"] == h["v4_sent"] == 4
        assert h["v4_keyframes"] >= 2


if __name__ == "__main__":
    profile_root = os.environ.get("TEMP")
    rehearsal = browser_check if "--browser" in sys.argv else check
    bundle = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(bundle))
    import live_bridge
    import server_h100 as server

    token = secrets.token_urlsafe(32)
    engine = StandIn()
    processor = live_bridge.LiveProcessor(engine, segment)
    pose = SimpleNamespace(ms=1, detect=lambda image: bytes(528), lm=SimpleNamespace(close=lambda: None))
    modules = {"fluxrt.utils": SimpleNamespace(crop_maximal_rectangle=lambda im, h, w: im),
               "torch": None}
    with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
        server.FLUXRT_DIR = tmp
        server.TOKEN = token
        server.SysStats = lambda: SimpleNamespace(values={}, gpu_name="stand-in")
        server.OutputPose = lambda _: pose
        os.environ["V2_B200_SWITCHES"] = json.dumps(dict(
            scheduler_mode="immediate_original", pose_mode="on_demand",
            cache_garment_latents=True, noop_pipeline_profile=True))
        live_bridge.StreamProcessor = lambda _: processor
        config = Path(tmp) / "configs"
        config.mkdir()
        (config / "config_with_reference.json").write_text('{"resolution":{}}')
        sys.argv = ["server_h100.py", "--site", str(bundle / "site"), "--fade-default", "0",
                    "--port", "0", "--pose-mode", "on_demand"]
        try:
            with patch.object(uvicorn.Server, "run", rehearsal), patch("tempfile.gettempdir", return_value=tmp):
                server.main()
        finally:
            os.chdir(bundle)
    assert engine.stopped and processor.pipeline.closed
    print(rehearsal.__name__, "passed")
