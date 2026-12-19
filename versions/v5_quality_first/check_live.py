"""Run the packaged WebSocket, inference loop and scheduler with CPU doubles."""
import base64
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Thread, Timer
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import cv2
from fastapi.responses import HTMLResponse, Response
from fastapi.testclient import TestClient
import numpy as np
import uvicorn

from rehearse import V2


@contextmanager
def browser_profile():
    """Use only a new, disposable V5 profile; preserve the real test failure."""
    local = (Path(__file__).resolve().parent / ".local").resolve()
    local.mkdir(exist_ok=True)
    profile = Path(mkdtemp(prefix="chrome-smoke-", dir=local)).resolve()
    try:
        yield str(profile)
    finally:
        if profile.parent != local or not profile.name.startswith("chrome-smoke-"):
            raise ValueError("Refusing cleanup outside the generated V5 test profile")
        try:
            shutil.rmtree(profile)
        except OSError:
            print("Disposable Chrome profile retained because Windows still holds a file:", profile)


def smoke(http, token, processor, serve, export=False):
    """Exercise the built page in one temporary loopback Chrome tab."""
    done = Event()
    steps = []
    exports = {}
    if export:
        model = processor.model_inference_subprocess
        # A flat alternating shade produces known, safe corrections on the test ROI.
        def generate(rgb):
            sleep(.09)
            return np.full_like(rgb, 70 + 8 * (processor.state.generated.value % 2))
        model.process_frame_with_pipeline = generate
        # This is a transport/export test, not a RIFE performance measurement.
        # Avoid four full-frame float64 NumPy blends per generation: on a busy
        # laptop those test doubles alone exceed the real filter's 250 ms gap
        # guard, so it correctly declines every correction.
        cv2.setNumThreads(1)
        def interpolate(current):
            count = 2 ** processor.config["interpolation_exp"]
            previous = current if model.previous_frame is None else model.previous_frame
            frames = np.empty((count, *current.shape), dtype=np.uint8)
            for index in range(count):
                mix = (index + 1) / count
                cv2.addWeighted(previous, 1-mix, current, mix, 0, dst=frames[index])
            model.previous_frame = current.copy()
            return frames[..., ::-1].copy()
        model.interpolate_frames = interpolate

    @http.config.app.middleware("http")
    async def local_only(request, call_next):
        path = request.url.path
        # Chrome's synthetic feed contains no person. Stub only its presence worker.
        if path.startswith("/assets/poseWorker-"):
            return Response("""self.onmessage = ({data:m}) => {
              if (m.type === "init") return postMessage({type:"ready",delegate:"CPU"});
              m.bmp.close();
              const landmarks = Array.from({length:33}, (_,i) => ({
                x:i===11 ? .35 : .65, y:.4, z:0, visibility:1}));
              postMessage({type:"result",which:m.which,id:m.id,landmarks,ms:1});
            };""", media_type="text/javascript")
        if export and path in ("/report", "/video"):
            exports[path] = await request.body()
            return Response()
        if export and path == "/smoke":
            return HTMLResponse("""<iframe width="1100" height="700" src="/share.html?bench=1#t=TOKEN"></iframe>
<script>
const frame = document.querySelector("iframe");
frame.onload = async () => {
  const doc = frame.contentDocument, win = frame.contentWindow;
  const wait = () => new Promise(r => setTimeout(r, 250));
  // Chrome's default fake camera animates the entire image. A filter that
  // correctly rejects motion must not be expected to correct that fixture.
  // Supply a fixed canvas while the CPU model adds controlled shade changes.
  const camera = doc.createElement("canvas");
  camera.width = 768; camera.height = 432;
  const paint = () => {
    const ctx = camera.getContext("2d");
    ctx.fillStyle = "rgb(40, 120, 200)";
    ctx.fillRect(0, 0, camera.width, camera.height);
  };
  paint();
  const repaint = win.setInterval(paint, 50);
  const cameraStream = camera.captureStream(20);
  win.navigator.mediaDevices.getUserMedia = async () => cameraStream;
  // Capture the actual download blobs without touching the user's Downloads folder.
  let saved = 0;
  win.HTMLAnchorElement.prototype.click = async function() {
    if (!this.download || !this.href.startsWith("blob:")) return;
    const data = await (await win.fetch(this.href)).blob();
    await fetch(this.download.endsWith(".json") ? "/report" : "/video", {method:"POST", body:data});
    saved++;
  };
  doc.querySelector("#btn-start").click();
  while (!doc.querySelector("#compare-status").textContent.includes("Interpolation on")) await wait();
  doc.querySelector("#btn-guided").click();
  while (!doc.querySelector("#bench-files button")) await wait();
  for (let i=0; saved<2 && i<40; i++) await wait();
  doc.querySelector("#btn-stop").click();
  win.clearInterval(repaint);
  cameraStream.getTracks().forEach(track => track.stop());
  await fetch("/finished");
  window.close();
};
</script>""".replace("TOKEN", token))
        if path == "/smoke":
            return HTMLResponse("""<iframe width="1100" height="700" src="/share.html?bench=1#t=TOKEN"></iframe>
<script>
const frame = document.querySelector("iframe");
frame.onload = async () => {
  const doc = frame.contentDocument;
  const status = doc.querySelector("#compare-status");
  const toggle = doc.querySelector("#compare-mode");
  doc.querySelector("#btn-start").click();
  for (const mode of ["baseline","v5","baseline"]) {
    while (status.dataset.mode !== mode || !status.textContent.includes("interpolation")
           && !status.textContent.includes("Interpolation")) {
      await new Promise(resolve => setTimeout(resolve, 150));
    }
    await fetch("/draw/" + mode);
    if (mode === "baseline" && frame.dataset.changed) break;
    if (mode === "v5") frame.dataset.changed = "1";
    toggle.click();
  }
  doc.querySelector("#btn-stop").click();
  await fetch("/finished");
  window.close();
};
</script>""".replace("TOKEN", token))
        if path in ("/draw/baseline", "/draw/v5"):
            steps.append(path.split("/")[-1])
            print("Drawn:", steps[-1])
            return Response()
        if path == "/finished":
            done.set()
            return Response()
        return await call_next(request)

    http.config.timeout_graceful_shutdown = 5
    with socket.socket() as listener, browser_profile() as profile:
        listener.bind(("127.0.0.1", 0))
        thread = Thread(target=serve, args=(http, [listener]), daemon=True)
        thread.start()
        try:
            end = monotonic() + 45
            while not http.started and thread.is_alive() and monotonic() < end:
                sleep(.1)
            assert http.started
            chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
            with subprocess.Popen([str(chrome), "--headless", "--no-first-run", "--no-default-browser-check",
                    "--disable-background-networking", "--disable-sync", "--no-proxy-server",
                    "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                    "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
                    "--user-data-dir=" + profile, "--window-size=1200,800",
                    f"http://127.0.0.1:{listener.getsockname()[1]}/smoke"], stderr=subprocess.DEVNULL) as browser:
                try:
                    assert done.wait(135 if export else 75), (steps, processor.counters()["generated_total"])
                    if export:
                        verify_export(exports, token)
                    else:
                        assert steps == ["baseline", "v5", "baseline"]
                finally:
                    try:
                        browser.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/PID", str(browser.pid), "/T", "/F"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                           check=False, timeout=15)
                        else:
                            browser.kill()
                        browser.wait(timeout=10)
        finally:
            http.should_exit = True
            thread.join(30)
            assert not thread.is_alive()
    assert processor.session_epoch > 1 and processor.get_temporal_strength() == 0


def verify_export(exports, token):
    raw = exports["/report"]
    assert token.encode() not in raw
    report = json.loads(raw)
    perf = report["v2_performance"]
    names = ["baseline_1", "v5", "baseline_2"]
    print("Export:", report.get("comparison_outcome"), report["duration_s"], list(perf["timing_by_phase"]))
    decisions = {name: dict(Counter(str(s["filter"]) for s in perf["samples"]
                                  if s.get("phase") == name)) for name in names}
    print("Drawn filter decisions by phase:", json.dumps(decisions, sort_keys=True))
    local = Path(__file__).resolve().parent / ".local"
    evidence = Path(mkdtemp(prefix="recording-export-", dir=local))
    (evidence / "report.json").write_bytes(raw)
    if "/video" in exports:
        (evidence / Path(report["video_file"]).name).write_bytes(exports["/video"])
    (evidence / "validation.json").write_text(json.dumps({
        "fixture": "fixed synthetic canvas and CPU shade-change model; no real camera or GPU",
        "status": "not_passed", "outcome": report.get("comparison_outcome"),
        "drawn_filter_decisions": decisions,
    }, indent=2), encoding="utf-8")
    print("Local recording/export evidence:", evidence)
    assert report["comparison_outcome"] == "complete"
    assert [e["detail"] for e in report["events"] if e["type"] == "phase"] == names
    assert set(report["measured_lag_from_video"]["by_phase"]) == set(names)
    assert set(perf["timing_by_phase"]) == set(names)
    assert report["video_bytes"] == len(exports["/video"]) > 0
    with TemporaryDirectory(dir=V2.parents[1] / "v5_quality_first/.local") as tmp:
        clip = Path(tmp) / Path(report["video_file"]).name
        clip.write_bytes(exports["/video"])
        cap = cv2.VideoCapture(str(clip))
        try:
            targets = []
            for name in names:
                rows = [s for s in perf["samples"] if s["phase"] == name]
                assert rows[-1]["t_ms"] - rows[0]["t_ms"] >= 17000
                assert all(s["mode"] == ("v5" if name == "v5" else "baseline") for s in rows)
                assert any(s["stability_applied"] for s in rows) == (name == "v5")
                targets.append((name, rows[len(rows)//2]["t_ms"], len(rows)))
            # MediaRecorder produces variable-rate MP4. OpenCV's millisecond
            # seeking can miss valid late frames; walk real decoded PTS instead.
            video_samples = {}
            for name, target, count in targets:
                while True:
                    ok, image = cap.read()
                    if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) >= target:
                        break
                assert ok and image.shape[1] == 1536 and image[:24].max() > 150
                video_samples[name] = round(cap.get(cv2.CAP_PROP_POS_MSEC), 1)
                cv2.imwrite(str(evidence / (name + ".jpg")), image)
                print(name, count, "draws; sequentially decoded video sample")
        finally:
            cap.release()
    (evidence / "validation.json").write_text(json.dumps({
        "fixture": "fixed synthetic canvas and CPU shade-change model; no real camera or GPU",
        "status": "passed", "outcome": report["comparison_outcome"],
        "duration_s": report["duration_s"], "video_bytes": report["video_bytes"],
        "drawn_filter_decisions": decisions, "video_phase_samples_ms": video_samples,
    }, indent=2), encoding="utf-8")


def run(package, browser=False, export=False):
    serve = uvicorn.Server.run
    sys.path[:0] = [str(package), str(V2 / "tests")]
    import_module("fakes").install_gpu_stubs()
    sys.modules["fluxrt.utils"].crop_maximal_rectangle = lambda im, h, w: im
    engine = import_module("engine")
    server = import_module("server_h100")
    assert Path(engine.__file__).parent == package
    server.TOKEN = secrets.token_urlsafe(32)
    server.SysStats = lambda: SimpleNamespace(values={}, gpu_name="CPU test")
    server.OutputPose = lambda _: SimpleNamespace(ms=0, detect=lambda _: b"", lm=SimpleNamespace(close=lambda: None))
    client_closed = Event()
    original_stop = engine.StreamProcessor.stop

    def start(sp):
        nonlocal processor
        processor = sp
        model = sp.model_inference_subprocess
        sp.threads = [Thread(target=model.process_main, daemon=True),
                      Thread(target=engine.schedule, args=(sp.config, sp.output_batch_shared_tensor.name,
                                                           sp.output_shared_tensor.name, sp.state), daemon=True)]
        for thread in sp.threads:
            thread.start()

    def stop(sp):
        sp.model_inference_subprocess.test_release.set()
        sp.state.stop.set()
        for thread in sp.threads:
            thread.join(10)
            assert not thread.is_alive()
        original_stop(sp)
        sp.model_inference_subprocess.command_queue.close()
        sp.model_inference_subprocess.command_queue.join_thread()

    processor = None
    jpeg = cv2.imencode(".jpg", np.full((432, 768, 3), 60, np.uint8))[1].tobytes()

    def check(http, sockets):
        for sock in sockets:
            sock.close()
        if browser:
            smoke(http, server.TOKEN, processor, serve, export)
            client_closed.set()
            return
        with TestClient(http.config.app) as client:
            assert 'id="compare-mode"' in client.get("/share.html").text
            with client.websocket_connect("/ws?token=" + server.TOKEN) as ws:
                assert ws.receive_json()["info"]["experiment"] == "v5_quality_first"
                model = processor.model_inference_subprocess

                def receive(kind, ts=None):
                    timeout = Timer(20, ws.send_json, args=({"type": "ping", "t": -1},))
                    timeout.start()
                    try:
                        while True:
                            message = ws.receive()
                            if message.get("bytes"):
                                raw = message["bytes"]
                                magic, length, _ = struct.unpack_from("<4sII", raw)
                                assert magic == b"FV2\0"
                                if kind == "frame":
                                    meta = json.loads(raw[12:12+length])
                                    # Remaining paced frames for the last input can
                                    # arrive before the new batch in this revision.
                                    if meta["source_ts"] == ts:
                                        return meta
                                    assert meta["source_ts"] == ts - 150
                                    assert meta["conditioning_revision"] == processor.state.requested_revision.value
                            else:
                                data = json.loads(message["text"])
                                if data["type"] == kind:
                                    return data
                                assert data["type"] not in ("error", "pong"), data
                    finally:
                        timeout.cancel()

                def switch(mode, rev):
                    ws.send_json(dict(type="conditioning", request_id=rev, text="test", mode=mode,
                                      image=base64.b64encode(jpeg).decode()))
                    reply = receive("conditioning_ok")
                    assert (reply["mode"], reply["revision"], reply["request_id"]) == (mode, rev, rev)
                    assert processor.read_result() is None

                def frame(ts, mode, revision, reason):
                    ws.send_bytes(struct.pack("<d", ts) + jpeg)
                    meta = receive("frame", ts)
                    assert (meta["source_ts"], meta["v5_mode"], meta["conditioning_revision"],
                            meta["v5_status"]) == (ts, mode, revision, reason), meta
                    assert meta["interpolation_count"] == 4
                    assert bool(meta["stability_applied"]) == (reason == "filtered")
                    assert meta["source_oldest_ts"] == (ts-150 if reason == "filtered" else ts)

                ws.send_json(dict(type="display", scheduler_mode="immediate_original"))
                receive("error")
                switch("baseline", 1)
                model.test_block.value = True
                ws.send_bytes(struct.pack("<d", 100) + jpeg)
                assert model.test_entered.wait(12)
                switch("v5", 2)
                model.test_release.set()
                frame(250, "v5", 2, "new_history")
                assert processor.state.generated.value == 1
                model.process_frame_with_pipeline = lambda rgb: np.full_like(rgb, 70)
                frame(400, "v5", 2, "filtered")
                pose.return_value.mask.return_value = None
                frame(550, "v5", 2, "no_pose")
                switch("baseline", 3)
                frame(700, "baseline", 3, "off")
                assert processor.get_scheduler_mode() == "paced"
                ws.close()
                end = monotonic() + 5
                while processor.session_epoch == 1 and monotonic() < end:
                    sleep(.02)
                assert processor.session_epoch > 1 and processor.get_temporal_strength() == 0
                client_closed.set()

    cwd = Path.cwd()
    with TemporaryDirectory() as tmp, patch("stability.GarmentStabilizer") as pose:
        pose.return_value.mask.return_value = np.ones((432, 768), np.float32)
        server.FLUXRT_DIR = tmp
        config = Path(tmp) / "configs"
        config.mkdir()
        (config / "config_with_reference.json").write_text('{"resolution":{}}')
        sys.argv = ["server_h100.py", "--port", "0", "--site", str(package / "site"),
                    "--pose-mode", "on_demand", "--fade-default", "0"]
        try:
            with patch.object(uvicorn.Server, "run", check), patch("tempfile.gettempdir", return_value=tmp), \
                    patch.object(engine.StreamProcessor, "start", start), patch.object(engine.StreamProcessor, "stop", stop):
                server.main()
        finally:
            os.chdir(cwd)
    assert client_closed.is_set()
    print("Chrome comparison passed" if browser else "WebSocket switch and fallback passed")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), "--browser" in sys.argv or "--export" in sys.argv, "--export" in sys.argv)
