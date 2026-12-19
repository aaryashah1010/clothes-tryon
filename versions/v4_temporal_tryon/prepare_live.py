"""Build an isolated V4 test server from verified V2 inputs. No deploy or GPU."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import uuid


ROOT = Path(__file__).resolve().parent
V2 = ROOT.parent / "v2_h100/b200_match"
NODE = ROOT.parents[1] / "site/node_modules"
MODEL_HASH = "c04d8ce5dc5b012699a77bb41e8b7322f9e30eb17c457f1d39213459a88ace0a"


def replace_one(path, before, after):
    text = path.read_text(encoding="utf-8")
    if text.count(before) != 1:
        raise ValueError(f"Unexpected V2 source layout: {path.name}: {before}")
    path.write_text(text.replace(before, after), encoding="utf-8")


def build_site(stage, output):
    site = stage / "site"
    shutil.copytree(V2 / "site/src", site / "src", ignore=shutil.ignore_patterns("*.test.ts"))
    for name in ("share.html", "tsconfig.json", "vite.config.mjs"):
        shutil.copyfile(V2 / "site" / name, site / name)
    for file in ("vite.config.mjs", "tsconfig.json", "src/vite-env.d.ts"):
        prefix = "../" if file.startswith("src/") else ""
        replace_one(site / file, prefix + "../../../../site/node_modules", NODE.as_posix())

    metrics = site / "src/v2Metrics.ts"
    replace_one(metrics, "export type FrameMeta = {", """export type FrameMeta = {
  v4_mode: "flux" | "warp" | "hold"; garment_ts: number; mask_ts: number | null;
  v4_step_ms: number; mask_ms: number | null;""")
    replace_one(metrics, "const original = meta.interpolation_index + 1 === meta.interpolation_count;",
                'const original = meta.v4_mode === "flux";')
    replace_one(metrics, "const oldest = original ? currentOldest : Math.min(currentOldest, meta.previous_source_oldest_ts ?? meta.previous_source_ts ?? newest);",
                "const oldest = currentOldest;")
    replace_one(metrics, "source_age_min_ms: Math.round(now - newest),", """mode: meta.v4_mode,
      garment_age_ms: Math.round(now - meta.garment_ts),
      mask_age_ms: meta.mask_ts == null ? null : Math.round(now - meta.mask_ts),
      camera_age_ms: original ? null : Math.round(now - newest),
      step_ms: meta.v4_step_ms, mask_ms: meta.mask_ms,
      source_age_min_ms: Math.round(now - newest),""")
    replace_one(metrics, "fynd-v2-h100-latency-1", "fynd-v4-h100-temporal-1")
    replace_one(metrics, "Interpolated source ages are ranges.",
                "Tracked samples distinguish camera, garment and mask ages; flux samples are full originals.")
    protocol = site / "src/services/protocol.ts"
    replace_one(protocol, "if (meta.source_ts <= 0", """if (!["flux", "hold", "warp"].includes(meta.v4_mode) ||
        !Number.isFinite(meta.garment_ts) || meta.garment_ts <= 0 || meta.garment_ts > meta.source_ts ||
        (meta.v4_mode !== "flux" && (meta.mask_ts == null || !Number.isFinite(meta.mask_ts) ||
          meta.mask_ts <= 0 || meta.mask_ts > meta.source_ts)) ||
        meta.source_ts <= 0""")
    live = site / "src/livegpu.ts"
    replace_one(live, "\n  resultTotal++;", """
  resultTotal++;
  const status = $("live-status");
  if (!status.dataset.decodedRevision)
    status.textContent = "Receiving results. Keep your upper body in view.";
  status.dataset.decodedRevision = String(meta.conditioning_revision);
  status.dataset.decodedMode = meta.v4_mode;""")
    replace_one(live, "  const version = ++garmentSendVersion;", """  const version = ++garmentSendVersion;
  delete $("live-status").dataset.decodedRevision;
  $("live-status").textContent = "Loading garment...";""")
    replace_one(live, "  sendPoseNeed(); // the needed-pose answer can change with the garment",
                """  $("live-status").textContent = "Waiting for garment confirmation...";
  sendPoseNeed();""")
    replace_one(live, "if (!resultFence.acknowledge(m.revision, m.epoch)) return;",
                """if (!resultFence.acknowledge(m.revision, m.epoch)) return;
      $("live-status").textContent = "Garment accepted. Waiting for the first result...";""")
    replace_one(live, "const image = both ? await outfitDataUrl(outfitTop!, outfitBottom!) : await garmentDataUrl(garment);",
                """let image: string;
  try {
    image = both ? await outfitDataUrl(outfitTop!, outfitBottom!) : await garmentDataUrl(garment);
  } catch {
    if (ws === connection && version === garmentSendVersion)
      $("live-status").textContent = "Garment image failed to load. Select another garment.";
    return;
  }""")
    replace_one(live, 'stats.textContent = `Server: ${String(m.message)}`;',
                'stats.textContent = $("live-status").textContent = `Server: ${String(m.message)}`;')
    replace_one(live, "if (passesGuards(ts, bmp, pose))",
                "if (passesGuards(meta.source_ts, bmp, pose, meta.garment_ts))")
    replace_one(live, "function passesGuards(ts: number, bmp: ImageBitmap, pose: Landmark[] | null | undefined): boolean {",
                "function passesGuards(ts: number, bmp: ImageBitmap, pose: Landmark[] | null | undefined, garmentTs: number): boolean {")
    replace_one(live, "const pr = ts > 0 ? presenceAt(presenceLog, ts) : null;",
                """const current = presenceAt(presenceLog, ts);
  const garment = presenceAt(presenceLog, garmentTs);
  const pr = current && current.ok !== "ok" ? current : garment && garment.ok !== "ok" ? garment : current;""")
    replace_one(live, "overrides_requested: { ...overrides.values },", """v4: { tracker: s.v4_tracker, tracked: s.v4_tracked, rejected: s.v4_rejected,
      fallback: s.v4_flux_fallbacks, mask_errors: s.v4_mask_errors },
    overrides_requested: { ...overrides.values },""")
    replace_one(live, '["V2 profile", `${v2Policy.name} ? ${2 ** v2Policy.interpolation_exponent}? interpolation`],',
                """["V4 tracker", String(s.v4_tracker ?? "starting")],
    ["Camera sent / received", `${clientSent} / ${num("v4_binary")}`],
    ["Garments accepted / results sent", `${num("v4_conditioned")} / ${num("v4_sent")}`],
    ["Tracked / FLUX fallback", `${num("v4_tracked")} / ${num("v4_flux_fallbacks")}`],
    ["CUDA mask / errors", `${num("v4_mask_ms")} ms / ${num("v4_mask_errors")}`],""")
    replace_one(live, "v2-h100-${v2Policy.name}", "v4-h100-${v2Policy.name}")
    replace_one(live, "Download H100 performance metrics", "Download V4 performance metrics")
    replace_one(live, "Result source age at decode (oldest source for interpolation)", "Oldest source age at decode")
    replace_one(live, "fynd-studio-v2-h100-latency", "fynd-studio-v4-h100-latency")
    share = site / "src/share.ts"
    replace_one(share, 'else if (!$("tools").hidden) liveStatus.textContent = "Live. Move, turn and try other garments.";',
                'else if (!$("tools").hidden) return; // V4 reports the actual pipeline stage.')
    replace_one(share, "fynd-studio-v2-h100-share", "fynd-studio-v4-h100-share")
    replace_one(share, "fynd-studio-v2-h100-latency", "fynd-studio-v4-h100-latency")
    for script, args in (("typescript/bin/tsc", ["--noEmit", "-p", "tsconfig.json"]),
                         ("vite/bin/vite.js", ["build", "--config", "vite.config.mjs"])):
        subprocess.run(["node", str(NODE / script), *args], cwd=site, check=True)
    shutil.copytree(site / "dist", output, dirs_exist_ok=True)


def instrument(server):
    # Process totals survive disconnect and revision resets, unlike session stats.
    replace_one(server, '    @app.get("/health")', '''    traffic = dict.fromkeys((
        "v4_denied", "v4_busy", "v4_connected", "v4_ready", "v4_conditioning",
        "v4_conditioned", "v4_binary", "v4_offered", "v4_sent", "v4_session_errors"
    ), 0)
    traffic["v4_last_close"] = None

    @app.get("/health")''')
    replace_one(server, '**sp.counters()}', '**sp.counters(), **traffic, "v4_fed": live.frames_in}')
    replace_one(server, '                        **counters,', '                        **counters, **traffic,')
    for marker, key in (
        ('        if TOKEN and websocket.query_params.get("token", "") != TOKEN:', "denied"),
        ('        if live.busy and sid != live.active_sid and time.time() - live.last_msg < 6.0:', "busy"),
        ('                elif m.get("type") == "conditioning":', "conditioning"),
        ('        except Exception as e:\n            print("session ended:", e)', "session_errors"),
    ):
        first = marker.splitlines()[0]
        indent = first[:len(first)-len(first.lstrip())]
        replace_one(server, marker, first + f'\n{indent}    traffic["v4_{key}"] += 1' + marker[len(first):])
    for marker, key in (
        ("        live.busy = True", "connected"),
        ('                                              "info": {**info, "gpu_name": sysstats.gpu_name}}))', "ready"),
        ('                        if revision is None: break', "conditioned"),
        ('                data = msg.get("bytes")', "binary"),
        ('                    live.offer(data[8:], ts)', "offered"),
        ('                            sent += 1', "sent"),
    ):
        indent = "        " if key == "ready" else marker[:len(marker)-len(marker.lstrip())]
        increment = "int(data is not None)" if key == "binary" else "1"
        replace_one(server, marker, marker + f'\n{indent}traffic["v4_{key}"] += {increment}')
    replace_one(server, '                if msg["type"] == "websocket.disconnect":',
                '''                if msg["type"] == "websocket.disconnect":
                    traffic["v4_last_close"] = msg.get("code")''')
    # Check the sender even under continuous input; otherwise a failed sender
    # can leave a socket acknowledging frames indefinitely without any output.
    replace_one(server, """                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=1.)
                except TimeoutError:
                    if task.done():
                        error = task.exception()
                        if error: raise error
                        break""", """                if task.done():
                    task.result()
                    break
                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=1.)
                except asyncio.TimeoutError:""")


def prepare():
    record = json.loads((V2 / "BUILD.json").read_text())
    bundle = Path(record["bundle"]).resolve()
    if not bundle.is_relative_to((V2 / "bundle").resolve()):
        raise ValueError("Invalid V2 bundle path")
    model = ROOT / ".local/selfie.onnx"
    if sha256(model.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError("Unverified segmentation export")
    output = ROOT / ".local" / ("live-" + uuid.uuid4().hex[:10])
    output.mkdir()
    for rel, digest in record["source_sha256"].items():
        if rel.startswith("site/") and sha256((V2 / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"V2 frontend changed: {rel}")
    for rel, digest in record["sha256"].items():
        if not (rel in {"config.py", "engine.py", "launch.py", "server_h100.py", "switches.py", "stability.py"}
                or rel.startswith(("profiles/", "site/models/", "site/garments/", "site/mediapipe/"))
                or rel in {"v2_baseline/experiments/__init__.py",
                            *("v2_baseline/experiments/lower_gpu/" + f for f in
                              ("__init__.py", "config.py", "runtime.py", "offload.py", "prompt_cache.py"))}):
            continue
        source = (bundle / rel).resolve()
        if not source.is_relative_to(bundle) or sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid V2 input: {rel}")
        (output / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output / rel)
    for name in ("live_bridge.py", "async_mirror.py", "temporal.py", "tile_motion.py", "clothing.py"):
        shutil.copyfile(ROOT / name, output / name)
    shutil.copyfile(model, output / "selfie.onnx")
    server = output / "server_h100.py"
    instrument(server)
    replace_one(server, "from engine import StreamProcessor", "from live_bridge import StreamProcessor")
    replace_one(server, "    args = parse_args()", """    args = parse_args()
    if len(TOKEN) < 16:
        raise ValueError("V4 requires a private viewer token")""")
    replace_one(server, '"live_tryon_config.json"', '"v4_live_tryon_config.json"')
    replace_one(server, '"v2_h100_b200_match"', '"v4_temporal_tryon"')
    replace_one(server, "exact input snapshot; interpolated frames carry both source times",
                "V4: source_ts is displayed camera or original; garment_ts identifies FLUX input")
    replace_one(server, 'time.perf_counter() - meta["published_at"]',
                'time.perf_counter() - meta["v4_published_at"]')
    # Uvicorn logs the full WebSocket query at INFO even with access logs disabled.
    replace_one(server, "ws_per_message_deflate=False",
                'log_level="warning", access_log=False, ws_per_message_deflate=False')
    launch = output / "launch.py"
    for before, after in (('ROOT / "site" / "dist"', 'ROOT / "site"'),
                          ('ROOT.parent / "project"', 'ROOT / "v2_baseline"'),
                          ('"/models/v2-b200match-cache"', '"/tmp/v4-temporal-cache"'),
                          ('default="paced"', 'default="immediate_original"'),
                          ('default="sync"', 'default="on_demand"'),
                          ("250), default=None", "250), default=0"),
                          ('"V2_RUN_ID"', '"V4_RUN_ID"')):
        replace_one(launch, before, after)
    replace_one(launch, '    if not args.run:', '''    if args.profile != "baseline" or args.scheduler_mode != "immediate_original":
        ap.error("V4 requires baseline with immediate_original")
    if not args.run:''')
    with TemporaryDirectory(dir=ROOT / ".local") as temp:
        build_site(Path(temp), output / "site")
    return output


if __name__ == "__main__":
    print("Local V4 bundle:", prepare())
