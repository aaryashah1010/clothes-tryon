"""Build a separate V5 server + website from verified local inputs. Never deploy."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from stage import ROOT, replace, stage
from prompt_policy import POLICY_ID, PROMPT_MAX_CHARS, WAIST_GUARD


V2 = ROOT.parent / "v2_h100/b200_match"
NODE = ROOT.parents[1] / "site/node_modules"
BUILD_HASH = "633b45a2332050c48ce1c97dab13131b6dfebb174fa540879163075d81d57cfc"


def edit(path, changes):
    text = path.read_text(encoding="utf-8")
    for before, after in changes:
        text = replace(text, before, after)
    if path.suffix == ".py":
        compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8")


def server_files(out):
    edit(out / "launch.py", [
        ('ROOT / "site" / "dist"', 'ROOT / "site"'),
        ('ROOT.parent / "project"', 'ROOT / "v2_baseline"'),
        ('Path("/models/v2-b200match-cache")', 'Path("/tmp/v5-quality-cache")'),
        ('"V2_RUN_ID"', '"V5_RUN_ID"'),
        ('default="sync"', 'default="on_demand"'),
        ('250), default=None', '250), default=0'),
        ('    profile = load_profile(args.profile)', '''    if args.profile != "baseline" or args.scheduler_mode != "paced":
        ap.error("V5 comparison requires baseline with paced interpolation")
    profile = load_profile(args.profile)'''),
        ('"switches": switches, "gpu_started": False,', '''"switches": switches, "gpu_started": False,
            "fade_default": args.fade_default, "comparison": ["baseline", "v5"],'''),
    ])
    server = out / "server_h100.py"
    text = server.read_text(encoding="utf-8")
    display = text[text.index('                elif m.get("type") == "display":'):
                   text.index('                elif m.get("type") == "pose_need":')]
    edit(server, [
        ("import numpy as np", "import numpy as np\n\nfrom quality import REASONS\nfrom prompt_policy import guard_prompt"),
        ('"live_tryon_config.json"', '"v5_quality_config.json"'),
        ('"v2_h100_b200_match"', '"v5_quality_first", "prompt_policy": ' + json.dumps(POLICY_ID)),
        ('cfg["default_prompt"] = DEFAULT_PROMPT', 'cfg["default_prompt"] = guard_prompt(DEFAULT_PROMPT)'),
        ('sp.set_prompt(DEFAULT_PROMPT)', 'sp.set_prompt(guard_prompt(DEFAULT_PROMPT))'),
        ("    args = parse_args()", '''    args = parse_args()
    if len(TOKEN) < 16:
        raise ValueError("V5 requires a private viewer token")'''),
        ('    sp = StreamProcessor(cfg_path)', '''    if (os.environ.get("V2_H100_PROFILE", "baseline") != "baseline"
            or json.loads(os.environ.get("V2_B200_SWITCHES") or "{}").get("scheduler_mode", "paced") != "paced"):
        raise ValueError("V5 requires baseline and paced interpolation")
    sp = StreamProcessor(cfg_path)'''),
        ("ws_per_message_deflate=False", 'log_level="warning", access_log=False, ws_per_message_deflate=False'),
        ('''                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=1.)
                except TimeoutError:
                    if task.done():
                        error = task.exception()
                        if error: raise error
                        break''', '''                if task.done():
                    task.result()
                    break
                try:
                    msg = await asyncio.wait_for(websocket.receive(), timeout=1.)
                except asyncio.TimeoutError:'''),
        # Camera JPEGs can be in the slot or decoding during a mode change.
        ("ts, time.perf_counter(), self.sp.session_epoch)", """ts, time.perf_counter(), self.sp.session_epoch,
                         self.sp.state.requested_revision.value)"""),
        ("jpeg, ts, arrived, epoch = item", "jpeg, ts, arrived, epoch, revision = item"),
        ("self.feed(jpeg, ts, epoch)", "self.feed(jpeg, ts, epoch, revision)"),
        ("ts: float, epoch: int) -> None:", "ts: float, epoch: int, revision: int) -> None:"),
        ("            if not self.sp.offer_frame", """            if revision != self.sp.state.requested_revision.value:
                return
            if not self.sp.offer_frame"""),
        ("def set_conditioning(self, b64, prompt, expected_session_id):",
         "def set_conditioning(self, b64, prompt, expected_session_id, mode):"),
        ("str(prompt or DEFAULT_PROMPT)[:600])", "str(prompt or DEFAULT_PROMPT)[:600], mode)"),
        ('m.get("text", ""), my_id)', 'm.get("text", ""), my_id, m.get("mode"))'),
        ('"request_id": m.get("request_id"), "revision": revision,',
         '"request_id": m.get("request_id"), "revision": revision, "mode": m["mode"],'),
        (display, '''                elif m.get("type") == "display":
                    await websocket.send_text(json.dumps({"type": "error",
                        "message": "Use the V5 comparison switch; pacing is fixed."}))
'''),
        ('                            encoded = json.dumps(meta,', '''                            meta["v5_mode"] = "v5" if meta["v5_strength"] else "baseline"
                            meta["v5_status"] = REASONS[int(meta["v5_reason"])]
                            encoded = json.dumps(meta,'''),
    ])


def website(site, out):
    for name in ("vite.config.mjs", "tsconfig.json", "src/vite-env.d.ts"):
        prefix = "../" if name.startswith("src/") else ""
        edit(site / name, [(prefix + "../../../../site/node_modules", NODE.as_posix())])
    src = site / "src"
    # The worker prepends its waist rule to every conditioning prompt, including
    # custom overrides. Reserve its space before garment-detail truncation.
    edit(src / "core/config.ts", [
        ("export const PROMPT_MAX_CHARS = 600;",
         "// Space reserved for the V5 server/worker waist-accessory instruction.\n"
         f"export const PROMPT_MAX_CHARS = {PROMPT_MAX_CHARS - len(WAIST_GUARD) - 1};"),
    ])
    edit(src / "core/prompts.ts", [
        ("Keep face, pose and background unchanged.",
         "Keep trousers, waistband, face, pose and background unchanged."),
        ("preserve its neckline, buttons, zip, belt and overlap.",
         "preserve its neckline, buttons, zip and overlap."),
    ])
    shutil.copyfile(ROOT / "comparison.ts", src / "comparison.ts")
    shutil.copyfile(ROOT / "trial.ts", src / "trial.ts")
    edit(site / "share.html", [("Guided benchmark (44 s)", "Compare baseline / V5 / baseline (3 x 20 s)")])
    edit(src / "bench.ts", [
        ('?? "done"', '?? "switching"'),
        ('private lagReport(): Record', 'private lagReport(phase?: string): Record'),
        ('pick(["move", "hands"])', 'pick([phase ?? ""])'),
        ('measured_lag_from_video: this.lagReport(),', '''measured_lag_from_video: this.guided
        ? { by_phase: Object.fromEntries(this.phases.map(p => [p.name, this.lagReport(p.name)])) }
        : this.lagReport(),'''),
        ('const a = smooth(region.map', '''const interval = (this.frameT[region.at(-1)!]! - this.frameT[region[0]!]!) / (region.length - 1);
    const a = smooth(region.map'''),
        ('r.lag * frameMs', 'r.lag * interval'),
        ('round(frameMs, 1)', 'round(interval, 1)'),
    ])
    edit(site / "share.html", [('<div id="live-options">', '''<div id="live-options">
          <button class="btn btn-primary btn-small" id="compare-mode" type="button" disabled>Try V5 stabilization</button>
          <p id="compare-status" class="status-line" role="status"></p>''')])
    store = ("fynd-studio-v2-h100-latency", "fynd-studio-v5-h100-latency")
    edit(src / "share.ts", [store, ("fynd-studio-v2-h100-share", "fynd-studio-v5-h100-share")])
    edit(src / "services/protocol.ts", [
        ('type: "conditioning";', 'type: "conditioning"; mode: "baseline" | "v5";'),
        ('type: "conditioning_ok";', 'type: "conditioning_ok"; mode: "baseline" | "v5";'),
        ('if (meta.source_ts <= 0', '''if (!["baseline", "v5"].includes(meta.v5_mode) || typeof meta.v5_status !== "string" ||
        meta.interpolation_count !== 4 || meta.source_ts <= 0'''),
    ])
    edit(src / "v2Metrics.ts", [
        ("export type FrameMeta = {", '''export type FrameMeta = {
  generated_at: number; published_at: number; input_arrival: number;
  phase?: string; arrival?: number; decodeStart?: number; decoded?: number;
  v5_mode: "baseline" | "v5"; v5_status: string;'''),
        ('      output_seq: meta.output_seq,', '''      phase: meta.phase, interpolation_index: meta.interpolation_index,
      server_input_to_batch_ms: (meta.generated_at - meta.input_arrival) * 1000,
      scheduler_delay_ms: (meta.published_at - meta.generated_at) * 1000,
      capture_to_receive_ms: meta.arrival! - newest,
      decode_queue_ms: meta.decodeStart! - meta.arrival!,
      jpeg_decode_ms: meta.decoded! - meta.decodeStart!,
      decoded_to_draw_ms: now - meta.decoded!,
      output_seq: meta.output_seq,'''),
        ("conditioning_revision: meta.conditioning_revision, original, blending,",
         "conditioning_revision: meta.conditioning_revision, mode: meta.v5_mode, filter: meta.v5_status, original, blending,"),
        ("fynd-v2-h100-latency-1", "fynd-v5-comparison-2"),
        ("      samples: this.samples };", """      comparison: (["baseline", "v5"] as const).map(mode => {
        const draws = this.samples.filter(s => s.mode === mode);
        const sources = new Map(draws.map(s => [`${s.epoch}:${s.generated_seq}`, s]));
        const decisions: Record<string, number> = {};
        for (const source of sources.values()) {
          const reason = String(source.filter);
          decisions[reason] = (decisions[reason] ?? 0) + 1;
        }
        return { mode, first_draws: draws.length, interpolated_draws: draws.filter(s => !s.original).length,
          distinct_generations_seen: sources.size, filter_decisions: decisions };
      }),
      timing_by_phase: Object.fromEntries([...new Set(this.samples.map(s => s.phase))].map(phase => {
        const rows = this.samples.filter(s => s.phase === phase);
        const timings = ["server_input_to_batch_ms", "scheduler_delay_ms", "capture_to_receive_ms",
          "decode_queue_ms", "jpeg_decode_ms", "decoded_to_draw_ms", "source_age_max_ms"];
        return [phase, Object.fromEntries(timings.map(key => [key, summary(rows.map(s => Number(s[key])))]))];
      })),
      samples: [...this.samples] };"""),
    ])
    live = src / "livegpu.ts"
    text = live.read_text(encoding="utf-8")
    overrides = text[text.index("      if (overrides.values.pacing !== undefined"):
                     text.index("      v2Metrics.reset();")]
    old_phases = text[text.index("function runPhases()"):text.index("let lastFiles:")]
    edit(live, [
        store,
        ('import { BenchSession, GUIDED_PHASES,', '''import { Trial, phases } from "./trial";
import { BenchSession,'''),
        ('let phaseTimer = 0;', '''let trial: Trial | null = null;
let trialRequest = 0;
let transitioning = false;
let phaseTimer = 0;'''),
        ('  const version = ++garmentSendVersion;', '''  if (trial && !finishing && trialRequest !== garmentSendVersion + 1) {
    trial.outcome = "conditioning_changed";
    void finishSession();
  }
  transitioning = transitioning || !!latestAi;
  const version = ++garmentSendVersion;'''),
        ('  if (!latestAi || gateCamera) {', '''  if (transitioning && !latestAi) {
    // Never present the camera or an old garment as the new result.
    ctx.restore();
    ctx.fillStyle = "#18202b";
    ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "#fff";
    ctx.font = "bold 20px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Updating try-on...", W / 2, H / 2);
    return;
  }
  if (!latestAi || gateCamera) {'''),
        ('    lastDisplayedAi = latestAi.bmp;', '''    transitioning = false;
    lastDisplayedAi = latestAi.bmp;'''),
        ('  cameraGeneration++;\n  resultFence.invalidate();', '''  transitioning = false;
  cameraGeneration++;
  resultFence.invalidate();'''),
        ('let pendingResult: { data:', 'let pendingResult: { arrival: number; data:'),
        ('pendingResult = { data, generation:', 'pendingResult = { data, arrival: performance.now(), generation:'),
        ('await drawResult(next.data, next.generation)', 'await drawResult(next.data, next.generation, next.arrival)'),
        ('function drawResult(data: ArrayBuffer, generation: number)', 'function drawResult(data: ArrayBuffer, generation: number, arrival: number)'),
        ('  frameMetadata.set(bmp, meta);', '''  Object.assign(meta, { arrival, decodeStart: t0, decoded: performance.now() });
  frameMetadata.set(bmp, meta);'''),
        ('  session = new BenchSession(guided, GUIDED_PHASES, {', '''  if (guided && (fakeMode || ws?.readyState !== WebSocket.OPEN)) return;
  v2Metrics.reset();
  serverStats = {};
  session = new BenchSession(guided, phases.map(p => ({ ...p, label: p.name })), {'''),
        ('  session.addSample({', '''  if (session.guided && session.phaseIdx < 0) return;
  session.addSample({'''),
        ('  sessionSample();\n    const blob = await recorder?.stop();', '''  if (!s.guided) sessionSample();
    const blob = await recorder?.stop();'''),
        ('  session?.addResult(ageMs);', '''  if (!finishing) session?.addResult(ageMs);'''),
        ('  clearTimeout(phaseTimer);', '  clearInterval(phaseTimer);'),
        ('  const label = `t=${session.elapsed()', '''  const visible = transitioning ? "SWITCHING" : gateCamera || !latestAi ? "CAMERA" : compare.displayed();
  const label = `${visible}  t=${session.elapsed()'''),
        ('  btnRecord.disabled = !connected || (!!session && session.guided);', '  btnRecord.disabled = !connected || finishing;'),
        ('session && !session.guided ? "Stop and save"', 'session ? "Stop and save"'),
        (old_phases, (ROOT / "guided.ts.inc").read_text(encoding="utf-8") + "\n"),
        ('  const s = session;\n  clearInterval(sampleTimer);', '''  const s = session;
  const outcome = trial?.outcome;
  const performanceReport = v2Metrics.report(v2Policy, serverStats, reportExtras());
  trial = null;
  compare.lock(false);
  lockGarments(false);
  clearInterval(sampleTimer);'''),
        ('      v2_performance: v2Metrics.report(v2Policy, serverStats, reportExtras()),',
         '      comparison_outcome: outcome, v2_performance: performanceReport,'),
        ('      `Done. If the files', '''      (outcome && outcome !== "complete" ? `Comparison not validated: ${outcome}. ` : "") +
      `Done. If the files'''),
        ('    session?.event("ws_close",', '''    if (session) void finishSession();
    session?.event("ws_close",'''),
        ("import { HoldBudget", 'import { comparison } from "./comparison";\nimport { HoldBudget'),
        ("let garmentSendVersion = 0;", """let garmentSendVersion = 0;
const compare = comparison(sendGarment);"""),
        ("  const version = ++garmentSendVersion;", """  const version = ++garmentSendVersion;
  compare.pending();
  encodeTs.clear();
  encoding = false;
  lastDisplayedAi = null;"""),
        ('type: "conditioning", text, image,', 'type: "conditioning", mode: compare.requested(), text, image,'),
        ("if (!resultFence.acknowledge(m.revision, m.epoch)) return;", """if (m.mode !== compare.requested() || !resultFence.acknowledge(m.revision, m.epoch)) return;
      compare.confirm(m.mode);
      if (trial && !trial.confirm(m.mode, m.revision, m.epoch)) {
        trial.outcome = "unexpected_confirmation";
        void finishSession();
      }
      session?.event("comparison", { mode: m.mode, revision: m.revision, epoch: m.epoch });"""),
        ("if (!meta || ticket === null)", "if (!meta || meta.v5_mode !== compare.active() || ticket === null)"),
        ("if (provenance) v2Metrics.display", """if (provenance) {
      compare.drawn(provenance.v5_status);
      if (trial && session) {
        const first = trial.started === null;
        if (!trial.draw(provenance, now, !!provenance.stability_applied)) return;
        if (first) {
          session.phaseIdx = trial.index;
          session.event("phase", trial.phase.name);
          sampleBase = { results: resultTotal, sent: clientSent, skipped: clientSkipped };
          clearInterval(sampleTimer);
          sampleTimer = window.setInterval(sessionSample, 1000);
          prevAi = prevCam = null;
        }
      }
      provenance.phase = session?.phaseName() ?? "preview";
    }
    if (provenance && !finishing) v2Metrics.display"""),
        ('serverInfo.protocol !== "fynd-v2-frame-1"', 'serverInfo.protocol !== "fynd-v2-frame-1" || serverInfo.experiment !== "v5_quality_first"'),
        (overrides, """      compare.reset();
      serverStats = {};
"""),
        ("const overrides = parseOverrides(location.search);", """const overrides = parseOverrides(location.search);
for (const key of ["pacing", "stability"] as const) {
  if (overrides.values[key] !== undefined) overrides.rejected.push(`${key}: fixed by V5 comparison`);
  delete overrides.values[key];
}"""),
        ("function stopCamera(keepQueue = false) {", "function stopCamera(keepQueue = false) {\n  compare.reset();"),
        ("    inflight.clear();\n    if (queuedSessionsEnabled", "    compare.reset();\n    inflight.clear();\n    if (queuedSessionsEnabled"),
        ("Download H100 performance metrics", "Download V5 comparison metrics"),
        ("v2-h100-${v2Policy.name}", "v5-comparison-${v2Policy.name}"),
        ('["V2 profile",', '["V5 comparison profile",'),
        ("Open the V2 H100 experiment", "Open the V5 H100 experiment"),
    ])
    reacquire(live)
    steady(live)
    for script, args in (("typescript/bin/tsc", ["--noEmit", "-p", "tsconfig.json"]),
                         ("vite/bin/vite.js", ["build", "--config", "vite.config.mjs"])):
        subprocess.run(["node", str(NODE / script), *args], cwd=site, check=True)
    shutil.copytree(site / "dist", out / "site", dirs_exist_ok=True)


def steady(live):
    """V5.4 (opt-in with ?steady=1, off by default): a steadier camera picture.
    Less picture change between frames means less for the model to redraw
    differently each time: the JPEG floor (V2's ?jpegmin=) defaults to 0.8, so quality starts and stays at 0.8,
    and exposure / white balance are held where the camera had them, on devices
    that allow it. What was applied is written to the report, so a recording
    shows whether the lock took effect. Untested on a real GPU until a user
    approves a paid session."""
    edit(live, [
        ("let jpegQuality = 0.75; // reset on every Start", """const STEADY = new URLSearchParams(location.search).get("steady") === "1";
if (STEADY) overrides.values.jpegmin ??= 0.8; // V2's own ?jpegmin= floor, which also sets the starting quality
const steadyCamera: { requested: boolean; applied: string[]; unsupported: string[] } = { requested: STEADY, applied: [], unsupported: [] };
let jpegQuality = 0.75; // reset on every Start"""),
        ("    self.srcObject = stream;\n", """    if (STEADY) await holdCameraSteady(stream);
    self.srcObject = stream;
"""),
        ("async function openCamera(): Promise<boolean> {", """/** Freeze auto exposure / white balance at their current values, where the device lets us. */
async function holdCameraSteady(media: MediaStream): Promise<void> {
  const track = media.getVideoTracks()[0];
  if (!track?.getCapabilities) { steadyCamera.unsupported.push("capabilities"); return; }
  const caps = track.getCapabilities() as Record<string, unknown>;
  const now = track.getSettings() as Record<string, unknown>;
  const has = (key: string, value: string) => Array.isArray(caps[key]) && (caps[key] as string[]).includes(value);
  const advanced: Record<string, unknown>[] = [];
  if (has("exposureMode", "manual") && typeof now.exposureTime === "number") advanced.push({ exposureMode: "manual", exposureTime: now.exposureTime });
  else steadyCamera.unsupported.push("exposure");
  if (has("whiteBalanceMode", "manual") && typeof now.colorTemperature === "number") advanced.push({ whiteBalanceMode: "manual", colorTemperature: now.colorTemperature });
  else steadyCamera.unsupported.push("white_balance");
  for (const constraint of advanced) {
    try {
      await track.applyConstraints({ advanced: [constraint] } as MediaTrackConstraints);
      steadyCamera.applied.push(Object.keys(constraint)[0]!);
    } catch { steadyCamera.unsupported.push(Object.keys(constraint)[0]!); }
  }
}

async function openCamera(): Promise<boolean> {"""),
        ("    jpeg_quality_start: jpegQuality,", "    jpeg_quality_start: jpegQuality,\n    steady_camera: steadyCamera,"),
    ])


REACQUIRE_MS = 1500


def reacquire(live):
    """V5.3: a brief body-detection miss keeps the last try-on picture (labelled
    "re-acquiring") instead of showing the wearer's own clothes. Only a miss
    longer than REACQUIRE_MS, or one with no try-on picture yet, shows the
    camera. Every loss/recovery and its reason goes into the report."""
    edit(live, [
        ("let gateCamera = false; // show the plain camera: nobody properly in view", f"""let gateCamera = false; // show the plain camera: nobody properly in view
const REACQUIRE_MS = {REACQUIRE_MS};
let reacquireSince = 0;
let reacquireReason = "";
type Fallback = {{ reason: string; source_ts: number; start: number; end: number | null; camera_shown: boolean }};
const fallbackLog: Fallback[] = [];"""),
        ('    gateCamera = true;\n    setGateHint(pr.ok === "close"', '''    const lostAt = performance.now();
    if (!reacquireSince) {
      reacquireSince = lostAt;
      reacquireReason = pr.ok;
      fallbackLog.push({ reason: pr.ok, source_ts: ts, start: lostAt, end: null, camera_shown: false });
      session?.event("presence_lost", { reason: pr.ok, source_ts: ts });
    }
    gateCamera = !lastDisplayedAi || lostAt - reacquireSince > REACQUIRE_MS;
    const lost = fallbackLog.at(-1);
    if (gateCamera && lost && !lost.camera_shown) {
      lost.camera_shown = true;
      session?.event("camera_fallback", { reason: pr.ok, after_ms: Math.round(lostAt - reacquireSince) });
    }
    setGateHint(pr.ok === "close"'''),
        ("  gateCamera = false;\n  const { bottom } = activeGarments();", '''  if (reacquireSince) {
    const back = performance.now();
    const lost = fallbackLog.at(-1);
    if (lost) lost.end = back;
    session?.event("presence_recovered", { reason: reacquireReason, after_ms: Math.round(back - reacquireSince) });
    reacquireSince = 0;
  }
  gateCamera = false;
  const { bottom } = activeGarments();'''),
        ("  ctx.restore();\n  if (latestAi && !gateCamera && lastDisplayedAi !== latestAi.bmp) {", '''  ctx.restore();
  if (reacquireSince && !gateCamera) {
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(0, H - 34, W, 34);
    ctx.fillStyle = "#fff";
    ctx.font = "bold 16px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Re-acquiring you - keep your shoulders in view", W / 2, H - 12);
    ctx.textAlign = "start";
  }
  if (latestAi && !gateCamera && lastDisplayedAi !== latestAi.bmp) {'''),
        ('gateCamera || !latestAi ? "CAMERA" : compare.displayed()',
         'gateCamera || !latestAi ? "CAMERA" : reacquireSince ? "REACQUIRING" : compare.displayed()'),
        ("    overrides_requested: { ...overrides.values },", '''    reacquire_ms: REACQUIRE_MS,
    presence_fallbacks: fallbackLog.map(f => ({ ...f, start: Math.round(f.start),
      end: f.end === null ? null : Math.round(f.end) })),
    overrides_requested: { ...overrides.values },'''),
        ("  serverStats = {};\n  session = new BenchSession(", "  serverStats = {};\n  fallbackLog.length = 0;\n  session = new BenchSession("),
        ("  presenceLog.length = 0;\n  gateCamera = false;", "  presenceLog.length = 0;\n  reacquireSince = 0;\n  gateCamera = false;"),
    ])


def copy_checked(root, name, digest, target):
    source = (root / name).resolve()
    if not source.is_relative_to(root.resolve()) or sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid V2 input: {name}")
    dest = target / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def build():
    record = (V2 / "BUILD.json").read_bytes()
    if sha256(record).hexdigest() != BUILD_HASH:
        raise ValueError("Review the new V2 manifest before building")
    manifest = json.loads(record)
    bundle = Path(manifest["bundle"]).resolve()
    if not bundle.is_relative_to((V2 / "bundle").resolve()):
        raise ValueError("Unexpected input directory")
    out = stage()
    required = {"server_h100.py", "switches.py", "config.py", "launch.py",
                "v2_baseline/experiments/__init__.py"}
    required.update("v2_baseline/experiments/lower_gpu/" + name + ".py"
                    for name in ("__init__", "config", "runtime", "offload", "prompt_cache"))
    for name, digest in manifest["sha256"].items():
        if name in required or name.startswith(("site/garments/", "site/mediapipe/", "site/models/")):
            copy_checked(bundle, name, digest, out)
    server_files(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        for name, digest in manifest["source_sha256"].items():
            if name.startswith("site/") and not name.endswith(".test.ts"):
                copy_checked(V2, name, digest, Path(tmp))
        website(Path(tmp) / "site", out)
    hashes = {p.relative_to(out).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in out.rglob("*") if p.is_file()}
    (out / "manifest.json").write_text(json.dumps(hashes, indent=2))
    return out


if __name__ == "__main__":
    print("Local V5 comparison package:", build())
