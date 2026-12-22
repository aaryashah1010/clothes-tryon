export type FrameMeta = {
  source_ts: number; previous_source_ts: number; source_oldest_ts: number; previous_source_oldest_ts: number; input_seq: number; previous_input_seq: number;
  epoch: number; conditioning_revision: number; generated_seq: number; output_seq: number;
  interpolation_index: number; interpolation_count: number; pipeline_ms: number;
  interpolation_ms: number; stability_ms: number; stability_applied: number;
};
export type DisplayPolicy = { name: string; hold_max_ms: number; blend_max_ms: number;
  adaptive_blend: boolean; max_inflight: number; interpolation_exponent: number; temporal_strength: number };
// B200-match: the default display policy is the B200-style baseline profile.
export const defaultPolicy: DisplayPolicy = { name: "baseline", hold_max_ms: 700, blend_max_ms: 250,
  adaptive_blend: true, max_inflight: 4, interpolation_exponent: 2, temporal_strength: 0 };
export function displayPolicy(value: unknown): DisplayPolicy {
  const p = value as DisplayPolicy;
  if (!p || !["baseline", "latency", "latency_4x", "stability"].includes(p.name) ||
      !Number.isFinite(p.hold_max_ms) || p.hold_max_ms < 0 || p.hold_max_ms > 700 ||
      !Number.isFinite(p.blend_max_ms) || p.blend_max_ms < 0 || p.blend_max_ms > 250 ||
      typeof p.adaptive_blend !== "boolean" || !Number.isFinite(p.temporal_strength) ||
      p.temporal_strength < 0 || p.temporal_strength > .15 ||
      ![2, 4].includes(p.max_inflight) || ![1, 2].includes(p.interpolation_exponent)) {
    throw new Error("Invalid V2 H100 display profile");
  }
  return p;
}
const summary = (values: number[]) => {
  const s = values.filter(Number.isFinite).sort((a, b) => a - b);
  const at = (p: number) => s.length ? Math.round(s[Math.min(s.length - 1, Math.floor((s.length - 1) * p))]!) : null;
  return { samples: s.length, p50: at(.5), p95: at(.95) };
};
export class V2Metrics {
  private started = performance.now();
  private ageMin: number[] = [];
  private ageMax: number[] = [];
  private exactOriginal: number[] = [];
  private displayGap: number[] = [];
  private lastDraw: number | null = null;
  private lastKey = "";
  private samples: Record<string, unknown>[] = [];
  private holdStarted: number | null = null;
  private holds: number[] = [];
  dropped = { stale_conditioning: 0, decode_replaced: 0, malformed: 0 };
  reset() { this.started = performance.now(); this.ageMin = []; this.ageMax = [];
    this.exactOriginal = []; this.displayGap = []; this.lastDraw = null; this.lastKey = "";
    this.samples = []; this.holdStarted = null; this.holds = [];
    this.dropped = { stale_conditioning: 0, decode_replaced: 0, malformed: 0 }; }
  holding(held: boolean, now = performance.now()) {
    if (!Number.isFinite(now)) return;
    if (held && this.holdStarted === null) this.holdStarted = now;
    if (!held && this.holdStarted !== null) {
      this.holds.push(Math.max(0, now - this.holdStarted)); this.holdStarted = null;
      if (this.holds.length > 12000) this.holds.splice(0, 2000);
    }
  }
  display(meta: FrameMeta, now: number, blending: boolean) {
    const key = `${meta.epoch}:${meta.output_seq}`;
    if (key === this.lastKey) return;
    const original = meta.interpolation_index + 1 === meta.interpolation_count;
    const newest = meta.source_ts;
    const currentOldest = meta.source_oldest_ts ?? newest;
    const oldest = original ? currentOldest : Math.min(currentOldest, meta.previous_source_oldest_ts ?? meta.previous_source_ts ?? newest);
    if (![now, newest, oldest].every(Number.isFinite) || newest <= 0 || newest > now || oldest <= 0 || oldest > newest) return;
    this.lastKey = key;
    if (this.lastDraw !== null) this.displayGap.push(now - this.lastDraw);
    this.lastDraw = now;
    this.ageMin.push(now - newest); this.ageMax.push(now - oldest);
    // First draw of a non-interpolated result, with browser blending disabled.
    if (original && !blending && !meta.stability_applied) this.exactOriginal.push(now - newest);
    this.samples.push({ t_ms: Math.round(now - this.started), epoch: meta.epoch,
      output_seq: meta.output_seq, input_seq: meta.input_seq, generated_seq: meta.generated_seq,
      conditioning_revision: meta.conditioning_revision, original, blending,
      source_age_min_ms: Math.round(now - newest), source_age_max_ms: Math.round(now - oldest),
      pipeline_ms: meta.pipeline_ms, interpolation_ms: meta.interpolation_ms,
      stability_ms: meta.stability_ms, stability_applied: !!meta.stability_applied });
    // Bound RAM independently of session length; only numeric diagnostics, no images/tokens.
    if (this.samples.length > 12000) {
      this.samples.splice(0, 2000); this.ageMin.splice(0, 2000); this.ageMax.splice(0, 2000);
      this.exactOriginal.splice(0, Math.max(0, this.exactOriginal.length - 10000));
      this.displayGap.splice(0, Math.max(0, this.displayGap.length - 10000));
    }
  }
  report(profile: DisplayPolicy, server: Record<string, unknown>, extras: Record<string, unknown> = {}) {
    return { schema: "fynd-v2-h100-latency-1", profile, ...extras,
      summary: { original_capture_to_first_draw_ms: summary(this.exactOriginal),
        interpolated_source_age_min_ms: summary(this.ageMin), interpolated_source_age_max_ms: summary(this.ageMax),
        displayed_frame_gap_ms: summary(this.displayGap), guard_hold_ms: summary(this.holdStarted === null ? this.holds : [...this.holds.slice(-11999), Math.max(0, performance.now() - this.holdStarted)]) },
      generated_fps: server.generated_fps ?? null, generated_fps_method: server.generated_fps_method ?? null,
      delivered_fps: server.out_fps ?? null, dropped: { ...this.dropped },
      interpretation: "Original latency uses captured source timestamps at first unblended draw. Interpolated source ages are ranges. FPS is not an accuracy score. No images or credentials in this report.",
      samples: this.samples };
  }
}
