// Per-session tuning knobs from the page address, so several settings can be
// compared on ONE running server without reloading the model. Pure parsing and
// validation; out-of-range values are rejected (listed, not silently clamped).
// Defaults (absent parameters) leave the 9 December behaviour untouched.

export type Overrides = {
  /** Crossfade length in ms for drawing new AI frames; also disables adaptive blending. */
  fade?: number;
  /** Floor for the adaptive camera upload JPEG quality. */
  jpegmin?: number;
  /** Camera frames in flight to the server. */
  inflight?: number;
  /** Server frame pacing for this session. */
  pacing?: "paced" | "immediate_original";
  /** Flicker filter: share of the previous garment kept where confident (0 = off .. 0.15). */
  stability?: number;
};

export const FADE_CHOICES = [0, 80, 150, 250] as const;
export const JPEGMIN_RANGE = { min: 0.5, max: 0.8 } as const;
export const INFLIGHT_RANGE = { min: 2, max: 6 } as const;
export const PACING_CHOICES = ["paced", "immediate_original"] as const;
export const STABILITY_RANGE = { min: 0, max: 0.15 } as const;

export type ParsedOverrides = { values: Overrides; rejected: string[] };

/** Parse ?fade=&jpegmin=&inflight=&pacing= from a query string. */
export function parseOverrides(search: string): ParsedOverrides {
  const params = new URLSearchParams(search);
  const values: Overrides = {};
  const rejected: string[] = [];

  const fade = params.get("fade");
  if (fade !== null) {
    const v = Number(fade);
    if ((FADE_CHOICES as readonly number[]).includes(v)) values.fade = v;
    else rejected.push(`fade=${fade} (choose ${FADE_CHOICES.join("/")})`);
  }
  const jpegmin = params.get("jpegmin");
  if (jpegmin !== null) {
    const v = Number(jpegmin);
    if (Number.isFinite(v) && v >= JPEGMIN_RANGE.min && v <= JPEGMIN_RANGE.max) values.jpegmin = v;
    else rejected.push(`jpegmin=${jpegmin} (${JPEGMIN_RANGE.min}..${JPEGMIN_RANGE.max})`);
  }
  const inflight = params.get("inflight");
  if (inflight !== null) {
    const v = Number(inflight);
    if (Number.isInteger(v) && v >= INFLIGHT_RANGE.min && v <= INFLIGHT_RANGE.max) values.inflight = v;
    else rejected.push(`inflight=${inflight} (integer ${INFLIGHT_RANGE.min}..${INFLIGHT_RANGE.max})`);
  }
  const pacing = params.get("pacing");
  if (pacing !== null) {
    if ((PACING_CHOICES as readonly string[]).includes(pacing)) values.pacing = pacing as Overrides["pacing"];
    else rejected.push(`pacing=${pacing} (choose ${PACING_CHOICES.join("/")})`);
  }
  const stability = params.get("stability");
  if (stability !== null) {
    const v = Number(stability);
    if (Number.isFinite(v) && v >= STABILITY_RANGE.min && v <= STABILITY_RANGE.max) values.stability = v;
    else rejected.push(`stability=${stability} (${STABILITY_RANGE.min}..${STABILITY_RANGE.max})`);
  }
  return { values, rejected };
}

/** One line for the bench panel, e.g. "fade=80 inflight=6" or "none". */
export function describeOverrides(parsed: ParsedOverrides): string {
  const active = Object.entries(parsed.values).map(([k, v]) => `${k}=${v}`).join(" ") || "none";
  return parsed.rejected.length ? `${active} | rejected: ${parsed.rejected.join(", ")}` : active;
}
