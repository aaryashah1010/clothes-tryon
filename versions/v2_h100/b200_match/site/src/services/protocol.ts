import type { FrameMeta } from "../v2Metrics";
import type { Landmark } from "../pose";

// The messages between the page and the GPU server, typed in one place. No page, no socket: builders and parsers only.

// ---- page -> server ----
export type ClientMessage =
  | { type: "conditioning"; text: string; image: string; request_id: number }
  | { type: "prompt"; text: string }
  | { type: "garment"; image: string }
  | { type: "pose_need"; value: boolean }
  | { type: "display"; scheduler_mode?: "paced" | "immediate_original"; temporal_strength?: number }
  | { type: "ping"; t: number };

export const encodeMessage = (m: ClientMessage): string => JSON.stringify(m);

/** A camera frame: 8 bytes (the capture time, float64 little-endian) followed by the JPEG. */
export function cameraPacket(ts: number, jpeg: ArrayBuffer): Blob {
  const head = new ArrayBuffer(8);
  new DataView(head).setFloat64(0, ts, true);
  return new Blob([head, jpeg]);
}

// ---- server -> page ----
export type ServerMessage =
  | { type: "ready"; width?: number; height?: number; info?: Record<string, unknown> }
  | { type: "conditioning_ok"; request_id: number; revision: number; epoch: number }
  | { type: "ack"; ts: number }
  | { type: "stats"; [key: string]: unknown }
  | { type: "pong"; t: number; server_time?: number }
  | { type: "display_ok"; scheduler_mode?: string; temporal_strength?: number }
  | { type: "busy" }
  | { type: "error"; message?: string }
  | { type: "unknown"; [key: string]: unknown };

const KNOWN = new Set(["ready", "ack", "stats", "pong", "busy", "error", "conditioning_ok", "display_ok"]);

export function parseServerMessage(text: string): ServerMessage {
  const m = JSON.parse(text) as Record<string, unknown>;
  return (KNOWN.has(String(m.type)) ? m : { ...m, type: "unknown" }) as ServerMessage;
}

/**
 * An AI picture: 8 bytes capture time (the camera moment it was made from), then, when the server sends the body pose,
 * a uint32 byte count and that many bytes of float32 (x, y, z, visibility) per landmark, then the JPEG.
 * pose: undefined = the server didn't look (the browser has to), null = it looked and found nobody.
 */
export type ResultPacket = { ts: number; pose: Landmark[] | null | undefined; jpeg: ArrayBuffer; meta?: FrameMeta };

export function parseResultPacket(data: ArrayBuffer, serverPose: boolean): ResultPacket {
  const view = new DataView(data);
  if (data.byteLength >= 12 && view.getUint32(0, true) === 0x00325646) {
    const headerBytes = view.getUint32(4, true), poseBytes = view.getUint32(8, true);
    if (headerBytes > 8192 || poseBytes > 528 || poseBytes % 16 || 12 + headerBytes + poseBytes >= data.byteLength) {
      throw new Error("Malformed V2 frame");
    }
    const meta = JSON.parse(new TextDecoder().decode(data.slice(12, 12 + headerBytes))) as FrameMeta;
    for (const key of ["source_ts", "previous_source_ts", "source_oldest_ts", "previous_source_oldest_ts",
                       "pipeline_ms", "interpolation_ms", "stability_ms", "stability_applied"] as const) {
      if (!Number.isFinite(meta[key]) || meta[key] < 0) throw new Error("Invalid V2 source metadata");
    }
    for (const key of ["input_seq", "previous_input_seq", "epoch", "conditioning_revision",
                       "output_seq", "generated_seq", "interpolation_count", "interpolation_index"] as const) {
      if (!Number.isSafeInteger(meta[key]) || meta[key] < 0) throw new Error("Invalid V2 sequence metadata");
    }
    if (meta.source_ts <= 0 || meta.previous_source_ts <= 0 || meta.source_oldest_ts <= 0 ||
        meta.source_oldest_ts > meta.source_ts || meta.previous_source_oldest_ts <= 0 ||
        meta.previous_source_oldest_ts > meta.previous_source_ts || meta.previous_source_ts > meta.source_ts ||
        ![0, 1].includes(meta.stability_applied) || ![2, 4].includes(meta.interpolation_count) ||
        meta.interpolation_index >= meta.interpolation_count) {
      throw new Error("Invalid V2 interpolation metadata");
    }
    const pose: Landmark[] = [];
    const poseAt = 12 + headerBytes;
    const floats = new DataView(data, poseAt, poseBytes);
    for (let i = 0; i < poseBytes; i += 16) pose.push({ x: floats.getFloat32(i, true),
      y: floats.getFloat32(i + 4, true), z: floats.getFloat32(i + 8, true), visibility: floats.getFloat32(i + 12, true) });
    if (pose.some(p => ![p.x, p.y, p.z, p.visibility].every(Number.isFinite))) throw new Error("Invalid V2 pose");
    const original = meta.interpolation_index + 1 === meta.interpolation_count;
    return { ts: original ? (meta.source_oldest_ts || meta.source_ts) : Math.min(meta.source_oldest_ts || meta.source_ts, meta.previous_source_oldest_ts || meta.previous_source_ts || meta.source_ts),
      pose: serverPose ? (pose.length ? pose : null) : undefined,
      jpeg: data.slice(poseAt + poseBytes), meta };
  }
  if (data.byteLength <= 8 || (serverPose && data.byteLength <= 12)) throw new Error("Truncated frame");
  const ts = view.getFloat64(0, true);
  if (!Number.isFinite(ts) || ts <= 0) throw new Error("Invalid legacy timestamp");
  let jpegAt = 8;
  let pose: Landmark[] | null | undefined;
  if (serverPose) {
    const n = view.getUint32(8, true);
    if (n > 528 || n % 16 || 12 + n >= data.byteLength) throw new Error("Invalid legacy pose length");
    pose = null;
    if (n) {
      const f = new Float32Array(data.slice(12, 12 + n));
      pose = [];
      for (let i = 0; i + 3 < f.length; i += 4) pose.push({ x: f[i]!, y: f[i + 1]!, z: f[i + 2]!, visibility: f[i + 3]! });
    }
    jpegAt = 12 + n;
  }
  return { ts, pose, jpeg: data.slice(jpegAt) };
}

/** The WebSocket address for a server base address and token (http -> ws, https -> wss). */
export function serverSocketUrl(base: string, token: string): string {
  const u = new URL(base.trim());
  u.protocol = u.protocol === "http:" ? "ws:" : "wss:";
  u.pathname = u.pathname.replace(/\/+$/, "") + "/ws";
  u.searchParams.set("token", token);
  return u.toString();
}
