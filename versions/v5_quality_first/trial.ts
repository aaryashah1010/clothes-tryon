export const phases = [
  { name: "baseline_1", mode: "baseline", sec: 20 },
  { name: "v5", mode: "v5", sec: 20 },
  { name: "baseline_2", mode: "baseline", sec: 20 },
] as const;

type Mode = typeof phases[number]["mode"];
type Identity = { epoch: number; conditioning_revision: number; v5_mode: Mode };

export class Trial {
  index = 0;
  started: number | null = null;
  lastDraw: number | null = null;
  revision = 0;
  epoch = 0;
  corrected = false;
  outcome = "incomplete";

  constructor(public requestedAt: number) {}

  get phase() { return phases[this.index]!; }

  confirm(mode: Mode, revision: number, epoch: number) {
    if (this.revision || mode !== this.phase.mode || (this.epoch && this.epoch !== epoch)) return false;
    this.revision = revision;
    this.epoch = epoch;
    return true;
  }

  draw(meta: Identity, now: number, applied: boolean) {
    if (!this.revision || meta.epoch !== this.epoch || meta.conditioning_revision !== this.revision ||
        meta.v5_mode !== this.phase.mode) return false;
    this.started ??= now;
    this.lastDraw = now;
    if (meta.v5_mode === "v5" && applied) this.corrected = true;
    return true;
  }

  tick(now: number) {
    if (this.started === null) {
      if (now - this.requestedAt < 15000) return "waiting";
      this.outcome = "no_confirmed_draw";
      return "stop";
    }
    if (now - this.lastDraw! > 3000) {
      this.outcome = "output_stalled";
      return "stop";
    }
    if (now - this.started < this.phase.sec * 1000) return "running";
    if (this.index === phases.length - 1) {
      this.outcome = this.corrected ? "complete" : "no_v5_corrections";
      return "stop";
    }
    this.index++;
    this.started = this.lastDraw = null;
    this.revision = 0;
    this.requestedAt = now;
    return "switch";
  }
}
