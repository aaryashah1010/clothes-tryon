import type { FrameMeta } from "./v2Metrics";

/** A decode ticket expires on reconnect, camera stop or garment change. */
export class ResultFence {
  private generation = 0;
  private pending = true;
  private revision = -1;
  private epoch = -1;
  private lastOutput = 0;
  invalidate() { this.generation++; this.pending = true; this.revision = this.epoch = -1; this.lastOutput = 0; }
  acknowledge(revision: number, epoch: number) {
    if (![revision, epoch].every(n => Number.isSafeInteger(n) && n > 0)) return false;
    this.revision = revision; this.epoch = epoch; this.pending = false; return true;
  }
  ticket(meta: FrameMeta | undefined): number | null {
    return !this.pending && meta && meta.epoch === this.epoch && meta.conditioning_revision === this.revision &&
      Number.isSafeInteger(meta.output_seq) && meta.output_seq > this.lastOutput ? this.generation : null;
  }
  accept(ticket: number, meta: FrameMeta) {
    if (ticket !== this.generation || this.ticket(meta) === null) return false;
    this.lastOutput = meta.output_seq; return true;
  }
}

/** One finite hold budget per continuous clothing-check failure. */
export class HoldBudget {
  private since: number | null = null;
  reset() { this.since = null; }
  shouldHold(bad: boolean, hasPrevious: boolean, now: number, limitMs: number) {
    if (!bad) { this.reset(); return false; }
    if (this.since === null) this.since = now;
    return hasPrevious && now - this.since < limitMs;
  }
}
