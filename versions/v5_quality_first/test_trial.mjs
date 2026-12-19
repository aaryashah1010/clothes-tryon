import assert from "node:assert/strict";
import test from "node:test";
import { Trial } from "./trial.ts";

const frame = (mode, revision) => ({ v5_mode: mode, epoch: 1, conditioning_revision: revision });

test("acknowledgement and stale frames cannot start the timer", () => {
  const trial = new Trial(0);
  assert.equal(trial.draw(frame("baseline", 1), 10, false), false);
  assert.equal(trial.confirm("v5", 1, 1), false);
  assert.ok(trial.confirm("baseline", 2, 1));
  assert.equal(trial.draw(frame("baseline", 1), 1000, false), false);
  assert.equal(trial.tick(14000), "waiting");
  assert.equal(trial.tick(15000), "stop");
  assert.equal(trial.outcome, "no_confirmed_draw");
});

test("a frozen result cannot finish a phase", () => {
  const trial = new Trial(0);
  trial.confirm("baseline", 1, 1);
  trial.draw(frame("baseline", 1), 200, false);
  assert.equal(trial.tick(20200), "stop");
  assert.equal(trial.outcome, "output_stalled");
});

for (const applied of [false, true]) {
  test(`three independent 20-second phases, correction=${applied}`, () => {
    const trial = new Trial(0);
    let now = 0, revision = 0;
    for (const mode of ["baseline", "v5", "baseline"]) {
      now += 5000;
      assert.ok(trial.confirm(mode, ++revision, 1));
      assert.equal(trial.tick(now), "waiting");
      const meta = frame(mode, revision);
      for (let i = 0; i < 20; i++) {
        assert.ok(trial.draw(meta, now, mode === "v5" && applied));
        assert.equal(trial.tick(now), "running");
        now += 1000;
      }
      assert.equal(trial.tick(now), revision === 3 ? "stop" : "switch");
    }
    assert.equal(trial.outcome, applied ? "complete" : "no_v5_corrections");
  });
}
