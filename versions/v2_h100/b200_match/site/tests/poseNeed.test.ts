import { describe, expect, it } from "vitest";
import { poseNeededFor } from "../src/core/poseNeed";
import type { Garment } from "../src/garments";

const garment = (over: Partial<Garment>): Garment => ({
  id: "t", name: "t", category: "tshirts", gender: "men", colour: "", file: "",
  width: 1, height: 1, shoulderY: 0, shoulderLeft: 0, shoulderRight: 1, swatch: "",
  sleeveL: null, sleeveR: null, ...over,
});

describe("poseNeededFor (Step 4, on_demand server pose)", () => {
  it("is false for a short-sleeve top with the warp off: the server may skip pose", () => {
    expect(poseNeededFor(false, garment({ sleeves: "short" }), null)).toBe(false);
  });
  it("is true whenever the time-warp is on, for any garment", () => {
    expect(poseNeededFor(true, garment({ sleeves: "short" }), null)).toBe(true);
    expect(poseNeededFor(true, null, null)).toBe(true);
  });
  it("is true when the bare-arm check applies (long sleeves)", () => {
    expect(poseNeededFor(false, garment({ sleeves: "long" }), null)).toBe(true);
  });
  it("matches the bareOnScreen leg rule exactly: bottoms need pose unless midi", () => {
    expect(poseNeededFor(false, null, garment({ category: "bottoms", length: "full" }))).toBe(true);
    expect(poseNeededFor(false, null, garment({ category: "bottoms", length: "short" }))).toBe(true);
    expect(poseNeededFor(false, null, garment({ category: "bottoms", length: "midi" }))).toBe(false);
  });
  it("outfit mode: either half can require the pose", () => {
    expect(poseNeededFor(false, garment({ sleeves: "short" }), garment({ category: "bottoms", length: "midi" }))).toBe(false);
    expect(poseNeededFor(false, garment({ sleeves: "long" }), garment({ category: "bottoms", length: "midi" }))).toBe(true);
  });
});
