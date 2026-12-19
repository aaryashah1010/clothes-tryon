import { describe, expect, it } from "vitest";
import { describeOverrides, parseOverrides } from "../src/core/overrides";
import { nextJpegQuality } from "../src/core/rateControl";

describe("page-address overrides (one running server, several settings)", () => {
  it("absent parameters change nothing (the 9 December behaviour)", () => {
    const { values, rejected } = parseOverrides("?t=token&bench=1");
    expect(values).toEqual({});
    expect(rejected).toEqual([]);
  });
  it("accepts the declared values", () => {
    const { values, rejected } = parseOverrides("?fade=80&jpegmin=0.7&inflight=6&pacing=immediate_original");
    expect(values).toEqual({ fade: 80, jpegmin: 0.7, inflight: 6, pacing: "immediate_original" });
    expect(rejected).toEqual([]);
  });
  it.each(["0", "80", "150", "250"])("accepts fade=%s", (fade) => {
    expect(parseOverrides(`?fade=${fade}`).values.fade).toBe(Number(fade));
  });
  it("rejects out-of-range values instead of clamping them", () => {
    const { values, rejected } = parseOverrides("?fade=100&jpegmin=0.9&inflight=7&pacing=burst");
    expect(values).toEqual({});
    expect(rejected).toHaveLength(4);
    expect(rejected.join(" ")).toContain("fade=100");
    expect(rejected.join(" ")).toContain("jpegmin=0.9");
    expect(rejected.join(" ")).toContain("inflight=7");
    expect(rejected.join(" ")).toContain("pacing=burst");
  });
  it("rejects non-integer inflight and non-numeric noise", () => {
    expect(parseOverrides("?inflight=4.5").rejected).toHaveLength(1);
    expect(parseOverrides("?fade=abc").rejected).toHaveLength(1);
    expect(parseOverrides("?jpegmin=").rejected).toHaveLength(1);
  });
  it("boundary values of jpegmin and inflight are accepted", () => {
    expect(parseOverrides("?jpegmin=0.5").values.jpegmin).toBe(0.5);
    expect(parseOverrides("?jpegmin=0.8").values.jpegmin).toBe(0.8);
    expect(parseOverrides("?inflight=2").values.inflight).toBe(2);
    expect(parseOverrides("?inflight=6").values.inflight).toBe(6);
  });
  it("describes active and rejected values for the bench panel", () => {
    expect(describeOverrides(parseOverrides("?x=1"))).toBe("none");
    expect(describeOverrides(parseOverrides("?fade=0&inflight=9"))).toContain("fade=0");
    expect(describeOverrides(parseOverrides("?fade=0&inflight=9"))).toContain("rejected: inflight=9");
  });
});

describe("upload JPEG quality floor (jpegmin)", () => {
  it("default floor 0.5 reproduces the B200 behaviour exactly", () => {
    expect(nextJpegQuality(0.75, 500, 100)).toBe(0.72);          // congested: -0.03
    expect(nextJpegQuality(0.51, 500, 100)).toBe(0.5);           // old floor holds
    expect(nextJpegQuality(0.75, 150, 100)).toBe(0.76);          // clear: +0.01
    expect(nextJpegQuality(0.8, 150, 100)).toBe(0.8);            // cap holds
    expect(nextJpegQuality(0.75, 250, 100)).toBe(0.75);          // steady: unchanged
  });
  it("a raised floor stops congestion from dropping below it", () => {
    expect(nextJpegQuality(0.71, 500, 100, 0.7)).toBe(0.7);
    expect(nextJpegQuality(0.7, 500, 100, 0.7)).toBe(0.7);
    expect(nextJpegQuality(0.75, 500, 100, 0.7)).toBe(0.72);     // above the floor still adapts
  });
  it("the floor pulls a below-floor quality back up even on a steady link", () => {
    expect(nextJpegQuality(0.55, 250, 100, 0.7)).toBe(0.7);
  });
  it("the floor is itself bounded by the hard 0.5..0.8 limits", () => {
    expect(nextJpegQuality(0.4, 500, 100, 0.3)).toBe(0.5);
    expect(nextJpegQuality(0.9, 150, 100, 0.95)).toBe(0.8);
  });
});

describe("flicker filter override (stability)", () => {
  it("accepts 0..0.15 and rejects anything else", () => {
    expect(parseOverrides("?stability=0.1").values.stability).toBe(0.1);
    expect(parseOverrides("?stability=0").values.stability).toBe(0);
    expect(parseOverrides("?stability=0.15").values.stability).toBe(0.15);
    expect(parseOverrides("?stability=0.2").rejected).toHaveLength(1);
    expect(parseOverrides("?stability=abc").rejected).toHaveLength(1);
  });
});
