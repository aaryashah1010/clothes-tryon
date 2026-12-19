import type { Garment } from "../garments";

/**
 * Whether the page needs the server to find the body in each AI picture.
 * True when the time-warp will bend the picture to the live pose, or when the
 * bare arm/leg check applies (long sleeves, or bottoms that are not midi) -
 * the same conditions bareOnScreen() uses in livegpu.ts. When false, the
 * server may skip its ~35-44 ms pose detection (Step 4, on_demand mode); the
 * page never starts its own AI-picture tracker in that case, because the
 * server still owns the pose channel (serverPose stays true).
 */
export function poseNeededFor(warp: boolean, top: Garment | null, bottom: Garment | null): boolean {
  const arms = top?.sleeves === "long";
  const legs = !!bottom && bottom.length !== "midi";
  return warp || arms || legs;
}
