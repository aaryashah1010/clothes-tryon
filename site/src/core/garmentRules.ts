import type { FrontState, Garment } from "../garments";

/** Garments with a hood: the model leaves it out unless told, because it is a thin shape in the flat reference. */
export const hasHood = (g: Garment) => g.hood ?? /hoodie|hooded/i.test(g.name);
/** Regular patterns (checks, stripes): the model redraws them every frame, so the size and count drift unless told. */
export const hasPattern = (g: Garment) => g.pattern ?? /check|plaid|gingham|stripe/i.test(g.name);
/** A style name says nothing about whether the pictured buttons/zip/belt are fastened. */
export const frontStateFor = (g: Garment): FrontState => g.frontState ?? (g.openFront === true ? "open" : "unknown");
/** Includes a partially open front; prompts distinguish the exact state via frontStateFor. */
export const isOpenFront = (g: Garment) => ["open", "partial"].includes(frontStateFor(g));
/** Keep a shirt in a jacket's neckline without forcing its fastened front open. */
export const isLayered = (g: Garment) => g.layered ?? /blazer|waistcoat|trench|cardigan/i.test(g.name);
