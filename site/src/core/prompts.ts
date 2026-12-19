import type { Garment } from "../garments";
import { PROMPT_MAX_CHARS } from "./config";
import { frontStateFor, hasHood, hasPattern, isLayered } from "./garmentRules";

// The instruction the model gets with every frame. The server takes a new one at any time ({"type":"prompt"}), so the
// page sends the one that fits the garment. Front state comes before optional styling so it cannot be cut off.
const TOPS_PROMPT =
  "Replace all upper-body clothing, collar, sleeves and every print, logo or text on the original shirt with ONLY the reference garment and its design. Keep face, pose and background unchanged.";
const LONG_SLEEVES = " The top has long sleeves covering both arms to the wrists in every frame.";
const HOODED =
  " The top is a hoodie: the hood is always drawn behind the neck and shoulders.";
const OPEN_FRONT =
  " Keep the top open at the front as pictured in every frame; a shirt is always visible underneath, never bare chest.";
const CLOSED_FRONT =
  " Keep the top closed as pictured in every frame; preserve its neckline, buttons, zip, belt and overlap.";
const PARTIAL_FRONT =
  " Keep the top partly open at the pictured gap and fastening height in every frame; never fully open or close it.";
const REFERENCE_FRONT = " Match the pictured front opening and fastenings in every frame.";
const UNDERLAYER = " At a neckline gap, a shirt is always visible; never bare chest.";
const PATTERNED =
  " Match the reference garment's pattern, stripe/check count, size and placement.";
const BOTTOMS_PROMPT =
  "Replace the person's trousers, skirt or shorts with the garment in the reference image, as it is worn in the reference. " +
  "Keep the person's top, face, pose and background unchanged.";
const FULL_LENGTH =
  " These are full-length trousers: both legs are covered all the way down to the ankles in every frame. Never shorten " +
  "them to shorts and never end them at the knee.";
const MIDI_LENGTH = " The garment ends just below the knee and stays that length in every frame.";
const SHORT_LENGTH = " These are shorts: they end above the knee in every frame, and the lower legs below them are bare.";

const lengthLine = (g: Garment) => (g.length === "midi" ? MIDI_LENGTH : g.length === "short" ? SHORT_LENGTH : FULL_LENGTH);

function topDetails(g: Garment): string {
  const front = frontStateFor(g);
  const frontLine = front === "open" ? OPEN_FRONT
    : front === "closed" ? CLOSED_FRONT
    : front === "partial" ? PARTIAL_FRONT
    : front === "unknown" && (g.category === "jackets" || isLayered(g)) ? REFERENCE_FRONT : "";
  return frontLine +
    (front !== "open" && isLayered(g) ? UNDERLAYER : "") +
    (g.sleeves === "long" ? LONG_SLEEVES : "") +
    (hasHood(g) ? HOODED : "") +
    (hasPattern(g) ? PATTERNED : "");
}

export function promptFor(g: Garment): string {
  if (g.category === "bottoms") return BOTTOMS_PROMPT + lengthLine(g);
  return (TOPS_PROMPT + topDetails(g)).slice(0, PROMPT_MAX_CHARS);
}

// Outfit mode: both pictures go into ONE reference image (top above, bottoms below) with one instruction.
const OUTFIT_PROMPT =
  "Wear reference top (above) and bottoms (below). Remove original clothes/prints/logos/text. Keep face/pose/background.";

export function outfitPromptFor(top: Garment, bottom: Garment): string {
  const length = bottom.length === "midi" ? " The bottoms end just below the knee."
    : bottom.length === "short" ? " The shorts end above the knee; lower legs stay bare."
    : " The trousers cover both legs to the ankles; never shorten to shorts.";
  return (OUTFIT_PROMPT + length + topDetails(top)).slice(0, PROMPT_MAX_CHARS);
}
