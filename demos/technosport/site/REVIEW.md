# TechnoSport demo: independent review

Reviewer: Claude (separate session from the builder). Date: 22 Dec 2026.
Scope: review only. No application source, generated catalogue/manifest, V1–V5, legacy site or server file was changed. I did not regenerate the catalogue, touch the flat-image job, use a GPU/Modal/Runpod/paid API, read any `.env`/credential/`PRIVATE_LINK.txt`, or print/save a viewer token. Nothing was committed or published.
Side effects of running the checks (permitted): `dist/`, `evidence/*.png|json|log` were overwritten by the scripts. I added one file, `evidence/review/probe_browser_check.py` (loads `scripts/browser_check.py` unchanged and prints which expression threw).

## Fix status (added 22 Dec, after the review; applied by the same reviewer at the user's request)

| Item | Status |
|---|---|
| G1 stale manifest | **Fixed.** `npm run prepare:data` re-run from the full `selection.json`: 476 entries, **300 enabled**, 176 review disabled, 0 bottoms. 5 passing tops have no usable cut-out and 1 is excluded by hand (see EVIDENCE.md) |
| B1 flaky browser check | **Fixed in code, 3 consecutive runs exit 0.** `wait()` now treats an evaluation error as "not yet". Three passes do not prove the flake is gone |
| V1 worker telemetry | **Mitigated and checked two ways.** `scripts/netGuard.mjs` is prepended to the pose worker at build time (blocks off-origin fetch/XHR/beacon/WebSocket/importScripts; 3 unit tests). `browser_check.py` now also attaches to workers (6 observed, 0 external requests). Not proven against the real MediaPipe code path on a phone |
| B2 half-sleeve shirts | **Fixed** (explicit attribute wins; unit test) |
| B3 Raglan dropped | **Fixed for the 13 passing Raglan tops** (3 resolved from the name, rest annotated short after viewing); 12 review items with unknown sleeves are listed in `public/catalog/excluded.json` |
| G2 galleries | **Open.** Full-gallery download (7,375 images, 1 request/s) is running/resumable: `python -B scripts/fetch_assets.py --gallery all`, try-on products first |
| B4 `/__stop` | Not changed (loopback, test-only) |
| G3 / G4 / G5 | Unchanged (known scope) |

Latest results: `validate.py` exit 0 (17 tests), `audit.py` exit 0, `browser_check.py` exit 0 x3. The CPU-stand-in caveat above still applies in full. **Ready for a user-approved GPU test: still NO until the gallery download finishes (or you accept single-photo galleries) and `npm run prepare:data` + `validate` + `audit` + `browser_check` are re-run once at the end; the transport and gating layer is otherwise ready.**

---

## Conclusion

**Ready for a user-approved GPU test: NO (not yet).**

The storefront, the access hand-off and the transport to a stand-in server work. The blockers are about what the GPU test would actually test: the try-on garment list is still the 8-product pilot, one automated check fails intermittently, and the "no external requests" claim is not proven for the pose worker. All blockers are cheap to fix on CPU (see "Blockers" at the end).

CPU stand-in results below prove **only** page/transport behaviour. They are not evidence of garment quality, GPU speed or physical-phone camera quality.

## Commands actually run (from `demos\technosport\site`, `PYTHONUTF8=1`)

| Command | Exit | Result |
|---|---|---|
| `python -B scripts\validate.py` | **0** | typecheck 0, build 0, vitest 12/12 |
| `python -B scripts\audit.py` | **0** | 35 forked V2 files unchanged vs FORK_PROVENANCE; 902 products; 0 missing local images in `dist`; 8 manifest entries (6 enabled, 2 disabled); 0 bottoms enabled; private paths gitignored; `dist/index.html` == `share.html`; no secret files in `dist` |
| `python -B scripts\browser_check.py` (run 1) | **1** | status failed, `RuntimeError: Browser evaluation failed`, traceback `browser_check.py:106` → `b.wait` → `js`. All storefront controls had passed before it. Screenshots `tryon-*` not produced in that run |
| `evidence\review\probe_browser_check.py` (wraps the same script; run 2) | **0** | status passed: websocket binary 7, conditioning 1, ack 1, JPEG decoded 7; reference 512×512; wrong access / camera denial / ineligible link handled; no external requests seen by the page target; no runtime errors |

Cleanup after the failed run 1 and after run 2: stand-in server stopped (exit 0), port 8765 closed, Chrome process count unchanged from before, temp profile removed. Older `.cache/chrome-*` directories from the builder's earlier runs remain (gitignored).

## Findings, by severity

### Coding bugs / defects

**B1 (High). `browser_check.py` is flaky; EVIDENCE.md says it passes.**
`scripts/browser_check.py:34-39,106`. `js()` raises `RuntimeError` for *any* evaluation exception (`exceptionDetails`), and `wait()` calls `js()` with no tolerance. Line 106 clicks "Try it on" (a full-page navigation to `tryon.html`) and immediately polls `document.documentElement.dataset.tryonReady`; if a poll lands while the old/new document is being swapped, the evaluation throws and the whole check fails. Reproduction: failed on my first run, passed on my second with no source change (no file under `src/ scripts/ tests/ tryon.html package.json vite.config.mjs` changed after 02:14, the builder's last passing run). Cause is my best reading of the code, **not proven**: the error text is deliberately withheld, and my probe did not hit the failure the second time. Fix suggestion (not applied): make `wait()` treat evaluation errors as "not yet" until timeout. Until then a pass/fail from this script cannot be trusted either way.

**B2 (Medium). Sleeve mapping misclassifies half-sleeve shirts.**
`src/shop/manifest.ts:12`. The `['jackets','sweats','shirts'].includes(category)` test sits before the half/short test, so any shirt whose `Sleeve Length` is "Half Sleeve" becomes `long`. 1 such product in the data (shirts / Half Sleeve). Wrong sleeve text goes into the try-on prompt.

**B3 (Medium). Raglan-sleeve tops are silently dropped.**
`manifest.ts:13-14`: unknown sleeve text → product excluded (no error, no report line). 45 tops in `products.jsonl` have "Raglan Sleeve"; 17 of them are `pass` tier in `data/selection.json`. They would have no Try it on at all. The comment says a human should annotate; there is no list of "excluded because sleeves unknown" for the user to act on.

**B4 (Low). `standin.py` exposes an unauthenticated `POST /__stop`.** Loopback only and a test-only server, so low risk; noted because the stand-in is also what produces the "passed" evidence.

### Requirement gaps (the code does what it was built to; the build is incomplete against the brief)

**G1 (High). Try-on manifest is stale: 8 pilot garments, not the 306 passing tops.**
`src/tryon/garments.json` was generated at 01:42–01:45 from "pilot CPU scoring; full selection not yet available" (`public/catalog/data-status.json`, `flat_files_seen: 1728`). `data/selection.json` (02:28, 306 tops `pass`) exists but was not used. Result today: 6 enabled / 2 disabled try-on garments; the user's decision (Try it on for every `pass` top) is not met. I did not re-run the generator (told not to). The generator design can pick up a later `selection.json` (reads it at `prepare:data`; invalidates annotations on `source_sha256` change), but I could not verify that by running it.

**G2 (High). Product galleries are not complete.**
Only 1 of 902 products has a full local gallery; 901 show a single photo (the source median is 8 images; the real site shows 7–14). Carousel arrows/thumbnails exist but are mostly inert. The brief asked for the complete catalogue "feeling realistic". This also hides how a try-on garment looks from other angles.

**G3 (Medium). Catalogue is 902 products, not "entire".** 702 men + 200 women. Boys were excluded by decision (Kids out of scope). Only ~1,002 of ~3,758 sitemap products were scraped by the earlier job; that is a known scraping gap, not a builder defect.

**G4 (Medium). No size/measurement inventory.** Size chips are labelled demo sizes (S–3XL) with text "Measurements and stock are not provided in the catalogue snapshot." EVIDENCE.md says this honestly. It is a visible difference from the real site.

**G5 (Info). Bottoms:** visible in listing and product pages with no Try it on (confirmed: `/#/shop/men/trackpants` has 0 `[data-try]`; `scope.json` `{"bottoms":false}`). This matches phase 1.

### Risks / claims I could not verify

**V1 (Medium). "No external requests" is unproven for the pose worker.**
Built `dist/assets/poseWorker-*.js` contains MediaPipe's telemetry logger posting to `https://odml.pa.googleapis.com/v1/log` (batched, flushed ~every 60 s if events are queued). The same file is in V2's dist and the legacy `site/dist-share` (inherited, so not a new regression). `browser_check.py` listens only to the *page* target's `Network.requestWillBeSent` and never calls `Target.setAutoAttach`, so requests from the Web Worker are not observed. So "no external requests" is true for the page, unknown for the worker. In a private demo this would leak usage telemetry (not camera frames, as far as the code shows) to Google. Needs either a worker-level network capture or a CSP `connect-src 'self'` / patched logger.

**V2 (Info). Not independently verifiable:** garment quality on a real person; GPU latency/fps; physical-phone camera; real mobile Safari/Chrome behaviour; hidden benchmark behaviour under load (I only confirmed it is retained in the fork via the unchanged-hash audit); WebSocket reconnect against a real server.

## What I checked and found correct

- **Catalogue vs source:** all 902 products' name, price, MRP, rating, review count and colour match `data/products.jsonl` (0 mismatches). Discount is computed at runtime: `Math.round(100*(mrp-price)/mrp)` (`src/shop/catalog.ts:14`), e.g. ₹303 vs ₹319 → 5% Off (matches the real site's rounding).
- **Gating:** `main.ts` builds `allowed` from `eligible()` (pass, or review only if `verified` with matching source hash); `createManifest` excludes reject and bottoms; only allowed ids get the chip/button. Ineligible ids in a deep link are refused (browser check confirms).
- **Access/privacy:** token is runtime-generated, passed via `#t=`, stored in `sessionStorage` key `technosport-viewer-session`; browser check asserts it is absent from `localStorage` and the URL after navigation, and that the page survives shop → try-on. Wrong/missing access and denied camera show error states. Secret scan of `src/ scripts/ tests/ evidence/ *.md`: no real secrets (two benign mentions: a comment in `src/tryon/share.ts:29`; filename `PRIVATE_LINK.txt` in `scripts/audit.py`).
- **Isolation:** 35 V2 fork files hash-identical to `FORK_PROVENANCE.json`; 7 private generated paths gitignored; no secret files in `dist`.
- **Storefront (CPU stand-in browser):** colour filter, price sort, women listing, cross-catalogue search, mobile menu, demo bag, wishlist all pass.
- **Appearance:** I viewed `home-desktop`, `product-desktop`, `product-mobile`, `tryon-desktop` and `tryon-mobile` at 1440 px and 390 px. Desktop home/product pages closely follow the reference screenshots (header, indigo/orange palette, price row, Try it on button under Add to Cart). Mobile and try-on screens have no overflow or broken images in the screenshots. **Mobile is not claimed to be exact parity**: there is no mobile reference screenshot of the real site, so it is an interpretation. Try-on page is a styled fork of the V2 page, not part of the real site's look.

## Not reviewed in depth (time)

Keyboard/screen-reader accessibility (only visual check; no audit tool run), loading-state visuals for slow networks, the `evidence/cutouts.jpg` contact sheet beyond a glance (it shows only the 8 pilot garments, per G1), and reconnect behaviour.

## Blockers before a GPU test (all CPU-only work)

1. Regenerate the manifest from the full `selection.json` (306 passing tops), rebuild, and re-run validate/audit/browser checks; confirm the enabled count is ~306 (G1).
2. Make `browser_check.py` tolerant of navigation races and run it several times in a row, recording every exit code (B1).
3. Prove or remove the pose-worker telemetry request (V1).
4. Fix the sleeve mapping and list excluded Raglan items, or annotate them (B2, B3).
5. Decide whether single-photo galleries are acceptable for the demo; if not, download full galleries (G2).

After 1–3 are done and green, the answer to "ready for a GPU test" would be YES for the transport/gating layer; garment quality still needs the real GPU test, which is what it is for.
