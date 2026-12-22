# Phase 1 evidence — 22 December 2026

**Private local storefront and CPU transport validation complete.**
No GPU, cloud deployment, AI API request, publication or git push was performed.
The separately owned flat-image generation process was left untouched.

## Executed checks

| Requirement | Observed result | Evidence |
|---|---|---|
| TypeScript and production build | Both exit 0 | [Exit codes](evidence/build-results.json), [typecheck log](evidence/typecheck.log), [Vite log](evidence/build.log) |
| Data-layer / manifest / access unit tests | 17 passed, 0 failed | [Unit JSON](evidence/unit-results.json), [unit log](evidence/unit.log) |
| Catalogue and assets | 902 adult products; every referenced product photo exists locally in the build | [Audit](evidence/audit-results.json), [data snapshot](public/catalog/data-status.json) |
| Manifest gates | 476 entries: 300 pass/enabled, 176 review/disabled (not verified); 0 bottoms enabled; rejects excluded | [Audit](evidence/audit-results.json), [private generated manifest](src/tryon/garments.json) |
| Reference cut-outs | Inspected contact sheet: pilot-era sheet; regenerate with `npm run prepare:data` (now covers the full selection) | [Contact sheet](evidence/cutouts.jpg) |
| Storefront controls | Colour drawer, price sort, Women listing, cross-catalogue search, mobile menu, demo bag and wishlist passed browser assertions | [Browser JSON](evidence/browser-results.json) |
| Deep-linked try-on | Actual shop button opened the selected garment; one conditioning request and ACK; four received binary packets and four successful result-JPEG decodes | [Browser JSON](evidence/browser-results.json) |
| Reference preprocessing | Server observed a 512 × 512 reference and a nonempty prompt | [Browser JSON](evidence/browser-results.json) |
| Runtime access | Survived shop → try-on in session storage; absent from local storage and cleaned address bar | [Browser JSON](evidence/browser-results.json) |
| Failure handling | Wrong access, denied camera and ineligible garment deep link passed | [Browser JSON](evidence/browser-results.json) |
| Local-only resources | No external page requests or browser runtime exceptions observed | [Browser JSON](evidence/browser-results.json) |
| Scoped test cleanup | CPU server stopped with exit code 0; log confirms shared-memory cleanup | [Browser JSON](evidence/browser-results.json), [CPU log](evidence/cpu-server.log) |
| Source/privacy boundary | All 35 copied V2 source inputs retain original hashes; generated private paths ignored by git; no secret files in build | [Audit](evidence/audit-results.json), [fork provenance](FORK_PROVENANCE.json) |

The CPU test uses the real, unmodified V2 server/protocol/engine with in-memory
model doubles. It echoes a fake camera with a CPU label. Receiving/decoding
these pictures proves integration, not real clothing generation or GPU speed.

## Screenshots, captured and inspected

| Screen | Desktop, 1440 px | Responsive, 390 px |
|---|---|---|
| Home | [1440 × 2400](evidence/home-desktop.png) | [390 × 1200](evidence/home-mobile.png) |
| Men T-Shirts listing | [1440 × 2200](evidence/listing-desktop.png) | [390 × 1200](evidence/listing-mobile.png) |
| Product 11655 | [1440 × 1700](evidence/product-desktop.png) | [390 × 1800](evidence/product-mobile.png) |
| Try-on, permission-ready screen | [1440 × 1000](evidence/tryon-desktop.png) | [390 × 844](evidence/tryon-mobile.png) |

Compared the supplied desktop references before and after implementation.
The official hero/collection/model assets, header colours and spacing, five-
column cards and the 440-pixel product image/right-hand information layout
are reproduced. On mobile the hero retains its complete dedicated artwork,
collection tiles remain square, the listing has two columns and bottom
navigation remains accessible. Each screenshot passed whole-page horizontal-
overflow and visible-image checks. No separate 390-pixel reference images
were supplied, so mobile review uses the guide's responsive rules rather
than a claimed pixel comparison to an unseen mobile reference.

The server's existing root redirect to `share.html` was not described in the
guide. A byte-identical storefront alias in the build handles it without
editing any server source. No checkout or account flow is implemented.

## Limits and next work

- 22 Dec update: prepared from the full `selection.json`. 300 passing tops are
  enabled. Not enabled: 5 passing tops whose pale flat image gave no clean cut-out
  (10003, 12562, 13630, 16035, 16670) and 1 excluded by hand (16349, doubled
  sleeve; see `excluded_ids.json`). 13 Raglan tops were annotated short-sleeve
  after a visual check (`verification.json`, `verified:false`). 12 review tops with
  unknown sleeves are listed in `public/catalog/excluded.json`.
- Every displayed image is local. All 902 first product photos are included;
  the reference product has seven local gallery images. Other products use
  their currently available first photo; the remaining original gallery
  views have not all been downloaded. There is no CDN fallback.
- The snapshot has no size inventory or measurements. Size choices are
  labelled demo selections and the size filter explains the missing data.
  No size stock, measurement values, model height or delivery result is
  fabricated. Local Best Sellers ordering uses review counts; New uses
  descending IDs, rather than live merchandising data.
- Desktop and responsive screenshots are inspected, but real phone camera
  permissions/network conditions, real GPU output, garment fidelity,
  latency, flickering and hand occlusion are **not validated here**.
- The next GPU test belongs to the user: Modal `ycgqyay` only, fresh GPU/time/
  cost approval and bounded shutdown. No such action is started or authorized
  by this delivery. Read [README](README.md) to run the CPU preview.
