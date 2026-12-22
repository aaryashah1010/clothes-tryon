# TechnoSport — private client demo, phase 1

This folder contains the storefront and an isolated fork of the V2 live
try-on page. **Private local preview only.** Do not publish, deploy, push the
catalogue/photographs/logo, or start a GPU with these instructions. No real
checkout, account, payment or order is implemented. The footer identifies
the demo on both pages.

## Run locally, without a GPU

From this directory, with Node 22.14+ and Python 3.10+:

```powershell
npm install
python -m pip install numpy pillow scipy opencv-python fastapi uvicorn certifi websockets httpx psutil
npm run fetch:assets
npm run prepare:data
npm run build
npm run serve
```

If working in the original repository, `scripts/tool.mjs` can use the
already installed packages in the legacy site's `node_modules` read-only.
No dependency install was necessary for the recorded local checks.
The asset-fetch step reuses existing files; on a fresh private copy it
downloads public brand artwork and the featured gallery sequentially.
Data preparation also copies the existing local browser-tracker assets
without modifying their source.

Open **http://127.0.0.1:8765/__local_entry** on this laptop. That loopback-only
entry creates a session access link at runtime. Access is kept in
`sessionStorage`, stripped from the displayed address and handed over in
the fragment of the shop's Try it on links. It is never a source constant,
README value, persisted disk credential or `localStorage` value.

The CPU stand-in imports the real V2 `server_h100.py` and engine read-only,
replacing only the model, pose and system-stat components in memory with
explicit CPU doubles, following the pattern in V5 `check_live.py`. It uses
the real `/ws` handshake, conditioning/revision acknowledgement, frame
protocol, engine scheduler and static file serving. Output is an echoed
camera with **CPU STAND-IN** text. It does **not** generate realistic clothes.
Press Ctrl+C to stop. The automated browser check also stops it in `finally`.
It never imports a cloud SDK or touches the separate flat-image GPU job.

For frontend changes only, `npm run dev` starts the Vite loopback server.
It does not provide `/ws`; use the CPU server to test a complete built demo.
Do not expose the local entry/test routes on the internet.

## Routes and behaviour

- `/#/`: home with the five local desktop/mobile banners, collection tiles,
  category cards, launches, shop-by-category and footer.
- `/#/shop/men`, `/#/shop/women`: all locally scraped adult products.
- `/#/shop/men/t-shirts` (and other category slugs): listings, five columns
  at desktop width and two on phones, sort/filter drawer, lazy images and
  load-more pagination (30 at a time).
- `/#/products/<descriptive-slug>/<id>`: product page, group-based colour
  links, local-photo gallery, price/MRP/discount, attributes and description.
- `/tryon.html?garment=<id>`: preselect an eligible garment and its
  gender/category tray. Access must arrive via the runtime private link or
  the same browser tab's session. Start camera is an explicit user action.
- `?bench=1` on try-on reveals the original report/recording controls.
  They are hidden by default; photo and outfit modes are hidden in phase 1.
- Wishlist and bag are local browser state. Pincode check and account/store
  entries explicitly explain their demo-only status; no commerce APIs run.

### Honest data limits

The current snapshot has **902 Men/Women products** (the full input also
contains Boys, which this phase excludes). Product counts are the actual
local counts, not the larger totals displayed in the reference screenshots.
Names, INR prices, MRP, computed discount, ratings/review counts and supplied
attributes come from `data/products.jsonl`.
Local Best Sellers ordering uses review counts and New ordering uses
descending product IDs; live merchandising/sales ranking is not supplied.
Local Best Sellers ordering uses review counts and New ordering uses
descending product IDs; live merchandising/sales ranking is not supplied.

The source does not provide size stock or measurements. S–3XL are explicitly
demo selections; the size filter explains that stock cannot be filtered from
this snapshot. Measurements, model height and live delivery availability are
not invented. The product page uses an official-photography caption.

Every image rendered by the demo is a local file. All 902 first photos have
400-pixel card and up-to-900-pixel product copies. Product 11655 has its seven
local gallery views; other products use the available local views, with
carousel arrows hidden when there is only one. No runtime CDN image, font,
script, commerce, search-provider or analytics request is needed.

## Re-run garment preparation as the separate job finishes

```powershell
npm run prepare:data
npm run build
```

The scripts only read `../data/`; all output stays in this folder. They
never run `flux_extract.py` or `select_flat.py` and never write selection
files into the data directory. If `selection.json` exists, its selected
flat-best picture (or its selected source candidate) and tier are used.
While it is absent, only the ten existing pilot pictures are scored with
the parent's CPU colour-scoring functions. Partial ongoing full-run images
are not treated as verified catalogue entries.

The generator creates:

- `public/catalog/products.json` and per-category IDs in `indexes.json`;
- local cut-outs in `public/garments/` and `evidence/cutouts.jpg`;
- `src/tryon/garments.json` and `public/catalog/garments.json`;
- `public/catalog/data-status.json` with source mode and failures.

Gate rules: pass is enabled, review is disabled unless `verified: true`,
reject is excluded. Review approval belongs to a human. `verification.json`
can annotate sleeves/front state and explicitly approve a reviewed image;
the source SHA-256 must match, so a changed image invalidates annotations
and approval. Default review flags are false. Inspect the cut-out contact
sheet for missing sleeves/hoods before using newly generated references.
Our inspected pilot set preserves these features; image-generation fidelity
is still distinct from a colour score.

`scope.json` keeps `bottoms: false`; bottoms remain visible in the shop with
no Try it on. Enabling phase 2 later is a scope-data change after acceptance,
not part of this delivery. Tank tops map to tees with no sleeves; one-off
prints do not get the regular-check/stripe pattern prompt. Unknown sleeve
lengths are withheld until annotated, and unknown jacket fronts are not
assumed open.

To add more *public* local gallery images, use:

```powershell
python -B scripts/fetch_assets.py --gallery 11655,ANOTHER_PRODUCT_ID
npm run prepare:data
npm run build
```

The downloader makes one request at a time with at least 1.1 seconds between
requests. It allows only public pages/assets on the specified brand hosts,
rejects the prohibited paths and filter/sort URLs, and has no API access.
Existing downloads are reused. Downloaded brand assets are private.

## Tests and evidence

```powershell
npm test
npm run build
npm run test:browser
```

Unit tests cover data validation, discount/filter/sort logic, deterministic
manifest generation, phase-1 exclusion, quality gates, image-bound review
approval, front/sleeve mapping and session-only access capture.

The browser check uses **one headless Chrome tab sequentially**, a fake
camera and an ephemeral local token. It captures Home, listing, product
and try-on at 1440 and 390 pixels; checks image errors/overflow; follows an
actual product's Try it on link; requires sent conditioning, its ACK and
received binary frames through the real CPU-backed server; checks a 512×512
reference, wrong-access handling, camera denial, ineligible deep links and
unexpected external network requests. It never opens a real camera.

Evidence lives in ignored `evidence/`: `build.log`, `unit-results.json`,
`browser-results.json`, the eight page screenshots and `cutouts.jpg`.
Read the results rather than assuming a test was run. Stand-in pictures do
not establish latency, garment accuracy, GPU availability or mobile-camera
quality on a physical phone.

The executed 22 December checks and their measured results are recorded in
[EVIDENCE.md](EVIDENCE.md). `python -B scripts/validate.py` reproduces the
typecheck/build/unit logs with explicit exit codes, and
`python -B scripts/audit.py` repeats the local asset/privacy/source audit.

The executed 22 December checks and their measured results are recorded in
[EVIDENCE.md](EVIDENCE.md). `python -B scripts/validate.py` reproduces the
typecheck/build/unit logs with explicit exit codes, and
`python -B scripts/audit.py` repeats the local asset/privacy/source audit.

## Boundaries and next paid step

Original copied-file hashes are in `FORK_PROVENANCE.json`. V1–V5, legacy
site and server source remain unchanged. The fork keeps its DOM contract,
same-origin WebSocket, single-viewer handling, guards/reconnect behaviour
and hidden benchmarks. It does not import the V5 stabilization experiment.

One guide/implementation mismatch was found: the current V2 server redirects
`/` to `share.html`, rather than directly serving `index.html`. The build
therefore creates a byte-identical `dist/share.html` storefront alias. Hash
routes and same-origin try-on work without modifying that server.

The only approved future GPU workspace is **Modal `ycgqyay`**. A real
deployment, warm-up, model request or test needs the user's separate yes
after an explicit GPU/time/cost quote, scoped shutdown and cleanup checks.
No paid command is part of this README. That test must use the new static
`dist/` folder, a token supplied through its runtime link, and verify real
camera output on laptop and phone. All eight local screenshots demonstrate
layout and transport only. The user decides when that step happens.
