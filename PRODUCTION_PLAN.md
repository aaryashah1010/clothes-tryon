# Fynd Studio catalog: exactly 100 new garments (2026-11-19)

## Approved planning scope

The user requested a plan for **100 additions: 50 men's and 50 women's garments**. This replaces the earlier proposal to reach 210 items. The existing catalog has 98 items (50 men / 48 women), so the final target is **198 items: 100 men / 98 women**.

**Download route implemented and publicly published, November 19:** downloaded 513 CC0 candidates and imported 100 reviewed CPU-prepared photos (50 men / 50 women), retaining the original 98 entries. After explicit CPU cost approval, published all 198 garments/current browser code to the existing texel manager portal. Verified the deployed bundle and 198/198 image URLs. No GPU or paid image API was invoked; B200 live validation requires a separate approved restart. The existing prep backend was not redeployed.

## 1. Exact allocation

| Category | Men now | Add men | Men after | Women now | Add women | Women after |
|---|---:|---:|---:|---:|---:|---:|
| T-shirts | 6 | 10 | 16 | 10 | 6 | 16 |
| Polos | 8 | 6 | 14 | 6 | 8 | 14 |
| Shirts/blouses | 5 | 8 | 13 | 6 | 8 | 14 |
| Formal | 7 | 8 | 15 | 7 | 8 | 15 |
| Sweatshirts/hoodies | 7 | 7 | 14 | 9 | 5 | 14 |
| Jackets | 12 | 6 | 18 | 5 | 10 | 15 |
| Bottoms (experimental) | 5 | 5 | 10 | 5 | 5 | 10 |
| **Total** | **50** | **50** | **100** | **48** | **50** | **98** |

The actual 100-item inventory is tools/catalog_expansion_plan.csv, reconciled with the downloaded photos: names/IDs/colours and annotations describe the chosen references, source=photo:CC0-1.0, status=published, and live_checked=false. Original proposed names/IDs are retained in draft_name/draft_id; they are not claims about the photographed products. Batch numbers remain available for subsequent live checks. tools/catalog_photo_review.csv is the durable import specification. tools/catalog_photo_sources.json records the pinned dataset revision, original URLs, checksums, preparation method and imported manifest entries. tools/catalog_photo_rejections.csv records rejected initial selections.

## 2. Sources and design coverage

### Download existing images: CPU alternative

The user asked why GPU generation is necessary when existing garment photos can be downloaded. **Downloading/importing existing garment images does not require a GPU.** The generation workflow below is an optional source of original designs.

For a download-based batch, keep the exact category quotas and 50/50 additions. Use Google Images to discover candidate source pages, confirm reuse terms on the original sites, collect the original full-resolution image URLs and batch-download with a normal CPU script. Prefer clear front-view product/flat-lay photos with a plain background. Retain the source/license URLs, remove duplicates, inspect the photos and record the pictured front state before the local catalog-import step. Photos worn by a model can need separate AI extraction; choosing already-isolated garment photos avoids that preparation work.

The downloaded inventory now replaces the earlier synthetic style proposals. Formal additions include formal shirts/blouses and blazers; complete source photos take precedence over matching every proposed synthetic design. Gender is catalog placement based on visible style, including unisex basics; the source does not provide gender labels. Images are ordinary garment photos, often with wrinkles, not AI-flattened replacements. The GitHub originals are about 400 px wide; do not describe them as HD product originals or guarantee live fidelity from thumbnail review. This route replaces the generation-specific work in sections 3-4 with the CPU workflow below. Keep the B200 off during download and catalog organization; an approved live webcam validation window is separate.

### Implemented local download/import workflow

Source: https://github.com/alexeygrigorev/clothing-dataset at revision 7ed86a9cc56763b6acb35e41cb35184e43a5d218. The publisher states commercial reuse is allowed and includes CC0-1.0. The selected source JPEGs and license are retained in garments/download-source/. Reusable accepted transparent PNGs are in garments/flat-source/ and site/public/garments/. The unselected download/model/review cache is ignored under garments/catalog-expansion/.

From the project directory, for a fresh download/preparation:

```powershell
python -m pip install -r tools/requirements-catalog.txt
python tools/download_catalog.py fetch
python tools/download_catalog.py model
python tools/download_catalog.py sheets
python tools/catalog_photos.py prepare
python tools/catalog_photos.py sheets
```

Inspect garments/catalog-expansion/review/selected.html (original and source links are included) and the four selected-men/women contact sheets. Edit the review CSV to match the actual photo, replace failed references and mark visually accepted rows approved. Reprepare replacements with `python tools/catalog_photos.py prepare --only <id> ...`, then regenerate the sheets. Preparation never approves a photo automatically.

```powershell
python tools/catalog_photos.py import
cd site
npm run build
```

The importer requires the exact 50/50 category quotas, unique IDs/source files, reviewed status and matching original/cutout hashes before importing. It preserves earlier catalog entries, blocks replacement of unrelated IDs, and records all additions as live_checked=false. The legacy prepare_garments.py also preserves these accepted photo entries when rebuilding the older generated catalog. Do not run the paid generator to import already prepared photos.

The 4.5 MB U2NetP segmentation model runs locally through the installed OpenCV CPU runtime with two threads; no garment pixels are generated. Model/download reference: https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2netp.py . This is offline catalog background removal and does not replace the separate OpenAI upload-preparation service. Browsers and real webcam output have not been tested for these additions.

Google's usage-rights guidance: https://support.google.com/websearch/answer/29508

### AI-generated source option

- Reuse our self-hosted FLUX.2-klein-4B generator for this synthetic demo batch. Include original designs without brand logos or text-dependent graphics. Record them as synthetic-demo, not real store products.
- A photographed replacement can be supplied by a brand or made from our own garments. Retain its source/product identity and process it through the same review/import workflow. Generated pictures must not represent an actual brand SKU.
- Men's designs include raglan/waffle/ringer tees, knit and rugby polos, utility/camp/Oxford shirts, open and fastened blazers, waistcoats, zip and pullover hoodies, sherpa/varsity/rain jackets and full-length trousers.
- Women's designs include boat/square/scoop-neck tees, cable-knit and zip polos, linen/paisley/gingham shirts, open and wrap blazers, waistcoats, half-zips/hoodies, open and closed trenches, puffers/bikers/varsity jackets and full/midi bottoms.
- All seven existing categories expand for both genders. Bottoms retain their experimental label and require legs/full-body camera coverage.

## 3. Local preparation before any paid run

1. Review the CSV names/designs and keep the exact 50/50 category totals. Confirm unique IDs against both existing catalog specifications and the published manifest.
2. Add an importer that translates accepted planning rows into tools/catalog_spec.py and tools/garment_overrides.json. Draft/failed rows must not appear in the active catalog.
3. Update the separate generation job with explicit texel/main profile/environment and Mumbai GPU execution (region/routing ap-south). The current generator does not specify a region; its current defaults are not sufficient for the new run.
4. Keep the existing L40S generation configuration as the pilot candidate; verify model loading/runtime there before quoting a full-batch cost. The live-webcam deployment continues to use B200.
5. Limit generation to a strict allowlist from the plan. Reject empty/unrecognised selections and completed IDs unless explicitly retrying them; the current unfiltered command would regenerate old specifications.
6. Save each candidate incrementally with ID, seed, model/environment revision and a progress record. Resume incomplete work and preserve selected outputs. Add explicit seed offsets for retries so rerunning seeds 0-2 does not overwrite or reproduce the same failed candidates.
7. Avoid returning the entire batch as one in-memory image dictionary. Use checkpointed outputs/streaming or small chunks while reusing the loaded model.
8. Add an overall allocation/startup deadline, generation deadline and scoped cancellation/cleanup. Verify no queued/running generation work remains after completion/cancellation. Do not stop unrelated workspace apps.
9. Retain the current 98 catalog images, IDs and reviewed metadata. Carry forward the front-state correction and keep its original servers/reference dimensions unchanged.

## 4. Generation and review batches

| Batch | Accepted men | Accepted women | Total | First-pass candidates at 3/design |
|---|---:|---:|---:|---:|
| 1: pilot, one per category/gender | 7 | 7 | 14 | 42 |
| 2 | 11 | 11 | 22 | 66 |
| 3 | 11 | 11 | 22 | 66 |
| 4 | 11 | 11 | 22 | 66 |
| 5 | 10 | 10 | 20 | 60 |
| **Total** | **50** | **50** | **100** | **300** |

The batch column in the CSV assigns every design. Three generated candidates are options for one design, not three catalog items. Retrying failed designs can increase the candidate count beyond 300. Only accepted designs count toward the 100 additions.

Pilot coverage includes striped tees/check shirts, knitted polos, an open blazer, an open zip hoodie, a fastened bomber, an ivory closed wrap blazer, a closed belted trench, a half-zip and full/midi bottoms.

After the pilot, record generation seconds, startup time, accepted/rejected counts and allocated cost. Use those observations to budget and approve the remaining 86 designs. If style/shape fidelity is poor, revise the generator descriptions/review criteria before continuing.

## 5. Acceptance and preparation

For every design:

1. Inspect the full-resolution candidates and select one.
2. Require one complete garment: visible sleeves/cuffs/hem, or both legs and waistband for bottoms; no person/mannequin/hanger or unintended extra garment.
3. Check the requested cut, fabric, colour, print and count/placement of fastenings. Reject malformed sleeves, duplicated buttons, distorted prints and near-duplicate designs.
4. Compare the actual front opening with the intended state. A normal lapel V-neck above fastened buttons is closed. A partly unzipped front retains its photographed gap. Regenerate a mismatch or deliberately revise the plan/annotation; never attach conflicting metadata to a picture.
5. Preserve a coat's own fastening belt and overlapping panels. Review both open and closed women's jackets carefully.
6. Copy the selected source to garments/flat-source/<id>.jpg. Preserve all other generated candidates outside the published catalog.
7. Persist the reviewed sleeves/frontState/layered/hood/pattern/length in tools/garment_overrides.json. Add the matching catalog specification.
8. Run the local cutout/catalog preparation after reviewing its effect on the existing manifest. Pay particular attention to white/light fabric, thin straps and fine sleeve edges.
9. Keep the high-resolution garment reference separately from lightweight closet thumbnails; maintain lazy loading and the current 512x512 model-reference size.

Already-flat generated catalog images do not need a paid OpenAI preparation call for every garment or selection. Our local preparation/import step can produce their reusable assets directly. Uploaded shop photos remain a separate workflow.

## 6. Browser and live validation before publication

Static catalog/build and public asset checks have passed; the real-browser and live webcam checks below remain pending.

- Check all accepted rows: exact 50/50 additions, unique IDs, image files present, metadata valid, no candidate/rejected files listed in the closet, and all existing 98 IDs retained.
- Inspect all 100 new thumbnails/full references. Confirm that names, colours and category/gender filters match their images.
- Confirm final totals: men 100, women 98, overall 198; verify each category against the allocation table.
- In an approved B200 window, compare representative pilot/high-risk items across several people. Include closed/open/partly-open fronts, belts, hoods, long sleeves, prints and full/midi bottoms.
- Check repeated switching back to a garment, stop/restart and laptop/phone display. Preserve the established live JPEG/steps/reference settings.
- Leave an item unapproved until a usable reference is available. Catalog presence alone does not mean its live fidelity has been verified; track review/live-check status separately.
- Build and publish the accepted catalog together with the front-state fix. Check the published asset version and retain the prior built catalog for rollback. Stop/verify cleanup of the scoped test GPU afterward.

## 7. Budget and execution order

At the November 19 published Modal rates, L40S is USD 0.000542/second before regional adjustments. A 1.75 narrow-region multiplier gives approximately **USD 3.41 per allocated GPU-hour in Mumbai**, GPU only. CPU/RAM, startup/builds, storage, network and applicable taxes are additional. This is a rate calculation, not a promise about the time/cost of 300 first-pass candidates and any retries, or current GPU stock.

Sources:

- https://modal.com/pricing
- https://modal.com/docs/guide/region-selection
- https://huggingface.co/black-forest-labs/FLUX.2-klein-4B

Current download-route sequence: 100 photos imported and publicly published -> inspect the public site -> approve a bounded B200 window -> validate representative/high-risk garments -> replace poor references as needed -> verify GPU cleanup. Optional generation for future missing styles still requires the controls and separate quoted approval described above.

Before paid generation/deployment/testing, state the estimate and get approval as required by CLAUDE.md. Planning is not authorization to start any of those workloads. No per-user model training is required for this catalog expansion.

---

# Fynd Studio try-on: two users and a timed queue (2026-11-18)

## Status and scope

**Prototype code written, not deployed or validated on a GPU.** B200 remains the chosen GPU. The experiment targets one B200 serving up to two independent live webcam users, with everyone else taking three-minute turns through a queue. Two-user performance is not demonstrated yet; the existing single-viewer deployment remains the working baseline.

Use scheduled demo/testing windows: warm the GPU before the window, reuse it between turns, and shut it down at the scheduled end. This implementation has not launched a GPU, changed a deployment, or authorized paid testing.

### Implementation update: November 21 (engineering-only, no deployment)

- Added `cloud_modal/mpeg_trial_core.py` with shared validators, a phase vocabulary, a GPU identity + minimum-VRAM check and an exception-class preserver. The three MPEG batch trial scripts (`mpeg_trial.py`, `mpeg_trial_a100.py`, `mpeg_trial_flexible.py`) now use it and write explicit phase transitions (`cpu_preflight_ok`, `gpu_requested`, `gpu_allocated`, `gpu_identity_ok`, `running:<phase>`, `complete`, `allocation_timeout`, `stopped`, `failed:<ExcClass>`). CPU preflight success is never treated as a GPU validation signal. The batch exception path no longer rewraps errors, so a controller `TimeoutError` is distinct from a model crash. The absolute `stop_deadline` is echoed into the control record and preserved across continuations. See `experiments/mpeg_diffusion/README.md` and `STATE.json`.
- `experiments/mpeg_diffusion/manage.py report --path <result_dir>` is a torch-free local inspection action; it cannot accidentally invoke cloud compute.
- Webcam/queue close-code classification: `site/src/core/connection.ts` adds `CLOSE_LEASE_ENDED=4411`; `site/src/services/queueSession.ts` treats 4409/4410/4411 as terminal; `site/src/services/cameraSession.ts` replaces the misleading phone-only disconnect text with device-agnostic messages. Original protected servers and the queue server are unchanged.
- No new tests were added or run in this pass, no benchmarks or inference, no deployment, no GPU request, no paid API call. Existing vitest regression tests for `closeOutcome` (codes 1006/4401/4409/4410) are unaffected by the additive 4411 handling but were not re-run.

### Implementation update: November 18

- Added `server/session_queue.py`, `server/queued_engine.py`, `server/multi_user_server.py`, `cloud_modal/multi_user_trial.py`, `tools/deploy_queue_demo.py`, and the browser queue/garment persistence services. The original `server/live_server.py` and `server/tryon_server.py` remain unchanged.
- One gateway process owns queue order, leases and deadlines. Two independent spawned model workers use bounded multiprocessing queues (one input and two output batches each), separate model/reference/interpolation state, per-slot compilation caches and cooperative idle waits. No upstream continuous inference/output-scheduler processes or fixed shared tensor names are used by this adapter.
- The new image pins FluxRT source to `32206e8255b085b9075e05d389781bcbc728d513`. The adapter reuses that revision's inference methods; model-library dependencies are not all frozen by this source pin. API compatibility and live quality still require the paid trial.
- Both workers perform sequential warm-up passes at the real image/reference shapes before admission. Handoff waits for a reset acknowledgement; old stream leases/outputs are rejected. These are implemented controls, not a demonstrated isolation result.
- Browser UI supports waiting, approximate ETA, explicit offer acceptance, countdown/warning, requeue, missed-offer pause, Stop, reconnect and shortened turns near demo end. Camera capture stays off while waiting. The selected catalog garment or prepared upload is stored in IndexedDB when available; interrupted garment preparation is not resumed after a refresh.
- Browser result decoding is bounded to one active decode plus the newest pending packet. Old camera encodes, decoded pictures and pose callbacks are discarded after Stop/handoff. Bench numbers distinguish generated frames, received/decoded pictures and different AI pictures drawn; none alone establishes physical screen presentation or full visible latency.
- The CPU portal serves the catalog/upload/prep proxy without invoking GPUs. Only the account operator can start the deployed `open_window` function. It claims a deployment ID once, starts one bounded B200 invocation, and launches an independent CPU watchdog to cancel a GPU request still waiting for capacity as well as running work at the absolute end. User Stop does not cancel the container.
- **Prototype persistence limit:** queue state is in the single GPU gateway, not Redis. A portal restart does not reset it; a gateway/GPU failure ends the window. There is no automatic GPU retry, provider fallback or durable recovery of queue rank after gateway loss. The transactional-store design below remains future production work.
- **Validation so far:** Python syntax parsing, TypeScript compilation and the Vite production build succeeded locally. No functional tests, browser automation, deployment, image-generation API call or GPU run was performed. Two-user FPS/latency, reset isolation, real camera acceptance, rotations, CPU watchdog and cleanup still need runtime validation.

### Operator workflow (after the required cost approval)

From the project folder, rebuild the site before deploying. The helper uses the existing Modal profile and ignored `tools/.env`; it never prints credentials. It checks the built queue bundle and refuses to redeploy while the existing queue GPU function has queued/running work or containers.

```powershell
cd site
npm run build
cd ..
python tools/deploy_queue_demo.py deploy --slots 2
```

This deploys the separate `fynd-tryon-queue-demo` app in `aaryashah/main`; it does not invoke the B200. The private share link is saved as `QUEUE_DEMO_URL` in ignored `tools/.env`. The helper keeps the access token across redeployments, so the same manager link can be reused. CPU image builds, portal use and AI preparation have separate costs.

After estimating/approving the full allocation + prewarm + demo budget:

```powershell
python tools/deploy_queue_demo.py start --minutes 15 --prewarm-minutes 20
```

This books at most 35 minutes from the request, including capacity wait and startup: a planned 20-minute prewarm followed by a 15-minute demo. Late readiness does not extend the absolute end. Queuing or opening the manager link cannot start another GPU. Start/stop resolve functions in the deployed app instead of creating an ephemeral GPU app.

```powershell
python tools/deploy_queue_demo.py stop
```

Stop needs only the authenticated Modal profile, not local access/API tokens. Verify the isolated app has zero queued/running GPU work and containers afterward. A new window needs a fresh deployment ID (`deploy` again after shutdown). `deploy --slots 1` retains the queue as a fallback if two users are not smooth. `--landscape` uses the existing 768x432 shape; the default is 432x768 for phone trials. Model steps (2), reference (512), interpolation (4x), JPEG quality (78) and send cap (20) match the current phone-trial settings.

## 1. What the user experiences

1. Open the same share link, choose a catalog garment or upload and prepare a garment.
2. Press **Join live try-on**. If a ready slot is free, receive an offer immediately; otherwise see queue position and an approximate wait.
3. When offered a slot, tap **Start my turn** within 20 seconds and allow the camera. A visible tap also handles phone/browser camera permission requirements. Waiting users do not stream camera frames.
4. Once the server produces the first usable AI frame for this session, start the **03:00** countdown. Model warm-up and queue time do not consume the turn. Bound the pre-frame connection attempt to 30 seconds so a failed camera cannot reserve a slot indefinitely.
5. Show a warning with 30 seconds left. At expiry, stop camera capture and streaming, clear the rendered live picture, and return a still-present user to the back of the queue. Preserve their garment, prepared upload and garment options.
6. If nobody is waiting, immediately renew the user's turn without restarting their camera. If somebody is waiting, the oldest eligible waiter gets the next free slot.

**Illustration with six users joining together and both slots ready:**

| Time | Two active users | Waiting in order |
|---|---|---|
| 00:00-03:00 | A, B | C, D, E, F |
| 03:00-06:00 | C, D | E, F, A, B |
| 06:00-09:00 | E, F | A, B, C, D |
| 09:00-12:00 | A, B | C, D, E, F |

This example ignores offer/connection/handoff time. In practice each user's timer starts independently, so slots rotate whenever their own turn ends. With six continuously participating users, each waits roughly six minutes between three-minute turns, plus handoffs. Queue estimates must use active deadlines and reserved slots; position alone is not an exact ETA.

## 2. Queue rules and session lifecycle

| Setting | Proposed default |
|---|---|
| Physical live GPUs | 1 B200 |
| Active slots | 2, configurable down to 1 |
| Turn length | 180 seconds from first usable server output |
| Slot offer | 20 seconds to accept |
| Connecting watchdog | 30 seconds after acceptance |
| Heartbeat | Every 5 seconds |
| Reconnect reservation | Up to 15 seconds, never beyond the original turn deadline |
| Automatic repeat | Append to queue tail if still present; renew directly if nobody is waiting |
| Demo end | Revoke all leases, stop all streams, shut down the GPU |

- The server owns the timer, queue order and admissions. Reloading, reopening a socket or changing a browser clock never extends a turn or creates another ticket for the same identity.
- A session has at most one queued ticket or reserved/active slot. Duplicate tabs attach to that session or display its status; they cannot silently take another slot. A browser session identity is sufficient for a private demo; preventing queue evasion across devices requires stronger sign-in later.
- A user who misses an offer becomes **paused** and must tap to rejoin. An expired active user who remains connected is automatically queued. Closing the page or explicitly choosing **Leave queue** removes the ticket.
- **Stop camera** ends that user's turn immediately and leaves the queue; an explicit **Rejoin queue** action remains available. It must not terminate the other user's GPU work.
- Short reconnects keep the same slot and deadline. After the reconnect grace expires, release the slot; returning users join the queue again. Prune disconnected queued tickets too.
- Keep selected garments and prepared images in page memory during turns. Use IndexedDB for uploaded image blobs if refresh recovery is required; do not put camera frames in storage. Queue identity/rank and deadlines resume from server state, not browser claims.
- Visible states: **Preparing garment -> Waiting -> Your turn -> Connecting -> Live (03:00) -> Waiting**, plus **Paused**, **Failed**, and **Demo ended**. Preparation and browsing can also happen independently of queue membership.

## 3. Architecture: one GPU, two isolated engines

```mermaid
flowchart TD
    U[Visitors: catalog and uploads] --> Q[Session coordinator: FIFO queue and turn leases]
    Q --> A[Active slot A]
    Q --> B[Active slot B]
    A --> E1[Isolated FluxRT engine A]
    B --> E2[Isolated FluxRT engine B]
    E1 --> G[One B200 in one GPU container]
    E2 --> G
```

**First prototype: two independent engine processes inside the same GPU container.** Each has its own model state and CUDA context; the GPU shares execution time between them. This uses more VRAM than a shared-model design, but makes session isolation easier to reason about. It does not guarantee both retain single-user speed.

The current `server/live_server.py` has a shared StreamProcessor, reference garment, prompt, latest input/output and temporal state. Raising a connection/concurrency limit cannot safely make that state serve two people. Modal input concurrency permits multiple inputs in a container; application state still needs isolation. See [Modal input concurrency](https://modal.com/docs/guide/concurrent-inputs).

Required engineering:

- Give every slot separate camera input, output buffers, prompts, reference garment, frame IDs, pose tracking, interpolation history and model/reference caches. Never alternate users by overwriting one global garment/reference setter.
- Audit FluxRT process/IPC setup. Each engine needs independent ports, shared-memory names, temporary configuration files and writable runtime paths. The existing launcher writes one `live_tryon_config.json`; replicas need distinct paths or per-worker temporary directories. Warm workers sequentially initially and coordinate compilation-cache writes.
- The pinned engine must support a complete session reset at handoff. Drain/discard in-flight output, clear temporal state and references, then prove a new viewer cannot see an old viewer's image. If a reliable reset is unavailable, worker restart and its warm-up penalty must be resolved before enabling rotation.
- Stop idle engine inference at a safe inference boundary while keeping weights loaded. FluxRT's continuous generation loop must not waste half the GPU on an unused slot. This needs a cooperative pause mechanism rather than arbitrary process suspension.
- Keep **two different queues**: the visitor FIFO for three-minute turns, and one bounded latest-frame buffer per active user. Drop stale camera frames rather than building a long inference backlog. Bound output buffers as well.
- The stream gateway checks session ID, slot generation, lease expiry and worker generation. Revoke the old lease before clearing/reassigning a slot; late packets and old sockets must be rejected. Tokens and uploaded references are scoped to the owning session.
- Live frames travel directly to the allocated GPU slot. The lightweight coordinator handles queue/status, not a new per-frame CPU proxy.

If two replicas waste compute or cannot sustain acceptable video, investigate sharing immutable model weights and batching one recent frame from each user. That requires a batch-capable engine with separate per-user temporal/reference state; adding Modal's batching decorator to today's streaming server is insufficient. Batching can trade latency for throughput, so keep the wait bounded. See [Modal dynamic batching](https://modal.com/docs/guide/dynamic-batching) and [FluxRT architecture](https://github.com/tensorforger/FluxRT).

## 4. Queue coordinator and failure handling

- Serialize **join, offer, accept, expire, leave and reconnect** transitions through one queue coordinator. Allocate at most two leases atomically, including when both slots expire together.
- For a resilient implementation, use a transactional store such as Redis with an atomic admission operation and durable queue order/deadlines. A process-local lock or separate Modal Dict read/write calls do not provide cross-container transactional admission. No extra hosted service is provisioned by this plan.
- Attach a demo-window ID and worker generation to every ticket/lease. On coordinator restart, reconcile persisted records against worker leases before admitting users. On GPU loss, revoke affected leases, preserve waiting order, and show a recovery state rather than silently allocating another GPU.
- Readiness means the engine has loaded, compiled and produced usable nonblank output, not merely that a port is listening. Prewarm the actual resolution/reference shape for both engines before admitting the demo queue.
- Track demo-window end and budget limits independently of browser heartbeats. If a turn would cross the scheduled end, show its shortened available time before acceptance; never promise three minutes past shutdown.
- Keep the B200 warm during the booked window, including brief empty-queue periods. Stop at the end of the window or on an administrator's explicit stop, and verify zero GPU workers remain. Warm idle time still bills.
- Do not copy the current phone trial's per-user `FunctionCall.cancel(terminate_containers=True)` cleanup into this mode. Killing the shared container would disconnect both users. Per-user cleanup releases only that session; only the window controller owns whole-GPU cancellation.
- Garment AI preparation remains independent and can finish while a user waits. Keep its loading/error/retry UI; a failed preparation must not hold a live slot. Preparation has separate API costs and currently is not an India-only processing path.

## 5. Implementation order and deliverables

| Phase | Deliverable | Completion condition |
|---|---|---|
| 1. Session and queue control | Queue state machine, per-user identity/leases, countdown and waiting screens; initially configure one active slot | Fair rotation, refresh recovery, timeout and stale-ticket handling can be reviewed without a paid GPU run |
| 2. Engine isolation | Experimental server with two engines, unique runtime paths, safe pause/reset and frame routing | One GPU container can host two isolated slots; old images/references never reach the next user |
| 3. Scheduled window | Reusable B200 worker, prewarm/readiness, hard end, slot-only Stop/reconnect | Releasing A leaves B live; booked end releases the entire GPU |
| 4. Bounded paid validation | Same B200 settings with one then two live users; exercise at least two rotations | Measure per-user smoothness, latency, fidelity and cleanup before enabling two slots by default |
| 5. Demo rollout | One public-facing link with catalog, upload/preparation, queue and live turns | Phone flow and failure states accepted; budget and admin controls ready |

Proposed files, subject to the initial refactor review:

- `server/session_queue.py`: queue, leases, deadlines and admission rules.
- `server/multi_user_server.py`: experimental engine isolation, routing and resets.
- `cloud_modal/multi_user_trial.py`: separate B200 demo-window app, one GPU container.
- `site/src/services/queueSession.ts`: waiting/offer/turn control and recovery.
- `site/src/share.ts` and `site/src/livegpu.ts`: connect the queue UI and camera lifecycle while reusing catalog/upload/preparation.

Keep `server/live_server.py` and `server/tryon_server.py` unchanged, and keep the existing manager deployments available while the new mode is validated. Do not change resolution, steps, quality or FPS caps to hide a two-user slowdown.

## 6. Validation and decision gate

These are future validation tasks; none were run for this implementation. State a bounded GPU cost and obtain the required approval before the paid run.

1. Compare one versus two users on the **chosen B200**, with matching resolution, steps, reference size, garments and network conditions. This comparison determines sharing capacity, not GPU selection.
2. Record genuine generated FPS separately from interpolated output FPS, received/displayed FPS, visible motion-to-display latency p50/p95, stalls, peak VRAM, GPU utilization and host CPU. The current newest-input timestamp is not sufficient to establish full end-to-end latency.
3. Proposed initial targets: at least 15 displayed FPS per active user, p95 visible latency below one second, no repeated multi-second freezes, and garment quality acceptable to the user on a real phone. These are provisional acceptance targets, not measured results or a promise of single-user smoothness; report genuine AI update rate alongside displayed FPS.
4. Use different people and garments in the two slots. Check prompt/garment switching, simultaneous expiry, early Stop, missed offer, duplicate tabs, refresh, camera refusal, reconnect, worker/coordinator restart and scheduled shutdown. Include several complete handoffs and confirm no person/reference/output crosses sessions.
5. If two active users do not meet the agreed quality/latency bar, retain the same queue with **one active slot** until optimization succeeds. Do not enable three active users before two are demonstrated to work.

**Expected benefit:** predictable and fair access to limited capacity. If two users pass the performance gate, two turns run within each three-minute interval on one paid B200. Sharing does not remove initial GPU availability/warm-up time; scheduled prewarming addresses the demo-start experience.

---

# Historical production plan (2026-11-03)

The section below is retained as history. Current decisions and state are in the plan above and `CONTEXT.md`; older claims about catalog size, deployment, APIs and repository setup may no longer apply.

## Where we are
A working demo: live webcam try-on and photo try-on on our own GPU (B200 on Modal, Mumbai), no outside API.
Not production ready yet. It is a good prototype, not a product.

## What is solid
- Small server (about 690 lines Python: `server/live_server.py`, `server/tryon_server.py`), documented socket protocol.
- TypeScript site that type-checks, pinned dependency versions, reproducible Modal deployment (`cloud_modal/`).
- Measured results and saved working configurations (`cloud_modal/saved/`).

## What blocks production
| Area | Problem | Fix |
|---|---|---|
| Version control | The folder is not a git repo. No history, no review, no rollback. | `git init`, `.gitignore`, first commit. |
| Secrets | A Decart key sits in `site/.env.local`; the Decart SDK and a token proxy are still in `vite.config.ts` and `package.json`. Company policy bans third-party APIs. | Rotate the key, delete the file, remove the Decart code and the `liveai` page. |
| Repo hygiene | `people/` (photos of real people), `benchmarks/` (205 MB), `results/`, logs and screenshots sit in the project. | Move to external storage or a private data folder; keep only small samples. |
| Dead code | Old experiments: `index.html` + `main.ts` (in-browser overlay), `lab3d`, `liveai`, `timewarp`. | Delete, or move to an `archive/` branch. |
| Code structure | `livegpu.ts` is 1184 lines: camera, socket, drawing, garment grid, benchmark and recording in one file. | Split into modules; benchmark/recording become a dev-only module. |
| Server hacks | `launch_live.py` patches `json.load`/`json.dump` and uvicorn to change FluxRT settings. Works, but fragile. | Replace with explicit config in our server, or a small FluxRT patch we own. |
| Tests / CI | None. Only `tsc`. | pytest for the server protocol, unit tests for pure functions, GitHub Actions: type-check, build, lint, tests. |
| Auth | One shared token in the URL, plain string compare, CORS `*`, no rate limit. | Per-brand API keys, short-lived session tokens, origin allow-list, rate limits, constant-time compare. |
| Scaling | One viewer per GPU, 1 to 2 minute cold start, no queue, no autoscale, no monitoring. | Several containers, a queue with a clear "busy" screen, session time limit, metrics and alerts. |
| Legal and privacy | Garment photos carry brand logos (Fendi, Chanel). Camera frames are processed live. | Use garments we have rights to; privacy notice and consent text; confirm every model licence. |

## Framework decision
Keep Vite + TypeScript. Do not move to React or Next.js now.
- Our difficulty is the GPU pipeline, not the screens. A framework would not make it faster or clearer.
- The product we pitch to brands is a "Try it on" button inside their own site (Shopify, custom stores). That needs a small, framework-free widget (a web component), which Vite + TypeScript builds well.
- Use Next.js (or similar) only for a brand dashboard later: catalog upload, API keys, usage. That is a separate app.
- Backend: keep FastAPI. Add a queue and per-brand keys; consider WebRTC instead of JPEG-over-WebSocket only if bandwidth stays a problem.

## Plan
**Phase 0: today to 1 day. Make it safe and shareable**
git init and `.gitignore`; rotate the Decart key and remove Decart code; move `people/` and `benchmarks/` out; delete dead pages.

**Phase 1: 2 to 3 days. Clean code**
Folders: `server/`, `web/`, `deploy/modal/`, `garments/`, `docs/`. Split `livegpu.ts`. One config file. README with a one-command deploy. CI with type-check, build and tests.

**Phase 2: 3 to 5 days. Categories and women**
Test set: 10 garments x several people (men and women), same recorded clips for every run. Decide the 2 to 3 categories we do best (tops, sweatshirts, jackets). Add garment upload with a crop step. Compare CatVTON and similar image models for photo mode.

**Phase 3: about 1 week. Production hardening**
Per-brand API keys and short-lived tokens, rate limits, origin allow-list, logs and metrics, queue and autoscale, session time limit, privacy and consent text.

**Phase 4: after a brand says yes**
Embeddable widget, brand catalog import, dashboard.

## Women's garments (status)
- Women were never tested on camera, only men.
- In the grid: two women's blazers already existed (sage blazer-dress, sand blazer). Added one women's top: Cropped Monogram Sweater.
- Left out: a white cropped shirt (the automatic cut-out removed the white fabric), and dresses and the jumpsuit (upper body first).
- Next: about 10 clean women's top photos we have rights to, and test with women on camera.
