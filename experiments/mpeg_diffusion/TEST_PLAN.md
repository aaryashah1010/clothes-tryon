# Saved-photo experiment: status and next test

## Engineering-only phase, 2026-11-21

No new paid request is authorised. The three batch trial scripts now share
`cloud_modal/mpeg_trial_core.py` for id validation, zip unpacking, phase
tracking, GPU identity verification and exception-class preservation. CPU
preflight success is explicitly not a GPU validation signal; the control
dict and the saved `summary.json` record the actual phase reached. See the
top of `README.md` and `STATE.json` for the full list of changes.

For local inspection without touching Modal:

```powershell
python -m experiments.mpeg_diffusion.manage report --path experiments/mpeg_diffusion/artifacts/flex-b4cf9b4bf61343b886aa3a790a450c83
```

## Current result: alternative GPU window ended without allocation

The November 20 Mumbai alternative-GPU window expired at its original
**19:47:17 IST** deadline. A100-80GB requests, a lower CPU reservation, and
finally one request accepting A100-80GB or RTX-PRO-6000 all remained queued.
These were sequential requests within the same window, not concurrent GPUs.

**18 cloud CPU checks passed; no GPU inference ran.** No full-model parity,
calibration maps, comparison pictures, quality findings or FPS results exist.
The final app stopped at **19:47:24 IST**. Read-only verification at
**19:49:27 IST** confirmed zero workspace containers and zero GPU backlog,
workers and running inputs; the cloud control record is closed/finished.

Private evidence: `artifacts/flex-b4cf9b4bf61343b886aa3a790a450c83/`.
The original application remains unchanged and the experiment is isolated.
No additional paid request is authorized by this status update. The next
step is to explain the allocation failures and agree on a useful testing
approach before another paid run. Read-only billing checked at 20:01 IST: this alternative window recorded $0.01704987; all seven photo-test apps across the three windows total $0.04797201, CPU/memory/network only with no GPU charge line. Recent usage can update. Evidence: `artifacts/billing-check-20261120-latest.json`.

## Earlier L40S result: retry stopped, no GPU allocation

The approved November 20 retry ended at the original **19:17:42 IST** deadline.
Modal again could not allocate a Mumbai L40S. The final app stopped at
**19:17:46 IST**; zero workspace containers, GPU backlog, workers and running
inputs verified. No GPU inference, full-model parity, fitted maps, paired
outputs, quality assessment or FPS measurement took place.

**18 cloud CPU checks passed.** Exact-input visual review found a fixture bug:
the old portrait-to-wide crop left mostly faces visible. Cancelled the queued
original request and verified its app stopped before continuing with corrected
inputs. The builder now uses aspect-preserving gray padding so faces, whole
shirts and arms remain visible. Added and passed two geometry checks. Old
inputs are preserved; the corrected contact sheet was manually reviewed.

The corrected continuation kept the same absolute cloud deadline and the same
$2.50-before-tax allowance. It did not reset the approved 20-minute window or
run a second GPU concurrently. The optional `--stop-deadline` is enforced by
the controller/watchdog and checked again before GPU submission. Progress
output now reports remaining seconds when resuming an existing deadline.

Current private bundle: `artifacts/smoke-inputs-v2-pad.zip` (3,229,213 bytes),
SHA-256 `f8a2a6dd9b75f33c8e6bdf1cf3f0bd6cebc9df3a50f82d98a076dd7052b8f2d8`.
Review: `artifacts/input-review-v2-pad.jpg`.
Final run: `900c94c39f9a4c948fb1d93db174cace`, app
`ap-g8t08zxvfc8AKa8pX60dBA`. Private outcome, logs, cleanup evidence and billing:
`artifacts/l40s-900c94c39f9a4c948fb1d93db174cace/`.

Recorded cost for this approved retry window (original queued app plus
corrected continuation): **$0.01519343**, CPU/memory/network only; no GPU cost
line. Recent usage may update; this is not a card-payment record or final
invoice. Earlier approved attempts are excluded from this figure.

All 455 normal application files and their local backup still match. Default
mode remains baseline; no normal deployment or public link changed. Another
paid attempt, different GPU or webcam run needs a new quote/approval. Consider
a different Mumbai GPU capacity pool before repeating L40S allocation again.

## Inputs and scope

- Three independent existing outdoor calibration source photos, each with
  0%, 4% and 8% inset crop views, then aspect-preserving padding: nine views.
- Three separate existing studio evaluation photos, including a graphic tee.
  Source and normalized-view hashes are disjoint from calibration.
- Existing `m-polo-stripe` garment; current top replacement/pattern instruction.
  No garment preparation API calls or new model/photo downloads.
- Fixed 768x432, two steps, tiny VAE and 512x512 garment reference.
- Small single-garment smoke test only; not general or temporal validation.

## Sequence when capacity is approved and available

1. CPU source/cache checks and all 18 configuration/input/tensor tests. Failure
   prevents GPU submission. Source hashes normalize CRLF to LF and require a
   clean checkout of the pinned FluxRT revision. No weight downloads.
2. Independent cloud stop acknowledgement before the sole GPU request. One GPU
   maximum, single-use container, zero retries. Both watchdog and controller
   cancel the exact scoped call; an absolute deadline can shorten the window.
3. Native versus experimental eager baseline parity on two evaluation photos:
   normalized max pixel difference <=1/255 and mean <=0.0001. Stop on failure.
4. Fit FLUX K/V maps from nine calibration views, 64 complete parent cells/view.
   No DiT training, placeholder maps or H3 weights.
5. Compare paired eager baseline/mixed outputs on three separate evaluation
   photos. Warm both modes, alternate order and synchronize CUDA timings.
6. Save reports/logs/PNGs/maps privately in volume
   `fynd-tryon-mpeg-experiments/<run_id>/`. Verify GPU shutdown before retrieval
   and inspect stripes, sleeves, face/background preservation and HR/LR seams.

Timing includes reference encoding, denoising, VAE round trips, final decode
and CPU transfer. Excludes PNG saving, cold loading, RIFE, JPEG, camera,
network and pose. Both modes share resident maps/model; these memory peaks do
not estimate separate production processes. No compiled B200 or live FPS claim.

## Cost approval

Official [Modal rates](https://modal.com/pricing), checked November 20:
L40S $0.000542/s, CPU $0.0000131/core/s, RAM $0.00000222/GiB/s, with the
[Mumbai narrow-region multiplier](https://modal.com/docs/guide/region-selection)
1.75x. At 8-16 CPU cores/32-64 GiB, 20 minutes is about $1.51-$1.88 compute;
allowance quoted $2.50 before tax including CPU setup, network/storage extra.
The dollar amount is an estimate; the enforced limit is time. Approval for
the completed window does not authorize another paid run or GPU substitution.

## Repeat command: fresh approval required

```powershell
$env:PYTHONUTF8 = "1"
.venv-deploy/Scripts/python.exe -m modal run --profile texel --env main cloud_modal/mpeg_trial.py --input-bundle experiments/mpeg_diffusion/artifacts/smoke-inputs-v2-pad.zip --minutes 20
```

Do not run automatically. The L40S request has failed to allocate in two
approved windows. Agree on capacity/GPU choice and quote its cost first.
Webcam movement, flicker, tracking, display FPS and delay need a later isolated,
separately approved live comparison if saved-photo results justify it.

## Earlier attempts retained privately

- First window: run `59075a805440444c919a7e54521368e8`, app
  `ap-mm4HfczbXaTC9sczA070Tk`, allocation timeout; stopped 17:54:42 IST.
- Current window original: run `22ffeae9848f4224a3a3268b7ffbffcd`, app
  `ap-LNJLn1QiOHPPH3uJaj96sd`, cancelled queued for input correction;
  stopped 19:07:23 IST before corrected continuation.
- Old `artifacts/smoke-inputs.zip` is preserved, SHA-256
  `9ba3295e0d6b555c3cfbff8aa962695ea7bec50729b3e8d115ba1b8ed28891ae`.
  Its top-aligned fit crops are unsuitable for a garment-quality comparison;
  use the corrected bundle instead.
