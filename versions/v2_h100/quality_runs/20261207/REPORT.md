# Regular V2 H100 phone test - 7 December 2026

## Result

The user confirmed that the phone connected successfully and the garments looked good overall. They observed occasional flickering and lag, then requested a pause. The GPU app was stopped and independent Modal inventory confirmed zero tasks and no active deployment for this test GPU. See `SHUTDOWN.json` for the verification timestamp and account inventory.

## What ran

- One NVIDIA H100 80GB in rahuldeora/main, Mumbai (ap-south).
- Original V2 weights and settings: 768 x 432, two steps, garment reference 512, tinyVAE, 4x interpolation, JPEG quality 92 and send cap 20 FPS.
- CPU encoder offload and prompt cache; no smaller model or V3 weight edit was tested.
- Original 239-file V2 source manifest unchanged at readiness; isolated run wrappers only.
- Three saved-input smoke previews, page/asset checks and the user's phone session.
- One user at a time. No AI API requests or extra GPU were started.

## Saved preview observations

The white T-shirt colour and silhouette looked coherent. The yellow garment and broad chest graphic appeared, with fine graphic detail softened or altered. The checked shirt's collar, long sleeves and large checks appeared, with local grid distortion around folds. These are smoke checks on one static male fixture, directly resized to the input dimensions, and do not establish fit accuracy or a matched B200 comparison.

Open `saved_smoke/index.html` to view those images. No phone camera frames or recording were saved.

## Limits and next work

The phone result is qualitative feedback. Exact FPS, generated versus interpolated FPS, camera-to-display latency, flicker frequency and an overall accuracy percentage were not measured. The 16 manual checklist cases remain individually unscored. Women/multiple subjects, closed-jacket consistency, two simultaneous viewers, AI uploads and a controlled B200/H100 comparison were not validated by this run.

Testing is paused. A later approved test should reproduce the flicker and lag with agreed measurements and capture permission before changing performance or model settings. No further paid run or automatic retry is authorized by this pause.

## Evidence

- `USER_FEEDBACK.json`: user's observations.
- `SHUTDOWN.json`: independent cleanup inventory.
- `STATUS.json`, `READINESS.json`, `PAGE_CHECK.json`: run state and checks.
- `saved_smoke/smoke_report.json` and `saved_smoke/index.html`: static fixture evidence.
- `quality_cases.json`: manual rubric, unscored cases.

The $6 pre-tax limit was an approved allowance, not a measured invoice. Actual billing was not checked during shutdown.

## Recording supplied after shutdown

The user subsequently supplied a 59-second phone video filming the laptop session. Timestamped-frame review confirms several garment switches and visible arm-motion delay; small chest text is not stable in every sampled frame. Camera/display/WhatsApp artefacts limit flicker attribution. See `video_review/REVIEW.md`. No new GPU or API call was started; exact model FPS, delay and accuracy remain unmeasured.
