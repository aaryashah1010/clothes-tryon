# Regular V2 H100 phone/webcam quality check ? 7 December 2026

## State
Prepared locally. No paid run approved or started for this test. Provider selection is pending: the user declined serverless deployment and was asked whether existing Modal credits may be used for this temporary test or a dedicated H100 rental is required.

## What is under test
The recorded V2 H100 implementation uses unchanged FLUX.2-klein-4B weights, CPU encoder offload and prompt caching. No V3 compression edits are part of this check. The original V1/V2 manifests and runtime source must remain intact. Use a version-specific wrapper and isolated cache/results paths.

## Scope and order
1. Read-only account, model-storage and frozen-source checks; no inference, deployment, model download or paid API call.
2. After provider choice and separately quoted-cost approval: prebuild/import the selected runtime on CPU if needed. Do not redownload existing complete weights.
3. Start one H100 only. The proposed GPU window is at most20minutes including allocation, compile and warmup. Fixed shutdown, no automatic extension or paid retry. Stop after5minutes if GPU allocation has not succeeded.
4. Verify the actual GPU identity, private complete phone URL, stylesheet/script responses and a nonblank warmup frame. Keep tokens out of reports and public URLs.
5. Run Q01?Q16 as time allows. Prefer at least two consenting people including a woman for women-subject evidence. If only one person is available, explicitly mark that coverage gap. Turn the phone horizontally when preserving the recorded768x432 baseline. Portrait432x768 is a separately labelled geometry, never a matched-resolution comparison.
6. Stop the exact app/instance and verify zero remaining scoped GPU work. Download logs/reports without invoking GPU inference again.

## Settings to preserve
FLUXRT revision32206e8255b085b9075e05d389781bcbc728d513; two steps; garment reference512x512; tinyVAE; interpolation exponent2; JPEG92; send20FPS; spatial cacheoff. Do not reduce resolution, denoising steps, JPEG quality or frame rate to manufacture an improvement. Record exact dimensions, library versions, GPU identity, prompt and preprocessing in the report.

## What to measure
- Manual garment fidelity: colour, pattern/logo, neckline/sleeves/length, opening/closure and retained source-shirt prints.
- Person and motion: face/background preservation, hand occlusion, flicker, freezes and recovery.
- Transport: actual generatedFPS separately from interpolated/received/drawnFPS, observed delay, garment-switch time and reconnect outcomes. A request round trip is not automatically glass-to-glass latency.
- Retain every attempted case, including failures. Use0=wrong,1=minor visible issue,2=correct for applicable dimensions. Null means not assessed. Report reviewed cases/pass counts with denominator and subject/device coverage. Do not invent a universal accuracy percentage or treat model similarity to its own output as ground-truth accuracy.

## Evidence and privacy
No automatic webcam image or recording persistence is authorized. User may voluntarily save screenshots/recordings using the page/phone and share them for review. Existing authorized saved person fixtures can be used for smoke checks, labelled as such. A controlled B200-vs-H100 image comparison would need identical saved inputs/settings plus separate approval to run a B200; prior unmatched live sessions do not establish hardware quality differences.

## Proposed temporary Modal budget (only if user chooses it)
Manager rahuldeora/main, ap-south; oneH100;20minute GPU deadline. With the current wrapper limits of up to16physical CPU cores/64GiB, list-rate requested/max-resource compute for20minutes is about$3.24 at the narrow-region1.75multiplier. Proposed total allowance$6 before tax for one CPU runtime setup plus the one GPU attempt and small CPU portal/check overhead; storage/network extra. This is an estimate, not a provider-enforced dollar cap or a current approval. No AI garment-preparation API requests or secondGPU. Dedicated-provider terms require their own quotation.

## Deliverables
A completed quality_cases.json, saved timing/log summaries, a concise pass/fail report with limitations, any voluntarily supplied visual evidence, and verified shutdown. Human review remains required.
