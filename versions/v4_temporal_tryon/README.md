# V4 temporal try-on: local experiment only

Run here with Python, NumPy and OpenCV (tested with cv2 5.0.0):

```sh
python -B -m unittest -v
python -B replay.py
python -B replay.py ../../../fynd-livegpu-20261209-030215.mp4
python -B replay.py /path/to/paired/clip --delay 400 --interval 150
```

No network, GPU, model, or video export. Do not commit recordings. A paired
clip directory has `frames.json`, an array of rows like:

```json
{"ms":0,"camera":"0.png","mask":"0-mask.png","generated":"0-flux.png","target":"0-truth.png"}
```

Use increasing capture times, one garment/session, lossless aligned frames,
visible garment masks (255 inside, 0 outside including hands), raw matched
generation and independent aligned truth. The simulator admits the first
frame at or after the requested interval since its last submission, then
delivers it after the specified delay. It does not model queues or compute
backpressure. Reset on every session, cut or garment change with a fresh
revision; input arrays must remain immutable. `refresh` is advisory only.

## 2026-12-14 CPU results

Baseline is holding the latest delayed keyframe, NOT the deployed RIFE
pipeline. Both trials simulate 400 ms delay, 150 ms minimum send interval.

- Synthetic 768x432: 168 post-warmup frames, translating textured square
  with checker target, alternating artificial +8 brightness error, hand
  occlusion. Mean absolute channel error over the whole visible mask
  49.295 -> 3.987. Mean absolute consecutive change while truth was
  identical 1.558 -> 0.208. Coverage 98.9%. Not evidence of FLUX quality.
- 030215 camera-only proxy: first 32 seconds, fixed 240x240 center-lower
  patch, delayed camera as keyframe. Display half is not matched truth.
  635 warp, 37 hold, 108 fallback frames. Coverage averaged 80.2%.
  On accepted pixels only, error 8.177 -> 3.808 (selection favors the
  warp because acceptance uses camera agreement). CPU p50/p95 61.59/145.16
  ms for receive + render, excluding decode, masks, scoring and transport.
  Offline processing, not glass-to-glass latency. Not ready for 30 FPS.

Follow-up: cached the anchor grayscale crop, bounded remap output to the
mask box and shared fixed-point coordinates. Five tests passed, including
clipped margins. Same 030215 replay: 60.11/201.05 ms CPU p50/p95, 80.2%
coverage, MAE 8.171 -> 3.808. No convincing speedup; the tail was worse.
Synthetic coverage 99.1%, MAE 49.295 -> 3.850, still delta unchanged.
No pixel identity claim. Farneback was the largest render cost in the
synthetic profiler. V2's Modal launcher does not serve this code.

Next: profile flow/remap on target hardware, obtain timestamp-matched raw
FLUX outputs and current masks, compare V2 stability and browser time-warp
on identical motions. Camera fallback can expose original clothing and
create seams. Test loss of tracking, folds and occlusions before live use.
No interpolation, skipped inference, or V2 behavior change is claimed.

## CUDA tile experiment (14 December)

`TileMotion` replaces only Farneback with backward local phase correlation
on overlapping 64px windows. CUDA readback is timed; masking, remapping
and display remain CPU-side. Motion above 31px per axis can wrap. The
NumPy reference on synthetic data scored 97.6% coverage, MAE 4.655 and
still delta 0.208. This is worse alignment than OpenCV (3.850), not a
quality win. Six tests passed. GPU comparison below.

`h100_trial.py` defaults to a read-only aaryashah/main preflight. Paid mode
requires a fresh quote and explicit one-run approval. It sends only four
source files, creates synthetic inputs remotely and exposes no live page.
The first ephemeral attempt eec3c2e8 reached a worker too late for its
180s gate. Verified stopped, zero containers. The revised gate prioritizes
CUDA with at least 90s remaining and can skip the CPU control. Deadline
boundaries tested locally only. No automatic retry.

### Measured replay 45d1024d (2026-12-14)

`V4_ANY_REGION=1` opts into unrestricted placement for this offline test
only (default ap-south). Modal selected us-east, NVIDIA H100 80GB HBM3.
Both methods ran on the same host, OpenCV single-threaded, 168 frames
(78 holds and 90 warps), simulated 400 ms delay and 150 ms send interval.

| Method | Wall p50/p95 ms | Warp p50/p95 ms | Coverage | MAE | Still delta |
| --- | --- | --- | --- | --- | --- |
| CUDA tiles | 3.67/4.12 | 3.84/4.22 | 97.6% | 4.655 | 0.208 |
| OpenCV CPU | 7.30/8.38 | 7.96/8.52 | 99.1% | 3.850 | 0.208 |

Delayed hold reference MAE 49.295, still delta 1.558. Keep OpenCV as the
quality baseline. Timings include receive/render only, not segmentation,
FLUX, network or browser. No real garments tested. Verified app stopped,
zero tasks and zero containers in aaryashah/main.

## Offline automatic masks (2026-12-14)

Run `python -B auto_replay.py ../../../fynd-livegpu-20261209-030215.mp4 --start-ms 22000 --limit 90`
from here. A paired clip directory also works; its mask stays independent
ground truth for IoU, coverage and error. Tested with TensorFlow 2.19.0
(`tf.lite.Interpreter`), NumPy and OpenCV. The local, ignored
`.local/selfie.tflite` is Google's [Selfie Multiclass v1](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite).
The loader verifies its SHA-256; no runtime download or upload.

The model labels clothing, not individual products. Keep the largest
connected clothing interior after a 0.75 confidence threshold and erosion.
Do not fill holes. A missed mask flushes pending frames. Tiny mask changes
can keep a still anchor, but only jointly visible pixels can be reused.
Disconnected sleeves, hands misclassified as clothes, multiple people and
target garments extending beyond the original shirt are unresolved.

| 030215 camera only | Masks | Mask ms p50/p95 | Mask + render ms p50/p95 | Accepted fraction |
| --- | --- | --- | --- | --- |
| 2s, still phase | 60/60 | 473.67/638.39 | 502.37/674.38 | 85.7% |
| 22s, hands phase | 90/90 | 465.05/666.71 | 498.95/708.93 | 78.9% |

Hands sampled before the small-jitter hold change. No still holds in the
still sample, so investigate motion gating before claiming stabilization.
Accepted fraction is mean reuse inside predicted masks after warmup, not
mask accuracy. No labeled masks or matched FLUX output in the recording.
Do not put this CPU model on the live critical path. Next: test timestamped
background mask updates with tracking, stale-mask cutoff and occlusion checks.

## Background masking and generation adapter (14 December)

`python -B async_replay.py ../../../fynd-livegpu-20261209-030215.mp4 --start-ms 2000 --duration-ms 6000`
uses the real CPU segmenter and an intentionally delayed copy of the camera,
not generated clothing. Repeat at `--start-ms 22000` for hand movement.
The replay drops inputs more than 33 ms behind schedule. Delay is simulated
at 400 ms with a 150 ms minimum interval. Times below exclude decoding and
display; active means some projected pixels passed the checks, not accuracy.

| Window | Processed / input | Active / processed | Active step p50/p95 ms | Active mask age p50/p95 ms |
| --- | --- | --- | --- | --- |
| Still | 65/136 | 34/65 | 63.48/167.64 | 748/1064 |
| Hands | 89/137 | 14/89 | 81.78/119.67 | 768/1046 |

`AsyncMirror(segment, processor)` accepts an already running, exclusively
owned V2 StreamProcessor-compatible object. Use original-only scheduling
and stability off. Call `step(bgr, capture_ms, epoch, revision)` from one
consumer with increasing capture timestamps and the epoch/revision from
begin_session/set_conditioning. It returns `(bgr, used_pixels, mode)`.
Call `close()` in finally; the caller owns engine shutdown. No V2 live
server is modified. Do not bypass its garment guards in a live deployment.

One segmentation in flight, no pending input queue. Discard masks over
1100 ms old; align from actual mask source and reject changed pixels.
Generation continues through gaps. Retain at most 32 camera inputs for
650 ms, and accept only original results matching timestamp and session.
Show unmodified camera on missing confidence. This fallback can itself
produce visible switching. No deployment until reliable coverage improves.
Next: reduce mask age and profile both optical flow passes on target hardware;
compare against labeled, synchronized camera/FLUX footage.

## Optional CUDA segmentation (14 December)

Both replay commands accept `--backend tflite` (default), `onnx-cpu` or
`cuda`. The latter requires ONNX Runtime GPU 1.23.2 with CUDA 12 and
cuDNN 9. CPU node fallback and runtime retry are disabled for CUDA,
as is TF32. Preprocessing and connected components remain on the CPU.
Do not install CPU and GPU ONNX Runtime packages in the same environment.

Local export environment `.local/convert` uses Python 3.10, TensorFlow
2.19.0, tf2onnx 1.17.0, ONNX 1.17.0 and onnxruntime 1.23.2.
`export_segmenter.py` verifies the TFLite hash and writes `.local/selfie.onnx`
once (FP32 opset 17). A different export must be compared and reviewed
before changing the pinned digest in the H100 runner.

`check_segmenter.py ../../../fynd-livegpu-20261209-030215.mp4 --backend onnx-cpu`
sampled every 32nd frame from the camera half. All 25 nonempty masks
matched TFLite exactly. Full call p50/p95 (ms) after warmup: TFLite
553.72/1133.70, ONNX CPU 644.65/1033.09. This is implementation agreement,
not agreement with human labels. ORT warned about deprecated nearest-neighbor
resize coordinates. Real-frame CUDA agreement remains untested.

After fresh approval only, `V4_SEGMENT=1` selects the segmentation trial
instead of tile motion. The four original scripts, two segmentation scripts
and verified public ONNX export are the only local inputs; no recordings.
Compare ONNX GPU and CPU on 180 synthetic inputs, including 5 warmups.
Report inference including transfers, full mask time, logit error and number
of nonempty CPU masks. Synthetic squares may yield entirely empty masks;
this measures compute, not real garment quality.

### Segmentation trial 05fee529 (14 December)

One NVIDIA H100 80GB HBM3, us-central. Same host, 180 synthetic frames
compared, 175 timed after warmup. Milliseconds p50/p95:

| Backend | Full mask call | Inference including transfers |
| --- | --- | --- |
| CUDA | 8.977 / 10.075 | 2.230 / 2.486 |
| ONNX CPU | 57.585 / 70.377 | 51.060 / 63.023 |

Full median speedup 6.41x. CPU returned 78 nonempty masks; 179/180
binary masks agreed exactly. Maximum absolute logit difference 4.4163e-5.
The report did not preserve changed-pixel count or IoU for the mismatch.
Keep CUDA opt-in pending real-frame comparisons with boundary inspection.
No FLUX, tracking, or webcam latency measured. App stopped, zero tasks
and zero workspace containers verified.

## Combined live experiment

### 2026-12-18: 0187eec3 - visual regression

Stopped on request, verified both apps gone and zero workspace containers.
Review of 115207 versus 20261209-042042 (different movements and garments):
decoded results per recording second 8.85 vs 11.94; mean server output
9.84 vs 18.46; generated counter delta per sampled second 6.70 vs 6.50.
Median ping 141 vs 142 ms. Video motion correlation estimated 248 vs
750 ms but V4 copies live camera pixels, so not a garment latency measure.
The 471 standalone samples are a prefix of the 894 session samples, not
a separate trial. Session median garment age 480 ms, tracked camera 201 ms.

Orange sleeve leakage at 1s, right shoulder holes near 9s, blue polo breaks
up at 18.75-19s, looks intact at 19.2s, breaks up again at 19.4s. Apparent
short sleeves for the sweatshirt at 43s. The renderer copies only the valid
intersection onto the raw camera, scoring coverage against an already
reduced visible mask. Prefer complete fresh FLUX frames over partial warps.
Check support against the intended garment silhouette and distinguish real
occluders from tracking loss. Do not fill hand holes indiscriminately.
Keep V2 for demos until matched replays show improvement.

`python -B diagnose_operator.py b359199d56` checks only local hashes.
Append `plan --modal-profile ycgqyay --workspace ycgqyay` for offline settings.
Additional arguments are passed to the real operator; paid actions require
fresh approval. Keep child process logs private. The wrapper reports Python
exception types and locations without printing their messages.

2026-12-16: `operator-live-b359199d56` deployed as 9f050080; Mumbai H100
capacity wait through the window, no engine readiness. App and watchdog
stopped, zero containers verified. No live performance data.
Chrome smoke passed (65 received frames, 10 stand-in generations, 3 results
sent, both revisions decoded). Not a performance or visual benchmark.
Earlier Mumbai build reached engine readiness but recorded no generations;
the reason for the prior disconnect remains unknown.

From this folder, `python -B prepare_live.py` creates a new `.local/live-<id>`
directory using the existing V2 BUILD inputs and the compared ONNX export.
It stages the TypeScript and server changes only inside V4. Build requires
the existing project Node dependencies. Verify the printed directory with
`python -B rehearse_live.py .local/live-<id>` and `python -B -m unittest`.
The rehearsal uses FastAPI TestClient, real JPEGs and a mock engine, mask
and pose. It does not need a camera, GPU, downloaded FLUX weights or network.

On Windows, `python -B rehearse_live.py .local/live-<id> --browser` opens
one temporary headless Chrome tab with synthetic media on loopback only.
It starts the built page, checks the first decoded revision, clicks another
catalog garment, requires a decoded tracked result for the second revision
and presses Stop. This is a transport test, not a garment quality test.

To locate a stalled session, compare `/health` deltas in order:
`v4_connected` / `v4_ready`, `v4_conditioning` / `v4_conditioned`,
`v4_binary` / `v4_offered` / `v4_fed` / `v4_submitted`, `generated_total`,
`v4_keyframes` and `v4_sent`. These transport counters persist for the
process, not across container restarts. Tracking and mask counts reset on
garment changes and disconnect. Check `v4_busy`, `v4_denied`, `v4_last_close`
and `v4_session_errors` before reconnecting; a normal 1000 close alone
does not distinguish a deliberate stop from a proxy disconnect.

`python -B prepare_operator.py .local/live-<id>` seals a fresh build once
and prints the separate operator path. Use `plan --modal-profile ycgqyay
--workspace ycgqyay` for the selected workspace. Do not start without a fresh
cost/time approval. This operator scopes names to `fynd-tryon-v4-live-`,
uses Mumbai H100 only and retains the CPU watchdog, deadline backup and
single-attempt lease. It does not inherit the any-region offline trial.
Use only the printed V4 operator and explicit workspace/profile, never V2
deployment defaults. Do not upload `.local` itself.

`live_bridge.py` runs the strict CUDA segmenter asynchronously (250 ms
mask cutoff) and the OpenCV quality-baseline tracker. Local direct launches
can select experimental `V4_TRACKER=cuda_tiles`; the Modal test image
selects OpenCV. V2 still computes interpolation but publishes only FLUX
originals to the bridge. Browser delivery remains capped at 20 FPS. Do
not select paced output or V2 stability for this experiment.

Tracked pixels cover only the visible interior of the source clothing.
Original clothing can remain visible at edges and on uncovered sleeves.
On mask loss, send only a fresh matching FLUX original or wait, never
substitute the raw camera as a generated frame. Check garment switches,
fast motion, sleeve coverage and edge seams before any release.
The V4 report separates `flux`, `hold`, `warp` and first-draw input ages.
These are browser timestamps, not independently measured motion latency.
No live GPU quality, combined throughput or latency numbers yet.

Attempt aeb014fe failed before GPU deployment: Modal rejects `retries=0`
for web functions. The corrected operator omits this parameter, retains
the single-attempt lease and imports both SDK definitions before deploying
the watchdog. Local import passed with network blocked. Use the rebuilt
operator for the latest tested build, not a previous run's operator.
