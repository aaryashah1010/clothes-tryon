# Step 1: input parity audit, B200 path against this H100 copy

Every claim below is enforced by `tests/test_b200_parity.py` (it reads the frozen
V1 payload and fails on any future drift) unless marked "inspected only".
"V1" is `versions/v1_normal_b200/project/` (the frozen B200 demo); "ours" is this folder.

## Verified identical (no change needed)

| What reaches the model | B200 path | This copy | Evidence |
|---|---|---|---|
| Camera crop & colour order | browser centre-crop at model aspect, JPEG upload; server `cv2.imdecode(IMREAD_COLOR)` (BGR) -> `crop_maximal_rectangle` -> `cv2.resize(INTER_AREA)` | same code path (`server_h100.py Live.feed`) | inspected: V1 `live_server.py:225-237` = ours; test pins resize/crop markers |
| Camera upload JPEG quality, **including automatic lowering on slow links** | start 0.75; congestion >200 ms over best RTT: -0.03 (floor 0.50); clear <80 ms: +0.01 (cap 0.80) | identical constants in `core/rateControl.ts` | test: minified `Math.max(.5,e-.03)` / `Math.min(.8,e+.01)` / `=.75,` present in the V1 bundle and the same numbers in ours |
| Camera frames in flight | V1 page: 4 (`Tn=4` in the bundle) | `baseline` profile: `max_inflight: 4` (now the default) | test: profile + defaultPolicy |
| Garment reference build | 512x512 white square, garment fit at 0.94 (minified `481.28/Math.max`), JPEG 0.9 data URL | identical `services/garmentImage.ts` | test |
| Garment upload crop JPEG | 0.92 | 0.92 (`garments.ts`) | test |
| Garment decoding & transparency | `IMREAD_UNCHANGED`; RGBA alpha-composited onto white; `BGR2RGB`; resize to 512x512 in the engine | same operations | inspected; **the float-cast difference in the compositing line is arithmetically identical under NumPy 2.2.6 (confirmed), so it is parity, not a fix** |
| Instruction text | 17 sentences (tops/bottoms/outfit lines, sleeves, hood, front states, pattern, lengths) + `DEFAULT_PROMPT` | byte-identical | test: every sentence found verbatim in the V1 built page AND in ours |
| Prompt cap | 600 characters, page and server | same | test |
| Seed / steps / sizes / decoder | seed 52, 2 steps, 768x432, 512x512 reference, tiny VAE, spatial cache off, interpolation exponent 2 | same (`profiles/*.json` validated against `version.json`) | test |
| Output encoding | JPEG 92, send cap 20 FPS (forced server-side) | `args.jpeg_quality, args.send_fps = 92, 20` | test |

## Differences found, and what was done

| # | Difference | Disposition |
|---|---|---|
| 1 | **Text encoder**: B200 `gpu_resident`; the H100 copy used `cpu_offload_cached` (new instruction ~3.1-3.6 s measured on B200 vs ~32-38 ms resident; the 26 Nov B200 run also measured small pixel differences, MAE 0.24-0.44, between offloaded and resident outputs) | **Fixed (Step 2)**: `gpu_resident` everywhere in this copy (`config.py`, `profiles/`, `launch.py`, `runpod/provision.py`, bench) |
| 2 | **Display behaviour**: the 9 Dec H100 test ran `latency` (2x interpolation, 2 in flight, no fading, 100 ms hold); B200 ran 4x/4/fading/700 ms | **Fixed (Step 3)**: `baseline` is the default profile and the page's `defaultPolicy` |
| 3 | **Page default policy** (`v2Metrics.ts`) said `latency` | Fixed with #2 |
| 4 | **Protocol shape**: V1 sends `{"prompt"}` and `{"garment"}` as two messages; this copy sends one atomic `{"conditioning"}` | Kept (identical content reaches the model; the atomic form prevents a prompt/garment mismatch race). Inspected only |
| 5 | **Connection**: the 9 Dec test went through the Runpod web relay (~0.5 s round trip) | Environment, not code. The paid run reports RTT so transport can be separated from the model |
| 6 | **Server pose before every send** (~35-44 ms, both versions) | Unchanged by default; Step 4 adds the off-by-default `on_demand` switch |

## Step 4 switches (every default = B200 behaviour; one flag each; tested with stand-ins)

| Switch | Default | What it does | Pixel effect |
|---|---|---|---|
| `--pose-mode on_demand` | `sync` | pose runs only when the page needs it (time-warp on, or long sleeves / non-midi bottoms - exactly `bareOnScreen`'s rule, `core/poseNeed.ts`); each pose is still computed on its own picture before its own send. The page keeps `serverPose` and **never starts its own AI-picture tracker** (`loadTrackers` is only called with `!serverPose`); tested for both needed and not-needed garments | none (metadata only) |
| `--noop-pipeline-profile` | off | replaces upstream `pipeline.profile` (a dozen silent `torch.cuda.synchronize` per picture) with a no-op from our process; FluxRT files untouched | none (removes only synchronisation stalls) |
| `--cache-garment-latents` | off | memoizes `pipe._encode_vae_image` for the 512x512 reference only (camera is 768x432: shapes never collide), **as an instance attribute on the pipeline object - the upstream pipeline is not copied or rewritten**; first reuse per garment is verified bit-exact, any mismatch disables the cache for the session | none when verification passes; cache self-disables otherwise |
| `--scheduler-mode immediate_original` | `paced` | publishes only the real picture, immediately. B200-like pacing stays the default because the in-between frames are what makes 4x look smooth; the switch exists to measure the delay/smoothness trade-off | none per picture; fewer pictures shown |
| `--compile-mode reduce-overhead|max-autotune` | `default` | wraps `torch.compile` with a mode for the load only | must be proven on the GPU (pixel compare + recompile count) before any use |
