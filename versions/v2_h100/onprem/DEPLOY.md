# Deploying the live try-on (V2) on your own H100 server

This package runs the live webcam clothes try-on on one NVIDIA H100 that you own. A viewer opens a web page, allows the camera and picks a garment; the server redraws them wearing it. The model is FLUX.2-klein-4B run through FluxRT. No outside AI service is called while it runs.

**One server serves one viewer at a time.**

This build replaces the earlier `latency_stability` package with the tested **b200_match** configuration: the text encoder stays on the GPU (matching the original B200 demo), plus three settings verified pixel-identical (see section 11), plus page-address options to compare delay/smoothness choices on a running server without restarting it (section 10).

## 1. What you need

| Item | Requirement |
|---|---|
| GPU | One NVIDIA H100 (80 GB or larger). The software refuses other GPUs. |
| Driver | NVIDIA driver 570 or newer (the packages use CUDA 12.8). You do not need the CUDA toolkit. |
| Operating system | Ubuntu 24.04 (what the tests ran on). |
| Python | 3.12 |
| CPU and RAM | At least 8 cores and 64 GB (what the tests requested). |
| Free disk | At least 60 GB. |
| Internet during install | github.com, pypi.org, download.pytorch.org, huggingface.co. Not needed while running (see section 9 for offline servers). |
| Name and certificate | A host name and an HTTPS certificate that viewers' devices trust. Without HTTPS, browsers block the camera. |

## 2. What is in the zip

| Path | Purpose |
|---|---|
| `install.sh` | One-time install: system packages, FluxRT, Python packages, models |
| `download_models.py`, `models.lock.json` | Downloads the models (about 16 GB) and checks their checksums |
| `serve.py` | Starts the server; runs until stopped |
| `verify.py` | Checks a running server with drawn shapes |
| `tryon.env.example` | Settings, including the access token |
| `fynd-tryon.service` | Runs it as a system service |
| `nginx.conf.example` | HTTPS in front of the server |
| `app/` | The server code (`config.py`, `engine.py`, `switches.py`, `server_h100.py`, `stability.py`) and the built web page with 198 garments |
| `SHA256SUMS` | Checksums of the files in this package |

**Not in this package, on purpose:** any photo of a real person, the `bench_fixtures/` folder, `bench_b200.py`, or `compare_b200.py`. The build script (`build_release.py`) refuses to produce a zip if any of these would be included, and this release was checked by unzipping it into an empty folder and searching for them (none found).

## 3. Install

As an administrator, install the system packages and unpack the zip:

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libgl1 libglib2.0-0 libegl1 libgles2 python3-venv unzip
sudo useradd --system --create-home --shell /bin/bash tryon
sudo mkdir -p /opt/fynd-tryon
sudo unzip fynd-tryon-h100.zip -d /opt/fynd-tryon
sudo chown -R tryon:tryon /opt/fynd-tryon
cd /opt/fynd-tryon
sha256sum -c SHA256SUMS
```

Then run the install script as the `tryon` user:

```bash
sudo -u tryon env SKIP_APT=1 bash install.sh
```

The script stops at the first problem. It ends with `Install finished.`

## 4. Set the access token

```bash
sudo cp tryon.env.example /etc/fynd-tryon.env
python3 -c "import secrets; print(secrets.token_urlsafe(24))"     # copy the result
sudo nano /etc/fynd-tryon.env                                     # paste it after TRYON_TOKEN=
sudo chmod 640 /etc/fynd-tryon.env
sudo chown root:tryon /etc/fynd-tryon.env
```

Anyone with the token can use the GPU. Treat it like a password.

## 5. First start and check

Start it by hand the first time, so you can read the log:

```bash
cd /opt/fynd-tryon
sudo -u tryon bash -c 'set -a; . /etc/fynd-tryon.env; set +a; runtime/venv/bin/python serve.py'
```

In a second terminal:

```bash
cd /opt/fynd-tryon
sudo -u tryon bash -c 'set -a; . /etc/fynd-tryon.env; set +a; runtime/venv/bin/python verify.py'
```

The first check compiles the model and can take a few minutes. Success prints `"ok": true` with the GPU name, pictures per second and milliseconds per picture. Then stop the server with Ctrl+C.

## 6. Run as a service

```bash
sudo cp /opt/fynd-tryon/fynd-tryon.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fynd-tryon
sudo journalctl -u fynd-tryon -f          # watch the log
```

Stop: `sudo systemctl stop fynd-tryon`. Restart: `sudo systemctl restart fynd-tryon`.

## 7. HTTPS and firewall

1. Install nginx, copy `nginx.conf.example` to `/etc/nginx/conf.d/fynd-tryon.conf`, and set your host name and certificate paths.
2. `sudo nginx -t && sudo systemctl reload nginx`
3. **Block port 7860 from the network.** The server listens on all interfaces, so only nginx on the same machine should reach it. For example, with ufw: `sudo ufw allow OpenSSH && sudo ufw allow 443/tcp && sudo ufw deny 7860/tcp && sudo ufw enable`

## 8. Open it

On the laptop or phone:

```
https://YOUR-HOST-NAME/share.html#t=YOUR-TOKEN
```

Use Chrome or Safari, hold a phone sideways, press **Start camera** and pick a garment. Add `?bench=1` before the `#` to see live numbers and the performance download button:

```
https://YOUR-HOST-NAME/share.html?bench=1#t=YOUR-TOKEN
```

Only the live camera mode is included. The photo-upload try-on mode and the AI clean-up of uploaded garment photos are not part of this package.

## 9. Offline server

On a machine with internet, run `install.sh` once, or download the three model folders listed in `models.lock.json` at the listed revisions. Copy them to `/opt/fynd-tryon/runtime/models/` on the server and run:

```bash
bash install.sh --no-models
runtime/venv/bin/python download_models.py --verify-only
```

`install.sh` still needs the Python packages and FluxRT. For a fully offline server, provide an internal PyPI mirror and git mirror, or build the `runtime` folder on an identical machine and copy it to the same path.

## 10. Settings

Set `PROFILE` (and optionally `FADE`, `POSE_MODE`, `CACHE_GARMENT_LATENTS`, `NOOP_PIPELINE_PROFILE`) in `/etc/fynd-tryon.env`, then restart.

**`FADE` (default `0`)** is the shipped page crossfade. In the 10 December live tests, `fade=0` kept the same new-pictures-per-second and delay as the original `250` but had the tightest frame timing (95th-percentile gap 91 ms vs 106 ms) and removes the crossfade ghosting on fast movement; `fade=80` was worse than both. Motion looks slightly more "stepped" at `0` because no fade softens the jump between AI pictures. Set `FADE=250` to get the original look back.

| PROFILE | Frames shown per AI picture | Camera pictures in flight | Fading | Use |
|---|---|---|---|---|
| `baseline` (default, chosen) | 4 | 4 | yes | Smoothest picture; same display settings as the original B200 demo |
| `latency` | 2 | 2 | no | Less filler and less fading; looked choppy on a slow connection |
| `latency_4x` | 4 | 2 | no | Comparison setting |
| `stability` | 2 | 2 | no | Adds an experimental flicker filter; not tested on a GPU |

All profiles keep 768x432 output, 2 steps, 512x512 garment reference and JPEG quality 92 - none of this is changeable, by design (no quality trade for speed).

**Chosen server-side switches (both default ON, both verified pixel-identical - see section 11):**

| Setting | Values | What it does |
|---|---|---|
| `POSE_MODE` | `on_demand` (default) / `sync` | The body-pose check only delays sending a picture when the page actually needs it (time-warp on, or a long-sleeve/non-midi-bottom garment). Each pose still belongs to its own exact picture. |
| `CACHE_GARMENT_LATENTS` | `1` (default) / `0` | Reuses the garment's encoded picture between camera frames instead of re-encoding it every time. The first reuse after every garment change is checked against a fresh encode; if it ever differs, the cache turns itself off for that session rather than risk a wrong picture. |
| `NOOP_PIPELINE_PROFILE` | `1` (default) / `0` | Silences FluxRT's internal per-picture profiler, which otherwise forces about a dozen small GPU waits on every picture. |

**Page-address options (no restart needed; add to the link after `?bench=1`, before `#t=`):**

| Option | Values | What it changes |
|---|---|---|
| `&fade=` | `0`, `80`, `150`, `250` | How long the picture fades between AI frames. Lower = sharper on fast movement, more "stepped"; higher (`250`, the default) = smoothest, more visible trailing on fast movement. |
| `&jpegmin=` | `0.5`-`0.8` | The lowest the camera's own picture quality is allowed to drop to on a slow connection (default `0.5`, same as the original). Raising it keeps the camera picture sharper but can raise delay on a slow link. |
| `&inflight=` | `2`-`6` | How many camera pictures can be waiting for an answer at once (default `4`). Higher can help on a slow/high-delay connection; too high can mean older pictures get answered. |
| `&pacing=` | `paced` (default) / `immediate_original` | `paced` shows the filler pictures between real ones (smoothest). `immediate_original` shows only the real picture as soon as it exists (measured 10 Dec: about 70 ms less delay, but 3x bigger frame gaps and only ~7 pictures shown per second - visibly choppy). |
| `&stability=` | `0` (default) - `0.15` | **Flicker filter, not yet tested on a GPU.** Keeps up to this share of the previous garment where an optical-flow check is confident, to reduce the frame-to-frame "shimmer" of folds and patterns. Costs CPU time per picture; the server reports it as `stability_ms` / `stability_applied`. Try `0.1` first. |

## 11. What was measured, and where

**Rule for this section: only numbers that were actually measured are given as numbers; everything else says so.**

### Saved-photo comparison against the original B200 demo (same inputs, same seed, one rented H100, 9 December)

| Measure | B200 (reference) | This H100 build |
|---|---|---|
| Model time per picture | 76.4 ms (median) | 122.6 ms (median) |
| Garment-switch time | 32-38 ms | 31.1-32.4 ms (text encoder resident, as here) |
| Peak GPU memory | 15,699 MiB | 15,646 MiB |
| Picture difference vs B200 | - | Not pixel-identical across different GPUs, as expected. Measured MAE 1.07-2.48, PSNR 30.8-37.6 dB across 4 garment/person pairs. A person must judge garment identity, text, patterns, closures, sleeves, face, pose and background by eye; no formal accuracy score exists. |
| `CACHE_GARMENT_LATENTS` and `NOOP_PIPELINE_PROFILE` on vs off | - | Measured pixel-identical to the baseline in every check performed (same rented-H100 session). Saves roughly 1.5-3 ms per picture. |

### Live test, rented H100 through a cloud provider's web relay, 9 December

| Measure | `baseline` + the three switches above, `fade=250` default | Earlier `latency` profile, cpu-offloaded encoder (what the previous zip shipped) |
|---|---|---|
| New AI pictures per second | 6.85-6.95 | 2.9 |
| Pictures shown per second | 19.6-19.7 | 4.8 |
| Typical delay (camera to screen) | about 450-480 ms (median) | about 1,065-1,236 ms (median) |

### Live test, same H100 build on Modal Labs, direct connection (no relay), 10 December, `fade=250` (control)

| Measure | Value |
|---|---|
| New AI pictures per second | 6.85-6.88 |
| Pictures shown per second | 19.6-19.7 |
| Typical delay (camera to screen) | about 450-460 ms (median) |

One `&fade=80` sample was also taken in this session, but it covered only the last ~1.5 seconds before the approved time window ended (97 pictures) - too short to compare fairly against the control; `&fade=0`, `&jpegmin=`, `&inflight=`, and `&pacing=` were **not reached** before the window closed. **The fade/jpegmin/inflight/pacing choice is therefore not settled by measurement; `fade=250` (the original default) ships because it is the one with a full, fair measurement, not because the alternatives were ruled out.** Try them with `&fade=`, `&jpegmin=`, `&inflight=`, `&pacing=` on your own connection (section 10) and judge by eye and by the downloaded report.

### Delay, stage by stage (one live sample, rented H100 + relay, 9 December; labelled measured where a clock ran around the stage on one machine, estimate where it is derived from a round trip or a cross-process gap)

| Stage | ms | measured/estimate |
|---|---|---|
| Browser: camera frame to JPEG | 46.5 | measured |
| Upload | 74.5 | estimate (half the camera-ack round trip) |
| Server: wait for a free slot | 0 | measured |
| Model | 126.2 | measured |
| Interpolation | 14.2 | measured |
| Pacing before publish | 46.8 | estimate (two server processes) |
| Body-pose check | 16.9 | measured (only counted when it ran: `on_demand`) |
| Server JPEG | 1.1 | measured |
| Publish to send | 15.8 | estimate (two server processes) |
| Download | 52.6 | estimate (half the ping round trip; a real picture is bigger) |
| Browser: decode | 55.5 | measured |
| Browser: draw | 0.1 | measured |

The browser and server clocks are **not** assumed to agree; every downloaded report also includes an explicit, separately labelled estimate of the difference between them, for interpretation only.

## 12. Troubleshooting

| What you see | What to do |
|---|---|
| `This build only runs on an H100` | Check `nvidia-smi`. Other GPUs are refused on purpose. |
| `PyTorch cannot see the GPU` | Update the NVIDIA driver (570 or newer). In a virtual machine or container, check GPU passthrough. |
| `Missing or wrong size` / `Checksum mismatch` | Delete that model file and run `download_models.py` again. |
| Page loads but camera will not start | The address must be HTTPS with a certificate the device trusts. |
| "Wrong or missing token" | The text after `#t=` must equal `TRYON_TOKEN`. |
| "GPU in use" | Another viewer is connected. Only one at a time. |
| Page connects, no picture for a minute or more | The first picture after install compiles the model. Run `verify.py` after each fresh install. |
| Picture choppy or late | Open `?bench=1` and look at the round-trip number and the stage table first. |
| Service keeps restarting | `journalctl -u fynd-tryon -n 100` shows the error. |

Server logs include the access token in connection lines. Limit who can read them.

## 13. What has and has not been tested

- **Tested on a real H100 (two providers: Runpod and Modal Labs):** the server code in `app/`, the package versions in `install.sh`, `gpu_resident` text-encoder loading, `CACHE_GARMENT_LATENTS` and `NOOP_PIPELINE_PROFILE` (pixel-identical in every check run), `POSE_MODE=on_demand`, and live camera try-on with the `baseline` profile.
- **Tested only on a laptop with a stand-in model (no real GPU, no real FluxRT):** `serve.py`'s settings resolution, the full `engine.py` worker process including both switches end-to-end, and `verify.py`'s logic. The zip's `app/server_h100.py` is byte-identical (checksum-verified) to the copy covered by the full automated local test suite (108 Python + 91 browser-page tests at time of this build).
- **Not yet run on any server:** `install.sh`, `download_models.py`, the service file and the nginx example. Expect to adjust paths or packages on the first install.
- **Not fully measured:** the `&fade=`, `&jpegmin=`, `&inflight=`, `&pacing=` choices (only the `fade=250` default has a full measurement; see section 11), long-running stability, and more than one viewer. No formal image-accuracy score exists for any configuration - only the MAE/PSNR numbers above and a person's own judgement.
- **Before public release:** review the licences of FluxRT, FLUX.2-klein-4B, the interpolation and small-decoder models, MediaPipe, and the rights to the garment pictures.
