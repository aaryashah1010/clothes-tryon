# V2 H100 on Runpod Pods

This provider adapter is separate from the frozen V1/B200, the initial V2 snapshot, V3, and the existing Modal launcher. It runs the current V2 latency experiment with no model-weight edits: 768x432, 2 steps, 512 reference, tiny VAE, JPEG 92, send limit 20 FPS, 2x interpolation, encoder offload and prompt caching. Actual generated FPS remains separate from interpolated delivery.

## Update, 8 December late evening (supersedes the 20-minute and package details below)

The first paid attempt failed before installation (see `../reports/runpod_attempt_20261208.json`). The adapter now allows at most **35 minutes**; installs into fresh virtual environments with torch 2.11.0+cu128, diffusers 0.43.0 and transformers 5.23.0 (the versions that ran on Modal H100) while the model downloads in parallel; waits up to 420 s for the first generated frame; retries dropped uploads/polls; and keeps the Pod log. Rehearsed locally with a fake model (not a GPU test). At $4.39/h a full window is about $2.57; allowance $3. Fresh approval is still required.

## Current status

Local engineering and payload preparation only. The saved Runpod key passed read-only balance, inventory and India GPU catalog checks. No Pod, paid storage, package installation, model-weight download or live Runpod test has been performed. New code has had syntax inspection and package/hash inspection, not a test suite or provider lifecycle validation. Actual allocation, Pod-scoped termination credentials, CUDA/runtime compatibility, image quality and phone/WebSocket behavior still need the approved live attempt.

## Prepared implementation

- `api.py`: official REST v2, verified TLS, redirects rejected, secret-free API errors, exact Pod ownership checks and termination verification.
- `manage.py`: offline packaging, read-only preflight, one approved create request, India-only H100/price/credit guards, an independent local deadline watcher, chunked authenticated upload, readiness/output check, status and scoped stop.
- `bootstrap.py`: authenticated control service on 8000, archive SHA-256 and per-file verification, path restrictions, one installation attempt and a remote deadline guard using only Runpod's injected Pod-scoped credential. The user's account key is never uploaded.
- `provision.py` and `models.lock.json`: official Runpod CUDA 12.8.1/PyTorch 2.8.0 image pinned by Linux image digest, pinned FluxRT commit, pinned public model revisions and SHA-256 verification of weight files. Download only required model files, approximately 16.00 GB; skip the duplicate 7.75 GB single-file checkpoint and gallery images.
- `smoke.py`: future synthetic-shape WebSocket output check on the already approved GPU; no camera/person files are stored. The probe disconnects before a person is invited.

A single HTTPS live URL serves phone and laptop; the frontend and WebSocket use the same origin. The complete viewer link is written only to ignored runtime files after the actual output check. One viewer at a time. The control token is separate from the viewer token. No Serverless endpoint, SSH exposure, Jupyter, AI API request, persistent mount or network volume is created.

## Cost and limits

Latest verified catalog quote: one secure H100 SXM 80 GB in `AP-IN-1`, India, $4.39/hour and LOW stock. Availability is not a reservation. Recheck before any paid request. No region or GPU fallback is allowed.

The proposed first attempt is at most 20 minutes total, beginning before Pod creation and including image pull, dependency installation, 16 GB model download, compilation, the synthetic output check and phone/laptop testing. At the quoted rate, GPU compute is $1.4633; an 80 GB temporary container disk at $0.10/GB/month is approximately $0.0037 for that window. Expected combined total is approximately $1.47 before tax. Proposed allowance is $3 before tax. Runpod documents no ingress/egress fees for Pods. Balance was $7.40; an on-demand deployment requires at least one hour of credits for the selected configuration (approximately $4.41), even for a shorter billed run.

`CLAUDE.md` requires fresh cost approval before creating the Pod. The previous Modal allowance is not Runpod approval. Do not run `start` until the user has approved this exact bounded attempt. No automatic new Pod retry or second GPU. Setup may consume most/all of the first window; a successful phone demo is not guaranteed within it.

## Shutdown

Keep the local computer awake and online through startup. The independent hidden local watcher arms before the single create request, covering image pull/provisioning. Before upload/install, the Pod must verify its own injected scoped control credential and arm its remote deadline guard. If that check fails, close the attempt before installing/downloading the model. The remote guard then covers the runtime even if the operator disconnects. Both use the original absolute deadline; no reset after warmup.

Stopping the Python server is insufficient: terminate the exact owned Pod and verify absence or TERMINATED status. The ephemeral disk disappears with the Pod. No separately billed persistent volume is requested. A provider/control-plane outage or local computer shutdown before the remote guard starts can prevent punctual termination; inspect cleanup evidence rather than claiming a hard billing guarantee. A create timeout is an uncertain result: reconcile the unique name, never send another create automatically.

## Commands (from clothes_tryon)

All credential handling reads only `RUNPOD_API_KEY` from the process or existing ignored `tools/.env`; do not print/copy the full env file.

```powershell
# Offline package; no cloud request, installation or application test.
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/runpod/manage.py prepare

# Read-only balance, existing Pods, India availability and cost estimate.
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/runpod/manage.py preflight

# ONLY AFTER fresh quoted approval. One create, no automatic paid retry.
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/runpod/manage.py start --minutes 20 --max-total-usd 3 --cost-approved

# Use the exact state path printed by start, never a historical or guessed Pod ID.
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/runpod/manage.py status --state <private-state.json>
.\.venv-deploy\Scripts\python.exe -B versions/v2_h100/latency_stability/runpod/manage.py stop --state <private-state.json>
```

Private archive, operator state, phone/laptop links, logs and shutdown evidence are under `../.runtime/runpod/`. Do not share or commit that directory. The prepared archive is an allowlist of the existing V2 bundle plus the provisioning script/model metadata; it excludes env files, credentials, local runs, manager handoffs and large model weights.

## Acceptance for the first paid attempt

1. Confirm exactly one India H100 and the actual billed rate; reject extra mounts and alternate hardware/regions.
2. Confirm the remote guard, payload hashes and pinned model weights before runtime startup.
3. Confirm model health, page assets, V2 protocol, valid generated JPEG dimensions and input/conditioning provenance using synthetic input; disconnect the probe.
4. Share the complete private link and original IST cutoff. Manually check catalog garments, a printed T-shirt, movement, hand occlusion and garment switching; record feedback/video with consent.
5. Stop and verify termination. Report actual cost/available credit, generated FPS, delivery FPS, transport delay and visual quality separately. This does not establish matched B200 quality, logo/text accuracy or two-user capacity.

Prior Modal model-file byte hashes are not established by the available V2 records. This adapter pins official public checkpoint files but does not claim byte-for-byte parity with that previous volume. Runtime dependency versions will also be recorded. Matched-input quality remains unvalidated.

## Sources

- https://docs.runpod.io/api-reference-v2/pods/create-a-pod
- https://docs.runpod.io/api-reference-v2/pods/terminate-a-pod
- https://docs.runpod.io/pods/configuration/expose-ports
- https://docs.runpod.io/pods/pricing
- https://github.com/runpod/runpodctl (Pod-scoped injected credential)
