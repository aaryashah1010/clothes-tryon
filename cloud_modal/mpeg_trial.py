"""One isolated L40S batch trial. Running this module on Modal COSTS MONEY.

No public endpoint and no production deployment changes. Local preparation and
source review do not run it. Obtain the CLAUDE.md cost approval before invoking.

Use the texel profile and main environment explicitly. A CPU preflight precedes
allocation; an independent CPU watchdog must acknowledge its wall deadline
before the sole GPU request can be submitted. Deadline includes queue/startup.
"""

import json
import math
import os
import sys
import time
import uuid
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mpeg_trial_core import (  # noqa: E402  (sibling import, same directory)
    gpu_matches, preserve_exception_class, unpack_inputs, validate_id, write_phase,
)

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = "fynd-tryon-mpeg-batch"
REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
REMOTE_ROOT = "/app/clothes_tryon"
RESULT_VOLUME = "fynd-tryon-mpeg-experiments"
GPU_SPEC = "L40S"
GPU_LABEL = "L40S"
GPU_MARKERS = ("L40S",)
# L40S has 48 GiB; anything claiming a smaller card is refused.
MIN_VRAM_BYTES = 40 * 1024**3
app = modal.App(APP_NAME)
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=False)
results = modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True)
control = modal.Dict.from_name("fynd-tryon-mpeg-batch-control", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        "git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
        f"cd /opt/FluxRT && git checkout -q {REVISION} && pip install -q -r requirements.txt && pip install -q -e .",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "PYTHONPATH": f"{REMOTE_ROOT}:/opt/FluxRT/src"})
    .add_local_dir(
        ROOT / "experiments/mpeg_diffusion", f"{REMOTE_ROOT}/experiments/mpeg_diffusion",
        ignore=lambda p: any(part in ("artifacts", "upstream", "__pycache__") for part in p.parts)
                         or p.suffix == ".pyc",
    )
)
timer_image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, cpu=1, memory=4096, volumes={"/models": models},
              region="ap-south", timeout=180, retries=0)
def preflight():
    """CPU tensor/import checks and cached-weight presence, before GPU allocation.

    Success here is NOT a GPU validation signal: the model has not been loaded
    and no ``torch.cuda`` call has run yet.
    """
    import subprocess
    import sys

    required = [Path("/models/FLUX.2-klein-4B") / name for name in ("scheduler", "transformer", "text_encoder", "tokenizer")]
    required.append(Path("/models/taef2/taef2.safetensors"))
    if not all(p.exists() for p in required):
        raise FileNotFoundError("The existing texel model cache is incomplete; no download or GPU request made")
    commands = [
        [sys.executable, "-m", "experiments.mpeg_diffusion.manage", "inspect", "--source", "/opt/FluxRT"],
        [sys.executable, "-m", "unittest", "experiments.mpeg_diffusion.test_config", "experiments.mpeg_diffusion.test_inputs", "experiments.mpeg_diffusion.test_tensors", "-v"],
    ]
    for command in commands:
        subprocess.run(command, cwd=REMOTE_ROOT, check=True, timeout=150)
    return {"ok": True, "gpu_requested": False, "note": "CPU preflight only; no GPU work performed"}


@app.function(image=timer_image, cpu=0.125, memory=128, region="ap-south",
              timeout=21 * 60, max_containers=1, retries=0)
def stop_at(run_id, deadline):
    validate_id(run_id)
    record = control.get(run_id)
    if not record or record["deadline"] != deadline or not 0 < deadline - time.time() <= 1200:
        raise ValueError("Missing/expired scoped test window")
    control.put(f"armed:{run_id}", time.time())
    while time.time() < deadline and not control.get(f"finished:{run_id}", False):
        time.sleep(min(2, max(0, deadline - time.time())))
    # Block a late GPU spawn even if the controller was interrupted while arming.
    control.put(f"closed:{run_id}", True)
    call_id = control.get(f"call:{run_id}")
    if call_id:
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    return {"run_id": run_id, "deadline_enforced": True}


@app.function(image=image, gpu=GPU_SPEC, cpu=(8, 16), memory=(32 * 1024, 64 * 1024),
              region="ap-south", volumes={"/models": models, "/results": results},
              timeout=1200, startup_timeout=1200, max_containers=1, min_containers=0,
              scaledown_window=2, single_use_containers=True, retries=0)
def batch(run_id, deadline, payload):
    import subprocess
    import sys

    validate_id(run_id)
    record = control.get(run_id)
    if (not record or record["deadline"] != deadline or not control.get(f"armed:{run_id}")
            or control.get(f"closed:{run_id}", False) or time.time() >= deadline):
        raise ValueError("The approved GPU window is not active")
    # Reaching this line means a container was successfully allocated. The
    # phase vocabulary in control reflects that even if CUDA init fails below.
    write_phase(control, run_id, "gpu_allocated", gpu_requested=GPU_LABEL)
    import torch
    actual_gpu = torch.cuda.get_device_name()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    if not gpu_matches(actual_gpu, GPU_MARKERS, MIN_VRAM_BYTES, total_memory):
        raise RuntimeError(
            f"Expected the approved {GPU_LABEL} (>= {MIN_VRAM_BYTES // 1024**3} GiB), "
            f"received {actual_gpu} with {total_memory // 1024**3} GiB"
        )
    write_phase(control, run_id, "gpu_identity_ok",
                actual_gpu=actual_gpu, total_memory_gib=total_memory // 1024**3)
    output = Path("/results") / run_id
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    unpack_inputs(payload, inputs)
    summary = {
        "run_id": run_id, "deadline": deadline, "started": time.time(),
        "gpu_requested": GPU_LABEL, "actual_gpu": actual_gpu,
        "total_memory_gib": total_memory // 1024**3,
        "region": "ap-south", "status": "running",
        "gpu_allocated": True, "gpu_identity_ok": True,
        "phases_completed": [], "phases": {},
    }

    def save():
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        results.commit()

    common = [sys.executable, "-u", "-m", "experiments.mpeg_diffusion.run",
              "--config", str(inputs / "experiment.json"), "--source", "/opt/FluxRT", "--models", "/models",
              "--garment", str(inputs / "garment.png"), "--prompt-file", str(inputs / "prompt.txt")]
    env = {**os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
    save()
    try:
        for phase, group, limit in (("parity", "evaluation", "2"), ("calibrate", "calibration", "9"), ("compare", "evaluation", "3")):
            remaining = deadline - time.time() - 5
            if remaining < 30:
                raise TimeoutError("Not enough of the approved window remains for another phase")
            write_phase(control, run_id, f"running:{phase}", remaining_seconds=int(remaining))
            command = [*common[:4], phase, *common[4:], "--frames", str(inputs / group),
                       "--output", str(output / phase), "--limit", limit]
            if phase == "compare":
                command += ["--maps", str(output / "calibrate/maps.safetensors")]
            with (output / f"{phase}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=REMOTE_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=remaining)
            phase_report = json.loads((output / phase / "report.json").read_text(encoding="utf-8"))
            summary["phases"][phase] = phase_report
            summary["phases_completed"].append(phase)
            save()
        summary["status"] = "complete"
        write_phase(control, run_id, "complete")
    except BaseException as error:
        # Preserve the original exception class in the summary; re-raise the
        # original error so its stack trace is not hidden behind a wrapper.
        # A controller TimeoutError will not look like a model crash here.
        details = preserve_exception_class(error)
        summary["status"] = "failed"
        summary.update(details)
        raise
    finally:
        summary["ended"] = time.time()
        save()
    return {"run_id": run_id, "status": summary["status"], "volume": RESULT_VOLUME,
            "result_directory": run_id, "gpu_allocated": True,
            "phases_completed": list(summary["phases_completed"]),
            "gpu_seconds_in_function": summary["ended"] - summary["started"]}


@app.function(image=timer_image, cpu=0.125, memory=256, region="ap-south", timeout=22 * 60, retries=0)
def workflow(run_id, payload, minutes=20, stop_deadline=0.0):
    validate_id(run_id)
    if not 1 <= minutes <= 20:
        raise ValueError("Use at most 20 minutes including queue and GPU startup")
    deadline = time.time() + minutes * 60
    if stop_deadline:
        if not math.isfinite(stop_deadline):
            raise ValueError("Invalid absolute stop deadline")
        # Preserve the absolute deadline exactly: a continuation of the same
        # window must not get a fresh 20-minute budget.
        deadline = min(deadline, stop_deadline)
    if deadline <= time.time():
        raise TimeoutError("Approved wall window already ended; no GPU request")
    if not control.put(run_id, {"deadline": deadline, "stop_deadline": stop_deadline or None,
                                 "gpu_label": GPU_LABEL}, skip_if_exists=True):
        raise ValueError("This run ID was already used")
    timer = stop_at.spawn(run_id, deadline)
    call = None
    gpu_requested = False
    try:
        for _ in range(30):
            if control.get(f"armed:{run_id}"):
                break
            try:
                timer.get(timeout=0)
            except TimeoutError:
                pass
            else:
                raise RuntimeError("Cloud stop timer ended before GPU request")
            time.sleep(1)
        else:
            raise RuntimeError("Cloud watchdog did not acknowledge; GPU was not requested")
        if time.time() >= deadline or control.get(f"closed:{run_id}", False):
            raise TimeoutError("GPU window expired before submission")
        write_phase(control, run_id, "gpu_requested",
                    gpu=GPU_LABEL, deadline=deadline, stop_deadline=stop_deadline or None)
        gpu_requested = True
        call = batch.spawn(run_id, deadline, payload)
        control.put(f"call:{run_id}", call.object_id)
        while time.time() < deadline:
            try:
                return call.get(timeout=min(5, max(0.1, deadline - time.time())))
            except TimeoutError:
                pass
        # Reaching here means the wall deadline hit before `batch` completed.
        # Distinguish "never allocated" from "allocated but did not finish".
        latest = control.get(f"phase_latest:{run_id}", {}) or {}
        if gpu_requested and latest.get("phase") in ("gpu_requested",):
            write_phase(control, run_id, "allocation_timeout")
            raise TimeoutError("Approved test window ended with no GPU container allocated")
        raise TimeoutError("Approved test window ended during GPU execution")
    finally:
        control.put(f"closed:{run_id}", True)
        if call is not None:
            call.cancel(terminate_containers=True)
        # Final phase is informational; it does not fire if a phase was already
        # written by `batch` (complete/failed/running:*).
        latest = control.get(f"phase_latest:{run_id}", {}) or {}
        if latest.get("phase") not in ("complete",) and not str(latest.get("phase", "")).startswith("running:"):
            if gpu_requested and latest.get("phase") in ("", "gpu_requested"):
                write_phase(control, run_id, "allocation_timeout")
            elif not gpu_requested:
                write_phase(control, run_id, "stopped", note="never_submitted")
        control.put(f"finished:{run_id}", True)


@app.local_entrypoint()
def main(input_bundle: str, run_id: str = "", minutes: int = 20, stop_deadline: float = 0.0):
    if not 1 <= minutes <= 20:
        raise ValueError("Use 1..20 minutes")
    if stop_deadline and (not math.isfinite(stop_deadline) or stop_deadline <= time.time()):
        raise ValueError("Absolute stop deadline must still be in the future")
    run_id = run_id or uuid.uuid4().hex
    validate_id(run_id)
    payload = Path(input_bundle).read_bytes()
    if len(payload) > 32 * 1024**2:
        raise ValueError("Input bundle exceeds 32 MiB")
    print("MPEG experiment only. CPU preflight first; its success is NOT a GPU validation signal.", flush=True)
    write_phase(control, run_id, "cpu_preflight_started")
    preflight.remote()
    write_phase(control, run_id, "cpu_preflight_ok")
    remaining = max(0, int(stop_deadline - time.time())) if stop_deadline else minutes * 60
    if remaining <= 0:
        raise TimeoutError("Approved absolute deadline ended during CPU checks; no GPU request")
    print(f"CPU preflight passed. Requesting ONE Mumbai {GPU_LABEL}; at most {remaining} seconds remain, "
          f"including allocation/startup. Run {run_id}.", flush=True)
    result = workflow.remote(run_id, payload, minutes, stop_deadline)
    print(json.dumps(result, indent=2), flush=True)
