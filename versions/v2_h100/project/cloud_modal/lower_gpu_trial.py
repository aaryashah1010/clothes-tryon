"""One isolated benchmark run for the lower-GPU experiment. COSTS MONEY on Modal.

No public endpoint and no production deployment changes. Local inspection
cannot invoke this script by accident. Obtain the CLAUDE.md cost approval
before invoking.

This driver intentionally mirrors ``cloud_modal/mpeg_trial.py`` so phase
tracking, GPU identity verification and exception-class preservation are
identical. The GPU spec (choice of card) comes from the ``LOWER_GPU_SPEC``
environment variable at deploy time; the actual-device check inside
``batch`` refuses anything that does not match the operator's declared
expectation.

Entry point::

    $env:LOWER_GPU_SPEC = "L4"           # or "RTX-PRO-6000", "L40S", "A100-80GB"
    $env:LOWER_GPU_MIN_VRAM_GIB = "20"   # refuse under-spec cards
    modal run cloud_modal/lower_gpu_trial.py --config experiments/lower_gpu/experiment.json --minutes 15

The GPU request is a single container; the CPU preflight precedes it; the
independent CPU watchdog arms the wall deadline; at the end the container
is cancelled regardless of outcome.
"""

from __future__ import annotations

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
    gpu_matches, preserve_exception_class, validate_id, write_phase,
)

ROOT = Path(__file__).resolve().parent.parent
APP_NAME = os.environ.get("LOWER_GPU_APP_NAME", "fynd-tryon-lowgpu-batch")
if not APP_NAME.startswith("fynd-tryon-lowgpu-"):
    raise ValueError("LOWER_GPU_APP_NAME must start with fynd-tryon-lowgpu-")
REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
REMOTE_ROOT = "/app/clothes_tryon"
RESULT_VOLUME = "fynd-tryon-lowgpu-results"
GPU_SPEC = os.environ.get("LOWER_GPU_SPEC", "L40S")
GPU_LABEL = GPU_SPEC
GPU_MARKERS = tuple(x.strip() for x in os.environ.get("LOWER_GPU_MARKERS", GPU_SPEC).split(",") if x.strip())
MIN_VRAM_BYTES = int(os.environ.get("LOWER_GPU_MIN_VRAM_GIB", "20")) * 1024**3

# Modal imports this module again in every remote worker. Preserve the
# operator's selection in BOTH images so controller keys and device guards
# cannot silently revert to the module defaults in a child container.
TRIAL_ENV = {
    "LOWER_GPU_APP_NAME": APP_NAME,
    "LOWER_GPU_SPEC": GPU_SPEC,
    "LOWER_GPU_MARKERS": ",".join(GPU_MARKERS),
    "LOWER_GPU_MIN_VRAM_GIB": str(MIN_VRAM_BYTES // 1024**3),
}

app = modal.App(APP_NAME)
models = modal.Volume.from_name("fynd-tryon-models", create_if_missing=False)
results = modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True)
control = modal.Dict.from_name(f"{APP_NAME}-control", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "build-essential", "libgl1", "libglib2.0-0", "libegl1", "libgles2")
    .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cu128")
    .run_commands(
        f"git clone -q https://github.com/tensorforger/FluxRT /opt/FluxRT",
        f"cd /opt/FluxRT && git checkout -q {REVISION} && pip install -q -r requirements.txt && pip install -q -e .",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
          "PYTHONPATH": f"{REMOTE_ROOT}:/opt/FluxRT/src", **TRIAL_ENV})
    .add_local_file(ROOT / "cloud_modal/mpeg_trial_core.py", "/root/mpeg_trial_core.py")
    .add_local_dir(
        ROOT / "experiments/lower_gpu", f"{REMOTE_ROOT}/experiments/lower_gpu",
        ignore=lambda p: any(part in ("artifacts", "__pycache__") for part in p.parts)
                         or p.suffix == ".pyc",
    )
    # Deterministic benchmark fixtures: two real garments and two real person
    # photos from the repo. Same files on every run so a baseline vs offload
    # comparison can be judged by eye and bit-for-bit output hashes.
    .add_local_file(ROOT / "site/public/garments/tee-doodle-yellow.png",
                    "/app/bench_fixtures/garments/tee-doodle-yellow.png")
    .add_local_file(ROOT / "site/public/garments/blazer-sage.png",
                    "/app/bench_fixtures/garments/blazer-sage.png")
    .add_local_file(ROOT / "people/cropped/person1_plaid_shirt.png",
                    "/app/bench_fixtures/people/person1_plaid_shirt.png")
    .add_local_file(ROOT / "people/cropped/img1.png",
                    "/app/bench_fixtures/people/img1.png")
)
timer_image = modal.Image.debian_slim(python_version="3.12").env(TRIAL_ENV).add_local_file(
    ROOT / "cloud_modal/mpeg_trial_core.py", "/root/mpeg_trial_core.py"
)


@app.function(image=image, cpu=1, memory=4096, volumes={"/models": models},
              region="ap-south", timeout=180, retries=0)
def preflight():
    """CPU import + cached-weight presence. Not a GPU validation signal."""
    import subprocess
    import sys

    required = [Path("/models/FLUX.2-klein-4B") / name
                for name in ("scheduler", "transformer", "text_encoder", "tokenizer")]
    required.append(Path("/models/taef2/taef2.safetensors"))
    # load_models in FluxRT reads RIFE weights at RIFE-safetensors/flownet.safetensors
    # relative to the FluxRT repo (symlinked from /models). Verify the source.
    required.append(Path("/models/RIFE-safetensors/flownet.safetensors"))
    if not all(p.exists() for p in required):
        raise FileNotFoundError(
            "The texel model cache is incomplete; no download or GPU request made"
        )
    # Import the actual inference adapter on CPU before requesting a GPU.
    # The local mocks cannot establish compatibility of the installed stack.
    subprocess.run(
        [sys.executable, "-c",
         "import torch, diffusers, transformers; "
         "from experiments.lower_gpu.runtime import LowerGpuInference; "
         "assert issubclass(torch.cuda.OutOfMemoryError, RuntimeError); "
         "print('CPU_IMPORT_OK', 'torch=' + torch.__version__, "
         "'diffusers=' + diffusers.__version__, "
         "'transformers=' + transformers.__version__, "
         "'adapter=' + LowerGpuInference.__name__)"],
        cwd=REMOTE_ROOT, check=True, timeout=120,
    )
    subprocess.run(
        [sys.executable, "-m", "experiments.lower_gpu.manage", "describe"],
        cwd=REMOTE_ROOT, check=True, timeout=60,
    )
    print("TRIAL_CONFIG_OK", APP_NAME, GPU_SPEC, flush=True)
    return {"ok": True, "gpu_requested": False,
            "app_name": APP_NAME, "gpu_spec": GPU_SPEC,
            "note": "CPU preflight only; no GPU work performed"}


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
    control.put(f"closed:{run_id}", True)
    call_id = control.get(f"call:{run_id}")
    if call_id:
        modal.FunctionCall.from_id(call_id).cancel(terminate_containers=True)
    return {"run_id": run_id, "deadline_enforced": True}


@app.function(image=image, gpu=GPU_SPEC, cpu=(2, 16), memory=(24 * 1024, 48 * 1024),
              region="ap-south", volumes={"/models": models, "/results": results},
              timeout=1500, startup_timeout=1200, max_containers=1, min_containers=0,
              scaledown_window=2, single_use_containers=True, retries=0)
def batch(run_id, deadline, config_payload, offload_mode, int8_transformer):
    """One warm-up pass + a short synthetic-frame benchmark on this GPU.

    Writes ``summary.json`` and the per-process status log emitted by the
    lower-GPU offload policy. Does NOT invoke uvicorn or expose a port; this
    is an offline benchmark driver, not a live server.
    """
    import base64
    import subprocess
    import sys

    validate_id(run_id)
    record = control.get(run_id)
    if (not record or record["deadline"] != deadline or not control.get(f"armed:{run_id}")
            or control.get(f"closed:{run_id}", False) or time.time() >= deadline):
        raise ValueError("The approved GPU window is not active")
    write_phase(control, run_id, "gpu_allocated", gpu_requested=GPU_LABEL)
    import torch
    actual_gpu = torch.cuda.get_device_name()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    if not gpu_matches(actual_gpu, GPU_MARKERS, MIN_VRAM_BYTES, total_memory):
        raise RuntimeError(
            f"Expected the approved {GPU_LABEL} with >= {MIN_VRAM_BYTES // 1024**3} GiB; "
            f"got {actual_gpu} with {total_memory // 1024**3} GiB"
        )
    write_phase(control, run_id, "gpu_identity_ok",
                actual_gpu=actual_gpu, total_memory_gib=total_memory // 1024**3)
    output = Path("/results") / run_id
    output.mkdir(parents=True, exist_ok=False)
    # Persist the exact config used; a reviewer can rebuild it from here.
    config_path = output / "experiment.json"
    config_path.write_bytes(base64.b64decode(config_payload))
    summary = {
        "run_id": run_id, "deadline": deadline, "started": time.time(),
        "gpu_requested": GPU_LABEL, "actual_gpu": actual_gpu,
        "total_memory_gib": total_memory // 1024**3,
        "region": "ap-south", "status": "running",
        "gpu_allocated": True, "gpu_identity_ok": True,
        "offload_mode": offload_mode, "int8_transformer": int8_transformer,
        "phases_completed": [],
    }

    def save():
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        results.commit()

    save()
    # The benchmark itself lives in a sibling module so we can iterate on it
    # without touching this driver. It writes its own JSON report next to
    # summary.json.
    env = {**os.environ, "LOWER_GPU_EXPERIMENT_CONFIG": str(config_path),
           "LOWER_GPU_OUTPUT_DIR": str(output),
           "FLUXRT_DIR": "/opt/FluxRT",
           "LOWER_GPU_FIXTURES": "/app/bench_fixtures"}
    try:
        remaining = deadline - time.time() - 5
        if remaining < 60:
            raise TimeoutError("Not enough of the approved window remains for one bench run")
        # Single invocation: one resident pipeline does warmup, prompt switch
        # and steady-state. Splitting into two subprocesses would re-load the
        # ~15 GiB model and recompile, so metrics would not be comparable.
        write_phase(control, run_id, "running:compare", remaining_seconds=int(remaining))
        command = [sys.executable, "-u", "-m", "experiments.lower_gpu.bench_runner",
                   "--output", str(output)]
        with (output / "bench.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=REMOTE_ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=remaining)
        summary["phases_completed"].append("bench")
        save()
        summary["status"] = "complete"
        write_phase(control, run_id, "complete")
    except BaseException as error:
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


@app.function(image=timer_image, cpu=0.125, memory=256, region="ap-south",
              timeout=22 * 60, retries=0)
def workflow(run_id, config_payload, offload_mode, int8_transformer,
             minutes=20, stop_deadline=0.0, approved_gpu="", approved_app=""):
    validate_id(run_id)
    if approved_gpu != GPU_SPEC or approved_app != APP_NAME:
        raise ValueError("Remote trial settings differ from the approved local selection; no GPU request")
    if not 1 <= minutes <= 20:
        raise ValueError("Use at most 20 minutes including queue and GPU startup")
    deadline = time.time() + minutes * 60
    if stop_deadline:
        if not math.isfinite(stop_deadline):
            raise ValueError("Invalid absolute stop deadline")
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
        call = batch.spawn(run_id, deadline, config_payload, offload_mode, int8_transformer)
        control.put(f"call:{run_id}", call.object_id)
        while time.time() < deadline:
            try:
                return call.get(timeout=min(5, max(0.1, deadline - time.time())))
            except TimeoutError:
                pass
        latest = control.get(f"phase_latest:{run_id}", {}) or {}
        if gpu_requested and latest.get("phase") in ("gpu_requested",):
            write_phase(control, run_id, "allocation_timeout")
            raise TimeoutError("Approved test window ended with no GPU container allocated")
        raise TimeoutError("Approved test window ended during GPU execution")
    finally:
        control.put(f"closed:{run_id}", True)
        if call is not None:
            call.cancel(terminate_containers=True)
        latest = control.get(f"phase_latest:{run_id}", {}) or {}
        if latest.get("phase") not in ("complete",) and not str(latest.get("phase", "")).startswith("running:"):
            if gpu_requested and latest.get("phase") in ("", "gpu_requested"):
                write_phase(control, run_id, "allocation_timeout")
            elif not gpu_requested:
                write_phase(control, run_id, "stopped", note="never_submitted")
        control.put(f"finished:{run_id}", True)


@app.local_entrypoint()
def main(config: str = "experiments/lower_gpu/experiment.json",
         run_id: str = "", minutes: int = 20, stop_deadline: float = 0.0):
    import base64

    if not 1 <= minutes <= 20:
        raise ValueError("Use 1..20 minutes")
    if stop_deadline and (not math.isfinite(stop_deadline) or stop_deadline <= time.time()):
        raise ValueError("Absolute stop deadline must still be in the future")
    run_id = run_id or uuid.uuid4().hex
    validate_id(run_id)
    config_bytes = Path(config).read_bytes()
    if len(config_bytes) > 64 * 1024:
        raise ValueError("Config is suspiciously large; refusing to upload")
    # Parse locally to catch config errors before paying for a GPU.
    sys.path.insert(0, str(ROOT))
    from experiments.lower_gpu.config import ExperimentConfig  # noqa: E402
    cfg = ExperimentConfig.read(Path(config))
    print("Lower-GPU experiment only. CPU preflight first; its success is NOT a GPU validation signal.", flush=True)
    print("Expected behaviour:")
    for line in cfg.describe_expected_behaviour():
        print(" -", line)
    write_phase(control, run_id, "cpu_preflight_started")
    preflight_result = preflight.remote()
    if (preflight_result.get("app_name") != APP_NAME
            or preflight_result.get("gpu_spec") != GPU_SPEC):
        raise ValueError("CPU worker settings differ from the approved selection; no GPU request")
    write_phase(control, run_id, "cpu_preflight_ok")
    remaining = max(0, int(stop_deadline - time.time())) if stop_deadline else minutes * 60
    if remaining <= 0:
        raise TimeoutError("Approved absolute deadline ended during CPU checks; no GPU request")
    print(
        f"CPU preflight passed. Requesting ONE Mumbai {GPU_LABEL}; "
        f"at most {remaining} seconds remain. Run {run_id}.", flush=True,
    )
    result = workflow.remote(run_id, base64.b64encode(config_bytes).decode("ascii"),
                             cfg.text_encoder_offload, cfg.int8_transformer,
                             minutes, stop_deadline, approved_gpu=GPU_SPEC, approved_app=APP_NAME)
    print(json.dumps(result, indent=2), flush=True)
