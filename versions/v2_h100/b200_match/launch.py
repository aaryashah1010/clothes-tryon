"""Run only on an already approved H100 allocation. Default is a free plan.

B200-match differences from latency_stability/launch.py:
- Default profile is "baseline" (the B200-style display values).
- The text encoder stays on the GPU (gpu_resident), like the B200 demo.
- The Step 4 lossless switches are explicit CLI flags, all off by default.
"""
from pathlib import Path
import argparse, json, os, signal, subprocess, sys, time
from config import ROOT, PROFILES, DEFAULT_PROFILE, load_profile, load_switches

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default=DEFAULT_PROFILE)
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--minutes", type=int, choices=range(1, 21), default=20)
    ap.add_argument("--site", type=Path, default=ROOT / "site" / "dist")
    ap.add_argument("--baseline", type=Path, default=ROOT.parent / "project")
    ap.add_argument("--fluxrt", type=Path, default=Path(os.environ.get("FLUXRT_DIR", "/opt/FluxRT")))
    ap.add_argument("--cache-root", type=Path, default=Path("/models/v2-b200match-cache"))
    # Step 4 switches (each off = exact B200 behaviour).
    ap.add_argument("--pose-mode", choices=("sync", "on_demand"), default="sync")
    ap.add_argument("--noop-pipeline-profile", action="store_true")
    ap.add_argument("--cache-garment-latents", action="store_true")
    ap.add_argument("--scheduler-mode", choices=("paced", "immediate_original"), default="paced")
    ap.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default="default")
    ap.add_argument("--fade-default", type=int, choices=(0, 80, 150, 250), default=None,
                    help="page crossfade default; unset keeps the profile value")
    args = ap.parse_args()
    profile = load_profile(args.profile)
    switches = load_switches({
        "pose_mode": args.pose_mode,
        "noop_pipeline_profile": args.noop_pipeline_profile,
        "cache_garment_latents": args.cache_garment_latents,
        "scheduler_mode": args.scheduler_mode,
        "compile_mode": args.compile_mode,
    })
    if not args.run:
        print(json.dumps({"profile": profile, "switches": switches, "gpu_started": False,
            "next": "Local preparation only. A cloud run requires a fresh cost approval and the managed launcher."}, indent=2))
        return
    if not os.environ.get("TRYON_TOKEN"):
        ap.error("Supply a private viewer token through TRYON_TOKEN, never source code")
    deadline = args.deadline or time.time() + args.minutes * 60
    if not 0 < deadline - time.time() <= 1200:
        ap.error("The absolute deadline must be within the next 20 minutes")
    if not (args.site / "share.html").is_file():
        ap.error("Build/prepare the V2 website first")
    runtime = args.cache_root.resolve() / os.environ.get("V2_RUN_ID", "manual") / args.profile
    runtime.mkdir(parents=True, exist_ok=True)
    experiment = runtime / "offload.json"
    # Step 2: the B200 demo keeps the Qwen3 text encoder on the GPU.
    experiment.write_text(json.dumps({"text_encoder_offload": "gpu_resident",
        "prompt_cache_dir": None, "int8_transformer": False,
        "report_memory_every_s": 5., "gpu_label": "H100", "gpu_memory_gib_hint": 80}))
    env = dict(os.environ, FLUXRT_DIR=str(args.fluxrt.resolve()),
        V2_H100_PROFILE=args.profile, LOWER_GPU_EXPERIMENT_CONFIG=str(experiment),
        V2_B200_SWITCHES=json.dumps(switches),
        LOWER_GPU_STATUS_LOG=str(runtime / "memory.jsonl"),
        TORCHINDUCTOR_CACHE_DIR=str(runtime / "inductor"),
        PYTHONPATH=os.pathsep.join([str(ROOT), str(args.baseline.resolve()),
                                  str(args.fluxrt.resolve() / "src")]),
        PYTHONUNBUFFERED="1")
    command = [sys.executable, "-u", str(ROOT / "server_h100.py"), "--steps", "2",
        "--width", "768", "--height", "432", "--tiny-vae", "--interp", str(profile["interpolation_exponent"]),
        "--jpeg-quality", "92", "--send-fps", "20", "--pose-mode", args.pose_mode,
        *(["--fade-default", str(args.fade_default)] if args.fade_default is not None else []),
        "--site", str(args.site.resolve()),
        "--pose-model", str((args.site / "models/pose_landmarker_lite.task").resolve())]
    process = subprocess.Popen(command, env=env, start_new_session=os.name != "nt")
    try:
        while process.poll() is None and time.time() < deadline:
            time.sleep(min(.5, max(0, deadline - time.time())))
    finally:
        if process.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False)
            else:
                os.killpg(process.pid, signal.SIGTERM)
                try: process.wait(timeout=8)
                except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL)
        # Stop any owned child model processes even when uvicorn failed first.
        if os.name != "nt":
            try: os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError: pass
    if process.returncode not in (None, 0, -signal.SIGTERM):
        raise SystemExit(process.returncode)

if __name__ == "__main__": main()
