"""Run only on an already approved H100 allocation. Default is a free plan."""
from pathlib import Path
import argparse, json, os, signal, subprocess, sys, time
from config import ROOT, PROFILES, load_profile

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, default="latency")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--deadline", type=float)
    ap.add_argument("--minutes", type=int, choices=range(1, 21), default=20)
    ap.add_argument("--site", type=Path, default=ROOT / "site" / "dist")
    ap.add_argument("--baseline", type=Path, default=ROOT.parent / "project")
    ap.add_argument("--fluxrt", type=Path, default=Path(os.environ.get("FLUXRT_DIR", "/opt/FluxRT")))
    ap.add_argument("--cache-root", type=Path, default=Path("/models/v2-latency-cache"))
    args = ap.parse_args()
    profile = load_profile(args.profile)
    if not args.run:
        print(json.dumps({"profile": profile, "gpu_started": False,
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
    experiment.write_text(json.dumps({"text_encoder_offload": "cpu_offload_cached",
        "prompt_cache_dir": str(runtime / "prompt-cache"), "int8_transformer": False,
        "report_memory_every_s": 5., "gpu_label": "H100", "gpu_memory_gib_hint": 80}))
    env = dict(os.environ, FLUXRT_DIR=str(args.fluxrt.resolve()),
        V2_H100_PROFILE=args.profile, LOWER_GPU_EXPERIMENT_CONFIG=str(experiment),
        LOWER_GPU_STATUS_LOG=str(runtime / "memory.jsonl"),
        TORCHINDUCTOR_CACHE_DIR=str(runtime / "inductor"),
        PYTHONPATH=os.pathsep.join([str(ROOT), str(args.baseline.resolve()),
                                  str(args.fluxrt.resolve() / "src")]),
        PYTHONUNBUFFERED="1")
    command = [sys.executable, "-u", str(ROOT / "server_h100.py"), "--steps", "2",
        "--width", "768", "--height", "432", "--tiny-vae", "--interp", str(profile["interpolation_exponent"]),
        "--jpeg-quality", "92", "--send-fps", "20", "--site", str(args.site.resolve()),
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
