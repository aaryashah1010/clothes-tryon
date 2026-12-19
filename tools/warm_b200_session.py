"""Check generated output for an already approved B200 test with an armed timer.

Uses synthetic input, never a person's camera. Run with the Python environment
that already has OpenCV/numpy/websockets. It does not extend the test deadline.
"""

import argparse
import asyncio
import datetime as dt
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlencode

from probe_lower_gpu import probe
from start_b200_session import ROOT, session_config, settings, stop


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("laptop", "phone"), default="laptop")
    args = parser.parse_args()
    os.environ.update({"MODAL_PROFILE": "texel", "MODAL_ENVIRONMENT": "main", "PYTHONUTF8": "1"})
    app_name, width, height, state_path, _ = session_config(args.device)
    record = json.loads(state_path.read_text(encoding="utf-8"))
    if record.get("app_name") != app_name or not record.get("timer_call_id") or not record.get("fallback_pid"):
        raise SystemExit("No matching armed B200 session. No GPU requested.")
    remaining = record["deadline"] - time.time()
    if remaining < 120 or record.get("manual_stop_utc"):
        raise SystemExit("The session is stopped or has too little time remaining. No GPU requested.")
    values = settings()
    host = f"texel--{app_name}-live.ap-south.modal.run"
    cfg = SimpleNamespace(host=host, seconds=5, max_minutes=min(9, remaining / 60 - 1), width=width, height=height)
    report = {"app": app_name, "app_id": record["app_id"], "host": host,
              "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    report_path = ROOT / "benchmarks" / f"b200-{args.device}-session-readiness.json"
    record["gpu_requested"] = True
    record["warmup_requested_utc"] = report["started_utc"]
    state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Requesting {args.device} B200 output at {width}x{height}; existing stop timer remains in force.", flush=True)
    try:
        asyncio.run(asyncio.wait_for(probe(cfg, report, values["TEXEL_TRYON_TOKEN"]), timeout=min(570, remaining - 60)))
        server = report.get("server_info", {}).get("server_args", {})
        if (server.get("width"), server.get("height"), server.get("jpeg_quality")) != (width, height, 92):
            raise RuntimeError("Received settings differ from the approved phone/laptop settings.")
    except BaseException as error:
        report["failure_type"] = type(error).__name__
        print("Warm-up failed:", type(error).__name__, "; stopping the scoped test app.", flush=True)
        stop(record["app_id"], app_name)
        record["manual_stop_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise SystemExit(1) from None
    else:
        record["ready_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        record["readiness_report"] = str(report_path.relative_to(ROOT))
        state_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        if args.device == "phone":
            # Open the entry file directly and use the supported viewer-query
            # sign-in, so phone handoffs do not depend on a root redirect
            # retaining a fragment. The page immediately clears viewer access
            # from the address bar. Keep prep access in the fragment.
            from deploy_manager_portal import write_settings

            query = urlencode({"t": values["TEXEL_TRYON_TOKEN"], "v": "print-front-v2", "server": "https://" + host,
                               "prep": "https://aaryashah--fynd-tryon-prep-web.us-east.modal.run/prepare", "bench": "1"})
            fragment = urlencode({"prepToken": values["PREP_ACCESS_TOKEN"]})
            write_settings({"PHONE_TRYON_URL": f"https://{host}/share.html?{query}#{fragment}"})
        end = dt.datetime.fromtimestamp(record["deadline"], dt.timezone(dt.timedelta(hours=5, minutes=30)))
        print("Nonblank B200 output and expected settings verified. Probe disconnected.", flush=True)
        print("Test stop:", end.strftime("%d %b %Y %I:%M:%S %p IST"), flush=True)
        print("Generated-output packets in short sample:", report.get("packets_received"), flush=True)
        print("Private phone link saved in ignored tools/.env as PHONE_TRYON_URL.", flush=True)
    finally:
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
