"""Host-side tools for the weight-space programmer (the Claude session).

The programmer reads observations and responses, reasons, and writes ONE
request at a time. These commands only touch the V3 results volume (or a
local directory in tests); they never start compute.

  status   --run-id R                 print the worker heartbeat
  fetch    --run-id R [--images]      copy evidence/responses to artifacts/wsp_runs/R/
  propose  --run-id R --hidden-after H --score contrib|mean_sq|mean_abs [--protect-top-max F]
                                      write a DRAFT spec from measured statistics; the
                                      hypothesis/rationale fields must be written by the
                                      programmer before it can be sent
  request  --run-id R --file F        validate locally and upload as the next numbered request

``propose`` is an instrument (it ranks channels by a chosen statistic); it is
not the decision. A request is only accepted with a stated hypothesis and
rationale, and every request/outcome is journaled by the worker.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from .wsp_config import WspExperimentConfig
from .wsp_width import MlpLayout, WidthEditSpec

HERE = Path(__file__).resolve().parent
LOCAL_ROOT = HERE / "artifacts" / "wsp_runs"


def run_prefix(run_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id or ""):
        raise ValueError("run_id must be a simple token")
    return f"runs/{run_id}/wsp"


class LocalVolume:
    """A directory standing in for the results volume (tests, dry runs)."""

    def __init__(self, root):
        self.root = Path(root)

    def list(self, rel: str) -> list:
        d = self.root / rel
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []

    def read(self, rel: str):
        p = self.root / rel
        return p.read_bytes() if p.is_file() else None

    def put(self, rel: str, data: bytes) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            raise FileExistsError(f"{rel} already exists; requests are write-once")
        p.write_bytes(data)


class ModalVolume:
    """The real results volume, via the SDK. Reads/writes files only."""

    def __init__(self, volume_name: str, environment: str):
        import modal
        self.vol = modal.Volume.from_name(volume_name, environment_name=environment)

    def list(self, rel: str) -> list:
        try:
            return sorted(Path(e.path).name for e in self.vol.listdir(rel))
        except Exception:  # noqa: BLE001 - missing dir
            return []

    def read(self, rel: str):
        try:
            return b"".join(self.vol.read_file(rel))
        except Exception:  # noqa: BLE001 - missing file
            return None

    def put(self, rel: str, data: bytes) -> None:
        if self.read(rel) is not None:
            raise FileExistsError(f"{rel} already exists; requests are write-once")
        with self.vol.batch_upload(force=False) as batch:
            batch.put_file(io.BytesIO(data), rel)


# --------------------------------------------------------------------------
def status(vol, run_id: str) -> dict:
    raw = vol.read(f"{run_prefix(run_id)}/status.json")
    return json.loads(raw) if raw else {"state": "no status yet"}


def fetch(vol, run_id: str, dest=None, *, images: bool = False) -> Path:
    pre = run_prefix(run_id)
    dest = Path(dest or LOCAL_ROOT / run_id)
    files = ["status.json", "journal.jsonl", "frozen_spec.json", "rejection.json",
             "observations/summary.json", "observations/channels.npz"]
    files += [f"responses/{n}" for n in vol.list(f"{pre}/responses")]
    files += [f"requests/{n}" for n in vol.list(f"{pre}/requests")]
    if images:
        for sub in ("observations/baseline_dev", "observations/reseed_dev"):
            files += [f"{sub}/{n}" for n in vol.list(f"{pre}/{sub}")]
        for ev in vol.list(f"{pre}/evals"):
            files += [f"evals/{ev}/{n}" for n in vol.list(f"{pre}/evals/{ev}")]
    for rel in files:
        data = vol.read(f"{pre}/{rel}")
        if data is not None:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(data)
    return dest


def next_seq(vol, run_id: str) -> int:
    pre = run_prefix(run_id)
    reqs = [int(n[:3]) for n in vol.list(f"{pre}/requests") if n[:3].isdigit()]
    resps = [int(n[:3]) for n in vol.list(f"{pre}/responses") if n[:3].isdigit()]
    if len(reqs) > len(resps):
        raise RuntimeError(f"request {max(reqs):03d} has no response yet; wait for it before sending another")
    return max(reqs, default=0) + 1


def load_summary(local_dir) -> dict:
    p = Path(local_dir) / "observations" / "summary.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} missing: fetch the observations first")
    return json.loads(p.read_text(encoding="utf-8"))


def validate_request(req: dict, summary: dict, cfg: WspExperimentConfig) -> dict:
    kind = req.get("kind")
    if kind not in ("note", "layer_error", "evaluate", "freeze", "reject"):
        raise ValueError(f"unknown kind {kind!r}")
    if kind in ("layer_error", "evaluate"):
        if not str(req.get("hypothesis", "")).strip():
            raise ValueError("state the hypothesis this request tests")
        layout = MlpLayout.from_dict(summary["inventory"]["layout"])
        spec = WidthEditSpec.from_dict(req["spec"])
        spec.validate(layout.ids, layout.hidden, layout.dim, cfg.limits)
        req = {**req, "spec": spec.to_dict()}
    if kind == "freeze" and not re.fullmatch(r"[0-9a-f]{64}", str(req.get("spec_digest", ""))):
        raise ValueError("freeze needs the 64-hex spec_digest of an evaluated spec")
    if kind in ("freeze", "reject", "note") and not str(req.get("reason", req.get("text", ""))).strip():
        raise ValueError(f"{kind} needs a reason")
    return req


def send_request(vol, run_id: str, req: dict, summary: dict, cfg: WspExperimentConfig) -> dict:
    req = validate_request(req, summary, cfg)
    seq = next_seq(vol, run_id)
    req = {**req, "seq": seq}
    vol.put(f"{run_prefix(run_id)}/requests/{seq:03d}.json", json.dumps(req, indent=2).encode("utf-8"))
    return req


def propose_draft(local_dir, hidden_after: int, score: str = "contrib", protect_top_max: float = 0.0,
                  spec_id: str = "draft") -> dict:
    """Drop the lowest-``score`` channels of every MLP, optionally never
    dropping the ``protect_top_max`` fraction with the largest max |h|
    (rare-but-large activations). Returns a DRAFT with empty prose."""
    summary = load_summary(local_dir)
    layout = MlpLayout.from_dict(summary["inventory"]["layout"])
    npz = np.load(Path(local_dir) / "observations" / "channels.npz")
    n_drop = layout.hidden - int(hidden_after)
    drop = {}
    for mid in layout.ids:
        s = np.asarray(npz[f"{mid}__{score}"], dtype=np.float64)
        order = np.argsort(s, kind="stable")
        if protect_top_max > 0:
            mx = np.asarray(npz[f"{mid}__max_abs"], dtype=np.float64)
            protected = set(np.argsort(-mx, kind="stable")[: int(len(mx) * protect_top_max)].tolist())
            order = np.array([i for i in order if i not in protected])
        if len(order) < n_drop:
            raise ValueError(f"{mid}: protection leaves only {len(order)} droppable channels")
        drop[mid] = sorted(int(i) for i in order[:n_drop])
    return {"kind": "evaluate", "hypothesis": "", "expected": "",
            "spec": {"spec_id": spec_id, "hidden_after": int(hidden_after), "drop": drop, "hypothesis": "",
                     "rationale": "", "evidence": [f"score={score}", f"protect_top_max={protect_top_max}"]}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("status", "fetch", "propose", "request"))
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--profile", default="gamingsamarth")
    ap.add_argument("--environment", default="main")
    ap.add_argument("--local-volume", type=Path, help="use a local directory instead of the Modal volume")
    ap.add_argument("--config", type=Path, default=HERE / "wsp_experiment.json")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--hidden-after", type=int)
    ap.add_argument("--score", default="contrib", choices=("contrib", "mean_sq", "mean_abs"))
    ap.add_argument("--protect-top-max", type=float, default=0.0)
    ap.add_argument("--spec-id", default="draft")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    cfg = WspExperimentConfig.read(a.config)
    local_dir = LOCAL_ROOT / a.run_id
    if a.action == "propose":
        if not a.hidden_after:
            ap.error("--hidden-after is required")
        draft = propose_draft(local_dir, a.hidden_after, a.score, a.protect_top_max, a.spec_id)
        out = a.out or local_dir / "drafts" / f"{a.spec_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(draft, indent=2) + "\n", encoding="utf-8")
        print(f"draft written to {out}; fill hypothesis/rationale before sending")
        return 0
    if a.local_volume:
        vol = LocalVolume(a.local_volume)
    else:
        import os
        from .cloud_adapter import RESULTS_VOLUME
        os.environ["MODAL_PROFILE"] = a.profile
        vol = ModalVolume(RESULTS_VOLUME, a.environment)
    if a.action == "status":
        print(json.dumps(status(vol, a.run_id), indent=2)); return 0
    if a.action == "fetch":
        print(fetch(vol, a.run_id, local_dir, images=a.images)); return 0
    if not a.file:
        ap.error("--file is required for request")
    req = send_request(vol, a.run_id, json.loads(a.file.read_text(encoding="utf-8")), load_summary(local_dir), cfg)
    print(json.dumps({"sent_seq": req["seq"], "kind": req["kind"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
