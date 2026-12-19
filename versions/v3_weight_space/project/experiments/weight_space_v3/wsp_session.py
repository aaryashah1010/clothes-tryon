"""GPU-side worker for V3 experiment 3: the weight-space programmer's loop.

Modelled on the WSP sources' harness (Takehi et al.'s exp-8 kernel and
Hu et al., arXiv 2611.09382): the reasoning agent never runs the model
itself; it reads observations, writes one request at a time, and a worker
holding the model executes it within fixed budgets. Here the agent is the
Claude session on the operator's machine and the channel is the V3 results
volume:

    <run>/wsp/observations/   written once at start (the evidence)
    <run>/wsp/requests/NNN.json   written by the programmer (host)
    <run>/wsp/responses/NNN.json  written by this worker
    <run>/wsp/journal.jsonl       every request + outcome, append-only
    <run>/wsp/status.json         heartbeat, budgets left, deadline

Request kinds: ``note`` (free), ``layer_error`` (cheap first-order probe of a
spec), ``evaluate`` (structural apply -> development images -> metrics ->
restore -> restore check), ``freeze`` (select an evaluated spec; ends the
loop, exit 0) and ``reject`` (no defensible edit; exit 3). A pause longer
than the budget's ``pause_timeout_s`` or the session deadline ends the loop
with exit 5, so the GPU never idles unbounded while the programmer thinks.

Only DEVELOPMENT (``calibration``) fixtures are touched here. The FINAL
(``validation``) split is never loaded by this module.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import FLUXRT_REVISION, NAMESPACE
from .image_metrics import aggregate, compare
from .paths import confine
from .wsp_config import EXPERIMENT_ID, WspExperimentConfig
from .wsp_width import (MlpLayout, WidthEditError, WidthEditSpec, header_inventory, smallest_hidden_for_target,
                        width_arithmetic)

EXIT_FROZEN, EXIT_REJECTED, EXIT_TIMEOUT = 0, 3, 5
SPEC_KINDS = ("layer_error", "evaluate")
KINDS = ("note", "layer_error", "evaluate", "freeze", "reject")
SHARE_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.40)


class SessionStore:
    """The session's files, with injectable volume reload/commit hooks."""

    def __init__(self, root, reload=lambda: None, commit=lambda: None):
        self.root = Path(root)
        self.reload, self.commit = reload, commit
        for sub in ("observations", "requests", "responses", "evals"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def write_json(self, rel: str, obj, *, commit=True) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".partial")
        tmp.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")
        tmp.replace(p)
        if commit:
            self.commit()
        return p

    def journal(self, entry: dict) -> None:
        with open(self.root / "journal.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 1), **entry}, default=_jsonable) + "\n")

    def read_request(self, seq: int):
        self.reload()
        p = self.root / "requests" / f"{seq:03d}.json"
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def modal_volume_hooks(volume_name: str):
    """Inside a Modal container: see host-written requests and publish files."""
    import modal
    vol = modal.Volume.from_name(volume_name)
    return vol.reload, vol.commit


# --------------------------------------------------------------------------
# evidence summaries
# --------------------------------------------------------------------------
def summarize_channels(stats: dict) -> dict:
    """Per-MLP shape of the contribution distribution: how much output energy
    the lowest-contribution channels carry. Evidence, not a decision."""
    per, med = {}, {}
    for mid, s in stats.items():
        c = np.sort(np.asarray(s["contrib"], dtype=np.float64))
        total = float(c.sum()) or 1.0
        n = len(c)
        shares = {f"{f:.2f}": float(c[: int(n * f)].sum() / total) for f in SHARE_FRACTIONS}
        mx = np.asarray(s["max_abs"], dtype=np.float64)
        per[mid] = {"tokens": s["tokens"], "out_energy": s["out_energy"],
                    "contrib_share_of_lowest": shares,
                    "top1pct_contrib_share": float(c[-max(1, n // 100):].sum() / total),
                    "near_silent_channels": int((mx < 1e-3 * max(float(np.median(mx)), 1e-12)).sum())}
    for f in SHARE_FRACTIONS:
        k = f"{f:.2f}"
        med[k] = float(np.median([p["contrib_share_of_lowest"][k] for p in per.values()]))
    return {"per_mlp": per, "median_contrib_share_of_lowest": med,
            "note": "contrib = E[h_j^2] * ||w_j||^2, a per-channel output energy that ignores cross terms; "
                    "use layer_error for the exact first-order removal error of a concrete spec"}


def width_table(layout: MlpLayout, total_params: int, cfg: WspExperimentConfig) -> dict:
    rows, h = [], layout.hidden - cfg.limits.align
    floor = layout.hidden - int(layout.hidden * cfg.limits.max_drop_fraction)
    while h >= floor:
        a = width_arithmetic(len(layout.sites), layout.dim, layout.hidden, h, total_params)
        rows.append({"hidden_after": h, "reduction": round(a["reduction"], 5),
                     "mlp_width_fraction_removed": round(a["mlp_width_fraction_removed"], 4)})
        h -= cfg.limits.align
    target_h = smallest_hidden_for_target(layout.hidden, len(layout.sites), layout.dim, total_params,
                                          cfg.acceptance.min_storage_reduction, cfg.limits.align)
    return {"rows": rows, "hidden_for_declared_target": target_h,
            "declared_target": cfg.acceptance.min_storage_reduction}


def screen(per_pair: dict, seed_per_pair: dict, cfg: WspExperimentConfig) -> dict:
    """Pre-registered development screen; per-pair ratios to the seed band."""
    def ratios(key):
        out = []
        for label, m in per_pair.items():
            ref = seed_per_pair.get(label, {}).get(key)
            out.append(m[key] / ref if isinstance(ref, (int, float)) and ref > 0 else float("inf"))
        return out

    full, garment, bg = ratios("rmse_full"), ratios("rmse_garment_band"), ratios("rmse_background")
    grad = [m["gradient_structure_corr"] for m in per_pair.values()]
    s = cfg.screen
    checks = {
        "mean_full_vs_seed": {"value": float(np.mean(full)), "limit": s.max_mean_full_vs_seed},
        "worst_garment_vs_seed": {"value": float(np.max(garment)), "limit": s.max_worst_garment_vs_seed},
        "worst_background_vs_seed": {"value": float(np.max(bg)), "limit": s.max_worst_background_vs_seed},
        "worst_gradient_structure_corr": {"value": float(np.min(grad)), "limit": s.min_worst_gradient_structure_corr,
                                          "higher_is_better": True},
    }
    for c in checks.values():
        c["pass"] = bool(c["value"] >= c["limit"]) if c.get("higher_is_better") else bool(c["value"] <= c["limit"])
    return {"checks": checks, "pass": all(c["pass"] for c in checks.values()),
            "per_pair_full_ratio": dict(zip(per_pair, full))}


# --------------------------------------------------------------------------
# the session
# --------------------------------------------------------------------------
class Session:
    def __init__(self, cfg: WspExperimentConfig, store: SessionStore, inference, bench, dev_pairs: list,
                 models_root: str, *, session_s: float, clock=time.monotonic, sleep=time.sleep, log=print):
        from .depth_runner import make_generator
        self.cfg, self.store, self.inf, self.bench = cfg, store, inference, bench
        self.dev = dev_pairs
        self.models_root = models_root
        self.clock, self.sleep, self.log = clock, sleep, log
        self.t0 = clock()
        self.session_s = float(session_s)
        self.generate = make_generator(inference, bench)
        self.used = {"layer_error": 0, "evaluate": 0}
        self.passed = {}      # digest -> evaluation summary (screen passed)
        self.evaluated = {}   # digest -> evaluation summary
        self.layout = None
        self.total_params = None

    # ----- helpers -----
    def remaining_s(self) -> float:
        return self.session_s - (self.clock() - self.t0)

    def status(self, state: str, **extra) -> None:
        b = self.cfg.budget
        self.store.write_json("status.json", {
            "state": state, "experiment_id": EXPERIMENT_ID, "protocol_fingerprint": self.cfg.protocol_fingerprint(),
            "remaining_session_s": round(self.remaining_s(), 1),
            "budget_left": {"layer_error": b.max_layer_error_requests - self.used["layer_error"],
                            "evaluate": b.max_image_evaluations - self.used["evaluate"]},
            "pause_timeout_s": b.pause_timeout_s, "updated_epoch": round(time.time(), 1), **extra})

    def _forwards(self):
        return [lambda p=p: self.generate(p, self.cfg.seed) for p in self.dev]

    # ----- observation battery -----
    def observe(self) -> dict:
        from .wsp_torch import find_mlps, measure_channels
        cfg, bench = self.cfg, self.bench
        self.status("observing")
        tdir = Path(self.models_root) / "FLUX.2-klein-4B" / "transformer"
        inv = header_inventory(tdir)
        self.layout = MlpLayout.from_dict(inv["layout"])
        self.total_params = inv["total_params"]
        live = find_mlps(self.inf.transformer)
        if sorted(live) != sorted(self.layout.ids) or next(iter(live.values()))["hidden"] != self.layout.hidden:
            raise WidthEditError("loaded transformer does not match the checkpoint header layout")

        self.baseline, seed_pp = {}, {}
        for p in self.dev:
            a = self.generate(p, cfg.seed)
            b = self.generate(p, cfg.seed_reference)
            self.baseline[p["label"]] = a
            seed_pp[p["label"]] = compare(a, b)
            bench._save_png(self.store.root / "observations" / "baseline_dev" / f"{p['label']}.png", a)
            bench._save_png(self.store.root / "observations" / "reseed_dev" / f"{p['label']}.png", b)
        again = self.generate(self.dev[0], cfg.seed)
        self.repeat = compare(self.baseline[self.dev[0]["label"]], again)
        self.seed_pp = seed_pp
        stats = measure_channels(self.inf.transformer, self._forwards())
        np.savez_compressed(self.store.root / "observations" / "channels.npz",
                            **{f"{mid}__{k}": np.asarray(v, dtype=np.float32) for mid, s in stats.items()
                               for k, v in s.items() if isinstance(v, np.ndarray)})
        obs = {
            "namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "fluxrt_revision": FLUXRT_REVISION,
            "protocol_fingerprint": cfg.protocol_fingerprint(),
            "inventory": {k: v for k, v in inv.items() if k != "config"}, "config": inv["config"],
            "development_pairs": [{k: p[k] for k in ("label", "person", "garment", "covers")
                                   if k in p} | {"person_identity": p.get("person_identity")} for p in self.dev],
            "seed_band_dev": {"aggregate": aggregate(seed_pp), "per_pair": seed_pp},
            "repeat_determinism_dev0": self.repeat,
            "channels": summarize_channels(stats),
            "width_table": width_table(self.layout, self.total_params, cfg),
            "budgets": {"layer_error": cfg.budget.max_layer_error_requests,
                        "evaluate": cfg.budget.max_image_evaluations,
                        "pause_timeout_s": cfg.budget.pause_timeout_s},
            "dev_screen": asdict(cfg.screen),
            "final_acceptance": asdict(cfg.acceptance),
            "files": {"channels_npz": "observations/channels.npz", "baseline_pngs": "observations/baseline_dev/",
                      "reseed_pngs": "observations/reseed_dev/"},
        }
        self.store.write_json("observations/summary.json", obs)
        self.store.journal({"kind": "observations", "summary": "observations/summary.json"})
        return obs

    # ----- request handling -----
    def _spec(self, req) -> WidthEditSpec:
        spec = WidthEditSpec.from_dict(req["spec"])
        spec.validate(self.layout.ids, self.layout.hidden, self.layout.dim, self.cfg.limits)
        return spec

    def handle(self, seq: int, req: dict) -> dict:
        kind = req.get("kind")
        if req.get("seq") != seq or kind not in KINDS:
            return {"ok": False, "error": f"request must carry seq={seq} and kind in {KINDS}"}
        if kind in SPEC_KINDS and not str(req.get("hypothesis", "")).strip():
            return {"ok": False, "error": "spec requests must state a hypothesis"}
        if kind == "note":
            return {"ok": True, "noted": True}
        if kind == "reject":
            return {"ok": True, "terminal": "rejected", "reason": req.get("reason", "")}
        if kind == "freeze":
            return self._freeze(req)
        budget_key = "layer_error" if kind == "layer_error" else "evaluate"
        limit = (self.cfg.budget.max_layer_error_requests if budget_key == "layer_error"
                 else self.cfg.budget.max_image_evaluations)
        if self.used[budget_key] >= limit:
            return {"ok": False, "error": f"{budget_key} budget exhausted ({limit})"}
        try:
            spec = self._spec(req)
        except (WidthEditError, KeyError, ValueError, TypeError) as e:
            return {"ok": False, "error": f"invalid spec: {e}"}
        self.used[budget_key] += 1
        arith = width_arithmetic(len(self.layout.sites), self.layout.dim, self.layout.hidden, spec.hidden_after,
                                 self.total_params)
        if kind == "layer_error":
            from .wsp_torch import layer_local_error
            return {"ok": True, "spec_digest": spec.digest(), "arithmetic": arith,
                    "layer_error": layer_local_error(self.inf.transformer, self._forwards(), spec)}
        return self._evaluate(seq, spec, arith)

    def _evaluate(self, seq: int, spec: WidthEditSpec, arith: dict) -> dict:
        from .wsp_torch import width_edit
        imgs = {}
        with width_edit(self.inf.transformer, spec) as tok:
            for p in self.dev:
                imgs[p["label"]] = self.generate(p, self.cfg.seed)
            params_edited = tok["params_after"]
        again = self.generate(self.dev[0], self.cfg.seed)
        drift = compare(self.baseline[self.dev[0]["label"]], again)
        restore_ok = drift["rmse_full"] <= max(self.repeat["rmse_full"], 1e-6) * 1.0001
        per_pair = {lab: compare(self.baseline[lab], img) for lab, img in imgs.items()}
        d = self.store.root / "evals" / f"{seq:03d}_{spec.spec_id}"
        for lab, img in imgs.items():
            self.bench._save_png(d / f"{lab}.png", img)
        scr = screen(per_pair, self.seed_pp, self.cfg)
        summary = {"spec_id": spec.spec_id, "spec_digest": spec.digest(), "hidden_after": spec.hidden_after,
                   "arithmetic": arith, "params_while_edited": params_edited,
                   "aggregate": aggregate(per_pair), "per_pair": per_pair, "screen": scr,
                   "restore_verified": bool(restore_ok), "restore_drift": drift, "images": str(d.relative_to(self.store.root))}
        if not restore_ok:
            summary["fatal"] = "restore check failed: the original model did not come back"
        self.evaluated[spec.digest()] = summary
        if scr["pass"] and restore_ok:
            self.passed[spec.digest()] = {**summary, "spec": spec.to_dict()}
        return {"ok": restore_ok, **summary}

    def _freeze(self, req) -> dict:
        digest = req.get("spec_digest")
        ev = self.passed.get(digest)
        if ev is None:
            why = "was never evaluated" if digest not in self.evaluated else "did not pass the development screen"
            return {"ok": False, "error": f"spec {digest} {why} in this session; only screened specs can be frozen"}
        red = ev["arithmetic"]["reduction"]
        if red < self.cfg.acceptance.min_storage_reduction:
            return {"ok": False, "error": f"spec saves {red:.2%}, below the declared target "
                                          f"{self.cfg.acceptance.min_storage_reduction:.0%}; it would stop before "
                                          "build anyway. Revise or reject."}
        frozen = {"namespace": NAMESPACE, "experiment_id": EXPERIMENT_ID, "fluxrt_revision": FLUXRT_REVISION,
                  "protocol_fingerprint": self.cfg.protocol_fingerprint(), "spec": ev["spec"], "spec_digest": digest,
                  "development_evaluation": {k: v for k, v in ev.items() if k != "spec"},
                  "reason": req.get("reason", ""), "frozen_epoch": round(time.time(), 1)}
        self.store.write_json("frozen_spec.json", frozen)
        return {"ok": True, "terminal": "frozen", "spec_digest": digest}

    # ----- loop -----
    def loop(self) -> int:
        seq = 1
        while True:
            self.status("waiting_for_request", next_seq=seq)
            waited = 0.0
            req = None
            while req is None:
                if self.remaining_s() <= 0:
                    self._end("session_deadline")
                    return EXIT_TIMEOUT
                if waited >= self.cfg.budget.pause_timeout_s:
                    self._end("pause_timeout", waited_s=waited)
                    return EXIT_TIMEOUT
                req = self.store.read_request(seq)
                if req is None:
                    self.sleep(self.cfg.budget.poll_s)
                    waited += self.cfg.budget.poll_s
            self.status("working", seq=seq, kind=req.get("kind"))
            try:
                resp = self.handle(seq, req)
            except Exception as e:  # noqa: BLE001 - the programmer must see the failure
                resp = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            resp = {"seq": seq, "kind": req.get("kind"), **resp}
            self.store.write_json(f"responses/{seq:03d}.json", resp)
            self.store.journal({"seq": seq, "request": {k: v for k, v in req.items() if k != "spec"},
                                "spec_digest": resp.get("spec_digest"),
                                "outcome": {k: resp.get(k) for k in ("ok", "error", "terminal")},
                                "screen_pass": (resp.get("screen") or {}).get("pass")})
            if resp.get("terminal") == "frozen":
                self._end("frozen", spec_digest=resp["spec_digest"])
                return EXIT_FROZEN
            if resp.get("terminal") == "rejected":
                self.store.write_json("rejection.json", {"experiment_id": EXPERIMENT_ID, "seq": seq,
                                                         "reason": resp.get("reason", ""),
                                                         "evaluated": list(self.evaluated)})
                self._end("rejected")
                return EXIT_REJECTED
            if resp.get("fatal"):
                self._end("fatal", error=resp["fatal"])
                return EXIT_TIMEOUT
            seq += 1

    def _end(self, state: str, **extra) -> None:
        self.status(state, **extra)
        self.store.journal({"kind": "end", "state": state, **extra})


def run_session(cfg: WspExperimentConfig, out_dir, models_root: str, *, session_s: float, fixtures=None,
                inference_factory=None, bench=None, hooks=(lambda: None, lambda: None),
                clock=time.monotonic, sleep=time.sleep, log=print) -> int:
    from .depth_runner import default_inference_factory, load_fixtures
    out_dir = confine(out_dir)
    if bench is None:
        from experiments.lower_gpu import bench_runner as bench
    inference_factory = inference_factory or default_inference_factory
    fixtures = fixtures or load_fixtures(Path(__file__).resolve().parent / cfg.fixtures_manifest)
    store = SessionStore(out_dir, *hooks)
    # Fail fast (before the model loads) if the request channel does not work:
    # a session that cannot see requests would only idle until its timeout.
    store.reload()
    store.write_json("status.json", {"state": "loading", "experiment_id": EXPERIMENT_ID,
                                     "protocol_fingerprint": cfg.protocol_fingerprint()})
    inference = inference_factory(models_root, str(out_dir / "status.jsonl"), compile_models=False)
    inference.update_prompt_embeds(bench.TRYON_PROMPT)
    s = Session(cfg, store, inference, bench, fixtures["calibration"], models_root, session_s=session_s,
                clock=clock, sleep=sleep, log=log)
    try:
        s.observe()
    except Exception as e:  # noqa: BLE001
        s._end("observation_failed", error=f"{type(e).__name__}: {e}")
        raise
    return s.loop()
