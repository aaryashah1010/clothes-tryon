"""Image comparison diagnostics for paired try-on outputs.

These are DIAGNOSTICS. Pixel similarity cannot establish that a garment's
print, closure or sleeve length survived an edit; the paired gallery review by
a person is the decisive check. What these add over a single RMSE number:

* the frame is split into a heuristic central torso band (where the garment
  is) and its complement (background, head, edges), so a candidate that keeps
  the background and destroys the garment cannot hide behind a good average;
* a gradient-structure correlation, which reacts to smeared prints, lost
  stripes and softened text that barely move the RMSE.

The torso band is a fixed geometric heuristic, not a segmentation. It is
identical for baseline and candidate, so it is fair for comparison, and it is
reported as a heuristic everywhere.
"""

from __future__ import annotations

import numpy as np

TORSO_BAND = {"x0": 0.25, "x1": 0.75, "y0": 0.30, "y1": 0.85}


def as_float_rgb(img) -> np.ndarray:
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {a.shape}")
    return a.astype(np.float64)


def torso_mask(height: int, width: int, band: dict | None = None) -> np.ndarray:
    b = band or TORSO_BAND
    m = np.zeros((height, width), dtype=bool)
    m[int(b["y0"] * height):int(b["y1"] * height), int(b["x0"] * width):int(b["x1"] * width)] = True
    return m


def _rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a - b) ** 2
    if mask is not None:
        d = d[mask]
    return float(np.sqrt(d.mean())) if d.size else float("nan")


def _gray(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _grad_mag(g: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.sqrt(gx * gx + gy * gy)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a.dot(b) / den) if den > 0 else 1.0


def compare(reference, candidate, band: dict | None = None) -> dict:
    """Compare two RGB frames of identical shape. Values are on a 0-255 scale."""
    a, b = as_float_rgb(reference), as_float_rgb(candidate)
    if a.shape != b.shape:
        raise ValueError(f"image shapes differ: {a.shape} vs {b.shape}")
    h, w = a.shape[:2]
    torso = torso_mask(h, w, band)
    mse = float(((a - b) ** 2).mean())
    ga, gb = _gray(a), _gray(b)
    return {
        "rmse_full": _rmse(a, b),
        "rmse_garment_band": _rmse(a, b, np.repeat(torso[:, :, None], 3, axis=2)),
        "rmse_background": _rmse(a, b, np.repeat(~torso[:, :, None], 3, axis=2)),
        "max_abs": float(np.abs(a - b).max()),
        "p99_abs": float(np.percentile(np.abs(a - b), 99)),
        "psnr_db": float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf"),
        "gradient_structure_corr": _corr(_grad_mag(ga), _grad_mag(gb)),
        "identical": bool(np.array_equal(np.asarray(reference), np.asarray(candidate))),
        "band": dict(band or TORSO_BAND),
        "note": "diagnostics only; the torso band is a geometric heuristic, not a garment segmentation",
    }


def aggregate(per_pair: dict) -> dict:
    """Mean/worst over a set of ``{pair_label: compare(...)}`` results."""
    if not per_pair:
        return {}
    keys = ("rmse_full", "rmse_garment_band", "rmse_background", "p99_abs", "gradient_structure_corr")
    out = {}
    for k in keys:
        vals = [v[k] for v in per_pair.values() if isinstance(v.get(k), (int, float))]
        if not vals:
            continue
        out[f"mean_{k}"] = float(np.mean(vals))
        out[f"worst_{k}"] = float(min(vals) if k == "gradient_structure_corr" else max(vals))
    out["pairs"] = len(per_pair)
    return out
