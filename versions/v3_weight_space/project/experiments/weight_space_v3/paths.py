"""Validated output roots. Allowed: the V3 project root, plus an explicit
absolute V3 results root given by V3_RESULTS_ROOT (used for the mounted
results volume in containers). Nothing else; no global bypass."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3_ROOT = HERE.parents[1]
RESULTS_ENV = "V3_RESULTS_ROOT"


def allowed_roots() -> list[Path]:
    roots = [V3_ROOT]
    extra = os.environ.get(RESULTS_ENV)
    if extra:
        p = Path(extra)
        if not p.is_absolute() or "v3" not in p.as_posix().lower():
            raise ValueError(f"{RESULTS_ENV} must be an absolute path containing 'v3'; got {extra!r}")
        roots.append(p.resolve())
    return roots


def confine(path) -> Path:
    p = Path(path).resolve()
    for root in allowed_roots():
        try:
            p.relative_to(root)
            return p
        except ValueError:
            continue
    raise ValueError(f"output path {p} is outside the allowed V3 roots {[str(r) for r in allowed_roots()]}; refusing")
