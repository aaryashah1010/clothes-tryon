"""Shared helpers for the three MPEG batch trial scripts.

Running the trial *scripts* on Modal costs money. This module is pure Python
helpers: validation, zip handling, phase bookkeeping and GPU-identity checks.
Importing it does NOT create a Modal App, deploy, allocate a GPU, download a
model or call a paid API. It is safe to import from local inspection tools.

Every trial script (``mpeg_trial.py``, ``mpeg_trial_a100.py``,
``mpeg_trial_flexible.py``) keeps its own ``APP_NAME`` and ``modal.Dict`` name
so historical run state stays isolated. The shared code here only unifies:

  * zip unpacking rules for the private input bundle;
  * run-id validation;
  * the phase vocabulary written to the trial's control ``modal.Dict`` so
    operator tooling can tell these states apart:

      ``cpu_preflight_started`` -> ``cpu_preflight_ok``
      -> ``gpu_requested`` (CPU watchdog armed, call spawned)
      -> ``gpu_allocated`` (container up, torch sees a device)
      -> ``gpu_identity_ok`` (device matches the approved spec)
      -> ``model_loaded`` -> ``running:<phase>`` -> ``complete``
      | ``failed:<ExcClass>`` | ``allocation_timeout`` | ``stopped``

    ``cpu_preflight_ok`` by itself NEVER implies GPU validation.

  * preservation of the original exception class when the batch fails, so a
    TimeoutError from the controller is not conflated with a model crash.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import PurePosixPath
from typing import Iterable

# Ordered list of allowed phase values. Strings are deliberately short because
# they are written into a modal.Dict; validators should reject anything else.
PHASES: tuple[str, ...] = (
    "cpu_preflight_started",
    "cpu_preflight_ok",
    "gpu_requested",
    "gpu_allocated",
    "gpu_identity_ok",
    "model_loaded",
    "running:parity",
    "running:calibrate",
    "running:compare",
    "complete",
    "allocation_timeout",
    "stopped",
)

# Exception classes whose names belong to the controller / window machinery,
# not to the model or data path. Preserved verbatim in summaries so a late
# TimeoutError from a watchdog is not read as a model crash.
WINDOW_EXCEPTION_NAMES: frozenset[str] = frozenset({
    "TimeoutError", "CancelledError", "FunctionCallCancelled",
})


def validate_id(run_id: str) -> None:
    """A run id is a lowercase 32-character hex string (uuid4().hex)."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid experiment run ID")


def unpack_inputs(payload: bytes, destination) -> None:
    """Extract the private input bundle into ``destination``.

    Rejects: payloads over 32 MiB, bundles with duplicate entries, absolute or
    parent-traversal paths, backslashes, unexpected filenames. Required
    fixtures: ``manifest.json``, ``experiment.json``, ``prompt.txt``,
    ``garment.png``. Frame files must live under ``calibration/`` or
    ``evaluation/`` with a ``.png`` suffix.
    """
    if len(payload) > 32 * 1024**2:
        raise ValueError("Input bundle exceeds 32 MiB")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        if len(entries) > 64 or sum(p.file_size for p in entries) > 64 * 1024**2:
            raise ValueError("Input bundle exceeds extraction limits")
        if len({p.filename for p in entries}) != len(entries):
            raise ValueError("Duplicate bundle entries")
        for entry in entries:
            path = PurePosixPath(entry.filename)
            fixed = entry.filename in ("manifest.json", "experiment.json", "prompt.txt", "garment.png")
            frame = (
                len(path.parts) == 2
                and path.parts[0] in ("calibration", "evaluation")
                and path.suffix == ".png"
            )
            if path.is_absolute() or ".." in path.parts or "\\" in entry.filename or not (fixed or frame):
                raise ValueError("Unexpected input bundle path")
            target = destination.joinpath(*path.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))
    required = [destination / p for p in ("manifest.json", "experiment.json", "prompt.txt", "garment.png")]
    if not all(p.is_file() for p in required):
        raise ValueError("Incomplete input bundle")


def gpu_matches(actual_name: str, expected_markers: Iterable[str], minimum_vram_bytes: int,
                total_memory_bytes: int) -> bool:
    """Compare the GPU exposed inside the container with the approved spec.

    ``expected_markers`` are uppercase substrings matched against a
    normalised device name (spaces and hyphens removed). The intent is to
    accept e.g. ``RTX PRO 6000`` for an ``RTX-PRO-6000`` request without
    accepting an unrelated ``RTX 4090``.
    """
    normalised = actual_name.upper().replace(" ", "").replace("-", "")
    return (
        any(marker.upper().replace(" ", "").replace("-", "") in normalised for marker in expected_markers)
        and total_memory_bytes >= minimum_vram_bytes
    )


def write_phase(control, run_id: str, phase: str, **extra) -> None:
    """Append a phase record to the trial's control dict.

    Callers pass the per-trial ``modal.Dict``; we validate the phase string
    against ``PHASES`` so an unknown value cannot slip in. Entries are keyed
    by a monotonic string so historical phases are preserved and can be read
    back in the order they occurred.
    """
    if phase not in PHASES:
        raise ValueError(f"Unknown trial phase: {phase}")
    record = {"phase": phase, "at": time.time(), **extra}
    # A tiny per-run phase log. modal.Dict.put is idempotent; the timestamp
    # suffix makes successive writes distinct without reading first.
    control.put(f"phase:{run_id}:{record['at']:.6f}", record)
    control.put(f"phase_latest:{run_id}", record)


def preserve_exception_class(error: BaseException) -> dict:
    """Describe a failed batch without rewrapping the original exception.

    Returns a small JSON-friendly dict with ``error_type`` plus a boolean
    ``likely_window`` flag when the class belongs to the controller/window
    machinery rather than the model or data path. Callers should record this
    in the trial summary AND re-raise the original exception so the stack
    trace survives.
    """
    name = type(error).__name__
    return {
        "error_type": name,
        "likely_window": name in WINDOW_EXCEPTION_NAMES,
        "message_class": type(error).__module__ + "." + name,
    }


def terminal_status(summary: dict) -> str:
    """Map a batch summary to one plain terminal label.

    Priority: ``allocation_timeout`` beats ``stopped`` beats ``failed:<cls>``
    beats ``complete``. The input dict is trusted; callers are responsible for
    populating ``status``, ``gpu_allocated`` and ``error_type``.
    """
    if summary.get("status") == "complete":
        return "complete"
    if not summary.get("gpu_allocated"):
        return "allocation_timeout" if summary.get("timed_out") else "stopped"
    error = summary.get("error_type") or "UnknownError"
    return f"failed:{error}"
