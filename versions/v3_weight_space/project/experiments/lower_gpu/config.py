"""Validated knob-set for the lower-GPU experiment.

Dependency-free. Importing this module does NOT import torch, Modal, FluxRT
or diffusers. Each knob is explicit about what it changes and what prior
evidence (if any) supports it.

Supported knob values (anything else is refused):

* ``text_encoder_offload``
    - ``"gpu_resident"`` : baseline FluxRT behaviour. No change.
    - ``"cpu_offload"``  : keep Qwen3 on CPU; move to CUDA only during
      :meth:`update_prompt_embeds` and move back + ``torch.cuda.empty_cache``.
      Expected to save ~5-7 GiB VRAM; the move+encode runs once per prompt
      change (~0.3-1.0 s wall) and is NOT in the per-frame hot path.
    - ``"cpu_offload_cached"`` : as above, plus a persistent on-disk cache of
      prompt embeddings. The text encoder is loaded lazily only when a
      requested prompt is not in the cache.

* ``prompt_cache_dir`` : directory for the prompt cache. Required when
  ``text_encoder_offload == "cpu_offload_cached"``. Written as safetensors
  files keyed by the SHA-256 of ``(prompt, max_sequence_length, out_layers,
  dtype, device)``; contains ``prompt_embeds`` and ``text_ids``. Nothing
  else is persisted. Loading refuses malformed or oversized files.

* ``int8_transformer`` : opt-in integration with FluxRT's existing
  ``optimum-quanto`` INT8 path, which requires the companion
  ``FLUX.2-klein-4B-int8`` model folder. Prior evidence recorded in
  ``cloud_modal/modal_app.py`` is that the INT8 drop-in was tried and
  removed because it did not help speed and hurt text/logo quality. This
  knob is retained so the result is reproducible; it is NOT recommended
  for a quality-sensitive run.

* ``report_memory_every_s`` : how often the subprocess records
  ``torch.cuda.max_memory_allocated/reserved`` into its status log. The
  live loop itself is not altered. Range 0 (off) .. 60 seconds.

Things explicitly OUT of scope for this experiment package:

* No change to resolution, steps, reference size, tiny_vae, interpolation,
  JPEG quality, send FPS, spatial_cache, flow upscaler. Those are the live
  deployment's quality contract and belong in `cloud_modal/modal_app.py`.
* No model surgery (pruning, distillation, LoRA merging).
* No change to protected `server/live_server.py` or `server/tryon_server.py`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from . import ARTIFACT_VERSION, FLUXRT_REVISION


SUPPORTED_OFFLOAD_MODES = ("gpu_resident", "cpu_offload", "cpu_offload_cached")


@dataclass(frozen=True)
class ExperimentConfig:
    text_encoder_offload: str = "gpu_resident"
    prompt_cache_dir: str | None = None
    int8_transformer: bool = False
    report_memory_every_s: float = 5.0
    # Record-only, written into status JSON so a run can be interpreted.
    gpu_label: str = "unspecified"
    gpu_memory_gib_hint: int = 0

    def __post_init__(self):
        if self.text_encoder_offload not in SUPPORTED_OFFLOAD_MODES:
            raise ValueError(
                f"text_encoder_offload must be one of {SUPPORTED_OFFLOAD_MODES}, "
                f"got {self.text_encoder_offload!r}"
            )
        if self.text_encoder_offload == "cpu_offload_cached":
            if not self.prompt_cache_dir:
                raise ValueError("cpu_offload_cached requires prompt_cache_dir")
            if not isinstance(self.prompt_cache_dir, str):
                raise ValueError("prompt_cache_dir must be an absolute path string")
        if self.int8_transformer not in (True, False):
            raise ValueError("int8_transformer must be a bool")
        if not (0 <= float(self.report_memory_every_s) <= 60):
            raise ValueError("report_memory_every_s must be between 0 and 60 seconds")
        if not isinstance(self.gpu_label, str) or len(self.gpu_label) > 64:
            raise ValueError("gpu_label must be a short string identifier")
        if not isinstance(self.gpu_memory_gib_hint, int) or not 0 <= self.gpu_memory_gib_hint <= 1024:
            raise ValueError("gpu_memory_gib_hint must be an integer in [0, 1024]")

    @classmethod
    def read(cls, path):
        path = Path(path).resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        # Keys starting with "_" are treated as free-form comments so the
        # JSON file can carry inline operator notes without a schema break.
        data = {k: v for k, v in data.items() if not k.startswith("_")}
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown lower-GPU experiment settings: {sorted(unknown)}")
        if data.get("prompt_cache_dir"):
            data["prompt_cache_dir"] = str(
                (path.parent / data["prompt_cache_dir"]).resolve()
            )
        return cls(**data)

    def identity(self):
        """A summary written into every reported artifact for traceability."""
        return {
            "artifact_version": ARTIFACT_VERSION,
            "fluxrt_revision": FLUXRT_REVISION,
            **asdict(self),
        }

    def fingerprint(self):
        raw = json.dumps(self.identity(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()

    def describe_expected_behaviour(self):
        """Operator-facing summary: what changes vs. the baseline deployment.

        Pure text. No speed, memory or quality number is claimed as measured;
        every quantitative statement is labelled as an estimate pending a
        paid run.
        """
        notes = []
        if self.text_encoder_offload == "gpu_resident":
            notes.append(
                "Text encoder: resident on CUDA (baseline FluxRT behaviour)."
            )
        else:
            notes.append(
                "Load policy: text encoder loads straight to CPU; the parent "
                "FluxRT loader is run with self.device temporarily set to 'cpu' "
                "and the compute modules (transformer, VAE, RIFE) are moved to "
                "CUDA one at a time afterwards. Startup peak therefore never "
                "contains the text encoder."
            )
            notes.append(
                "Prompt switch: the encoder is moved to CUDA, inference runs "
                "under torch.no_grad(), then the encoder is moved back to CPU. "
                "Move+encode wall time has NOT been measured on any GPU in "
                "this repository; it depends on the real GPU's PCIe bandwidth."
            )
            notes.append(
                "Per-frame latency: the transformer, VAE and RIFE paths are "
                "untouched. Whether displayed FPS is unchanged is an empirical "
                "question that the comparison run is designed to answer; it is "
                "not asserted here."
            )
            notes.append(
                "Expected VRAM saving vs. gpu_resident: approximately 5-7 GiB "
                "(Qwen3 BF16 weights), from the memory inventory in "
                "experiments/lower_gpu/README.md. Measured value will appear "
                "in bench_report.json.memory_peaks once a run completes."
            )
            notes.append(
                "On OOM during either the encoder move or the encode itself, "
                "the policy restores the encoder on CPU and falls back to a "
                "CPU encode. Numerical parity between the CPU-fallback and "
                "GPU-resident encodes has NOT been verified at the pinned "
                "FluxRT revision; CPU and CUDA kernels may differ in dtype "
                "rounding, so a fallback-produced embedding can diverge "
                "slightly from the baseline."
            )
        if self.text_encoder_offload == "cpu_offload_cached":
            notes.append(
                f"Prompt cache: on-disk safetensors under {self.prompt_cache_dir}. "
                "Repeated prompts skip the text encoder entirely. The cache key "
                "pins the FluxRT revision plus a SHA over the text-encoder "
                "config files and weight-file fingerprint; a mismatched entry "
                "is treated as a miss."
            )
        if self.int8_transformer:
            notes.append(
                "INT8 transformer: enabled via FluxRT's optimum-quanto path. "
                "Prior repo evidence (see cloud_modal/modal_app.py comment on "
                "FLUX.2-klein-4B-int8) says this did not help speed and hurt "
                "text/logo quality; this run is reproducing that path, not "
                "recommending it."
            )
        return notes
