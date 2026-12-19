"""Opt-in FluxRT subclass that realises the lower-GPU offload policy.

All behaviour lives in instance methods on :class:`LowerGpuInference`. No class
monkeypatching, no decorator shuffling: the subclass simply overrides
``load_models`` and ``update_prompt_embeds`` and dispatches on the experiment
config. Two independent instances in the same process are safe; a second
``install()`` call is idempotent.

The subclass is loaded in two places:

* **Live launch** (see :mod:`experiments.lower_gpu.launch_experiment`) calls
  :func:`install` which swaps the class FluxRT's ``StreamProcessor``
  instantiates. That is a one-shot module-level rebind, not a per-instance
  patch.
* **Offline benchmark** (see :mod:`experiments.lower_gpu.bench_runner`)
  instantiates :class:`LowerGpuInference` directly, in-process.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fluxrt.stream_processor.model_inference_subprocess import ModelInferenceSubprocess

from . import FLUXRT_REVISION
from .config import ExperimentConfig
from .offload import (
    record_event,
    reset_peak_memory,
    sample_memory,
    text_encoder_identity,
)

DEFAULT_STATUS_LOG = "/tmp/lower_gpu_status.jsonl"


def read_runtime_config() -> ExperimentConfig:
    path = os.environ.get("LOWER_GPU_EXPERIMENT_CONFIG")
    if not path:
        raise ValueError("Set LOWER_GPU_EXPERIMENT_CONFIG explicitly")
    return ExperimentConfig.read(path)


class LowerGpuInference(ModelInferenceSubprocess):
    """Baseline FluxRT inference with a configurable text-encoder offload policy.

    The compute path (transformer, VAE, RIFE, references, resolutions,
    interpolation, steps) is unchanged. Only how long the Qwen3 text encoder
    stays resident on CUDA differs, plus optional on-disk caching of its
    output. Everything that matters for quality is controlled by the FluxRT
    config file and the production ``LIVE_ARGS``, not by this class.
    """

    # --- construction ------------------------------------------------------

    def __init__(self, *args, experiment_config: ExperimentConfig | None = None,
                 status_log_path: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.experiment: ExperimentConfig = experiment_config or read_runtime_config()
        self.status_log_path: str = status_log_path or os.environ.get(
            "LOWER_GPU_STATUS_LOG", DEFAULT_STATUS_LOG
        )
        # Peak memory categories; populated by load_models and update_prompt_embeds.
        self.memory_peaks: dict[str, dict] = {}
        # text encoder identity, computed once after load_models.
        self._text_encoder_identity: dict | None = None
        # Reject an inconsistent FluxRT INT8 configuration early.
        if self.config.get("enable_int8_quantization") and not self.experiment.int8_transformer:
            raise ValueError(
                "FluxRT INT8 is on but the experiment config did not opt in; "
                "set int8_transformer=true explicitly or disable INT8 in FluxRT."
            )
        if self.experiment.int8_transformer and not self.config.get("enable_int8_quantization"):
            # Turn on FluxRT INT8 so load_quantized_models runs.
            self.config["enable_int8_quantization"] = True

    # --- model loading -----------------------------------------------------

    def load_models(self):
        """Load weights so the text encoder never shares CUDA with the pipeline.

        In ``gpu_resident`` mode this is a straight call to the parent loader.
        In an offload mode we temporarily set ``self.device = "cpu"`` so the
        parent loader materialises every module (text encoder, transformer,
        VAE, interpolation) on CPU, then move ONLY the compute modules back
        to CUDA individually, leaving the text encoder on CPU. This way the
        startup peak never contains the text encoder.
        """
        import torch

        reset_peak_memory()
        offloading = self.experiment.text_encoder_offload != "gpu_resident"
        record_event(self.status_log_path, "load_models_begin",
                     offload_mode=self.experiment.text_encoder_offload,
                     int8=bool(self.experiment.int8_transformer),
                     load_policy="cpu_first" if offloading else "gpu_resident",
                     memory=sample_memory())

        if offloading:
            self._load_offloaded()
        else:
            super().load_models()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        after_load = sample_memory()
        self.memory_peaks["startup_peak"] = after_load
        record_event(self.status_log_path, "load_models_end", memory=after_load,
                     text_encoder_device=self._encoder_device_str())

        # Compute and cache the text encoder identity for the embedding cache.
        try:
            self._text_encoder_identity = text_encoder_identity(
                self.config["models_path"], FLUXRT_REVISION
            )
        except Exception as error:
            record_event(self.status_log_path, "text_encoder_identity_failed",
                         error=repr(error))
            self._text_encoder_identity = None

        if offloading:
            # Record the memory floor; this is the ceiling the compute modules
            # alone contribute (text encoder was never on CUDA to subtract).
            self.memory_peaks["after_text_encoder_offload"] = after_load
            record_event(self.status_log_path, "after_text_encoder_offload",
                         memory=after_load,
                         text_encoder_device=self._encoder_device_str(),
                         note="encoder never resided on CUDA during load")

    def _load_offloaded(self):
        """Load everything on CPU, then push only compute modules to CUDA.

        Rationale: the FluxRT parent writes ``.to(self.device, dtype)`` into
        every module during ``load_models``. If we leave ``self.device`` as
        the real CUDA device, the text encoder peaks on CUDA before we can
        move it off. Setting ``self.device = "cpu"`` during the parent call
        forces every ``.to`` to be a no-op for device (CPU is where tensors
        already live after ``from_pretrained``), so the CUDA peak is zero
        until we explicitly move compute modules below.
        """
        import torch

        real_device = self.device
        self.device = "cpu"
        try:
            super().load_models()
        finally:
            self.device = real_device
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # Push compute modules back to CUDA one at a time, freeing between
        # moves so a tight card can tolerate the sum. Text encoder stays on
        # CPU and ``update_prompt_embeds`` is responsible for moving it
        # transiently for each prompt change.
        for name, target_dtype in (
            ("transformer", self.dtype),
            ("vae", self.dtype),
            ("interpolation_model", torch.float16),  # IFNet uses fp16, per FluxRT
        ):
            module = getattr(self, name, None)
            if module is None:
                continue
            module.to(real_device, target_dtype)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        # The ``pipe`` holds references to the modules above; moving the
        # modules in place updates ``pipe._execution_device``. Do NOT call
        # ``self.pipe.to(real_device)`` here: that would drag the text
        # encoder back to CUDA.
        record_event(self.status_log_path, "offloaded_load_done",
                     memory=sample_memory(),
                     text_encoder_device=self._encoder_device_str())

    # --- prompt encoding ---------------------------------------------------

    def update_prompt_embeds(self, prompt):
        """Encode ``prompt``, honouring the configured offload mode.

        All encode paths run inside ``torch.no_grad()`` because the Qwen3
        forward is inference-only here. The method also owns the
        ``torch.cuda.synchronize`` / ``reset_peak_memory`` boundary for the
        prompt-switch memory sample, so ``memory_peaks["prompt_switch_peak"]``
        reflects the full move+encode+move sequence, not just the encode.
        """
        import torch

        # The resident path is the upstream code exactly, inside no_grad.
        if self.experiment.text_encoder_offload == "gpu_resident":
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            reset_peak_memory()
            with torch.no_grad():
                super().update_prompt_embeds(prompt)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._record_prompt_switch_peak(prompt, cached=False, cpu_fallback=False)
            return

        # Offload path: try the on-disk cache first (no encoder move).
        if self.experiment.text_encoder_offload == "cpu_offload_cached":
            if self._try_prompt_cache_hit(prompt):
                return

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        reset_peak_memory()
        cpu_fallback = False
        moved_to_gpu = False
        encode_error: BaseException | None = None

        # ``torch.cuda.OutOfMemoryError`` is a RuntimeError subclass in modern
        # torch; catching it explicitly lets other CUDA-side RuntimeErrors
        # propagate unchanged instead of being silently routed into the CPU
        # fallback. We keep the message-sniffing branch only as a defensive
        # fallback for torch builds that do not expose the class.
        oom_classes: tuple[type, ...] = (RuntimeError,)
        try:
            oom_classes = (torch.cuda.OutOfMemoryError,)
        except AttributeError:
            pass

        try:
            self._move_encoder_to_gpu()
            moved_to_gpu = True
            with torch.no_grad():
                super().update_prompt_embeds(prompt)
        except oom_classes as oom:
            # True CUDA OOM: route to CPU fallback below.
            record_event(
                self.status_log_path, "prompt_encode_oom_fallback_cpu",
                error=repr(oom),
                failed_during="move_to_gpu" if not moved_to_gpu else "encode",
                detector="OutOfMemoryError",
            )
            cpu_fallback = True
        except RuntimeError as other:
            # Legacy fallback: some torch builds raise plain RuntimeError for
            # OOM. Only treat the exact "out of memory" phrase as OOM; every
            # other CUDA RuntimeError is preserved and re-raised below after
            # the encoder has been restored to CPU.
            if "out of memory" in str(other).lower():
                record_event(
                    self.status_log_path, "prompt_encode_oom_fallback_cpu",
                    error=repr(other),
                    failed_during="move_to_gpu" if not moved_to_gpu else "encode",
                    detector="message_match",
                )
                cpu_fallback = True
            else:
                encode_error = other

        # Always attempt to restore the encoder on CPU, even if the caller
        # will shortly see an error. Done OUTSIDE finally so we can tell a
        # restore failure apart from the primary error and raise cleanly.
        restore_error: BaseException | None = None
        try:
            self._move_encoder_to_cpu()
        except Exception as e:
            restore_error = e
            record_event(
                self.status_log_path, "text_encoder_restore_failed_after_error",
                error=repr(e),
            )

        # If restore failed, the device state is uncertain: fail the run
        # explicitly. Do NOT continue with CPU fallback or re-raise the
        # original error as the only diagnostic -- a stranded encoder on
        # CUDA will OOM the next frame and the operator should hear why.
        if restore_error is not None:
            if encode_error is not None:
                raise RuntimeError(
                    "Text encoder restore to CPU failed after a prior encode "
                    "error; device state is uncertain and this run cannot "
                    f"continue. Prior encode error: {encode_error!r}"
                ) from restore_error
            if cpu_fallback:
                raise RuntimeError(
                    "Text encoder restore to CPU failed after a CUDA OOM; "
                    "device state is uncertain and this run cannot continue."
                ) from restore_error
            raise RuntimeError(
                "Text encoder restore to CPU failed; device state is uncertain "
                "and this run cannot continue."
            ) from restore_error

        # Preserved non-OOM CUDA errors propagate with their original class.
        if encode_error is not None:
            raise encode_error

        if cpu_fallback:
            self._encode_on_cpu(prompt)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._record_prompt_switch_peak(prompt, cached=False, cpu_fallback=cpu_fallback)

        if self.experiment.text_encoder_offload == "cpu_offload_cached" and not cpu_fallback:
            # Only persist entries produced by the hot-path encode. The CPU
            # fallback path may differ numerically from a GPU encode (dtype
            # kernel differences) and we have not verified parity, so we do
            # not pollute the cache with those tensors.
            self._persist_prompt_cache_entry(prompt)

    # --- internals ---------------------------------------------------------

    def _encoder_device_str(self) -> str:
        try:
            parameter = next(self.text_encoder.parameters())
            return str(parameter.device)
        except Exception:
            return "unknown"

    def _move_encoder_to_cpu(self) -> None:
        try:
            import torch
            self.text_encoder.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as error:
            record_event(self.status_log_path, "text_encoder_move_cpu_failed",
                         error=repr(error))
            raise

    def _move_encoder_to_gpu(self) -> None:
        try:
            self.text_encoder.to(self.device)
        except Exception as error:
            record_event(self.status_log_path, "text_encoder_move_gpu_failed",
                         error=repr(error))
            raise

    def _encode_on_cpu(self, prompt) -> None:
        """CPU-only fallback for prompt encoding on tight GPUs.

        Produces a ``prompt_embeds`` tensor of the same shape as the GPU path
        for the same prompt. Numerical parity with the GPU encode is NOT
        verified at this FluxRT revision; CPU and CUDA kernels can differ
        in dtype rounding, so the resulting image may diverge slightly from
        the GPU path. Called ONLY from the OOM recovery branch above.
        """
        import torch
        # Move pipeline's text encoder slot to CPU so pipe.encode_prompt stays
        # on CPU for this call. The transformer and VAE remain on CUDA.
        self.pipe.text_encoder.to("cpu")
        # Match FluxRT's encode_prompt call signature exactly.
        with torch.no_grad():
            self.prompt_embeds, _text_ids = self.pipe.encode_prompt(
                prompt=prompt, device="cpu", num_images_per_prompt=1,
                max_sequence_length=512, text_encoder_out_layers=(9, 18, 27),
            )
        # Move the resulting tensor to CUDA so the transformer can consume it.
        self.prompt_embeds = self.prompt_embeds.to(self.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        try:
            self.update_controller.reset_cache()
        except Exception:
            pass

    def _record_prompt_switch_peak(self, prompt, *, cached: bool, cpu_fallback: bool) -> None:
        """Sample memory at a known-quiet CUDA moment.

        Callers are expected to have called ``torch.cuda.synchronize`` before
        invoking this helper so ``max_memory_allocated`` reflects everything
        the prompt switch actually used. We sync defensively here as well in
        case a caller forgot.
        """
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass
        snapshot = sample_memory()
        existing = self.memory_peaks.get("prompt_switch_peak") or {}
        key = "max_allocated_mib"
        if snapshot.get(key, 0) >= existing.get(key, -1):
            self.memory_peaks["prompt_switch_peak"] = snapshot
        record_event(self.status_log_path, "prompt_encode",
                     memory=snapshot, cached=cached, cpu_fallback=cpu_fallback)

    # --- prompt cache ------------------------------------------------------

    def _cache_dir(self) -> str | None:
        if self.experiment.text_encoder_offload != "cpu_offload_cached":
            return None
        return self.experiment.prompt_cache_dir

    def _try_prompt_cache_hit(self, prompt) -> bool:
        cache_dir = self._cache_dir()
        identity = self._text_encoder_identity
        if not cache_dir or not identity:
            return False
        from .prompt_cache import cache_key, load_entry
        dtype_str = str(getattr(self, "dtype", "unknown"))
        key = cache_key(
            prompt,
            max_sequence_length=512, out_layers=(9, 18, 27),
            dtype_str=dtype_str,
            text_encoder_sha256=identity["sha256"],
            fluxrt_revision=FLUXRT_REVISION,
        )
        hit = load_entry(cache_dir, key, device=self.device,
                         dtype_str=dtype_str,
                         text_encoder_sha256=identity["sha256"])
        if hit is None:
            record_event(self.status_log_path, "prompt_cache_miss", key=key)
            return False
        self.prompt_embeds, _text_ids = hit
        try:
            self.update_controller.reset_cache()
        except Exception:
            pass
        self._record_prompt_switch_peak(prompt, cached=True, cpu_fallback=False)
        record_event(self.status_log_path, "prompt_cache_hit", key=key)
        return True

    def _persist_prompt_cache_entry(self, prompt) -> None:
        cache_dir = self._cache_dir()
        identity = self._text_encoder_identity
        if not cache_dir or not identity:
            return
        from .prompt_cache import cache_key, save_entry
        import torch
        dtype_str = str(getattr(self, "dtype", "unknown"))
        key = cache_key(
            prompt,
            max_sequence_length=512, out_layers=(9, 18, 27),
            dtype_str=dtype_str,
            text_encoder_sha256=identity["sha256"],
            fluxrt_revision=FLUXRT_REVISION,
        )
        # FluxRT's ModelInferenceSubprocess.update_prompt_embeds only stores
        # prompt_embeds on self; text_ids are not retained. Save a text_ids
        # placeholder whose shape matches the embedding sequence length so
        # load_entry's validator passes. The pipeline recomputes text_ids
        # from tokenisation on every call, so a placeholder is safe here.
        try:
            length = int(self.prompt_embeds.shape[1])
        except Exception:
            record_event(self.status_log_path, "prompt_cache_save_shape_unknown")
            return
        stub_text_ids = torch.zeros(1, length, 3, dtype=torch.int64)
        try:
            save_entry(
                cache_dir, key, self.prompt_embeds, stub_text_ids,
                prompt=prompt, max_sequence_length=512,
                out_layers=(9, 18, 27), dtype_str=dtype_str,
                text_encoder_sha256=identity["sha256"],
                fluxrt_revision=FLUXRT_REVISION,
            )
            record_event(self.status_log_path, "prompt_cache_save_ok", key=key)
        except Exception as error:
            record_event(self.status_log_path, "prompt_cache_save_failed",
                         error=repr(error))


# ---------------------------------------------------------------------------
# install hook (live path only)
# ---------------------------------------------------------------------------


def install() -> None:
    """Point FluxRT's ``StreamProcessor`` at :class:`LowerGpuInference`.

    Idempotent: a second call with the same subclass installed is a no-op.
    Raises if a DIFFERENT adapter is already installed.
    """
    import importlib
    module = importlib.import_module("fluxrt.stream_processor.stream_processor")
    current = module.ModelInferenceSubprocess
    if current is LowerGpuInference:
        return
    if current is not ModelInferenceSubprocess:
        raise RuntimeError(
            f"A different experimental adapter is already installed: {current}"
        )
    module.ModelInferenceSubprocess = LowerGpuInference
