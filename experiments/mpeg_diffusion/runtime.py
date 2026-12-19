"""Opt-in bridge to FluxRT's spawn-based inference process.

Imported only by launch_experiment.py, never by the normal launch_live.py.
The inference subclass is defined in an importable module so spawn can locate it.
"""

import importlib
import os

from fluxrt.stream_processor.model_inference_subprocess import ModelInferenceSubprocess

from .config import ExperimentConfig
from .engine import MixedResolutionPipeline


def read_runtime_config():
    path = os.environ.get("MPEG_EXPERIMENT_CONFIG")
    if not path:
        raise ValueError("Set MPEG_EXPERIMENT_CONFIG explicitly")
    return ExperimentConfig.read(path)


class ExperimentalInference(ModelInferenceSubprocess):
    def load_models(self):
        experiment = read_runtime_config()
        expected = {"width": experiment.width, "height": experiment.height}
        if self.config["resolution"] != expected or self.config["default_steps"] != experiment.steps:
            raise ValueError("Live server shape/steps differ from the experiment")
        if self.config.get("reference_image_resolution") != {"width": experiment.reference_width, "height": experiment.reference_height}:
            raise ValueError("Reference resolution differs from the experiment")
        if not self.config.get("use_reference_image") or self.config.get("enable_tiny_vae") != experiment.tiny_vae:
            raise ValueError("Reference/tiny VAE settings differ from the experiment")
        for name in ("compile_models", "enable_spatial_cache", "enable_int8_quantization", "enable_flow_upscaler", "use_lora"):
            if self.config.get(name):
                raise ValueError(f"Unsupported experimental setting: {name}")
        if self.config["default_seed"] != experiment.seed:
            raise ValueError("Seed differs from the experiment")
        if experiment.mode == "mixed":
            experiment.require_maps()
        super().load_models()
        for model in (self.transformer, self.text_encoder, self.vae, self.interpolation_model):
            model.requires_grad_(False).eval()
        self.pipe = MixedResolutionPipeline(self.pipe, experiment)
        print(f"EXPERIMENT ONLY: MPEG-inspired {experiment.mode}, eager execution, quality/speed unvalidated", flush=True)

    def process_frame_with_pipeline(self, frame):
        # GUI/server controls cannot silently change the calibrated schedule/seed.
        experiment = self.pipe.config
        if self.process_state["steps"] != experiment.steps or self.process_state["seed"] != experiment.seed:
            raise ValueError("Changing steps/seed during the experiment is unsupported")
        return super().process_frame_with_pipeline(frame)


def install():
    module = importlib.import_module("fluxrt.stream_processor.stream_processor")
    if module.ModelInferenceSubprocess is not ModelInferenceSubprocess:
        raise RuntimeError("Another experimental adapter is already installed")
    module.ModelInferenceSubprocess = ExperimentalInference
