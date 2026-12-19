"""Lower-GPU memory experiment. Opt-in. Importing this package starts nothing.

Primary goal: run the existing FluxRT live try-on on a smaller or cheaper GPU
than B200 by cutting resident VRAM without changing the compute path. Default
knobs are safe; nothing takes effect until `launch_experiment.py` is invoked
with ``LOWER_GPU_EXPERIMENT_CONFIG`` and ``APP_NAME=fynd-tryon-lowgpu-*``.

This package is deliberately separate from `experiments/mpeg_diffusion/`.
"""

FLUXRT_REVISION = "32206e8255b085b9075e05d389781bcbc728d513"
ARTIFACT_VERSION = 1
