# V1 Normal B200 Baseline

V1 is the frozen normal demo reference. Its code is in `project/`. Source files were copied from the recorded normal new-account bundle saved on 25 November 2026, with all 221 recorded source hashes verified before copying. The code and built frontend were not regenerated or modified. This is the saved normal bundle, not a claim to reconstruct every earlier manager deployment.

The reference uses FLUX.2-klein-4B on B200, with the original GPU-resident encoder path. `version.json` records explicit 768 x 432, two-step, JPEG 92 settings and a 512 x 512 garment reference. Do not infer the demo settings from historical default arguments inside copied scripts.

The entire `project/` tree, `version.json` and `manifest.json` are read-only. Keep them unchanged. The manifest provides SHA-256 checks; read-only attributes alone are not a security boundary. Future fixes belong in a new version or revision.

This copy includes the recorded built website and its catalog assets. It contains neither credentials nor the approximately 15 GB of generation weights. No new V1 app was deployed and no GPU was started. The copied historical launch scripts require a separately reviewed version-specific operator before use; `version.json` is descriptive metadata, not an executable launcher.

For local integrity checks, run `tools/freeze_project_versions.py verify` from the legacy project with its existing Python environment. See `../README.md` for the complete commands and common operating rules.
