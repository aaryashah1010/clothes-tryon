# Fynd Try On Versions

Use these folders for all new version-specific work. The original project remains in place as a legacy working directory; it was not moved or reset.

| Version | Folder | Purpose | State |
| --- | --- | --- | --- |
| V1 | `v1_normal_b200/project/` | Normal B200 demo baseline | Frozen source and built website; files are read-only |
| V2 | `v2_h100/project/` | H100 version with encoder offload and prompt caching | Independent copy of the recorded H100 test bundle |
| V3 | `v3_weight_space/project/` | Weight-space and model compression experiments | Editable copy of V2. Experiment 1 (low-rank SVD) rejected on real weights 30 Nov; experiment 2 (measured depth pruning) implemented and CPU-tested 29 Nov but not run. No smaller validated model exists. |

The current names supersede the earlier document's V2.0 and V2.1 communication labels. B200 measurements supporting the offload work remain evidence for V2; they are not a fourth version. These folder names are not Git tags.

## What each folder contains

- `project/`: ordinary file copies of the version's source, built website and required small runtime assets. There are no links to the other versions.
- `version.json`: model, GPU, quality settings, source and release status. This is descriptive metadata, not an automatic deployment launcher.
- `manifest.json`: SHA-256 hashes, original source provenance and copied-file sizes.
- `README.md` and `AGENTS.md`: version-specific rules and next steps.

V1 comes from the normal new-account bundle saved on 25 November. Its recorded source hashes match. This preserves that normal B200 baseline; it does not reconstruct every historical manager deployment. V2 comes from the source bundle used in the 26 November H100 phone test. Its recorded hashes also match. V3 starts with the same H100 baseline in physically separate files.

V1 and V2 contain their recorded **built frontend**, rather than a reconstructed historical Vite source tree. No frontend rebuild was performed. The original working frontend source remains under the legacy project's `site/src/`.

## Verify the snapshots

From the original `clothes_tryon` directory:

```powershell
.\.venv-deploy\Scripts\python.exe tools\freeze_project_versions.py list
.\.venv-deploy\Scripts\python.exe tools\freeze_project_versions.py verify
```

These commands only read local files. `verify` reports changes, missing files and extra project files. Future V2/V3 development will intentionally differ from the initial snapshot; record those changes as a new revision instead of replacing the initial manifest. V1 must continue matching its manifest.

Read-only file attributes protect V1 against accidental changes; the manifest detects changes even if someone removes that attribute. This is a local freeze, not an operating-system access-control boundary or a Git release tag.

## Continue work in one version

Open the appropriate version folder in the IDE. Read its `AGENTS.md` and `version.json` before using any copied script. Work on V3 inside `v3_weight_space/`; do not edit the original `experiments/lower_gpu/` or the V1/V2 copies to implement V3.

Future V3 code belongs in `v3_weight_space/project/experiments/weight_space_v3/` with V3-specific operator/deployment files. Existing `experiments/lower_gpu/` inside V3 is the local inherited baseline for comparisons.

Each version must have its own future app names, configuration, prompt/compile caches, runtime records and result folders. The reserved app prefixes are `fynd-tryon-v1-`, `fynd-tryon-v2-` and `fynd-tryon-v3-`. The copied historical scripts do not yet implement these prefixes. A version-specific launcher and shutdown controls must be wired before deployment; do not deploy their historical defaults.

## Credentials and GPU operation

No `.env`, API keys, private manager archive, viewer links, QR images, generation-model checkpoints, virtual environments or node modules were copied. Credentials remain in the existing local credential stores and server-side secrets. Do not copy the complete `tools/.env` into these folders.

No new deployment or public link was created by this organization step. No GPU, application test or paid API request was started. A future cloud run needs a fresh quoted-cost approval, the correct workspace, one selected GPU and bounded shutdown. Model files can be read from the existing model store; V3 derivative weights and caches must use their own paths.

Generated website assets, private person fixtures and runtime output remain local and are excluded from Git by this folder's `.gitignore`. A full transfer to another machine needs the local assets as well as the tracked source manifests.
