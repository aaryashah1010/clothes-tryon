# Version folder rules

The user's version mapping is V1 = normal B200, V2 = H100 optimization, V3 = weight-space experiments. This supersedes older V2.0/V2.1 naming in historical documents.

1. Read `versions/README.md`, the chosen version's `version.json`, its `AGENTS.md` and its source manifest before implementation or deployment.
2. V1 is frozen. Do not clear its read-only attributes, change its project files, replace its manifest or make a hardlink/symlink into it. Improvements belong in another version.
3. V2 and V3 are independent code copies. All V3 changes must stay under `versions/v3_weight_space/`; do not modify V2, the legacy experiment or shared production files to implement V3.
4. `version.json` describes intended settings; copied historical deployment scripts do not automatically obey it. Before any deployment, implement/inspect the selected version's launcher, unique app naming, state paths, token flow and shutdown scope. Never deploy historical default names over another demo.
5. Use separate version-specific derivative checkpoints, prompt and compile caches, operator state and results. Shared original model weights are read-only inputs. Do not overwrite base weights or another version's cache.
6. Credentials are deliberately absent. Use existing local profiles and environment/secret injection. Never copy `.env`, private manager archives, API tokens or private links into source, manifests or reports.
7. This folder-organization request authorizes no paid GPU run, deployment, download or AI request. Follow `CLAUDE.md`: quote cost and obtain fresh approval before paid work, arm bounded shutdown, and stop/verify the scoped GPU afterward.
8. Preserve the version's original image settings for comparisons. Report actual generated FPS separately from interpolation and browser delivery. V3 is not a smaller or validated model until measured evidence establishes that.
9. Do not reset/stash the user's dirty legacy workspace, move/delete historical runs, commit unrelated files, or treat the source snapshots as new Git tags.
10. Record future changes and results in that version's own documentation; update the main `CONTEXT.md` with the active version and status. Keep original manifests as records of the initial copy.
