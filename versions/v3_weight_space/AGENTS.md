# V3 work boundary

Read `../AGENTS.md`, `README.md`, `TASK_PROMPT.md` and `version.json`.

- All V3 code, tests, dependencies, launchers and reports must stay inside this version folder. The main `CONTEXT.md` may receive a short status update.
- V1 and V2 are comparison inputs. Do not modify either folder or the legacy production/experimental runtime to implement V3.
- Build the experiment in `project/experiments/weight_space_v3/`. Use this version's local baseline copy; do not import sibling version directories or point runtime writes into them.
- Keep original checkpoints read-only. New edited/compressed checkpoints and prompt/compile caches need V3-specific identities and directories.
- Keep the initial manifest unchanged. Record implementation revisions and benchmark results separately.
- This setup did not approve paid testing. Finish useful local work, then present a bounded costed GPU plan and wait for explicit approval before cloud work.
- Distinguish actual weight-space edits, quantization, offloading and cache changes in every report. Do not claim model compression from lower resident VRAM alone.
