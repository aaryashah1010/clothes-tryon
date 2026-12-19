# Giving someone access to the Modal workspace (`texel`)

This is for running the H100 live-test deploy (`modal_manage.py`) from a
different computer/account than the one already set up. It does not cost
anything by itself — cost only starts when someone actually deploys a GPU.

## 1. Invite them to the workspace

1. Go to https://modal.com/settings and sign in as a workspace owner/admin of `texel`.
2. Open **Members** (left sidebar) → **Invite member**.
3. Enter their email, pick a role:
   - **Developer** — can deploy/stop apps, see logs and billing. Needed to run `modal_manage.py start`.
   - **Viewer/Billing-only** — if they should only watch spend, not deploy.
4. Send the invite. They accept it by email and create/sign in to a Modal account.

## 2. They connect their own machine

On their computer (Python already installed):

```bash
pip install modal
modal setup
```

This opens a browser login. After it finishes:

```bash
modal profile list        # confirm "texel" appears
modal profile activate texel
```

Nothing above touches a GPU or spends money — it only stores their login token.

## 3. Read-only checks anyone with access can run (free)

```bash
cd versions/v2_h100/b200_match/modal_ops
python modal_manage.py plan                 # shows the launch settings, no GPU
modal app list                              # any deployed apps
modal container list                        # any GPU currently billing (should be empty)
```

## 4. Running the actual paid test (only with explicit approval)

```bash
python modal_manage.py start --minutes 20 --approved-usd 3
```

This is a single bounded H100 run (20-minute hard cap, $3 allowance, one
attempt, automatic shutdown with a watchdog). **Agree the GPU, time limit and
cost with the team before running this** — do not run it just because access
exists.

**Optional, untested `torch.compile` mode:** add `--compile-mode reduce-overhead`
or `--compile-mode max-autotune` to try a different model-build mode (default
is `default`, i.e. off — this has never been run on a GPU yet). Expect the
first picture to take noticeably longer to appear while it compiles, so budget
extra minutes in `--minutes` for this specifically, and check the downloaded
report afterward for recompiles and any pixel difference before trusting it.

To check and stop a run:

```bash
python modal_manage.py status --state <path from the start command's output>
python modal_manage.py stop   --state <same path>
```

## 5. What they do NOT need

- No Runpod account, no separate API key for this path.
- No access to `tools/.env` or any credential file — `modal setup` stores its
  own token outside the repo and nothing here reads or prints it.
