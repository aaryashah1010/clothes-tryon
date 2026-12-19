# Two ways to run this: pick one

Same code, same H100 settings, same measured quality. The only difference is
who owns the GPU and how you pay for it.

## Version A — Your own H100 server (on-premise)

You buy or rent a physical H100 machine yourself (your own hardware, a data
centre you lease long-term, etc.) and install the software on it once. It then
runs continuously — no per-minute cloud billing, no time limit, you fully
control it.

- **Setup guide:** `versions/v2_h100/onprem/DEPLOY.md` (also packaged inside
  `h100_onprem_release/fynd-tryon-h100.zip` as `DEPLOY_H100_ONPREM.md`).
- **Cost shape:** one upfront/ongoing hardware or lease cost, then free to run
  as much as you want.
- **Best for:** steady, predictable usage — a permanent demo station, an
  office kiosk, long trade-show runs.
- **Downside:** you handle the server yourself (OS updates, disk space,
  HTTPS certificate renewal, uptime).

## Version B — Rent a GPU on demand through Modal (cloud)

No hardware of your own. A GPU is rented by the minute from Modal's cloud,
started only when you need to test or demo, and shut down automatically
afterward.

- **Setup / access guide:** `versions/v2_h100/b200_match/modal_ops/MODAL_ACCESS.md`.
- **Cost shape:** pay only for the minutes the GPU is actually running
  (roughly $4.29/GPU-hour plus a little for CPU/RAM), nothing when it's off.
- **Best for:** occasional tests, demos, or short live sessions where you
  don't want to own or maintain a server.
- **Downside:** every session needs a fresh cost approval and a time limit
  before it starts; the very first run after a while is slower to start
  (loads the model).

## Side by side

| | Version A: Own server | Version B: Modal (cloud) |
|---|---|---|
| Who owns the GPU | You | Modal (rented by the minute) |
| Runs continuously? | Yes, no time limit | No — one bounded session at a time |
| Setup doc | `onprem/DEPLOY.md` | `b200_match/modal_ops/MODAL_ACCESS.md` |
| Needs approval each time? | No, once it's installed | Yes — GPU, time limit and cost agreed before each run |
| Maintenance | You maintain the server | Nothing to maintain between sessions |
| Good for | Permanent / frequent use | Occasional tests and demos |

If you're not sure which to pick: use **Version B (Modal)** to try it out and
decide, then move to **Version A (own server)** once usage is frequent enough
that renting by the minute stops being cheaper.
