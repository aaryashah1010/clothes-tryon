FYND LIVE TRY-ON -- PRIVATE MANAGER HANDOFF
Prepared 25 November 2026. Target: gamingsamarth / main on Modal, Mumbai.

START HERE
1. Extract this entire ZIP into a private folder on your laptop. Keep all files
   together. This is for Claude Code (or another Claude agent with local terminal
   access). Uploading the ZIP to an ordinary Claude web conversation cannot run it.
2. Open that folder in Claude Code. Paste:

   Read README_FIRST.txt and CLAUDE.md in this folder. Use the included launcher
   to set up this computer and check the existing gamingsamarth cloud resources.
   Ask me Mobile or Desktop and quote the cost before starting a GPU. Once I
   approve, start one twenty-minute B200 session, warm it, and open the demo
   button/phone QR code. Do not print credential contents or put them in chat.
   Use the normal baseline only. When I say stop, stop it and confirm cleanup.

3. Claude installs local dependencies, verifies the account and existing cloud
   setup, and asks which device you want. Approve a paid window when ready.
4. Wait for "Received nonblank GPU frames" and "Ready". The launcher opens
   OPEN_DEMO.html. Click its button for laptop; scan its QR code for your phone.
   PRIVATE_LINK.txt contains the complete copyable private link as well.
5. In the demo choose a garment, press Start camera, and allow camera access.
   Men: 100 garments. Women: 98. Upload your own uses AI garment preparation;
   choose a clear front-view garment image, wait for Preparing to finish, then
   select it. AI preparation is separately billed to the existing OpenAI account.
6. Tell Claude "Stop the GPU now" when finished. It runs RUN_DEMO.py stop and
   confirms that the scoped demo has zero tasks. Do not close Claude during a
   startup operation. The independent cloud timer remains if the laptop goes away.

WHAT IS INCLUDED AND WHAT IS ALREADY SET UP
- Private Modal account credentials for gamingsamarth, plus viewer/upload-proxy
  access. They provide workspace access, not just a restricted demo button.
  Share this ZIP only with the intended manager; do not commit/publish it or paste
  private_access.json into Claude chat. Claude should run the launcher to load it.
- A frozen copy of the NORMAL app, built website and all 198 garment images.
  No experimental CPU offload, MPEG, quantization or model resizing.
- Desktop: 768 x 432. Mobile: 432 x 768. B200, Mumbai, steps 2, tiny VAE,
  interpolation 2, reference 512, JPEG 92, send FPS 20, spatial cache off.
- One fixed live GPU app, fynd-tryon. The same private CPU website is used for
  either mode. Only ONE mode and ONE camera viewer can be active at a time.
  Stop, wait roughly a minute for lease cleanup, then start to change device mode.
- Model weights (~15 GB) are ALREADY in the account's Modal volume. The CPU
  catalog portal, AI preparation backend and encrypted openai-key secret are
  ALREADY deployed. First use on your PC installs local Python dependencies;
  it does not download model weights to your PC or start GPU inference.
- The raw OpenAI API key is deliberately absent: the upload backend already has
  it in Modal's encrypted secret store. No raw tools/.env or old account tokens
  are included. No sign-in by the manager is required while these credentials work.

COMMANDS (CLAUDE CAN RUN THESE FOR YOU)
Python 3.12 or 3.13 is required. Windows: use py -3.13 or py -3.12 if "python"
opens the Microsoft Store. macOS/Linux: use a Python 3.12/3.13 python3 command.
If Python is missing, Claude should first install an official Python 3.12/3.13
release (python.org or the OS package manager), with OS approval if needed.
Run from the EXTRACTED handoff folder, never from inside the ZIP.

  python RUN_DEMO.py setup
      Local dependency setup and read-only cloud metadata checks; no GPU request.
  python RUN_DEMO.py
      Device menu and explicit session-cost confirmation.
  python RUN_DEMO.py start --device desktop --minutes 20 --approved-usd 5
  python RUN_DEMO.py start --device mobile --minutes 20 --approved-usd 5
      Only AFTER the manager approves the quoted cost for this particular run.
  python RUN_DEMO.py status
      Read-only session/app/container metadata. Does not call the GPU web address.
  python RUN_DEMO.py link
      Recreate/open the private button + QR code; does not start a GPU itself.
  python RUN_DEMO.py stop
      Stop this manager session and confirm its tasks are gone.

SESSION COST AND LIMITS
- Estimate, 25 Nov 2026: one Mumbai B200 with the normal CPU/RAM allocation is
  about $4.01-$4.39 for twenty minutes. Allow $5 BEFORE TAX for compute/setup.
  CPU timer/build, storage and network accounting can vary. Storage/network and
  paid AI upload calls are extra; credits pay eligible Modal compute only.
- Source: https://modal.com/pricing and
  https://modal.com/docs/guide/region-selection (Mumbai narrow-region multiplier).
- This is an estimate and timed shutdown, NOT a provider-enforced $5 spending cap.
  The window starts BEFORE GPU deployment and includes allocation/build/warmup.
  It does not promise twenty minutes of usable video. A cold start can consume
  much of the window. GPU capacity and a valid billing method may be required
  even when the dashboard shows free credits. The launcher changes no billing
  settings, payment methods or workspace spend limits.
- No paid retries, alternate GPU/region, longer window or fresh start without
  another approval. The cloud timer requests shutdown at the fixed deadline and
  retries cleanup for up to four minutes if Modal is slow/unreachable. A cloud
  outage can delay shutdown; check the dashboard if stop cannot be confirmed.
- Closing the camera/tab does NOT immediately stop the GPU allocation. Use Stop
  through Claude/the launcher. The CPU website remains available after GPU stop;
  browsing the catalog alone does not start the GPU while its app is stopped.
  During an active deployment, opening its GPU endpoint may allocate the worker.

IF SOMETHING FAILS
- Run status first. Do not inspect private_access.json in chat or print it.
- "Manager lease already exists": run stop, wait about one minute, run status.
  The timer deliberately holds its lease until cleanup finishes. Never manually
  delete an active lease to bypass it; there may be another operator testing.
- "Another normal demo app exists": the account owner is already running a demo.
  Do not deploy a second GPU or take over. Coordinate with the owner.
- Failed start: launcher requests immediate cleanup and does not retry spending.
  Logs gpu-deploy.log/watchdog-deploy.log are redacted; use them for build errors.
- Missing CPU apps, model inventory or openai-key: ask the project owner to
  restore the existing cloud setup first. This package does not silently charge
  for a replacement 15 GB download or export the raw AI key.
- Invalid credentials: the owner must reissue the private handoff or authorize a
  fresh Modal login into gamingsamarth. Do not fall back to an unrelated account.
- Billing/spend-limit/capacity errors: show the owner the error, stop, and wait.
  Do not raise limits or add a payment method without the owner's approval.
- Emergency: sign in at https://modal.com/apps/gamingsamarth/main and STOP the
  app named fynd-tryon. Confirm Containers has no tasks for that app. Keep the
  independent watchdog alive until cleanup completes. CPU manager/prep services
  do not need stopping. Revoke the handed-off API token when access is no longer
  wanted; revocation also breaks this launcher's timer's future API access, so
  stop all live GPU work BEFORE revoking it.

VALIDATION STATUS
Local source syntax and archive contents can be checked without cloud work.
This launcher and its shutdown/restart flow have NOT had a paid end-to-end run.
The baseline app has prior B200 history, but the new gamingsamarth account has
only had CPU setup/import/HTTP checks so far. Real webcam, mobile Safari, AI
upload generation, B200 allocation and the cloud timer still need an approved
first supervised run. Do not describe this new handoff as already live-tested.
