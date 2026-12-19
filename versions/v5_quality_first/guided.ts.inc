function runPhases() {
  const run = new Trial(performance.now());
  trial = run;
  compare.lock(true);
  const request = () => {
    if (!session || trial !== run) return;
    session.phaseIdx = -1;
    serverStats = {};
    session.event("request_phase", run.phase.name);
    trialRequest = garmentSendVersion + 1;
    promptEl.textContent = `Waiting for ${run.phase.name} output...`;
    show(promptEl, true);
    compare.request(run.phase.mode).catch(() => {
      if (trial !== run) return;
      run.outcome = "request_failed";
      void finishSession();
    });
  };
  request();
  phaseTimer = window.setInterval(() => {
    if (!session || trial !== run) return;
    const now = performance.now();
    const action = run.tick(now);
    if (action === "stop") { void finishSession(); return; }
    if (action === "switch") { request(); return; }
    if (run.started === null) return;
    const elapsed = (now - run.started) / 1000;
    const instruction = elapsed < 6 ? "Stand still" : elapsed < 14 ? "Lean side to side" : "Wave your hands";
    promptEl.textContent = `${run.index + 1}/3 ${run.phase.name}: ${instruction} (${Math.ceil(run.phase.sec - elapsed)} s)`;
  }, 100);
}
