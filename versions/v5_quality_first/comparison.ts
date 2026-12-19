export type Mode = "baseline" | "v5";

// A request is not a mode change until its garment revision is acknowledged.
export function comparison(resend: () => Promise<void>) {
  const button = document.querySelector<HTMLButtonElement>("#compare-mode")!;
  const status = document.querySelector<HTMLElement>("#compare-status")!;
  let requested: Mode = "baseline";
  let active: Mode | null = null;
  let timer = 0;
  let locked = false;
  let displayed = "WAITING";
  const label = () => requested === "baseline" ? "Baseline" : "V5";

  function reset() {
    clearTimeout(timer);
    button.disabled = true;
    button.textContent = "Try V5 stabilization";
    status.textContent = "Start the camera to compare. Baseline runs first.";
    delete status.dataset.mode;
    requested = "baseline";
    active = null;
    displayed = "WAITING";
  }
  function pending() {
    clearTimeout(timer);
    displayed = "SWITCHING";
    active = null;
    delete status.dataset.mode;
    button.disabled = true;
    status.textContent = `Requesting ${label()}...`;
    timer = window.setTimeout(() => {
      button.disabled = locked;
      button.textContent = "Return to baseline";
      status.textContent = "No confirmation yet. Select a garment or return to baseline.";
    }, 10000);
  }
  function confirm(mode: Mode) {
    if (mode !== requested) return false;
    clearTimeout(timer);
    active = mode;
    status.dataset.mode = mode;
    button.disabled = locked;
    button.textContent = active === "baseline" ? "Try V5 stabilization" : "Return to baseline";
    status.textContent = `${label()} confirmed. Waiting for output...`;
    return true;
  }
  function drawn(reason: string) {
    if (!active) return;
    displayed = `${label().toUpperCase()} / ${reason}`;
    const message = active === "baseline" ? "Baseline: stabilization off. Interpolation on."
      : reason === "filtered" ? "V5: stabilization applied before interpolation."
      : `V5: original preserved before interpolation (${reason.replaceAll("_", " ")}).`;
    if (status.textContent !== message) status.textContent = message;
  }
  button.addEventListener("click", () => {
    requested = active === "baseline" ? "v5" : "baseline";
    void resend();
  });
  reset();
  function lock(value: boolean) {
    locked = value;
    button.disabled = locked || (!active && displayed !== "SWITCHING");
    if (!locked && !active && displayed === "SWITCHING") button.textContent = "Return to baseline";
  }
  function request(mode: Mode) {
    requested = mode;
    return resend();
  }
  return { reset, pending, confirm, drawn, request, lock, displayed: () => displayed,
    requested: () => requested, active: () => active };
}
