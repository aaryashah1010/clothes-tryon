"""Local shutdown-only backup; cannot deploy, start or extend a GPU."""
import argparse, json, time
from types import SimpleNamespace
from manage import configure, stop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--modal-profile", required=True)
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    from pathlib import Path
    path = Path(args.state)
    state = json.loads(path.read_text())
    while time.time() < state["deadline"]:
        time.sleep(min(3, max(0, state["deadline"] - time.time())))
    # Stop retries only; never invoke cloud preparation/start actions.
    until = time.time() + 120
    while time.time() < until:
        try:
            configure(args)
            stop(json.loads(path.read_text()), path)
            return
        except Exception as exc:
            print(type(exc).__name__, "during scoped shutdown verification", flush=True)
            time.sleep(3)
    raise SystemExit("Could not verify shutdown; inspect this private state and scoped app")

if __name__ == "__main__": main()
