"""Independent CPU timer for the private manager launcher; never allocates a GPU."""
import modal

app = modal.App("fynd-tryon-manager-watchdog")
CONTROL = "fynd-manager-demo-control"


@app.function(image=modal.Image.debian_slim(python_version="3.12"),
              cpu=0.125, memory=128, region="ap-south", timeout=30 * 60,
              max_containers=1, retries=0)
def watch(session_id: str, deadline: float):
    import time

    if not 0 < deadline - time.time() <= 20 * 60:
        raise ValueError("A manager window must end within twenty minutes.")
    control = modal.Dict.from_name(CONTROL, environment_name="main")

    def owned():
        state = control.get("active", {})
        return state if state.get("session_id") == session_id else None

    state = owned()
    if state is None or state.get("deadline") != deadline:
        raise ValueError("No matching manager lease.")
    state["armed"] = True
    control.put("active", state)
    print("Manager shutdown timer armed; no GPU requested by this function.", flush=True)
    while time.time() < deadline:
        state = owned()
        if state is None:
            return
        if state.get("stop_requested"):
            break
        time.sleep(min(3, max(0, deadline - time.time())))

    # Keep the lease throughout cleanup. It prevents a new launch from racing
    # an older timer. Stop only this lease's fixed, reserved demo app name.
    # If the operator died during deploy, app_id may not yet be recorded.
    # The launcher refuses to reserve this name while another app is deployed.
    from modal.client import _Client
    from modal_proto import api_pb2
    from modal._utils.async_utils import synchronizer

    async def task_count(app_id):
        client = await _Client.from_env()
        tasks = await client._stub.TaskList(api_pb2.TaskListRequest(
            environment_name="main", app_id=app_id))
        return len(tasks.tasks)

    count_tasks = synchronizer.create_blocking(task_count)
    until = time.time() + 4 * 60
    clean_since = None
    last_id = None
    while time.time() < until:
        state = owned()
        if state is None:
            return
        try:
            try:
                target = modal.App.lookup("fynd-tryon", environment_name="main")
            except modal.exception.NotFoundError:
                target = None
            if target is not None:
                expected = state.get("app_id")
                if expected and target.app_id != expected:
                    state.update(phase="cleanup_blocked_app_changed")
                    control.put("active", state)
                    return
                last_id = target.app_id
                target.stop()
            running = count_tasks(last_id) if last_id else 0
            if running == 0:
                clean_since = clean_since or time.time()
            else:
                clean_since = None
            state["phase"] = "stopping"
            control.put("active", state)
            # Catch deployments finishing shortly after the operator died.
            if clean_since and time.time() - clean_since >= 60:
                state.update(phase="stopped", stopped_at=time.time())
                control.put(session_id, state)
                control.pop("active")
                print("Scoped manager app stopped; no remaining tasks.", flush=True)
                return
        except Exception as error:
            print("Cleanup retry:", type(error).__name__, flush=True)
            clean_since = None
        time.sleep(5)
    state = owned()
    if state:
        state.update(phase="cleanup_needs_dashboard_check")
        control.put("active", state)
    raise RuntimeError("Could not confirm cleanup; check the demo app in Modal.")
