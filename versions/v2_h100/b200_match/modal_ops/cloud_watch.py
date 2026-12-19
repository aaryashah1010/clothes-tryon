"""Independent CPU deadline: can stop only this unique V2 b200match app.

Identical to the proven latency_stability/cloud_watch.py except for the app
scope (fynd-tryon-v2-b200match-<8 hex>).
"""
import asyncio, os, re, time
from pathlib import Path
import modal
NAME = os.environ.get("V2_APP_NAME", "")
if not re.fullmatch(r"fynd-tryon-v2-b200match-[0-9a-f]{8}", NAME):
    raise ValueError("Invalid V2 app scope")
app = modal.App(NAME + "-watch")
image = modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    image = image.add_local_file(Path(__file__), "/root/cloud_watch.py")


def scoped_cleanup_snapshot(name):
    """Run private RPCs on the SDK's own event loop, matching its cached client.

    Dict.aio and a native _Client must not share a client across different
    loops. The sync bridge below is called from a worker thread, leaving the
    guard coroutine responsive. This helper can only inventory/stop its scope.
    """
    if not re.fullmatch(r"fynd-tryon-v2-b200match-[0-9a-f]{8}", name):
        raise ValueError("Invalid V2 cleanup scope")
    from modal.client import _Client
    from modal._utils.async_utils import synchronizer
    from modal_proto import api_pb2
    async def read_and_stop():
        client = await _Client.from_env()
        apps = await client._stub.AppList(api_pb2.AppListRequest(environment_name="main"))
        active = [a.app_id for a in apps.apps
                  if a.description == name and a.state != api_pb2.APP_STATE_STOPPED]
        for app_id in active:
            await client._stub.AppStop(api_pb2.AppStopRequest(app_id=app_id))
        tasks = await client._stub.TaskList(api_pb2.TaskListRequest(environment_name="main"))
        remaining = [t.task_id for t in tasks.tasks if t.app_description == name]
        return active, remaining
    return synchronizer.create_blocking(read_and_stop)()

@app.function(image=image, cpu=.125, memory=128, timeout=1500, retries=0,
    max_containers=1, region="ap-south", include_source=False,
    secrets=[modal.Secret.from_dict({"V2_APP_NAME": NAME})])
async def guard(deadline):
    if not 0 < deadline - time.time() <= 1200:
        raise ValueError("Deadline must be within 20 minutes")
    control = await modal.Dict.from_name(NAME + "-control", create_if_missing=False).hydrate.aio()
    lease = await control.get.aio("lease")
    if not lease or lease.get("app_name") != NAME or lease.get("deadline") != deadline:
        raise ValueError("Watchdog lease scope/deadline does not match this run")
    # Cancellation also has an independent, monotonic key: an arming read/write
    # can never erase a stop requested concurrently by the operator/runtime.
    cancelled = bool(lease.get("stop_requested") or await control.get.aio("stop_requested"))
    await control.put.aio("lease", {**lease, "armed": not cancelled,
        "armed_at": time.time(), "stop_requested": cancelled})
    while time.time() < deadline and not cancelled:
        try:
            lease = await control.get.aio("lease")
            cancelled = bool(not lease or lease.get("stop_requested") or await control.get.aio("stop_requested"))
        except Exception:
            # Fail closed on loss of the control service; cleanup still proceeds.
            break
        if not cancelled:
            await asyncio.sleep(min(2, max(0, deadline - time.time())))
    stable_since, remaining, active, last_error = None, None, None, None
    until = max(deadline, time.time()) + 75
    while time.time() < until:
        try:
            active, remaining = await asyncio.to_thread(scoped_cleanup_snapshot, NAME)
            if remaining or active:
                stable_since = None
            elif stable_since is None:
                stable_since = max(time.time(), deadline)
            last_error = None
            if time.time() >= deadline and stable_since is not None and time.time() - stable_since >= 60:
                break
        except Exception as exc:
            # Retry STOP/inventory only. Never deploy or request replacement compute.
            last_error = type(exc).__name__
            stable_since, remaining, active = None, None, None
        await asyncio.sleep(2)
    lease = await control.get.aio("lease") or {}
    await control.put.aio("stop_requested", True)
    await control.put.aio("lease", {**lease, "armed": False, "stopped_at": time.time(),
        "remaining_gpu_tasks": remaining, "remaining_apps": active,
        "shutdown_verified": remaining == [] and active == [] and last_error is None,
        "cleanup_error_type": last_error, "stop_requested": True})
