"""Offline checks of generated V5 definitions and app/guard stop ordering."""
from importlib import import_module
import os
from pathlib import Path
import secrets
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from prepare_operator import APP, verify


def check(bundle):
    verify(bundle)
    home = bundle.parent / ("operator-" + bundle.name)
    sys.path.insert(0, str(home / "modal_ops"))
    name = APP + "00000000"
    env = dict(V5_APP_NAME=name, V5_CLOUD_APPROVED="1", V5_BUNDLE_PATH=str(bundle),
               V5_VIEWER_TOKEN=secrets.token_urlsafe(32), MODAL_PROFILE="ycgqyay", MODAL_ENVIRONMENT="main")
    connect = socket.socket.connect

    def loopback(sock, address):
        if address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError("External connection blocked")
        return connect(sock, address)

    with patch.dict(os.environ, env), patch.object(socket.socket, "connect", loopback):
        manager = import_module("modal_manage")
        for args in (["start"], ["start", "--approved-usd", "4"], ["start", "--minutes", "21"],
                     ["start", "--workspace", "wrong"], ["start", "--profile", "latency"]):
            with patch.object(sys, "argv", ["test", *args]), patch.object(manager, "configure",
                    side_effect=AssertionError("unexpected cloud action")), patch("sys.stderr"):
                try:
                    manager.main()
                except SystemExit as exc:
                    assert exc.code == 2
                else:
                    raise AssertionError("Unsafe action accepted")
        gpu = import_module("cloud_h100")
        guard = import_module("cloud_watch")
        assert gpu.NAME == guard.NAME == name
        assert manager.validate_state({"app_name": name}) == name
        for rejected in ("fynd-tryon-v2-b200match-00000000", name + "-watch"):
            try:
                manager.validate_state({"app_name": rejected})
            except ValueError:
                continue
            raise AssertionError("Wrong app accepted")
        other = APP + "11111111"
        active = [name, name + "-watch", other]
        stopped = []

        async def app_stop(request):
            stopped.append(request.app_id)
            active.remove(request.app_id)

        def inventory():
            return [dict(name=n, id=n) for n in active], []

        client = SimpleNamespace(_stub=SimpleNamespace(AppStop=app_stop))
        with TemporaryDirectory() as tmp, patch.object(manager, "PRIVATE", Path(tmp)), \
                patch.object(manager, "inventory", inventory), patch("modal.Dict.from_name", return_value={}), \
                patch("modal.client._Client.from_env", return_value=client), patch.object(manager.time, "sleep"):
            state = dict(app_name=name, workspace="ycgqyay")
            manager.stop(state, Path(tmp) / name / "state.json")
            assert stopped == [name, name + "-watch"] and active == [other]
            assert state["gpu_shutdown_verified"]
    print("OFFLINE ONLY: SDK imports, launch guards and simulated scoped cleanup passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
