"""Runpod REST v2 only. Secrets are read at execution time, never at import."""
import json
import os
from pathlib import Path
import re
import ssl
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT.parent
PROJECT = EXPERIMENT.parents[2]
API = "https://api.runpod.io/v2"
GPU = "NVIDIA H100 80GB HBM3"
DATA_CENTER = "AP-IN-1"

class ApiError(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def tls_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

def key_from_local():
    value = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not value:
        text = (PROJECT / "tools/.env").read_text(encoding="utf-8-sig")
        values = re.findall(r"^\s*(?:export\s+)?RUNPOD_API_KEY\s*=\s*(.*?)\s*$", text, re.M)
        if len(values) != 1:
            raise RuntimeError("Save exactly one RUNPOD_API_KEY in ignored tools/.env")
        value = values[0].strip().strip(chr(34) + chr(39))
    if not value or any(c.isspace() for c in value):
        raise RuntimeError("RUNPOD_API_KEY is empty or malformed")
    return value

class Client:
    def __init__(self):
        self.key = key_from_local()
        self.opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=tls_context()))

    def request(self, method, path, data=None):
        if not path.startswith("/") or "://" in path:
            raise ValueError("Only relative official API paths are allowed")
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(API + path, data=body, method=method,
            headers={"Authorization": "Bearer " + self.key, "Accept": "application/json",
                     "Content-Type": "application/json", "User-Agent": "fynd-v2-runpod/1.0"})
        try:
            with self.opener.open(request, timeout=25) as response:
                raw = response.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            # Pod config/exec error bodies can echo secret env/command values. Do not log them.
            raise ApiError(error.code, "Runpod API returned HTTP " + str(error.code)) from None
        except Exception as error:
            raise RuntimeError("Runpod transport failed: " + type(error).__name__ + "; do not retry Pod creation") from None

    def pods(self):
        from urllib.parse import urlencode
        cursor = None
        items = []
        for _ in range(100):
            query = {"limit": 100, "includeClusterPods": "true"}
            if cursor: query["cursor"] = cursor
            data = self.request("GET", "/pods?" + urlencode(query))
            items.extend(data.get("pods", []))
            pagination = data.get("pagination", {})
            if not pagination.get("hasNextPage"):
                return items
            cursor = pagination.get("nextCursor")
            if not cursor: break
        raise RuntimeError("Pod inventory pagination did not complete")

def private_http(url, token, method="GET", data=None, raw=False):
    from urllib.parse import urlsplit
    host = urlsplit(url).hostname or ""
    local_rehearsal = (os.environ.get("V2_ALLOW_LOCAL_CONTROL") == "1"
                       and host in ("127.0.0.1", "localhost"))
    if not local_rehearsal and not re.fullmatch(r"[a-zA-Z0-9]+-(?:8000|7860)\.proxy\.runpod\.net", host):
        raise ValueError("Unexpected Runpod proxy host")
    opener = urllib.request.build_opener(NoRedirect(), urllib.request.HTTPSHandler(context=tls_context()))
    headers = {"Content-Type": "application/octet-stream", "User-Agent": "Mozilla/5.0 FyndV2Operator/1.0"}
    if token: headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    with opener.open(request, timeout=45) as response:
        return response.read() if raw else json.load(response)

def safe_pod(pod):
    return {k: pod.get(k) for k in ("id", "name", "status", "cost", "gpu", "dataCenterId", "cloud")}

def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".new")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)

def scoped_pod(client, state):
    if not re.fullmatch(r"fynd-tryon-v2-runpod-[0-9a-f]{12}", state["name"]):
        raise RuntimeError("Refusing an unscoped Pod name")
    if client.request("GET", "/account")["id"] != state["account_id"]:
        raise RuntimeError("Runpod account changed; refusing cross-account action")
    if state.get("pod_id"):
        try: matches = [client.request("GET", "/pods/" + state["pod_id"])]
        except ApiError as error:
            if error.status == 404: return None
            raise
    else:
        matches = [p for p in client.pods() if p.get("name") == state["name"]]
    if len(matches) > 1: raise RuntimeError("Multiple matching Pods; manual inspection required")
    if not matches: return None
    pod = matches[0]
    if pod.get("name") != state["name"] or pod.get("env", {}).get("V2_RUN_ID") != state["run_id"]:
        raise RuntimeError("Pod ownership marker mismatch; refusing termination")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", pod["id"]): raise RuntimeError("Invalid Pod ID")
    return pod

def terminate_owned(client, state):
    pod = scoped_pod(client, state)
    if pod is None: return True
    if pod.get("status") != "TERMINATED":
        try: client.request("DELETE", "/pods/" + pod["id"])
        except ApiError as error:
            if error.status != 404: raise
    pod = scoped_pod(client, {**state, "pod_id": pod["id"]})
    return pod is None or pod.get("status") == "TERMINATED"


def safe_error(error, secrets=()):
    text = str(error)
    for secret in secrets:
        if secret: text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"https?://[^\s]+", "[URL]", text)
    return text[:240]
