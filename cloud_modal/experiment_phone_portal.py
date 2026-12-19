"""CPU-only phone entry repair for an existing approved experiment.

The private path survives cleaned address bars and fragment-stripping apps.
It restores only the viewer credential, never an API/preparation backend key.
No route can allocate, restart or extend a GPU session.
"""
import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
TRIAL = os.environ["PHONE_TRIAL_APP"]
NAME = os.environ["PHONE_PORTAL_APP"]
ORIGIN = os.environ["PHONE_TRIAL_ORIGIN"]
if not TRIAL.startswith("fynd-tryon-lowgpu-full-") or not NAME.startswith("fynd-tryon-phone-entry-"):
    raise ValueError("Only an isolated experiment can receive a phone entry")
app = modal.App(NAME)
control = modal.Dict.from_name(TRIAL + "-control", environment_name="main")
private = modal.Secret.from_dict({"PHONE_VIEWER_ACCESS": os.environ.get("PHONE_VIEWER_ACCESS", "")})
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("fastapi[standard]==0.115.6", "httpx==0.28.1")
         .env({"PHONE_TRIAL_APP": TRIAL, "PHONE_PORTAL_APP": NAME, "PHONE_TRIAL_ORIGIN": ORIGIN})
         .add_local_dir(ROOT / "site/dist-share", "/app/site", ignore=lambda p:
                        p.name.startswith(".") or (p.suffix == ".html" and p.name != "share.html")))


@app.function(image=image, secrets=[private], cpu=0.25, memory=512,
              region="ap-south", routing_region="ap-south", timeout=180,
              min_containers=0, max_containers=1, scaledown_window=15)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    import hmac
    import json
    import time
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    headers = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}

    def authorized(value):
        expected = os.environ.get("PHONE_VIEWER_ACCESS", "")
        return bool(expected) and hmac.compare_digest(value, expected)

    async def active():
        run = await control.get.aio("run", {})
        return not await control.get.aio("closed", False) and time.time() < run.get("deadline", 0)

    @api.get("/health")
    async def health():
        return {"ok": True, "active": await active(), "phase":
                (await control.get.aio("status", {})).get("phase")}

    @api.get("/")
    async def missing_link():
        return HTMLResponse("<h1>Open the complete private phone link.</h1>", headers=headers)

    @api.get("/open/{access}")
    @api.get("/open/{access}/")
    async def page(access: str):
        if not authorized(access):
            return HTMLResponse("<h1>Open the complete private phone link.</h1>", status_code=401, headers=headers)
        if not await active():
            return HTMLResponse("<h1>This test window has ended.</h1>", status_code=410, headers=headers)
        state = await control.get.aio("status", {})
        target = await control.get.aio("live_url", "")
        if state.get("phase") != "live_ready" or not target:
            return HTMLResponse("<meta http-equiv='refresh' content='4'><h1>Preparing the camera test...</h1>", headers=headers)
        # URL path is retained by share.ts when it cleans query/fragment. A
        # reload or copied address therefore restores the correct token again.
        # Storage is optional (Safari private/restricted storage must not abort).
        boot = """<script>(()=>{const u=new URL(location.href);const h=new URLSearchParams();
        h.set('t',VIEWER_VALUE);h.set('prepToken',VIEWER_VALUE);
        u.searchParams.set('server',GPU_VALUE);u.searchParams.set('prep',location.origin+'/prepare');
        u.searchParams.set('device','laptop');u.searchParams.set('bench','1');u.hash=h.toString();
        try{sessionStorage.setItem('lower-gpu-trial-access',VIEWER_VALUE)}catch(_){}
        history.replaceState(null,'',u.pathname+u.search+u.hash)})();</script>
        <style>#tab-photo{display:none!important}</style>"""
        boot = boot.replace("VIEWER_VALUE", json.dumps(os.environ["PHONE_VIEWER_ACCESS"]))
        boot = boot.replace("GPU_VALUE", json.dumps(target))
        # The private entry is nested under /open/<access>, whereas Vite emits
        # ./assets references. Resolve all document-relative assets at the site
        # root, including scripts, styles and catalog/media fetches.
        content = Path("/app/site/share.html").read_text().replace(
            "<head>", '<head><base href="/">' + boot, 1)
        return HTMLResponse(content, headers=headers)

    @api.post("/prepare")
    async def prepare(request: Request):
        if not authorized(request.headers.get("x-token", "")):
            return JSONResponse({"ok": False, "error": "Open the complete private phone link."}, status_code=401)
        if not await active():
            return JSONResponse({"ok": False, "error": "This test window has ended."}, status_code=403)
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 8 * 1024 * 1024:
                return JSONResponse({"ok": False, "error": "8 MB maximum."}, status_code=413)
        try:
            async with httpx.AsyncClient(timeout=115) as client:
                response = await client.post(ORIGIN + "/prepare", content=bytes(data),
                    headers={"X-Token": os.environ["PHONE_VIEWER_ACCESS"]})
            return Response(response.content, status_code=response.status_code,
                            media_type="application/json", headers=headers)
        except httpx.HTTPError:
            return JSONResponse({"ok": False, "error": "Preparation service could not be reached."}, status_code=502)

    # Older tracker bundles explicitly resolve their base from location.href
    # instead of document.baseURI. Their /open/models and /open/mediapipe paths
    # must also reach the same public static assets.
    api.mount("/open", StaticFiles(directory="/app/site"), name="entry-assets")
    api.mount("/", StaticFiles(directory="/app/site"), name="site")
    return api
