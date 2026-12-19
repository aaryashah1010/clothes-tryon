"""HTTPS catalog/upload page for the existing single-viewer B200 deployment.

Deploy with tools/deploy_manager_portal.py. This app has CPU resources only;
camera frames go directly to the existing texel laptop GPU. Garment preparation
is proxied to the existing cloud prep service using its server-side access token.
No OpenAI key is copied into this workspace and no GPU deployment is modified.
"""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
GPU_URL = "https://gamingsamarth--fynd-tryon-live.ap-south.modal.run"
PREP_URL = "https://gamingsamarth--fynd-tryon-prep-web.ap-south.modal.run/prepare"
ACCESS = os.environ.get("MANAGER_ACCESS_TOKEN", "")
PREP_ACCESS = os.environ.get("PREP_ACCESS_TOKEN", "")
if modal.is_local() and (not ACCESS or not PREP_ACCESS):
    raise ValueError("Use tools/deploy_manager_portal.py to load private settings.")

app = modal.App("fynd-tryon-manager")
runtime = modal.Secret.from_dict({"MANAGER_ACCESS_TOKEN": ACCESS, "PREP_ACCESS_TOKEN": PREP_ACCESS})
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]==0.115.6", "httpx==0.28.1")
    .add_local_dir(
        ROOT / "site/dist-share", "/app/site",
        # Local convenience pages can contain viewer settings. Publish only the
        # real built entry page and assets, never local/private HTML or dotfiles.
        ignore=lambda path: path.name.startswith(".") or (path.suffix == ".html" and path.name != "share.html"),
    )
)


@app.function(image=image, secrets=[runtime], region="ap-south", routing_region="ap-south",
              cpu=0.25, memory=512, min_containers=0, max_containers=1,
              scaledown_window=120, timeout=180)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    import asyncio
    import hmac
    import json
    import re
    import time

    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    recent: list[float] = []
    preparing = asyncio.Semaphore(2)
    # Execute before the built module: share.ts cleans the address bar, so put
    # the service settings back on reload and remember private prep access only
    # in this browser. Tokens are supplied in the private link, never in assets.
    bootstrap = """<script>
(() => {
  const url = new URL(location.href);
  const access = new URLSearchParams(url.hash.slice(1));
  const key = 'fynd-manager-prep-access';
  let prep = access.get('prepToken') || '';
  try {
    if (prep) localStorage.setItem(key, prep);
    else prep = localStorage.getItem(key) || '';
  } catch (_) {}
  if (prep) access.set('prepToken', prep);
  url.searchParams.set('server', GPU_URL_VALUE);
  url.searchParams.set('prep', location.origin + '/prepare');
  url.searchParams.set('device', 'laptop');
  if (!url.searchParams.has('bench')) url.searchParams.set('bench', '0');
  url.hash = access.toString();
  history.replaceState(null, '', url.pathname + url.search + url.hash);
})();
</script><style>#tab-photo{display:none!important}</style>""".replace("GPU_URL_VALUE", json.dumps(GPU_URL))
    page = Path("/app/site/share.html").read_text(encoding="utf-8")
    page = page.replace("<head>", "<head>" + bootstrap, 1)
    page = page.replace("live or from a photo.", "live.")
    page = re.sub(r'(<p class="lede">).*?(</p>)',
                  r'\1Choose a garment or upload your own. Switch on your camera to see yourself wearing it live.\2',
                  page, count=1, flags=re.DOTALL)

    @api.get("/health")
    async def health():
        return {"ok": True, "mode": "catalog-upload-live", "gpu": GPU_URL}

    @api.get("/")
    @api.get("/share.html")
    async def entry():
        return HTMLResponse(page, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    @api.post("/prepare")
    async def prepare(request: Request):
        expected = os.environ.get("MANAGER_ACCESS_TOKEN", "")
        supplied = request.headers.get("x-token", "")
        if not expected or not hmac.compare_digest(supplied, expected):
            return JSONResponse({"ok": False, "error": "Open the complete private try-on link."}, status_code=401)
        picture = bytearray()
        async for chunk in request.stream():
            picture.extend(chunk)
            if len(picture) > 8 * 1024 * 1024:
                return JSONResponse({"ok": False, "error": "That picture is too large (8 MB at most)."}, status_code=413)
        # Reject malformed pictures before any upstream work or API charge.
        data = bytes(picture)
        valid = data.startswith(b"\x89PNG\r\n\x1a\n") or data.startswith(b"\xff\xd8\xff")
        valid = valid or (data.startswith(b"RIFF") and data[8:12] == b"WEBP")
        if not valid:
            return JSONResponse({"ok": False, "error": "Choose a PNG, JPG or WebP garment picture."}, status_code=400)
        now = time.monotonic()
        recent[:] = [stamp for stamp in recent if now - stamp < 60]
        if len(recent) >= 6:
            return JSONResponse({"ok": False, "error": "Please wait a minute before preparing another garment."}, status_code=429)
        recent.append(now)
        try:
            async with preparing, httpx.AsyncClient(timeout=115) as client:
                result = await client.post(PREP_URL, content=data,
                                           headers={"X-Token": os.environ["PREP_ACCESS_TOKEN"]})
            return Response(result.content, status_code=result.status_code, media_type="application/json",
                            headers={"Cache-Control": "no-store"})
        except httpx.HTTPError:
            return JSONResponse({"ok": False, "error": "Garment preparation could not be reached. Please try again."}, status_code=502)

    api.mount("/", StaticFiles(directory="/app/site"), name="site")
    return api
