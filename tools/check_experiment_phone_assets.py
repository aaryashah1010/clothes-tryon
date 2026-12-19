"""Check the current experiment phone document and static assets; never opens a GPU socket."""
import concurrent.futures
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import ssl
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen

import certifi

ROOT = Path(__file__).resolve().parents[1]


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.base = None
        self.assets = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "base":
            self.base = a.get("href")
        if tag == "script" and a.get("src"):
            self.assets.append(a["src"])
        if tag == "link" and a.get("rel") in ("stylesheet", "modulepreload"):
            self.assets.append(a["href"])


def main():
    state = json.loads((ROOT / "benchmarks/full-lower-gpu-gamingsamarth-current.json").read_text())
    entry = state["phone_private_link"]
    origin = state["phone_entry_origin"].rstrip("/")
    tls = ssl.create_default_context(cafile=certifi.where())

    def read(url, method="GET"):
        with urlopen(Request(url, method=method), context=tls, timeout=25) as response:
            body = response.read() if method == "GET" else b""
            return response.status, response.headers.get_content_type(), body

    status, _, html = read(entry)
    assert status == 200
    parser = Assets()
    parser.feed(html.decode())
    assert parser.base == "/", "Private path must use root document base"
    assert parser.assets, "No application assets found"
    base = urljoin(entry, parser.base)
    urls = [(urljoin(base, asset), "GET") for asset in parser.assets]
    fixtures = json.loads((ROOT / "site/src/garments.json").read_text())
    urls.extend((urljoin(base, next(g["file"] for g in fixtures if g["gender"] == gender)), "HEAD")
                for gender in ("men", "women"))
    for prefix in ("", "open/"):
        urls.extend((origin + "/" + prefix + asset, "HEAD") for asset in (
            "models/pose_landmarker_lite.task", "mediapipe/wasm/vision_wasm_internal.wasm"))
    checks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(read, url, method): (url, method) for url, method in urls}
        bundles = []
        for future in concurrent.futures.as_completed(futures):
            url, method = futures[future]
            try:
                code, content_type, body = future.result()
            except Exception as error:
                checks.append({"path": urlsplit(url).path, "status": getattr(error, "code", None),
                               "error_class": type(error).__name__})
                continue
            assert code == 200
            if url.endswith(".js"):
                assert "javascript" in content_type
                bundles.append((url, body.decode()))
            elif url.endswith(".css"):
                assert content_type == "text/css"
            checks.append({"path": urlsplit(url).path, "status": code, "type": content_type})
    worker_urls = set()
    for url, bundle in bundles:
        for asset in re.findall(r'[\"\x27]([^\"\x27]*(?:encodeWorker|poseWorker)[^\"\x27]*\.js)[\"\x27]', bundle):
            worker_urls.add(urljoin(url, asset))
    for url in worker_urls:
        code, content_type, _ = read(url)
        assert code == 200 and "javascript" in content_type
        checks.append({"path": urlsplit(url).path, "status": code, "type": content_type})
    report = {"entry_status": status, "root_base": parser.base, "assets": checks,
              "gpu_socket_opened": False, "phone_camera_verified": False}
    destination = Path(state["snapshot"]).parent / "phone-entry-assets-checks.json"
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert all(item["status"] == 200 for item in checks), "At least one static asset failed"


if __name__ == "__main__":
    main()
