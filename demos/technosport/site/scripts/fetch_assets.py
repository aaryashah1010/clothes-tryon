"""Fetch only public brand assets, sequentially at <= 1 request/s. No shop API."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import ssl
import time
import urllib.parse
import urllib.request
import certifi

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / 'public/brand'
CTX = ssl.create_default_context(cafile=certifi.where())
LAST = 0.

def get(url):
    global LAST
    u = urllib.parse.urlparse(url)
    if u.hostname not in ('www.technosport.in', 'technosport.in', 'ik.imagekit.io'):
        raise ValueError('Unapproved public asset host')
    if any(x in u.path.lower().split('/') for x in ('api','cart','checkout','account','orders','search')) or any(k in urllib.parse.parse_qs(u.query) for k in ('filters','sort')):
        raise ValueError('Disallowed store path')
    time.sleep(max(0, 1.1 - (time.monotonic() - LAST)))
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'PrivateClientDemo/1.0 (public image download)'}), context=CTX, timeout=40) as r:
            return r.read()
    finally: LAST = time.monotonic()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gallery', default='11655'); args = ap.parse_args()
    BRAND.mkdir(parents=True, exist_ok=True); cache = ROOT/'.cache'; cache.mkdir(exist_ok=True)
    saved = cache/'public-home.html'
    if not saved.exists(): saved.write_bytes(get('https://www.technosport.in/'))
    text = html.unescape(saved.read_text(encoding='utf-8')).replace('\\u0026','&').replace('\\/','/').replace('\\"','"')
    urls = list(dict.fromkeys(re.findall(r'https://ik\.imagekit\.io/technosport/[^\s"<>\\]+', text)))
    candidates = []
    for url in urls:
        base = url.split('?')[0]
        if any(s in base for s in ('hero_banner/', 'top_collections/', 'top-category/', 'new_launch','new-launch','technosport_logo_primary','woff')):
            candidates.append(base)
    # The known public logo path is part of the build guide.
    candidates.insert(0,'https://ik.imagekit.io/technosport/techno-web-img/icons/technosport_logo_primary.png')
    # Inter is extracted from public CSS, avoiding an external font at runtime.
    css_urls = re.findall(r'(?:href|src)="([^" ]+\.css[^" ]*)"',text)
    for css in css_urls[:3]:
        url=urllib.parse.urljoin('https://www.technosport.in',css)
        cssfile=cache/(hashlib.sha256(url.encode()).hexdigest()[:10]+'.css')
        if not cssfile.exists(): cssfile.write_bytes(get(url))
        body=cssfile.read_text()
        for font in re.findall(r'url\(([^)]+\.woff2)\)',body):
            fu=urllib.parse.urljoin(url,font.strip('"\''))
            target=BRAND/'inter.woff2'
            if not target.exists(): target.write_bytes(get(fu))
            break
        if (BRAND/'inter.woff2').exists(): break
    assets=[]
    for url in dict.fromkeys(candidates):
        name=urllib.parse.unquote(urllib.parse.urlparse(url).path.split('/')[-1]); dest=BRAND/name
        try:
            if not dest.exists(): dest.write_bytes(get(url))
            assets.append({'source':url,'file':'brand/'+name})
        except Exception as e: print('Asset unavailable:',name,type(e).__name__,flush=True)
    products=[json.loads(l) for l in (ROOT.parent/'data/products.jsonl').read_text(encoding='utf-8').splitlines()]
    if args.gallery=='all':
        # Try-on-enabled products first, so a partial run still helps the products that matter most.
        enabled={g['id'] for g in json.loads((ROOT/'public/catalog/garments.json').read_text(encoding='utf-8')) if g['tier']=='pass' or g.get('verified')}
        wanted=sorted((p for p in products if p['breadcrumb'][1].lower() in ('men','women')),key=lambda p:p['id'] not in enabled)
    else: wanted=[p for p in products if p['id'] in args.gallery.split(',')]
    failed=0
    for p in wanted:
        folder=BRAND/'gallery'/p['id'];folder.mkdir(parents=True,exist_ok=True)
        for i,url in enumerate(p['images']):
            dest=folder/f'{i}.jpg'
            if dest.exists(): continue
            try: dest.write_bytes(get(url.split('?')[0]+'?tr=w-900,f-jpg,q-85'))
            except Exception as e:
                failed+=1;print('Gallery image unavailable:',p['id'],i,type(e).__name__,flush=True)
                if failed>200: raise SystemExit('Too many gallery failures; stopping politely')
        print('gallery done',p['id'],flush=True)
    (BRAND/'assets.json').write_text(json.dumps(assets,indent=2))
    print('Saved',len(assets),'public brand assets; all requests sequential. Gallery:',args.gallery,flush=True)

if __name__=='__main__': main()
