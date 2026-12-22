"""One Chrome tab, sequential CPU checks and eight screenshots. No live camera."""
import base64
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request
from websockets.sync.client import connect

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'evidence';EVIDENCE.mkdir(exist_ok=True)
BASE='http://127.0.0.1:8765'

class Browser:
    def __init__(self,socket):self.socket=socket;self.id=0;self.remote=[];self.errors=[];self.workers=0
    def call(self,method,params=None):
        self.id+=1;ident=self.id;self.socket.send(json.dumps({'id':ident,'method':method,'params':params or {}}))
        while True:
            r=json.loads(self.socket.recv(timeout=45))
            if r.get('method')=='Network.requestWillBeSent':
                url=r['params']['request']['url']
                if url.startswith('http') and not url.startswith(BASE):self.remote.append(url.split('?')[0])
            if r.get('method')=='Target.attachedToTarget' and 'worker' in r['params']['targetInfo'].get('type',''):
                # Workers (the MediaPipe pose worker) have their own network stack: watch them too, then let them run.
                sid=r['params']['sessionId'];self.workers+=1
                for method in ('Network.enable','Runtime.runIfWaitingForDebugger'):
                    self.id+=1;self.socket.send(json.dumps({'id':self.id,'method':method,'params':{},'sessionId':sid}))
            if r.get('method')=='Runtime.exceptionThrown':self.errors.append('Browser runtime exception')
            if r.get('id')==ident:
                if 'error'in r:raise RuntimeError('Chrome command failed: '+method)
                return r.get('result',{})
    def js(self,text):
        r=self.call('Runtime.evaluate',{'expression':text,'awaitPromise':True,'returnByValue':True})
        if r.get('exceptionDetails'):raise RuntimeError('Browser evaluation failed (details withheld to protect runtime access)')
        return r.get('result',{}).get('value')
    def wait(self,text,seconds=35):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            # A poll can land while a navigation swaps the document; treat an evaluation error as "not yet".
            try:
                if self.js(text):return
            except RuntimeError as error:
                if 'evaluation failed' not in str(error):raise
            time.sleep(.3)
        raise AssertionError('Browser condition timed out: '+text[:90])
    def go(self,path):self.call('Page.navigate',{'url':BASE+path});time.sleep(.5)
    def screenshot(self,name,width,height):
        print('Capturing '+name,flush=True)
        self.call('Emulation.setDeviceMetricsOverride',{'width':width,'height':height,'deviceScaleFactor':1,'mobile':False})
        self.js('document.fonts.ready');time.sleep(.6)
        self.js('document.documentElement.style.scrollBehavior="auto";window.scrollTo(0,0)');time.sleep(.5)
        # A horizontal carousel deliberately leaves offscreen lazy images
        # unloaded. Only images intersecting this screenshot must be ready.
        self.wait('Array.from(document.images).filter(i=>{const r=i.getBoundingClientRect();return i.loading!=="lazy"||(r.top<innerHeight&&r.bottom>0&&r.left<innerWidth&&r.right>0);}).every(i=>i.complete)')
        data=self.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})['data'];(EVIDENCE/(name+'.png')).write_bytes(base64.b64decode(data))
        overflow=self.js('document.documentElement.scrollWidth>innerWidth+1')
        broken=self.js('Array.from(document.images).filter(i=>i.complete&&i.naturalWidth===0&&!!i.getAttribute("src")).length')
        assert not overflow,(name,'horizontal overflow')
        assert not broken,(name,'broken images',broken)

def get(path):
    with urllib.request.urlopen(BASE+path,timeout=10) as r:return json.load(r)

def main():
    profile=ROOT/'.cache'/('chrome-'+secrets.token_hex(5));profile.mkdir(parents=True)
    log=open(EVIDENCE/'cpu-server.log','w',encoding='utf8')
    env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
    server=subprocess.Popen([sys.executable,'-B','scripts/standin.py'],cwd=ROOT,stdout=log,stderr=log,env=env)
    chrome=None;b=None;result={'cpu_only':True,'screenshots':[],'claims':'functional protocol and layout only; no FLUX quality or GPU performance claim'}
    try:
        end=time.monotonic()+45
        while time.monotonic()<end:
            if server.poll() is not None:raise RuntimeError('CPU server exited; see private local log')
            try:get('/health');break
            except Exception:time.sleep(.4)
        else:raise RuntimeError('CPU server did not become ready')
        chrome=subprocess.Popen([r'C:\Program Files\Google\Chrome\Application\chrome.exe','--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--disable-extensions','--disable-background-networking','--disable-sync','--disable-default-apps','--no-proxy-server','--remote-debugging-port=0','--remote-allow-origins=http://localhost','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','--autoplay-policy=no-user-gesture-required','--user-data-dir='+str(profile),'about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        end=time.monotonic()+20
        while not (profile/'DevToolsActivePort').exists() and time.monotonic()<end:time.sleep(.2)
        debugport=(profile/'DevToolsActivePort').read_text().splitlines()[0]
        with urllib.request.urlopen('http://127.0.0.1:'+debugport+'/json') as r:tab=json.load(r)[0]
        with connect(tab['webSocketDebuggerUrl'],origin='http://localhost',max_size=None) as socket:
            b=Browser(socket);b.call('Page.enable');b.call('Runtime.enable');b.call('Network.enable');b.call('Target.setAutoAttach',{'autoAttach':True,'waitForDebuggerOnStart':True,'flatten':True})
            b.call('Page.addScriptToEvaluateOnNewDocument',{'source':'''window.__wire={binary:0,conditioning:0,ack:0,jpeg_decoded:0};const bitmap=window.createImageBitmap.bind(window);window.createImageBitmap=async(source,...args)=>{const result=await bitmap(source,...args);if(source instanceof Blob&&source.type==="image/jpeg")window.__wire.jpeg_decoded++;return result;};const Original=WebSocket;window.WebSocket=class extends Original{constructor(...args){super(...args);this.addEventListener('message',e=>{if(typeof e.data!=='string')window.__wire.binary++;else{try{if(JSON.parse(e.data).type==='conditioning_ok')window.__wire.ack++;}catch{}}});}send(data){if(typeof data==='string'){try{if(JSON.parse(data).type==='conditioning')window.__wire.conditioning++;}catch{}}super.send(data);}};'''})
            b.go('/__local_entry');b.wait('!!document.querySelector(".hero")');b.wait('!location.hash.startsWith("#t=")')
            for width,height,label in [(1440,2400,'desktop'),(390,1200,'mobile')]:
                b.go('/#/');b.wait('!!document.querySelector(".hero")');b.screenshot('home-'+label,width,height)
                b.go('/#/shop/men/t-shirts');b.wait('document.querySelectorAll(".product-card").length===30');b.screenshot('listing-'+label,width,2200 if width==1440 else height)
                b.go('/#/products/men-slim-fit-round-neck-tshirt-technocool-plus-white/11655');b.wait('!!document.querySelector(".pdp-image")');b.screenshot('product-'+label,width,1700 if width==1440 else 1800)
                result['screenshots']+=['home-'+label+'.png','listing-'+label+'.png','product-'+label+'.png']
            # Use actual catalogue gating rather than a fixed favourable fixture.
            manifests=get('/catalog/garments.json');enabled=[g for g in manifests if g['tier']=='pass' or g['tier']=='review' and g['verified']]
            assert enabled,'No eligible pilot garments; visual review needed before browser test'
            catalogue={p['id']:p for p in get('/catalog/products.json')}
            b.go('/#/shop/men/t-shirts');b.wait('!!document.querySelector(".filter-pill")')
            b.js('document.querySelector(".filter-pill").click();document.querySelector("select[name=color]").value="White";document.getElementById("filter-form").requestSubmit()')
            b.wait('!document.querySelector("#filters-dialog[open]")')
            filtered=b.js('Array.from(document.querySelectorAll(".product-card")).map(p=>p.dataset.product)');assert filtered and all(catalogue[i]['color']=='White' for i in filtered)
            b.js('document.getElementById("sort").value="low";document.getElementById("sort").dispatchEvent(new Event("change",{bubbles:true}))')
            sorted_ids=b.js('Array.from(document.querySelectorAll(".product-card")).map(p=>p.dataset.product)');prices=[catalogue[i]['price'] for i in sorted_ids];assert prices==sorted(prices)
            b.go('/#/shop/men/trackpants');b.wait('!!document.querySelector(".product-card")');assert b.js('document.querySelectorAll("[data-try]").length===0')
            b.go('/#/shop/women/t-shirts');b.wait('!!document.querySelector(".product-card")');female=b.js('Array.from(document.querySelectorAll(".product-card")).map(p=>p.dataset.product)');assert all(catalogue[i]['gender']=='women' for i in female)
            b.js('document.querySelector("#search-form input").value="women";document.getElementById("search-form").requestSubmit()');b.wait('location.hash.includes("/shop/all")&&!!document.querySelector(".product-card")')
            search_ids=b.js('Array.from(document.querySelectorAll(".product-card")).map(p=>p.dataset.product)');assert search_ids and all(catalogue[i]['gender']=='women' for i in search_ids)
            b.js('document.querySelector(".header .hamburger").click()');assert b.js('!!document.getElementById("mobile-menu")');b.js('document.querySelector("#mobile-menu button").click()');assert b.js('!document.getElementById("mobile-menu")')
            result['storefront_controls']={'colour_filter':True,'price_sort':True,'women_listing':True,'cross_catalogue_search':True,'bottoms_have_no_tryon':True,'mobile_menu':True}
            pid=enabled[0]['id'];b.go('/#/products/product/'+pid);b.wait('!!document.querySelector(".try-primary")')
            b.js('document.querySelector("[data-add]").click()');assert b.js('Object.keys(JSON.parse(localStorage.getItem("ts-bag"))).length>0')
            b.js('document.querySelector("[data-wish]").click()');assert b.js('JSON.parse(localStorage.getItem("ts-wishlist")).length>0')
            result['storefront_controls'].update(demo_bag=True,wishlist=True)
            b.js('document.querySelector(".try-primary").click()');b.wait('document.documentElement.dataset.tryonReady==="1"')
            assert b.js('!document.getElementById("btn-start").disabled'),'runtime access lost during shop -> try-on navigation'
            assert b.js('(()=>{const t=sessionStorage.getItem("technosport-viewer-session");return !!t&&!Object.values(localStorage).some(v=>v.includes(t))&&!location.href.includes(t);})()')
            b.screenshot('tryon-desktop',1440,1000);b.screenshot('tryon-mobile',390,844);result['screenshots']+=['tryon-desktop.png','tryon-mobile.png']
            b.js('document.getElementById("btn-start").click()');b.wait('window.__wire.binary>=4&&window.__wire.conditioning>=1&&window.__wire.ack>=1&&window.__wire.jpeg_decoded>=1',60)
            result['websocket']=b.js('window.__wire');result['token_navigation_passed']=True
            metrics=get('/__metrics');assert metrics['conditioning_requests']>=1 and metrics['reference_width']==512 and metrics['reference_height']==512
            result['reference']={k:metrics[k] for k in ('conditioning_requests','reference_width','reference_height','prompt_received','generated_total')}
            b.js('document.getElementById("btn-stop").click()');time.sleep(.6)
            # Exercise wrong access and camera denial through the real page.
            b.js('sessionStorage.setItem("technosport-viewer-session",crypto.randomUUID())');b.go('/tryon.html?garment='+pid);b.wait('document.documentElement.dataset.tryonReady==="1"');b.js('document.getElementById("btn-start").click()');b.wait('!document.getElementById("ov-error").hidden',45)
            result['wrong_access_error']=b.js('/token|access/i.test(document.getElementById("error-text").textContent)');assert result['wrong_access_error']
            b.go('/__local_entry');b.wait('!!document.querySelector(".hero")');b.go('/tryon.html?garment='+pid);b.wait('document.documentElement.dataset.tryonReady==="1"');b.js('navigator.mediaDevices.getUserMedia=()=>Promise.reject(new DOMException("Denied","NotAllowedError"));document.getElementById("btn-start").click()');b.wait('!document.getElementById("ov-error").hidden')
            result['camera_denial_error']=b.js('/camera|permission|blocked/i.test(document.getElementById("error-text").textContent)');assert result['camera_denial_error']
            b.go('/tryon.html?garment=not-eligible');b.wait('document.documentElement.dataset.tryonReady==="1"');result['ineligible_deep_link_blocked']=b.js('document.getElementById("btn-start").disabled&&new URLSearchParams(location.search).get("garment")==="not-eligible"');assert result['ineligible_deep_link_blocked']
            result['workers_observed']=b.workers;result['external_requests']=list(set(b.remote));assert b.workers>=1,'pose worker was not observed';assert not b.remote,'unexpected external image/font/script request'
            result['runtime_errors']=b.errors;assert not b.errors
            result['status']='passed'
    except Exception as error:
        result['status']='failed';result['failure_type']=type(error).__name__
        if b:
            try:
                result['safe_page_text']=b.js('(()=>{let s=document.body?.innerText??"";const t=sessionStorage.getItem("technosport-viewer-session");return (t?s.split(t).join("[hidden]"):s).slice(0,1500);})()')
            except Exception:pass
        raise
    finally:
        try:urllib.request.urlopen(urllib.request.Request(BASE+'/__stop',method='POST'),timeout=5).close()
        except Exception:pass
        if chrome:
            # Kill only this disposable profile, including orphaned Chrome
            # children. Never allow browser cleanup to skip server cleanup.
            try:
                import psutil
                for proc in psutil.process_iter(['name','cmdline']):
                    try:
                        if proc.info['name']=='chrome.exe' and any(str(profile) in str(a) for a in (proc.info['cmdline'] or [])):
                            for child in proc.children(recursive=True):
                                try:child.kill()
                                except psutil.Error:pass
                            proc.kill()
                    except psutil.Error:pass
                try:chrome.wait(timeout=8)
                except subprocess.TimeoutExpired:pass
            except Exception:pass
        try:server.wait(timeout=20)
        except subprocess.TimeoutExpired:server.terminate();server.wait(timeout=10)
        log.close();result['cpu_server_stopped']=server.poll() is not None;result['cpu_server_exit_code']=server.returncode
        (EVIDENCE/'browser-results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        if profile.resolve().is_relative_to((ROOT/'.cache').resolve()):
            try:shutil.rmtree(profile)
            except OSError:pass
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
