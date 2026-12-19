"""Synthetic output check on the already approved Runpod H100; no saved camera/person images."""
import argparse,asyncio,base64,json,struct,time,ssl
import certifi
from pathlib import Path
from urllib.parse import parse_qs,urlsplit,urlunsplit,urlencode
from urllib.request import urlopen,Request
import cv2
import numpy as np
import websockets

FIRST_OUTPUT_SECONDS=420

async def check(state_path):
    folder=state_path.parent
    state=json.loads(state_path.read_text())
    if state.get('phase') not in ('warming','active'):raise RuntimeError('Approved run is not warming or active')
    deadline=state['deadline']
    host=state['host'].rstrip('/')
    tls=ssl.create_default_context(cafile=certifi.where())
    token=parse_qs(urlsplit((folder/'PRIVATE_LINK.txt').read_text().strip()).fragment).get('t',[''])[0]
    if not token:raise RuntimeError('Private viewer token missing')
    report={'created_utc_epoch':time.time(),'synthetic_input':True,'camera_images_saved':False,'paid_api_calls':0}
    with urlopen(Request(host+'/health',headers={'User-Agent':'Mozilla/5.0 FyndV2Operator/1.0'}),context=tls,timeout=20) as r:health=json.load(r)
    report['health']=health
    if not health.get('engine_ready') or health.get('engine_error'):raise RuntimeError('H100 engine is not ready')
    with urlopen(Request(host+'/share.html?bench=1',headers={'User-Agent':'Mozilla/5.0 FyndV2Operator/1.0'}),context=tls,timeout=20) as r:html=r.read().decode()
    # Resolve assets as a phone browser does; no requests carry a credential in the URL.
    import re
    from urllib.parse import urljoin
    refs=re.findall(r'(?:src|href)="([^"]+\.(?:js|css))"',html)
    for ref in refs:
        with urlopen(Request(urljoin(host+'/share.html',ref),headers={'User-Agent':'Mozilla/5.0 FyndV2Operator/1.0'}),context=tls,timeout=20) as r:
            if r.status!=200:raise RuntimeError('Website asset unavailable')
    report['website_assets_checked']=len(refs)
    root=Path(__file__).resolve().parent.parent
    build={'bundle':state['bundle']}
    garments=json.loads((root/'site/src/garments.json').read_text())
    if isinstance(garments,dict):garments=garments.get('garments',garments.get('items',[]))
    garment=next(g for g in garments if g.get('category')=='tshirts')
    filename=garment['file']
    candidates=[Path(build['bundle'])/'site/garments'/filename,Path(build['bundle'])/'site'/filename]
    path=next((p for p in candidates if p.is_file()),None)
    if path is None:raise RuntimeError('Catalog smoke-test garment missing')
    b64='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    url=urlsplit(host);secure=url.scheme=='https'
    wsurl=urlunsplit(('wss' if secure else 'ws',url.netloc,url.path.rstrip('/')+'/ws',urlencode({'token':token,'sid':'v2-synthetic-smoke'}),''))
    sent={};outputs=[];stats=[];conditioning=None
    # The first generation on a fresh Pod compiles the model, which takes minutes, not seconds.
    end=min(deadline-30,time.time()+FIRST_OUTPUT_SECONDS)
    async with websockets.connect(wsurl,open_timeout=25,max_size=16*1024*1024,proxy=None,ssl=tls if secure else None,user_agent_header='Mozilla/5.0 FyndV2Operator/1.0') as ws:
        ready=json.loads(await asyncio.wait_for(ws.recv(),20))
        if ready.get('type')!='ready':raise RuntimeError('V2 handshake rejected')
        info=ready.get('info',{})
        if info.get('protocol')!='fynd-v2-frame-1':raise RuntimeError('Unexpected V2 protocol')
        report['gpu_name']=info.get('gpu_name')
        report['profile']=info.get('v2_profile')
        report['server_settings']={k:info.get(k) for k in ['steps','resolution','interpolation_exp','tiny_vae','int8','server_pose','torch']}
        await ws.send(json.dumps({'type':'conditioning','text':'The person is wearing the clothing item from the reference image. Keep the face, pose and background unchanged.','image':b64,'request_id':1}))
        async def send_frames():
            i=0
            while time.time()<end:
                image=np.full((432,768,3),175,np.uint8)
                cv2.circle(image,(384,85),48,(110,150,185),-1)
                cv2.rectangle(image,(278,133),(490,420),(80,80,80),-1)
                cv2.line(image,(278,160),(220+i%12,350),(110,150,185),24)
                cv2.line(image,(490,160),(548-i%12,350),(110,150,185),24)
                stamp=time.perf_counter()*1000
                sent[stamp]=True
                raw=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes()
                await ws.send(struct.pack('<d',stamp)+raw)
                i+=1
                await asyncio.sleep(.15)
        sender=asyncio.create_task(send_frames())
        try:
            while time.time()<end:
                msg=await asyncio.wait_for(ws.recv(),min(120,max(1,end-time.time())))
                if isinstance(msg,str):
                    obj=json.loads(msg)
                    if obj.get('type')=='conditioning_ok':conditioning=obj
                    elif obj.get('type')=='stats':stats.append(obj)
                    elif obj.get('type')=='error':raise RuntimeError('Server reported an inference error')
                    continue
                magic,n,pose=struct.unpack('<4sII',msg[:12])
                if magic!=b'FV2\0' or n>8192 or pose>528:raise RuntimeError('Invalid V2 packet')
                meta=json.loads(msg[12:12+n])
                if not conditioning or meta['epoch']!=conditioning['epoch'] or meta['conditioning_revision']!=conditioning['revision']:raise RuntimeError('Conditioning fence mismatch')
                if meta['source_ts'] not in sent:raise RuntimeError('Source timestamp does not belong to a sent camera frame')
                image=cv2.imdecode(np.frombuffer(msg[12+n+pose:],np.uint8),cv2.IMREAD_COLOR)
                if image is None or image.shape!=(432,768,3):raise RuntimeError('Invalid output dimensions/JPEG')
                outputs.append({'input_seq':meta['input_seq'],'output_seq':meta['output_seq'],'generated_seq':meta['generated_seq'],
                    'pipeline_ms':meta['pipeline_ms'],'interpolation_ms':meta['interpolation_ms'],'output_std':float(image.std())})
                if len(outputs)>=10 and len(stats)>=2:break
        finally:
            sender.cancel()
            try:await sender
            except asyncio.CancelledError:pass
    if not outputs or max(x['output_std'] for x in outputs)<2:raise RuntimeError('No nonblank generated result received')
    report.update(ok=True,outputs=len(outputs),distinct_generations=len(set(x['generated_seq'] for x in outputs)),
        stats=stats[-3:],metadata_examples=outputs[:3],completed_utc_epoch=time.time())
    (folder/'smoke-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'ok':True,'outputs':len(outputs),'distinct_generations':report['distinct_generations'],
        'gpu_name':report.get('gpu_name'),'website_assets_checked':report['website_assets_checked'],
        'settings':report['server_settings'],'camera_images_saved':False}),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--state',type=Path,required=True);args=ap.parse_args()
    try:asyncio.run(check(args.state))
    except BaseException as exc:
        print(json.dumps({'ok':False,'error_type':type(exc).__name__,'message':str(exc).split('?')[0][:240]}),flush=True)
        raise SystemExit(1)
