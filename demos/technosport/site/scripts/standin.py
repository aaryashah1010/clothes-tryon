"""Loopback-only V2 server/engine with explicit CPU model doubles; no cloud SDK.

The model echoes camera frames with a CPU label, not realistic clothing.
The unmodified V2 server is imported read-only. A separate process doing GPU
garment generation is never inspected, controlled, or imported.
"""
import argparse
from contextlib import ExitStack
import importlib
import json
import logging
from pathlib import Path
import secrets
import sys
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import uvicorn
from fastapi.responses import RedirectResponse

ROOT=Path(__file__).resolve().parents[1]
V2=ROOT.parents[2]/'versions/v2_h100/b200_match'

def run(port=8765):
    sys.path[:0]=[str(V2/'tests'),str(V2)]
    importlib.import_module('fakes').install_gpu_stubs()
    sys.modules['fluxrt.utils'].crop_maximal_rectangle=lambda image,h,w:cv2.resize(image,(w,h))
    engine=importlib.import_module('engine');server=importlib.import_module('server_h100')
    server.TOKEN=secrets.token_urlsafe(32) # memory only, enters browser through local redirect
    server.SysStats=lambda:SimpleNamespace(values={},gpu_name='CPU stand-in, no GPU')
    server.OutputPose=lambda _:SimpleNamespace(ms=0,detect=lambda _:b'',lm=SimpleNamespace(close=lambda:None))
    original_stop=engine.StreamProcessor.stop; original_run=uvicorn.Server.run
    cv2.setNumThreads(1)
    evidence={'cpu_only':True,'conditioning_requests':0,'reference_width':0,'reference_height':0,'shutdown':False}
    holder={}
    def start(sp):
        holder['processor']=sp;model=sp.model_inference_subprocess
        def generate(rgb):
            out=rgb.copy();cv2.putText(out,'CPU STAND-IN - NOT REAL TRY-ON',(20,45),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,150,20),2);return out
        model.process_frame_with_pipeline=generate
        def interpolate(current):
            model.previous_frame=current.copy();return np.repeat(current[None,...,::-1],4,axis=0)
        model.interpolate_frames=interpolate
        sp.threads=[Thread(target=model.process_main,daemon=True),Thread(target=engine.schedule,args=(sp.config,sp.output_batch_shared_tensor.name,sp.output_shared_tensor.name,sp.state),daemon=True)]
        for t in sp.threads:t.start()
    def stop(sp):
        sp.model_inference_subprocess.test_release.set();sp.state.stop.set()
        for t in sp.threads:t.join(10)
        original_stop(sp);sp.model_inference_subprocess.command_queue.close();sp.model_inference_subprocess.command_queue.join_thread();evidence['shutdown']=True
    original_conditioning=engine.StreamProcessor.set_conditioning
    def conditioning(sp,image,prompt):
        evidence.update(conditioning_requests=evidence['conditioning_requests']+1,reference_width=int(image.shape[1]),reference_height=int(image.shape[0]),prompt_received=bool(prompt))
        return original_conditioning(sp,image,prompt)
    def serve(http,sockets=None):
        for s in sockets or []:s.close()
        http.config.host='127.0.0.1';http.config.access_log=False;http.config.log_level='critical'
        for n in ('uvicorn','uvicorn.access','uvicorn.error'):logging.getLogger(n).disabled=True
        app=http.config.app
        # Insert before the catch-all StaticFiles mount.
        from starlette.routing import Route
        async def entry(request):return RedirectResponse('/#t='+server.TOKEN,headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer'})
        async def metrics(request):
            from starlette.responses import JSONResponse
            return JSONResponse({**evidence,**holder['processor'].counters()},headers={'Cache-Control':'no-store'})
        async def shutdown(request):
            from starlette.responses import JSONResponse
            http.should_exit=True;return JSONResponse({'stopping':True})
        app.router.routes[0:0]=[Route('/__local_entry',entry),Route('/__metrics',metrics),Route('/__stop',shutdown,methods=['POST'])]
        print(f'CPU demo only: http://127.0.0.1:{port}/__local_entry',flush=True)
        return original_run(http)
    cache=ROOT/'.cache/cpu-server';(cache/'configs').mkdir(parents=True,exist_ok=True)
    (cache/'configs/config_with_reference.json').write_text('{"resolution":{}}')
    server.FLUXRT_DIR=str(cache)
    sys.argv=['server_h100.py','--port',str(port),'--site',str(ROOT/'dist'),'--pose-mode','on_demand','--fade-default','0']
    with ExitStack() as st:
        st.enter_context(patch('tempfile.gettempdir',return_value=str(cache)))
        st.enter_context(patch('stability.GarmentStabilizer'))
        st.enter_context(patch.object(engine.StreamProcessor,'start',start))
        st.enter_context(patch.object(engine.StreamProcessor,'stop',stop))
        st.enter_context(patch.object(engine.StreamProcessor,'set_conditioning',conditioning))
        st.enter_context(patch.object(uvicorn.Server,'run',serve))
        server.main()
    print('CPU stand-in stopped and shared memory released.',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8765);run(ap.parse_args().port)
