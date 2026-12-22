"""Read private catalogue inputs; write only inside this site. CPU, repeatable."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT.parent/'data'

def ensure_tracker_assets():
    repo=ROOT.parents[2]
    build=json.loads((repo/'versions/v2_h100/b200_match/BUILD.json').read_text())
    bundle=Path(build['bundle'])/'site'
    copied=[]
    for name in ('mediapipe','models'):
        source=next((p for p in (repo/'site/public'/name,bundle/name) if p.is_dir()),None)
        if source is None:raise FileNotFoundError('Existing local tracker assets missing: '+name)
        for p in source.rglob('*'):
            if not p.is_file() or (name=='models' and p.name!='pose_landmarker_lite.task'):continue
            dest=ROOT/'public'/name/p.relative_to(source)
            if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest);copied.append(dest.name)
    return copied

def cutout(path, target):
    # Pale garments on pale studio backdrops need a tighter background threshold than the default.
    for threshold in (14,9,6):
        try: return _cutout(path,target,threshold)
        except ValueError: last=sys.exc_info()[1]
    raise last

def _cutout(path, target, threshold):
    im=Image.open(path).convert('RGB'); im.thumbnail((1024,1024))
    a=np.asarray(im); lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB).astype(float)
    border=np.concatenate([lab[:6].reshape(-1,3),lab[-6:].reshape(-1,3),lab[:,:6].reshape(-1,3),lab[:,-6:].reshape(-1,3)])
    close=np.linalg.norm(lab-np.median(border,axis=0),axis=2)<threshold
    labels,_=ndi.label(close)
    connected=np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]]));connected=connected[connected!=0]
    fg=~np.isin(labels,connected); fg=ndi.binary_opening(fg,iterations=1)
    ls,n=ndi.label(fg)
    if n: fg=ls==(1+int(np.argmax(ndi.sum(fg,ls,range(1,n+1)))))
    ys,xs=np.where(fg)
    if not len(xs) or fg.mean()<.06: raise ValueError('No usable connected garment')
    if threshold<14:
        # Tight thresholds on pale backdrops can leak into the background: accept only compact, garment-shaped masks.
        hull=cv2.convexHull(np.column_stack([xs,ys]).astype(np.int32));solidity=fg.sum()/max(1.0,cv2.contourArea(hull))
        if solidity<.82 or xs.min()<=1 or xs.max()>=fg.shape[1]-2 or ys.min()<=1 or ys.max()>=fg.shape[0]-2: raise ValueError('Cut-out leaks into the background')
    y0,y1=max(0,ys.min()-16),min(a.shape[0],ys.max()+17)
    x0,x1=max(0,xs.min()-16),min(a.shape[1],xs.max()+17)
    alpha=np.clip((ndi.gaussian_filter(fg.astype(float),.8)-.15)/.7,0,1)
    out=Image.fromarray(np.dstack([a,(alpha*255).astype('uint8')])[y0:y1,x0:x1]);out.save(target)
    mask=np.asarray(out)[:,:,3]>128; h,w=mask.shape
    widths=np.array([np.ptp(np.where(r)[0])+1 if r.any() else 0 for r in mask])
    sy=min(h-1,int(np.argmax(widths>=.62*widths.max()))+int(.025*h)); row=np.where(mask[sy])[0]
    colour=np.median(np.asarray(out)[:,:,:3][mask],axis=0).astype(int)
    return dict(width=w,height=h,shoulderY=round(sy/h,4),shoulderLeft=round(row.min()/w,4),shoulderRight=round(row.max()/w,4),swatch='#%02x%02x%02x'%tuple(colour),sleeveL=None,sleeveR=None)

def main():
    ensure_tracker_assets()
    brand=ROOT/'public/brand';brand.mkdir(parents=True,exist_ok=True)
    for name in ('cards','products','gallery'): (brand/name).mkdir(exist_ok=True)
    out=ROOT/'public/catalog';out.mkdir(exist_ok=True);(ROOT/'public/garments').mkdir(exist_ok=True)
    products=[]
    for line in (DATA/'products.jsonl').read_text(encoding='utf-8').splitlines():
        p=json.loads(line)
        if len(p.get('breadcrumb',[]))<3 or p['breadcrumb'][1].lower() not in ('men','women'):continue
        pid=str(p['id']); source=DATA/'images'/f'{pid}.jpg'
        if not source.exists(): raise FileNotFoundError('Missing local product photo '+pid)
        for folder,width in [('cards',400),('products',900)]:
            dest=brand/folder/f'{pid}.jpg'
            if not dest.exists() or dest.stat().st_mtime<source.stat().st_mtime:
                with Image.open(source) as im:
                    im=im.convert('RGB');im.thumbnail((width,1600));im.save(dest,quality=87,optimize=True)
        gallery=sorted((brand/'gallery'/pid).glob('*.jpg'))
        p.update(id=pid,gender=p['breadcrumb'][1].lower(),categoryLabel=p['breadcrumb'][2],image=f'brand/cards/{pid}.jpg',photos=[f'brand/gallery/{pid}/{g.name}' for g in gallery] or [f'brand/products/{pid}.jpg'])
        p.pop('images',None);products.append(p)
    selection_path=DATA/'selection.json';selection={};mode='selection.json'
    if selection_path.exists(): selection=json.loads(selection_path.read_text(encoding='utf-8'))
    else:
        mode='pilot CPU scoring; full selection not yet available'
        spec=importlib.util.spec_from_file_location('private_selector',ROOT.parent/'select_flat.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        for p in products:
            path=DATA/'flat_flux'/f"{p['id']}.png"
            if not path.exists():continue
            overlap,delta=mod.score(mod.candidate_pixels(path),mod.photo_pixels(DATA/'images'/f"{p['id']}.jpg",'top'))
            tier='reject' if delta>mod.REJECT_DE else 'review' if overlap<mod.HIST_OK or delta>mod.DELTA_E_OK or mod.ZIP_WORDS.search(p['name']) else 'pass'
            selection[p['id']]={'tier':tier,'best':{'file':path.name},'pilot':True,'overlap':round(overlap,3),'delta_e':round(delta,2)}
    excluded_path=ROOT/'excluded_ids.json';manual_exclude=json.loads(excluded_path.read_text(encoding='utf-8')) if excluded_path.exists() else {}
    candidates={};thumbs=[]; rejected=[]
    for p in products:
        pid=p['id'];s=selection.get(pid)
        if not s or s.get('tier')=='reject' or pid in manual_exclude:continue
        if s.get('pilot'): source=DATA/'flat_flux'/f'{pid}.png'
        else:
            best=s.get('best',{});filename=best.get('file','') if isinstance(best,dict) else str(best)
            if filename and Path(filename).name!=filename:rejected.append(pid);continue
            source=DATA/'flat_best'/f'{pid}.jpg'
            if not source.exists(): source=DATA/'flat_flux2'/filename
        if not source.is_file():continue
        try:
            dest=ROOT/'public/garments'/f'{pid}.png';meta=cutout(source,dest)
            candidates[pid]={**meta,'tier':s['tier'],'file':f'garments/{pid}.png','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'pilot':bool(s.get('pilot'))}
            if p['categoryLabel'] in ('T-Shirts','Jackets','Sweatshirts','Shirts','Tank Tops'):
                tile=Image.new('RGB',(210,250),'#eeeeee');im=Image.open(dest);im.thumbnail((190,205));tile.paste(im,((210-im.width)//2,4),im);ImageDraw.Draw(tile).text((6,216),f"{pid} / {s['tier']}",fill='black');thumbs.append(tile)
        except (ValueError,OSError) as e: rejected.append(pid)
    for stale in (ROOT/'public/garments').glob('*.png'):
        if stale.stem not in candidates: stale.unlink()
    if thumbs:
        sheet=Image.new('RGB',(210*5,250*((len(thumbs)+4)//5)),'white')
        for i,tile in enumerate(thumbs):sheet.paste(tile,((i%5)*210,(i//5)*250))
        (ROOT/'evidence').mkdir(exist_ok=True);sheet.save(ROOT/'evidence/cutouts.jpg')
    (out/'products.json').write_text(json.dumps(products,ensure_ascii=False),encoding='utf-8')
    (out/'candidates.json').write_text(json.dumps(candidates),encoding='utf-8')
    indexes={}
    for p in products:
        key=p['gender']+'/'+re.sub(r'[^a-z0-9]+','-',p['categoryLabel'].lower()).strip('-');indexes.setdefault(key,[]).append(p['id'])
    (out/'indexes.json').write_text(json.dumps(indexes),encoding='utf-8')
    report=dict(products=len(products),source=mode,flat_candidates=len(candidates),cutout_failures=rejected,flat_files_seen=len(list((DATA/'flat_flux2').glob('*.jpg'))))
    (out/'data-status.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report))

if __name__=='__main__':main()
