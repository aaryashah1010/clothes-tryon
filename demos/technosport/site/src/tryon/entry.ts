import {currentGarment,onGarmentChange,deepLinkAvailable} from './livegpu';
import {captureAccess,clearAccessFromAddress} from '../shared/access';
import './skin.css';
const token=captureAccess();
const query=new URLSearchParams(location.search);
clearAccessFromAddress();
const $=(id:string)=>document.getElementById(id)!;
($('srv-url') as HTMLInputElement).value=location.origin;
($('srv-token') as HTMLInputElement).value=token;
$('bench-panel').hidden=query.get('bench')!=='1';
for(const id of ['tab-photo','tab-live','photo-stage','photo-options','btn-fake'])$(id).hidden=true;
const outfit=$('c-outfit').closest('label');if(outfit)(outfit as HTMLElement).hidden=true;
$('privacy-note').textContent='Your camera is processed in memory by the private try-on server. No photos or video are saved unless you choose to record with Test tools.';
$('ov-start').querySelector('p')!.textContent='Stand back so your upper body is visible. Use good light and keep one person in the frame.';
$('ov-start').querySelector('.fine')!.textContent='The first picture can take up to a minute after a cold start. Camera access begins only when you press Start camera.';
$('loading-text').textContent='Starting your try-on...';
$('upload-note').textContent='Choose another quality-checked garment from this collection.';
function productChanged(){const g=currentGarment();if(!g)return;const back=$('back-product') as HTMLAnchorElement;back.href='./#/products/'+g.name.toLowerCase().replace(/[^a-z0-9]+/g,'-')+'/'+encodeURIComponent(g.id);document.title='TechnoSport | '+g.name;const u=new URL(location.href);u.searchParams.set('garment',g.id);history.replaceState(null,'',u.pathname+u.search);}
if(deepLinkAvailable)productChanged();onGarmentChange(productChanged);
if(!deepLinkAvailable){($('btn-start') as HTMLButtonElement).disabled=true;$('ov-start').querySelector('h3')!.textContent='Try-on is not available for this product';$('ov-start').querySelector('p')!.textContent='This product is not in the verified tops collection. Choose a Try on item in the shop.';}
if(!token&&deepLinkAvailable){($('btn-start') as HTMLButtonElement).disabled=true;$('ov-start').querySelector('p')!.textContent='Open the private access link provided by your host, then choose this product again.';}
($('btn-start') as HTMLButtonElement).disabled=!(deepLinkAvailable&&token);
($('btn-start') as HTMLButtonElement).disabled=!(deepLinkAvailable&&token);
const status=$('live-status');
new MutationObserver(()=>{
  if(!$('ov-error').hidden)status.textContent=$('error-text').textContent;
  else if(!$('ov-loading').hidden)status.textContent=$('loading-text').textContent;
  else if(!$('tools').hidden)status.textContent='Live. Move naturally and try another garment.';
  else status.textContent='Ready when you are. Press Start camera.';
}).observe(document.body,{subtree:true,attributes:true,attributeFilter:['hidden']});
document.documentElement.dataset.tryonReady='1';
document.documentElement.dataset.tryonReady='1';
