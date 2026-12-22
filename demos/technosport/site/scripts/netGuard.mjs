// Prepended to the pose Web Worker chunk at build time (see vite.config.mjs).
// The forked V2 worker bundles MediaPipe, whose logger POSTs usage telemetry to
// odml.pa.googleapis.com. A private demo must not send anything off-origin, so
// every network primitive in the worker refuses non-same-origin URLs.
export const NET_GUARD = `;(()=>{const g=self,o=g.location&&g.location.origin,blocked=[];g.__blockedExternal=blocked;
const ok=u=>{try{const x=new URL(String(u&&u.url||u),g.location.href);return x.protocol==='blob:'||x.protocol==='data:'||x.origin===o;}catch{return false;}};
const deny=u=>{try{blocked.push(new URL(String(u&&u.url||u),g.location.href).origin);}catch{blocked.push('invalid');}};
if(g.fetch){const f=g.fetch.bind(g);g.fetch=(u,i)=>ok(u)?f(u,i):(deny(u),Promise.reject(new TypeError('External network blocked in private demo')));}
if(g.XMLHttpRequest){const op=g.XMLHttpRequest.prototype.open;g.XMLHttpRequest.prototype.open=function(m,u,...r){if(!ok(u)){deny(u);throw new DOMException('External network blocked in private demo','NetworkError');}return op.call(this,m,u,...r);};}
if(g.navigator&&g.navigator.sendBeacon){g.navigator.sendBeacon=u=>{if(!ok(u)){deny(u);return false;}return false;};}
if(g.WebSocket){const W=g.WebSocket;g.WebSocket=function(u,p){if(!ok(String(u).replace(/^ws/,'http'))){deny(u);throw new DOMException('External network blocked in private demo','SecurityError');}return new W(u,p);};g.WebSocket.prototype=W.prototype;}
if(g.importScripts){const im=g.importScripts.bind(g);g.importScripts=(...u)=>{u.forEach(x=>{if(!ok(x)){deny(x);throw new DOMException('External network blocked in private demo','NetworkError');}});return im(...u);};}
})();
`;
