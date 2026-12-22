import {describe,it,expect} from 'vitest';
import {NET_GUARD} from '../scripts/netGuard.mjs';
function run(){
  const calls:string[]=[];
  const self:any={location:{origin:'http://127.0.0.1:8765',href:'http://127.0.0.1:8765/assets/poseWorker.js'},fetch:(u:any)=>{calls.push(String(u));return Promise.resolve('ok');},navigator:{sendBeacon:()=>true}};
  new Function('self','URL','DOMException','TypeError','Promise',NET_GUARD)(self,URL,DOMException,TypeError,Promise);
  return {self,calls};
}
describe('pose worker network guard',()=>{
  it('blocks the MediaPipe telemetry endpoint and any off-origin fetch',async()=>{
    const {self,calls}=run();
    await expect(self.fetch('https://odml.pa.googleapis.com/v1/log',{method:'POST'})).rejects.toThrow(/blocked/);
    expect(calls).toEqual([]);expect(self.__blockedExternal).toEqual(['https://odml.pa.googleapis.com']);
  });
  it('still allows same-origin and blob requests',async()=>{
    const {self,calls}=run();
    await self.fetch('/mediapipe/vision_wasm_internal.wasm');await self.fetch('blob:http://127.0.0.1:8765/abc');
    expect(calls.length).toBe(2);expect(self.__blockedExternal).toEqual([]);
  });
  it('refuses beacons off-origin',()=>{const {self}=run();expect(self.navigator.sendBeacon('https://example.com/x')).toBe(false);expect(self.__blockedExternal.length).toBe(1);});
});
