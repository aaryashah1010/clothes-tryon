import { describe, it, expect } from 'vitest';
import { V2Metrics, defaultPolicy, displayPolicy } from '../src/v2Metrics';
// Local fixture, independent from the protocol test file.
const frame = (overrides: Record<string, number> = {}) => ({source_ts:100,previous_source_ts:80,
  source_oldest_ts:100,previous_source_oldest_ts:80,input_seq:2,previous_input_seq:1,
  epoch:1,conditioning_revision:1,generated_seq:2,output_seq:4,interpolation_index:1,
  interpolation_count:2,pipeline_ms:5,interpolation_ms:1,stability_ms:0,stability_applied:0,...overrides});
const report=(m:V2Metrics)=>m.report(defaultPolicy,{generated_fps:6.5,out_fps:20,generated_fps_method:'direct-counter'});
describe('V2 source latency and display metrics',()=>{
  it('counts first draw once, separately from generated and delivered FPS',()=>{
    const m=new V2Metrics();m.display(frame(),150,false);m.display(frame(),190,false);
    const r=report(m);expect(r.summary.original_capture_to_first_draw_ms).toEqual({samples:1,p50:50,p95:50});
    expect(r.generated_fps).toBe(6.5);expect(r.delivered_fps).toBe(20);
  });
  it('reports interpolation as a source-age range',()=>{
    const m=new V2Metrics();m.display(frame({interpolation_index:0}),150,false);
    const r=report(m);expect(r.summary.original_capture_to_first_draw_ms.samples).toBe(0);
    expect(r.summary.interpolated_source_age_min_ms.p50).toBe(50);
    expect(r.summary.interpolated_source_age_max_ms.p50).toBe(70);
  });
  it('does not label blended or temporal-history results as exact original latency',()=>{
    const m=new V2Metrics();m.display(frame(),150,true);
    m.display(frame({output_seq:5,stability_applied:1,source_oldest_ts:80}),160,false);
    expect(report(m).summary.original_capture_to_first_draw_ms.samples).toBe(0);
  });
  it('does not poison dedup when a future timestamp is rejected',()=>{
    const m=new V2Metrics();m.display(frame(),50,false);m.display(frame(),150,false);
    expect(report(m).samples).toHaveLength(1);
  });
  it.each([{source_ts:NaN},{source_oldest_ts:NaN},{source_oldest_ts:101},{source_ts:0}])('ignores invalid source times %j',fields=>{
    const m=new V2Metrics();m.display(frame(fields),150,false);expect(report(m).samples).toHaveLength(0);
  });
  it('measures holds beginning at monotonic zero',()=>{
    const m=new V2Metrics();m.holding(true,0);m.holding(true,25);m.holding(false,100);
    expect(report(m).summary.guard_hold_ms.p50).toBe(100);
  });
  it('reports live hold duration without mutating completed samples',()=>{
    const m=new V2Metrics();m.holding(true,performance.now()-50);
    expect(report(m).summary.guard_hold_ms.samples).toBe(1);
    expect(report(m).summary.guard_hold_ms.samples).toBe(1);
  });
  it('reset discards prior sessions and counters',()=>{
    const m=new V2Metrics();m.display(frame(),150,false);m.dropped.malformed=3;m.reset();
    expect(report(m).samples).toHaveLength(0);expect(m.dropped.malformed).toBe(0);
  });
  it('bounds long-session storage',()=>{
    const m=new V2Metrics();
    for(let i=1;i<=13000;i++){
      m.display(frame({output_seq:i}),150+i,false);m.holding(true,200+i*2);m.holding(false,201+i*2);
    }
    expect(report(m).samples.length).toBeLessThanOrEqual(12000);
    expect(report(m).summary.guard_hold_ms.samples).toBeLessThanOrEqual(12000);
  });
  it('does not copy arbitrary server metadata into the exported report',()=>{
    const m=new V2Metrics();m.display(frame(),150,false);
    const serialized=JSON.stringify(m.report(defaultPolicy,{token:'PRIVATE_TEST_VALUE',images:['PRIVATE_PIXELS'],out_fps:20}));
    expect(serialized).not.toContain('PRIVATE_TEST_VALUE');expect(serialized).not.toContain('PRIVATE_PIXELS');
  });
});
describe('server-authoritative display profile validation',()=>{
  it.each(['baseline','latency','latency_4x','stability'])('accepts declared profile %s',name=>expect(displayPolicy({...defaultPolicy,name}).name).toBe(name));
  it.each([{adaptive_blend:'false'},{temporal_strength:NaN},{temporal_strength:.5},{hold_max_ms:701},
    {blend_max_ms:251},{max_inflight:20},{interpolation_exponent:0},{name:'b200'}])('rejects invalid policy %j',fields=>expect(()=>displayPolicy({...defaultPolicy,...fields})).toThrow());
});
