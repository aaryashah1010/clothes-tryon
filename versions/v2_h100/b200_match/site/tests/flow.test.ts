import { describe, it, expect } from 'vitest';
import { HoldBudget, ResultFence } from '../src/v2Flow';
import type { FrameMeta } from '../src/v2Metrics';
const meta = (epoch=1, revision=1, output=1) => ({epoch,conditioning_revision:revision,output_seq:output}) as FrameMeta;
describe('decode fencing used by livegpu',()=>{
  it('blocks results until joint conditioning acknowledgement',()=>{
    const fence=new ResultFence();expect(fence.ticket(meta())).toBeNull();
    expect(fence.acknowledge(1,1)).toBe(true);expect(fence.ticket(meta())).not.toBeNull();
  });
  it('rejects frames for another garment or camera session',()=>{
    const fence=new ResultFence();fence.acknowledge(2,3);
    expect(fence.ticket(meta(3,1))).toBeNull();expect(fence.ticket(meta(2,2))).toBeNull();
  });
  it('discards decode finishing after a garment change',()=>{
    const fence=new ResultFence();fence.acknowledge(1,1);const ticket=fence.ticket(meta())!;
    fence.invalidate();fence.acknowledge(2,1);expect(fence.accept(ticket,meta())).toBe(false);
  });
  it('discards decode finishing after reconnect even with same epoch/revision',()=>{
    const fence=new ResultFence();fence.acknowledge(1,1);const ticket=fence.ticket(meta())!;
    fence.invalidate();fence.acknowledge(1,1);expect(fence.accept(ticket,meta())).toBe(false);
  });
  it('blocks duplicate and out-of-order decoded results',()=>{
    const fence=new ResultFence();fence.acknowledge(1,1);const ticket=fence.ticket(meta(1,1,2))!;
    expect(fence.accept(ticket,meta(1,1,2))).toBe(true);
    expect(fence.ticket(meta(1,1,2))).toBeNull();expect(fence.ticket(meta(1,1,1))).toBeNull();
  });
  it.each([NaN,-1,0,1.5])('rejects invalid acknowledgement %s',n=>{
    const fence=new ResultFence();expect(fence.acknowledge(n,1)).toBe(false);expect(fence.ticket(meta())).toBeNull();
  });
});
describe('finite clothing guard budget used by livegpu',()=>{
  it('holds for at most 100ms, including monotonic start zero',()=>{
    const hold=new HoldBudget();expect(hold.shouldHold(true,true,0,100)).toBe(true);
    expect(hold.shouldHold(true,true,99,100)).toBe(true);
    expect(hold.shouldHold(true,true,100,100)).toBe(false);
    expect(hold.shouldHold(true,true,700,100)).toBe(false);
  });
  it('never restarts the hold while bad frames continue',()=>{
    const hold=new HoldBudget();for(let t=0;t<=1000;t+=20)expect(hold.shouldHold(true,true,t,100)).toBe(t<100);
  });
  it('a good frame or explicit session reset rearms the budget',()=>{
    const hold=new HoldBudget();hold.shouldHold(true,true,1,100);
    hold.shouldHold(false,true,300,100);expect(hold.shouldHold(true,true,301,100)).toBe(true);
    hold.reset();expect(hold.shouldHold(true,true,1000,100)).toBe(true);
  });
  it('cannot freeze when no previous AI picture exists',()=>expect(new HoldBudget().shouldHold(true,false,10,700)).toBe(false));
  it('respects disabled holds',()=>expect(new HoldBudget().shouldHold(true,true,10,0)).toBe(false));
});
