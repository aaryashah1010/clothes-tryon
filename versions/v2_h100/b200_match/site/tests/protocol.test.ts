import { describe, it, expect } from 'vitest';
import { cameraPacket, parseResultPacket, parseServerMessage } from '../src/services/protocol';
import type { FrameMeta } from '../src/v2Metrics';
export const frame = (overrides: Partial<FrameMeta> = {}): FrameMeta => ({
  source_ts: 100, previous_source_ts: 80, source_oldest_ts: 100, previous_source_oldest_ts: 80,
  input_seq: 2, previous_input_seq: 1, epoch: 1, conditioning_revision: 1,
  generated_seq: 2, output_seq: 4, interpolation_index: 1, interpolation_count: 2,
  pipeline_ms: 5, interpolation_ms: 1, stability_ms: 0, stability_applied: 0, ...overrides,
});
function packet(meta: unknown, pose = [0.1, 0.2, 0, 0.9]) {
  const header = new TextEncoder().encode(JSON.stringify(meta));
  const data = new ArrayBuffer(12 + header.length + pose.length*4 + 3);
  const view = new DataView(data);
  view.setUint32(0, 0x00325646, true); view.setUint32(4, header.length, true); view.setUint32(8, pose.length*4, true);
  new Uint8Array(data, 12, header.length).set(header);
  pose.forEach((v,i) => view.setFloat32(12 + header.length + i*4, v, true));
  new Uint8Array(data, data.byteLength-3).set([255,216,255]);
  return data;
}
describe('V2 binary protocol', () => {
  it('roundtrips metadata, an unaligned pose and JPEG bytes', () => {
    const parsed = parseResultPacket(packet(frame()), true);
    expect(parsed.meta?.source_ts).toBe(100); expect(parsed.ts).toBe(100);
    expect(parsed.pose?.[0]?.visibility).toBeCloseTo(.9);
    expect([...new Uint8Array(parsed.jpeg)]).toEqual([255,216,255]);
  });
  it('uses both interpolation source ages', () => expect(parseResultPacket(packet(frame({interpolation_index:0})),true).ts).toBe(80));
  it('includes temporal history in final frame source age', () => expect(parseResultPacket(packet(frame({source_oldest_ts:80,stability_applied:1})),true).ts).toBe(80));
  it('distinguishes absent pose from detector finding nobody', () => {
    expect(parseResultPacket(packet(frame(),[]),true).pose).toBeNull();
    expect(parseResultPacket(packet(frame()),false).pose).toBeUndefined();
  });
  it.each(['source_ts','previous_source_ts','input_seq','epoch','conditioning_revision','generated_seq','output_seq','interpolation_count','interpolation_index','pipeline_ms','stability_ms','source_oldest_ts'])('rejects non-finite %s', key => {
    expect(() => parseResultPacket(packet({...frame(),[key]:null}),true)).toThrow();
  });
  it.each([{interpolation_count:0},{interpolation_count:1.5},{interpolation_index:-1},{interpolation_index:2},
    {output_seq:1.5},{epoch:-1},{source_ts:0},{source_oldest_ts:150},{source_oldest_ts:-1},{pipeline_ms:-1}])('rejects invalid ranges %j', fields => {
    expect(() => parseResultPacket(packet(frame(fields)),true)).toThrow();
  });
  it('rejects truncated/oversized/misaligned V2 fields', () => {
    for (const [offset,value] of [[4,9000],[8,532],[8,3]]) {
      const data=packet(frame());new DataView(data).setUint32(offset!,value!,true);
      expect(() => parseResultPacket(data,true)).toThrow();
    }
    expect(() => parseResultPacket(packet(frame()).slice(0,15),true)).toThrow();
  });
  it('rejects non-finite pose coordinates', () => expect(() => parseResultPacket(packet(frame(),[NaN,0,0,1]),true)).toThrow());
  it('rejects empty/truncated legacy packets', () => {
    for (const size of [0,7,8,9,11,12]) expect(() => parseResultPacket(new ArrayBuffer(size),true)).toThrow();
  });
  it('legacy pose length must fit the packet and a whole landmark', () => {
    const data=new ArrayBuffer(20);const view=new DataView(data);view.setFloat64(0,100,true);
    view.setUint32(8,528,true);expect(() => parseResultPacket(data,true)).toThrow();
    view.setUint32(8,3,true);expect(() => parseResultPacket(data,true)).toThrow();
  });
  it('retains legacy parsing but has no V2 metadata', () => {
    const data=new ArrayBuffer(15);const view=new DataView(data);view.setFloat64(0,100,true);view.setUint32(8,0,true);
    expect(parseResultPacket(data,true)).toMatchObject({ts:100,pose:null});
    expect(parseResultPacket(data,true).meta).toBeUndefined();
  });
  it('encodes camera timestamp before JPEG', async () => {
    const data=await cameraPacket(123.5,new Uint8Array([1,2,3]).buffer).arrayBuffer();
    expect(new DataView(data).getFloat64(0,true)).toBe(123.5);
    expect([...new Uint8Array(data,8)]).toEqual([1,2,3]);
  });
  it('decodes a joint conditioning acknowledgement', () => expect(parseServerMessage('{"type":"conditioning_ok","request_id":1,"epoch":2,"revision":3}').type).toBe('conditioning_ok'));
});
