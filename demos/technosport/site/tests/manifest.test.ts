import {describe,it,expect} from 'vitest';
import {createManifest,eligible} from '../src/shop/manifest';
import type {Product,Candidate} from '../src/shop/catalog';
const p={id:'1',name:'Men Solid T-shirt',color:'Blue',gender:'men',categoryLabel:'T-Shirts',attributes:{'Sleeve Length':'Half Sleeve',Pattern:'Solid'}} as Product;
const c={tier:'pass',file:'garments/1.png',width:800,height:900,shoulderY:.2,shoulderLeft:.1,shoulderRight:.9,swatch:'#224466',source_sha256:'fixture-digest',sleeveL:null,sleeveR:null} as Candidate;
describe('re-runnable manifest generator',()=>{
it('maps tees, polos, tanks and only regular patterns',()=>{expect(createManifest([p],{'1':c})[0]).toMatchObject({category:'tshirts',pattern:false,frontState:'none',sleeves:'short'});expect(createManifest([{...p,name:'Polo shirt',attributes:{...p.attributes,Pattern:'Printed'}}],{'1':c})[0]).toMatchObject({category:'polos',pattern:false});expect(createManifest([{...p,categoryLabel:'Tank Tops'}],{'1':c})[0]!.sleeves).toBe('none');expect(createManifest([{...p,attributes:{...p.attributes,Pattern:'Striped'}}],{'1':c})[0]!.pattern).toBe(true);});
it('does not enable review without verified matching image digest',()=>{const rc={...c,tier:'review' as const};expect(createManifest([p],{'1':rc})[0]!.verified).toBe(false);expect(createManifest([p],{'1':rc},{'1':{verified:true,source_sha256:'old'}})[0]!.verified).toBe(false);expect(createManifest([p],{'1':rc},{'1':{verified:true,source_sha256:c.source_sha256}})[0]!.verified).toBe(true);expect(eligible('reject',true)).toBe(false);});
it('excludes rejects and phase-1 bottoms but supports data-only phase-2 scope',()=>{expect(createManifest([p],{'1':{...c,tier:'reject'}})).toEqual([]);const b={...p,categoryLabel:'Shorts'};expect(createManifest([b],{'1':c})).toEqual([]);expect(createManifest([b],{'1':c},{},{bottoms:true})[0]).toMatchObject({category:'bottoms',length:'short'});});
it('does not infer jacket front closure and ignores missing images/unknown sleeves',()=>{expect(createManifest([{...p,categoryLabel:'Jackets',name:'Full Zip Jacket'}],{'1':c})[0]).toMatchObject({frontState:'unknown',layered:true});expect(createManifest([p],{})).toEqual([]);expect(createManifest([{...p,attributes:{'Sleeve Length':'Raglan'}}],{'1':c})).toEqual([]);});
it('maps sleeve length from the explicit attribute before the category default',()=>{
  const shirt={...p,categoryLabel:'Shirts',name:'Men Check Shirt',attributes:{'Sleeve Length':'Half Sleeve'}} as Product;
  expect(createManifest([shirt],{'1':c})[0]).toMatchObject({category:'shirts',sleeves:'short'});
  expect(createManifest([{...shirt,attributes:{'Sleeve Length':'Full Sleeve'}} as Product],{'1':c})[0]!.sleeves).toBe('long');
  expect(createManifest([{...shirt,attributes:{}} as Product],{'1':c})[0]!.sleeves).toBe('long');
});
it('resolves Raglan sleeves from the product name and excludes them when the name is silent',()=>{
  const raglan={...p,attributes:{'Sleeve Length':'Raglan Sleeve'}} as Product;
  expect(createManifest([{...raglan,name:'Women Self Design Full Sleeve T-Shirt'}],{'1':c})[0]!.sleeves).toBe('long');
  expect(createManifest([{...raglan,name:'Men Half Sleeve T-shirt'}],{'1':c})[0]!.sleeves).toBe('short');
  expect(createManifest([raglan],{'1':c})).toEqual([]);
  expect(createManifest([raglan],{'1':c},{'1':{verified:false,source_sha256:'fixture-digest',sleeves:'short'}})[0]!.sleeves).toBe('short');
});
it('is deterministic',()=>expect(createManifest([p],{'1':c})).toEqual(createManifest([p],{'1':c})));
it('invalidates sleeve/front annotations when the source picture changes',()=>{const shirt={...p,categoryLabel:'Jackets'};expect(createManifest([shirt],{'1':c},{'1':{verified:false,source_sha256:'different',frontState:'open'}})[0]!.frontState).toBe('unknown');});
});
