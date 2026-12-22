import type { Product,Candidate } from './catalog.ts';
export type Verification = Record<string,{verified:boolean;source_sha256:string;frontState?:'open'|'closed'|'partial'|'none'|'unknown';sleeves?:'long'|'short'|'none'}>;
export type Scope = { bottoms:boolean };
type Category='polos'|'tshirts'|'shirts'|'sweats'|'jackets'|'bottoms';
export function categoryOf(p:Product):Category|undefined{const c=p.categoryLabel.toLowerCase();if(c==='t-shirts')return /polo/i.test(p.name)?'polos':'tshirts';const map:Record<string,Category>={'tank tops':'tshirts','shirts':'shirts','sweatshirts':'sweats','jackets':'jackets','trackpants':'bottoms','joggers':'bottoms','cargo joggers':'bottoms','cargo trackpants':'bottoms','cargo shorts':'bottoms','shorts':'bottoms','pants':'bottoms','trousers':'bottoms'};return map[c];}
export function sleevesOf(p:Product,category:string):'long'|'short'|'none'|undefined{
  const sleeve=p.attributes['Sleeve Length']??'';
  if(/sleeveless/i.test(sleeve)||/tank tops/i.test(p.categoryLabel))return 'none';
  // Explicit length first, so a half-sleeve shirt is never forced to long by its category.
  if(/full|long/i.test(sleeve))return 'long';
  if(/half|short/i.test(sleeve))return 'short';
  if(/full[- ]sleeve|long[- ]sleeve/i.test(p.name))return 'long';
  if(/half[- ]sleeve|short[- ]sleeve/i.test(p.name))return 'short';
  if(['jackets','sweats','shirts'].includes(category))return 'long';
  return undefined;
}
export function eligible(tier:string,verified=false){return tier==='pass'||tier==='review'&&verified;}
export function createManifest(products:Product[], candidates:Record<string,Candidate>, verification:Verification={},scope:Scope={bottoms:false}){
  return products.flatMap(p=>{
    const c=candidates[p.id],category=categoryOf(p);if(!c||c.tier==='reject'||!category||category==='bottoms'&&!scope.bottoms)return [];
    const saved=verification[p.id],v=saved?.source_sha256===c.source_sha256?saved:undefined,verified=v?.verified===true;
    const sleeves=v?.sleeves??sleevesOf(p,category);
    // Unknown sleeves (e.g. Raglan with no length in the name) need a human annotation in verification.json.
    if(category!=='bottoms'&&!sleeves)return [];
    const zipped=/zip/i.test(p.name),pattern=/check|plaid|gingham|strip/i.test(p.attributes.Pattern??'');
    return [{id:p.id,name:p.name,category,gender:p.gender,sleeves,...(category==='bottoms'?{length:/shorts/i.test(p.categoryLabel)?'short':'full'}:{}),hood:/hood/i.test(p.name),pattern,frontState:v?.frontState??(['tshirts','polos'].includes(category)?'none':'unknown'),layered:zipped&&['jackets','sweats'].includes(category),colour:p.color,file:c.file,width:c.width,height:c.height,shoulderY:c.shoulderY,shoulderLeft:c.shoulderLeft,shoulderRight:c.shoulderRight,swatch:c.swatch,sleeveL:null,sleeveR:null,tier:c.tier,verified,source_sha256:c.source_sha256}];
  });
}
