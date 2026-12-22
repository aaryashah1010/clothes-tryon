export type Product = {
  id: string; name: string; description: string; sku: string; color: string; group: string;
  gender: 'men'|'women'; categoryLabel: string; breadcrumb: string[];
  attributes: Record<string,string>; price: number; mrp?: number; rating?: number; reviews?: number;
  image: string; photos: string[]; availability: string; material?: string;
};
export type Candidate = {
  tier: 'pass'|'review'|'reject'; verified?: boolean; file: string; width: number; height: number;
  shoulderY: number; shoulderLeft: number; shoulderRight: number; swatch: string;
  source_sha256: string; sleeveL: null; sleeveR: null; pilot?: boolean;
};
export type Filters = { color?: string; fit?: string; sleeve?: string; neck?: string; pattern?: string; size?: string; maxPrice?: number; minRating?: number; query?: string };
export const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g,'-').replace(/^-|-$/g,'');
export const discount = (p: Pick<Product,'price'|'mrp'>) => p.mrp && p.mrp>p.price ? Math.round(100*(p.mrp-p.price)/p.mrp) : 0;
export const money = (n:number) => '₹'+n.toLocaleString('en-IN',{maximumFractionDigits:0});
export function filterProducts(products:Product[], f:Filters, sort='best'):Product[] {
  const rows=products.filter(p=>(!f.color||p.color===f.color)&&(!f.fit||p.attributes.Fit===f.fit)&&(!f.sleeve||p.attributes['Sleeve Length']===f.sleeve)&&(!f.neck||p.attributes.Neck===f.neck)&&(!f.pattern||p.attributes.Pattern===f.pattern)&&(!f.maxPrice||p.price<=f.maxPrice)&&(!f.minRating||(p.rating??0)>=f.minRating)&&(!f.query||[p.name,p.color,p.material].join(' ').toLowerCase().includes(f.query.toLowerCase())));
  // Size is a visual demo choice: the source catalogue contains no size inventory.
  return rows.sort((a,b)=>sort==='low'?a.price-b.price:sort==='high'?b.price-a.price:sort==='new'?Number(b.id)-Number(a.id):(b.reviews??0)-(a.reviews??0));
}
export function parseCatalog(value:unknown):Product[] {
  if(!Array.isArray(value))throw new Error('Catalogue must be an array');
  const ids=new Set<string>();
  for(const p of value){if(!p.id||ids.has(p.id)||!p.name||!Number.isFinite(p.price)||p.price<0||!['men','women'].includes(p.gender)||!p.image?.startsWith('brand/')||!p.photos?.length||p.photos.some((s:string)=>!s.startsWith('brand/')))throw new Error('Invalid private catalogue');ids.add(p.id);}
  return value as Product[];
}
export async function loadCatalog():Promise<Product[]>{const r=await fetch('catalog/products.json');if(!r.ok)throw new Error('Local catalogue missing. Run npm run prepare:data.');return parseCatalog(await r.json());}
