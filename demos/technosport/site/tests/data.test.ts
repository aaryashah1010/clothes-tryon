import {describe,it,expect} from 'vitest';
import {filterProducts,discount,parseCatalog,type Product} from '../src/shop/catalog';
const p={id:'1',name:'Solid Tee',description:'',sku:'one',color:'Blue',group:'a',gender:'men',categoryLabel:'T-Shirts',breadcrumb:[],attributes:{Fit:'Slim',Neck:'Round Neck','Sleeve Length':'Half Sleeve',Pattern:'Solid'},price:303,mrp:319,rating:4.9,reviews:12,image:'brand/cards/1.jpg',photos:['brand/products/1.jpg'],availability:'InStock'} as Product;
describe('real catalogue data layer',()=>{
it('computes discount from real prices',()=>{expect(discount(p)).toBe(5);expect(discount({...p,mrp:299})).toBe(0);});
it('filters actual attributes and rating',()=>{expect(filterProducts([p],{color:'Blue',fit:'Slim',minRating:4.8})).toHaveLength(1);expect(filterProducts([p],{neck:'V-Neck'})).toHaveLength(0);expect(filterProducts([p],{maxPrice:300})).toHaveLength(0);});
it('searches and sorts without mutating source',()=>{const rows=[p,{...p,id:'2',price:200}];expect(filterProducts(rows,{query:'solid'},'low')[0]!.id).toBe('2');expect(rows[0]!.id).toBe('1');});
it('rejects duplicates, remote render assets and bad prices',()=>{expect(()=>parseCatalog([p,p])).toThrow();expect(()=>parseCatalog([{...p,price:NaN}])).toThrow();expect(()=>parseCatalog([{...p,photos:['https://example.invalid/photo.jpg']}])).toThrow();expect(parseCatalog([p])).toHaveLength(1);});
});
export {p};
