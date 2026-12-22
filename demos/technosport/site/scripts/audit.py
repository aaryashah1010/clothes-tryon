"""Read-only privacy/inventory audit; evidence output is confined to this site."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[2]

def main():
    provenance=json.loads((ROOT/'FORK_PROVENANCE.json').read_text())
    source=REPO/provenance['source']/'src'
    changed=[name for name,digest in provenance['original_sha256'].items() if sha256((source/name).read_bytes()).hexdigest()!=digest]
    assert not changed,'Read-only fork source changed'
    products=json.loads((ROOT/'public/catalog/products.json').read_text(encoding='utf8'))
    garments=json.loads((ROOT/'src/tryon/garments.json').read_text())
    missing=[]
    for p in products:
        for image in [p['image'],*p['photos']]:
            if not (ROOT/'dist'/image).is_file():missing.append(p['id'])
    assert not missing,'Missing local product images'
    assert len({p['id'] for p in products})==len(products)
    assert all(g['category']!='bottoms' and g['gender'] in ('men','women') and g['tier']!='reject' for g in garments)
    assert (ROOT/'dist/index.html').read_bytes()==(ROOT/'dist/share.html').read_bytes()
    private=['public/brand/assets.json','public/catalog/products.json','public/garments/'+garments[0]['id']+'.png','src/tryon/garments.json','verification.json','dist/index.html','evidence/cutouts.jpg']
    ignored={name:subprocess.run(['git','check-ignore','-q',name],cwd=ROOT).returncode==0 for name in private}
    assert all(ignored.values()),'A private generated path is not gitignored'
    no_secrets=not any(p.name in ('.env','PRIVATE_LINK.txt','.modal.toml') for p in (ROOT/'dist').rglob('*'))
    assert no_secrets
    result={'status':'passed','source_files_unchanged':len(provenance['original_sha256']),'catalogue_products':len(products),'missing_local_images':missing,'manifest_entries':len(garments),'tryon_enabled':sum(g['tier']=='pass' or g['tier']=='review' and g['verified'] for g in garments),'review_disabled':sum(g['tier']=='review' and not g['verified'] for g in garments),'bottoms_enabled':0,'private_paths_ignored':ignored,'storefront_alias_identical':True,'no_secret_files_in_dist':no_secrets}
    (ROOT/'evidence/audit-results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
