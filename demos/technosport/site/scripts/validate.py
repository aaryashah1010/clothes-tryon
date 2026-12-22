"""Record actual local tool exit codes and UTF-8 output, without shell wrapping."""
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
steps=[('typecheck',['tsc','--noEmit']),('build',['vite','build']),('unit',['vitest','run','--maxWorkers=1','--reporter=json','--outputFile=evidence/unit-results.json'])]
results={}
for name,args in steps:
    run=subprocess.run(['node','scripts/tool.mjs',*args],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    text=run.stdout.decode('utf-8',errors='replace');text=re.sub(r'\x1b\[[0-9;]*m','',text)
    (ROOT/'evidence'/f'{name}.log').write_text(text,encoding='utf8')
    results[name]={'exit_code':run.returncode,'log':f'{name}.log'}
    print(name+': exit '+str(run.returncode),flush=True)
    if run.returncode:break
(ROOT/'evidence/build-results.json').write_text(json.dumps(results,indent=2))
if len(results)!=3 or any(r['exit_code'] for r in results.values()):raise SystemExit(1)
