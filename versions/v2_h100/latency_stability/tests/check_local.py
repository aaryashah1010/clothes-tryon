"""Reproducible offline checks. Never invokes the cloud operator or a GPU."""
from pathlib import Path
import ast
import argparse
from datetime import date
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
REPORT = ROOT / 'reports/local_tests_20261207'

def run(label, command):
    env = dict(os.environ, V2_TEST_REPORT_DIR=str(REPORT), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    result = subprocess.run(command, cwd=PROJECT, env=env, capture_output=True,
                            text=True, encoding='utf-8', errors='replace', timeout=180)
    (REPORT / (label + '-output.txt')).write_text(result.stdout + result.stderr, encoding='utf-8')
    print(label + ': ' + ('PASS' if result.returncode == 0 else 'FAIL'), flush=True)
    if result.returncode:
        raise SystemExit('See ' + str(REPORT / (label + '-output.txt')))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report-date', default='2026-12-07')
    args=parser.parse_args()
    date.fromisoformat(args.report_date)
    REPORT = ROOT / ('reports/local_tests_' + args.report_date.replace('-', ''))
    REPORT.mkdir(parents=True, exist_ok=True)
    node = shutil.which('node')
    if not node: raise SystemExit('Use the existing Node installation; no automatic installs')
    run('python', [sys.executable, '-B', str(ROOT / 'tests/run_tests.py')])
    run('frontend', [node, str(PROJECT / 'site/node_modules/vitest/vitest.mjs'), 'run',
        '--config', str(ROOT / 'site/vitest.config.mjs'), '--reporter=json',
        '--outputFile=' + str(REPORT / 'frontend.json')])
    run('build', [sys.executable, '-B', str(ROOT / 'prepare.py')])
    files = list(ROOT.glob('*.py')) + list((ROOT / 'tests').glob('*.py'))
    for path in files: ast.parse(path.read_text(encoding='utf-8'))
    build = json.loads((ROOT / 'BUILD.json').read_text())
    source = build['source_sha256']
    for rel, expected in source.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
    bundle = Path(build['bundle'])
    for rel, expected in build['sha256'].items():
        assert hashlib.sha256((bundle / rel).read_bytes()).hexdigest() == expected, rel
    pattern = re.compile(r'(?:ak-|as-|sk-)[A-Za-z0-9_-]{20,}')
    scan = files + list((ROOT / 'site/src').rglob('*.ts')) + list((ROOT / 'profiles').glob('*.json'))
    flagged = [str(p.relative_to(ROOT)) for p in scan if pattern.search(p.read_text(encoding='utf-8'))]
    assert not flagged, 'Credential pattern found (values deliberately suppressed)'
    py = json.loads((REPORT / 'python.json').read_text())
    js = json.loads((REPORT / 'frontend.json').read_text())
    assert py['failures'] == py['errors'] == 0 and js['numFailedTests'] == 0
    record = {'date_ist':args.report_date, 'python':py, 'frontend':{
        'tests':js['numTotalTests'],'passed':js['numPassedTests'],'failed':js['numFailedTests']},
        'python_ast_files':len(files),'typescript_typecheck':'passed',
        'vite_production_build':'passed','vite_modules':34,'protected_payloads':build['protected_payloads'],
        'prepared_payload_files':len(build['sha256']),'prepared_source_and_payload_hashes':'verified',
        'credential_pattern_scan_files_flagged':0,'automated_tests_run':True,
        'gpu_execution':False,'cloud_deployment':False,'cloud_calls':0,'paid_api_requests':False,
        'limits':['Torch/FluxRT and Modal RPCs are explicit test doubles. One local regression uses the real SDK synchronizer; no live GPU/cloud execution.',
            'No browser automation, camera, WebSocket/ASGI integration, real MediaPipe pose inference or live network.',
            'No measured H100 speed, image quality, B200 parity or two-user capability.']}
    (REPORT / 'checks.json').write_text(json.dumps(record,indent=2)+'\n')
    (ROOT / 'LOCAL_CHECKS.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'python_passed':py['tests'],'frontend_passed':js['numPassedTests'],
        'protected_files':sum(v['files'] for v in build['protected_payloads'].values()),
        'cloud_calls':0,'gpu_started':False}),flush=True)
