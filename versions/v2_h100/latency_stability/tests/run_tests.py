"""Offline unittest entrypoint; real CPU shared memory, mocked GPU/cloud interfaces."""
from pathlib import Path
import json
import multiprocessing as mp
import socket
import os
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
# Also executed when Windows spawn imports this file as __mp_main__.
from fakes import install_gpu_stubs
install_gpu_stubs()
mp.set_start_method('spawn', force=True)
_original_connect = socket.socket.connect

def local_connect_only(sock, address):
    if isinstance(address, tuple) and str(address[0]) not in ('127.0.0.1', '::1', 'localhost'):
        raise AssertionError('External network blocked by local test runner')
    return _original_connect(sock, address)
socket.socket.connect = local_connect_only

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_*.py')
    started = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    report = {'tests': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
        'skipped': len(result.skipped), 'seconds': round(time.perf_counter()-started, 2),
        'external_network': 'blocked', 'actual_gpu_execution': False,
        'scope': 'Real CPU shared-memory/thread/process tests; torch/FluxRT and Modal RPC doubles; one real SDK synchronizer regression. No live GPU/cloud validation.',
        'failed_cases': [test.id() for test, _ in result.failures + result.errors]}
    dest = Path(os.environ.get('V2_TEST_REPORT_DIR', str(ROOT / 'reports/local_tests_20261207'))).resolve()
    assert dest.is_relative_to(ROOT / 'reports'), 'Test report path must stay under this experiment'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'python.json').write_text(json.dumps(report, indent=2)+'\n')
    sys.exit(not result.wasSuccessful())
