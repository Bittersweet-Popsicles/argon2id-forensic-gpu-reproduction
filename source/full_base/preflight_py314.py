"""Functional validation only; elapsed times are NOT performance evidence."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import full_suite as suite


def main():
    if sys.version_info[:3] != (3, 14, 7) or sys.maxsize <= 2**32:
        raise RuntimeError('Use Python 3.14.7 x64, not a different patch release')
    if __import__('sysconfig').get_config_var('Py_GIL_DISABLED'):
        raise RuntimeError('Use the regular GIL build')
    suite.verify_sources()
    versions = {}
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        actual = metadata.version(name)
        if actual != expected:
            raise RuntimeError(f'{name}: expected {expected}, found {actual}')
        versions[name] = actual
    out = ROOT/'results'/f'functional_py3147_{time.time_ns()}'
    out.mkdir(parents=True)
    rows = []
    report = dict(purpose='functional validation only; NOT a performance experiment',
                  python=sys.version, versions=versions, rows=rows, complete=False,
                  source_manifest_sha256=hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest())
    suite.save(out/'validation.json', report)
    for profile in suite.core.ANCHORS:
        for mode in ('fixed', 'distinct'):
            passwords, salts = suite.core.inputs(2, mode)
            suite.save(suite.core.D/f'ref_{profile}_{mode}_2.json',
                       [v.hex() for v in suite.core.reference(passwords, salts, suite.core.PROFILES[profile])])
            for config in range(1, 6):
                target = out/f'{profile}_{mode}_{config}.json'
                command = [sys.executable, '-u', str(suite.core.D/'rebenchmark.py'),
                           '--worker-output', str(target), '--profile', profile,
                           '--mode', mode, '--batch', '2', '--config', str(config), '--session', '0']
                proc = suite.capture(command, target.with_suffix('.log'), 900)
                if proc.returncode:
                    raise RuntimeError(f'Functional worker failed: {target.with_suffix(".log")}')
                row = json.loads(target.read_text())
                assert row['correct'] and row['checked_candidates'] == 2 and row['checked_calls'] == 7
                rows.append(dict(profile=profile, mode=mode, config=config, checks=14, correct=True))
                suite.save(out/'validation.json', report)
                print('PASS', profile, mode, f'GPU #{config}', flush=True)
    report.update(complete=True, checked_outputs=sum(r['checks'] for r in rows))
    suite.save(out/'validation.json', report)
    print('FUNCTIONAL PASS:', report['checked_outputs'], 'outputs matched CPU; not benchmark results')
    print(out)


if __name__ == '__main__':
    main()
