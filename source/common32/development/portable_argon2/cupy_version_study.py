"""Controlled CuPy comparison using the preserved Argon2 measurement worker.

Environment preparation needs pip with network access. GPU workers always run
serially. Functional-validation timing is never treated as benchmark evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics as st
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSIONS = ('14.0.0', '14.1.0', '14.2.0')
PROFILES = ('private_photo_vault', 'threema', 'lunacam')
BASE = Path(os.environ.get('ARGON2_BASE_BUNDLE', str(ROOT/'output/Argon2id_Full_Reproduction_Python3147'))).resolve()
# Windows' DLL loader still rejects some extension paths beyond MAX_PATH.
# Preserve the previous preparation logs; use a short, separate study root.
DEFAULT = Path(os.environ.get('ARGON2_CUPY_STUDY_DIR', str(ROOT/'output/cv'))).resolve()
EMBED_SHA = 'd297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15'
_DLL_HANDLES = []


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def smi():
    proc = subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu',
                           '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    lines = proc.stdout.strip().splitlines()
    if len(lines) != 1:
        raise RuntimeError('One physical NVIDIA GPU is required')
    return dict(zip(('name', 'uuid', 'driver', 'total_mib', 'used_mib', 'utilization', 'temperature'),
                    [v.strip() for v in next(csv.reader(lines))]))


def idle(timeout, required_mib=0):
    end = time.monotonic()+timeout
    count = 0
    while time.monotonic() < end:
        state = smi()
        if int(state['total_mib']) < required_mib:
            raise MemoryError('Batch unchanged; estimated required VRAM exceeds total')
        # Keep the original VRAM policy and strengthen the utilization gate for
        # small between-library-version effects. Applies to every study cell.
        count = count+1 if int(state['used_mib']) < 3400 and int(state['utilization']) < 10 else 0
        if count >= 5:
            if int(state['total_mib'])-int(state['used_mib']) < required_mib:
                raise MemoryError('Batch unchanged; insufficient free VRAM')
            return state
        time.sleep(.5)
    raise TimeoutError('Version-study GPU idle policy not satisfied (<3400 MiB used, <10% utilization, five consecutive samples)')


def paths(study, version):
    home = Path(study)/'environments'/version
    return home, home/'runtime/python.exe', home/'benchmark'


def configure_cuda(study, version):
    """Resolve identical CUDA components explicitly, outside measured worker calls."""
    home, _, _ = paths(study, version)
    nvidia = home/'runtime/Lib/site-packages/nvidia'
    os.environ['CUDA_PATH'] = str((nvidia/'cuda_runtime').resolve())
    directories = [nvidia/'cuda_runtime/bin', nvidia/'cuda_nvrtc/bin',
                   Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin')]
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError('Required CUDA DLL directory: '+str(directory))
        _DLL_HANDLES.append(os.add_dll_directory(str(directory.resolve())))
    os.environ['PATH'] = os.pathsep.join(map(str, directories))+os.pathsep+os.environ.get('PATH', '')


def loaded_cuda_dlls():
    import ctypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    kernel32.GetModuleFileNameW.restype = ctypes.c_uint
    result = {}
    for name in ('cudart64_12.dll', 'nvrtc64_120_0.dll', 'nvrtc64_120_0.alt.dll',
                 'nvrtc-builtins64_129.dll', 'cudart64_110.dll'):
        handle = kernel32.GetModuleHandleW(name)
        if handle:
            buffer = ctypes.create_unicode_buffer(32768)
            if not kernel32.GetModuleFileNameW(handle, buffer, len(buffer)):
                raise ctypes.WinError(ctypes.get_last_error())
            result[name] = dict(path=buffer.value, sha256=digest(buffer.value))
    # CuPy may statically link cudart; do not require an unused cudart12 DLL.
    if not all(n in result for n in ('nvrtc64_120_0.dll', 'cudart64_110.dll')):
        raise RuntimeError('Could not verify actual loaded CUDA DLLs: '+str(result))
    return result


def capture(command, log, timeout=900, env=None):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run([str(c) for c in command], capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=timeout, env=env)
    except subprocess.TimeoutExpired as error:
        log.write_text(str(error), encoding='utf-8')
        raise
    log.write_text(proc.stdout+'\n'+proc.stderr, encoding='utf-8')
    if proc.returncode:
        raise RuntimeError(f'Command exited {proc.returncode}: {log}')
    return proc


def prepare(study):
    study = Path(study)
    manifest = json.loads((BASE/'MANIFEST.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if digest(BASE/name) != expected:
            raise RuntimeError('Baseline manifest mismatch: '+name)
    embed = ROOT/'output/python-3.14.7-embed-amd64.zip'
    if digest(embed) != EMBED_SHA:
        raise RuntimeError('Python official archive hash mismatch')
    requirements = (HERE/'requirements-py314.txt').read_text(encoding='utf-8')
    build = json.loads((BASE/'build_logs/build_info.json').read_text(encoding='utf-8'))
    for version in VERSIONS:
        home, python, bundle = paths(study, version)
        if (home/'prepared.json').exists():
            print('EXISTS', version, 'use verify before running', flush=True)
            continue
        home.mkdir(parents=True, exist_ok=True)
        if not python.exists():
            with zipfile.ZipFile(embed) as archive:
                archive.extractall(home/'runtime')
        (home/'runtime/python314._pth').write_text('python314.zip\n.\nLib/site-packages\nimport site\n', encoding='utf-8')
        for name in manifest:
            target = bundle/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BASE/name, target)
        # Per-environment root also isolates the unchanged worker's cache path.
        req = requirements.replace('cupy-cuda12x==14.2.0', 'cupy-cuda12x=='+version)
        (home/'requirements.txt').write_text(req, encoding='utf-8')
        (bundle/'requirements.txt').write_text(req, encoding='utf-8')
        local_manifest = dict(manifest)
        local_manifest['requirements.txt'] = digest(bundle/'requirements.txt')
        save(bundle/'MANIFEST.json', local_manifest)
        for label, entry in build['dlls'].items():
            source = (BASE/'tmp/paper_draft'/entry['path']).resolve()
            if digest(source) != entry['sha256']:
                raise RuntimeError('Native DLL hash mismatch: '+label)
            target = bundle/'development/external/argon2_gpu_prototype/bin'/source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        target = bundle/'tmp/paper_draft/variant_dlls.json'
        shutil.copy2(BASE/'tmp/paper_draft/variant_dlls.json', target)
        shutil.copytree(BASE/'build_logs', bundle/'build_logs', dirs_exist_ok=True)
        print('INSTALL', version, flush=True)
        capture([sys.executable, '-m', 'pip', '--python', python, 'install', '--only-binary=:all:',
                 '--disable-pip-version-check', '--report', home/'pip_install_report.json', '-r', home/'requirements.txt'],
                home/'install.log', timeout=900)
        save(home/'prepared.json', dict(cupy=version, python_archive_sha256=EMBED_SHA,
             source_manifest_sha256=digest(bundle/'MANIFEST.json'), native_build=build))
        print('PREPARED', version, flush=True)


def probe(python, bundle, output):
    """Runs inside each isolated runtime, outside all performance measurements."""
    import importlib.metadata as metadata
    import sysconfig
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    if sys.version_info[:3] != (3, 14, 7) or sys.maxsize <= 2**32 or sysconfig.get_config_var('Py_GIL_DISABLED'):
        raise RuntimeError('Python 3.14.7 x64 regular GIL build required')
    bundle = Path(bundle)
    sys.path.insert(0, str(bundle))
    import full_suite as suite
    suite.verify_sources()
    versions = {d.metadata['Name'].lower().replace('_', '-'): d.version for d in metadata.distributions()}
    required = {}
    for line in (bundle/'requirements.txt').read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        if versions.get(name) != expected:
            raise RuntimeError(f'{name} expected {expected}, found {versions.get(name)}')
        required[name] = expected
    kernels = {}
    for name in ('src/runner/gpu_argon2_cuda.py', 'src/runner/gpu_argon2_cuda_kernel.inc',
                 'tmp/paper_draft/rebenchmark.py', 'development/external/argon2_gpu_prototype/argon2_gpu_bridge.cpp'):
        kernels[name] = digest(bundle/name)
    dlls = {p.name: digest(p) for p in (bundle/'development/external/argon2_gpu_prototype/bin').glob('*.dll')}
    import ctypes
    native_libraries = [ctypes.CDLL(str(p.resolve())) for p in (bundle/'development/external/argon2_gpu_prototype/bin').glob('*.dll')]
    # Exercise actual NVRTC use; its reported version must agree in all environments.
    array = cp.zeros(1, dtype=cp.uint32)
    kernel = cp.RawKernel('extern "C" __global__ void version_probe(unsigned int* p) { p[0]=123u; }', 'version_probe')
    kernel((1,), (1,), (array,))
    cp.cuda.runtime.deviceSynchronize()
    if int(array.get()[0]) != 123:
        raise RuntimeError('NVRTC probe failed')
    save(output, dict(python=sys.version, python_executable=str(python), platform=platform.platform(),
         cpu=platform.processor(), logical_cpus=os.cpu_count(), packages=versions, required_packages=required,
         cupy=cp.__version__, cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
         cuda_driver=cp.cuda.runtime.driverGetVersion(), nvrtc=list(nvrtc.getVersion()),
         cuda_path=cp.cuda.get_cuda_path(), source_hashes=kernels, native_dll_hashes=dlls,
         loaded_cuda_dlls=loaded_cuda_dlls(),
         installed_cuda_runtime_binary_sha256=digest(Path(os.environ['CUDA_PATH'])/'bin/cudart64_12.dll'),
         cuda_header_hashes={name:digest(Path(os.environ['CUDA_PATH'])/'include'/name)
                             for name in ('cuda.h','cuda_runtime.h','builtin_types.h')},
         source_manifest_sha256=digest(bundle/'MANIFEST.json'), gpu=smi(),
         controller_sha256=digest(__file__), default_rawkernel_options=list(kernel.options)))


def verify(study):
    collected = {}
    for version in VERSIONS:
        home, python, bundle = paths(study, version)
        environment = dict(os.environ, CUPY_CACHE_DIR=str(home/'probe_cache'))
        capture([python, __file__, '--study', study, '--probe', version], home/'probe.log', env=environment)
        data = json.loads((home/'environment.json').read_text(encoding='utf-8'))
        if data['cupy'] != version or data['cuda_runtime'] != 12090 or data['nvrtc'] != [12, 9]:
            raise RuntimeError(f'Controlled CUDA/Python environment mismatch: {version}')
        collected[version] = data
    anchor = collected[VERSIONS[0]]
    for version, data in collected.items():
        for field in ('python', 'platform', 'cpu', 'logical_cpus', 'cuda_runtime', 'cuda_driver', 'nvrtc',
                      'cuda_header_hashes', 'installed_cuda_runtime_binary_sha256', 'source_hashes',
                      'native_dll_hashes', 'controller_sha256', 'default_rawkernel_options'):
            if anchor[field] != data[field]:
                raise RuntimeError(f'{field} not fixed: {version}')
        if {k:v['sha256'] for k,v in anchor['loaded_cuda_dlls'].items()} != {k:v['sha256'] for k,v in data['loaded_cuda_dlls'].items()}:
            raise RuntimeError('Loaded CUDA DLLs not identical: '+version)
        fixed = lambda d: {k: v for k, v in d['packages'].items() if k != 'cupy-cuda12x'}
        if fixed(anchor) != fixed(data):
            raise RuntimeError('Non-CuPy package drift: '+version)
        for field in ('uuid', 'driver', 'name', 'total_mib'):
            if anchor['gpu'][field] != data['gpu'][field]:
                raise RuntimeError('Hardware/driver drift: '+version)
    return collected


def cells(functional=False):
    rows = []
    for session in range(1 if functional else 3):
        # Latin rotation balances the position of each version across sessions.
        versions = VERSIONS[session:]+VERSIONS[:session]
        order = list(range(1, 6))
        order = order[session:]+order[:session]
        if session == 1:
            order.reverse()
        for version in versions:
            for profile in PROFILES:
                for mode in ('distinct', 'fixed'):
                    for config in order:
                        row = dict(cupy=version, profile=profile, mode=mode,
                                   batch=2 if functional else 54, config=config, session=session)
                        row['id'] = f'{len(rows):03d}_'+ '_'.join(map(str, row.values()))
                        rows.append(row)
    return rows


def make_references(study):
    # One common CPU oracle is intentional: only CuPy varies and all CPU packages
    # have already been checked for exact equality by verify().
    verify(study)
    home, python, bundle = paths(study, VERSIONS[-1])
    capture([python, __file__, '--study', study, '--references', VERSIONS[-1]], home/'references.log')
    names = [f'ref_{p}_{m}_{b}.json' for p in PROFILES for m in ('distinct', 'fixed') for b in (2, 54)]
    for name in names:
        source = bundle/'tmp/paper_draft'/name
        for version in VERSIONS[:-1]:
            shutil.copy2(source, paths(study, version)[2]/'tmp/paper_draft'/name)
        values = [json.loads((paths(study, v)[2]/'tmp/paper_draft'/name).read_text(encoding='utf-8')) for v in VERSIONS]
        if any(value != values[0] for value in values):
            raise RuntimeError('Reference mismatch: '+name)
    save(Path(study)/'reference_provenance.json', dict(oracle_cupy_environment=VERSIONS[-1],
         oracle='CPU argon2-cffi23.1.0/bindings26.1.0; no GPU used to derive expected outputs',
         sha256={name:digest(bundle/'tmp/paper_draft'/name) for name in names}))


def reference_worker(study, version):
    _, _, bundle = paths(study, version)
    sys.path.insert(0, str(bundle/'tmp/paper_draft'))
    import rebenchmark as core
    for profile in PROFILES:
        for mode in ('distinct', 'fixed'):
            for batch in (2, 54):
                passwords, salts = core.inputs(batch, mode)
                save(core.D/f'ref_{profile}_{mode}_{batch}.json',
                     [x.hex() for x in core.reference(passwords, salts, core.PROFILES[profile])])


def run_cell(study, cell, output, functional, args):
    _, python, bundle = paths(study, cell['cupy'])
    memory = 131072 if cell['profile'] == 'threema' else 65536
    before = smi() if functional else idle(args.idle_timeout, int(cell['batch']*memory/1024*1.1+256))
    target = output/(cell['id']+'.worker.json')
    capture([python, '-u', __file__, '--study', study, '--worker', cell['cupy'], '--worker-args', '--worker-output', target,
             '--profile', cell['profile'], '--mode', cell['mode'], '--batch', cell['batch'],
             '--config', cell['config'], '--session', cell['session']],
            output/(cell['id']+'.log'), timeout=args.worker_timeout)
    row = json.loads(target.read_text(encoding='utf-8'))
    if (not row.get('correct') or row['checked_calls'] != 7 or row['checked_candidates'] != cell['batch']
            or len(row['samples_seconds']) != 5 or row['cupy'] != cell['cupy'] or row['cuda_runtime'] != 12090
            or not all(isinstance(t, (float, int)) and 0 < t < float('inf') for t in row['samples_seconds'])):
        raise RuntimeError('Worker verification incomplete')
    time.sleep(.5)
    after = smi()
    if not functional and int(after['used_mib']) >= 3400:
        raise RuntimeError('Post-worker GPU memory interference; measurement excluded')
    return dict(measurement=row, gpu_before=before, gpu_after=after)


def summaries(result, out):
    grouped = {}
    for row in result['rows']:
        if row['status'] == 'ok':
            key = tuple(row[k] for k in ('cupy', 'profile', 'mode', 'config'))
            grouped.setdefault(key, []).append(row)
    summary = []
    for key, rows in grouped.items():
        samples = [t for r in rows for t in r['measurement']['samples_seconds']]
        session_rates = [r['batch']/st.median(r['measurement']['samples_seconds']) for r in rows]
        summary.append(dict(zip(('cupy', 'profile', 'mode', 'config'), key),
                            sessions=len(rows), samples=len(samples), median_seconds=st.median(samples),
                            candidates_per_second=54/st.median(samples),
                            cv_percent=100*st.stdev(samples)/st.mean(samples),
                            session_cv_percent=100*st.stdev(session_rates)/st.mean(session_rates) if len(rows)>1 else None,
                            session_rates=session_rates, complete=len(rows)==3))
    result['summary'] = summary
    if summary:
        with (out/'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    comparisons = []
    for row in summary:
        base = next((b for b in summary if b['cupy']==VERSIONS[0] and all(b[k]==row[k] for k in ('profile','mode','config'))), None)
        peers = [p for p in summary if all(p[k]==row[k] for k in ('cupy','profile','mode'))]
        comparisons.append(dict(cupy=row['cupy'], profile=row['profile'], mode=row['mode'], config=row['config'],
             candidates_per_second=row['candidates_per_second'],
             relative_to_14_0_0=row['candidates_per_second']/base['candidates_per_second'] if base else None,
             loss_to_best_percent=100*(1-row['candidates_per_second']/max(p['candidates_per_second'] for p in peers)),
             comparison_complete=bool(base and base['complete'] and len(peers)==5 and all(p['complete'] for p in peers))))
    if comparisons:
        with (out/'comparisons.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)


def run(study, functional, args):
    study = Path(study)
    output = study/('functional' if functional else 'performance')
    path = output/'results.json'
    environments = verify(study)
    if not functional:
        validation = json.loads((study/'functional/results.json').read_text(encoding='utf-8'))
        if not validation['complete'] or validation['environments'] != environments:
            # Ignore ephemeral GPU use/temperature and Python executable paths when comparing probes.
            def stable(data):
                return {v: {k: value for k, value in e.items() if k not in ('gpu',)} |
                        {'gpu': {k:e['gpu'][k] for k in ('uuid','driver','name','total_mib')}} for v,e in data.items()}
            if not validation['complete'] or stable(validation['environments']) != stable(environments):
                raise RuntimeError('Complete functional validation under the same environment is required')
        try:
            idle(args.idle_timeout, int(54*128*1.1+256))
        except (TimeoutError, MemoryError) as error:
            save(study/'performance_gate.json', dict(ready=False, error=str(error), gpu=smi(),
                 time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            print('GPU PERFORMANCE NOT STARTED:', error, flush=True)
            return 2
    plan = cells(functional)
    if args.resume:
        result = json.loads(path.read_text(encoding='utf-8'))
        # Probe state changes are not software/hardware changes.
        old = result['environments']
        for v in VERSIONS:
            fields = ('packages','python','cuda_runtime','cuda_driver','nvrtc','source_hashes',
                      'native_dll_hashes','source_manifest_sha256','controller_sha256')
            if any(old[v][k] != environments[v][k] for k in fields):
                raise RuntimeError('Resume requires unchanged experiment environment')
            for k in ('uuid','driver','name','total_mib'):
                if old[v]['gpu'][k] != environments[v]['gpu'][k]:
                    raise RuntimeError('Resume GPU mismatch')
        if result['plan'] != plan:
            raise RuntimeError('Resume plan mismatch')
    else:
        if output.exists():
            raise FileExistsError('Use --resume or a new study directory')
        output.mkdir(parents=True)
        result = dict(purpose='functional validation only, NOT performance' if functional else 'controlled CuPy version performance comparison',
                      created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), environments=environments,
                      plan=plan, rows=[], complete=False,
                      boundary='synchronized host Argon2id batch API; not pure fill kernel, not app end-to-end',
                      compilation='separate per-version cache; compilation/context preparation excluded from timed samples',
                      native_compiler='CUDA11.8 DLLs unchanged; CuPy runtime/NVRTC12.9 unchanged')
        result['idle_policy'] = dict(used_mib_below=3400, utilization_percent_below=10,
                                    consecutive_samples=5, interval_seconds=.5,
                                    note='stricter utilization gate than historical <50% policy; outside timed samples')
        save(path, result)
    if not functional:
        save(study/'performance_gate.json', dict(ready=True, gpu=smi(), time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    for cell in plan:
        old = next((r for r in result['rows'] if r['id']==cell['id']), None)
        if old and old['status']=='ok':
            continue
        if old:
            result['rows'].remove(old)
            result.setdefault('previous_failures', []).append(old)
        print('FUNCTIONAL' if functional else 'MEASURE', cell['id'], flush=True)
        started = time.monotonic()
        row = dict(cell)
        try:
            row.update(run_cell(study, cell, output, functional, args), status='ok')
            print('PASS' if functional else 'OK', cell['cupy'], cell['profile'], cell['mode'],
                  f'GPU #{cell["config"]}',
                  '' if functional else f'{row["measurement"]["candidates_per_second"]:.3f} candidates/s', flush=True)
        except Exception as error:
            row.update(status='failed', error=f'{type(error).__name__}: {error}')
            print('FAILED', row['error'], flush=True)
        row['wall_seconds_with_preparation'] = time.monotonic()-started
        result['rows'].append(row)
        result['complete'] = len(result['rows'])==len(plan) and all(r['status']=='ok' for r in result['rows'])
        result['checked_outputs'] = sum(r['batch']*7 for r in result['rows'] if r['status']=='ok')
        if not functional:
            summaries(result, output)
        save(path, result)
        if row['status'] != 'ok':
            # Fail fast avoids repeating a common failure across all versions/profiles.
            return 2
    print('COMPLETE', result['complete'], len(result['rows']), '/', len(plan), flush=True)
    return 0 if result['complete'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--make-references', action='store_true')
    parser.add_argument('--functional', action='store_true')
    parser.add_argument('--performance', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--idle-timeout', type=int, default=30)
    parser.add_argument('--worker-timeout', type=int, default=900)
    parser.add_argument('--probe', choices=VERSIONS, help=argparse.SUPPRESS)
    parser.add_argument('--references', choices=VERSIONS, help=argparse.SUPPRESS)
    parser.add_argument('--worker', choices=VERSIONS, help=argparse.SUPPRESS)
    parser.add_argument('--worker-args', nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '0'):
        raise RuntimeError('Do not remap GPU devices')
    if args.probe:
        configure_cuda(args.study, args.probe)
        home, python, bundle = paths(args.study, args.probe)
        return probe(python, bundle, home/'environment.json')
    if args.worker:
        configure_cuda(args.study, args.worker)
        import runpy
        worker = paths(args.study, args.worker)[2]/'tmp/paper_draft/rebenchmark.py'
        sys.argv = [str(worker), *(args.worker_args or [])]
        sys.path.insert(0, str(worker.parent))
        runpy.run_path(str(worker), run_name='__main__')
        return 0
    if args.references:
        return reference_worker(args.study, args.references)
    if args.plan:
        print(json.dumps(cells(args.functional), indent=2))
    if args.prepare:
        prepare(args.study)
    if args.verify:
        environments = verify(args.study)
        save(args.study/'environments_verified.json', environments)
        print('VERIFIED: only CuPy differs; Python/NumPy/runtime/NVRTC/sources/DLLs fixed')
    if args.make_references:
        make_references(args.study)
    if args.functional or args.performance:
        return run(args.study, args.functional, args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
