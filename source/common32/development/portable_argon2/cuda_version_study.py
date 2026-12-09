"""Controlled CUDA build/runtime-stack study; original Argon2 worker unchanged."""
from __future__ import annotations

import argparse
import ctypes
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import runpy
import statistics as st
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import cupy_version_study as common
from build_cuda_comparison import CONFIG, HOME, ROOT

VERSIONS = ('12.9','13.2')
PROFILES = common.PROFILES
_DLL_HANDLES = []


def configure(version):
    sdk = CONFIG[version]['sdk']
    os.environ['CUDA_PATH'] = str(sdk)
    directories = [sdk/'bin',sdk/'bin/x64',sdk/'nvvm/bin']
    for directory in directories:
        if directory.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
    os.environ['PATH'] = os.pathsep.join(str(p) for p in directories if p.is_dir())+os.pathsep+os.environ.get('PATH','')
    os.environ['CUPY_CACHE_DIR'] = str(HOME/('probe129' if version=='12.9' else 'probe132'))
    sys.dont_write_bytecode = True


def loaded_modules(version):
    kernel32 = ctypes.WinDLL('kernel32',use_last_error=True)
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint]
    kernel32.GetModuleFileNameW.restype = ctypes.c_uint
    names = ('cudart64_12.dll','nvrtc64_120_0.dll') if version=='12.9' else ('cudart64_13.dll','nvrtc64_130_0.dll')
    modules = {}
    for name in names:
        handle = kernel32.GetModuleHandleW(name)
        if not handle:
            if name.startswith('cudart'):
                modules[name] = dict(loaded=False,reason='Native runtime is statically linked; CuPy also embeds its runtime')
                continue
            raise RuntimeError('Required CUDA module not loaded: '+name)
        buffer = ctypes.create_unicode_buffer(32768)
        if not kernel32.GetModuleFileNameW(handle,buffer,len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
        expected = next((p for p in (CONFIG[version]['sdk']/'bin').rglob(name)),None)
        if expected is None or common.digest(buffer.value)!=common.digest(expected):
            raise RuntimeError('Loaded CUDA binary differs from configured SDK: '+buffer.value)
        modules[name] = dict(path=buffer.value,sha256=common.digest(buffer.value))
    return modules


def probe(version):
    import sysconfig
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    config = CONFIG[version]
    bundle = config['bundle']
    expected_runtime = 12090 if version=='12.9' else 13020
    if sys.version_info[:3]!=(3,14,7) or sys.maxsize<=2**32 or sysconfig.get_config_var('Py_GIL_DISABLED'):
        raise RuntimeError('Python 3.14.7 x64 regular build required')
    if cp.__version__!='14.2.0' or cp.cuda.runtime.runtimeGetVersion()!=expected_runtime or list(nvrtc.getVersion())!=list(map(int,version.split('.'))):
        raise RuntimeError('CuPy/runtime/NVRTC stack mismatch')
    manifest = json.loads((bundle/'MANIFEST.json').read_text(encoding='utf-8'))
    if not all(common.digest(bundle/n)==h for n,h in manifest.items()):
        raise RuntimeError('Frozen source manifest mismatch')
    packages = {d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions()}
    for line in (bundle/'requirements.txt').read_text(encoding='utf-8').splitlines():
        if line and not line.startswith('#'):
            name,expected = line.split('==')
            if packages.get(name)!=expected:
                raise RuntimeError('Pinned dependency mismatch: '+name)
    build = json.loads((bundle/'build_logs/build_info.json').read_text(encoding='utf-8'))
    native = {}
    native_runtimes = {}
    libraries = []
    if build['runtime_linkage']!='static' or common.digest(config['sdk']/'lib/x64/cudart_static.lib')!=build['runtime_library_sha256']:
        raise RuntimeError('Native static runtime linkage mismatch')
    for label,entry in build['dlls'].items():
        path = (bundle/'tmp/paper_draft'/entry['path']).resolve()
        if common.digest(path)!=entry['sha256']:
            raise RuntimeError('Native build changed: '+label)
        libraries.append(ctypes.CDLL(str(path)))
        diagnostic = libraries[-1].ihada_argon2_gpu_runtime_version
        diagnostic.argtypes = []
        diagnostic.restype = ctypes.c_int
        native_runtimes[label] = diagnostic()
        if native_runtimes[label]!=expected_runtime:
            raise RuntimeError('Native CUDA runtime version mismatch: '+label)
        native[label] = entry['sha256']
    array = cp.zeros(1,dtype=cp.uint32)
    kernel = cp.RawKernel('extern "C" __global__ void stack_probe(unsigned int* p){p[0]=123u;}','stack_probe')
    kernel((1,),(1,),(array,))
    cp.cuda.runtime.deviceSynchronize()
    if int(array.get()[0])!=123:
        raise RuntimeError('NVRTC kernel probe mismatch')
    data = dict(cuda=version,python=sys.version,cupy=cp.__version__,packages=packages,
                runtime=cp.cuda.runtime.runtimeGetVersion(),nvrtc=list(nvrtc.getVersion()),
                driver_api=cp.cuda.runtime.driverGetVersion(),gpu=common.smi(),
                loaded_cuda_modules=loaded_modules(version),native_dll_hashes=native,native_runtime_versions=native_runtimes,build=build,
                sources={n:h for n,h in manifest.items() if n!='requirements.txt'},
                source_manifest_sha256=common.digest(bundle/'MANIFEST.json'),
                controller_sha256=common.digest(__file__),common_controller_sha256=common.digest(common.__file__))
    common.save(HOME/('environment129.json' if version=='12.9' else 'environment132.json'),data)


def stable(environments):
    result = {}
    for version,data in environments.items():
        result[version] = {k:v for k,v in data.items() if k!='gpu'}
        result[version]['gpu'] = {k:data['gpu'][k] for k in ('uuid','driver','name','total_mib')}
    return result


def verify():
    environments = {}
    for version in VERSIONS:
        output = HOME/('environment129.json' if version=='12.9' else 'environment132.json')
        common.capture([CONFIG[version]['python'],__file__,'--probe',version],HOME/('probe129.log' if version=='12.9' else 'probe132.log'))
        environments[version] = json.loads(output.read_text(encoding='utf-8'))
    first,second = (environments[v] for v in VERSIONS)
    for field in ('python','cupy','driver_api','sources','controller_sha256','common_controller_sha256'):
        if first[field]!=second[field]:
            raise RuntimeError('Uncontrolled field differs: '+field)
    for field in ('cl','msvc','windows_sdk','cmake','architecture','flags','runtime_linkage','common_adaptations'):
        if first['build'][field]!=second['build'][field]:
            raise RuntimeError('Non-CUDA build setting differs: '+field)
    def fixed(packages):
        return {k:v for k,v in packages.items() if not k.startswith(('cupy-','nvidia-cuda-'))}
    if fixed(first['packages'])!=fixed(second['packages']):
        raise RuntimeError('Non-CUDA package drift')
    for field in ('uuid','driver','name','total_mib'):
        if first['gpu'][field]!=second['gpu'][field]:
            raise RuntimeError('GPU/driver mismatch: '+field)
    return environments


def plan(functional=False):
    rows = []
    for session in range(1 if functional else 4):
        versions = VERSIONS if session%2==0 else VERSIONS[::-1]
        order = list(range(1,6))
        shift = session%5
        order = order[shift:]+order[:shift]
        if session%2:
            order.reverse()
        for version in versions:
            for profile in PROFILES:
                for mode in ('distinct','fixed'):
                    for config in order:
                        cell = dict(cuda=version,profile=profile,mode=mode,batch=2 if functional else 54,
                                    config=config,session=session)
                        cell['id'] = f'{len(rows):03d}_'+'_'.join(map(str,cell.values()))
                        rows.append(cell)
    return rows


def clock_state():
    proc = subprocess.run(['nvidia-smi','--query-gpu=clocks.current.graphics,clocks.current.memory,power.draw,power.limit,pstate',
                           '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    return dict(zip(('graphics_mhz','memory_mhz','power_w','power_limit_w','pstate'),
                    [v.strip() for v in proc.stdout.strip().split(',')]))


def run_cell(cell,out,args,functional):
    memory = 128 if cell['profile']=='threema' else 64
    before = common.smi() if functional else common.idle(args.idle_timeout,int(cell['batch']*memory*1.1+256))
    clocks_before = clock_state()
    target = out/(cell['id']+'.worker.json')
    common.capture([CONFIG[cell['cuda']]['python'],'-u',__file__,'--worker',cell['cuda'],'--worker-args',
                    '--worker-output',target,'--profile',cell['profile'],'--mode',cell['mode'],
                    '--batch',cell['batch'],'--config',cell['config'],'--session',cell['session']],
                   out/(cell['id']+'.log'),timeout=args.worker_timeout)
    result = json.loads(target.read_text(encoding='utf-8'))
    expected_runtime = 12090 if cell['cuda']=='12.9' else 13020
    if (not result.get('correct') or result['checked_calls']!=7 or result['checked_candidates']!=cell['batch']
            or len(result['samples_seconds'])!=5 or result['cupy']!='14.2.0' or result['cuda_runtime']!=expected_runtime
            or not all(0<t<float('inf') for t in result['samples_seconds'])):
        raise RuntimeError('Incomplete or incorrect worker result')
    time.sleep(.5)
    after = common.smi()
    if not functional and int(after['used_mib'])>=3400:
        raise RuntimeError('Post-worker memory interference, row excluded')
    return dict(measurement=result,gpu_before=before,gpu_after=after,
                clocks_before=clocks_before,clocks_after=clock_state())


def summarize(result,out):
    import csv
    groups = {}
    for row in result['rows']:
        if row['status']=='ok':
            key = tuple(row[k] for k in ('cuda','profile','mode','config'))
            groups.setdefault(key,[]).append(row)
    summary = []
    for key,rows in groups.items():
        times = [t for row in rows for t in row['measurement']['samples_seconds']]
        rates = [54/st.median(row['measurement']['samples_seconds']) for row in rows]
        summary.append(dict(zip(('cuda','profile','mode','config'),key),sessions=len(rows),samples=len(times),
                            candidates_per_second=54/st.median(times),median_seconds=st.median(times),
                            cv_percent=100*st.stdev(times)/st.mean(times),session_rates=rates,
                            session_cv_percent=100*st.stdev(rates)/st.mean(rates) if len(rates)>1 else None,
                            complete=len(rows)==4))
    result['summary'] = summary
    if summary:
        with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)


def run(args):
    functional = args.functional
    environments = verify()
    if not functional:
        validation = json.loads((HOME/'functional/results.json').read_text(encoding='utf-8'))
        if not validation['complete'] or stable(validation['environments'])!=stable(environments):
            raise RuntimeError('Complete functional validation in the same environment is required')
        try:
            common.idle(args.idle_timeout,int(54*128*1.1+256))
        except (TimeoutError,MemoryError) as error:
            common.save(HOME/'performance_gate.json',dict(ready=False,error=str(error),gpu=common.smi()))
            print('PERFORMANCE NOT STARTED:',error,flush=True)
            return 2
    out = HOME/('functional' if functional else 'performance')
    path = out/'results.json'
    cells = plan(functional)
    if args.resume:
        result = json.loads(path.read_text(encoding='utf-8'))
        if stable(result['environments'])!=stable(environments) or result['plan']!=cells:
            raise RuntimeError('Resume environment or plan mismatch')
    else:
        if out.exists():
            raise FileExistsError('Use --resume or preserve existing results elsewhere')
        out.mkdir(parents=True)
        result = dict(purpose='functional only; no timing evidence' if functional else 'CUDA12.9/13.2 build and runtime-stack comparison',
                      created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),environments=environments,plan=cells,rows=[],complete=False,
                      boundary='synchronized host KDF batch API; not pure fill kernel or application end-to-end',
                      protocol='same profiles/inputs/worker, 2 warmups + 5 timings, 4 sessions balanced AB/BA/AB/BA',
                      idle_policy=dict(used_mib_below=3400,utilization_below=10,consecutive_samples=5,interval_seconds=.5),
                      scope='CUDA-related CuPy build, NVRTC, SDK headers and rebuilt native DLLs vary together; not nvcc-only effect')
        common.save(path,result)
    if not functional:
        common.save(HOME/'performance_gate.json',dict(ready=True,gpu=common.smi()))
    for cell in cells:
        old = next((row for row in result['rows'] if row['id']==cell['id']),None)
        if old and old['status']=='ok':
            continue
        if old:
            result['rows'].remove(old)
            result.setdefault('previous_failures',[]).append(old)
        print('FUNCTIONAL' if functional else 'MEASURE',cell['id'],flush=True)
        row = dict(cell)
        started = time.monotonic()
        try:
            row.update(run_cell(cell,out,args,functional),status='ok')
            print('PASS' if functional else 'OK',cell['cuda'],cell['profile'],cell['mode'],f'GPU #{cell["config"]}',
                  '' if functional else f'{row["measurement"]["candidates_per_second"]:.3f} candidates/s',flush=True)
        except Exception as error:
            row.update(status='failed',error=f'{type(error).__name__}: {error}')
            print('FAILED',row['error'],flush=True)
        row['wall_seconds_including_preparation'] = time.monotonic()-started
        result['rows'].append(row)
        result['complete'] = len(result['rows'])==len(cells) and all(row['status']=='ok' for row in result['rows'])
        result['checked_outputs'] = sum(row['batch']*7 for row in result['rows'] if row['status']=='ok')
        if not functional:
            summarize(result,out)
        common.save(path,result)
        if row['status']!='ok':
            return 2
    print('COMPLETE',result['complete'],len(result['rows']),'/',len(cells),flush=True)
    return 0 if result['complete'] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--functional',action='store_true')
    parser.add_argument('--performance',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--idle-timeout',type=int,default=30)
    parser.add_argument('--worker-timeout',type=int,default=900)
    parser.add_argument('--probe',choices=VERSIONS,help=argparse.SUPPRESS)
    parser.add_argument('--worker',choices=VERSIONS,help=argparse.SUPPRESS)
    parser.add_argument('--worker-args',nargs=argparse.REMAINDER,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES','') not in ('','0'):
        raise RuntimeError('Do not remap GPU devices')
    if args.probe:
        configure(args.probe)
        return probe(args.probe)
    if args.worker:
        configure(args.worker)
        worker = CONFIG[args.worker]['bundle']/'tmp/paper_draft/rebenchmark.py'
        sys.path.insert(0,str(worker.parent))
        sys.argv = [str(worker),*(args.worker_args or [])]
        runpy.run_path(str(worker),run_name='__main__')
        return 0
    if args.plan:
        print(json.dumps(plan(args.functional),indent=2))
    if args.verify:
        environments = verify()
        common.save(HOME/'environments_verified.json',environments)
        print('VERIFIED: same Python/CuPy source version/MSVC/sources/driver; matched CUDA12.9/13.2 stacks')
    if args.functional or args.performance:
        return run(args)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
