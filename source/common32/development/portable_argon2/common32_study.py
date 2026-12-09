"""Pinned two-PC protocol: 150 main + 25 actual-salt checks, batch 32, five sessions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics as st
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from vs2026_environment import ROOT, configure, runtime_bootstrap

configure()
HERE=Path(__file__).resolve().parent
BASE=ROOT/'output/v26/full'
RUNTIME=ROOT/'output/v26/cv/environments/14.2.0/runtime'
DEFAULT=ROOT/'output/common32_20261105'
BASE_MANIFEST='8cfe418ff4c2a5fb8a2d4a747a8917fcff43b1474102fc19f200d17a82d32a6a'
PROFILES={
    'private_photo_vault':dict(memory_cost=65536,time_cost=5,parallelism=4),
    'threema':dict(memory_cost=131072,time_cost=8,parallelism=1),
    'lunacam':dict(memory_cost=65536,time_cost=3,parallelism=1),
}
IDLE=dict(used_mib_below=3400,utilization_percent_below=10,
          consecutive_samples=5,interval_seconds=.5)
_DLL_HANDLES=[]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def protocol():
    return dict(id='common32-v1',batch=32,sessions=5,warmups=2,timed_calls=5,
        profiles=PROFILES,primary_salts=['fixed16','candidate_specific16'],
        supplemental='Private Photo Vault fixed 32-byte salt; separately labelled',
        main_rows=150,supplemental_rows=25,functional_rows=35,functional_batch=2,
        own_implementation_batch_policy='explicit supported batch scope for every worker',
        idle_policy=IDLE,boundary='synchronized host KDF batch API after preparation; '
        'H2D/D2H and implementation initialization/finalization included; '
        'first context/JIT/reference-index preparation excluded',
        software='Python3.14.7 NumPy2.4.4 CuPy14.2.0 runtime/NVRTC12.9; '
        'native CUDA11.8.89 dynamic cudart, MSVCv142/SDK22621; no version sweep')


def plan(functional=False):
    cells=[]
    profiles=list(PROFILES)
    for session in range(1 if functional else 5):
        ordered=profiles[session%3:]+profiles[:session%3]
        configs=list(range(1,6));configs=configs[session:]+configs[:session]
        modes=['fixed','distinct'] if session%2==0 else ['distinct','fixed']
        groups=[('main',p,m) for p in ordered for m in modes]
        groups += [('actual_salt','private_photo_vault','fixed32')]
        for phase,profile,mode in groups:
            for config in configs:
                cell=dict(phase=phase,profile=profile,mode=mode,batch=2 if functional else 32,
                          config=config,session=session)
                cell['id']=f'{len(cells):03d}_{phase}_{profile}_{mode}_b{cell["batch"]}_g{config}_s{session}'
                cells.append(cell)
    return cells


def child_environment(study):
    env={k.upper():v for k,v in os.environ.items()}
    nvidia=RUNTIME/'Lib/site-packages/nvidia'
    native=Path(env['ARGON2_NATIVE_CUDA_BIN'])
    env['CUDA_PATH']=str(nvidia/'cuda_runtime')
    env['PATH']=os.pathsep.join(map(str,[nvidia/'cuda_runtime/bin',nvidia/'cuda_nvrtc/bin',native]))+os.pathsep+env.get('PATH','')
    env['CUPY_CACHE_DIR']=str(Path(study)/'kernel_cache')
    env['PYTHONIOENCODING']='utf-8'
    return env


def prepare_environment():
    import portable_cuda_runner as portable
    from build_cuda_comparison import developer_environment
    developer_environment()
    if not portable.BASE.exists():portable.extract_verified(portable.BASE_ZIP,portable.BASE)
    portable.verify_sources()
    if not (RUNTIME/'python.exe').exists():
        import zipfile
        RUNTIME.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(portable.EMBED) as z:
            for name in z.namelist():
                if not (RUNTIME/name).resolve().is_relative_to(RUNTIME.resolve()):raise RuntimeError('Unsafe Python ZIP path')
            z.extractall(RUNTIME)
    (RUNTIME/'python314._pth').write_text('python314.zip\n.\nLib/site-packages\nimport site\n',encoding='utf-8')
    if not (RUNTIME/'Lib/site-packages/cupy').exists():
        subprocess.run([sys.executable,'-m','pip','--python',str(RUNTIME/'python.exe'),'install',
            '--only-binary=:all:','--disable-pip-version-check','-r',str(HERE/'requirements-py314.txt')],check=True)
    runtime_bootstrap(RUNTIME)
    import vs2026_full_retest as full
    if not (BASE/'build_logs/build_info.json').exists():full.prepare()
    print('COMMON32 BASE READY. CUDA13 and other CuPy versions are not required for this protocol.',flush=True)


def load_core(study):
    sys.path.insert(0,str(BASE))
    import full_suite as suite
    if sha(BASE/'MANIFEST.json')!=BASE_MANIFEST:raise RuntimeError('Unexpected frozen baseline manifest')
    suite.verify_sources()
    core=suite.core
    if any(core.PROFILES[p]!=PROFILES[p] for p in PROFILES):raise RuntimeError('Profile changed')
    core.D=Path(study)/'references'
    os.environ['CUPY_CACHE_DIR']=str(Path(study)/'kernel_cache')
    return suite,core


def smi():
    query='name,uuid,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu'
    p=subprocess.run(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],
                     capture_output=True,text=True,check=True)
    lines=p.stdout.strip().splitlines()
    if len(lines)!=1:raise RuntimeError('Exactly one physical NVIDIA GPU is required')
    values=[x.strip() for x in next(csv.reader(lines))]
    return dict(zip(('name','uuid','driver','total_mib','used_mib','utilization','temperature'),values))


def probe(study):
    import sysconfig
    if sys.version_info[:3]!=(3,14,7) or sys.maxsize<=2**32 or sysconfig.get_config_var('Py_GIL_DISABLED'):
        raise RuntimeError('Python3.14.7 x64 regular GIL build required')
    packages={d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions()}
    required={}
    for line in (HERE/'requirements-py314.txt').read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):continue
        name,version=line.split('==');required[name]=version
        if packages.get(name)!=version:raise RuntimeError(f'{name}: expected {version}, found {packages.get(name)}')
    suite,core=load_core(study)
    info=json.loads((BASE/'build_logs/build_info.json').read_text(encoding='utf-8'))
    if info['msvc']!='14.29.30133' or info['windows_sdk'].rstrip('\\')!='10.0.22621.0' or '19.29.30159' not in info['compiler_banner']:
        raise RuntimeError('Baseline host build differs from the pinned protocol')
    if '11.8.89' not in info['nvcc'] or 'dynamic cudart' not in info['runtime_linkage']:
        raise RuntimeError('Baseline CUDA build differs from the protocol')
    dlls={}
    for name,row in info['dlls'].items():
        path=(BASE/'tmp/paper_draft'/row['path']).resolve()
        if sha(path)!=row['sha256']:raise RuntimeError('Native DLL changed: '+name)
        dlls[name]=dict(path=str(path),sha256=sha(path))
    import ctypes
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    if cp.cuda.runtime.runtimeGetVersion()!=12090 or list(nvrtc.getVersion())!=[12,9]:raise RuntimeError('CUDA runtime/NVRTC mismatch')
    libraries=[ctypes.CDLL(v['path']) for v in dlls.values()]
    array=cp.zeros(1,dtype=cp.uint32)
    kernel=cp.RawKernel('extern "C" __global__ void check(unsigned int* x){x[0]=123u;}','check')
    kernel((1,),(1,),(array,));cp.cuda.runtime.deviceSynchronize()
    if int(array.get()[0])!=123:raise RuntimeError('NVRTC output mismatch')
    props=cp.cuda.runtime.getDeviceProperties(0)
    def prop(k):return props[k] if k in props else props[k.encode()]
    architecture=str(prop('major'))+str(prop('minor'))
    if info['architecture']!=architecture:raise RuntimeError('Native architecture differs from the GPU')
    kernel32=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel32.GetModuleHandleW.argtypes=[ctypes.c_wchar_p];kernel32.GetModuleHandleW.restype=ctypes.c_void_p
    kernel32.GetModuleFileNameW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_uint];kernel32.GetModuleFileNameW.restype=ctypes.c_uint
    loaded={}
    expected_paths={
        'cudart64_12.dll':RUNTIME/'Lib/site-packages/nvidia/cuda_runtime/bin/cudart64_12.dll',
        'nvrtc64_120_0.dll':RUNTIME/'Lib/site-packages/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll',
        'cudart64_110.dll':Path(os.environ['ARGON2_NATIVE_CUDA_BIN'])/'cudart64_110.dll'}
    for name,expected in expected_paths.items():
        handle=kernel32.GetModuleHandleW(name)
        if not handle:
            if name=='cudart64_12.dll':
                loaded[name]=dict(loaded=False,expected_binary_sha256=sha(expected));continue
            raise RuntimeError('Required DLL not loaded: '+name)
        buf=ctypes.create_unicode_buffer(32768)
        if not kernel32.GetModuleFileNameW(handle,buf,len(buf)):raise ctypes.WinError(ctypes.get_last_error())
        if sha(buf.value)!=sha(expected):raise RuntimeError('Unexpected loaded CUDA binary: '+buf.value)
        loaded[name]=dict(path=buf.value,sha256=sha(buf.value),loaded=True)
    environment=dict(os=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count(),
        python=sys.version,python_executable=sys.executable,packages=packages,required_packages=required,
        cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),nvrtc=list(nvrtc.getVersion()),
        cuda_driver=cp.cuda.runtime.driverGetVersion(),gpu=smi(),architecture=architecture,
        multiprocessors=int(prop('multiProcessorCount')),build_info=info,native_dlls=dlls,loaded_cuda_dlls=loaded,
        source_manifest_sha256=sha(BASE/'MANIFEST.json'),
        controllers={n:sha(HERE/n) for n in ('common32_study.py','vs2026_environment.py','build_cuda_comparison.py')})
    return environment


def stable_environment(env):
    return {k:v for k,v in env.items() if k!='gpu'}|{'gpu':{k:env['gpu'][k] for k in ('uuid','driver','name','total_mib')}}


def references(study,environment):
    _,core=load_core(study)
    directory=Path(study)/'references';directory.mkdir(parents=True,exist_ok=True)
    paths={k:v['path'] for k,v in environment['native_dlls'].items()}
    target=directory/'variant_dlls.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=paths:raise RuntimeError('Reference DLL paths changed')
    save(target,paths)
    hashes={}
    groups=list(dict.fromkeys((c['profile'],c['mode']) for c in plan()))
    for profile,mode in groups:
        for batch in (2,32):
            name=f'ref_{profile}_{mode}_{batch}.json';p=directory/name
            passwords,salts=core.inputs(batch,mode)
            value=[x.hex() for x in core.reference(passwords,salts,PROFILES[profile])]
            if p.exists() and json.loads(p.read_text(encoding='utf-8'))!=value:raise RuntimeError('CPU oracle changed: '+name)
            if not p.exists():save(p,value)
            hashes[name]=sha(p)
            print('CPU REFERENCE',profile,mode,'batch',batch,flush=True)
    provenance=dict(oracle='CPU argon2-cffi23.1.0/bindings26.1.0; Argon2id v1.3, 32-byte output',
        sha256=hashes,source_manifest_sha256=environment['source_manifest_sha256'])
    p=Path(study)/'reference_provenance.json'
    if p.exists() and json.loads(p.read_text(encoding='utf-8'))!=provenance:raise RuntimeError('Oracle provenance changed')
    save(p,provenance)
    return provenance


def idle(timeout,required_mib):
    deadline=time.monotonic()+timeout;series=[];last=None
    while time.monotonic()<deadline:
        last=smi()
        free=int(last['total_mib'])-int(last['used_mib'])
        if int(last['total_mib'])<required_mib:raise MemoryError(f'Total VRAM below {required_mib} MiB; batch is fixed at 32')
        ready=int(last['used_mib'])<IDLE['used_mib_below'] and int(last['utilization'])<IDLE['utilization_percent_below'] and free>=required_mib
        series=series+[last] if ready else []
        if len(series)==IDLE['consecutive_samples']:return dict(state=last,samples=series,required_free_mib=required_mib)
        time.sleep(IDLE['interval_seconds'])
    raise TimeoutError('GPU idle/free-memory gate not met; no policy relaxation. Last state: '+json.dumps(last))


def validate_measurement(row,cell):
    for k in ('profile','mode','batch','config','session'):
        if row.get(k)!=cell[k]:raise RuntimeError('Worker identity mismatch: '+k)
    if not row.get('correct') or row.get('checked_calls')!=7 or row.get('checked_candidates')!=cell['batch']:
        raise RuntimeError('Incomplete CPU-output checks')
    for key,count in (('samples_seconds',5),('warmup_seconds',2)):
        values=row.get(key,[])
        if len(values)!=count or not all(isinstance(v,(int,float)) and math.isfinite(v) and v>0 for v in values):
            raise RuntimeError('Invalid worker samples: '+key)
    if row.get('cupy')!='14.2.0' or row.get('cuda_runtime')!=12090:raise RuntimeError('Worker software drift')
    if cell['config']==1 and row.get('batch_policy')!='explicit-scope':raise RuntimeError('Own implementation batch scope missing')
    expected=cell['batch']/st.median(row['samples_seconds'])
    if not math.isclose(row['candidates_per_second'],expected,rel_tol=1e-10):raise RuntimeError('Throughput mismatch')


def run_cell(study,cell,output,functional,args):
    required=int(cell['batch']*PROFILES[cell['profile']]['memory_cost']/1024*1.1+256)
    gate=None if functional else idle(args.idle_timeout,required)
    target=output/(cell['id']+'.worker.json');log=output/(cell['id']+'.log')
    command=[RUNTIME/'python.exe','-u',Path(__file__).resolve(),'--study',study,'--worker',
        '--profile',cell['profile'],'--mode',cell['mode'],'--batch',cell['batch'],
        '--config',cell['config'],'--session',cell['session'],'--worker-output',target]
    with log.open('wb') as f:
        p=subprocess.run(list(map(str,command)),env=child_environment(study),stdout=f,stderr=subprocess.STDOUT,timeout=args.worker_timeout)
    if p.returncode:
        tail='\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-30:])
        raise RuntimeError(f'Worker exit {p.returncode}; {log}\n{tail}')
    row=json.loads(target.read_text(encoding='utf-8'));validate_measurement(row,cell)
    time.sleep(.5);after=smi()
    if not functional and int(after['used_mib'])>=IDLE['used_mib_below']:
        raise RuntimeError('Post-worker GPU memory interference; cell excluded')
    return dict(measurement=row,idle_gate=gate,gpu_after=after)


def summarize(result,out):
    groups={}
    for row in result['rows']:
        if row['status']!='ok':continue
        validate_measurement(row['measurement'],row)
        key=tuple(row[k] for k in ('phase','profile','mode','batch','config'))
        groups.setdefault(key,[]).append(row)
    summaries=[]
    for key,rows in groups.items():
        times=[t for r in rows for t in r['measurement']['samples_seconds']]
        rates=[r['measurement']['candidates_per_second'] for r in rows]
        summaries.append(dict(zip(('phase','profile','mode','batch','config'),key),
            sessions=len(rows),samples=len(times),candidates_per_second=key[3]/st.median(times),
            session_rates=rates,session_cv_percent=100*st.stdev(rates)/st.mean(rates) if len(rates)>1 else None,
            sample_cv_percent=100*st.stdev(times)/st.mean(times),complete=len(rows)==5))
    result['summary']=summaries
    if summaries:
        with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    ranks=[]
    for phase,profile,mode,batch in dict.fromkeys(tuple(s[k] for k in ('phase','profile','mode','batch')) for s in summaries):
        peers=[s for s in summaries if (s['phase'],s['profile'],s['mode'],s['batch'])==(phase,profile,mode,batch)]
        ranks.append(dict(phase=phase,profile=profile,mode=mode,batch=batch,
            descending_configs=[r['config'] for r in sorted(peers,key=lambda s:s['candidates_per_second'],reverse=True)],
            complete=len(peers)==5 and all(s['complete'] for s in peers)))
    save(out/'rankings.json',ranks)


def run(study,functional,args,environment,oracle):
    output=Path(study)/('functional' if functional else 'performance');path=output/'results.json'
    cells=plan(functional)
    if not functional:
        validation=json.loads((Path(study)/'functional/results.json').read_text(encoding='utf-8'))
        if not validation['complete'] or validation['protocol']!=protocol() or stable_environment(validation['environment'])!=stable_environment(environment):
            raise RuntimeError('Functional validation under the identical environment is required')
        idle(args.idle_timeout,int(32*128*1.1+256))
    if path.exists():
        if not args.resume:raise FileExistsError('Results already exist; use --resume or a new --study')
        result=json.loads(path.read_text(encoding='utf-8'))
        if (result['plan']!=cells or result['protocol']!=protocol() or result['oracle']!=oracle
            or stable_environment(result['environment'])!=stable_environment(environment)):
            raise RuntimeError('Resume requires identical protocol, environment, controller and CPU references')
        if len({r['id'] for r in result['rows']})!=len(result['rows']):raise RuntimeError('Duplicate result rows')
        for row in result['rows']:
            if row['id'] not in {c['id'] for c in cells}:raise RuntimeError('Unexpected result identity')
            if row['status']=='ok':validate_measurement(row['measurement'],row)
    else:
        output.mkdir(parents=True,exist_ok=False)
        result=dict(protocol=protocol(),purpose='functional validation only' if functional else 'common batch32 performance',
            environment=environment,oracle=oracle,plan=cells,rows=[],complete=False,
            created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        save(path,result)
    for cell in cells:
        previous=next((r for r in result['rows'] if r['id']==cell['id']),None)
        if previous and previous['status']=='ok':continue
        if previous:
            result['rows'].remove(previous);result.setdefault('previous_failures',[]).append(previous)
        print(('VALIDATE' if functional else 'MEASURE'),cell['id'],flush=True)
        started=time.monotonic();row=dict(cell)
        try:
            row.update(run_cell(study,cell,output,functional,args),status='ok')
        except Exception as error:
            row.update(status='failed',error=f'{type(error).__name__}: {error}')
        row['wall_seconds_with_preparation']=time.monotonic()-started
        result['rows'].append(row)
        result['complete']=len(result['rows'])==len(cells) and all(r['status']=='ok' for r in result['rows'])
        result['checked_outputs']=sum(r['batch']*7 for r in result['rows'] if r['status']=='ok')
        if not functional:summarize(result,output)
        save(path,result)
        count=sum(r['status']=='ok' for r in result['rows'])
        if row['status']!='ok':
            print('STOPPED',row['error'],flush=True);return 2
        print('PASS' if functional else 'OK',f'{count}/{len(cells)}',f'{row["measurement"]["candidates_per_second"]:.3f} candidates/s',flush=True)
    print('COMPLETE',result['complete'],len(result['rows']),'/',len(cells),flush=True)
    return 0


def report(study):
    study=Path(study);r=json.loads((study/'performance/results.json').read_text(encoding='utf-8'))
    if not r['complete'] or len(r['rows'])!=175 or r['checked_outputs']!=39200:raise RuntimeError('Common32 performance incomplete')
    if r['plan']!=plan() or r['protocol']!=protocol():raise RuntimeError('Report protocol mismatch')
    expected={c['id']:c for c in plan()}
    if len({row['id'] for row in r['rows']})!=175:raise RuntimeError('Duplicate result identities')
    if sum(row['batch']*7 for row in r['rows'] if row['status']=='ok')!=39200:raise RuntimeError('Output-check count mismatch')
    for row in r['rows']:
        if row['id'] not in expected or any(row.get(k)!=v for k,v in expected[row['id']].items()):raise RuntimeError('Report result identity mismatch')
        if row['status']!='ok':raise RuntimeError('Failed row')
        validate_measurement(row['measurement'],row)
        gate=row['idle_gate']
        if len(gate['samples'])!=5:raise RuntimeError('Incomplete idle gate')
        for state in gate['samples']:
            if int(state['used_mib'])>=3400 or int(state['utilization'])>=10 or int(state['total_mib'])-int(state['used_mib'])<gate['required_free_mib']:
                raise RuntimeError('Idle/free-memory gate was not met')
    summarize(r,study/'performance')
    env=r['environment']
    lines=['# Argon2id 공통 batch 32 측정 결과','','완료: 175/175 (주 실험 150, 실제 salt 보조 25)',
        'CPU 대조: 측정 중 39,200개 출력 검사. 별도 소규모 정답 검증은 functional/results.json에 보존.',
        '',f'GPU: {env["gpu"]["name"]}, driver {env["gpu"]["driver"]}, VRAM {env["gpu"]["total_mib"]} MiB',
        '',r['protocol']['boundary'],'','세션 내 반복과 독립 세션을 구분하여 기록하였다. 아래 순위는 중앙값의 순서이며 통계적 우열 확정이 아니다.',
        '','|구분|프로파일|salt|빠른 구성부터|','|---|---|---|---|']
    ranks=json.loads((study/'performance/rankings.json').read_text(encoding='utf-8'))
    for rank in ranks:lines.append('|'+ '|'.join((rank['phase'],rank['profile'],rank['mode'],' > '.join('#'+str(c) for c in rank['descending_configs'])))+'|')
    lines += ['','원시 결과: performance/results.json. 세션별 처리량: performance/summary.csv.',
        '기존 batch54, CUDA 구성 비교 및 타 PC 결과와 분리한 단일 PC의 공통 조건 측정이다.']
    (study/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit=dict(complete=True,rows=175,main=150,supplemental=25,checked_outputs=39200,
        results_sha256=sha(study/'performance/results.json'),protocol=r['protocol'])
    save(study/'audit.json',audit)
    print('REPORT COMPLETE',study/'report.md',flush=True)
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=DEFAULT)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--check-build-tools',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--functional-only',action='store_true')
    parser.add_argument('--idle-timeout',type=int,default=120)
    parser.add_argument('--worker-timeout',type=int,default=900)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--profile',choices=PROFILES,help=argparse.SUPPRESS)
    parser.add_argument('--mode',choices=['fixed','distinct','fixed32'],help=argparse.SUPPRESS)
    parser.add_argument('--batch',type=int,choices=[2,32],help=argparse.SUPPRESS)
    parser.add_argument('--config',type=int,choices=range(1,6),help=argparse.SUPPRESS)
    parser.add_argument('--session',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--worker-output',help=argparse.SUPPRESS)
    args=parser.parse_args();args.study=args.study.resolve()
    if args.plan:print(json.dumps(dict(protocol=protocol(),plan=plan()),indent=2));return 0
    if args.check_build_tools:
        from build_cuda_comparison import check_build_tools
        check_build_tools();return 0
    if args.prepare:prepare_environment()
    if args.report:report(args.study);return 0
    if not (args.run or args.worker):
        if args.prepare:return 0
        parser.error('Choose --prepare or --run')
    if Path(sys.executable).resolve()!= (RUNTIME/'python.exe').resolve():
        if not (RUNTIME/'python.exe').exists():raise RuntimeError('Run common32_study.py --prepare first')
        return subprocess.run([str(RUNTIME/'python.exe'),'-u',str(Path(__file__).resolve()),*sys.argv[1:]],env=child_environment(args.study)).returncode
    if args.worker:
        _,core=load_core(args.study)
        core.worker(args);return 0
    args.study.mkdir(parents=True,exist_ok=True)
    environment=probe(args.study);save(args.study/'environment_verified.json',environment)
    oracle=references(args.study,environment)
    code=run(args.study,True,args,environment,oracle)
    if code or args.functional_only:return code
    code=run(args.study,False,args,environment,oracle)
    if not code:report(args.study)
    return code


if __name__=='__main__':
    try:raise SystemExit(main())
    except (RuntimeError,OSError,subprocess.SubprocessError) as error:
        print('ERROR:',error,file=sys.stderr,flush=True);raise SystemExit(2)
