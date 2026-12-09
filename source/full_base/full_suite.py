"""One-command reproduction of the complete paper experiment matrix."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
_HASHCAT_VERIFIED=set()
sys.path.insert(0, str(ROOT/'tmp/paper_draft'))
import rebenchmark as core
from benchmark import save, smi


def plan():
    cells=[]
    for session in range(3):
        order=[1,2,3,4,5]
        order=order[session:]+order[:session]
        if session==1: order.reverse()
        for profile in core.ANCHORS:
            for mode in ['distinct','fixed']:
                for config in order:
                    cells.append(dict(phase='main',profile=profile,mode=mode,batch=54,config=config,session=session))
    conditions=[(p,32,'fixed') for p in ['m32768','lunacam','m131072','t1','t8','p2','p4']]
    conditions += [('lunacam',16,'fixed'),('private_photo_vault',54,'fixed32')]
    for profile,batch,mode in conditions:
        for config in range(1,6):
            cells.append(dict(phase='control',profile=profile,mode=mode,batch=batch,config=config,session=0))
    for profile in core.ANCHORS:
        cells.append(dict(phase='cpu',profile=profile,mode='fixed',batch=1,config=0,session=0))
    for profile in core.ANCHORS:
        for policy in ['accel54','auto']:
            for session in range(3):
                cells.append(dict(phase='hashcat',profile=profile,policy=policy,config=6,session=session))
    for index,cell in enumerate(cells):
        cell['id']=f'{index:03d}_'+ '_'.join(str(cell.get(k,'')) for k in ['phase','profile','mode','batch','config','policy','session'])
    return cells


def verify_sources():
    manifest=json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for relative,digest in manifest.items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Source manifest mismatch: '+relative)


def idle(timeout, required_mib=0):
    initial=smi()
    if int(initial['total_mib']) < required_mib:
        raise MemoryError(f'Required free VRAM estimate {required_mib} MiB exceeds total {initial["total_mib"]} MiB; batch unchanged')
    end=time.monotonic()+timeout
    count=0
    while time.monotonic()<end:
        state=smi()
        free=int(state['total_mib'])-int(state['used_mib'])
        ready=int(state['used_mib'])<3400 and int(state['utilization'])<50
        count=count+1 if ready else 0
        if count==3:
            if free<required_mib:
                raise MemoryError(f'Idle GPU has {free} MiB free, needs estimated {required_mib} MiB; batch unchanged')
            return state
        time.sleep(.5)
    raise TimeoutError('Original idle policy (<3400 MiB used, <50% GPU) / free-memory check failed; no policy change')


def capture(command, log, timeout, cwd=None):
    try:
        proc=subprocess.run([str(v) for v in command],cwd=cwd,capture_output=True,text=True,
                            encoding='utf-8',errors='replace',timeout=timeout)
    except subprocess.TimeoutExpired as error:
        log.write_text(str(error),encoding='utf-8')
        raise
    log.write_text(proc.stdout+'\n'+proc.stderr,encoding='utf-8')
    return proc


def run_gpu(cell,out,args):
    profile,mode,batch=cell['profile'],cell['mode'],cell['batch']
    required=int(batch*core.PROFILES[profile]['memory_cost']/1024*1.1+256)
    before=idle(args.idle_timeout,required)
    passwords,salts=core.inputs(batch,mode)
    ref=core.D/f'ref_{profile}_{mode}_{batch}.json'
    if not ref.exists(): save(ref,[v.hex() for v in core.reference(passwords,salts,core.PROFILES[profile])])
    target=out/(cell['id']+'.worker.json')
    cmd=[sys.executable,'-u',core.D/'rebenchmark.py','--worker-output',target,
         '--profile',profile,'--mode',mode,'--batch',batch,'--config',cell['config'],'--session',cell['session']]
    proc=capture(cmd,out/(cell['id']+'.log'),args.worker_timeout)
    if proc.returncode: raise RuntimeError('GPU worker failed; see condition log')
    row=json.loads(target.read_text(encoding='utf-8'))
    if not row.get('correct') or len(row['samples_seconds'])!=5: raise RuntimeError('Incomplete output validation')
    time.sleep(.5)
    after=smi()
    if int(after['used_mib'])>=3400: raise RuntimeError('Post-worker memory interference; row excluded')
    return dict(measurement=row,gpu_before=before,gpu_after=after)


def run_cpu(cell,out,args):
    # Separate process keeps CPU baseline independent of the controller's CUDA context.
    target=out/(cell['id']+'.worker.json')
    proc=capture([sys.executable,__file__,'--cpu-worker',cell['profile'],'--cpu-output',target],
                 out/(cell['id']+'.log'),args.worker_timeout)
    if proc.returncode: raise RuntimeError('CPU worker failed')
    return dict(measurement=json.loads(target.read_text(encoding='utf-8')))


def parse_hashcat(text):
    # Preserve the original speed rule: last JSON status with progress > 0.
    statuses=[]
    for line in text.splitlines():
        try: row=json.loads(line)
        except (ValueError,TypeError): continue
        if not isinstance(row,dict) or not row.get('progress',[0])[0]: continue
        speed=sum(float(d.get('speed',0)) for d in row.get('devices',[]))
        if speed>0: statuses.append((speed,row))
    if not statuses: raise RuntimeError('No completed-batch Hashcat device speed; inspect log')
    return statuses[-1]


def run_hashcat(cell,out,args):
    from benchmark_hashcat_argon2 import PROFILES
    exe=ROOT/'vendor/hashcat-7.1.2/hashcat.exe'
    if not exe.is_file(): raise FileNotFoundError('Run setup_all.py first: Hashcat is missing')
    if cell['profile'] not in _HASHCAT_VERIFIED:
        from argon2 import PasswordHasher, Type
        profile=cell['profile']; params=core.PROFILES[profile]
        password='synthetic-validation-only'
        phc=PasswordHasher(hash_len=32,salt_len=16,type=Type.ID,**params).hash(password,salt=b'0123456789abcdef')
        hashes=out/(profile+'.kat.hash'); words=out/(profile+'.kat.words'); recovered=out/(profile+'.kat.recovered')
        hashes.write_text(phc+'\n',encoding='ascii'); words.write_text(password+'\n',encoding='ascii')
        if recovered.exists():
            # Do not trust an old output: select a fresh per-attempt path.
            recovered=out/(profile+f'.kat.{time.time_ns()}.recovered')
        idle(args.idle_timeout)
        check_cmd=[exe,'-m','34000',hashes,words,'-a','0','--backend-ignore-opencl','--potfile-disable',
                   '--restore-disable','--logfile-disable','--outfile',recovered,'--outfile-format','2','--quiet']
        check=capture(check_cmd,out/(profile+'.kat.log'),args.worker_timeout,cwd=exe.parent)
        if check.returncode!=0 or not recovered.exists() or recovered.read_text(encoding='utf-8').strip()!=password:
            raise RuntimeError('Hashcat known-answer test failed; no speed accepted')
        save(out/(profile+'.kat.json'),dict(correct=True,phc=phc,command=[str(v) for v in check_cmd]))
        _HASHCAT_VERIFIED.add(profile)
    before=idle(args.idle_timeout)
    cmd=[exe,'-m','34000',PROFILES[cell['profile']]['phc'],'-a','3','?a?a?a?a?a?a?a?a',
         '--runtime','5','--status','--status-json','--status-timer','5',
         '--potfile-disable','--self-test-disable','--backend-ignore-opencl','-w','3','--quiet',
         '--restore-disable','--logfile-disable']
    if cell['policy']=='accel54': cmd+=['--kernel-accel','54','--force']
    proc=capture(cmd,out/(cell['id']+'.log'),args.worker_timeout,cwd=exe.parent)
    speed,status=parse_hashcat(proc.stdout)
    if proc.returncode not in (0,1,4): raise RuntimeError(f'Unexpected Hashcat exit {proc.returncode}')
    return dict(speed_hps=speed,status_json=status,returncode=proc.returncode,
                command=[str(v) for v in cmd],gpu_before=before,gpu_after=smi(),
                boundary='Hashcat last nonzero-progress device speed; NOT host API wall time',runtime_seconds=5)


def summarize(result,out):
    grouped={}
    for row in result['rows']:
        if row['status']!='ok': continue
        key=tuple(row.get(k,'') for k in ['phase','profile','mode','batch','config','policy'])
        grouped.setdefault(key,[]).append(row)
    summary=[]
    for key,rows in grouped.items():
        phase=key[0]
        if phase=='hashcat': samples=[r['speed_hps'] for r in rows]; rate=st.median(samples); units='device_H/s'; seconds=''
        else:
            samples=[s for r in rows for s in r['measurement']['samples_seconds']]
            seconds=st.median(samples); rate=key[3]/seconds; units='host_candidates/s'
        summary.append(dict(zip(['phase','profile','mode','batch','config','policy'],key),
                            n=len(samples),median_seconds=seconds,throughput=rate,units=units,
                            cv_percent=100*st.stdev(samples)/st.mean(samples) if len(samples)>1 else 0))
    result['summary']=summary
    if summary:
        for filename,selected in [('summary.csv',summary),('gpu_api.csv',[s for s in summary if s['phase'] in ('main','control')]),
                                  ('cpu.csv',[s for s in summary if s['phase']=='cpu']),('hashcat.csv',[s for s in summary if s['phase']=='hashcat'])]:
            with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(selected)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',default='results/full')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plan',action='store_true')
    p.add_argument('--phase',choices=['all','main','control','cpu','hashcat'],default='all')
    p.add_argument('--idle-timeout',type=int,default=120)
    p.add_argument('--worker-timeout',type=int,default=900)
    p.add_argument('--cpu-worker',choices=core.ANCHORS,help=argparse.SUPPRESS)
    p.add_argument('--cpu-output',help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.cpu_worker:
        passwords,salts=core.inputs(1,'fixed'); params=core.PROFILES[args.cpu_worker]
        for _ in range(2): core.reference(passwords,salts,params)
        samples=[]
        for _ in range(7):
            start=time.perf_counter(); core.reference(passwords,salts,params); samples.append(time.perf_counter()-start)
        save(Path(args.cpu_output),dict(samples_seconds=samples,throughput=1/st.median(samples),warmups=2))
        return
    verify_sources()
    cells=plan()
    if args.plan:
        print(json.dumps(cells,indent=2)); return
    if os.environ.get('CUDA_VISIBLE_DEVICES','') not in ('','0'): raise RuntimeError('Use GPU 0 without remapping')
    import cupy as cp
    from importlib.metadata import version
    all_gpus=subprocess.run(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.splitlines()
    if len(all_gpus)!=1: raise RuntimeError('Full suite requires one visible physical NVIDIA GPU to avoid backend-device mapping differences')
    environment=dict(os=__import__('platform').platform(),cpu=__import__('platform').processor(),logical_cpus=os.cpu_count(),
                     python=sys.version,cupy=cp.__version__,numpy=version('numpy'),argon2_cffi=version('argon2-cffi'),
                     cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),cuda_driver=cp.cuda.runtime.driverGetVersion(),gpu=smi())
    environment['dependency_versions']={d.metadata['Name']:d.version for d in __import__('importlib.metadata',fromlist=['distributions']).distributions()}
    build_info=ROOT/'build_logs/build_info.json'
    environment['build_info']=json.loads(build_info.read_text(encoding='utf-8')) if build_info.exists() else None
    variant_manifest=core.D/'variant_dlls.json'
    environment['native_dll_sha256']={}
    if variant_manifest.exists():
        for label,relative in json.loads(variant_manifest.read_text(encoding='utf-8')).items():
            dll=Path(relative)
            if not dll.is_absolute(): dll=core.D/dll
            environment['native_dll_sha256'][label]=hashlib.sha256(dll.read_bytes()).hexdigest()
    hashcat_exe=ROOT/'vendor/hashcat-7.1.2/hashcat.exe'
    environment['hashcat_exe_sha256']=hashlib.sha256(hashcat_exe.read_bytes()).hexdigest() if hashcat_exe.exists() else None
    digest=hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest()
    out=Path(args.output).resolve(); path=out/'results.json'
    if args.resume:
        result=json.loads(path.read_text(encoding='utf-8'))
        same_gpu=all(result['environment']['gpu'][k]==environment['gpu'][k] for k in ('uuid','driver','name','total_mib'))
        if result['source_manifest_sha256']!=digest or result['environment']|{'gpu':None} != environment|{'gpu':None} or not same_gpu:
            raise RuntimeError('Resume requires the same sources, GPU and software environment')
    else:
        if out.exists(): raise FileExistsError('Choose a new output or --resume')
        out.mkdir(parents=True)
        result=dict(environment=environment,source_manifest_sha256=digest,plan=cells,rows=[],complete=False,
                    protocol='main90 + control45 + CPU3 + Hashcat18; no batch or parameter substitution',
                    created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save(path,result)
    for cell in cells:
        if args.phase!='all' and cell['phase']!=args.phase: continue
        old=next((r for r in result['rows'] if r['id']==cell['id']),None)
        if old and old['status']=='ok': continue
        if old: result['rows'].remove(old); result.setdefault('previous_failures',[]).append(old)
        print('RUN',cell['id'],flush=True)
        started=time.time()
        row=dict(cell)
        try:
            runner=run_cpu if cell['phase']=='cpu' else run_hashcat if cell['phase']=='hashcat' else run_gpu
            row.update(runner(cell,out,args),status='ok')
        except Exception as error:
            row.update(status='failed',error=f'{type(error).__name__}: {error}')
            print('FAILED',row['error'],flush=True)
        if row['status']=='ok':
            rate=row['speed_hps'] if cell['phase']=='hashcat' else cell.get('batch',1)/st.median(row['measurement']['samples_seconds'])
            print('OK',cell['id'],f'{rate:.3f}', 'device H/s' if cell['phase']=='hashcat' else 'candidates/s',flush=True)
        row['wall_seconds_including_preparation']=time.time()-started
        result['rows'].append(row)
        result['complete']=len(result['rows'])==156 and all(r['status']=='ok' for r in result['rows'])
        summarize(result,out); save(path,result)
    failures=[r for r in result['rows'] if r['status']!='ok']
    print('FINISHED',sum(r['status']=='ok' for r in result['rows']),'/156 successful; complete=',result['complete'])
    if failures or not result['complete']: raise SystemExit(2)


if __name__=='__main__': main()
