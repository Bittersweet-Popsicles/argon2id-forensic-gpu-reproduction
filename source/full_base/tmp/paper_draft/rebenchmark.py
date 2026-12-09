"""Uniform, serial Argon2id API measurements and complete-batch CPU checks.

Run with the preserved portable Python 3.12 environment. GPU workers are serial;
each process releases its complete CUDA workspace before the next is launched.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import statistics as st
import subprocess
import sys
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'development/external/argon2_gpu_prototype')]
os.environ['CUPY_CACHE_DIR'] = str(ROOT/'tmp/argon2-benchmark-cupy-cache')
PROFILES = {
    'private_photo_vault': dict(memory_cost=65536,time_cost=5,parallelism=4),
    'threema': dict(memory_cost=131072,time_cost=8,parallelism=1),
    'lunacam': dict(memory_cost=65536,time_cost=3,parallelism=1),
}
ANCHORS = tuple(PROFILES)
PROFILES.update({
    'm32768':dict(memory_cost=32768,time_cost=3,parallelism=1),
    'm131072':dict(memory_cost=131072,time_cost=3,parallelism=1),
    't1':dict(memory_cost=65536,time_cost=1,parallelism=1),
    't8':dict(memory_cost=65536,time_cost=8,parallelism=1),
    'p2':dict(memory_cost=65536,time_cost=3,parallelism=2),
    'p4':dict(memory_cost=65536,time_cost=3,parallelism=4),
})
RESULT = D/'rebenchmark_20261019.json'

def gpu_state():
    r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    memory,utilization,temperature=map(int,r.stdout.strip().split(','))
    return dict(memory_mib=memory,utilization_percent=utilization,temperature_c=temperature)

def wait_idle():
    consecutive=0
    while consecutive<3:
        state=gpu_state()
        consecutive=consecutive+1 if state['memory_mib']<3400 and state['utilization_percent']<50 else 0
        if consecutive==0: print('WAIT_GPU',json.dumps(state),flush=True)
        time.sleep(0.5)
    return state

def inputs(batch, mode):
    passwords=[f'candidate-{i:06d}'.encode() for i in range(batch)]
    salts=([f'salt-{i:011d}'.encode() for i in range(batch)] if mode=='distinct'
           else [b'salt-'+b'0'*27]*batch if mode=='fixed32'
           else [b'salt-00000000000']*batch)
    assert all(len(x)==(32 if mode=='fixed32' else 16) for x in salts)
    return passwords,salts

def reference(passwords,salts,params):
    from argon2.low_level import hash_secret_raw,Type
    return [hash_secret_raw(p,s,hash_len=32,type=Type.ID,version=19,**params)
            for p,s in zip(passwords,salts)]

def worker(args):
    import cupy as cp
    params=PROFILES[args.profile]
    passwords,salts=inputs(args.batch,args.mode)
    expected=json.loads((D/f'ref_{args.profile}_{args.mode}_{args.batch}.json').read_text())
    started=time.perf_counter()
    ctx=None
    job_scope=None
    if args.config==1:
        import runner.gpu_argon2_cuda as current
        if args.batch!=54:
            # A fixed small batch has a smaller resident workspace than the
            # planner's default maximum. Use its explicit supported scope so
            # that workspace reuse does not trigger a new free-VRAM plan.
            from runner.gpu_search_session import gpu_search_session
            free_bytes,_=cp.cuda.runtime.memGetInfo()
            assert free_bytes>args.batch*params['memory_cost']*1024*1.1
            job_scope=gpu_search_session(memory_hard_kind='argon2id',memory_hard_batch_jobs=args.batch)
            job_scope.__enter__()
        def forbid_fallback(*a,**kw):
            raise RuntimeError('CPU fallback is prohibited in a GPU measurement')
        current.argon2id_cpu_parallel_batch=forbid_fallback
        def compute():
            result=current.argon2id_batch_cuda(passwords,salts,hash_len=32,**params)
            if result is None: raise RuntimeError('GPU returned None')
            return result
    else:
        from external_argon2_backend import ExternalArgon2Context
        dlls=json.loads((D/'variant_dlls.json').read_text())
        dll=Path(dlls['shared' if args.config==2 else 'hybrid']) if args.config in [2,4] else ROOT/'development/external/argon2_gpu_prototype/bin/ihada_argon2_gpu_bridge.dll'
        if not dll.is_absolute(): dll=D/dll
        ctx=ExternalArgon2Context(**params,hash_len=32,batch_size=args.batch,
             salt=salts[0],precompute_refs=args.config==5,dll_path=dll)
        def compute(): return ctx.run(passwords,salts)[0]
    construct=time.perf_counter()-started
    warm=[]
    for _ in range(2):
        t=time.perf_counter(); result=compute(); cp.cuda.runtime.deviceSynchronize()
        warm.append(time.perf_counter()-t)
        assert [x.hex() for x in result]==expected
    samples=[]
    for _ in range(5):
        cp.cuda.runtime.deviceSynchronize()
        t=time.perf_counter(); result=compute(); cp.cuda.runtime.deviceSynchronize()
        samples.append(time.perf_counter()-t)
        assert [x.hex() for x in result]==expected
    if ctx: ctx.close()
    if job_scope: job_scope.__exit__(None,None,None)
    row=dict(profile=args.profile,mode=args.mode,batch=args.batch,config=args.config,
        session=args.session,construct_seconds=construct,warmup_seconds=warm,
        samples_seconds=samples,median_seconds=st.median(samples),
        candidates_per_second=args.batch/st.median(samples),
        checked_candidates=args.batch,checked_calls=7,correct=True,
        batch_policy='explicit-scope' if job_scope else 'direct-api',
        cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion())
    Path(args.worker_output).write_text(json.dumps(row,indent=2),encoding='utf-8')

def main(args):
    if args.worker_output:
        worker(args); return
    results=json.loads(RESULT.read_text()) if RESULT.exists() else dict(
        date='2026-10-19',python=sys.version,os=platform.platform(),
        warmups=2,repeats_per_session=5,sessions=3,rows=[],
        boundary='synchronized host KDF batch API, prepared context/workspace; H2D/D2H included',
        inputs='ASCII candidate-%06d (16 bytes); 16-byte salts',
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [ROOT/'src/runner/gpu_argon2_cuda.py',ROOT/'src/runner/gpu_argon2_cuda_kernel.inc',
                      ROOT/'development/external/argon2_gpu_prototype/argon2_gpu_bridge.cpp']})
    for profile in ANCHORS:
        for mode in ['distinct','fixed']:
            passwords,salts=inputs(54,mode)
            refpath=D/f'ref_{profile}_{mode}_54.json'
            if not refpath.exists():
                print('REFERENCE',profile,mode,flush=True)
                refpath.write_text(json.dumps([x.hex() for x in reference(passwords,salts,PROFILES[profile])]))
    for session in range(3):
        order=[1,2,3,4,5]
        order=order[session:]+order[:session]
        if session==1: order.reverse()
        for profile in ANCHORS:
            for mode in ['distinct','fixed']:
                for config in order:
                    key=(profile,mode,54,config,session)
                    if any((r['profile'],r['mode'],r['batch'],r['config'],r['session'])==key for r in results['rows']): continue
                    print('MEASURE',*key,flush=True)
                    baseline=wait_idle()
                    out=D/'worker_result.json'
                    proc=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),
                        '--worker-output',str(out),'--profile',profile,'--mode',mode,
                        '--config',str(config),'--session',str(session)],
                        capture_output=True,text=True,errors='replace',timeout=240)
                    if proc.returncode:
                        print(proc.stdout,proc.stderr,flush=True)
                        raise RuntimeError(f'worker failed: {key}')
                    row=json.loads(out.read_text())
                    time.sleep(0.5)
                    after=gpu_state()
                    row['gpu_before']=baseline
                    row['gpu_after']=after
                    if after['memory_mib']>=3400:
                        results.setdefault('excluded_interference',[]).append(row)
                        RESULT.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
                        raise RuntimeError(f'GPU interference detected; rerun will resume this cell: {key}')
                    results['rows'].append(row)
                    RESULT.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
                    print('DONE',round(row['candidates_per_second'],2),flush=True)
    summaries=[]
    for profile in ANCHORS:
        for mode in ['distinct','fixed']:
            for config in [1,2,3,4,5]:
                rows=[r for r in results['rows'] if (r['profile'],r['mode'],r['config'])==(profile,mode,config)]
                samples=[t for r in rows for t in r['samples_seconds']]
                rates=[54/t for t in samples]
                qs=st.quantiles(samples,n=4,method='inclusive')
                summaries.append(dict(profile=profile,mode=mode,config=config,
                    n=len(samples),throughput=54/st.median(samples),
                    min_throughput=min(rates),max_throughput=max(rates),
                    median_seconds=st.median(samples),q1_seconds=qs[0],q3_seconds=qs[2],
                    cv_percent=100*st.stdev(samples)/st.mean(samples),
                    session_throughputs=[r['candidates_per_second'] for r in rows]))
    results['summary']=summaries
    RESULT.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('COMPLETE',len(results['rows']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worker-output')
    p.add_argument('--profile',default='lunacam')
    p.add_argument('--mode',default='fixed')
    p.add_argument('--batch',type=int,default=54)
    p.add_argument('--config',type=int,default=1)
    p.add_argument('--session',type=int,default=0)
    main(p.parse_args())
