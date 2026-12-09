"""Reproduce the full 156 + CuPy 270 + CUDA 240 performance matrix serially."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from vs2026_environment import ROOT,STUDY,configure,runtime_bootstrap
configure()
HERE=Path(__file__).resolve().parent


def run(*args):
    cmd=list(map(str,args));print('RUN',' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)


def bootstrap():
    import portable_cuda_runner as portable
    from build_cuda_comparison import developer_environment
    developer_environment()
    if not portable.BASE.exists(): portable.extract_verified(portable.BASE_ZIP,portable.BASE)
    portable.verify_sources()
    runtime=STUDY/'cv/environments/14.2.0/runtime'
    if not (runtime/'python.exe').exists():
        runtime.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(portable.EMBED) as z:
            for name in z.namelist():
                if not (runtime/name).resolve().is_relative_to(runtime.resolve()):raise RuntimeError('Unsafe runtime archive')
            z.extractall(runtime)
    (runtime/'python314._pth').write_text('python314.zip\n.\nLib/site-packages\nimport site\n',encoding='utf-8')
    if not (runtime/'Lib/site-packages/cupy').exists():
        run(sys.executable,'-m','pip','--python',runtime/'python.exe','install','--only-binary=:all:',
            '--disable-pip-version-check','--report',STUDY/'primary_pip_install_report.json','-r',HERE/'requirements-py314.txt')
    runtime_bootstrap(runtime)
    import vs2026_full_retest as full
    if not (full.BASE/'build_logs/build_info.json').exists(): full.prepare()
    import cupy_version_study as cupy
    cupy.prepare(cupy.DEFAULT)
    for v in cupy.VERSIONS: runtime_bootstrap(cupy.paths(cupy.DEFAULT,v)[1].parent)
    # The original preparation helpers stage official CUDA redistributables only.
    if not (ROOT/'output/ct/p132/pip_install_report.json').exists():
        run(sys.executable,HERE/'cuda_environment_probe.py','--prepare','--release','13.2')
    if not all((ROOT/'output/ct'/n/'provenance.json').exists() for n in ('t129','t132')):
        run(sys.executable,HERE/'prepare_cuda_toolkits.py')
    if not (cupy.DEFAULT/'reference_provenance.json').exists(): cupy.make_references(cupy.DEFAULT)
    import build_cuda_comparison as native
    if not all((native.CONFIG[v]['bundle']/'build_logs/build_info.json').exists() for v in native.CONFIG): native.build()
    print('PREPARATION COMPLETE: versions and outputs are verified again before measurement.',flush=True)


def phase_result(path):
    if not path.exists():return False
    return json.loads(path.read_text(encoding='utf-8')).get('complete',False)


def stable_environments(environments):
    return {v:{k:value for k,value in e.items() if k!='gpu'} |
            {'gpu':{k:e['gpu'][k] for k in ('uuid','driver','name','total_mib')}}
            for v,e in environments.items()}


def execute(args):
    runtime=STUDY/'cv/environments/14.2.0/runtime/python.exe'
    import cupy_version_study as cupy
    phases=('full','cupy','cuda') if args.phase=='all' else (args.phase,)
    for phase in phases:
        if phase=='full':
            validations=list((STUDY/'full/results').glob('functional_*/validation.json'))
            if not any(phase_result(p) for p in validations): run(sys.executable,HERE/'vs2026_full_retest.py','--functional')
            cmd=[sys.executable,HERE/'vs2026_full_retest.py','--run','--idle-timeout',str(args.idle_timeout)]
            if (STUDY/'full_results/results.json').exists():
                if not args.resume:raise FileExistsError('Existing full results; pass --resume')
                cmd+=['--resume']
            run(*cmd)
        else:
            home=STUDY/('cv' if phase=='cupy' else 'ct142')
            script=HERE/('cupy_version_study.py' if phase=='cupy' else 'cuda_version_study.py')
            run(runtime,script,'--verify')
            current=json.loads((home/'environments_verified.json').read_text(encoding='utf-8'))
            for stage in ('functional','performance'):
                result=home/stage/'results.json'
                if phase_result(result):
                    previous=json.loads(result.read_text(encoding='utf-8'))
                    if stable_environments(previous['environments'])!=stable_environments(current):
                        raise RuntimeError('Completed '+phase+' '+stage+' belongs to a different environment; use a fresh package directory')
                    print('ALREADY COMPLETE',phase,stage,flush=True);continue
                cmd=[runtime,'-u',script,'--'+stage,'--idle-timeout',str(args.idle_timeout)]
                if result.exists():
                    if not args.resume:raise FileExistsError('Existing results; pass --resume')
                    cmd+=['--resume']
                run(*cmd)
            report=HERE/('report_cupy_version_study.py' if phase=='cupy' else 'report_cuda_version_study.py')
            report_args=['--study',home] if phase=='cupy' else []
            run(runtime,report,*report_args)
    print('RESULT ROOT',STUDY,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--run',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--phase',choices=['all','full','cupy','cuda'],default='all')
    p.add_argument('--idle-timeout',type=int,default=120)
    p.add_argument('--check-build-tools',action='store_true')
    args=p.parse_args()
    if args.check_build_tools:
        from build_cuda_comparison import check_build_tools
        check_build_tools();return
    if args.prepare:bootstrap()
    if args.run:execute(args)
    if not(args.prepare or args.run):p.error('Choose --prepare or --run')


if __name__=='__main__':main()
