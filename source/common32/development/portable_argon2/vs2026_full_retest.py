"""Prepare the preserved experiment matrix with a pinned VS 2026 host toolset."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STUDY=ROOT/'output/v26'
BASE=STUDY/'full'
RUNTIME=STUDY/'cv/environments/14.2.0/runtime'
CUDA118=Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def host_settings():
    os.environ.update(ARGON2_VS_GENERATION='2026',ARGON2_MSVC_TOOLSET='14.29.30133',
                      ARGON2_COMPILER_VERSION='19.29.30159',
                      ARGON2_WINDOWS_SDK='10.0.22621.0')
    from build_cuda_comparison import developer_environment
    return developer_environment()


def prepare():
    from vs2026_environment import check_build_path
    check_build_path(ROOT)
    from portable_cuda_runner import extract_verified
    if not BASE.exists():
        extract_verified(ROOT/'output/Argon2id_Full_Reproduction_Python3147.zip',BASE)
        cmake=BASE/'development/external/argon2_gpu_prototype/CMakeLists.txt'
        old=sha(cmake)
        cmake.write_bytes(cmake.read_bytes().replace(b'--allow-unsupported-compiler',b''))
        manifest=json.loads((BASE/'MANIFEST.json').read_text(encoding='utf-8'))
        manifest[cmake.relative_to(BASE).as_posix()]=sha(cmake)
        (BASE/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        (BASE/'HOST_BUILD_POLICY.json').write_text(json.dumps(dict(
            change='Remove unsupported-compiler bypass; algorithm sources and measurement workers unchanged',
            original_cmake_sha256=old,adapted_cmake_sha256=sha(cmake)),indent=2),encoding='utf-8')
    from build_cuda_comparison import gpu_architecture
    env=host_settings()
    env.update(CUDA_PATH=str(CUDA118),PATH=str(CUDA118/'bin')+os.pathsep+env['PATH'])
    arch=gpu_architecture()
    cmake=RUNTIME/'Lib/site-packages/cmake/data/bin/cmake.exe'
    ninja=RUNTIME/'Scripts/ninja.exe'
    cl=shutil.which('cl.exe',path=env['PATH'])
    logs=BASE/'build_logs';logs.mkdir(exist_ok=True)
    manifest={};entries={}
    for label,branch,name in [('shared','master-shared','paper_argon2_shared'),('warp','warp-shuffle','ihada_argon2_gpu_bridge'),('hybrid','warp-shuffle-shared','paper_argon2_hybrid')]:
        build=STUDY/'b118'/label
        command=[cmake,'-S',BASE/'development/external/argon2_gpu_prototype','-B',build,'-G','Ninja',
                 '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CUDA_ARCHITECTURES='+arch,'-DCMAKE_CXX_FLAGS=/FIcstddef',
                 '-DCMAKE_CXX_COMPILER='+Path(cl).as_posix(),'-DCMAKE_CUDA_HOST_COMPILER='+Path(cl).as_posix(),
                 '-DCMAKE_CUDA_COMPILER='+str(CUDA118/'bin/nvcc.exe'),'-DCUDAToolkit_ROOT='+str(CUDA118),
                 '-DCMAKE_MAKE_PROGRAM='+str(ninja),'-DCMAKE_CUDA_FLAGS=--pre-include='+str(BASE/'tmp/paper_draft/shuffle_compat.h'),
                 '-DUPSTREAM_DIR='+str(BASE/'development/external/argon2-gpu-variants'/branch),'-DBRIDGE_OUTPUT_NAME='+name]
        for stage,args in [('configure',command),('compile',[cmake,'--build',build,'-j','4'])]:
            print('CUDA11.8',label,stage,flush=True)
            with (logs/(label+'_'+stage+'.log')).open('wb') as f:
                proc=subprocess.run(list(map(str,args)),env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
            if proc.returncode:
                from build_cuda_comparison import build_failure
                raise build_failure('11.8',label,stage,logs,proc.returncode)
        dest=BASE/'development/external/argon2_gpu_prototype/bin'/(name+'.dll')
        dest.parent.mkdir(exist_ok=True);shutil.copy2(build/'bin'/dest.name,dest)
        manifest[label]=os.path.relpath(dest,BASE/'tmp/paper_draft')
        entries[label]=dict(path=manifest[label],sha256=sha(dest))
        shutil.copy2(build/'CMakeFiles/3.31.6/CMakeCXXCompiler.cmake',logs/(label+'_compiler.cmake'))
        shutil.copy2(build/'build.ninja',logs/(label+'_build.ninja'))
    (BASE/'tmp/paper_draft/variant_dlls.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    info=dict(visual_studio=env.get('VSCMD_VER'),visual_studio_installation=env.get('VSINSTALLDIR'),
              msvc=env['VCTOOLSVERSION'],windows_sdk=env['WINDOWSSDKVERSION'],cl=cl,cl_sha256=sha(cl),
              architecture=arch,dlls=entries,nvcc=subprocess.check_output([CUDA118/'bin/nvcc.exe','--version'],text=True),
              runtime_linkage='original CUDA 11.8 dynamic cudart; nvcc host version check enabled',
              compiler_banner=subprocess.run([cl],env=env,capture_output=True,text=True,errors='replace').stderr)
    (logs/'build_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    archive=BASE/'vendor/hashcat-7.1.2.7z'
    if sha(archive)!='80db0316387794ce9d14ed376da75b8a7742972485b45db790f5f8260307ff98': raise RuntimeError('Hashcat archive mismatch')
    if not (BASE/'vendor/hashcat-7.1.2/hashcat.exe').exists():
        subprocess.run(['tar','-xf',str(archive),'-C',str(BASE/'vendor')],check=True)
    print('FULL SUITE BUILD READY',BASE,flush=True)


def launch(args):
    env={k.upper():v for k,v in os.environ.items()}
    nvidia=RUNTIME/'Lib/site-packages/nvidia'
    env['CUDA_PATH']=str(nvidia/'cuda_runtime')
    env['ARGON2_NATIVE_CUDA_BIN']=str(CUDA118/'bin')
    env['PATH']=os.pathsep.join(map(str,[nvidia/'cuda_runtime/bin',nvidia/'cuda_nvrtc/bin',CUDA118/'bin']))+os.pathsep+env.get('PATH','')
    # The original preflight and full suite remain byte-for-byte preserved.
    script=BASE/('preflight_py314.py' if args.functional else 'full_suite.py')
    command=[str(RUNTIME/'python.exe'),'-u',str(script)]
    if not args.functional:
        command+=['--output',str(STUDY/'full_results'),'--idle-timeout',str(args.idle_timeout)]
        if args.resume: command+=['--resume']
    subprocess.run(command,env=env,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--functional',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--idle-timeout',type=int,default=120)
    args=parser.parse_args()
    if args.prepare: prepare()
    if args.functional or args.run: launch(args)
