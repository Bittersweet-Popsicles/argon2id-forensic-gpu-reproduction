"""Isolated CUDA 13 compatibility probe; not performance measurement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = ROOT/'output/ct/p132'
RELEASE = '13.2'
EMBED_SHA = 'd297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15'


def prepare():
    archive = ROOT/'output/python-3.14.7-embed-amd64.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==EMBED_SHA
    python = HOME/'runtime/python.exe'
    if not python.exists():
        with zipfile.ZipFile(archive) as source:
            source.extractall(HOME/'runtime')
    (HOME/'runtime/python314._pth').write_text('python314.zip\n.\nLib/site-packages\nimport site\n',encoding='utf-8')
    lines = (HERE/'requirements-py314.txt').read_text(encoding='utf-8').splitlines()
    fixed = [line for line in lines if line and not line.startswith('#')
             and not line.startswith(('cupy-', 'nvidia-cuda-'))]
    versions = {'13.0':('13.0.96','13.0.88'), '13.2':('13.2.75','13.2.78')}
    runtime_version, nvrtc_version = versions[RELEASE]
    fixed += ['cupy-cuda13x==14.2.0', 'nvidia-cuda-runtime=='+runtime_version, 'nvidia-cuda-nvrtc=='+nvrtc_version]
    requirements = HOME/'requirements.txt'
    requirements.write_text('\n'.join(fixed)+'\n',encoding='utf-8')
    with (HOME/'install.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-m','pip','--python',str(python),'install','--only-binary=:all:',
                        '--disable-pip-version-check','--report',str(HOME/'pip_install_report.json'),
                        '-r',str(requirements)],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('Installed isolated CUDA13 probe, not benchmarked', flush=True)


def probe():
    import importlib.metadata as metadata
    if sys.version_info[:3] != (3,14,7):
        raise RuntimeError('Use isolated Python 3.14.7')
    nvidia = HOME/'runtime/Lib/site-packages/nvidia'
    runtime = nvidia/'cu13'
    directories = [runtime/'bin/x86_64', runtime/'bin', nvidia/'cuda_runtime/bin', nvidia/'cuda_nvrtc/bin']
    handles = [os.add_dll_directory(str(p.resolve())) for p in directories if p.is_dir()]
    os.environ['CUDA_PATH'] = str(runtime.resolve())
    os.environ['CUPY_CACHE_DIR'] = str(HOME/'probe_cache')
    import cupy as cp
    from cupy_backends.cuda.libs import nvrtc
    report = dict(purpose='compatibility probe only; not performance measurement',
                  python=sys.version, cupy=cp.__version__,
                  packages={d.metadata['Name']:d.version for d in metadata.distributions()},
                  cupy_linked_runtime=cp.cuda.runtime.runtimeGetVersion(),
                  nvrtc=list(nvrtc.getVersion()), driver_api=cp.cuda.runtime.driverGetVersion())
    report['runtime_nvrtc_match'] = report['cupy_linked_runtime']==report['nvrtc'][0]*1000+report['nvrtc'][1]*10
    (HOME/'probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    array = cp.zeros(1,dtype=cp.uint32)
    kernel = cp.RawKernel('extern "C" __global__ void probe(unsigned int* p){ p[0]=123u; }','probe')
    kernel((1,),(1,),(array,))
    cp.cuda.runtime.deviceSynchronize()
    report['kernel_correct'] = int(array.get()[0])==123
    (HOME/'probe.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not report['kernel_correct']:
        raise RuntimeError('RawKernel output mismatch')
    if not report['runtime_nvrtc_match']:
        raise RuntimeError('Linked runtime and NVRTC release differ; do not label as a matched CUDA stack')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--release',choices=('13.0','13.2'),default='13.2')
    arguments = parser.parse_args()
    RELEASE = arguments.release
    HOME = ROOT/('output/ct/p13' if RELEASE=='13.0' else 'output/ct/p132')
    if arguments.prepare:
        prepare()
    if arguments.probe:
        probe()
