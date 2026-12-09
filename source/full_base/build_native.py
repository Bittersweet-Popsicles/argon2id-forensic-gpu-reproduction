"""Run from an x64 Visual Studio developer command prompt with CUDA on PATH."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument('--arch', required=True, help='CUDA SM, e.g. 75 / 86 / 89; toolkit must support it')
args = p.parse_args()
if not args.arch.isdigit():
    p.error('numeric architecture required')
for tool in ('cl', 'cmake', 'ninja', 'nvcc'):
    if not shutil.which(tool):
        raise RuntimeError(f'{tool} not on PATH. Use the x64 Native Tools Command Prompt, activate .venv and add CUDA bin.')
proto = ROOT/'development/external/argon2_gpu_prototype'
manifest = {}
for label, branch, name in [('shared','master-shared','paper_argon2_shared'),
                           ('warp','warp-shuffle','ihada_argon2_gpu_bridge'),
                           ('hybrid','warp-shuffle-shared','paper_argon2_hybrid')]:
    # Short local temp path avoids long Windows/CUDA object-file paths.
    build = Path(tempfile.mkdtemp(prefix='argon2-build-'))
    command = ['cmake','-S',str(proto),'-B',str(build),'-G','Ninja',
               '-DCMAKE_BUILD_TYPE=Release',f'-DCMAKE_CUDA_ARCHITECTURES={args.arch}',
               '-DCMAKE_CXX_FLAGS=/FIcstddef',
               '-DCMAKE_CUDA_FLAGS=--pre-include='+str(ROOT/'tmp/paper_draft/shuffle_compat.h'),
               '-DUPSTREAM_DIR='+str(ROOT/'development/external/argon2-gpu-variants'/branch),
               '-DBRIDGE_OUTPUT_NAME='+name]
    for stage, cmd in [('configure', command), ('compile', ['cmake','--build',str(build),'-j','4'])]:
        log = ROOT/'build_logs'/f'{label}_{stage}.log'
        log.parent.mkdir(exist_ok=True)
        print(stage, label, flush=True)
        with log.open('wb') as f:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{stage} failed: {log}')
    destination = proto/'bin'/f'{name}.dll'
    destination.parent.mkdir(exist_ok=True)
    shutil.copy2(build/'bin'/destination.name, destination)
    manifest[label] = os.path.relpath(destination, ROOT/'tmp/paper_draft')
    print('BUILT', label, 'build log directory:', build)
(ROOT/'tmp/paper_draft/variant_dlls.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
(ROOT/'build_logs/build_info.json').write_text(json.dumps(dict(architecture=args.arch,
    dlls={k:dict(path=v,sha256=hashlib.sha256((ROOT/'tmp/paper_draft'/v).read_bytes()).hexdigest()) for k,v in manifest.items()},
    nvcc=subprocess.run(['nvcc','--version'],capture_output=True,text=True).stdout),indent=2),encoding='utf-8')
print('Native variants ready. Rebuild after moving this folder or changing GPU architecture.')
