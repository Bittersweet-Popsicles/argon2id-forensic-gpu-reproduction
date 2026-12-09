"""Fetch hash-verified NVIDIA redistributables into workspace-only SDK roots.

Does not install a display driver, edit registry/PATH globally, or remove files.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = ROOT/'output/ct'
URL = 'https://developer.download.nvidia.com/compute/cuda/redist/'
CONFIG = {
    '12.9.1':('t129', Path(os.environ.get('ARGON2_TOOLS_RUNTIME',str(ROOT/'output/cv/environments/14.2.0/runtime')))/'Lib/site-packages/nvidia'),
    '13.2.1':('t132', HOME/'p132/runtime/Lib/site-packages/nvidia/cu13'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url, destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen(url,timeout=90) as response, destination.open('wb') as target:
        shutil.copyfileobj(response,target)


def merge(source, destination):
    for path in source.rglob('*'):
        if not path.is_file():
            continue
        target = destination/path.relative_to(source)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=sha(path):
                raise RuntimeError('SDK component collision: '+str(target))
        else:
            shutil.copy2(path,target)


def main():
    for release,(directory,pip_components) in CONFIG.items():
        sdk = HOME/directory
        sdk.mkdir(parents=True,exist_ok=True)
        manifest_file = HOME/'downloads'/f'redistrib_{release}.json'
        if not manifest_file.exists():
            download(URL+manifest_file.name,manifest_file)
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        if manifest['release_label']!=release:
            raise RuntimeError('NVIDIA release mismatch')
        installed = {}
        for name in ('cuda_nvcc','cuda_crt','cuda_nvvm','libnvvm','cuda_cudart','cuda_cccl'):
            if name not in manifest or 'windows-x86_64' not in manifest[name]:
                continue
            item = manifest[name]['windows-x86_64']
            relative = item['relative_path']
            if not relative.startswith(name+'/windows-x86_64/') or '..' in Path(relative).parts:
                raise RuntimeError('Unexpected NVIDIA artifact path')
            archive = HOME/'downloads'/Path(relative).name
            if not archive.exists():
                print('DOWNLOAD',release,name,item['size'],flush=True)
                download(URL+relative,archive)
            if sha(archive)!=item['sha256']:
                raise RuntimeError('NVIDIA archive checksum mismatch: '+str(archive))
            components = HOME/'components'/release/name
            with zipfile.ZipFile(archive) as source:
                for member in source.namelist():
                    if not (components/member).resolve().is_relative_to(components.resolve()):
                        raise RuntimeError('Unsafe ZIP member')
                source.extractall(components)
            roots = [p for p in components.iterdir() if p.is_dir()]
            if len(roots)!=1:
                raise RuntimeError('Unexpected component archive layout')
            for subtree in ('bin','include','lib','nvvm','targets'):
                if (roots[0]/subtree).is_dir():
                    merge(roots[0]/subtree,sdk/subtree)
            installed[name] = dict(version=manifest[name]['version'],url=URL+relative,sha256=item['sha256'])
        # NVRTC comes from the exact pinned NVIDIA wheels used by CuPy. Retain
        # their pip reports instead of downloading unused static NVRTC libraries.
        if release.startswith('12'):
            nvrtc = pip_components/'cuda_nvrtc'
            merge(nvrtc/'include',sdk/'include')
            merge(nvrtc/'bin',sdk/'bin')
            if (nvrtc/'lib').exists():
                merge(nvrtc/'lib',sdk/'lib')
        else:
            for path in (pip_components/'bin/x86_64').glob('nvrtc*.dll'):
                shutil.copy2(path,sdk/'bin'/path.name)
            for path in (pip_components/'include').glob('nvrtc*.h'):
                shutil.copy2(path,sdk/'include'/path.name)
        version = subprocess.run([sdk/'bin/nvcc.exe','--version'],capture_output=True,text=True,check=True).stdout
        record = dict(release=release,manifest_sha256=sha(manifest_file),components=installed,
                      nvcc=version,nvcc_sha256=sha(sdk/'bin/nvcc.exe'),
                      nvrtc_sha256={p.name:sha(p) for p in (sdk/'bin').glob('nvrtc*.dll')})
        (sdk/'provenance.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
        print('SDK READY',release,sdk,flush=True)


if __name__=='__main__':
    main()
