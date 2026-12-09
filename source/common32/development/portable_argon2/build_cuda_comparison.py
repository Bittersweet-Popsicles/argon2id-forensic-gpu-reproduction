"""Rebuild unchanged native Argon2 variants under two local CUDA SDKs."""
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOME = Path(os.environ.get('ARGON2_CUDA_STUDY_DIR', str(ROOT/'output/ct'))).resolve()
BASE = Path(os.environ.get('ARGON2_BASE_BUNDLE', str(ROOT/'output/Argon2id_Full_Reproduction_Python3147'))).resolve()
TOOLS = Path(os.environ.get('ARGON2_TOOLS_RUNTIME', str(ROOT/'output/cv/environments/14.2.0/runtime'))).resolve()
CONFIG = {
    '12.9':dict(bundle=HOME/'c129', sdk=Path(os.environ.get('ARGON2_CUDA129_SDK', str(HOME/'t129'))), python=TOOLS/'python.exe', requirements=BASE/'requirements.txt'),
    '13.2':dict(bundle=HOME/'c132', sdk=Path(os.environ.get('ARGON2_CUDA132_SDK', str(HOME/'t132'))), python=Path(os.environ.get('ARGON2_CUDA132_PYTHON', str(HOME/'p132/runtime/python.exe'))), requirements=Path(os.environ.get('ARGON2_CUDA132_REQUIREMENTS', str(HOME/'p132/requirements.txt')))),
}
ADAPTATIONS = {
    'development/external/argon2_gpu_prototype/CMakeLists.txt':
        lambda data: data.replace(b'CUDA::cudart', b'CUDA::cudart_static'),
    'development/external/argon2_gpu_prototype/argon2_gpu_bridge.cpp':
        lambda data: data + b'\n#include <cuda_runtime_api.h>\nIHADA_EXPORT int ihada_argon2_gpu_runtime_version() {\n    int version = 0;\n    return cudaRuntimeGetVersion(&version) == cudaSuccess ? version : -1;\n}\n',
}

BUILD_TOOLS_HELP = (
    'Open Visual Studio Installer, select Visual Studio 2022 / Build Tools 2022 '
    'and choose Modify. Install Desktop development with C++, '
    'MSVC v143 C++ x64/x86 build tools, and Windows SDK '
    '(10.0.22621.0 was used on the reference PC). '
    'Visual Studio Code and Visual C++ Redistributable do not provide the compiler. '
    'Then open a new PowerShell and run portable_cuda_runner.py --check-build-tools. '
    'See README_CUDA_PORTABLE.md for installation and retry instructions.'
)


class BuildToolsError(RuntimeError):
    pass


def build_tools_error(reason):
    help_text = BUILD_TOOLS_HELP
    if os.environ.get('ARGON2_VS_GENERATION') == '2026':
        help_text = (
            'Open Visual Studio Installer, select Visual Studio 2026 and choose Modify. '
            'Under Individual components, install MSVC v142 - VS 2019 C++ x64/x86 '
            'build tools (v14.29, toolset 14.29.30133, compiler 19.29.30159) and '
            'Windows 11 SDK (10.0.22621.0). The experiment explicitly selects these '
            'components in VS 2026. Then open a new PowerShell and run '
            'python development/portable_argon2/vs2026_reproduce_all.py --check-build-tools. '
            'See README_VS2026.md for installation and retry instructions.'
        )
    return BuildToolsError(reason + '\n' + help_text)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_failure(version,label,stage,logs,returncode):
    logfile=logs/f'{label}_{stage}.log'
    tail='\n'.join(logfile.read_text(encoding='utf-8',errors='replace').splitlines()[-80:])
    return RuntimeError(
        f'{version} {label} {stage} failed; exit={returncode} '
        f'(0x{returncode & 0xffffffff:08X}). Log: {logfile}\n{tail}')


def developer_environment():
    generation = os.environ.get('ARGON2_VS_GENERATION', '2022')
    if generation not in ('2022', '2026'):
        raise ValueError('ARGON2_VS_GENERATION must be 2022 or 2026')
    version_range = '[17.0,18.0)' if generation == '2022' else '[18.0,19.0)'
    required_component = ('Microsoft.VisualStudio.ComponentGroup.VC.Tools.142.x86.x64'
                          if generation == '2026' and os.environ.get('ARGON2_MSVC_TOOLSET','').startswith('14.29.')
                          else 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64')
    vswhere = Path(os.environ.get('ProgramFiles(x86)',r'C:\Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
    if not vswhere.is_file():
        raise build_tools_error('Visual Studio Installer discovery tool not found: '+str(vswhere))
    installation = subprocess.run([vswhere,'-latest','-version',version_range,'-products','*','-requires',required_component,
                                   '-property','installationPath'],capture_output=True,text=True,check=True).stdout.strip()
    if not installation:
        raise build_tools_error('No Visual Studio '+generation+' installation with the C++ x64/x86 tools component was found. '
                                'vswhere.exe exists, but its component query returned no installation.')
    script = Path(installation)/'VC/Auxiliary/Build/vcvars64.bat'
    if not script.is_file():
        raise build_tools_error('C++ environment setup script not found: '+str(script))
    requested_msvc = os.environ.get('ARGON2_MSVC_TOOLSET')
    requested_sdk = os.environ.get('ARGON2_WINDOWS_SDK')
    for requested in (requested_msvc, requested_sdk):
        if requested and not all(c.isdigit() or c == '.' for c in requested):
            raise ValueError('Toolset and SDK selectors must contain only digits and dots')
    selectors = (' '+requested_sdk if requested_sdk else '') + (' -vcvars_ver='+requested_msvc if requested_msvc else '')
    command = f'call "{script}"{selectors} >nul && set'
    # cmd.exe needs its own outer quotation; list2cmdline escapes inner quotes.
    proc = subprocess.run('cmd.exe /d /s /c "'+command+'"',capture_output=True,text=True,errors='replace')
    if proc.returncode:
        raise build_tools_error('C++ environment setup failed:\n'+proc.stdout+'\n'+proc.stderr)
    env = dict(os.environ)
    env.update({k.upper():v for line in proc.stdout.splitlines() if '=' in line and not line.startswith('=')
                for k,v in [line.split('=',1)]})
    if not env.get('VCTOOLSVERSION') or not env.get('WINDOWSSDKVERSION'):
        raise build_tools_error('MSVC or Windows SDK was not initialized by vcvars64.bat.')
    if not shutil.which('cl.exe', path=env.get('PATH', '')):
        raise build_tools_error('MSVC cl.exe was not found after vcvars64.bat.')
    for key, expected in [('VCTOOLSVERSION', requested_msvc), ('WINDOWSSDKVERSION', requested_sdk)]:
        if expected and env[key].rstrip('\\') != expected:
            raise build_tools_error('Requested '+key+' '+expected+' but selected '+env[key])
    requested_compiler = os.environ.get('ARGON2_COMPILER_VERSION')
    if requested_compiler:
        compiler = shutil.which('cl.exe',path=env['PATH'])
        banner = subprocess.run([compiler],capture_output=True,text=True,errors='replace',env=env)
        actual = re.search(r'19\.\d+\.\d+',banner.stdout+'\n'+banner.stderr)
        if not actual or actual.group()!=requested_compiler:
            raise build_tools_error('Compiler build mismatch; expected '+requested_compiler)
        env['ARGON2_SELECTED_COMPILER_VERSION'] = actual.group()
    return env


def check_build_tools():
    env = developer_environment()
    print('BUILD TOOLS OK', flush=True)
    print('MSVC:', env['VCTOOLSVERSION'], flush=True)
    print('Windows SDK:', env['WINDOWSSDKVERSION'], flush=True)
    print('Compiler:', shutil.which('cl.exe', path=env['PATH']), flush=True)
    return env


def gpu_architecture():
    proc = subprocess.run(['nvidia-smi','--query-gpu=compute_cap','--format=csv,noheader,nounits'],
                          capture_output=True,text=True,check=True)
    lines = proc.stdout.strip().splitlines()
    if len(lines)!=1:
        raise RuntimeError('Exactly one NVIDIA GPU is required')
    parts = lines[0].strip().split('.')
    if len(parts)!=2 or not all(part.isdigit() for part in parts):
        raise RuntimeError('Cannot parse GPU compute capability: '+lines[0])
    return ''.join(parts)


def prepare_sources(versions=None):
    manifest = json.loads((BASE/'MANIFEST.json').read_text(encoding='utf-8'))
    assert all(sha(BASE/name)==expected for name,expected in manifest.items())
    reference_study = Path(os.environ.get('ARGON2_CUPY_STUDY_DIR',str(ROOT/'output/cv')))
    refs = json.loads((reference_study/'reference_provenance.json').read_text(encoding='utf-8'))
    refroot = reference_study/'environments/14.2.0/benchmark/tmp/paper_draft'
    for version,config in CONFIG.items():
        if versions and version not in versions:
            continue
        bundle = config['bundle']
        for name in manifest:
            target = bundle/name
            target.parent.mkdir(parents=True,exist_ok=True)
            adapted = ADAPTATIONS[name]((BASE/name).read_bytes()) if name in ADAPTATIONS else None
            if target.exists() and name != 'requirements.txt':
                allowed = {manifest[name]}
                if adapted is not None:
                    allowed.add(hashlib.sha256(adapted).hexdigest())
                if sha(target) not in allowed:
                    raise RuntimeError('Existing source changed: '+str(target))
            else:
                shutil.copy2(BASE/name,target)
            if adapted is not None:
                target.write_bytes(adapted)
        requirements = config['requirements'].read_bytes()
        (bundle/'requirements.txt').write_bytes(requirements)
        local = dict(manifest)
        local['requirements.txt'] = sha(bundle/'requirements.txt')
        for name in ADAPTATIONS:
            local[name] = sha(bundle/name)
        (bundle/'MANIFEST.json').write_text(json.dumps(local,indent=2),encoding='utf-8')
        for name,expected in refs['sha256'].items():
            assert sha(refroot/name)==expected
            shutil.copy2(refroot/name,bundle/'tmp/paper_draft'/name)
    (HOME/'reference_provenance.json').write_text(json.dumps(refs,indent=2),encoding='utf-8')


def build(versions=None):
    base_env = developer_environment()
    HOME.mkdir(parents=True,exist_ok=True)
    prepare_sources(versions)
    architecture = gpu_architecture()
    cmake = TOOLS/'Lib/site-packages/cmake/data/bin/cmake.exe'
    ninja = TOOLS/'Scripts/ninja.exe'
    if not ninja.is_file():
        raise FileNotFoundError(ninja)
    cl = shutil.which('cl.exe',path=base_env['PATH'])
    for version,config in CONFIG.items():
        if versions and version not in versions:
            continue
        sdk,bundle = config['sdk'],config['bundle']
        env = dict(base_env,CUDA_PATH=str(sdk),PATH=str(sdk/'bin')+os.pathsep+base_env['PATH'])
        proto = bundle/'development/external/argon2_gpu_prototype'
        records = {}
        manifest = {}
        command_evidence = {}
        for label,branch,name in [('shared','master-shared','paper_argon2_shared'),
                                  ('warp','warp-shuffle','ihada_argon2_gpu_bridge'),
                                  ('hybrid','warp-shuffle-shared','paper_argon2_hybrid')]:
            directory = HOME/('b129' if version=='12.9' else 'b132')/label
            logs = bundle/'build_logs'
            logs.mkdir(exist_ok=True)
            command = [cmake,'-S',proto,'-B',directory,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
                       '-DCMAKE_CUDA_ARCHITECTURES='+architecture,'-DCMAKE_CXX_FLAGS=/FIcstddef',
                       '-DCMAKE_CUDA_RUNTIME_LIBRARY=Static',
                       '-DCMAKE_CUDA_HOST_COMPILER='+Path(cl).as_posix(),
                       '-DCMAKE_CXX_COMPILER='+cl,'-DCMAKE_MAKE_PROGRAM='+str(ninja),
                       '-DCMAKE_CUDA_COMPILER='+str(sdk/'bin/nvcc.exe'),'-DCUDAToolkit_ROOT='+str(sdk),
                       '-DCMAKE_CUDA_FLAGS=--pre-include='+str(bundle/'tmp/paper_draft/shuffle_compat.h'),
                       '-DUPSTREAM_DIR='+str(bundle/'development/external/argon2-gpu-variants'/branch),
                       '-DBRIDGE_OUTPUT_NAME='+name]
            for stage,args in [('configure',command),('compile',[cmake,'--build',directory,'-j','4'])]:
                print(version,label,stage,flush=True)
                with (logs/f'{label}_{stage}.log').open('wb') as output:
                    process = subprocess.run(list(map(str,args)),stdout=output,stderr=subprocess.STDOUT,env=env)
                if process.returncode:
                    raise build_failure(version,label,stage,logs,process.returncode)
            destination = proto/'bin'/f'{name}.dll'
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(directory/'bin'/destination.name,destination)
            manifest[label] = os.path.relpath(destination,bundle/'tmp/paper_draft')
            records[label] = dict(path=manifest[label],sha256=sha(destination))
            evidence = logs/(label+'_build.ninja')
            shutil.copy2(directory/'build.ninja',evidence)
            command_evidence[label] = dict(path=evidence.name,sha256=sha(evidence))
        (bundle/'tmp/paper_draft/variant_dlls.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        info = dict(cuda=version,architecture=architecture,cl=cl,msvc=base_env['VCTOOLSVERSION'],
                    windows_sdk=base_env['WINDOWSSDKVERSION'],cmake=subprocess.run([cmake,'--version'],capture_output=True,text=True,check=True).stdout,
                    nvcc=subprocess.run([sdk/'bin/nvcc.exe','--version'],capture_output=True,text=True,check=True).stdout,
                    cuda_sdk_provenance=json.loads((sdk/'provenance.json').read_text(encoding='utf-8')),dlls=records,
                    flags='nvcc -O3 (host optimization); C++ /O2; C++14/CUDA14; SM'+architecture+'; shared compatibility shim; static cudart',
                    runtime_linkage='static',runtime_library_sha256=sha(sdk/'lib/x64/cudart_static.lib'),
                    common_adaptations={name:dict(base_sha256=sha(BASE/name),adapted_sha256=sha(bundle/name)) for name in ADAPTATIONS},
                    adaptation_reason='Identical static-runtime linkage and out-of-band runtime-version export; KDF algorithm unchanged')
        info['host_build'] = dict(visual_studio_installation=base_env.get('VSINSTALLDIR'),
                                  visual_studio_version=base_env.get('VSCMD_VER'),
                                  requested_toolset=os.environ.get('ARGON2_MSVC_TOOLSET'),
                                  requested_windows_sdk=os.environ.get('ARGON2_WINDOWS_SDK'),
                                  compiler_sha256=sha(Path(cl)),
                                  compiler_banner=subprocess.run([cl],capture_output=True,text=True,errors='replace',env=base_env).stderr,
                                  cmake_compiler_record=(directory/'CMakeFiles/3.31.6/CMakeCXXCompiler.cmake').read_text(encoding='utf-8'))
        info['command_evidence'] = command_evidence
        (bundle/'build_logs/build_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        print('NATIVE READY',version,flush=True)


if __name__=='__main__':
    build()
