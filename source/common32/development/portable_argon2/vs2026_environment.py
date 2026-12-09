"""One pinned layout shared by the local retest and portable reproduction."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'output/v26'


def check_build_path(root):
    root=Path(root).resolve()
    if not str(root).isascii():
        raise RuntimeError(
            'The CUDA build package path contains non-ASCII characters: '+str(root)+
            '\nCUDA 12.9 compiler detection can terminate with code 0xC0000409 '
            'when the SDK is under such a path. Extract the original package ZIP '
            'into a fresh short ASCII-only path, for example C:\\argon2_vs2026, '
            'and run --check-build-tools, --prepare, then --run --resume. '
            'Use a fresh extraction because CMake caches contain absolute paths.')


def configure():
    check_build_path(ROOT)
    values=dict(ARGON2_VS_GENERATION='2026',ARGON2_MSVC_TOOLSET='14.29.30133',
                ARGON2_COMPILER_VERSION='19.29.30159',
                ARGON2_WINDOWS_SDK='10.0.22621.0',ARGON2_BASE_BUNDLE=str(STUDY/'full'),
                ARGON2_CUPY_STUDY_DIR=str(STUDY/'cv'),
                ARGON2_TOOLS_RUNTIME=str(STUDY/'cv/environments/14.2.0/runtime'),
                ARGON2_CUDA_STUDY_DIR=str(STUDY/'ct142'),
                ARGON2_CUDA129_SDK=str(ROOT/'output/ct/t129'),ARGON2_CUDA132_SDK=str(ROOT/'output/ct/t132'),
                ARGON2_CUDA132_PYTHON=str(ROOT/'output/ct/p132/runtime/python.exe'),
                ARGON2_CUDA132_REQUIREMENTS=str(ROOT/'output/ct/p132/requirements.txt'),
                ARGON2_NATIVE_CUDA_BIN=r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin')
    os.environ.update(values)
    return values


def runtime_bootstrap(directory):
    code='import os\n_native_dll_handle = None\nif os.name == "nt" and os.environ.get("ARGON2_NATIVE_CUDA_BIN"):\n    _native_dll_handle = os.add_dll_directory(os.environ["ARGON2_NATIVE_CUDA_BIN"])\n'
    path=Path(directory)/'sitecustomize.py'
    if path.exists() and path.read_text(encoding='utf-8')!=code:
        raise RuntimeError('Unexpected Python DLL-loader bootstrap: '+str(path))
    path.write_text(code,encoding='utf-8')
