"""Prepare and run the frozen Python 3.14.7 CUDA-stack study on one Windows PC.

Run from the extracted delivery root with a pip-enabled preparation Python.
Existing measurements are never overwritten; use --resume after an interruption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'output'
BASE = OUT / 'Argon2id_Full_Reproduction_Python3147'
BASE_ZIP = BASE.with_suffix('.zip')
EMBED = OUT / 'python-3.14.7-embed-amd64.zip'
EMBED_SHA = 'd297e5ff019966817ad8502465176139f2d3d840fa4ed84b13bed399a6ab1f15'
CV = OUT / 'cv/environments/14.2.0'
CT = OUT / 'ct'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(*items):
    command = [str(item) for item in items]
    print('RUN', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def extract_verified(archive, destination):
    if destination.exists():
        raise FileExistsError('Refusing to overwrite existing directory: ' + str(destination))
    with zipfile.ZipFile(archive) as source:
        manifest = json.loads(source.read('MANIFEST.json'))
        names = set(source.namelist())
        if set(manifest) | {'MANIFEST.json'} != names:
            raise RuntimeError('Frozen source archive has unexpected members')
        for name, expected in manifest.items():
            target = destination / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise RuntimeError('Unsafe source path: ' + name)
            data = source.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError('Frozen source checksum mismatch: ' + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (destination / 'MANIFEST.json').write_bytes(source.read('MANIFEST.json'))


def verify_sources():
    manifest = json.loads((BASE / 'MANIFEST.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if sha(BASE / name) != expected:
            raise RuntimeError('Frozen source changed: ' + name)
    reference = json.loads((OUT / 'cv/reference_provenance.json').read_text(encoding='utf-8'))
    reference_dir = CV / 'benchmark/tmp/paper_draft'
    for name, expected in reference['sha256'].items():
        if sha(reference_dir / name) != expected:
            raise RuntimeError('CPU reference changed: ' + name)
    if sha(EMBED) != EMBED_SHA:
        raise RuntimeError('Python 3.14.7 archive checksum mismatch')


def bootstrap():
    # Fail before extraction, downloads or source preparation when a build is needed.
    if not all((CT / name / 'build_logs/build_info.json').exists() for name in ('c129', 'c132')):
        from build_cuda_comparison import check_build_tools
        check_build_tools()
    if not BASE.exists():
        extract_verified(BASE_ZIP, BASE)
    verify_sources()
    runtime = CV / 'runtime'
    python = runtime / 'python.exe'
    if not python.exists():
        runtime.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(EMBED) as source:
            for name in source.namelist():
                if not (runtime / name).resolve().is_relative_to(runtime.resolve()):
                    raise RuntimeError('Unsafe Python archive path')
            source.extractall(runtime)
    (runtime / 'python314._pth').write_text('python314.zip\n.\nLib/site-packages\nimport site\n', encoding='utf-8')
    requirements = CV / 'requirements.txt'
    requirements.parent.mkdir(parents=True, exist_ok=True)
    expected = (HERE / 'requirements-py314.txt').read_bytes()
    if requirements.exists():
        if requirements.read_text(encoding='utf-8').splitlines() != expected.decode('utf-8').splitlines():
            raise RuntimeError('Existing CUDA 12.9 requirements differ')
    else:
        requirements.write_bytes(expected)
    report = CV / 'pip_install_report.json'
    if not report.exists():
        with (CV / 'install.log').open('w', encoding='utf-8') as log:
            print('INSTALL CUDA 12.9 Python packages; see', CV / 'install.log', flush=True)
            subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'install',
                            '--only-binary=:all:', '--disable-pip-version-check',
                            '--report', str(report), '-r', str(requirements)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    if not (CT / 'p132/pip_install_report.json').exists():
        run(sys.executable, HERE / 'cuda_environment_probe.py', '--prepare', '--release', '13.2')
    if not all((CT / name / 'provenance.json').exists() for name in ('t129', 't132')):
        run(sys.executable, HERE / 'prepare_cuda_toolkits.py')
    if not all((CT / name / 'build_logs/build_info.json').exists() for name in ('c129', 'c132')):
        run(python, HERE / 'build_cuda_comparison.py')
    run(python, HERE / 'cuda_version_study.py', '--verify')
    run(python, HERE / 'test_cuda_version_study.py')
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true', help='Install, build and verify only')
    parser.add_argument('--run', action='store_true', help='Prepare, validate and measure')
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted run on this same PC')
    parser.add_argument('--idle-timeout', type=int, default=30)
    parser.add_argument('--check-build-tools', action='store_true', help='Check MSVC and Windows SDK only; no downloads or GPU work')
    args = parser.parse_args()
    if args.check_build_tools:
        from build_cuda_comparison import check_build_tools
        check_build_tools()
        return
    if not (args.prepare or args.run):
        parser.error('Choose --prepare or --run')
    python = bootstrap()
    if args.run:
        for phase in ('functional', 'performance'):
            result = CT / phase / 'results.json'
            command = [python, HERE / 'cuda_version_study.py', '--' + phase,
                       '--idle-timeout', args.idle_timeout]
            if result.exists():
                if not args.resume:
                    raise FileExistsError('Existing ' + phase + ' results; pass --resume')
                command.append('--resume')
            run(*command)
        run(python, HERE / 'report_cuda_version_study.py')
        print('RESULT', CT / 'report.md', flush=True)
        print('RAW DATA', CT / 'performance/results.json', flush=True)


def cli():
    """Route the legacy command to the pinned entry point in a VS 2026 kit."""
    entry = HERE / 'vs2026_reproduce_all.py'
    if entry.is_file() and (HERE / 'README_VS2026.md').is_file():
        print('VS 2026 package: forwarding to vs2026_reproduce_all.py. '
              'This entry point covers the full baseline, CuPy and CUDA study.', flush=True)
        subprocess.run([sys.executable, str(entry), *sys.argv[1:]], check=True)
    else:
        main()


if __name__ == '__main__':
    try:
        cli()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print('ERROR:', error, file=sys.stderr, flush=True)
        sys.exit(1)
