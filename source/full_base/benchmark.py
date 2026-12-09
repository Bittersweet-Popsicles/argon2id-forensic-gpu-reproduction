"""Portable orchestrator; original, unchanged measurement worker is bundled separately."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'tmp/paper_draft'))
import rebenchmark as core


def save(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def smi():
    result = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    values = next(csv.reader([result.stdout.strip()]))
    return dict(zip(('name', 'uuid', 'driver', 'total_mib', 'used_mib', 'utilization', 'temperature'),
                    [v.strip() for v in values]))


def idle(timeout, required_mib):
    deadline = time.monotonic() + timeout
    consecutive = 0
    while time.monotonic() < deadline:
        state = smi()
        free = int(state['total_mib']) - int(state['used_mib'])
        consecutive = consecutive + 1 if int(state['utilization']) < 25 and free >= required_mib else 0
        if consecutive >= 3:
            return state
        time.sleep(1)
    raise RuntimeError('GPU idle/free-memory check timed out. Stop other GPU workloads or reduce --batch.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=int, default=54)
    p.add_argument('--sessions', type=int, default=3)
    p.add_argument('--configs', type=int, nargs='+', default=[1, 2, 3, 4, 5], choices=range(1, 6))
    p.add_argument('--profiles', nargs='+', default=list(core.ANCHORS), choices=list(core.PROFILES))
    p.add_argument('--modes', nargs='+', default=['distinct', 'fixed'], choices=['fixed', 'distinct', 'fixed32'])
    p.add_argument('--idle-timeout', type=int, default=120)
    p.add_argument('--worker-timeout', type=int, default=900)
    p.add_argument('--output', default='results/run')
    p.add_argument('--check', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--profile', help=argparse.SUPPRESS)
    p.add_argument('--mode', help=argparse.SUPPRESS)
    p.add_argument('--config', type=int, help=argparse.SUPPRESS)
    p.add_argument('--session', type=int, help=argparse.SUPPRESS)
    p.add_argument('--worker-output', help=argparse.SUPPRESS)
    args = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') not in ('', '0'):
        raise RuntimeError('Use physical GPU 0: unset CUDA_VISIBLE_DEVICES or set it to 0.')
    if not 1 <= args.batch <= 64 or args.sessions < 1:
        p.error('batch must be 1..64; sessions must be positive')
    if args.worker:
        core.worker(args)
        return
    manifest = json.loads((ROOT/'MANIFEST.json').read_text(encoding='utf-8'))
    for relative, expected_hash in manifest.items():
        actual_hash = hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise RuntimeError(f'Bundled source changed: {relative}. Preserve the original bundle or record a new manifest.')
    import cupy as cp
    from importlib.metadata import version
    state = smi()
    environment = dict(os=platform.platform(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
                       python=sys.version, cupy=cp.__version__, numpy=version('numpy'),
                       argon2_cffi=version('argon2-cffi'), cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                       cuda_driver=cp.cuda.runtime.driverGetVersion(), gpu=state,
                       compute_capability=cp.cuda.Device(0).compute_capability)
    print(json.dumps(environment, indent=2), flush=True)
    if args.check:
        cp.zeros(1).get()
        print('CUDA CHECK OK; native DLLs are checked during each selected measurement.')
        return
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f'Choose a new --output directory: {output}')
    output.mkdir(parents=True)
    params = {k: v for k, v in vars(args).items() if not k.startswith('worker')}
    result = dict(created=time.strftime('%Y-%m-%dT%H:%M:%S%z'), environment=environment,
                  arguments=params, warmups=2, repeats=5, rows=[], complete=False,
                  boundary='synchronized host Argon2id batch API including transfers; prepared context; no application pipeline',
                  source_manifest_sha256=hashlib.sha256((ROOT/'MANIFEST.json').read_bytes()).hexdigest())
    result_path = output / 'results.json'
    save(result_path, result)
    try:
        for profile in args.profiles:
            for mode in args.modes:
                passwords, salts = core.inputs(args.batch, mode)
                expected = core.reference(passwords, salts, core.PROFILES[profile])
                save(core.D/f'ref_{profile}_{mode}_{args.batch}.json', [x.hex() for x in expected])
        for session in range(args.sessions):
            order = list(dict.fromkeys(args.configs))
            shift = session % len(order)
            order = order[shift:] + order[:shift]
            if session % 2:
                order.reverse()
            for profile in args.profiles:
                required = int(args.batch*core.PROFILES[profile]['memory_cost']/1024*1.15 + 512)
                for mode in args.modes:
                    for config in order:
                        before = idle(args.idle_timeout, required)
                        label = f'{profile}_{mode}_gpu{config}_s{session}'
                        print('MEASURE', label, flush=True)
                        worker_output = output / (label+'.json')
                        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                                   '--profile', profile, '--mode', mode, '--batch', str(args.batch),
                                   '--config', str(config), '--session', str(session),
                                   '--worker-output', str(worker_output)]
                        proc = subprocess.run(command, capture_output=True, text=True, errors='replace', timeout=args.worker_timeout)
                        (output/(label+'.log')).write_text(proc.stdout+'\n'+proc.stderr, encoding='utf-8')
                        if proc.returncode:
                            raise RuntimeError(f'GPU #{config} failed; see {label}.log')
                        row = json.loads(worker_output.read_text(encoding='utf-8'))
                        row.update(gpu_before=before, gpu_after=smi())
                        result['rows'].append(row)
                        save(result_path, result)
                        print('OK', round(row['candidates_per_second'], 2), 'candidates/s', flush=True)
        summary = []
        for profile in args.profiles:
            for mode in args.modes:
                for config in dict.fromkeys(args.configs):
                    rows = [r for r in result['rows'] if (r['profile'], r['mode'], r['config']) == (profile, mode, config)]
                    samples = [s for r in rows for s in r['samples_seconds']]
                    summary.append(dict(profile=profile, mode=mode, gpu=config, batch=args.batch,
                                        n=len(samples), median_seconds=statistics.median(samples),
                                        candidates_per_second=args.batch/statistics.median(samples),
                                        cv_percent=100*statistics.stdev(samples)/statistics.mean(samples)))
        result.update(summary=summary, complete=True)
        with (output/'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer=csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        save(result_path, result)


if __name__ == '__main__':
    main()
