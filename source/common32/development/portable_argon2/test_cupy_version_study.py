"""Controller tests with simulated rows only; no benchmark data is produced."""
import argparse
from collections import Counter
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('version_study', HERE/'cupy_version_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def main():
    plan = study.cells()
    assert len(plan) == len({r['id'] for r in plan}) == 270
    assert Counter(r['cupy'] for r in plan) == {v:90 for v in study.VERSIONS}
    assert sum(r['batch']*7 for r in plan) == 102060
    assert len(study.cells(True)) == 90
    for session in range(3):
        versions = list(dict.fromkeys(r['cupy'] for r in plan if r['session']==session))
        assert versions == list(study.VERSIONS[session:]+study.VERSIONS[:session])
    environments = json.loads((study.DEFAULT/'environments_verified.json').read_text(encoding='utf-8'))
    state = dict(environments[study.VERSIONS[0]]['gpu'], used_mib='1000', utilization='0')
    def fake(root, cell, output, functional, args):
        return dict(measurement=dict(samples_seconds=[1.]*5, candidates_per_second=float(cell['batch']),
                                     checked_calls=7, checked_candidates=cell['batch'], correct=True,
                                     cupy=cell['cupy'], cuda_runtime=12090),
                    gpu_before=state, gpu_after=state)
    temporary_parent = study.DEFAULT/'controller_tests'
    temporary_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='simulated_not_benchmark_', dir=temporary_parent) as temporary:
        root = Path(temporary)
        args = argparse.Namespace(resume=False, idle_timeout=1, worker_timeout=1)
        with patch.object(study, 'verify', return_value=environments), patch.object(study, 'smi', return_value=state), \
                patch.object(study, 'idle', return_value=state), patch.object(study, 'run_cell', side_effect=fake), \
                contextlib.redirect_stdout(io.StringIO()):
            assert study.run(root, True, args) == 0
            result = json.loads((root/'functional/results.json').read_text(encoding='utf-8'))
            assert result['complete'] and result['checked_outputs']==1260
            with patch.object(study, 'run_cell', side_effect=MemoryError('injected test failure')):
                assert study.run(root, False, args) == 2
            result = json.loads((root/'performance/results.json').read_text(encoding='utf-8'))
            assert len(result['rows'])==1 and not result['complete']
            args.resume = True
            assert study.run(root, False, args) == 0
            result = json.loads((root/'performance/results.json').read_text(encoding='utf-8'))
            assert result['complete'] and result['checked_outputs']==102060
            assert len(result['rows'])==270 and len(result['summary'])==90
            assert len(result['previous_failures'])==1
            assert all(row['complete'] and row['candidates_per_second']==54 for row in result['summary'])
            subprocess.run([sys.executable, HERE/'report_cupy_version_study.py', '--study', root],
                           capture_output=True, text=True, check=True)
            audit = json.loads((root/'audit.json').read_text(encoding='utf-8'))
            assert audit['complete'] and len(audit['changes'])==30 and len(audit['rankings'])==18
            assert all(change['change_percent']==0 for change in audit['changes'])
            # Drift is rejected rather than mixing environments while resuming.
            modified = json.loads(json.dumps(environments))
            modified['14.0.0']['packages']['numpy'] = 'simulated-other-version'
            with patch.object(study, 'verify', return_value=modified):
                try:
                    study.run(root, False, args)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError('Environment drift was accepted')
    print('PASS: 270-cell plan, balanced version order, 90-cell functional plan, failure/resume, drift rejection, summaries')
    print('All injected speeds above are simulated, not experimental measurements.')


if __name__ == '__main__':
    main()
