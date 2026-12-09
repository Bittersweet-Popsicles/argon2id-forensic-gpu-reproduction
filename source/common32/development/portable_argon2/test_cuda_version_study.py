"""Simulated controller/report tests, never measured performance evidence."""
import argparse
from collections import Counter
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuda_version_study as study
import report_cuda_version_study as report


def main():
    cells = study.plan()
    assert len(cells)==len({r['id'] for r in cells})==240
    assert Counter(r['cuda'] for r in cells)=={'12.9':120,'13.2':120}
    assert sum(r['batch']*7 for r in cells)==90720
    assert len(study.plan(True))==60
    for s in range(4):
        versions = list(dict.fromkeys(r['cuda'] for r in cells if r['session']==s))
        assert versions==list(study.VERSIONS if s%2==0 else study.VERSIONS[::-1])
    environments = json.loads((study.HOME/'environments_verified.json').read_text(encoding='utf-8'))
    state = dict(environments['12.9']['gpu'],used_mib='1000',utilization='0')
    def fake(cell,out,args,functional):
        return dict(measurement=dict(**{k:cell[k] for k in ('profile','mode','batch','config','session')},
            samples_seconds=[1.]*5,warmup_seconds=[1.]*2,candidates_per_second=float(cell['batch']),
            checked_calls=7,checked_candidates=cell['batch'],correct=True,cupy='14.2.0',
            cuda_runtime=12090 if cell['cuda']=='12.9' else 13020),gpu_before=state,gpu_after=state)
    parent = study.HOME/'controller_tests'
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='simulated_not_benchmark_',dir=parent) as temporary:
        root = Path(temporary)
        args = argparse.Namespace(functional=True,resume=False,idle_timeout=1,worker_timeout=1)
        with patch.object(study,'HOME',root),patch.object(study,'verify',return_value=environments), \
             patch.object(study.common,'smi',return_value=state),patch.object(study.common,'idle',return_value=state), \
             patch.object(study,'run_cell',side_effect=fake),contextlib.redirect_stdout(io.StringIO()):
            assert study.run(args)==0
            args.functional = False
            with patch.object(study,'run_cell',side_effect=MemoryError('injected failure')):
                assert study.run(args)==2
            args.resume = True
            assert study.run(args)==0
            result = json.loads((root/'performance/results.json').read_text(encoding='utf-8'))
            assert len(result['previous_failures'])==1
            audit = report.make_report(root)
            assert audit['complete'] and len(audit['changes'])==30 and len(audit['rankings'])==12
            assert len(audit['sensitivity']['rows'])==60
            assert all(r['change_percent']==0 for r in audit['changes'])
            modified = copy.deepcopy(environments)
            modified['12.9']['packages']['numpy'] = 'simulated-drift'
            with patch.object(study,'verify',return_value=modified):
                try: study.run(args)
                except RuntimeError: pass
                else: raise AssertionError('Drift accepted')
            for corruption in ('duplicate','identity','nan','incomplete','summary'):
                broken = copy.deepcopy(result)
                if corruption=='duplicate': broken['rows'][1] = broken['rows'][0]
                elif corruption=='identity': broken['rows'][0]['measurement']['profile'] = 'wrong'
                elif corruption=='nan': broken['rows'][0]['measurement']['samples_seconds'][0] = float('nan')
                elif corruption=='incomplete': broken['complete'] = False
                elif corruption=='summary': broken['summary'][0]['candidates_per_second'] *= 2
                try:
                    report.audit_phase(broken,False)
                    report.audited_summary(broken)
                except (AssertionError,KeyError): pass
                else: raise AssertionError('Report accepted corruption: '+corruption)
    print('PASS: balanced 240-row plan, 60-row functional plan, failure/resume, drift rejection, audited report and five corruption cases')
    print('Test speeds were simulated and removed; not experimental measurements.')


if __name__=='__main__':
    main()
