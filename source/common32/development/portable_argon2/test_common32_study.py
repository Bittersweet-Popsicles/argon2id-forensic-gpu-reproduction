"""Protocol, failure/resume and audit tests with simulated data; never evidence."""
import argparse
from collections import Counter
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import common32_study as study


STATE=dict(name='simulated',uuid='simulated',driver='fake',total_mib='8188',used_mib='500',utilization='0',temperature='40')
ENV=dict(gpu=STATE,controller='simulated')
ORACLE=dict(simulated=True)


def fake_row(cell):
    return dict(**{k:cell[k] for k in ('profile','mode','batch','config','session')},
        samples_seconds=[1.]*5,warmup_seconds=[1.]*2,candidates_per_second=float(cell['batch']),
        checked_calls=7,checked_candidates=cell['batch'],correct=True,cupy='14.2.0',cuda_runtime=12090,
        batch_policy='explicit-scope' if cell['config']==1 else 'direct-api')


def fake_run(home,cell,out,functional,args):
    required=int(cell['batch']*study.PROFILES[cell['profile']]['memory_cost']/1024*1.1+256)
    return dict(measurement=fake_row(cell),gpu_after=STATE,
        idle_gate=None if functional else dict(state=STATE,samples=[STATE]*5,required_free_mib=required))


class CommonTests(unittest.TestCase):
    def test_balanced_protocol(self):
        cells=study.plan()
        self.assertEqual(len(cells),175)
        self.assertEqual(len({r['id'] for r in cells}),175)
        self.assertEqual(Counter(r['phase'] for r in cells),dict(main=150,actual_salt=25))
        self.assertTrue(all(r['batch']==32 for r in cells))
        self.assertEqual(len(study.plan(True)),35)
        self.assertEqual(sum(r['batch']*7 for r in cells),39200)
        groups={}
        for r in cells:groups.setdefault((r['phase'],r['profile'],r['mode'],r['session']),[]).append(r['config'])
        for phase,p,m in {(r['phase'],r['profile'],r['mode']) for r in cells}:
            for position in range(5):
                self.assertEqual({groups[(phase,p,m,s)][position] for s in range(5)},set(range(1,6)))

    def test_worker_mismatch_rejected(self):
        cell=study.plan()[0];row=fake_row(cell)
        for key,value in [('batch',54),('correct',False),('checked_candidates',31),('batch_policy','direct-api'),
                          ('samples_seconds',[float('nan')]*5),('cuda_runtime',13020)]:
            bad=copy.deepcopy(row);bad[key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):study.validate_measurement(bad,cell)

    def test_fail_fast_resume_and_audit(self):
        with tempfile.TemporaryDirectory(prefix='simulated_common32_',dir=study.ROOT/'tmp') as tmp:
            home=Path(tmp)
            args=argparse.Namespace(resume=False,idle_timeout=1,worker_timeout=1)
            with patch.object(study,'run_cell',side_effect=fake_run),patch.object(study,'idle'),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(study.run(home,True,args,ENV,ORACLE),0)
                with patch.object(study,'run_cell',side_effect=RuntimeError('injected failure')):
                    self.assertEqual(study.run(home,False,args,ENV,ORACLE),2)
                failed=json.loads((home/'performance/results.json').read_text(encoding='utf-8'))
                self.assertEqual(len(failed['rows']),1)
                args.resume=True
                self.assertEqual(study.run(home,False,args,ENV,ORACLE),0)
                self.assertTrue(study.report(home)['complete'])
                result=json.loads((home/'performance/results.json').read_text(encoding='utf-8'))
                self.assertEqual(len(result['previous_failures']),1)
                with patch.object(study,'run_cell') as worker:
                    self.assertEqual(study.run(home,False,args,ENV,ORACLE),0)
                    worker.assert_not_called()
                changed=copy.deepcopy(ENV);changed['controller']='changed'
                with self.assertRaises(RuntimeError):study.run(home,False,args,changed,ORACLE)
                changed=copy.deepcopy(result);changed['rows'][0]['id']=changed['rows'][1]['id']
                study.save(home/'performance/results.json',changed)
                with self.assertRaises(RuntimeError):study.report(home)


if __name__=='__main__':unittest.main()
