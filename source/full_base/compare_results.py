"""Combine complete/partial full-suite results without merging measurement boundaries."""
import argparse
import csv
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('results',nargs='+',type=Path,help='results.json from each PC')
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
if args.output.exists(): raise FileExistsError(args.output)
rows=[]
for path in args.results:
    result=json.loads(path.read_text(encoding='utf-8'))
    env=result['environment']; gpu=env['gpu']
    for summary in result.get('summary',[]):
        rows.append(dict(result_file=str(path.resolve()),complete=result['complete'],
                         gpu=gpu['name'],gpu_uuid=gpu['uuid'],vram_mib=gpu['total_mib'],driver=gpu['driver'],
                         cpu=env['cpu'],python=env['python'],cupy=env['cupy'],cuda_runtime=env['cuda_runtime'],
                         manifest=result['source_manifest_sha256'],**summary))
if not rows: raise RuntimeError('No measured summaries')
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
print('Wrote',len(rows),'condition summaries; compare matching phase/profile/batch/config/policy/units only')
