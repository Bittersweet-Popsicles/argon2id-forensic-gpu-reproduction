"""Collect common32 measurements and build evidence, excluding runtimes and caches."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=ROOT/'output/common32_20261105')
    args=parser.parse_args();study=args.study.resolve()
    environment=json.loads((study/'environment_verified.json').read_text(encoding='utf-8'))
    files={}
    for directory in ('functional','performance','references'):
        for path in (study/directory).rglob('*'):
            if path.is_file():files[directory+'/'+path.relative_to(study/directory).as_posix()]=path
    for name in ('environment_verified.json','reference_provenance.json','report.md','audit.json'):
        p=study/name
        if p.exists():files[name]=p
    for path in (ROOT/'output/v26/full/build_logs').glob('*'):
        if path.is_file():files['build_logs/'+path.name]=path
    for name,expected in environment['controllers'].items():
        p=HERE/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:raise RuntimeError('Controller changed since measurement: '+name)
        files['controllers/'+name]=p
    files['controllers/README_COMMON32.md']=HERE/'README_COMMON32.md'
    gpu=re.sub('[^A-Za-z0-9]+','_',environment['gpu']['name']).strip('_')
    target=ROOT/'output'/('Argon2id_common32_'+gpu+'_'+time.strftime('%Y%m%d_%H%M%S')+'.zip')
    if target.exists():raise FileExistsError(target)
    data={name:p.read_bytes() for name,p in sorted(files.items())}
    manifest={name:hashlib.sha256(value).hexdigest() for name,value in data.items()}
    data['RESULT_MANIFEST.json']=json.dumps(manifest,indent=2).encode('utf-8')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name,value in data.items():z.writestr(name,value)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,h in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
    print('RESULT ZIP',target)
    print('FILES',len(data),'BYTES',target.stat().st_size,'SHA256',hashlib.sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':main()
