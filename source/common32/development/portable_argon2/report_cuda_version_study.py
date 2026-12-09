"""Audit completed CUDA-stack measurements, then write a Korean results report."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuda_version_study as study

NAMES = dict(private_photo_vault='Private Photo Vault',threema='Threema',lunacam='LunaCam')


def audit_phase(result,functional):
    expected = study.plan(functional)
    assert result['complete'], 'Experiment is incomplete'
    assert result['plan']==expected, 'Plan mismatch'
    assert len(result['rows'])==len(expected), 'Row count mismatch'
    rows = {r['id']:r for r in result['rows']}
    assert len(rows)==len(expected), 'Duplicate row IDs'
    for cell in expected:
        row = rows[cell['id']]
        assert all(row[k]==v for k,v in cell.items()), 'Cell identity mismatch'
        assert row['status']=='ok'
        m = row['measurement']
        assert all(m[k]==cell[k] for k in ('profile','mode','batch','config','session'))
        assert m['correct'] and m['checked_calls']==7 and m['checked_candidates']==cell['batch']
        assert m['cupy']=='14.2.0' and m['cuda_runtime']==(12090 if cell['cuda']=='12.9' else 13020)
        times = m['samples_seconds']
        assert len(times)==5 and all(math.isfinite(t) and t>0 for t in times)
        assert len(m['warmup_seconds'])==2 and all(math.isfinite(t) and t>0 for t in m['warmup_seconds'])
        assert math.isclose(m['candidates_per_second'],cell['batch']/st.median(times),rel_tol=1e-10)
        if not functional:
            assert int(row['gpu_before']['used_mib'])<3400 and int(row['gpu_before']['utilization'])<10
            assert int(row['gpu_after']['used_mib'])<3400
    assert result['checked_outputs']==sum(c['batch']*7 for c in expected)


def audited_summary(result):
    groups = {}
    for row in result['rows']:
        key = tuple(row[k] for k in ('cuda','profile','mode','config'))
        groups.setdefault(key,[]).append(row)
    assert len(groups)==60
    stored = {tuple(r[k] for k in ('cuda','profile','mode','config')):r for r in result['summary']}
    assert len(stored)==len(result['summary'])==60
    for key,rows in groups.items():
        assert sorted(r['session'] for r in rows)==[0,1,2,3]
        times = [t for r in rows for t in r['measurement']['samples_seconds']]
        rates = [54/st.median(r['measurement']['samples_seconds']) for r in rows]
        s = stored[key]
        assert s['complete'] and s['sessions']==4 and s['samples']==20
        assert math.isclose(s['candidates_per_second'],54/st.median(times),rel_tol=1e-10)
        assert s['session_rates']==rates
        assert math.isclose(s['session_cv_percent'],100*st.stdev(rates)/st.mean(rates),abs_tol=1e-10)
    return stored


def first_session_sensitivity(result):
    """Three-session descriptive check; not a replacement for balanced AB/BA."""
    grouped = {}
    initial = {}
    for row in result['rows']:
        key = tuple(row[k] for k in ('cuda','profile','mode','config'))
        (initial if row['session']==0 else grouped).setdefault(key,[]).append(row)
    assert len(grouped)==len(initial)==60
    records = []
    for key,rows in grouped.items():
        assert sorted(r['session'] for r in rows)==[1,2,3] and len(initial[key])==1
        times = [t for r in rows for t in r['measurement']['samples_seconds']]
        assert len(times)==15
        later_rate = 54/st.median(times)
        first_rate = 54/st.median(initial[key][0]['measurement']['samples_seconds'])
        records.append(dict(zip(('cuda','profile','mode','config'),key),
                            later_three_rate=later_rate,first_session_rate=first_rate,
                            first_vs_later_percent=100*(first_rate/later_rate-1)))
    return records


def make_report(root):
    result = json.loads((root/'performance/results.json').read_text(encoding='utf-8'))
    functional = json.loads((root/'functional/results.json').read_text(encoding='utf-8'))
    audit_phase(functional,True)
    audit_phase(result,False)
    assert study.stable(functional['environments'])==study.stable(result['environments'])
    summary = audited_summary(result)
    sensitivity = first_session_sensitivity(result)
    sensitivity_map = {(r['cuda'],r['profile'],r['mode'],r['config']):r for r in sensitivity}
    environment = result['environments']['12.9']
    gpu = environment['gpu']
    build = environment['build']
    device_description = (f"물리적 장비는 {gpu['name']} 한 개이며 NVIDIA 드라이버 {gpu['driver']}를 사용하였다. "
                          f"MSVC {build['msvc']}, Windows SDK {build['windows_sdk']}, "
                          f"SM{build['architecture']} 타깃을 두 CUDA 구성에서 동일하게 적용하였다.")
    changes,rankings = [],[]
    lines = ['# CUDA 구성 변경에 따른 Argon2id 성능 비교','','## 1. 비교 목적과 환경 통제','',
        '동일한 Python과 CuPy 버전에서 CUDA 구성이 변경될 때 Argon2id 구현별 처리율과 성능 순위가 유지되는지 확인하였다. 먼저 두 환경의 컴파일러/런타임 버전을 확인하고, Argon2id 출력 일치를 검사한 다음 정식 성능 측정을 수행하였다.','',
        'Python 3.14.7 x64 일반 GIL 빌드, CuPy 14.2.0, NumPy 2.4.4, argon2-cffi 23.1.0과 저수준 바인딩 26.1.0을 공통으로 사용하였다. '+device_description,'',
        '|구성|CUDA 12.9|CUDA 13.2|','|---|---|---|',
        '|SDK 배포판|12.9.1|13.2.1|','|nvcc|12.9.86|13.2.78|',
        '|CUDA runtime 패키지|12.9.79|13.2.75|','|NVRTC|12.9.86|13.2.78|',
        '|CuPy 배포 패키지|cupy-cuda12x 14.2.0|cupy-cuda13x 14.2.0|','',
        'CuPy의 논리 버전은 동일하지만 CUDA 계열별 wheel은 서로 다른 바이너리이다. 따라서 본 비교는 NVRTC, CUDA 헤더, CuPy의 CUDA 계열별 빌드와 재컴파일한 네이티브 DLL을 함께 변경한 CUDA 구성 수준의 비교이다. nvcc만 변경한 단일 요인 실험과 구분한다.','',
        'CUDA 13 계열에서는 CuPy wheel에 내장된 runtime이 13.2임을 확인하여 NVRTC와 SDK도 13.2로 맞추었다. 초기 CUDA 13.0 호환성 점검은 정식 측정에서 제외하였다. 드라이버 교체나 시스템 CUDA 설치 변경 없이 작업공간 내 독립 환경을 사용하였다.','',
        '네이티브 구현 3종을 두 SDK에서 모두 재빌드하였다. CUDA 13 Windows의 기본 hybrid 런타임이 드라이버의 런타임을 선택하는 영향을 분리하기 위해 두 환경에 동일한 정적 cudart 연결을 적용하였다. 별도의 진단 함수를 통해 각 DLL이 보고하는 runtime 버전이 각각 12090과 13020임을 확인하였다. 해당 진단 함수는 측정 구간 밖에서 호출하며 Argon2id 계산 코드를 변경하지 않는다. [NVIDIA nvcc 문서](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-compiler-driver-nvcc/index.html)','',
        '## 2. 비교 구현과 입력 조건','',
        '구현 #1~#5는 서로 다른 물리적 GPU가 아니라 기존 실험의 GPU #1~#5에 대응하는 구현/설정 식별자이다.','',
        '|식별자|구현/설정|출처 식별|','|---|---|---|',
        '|구현 #1|연구 대상 CuPy/CUDA 구현|동봉 gpu_argon2_cuda.py 및 MANIFEST.json|',
        '|구현 #2|shared memory|omos/argon2-gpu master, d97e482f7ae2e277cc0c78fb8f6e9677831000d3|',
        '|구현 #3|warp shuffle, 동적 참조|omos/argon2-gpu warp-shuffle, 887c6ea1050e99049108dd692eac72011892906d|',
        '|구현 #4|warp shuffle/shared 혼합|omos/argon2-gpu warp-shuffle-shared, 8b737c9cade1460813e0e8b2cf8b2d8fc020138e|',
        '|구현 #5|구현 #3의 참조 사전 계산 설정|구현 #3과 동일 소스, precompute_refs=True|','',
        '외부 소스는 [omos/argon2-gpu](https://gitlab.com/omos/argon2-gpu)에서 유래한다. 후보별 salt 초기화 보조 함수와 호환 처리가 적용된 기존 고정 사본을 사용하였다. 이번 빌드에는 두 환경에 같은 정적 런타임 연결과 버전 진단 함수를 추가하였다. 변경 전후 파일 해시를 build_info.json에 기록하였다. 구현 #2~#5는 독립된 연구 4건이 아니라 동일 연구 계열의 구현/설정이다.','',
        '|앱 파라미터 프로파일|m (KiB)|t|p|','|---|---:|---:|---:|',
        '|Private Photo Vault|65536|5|4|','|Threema|131072|8|1|','|LunaCam|65536|3|1|','',
        'Argon2id v=19, 32바이트 출력과 16바이트 합성 후보를 사용하였다. fixed는 동일한 16바이트 salt, distinct는 후보마다 다른 16바이트 salt이다. 실제 앱에서 관찰한 KDF 파라미터를 적용한 통제 실험으로, 앱 입력 전처리나 복호화 전체 실행을 포함하지 않는다.','',
        '## 3. 정답 검증과 측정 절차','',
        '먼저 batch=2에서 2개 CUDA 구성, 3개 프로파일, 두 salt 방식 및 5개 구현을 조합한 60개 조건을 검증하였다. 각 조건의 워밍업 2회와 반복 5회에서 모든 후보의 32바이트 출력을 고정된 CPU 참조값과 대조하였다. 총 840개 출력 비교가 일치하였으며, 이 단계의 시간은 성능 결과로 사용하지 않았다.','',
        '정식 측정은 batch=54에서 조건별 워밍업 2회와 측정 5회를 한 세션으로 하여 4세션을 수행하였다. CUDA 실행 순서는 12.9/13.2, 13.2/12.9, 12.9/13.2, 13.2/12.9 순으로 배치하여 먼저 실행하는 횟수를 맞추었다. 구현 순서는 세션별 회전/역순 정책을 적용하였다. 총 240개 조건과 1,200개 시간 표본을 확보하였으며 워밍업을 포함한 90,720개 출력 비교가 모두 일치하였다.','',
        '측정 전 GPU 메모리 사용량 3400 MiB 미만 및 GPU 사용률 10% 미만을 0.5초 간격으로 5회 연속 확인하였다. 측정 후에는 메모리 사용량 3400 MiB 미만을 확인하였다. GPU 실패의 CPU 대체나 batch 축소는 수행하지 않았다. GPU 온도, 클럭과 전력의 측정 전후 관찰값은 원시 결과에 보존하였다. 이들은 연속 모니터링이나 고정 클럭 통제를 의미하지 않는다.','',
        '측정 경계는 동기화한 host KDF batch API 호출이다. H2D/D2H와 API 내부의 초기/최종 처리를 포함하며, 컨텍스트 생성/최초 컴파일 및 외부 구현의 사전 준비는 제외한다. 순수 CUDA fill 커널 시간이나 앱 전체 실행 시간과 구분한다. API 처리율은 54를 4세션의 총 20개 시간 표본 중앙값으로 나누어 계산하였다. 세션별 중앙값 처리율도 별도로 보존하여 같은 세션의 연속 호출을 독립 실험으로 취급하지 않았다.','',
        '## 4. 조건별 측정 결과','']
    for profile,name in NAMES.items():
        for mode in ('fixed','distinct'):
            lines += [f'### {name}, {mode} salt','','|구현|CUDA 12.9 (후보/초)|CUDA 13.2 (후보/초)|변화율|세션 CV: 12.9 / 13.2|',
                      '|---|---:|---:|---:|---:|']
            for config in range(1,6):
                a,b = (summary[(v,profile,mode,config)] for v in study.VERSIONS)
                delta = 100*(b['candidates_per_second']/a['candidates_per_second']-1)
                changes.append(dict(profile=profile,mode=mode,config=config,change_percent=delta,
                                    rate_129=a['candidates_per_second'],rate_132=b['candidates_per_second'],
                                    session_cv_129=a['session_cv_percent'],session_cv_132=b['session_cv_percent']))
                lines.append(f'|구현 #{config}|{a["candidates_per_second"]:.2f}|{b["candidates_per_second"]:.2f}|{delta:+.2f}%|{a["session_cv_percent"]:.2f}% / {b["session_cv_percent"]:.2f}%|')
            lines += ['','변화율은 (13.2 처리율 / 12.9 처리율 − 1) × 100이다. 세션 CV는 4개 세션 처리율의 표본 표준편차/평균으로 계산하였다.','']
            for version in study.VERSIONS:
                order = sorted(range(1,6),key=lambda c:summary[(version,profile,mode,c)]['candidates_per_second'],reverse=True)
                rankings.append(dict(profile=profile,mode=mode,cuda=version,point_estimate_ranking=order))
    stable_ranks = stable_winners = 0
    winner_gaps = []
    lines += ['## 5. 순위 비교와 해석 범위','','|프로파일|salt|CUDA 12.9의 순위|CUDA 13.2의 순위|','|---|---|---|---|']
    for profile,name in NAMES.items():
        for mode in ('fixed','distinct'):
            ranks = [next(r['point_estimate_ranking'] for r in rankings if (r['cuda'],r['profile'],r['mode'])==(v,profile,mode)) for v in study.VERSIONS]
            stable_ranks += ranks[0]==ranks[1]
            stable_winners += ranks[0][0]==ranks[1][0]
            for version,rank in zip(study.VERSIONS,ranks):
                a,b = (summary[(version,profile,mode,c)]['candidates_per_second'] for c in rank[:2])
                winner_gaps.append(100*(a/b-1))
            labels = [' > '.join(f'#{c}' for c in rank) for rank in ranks]
            lines.append('|'+ '|'.join([name,mode,*labels])+'|')
    delta_values = [r['change_percent'] for r in changes]
    lines += ['',f'총 6개 프로파일/salt 조합 중 전체 순위가 유지된 경우는 {stable_ranks}개이고, 최상위 구현이 유지된 경우는 {stable_winners}개이다. 30개 구현별 조건에서 처리율 변화의 점 추정 범위는 {min(delta_values):+.2f}%~{max(delta_values):+.2f}%로 관찰되었다.','',
        f'같은 구성과 입력 조건에서 최상위 구현과 두 번째 구현의 처리율 차이는 {min(winner_gaps):.2f}%~{max(winner_gaps):.2f}%였다. CUDA 구성별 변화율과는 서로 다른 비교이므로 각각의 조건을 구분하여 해석한다.','',
        '전체 순위가 달라진 조건은 위 표에서 확인할 수 있다. 특히 인접한 처리율의 순위 차이는 세션 CV와 함께 해석한다.','',
        '위 순위는 중앙값 처리율의 단순 순서이다. 작은 차이나 순위 역전을 통계적으로 유의한 우위로 해석하려면 추가 반복과 불확실성 평가가 필요하다. 본 실험의 세션은 같은 PC에서 순차 수행되었으므로 독립된 날짜나 여러 장비의 반복 실험으로 일반화하지 않는다.','',
        '구현 #1에는 CuPy/NVRTC 경로 변경이 적용되며, 구현 #2~#5에는 새 SDK로 재빌드한 네이티브 코드가 적용된다. 자동 튜닝의 실행 구성 선택과 host 처리 변동도 관찰값에 포함된다. 본 비교만으로 개별 컴파일 최적화나 특정 CUDA 기능의 인과 효과를 분리하지 않는다.','',
        '구현 #5의 참조 사전 계산은 컨텍스트 준비에 포함되어 측정 구간 밖에 있다. 구현 #1은 API 호출 내부에서 참조 스케줄을 생성한다. 구현 #3/#5 또한 동일 launch geometry에서 참조 계산만 분리한 비교가 아니다. 따라서 본 결과는 고정된 API 경계의 구현 수준 비교이다.','',
        '이전 CuPy 버전 비교에서 사용한 CUDA 11.8 네이티브 DLL과 이번 CUDA 12.9/13.2 재빌드 DLL은 서로 다르다. 이전 처리율을 이번 CUDA 12.9의 기준값으로 재사용하지 않았다. 기존 원고와 과거 실험은 변경하지 않았으며, Hashcat과 앱 전체 실행은 이번 비교 범위에 포함하지 않았다.','',
        f'전체 정식 조건 240개가 완료되었다. 정식 실행에서 보존된 이전 중단/실패 행은 {len(result.get("previous_failures",[]))}개이다. 실패한 행의 시간은 채택하지 않았고 재개 시 환경/소스 동일성을 확인하였다.','',
        '장비별 백그라운드 GPU 작업과 유휴 대기 종료 이력은 별도로 기록한다. 예비 실행이나 실패 행의 시간은 정식 요약에서 제외한다.','',
        '## 6. 첫 세션 제외 민감도 점검','',
        '실행 순서에 따른 민감도를 살펴보기 위해 첫 세션을 제외한 나머지 세 세션의 15개 시간 표본으로 처리율을 다시 계산하였다. 이 점검은 완전한 4세션 결과를 대체하지 않는다. 세 세션만 남기면 CUDA 구성의 선행 횟수가 12.9 한 번, 13.2 두 번으로 달라진다.','',
        '|프로파일|salt|첫 세션 제외 시 CUDA 12.9 순위|첫 세션 제외 시 CUDA 13.2 순위|','|---|---|---|---|']
    sensitivity_ranks = {}
    sensitivity_changes = []
    for profile,name in NAMES.items():
        for mode in ('fixed','distinct'):
            ranks = []
            for version in study.VERSIONS:
                rank = sorted(range(1,6),key=lambda c:sensitivity_map[(version,profile,mode,c)]['later_three_rate'],reverse=True)
                sensitivity_ranks[(version,profile,mode)] = rank
                ranks.append(rank)
            lines.append('|'+ '|'.join([name,mode,*[' > '.join(f'#{c}' for c in rank) for rank in ranks]])+'|')
            for config in range(1,6):
                a,b = (sensitivity_map[(v,profile,mode,config)]['later_three_rate'] for v in study.VERSIONS)
                sensitivity_changes.append(100*(b/a-1))
    sensitivity_stable_full = sum(sensitivity_ranks[('12.9',p,m)]==sensitivity_ranks[('13.2',p,m)]
                                  for p in NAMES for m in ('fixed','distinct'))
    sensitivity_stable_winner = sum(sensitivity_ranks[('12.9',p,m)][0]==sensitivity_ranks[('13.2',p,m)][0]
                                    for p in NAMES for m in ('fixed','distinct'))
    early_ppv = [r['first_vs_later_percent'] for r in sensitivity
                 if r['cuda']=='12.9' and r['profile']=='private_photo_vault']
    lines += ['',f'첫 세션을 제외하면 6개 조합 중 전체 순위가 유지된 경우는 {sensitivity_stable_full}개, 최상위 구현이 유지된 경우는 {sensitivity_stable_winner}개이다. 30개 구현별 조건의 CUDA 13.2 대비 처리율 변화 점 추정 범위는 {min(sensitivity_changes):+.2f}%~{max(sensitivity_changes):+.2f}%이다.','',
        f'첫 세션의 CUDA 12.9 Private Photo Vault 10개 조건에서, 해당 첫 세션의 처리율은 나머지 세 세션 중앙값 기반 처리율에 비해 {min(early_ppv):+.2f}%~{max(early_ppv):+.2f}% 범위였다. 이 차이는 실행 시점, 주변 GPU 작업 및 측정 변동이 함께 작용한 값이므로 특정 원인 하나의 효과로 해석하지 않는다. 조건별 값은 performance/sensitivity.csv에 남겼다.','',
        '## 7. 출처와 원시 기록','','[CUDA 12.9.1 공식 구성 목록](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.9.1.json), [CUDA 13.2.1 공식 구성 목록](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.1.json)을 기준으로 SDK 구성요소를 확보하고 배포 해시를 검증하였다. CUDA 드라이버 호환 범위는 [NVIDIA CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)를 참조하였다.','',
        'performance/results.json과 개별 worker.json/log는 정식 측정 원시 자료이며, functional/results.json은 별도 정답 검증이다. summary.csv에는 세션별 처리율을, comparisons.csv에는 두 구성 간 변화율과 세션 CV를, sensitivity.csv에는 첫 세션과 나머지 세 세션의 처리율을 기록하였다. environments_verified.json, build_info.json, MANIFEST.json 및 pip 설치 기록으로 환경/소스/바이너리를 식별한다.','']
    (root/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    with (root/'performance/comparisons.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(changes[0])); writer.writeheader(); writer.writerows(changes)
    with (root/'performance/sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(sensitivity[0])); writer.writeheader(); writer.writerows(sensitivity)
    audit = dict(complete=True,performance_successes=240,checked_outputs=90720,functional_checked_outputs=840,
                 results_sha256=hashlib.sha256((root/'performance/results.json').read_bytes()).hexdigest(),
                 functional_sha256=hashlib.sha256((root/'functional/results.json').read_bytes()).hexdigest(),
                 changes=changes,rankings=rankings,stable_full_rank_groups=stable_ranks,stable_winner_groups=stable_winners,
                 winner_vs_runner_up_gap_range_percent=[min(winner_gaps),max(winner_gaps)],
                 sensitivity=dict(excluding_session_zero=True,rows=sensitivity,stable_full_rank_groups=sensitivity_stable_full,
                                  stable_winner_groups=sensitivity_stable_winner,change_range_percent=[min(sensitivity_changes),max(sensitivity_changes)],
                                  early_ppv_129_first_vs_later_range_percent=[min(early_ppv),max(early_ppv)]),
                 limitation='CUDA stack comparison; point-estimate ranks, not a significance test')
    (root/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study',type=Path,default=study.HOME)
    args = parser.parse_args()
    audit = make_report(args.study)
    print('REPORT COMPLETE',args.study/'report.md')
    print('Stable ranks:',audit['stable_full_rank_groups'],'/6; stable winners:',audit['stable_winner_groups'],'/6')
    print('Change range (%):',min(r['change_percent'] for r in audit['changes']),max(r['change_percent'] for r in audit['changes']))
