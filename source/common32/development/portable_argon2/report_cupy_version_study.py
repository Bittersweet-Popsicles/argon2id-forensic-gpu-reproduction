"""Generate an auditable report from actual controlled CuPy measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSIONS = ('14.0.0', '14.1.0', '14.2.0')
NAMES = dict(private_photo_vault='Private Photo Vault', threema='Threema', lunacam='LunaCam')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, default=ROOT/'output/cv')
    args = parser.parse_args()
    path = args.study/'performance/results.json'
    result = json.loads(path.read_text(encoding='utf-8'))
    functional = json.loads((args.study/'functional/results.json').read_text(encoding='utf-8'))
    rows = result['rows']
    successful = [r for r in rows if r['status']=='ok']
    complete = result['complete'] and len(successful)==270 and len(result['summary'])==90
    if complete:
        assert functional['complete'] and functional['checked_outputs']==1260
        assert result['checked_outputs']==102060
        assert all(s['complete'] and s['sessions']==3 and s['samples']==15 for s in result['summary'])
        assert len({r['id'] for r in rows})==270
        for row in rows:
            assert row['measurement']['correct'] and row['measurement']['checked_calls']==7
            assert row['measurement']['checked_candidates']==54
            assert int(row['gpu_before']['used_mib'])<3400 and int(row['gpu_before']['utilization'])<10
            assert int(row['gpu_after']['used_mib'])<3400
    lines = ['# CuPy 버전 변화에 따른 Argon2id 성능 비교', '',
             '## 비교 목적과 실험 조건', '',
             '동일한 Argon2id 파라미터에서 CuPy 업데이트가 처리율과 구현별 성능 순위에 미치는 영향을 확인하였다. Python, NumPy와 CUDA 구성요소를 함께 변경한 이전 환경 간 비교와 구분하기 위해 CuPy만 변화시켰다.', '',
             'Python 3.14.7 x64 일반 GIL 빌드, NumPy 2.4.4, CUDA runtime 12.9 및 NVRTC 12.9, NVIDIA 드라이버 591.86과 RTX 4070 SUPER를 사용하였다. argon2-cffi와 저수준 바인딩을 포함한 나머지 설치 패키지 버전도 동일하게 고정하였다. 환경별 독립된 runtime, 작업 프로세스와 JIT 캐시 경로를 사용하였다.', '',
             'GPU #1의 CUDA 코드는 동일한 CuPy RawKernel 소스로 유지하였다. GPU #2~#5는 기존 CUDA Toolkit 11.8로 빌드한 동일한 네이티브 DLL을 사용하였다. 실제 로드된 NVRTC와 네이티브 CUDA runtime의 파일 해시, CUDA 헤더와 설치한 runtime DLL의 해시를 대조하였다. 따라서 본 비교에서 네이티브 DLL의 내부 코드를 CuPy 버전에 맞추어 재컴파일하지 않았다.', '',
             '이 문서에서 GPU #1~#5는 서로 다른 GPU 장비가 아니라 기존 원고의 GPU 구현/설정 비교군 식별자이다. 물리적 실험 GPU는 RTX 4070 SUPER 한 개이다.', '',
             '|비교군|구현/설정|소스 식별|', '|---|---|---|',
             '|GPU #1|연구 대상 CuPy/CUDA 구현|동봉 gpu_argon2_cuda.py, SHA-256 9ee9721421b81120d83e224bf586caa5e3d1508116522d48fc3aebd962988630|',
             '|GPU #2|shared memory|omos/argon2-gpu master, d97e482f7ae2e277cc0c78fb8f6e9677831000d3|',
             '|GPU #3|warp shuffle, 동적 참조|omos/argon2-gpu warp-shuffle, 887c6ea1050e99049108dd692eac72011892906d|',
             '|GPU #4|warp shuffle/shared 혼합|omos/argon2-gpu warp-shuffle-shared, 8b737c9cade1460813e0e8b2cf8b2d8fc020138e|',
             '|GPU #5|GPU #3의 참조 사전 계산 설정|GPU #3과 동일 소스, precompute_refs=True|', '',
             '외부 소스 저장소는 [omos/argon2-gpu](https://gitlab.com/omos/argon2-gpu)이다. 위 커밋을 기반으로 후보별 salt 초기화 보조 함수와 로컬 호환 처리를 적용한 기존 실험 사본을 그대로 사용하였다. GPU #2~#5는 독립된 연구 4건이 아니라 같은 연구 계열의 구현/설정이며, CuPy 세 버전 역시 새로운 최적화 구현 3개로 계산하지 않는다. 파일별 실제 버전은 환경별 MANIFEST.json과 동봉 소스로 식별한다.', '',
             '|프로파일|m (KiB)|t|p|', '|---|---:|---:|---:|',
             '|Private Photo Vault|65536|5|4|', '|Threema|131072|8|1|', '|LunaCam|65536|3|1|', '',
             'Argon2id v=19, 출력 32바이트, 16바이트 합성 후보와 16바이트 salt를 사용하였다. fixed는 동일한 salt, distinct는 후보마다 다른 salt를 의미한다. 본 조건은 앱 파라미터를 사용한 통제 실험이며 앱의 실제 입력 전처리나 복호화 전체 실행을 포함하지 않는다.', '',
             '## 검증과 측정 절차', '',
             '먼저 batch=2로 3개 버전, 3개 프로파일, 두 가지 salt 및 GPU #1~#5의 90개 조건에서 출력 일치를 검사하였다. 이 단계의 시간은 성능 결과에 포함하지 않았다.', '',
             '정식 실험은 batch=54, 조건별 워밍업 2회와 측정 5회를 한 세션으로 하여 3세션을 수행하도록 설계하였다. 세션별 CuPy 실행 순서는 14.0/14.1/14.2, 14.1/14.2/14.0, 14.2/14.0/14.1 순으로 회전하였다. 구현 순서도 기존 실험의 회전/역순 정책을 유지하였다.', '',
             '정식 측정 전 GPU 메모리 사용량 3400 MiB 미만 및 GPU 사용률 10% 미만을 0.5초 간격으로 5회 연속 확인하였다. 사용률 기준은 기존 실험의 50% 미만보다 강화한 추가 통제이며, 대기 시간은 측정값에 포함하지 않았다. GPU 실패를 CPU 계산으로 대체하거나 batch를 축소하지 않았다.', '',
             '**측정 경계는 동기화한 host KDF batch API 호출 시간이다. 순수 CUDA fill 커널의 실행 시간이나 애플리케이션 전체 실행 시간이 아니다.** H2D/D2H와 각 구현의 배치 API 내부 처리는 포함하고, 컨텍스트 준비/최초 컴파일/외부 구현의 사전 준비는 원래 worker의 측정 구간에 따라 분리하였다.', '',
             '## 완료 현황', '',
             f'- 정답 검증: {len(functional["rows"])} / 90개 조건, {functional.get("checked_outputs", 0):,}개 출력 비교, complete={functional["complete"]}',
             f'- 정식 측정: {len(successful)} / 270개 조건 성공, {result.get("checked_outputs", 0):,}개 출력 비교, complete={complete}', '',
             f'- 보존한 이전 중단/실패 행: {len(result.get("previous_failures", []))}개. 재개 시 동일한 소프트웨어/소스와 GPU 환경을 확인하고 성공한 행을 유지하였다. 실패한 행의 시간은 채택하지 않았다.', '',
             'API 처리율은 54를 3개 세션의 총 15개 시간 표본 중앙값으로 나눈 값이다. 세션별 처리율도 별도로 보존한다. 동일 세션의 연속 호출을 서로 독립적인 실험 세션으로 취급하지 않았다.', '']
    if not complete:
        lines += ['전체 결과가 완료되지 않아 아래 값은 진행 중인 관찰값이며 최종 버전 비교 결론으로 사용하지 않는다.', '']
    summary = result.get('summary', [])
    grouped = {(r['cupy'],r['profile'],r['mode'],r['config']):r for r in summary}
    deltas = []
    ranking = []
    for profile, name in NAMES.items():
        for mode in ('fixed','distinct'):
            lines += [f'## {name}, {mode} salt', '',
                      '|구현|CuPy 14.0.0|CuPy 14.1.0|CuPy 14.2.0|14.2 / 14.0 변화율|',
                      '|---|---:|---:|---:|---:|']
            for config in range(1,6):
                entries = [grouped.get((v,profile,mode,config)) for v in VERSIONS]
                rates = [r['candidates_per_second'] if r and r['complete'] else None for r in entries]
                change = 100*(rates[2]/rates[0]-1) if rates[0] is not None and rates[2] is not None else None
                if change is not None:
                    deltas.append(dict(profile=profile,mode=mode,config=config,change_percent=change))
                text = [f'{rate:.2f}' if rate is not None else '미완료' for rate in rates]
                lines.append(f'|GPU #{config}|'+ '|'.join(text)+'|'+(f'{change:+.2f}%' if change is not None else '미완료')+'|')
            lines += ['', '단위: 후보/초. complete인 3세션 결과만 표에 표시하였다.', '']
            for version in VERSIONS:
                candidates = [r for r in summary if r['profile']==profile and r['mode']==mode and r['cupy']==version and r['complete']]
                if len(candidates)==5:
                    ordered = sorted(candidates, key=lambda r:r['candidates_per_second'], reverse=True)
                    ranking.append(dict(profile=profile,mode=mode,cupy=version,
                                        point_estimate_ranking=[r['config'] for r in ordered],
                                        best_config=ordered[0]['config']))
    if complete:
        current_changes = [d['change_percent'] for d in deltas if d['config']==1]
        lines += ['## 측정 결과의 관찰', '',
                  f'CuPy 경로를 직접 사용하는 GPU #1에서 14.0.0 대비 14.2.0의 처리율 변화는 6개 프로파일/salt 조합에서 {min(current_changes):+.2f}%~{max(current_changes):+.2f}% 범위로 관찰되었다. 이 범위는 통계적 신뢰구간이 아니라 조건별 점 추정값의 범위이다.', '',
                  '|프로파일|salt|14.0.0의 최상위|14.1.0의 최상위|14.2.0의 최상위|',
                  '|---|---|---|---|---|']
        stable_groups = 0
        for profile,name in NAMES.items():
            for mode in ('fixed','distinct'):
                best = [next(r['best_config'] for r in ranking if r['profile']==profile and r['mode']==mode and r['cupy']==v) for v in VERSIONS]
                stable_groups += len(set(best))==1
                lines.append('|'+ '|'.join([name,mode,*[f'GPU #{b}' for b in best]])+'|')
        lines += ['', f'중앙값 처리율 기준 최상위 구현은 총 6개 프로파일/salt 조합 중 {stable_groups}개에서 세 버전 모두 동일하였다. 이는 관찰한 환경과 조건의 순위 안정성에 대한 결과이며, 모든 CuPy 업데이트나 다른 CUDA/GPU 환경에서 같은 순위가 유지됨을 의미하지 않는다.', '']
    lines += ['## 해석 범위', '',
              '처리율의 단순 순위와 통계적 성능 우위는 구분한다. 세션 수는 3회이므로 작은 변화율이나 순위 역전은 세션 변동성과 함께 해석할 필요가 있다. 환경별 session_cv_percent와 session_rates는 summary.csv 및 results.json에서 확인할 수 있다.', '',
              'CuPy 변경은 GPU #1의 컴파일/배열/실행 경로에 직접 관계되지만, GPU #2~#5의 고정된 네이티브 커널 자체가 업데이트되었다는 의미는 아니다. 이들 구현에서도 관찰되는 차이는 host 호출과 동기화, 실행 변동을 포함하여 해석한다. 이 실험만으로 CUDA 버전 변경의 효과나 다른 GPU에서의 동일 경향을 일반화하지 않는다.', '',
              '네이티브 구현의 런타임 튜닝 정책도 원래 코드대로 유지하였다. 튜닝이 선택한 실행 구성과 측정 변동에 따른 차이를 CuPy 변경의 인과 효과로 곧바로 해석하지 않는다. 세션별 결과를 함께 확인하고 작은 순위 차이는 후속 반복 검증 대상으로 구분한다.', '',
              'GPU #5의 참조 사전 계산은 컨텍스트 준비에 포함되어 주 측정에서 제외되고, GPU #1은 API 호출 안에서 참조 스케줄을 생성한다. GPU #3/#5의 비교는 같은 launch geometry에서 참조 계산만 분리한 실험이 아니다. 이 경계는 기존 worker대로 유지한 구현 수준 API 비교의 범위이다.', '',
              'Hashcat은 CuPy를 사용하지 않는 별도 실행 파일이므로 이번 CuPy 단일 변수 비교에서 제외하였다. 기존 원고와 과거 측정 결과는 변경하지 않았다.', '',
              '원시 결과: performance/results.json, performance/summary.csv, performance/comparisons.csv 및 개별 worker.json/log. 정답 검증은 functional/results.json에 별도로 보존하였다.', '']
    (args.study/'report.md').write_text('\n'.join(lines), encoding='utf-8')
    audit = dict(complete=complete, performance_successes=len(successful),
                 performance_expected=270, checked_outputs=result.get('checked_outputs',0),
                 functional_checked_outputs=functional.get('checked_outputs',0),
                 results_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), changes=deltas,
                 rankings=ranking, limitation='point-estimate ranks are not a statistical-significance test')
    (args.study/'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print('Report:', args.study/'report.md', 'complete=', complete)
    if complete:
        print('14.2 / 14.0 changes (%):', [(d['profile'],d['mode'],d['config'],round(d['change_percent'],2)) for d in deltas])


if __name__=='__main__':
    main()
