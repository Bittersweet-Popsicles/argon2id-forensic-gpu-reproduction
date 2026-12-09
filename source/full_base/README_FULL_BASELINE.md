# 전체 실험 일괄 재현

이 패키지는 2026-10-19의 GPU API 주 실험/추가 실험/CPU 기준선과, 기존 논문의 Hashcat 7.1.2 보조 비교 조건을 **같은 실행 목록**으로 구성한다. 예전 PC의 결과를 재사용하는 방식이 아니라, 실행한 PC에서 각 조건을 새로 측정한다. 제목이나 논문 원고는 수정하지 않는다.

## 설치와 한 번에 실행

Windows x64, NVIDIA GPU 한 개, Python 3.12 x64, NVIDIA 드라이버, CUDA Toolkit 11.8, Visual Studio 2022 C++ 데스크톱 개발 도구와 Windows SDK가 기본 환경이다. 새 GPU가 CUDA 11.8에서 지원되지 않으면 별도 CUDA/CuPy 환경으로 구분하여 구성한다. 기본 환경의 상세 설치 설명과 소스 계보는 README.md에 있다.

압축은 C:\argon2-study처럼 짧은 경로에 풀고, **x64 Native Tools Command Prompt for VS 2022**에서 아래 명령을 실행한다.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
set "PATH=%CUDA_PATH%\bin;%PATH%"
python setup_all.py
python full_suite.py --output results\gpu_full
```

setup_all.py는 GPU 아키텍처를 감지해 외부 CUDA 구현 3종을 빌드하고, 동봉된 공식 Hashcat 7.1.2 원본 압축파일의 SHA-256을 확인하여 압축을 해제한다. Windows의 tar.exe를 사용한다. tar에서 7z 형식을 지원하지 않으면 Windows tar/7-Zip으로 vendor/hashcat-7.1.2.7z를 vendor 아래에 직접 풀 수 있다. DLL 경로는 상대 경로로 기록한다. 설치가 완료된 후 run_full.cmd를 실행하면 새 결과 폴더로 전체 실험을 시작한다.

## 고정된 실험 목록

|구분|조건|반복|총 실행 행|
|---|---|---|---:|
|GPU 주 실험|3 앱 파라미터, batch=54, fixed/distinct 16바이트 salt, GPU #1~#5|3세션, 각각 워밍업 2회와 측정 5회|90|
|단일 인자 변화|batch=32, fixed salt, 7개 파라미터 프로파일, GPU #1~#5|1세션, 워밍업 2회와 측정 5회|35|
|배치 민감도|LunaCam batch=16, fixed salt, GPU #1~#5|1세션, 워밍업 2회와 측정 5회|5|
|salt 길이 추가 확인|PPV batch=54, fixed32 salt, GPU #1~#5|1세션, 워밍업 2회와 측정 5회|5|
|CPU 기준선|3 앱 파라미터, 후보 1개, argon2-cffi|워밍업 2회와 측정 7회|3|
|Hashcat GPU #6|3 앱 파라미터, accel=54/auto, mode 34000, 8문자 ?a 마스크|조건별 5초 세션 3회|18|

전체 완료 기준은 **156행 성공**이다. Hashcat 사전 정답 검증과 준비/컴파일은 위 행 수에 포함하지 않는다. GPU API 주 실험의 정답 비교는 34,020건이며 추가 실험까지 합하면 44,310건이다. CPU 기준선은 단일 후보 호출이며 GPU 배치와 실행 모델이 다르다.

단일 인자 프로파일은 다음과 같다. 기준은 LunaCam의 m=65536 KiB, t=3, p=1이다.

|프로파일|m (KiB)|t|p|
|---|---:|---:|---:|
|m32768|32768|3|1|
|lunacam|65536|3|1|
|m131072|131072|3|1|
|t1|65536|1|1|
|t8|65536|8|1|
|p2|65536|3|2|
|p4|65536|3|4|

원래 실험과 같이 추가 실험은 1세션이다. 추가 실험을 3세션으로 확대하는 것은 재현과 구분되는 후속 설계다. 주 실험 실행 순서도 원래의 회전/역순 정책을 유지한다. 모든 API 호출은 원래 worker를 사용하며 54가 아닌 배치에서 GPU #1의 명시적 scope 정책을 유지한다. 동일한 합성 입력과 Argon2id v=19, 출력 32바이트를 사용한다.

## 전체 목록 점검, 재개, 단계별 실행

```bat
python full_suite.py --plan
python full_suite.py --output results\gpu_full --resume
```

--plan은 GPU 실행 없이 전체 156행 목록을 출력한다. --resume은 같은 GPU/소스/소프트웨어 환경에서 성공한 행을 유지하고 실패 또는 미실행 행을 재시도한다. 이전 실패 내역도 보관한다. 실험을 나누어 실행하려면 같은 폴더에 --phase main/control/cpu/hashcat과 --resume을 사용한다. 일부 단계만 완료하면 전체 complete는 false로 유지된다. 다른 PC에는 기존 결과 폴더를 복사하여 재개하지 않고 새 폴더에서 실행한다.

## 고정 조건과 장비 차이

전체 재현 실행에는 배치/파라미터/세션 수를 변경하는 옵션이 없다. VRAM 부족, 빌드 미지원 또는 타임아웃은 실패로 기록하며 나머지 조건을 진행한다. 배치를 자동 축소하거나 GPU 실패를 CPU 측정으로 대체하지 않는다. GPU API 유휴 기준은 원래와 같이 VRAM 사용량 3400 MiB 미만, GPU 사용률 50% 미만을 3회 연속 확인한다. 후보 메모리 수요에 대한 추가 여유 VRAM 사전 점검도 수행하며, 물리적으로 불가능한 조건은 실패로 남긴다. 대기 제한 기본값은 120초이고 worker 제한은 900초다. 원래 240초보다 긴 worker 제한은 느린 GPU의 유효 조건을 배제하지 않기 위한 것으로, 측정 구간이나 반복 수에는 영향을 주지 않는다.

batch=54, Threema는 Argon2 작업공간만 약 6.75 GiB다. 작은 GPU에서 실패한 조건은 논문 표에 실행 불가/메모리 부족으로 구분한다. 별도의 공통 batch=16 비교를 설계할 경우, 기존 benchmark.py로 **본 PC를 포함한 모든 GPU에서** 같은 작은 배치의 추가 실험을 수행한다. 해당 결과는 고정 배치 54 재현 표와 분리한다.

## Hashcat과 측정 경계

Hashcat 7.1.2 원본: https://hashcat.net/files/hashcat-7.1.2.7z

동봉 압축파일 SHA-256:
80db0316387794ce9d14ed376da75b8a7742972485b45db790f5f8260307ff98

기존 스크립트의 PHC 테스트 해시, 마스크, workload=3, CUDA backend, runtime=5, status timer=5와 accel54/auto 정책을 유지한다. accel54는 기존 명령과 같이 --force를 사용하며, auto 조건에는 적용하지 않는다. 이전처럼 속도 측정 명령에는 --self-test-disable을 유지하되, **각 프로파일의 CPU 생성 정답을 Hashcat이 실제로 복구하는 별도 사전 검증**을 먼저 수행한다. 이 검증에는 self-test-disable/force를 사용하지 않으며 실패 시 속도를 채택하지 않는다. restore/logfile 비활성화 옵션은 장비별 잔여 실행 파일을 막기 위한 것이며 속도 표본의 정의는 바꾸지 않는다. 이전 PC의 Hashcat 결과는 2026-09-29 보조 측정이고 GPU API 재측정은 2026-10-19이므로 같은 날짜에 전체 실험을 수행한 것으로 소급해 기술하지 않는다.

GPU #1~#5는 동기화된 host KDF batch API wall time, Hashcat은 마지막 progress>0 상태의 device speed다. accel54와 API batch54를 동일한 실행 단위로 해석하지 않는다. Hashcat 자동 동시성은 GPU/가용 VRAM마다 달라질 수 있으며, 상태 JSON과 로그를 함께 보존한다. Hashcat 버전 고정만으로 NVRTC/드라이버의 동일성이 보장되지는 않으므로 nvidia-smi와 환경 정보를 기록한다.

## 결과 파일과 논문 반영

- results.json: 환경, 전체 실험 계획, 성공/실패 행, 원시 표본과 요약
- gpu_api.csv: 주 실험과 추가 실험, batch/median(time), 시간 표본 CV
- cpu.csv: CPU 기준선
- hashcat.csv: Hashcat 3회 device speed 중앙값, 해당 속도 표본 CV
- summary.csv: 측정 단위를 명시한 전체 요약
- 조건별 log/worker.json: 실행 오류와 정답 검증 결과
- *.kat.json/log: Hashcat 별도 정답 검증 기록
- build_logs: 빌드 환경/아키텍처와 DLL 해시

API와 Hashcat 결과는 별도의 표로 비교한다. GPU가 달라질 때 CPU/메모리/드라이버도 함께 달라지면 이를 단순한 GPU 아키텍처만의 효과로 단정하지 않고 장비 환경 차이로 설명한다. 전원 모드, 전력 제한, 냉각, 실내 온도, 백그라운드 GPU 작업은 LAB_NOTES.md 양식에 기록한다. 자동 유휴 판정만으로 실행 중 간헐적 간섭을 완전히 배제하지는 못한다.

완료 여부는 results.json의 complete=true와 156행 성공을 기준으로 확인한다. 실패가 남으면 종료 코드는 2이며 완전 재현 성공으로 표시하지 않는다. 장비 간 분석 시 ZIP 원본, 결과 폴더, build_logs와 LAB_NOTES.md를 함께 보존한다.

여러 PC의 측정 결과를 단일 CSV로 모으려면 다음 명령을 사용한다. 부분 완료 결과는 complete=false 표시를 유지하며 각 PC의 기존 결과를 수정하지 않는다.

```bat
python compare_results.py PC_A\results.json PC_B\results.json --output comparison\all_gpus.csv
```
