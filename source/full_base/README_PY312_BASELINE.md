# 다른 PC에서의 Argon2id 성능 재현

**전체 실험 일괄 재현은 README_FULL.md를 따른다.** 이 문서 아래의 benchmark.py는 배치/파라미터를 선택하는 별도 실험용 인터페이스다. 전체 패키지에는 Hashcat 원본 압축파일도 포함되어 있으며 setup_all.py와 full_suite.py가 전체 실행을 담당한다.

## 범위

Windows x64와 NVIDIA CUDA GPU를 대상으로 한다. 실제 앱 데이터, PIN, salt, 복호화 키는 포함하지 않는다. 앱에서 관찰한 KDF 파라미터와 합성 후보를 사용한다. AMD/Intel GPU, Linux용 실행 패키지는 아니다.

|프로파일|m (KiB)|t|p|출력|
|---|---:|---:|---:|---:|
|private_photo_vault|65536|5|4|32 bytes|
|threema|131072|8|1|32 bytes|
|lunacam|65536|3|1|32 bytes|

Private Photo Vault는 iOS 분석 경로이며 Android 경로와 구분한다. 기본 salt는 합성 16바이트다. PPV에서 관찰한 32바이트 salt 길이의 추가 조건은 `--modes fixed32`로 실행한다. 앱 전체 복호화나 후보 생성기의 성능은 측정하지 않는다.

## 비교군과 출처

|표기|구현|출처/커밋|
|---|---|---|
|GPU #1|연구 대상 CuPy/CUDA 구현|동봉 src/runner/gpu_argon2_cuda.py, gpu_argon2_cuda_kernel.inc와 MANIFEST.json|
|GPU #2|shared memory|omos/argon2-gpu master, d97e482f7ae2e277cc0c78fb8f6e9677831000d3|
|GPU #3|warp shuffle, 동적 참조|omos/argon2-gpu warp-shuffle, 887c6ea1050e99049108dd692eac72011892906d|
|GPU #4|warp shuffle/shared 혼합|omos/argon2-gpu warp-shuffle-shared, 8b737c9cade1460813e0e8b2cf8b2d8fc020138e|
|GPU #5|GPU #3의 참조 사전 계산 설정|GPU #3과 동일 소스, precompute_refs=True|

외부 소스: https://gitlab.com/omos/argon2-gpu . 외부 4개 설정은 독립 연구 4건이 아니라 같은 연구 계열의 구현/설정이다. Hashcat GPU #6은 이 패키지의 자동 실험에 포함하지 않았다. 기존 측정값을 새로운 PC의 결과로 복사하지 않는다. CPU argon2-cffi는 모든 GPU 출력의 정답 검증에 사용하며 별도 CPU 처리량 비교는 포함하지 않는다.

## 준비

동봉 외부 소스는 위 커밋을 기반으로 기존 실험에서 사용한 로컬 호환 사본이다. 후보마다 salt를 전달하는 setPasswordWithSalt 초기화 보조 함수를 포함하며, 상위 저장소의 무수정 배포본과 구분한다. GPU #3/#5는 프로젝트의 argon2-gpu-upstream 사본을 warp-shuffle 디렉터리에 배치하였다. 파일별 실제 배포 버전은 MANIFEST.json으로 식별한다.

1. ZIP을 짧은 영문 경로(예: C:\argon2-study)에 풀고 Python 3.12 x64, NVIDIA 드라이버, CUDA Toolkit 11.8, Visual Studio 2022의 C++ 데스크톱 개발 도구/Windows SDK를 설치한다. 설치와 패키지 다운로드에는 인터넷이 필요하다.
2. 시작 메뉴에서 **x64 Native Tools Command Prompt for VS 2022**를 열고 압축을 푼 디렉터리로 이동한다. 아래 명령은 해당 cmd 창에서 실행한다.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
set "PATH=%CUDA_PATH%\bin;%PATH%"
python benchmark.py --check
```

3. `--check`가 출력한 compute_capability를 사용하여 빌드한다. RTX 4070 SUPER는 89이며 다른 GPU에는 해당 GPU의 값을 사용한다.

```bat
python build_native.py --arch 89
```

CUDA 11.8이 지원하지 않는 최신 GPU에서는 이 환경의 실행이 보장되지 않는다. CUDA 12/13으로 변경할 경우 CuPy 배포판도 맞춰 변경하고, 별도 소프트웨어 조건으로 기록한다. CMake의 unsupported-compiler 옵션은 기존 환경 호환용으로 유지했으며 모든 MSVC 버전의 호환성을 보장하지 않는다. 빌드 실패 시 CUDA에서 지원하는 MSVC 도구 집합이 필요할 수 있다.

## 확인 실행과 본 실험

다른 GPU 연산을 중지하고 전원 모드/냉각 조건을 유지한다. 물리 GPU 0만 대상으로 하며 다중 GPU 동시 실행은 포함하지 않는다. 같은 패키지 폴더에서 여러 실험을 동시에 실행하면 참조 파일이 겹칠 수 있으므로 순차 실행한다.

```bat
python benchmark.py --profiles lunacam --modes fixed --batch 4 --sessions 1 --output results\smoke
python benchmark.py --batch 54 --sessions 3 --output results\main
```

본 실험은 3프로파일 x 2 salt 모드 x 5 GPU 설정 x 3 세션 = 90개 조건/세션이며 각 조건은 워밍업 2회, 측정 5회다. 모든 호출의 모든 후보를 CPU 결과와 대조한다. 일치하지 않거나 GPU가 실패하면 중단하고 실패 로그를 남긴다. 실패 비교군을 CPU로 대체하여 보고하지 않는다.

Threema의 batch 54는 Argon2 메모리만 약 6.75 GiB가 필요하다. 여유 메모리 검사에서 중단되면 모든 비교군에 공통으로 작은 배치를 적용한다.

```bat
python benchmark.py --batch 16 --sessions 3 --output results\batch16
python benchmark.py --profiles private_photo_vault --modes fixed32 --batch 16 --output results\ppv_salt32
python benchmark.py --profiles m32768 lunacam m131072 t1 t8 p2 p4 --modes fixed --batch 16 --output results\parameter_sweep
```

54와 다른 배치는 GPU #1의 지원되는 명시적 배치 scope를 사용한다. batch 54는 기존 직접 API 정책을 유지한다. VRAM 부족을 회피하기 위해 비교군별로 서로 다른 배치를 자동 적용하지 않는다. 다른 PC와 직접 비교할 때에는 배치, salt 모드, 파라미터, 반복 수와 소프트웨어 버전을 맞춘다. 기존 자동 planner 정책 때문에 54가 거부되는 PC는 공통 batch 16 등의 별도 실험 조건을 사용한다.

## 결과 해석과 수집

각 --output은 새 폴더를 지정한다. 덮어쓰기/자동 재개는 지원하지 않는다. 결과 폴더에는 환경 정보와 원시 시간 표본을 포함한 results.json, 집계 summary.csv, 조건별 정답 검증 결과와 로그가 저장된다. complete=true인 결과가 전체 완료 결과다. CSV 처리량은 전체 세션 시간 표본의 중앙값을 이용한 batch/median(seconds), CV는 시간 표본의 표준편차/평균이다. 실패 또는 중단 결과는 complete=false로 남는다.

측정 경계는 **준비된 컨텍스트에서의 동기화된 host Argon2id 배치 API**다. H2D/D2H 전송과 각 구현의 초기/최종 해시 처리를 포함하고, 앱 전체 처리와 최초 컨텍스트/JIT 준비는 측정 시간에서 제외한다. construct_seconds와 워밍업 시간은 별도로 기록한다. 외부 초기/최종 해시는 CPU를 사용하므로 CPU 차이도 성능에 영향을 줄 수 있다. GPU #5의 참조 사전 계산은 컨텍스트 준비에 포함되어 주 측정에서 제외되며 GPU #1은 호출마다 참조 스케줄을 생성한다. 따라서 GPU #3/#5의 차이는 동일 launch geometry에서 참조 연산만 분리한 실험이 아니다. 순수 fill kernel 시간으로 해석하지 않는다.

장비명/전원 제한/클록 고정 여부/실내 온도/다른 GPU 작업 여부도 별도로 기록한다. 소프트웨어만으로 측정 중의 간헐적 GPU 간섭을 완전히 탐지하지는 못한다. 유휴 검사는 25% 미만 utilization과 필요한 여유 VRAM을 3회 연속 확인하며 120초 후 중단한다. 이 정책은 기존 PC의 절대 VRAM 사용량 기준과 구분한다.

결과 폴더 전체와 MANIFEST.json, 변경한 requirements.txt, 빌드 로그를 함께 전달하면 장비 간 비교가 가능하다. 폴더 이동 후 DLL 경로가 달라지면 build_native.py를 다시 실행한다. 최초 실행의 JIT/컨텍스트 준비가 길 경우 --worker-timeout 값을 늘릴 수 있다.

## 패키지 구성과 변경 사항

측정 worker와 KDF/메모리 관리 소스는 기존 소스를 그대로 복사한다. 앱 시작 시의 불필요한 의존성 로딩을 피하기 위해 config와 runner.runtime의 __init__.py만 빈 패키지 초기화로 대체하였다. 별도 benchmark.py는 환경 기록/실행 순서/유휴 검사/출력 위치를 담당한다. CUDA legacy __shfl 호환 헤더와 현재 MSVC의 std::size_t 선언을 위한 cstddef 강제 포함을 빌드 시 적용한다. 빌드 로그는 build_logs에 저장된다. 외부 소스에 포함된 LICENSE를 유지하며 MANIFEST.json에 배포 파일 SHA-256을 기록한다. 실행 파일이나 기존 PC 전용 DLL을 포함하지 않고 대상 PC에서 컴파일한다.
