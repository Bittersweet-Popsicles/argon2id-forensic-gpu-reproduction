# VS 2026 환경의 Argon2id 전체 실험 재현

본 패키지는 2026-11-05 재실험에 사용한 소스와 같은 실행 목록을 제공한다. 실제 애플리케이션 데이터나 사용자 비밀번호를 포함하지 않으며, 후보와 salt는 합성 입력이다. 실행 결과는 해당 PC에 저장되고 자동 전송되지 않는다.

## 빌드 환경

|항목|고정값|
|---|---|
|IDE 계열|Visual Studio 2026, 현재 측정 PC는 Community 18.11.3|
|호스트 도구집합|MSVC v142, 14.29.30133|
|실제 컴파일러|19.29.30159, x64|
|Windows SDK|10.0.22621.0|
|Python|3.14.7 x64, 일반 GIL 빌드, 동봉 공식 embeddable 배포본|
|NumPy|2.4.4|
|기본 CuPy|14.2.0|
|CuPy 비교|14.0.0, 14.1.0, 14.2.0|
|외부 기본 DLL|CUDA 11.8.89, 원래 동적 cudart 연결|
|CUDA 비교|SDK 12.9.1 / 13.2.1, 두 구성 모두 정적 cudart 연결|

VS 2026의 기본 MSVC 14.51과 구분하여 v142를 선택한다. CUDA 11.8, 12.9 및 13.2의 공통 호스트 컴파일러를 유지하기 위한 설정이다. `--allow-unsupported-compiler`를 제거하여 지원 검사를 유지하며, 각 CUDA 구성은 동일한 호스트 도구집합과 SDK로 빌드한다. 자체 구현 GPU #1은 CuPy/NVRTC를 사용하며 MSVC는 외부 구현 GPU #2~#5의 DLL 빌드에 사용한다.

## 사전 설치

1. Windows x64, NVIDIA GPU 한 개와 CUDA 13.2 실행을 지원하는 드라이버를 준비한다. 측정 PC의 GPU는 RTX 4070 SUPER, 드라이버는 591.86이다.
2. Visual Studio Installer에서 VS 2026의 `수정`을 선택한다. `개별 구성 요소`에서 `MSVC v142 - VS 2019 C++ x64/x86 빌드 도구(v14.29)`와 `Windows 11 SDK (10.0.22621.0)`를 추가한다. VS 2026 기본 도구집합은 함께 설치된 상태로 유지할 수 있다. 스크립트가 v142를 명시적으로 선택한다.
3. CUDA Toolkit 11.8을 기본 경로 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8`에 설치한다. 기본 외부 DLL의 빌드에 사용한다. CUDA 12.9/13.2의 SDK와 Python 패키지는 준비 단계에서 작업 폴더에 구성한다. NVIDIA 드라이버를 준비 스크립트가 교체하지 않는다.
4. pip가 동작하는 준비용 Python과 인터넷 연결이 필요하다. 실제 측정은 동봉한 Python 3.14.7에서 수행한다.
5. 충분한 VRAM을 확보한다. Threema batch 54는 Argon2 작업공간만 약 6.75 GiB를 사용한다. GPU 아키텍처는 자동 탐지하여 모든 CUDA 구성에 동일하게 적용한다. 특정 GPU가 CUDA 11.8에서 지원되지 않으면 빌드 실패로 보고하며 다른 아키텍처나 batch로 대체하지 않는다.

경로 길이와 구형 컴파일러의 경로 처리를 고려하여 `C:\argon2-vs2026`처럼 짧은 영문 폴더에 압축을 푼다. 서로 다른 PC에는 각각 새 폴더를 사용한다. 기존 결과 폴더를 다른 PC에 복사해 이어서 측정하는 방식은 지원하지 않는다.

Microsoft 구성요소 안내: https://learn.microsoft.com/en-us/visualstudio/install/workload-component-id-vs-community

CUDA 12.9 지원 범위: https://docs.nvidia.com/cuda/archive/12.9.0/cuda-installation-guide-microsoft-windows/index.html

CUDA 13.2 지원 범위: https://docs.nvidia.com/cuda/archive/13.2.0/cuda-installation-guide-microsoft-windows/index.html

## 설치 확인과 전체 실행

v3에서는 다운로드와 빌드 전에 패키지 경로의 한글 등 비 ASCII 문자를 검사한다. 같은 MSVC/CUDA 12.9에서 SDK를 한글 경로에 둘 때 CMake 탐지가 종료 코드 `0xC0000409`로 중단되는 현상을 재현하였기 때문이다. ZIP 파일명에는 한글이 있어도 되지만 압축을 푼 폴더와 그 상위 경로는 영문으로 구성한다. 기존 폴더를 옮기면 CMake 캐시와 빌드 기록에 이전 절대 경로가 남으므로, 원본 ZIP을 새 영문 폴더에 압축 해제한 뒤 준비 단계를 실행한다. MSVC, Windows SDK와 CUDA Toolkit 11.8을 다시 설치할 필요는 없다. 빌드 실패 시에는 로그 끝부분과 종료 코드를 함께 출력한다.

v2에서는 예전 명령인 `portable_cuda_runner.py`도 아래 VS 2026 전용 진입점으로 연결한다. VS 2022 설치를 요구하던 기존 진입점 선택 문제와 VS 2026 오류 안내를 수정하였다. 실험 목록, GPU 코드, 파라미터 및 측정 기준은 동일하다. 이전 ZIP에서도 아래 명령을 사용하면 VS 2026 설정이 적용되므로, 이 오류만으로 패키지를 다시 내려받을 필요는 없다.

압축 해제 폴더에서 PowerShell을 열고 실행한다. 아래 `python`은 pip가 동작하는 준비용 Python이다.

```powershell
python development/portable_argon2/vs2026_reproduce_all.py --check-build-tools
python development/portable_argon2/vs2026_reproduce_all.py --prepare
python -u development/portable_argon2/vs2026_reproduce_all.py --run --resume
```

첫 명령은 도구집합, 실제 컴파일러 및 Windows SDK 버전을 확인한다. 두 번째 명령은 소스/배포 ZIP 해시를 확인하고 Python 패키지와 SDK를 준비한 뒤 외부 DLL을 빌드한다. 기존 결과는 덮어쓰지 않는다. 마지막 명령은 전체 실험을 순서대로 실행한다. `--resume`은 같은 PC와 같은 환경에서 완료한 성공 행을 유지하고 미완료 행을 재개한다. 환경이나 소스 지문이 달라지면 중단한다.

콘솔에 조건별 `RUN`, `PASS`, `OK`, `FAILED`, 후보/초와 완료 상태가 출력된다. 출력도 파일로 보관하려면 다음을 사용한다.

```powershell
python -u development/portable_argon2/vs2026_reproduce_all.py --run --resume 2>&1 | Tee-Object -FilePath run_all.log -Append
```

GPU 작업은 순차 실행한다. 측정 전에 Wallpaper Engine, 동영상 재생 및 원격 화면 전송 등 GPU 작업을 정지한다. 유휴 조건 미충족 시 기다리거나 중단하며 측정 기준을 완화하지 않는다. 같은 PC에서 중단 후 위 명령을 다시 실행하면 재개된다.

## 실행 목록

|구분|성능 실행 행|별도 정답 검증|
|---|---:|---:|
|기본 전체 실험|156|30개 조건 / 420개 출력|
|CuPy 버전 비교|270|90개 조건 / 1,260개 출력|
|CUDA 구성 비교|240|60개 조건 / 840개 출력|

기본 전체 실험은 GPU 주 실험 90행, 단일 파라미터/batch/salt 길이 추가 실험 45행, CPU 3행 및 Hashcat 18행이다. 세 앱 파라미터, fixed/distinct salt, batch 54, 조건별 준비 실행 2회와 측정 5회 및 주 실험 3세션을 유지한다. 단일 파라미터 추가 조건은 batch 32, LunaCam batch 추가 조건은 16, Private Photo Vault의 추가 salt 길이는 32 bytes다. CPU는 준비 실행 2회/측정 7회, Hashcat은 accel54/auto에서 5초 세션을 각 3회 수행한다.

CuPy 비교는 세 버전, 세 프로파일, 두 salt 방식 및 GPU #1~#5를 3세션에 걸쳐 측정한다. CUDA 비교는 두 구성에서 같은 30개 조합을 4세션으로 측정하고 실행 순서를 AB/BA/AB/BA로 유지한다. 두 비교 모두 batch 54, 준비 실행 2회와 시간 측정 5회를 사용한다. 같은 논리 버전의 CuPy CUDA 12/13 wheel은 서로 다른 바이너리이며 NVRTC, SDK와 DLL도 함께 달라진다.

기본 실험의 유휴 기준은 GPU 메모리 3400 MiB 미만과 사용률 50% 미만을 3회 연속 확인하는 것이다. CuPy/CUDA 비교는 3400 MiB 미만과 10% 미만을 0.5초 간격으로 5회 연속 확인한다. 이 차이는 기존 실행 목록대로 유지한다.

## 결과 확인

- `output/v26/full_results/results.json`, `summary.csv`, `gpu_api.csv`, `cpu.csv`, `hashcat.csv`
- `output/v26/cv/functional/results.json`, `performance/results.json`, `report.md`, `audit.json`
- `output/v26/ct142/functional/results.json`, `performance/results.json`, `report.md`, `audit.json`
- 기본 DLL의 `output/v26/full/build_logs/build_info.json`
- CUDA별 DLL의 `output/v26/ct142/c129/build_logs`, `c132/build_logs`

완료 기준은 세 성능 결과의 `complete=true`와 각각 156/270/240개 성공 행이다. 별도 정답 검증도 모두 완료되어야 한다. 실패 이력과 부분 완료 상태는 보존하며 완전 재현으로 표시하지 않는다.

기본 실험의 공식 측정 worker와 Argon2id 계산 소스는 기존 고정 사본을 유지한다. CMake의 지원 검사 우회 제거, 두 CUDA 비교 DLL의 공통 정적 런타임 연결/진단 export, DLL 로더 준비 및 경로/인코딩 처리는 측정 구간 밖의 재현 설정이다. 파일 해시와 빌드 로그로 변경 범위를 확인할 수 있다.

GPU #1~#5는 물리 GPU 다섯 개가 아니라 다섯 구현/설정이다. GPU #2~#5는 동일 omos 연구 계열의 공개 소스에서 유래하며 GPU #5는 GPU #3과 같은 소스의 사전계산 설정이다. 소스와 커밋 계보는 기준 ZIP의 README와 동봉 소스에 기재되어 있다.

측정값은 준비 이후 동기화한 KDF batch API의 처리량이다. 데이터 전송과 구현별 초기/최종 처리를 포함하고 최초 컴파일/컨텍스트 준비/외부 사전계산 준비를 제외한다. Hashcat은 별도의 device speed이므로 같은 측정 단위로 합치지 않는다. 다른 PC 간 결과에는 GPU, CPU, 드라이버, 전력/냉각 및 빌드 조건의 차이가 포함될 수 있어 환경 기록과 원시 결과를 함께 회수한다.
