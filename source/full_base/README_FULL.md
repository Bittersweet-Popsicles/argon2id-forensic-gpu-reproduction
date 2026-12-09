# Python 3.14.7 전체 재실험

이 패키지는 이전 배포 ZIP의 GPU 구현 소스와 실험 목록을 보존하고 Python 의존성만 별도 구성한다. 기존 Python 3.12 결과를 덮어쓰거나 새 결과로 간주하지 않는다. 이전 소스와의 바이트 단위 일치 여부는 BASELINE_PROVENANCE.json에 기록된다.

## 환경

Python 3.14.7 x64의 일반 GIL 빌드를 사용한다. 3.14.8이나 free-threaded 빌드는 별도 환경이다. NumPy 2.4.4, CuPy 14.2.0, CuPy용 CUDA runtime/NVRTC 12.9를 requirements.txt로 고정했다. argon2-cffi는 23.1.0을 유지하지만 저수준 bindings와 CFFI도 별도로 고정하므로 기존 CPU 결과와 구분한다.

외부 CUDA DLL은 기존과 같이 CUDA Toolkit 11.8/Visual Studio 2022로 빌드한다. 즉 GPU #1의 CuPy JIT는 CUDA 12.9이며, GPU #2~#5의 네이티브 빌드 계열은 11.8이다. 새 환경을 Python 버전만 변경한 실험으로 해석하지 않는다. 11.8 미지원 GPU는 같은 패키지로 동일 빌드 환경을 구성할 수 없으므로 별도 설계가 필요하다.

NVIDIA GPU 한 개, 호환 드라이버, CUDA Toolkit 11.8, Visual Studio 2022 C++/Windows SDK가 필요하다. C:\argon2-study처럼 짧은 경로에 압축을 풀고 x64 Native Tools Command Prompt for VS 2022에서 실행한다. 명시한 Python 경로는 해당 PC의 3.14.7 실행 파일 경로로 바꾼다.

```bat
"C:\경로\Python314\python.exe" --version
"C:\경로\Python314\python.exe" -m venv .venv
.venv\Scripts\activate
python -m pip install --only-binary=:all: -r requirements.txt
set "PATH=%CUDA_PATH%\bin;%PATH%"
python setup_all.py
python preflight_py314.py
python full_suite.py --output results\gpu_full_py3147
```

preflight_py314.py는 버전 고정과 소스 무결성을 확인한 후 3개 앱 파라미터/fixed 및 distinct salt/GPU #1~#5에서 작은 배치의 출력 일치를 검사한다. 이 단계에서 얻는 시간은 성능 평가 결과로 사용하지 않는다. GPU 작업을 중지하고 전체 실험을 실행하면 원래 유휴 판정을 그대로 적용한다.

전체 목록과 측정 경계는 README_FULL_BASELINE.md를 참고한다. 그 문서의 Python 3.12용 설치 명령과 requirements 정보 대신 본 문서와 requirements.txt를 사용한다. 기본 README의 선행 연구 계보와 알고리즘 설명은 유지했다.

## 결과

전체 목록은 GPU 주 실험 90행, 추가 실험 45행, CPU 3행, Hashcat 18행의 총 156행이다. batch, salt, 워밍업/측정 횟수와 순서는 이전과 같다. 재개는 같은 환경에서 --resume으로 수행한다.

results.json, summary.csv, gpu_api.csv, cpu.csv, hashcat.csv와 개별 로그가 결과 폴더에 저장된다. complete=true 및 156행 성공을 확인한다. 실패가 있으면 complete=false를 유지한다. 결과는 실행 PC에 저장되며 자동 전송하지 않는다.

GPU #1~#5는 동기화한 KDF 배치 API 호출 시간이다. 앱의 전체 복호화나 순수 CUDA fill 커널만의 시간이 아니다. Hashcat은 device speed로 별도 비교한다. Python/CuPy/CUDA 변경 전후는 소프트웨어 환경 차이를 포함하므로 이전 결과와 새 GPU 결과를 같은 환경의 측정값으로 혼합하지 않는다.
