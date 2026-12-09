# 두 PC의 Argon2id 공통 batch 32 측정

이번 패키지는 RTX 4070 SUPER와 RTX 4060 Ti 8GB에서 같은 후보 수를 처리하기 위한 별도 프로토콜이다. 기존 batch 54의 결과, CUDA 구성 비교와 CuPy 버전 비교를 보존하며 새 결과는 `output/common32_20261105`에 기록한다. 실제 앱 데이터나 비밀번호를 포함하지 않으며 합성 후보를 사용한다. 결과는 자동 전송되지 않는다.

## 공통 조건

|항목|설정|
|---|---|
|주 실험|세 앱 프로파일 / fixed 및 candidate-specific 16-byte salt / 다섯 구현|
|후보 수|모든 성능 측정에서 batch 32, 자동 축소 없음|
|독립 세션|5회, 세션마다 구현 순서를 회전하여 각 구현이 각 순서 위치에 한 번씩 배치됨|
|세션 내부|준비 실행 2회, 측정 5회. 각 조건은 별도 프로세스에서 실행|
|주 실험 수|PC당 150개|
|실제 salt 길이 보조 실험|Private Photo Vault fixed 32-byte salt, batch 32, 다섯 구현과 5세션 / PC당 25개|
|총 성능 측정|PC당 175개, 두 PC 합계 350개|
|별도 정답 검증|batch 2, 35개 조건 / 490개 출력 대조|
|성능 측정의 정답 검사|모든 준비/측정 호출의 전체 batch를 CPU 참조값과 대조 / PC당 39,200개 출력|
|유휴 검사|GPU 사용률 10% 미만, 사용 VRAM 3400 MiB 미만, 필요한 여유 VRAM 확보 / 0.5초 간격 5회 연속|

Argon2id v1.3, 출력 32 bytes를 사용한다. Private Photo Vault는 m=65536,t=5,p=4, Threema는 m=131072,t=8,p=1, LunaCam은 m=65536,t=3,p=1이다. GPU #1은 기존에 지원하는 명시적 batch 범위를 사용하여 32개를 요청한다. #2~#5도 정확히 32개를 처리한다. GPU 커널과 암호 연산식은 기존 고정 소스 그대로 사용한다.

측정 범위는 준비 이후 동기화한 KDF batch API이며 데이터 전송과 구현별 초기/최종 처리를 포함한다. 최초 컨텍스트/JIT/참조 인덱스 표 준비는 제외한다. 순수 fill 커널이나 앱 전체 복호화 시간이 아니다. 원시 세션별 표본을 보존하며 통계적 불확실성 분석은 별도로 수행할 수 있다.

## 소프트웨어와 빌드

Python 3.14.7 x64 일반 GIL, NumPy 2.4.4, CuPy 14.2.0, CUDA runtime 12.9.79 / NVRTC 12.9.86을 고정한다. 외부 DLL은 CUDA Toolkit 11.8.89, VS 2026의 MSVC v142 14.29.30133(컴파일러 19.29.30159), Windows SDK 10.0.22621.0으로 빌드한다. CUDA #12.9/#13.2 재빌드 비교를 이 프로토콜에 합치지 않는다. GPU와 드라이버, CPU 및 OS는 각 PC에서 실제 값을 기록한다.

독립 설치 시에는 VS 2026에 위 MSVC와 SDK, CUDA Toolkit 11.8을 설치하고 pip가 있는 준비용 Python을 사용한다. GPU 아키텍처는 해당 PC에서 탐지하여 빌드한다. 패키지와 상위 폴더는 영문 경로를 사용한다. 예: `C:/Users/aws09/Desktop/Argon2id`.

GPU #1은 자체 구성, #2는 shared-memory, #3은 동적 warp, #4는 hybrid, #5는 reference-index 사전계산이다. #2~#5는 동일 omos 코드 계열이며 #3/#5는 같은 소스의 주소 생성 설정이 다르다. 다섯 독립 연구의 구현으로 계산하지 않는다. 공개 소스/커밋 계보는 동봉된 고정 소스 ZIP과 VS2026 README에 보존되어 있다.

## 기존 폴더에 업데이트하는 경우

`공통조건32_업데이트` ZIP을 기존 `Argon2id` 폴더에 압축 해제한다. 내부 `development/portable_argon2`가 기존의 같은 경로와 합쳐지도록 한다. 기존 `output` 폴더는 유지한다. 이 업데이트는 준비된 Python과 외부 DLL을 재사용한다.

실행 명령은 기존 `vs2026_reproduce_all.py`와 구분하여 아래 공통 조건 전용 명령을 사용한다.

```powershell
python development/portable_argon2/common32_study.py --check-build-tools
python development/portable_argon2/common32_study.py --prepare
python -u development/portable_argon2/common32_study.py --run --resume
```

`--prepare`는 필요한 기본 Python/패키지와 CUDA 11.8 외부 DLL을 준비한다. 기존 준비 환경이 있으면 재사용한다. 다른 CuPy 버전이나 CUDA 13 SDK를 새로 설치하지 않는다.

`--run --resume`은 CPU 참조값 확인, 별도 정답 검증 35개, 성능 측정 175개 순으로 실행한다. `VALIDATE`, `MEASURE`, 성공 수/전체 수, 후보/초와 최종 완료 상태가 출력된다. 한 조건이 실패하면 상세 로그를 남기고 중단한다. 원인을 해결한 뒤 같은 명령으로 재개할 수 있다. 소스, 프로토콜, GPU, 드라이버 또는 패키지가 달라졌다면 기존 결과와 합쳐서 재개하지 않는다.

유휴 검사 실패 시 GPU 사용 프로그램을 정지하고 재개한다. VRAM이나 GPU 사용률 기준은 자동으로 완화하지 않는다. CPU 참조값 생성과 최초 GPU 컴파일에는 측정 번호가 출력되기 전 준비 시간이 필요하다.

## 결과 확인과 전달

결과 경로는 `output/common32_20261105`이다.

- `report.md`: 완료 후 생성되는 요약
- `performance/results.json`: 환경 정보와 모든 세션 원시 측정값
- `performance/summary.csv`: 구성별 중앙 처리량, 세션별 처리량 및 변동성
- `performance/rankings.json`: 조건별 중앙 처리량 순서. 불확실성을 반영한 최종 우열 판정은 별도
- `functional/results.json`: 별도 정답 검증 기록
- `reference_provenance.json`: CPU 참조값의 해시
- `audit.json`: 완료 수와 측정값 무결성 점검

전달용 ZIP 생성:

```powershell
python development/portable_argon2/collect_common32_results.py
```

출력되는 `output/Argon2id_common32_...zip` 파일을 전달한다. 측정값, 실패 로그, CPU 참조값과 빌드 기록을 포함하며 Python/SDK/커널 캐시는 제외한다. 미완료 결과도 진단용으로 수집할 수 있다. 다른 PC의 결과나 과거 batch 54 결과를 이 공통 조건 폴더에 합치지 않는다.
