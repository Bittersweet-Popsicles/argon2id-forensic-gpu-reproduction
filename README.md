# 상용 애플리케이션 Argon2id GPU 구현 성능 비교 연구

## 측정 자료 및 전체 재현 패키지

이 저장소는 Private Photo Vault, Threema, LunaCam에서 확인한 Argon2id 설정을 사용한 GPU 구현 비교의 **측정 자료, 결과 재계산 코드, Windows 실험 패키지 전체**를 제공합니다. 

논문에서 사용한 실험의 실제 GPU 측정 코드는 [`reproduction/Argon2id_공통조건32_전체패키지_2026-11-05.zip`](reproduction/Argon2id_공통조건32_전체패키지_2026-11-05.zip)에 들어 있습니다. 

ZIP의 원본 바이트는 변경하지 않았습니다.

| 작업 | 사용할 자료 | 범위 |
| --- | --- | --- |
| 기록된 결과 재계산 | `data/`, `checksums.json`, `reproduce.py` | 논문의 환경별 구현 순위와 CPU/GPU 처리량 비율 일부 |
| 두 PC의 공통 배치 32 측정 재실행 | `reproduction/`의 원본 ZIP | 앱 프로파일 세 개, 솔트 조건 두 개, GPU 구성 다섯 개, 다섯 세션 및 정확성 검증 |
| 이전 전체 실험 재실행 | 같은 ZIP에 포함된 VS 2026 전체 실험 진입점 | 배치 54 주 실험, 한 변수·배치 보조 조건, CPU·Hashcat 보조 기준선, CuPy 및 CUDA 구성 비교 |

원본 ZIP에는 당시 사용한 실행 스크립트, 자체 GPU 구현, 외부 GPU 구현의 고정 소스, 빌드 절차, Python 3.14.7 배포본, CPU 참조 출력 및 보조 실험용 파일이 함께 들어 있습니다. 

[`source/`](source/)는 ZIP 안의 텍스트 소스를 별도로 풀어 **열람하기 쉽게 한 사본**입니다. 

재실행할 때에는 사본을 섞어 사용하지 말고 원본 ZIP에서 시작해 주세요. ZIP의 SHA-256은 [`reproduction/SHA256SUMS.txt`](reproduction/SHA256SUMS.txt)에 기록했습니다.

## 공통 배치 32 실험 재실행

Windows x64, 호환 NVIDIA GPU와 드라이버, 준비용 Python 및 인터넷 연결이 필요합니다. 

외부 GPU 구성의 DLL을 빌드하려면 Visual Studio 2026에 **MSVC v142 14.29.30133**, **Windows SDK 10.0.22621.0**을 추가하고 **CUDA Toolkit 11.8**을 설치해야 합니다. 

패키지의 실측 Python은 3.14.7이며 NumPy 2.4.4, CuPy 14.2.0 등의 버전을 준비 스크립트가 설치합니다. 

GPU, 드라이버, OS가 달라지면 실행 환경도 달라지므로 결과에 환경 정보를 함께 기록합니다.

1. `C:\Argon2id`와 같이 상위 경로까지 영문인 **새 폴더**에 압축을 풀어 주세요.
2. 압축을 푼 폴더에서 PowerShell을 열고 아래 명령을 실행해 주세요.

```powershell
python development/portable_argon2/common32_study.py --check-build-tools
python development/portable_argon2/common32_study.py --prepare
python -u development/portable_argon2/common32_study.py --run --resume
```

설치 조건, GPU 유휴 기준, 세션·반복 횟수, 정확성 검증, 출력 경로와 실패 시 재개 방법은 ZIP 안의 **`README_COMMON32.md`**에 있습니다. 이 경로에서 공통 배치 32 조건은 PC당 성능 측정 175개이며, 준비 및 측정 호출의 출력 39,200개를 CPU 참조값과 대조합니다. 

결과는 실행 PC의 `output/common32_20261105`에 저장됩니다. 다른 PC의 결과 폴더를 복사해 이어서 실행하지 마세요.

## 다른 실험의 범위

같은 ZIP에는 과거의 배치 54 전체 실험과 CuPy/CUDA 버전 비교 코드도 보존되어 있습니다. 이들은 **공통 배치 32 전용 명령만으로 실행되지 않습니다.** 

전체 재실행 명령과 환경 요구사항은 ZIP 안의 `development/portable_argon2/README_VS2026.md`를 따라 주세요. 

해당 전체 실행에는 CPU 및 Hashcat 보조 조건도 포함됩니다. 공통 배치 32 결과와 기존 배치 54 결과는 반복 수준 및 GPU 유휴 기준이 서로 다르므로 하나의 교차 실험으로 해석하지 않습니다.

이 패키지는 실제 앱 데이터와 사용자 패스워드 대신 합성 후보와 솔트를 사용합니다. 

외부 구현 GPU #2~#5는 [Mosnáček의 argon2-gpu](https://gitlab.com/omos/argon2-gpu) 계열이며, 고정 소스의 라이선스와 변경 사항은 패키지 안에 보존되어 있습니다. 

ZIP에 포함된 Python 배포본과 Hashcat 압축 파일은 원 실험을 그대로 준비하기 위한 보조 자료로, 논문의 핵심 비교 대상 다섯 GPU 구성과 구분됩니다.

## 기록된 결과 재계산

GPU나 빌드 도구가 없어도 저장된 시간 표본의 일부 집계를 다시 계산할 수 있습니다. 저장소 최상위 폴더에서 다음을 실행해 주세요.

```powershell
python reproduce.py
```

`reproduce.py`는 `checksums.json`으로 입력 파일을 확인하고 표본의 누락·중복을 검사합니다. 

이 명령은 **새 GPU 측정이나 Argon2id 키 유도 연산을 수행하지 않습니다.** 

기록된 자료는 `data/timings.csv`(공통 배치 32의 두 환경 원시 시간 표본), `data/cpu-a.csv`, `data/cpu-b.csv`, `data/additional-a.csv`, `data/cuda-a.csv`, `data/cupy-a.csv`에 있습니다. 

일부 보조 실험은 집계값만 수록되어 있어 `reproduce.py`만으로 원시 측정 전체를 재생성할 수 없습니다.
