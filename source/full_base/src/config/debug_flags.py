"""
개발·디버그 출력 스위치 — 이 파일의 변수를 True/False 로 직접 변경.

config.ini · OS 환경 변수 · runtime_settings 와 무관합니다.
벤치마크 스크립트는 apply_benchmark_measure_flags() 로 세션 한정 override 가능.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# --- 개발자가 코드에서 직접 변경 ---

# template_debug_print ([DEBUG] …) — bruteforce_methods, pattern_methods 등
TEMPLATE_DEBUG: bool = False

# memory-hard KDF GPU vs CPU 결과 비교 로그
KDF_GPU_CPU_DEBUG: bool = False

# GPUHybridEngine 실행 계획·세그먼트 로그
GPU_HYBRID_LOG_EXEC_PLAN: bool = False

# GPUHybridEngine 벤치마크용 세그먼트 타이밍
BENCHMARK_SEGMENT_TIMING: bool = False

# 브루트포스·Pool 워커의 print/stdout 억제 기본값.
# 환경 설정의 bruteforce.debug_console=on이면 이 값보다 UI 설정을 우선한다.
SUPPRESS_BRUTEFORCE_CONSOLE: bool = True

# 벤치마크 스크립트 print 억제
SUPPRESS_BENCHMARK_CONSOLE: bool = True


@dataclass
class _BenchmarkSession:
    segment_timing: Optional[bool] = None
    log_exec_plan: Optional[bool] = None


_benchmark_session = _BenchmarkSession()


def set_benchmark_session(
    *,
    segment_timing: Optional[bool] = None,
    log_exec_plan: Optional[bool] = None,
) -> None:
    """벤치마크 1회 실행 동안만 override (None = debug_flags 기본값 사용)."""
    _benchmark_session.segment_timing = segment_timing
    _benchmark_session.log_exec_plan = log_exec_plan


def clear_benchmark_session() -> None:
    _benchmark_session.segment_timing = None
    _benchmark_session.log_exec_plan = None


def template_debug_enabled() -> bool:
    return bool(TEMPLATE_DEBUG) or bruteforce_debug_console_enabled()


def bruteforce_debug_console_enabled() -> bool:
    """환경 설정에서 브루트포스 상세 콘솔 출력을 활성화했는지 반환한다."""
    try:
        from config.runtime_settings import get_str

        value = get_str("BF_DEBUG_CONSOLE")
        if value is not None:
            return str(value).strip().lower() in ("on", "1", "true", "yes")
    except Exception:
        pass
    return False


def kdf_gpu_cpu_debug_enabled() -> bool:
    return bool(KDF_GPU_CPU_DEBUG)


def gpu_hybrid_log_exec_plan_enabled() -> bool:
    if _benchmark_session.log_exec_plan is not None:
        return bool(_benchmark_session.log_exec_plan)
    return bool(GPU_HYBRID_LOG_EXEC_PLAN)


def benchmark_segment_timing_enabled() -> bool:
    if _benchmark_session.segment_timing is not None:
        return bool(_benchmark_session.segment_timing)
    return bool(BENCHMARK_SEGMENT_TIMING)


def bruteforce_console_suppressed() -> bool:
    return bool(SUPPRESS_BRUTEFORCE_CONSOLE) and not bruteforce_debug_console_enabled()


def benchmark_console_suppressed() -> bool:
    return bool(SUPPRESS_BENCHMARK_CONSOLE)
