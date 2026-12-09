"""
런타임 설정 저장소 — config.ini / 환경 설정 UI → 메모리.

목표: 사용자·앱 설정은 os.environ 이 아닌 이 모듈을 통해 전달.
Pool 자식 프로세스는 bootstrap_runtime_settings() 로 config.ini 를 다시 읽습니다.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

_MISSING = object()

# config.ini → apply_app_settings() 로 반영 (None = auto → 코드 기본값)
_resolved: Dict[str, Optional[str]] = {}

# Pool 워커 1개당 내부 override (VRAM 분할 등)
_worker: Dict[str, str] = {}

# 코드·벤치마크가 직접 켜는 런타임 플래그 (조용 모드, 디버그 등)
_flags: Dict[str, str] = {}


def install_resolved(resolved: Dict[str, Optional[str]]) -> None:
    """apply_app_settings() — config.ini 해석 결과를 설치."""
    global _resolved
    _resolved = dict(resolved)


def export_effective_settings(prefix: str = "") -> Dict[str, Optional[str]]:
    """Snapshot values with the same precedence as get_str for spawned workers."""
    merged = {**_resolved, **_flags, **_worker}
    return {key: value for key, value in merged.items() if key.startswith(prefix)}


def install_worker_pool_kdf(pool_size: int, vram_fraction: float) -> None:
    """memory-hard KDF GPU Pool 자식 — VRAM 예산 분할 (프로세스 로컬)."""
    _worker["GPU_KDF_VRAM_FRACTION"] = f"{vram_fraction:.4f}"
    _worker["GPU_KDF_POOL_SIZE"] = str(int(pool_size))


def clear_worker_overrides() -> None:
    _worker.clear()


def bootstrap_runtime_settings() -> None:
    """Pool 자식 등 — config.ini 를 디스크에서 읽어 runtime 에 반영."""
    from config.app_settings import build_resolved_env_map, load_app_settings

    install_resolved(build_resolved_env_map(load_app_settings()))


def set_flag(name: str, value: Optional[str]) -> None:
    """런타임 플래그 (조용 모드·벤치마크 옵션 등)."""
    if value is None:
        _flags.pop(name, None)
    else:
        _flags[name] = value


def clear_flag(name: str) -> None:
    _flags.pop(name, None)


def set_resolved(name: str, value: Optional[str]) -> None:
    """테스트·벤치마크용."""
    _resolved[name] = value


def clear_resolved(name: str) -> None:
    _resolved.pop(name, None)


def reset_for_tests() -> None:
    _resolved.clear()
    _worker.clear()
    _flags.clear()


@contextmanager
def temporary_resolved(overrides: Dict[str, Optional[str]]) -> Iterator[None]:
    """테스트·벤치마크용 — with 블록 동안만 resolved 값 교체."""
    saved: Dict[str, object] = {}
    for key in overrides:
        saved[key] = _resolved.get(key, _MISSING)
    try:
        for key, value in overrides.items():
            _resolved[key] = value
        yield
    finally:
        for key, old in saved.items():
            if old is _MISSING:
                _resolved.pop(key, None)
            else:
                _resolved[key] = old  # type: ignore[assignment]


@contextmanager
def temporary_flags(overrides: Dict[str, Optional[str]]) -> Iterator[None]:
    """with 블록 동안만 runtime 플래그 교체."""
    saved: Dict[str, object] = {}
    for key in overrides:
        saved[key] = _flags.get(key, _MISSING)
    try:
        for key, value in overrides.items():
            if value is None:
                _flags.pop(key, None)
            else:
                _flags[key] = value
        yield
    finally:
        for key, old in saved.items():
            if old is _MISSING:
                _flags.pop(key, None)
            else:
                _flags[key] = old  # type: ignore[assignment]


def get_str(name: str, default: Optional[str] = None) -> Optional[str]:
    if name in _worker:
        return _worker[name]
    if name in _flags:
        return _flags[name]
    if name in _resolved:
        val = _resolved[name]
        if val is None:
            return default
        return val
    return default


def is_truthy(name: str, *, default: bool = False) -> bool:
    raw = get_str(name)
    if raw is None or raw == "":
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def get_float(name: str, default: float, *, min_val: float = 0.0, max_val: float = 1.0) -> float:
    raw = get_str(name)
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    if not math.isfinite(v):
        return default
    return max(min_val, min(v, max_val))


def get_int(
    name: str,
    default: int,
    *,
    min_val: int = 0,
    max_val: int = 1_000_000,
) -> int:
    raw = get_str(name)
    if not raw:
        return default
    try:
        v = int(raw)
    except ValueError:
        return default
    return max(min_val, min(v, max_val))
