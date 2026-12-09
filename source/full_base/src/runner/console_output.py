"""브루트포스·벤치마크 중 콘솔 출력 억제 — Windows 터미널 print 병목 완화."""

from __future__ import annotations

import builtins
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TextIO

from config.debug_flags import (
    benchmark_console_suppressed,
    bruteforce_console_suppressed,
    template_debug_enabled,
)

_quiet = False
_benchmark_quiet = False
_benchmark_depth = 0
_installed = False
_orig_print: Callable[..., Any] | None = None


def _patch_builtin_print() -> None:
    global _orig_print
    if _orig_print is not None:
        return
    _orig_print = builtins.print

    def _filtered_print(*args: Any, **kwargs: Any) -> None:
        if is_console_quiet():
            return
        _orig_print(*args, **kwargs)

    builtins.print = _filtered_print


def _restore_builtin_print() -> None:
    global _orig_print
    if _orig_print is not None:
        builtins.print = _orig_print
        _orig_print = None


def _sync_quiet_patch() -> None:
    if is_console_quiet():
        _patch_builtin_print()
    elif not is_bruteforce_quiet() and not is_benchmark_quiet():
        _restore_builtin_print()


def set_bruteforce_quiet(value: bool) -> None:
    global _quiet
    _quiet = bool(value)
    _sync_quiet_patch()


def configure_bruteforce_console() -> bool:
    """현재 환경 설정에 맞춰 브루트포스 콘솔 필터를 적용하고 quiet 여부를 반환한다."""
    install_filtering_stdout()
    quiet = bruteforce_console_suppressed()
    set_bruteforce_quiet(quiet)
    return quiet


def is_bruteforce_quiet() -> bool:
    return bool(_quiet)


def set_benchmark_quiet(value: bool) -> None:
    global _benchmark_quiet
    _benchmark_quiet = bool(value)
    _sync_quiet_patch()


def is_benchmark_quiet() -> bool:
    return bool(_benchmark_quiet)


def is_console_quiet() -> bool:
    """브루트포스 또는 벤치마크 측정 중 템플릿 실행기 디버그 출력 억제."""
    return is_bruteforce_quiet() or is_benchmark_quiet()


def is_template_debug() -> bool:
    """템플릿 실행기 상세 [DEBUG] 로그 (config.debug_flags.TEMPLATE_DEBUG)."""
    return template_debug_enabled()


def template_debug_print(*args: Any, **kwargs: Any) -> None:
    """템플릿 실행기 [DEBUG] 로그 — TEMPLATE_DEBUG=True 일 때만 출력."""
    if not is_template_debug():
        return
    fn = _orig_print if _orig_print is not None else builtins.print
    fn(*args, **kwargs)


def _unfiltered_stdio(stream: TextIO) -> TextIO:
    return stream._underlying if isinstance(stream, _FilteringStream) else stream


def benchmark_log_print(*args: Any, **kwargs: Any) -> None:
    """벤치마크 요약·진행 메시지 등 의도적 출력 (조용 모드에서도 표시)."""
    fn = _orig_print if _orig_print is not None else builtins.print
    out = kwargs.get("file")
    if out is None:
        kwargs = dict(kwargs)
        kwargs["file"] = _unfiltered_stdio(sys.stdout)
    elif isinstance(out, _FilteringStream):
        kwargs = dict(kwargs)
        kwargs["file"] = out._underlying
    stream = kwargs.get("file")
    encoding = getattr(stream, "encoding", None)
    if encoding:
        try:
            for value in args:
                str(value).encode(encoding, errors="strict")
        except (LookupError, UnicodeEncodeError):
            args = tuple(
                str(value).encode(encoding, errors="replace").decode(
                    encoding, errors="replace"
                )
                for value in args
            )
    fn(*args, **kwargs)


def enable_worker_console_suppression(*, bruteforce: bool = True, benchmark: bool = False) -> None:
    """Pool 자식 프로세스 — stdout·print 필터 + 조용 모드."""
    install_filtering_stdout()
    if bruteforce:
        set_bruteforce_quiet(bruteforce_console_suppressed())
    if benchmark and benchmark_console_suppressed():
        set_benchmark_quiet(True)


@contextmanager
def benchmark_quiet_context() -> Iterator[None]:
    """측정 구간만 조용 모드 (중첩 가능)."""
    global _benchmark_depth
    install_filtering_stdout()
    _benchmark_depth += 1
    if _benchmark_depth == 1:
        set_benchmark_quiet(True)
    try:
        yield
    finally:
        _benchmark_depth -= 1
        if _benchmark_depth <= 0:
            _benchmark_depth = 0
            set_benchmark_quiet(False)


def enable_benchmark_console_suppression() -> None:
    """벤치마크 스크립트 진입 시 한 번 호출 (필터 설치 + 조용 모드)."""
    install_filtering_stdout()
    set_benchmark_quiet(True)


class _FilteringStream:
    """조용 모드일 때 write를 무시 (터미널/리다이렉트 공통)."""

    def __init__(self, underlying: TextIO):
        self._underlying = underlying

    def write(self, data: str) -> int:
        if not data or not is_console_quiet():
            try:
                return self._underlying.write(data)
            except UnicodeEncodeError:
                encoding = getattr(self._underlying, "encoding", None) or "utf-8"
                safe = data.encode(encoding, errors="replace").decode(
                    encoding,
                    errors="replace",
                )
                self._underlying.write(safe)
                return len(data)
        return len(data)

    def flush(self) -> None:
        self._underlying.flush()

    def isatty(self) -> bool:
        return self._underlying.isatty()

    def fileno(self) -> int:
        return self._underlying.fileno()

    def __getattr__(self, name: str):
        return getattr(self._underlying, name)


def install_filtering_stdout() -> None:
    global _installed
    if _installed:
        return
    if not isinstance(sys.stdout, _FilteringStream):
        sys.stdout = _FilteringStream(sys.stdout)
    if not isinstance(sys.stderr, _FilteringStream):
        sys.stderr = _FilteringStream(sys.stderr)
    _patch_builtin_print()
    _installed = True
    _sync_quiet_patch()
