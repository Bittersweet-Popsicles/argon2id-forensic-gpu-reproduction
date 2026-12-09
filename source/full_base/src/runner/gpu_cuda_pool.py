"""CUDA pinned buffer pool + default stream (청크 반복 H2D/D2H 비용 절감)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

_pool: Dict[Tuple[int, int], Any] = {}
_stream: Optional[Any] = None


def cuda_1d_launch_shape(
    work_items: int,
    *,
    default_threads: int = 256,
    env_name: str = "GPU_KERNEL_THREADS",
) -> Tuple[Tuple[int], Tuple[int]]:
    """Return ((grid,), (block,)) for one-dimensional CUDA kernels.

    The thread count is deliberately centralized so all GPU-capable algorithms
    can be benchmarked/tuned through one runtime setting instead of scattered
    hard-coded constants. Values are clamped to CUDA-friendly warp multiples.
    """
    try:
        from config.runtime_settings import get_int

        threads = get_int(env_name, int(default_threads), min_val=32, max_val=1024)
    except Exception:
        threads = int(default_threads)
    threads = max(32, min(1024, int(threads or default_threads)))
    threads = ((threads + 31) // 32) * 32
    grid = max(1, (max(1, int(work_items or 1)) + threads - 1) // threads)
    return (grid,), (threads,)


def get_default_stream():
    global _stream
    try:
        import cupy as cp
    except Exception:
        return None
    if _stream is None:
        _stream = cp.cuda.Stream(non_blocking=True)
    return _stream


def pinned_uint8_buffer(n_bytes: int, *, slot: int = 0) -> Any:
    """n_bytes 크기 pinned host buffer (재사용).

    ``slot``은 한 CUDA 호출에서 동시에 살아 있어야 하는 입력 버퍼를
    분리한다. 같은 크기의 password/salt staging이 동일 pinned 메모리를
    덮어쓰는 것을 방지한다.
    """
    try:
        import cupy as cp
        import numpy as np
    except Exception:
        return None
    key = (int(slot), int(n_bytes))
    buf = _pool.get(key)
    if buf is None or int(buf.shape[0]) < n_bytes:
        pinned = cp.cuda.alloc_pinned_memory(max(n_bytes, 4096))
        arr = np.frombuffer(pinned, dtype=np.uint8, count=max(n_bytes, 4096))
        _pool[key] = arr
    return _pool[key][:n_bytes]


def host_bytes_to_device_2d(
    rows: List[bytes], *, row_len: Optional[int] = None, slot: int = 0
) -> Optional[Any]:
    """bytes 리스트 → pinned 경유 device (n, row_len) uint8."""
    if not rows:
        try:
            import cupy as cp

            rl = int(row_len or 0)
            return cp.empty((0, rl), dtype=cp.uint8)
        except Exception:
            return None
    try:
        import cupy as cp
        import numpy as np
    except Exception:
        return None
    n = len(rows)
    if row_len is None:
        row_len = max(len(bytes(r)) for r in rows)
    rl = int(row_len)
    total = n * rl
    host = pinned_uint8_buffer(total, slot=slot)
    if host is None:
        buf = bytearray(total)
        for i, r in enumerate(rows):
            bb = bytes(r)
            if len(bb) < rl:
                return None
            buf[i * rl : (i + 1) * rl] = bb[:rl]
        return cp.asarray(bytes(buf), dtype=cp.uint8).reshape(n, rl)
    for i, r in enumerate(rows):
        bb = bytes(r)
        if len(bb) < rl:
            return None
        host[i * rl : (i + 1) * rl] = np.frombuffer(bb[:rl], dtype=np.uint8)
    host_view = host[:total].reshape(n, rl)
    return cp.asarray(host_view)


def estimate_free_vram_bytes() -> Optional[int]:
    try:
        import cupy as cp

        return int(cp.cuda.runtime.memGetInfo()[0])
    except Exception:
        return None


def get_vram_info() -> Tuple[Optional[int], Optional[int]]:
    """(free_bytes, total_bytes) — CUDA 미가용 시 (None, None)."""
    try:
        import cupy as cp

        free, total = cp.cuda.runtime.memGetInfo()
        return int(free), int(total)
    except Exception:
        return None, None


def current_cuda_device_id() -> int:
    try:
        import cupy as cp

        return int(cp.cuda.Device().id)
    except Exception:
        return -1


def reset_cuda_pool() -> None:
    global _stream
    _pool.clear()
    _stream = None
