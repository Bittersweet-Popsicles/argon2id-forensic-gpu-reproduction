"""Device / pinned memory pool (refactor phase 3)."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from runner.gpu_cuda_pool import (
    get_default_stream,
    host_bytes_to_device_2d,
    pinned_uint8_buffer,
    reset_cuda_pool,
)

# (device, kind, dtype, shape) → device buffer.  A bounded LRU prevents shape
# changes across templates from retaining an unbounded number of large arrays.
_device_array_pool: "OrderedDict[Tuple[int, str, str, Tuple[int, ...]], Any]" = OrderedDict()
_MEMORY_HARD_WORKSPACE_PREFIXES = ("argon2_mem_", "scrypt_V_")
_MEMORY_HARD_RESOURCE_PREFIXES = ("argon2_", "scrypt_")


def _active_device_id(cp: Any) -> int:
    try:
        return int(cp.cuda.Device().id)
    except Exception:
        return -1


def _pool_limits() -> Tuple[int, int]:
    try:
        from config.runtime_settings import get_int

        entries = get_int("GPU_DEVICE_ARRAY_POOL_MAX_ENTRIES", 48, min_val=4, max_val=256)
        mib = get_int("GPU_DEVICE_ARRAY_POOL_MAX_MB", 512, min_val=64, max_val=8192)
    except Exception:
        entries, mib = 48, 512
    return int(entries), int(mib) * 1024 * 1024


def _is_memory_hard_workspace_key(
    key: Tuple[int, str, str, Tuple[int, ...]],
) -> bool:
    tag = str(key[1])
    return tag.startswith(_MEMORY_HARD_WORKSPACE_PREFIXES)


def _is_memory_hard_resource_key(
    key: Tuple[int, str, str, Tuple[int, ...]],
) -> bool:
    """Return whether a pooled array belongs to an Argon2id/Scrypt job.

    The dominant workspace prefixes above are used by the bounded LRU policy.
    Job-end cleanup must also remove the smaller input/output/checkpoint arrays
    captured by the same CUDA Graph, hence the broader resource prefixes here.
    """
    return str(key[1]).startswith(_MEMORY_HARD_RESOURCE_PREFIXES)


def _clear_memory_hard_graph_caches() -> None:
    """Drop CUDA Graphs whose node arguments reference memory-hard buffers."""
    try:
        from runner.gpu_argon2_cuda import argon2id_batch_cuda_device

        cache = getattr(argon2id_batch_cuda_device, "_graph_cache", None)
        if cache is not None:
            cache.clear()
    except Exception:
        pass
    try:
        from runner.gpu_scrypt_cuda import scrypt_romix_batch_cuda

        cache = getattr(scrypt_romix_batch_cuda, "_graph_cache", None)
        if cache is not None:
            cache.clear()
    except Exception:
        pass


def _drop_superseded_memory_hard_workspace(
    keep_key: Tuple[int, str, str, Tuple[int, ...]],
) -> None:
    """Retain at most one dominant Argon2/Scrypt workspace allocation.

    The generic cache is intentionally small, while one valid memory-hard
    workspace is often several GiB.  Evicting that allocation immediately
    defeats both batch stability and CUDA Graph replay; retaining every shape
    can exhaust VRAM.  A single replace-on-shape-change slot provides bounded
    reuse for the active algorithm.
    """
    evicted = False
    for key in list(_device_array_pool.keys()):
        if key != keep_key and _is_memory_hard_workspace_key(key):
            value = _device_array_pool.pop(key)
            del value
            evicted = True
    if evicted:
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def _trim_device_array_pool() -> None:
    max_entries, max_bytes = _pool_limits()
    total = sum(int(getattr(value, "nbytes", 0) or 0) for value in _device_array_pool.values())
    # Preserve the newest dominant memory-hard workspace even when it exceeds
    # the ordinary cache budget.  The replace-on-shape-change rule above keeps
    # this exception bounded to one large allocation.
    protected_key = next(
        (
            key
            for key in reversed(_device_array_pool)
            if _is_memory_hard_workspace_key(key)
        ),
        None,
    )
    protected_bytes = int(
        getattr(_device_array_pool.get(protected_key), "nbytes", 0) or 0
    )
    allowed_bytes = max_bytes + protected_bytes
    evicted = False
    while _device_array_pool and (
        len(_device_array_pool) > max_entries or total > allowed_bytes
    ):
        evict_key = next(
            (key for key in _device_array_pool if key != protected_key),
            None,
        )
        if evict_key is None:
            break
        value = _device_array_pool.pop(evict_key)
        total -= int(getattr(value, "nbytes", 0) or 0)
        del value
        evicted = True
    if evicted:
        # Dropping the Python array reference returns the block to CuPy's
        # allocator cache; it does not necessarily return VRAM to the driver.
        # Release only unused blocks so arrays still owned by active kernels
        # remain valid while the configured cache limit becomes a real VRAM
        # retention bound rather than merely a dictionary-size bound.
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def has_cached_device_array(
    shape: Tuple[int, ...] | list[int],
    *,
    dtype: str = "uint8",
    tag: str = "batch",
    device_id: Optional[int] = None,
) -> bool:
    """Return whether an exact reusable device allocation is still cached.

    This is intentionally read-only.  Memory-hard KDF batch planning uses it
    to distinguish its own reusable workspace from VRAM consumed by another
    process.  A device check prevents a cached allocation from another CUDA
    device from being treated as reusable after the active device changes.
    """
    try:
        norm_shape = tuple(max(0, int(x)) for x in shape)
    except Exception:
        return False
    alloc_shape = tuple(max(1, x) for x in norm_shape)
    try:
        import cupy as cp
        active_device = _active_device_id(cp)
    except Exception:
        active_device = -1
    lookup_device = active_device if device_id is None else int(device_id)
    key = (lookup_device, str(tag), str(dtype), alloc_shape)
    buf = _device_array_pool.get(key)
    if buf is None:
        return False
    if device_id is None:
        return True
    try:
        return int(buf.device.id) == int(device_id)
    except Exception:
        return False


def acquire_device_array(
    shape: Tuple[int, ...] | list[int],
    *,
    dtype: str = "uint8",
    tag: str = "batch",
    zero: bool = False,
) -> Optional[Any]:
    """Acquire a reusable CuPy device array for an exact shape/dtype/tag."""
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        norm_shape = tuple(max(0, int(x)) for x in shape)
    except Exception:
        return None
    alloc_shape = tuple(max(1, x) for x in norm_shape)
    device_id = _active_device_id(cp)
    key = (device_id, str(tag), str(dtype), alloc_shape)
    buf = _device_array_pool.get(key)
    if buf is None:
        if _is_memory_hard_workspace_key(key):
            _drop_superseded_memory_hard_workspace(key)
        try:
            cp_dtype = getattr(cp, str(dtype))
        except AttributeError:
            cp_dtype = dtype
        try:
            buf = cp.empty(alloc_shape, dtype=cp_dtype)
        except Exception:
            return None
        _device_array_pool[key] = buf
        _trim_device_array_pool()
    else:
        _device_array_pool.move_to_end(key)
    if zero:
        try:
            buf.fill(0)
        except Exception:
            return None
    if norm_shape != alloc_shape:
        slices = tuple(slice(0, x) for x in norm_shape)
        return buf[slices]
    return buf


def acquire_device_uint8_2d(n_rows: int, row_len: int, *, tag: str = "batch") -> Optional[Any]:
    """(n, row_len) uint8 device buffer — 풀 재사용."""
    n_rows = int(n_rows)
    row_len = int(row_len)
    if n_rows < 0 or row_len < 0:
        return None
    return acquire_device_array((n_rows, row_len), dtype="uint8", tag=tag)


def upload_host_bytes_2d(
    rows: list,
    *,
    row_len: Optional[int] = None,
    tag: str = "upload",
) -> Optional[Any]:
    """pinned 경유 (n, row_len) device upload."""
    return host_bytes_to_device_2d(rows, row_len=row_len)


def device_row_as_bytes(device_2d: Any, row_index: int, *, length: Optional[int] = None) -> Optional[bytes]:
    """device (n, L) 에서 단일 row bytes D2H."""
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        row = device_2d[int(row_index)]
        if length is not None:
            row = row[: int(length)]
        host = cp.asnumpy(row)
        return host.tobytes() if host.dtype == cp.uint8 else bytes(host.tolist())
    except Exception:
        return None


def device_to_host_2d(device_2d: Any) -> Optional[list]:
    """device (n, L) → list[bytes]."""
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        host = cp.asnumpy(device_2d)
        if host.dtype == cp.uint8 and host.ndim == 2:
            return [row.tobytes() for row in host]
        return [bytes(host[i].tolist()) for i in range(host.shape[0])]
    except Exception:
        return None


def reset_device_memory_pool() -> None:
    _clear_memory_hard_graph_caches()
    _device_array_pool.clear()
    reset_cuda_pool()
    try:
        from runner.gpu_aes_gcm_verify_cuda import (
            clear_gcm_constant_cache_for_tests,
        )

        clear_gcm_constant_cache_for_tests()
    except Exception:
        pass


def trim_device_memory_pool() -> None:
    """Drop old Python references while retaining the hottest reusable arrays."""
    _trim_device_array_pool()


def release_memory_hard_job_resources() -> None:
    """Release Argon2id/Scrypt buffers after one GPU search job finishes.

    Memory-hard arrays and their CUDA Graphs stay warm for every chunk in the
    active job.  At the job boundary they must not survive into an unrelated
    PBKDF2/Hash/AES template, where several retained GiB can force WDDM paging.
    Non-memory-hard arrays remain cached.
    """
    try:
        import cupy as cp
    except Exception:
        cp = None
    if cp is not None:
        try:
            # Memory-hard CUDA Graphs use non-default streams.  No graph or
            # kernel on the active device may still reference a buffer when
            # its owning Python array is removed from the pool.
            cp.cuda.Device().synchronize()
        except Exception:
            # A failed synchronization means ownership is uncertain.  Keep
            # every graph and buffer alive rather than risking use-after-free;
            # process/device recovery can perform a later full reset.
            return

    _clear_memory_hard_graph_caches()
    removed = False
    for key in list(_device_array_pool.keys()):
        if not _is_memory_hard_resource_key(key):
            continue
        value = _device_array_pool.pop(key)
        del value
        removed = True

    if cp is not None and removed:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


__all__ = [
    "acquire_device_array",
    "acquire_device_uint8_2d",
    "device_row_as_bytes",
    "device_to_host_2d",
    "get_default_stream",
    "has_cached_device_array",
    "pinned_uint8_buffer",
    "reset_device_memory_pool",
    "release_memory_hard_job_resources",
    "trim_device_memory_pool",
    "upload_host_bytes_2d",
]
