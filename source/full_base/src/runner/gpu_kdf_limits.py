"""
GPU KDF 브루트포스 부하 제한 (Scrypt/Argon2/PBKDF 등 — VRAM·배치·청크·Pool).

설정 소스: config.ini [kdf] → config.runtime_settings.
고급/벤치 전용(아직 env): GPU_KDF_BATCH_COOLDOWN_MS, GPU_HYBRID_KDF_CANDIDATE_CHUNK 등.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from config.runtime_settings import get_float, get_int, get_str, is_truthy
from runner.gpu_cuda_pool import current_cuda_device_id, estimate_free_vram_bytes, get_vram_info

DEFAULT_VRAM_FRACTION = 0.60
AUTO_HIGH_VRAM_FRACTION = 0.70
# NVIDIA의 12 GB 제품은 CUDA에서 12 GiB보다 몇 MiB 작게 보고될 수 있어
# marketed 12 GB 장치가 포함되도록 11 GiB를 경계로 사용한다.
AUTO_HIGH_VRAM_MIN_TOTAL_BYTES = 11 * 1024**3
# 자동 70% 경로에서도 데스크톱 합성·브라우저·다른 CUDA 사용자를 위해
# 현재 free VRAM 중 최소 3 GiB는 남긴다. 명시적 비율은 사용자 선택을 따른다.
AUTO_VRAM_RESERVE_BYTES = 3 * 1024**3
# Supply several independent warps per SM instead of stopping at 80 candidates.
# The one-job warp path is faster in the measured N=16384/65536/131072 cases.
# This is only an occupancy ceiling: the shared VRAM budget and allocation
# probe remain authoritative, including unknown-type child process budgets.
DEFAULT_SCRYPT_MAX_BATCH = 320
SCRYPT_AUTO_WARPS_PER_SM = 6
DEFAULT_SCRYPT_JOBS_PER_WARP = 1
SCRYPT_AUTO_MIN_BATCH = 32
# Argon2 auto mode may use more than the historical 32-job ceiling on GPUs
# with enough SMs.  Capacity is still intersected with the current 60% VRAM
# budget and the real allocation probe before a workspace is created.
DEFAULT_ARGON2_MAX_BATCH = 64
ARGON2_AUTO_MIN_BATCH = 32
DEFAULT_ITERATIVE_KDF_MAX_BATCH = 16384
# 반복 KDF는 VRAM보다 연산량 때문에 UI가 정지처럼 보일 수 있다. 한 번의
# GPU 배치가 수행할 최대 논리 반복 횟수를 별도로 제한한다.
DEFAULT_ITERATIVE_KDF_WORK_BUDGET = 25_000_000
DEFAULT_KDF_CANDIDATE_CHUNK = 512
DEFAULT_KDF_COOLDOWN_MS = 5
DEFAULT_KDF_INNER_SUB_BATCHES = 64
# CUDA workspaces are cached for the lifetime of the execution session by
# default. Releasing the CuPy pool at every outer chunk defeats allocation and
# CUDA Graph reuse, which is especially expensive for multi-GiB Argon2 buffers.
# A positive advanced setting restores periodic release when explicitly needed.
DEFAULT_KDF_RELEASE_EVERY = 0
# A deliberately small VRAM fraction is a safety request, not a throughput
# preset.  At this level keeping several historical multi-GiB workspace shapes
# can exceed the very budget used to choose the batch size, so release them at
# the end of each outer request.  Normal/default (60%) execution still keeps
# session-lifetime workspaces and CUDA Graphs warm.
LOW_VRAM_AUTO_RELEASE_FRACTION = 0.20
DEFAULT_KDF_MAX_CANDIDATE_CHUNK = 16384
DEFAULT_KDF_BRUTEFORCE_CHUNK_MULTIPLIER = 4
DEFAULT_KDF_BRUTEFORCE_MICRO_BATCH_MAX = 1024
DEFAULT_LOW_WORK_FUSED_KDF_MICRO_BATCH_MAX = 16384
DEFAULT_MEMORY_HARD_KDF_RESPONSE_CHUNK_MAX = 0
DEFAULT_ITERATIVE_KDF_CPU_POOL_MAX_ITERATIONS = 10_000
DEFAULT_KDF_POOL_WORKERS = "auto"
DEFAULT_KDF_POOL_WORKERS_MAX = 4
DEFAULT_KDF_POOL_WINDOWS_MAX = 2
_FALLBACK_VRAM_BUDGET = 512 * 1024 * 1024

_MEMORY_HEAVY_GPU_KDF_KINDS = frozenset({"scrypt", "argon2id"})
_NON_MEMORY_GPU_KDF_KINDS = frozenset(
    {"pbkdf2", "pbkdf1", "kdf_openssl", "hkdf", "repeated_hash"}
)

_argon2_batch_jobs_cache: Dict[Tuple[int, ...], int] = {}
_scrypt_batch_jobs_cache: Dict[Tuple[int, ...], int] = {}


@dataclass(frozen=True)
class MemoryHardKdfLaunchPlan:
    kind: str
    jobs: int
    chunk_size: int
    sub_batches: int
    vram_budget: int
    bytes_per_job: int
    response_chunk_cap: int
    work_factor: int
    internal_threads_per_job: int = 1
    scrypt_variant: str = ""
    scrypt_params: tuple = ()

    @property
    def vram_mb(self) -> int:
        return max(1, int(self.vram_budget) // (1024 * 1024))


def _setting_float(name: str, default: float, *, min_val: float = 0.05, max_val: float = 0.95) -> float:
    return get_float(name, default, min_val=min_val, max_val=max_val)


def _setting_int(
    name: str,
    default: int,
    *,
    min_val: int = 0,
    max_val: int = 1_000_000,
) -> int:
    return get_int(name, default, min_val=min_val, max_val=max_val)


def safe_vram_budget_bytes() -> int:
    """현재 GPU 여유·총 VRAM을 반영한 KDF 배치 예산."""
    absolute = get_str("GPU_KDF_VRAM_BUDGET_BYTES")
    if absolute:
        try:
            return max(1, int(absolute))
        except ValueError:
            pass
    free, total = get_vram_info()
    if free is None:
        return _FALLBACK_VRAM_BUDGET

    raw_fraction = (get_str("GPU_KDF_VRAM_FRACTION") or "").strip()
    if raw_fraction:
        # 사용자가 40~80% 등을 직접 지정한 경우에는 기존 계약을 유지한다.
        frac = _setting_float("GPU_KDF_VRAM_FRACTION", DEFAULT_VRAM_FRACTION)
        budget = int(free * frac)
        if total is not None and total > 0:
            budget = min(budget, int(total * frac))
        return max(32 * 1024 * 1024, budget)

    # 자동 모드는 모든 장치에서 먼저 기존 60% 예산을 계산한다.
    total_for_budget = int(total) if total is not None and total > 0 else None
    budget = int(free * DEFAULT_VRAM_FRACTION)
    if total_for_budget is not None:
        budget = min(budget, int(total_for_budget * DEFAULT_VRAM_FRACTION))

    # 12 GB급 이상 장치는 독립 memory-hard 후보를 SM 수에 가깝게 공급할 수
    # 있도록 조건부 70% 예산을 계산한다. 다만 현재 free VRAM에서 3 GiB를
    # 예약하고, 이 조건 때문에 기존 60%보다 예산이 작아지지는 않게 한다.
    if (
        total_for_budget is not None
        and total_for_budget >= AUTO_HIGH_VRAM_MIN_TOTAL_BYTES
    ):
        reserve_limited = max(0, int(free) - AUTO_VRAM_RESERVE_BYTES)
        high_budget = min(
            int(free * AUTO_HIGH_VRAM_FRACTION),
            int(total_for_budget * AUTO_HIGH_VRAM_FRACTION),
            reserve_limited,
            max(0, total_for_budget - AUTO_VRAM_RESERVE_BYTES),
        )
        budget = max(budget, high_budget)
    return max(32 * 1024 * 1024, budget)


def env_scrypt_max_batch_cap() -> int:
    raw = (get_str("GPU_SCRYPT_MAX_BATCH") or "").strip()
    if raw:
        return _setting_int(
            "GPU_SCRYPT_MAX_BATCH",
            DEFAULT_SCRYPT_MAX_BATCH,
            min_val=1,
            max_val=DEFAULT_SCRYPT_MAX_BATCH,
        )

    # A single block per SM leaves memory/dependency latency exposed. Allow
    # up to six one-warp blocks per SM, bounded by the measured 320-job range.
    # Keep the conservative historical ceiling on small/unknown devices.
    sm_count = _cuda_multiprocessor_count()
    if sm_count is None or sm_count <= 16:
        return SCRYPT_AUTO_MIN_BATCH
    return max(
        SCRYPT_AUTO_MIN_BATCH,
        min(DEFAULT_SCRYPT_MAX_BATCH, int(sm_count) * SCRYPT_AUTO_WARPS_PER_SM),
    )


def scrypt_jobs_per_warp() -> int:
    """Measured default plus the existing explicit two-job benchmark override."""
    return _setting_int(
        "GPU_SCRYPT_JOBS_PER_WARP",
        DEFAULT_SCRYPT_JOBS_PER_WARP,
        min_val=1,
        max_val=2,
    )


def _cuda_multiprocessor_count() -> Optional[int]:
    """Best-effort SM count used to bound memory-hard KDF auto occupancy."""
    try:
        import cupy as cp

        props = cp.cuda.runtime.getDeviceProperties(current_cuda_device_id())
        value = props.get("multiProcessorCount")
        if value is None:
            value = props.get(b"multiProcessorCount")
        count = int(value or 0)
        return count if count > 0 else None
    except Exception:
        return None


def env_argon2_max_batch_cap() -> int:
    raw = (get_str("GPU_ARGON2_MAX_BATCH") or "").strip()
    if raw:
        return _setting_int(
            "GPU_ARGON2_MAX_BATCH",
            DEFAULT_ARGON2_MAX_BATCH,
            min_val=1,
            max_val=64,
        )

    # One p=1 Argon2 job supplies one warp.  Raising the ceiling on a small GPU
    # only lengthens cancellation/first-hit latency, while a larger GPU needs
    # more independent jobs to cover its SMs.  Keep the former 32-job behavior
    # for low/unknown devices and scale only up to the observed SM count.
    sm_count = _cuda_multiprocessor_count()
    if sm_count is None:
        return ARGON2_AUTO_MIN_BATCH
    return max(
        ARGON2_AUTO_MIN_BATCH,
        min(DEFAULT_ARGON2_MAX_BATCH, int(sm_count)),
    )


def env_iterative_kdf_max_batch_cap() -> int:
    return _setting_int(
        "GPU_ITERATIVE_KDF_MAX_BATCH",
        DEFAULT_ITERATIVE_KDF_MAX_BATCH,
        min_val=64,
        max_val=65_536,
    )


def _iterative_kdf_bytes_per_candidate(iterations: int, key_len: int) -> int:
    it = max(1, int(iterations))
    kl = max(1, int(key_len))
    return 512 + min(it, 10_000) * 4 + kl * 2


def compute_iterative_kdf_batch_jobs(
    iterations: int,
    key_len: int,
    *,
    vram_budget: Optional[int] = None,
) -> int:
    budget = vram_budget if vram_budget is not None else safe_vram_budget_bytes()
    per = _iterative_kdf_bytes_per_candidate(iterations, key_len)
    cap = env_iterative_kdf_max_batch_cap()
    jobs = max(64, int(budget // max(per, 256)))
    # 메모리 예산만 사용하면 PBKDF2 100k회도 대규모 배치가 선택된다.
    # 반복 횟수 기반 하드캡으로 단일 커널의 실행 시간과 중단 지연을 제한한다.
    work_budget = _setting_int(
        "GPU_ITERATIVE_KDF_WORK_BUDGET",
        DEFAULT_ITERATIVE_KDF_WORK_BUDGET,
        min_val=1_024,
        max_val=2_000_000_000,
    )
    work_cap = max(1, work_budget // max(1, int(iterations)))
    return max(1, min(cap, jobs, work_cap))


def resolve_iterative_kdf_batch_jobs(
    iterations: int,
    key_len: int,
    *,
    vram_budget: Optional[int] = None,
) -> int:
    return compute_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=vram_budget)


def recommend_iterative_kdf_bruteforce_chunk_size(
    params: Dict[str, Any],
    *,
    candidate_count: int = 0,
    vram_budget: Optional[int] = None,
) -> int:
    """
    PBKDF 등 반복 KDF 브루트포스 청크 — VRAM·CUDA batch jobs 기반 동적 할당.

    외부 스케줄러(단일 GPU 프로세스)가 한 번에 넘기는 후보 상한.
    조기 종료 반응성은 `recommend_iterative_kdf_bruteforce_micro_batch_size`가 담당.
    """
    iterations = int(params.get("iterations", 1000))
    key_len = int(params.get("key_len", 32))
    jobs = resolve_iterative_kdf_batch_jobs(
        iterations, key_len, vram_budget=vram_budget
    )
    max_chunk = _setting_int(
        "GPU_KDF_MAX_CANDIDATE_CHUNK",
        DEFAULT_KDF_MAX_CANDIDATE_CHUNK,
        min_val=64,
        max_val=65_536,
    )
    multiplier = _setting_int(
        "GPU_KDF_BRUTEFORCE_CHUNK_MULTIPLIER",
        DEFAULT_KDF_BRUTEFORCE_CHUNK_MULTIPLIER,
        min_val=1,
        max_val=64,
    )
    budget = vram_budget if vram_budget is not None else safe_vram_budget_bytes()
    per = _iterative_kdf_bytes_per_candidate(iterations, key_len)
    work_budget = _setting_int(
        "GPU_ITERATIVE_KDF_WORK_BUDGET",
        DEFAULT_ITERATIVE_KDF_WORK_BUDGET,
        min_val=1_024,
        max_val=2_000_000_000,
    )
    work_cap = max(1, work_budget // max(1, iterations))
    # 청크당 약 2회 GPU 배치 분량까지 VRAM에 맞춤
    vram_chunk = max(jobs, int(budget // max(per * 2, 4096)))
    chunk = min(jobs * multiplier, vram_chunk, max_chunk, work_cap)
    if candidate_count > 0:
        chunk = min(chunk, max(1, int(candidate_count)))
    return max(1, chunk)


def recommend_iterative_kdf_bruteforce_micro_batch_size(
    params: Dict[str, Any],
    *,
    vram_budget: Optional[int] = None,
) -> int:
    """
    브루트포스 조기 종료용 GPU 1회 커널 배치 크기.

    전체 청크를 한 번에 GPU 처리한 뒤 검증하면 초반 적중 시 낭비가 커지므로,
    이 값만큼 GPU 배치 → CPU 검증을 반복한다.
    """
    iterations = int(params.get("iterations", 1000))
    key_len = int(params.get("key_len", 32))
    jobs = resolve_iterative_kdf_batch_jobs(
        iterations, key_len, vram_budget=vram_budget
    )
    kind = gpu_kdf_kind(params)
    # Fused non-memory KDF kernels keep their complete iteration/expand loop
    # on device. A 16K batch amortizes packing, launch, and final D2H while
    # remaining responsive for low-work PBKDF1/2, HKDF, EVP_BytesToKey, and
    # repeated hashing.
    default_cap = (
        DEFAULT_LOW_WORK_FUSED_KDF_MICRO_BATCH_MAX
        if kind in _NON_MEMORY_GPU_KDF_KINDS
        and iterations < DEFAULT_ITERATIVE_KDF_CPU_POOL_MAX_ITERATIONS
        else DEFAULT_KDF_BRUTEFORCE_MICRO_BATCH_MAX
    )
    cap = _setting_int(
        "GPU_KDF_BRUTEFORCE_MICRO_BATCH_MAX",
        default_cap,
        min_val=64,
        max_val=65_536,
    )
    return max(1, min(jobs, cap))


def iterative_kdf_device_bytes_per_job(
    iterations: int,
    key_len: int,
    *,
    batch_jobs: int,
) -> int:
    per = _iterative_kdf_bytes_per_candidate(iterations, key_len)
    jobs = max(1, int(batch_jobs))
    return jobs * per + 8 * 1024 * 1024


def _argon2_probe_enabled() -> bool:
    raw = (get_str("GPU_KDF_ARGON2_PROBE", "1") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _scrypt_probe_enabled() -> bool:
    raw = (get_str("GPU_KDF_SCRYPT_PROBE", "1") or "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def release_gpu_memory_after_batch() -> None:
    """서브배치 후 CuPy 메모리 풀 해제."""
    try:
        import cupy as cp
        from runner.runtime.memory_pool import reset_device_memory_pool

        cp.cuda.Stream.null.synchronize()
        # The generic device-array cache owns Python references in addition to
        # CuPy's allocator cache.  Clear both layers; otherwise free_all_blocks
        # cannot return a retained memory-hard workspace to the driver.
        reset_device_memory_pool()
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def kdf_batch_cooldown() -> None:
    ms = _setting_int("GPU_KDF_BATCH_COOLDOWN_MS", DEFAULT_KDF_COOLDOWN_MS, min_val=0, max_val=60_000)
    if ms > 0:
        time.sleep(ms / 1000.0)


def kdf_inner_sub_batches() -> int:
    return _setting_int(
        "GPU_KDF_INNER_SUB_BATCHES",
        DEFAULT_KDF_INNER_SUB_BATCHES,
        min_val=4,
        max_val=512,
    )


def _scaled_scrypt_inner_sub_batches(jobs: int, n: int) -> int:
    """배치 job 수·Scrypt N에 따라 inner 청크 깊이 조정."""
    base = kdf_inner_sub_batches()
    if n >= 262144:
        cap = 16
    elif n >= 131072:
        cap = 32
    elif n >= 65536:
        cap = 48
    else:
        cap = base
    if jobs >= 16:
        cap = min(cap, 24)
    return max(4, min(base, cap))


def _scaled_argon2_inner_sub_batches(jobs: int, memory_cost: int) -> int:
    """배치 job 수·memory_cost에 따라 inner 청크 깊이 조정."""
    base = kdf_inner_sub_batches()
    if memory_cost >= 262144:
        cap = 16
    elif memory_cost >= 131072:
        cap = 32
    elif memory_cost >= 65536:
        cap = 48
    else:
        cap = base
    if jobs >= 24:
        cap = min(cap, 24)
    elif jobs >= 16:
        cap = min(cap, 32)
    return max(4, min(base, cap))


def _memory_hard_response_chunk_cap(kind: str, jobs: int, work_factor: int) -> int:
    """
    Argon2/Scrypt brute force returns a hit only after the current candidate chunk.

    For high-memory KDFs, a large throughput chunk (for example 32 jobs x 24
    sub-batches = 768 candidates) makes early hits look stuck.  Keep the default
    responsive, and let config.ini/env raise it for full-scan throughput tests.
    """
    explicit = _setting_int(
        "GPU_MEMORY_HARD_KDF_RESPONSE_CHUNK_MAX",
        DEFAULT_MEMORY_HARD_KDF_RESPONSE_CHUNK_MAX,
        min_val=0,
        max_val=65_536,
    )
    if explicit > 0:
        return max(1, explicit)
    if kind == "argon2id" and int(work_factor) >= 131072:
        return max(1, int(jobs))
    # Larger Scrypt batches already expose parallelism. Verify/report after
    # each batch rather than hiding an early hit behind 24 such batches.
    if kind == "scrypt":
        return max(1, int(jobs))
    return 0


def kdf_release_every_n_sub_batches() -> int:
    return _setting_int("GPU_KDF_RELEASE_EVERY", DEFAULT_KDF_RELEASE_EVERY, min_val=0, max_val=64)


def maybe_release_gpu_after_kdf_sub_batch(sub_batch_index: int, *, is_last: bool) -> None:
    """설정된 주기 또는 저 VRAM 안전 모드에서 캐시 메모리를 해제."""
    every = kdf_release_every_n_sub_batches()
    vram_fraction = _setting_float(
        "GPU_KDF_VRAM_FRACTION",
        DEFAULT_VRAM_FRACTION,
    )
    low_vram_final_release = bool(
        is_last and vram_fraction <= LOW_VRAM_AUTO_RELEASE_FRACTION
    )
    # 0 means session-lifetime reuse. OOM recovery and execution teardown own
    # exceptional/final cleanup.  The exception is an explicitly low VRAM
    # fraction: retaining old workspace shapes would contradict that limit.
    if low_vram_final_release or (
        every > 0 and (is_last or ((sub_batch_index + 1) % every == 0))
    ):
        release_gpu_memory_after_batch()
        kdf_batch_cooldown()


def scrypt_vram_bytes_per_password(n: int, r: int, p: int) -> int:
    """하위 호환 — `scrypt_device_bytes_per_job` 래퍼."""
    return scrypt_device_bytes_per_job(n, r, p)


def scrypt_device_bytes_per_job(n: int, r: int, p: int, *, storage_factor: Optional[int] = None) -> int:
    """Scrypt CUDA ROMix 1 password당 device 메모리 추정 (V 배열 + B/X/Y + 여유)."""
    from runner.gpu_scrypt_cuda import scrypt_bmix_bytes, scrypt_chunk_bytes

    chunk = scrypt_chunk_bytes(r)
    blen = scrypt_bmix_bytes(r, p)
    jobs = max(1, int(p))
    if storage_factor is None:
        from runner.gpu_scrypt_policy import storage_factor as selected_storage_factor
        storage_factor = selected_storage_factor(n, r, p)
    factor = 2 if storage_factor == 2 and r == 8 else 1
    v_bytes = jobs * (int(n) // factor) * chunk
    b_xy = blen + jobs * chunk * 2
    slack = max(2 * 1024 * 1024, int(v_bytes * 0.08))
    return max(1, v_bytes + b_xy + slack)


def compute_scrypt_batch_jobs(n: int, r: int, p: int, *, vram_budget: Optional[int] = None) -> int:
    if vram_budget is None:
        vram_budget = safe_vram_budget_bytes()
    per = scrypt_device_bytes_per_job(n, r, p)
    by_vram = max(1, vram_budget // per)
    cap = env_scrypt_max_batch_cap()
    candidate = max(1, min(by_vram, cap))
    if _scrypt_probe_enabled():
        try:
            from runner.gpu_scrypt_cuda import probe_scrypt_batch_capacity

            probed = probe_scrypt_batch_capacity(n, r, p, max_jobs=candidate)
            candidate = max(1, min(candidate, probed))
        except Exception:
            pass
    return candidate


def _has_reusable_scrypt_workspace(
    jobs: int,
    n: int,
    r: int,
    p: int,
    *,
    device_id: int,
) -> bool:
    """Check that every exact Scrypt ROMix device buffer still exists."""
    try:
        from runner.gpu_scrypt_cuda import scrypt_bmix_bytes, scrypt_chunk_bytes
        from runner.runtime.memory_pool import has_cached_device_array

        batch = max(1, int(jobs))
        romix_jobs = batch * max(1, int(p))
        chunk = scrypt_chunk_bytes(int(r))
        blen = scrypt_bmix_bytes(int(r), int(p))
        from runner.gpu_scrypt_policy import storage_factor
        factor = storage_factor(n, r, p)
        suffix = "_tmto2" if factor == 2 else ""
        checks = (
            ((batch, blen), "uint8", f"scrypt_B_{blen}"),
            ((romix_jobs, int(n) // factor, chunk), "uint8", f"scrypt_V_{int(n)}_{chunk}{suffix}"),
            ((romix_jobs, chunk * 2), "uint8", f"scrypt_XY_{chunk}"),
        )
        return all(
            has_cached_device_array(
                shape,
                dtype=dtype,
                tag=tag,
                device_id=device_id,
            )
            for shape, dtype, tag in checks
        )
    except Exception:
        return False


def _reusable_scrypt_batch_jobs(
    device_id: int,
    n: int,
    r: int,
    p: int,
    probe_enabled: int,
) -> Optional[int]:
    """Find the largest cached Scrypt batch with a surviving workspace."""
    cap = env_scrypt_max_batch_cap()
    prefix = (int(device_id), int(n), int(r), int(p))
    candidates = {
        int(jobs)
        for key, jobs in _scrypt_batch_jobs_cache.items()
        if len(key) >= 6
        and key[:4] == prefix
        and int(key[5]) == int(probe_enabled)
        and 1 <= int(jobs) <= cap
    }
    for jobs in sorted(candidates, reverse=True):
        if _has_reusable_scrypt_workspace(
            jobs,
            n,
            r,
            p,
            device_id=device_id,
        ):
            return jobs
    return None


def resolve_scrypt_batch_jobs(
    n: int,
    r: int,
    p: int,
    *,
    vram_budget: Optional[int] = None,
) -> int:
    """세션·GPU·파라미터별 Scrypt 배치 크기 (캐시 + VRAM 프로브)."""
    dev = current_cuda_device_id()
    probe_enabled = int(_scrypt_probe_enabled())
    if vram_budget is None:
        reusable_jobs = _reusable_scrypt_batch_jobs(
            dev,
            n,
            r,
            p,
            probe_enabled,
        )
        if reusable_jobs is not None:
            return reusable_jobs

    budget = int(vram_budget if vram_budget is not None else safe_vram_budget_bytes())
    per_job = scrypt_device_bytes_per_job(n, r, p, storage_factor=1)
    effective_upper = max(
        1,
        min(env_scrypt_max_batch_cap(), budget // max(1, per_job)),
    )
    # Profiles may reduce the occupancy ceiling, but can never enlarge the
    # supplied absolute budget (in particular an unknown-type child share).
    try:
        from runner.gpu_scrypt_policy import resolve_profile

        tuned = resolve_profile(n, r, p, effective_upper, budget)
        if tuned is not None:
            effective_upper = min(
                env_scrypt_max_batch_cap(), max(1, int(tuned)),
                max(1, budget // scrypt_device_bytes_per_job(n, r, p)),
            )
    except Exception:
        pass
    # A forced memory-saving kernel also needs its own physical capacity.
    if get_str("GPU_SCRYPT_KERNEL") not in (None, "", "auto"):
        effective_upper = min(env_scrypt_max_batch_cap(),
                              max(1, budget // scrypt_device_bytes_per_job(n, r, p)))
    # Free VRAM and the configured cap can change while the process remains
    # alive.  Caching only by device/KDF parameters could reuse a formerly safe
    # 32-job result after another application has consumed VRAM.  The effective
    # safe upper bound keeps cache reuse without bypassing the new budget.
    key = (
        dev,
        int(n),
        int(r),
        int(p),
        int(effective_upper),
        probe_enabled,
    )
    if key in _scrypt_batch_jobs_cache:
        return _scrypt_batch_jobs_cache[key]
    jobs = compute_scrypt_batch_jobs(n, r, p, vram_budget=budget)
    jobs = min(jobs, effective_upper)
    _scrypt_batch_jobs_cache[key] = jobs
    if jobs > 1:
        vram_mb = max(1, budget // (1024 * 1024))
        print(
            f"[정보] Scrypt GPU 배치 보정: 동시 job {jobs}개 "
            f"(N={n}, r={r}, p={p}, VRAM 예산 ~{vram_mb:,}MB)"
        )
    return jobs


def compute_argon2_batch_jobs(
    memory_cost: int,
    parallelism: int,
    *,
    vram_budget: Optional[int] = None,
    hash_len: int = 32,
) -> int:
    if vram_budget is None:
        vram_budget = safe_vram_budget_bytes()
    per = argon2_device_bytes_per_job(memory_cost, parallelism, hash_len=hash_len)
    by_vram = max(1, vram_budget // per)
    cap = env_argon2_max_batch_cap()
    candidate = max(1, min(by_vram, cap))
    if _argon2_probe_enabled():
        try:
            from runner.gpu_argon2_cuda import probe_argon2_batch_capacity

            probed = probe_argon2_batch_capacity(
                memory_cost,
                parallelism,
                hash_len=hash_len,
                max_jobs=candidate,
            )
            candidate = max(1, min(candidate, probed))
        except Exception:
            pass
    return candidate


def _has_reusable_argon2_workspace(
    jobs: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
    *,
    device_id: int,
) -> bool:
    """Check that every exact Argon2 device buffer for ``jobs`` still exists."""
    try:
        from runner.gpu_argon2_cuda import ARGON2_BLOCK_SIZE, align_argon2_memory
        from runner.runtime.memory_pool import has_cached_device_array

        batch = max(1, int(jobs))
        lanes = max(1, int(parallelism))
        memory_blocks, segment_length, _ = align_argon2_memory(
            int(memory_cost), lanes
        )
        checks = (
            ((batch,), "int32", "argon2_pwd_lens"),
            ((batch,), "int32", "argon2_salt_lens"),
            ((batch, 256), "uint8", "argon2_pwd_pad"),
            ((batch, 256), "uint8", "argon2_salt_pad"),
            ((batch, int(hash_len)), "uint8", "argon2_out"),
            (
                (batch, memory_blocks * ARGON2_BLOCK_SIZE),
                "uint8",
                f"argon2_mem_{memory_blocks}",
            ),
            (
                (lanes, 2, segment_length),
                "uint64",
                f"argon2_addresses_{lanes}_{segment_length}",
            ),
        )
        return all(
            has_cached_device_array(
                shape,
                dtype=dtype,
                tag=tag,
                device_id=device_id,
            )
            for shape, dtype, tag in checks
        )
    except Exception:
        return False


def _reusable_argon2_batch_jobs(
    device_id: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
    probe_enabled: int,
) -> Optional[int]:
    """Find the largest cached batch whose complete device workspace survives."""
    cap = env_argon2_max_batch_cap()
    prefix = (
        int(device_id),
        int(memory_cost),
        int(parallelism),
        int(hash_len),
    )
    candidates = {
        int(jobs)
        for key, jobs in _argon2_batch_jobs_cache.items()
        if len(key) >= 6
        and key[:4] == prefix
        and int(key[5]) == int(probe_enabled)
        and 1 <= int(jobs) <= cap
    }
    for jobs in sorted(candidates, reverse=True):
        if _has_reusable_argon2_workspace(
            jobs,
            memory_cost,
            parallelism,
            hash_len,
            device_id=device_id,
        ):
            return jobs
    return None


def resolve_argon2_batch_jobs(
    memory_cost: int,
    parallelism: int,
    *,
    vram_budget: Optional[int] = None,
    hash_len: int = 32,
) -> int:
    """세션·GPU·파라미터별 Argon2 배치 크기 (캐시 + VRAM 프로브)."""
    dev = current_cuda_device_id()
    probe_enabled = int(_argon2_probe_enabled())

    # An implicit budget is based on *current free* VRAM.  Once the complete
    # Argon2 workspace has been allocated, that free value naturally drops.
    # Reusing the exact resident buffers needs no second multi-GiB allocation,
    # so do not interpret our own cache as external VRAM pressure.  Explicit
    # budgets remain strict and deliberately bypass this shortcut.
    if vram_budget is None:
        reusable_jobs = _reusable_argon2_batch_jobs(
            dev,
            memory_cost,
            parallelism,
            hash_len,
            probe_enabled,
        )
        if reusable_jobs is not None:
            return reusable_jobs

    budget = int(vram_budget if vram_budget is not None else safe_vram_budget_bytes())
    per_job = argon2_device_bytes_per_job(
        memory_cost,
        parallelism,
        hash_len=hash_len,
    )
    effective_upper = max(
        1,
        min(env_argon2_max_batch_cap(), budget // max(1, per_job)),
    )
    key = (
        dev,
        int(memory_cost),
        int(parallelism),
        int(hash_len),
        int(effective_upper),
        probe_enabled,
    )
    if key in _argon2_batch_jobs_cache:
        return _argon2_batch_jobs_cache[key]
    jobs = compute_argon2_batch_jobs(
        memory_cost,
        parallelism,
        vram_budget=budget,
        hash_len=hash_len,
    )
    _argon2_batch_jobs_cache[key] = jobs
    if jobs > 1:
        vram_mb = max(1, budget // (1024 * 1024))
        print(
            f"[정보] Argon2id GPU 배치 보정: 동시 job {jobs}개 "
            f"(memory={memory_cost}, p={parallelism}, VRAM 예산 ~{vram_mb:,}MB)"
        )
    return jobs


def argon2_vram_bytes_per_password(memory_cost: int, parallelism: int) -> int:
    """하위 호환 — `argon2_device_bytes_per_job` 래퍼."""
    return argon2_device_bytes_per_job(memory_cost, parallelism)


def argon2_device_bytes_per_job(
    memory_cost: int,
    parallelism: int,
    *,
    hash_len: int = 32,
) -> int:
    """Argon2id CUDA 커널 1 job당 device 메모리 추정 (workspace + I/O + CuPy 여유)."""
    from runner.gpu_argon2_cuda import ARGON2_BLOCK_SIZE, align_argon2_memory

    memory_blocks, segment_length, _ = align_argon2_memory(
        memory_cost, parallelism
    )
    workspace = int(memory_blocks) * int(ARGON2_BLOCK_SIZE)
    io_bufs = 256 * 2 + int(hash_len) + 64
    slack = max(2 * 1024 * 1024, int(workspace * 0.10))
    # The data-independent address schedule is shared by every candidate in
    # the request.  It is a small fixed allocation, not a per-job cost.
    return max(1, workspace + io_bufs + slack)


def build_memory_hard_kdf_launch_plan(
    params: Optional[Dict[str, Any]],
    *,
    vram_budget: Optional[int] = None,
) -> Optional[MemoryHardKdfLaunchPlan]:
    """Build one shared Argon2/Scrypt GPU batching plan for logs and execution sizing."""
    if not params:
        return None
    kind = str(params.get("kind", "")).lower()
    vram = vram_budget if vram_budget is not None else safe_vram_budget_bytes()
    max_chunk = _setting_int(
        "GPU_KDF_MAX_CANDIDATE_CHUNK",
        DEFAULT_KDF_MAX_CANDIDATE_CHUNK,
        min_val=64,
        max_val=65_536,
    )

    if kind == "scrypt":
        n = int(params.get("n", 16384))
        r = int(params.get("r", 8))
        p = int(params.get("p", 1))
        jobs = resolve_scrypt_batch_jobs(n, r, p, vram_budget=vram)
        from runner.gpu_scrypt_policy import selected_variant
        sub = _scaled_scrypt_inner_sub_batches(jobs, n)
        tuned = jobs * sub
        response_cap = _memory_hard_response_chunk_cap(kind, jobs, n)
        if response_cap > 0:
            tuned = min(tuned, max(jobs, response_cap))
        chunk = max(jobs, min(tuned, max_chunk))
        return MemoryHardKdfLaunchPlan(
            kind=kind,
            jobs=jobs,
            chunk_size=chunk,
            sub_batches=max(1, (int(chunk) + max(1, jobs) - 1) // max(1, jobs)),
            vram_budget=vram,
            bytes_per_job=scrypt_device_bytes_per_job(n, r, p),
            response_chunk_cap=response_cap,
            work_factor=n,
            scrypt_variant=selected_variant(n, r, p),
            scrypt_params=(n, r, p),
        )

    if kind == "argon2id":
        memory_cost = int(params.get("memory_cost", 65536))
        parallelism = int(params.get("parallelism", 4))
        jobs = resolve_argon2_batch_jobs(memory_cost, parallelism, vram_budget=vram)
        sub = _scaled_argon2_inner_sub_batches(jobs, memory_cost)
        tuned = jobs * sub
        response_cap = _memory_hard_response_chunk_cap(kind, jobs, memory_cost)
        if response_cap > 0:
            tuned = min(tuned, max(jobs, response_cap))
        chunk = max(jobs, min(tuned, max_chunk))
        return MemoryHardKdfLaunchPlan(
            kind=kind,
            jobs=jobs,
            chunk_size=chunk,
            sub_batches=max(1, (int(chunk) + max(1, jobs) - 1) // max(1, jobs)),
            vram_budget=vram,
            bytes_per_job=argon2_device_bytes_per_job(memory_cost, parallelism),
            response_chunk_cap=response_cap,
            work_factor=memory_cost,
        )

    return None


def recommend_memory_hard_kdf_chunk_size(
    params: Optional[Dict[str, Any]],
    *,
    vram_budget: Optional[int] = None,
) -> int:
    env = (get_str("GPU_HYBRID_KDF_CANDIDATE_CHUNK") or "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    if not params:
        return _setting_int(
            "GPU_KDF_DEFAULT_CANDIDATE_CHUNK",
            DEFAULT_KDF_CANDIDATE_CHUNK,
            min_val=1,
            max_val=1_000_000,
        )

    kind = str(params.get("kind", "")).lower()
    vram = vram_budget if vram_budget is not None else safe_vram_budget_bytes()

    if kind in {"scrypt", "argon2id"}:
        plan = build_memory_hard_kdf_launch_plan(params, vram_budget=vram)
        if plan is not None:
            return plan.chunk_size

    if kind in {"pbkdf2", "pbkdf1", "kdf_openssl", "repeated_hash"}:
        return recommend_iterative_kdf_bruteforce_chunk_size(
            params, candidate_count=0
        )

    return _setting_int(
        "GPU_KDF_DEFAULT_CANDIDATE_CHUNK",
        DEFAULT_KDF_CANDIDATE_CHUNK,
        min_val=1,
        max_val=1_000_000,
    )


def estimate_cpu_memory_hard_kdf_ram_per_process(params: Optional[Dict[str, Any]]) -> int:
    """CPU Pool 워커 1개가 Argon2/Scrypt 실행 시 peak RAM 추정."""
    if not params:
        return 256 * 1024 * 1024
    kind = str(params.get("kind", "")).lower()
    if kind == "argon2id":
        memory_cost = int(params.get("memory_cost", 65536))
        parallelism = max(1, int(params.get("parallelism", 1)))
        return max(96 * 1024 * 1024, memory_cost * 1024 * parallelism + 48 * 1024 * 1024)
    if kind == "scrypt":
        n = int(params.get("n", 16384))
        r = int(params.get("r", 8))
        p = max(1, int(params.get("p", 1)))
        return max(96 * 1024 * 1024, n * r * 128 * p + 48 * 1024 * 1024)
    return 128 * 1024 * 1024


def cap_cpu_memory_hard_kdf_pool_workers(
    params: Optional[Dict[str, Any]],
    *,
    requested_workers: int,
) -> int:
    """
    CPU-only Pool에서 Argon2/Scrypt 동시 프로세스 상한.
    VRAM이 아닌 시스템 RAM 기준(보수적).
    """
    requested = max(1, int(requested_workers or 1))
    if not params:
        return requested
    kind = str(params.get("kind", "")).lower()
    if kind not in {"argon2id", "scrypt"}:
        return requested
    per = estimate_cpu_memory_hard_kdf_ram_per_process(params)
    try:
        import sys

        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                budget = int(stat.ullAvailPhys * 0.45)
            else:
                budget = 2 * 1024**3
        else:
            budget = 2 * 1024**3
    except Exception:
        budget = 2 * 1024**3
    cap = max(1, int(budget // max(per, 1)))
    default_cap = 8 if kind == "argon2id" else 6
    if kind == "argon2id":
        memory_cost = int(params.get("memory_cost", 65536) or 65536)
        if memory_cost >= 65536:
            # High-memory Argon2id is usually memory-bandwidth bound. Many CPU
            # workers can make each candidate slower and delay first progress.
            default_cap = 1
    cap = min(cap, _setting_int("CPU_KDF_POOL_WORKERS_MAX", default_cap, min_val=1, max_val=32))
    return max(1, min(requested, cap))


def _kdf_pool_workers_force() -> bool:
    return is_truthy("GPU_KDF_POOL_WORKERS_FORCE")


def _kdf_pool_windows_max() -> int:
    return _setting_int(
        "GPU_KDF_POOL_WINDOWS_MAX",
        DEFAULT_KDF_POOL_WINDOWS_MAX,
        min_val=2,
        max_val=8,
    )


def _kdf_pool_workers_max_cap() -> int:
    return _setting_int(
        "GPU_KDF_POOL_WORKERS_MAX",
        DEFAULT_KDF_POOL_WORKERS_MAX,
        min_val=2,
        max_val=8,
    )


def estimate_memory_hard_kdf_process_peak_bytes(
    params: Optional[Dict[str, Any]],
    *,
    vram_budget: Optional[int] = None,
) -> int:
    """단일 GPU Pool 워커 1개가 peak로 쓸 VRAM 추정 (배치 job × per-job + 여유)."""
    if not params:
        return _FALLBACK_VRAM_BUDGET
    budget = vram_budget if vram_budget is not None else safe_vram_budget_bytes()
    kind = str(params.get("kind", "")).lower()
    if kind == "scrypt":
        n = int(params.get("n", 16384))
        r = int(params.get("r", 8))
        p = int(params.get("p", 1))
        jobs = compute_scrypt_batch_jobs(n, r, p, vram_budget=budget)
        per = scrypt_device_bytes_per_job(n, r, p)
        return max(per, jobs * per)
    if kind == "argon2id":
        memory_cost = int(params.get("memory_cost", 65536))
        parallelism = int(params.get("parallelism", 1))
        jobs = compute_argon2_batch_jobs(
            memory_cost, parallelism, vram_budget=budget, hash_len=32
        )
        per = argon2_device_bytes_per_job(memory_cost, parallelism)
        return max(per, jobs * per)
    if kind in {"pbkdf2", "pbkdf1", "kdf_openssl", "repeated_hash"}:
        iterations = int(params.get("iterations", 1000))
        key_len = int(params.get("key_len", 32))
        jobs = compute_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=budget)
        return iterative_kdf_device_bytes_per_job(
            iterations, key_len, batch_jobs=jobs
        )
    return _FALLBACK_VRAM_BUDGET


def _auto_memory_hard_kdf_pool_workers(
    params: Optional[Dict[str, Any]],
    *,
    base_cpu_workers: int,
    max_cap: int,
) -> int:
    if not params:
        return 0
    total_budget = safe_vram_budget_bytes()
    per_proc = estimate_memory_hard_kdf_process_peak_bytes(
        params, vram_budget=total_budget
    )
    if per_proc <= 0:
        return 0
    # 프로세스당 peak + 15% 드라이버 여유
    by_vram = max(1, int(total_budget // (per_proc * 1.15)))
    workers = min(max_cap, by_vram, max(1, int(base_cpu_workers)))
    return workers if workers >= 2 else 0


def _apply_kdf_pool_windows_cap(workers: int, *, explicit_request: bool) -> int:
    if workers < 2:
        return 0
    if sys.platform != "win32" or _kdf_pool_workers_force():
        return workers
    win_cap = _kdf_pool_windows_max()
    if workers > win_cap:
        if explicit_request:
            print(
                f"[경고] Windows memory-hard KDF GPU Pool — "
                f"요청 {workers}프로세스 → {win_cap}개로 제한 "
                f"(GPU_KDF_POOL_WORKERS_FORCE=1 또는 GPU_KDF_POOL_WINDOWS_MAX 조정)"
            )
        workers = min(workers, win_cap)
    return workers if workers >= 2 else 0


def gpu_kdf_kind(params: Optional[Dict[str, Any]]) -> str:
    return str((params or {}).get("kind", "")).lower()


def is_memory_heavy_gpu_kdf(params: Optional[Dict[str, Any]]) -> bool:
    """Scrypt/Argon2id — VRAM 분할 GPU Pool 후보."""
    return gpu_kdf_kind(params) in _MEMORY_HEAVY_GPU_KDF_KINDS


def is_iterative_gpu_kdf(params: Optional[Dict[str, Any]]) -> bool:
    """Compatibility alias for non-memory KDF scheduling."""
    return is_non_memory_gpu_kdf(params)


def is_non_memory_gpu_kdf(params: Optional[Dict[str, Any]]) -> bool:
    """PBKDF/HKDF 등 — 단일 CUDA 프로세스 + 대형 GPU 배치."""
    return gpu_kdf_kind(params) in _NON_MEMORY_GPU_KDF_KINDS


def iterative_kdf_force_cuda() -> bool:
    """Deprecated compatibility API; device selection now follows the UI checkbox."""
    return False


def non_memory_kdf_force_cuda() -> bool:
    """Deprecated compatibility API; the separate force-CUDA setting was removed."""
    return False


def iterative_auto_cpu_pool_enabled() -> bool:
    """Deprecated compatibility API; KDFs are no longer auto-routed to CPU."""
    return False


def iterative_kdf_cpu_pool_max_iterations() -> int:
    """Deprecated compatibility value; it no longer controls device routing."""
    return DEFAULT_ITERATIVE_KDF_CPU_POOL_MAX_ITERATIONS


def iterative_kdf_cpu_pool_preferred(params: Optional[Dict[str, Any]]) -> bool:
    """Deprecated compatibility API; the user-selected device always wins."""
    return False


def argon2_cuda_force_enabled() -> bool:
    """Deprecated compatibility API; the UI checkbox selects CUDA."""
    return False


def argon2_cpu_pool_preferred(params: Optional[Dict[str, Any]]) -> bool:
    """Deprecated compatibility API; Argon2 is not auto-routed to CPU."""
    return False


def should_route_iterative_kdf_to_cpu_pool(params: Optional[Dict[str, Any]]) -> bool:
    """Deprecated compatibility API; KDF device selection is explicit."""
    return False


def _finalize_kdf_pool_workers(
    workers: int,
    *,
    base_cpu_workers: int,
    max_cap: int,
    unknown_type_mode: bool,
    explicit_request: bool,
) -> int:
    if workers <= 1:
        return 0
    workers = min(workers, max_cap, max(1, int(base_cpu_workers)))
    if unknown_type_mode and workers > 2:
        workers = max(2, workers // 2)
    workers = _apply_kdf_pool_windows_cap(workers, explicit_request=explicit_request)
    return workers if workers >= 2 else 0


def resolve_memory_hard_kdf_pool_workers(
    params: Optional[Dict[str, Any]],
    *,
    base_cpu_workers: int = 1,
    unknown_type_mode: bool = False,
) -> int:
    """
    memory-hard KDF(Scrypt/Argon2id)용 제한 GPU Pool 워커 수.

    - auto: VRAM·CPU 기준 자동 (Windows는 드라이버 경합 방지를 위해 단일 CUDA)
    - 0/단일/off: 단일 CUDA 프로세스 강제
    - 2~N: 명시적 고정 (각 프로세스가 VRAM 예산을 N으로 나눔)

    PBKDF2/PBKDF1 등 반복 KDF는 GPU Pool 미사용(항상 0, 단일 GPU 배치).
    """
    if not is_memory_heavy_gpu_kdf(params):
        raw_hint = (
            get_str("GPU_KDF_POOL_WORKERS", DEFAULT_KDF_POOL_WORKERS)
            or DEFAULT_KDF_POOL_WORKERS
        ).strip().lower()
        if is_iterative_gpu_kdf(params) and raw_hint not in (
            "",
            "auto",
            "0",
            "off",
            "false",
            "no",
            "single",
        ):
            print(
                "[안내] PBKDF 등 반복 KDF는 GPU Pool 다중 프로세스를 사용하지 않습니다. "
                "단일 CUDA 프로세스로 실행합니다."
            )
        return 0

    raw = (
        get_str("GPU_KDF_POOL_WORKERS", DEFAULT_KDF_POOL_WORKERS)
        or DEFAULT_KDF_POOL_WORKERS
    ).strip().lower()
    max_cap = _kdf_pool_workers_max_cap()
    explicit_request = raw not in ("", "0", "off", "false", "no", "single", "auto")

    if raw in ("", "0", "off", "false", "no", "single"):
        return 0

    if raw == "auto":
        # Multiple CUDA contexts contending for one Windows display GPU are
        # consistently slower for memory-hard kernels and may stall the UI.
        # Keep multi-process GPU execution as an explicit/forced opt-in.
        if sys.platform == "win32" and not _kdf_pool_workers_force():
            return 0
        workers = _auto_memory_hard_kdf_pool_workers(
            params,
            base_cpu_workers=base_cpu_workers,
            max_cap=max_cap,
        )
        explicit_request = False
    else:
        try:
            workers = int(raw)
        except ValueError:
            return 0

    return _finalize_kdf_pool_workers(
        workers,
        base_cpu_workers=base_cpu_workers,
        max_cap=max_cap,
        unknown_type_mode=unknown_type_mode,
        explicit_request=explicit_request,
    )


def per_worker_kdf_vram_budget(pool_workers: int) -> int:
    """Pool 워커 1개당 KDF VRAM 예산."""
    if pool_workers < 2:
        return safe_vram_budget_bytes()
    total = safe_vram_budget_bytes()
    return max(32 * 1024 * 1024, total // pool_workers)


def describe_memory_hard_kdf_gpu_parallelism(
    params: Optional[Dict[str, Any]],
    *,
    pool_workers: int = 0,
    launch_plan: Optional[MemoryHardKdfLaunchPlan] = None,
    vram_budget: Optional[int] = None,
) -> str:
    """memory-hard KDF GPU 배치 병렬 계획 요약 (단일 CUDA 프로세스 또는 제한 Pool)."""
    if not params:
        return ""
    pool_workers = max(0, int(pool_workers or 0))
    if launch_plan is not None:
        vram = int(launch_plan.vram_budget)
    elif vram_budget is not None:
        vram = int(vram_budget)
    else:
        vram = (
            per_worker_kdf_vram_budget(pool_workers)
            if pool_workers >= 2
            else safe_vram_budget_bytes()
        )
    vram_mb = max(1, vram // (1024 * 1024))
    kind = str(params.get("kind", "")).lower()
    chunk = (
        int(launch_plan.chunk_size)
        if launch_plan is not None
        else recommend_memory_hard_kdf_chunk_size(params, vram_budget=vram)
    )
    pool_txt = (
        f", GPU Pool {pool_workers}프로세스 (VRAM/프로세스 ~{vram_mb:,}MB)"
        if pool_workers >= 2
        else " (Pool 프로세스 병렬 아님)"
    )

    if kind == "scrypt":
        n = int(params.get("n", 16384))
        r = int(params.get("r", 8))
        p = int(params.get("p", 1))
        plan = launch_plan or build_memory_hard_kdf_launch_plan(
            params, vram_budget=vram
        )
        if plan is None:
            return ""
        jobs = plan.jobs
        chunk = plan.chunk_size
        sub = plan.sub_batches
        return (
            f"Scrypt N={n}, r={r}, p={p} — CUDA 커널 동시 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보 (서브배치×{sub}), "
            f"VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    if kind == "argon2id":
        memory_cost = int(params.get("memory_cost", 65536))
        parallelism = int(params.get("parallelism", 1))
        plan = launch_plan or build_memory_hard_kdf_launch_plan(
            params, vram_budget=vram
        )
        if plan is None:
            return ""
        jobs = plan.jobs
        chunk = plan.chunk_size
        sub = plan.sub_batches
        free_vram = estimate_free_vram_bytes()
        free_txt = (
            f", GPU 여유 ~{max(1, free_vram // (1024 * 1024)):,}MB"
            if free_vram
            else ""
        )
        return (
            f"Argon2id memory={memory_cost}, p={parallelism} — CUDA 커널 동시 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보 (서브배치×{sub}), "
            f"VRAM 예산 ~{vram_mb:,}MB{free_txt}{pool_txt}"
        )
    if kind == "pbkdf2":
        iterations = int(params.get("iterations", 1000))
        key_len = int(params.get("key_len", 32))
        hmac = str(params.get("hmac_algo", "SHA256"))
        jobs = resolve_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=vram)
        micro = recommend_iterative_kdf_bruteforce_micro_batch_size(params, vram_budget=vram)
        return (
            f"PBKDF2 iter={iterations}, HMAC={hmac} — GPU 단일 프로세스, 배치 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보 (마이크로배치 {micro:,}), "
            f"VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    if kind == "pbkdf1":
        iterations = int(params.get("iterations", 1000))
        key_len = int(params.get("key_len", 32))
        jobs = resolve_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=vram)
        return (
            f"PBKDF1 iter={iterations} — GPU 배치 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보, VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    if kind == "kdf_openssl":
        iterations = int(params.get("iterations", 1))
        key_len = int(params.get("key_len", 32))
        jobs = resolve_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=vram)
        return (
            f"KDF_OpenSSL iter={iterations} — GPU 배치 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보, VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    if kind == "hkdf":
        key_len = int(params.get("key_len", 32))
        hmac = str(params.get("hmac_algo", "SHA256"))
        jobs = resolve_iterative_kdf_batch_jobs(1, key_len, vram_budget=vram)
        return (
            f"HKDF HMAC={hmac} — GPU 단일 프로세스, 배치 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보, VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    if kind == "repeated_hash":
        iterations = int(params.get("iterations", 1))
        key_len = int(params.get("key_len", 32))
        jobs = resolve_iterative_kdf_batch_jobs(iterations, key_len, vram_budget=vram)
        return (
            f"반복 해싱 iter={iterations} — GPU 배치 job {jobs}개, "
            f"브루트포스 청크 {chunk:,}후보, VRAM 예산 ~{vram_mb:,}MB{pool_txt}"
        )
    return ""
