"""
CuPy CUDA Argon2id (PHC reference, cooperative block per job).

argon2-cffi `low_level.hash_secret_raw(..., type=ID)` 와 동일 결과.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Optional, Tuple

_MAX_PWD_LEN = 256
_MAX_SALT_LEN = 256
_MAX_HASH_LEN = 64
_MAX_BATCH_JOBS = 64
_MAX_MEM_KIB_PER_JOB = 256 * 1024  # 256 MiB

_KERNEL_PATH = Path(__file__).with_name("gpu_argon2_cuda_kernel.inc")
_CUDA_SRC = (
    'extern "C" {\n'
    + _KERNEL_PATH.read_text(encoding="utf-8-sig")
    + "\n}\n"
    + r"""
extern "C" __global__ void argon2id_init_kernel(
    const unsigned char *pwd_flat,
    const int *pwd_lens,
    const unsigned char *salt_flat,
    const int *salt_lens,
    unsigned char *mem_flat,
    int batch,
    int hash_len,
    int time_cost,
    int memory_cost,
    int lanes,
    int memory_blocks,
    int segment_length,
    int lane_length
) {
  int job = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (job >= batch) return;
  const unsigned char *pwd = pwd_flat + (size_t)job * (size_t)256;
  const unsigned char *salt = salt_flat + (size_t)job * (size_t)256;
  block *memory = (block *)(mem_flat + (size_t)job * (size_t)memory_blocks * (size_t)ARGON2_BLOCK_SIZE);
  argon2_instance_t instance;
  uint8_t blockhash[ARGON2_PREHASH_SEED_LENGTH];
  instance.memory = memory;
  instance.version = ARGON2_VERSION_13;
  instance.passes = time_cost;
  instance.memory_blocks = memory_blocks;
  instance.segment_length = segment_length;
  instance.lane_length = lane_length;
  instance.lanes = lanes;
  instance.type = Argon2_id;
  initial_hash(
      blockhash, pwd, pwd_lens[job], salt, salt_lens[job], lanes,
      hash_len, memory_cost, time_cost, ARGON2_VERSION_13, Argon2_id);
  a2_clear(
      blockhash + ARGON2_PREHASH_DIGEST_LENGTH,
      ARGON2_PREHASH_SEED_LENGTH - ARGON2_PREHASH_DIGEST_LENGTH);
  fill_first_blocks(blockhash, &instance);
}

extern "C" __global__ void argon2id_precompute_addresses_kernel(
    unsigned long long *addresses_flat,
    int batch,
    int time_cost,
    int lanes,
    int memory_blocks,
    int segment_length
) {
  int address_blocks =
      (segment_length + ARGON2_ADDRESSES_IN_BLOCK - 1) /
      ARGON2_ADDRESSES_IN_BLOCK;
  int linear = (int)blockIdx.x;
  int address_index = linear % address_blocks;
  linear /= address_blocks;
  int slice = linear % 2;
  linear /= 2;
  int lane = linear % lanes;
  int job = linear / lanes;
  if (job >= batch) return;

  int tid = (int)threadIdx.x;
  __shared__ block address_block;
  __shared__ block input_block;
  __shared__ block zero_block;
  __shared__ block blockR;
  __shared__ block block_tmp;
  for (int i = tid; i < ARGON2_QWORDS_IN_BLOCK; i += (int)blockDim.x) {
    address_block.v[i] = 0;
    input_block.v[i] = 0;
    zero_block.v[i] = 0;
  }
  __syncthreads();
  if (tid == 0) {
    input_block.v[0] = 0;
    input_block.v[1] = (uint64_t)lane;
    input_block.v[2] = (uint64_t)slice;
    input_block.v[3] = (uint64_t)memory_blocks;
    input_block.v[4] = (uint64_t)time_cost;
    input_block.v[5] = (uint64_t)Argon2_id;
    input_block.v[6] = (uint64_t)(address_index + 1);
  }
  __syncthreads();
  fill_block_coop(
      &zero_block, &input_block, &address_block, 0, &blockR, &block_tmp);
  fill_block_coop(
      &zero_block, &address_block, &address_block, 0, &blockR, &block_tmp);

  size_t base =
      ((size_t)lane * 2ULL + (size_t)slice) * (size_t)segment_length;
  int first = address_index * ARGON2_ADDRESSES_IN_BLOCK;
  for (int i = tid; i < ARGON2_ADDRESSES_IN_BLOCK; i += (int)blockDim.x) {
    if (first + i < segment_length) {
      addresses_flat[base + (size_t)(first + i)] = address_block.v[i];
    }
  }
}

extern "C" __global__ void argon2id_fill_kernel(
    unsigned char *mem_flat,
    const unsigned long long *addresses_flat,
    int batch,
    int time_cost,
    int lanes,
    int memory_blocks,
    int segment_length,
    int lane_length
) {
  int job = (int)blockIdx.x;
  if (job >= batch) return;
  int tid = (int)threadIdx.x;
  block *memory = (block *)(mem_flat + (size_t)job * (size_t)memory_blocks * (size_t)ARGON2_BLOCK_SIZE);
  __shared__ argon2_instance_t instance;
  __shared__ block address_block;
  __shared__ block input_block;
  __shared__ block zero_block;
  __shared__ block blockR;
  __shared__ block block_tmp;
  __shared__ uint32_t shared_ref_offset;
  if (tid == 0) {
    instance.memory = memory;
    instance.version = ARGON2_VERSION_13;
    instance.passes = time_cost;
    instance.memory_blocks = memory_blocks;
    instance.segment_length = segment_length;
    instance.lane_length = lane_length;
    instance.lanes = lanes;
    instance.type = Argon2_id;
  }
  __syncthreads();
  const uint64_t *precomputed_addresses = addresses_flat;
  fill_memory_blocks_coop(
      &instance, &address_block, &input_block, &zero_block,
      &blockR, &block_tmp, &shared_ref_offset, precomputed_addresses);
}

extern "C" __global__ void argon2id_fill_slice_kernel(
    unsigned char *mem_flat,
    const unsigned long long *addresses_flat,
    int batch,
    int pass,
    int slice,
    int time_cost,
    int lanes,
    int memory_blocks,
    int segment_length,
    int lane_length
) {
  int linear = (int)blockIdx.x;
  int lane = linear % lanes;
  int job = linear / lanes;
  if (job >= batch) return;
  int tid = (int)threadIdx.x;
  block *memory = (block *)(
      mem_flat + (size_t)job * (size_t)memory_blocks *
      (size_t)ARGON2_BLOCK_SIZE);
  __shared__ argon2_instance_t instance;
  __shared__ block address_block;
  __shared__ block input_block;
  __shared__ block zero_block;
  __shared__ block blockR;
  __shared__ block block_tmp;
  __shared__ uint32_t shared_ref_offset;
  if (tid == 0) {
    instance.memory = memory;
    instance.version = ARGON2_VERSION_13;
    instance.passes = time_cost;
    instance.memory_blocks = memory_blocks;
    instance.segment_length = segment_length;
    instance.lane_length = lane_length;
    instance.lanes = lanes;
    instance.type = Argon2_id;
  }
  __syncthreads();
  argon2_position_t position;
  position.pass = (uint32_t)pass;
  position.lane = (uint32_t)lane;
  position.slice = (uint8_t)slice;
  position.index = 0;
  const uint64_t *precomputed_addresses = addresses_flat;
  fill_segment_coop(
      &instance, position, &address_block, &input_block, &zero_block,
      &blockR, &block_tmp, &shared_ref_offset, precomputed_addresses);
}

extern "C" __global__ void argon2id_fill_pass0_p1_kernel(
    unsigned char *mem_flat,
    const unsigned long long *addresses_flat,
    int batch,
    int memory_blocks,
    int segment_length,
    int lane_length,
    unsigned int lane_mask
) {
  int job = (int)blockIdx.x;
  if (job >= batch) return;
  __shared__ argon2_instance_t instance;
  __shared__ uint32_t shared_ref_offset;
  if (threadIdx.x == 0) {
    instance.memory = (block *)(
        mem_flat + (size_t)job * (size_t)memory_blocks *
        (size_t)ARGON2_BLOCK_SIZE);
    instance.version = ARGON2_VERSION_13;
    instance.passes = 1;
    instance.memory_blocks = memory_blocks;
    instance.segment_length = segment_length;
    instance.lane_length = lane_length;
    instance.lanes = 1;
    instance.type = Argon2_id;
  }
  __syncthreads();
  const uint64_t *precomputed_addresses = addresses_flat;
  fill_pass0_warp32_p1(
      &instance, &shared_ref_offset, precomputed_addresses, lane_mask);
}

extern "C" __global__ void argon2id_fill_later_p1_kernel(
    unsigned char *mem_flat,
    int batch,
    int time_cost,
    int memory_blocks,
    int segment_length,
    int lane_length,
    unsigned int lane_mask
) {
  int job = (int)blockIdx.x;
  if (job >= batch) return;
  __shared__ argon2_instance_t instance;
  __shared__ uint32_t shared_ref_offset;
  if (threadIdx.x == 0) {
    instance.memory = (block *)(
        mem_flat + (size_t)job * (size_t)memory_blocks *
        (size_t)ARGON2_BLOCK_SIZE);
    instance.version = ARGON2_VERSION_13;
    instance.passes = time_cost;
    instance.memory_blocks = memory_blocks;
    instance.segment_length = segment_length;
    instance.lane_length = lane_length;
    instance.lanes = 1;
    instance.type = Argon2_id;
  }
  __syncthreads();
  fill_later_warp32_p1(
      &instance, (uint32_t)time_cost, &shared_ref_offset, lane_mask);
}

extern "C" __global__ void argon2id_finalize_kernel(
    unsigned char *out_flat,
    unsigned char *mem_flat,
    int batch,
    int hash_len,
    int lanes,
    int memory_blocks,
    int segment_length,
    int lane_length
) {
  int job = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
  if (job >= batch) return;
  unsigned char *out = out_flat + (size_t)job * (size_t)hash_len;
  block *memory = (block *)(mem_flat + (size_t)job * (size_t)memory_blocks * (size_t)ARGON2_BLOCK_SIZE);
  argon2_instance_t instance;
  instance.memory = memory;
  instance.version = ARGON2_VERSION_13;
  instance.passes = 0;
  instance.memory_blocks = memory_blocks;
  instance.segment_length = segment_length;
  instance.lane_length = lane_length;
  instance.lanes = lanes;
  instance.type = Argon2_id;
  finalize_tag(out, hash_len, &instance);
}
"""
)

_kernels = None


def _get_kernels():
    global _kernels
    if _kernels is None:
        import cupy as cp

        _kernels = (
            cp.RawKernel(_CUDA_SRC, "argon2id_init_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_precompute_addresses_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_fill_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_fill_slice_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_fill_pass0_p1_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_fill_later_p1_kernel"),
            cp.RawKernel(_CUDA_SRC, "argon2id_finalize_kernel"),
        )
    return _kernels


def align_argon2_memory(memory_cost: int, lanes: int) -> Tuple[int, int, int]:
    """memory_cost(KiB) → (memory_blocks, segment_length, lane_length)."""
    memory_blocks = int(memory_cost)
    min_blocks = 2 * 4 * lanes
    if memory_blocks < min_blocks:
        memory_blocks = min_blocks
    segment_length = memory_blocks // (lanes * 4)
    memory_blocks = segment_length * lanes * 4
    lane_length = segment_length * 4
    return memory_blocks, segment_length, lane_length


def validate_argon2_params(
    time_cost: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
) -> bool:
    if time_cost < 1 or parallelism < 1 or hash_len < 4:
        return False
    if hash_len > _MAX_HASH_LEN:
        return False
    if memory_cost < 8 * parallelism:
        return False
    if memory_cost > _MAX_MEM_KIB_PER_JOB:
        return False
    memory_blocks, segment_length, lane_length = align_argon2_memory(memory_cost, parallelism)
    if segment_length < 1 or lane_length < 1:
        return False
    _ = memory_blocks
    return True


def max_argon2_batch_jobs(
    memory_cost: int,
    parallelism: int,
    *,
    vram_budget: Optional[int] = None,
    hash_len: int = 32,
) -> int:
    try:
        from runner.gpu_search_session import current_memory_hard_batch_jobs

        planned = current_memory_hard_batch_jobs("argon2id")
        if planned is not None:
            return max(1, min(_MAX_BATCH_JOBS, int(planned)))
    except Exception:
        pass
    from runner.gpu_kdf_limits import resolve_argon2_batch_jobs

    jobs = resolve_argon2_batch_jobs(
        memory_cost,
        parallelism,
        vram_budget=vram_budget,
        hash_len=hash_len,
    )
    return max(1, min(_MAX_BATCH_JOBS, jobs))


def probe_argon2_batch_capacity(
    memory_cost: int,
    parallelism: int,
    *,
    hash_len: int = 32,
    max_jobs: int = 32,
) -> int:
    """
    실제 CUDA 텐서 할당으로 Argon2id 배치 상한을 프로브 (커널 실행 없음).
    예산 기반 상한을 먼저 확인하고, 실패한 경우에만 아래쪽을 이진 탐색한다.
    """
    if max_jobs <= 1:
        return 1
    try:
        import cupy as cp
    except Exception:
        return 1

    memory_blocks, segment_length, _ = align_argon2_memory(
        memory_cost, parallelism
    )
    mem_row = int(memory_blocks) * int(ARGON2_BLOCK_SIZE)

    def can_allocate(candidate: int) -> bool:
        try:
            cp.cuda.Stream.null.synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            # This probe checks allocation capacity only.  The actual KDF
            # initializes all of these buffers, so clearing several GiB here
            # is duplicate device-memory traffic.
            mem_dev = cp.empty((candidate, mem_row), dtype=cp.uint8)
            pwd_pad = cp.empty((candidate, 256), dtype=cp.uint8)
            salt_pad = cp.empty((candidate, 256), dtype=cp.uint8)
            out_dev = cp.empty((candidate, hash_len), dtype=cp.uint8)
            pwd_lens = cp.empty((candidate,), dtype=cp.int32)
            addresses_dev = cp.empty(
                (int(parallelism), 2, segment_length), dtype=cp.uint64
            )
            del mem_dev, pwd_pad, salt_pad, out_dev, pwd_lens, addresses_dev
            cp.cuda.Stream.null.synchronize()
            return True
        except Exception:
            return False
        finally:
            try:
                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass

    upper = int(max_jobs)
    if can_allocate(upper):
        return upper
    lo, hi = 1, upper - 1
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if can_allocate(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return max(1, best)


def argon2id_cpu_reference(
    password: bytes,
    salt: bytes,
    *,
    time_cost: int = 3,
    memory_cost: int = 65536,
    parallelism: int = 4,
    hash_len: int = 32,
) -> bytes:
    from argon2 import low_level

    return low_level.hash_secret_raw(
        password,
        salt,
        time_cost=time_cost,
        memory_cost=memory_cost,
        parallelism=parallelism,
        hash_len=hash_len,
        type=low_level.Type.ID,
    )


def _argon2id_cpu_one(args: Tuple[bytes, bytes, int, int, int, int]) -> Optional[bytes]:
    pwd, salt, time_cost, memory_cost, parallelism, hash_len = args
    if len(salt) < 8:
        return None
    try:
        return argon2id_cpu_reference(
            pwd,
            salt,
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            hash_len=hash_len,
        )
    except Exception:
        return None


def argon2id_cpu_parallel_batch(
    passwords: List[bytes],
    salts: List[bytes],
    *,
    time_cost: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
) -> Optional[List[bytes]]:
    if len(passwords) != len(salts):
        return None
    if not passwords:
        return []
    try:
        from argon2 import low_level  # noqa: F401
    except Exception:
        return None

    jobs = [
        (bytes(p), bytes(s), time_cost, memory_cost, parallelism, hash_len)
        for p, s in zip(passwords, salts)
    ]
    workers = min(len(jobs), os.cpu_count() or 4)
    if workers <= 1:
        return [_argon2id_cpu_one(j) for j in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_argon2id_cpu_one, jobs))


def argon2id_batch_cuda(
    passwords: List[bytes],
    salts: List[bytes],
    *,
    time_cost: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
) -> Optional[List[bytes]]:
    dev = argon2id_batch_cuda_device(
        passwords,
        salts,
        time_cost=time_cost,
        memory_cost=memory_cost,
        parallelism=parallelism,
        hash_len=hash_len,
    )
    if dev is None:
        return None
    try:
        import cupy as cp

        flat = cp.asnumpy(dev)
        batch = int(flat.shape[0])
        return [bytes(flat[i].tolist()) for i in range(batch)]
    except Exception:
        return None


def argon2id_batch_cuda_device(
    passwords: List[bytes],
    salts: List[bytes],
    *,
    time_cost: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
) -> Optional[Any]:
    """
    Argon2id 배치 → device (n, hash_len) uint8.

    phase-7: host list 왕복 없이 다음 cipher/verify에 직접 전달.
    """
    if not passwords:
        try:
            import cupy as cp

            return cp.zeros((0, hash_len), dtype=cp.uint8)
        except Exception:
            return []
    if len(passwords) != len(salts):
        return None
    if not validate_argon2_params(time_cost, memory_cost, parallelism, hash_len):
        return None

    lanes = int(parallelism)
    memory_blocks, segment_length, lane_length = align_argon2_memory(memory_cost, lanes)

    pwds: List[bytes] = []
    slts: List[bytes] = []
    for pwd, salt in zip(passwords, salts):
        if not isinstance(pwd, (bytes, bytearray)) or not isinstance(salt, (bytes, bytearray)):
            return None
        pb, sb = bytes(pwd), bytes(salt)
        if len(pb) > _MAX_PWD_LEN or len(sb) > _MAX_SALT_LEN:
            return None
        pwds.append(pb)
        slts.append(sb)

    try:
        import cupy as cp
        import numpy as np
    except Exception:
        host = argon2id_cpu_parallel_batch(
            pwds,
            slts,
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            hash_len=hash_len,
        )
        if host is None:
            return None
        return host_bytes_to_device_2d(host, row_len=hash_len)

    batch = len(pwds)
    # This low-level entry point owns one complete workspace per candidate.
    # Higher-level callers normally split requests to the VRAM-safe job count,
    # but a new planner/device path must not be able to bypass that contract
    # and request an unbounded multi-GiB allocation.
    safe_jobs = max_argon2_batch_jobs(
        memory_cost,
        parallelism,
        hash_len=hash_len,
    )
    if batch > safe_jobs:
        try:
            from runner.console_output import benchmark_log_print

            benchmark_log_print(
                "[경고] Argon2 CUDA 직접 배치 차단: "
                f"요청 {batch}개 > VRAM 안전 상한 {safe_jobs}개"
            )
        except Exception:
            pass
        return None


    try:
        from runner.runtime.memory_pool import acquire_device_array

        pwd_lens = acquire_device_array(
            (batch,),
            dtype="int32",
            tag="argon2_pwd_lens",
        )
        salt_lens = acquire_device_array(
            (batch,),
            dtype="int32",
            tag="argon2_salt_lens",
        )
        pwd_pad = acquire_device_array(
            (batch, 256),
            dtype="uint8",
            tag="argon2_pwd_pad",
        )
        salt_pad = acquire_device_array(
            (batch, 256),
            dtype="uint8",
            tag="argon2_salt_pad",
        )
        out_dev = acquire_device_array(
            (batch, hash_len),
            dtype="uint8",
            tag="argon2_out",
        )
        mem_dev = acquire_device_array(
            (batch, memory_blocks * ARGON2_BLOCK_SIZE),
            dtype="uint8",
            tag=f"argon2_mem_{memory_blocks}",
        )
        addresses_dev = acquire_device_array(
            (lanes, 2, segment_length),
            dtype="uint64",
            tag=f"argon2_addresses_{lanes}_{segment_length}",
        )
        if any(
            x is None
            for x in (
                pwd_lens,
                salt_lens,
                pwd_pad,
                salt_pad,
                out_dev,
                mem_dev,
                addresses_dev,
            )
        ):
            pwd_lens = cp.empty((batch,), dtype=cp.int32)
            salt_lens = cp.empty((batch,), dtype=cp.int32)
            pwd_pad = cp.empty((batch, 256), dtype=cp.uint8)
            salt_pad = cp.empty((batch, 256), dtype=cp.uint8)
            out_dev = cp.empty((batch, hash_len), dtype=cp.uint8)
            mem_dev = cp.empty((batch, memory_blocks * ARGON2_BLOCK_SIZE), dtype=cp.uint8)
            addresses_dev = cp.empty(
                (lanes, 2, segment_length), dtype=cp.uint64
            )

        host_pwd_lens = np.asarray([len(p) for p in pwds], dtype=np.int32)
        host_salt_lens = np.asarray([len(s) for s in slts], dtype=np.int32)
        host_pwd_pad = np.zeros((batch, 256), dtype=np.uint8)
        host_salt_pad = np.zeros((batch, 256), dtype=np.uint8)
        for i, p in enumerate(pwds):
            host_pwd_pad[i, : len(p)] = np.frombuffer(p, dtype=np.uint8)
        for i, s in enumerate(slts):
            host_salt_pad[i, : len(s)] = np.frombuffer(s, dtype=np.uint8)
        pwd_lens.set(host_pwd_lens)
        salt_lens.set(host_salt_lens)
        pwd_pad.set(host_pwd_pad)
        salt_pad.set(host_salt_pad)

        (
            init_kern,
            precompute_kern,
            fill_kern,
            fill_slice_kern,
            fill_pass0_p1_kern,
            fill_later_p1_kern,
            finalize_kern,
        ) = _get_kernels()
        # One CUDA block owns one candidate.  Threads cooperatively move all 128
        # qwords and execute the eight independent row/column permutations.
        try:
            from config.runtime_settings import get_int

            threads = get_int(
                "GPU_ARGON2_KERNEL_THREADS", 32, min_val=32, max_val=256
            )
        except Exception:
            threads = 32
        threads = max(32, min(256, int(threads or 32)))
        threads = ((threads + 31) // 32) * 32
        fill_grid = (batch,)
        fill_block = (threads,)
        split_passes_p1 = lanes == 1 and threads == 32
        edge_block = (32,)
        edge_grid = ((batch + edge_block[0] - 1) // edge_block[0],)
        address_blocks = (segment_length + 127) // 128
        # Argon2id's data-independent address schedule depends on the KDF
        # parameters and lane, not on the candidate password or salt.  Build
        # one schedule per request and broadcast it to every candidate instead
        # of calculating and storing the same table once per job.
        precompute_grid = (lanes * 2 * address_blocks,)
        init_args = (
            pwd_pad,
            pwd_lens,
            salt_pad,
            salt_lens,
            mem_dev,
            batch,
            hash_len,
            time_cost,
            memory_cost,
            lanes,
            memory_blocks,
            segment_length,
            lane_length,
        )
        fill_args = (
            mem_dev,
            addresses_dev,
            batch,
            time_cost,
            lanes,
            memory_blocks,
            segment_length,
            lane_length,
        )
        parallel_lanes = lanes > 1
        lane_mask = (
            lane_length - 1
            if lane_length > 0 and (lane_length & (lane_length - 1)) == 0
            else 0
        )
        fill_pass0_p1_args = (
            mem_dev,
            addresses_dev,
            batch,
            memory_blocks,
            segment_length,
            lane_length,
            lane_mask,
        )
        fill_later_p1_args = (
            mem_dev,
            batch,
            time_cost,
            memory_blocks,
            segment_length,
            lane_length,
            lane_mask,
        )
        finalize_args = (
            out_dev,
            mem_dev,
            batch,
            hash_len,
            lanes,
            memory_blocks,
            segment_length,
            lane_length,
        )

        def _launch() -> None:
            # Every Argon2 memory block is initialized before its first read:
            # the first two blocks are produced by fill_first_blocks and the
            # remainder are written during pass 0 (with_xor=false).  Clearing
            # the complete multi-GiB workspace here only adds memory traffic.
            init_kern(edge_grid, edge_block, init_args)
            precompute_kern(
                precompute_grid,
                fill_block,
                (
                    addresses_dev,
                    1,
                    time_cost,
                    lanes,
                    memory_blocks,
                    segment_length,
                ),
            )
            if split_passes_p1:
                fill_pass0_p1_kern(
                    fill_grid, fill_block, fill_pass0_p1_args
                )
                if time_cost > 1:
                    fill_later_p1_kern(
                        fill_grid, fill_block, fill_later_p1_args
                    )
            elif parallel_lanes:
                lane_grid = (batch * lanes,)
                for pass_index in range(time_cost):
                    for slice_index in range(4):
                        fill_slice_kern(
                            lane_grid,
                            fill_block,
                            (
                                mem_dev,
                                addresses_dev,
                                batch,
                                pass_index,
                                slice_index,
                                time_cost,
                                lanes,
                                memory_blocks,
                                segment_length,
                                lane_length,
                            ),
                        )
            else:
                fill_kern(fill_grid, fill_block, fill_args)
            finalize_kern(edge_grid, edge_block, finalize_args)

        from runner.runtime.cuda_graph_cache import CudaGraphCache

        if not hasattr(argon2id_batch_cuda_device, "_graph_cache"):
            argon2id_batch_cuda_device._graph_cache = CudaGraphCache()  # type: ignore[attr-defined]
        cache: CudaGraphCache = argon2id_batch_cuda_device._graph_cache  # type: ignore[attr-defined]
        graph_key = (
            "argon2id_shared_addresses_v4",
            batch,
            hash_len,
            time_cost,
            memory_cost,
            lanes,
            memory_blocks,
            segment_length,
            lane_length,
            edge_grid[0],
            edge_block[0],
            fill_grid[0],
            fill_block[0],
            precompute_grid[0],
            int(split_passes_p1),
            int(parallel_lanes),
            lane_mask,
        )
        graph_sig = (
            int(pwd_pad.data.ptr),
            int(pwd_lens.data.ptr),
            int(salt_pad.data.ptr),
            int(salt_lens.data.ptr),
            int(out_dev.data.ptr),
            int(mem_dev.data.ptr),
            int(addresses_dev.data.ptr),
            batch,
            hash_len,
            edge_grid[0],
            edge_block[0],
            fill_grid[0],
            fill_block[0],
            precompute_grid[0],
            int(split_passes_p1),
            int(parallel_lanes),
            lane_mask,
        )
        cache.run_or_capture(str(graph_key), graph_sig, _launch)
        cp.cuda.Stream.null.synchronize()
        return out_dev
    except Exception as exc:
        try:
            from runner.console_output import benchmark_log_print

            benchmark_log_print(f"[경고] Argon2 CUDA 경로 실패: {type(exc).__name__}: {exc}")
        except Exception:
            pass
        return None


def argon2id_batch_cuda_device_bounded(
    passwords: List[bytes],
    salts: List[bytes],
    *,
    time_cost: int,
    memory_cost: int,
    parallelism: int,
    hash_len: int,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Optional[Any]:
    """Run an arbitrary outer batch with a bounded Argon2 workspace.

    ``argon2id_batch_cuda_device`` intentionally owns one full Argon2 memory
    region per input row and therefore rejects requests above the current
    VRAM-safe job count.  Planner batches can be much larger than that inner
    limit.  This wrapper keeps only one safe workspace live at a time and
    copies each completed digest slice into a small, stable device result.

    The result buffer is deliberately not acquired from the reusable
    workspace pool.  A published graph value may remain live while another
    KDF op starts, so aliasing it with the next invocation's output would
    violate the chunk/value lifetime contract.
    """
    if len(passwords) != len(salts):
        return None
    if not passwords:
        try:
            import cupy as cp

            return cp.empty((0, max(0, int(hash_len))), dtype=cp.uint8)
        except Exception:
            return None
    if not validate_argon2_params(time_cost, memory_cost, parallelism, hash_len):
        return None
    if any(not isinstance(s, (bytes, bytearray)) or len(s) < 8 for s in salts):
        return None

    try:
        import cupy as cp
    except Exception:
        return None

    chunk_jobs = max_argon2_batch_jobs(
        memory_cost,
        parallelism,
        hash_len=hash_len,
    )
    if chunk_jobs < 1:
        return None

    try:
        collected = cp.empty((len(passwords), hash_len), dtype=cp.uint8)
    except Exception:
        return None

    for start in range(0, len(passwords), chunk_jobs):
        if cancel_check is not None:
            try:
                if cancel_check():
                    return None
            except Exception:
                return None
        end = min(len(passwords), start + chunk_jobs)
        chunk = argon2id_batch_cuda_device(
            passwords[start:end],
            salts[start:end],
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            hash_len=hash_len,
        )
        if chunk is None:
            return None
        try:
            if int(chunk.shape[0]) != end - start or int(chunk.shape[1]) < hash_len:
                return None
            # The low-level function and this copy use the same ordered CUDA
            # stream.  The workspace may be reused by the next iteration only
            # after this device-to-device copy has consumed its output.
            collected[start:end, :] = chunk[:, :hash_len]
        except Exception:
            return None

    if cancel_check is not None:
        try:
            if cancel_check():
                return None
        except Exception:
            return None
    return collected


def host_bytes_to_device_2d(rows: List[bytes], *, row_len: int) -> Optional[Any]:
    from runner.gpu_cuda_pool import host_bytes_to_device_2d as _h2d

    return _h2d(rows, row_len=row_len)


# Python-side constant mirrored from kernel
ARGON2_BLOCK_SIZE = 1024
