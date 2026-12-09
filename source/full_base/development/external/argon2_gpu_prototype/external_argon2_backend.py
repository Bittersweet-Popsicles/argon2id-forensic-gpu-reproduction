"""ctypes wrapper for the isolated argon2-gpu comparison DLL.

This module is development-only.  It is deliberately outside ``src`` so the
launcher and packaged application cannot select it accidentally.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Iterable, Sequence


_ERROR_CAPACITY = 2048


class ExternalArgon2Error(RuntimeError):
    pass


def default_dll_path() -> Path:
    local = Path(__file__).resolve().parent / "bin" / "ihada_argon2_gpu_bridge.dll"
    if local.is_file():
        return local
    return (
        Path.home()
        / "AppData"
        / "Local"
        / "Temp"
        / "ihada-a2gpu-build"
        / "bin"
        / "ihada_argon2_gpu_bridge.dll"
    )


class ExternalArgon2Context:
    def __init__(
        self,
        *,
        time_cost: int,
        memory_cost: int,
        parallelism: int,
        hash_len: int,
        batch_size: int,
        salt: bytes,
        device_index: int = 0,
        precompute_refs: bool = False,
        dll_path: Path | None = None,
    ) -> None:
        path = Path(dll_path or default_dll_path()).resolve()
        if not path.is_file():
            raise ExternalArgon2Error(f"prototype DLL not found: {path}")
        self._dll_dirs: list[object] = []
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dirs.append(os.add_dll_directory(str(path.parent)))
            cuda_bin = Path(
                os.environ.get(
                    "CUDA_PATH",
                    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8",
                )
            ) / "bin"
            if cuda_bin.is_dir():
                self._dll_dirs.append(os.add_dll_directory(str(cuda_bin)))
        self._dll = ctypes.CDLL(str(path))
        self._configure_signatures()
        self.batch_size = int(batch_size)
        self.hash_len = int(hash_len)
        self.salt = bytes(salt)

        salt_buffer = (ctypes.c_uint8 * len(self.salt)).from_buffer_copy(self.salt)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        self._handle = self._dll.ihada_argon2_gpu_create(
            int(time_cost),
            int(memory_cost),
            int(parallelism),
            self.hash_len,
            self.batch_size,
            salt_buffer,
            len(self.salt),
            int(device_index),
            int(bool(precompute_refs)),
            error,
            len(error),
        )
        if not self._handle:
            raise ExternalArgon2Error(error.value.decode("utf-8", "replace"))

    def _configure_signatures(self) -> None:
        byte_ptr = ctypes.POINTER(ctypes.c_uint8)
        uint32_ptr = ctypes.POINTER(ctypes.c_uint32)
        self._dll.ihada_argon2_gpu_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            byte_ptr,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._dll.ihada_argon2_gpu_create.restype = ctypes.c_void_p
        self._dll.ihada_argon2_gpu_run.argtypes = [
            ctypes.c_void_p,
            byte_ptr,
            uint32_ptr,
            uint32_ptr,
            byte_ptr,
            uint32_ptr,
            uint32_ptr,
            ctypes.c_uint32,
            byte_ptr,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self._dll.ihada_argon2_gpu_run.restype = ctypes.c_int
        self._dll.ihada_argon2_gpu_destroy.argtypes = [ctypes.c_void_p]
        self._dll.ihada_argon2_gpu_destroy.restype = None

    def run(
        self,
        passwords: Sequence[bytes],
        salts: Sequence[bytes] | None = None,
    ) -> tuple[list[bytes], float]:
        if len(passwords) != self.batch_size:
            raise ValueError(
                f"expected {self.batch_size} passwords, received {len(passwords)}"
            )
        encoded = [bytes(value) for value in passwords]
        encoded_salts = (
            [self.salt] * self.batch_size
            if salts is None
            else [bytes(value) for value in salts]
        )
        if len(encoded_salts) != self.batch_size:
            raise ValueError(
                f"expected {self.batch_size} salts, received {len(encoded_salts)}"
            )
        packed = b"".join(encoded)
        if not packed:
            packed = b"\0"
        offsets_list: list[int] = []
        lengths_list: list[int] = []
        cursor = 0
        for value in encoded:
            offsets_list.append(cursor)
            lengths_list.append(len(value))
            cursor += len(value)

        packed_salts = b"".join(encoded_salts)
        if not packed_salts:
            packed_salts = b"\0"
        salt_offsets_list: list[int] = []
        salt_lengths_list: list[int] = []
        cursor = 0
        for value in encoded_salts:
            salt_offsets_list.append(cursor)
            salt_lengths_list.append(len(value))
            cursor += len(value)

        packed_buffer = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
        offsets = (ctypes.c_uint32 * self.batch_size)(*offsets_list)
        lengths = (ctypes.c_uint32 * self.batch_size)(*lengths_list)
        salt_buffer = (ctypes.c_uint8 * len(packed_salts)).from_buffer_copy(
            packed_salts
        )
        salt_offsets = (ctypes.c_uint32 * self.batch_size)(*salt_offsets_list)
        salt_lengths = (ctypes.c_uint32 * self.batch_size)(*salt_lengths_list)
        output = (ctypes.c_uint8 * (self.batch_size * self.hash_len))()
        elapsed = ctypes.c_double(0.0)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        result = self._dll.ihada_argon2_gpu_run(
            self._handle,
            packed_buffer,
            offsets,
            lengths,
            salt_buffer,
            salt_offsets,
            salt_lengths,
            self.batch_size,
            output,
            ctypes.byref(elapsed),
            error,
            len(error),
        )
        if result != 0:
            raise ExternalArgon2Error(error.value.decode("utf-8", "replace"))
        raw = bytes(output)
        hashes = [
            raw[index * self.hash_len : (index + 1) * self.hash_len]
            for index in range(self.batch_size)
        ]
        return hashes, float(elapsed.value)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._dll.ihada_argon2_gpu_destroy(handle)
            self._handle = None

    def __enter__(self) -> "ExternalArgon2Context":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
