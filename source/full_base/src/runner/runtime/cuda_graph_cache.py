"""CUDA Graph capture/replay cache (refactor phase 7)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Tuple


def cuda_graph_enabled() -> bool:
    try:
        from config.runtime_settings import is_truthy

        return bool(is_truthy("GPU_CUDA_GRAPH"))
    except Exception:
        return False


@dataclass
class CudaGraphEntry:
    graph: Any
    signature: Tuple[Any, ...]
    stream: Any
    device_id: int
    lock: Any = field(default_factory=threading.RLock, repr=False)


class CudaGraphCache:
    """
    동일 shape·동일 device 버퍼 포인터에서 kernel graph replay.

    Argon2 등 반복 배치에 사용. `GPU_CUDA_GRAPH=1` 일 때만 활성.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, CudaGraphEntry] = {}
        self._capture_locks: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self.enabled = cuda_graph_enabled()
        self.replay_count = 0
        self.capture_count = 0
        self.capture_failure_count = 0
        self.replay_failure_count = 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._capture_locks.clear()

    def refresh_enabled(self) -> bool:
        self.enabled = cuda_graph_enabled()
        return self.enabled

    @staticmethod
    def _device_id(cp: Any) -> int:
        try:
            return int(cp.cuda.Device().id)
        except Exception:
            return -1

    @staticmethod
    def _synchronize_producer_stream(cp: Any, graph_stream: Any) -> Any:
        """Order graph work after producer work, using events when available."""
        try:
            producer = cp.cuda.get_current_stream()
        except Exception:
            # 현재 stream 조회를 지원하지 않는 CuPy에서도 capture 자체는 시도한다.
            return None
        if int(getattr(producer, "ptr", -1)) != int(getattr(graph_stream, "ptr", -2)):
            event_cls = getattr(getattr(cp, "cuda", None), "Event", None)
            wait_event = getattr(graph_stream, "wait_event", None)
            if event_cls is not None and callable(wait_event):
                event = event_cls(disable_timing=True)
                event.record(producer)
                wait_event(event)
            else:
                # Compatibility fallback for older CuPy/runtime combinations.
                producer.synchronize()
        return producer

    @staticmethod
    def _capture_graph(stream: Any, launch_fn: Callable[[], None]) -> Any:
        """CuPy가 지원하는 stream capture API로 graph를 생성하고 최초 1회 실행한다."""
        with stream:
            stream.begin_capture()
            try:
                launch_fn()
                return stream.end_capture()
            except Exception:
                # 실패한 capture를 종료해 stream을 다음 실행에서 재사용 가능한 상태로 둔다.
                try:
                    stream.end_capture()
                except Exception:
                    pass
                raise

    @staticmethod
    def _launch_graph(cp: Any, stream: Any, graph: Any, consumer: Any = None) -> None:
        """Submit graph and expose completion to the consumer without host wait."""
        with stream:
            graph.launch(stream)
        if consumer is not None and int(getattr(consumer, "ptr", -1)) != int(
            getattr(stream, "ptr", -2)
        ):
            event_cls = getattr(getattr(cp, "cuda", None), "Event", None)
            wait_event = getattr(consumer, "wait_event", None)
            if event_cls is not None and callable(wait_event):
                done = event_cls(disable_timing=True)
                done.record(stream)
                wait_event(done)
                return
        stream.synchronize()

    def _capture_lock_for(self, internal_key: str) -> Any:
        with self._lock:
            lock = self._capture_locks.get(internal_key)
            if lock is None:
                lock = threading.RLock()
                self._capture_locks[internal_key] = lock
            return lock

    def run_or_capture(
        self,
        key: str,
        signature: Tuple[Any, ...],
        launch_fn: Callable[[], None],
    ) -> bool:
        """
        launch_fn: 동일 device 버퍼에 kernel launch.

        반환: graph replay 사용 여부.
        """
        if not self.refresh_enabled():
            launch_fn()
            return False
        if not key or not isinstance(signature, tuple) or any(x is None for x in signature):
            launch_fn()
            return False
        try:
            import cupy as cp
        except Exception:
            launch_fn()
            return False

        device_id = self._device_id(cp)
        internal_key = f"device={device_id}:{key}"
        with self._lock:
            entry = self._entries.get(internal_key)
        if entry is not None and entry.signature == signature:
            with entry.lock:
                try:
                    producer = self._synchronize_producer_stream(cp, entry.stream)
                    self._launch_graph(cp, entry.stream, entry.graph, producer)
                    with self._lock:
                        self.replay_count += 1
                    return True
                except Exception:
                    with self._lock:
                        self.replay_failure_count += 1
                        self._entries.pop(internal_key, None)
                    # Work may already have been submitted. Retrying the
                    # callable here could execute an in-place kernel twice.
                    raise

        # 동일 key의 동시 최초 호출만 직렬화한다. device id가 다르면 독립 capture한다.
        capture_lock = self._capture_lock_for(internal_key)
        with capture_lock:
            with self._lock:
                entry = self._entries.get(internal_key)
            if entry is not None and entry.signature == signature:
                with entry.lock:
                    try:
                        producer = self._synchronize_producer_stream(cp, entry.stream)
                        self._launch_graph(cp, entry.stream, entry.graph, producer)
                        with self._lock:
                            self.replay_count += 1
                        return True
                    except Exception:
                        with self._lock:
                            self.replay_failure_count += 1
                            self._entries.pop(internal_key, None)
                        raise
            try:
                stream = cp.cuda.Stream(non_blocking=True)
            except Exception:
                with self._lock:
                    self.capture_failure_count += 1
                # capture가 실패해도 기존 동작과 동일한 현재 stream에서 정확히 한 번 실행한다.
                launch_fn()
                return False

            try:
                producer = self._synchronize_producer_stream(cp, stream)
            except Exception:
                with self._lock:
                    self.capture_failure_count += 1
                # The producer stream may already contain submitted work, so
                # retrying launch_fn after a failed synchronization is unsafe.
                raise

            try:
                graph = self._capture_graph(stream, launch_fn)
            except Exception:
                with self._lock:
                    self.capture_failure_count += 1
                # Stream capture records operations without executing them.
                # A direct launch is the compatibility fallback in this case.
                launch_fn()
                return False

            try:
                self._launch_graph(cp, stream, graph, producer)
            except Exception:
                with self._lock:
                    self.capture_failure_count += 1
                # Synchronization can fail after graph work was submitted;
                # a direct fallback would risk a duplicate execution.
                raise

            new_entry = CudaGraphEntry(
                graph=graph,
                signature=signature,
                stream=stream,
                device_id=device_id,
            )
            with self._lock:
                self._entries[internal_key] = new_entry
                self.capture_count += 1
            return True

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "entries": len(self._entries),
            "replay_count": self.replay_count,
            "capture_count": self.capture_count,
            "capture_failures": self.capture_failure_count,
            "replay_failures": self.replay_failure_count,
        }
