"""Thread-local, explicitly scoped single-GPU search resources.

Inputs are frozen on first use; UI edits apply to the next job. No resource is
shared across jobs/threads. Dynamic graph costs are still evaluated per batch.
"""
import copy
from contextlib import contextmanager
import threading

_local = threading.local()


class GpuSearchSession:
    def __init__(
        self,
        *,
        memory_hard_kind=None,
        memory_hard_batch_jobs=None,
        memory_hard_response_chunk=None,
        memory_hard_launch_plan=None,
    ):
        self.prepared = None
        self.owners = None
        self.settings = None
        self._planned_scrypt_choices = {}
        parameters = getattr(memory_hard_launch_plan, "scrypt_params", ())
        variant = getattr(memory_hard_launch_plan, "scrypt_variant", "")
        if len(parameters) == 3 and variant in {"generic", "generic2", "register", "register_tmto2"}:
            self._planned_scrypt_choices[tuple(parameters)] = variant
        self.scrypt_variant_choices = dict(self._planned_scrypt_choices)
        self.memory_hard_kind = str(memory_hard_kind or "").strip().lower()
        self.memory_hard_batch_jobs = (
            max(1, int(memory_hard_batch_jobs))
            if memory_hard_batch_jobs is not None
            else None
        )
        self.memory_hard_response_chunk = (
            max(1, int(memory_hard_response_chunk))
            if memory_hard_response_chunk is not None
            else None
        )

    def planned_memory_hard_batch_jobs(self, kind):
        if str(kind or "").strip().lower() != self.memory_hard_kind:
            return None
        return self.memory_hard_batch_jobs

    def lower_memory_hard_batch_jobs(self, kind, jobs):
        if str(kind or "").strip().lower() != self.memory_hard_kind:
            return
        value = max(1, int(jobs))
        previous_jobs = self.memory_hard_batch_jobs
        if self.memory_hard_batch_jobs is None:
            self.memory_hard_batch_jobs = value
        else:
            self.memory_hard_batch_jobs = min(
                int(self.memory_hard_batch_jobs), value
            )
        # The default high-memory response boundary equals one job wave and
        # should shrink with an OOM retry.  A larger explicit/multi-wave chunk
        # is a separate user/throughput policy and must not be silently reset.
        if (
            self.memory_hard_response_chunk is not None
            and previous_jobs is not None
            and int(self.memory_hard_response_chunk) <= int(previous_jobs)
        ):
            self.memory_hard_response_chunk = min(
                int(self.memory_hard_response_chunk),
                int(self.memory_hard_batch_jobs),
            )

    def discard(self):
        self.scrypt_variant_choices.clear()
        self.scrypt_variant_choices.update(self._planned_scrypt_choices)
        if self.prepared is not None:
            engine = self.prepared[2]
            engine._active_cancel_check = None
            engine._active_graph_ctx = None
            engine._active_graph_row_index = None
            engine._execution_session.constants.clear()
            bindings = getattr(engine._execution_session, "plan_bindings", None)
            if bindings is not None:
                bindings.clear()
            engine._execution_session.metadata.clear()
            try:
                from runner.runtime.memory_pool import (
                    release_memory_hard_job_resources,
                    trim_device_memory_pool,
                )

                if self.memory_hard_kind in {"argon2id", "scrypt"}:
                    release_memory_hard_job_resources()
                else:
                    trim_device_memory_pool()
            except Exception:
                pass
        self.prepared = self.owners = self.settings = None

    def acquire(self, args):
        from config.runtime_settings import export_effective_settings
        from runner import parallel_worker as worker
        from runner.gpu_hybrid_engine import GPUHybridEngine
        from runner.bruteforce_kernel_plan import plan_bruteforce_kernel

        owners = (args[0], args[1], args[3], args[5])
        settings = export_effective_settings("GPU_")
        try:
            import cupy as cp
            settings = dict(settings, _device_id=int(cp.cuda.Device().id))
        except Exception:
            settings = dict(settings, _device_id=None)
        if (self.prepared is None or self.settings != settings or
                self.prepared[0][2] != args[2] or
                any(a is not b for a, b in zip(owners, self.owners))):
            self.discard()
            template, container, targets, snapshot = copy.deepcopy(owners)
            snapshot = worker._resolve_task_worker_snapshot(snapshot)
            base = (template, container, args[2], targets, snapshot)
            engine = GPUHybridEngine(template, container, args[2])
            plan = plan_bruteforce_kernel(template, container, args[2], verify_snapshot=snapshot)
            quick = worker._build_quick_verify_fn(container, snapshot, template=template,
                                                 container_type=args[2])
            # UnifiedTemplateExecutor contains candidate outputs/user inputs;
            # it remains chunk-scoped until those fields are moved to an
            # explicit execution context. The GPU engine owns job caches only.
            self.prepared = (base, None, engine, plan if plan.eligible else None, quick)
            self.owners, self.settings = owners, settings
        base, _unused_executor, engine, plan, quick = self.prepared
        executor = worker._make_hybrid_executor(base[0], base[1], base[4])
        engine._last_compiled_adapter_stats = {}
        # Graph row/device references belong to one chunk, never the whole job.
        # A stale context can resolve a new candidate against previous outputs.
        engine._active_graph_ctx = None
        engine._active_graph_row_index = None
        task = (*base[:4], args[4], base[4], args[6])
        return task, (executor, engine, plan, quick)


def current_gpu_search_session():
    return getattr(_local, "session", None)


def current_memory_hard_batch_jobs(kind):
    session = current_gpu_search_session()
    if session is None:
        return None
    return session.planned_memory_hard_batch_jobs(kind)


def lower_current_memory_hard_batch_jobs(kind, jobs):
    session = current_gpu_search_session()
    if session is not None:
        session.lower_memory_hard_batch_jobs(kind, jobs)


@contextmanager
def gpu_search_session(
    *,
    memory_hard_kind=None,
    memory_hard_batch_jobs=None,
    memory_hard_response_chunk=None,
    memory_hard_launch_plan=None,
):
    previous = current_gpu_search_session()
    session = GpuSearchSession(
        memory_hard_kind=memory_hard_kind,
        memory_hard_batch_jobs=memory_hard_batch_jobs,
        memory_hard_response_chunk=memory_hard_response_chunk,
        memory_hard_launch_plan=memory_hard_launch_plan,
    )
    _local.session = session
    try:
        yield session
    finally:
        try:
            session.discard()
        finally:
            _local.session = previous
