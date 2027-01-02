"""Cooperative system memory probing, resource budgeting, and GRIB-aligned chunk planning."""

from __future__ import annotations

import asyncio
from collections.abc import Hashable, Mapping, Sequence
from contextlib import AbstractContextManager, ContextDecorator
import contextvars
import math
import os
import threading
from typing import Any, Literal, TypedDict


class SystemMemoryInfo(TypedDict):
    """Schema returned by :func:`probe_system_memory`."""

    total_bytes: int
    available_bytes: int
    process_rss_bytes: int
    compressed_bytes: int | None
    cgroup_limit_bytes: int | None
    cgroup_usage_bytes: int | None
    scheduler_limit_bytes: int | None
    logical_cpus: int
    allocation_cpus: int
    physical_cpus: int
    numa_nodes: int
    probe_source: str


class IoBudgetPlan(TypedDict):
    """Schema returned by :func:`plan_io_budget`."""

    probe_source: str
    total_bytes: int
    available_bytes: int
    process_rss_bytes: int
    logical_cpus: int
    physical_cpus: int
    numa_nodes: int
    numa_aligned: bool
    num_workers: int
    rayon_threads_per_worker: int
    per_worker_budget_bytes: int
    budget_bytes: int
    wavefront_bytes: int
    decode_wave_rows: int
    remote_window: int
    extraction_batch_size: int
    shared_mmap_bytes: int
    extra_private_bytes: int
    leased_host_bytes: int
    oversubscribed: bool
    low_ram_clamped: bool
    ultra_low_ram_clamped: bool
    storage_filesystem_kind: str
    storage_medium: str
    storage_read_strategy: str
    storage_io_cap: int | None
    storage_probe_source: str
    env_recommendations: dict[str, str]
    warnings: list[str]


class StorageMediumInfo(TypedDict):
    """Schema returned by :func:`probe_storage_medium`."""

    path: str
    filesystem_kind: str
    medium: str
    policy: str
    read_strategy: str
    mmap_allowed: bool
    sequential_read_buffer_bytes: int
    probe_source: str


class WorkerPoolPlan(TypedDict):
    """Schema returned by :func:`plan_worker_pool`."""

    probe_source: str
    total_bytes: int
    available_bytes: int
    logical_cpus: int
    physical_cpus: int
    numa_nodes: int
    numa_aligned: bool
    num_workers: int
    rayon_threads_per_worker: int
    per_worker_budget_bytes: int
    estimated_total_rss_bytes: int
    shared_mmap_bytes: int
    extra_private_bytes: int
    leased_host_bytes: int
    task_count: int | None
    waves: int | None
    oversubscribed: bool
    low_ram_clamped: bool
    env_recommendations: dict[str, str]
    warnings: list[str]


_DEFAULT_WAVEFRONT_FALLBACK_BYTES = 64 * 1024 * 1024
_DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES = 4 * 1024 * 1024 * 1024

_PY_BUDGET_VAR: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "gribx_resource_budget", default=None
)
_TLS = threading.local()


def _thread_owned_depth() -> int:
    return int(getattr(_TLS, "py_owned_depth", 0))


def _inc_thread_owned_depth() -> None:
    _TLS.py_owned_depth = _thread_owned_depth() + 1


def _dec_thread_owned_depth() -> None:
    _TLS.py_owned_depth = max(0, _thread_owned_depth() - 1)


def _get_rs_attr(name: str) -> Any | None:
    from . import _gribx_rs

    return getattr(_gribx_rs, name, None)


def _require_rs_attr(name: str) -> Any:
    fn = _get_rs_attr(name)
    if fn is None:
        raise RuntimeError(f"gribx._gribx_rs.{name} is unavailable; rebuild the Rust extension module")
    return fn


try:
    from ._gribx_rs import HostLease as HostLease
except (ImportError, AttributeError):  # pragma: no cover

    class HostLease:  # type: ignore[no-redef]
        """Placeholder HostLease used only when the compiled Rust extension is unavailable."""

        @property
        def bytes(self) -> int:
            raise RuntimeError("gribx._gribx_rs.HostLease is unavailable; rebuild the Rust extension")

        @property
        def path(self) -> str:
            raise RuntimeError("gribx._gribx_rs.HostLease is unavailable; rebuild the Rust extension")

        @property
        def released(self) -> bool:
            return True

        def release(self) -> None:
            return None

        def __enter__(self) -> HostLease:
            raise RuntimeError("gribx._gribx_rs.HostLease is unavailable; rebuild the Rust extension")

        def __exit__(
            self,
            _exc_type: Any = None,
            _exc_val: Any = None,
            _exc_tb: Any = None,
        ) -> Literal[False]:
            return False


def _opt_int(value: Any, *, name: str, min_value: int = 0) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or None, got bool")
    iv = int(value)
    if iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    return iv


def probe_system_memory() -> SystemMemoryInfo:
    """Probe physical/cgroup/scheduler memory limits, RSS, and CPU/NUMA topology."""
    fn = _require_rs_attr("probe_system_memory")
    return fn()


def probe_storage_medium(
    path: str | os.PathLike[str] | None = None,
    policy: str | None = None,
) -> StorageMediumInfo:
    """Probe filesystem kind, storage medium (SSD/HDD/network/tape), and read strategy for ``path``."""
    fn = _require_rs_attr("probe_storage_medium")
    path_arg = os.fspath(path) if path is not None else None
    return fn(path=path_arg, policy=policy)


def current_resource_budget() -> dict[str, Any] | None:
    """Return the active scoped resource budget for the current async/thread context, if any."""
    py_budget = _PY_BUDGET_VAR.get()
    if py_budget is not None:
        return dict(py_budget)
    if _thread_owned_depth() > 0:
        # An outer Python resource_budget on this OS thread belongs to another async task.
        return None
    rs_cur = _get_rs_attr("_current_resource_budget")
    if rs_cur is not None:
        raw = rs_cur()
        if raw is not None:
            return dict(raw)
    return None


def _apply_active_budget_to_io_args(
    *,
    num_workers: int | None,
    max_threads: int | None,
    shared_mmap_bytes: int,
    extra_private_bytes: int,
    explicit_max_mem_bytes: int | None,
    low_ram_ceiling_bytes: int | None = None,
    ultra_low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
) -> tuple[int | None, int | None, int, int, int | None, int | None, int | None, int | None]:
    active = current_resource_budget()
    if active is None:
        return (
            num_workers,
            max_threads,
            shared_mmap_bytes,
            extra_private_bytes,
            explicit_max_mem_bytes,
            low_ram_ceiling_bytes,
            ultra_low_ram_ceiling_bytes,
            max_wavefront_bytes,
        )
    if explicit_max_mem_bytes is None and active.get("max_mem_bytes") is not None:
        explicit_max_mem_bytes = int(active["max_mem_bytes"])
    if num_workers is None and active.get("num_workers") is not None:
        num_workers = int(active["num_workers"])
    if max_threads is None and active.get("max_threads") is not None:
        max_threads = int(active["max_threads"])
    if shared_mmap_bytes == 0 and active.get("shared_mmap_bytes"):
        shared_mmap_bytes = int(active["shared_mmap_bytes"])
    if extra_private_bytes == 0 and active.get("extra_private_bytes"):
        extra_private_bytes = int(active["extra_private_bytes"])
    if low_ram_ceiling_bytes is None and active.get("low_ram_ceiling_bytes") is not None:
        low_ram_ceiling_bytes = int(active["low_ram_ceiling_bytes"])
    if max_wavefront_bytes is None and active.get("max_wavefront_bytes") is not None:
        max_wavefront_bytes = int(active["max_wavefront_bytes"])
    return (
        num_workers,
        max_threads,
        shared_mmap_bytes,
        extra_private_bytes,
        explicit_max_mem_bytes,
        low_ram_ceiling_bytes,
        ultra_low_ram_ceiling_bytes,
        max_wavefront_bytes,
    )


def plan_io_budget(
    message_count: int = 1,
    points_per_message: int = 0,
    itemsize: int = 4,
    compressed_bytes_per_message: int = 0,
    *,
    num_workers: int | None = None,
    max_threads: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    explicit_max_mem_bytes: int | None = None,
    max_chunk_bytes: int = 8_388_608,
    prefer_physical_cores: bool = False,
    use_cooperative_leases: bool | None = None,
    mem_info_override: Mapping[str, Any] | None = None,
    low_ram_ceiling_bytes: int | None = None,
    ultra_low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
    path: str | os.PathLike[str] | None = None,
) -> IoBudgetPlan:
    """Compute a cooperative memory, thread, wavefront, and batch-size plan for GRIB I/O."""
    fn = _require_rs_attr("plan_io_budget")
    (
        eff_workers,
        eff_threads,
        eff_shared,
        eff_private,
        eff_max_mem,
        eff_low_ram,
        eff_ultra_low_ram,
        eff_max_wf,
    ) = _apply_active_budget_to_io_args(
        num_workers=num_workers,
        max_threads=max_threads,
        shared_mmap_bytes=shared_mmap_bytes,
        extra_private_bytes=extra_private_bytes,
        explicit_max_mem_bytes=explicit_max_mem_bytes,
        low_ram_ceiling_bytes=low_ram_ceiling_bytes,
        ultra_low_ram_ceiling_bytes=ultra_low_ram_ceiling_bytes,
        max_wavefront_bytes=max_wavefront_bytes,
    )
    override_dict = dict(mem_info_override) if mem_info_override is not None else None
    extra_kwargs: dict[str, Any] = {}
    if eff_low_ram is not None:
        extra_kwargs["low_ram_ceiling_bytes"] = int(eff_low_ram)
    if eff_ultra_low_ram is not None:
        extra_kwargs["ultra_low_ram_ceiling_bytes"] = int(eff_ultra_low_ram)
    if eff_max_wf is not None:
        extra_kwargs["max_wavefront_bytes"] = int(eff_max_wf)
    if path is not None:
        extra_kwargs["path"] = os.fspath(path)
    return fn(
        message_count,
        points_per_message,
        itemsize,
        compressed_bytes_per_message,
        num_workers=eff_workers,
        max_threads=eff_threads,
        shared_mmap_bytes=eff_shared,
        extra_private_bytes=eff_private,
        explicit_max_mem_bytes=eff_max_mem,
        max_chunk_bytes=max_chunk_bytes,
        prefer_physical_cores=prefer_physical_cores,
        use_cooperative_leases=use_cooperative_leases,
        mem_info_override=override_dict,
        **extra_kwargs,
    )


def plan_worker_pool(
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int = 0,
    per_task_bytes: int = 0,
    min_worker_budget_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    shared_mmap_bytes: int = 0,
    explicit_max_mem_bytes: int | None = None,
    prefer_physical_cores: bool = False,
    use_cooperative_leases: bool | None = None,
    mem_info_override: Mapping[str, Any] | None = None,
    low_ram_ceiling_bytes: int | None = None,
) -> WorkerPoolPlan:
    """Plan worker-pool concurrency and per-worker memory budgets."""
    fn = _require_rs_attr("plan_worker_pool")
    active = current_resource_budget()
    if active is not None:
        if explicit_max_mem_bytes is None and active.get("max_mem_bytes") is not None:
            explicit_max_mem_bytes = int(active["max_mem_bytes"])
        if max_workers is None and active.get("num_workers") is not None:
            max_workers = int(active["num_workers"])
        if threads_per_worker is None and active.get("max_threads") is not None:
            threads_per_worker = int(active["max_threads"])
        if shared_mmap_bytes == 0 and active.get("shared_mmap_bytes"):
            shared_mmap_bytes = int(active["shared_mmap_bytes"])
        if extra_private_bytes == 0 and active.get("extra_private_bytes"):
            extra_private_bytes = int(active["extra_private_bytes"])
        if low_ram_ceiling_bytes is None and active.get("low_ram_ceiling_bytes") is not None:
            low_ram_ceiling_bytes = int(active["low_ram_ceiling_bytes"])
    override_dict = dict(mem_info_override) if mem_info_override is not None else None
    extra_kwargs: dict[str, Any] = {}
    if low_ram_ceiling_bytes is not None:
        extra_kwargs["low_ram_ceiling_bytes"] = int(low_ram_ceiling_bytes)
    return fn(
        task_count,
        per_worker_base_bytes,
        extra_private_bytes,
        per_task_bytes,
        min_worker_budget_bytes,
        max_workers,
        threads_per_worker,
        shared_mmap_bytes,
        explicit_max_mem_bytes,
        prefer_physical_cores,
        use_cooperative_leases,
        override_dict,
        **extra_kwargs,
    )


def adjust_io_wavefront(
    current_wave_rows: int,
    current_wavefront_bytes: int,
    per_message_bytes: int,
    baseline_rss_bytes: int,
    current_rss_bytes: int,
    available_bytes: int,
    budget_bytes: int,
    estimated_working_set_bytes: int,
    *,
    allow_coalesce: bool = True,
    max_wave_rows: int | None = None,
    num_workers: int | None = None,
    shared_mmap_bytes: int = 0,
    extra_private_bytes: int = 0,
    max_wavefront_bytes: int | None = None,
) -> dict[str, Any]:
    """Adapt an active I/O wavefront based on observed RSS growth and remaining headroom."""
    fn = _require_rs_attr("adjust_io_wavefront")
    active = current_resource_budget()
    if active is not None:
        if num_workers is None and active.get("num_workers") is not None:
            num_workers = int(active["num_workers"])
        if shared_mmap_bytes == 0 and active.get("shared_mmap_bytes"):
            shared_mmap_bytes = int(active["shared_mmap_bytes"])
        if extra_private_bytes == 0 and active.get("extra_private_bytes"):
            extra_private_bytes = int(active["extra_private_bytes"])
        if max_wavefront_bytes is None and active.get("max_wavefront_bytes") is not None:
            max_wavefront_bytes = int(active["max_wavefront_bytes"])
    extra_kwargs: dict[str, Any] = {}
    if max_wavefront_bytes is not None:
        extra_kwargs["max_wavefront_bytes"] = int(max_wavefront_bytes)
    return dict(
        fn(
            current_wave_rows,
            current_wavefront_bytes,
            per_message_bytes,
            baseline_rss_bytes,
            current_rss_bytes,
            available_bytes,
            budget_bytes,
            estimated_working_set_bytes,
            allow_coalesce=allow_coalesce,
            max_wave_rows=max_wave_rows,
            num_workers=num_workers,
            shared_mmap_bytes=shared_mmap_bytes,
            extra_private_bytes=extra_private_bytes,
            **extra_kwargs,
        )
    )


def acquire_host_lease(
    bytes_reserved: int,
    label: str = "gribx",
    lease_dir: str | os.PathLike[str] | None = None,
) -> HostLease:
    """Acquire a cooperative OS-backed host memory lease."""
    fn = _require_rs_attr("acquire_host_lease")
    dir_arg = os.fspath(lease_dir) if lease_dir is not None else None
    return fn(bytes_reserved, label=label, lease_dir=dir_arg)


def active_host_leased_bytes(
    lease_dir: str | os.PathLike[str] | None = None,
) -> int:
    """Return total bytes currently reserved by live cooperative host leases."""
    fn = _require_rs_attr("active_host_leased_bytes")
    dir_arg = os.fspath(lease_dir) if lease_dir is not None else None
    return int(fn(lease_dir=dir_arg))


_PLAN_ATTRS = (
    "max_mem_bytes",
    "budget_bytes",
    "per_worker_budget_bytes",
    "estimated_total_rss_bytes",
    "num_workers",
    "max_threads",
    "rayon_threads_per_worker",
    "threads_per_worker",
    "wavefront_bytes",
    "shared_mmap_bytes",
    "extra_private_bytes",
    "low_ram_ceiling_bytes",
    "max_wavefront_bytes",
    "ultra_low_ram_clamped",
    "total_bytes",
    "available_bytes",
)


def _coerce_budget_mapping(budget: Any) -> Mapping[str, Any] | None:
    if budget is None:
        return None
    if isinstance(budget, Mapping):
        return budget
    extracted: dict[str, Any] = {}
    found = False
    for attr in _PLAN_ATTRS:
        if hasattr(budget, attr):
            found = True
            extracted[attr] = getattr(budget, attr)
    if not found:
        raise TypeError(f"budget must be a Mapping, plan object, or None, got {type(budget).__name__}")
    return extracted


def _resolve_budget_fields(
    budget: Any,
    *,
    max_mem_bytes: int | None,
    num_workers: int | None,
    max_threads: int | None,
    wavefront_bytes: int | None,
    shared_mmap_bytes: int | None,
    extra_private_bytes: int | None,
    low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
) -> dict[str, Any]:
    budget_map = _coerce_budget_mapping(budget)
    parent = current_resource_budget() if budget_map is None else None
    src: Mapping[str, Any] = budget_map if budget_map is not None else (parent or {})

    raw_workers = num_workers
    if raw_workers is None and src.get("num_workers") is not None:
        raw_workers = int(src["num_workers"])

    raw_threads = max_threads
    if raw_threads is None:
        if src.get("max_threads") is not None:
            raw_threads = int(src["max_threads"])
        elif src.get("rayon_threads_per_worker") is not None:
            raw_threads = int(src["rayon_threads_per_worker"])
        elif src.get("threads_per_worker") is not None:
            raw_threads = int(src["threads_per_worker"])

    raw_wavefront = wavefront_bytes
    if raw_wavefront is None and src.get("wavefront_bytes") is not None:
        raw_wavefront = int(src["wavefront_bytes"])

    raw_shared = shared_mmap_bytes
    if raw_shared is None:
        raw_shared = int(src["shared_mmap_bytes"]) if src.get("shared_mmap_bytes") is not None else 0

    raw_private = extra_private_bytes
    if raw_private is None:
        raw_private = int(src["extra_private_bytes"]) if src.get("extra_private_bytes") is not None else 0

    # Resolve host-total max_mem_bytes without double-dividing per-worker budgets by num_workers.
    raw_mem = max_mem_bytes
    per_worker_budget: int | None = None
    if raw_mem is None:
        if src.get("per_worker_budget_bytes") is not None:
            per_worker_budget = int(src["per_worker_budget_bytes"])
        elif src.get("budget_bytes") is not None:
            per_worker_budget = int(src["budget_bytes"])

        if src.get("max_mem_bytes") is not None:
            raw_mem = int(src["max_mem_bytes"])
        elif src.get("estimated_total_rss_bytes") is not None:
            raw_mem = int(src["estimated_total_rss_bytes"])
        elif per_worker_budget is not None:
            eff_w = max(1, int(raw_workers)) if raw_workers is not None else 1
            eff_priv = max(0, int(raw_private)) if raw_private is not None else 0
            eff_shared = max(0, int(raw_shared)) if raw_shared is not None else 0
            raw_mem = (per_worker_budget + eff_priv) * eff_w + eff_shared

    raw_low_ram = low_ram_ceiling_bytes
    if raw_low_ram is None and src.get("low_ram_ceiling_bytes") is not None:
        raw_low_ram = int(src["low_ram_ceiling_bytes"])

    raw_max_wf = max_wavefront_bytes
    if raw_max_wf is None and src.get("max_wavefront_bytes") is not None:
        raw_max_wf = int(src["max_wavefront_bytes"])

    resolved: dict[str, Any] = {
        "max_mem_bytes": _opt_int(raw_mem, name="max_mem_bytes", min_value=1),
        "num_workers": _opt_int(raw_workers, name="num_workers", min_value=1),
        "max_threads": _opt_int(raw_threads, name="max_threads", min_value=1),
        "wavefront_bytes": _opt_int(raw_wavefront, name="wavefront_bytes", min_value=1),
        "shared_mmap_bytes": _opt_int(raw_shared, name="shared_mmap_bytes", min_value=0) or 0,
        "extra_private_bytes": _opt_int(raw_private, name="extra_private_bytes", min_value=0) or 0,
        "low_ram_ceiling_bytes": _opt_int(raw_low_ram, name="low_ram_ceiling_bytes", min_value=0),
        "max_wavefront_bytes": _opt_int(raw_max_wf, name="max_wavefront_bytes", min_value=0),
    }
    if (
        per_worker_budget is not None
        and max_mem_bytes is None
        and (num_workers is None or num_workers == src.get("num_workers"))
    ):
        resolved["per_worker_budget_bytes"] = _opt_int(
            per_worker_budget, name="per_worker_budget_bytes", min_value=1
        )
    return resolved


class _ResourceBudgetContext(AbstractContextManager[dict[str, Any]], ContextDecorator):
    """Sync, async, and decorator context manager for scoped resource budgets."""

    def __init__(
        self,
        budget: Any = None,
        *,
        max_mem_bytes: int | None = None,
        num_workers: int | None = None,
        max_threads: int | None = None,
        wavefront_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        low_ram_ceiling_bytes: int | None = None,
        max_wavefront_bytes: int | None = None,
        lease_bytes: int | None = None,
        lease_label: str = "gribx",
        lease_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self._budget = budget
        self._max_mem_bytes = max_mem_bytes
        self._num_workers = num_workers
        self._max_threads = max_threads
        self._wavefront_bytes = wavefront_bytes
        self._shared_mmap_bytes = shared_mmap_bytes
        self._extra_private_bytes = extra_private_bytes
        self._low_ram_ceiling_bytes = low_ram_ceiling_bytes
        self._max_wavefront_bytes = max_wavefront_bytes
        self._lease_bytes = _opt_int(lease_bytes, name="lease_bytes", min_value=0)
        self._lease_label = lease_label
        self._lease_dir = lease_dir
        self._tls = threading.local()
        self._async_lock = threading.Lock()
        self._async_stacks: dict[
            int, list[tuple[HostLease | None, contextvars.Token[dict[str, Any] | None], bool]]
        ] = {}

    def _recreate_cm(self) -> _ResourceBudgetContext:
        return _ResourceBudgetContext(
            budget=self._budget,
            max_mem_bytes=self._max_mem_bytes,
            num_workers=self._num_workers,
            max_threads=self._max_threads,
            wavefront_bytes=self._wavefront_bytes,
            shared_mmap_bytes=self._shared_mmap_bytes,
            extra_private_bytes=self._extra_private_bytes,
            low_ram_ceiling_bytes=self._low_ram_ceiling_bytes,
            max_wavefront_bytes=self._max_wavefront_bytes,
            lease_bytes=self._lease_bytes,
            lease_label=self._lease_label,
            lease_dir=self._lease_dir,
        )

    def _get_sync_stack(
        self,
    ) -> list[
        tuple[
            HostLease | None,
            contextvars.Token[dict[str, Any] | None],
            int | None,
            int | None,
            bool,
        ]
    ]:
        stack = getattr(self._tls, "stack", None)
        if stack is None:
            stack = []
            self._tls.stack = stack
        return stack

    @staticmethod
    def _async_task_key() -> int:
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        return id(task) if task is not None else threading.get_ident()

    def _resolve_and_lease(self) -> tuple[dict[str, Any], HostLease | None]:
        resolved = _resolve_budget_fields(
            self._budget,
            max_mem_bytes=self._max_mem_bytes,
            num_workers=self._num_workers,
            max_threads=self._max_threads,
            wavefront_bytes=self._wavefront_bytes,
            shared_mmap_bytes=self._shared_mmap_bytes,
            extra_private_bytes=self._extra_private_bytes,
            low_ram_ceiling_bytes=self._low_ram_ceiling_bytes,
            max_wavefront_bytes=self._max_wavefront_bytes,
        )
        lease: HostLease | None = None
        if self._lease_bytes is not None and self._lease_bytes > 0:
            lease = acquire_host_lease(
                self._lease_bytes,
                label=self._lease_label,
                lease_dir=self._lease_dir,
            )
        return resolved, lease

    def __enter__(self) -> dict[str, Any]:
        resolved, lease = self._resolve_and_lease()
        py_token = _PY_BUDGET_VAR.set(resolved)
        rs_token: int | None = None
        enter_tid: int | None = None
        py_depth_inc = False
        try:
            rs_inc = _get_rs_attr("_inc_py_budget_depth")
            if rs_inc is not None:
                rs_inc()
                py_depth_inc = True
            rs_push = _get_rs_attr("_push_resource_budget")
            if rs_push is not None:
                push_kwargs: dict[str, Any] = {
                    "max_mem_bytes": resolved["max_mem_bytes"],
                    "num_workers": resolved["num_workers"],
                    "max_threads": resolved["max_threads"],
                    "wavefront_bytes": resolved["wavefront_bytes"],
                    "shared_mmap_bytes": resolved["shared_mmap_bytes"],
                    "extra_private_bytes": resolved["extra_private_bytes"],
                }
                if resolved["low_ram_ceiling_bytes"] is not None:
                    push_kwargs["low_ram_ceiling_bytes"] = resolved["low_ram_ceiling_bytes"]
                if resolved["max_wavefront_bytes"] is not None:
                    push_kwargs["max_wavefront_bytes"] = resolved["max_wavefront_bytes"]
                rs_token = int(rs_push(**push_kwargs))
                enter_tid = threading.get_ident()
                _inc_thread_owned_depth()
        except BaseException:
            if py_depth_inc:
                rs_dec = _get_rs_attr("_dec_py_budget_depth")
                if rs_dec is not None:
                    rs_dec()
            _PY_BUDGET_VAR.reset(py_token)
            if lease is not None:
                lease.release()
            raise

        self._get_sync_stack().append((lease, py_token, rs_token, enter_tid, py_depth_inc))
        return dict(resolved)

    def __exit__(
        self,
        exc_type: Any = None,
        exc_val: Any = None,
        exc_tb: Any = None,
    ) -> Literal[False]:
        _ = (exc_type, exc_val, exc_tb)
        stack = self._get_sync_stack()
        if not stack:
            return False
        lease, py_token, rs_token, enter_tid, py_depth_inc = stack.pop()
        try:
            if rs_token is not None:
                if enter_tid == threading.get_ident():
                    _dec_thread_owned_depth()
                rs_pop = _get_rs_attr("_pop_resource_budget")
                if rs_pop is not None:
                    rs_pop(rs_token)
        finally:
            try:
                if py_depth_inc:
                    rs_dec = _get_rs_attr("_dec_py_budget_depth")
                    if rs_dec is not None:
                        rs_dec()
                _PY_BUDGET_VAR.reset(py_token)
            finally:
                if lease is not None:
                    lease.release()
        return False

    async def __aenter__(self) -> dict[str, Any]:
        # AsyncIO tasks share one OS thread across awaits: store only in contextvars,
        # never pin Rust's thread-local SCOPED_BUDGET_STACK across await boundaries.
        resolved, lease = self._resolve_and_lease()
        py_token = _PY_BUDGET_VAR.set(resolved)
        py_depth_inc = False
        try:
            rs_inc = _get_rs_attr("_inc_py_budget_depth")
            if rs_inc is not None:
                rs_inc()
                py_depth_inc = True
        except BaseException:
            _PY_BUDGET_VAR.reset(py_token)
            if lease is not None:
                lease.release()
            raise

        key = self._async_task_key()
        with self._async_lock:
            self._async_stacks.setdefault(key, []).append((lease, py_token, py_depth_inc))
        return dict(resolved)

    async def __aexit__(
        self,
        exc_type: Any = None,
        exc_val: Any = None,
        exc_tb: Any = None,
    ) -> Literal[False]:
        _ = (exc_type, exc_val, exc_tb)
        key = self._async_task_key()
        entry: tuple[HostLease | None, contextvars.Token[dict[str, Any] | None], bool] | None = None
        with self._async_lock:
            stack = self._async_stacks.get(key)
            if stack:
                entry = stack.pop()
                if not stack:
                    del self._async_stacks[key]
        if entry is None:
            return False
        lease, py_token, py_depth_inc = entry
        try:
            if py_depth_inc:
                rs_dec = _get_rs_attr("_dec_py_budget_depth")
                if rs_dec is not None:
                    rs_dec()
            _PY_BUDGET_VAR.reset(py_token)
        finally:
            if lease is not None:
                lease.release()
        return False


def resource_budget(
    budget: Any = None,
    *,
    max_mem_bytes: int | None = None,
    num_workers: int | None = None,
    max_threads: int | None = None,
    wavefront_bytes: int | None = None,
    shared_mmap_bytes: int | None = None,
    extra_private_bytes: int | None = None,
    low_ram_ceiling_bytes: int | None = None,
    max_wavefront_bytes: int | None = None,
    lease_bytes: int | None = None,
    lease_label: str = "gribx",
    lease_dir: str | os.PathLike[str] | None = None,
) -> _ResourceBudgetContext:
    """Scope a resource budget (and optional HostLease) across Rust and Python async contexts."""
    return _ResourceBudgetContext(
        budget=budget,
        max_mem_bytes=max_mem_bytes,
        num_workers=num_workers,
        max_threads=max_threads,
        wavefront_bytes=wavefront_bytes,
        shared_mmap_bytes=shared_mmap_bytes,
        extra_private_bytes=extra_private_bytes,
        low_ram_ceiling_bytes=low_ram_ceiling_bytes,
        max_wavefront_bytes=max_wavefront_bytes,
        lease_bytes=lease_bytes,
        lease_label=lease_label,
        lease_dir=lease_dir,
    )


_U64_MAX = (1 << 64) - 1
_MEMORY_UNIT_FACTORS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


def _parse_env_size_bytes(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    split_idx = len(s)
    for idx, ch in enumerate(s):
        if not (ch.isascii() and ch.isdigit()) and ch != ".":
            split_idx = idx
            break
    num_str = s[:split_idx]
    unit = s[split_idx:].strip().lower()
    if not num_str:
        return None
    mult = _MEMORY_UNIT_FACTORS.get(unit)
    if mult is None:
        return None
    if "." not in num_str and num_str.isascii() and num_str.isdigit():
        int_val = int(num_str)
        if int_val == 0:
            return None
        return min(_U64_MAX, int_val * mult)
    try:
        float_val = float(num_str)
    except ValueError:
        return None
    if not math.isfinite(float_val) or float_val <= 0.0:
        return None
    bytes_f = math.floor(float_val * float(mult))
    if not math.isfinite(bytes_f) or bytes_f < 1.0:
        return None
    return min(_U64_MAX, int(bytes_f))


def _resolve_ultra_low_ram_ceiling_bytes(explicit: int | None) -> int:
    if explicit is not None:
        return max(0, int(explicit))
    for env_key in (
        "GRIBX_ULTRA_LOW_RAM_CEILING_BYTES",
        "SKYBORN_ULTRA_LOW_RAM_CEILING_BYTES",
        "FULLPOS_ULTRA_LOW_RAM_CEILING_BYTES",
    ):
        raw_env = os.environ.get(env_key)
        if raw_env is not None and raw_env.strip() == "0":
            return 0
        parsed = _parse_env_size_bytes(raw_env)
        if parsed is not None:
            return parsed
    return _DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES


def _is_ultra_low_ram_clamped(
    *,
    src: Mapping[str, Any] | None,
    ultra_low_ram_ceiling_bytes: int | None,
) -> bool:
    eff_ceiling = _resolve_ultra_low_ram_ceiling_bytes(ultra_low_ram_ceiling_bytes)
    if eff_ceiling == 0:
        return False
    if src is not None:
        if "ultra_low_ram_clamped" in src and ultra_low_ram_ceiling_bytes is None:
            return bool(src["ultra_low_ram_clamped"])
        if src.get("total_bytes") is not None or src.get("available_bytes") is not None:
            tot = int(src["total_bytes"]) if src.get("total_bytes") is not None else eff_ceiling + 1
            avail = int(src["available_bytes"]) if src.get("available_bytes") is not None else eff_ceiling + 1
            return tot <= eff_ceiling or avail <= (eff_ceiling // 2)
    return False


def _resolve_per_worker_chunk_budget(
    *,
    total_messages: int,
    geo_points: int,
    itemsize: int,
    budget: Mapping[str, Any] | None,
    max_mem_bytes: int | None,
    num_workers: int | None,
    ultra_low_ram_ceiling_bytes: int | None = None,
) -> tuple[int, bool]:
    active = current_resource_budget() if budget is None else None
    src: Mapping[str, Any] | None = budget if budget is not None else active

    ultra_clamped = _is_ultra_low_ram_clamped(
        src=src,
        ultra_low_ram_ceiling_bytes=ultra_low_ram_ceiling_bytes,
    )

    eff_workers = _opt_int(num_workers, name="num_workers", min_value=1)
    if eff_workers is None and src is not None and src.get("num_workers") is not None:
        eff_workers = max(1, int(src["num_workers"]))

    explicit_total = _opt_int(max_mem_bytes, name="max_mem_bytes", min_value=1)
    wavefront_cap: int | None = None
    per_worker_budget: int | None = None

    if src is not None:
        if src.get("wavefront_bytes") is not None:
            wavefront_cap = max(1, int(src["wavefront_bytes"]))
        if explicit_total is None:
            pw_raw = src.get("per_worker_budget_bytes")
            if pw_raw is None:
                pw_raw = src.get("budget_bytes")
            if pw_raw is not None:
                src_pw = max(1, int(pw_raw))
                src_workers = src.get("num_workers")
                if num_workers is None or (src_workers is not None and int(src_workers) == eff_workers):
                    per_worker_budget = src_pw
                elif src.get("max_mem_bytes") is not None:
                    explicit_total = max(1, int(src["max_mem_bytes"]))
                elif src_workers is not None:
                    explicit_total = max(1, src_pw * max(1, int(src_workers)))
                else:
                    per_worker_budget = src_pw
            elif src.get("max_mem_bytes") is not None:
                explicit_total = max(1, int(src["max_mem_bytes"]))

    if per_worker_budget is not None:
        cap = per_worker_budget
        if wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap), ultra_clamped

    if explicit_total is not None:
        workers = eff_workers if eff_workers is not None else 1
        cap = max(1, explicit_total // workers)
        if wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap), ultra_clamped

    if _get_rs_attr("plan_io_budget") is not None:
        plan = plan_io_budget(
            message_count=max(1, total_messages),
            points_per_message=max(0, geo_points),
            itemsize=itemsize,
            num_workers=eff_workers,
            ultra_low_ram_ceiling_bytes=ultra_low_ram_ceiling_bytes,
        )
        if bool(plan.get("ultra_low_ram_clamped", False)):
            ultra_clamped = True
        cap = int(
            plan.get("wavefront_bytes")
            or plan.get("per_worker_budget_bytes")
            or _DEFAULT_WAVEFRONT_FALLBACK_BYTES
        )
        if plan.get("per_worker_budget_bytes") is not None:
            cap = min(cap, max(1, int(plan["per_worker_budget_bytes"])))
        if wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap), ultra_clamped

    if not ultra_clamped and _get_rs_attr("probe_system_memory") is not None:
        eff_ceiling = _resolve_ultra_low_ram_ceiling_bytes(ultra_low_ram_ceiling_bytes)
        if eff_ceiling > 0:
            mem = probe_system_memory()
            if int(mem["total_bytes"]) <= eff_ceiling or int(mem["available_bytes"]) <= (eff_ceiling // 2):
                ultra_clamped = True

    return (wavefront_cap if wavefront_cap is not None else _DEFAULT_WAVEFRONT_FALLBACK_BYTES), ultra_clamped


def plan_dataset_chunks(
    dims: Sequence[Hashable],
    shape: tuple[int, ...],
    geo_ndim: int,
    itemsize: int = 4,
    *,
    budget: Any = None,
    max_mem_bytes: int | None = None,
    num_workers: int | None = None,
    ultra_low_ram_ceiling_bytes: int | None = None,
) -> dict[Hashable, int]:
    """Plan GRIB-message-aligned Dask chunks without splitting horizontal dimensions."""
    if len(dims) != len(shape):
        raise ValueError(f"dims {dims!r} and shape {shape!r} must have the same length")
    if itemsize < 1:
        raise ValueError(f"itemsize must be >= 1, got {itemsize}")
    budget_map = _coerce_budget_mapping(budget)
    ultra_ceiling_arg = _opt_int(
        ultra_low_ram_ceiling_bytes,
        name="ultra_low_ram_ceiling_bytes",
        min_value=0,
    )

    n_geo = max(0, int(geo_ndim))
    n_lead = max(0, len(dims) - n_geo)

    if any(int(s) == 0 for s in shape):
        return {dim: int(size) for dim, size in zip(dims, shape)}

    geo_points = math.prod(int(s) for s in shape[n_lead:]) if n_geo > 0 else 1
    total_messages = math.prod(int(s) for s in shape[:n_lead]) if n_lead > 0 else 1
    msg_bytes = max(1, geo_points * int(itemsize))

    eff_budget_bytes, ultra_clamped = _resolve_per_worker_chunk_budget(
        total_messages=total_messages,
        geo_points=geo_points,
        itemsize=int(itemsize),
        budget=budget_map,
        max_mem_bytes=max_mem_bytes,
        num_workers=num_workers,
        ultra_low_ram_ceiling_bytes=ultra_ceiling_arg,
    )

    if ultra_clamped:
        return {dim: (1 if i < n_lead else int(size)) for i, (dim, size) in enumerate(zip(dims, shape))}

    max_msgs_per_chunk = max(1, eff_budget_bytes // msg_bytes)

    chunks: dict[Hashable, int] = {}
    remaining = max_msgs_per_chunk
    lead_chunks: list[int] = [1] * n_lead
    # Coalesce innermost leading dims first (fastest-varying GRIB axes).
    for idx in range(n_lead - 1, -1, -1):
        dim_size = max(1, int(shape[idx]))
        if remaining <= 1:
            lead_chunks[idx] = 1
        elif dim_size <= remaining:
            lead_chunks[idx] = dim_size
            remaining = max(1, remaining // dim_size)
        else:
            lead_chunks[idx] = remaining
            remaining = 1

    for i, (dim, size) in enumerate(zip(dims, shape)):
        chunks[dim] = lead_chunks[i] if i < n_lead else int(size)
    return chunks


__all__ = [
    "HostLease",
    "IoBudgetPlan",
    "StorageMediumInfo",
    "SystemMemoryInfo",
    "WorkerPoolPlan",
    "acquire_host_lease",
    "active_host_leased_bytes",
    "adjust_io_wavefront",
    "current_resource_budget",
    "plan_dataset_chunks",
    "plan_io_budget",
    "plan_worker_pool",
    "probe_storage_medium",
    "probe_system_memory",
    "resource_budget",
]
