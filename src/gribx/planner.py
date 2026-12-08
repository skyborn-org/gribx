"""Cooperative system memory probing, resource budgeting, and GRIB-aligned chunk planning."""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ContextDecorator
import contextvars
import math
import os
import sys
import threading
from typing import Any, Literal

sys.dont_write_bytecode = True

_DEFAULT_WAVEFRONT_FALLBACK_BYTES = 64 * 1024 * 1024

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
        raise RuntimeError(
            f"gribx._gribx_rs.{name} is unavailable; rebuild the Rust extension module"
        )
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
            exc_type: Any = None,
            exc_val: Any = None,
            exc_tb: Any = None,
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


def probe_system_memory() -> dict[str, Any]:
    """Probe physical/cgroup/scheduler memory limits, RSS, and CPU/NUMA topology."""
    fn = _require_rs_attr("probe_system_memory")
    return dict(fn())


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
) -> tuple[int | None, int | None, int, int, int | None]:
    active = current_resource_budget()
    if active is None:
        return (
            num_workers,
            max_threads,
            shared_mmap_bytes,
            extra_private_bytes,
            explicit_max_mem_bytes,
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
    return (
        num_workers,
        max_threads,
        shared_mmap_bytes,
        extra_private_bytes,
        explicit_max_mem_bytes,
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
) -> dict[str, Any]:
    """Compute a cooperative memory, thread, wavefront, and batch-size plan for GRIB I/O."""
    fn = _require_rs_attr("plan_io_budget")
    (
        eff_workers,
        eff_threads,
        eff_shared,
        eff_private,
        eff_max_mem,
    ) = _apply_active_budget_to_io_args(
        num_workers=num_workers,
        max_threads=max_threads,
        shared_mmap_bytes=shared_mmap_bytes,
        extra_private_bytes=extra_private_bytes,
        explicit_max_mem_bytes=explicit_max_mem_bytes,
    )
    override_dict = dict(mem_info_override) if mem_info_override is not None else None
    return dict(
        fn(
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
        )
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
) -> dict[str, Any]:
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
    override_dict = dict(mem_info_override) if mem_info_override is not None else None
    return dict(
        fn(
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
        )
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


def _resolve_budget_fields(
    budget: Mapping[str, Any] | None,
    *,
    max_mem_bytes: int | None,
    num_workers: int | None,
    max_threads: int | None,
    wavefront_bytes: int | None,
    shared_mmap_bytes: int | None,
    extra_private_bytes: int | None,
) -> dict[str, Any]:
    if budget is not None and not isinstance(budget, Mapping):
        raise TypeError(f"budget must be a Mapping or None, got {type(budget).__name__}")

    parent = current_resource_budget() if budget is None else None
    src: Mapping[str, Any] = budget if budget is not None else (parent or {})

    # Extract standard keys from gribx or duck-typed FullPos plan mappings.
    raw_mem = max_mem_bytes
    per_worker_budget: int | None = None
    if raw_mem is None:
        for key in ("max_mem_bytes", "budget_bytes", "per_worker_budget_bytes"):
            if src.get(key) is not None:
                raw_mem = int(src[key])
                break
        if src.get("per_worker_budget_bytes") is not None:
            per_worker_budget = int(src["per_worker_budget_bytes"])
    elif parent is not None and parent.get("per_worker_budget_bytes") is not None:
        per_worker_budget = None

    raw_workers = num_workers
    if raw_workers is None and src.get("num_workers") is not None:
        raw_workers = int(src["num_workers"])

    raw_threads = max_threads
    if raw_threads is None:
        if src.get("max_threads") is not None:
            raw_threads = int(src["max_threads"])
        elif src.get("rayon_threads_per_worker") is not None:
            raw_threads = int(src["rayon_threads_per_worker"])

    raw_wavefront = wavefront_bytes
    if raw_wavefront is None and src.get("wavefront_bytes") is not None:
        raw_wavefront = int(src["wavefront_bytes"])

    raw_shared = shared_mmap_bytes
    if raw_shared is None:
        raw_shared = int(src["shared_mmap_bytes"]) if src.get("shared_mmap_bytes") is not None else 0

    raw_private = extra_private_bytes
    if raw_private is None:
        raw_private = int(src["extra_private_bytes"]) if src.get("extra_private_bytes") is not None else 0

    resolved: dict[str, Any] = {
        "max_mem_bytes": _opt_int(raw_mem, name="max_mem_bytes", min_value=1),
        "num_workers": _opt_int(raw_workers, name="num_workers", min_value=1),
        "max_threads": _opt_int(raw_threads, name="max_threads", min_value=1),
        "wavefront_bytes": _opt_int(raw_wavefront, name="wavefront_bytes", min_value=1),
        "shared_mmap_bytes": _opt_int(raw_shared, name="shared_mmap_bytes", min_value=0) or 0,
        "extra_private_bytes": _opt_int(raw_private, name="extra_private_bytes", min_value=0) or 0,
    }
    if per_worker_budget is not None and max_mem_bytes is None:
        resolved["per_worker_budget_bytes"] = _opt_int(
            per_worker_budget, name="per_worker_budget_bytes", min_value=1
        )
    return resolved


class _ResourceBudgetContext(AbstractContextManager[dict[str, Any]], ContextDecorator):
    """Sync, async, and decorator context manager for scoped resource budgets."""

    def __init__(
        self,
        budget: Mapping[str, Any] | None = None,
        *,
        max_mem_bytes: int | None = None,
        num_workers: int | None = None,
        max_threads: int | None = None,
        wavefront_bytes: int | None = None,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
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
        self._lease_bytes = _opt_int(lease_bytes, name="lease_bytes", min_value=0)
        self._lease_label = lease_label
        self._lease_dir = lease_dir
        self._stack: list[tuple[HostLease | None, contextvars.Token[dict[str, Any] | None], int | None, int | None]] = []

    def __enter__(self) -> dict[str, Any]:
        resolved = _resolve_budget_fields(
            self._budget,
            max_mem_bytes=self._max_mem_bytes,
            num_workers=self._num_workers,
            max_threads=self._max_threads,
            wavefront_bytes=self._wavefront_bytes,
            shared_mmap_bytes=self._shared_mmap_bytes,
            extra_private_bytes=self._extra_private_bytes,
        )
        lease: HostLease | None = None
        if self._lease_bytes is not None and self._lease_bytes > 0:
            lease = acquire_host_lease(
                self._lease_bytes,
                label=self._lease_label,
                lease_dir=self._lease_dir,
            )

        py_token = _PY_BUDGET_VAR.set(resolved)
        rs_token: int | None = None
        enter_tid: int | None = None
        try:
            rs_push = _get_rs_attr("_push_resource_budget")
            if rs_push is not None:
                rs_token = int(
                    rs_push(
                        max_mem_bytes=resolved["max_mem_bytes"],
                        num_workers=resolved["num_workers"],
                        max_threads=resolved["max_threads"],
                        wavefront_bytes=resolved["wavefront_bytes"],
                        shared_mmap_bytes=resolved["shared_mmap_bytes"],
                        extra_private_bytes=resolved["extra_private_bytes"],
                    )
                )
                enter_tid = threading.get_ident()
                _inc_thread_owned_depth()
        except BaseException:
            _PY_BUDGET_VAR.reset(py_token)
            if lease is not None:
                lease.release()
            raise

        self._stack.append((lease, py_token, rs_token, enter_tid))
        return dict(resolved)

    def __exit__(
        self,
        exc_type: Any = None,
        exc_val: Any = None,
        exc_tb: Any = None,
    ) -> Literal[False]:
        _ = (exc_type, exc_val, exc_tb)
        if not self._stack:
            return False
        lease, py_token, rs_token, enter_tid = self._stack.pop()
        try:
            if rs_token is not None:
                if enter_tid == threading.get_ident():
                    _dec_thread_owned_depth()
                rs_pop = _get_rs_attr("_pop_resource_budget")
                if rs_pop is not None:
                    rs_pop(rs_token)
        finally:
            try:
                _PY_BUDGET_VAR.reset(py_token)
            finally:
                if lease is not None:
                    lease.release()
        return False

    async def __aenter__(self) -> dict[str, Any]:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: Any = None,
        exc_val: Any = None,
        exc_tb: Any = None,
    ) -> Literal[False]:
        return self.__exit__(exc_type, exc_val, exc_tb)


def resource_budget(
    budget: Mapping[str, Any] | None = None,
    *,
    max_mem_bytes: int | None = None,
    num_workers: int | None = None,
    max_threads: int | None = None,
    wavefront_bytes: int | None = None,
    shared_mmap_bytes: int | None = None,
    extra_private_bytes: int | None = None,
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
        lease_bytes=lease_bytes,
        lease_label=lease_label,
        lease_dir=lease_dir,
    )


def _resolve_per_worker_chunk_budget(
    *,
    total_messages: int,
    geo_points: int,
    itemsize: int,
    budget: Mapping[str, Any] | None,
    max_mem_bytes: int | None,
    num_workers: int | None,
) -> int:
    active = current_resource_budget() if budget is None else None
    src: Mapping[str, Any] | None = budget if budget is not None else active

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
            if src.get("per_worker_budget_bytes") is not None and num_workers is None:
                per_worker_budget = max(1, int(src["per_worker_budget_bytes"]))
            elif src.get("budget_bytes") is not None:
                explicit_total = max(1, int(src["budget_bytes"]))
            elif src.get("max_mem_bytes") is not None:
                explicit_total = max(1, int(src["max_mem_bytes"]))

    if per_worker_budget is not None:
        cap = per_worker_budget
        if wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap)

    if explicit_total is not None:
        workers = eff_workers if eff_workers is not None else 1
        cap = max(1, explicit_total // workers)
        if budget is not None and wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap)

    if _get_rs_attr("plan_io_budget") is not None:
        plan = plan_io_budget(
            message_count=max(1, total_messages),
            points_per_message=max(0, geo_points),
            itemsize=itemsize,
            num_workers=eff_workers,
        )
        cap = int(plan.get("wavefront_bytes") or plan.get("per_worker_budget_bytes") or _DEFAULT_WAVEFRONT_FALLBACK_BYTES)
        if plan.get("per_worker_budget_bytes") is not None:
            cap = min(cap, max(1, int(plan["per_worker_budget_bytes"])))
        if wavefront_cap is not None:
            cap = min(cap, wavefront_cap)
        return max(1, cap)

    return wavefront_cap if wavefront_cap is not None else _DEFAULT_WAVEFRONT_FALLBACK_BYTES


def plan_dataset_chunks(
    dims: Sequence[Hashable],
    shape: tuple[int, ...],
    geo_ndim: int,
    itemsize: int = 4,
    *,
    budget: Mapping[str, Any] | None = None,
    max_mem_bytes: int | None = None,
    num_workers: int | None = None,
) -> dict[Hashable, int]:
    """Plan GRIB-message-aligned Dask chunks without splitting horizontal dimensions."""
    if len(dims) != len(shape):
        raise ValueError(f"dims {dims!r} and shape {shape!r} must have the same length")
    if itemsize < 1:
        raise ValueError(f"itemsize must be >= 1, got {itemsize}")
    if budget is not None and not isinstance(budget, Mapping):
        raise TypeError(f"budget must be a Mapping or None, got {type(budget).__name__}")

    n_geo = max(0, int(geo_ndim))
    n_lead = max(0, len(dims) - n_geo)

    if any(int(s) == 0 for s in shape):
        return {dim: int(size) for dim, size in zip(dims, shape)}

    geo_points = math.prod(int(s) for s in shape[n_lead:]) if n_geo > 0 else 1
    total_messages = math.prod(int(s) for s in shape[:n_lead]) if n_lead > 0 else 1
    msg_bytes = max(1, geo_points * int(itemsize))

    eff_budget_bytes = _resolve_per_worker_chunk_budget(
        total_messages=total_messages,
        geo_points=geo_points,
        itemsize=int(itemsize),
        budget=budget,
        max_mem_bytes=max_mem_bytes,
        num_workers=num_workers,
    )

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


def _iter_active_budget_check() -> Iterator[dict[str, Any] | None]:
    yield current_resource_budget()


__all__ = [
    "HostLease",
    "acquire_host_lease",
    "active_host_leased_bytes",
    "adjust_io_wavefront",
    "current_resource_budget",
    "plan_dataset_chunks",
    "plan_io_budget",
    "plan_worker_pool",
    "probe_system_memory",
    "resource_budget",
]
