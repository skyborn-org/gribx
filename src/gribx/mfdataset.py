"""Parallel multi-file GRIB dataset opener (``open_mfdataset``) preserving lazy GribJump slicing."""

from __future__ import annotations

import bisect
import contextvars
import glob
import io
import itertools
import math
import os
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import numpy as np
import xarray as xr
from xarray.backends.common import BackendArray

from . import _gribx_rs
from ._source import is_remote_source, is_remote_url, resolve_per_source_index_urls
from .hypercube import (
    GribxOnDiskArray,
    _handle_skipped_offsets,
    _resolve_grib_errors,
    defs_list_or_none,
    expand_item,
)
from .xarray_plugin import (
    _DECODE_PARAM_NAMES,
    GribxBackendArray,
    GribxBackendEntrypoint,
    GribxDataStore,
    _apply_memory_cache,
    _decode_store_to_dataset,
    _merge_open_kwargs,
    _prune_preferred_chunks,
    apply_preferred_chunks,
    compute_preferred_chunks,
)

_GEO_DIMS = frozenset({"latitude", "longitude", "y", "x", "values", "points"})
_MAX_REMOTE_OPEN_WORKERS = 8


def _is_identity_lazily_indexed(arr: xr.core.indexing.LazilyIndexedArray) -> bool:
    key = getattr(arr, "key", None)
    if not isinstance(key, xr.core.indexing.BasicIndexer):
        return False
    inner = arr.array
    if len(key.tuple) != len(inner.shape):
        return False
    return all(
        isinstance(k, slice) and k.indices(size) == (0, size, 1) for k, size in zip(key.tuple, inner.shape)
    )


def _unwrap_gribx_ondisk_array(data: Any) -> GribxOnDiskArray | None:
    cur = data
    for _ in range(6):
        if isinstance(cur, GribxOnDiskArray):
            return cur
        if isinstance(cur, GribxBackendArray):
            return cur.array
        if isinstance(cur, xr.core.indexing.MemoryCachedArray):
            cur = cur.array
            continue
        if isinstance(cur, xr.core.indexing.LazilyIndexedArray):
            if not _is_identity_lazily_indexed(cur):
                return None
            cur = cur.array
            continue
        return None
    return None


def _compute_output_shape(
    shape: tuple[int, ...],
    key: tuple[Any, ...],
) -> tuple[int, ...] | None:
    """Compute basic-indexer output shape without probing backing arrays."""
    if len(key) > len(shape):
        return None
    padded = key + (slice(None),) * (len(shape) - len(key))
    out: list[int] = []
    for k, size in zip(padded, shape):
        if isinstance(k, (int, np.integer)):
            idx = int(k)
            if idx < 0:
                idx += size
            if idx < 0 or idx >= size:
                raise IndexError(f"index {k} is out of bounds for axis with size {size}")
        elif isinstance(k, slice):
            out.append(len(range(*k.indices(size))))
        else:
            return None
    return tuple(out)


def _sub_slice_for_bucket(bucket: list[int], step: int) -> slice:
    """Coalesce a monotonic fixed-step per-file index bucket into one slice."""
    if len(bucket) == 1:
        i = bucket[0]
        return slice(i, i + 1, 1)
    start = bucket[0]
    stop = bucket[-1] + step
    if stop < 0:
        return slice(start, None, step)
    return slice(start, stop, step)


def _squeezed_header_shape(
    item: tuple[Any, ...],
    expanded: Sequence[Sequence[int]],
) -> tuple[int, ...]:
    return tuple(len(it) for k, it in zip(item, expanded) if not isinstance(k, (int, np.integer)))


def _is_thread_safe_remote_array(arr: Any) -> bool:
    """Return True when ``arr`` is backed by a thread-safe remote byte-range source."""
    source_spec = getattr(arr, "_source_spec", None)
    if not isinstance(source_spec, tuple) or not source_spec or source_spec[0] != "remote":
        return False
    idx = getattr(arr, "_index", None)
    if idx is None:
        # Unpickled remote GribxOnDiskArray lazily reopens HttpRangeSource or FsspecRangeSource.
        return isinstance(arr, GribxOnDiskArray)
    src = getattr(idx, "_source", None)
    if src is None:
        return False
    explicit = getattr(src, "thread_safe", None)
    if explicit is not None:
        return bool(explicit)
    from .remote import FsspecRangeSource, HttpRangeSource, ObstoreRangeSource

    if isinstance(src, (FsspecRangeSource, ObstoreRangeSource)):
        inner = getattr(src, "_target", getattr(src, "store", None))
        if getattr(inner, "thread_safe", None) is False:
            return False
        return True
    return isinstance(src, HttpRangeSource)


def _resolve_remote_slice_workers(task_count: int) -> int:
    workers = min(task_count, _MAX_REMOTE_OPEN_WORKERS)
    try:
        from .planner import current_resource_budget

        active = current_resource_budget()
    except (ImportError, AttributeError, RuntimeError):
        active = None
    if isinstance(active, Mapping) and active.get("num_workers") is not None:
        workers = min(workers, max(1, int(active["num_workers"])))
    return max(1, workers)


class GribxMultiFileArray(BackendArray):
    """Lazy multi-file array delegating slices across per-file ``GribxOnDiskArray``s (preserving GribJump)."""

    def __init__(
        self,
        arrays: Sequence[GribxOnDiskArray],
        concat_axis: int,
        *,
        new_axis: bool = False,
        parallel: bool = True,
    ) -> None:
        self.arrays = list(arrays)
        self.concat_axis = concat_axis
        self.new_axis = bool(new_axis)
        self.parallel = bool(parallel)
        self.dtype = np.result_type(*(arr.dtype for arr in self.arrays))
        if self.new_axis:
            if concat_axis != 0:
                raise ValueError("new_axis=True only supports concat_axis=0")
            self._offsets = list(range(len(self.arrays)))
            self.shape = (len(self.arrays),) + self.arrays[0].shape
        else:
            offsets: list[int] = []
            total = 0
            for arr in self.arrays:
                offsets.append(total)
                total += arr.shape[concat_axis]
            self._offsets = offsets
            base_shape = list(self.arrays[0].shape)
            base_shape[concat_axis] = total
            self.shape = tuple(base_shape)

    def __getstate__(
        self,
    ) -> tuple[list[GribxOnDiskArray], int, str, list[int], tuple[int, ...], bool, bool]:
        return (
            self.arrays,
            self.concat_axis,
            self.dtype.str,
            self._offsets,
            self.shape,
            self.new_axis,
            self.parallel,
        )

    def __setstate__(
        self,
        state: tuple[Any, ...],
    ) -> None:
        if len(state) == 5:
            arrays, concat_axis, dtype_str, offsets, shape = state
            new_axis = False
            parallel = True
        elif len(state) == 6:
            arrays, concat_axis, dtype_str, offsets, shape, new_axis = state
            parallel = True
        else:
            arrays, concat_axis, dtype_str, offsets, shape, new_axis, parallel = state
        self.arrays = arrays
        self.concat_axis = concat_axis
        self.dtype = np.dtype(dtype_str)
        self._offsets = offsets
        self.shape = shape
        self.new_axis = bool(new_axis)
        self.parallel = bool(parallel)

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._getitem,
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        out = self._getitem_impl(key)
        return out if out.dtype == self.dtype else out.astype(self.dtype, copy=False)

    def _validate_multi_file_context(
        self,
        used_file_indices: Iterable[int],
        geo_item: tuple[Any, ...],
    ) -> tuple[list[int], str, int, tuple[int, ...], bool] | None:
        if self.dtype == np.dtype("float64"):
            dtype_str = "float64"
        elif self.dtype == np.dtype("float32"):
            dtype_str = "float32"
        else:
            return None

        used_f_idxs: list[int] = []
        seen_files: set[int] = set()
        geo_ndim: int | None = None
        geo_shape: tuple[int, ...] | None = None
        has_eccodes_fallback = False

        for f_idx in used_file_indices:
            if f_idx in seen_files:
                continue
            seen_files.add(f_idx)
            arr = self.arrays[f_idx]
            if not isinstance(arr, GribxOnDiskArray):
                return None
            if getattr(arr, "_source_spec", (None,))[0] == "remote":
                return None
            if arr.dtype != self.dtype:
                return None
            if arr.geo_ndim not in (1, 2):
                return None
            arr_geo_shape = arr.shape[-arr.geo_ndim :]
            if geo_ndim is None:
                geo_ndim = arr.geo_ndim
                geo_shape = arr_geo_shape
            elif arr.geo_ndim != geo_ndim or arr_geo_shape != geo_shape:
                return None
            if arr.fallback == "eccodes":
                has_eccodes_fallback = True
            used_f_idxs.append(f_idx)

        if len(used_f_idxs) < 2 or geo_ndim is None or geo_shape is None:
            return None

        # Only route full-grid forward slices; strict geographic subsets use per-file GribJump.
        if len(geo_item) != geo_ndim:
            return None
        for k, sz in zip(geo_item, geo_shape):
            if not isinstance(k, slice) or k.indices(sz) != (0, sz, 1):
                return None

        return used_f_idxs, dtype_str, geo_ndim, geo_shape, has_eccodes_fallback

    def _open_multi_file_indexes(self, used_f_idxs: Sequence[int]) -> dict[int, Any] | None:
        file_indexes: dict[int, Any] = {}
        for f_idx in used_f_idxs:
            grib_idx = self.arrays[f_idx].index
            if not isinstance(grib_idx, _gribx_rs.GribIndex):
                return None
            file_indexes[f_idx] = grib_idx
        return file_indexes

    @staticmethod
    def _decode_multi_targets(
        targets: list[tuple[Any, int]],
        out_shape: tuple[int, ...],
        dtype_str: str,
        geo_ndim: int,
        has_eccodes_fallback: bool,
    ) -> np.ndarray | None:
        try:
            decoded = _gribx_rs.decode_batch_multi(
                targets,
                dtype=dtype_str,
                missing_value=float("nan"),
                apply_alternative_row_scan=(geo_ndim == 2),
            )
        except (_gribx_rs.UnsupportedPackingError, _gribx_rs.PrecisionLimitError):
            if has_eccodes_fallback:
                return None
            raise
        return np.asarray(decoded.reshape(out_shape))

    def _try_decode_multi_new_axis(
        self,
        indices: range,
        rest: tuple[Any, ...],
    ) -> np.ndarray | None:
        if len(indices) < 2:
            return None
        arr0 = self.arrays[indices[0]]
        if not isinstance(arr0, GribxOnDiskArray):
            return None
        geo_ndim = arr0.geo_ndim
        header_ndim = len(arr0.shape) - geo_ndim
        header_item = rest[:header_ndim]
        geo_item = rest[header_ndim:]

        ctx = self._validate_multi_file_context(indices, geo_item)
        if ctx is None:
            return None
        used_f_idxs, dtype_str, geo_ndim, geo_shape, has_eccodes_fallback = ctx

        header_lists = expand_item(header_item, arr0.shape[:header_ndim])
        squeezed_header_shape = _squeezed_header_shape(header_item, header_lists)
        out_shape = (len(indices),) + squeezed_header_shape + geo_shape
        if math.prod(len(it) for it in header_lists) == 0:
            return np.empty(out_shape, dtype=self.dtype)

        raw_targets: list[tuple[int, int]] = []
        if header_ndim == 0:
            for f_idx in indices:
                mids = self.arrays[f_idx].field_id_index.get(())
                if not mids:
                    return None
                raw_targets.append((f_idx, mids[0]))
        else:
            header_coords = list(itertools.product(*header_lists))
            for f_idx in indices:
                fidx_map = self.arrays[f_idx].field_id_index
                for h_coord in header_coords:
                    mids = fidx_map.get(h_coord)
                    if not mids:
                        return None
                    raw_targets.append((f_idx, mids[0]))

        file_indexes = self._open_multi_file_indexes(used_f_idxs)
        if file_indexes is None:
            return None
        targets = [(file_indexes[f_idx], mid) for f_idx, mid in raw_targets]
        return self._decode_multi_targets(targets, out_shape, dtype_str, geo_ndim, has_eccodes_fallback)

    def _try_decode_multi_concat(
        self,
        indices: range,
        prefix: tuple[Any, ...],
        suffix: tuple[Any, ...],
    ) -> np.ndarray | None:
        ax = self.concat_axis
        arr0 = self.arrays[0]
        if not isinstance(arr0, GribxOnDiskArray):
            return None
        geo_ndim = arr0.geo_ndim
        header_ndim = len(arr0.shape) - geo_ndim
        if ax >= header_ndim:
            return None
        suffix_header_ndim = header_ndim - ax - 1
        suffix_header = suffix[:suffix_header_ndim]
        geo_item = suffix[suffix_header_ndim:]

        concat_entries: list[tuple[int, int]] = []
        for idx in indices:
            f_idx = bisect.bisect_right(self._offsets, idx) - 1
            concat_entries.append((f_idx, idx - self._offsets[f_idx]))

        ctx = self._validate_multi_file_context((f_idx for f_idx, _ in concat_entries), geo_item)
        if ctx is None:
            return None
        used_f_idxs, dtype_str, geo_ndim, geo_shape, has_eccodes_fallback = ctx

        header_shape = arr0.shape[:header_ndim]
        prefix_lists = expand_item(prefix, header_shape[:ax])
        suffix_lists = expand_item(suffix_header, header_shape[ax + 1 :])
        squeezed_prefix_shape = _squeezed_header_shape(prefix, prefix_lists)
        squeezed_suffix_shape = _squeezed_header_shape(suffix_header, suffix_lists)
        out_shape = squeezed_prefix_shape + (len(indices),) + squeezed_suffix_shape + geo_shape
        if math.prod(len(it) for it in prefix_lists) == 0 or math.prod(len(it) for it in suffix_lists) == 0:
            return np.empty(out_shape, dtype=self.dtype)

        raw_targets: list[tuple[int, int]] = []
        if not prefix_lists and not suffix_lists:
            for f_idx, local_idx in concat_entries:
                mids = self.arrays[f_idx].field_id_index.get((local_idx,))
                if not mids:
                    return None
                raw_targets.append((f_idx, mids[0]))
        else:
            prefix_coords = list(itertools.product(*prefix_lists)) if prefix_lists else [()]
            suffix_coords = list(itertools.product(*suffix_lists)) if suffix_lists else [()]
            for p_coord in prefix_coords:
                for f_idx, local_idx in concat_entries:
                    fidx_map = self.arrays[f_idx].field_id_index
                    mid_prefix = p_coord + (local_idx,)
                    for s_coord in suffix_coords:
                        mids = fidx_map.get(mid_prefix + s_coord)
                        if not mids:
                            return None
                        raw_targets.append((f_idx, mids[0]))

        file_indexes = self._open_multi_file_indexes(used_f_idxs)
        if file_indexes is None:
            return None
        targets = [(file_indexes[f_idx], mid) for f_idx, mid in raw_targets]
        return self._decode_multi_targets(targets, out_shape, dtype_str, geo_ndim, has_eccodes_fallback)

    def _can_parallelize_remote_tasks(
        self,
        tasks: Sequence[tuple[int, tuple[Any, ...]]],
    ) -> bool:
        seen_files: set[int] = set()
        seen_arrays: set[int] = set()
        seen_sources: set[int] = set()
        for f_idx, _ in tasks:
            if f_idx in seen_files:
                return False
            seen_files.add(f_idx)
            arr = self.arrays[f_idx]
            arr_id = id(arr)
            if arr_id in seen_arrays:
                return False
            seen_arrays.add(arr_id)
            if not _is_thread_safe_remote_array(arr):
                return False
            idx = getattr(arr, "_index", None)
            if idx is not None:
                idx_id = id(idx)
                if idx_id in seen_sources:
                    return False
                seen_sources.add(idx_id)
                src = getattr(idx, "_source", None)
                if src is not None and src is not idx:
                    src_id = id(src)
                    if src_id in seen_sources:
                        return False
                    seen_sources.add(src_id)
        return len(seen_files) >= 2

    def _eval_per_file_slices(
        self,
        tasks: Sequence[tuple[int, tuple[Any, ...]]],
    ) -> list[np.ndarray]:
        if not tasks:
            return []
        if not self.parallel or len(tasks) < 2 or not self._can_parallelize_remote_tasks(tasks):
            return [self.arrays[f_idx][sub_key] for f_idx, sub_key in tasks]

        max_workers = _resolve_remote_slice_workers(len(tasks))
        if max_workers <= 1:
            return [self.arrays[f_idx][sub_key] for f_idx, sub_key in tasks]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, self.arrays[f_idx].__getitem__, sub_key)
                for f_idx, sub_key in tasks
            ]
            pieces: list[np.ndarray] = []
            first_exc: BaseException | None = None
            for fut in futures:
                try:
                    piece = fut.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                else:
                    if first_exc is None:
                        pieces.append(piece)
            if first_exc is not None:
                raise first_exc
            return pieces

    def _getitem_impl(self, key: tuple[Any, ...]) -> np.ndarray:
        out_shape = _compute_output_shape(self.shape, key)
        if out_shape is not None and 0 in out_shape:
            return np.empty(out_shape, dtype=self.dtype)

        if self.new_axis:
            ckey = key[0]
            rest = key[1:]
            total_n = len(self.arrays)
            if isinstance(ckey, (int, np.integer)):
                idx = int(ckey)
                if idx < 0:
                    idx += total_n
                if idx < 0 or idx >= total_n:
                    raise IndexError(f"index {ckey} is out of bounds for axis with size {total_n}")
                return self.arrays[idx][rest]
            assert isinstance(ckey, slice)
            indices = range(*ckey.indices(total_n))
            if len(indices) == 0:
                probe = self.arrays[0][rest]
                return np.empty((0,) + probe.shape, dtype=self.dtype)
            if len(indices) == 1:
                return np.expand_dims(self.arrays[indices[0]][rest], axis=0)
            fast = self._try_decode_multi_new_axis(indices, rest)
            if fast is not None:
                return fast
            return np.stack(self._eval_per_file_slices([(i, rest) for i in indices]), axis=0)

        ax = self.concat_axis
        ckey = key[ax]
        prefix = key[:ax]
        suffix = key[ax + 1 :]
        total_ax = self.shape[ax]

        if isinstance(ckey, (int, np.integer)):
            idx = int(ckey)
            if idx < 0:
                idx += total_ax
            if idx < 0 or idx >= total_ax:
                raise IndexError(f"index {ckey} is out of bounds for axis with size {total_ax}")
            f_idx = bisect.bisect_right(self._offsets, idx) - 1
            local_idx = idx - self._offsets[f_idx]
            return self.arrays[f_idx][prefix + (local_idx,) + suffix]

        assert isinstance(ckey, slice)
        start, stop, step = ckey.indices(total_ax)
        indices = range(start, stop, step)
        out_ax = sum(1 for k in prefix if not isinstance(k, (int, np.integer)))

        if len(indices) == 0:
            probe_sub = self.arrays[0][prefix + (slice(0, 0, 1),) + suffix]
            probe_shape = list(probe_sub.shape)
            probe_shape[out_ax] = 0
            return np.empty(tuple(probe_shape), dtype=self.dtype)

        if step == 1:
            first_f = bisect.bisect_right(self._offsets, start) - 1
            last_f = bisect.bisect_right(self._offsets, stop - 1) - 1
            if first_f == last_f:
                f_off = self._offsets[first_f]
                return self.arrays[first_f][prefix + (slice(start - f_off, stop - f_off, 1),) + suffix]
            fast = self._try_decode_multi_concat(indices, prefix, suffix)
            if fast is not None:
                return fast
            tasks: list[tuple[int, tuple[Any, ...]]] = []
            for f_idx in range(first_f, last_f + 1):
                f_start = self._offsets[f_idx]
                f_end = f_start + self.arrays[f_idx].shape[ax]
                ov_s = max(start, f_start)
                ov_e = min(stop, f_end)
                if ov_s < ov_e:
                    tasks.append((f_idx, prefix + (slice(ov_s - f_start, ov_e - f_start, 1),) + suffix))
            pieces = self._eval_per_file_slices(tasks)
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=out_ax)

        fast = self._try_decode_multi_concat(indices, prefix, suffix)
        if fast is not None:
            return fast

        # Strided or negative step: group contiguous runs within each file
        tasks = []
        f_idx = bisect.bisect_right(self._offsets, indices[0]) - 1
        f_start = self._offsets[f_idx]
        f_end = f_start + self.arrays[f_idx].shape[ax]
        bucket: list[int] = []
        for idx in indices:
            if not (f_start <= idx < f_end):
                if bucket:
                    sub_key = _sub_slice_for_bucket(bucket, step)
                    tasks.append((f_idx, prefix + (sub_key,) + suffix))
                    bucket = []
                f_idx = bisect.bisect_right(self._offsets, idx) - 1
                f_start = self._offsets[f_idx]
                f_end = f_start + self.arrays[f_idx].shape[ax]
            bucket.append(idx - f_start)
        if bucket:
            sub_key = _sub_slice_for_bucket(bucket, step)
            tasks.append((f_idx, prefix + (sub_key,) + suffix))
        pieces = self._eval_per_file_slices(tasks)
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces, axis=out_ax)


def _coords_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.floating) and np.issubdtype(b.dtype, np.floating):
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _nonconcat_coord_names(ds: xr.Dataset, cdim: str) -> set[Hashable]:
    return {
        cname
        for cname, coord in ds.coords.items()
        if cdim not in coord.dims and (coord.ndim > 0 or cname in ds.dims)
    }


def _find_lazy_concat_dim(
    datasets: list[xr.Dataset],
    combine: str,
    concat_dim: str | Sequence[str] | None,
) -> tuple[str, list[xr.Dataset]] | None:
    if len(datasets) <= 1:
        return None
    if combine in ("concat", "nested"):
        if not isinstance(concat_dim, str):
            if combine == "concat" and concat_dim is None:
                cdim = "time"
            else:
                return None
        else:
            cdim = concat_dim
        ordered = datasets
    elif combine == "by_coords":
        # Identify the single dimension whose coordinate varies across files.
        first = datasets[0]
        varying: list[Hashable] = []
        for d in first.dims:
            if d in _GEO_DIMS:
                continue
            if d not in first.coords:
                continue
            ref_vals = np.asarray(first.coords[d].values)
            for other in datasets[1:]:
                if d not in other.coords:
                    return None
                ov = np.asarray(other.coords[d].values)
                if not _coords_equal(ov, ref_vals):
                    varying.append(d)
                    break
        if len(varying) != 1 or not isinstance(varying[0], str):
            return None
        cdim = varying[0]
        ordered = datasets
    else:
        return None

    # Validate uniform schema and non-concat coordinate equality across ordered datasets.
    ref_ds = ordered[0]
    ref_var_names = list(ref_ds.data_vars)
    if not ref_var_names:
        return None
    for vname in ref_var_names:
        if _unwrap_gribx_ondisk_array(ref_ds._variables[vname]._data) is None:
            return None
    ref_dims = {v: ref_ds._variables[v].dims for v in ref_var_names}
    ref_shapes = {v: ref_ds._variables[v].shape for v in ref_var_names}
    ref_nonconcat_coords = _nonconcat_coord_names(ref_ds, cdim)
    ref_coord_arrays = {
        cname: (ref_ds.coords[cname].dims, np.asarray(ref_ds.coords[cname].values))
        for cname in ref_nonconcat_coords
    }
    for ds in ordered[1:]:
        if list(ds.data_vars) != ref_var_names:
            return None
        if _nonconcat_coord_names(ds, cdim) != ref_nonconcat_coords:
            return None
        for cname, (ref_cdims, ref_cvals) in ref_coord_arrays.items():
            other_coord = ds.coords[cname]
            if other_coord.dims != ref_cdims or not _coords_equal(np.asarray(other_coord.values), ref_cvals):
                return None
        for vname in ref_var_names:
            var = ds._variables[vname]
            if var.dims != ref_dims[vname]:
                return None
            if _unwrap_gribx_ondisk_array(var._data) is None:
                return None
            c_ax = var.dims.index(cdim) if cdim in var.dims else None
            for ax_i, (s0, s1) in enumerate(zip(ref_shapes[vname], var.shape)):
                if ax_i != c_ax and s0 != s1:
                    return None
    return cdim, ordered


def _combine_lazy_mfdataset(
    datasets: list[xr.Dataset],
    *,
    combine: str,
    concat_dim: str | Sequence[str] | None,
    compat: str,
    combine_attrs: str,
    parallel: bool = True,
) -> xr.Dataset | None:
    resolved = _find_lazy_concat_dim(datasets, combine, concat_dim)
    if resolved is None:
        return None
    cdim, ordered = resolved
    var_names = list(ordered[0].data_vars)

    # Combine coordinates/attrs only so xarray never calls np.concatenate on lazy GribxBackendArrays!
    coord_only = [ds.drop_vars(var_names) for ds in ordered]
    if combine == "by_coords":
        combined = xr.combine_by_coords(
            coord_only,
            compat=cast(Any, compat),
            combine_attrs=cast(Any, combine_attrs),
            join="outer",
        )
    elif combine == "nested":
        combined = xr.combine_nested(
            coord_only,
            concat_dim=cdim,
            compat=cast(Any, compat),
            combine_attrs=cast(Any, combine_attrs),
            join="outer",
        )
    else:
        combined = xr.concat(
            coord_only,
            dim=cdim,
            compat=cast(Any, compat),
            combine_attrs=cast(Any, combine_attrs),
            join="outer",
        )

    if not isinstance(combined, xr.Dataset) or cdim not in combined.coords:
        return None
    combined_coord = np.asarray(combined.coords[cdim].values)
    if combined_coord.ndim != 1:
        return None

    if combine == "by_coords":
        # Match each file's exact contiguous coordinate slice to combined_coord order
        # (handles ascending, descending, and arbitrary stored_direction safely).
        per_ds_coords: list[np.ndarray] = []
        by_head: dict[Any, list[int]] = {}
        for i, ds in enumerate(ordered):
            if cdim not in ds.coords:
                return None
            cvals = np.atleast_1d(np.asarray(ds.coords[cdim].values))
            if cvals.ndim != 1 or cvals.size == 0:
                return None
            per_ds_coords.append(cvals)
            head_key = cvals[0].item() if hasattr(cvals[0], "item") else cvals[0]
            try:
                by_head.setdefault(head_key, []).append(i)
            except TypeError:
                return None

        aligned: list[xr.Dataset] = []
        used = [False] * len(ordered)
        pos = 0
        total_len = int(combined_coord.shape[0])
        while pos < total_len:
            cur_val = (
                combined_coord[pos].item() if hasattr(combined_coord[pos], "item") else combined_coord[pos]
            )
            candidates = by_head.get(cur_val, ())
            matched_idx: int | None = None
            for cand_i in candidates:
                if used[cand_i]:
                    continue
                cvals = per_ds_coords[cand_i]
                step_len = int(cvals.shape[0])
                if pos + step_len <= total_len and np.array_equal(
                    combined_coord[pos : pos + step_len], cvals
                ):
                    matched_idx = cand_i
                    pos += step_len
                    break
            if matched_idx is None:
                return None
            used[matched_idx] = True
            aligned.append(ordered[matched_idx])
        if len(aligned) != len(ordered):
            return None
        ordered = aligned

    expected_coord = np.concatenate([np.atleast_1d(np.asarray(ds.coords[cdim].values)) for ds in ordered])
    if expected_coord.shape != combined_coord.shape or not np.array_equal(expected_coord, combined_coord):
        return None

    for vname in var_names:
        ref_var = ordered[0]._variables[vname]
        sub_arrays: list[GribxOnDiskArray] = []
        for ds in ordered:
            arr = _unwrap_gribx_ondisk_array(ds._variables[vname]._data)
            assert arr is not None
            sub_arrays.append(arr)
        if cdim not in ref_var.dims:
            if int(combined.sizes.get(cdim, -1)) != len(ordered) or any(
                cdim in ds._variables[vname].dims for ds in ordered
            ):
                return None
            mf_arr = GribxMultiFileArray(sub_arrays, 0, new_axis=True, parallel=parallel)
            out_dims: tuple[Hashable, ...] = (cdim,) + ref_var.dims
        else:
            concat_axis = ref_var.dims.index(cdim)
            mf_arr = GribxMultiFileArray(sub_arrays, concat_axis, parallel=parallel)
            out_dims = ref_var.dims
        lazy_data = xr.core.indexing.LazilyIndexedArray(mf_arr)
        enc = dict(ref_var.encoding)
        if "dtype" in enc:
            enc["dtype"] = mf_arr.dtype
        enc["original_shape"] = mf_arr.shape
        enc["preferred_chunks"] = compute_preferred_chunks(out_dims, mf_arr.shape, sub_arrays[0].geo_ndim)
        combined[vname] = xr.Variable(
            out_dims,
            lazy_data,
            dict(ref_var.attrs),
            enc,
        )

    return combined


def _is_in_memory_or_stream_source(obj: Any) -> bool:
    return isinstance(obj, (bytes, bytearray, memoryview, io.BytesIO, _gribx_rs.GribIndex)) or callable(
        getattr(obj, "read", None)
    )


def _is_local_path_source(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike)) and not is_remote_url(obj)


def _resolve_paths(paths: Any) -> list[Any]:
    if (
        isinstance(paths, (str, os.PathLike))
        or is_remote_source(paths)
        or _is_in_memory_or_stream_source(paths)
    ):
        raw_items: list[Any] = [paths]
    else:
        raw_items = list(paths)

    resolved: list[Any] = []
    for item in raw_items:
        if is_remote_source(item) or _is_in_memory_or_stream_source(item):
            resolved.append(item)
            continue
        path_str = os.fspath(item)
        if glob.has_magic(path_str):
            matched = sorted(glob.glob(path_str, recursive=True))
            resolved.extend(matched)
        else:
            resolved.append(path_str)

    if not resolved:
        raise FileNotFoundError(f"no GRIB files matched paths={paths!r}")
    for p in resolved:
        if _is_local_path_source(p) and not os.path.exists(p):
            raise FileNotFoundError(f"GRIB file not found: {p!r}")
    return resolved


class _MultiFileCloser:
    """Picklable close callback for ``open_mfdataset`` that drops driver handles on serialize."""

    def __init__(self, datasets: Sequence[xr.Dataset]) -> None:
        self._datasets: tuple[xr.Dataset, ...] = tuple(datasets)

    def __call__(self) -> None:
        for ds_item in self._datasets:
            try:
                ds_item.close()
            except Exception:
                pass

    def __getstate__(self) -> tuple[None]:
        return (None,)

    def __setstate__(self, state: tuple[None]) -> None:
        _ = state
        self._datasets = ()


def open_mfdataset(
    paths: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    engine: str | type[GribxBackendEntrypoint] | None = None,
    preprocess: Callable[[xr.Dataset], xr.Dataset] | None = None,
    combine: str = "by_coords",
    parallel: bool = True,
    chunks: Any = None,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    concat_dim: str | Sequence[str] | None = None,
    compat: str = "no_conflicts",
    combine_attrs: str = "override",
    cf_grid_mapping: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    index_url: str | Sequence[str | None] | None = None,
    header_probe: bool | None = None,
    **kwargs: Any,
) -> xr.Dataset:
    """Open multiple GRIB1/GRIB2 files or remote sources as a single lazy ``xr.Dataset``.

    Scans local file headers in parallel via Rust/Rayon (``scan_files_parallel``)
    and remote sources lazily via ``open_remote_grib_index``, builds per-source
    lazy ``gribx`` datasets (preserving ``GribJump`` regional partial decoding
    and optional Dask chunking), and combines them via ``xr.combine_by_coords``
    or ``xr.concat`` with zero spatial interpolation.
    """
    if engine is not None and engine not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")

    file_paths = _resolve_paths(paths)
    defs_list = defs_list_or_none(definitions_path)

    merge_input = dict(kwargs)
    if filter_by_keys is not None:
        merge_input["filter_by_keys"] = filter_by_keys
    backend_kwargs, raw_decode_kwargs, _ = _merge_open_kwargs(
        merge_input,
        cf_grid_mapping=cf_grid_mapping,
        caller="open_mfdataset",
    )
    decode_kwargs = {k: v for k, v in raw_decode_kwargs.items() if k in _DECODE_PARAM_NAMES}
    if storage_options is not None:
        backend_kwargs["storage_options"] = storage_options
    bk_index_url = backend_kwargs.pop("index_url", None)
    effective_index_url = index_url if index_url is not None else bk_index_url
    per_source_index_urls = resolve_per_source_index_urls(file_paths, effective_index_url)
    if header_probe is not None:
        backend_kwargs["header_probe"] = header_probe
    user_squeeze = backend_kwargs.pop("squeeze", True)
    if defs_list is not None and "definitions_path" not in backend_kwargs:
        backend_kwargs["definitions_path"] = defs_list
    # Keep length-1 header dimensions (e.g. time, step) during combine so
    # xr.combine_by_coords can concatenate cleanly across files.
    backend_kwargs["squeeze"] = False

    requested_cache = decode_kwargs.get("cache")
    per_file_decode_kwargs = dict(decode_kwargs)
    if chunks is not None:
        per_file_decode_kwargs["cache"] = False

    if skip_corrupted and "grib_errors" not in backend_kwargs:
        backend_kwargs["grib_errors"] = "warn"
    resolved_grib_errors = _resolve_grib_errors(
        backend_kwargs.get("grib_errors"),
        backend_kwargs.get("errors", "warn"),
    )

    read_pv = "pv" in set(backend_kwargs.get("read_keys", ()))
    prefer_local = bool(backend_kwargs.get("prefer_local", False))
    defs_arg = defs_list_or_none(backend_kwargs.get("definitions_path"))

    local_indices = [i for i, p in enumerate(file_paths) if _is_local_path_source(p)]
    remote_indices = [i for i, p in enumerate(file_paths) if is_remote_source(p)]

    local_grib_indexes: dict[int, Any] = {}
    if parallel and len(local_indices) > 1:
        opened_local = _gribx_rs.GribIndex.open_parallel(
            [file_paths[i] for i in local_indices],
            prefer_local=prefer_local,
            definitions_path=defs_arg,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted or resolved_grib_errors != "raise",
        )
        for pos, grib_idx in zip(local_indices, opened_local):
            local_grib_indexes[pos] = grib_idx

    remote_stores: dict[int, GribxDataStore] = {}
    datasets: list[xr.Dataset] = []
    try:
        if parallel and len(remote_indices) > 1:
            max_workers = min(len(remote_indices), _MAX_REMOTE_OPEN_WORKERS)

            def _open_remote_store(pos: int) -> tuple[int, GribxDataStore]:
                bk = dict(backend_kwargs)
                item_index_url = per_source_index_urls[pos]
                if item_index_url is not None:
                    bk["index_url"] = item_index_url
                return pos, GribxDataStore(file_paths[pos], **bk)

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(_open_remote_store, pos) for pos in remote_indices]
                first_exc: BaseException | None = None
                for fut in futures:
                    try:
                        pos, store = fut.result()
                        remote_stores[pos] = store
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                if first_exc is not None:
                    raise first_exc

        for i, path in enumerate(file_paths):
            if i in remote_stores:
                store = remote_stores.pop(i)
            else:
                bk = dict(backend_kwargs)
                item_index_url = per_source_index_urls[i]
                if item_index_url is not None:
                    bk["index_url"] = item_index_url
                if i in local_grib_indexes:
                    _handle_skipped_offsets(
                        local_grib_indexes[i],
                        source_label=path,
                        grib_errors=resolved_grib_errors,
                        log=backend_kwargs.get("log"),
                    )
                    bk["grib_index"] = local_grib_indexes[i]
                store = GribxDataStore(path, **bk)
            ds = _decode_store_to_dataset(store, **per_file_decode_kwargs)
            if preprocess is not None:
                ds = preprocess(ds)
            datasets.append(ds)

        if len(datasets) == 1:
            combined = datasets[0]
        else:
            maybe_combined = _combine_lazy_mfdataset(
                datasets,
                combine=combine,
                concat_dim=concat_dim,
                compat=compat,
                combine_attrs=combine_attrs,
                parallel=parallel,
            )
            if maybe_combined is not None:
                combined = maybe_combined
            else:
                if combine == "by_coords":
                    combined_raw = xr.combine_by_coords(
                        datasets,
                        compat=cast(Any, compat),
                        combine_attrs=cast(Any, combine_attrs),
                        join="outer",
                    )
                elif combine == "nested":
                    if concat_dim is None:
                        raise ValueError("combine='nested' requires concat_dim")
                    combined_raw = xr.combine_nested(
                        datasets,
                        concat_dim=concat_dim,
                        compat=cast(Any, compat),
                        combine_attrs=cast(Any, combine_attrs),
                        join="outer",
                    )
                elif combine == "concat":
                    dim = concat_dim or "time"
                    combined_raw = xr.concat(
                        datasets,
                        dim=dim,
                        compat=cast(Any, compat),
                        combine_attrs=cast(Any, combine_attrs),
                        join="outer",
                    )
                else:
                    raise ValueError(
                        f"unsupported combine mode {combine!r}, expected 'by_coords', 'nested', or 'concat'"
                    )
                assert isinstance(combined_raw, xr.Dataset)
                combined = combined_raw

        if user_squeeze:
            squeeze_dims = [d for d, size in combined.sizes.items() if size == 1 and d not in _GEO_DIMS]
            if squeeze_dims:
                combined = combined.squeeze(dim=squeeze_dims, drop=False)
                _prune_preferred_chunks(combined)

        if chunks is not None:
            combined = apply_preferred_chunks(combined, chunks)
        elif requested_cache is True:
            _apply_memory_cache(combined, True)
        if len(datasets) > 1 or combined is not datasets[0]:
            combined.set_close(_MultiFileCloser(datasets))
        return combined
    except BaseException:
        for store in remote_stores.values():
            try:
                store.close()
            except Exception:
                pass
        for ds in datasets:
            try:
                ds.close()
            except Exception:
                pass
        raise


__all__ = ["open_mfdataset"]
