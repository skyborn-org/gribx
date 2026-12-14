"""Lock-free xarray BackendEntrypoint and high-level open_dataset/open_datasets APIs for gribx."""

from __future__ import annotations

import io
import os
import sys
from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint

from . import hypercube

sys.dont_write_bytecode = True

_GRIB_EXTENSIONS = {".grib", ".grib2", ".grb", ".grb2"}


def compute_preferred_chunks(
    dims: Sequence[Hashable],
    shape: tuple[int, ...],
    geo_ndim: int,
) -> dict[Hashable, int]:
    """Return GRIB-message-aligned preferred chunks (1 per leading slice, full horizontal field)."""
    if len(dims) != len(shape):
        raise ValueError(f"dims {dims!r} and shape {shape!r} must have the same length")
    n_lead = max(0, len(dims) - max(0, int(geo_ndim)))
    preferred: dict[Hashable, int] = {}
    for i, (dim, size) in enumerate(zip(dims, shape)):
        preferred[dim] = 1 if i < n_lead else int(size)
    return preferred


def _prune_preferred_chunks(ds: xr.Dataset) -> None:
    """Drop squeezed dimensions from ``encoding['preferred_chunks']`` so keys match ``var.dims``."""
    for var in ds._variables.values():
        pref = var.encoding.get("preferred_chunks")
        if isinstance(pref, Mapping):
            var.encoding["preferred_chunks"] = {
                d: pref[d] for d in var.dims if d in pref
            }


def apply_preferred_chunks(ds: xr.Dataset, chunks: Any) -> xr.Dataset:
    """Chunk ``ds`` while honoring GRIB-message-aligned ``encoding['preferred_chunks']``."""
    if chunks is None:
        return ds
    if not isinstance(chunks, (int, Mapping)) and chunks not in ("auto", "plan"):
        raise ValueError(
            f"chunks must be an int, dict, 'auto', 'plan', or None. Instead found {chunks!r}."
        )

    import dask.array as da

    per_var_chunks: dict[Hashable, dict[Hashable, tuple[int, ...]]] = {}
    merged_dim_chunks: dict[Hashable, Any] = {}
    consistent = True

    for name, var in ds._variables.items():
        pref = var.encoding.get("preferred_chunks")
        if not isinstance(pref, Mapping) or not pref:
            continue
        dims = var.dims
        shape = var.shape
        if len(dims) != len(shape):
            continue
        preferred_chunk_shape = tuple(
            max(1, int(pref.get(d, s))) if s > 0 else 0
            for d, s in zip(dims, shape)
        )

        if chunks == {}:
            req_shape: tuple[Any, ...] = preferred_chunk_shape
        elif chunks == "auto":
            req_list: list[Any] = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if s > 1 and p == s:
                    req_list.append(s)
                else:
                    req_list.append("auto")
            req_shape = tuple(req_list)
        elif chunks == "plan":
            from .planner import plan_dataset_chunks

            geo_ndim = 0
            for d, s in zip(reversed(dims), reversed(shape)):
                if int(pref.get(d, s)) == int(s):
                    geo_ndim += 1
                else:
                    break
            itemsize = int(var.dtype.itemsize) if getattr(var, "dtype", None) is not None else 4
            planned = plan_dataset_chunks(dims, shape, geo_ndim, itemsize=itemsize)
            req_shape = tuple(planned[d] for d in dims)
        elif isinstance(chunks, Mapping):
            req_list = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if d in chunks:
                    val = chunks[d]
                    req_list.append(p if val is None else val)
                else:
                    req_list.append(p)
            req_shape = tuple(req_list)
        else:
            c_int = int(chunks)
            req_list = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if c_int == -1:
                    req_list.append(s)
                elif s > 1 and p == s:
                    req_list.append(s)
                else:
                    req_list.append(c_int)
            req_shape = tuple(req_list)

        resolved_tuple = da.core.normalize_chunks(
            req_shape,
            shape=shape,
            dtype=var.dtype,
            previous_chunks=preferred_chunk_shape,
        )
        var_chunk_map = dict(zip(dims, resolved_tuple))
        per_var_chunks[name] = var_chunk_map
        for d, c_tup in var_chunk_map.items():
            prev = merged_dim_chunks.get(d)
            if prev is None:
                merged_dim_chunks[d] = c_tup
            elif prev != c_tup:
                consistent = False

    close_fn = ds._close
    if not per_var_chunks:
        out = ds.chunk("auto" if chunks == "plan" else chunks)
        if close_fn is not None:
            out.set_close(close_fn)
        return out

    if consistent:
        if isinstance(chunks, Mapping):
            for d, val in chunks.items():
                if d in ds.dims and d not in merged_dim_chunks:
                    merged_dim_chunks[d] = val
        out = ds.chunk(merged_dim_chunks)
        if close_fn is not None:
            out.set_close(close_fn)
        return out

    new_vars = dict(ds._variables)
    for name, var_chunk_map in per_var_chunks.items():
        new_vars[name] = new_vars[name].chunk(var_chunk_map)
    out = ds._replace(new_vars)
    if close_fn is not None:
        out.set_close(close_fn)
    return out


class GribxBackendArray(BackendArray):
    """Lock-free xarray BackendArray delegating basic slices to ``GribxOnDiskArray``."""

    def __init__(
        self,
        datastore: GribxDataStore,
        array: hypercube.GribxOnDiskArray,
    ) -> None:
        self.datastore = datastore
        self.shape = array.shape
        self.dtype = array.dtype
        self.array = array

    def __getstate__(self) -> tuple[hypercube.GribxOnDiskArray, tuple[int, ...], np.dtype[Any]]:
        return (self.array, self.shape, self.dtype)

    def __setstate__(
        self,
        state: tuple[hypercube.GribxOnDiskArray, tuple[int, ...], np.dtype[Any]],
    ) -> None:
        array, shape, dtype = state
        self.datastore = None  # type: ignore[assignment]
        self.array = array
        self.shape = shape
        self.dtype = dtype

    def __getitem__(
        self,
        key: xr.core.indexing.ExplicitIndexer,
    ) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._getitem,
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        return self.array[key]


class GribxDataStore(AbstractDataStore):
    """Read-only lock-free ``xr.AbstractDataStore`` backed by ``gribx.hypercube``."""

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        field_index: hypercube.GribFieldIndex | None = None,
        lock: Any = None,
        indexpath: str = "",
        filter_by_keys: dict[str, Any] | None = None,
        read_keys: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
        squeeze: bool = True,
        time_dims: Iterable[str] = ("time", "step"),
        errors: str = "warn",
        extra_coords: dict[str, str] | None = None,
        coords_as_attributes: dict[str, str] | None = None,
        cache_geo_coords: bool = True,
        cache_index: bool = True,
        values_dtype: Any = hypercube.DEFAULT_VALUES_DTYPE,
        fallback: str = "none",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        grib_index: Any = None,
        cf_grid_mapping: bool = False,
    ) -> None:
        _ = (lock, indexpath)  # Accepted for cfgrib API parity; gribx is lock-free and indexless.
        self.cf_grid_mapping = bool(cf_grid_mapping)
        self._crs_coord_names: tuple[str, ...] = ()
        if field_index is not None:
            _ = cache_index
            self.ds: hypercube.Dataset | None = hypercube.open_from_index(
                field_index,
                read_keys=list(read_keys),
                time_dims=tuple(time_dims),
                extra_coords=extra_coords,
                errors=errors,
                encode_cf=encode_cf,
                squeeze=squeeze,
                coords_as_attributes=coords_as_attributes,
                cache_geo_coords=cache_geo_coords,
                values_dtype=values_dtype,
                fallback=fallback,
            )
        else:
            self.ds = hypercube.open_file(
                filename_or_obj,
                errors=errors,
                indexpath=indexpath,
                filter_by_keys=filter_by_keys,
                read_keys=read_keys,
                time_dims=tuple(time_dims),
                extra_coords=extra_coords,
                ignore_keys=ignore_keys,
                prefer_local=prefer_local,
                definitions_path=definitions_path,
                cache_index=cache_index,
                grib_index=grib_index,
                encode_cf=encode_cf,
                squeeze=squeeze,
                coords_as_attributes=coords_as_attributes,
                cache_geo_coords=cache_geo_coords,
                values_dtype=values_dtype,
                fallback=fallback,
            )

    def open_store_variable(self, var: hypercube.Variable) -> xr.Variable:
        assert self.ds is not None
        if isinstance(var.data, np.ndarray):
            data: Any = var.data
        else:
            wrapped_array = GribxBackendArray(self, var.data)
            data = xr.core.indexing.LazilyIndexedArray(wrapped_array)
        encoding = self.ds.encoding.copy()
        encoding["original_shape"] = var.data.shape
        if isinstance(var.data, hypercube.GribxOnDiskArray):
            encoding["preferred_chunks"] = compute_preferred_chunks(
                var.dimensions,
                var.data.shape,
                var.data.geo_ndim,
            )
        return xr.Variable(var.dimensions, data, var.attributes.copy(), encoding)

    def __getstate__(self) -> tuple[None]:
        return (None,)

    def __setstate__(self, state: tuple[None]) -> None:
        _ = state
        self.ds = None

    def get_variables(self) -> xr.core.utils.Frozen[Any, xr.Variable]:
        assert self.ds is not None
        if not self.cf_grid_mapping:
            return xr.core.utils.FrozenDict(
                (k, self.open_store_variable(v)) for k, v in self.ds.variables.items()
            )
        from .cf_crs import resolve_dataset_crs_mapping

        var_grid_map, crs_vars = resolve_dataset_crs_mapping(self.ds)
        self._crs_coord_names = tuple(crs_vars.keys())
        out: dict[Any, xr.Variable] = {}
        for k, v in self.ds.variables.items():
            xv = self.open_store_variable(v)
            crs_name = var_grid_map.get(k)
            if crs_name is not None:
                xv.attrs["grid_mapping"] = crs_name
            out[k] = xv
        for crs_name, crs_attrs in crs_vars.items():
            out[crs_name] = xr.Variable((), np.int32(0), dict(crs_attrs))
        return xr.core.utils.FrozenDict(out)

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        assert self.ds is not None
        return xr.core.utils.Frozen(self.ds.attributes)

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        assert self.ds is not None
        return xr.core.utils.Frozen(self.ds.dimensions)

    def get_encoding(self) -> dict[str, set[str]]:
        dims = self.get_dimensions()
        return {"unlimited_dims": {k for k, v in dims.items() if v is None}}

    def close(self) -> None:
        self.ds = None


def _decode_store_to_dataset(
    store: GribxDataStore,
    *,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    drop_variables: Iterable[str] | None = None,
    use_cftime: bool | None = None,
    decode_timedelta: bool | None = None,
) -> xr.Dataset:
    with xr.core.utils.close_on_error(store):
        vars_dict, attrs = store.load()
        encoding = store.get_encoding()
        vars_dict, attrs, coord_names = xr.conventions.decode_cf_variables(
            vars_dict,
            attrs,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )
        if store.cf_grid_mapping and decode_coords is not False:
            coord_names = set(coord_names)
            coord_names.update(store._crs_coord_names)
        ds = xr.Dataset(vars_dict, attrs=attrs)
        ds = ds.set_coords(coord_names.intersection(vars_dict))
        ds.set_close(store.close)
        ds.encoding = encoding
    return ds


class GribxBackendEntrypoint(BackendEntrypoint):
    """Pure-Rust GRIB1/GRIB2 xarray BackendEntrypoint (zero locks, zero .idx sidecars)."""

    description = "Open GRIB files (.grib, .grib2, .grb and .grb2) in Xarray using gribx"
    url = "https://github.com/skyborn-org/gribx"
    open_dataset_parameters = (
        "filename_or_obj",
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
        "lock",
        "indexpath",
        "filter_by_keys",
        "read_keys",
        "ignore_keys",
        "encode_cf",
        "squeeze",
        "time_dims",
        "errors",
        "extra_coords",
        "coords_as_attributes",
        "cache_geo_coords",
        "cache_index",
        "values_dtype",
        "fallback",
        "prefer_local",
        "definitions_path",
        "cf_grid_mapping",
    )

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        if isinstance(filename_or_obj, (bytes, bytearray)):
            return len(filename_or_obj) >= 4 and bytes(filename_or_obj[:4]) == b"GRIB"
        if isinstance(filename_or_obj, memoryview):
            with filename_or_obj[:4] as head:
                return len(head) == 4 and head.tobytes() == b"GRIB"
        if isinstance(filename_or_obj, io.BytesIO):
            if filename_or_obj.closed:
                return False
            pos = filename_or_obj.tell()
            with filename_or_obj.getbuffer() as view:
                return len(view) - pos >= 4 and view[pos : pos + 4].tobytes() == b"GRIB"
        if callable(getattr(filename_or_obj, "read", None)):
            if callable(getattr(filename_or_obj, "seek", None)) and callable(
                getattr(filename_or_obj, "tell", None)
            ):
                try:
                    pos = filename_or_obj.tell()
                    head = filename_or_obj.read(4)
                    filename_or_obj.seek(pos)
                    return head == b"GRIB"
                except Exception:
                    return False
            return False
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        path_str = os.fspath(filename_or_obj)
        _, ext = os.path.splitext(path_str)
        if ext.lower() in _GRIB_EXTENSIONS:
            return True
        try:
            with open(path_str, "rb") as f:
                return f.read(4) == b"GRIB"
        except OSError:
            return False

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        lock: Any = None,
        indexpath: str = "",
        filter_by_keys: dict[str, Any] = {},
        read_keys: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
        squeeze: bool = True,
        time_dims: Iterable[str] = ("time", "step"),
        errors: str = "warn",
        extra_coords: dict[str, str] = {},
        coords_as_attributes: dict[str, str] = {},
        cache_geo_coords: bool = True,
        cache_index: bool = True,
        values_dtype: Any = hypercube.DEFAULT_VALUES_DTYPE,
        fallback: str = "none",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        cf_grid_mapping: bool = False,
    ) -> xr.Dataset:
        store = GribxDataStore(
            filename_or_obj,
            lock=lock,
            indexpath=indexpath,
            filter_by_keys=filter_by_keys,
            read_keys=read_keys,
            ignore_keys=ignore_keys,
            encode_cf=encode_cf,
            squeeze=squeeze,
            time_dims=time_dims,
            errors=errors,
            extra_coords=extra_coords,
            coords_as_attributes=coords_as_attributes,
            cache_geo_coords=cache_geo_coords,
            cache_index=cache_index,
            values_dtype=values_dtype,
            fallback=fallback,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            cf_grid_mapping=cf_grid_mapping,
        )
        return _decode_store_to_dataset(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )


def open_dataset(
    path: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    backend_kwargs: Mapping[str, Any] | None = None,
    cf_grid_mapping: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """Return an ``xr.Dataset`` from a GRIB file, ``bytes`` buffer, or stream using ``GribxBackendEntrypoint``."""
    if "engine" in kwargs and kwargs["engine"] not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")
    # Pass the BackendEntrypoint class directly to bypass xarray's full entry_points() scan.
    kwargs = dict(kwargs)
    kwargs["engine"] = GribxBackendEntrypoint
    if cf_grid_mapping or filter_by_keys is not None or backend_kwargs is not None:
        merged_bk = dict(backend_kwargs or {})
        if cf_grid_mapping:
            merged_bk["cf_grid_mapping"] = True
        if filter_by_keys is not None:
            existing_fbk = merged_bk.get("filter_by_keys")
            if isinstance(existing_fbk, Mapping):
                merged_fbk = dict(existing_fbk)
                merged_fbk.update(filter_by_keys)
            else:
                merged_fbk = dict(filter_by_keys)
            merged_bk["filter_by_keys"] = merged_fbk
        kwargs["backend_kwargs"] = merged_bk
    chunks = kwargs.get("chunks")
    if chunks is not None and not any(
        k in kwargs
        for k in ("chunked_array_type", "overwrite_encoded_chunks", "inline_array", "from_array_kwargs")
    ):
        chunks = kwargs.pop("chunks")
        ds = xr.open_dataset(path, **kwargs)
        return apply_preferred_chunks(ds, chunks)
    return xr.open_dataset(path, **kwargs)


def merge_datasets(datasets: Sequence[xr.Dataset], **kwargs: Any) -> list[xr.Dataset]:
    """Merge compatible per-variable Datasets while preserving CF coordinate encodings."""
    merged: list[xr.Dataset] = []
    first: list[xr.Dataset] = []
    merge_kwargs = dict(kwargs)
    merge_kwargs.setdefault("compat", "no_conflicts")

    for ds in datasets:
        ds.attrs.pop("history", None)
        for i, existing in enumerate(merged):
            if existing.attrs.keys() == ds.attrs.keys() and all(
                existing.attrs[k] == ds.attrs[k] for k in existing.attrs
            ):
                try:
                    combined = xr.merge([existing, ds], **merge_kwargs)
                    combined.attrs.update(ds.attrs)
                    merged[i] = combined
                    break
                except Exception:
                    pass
        else:
            merged.append(ds)
            first.append(ds)

    preserve_encoding_fields = ["source", "units", "calendar", "dtype"]
    for i, base_ds in enumerate(first):
        for var in base_ds.coords:
            out_encoding = {
                key: base_ds[var].encoding[key]
                for key in preserve_encoding_fields
                if key in base_ds[var].encoding
            }
            merged[i][var].encoding.update(out_encoding)

    return merged


def _raw_open_datasets_from_index(
    field_index: hypercube.GribFieldIndex,
    path_str: str,
    backend_kwargs: dict[str, Any],
    decode_kwargs: dict[str, Any],
) -> list[xr.Dataset]:
    fbks: list[dict[str, Any]] = []
    datasets: list[xr.Dataset] = []
    try:
        store = GribxDataStore(path_str, field_index=field_index, **backend_kwargs)
        datasets.append(_decode_store_to_dataset(store, **decode_kwargs))
    except hypercube.DatasetBuildError as ex:
        if len(ex.args) < 3:
            raise
        fbks.extend(ex.args[2])

    for fbk in fbks:
        sub = field_index.subindex(fbk)
        datasets.extend(
            _raw_open_datasets_from_index(sub, path_str, backend_kwargs, decode_kwargs)
        )
    return datasets


_DECODE_PARAM_NAMES = frozenset(
    {
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
    }
)
_BACKEND_KWARG_NAMES = frozenset(
    {
        "values_dtype",
        "squeeze",
        "time_dims",
        "read_keys",
        "encode_cf",
        "errors",
        "extra_coords",
        "ignore_keys",
        "cache_geo_coords",
        "coords_as_attributes",
        "prefer_local",
        "definitions_path",
        "fallback",
        "cache_index",
        "cf_grid_mapping",
        "lock",
        "indexpath",
    }
)


def _merge_open_kwargs(
    kwargs: Mapping[str, Any],
    *,
    backend_kwargs: Mapping[str, Any] | None = None,
    cf_grid_mapping: bool = False,
    caller: str = "open_datasets",
    extra_allowed_keys: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split and validate top-level kwargs into ``(backend_kwargs, decode_kwargs, forward_kwargs)``."""
    work = dict(kwargs)
    if "engine" in work and work.pop("engine") not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")
    raw_bk = work.pop("backend_kwargs", None)
    bk = dict(backend_kwargs if backend_kwargs is not None else (raw_bk or {}))
    if cf_grid_mapping:
        bk["cf_grid_mapping"] = True

    top_fbk = work.pop("filter_by_keys", None)
    if top_fbk is not None:
        existing_fbk = bk.get("filter_by_keys")
        merged_fbk = dict(existing_fbk) if isinstance(existing_fbk, Mapping) else {}
        merged_fbk.update(top_fbk)
        bk["filter_by_keys"] = merged_fbk

    for k in tuple(work):
        if k in _BACKEND_KWARG_NAMES:
            bk[k] = work.pop(k)

    decode_kwargs: dict[str, Any] = {}
    for k in tuple(work):
        if k in _DECODE_PARAM_NAMES:
            decode_kwargs[k] = work.pop(k)

    forward_kwargs: dict[str, Any] = {}
    allowed_extra = frozenset({"chunks"}) | extra_allowed_keys
    for k in tuple(work):
        if k in allowed_extra:
            forward_kwargs[k] = work.pop(k)

    if work:
        unexpected = next(iter(work))
        raise TypeError(f"{caller}() got an unexpected keyword argument {unexpected!r}")

    return bk, decode_kwargs, forward_kwargs


def open_datasets(
    path: Any,
    backend_kwargs: dict[str, Any] | None = None,
    *,
    cf_grid_mapping: bool = False,
    **kwargs: Any,
) -> list[xr.Dataset]:
    """Open a GRIB file, ``bytes`` buffer, or stream grouping incompatible hypercubes into Datasets.

    Reuses a single opened ``GribIndex`` across all ``paramId`` variables and
    recursive ``DatasetBuildError`` splits, matching ``cfgrib.open_datasets``.
    """
    source_label = hypercube.source_display_label(path)
    bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
        kwargs,
        backend_kwargs=backend_kwargs,
        cf_grid_mapping=cf_grid_mapping,
        caller="open_datasets",
    )
    squeeze = bk.get("squeeze", True)
    bk["squeeze"] = False
    chunks = forward_kwargs.get("chunks")

    read_keys = list(bk.get("read_keys", ()))
    errors = bk.get("errors", "warn")
    prefer_local = bk.get("prefer_local", False)
    definitions_path = bk.get("definitions_path", None)
    time_dims = tuple(bk.get("time_dims", ("time", "step")))
    extra_coords = bk.get("extra_coords", None)
    ignore_keys = set(bk.get("ignore_keys", ()))
    base_fbk = dict(bk.get("filter_by_keys", {}))
    cache_index = bk.get("cache_index", True)

    grib_index, is_partial_filtered = hypercube._open_grib_index_with_status(
        path,
        read_keys=read_keys,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=hypercube.defs_list_or_none(definitions_path),
        cache_index=cache_index,
        filter_by_keys=base_fbk or None,
    )
    source_spec = hypercube._build_source_spec(
        path,
        read_keys=read_keys,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        filter_by_keys=base_fbk if is_partial_filtered else None,
    )
    index_keys = [
        k
        for k in hypercube.compute_index_keys(time_dims, extra_coords, base_fbk)
        if k not in ignore_keys
    ]
    root_index = hypercube.GribFieldIndex.from_grib_index(
        grib_index,
        source_label,
        index_keys,
        filter_by_keys=base_fbk,
        source_spec=source_spec,
    )

    raw_datasets: list[xr.Dataset] = []
    for param_id, param_index in sorted(
        root_index.partition_by("paramId"), key=lambda item: item[0]
    ):
        param_bk = bk.copy()
        param_fbk = dict(base_fbk)
        param_fbk["paramId"] = param_id
        param_bk["filter_by_keys"] = param_fbk
        raw_datasets.extend(
            _raw_open_datasets_from_index(param_index, source_label, param_bk, decode_kwargs)
        )

    type_of_level_datasets: dict[str, list[xr.Dataset]] = {}
    for ds in raw_datasets:
        seen_types: set[str] = set()
        for _, da in ds.data_vars.items():
            type_of_level = da.attrs.get("GRIB_typeOfLevel", "undef")
            if type_of_level not in seen_types:
                seen_types.add(type_of_level)
                type_of_level_datasets.setdefault(type_of_level, []).append(ds)

    merged: list[xr.Dataset] = []
    for type_of_level in sorted(type_of_level_datasets):
        for ds in merge_datasets(
            type_of_level_datasets[type_of_level],
            join="exact",
            combine_attrs="identical",
            compat="no_conflicts",
        ):
            out = ds.squeeze() if squeeze else ds
            if squeeze:
                _prune_preferred_chunks(out)
            if chunks is not None:
                out = apply_preferred_chunks(out, chunks)
            merged.append(out)
    return merged
