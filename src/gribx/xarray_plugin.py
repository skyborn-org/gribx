"""Lock-free xarray BackendEntrypoint and high-level open_dataset/open_datasets APIs for gribx."""

from __future__ import annotations

import io
import os
import sys
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint

from . import hypercube

sys.dont_write_bytecode = True

_GRIB_EXTENSIONS = {".grib", ".grib2", ".grb", ".grb2"}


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
    ) -> None:
        _ = (lock, indexpath)  # Accepted for cfgrib API parity; gribx is lock-free and indexless.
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
        return xr.Variable(var.dimensions, data, var.attributes.copy(), encoding)

    def get_variables(self) -> xr.core.utils.FrozenDict[Any, Any]:
        assert self.ds is not None
        return xr.core.utils.FrozenDict(
            (k, self.open_store_variable(v)) for k, v in self.ds.variables.items()
        )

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


def open_dataset(path: Any, **kwargs: Any) -> xr.Dataset:
    """Return an ``xr.Dataset`` from a GRIB file, ``bytes`` buffer, or stream using ``engine='gribx'``."""
    if "engine" in kwargs and kwargs["engine"] not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")
    # Pass the BackendEntrypoint class directly to bypass xarray's full entry_points() scan.
    kwargs["engine"] = GribxBackendEntrypoint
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
            if all(existing.attrs[k] == ds.attrs[k] for k in existing.attrs):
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


def open_datasets(
    path: Any,
    backend_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> list[xr.Dataset]:
    """Open a GRIB file, ``bytes`` buffer, or stream grouping incompatible hypercubes into Datasets.

    Reuses a single opened ``GribIndex`` across all ``paramId`` variables and
    recursive ``DatasetBuildError`` splits, matching ``cfgrib.open_datasets``.
    """
    source_label = hypercube.source_display_label(path)
    if "engine" in kwargs and kwargs.pop("engine") != "gribx":
        raise ValueError("only engine=='gribx' is supported")
    bk = dict(backend_kwargs or {})
    squeeze = bk.get("squeeze", True)
    bk["squeeze"] = False

    chunks = kwargs.pop("chunks", None)
    decode_param_names = {
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
    }
    decode_kwargs = {k: v for k, v in kwargs.items() if k in decode_param_names}

    read_keys = list(bk.get("read_keys", ()))
    errors = bk.get("errors", "warn")
    prefer_local = bk.get("prefer_local", False)
    definitions_path = bk.get("definitions_path", None)
    time_dims = tuple(bk.get("time_dims", ("time", "step")))
    extra_coords = bk.get("extra_coords", None)
    ignore_keys = set(bk.get("ignore_keys", ()))
    base_fbk = dict(bk.get("filter_by_keys", {}))
    cache_index = bk.get("cache_index", True)

    grib_index = hypercube.open_grib_index(
        path,
        read_keys=read_keys,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=cache_index,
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
    )

    raw_datasets: list[xr.Dataset] = []
    for param_id in sorted(root_index.get("paramId", [])):
        param_index = root_index.subindex(paramId=param_id)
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
            if chunks is not None:
                out = out.chunk(chunks)
            merged.append(out)
    return merged
