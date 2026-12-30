"""Polytope-style polygon extraction, 4D moving-window trajectory extraction,
native sparse HEALPix/reduced_gg slicing, and bounded-memory streaming iteration."""

from __future__ import annotations

import bisect
import datetime as _dt
import glob as _glob
import io as _io
import os as _os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from . import GribIndex, _open_lightweight_grib_index
from ._defs import defs_list_or_none
from ._source import normalize_usable_grid_md5
from .filter import _compile_mars_matcher
from .nearest import _resolve_unstructured_coords
from .hypercube import (
    COORD_ATTRS,
    GribxOnDiskArray,
    _resolve_grib_index_source,
    build_dataset_components,
    from_grib_date_time,
    from_grib_step,
    source_display_label,
)


class GridHashMismatchError(ValueError):
    """Raised when a GRIB message's ``md5GridSection`` violates ``expected_grid_hash``."""

    def __init__(
        self,
        message: str,
        *,
        expected_hash: str,
        actual_hash: str,
        source: str = "<unknown>",
        msg_index: int = 0,
        msg_offset: int = 0,
    ) -> None:
        super().__init__(message)
        self.expected_hash = expected_hash
        self.actual_hash = actual_hash
        self.source = source
        self.msg_index = msg_index
        self.msg_offset = msg_offset


@dataclass(frozen=True)
class ExtractedRecord:
    """Single message slice yielded by :class:`ExtractionIterator` in ``(file, offset)`` order."""

    file_index: int
    source: str
    msg_index: int
    sub_index: int
    msg_offset: int
    short_name: str
    level: Any
    type_of_level: str | None
    data_date: int | None
    data_time: int | None
    step: Any
    valid_time_epoch: int | None
    md5_grid_section: str
    grid_type: str
    values: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray
    ranges: tuple[tuple[int, int], ...]
    meta: dict[str, Any]


def _resolve_dtype(dtype: Any) -> tuple[np.dtype[Any], str]:
    np_dtype = np.dtype(dtype)
    if np_dtype == np.dtype("float64"):
        return np_dtype, "float64"
    if np_dtype == np.dtype("float32"):
        return np_dtype, "float32"
    raise ValueError(f"unsupported dtype {dtype!r}, expected float32 or float64")


def _normalize_polygon(polygon: Any) -> list[tuple[float, float]]:
    if isinstance(polygon, Mapping):
        if polygon.get("type") != "Polygon":
            raise ValueError(f"unsupported GeoJSON geometry type {polygon.get('type')!r}")
        coords = polygon.get("coordinates")
        if not coords or not coords[0]:
            raise ValueError("GeoJSON Polygon has empty coordinates")
        # GeoJSON coordinates are (lon, lat) -> convert to (lat, lon)
        return [(float(pt[1]), float(pt[0])) for pt in coords[0]]

    if isinstance(polygon, np.ndarray):
        arr = np.asarray(polygon, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"polygon ndarray must have shape (N, 2), got {arr.shape}")
        if arr.shape[0] < 3:
            raise ValueError(f"polygon must have at least 3 vertices, got {arr.shape[0]}")
        return [(float(row[0]), float(row[1])) for row in arr]

    pts = [(float(lat), float(lon)) for lat, lon in polygon]
    if len(pts) < 3:
        raise ValueError(f"polygon must have at least 3 vertices, got {len(pts)}")
    return pts


def _is_multi_file_source(source: Any) -> bool:
    if isinstance(source, GribIndex):
        return False
    if isinstance(source, (bytes, bytearray, memoryview)):
        return False
    if isinstance(source, str):
        return _glob.has_magic(source)
    if isinstance(source, Sequence):
        if len(source) == 0:
            raise ValueError("source sequence must not be empty")
        return not isinstance(source[0], (bytes, bytearray, memoryview))
    return False


def _normalize_fbk_for_rust(fbk: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in fbk.items():
        if isinstance(v, (set, frozenset)):
            out[str(k)] = list(v)
        else:
            out[str(k)] = v
    return out


_FBK_CAST_TYPES: dict[str, type | None] = {
    "int": int,
    "float": float,
    "str": str,
    "": None,
}
_FBK_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "param": ("shortName", "paramId"),
    "levtype": ("levtype", "typeOfLevel"),
    "date": ("date", "dataDate"),
    "levelist": ("levelist", "level"),
}


def _meta_values_for_fbk_key(meta: Mapping[str, Any], raw_key: str) -> list[Any]:
    base_k, _, cast_name = raw_key.partition(":")
    if cast_name not in _FBK_CAST_TYPES:
        raise ValueError(f"unsupported filter key cast in {raw_key!r}")
    cast_fn = _FBK_CAST_TYPES[cast_name]
    alias_keys = _FBK_KEY_ALIASES.get(base_k, (base_k,))
    candidates: list[Any] = []
    if base_k == "step":
        for sk in ("step", "endStep", "stepRange", "startStep"):
            sv = meta.get(sk)
            if sv is not None and sv not in candidates:
                candidates.append(sv)
    for ak in alias_keys:
        if ak in meta and meta[ak] is not None:
            v = meta[ak]
            if v not in candidates:
                candidates.append(v)
    if cast_fn is None:
        return candidates
    casted: list[Any] = []
    for v in candidates:
        try:
            casted.append(cast_fn(v))
        except (TypeError, ValueError):
            pass
    return casted


def _compile_fbk_predicate(fbk: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], bool]:
    compiled: list[tuple[str, Callable[[Any], bool]]] = []
    for raw_k, raw_v in fbk.items():
        k_str = str(raw_k)
        norm_v = list(raw_v) if isinstance(raw_v, frozenset) else raw_v
        compiled.append((k_str, _compile_mars_matcher(k_str, norm_v)))

    def _pred(meta: Mapping[str, Any]) -> bool:
        for key, fn in compiled:
            cands = _meta_values_for_fbk_key(meta, key)
            if not cands or not any(fn(c) for c in cands):
                return False
        return True

    return _pred


def _open_filtered_index(
    src_item: Any,
    *,
    fbk: Mapping[str, Any],
    prefer_local: bool,
    definitions_path: list[str] | None,
) -> tuple[GribIndex, bool]:
    if isinstance(src_item, GribIndex):
        return src_item, False
    if fbk:
        rust_fbk = _normalize_fbk_for_rust(fbk)
        if isinstance(src_item, str):
            return (
                GribIndex.open(
                    src_item,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
        if isinstance(src_item, (bytes, memoryview)):
            return (
                GribIndex.from_bytes(
                    src_item,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    read_pv=False,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
        if isinstance(src_item, bytearray):
            return (
                GribIndex.from_bytes(
                    bytes(src_item),
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    read_pv=False,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
        if isinstance(src_item, (list, tuple)):
            return (
                GribIndex.from_chunks(
                    src_item,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    read_pv=False,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
        if isinstance(src_item, _io.BytesIO):
            if src_item.closed:
                raise ValueError("I/O operation on closed file.")
            raw = src_item.getvalue() if src_item.tell() == 0 else src_item.read()
            return (
                GribIndex.from_bytes(
                    raw,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    read_pv=False,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
        read_fn = getattr(src_item, "read", None)
        if callable(read_fn):
            raw = read_fn()
            if isinstance(raw, (bytearray, memoryview)):
                raw = bytes(raw)
            return (
                GribIndex.from_bytes(
                    raw,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    read_pv=False,
                    filter_by_keys=rust_fbk,
                ),
                True,
            )
    return (
        _open_lightweight_grib_index(
            src_item,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            read_pv=False,
        ),
        False,
    )


def _resolve_sources(source: Any) -> list[tuple[str, Any]]:
    if isinstance(source, GribIndex):
        return [("<GribIndex>", source)]
    if isinstance(source, (bytes, bytearray, memoryview)):
        return [("<bytes>", source)]
    if isinstance(source, _os.PathLike):
        p = _os.fspath(source)
        return [(p, p)]
    if isinstance(source, str):
        if _glob.has_magic(source):
            matches = sorted(_glob.glob(source))
            if not matches:
                raise FileNotFoundError(f"no GRIB files matched glob {source!r}")
            return [(m, m) for m in matches]
        return [(source, source)]
    if isinstance(source, Sequence):
        if len(source) == 0:
            raise ValueError("source sequence must not be empty")
        if isinstance(source[0], (bytes, bytearray, memoryview)):
            return [("<chunks>", source)]
        out: list[tuple[str, Any]] = []
        for item in source:
            if isinstance(item, str) and _glob.has_magic(item):
                matches = sorted(_glob.glob(item))
                if not matches:
                    raise FileNotFoundError(f"no GRIB files matched glob {item!r}")
                out.extend((m, m) for m in matches)
            elif isinstance(item, _os.PathLike):
                p = _os.fspath(item)
                out.append((p, p))
            else:
                out.append((str(item), item))
        return out
    return [(source_display_label(source), source)]


def _check_grid_hash(
    grib_index: GribIndex,
    msg_indices: Sequence[int],
    expected_hash: str | None,
    *,
    source_label: str,
    lock_first: bool = False,
) -> str | None:
    if expected_hash is not None and expected_hash.strip().lower() == "auto":
        lock_first = True
        expected_norm: str | None = None
    elif expected_hash is not None:
        expected_norm = expected_hash.strip().lower()
    else:
        expected_norm = None

    if expected_norm is None and not lock_first:
        return None

    for idx in msg_indices:
        actual = grib_index.grid_hash(idx).strip().lower()
        if expected_norm is None:
            if lock_first:
                expected_norm = actual
            continue
        if actual != expected_norm:
            off = grib_index.msg_offset(idx)
            raise GridHashMismatchError(
                f"md5GridSection mismatch in {source_label} at msg_index={idx} (msgOffset={off}): "
                f"expected {expected_norm!r}, got {actual!r}",
                expected_hash=expected_norm,
                actual_hash=actual,
                source=source_label,
                msg_index=idx,
                msg_offset=off,
            )
    return expected_norm


def _message_valid_time_epoch(meta: Mapping[str, Any]) -> int | None:
    try:
        if "validityDate" in meta and "validityTime" in meta:
            return from_grib_date_time(meta, "validityDate", "validityTime")
    except (KeyError, ValueError, TypeError):
        pass
    try:
        base = from_grib_date_time(meta, "dataDate", "dataTime")
        step_h = from_grib_step(meta) if "endStep" in meta else 0.0
        return int(round(base + step_h * 3600.0))
    except (KeyError, ValueError, TypeError):
        return None


def _parse_query_epoch(val: Any) -> int:
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, np.datetime64):
        ts = val.astype("datetime64[s]").astype(np.int64)
        return int(ts)
    if isinstance(val, _dt.datetime):
        if val.tzinfo is not None:
            val = val.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        epoch = _dt.datetime(1970, 1, 1, 0, 0)
        return int(round((val - epoch).total_seconds()))
    if isinstance(val, str):
        dt = np.datetime64(val, "s")
        return int(dt.astype(np.int64))
    # pandas.Timestamp or datetime-like with .to_datetime64()
    to_dt64 = getattr(val, "to_datetime64", None)
    if callable(to_dt64):
        return int(np.datetime64(to_dt64(), "s").astype(np.int64))
    raise TypeError(f"unsupported time query value {val!r}")


def _parse_tolerance_seconds(tol: Any) -> int | None:
    if tol is None:
        return None
    if isinstance(tol, (int, float, np.integer, np.floating)):
        return int(round(float(tol)))
    if isinstance(tol, _dt.timedelta):
        return int(round(tol.total_seconds()))
    if isinstance(tol, np.timedelta64):
        return int(tol.astype("timedelta64[s]").astype(np.int64))
    total_sec = getattr(tol, "total_seconds", None)
    if callable(total_sec):
        return int(round(float(total_sec())))
    raise TypeError(f"unsupported time_tolerance {tol!r}")


class _DeferredGeoIndexProxy:
    """Lightweight GribIndex proxy preventing full global coordinate expansion during dataset metadata build."""

    def __init__(self, inner: GribIndex) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def grid_coordinates(self, index: int) -> dict[str, Any]:
        return {
            "kind": "reduced_1d",
            "latitudes": np.empty(0, dtype=np.float64),
            "longitudes": np.empty(0, dtype=np.float64),
        }


def _extract_polygon_single(
    source: Any,
    vertices: list[tuple[float, float]],
    *,
    filter_by_keys: Mapping[str, Any] | None,
    expected_grid_hash: str | None,
    np_dtype: np.dtype[Any],
    dtype_str: str,
    missing_value: float,
    read_keys_list: list[str],
    ignore_keys: Iterable[str],
    time_dims_tuple: tuple[str, ...],
    extra_coords: dict[str, str] | None,
    encode_cf: Sequence[str],
    squeeze: bool,
    errors: str,
    prefer_local: bool,
    definitions_path: Sequence[str] | None,
    cache_index: bool,
    decode_times: bool,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> tuple[Any, str | None]:
    import xarray as xr

    has_explicit_coords = clat is not None or clon is not None or coords is not None
    grib_index, source_label, filtered = _resolve_grib_index_source(
        source,
        filter_by_keys=filter_by_keys,
        read_keys_list=read_keys_list,
        ignore_keys=ignore_keys,
        time_dims_tuple=time_dims_tuple,
        extra_coords=extra_coords,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=(False if has_explicit_coords else cache_index),
        index_wrapper=_DeferredGeoIndexProxy,
    )
    _resolve_unstructured_coords(
        grib_index,
        clat=clat,
        clon=clon,
        coords=coords,
        fallback_source=(source if filter_by_keys else None),
        prefer_local=prefer_local,
        definitions_path=definitions_path,
    )

    _, variables, attributes, encoding = build_dataset_components(
        filtered,
        errors=errors,
        encode_cf=encode_cf,
        squeeze=squeeze,
        read_keys=read_keys_list,
        time_dims=time_dims_tuple,
        extra_coords=extra_coords,
        cache_geo_coords=False,
        values_dtype=np_dtype,
    )

    all_matched_ids = [
        msg_ids[0]
        for var in variables.values()
        if isinstance(var.data, GribxOnDiskArray)
        for msg_ids in var.data.field_id_index.values()
    ]
    locked_hash = _check_grid_hash(
        grib_index,
        all_matched_ids,
        expected_grid_hash,
        source_label=source_label,
        lock_first=True,
    )

    first_idx = filtered.first_index()
    plan = grib_index.plan_polygon_ranges(first_idx, vertices, include_coords=True)
    ranges = plan["ranges"]
    n_pts = int(plan["total_points"])
    alt_scan = bool(plan["apply_alternative_row_scan"])
    poly_lats = np.asarray(plan["latitudes"], dtype=np.float64)
    poly_lons = np.asarray(plan["longitudes"], dtype=np.float64)

    xr_vars: dict[str, xr.Variable] = {}
    for vname, var in variables.items():
        if vname in ("latitude", "longitude"):
            continue
        if isinstance(var.data, GribxOnDiskArray):
            arr_obj = var.data
            header_ndim = len(arr_obj.shape) - arr_obj.geo_ndim
            header_shape = arr_obj.shape[:header_ndim]
            matched = [
                (hdr_idx, msg_ids[0], grib_index.msg_offset(msg_ids[0]))
                for hdr_idx, msg_ids in arr_obj.field_id_index.items()
            ]
            # Decode in ascending msgOffset order for sequential I/O.
            matched_sorted = sorted(matched, key=lambda item: (item[2], item[1]))
            expected_fields = 1
            for d_len in header_shape:
                expected_fields *= d_len

            msg_indices = [m for _, m, _ in matched_sorted]
            extracted = grib_index.decode_ranges_batch(
                msg_indices,
                ranges,
                dtype=dtype_str,
                missing_value=float(missing_value),
                apply_alternative_row_scan=alt_scan,
            )
            if len(matched_sorted) == expected_fields and all(
                matched_sorted[i - 1][0] <= matched_sorted[i][0] for i in range(1, len(matched_sorted))
            ):
                out_arr = extracted.reshape(header_shape + (n_pts,))
            else:
                out_arr = np.full(
                    header_shape + (n_pts,),
                    fill_value=missing_value,
                    dtype=np_dtype,
                )
                for row_pos, (hdr_idx, _, _) in enumerate(matched_sorted):
                    if hdr_idx:
                        out_arr[hdr_idx] = extracted[row_pos]
                    else:
                        out_arr[...] = extracted[row_pos]
            out_dims = var.dimensions[:header_ndim] + ("points",)
            xr_vars[vname] = xr.Variable(out_dims, out_arr, var.attributes.copy())
        else:
            xr_vars[vname] = xr.Variable(var.dimensions, var.data, var.attributes.copy())

    xr_vars["latitude"] = xr.Variable(("points",), poly_lats, COORD_ATTRS["latitude"].copy())
    xr_vars["longitude"] = xr.Variable(("points",), poly_lons, COORD_ATTRS["longitude"].copy())

    decoded_vars, decoded_attrs, coord_names = xr.conventions.decode_cf_variables(
        xr_vars,
        attributes,
        mask_and_scale=True,
        decode_times=decode_times,
        concat_characters=True,
        decode_coords=True,
    )
    ds = xr.Dataset(decoded_vars, attrs=decoded_attrs)
    ds = ds.set_coords(coord_names.intersection(decoded_vars))
    ds.encoding = encoding
    return ds, locked_hash


def extract_polygon(
    source: Any,
    polygon: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    expected_grid_hash: str | None = None,
    dtype: Any = "float64",
    missing_value: float = float("nan"),
    read_keys: Iterable[str] = (),
    ignore_keys: Iterable[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
    squeeze: bool = True,
    errors: str = "warn",
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    decode_times: bool = True,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> Any:
    """Extract grid values inside a geographic polygon using pure-Rust ``RangeSpec`` planning and ``JumpPlan``.

    Supports antimeridian-crossing and pole-encircling polygons as well as native sparse
    planning on ``regular_ll``, ``regular_gg``, ``reduced_gg``, and ``healpix`` grids without
    expanding full global coordinate arrays.
    """
    import xarray as xr

    np_dtype, dtype_str = _resolve_dtype(dtype)
    vertices = _normalize_polygon(polygon)
    read_keys_list = list(read_keys)
    time_dims_tuple = tuple(time_dims)

    if not _is_multi_file_source(source):
        ds, _ = _extract_polygon_single(
            source,
            vertices,
            filter_by_keys=filter_by_keys,
            expected_grid_hash=expected_grid_hash,
            np_dtype=np_dtype,
            dtype_str=dtype_str,
            missing_value=missing_value,
            read_keys_list=read_keys_list,
            ignore_keys=ignore_keys,
            time_dims_tuple=time_dims_tuple,
            extra_coords=extra_coords,
            encode_cf=encode_cf,
            squeeze=squeeze,
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            cache_index=cache_index,
            decode_times=decode_times,
            clat=clat,
            clon=clon,
            coords=coords,
        )
        return ds

    sources = _resolve_sources(source)
    parts: list[Any] = []
    guard_hash = expected_grid_hash
    for _, src_item in sources:
        ds_part, part_hash = _extract_polygon_single(
            src_item,
            vertices,
            filter_by_keys=filter_by_keys,
            expected_grid_hash=guard_hash,
            np_dtype=np_dtype,
            dtype_str=dtype_str,
            missing_value=missing_value,
            read_keys_list=read_keys_list,
            ignore_keys=ignore_keys,
            time_dims_tuple=time_dims_tuple,
            extra_coords=extra_coords,
            encode_cf=encode_cf,
            squeeze=squeeze,
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            cache_index=cache_index,
            decode_times=decode_times,
            clat=clat,
            clon=clon,
            coords=coords,
        )
        if guard_hash is None:
            guard_hash = part_hash
        parts.append(ds_part)

    if len(parts) == 1:
        return parts[0]
    try:
        return xr.combine_by_coords(parts, combine_attrs="override")
    except Exception:
        return xr.concat(parts, dim="file", combine_attrs="override")


def _coalesce_range_tuples(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    items = [(int(s), int(rlen)) for s, rlen in ranges if int(rlen) > 0]
    if not items:
        return []
    items.sort(key=lambda t: t[0])
    out: list[list[int]] = [[items[0][0], items[0][1]]]
    for s, rlen in items[1:]:
        prev = out[-1]
        if s <= prev[0] + prev[1]:
            end = max(prev[0] + prev[1], s + rlen)
            prev[1] = end - prev[0]
        else:
            out.append([s, rlen])
    return [(s, rlen) for s, rlen in out]


def _expand_range_tuples(ranges: Sequence[tuple[int, int]]) -> list[int]:
    pts: list[int] = []
    for s, rlen in ranges:
        pts.extend(range(s, s + rlen))
    return pts


def _normalize_window_arg(window: float | tuple[float, float] | None) -> tuple[float, float] | None:
    if window is None:
        return None
    if isinstance(window, (int, float, np.integer, np.floating)):
        d = float(window)
        if d < 0.0:
            raise ValueError(f"window half-width must be non-negative, got {d}")
        return (d, d)
    if isinstance(window, Sequence) and len(window) == 2:
        dlat, dlon = float(window[0]), float(window[1])
        if dlat < 0.0 or dlon < 0.0:
            raise ValueError(f"window half-widths must be non-negative, got {(dlat, dlon)}")
        return (dlat, dlon)
    raise ValueError(f"window must be a float or (dlat, dlon) tuple, got {window!r}")


def extract_trajectory(
    source: Any,
    *,
    times: Sequence[Any] | None = None,
    levels: Sequence[Any] | None = None,
    lats: Sequence[float] | None = None,
    lons: Sequence[float] | None = None,
    waypoints: Sequence[Mapping[str, Any]] | None = None,
    window: float | tuple[float, float] | None = None,
    boxes: Sequence[tuple[float, float, float, float]] | None = None,
    polygons: Sequence[Any] | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    expected_grid_hash: str | None = None,
    dtype: Any = "float64",
    missing_value: float = float("nan"),
    time_tolerance: Any = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    decode_times: bool = True,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> Any:
    """4D moving-window trajectory extractor across GRIB messages and multi-file archives.

    Groups waypoints hitting the same ``(file, msg_index)`` and executes per-``(time, level)``
    moving spatial windows/boxes via :meth:`GribIndex.decode_moving_windows` in one parallel
    Rust pass per file using cached ``JumpPlan`` partial decodes.
    """
    import xarray as xr

    np_dtype, dtype_str = _resolve_dtype(dtype)
    win_tuple = _normalize_window_arg(window)
    tol_sec = _parse_tolerance_seconds(time_tolerance)

    if waypoints is not None:
        w_list = list(waypoints)
        n_obs = len(w_list)
        q_times = [wp.get("time") for wp in w_list] if any("time" in wp for wp in w_list) else None
        q_levels = [wp.get("level") for wp in w_list] if any("level" in wp for wp in w_list) else None
        q_lats = [float(wp["lat"]) for wp in w_list] if all("lat" in wp for wp in w_list) else None
        q_lons = [float(wp["lon"]) for wp in w_list] if all("lon" in wp for wp in w_list) else None
        if boxes is None and all("box" in wp for wp in w_list):
            boxes = [tuple(wp["box"]) for wp in w_list]
        if polygons is None and all("polygon" in wp for wp in w_list):
            polygons = [wp["polygon"] for wp in w_list]
    else:
        q_times = list(times) if times is not None else None
        q_levels = list(levels) if levels is not None else None
        q_lats = [float(x) for x in lats] if lats is not None else None
        q_lons = [float(x) for x in lons] if lons is not None else None
        counts = {len(seq) for seq in (q_times, q_levels, q_lats, q_lons, boxes, polygons) if seq is not None}
        if not counts:
            raise ValueError("extract_trajectory requires waypoint coordinates, boxes, or polygons")
        if len(counts) != 1:
            raise ValueError(
                f"trajectory input sequences must have equal length, got lengths {sorted(counts)}"
            )
        n_obs = next(iter(counts))

    if n_obs == 0:
        raise ValueError("extract_trajectory requires at least one waypoint")

    if boxes is not None:
        mode = "bbox"
    elif polygons is not None:
        mode = "polygon"
    elif win_tuple is not None:
        if q_lats is None or q_lons is None:
            raise ValueError("lats and lons are required when window is specified")
        mode = "window"
    else:
        if q_lats is None or q_lons is None:
            raise ValueError("lats and lons are required for point trajectory extraction")
        mode = "point"

    q_epochs: list[int | None] | None = (
        [_parse_query_epoch(t) if t is not None else None for t in q_times] if q_times is not None else None
    )
    q_levels_f: list[float | None] | None = (
        [float(lv) if lv is not None else None for lv in q_levels] if q_levels is not None else None
    )

    fbk = dict(filter_by_keys or {})
    fbk_pred = _compile_fbk_predicate(fbk) if fbk else None
    defs_list = defs_list_or_none(definitions_path)
    sources = _resolve_sources(source)

    # Scan each source sequentially (or reuse GribIndex), enforce grid hash, and index by (shortName, valid_epoch, level).
    # Keep track of open indices by file_idx; close file handles after decoding each file in one pass!
    var_names_seen: list[str] = []
    var_set: set[str] = set()
    # Map (file_idx, msg_idx) -> (short_name, valid_epoch, level, msg_offset, grid_hash)
    file_records: list[tuple[str, GribIndex, list[tuple[int, dict[str, Any], int | None, float | None]]]] = []
    guard_hash = expected_grid_hash

    for file_idx, (src_label, src_item) in enumerate(sources):
        gidx, already_filtered = _open_filtered_index(
            src_item,
            fbk=fbk,
            prefer_local=prefer_local,
            definitions_path=defs_list,
        )
        _resolve_unstructured_coords(
            gidx,
            clat=clat,
            clon=clon,
            coords=coords,
            fallback_source=(src_item if already_filtered else None),
            prefer_local=prefer_local,
            definitions_path=defs_list,
        )
        metas = gidx.metadata()
        matched_entries: list[tuple[int, dict[str, Any], int | None, float | None]] = []
        matched_ids: list[int] = []
        for m_i, meta in enumerate(metas):
            if fbk_pred is not None and not already_filtered and not fbk_pred(meta):
                continue
            matched_ids.append(m_i)
            v_ep = _message_valid_time_epoch(meta)
            lv_raw = meta.get("level")
            lv_f = float(lv_raw) if lv_raw is not None else None
            sn = str(meta.get("shortName", "var"))
            if sn not in var_set:
                var_set.add(sn)
                var_names_seen.append(sn)
            matched_entries.append((m_i, meta, v_ep, lv_f))

        if matched_ids:
            guard_hash = _check_grid_hash(
                gidx,
                matched_ids,
                guard_hash,
                source_label=src_label,
                lock_first=expected_grid_hash is not None,
            )
        file_records.append((src_label, gidx, matched_entries))

    if not var_names_seen:
        raise ValueError(f"no GRIB messages matched filter_by_keys={fbk!r}")

    # For each variable and each waypoint w, find the matching (file_idx, msg_idx)
    # Match structure: var_wp_target[vname][w] = (file_idx, msg_idx) | None
    var_wp_target: dict[str, list[tuple[int, int] | None]] = {vn: [None] * n_obs for vn in var_names_seen}

    # Single pass to group candidate messages per shortName
    candidates_by_var: dict[str, list[tuple[int, int, int | None, float | None]]] = {}
    for f_idx, (_, _, entries) in enumerate(file_records):
        for m_idx, meta, v_ep, lv_f in entries:
            candidates_by_var.setdefault(str(meta.get("shortName", "var")), []).append(
                (f_idx, m_idx, v_ep, lv_f)
            )

    for vn in var_names_seen:
        candidates = candidates_by_var.get(vn)
        if not candidates:
            continue

        by_epoch: dict[int, list[tuple[int, int, int, float | None]]] = {}
        for ord_i, (f_idx, m_idx, v_ep, lv_f) in enumerate(candidates):
            if v_ep is not None:
                by_epoch.setdefault(v_ep, []).append((ord_i, f_idx, m_idx, lv_f))
        sorted_epochs = sorted(by_epoch) if (tol_sec is not None and by_epoch) else []

        target_list = var_wp_target[vn]
        for w in range(n_obs):
            t_req = q_epochs[w] if q_epochs is not None else None
            l_req = q_levels_f[w] if q_levels_f is not None else None
            if t_req is not None:
                if tol_sec is None:
                    for _, f_idx, m_idx, lv_f in by_epoch.get(t_req, ()):
                        if l_req is None or (lv_f is not None and abs(lv_f - l_req) <= 1.0e-6):
                            target_list[w] = (f_idx, m_idx)
                            break
                else:
                    lo_i = bisect.bisect_left(sorted_epochs, t_req - tol_sec)
                    hi_i = bisect.bisect_right(sorted_epochs, t_req + tol_sec)
                    best_pair: tuple[int, int] | None = None
                    best_dt = 1 << 60
                    best_ord = 1 << 60
                    for e_pos in range(lo_i, hi_i):
                        ep = sorted_epochs[e_pos]
                        dt = abs(ep - t_req)
                        if dt > best_dt:
                            continue
                        for ord_i, f_idx, m_idx, lv_f in by_epoch[ep]:
                            if l_req is not None and (lv_f is None or abs(lv_f - l_req) > 1.0e-6):
                                continue
                            if dt < best_dt or ord_i < best_ord:
                                best_dt = dt
                                best_ord = ord_i
                                best_pair = (f_idx, m_idx)
                            break
                    if best_pair is not None:
                        target_list[w] = best_pair
            else:
                for f_idx, m_idx, _, lv_f in candidates:
                    if l_req is None or (lv_f is not None and abs(lv_f - l_req) <= 1.0e-6):
                        target_list[w] = (f_idx, m_idx)
                        break

    # Plan spatial ranges per (file_idx, msg_idx) grouped across all variables & waypoints!
    # Cache waypoint spatial plans by (md5GridSection, waypoint_idx) so multiple vars/times on the same grid reuse it.
    spatial_cache: dict[tuple[str, int], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}

    def _plan_for_wp(
        gidx: GribIndex, msg_idx: int, w: int
    ) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
        usable_hash = normalize_usable_grid_md5(gidx.grid_hash(msg_idx))
        ck = (usable_hash, w) if usable_hash is not None else None
        if ck is not None:
            cached = spatial_cache.get(ck)
            if cached is not None:
                return cached
        if mode == "point":
            assert q_lats is not None and q_lons is not None
            p_idx, p_lat, p_lon = gidx.nearest_point(msg_idx, q_lats[w], q_lons[w])
            res = (
                [(p_idx, 1)],
                np.array([p_lat], dtype=np.float64),
                np.array([p_lon], dtype=np.float64),
            )
        elif mode == "window":
            assert q_lats is not None and q_lons is not None and win_tuple is not None
            dlat, dlon = win_tuple
            plan = gidx.plan_bbox_ranges(
                msg_idx,
                max(-90.0, q_lats[w] - dlat),
                min(90.0, q_lats[w] + dlat),
                q_lons[w] - dlon,
                q_lons[w] + dlon,
                include_coords=True,
            )
            res = (
                list(plan["ranges"]),
                np.asarray(plan["latitudes"], dtype=np.float64),
                np.asarray(plan["longitudes"], dtype=np.float64),
            )
        elif mode == "bbox":
            assert boxes is not None
            b = boxes[w]
            plan = gidx.plan_bbox_ranges(
                msg_idx, float(b[0]), float(b[1]), float(b[2]), float(b[3]), include_coords=True
            )
            res = (
                list(plan["ranges"]),
                np.asarray(plan["latitudes"], dtype=np.float64),
                np.asarray(plan["longitudes"], dtype=np.float64),
            )
        else:
            assert polygons is not None
            verts = _normalize_polygon(polygons[w])
            plan = gidx.plan_polygon_ranges(msg_idx, verts, include_coords=True)
            res = (
                list(plan["ranges"]),
                np.asarray(plan["latitudes"], dtype=np.float64),
                np.asarray(plan["longitudes"], dtype=np.float64),
            )
        if ck is not None:
            spatial_cache[ck] = res
        return res

    # Group requests per file_idx -> msg_idx so each message is decoded AT MOST ONCE in one Rust pass!
    per_file_msgs: dict[int, dict[int, list[tuple[str, int]]]] = {}
    wp_spatial_info: dict[tuple[str, int], tuple[list[tuple[int, int]], np.ndarray, np.ndarray]] = {}

    for vn in var_names_seen:
        for w, target in enumerate(var_wp_target[vn]):
            if target is None:
                continue
            f_idx, m_idx = target
            _, gidx, _ = file_records[f_idx]
            wp_spatial_info[(vn, w)] = _plan_for_wp(gidx, m_idx, w)
            per_file_msgs.setdefault(f_idx, {}).setdefault(m_idx, []).append((vn, w))

    # Store decoded values per (vn, w)
    wp_values: dict[tuple[str, int], np.ndarray] = {}

    for f_idx in sorted(per_file_msgs):
        _, gidx, entries = file_records[f_idx]
        meta_by_msg = {m_i: meta for m_i, meta, _, _ in entries}
        msg_map = per_file_msgs[f_idx]
        # Order messages within file by msgOffset ascending
        ordered_msgs = sorted(msg_map.keys(), key=lambda m: gidx.msg_offset(m))
        req_ranges: list[list[tuple[int, int]]] = []
        req_expanded_pts: list[list[int]] = []
        alt_flags: list[bool] = []
        for m_idx in ordered_msgs:
            combined_ranges: list[tuple[int, int]] = []
            for vn, w in msg_map[m_idx]:
                combined_ranges.extend(wp_spatial_info[(vn, w)][0])
            coalesced = _coalesce_range_tuples(combined_ranges)
            req_ranges.append(coalesced)
            req_expanded_pts.append(_expand_range_tuples(coalesced))
            m_meta = meta_by_msg[m_idx]
            alt_flags.append(
                bool(m_meta.get("alternativeRowScanning", 0))
                and not bool(m_meta.get("PLPresent", 0))
                and m_meta.get("Ni") is not None
                and m_meta.get("Nj") is not None
            )

        # Partition by alt_scan flag (almost always all False or all True)
        for alt_val in (False, True):
            sub_positions = [p for p, f in enumerate(alt_flags) if f == alt_val]
            if not sub_positions:
                continue
            sub_msgs = [ordered_msgs[p] for p in sub_positions]
            sub_rngs = [req_ranges[p] for p in sub_positions]
            packed, lengths = gidx.decode_moving_windows(
                sub_msgs,
                sub_rngs,
                dtype=dtype_str,
                missing_value=float(missing_value),
                apply_alternative_row_scan=alt_val,
                expected_grid_hash=guard_hash,
            )
            offset = 0
            for pos_in_sub, p_idx in enumerate(sub_positions):
                m_idx = ordered_msgs[p_idx]
                row_len = int(lengths[pos_in_sub])
                row_vals = packed[offset : offset + row_len]
                offset += row_len
                flat_pts = req_expanded_pts[p_idx]
                if len(msg_map[m_idx]) == 1:
                    vn, w = msg_map[m_idx][0]
                    wp_values[(vn, w)] = np.asarray(row_vals, dtype=np_dtype).copy()
                else:
                    pt_to_pos = {pt: k for k, pt in enumerate(flat_pts)}
                    for vn, w in msg_map[m_idx]:
                        w_pts = _expand_range_tuples(wp_spatial_info[(vn, w)][0])
                        gather = [pt_to_pos[pt] for pt in w_pts]
                        wp_values[(vn, w)] = np.asarray(row_vals[gather], dtype=np_dtype)

    # Assemble Dataset
    xr_vars: dict[str, xr.Variable] = {}
    if mode == "point":
        out_lats = np.full(n_obs, np.nan, dtype=np.float64)
        out_lons = np.full(n_obs, np.nan, dtype=np.float64)
        for vn in var_names_seen:
            arr = np.full(n_obs, missing_value, dtype=np_dtype)
            for w in range(n_obs):
                if (vn, w) in wp_values and wp_values[(vn, w)].size > 0:
                    arr[w] = wp_values[(vn, w)][0]
                    _, wlats, wlons = wp_spatial_info[(vn, w)]
                    if np.isnan(out_lats[w]) and wlats.size > 0:
                        out_lats[w] = wlats[0]
                        out_lons[w] = wlons[0]
            xr_vars[vn] = xr.Variable(("obs",), arr)
        xr_vars["latitude"] = xr.Variable(("obs",), out_lats, COORD_ATTRS["latitude"].copy())
        xr_vars["longitude"] = xr.Variable(("obs",), out_lons, COORD_ATTRS["longitude"].copy())
    else:
        max_pts = max(
            (
                wp_spatial_info[(vn, w)][1].size
                for vn in var_names_seen
                for w in range(n_obs)
                if (vn, w) in wp_spatial_info
            ),
            default=0,
        )
        out_lats = np.full((n_obs, max_pts), np.nan, dtype=np.float64)
        out_lons = np.full((n_obs, max_pts), np.nan, dtype=np.float64)
        n_points_arr = np.zeros(n_obs, dtype=np.int64)
        for vn in var_names_seen:
            arr = np.full((n_obs, max_pts), missing_value, dtype=np_dtype)
            for w in range(n_obs):
                if (vn, w) in wp_values:
                    vals = wp_values[(vn, w)]
                    k = int(vals.size)
                    arr[w, :k] = vals
                    if n_points_arr[w] == 0 and k > 0:
                        _, wlats, wlons = wp_spatial_info[(vn, w)]
                        out_lats[w, :k] = wlats
                        out_lons[w, :k] = wlons
                        n_points_arr[w] = k
            xr_vars[vn] = xr.Variable(("obs", "point"), arr)
        xr_vars["latitude"] = xr.Variable(("obs", "point"), out_lats, COORD_ATTRS["latitude"].copy())
        xr_vars["longitude"] = xr.Variable(("obs", "point"), out_lons, COORD_ATTRS["longitude"].copy())
        xr_vars["n_points"] = xr.Variable(("obs",), n_points_arr)

    if q_lats is not None and q_lons is not None:
        xr_vars["target_lat"] = xr.Variable(("obs",), np.asarray(q_lats, dtype=np.float64))
        xr_vars["target_lon"] = xr.Variable(("obs",), np.asarray(q_lons, dtype=np.float64))
    if q_epochs is not None:
        if decode_times:
            t_arr = np.array(
                [np.datetime64(ep, "s") if ep is not None else np.datetime64("NaT") for ep in q_epochs],
                dtype="datetime64[ns]",
            )
            xr_vars["time"] = xr.Variable(("obs",), t_arr)
        else:
            if any(ep is None for ep in q_epochs):
                t_raw: np.ndarray = np.array(
                    [np.nan if ep is None else float(ep) for ep in q_epochs],
                    dtype=np.float64,
                )
            else:
                t_raw = np.asarray(q_epochs, dtype=np.int64)
            xr_vars["time"] = xr.Variable(
                ("obs",),
                t_raw,
                COORD_ATTRS["valid_time"].copy(),
            )
    if q_levels_f is not None:
        lv_arr = np.array([np.nan if v is None else v for v in q_levels_f], dtype=np.float64)
        xr_vars["level"] = xr.Variable(("obs",), lv_arr)

    ds = xr.Dataset(xr_vars)
    coord_keys = [
        k
        for k in ("latitude", "longitude", "n_points", "target_lat", "target_lon", "time", "level")
        if k in ds
    ]
    return ds.set_coords(coord_keys)


class ExtractionIterator:
    """Bounded-memory streaming extractor ordered strictly by ``(file, offset)`` across GRIB archives.

    Opens at most one file at a time, processes matched submessages in ascending ``msgOffset``
    batches of size ``batch_size``, validates ``md5GridSection`` when ``expected_grid_hash`` or
    ``lock_grid_hash`` is set, and releases each file handle before advancing.
    """

    def __init__(
        self,
        sources: Any,
        *,
        polygon: Any = None,
        bbox: tuple[float, float, float, float] | None = None,
        points: tuple[Sequence[float], Sequence[float]] | None = None,
        ranges: Sequence[tuple[int, int]] | None = None,
        filter_by_keys: Mapping[str, Any] | None = None,
        expected_grid_hash: str | None = None,
        lock_grid_hash: bool = False,
        batch_size: int | Literal["auto"] = 16,
        dtype: Any = "float64",
        missing_value: float = float("nan"),
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        clat: Any = None,
        clon: Any = None,
        coords: Any = None,
    ) -> None:
        if batch_size == "auto":
            self._batch_size_auto = True
            resolved_batch_size = 16
        else:
            if isinstance(batch_size, bool) or int(batch_size) < 1:
                raise ValueError(f"batch_size must be >= 1 or 'auto', got {batch_size}")
            self._batch_size_auto = False
            resolved_batch_size = int(batch_size)
        mode_count = sum(x is not None for x in (polygon, bbox, points, ranges))
        if mode_count != 1:
            raise ValueError("specify exactly one of polygon, bbox, points, or ranges")

        self._np_dtype, self._dtype_str = _resolve_dtype(dtype)
        self._sources = _resolve_sources(sources)
        self._polygon_verts = _normalize_polygon(polygon) if polygon is not None else None
        self._bbox = tuple(float(v) for v in bbox) if bbox is not None else None
        if points is not None:
            p_lats = [float(x) for x in points[0]]
            p_lons = [float(x) for x in points[1]]
            if len(p_lats) != len(p_lons):
                raise ValueError("points (lats, lons) must have matching lengths")
            self._points: tuple[list[float], list[float]] | None = (p_lats, p_lons)
        else:
            self._points = None
        self._explicit_ranges = [(int(s), int(rlen)) for s, rlen in ranges] if ranges is not None else None
        self._fbk = dict(filter_by_keys or {})
        self._expected_grid_hash = expected_grid_hash
        self._lock_grid_hash = lock_grid_hash
        self._batch_size = resolved_batch_size
        self._missing_value = float(missing_value)
        self._prefer_local = prefer_local
        self._defs_list = defs_list_or_none(definitions_path)
        self._clat = clat
        self._clon = clon
        self._coords = coords

    def _plan_for_grid(
        self, gidx: GribIndex, msg_idx: int, plan_cache: dict[str, dict[str, Any]]
    ) -> dict[str, Any]:
        usable_hash = normalize_usable_grid_md5(gidx.grid_hash(msg_idx))
        if usable_hash is not None:
            cached = plan_cache.get(usable_hash)
            if cached is not None:
                return cached

        if self._polygon_verts is not None:
            plan = gidx.plan_polygon_ranges(msg_idx, self._polygon_verts, include_coords=True)
        elif self._bbox is not None:
            lat0, lat1, lon0, lon1 = self._bbox
            plan = gidx.plan_bbox_ranges(msg_idx, lat0, lat1, lon0, lon1, include_coords=True)
        elif self._points is not None:
            q_lats, q_lons = self._points
            pt_indices: list[int] = []
            pt_lats: list[float] = []
            pt_lons: list[float] = []
            for qlat, qlon in zip(q_lats, q_lons):
                p_i, p_la, p_lo = gidx.nearest_point(msg_idx, qlat, qlon)
                pt_indices.append(p_i)
                pt_lats.append(p_la)
                pt_lons.append(p_lo)
            meta = gidx.meta_one(msg_idx)
            alt_scan = (
                bool(meta.get("alternativeRowScanning", 0))
                and not bool(meta.get("PLPresent", 0))
                and meta.get("Ni") is not None
                and meta.get("Nj") is not None
            )
            plan = {
                "point_indices": pt_indices,
                "ranges": _coalesce_range_tuples((p, 1) for p in pt_indices),
                "latitudes": np.asarray(pt_lats, dtype=np.float64),
                "longitudes": np.asarray(pt_lons, dtype=np.float64),
                "apply_alternative_row_scan": alt_scan,
            }
        else:
            assert self._explicit_ranges is not None
            meta = gidx.meta_one(msg_idx)
            alt_scan = (
                bool(meta.get("alternativeRowScanning", 0))
                and not bool(meta.get("PLPresent", 0))
                and meta.get("Ni") is not None
                and meta.get("Nj") is not None
            )
            plan = {
                "ranges": list(self._explicit_ranges),
                "latitudes": np.empty(0, dtype=np.float64),
                "longitudes": np.empty(0, dtype=np.float64),
                "apply_alternative_row_scan": alt_scan,
            }
        if usable_hash is not None:
            plan_cache[usable_hash] = plan
        return plan

    def _resolve_batch_size(
        self,
        gidx: GribIndex,
        matched: list[tuple[int, int, int, dict[str, Any]]],
        plan_cache: dict[str, dict[str, Any]],
    ) -> int:
        from .planner import current_resource_budget, plan_io_budget

        if not self._batch_size_auto and current_resource_budget() is None:
            return self._batch_size
        if not matched:
            return self._batch_size

        itemsize = max(1, int(self._np_dtype.itemsize))
        points_per_message = 0
        compressed_bytes_per_message = 0
        shared_mmap_bytes = 0
        extra_private_bytes = 0

        est_fn = getattr(gidx, "estimate_working_set_bytes", None)
        first_msg_idx = matched[0][2]
        if callable(est_fn):
            try:
                est = est_fn(indices=[first_msg_idx], dtype=self._dtype_str)
                points_per_message = max(0, int(est.get("decoded_bytes", 0)) // itemsize)
                compressed_bytes_per_message = max(0, int(est.get("compressed_bytes", 0)))
                shared_mmap_bytes = max(0, int(est.get("shared_mmap_bytes", 0)))
                extra_private_bytes = max(0, int(est.get("extra_private_bytes", 0)))
            except Exception:
                pass

        if points_per_message <= 0:
            meta0 = matched[0][3]
            raw_pts = meta0.get("numberOfDataPoints") or meta0.get("numberOfValues")
            if raw_pts is not None:
                points_per_message = max(0, int(raw_pts))
            elif meta0.get("Ni") is not None and meta0.get("Nj") is not None:
                points_per_message = max(0, int(meta0["Ni"]) * int(meta0["Nj"]))
            elif self._points is not None:
                points_per_message = len(self._points[0])
            elif self._explicit_ranges is not None:
                points_per_message = sum(rlen for _, rlen in self._explicit_ranges)
            else:
                pl = self._plan_for_grid(gidx, first_msg_idx, plan_cache)
                points_per_message = sum(rlen for _, rlen in pl["ranges"])

        try:
            plan = plan_io_budget(
                message_count=len(matched),
                points_per_message=points_per_message,
                itemsize=itemsize,
                compressed_bytes_per_message=compressed_bytes_per_message,
                shared_mmap_bytes=shared_mmap_bytes,
                extra_private_bytes=extra_private_bytes,
            )
            planned_bs = max(1, int(plan.get("extraction_batch_size") or self._batch_size))
        except (ImportError, AttributeError, RuntimeError):
            return self._batch_size

        if self._batch_size_auto:
            return planned_bs
        return max(1, min(self._batch_size, planned_bs))

    def iter_batches(self) -> Iterator[list[ExtractedRecord]]:
        """Yield lists of up to ``batch_size`` :class:`ExtractedRecord` objects in ``(file, offset)`` order."""
        guard_hash = self._expected_grid_hash
        lock_first = self._lock_grid_hash
        plan_cache: dict[str, dict[str, Any]] = {}

        fbk_pred = _compile_fbk_predicate(self._fbk) if self._fbk else None

        for file_idx, (src_label, src_item) in enumerate(self._sources):
            gidx, already_filtered = _open_filtered_index(
                src_item,
                fbk=self._fbk,
                prefer_local=self._prefer_local,
                definitions_path=self._defs_list,
            )
            _resolve_unstructured_coords(
                gidx,
                clat=self._clat,
                clon=self._clon,
                coords=self._coords,
                fallback_source=(src_item if already_filtered else None),
                prefer_local=self._prefer_local,
                definitions_path=self._defs_list,
            )

            try:
                metas = gidx.metadata()
                matched: list[tuple[int, int, int, dict[str, Any]]] = []
                for m_i, meta in enumerate(metas):
                    if fbk_pred is not None and not already_filtered and not fbk_pred(meta):
                        continue
                    matched.append(
                        (
                            int(meta.get("msgOffset", m_i)),
                            int(meta.get("subIndex", 0)),
                            m_i,
                            meta,
                        )
                    )
                # Strict (file, msgOffset, subIndex) order
                matched.sort(key=lambda item: (item[0], item[1], item[2]))
                eff_batch_size = self._resolve_batch_size(gidx, matched, plan_cache)

                for b_start in range(0, len(matched), eff_batch_size):
                    chunk = matched[b_start : b_start + eff_batch_size]
                    chunk_ids = [item[2] for item in chunk]
                    guard_hash = _check_grid_hash(
                        gidx,
                        chunk_ids,
                        guard_hash,
                        source_label=src_label,
                        lock_first=lock_first,
                    )

                    if self._points is not None:
                        # Group consecutive messages sharing an identical usable grid hash.
                        plans = [self._plan_for_grid(gidx, m_i, plan_cache) for m_i in chunk_ids]
                        out_batch: list[ExtractedRecord] = []
                        pos = 0
                        while pos < len(chunk):
                            gh = normalize_usable_grid_md5(gidx.grid_hash(chunk_ids[pos]))
                            end_pos = pos + 1
                            if gh is not None:
                                while (
                                    end_pos < len(chunk)
                                    and normalize_usable_grid_md5(gidx.grid_hash(chunk_ids[end_pos])) == gh
                                ):
                                    end_pos += 1
                            sub_ids = chunk_ids[pos:end_pos]
                            p0 = plans[pos]
                            arr2d = gidx.extract_points(
                                sub_ids,
                                p0["point_indices"],
                                dtype=self._dtype_str,
                                missing_value=self._missing_value,
                                apply_alternative_row_scan=bool(p0["apply_alternative_row_scan"]),
                            )
                            for k_sub, (m_off, sub_i, m_i, meta) in enumerate(chunk[pos:end_pos]):
                                out_batch.append(
                                    ExtractedRecord(
                                        file_index=file_idx,
                                        source=src_label,
                                        msg_index=m_i,
                                        sub_index=sub_i,
                                        msg_offset=m_off,
                                        short_name=str(meta.get("shortName", "var")),
                                        level=meta.get("level"),
                                        type_of_level=meta.get("typeOfLevel"),
                                        data_date=meta.get("dataDate"),
                                        data_time=meta.get("dataTime"),
                                        step=meta.get("endStep", meta.get("step")),
                                        valid_time_epoch=_message_valid_time_epoch(meta),
                                        md5_grid_section=str(meta.get("md5GridSection", "")),
                                        grid_type=str(meta.get("gridType", "")),
                                        values=np.asarray(arr2d[k_sub], dtype=self._np_dtype).copy(),
                                        latitudes=p0["latitudes"],
                                        longitudes=p0["longitudes"],
                                        ranges=tuple(p0["ranges"]),
                                        meta=meta,
                                    )
                                )
                            pos = end_pos
                        yield out_batch
                    else:
                        plans = [self._plan_for_grid(gidx, m_i, plan_cache) for m_i in chunk_ids]
                        alt_flags = [bool(p["apply_alternative_row_scan"]) for p in plans]
                        decoded_rows: list[np.ndarray | None] = [None] * len(chunk)
                        for alt_val in (False, True):
                            sub_pos = [p for p, f in enumerate(alt_flags) if f == alt_val]
                            if not sub_pos:
                                continue
                            sub_msgs = [chunk_ids[p] for p in sub_pos]
                            sub_rngs = [plans[p]["ranges"] for p in sub_pos]
                            packed, lengths = gidx.decode_moving_windows(
                                sub_msgs,
                                sub_rngs,
                                dtype=self._dtype_str,
                                missing_value=self._missing_value,
                                apply_alternative_row_scan=alt_val,
                                expected_grid_hash=guard_hash,
                            )
                            offset = 0
                            for s_k, p in enumerate(sub_pos):
                                rlen = int(lengths[s_k])
                                decoded_rows[p] = np.asarray(
                                    packed[offset : offset + rlen], dtype=self._np_dtype
                                ).copy()
                                offset += rlen

                        out_batch = []
                        for p, (m_off, sub_i, m_i, meta) in enumerate(chunk):
                            pl_p = plans[p]
                            vals_p = decoded_rows[p]
                            assert vals_p is not None
                            out_batch.append(
                                ExtractedRecord(
                                    file_index=file_idx,
                                    source=src_label,
                                    msg_index=m_i,
                                    sub_index=sub_i,
                                    msg_offset=m_off,
                                    short_name=str(meta.get("shortName", "var")),
                                    level=meta.get("level"),
                                    type_of_level=meta.get("typeOfLevel"),
                                    data_date=meta.get("dataDate"),
                                    data_time=meta.get("dataTime"),
                                    step=meta.get("endStep", meta.get("step")),
                                    valid_time_epoch=_message_valid_time_epoch(meta),
                                    md5_grid_section=str(meta.get("md5GridSection", "")),
                                    grid_type=str(meta.get("gridType", "")),
                                    values=vals_p,
                                    latitudes=np.asarray(pl_p["latitudes"], dtype=np.float64),
                                    longitudes=np.asarray(pl_p["longitudes"], dtype=np.float64),
                                    ranges=tuple((int(s), int(rlen)) for s, rlen in pl_p["ranges"]),
                                    meta=meta,
                                )
                            )
                        yield out_batch
            finally:
                if not isinstance(src_item, GribIndex):
                    del gidx

    def __iter__(self) -> Iterator[ExtractedRecord]:
        for batch in self.iter_batches():
            yield from batch


__all__ = [
    "ExtractedRecord",
    "ExtractionIterator",
    "GridHashMismatchError",
    "extract_polygon",
    "extract_trajectory",
]
