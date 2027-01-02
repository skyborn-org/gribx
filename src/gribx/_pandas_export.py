"""Lazy pandas DataFrame export helpers for :class:`gribx.FieldList`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .fieldlist import FieldList


def _load_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for FieldList.to_pandas(); install it with: pip install pandas"
        ) from exc
    return pd


def _normalize_columns(columns: str | Sequence[str] | None) -> list[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        return [columns]
    return [str(col) for col in columns]


def _nearest_point_index(lats: Any, lons: Any, latitude: float, longitude: float) -> int:
    """Return index of nearest finite spherical grid point using haversine distance."""
    import numpy as np

    t_lat_deg = float(latitude)
    t_lon_deg = float(longitude)
    if not math.isfinite(t_lat_deg) or not math.isfinite(t_lon_deg):
        raise ValueError(f"target latitude and longitude must be finite, got ({t_lat_deg}, {t_lon_deg})")

    lats_arr = np.asarray(lats, dtype=np.float64).ravel()
    lons_arr = np.asarray(lons, dtype=np.float64).ravel()
    if lats_arr.size != lons_arr.size:
        raise ValueError(
            f"latitude and longitude arrays must have the same size, got {lats_arr.size} and {lons_arr.size}"
        )
    if lats_arr.size == 0:
        raise ValueError("grid has zero points")

    finite = np.isfinite(lats_arr) & np.isfinite(lons_arr)
    if not np.any(finite):
        raise ValueError("grid has zero finite coordinates")
    if not np.all(finite):
        lats_arr = np.where(finite, lats_arr, np.nan)
        lons_arr = np.where(finite, lons_arr, np.nan)

    lat_rad = np.deg2rad(lats_arr)
    lon_rad = np.deg2rad(lons_arr)
    t_lat = math.radians(t_lat_deg)
    t_lon = math.radians(t_lon_deg)
    dlat = lat_rad - t_lat
    dlon = lon_rad - t_lon
    a = np.sin(dlat * 0.5) ** 2 + math.cos(t_lat) * np.cos(lat_rad) * np.sin(dlon * 0.5) ** 2
    return int(np.nanargmin(a))


def _is_heterogeneous_grid_error(exc: ValueError) -> bool:
    return "requires a uniform grid across all fields" in str(exc)


def _extract_nearest_point_columns(
    fieldlist: FieldList,
    target_lat: float,
    target_lon: float,
    *,
    np_dt: Any,
    rust_dt: str,
    needs_cast: bool,
    missing_value: float,
) -> tuple[Any, Any, Any]:
    """Resolve nearest finite grid point and partially decode values via Rust bindings."""
    import numpy as np

    from ._source import is_usable_grid_md5

    fieldlist._materialize_catalog_sources()
    shapes = fieldlist._resolve_entry_shapes()
    md5_rows = fieldlist._eval_keys_per_entry(("md5GridSection",), default=None)
    md5_vals = [row[0] for row in md5_rows]

    nearest_by_md5: dict[tuple[int, str], tuple[int, float, float]] = {}
    nearest_by_msg: dict[tuple[int, int], tuple[int, float, float]] = {}
    groups: dict[tuple[int, int, bool], tuple[Any, list[int], list[int], float, float]] = {}

    for pos, ((src_pos, msg_idx), sh, md5_val) in enumerate(zip(fieldlist._entries, shapes, md5_vals)):
        idx, grib_idx = fieldlist._sources[src_pos].resolve_handle(msg_idx)
        idx_key = id(idx)
        sig = str(md5_val) if is_usable_grid_md5(md5_val) else None
        md5_key = (idx_key, sig) if sig is not None else None
        if md5_key is not None and md5_key in nearest_by_md5:
            pt_idx, pt_lat, pt_lon = nearest_by_md5[md5_key]
        elif (idx_key, grib_idx) in nearest_by_msg:
            pt_idx, pt_lat, pt_lon = nearest_by_msg[(idx_key, grib_idx)]
        else:
            pt_idx, pt_lat, pt_lon = idx.nearest_point(grib_idx, target_lat, target_lon)
            if md5_key is not None:
                nearest_by_md5[md5_key] = (pt_idx, pt_lat, pt_lon)
            nearest_by_msg[(idx_key, grib_idx)] = (pt_idx, pt_lat, pt_lon)

        alt_scan = len(sh) == 2
        gkey = (idx_key, pt_idx, alt_scan)
        bucket = groups.get(gkey)
        if bucket is None:
            groups[gkey] = (idx, [pos], [grib_idx], pt_lat, pt_lon)
        else:
            bucket[1].append(pos)
            bucket[2].append(grib_idx)

    n_fields = len(fieldlist._entries)
    missing_f = float(missing_value)

    if len(groups) == 1:
        (_, g_pt_idx, alt_scan), (idx, _, msg_indices, pt_lat, pt_lon) = next(iter(groups.items()))
        vals = idx.extract_points(
            msg_indices,
            [g_pt_idx],
            dtype=rust_dt,
            missing_value=missing_f,
            apply_alternative_row_scan=alt_scan,
        )
        if needs_cast:
            vals = vals.astype(np_dt, copy=False)
        return (
            np.full(n_fields, pt_lat, dtype=np.float64),
            np.full(n_fields, pt_lon, dtype=np.float64),
            vals[:, 0],
        )

    lat_col = np.empty(n_fields, dtype=np.float64)
    lon_col = np.empty(n_fields, dtype=np.float64)
    val_col = np.empty(n_fields, dtype=np_dt)
    for (_, g_pt_idx, alt_scan), (idx, positions, msg_indices, pt_lat, pt_lon) in groups.items():
        vals = idx.extract_points(
            msg_indices,
            [g_pt_idx],
            dtype=rust_dt,
            missing_value=missing_f,
            apply_alternative_row_scan=alt_scan,
        )
        if needs_cast:
            vals = vals.astype(np_dt, copy=False)
        lat_col[positions] = pt_lat
        lon_col[positions] = pt_lon
        val_col[positions] = vals[:, 0]
    return lat_col, lon_col, val_col


def _resolve_field_datetimes(fieldlist: FieldList, pd: Any) -> Any:
    """Resolve per-field timestamps from ``valid_time`` (falling back to ``time``) without decoding payloads."""
    rows = fieldlist._eval_keys_per_entry(("valid_time", "time"), default=None)
    epochs = [vt if vt is not None else tm for vt, tm in rows]
    return pd.to_datetime(epochs, unit="s")


def fieldlist_to_pandas(
    fieldlist: FieldList,
    latitude: float | None = None,
    longitude: float | None = None,
    *,
    columns: str | Sequence[str] | None = None,
    include_datetime: bool = True,
    dtype: Any = "float64",
    missing_value: float = float("nan"),
    **kwargs: Any,
) -> Any:
    """Convert a ``FieldList`` (full grid or single nearest point) into a ``pandas.DataFrame``."""
    pd = _load_pandas()
    import numpy as np

    from .fieldlist import _normalize_dtype

    if (latitude is None) != (longitude is None):
        raise ValueError("both latitude and longitude must be specified together for point export")

    target_coords: tuple[float, float] | None = None
    if latitude is not None and longitude is not None:
        target_lat = float(latitude)
        target_lon = float(longitude)
        if not math.isfinite(target_lat) or not math.isfinite(target_lon):
            raise ValueError(
                f"target latitude and longitude must be finite, got ({target_lat}, {target_lon})"
            )
        target_coords = (target_lat, target_lon)

    np_dt, rust_dt, needs_cast = _normalize_dtype("float64" if dtype is None else dtype)

    extra_cols = _normalize_columns(columns)
    reserved = {"lat", "lon", "value"} | ({"datetime"} if include_datetime else set())
    meta_cols = [c for c in dict.fromkeys(extra_cols) if c not in reserved]

    n_fields = len(fieldlist)
    if n_fields == 0:
        empty_data: dict[str, Any] = {
            "lat": np.empty((0,), dtype=np.float64),
            "lon": np.empty((0,), dtype=np.float64),
            "value": np.empty((0,), dtype=np_dt),
        }
        if include_datetime:
            empty_data["datetime"] = pd.to_datetime([], unit="s")
        for col in meta_cols:
            empty_data[col] = []
        return pd.DataFrame(empty_data, **kwargs)

    datetimes = _resolve_field_datetimes(fieldlist, pd) if include_datetime else None
    meta_rows = fieldlist._eval_keys_per_entry(meta_cols, default=None) if meta_cols else None

    if target_coords is not None:
        lat_col, lon_col, val_col = _extract_nearest_point_columns(
            fieldlist,
            target_coords[0],
            target_coords[1],
            np_dt=np_dt,
            rust_dt=rust_dt,
            needs_cast=needs_cast,
            missing_value=missing_value,
        )
        data: dict[str, Any] = {"lat": lat_col, "lon": lon_col, "value": val_col}
        if include_datetime and datetimes is not None:
            data["datetime"] = datetimes
        if meta_rows is not None:
            for col_idx, col in enumerate(meta_cols):
                data[col] = [row[col_idx] for row in meta_rows]
        return pd.DataFrame(data, **kwargs)

    try:
        lats, lons = fieldlist.latlons(flatten=True)
    except ValueError as exc:
        if not _is_heterogeneous_grid_error(exc):
            raise
        lat_parts: list[Any] = []
        lon_parts: list[Any] = []
        val_parts: list[Any] = []
        count_list: list[int] = []
        for field in fieldlist:
            f_lats, f_lons = field.latlons()
            flat_lats = f_lats.ravel()
            flat_lons = f_lons.ravel()
            f_vals = field.to_numpy(dtype=np_dt, missing_value=missing_value, flatten=True)
            lat_parts.append(flat_lats)
            lon_parts.append(flat_lons)
            val_parts.append(f_vals)
            count_list.append(int(flat_lats.size))
        lat_col = np.concatenate(lat_parts)
        lon_col = np.concatenate(lon_parts)
        val_col = np.concatenate(val_parts)
        counts = np.asarray(count_list, dtype=np.int64)
    else:
        vals_2d = fieldlist.to_numpy(dtype=np_dt, missing_value=missing_value, flatten=True)
        n_pts = int(lats.size)
        lat_col = np.tile(lats, n_fields)
        lon_col = np.tile(lons, n_fields)
        val_col = vals_2d.ravel()
        counts = np.full(n_fields, n_pts, dtype=np.int64)

    data = {"lat": lat_col, "lon": lon_col, "value": val_col}
    if include_datetime and datetimes is not None:
        data["datetime"] = datetimes.repeat(counts)
    if meta_rows is not None:
        for col_idx, col in enumerate(meta_cols):
            expanded: list[Any] = []
            for row, cnt in zip(meta_rows, counts):
                expanded.extend([row[col_idx]] * int(cnt))
            data[col] = expanded
    return pd.DataFrame(data, **kwargs)
