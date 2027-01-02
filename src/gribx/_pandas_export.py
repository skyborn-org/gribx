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
    """Return index of nearest spherical grid point using haversine distance."""
    import numpy as np

    lat_rad = np.deg2rad(lats)
    lon_rad = np.deg2rad(lons)
    t_lat = math.radians(float(latitude))
    t_lon = math.radians(float(longitude))
    dlat = lat_rad - t_lat
    dlon = lon_rad - t_lon
    a = np.sin(dlat * 0.5) ** 2 + math.cos(t_lat) * np.cos(lat_rad) * np.sin(dlon * 0.5) ** 2
    return int(np.argmin(a))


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

    if (latitude is None) != (longitude is None):
        raise ValueError("both latitude and longitude must be specified together for point export")

    extra_cols = _normalize_columns(columns)
    reserved = {"lat", "lon", "value"} | ({"datetime"} if include_datetime else set())
    meta_cols = [c for c in dict.fromkeys(extra_cols) if c not in reserved]

    n_fields = len(fieldlist)
    if n_fields == 0:
        empty_data: dict[str, Any] = {
            "lat": np.empty((0,), dtype=np.float64),
            "lon": np.empty((0,), dtype=np.float64),
            "value": np.empty((0,), dtype=np.dtype("float64" if dtype is None else dtype)),
        }
        if include_datetime:
            empty_data["datetime"] = pd.to_datetime([], unit="s")
        for col in meta_cols:
            empty_data[col] = []
        return pd.DataFrame(empty_data, **kwargs)

    datetimes = _resolve_field_datetimes(fieldlist, pd) if include_datetime else None
    meta_rows = fieldlist._eval_keys_per_entry(meta_cols, default=None) if meta_cols else None

    if latitude is not None and longitude is not None:
        target_lat = float(latitude)
        target_lon = float(longitude)
        try:
            lats, lons = fieldlist.latlons(flatten=True)
            pt_idx = _nearest_point_index(lats, lons, target_lat, target_lon)
            vals_2d = fieldlist.to_numpy(dtype=dtype, missing_value=missing_value, flatten=True)
            lat_col = np.full(n_fields, float(lats[pt_idx]), dtype=np.float64)
            lon_col = np.full(n_fields, float(lons[pt_idx]), dtype=np.float64)
            val_col = vals_2d[:, pt_idx]
        except ValueError:
            lat_list: list[float] = []
            lon_list: list[float] = []
            val_list: list[Any] = []
            for field in fieldlist:
                f_lats, f_lons = field.latlons()
                flat_lats = f_lats.ravel()
                flat_lons = f_lons.ravel()
                pt_idx = _nearest_point_index(flat_lats, flat_lons, target_lat, target_lon)
                f_vals = field.to_numpy(dtype=dtype, missing_value=missing_value, flatten=True)
                lat_list.append(float(flat_lats[pt_idx]))
                lon_list.append(float(flat_lons[pt_idx]))
                val_list.append(f_vals[pt_idx])
            lat_col = np.asarray(lat_list, dtype=np.float64)
            lon_col = np.asarray(lon_list, dtype=np.float64)
            val_col = np.asarray(val_list, dtype=np.dtype("float64" if dtype is None else dtype))

        data: dict[str, Any] = {"lat": lat_col, "lon": lon_col, "value": val_col}
        if include_datetime and datetimes is not None:
            data["datetime"] = datetimes
        if meta_rows is not None:
            for col_idx, col in enumerate(meta_cols):
                data[col] = [row[col_idx] for row in meta_rows]
        return pd.DataFrame(data, **kwargs)

    try:
        lats, lons = fieldlist.latlons(flatten=True)
        vals_2d = fieldlist.to_numpy(dtype=dtype, missing_value=missing_value, flatten=True)
        n_pts = int(lats.size)
        lat_col = np.tile(lats, n_fields)
        lon_col = np.tile(lons, n_fields)
        val_col = vals_2d.ravel()
        counts = np.full(n_fields, n_pts, dtype=np.int64)
    except ValueError:
        lat_parts: list[Any] = []
        lon_parts: list[Any] = []
        val_parts: list[Any] = []
        count_list: list[int] = []
        for field in fieldlist:
            f_lats, f_lons = field.latlons()
            flat_lats = f_lats.ravel()
            flat_lons = f_lons.ravel()
            f_vals = field.to_numpy(dtype=dtype, missing_value=missing_value, flatten=True)
            lat_parts.append(flat_lats)
            lon_parts.append(flat_lons)
            val_parts.append(f_vals)
            count_list.append(int(flat_lats.size))
        lat_col = np.concatenate(lat_parts)
        lon_col = np.concatenate(lon_parts)
        val_col = np.concatenate(val_parts)
        counts = np.asarray(count_list, dtype=np.int64)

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
