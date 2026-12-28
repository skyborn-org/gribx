"""Pure-Rust GRIB2 encoding and xarray-to-GRIB2 writer for gribx."""

from __future__ import annotations

import datetime
import itertools
import logging
import math
import os
import sys
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from . import (
    JumpInfo,
    encode_grib2_message,
    lookup_grib2_param,
    write_grib2_messages,
)

if TYPE_CHECKING:
    import xarray as xr

try:
    from ._gribx_rs import (
        _RustGribWriter,
        probe_file_metadata as _probe_file_metadata,
        write_grib_from_template_file as _write_grib_from_template_file,
    )
except ImportError:  # pragma: no cover
    _RustGribWriter = None  # type: ignore[assignment,misc]
    _probe_file_metadata = None  # type: ignore[assignment]
    _write_grib_from_template_file = None  # type: ignore[assignment]


def _import_xarray():
    import xarray as xr

    return xr

sys.dont_write_bytecode = True

LOG = logging.getLogger(__name__)

_KNOWN_LEVEL_COORDS = (
    "isobaricInhPa",
    "isobaricInPa",
    "heightAboveGround",
    "heightAboveGroundLayer",
    "heightAboveSea",
    "heightAboveSeaLayer",
    "hybrid",
    "hybridLayer",
    "hybridHeight",
    "generalVertical",
    "generalVerticalLayer",
    "depthBelowLand",
    "depthBelowLandLayer",
    "depthBelowSea",
    "depthBelowSeaLayer",
    "oceanModel",
    "oceanModelLayer",
    "snowLayer",
    "soilLayer",
    "seaIceLayer",
    "theta",
    "thetaLayer",
    "sigma",
    "sigmaLayer",
    "surface",
    "meanSea",
    "tropopause",
    "atmosphere",
    "entireAtmosphere",
    "nominalTop",
    "isothermZero",
    "potentialVorticity",
    "cloudBase",
    "cloudTop",
    "maxWind",
    "isobaricLayer",
    "level",
)

_LEVEL_ALIASES: dict[str, str] = {
    "plev": "isobaricInhPa",
    "pressure": "isobaricInhPa",
    "height": "heightAboveGround",
}

_CF_TO_SHORTNAME: dict[str, str] = {
    "t2m": "2t",
    "d2m": "2d",
    "u10": "10u",
    "v10": "10v",
    "si10": "10si",
}

_DEFAULT_LEVEL_FOR_VAR: dict[str, tuple[str, int]] = {
    "2t": ("heightAboveGround", 2),
    "t2m": ("heightAboveGround", 2),
    "2d": ("heightAboveGround", 2),
    "d2m": ("heightAboveGround", 2),
    "2r": ("heightAboveGround", 2),
    "10u": ("heightAboveGround", 10),
    "u10": ("heightAboveGround", 10),
    "10v": ("heightAboveGround", 10),
    "v10": ("heightAboveGround", 10),
    "10si": ("heightAboveGround", 10),
    "10fg": ("heightAboveGround", 10),
}

_IGNORED_GRIB_ATTRS = frozenset(
    {
        "edition",
        "missingValue",
        "md5GridSection",
        "numberOfPoints",
        "msgOffset",
        "msgLen",
        "subIndex",
        "dataRepresentationTemplateNumber",
        "packingType",
        "bitsPerValue",
        "decimalScaleFactor",
        "precision",
        "units",
        "name",
        "cfName",
        "centreDescription",
        "gridDefinitionDescription",
        "MTG2Switch",
        "datasetForLocal",
    }
)

_UNSET = object()
_STAT_STEP_TYPES = (
    "accum",
    "avg",
    "max",
    "min",
    "diff",
    "rms",
    "sd",
    "cov",
    "ratio",
    "sdiff",
    "stdanom",
    "sum",
)
_PACKING_META_KEYS = ("packingType", "bitsPerValue", "decimalScaleFactor", "precision")


_WAVE_EXTENDED_PDTS = frozenset({99, 100, 101, 102, 103, 104})
_WAVE_DIM_CANDIDATES = (
    "directionNumber",
    "waveDirectionNumber",
    "direction",
    "frequencyNumber",
    "waveFrequencyNumber",
    "frequency",
)
_FLOAT_PDT_TO_NUM = {
    4.52: 52,
    4.99: 99,
    4.101: 101,
    4.102: 102,
    4.103: 103,
    4.104: 104,
}
_EXTENDED_ROUTE_KEYS = frozenset(
    {
        "quantizeBits",
        "quantize_bits",
        "quantizeMode",
        "quantize_mode",
        "numThreads",
        "num_threads",
        "wavefrontBytes",
        "wavefront_bytes",
        "waveSpectra",
        "wave_spectra",
        "wavePeriodRange",
        "wave_period_range",
    }
)


def _normalize_value(value: Any) -> Any:
    """Convert NumPy scalars/arrays/mappings into plain Python types for PyO3 dict extraction."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_normalize_value(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _normalize_value(v) for k, v in value.items() if v is not None}
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate an explicit integer >= 1 (rejecting bools and <= 0)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer, got bool ({value!r})")
    iv = int(value)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return iv


def _normalize_pdt_arg(raw_pdt: Any) -> int:
    """Normalize a GRIB2 PDT specification and reject reserved WMO PDT 4.52."""
    if isinstance(raw_pdt, (bool, np.bool_)):
        raise ValueError(f"pdt cannot be a boolean ({raw_pdt!r})")
    if isinstance(raw_pdt, (int, np.integer)):
        pdt_num = int(raw_pdt)
    elif isinstance(raw_pdt, str):
        text = raw_pdt.strip()
        if text.startswith("4."):
            text = text[2:]
        pdt_num = int(text)
    elif isinstance(raw_pdt, (float, np.floating)):
        fv = float(raw_pdt)
        matched = None
        for known_f, known_i in _FLOAT_PDT_TO_NUM.items():
            if abs(fv - known_f) < 1e-9:
                matched = known_i
                break
        if matched is None:
            raise ValueError(
                f"ambiguous or unsupported float pdt={raw_pdt!r}; pass an integer (e.g. 99, 100) "
                "or string (e.g. '4.99', '4.100')"
            )
        pdt_num = matched
    else:
        raise ValueError(f"unsupported pdt type {type(raw_pdt).__name__}: {raw_pdt!r}")

    if pdt_num == 52:
        raise ValueError(
            "GRIB2 Product Definition Template 4.52 is reserved/undefined in WMO GRIB2 Table 4.0 "
            "and ecCodes; use PDT 4.99 (explicit bins, deterministic), 4.100 (explicit bins, "
            "ensemble), 4.101 (formula, deterministic), 4.102 (formula, ensemble), or "
            "4.103/4.104 (wave period range)"
        )
    if pdt_num < 0 or pdt_num > 65535:
        raise ValueError(f"productDefinitionTemplateNumber {pdt_num} out of u16 range")
    return pdt_num


def _normalize_quantize_args(
    quantize_bits: Any = None,
    quantize_mode: Any = None,
) -> dict[str, Any]:
    """Validate and normalize mantissa quantization options."""
    out: dict[str, Any] = {}
    if quantize_bits is not None:
        qb = _validate_positive_int(quantize_bits, "quantize_bits")
        if qb > 52:
            raise ValueError(
                f"quantize_bits={qb} exceeds IEEE-754 mantissa width (1..=23 for float32, 1..=52 for float64)"
            )
        out["quantizeBits"] = qb
    if quantize_mode is not None:
        mode_str = str(quantize_mode).strip()
        if mode_str.lower() not in {"round", "round_nearest_even", "round-nearest-even", "nearest", "truncate", "trunc"}:
            raise ValueError(
                f"unsupported quantize_mode={quantize_mode!r}; expected 'round' or 'truncate'"
            )
        out["quantizeMode"] = mode_str
    return out


def _apply_extra_grib_controls(
    target: dict[str, Any],
    *,
    pdt: Any = None,
    grid_type: str | None = None,
    wave_spectra: Mapping[str, Any] | None = None,
    quantize_bits: int | None = None,
    quantize_mode: str | None = None,
    num_threads: int | None = None,
    wavefront_bytes: int | None = None,
) -> None:
    """Validate and normalize #195/#196 controls on ``target`` in place."""
    if pdt is not None:
        target.pop("pdt", None)
        target["productDefinitionTemplateNumber"] = _normalize_pdt_arg(pdt)
    elif "pdt" in target:
        target["productDefinitionTemplateNumber"] = _normalize_pdt_arg(target.pop("pdt"))
    elif "productDefinitionTemplateNumber" in target:
        target["productDefinitionTemplateNumber"] = _normalize_pdt_arg(
            target["productDefinitionTemplateNumber"]
        )

    if grid_type is not None:
        target["gridType"] = str(grid_type)

    if wave_spectra is not None:
        if not isinstance(wave_spectra, Mapping):
            raise TypeError(
                f"wave_spectra must be a mapping, got {type(wave_spectra).__name__}"
            )
        target.pop("wave_spectra", None)
        target["waveSpectra"] = _normalize_value(wave_spectra)
    elif "wave_spectra" in target:
        ws_raw = target.pop("wave_spectra")
        if not isinstance(ws_raw, Mapping):
            raise TypeError(f"wave_spectra must be a mapping, got {type(ws_raw).__name__}")
        target["waveSpectra"] = _normalize_value(ws_raw)

    qb_eff = (
        quantize_bits
        if quantize_bits is not None
        else target.pop("quantize_bits", target.get("quantizeBits"))
    )
    qm_eff = (
        quantize_mode
        if quantize_mode is not None
        else target.pop("quantize_mode", target.get("quantizeMode"))
    )
    target.update(_normalize_quantize_args(qb_eff, qm_eff))

    if num_threads is not None:
        target.pop("num_threads", None)
        target["numThreads"] = _validate_positive_int(num_threads, "num_threads")
    elif "num_threads" in target:
        target["numThreads"] = _validate_positive_int(target.pop("num_threads"), "num_threads")
    elif "numThreads" in target:
        target["numThreads"] = _validate_positive_int(target["numThreads"], "numThreads")

    if wavefront_bytes is not None:
        target.pop("wavefront_bytes", None)
        target["wavefrontBytes"] = _validate_positive_int(wavefront_bytes, "wavefront_bytes")
    elif "wavefront_bytes" in target:
        target["wavefrontBytes"] = _validate_positive_int(
            target.pop("wavefront_bytes"), "wavefront_bytes"
        )
    elif "wavefrontBytes" in target:
        target["wavefrontBytes"] = _validate_positive_int(
            target["wavefrontBytes"], "wavefrontBytes"
        )


def _needs_grib_writer_route(
    grib_keys: Mapping[str, Any],
    key_overrides: Mapping[str, Any] | None,
    *,
    pdt: Any = None,
    wave_spectra: Any = None,
    quantize_bits: Any = None,
    quantize_mode: Any = None,
    num_threads: Any = None,
    wavefront_bytes: Any = None,
    global_meta: Mapping[str, Any] | None = None,
    selected_items: Sequence[tuple[str, xr.DataArray]] = (),
) -> bool:
    """Return True when ``to_grib`` must route through ``GribWriter`` (#195/#196 controls)."""
    if any(
        x is not None
        for x in (pdt, wave_spectra, quantize_bits, quantize_mode, num_threads, wavefront_bytes)
    ):
        return True
    meta_sources: list[Mapping[str, Any]] = [
        src for src in (global_meta, grib_keys, key_overrides) if src
    ]
    for _, da in selected_items:
        if any(c in da.dims or c in da.coords for c in _WAVE_DIM_CANDIDATES):
            return True
        da_meta = _extract_grib_attrs(da.attrs)
        if da_meta:
            meta_sources.append(da_meta)
    for src in meta_sources:
        if any(k in src for k in _EXTENDED_ROUTE_KEYS):
            return True
        raw_pdt = src.get("productDefinitionTemplateNumber", src.get("pdt"))
        if raw_pdt is not None and _normalize_pdt_arg(raw_pdt) in _WAVE_EXTENDED_PDTS:
            return True
    return False


def _extract_grib_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Extract ``GRIB_*`` metadata keys, stripping the ``GRIB_`` prefix."""
    out: dict[str, Any] = {}
    for key, val in attrs.items():
        if not key.startswith("GRIB_"):
            continue
        grib_key = key[5:]
        if grib_key in _IGNORED_GRIB_ATTRS or val is None:
            continue
        out[grib_key] = _normalize_value(val)
    return out


def _to_datetime(value: Any) -> datetime.datetime:
    """Convert scalar coordinate timestamp to naive UTC ``datetime.datetime``."""
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("cannot encode NaT time coordinate to GRIB2")
        secs = int(value.astype("datetime64[s]").astype("int64"))
        return datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=secs)
    if hasattr(value, "year") and hasattr(value, "month") and hasattr(value, "day"):
        return datetime.datetime(
            int(value.year),
            int(value.month),
            int(value.day),
            int(getattr(value, "hour", 0)),
            int(getattr(value, "minute", 0)),
            int(getattr(value, "second", 0)),
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        return datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=float(value))
    raise TypeError(f"unsupported time coordinate value {value!r}")


def _to_step_units_and_value(value: Any, units_hint: str | None = None) -> tuple[int, int]:
    """Convert a forecast step coordinate value into GRIB2 ``(stepUnits, stepValue)``."""
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            raise ValueError("cannot encode NaT step coordinate to GRIB2")
        total_seconds = int(round(float(value / np.timedelta64(1, "s"))))
    elif isinstance(value, datetime.timedelta):
        total_seconds = int(round(value.total_seconds()))
    elif isinstance(value, (int, float, np.integer, np.floating)):
        hint = (units_hint or "hours").lower()
        val_f = float(value)
        if "second" in hint:
            total_seconds = int(round(val_f))
        elif "minute" in hint:
            total_seconds = int(round(val_f * 60.0))
        else:
            total_seconds = int(round(val_f * 3600.0))
    else:
        raise TypeError(f"unsupported step coordinate value {value!r}")

    if total_seconds % 3600 == 0:
        return 1, total_seconds // 3600
    if total_seconds % 60 == 0:
        return 0, total_seconds // 60
    return 13, total_seconds


def _detect_spatial_dims(da: xr.DataArray) -> tuple[tuple[str, ...], str]:
    """Return ``(spatial_dims, grid_layout_kind)`` for ``da``."""
    dims = set(da.dims)
    if {"latitude", "longitude"}.issubset(dims):
        return ("latitude", "longitude"), "latlon"
    if {"lat", "lon"}.issubset(dims):
        return ("lat", "lon"), "latlon"
    if {"y", "x"}.issubset(dims):
        return ("y", "x"), "yx"
    if {"radial", "bin"}.issubset(dims):
        return ("radial", "bin"), "radial_bin"
    if {"vertical", "horizontal"}.issubset(dims):
        return ("vertical", "horizontal"), "cross_section"
    if {"time_step", "horizontal"}.issubset(dims):
        return ("time_step", "horizontal"), "hovmoller"
    if {"time_step", "vertical"}.issubset(dims):
        return ("time_step", "vertical"), "time_section"
    if "values" in dims:
        return ("values",), "values"
    raise ValueError(
        f"cannot infer spatial dimensions for variable {da.name!r} with dims {da.dims!r}"
    )


def _infer_lon_scan(lons: np.ndarray) -> tuple[int, float]:
    """Infer ``(iScansNegatively, iDirectionIncrementInDegrees)`` from 1D longitudes."""
    if lons.size <= 1:
        return 0, 0.0
    diffs = np.diff(lons)
    if np.all(diffs > 0):
        return 0, float(np.mean(diffs))
    if np.all(diffs < 0):
        return 1, float(np.mean(-diffs))
    diffs_pos = np.where(diffs < -180.0, diffs + 360.0, diffs)
    if np.all(diffs_pos > 0):
        return 0, float(np.mean(diffs_pos))
    diffs_neg = np.where(diffs > 180.0, diffs - 360.0, diffs)
    return 1, float(np.mean(-diffs_neg))


_PROJECTED_FIRST_CORNER_GRIDS = frozenset(
    {
        "lambert",
        "lambert_lam",
        "mercator",
        "mercator_lam",
        "polar_stereographic",
        "polar_stereographic_lam",
        "lambert_azimuthal_equal_area",
        "laea",
        "albers",
        "transverse_mercator",
        "equatorial_azimuthal_equidistant",
    }
)
_PROJECTED_LAST_CORNER_GRIDS = frozenset({"mercator", "mercator_lam"})


def _normalize_grib2_lon(lon: float) -> float:
    """Normalize a finite longitude in degrees to WMO GRIB2 ``[0.0, 360.0)``."""
    norm = float(lon) % 360.0
    if norm == 360.0 or norm == 0.0:
        return 0.0
    return norm


def _find_2d_coord(
    da: xr.DataArray,
    candidates: tuple[str, ...],
    y_dim: str,
    x_dim: str,
) -> xr.DataArray | None:
    """Return the first 2D coordinate in ``candidates`` spanning ``{y_dim, x_dim}``."""
    target_dims = {y_dim, x_dim}
    for name in candidates:
        if name in da.coords:
            coord = da.coords[name]
            if coord.ndim == 2 and set(coord.dims) == target_dims:
                return coord
    return None


def _extract_2d_corners(
    lat_coord: xr.DataArray,
    lon_coord: xr.DataArray,
    y_dim: str,
    x_dim: str,
    *,
    need_last: bool,
) -> tuple[float, float, float | None, float | None]:
    """Extract ``(lat_first, lon_first, lat_last, lon_last)`` in O(1).

    In-memory NumPy coordinates are indexed directly without copying; Dask-backed
    coordinates are batched into a single ``dask.compute(...)`` scheduler call.
    """
    values: list[float | None] = [None, None, None, None]
    dask_slots: list[tuple[int, Any]] = []

    for coord_idx, coord in enumerate((lat_coord, lon_coord)):
        raw_data = getattr(getattr(coord, "variable", None), "_data", None)
        if isinstance(raw_data, np.ndarray):
            values[coord_idx] = float(raw_data[0, 0])
            if need_last:
                y_axis = coord.dims.index(y_dim)
                x_axis = coord.dims.index(x_dim)
                idx_last = [0, 0]
                idx_last[y_axis] = -1
                idx_last[x_axis] = -1
                values[2 + coord_idx] = float(raw_data[tuple(idx_last)])
            continue

        slices = [(coord_idx, coord.isel({y_dim: 0, x_dim: 0}))]
        if need_last:
            slices.append((2 + coord_idx, coord.isel({y_dim: -1, x_dim: -1})))

        for slot_idx, sl in slices:
            data_obj = sl.data
            if hasattr(data_obj, "__dask_graph__"):
                dask_slots.append((slot_idx, data_obj))
            else:
                values[slot_idx] = float(sl.values)

    if dask_slots:
        import dask

        computed = dask.compute(*(obj for _, obj in dask_slots))
        for (slot_idx, _), val in zip(dask_slots, computed):
            values[slot_idx] = float(val)

    return values[0], values[1], values[2], values[3]  # type: ignore[return-value]


def _geo_to_rotated_latlon(
    geo_lat: float,
    geo_lon: float,
    south_pole_lat: float,
    south_pole_lon: float,
    angle_of_rotation: float = 0.0,
) -> tuple[float, float]:
    """Invert spherical unrotation from geographic ``(lat, lon)`` to rotated ``(lat, lon)``."""
    lat_rad = math.radians(geo_lat)
    lon_rad = math.radians(geo_lon + angle_of_rotation)
    cos_lat = math.cos(lat_rad)
    x = math.cos(lon_rad) * cos_lat
    y = math.sin(lon_rad) * cos_lat
    z = math.sin(lat_rad)

    t = math.radians(-(90.0 + south_pole_lat))
    o = math.radians(-south_pole_lon)
    sin_t = math.sin(t)
    cos_t = math.cos(t)
    sin_o = math.sin(o)
    cos_o = math.cos(o)

    x_rot_z = cos_o * x - sin_o * y
    yd = sin_o * x + cos_o * y
    xd = cos_t * x_rot_z - sin_t * z
    zd = max(-1.0, min(1.0, sin_t * x_rot_z + cos_t * z))

    rlat = math.degrees(math.asin(zd))
    rlon = math.degrees(math.atan2(yd, xd))
    return rlat, _normalize_grib2_lon(rlon)


def _populate_yx_projected_corners(
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
    ny: int,
    nx: int,
    meta: dict[str, Any],
) -> None:
    """Derive GRIB2 Section 3 corner lat/lon in O(1) from 2D ``(y, x)`` coordinates."""
    if ny <= 0 or nx <= 0:
        return
    grid_type = str(meta.get("gridType", "")).strip()
    is_rotated = grid_type == "rotated_ll"
    if not is_rotated and grid_type not in _PROJECTED_FIRST_CORNER_GRIDS:
        return

    if is_rotated:
        need_last = True
        if (
            "latitudeOfSouthernPoleInDegrees" not in meta
            or "longitudeOfSouthernPoleInDegrees" not in meta
        ):
            return
        try:
            sp_lat = float(meta["latitudeOfSouthernPoleInDegrees"])
            sp_lon = float(meta["longitudeOfSouthernPoleInDegrees"])
            angle = float(meta.get("angleOfRotationInDegrees", 0.0))
        except (TypeError, ValueError):
            return
        if not (math.isfinite(sp_lat) and math.isfinite(sp_lon) and math.isfinite(angle)):
            return
        if (
            "latitudeOfFirstGridPointInDegrees" in meta
            and "longitudeOfFirstGridPointInDegrees" in meta
            and "latitudeOfLastGridPointInDegrees" in meta
            and "longitudeOfLastGridPointInDegrees" in meta
            and "jScansPositively" in meta
        ):
            return
    else:
        need_last = grid_type in _PROJECTED_LAST_CORNER_GRIDS
        has_first = (
            "latitudeOfFirstGridPointInDegrees" in meta
            and "longitudeOfFirstGridPointInDegrees" in meta
        )
        has_last = (
            "latitudeOfLastGridPointInDegrees" in meta
            and "longitudeOfLastGridPointInDegrees" in meta
        )
        if has_first and (not need_last or has_last):
            return

    lat_coord = _find_2d_coord(da, ("latitude", "lat"), y_dim, x_dim)
    lon_coord = _find_2d_coord(da, ("longitude", "lon"), y_dim, x_dim)
    if lat_coord is None or lon_coord is None:
        return

    try:
        lat_first, lon_first, lat_last, lon_last = _extract_2d_corners(
            lat_coord, lon_coord, y_dim, x_dim, need_last=need_last
        )
    except (TypeError, ValueError):
        return

    if not (math.isfinite(lat_first) and math.isfinite(lon_first)):
        return
    if need_last and (
        lat_last is None
        or lon_last is None
        or not (math.isfinite(lat_last) and math.isfinite(lon_last))
    ):
        return

    if is_rotated:
        assert lat_last is not None and lon_last is not None
        rlat_first, rlon_first = _geo_to_rotated_latlon(
            lat_first, lon_first, sp_lat, sp_lon, angle
        )
        rlat_last, rlon_last = _geo_to_rotated_latlon(
            lat_last, lon_last, sp_lat, sp_lon, angle
        )
        if not (
            math.isfinite(rlat_first)
            and math.isfinite(rlon_first)
            and math.isfinite(rlat_last)
            and math.isfinite(rlon_last)
        ):
            return
        meta.setdefault("latitudeOfFirstGridPointInDegrees", rlat_first)
        meta.setdefault("longitudeOfFirstGridPointInDegrees", rlon_first)
        meta.setdefault("latitudeOfLastGridPointInDegrees", rlat_last)
        meta.setdefault("longitudeOfLastGridPointInDegrees", rlon_last)
        meta.setdefault("jScansPositively", 1 if (ny > 1 and rlat_last > rlat_first) else 0)
        return

    meta.setdefault("latitudeOfFirstGridPointInDegrees", lat_first)
    meta.setdefault("longitudeOfFirstGridPointInDegrees", _normalize_grib2_lon(lon_first))
    if need_last:
        assert lat_last is not None and lon_last is not None
        meta.setdefault("latitudeOfLastGridPointInDegrees", lat_last)
        meta.setdefault("longitudeOfLastGridPointInDegrees", _normalize_grib2_lon(lon_last))


def _populate_yx_projected_spacing(
    da: xr.DataArray,
    y_dim: str,
    x_dim: str,
    nx: int,
    ny: int,
    meta: dict[str, Any],
) -> None:
    """Populate projected grid spacing / bounds from 1D ``x``/``y`` metric coords when omitted."""
    grid_type = str(meta.get("gridType", "")).strip()
    if grid_type not in _PROJECTED_FIRST_CORNER_GRIDS or grid_type == "rotated_ll":
        return
    if x_dim not in da.coords or y_dim not in da.coords:
        return
    xc = da.coords[x_dim]
    yc = da.coords[y_dim]
    if xc.ndim != 1 or yc.ndim != 1:
        return
    if not (np.issubdtype(xc.dtype, np.number) and np.issubdtype(yc.dtype, np.number)):
        return
    x_units = str(xc.attrs.get("units", "")).strip().lower()
    y_units = str(yc.attrs.get("units", "")).strip().lower()
    if any(u.startswith("deg") for u in (x_units, y_units)):
        return
    x_scale = 1000.0 if x_units in ("km", "kilometre", "kilometer", "kilometres", "kilometers") else 1.0
    y_scale = 1000.0 if y_units in ("km", "kilometre", "kilometer", "kilometres", "kilometers") else 1.0
    xv = np.asarray(xc.values, dtype=np.float64) * x_scale
    yv = np.asarray(yc.values, dtype=np.float64) * y_scale
    if xv.size >= 2 and np.all(np.isfinite(xv)):
        dx = float(np.mean(np.abs(np.diff(xv))))
        if grid_type == "transverse_mercator":
            meta.setdefault("DiInMetres", dx)
            if "X1InGridLengths" not in meta and "X1InMetres" not in meta:
                meta["X1InGridLengths"] = float(xv[0])
            if "X2InGridLengths" not in meta and "X2InMetres" not in meta:
                meta["X2InGridLengths"] = float(xv[-1])
        elif grid_type in ("mercator", "mercator_lam"):
            meta.setdefault("DiInMetres", dx)
            meta.setdefault("DxInMetres", dx)
        else:
            meta.setdefault("DxInMetres", dx)
    if yv.size >= 2 and np.all(np.isfinite(yv)):
        dy = float(np.mean(np.abs(np.diff(yv))))
        if grid_type == "transverse_mercator":
            meta.setdefault("DjInMetres", dy)
            if "Y1InGridLengths" not in meta and "Y1InMetres" not in meta:
                meta["Y1InGridLengths"] = float(yv[0])
            if "Y2InGridLengths" not in meta and "Y2InMetres" not in meta:
                meta["Y2InGridLengths"] = float(yv[-1])
        elif grid_type in ("mercator", "mercator_lam"):
            meta.setdefault("DjInMetres", dy)
            meta.setdefault("DyInMetres", dy)
        else:
            meta.setdefault("DyInMetres", dy)


def _parse_cf_grid_mapping_names(raw: Any) -> list[str]:
    """Extract CF-1.8 ``grid_mapping`` variable name(s) from a variable's attribute."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    text = raw.strip()
    if ":" not in text:
        return [text]
    names: list[str] = []
    tokens = text.split()
    for tok in tokens:
        if tok.endswith(":"):
            cand = tok[:-1].strip()
            if cand:
                names.append(cand)
        elif ":" in tok:
            cand = tok.split(":", 1)[0].strip()
            if cand:
                names.append(cand)
    return names


def _find_cf_grid_mapping_var(
    da: xr.DataArray,
    ds: xr.Dataset | None = None,
) -> tuple[str, xr.DataArray, bool] | None:
    """Locate a CF ``grid_mapping`` variable in ``da.coords`` or ``ds``, returning ``(name, var, is_explicit)``."""
    explicit = _parse_cf_grid_mapping_names(da.attrs.get("grid_mapping"))
    explicit_set = set(explicit)
    candidates = explicit if "crs" in explicit_set else [*explicit, "crs"]
    for name in candidates:
        if name in da.coords:
            return name, da.coords[name], name in explicit_set
        if ds is not None:
            if name in ds.coords:
                return name, ds.coords[name], name in explicit_set
            if name in ds.data_vars:
                return name, ds.data_vars[name], name in explicit_set
    return None


def _infer_grib_meta_from_cf_grid_mapping(da: xr.DataArray, meta: dict[str, Any]) -> None:
    """Populate missing GRIB2 Section 3 metadata from a CF ``grid_mapping`` variable."""
    if "gridType" in meta:
        return
    found = _find_cf_grid_mapping_var(da)
    crs_var = found[1] if found is not None else None
    if crs_var is None or not isinstance(crs_var.attrs, Mapping):
        return
    gm = crs_var.attrs
    gname = str(gm.get("grid_mapping_name") or "").strip()
    if not gname:
        return

    if gname == "latitude_longitude":
        meta.setdefault("gridType", "regular_ll")
    elif gname == "rotated_latitude_longitude":
        meta.setdefault("gridType", "rotated_ll")
        if gm.get("grid_north_pole_latitude") is not None:
            meta.setdefault("latitudeOfSouthernPoleInDegrees", -float(gm["grid_north_pole_latitude"]))
        if gm.get("grid_north_pole_longitude") is not None:
            sp_lon = ((float(gm["grid_north_pole_longitude"]) - 180.0) % 360.0)
            meta.setdefault("longitudeOfSouthernPoleInDegrees", sp_lon)
        meta.setdefault("angleOfRotationInDegrees", float(gm.get("north_pole_grid_longitude") or 0.0))
    elif gname == "lambert_conformal_conic":
        meta.setdefault("gridType", "lambert")
        sp = gm.get("standard_parallel")
        if isinstance(sp, (list, tuple, np.ndarray)) and len(sp) >= 2:
            meta.setdefault("Latin1InDegrees", float(sp[0]))
            meta.setdefault("Latin2InDegrees", float(sp[1]))
        elif sp is not None:
            meta.setdefault("Latin1InDegrees", float(sp))
            meta.setdefault("Latin2InDegrees", float(sp))
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("LaDInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_central_meridian") is not None:
            meta.setdefault("LoVInDegrees", _normalize_grib2_lon(float(gm["longitude_of_central_meridian"])))
    elif gname == "polar_stereographic":
        meta.setdefault("gridType", "polar_stereographic")
        if gm.get("standard_parallel") is not None:
            meta.setdefault("LaDInDegrees", float(gm["standard_parallel"]))
        if gm.get("straight_vertical_longitude_from_pole") is not None:
            meta.setdefault("LoVInDegrees", _normalize_grib2_lon(float(gm["straight_vertical_longitude_from_pole"])))
        lat0 = gm.get("latitude_of_projection_origin")
        if lat0 is not None and float(lat0) < 0.0:
            meta.setdefault("projectionCentreFlag", 128)
    elif gname == "mercator":
        meta.setdefault("gridType", "mercator")
        if gm.get("standard_parallel") is not None:
            meta.setdefault("LaDInDegrees", float(gm["standard_parallel"]))
        if gm.get("longitude_of_projection_origin") is not None:
            meta.setdefault("orientationOfTheGridInDegrees", _normalize_grib2_lon(float(gm["longitude_of_projection_origin"])))
    elif gname == "lambert_azimuthal_equal_area":
        meta.setdefault("gridType", "lambert_azimuthal_equal_area")
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("standardParallelInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_projection_origin") is not None:
            meta.setdefault("centralLongitudeInDegrees", float(gm["longitude_of_projection_origin"]))
    elif gname == "albers_conical_equal_area":
        meta.setdefault("gridType", "albers")
        sp = gm.get("standard_parallel")
        if isinstance(sp, (list, tuple, np.ndarray)) and len(sp) >= 2:
            meta.setdefault("Latin1InDegrees", float(sp[0]))
            meta.setdefault("Latin2InDegrees", float(sp[1]))
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("LaDInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_central_meridian") is not None:
            meta.setdefault("LoVInDegrees", _normalize_grib2_lon(float(gm["longitude_of_central_meridian"])))
    elif gname == "transverse_mercator":
        meta.setdefault("gridType", "transverse_mercator")
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("latitudeOfReferencePointInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_central_meridian") is not None:
            meta.setdefault("longitudeOfReferencePointInDegrees", float(gm["longitude_of_central_meridian"]))
        if gm.get("scale_factor_at_central_meridian") is not None:
            meta.setdefault("scaleFactorAtReferencePoint", float(gm["scale_factor_at_central_meridian"]))
        if gm.get("false_easting") is not None:
            meta.setdefault("XRInMetres", float(gm["false_easting"]))
        if gm.get("false_northing") is not None:
            meta.setdefault("YRInMetres", float(gm["false_northing"]))
    elif gname == "azimuthal_equidistant":
        meta.setdefault("gridType", "equatorial_azimuthal_equidistant")
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("latitudeOfFirstGridPointInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_projection_origin") is not None:
            meta.setdefault("longitudeOfFirstGridPointInDegrees", _normalize_grib2_lon(float(gm["longitude_of_projection_origin"])))
    elif gname in ("geostationary", "vertical_perspective", "orthographic"):
        meta.setdefault("gridType", "space_view")
        if gm.get("latitude_of_projection_origin") is not None:
            meta.setdefault("LapInDegrees", float(gm["latitude_of_projection_origin"]))
        if gm.get("longitude_of_projection_origin") is not None:
            meta.setdefault("LopInDegrees", float(gm["longitude_of_projection_origin"]))
        if gname == "orthographic":
            meta.setdefault("NrInRadiusOfEarth", float("inf"))
        elif gm.get("perspective_point_height") is not None:
            r_eq = float(gm.get("earth_radius") or gm.get("semi_major_axis") or 6_371_229.0)
            if r_eq > 0.0:
                meta.setdefault("NrInRadiusOfEarth", 1.0 + float(gm["perspective_point_height"]) / r_eq)
    elif gname == "healpix":
        meta.setdefault("gridType", "healpix")
        if gm.get("healpix_nside") is not None:
            meta.setdefault("Nside", int(gm["healpix_nside"]))
        if gm.get("indexing_scheme") is not None:
            meta.setdefault("orderingConvention", str(gm["indexing_scheme"]))

    if "shapeOfTheEarth" not in meta:
        if gm.get("semi_major_axis") is not None and gm.get("semi_minor_axis") is not None:
            a = float(gm["semi_major_axis"])
            b = float(gm["semi_minor_axis"])
            if abs(a - 6_378_137.0) < 1.0 and abs(b - 6_356_752.314) < 1.0:
                meta["shapeOfTheEarth"] = 4
            else:
                meta["shapeOfTheEarth"] = 7
                meta.setdefault("earthMajorAxisInMetres", a)
                meta.setdefault("earthMinorAxisInMetres", b)
        elif gm.get("earth_radius") is not None:
            r = float(gm["earth_radius"])
            if abs(r - 6_371_229.0) < 1.0:
                meta["shapeOfTheEarth"] = 6
            elif abs(r - 6_367_470.0) < 1.0:
                meta["shapeOfTheEarth"] = 0
            elif abs(r - 695_990_000.0) < 1.0:
                meta["shapeOfTheEarth"] = 11
            else:
                meta["shapeOfTheEarth"] = 1
                meta.setdefault("earthRadiusInMetres", r)


def _populate_spatial_meta(
    da: xr.DataArray,
    spatial_dims: tuple[str, ...],
    layout_kind: str,
    meta: dict[str, Any],
) -> None:
    """Populate Section 3 grid metadata from ``da`` coordinates and attributes."""
    if layout_kind == "latlon":
        lat_dim, lon_dim = spatial_dims
        ny = int(da.sizes[lat_dim])
        nx = int(da.sizes[lon_dim])
        meta["Nx"] = nx
        meta["Ni"] = nx
        meta["Ny"] = ny
        meta["Nj"] = ny

        if lat_dim in da.coords and lon_dim in da.coords:
            lats = np.asarray(da.coords[lat_dim].values, dtype=np.float64)
            lons = np.asarray(da.coords[lon_dim].values, dtype=np.float64)
            meta["latitudeOfFirstGridPointInDegrees"] = float(lats[0])
            meta["latitudeOfLastGridPointInDegrees"] = float(lats[-1])
            meta["longitudeOfFirstGridPointInDegrees"] = float(lons[0])
            meta["longitudeOfLastGridPointInDegrees"] = float(lons[-1])
            if ny > 1:
                meta["jScansPositively"] = 1 if lats[-1] > lats[0] else 0
            else:
                meta.setdefault("jScansPositively", 0)
            i_neg, di = _infer_lon_scan(lons)
            meta["iScansNegatively"] = i_neg
            if nx > 1:
                meta["iDirectionIncrementInDegrees"] = di

            if "gridType" not in meta:
                is_uniform = ny < 3 or bool(
                    np.allclose(np.diff(lats), lats[1] - lats[0], rtol=0.0, atol=1e-4)
                )
                if (
                    not is_uniform
                    and ny >= 4
                    and ny % 2 == 0
                    and bool(np.allclose(lats, -lats[::-1], rtol=0.0, atol=1e-3))
                ):
                    meta["gridType"] = "regular_gg"
                    meta.setdefault("N", ny // 2)
                else:
                    meta["gridType"] = "regular_ll"

            if meta.get("gridType") == "regular_ll" and ny > 1:
                meta["jDirectionIncrementInDegrees"] = float(np.mean(np.abs(np.diff(lats))))
            elif meta.get("gridType") == "regular_gg":
                meta.setdefault("N", ny // 2)
        else:
            meta.setdefault("gridType", "regular_ll")

    elif layout_kind == "values":
        if "gridType" not in meta and "pl" in meta:
            meta["gridType"] = "reduced_gg"
        if (
            meta.get("gridType")
            in (
                "reduced_gg",
                "reduced_rotated_gg",
                "reduced_stretched_gg",
                "reduced_stretched_rotated_gg",
            )
            and "pl" in meta
        ):
            pl = [int(x) for x in meta["pl"]]
            meta["pl"] = pl
            meta.setdefault("N", len(pl) // 2)
            meta.setdefault("Ny", len(pl))
            meta.setdefault("Nj", len(pl))
            if "latitude" in da.coords and da.coords["latitude"].size > 0:
                lats_1d = np.asarray(da.coords["latitude"].values, dtype=np.float64)
                meta.setdefault("latitudeOfFirstGridPointInDegrees", float(lats_1d[0]))
                meta.setdefault("latitudeOfLastGridPointInDegrees", float(lats_1d[-1]))
                meta.setdefault("jScansPositively", 1 if lats_1d[-1] > lats_1d[0] else 0)
        elif meta.get("gridType") == "healpix":
            if "Nside" not in meta and "N" not in meta:
                meta["Nside"] = _infer_healpix_nside(
                    int(da.sizes["values"]), f"1D 'values' variable {da.name!r}"
                )
        elif meta.get("gridType") in ("unstructured_grid", "triangular_grid", "irregular_latlon"):
            meta.setdefault("numberOfPoints", int(da.sizes["values"]))
            if meta.get("gridType") == "irregular_latlon":
                n_pts = int(da.sizes["values"])
                if "latitude" in da.coords and da.coords["latitude"].size == n_pts:
                    meta.setdefault(
                        "latitudes",
                        np.asarray(da.coords["latitude"].values, dtype=np.float64).tolist(),
                    )
                if "longitude" in da.coords and da.coords["longitude"].size == n_pts:
                    meta.setdefault(
                        "longitudes",
                        np.asarray(da.coords["longitude"].values, dtype=np.float64).tolist(),
                    )
        elif meta.get("gridType") in (
            "sh",
            "rotated_sh",
            "stretched_sh",
            "stretched_rotated_sh",
            "mercator_bf",
            "polar_stereographic_bf",
            "lambert_bf",
        ):
            meta.setdefault("numberOfPoints", int(da.sizes["values"]))
        elif "gridType" not in meta:
            raise ValueError(
                f"1D 'values' variable {da.name!r} requires 'gridType' and grid metadata (e.g. 'pl' or 'healpix')"
            )

    elif layout_kind == "radial_bin":
        nr = int(da.sizes["radial"])
        nb = int(da.sizes["bin"])
        meta.setdefault("Nr", nr)
        meta.setdefault("numberOfRadials", nr)
        meta.setdefault("Nb", nb)
        meta.setdefault("numberOfDataBinsAlongRadials", nb)
        meta.setdefault("numberOfPoints", nr * nb)
        meta.setdefault("gridType", "azimuth_range")
        if "range" in da.coords and da.coords["range"].size >= 2:
            ranges = np.asarray(da.coords["range"].values, dtype=np.float64)
            dx = float(np.mean(np.diff(ranges)))
            meta.setdefault("Dx", dx)
            meta.setdefault("Dstart", max(0.0, float(ranges[0]) - 0.5 * dx))
        if "azimuth" in da.coords and da.coords["azimuth"].size == nr:
            meta.setdefault(
                "azimuths",
                np.asarray(da.coords["azimuth"].values, dtype=np.float64).tolist(),
            )

    elif layout_kind == "cross_section":
        nv = int(da.sizes["vertical"])
        nh = int(da.sizes["horizontal"])
        meta.setdefault("numberOfHorizontalPoints", nh)
        meta.setdefault("numberOfVerticalPoints", nv)
        meta.setdefault("numberOfPoints", nv * nh)
        meta.setdefault("gridType", "cross_section")
        if "vertical" in da.coords and da.coords["vertical"].size == nv and np.issubdtype(da.coords["vertical"].dtype, np.number):
            meta.setdefault("verticalCoordinate", 0)
            meta.setdefault(
                "verticalCoords",
                np.asarray(da.coords["vertical"].values, dtype=np.float64).tolist(),
            )

    elif layout_kind == "hovmoller":
        nt = int(da.sizes["time_step"])
        nh = int(da.sizes["horizontal"])
        meta.setdefault("numberOfHorizontalPoints", nh)
        meta.setdefault("numberOfTimeSteps", nt)
        meta.setdefault("numberOfPoints", nt * nh)
        meta.setdefault("gridType", "Hovmoller")

    elif layout_kind == "time_section":
        nt = int(da.sizes["time_step"])
        nv = int(da.sizes["vertical"])
        meta.setdefault("numberOfTimeSteps", nt)
        meta.setdefault("numberOfVerticalPoints", nv)
        meta.setdefault("numberOfPoints", nt * nv)
        meta.setdefault("gridType", "time_section")
        if "vertical" in da.coords and da.coords["vertical"].size == nv and np.issubdtype(da.coords["vertical"].dtype, np.number):
            meta.setdefault("verticalCoordinate", 0)
            meta.setdefault(
                "verticalCoords",
                np.asarray(da.coords["vertical"].values, dtype=np.float64).tolist(),
            )

    elif layout_kind == "yx":
        y_dim, x_dim = spatial_dims
        ny = int(da.sizes[y_dim])
        nx = int(da.sizes[x_dim])
        meta["Nx"] = nx
        meta["Ni"] = nx
        meta["Ny"] = ny
        meta["Nj"] = ny
        if "gridType" not in meta:
            raise ValueError(
                f"2D ('y', 'x') variable {da.name!r} requires 'GRIB_gridType' or grib_keys['gridType']"
            )
        _populate_yx_projected_corners(da, y_dim, x_dim, ny, nx, meta)
        _populate_yx_projected_spacing(da, y_dim, x_dim, nx, ny, meta)

    # Arrays coming from xarray are already un-alternated and row-major.
    meta["jPointsAreConsecutive"] = 0
    meta["alternativeRowScanning"] = 0


def _find_vertical_coord(da: xr.DataArray, meta: dict[str, Any]) -> tuple[str | None, str]:
    """Find vertical coordinate name (dim or scalar coord) and its GRIB ``typeOfLevel``."""
    hint_tol = meta.get("typeOfLevel")
    if isinstance(hint_tol, str) and hint_tol in da.coords:
        return hint_tol, hint_tol

    for candidate in _KNOWN_LEVEL_COORDS:
        if candidate in da.dims:
            tol = hint_tol if isinstance(hint_tol, str) else ("surface" if candidate == "level" else candidate)
            return candidate, tol
    for alias, mapped in _LEVEL_ALIASES.items():
        if alias in da.dims:
            units = str(da.coords[alias].attrs.get("units", "")).lower() if alias in da.coords else ""
            if mapped == "isobaricInhPa" and units == "pa":
                return alias, "isobaricInPa"
            return alias, hint_tol if isinstance(hint_tol, str) else mapped

    for candidate in _KNOWN_LEVEL_COORDS:
        if candidate in da.coords and da.coords[candidate].ndim <= 1:
            tol = hint_tol if isinstance(hint_tol, str) else ("surface" if candidate == "level" else candidate)
            return candidate, tol
    for alias, mapped in _LEVEL_ALIASES.items():
        if alias in da.coords and da.coords[alias].ndim <= 1:
            units = str(da.coords[alias].attrs.get("units", "")).lower()
            if mapped == "isobaricInhPa" and units == "pa":
                return alias, "isobaricInPa"
            return alias, hint_tol if isinstance(hint_tol, str) else mapped

    return None, hint_tol if isinstance(hint_tol, str) else "surface"


def _infer_healpix_nside(npts: int, context: str) -> int:
    if npts < 12 or npts % 12 != 0:
        raise ValueError(f"HEALPix {context} length {npts} must equal 12 * Nside^2")
    nside = math.isqrt(npts // 12)
    if 12 * nside * nside != npts:
        raise ValueError(f"HEALPix {context} length {npts} must equal 12 * Nside^2")
    return nside


def _validate_fallback_and_packing(packing: str, fallback: str) -> bool:
    """Validate ``fallback``; all supported packings (including ``grid_jpeg``) encode natively in Rust."""
    _ = packing
    if fallback not in ("none", "eccodes"):
        raise ValueError(f"unsupported fallback {fallback!r}, expected 'none' or 'eccodes'")
    return False


def _resolve_param_triplet(
    var_name: str,
    meta: dict[str, Any],
    *,
    has_template: bool,
    definitions_path: list[str] | None = None,
) -> None:
    """Resolve ``discipline``, ``parameterCategory``, ``parameterNumber`` via ``lookup_grib2_param``."""
    if (
        "discipline" in meta
        and "parameterCategory" in meta
        and "parameterNumber" in meta
    ):
        return

    short_name = meta.get("shortName") or meta.get("cfVarName")
    if not short_name and var_name and var_name != "unknown":
        short_name = _CF_TO_SHORTNAME.get(var_name, var_name)
    if short_name in _CF_TO_SHORTNAME and "shortName" not in meta:
        short_name = _CF_TO_SHORTNAME[short_name]
    if short_name in ("unknown", "undef"):
        short_name = None

    raw_param_id = meta.get("paramId")
    param_id = int(raw_param_id) if raw_param_id is not None and raw_param_id != 0 else None
    type_of_level = meta.get("typeOfLevel")

    candidates: list[tuple[str | None, int | None, str | None]] = [
        (short_name, param_id, type_of_level),
    ]
    if param_id is not None and short_name is not None:
        candidates.append((None, param_id, type_of_level))
    if type_of_level is not None:
        candidates.append((short_name, param_id, None))
        if param_id is not None and short_name is not None:
            candidates.append((None, param_id, None))
    if short_name is not None and param_id is not None:
        candidates.append((short_name, None, type_of_level))
        if type_of_level is not None:
            candidates.append((short_name, None, None))

    spec: dict[str, int] | None = None
    for sn, pid, tol in candidates:
        if sn is None and pid is None:
            continue
        if definitions_path is not None:
            spec = lookup_grib2_param(
                short_name=sn,
                param_id=pid,
                type_of_level=tol,
                definitions_path=definitions_path,
            )
        else:
            spec = lookup_grib2_param(short_name=sn, param_id=pid, type_of_level=tol)
        if spec is not None:
            break

    if spec is None:
        if has_template:
            return
        raise ValueError(
            f"cannot resolve GRIB2 parameter for variable {var_name!r} "
            f"(shortName={short_name!r}, paramId={param_id!r}, typeOfLevel={type_of_level!r})"
        )

    meta.setdefault("discipline", spec["discipline"])
    meta.setdefault("parameterCategory", spec["parameterCategory"])
    meta.setdefault("parameterNumber", spec["parameterNumber"])
    if short_name is not None:
        meta.setdefault("shortName", short_name)
    if param_id is not None:
        meta.setdefault("paramId", param_id)


def _normalize_mode(mode: str) -> str:
    if mode in ("wb", "w"):
        return "wb"
    if mode in ("ab", "a"):
        return "ab"
    raise ValueError(f"unsupported file mode {mode!r}, expected 'wb' or 'ab'")


def _as_dataset(dataset: xr.Dataset | xr.DataArray) -> xr.Dataset:
    xr = _import_xarray()
    if isinstance(dataset, xr.Dataset):
        return dataset
    if isinstance(dataset, xr.DataArray):
        name = dataset.name
        if name is None:
            name = (
                dataset.attrs.get("GRIB_cfVarName")
                or dataset.attrs.get("GRIB_shortName")
                or "unknown"
            )
            if name in ("undef", "unknown"):
                name = "unknown"
        return dataset.to_dataset(name=name, promote_attrs=False)
    raise TypeError(f"expected xarray.Dataset or xarray.DataArray, got {type(dataset).__name__}")


def _grid_mapping_scalar_data_vars(
    ds: xr.Dataset,
    extra_refs: set[str] | None = None,
) -> set[str]:
    """Return names of 0D scalar data variables referenced by any variable's ``grid_mapping`` attr."""
    refs: set[str] = set(extra_refs) if extra_refs else set()
    for v in ds.data_vars.values():
        refs.update(_parse_cf_grid_mapping_names(v.attrs.get("grid_mapping")))
    return {
        str(k)
        for k, v in ds.data_vars.items()
        if str(k) in refs and v.ndim == 0
    }


def _attach_cf_grid_mapping_coord(da: xr.DataArray, ds: xr.Dataset) -> xr.DataArray:
    """Shallow-attach a scalar ``grid_mapping`` variable from ``ds`` onto ``da.coords``."""
    found = _find_cf_grid_mapping_var(da, ds)
    if found is None:
        return da
    name, gm_var, is_explicit = found
    if name in da.coords or gm_var.ndim != 0:
        return da
    if isinstance(gm_var.attrs, Mapping) and (
        is_explicit or "grid_mapping_name" in gm_var.attrs
    ):
        return da.assign_coords({name: gm_var})
    return da


def _extract_write_groups(
    dataset: Any,
    variables: Sequence[str] | None,
) -> list[tuple[dict[str, Any], list[tuple[str, xr.DataArray]]]]:
    """Normalize a ``Dataset``, ``DataArray``, or ``DataTree`` into ``(global_meta, items)`` groups."""
    xr_mod = _import_xarray()
    var_list = [str(v) for v in variables] if variables is not None else None
    if var_list is not None and not var_list:
        raise ValueError("cannot write empty variable selection to GRIB2")

    dt_cls = getattr(xr_mod, "DataTree", None)
    if dt_cls is not None and isinstance(dataset, dt_cls):
        var_filter = set(var_list) if var_list is not None else None
        path_attrs: dict[str, dict[str, Any]] = {}
        groups: list[tuple[dict[str, Any], list[tuple[str, xr.DataArray]]]] = []
        found_vars: set[str] = set()
        available_vars: list[str] = []

        dt_gm_refs: set[str] = set()
        for node in dataset.subtree:
            nds = node.to_dataset(inherit=False)
            for v in nds.data_vars.values():
                dt_gm_refs.update(_parse_cf_grid_mapping_names(v.attrs.get("grid_mapping")))

        for node in dataset.subtree:
            parent_meta = path_attrs.get(node.parent.path, {}) if node.parent is not None else {}
            node_meta = dict(parent_meta)
            node_meta.update(_extract_grib_attrs(node.attrs))
            path_attrs[node.path] = node_meta

            local_ds = node.to_dataset(inherit=False)
            if not local_ds.data_vars:
                continue
            ds_group = node.to_dataset(inherit=True)
            local_gm_skip = _grid_mapping_scalar_data_vars(local_ds, dt_gm_refs)
            local_names = [str(k) for k in local_ds.data_vars if str(k) not in local_gm_skip]
            available_vars.extend(local_names)
            if var_filter is not None:
                selected = [
                    (k, _attach_cf_grid_mapping_coord(ds_group[k], ds_group))
                    for k in var_list  # type: ignore[union-attr]
                    if k in local_ds.data_vars
                ]
                found_vars.update(k for k, _ in selected)
            else:
                selected = [
                    (k, _attach_cf_grid_mapping_coord(ds_group[k], ds_group))
                    for k in local_names
                ]
            if selected:
                groups.append((node_meta, selected))

        if not available_vars:
            raise ValueError("cannot write empty DataTree with no data variables to GRIB2")
        if var_list is not None:
            missing_vars = [v for v in var_list if v not in found_vars]
            if missing_vars:
                raise ValueError(
                    f"variable(s) {missing_vars!r} not found in DataTree; available: {available_vars}"
                )
        return groups

    ds = _as_dataset(dataset)
    if not ds.data_vars:
        raise ValueError("cannot write empty Dataset with no data variables to GRIB2")
    gm_skip = _grid_mapping_scalar_data_vars(ds)
    if var_list is not None:
        missing_vars = [v for v in var_list if v not in ds.data_vars]
        if missing_vars:
            raise ValueError(
                f"variable(s) {missing_vars!r} not found in Dataset; available: {list(ds.data_vars)}"
            )
        selected_items = [(v, _attach_cf_grid_mapping_coord(ds[v], ds)) for v in var_list]
    else:
        selected_items = [
            (str(k), _attach_cf_grid_mapping_coord(v, ds))
            for k, v in ds.data_vars.items()
            if str(k) not in gm_skip
        ]
        if not selected_items:
            raise ValueError("cannot write empty Dataset with no data variables to GRIB2")
    return [(_extract_grib_attrs(ds.attrs), selected_items)]


def _contiguous_float_array(raw: np.ndarray, *, bits_per_value: int | None) -> np.ndarray:
    """Return a C-contiguous ``float32`` or ``float64`` view/copy without unnecessary f32->f64 promotion."""
    target_dtype = (
        np.float32
        if (
            (bits_per_value is None or bits_per_value <= 32)
            and raw.dtype.kind == "f"
            and raw.dtype.itemsize == 4
        )
        else np.float64
    )
    return np.ascontiguousarray(raw, dtype=target_dtype)


def _infer_array_grid_meta(arr: np.ndarray, meta: dict[str, Any]) -> None:
    """Populate default 2D/1D grid dimensions onto ``meta`` when encoding without a template."""
    grid_type = meta.get("gridType", "regular_ll")
    if (
        arr.ndim == 2
        and "Nx" not in meta
        and "Ni" not in meta
        and "Ny" not in meta
        and "Nj" not in meta
        and grid_type
        not in (
            "reduced_gg",
            "healpix",
            "unstructured_grid",
            "triangular_grid",
            "irregular_latlon",
            "azimuth_range",
            "cross_section",
            "Hovmoller",
            "hovmoller",
            "time_section",
            "sh",
            "rotated_sh",
            "stretched_sh",
            "stretched_rotated_sh",
            "mercator_bf",
            "polar_stereographic_bf",
            "lambert_bf",
        )
    ):
        meta["Ny"], meta["Nx"] = int(arr.shape[0]), int(arr.shape[1])
    elif (
        arr.ndim == 2
        and grid_type == "azimuth_range"
        and "Nr" not in meta
        and "numberOfRadials" not in meta
        and "Nb" not in meta
        and "numberOfDataBinsAlongRadials" not in meta
    ):
        meta["Nr"], meta["Nb"] = int(arr.shape[0]), int(arr.shape[1])
    elif (
        arr.ndim == 1
        and grid_type == "healpix"
        and "Nside" not in meta
        and "N" not in meta
    ):
        meta["Nside"] = _infer_healpix_nside(int(arr.size), "encode_grib2 array")


def _classify_template(
    template: bytes | bytearray | memoryview | str | os.PathLike[str] | None,
) -> tuple[bytes | None, str | None]:
    """Return ``(template_bytes, template_path)`` for a bytes-like or path-like template."""
    if template is None:
        return None, None
    if isinstance(template, (str, os.PathLike)):
        fspath = os.fspath(template)
        return None, os.fsdecode(fspath) if isinstance(fspath, bytes) else fspath
    if isinstance(template, (bytes, bytearray, memoryview)):
        return bytes(template), None
    raise TypeError(f"template must be bytes-like or path-like, got {type(template).__name__}")


def _write_jump_info_sidecar(sidecar_path: str | os.PathLike[str], jump_infos: list[JumpInfo]) -> None:
    """Atomically write a ``JumpInfo`` JSON sidecar file."""
    sidecar_p = os.fspath(sidecar_path)
    parent = os.path.dirname(sidecar_p) or "."
    base = os.path.basename(sidecar_p)
    tmp_p = os.path.join(parent, f".{base}.tmp.{os.getpid()}")
    with open(tmp_p, "w", encoding="utf-8") as fh:
        fh.write(JumpInfo.sidecar_to_json(jump_infos))
    os.replace(tmp_p, sidecar_p)


def _encode_kwargs_from_meta(meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate top-level encoder control arguments from metadata dictionary."""
    raw_meta = dict(meta)
    raw_key_overrides = raw_meta.pop("key_overrides", None)
    if raw_key_overrides is not None:
        if not isinstance(raw_key_overrides, Mapping):
            raise TypeError(
                f"key_overrides must be a mapping, got {type(raw_key_overrides).__name__}"
            )
        key_overrides: dict[str, Any] | None = {
            str(k): _normalize_value(v) for k, v in raw_key_overrides.items()
        }
    else:
        key_overrides = None

    clean_meta = {k: _normalize_value(v) for k, v in raw_meta.items() if v is not None}
    raw_pdt = clean_meta.pop("pdt", None)
    raw_grid_type = clean_meta.pop("grid_type", None)
    raw_wave_spectra = clean_meta.pop("wave_spectra", None)
    raw_quantize_bits = clean_meta.pop("quantize_bits", None)
    raw_quantize_mode = clean_meta.pop("quantize_mode", None)
    raw_num_threads = clean_meta.pop("num_threads", None)
    raw_wavefront_bytes = clean_meta.pop("wavefront_bytes", None)
    _apply_extra_grib_controls(
        clean_meta,
        pdt=raw_pdt,
        grid_type=raw_grid_type,
        wave_spectra=raw_wave_spectra,
        quantize_bits=raw_quantize_bits,
        quantize_mode=raw_quantize_mode,
        num_threads=raw_num_threads,
        wavefront_bytes=raw_wavefront_bytes,
    )

    template = clean_meta.pop("template", None)
    if template is not None:
        template = bytes(template)
    has_template = template is not None
    sub_index = int(clean_meta.pop("sub_index", 0))
    if sub_index < 0:
        raise ValueError(f"sub_index={sub_index} must be >= 0")

    packing_type = clean_meta.pop("packingType", None)
    packing_arg = clean_meta.pop("packing", None)
    raw_packing = packing_arg if packing_arg is not None else packing_type
    if has_template:
        packing: str | None = str(raw_packing) if raw_packing is not None else None
    else:
        packing = str(raw_packing) if raw_packing is not None else "simple"

    bpv_camel = clean_meta.pop("bitsPerValue", None)
    bpv_arg = clean_meta.pop("bits_per_value", None)
    raw_bpv = bpv_arg if bpv_arg is not None else bpv_camel
    if raw_bpv is not None:
        bpv_int = int(raw_bpv)
        if not (0 <= bpv_int <= 64):
            raise ValueError(f"bits_per_value={bpv_int} must be in 0..=64")
        bits_per_value: int | None = bpv_int
    elif has_template:
        bits_per_value = None
    else:
        bits_per_value = 16

    dec_camel = clean_meta.pop("decimalScaleFactor", None)
    dec_arg = clean_meta.pop("decimal_scale_factor", None)
    raw_dec = dec_arg if dec_arg is not None else dec_camel
    if raw_dec is not None:
        decimal_scale_factor: int | None = int(raw_dec)
    elif has_template:
        decimal_scale_factor = None
    else:
        decimal_scale_factor = 0

    precision = int(clean_meta.pop("precision", 1))
    edition = int(clean_meta.pop("edition", 2))
    fallback = str(clean_meta.pop("fallback", "none"))
    raw_defs = clean_meta.pop("definitions_path", None)
    defs_list = [os.fspath(p) for p in raw_defs] if raw_defs is not None else None
    return clean_meta, {
        "packing": packing,
        "bits_per_value": bits_per_value,
        "decimal_scale_factor": decimal_scale_factor,
        "precision": precision,
        "edition": edition,
        "template": template,
        "sub_index": sub_index,
        "fallback": fallback,
        "definitions_path": defs_list,
        "key_overrides": key_overrides,
    }


def encode_grib2(values: Any, **meta: Any) -> bytes:
    """Encode a NumPy array and metadata keyword arguments into one raw GRIB1/GRIB2 message."""
    raw = np.asarray(values)
    clean_meta, enc = _encode_kwargs_from_meta(meta)
    pdt_num = clean_meta.get("productDefinitionTemplateNumber")
    if (
        "quantizeBits" in clean_meta
        or "waveSpectra" in clean_meta
        or "wavePeriodRange" in clean_meta
        or (isinstance(pdt_num, int) and pdt_num in _WAVE_EXTENDED_PDTS)
    ):
        raise ValueError(
            "single-message encode_grib2() does not support quantize_bits or wave spectra PDTs "
            "4.99-4.104; use GribWriter or to_grib()"
        )
    bpv = enc["bits_per_value"]
    arr = _contiguous_float_array(raw, bits_per_value=bpv)
    edition = enc["edition"]
    if edition not in (1, 2):
        raise ValueError(f"unsupported GRIB edition {edition!r}, expected 1 or 2")
    needs_eccodes_jpeg = _validate_fallback_and_packing(
        enc["packing"] or "template", enc["fallback"]
    )
    if enc["template"] is None:
        _infer_array_grid_meta(arr, clean_meta)

    defs_list = enc["definitions_path"]
    if needs_eccodes_jpeg:
        if edition != 2:
            raise ValueError("fallback='eccodes' JPEG encoding is only supported for edition=2")
        from .fallback import repack_with_eccodes

        raw_ieee = (
            encode_grib2_message(
                arr,
                clean_meta,
                packing="ieee",
                precision=2,
                template=enc["template"],
                definitions_path=defs_list,
                sub_index=enc["sub_index"],
            )
            if defs_list is not None
            else encode_grib2_message(
                arr,
                clean_meta,
                packing="ieee",
                precision=2,
                template=enc["template"],
                sub_index=enc["sub_index"],
            )
        )
        return repack_with_eccodes(
            raw_ieee,
            "grid_jpeg",
            bits_per_value=bpv if bpv is not None else 16,
            decimal_scale_factor=(
                enc["decimal_scale_factor"] if enc["decimal_scale_factor"] is not None else 0
            ),
        )

    kwargs: dict[str, Any] = {
        "packing": enc["packing"],
        "bits_per_value": enc["bits_per_value"],
        "decimal_scale_factor": enc["decimal_scale_factor"],
        "precision": enc["precision"],
        "template": enc["template"],
    }
    if enc["sub_index"] != 0:
        kwargs["sub_index"] = enc["sub_index"]
    if defs_list is not None:
        kwargs["definitions_path"] = defs_list
    if edition != 2:
        kwargs["edition"] = edition
    if enc["key_overrides"] is not None:
        kwargs["key_overrides"] = enc["key_overrides"]
    return encode_grib2_message(arr, clean_meta, **kwargs)


def _extract_time_coord(da: xr.DataArray) -> str | None:
    for name in ("time", "indexing_time", "valid_time"):
        if name in da.dims or name in da.coords:
            return name
    return None


def _match_entries_from_metas(
    entries: Sequence[Mapping[str, Any]],
    short_name: str | None,
    cf_var_name: str | None,
    param_id: int | None,
) -> list[int]:
    valid_pid = param_id if (param_id is not None and param_id > 0) else None
    if short_name is None and cf_var_name is None and valid_pid is None:
        return list(range(len(entries)))
    out: list[int] = []
    for i, e in enumerate(entries):
        e_pid = e.get("paramId")
        e_sn = str(e.get("shortName") or "")
        e_cf = str(e.get("cfVarName") or "")
        pid_match = valid_pid is not None and e_pid == valid_pid
        sn_match = short_name is not None and (
            e_sn == short_name or (bool(e_cf) and e_cf == short_name)
        )
        cf_match = cf_var_name is not None and (e_cf == cf_var_name or e_sn == cf_var_name)
        if pid_match or sn_match or cf_match:
            out.append(i)
    return out


def _resolve_template_match_keys(
    var_name: str,
    da: xr.DataArray,
    grib_keys: Mapping[str, Any],
) -> tuple[str | None, str | None, int | None, str | None, int | None]:
    """Return ``(match_sn, match_cf, match_pid, fallback_sn, fallback_pid)`` for template file lookup."""
    attr_sn_raw = da.attrs.get("GRIB_shortName")
    attr_cf_raw = da.attrs.get("GRIB_cfVarName")
    attr_pid_raw = da.attrs.get("GRIB_paramId")
    attr_sn = str(attr_sn_raw) if attr_sn_raw not in (None, "", "unknown", "undef") else None
    attr_cf = str(attr_cf_raw) if attr_cf_raw not in (None, "", "unknown", "undef") else None
    attr_pid = int(attr_pid_raw) if attr_pid_raw not in (None, 0) else None

    var_sn = (
        None
        if var_name in ("unknown", "undef", "")
        else _CF_TO_SHORTNAME.get(var_name, var_name)
    )
    var_cf = None if var_name in ("unknown", "undef", "") else var_name

    gk_sn_raw = grib_keys.get("shortName")
    gk_pid_raw = grib_keys.get("paramId")
    gk_sn = str(gk_sn_raw) if gk_sn_raw not in (None, "", "unknown", "undef") else None
    gk_pid = int(gk_pid_raw) if gk_pid_raw not in (None, 0) else None

    match_sn = attr_sn or var_sn
    match_cf = attr_cf or var_cf
    match_pid = attr_pid
    if match_sn is None and match_cf is None and match_pid is None:
        return gk_sn, None, gk_pid, None, None
    return match_sn, match_cf, match_pid, gk_sn, gk_pid


def _resolve_wave_bin_dim(
    da: xr.DataArray,
    candidates: tuple[str, ...],
    header_dims: tuple[Hashable, ...],
    meta_base: dict[str, Any],
    *,
    num_key: str,
    bins_key: str,
    has_template: bool,
    populate_bins: bool = True,
) -> tuple[int | None, list[int], int | None]:
    """Resolve direction/frequency bin dimension or scalar coord onto GRIB2 wave spectra keys."""
    coord_name = next((c for c in candidates if c in da.dims or c in da.coords), None)
    if coord_name is None:
        return None, [], None

    in_header = coord_name in header_dims
    if coord_name in da.coords:
        raw = np.asarray(da.coords[coord_name].values)
        is_float_coord = np.issubdtype(raw.dtype, np.floating) or coord_name in ("direction", "frequency")
        flat = raw.reshape(-1)
        if is_float_coord:
            if not has_template:
                if populate_bins:
                    meta_base.setdefault(bins_key, [float(v) for v in flat])
                meta_base.setdefault(num_key, int(flat.size))
            indices = list(range(1, int(flat.size) + 1))
        else:
            indices = [int(v) for v in flat]
            if in_header and not has_template:
                meta_base.setdefault(num_key, max(int(flat.size), max(indices, default=0)))
    else:
        n = int(da.sizes[coord_name])
        indices = list(range(1, n + 1))
        if in_header and not has_template:
            meta_base.setdefault(num_key, n)

    if in_header:
        return header_dims.index(coord_name), indices, None
    return None, [], (indices[0] if indices else None)


def _prepare_var_fields(
    var_name: str,
    da: xr.DataArray,
    global_meta: dict[str, Any],
    grib_keys: dict[str, Any],
    *,
    no_warn: bool,
    bits_per_value: int | None,
    has_template: bool,
    strip_attr_param: bool = False,
    definitions_path: list[str] | None = None,
    edition: int = 2,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Prepare contiguous ``(n_fields, n_pts)`` float values and per-field metadata dicts."""
    spatial_dims, layout_kind = _detect_spatial_dims(da)
    meta_base = dict(global_meta)
    attr_meta = _extract_grib_attrs(da.attrs)
    if has_template:
        if attr_meta.get("shortName") in ("unknown", "undef"):
            attr_meta.pop("shortName", None)
        if attr_meta.get("cfVarName") in ("unknown", "undef"):
            attr_meta.pop("cfVarName", None)
        if attr_meta.get("paramId") == 0:
            attr_meta.pop("paramId", None)
        if attr_meta.get("typeOfLevel") in ("unknown", "undef"):
            attr_meta.pop("typeOfLevel", None)
        if attr_meta.get("stepType") in ("unknown", "undef"):
            attr_meta.pop("stepType", None)
        if strip_attr_param:
            attr_meta.pop("shortName", None)
            attr_meta.pop("cfVarName", None)
            attr_meta.pop("paramId", None)
    meta_base.update(attr_meta)
    meta_base.update(grib_keys)

    if not has_template:
        _infer_grib_meta_from_cf_grid_mapping(da, meta_base)
        _populate_spatial_meta(da, spatial_dims, layout_kind, meta_base)

    time_coord = _extract_time_coord(da)
    step_coord = "step" if ("step" in da.dims or "step" in da.coords) else None
    number_coord = "number" if ("number" in da.dims or "number" in da.coords) else None
    level_coord, resolved_tol = _find_vertical_coord(da, meta_base)
    implicit_surface_coord = (
        has_template
        and (
            level_coord == "surface"
            or (
                level_coord == "level"
                and meta_base.get("typeOfLevel") in (None, "surface")
            )
        )
        and level_coord not in da.dims
        and "typeOfLevel" not in grib_keys
        and "level" not in grib_keys
        and level_coord in da.coords
        and da.coords[level_coord].ndim == 0
        and float(np.asarray(da.coords[level_coord].values).item()) == 0.0
    )
    if has_template and attr_meta.get("typeOfLevel") == "surface" and "typeOfLevel" not in grib_keys and "level" not in grib_keys and (level_coord is None or implicit_surface_coord):
        meta_base.pop("typeOfLevel", None)

    if not has_template:
        if (
            level_coord is None
            and "typeOfLevel" not in meta_base
            and "typeOfLevel" not in grib_keys
        ):
            lookup_key = str(meta_base.get("shortName") or var_name)
            if lookup_key in _DEFAULT_LEVEL_FOR_VAR:
                default_tol, default_lvl = _DEFAULT_LEVEL_FOR_VAR[lookup_key]
                resolved_tol = default_tol
                meta_base.setdefault("level", default_lvl)
        meta_base["typeOfLevel"] = grib_keys.get("typeOfLevel", resolved_tol)

        if "dataDate" not in meta_base and time_coord is None and not no_warn:
            warnings.warn(
                f"variable {var_name!r} has no 'time' coordinate or GRIB_dataDate; defaulting to 2024-01-01",
                UserWarning,
                stacklevel=3,
            )
        meta_base.setdefault("dataDate", 20240101)
        meta_base.setdefault("dataTime", 0)
        meta_base.setdefault("centre", "ecmf")
    elif (
        (level_coord is not None and not implicit_surface_coord)
        or "typeOfLevel" in meta_base
        or "typeOfLevel" in grib_keys
    ):
        meta_base["typeOfLevel"] = grib_keys.get("typeOfLevel", resolved_tol)

    if not (has_template and strip_attr_param):
        if edition == 2:
            _resolve_param_triplet(
                var_name,
                meta_base,
                has_template=has_template,
                definitions_path=definitions_path,
            )
        elif (
            not has_template
            and "indicatorOfParameter" not in meta_base
            and "paramId" not in meta_base
            and "shortName" not in meta_base
        ):
            _resolve_param_triplet(
                var_name,
                meta_base,
                has_template=True,
                definitions_path=definitions_path,
            )
            if (
                "shortName" not in meta_base
                and "cfVarName" not in meta_base
                and var_name
                and var_name != "unknown"
            ):
                meta_base["shortName"] = _CF_TO_SHORTNAME.get(var_name, var_name)

    header_dims = tuple(d for d in da.dims if d not in spatial_dims)
    da_ordered = da.transpose(*(header_dims + spatial_dims))
    raw_vals = np.asarray(da_ordered.values)
    arr_np = _contiguous_float_array(raw_vals, bits_per_value=bits_per_value)

    # Pre-extract scalar coordinates not in header_dims
    scalar_time = (
        _to_datetime(np.asarray(da.coords[time_coord].values)[()])
        if time_coord is not None
        and time_coord in da.coords
        and time_coord not in header_dims
        and da.coords[time_coord].ndim == 0
        else None
    )
    scalar_step = (
        _to_step_units_and_value(
            np.asarray(da.coords[step_coord].values)[()],
            da.coords[step_coord].attrs.get("units"),
        )
        if step_coord is not None
        and step_coord in da.coords
        and step_coord not in header_dims
        and da.coords[step_coord].ndim == 0
        else None
    )
    scalar_number = (
        int(da.coords[number_coord].values.item())
        if number_coord is not None
        and number_coord in da.coords
        and number_coord not in header_dims
        and da.coords[number_coord].ndim == 0
        else None
    )
    scalar_level = (
        _normalize_value(da.coords[level_coord].values.item())
        if level_coord is not None
        and level_coord in da.coords
        and level_coord not in header_dims
        and da.coords[level_coord].ndim == 0
        else None
    )

    if number_coord is not None and number_coord in header_dims and number_coord in da.coords:
        num_vals = np.asarray(da.coords[number_coord].values, dtype=np.int64)
        default_total_number = int(max(num_vals.size, int(num_vals.max()) if num_vals.size else 0))
    elif scalar_number is not None:
        default_total_number = max(1, scalar_number)
    else:
        default_total_number = None

    step_units_hint = (
        da.coords[step_coord].attrs.get("units")
        if step_coord and step_coord in da.coords
        else None
    )
    step_type_default = str(meta_base.get("stepType", "instant"))
    is_stat_step = step_type_default in _STAT_STEP_TYPES

    time_ax = (
        header_dims.index(time_coord)
        if (
            time_coord is not None
            and time_coord in header_dims
            and (not has_template or time_coord in da.coords)
        )
        else None
    )
    step_ax = (
        header_dims.index(step_coord)
        if (
            step_coord is not None
            and step_coord in header_dims
            and (not has_template or step_coord in da.coords)
        )
        else None
    )
    number_ax = (
        header_dims.index(number_coord)
        if (
            number_coord is not None
            and number_coord in header_dims
            and (not has_template or number_coord in da.coords)
        )
        else None
    )
    level_ax = (
        header_dims.index(level_coord)
        if (
            level_coord is not None
            and level_coord in header_dims
            and (not has_template or level_coord in da.coords)
        )
        else None
    )

    if time_ax is not None:
        raw_t = (
            np.asarray(da.coords[time_coord].values)
            if time_coord in da.coords
            else np.arange(da.sizes[time_coord], dtype=np.int64)
        )
        time_pairs = [
            (dt.year * 10000 + dt.month * 100 + dt.day, dt.hour * 100 + dt.minute, dt.second)
            for dt in (_to_datetime(v) for v in raw_t)
        ]
    else:
        time_pairs = []
        if scalar_time is not None:
            meta_base["dataDate"] = scalar_time.year * 10000 + scalar_time.month * 100 + scalar_time.day
            meta_base["dataTime"] = scalar_time.hour * 100 + scalar_time.minute
            if scalar_time.second != 0 or not has_template:
                meta_base["second"] = scalar_time.second

    if step_ax is not None:
        raw_s = (
            np.asarray(da.coords[step_coord].values)
            if step_coord in da.coords
            else np.arange(da.sizes[step_coord], dtype=np.int64)
        )
        step_pairs = [_to_step_units_and_value(v, step_units_hint) for v in raw_s]
    else:
        step_pairs = []
        if scalar_step is not None:
            su, sv = scalar_step
            meta_base["stepUnits"] = su
            if is_stat_step:
                meta_base.setdefault("startStep", 0)
                meta_base["endStep"] = sv
            else:
                meta_base["startStep"] = sv
                meta_base["endStep"] = sv
        elif not has_template:
            meta_base.setdefault("stepUnits", 1)
            meta_base.setdefault("startStep", 0)
            meta_base.setdefault("endStep", 0)

    if number_ax is not None:
        raw_n = (
            np.asarray(da.coords[number_coord].values)
            if number_coord in da.coords
            else np.arange(da.sizes[number_coord], dtype=np.int64)
        )
        number_vals = [int(v) for v in raw_n]
        if default_total_number is not None:
            meta_base.setdefault("totalNumber", default_total_number)
            meta_base.setdefault("dataType", "pf")
    else:
        number_vals = []
        if scalar_number is not None:
            meta_base["number"] = scalar_number
        if "number" in meta_base and default_total_number is not None:
            meta_base.setdefault("totalNumber", default_total_number)
            meta_base.setdefault("dataType", "pf")

    if level_ax is not None:
        raw_l = (
            np.asarray(da.coords[level_coord].values)
            if level_coord in da.coords
            else np.arange(da.sizes[level_coord], dtype=np.int64)
        )
        level_vals = [_normalize_value(v) for v in raw_l]
    else:
        level_vals = []
        if scalar_level is not None and not implicit_surface_coord:
            meta_base["level"] = scalar_level
        elif not has_template:
            meta_base.setdefault("level", 0)

    _formula_keys = (
        "typeOfWaveDirectionSequence",
        "directionSequenceParameters",
        "typeOfWaveFrequencySequence",
        "frequencySequenceParameters",
    )
    _ws_maps = [
        m
        for m in (
            meta_base,
            grib_keys,
            meta_base.get("waveSpectra"),
            meta_base.get("wave_spectra"),
            grib_keys.get("waveSpectra"),
            grib_keys.get("wave_spectra"),
        )
        if isinstance(m, Mapping)
    ]
    _has_formula_ws = any(k in m for m in _ws_maps for k in _formula_keys)
    _raw_target_pdt = meta_base.get(
        "productDefinitionTemplateNumber",
        meta_base.get("pdt", grib_keys.get("productDefinitionTemplateNumber", grib_keys.get("pdt"))),
    )
    _target_pdt = _normalize_pdt_arg(_raw_target_pdt) if _raw_target_pdt is not None else None
    _populate_wave_bins = not has_template and not _has_formula_ws and _target_pdt not in (101, 102)

    dir_ax, dir_vals, scalar_dir = _resolve_wave_bin_dim(
        da,
        ("directionNumber", "waveDirectionNumber", "direction"),
        header_dims,
        meta_base,
        num_key="numberOfWaveDirections",
        bins_key="waveDirections",
        has_template=has_template,
        populate_bins=_populate_wave_bins,
    )
    freq_ax, freq_vals, scalar_freq = _resolve_wave_bin_dim(
        da,
        ("frequencyNumber", "waveFrequencyNumber", "frequency"),
        header_dims,
        meta_base,
        num_key="numberOfWaveFrequencies",
        bins_key="waveFrequencies",
        has_template=has_template,
        populate_bins=_populate_wave_bins,
    )
    if scalar_dir is not None:
        meta_base.setdefault("directionNumber", scalar_dir)
    if scalar_freq is not None:
        meta_base.setdefault("frequencyNumber", scalar_freq)
    if (
        not has_template
        and "productDefinitionTemplateNumber" not in meta_base
        and "pdt" not in meta_base
        and (dir_ax is not None or freq_ax is not None or scalar_dir is not None or scalar_freq is not None)
    ):
        has_ens = number_ax is not None or scalar_number is not None or "number" in meta_base
        meta_base["productDefinitionTemplateNumber"] = 100 if has_ens else 99

    pop_start_step = False
    pop_end_step = False
    post_overrides: dict[str, Any] = {}
    if grib_keys:
        if "stepRange" in grib_keys:
            if "startStep" not in grib_keys and "forecastTime" not in grib_keys:
                meta_base.pop("startStep", None)
                meta_base.pop("forecastTime", None)
                pop_start_step = True
            if "endStep" not in grib_keys:
                meta_base.pop("endStep", None)
                pop_end_step = True
        meta_base.update(grib_keys)
        if (
            time_ax is not None
            or step_ax is not None
            or number_ax is not None
            or level_ax is not None
            or dir_ax is not None
            or freq_ax is not None
        ):
            post_overrides = {k: v for k, v in grib_keys.items() if k not in _PACKING_META_KEYS}
    for key in _PACKING_META_KEYS:
        meta_base.pop(key, None)

    has_default_start_step = "startStep" in meta_base
    field_metas: list[dict[str, Any]] = []
    index_iter: Iterable[tuple[int, ...]] = (
        itertools.product(*(range(da.sizes[d]) for d in header_dims)) if header_dims else ((),)
    )

    for idx_tuple in index_iter:
        msg_meta = dict(meta_base)

        if time_ax is not None:
            d_date, d_time, d_sec = time_pairs[idx_tuple[time_ax]]
            msg_meta["dataDate"] = d_date
            msg_meta["dataTime"] = d_time
            if d_sec != 0 or not has_template:
                msg_meta["second"] = d_sec

        if step_ax is not None:
            su, sv = step_pairs[idx_tuple[step_ax]]
            msg_meta["stepUnits"] = su
            if not pop_start_step:
                if is_stat_step:
                    if not has_default_start_step:
                        msg_meta["startStep"] = 0
                else:
                    msg_meta["startStep"] = sv
            if not pop_end_step:
                msg_meta["endStep"] = sv

        if number_ax is not None:
            msg_meta["number"] = number_vals[idx_tuple[number_ax]]

        if level_ax is not None:
            msg_meta["level"] = level_vals[idx_tuple[level_ax]]

        if dir_ax is not None:
            msg_meta["directionNumber"] = dir_vals[idx_tuple[dir_ax]]

        if freq_ax is not None:
            msg_meta["frequencyNumber"] = freq_vals[idx_tuple[freq_ax]]

        if post_overrides:
            msg_meta.update(post_overrides)

        field_metas.append(msg_meta)

    n_fields = len(field_metas)
    n_pts = math.prod(int(da.sizes[d]) for d in spatial_dims)
    arr_2d = arr_np.reshape(n_fields, n_pts)
    return arr_2d, field_metas


def _build_messages_for_var(
    var_name: str,
    da: xr.DataArray,
    global_meta: dict[str, Any],
    grib_keys: dict[str, Any],
    *,
    no_warn: bool,
    packing: str | None,
    bits_per_value: int | None,
    decimal_scale_factor: int | None,
    precision: int,
    template_bytes: bytes | None,
    definitions_path: list[str] | None = None,
    sub_index: int = 0,
    edition: int = 2,
) -> list[tuple[np.ndarray, dict[str, Any], str | None, int | None, int | None, int, bytes | None, int]]:
    arr_2d, field_metas = _prepare_var_fields(
        var_name,
        da,
        global_meta,
        grib_keys,
        no_warn=no_warn,
        bits_per_value=bits_per_value,
        has_template=(template_bytes is not None),
        strip_attr_param=False,
        definitions_path=definitions_path,
        edition=edition,
    )
    return [
        (
            arr_2d[i],
            msg_meta,
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            template_bytes,
            sub_index,
        )
        for i, msg_meta in enumerate(field_metas)
    ]


def _resolve_writer_controls(
    grib_keys: Mapping[str, Any] | None,
    *,
    packing: str | None | Any,
    bits_per_value: int | None | Any,
    decimal_scale_factor: int | None | Any,
    precision: int | Any,
    edition: int | Any,
    has_template: bool,
    fallback: str = "none",
    key_overrides: Mapping[str, Any] | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
) -> dict[str, Any]:
    """Normalize shared encoding controls for ``to_grib`` and ``GribWriter``."""
    clean_grib_keys = {k: _normalize_value(v) for k, v in (grib_keys or {}).items() if v is not None}
    gk_packing = clean_grib_keys.pop("packingType", None)
    gk_bpv = clean_grib_keys.pop("bitsPerValue", None)
    gk_dec_scale = clean_grib_keys.pop("decimalScaleFactor", None)
    gk_precision = clean_grib_keys.pop("precision", None)
    gk_edition = clean_grib_keys.pop("edition", None)

    packing_explicit = (packing is not _UNSET and packing is not None) or (gk_packing is not None)
    if packing is _UNSET:
        resolved_packing: str | None = (
            str(gk_packing) if gk_packing is not None else (None if has_template else "simple")
        )
    elif packing is None:
        resolved_packing = None if has_template else "simple"
    else:
        resolved_packing = str(packing)

    bpv_explicit = (bits_per_value is not _UNSET and bits_per_value is not None) or (gk_bpv is not None)
    if bits_per_value is _UNSET:
        resolved_bpv: int | None = (
            int(gk_bpv) if gk_bpv is not None else (None if has_template else 16)
        )
    elif bits_per_value is None:
        resolved_bpv = None if has_template else 16
    else:
        resolved_bpv = int(bits_per_value)

    if resolved_bpv is not None and not (0 <= resolved_bpv <= 64):
        raise ValueError(f"bits_per_value={resolved_bpv} must be in 0..=64")

    dec_scale_explicit = (decimal_scale_factor is not _UNSET and decimal_scale_factor is not None) or (
        gk_dec_scale is not None
    )
    if decimal_scale_factor is _UNSET:
        resolved_dec_scale: int | None = (
            int(gk_dec_scale) if gk_dec_scale is not None else (None if has_template else 0)
        )
    elif decimal_scale_factor is None:
        resolved_dec_scale = None if has_template else 0
    else:
        resolved_dec_scale = int(decimal_scale_factor)

    precision_explicit = (precision is not _UNSET) or (gk_precision is not None)
    resolved_precision = int(
        (gk_precision if gk_precision is not None else 1)
        if precision is _UNSET
        else precision
    )
    edition_explicit = (edition is not _UNSET) or (gk_edition is not None)
    resolved_edition = int(
        (gk_edition if gk_edition is not None else 2)
        if edition is _UNSET
        else edition
    )
    if resolved_edition not in (1, 2):
        raise ValueError(f"unsupported GRIB edition {resolved_edition!r}, expected 1 or 2")

    _validate_fallback_and_packing(resolved_packing or "template", fallback)
    defs_list = [os.fspath(p) for p in definitions_path] if definitions_path is not None else None

    if key_overrides is not None:
        if not isinstance(key_overrides, Mapping):
            raise TypeError(
                f"key_overrides must be a mapping, got {type(key_overrides).__name__}"
            )
        ko_dict: dict[str, Any] = {
            str(k): _normalize_value(v) for k, v in key_overrides.items()
        }
        _apply_extra_grib_controls(ko_dict)
        clean_key_overrides: dict[str, Any] | None = ko_dict
    else:
        clean_key_overrides = None
    _apply_extra_grib_controls(clean_grib_keys)

    return {
        "grib_keys": clean_grib_keys,
        "packing": resolved_packing,
        "packing_explicit": packing_explicit,
        "bits_per_value": resolved_bpv,
        "bpv_explicit": bpv_explicit,
        "decimal_scale_factor": resolved_dec_scale,
        "dec_scale_explicit": dec_scale_explicit,
        "precision": resolved_precision,
        "precision_explicit": precision_explicit,
        "edition": resolved_edition,
        "edition_explicit": edition_explicit,
        "definitions_path": defs_list,
        "key_overrides": clean_key_overrides,
    }


@overload
def to_grib(
    dataset: Any,
    path: str | os.PathLike[str],
    mode: str = "wb",
    no_warn: bool = False,
    grib_keys: Mapping[str, Any] | None = None,
    *,
    packing: str | None | Any = _UNSET,
    bits_per_value: int | None | Any = _UNSET,
    decimal_scale_factor: int | None | Any = _UNSET,
    precision: int | Any = _UNSET,
    template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    fallback: str = "none", edition: int | Any = _UNSET,
    bundle_submessages: bool = False, sub_index: int = 0,
    key_overrides: Mapping[str, Any] | None = None,
    jump_info_path: str | os.PathLike[str] | None = None,
    return_jump_info: Literal[False] = False,
    strict: bool = True, append: bool = False,
    variables: Sequence[str] | None = None, compression_level: int | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    pdt: int | float | str | None = None, grid_type: str | None = None,
    wave_spectra: Mapping[str, Any] | None = None, quantize_bits: int | None = None,
    quantize_mode: str | None = None, num_threads: int | None = None,
    wavefront_bytes: int | None = None,
) -> None: ...


@overload
def to_grib(
    dataset: Any,
    path: str | os.PathLike[str],
    mode: str = "wb",
    no_warn: bool = False,
    grib_keys: Mapping[str, Any] | None = None,
    *,
    packing: str | None | Any = _UNSET,
    bits_per_value: int | None | Any = _UNSET,
    decimal_scale_factor: int | None | Any = _UNSET,
    precision: int | Any = _UNSET,
    template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    fallback: str = "none", edition: int | Any = _UNSET,
    bundle_submessages: bool = False, sub_index: int = 0,
    key_overrides: Mapping[str, Any] | None = None,
    jump_info_path: str | os.PathLike[str] | None = None,
    return_jump_info: Literal[True],
    strict: bool = True, append: bool = False,
    variables: Sequence[str] | None = None, compression_level: int | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    pdt: int | float | str | None = None, grid_type: str | None = None,
    wave_spectra: Mapping[str, Any] | None = None, quantize_bits: int | None = None,
    quantize_mode: str | None = None, num_threads: int | None = None,
    wavefront_bytes: int | None = None,
) -> list[JumpInfo]: ...


@overload
def to_grib(
    dataset: Any,
    path: str | os.PathLike[str],
    mode: str = "wb",
    no_warn: bool = False,
    grib_keys: Mapping[str, Any] | None = None,
    *,
    packing: str | None | Any = _UNSET,
    bits_per_value: int | None | Any = _UNSET,
    decimal_scale_factor: int | None | Any = _UNSET,
    precision: int | Any = _UNSET,
    template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    fallback: str = "none", edition: int | Any = _UNSET,
    bundle_submessages: bool = False, sub_index: int = 0,
    key_overrides: Mapping[str, Any] | None = None,
    jump_info_path: str | os.PathLike[str] | None = None,
    return_jump_info: bool = False,
    strict: bool = True, append: bool = False,
    variables: Sequence[str] | None = None, compression_level: int | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    pdt: int | float | str | None = None, grid_type: str | None = None,
    wave_spectra: Mapping[str, Any] | None = None, quantize_bits: int | None = None,
    quantize_mode: str | None = None, num_threads: int | None = None,
    wavefront_bytes: int | None = None,
) -> list[JumpInfo] | None: ...


def to_grib(
    dataset: Any,
    path: str | os.PathLike[str],
    mode: str = "wb",
    no_warn: bool = False,
    grib_keys: Mapping[str, Any] | None = None,
    *,
    packing: str | None | Any = _UNSET,
    bits_per_value: int | None | Any = _UNSET,
    decimal_scale_factor: int | None | Any = _UNSET,
    precision: int | Any = _UNSET,
    template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    fallback: str = "none", edition: int | Any = _UNSET,
    bundle_submessages: bool = False, sub_index: int = 0,
    key_overrides: Mapping[str, Any] | None = None,
    jump_info_path: str | os.PathLike[str] | None = None,
    return_jump_info: bool = False,
    strict: bool = True, append: bool = False,
    variables: Sequence[str] | None = None, compression_level: int | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    pdt: int | float | str | None = None, grid_type: str | None = None,
    wave_spectra: Mapping[str, Any] | None = None, quantize_bits: int | None = None,
    quantize_mode: str | None = None, num_threads: int | None = None,
    wavefront_bytes: int | None = None,
) -> list[JumpInfo] | None:
    """Write an ``xarray.Dataset``, ``xarray.DataArray``, or ``xarray.DataTree`` to a GRIB1 or GRIB2 file."""
    if sub_index < 0:
        raise ValueError(f"sub_index={sub_index} must be >= 0")
    write_groups = _extract_write_groups(dataset, variables)

    norm_mode = _normalize_mode(mode)
    if append:
        norm_mode = "ab"

    template_bytes, template_path = _classify_template(template)
    has_template = template is not None
    ctrl = _resolve_writer_controls(
        grib_keys,
        packing=packing,
        bits_per_value=bits_per_value,
        decimal_scale_factor=decimal_scale_factor,
        precision=precision,
        edition=edition,
        has_template=has_template,
        fallback=fallback,
        key_overrides=key_overrides,
        definitions_path=definitions_path,
    )
    resolved_edition: int = ctrl["edition"]
    if resolved_edition == 1 and bundle_submessages:
        raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

    clean_grib_keys = ctrl["grib_keys"]
    _apply_extra_grib_controls(
        clean_grib_keys,
        pdt=pdt,
        grid_type=grid_type,
        wave_spectra=wave_spectra,
        quantize_bits=quantize_bits,
        quantize_mode=quantize_mode,
        num_threads=num_threads,
        wavefront_bytes=wavefront_bytes,
    )
    resolved_packing = ctrl["packing"]
    resolved_bpv = ctrl["bits_per_value"]
    resolved_dec_scale = ctrl["decimal_scale_factor"]
    resolved_precision = ctrl["precision"]
    defs_list = ctrl["definitions_path"]
    clean_key_overrides = ctrl["key_overrides"]
    want_jump_info = jump_info_path is not None or bool(return_jump_info)

    if any(
        _needs_grib_writer_route(
            clean_grib_keys,
            clean_key_overrides,
            pdt=pdt,
            wave_spectra=wave_spectra,
            quantize_bits=quantize_bits,
            quantize_mode=quantize_mode,
            num_threads=num_threads,
            wavefront_bytes=wavefront_bytes,
            global_meta=group_meta,
            selected_items=group_items,
        )
        for group_meta, group_items in write_groups
    ):
        with GribWriter(
            path,
            mode=norm_mode,
            append=(norm_mode == "ab"),
            atomic=(norm_mode == "wb"),
            template=template,
            packing=(ctrl["packing"] if ctrl["packing_explicit"] else _UNSET),
            bits_per_value=(ctrl["bits_per_value"] if ctrl["bpv_explicit"] else _UNSET),
            decimal_scale_factor=(
                ctrl["decimal_scale_factor"] if ctrl["dec_scale_explicit"] else _UNSET
            ),
            precision=(ctrl["precision"] if ctrl["precision_explicit"] else _UNSET),
            edition=(ctrl["edition"] if ctrl["edition_explicit"] else _UNSET),
            sub_index=sub_index,
            definitions_path=defs_list,
            key_overrides=clean_key_overrides,
            grib_keys=clean_grib_keys,
            collect_jump_info=want_jump_info,
            jump_info_path=jump_info_path,
            no_warn=no_warn,
            compression=compression,
            compression_level=compression_level,
            progress=progress,
            wavefront_bytes=wavefront_bytes,
        ) as writer:
            for group_meta, group_items in write_groups:
                if bundle_submessages and len(group_items) > 1:
                    writer._write_arrays(
                        [da for _, da in group_items],
                        strict=strict,
                        bundle_submessages=True,
                        no_warn=no_warn,
                        wavefront_bytes=wavefront_bytes,
                        global_meta=group_meta,
                    )
                else:
                    for _, da in group_items:
                        writer.write_array(
                            da,
                            strict=strict,
                            bundle_submessages=bundle_submessages,
                            no_warn=no_warn,
                            wavefront_bytes=wavefront_bytes,
                            _global_meta=group_meta,
                        )
        return writer.jump_infos if return_jump_info else None

    if template_path is not None:
        if _write_grib_from_template_file is None:
            raise RuntimeError("gribx._gribx_rs extension is not built")
        var_entries = []
        for group_meta, group_items in write_groups:
            for var_name, da in group_items:
                match_sn, match_cf, match_pid, fb_sn, fb_pid = _resolve_template_match_keys(
                    var_name, da, clean_grib_keys
                )
                arr_2d, field_metas = _prepare_var_fields(
                    var_name,
                    da,
                    group_meta,
                    clean_grib_keys,
                    no_warn=no_warn,
                    bits_per_value=resolved_bpv,
                    has_template=True,
                    strip_attr_param=True,
                    definitions_path=defs_list,
                    edition=resolved_edition,
                )
                var_entries.append(
                    (
                        var_name,
                        match_sn,
                        match_cf,
                        match_pid,
                        fb_sn,
                        fb_pid,
                        arr_2d,
                        field_metas,
                        resolved_packing,
                        resolved_bpv,
                        resolved_dec_scale,
                        resolved_precision,
                        None,
                    )
                )

        res = _write_grib_from_template_file(
            os.fspath(path),
            template_path,
            var_entries,
            mode=norm_mode,
            strict=bool(strict),
            definitions_path=defs_list,
            bundle_submessages=bundle_submessages,
            edition=(resolved_edition if ctrl["edition_explicit"] else None),
            key_overrides=clean_key_overrides,
            return_jump_info=want_jump_info,
            compression=compression,
            compression_level=compression_level,
            progress=progress,
        )
        if want_jump_info:
            assert isinstance(res, tuple)
            _, jump_infos = res
            if jump_info_path is not None:
                _write_jump_info_sidecar(jump_info_path, jump_infos)
            return jump_infos if return_jump_info else None
        return None

    all_messages: list[
        tuple[np.ndarray, dict[str, Any], str | None, int | None, int | None, int, bytes | None, int]
    ] = []
    for group_meta, group_items in write_groups:
        for var_name, da in group_items:
            all_messages.extend(
                _build_messages_for_var(
                    var_name,
                    da,
                    group_meta,
                    clean_grib_keys,
                    no_warn=no_warn,
                    packing=resolved_packing,
                    bits_per_value=resolved_bpv,
                    decimal_scale_factor=resolved_dec_scale,
                    precision=resolved_precision,
                    template_bytes=template_bytes,
                    definitions_path=defs_list,
                    sub_index=sub_index,
                    edition=resolved_edition,
                )
            )

    write_kwargs: dict[str, Any] = {
        "mode": norm_mode,
        "compression": compression,
        "compression_level": compression_level,
        "progress": progress,
    }
    if defs_list is not None:
        write_kwargs["definitions_path"] = defs_list
    if bundle_submessages:
        write_kwargs["bundle_submessages"] = True
    if resolved_edition != 2:
        write_kwargs["edition"] = resolved_edition
    if clean_key_overrides is not None:
        write_kwargs["key_overrides"] = clean_key_overrides
    if want_jump_info:
        write_kwargs["return_jump_info"] = True
        _, jump_infos = write_grib2_messages(os.fspath(path), all_messages, **write_kwargs)
        if jump_info_path is not None:
            _write_jump_info_sidecar(jump_info_path, jump_infos)
        return jump_infos if return_jump_info else None
    write_grib2_messages(os.fspath(path), all_messages, **write_kwargs)
    return None


class GribWriter:
    """Streaming GRIB1/GRIB2 writer backed by a persistent Rust ``BufWriter<File>``.

    Supports context-manager atomic temp-file replacement (``atomic=True`` in ``mode="wb"``),
    append mode (``mode="ab"`` or ``append=True``), single-message writes, Rayon-parallel
    ``write_batch``, zero-copy ``write_array`` for ``xarray.DataArray``, raw ``write_message``,
    optional template cloning (bytes or multi-message file path), and on-the-fly
    ``JumpInfo`` collection.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        mode: str = "wb",
        *,
        append: bool = False,
        atomic: bool = True,
        template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
        packing: str | None | Any = _UNSET,
        bits_per_value: int | None | Any = _UNSET,
        decimal_scale_factor: int | None | Any = _UNSET,
        precision: int | Any = _UNSET,
        edition: int | Any = _UNSET,
        sub_index: int = 0,
        definitions_path: Sequence[str | os.PathLike[str]] | None = None,
        key_overrides: Mapping[str, Any] | None = None,
        grib_keys: Mapping[str, Any] | None = None,
        collect_jump_info: bool = False,
        jump_info_path: str | os.PathLike[str] | None = None,
        no_warn: bool = False,
        compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
        compression_level: int | None = None,
        progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
        wavefront_bytes: int | None = None,
        pdt: int | float | str | None = None,
        grid_type: str | None = None,
        wave_spectra: Mapping[str, Any] | None = None,
        quantize_bits: int | None = None,
        quantize_mode: str | None = None,
        num_threads: int | None = None,
    ) -> None:
        if _RustGribWriter is None:
            raise RuntimeError("gribx._gribx_rs extension is not built")
        if sub_index < 0:
            raise ValueError(f"sub_index={sub_index} must be >= 0")
        if wavefront_bytes is not None:
            _validate_positive_int(wavefront_bytes, "wavefront_bytes")

        norm_mode = _normalize_mode(mode)
        eff_append = bool(append) or (norm_mode == "ab")
        template_bytes, template_path = _classify_template(template)
        has_template = template is not None

        ctrl = _resolve_writer_controls(
            grib_keys,
            packing=packing,
            bits_per_value=bits_per_value,
            decimal_scale_factor=decimal_scale_factor,
            precision=precision,
            edition=edition,
            has_template=has_template,
            key_overrides=key_overrides,
            definitions_path=definitions_path,
        )
        _apply_extra_grib_controls(
            ctrl["grib_keys"],
            pdt=pdt,
            grid_type=grid_type,
            wave_spectra=wave_spectra,
            quantize_bits=quantize_bits,
            quantize_mode=quantize_mode,
            num_threads=num_threads,
            wavefront_bytes=wavefront_bytes,
        )

        self._path = os.fspath(path)
        self._mode = "ab" if eff_append else "wb"
        self._append = eff_append
        self._atomic = bool(atomic)
        self._template_bytes = template_bytes
        self._template_path = template_path
        self._grib_keys: dict[str, Any] = ctrl["grib_keys"]
        self._packing: str | None = ctrl["packing"]
        self._packing_explicit: bool = ctrl["packing_explicit"]
        self._bits_per_value: int | None = ctrl["bits_per_value"]
        self._bpv_explicit: bool = ctrl["bpv_explicit"]
        self._decimal_scale_factor: int | None = ctrl["decimal_scale_factor"]
        self._dec_scale_explicit: bool = ctrl["dec_scale_explicit"]
        self._precision: int = ctrl["precision"]
        self._precision_explicit: bool = ctrl["precision_explicit"]
        self._edition: int = ctrl["edition"]
        self._edition_explicit: bool = ctrl["edition_explicit"]
        self._sub_index: int = int(sub_index)
        self._definitions_path: list[str] | None = ctrl["definitions_path"]
        self._key_overrides: dict[str, Any] | None = ctrl["key_overrides"]
        self._collect_jump_info = bool(collect_jump_info) or (jump_info_path is not None)
        self._jump_info_path = (
            os.fspath(jump_info_path) if jump_info_path is not None else None
        )
        self._no_warn = bool(no_warn)
        self._wavefront_bytes: int | None = int(wavefront_bytes) if wavefront_bytes is not None else None

        self._rs = _RustGribWriter(
            self._path,
            append=eff_append,
            atomic=self._atomic,
            template_path=template_path,
            template_bytes=template_bytes,
            definitions_path=self._definitions_path,
            collect_jump_info=self._collect_jump_info,
            compression=compression,
            compression_level=compression_level,
            progress=progress,
        )

    @property
    def compression(self) -> str:
        return str(self._rs.compression)

    @property
    def raw_bytes_written(self) -> int:
        return int(self._rs.raw_bytes_written)

    @property
    def compressed_bytes_written(self) -> int:
        return int(self._rs.compressed_bytes_written)

    @property
    def path(self) -> str:
        return self._path

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def closed(self) -> bool:
        return bool(self._rs.closed)

    @property
    def bytes_written(self) -> int:
        return int(self._rs.bytes_written)

    @property
    def message_count(self) -> int:
        return int(self._rs.message_count)

    @property
    def jump_infos(self) -> list[JumpInfo]:
        return list(self._rs.jump_infos)

    def _effective_wavefront_bytes(self, *, wavefront_bytes: int | None = None) -> int | None:
        if wavefront_bytes is not None:
            if isinstance(wavefront_bytes, bool) or int(wavefront_bytes) < 1:
                raise ValueError(f"wavefront_bytes must be >= 1, got {wavefront_bytes!r}")
            return int(wavefront_bytes)
        if self._wavefront_bytes is not None:
            return self._wavefront_bytes
        try:
            from .planner import current_resource_budget

            active = current_resource_budget()
        except (ImportError, AttributeError, RuntimeError):
            return None
        if active is None:
            return None
        if active.get("wavefront_bytes") is not None:
            return max(1, int(active["wavefront_bytes"]))
        if active.get("max_mem_bytes") is not None:
            try:
                from .planner import plan_io_budget

                plan = plan_io_budget()
                if plan.get("wavefront_bytes") is not None:
                    return max(1, int(plan["wavefront_bytes"]))
            except (ImportError, AttributeError, RuntimeError):
                pass
            return max(1, int(active["max_mem_bytes"]))
        return None

    def estimate_buffer_bytes(
        self,
        message_count: int = 1,
        points_per_message: int = 0,
        bits_per_value: int = 16,
        itemsize: int = 4,
    ) -> dict[str, int]:
        """Estimate input, encoded, and wavefront buffer sizes for planned GRIB writes."""
        n_msgs = int(message_count)
        n_pts = int(points_per_message)
        bpv = int(bits_per_value)
        isz = int(itemsize)
        if n_msgs < 0:
            raise ValueError(f"message_count must be >= 0, got {n_msgs}")
        if n_pts < 0:
            raise ValueError(f"points_per_message must be >= 0, got {n_pts}")
        if bpv < 0:
            raise ValueError(f"bits_per_value must be >= 0, got {bpv}")
        if isz < 1:
            raise ValueError(f"itemsize must be >= 1, got {isz}")

        input_bytes = n_msgs * n_pts * isz
        packed_bytes = n_msgs * ((n_pts * bpv + 7) // 8)
        header_bytes = n_msgs * (512 if n_pts > 0 else 256)
        encoded_bytes = packed_bytes + header_bytes
        template_bytes = len(self._template_bytes) if self._template_bytes is not None else 0
        total_bytes = input_bytes + encoded_bytes + template_bytes

        wf = self._effective_wavefront_bytes()
        if wf is None:
            try:
                from .planner import plan_io_budget

                per_msg_enc = encoded_bytes // max(1, n_msgs)
                plan = plan_io_budget(
                    message_count=max(1, n_msgs),
                    points_per_message=n_pts,
                    itemsize=isz,
                    compressed_bytes_per_message=per_msg_enc,
                )
                wf = max(1, int(plan.get("wavefront_bytes") or 64 * 1024 * 1024))
            except (ImportError, AttributeError, RuntimeError):
                wf = 64 * 1024 * 1024

        per_msg_bytes = max(1, (input_bytes + encoded_bytes) // max(1, n_msgs)) if n_msgs > 0 else 1
        recommended_batch_messages = max(1, wf // per_msg_bytes)
        return {
            "message_count": n_msgs,
            "points_per_message": n_pts,
            "input_bytes": input_bytes,
            "encoded_bytes": encoded_bytes,
            "template_bytes": template_bytes,
            "total_bytes": total_bytes,
            "wavefront_bytes": int(wf),
            "recommended_batch_messages": recommended_batch_messages,
        }

    def _wavefront_batch_size(
        self,
        *,
        n_messages: int,
        points_per_message: int,
        bits_per_value: int | None,
        itemsize: int,
        wavefront_bytes: int | None,
        bundle_submessages: bool,
    ) -> int:
        if bundle_submessages or n_messages <= 1:
            return n_messages
        eff_wf = self._effective_wavefront_bytes(wavefront_bytes=wavefront_bytes)
        if eff_wf is None:
            return n_messages
        bpv = 16 if bits_per_value is None else int(bits_per_value)
        est = self.estimate_buffer_bytes(
            message_count=1,
            points_per_message=max(0, int(points_per_message)),
            bits_per_value=bpv,
            itemsize=max(1, int(itemsize)),
        )
        per_msg = max(1, est["input_bytes"] + est["encoded_bytes"])
        return max(1, min(n_messages, eff_wf // per_msg))

    def _ensure_open(self) -> None:
        if self._rs.closed:
            raise ValueError("I/O operation on closed GribWriter")

    @staticmethod
    def _merge_override_dicts(
        base: dict[str, Any] | None,
        overlay: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if overlay is None:
            return base
        if not isinstance(overlay, Mapping):
            raise TypeError(f"key_overrides must be a mapping, got {type(overlay).__name__}")
        clean = {str(k): _normalize_value(v) for k, v in overlay.items()}
        _apply_extra_grib_controls(clean)
        if base is None:
            return clean
        merged = dict(base)
        merged.update(clean)
        return merged

    def _merge_key_overrides(
        self,
        call_ko: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        return self._merge_override_dicts(self._key_overrides, call_ko)

    def _default_call_controls(self, has_tpl: bool) -> tuple[str | None, int | None, int | None]:
        default_pack = self._packing if (self._packing_explicit or not has_tpl) else None
        default_bpv = self._bits_per_value if (self._bpv_explicit or not has_tpl) else None
        default_dec = self._decimal_scale_factor if (self._dec_scale_explicit or not has_tpl) else None
        return default_pack, default_bpv, default_dec

    def write(self, values: Any, **meta: Any) -> int:
        """Encode and stream a single GRIB1/GRIB2 message."""
        self._ensure_open()
        raw = np.asarray(values)
        call_meta = dict(self._grib_keys)
        call_meta.update(meta)

        raw_tmpl = call_meta.pop("template", None)
        call_tpl_bytes, call_tpl_path = _classify_template(raw_tmpl)
        has_tpl = (
            raw_tmpl is not None
            or self._template_bytes is not None
            or self._template_path is not None
        )
        default_pack, default_bpv, default_dec = self._default_call_controls(has_tpl)

        sub_idx_explicit = "sub_index" in call_meta
        clean_meta, enc = _encode_kwargs_from_meta(call_meta)

        if "packing" in call_meta or "packingType" in call_meta:
            raw_p = call_meta.get("packing") if "packing" in call_meta else call_meta.get("packingType")
            packing: str | None = (None if has_tpl else "simple") if raw_p is None else enc["packing"]
        else:
            packing = default_pack

        if "bits_per_value" in call_meta or "bitsPerValue" in call_meta:
            raw_bpv = call_meta.get("bits_per_value") if "bits_per_value" in call_meta else call_meta.get("bitsPerValue")
            bpv: int | None = (None if has_tpl else 16) if raw_bpv is None else enc["bits_per_value"]
        else:
            bpv = default_bpv

        if "decimal_scale_factor" in call_meta or "decimalScaleFactor" in call_meta:
            raw_dec = (
                call_meta.get("decimal_scale_factor")
                if "decimal_scale_factor" in call_meta
                else call_meta.get("decimalScaleFactor")
            )
            dec_scale: int | None = (None if has_tpl else 0) if raw_dec is None else enc["decimal_scale_factor"]
        else:
            dec_scale = default_dec

        precision = enc["precision"] if "precision" in call_meta else self._precision
        ed_explicit = ("edition" in call_meta) or self._edition_explicit
        edition = enc["edition"] if "edition" in call_meta else self._edition
        if edition not in (1, 2):
            raise ValueError(f"unsupported GRIB edition {edition!r}, expected 1 or 2")
        defs_list = enc["definitions_path"] if "definitions_path" in call_meta else self._definitions_path
        ko = self._merge_key_overrides(enc["key_overrides"])

        arr = _contiguous_float_array(raw, bits_per_value=bpv)
        if not has_tpl:
            _infer_array_grid_meta(arr, clean_meta)

        if call_tpl_path is not None:
            return int(
                self._rs.write_batch_contiguous(
                    arr.reshape(1, -1),
                    [clean_meta],
                    packing=packing,
                    bits_per_value=bpv,
                    decimal_scale_factor=dec_scale,
                    precision=precision,
                    definitions_path=defs_list,
                    edition=(edition if ed_explicit else None),
                    template_path=call_tpl_path,
                    sub_indices=([enc["sub_index"]] if sub_idx_explicit else None),
                    key_overrides=ko,
                )
            )

        if sub_idx_explicit:
            sub_idx_arg: int | None = enc["sub_index"]
        elif self._sub_index != 0:
            sub_idx_arg = self._sub_index
        else:
            sub_idx_arg = None

        uses_tpl_file = (call_tpl_bytes is None) and (self._template_path is not None)
        eff_ed_arg = edition if (ed_explicit or not uses_tpl_file) else None

        return int(
            self._rs.write_one(
                arr,
                clean_meta,
                packing=packing,
                bits_per_value=bpv,
                decimal_scale_factor=dec_scale,
                precision=precision,
                template=call_tpl_bytes,
                definitions_path=defs_list,
                edition=eff_ed_arg,
                sub_index=sub_idx_arg,
                key_overrides=ko,
            )
        )

    def _prepare_batch_rows(
        self,
        metas_seq: Sequence[Mapping[str, Any] | None],
        si_list: Sequence[int | None],
        batch_gk: dict[str, Any],
        *,
        eff_packing: str | None,
        eff_bpv: int | None,
        eff_dec: int | None,
        eff_prec: int,
        eff_edition: int,
        ed_explicit: bool,
        has_tpl: bool,
        bundle_submessages: bool,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, m_in in enumerate(metas_seq):
            row_meta = dict(batch_gk)
            if m_in is not None:
                row_meta.update(m_in)
            clean_row, row_enc = _encode_kwargs_from_meta(row_meta)
            row_has_tpl = (row_enc["template"] is not None) or has_tpl

            if m_in is not None and ("packing" in m_in or "packingType" in m_in):
                raw_p = m_in.get("packing") if "packing" in m_in else m_in.get("packingType")
                row_pack: str | None = (
                    (None if row_has_tpl else "simple") if raw_p is None else row_enc["packing"]
                )
            else:
                row_pack = eff_packing

            if m_in is not None and ("bits_per_value" in m_in or "bitsPerValue" in m_in):
                raw_bpv = (
                    m_in.get("bits_per_value")
                    if "bits_per_value" in m_in
                    else m_in.get("bitsPerValue")
                )
                row_bpv: int | None = (
                    (None if row_has_tpl else 16) if raw_bpv is None else row_enc["bits_per_value"]
                )
            else:
                row_bpv = eff_bpv

            if m_in is not None and ("decimal_scale_factor" in m_in or "decimalScaleFactor" in m_in):
                raw_dec = (
                    m_in.get("decimal_scale_factor")
                    if "decimal_scale_factor" in m_in
                    else m_in.get("decimalScaleFactor")
                )
                row_dec: int | None = (
                    (None if row_has_tpl else 0)
                    if raw_dec is None
                    else row_enc["decimal_scale_factor"]
                )
            else:
                row_dec = eff_dec

            row_prec = row_enc["precision"] if (m_in is not None and "precision" in m_in) else eff_prec
            row_ed_exp = (m_in is not None and "edition" in m_in) or ed_explicit
            row_ed = row_enc["edition"] if (m_in is not None and "edition" in m_in) else eff_edition
            if row_ed not in (1, 2):
                raise ValueError(f"unsupported GRIB edition {row_ed!r}, expected 1 or 2")
            if row_ed == 1 and bundle_submessages:
                raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

            row_si = row_enc["sub_index"] if (m_in is not None and "sub_index" in m_in) else si_list[idx]
            row_defs = (
                row_enc["definitions_path"]
                if (m_in is not None and "definitions_path" in m_in)
                else self._definitions_path
            )
            rows.append(
                {
                    "meta": clean_row,
                    "packing": row_pack,
                    "bpv": row_bpv,
                    "dec": row_dec,
                    "precision": row_prec,
                    "edition": row_ed,
                    "edition_explicit": row_ed_exp,
                    "template": row_enc["template"],
                    "sub_index": row_si,
                    "key_overrides": row_enc["key_overrides"],
                    "definitions_path": row_defs,
                }
            )
        return rows

    def write_batch(
        self,
        values_batch: Any,
        metas: Sequence[Mapping[str, Any] | None] | None = None,
        *,
        packing: str | None | Any = _UNSET,
        bits_per_value: int | None | Any = _UNSET,
        decimal_scale_factor: int | None | Any = _UNSET,
        precision: int | Any = _UNSET,
        edition: int | Any = _UNSET,
        template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
        sub_index: int | Sequence[int] | None = None,
        key_overrides: Mapping[str, Any] | None = None,
        grib_keys: Mapping[str, Any] | None = None,
        bundle_submessages: bool = False,
        wavefront_bytes: int | None = None,
        pdt: int | float | str | None = None,
        grid_type: str | None = None,
        wave_spectra: Mapping[str, Any] | None = None,
        quantize_bits: int | None = None,
        quantize_mode: str | None = None,
        num_threads: int | None = None,
    ) -> int:
        """Encode and stream a batch of fields in parallel via Rayon inside ``py.detach``."""
        self._ensure_open()
        call_tpl_bytes, call_tpl_path = _classify_template(template)
        has_tpl = (
            template is not None
            or self._template_bytes is not None
            or self._template_path is not None
        )
        default_pack, default_bpv, default_dec = self._default_call_controls(has_tpl)

        batch_gk = dict(self._grib_keys)
        if grib_keys:
            batch_gk.update({k: _normalize_value(v) for k, v in grib_keys.items() if v is not None})
        _apply_extra_grib_controls(
            batch_gk,
            pdt=pdt,
            grid_type=grid_type,
            wave_spectra=wave_spectra,
            quantize_bits=quantize_bits,
            quantize_mode=quantize_mode,
            num_threads=num_threads,
            wavefront_bytes=wavefront_bytes,
        )
        gk_clean, gk_enc = _encode_kwargs_from_meta(batch_gk)
        gk_pack = gk_enc["packing"] if ("packing" in batch_gk or "packingType" in batch_gk) else None
        gk_bpv = (
            gk_enc["bits_per_value"]
            if ("bits_per_value" in batch_gk or "bitsPerValue" in batch_gk)
            else None
        )
        gk_dec = (
            gk_enc["decimal_scale_factor"]
            if ("decimal_scale_factor" in batch_gk or "decimalScaleFactor" in batch_gk)
            else None
        )
        gk_prec = gk_enc["precision"] if "precision" in batch_gk else None
        gk_ed = gk_enc["edition"] if "edition" in batch_gk else None

        if packing is _UNSET:
            eff_packing = gk_pack if gk_pack is not None else default_pack
        elif packing is None:
            eff_packing = None if has_tpl else "simple"
        else:
            eff_packing = str(packing)

        if bits_per_value is _UNSET:
            eff_bpv = gk_bpv if gk_bpv is not None else default_bpv
        elif bits_per_value is None:
            eff_bpv = None if has_tpl else 16
        else:
            eff_bpv = int(bits_per_value)

        if eff_bpv is not None and not (0 <= eff_bpv <= 64):
            raise ValueError(f"bits_per_value={eff_bpv} must be in 0..=64")

        if decimal_scale_factor is _UNSET:
            eff_dec = gk_dec if gk_dec is not None else default_dec
        elif decimal_scale_factor is None:
            eff_dec = None if has_tpl else 0
        else:
            eff_dec = int(decimal_scale_factor)

        eff_prec = gk_prec if (precision is _UNSET and gk_prec is not None) else (self._precision if precision is _UNSET else int(precision))
        ed_explicit = (edition is not _UNSET) or (gk_ed is not None) or self._edition_explicit
        eff_edition = gk_ed if (edition is _UNSET and gk_ed is not None) else (self._edition if edition is _UNSET else int(edition))
        if eff_edition not in (1, 2):
            raise ValueError(f"unsupported GRIB edition {eff_edition!r}, expected 1 or 2")
        if eff_edition == 1 and bundle_submessages:
            raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

        eff_ko = self._merge_key_overrides(gk_enc["key_overrides"])
        eff_ko = self._merge_override_dicts(eff_ko, key_overrides)
        uses_tpl_file = (call_tpl_path is not None) or (
            call_tpl_bytes is None and template is None and self._template_path is not None
        )

        is_ndarray_batch = isinstance(values_batch, np.ndarray) and values_batch.ndim >= 2
        if is_ndarray_batch:
            n_items = int(values_batch.shape[0])
            if metas is not None and len(metas) != n_items:
                raise ValueError(
                    f"values_batch length ({n_items}) != metas length ({len(metas)})"
                )
            metas_seq: list[Mapping[str, Any] | None] = (
                list(metas) if metas is not None else [None] * n_items
            )
        else:
            vals_seq = list(values_batch)
            n_items = len(vals_seq)
            if metas is None:
                metas_seq = [None] * n_items
            else:
                metas_seq = list(metas)
                if len(metas_seq) != n_items:
                    raise ValueError(
                        f"values_batch length ({n_items}) != metas length ({len(metas_seq)})"
                    )
        if n_items == 0:
            return 0

        if sub_index is None:
            si_list: list[int | None] = [
                None
                if (self._sub_index == 0 and (self._template_path is not None or call_tpl_path is not None))
                else self._sub_index
            ] * n_items
        elif isinstance(sub_index, int):
            si_list = [sub_index] * n_items
        else:
            si_list = [int(s) for s in sub_index]
            if len(si_list) != n_items:
                raise ValueError(f"sub_index length ({len(si_list)}) != values_batch length ({n_items})")

        rows = self._prepare_batch_rows(
            metas_seq,
            si_list,
            gk_clean,
            eff_packing=eff_packing,
            eff_bpv=eff_bpv,
            eff_dec=eff_dec,
            eff_prec=eff_prec,
            eff_edition=eff_edition,
            ed_explicit=ed_explicit,
            has_tpl=has_tpl,
            bundle_submessages=bundle_submessages,
        )

        first = rows[0]
        is_homogeneous = all(
            r["template"] is None
            and r["definitions_path"] == self._definitions_path
            and r["packing"] == first["packing"]
            and r["bpv"] == first["bpv"]
            and r["dec"] == first["dec"]
            and r["precision"] == first["precision"]
            and r["edition"] == first["edition"]
            and r["edition_explicit"] == first["edition_explicit"]
            and r["key_overrides"] == first["key_overrides"]
            for r in rows
        )

        # Contiguous fast path for 2D+ ndarray or equal-size per-call template_path
        can_use_contiguous = False
        arr_2d: np.ndarray | None = None
        if is_homogeneous:
            common_bpv = first["bpv"]
            if is_ndarray_batch:
                can_use_contiguous = True
                arr = _contiguous_float_array(values_batch, bits_per_value=common_bpv)
                spatial_shape = values_batch.shape[1:]
                arr_2d = arr.reshape(n_items, -1)
                if not has_tpl and len(spatial_shape) == 2:
                    for r in rows:
                        m = r["meta"]
                        grid_type = m.get("gridType", "regular_ll")
                        if (
                            "Nx" not in m
                            and "Ni" not in m
                            and "Ny" not in m
                            and "Nj" not in m
                            and grid_type
                            not in (
                                "reduced_gg",
                                "azimuth_range",
                                "cross_section",
                                "Hovmoller",
                                "hovmoller",
                                "time_section",
                            )
                        ):
                            m["Ny"], m["Nx"] = int(spatial_shape[0]), int(spatial_shape[1])
            elif call_tpl_path is not None:
                arrays = [_contiguous_float_array(np.asarray(v), bits_per_value=common_bpv) for v in vals_seq]
                if len({a.size for a in arrays}) == 1:
                    can_use_contiguous = True
                    arr_2d = np.ascontiguousarray(np.stack([a.ravel() for a in arrays], axis=0))

        if can_use_contiguous and arr_2d is not None:
            common_ko = self._merge_override_dicts(eff_ko, first["key_overrides"])
            sub_idx_list = (
                [int(r["sub_index"]) for r in rows]
                if all(r["sub_index"] is not None for r in rows)
                else None
            )
            step = self._wavefront_batch_size(
                n_messages=n_items,
                points_per_message=int(arr_2d.shape[1]),
                bits_per_value=first["bpv"],
                itemsize=int(arr_2d.dtype.itemsize),
                wavefront_bytes=wavefront_bytes,
                bundle_submessages=bundle_submessages,
            )
            eff_ed_arg = (
                first["edition"] if (first["edition_explicit"] or not uses_tpl_file) else None
            )
            metas_list = [r["meta"] for r in rows]
            total_written = 0
            for w_start in range(0, n_items, step):
                w_end = min(n_items, w_start + step)
                total_written += int(
                    self._rs.write_batch_contiguous(
                        arr_2d[w_start:w_end],
                        metas_list[w_start:w_end],
                        packing=first["packing"],
                        bits_per_value=first["bpv"],
                        decimal_scale_factor=first["dec"],
                        precision=first["precision"],
                        definitions_path=self._definitions_path,
                        edition=eff_ed_arg,
                        template_bytes=call_tpl_bytes,
                        template_path=call_tpl_path,
                        sub_indices=(sub_idx_list[w_start:w_end] if sub_idx_list is not None else None),
                        key_overrides=common_ko,
                        bundle_submessages=bundle_submessages,
                    )
                )
            return total_written

        src_vals = values_batch if is_ndarray_batch else vals_seq
        batch_items: list[tuple[tuple[Any, ...], int | None, list[str] | None]] = []
        for v_raw, r in zip(src_vals, rows):
            row_tmpl = r["template"] if r["template"] is not None else call_tpl_bytes
            arr = _contiguous_float_array(np.asarray(v_raw), bits_per_value=r["bpv"])
            if row_tmpl is None and self._template_bytes is None and self._template_path is None and call_tpl_path is None:
                _infer_array_grid_meta(arr, r["meta"])
            row_uses_tpl_file = (row_tmpl is None) and uses_tpl_file
            row_ed_arg = r["edition"] if (r["edition_explicit"] or not row_uses_tpl_file) else None
            tup = (
                arr,
                r["meta"],
                r["packing"],
                r["bpv"],
                r["dec"],
                r["precision"],
                row_tmpl,
                r["sub_index"],
                r["key_overrides"],
            )
            batch_items.append((tup, row_ed_arg, r["definitions_path"]))

        max_pts = max((int(t[0][0].size) for t in batch_items), default=0)
        max_isz = max((int(t[0][0].dtype.itemsize) for t in batch_items), default=4)
        step = self._wavefront_batch_size(
            n_messages=len(batch_items),
            points_per_message=max_pts,
            bits_per_value=eff_bpv,
            itemsize=max_isz,
            wavefront_bytes=wavefront_bytes,
            bundle_submessages=bundle_submessages,
        )
        total_written = 0
        idx = 0
        while idx < len(batch_items):
            cur_ed = batch_items[idx][1]
            cur_defs = batch_items[idx][2]
            end = idx + 1
            while end < len(batch_items) and batch_items[end][1] == cur_ed and batch_items[end][2] == cur_defs:
                end += 1
            group_tuples = [item[0] for item in batch_items[idx:end]]
            for w_start in range(0, len(group_tuples), step):
                w_end = min(len(group_tuples), w_start + step)
                total_written += int(
                    self._rs.write_batch(
                        group_tuples[w_start:w_end],
                        definitions_path=cur_defs,
                        edition=cur_ed,
                        key_overrides=eff_ko,
                        bundle_submessages=bundle_submessages,
                        template_path=call_tpl_path,
                    )
                )
            idx = end
        return total_written

    def _prepare_array_fields(
        self,
        da: xr.DataArray,
        *,
        grib_keys: Mapping[str, Any] | None = None,
        packing: str | None | Any = _UNSET,
        bits_per_value: int | None | Any = _UNSET,
        decimal_scale_factor: int | None | Any = _UNSET,
        precision: int | Any = _UNSET,
        edition: int | Any = _UNSET,
        template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
        sub_index: int | None = None,
        key_overrides: Mapping[str, Any] | None = None,
        strict: bool = True,
        bundle_submessages: bool = False,
        no_warn: bool | None = None,
        wavefront_bytes: int | None = None,
        pdt: int | float | str | None = None,
        grid_type: str | None = None,
        wave_spectra: Mapping[str, Any] | None = None,
        quantize_bits: int | None = None,
        quantize_mode: str | None = None,
        num_threads: int | None = None,
        global_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve per-array encoding controls, fields, and template indices."""
        self._ensure_open()
        xr = _import_xarray()
        if not isinstance(da, xr.DataArray):
            raise TypeError(f"write_array expected xarray.DataArray, got {type(da).__name__}")

        call_tpl_bytes, call_tpl_path = _classify_template(template)
        has_tpl = (
            template is not None
            or self._template_bytes is not None
            or self._template_path is not None
        )
        uses_tpl_file = (
            call_tpl_path is not None
            or (template is None and self._template_path is not None)
        )

        eff_gk = dict(self._grib_keys)
        if grib_keys:
            eff_gk.update({k: _normalize_value(v) for k, v in grib_keys.items() if v is not None})
        _apply_extra_grib_controls(
            eff_gk,
            pdt=pdt,
            grid_type=grid_type,
            wave_spectra=wave_spectra,
            quantize_bits=quantize_bits,
            quantize_mode=quantize_mode,
            num_threads=num_threads,
            wavefront_bytes=wavefront_bytes,
        )
        gk_pack = eff_gk.pop("packingType", None)
        gk_bpv = eff_gk.pop("bitsPerValue", None)
        gk_dec = eff_gk.pop("decimalScaleFactor", None)
        gk_prec = eff_gk.pop("precision", None)
        gk_ed = eff_gk.pop("edition", None)

        default_pack, default_bpv, default_dec = self._default_call_controls(has_tpl)
        if packing is _UNSET:
            eff_packing = str(gk_pack) if gk_pack is not None else default_pack
        elif packing is None:
            eff_packing = None if has_tpl else "simple"
        else:
            eff_packing = str(packing)

        if bits_per_value is _UNSET:
            eff_bpv = int(gk_bpv) if gk_bpv is not None else default_bpv
        elif bits_per_value is None:
            eff_bpv = None if has_tpl else 16
        else:
            eff_bpv = int(bits_per_value)

        if eff_bpv is not None and not (0 <= eff_bpv <= 64):
            raise ValueError(f"bits_per_value={eff_bpv} must be in 0..=64")

        if decimal_scale_factor is _UNSET:
            eff_dec = int(gk_dec) if gk_dec is not None else default_dec
        elif decimal_scale_factor is None:
            eff_dec = None if has_tpl else 0
        else:
            eff_dec = int(decimal_scale_factor)

        eff_prec = int(gk_prec) if (precision is _UNSET and gk_prec is not None) else (self._precision if precision is _UNSET else int(precision))
        ed_explicit = (edition is not _UNSET) or (gk_ed is not None) or self._edition_explicit
        eff_ed = int(gk_ed) if (edition is _UNSET and gk_ed is not None) else (self._edition if edition is _UNSET else int(edition))
        if eff_ed not in (1, 2):
            raise ValueError(f"unsupported GRIB edition {eff_ed!r}, expected 1 or 2")
        if eff_ed == 1 and bundle_submessages:
            raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

        eff_ko = self._merge_key_overrides(key_overrides)
        var_name = str(da.name) if da.name is not None else (
            str(da.attrs.get("GRIB_cfVarName") or da.attrs.get("GRIB_shortName") or "unknown")
        )
        if var_name in ("undef",):
            var_name = "unknown"

        arr_2d, field_metas = _prepare_var_fields(
            var_name,
            da,
            dict(global_meta) if global_meta else {},
            eff_gk,
            no_warn=(self._no_warn if no_warn is None else bool(no_warn)),
            bits_per_value=eff_bpv,
            has_template=has_tpl,
            strip_attr_param=(uses_tpl_file and sub_index is None),
            definitions_path=self._definitions_path,
            edition=eff_ed,
        )
        n_fields = len(field_metas)

        tpl_entry_indices: list[int] | None = None
        sub_indices: list[int] | None = None
        if n_fields > 0:
            if uses_tpl_file:
                if sub_index is not None:
                    if call_tpl_path is None and self._template_path is not None:
                        tpl_entry_indices = [int(sub_index)] * n_fields
                    else:
                        sub_indices = [int(sub_index)] * n_fields
                else:
                    match_sn, match_cf, match_pid, fb_sn, fb_pid = _resolve_template_match_keys(
                        var_name, da, eff_gk
                    )
                    if call_tpl_path is None:
                        matched = self._rs.match_template_entries(
                            short_name=match_sn,
                            cf_var_name=match_cf,
                            param_id=match_pid,
                        )
                        if not matched and (fb_sn is not None or fb_pid is not None):
                            matched = self._rs.match_template_entries(
                                short_name=fb_sn,
                                cf_var_name=None,
                                param_id=fb_pid,
                            )
                    else:
                        if _probe_file_metadata is None:
                            raise RuntimeError("gribx._gribx_rs extension is not built")
                        tpl_entries = _probe_file_metadata(
                            os.fspath(call_tpl_path),
                            prefer_local=False,
                            definitions_path=self._definitions_path,
                        )
                        if not tpl_entries:
                            raise ValueError(
                                f"template file {os.fspath(call_tpl_path)!r} contains no valid GRIB messages"
                            )
                        matched = _match_entries_from_metas(tpl_entries, match_sn, match_cf, match_pid)
                        if not matched and (fb_sn is not None or fb_pid is not None):
                            matched = _match_entries_from_metas(tpl_entries, fb_sn, None, fb_pid)
                    if not matched:
                        raise ValueError(
                            f"no template messages matched variable '{var_name}' "
                            f"(shortName={match_sn!r}, paramId={match_pid!r})"
                        )
                    if strict and len(matched) != n_fields:
                        raise ValueError(
                            f"strict=True: variable '{var_name}' has {n_fields} field(s), "
                            f"but template has {len(matched)} matching message(s)"
                        )
                    if not strict and n_fields > len(matched):
                        raise ValueError(
                            f"variable '{var_name}' has {n_fields} field(s), "
                            f"exceeding the {len(matched)} matching message(s) in template"
                        )
                    tpl_entry_indices = matched[:n_fields]
            elif call_tpl_bytes is not None or (template is None and self._template_bytes is not None):
                si = self._sub_index if sub_index is None else int(sub_index)
                sub_indices = [si] * n_fields

        return {
            "arr_2d": arr_2d,
            "field_metas": field_metas,
            "packing": eff_packing,
            "bpv": eff_bpv,
            "dec": eff_dec,
            "precision": eff_prec,
            "edition": eff_ed,
            "edition_explicit": ed_explicit,
            "key_overrides": eff_ko,
            "call_tpl_bytes": call_tpl_bytes,
            "call_tpl_path": call_tpl_path,
            "uses_tpl_file": uses_tpl_file,
            "sub_indices": sub_indices,
            "tpl_entry_indices": tpl_entry_indices,
        }

    def _write_arrays(
        self,
        arrays: Sequence[xr.DataArray],
        *,
        strict: bool = True,
        bundle_submessages: bool = False,
        no_warn: bool | None = None,
        wavefront_bytes: int | None = None,
        global_meta: Mapping[str, Any] | None = None,
    ) -> int:
        """Encode multiple ``xarray.DataArray`` objects together, bundling across variables."""
        all_vals: list[np.ndarray] = []
        all_metas: list[dict[str, Any]] = []
        all_si: list[int] = []
        use_si = False
        for da in arrays:
            prep = self._prepare_array_fields(
                da,
                strict=strict,
                bundle_submessages=bundle_submessages,
                no_warn=no_warn,
                wavefront_bytes=wavefront_bytes,
                global_meta=global_meta,
            )
            arr_2d = prep["arr_2d"]
            field_metas = prep["field_metas"]
            if not field_metas:
                continue
            si_list = (
                prep["tpl_entry_indices"]
                if prep["tpl_entry_indices"] is not None
                else prep["sub_indices"]
            )
            if si_list is not None:
                use_si = True
                all_si.extend(si_list)
            for i, m in enumerate(field_metas):
                all_vals.append(arr_2d[i])
                all_metas.append(m)
        if not all_vals:
            return 0
        return self.write_batch(
            all_vals,
            all_metas,
            sub_index=(all_si if use_si else None),
            bundle_submessages=bundle_submessages,
            wavefront_bytes=wavefront_bytes,
        )

    def write_array(
        self,
        da: xr.DataArray,
        *,
        grib_keys: Mapping[str, Any] | None = None,
        packing: str | None | Any = _UNSET,
        bits_per_value: int | None | Any = _UNSET,
        decimal_scale_factor: int | None | Any = _UNSET,
        precision: int | Any = _UNSET,
        edition: int | Any = _UNSET,
        template: bytes | bytearray | memoryview | str | os.PathLike[str] | None = None,
        sub_index: int | None = None,
        key_overrides: Mapping[str, Any] | None = None,
        strict: bool = True,
        bundle_submessages: bool = False,
        no_warn: bool | None = None,
        wavefront_bytes: int | None = None,
        pdt: int | float | str | None = None,
        grid_type: str | None = None,
        wave_spectra: Mapping[str, Any] | None = None,
        quantize_bits: int | None = None,
        quantize_mode: str | None = None,
        num_threads: int | None = None,
        _global_meta: Mapping[str, Any] | None = None,
    ) -> int:
        """Encode and stream an ``xarray.DataArray`` using zero-copy ``PyReadonlyArray`` borrowing."""
        prep = self._prepare_array_fields(
            da,
            grib_keys=grib_keys,
            packing=packing,
            bits_per_value=bits_per_value,
            decimal_scale_factor=decimal_scale_factor,
            precision=precision,
            edition=edition,
            template=template,
            sub_index=sub_index,
            key_overrides=key_overrides,
            strict=strict,
            bundle_submessages=bundle_submessages,
            no_warn=no_warn,
            wavefront_bytes=wavefront_bytes,
            pdt=pdt,
            grid_type=grid_type,
            wave_spectra=wave_spectra,
            quantize_bits=quantize_bits,
            quantize_mode=quantize_mode,
            num_threads=num_threads,
            global_meta=_global_meta,
        )
        arr_2d = prep["arr_2d"]
        field_metas = prep["field_metas"]
        n_fields = len(field_metas)
        if n_fields == 0:
            return 0
        eff_bpv = prep["bpv"]
        sub_indices = prep["sub_indices"]
        tpl_entry_indices = prep["tpl_entry_indices"]
        step = self._wavefront_batch_size(
            n_messages=n_fields,
            points_per_message=(int(arr_2d.shape[1]) if arr_2d.ndim >= 2 else int(arr_2d.size)),
            bits_per_value=eff_bpv,
            itemsize=int(arr_2d.dtype.itemsize),
            wavefront_bytes=wavefront_bytes,
            bundle_submessages=bundle_submessages,
        )
        eff_ed_arg = prep["edition"] if (prep["edition_explicit"] or not prep["uses_tpl_file"]) else None
        total_written = 0
        for w_start in range(0, n_fields, step):
            w_end = min(n_fields, w_start + step)
            total_written += int(
                self._rs.write_batch_contiguous(
                    arr_2d[w_start:w_end],
                    field_metas[w_start:w_end],
                    packing=prep["packing"],
                    bits_per_value=eff_bpv,
                    decimal_scale_factor=prep["dec"],
                    precision=prep["precision"],
                    definitions_path=self._definitions_path,
                    edition=eff_ed_arg,
                    template_bytes=prep["call_tpl_bytes"],
                    template_path=prep["call_tpl_path"],
                    sub_indices=(sub_indices[w_start:w_end] if sub_indices is not None else None),
                    tpl_entry_indices=(tpl_entry_indices[w_start:w_end] if tpl_entry_indices is not None else None),
                    match_spec=None,
                    key_overrides=prep["key_overrides"],
                    bundle_submessages=bundle_submessages,
                )
            )
        return total_written

    def write_message(self, raw_bytes: bytes | bytearray | memoryview) -> int:
        """Write raw pre-encoded GRIB bytes directly to the buffered stream."""
        self._ensure_open()
        return int(self._rs.write_message(raw_bytes))

    def flush(self) -> None:
        """Flush buffered bytes to the underlying file handle."""
        self._ensure_open()
        self._rs.flush()

    def close(self) -> None:
        """Flush, close the file, finalize atomic replacement, and write any JumpInfo sidecar."""
        if self._rs.closed:
            return
        self._rs.close()
        if self._jump_info_path is not None:
            _write_jump_info_sidecar(self._jump_info_path, self.jump_infos)

    def __enter__(self) -> GribWriter:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        if exc_type is not None:
            self._rs.abort()
        else:
            self.close()
        return False


canonical_dataset_to_grib = to_grib
