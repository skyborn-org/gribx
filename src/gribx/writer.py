"""Pure-Rust GRIB2 encoding and xarray-to-GRIB2 writer for gribx."""

from __future__ import annotations

import datetime
import itertools
import logging
import math
import os
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from . import (
    encode_grib2_message,
    lookup_grib2_param,
    write_grib2_messages,
)

sys.dont_write_bytecode = True

LOG = logging.getLogger(__name__)

_KNOWN_LEVEL_COORDS = (
    "isobaricInhPa",
    "isobaricInPa",
    "heightAboveGround",
    "hybrid",
    "depthBelowLand",
    "depthBelowLandLayer",
    "sigma",
    "surface",
    "meanSea",
    "tropopause",
    "entireAtmosphere",
    "nominalTop",
    "isothermZero",
    "potentialVorticity",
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
_PACKING_META_KEYS = ("packingType", "bitsPerValue", "decimalScaleFactor", "precision")


def _normalize_value(value: Any) -> Any:
    """Convert NumPy scalars/arrays into plain Python types for PyO3 dict extraction."""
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
    return value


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

    elif layout_kind == "hovmoller":
        nt = int(da.sizes["time_step"])
        nh = int(da.sizes["horizontal"])
        meta.setdefault("numberOfHorizontalPoints", nh)
        meta.setdefault("numberOfTimeSteps", nt)
        meta.setdefault("numberOfPoints", nt * nh)
        meta.setdefault("gridType", "Hovmoller")

    elif layout_kind == "yx":
        ny = int(da.sizes["y"])
        nx = int(da.sizes["x"])
        meta["Nx"] = nx
        meta["Ni"] = nx
        meta["Ny"] = ny
        meta["Nj"] = ny
        if "gridType" not in meta:
            raise ValueError(
                f"2D ('y', 'x') variable {da.name!r} requires 'GRIB_gridType' or grib_keys['gridType']"
            )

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


def _encode_kwargs_from_meta(meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate top-level encoder control arguments from metadata dictionary."""
    clean_meta = {k: _normalize_value(v) for k, v in meta.items() if v is not None}
    packing_type = clean_meta.pop("packingType", None)
    packing_arg = clean_meta.pop("packing", None)
    packing = str(
        packing_arg
        if packing_arg is not None
        else (packing_type if packing_type is not None else "simple")
    )
    bpv_camel = clean_meta.pop("bitsPerValue", None)
    bpv_arg = clean_meta.pop("bits_per_value", None)
    bits_per_value = int(
        bpv_arg if bpv_arg is not None else (bpv_camel if bpv_camel is not None else 16)
    )
    if not (0 <= bits_per_value <= 64):
        raise ValueError(f"bits_per_value={bits_per_value} must be in 0..=64")
    dec_camel = clean_meta.pop("decimalScaleFactor", None)
    dec_arg = clean_meta.pop("decimal_scale_factor", None)
    decimal_scale_factor = int(
        dec_arg if dec_arg is not None else (dec_camel if dec_camel is not None else 0)
    )
    precision = int(clean_meta.pop("precision", 1))
    edition = int(clean_meta.pop("edition", 2))
    template = clean_meta.pop("template", None)
    if template is not None:
        template = bytes(template)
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
        "fallback": fallback,
        "definitions_path": defs_list,
    }


def encode_grib2(values: Any, **meta: Any) -> bytes:
    """Encode a NumPy array and metadata keyword arguments into one raw GRIB1/GRIB2 message."""
    raw = np.asarray(values)
    clean_meta, enc = _encode_kwargs_from_meta(meta)
    target_dtype = (
        np.float32
        if (enc["bits_per_value"] <= 32 and raw.dtype.kind == "f" and raw.dtype.itemsize == 4)
        else np.float64
    )
    arr = np.ascontiguousarray(raw, dtype=target_dtype)
    edition = enc["edition"]
    if edition not in (1, 2):
        raise ValueError(f"unsupported GRIB edition {edition!r}, expected 1 or 2")
    needs_eccodes_jpeg = _validate_fallback_and_packing(enc["packing"], enc["fallback"])
    grid_type = clean_meta.get("gridType", "regular_ll")
    if (
        arr.ndim == 2
        and "Nx" not in clean_meta
        and "Ni" not in clean_meta
        and "Ny" not in clean_meta
        and "Nj" not in clean_meta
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
        clean_meta["Ny"], clean_meta["Nx"] = int(arr.shape[0]), int(arr.shape[1])
    elif (
        arr.ndim == 2
        and grid_type == "azimuth_range"
        and "Nr" not in clean_meta
        and "numberOfRadials" not in clean_meta
        and "Nb" not in clean_meta
        and "numberOfDataBinsAlongRadials" not in clean_meta
    ):
        clean_meta["Nr"], clean_meta["Nb"] = int(arr.shape[0]), int(arr.shape[1])
    elif (
        arr.ndim == 1
        and grid_type == "healpix"
        and "Nside" not in clean_meta
        and "N" not in clean_meta
    ):
        clean_meta["Nside"] = _infer_healpix_nside(int(arr.size), "encode_grib2 array")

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
            )
            if defs_list is not None
            else encode_grib2_message(
                arr,
                clean_meta,
                packing="ieee",
                precision=2,
                template=enc["template"],
            )
        )
        return repack_with_eccodes(
            raw_ieee,
            "grid_jpeg",
            bits_per_value=enc["bits_per_value"],
            decimal_scale_factor=enc["decimal_scale_factor"],
        )

    kwargs: dict[str, Any] = {
        "packing": enc["packing"],
        "bits_per_value": enc["bits_per_value"],
        "decimal_scale_factor": enc["decimal_scale_factor"],
        "precision": enc["precision"],
        "template": enc["template"],
    }
    if defs_list is not None:
        kwargs["definitions_path"] = defs_list
    if edition != 2:
        kwargs["edition"] = edition
    return encode_grib2_message(arr, clean_meta, **kwargs)


def _extract_time_coord(da: xr.DataArray) -> str | None:
    for name in ("time", "indexing_time", "valid_time"):
        if name in da.dims or name in da.coords:
            return name
    return None


def _build_messages_for_var(
    var_name: str,
    da: xr.DataArray,
    global_meta: dict[str, Any],
    grib_keys: dict[str, Any],
    *,
    no_warn: bool,
    packing: str,
    bits_per_value: int,
    decimal_scale_factor: int,
    precision: int,
    template_bytes: bytes | None,
    definitions_path: list[str] | None = None,
) -> list[tuple[np.ndarray, dict[str, Any], str, int, int, int, bytes | None]]:
    spatial_dims, layout_kind = _detect_spatial_dims(da)
    meta_base = dict(global_meta)
    meta_base.update(_extract_grib_attrs(da.attrs))
    meta_base.update(grib_keys)
    # Apply explicit overrides only after reading coordinate defaults below too.

    _populate_spatial_meta(da, spatial_dims, layout_kind, meta_base)

    time_coord = _extract_time_coord(da)
    step_coord = "step" if ("step" in da.dims or "step" in da.coords) else None
    number_coord = "number" if ("number" in da.dims or "number" in da.coords) else None
    level_coord, resolved_tol = _find_vertical_coord(da, meta_base)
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

    _resolve_param_triplet(
        var_name,
        meta_base,
        has_template=template_bytes is not None,
        definitions_path=definitions_path,
    )

    header_dims = tuple(d for d in da.dims if d not in spatial_dims)
    da_ordered = da.transpose(*(header_dims + spatial_dims))
    raw_vals = np.asarray(da_ordered.values)
    target_dtype = (
        np.float32
        if (bits_per_value <= 32 and raw_vals.dtype.kind == "f" and raw_vals.dtype.itemsize == 4)
        else np.float64
    )
    arr_np = np.ascontiguousarray(raw_vals, dtype=target_dtype)

    # Pre-extract scalar coordinates not in header_dims
    scalar_time = (
        _to_datetime(np.asarray(da.coords[time_coord].values)[()])
        if time_coord is not None and time_coord not in header_dims and da.coords[time_coord].ndim == 0
        else None
    )
    scalar_step = (
        _to_step_units_and_value(
            np.asarray(da.coords[step_coord].values)[()],
            da.coords[step_coord].attrs.get("units"),
        )
        if step_coord is not None and step_coord not in header_dims and da.coords[step_coord].ndim == 0
        else None
    )
    scalar_number = (
        int(da.coords[number_coord].values.item())
        if number_coord is not None
        and number_coord not in header_dims
        and da.coords[number_coord].ndim == 0
        else None
    )
    scalar_level = (
        _normalize_value(da.coords[level_coord].values.item())
        if level_coord is not None
        and level_coord not in header_dims
        and da.coords[level_coord].ndim == 0
        else None
    )

    if number_coord is not None and number_coord in header_dims:
        num_vals = np.asarray(da.coords[number_coord].values, dtype=np.int64)
        default_total_number = int(max(num_vals.size, int(num_vals.max()) if num_vals.size else 0))
    elif scalar_number is not None:
        default_total_number = max(1, scalar_number)
    else:
        default_total_number = None

    # Pre-cache 1D header coordinate arrays
    header_coord_arrays: dict[str, np.ndarray] = {}
    for d in header_dims:
        if d in da.coords:
            header_coord_arrays[d] = np.asarray(da.coords[d].values)
        else:
            header_coord_arrays[d] = np.arange(da.sizes[d], dtype=np.int64)

    step_units_hint = da.coords[step_coord].attrs.get("units") if step_coord else None
    step_type_default = str(meta_base.get("stepType", "instant"))

    messages: list[tuple[np.ndarray, dict[str, Any], str, int, int, int, bytes | None]] = []
    index_ranges = [range(da.sizes[d]) for d in header_dims]
    index_tuples = list(itertools.product(*index_ranges)) if header_dims else [()]

    for idx_tuple in index_tuples:
        msg_meta = dict(meta_base)
        coord_pos = dict(zip(header_dims, idx_tuple))

        # Time
        if time_coord is not None and time_coord in coord_pos:
            dt = _to_datetime(header_coord_arrays[time_coord][coord_pos[time_coord]])
            msg_meta["dataDate"] = dt.year * 10000 + dt.month * 100 + dt.day
            msg_meta["dataTime"] = dt.hour * 100 + dt.minute
        elif scalar_time is not None:
            msg_meta["dataDate"] = scalar_time.year * 10000 + scalar_time.month * 100 + scalar_time.day
            msg_meta["dataTime"] = scalar_time.hour * 100 + scalar_time.minute

        # Step
        if step_coord is not None and step_coord in coord_pos:
            su, sv = _to_step_units_and_value(
                header_coord_arrays[step_coord][coord_pos[step_coord]],
                step_units_hint,
            )
            msg_meta["stepUnits"] = su
            if step_type_default in ("accum", "avg", "max", "min"):
                msg_meta.setdefault("startStep", 0)
                msg_meta["endStep"] = sv
            else:
                msg_meta["startStep"] = sv
                msg_meta["endStep"] = sv
        elif scalar_step is not None:
            su, sv = scalar_step
            msg_meta["stepUnits"] = su
            if step_type_default in ("accum", "avg", "max", "min"):
                msg_meta.setdefault("startStep", 0)
                msg_meta["endStep"] = sv
            else:
                msg_meta["startStep"] = sv
                msg_meta["endStep"] = sv
        else:
            msg_meta.setdefault("stepUnits", 1)
            msg_meta.setdefault("startStep", 0)
            msg_meta.setdefault("endStep", 0)

        # Ensemble member
        if number_coord is not None and number_coord in coord_pos:
            msg_meta["number"] = int(header_coord_arrays[number_coord][coord_pos[number_coord]])
        elif scalar_number is not None:
            msg_meta["number"] = scalar_number
        if "number" in msg_meta and default_total_number is not None:
            msg_meta.setdefault("totalNumber", default_total_number)
            msg_meta.setdefault("dataType", "pf")

        # Vertical level
        if level_coord is not None and level_coord in coord_pos:
            msg_meta["level"] = _normalize_value(header_coord_arrays[level_coord][coord_pos[level_coord]])
        elif scalar_level is not None:
            msg_meta["level"] = scalar_level
        else:
            msg_meta.setdefault("level", 0)

        # Explicit grib_keys win over inferred coordinate values
        if grib_keys:
            msg_meta.update(grib_keys)
        for key in _PACKING_META_KEYS:
            msg_meta.pop(key, None)

        slice_arr = arr_np[idx_tuple] if idx_tuple else arr_np
        values_1d = (
            slice_arr.ravel()
            if slice_arr.flags.c_contiguous
            else np.ascontiguousarray(slice_arr, dtype=target_dtype).ravel()
        )
        messages.append(
            (
                values_1d,
                msg_meta,
                packing,
                bits_per_value,
                decimal_scale_factor,
                precision,
                template_bytes,
            )
        )

    return messages


def to_grib(
    dataset: xr.Dataset | xr.DataArray,
    path: str | os.PathLike[str],
    mode: str = "wb",
    no_warn: bool = False,
    grib_keys: Mapping[str, Any] | None = None,
    *,
    packing: str | Any = _UNSET,
    bits_per_value: int | Any = _UNSET,
    decimal_scale_factor: int | Any = _UNSET,
    precision: int | Any = _UNSET,
    template: bytes | bytearray | memoryview | None = None,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    fallback: str = "none",
    edition: int | Any = _UNSET,
    bundle_submessages: bool = False,
) -> None:
    """Write an ``xarray.Dataset`` or ``xarray.DataArray`` to a GRIB1 or GRIB2 file."""
    ds = _as_dataset(dataset)
    if not ds.data_vars:
        raise ValueError("cannot write empty Dataset with no data variables to GRIB2")

    norm_mode = _normalize_mode(mode)
    clean_grib_keys = {k: _normalize_value(v) for k, v in (grib_keys or {}).items() if v is not None}
    gk_packing = clean_grib_keys.pop("packingType", None)
    gk_bpv = clean_grib_keys.pop("bitsPerValue", None)
    gk_dec_scale = clean_grib_keys.pop("decimalScaleFactor", None)
    gk_precision = clean_grib_keys.pop("precision", None)
    gk_edition = clean_grib_keys.pop("edition", None)

    resolved_packing = str(
        (gk_packing if gk_packing is not None else "simple")
        if packing is _UNSET
        else packing
    )
    resolved_bpv = int(
        (gk_bpv if gk_bpv is not None else 16)
        if bits_per_value is _UNSET
        else bits_per_value
    )
    if not (0 <= resolved_bpv <= 64):
        raise ValueError(f"bits_per_value={resolved_bpv} must be in 0..=64")
    resolved_dec_scale = int(
        (gk_dec_scale if gk_dec_scale is not None else 0)
        if decimal_scale_factor is _UNSET
        else decimal_scale_factor
    )
    resolved_precision = int(
        (gk_precision if gk_precision is not None else 1)
        if precision is _UNSET
        else precision
    )
    resolved_edition = int(
        (gk_edition if gk_edition is not None else 2)
        if edition is _UNSET
        else edition
    )
    if resolved_edition not in (1, 2):
        raise ValueError(f"unsupported GRIB edition {resolved_edition!r}, expected 1 or 2")
    if resolved_edition == 1 and bundle_submessages:
        raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

    needs_eccodes_jpeg = _validate_fallback_and_packing(resolved_packing, fallback)
    if needs_eccodes_jpeg and resolved_edition != 2:
        raise ValueError("fallback='eccodes' JPEG encoding is only supported for edition=2")
    defs_list = [os.fspath(p) for p in definitions_path] if definitions_path is not None else None

    global_meta = _extract_grib_attrs(ds.attrs)
    template_bytes = bytes(template) if template is not None else None

    all_messages: list[tuple[np.ndarray, dict[str, Any], str, int, int, int, bytes | None]] = []
    for var_name, da in ds.data_vars.items():
        all_messages.extend(
            _build_messages_for_var(
                str(var_name),
                da,
                global_meta,
                clean_grib_keys,
                no_warn=no_warn,
                packing=resolved_packing,
                bits_per_value=resolved_bpv,
                decimal_scale_factor=resolved_dec_scale,
                precision=resolved_precision,
                template_bytes=template_bytes,
                definitions_path=defs_list,
            )
        )

    if needs_eccodes_jpeg:
        from .fallback import repack_with_eccodes

        repacked_msgs: list[bytes] = []
        for values_1d, msg_meta, _, bpv, dec_scale, _, tmpl in all_messages:
            raw_ieee = (
                encode_grib2_message(
                    values_1d,
                    msg_meta,
                    packing="ieee",
                    precision=2,
                    template=tmpl,
                    definitions_path=defs_list,
                )
                if defs_list is not None
                else encode_grib2_message(
                    values_1d,
                    msg_meta,
                    packing="ieee",
                    precision=2,
                    template=tmpl,
                )
            )
            repacked_msgs.append(
                repack_with_eccodes(
                    raw_ieee,
                    "grid_jpeg",
                    bits_per_value=bpv,
                    decimal_scale_factor=dec_scale,
                )
            )
        with open(os.fspath(path), norm_mode) as fh:
            for msg_bytes in repacked_msgs:
                fh.write(msg_bytes)
        return

    write_kwargs: dict[str, Any] = {"mode": norm_mode}
    if defs_list is not None:
        write_kwargs["definitions_path"] = defs_list
    if bundle_submessages:
        write_kwargs["bundle_submessages"] = True
    if resolved_edition != 2:
        write_kwargs["edition"] = resolved_edition
    write_grib2_messages(os.fspath(path), all_messages, **write_kwargs)


canonical_dataset_to_grib = to_grib
