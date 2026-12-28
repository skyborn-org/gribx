"""Pure-Rust-backed spherical nearest-grid-point lookup with partial-range decoding."""

from __future__ import annotations

import importlib
import math
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any, Literal, overload

from . import GribIndex, _open_lightweight_grib_index

sys.dont_write_bytecode = True

_GRIB_PAIRED_COORD_NAMES: tuple[tuple[str, str], ...] = (
    ("clat", "clon"),
    ("tlat", "tlon"),
    ("ulat", "ulon"),
    ("vlat", "vlon"),
    ("wlat", "wlon"),
    ("flat", "flon"),
    ("elat", "elon"),
)

_PAIRED_COORD_NAMES: tuple[tuple[str, str], ...] = (
    *_GRIB_PAIRED_COORD_NAMES,
    ("latitude", "longitude"),
    ("lat", "lon"),
)


def _norm_uuid_hex(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    norm = raw.replace("-", "").strip().lower()
    return norm if norm and norm.strip("0") else None


def _norm_grid_ref(raw: Any) -> int | None:
    if raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val != 0 else None


def _units_deg_scale(units: Any) -> float:
    if isinstance(units, str) and units.strip().lower() in ("rad", "radian", "radians"):
        return 180.0 / math.pi
    return 1.0


def _coord_values_in_degrees(obj: Any) -> Any:
    vals = getattr(obj, "values", obj)
    attrs = getattr(obj, "attrs", None)
    if isinstance(attrs, Mapping):
        scale = _units_deg_scale(attrs.get("units"))
        if scale != 1.0:
            return vals * scale
    return vals


def _extract_pair_from_dataset(ds: Any) -> tuple[Any, Any] | None:
    for lat_k, lon_k in _PAIRED_COORD_NAMES:
        lat_v = ds.coords.get(lat_k) if hasattr(ds, "coords") else None
        if lat_v is None and hasattr(ds, "data_vars"):
            lat_v = ds.data_vars.get(lat_k)
        lon_v = ds.coords.get(lon_k) if hasattr(ds, "coords") else None
        if lon_v is None and hasattr(ds, "data_vars"):
            lon_v = ds.data_vars.get(lon_k)
        if lat_v is not None and lon_v is not None:
            return _coord_values_in_degrees(lat_v), _coord_values_in_degrees(lon_v)
    return None


def _first_compatible_grib_pair(
    lat_cands: list[tuple[int, int | None, str | None, int | None, Any]],
    lon_cands: list[tuple[int, int | None, str | None, int | None, Any]],
) -> tuple[tuple[int, int | None, str | None, int | None, Any], tuple[int, int | None, str | None, int | None, Any]] | None:
    for lat_c in lat_cands:
        _, l_npts, l_uuid, l_ref, _ = lat_c
        for lon_c in lon_cands:
            _, r_npts, r_uuid, r_ref, _ = lon_c
            if l_npts is not None and r_npts is not None and l_npts != r_npts:
                continue
            if l_uuid is not None and r_uuid is not None and l_uuid != r_uuid:
                continue
            if l_ref is not None and r_ref is not None and l_ref != r_ref:
                continue
            return lat_c, lon_c
    return None


def _extract_pair_from_grib_index(
    coord_idx: GribIndex,
    *,
    target_npts: int | None = None,
    target_uuid: str | None = None,
    target_ref: int | None = None,
) -> tuple[Any, Any] | None:
    target_uuid_norm = _norm_uuid_hex(target_uuid)
    target_ref_norm = _norm_grid_ref(target_ref)
    metas = coord_idx.metadata()

    wmo_lats: list[tuple[int, int | None, str | None, int | None, Any]] = []
    wmo_lons: list[tuple[int, int | None, str | None, int | None, Any]] = []
    sn_lats: list[list[tuple[int, int | None, str | None, int | None, Any]]] = [
        [] for _ in _GRIB_PAIRED_COORD_NAMES
    ]
    sn_lons: list[list[tuple[int, int | None, str | None, int | None, Any]]] = [
        [] for _ in _GRIB_PAIRED_COORD_NAMES
    ]

    for i, m in enumerate(metas):
        raw_npts = m.get("numberOfPoints")
        m_npts = int(raw_npts) if raw_npts is not None else None
        if target_npts is not None and (m_npts is None or m_npts != target_npts):
            continue
        m_uuid_norm = _norm_uuid_hex(m.get("uuidOfHGrid"))
        if target_uuid_norm is not None and m_uuid_norm is not None and m_uuid_norm != target_uuid_norm:
            continue
        m_ref_norm = _norm_grid_ref(m.get("numberOfGridInReference"))
        if target_ref_norm is not None and m_ref_norm is not None and m_ref_norm != target_ref_norm:
            continue

        cand = (i, m_npts, m_uuid_norm, m_ref_norm, m.get("units"))
        if m.get("discipline") == 0 and m.get("parameterCategory") == 191:
            pnum = m.get("parameterNumber")
            if pnum == 1:
                wmo_lats.append(cand)
            elif pnum == 2:
                wmo_lons.append(cand)

        raw_sn = m.get("shortName")
        sn = raw_sn.strip().lower() if isinstance(raw_sn, str) else ""
        if sn:
            for pair_idx, (lat_name, lon_name) in enumerate(_GRIB_PAIRED_COORD_NAMES):
                if sn == lat_name:
                    sn_lats[pair_idx].append(cand)
                elif sn == lon_name:
                    sn_lons[pair_idx].append(cand)

    selected = _first_compatible_grib_pair(wmo_lats, wmo_lons)
    if selected is None:
        for pair_idx in range(len(_GRIB_PAIRED_COORD_NAMES)):
            selected = _first_compatible_grib_pair(sn_lats[pair_idx], sn_lons[pair_idx])
            if selected is not None:
                break

    if selected is None:
        return None

    lat_c, lon_c = selected
    lats = coord_idx.decode_one(lat_c[0], dtype="float64") * _units_deg_scale(lat_c[4])
    lons = coord_idx.decode_one(lon_c[0], dtype="float64") * _units_deg_scale(lon_c[4])
    return lats, lons


def _inject_pairs_from_grib_index(
    grib_index: GribIndex,
    coord_idx: GribIndex,
) -> tuple[bool, bool]:
    metas = grib_index.metadata()
    unstructured_metas = [
        m for m in metas if m.get("gridType") in ("unstructured_grid", "triangular_grid")
    ]
    if not unstructured_metas:
        return False, False
    injected_any = False
    seen_grids: set[tuple[str | None, str | None, int | None, int | None]] = set()
    for m in unstructured_metas:
        raw_hash = m.get("md5GridSection")
        grid_hash = str(raw_hash).strip().lower() if raw_hash else None
        target_uuid = _norm_uuid_hex(m.get("uuidOfHGrid"))
        raw_npts = m.get("numberOfPoints")
        target_npts = int(raw_npts) if raw_npts is not None else None
        target_ref = _norm_grid_ref(m.get("numberOfGridInReference"))
        dedup_key = (grid_hash, target_uuid, target_npts, target_ref)
        if dedup_key in seen_grids:
            continue
        seen_grids.add(dedup_key)
        pair = _extract_pair_from_grib_index(
            coord_idx,
            target_npts=target_npts,
            target_uuid=target_uuid,
            target_ref=target_ref,
        )
        if pair is not None and (
            grid_hash is not None
            or target_uuid is not None
            or len(unstructured_metas) == 1
        ):
            grib_index.set_unstructured_coords(
                pair[0],
                pair[1],
                uuid=target_uuid,
                grid_hash=grid_hash,
                number_of_grid_in_reference=target_ref,
            )
            injected_any = True
    return True, injected_any


def _resolve_unstructured_coords(
    grib_index: GribIndex,
    *,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
    fallback_source: Any = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
) -> bool:
    """Inject user-supplied or paired ``clat``/``clon`` coordinates onto ``grib_index``.

    Returns True when explicit/paired coordinates were injected onto ``grib_index``.
    """
    if (clat is None) != (clon is None):
        raise ValueError("both clat and clon must be provided together")

    if clat is not None and clon is not None:
        lat_data = _coord_values_in_degrees(clat)
        lon_data = _coord_values_in_degrees(clon)
        grib_index.set_unstructured_coords(lat_data, lon_data)
        return True

    if coords is not None:
        pair: tuple[Any, Any] | None = None
        if isinstance(coords, GribIndex):
            has_unstructured, injected = _inject_pairs_from_grib_index(grib_index, coords)
            if injected:
                return True
            if has_unstructured:
                raise ValueError("GRIB coords GribIndex has no paired coordinate messages matching target grid")
            pair = _extract_pair_from_grib_index(coords)
            if pair is None:
                raise ValueError("GRIB coords GribIndex has no paired coordinate messages")
        elif hasattr(coords, "coords") and hasattr(coords, "data_vars"):
            pair = _extract_pair_from_dataset(coords)
            if pair is None:
                raise ValueError("coords Dataset does not contain clat/clon or latitude/longitude")
        elif isinstance(coords, Mapping):
            for lat_k, lon_k in _PAIRED_COORD_NAMES:
                if lat_k in coords and lon_k in coords:
                    pair = (
                        _coord_values_in_degrees(coords[lat_k]),
                        _coord_values_in_degrees(coords[lon_k]),
                    )
                    break
            if pair is None:
                raise ValueError(
                    "coords mapping must contain ('clat', 'clon'), ('tlat', 'tlon'), or ('latitude', 'longitude')"
                )
        elif isinstance(coords, (tuple, list)) and len(coords) == 2:
            pair = (
                _coord_values_in_degrees(coords[0]),
                _coord_values_in_degrees(coords[1]),
            )
        elif isinstance(coords, (str, os.PathLike, bytes, bytearray, memoryview)) or callable(
            getattr(coords, "read", None)
        ):
            is_nc = isinstance(coords, (str, os.PathLike)) and os.fspath(coords).lower().endswith(
                (".nc", ".nc4", ".cdf")
            )
            if is_nc:
                xr = importlib.import_module("xarray")

                with xr.open_dataset(coords) as ds_c:
                    pair = _extract_pair_from_dataset(ds_c)
                if pair is None:
                    raise ValueError(f"NetCDF coords file {coords!r} missing clat/clon variables")
            else:
                c_idx = _open_lightweight_grib_index(
                    coords,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    skip_corrupted=skip_corrupted,
                )
                has_unstructured, injected = _inject_pairs_from_grib_index(grib_index, c_idx)
                if injected:
                    return True
                if has_unstructured:
                    raise ValueError(
                        f"GRIB coords source {coords!r} has no paired coordinate messages matching target grid"
                    )
                pair = _extract_pair_from_grib_index(c_idx)
                if pair is None:
                    raise ValueError(f"GRIB coords source {coords!r} has no paired coordinate messages")
        else:
            raise TypeError(f"unsupported coords type {type(coords).__name__}")

        grib_index.set_unstructured_coords(pair[0], pair[1])
        return True

    if fallback_source is not None and not isinstance(fallback_source, GribIndex):
        has_unstructured_fn = getattr(grib_index, "has_unstructured_grids", None)
        if callable(has_unstructured_fn) and not has_unstructured_fn():
            return False
        fb_idx = _open_lightweight_grib_index(
            fallback_source,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            skip_corrupted=skip_corrupted,
        )
        _, injected = _inject_pairs_from_grib_index(grib_index, fb_idx)
        return injected

    return False


def _resolve_lsm(
    lsm: Any,
    *,
    lsm_index: int,
    prefer_local: bool,
    definitions_path: Sequence[str] | None,
    skip_corrupted: bool,
) -> Any:
    if lsm is None or isinstance(lsm, bool):
        return lsm
    if isinstance(lsm, GribIndex):
        return lsm.decode_one(lsm_index, dtype="float64", apply_alternative_row_scan=True)
    if isinstance(lsm, (str, os.PathLike, bytes, bytearray, memoryview)) or callable(
        getattr(lsm, "read", None)
    ):
        lsm_idx = _open_lightweight_grib_index(
            lsm,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            skip_corrupted=skip_corrupted,
        )
        return lsm_idx.decode_one(lsm_index, dtype="float64", apply_alternative_row_scan=True)
    return lsm


@overload
def nearest_points(
    source: Any,
    lat: float,
    lon: float,
    k: int = 1,
    *,
    index: int = 0,
    lsm: Any = None,
    lsm_index: int = 0,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    return_stats: Literal[False] = False,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> list[dict[str, Any]]: ...


@overload
def nearest_points(
    source: Any,
    lat: float,
    lon: float,
    k: int = 1,
    *,
    index: int = 0,
    lsm: Any = None,
    lsm_index: int = 0,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    return_stats: Literal[True],
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]: ...


@overload
def nearest_points(
    source: Any,
    lat: float,
    lon: float,
    k: int = 1,
    *,
    index: int = 0,
    lsm: Any = None,
    lsm_index: int = 0,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    return_stats: bool = False,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]: ...


def nearest_points(
    source: Any,
    lat: float,
    lon: float,
    k: int = 1,
    *,
    index: int = 0,
    lsm: Any = None,
    lsm_index: int = 0,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    return_stats: bool = False,
    clat: Any = None,
    clon: Any = None,
    coords: Any = None,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Find the ``k`` nearest grid points to ``(lat, lon)`` using JumpPlan partial decoding.

    Returns a list of dicts with ``index``, ``lat``, ``lon``, ``value``,
    ``distance_km``, and ``bearing_deg`` (or ``(points, stats)`` when
    ``return_stats=True``). For unstructured/triangular grids (``3.100``/``3.101``),
    supply ``clat``/``clon`` arrays or ``coords`` (tuple, mapping, Dataset, or GRIB/NetCDF
    file containing paired ``clat``/``clon`` or ``tlat``/``tlon`` fields).
    """
    idx = _open_lightweight_grib_index(
        source,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        skip_corrupted=skip_corrupted,
    )
    _resolve_unstructured_coords(
        idx,
        clat=clat,
        clon=clon,
        coords=coords,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        skip_corrupted=skip_corrupted,
    )
    resolved_lsm = _resolve_lsm(
        lsm,
        lsm_index=lsm_index,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        skip_corrupted=skip_corrupted,
    )
    if return_stats:
        return idx.nearest_points_with_stats(
            float(lat),
            float(lon),
            k=int(k),
            index=int(index),
            lsm=resolved_lsm,
        )
    return idx.nearest_points(
        float(lat),
        float(lon),
        k=int(k),
        index=int(index),
        lsm=resolved_lsm,
    )


__all__ = ["nearest_points"]
