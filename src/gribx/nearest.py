"""Pure-Rust-backed spherical nearest-grid-point lookup with partial-range decoding."""

from __future__ import annotations

import importlib
import math
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

from . import GribIndex, _open_lightweight_grib_index

sys.dont_write_bytecode = True

_PAIRED_COORD_NAMES: tuple[tuple[str, str], ...] = (
    ("clat", "clon"),
    ("tlat", "tlon"),
    ("ulat", "ulon"),
    ("vlat", "vlon"),
    ("wlat", "wlon"),
    ("flat", "flon"),
    ("elat", "elon"),
    ("latitude", "longitude"),
    ("lat", "lon"),
)


@dataclass(frozen=True)
class _DatasetCoordCandidate:
    order: int
    lat_key: str
    lon_key: str
    lat_obj: Any
    lon_obj: Any
    npts: int | None
    uuid: str | None
    attr_ref: int | None
    inferred_ref: int | None
    exact_case: bool


@dataclass(frozen=True)
class _UnstructuredGridTarget:
    md5: str | None
    npts: int | None
    uuid: str | None
    grid_ref: int | None


def _units_deg_scale(units: Any) -> float:
    if isinstance(units, str) and units.strip().lower() in (
        "rad",
        "radian",
        "radians",
        "radian_north",
        "radian_east",
    ):
        return 180.0 / math.pi
    return 1.0


def _coord_values_in_degrees(obj: Any) -> Any:
    vals = getattr(obj, "values", obj)
    attrs = getattr(obj, "attrs", None)
    if isinstance(attrs, Mapping):
        scale = _units_deg_scale(attrs.get("units"))
        if scale != 1.0:
            if isinstance(vals, (list, tuple)):
                return [float(v) * scale for v in vals]
            return vals * scale
    return vals


def _normalize_uuid_hex(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("-", "").lower()
    if len(cleaned) != 32:
        return None
    if not all(ch in "0123456789abcdef" for ch in cleaned):
        return None
    if cleaned == "0" * 32:
        return None
    return cleaned


def _extract_var_length(obj: Any) -> int | None:
    shape = getattr(obj, "shape", None)
    if isinstance(shape, tuple) and shape:
        total = 1
        for dim in shape:
            total *= int(dim)
        return total
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return len(obj)
    size = getattr(obj, "size", None)
    if isinstance(size, int) and not isinstance(size, bool):
        return int(size)
    return None


def _extract_int_attr(attrs: Mapping[str, Any] | None, *keys: str) -> int | None:
    if not isinstance(attrs, Mapping):
        return None
    lower_attrs = {k.lower(): v for k, v in attrs.items() if isinstance(k, str)}
    for key in keys:
        val = attrs.get(key)
        if val is None:
            val = lower_attrs.get(key.lower())
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return int(val)
    return None


def _extract_uuid_attr(attrs: Mapping[str, Any] | None) -> str | None:
    if not isinstance(attrs, Mapping):
        return None
    lower_attrs = {k.lower(): v for k, v in attrs.items() if isinstance(k, str)}
    for key in ("uuidOfHGrid", "uuid_of_hgrid", "uuid"):
        raw = attrs.get(key)
        if raw is None:
            raw = lower_attrs.get(key.lower())
        norm = _normalize_uuid_hex(raw)
        if norm is not None:
            return norm
    return None


def _case_folded_lookup(mapping: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    if not hasattr(mapping, "items"):
        return {}, {}
    exact: dict[str, Any] = {}
    folded: dict[str, Any] = {}
    for key, val in mapping.items():
        if isinstance(key, str):
            exact[key] = val
            folded.setdefault(key.lower(), val)
    return exact, folded


def _lookup_case_insensitive(
    layers: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    name: str,
) -> tuple[Any, bool]:
    for exact, _ in layers:
        if name in exact:
            return exact[name], True
    lower_name = name.lower()
    for _, folded in layers:
        if lower_name in folded:
            return folded[lower_name], False
    return None, False


def _infer_pair_ref(
    lat_key: str,
    *,
    has_ulat: bool,
    has_elat: bool,
    prefer_local: bool,
) -> int | None:
    if lat_key in ("clat", "tlat"):
        return 1
    if lat_key == "ulat":
        return 2
    if lat_key == "elat":
        return 3
    if lat_key == "wlat":
        return 4
    if lat_key == "flat":
        return 5
    if lat_key == "vlat":
        if has_elat and not has_ulat:
            return 2
        if has_ulat and not has_elat:
            return 3
        return 2 if prefer_local else 3
    return None


def _collect_dataset_coord_candidates(
    source: Any,
    *,
    prefer_local: bool = False,
) -> list[_DatasetCoordCandidate]:
    layers: list[tuple[dict[str, Any], dict[str, Any]]] = []
    ds_attrs: Mapping[str, Any] | None = None
    if hasattr(source, "coords") and hasattr(source, "data_vars"):
        layers.append(_case_folded_lookup(source.coords))
        layers.append(_case_folded_lookup(source.data_vars))
        raw_attrs = getattr(source, "attrs", None)
        if isinstance(raw_attrs, Mapping):
            ds_attrs = raw_attrs
    elif isinstance(source, Mapping):
        layers.append(_case_folded_lookup(source))
    else:
        return []

    raw_matches: list[tuple[int, str, str, Any, Any, int | None, str | None, int | None, bool]] = []
    for order, (lat_k, lon_k) in enumerate(_PAIRED_COORD_NAMES):
        lat_obj, lat_exact = _lookup_case_insensitive(layers, lat_k)
        lon_obj, lon_exact = _lookup_case_insensitive(layers, lon_k)
        if lat_obj is None or lon_obj is None:
            continue
        lat_len = _extract_var_length(lat_obj)
        lon_len = _extract_var_length(lon_obj)
        if lat_len is not None and lon_len is not None and lat_len != lon_len:
            continue
        npts = lat_len if lat_len is not None else lon_len
        lat_attrs = getattr(lat_obj, "attrs", None)
        lon_attrs = getattr(lon_obj, "attrs", None)
        cand_uuid = (
            _extract_uuid_attr(lat_attrs)
            or _extract_uuid_attr(lon_attrs)
            or _extract_uuid_attr(ds_attrs)
        )
        attr_ref = _extract_int_attr(
            lat_attrs,
            "numberOfGridInReference",
            "number_of_grid_in_reference",
        ) or _extract_int_attr(
            lon_attrs,
            "numberOfGridInReference",
            "number_of_grid_in_reference",
        )
        raw_matches.append(
            (
                order,
                lat_k,
                lon_k,
                lat_obj,
                lon_obj,
                npts,
                cand_uuid,
                attr_ref,
                lat_exact and lon_exact,
            )
        )

    has_ulat = any(item[1] == "ulat" for item in raw_matches)
    has_elat = any(item[1] == "elat" for item in raw_matches)
    return [
        _DatasetCoordCandidate(
            order=order,
            lat_key=lat_k,
            lon_key=lon_k,
            lat_obj=lat_obj,
            lon_obj=lon_obj,
            npts=npts,
            uuid=cand_uuid,
            attr_ref=attr_ref,
            inferred_ref=_infer_pair_ref(
                lat_k,
                has_ulat=has_ulat,
                has_elat=has_elat,
                prefer_local=prefer_local,
            ),
            exact_case=exact_case,
        )
        for (
            order,
            lat_k,
            lon_k,
            lat_obj,
            lon_obj,
            npts,
            cand_uuid,
            attr_ref,
            exact_case,
        ) in raw_matches
    ]


def _select_coord_candidate(
    candidates: Sequence[_DatasetCoordCandidate],
    *,
    target_npts: int | None = None,
    target_uuid: str | None = None,
    target_ref: int | None = None,
) -> _DatasetCoordCandidate | None:
    if not candidates:
        return None
    pool: Sequence[_DatasetCoordCandidate]
    if target_npts is not None:
        npts_matches = [c for c in candidates if c.npts == target_npts]
        if npts_matches:
            pool = npts_matches
        elif len(candidates) == 1:
            pool = candidates
        else:
            return None
    else:
        pool = candidates

    def _score(cand: _DatasetCoordCandidate) -> tuple[int, int, int]:
        score = 0
        if target_uuid is not None:
            if cand.uuid == target_uuid:
                score += 100
            elif cand.uuid is not None:
                score -= 100
        if target_npts is not None and cand.npts == target_npts:
            score += 50
        if target_ref is not None:
            if cand.attr_ref == target_ref:
                score += 40
            elif cand.attr_ref is not None:
                score -= 40
            if cand.inferred_ref == target_ref:
                score += 20
            elif cand.inferred_ref is not None:
                score -= 10
        return (score, 1 if cand.exact_case else 0, -cand.order)

    return max(pool, key=_score)


def _extract_pair_from_dataset(
    ds: Any,
    *,
    target_npts: int | None = None,
    target_uuid: str | None = None,
    target_ref: int | None = None,
    prefer_local: bool = False,
) -> tuple[Any, Any] | None:
    candidates = _collect_dataset_coord_candidates(ds, prefer_local=prefer_local)
    selected = _select_coord_candidate(
        candidates,
        target_npts=target_npts,
        target_uuid=target_uuid,
        target_ref=target_ref,
    )
    if selected is None:
        return None
    return _coord_values_in_degrees(selected.lat_obj), _coord_values_in_degrees(selected.lon_obj)


def _collect_unstructured_targets(grib_index: GribIndex) -> list[_UnstructuredGridTarget]:
    has_unstructured_fn = getattr(grib_index, "has_unstructured_grids", None)
    if callable(has_unstructured_fn) and not has_unstructured_fn():
        return []

    seen: set[tuple[str | None, int | None, str | None, int | None]] = set()
    targets: list[_UnstructuredGridTarget] = []

    def _add_target(md5: Any, npts: Any, raw_uuid: Any, raw_ref: Any) -> None:
        md5_norm = md5.strip().lower() if isinstance(md5, str) and md5 and md5 != "undef" else None
        npts_int = int(npts) if isinstance(npts, int) and not isinstance(npts, bool) and npts > 0 else None
        uuid_norm = _normalize_uuid_hex(raw_uuid)
        ref_int = (
            int(raw_ref)
            if isinstance(raw_ref, int) and not isinstance(raw_ref, bool) and raw_ref > 0
            else None
        )
        key = (md5_norm, npts_int, uuid_norm, ref_int)
        if key in seen:
            return
        seen.add(key)
        targets.append(
            _UnstructuredGridTarget(
                md5=md5_norm,
                npts=npts_int,
                uuid=uuid_norm,
                grid_ref=ref_int,
            )
        )

    build_fn = getattr(grib_index, "build_field_index", None)
    if callable(build_fn):
        rows = build_fn(
            [
                "md5GridSection",
                "gridType",
                "numberOfPoints",
                "uuidOfHGrid",
                "numberOfGridInReference",
            ]
        )
        if rows is not None:
            for hdr, _ in rows:
                md5, grid_type, npts, raw_uuid, raw_ref = hdr
                if grid_type in ("unstructured_grid", "triangular_grid"):
                    _add_target(md5, npts, raw_uuid, raw_ref)
            return targets

    len_fn = getattr(grib_index, "__len__", None)
    spec_fn = getattr(grib_index, "grid_spec", None)
    if callable(len_fn) and callable(spec_fn):
        for i in range(len(grib_index)):
            spec = spec_fn(i)
            if spec.get("grid_type") in ("unstructured_grid", "triangular_grid"):
                _add_target(
                    spec.get("md5_grid_section"),
                    spec.get("number_of_points"),
                    spec.get("uuid"),
                    spec.get("number_of_grid_in_reference"),
                )
    return targets


def _inject_from_dataset_or_mapping(
    grib_index: GribIndex,
    source_obj: Any,
    *,
    prefer_local: bool,
    missing_err: str,
) -> bool:
    candidates = _collect_dataset_coord_candidates(source_obj, prefer_local=prefer_local)
    if not candidates:
        raise ValueError(missing_err)
    targets = _collect_unstructured_targets(grib_index)
    if not targets:
        selected = _select_coord_candidate(candidates)
        if selected is None:
            raise ValueError(missing_err)
        grib_index.set_unstructured_coords(
            _coord_values_in_degrees(selected.lat_obj),
            _coord_values_in_degrees(selected.lon_obj),
        )
        return True

    injected_any = False
    for target in targets:
        selected = _select_coord_candidate(
            candidates,
            target_npts=target.npts,
            target_uuid=target.uuid,
            target_ref=target.grid_ref,
        )
        if selected is None:
            continue
        grib_index.set_unstructured_coords(
            _coord_values_in_degrees(selected.lat_obj),
            _coord_values_in_degrees(selected.lon_obj),
            uuid=target.uuid,
            grid_hash=target.md5,
            number_of_grid_in_reference=target.grid_ref,
        )
        injected_any = True
    if not injected_any:
        raise ValueError(missing_err)
    return True


def _format_coord_source_desc(source: Any) -> str:
    if isinstance(source, GribIndex):
        return "GRIB coords GribIndex"
    if isinstance(source, (bytes, bytearray, memoryview)):
        return f"GRIB coords source {type(source).__name__}({len(source)} bytes)"
    return f"GRIB coords source {source!r}"


def _resolve_from_coord_index(
    grib_index: GribIndex,
    coord_idx: GribIndex,
    source: Any,
) -> bool:
    has_unstructured, injected = grib_index.inject_unstructured_coords_from(coord_idx)
    if injected:
        return True
    if has_unstructured:
        raise ValueError(f"{_format_coord_source_desc(source)} has no paired coordinate messages")
    pair = coord_idx.extract_unstructured_coords()
    if pair is None:
        raise ValueError(f"{_format_coord_source_desc(source)} has no paired coordinate messages")
    grib_index.set_unstructured_coords(pair[0], pair[1])
    return True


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
            return _resolve_from_coord_index(grib_index, coords, coords)
        if hasattr(coords, "coords") and hasattr(coords, "data_vars"):
            return _inject_from_dataset_or_mapping(
                grib_index,
                coords,
                prefer_local=prefer_local,
                missing_err="coords Dataset does not contain matching clat/clon, vlat/vlon, elat/elon, or latitude/longitude",
            )
        if isinstance(coords, Mapping):
            return _inject_from_dataset_or_mapping(
                grib_index,
                coords,
                prefer_local=prefer_local,
                missing_err="coords mapping must contain ('clat', 'clon'), ('tlat', 'tlon'), ('vlat', 'vlon'), ('elat', 'elon'), or ('latitude', 'longitude')",
            )
        if isinstance(coords, (tuple, list)) and len(coords) == 2:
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
                    return _inject_from_dataset_or_mapping(
                        grib_index,
                        ds_c,
                        prefer_local=prefer_local,
                        missing_err=f"NetCDF coords file {coords!r} missing matching coordinate variables",
                    )
            else:
                c_idx = _open_lightweight_grib_index(
                    coords,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    skip_corrupted=skip_corrupted,
                )
                return _resolve_from_coord_index(grib_index, c_idx, coords)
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
        _, injected = grib_index.inject_unstructured_coords_from(fb_idx)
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
