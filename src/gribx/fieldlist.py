"""Lazy FieldList / Field collection layer for heterogeneous GRIB1/GRIB2 workflows."""

from __future__ import annotations

import datetime
import glob
import io
import math
import os
import re
import string
import struct
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from operator import itemgetter
from typing import Any, overload

from . import (
    GribIndex,
    bundle_grib2_messages,
    encode_grib1_message,
    encode_grib2_message,
    filter_grib_files,
)
from ._defs import defs_list_or_none
from ._repr import FieldTable
from ._source import (
    REMOTE_SOURCE_KINDS,
    classify_grib_source,
    is_remote_url,
    is_usable_grid_md5,
    resolve_per_source_index_urls,
    source_display_label,
)

_UNSET = object()
_MISSING = object()
_DEFAULT_EPOCH = datetime.datetime(1970, 1, 1)
_DATE_TIME_CACHE: dict[tuple[int, int], int] = {}

_DEFAULT_LS_KEYS: tuple[str, ...] = (
    "shortName",
    "typeOfLevel",
    "level",
    "dataDate",
    "endStep",
    "gridType",
    "edition",
)

_DEFAULT_DESCRIBE_KEYS: tuple[str, ...] = (
    "typeOfLevel",
    "level",
    "dataDate",
    "endStep",
    "gridType",
    "edition",
)


def _validate_count(n: int, *, method: str) -> int:
    """Validate an integer row/field count, rejecting booleans and non-integers."""
    if isinstance(n, bool):
        raise TypeError(f"{method}() expected an integer n, got bool")
    if isinstance(n, int):
        return n
    if hasattr(n, "__index__"):
        return int(n.__index__())
    raise TypeError(f"{method}() expected an integer n, got {type(n).__name__}")


def _normalize_key_seq(keys: Sequence[str]) -> list[str]:
    """Normalize a key string or sequence of key strings into a list of strings."""
    if isinstance(keys, str):
        return [keys]
    return [str(k) for k in keys]


_GRIB_STEP_UNITS_TO_SECONDS: tuple[int | None, ...] = (
    60,  # 0: m
    3600,  # 1: h
    86400,  # 2: D
    None,  # 3: M
    None,  # 4: Y
    None,  # 5: 10Y
    None,  # 6: 30Y
    None,  # 7: C
    None,  # 8:
    None,  # 9:
    10800,  # 10: 3h
    21600,  # 11: 6h
    43200,  # 12: 12h
    1,  # 13: s
    900,  # 14: 15m
    1800,  # 15: 30m
)

_STEP_SUFFIX_TO_SECONDS: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "D": 86400,
    "d": 86400,
}

_NON_2D_GRID_TYPES = frozenset(
    {
        "reduced_gg",
        "reduced_ll",
        "sh",
        "healpix",
        "unstructured_grid",
        "triangular_grid",
    }
)


def _from_grib_date_time(
    meta: Mapping[str, Any],
    date_key: str = "dataDate",
    time_key: str = "dataTime",
) -> int:
    date = int(meta[date_key])
    time = int(meta[time_key])
    cache_key = (date, time)
    cached = _DATE_TIME_CACHE.get(cache_key)
    if cached is not None:
        return cached
    hour = time // 100
    minute = time % 100
    year = date // 10000
    month = date // 100 % 100
    day = date % 100
    result = int((datetime.datetime(year, month, day, hour, minute) - _DEFAULT_EPOCH).total_seconds())
    if len(_DATE_TIME_CACHE) >= 4096:
        _DATE_TIME_CACHE.clear()
    _DATE_TIME_CACHE[cache_key] = result
    return result


def _from_grib_step(
    meta: Mapping[str, Any],
    step_key: str = "endStep",
    step_unit_key: str = "stepUnits",
) -> float:
    raw_step = meta[step_key]
    step_unit = int(meta.get(step_unit_key, 1))
    to_seconds = (
        _GRIB_STEP_UNITS_TO_SECONDS[step_unit] if 0 <= step_unit < len(_GRIB_STEP_UNITS_TO_SECONDS) else None
    )
    if isinstance(raw_step, (int, float)) and not isinstance(raw_step, bool):
        if to_seconds is None:
            raise ValueError(f"unsupported stepUnit {step_unit!r}")
        return float(raw_step * to_seconds / 3600.0)
    if isinstance(raw_step, str):
        text = raw_step.strip()
        if not text or text == "unavailable":
            raise KeyError(step_key)
        if "-" in text[1:]:
            text = text.rsplit("-", 1)[-1]
        if text[-1] in _STEP_SUFFIX_TO_SECONDS:
            return float(float(text[:-1]) * _STEP_SUFFIX_TO_SECONDS[text[-1]] / 3600.0)
        if to_seconds is None:
            raise ValueError(f"unsupported stepUnit {step_unit!r}")
        return float(int(text) * to_seconds / 3600.0)
    raise TypeError(f"unsupported step value {raw_step!r}")


def _from_grib_month(meta: Mapping[str, Any], key: str = "verifyingMonth") -> int:
    date = int(meta[key])
    year = date // 100
    month = date % 100
    return int((datetime.datetime(year, month, 1, 0, 0) - _DEFAULT_EPOCH).total_seconds())


_COMPUTED_GETTERS: dict[str, Any] = {
    "time": lambda m: _from_grib_date_time(m, "dataDate", "dataTime"),
    "step": lambda m: _from_grib_step(m),
    "endStep": lambda m: _from_grib_step(m),
    "stepUnits": lambda _m: 1,
    "valid_time": lambda m: _from_grib_date_time(m, "validityDate", "validityTime"),
    "verifying_time": lambda m: _from_grib_month(m, "verifyingMonth"),
    "indexing_time": lambda m: _from_grib_date_time(m, "indexingDate", "indexingTime"),
    "valid_month": lambda m: _from_grib_date_time(m, "monthlyVerificationDate", "validityTime"),
}

_KEY_TYPES: dict[str, type | None] = {
    "float": float,
    "int": int,
    "str": str,
    "": None,
}


def _resolve_meta_key(meta: Mapping[str, Any], item: str, default: Any = _UNSET) -> Any:
    """Resolve raw, typed (``key:int``/``float``/``str``), or CF computed GRIB metadata keys."""
    try:
        if item in _COMPUTED_GETTERS:
            return _COMPUTED_GETTERS[item](meta)
        key, _, key_type_text = item.partition(":")
        if key_type_text not in _KEY_TYPES:
            raise ValueError(f"key type not supported {key_type_text!r}")
        if key in _COMPUTED_GETTERS and not key_type_text:
            return _COMPUTED_GETTERS[key](meta)
        val = meta[key]
        if val is None:
            raise KeyError(item)
        cast = _KEY_TYPES[key_type_text]
        return cast(val) if cast is not None else val
    except (KeyError, ValueError, TypeError):
        if default is not _UNSET:
            return default
        raise KeyError(item)


def _infer_shape_from_meta(meta: Mapping[str, Any]) -> tuple[int, ...]:
    """Infer spatial field shape from indexed header keys without decoding Section 7."""
    n_points = int(meta["numberOfPoints"])
    grid_type = str(meta.get("gridType", ""))
    if grid_type in _NON_2D_GRID_TYPES or meta.get("PLPresent"):
        return (n_points,)

    j_consec = int(meta.get("jPointsAreConsecutive", 0))

    if grid_type == "azimuth_range":
        nr = meta.get("Nr") or meta.get("numberOfRadials")
        nb = meta.get("Nb") or meta.get("numberOfDataBinsAlongRadials")
        if nr is not None and nb is not None and int(nr) * int(nb) == n_points:
            return (int(nb), int(nr)) if j_consec else (int(nr), int(nb))
        return (n_points,)

    if grid_type in ("cross_section", "hovmoller", "Hovmoller"):
        nh = meta.get("numberOfHorizontalPoints") or meta.get("Ni")
        if grid_type == "cross_section":
            n2 = meta.get("numberOfVerticalPoints")
        else:
            n2 = meta.get("numberOfTimeSteps")
            if n2 is None:
                n2 = meta.get("NT")
        if n2 is None:
            n2 = meta.get("Nj")
        if nh is not None and n2 is not None and int(nh) * int(n2) == n_points:
            return (int(nh), int(n2)) if j_consec else (int(n2), int(nh))
        return (n_points,)

    ny = meta.get("Ny")
    nx = meta.get("Nx")
    if ny is not None and nx is not None and int(ny) * int(nx) == n_points:
        return (int(nx), int(ny)) if j_consec else (int(ny), int(nx))
    nj = meta.get("Nj")
    ni = meta.get("Ni")
    if nj is not None and ni is not None and int(nj) * int(ni) == n_points:
        return (int(ni), int(nj)) if j_consec else (int(nj), int(ni))
    return (n_points,)


def _extract_single_grib2_submessage(raw: bytes, target_sub_idx: int) -> bytes:
    """Slice one self-contained GRIB2 message from a single- or multi-field GRIB2 message."""
    if len(raw) < 20 or raw[:4] != b"GRIB" or raw[7] != 2:
        return raw

    total_len = struct.unpack_from(">Q", raw, 8)[0]
    if total_len > len(raw) or raw[total_len - 4 : total_len] != b"7777":
        return raw

    discipline = raw[6]
    body_end = total_len - 4
    cursor = 16
    sec1: bytes | None = None
    sec2: bytes | None = None
    sec3: bytes | None = None
    sec4: bytes | None = None
    sec5: bytes | None = None
    sec6: bytes | None = None
    prev_sec6: bytes | None = None
    sub_idx = 0

    while cursor + 5 <= body_end:
        sec_len = struct.unpack_from(">I", raw, cursor)[0]
        sec_num = raw[cursor + 4]
        if sec_len < 5 or cursor + sec_len > body_end:
            break
        span = raw[cursor : cursor + sec_len]
        cursor += sec_len

        if sec_num == 1:
            sec1 = span
            sec2 = sec3 = sec4 = sec5 = sec6 = None
        elif sec_num == 2:
            sec2 = span
            sec4 = sec5 = sec6 = None
        elif sec_num == 3:
            sec3 = span
            sec4 = sec5 = sec6 = None
        elif sec_num == 4:
            sec4 = span
            sec5 = sec6 = None
        elif sec_num == 5:
            sec5 = span
        elif sec_num == 6:
            if sec_len >= 6 and span[5] == 254:
                sec6 = prev_sec6
            else:
                sec6 = span
                if sec_len >= 6 and span[5] == 0:
                    prev_sec6 = span
        elif sec_num == 7:
            if sub_idx == target_sub_idx:
                if target_sub_idx == 0 and cursor == body_end:
                    return raw
                if sec1 is None or sec3 is None or sec4 is None or sec5 is None or sec6 is None:
                    return raw
                parts = [sec1]
                if sec2 is not None:
                    parts.append(sec2)
                parts.extend((sec3, sec4, sec5, sec6, span))
                out_len = 16 + sum(len(p) for p in parts) + 4
                sec0 = struct.pack(">4sHBB Q", b"GRIB", 0, discipline, 2, out_len)
                return b"".join((sec0, *parts, b"7777"))
            sub_idx += 1
        else:
            break

    return raw


def _normalize_dtype(dtype: Any) -> tuple[Any, str, bool]:
    """Return ``(np_dtype, rust_dtype_str, needs_cast)`` using lazy NumPy import."""
    import numpy as np

    np_dt = np.dtype("float32") if dtype is None else np.dtype(dtype)
    if np_dt == np.dtype("float32"):
        return np_dt, "float32", False
    if np_dt == np.dtype("float64"):
        return np_dt, "float64", False
    return np_dt, "float64", True


def _sort_key_atom(val: Any) -> tuple[int, int, Any]:
    """Return a total-ordered sort key safe across heterogeneous missing/numeric/str values."""
    if val is None or val == "undef":
        return (1, 99, "")
    if isinstance(val, bool):
        return (0, 0, int(val))
    if isinstance(val, (int, float)):
        return (0, 0, val)
    if isinstance(val, str):
        return (0, 1, val)
    if isinstance(val, (tuple, list)):
        return (0, 2, tuple(_sort_key_atom(x) for x in val))
    return (0, 3, str(val))


def _parse_order_spec(spec: Any) -> tuple[bool, dict[Any, int] | None]:
    """Parse a mapping/kwarg ``order_by`` specification into ``(is_asc, custom_rank_map)``."""
    if isinstance(spec, bool):
        return spec, None
    if isinstance(spec, str):
        d_low = spec.lower()
        if d_low in ("asc", "ascending"):
            return True, None
        if d_low in ("desc", "descending"):
            return False, None
        raise ValueError(f"unsupported sort direction {spec!r}")
    if isinstance(spec, (list, tuple)):
        rank: dict[Any, int] = {}
        for idx, val in enumerate(spec):
            rank.setdefault(val, idx)
        return True, rank
    raise TypeError(f"unsupported sort direction {spec!r}")


def _is_rust_filter_scalar(val: Any) -> bool:
    return isinstance(val, (str, int, float)) and not isinstance(val, bool)


_RUST_COMPILED_FILTER_KEYS: frozenset[str] = frozenset(
    {
        "time",
        "step",
        "endStep",
        "stepUnits",
        "valid_time",
        "edition",
        "editionNumber",
        "stepRange",
        "tablesVersion",
        "table2Version",
        "gribTablesVersionNo",
        "localTablesVersion",
        "significanceOfReferenceTime",
        "productionStatusOfProcessedData",
        "typeOfProcessedData",
        "generatingProcessIdentifier",
        "backgroundProcess",
        "typeOfGeneratingProcess",
        "missingValueManagementUsed",
        "primaryMissingValueSubstitute",
        "secondaryMissingValueSubstitute",
        "numberOfCodedValues",
        "PLPresent",
        "PVPresent",
        "centre",
        "centreDescription",
        "subCentre",
        "paramId",
        "shortName",
        "param",
        "name",
        "units",
        "cfName",
        "cfVarName",
        "typeOfLevel",
        "levtype",
        "level",
        "levelist",
        "stepType",
        "dataDate",
        "date",
        "dataTime",
        "startStep",
        "validityDate",
        "validityTime",
        "dataType",
        "gridDefinitionDescription",
        "MTG2Switch",
        "datasetForLocal",
        "gridType",
        "packingType",
        "bitsPerValue",
        "dataRepresentationTemplateNumber",
        "numberOfPoints",
        "missingValue",
        "bitmapPresent",
        "numberOfMissing",
        "NV",
        "md5GridSection",
        "uvRelativeToGrid",
        "iScansNegatively",
        "jScansPositively",
        "jPointsAreConsecutive",
        "alternativeRowScanning",
        "msgOffset",
        "msgLen",
        "subIndex",
        "Ni",
        "Nx",
        "Nj",
        "Ny",
        "N",
        "Nside",
        "orderingConvention",
        "gridPointPosition",
        "pl",
        "pv",
        "J",
        "pentagonalResolutionParameterJ",
        "K",
        "pentagonalResolutionParameterK",
        "M",
        "pentagonalResolutionParameterM",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "iDirectionIncrementInDegrees",
        "jDirectionIncrementInDegrees",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "LaDInDegrees",
        "LoVInDegrees",
        "Latin1InDegrees",
        "Latin2InDegrees",
        "DxInMetres",
        "DyInMetres",
        "DiInMetres",
        "DjInMetres",
        "projectionCentreFlag",
        "number",
        "totalNumber",
        "directionNumber",
        "frequencyNumber",
        "numberOfDirections",
        "numberOfFrequencies",
        "nlev",
        "numberOfVGridUsed",
        "uuidOfVGrid",
        "uuidOfHGrid",
        "numberOfGridUsed",
        "numberOfGridInReference",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
        "standardParallelInDegrees",
        "centralLongitudeInDegrees",
        "LapInDegrees",
        "LopInDegrees",
        "latitudeOfSubSatellitePointInDegrees",
        "longitudeOfSubSatellitePointInDegrees",
        "XpInGridLengths",
        "YpInGridLengths",
        "orientationOfTheGridInDegrees",
        "NrInRadiusOfEarth",
        "Xo",
        "Yo",
        "scaleFactorAtReferencePoint",
        "XRInMetres",
        "YRInMetres",
        "satelliteSeries",
        "satelliteNumber",
        "instrumentType",
        "qualityValueAssociatedWithParameter",
        "NB",
        "numberOfSpectralBands",
        "centralWavelengthInMicrometres",
        "localDefinitionNumber",
        "marsClass",
        "marsType",
        "marsStream",
        "experimentVersionNumber",
        "suiteName",
        "generation",
        "systemNumber",
        "methodNumber",
        "channelNumber",
        "verifyingMonth",
        "forecastMonth",
        "partitionTable",
        "partitionNumber",
        "numberOfPartitions",
        "tileClassification",
        "typeOfTile",
        "tileIndex",
        "attributeOfTile",
        "combinationOfAttributesOfTile",
        "uuidOfDataGroup",
        "constituentType",
        "aerosolType",
        "YearOfModelVersion",
        "MonthOfModelVersion",
        "DayOfModelVersion",
        "inputProcessIdentifier",
        "inputOriginatingCentre",
        "typeOfPostProcessing",
        "totalNumberOfQuantiles",
        "quantileValue",
        "numberOfCategories",
        "clusterIdentifier",
        "derivedForecast",
        "numberOfForecastsInEnsemble",
        "typeOfReferenceDataset",
        "typeOfRelationToReferenceDataset",
        "numberOfAdditionalParametersForReferencePeriod",
        "localTimeMethod",
        "Nb",
        "numberOfDataBinsAlongRadials",
        "Nr",
        "numberOfRadials",
        "latitudeOfCentrePointInDegrees",
        "longitudeOfCentrePointInDegrees",
        "Dx",
        "spacingOfBinsAlongRadials",
        "Dstart",
        "offsetFromOriginToInnerBound",
        "Nux",
        "Ncx",
        "Nuy",
        "Ncy",
        "biFourierResolutionParameterN",
        "biFourierResolutionParameterM",
        "biFourierTruncationType",
        "n2",
        "n3",
        "nd",
        "numberOfHorizontalPoints",
        "numberOfVerticalPoints",
        "numberOfTimeSteps",
    }
)


def _is_rust_compiled_key(raw_key: str) -> bool:
    base, _, cast = raw_key.partition(":")
    if cast not in ("", "int", "float", "str"):
        return False
    if cast and base in ("time", "step", "endStep", "stepUnits", "valid_time"):
        return False
    return base in _RUST_COMPILED_FILTER_KEYS


_FORMATTER = string.Formatter()
_RemappingTokens = tuple[tuple[str, str | None, str | None, str | None], ...]
_RemappingTemplate = tuple[_RemappingTokens, tuple[str, ...]]


def _parse_remapping(
    remapping: Mapping[str, str] | None,
) -> dict[str, _RemappingTemplate]:
    """Validate and parse ``{virtual_key: template}`` remapping definitions."""
    if remapping is None:
        return {}
    if not isinstance(remapping, Mapping):
        raise TypeError(f"remapping must be a mapping of str to str, got {type(remapping).__name__}")
    parsed: dict[str, _RemappingTemplate] = {}
    for virtual_key, template in remapping.items():
        if not isinstance(virtual_key, str):
            raise TypeError(f"remapping key must be str, got {type(virtual_key).__name__}")
        if not isinstance(template, str):
            raise TypeError(
                f"remapping template for {virtual_key!r} must be str, got {type(template).__name__}"
            )
        tokens: list[tuple[str, str | None, str | None, str | None]] = []
        src_keys: list[str] = []
        seen: set[str] = set()
        for literal_text, field_name, format_spec, conversion in _FORMATTER.parse(template):
            if field_name is not None:
                if not field_name or field_name.isdigit():
                    raise ValueError(
                        f"remapping template for {virtual_key!r} must use named placeholders, "
                        f"got {template!r}"
                    )
                if conversion not in (None, "s", "r", "a"):
                    raise ValueError(
                        f"unsupported conversion {conversion!r} in remapping template {template!r}"
                    )
                if format_spec and any(fn is not None for _, fn, _, _ in _FORMATTER.parse(format_spec)):
                    raise ValueError(
                        f"nested replacement fields in format spec are not supported: {template!r}"
                    )
                if field_name not in seen:
                    seen.add(field_name)
                    src_keys.append(field_name)
            tokens.append((literal_text, field_name, format_spec, conversion))
        parsed[virtual_key] = (tuple(tokens), tuple(src_keys))
    return parsed


def _format_remapping_template(
    tokens: _RemappingTokens,
    values: Mapping[str, Any],
) -> str | None:
    """Evaluate a parsed remapping template from ``values`` without attribute traversal."""
    parts: list[str] = []
    for literal_text, field_name, format_spec, conversion in tokens:
        if literal_text:
            parts.append(literal_text)
        if field_name is None:
            continue
        val = values.get(field_name, _MISSING)
        if val is _MISSING or val is None or val == "undef":
            return None
        if conversion == "s":
            val = str(val)
        elif conversion == "r":
            val = repr(val)
        elif conversion == "a":
            val = ascii(val)
        parts.append(format(val, format_spec or ""))
    return "".join(parts)


def _expand_remapped_keys(
    keys: Sequence[str],
    parsed_remapping: Mapping[str, _RemappingTemplate],
) -> tuple[list[str], dict[str, int]]:
    """Expand raw and remapped keys into a deduplicated list of source keys and their positions."""
    expanded: list[str] = []
    pos: dict[str, int] = {}
    for k in keys:
        remap_entry = parsed_remapping.get(k)
        if remap_entry is not None:
            for sk in remap_entry[1]:
                if sk not in pos:
                    pos[sk] = len(expanded)
                    expanded.append(sk)
        elif k not in pos:
            pos[k] = len(expanded)
            expanded.append(k)
    return expanded, pos


def _split_filters_for_rust(
    filters: Mapping[str, Any],
    *,
    remapped_keys: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split filters into Rust-pushdownable scalar/choice clauses and Python-only clauses."""
    rust_filters: dict[str, Any] = {}
    py_filters: dict[str, Any] = {}
    for key, val in filters.items():
        if (remapped_keys is not None and key in remapped_keys) or not _is_rust_compiled_key(key):
            py_filters[key] = val
            continue
        if _is_rust_filter_scalar(val):
            rust_filters[key] = val
        elif isinstance(val, (list, tuple, set, frozenset, range)):
            choices = list(val)
            if choices and all(_is_rust_filter_scalar(x) for x in choices):
                rust_filters[key] = choices
            else:
                py_filters[key] = val
        else:
            py_filters[key] = val
    return rust_filters, py_filters


def _matches_predicate(actual: Any, expected: Any) -> bool:
    """Evaluate scalar, sequence, range, slice, regex, or callable metadata filter."""
    if actual is None:
        return expected is None
    if callable(expected):
        return bool(expected(actual))
    if isinstance(expected, slice):
        if expected.start is not None and actual < expected.start:
            return False
        if expected.stop is not None and actual > expected.stop:
            return False
        return True
    if isinstance(expected, re.Pattern):
        return bool(expected.search(str(actual)))
    if isinstance(expected, (list, tuple, set, frozenset, range)):
        return any(_matches_predicate(actual, choice) for choice in expected)
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if isinstance(actual, bool) != isinstance(expected, bool):
            return False
        return actual == expected
    return actual == expected


_MARS_KEY_ALIASES: dict[str, str] = {
    "date": "dataDate",
    "levelist": "level",
    "levtype": "typeOfLevel",
}


def _resolve_meta_key_aliased(meta: Mapping[str, Any], key: str) -> Any:
    val = _resolve_meta_key(meta, key, default=_MISSING)
    if val is not _MISSING:
        return val
    base, _, cast = key.partition(":")
    alias = _MARS_KEY_ALIASES.get(base)
    if alias is not None:
        mapped = f"{alias}:{cast}" if cast else alias
        return _resolve_meta_key(meta, mapped, default=None)
    return None


def _cast_meta_value(val: Any, cast_fn: type | None) -> Any:
    if val is None or cast_fn is None:
        return val
    try:
        return cast_fn(val)
    except (ValueError, TypeError):
        return None


def _compile_field_filter(
    key: str,
    expected: Any,
    *,
    catalog: bool = False,
    remapping: Mapping[str, _RemappingTemplate] | None = None,
) -> Callable[[Mapping[str, Any]], bool]:
    """Compile a metadata predicate once for fast evaluation across ``FieldList`` entries."""
    if remapping is not None and key in remapping:
        tokens, src_keys = remapping[key]
        if catalog:

            def _match_remapped_catalog(meta: Mapping[str, Any]) -> bool:
                vals = {sk: _resolve_catalog_meta_key(meta, sk, default=None) for sk in src_keys}
                return _matches_predicate(_format_remapping_template(tokens, vals), expected)

            return _match_remapped_catalog

        def _match_remapped(meta: Mapping[str, Any]) -> bool:
            vals = {sk: _resolve_meta_key_aliased(meta, sk) for sk in src_keys}
            return _matches_predicate(_format_remapping_template(tokens, vals), expected)

        return _match_remapped

    from .filter import _compile_mars_matcher

    base, _, cast_name = key.partition(":")
    if cast_name not in _KEY_TYPES:
        return lambda _meta: False
    cast_fn = _KEY_TYPES[cast_name]
    matcher = _compile_mars_matcher(key, expected)
    matches_none = _matches_predicate(None, expected)

    pair = (
        ("shortName", "paramId")
        if base == "param"
        else (("levtype", "typeOfLevel") if catalog and base == "levtype" else None)
    )
    if pair is not None:
        k1, k2 = pair
        if expected is None:
            return lambda meta: (
                _cast_meta_value(meta.get(k1), cast_fn) is None
                and _cast_meta_value(meta.get(k2), cast_fn) is None
            )
        if cast_fn is None:
            return lambda meta: (
                ((v1 := meta.get(k1)) is not None and matcher(v1))
                or ((v2 := meta.get(k2)) is not None and matcher(v2))
            )
        return lambda meta: (
            ((v1 := _cast_meta_value(meta.get(k1), cast_fn)) is not None and matcher(v1))
            or ((v2 := _cast_meta_value(meta.get(k2), cast_fn)) is not None and matcher(v2))
        )

    alias = _MARS_KEY_ALIASES.get(base)
    if (
        key in _COMPUTED_GETTERS
        or (base in _COMPUTED_GETTERS and not cast_name)
        or (alias is not None and alias in _COMPUTED_GETTERS and not cast_name)
    ):

        def _match_computed(meta: Mapping[str, Any]) -> bool:
            actual = _resolve_meta_key_aliased(meta, key)
            return matches_none if actual is None else matcher(actual)

        return _match_computed

    if alias is not None:

        def _match_aliased(meta: Mapping[str, Any]) -> bool:
            raw = meta.get(base)
            if raw is None:
                raw = meta.get(alias)
            actual = _cast_meta_value(raw, cast_fn)
            return matches_none if actual is None else matcher(actual)

        return _match_aliased

    if cast_fn is None:
        return lambda meta: matcher(actual) if (actual := meta.get(base)) is not None else matches_none

    return lambda meta: (
        matcher(actual) if (actual := _cast_meta_value(meta.get(base), cast_fn)) is not None else matches_none
    )


def _compile_field_filters(
    items: Iterable[tuple[str, Any]],
    *,
    catalog: bool,
    remapping: Mapping[str, _RemappingTemplate] | None = None,
) -> Callable[[Mapping[str, Any]], bool]:
    """Compile a sequence of ``(key, expected)`` filters into one predicate."""
    preds = tuple(_compile_field_filter(k, v, catalog=catalog, remapping=remapping) for k, v in items)
    if len(preds) == 1:
        return preds[0]
    if len(preds) == 2:
        p0, p1 = preds
        return lambda meta: p0(meta) and p1(meta)

    def _match_all(meta: Mapping[str, Any]) -> bool:
        for pred in preds:
            if not pred(meta):
                return False
        return True

    return _match_all


def _matches_meta_filter(meta: Mapping[str, Any], key: str, expected: Any) -> bool:
    return _compile_field_filter(key, expected, catalog=False)(meta)


def _write_chunks_atomic(dest_path: str, chunks: Iterable[bytes], *, append: bool, atomic: bool) -> None:
    """Write byte chunks to ``dest_path`` with optional append or atomic temp-replace."""
    if append or not atomic:
        mode = "ab" if append else "wb"
        with open(dest_path, mode) as fh:
            for chunk in chunks:
                fh.write(chunk)
        return

    parent = os.path.dirname(os.path.abspath(dest_path)) or "."
    fd, tmp_name = tempfile.mkstemp(prefix=".gribx_tmp_", suffix=".grib2", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in chunks:
                fh.write(chunk)
            fh.flush()
        os.replace(tmp_name, dest_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _resolve_catalog_meta_key(
    meta: Mapping[str, Any],
    item: str,
    *,
    default: Any = _UNSET,
) -> Any:
    """Resolve metadata key on a catalog-backed row with MARS key aliases."""
    res = _resolve_meta_key(meta, item, default=_MISSING)
    if res is not _MISSING:
        return res
    base, _, cast = item.partition(":")
    if base == "date":
        mapped = "dataDate" if not cast else f"dataDate:{cast}"
        return _resolve_meta_key(meta, mapped, default=default)
    if base == "levelist":
        mapped = "level" if not cast else f"level:{cast}"
        return _resolve_meta_key(meta, mapped, default=default)
    if base == "param":
        mapped = "shortName" if not cast else f"shortName:{cast}"
        return _resolve_meta_key(meta, mapped, default=default)
    if default is not _UNSET:
        return default
    raise KeyError(item)


def _materialize_catalog_slot_groups(
    src_and_slots: Sequence[tuple[_SourceRef, list[int]]],
) -> None:
    """Batch-materialize missing catalog spans in parallel via ``_gribx_rs.open_catalog_sources``."""
    if not src_and_slots:
        return
    from . import _gribx_rs

    by_opts: dict[
        tuple[bool, tuple[str, ...] | None, bool, bool],
        list[tuple[_SourceRef, list[int]]],
    ] = {}
    for src, slots in src_and_slots:
        assert src._catalog_opts is not None
        by_opts.setdefault(src._catalog_opts, []).append((src, slots))

    for opts, items in by_opts.items():
        prefer_local, defs_tuple, read_pv, skip_corrupted = opts
        file_requests: list[tuple[str, list[tuple[int, int, int]]]] = []
        for src, slots in items:
            assert src._catalog_path is not None and src._catalog_slots is not None
            reqs = [src._catalog_slots[s] for s in slots]
            file_requests.append((src._catalog_path, reqs))

        opened = _gribx_rs.open_catalog_sources(
            file_requests,
            prefer_local=prefer_local,
            definitions_path=list(defs_tuple) if defs_tuple is not None else None,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
        for (src, slots), (grib_idx, mapped_indices) in zip(items, opened):
            assert src._slot_handles is not None
            for slot_idx, grib_msg_idx in zip(slots, mapped_indices):
                src._slot_handles[slot_idx] = (grib_idx, grib_msg_idx)
            if src.index is None:
                src.index = grib_idx


def _is_grib_index_like(obj: Any) -> bool:
    """Return True if ``obj`` is a ``GribIndex`` or a duck-typed ``RemoteGribIndex``."""
    if isinstance(obj, GribIndex):
        return True
    return (
        callable(getattr(obj, "meta_one", None))
        and callable(getattr(obj, "metadata", None))
        and callable(getattr(obj, "decode_one", None))
        and callable(getattr(obj, "decode_batch", None))
        and callable(getattr(obj, "raw_message_bytes", None))
        and callable(getattr(obj, "sub_index", None))
        and hasattr(obj, "__len__")
    )


class _SourceRef:
    """Shared lightweight owner for one opened ``GribIndex``, ``RemoteGribIndex``, or lazy catalog slice."""

    __slots__ = (
        "index",
        "label",
        "path",
        "is_bytes_backed",
        "is_filtered",
        "filter_by_keys",
        "_meta_all",
        "_catalog_path",
        "_catalog_slots",
        "_catalog_metas",
        "_catalog_opts",
        "_slot_handles",
    )

    def __init__(
        self,
        index: Any,
        label: str,
        *,
        path: str | None = None,
        is_bytes_backed: bool = False,
        is_filtered: bool = False,
        filter_by_keys: Mapping[str, Any] | None = None,
    ) -> None:
        self.index: Any = index
        self.label = label
        self.path = path
        self.is_bytes_backed = is_bytes_backed
        self.is_filtered = bool(is_filtered)
        self.filter_by_keys = dict(filter_by_keys) if filter_by_keys else None
        self._meta_all: list[dict[str, Any]] | None = None
        self._catalog_path: str | None = None
        self._catalog_slots: tuple[tuple[int, int, int], ...] | None = None
        self._catalog_metas: tuple[dict[str, Any], ...] | None = None
        self._catalog_opts: tuple[bool, tuple[str, ...] | None, bool, bool] | None = None
        self._slot_handles: dict[int, tuple[GribIndex, int]] | None = None

    def close(self) -> None:
        """Close the underlying index handle (e.g. ``RemoteGribIndex``)."""
        idx = self.index
        if idx is not None:
            close_fn = getattr(idx, "close", None)
            if callable(close_fn):
                close_fn()

    @classmethod
    def from_catalog(
        cls,
        file_path: str,
        slots: Sequence[tuple[int, int, int]],
        metas: Sequence[dict[str, Any]],
        *,
        catalog_opts: tuple[bool, tuple[str, ...] | None, bool, bool],
    ) -> _SourceRef:
        """Create a zero-I/O lazy ``_SourceRef`` backed purely by SQLite catalog metadata."""
        ref = cls(None, file_path, path=None, is_bytes_backed=False)
        ref._catalog_path = file_path
        ref._catalog_slots = tuple(slots)
        ref._catalog_metas = tuple(metas)
        ref._catalog_opts = catalog_opts
        ref._slot_handles = {}
        return ref

    @property
    def is_catalog_lazy(self) -> bool:
        return self._catalog_slots is not None

    def meta_one(self, msg_idx: int) -> dict[str, Any]:
        if self._catalog_metas is not None:
            return self._catalog_metas[msg_idx]
        if self._meta_all is not None:
            return self._meta_all[msg_idx]
        assert self.index is not None
        return self.index.meta_one(msg_idx)

    def sub_index_for(self, msg_idx: int) -> int:
        if self._catalog_slots is not None:
            return int(self._catalog_slots[msg_idx][2])
        assert self.index is not None
        return int(self.index.sub_index(msg_idx))

    def resolve_handle(self, msg_idx: int) -> tuple[Any, int]:
        if self._slot_handles is not None:
            return self._slot_handles[msg_idx]
        assert self.index is not None
        return self.index, msg_idx

    def materialize_one(self, msg_idx: int) -> tuple[Any, int]:
        if self._slot_handles is not None:
            cached = self._slot_handles.get(msg_idx)
            if cached is not None:
                return cached
            _materialize_catalog_slot_groups([(self, [msg_idx])])
            return self._slot_handles[msg_idx]
        assert self.index is not None
        return self.index, msg_idx


class Field:
    """Lazy handle to a single GRIB1/GRIB2 message or submessage backed by ``GribIndex``."""

    __slots__ = ("_src", "_msg_idx", "_meta_cache", "_shape_cache")

    def __init__(
        self,
        source_ref: _SourceRef,
        msg_idx: int,
        *,
        _meta_cache: dict[str, Any] | None = None,
    ) -> None:
        self._src = source_ref
        self._msg_idx = int(msg_idx)
        self._meta_cache = _meta_cache
        self._shape_cache: tuple[int, ...] | None = None

    def _raw_meta(self) -> dict[str, Any]:
        if self._meta_cache is None:
            self._meta_cache = self._src.meta_one(self._msg_idx)
        return self._meta_cache

    @property
    def grib_index(self) -> GribIndex:
        """Underlying ``GribIndex`` backing this field."""
        if self._src.is_catalog_lazy:
            return self._src.materialize_one(self._msg_idx)[0]
        assert self._src.index is not None
        return self._src.index

    @property
    def index(self) -> int:
        """Zero-based message/submessage index within :attr:`grib_index`."""
        if self._src.is_catalog_lazy:
            return self._src.materialize_one(self._msg_idx)[1]
        return self._msg_idx

    @property
    def sub_index(self) -> int:
        """GRIB2 submessage index within the containing GRIB message."""
        return self._src.sub_index_for(self._msg_idx)

    @property
    def source(self) -> str:
        """Human-readable source path or buffer label."""
        return self._src.label

    @property
    def shape(self) -> tuple[int, ...]:
        """Spatial grid shape inferred from Section 3 headers without decoding Section 7."""
        if self._shape_cache is None:
            self._shape_cache = _infer_shape_from_meta(self._raw_meta())
        return self._shape_cache

    def metadata(self, *keys: str, default: Any = _UNSET) -> Any:
        """Return full metadata dict (no args) or resolved value(s) for ``keys``."""
        meta = self._raw_meta()
        if not keys:
            return dict(meta)
        if len(keys) == 1:
            return _resolve_meta_key(meta, keys[0], default=default)
        return tuple(_resolve_meta_key(meta, k, default=default) for k in keys)

    def get(self, key: str, default: Any = None) -> Any:
        """Return metadata value for ``key`` or ``default`` when absent."""
        return _resolve_meta_key(self._raw_meta(), key, default=default)

    def __getitem__(self, key: str) -> Any:
        return _resolve_meta_key(self._raw_meta(), key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return _resolve_meta_key(self._raw_meta(), key, default=_MISSING) is not _MISSING

    def grid_spec(self, include_coords: bool = False) -> dict[str, Any]:
        """Return structured grid specification without decoding Section 7."""
        idx, grib_idx = self._src.materialize_one(self._msg_idx)
        return idx.grid_spec(grib_idx, include_coords=include_coords)

    def grid_coordinates(self) -> dict[str, Any]:
        """Return grid coordinate dictionary from Section 3 without decoding Section 7."""
        idx, grib_idx = self._src.materialize_one(self._msg_idx)
        return idx.grid_coordinates(grib_idx)

    def latlons(self) -> tuple[Any, Any]:
        """Return ``(latitudes, longitudes)`` NumPy arrays shaped to match :attr:`shape`."""
        import numpy as np

        gcoords = self.grid_coordinates()
        if "latitudes" not in gcoords or "longitudes" not in gcoords:
            raise ValueError(
                f"gridType={self.get('gridType')!r} does not provide latitude/longitude coordinates"
            )
        kind = gcoords.get("kind")
        lats = np.asarray(gcoords["latitudes"], dtype=np.float64)
        lons = np.asarray(gcoords["longitudes"], dtype=np.float64)
        shape = self.shape
        if kind == "regular_1d" and len(shape) == 2 and lats.ndim == 1 and lons.ndim == 1:
            if int(self.get("jPointsAreConsecutive", 0)):
                lon2d, lat2d = np.meshgrid(lons, lats, indexing="ij")
                return lat2d, lon2d
            return np.meshgrid(lats, lons, indexing="ij")
        if len(shape) == 2 and lats.size == shape[0] * shape[1] and lons.size == shape[0] * shape[1]:
            return lats.reshape(shape), lons.reshape(shape)
        return lats.ravel(), lons.ravel()

    def raw_message_bytes(self) -> bytes:
        """Return a self-contained GRIB1/GRIB2 message without decoding Section 7."""
        idx, grib_idx = self._src.materialize_one(self._msg_idx)
        raw = idx.raw_message_bytes(grib_idx)
        sub_idx = self.sub_index
        if sub_idx > 0 or (grib_idx + 1 < len(idx) and idx.sub_index(grib_idx + 1) > 0):
            return _extract_single_grib2_submessage(raw, sub_idx)
        if len(raw) >= 20 and raw[:4] == b"GRIB" and raw[7] == 2:
            # Handle a GribIndex pre-filtered down to sub_index==0 of a multi-field message.
            return _extract_single_grib2_submessage(raw, 0)
        return raw

    def to_numpy(
        self,
        dtype: Any = "float32",
        *,
        missing_value: float = float("nan"),
        flatten: bool = False,
        apply_alternative_row_scan: bool | None = None,
    ) -> Any:
        """Decode Section 7 values into a NumPy array (2D for regular grids unless ``flatten=True``)."""
        np_dt, rust_dt, needs_cast = _normalize_dtype(dtype)
        shape = self.shape
        alt_scan = (
            (len(shape) == 2) if apply_alternative_row_scan is None else bool(apply_alternative_row_scan)
        )
        idx, grib_idx = self._src.materialize_one(self._msg_idx)
        arr = idx.decode_one(
            grib_idx,
            dtype=rust_dt,
            missing_value=float(missing_value),
            apply_alternative_row_scan=alt_scan,
        )
        if needs_cast:
            arr = arr.astype(np_dt, copy=False)
        if flatten or len(shape) <= 1:
            return arr
        return arr.reshape(shape)

    @property
    def values(self) -> Any:
        """Decoded grid values as ``float32`` NumPy array."""
        return self.to_numpy()

    def to_grib(self, path: str | os.PathLike[str], **kwargs: Any) -> None:
        """Write this single field to a GRIB file."""
        FieldList._from_parts((self._src,), ((0, self._msg_idx),)).to_grib(path, **kwargs)

    def to_xarray(self, **kwargs: Any) -> Any:
        """Convert this single field to an ``xarray.Dataset`` via :func:`gribx.open_dataset`."""
        return FieldList._from_parts((self._src,), ((0, self._msg_idx),)).to_xarray(**kwargs)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Field):
            return NotImplemented
        if self._src is other._src and self._msg_idx == other._msg_idx:
            return True
        if (
            not self._src.is_catalog_lazy
            and not other._src.is_catalog_lazy
            and self._src.index is other._src.index
            and self._msg_idx == other._msg_idx
        ):
            return True
        return self.raw_message_bytes() == other.raw_message_bytes()

    def __repr__(self) -> str:
        meta = self._raw_meta()
        sn = meta.get("shortName", "?")
        tol = meta.get("typeOfLevel", "?")
        lvl = meta.get("level", "?")
        date = meta.get("dataDate", "?")
        time = meta.get("dataTime", "?")
        step = meta.get("endStep", "?")
        ed = meta.get("edition", "?")
        return (
            f"Field(shortName={sn!r}, typeOfLevel={tol!r}, level={lvl!r}, "
            f"dataDate={date!r}, dataTime={time!r}, step={step!r}, edition={ed!r})"
        )

    def _repr_html_(self) -> str:
        from ._repr import display_path, render_html_card

        meta = self._raw_meta()
        try:
            shape: tuple[int, ...] | None = self.shape
        except (KeyError, TypeError, ValueError):
            shape = None
        sn = str(meta.get("shortName", "?"))
        tol = meta.get("typeOfLevel", "?")
        lvl = meta.get("level", "?")
        date = meta.get("dataDate", "?")
        time = meta.get("dataTime", "?")
        step = meta.get("endStep", meta.get("step", "?"))
        ed = meta.get("edition")

        badges: list[tuple[str, bool]] = []
        if ed is not None:
            badges.append((f"GRIB{ed}", False))
        if shape:
            badges.append((f"shape={shape}", False))
        badges.append((f"{tol}={lvl}", False))

        fields: list[tuple[str, str]] = [("shortName", sn)]
        name = meta.get("name")
        if name:
            fields.append(("name", str(name)))
        fields.extend(
            [
                ("typeOfLevel", str(tol)),
                ("level", str(lvl)),
                ("dataDate", str(date)),
                ("dataTime", str(time)),
                ("step", str(step)),
            ]
        )
        grid_type = meta.get("gridType")
        if grid_type:
            fields.append(("gridType", str(grid_type)))
        if shape is not None:
            fields.append(("shape", str(shape)))
        src_label = display_path(self.source)
        if src_label:
            fields.append(("source", src_label))
        return render_html_card("gribx.Field", subtitle=sn, badges=badges, fields=fields)


def _compact_entries(
    sources: Sequence[_SourceRef],
    entries: Sequence[tuple[int, int]],
) -> tuple[tuple[_SourceRef, ...], tuple[tuple[int, int], ...]]:
    """Drop unreferenced ``_SourceRef``s and remap entry source slots deterministically."""
    if not entries:
        return (), ()
    if len(sources) == 1:
        return (sources[0],), tuple(entries)
    remap: dict[int, int] = {}
    new_sources: list[_SourceRef] = []
    new_entries: list[tuple[int, int]] = []
    for src_pos, msg_idx in entries:
        mapped = remap.get(src_pos)
        if mapped is None:
            mapped = len(new_sources)
            remap[src_pos] = mapped
            new_sources.append(sources[src_pos])
        new_entries.append((mapped, msg_idx))
    return tuple(new_sources), tuple(new_entries)


def _expand_path_inputs(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[str]:
    """Expand a path, glob pattern, or iterable of paths/globs into concrete file paths."""
    if isinstance(paths, (str, os.PathLike)):
        raw = os.fspath(paths)
        if glob.has_magic(raw):
            matched = sorted(glob.glob(raw, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no GRIB files matched {raw!r}")
            return matched
        return [raw]

    out: list[str] = []
    for item in paths:
        raw = os.fspath(item)
        if glob.has_magic(raw):
            matched = sorted(glob.glob(raw, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no GRIB files matched {raw!r}")
            out.extend(matched)
        else:
            out.append(raw)
    return out


def _check_corrupted(
    idx: GribIndex,
    label: str,
    errors: str,
    *,
    allow_empty: bool = False,
) -> None:
    skipped = getattr(idx, "skipped_offsets", None)
    if skipped:
        if errors == "raise":
            raise ValueError(f"corrupted GRIB message(s) at byte offsets {skipped} in {label!r}")
        if errors == "warn":
            import logging

            log = logging.getLogger(__name__)
            for off in skipped:
                log.warning("skipping corrupted GRIB message at offset %d in %r", off, label)
    if not allow_empty and len(idx) == 0:
        raise EOFError(f"No valid GRIB message found: {label!r}")


def _build_source_from_path_list(
    paths: list[str],
    *,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
    read_pv: bool = False,
    errors: str = "warn",
    filter_by_keys: dict[str, Any] | None = None,
) -> list[_SourceRef]:
    skip_corrupted = errors != "raise"
    if not paths:
        return []
    if len(paths) == 1:
        p = paths[0]
        idx = GribIndex.open(
            p,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
            filter_by_keys=filter_by_keys,
        )
        _check_corrupted(idx, p, errors, allow_empty=bool(filter_by_keys))
        return [
            _SourceRef(
                idx,
                p,
                path=p,
                is_filtered=bool(filter_by_keys),
                filter_by_keys=filter_by_keys,
            )
        ]

    indices = GribIndex.open_parallel(
        paths,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        read_pv=read_pv,
        skip_corrupted=skip_corrupted,
    )
    refs: list[_SourceRef] = []
    for p, idx in zip(paths, indices):
        _check_corrupted(idx, p, errors, allow_empty=False)
        refs.append(_SourceRef(idx, p, path=p))
    return refs


def _normalize_write_mode(mode: str) -> bool:
    if mode in ("wb", "w"):
        return False
    if mode in ("ab", "a"):
        return True
    raise ValueError(f"unsupported write mode {mode!r}; expected 'wb' or 'ab'")


class FieldList(Sequence[Field]):
    """Lazy, zero-decode collection of :class:`Field` handles across GRIB1/GRIB2 sources."""

    __slots__ = ("_sources", "_entries", "_owned_sources")

    def __init__(self, fields: Iterable[Field] = ()) -> None:
        src_map: dict[int, int] = {}
        sources: list[_SourceRef] = []
        entries: list[tuple[int, int]] = []
        for item in fields:
            if not isinstance(item, Field):
                raise TypeError(f"FieldList expected Field instances, got {type(item).__name__}")
            key = id(item._src)
            src_pos = src_map.get(key)
            if src_pos is None:
                src_pos = len(sources)
                src_map[key] = src_pos
                sources.append(item._src)
            entries.append((src_pos, item._msg_idx))
        self._sources: tuple[_SourceRef, ...] = tuple(sources)
        self._entries: tuple[tuple[int, int], ...] = tuple(entries)
        self._owned_sources: tuple[_SourceRef, ...] = ()

    @classmethod
    def _from_parts(
        cls,
        sources: Sequence[_SourceRef],
        entries: Sequence[tuple[int, int]],
    ) -> FieldList:
        obj = cls.__new__(cls)
        comp_sources, comp_entries = _compact_entries(sources, entries)
        obj._sources = comp_sources
        obj._entries = comp_entries
        obj._owned_sources = ()
        return obj

    @classmethod
    def _from_source_refs(
        cls,
        refs: Sequence[_SourceRef],
        *,
        owned_sources: Sequence[_SourceRef] = (),
    ) -> FieldList:
        obj = cls.__new__(cls)
        sources = tuple(refs)
        entries: list[tuple[int, int]] = []
        for src_pos, ref in enumerate(sources):
            assert ref.index is not None
            n = len(ref.index)
            entries.extend((src_pos, i) for i in range(n))
        obj._sources = sources
        obj._entries = tuple(entries)
        obj._owned_sources = tuple(owned_sources)
        return obj

    @classmethod
    def from_files(
        cls,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        read_keys: Iterable[str] = (),
        errors: str = "warn",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        cache_index: bool = True,
    ) -> FieldList:
        """Open one file, glob pattern, or sequence of files lazily without decoding payloads."""
        _ = cache_index  # Accepted for parity with open_grib_index/open_file.
        file_list = _expand_path_inputs(paths)
        if not file_list:
            return cls()
        defs_list = defs_list_or_none(definitions_path)
        read_pv = "pv" in set(read_keys)
        fbk = dict(filter_by_keys) if filter_by_keys else None
        rust_fbk: dict[str, Any] | None = None
        py_fbk: dict[str, Any] | None = None
        if fbk:
            rust_part, py_part = _split_filters_for_rust(fbk)
            rust_fbk = rust_part if (len(file_list) == 1 and not py_part and rust_part) else None
            py_fbk = fbk if rust_fbk is None else None

        refs = _build_source_from_path_list(
            file_list,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            errors=errors,
            filter_by_keys=rust_fbk,
        )
        fl = cls._from_source_refs(refs)
        if py_fbk:
            return fl.sel(py_fbk)
        return fl

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview | Sequence[bytes | bytearray | memoryview],
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        read_keys: Iterable[str] = (),
        errors: str = "warn",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
    ) -> FieldList:
        """Open an in-memory GRIB buffer or chunk sequence without decoding payloads."""
        defs_list = defs_list_or_none(definitions_path)
        read_pv = "pv" in set(read_keys)
        skip_corrupted = errors != "raise"
        fbk = dict(filter_by_keys) if filter_by_keys else None
        rust_fbk, py_fbk = _split_filters_for_rust(fbk) if fbk else ({}, {})
        pushdown_fbk = rust_fbk if (rust_fbk and not py_fbk) else None

        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytes(data) if isinstance(data, bytearray) else data
            idx = GribIndex.from_bytes(
                raw,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                read_pv=read_pv,
                skip_corrupted=skip_corrupted,
                filter_by_keys=pushdown_fbk,
            )
            label = "<bytes>"
        else:
            idx = GribIndex.from_chunks(
                data,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                read_pv=read_pv,
                skip_corrupted=skip_corrupted,
                filter_by_keys=pushdown_fbk,
            )
            label = "<chunks>"

        _check_corrupted(idx, label, errors, allow_empty=bool(pushdown_fbk))
        fl = cls._from_source_refs(
            (
                _SourceRef(
                    idx,
                    label,
                    is_bytes_backed=True,
                    is_filtered=bool(pushdown_fbk),
                    filter_by_keys=pushdown_fbk,
                ),
            )
        )
        if fbk and pushdown_fbk is None:
            return fl.sel(fbk)
        return fl

    @classmethod
    def from_grib_index(
        cls,
        grib_index: Any,
        *,
        source: str | None = None,
        filter_by_keys: Mapping[str, Any] | None = None,
    ) -> FieldList:
        """Wrap an existing ``GribIndex`` or ``RemoteGribIndex`` without re-opening or decoding payloads."""
        if not _is_grib_index_like(grib_index):
            raise TypeError(f"expected GribIndex or RemoteGribIndex, got {type(grib_index).__name__}")
        label = source or f"<{type(grib_index).__name__}>"
        path = source if source and not is_remote_url(source) and os.path.exists(source) else None
        fl = cls._from_source_refs((_SourceRef(grib_index, label, path=path),))
        if filter_by_keys:
            return fl.sel(filter_by_keys)
        return fl

    def close(self) -> None:
        """Close any remote index handles owned by this ``FieldList``."""
        owned = self._owned_sources
        self._owned_sources = ()
        for src in owned:
            src.close()

    def __enter__(self) -> FieldList:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    @classmethod
    def concat(cls, fieldlists: Iterable[FieldList | Field]) -> FieldList:
        """Concatenate multiple ``FieldList`` or ``Field`` objects lazily."""
        return concat_fieldlists(fieldlists)

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return len(self._entries) > 0

    @overload
    def __getitem__(self, item: int, /) -> Field: ...

    @overload
    def __getitem__(self, item: slice, /) -> FieldList: ...

    @overload
    def __getitem__(self, item: Sequence[int] | Any, /) -> FieldList: ...

    def __getitem__(self, item: int | slice | Sequence[int] | Any, /) -> Field | FieldList:
        if isinstance(item, slice):
            return FieldList._from_parts(self._sources, self._entries[item])
        if isinstance(item, int) and not isinstance(item, bool):
            src_pos, msg_idx = self._entries[item]
            return Field(self._sources[src_pos], msg_idx)
        # Support numpy integer scalars without importing numpy at module level
        if hasattr(item, "__index__") and not isinstance(item, bool):
            src_pos, msg_idx = self._entries[item.__index__()]
            return Field(self._sources[src_pos], msg_idx)
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            return self._select_positions(item)
        if hasattr(item, "tolist") and hasattr(item, "dtype"):
            return self._select_positions(item.tolist())
        raise TypeError(
            f"FieldList indices must be integers, slices, or sequences, not {type(item).__name__}"
        )

    def _select_positions(self, positions: Iterable[Any]) -> FieldList:
        pos_list = list(positions)
        if not pos_list:
            return FieldList()
        if all(isinstance(x, bool) for x in pos_list):
            if len(pos_list) != len(self._entries):
                raise IndexError(
                    f"boolean mask length {len(pos_list)} does not match FieldList length {len(self._entries)}"
                )
            chosen = [entry for entry, flag in zip(self._entries, pos_list) if flag]
            return FieldList._from_parts(self._sources, chosen)
        n = len(self._entries)
        chosen = []
        for idx_raw in pos_list:
            if isinstance(idx_raw, bool):
                raise TypeError("cannot mix bool and int in FieldList positional indexing")
            idx = int(idx_raw)
            if idx < 0:
                idx += n
            if idx < 0 or idx >= n:
                raise IndexError(f"FieldList index {idx_raw} out of range for length {n}")
            chosen.append(self._entries[idx])
        return FieldList._from_parts(self._sources, chosen)

    def __iter__(self) -> Iterator[Field]:
        sources = self._sources
        for src_pos, msg_idx in self._entries:
            yield Field(sources[src_pos], msg_idx)

    def __add__(self, other: FieldList | Field) -> FieldList:
        if isinstance(other, FieldList):
            return concat_fieldlists(self, other)
        if isinstance(other, Field):
            return concat_fieldlists(self, FieldList((other,)))
        return NotImplemented

    def __radd__(self, other: Field) -> FieldList:
        if isinstance(other, Field):
            return concat_fieldlists(FieldList((other,)), self)
        return NotImplemented

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FieldList):
            return NotImplemented
        if len(self) != len(other):
            return False
        return all(a == b for a, b in zip(self, other))

    def grid_spec(self, index: int = 0, include_coords: bool = False) -> dict[str, Any]:
        """Return structured grid specification for field ``index`` without decoding Section 7."""
        return self[index].grid_spec(include_coords=include_coords)

    def head(self, n: int = 5) -> FieldList:
        """Return a lazy ``FieldList`` of the first ``n`` fields without decoding payloads."""
        count = _validate_count(n, method="head")
        if count <= 0:
            return FieldList()
        return self[:count]

    def tail(self, n: int = 5) -> FieldList:
        """Return a lazy ``FieldList`` of the last ``n`` fields without decoding payloads."""
        count = _validate_count(n, method="tail")
        if count <= 0:
            return FieldList()
        return self[-count:]

    def ls(
        self,
        n: int | None = None,
        *,
        keys: Sequence[str] | None = None,
        extra_keys: Sequence[str] | None = None,
    ) -> FieldTable:
        """Return a lightweight metadata table for leading, trailing, or all fields without decoding payloads."""
        col_keys = list(_DEFAULT_LS_KEYS) if keys is None else _normalize_key_seq(keys)
        if extra_keys is not None:
            seen = set(col_keys)
            for k in _normalize_key_seq(extra_keys):
                if k not in seen:
                    col_keys.append(k)
                    seen.add(k)

        total = len(self._entries)
        if n is None:
            subset = self
        else:
            count = _validate_count(n, method="ls")
            if count == 0:
                subset = FieldList()
            elif count > 0:
                subset = self.head(count)
            else:
                subset = self.tail(-count)

        if not subset._entries:
            rows: list[tuple[Any, ...]] = []
        elif not col_keys:
            rows = [() for _ in range(len(subset._entries))]
        else:
            rows = subset._eval_keys_per_entry(col_keys, default=None)

        return FieldTable(
            col_keys,
            rows,
            title="gribx.FieldList.ls",
            heading=f"Fields (showing {len(rows)} of {total})",
            badges=(f"{len(rows)} rows", f"{total} total"),
            total=total,
            empty_note="(empty FieldList)" if total == 0 else "(no rows selected)",
        )

    def describe(
        self,
        *params: str,
        keys: Sequence[str] | None = None,
    ) -> FieldTable:
        """Summarize field counts and unique metadata value ranges per parameter without decoding payloads."""
        from ._repr import format_range_or_list

        raw_keys = list(_DEFAULT_DESCRIBE_KEYS) if keys is None else _normalize_key_seq(keys)
        summary_keys: list[str] = []
        seen_keys: set[str] = {"shortName", "count"}
        for k in raw_keys:
            if k not in seen_keys:
                summary_keys.append(k)
                seen_keys.add(k)

        columns = ("shortName", "count", *summary_keys)
        subset = self.sel(shortName=list(params)) if params else self
        if not subset._entries:
            return FieldTable(
                columns,
                (),
                title="gribx.FieldList.describe",
                heading="Parameters (0)",
                badges=("0 parameters", "0 fields"),
                total=0,
                empty_note="(empty FieldList)",
            )

        groups = subset.group_by("shortName")
        rows: list[tuple[Any, ...]] = []
        for param_name in sorted(groups.keys(), key=_sort_key_atom):
            grp = groups[param_name]
            if summary_keys:
                uniq = grp.unique_values(*summary_keys, sort=True)
                key_cells = tuple(
                    format_range_or_list(uniq[k]) if uniq.get(k) else None for k in summary_keys
                )
            else:
                key_cells = ()
            rows.append((param_name, len(grp), *key_cells))

        return FieldTable(
            columns,
            rows,
            title="gribx.FieldList.describe",
            heading=f"Parameters ({len(rows)})",
            badges=(f"{len(rows)} parameters", f"{len(subset)} fields"),
            total=len(rows),
            empty_note="(empty FieldList)",
        )

    def _eval_keys_per_entry(
        self,
        keys: Sequence[str],
        *,
        default: Any = None,
    ) -> list[tuple[Any, ...]]:
        """Evaluate ``keys`` for every entry using Rust ``build_field_index`` where possible."""
        if not self._entries:
            return []
        key_list = list(keys)
        n = len(self._entries)
        out: list[tuple[Any, ...] | None] = [None] * n

        by_src: dict[int, list[tuple[int, int]]] = {}
        for pos, (src_pos, msg_idx) in enumerate(self._entries):
            by_src.setdefault(src_pos, []).append((pos, msg_idx))

        for src_pos, items in by_src.items():
            src = self._sources[src_pos]
            if src.is_catalog_lazy:
                for pos, msg_idx in items:
                    meta = src.meta_one(msg_idx)
                    out[pos] = tuple(_resolve_catalog_meta_key(meta, k, default=default) for k in key_list)
                continue
            build_fn = getattr(src.index, "build_field_index", None)
            rust_groups = build_fn(key_list, None) if (build_fn is not None and key_list) else None
            if rust_groups is not None:
                msg_to_row: dict[int, tuple[Any, ...]] = {}
                for hdr_tuple, msg_ids in rust_groups:
                    cleaned = tuple(default if v == "undef" else v for v in hdr_tuple)
                    for mid in msg_ids:
                        msg_to_row[mid] = cleaned
                for pos, msg_idx in items:
                    row = msg_to_row.get(msg_idx)
                    if row is None:
                        meta = src.meta_one(msg_idx)
                        row = tuple(_resolve_meta_key(meta, k, default=default) for k in key_list)
                    out[pos] = row
            else:
                for pos, msg_idx in items:
                    meta = src.meta_one(msg_idx)
                    out[pos] = tuple(_resolve_meta_key(meta, k, default=default) for k in key_list)

        return out  # type: ignore[return-value]

    def sel(
        self,
        filter_by_keys: Mapping[str, Any] | None = None,
        *,
        remapping: Mapping[str, str] | None = None,
        **filters: Any,
    ) -> FieldList:
        """Return a lazy subset matching metadata ``filters`` without decoding payloads."""
        parsed_remapping = _parse_remapping(remapping)
        merged: dict[str, Any] = {}
        if filter_by_keys is not None:
            merged.update(filter_by_keys)
        merged.update(filters)
        if not merged or not self._entries:
            return FieldList._from_parts(self._sources, self._entries)

        rust_filters, py_filters = _split_filters_for_rust(merged, remapped_keys=parsed_remapping)
        py_keys = list(py_filters.keys())
        py_preds = list(py_filters.values())
        has_active_remapping = bool(parsed_remapping) and any(k in parsed_remapping for k in py_keys)
        index_keys = _expand_remapped_keys(py_keys, parsed_remapping)[0] if has_active_remapping else py_keys

        matched_by_src: dict[int, set[int] | None] = {}
        src_positions = (0,) if len(self._sources) == 1 else {s for s, _ in self._entries}
        for src_pos in src_positions:
            src = self._sources[src_pos]
            if src.is_catalog_lazy:
                matched_by_src[src_pos] = None
                continue
            build_fn = getattr(src.index, "build_field_index", None)
            if build_fn is None:
                matched_by_src[src_pos] = None
                continue

            if py_keys:
                groups = build_fn(index_keys, rust_filters or None)
                if groups is None:
                    matched_by_src[src_pos] = None
                elif has_active_remapping:
                    allowed: set[int] = set()
                    py_items = list(zip(py_keys, py_preds))
                    for hdr_tuple, msg_ids in groups:
                        row_map = {
                            sk: (None if val == "undef" else val) for sk, val in zip(index_keys, hdr_tuple)
                        }
                        if all(
                            _matches_predicate(
                                _format_remapping_template(parsed_remapping[k][0], row_map)
                                if k in parsed_remapping
                                else row_map[k],
                                pred,
                            )
                            for k, pred in py_items
                        ):
                            allowed.update(msg_ids)
                    matched_by_src[src_pos] = allowed
                else:
                    allowed = set()
                    for hdr_tuple, msg_ids in groups:
                        if all(
                            _matches_predicate(None if val == "undef" else val, pred)
                            for val, pred in zip(hdr_tuple, py_preds)
                        ):
                            allowed.update(msg_ids)
                    matched_by_src[src_pos] = allowed
            else:
                groups = build_fn([], rust_filters)
                if groups is None:
                    matched_by_src[src_pos] = None
                elif not groups:
                    matched_by_src[src_pos] = set()
                else:
                    matched_by_src[src_pos] = set(groups[0][1])

        if len(self._sources) == 1:
            mset = matched_by_src[0]
            if mset is not None:
                filtered = [entry for entry in self._entries if entry[1] in mset]
            else:
                src0 = self._sources[0]
                meta_one = src0.meta_one
                pred_fn = _compile_field_filters(
                    merged.items(),
                    catalog=src0.is_catalog_lazy,
                    remapping=parsed_remapping,
                )
                filtered = [entry for entry in self._entries if pred_fn(meta_one(entry[1]))]
        else:
            merged_items = list(merged.items())
            cat_pred: Callable[[Mapping[str, Any]], bool] | None = None
            std_pred: Callable[[Mapping[str, Any]], bool] | None = None
            filtered = []
            for entry in self._entries:
                src_pos, msg_idx = entry
                matched_set = matched_by_src[src_pos]
                if matched_set is None:
                    src = self._sources[src_pos]
                    meta = src.meta_one(msg_idx)
                    if src.is_catalog_lazy:
                        if cat_pred is None:
                            cat_pred = _compile_field_filters(
                                merged_items,
                                catalog=True,
                                remapping=parsed_remapping,
                            )
                        if cat_pred(meta):
                            filtered.append(entry)
                    else:
                        if std_pred is None:
                            std_pred = _compile_field_filters(
                                merged_items,
                                catalog=False,
                                remapping=parsed_remapping,
                            )
                        if std_pred(meta):
                            filtered.append(entry)
                elif msg_idx in matched_set:
                    filtered.append(entry)

        return FieldList._from_parts(self._sources, filtered)

    def isel(
        self,
        indexers: int | slice | Sequence[int] | Mapping[str, Any] | None = None,
        /,
        **key_indexers: Any,
    ) -> Field | FieldList:
        """Select fields by positional index or by positional index into sorted unique key values."""
        if indexers is not None and not isinstance(indexers, Mapping):
            if key_indexers:
                raise TypeError("cannot mix positional indexer with keyword key indexers in isel()")
            return self[indexers]

        merged: dict[str, Any] = {}
        if isinstance(indexers, Mapping):
            merged.update(indexers)
        merged.update(key_indexers)
        if not merged:
            return FieldList._from_parts(self._sources, self._entries)

        key_list = list(merged.keys())
        rows = self._eval_keys_per_entry(key_list, default=_UNSET)

        allowed_sets: list[set[Any]] = []
        for col_idx, (k, idx_spec) in enumerate(merged.items()):
            bucket = dict.fromkeys(map(itemgetter(col_idx), rows))
            bucket.pop(_UNSET, None)
            bucket.pop(None, None)
            vals = list(bucket.keys())
            vals.sort(key=_sort_key_atom)
            if isinstance(idx_spec, slice):
                chosen = vals[idx_spec]
            elif isinstance(idx_spec, int) and not isinstance(idx_spec, bool):
                chosen = [vals[idx_spec]]
            elif isinstance(idx_spec, Iterable) and not isinstance(idx_spec, (str, bytes)):
                chosen = [vals[int(i)] for i in idx_spec]
            else:
                raise TypeError(
                    f"unsupported isel indexer {idx_spec!r} for key {k!r}; "
                    "expected int, slice, or iterable of ints"
                )
            allowed_sets.append(set(chosen))

        filtered = [
            entry
            for entry, row in zip(self._entries, rows)
            if all((None if val is _UNSET else val) in allowed for val, allowed in zip(row, allowed_sets))
        ]
        return FieldList._from_parts(self._sources, filtered)

    def order_by(
        self,
        *keys: str | Sequence[str] | Mapping[str, Any],
        ascending: bool | Sequence[bool] = True,
        remapping: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> FieldList:
        """Return a lazily reordered ``FieldList`` sorted by metadata keys, directions, or value lists."""
        parsed_remapping = _parse_remapping(remapping)
        key_list: list[str] = []
        asc_list: list[bool] = []
        rank_list: list[dict[Any, int] | None] = []

        if len(keys) == 1 and isinstance(keys[0], Mapping):
            for k, spec in keys[0].items():
                is_asc, rank = _parse_order_spec(spec)
                key_list.append(str(k))
                asc_list.append(is_asc)
                rank_list.append(rank)
        elif keys:
            if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
                pos_keys = [str(k) for k in keys[0]]
            else:
                pos_keys = [str(k) for k in keys]
            if isinstance(ascending, bool):
                pos_asc = [ascending] * len(pos_keys)
            else:
                pos_asc = [bool(a) for a in ascending]
                if len(pos_asc) != len(pos_keys):
                    raise ValueError(
                        f"ascending length {len(pos_asc)} must match keys length {len(pos_keys)}"
                    )
            key_list.extend(pos_keys)
            asc_list.extend(pos_asc)
            rank_list.extend([None] * len(pos_keys))

        for k, spec in kwargs.items():
            is_asc, rank = _parse_order_spec(spec)
            key_list.append(str(k))
            asc_list.append(is_asc)
            rank_list.append(rank)

        if not key_list:
            raise ValueError("at least one metadata key is required for order_by()")
        if not self._entries:
            return FieldList()

        has_active_remapping = bool(parsed_remapping) and any(k in parsed_remapping for k in key_list)
        if not has_active_remapping:
            rows = self._eval_keys_per_entry(key_list, default=None)
        else:
            eval_keys, eval_pos = _expand_remapped_keys(key_list, parsed_remapping)
            raw_rows = (
                self._eval_keys_per_entry(eval_keys, default=None)
                if eval_keys
                else [() for _ in self._entries]
            )
            rows = []
            for raw_row in raw_rows:
                row_map = dict(zip(eval_keys, raw_row))
                rows.append(
                    tuple(
                        _format_remapping_template(parsed_remapping[k][0], row_map)
                        if k in parsed_remapping
                        else raw_row[eval_pos[k]]
                        for k in key_list
                    )
                )
        order = list(range(len(self._entries)))
        # Multi-pass stable sort from least-significant key to most-significant key.
        for col_idx in range(len(key_list) - 1, -1, -1):
            rank_map = rank_list[col_idx]
            if rank_map is not None:

                def _custom_key(
                    pos: int,
                    c: int = col_idx,
                    rmap: dict[Any, int] = rank_map,
                ) -> tuple[Any, ...]:
                    val = rows[pos][c]
                    try:
                        r = rmap.get(val)
                    except TypeError:
                        r = None
                    if r is not None:
                        return (0, r)
                    return (1, _sort_key_atom(val))

                order.sort(key=_custom_key)
            else:
                is_asc = asc_list[col_idx]

                def _col_key(pos: int, c: int = col_idx) -> tuple[Any, ...]:
                    return _sort_key_atom(rows[pos][c])

                order.sort(key=_col_key, reverse=not is_asc)

        sorted_entries = [self._entries[pos] for pos in order]
        return FieldList._from_parts(self._sources, sorted_entries)

    def group_by(self, *keys: str | Sequence[str]) -> dict[Any, FieldList]:
        """Group fields lazily by one or more metadata keys, returning ``{key_or_tuple: FieldList}``."""
        if len(keys) == 1 and isinstance(keys[0], (list, tuple)):
            key_list = [str(k) for k in keys[0]]
        else:
            key_list = [str(k) for k in keys]
        if not key_list:
            raise ValueError("at least one grouping key is required for group_by()")

        rows = self._eval_keys_per_entry(key_list, default=None)
        buckets: dict[Any, list[tuple[int, int]]] = {}
        single_key = len(key_list) == 1
        for entry, row in zip(self._entries, rows):
            grp_key = row[0] if single_key else row
            buckets.setdefault(grp_key, []).append(entry)

        return {
            grp_key: FieldList._from_parts(self._sources, grp_entries)
            for grp_key, grp_entries in buckets.items()
        }

    def unique_values(self, *keys: str, sort: bool = True) -> dict[str, list[Any]]:
        """Return unique non-missing metadata values for each requested key."""
        if not self._entries:
            return {k: [] for k in keys}
        if not keys:
            all_keys: set[str] = set()
            for field in self:
                all_keys.update(field._raw_meta().keys())
            key_list = sorted(all_keys)
        else:
            key_list = list(keys)

        rows = self._eval_keys_per_entry(key_list, default=_MISSING)
        out: dict[str, list[Any]] = {}
        for col_idx, key in enumerate(key_list):
            bucket = dict.fromkeys(map(itemgetter(col_idx), rows))
            bucket.pop(_MISSING, None)
            bucket.pop(None, None)
            vals = list(bucket.keys())
            if sort:
                vals.sort(key=_sort_key_atom)
            out[key] = vals
        return out

    def unique(
        self,
        *keys: str | Sequence[str],
        sort: bool = True,
    ) -> list[Any] | dict[str, list[Any]]:
        """Return unique metadata values (``list`` for one string key, ``dict`` for multiple or all keys)."""
        if len(keys) == 1 and isinstance(keys[0], str):
            key = keys[0]
            return self.unique_values(key, sort=sort)[key]
        flat_keys: list[str] = []
        for item in keys:
            if isinstance(item, str):
                flat_keys.append(item)
            else:
                flat_keys.extend(str(k) for k in item)
        return self.unique_values(*flat_keys, sort=sort)

    def get(self, key: str, default: Any = None) -> list[Any]:
        """Return metadata values for ``key`` across all fields, using ``default`` when absent."""
        if not self._entries:
            return []
        rows = self._eval_keys_per_entry((key,), default=default)
        return [row[0] for row in rows]

    def metadata(
        self,
        *keys: str,
        default: Any = None,
        astype: type | None = None,
    ) -> list[Any]:
        """Return metadata across all fields without decoding Section 7 payloads."""
        if not keys:
            return [f.metadata() for f in self]
        rows = self._eval_keys_per_entry(keys, default=default)
        if astype is dict:
            return [dict(zip(keys, row)) for row in rows]
        if astype is list:
            return [list(row) for row in rows]
        if len(keys) == 1:
            return [row[0] for row in rows]
        return rows

    def batched(self, batch_size: int) -> Iterator[FieldList]:
        """Yield consecutive ``FieldList`` slices of up to ``batch_size`` fields lazily."""
        size = int(batch_size)
        if size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size!r}")
        for start in range(0, len(self._entries), size):
            yield self[start : start + size]

    def _resolve_entry_shapes(self) -> list[tuple[int, ...]]:
        """Infer spatial shape per entry, reusing ``md5GridSection`` groups to avoid N× ``meta_one`` FFI calls."""
        needed_by_src: dict[int, set[int]] = {}
        for s, m in self._entries:
            needed_by_src.setdefault(s, set()).add(m)

        shapes_by_src: dict[int, dict[int, tuple[int, ...]]] = {}
        for src_pos, needed_msgs in needed_by_src.items():
            src = self._sources[src_pos]
            src_shapes: dict[int, tuple[int, ...]] = {}
            if not src.is_catalog_lazy and len(needed_msgs) > 4:
                build_fn = getattr(src.index, "build_field_index", None)
                groups = build_fn(["md5GridSection"], None) if build_fn is not None else None
                if groups is not None:
                    for hdr_tuple, msg_ids in groups:
                        md5_val = hdr_tuple[0]
                        if is_usable_grid_md5(md5_val):
                            rep_m: int | None = None
                            for mid in msg_ids:
                                if mid in needed_msgs:
                                    rep_m = mid
                                    break
                            if rep_m is not None:
                                rep_shape = _infer_shape_from_meta(src.meta_one(rep_m))
                                for mid in msg_ids:
                                    if mid in needed_msgs:
                                        src_shapes[mid] = rep_shape
            for mid in needed_msgs:
                if mid not in src_shapes:
                    src_shapes[mid] = _infer_shape_from_meta(src.meta_one(mid))
            shapes_by_src[src_pos] = src_shapes

        return [shapes_by_src[s][m] for s, m in self._entries]

    def _materialize_catalog_sources(self) -> None:
        """Materialize all uncached catalog-backed spans in one batched parallel Rust call."""
        if not self._entries:
            return
        needed_by_src: dict[int, list[int]] = {}
        seen_by_src: dict[int, set[int]] = {}
        for src_pos, slot_idx in self._entries:
            src = self._sources[src_pos]
            if not src.is_catalog_lazy:
                continue
            assert src._slot_handles is not None
            if slot_idx in src._slot_handles:
                continue
            seen = seen_by_src.setdefault(src_pos, set())
            if slot_idx not in seen:
                seen.add(slot_idx)
                needed_by_src.setdefault(src_pos, []).append(slot_idx)
        if not needed_by_src:
            return
        groups = [(self._sources[src_pos], slots) for src_pos, slots in needed_by_src.items()]
        _materialize_catalog_slot_groups(groups)

    def to_numpy(
        self,
        dtype: Any = "float32",
        *,
        missing_value: float = float("nan"),
        flatten: bool = False,
        apply_alternative_row_scan: bool | None = None,
    ) -> Any:
        """Decode all fields via batched Rust ``decode_batch`` into a stacked NumPy array."""
        import numpy as np

        np_dt, rust_dt, needs_cast = _normalize_dtype(dtype)
        n = len(self._entries)
        if n == 0:
            return np.empty((0,), dtype=np_dt)

        shapes = self._resolve_entry_shapes()
        if flatten:
            total_pts = {math.prod(sh) for sh in set(shapes)}
            if len(total_pts) != 1:
                raise ValueError(
                    f"FieldList.to_numpy(flatten=True) requires uniform numberOfPoints; got {sorted(total_pts)}"
                )
            field_shape: tuple[int, ...] = (next(iter(total_pts)),)
        else:
            unique_shapes = set(shapes)
            if len(unique_shapes) != 1:
                raise ValueError(
                    "FieldList.to_numpy() requires uniform field shapes across the collection; "
                    f"got {sorted(unique_shapes)}. Filter with .sel(...) or .group_by(...) first."
                )
            field_shape = shapes[0]

        self._materialize_catalog_sources()

        missing_f = float(missing_value)

        def _decode_and_shape(
            decode_fn: Any,
            arg: Any,
            count: int,
            entry_alt: bool,
        ) -> Any:
            decoded = decode_fn(
                arg,
                dtype=rust_dt,
                missing_value=missing_f,
                apply_alternative_row_scan=entry_alt,
            )
            if needs_cast:
                decoded = decoded.astype(np_dt, copy=False)
            return decoded.reshape((count,) + field_shape)

        # Fast path: single non-catalog source with uniform alt_scan decodes straight into one buffer;
        # mixed 1D/2D grids under flatten=True fall through to the grouped decode+scatter path below.
        if (
            len(self._sources) == 1
            and not self._sources[0].is_catalog_lazy
            and (
                apply_alternative_row_scan is not None
                or not flatten
                or len({len(sh) == 2 for sh in shapes}) == 1
            )
        ):
            idx = self._sources[0].index
            assert idx is not None
            entry_alt = (
                (len(shapes[0]) == 2)
                if apply_alternative_row_scan is None
                else bool(apply_alternative_row_scan)
            )
            msg_indices = [m for _, m in self._entries]
            return _decode_and_shape(idx.decode_batch, msg_indices, n, entry_alt)

        try:
            from . import _gribx_rs
        except ImportError:  # pragma: no cover
            _gribx_rs = None  # type: ignore[assignment]
        raw_decode_multi = getattr(_gribx_rs, "decode_batch_multi", None) if _gribx_rs is not None else None
        raw_grib_index_cls = getattr(_gribx_rs, "GribIndex", None) if _gribx_rs is not None else None
        decode_batch_multi = raw_decode_multi if callable(raw_decode_multi) else None
        rust_grib_index_cls: type[Any] | None = (
            raw_grib_index_cls if isinstance(raw_grib_index_cls, type) else None
        )
        can_multi = decode_batch_multi is not None and rust_grib_index_cls is not None

        resolved_targets: list[tuple[Any, int]] = []
        grouped: dict[tuple[int, bool], list[tuple[int, int]]] = {}
        idx_by_id: dict[int, Any] = {}
        alt_flags: set[bool] = set()
        all_local = can_multi

        for pos, ((src_pos, msg_idx), sh) in enumerate(zip(self._entries, shapes)):
            idx, grib_msg_idx = self._sources[src_pos].resolve_handle(msg_idx)
            idx_key = id(idx)
            idx_by_id[idx_key] = idx
            entry_alt = (
                (len(sh) == 2) if apply_alternative_row_scan is None else bool(apply_alternative_row_scan)
            )
            alt_flags.add(entry_alt)
            resolved_targets.append((idx, grib_msg_idx))
            if all_local and (rust_grib_index_cls is None or not isinstance(idx, rust_grib_index_cls)):
                all_local = False
            grouped.setdefault((idx_key, entry_alt), []).append((pos, grib_msg_idx))

        if len(grouped) == 1:
            (idx_key, entry_alt), items = next(iter(grouped.items()))
            idx = idx_by_id[idx_key]
            msg_indices = [m for _, m in items]
            return _decode_and_shape(idx.decode_batch, msg_indices, n, entry_alt)

        if all_local and len(alt_flags) == 1:
            assert decode_batch_multi is not None
            return _decode_and_shape(decode_batch_multi, resolved_targets, n, next(iter(alt_flags)))

        out = np.empty((n,) + field_shape, dtype=np_dt)
        local_groups_by_alt: dict[bool, list[tuple[Any, list[tuple[int, int]]]]] = {}
        fallback_groups: list[tuple[Any, bool, list[tuple[int, int]]]] = []

        for (idx_key, entry_alt), items in grouped.items():
            idx = idx_by_id[idx_key]
            if can_multi and rust_grib_index_cls is not None and isinstance(idx, rust_grib_index_cls):
                local_groups_by_alt.setdefault(entry_alt, []).append((idx, items))
            else:
                fallback_groups.append((idx, entry_alt, items))

        for entry_alt, local_groups in local_groups_by_alt.items():
            if len(local_groups) >= 2:
                assert decode_batch_multi is not None
                bucket_targets: list[tuple[Any, int]] = []
                out_positions: list[int] = []
                for idx, items in local_groups:
                    for pos, grib_msg_idx in items:
                        out_positions.append(pos)
                        bucket_targets.append((idx, grib_msg_idx))
                out[out_positions] = _decode_and_shape(
                    decode_batch_multi, bucket_targets, len(out_positions), entry_alt
                )
            else:
                idx, items = local_groups[0]
                fallback_groups.append((idx, entry_alt, items))

        for idx, entry_alt, items in fallback_groups:
            msg_indices = [m for _, m in items]
            out_positions = [pos for pos, _ in items]
            out[out_positions] = _decode_and_shape(idx.decode_batch, msg_indices, len(items), entry_alt)

        return out

    @property
    def values(self) -> Any:
        """Decoded stacked ``float32`` NumPy array for all fields in this list."""
        return self.to_numpy()

    def _validate_uniform_grid(self, method: str) -> tuple[Any, Any]:
        """Validate uniform grid geometry across entries and return ``(latitudes, longitudes)``."""
        import numpy as np

        md5_rows = self._eval_keys_per_entry(("md5GridSection",), default=None)
        md5_vals = [row[0] for row in md5_rows]
        if all(is_usable_grid_md5(v) for v in md5_vals) and len(set(md5_vals)) == 1:
            return self[0].latlons()

        shapes = self._resolve_entry_shapes()
        unique_shapes = set(shapes)
        if len(unique_shapes) != 1:
            raise ValueError(
                f"FieldList.{method}() requires a uniform grid across all fields; "
                f"got shapes {sorted(unique_shapes)}. Filter with .sel(...) or .group_by(...) first."
            )

        lat0, lon0 = self[0].latlons()
        seen_sigs: set[str] = set()
        if is_usable_grid_md5(md5_vals[0]):
            seen_sigs.add(str(md5_vals[0]))
        for idx, md5_val in enumerate(md5_vals[1:], start=1):
            sig = str(md5_val) if is_usable_grid_md5(md5_val) else None
            if sig is not None and sig in seen_sigs:
                continue
            lat_i, lon_i = self[idx].latlons()
            if (
                lat_i.shape != lat0.shape
                or lon_i.shape != lon0.shape
                or not np.allclose(lat_i, lat0, rtol=0.0, atol=1e-6, equal_nan=True)
                or not np.allclose(lon_i, lon0, rtol=0.0, atol=1e-6, equal_nan=True)
            ):
                raise ValueError(
                    f"FieldList.{method}() requires a uniform grid across all fields; "
                    "found heterogeneous grid coordinates. Filter with .sel(...) or .group_by(...) first."
                )
            if sig is not None:
                seen_sigs.add(sig)
        return lat0, lon0

    def latlons(self, *, flatten: bool = False) -> tuple[Any, Any]:
        """Return ``(latitudes, longitudes)`` NumPy arrays for a uniform-grid ``FieldList``."""
        import numpy as np

        if not self._entries:
            return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
        lats, lons = self._validate_uniform_grid("latlons")
        if flatten:
            return lats.ravel(), lons.ravel()
        return lats, lons

    def data(
        self,
        dtype: Any = "float64",
        *,
        missing_value: float = float("nan"),
        flatten: bool = False,
        apply_alternative_row_scan: bool | None = None,
    ) -> Any:
        """Return stacked ``[lat, lon, *values]`` NumPy array of shape ``(2 + len(self), *grid_shape)``."""
        import numpy as np

        np_dt, _, _ = _normalize_dtype("float64" if dtype is None else dtype)
        if not self._entries:
            return np.empty((0,), dtype=np_dt)
        lats, lons = self._validate_uniform_grid("data")
        if flatten:
            lats = lats.ravel()
            lons = lons.ravel()
        vals = self.to_numpy(
            dtype=np_dt,
            missing_value=missing_value,
            flatten=flatten,
            apply_alternative_row_scan=apply_alternative_row_scan,
        )
        lat_arr = np.asarray(lats, dtype=np_dt)[np.newaxis, ...]
        lon_arr = np.asarray(lons, dtype=np_dt)[np.newaxis, ...]
        return np.concatenate((lat_arr, lon_arr, vals), axis=0)

    def _is_intact_single_file(self) -> str | None:
        if len(self._sources) != 1:
            return None
        src = self._sources[0]
        if src.path is None or src.index is None or src.is_filtered:
            return None
        n_total = len(src.index)
        if len(self._entries) != n_total:
            return None
        for expected_idx, (_, msg_idx) in enumerate(self._entries):
            if msg_idx != expected_idx:
                return None
        return src.path

    def _write_raw_passthrough(
        self,
        dest_path: str,
        *,
        append: bool,
        atomic: bool,
        bundle_submessages: bool,
    ) -> None:
        if bundle_submessages and self._entries:
            raw_chunks: Iterable[bytes] = [
                bundle_grib2_messages([field.raw_message_bytes() for field in self])
            ]
        else:
            raw_chunks = (field.raw_message_bytes() for field in self)
        _write_chunks_atomic(dest_path, raw_chunks, append=append, atomic=atomic)

    def _write_converted_editions(
        self,
        dest_path: str,
        *,
        edition: int,
        packing: str | None,
        bits_per_value: int | None,
        decimal_scale_factor: int | None,
        set_keys: Mapping[str, Any] | None,
        append: bool,
        atomic: bool,
        defs_list: list[str] | None,
        bundle_submessages: bool,
    ) -> None:
        if edition not in (1, 2):
            raise ValueError(f"unsupported GRIB edition {edition!r}, expected 1 or 2")
        if edition == 1 and bundle_submessages:
            raise ValueError("bundle_submessages=True is only supported for GRIB edition 2")

        overrides = dict(set_keys or {})
        encoded_msgs: list[bytes] = []
        for field in self:
            raw = field.raw_message_bytes()
            cur_ed = int(field.metadata("edition"))
            if (
                cur_ed == edition
                and packing is None
                and bits_per_value is None
                and decimal_scale_factor is None
                and not overrides
            ):
                encoded_msgs.append(raw)
                continue

            if field._src.is_catalog_lazy:
                idx, grib_idx = field._src.materialize_one(field._msg_idx)
                meta = idx.meta_one(grib_idx)
            else:
                meta = field.metadata()
            if overrides:
                meta.update(overrides)
            vals = field.to_numpy(dtype="float64", flatten=True, apply_alternative_row_scan=False)
            if edition == 2:
                encoded_msgs.append(
                    encode_grib2_message(
                        vals,
                        meta=meta,
                        packing=packing or ("simple" if cur_ed == 1 else None),
                        bits_per_value=bits_per_value,
                        decimal_scale_factor=decimal_scale_factor,
                        template=raw if cur_ed == 2 else None,
                        definitions_path=defs_list,
                        edition=2,
                        key_overrides=overrides or None,
                    )
                )
            else:
                encoded_msgs.append(
                    encode_grib1_message(
                        vals,
                        meta=meta,
                        bits_per_value=bits_per_value,
                        decimal_scale_factor=decimal_scale_factor,
                        definitions_path=defs_list,
                        packing=packing,
                        template=raw if cur_ed == 1 else None,
                        key_overrides=overrides or None,
                    )
                )

        if bundle_submessages and encoded_msgs:
            encoded_msgs = [bundle_grib2_messages(encoded_msgs)]
        _write_chunks_atomic(dest_path, encoded_msgs, append=append, atomic=atomic)

    def to_grib(
        self,
        path: str | os.PathLike[str],
        *,
        mode: str = "wb",
        packing: str | None = None,
        bits_per_value: int | None = None,
        decimal_scale_factor: int | None = None,
        edition: int | None = None,
        set_keys: Mapping[str, Any] | None = None,
        atomic: bool = True,
        workers: int | None = None,
        definitions_path: Sequence[str | os.PathLike[str]] | None = None,
        bundle_submessages: bool = False,
    ) -> None:
        """Write selected/ordered fields to a GRIB file via Rust passthrough or repack/mutate."""
        append = _normalize_write_mode(mode)
        dest_path = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(dest_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        defs_list = defs_list_or_none(definitions_path)

        if not self._entries:
            self._write_raw_passthrough(
                dest_path,
                append=append,
                atomic=atomic,
                bundle_submessages=False,
            )
            return

        self._materialize_catalog_sources()

        if edition is not None:
            editions = self.unique_values("edition", sort=False).get("edition", [])
            if any(int(ed) != int(edition) for ed in editions):
                self._write_converted_editions(
                    dest_path,
                    edition=int(edition),
                    packing=packing,
                    bits_per_value=bits_per_value,
                    decimal_scale_factor=decimal_scale_factor,
                    set_keys=set_keys,
                    append=append,
                    atomic=atomic,
                    defs_list=defs_list,
                    bundle_submessages=bundle_submessages,
                )
                return

        needs_repack_or_mutate = (
            packing is not None
            or bits_per_value is not None
            or decimal_scale_factor is not None
            or bool(set_keys)
        )
        if not needs_repack_or_mutate:
            self._write_raw_passthrough(
                dest_path,
                append=append,
                atomic=atomic,
                bundle_submessages=bundle_submessages,
            )
            return

        if bundle_submessages:
            self._write_converted_editions(
                dest_path,
                edition=2,
                packing=packing,
                bits_per_value=bits_per_value,
                decimal_scale_factor=decimal_scale_factor,
                set_keys=set_keys,
                append=append,
                atomic=atomic,
                defs_list=defs_list,
                bundle_submessages=True,
            )
            return

        intact_path = self._is_intact_single_file()
        tmp_stage: str | None = None
        try:
            if intact_path is not None:
                input_path = intact_path
            else:
                stage_dir = parent or "."
                fd, tmp_stage = tempfile.mkstemp(prefix=".gribx_stage_", suffix=".grib2", dir=stage_dir)
                with os.fdopen(fd, "wb") as fh:
                    for field in self:
                        fh.write(field.raw_message_bytes())
                    fh.flush()
                input_path = tmp_stage

            filter_grib_files(
                [input_path],
                set_keys=dict(set_keys) if set_keys else None,
                output_template=dest_path,
                packing=packing,
                bits_per_value=bits_per_value,
                decimal_scale_factor=decimal_scale_factor,
                append=append,
                atomic=atomic,
                workers=workers,
                definitions_path=defs_list,
            )
        finally:
            if tmp_stage is not None:
                try:
                    os.unlink(tmp_stage)
                except OSError:
                    pass

    def _can_reuse_single_index(self, bk: Mapping[str, Any]) -> bool:
        if len(self._sources) != 1:
            return False
        if "pv" in set(bk.get("read_keys", ())):
            return False
        if bk.get("definitions_path") is not None or bk.get("prefer_local", False):
            return False
        src = self._sources[0]
        if src.is_catalog_lazy:
            if not self._entries:
                return False
            first_idx = src.resolve_handle(self._entries[0][1])[0]
            if any(src.resolve_handle(m)[0] is not first_idx for _, m in self._entries[1:]):
                return False
        return True

    def _build_single_source_field_index(
        self,
        bk: Mapping[str, Any],
    ) -> Any:
        from . import hypercube

        src = self._sources[0]
        if src.is_catalog_lazy:
            grib_index = src.resolve_handle(self._entries[0][1])[0]
            grib_msg_indices = [src.resolve_handle(m)[1] for _, m in self._entries]
        else:
            assert src.index is not None
            grib_index = src.index
            grib_msg_indices = [m for _, m in self._entries]

        fbk = dict(bk.get("filter_by_keys") or {})
        time_dims = tuple(bk.get("time_dims", ("time", "step")))
        extra_coords = bk.get("extra_coords", None)
        ignored = set(bk.get("ignore_keys", ()))
        index_keys = [
            k for k in hypercube.compute_index_keys(time_dims, extra_coords, fbk) if k not in ignored
        ]
        if src.path is not None:
            source_spec = hypercube._build_source_spec(
                src.path,
                read_keys=list(bk.get("read_keys", ())),
                errors=bk.get("errors", "warn"),
                prefer_local=bk.get("prefer_local", False),
                definitions_path=bk.get("definitions_path", None),
                filter_by_keys=(dict(src.filter_by_keys) if src.is_filtered and src.filter_by_keys else None),
            )
        elif hasattr(grib_index, "source_spec"):
            source_spec = grib_index.source_spec
        else:
            source_spec = hypercube._build_source_spec(
                None,
                read_keys=list(bk.get("read_keys", ())),
                errors=bk.get("errors", "warn"),
                prefer_local=bk.get("prefer_local", False),
                definitions_path=bk.get("definitions_path", None),
            )

        field_index = hypercube.GribFieldIndex.from_grib_index(
            grib_index,
            src.label,
            index_keys,
            filter_by_keys=fbk or None,
            source_spec=source_spec,
        )
        is_full_order = len(grib_msg_indices) == len(grib_index) and all(
            m == i for i, m in enumerate(grib_msg_indices)
        )
        if not is_full_order:
            allowed = set(grib_msg_indices)
            field_index.field_ids_index = [
                (hdr, kept)
                for hdr, msg_ids in field_index.field_ids_index
                if (kept := [mid for mid in msg_ids if mid in allowed])
            ]
        return field_index

    def to_xarray(self, **kwargs: Any) -> Any:
        """Convert this ``FieldList`` into an ``xarray.Dataset`` via :func:`gribx.open_dataset`."""
        if not self._entries:
            raise EOFError("No valid GRIB message found in empty FieldList")
        self._materialize_catalog_sources()
        from .xarray_plugin import (
            GribxDataStore,
            _decode_store_to_dataset,
            _merge_open_kwargs,
            apply_preferred_chunks,
            open_dataset,
        )

        advanced_chunk_keys = frozenset(
            {
                "chunked_array_type",
                "overwrite_encoded_chunks",
                "inline_array",
                "from_array_kwargs",
            }
        )
        bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
            kwargs,
            caller="to_xarray",
            extra_allowed_keys=advanced_chunk_keys,
        )
        has_advanced_chunks = any(k in forward_kwargs for k in advanced_chunk_keys)

        if self._can_reuse_single_index(bk) and not has_advanced_chunks:
            field_index = self._build_single_source_field_index(bk)
            if not field_index.field_ids_index:
                raise ValueError(f"no GRIB messages matched filter_by_keys={bk.get('filter_by_keys')!r}")
            store_bk = {k: v for k, v in bk.items() if k != "filter_by_keys"}
            store = GribxDataStore(
                self._sources[0].label,
                field_index=field_index,
                filter_by_keys=bk.get("filter_by_keys"),
                **store_bk,
            )
            ds = _decode_store_to_dataset(store, **decode_kwargs)
            chunks = forward_kwargs.get("chunks")
            if chunks is not None:
                ds = apply_preferred_chunks(ds, chunks)
            return ds

        intact_path = self._is_intact_single_file()
        source: Any = intact_path if intact_path is not None else [f.raw_message_bytes() for f in self]
        open_kwargs: dict[str, Any] = {**decode_kwargs, **forward_kwargs}
        if bk:
            open_kwargs["backend_kwargs"] = bk
        return open_dataset(source, **open_kwargs)

    def _to_datasets_single_index(
        self,
        bk: dict[str, Any],
        decode_kwargs: dict[str, Any],
        forward_kwargs: dict[str, Any],
    ) -> list[Any]:
        """Build merged ``xr.Dataset`` list reusing this single-source ``GribIndex``."""
        from .xarray_plugin import (
            _prune_preferred_chunks,
            _raw_open_datasets_from_index,
            apply_preferred_chunks,
            merge_datasets,
        )

        squeeze = bk.get("squeeze", True)
        bk["squeeze"] = False
        chunks = forward_kwargs.get("chunks")
        root_index = self._build_single_source_field_index(bk)
        base_fbk = dict(bk.get("filter_by_keys") or {})
        source_label = self._sources[0].label

        raw_datasets: list[Any] = []
        for param_id, param_index in sorted(root_index.partition_by("paramId"), key=lambda item: item[0]):
            param_bk = bk.copy()
            param_fbk = dict(base_fbk)
            param_fbk["paramId"] = param_id
            param_bk["filter_by_keys"] = param_fbk
            raw_datasets.extend(
                _raw_open_datasets_from_index(param_index, source_label, param_bk, decode_kwargs)
            )

        type_of_level_datasets: dict[str, list[Any]] = {}
        for ds in raw_datasets:
            seen_types: set[str] = set()
            for _, da in ds.data_vars.items():
                type_of_level = da.attrs.get("GRIB_typeOfLevel", "undef")
                if type_of_level not in seen_types:
                    seen_types.add(type_of_level)
                    type_of_level_datasets.setdefault(type_of_level, []).append(ds)

        merged: list[Any] = []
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

    def to_datasets(self, **kwargs: Any) -> list[Any]:
        """Convert a possibly heterogeneous ``FieldList`` into ``list[xr.Dataset]`` via :func:`gribx.open_datasets`."""
        if not self._entries:
            return []
        self._materialize_catalog_sources()
        from .xarray_plugin import _merge_open_kwargs, open_datasets

        bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
            kwargs,
            caller="to_datasets",
        )

        if self._can_reuse_single_index(bk):
            return self._to_datasets_single_index(bk, decode_kwargs, forward_kwargs)

        intact_path = self._is_intact_single_file()
        source: Any = intact_path if intact_path is not None else [f.raw_message_bytes() for f in self]
        open_kwargs: dict[str, Any] = {**decode_kwargs, **forward_kwargs}
        if bk:
            open_kwargs["backend_kwargs"] = bk
        return open_datasets(source, **open_kwargs)

    def to_datatree(
        self,
        *,
        group: str | None = None,
        filter_by_keys: Mapping[str, Any] | None = None,
        backend_kwargs: Mapping[str, Any] | None = None,
        cf_grid_mapping: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Convert this ``FieldList`` into an ``xarray.DataTree`` via :func:`gribx.open_datatree`."""
        from .xarray_plugin import (
            _build_datatree_groups_dict,
            _datatree_from_groups_dict,
            _merge_open_kwargs,
            open_datatree,
        )

        if not self._entries:
            return _datatree_from_groups_dict(_build_datatree_groups_dict([], group=group))

        self._materialize_catalog_sources()
        merged_kwargs = dict(kwargs)
        if filter_by_keys is not None:
            existing_fbk = merged_kwargs.get("filter_by_keys")
            combined_fbk = dict(existing_fbk) if isinstance(existing_fbk, Mapping) else {}
            combined_fbk.update(filter_by_keys)
            merged_kwargs["filter_by_keys"] = combined_fbk

        bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
            merged_kwargs,
            backend_kwargs=backend_kwargs,
            cf_grid_mapping=cf_grid_mapping,
            caller="to_datatree",
        )

        if self._can_reuse_single_index(bk):
            datasets = self._to_datasets_single_index(bk, decode_kwargs, forward_kwargs)
            return _datatree_from_groups_dict(_build_datatree_groups_dict(datasets, group=group))

        intact_path = self._is_intact_single_file()
        source: Any = intact_path if intact_path is not None else [f.raw_message_bytes() for f in self]
        open_kwargs: dict[str, Any] = {**decode_kwargs, **forward_kwargs}
        if bk:
            open_kwargs["backend_kwargs"] = bk
        return open_datatree(source, group=group, **open_kwargs)

    def to_pandas(
        self,
        latitude: float | None = None,
        longitude: float | None = None,
        *,
        columns: str | Sequence[str] | None = None,
        include_datetime: bool = True,
        dtype: Any = "float64",
        missing_value: float = float("nan"),
        **kwargs: Any,
    ) -> Any:
        """Convert this ``FieldList`` (full grid or single nearest point) into a ``pandas.DataFrame``."""
        from ._pandas_export import fieldlist_to_pandas

        return fieldlist_to_pandas(
            self,
            latitude=latitude,
            longitude=longitude,
            columns=columns,
            include_datetime=include_datetime,
            dtype=dtype,
            missing_value=missing_value,
            **kwargs,
        )

    def _repr_summary(
        self,
    ) -> tuple[
        list[str],
        list[tuple[str, str]],
        tuple[str, tuple[str, ...], list[tuple[Any, ...]], int] | None,
    ]:
        from ._repr import MAX_PREVIEW_ROWS, format_range_or_list, format_value_list

        n_fields = len(self._entries)
        n_sources = len(self._sources)
        badges = [f"{n_fields} fields", f"{n_sources} sources"]
        if n_fields == 0:
            return badges, [], None

        uniq = self.unique_values(*_DEFAULT_LS_KEYS, sort=True)
        editions = uniq.get("edition", [])
        if editions:
            badges.append("GRIB" + "/".join(str(e) for e in editions))

        fields: list[tuple[str, str]] = []
        if uniq.get("shortName"):
            fields.append(("shortName", format_value_list(uniq["shortName"])))
        if uniq.get("typeOfLevel"):
            fields.append(("typeOfLevel", format_value_list(uniq["typeOfLevel"])))
        if uniq.get("level"):
            fields.append(("level", format_range_or_list(uniq["level"])))
        if uniq.get("dataDate"):
            fields.append(("dataDate", format_range_or_list(uniq["dataDate"])))
        if uniq.get("endStep"):
            fields.append(("endStep", format_range_or_list(uniq["endStep"])))
        if uniq.get("gridType"):
            fields.append(("gridType", format_value_list(uniq["gridType"])))

        preview_n = min(n_fields, MAX_PREVIEW_ROWS)
        preview_rows: list[tuple[Any, ...]] = []
        for idx in range(preview_n):
            meta = self[idx]._raw_meta()
            preview_rows.append(
                (
                    idx,
                    meta.get("shortName", "?"),
                    meta.get("typeOfLevel", "?"),
                    meta.get("level", "?"),
                    meta.get("dataDate", "?"),
                    meta.get("endStep", "?"),
                    meta.get("gridType", "?"),
                )
            )
        table = (
            f"Fields (showing {preview_n} of {n_fields})",
            ("#", "shortName", "typeOfLevel", "level", "dataDate", "endStep", "gridType"),
            preview_rows,
            n_fields,
        )
        return badges, fields, table

    def __repr__(self) -> str:
        from ._repr import render_text_card

        badges, fields, table = self._repr_summary()
        return render_text_card(
            "gribx.FieldList",
            badges=badges,
            fields=fields,
            table=table,
            empty_note="(empty FieldList)" if not self._entries else None,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        badges, fields, table = self._repr_summary()
        return render_html_card(
            "gribx.FieldList",
            badges=[(b, False) for b in badges],
            fields=fields,
            table=table,
            empty_note="(empty FieldList)" if not self._entries else None,
        )


def concat_fieldlists(*fieldlists: FieldList | Field | Iterable[FieldList | Field]) -> FieldList:
    """Concatenate multiple ``FieldList`` (or ``Field``) objects lazily without decoding payloads."""
    items: list[FieldList | Field]
    if len(fieldlists) == 1 and not isinstance(fieldlists[0], (FieldList, Field)):
        items = list(fieldlists[0])
    else:
        items = list(fieldlists)  # type: ignore[arg-type]

    if not items:
        return FieldList()

    sources: list[_SourceRef] = []
    src_map: dict[int, int] = {}
    entries: list[tuple[int, int]] = []

    for item in items:
        if isinstance(item, FieldList):
            local_remap: dict[int, int] = {}
            for i, src in enumerate(item._sources):
                key = id(src)
                pos = src_map.get(key)
                if pos is None:
                    pos = len(sources)
                    src_map[key] = pos
                    sources.append(src)
                local_remap[i] = pos
            for src_pos, msg_idx in item._entries:
                entries.append((local_remap[src_pos], msg_idx))
        elif isinstance(item, Field):
            key = id(item._src)
            pos = src_map.get(key)
            if pos is None:
                pos = len(sources)
                src_map[key] = pos
                sources.append(item._src)
            entries.append((pos, item._msg_idx))
        else:
            raise TypeError(f"concat_fieldlists expected FieldList or Field, got {type(item).__name__}")

    return FieldList._from_parts(sources, entries)


def open_fieldlist(
    source: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    read_keys: Iterable[str] = (),
    errors: str = "warn",
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    storage_options: Mapping[str, Any] | None = None,
    index_url: str | Sequence[str | None] | None = None,
    header_probe: bool | None = None,
) -> FieldList:
    """Open a file, glob, remote URL, stream, bytes/chunks, or ``GribIndex`` as a lazy ``FieldList``."""
    _ = cache_index
    defs_list = defs_list_or_none(definitions_path)
    read_pv = "pv" in set(read_keys)
    skip_corrupted = errors != "raise"
    fbk = dict(filter_by_keys) if filter_by_keys else None

    if isinstance(source, FieldList):
        return source.sel(fbk) if fbk else FieldList._from_parts(source._sources, source._entries)
    if isinstance(source, Field):
        fl = FieldList((source,))
        return fl.sel(fbk) if fbk else fl
    if _is_grib_index_like(source):
        return FieldList.from_grib_index(source, filter_by_keys=fbk)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return FieldList.from_bytes(
            source,
            filter_by_keys=fbk,
            read_keys=read_keys,
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=defs_list,
        )
    if isinstance(source, io.BytesIO):
        if source.closed:
            raise ValueError("I/O operation on closed file.")
        raw = source.getvalue() if source.tell() == 0 else source.read()
        idx = GribIndex.from_bytes(
            raw,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
        _check_corrupted(idx, "<BytesIO>", errors)
        fl = FieldList._from_source_refs((_SourceRef(idx, "<BytesIO>", is_bytes_backed=True),))
        return fl.sel(fbk) if fbk else fl
    if classify_grib_source(source) in REMOTE_SOURCE_KINDS:
        from . import remote as _remote

        single_index_url = resolve_per_source_index_urls((source,), index_url)[0]
        label = source_display_label(source)
        remote_idx = _remote.open_remote_grib_index(
            source,
            storage_options=storage_options,
            index_url=single_index_url,
            header_probe=header_probe,
            filter_by_keys=fbk,
            prefer_local=prefer_local,
            definitions_path=defs_list,
        )
        try:
            _check_corrupted(remote_idx, label, errors, allow_empty=bool(fbk))  # type: ignore[arg-type]
            ref = _SourceRef(
                remote_idx,
                label,
                path=None,
                is_bytes_backed=False,
                is_filtered=bool(fbk),
                filter_by_keys=fbk,
            )
            fl = FieldList._from_source_refs((ref,), owned_sources=(ref,))
            if fbk:
                selected = fl.sel(fbk)
                fl._owned_sources = ()
                if not selected:
                    remote_idx.close()
                else:
                    selected._owned_sources = (ref,)
                return selected
            return fl
        except BaseException:
            remote_idx.close()
            raise
    read_fn = getattr(source, "read", None)
    if callable(read_fn):
        raw = read_fn()
        if isinstance(raw, (bytearray, memoryview)):
            raw = bytes(raw)
        if not isinstance(raw, bytes):
            raise TypeError(f"stream read() must return bytes, got {type(raw).__name__}")
        name = getattr(source, "name", None)
        label = str(name) if isinstance(name, (str, os.PathLike)) else "<file-like>"
        idx = GribIndex.from_bytes(
            raw,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
        _check_corrupted(idx, label, errors)
        fl = FieldList._from_source_refs((_SourceRef(idx, label, is_bytes_backed=True),))
        return fl.sel(fbk) if fbk else fl
    if isinstance(source, (str, os.PathLike)):
        return FieldList.from_files(
            source,
            filter_by_keys=fbk,
            read_keys=read_keys,
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            cache_index=cache_index,
        )
    if isinstance(source, Iterable) and not isinstance(source, Mapping):
        items = list(source)
        if not items:
            return FieldList()
        if all(isinstance(x, (bytes, bytearray, memoryview)) for x in items):
            return FieldList.from_bytes(
                items,
                filter_by_keys=fbk,
                read_keys=read_keys,
                errors=errors,
                prefer_local=prefer_local,
                definitions_path=defs_list,
            )
        if all(isinstance(x, (str, os.PathLike)) and not is_remote_url(x) for x in items):
            return FieldList.from_files(
                items,
                filter_by_keys=fbk,
                read_keys=read_keys,
                errors=errors,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                cache_index=cache_index,
            )
        per_item_index_urls = resolve_per_source_index_urls(items, index_url)
        parts: list[FieldList] = []
        try:
            for item, item_index_url in zip(items, per_item_index_urls):
                parts.append(
                    open_fieldlist(
                        item,
                        filter_by_keys=fbk,
                        read_keys=read_keys,
                        errors=errors,
                        prefer_local=prefer_local,
                        definitions_path=defs_list,
                        cache_index=cache_index,
                        storage_options=storage_options,
                        index_url=item_index_url,
                        header_probe=header_probe,
                    )
                )
            combined = concat_fieldlists(parts)
            referenced_sources = {id(s) for s in combined._sources}
            owned: list[_SourceRef] = []
            seen_owned: set[int] = set()
            for part in parts:
                for src in part._owned_sources:
                    sid = id(src)
                    if sid not in referenced_sources:
                        src.close()
                    elif sid not in seen_owned:
                        seen_owned.add(sid)
                        owned.append(src)
                part._owned_sources = ()
            combined._owned_sources = tuple(owned)
            return combined
        except BaseException:
            for part in parts:
                part.close()
            raise

    raise TypeError(f"unsupported GRIB source type for open_fieldlist: {type(source).__name__}")


__all__ = [
    "Field",
    "FieldList",
    "concat_fieldlists",
    "open_fieldlist",
]
