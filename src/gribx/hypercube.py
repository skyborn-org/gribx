"""Pure-Python CF-compatible hypercube builder and batched OnDiskArray for gribx."""

from __future__ import annotations

import datetime
import io
import itertools
import json
import logging
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any

import numpy as np

from . import (
    GribIndex,
    PrecisionLimitError,
    UnsupportedPackingError,
    __version__,
)
from ._defs import defs_list_or_none
from ._source import (
    REMOTE_SOURCE_KINDS as REMOTE_SOURCE_KINDS,
    classify_grib_source as classify_grib_source,
    fieldlist_or_field_types as fieldlist_or_field_types,
    is_byte_range_source as is_byte_range_source,
    is_fieldlist_or_field as is_fieldlist_or_field,
    is_fsspec_open_file as is_fsspec_open_file,
    is_http_url as is_http_url,
    is_remote_source as is_remote_source,
    is_remote_url as is_remote_url,
    is_seekable_stream as is_seekable_stream,
    is_usable_grid_md5 as is_usable_grid_md5,
    normalize_usable_grid_md5 as normalize_usable_grid_md5,
    source_display_label as source_display_label,
)
from .filter import _MARS_DATE_KEYS, _MARS_NUMERIC_KEYS, _compile_mars_matcher

LOG = logging.getLogger(__name__)

DEFAULT_EPOCH = datetime.datetime(1970, 1, 1)
DEFAULT_VALUES_DTYPE = np.dtype("float32")
MISSING_VALUE_INDICATOR = float(np.finfo(np.float32).max)
VALID_MISSING_VALUE_ATTRS: tuple[str, ...] = ("cfgrib", "nan", "grib")
VALID_GRIB_ERRORS: tuple[str, ...] = ("warn", "ignore", "raise")
_DATE_TIME_CACHE: dict[tuple[int, int], int] = {}
_GET0 = itemgetter(0)
_COL_GETTERS: dict[int, Any] = {}


def _validate_missing_value_attr(missing_value_attr: str) -> str:
    if missing_value_attr not in VALID_MISSING_VALUE_ATTRS:
        raise ValueError(
            f"unsupported missing_value_attr {missing_value_attr!r}, expected one of {VALID_MISSING_VALUE_ATTRS!r}"
        )
    return missing_value_attr


def _resolve_grib_errors(grib_errors: str | None, errors: str = "warn") -> str:
    policy = errors if grib_errors is None else grib_errors
    if policy not in VALID_GRIB_ERRORS:
        raise ValueError(f"unsupported grib_errors {policy!r}, expected one of {VALID_GRIB_ERRORS!r}")
    return policy


def _handle_skipped_offsets(
    idx: GribIndex,
    *,
    source_label: str,
    grib_errors: str,
    log: logging.Logger | None = None,
) -> None:
    skipped = idx.skipped_offsets
    if not skipped:
        return
    if grib_errors == "raise":
        raise ValueError(f"corrupted GRIB message(s) at byte offsets {skipped} in {source_label!r}")
    if grib_errors == "warn":
        resolved_log = LOG if log is None else log
        for off in skipped:
            resolved_log.warning("skipping corrupted GRIB message at offset %d in %r", off, source_label)


def _is_auto_values_dtype(values_dtype: Any) -> bool:
    return isinstance(values_dtype, str) and values_dtype.strip().lower() == "auto"


def resolve_values_dtype(
    values_dtype: Any,
    index: GribFieldIndex | None = None,
) -> np.dtype[Any]:
    """Resolve ``values_dtype`` (``float32``, ``float64``, or ``'auto'``) for ``index``."""
    if _is_auto_values_dtype(values_dtype):
        if index is not None:
            msg_ids = [mid for _, mids in index.iter_index() for mid in mids]
            if msg_ids:
                probe_fn = getattr(index.grib_index, "needs_float64", None)
                if callable(probe_fn):
                    if probe_fn(msg_ids):
                        return np.dtype("float64")
                    return DEFAULT_VALUES_DTYPE
                for mid in msg_ids:
                    meta = index.meta_for(mid)
                    bpv = int(meta.get("bitsPerValue") or 0)
                    prec = int(meta.get("precision") or meta.get("unpackedSubsetPrecision") or 0)
                    packing = meta.get("packingType")
                    if bpv > 24 or (
                        packing
                        in (
                            "grid_ieee",
                            "spectral_ieee",
                            "spectral_complex",
                            "bifourier_complex",
                        )
                        and prec >= 2
                    ):
                        return np.dtype("float64")
        return DEFAULT_VALUES_DTYPE
    np_dtype = np.dtype(values_dtype)
    if np_dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError(f"unsupported values_dtype {values_dtype!r}, expected float32, float64, or 'auto'")
    return np_dtype


def _unknown_param_identity(meta: Mapping[str, Any], param_id: Any) -> tuple[tuple[Any, ...], str]:
    disc = meta.get("discipline")
    cat = meta.get("parameterCategory")
    num = meta.get("parameterNumber")
    if disc is not None and cat is not None and num is not None:
        d, c, n = int(disc), int(cat), int(num)
        return ("g2", d, c, n), f"unknown_d{d}_c{c}_n{n}"
    iop = meta.get("indicatorOfParameter")
    if iop is not None:
        t2_raw = meta.get("table2Version")
        t2 = int(t2_raw) if t2_raw is not None else 0
        p = int(iop)
        return ("g1", t2, p), f"unknown_t{t2}_p{p}"
    pid_key: int | str = int(param_id) if isinstance(param_id, (int, np.integer)) else str(param_id)
    return ("pid", pid_key), f"unknown_p{pid_key}"


def _partition_variable_groups(
    index: GribFieldIndex,
    *,
    disambiguate_unknown: bool = False,
) -> list[tuple[Any, GribFieldIndex, str | None]]:
    """Partition ``index`` by ``paramId``, optionally splitting colliding unmapped parameters."""
    raw_groups = index.partition_by("paramId")
    if not disambiguate_unknown:
        return [(param_id, var_index, None) for param_id, var_index in raw_groups]

    out: list[tuple[Any, GribFieldIndex, str | None]] = []
    for param_id, var_index in raw_groups:
        first = var_index.first()
        short = first.get("shortName")
        cf_var = first.get("cfVarName")
        needs_split = (
            param_id == 0 or short in ("unknown", "undef", None) or cf_var in ("unknown", "undef", None)
        )
        if not needs_split:
            out.append((param_id, var_index, None))
            continue

        grouped_rows: dict[tuple[Any, ...], tuple[str, dict[tuple[Any, ...], list[int]]]] = {}
        for row_key, msg_ids in var_index.field_ids_index:
            for mid in msg_ids:
                ident, fallback_name = _unknown_param_identity(var_index.meta_for(mid), param_id)
                entry = grouped_rows.get(ident)
                if entry is None:
                    grouped_rows[ident] = (fallback_name, {row_key: [mid]})
                else:
                    entry[1].setdefault(row_key, []).append(mid)

        if len(grouped_rows) <= 1:
            only_name = next(iter(grouped_rows.values()))[0] if grouped_rows else None
            out.append((param_id, var_index, only_name))
            continue

        for _, (fallback_name, row_dict) in grouped_rows.items():
            sub = GribFieldIndex(
                grib_index=var_index.grib_index,
                metas=var_index.metas,
                source_path=var_index.source_path,
                index_keys=var_index.index_keys,
                field_ids_index=list(row_dict.items()),
                filter_by_keys=dict(var_index.filter_by_keys),
                source_spec=var_index._source_spec,
                _key_to_col=var_index._key_to_col,
            )
            out.append((param_id, sub, fallback_name))
    return out


def _col_getter(col: int) -> Any:
    getter = _COL_GETTERS.get(col)
    if getter is None:
        getter = itemgetter(col)
        _COL_GETTERS[col] = getter
    return getter


# Taken from ecCodes stepUnits.table (seconds per step unit)
GRIB_STEP_UNITS_TO_SECONDS: list[int | None] = [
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
]

_STEP_SUFFIX_TO_SECONDS: dict[str, int] = {
    "s": 1,
    "m": 60,
    "h": 3600,
    "D": 86400,
    "d": 86400,
}

GLOBAL_ATTRIBUTES_KEYS = ["edition", "centre", "centreDescription", "subCentre"]

DATA_ATTRIBUTES_KEYS = [
    "paramId",
    "dataType",
    "numberOfPoints",
    "typeOfLevel",
    "stepUnits",
    "stepType",
    "gridType",
    "uvRelativeToGrid",
]

EXTRA_DATA_ATTRIBUTES_KEYS = [
    "shortName",
    "units",
    "name",
    "cfName",
    "cfVarName",
    "missingValue",
    "totalNumber",
    "numberOfDirections",
    "numberOfFrequencies",
    "NV",
    "gridDefinitionDescription",
    "localDefinitionNumber",
    "marsClass",
    "marsType",
    "marsStream",
    "experimentVersionNumber",
    "marsDomain",
]

GRID_TYPE_MAP: dict[str, list[str]] = {
    "regular_ll": [
        "Nx",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "Ny",
        "jDirectionIncrementInDegrees",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
    ],
    "rotated_ll": [
        "Nx",
        "Ny",
        "angleOfRotationInDegrees",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jDirectionIncrementInDegrees",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "longitudeOfSouthernPoleInDegrees",
    ],
    "reduced_ll": [
        "Ny",
        "jDirectionIncrementInDegrees",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
    ],
    "regular_gg": [
        "N",
        "Ni",
        "Nj",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jScansPositively",
        "jPointsAreConsecutive",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
    ],
    "rotated_gg": [
        "Nx",
        "Ny",
        "angleOfRotationInDegrees",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "N",
    ],
    "lambert": [
        "LaDInDegrees",
        "LoVInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "DyInMetres",
        "DxInMetres",
        "Latin2InDegrees",
        "Latin1InDegrees",
        "Ny",
        "Nx",
    ],
    "reduced_gg": ["N", "pl"],
    "stretched_ll": [
        "Nx",
        "Ny",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jDirectionIncrementInDegrees",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "stretched_rotated_ll": [
        "Nx",
        "Ny",
        "angleOfRotationInDegrees",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jDirectionIncrementInDegrees",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "stretched_gg": [
        "Nx",
        "Ny",
        "N",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "stretched_rotated_gg": [
        "Nx",
        "Ny",
        "N",
        "angleOfRotationInDegrees",
        "iDirectionIncrementInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "reduced_rotated_gg": [
        "N",
        "pl",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
    ],
    "reduced_stretched_gg": [
        "N",
        "pl",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "reduced_stretched_rotated_gg": [
        "N",
        "pl",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "lambert_azimuthal_equal_area": [
        "Nx",
        "Ny",
        "standardParallelInDegrees",
        "centralLongitudeInDegrees",
        "DxInMetres",
        "DyInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "albers": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "LoVInDegrees",
        "Latin1InDegrees",
        "Latin2InDegrees",
        "DxInMetres",
        "DyInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "space_view": [
        "Nx",
        "Ny",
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
        "dx",
        "dy",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "transverse_mercator": [
        "Ni",
        "Nj",
        "latitudeOfReferencePointInDegrees",
        "longitudeOfReferencePointInDegrees",
        "scaleFactorAtReferencePoint",
        "XRInMetres",
        "YRInMetres",
        "DiInMetres",
        "DjInMetres",
        "X1InGridLengths",
        "Y1InGridLengths",
        "X2InGridLengths",
        "Y2InGridLengths",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "mercator": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "DiInMetres",
        "DjInMetres",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "orientationOfTheGridInDegrees",
    ],
    "polar_stereographic": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "orientationOfTheGridInDegrees",
        "DxInMetres",
        "DyInMetres",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "projectionCentreFlag",
    ],
    "varres_ll": [
        "Nx",
        "Ny",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "varres_rotated_ll": [
        "Nx",
        "Ny",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "mercator_lam": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "DiInMetres",
        "DjInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "orientationOfTheGridInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "polar_stereographic_lam": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "orientationOfTheGridInDegrees",
        "DxInMetres",
        "DyInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "projectionCentreFlag",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "lambert_lam": [
        "Nx",
        "Ny",
        "LaDInDegrees",
        "LoVInDegrees",
        "Latin1InDegrees",
        "Latin2InDegrees",
        "DxInMetres",
        "DyInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "unstructured_grid": [
        "numberOfPoints",
        "uuidOfHGrid",
        "numberOfGridUsed",
        "numberOfGridInReference",
    ],
    "triangular_grid": [
        "numberOfPoints",
        "n2",
        "n3",
        "Ni",
        "nd",
        "latitudeOfThePolePointInDegrees",
        "longitudeOfThePolePointInDegrees",
        "longitudeOfFirstDiamondCentreLineInDegrees",
        "gridPointPosition",
        "numberingOrderOfDiamonds",
        "scanningModeForOneDiamond",
        "totalNumberOfGridPoints",
    ],
    "equatorial_azimuthal_equidistant": [
        "Nx",
        "Ny",
        "DxInMetres",
        "DyInMetres",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "azimuth_range": [
        "Nb",
        "Nr",
        "latitudeOfCentrePointInDegrees",
        "longitudeOfCentrePointInDegrees",
        "Dx",
        "Dstart",
        "iScansNegatively",
        "jPointsAreConsecutive",
        "jScansPositively",
    ],
    "irregular_latlon": ["numberOfPoints"],
    "cross_section": [
        "numberOfHorizontalPoints",
        "numberOfVerticalPoints",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "typeOfHorizontalLine",
        "meaningOfVerticalCoordinate",
        "verticalCoordinate",
        "NC",
    ],
    "Hovmoller": [
        "numberOfHorizontalPoints",
        "numberOfTimeSteps",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "typeOfHorizontalLine",
        "unitOfOffsetFromReferenceTime",
        "offsetFromReferenceOfFirstTime",
        "typeOfTimeIncrement",
        "unitOfTimeIncrement",
        "timeIncrement",
    ],
    "hovmoller": [
        "numberOfHorizontalPoints",
        "numberOfTimeSteps",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
        "typeOfHorizontalLine",
        "unitOfOffsetFromReferenceTime",
        "offsetFromReferenceOfFirstTime",
        "typeOfTimeIncrement",
        "unitOfTimeIncrement",
        "timeIncrement",
    ],
    "time_section": ["numberOfTimeSteps", "numberOfVerticalPoints", "NC"],
    "sh": ["M", "K", "J"],
    "rotated_sh": [
        "M",
        "K",
        "J",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
    ],
    "stretched_sh": [
        "M",
        "K",
        "J",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "stretched_rotated_sh": [
        "M",
        "K",
        "J",
        "angleOfRotationInDegrees",
        "latitudeOfSouthernPoleInDegrees",
        "longitudeOfSouthernPoleInDegrees",
        "stretchingFactor",
        "latitudeOfStretchingPoleInDegrees",
        "longitudeOfStretchingPoleInDegrees",
    ],
    "mercator_bf": [
        "biFourierResolutionParameterN",
        "biFourierResolutionParameterM",
        "biFourierTruncationType",
        "LxInMetres",
        "LuxInMetres",
        "LcxInMetres",
        "LyInMetres",
        "LuyInMetres",
        "LcyInMetres",
    ],
    "polar_stereographic_bf": [
        "biFourierResolutionParameterN",
        "biFourierResolutionParameterM",
        "biFourierTruncationType",
        "LxInMetres",
        "LuxInMetres",
        "LcxInMetres",
        "LyInMetres",
        "LuyInMetres",
        "LcyInMetres",
    ],
    "lambert_bf": [
        "biFourierResolutionParameterN",
        "biFourierResolutionParameterM",
        "biFourierTruncationType",
        "LxInMetres",
        "LuxInMetres",
        "LcxInMetres",
        "LyInMetres",
        "LuyInMetres",
        "LcyInMetres",
    ],
    "healpix": ["Nside", "orderingConvention", "gridPointPosition"],
    "UTM": ["Nx", "Ny", "DxInMetres", "DyInMetres"],
    "simple_polyconic": ["Nx", "Ny", "DxInMetres", "DyInMetres"],
    "miller": ["Nx", "Ny", "DxInMetres", "DyInMetres"],
    "ncep_32769": [
        "Nx",
        "Ny",
        "centreLatitudeInDegrees",
        "centreLongitudeInDegrees",
        "Di",
        "Dj",
        "iScansNegatively",
        "jScansPositively",
        "jPointsAreConsecutive",
        "latitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
    ],
}

ENSEMBLE_KEYS = ["number"]
VERTICAL_KEYS = ["level:float"]
DATA_TIME_KEYS = ["dataDate", "dataTime", "endStep"]
ALL_REF_TIME_KEYS = [
    "time",
    "step",
    "valid_time",
    "verifying_time",
    "forecastMonth",
    "indexing_time",
    "valid_month",
]
SPECTRA_KEYS = ["directionNumber", "frequencyNumber"]

ALL_HEADER_DIMS = ENSEMBLE_KEYS + VERTICAL_KEYS + SPECTRA_KEYS
HASH_KEYS = ["md5GridSection"]

INDEX_KEYS = sorted(
    GLOBAL_ATTRIBUTES_KEYS + DATA_ATTRIBUTES_KEYS + DATA_TIME_KEYS + ALL_HEADER_DIMS + HASH_KEYS
)

COORD_ATTRS: dict[str, dict[str, Any]] = {
    # geography
    "latitude": {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
    "longitude": {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
    # vertical
    "depthBelowLand": {
        "units": "m",
        "positive": "down",
        "long_name": "soil depth",
        "standard_name": "depth",
    },
    "depthBelowLandLayer": {
        "units": "m",
        "positive": "down",
        "long_name": "soil depth",
        "standard_name": "depth",
    },
    "depthBelowSea": {
        "units": "m",
        "positive": "down",
        "long_name": "depth below sea level",
        "standard_name": "depth",
    },
    "depthBelowSeaLayer": {
        "units": "m",
        "positive": "down",
        "long_name": "depth below sea level",
        "standard_name": "depth",
    },
    "hybrid": {
        "units": "1",
        "positive": "down",
        "long_name": "hybrid level",
        "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
    },
    "hybridLayer": {
        "units": "1",
        "positive": "down",
        "long_name": "hybrid level",
        "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
    },
    "hybridHeight": {
        "units": "1",
        "positive": "up",
        "long_name": "hybrid height level",
        "standard_name": "atmosphere_hybrid_height_coordinate",
    },
    "generalVertical": {
        "units": "1",
        "positive": "down",
        "long_name": "generalized vertical height coordinate",
    },
    "generalVerticalLayer": {
        "units": "1",
        "positive": "down",
        "long_name": "generalized vertical height coordinate layer",
    },
    "heightAboveGround": {
        "units": "m",
        "positive": "up",
        "long_name": "height above the surface",
        "standard_name": "height",
    },
    "heightAboveGroundLayer": {
        "units": "m",
        "positive": "up",
        "long_name": "height above the surface",
        "standard_name": "height",
    },
    "heightAboveSea": {
        "units": "m",
        "positive": "up",
        "long_name": "height above mean sea level",
        "standard_name": "altitude",
    },
    "heightAboveSeaLayer": {
        "units": "m",
        "positive": "up",
        "long_name": "height above mean sea level",
        "standard_name": "altitude",
    },
    "isobaricInhPa": {
        "units": "hPa",
        "positive": "down",
        "stored_direction": "decreasing",
        "standard_name": "air_pressure",
        "long_name": "pressure",
    },
    "isobaricInPa": {
        "units": "Pa",
        "positive": "down",
        "stored_direction": "decreasing",
        "standard_name": "air_pressure",
        "long_name": "pressure",
    },
    "isobaricLayer": {
        "units": "Pa",
        "positive": "down",
        "standard_name": "air_pressure",
        "long_name": "pressure",
    },
    "oceanModel": {
        "units": "1",
        "positive": "down",
        "long_name": "ocean model level",
    },
    "oceanModelLayer": {
        "units": "1",
        "positive": "down",
        "long_name": "ocean model level",
    },
    "sigma": {
        "units": "1",
        "positive": "down",
        "long_name": "sigma level",
        "standard_name": "atmosphere_sigma_coordinate",
    },
    "sigmaLayer": {
        "units": "1",
        "positive": "down",
        "long_name": "sigma level",
        "standard_name": "atmosphere_sigma_coordinate",
    },
    "theta": {
        "units": "K",
        "positive": "up",
        "long_name": "potential temperature",
        "standard_name": "air_potential_temperature",
    },
    "thetaLayer": {
        "units": "K",
        "positive": "up",
        "long_name": "potential temperature",
        "standard_name": "air_potential_temperature",
    },
    "cloudBase": {
        "units": "1",
        "long_name": "cloud base level",
    },
    "cloudTop": {
        "units": "1",
        "long_name": "level of cloud tops",
    },
    "maxWind": {
        "units": "1",
        "long_name": "maximum wind level",
    },
    # ensemble
    "number": {
        "units": "1",
        "standard_name": "realization",
        "long_name": "ensemble member numerical id",
    },
    # time
    "step": {
        "units": "hours",
        "standard_name": "forecast_period",
        "long_name": "time since forecast_reference_time",
        "dtype": "timedelta64[ns]",
    },
    "time": {
        "units": "seconds since 1970-01-01T00:00:00",
        "calendar": "proleptic_gregorian",
        "standard_name": "forecast_reference_time",
        "long_name": "initial time of forecast",
    },
    "indexing_time": {
        "units": "seconds since 1970-01-01T00:00:00",
        "calendar": "proleptic_gregorian",
        "standard_name": "forecast_reference_time",
        "long_name": "nominal initial time of forecast",
    },
    "valid_time": {
        "units": "seconds since 1970-01-01T00:00:00",
        "calendar": "proleptic_gregorian",
        "standard_name": "time",
        "long_name": "time",
    },
    "valid_month": {
        "units": "seconds since 1970-01-01T00:00:00",
        "calendar": "proleptic_gregorian",
        "standard_name": "time",
        "long_name": "time",
    },
    "verifying_time": {
        "units": "seconds since 1970-01-01T00:00:00",
        "calendar": "proleptic_gregorian",
        "standard_name": "time",
        "long_name": "time",
    },
    "forecastMonth": {"units": "1", "long_name": "months since forecast_reference_time"},
    # radar / polar / section
    "azimuth": {
        "units": "degrees",
        "standard_name": "sensor_azimuth_angle",
        "long_name": "azimuth angle",
    },
    "range": {"units": "m", "long_name": "range along radial"},
    "radial": {"units": "1", "long_name": "radial index"},
    "bin": {"units": "1", "long_name": "range bin index"},
    "vertical": {"units": "1", "long_name": "vertical section index"},
    "horizontal": {"units": "1", "long_name": "horizontal section index"},
    "time_step": {"units": "1", "long_name": "time section index"},
}

GEOCACHE: dict[
    tuple[str, tuple[str, ...], int],
    tuple[tuple[str, ...], tuple[int, ...], dict[str, Variable]],
] = {}


class DatasetBuildError(ValueError):
    """Error raised when a GRIB file cannot be represented as a single hypercube."""

    def __str__(self) -> str:
        return str(self.args[0])


def from_grib_date_time(
    message: Mapping[str, Any],
    date_key: str = "dataDate",
    time_key: str = "dataTime",
    epoch: datetime.datetime = DEFAULT_EPOCH,
) -> int:
    """Return seconds since ``epoch`` from GRIB date/time metadata keys."""
    date = int(message[date_key])
    time = int(message[time_key])
    if epoch is DEFAULT_EPOCH:
        cache_key = (date, time)
        cached = _DATE_TIME_CACHE.get(cache_key)
        if cached is not None:
            return cached
        hour = time // 100
        minute = time % 100
        year = date // 10000
        month = date // 100 % 100
        day = date % 100
        result = int((datetime.datetime(year, month, day, hour, minute) - DEFAULT_EPOCH).total_seconds())
        if len(_DATE_TIME_CACHE) >= 4096:
            _DATE_TIME_CACHE.clear()
        _DATE_TIME_CACHE[cache_key] = result
        return result
    hour = time // 100
    minute = time % 100
    year = date // 10000
    month = date // 100 % 100
    day = date % 100
    data_datetime = datetime.datetime(year, month, day, hour, minute)
    return int((data_datetime - epoch).total_seconds())


def from_grib_step(
    message: Mapping[str, Any],
    step_key: str = "endStep",
    step_unit_key: str = "stepUnits",
) -> float:
    """Convert GRIB ``endStep`` (integer or suffixed string such as ``'0m'``/``'30m'``) to hours."""
    raw_step = message[step_key]
    step_unit = int(message.get(step_unit_key, 1))
    if isinstance(raw_step, (int, np.integer)) and not isinstance(raw_step, bool):
        to_seconds = (
            GRIB_STEP_UNITS_TO_SECONDS[step_unit]
            if 0 <= step_unit < len(GRIB_STEP_UNITS_TO_SECONDS)
            else None
        )
        if to_seconds is None:
            raise ValueError(f"unsupported stepUnit {step_unit!r}")
        return float(int(raw_step) * to_seconds / 3600.0)
    if isinstance(raw_step, float):
        to_seconds = (
            GRIB_STEP_UNITS_TO_SECONDS[step_unit]
            if 0 <= step_unit < len(GRIB_STEP_UNITS_TO_SECONDS)
            else None
        )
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
            unit_sec = _STEP_SUFFIX_TO_SECONDS[text[-1]]
            return float(float(text[:-1]) * unit_sec / 3600.0)
        to_seconds = (
            GRIB_STEP_UNITS_TO_SECONDS[step_unit]
            if 0 <= step_unit < len(GRIB_STEP_UNITS_TO_SECONDS)
            else None
        )
        if to_seconds is None:
            raise ValueError(f"unsupported stepUnit {step_unit!r}")
        return float(int(text) * to_seconds / 3600.0)
    raise TypeError(f"unsupported step value {raw_step!r}")


def from_grib_step_units(message: Mapping[str, Any]) -> int:
    """Steps are always normalized to hours (stepUnits=1), matching cfgrib."""
    return 1


def from_grib_month(
    message: Mapping[str, Any],
    verifying_month_key: str = "verifyingMonth",
    epoch: datetime.datetime = DEFAULT_EPOCH,
) -> int:
    """Return seconds since ``epoch`` for a YYYYMM verifying month key."""
    date = int(message[verifying_month_key])
    year = date // 100
    month = date % 100
    data_datetime = datetime.datetime(year, month, 1, 0, 0)
    return int((data_datetime - epoch).total_seconds())


def build_valid_time(time: np.ndarray, step: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """Compute ``valid_time`` dimensions and seconds-since-epoch values from ``time`` and ``step``."""
    step_s = step * 3600
    if len(time.shape) == 0 and len(step.shape) == 0:
        data = time + step_s
        dims: tuple[str, ...] = ()
    elif len(time.shape) > 0 and len(step.shape) == 0:
        data = time + step_s
        dims = ("time",)
    elif len(time.shape) == 0 and len(step.shape) > 0:
        data = time + step_s
        dims = ("step",)
    else:
        data = time[:, None] + step_s[None, :]
        dims = ("time", "step")
    return dims, data


COMPUTED_GETTERS: dict[str, Any] = {
    "time": lambda m: from_grib_date_time(m, "dataDate", "dataTime"),
    "step": lambda m: from_grib_step(m),
    "endStep": lambda m: from_grib_step(m),
    "stepUnits": from_grib_step_units,
    "valid_time": lambda m: from_grib_date_time(m, "validityDate", "validityTime"),
    "verifying_time": lambda m: from_grib_month(m, "verifyingMonth"),
    "indexing_time": lambda m: from_grib_date_time(m, "indexingDate", "indexingTime"),
    "valid_month": lambda m: from_grib_date_time(m, "monthlyVerificationDate", "validityTime"),
}

_KEY_TYPES: dict[str, type | None] = {
    "float": float,
    "int": int,
    "str": str,
    "": None,
}


class SubmessageView(Mapping[str, Any]):
    """Read-only dict-like view over one Rust SubmessageMeta dict with CF computed keys."""

    __slots__ = ("_meta", "sub_index")

    def __init__(self, meta: dict[str, Any], sub_index: int) -> None:
        self._meta = meta
        self.sub_index = sub_index

    def __getitem__(self, item: str) -> Any:
        if item in COMPUTED_GETTERS:
            return COMPUTED_GETTERS[item](self._meta)
        key, _, key_type_text = item.partition(":")
        if key_type_text not in _KEY_TYPES:
            raise ValueError(f"key type not supported {key_type_text!r}")
        if key in COMPUTED_GETTERS and not key_type_text:
            return COMPUTED_GETTERS[key](self._meta)
        val = self._meta[key]
        if val is None:
            raise KeyError(item)
        cast = _KEY_TYPES[key_type_text]
        if cast is not None:
            return cast(val)
        return val

    def get(self, item: str, default: Any = None) -> Any:
        try:
            return self[item]
        except Exception:
            return default

    def __iter__(self) -> Iterator[str]:
        seen = set(self._meta.keys())
        yield from self._meta.keys()
        for k in COMPUTED_GETTERS:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(self._meta.keys()) | set(COMPUTED_GETTERS.keys()))


_SEQUENCE_FILTER_KEYS: frozenset[str] = frozenset({"pl", "pv"})
_FALLBACK_GRID_GEOMETRY_EXTRA_KEYS: tuple[str, ...] = (
    "jPointsAreConsecutive",
    "iScansNegatively",
    "jScansPositively",
    "alternativeRowScanning",
    "latitudeOfFirstGridPointInDegrees",
    "latitudeOfLastGridPointInDegrees",
    "longitudeOfFirstGridPointInDegrees",
    "longitudeOfLastGridPointInDegrees",
    "iDirectionIncrementInDegrees",
    "jDirectionIncrementInDegrees",
)
_FALLBACK_GRID_KEYS_BY_TYPE: dict[str, tuple[str, ...]] = {}


def _has_sequence_filter_key(fbk: Mapping[str, Any] | None) -> bool:
    if not fbk:
        return False
    return any(str(k).partition(":")[0] in _SEQUENCE_FILTER_KEYS for k in fbk)


def _fallback_grid_geometry_keys(grid_type: str) -> tuple[str, ...]:
    cached = _FALLBACK_GRID_KEYS_BY_TYPE.get(grid_type)
    if cached is not None:
        return cached
    keys = tuple(
        dict.fromkeys(
            (
                "Ni",
                "Nj",
                "Nx",
                "Ny",
                *GRID_TYPE_MAP.get(grid_type, ()),
                "pl",
                *_FALLBACK_GRID_GEOMETRY_EXTRA_KEYS,
            )
        )
    )
    _FALLBACK_GRID_KEYS_BY_TYPE[grid_type] = keys
    return keys


def _normalize_grid_meta_value(val: Any) -> Any:
    """Normalize a grid metadata value to a hashable scalar/tuple, or ``None`` if undefined."""
    if val is None or val == "undef":
        return None
    if isinstance(val, (list, tuple)):
        return tuple(_normalize_grid_meta_value(item) for item in val)
    if isinstance(val, Mapping):
        return tuple(sorted((str(k), _normalize_grid_meta_value(v)) for k, v in val.items()))
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes, bytearray)):
        return _normalize_grid_meta_value(val.tolist())
    if isinstance(val, float):
        if math.isnan(val):
            return None
        return 0.0 if val == 0.0 else val
    return val


def _with_split_key(fbk_base: Mapping[str, Any], key: str, value: Any) -> dict[str, Any]:
    """Return a split ``filter_by_keys`` dict with ``key: value`` overriding any broader filter."""
    if key not in fbk_base:
        fbk = {key: value}
        fbk.update(fbk_base)
        return fbk
    return {key: value, **{k: v for k, v in fbk_base.items() if k != key}}


def _compile_sequence_matcher(raw_val: Any) -> Callable[[Any], bool]:
    """Compile an exact-sequence matcher for array-valued GRIB keys such as ``pl`` or ``pv``."""
    if callable(raw_val):
        return lambda v: bool(raw_val(v))
    if raw_val == "undef":
        return lambda v: v == "undef"
    if isinstance(raw_val, np.ndarray):
        target = _normalize_grid_meta_value(raw_val)
        return lambda v: _normalize_grid_meta_value(v) == target
    if isinstance(raw_val, (set, frozenset)) or (
        isinstance(raw_val, (list, tuple))
        and raw_val
        and all(item == "undef" or isinstance(item, (list, tuple, np.ndarray)) for item in raw_val)
    ):
        targets = frozenset(
            "undef" if item == "undef" else _normalize_grid_meta_value(item) for item in raw_val
        )
        return lambda v: ("undef" if v == "undef" else _normalize_grid_meta_value(v)) in targets
    if isinstance(raw_val, (list, tuple)):
        target = _normalize_grid_meta_value(raw_val)
        return lambda v: _normalize_grid_meta_value(v) == target
    return lambda v: v == raw_val


def _compile_filter_matcher(raw_key: str, raw_val: Any) -> Callable[[Any], bool]:
    """Compile a value matcher for ``raw_key``, using exact sequence matching for ``pl``/``pv``."""
    if raw_key.partition(":")[0] in _SEQUENCE_FILTER_KEYS:
        return _compile_sequence_matcher(raw_val)
    return _compile_mars_matcher(raw_key, raw_val)


_META_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "param": ("shortName", "paramId"),
    "short_name": ("shortName",),
    "param_id": ("paramId",),
    "levelist": ("level",),
    "levtype": ("typeOfLevel",),
    "type_of_level": ("typeOfLevel",),
    "date": ("dataDate",),
}


def _extract_meta_filter_value(meta: Mapping[str, Any], raw_key: str) -> Any:
    """Evaluate one non-indexed filter key against a message metadata dict."""
    base, _, cast_text = raw_key.partition(":")
    if cast_text not in _KEY_TYPES:
        raise ValueError(f"key type not supported {cast_text!r}")
    if base in COMPUTED_GETTERS and not cast_text:
        try:
            val = COMPUTED_GETTERS[base](meta)
        except Exception:
            return "undef"
        return "undef" if val is None else val
    val = meta.get(base)
    if val is None:
        return "undef"
    cast = _KEY_TYPES[cast_text]
    if cast is not None:
        try:
            val = cast(val)
        except Exception:
            return "undef"
    if isinstance(val, np.ndarray):
        return tuple(val.tolist())
    if isinstance(val, list):
        return tuple(val)
    if isinstance(val, (np.integer, np.floating, np.bool_)):
        return val.item()
    return val


def _matches_meta_filter_key(meta: Mapping[str, Any], raw_key: str, pred: Callable[[Any], bool]) -> bool:
    """Match one filter key (supporting MARS/snake_case aliases and ``None -> 'undef'``) against ``meta``."""
    base, _, cast_text = raw_key.partition(":")
    cands = _META_KEY_ALIASES.get(base)
    if cands is None:
        return pred(_extract_meta_filter_value(meta, raw_key))
    suffix = f":{cast_text}" if cast_text else ""
    return any(pred(_extract_meta_filter_value(meta, f"{cand}{suffix}")) for cand in cands)


def _distinct_non_indexed_values(index: GribFieldIndex, key: str) -> list[Any]:
    """Collect distinct normalized values of a non-indexed key across all messages in ``index``."""
    seen: dict[Any, None] = {}
    has_undef = False
    for _, mids in index.iter_index():
        for mid in mids:
            val = _normalize_grid_meta_value(index.meta_for(mid).get(key))
            if val is None:
                has_undef = True
            else:
                seen[val] = None
    out: list[Any] = list(seen)
    if has_undef:
        out.append("undef")
    return out


class GribFieldIndex:
    """In-memory multi-key hypercube index backed by one opened ``GribIndex``."""

    def __init__(
        self,
        grib_index: GribIndex,
        metas: list[dict[str, Any]] | None,
        source_path: str,
        index_keys: list[str],
        field_ids_index: list[tuple[tuple[Any, ...], list[int]]],
        filter_by_keys: dict[str, Any] | None = None,
        source_spec: tuple[Any, ...] | None = None,
        _key_to_col: dict[str, int] | None = None,
    ) -> None:
        self.grib_index = grib_index
        self.metas = metas
        self.source_path = source_path
        self.index_keys = index_keys
        self.field_ids_index = field_ids_index
        self.filter_by_keys = dict(filter_by_keys or {})
        self._header_values: dict[str, list[Any]] | None = None
        self._col_values: dict[str, list[Any]] = {}
        self._header_rows: list[tuple[Any, ...]] | None = None
        self._cached_rows_ref: Any = field_ids_index
        if _key_to_col is not None:
            self._key_to_col = _key_to_col
        else:
            key_to_col: dict[str, int] = {}
            for i, k in enumerate(index_keys):
                key_to_col.setdefault(k, i)
            self._key_to_col = key_to_col
        if source_spec is not None:
            self._source_spec: tuple[Any, ...] = source_spec
        elif source_path not in (
            "<bytes>",
            "<chunks>",
            "<BytesIO>",
            "<file-like>",
            "<GribIndex>",
            "<fieldset>",
        ) and os.path.exists(source_path):
            self._source_spec = ("file", os.path.abspath(source_path), False, False, (), True)
        else:
            self._source_spec = ("memory", False, False, (), True)

    def _sync_cache(self) -> None:
        if self._cached_rows_ref is not self.field_ids_index:
            self._col_values.clear()
            self._header_values = None
            self._header_rows = None
            self._cached_rows_ref = self.field_ids_index

    def _get_header_rows(self) -> list[tuple[Any, ...]]:
        if self._header_rows is None:
            self._header_rows = list(map(_GET0, self.field_ids_index))
        return self._header_rows

    def _get_col_values(self, item: str) -> list[Any] | None:
        self._sync_cache()
        if not self.field_ids_index:
            return None
        cached = self._col_values.get(item)
        if cached is not None:
            return cached
        if self._header_values is not None:
            return self._header_values.get(item)
        col = self._key_to_col.get(item)
        if col is None:
            return None
        if len(self._key_to_col) == len(self.index_keys):
            vals = list(dict.fromkeys(map(_col_getter(col), self._get_header_rows())))
            self._col_values[item] = vals
            return vals
        return self.header_values.get(item)

    def meta_for(self, msg_idx: int) -> dict[str, Any]:
        """Return full metadata dict for ``msg_idx`` without materializing all messages."""
        if self.metas is not None:
            return self.metas[msg_idx]
        return self.grib_index.meta_one(msg_idx)

    @classmethod
    def from_grib_index(
        cls,
        grib_index: GribIndex,
        source_path: str,
        index_keys: Sequence[str],
        metas: list[dict[str, Any]] | None = None,
        filter_by_keys: Mapping[str, Any] | None = None,
        source_spec: tuple[Any, ...] | None = None,
    ) -> GribFieldIndex:
        keys_list = list(index_keys)
        fbk_dict = dict(filter_by_keys) if filter_by_keys else None
        if metas is None:
            build_fn = getattr(grib_index, "build_field_index", None)
            if build_fn is not None:
                rust_fbk = None if _has_sequence_filter_key(fbk_dict) else fbk_dict
                rust_groups = build_fn(keys_list, rust_fbk)
                if rust_groups is not None:
                    built = cls(
                        grib_index=grib_index,
                        metas=None,
                        source_path=source_path,
                        index_keys=keys_list,
                        field_ids_index=rust_groups,
                        filter_by_keys=rust_fbk,
                        source_spec=source_spec,
                    )
                    if fbk_dict and rust_fbk is None:
                        return built.subindex(fbk_dict)
                    return built
            metas = grib_index.metadata()

        compiled_keys: list[tuple[str, Any, type | None]] = []
        for item in keys_list:
            if item in COMPUTED_GETTERS:
                compiled_keys.append((item, COMPUTED_GETTERS[item], None))
                continue
            key_name, _, key_type_text = item.partition(":")
            if key_type_text not in _KEY_TYPES:
                raise ValueError(f"key type not supported {key_type_text!r}")
            if key_name in COMPUTED_GETTERS and not key_type_text:
                compiled_keys.append((key_name, COMPUTED_GETTERS[key_name], None))
            else:
                compiled_keys.append((key_name, None, _KEY_TYPES[key_type_text]))

        field_ids_index: dict[tuple[Any, ...], list[int]] = {}
        value_cache: dict[tuple[Any, type], Any] = {}
        for msg_idx, raw_meta in enumerate(metas):
            header_values: list[Any] = []
            for key_name, computed_fn, cast in compiled_keys:
                try:
                    if computed_fn is not None:
                        value = computed_fn(raw_meta)
                    else:
                        value = raw_meta[key_name]
                        if value is not None and cast is not None:
                            value = cast(value)
                    if value is None:
                        value = "undef"
                except Exception:
                    value = "undef"
                if isinstance(value, (np.ndarray, list)):
                    value = tuple(value)
                cached = value_cache.get((value, type(value)))
                if cached is None:
                    cached = value_cache.setdefault((value, type(value)), value)
                header_values.append(cached)
            field_ids_index.setdefault(tuple(header_values), []).append(msg_idx)
        built = cls(
            grib_index=grib_index,
            metas=metas,
            source_path=source_path,
            index_keys=keys_list,
            field_ids_index=list(field_ids_index.items()),
            source_spec=source_spec,
        )
        if fbk_dict:
            return built.subindex(fbk_dict)
        return built

    @property
    def header_values(self) -> dict[str, list[Any]]:
        self._sync_cache()
        if self._header_values is None:
            if not self.field_ids_index:
                self._header_values = {}
            elif len(self._key_to_col) == len(self.index_keys):
                headers = self._get_header_rows()
                col_values = self._col_values
                out: dict[str, list[Any]] = {}
                for k, col in self._key_to_col.items():
                    vals = col_values.get(k)
                    if vals is None:
                        vals = list(dict.fromkeys(map(_col_getter(col), headers)))
                        col_values[k] = vals
                    out[k] = vals
                self._header_values = out
            else:
                all_values: dict[str, dict[Any, None]] = {}
                for header_vals, _ in self.field_ids_index:
                    for i, val in enumerate(header_vals):
                        bucket = all_values.setdefault(self.index_keys[i], {})
                        if val not in bucket:
                            bucket[val] = None
                self._header_values = {k: list(v) for k, v in all_values.items()}
        return self._header_values

    def __contains__(self, item: object) -> bool:
        self._sync_cache()
        return isinstance(item, str) and bool(self.field_ids_index) and item in self._key_to_col

    def __getitem__(self, item: str) -> list[Any]:
        vals = self._get_col_values(item)
        if vals is None:
            raise KeyError(item)
        return vals

    def get(self, item: str, default: Any = None) -> Any:
        vals = self._get_col_values(item)
        return default if vals is None else vals

    def getone(self, item: str) -> Any:
        values = self[item]
        if len(values) != 1:
            raise ValueError(f"not one value for {item!r}: {len(values)!r}")
        return values[0]

    def partition_by(self, key: str) -> list[tuple[Any, GribFieldIndex]]:
        self._sync_cache()
        col = self._key_to_col.get(key)
        if col is None or not self.field_ids_index:
            return []
        groups: dict[Any, list[tuple[tuple[Any, ...], list[int]]]] = {}
        for item in self.field_ids_index:
            groups.setdefault(item[0][col], []).append(item)
        no_dup_keys = len(self._key_to_col) == len(self.index_keys)
        out: list[tuple[Any, GribFieldIndex]] = []
        for val, grp_rows in groups.items():
            combined_fbk = dict(self.filter_by_keys)
            combined_fbk[key] = val
            sub = GribFieldIndex(
                grib_index=self.grib_index,
                metas=self.metas,
                source_path=self.source_path,
                index_keys=self.index_keys,
                field_ids_index=grp_rows,
                filter_by_keys=combined_fbk,
                source_spec=self._source_spec,
                _key_to_col=self._key_to_col,
            )
            if no_dup_keys:
                sub._col_values[key] = [val]
            out.append((val, sub))
        return out

    def subindex(self, filter_by_keys: Mapping[str, Any] = {}, **query: Any) -> GribFieldIndex:
        self._sync_cache()
        merged_query = dict(query)
        merged_query.update(filter_by_keys)
        key_to_col = self._key_to_col

        def _resolve_cols(raw_key: str) -> list[int] | None:
            col = key_to_col.get(raw_key)
            if col is not None:
                return [col]
            base, _, cast = raw_key.partition(":")
            if base == "param":
                cols: list[int] = []
                for cand in ("shortName", "paramId"):
                    target = f"{cand}:{cast}" if cast else cand
                    tcol = key_to_col.get(target)
                    if tcol is not None:
                        cols.append(tcol)
                if cols:
                    return cols
            alias_map = {
                "levelist": ("level", "level:float", "level:int"),
                "level": ("level", "level:float", "level:int"),
                "levtype": ("typeOfLevel",),
                "date": ("dataDate",),
            }
            for cand in alias_map.get(base, ()):
                target = f"{cand}:{cast}" if cast and ":" not in cand else cand
                tcol = key_to_col.get(target)
                if tcol is not None:
                    return [tcol]
            try:
                return [self.index_keys.index(raw_key)]
            except ValueError:
                return None

        def _is_plain_scalar(x: Any) -> bool:
            if isinstance(x, bool):
                return False
            if isinstance(x, (int, float)):
                return True
            return isinstance(x, str) and "/" not in x

        def _is_fast_compatible(col_idx: int, raw_key: str, target_vals: Sequence[Any]) -> bool:
            base, _, cast = raw_key.partition(":")
            if base in ("param", "levtype", "date", "levelist"):
                return False
            has_str = any(isinstance(x, str) for x in target_vals)
            if has_str and (
                base in _MARS_DATE_KEYS or base in _MARS_NUMERIC_KEYS or cast in ("int", "float")
            ):
                return False
            if self.field_ids_index:
                sample = next(
                    (row[0][col_idx] for row in self.field_ids_index if row[0][col_idx] != "undef"),
                    None,
                )
                if sample is not None:
                    sample_is_num = isinstance(sample, (int, float)) and not isinstance(sample, bool)
                    sample_is_str = isinstance(sample, str)
                    if has_str and sample_is_num:
                        return False
                    if sample_is_str and any(
                        isinstance(x, (int, float)) and not isinstance(x, bool) for x in target_vals
                    ):
                        return False
            return True

        fast_single: list[tuple[int, Any]] = []
        fast_multi: list[tuple[int, frozenset[Any]]] = []
        can_fast = bool(merged_query)
        if can_fast:
            for k, v in merged_query.items():
                if k.partition(":")[0] in _SEQUENCE_FILTER_KEYS:
                    can_fast = False
                    break
                col = key_to_col.get(k)
                if col is None:
                    can_fast = False
                    break
                if _is_plain_scalar(v):
                    if not _is_fast_compatible(col, k, (v,)):
                        can_fast = False
                        break
                    fast_single.append((col, v))
                elif isinstance(v, (list, tuple, set)) and all(_is_plain_scalar(item) for item in v):
                    items = list(v)
                    if not items or not _is_fast_compatible(col, k, items):
                        can_fast = False
                        break
                    if len(items) == 1:
                        fast_single.append((col, items[0]))
                    else:
                        fast_multi.append((col, frozenset(items)))
                else:
                    can_fast = False
                    break

        if can_fast:
            if len(fast_single) == 1 and not fast_multi:
                col0, target0 = fast_single[0]
                filtered = [item for item in self.field_ids_index if item[0][col0] == target0]
            else:
                filtered = []
                for item in self.field_ids_index:
                    hv = item[0]
                    ok = True
                    for col, target in fast_single:
                        if hv[col] != target:
                            ok = False
                            break
                    if not ok:
                        continue
                    for col, choices in fast_multi:
                        if hv[col] not in choices:
                            ok = False
                            break
                    if ok:
                        filtered.append(item)
        else:
            indexed_query: list[tuple[list[int], Callable[[Any], bool]]] = []
            meta_query: list[tuple[str, Callable[[Any], bool]]] = []
            for k, v in merged_query.items():
                pred = _compile_filter_matcher(k, v)
                cols = _resolve_cols(k)
                if cols is None:
                    meta_query.append((k, pred))
                else:
                    indexed_query.append((cols, pred))

            if indexed_query:
                row_filtered: list[tuple[tuple[Any, ...], list[int]]] = []
                for header_vals, field_ids in self.field_ids_index:
                    for cols, pred in indexed_query:
                        if len(cols) == 1:
                            if not pred(header_vals[cols[0]]):
                                break
                        elif not any(pred(header_vals[idx]) for idx in cols):
                            break
                    else:
                        row_filtered.append((header_vals, field_ids))
            else:
                row_filtered = list(self.field_ids_index)

            if meta_query:
                filtered = []
                for header_vals, field_ids in row_filtered:
                    kept_ids: list[int] = []
                    for mid in field_ids:
                        meta = self.meta_for(mid)
                        matched = True
                        for raw_key, pred in meta_query:
                            if not _matches_meta_filter_key(meta, raw_key, pred):
                                matched = False
                                break
                        if matched:
                            kept_ids.append(mid)
                    if kept_ids:
                        filtered.append((header_vals, kept_ids))
            else:
                filtered = row_filtered
        combined_fbk = dict(self.filter_by_keys)
        combined_fbk.update(merged_query)
        return GribFieldIndex(
            grib_index=self.grib_index,
            metas=self.metas,
            source_path=self.source_path,
            index_keys=self.index_keys,
            field_ids_index=filtered,
            filter_by_keys=combined_fbk,
            source_spec=self._source_spec,
            _key_to_col=key_to_col,
        )

    def first_index(self) -> int:
        return self.field_ids_index[0][1][0]

    def first(self) -> SubmessageView:
        idx = self.first_index()
        return SubmessageView(self.meta_for(idx), idx)

    def iter_index(self) -> Iterator[tuple[tuple[Any, ...], list[int]]]:
        return iter(self.field_ids_index)

    def source(self) -> str:
        try:
            return os.path.relpath(self.source_path)
        except ValueError:
            return os.path.basename(self.source_path)


@dataclass(eq=False)
class Variable:
    """In-memory CF variable descriptor matching ``cfgrib.dataset.Variable``."""

    dimensions: tuple[str, ...]
    data: Any
    attributes: dict[str, Any] = field(default_factory=dict, repr=False)

    def __eq__(self, other: Any) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        if (self.dimensions, self.attributes) != (other.dimensions, other.attributes):
            return False
        if isinstance(self.data, GribxOnDiskArray) or isinstance(other.data, GribxOnDiskArray):
            return self.data is other.data
        return bool(np.array_equal(self.data, other.data))


def expand_item(item: tuple[Any, ...], shape: Sequence[int]) -> tuple[list[int], ...]:
    """Expand basic slice/int/list/array indexers along leading header dimensions."""
    expanded: list[list[int]] = []
    for i, size in zip(item, shape):
        if isinstance(i, (list, np.ndarray)):
            expanded.append([int(e) if int(e) >= 0 else size + int(e) for e in i])
        elif isinstance(i, slice):
            expanded.append(list(range(*i.indices(size))))
        elif isinstance(i, (int, np.integer)):
            idx = int(i)
            expanded.append([idx if idx >= 0 else size + idx])
        else:
            raise TypeError(f"Unsupported index type {type(i)!r}")
    return tuple(expanded)


def _expand_axis_indices(item: Any, size: int) -> tuple[list[int], bool, bool]:
    """Expand a single axis indexer into ``(indices, is_int, is_full_forward)``."""
    if isinstance(item, (int, np.integer)):
        idx = int(item)
        if idx < 0:
            idx += size
        if idx < 0 or idx >= size:
            raise IndexError(f"index {item} is out of bounds for axis with size {size}")
        return [idx], True, False
    if isinstance(item, slice):
        start, stop, step = item.indices(size)
        indices = list(range(start, stop, step))
        is_full = step == 1 and start == 0 and stop == size
        return indices, False, is_full
    if isinstance(item, (list, tuple, np.ndarray)):
        raw = [int(e) for e in item]
        indices = []
        for idx in raw:
            if idx < 0:
                idx += size
            if idx < 0 or idx >= size:
                raise IndexError(f"index {idx} is out of bounds for axis with size {size}")
            indices.append(idx)
        return indices, False, False
    raise TypeError(f"Unsupported geographic index type {type(item)!r}")


def _build_contiguous_ranges_2d(
    j_indices: list[int],
    i_indices: list[int],
    nx: int,
) -> list[tuple[int, int]] | None:
    """Return coalesced ``(start, len)`` runs when 2D selection is forward-ordered and contiguous along ``i``."""
    if not j_indices or not i_indices:
        return []
    # Require strictly contiguous increasing i_indices (step == 1) and strictly increasing j_indices.
    for pos in range(1, len(i_indices)):
        if i_indices[pos] != i_indices[pos - 1] + 1:
            return None
    for pos in range(1, len(j_indices)):
        if j_indices[pos] <= j_indices[pos - 1]:
            return None

    i_start = i_indices[0]
    i_len = len(i_indices)
    if i_len == nx:
        # Coalesce adjacent full rows into single contiguous ranges.
        ranges: list[tuple[int, int]] = []
        run_start = j_indices[0]
        run_rows = 1
        for j in j_indices[1:]:
            if j == run_start + run_rows:
                run_rows += 1
            else:
                ranges.append((run_start * nx, run_rows * nx))
                run_start = j
                run_rows = 1
        ranges.append((run_start * nx, run_rows * nx))
        return ranges

    return [(j * nx + i_start, i_len) for j in j_indices]


def _build_contiguous_ranges_1d(indices: list[int]) -> list[tuple[int, int]] | None:
    """Return coalesced ``(start, len)`` runs when 1D selection is strictly increasing."""
    if not indices:
        return []
    for pos in range(1, len(indices)):
        if indices[pos] <= indices[pos - 1]:
            return None
    ranges: list[tuple[int, int]] = []
    run_start = indices[0]
    run_len = 1
    for idx in indices[1:]:
        if idx == run_start + run_len:
            run_len += 1
        else:
            ranges.append((run_start, run_len))
            run_start = idx
            run_len = 1
    ranges.append((run_start, run_len))
    return ranges


def _freeze_filter_items(
    filter_by_keys: Mapping[str, Any] | None,
) -> tuple[tuple[str, Any], ...] | None:
    if not filter_by_keys:
        return None
    items: list[tuple[str, Any]] = []
    for key in sorted(filter_by_keys):
        val = filter_by_keys[key]
        if isinstance(val, list):
            val = tuple(val)
        items.append((str(key), val))
    return tuple(items)


def _build_source_spec(
    path: Any,
    *,
    read_keys: Iterable[str] = (),
    errors: str = "warn",
    grib_errors: str | None = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
) -> tuple[Any, ...]:
    """Build a compact picklable source descriptor for file- or memory-backed arrays."""
    read_pv = "pv" in set(read_keys)
    defs_list = defs_list_or_none(definitions_path)
    skip_corrupted = _resolve_grib_errors(grib_errors, errors) != "raise"
    if isinstance(path, (str, os.PathLike)):
        frozen_fbk = _freeze_filter_items(filter_by_keys)
        base: tuple[Any, ...] = (
            "file",
            os.path.abspath(os.fspath(path)),
            read_pv,
            bool(prefer_local),
            tuple(defs_list or ()),
            skip_corrupted,
        )
        return base + (frozen_fbk,) if frozen_fbk is not None else base
    return (
        "memory",
        read_pv,
        bool(prefer_local),
        tuple(defs_list or ()),
        skip_corrupted,
    )


def _pack_memory_messages(
    idx: GribIndex,
    referenced: Iterable[int],
) -> tuple[list[bytes], dict[int, int]]:
    """Pack only referenced GRIB messages in compact ``0..k-1`` order."""
    from .fieldlist import _extract_single_grib2_submessage

    unique_refs = sorted(set(referenced))
    if not unique_refs:
        return [], {}
    msgs: list[bytes] = []
    remap: dict[int, int] = {}
    for new_idx, old_idx in enumerate(unique_refs):
        raw = idx.raw_message_bytes(old_idx)
        sub_idx = int(idx.sub_index(old_idx))
        if sub_idx > 0 or (len(raw) >= 20 and raw[:4] == b"GRIB" and raw[7] == 2):
            raw = _extract_single_grib2_submessage(raw, sub_idx)
        msgs.append(raw)
        remap[old_idx] = new_idx
    return msgs, remap


class GribxOnDiskArray:
    """Lazy array backed by ``GribIndex.decode_batch``, ``GribJump`` range decoding, and optional ecCodes fallback."""

    def __init__(
        self,
        index: GribIndex,
        metas: list[dict[str, Any]] | None,
        shape: tuple[int, ...],
        field_id_index: dict[tuple[int, ...], list[int]],
        geo_ndim: int = 1,
        dtype: Any = DEFAULT_VALUES_DTYPE,
        fallback: str = "none",
        source_spec: tuple[Any, ...] | None = None,
    ) -> None:
        if fallback not in ("none", "eccodes"):
            raise ValueError(f"unsupported fallback {fallback!r}, expected 'none' or 'eccodes'")
        self._index: Any = index
        self.metas = metas
        self.shape = shape
        self.field_id_index = field_id_index
        self.geo_ndim = geo_ndim
        self.dtype = np.dtype(dtype)
        self.fallback = fallback
        self._source_spec: tuple[Any, ...] = (
            source_spec if source_spec is not None else ("memory", False, False, (), True)
        )
        self._raw_payload: bytes | list[bytes] | None = None

    @property
    def index(self) -> Any:
        if self._index is None:
            kind = self._source_spec[0]
            if kind == "file":
                _, path_str, read_pv, prefer_local, defs_tuple, skip_corrupted, *rest = self._source_spec
                fbk_dict = (
                    {k: list(v) if isinstance(v, tuple) else v for k, v in rest[0]}
                    if rest and rest[0]
                    else None
                )
                self._index = open_grib_index(
                    path_str,
                    read_keys=("pv",) if read_pv else (),
                    errors="ignore" if skip_corrupted else "raise",
                    prefer_local=prefer_local,
                    definitions_path=list(defs_tuple) if defs_tuple else None,
                    cache_index=not bool(fbk_dict),
                    filter_by_keys=fbk_dict,
                )
            elif kind == "remote":
                from .remote import reopen_remote_grib_index

                (
                    _,
                    url,
                    storage_options,
                    entries_spans,
                    prefer_local,
                    defs_tuple,
                    max_gap_bytes,
                    max_chunk_bytes,
                ) = self._source_spec
                self._index = reopen_remote_grib_index(
                    url,
                    storage_options=storage_options,
                    entries_spans=entries_spans,
                    prefer_local=prefer_local,
                    definitions_path=list(defs_tuple) if defs_tuple else None,
                    max_gap_bytes=max_gap_bytes,
                    max_chunk_bytes=max_chunk_bytes,
                )
            elif kind == "memory":
                _, read_pv, prefer_local, defs_tuple, skip_corrupted = self._source_spec
                raw_payload = self._raw_payload
                defs_list = list(defs_tuple) if defs_tuple else None
                if isinstance(raw_payload, (list, tuple)):
                    self._index = GribIndex.from_chunks(
                        raw_payload,
                        prefer_local=prefer_local,
                        definitions_path=defs_list,
                        read_pv=read_pv,
                        skip_corrupted=skip_corrupted,
                    )
                else:
                    self._index = GribIndex.from_bytes(
                        raw_payload or b"",
                        prefer_local=prefer_local,
                        definitions_path=defs_list,
                        read_pv=read_pv,
                        skip_corrupted=skip_corrupted,
                    )
            else:
                raise ValueError(f"unsupported _source_spec kind {kind!r}")
        return self._index

    @index.setter
    def index(self, value: GribIndex | None) -> None:
        self._index = value

    def __getstate__(self) -> tuple[Any, ...]:
        if self._source_spec[0] in ("file", "remote"):
            return (
                self._source_spec,
                self.shape,
                self.field_id_index,
                self.geo_ndim,
                self.dtype.str,
                self.fallback,
            )
        if self._index is None and self._raw_payload is not None:
            return (
                self._source_spec,
                self.shape,
                self.field_id_index,
                self.geo_ndim,
                self.dtype.str,
                self.fallback,
                self._raw_payload,
            )
        referenced = [m for mids in self.field_id_index.values() for m in mids]
        raw_payload, remap = _pack_memory_messages(self.index, referenced)
        remapped_index = {k: [remap[m] for m in mids] for k, mids in self.field_id_index.items()}
        return (
            self._source_spec,
            self.shape,
            remapped_index,
            self.geo_ndim,
            self.dtype.str,
            self.fallback,
            raw_payload,
        )

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        if len(state) == 6:
            source_spec, shape, field_id_index, geo_ndim, dtype_str, fallback = state
            raw_payload = None
        else:
            source_spec, shape, field_id_index, geo_ndim, dtype_str, fallback, raw_payload = state
        self._source_spec = source_spec
        self.shape = shape
        self.field_id_index = field_id_index
        self.geo_ndim = geo_ndim
        self.dtype = np.dtype(dtype_str)
        self.fallback = fallback
        self._index = None
        self.metas = None
        self._raw_payload = raw_payload

    def _dtype_str(self) -> str:
        if self.dtype == np.dtype("float64"):
            return "float64"
        if self.dtype == np.dtype("float32"):
            return "float32"
        raise ValueError(f"unsupported values_dtype {self.dtype!r}, expected float32 or float64")

    def _decode_indices(self, batch_indices: list[int]) -> np.ndarray:
        dtype_str = self._dtype_str()
        alt_scan = self.geo_ndim == 2
        try:
            return self.index.decode_batch(
                batch_indices,
                dtype=dtype_str,
                missing_value=float("nan"),
                apply_alternative_row_scan=alt_scan,
            )
        except (UnsupportedPackingError, PrecisionLimitError):
            if self.fallback != "eccodes":
                raise
            from .fallback import decode_with_eccodes_fallback

            geo_shape = self.shape[-self.geo_ndim :]
            rows: list[np.ndarray] = []
            for msg_idx in batch_indices:
                try:
                    arr = self.index.decode_one(
                        msg_idx,
                        dtype=dtype_str,
                        missing_value=float("nan"),
                        apply_alternative_row_scan=alt_scan,
                    )
                except (UnsupportedPackingError, PrecisionLimitError):
                    raw_msg = self.index.raw_message_bytes(msg_idx)
                    sub_index = (
                        int(self.metas[msg_idx].get("subIndex", 0))
                        if self.metas is not None
                        else int(self.index.sub_index(msg_idx))
                    )
                    arr = decode_with_eccodes_fallback(
                        raw_msg,
                        sub_index=sub_index,
                        dtype=dtype_str,
                        missing_value=float("nan"),
                        apply_alternative_row_scan=alt_scan,
                        shape=geo_shape,
                    )
                rows.append(np.asarray(arr, dtype=self.dtype).ravel())
            return np.stack(rows, axis=0)

    def _try_decode_geo_subset(
        self,
        batch_indices: list[int],
        geo_item: tuple[Any, ...],
        geo_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, tuple[int, ...], tuple[bool, ...]] | None:
        """Attempt GribJump partial decode when ``geo_item`` selects a strict geographic subset."""
        if self.geo_ndim not in (1, 2) or not geo_item:
            return None
        padded = tuple(geo_item) + (slice(None),) * (self.geo_ndim - len(geo_item))
        if len(padded) != self.geo_ndim:
            return None

        dtype_str = self._dtype_str()
        alt_scan = self.geo_ndim == 2

        if self.geo_ndim == 1:
            if isinstance(padded[0], slice):
                start, stop, step = padded[0].indices(geo_shape[0])
                if step == 1:
                    if start == 0 and stop == geo_shape[0]:
                        return None
                    n_sel = max(0, stop - start)
                    if n_sel == 0:
                        return np.empty((len(batch_indices), 0), dtype=self.dtype), (0,), (False,)
                    if not batch_indices:
                        return np.empty((0, n_sel), dtype=self.dtype), (n_sel,), (False,)
                    if hasattr(self.index, "decode_ranges_batch"):
                        try:
                            decoded = self.index.decode_ranges_batch(
                                batch_indices,
                                [(start, n_sel)],
                                dtype=dtype_str,
                                missing_value=float("nan"),
                                apply_alternative_row_scan=False,
                            )
                            return decoded, (n_sel,), (False,)
                        except (UnsupportedPackingError, PrecisionLimitError):
                            if self.fallback == "eccodes":
                                return None
                            raise

            idx_list, is_int, is_full = _expand_axis_indices(padded[0], geo_shape[0])
            if is_full:
                return None
            out_geo_shape: tuple[int, ...] = (len(idx_list),)
            squeeze_mask: tuple[bool, ...] = (is_int,)
            if len(idx_list) == 0:
                return np.empty((len(batch_indices), 0), dtype=self.dtype), out_geo_shape, squeeze_mask
            if not batch_indices:
                return np.empty((0, len(idx_list)), dtype=self.dtype), out_geo_shape, squeeze_mask

            ranges = _build_contiguous_ranges_1d(idx_list)
            try:
                if ranges is not None and hasattr(self.index, "decode_ranges_batch"):
                    decoded = self.index.decode_ranges_batch(
                        batch_indices,
                        ranges,
                        dtype=dtype_str,
                        missing_value=float("nan"),
                        apply_alternative_row_scan=False,
                    )
                elif hasattr(self.index, "extract_points"):
                    decoded = self.index.extract_points(
                        batch_indices,
                        idx_list,
                        dtype=dtype_str,
                        missing_value=float("nan"),
                        apply_alternative_row_scan=False,
                    )
                else:
                    return None
                return decoded, out_geo_shape, squeeze_mask
            except (UnsupportedPackingError, PrecisionLimitError):
                if self.fallback == "eccodes":
                    return None
                raise

        ny, nx = geo_shape
        if isinstance(padded[0], slice) and isinstance(padded[1], slice):
            j_start, j_stop, j_step = padded[0].indices(ny)
            i_start, i_stop, i_step = padded[1].indices(nx)
            if j_step == 1 and i_step == 1:
                if j_start == 0 and j_stop == ny and i_start == 0 and i_stop == nx:
                    return None
                j_len = max(0, j_stop - j_start)
                i_len = max(0, i_stop - i_start)
                out_geo_shape = (j_len, i_len)
                squeeze_mask = (False, False)
                total_pts = j_len * i_len
                if total_pts == 0:
                    return np.empty((len(batch_indices), 0), dtype=self.dtype), out_geo_shape, squeeze_mask
                if not batch_indices:
                    return np.empty((0, total_pts), dtype=self.dtype), out_geo_shape, squeeze_mask
                if hasattr(self.index, "decode_ranges_batch"):
                    ranges_2d = (
                        [(j_start * nx, j_len * nx)]
                        if i_len == nx
                        else [(j * nx + i_start, i_len) for j in range(j_start, j_stop)]
                    )
                    try:
                        decoded = self.index.decode_ranges_batch(
                            batch_indices,
                            ranges_2d,
                            dtype=dtype_str,
                            missing_value=float("nan"),
                            apply_alternative_row_scan=alt_scan,
                        )
                        return decoded, out_geo_shape, squeeze_mask
                    except (UnsupportedPackingError, PrecisionLimitError):
                        if self.fallback == "eccodes":
                            return None
                        raise

        j_list, j_is_int, j_full = _expand_axis_indices(padded[0], ny)
        i_list, i_is_int, i_full = _expand_axis_indices(padded[1], nx)
        if j_full and i_full:
            return None

        out_geo_shape = (len(j_list), len(i_list))
        squeeze_mask = (j_is_int, i_is_int)
        total_pts = len(j_list) * len(i_list)
        if total_pts == 0:
            return np.empty((len(batch_indices), 0), dtype=self.dtype), out_geo_shape, squeeze_mask
        if not batch_indices:
            return np.empty((0, total_pts), dtype=self.dtype), out_geo_shape, squeeze_mask

        ranges_2d_opt = _build_contiguous_ranges_2d(j_list, i_list, nx)
        try:
            if ranges_2d_opt is not None and hasattr(self.index, "decode_ranges_batch"):
                decoded = self.index.decode_ranges_batch(
                    batch_indices,
                    ranges_2d_opt,
                    dtype=dtype_str,
                    missing_value=float("nan"),
                    apply_alternative_row_scan=alt_scan,
                )
            elif hasattr(self.index, "extract_points"):
                flat_pts = (
                    np.asarray(j_list, dtype=np.int64)[:, None] * nx
                    + np.asarray(i_list, dtype=np.int64)[None, :]
                ).ravel()
                decoded = self.index.extract_points(
                    batch_indices,
                    flat_pts,
                    dtype=dtype_str,
                    missing_value=float("nan"),
                    apply_alternative_row_scan=alt_scan,
                )
            else:
                return None
            return decoded, out_geo_shape, squeeze_mask
        except (UnsupportedPackingError, PrecisionLimitError):
            if self.fallback == "eccodes":
                return None
            raise

    def __getitem__(self, item: tuple[Any, ...]) -> np.ndarray:
        header_ndim = len(self.shape) - self.geo_ndim
        header_item_tuple = item[:header_ndim]
        header_shape = self.shape[:header_ndim]
        header_item_list = expand_item(header_item_tuple, header_shape)
        geo_shape = self.shape[header_ndim:]
        geo_item = item[header_ndim:]
        out_header_shape = tuple(len(it) for it in header_item_list)
        array_field_shape = out_header_shape + geo_shape

        expected_fields = math.prod(out_header_shape)
        fidx = self.field_id_index
        is_basic_header = all(isinstance(it, (int, np.integer, slice)) for it in header_item_tuple)

        matched_targets: list[tuple[tuple[int, ...], int]] = []
        already_sorted = False
        if is_basic_header and expected_fields <= len(fidx):
            already_sorted = True
            if header_ndim == 0:
                mids = fidx.get(())
                if mids is not None:
                    matched_targets.append(((), mids[0]))
            elif header_ndim == 1:
                for p0, i0 in enumerate(header_item_list[0]):
                    mids = fidx.get((i0,))
                    if mids is not None:
                        matched_targets.append(((p0,), mids[0]))
            elif header_ndim == 2:
                h0, h1 = header_item_list
                for p0, i0 in enumerate(h0):
                    for p1, i1 in enumerate(h1):
                        mids = fidx.get((i0, i1))
                        if mids is not None:
                            matched_targets.append(((p0, p1), mids[0]))
            elif header_ndim == 3:
                h0, h1, h2 = header_item_list
                for p0, i0 in enumerate(h0):
                    for p1, i1 in enumerate(h1):
                        for p2, i2 in enumerate(h2):
                            mids = fidx.get((i0, i1, i2))
                            if mids is not None:
                                matched_targets.append(((p0, p1, p2), mids[0]))
            else:
                for out_idx, in_idx in zip(
                    itertools.product(*(range(n) for n in out_header_shape)),
                    itertools.product(*header_item_list),
                ):
                    mids = fidx.get(in_idx)
                    if mids is not None:
                        matched_targets.append((out_idx, mids[0]))
        else:
            header_pos_maps: list[dict[int, list[int]]] = []
            for idx_seq in header_item_list:
                pos_map: dict[int, list[int]] = {}
                for pos, ix in enumerate(idx_seq):
                    pos_map.setdefault(ix, []).append(pos)
                header_pos_maps.append(pos_map)
            for header_indexes, message_ids in fidx.items():
                pos_lists: list[list[int]] = []
                for pos_map, ix in zip(header_pos_maps, header_indexes):
                    positions = pos_map.get(ix)
                    if positions is None:
                        break
                    pos_lists.append(positions)
                else:
                    msg_id = message_ids[0]
                    for array_field_indexes in itertools.product(*pos_lists):
                        matched_targets.append((array_field_indexes, msg_id))

        # Fast regional GribJump path when a strict subset of geographic points is requested.
        if matched_targets and len(matched_targets) == expected_fields:
            if not already_sorted:
                matched_targets.sort(key=lambda pair: pair[0])
            jump_res = self._try_decode_geo_subset(
                [msg_idx for _, msg_idx in matched_targets],
                geo_item,
                geo_shape,
            )
            if jump_res is not None:
                decoded, out_geo_shape, geo_squeeze = jump_res
                array = np.asarray(decoded.reshape(out_header_shape + out_geo_shape))
                for k in range(self.geo_ndim - 1, -1, -1):
                    if geo_squeeze[k]:
                        ax = header_ndim + k
                        array = array[(slice(None, None, None),) * ax + (0,)]
                for i, it in reversed(list(enumerate(header_item_tuple))):
                    if isinstance(it, (int, np.integer)):
                        array = array[(slice(None, None, None),) * i + (0,)]
                return array

            decoded = self._decode_indices([msg_idx for _, msg_idx in matched_targets])
            array_field = decoded.reshape(array_field_shape)
        else:
            jump_probe = self._try_decode_geo_subset([], geo_item, geo_shape)
            if jump_probe is not None:
                _, out_geo_shape, geo_squeeze = jump_probe
                out_shape = out_header_shape + out_geo_shape
                array = np.full(out_shape, fill_value=np.nan, dtype=self.dtype)
                if matched_targets:
                    geo_size = 1
                    for dim_len in out_geo_shape:
                        geo_size *= dim_len
                    chunk_rows = max(
                        1,
                        min(64, (16 * 1024 * 1024) // max(geo_size * self.dtype.itemsize, 1)),
                    )
                    used_fallback = False
                    for start in range(0, len(matched_targets), chunk_rows):
                        chunk = matched_targets[start : start + chunk_rows]
                        chunk_res = self._try_decode_geo_subset(
                            [msg_idx for _, msg_idx in chunk],
                            geo_item,
                            geo_shape,
                        )
                        if chunk_res is None:
                            used_fallback = True
                            break
                        decoded_chunk = chunk_res[0]
                        for row_pos, (array_field_indexes, _) in enumerate(chunk):
                            reshaped = decoded_chunk[row_pos].reshape(out_geo_shape)
                            if array_field_indexes:
                                array[array_field_indexes] = reshaped
                            else:
                                array[...] = reshaped
                    if not used_fallback:
                        for k in range(self.geo_ndim - 1, -1, -1):
                            if geo_squeeze[k]:
                                ax = header_ndim + k
                                array = array[(slice(None, None, None),) * ax + (0,)]
                        for i, it in reversed(list(enumerate(header_item_tuple))):
                            if isinstance(it, (int, np.integer)):
                                array = array[(slice(None, None, None),) * i + (0,)]
                        return array

            array_field = np.full(array_field_shape, fill_value=np.nan, dtype=self.dtype)
            if matched_targets:
                geo_size = 1
                for dim_len in geo_shape:
                    geo_size *= dim_len
                chunk_rows = max(
                    1,
                    min(64, (16 * 1024 * 1024) // max(geo_size * self.dtype.itemsize, 1)),
                )
                for start in range(0, len(matched_targets), chunk_rows):
                    chunk = matched_targets[start : start + chunk_rows]
                    decoded_chunk = self._decode_indices([msg_idx for _, msg_idx in chunk])
                    for row_pos, (array_field_indexes, _) in enumerate(chunk):
                        reshaped = decoded_chunk[row_pos].reshape(geo_shape)
                        if array_field_indexes:
                            array_field[array_field_indexes] = reshaped
                        else:
                            array_field[...] = reshaped

        array = np.asarray(array_field[(Ellipsis,) + item[header_ndim:]])
        for i, it in reversed(list(enumerate(header_item_tuple))):
            if isinstance(it, (int, np.integer)):
                array = array[(slice(None, None, None),) * i + (0,)]
        return array


def enforce_unique_attributes(
    index: GribFieldIndex,
    attributes_keys: Sequence[str],
    filter_by_keys: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract unique ``GRIB_*`` attributes or raise ``DatasetBuildError`` with split suggestions."""
    fbk_base = filter_by_keys or {}
    attributes: dict[str, Any] = {}
    for key in attributes_keys:
        values = index.get(key, [])
        if len(values) > 1:
            fbks = [_with_split_key(fbk_base, key, value) for value in values]
            raise DatasetBuildError(f"multiple values for key {key!r}", key, fbks)
        if values and values[0] not in ("undef", "unknown"):
            attributes["GRIB_" + key] = values[0]
    return attributes


def enforce_unique_grid(
    index: GribFieldIndex,
    grid_type: str,
    filter_by_keys: dict[str, Any] | None = None,
) -> None:
    """Enforce a single unique grid definition across all messages in ``index``.

    Checks the already-indexed ``md5GridSection`` column in O(1) with zero extra
    FFI calls when a usable digest is present, and falls back to per-message grid
    geometry inspection when ``md5GridSection`` is missing or a placeholder.
    """
    if not index.field_ids_index:
        return
    fbk_base = filter_by_keys or {}
    md5_values = index.get("md5GridSection", [])
    if len(md5_values) > 1:
        fbks = [_with_split_key(fbk_base, "md5GridSection", value) for value in md5_values]
        raise DatasetBuildError("multiple values for key 'md5GridSection'", "md5GridSection", fbks)
    if len(md5_values) == 1 and normalize_usable_grid_md5(md5_values[0]) is not None:
        return

    msg_ids = [mid for _, mids in index.iter_index() for mid in mids]
    if len(msg_ids) <= 1:
        return

    geom_keys = _fallback_grid_geometry_keys(grid_type)
    seen_by_key: list[dict[Any, None]] = [{} for _ in geom_keys]
    undef_by_key: list[bool] = [False] * len(geom_keys)
    for mid in msg_ids:
        meta = index.meta_for(mid)
        for idx_k, gk in enumerate(geom_keys):
            val = _normalize_grid_meta_value(meta.get(gk))
            if val is None:
                undef_by_key[idx_k] = True
            else:
                seen_by_key[idx_k][val] = None
    for idx_k, gk in enumerate(geom_keys):
        seen = seen_by_key[idx_k]
        if len(seen) > 1 or (len(seen) == 1 and undef_by_key[idx_k]):
            split_vals: list[Any] = list(seen)
            if undef_by_key[idx_k]:
                split_vals.append("undef")
            fbks = [_with_split_key(fbk_base, gk, value) for value in split_vals]
            raise DatasetBuildError(f"multiple values for key {gk!r}", gk, fbks)


def _extract_azimuth_array(
    gcoords: Mapping[str, Any],
    first: SubmessageView,
    nr: int,
) -> np.ndarray:
    for key in ("azimuth", "azimuths"):
        raw = gcoords.get(key)
        if raw is not None:
            arr = np.atleast_1d(np.asarray(raw, dtype=np.float64))
            if arr.size == nr:
                return arr
    raw_meta = first.get("azimuths")
    if raw_meta is not None:
        arr = np.atleast_1d(np.asarray(raw_meta, dtype=np.float64))
        if arr.size == nr:
            return arr
    radials = first.get("radials")
    if isinstance(radials, Sequence) and len(radials) == nr:
        vals: list[float] = []
        for entry in radials:
            if isinstance(entry, Mapping):
                az = entry.get("startingAzimuthInDegrees", entry.get("azimuth"))
                if az is None and "startingAzimuth" in entry:
                    az = float(entry["startingAzimuth"]) * 0.1
                vals.append(float(az if az is not None else len(vals)))
            elif isinstance(entry, (tuple, list)) and entry:
                vals.append(float(entry[0]))
        if len(vals) == nr:
            return np.asarray(vals, dtype=np.float64)
    return np.arange(nr, dtype=np.float64)


def _extract_range_array(
    gcoords: Mapping[str, Any],
    first: SubmessageView,
    nb: int,
) -> np.ndarray:
    for key in ("range", "ranges"):
        raw = gcoords.get(key)
        if raw is not None:
            arr = np.atleast_1d(np.asarray(raw, dtype=np.float64))
            if arr.size == nb:
                return arr
    dx = first.get("Dx", first.get("spacingOfBinsAlongRadials"))
    dstart = first.get("Dstart", first.get("offsetFromOriginToInnerBound", 0.0))
    if dx is not None:
        return float(dstart) + (np.arange(nb, dtype=np.float64) + 0.5) * float(dx)
    return np.arange(nb, dtype=np.float64)


def _build_section_geo_coords(
    gcoords: Mapping[str, Any],
    first: SubmessageView,
    encode_cf: Sequence[str],
    *,
    n_points: int,
    nh_raw: Any,
    n2_raw: Any,
    second_dim: str,
    second_keys: tuple[str, ...],
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, Variable]]:
    geo_coord_vars: dict[str, Variable] = {}
    if (
        "geography" in encode_cf
        and nh_raw is not None
        and n2_raw is not None
        and int(nh_raw) > 0
        and int(n2_raw) > 0
        and int(nh_raw) * int(n2_raw) == n_points
    ):
        nh, n2 = int(nh_raw), int(n2_raw)
        j_consec = int(first.get("jPointsAreConsecutive", 0))
        if j_consec == 0:
            geo_dims: tuple[str, ...] = (second_dim, "horizontal")
            geo_shape: tuple[int, ...] = (n2, nh)
        else:
            geo_dims = ("horizontal", second_dim)
            geo_shape = (nh, n2)
        if "latitudes" in gcoords and "longitudes" in gcoords:
            lats = np.asarray(gcoords["latitudes"], dtype=np.float64)
            lons = np.asarray(gcoords["longitudes"], dtype=np.float64)
            lat_data: np.ndarray | None
            lon_data: np.ndarray | None
            if lats.size == nh and lons.size == nh:
                lat_dims: tuple[str, ...] = ("horizontal",)
                lat_data, lon_data = lats.ravel(), lons.ravel()
            elif lats.size == n_points and lons.size == n_points:
                lat_dims = geo_dims
                lat_data, lon_data = lats.reshape(geo_shape), lons.reshape(geo_shape)
            else:
                lat_dims = ()
                lat_data = lon_data = None
            if lat_data is not None and lon_data is not None:
                geo_coord_vars["latitude"] = Variable(
                    dimensions=lat_dims,
                    data=lat_data,
                    attributes=COORD_ATTRS["latitude"].copy(),
                )
                geo_coord_vars["longitude"] = Variable(
                    dimensions=lat_dims,
                    data=lon_data,
                    attributes=COORD_ATTRS["longitude"].copy(),
                )
        for skey in second_keys:
            raw_sec = gcoords.get(skey)
            if raw_sec is not None:
                sec_arr = np.atleast_1d(np.asarray(raw_sec))
                if sec_arr.size == n2:
                    geo_coord_vars[second_dim] = Variable(
                        dimensions=(second_dim,),
                        data=sec_arr,
                        attributes=COORD_ATTRS.get(second_dim, {}).copy(),
                    )
                    break
        return geo_dims, geo_shape, geo_coord_vars

    geo_dims = ("values",)
    geo_shape = (n_points,)
    if "latitudes" in gcoords and "longitudes" in gcoords:
        lats = np.asarray(gcoords["latitudes"], dtype=np.float64).ravel()
        lons = np.asarray(gcoords["longitudes"], dtype=np.float64).ravel()
        if lats.size == n_points and lons.size == n_points:
            geo_coord_vars["latitude"] = Variable(
                dimensions=("values",),
                data=lats,
                attributes=COORD_ATTRS["latitude"].copy(),
            )
            geo_coord_vars["longitude"] = Variable(
                dimensions=("values",),
                data=lons,
                attributes=COORD_ATTRS["longitude"].copy(),
            )
    return geo_dims, geo_shape, geo_coord_vars


def build_geography_coordinates(
    grib_index: GribIndex,
    first: SubmessageView,
    encode_cf: Sequence[str],
    errors: str,
    log: logging.Logger = LOG,
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, Variable]]:
    """Build CF geography dimensions, shape, and coordinate variables from ``grid_coordinates``."""
    geo_coord_vars: dict[str, Variable] = {}
    gcoords = grib_index.grid_coordinates(first.sub_index)
    kind = gcoords["kind"]
    grid_type = first.get("gridType", "unknown")

    if grid_type == "azimuth_range" or kind in ("azimuth_range", "radar"):
        n_points = int(first["numberOfPoints"])
        j_consec = int(first.get("jPointsAreConsecutive", 0))
        nr_raw = gcoords.get("nr", first.get("Nr", first.get("numberOfRadials")))
        nb_raw = gcoords.get("nb", first.get("Nb", first.get("numberOfDataBinsAlongRadials")))
        if (nr_raw is None or nb_raw is None) and "latitudes" in gcoords:
            lat_arr = np.asarray(gcoords["latitudes"], dtype=np.float64)
            if lat_arr.ndim == 2:
                nr_raw, nb_raw = (lat_arr.shape[1], lat_arr.shape[0]) if j_consec else lat_arr.shape
        if (
            "geography" in encode_cf
            and nr_raw is not None
            and nb_raw is not None
            and int(nr_raw) * int(nb_raw) == n_points
        ):
            nr, nb = int(nr_raw), int(nb_raw)
            if j_consec:
                geo_dims: tuple[str, ...] = ("bin", "radial")
                geo_shape: tuple[int, ...] = (nb, nr)
            else:
                geo_dims = ("radial", "bin")
                geo_shape = (nr, nb)
            geo_coord_vars["azimuth"] = Variable(
                dimensions=("radial",),
                data=_extract_azimuth_array(gcoords, first, nr),
                attributes=COORD_ATTRS["azimuth"].copy(),
            )
            geo_coord_vars["range"] = Variable(
                dimensions=("bin",),
                data=_extract_range_array(gcoords, first, nb),
                attributes=COORD_ATTRS["range"].copy(),
            )
            if "latitudes" in gcoords and "longitudes" in gcoords:
                geo_coord_vars["latitude"] = Variable(
                    dimensions=geo_dims,
                    data=np.asarray(gcoords["latitudes"], dtype=np.float64).reshape(geo_shape),
                    attributes=COORD_ATTRS["latitude"].copy(),
                )
                geo_coord_vars["longitude"] = Variable(
                    dimensions=geo_dims,
                    data=np.asarray(gcoords["longitudes"], dtype=np.float64).reshape(geo_shape),
                    attributes=COORD_ATTRS["longitude"].copy(),
                )
        else:
            geo_dims = ("values",)
            geo_shape = (n_points,)
            if "latitudes" in gcoords and "longitudes" in gcoords:
                geo_coord_vars["latitude"] = Variable(
                    dimensions=("values",),
                    data=np.asarray(gcoords["latitudes"], dtype=np.float64).ravel(),
                    attributes=COORD_ATTRS["latitude"].copy(),
                )
                geo_coord_vars["longitude"] = Variable(
                    dimensions=("values",),
                    data=np.asarray(gcoords["longitudes"], dtype=np.float64).ravel(),
                    attributes=COORD_ATTRS["longitude"].copy(),
                )
    elif grid_type == "cross_section" or kind == "cross_section":
        return _build_section_geo_coords(
            gcoords,
            first,
            encode_cf,
            n_points=int(first["numberOfPoints"]),
            nh_raw=gcoords.get("nh", first.get("numberOfHorizontalPoints", first.get("Ni"))),
            n2_raw=gcoords.get("nv", first.get("numberOfVerticalPoints", first.get("Nj"))),
            second_dim="vertical",
            second_keys=("vertical", "levels"),
        )
    elif grid_type in ("Hovmoller", "hovmoller") or kind in ("Hovmoller", "hovmoller"):
        return _build_section_geo_coords(
            gcoords,
            first,
            encode_cf,
            n_points=int(first["numberOfPoints"]),
            nh_raw=gcoords.get("nh", first.get("numberOfHorizontalPoints", first.get("Ni"))),
            n2_raw=gcoords.get("nt", first.get("numberOfTimeSteps", first.get("NT", first.get("Nj")))),
            second_dim="time_step",
            second_keys=("time_steps", "times"),
        )
    elif "geography" in encode_cf and kind == "regular_1d":
        latitudes = np.atleast_1d(np.asarray(gcoords["latitudes"], dtype=np.float64))
        longitudes = np.atleast_1d(np.asarray(gcoords["longitudes"], dtype=np.float64))
        ny = int(first.get("Ny", latitudes.size))
        nx = int(first.get("Nx", longitudes.size))
        if int(first.get("jPointsAreConsecutive", 0)):
            geo_dims = ("longitude", "latitude")
            geo_shape = (nx, ny)
        else:
            geo_dims = ("latitude", "longitude")
            geo_shape = (ny, nx)
        lat_attrs = COORD_ATTRS["latitude"].copy()
        if latitudes.size > 0 and latitudes[0] > latitudes[-1]:
            lat_attrs["stored_direction"] = "decreasing"
        geo_coord_vars["latitude"] = Variable(
            dimensions=("latitude",),
            data=latitudes,
            attributes=lat_attrs,
        )
        geo_coord_vars["longitude"] = Variable(
            dimensions=("longitude",),
            data=longitudes,
            attributes=COORD_ATTRS["longitude"].copy(),
        )
    elif "geography" in encode_cf and kind == "regular_2d":
        latitudes = np.asarray(gcoords["latitudes"], dtype=np.float64)
        longitudes = np.asarray(gcoords["longitudes"], dtype=np.float64)
        j_consec = int(first.get("jPointsAreConsecutive", 0))
        if latitudes.ndim == 2:
            shape_ny, shape_nx = (
                (latitudes.shape[1], latitudes.shape[0])
                if j_consec
                else (latitudes.shape[0], latitudes.shape[1])
            )
            ny = int(first.get("Ny", shape_ny))
            nx = int(first.get("Nx", shape_nx))
            if ny * nx != latitudes.size:
                ny, nx = shape_ny, shape_nx
        else:
            ny = int(first["Ny"])
            nx = int(first["Nx"])
        if j_consec:
            geo_dims = ("x", "y")
            geo_shape = (nx, ny)
        else:
            geo_dims = ("y", "x")
            geo_shape = (ny, nx)
        geo_coord_vars["latitude"] = Variable(
            dimensions=geo_dims,
            data=latitudes.reshape(geo_shape),
            attributes=COORD_ATTRS["latitude"].copy(),
        )
        geo_coord_vars["longitude"] = Variable(
            dimensions=geo_dims,
            data=longitudes.reshape(geo_shape),
            attributes=COORD_ATTRS["longitude"].copy(),
        )
    else:
        n_points = int(first["numberOfPoints"])
        geo_dims = ("values",)
        geo_shape = (n_points,)
        if kind in ("reduced_1d", "irregular_1d", "unstructured_1d", "triangular_1d") or (
            "latitudes" in gcoords
            and "longitudes" in gcoords
            and np.asarray(gcoords["latitudes"]).size == n_points
            and np.asarray(gcoords["longitudes"]).size == n_points
        ):
            geo_coord_vars["latitude"] = Variable(
                dimensions=("values",),
                data=np.asarray(gcoords["latitudes"], dtype=np.float64).ravel(),
                attributes=COORD_ATTRS["latitude"].copy(),
            )
            geo_coord_vars["longitude"] = Variable(
                dimensions=("values",),
                data=np.asarray(gcoords["longitudes"], dtype=np.float64).ravel(),
                attributes=COORD_ATTRS["longitude"].copy(),
            )
        elif "geography" not in encode_cf and kind in ("regular_1d", "regular_2d"):
            lats = np.asarray(gcoords["latitudes"], dtype=np.float64)
            lons = np.asarray(gcoords["longitudes"], dtype=np.float64)
            if kind == "regular_1d":
                if int(first.get("jPointsAreConsecutive", 0)):
                    lon2d, lat2d = np.meshgrid(lons, lats, indexing="ij")
                else:
                    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
                lats, lons = lat2d.ravel(), lon2d.ravel()
            else:
                lats, lons = lats.ravel(), lons.ravel()
            geo_coord_vars["latitude"] = Variable(
                dimensions=("values",),
                data=lats,
                attributes=COORD_ATTRS["latitude"].copy(),
            )
            geo_coord_vars["longitude"] = Variable(
                dimensions=("values",),
                data=lons,
                attributes=COORD_ATTRS["longitude"].copy(),
            )
        else:
            if errors != "ignore":
                log.warning("gribx provides no latitudes/longitudes for gridType=%r", grid_type)

    return geo_dims, geo_shape, geo_coord_vars


def encode_cf_first(
    data_var_attrs: dict[str, Any],
    encode_cf: Sequence[str] = ("parameter", "time"),
    time_dims: Sequence[str] = ("time", "step"),
) -> list[str]:
    """Populate CF parameter attributes and return ordered coordinate keys."""
    coords_map = ENSEMBLE_KEYS[:]
    param_id = data_var_attrs.get("GRIB_paramId", "undef")
    data_var_attrs["long_name"] = f"original GRIB paramId: {param_id}"
    data_var_attrs["units"] = "1"
    if "parameter" in encode_cf:
        if "GRIB_cfName" in data_var_attrs:
            data_var_attrs["standard_name"] = data_var_attrs["GRIB_cfName"]
        if "GRIB_name" in data_var_attrs:
            data_var_attrs["long_name"] = data_var_attrs["GRIB_name"]
        if "GRIB_units" in data_var_attrs:
            data_var_attrs["units"] = data_var_attrs["GRIB_units"]
    if "time" in encode_cf:
        coords_map.extend(time_dims)
    else:
        coords_map.extend(DATA_TIME_KEYS)
    coords_map.extend(VERTICAL_KEYS)
    coords_map.extend(SPECTRA_KEYS)
    return coords_map


def read_data_var_attrs(
    first: SubmessageView,
    extra_keys: list[str],
    *,
    required_keys: Iterable[str] = (),
    errors: str = "ignore",
    log: logging.Logger = LOG,
    missing_value_attr: str = "cfgrib",
) -> dict[str, Any]:
    """Read variable-level ``GRIB_*`` attributes from the first submessage."""
    attr_mode = _validate_missing_value_attr(missing_value_attr)
    required_set = set(required_keys)
    attributes: dict[str, Any] = {}
    for key in extra_keys:
        if key == "missingValue":
            if attr_mode == "cfgrib":
                # cfgrib overrides ecCodes' missingValue (9999.0) with float32 max on DataArray attrs
                # while low-level GribIndex metadata keeps 9999.0 for ecCodes parity.
                attributes["GRIB_missingValue"] = MISSING_VALUE_INDICATOR
            elif attr_mode == "nan":
                attributes["GRIB_missingValue"] = float("nan")
            else:
                raw_mv = first.get("missingValue")
                attributes["GRIB_missingValue"] = 9999.0 if raw_mv is None else float(raw_mv)
            continue
        try:
            value = first[key]
        except Exception:
            value = None
        if value is None:
            if key in required_set:
                if errors == "raise":
                    raise KeyError(f"Unrecognized GRIB read_key: {key!r}")
                if errors == "warn":
                    log.warning("Unrecognized GRIB read_key %r ignored", key)
            continue
        if isinstance(value, list):
            value = np.asarray(value)
        attributes["GRIB_" + key] = value
    return attributes


_MARS_META_KEYS: tuple[tuple[str, str], ...] = (
    ("localDefinitionNumber", "localDefinitionNumber"),
    ("marsClass", "class"),
    ("marsType", "type"),
    ("marsStream", "stream"),
    ("experimentVersionNumber", "expver"),
    ("marsDomain", "domain"),
)


def extract_mars_attributes(meta: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized Section 2 MARS attributes from a submessage metadata mapping."""
    out: dict[str, Any] = {}
    for canonical, alias in _MARS_META_KEYS:
        val = meta.get(canonical)
        if val is None:
            val = meta.get(alias)
        if val is not None and val not in ("undef", "unknown"):
            out[canonical] = val
    return out


def _clone_geo_coords(
    geo_coords: tuple[tuple[str, ...], tuple[int, ...], dict[str, Variable]],
) -> tuple[tuple[str, ...], tuple[int, ...], dict[str, Variable]]:
    geo_dims, geo_shape, geo_vars = geo_coords
    cloned = {
        k: Variable(dimensions=v.dimensions, data=v.data, attributes=v.attributes.copy())
        for k, v in geo_vars.items()
    }
    return geo_dims, geo_shape, cloned


_EXTRA_KEYS_BY_GRID_TYPE: dict[str, list[str]] = {}


def build_variable_components(
    index: GribFieldIndex,
    encode_cf: Sequence[str] = (),
    filter_by_keys: dict[str, Any] | None = None,
    log: logging.Logger = LOG,
    errors: str = "warn",
    squeeze: bool = True,
    read_keys: Iterable[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    coords_as_attributes: dict[str, str] | None = None,
    cache_geo_coords: bool = True,
    values_dtype: Any = DEFAULT_VALUES_DTYPE,
    fallback: str = "none",
    missing_value_attr: str = "cfgrib",
) -> tuple[dict[str, int], Variable, dict[str, Variable]]:
    """Build hypercube dimensions, lazy data Variable, and coordinate Variables for one paramId."""
    effective_dtype = resolve_values_dtype(values_dtype, index)
    fbk = filter_by_keys or {}
    extra_coords_map = extra_coords or {}
    coords_as_attrs = coords_as_attributes or {}

    data_var_attrs = enforce_unique_attributes(index, DATA_ATTRIBUTES_KEYS, fbk)
    grid_type = index.getone("gridType") if "gridType" in index else "unknown"
    enforce_unique_grid(index, grid_type, fbk)
    read_keys_tuple = tuple(read_keys)
    if not read_keys_tuple:
        extra_keys = _EXTRA_KEYS_BY_GRID_TYPE.get(grid_type)
        if extra_keys is None:
            extra_keys = sorted(set(EXTRA_DATA_ATTRIBUTES_KEYS) | set(GRID_TYPE_MAP.get(grid_type, ())))
            _EXTRA_KEYS_BY_GRID_TYPE[grid_type] = extra_keys
    else:
        extra_keys = sorted(
            set(read_keys_tuple) | set(EXTRA_DATA_ATTRIBUTES_KEYS) | set(GRID_TYPE_MAP.get(grid_type, ()))
        )
    first = index.first()
    extra_attrs = read_data_var_attrs(
        first,
        extra_keys,
        required_keys=read_keys_tuple,
        errors=errors,
        log=log,
        missing_value_attr=missing_value_attr,
    )
    data_var_attrs.update(extra_attrs)

    coords_map = encode_cf_first(data_var_attrs, encode_cf, time_dims)
    coord_name_key_map: dict[str, str] = {}
    coord_vars: dict[str, Variable] = {}

    for coord_key in coords_map:
        values = index.get(coord_key, [])
        if not values or (len(values) == 1 and values[0] == "undef"):
            log.debug("missing from GRIB stream: %r", coord_key)
            continue
        if "undef" in values and len(values) > 1:
            defined_vals = [v for v in values if v != "undef"]
            split_fbks: list[dict[str, Any]] = [{coord_key: "undef", **fbk}]
            if defined_vals:
                split_fbks.append(
                    {
                        coord_key: (defined_vals[0] if len(defined_vals) == 1 else defined_vals),
                        **fbk,
                    }
                )
            raise DatasetBuildError(
                f"mixed defined and undefined values for coordinate key {coord_key!r}",
                coord_key,
                split_fbks,
            )
        orig_name = coord_key.partition(":")[0]
        coord_name = orig_name
        if "vertical" in encode_cf and coord_name == "level" and "GRIB_typeOfLevel" in data_var_attrs:
            coord_name = data_var_attrs["GRIB_typeOfLevel"]
        if coord_name in coords_as_attrs and len(values) == 1:
            data_var_attrs[f"GRIB_{coord_name}"] = values
            continue
        coord_name_key_map[coord_name] = coord_key
        attributes: dict[str, Any] = {
            "long_name": f"original GRIB coordinate for key: {orig_name}({coord_name})",
            "units": "1",
        }
        attributes.update(COORD_ATTRS.get(coord_name, {}).copy())
        data = np.array(sorted(values, reverse=attributes.get("stored_direction") == "decreasing"))
        dimensions: tuple[str, ...] = (coord_name,)
        if squeeze and len(values) == 1:
            data = data[0]
            dimensions = ()
        coord_vars[coord_name] = Variable(dimensions=dimensions, data=data, attributes=attributes)

    header_dimensions = tuple(d for d, c in coord_vars.items() if not squeeze or c.data.size > 1)
    header_shape = tuple(int(coord_vars[d].data.size) for d in header_dimensions)

    gds_md5sum = index.get("md5GridSection")
    gds_md5 = normalize_usable_grid_md5(gds_md5sum[0]) if gds_md5sum and len(gds_md5sum) == 1 else None
    first_grid_type = first.get("gridType", grid_type)
    is_unstructured = grid_type in ("unstructured_grid", "triangular_grid") or first_grid_type in (
        "unstructured_grid",
        "triangular_grid",
    )
    if cache_geo_coords and not is_unstructured and gds_md5 is not None:
        cache_key = (
            gds_md5,
            tuple(encode_cf),
            int(first.get("jPointsAreConsecutive", 0)),
        )
        cached = GEOCACHE.get(cache_key)
        if cached is not None:
            geo_coords = _clone_geo_coords(cached)
        else:
            geo_coords = build_geography_coordinates(index.grib_index, first, encode_cf, errors, log)
            GEOCACHE[cache_key] = _clone_geo_coords(geo_coords)
    else:
        geo_coords = build_geography_coordinates(index.grib_index, first, encode_cf, errors, log)

    geo_dims, geo_shape, geo_coord_vars = geo_coords
    dimensions = header_dimensions + geo_dims
    shape = header_shape + geo_shape
    coord_vars.update(geo_coord_vars)

    offsets: dict[tuple[int, ...], list[int]] = {}
    header_value_index: dict[str, dict[Any, int]] = {}
    extra_coords_data: dict[str, dict[Any, Any]] = {name: {} for name in extra_coords_map}
    extra_dims = tuple(extra_coords_map.values())
    all_dims = tuple(dict.fromkeys(header_dimensions + extra_dims))

    for dim in all_dims:
        if np.isscalar(coord_vars[dim].data):
            header_value_index[dim] = {coord_vars[dim].data.item(): 0}
        else:
            header_value_index[dim] = {v: i for i, v in enumerate(coord_vars[dim].data.tolist())}

    key_to_col = index._key_to_col
    dim_col_indices = [
        col
        if (col := key_to_col.get(k := coord_name_key_map.get(dim, dim))) is not None
        else index.index_keys.index(k)
        for dim in all_dims
    ]
    dim_value_maps = [header_value_index[dim] for dim in all_dims]

    if not extra_coords_map:
        n_hdr = len(header_dimensions)
        if n_hdr == 0:
            offsets = {(): message_ids for _, message_ids in index.iter_index()}
        elif n_hdr == 1:
            c0 = dim_col_indices[0]
            m0 = dim_value_maps[0]
            offsets = {(m0[hv[c0]],): message_ids for hv, message_ids in index.iter_index()}
        elif n_hdr == 2:
            c0, c1 = dim_col_indices
            m0, m1 = dim_value_maps
            offsets = {(m0[hv[c0]], m1[hv[c1]]): message_ids for hv, message_ids in index.iter_index()}
        elif n_hdr == 3:
            c0, c1, c2 = dim_col_indices
            m0, m1, m2 = dim_value_maps
            offsets = {
                (m0[hv[c0]], m1[hv[c1]], m2[hv[c2]]): message_ids for hv, message_ids in index.iter_index()
            }
        else:
            col_map_pairs = tuple(zip(dim_col_indices, dim_value_maps))
            offsets = {
                tuple(val_map[hv[col_idx]] for col_idx, val_map in col_map_pairs): message_ids
                for hv, message_ids in index.iter_index()
            }
    else:
        dim_is_header = [dim in header_dimensions for dim in all_dims]
        dim_extra_checks = [
            [
                (
                    coord_name,
                    col
                    if (col := key_to_col.get(ck := coord_name_key_map.get(coord_name, coord_name)))
                    is not None
                    else index.index_keys.index(ck),
                )
                for coord_name, target_dim in extra_coords_map.items()
                if dim == target_dim
            ]
            for dim in all_dims
        ]
        for header_values, message_ids in index.iter_index():
            header_indexes: list[int] = []
            for dim, col_idx, is_hdr, extra_checks, val_map in zip(
                all_dims, dim_col_indices, dim_is_header, dim_extra_checks, dim_value_maps
            ):
                header_value = header_values[col_idx]
                if is_hdr:
                    header_indexes.append(val_map[header_value])
                for coord_name, coord_col_idx in extra_checks:
                    coord_value = header_values[coord_col_idx]
                    saved = extra_coords_data[coord_name].get(header_value, coord_value)
                    if saved != coord_value:
                        raise ValueError(
                            f"'{coord_name}' cannot be indexed by dimension '{dim}': \n"
                            f"found two '{coord_name}' distinct values ({saved}, {coord_value}) "
                            f"for '{dim}' value {header_value}."
                        )
                    extra_coords_data[coord_name][header_value] = coord_value
            offsets[tuple(header_indexes)] = message_ids

    on_disk_array = GribxOnDiskArray(
        index=index.grib_index,
        metas=index.metas,
        shape=shape,
        field_id_index=offsets,
        geo_ndim=len(geo_dims),
        dtype=effective_dtype,
        fallback=fallback,
        source_spec=index._source_spec,
    )

    if "time" in coord_vars and "step" in coord_vars:
        valid_dims, valid_data = build_valid_time(coord_vars["time"].data, coord_vars["step"].data)
        coord_vars["valid_time"] = Variable(
            dimensions=valid_dims,
            data=valid_data,
            attributes=COORD_ATTRS["valid_time"].copy(),
        )

    for coord_name, target_dim in extra_coords_map.items():
        dim_data = coord_vars[target_dim].data
        coord_map = extra_coords_data[coord_name]
        if target_dim not in header_dimensions:
            ordered_vals = (
                [coord_map[np.asarray(dim_data).item()]]
                if np.isscalar(dim_data)
                else [coord_map[v] for v in dim_data.tolist()]
            )
            coord_dims: tuple[str, ...] = ()
            coord_data = np.array(ordered_vals).reshape(())
        else:
            coord_dims = (target_dim,)
            coord_data = np.array([coord_map[v] for v in dim_data.tolist()])
        coord_vars[coord_name] = Variable(
            dimensions=coord_dims,
            data=coord_data,
            attributes=COORD_ATTRS.get(coord_name, {}).copy(),
        )

    data_var_attrs["coordinates"] = " ".join(coord_vars.keys())
    data_var = Variable(dimensions=dimensions, data=on_disk_array, attributes=data_var_attrs)
    dims = {d: s for d, s in zip(dimensions, shape)}
    return dims, data_var, coord_vars


def dict_merge(master: dict[str, Any], update: Mapping[str, Any]) -> None:
    """Merge variable/dimension dicts, raising ``DatasetBuildError`` on conflicting values."""
    for key, value in update.items():
        if key not in master:
            master[key] = value
        elif master[key] == value:
            pass
        else:
            raise DatasetBuildError(
                f"key present and new value is different: key={key!r} value={master[key]!r} new_value={value!r}"
            )


def build_dataset_attributes(
    index: GribFieldIndex,
    filter_by_keys: dict[str, Any],
    encoding: dict[str, Any],
) -> dict[str, Any]:
    """Build CF global dataset attributes."""
    attributes = enforce_unique_attributes(index, GLOBAL_ATTRIBUTES_KEYS, filter_by_keys)
    attributes["Conventions"] = "CF-1.7"
    if "GRIB_centreDescription" in attributes:
        attributes["institution"] = attributes["GRIB_centreDescription"]
    timestamp = datetime.datetime.now().isoformat().partition(".")[0][:16]
    attributes["history"] = (
        f"{timestamp} GRIB to CDM+CF via gribx-{__version__} with {json.dumps(encoding, default=repr)}"
    )
    return attributes


def build_dataset_components(
    index: GribFieldIndex,
    errors: str = "warn",
    encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
    squeeze: bool = True,
    log: logging.Logger | None = LOG,
    read_keys: Iterable[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    coords_as_attributes: dict[str, str] | None = None,
    cache_geo_coords: bool = True,
    values_dtype: Any = DEFAULT_VALUES_DTYPE,
    fallback: str = "none",
    disambiguate_unknown: bool = False,
    missing_value_attr: str = "cfgrib",
) -> tuple[dict[str, int], dict[str, Variable], dict[str, Any], dict[str, Any]]:
    """Build full hypercube components across all ``paramId`` values in ``index``."""
    _validate_missing_value_attr(missing_value_attr)
    resolved_log = LOG if log is None else log
    if _is_auto_values_dtype(values_dtype):
        pass
    else:
        resolve_values_dtype(values_dtype)
    dimensions: dict[str, int] = {}
    variables: dict[str, Variable] = {}
    filter_by_keys = index.filter_by_keys
    read_keys_list = list(read_keys)

    if errors != "ignore" and not set(time_dims).issubset(ALL_REF_TIME_KEYS):
        resolved_log.warning(
            "Not all time_dimensions are recognised, those which are not in the following list will not "
            "be decoded as datetime objects:\n%s",
            ALL_REF_TIME_KEYS,
        )

    var_groups = _partition_variable_groups(index, disambiguate_unknown=disambiguate_unknown)
    for param_id, var_index, disambig_name in var_groups:
        try:
            dims, data_var, coord_vars = build_variable_components(
                var_index,
                encode_cf=encode_cf,
                filter_by_keys=filter_by_keys,
                log=resolved_log,
                errors=errors,
                squeeze=squeeze,
                read_keys=read_keys_list,
                time_dims=time_dims,
                extra_coords=extra_coords,
                coords_as_attributes=coords_as_attributes,
                cache_geo_coords=cache_geo_coords,
                values_dtype=values_dtype,
                fallback=fallback,
                missing_value_attr=missing_value_attr,
            )
        except DatasetBuildError as ex:
            if len(ex.args) < 2:
                raise
            key = ex.args[1]
            error_message = "multiple values for unique key, try re-open the file with one of:"
            values = index.get(key)
            if values is not None:
                if len(ex.args) >= 3 and key not in HASH_KEYS and "undef" in values and len(values) > 1:
                    defined_vals = [v for v in values if v != "undef"]
                    grouped_vals: list[Any] = ["undef"]
                    if defined_vals:
                        grouped_vals.append(defined_vals[0] if len(defined_vals) == 1 else defined_vals)
                else:
                    grouped_vals = list(values)
                fbks = []
                for value in grouped_vals:
                    fbk = _with_split_key(filter_by_keys, key, value)
                    fbks.append(fbk)
                    error_message += f"\n    filter_by_keys={fbk!r}"
            elif len(ex.args) >= 3 and ex.args[2]:
                if len(var_groups) > 1:
                    all_vals = _distinct_non_indexed_values(index, key)
                    fbks = [_with_split_key(filter_by_keys, key, value) for value in all_vals]
                else:
                    fbks = [
                        _with_split_key(filter_by_keys, key, raw_fbk[key])
                        if isinstance(raw_fbk, Mapping) and key in raw_fbk
                        else dict(raw_fbk)
                        for raw_fbk in ex.args[2]
                    ]
                for fbk in fbks:
                    error_message += f"\n    filter_by_keys={fbk!r}"
            else:
                raise
            error_message += (
                "\nOr load all hypercubes at once with `gribx.open_datasets(...)` "
                "or `gribx.open_datatree(...)`."
            )
            raise DatasetBuildError(error_message, key, fbks)

        short_name = data_var.attributes.get("GRIB_shortName", f"paramId_{param_id}")
        var_name = data_var.attributes.get("GRIB_cfVarName", "unknown")
        if "parameter" in encode_cf and var_name not in ("undef", "unknown"):
            short_name = var_name
        elif disambiguate_unknown and disambig_name and short_name in ("unknown", "undef"):
            short_name = disambig_name
        if disambiguate_unknown and short_name in variables:
            base_candidate = f"{short_name}_p{param_id}"
            candidate = base_candidate
            suffix_idx = 2
            while candidate in variables:
                candidate = f"{base_candidate}_{suffix_idx}"
                suffix_idx += 1
            short_name = candidate
        try:
            dict_merge(variables, coord_vars)
            dict_merge(variables, {short_name: data_var})
            dict_merge(dimensions, dims)
        except ValueError:
            if errors == "ignore":
                pass
            elif errors == "raise":
                raise
            else:
                resolved_log.exception("skipping variable: paramId==%r shortName=%r", param_id, short_name)

    encoding = {
        "source": index.source(),
        "filter_by_keys": filter_by_keys,
        "encode_cf": encode_cf,
    }
    attributes = build_dataset_attributes(index, filter_by_keys, encoding)
    return dimensions, variables, attributes, encoding


@dataclass
class Dataset:
    """In-memory CF dataset representation ready for ``GribxDataStore``."""

    dimensions: dict[str, int]
    variables: dict[str, Variable]
    attributes: dict[str, Any]
    encoding: dict[str, Any]
    _grib_index: GribIndex | None = field(default=None, repr=False, compare=False)

    @property
    def sizes(self) -> dict[str, int]:
        """Read-only mapping of dimension names to lengths (parity with ``xarray.Dataset.sizes``)."""
        return dict(self.dimensions)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "variables": self.variables,
            "attributes": self.attributes,
            "encoding": self.encoding,
            "_grib_index": None,
        }

    def _resolve_grib_index(self) -> GribIndex:
        if self._grib_index is not None:
            return self._grib_index
        for var in self.variables.values():
            if isinstance(var.data, GribxOnDiskArray):
                idx = var.data.index
                self._grib_index = idx
                return idx
        raise RuntimeError("Dataset has no underlying GribIndex for metadata inspection")

    def grid_spec(self, index: int = 0, include_coords: bool = False) -> dict[str, Any]:
        """Return pure-Python structured grid metadata for submessage ``index``."""
        return self._resolve_grib_index().grid_spec(index, include_coords=include_coords)

    def vertical_coords(
        self,
        index: int | None = None,
        filter_by_keys: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return pure-Python vertical coordinate metadata (including ``ak``/``bk`` when present)."""
        return self._resolve_grib_index().vertical_coords(
            index=index,
            filter_by_keys=filter_by_keys,
        )

    def mars_attributes(self, index: int = 0) -> dict[str, Any]:
        """Return normalized Section 2 MARS attributes for submessage ``index``."""
        return extract_mars_attributes(self._resolve_grib_index().meta_one(index))


def _canonicalize_index_key(raw_key: str) -> str:
    base, _, cast = raw_key.partition(":")
    if base == "levelist":
        return f"level:{cast}" if cast else "level:float"
    if base == "levtype":
        return f"typeOfLevel:{cast}" if cast else "typeOfLevel"
    if base == "date":
        return f"dataDate:{cast}" if cast else "dataDate"
    if base == "param":
        return f"shortName:{cast}" if cast else "shortName"
    return raw_key


_DEFAULT_INDEX_KEYS: tuple[str, ...] = tuple(sorted(set(INDEX_KEYS) | {"time", "step"}))


def compute_index_keys(
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: Mapping[str, str] | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
) -> list[str]:
    """Compute sorted union of header/time/filter index keys."""
    if not extra_coords and not filter_by_keys and tuple(time_dims) == ("time", "step"):
        return list(_DEFAULT_INDEX_KEYS)
    fbk_keys = {_canonicalize_index_key(k) for k in (filter_by_keys or {})}
    return sorted(set(INDEX_KEYS) | fbk_keys | set(time_dims) | set(extra_coords or {}))


_INDEX_CACHE_MAXSIZE = 8
_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: OrderedDict[tuple[Any, ...], GribIndex] = OrderedDict()


def clear_index_cache() -> None:
    """Clear the bounded in-memory ``GribIndex`` LRU cache."""
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE.clear()


def coerce_grib_source(
    source: Any,
) -> tuple[str | None, bytes | memoryview | None, str]:
    """Classify a GRIB source into ``(path_str, raw_bytes, display_label)``."""
    if isinstance(source, (bytes, memoryview)):
        return None, source, "<bytes>"
    if isinstance(source, bytearray):
        return None, bytes(source), "<bytes>"
    if isinstance(source, io.BytesIO):
        if source.closed:
            raise ValueError("I/O operation on closed file.")
        raw = source.getvalue() if source.tell() == 0 else source.read()
        return None, raw, "<BytesIO>"
    read_fn = getattr(source, "read", None)
    if callable(read_fn):
        raw = read_fn()
        if isinstance(raw, (bytearray, memoryview)):
            raw = bytes(raw)
        if not isinstance(raw, bytes):
            raise TypeError(f"file-like GRIB source read() must return bytes, got {type(raw).__name__}")
        name = getattr(source, "name", None)
        label = str(name) if isinstance(name, (str, os.PathLike)) else "<file-like>"
        return None, raw, label
    path_str = os.fspath(source)
    return path_str, None, path_str


def _is_rust_open_filter_value(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (str, int, float)):
        return True
    if isinstance(val, (list, tuple)) and val:
        return all(isinstance(item, (str, int, float)) and not isinstance(item, bool) for item in val)
    return False


def _rust_pushdown_filter_or_none(fbk: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not fbk or _has_sequence_filter_key(fbk):
        return None
    if all(_is_rust_open_filter_value(v) for v in fbk.values()):
        return dict(fbk)
    return None


def _open_grib_index_with_status(
    path: Any,
    *,
    read_keys: Iterable[str] = (),
    errors: str = "warn",
    grib_errors: str | None = None,
    log: logging.Logger | None = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    filter_by_keys: Mapping[str, Any] | None = None,
) -> tuple[GribIndex, bool]:
    """Open a GRIB source via ``GribIndex``, returning ``(index, is_partial_filtered)``."""
    read_pv = "pv" in set(read_keys)
    defs_list = list(definitions_path) if definitions_path is not None else None
    resolved_grib_errors = _resolve_grib_errors(grib_errors, errors)
    skip_corrupted = resolved_grib_errors != "raise"
    fbk = _rust_pushdown_filter_or_none(filter_by_keys)

    if isinstance(path, (list, tuple)):
        path_str: str | None = None
        raw_bytes: bytes | memoryview | None = None
        raw_chunks: Sequence[bytes | bytearray | memoryview] | None = path
        source_label = "<chunks>"
    else:
        path_str, raw_bytes, source_label = coerce_grib_source(path)
        raw_chunks = None

    cache_key: tuple[Any, ...] | None = None
    idx: GribIndex | None = None
    from_cache = False
    is_partial_filtered = False
    if cache_index and path_str is not None:
        try:
            st = os.stat(path_str)
            cache_key = (
                os.path.realpath(path_str),
                st.st_mtime_ns,
                st.st_size,
                read_pv,
                prefer_local,
                tuple(defs_list or ()),
                skip_corrupted,
            )
        except OSError:
            cache_key = None

    # Always check the full unfiltered LRU cache first before doing a filtered open.
    if cache_key is not None:
        with _INDEX_CACHE_LOCK:
            cached = _INDEX_CACHE.get(cache_key)
            if cached is not None:
                _INDEX_CACHE.move_to_end(cache_key)
                idx = cached
                from_cache = True

    if idx is None:
        if raw_chunks is not None:
            idx = GribIndex.from_chunks(
                raw_chunks,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                read_pv=read_pv,
                skip_corrupted=skip_corrupted,
                filter_by_keys=fbk,
            )
        elif raw_bytes is not None:
            idx = GribIndex.from_bytes(
                raw_bytes,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                read_pv=read_pv,
                skip_corrupted=skip_corrupted,
                filter_by_keys=fbk,
            )
        else:
            assert path_str is not None
            idx = GribIndex.open(
                path_str,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                read_pv=read_pv,
                skip_corrupted=skip_corrupted,
                filter_by_keys=fbk,
            )
        is_partial_filtered = bool(fbk)

    _handle_skipped_offsets(
        idx,
        source_label=source_label,
        grib_errors=resolved_grib_errors,
        log=log,
    )

    if not is_partial_filtered and len(idx) == 0:
        raise EOFError(f"No valid GRIB message found: {source_label!r}")

    # Never store a partial filtered GribIndex into the unfiltered _INDEX_CACHE slot.
    if cache_key is not None and not from_cache and not is_partial_filtered:
        with _INDEX_CACHE_LOCK:
            _INDEX_CACHE[cache_key] = idx
            _INDEX_CACHE.move_to_end(cache_key)
            while len(_INDEX_CACHE) > _INDEX_CACHE_MAXSIZE:
                _INDEX_CACHE.popitem(last=False)
    return idx, is_partial_filtered


def open_grib_index(
    path: Any,
    *,
    read_keys: Iterable[str] = (),
    errors: str = "warn",
    grib_errors: str | None = None,
    log: logging.Logger | None = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    filter_by_keys: Mapping[str, Any] | None = None,
) -> GribIndex:
    """Open a GRIB file, ``bytes`` buffer, chunk sequence, or file-like stream via ``GribIndex``."""
    idx, _ = _open_grib_index_with_status(
        path,
        read_keys=read_keys,
        errors=errors,
        grib_errors=grib_errors,
        log=log,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=cache_index,
        filter_by_keys=filter_by_keys,
    )
    return idx


def open_from_index(
    index: GribFieldIndex,
    read_keys: Sequence[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    log: logging.Logger | None = None,
    **kwargs: Any,
) -> Dataset:
    """Build a ``Dataset`` from a ``GribFieldIndex``."""
    dimensions, variables, attributes, encoding = build_dataset_components(
        index,
        read_keys=read_keys,
        time_dims=time_dims,
        extra_coords=extra_coords,
        log=LOG if log is None else log,
        **kwargs,
    )
    return Dataset(dimensions, variables, attributes, encoding, _grib_index=index.grib_index)


def open_file(
    path: Any,
    errors: str = "warn",
    indexpath: str = "",
    filter_by_keys: dict[str, Any] | None = None,
    read_keys: Iterable[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    ignore_keys: Iterable[str] = (),
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    grib_index: GribIndex | None = None,
    _is_partial_filtered: bool = False,
    grib_errors: str | None = None,
    log: logging.Logger | None = None,
    **kwargs: Any,
) -> Dataset:
    """Open a GRIB file, ``bytes`` buffer, or file-like stream as a ``gribx.hypercube.Dataset``."""
    _ = indexpath  # Accepted for cfgrib API parity; gribx never writes .idx files.
    resolved_grib_errors = _resolve_grib_errors(grib_errors, errors)
    source_label = source_display_label(path)
    read_keys_list = list(read_keys)
    fbk = dict(filter_by_keys or {})
    time_dims_tuple = tuple(time_dims)
    is_partial_filtered = _is_partial_filtered
    if grib_index is None:
        grib_index, is_partial_filtered = _open_grib_index_with_status(
            path,
            read_keys=read_keys_list,
            errors=errors,
            grib_errors=resolved_grib_errors,
            log=log,
            prefer_local=prefer_local,
            definitions_path=defs_list_or_none(definitions_path),
            cache_index=cache_index,
            filter_by_keys=fbk or None,
        )
    source_spec = _build_source_spec(
        path,
        read_keys=read_keys_list,
        errors=errors,
        grib_errors=resolved_grib_errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        filter_by_keys=fbk if is_partial_filtered else None,
    )
    ignored = set(ignore_keys)
    index_keys = [k for k in compute_index_keys(time_dims_tuple, extra_coords, fbk) if k not in ignored]
    filtered = GribFieldIndex.from_grib_index(
        grib_index,
        source_label,
        index_keys,
        filter_by_keys=fbk,
        source_spec=source_spec,
    )
    return open_from_index(
        filtered,
        read_keys=read_keys_list,
        time_dims=time_dims_tuple,
        extra_coords=extra_coords,
        errors=errors,
        log=log,
        **kwargs,
    )


def _fieldset_item_to_bytes(item: Any, definitions_path: Sequence[str] | None = None) -> bytes:
    """Convert one fieldset entry (raw GRIB bytes, Field/message wrapper, or field dict) to GRIB bytes."""
    if isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    raw_fn = getattr(item, "raw_message_bytes", None)
    if callable(raw_fn):
        raw = raw_fn()
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw)
        raise TypeError(
            f"raw_message_bytes() on {type(item).__name__} must return bytes-like, got {type(raw).__name__}"
        )
    msg_fn = getattr(item, "message", None)
    if callable(msg_fn):
        raw = msg_fn()
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw)
        if not isinstance(item, Mapping):
            raise TypeError(
                f"message() on {type(item).__name__} must return bytes-like, got {type(raw).__name__}"
            )
    if isinstance(item, Mapping):
        for raw_key in ("message", "raw", "bytes"):
            if raw_key in item and isinstance(item[raw_key], (bytes, bytearray, memoryview)):
                return bytes(item[raw_key])
        if "values" in item:
            from .writer import encode_grib2

            meta = {k: v for k, v in item.items() if k != "values"}
            if definitions_path is not None and "definitions_path" not in meta:
                meta["definitions_path"] = definitions_path
            return encode_grib2(item["values"], **meta)
    raise TypeError(
        f"unsupported fieldset entry {type(item).__name__}; expected GRIB bytes or Mapping with 'values'/'message'"
    )


def _fieldset_to_chunks(
    fieldset: Any,
    definitions_path: Sequence[str] | None = None,
) -> list[bytes]:
    """Normalize a fieldset (single Field/message wrapper, Mapping, or Iterable) into GRIB byte chunks."""
    if isinstance(fieldset, (bytes, bytearray, memoryview)):
        raw = bytes(fieldset)
        if not raw:
            raise EOFError("No valid GRIB message found: '<fieldset>'")
        return [raw]
    if callable(getattr(fieldset, "raw_message_bytes", None)):
        return [_fieldset_item_to_bytes(fieldset, definitions_path=definitions_path)]
    if isinstance(fieldset, Mapping):
        items: Iterable[Any] = fieldset.values()
    elif isinstance(fieldset, Iterable) and not isinstance(fieldset, (str, bytes, bytearray, memoryview)):
        items = fieldset
    elif callable(getattr(fieldset, "message", None)):
        return [_fieldset_item_to_bytes(fieldset, definitions_path=definitions_path)]
    else:
        raise TypeError(
            f"unsupported fieldset {type(fieldset).__name__}; expected FieldList, Field, Mapping, or Iterable"
        )
    chunks = [_fieldset_item_to_bytes(item, definitions_path=definitions_path) for item in items]
    if not chunks:
        raise EOFError("No valid GRIB message found: '<fieldset>'")
    return chunks


def open_fieldset(
    fieldset: Any,
    indexpath: str | None = None,
    filter_by_keys: dict[str, Any] | None = None,
    read_keys: Iterable[str] = (),
    ignore_keys: Iterable[str] = (),
    time_dims: Sequence[str] = ("time", "step"),
    extra_coords: dict[str, str] | None = None,
    errors: str = "warn",
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    cache_index: bool = True,
    **kwargs: Any,
) -> Dataset:
    """Build a ``gribx.hypercube.Dataset`` from a mapping or iterable of GRIB fields/messages."""
    _ = indexpath  # Accepted for cfgrib API parity; gribx never writes .idx files.
    if isinstance(fieldset, (bytes, bytearray, memoryview)):
        source: Any = fieldset if isinstance(fieldset, (bytes, memoryview)) else bytes(fieldset)
    else:
        source = _fieldset_to_chunks(fieldset, definitions_path=definitions_path)

    return open_file(
        source,
        errors=errors,
        filter_by_keys=filter_by_keys,
        read_keys=read_keys,
        time_dims=time_dims,
        extra_coords=extra_coords,
        ignore_keys=ignore_keys,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=cache_index,
        **kwargs,
    )


def _nearest_grid_point_indices(
    gcoords: Mapping[str, Any],
    q_lats: np.ndarray,
    q_lons: np.ndarray,
    *,
    j_points_are_consecutive: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map query ``(lat, lon)`` coordinates to nearest flat grid-point indices."""
    kind = gcoords.get("kind")
    if kind not in (
        "regular_1d",
        "regular_2d",
        "reduced_1d",
        "azimuth_range",
        "irregular_1d",
        "unstructured_1d",
        "triangular_1d",
    ):
        raise ValueError(f"extract_points does not support grid coordinate kind {kind!r}")

    q_lats = np.asarray(q_lats, dtype=np.float64).ravel()
    q_lons = np.asarray(q_lons, dtype=np.float64).ravel()
    if q_lats.size != q_lons.size:
        raise ValueError(
            f"query latitude and longitude arrays must have the same size, got {q_lats.size} and {q_lons.size}"
        )

    n_q = int(q_lats.size)
    if n_q == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    if not np.all(np.isfinite(q_lats)) or not np.all(np.isfinite(q_lons)):
        raise ValueError("query latitude and longitude values must be finite")

    if kind == "regular_1d":
        grid_lats = np.asarray(gcoords["latitudes"], dtype=np.float64).ravel()
        grid_lons = np.asarray(gcoords["longitudes"], dtype=np.float64).ravel()
        ny = int(grid_lats.size)
        nx = int(grid_lons.size)
        if ny == 0 or nx == 0:
            raise ValueError("grid has zero points")
        finite_lats = np.isfinite(grid_lats)
        finite_lons = np.isfinite(grid_lons)
        if not np.any(finite_lats) or not np.any(finite_lons):
            raise ValueError("grid has zero finite coordinates")
        j_consec = (
            bool(int(gcoords.get("jPointsAreConsecutive", 0)))
            if j_points_are_consecutive is None
            else bool(j_points_are_consecutive)
        )
        all_lons_finite = bool(np.all(finite_lons))
        lons_work = grid_lons if all_lons_finite else np.where(finite_lons, grid_lons, np.nan)
        dlon = ((lons_work[None, :] - q_lons[:, None] + 180.0) % 360.0) - 180.0
        i_best = np.argmin(np.abs(dlon), axis=1) if all_lons_finite else np.nanargmin(np.abs(dlon), axis=1)

        all_lats_finite = bool(np.all(finite_lats))
        lats_work = grid_lats if all_lats_finite else np.where(finite_lats, grid_lats, np.nan)
        qlat_rad = np.deg2rad(q_lats)[:, None]
        qlon_rad = np.deg2rad(q_lons)[:, None]
        glat_rad = np.deg2rad(lats_work)[None, :]
        blon_rad = np.deg2rad(grid_lons[i_best])[:, None]
        cos_dist = np.sin(glat_rad) * np.sin(qlat_rad) + np.cos(glat_rad) * np.cos(qlat_rad) * np.cos(
            blon_rad - qlon_rad
        )
        j_best = np.argmax(cos_dist, axis=1) if all_lats_finite else np.nanargmax(cos_dist, axis=1)
        if j_consec:
            flat_indices = (i_best * ny + j_best).astype(np.int64)
        else:
            flat_indices = (j_best * nx + i_best).astype(np.int64)
        return flat_indices, grid_lats[j_best], grid_lons[i_best]

    grid_lats = np.asarray(gcoords["latitudes"], dtype=np.float64).ravel()
    grid_lons = np.asarray(gcoords["longitudes"], dtype=np.float64).ravel()
    if grid_lats.size != grid_lons.size:
        raise ValueError(
            f"grid latitude and longitude arrays must have the same size, got {grid_lats.size} and {grid_lons.size}"
        )
    n_grid = int(grid_lats.size)
    if n_grid == 0:
        raise ValueError("grid has zero points")

    q_lat_r = np.deg2rad(q_lats)
    q_lon_r = np.deg2rad(q_lons)
    q_xyz = np.stack(
        [
            np.cos(q_lat_r) * np.cos(q_lon_r),
            np.cos(q_lat_r) * np.sin(q_lon_r),
            np.sin(q_lat_r),
        ],
        axis=1,
    )

    best_idx = np.full(n_q, -1, dtype=np.int64)
    best_dot = np.full(n_q, -2.0, dtype=np.float64)
    found_any = False
    chunk_size = 262144
    for start in range(0, n_grid, chunk_size):
        end = min(start + chunk_size, n_grid)
        c_lats = grid_lats[start:end]
        c_lons = grid_lons[start:end]
        finite = np.isfinite(c_lats) & np.isfinite(c_lons)
        if not np.any(finite):
            continue
        found_any = True
        if not np.all(finite):
            valid_pos = np.flatnonzero(finite)
            c_lats = c_lats[valid_pos]
            c_lons = c_lons[valid_pos]
        else:
            valid_pos = None
        g_lat_r = np.deg2rad(c_lats)
        g_lon_r = np.deg2rad(c_lons)
        g_xyz = np.stack(
            [
                np.cos(g_lat_r) * np.cos(g_lon_r),
                np.cos(g_lat_r) * np.sin(g_lon_r),
                np.sin(g_lat_r),
            ],
            axis=0,
        )
        dots = q_xyz @ g_xyz
        local_best = np.argmax(dots, axis=1)
        local_val = dots[np.arange(n_q), local_best]
        improved = local_val > best_dot
        best_dot[improved] = local_val[improved]
        if valid_pos is not None:
            best_idx[improved] = start + valid_pos[local_best[improved]]
        else:
            best_idx[improved] = start + local_best[improved]

    if not found_any:
        raise ValueError("grid has zero finite coordinates")

    return best_idx, grid_lats[best_idx], grid_lons[best_idx]


def _resolve_grib_index_source(
    source: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None,
    read_keys_list: list[str],
    ignore_keys: Iterable[str],
    time_dims_tuple: tuple[str, ...],
    extra_coords: dict[str, str] | None,
    errors: str,
    prefer_local: bool,
    definitions_path: Sequence[str] | None,
    cache_index: bool,
    index_wrapper: Callable[[GribIndex], Any] | None = None,
) -> tuple[GribIndex, str, GribFieldIndex]:
    """Open or reuse a ``GribIndex`` and resolve a filtered ``GribFieldIndex``."""
    fbk = dict(filter_by_keys or {})
    is_partial_filtered = False
    if isinstance(source, GribIndex):
        grib_index = source
        source_label = "<GribIndex>"
    else:
        source_label = source_display_label(source)
        grib_index, is_partial_filtered = _open_grib_index_with_status(
            source,
            read_keys=read_keys_list,
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=defs_list_or_none(definitions_path),
            cache_index=cache_index,
            filter_by_keys=fbk or None,
        )
    source_spec = _build_source_spec(
        source,
        read_keys=read_keys_list,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        filter_by_keys=fbk if is_partial_filtered else None,
    )

    ignored = set(ignore_keys)
    index_keys = [k for k in compute_index_keys(time_dims_tuple, extra_coords, fbk) if k not in ignored]
    wrapped_index = index_wrapper(grib_index) if index_wrapper is not None else grib_index
    filtered = GribFieldIndex.from_grib_index(
        wrapped_index,
        source_label,
        index_keys,
        filter_by_keys=fbk,
        source_spec=source_spec,
    )
    if not filtered.field_ids_index:
        raise ValueError(f"no GRIB messages matched filter_by_keys={fbk!r}")
    return grib_index, source_label, filtered


def extract_points(
    source: Any,
    lats: Any,
    lons: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    method: str = "nearest",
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
) -> Any:
    """Extract nearest-grid-point time/level series from a GRIB source via ``GribIndex.extract_points``."""
    import xarray as xr

    if method != "nearest":
        raise ValueError(f"unsupported extraction method {method!r}, expected 'nearest'")

    np_dtype = np.dtype(dtype)
    if np_dtype == np.dtype("float64"):
        dtype_str = "float64"
    elif np_dtype == np.dtype("float32"):
        dtype_str = "float32"
    else:
        raise ValueError(f"unsupported dtype {dtype!r}, expected float32 or float64")

    lats_arr = np.atleast_1d(np.asarray(lats, dtype=np.float64))
    lons_arr = np.atleast_1d(np.asarray(lons, dtype=np.float64))
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(f"lats shape {lats_arr.shape} must match lons shape {lons_arr.shape}")
    q_lats = lats_arr.ravel()
    q_lons = lons_arr.ravel()
    if not np.all(np.isfinite(q_lats)) or not np.all(np.isfinite(q_lons)):
        raise ValueError("query latitude and longitude values must be finite")
    n_pts = int(q_lats.size)

    read_keys_list = list(read_keys)
    time_dims_tuple = tuple(time_dims)
    grib_index, _, filtered = _resolve_grib_index_source(
        source,
        filter_by_keys=filter_by_keys,
        read_keys_list=read_keys_list,
        ignore_keys=ignore_keys,
        time_dims_tuple=time_dims_tuple,
        extra_coords=extra_coords,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=cache_index,
    )
    _, variables, attributes, encoding = build_dataset_components(
        filtered,
        errors=errors,
        encode_cf=encode_cf,
        squeeze=squeeze,
        read_keys=read_keys_list,
        time_dims=time_dims_tuple,
        extra_coords=extra_coords,
        values_dtype=np_dtype,
    )

    first_idx = filtered.first_index()
    gcoords = grib_index.grid_coordinates(first_idx)
    j_consec = bool(int(filtered.first().get("jPointsAreConsecutive", 0)))
    flat_indices, nearest_lats, nearest_lons = _nearest_grid_point_indices(
        gcoords, q_lats, q_lons, j_points_are_consecutive=j_consec
    )

    xr_vars: dict[str, xr.Variable] = {}
    for vname, var in variables.items():
        if vname in ("latitude", "longitude"):
            continue
        if isinstance(var.data, GribxOnDiskArray):
            arr_obj = var.data
            header_ndim = len(arr_obj.shape) - arr_obj.geo_ndim
            header_shape = arr_obj.shape[:header_ndim]
            alt_scan = arr_obj.geo_ndim == 2
            matched = sorted(
                ((hdr_idx, msg_ids[0]) for hdr_idx, msg_ids in arr_obj.field_id_index.items()),
                key=lambda pair: pair[0],
            )
            expected_fields = 1
            for d_len in header_shape:
                expected_fields *= d_len

            msg_indices = [m for _, m in matched]
            extracted = grib_index.extract_points(
                msg_indices,
                flat_indices,
                dtype=dtype_str,
                missing_value=float(missing_value),
                apply_alternative_row_scan=alt_scan,
            )
            if len(matched) == expected_fields:
                out_arr = extracted.reshape(header_shape + (n_pts,))
            else:
                out_arr = np.full(
                    header_shape + (n_pts,),
                    fill_value=missing_value,
                    dtype=np_dtype,
                )
                for row_pos, (hdr_idx, _) in enumerate(matched):
                    if hdr_idx:
                        out_arr[hdr_idx] = extracted[row_pos]
                    else:
                        out_arr[...] = extracted[row_pos]
            out_dims = var.dimensions[:header_ndim] + ("points",)
            xr_vars[vname] = xr.Variable(out_dims, out_arr, var.attributes.copy())
        else:
            xr_vars[vname] = xr.Variable(var.dimensions, var.data, var.attributes.copy())

    xr_vars["latitude"] = xr.Variable(("points",), nearest_lats, COORD_ATTRS["latitude"].copy())
    xr_vars["longitude"] = xr.Variable(("points",), nearest_lons, COORD_ATTRS["longitude"].copy())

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
    return ds
