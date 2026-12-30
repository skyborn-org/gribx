"""Opt-in SQLite-backed persistent directory catalog (``GribCatalog``) for multi-file GRIB queries."""

from __future__ import annotations

import datetime
import fnmatch
import glob
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from ._query_utils import split_top_level_commas as _split_top_level_commas

_SCHEMA_VERSION = 2
_DEFAULT_GRIB_EXTENSIONS = frozenset({".grib", ".grib1", ".grib2", ".grb", ".grb1", ".grb2"})
_DEFAULT_ARCHIVE_EXTENSIONS = (
    ".grib.gz",
    ".grib1.gz",
    ".grib2.gz",
    ".grb.gz",
    ".grb1.gz",
    ".grb2.gz",
    ".grib.zst",
    ".grib1.zst",
    ".grib2.zst",
    ".grb.zst",
    ".grb1.zst",
    ".grb2.zst",
    ".tar.gz",
    ".tgz",
    ".tar.zst",
    ".tzst",
    ".zip",
    ".tar",
)
_MAX_SQL_IN_EXPAND = 500
_LEVTYPE_ALIASES: dict[str, str] = {
    "pl": "isobaricInhPa",
    "sfc": "surface",
    "ml": "hybrid",
    "pt": "theta",
    "pv": "potentialVorticity",
}
_CANON_TO_LEVTYPE: dict[str, str] = {v: k for k, v in _LEVTYPE_ALIASES.items()}

_COLUMN_SPECS: dict[str, tuple[str, str]] = {
    "shortname": ("m.short_name", "str"),
    "short_name": ("m.short_name", "str"),
    "paramid": ("m.param_id", "int"),
    "param_id": ("m.param_id", "int"),
    "param": ("param", "param"),
    "date": ("m.data_date", "date"),
    "datadate": ("m.data_date", "date"),
    "data_date": ("m.data_date", "date"),
    "validitydate": ("m.validity_date", "date"),
    "validity_date": ("m.validity_date", "date"),
    "time": ("m.data_time", "time"),
    "datatime": ("m.data_time", "time"),
    "data_time": ("m.data_time", "time"),
    "validitytime": ("m.validity_time", "time"),
    "validity_time": ("m.validity_time", "time"),
    "step": ("m.step_num", "step"),
    "endstep": ("m.step_num", "step"),
    "end_step": ("m.step_num", "step"),
    "step_num": ("m.step_num", "step"),
    "startstep": ("m.start_step", "str"),
    "start_step": ("m.start_step", "str"),
    "steptype": ("m.step_type", "str"),
    "step_type": ("m.step_type", "str"),
    "stepunits": ("m.step_units", "int"),
    "step_units": ("m.step_units", "int"),
    "levtype": ("m.type_of_level", "levtype"),
    "typeoflevel": ("m.type_of_level", "levtype"),
    "type_of_level": ("m.type_of_level", "levtype"),
    "level": ("m.level", "float"),
    "levelist": ("m.level", "float"),
    "bottomlevel": ("m.bottom_level", "float"),
    "bottom_level": ("m.bottom_level", "float"),
    "gridtype": ("m.grid_type", "str"),
    "grid_type": ("m.grid_type", "str"),
    "md5gridsection": ("m.md5_grid_section", "str"),
    "md5_grid_section": ("m.md5_grid_section", "str"),
    "packingtype": ("m.packing_type", "str"),
    "packing_type": ("m.packing_type", "str"),
    "datatype": ("m.data_type", "str"),
    "data_type": ("m.data_type", "str"),
    "type": ("m.data_type", "str"),
    "centre": ("m.centre", "str"),
    "edition": ("m.edition", "int"),
    "editionnumber": ("m.edition", "int"),
    "number": ("m.number", "int"),
    "totalnumber": ("m.total_number", "int"),
    "total_number": ("m.total_number", "int"),
    "name": ("m.name", "str"),
    "units": ("m.units", "str"),
    "cfvarname": ("m.cf_var_name", "str"),
    "cf_var_name": ("m.cf_var_name", "str"),
    "bitspervalue": ("m.bits_per_value", "int"),
    "bits_per_value": ("m.bits_per_value", "int"),
    "numberofpoints": ("m.number_of_points", "int"),
    "number_of_points": ("m.number_of_points", "int"),
    "ni": ("m.ni", "int"),
    "nj": ("m.nj", "int"),
    "uuidofhgrid": ("m.uuid_of_hgrid", "str"),
    "uuid_of_hgrid": ("m.uuid_of_hgrid", "str"),
    "numberofgridused": ("m.number_of_grid_used", "int"),
    "number_of_grid_used": ("m.number_of_grid_used", "int"),
    "numberofgridinreference": ("m.number_of_grid_in_reference", "int"),
    "number_of_grid_in_reference": ("m.number_of_grid_in_reference", "int"),
    "pvpresent": ("m.pv_present", "int"),
    "pv_present": ("m.pv_present", "int"),
    "nlev": ("m.nlev", "int"),
    "uuidofvgrid": ("m.uuid_of_vgrid", "str"),
    "uuid_of_vgrid": ("m.uuid_of_vgrid", "str"),
    "file_path": ("f.file_path", "str"),
    "file": ("f.file_path", "str"),
    "msg_index": ("m.msg_index", "int"),
    "msgindex": ("m.msg_index", "int"),
    "sub_index": ("m.sub_index", "int"),
    "subindex": ("m.sub_index", "int"),
    "msg_offset": ("m.msg_offset", "int"),
    "msgoffset": ("m.msg_offset", "int"),
    "msg_len": ("m.msg_len", "int"),
    "msglen": ("m.msg_len", "int"),
}

_ROW_COLUMNS: tuple[str, ...] = (
    "file_path",
    "msg_index",
    "sub_index",
    "msg_offset",
    "msg_len",
    "edition",
    "centre",
    "paramId",
    "shortName",
    "name",
    "units",
    "cfVarName",
    "dataDate",
    "dataTime",
    "validityDate",
    "validityTime",
    "stepType",
    "stepUnits",
    "startStep",
    "endStep",
    "step",
    "typeOfLevel",
    "levtype",
    "level",
    "bottomLevel",
    "dataType",
    "gridType",
    "md5GridSection",
    "packingType",
    "bitsPerValue",
    "numberOfPoints",
    "Ni",
    "Nj",
    "number",
    "totalNumber",
    "uuidOfHGrid",
    "numberOfGridUsed",
    "numberOfGridInReference",
    "PVPresent",
    "nlev",
    "uuidOfVGrid",
    "jump_info_json",
)

_V2_OPTIONAL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("bottom_level", "NULL"),
    ("uuid_of_hgrid", "NULL"),
    ("number_of_grid_used", "NULL"),
    ("number_of_grid_in_reference", "NULL"),
    ("pv_present", "0"),
    ("nlev", "NULL"),
    ("uuid_of_vgrid", "NULL"),
)

_ROW_SELECT_SQL = """
SELECT
    f.file_path,
    m.msg_index,
    m.sub_index,
    m.msg_offset,
    m.msg_len,
    m.edition,
    m.centre,
    m.param_id,
    m.short_name,
    m.name,
    m.units,
    m.cf_var_name,
    m.data_date,
    m.data_time,
    m.validity_date,
    m.validity_time,
    m.step_type,
    m.step_units,
    m.start_step,
    m.end_step,
    m.step_num,
    m.type_of_level,
    m.level,
    m.bottom_level,
    m.data_type,
    m.grid_type,
    m.md5_grid_section,
    m.packing_type,
    m.bits_per_value,
    m.number_of_points,
    m.ni,
    m.nj,
    m.number,
    m.total_number,
    m.uuid_of_hgrid,
    m.number_of_grid_used,
    m.number_of_grid_in_reference,
    m.pv_present,
    m.nlev,
    m.uuid_of_vgrid,
    m.jump_info_json
FROM messages AS m
JOIN files AS f ON m.file_id = f.file_id
"""

_INSERT_MSG_SQL = """
INSERT INTO messages (
    file_id,
    msg_index,
    sub_index,
    msg_offset,
    msg_len,
    edition,
    centre,
    param_id,
    short_name,
    name,
    units,
    cf_var_name,
    data_date,
    data_time,
    validity_date,
    validity_time,
    step_type,
    step_units,
    start_step,
    end_step,
    step_num,
    type_of_level,
    level,
    bottom_level,
    data_type,
    grid_type,
    md5_grid_section,
    packing_type,
    bits_per_value,
    number_of_points,
    ni,
    nj,
    number,
    total_number,
    uuid_of_hgrid,
    number_of_grid_used,
    number_of_grid_in_reference,
    pv_present,
    nlev,
    uuid_of_vgrid,
    jump_info_json
) VALUES (
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
)
"""

_XR_OPEN_DATASET_KWARGS = frozenset(
    {
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
        "chunks",
        "backend_kwargs",
        "engine",
        "squeeze",
        "time_dims",
        "extra_coords",
        "ignore_keys",
        "read_keys",
        "values_dtype",
        "cache_geo_coords",
        "coords_as_attributes",
        "encode_cf",
        "errors",
        "prefer_local",
        "definitions_path",
        "cf_grid_mapping",
        "fallback",
        "cache_index",
        "lock",
        "indexpath",
    }
)

_LITERAL_SLASH_COLS = frozenset({"f.file_path", "m.units", "m.name", "m.cf_var_name"})

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<AND>(?i:\band\b)|&&)
      | (?P<OR>(?i:\bor\b)|\|\|)
      | (?P<NOT>(?i:\bnot\b)|!(?!=))
      | (?P<IN>(?i:\bin\b))
      | (?P<LPAREN>\()
      | (?P<RPAREN>\))
      | (?P<COMMA>,)
      | (?P<OP>==|!=|<>|<=|>=|=|<|>)
      | (?P<STR>'(?:\\.|[^'])*'|"(?:\\.|[^"])*")
      | (?P<ATOM>[^\s(),=!<>&|]+)
    )
    """,
    re.VERBOSE,
)


def _parse_yyyymmdd(val: Any) -> datetime.date:
    s = str(val).strip()
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"invalid calendar YYYYMMDD date {val!r}")
    y, m, d = int(s[0:4]), int(s[4:6]), int(s[6:8])
    try:
        return datetime.date(y, m, d)
    except ValueError as exc:
        raise ValueError(f"invalid calendar YYYYMMDD date {val!r}") from exc


def _parse_time_int(val: Any) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        if len(parts) in (2, 3) and all(p.isdigit() for p in parts):
            return int(parts[0]) * 100 + int(parts[1])
    if s.isdigit():
        return int(s)
    raise ValueError(f"invalid time value {val!r}")


def _split_key_cast(raw_key: str) -> tuple[str, str]:
    if ":" in raw_key:
        base, cast = raw_key.rsplit(":", 1)
        if cast in ("int", "float", "str", "i", "d", "s"):
            return base.strip(), cast
    return raw_key.strip(), ""


def _resolve_column(raw_key: str) -> tuple[str, str, str]:
    base, cast = _split_key_cast(raw_key)
    spec = _COLUMN_SPECS.get(base.lower())
    if spec is None:
        raise ValueError(f"unsupported catalog query key {raw_key!r}")
    return spec[0], spec[1], cast


def _coerce_scalar(val: Any, kind: str, cast: str) -> Any:
    if cast in ("str", "s"):
        return str(val)
    if cast in ("int", "i"):
        return int(val)
    if cast in ("float", "d"):
        return float(val)
    if kind == "date":
        return int(_parse_yyyymmdd(val).strftime("%Y%m%d"))
    if kind == "time":
        return _parse_time_int(val)
    if kind == "int":
        return int(val)
    if kind == "float":
        return float(val)
    if kind == "param":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        s = str(val).strip()
        if s.isdigit():
            return int(s)
        return s
    if kind == "step":
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        s = str(val).strip()
        try:
            return float(s)
        except ValueError:
            return s
    if kind == "levtype":
        s = str(val).strip()
        return _LEVTYPE_ALIASES.get(s, s)
    return str(val)


def _expand_numeric_range(
    start_s: str,
    end_s: str,
    by_s: str | None,
    *,
    as_int: bool,
) -> tuple[list[int | float] | None, int | float, int | float, int | float]:
    try:
        if as_int and by_s is None:
            s_val: int | float = int(start_s)
            e_val: int | float = int(end_s)
            step_val: int | float = 1 if e_val >= s_val else -1
        elif as_int and by_s is not None and re.fullmatch(r"[+-]?\d+", by_s):
            s_val = int(start_s)
            e_val = int(end_s)
            step_val = int(by_s)
        else:
            s_val = float(start_s)
            e_val = float(end_s)
            step_val = float(by_s) if by_s is not None else (1.0 if e_val >= s_val else -1.0)
    except ValueError as exc:
        raise ValueError(f"invalid numeric MARS range '{start_s}/to/{end_s}'") from exc

    if not math.isfinite(s_val) or not math.isfinite(e_val) or not math.isfinite(step_val):
        raise ValueError("non-finite MARS range bounds or stride")
    if step_val == 0:
        raise ValueError("MARS range stride '/by/0' cannot be zero")

    if (step_val > 0 and s_val > e_val) or (step_val < 0 and s_val < e_val):
        return [], s_val, e_val, step_val

    span = abs(e_val - s_val)
    est_count = int(span / abs(step_val)) + 1
    if est_count > _MAX_SQL_IN_EXPAND:
        return None, s_val, e_val, step_val

    vals: list[int | float] = []
    cur = s_val
    eps = abs(step_val) * 1e-9 if isinstance(step_val, float) else 0
    if step_val > 0:
        while cur <= e_val + eps:
            vals.append(cur)
            cur = s_val + len(vals) * step_val
    else:
        while cur >= e_val - eps:
            vals.append(cur)
            cur = s_val + len(vals) * step_val
    return vals, s_val, e_val, step_val


def _expand_date_range(
    start_s: str,
    end_s: str,
    by_s: str | None,
) -> tuple[list[int] | None, int, int, int]:
    d0 = _parse_yyyymmdd(start_s)
    d1 = _parse_yyyymmdd(end_s)
    if by_s is None:
        step_days = 1 if d1 >= d0 else -1
    else:
        if not re.fullmatch(r"[+-]?\d+", by_s):
            raise ValueError(f"invalid integer '/by/' stride {by_s!r} in date range")
        step_days = int(by_s)
    if step_days == 0:
        raise ValueError("MARS date range stride '/by/0' cannot be zero")

    if (step_days > 0 and d0 > d1) or (step_days < 0 and d0 < d1):
        i0 = int(d0.strftime("%Y%m%d"))
        i1 = int(d1.strftime("%Y%m%d"))
        return [], i0, i1, step_days

    delta_days = (d1 - d0).days
    est = abs(delta_days) // abs(step_days) + 1
    i0 = int(d0.strftime("%Y%m%d"))
    i1 = int(d1.strftime("%Y%m%d"))
    lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
    if abs(step_days) == 1:
        return None, lo, hi, step_days
    if est > _MAX_SQL_IN_EXPAND:
        return None, lo, hi, step_days

    vals: list[int] = []
    cur = d0
    delta = datetime.timedelta(days=step_days)
    if step_days > 0:
        while cur <= d1:
            vals.append(int(cur.strftime("%Y%m%d")))
            cur += delta
    else:
        while cur >= d1:
            vals.append(int(cur.strftime("%Y%m%d")))
            cur += delta
    return vals, lo, hi, step_days


def _compile_key_value_sql(
    raw_key: str,
    raw_val: Any,
    params: list[Any],
    residuals: list[tuple[str, Any]],
) -> str:
    col, kind, cast = _resolve_column(raw_key)

    if isinstance(raw_val, slice):
        parts: list[str] = []
        for op_sql, bound in ((">=", raw_val.start), ("<=", raw_val.stop)):
            if bound is not None:
                coerced = _coerce_scalar(bound, kind, cast)
                if kind == "param":
                    target_col = "m.param_id" if isinstance(coerced, int) else "m.short_name"
                elif kind == "step":
                    target_col = "m.step_num" if isinstance(coerced, (int, float)) else "m.end_step"
                else:
                    target_col = col
                parts.append(f"{target_col} {op_sql} ?")
                params.append(coerced)
        return "(" + " AND ".join(parts) + ")" if parts else "1 = 1"

    if isinstance(raw_val, (list, tuple, set, frozenset, range)):
        items = list(raw_val)
        if not items:
            return "0 = 1"
        return _compile_choices_sql(raw_key, col, kind, cast, items, params, residuals)

    if col not in _LITERAL_SLASH_COLS and isinstance(raw_val, str) and "/" in raw_val:
        segs = [s.strip() for s in raw_val.split("/")]
        if any(not s for s in segs):
            raise ValueError(f"invalid empty segment in MARS list/range {raw_val!r} for {raw_key!r}")
        is_range = (len(segs) == 3 and segs[1].lower() == "to") or (
            len(segs) == 5 and segs[1].lower() == "to" and segs[3].lower() == "by"
        )
        if is_range:
            start_s, end_s = segs[0], segs[2]
            by_s = segs[4] if len(segs) == 5 else None
            if kind == "date":
                expanded, lo, hi, step_days = _expand_date_range(start_s, end_s, by_s)
                if expanded is not None:
                    if not expanded:
                        return "0 = 1"
                    placeholders = ", ".join("?" for _ in expanded)
                    params.extend(expanded)
                    return f"{col} IN ({placeholders})"
                if abs(step_days) == 1:
                    params.extend((lo, hi))
                    return f"({col} >= ? AND {col} <= ?)"
                d0 = _parse_yyyymmdd(start_s)
                params.extend((lo, hi, d0.strftime("%Y-%m-%d"), abs(step_days)))
                return (
                    f"({col} >= ? AND {col} <= ? AND "
                    f"(CAST(round(julianday(printf('%04d-%02d-%02d', {col} / 10000, "
                    f"({col} / 100) % 100, {col} % 100)) - julianday(?)) AS INTEGER) % ?) = 0)"
                )

            range_col = "m.param_id" if kind == "param" else col
            as_int = kind in ("int", "time", "param")
            expanded_num, s_val, e_val, step_val = _expand_numeric_range(start_s, end_s, by_s, as_int=as_int)
            if expanded_num is not None:
                if not expanded_num:
                    return "0 = 1"
                placeholders = ", ".join("?" for _ in expanded_num)
                params.extend(expanded_num)
                return f"{range_col} IN ({placeholders})"
            lo_num, hi_num = (s_val, e_val) if s_val <= e_val else (e_val, s_val)
            if isinstance(s_val, int) and isinstance(step_val, int):
                if abs(step_val) == 1 and as_int:
                    params.extend((lo_num, hi_num))
                    return f"({range_col} >= ? AND {range_col} <= ?)"
                if as_int:
                    params.extend((lo_num, hi_num, s_val, abs(step_val)))
                    return f"({range_col} >= ? AND {range_col} <= ? AND (({range_col} - ?) % ?) = 0)"
                params.extend((lo_num, hi_num, s_val, abs(step_val)))
                return (
                    f"({range_col} >= ? AND {range_col} <= ? AND "
                    f"{range_col} = CAST({range_col} AS INTEGER) AND "
                    f"((CAST({range_col} AS INTEGER) - ?) % ?) = 0)"
                )
            max_abs = max(abs(float(s_val)), abs(float(e_val)))
            tol_bound = 1e-9 * (1.0 + max_abs)
            params.extend(
                (
                    float(lo_num) - tol_bound,
                    float(hi_num) + tol_bound,
                    float(s_val),
                    float(s_val),
                    float(step_val),
                    float(step_val),
                    max_abs,
                )
            )
            return (
                f"({range_col} >= ? AND {range_col} <= ? AND "
                f"abs(({range_col} - ?) - round(({range_col} - ?) / ?) * ?) "
                f"<= (1e-9 * (1.0 + max(abs({range_col}), ?))))"
            )

        return _compile_choices_sql(raw_key, col, kind, cast, segs, params, residuals)

    return _compile_choices_sql(raw_key, col, kind, cast, [raw_val], params, residuals)


def _compile_choices_sql(
    raw_key: str,
    col: str,
    kind: str,
    cast: str,
    items: Sequence[Any],
    params: list[Any],
    residuals: list[tuple[str, Any]],
) -> str:
    if col not in _LITERAL_SLASH_COLS and any(isinstance(item, str) and "/" in item for item in items):
        sub_parts = [_compile_key_value_sql(raw_key, item, params, residuals) for item in items]
        return sub_parts[0] if len(sub_parts) == 1 else "(" + " OR ".join(sub_parts) + ")"

    if kind == "param":
        int_vals: list[int] = []
        str_vals: list[str] = []
        for item in items:
            if isinstance(item, int) and not isinstance(item, bool):
                int_vals.append(item)
            else:
                s = str(item).strip()
                if s.isdigit():
                    int_vals.append(int(s))
                else:
                    str_vals.append(s)
        clauses: list[str] = []
        if int_vals:
            if len(int_vals) == 1:
                clauses.append("m.param_id = ?")
                params.append(int_vals[0])
            else:
                ph = ", ".join("?" for _ in int_vals)
                clauses.append(f"m.param_id IN ({ph})")
                params.extend(int_vals)
        if str_vals:
            if len(str_vals) == 1:
                clauses.append("m.short_name = ?")
                params.append(str_vals[0])
            else:
                ph = ", ".join("?" for _ in str_vals)
                clauses.append(f"m.short_name IN ({ph})")
                params.extend(str_vals)
        if not clauses:
            return "0 = 1"
        return clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")"

    if kind == "step":
        num_vals: list[float] = []
        text_vals: list[str] = []
        for item in items:
            coerced = _coerce_scalar(item, kind, cast)
            if isinstance(coerced, (int, float)):
                num_vals.append(float(coerced))
            else:
                text_vals.append(str(coerced))
        clauses = []
        if num_vals:
            if len(num_vals) == 1:
                clauses.append("m.step_num = ?")
                params.append(num_vals[0])
            else:
                ph = ", ".join("?" for _ in num_vals)
                clauses.append(f"m.step_num IN ({ph})")
                params.extend(num_vals)
        if text_vals:
            if len(text_vals) == 1:
                clauses.append("m.end_step = ?")
                params.append(text_vals[0])
            else:
                ph = ", ".join("?" for _ in text_vals)
                clauses.append(f"m.end_step IN ({ph})")
                params.extend(text_vals)
        if not clauses:
            return "0 = 1"
        return clauses[0] if len(clauses) == 1 else "(" + " OR ".join(clauses) + ")"

    expanded_items = [_coerce_scalar(item, kind, cast) for item in items]

    if len(expanded_items) == 1:
        params.append(expanded_items[0])
        return f"{col} = ?"
    ph = ", ".join("?" for _ in expanded_items)
    params.extend(expanded_items)
    return f"{col} IN ({ph})"


class _WhereExprParser:
    """Recursive-descent parser converting boolean/comparison filter strings to parameterized SQL."""

    def __init__(self, text: str, params: list[Any], residuals: list[tuple[str, Any]]) -> None:
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        n = len(text)
        while pos < n:
            m = _TOKEN_RE.match(text, pos)
            if m is None:
                raise ValueError(f"invalid syntax in where expression near {text[pos:]!r}")
            pos = m.end()
            kind = m.lastgroup
            assert kind is not None
            self.tokens.append((kind, m.group(kind)))
        self.pos = 0
        self.params = params
        self.residuals = residuals

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected_kind: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of where expression")
        if expected_kind is not None and tok[0] != expected_kind:
            raise ValueError(f"expected {expected_kind}, got {tok[1]!r}")
        self.pos += 1
        return tok

    def parse(self) -> str:
        if not self.tokens:
            return "1 = 1"
        sql = self._parse_or()
        if (trailing := self._peek()) is not None:
            raise ValueError(f"unexpected trailing token {trailing[1]!r} in where expression")
        return sql

    def _parse_or(self) -> str:
        left = self._parse_and()
        parts = [left]
        while (tok := self._peek()) is not None and tok[0] == "OR":
            self._consume("OR")
            parts.append(self._parse_and())
        return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"

    def _parse_and(self) -> str:
        left = self._parse_not()
        parts = [left]
        while (tok := self._peek()) is not None and tok[0] == "AND":
            self._consume("AND")
            parts.append(self._parse_not())
        return parts[0] if len(parts) == 1 else "(" + " AND ".join(parts) + ")"

    def _parse_not(self) -> str:
        tok = self._peek()
        if tok is not None and tok[0] == "NOT":
            self._consume("NOT")
            return f"(NOT {self._parse_not()})"
        return self._parse_primary()

    def _parse_literal(self) -> Any:
        tok = self._consume()
        kind, val = tok
        if kind == "STR":
            quote = val[0]
            inner = val[1:-1]
            return inner.replace(f"\\{quote}", quote).replace("\\\\", "\\")
        if kind != "ATOM":
            raise ValueError(f"expected literal value in where expression, got {val!r}")
        low = val.lower()
        if low == "true":
            return 1
        if low == "false":
            return 0
        if re.fullmatch(r"[+-]?\d+", val):
            return int(val)
        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", val):
            return float(val)
        return val

    def _parse_primary(self) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("unexpected end of where expression")
        if tok[0] == "LPAREN":
            self._consume("LPAREN")
            inner = self._parse_or()
            self._consume("RPAREN")
            return inner

        key_tok = self._consume("ATOM")
        raw_key = key_tok[1]
        next_tok = self._peek()
        if next_tok is None:
            raise ValueError(f"expected comparison operator after {raw_key!r}")

        if next_tok[0] == "IN":
            self._consume("IN")
            self._consume("LPAREN")
            vals: list[Any] = []
            while True:
                vals.append(self._parse_literal())
                if (sep := self._peek()) is not None and sep[0] == "COMMA":
                    self._consume("COMMA")
                else:
                    break
            self._consume("RPAREN")
            return _compile_key_value_sql(raw_key, vals, self.params, self.residuals)

        if next_tok[0] != "OP":
            raise ValueError(f"expected operator after {raw_key!r}, got {next_tok[1]!r}")
        op = self._consume("OP")[1]
        val = self._parse_literal()

        if op in ("=", "=="):
            return _compile_key_value_sql(raw_key, val, self.params, self.residuals)

        col, kind, cast = _resolve_column(raw_key)
        sql_op = "!=" if op in ("!=", "<>") else op
        coerced = _coerce_scalar(val, kind, cast)
        if kind == "param":
            target_col = "m.param_id" if isinstance(coerced, int) else "m.short_name"
            self.params.append(coerced)
            return f"{target_col} {sql_op} ?"
        if kind == "step":
            if isinstance(coerced, (int, float)):
                self.params.append(float(coerced))
                return f"m.step_num {sql_op} ?"
            self.params.append(str(coerced))
            return f"m.end_step {sql_op} ?"
        self.params.append(coerced)
        return f"{col} {sql_op} ?"


def _compile_where_clause(
    clause: Any,
    params: list[Any],
    residuals: list[tuple[str, Any]],
) -> str:
    if isinstance(clause, Mapping):
        parts = [_compile_key_value_sql(str(k), v, params, residuals) for k, v in clause.items()]
        return "(" + " AND ".join(parts) + ")" if parts else "1 = 1"

    if isinstance(clause, tuple) and len(clause) == 3:
        raw_key, op_raw, val = clause
        op = str(op_raw).strip().lower()
        op_map = {
            "=": "=",
            "==": "=",
            "eq": "=",
            "!=": "!=",
            "<>": "!=",
            "ne": "!=",
            "<": "<",
            "lt": "<",
            "<=": "<=",
            "le": "<=",
            ">": ">",
            "gt": ">",
            ">=": ">=",
            "ge": ">=",
        }
        if op not in op_map:
            raise ValueError(f"unsupported comparison operator {op_raw!r}")
        sql_op = op_map[op]
        if sql_op == "=":
            return _compile_key_value_sql(str(raw_key), val, params, residuals)
        col, kind, cast = _resolve_column(str(raw_key))
        coerced = _coerce_scalar(val, kind, cast)
        if kind == "param":
            target_col = "m.param_id" if isinstance(coerced, int) else "m.short_name"
            params.append(coerced)
            return f"{target_col} {sql_op} ?"
        if kind == "step":
            if isinstance(coerced, (int, float)):
                params.append(float(coerced))
                return f"m.step_num {sql_op} ?"
            params.append(str(coerced))
            return f"m.end_step {sql_op} ?"
        params.append(coerced)
        return f"{col} {sql_op} ?"

    if isinstance(clause, str):
        text = clause.strip()
        if not text:
            return "1 = 1"
        has_bool_or_cmp = any(
            op in text for op in ("==", "!=", "<>", "<=", ">=", "<", ">", "&&", "||")
        ) or bool(re.search(r"(?i)\b(?:and|or|not|in)\b", text))
        if not has_bool_or_cmp and "=" in text:
            kv_parts: list[str] = []
            for item in _split_top_level_commas(text):
                if "=" not in item:
                    raise ValueError(f"expected 'key=value' in where clause, got {item!r}")
                k, v = item.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                kv_parts.append(_compile_key_value_sql(k, v, params, residuals))
            return "(" + " AND ".join(kv_parts) + ")" if kv_parts else "1 = 1"
        return _WhereExprParser(text, params, residuals).parse()

    if isinstance(clause, Sequence) and not isinstance(clause, (bytes, bytearray)):
        parts = [_compile_where_clause(c, params, residuals) for c in clause]
        return "(" + " AND ".join(parts) + ")" if parts else "1 = 1"

    raise TypeError(f"unsupported where clause type {type(clause).__name__}")


_SQL_COL_TO_ROW_KEY: dict[str, str] = {
    "m.data_date": "dataDate",
    "m.validity_date": "validityDate",
    "m.data_time": "dataTime",
    "m.validity_time": "validityTime",
    "m.step_num": "step",
    "m.level": "level",
    "m.param_id": "paramId",
    "m.edition": "edition",
    "m.number": "number",
    "m.total_number": "totalNumber",
    "m.bits_per_value": "bitsPerValue",
    "m.number_of_points": "numberOfPoints",
    "m.ni": "Ni",
    "m.nj": "Nj",
    "m.step_units": "stepUnits",
    "m.msg_index": "msg_index",
    "m.sub_index": "sub_index",
    "m.msg_offset": "msg_offset",
    "m.msg_len": "msg_len",
}


def _matches_residual(row: Mapping[str, Any], raw_key: str, raw_val: str) -> bool:
    """Evaluate residual strided range filters when range cardinality exceeded SQL IN limit."""
    col, kind, _ = _resolve_column(raw_key)
    row_key = "paramId" if kind == "param" else _SQL_COL_TO_ROW_KEY.get(col, "level")
    segs = [s.strip() for s in raw_val.split("/")]
    start_s, end_s = segs[0], segs[2]
    by_s = segs[4] if len(segs) == 5 else None
    if kind == "date":
        d0 = _parse_yyyymmdd(start_s)
        d1 = _parse_yyyymmdd(end_s)
        step_days = int(by_s) if by_s is not None else (1 if d1 >= d0 else -1)
        actual_raw = row.get(row_key)
        if actual_raw is None:
            return False
        actual = _parse_yyyymmdd(actual_raw)
        delta = (actual - d0).days
        return delta % abs(step_days) == 0 and (
            (step_days > 0 and d0 <= actual <= d1) or (step_days < 0 and d1 <= actual <= d0)
        )
    s_val = float(start_s)
    e_val = float(end_s)
    step_val = float(by_s) if by_s is not None else (1.0 if e_val >= s_val else -1.0)
    actual_v = row.get(row_key)
    if actual_v is None:
        return False
    actual_f = float(actual_v)
    tol = 1e-9 * (1.0 + max(abs(actual_f), abs(s_val), abs(e_val)))
    in_bounds = (
        (s_val - tol <= actual_f <= e_val + tol)
        if step_val > 0.0
        else (e_val - tol <= actual_f <= s_val + tol)
    )
    if not in_bounds:
        return False
    k_est = round((actual_f - s_val) / step_val)
    return abs(actual_f - (s_val + k_est * step_val)) <= tol


def _normalize_order_by(order_by: str | Sequence[str | tuple[str, str]] | None) -> str:
    if order_by is None:
        return "ORDER BY f.file_path ASC, m.msg_index ASC"
    items: Sequence[Any]
    if isinstance(order_by, str):
        items = [x.strip() for x in order_by.split(",") if x.strip()]
    else:
        items = order_by
    clauses: list[str] = []
    for item in items:
        if isinstance(item, tuple):
            raw_k, raw_dir = str(item[0]).strip(), str(item[1]).strip().upper()
        else:
            parts = str(item).strip().split()
            raw_k = parts[0]
            raw_dir = parts[1].upper() if len(parts) > 1 else "ASC"
        if raw_dir not in ("ASC", "DESC"):
            raise ValueError(f"order_by direction must be ASC or DESC, got {raw_dir!r}")
        col, kind, _ = _resolve_column(raw_k)
        if kind == "param":
            col = "m.param_id"
        clauses.append(f"{col} {raw_dir}")
    return "ORDER BY " + ", ".join(clauses) if clauses else "ORDER BY f.file_path ASC, m.msg_index ASC"


def _normalize_patterns(pattern: str | Sequence[str] | None) -> tuple[str, ...] | None:
    if pattern is None:
        return None
    if isinstance(pattern, str):
        return (pattern,)
    return tuple(str(p) for p in pattern)


def _matches_filename(
    name: str,
    patterns: tuple[str, ...] | None,
    *,
    include_archives: bool = True,
) -> bool:
    if name.startswith("."):
        return False
    if patterns is not None:
        return any(fnmatch.fnmatch(name, pat) for pat in patterns)
    low = name.lower()
    _, ext = os.path.splitext(low)
    if ext in _DEFAULT_GRIB_EXTENSIONS:
        return True
    if include_archives and any(low.endswith(suf) for suf in _DEFAULT_ARCHIVE_EXTENSIONS):
        return True
    return False


def _discover_grib_files(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    recursive: bool = True,
    pattern: str | Sequence[str] | None = None,
    follow_symlinks: bool = False,
    exclude_paths: frozenset[str] = frozenset(),
    allow_missing_explicit: bool = False,
    include_archives: bool = True,
) -> list[str]:
    patterns = _normalize_patterns(pattern)
    raw_items = [os.fspath(paths)] if isinstance(paths, (str, os.PathLike)) else [os.fspath(p) for p in paths]
    discovered: set[str] = set()

    for raw in raw_items:
        if glob.has_magic(raw):
            for matched in glob.glob(raw, recursive=recursive):
                if os.path.isfile(matched):
                    ap = os.path.abspath(matched)
                    if ap not in exclude_paths:
                        discovered.add(ap)
            continue

        if os.path.isdir(raw):
            if recursive:
                for root, dirs, files in os.walk(raw, followlinks=follow_symlinks):
                    dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                    for fname in files:
                        if _matches_filename(fname, patterns, include_archives=include_archives):
                            ap = os.path.abspath(os.path.join(root, fname))
                            if ap not in exclude_paths:
                                discovered.add(ap)
            else:
                with os.scandir(raw) as it:
                    for entry in it:
                        if entry.is_file(follow_symlinks=follow_symlinks) and _matches_filename(
                            entry.name, patterns, include_archives=include_archives
                        ):
                            ap = os.path.abspath(entry.path)
                            if ap not in exclude_paths:
                                discovered.add(ap)
            continue

        if os.path.isfile(raw):
            ap = os.path.abspath(raw)
            if ap not in exclude_paths:
                discovered.add(ap)
            continue

        if not allow_missing_explicit:
            raise FileNotFoundError(f"path not found: {raw!r}")

    return sorted(discovered)


def _row_tuple_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    (
        file_path,
        msg_index,
        sub_index,
        msg_offset,
        msg_len,
        edition,
        centre,
        param_id,
        short_name,
        name,
        units,
        cf_var_name,
        data_date,
        data_time,
        validity_date,
        validity_time,
        step_type,
        step_units,
        start_step,
        end_step,
        step_num,
        type_of_level,
        level,
        bottom_level,
        data_type,
        grid_type,
        md5_grid_section,
        packing_type,
        bits_per_value,
        number_of_points,
        ni,
        nj,
        number,
        total_number,
        uuid_of_hgrid,
        number_of_grid_used,
        number_of_grid_in_reference,
        pv_present,
        nlev,
        uuid_of_vgrid,
        jump_info_json,
    ) = row
    step_val: Any
    if step_num is not None:
        step_val = int(step_num) if float(step_num).is_integer() else step_num
    else:
        step_val = end_step
    level_val: Any = int(level) if float(level).is_integer() else level
    bottom_level_val: Any = (
        int(bottom_level)
        if bottom_level is not None and float(bottom_level).is_integer()
        else (level_val if bottom_level is None else bottom_level)
    )
    levtype = _CANON_TO_LEVTYPE.get(type_of_level, type_of_level)
    return {
        "file_path": file_path,
        "msg_index": msg_index,
        "subIndex": sub_index,
        "msgOffset": msg_offset,
        "msgLen": msg_len,
        "edition": edition,
        "centre": centre,
        "paramId": param_id,
        "shortName": short_name,
        "name": name,
        "units": units,
        "cfVarName": cf_var_name,
        "dataDate": data_date,
        "dataTime": data_time,
        "validityDate": validity_date,
        "validityTime": validity_time,
        "stepType": step_type,
        "stepUnits": step_units,
        "startStep": start_step,
        "endStep": end_step,
        "step": step_val,
        "typeOfLevel": type_of_level,
        "levtype": levtype,
        "level": level_val,
        "bottomLevel": bottom_level_val,
        "dataType": data_type,
        "gridType": grid_type,
        "md5GridSection": md5_grid_section,
        "packingType": packing_type,
        "bitsPerValue": bits_per_value,
        "numberOfPoints": number_of_points,
        "Ni": ni,
        "Nj": nj,
        "number": number,
        "totalNumber": total_number,
        "uuidOfHGrid": uuid_of_hgrid,
        "numberOfGridUsed": number_of_grid_used,
        "numberOfGridInReference": number_of_grid_in_reference,
        "PVPresent": pv_present,
        "nlev": nlev,
        "uuidOfVGrid": uuid_of_vgrid,
        "jump_info_json": jump_info_json,
    }


def _coerce_step_atom(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
            return int(s)
    return val


def _catalog_row_to_field_meta(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a SQLite catalog row dict into a ``Field.metadata()`` dict."""
    meta: dict[str, Any] = {
        "edition": row["edition"],
        "editionNumber": row["edition"],
        "centre": row["centre"],
        "paramId": row["paramId"],
        "shortName": row["shortName"],
        "name": row["name"],
        "units": row["units"],
        "cfVarName": row["cfVarName"],
        "dataDate": row["dataDate"],
        "dataTime": row["dataTime"],
        "validityDate": row["validityDate"],
        "validityTime": row["validityTime"],
        "stepType": row["stepType"],
        "stepUnits": row["stepUnits"],
        "startStep": _coerce_step_atom(row["startStep"]),
        "endStep": _coerce_step_atom(row["endStep"]),
        "step": row["step"],
        "typeOfLevel": row["typeOfLevel"],
        "levtype": row["levtype"],
        "level": row["level"],
        "bottomLevel": row["bottomLevel"],
        "dataType": row["dataType"],
        "gridType": row["gridType"],
        "md5GridSection": row["md5GridSection"],
        "packingType": row["packingType"],
        "bitsPerValue": row["bitsPerValue"],
        "numberOfPoints": row["numberOfPoints"],
        "PVPresent": row["PVPresent"],
        "subIndex": row["subIndex"],
        "msgOffset": row["msgOffset"],
        "msgLen": row["msgLen"],
        "file_path": row["file_path"],
        "msg_index": row["msg_index"],
    }
    if row["Ni"] is not None:
        meta["Ni"] = row["Ni"]
    if row["Nj"] is not None:
        meta["Nj"] = row["Nj"]
    if row["number"] is not None:
        meta["number"] = row["number"]
    if row["totalNumber"] is not None:
        meta["totalNumber"] = row["totalNumber"]
    if row["uuidOfHGrid"] is not None:
        meta["uuidOfHGrid"] = row["uuidOfHGrid"]
    if row["numberOfGridUsed"] is not None:
        meta["numberOfGridUsed"] = row["numberOfGridUsed"]
    if row["numberOfGridInReference"] is not None:
        meta["numberOfGridInReference"] = row["numberOfGridInReference"]
    if row["nlev"] is not None:
        meta["nlev"] = row["nlev"]
    if row["uuidOfVGrid"] is not None:
        meta["uuidOfVGrid"] = row["uuidOfVGrid"]
    if row["jump_info_json"] is not None:
        meta["jump_info_json"] = row["jump_info_json"]
    return meta


class GribCatalog:
    """Opt-in SQLite WAL-backed persistent catalog for fast multi-file GRIB queries."""

    def __init__(self, db_path: str | os.PathLike[str], *, readonly: bool = False) -> None:
        raw_path = os.fspath(db_path)
        self._is_memory = raw_path == ":memory:"
        self.db_path = ":memory:" if self._is_memory else os.path.abspath(raw_path)
        self.readonly = bool(readonly)
        self._grid_bbox_cache: dict[str, tuple[float, float, float, float] | None] = {}

        if self.readonly:
            if self._is_memory:
                raise ValueError("cannot open an in-memory catalog in readonly mode")
            if not os.path.exists(self.db_path):
                raise FileNotFoundError(f"catalog database not found: {self.db_path!r}")
            uri = f"{Path(self.db_path).as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._conn.execute("PRAGMA busy_timeout=5000;")
        else:
            if not self._is_memory:
                parent = os.path.dirname(self.db_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            if not self._is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._init_schema()
        self._message_columns: frozenset[str] = frozenset(
            str(r[1]) for r in self._conn.execute("PRAGMA table_info(messages)").fetchall()
        )
        self._has_all_v2_columns: bool = all(col in self._message_columns for col, _ in _V2_OPTIONAL_COLUMNS)

    def _row_select_sql(self) -> str:
        if self._has_all_v2_columns:
            return _ROW_SELECT_SQL.strip()
        sql = _ROW_SELECT_SQL.strip()
        for col, fallback in _V2_OPTIONAL_COLUMNS:
            if col not in self._message_columns:
                sql = sql.replace(f"m.{col}", f"{fallback} AS {col}")
        return sql

    def _adapt_v1_sql_fragment(self, fragment: str) -> str:
        if not fragment or self._has_all_v2_columns:
            return fragment
        out = fragment
        for col, fallback in _V2_OPTIONAL_COLUMNS:
            if col not in self._message_columns:
                out = re.sub(rf"\bm\.{re.escape(col)}\b", fallback, out)
        return out

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS catalog_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS files (
                    file_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL UNIQUE,
                    mtime_ns INTEGER NOT NULL,
                    file_size INTEGER NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0,
                    scanned_at_ns INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
                    msg_index INTEGER NOT NULL,
                    sub_index INTEGER NOT NULL,
                    msg_offset INTEGER NOT NULL,
                    msg_len INTEGER NOT NULL,
                    edition INTEGER NOT NULL,
                    centre TEXT NOT NULL,
                    param_id INTEGER NOT NULL,
                    short_name TEXT NOT NULL,
                    name TEXT NOT NULL,
                    units TEXT NOT NULL,
                    cf_var_name TEXT NOT NULL,
                    data_date INTEGER NOT NULL,
                    data_time INTEGER NOT NULL,
                    validity_date INTEGER NOT NULL,
                    validity_time INTEGER NOT NULL,
                    step_type TEXT NOT NULL,
                    step_units INTEGER NOT NULL,
                    start_step TEXT NOT NULL,
                    end_step TEXT NOT NULL,
                    step_num REAL,
                    type_of_level TEXT NOT NULL,
                    level REAL NOT NULL,
                    bottom_level REAL,
                    data_type TEXT NOT NULL,
                    grid_type TEXT NOT NULL,
                    md5_grid_section TEXT NOT NULL,
                    packing_type TEXT NOT NULL,
                    bits_per_value INTEGER NOT NULL,
                    number_of_points INTEGER NOT NULL,
                    ni INTEGER,
                    nj INTEGER,
                    number INTEGER,
                    total_number INTEGER,
                    uuid_of_hgrid TEXT,
                    number_of_grid_used INTEGER,
                    number_of_grid_in_reference INTEGER,
                    pv_present INTEGER NOT NULL DEFAULT 0,
                    nlev INTEGER,
                    uuid_of_vgrid TEXT,
                    jump_info_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_messages_file_id ON messages(file_id);
                CREATE INDEX IF NOT EXISTS idx_messages_short_name ON messages(short_name);
                CREATE INDEX IF NOT EXISTS idx_messages_param_id ON messages(param_id);
                CREATE INDEX IF NOT EXISTS idx_messages_date_time ON messages(data_date, data_time);
                CREATE INDEX IF NOT EXISTS idx_messages_step_num ON messages(step_num);
                CREATE INDEX IF NOT EXISTS idx_messages_level ON messages(type_of_level, level);
                CREATE INDEX IF NOT EXISTS idx_messages_grid ON messages(grid_type, md5_grid_section);
                CREATE INDEX IF NOT EXISTS idx_messages_number ON messages(number);
                """
            )
            existing_cols = {str(r[1]) for r in self._conn.execute("PRAGMA table_info(messages)").fetchall()}
            for col_name, col_def in (
                ("bottom_level", "REAL"),
                ("uuid_of_hgrid", "TEXT"),
                ("number_of_grid_used", "INTEGER"),
                ("number_of_grid_in_reference", "INTEGER"),
                ("pv_present", "INTEGER NOT NULL DEFAULT 0"),
                ("nlev", "INTEGER"),
                ("uuid_of_vgrid", "TEXT"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE messages ADD COLUMN {col_name} {col_def}")
            now_ns = str(time.time_ns())
            self._conn.execute(
                "INSERT INTO catalog_meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(_SCHEMA_VERSION),),
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO catalog_meta(key, value) VALUES ('created_at_ns', ?)",
                (now_ns,),
            )

    def _get_meta(self, key: str, default: str | None = None) -> str | None:
        cur = self._conn.execute("SELECT value FROM catalog_meta WHERE key = ?", (key,))
        row = cur.fetchone()
        return str(row[0]) if row is not None else default

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO catalog_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _exclude_db_paths(self) -> frozenset[str]:
        if self._is_memory:
            return frozenset()
        return frozenset(
            {
                self.db_path,
                f"{self.db_path}-wal",
                f"{self.db_path}-shm",
                f"{self.db_path}-journal",
            }
        )

    @classmethod
    def open(cls, db_path: str | os.PathLike[str], *, readonly: bool = False) -> GribCatalog:
        """Open an existing (or new when ``readonly=False``) GRIB catalog."""
        return cls(db_path, readonly=readonly)

    @classmethod
    def build(
        cls,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
        db_path: str | os.PathLike[str] | None = None,
        *,
        recursive: bool = True,
        pattern: str | Sequence[str] | None = None,
        include_jump_info: bool = False,
        prefer_local: bool = False,
        skip_corrupted: bool = False,
        definitions_path: Sequence[str] | None = None,
        follow_symlinks: bool = False,
        include_archives: bool = True,
        progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    ) -> GribCatalog:
        """Build (or incrementally rebuild) a persistent catalog from ``paths``."""
        if db_path is None:
            if isinstance(paths, (str, os.PathLike)) and os.path.isdir(os.fspath(paths)):
                db_path = os.path.join(os.fspath(paths), ".gribx_catalog.sqlite")
            else:
                raise ValueError("db_path is required unless paths is a single directory")

        cat = cls(db_path, readonly=False)
        try:
            cat.update(
                paths,
                recursive=recursive,
                pattern=pattern,
                include_jump_info=include_jump_info,
                prune=True,
                prefer_local=prefer_local,
                skip_corrupted=skip_corrupted,
                definitions_path=definitions_path,
                follow_symlinks=follow_symlinks,
                include_archives=include_archives,
                progress=progress,
                _allow_missing_explicit=False,
            )
        except Exception:
            cat.close()
            raise
        return cat

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        conn = getattr(self, "_conn", None)
        if conn is not None:
            conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> GribCatalog:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def update(
        self,
        paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]] | None = None,
        *,
        recursive: bool = True,
        pattern: str | Sequence[str] | None = None,
        include_jump_info: bool | None = None,
        prune: bool = True,
        prefer_local: bool = False,
        skip_corrupted: bool = False,
        definitions_path: Sequence[str] | None = None,
        follow_symlinks: bool = False,
        include_archives: bool | None = None,
        progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
        _allow_missing_explicit: bool = True,
    ) -> dict[str, Any]:
        """Incrementally update catalog entries using ``(file_path, mtime_ns, file_size)``."""
        if self.readonly:
            raise PermissionError("cannot update a readonly GribCatalog")

        if paths is None:
            stored_roots = self._get_meta("root_paths")
            if not stored_roots:
                raise ValueError("paths must be provided when catalog has no stored root_paths")
            resolved_inputs: Any = json.loads(stored_roots)
            _allow_missing_explicit = True
        else:
            if isinstance(paths, (str, os.PathLike)):
                resolved_inputs = [os.path.abspath(os.fspath(paths))]
            else:
                resolved_inputs = [os.path.abspath(os.fspath(p)) for p in paths]

        prev_ji = self._get_meta("include_jump_info", "0") == "1"
        use_jump_info = prev_ji if include_jump_info is None else bool(include_jump_info)
        upgrade_jump_info = use_jump_info and not prev_ji

        prev_archives = self._get_meta("include_archives", "1") == "1"
        use_archives = prev_archives if include_archives is None else bool(include_archives)

        discovered = _discover_grib_files(
            resolved_inputs,
            recursive=recursive,
            pattern=pattern,
            follow_symlinks=follow_symlinks,
            exclude_paths=self._exclude_db_paths(),
            allow_missing_explicit=_allow_missing_explicit,
            include_archives=use_archives,
        )
        discovered_set = set(discovered)

        existing: dict[str, tuple[int, int, int]] = {}
        for fid, fpath, mtime_ns, fsize in self._conn.execute(
            "SELECT file_id, file_path, mtime_ns, file_size FROM files"
        ):
            existing[str(fpath)] = (int(fid), int(mtime_ns), int(fsize))

        to_scan: list[str] = []
        skipped = 0
        for fpath in discovered:
            st = os.stat(fpath)
            prev = existing.get(fpath)
            if (
                not upgrade_jump_info
                and prev is not None
                and prev[1] == st.st_mtime_ns
                and prev[2] == st.st_size
            ):
                skipped += 1
            else:
                to_scan.append(fpath)

        to_prune_ids: list[int] = []
        if prune:
            for fpath, (fid, _, _) in existing.items():
                if fpath not in discovered_set:
                    to_prune_ids.append(fid)

        scans: list[Any] = []
        progress_active = progress is not False and progress is not None and progress != "off"
        if to_scan or progress_active:
            from . import _gribx_rs
            from ._defs import defs_list_or_none

            defs_list = defs_list_or_none(definitions_path)
            scans = _gribx_rs.scan_catalog_files(
                to_scan,
                include_jump_info=use_jump_info,
                prefer_local=prefer_local,
                skip_corrupted=skip_corrupted,
                definitions_path=defs_list,
                progress=progress,
            )

        now_ns = time.time_ns()
        messages_added = 0
        with self._conn:
            for fid in to_prune_ids:
                self._conn.execute("DELETE FROM files WHERE file_id = ?", (fid,))

            for fpath, mtime_ns, file_size, _skipped_offsets, rows in scans:
                prev = existing.get(fpath)
                if prev is not None:
                    self._conn.execute("DELETE FROM files WHERE file_id = ?", (prev[0],))
                cur = self._conn.execute(
                    "INSERT INTO files(file_path, mtime_ns, file_size, message_count, scanned_at_ns) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (fpath, int(mtime_ns), int(file_size), len(rows), now_ns),
                )
                fid = cur.lastrowid
                if rows:
                    self._conn.executemany(
                        _INSERT_MSG_SQL,
                        [(fid, *r) for r in rows],
                    )
                    messages_added += len(rows)

            self._set_meta("include_jump_info", "1" if use_jump_info else "0")
            self._set_meta("include_archives", "1" if use_archives else "0")
            self._set_meta("updated_at_ns", str(now_ns))
            if isinstance(resolved_inputs, list):
                self._set_meta("root_paths", json.dumps(resolved_inputs))

        total_files, total_messages = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(message_count), 0) FROM files"
        ).fetchone()
        return {
            "scanned": len(scans),
            "skipped": skipped,
            "pruned": len(to_prune_ids),
            "messages_added": messages_added,
            "total_files": int(total_files),
            "total_messages": int(total_messages),
        }

    def _build_where_sql(
        self,
        where: Any = None,
        filter_by_keys: Mapping[str, Any] | None = None,
        filters: Mapping[str, Any] | None = None,
    ) -> tuple[str, list[Any], list[tuple[str, Any]]]:
        clauses: list[str] = []
        params: list[Any] = []
        residuals: list[tuple[str, Any]] = []
        if where is not None:
            clauses.append(_compile_where_clause(where, params, residuals))
        if filter_by_keys:
            clauses.append(_compile_where_clause(dict(filter_by_keys), params, residuals))
        if filters:
            clauses.append(_compile_where_clause(dict(filters), params, residuals))
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return self._adapt_v1_sql_fragment(where_sql), params, residuals

    def _build_select_sql(
        self,
        where_sql: str,
        order_by: str | Sequence[str | tuple[str, str]] | None,
        limit: int | None,
        params: list[Any],
        *,
        apply_limit: bool = True,
    ) -> str:
        order_sql = self._adapt_v1_sql_fragment(_normalize_order_by(order_by))
        sql = f"{self._row_select_sql()} {where_sql} {order_sql}".strip()
        if apply_limit and limit is not None:
            lim = int(limit)
            if lim < 0:
                raise ValueError(f"limit must be non-negative, got {limit}")
            sql += " LIMIT ?"
            params.append(lim)
        return sql

    def explain_sql(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        **filters: Any,
    ) -> tuple[str, list[Any]]:
        """Return the parameterized SQL query and bind values generated for a filter."""
        where_sql, params, _ = self._build_where_sql(where, filter_by_keys, filters)
        sql = self._build_select_sql(where_sql, order_by, limit, params)
        return sql, params

    def explain_query_plan(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        **filters: Any,
    ) -> list[str]:
        """Run ``EXPLAIN QUERY PLAN`` in SQLite and return plan detail strings."""
        sql, params = self.explain_sql(
            where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        rows = self._conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
        return [str(r[3]) for r in rows]

    def query_rows(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        **filters: Any,
    ) -> list[dict[str, Any]]:
        """Query matching metadata rows directly from SQLite without opening GRIB files."""
        where_sql, params, residuals = self._build_where_sql(where, filter_by_keys, filters)
        sql = self._build_select_sql(
            where_sql,
            order_by,
            limit,
            params,
            apply_limit=not residuals,
        )

        raw_rows = self._conn.execute(sql, params).fetchall()
        out = [_row_tuple_to_dict(r) for r in raw_rows]
        if residuals:
            out = [row for row in out if all(_matches_residual(row, rk, rv) for rk, rv in residuals)]
            if limit is not None:
                lim = int(limit)
                if lim < 0:
                    raise ValueError(f"limit must be non-negative, got {limit}")
                out = out[:lim]
        return out

    def count(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        **filters: Any,
    ) -> int:
        """Count matching messages purely inside SQLite."""
        where_sql, params, residuals = self._build_where_sql(where, filter_by_keys, filters)
        if residuals:
            return len(self.query_rows(where, filter_by_keys=filter_by_keys, **filters))
        sql = f"SELECT COUNT(*) FROM messages AS m JOIN files AS f ON m.file_id = f.file_id {where_sql}"
        row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row is not None else 0

    def files(self) -> list[dict[str, Any]]:
        """Return metadata records for all indexed files."""
        rows = self._conn.execute(
            "SELECT file_path, mtime_ns, file_size, message_count, scanned_at_ns "
            "FROM files ORDER BY file_path ASC"
        ).fetchall()
        return [
            {
                "file_path": str(fp),
                "mtime_ns": int(mt),
                "file_size": int(sz),
                "message_count": int(mc),
                "scanned_at_ns": int(sc),
            }
            for fp, mt, sz, mc, sc in rows
        ]

    def stats(self) -> dict[str, Any]:
        """Return summary statistics for this catalog."""
        total_files, total_messages, total_bytes = self._conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(message_count), 0), COALESCE(SUM(file_size), 0) FROM files"
        ).fetchone()
        jump_count = self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE jump_info_json IS NOT NULL"
        ).fetchone()[0]
        short_names = [
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT short_name FROM messages ORDER BY short_name ASC"
            ).fetchall()
        ]
        dates = [
            r[0]
            for r in self._conn.execute(
                "SELECT DISTINCT data_date FROM messages ORDER BY data_date ASC"
            ).fetchall()
        ]
        return {
            "db_path": self.db_path,
            "schema_version": int(self._get_meta("schema_version", str(_SCHEMA_VERSION)) or _SCHEMA_VERSION),
            "include_jump_info": self._get_meta("include_jump_info", "0") == "1",
            "total_files": int(total_files),
            "total_messages": int(total_messages),
            "total_bytes": int(total_bytes),
            "jump_info_count": int(jump_count),
            "shortNames": short_names,
            "dates": dates,
        }

    def query(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        read_pv: bool = False,
        skip_corrupted: bool = False,
        **filters: Any,
    ) -> Any:
        """Query the catalog via SQL pushdown and return a truly lazy ``FieldList`` (zero file I/O)."""
        from ._defs import defs_list_or_none
        from .fieldlist import FieldList, _SourceRef

        dict_rows = self.query_rows(
            where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        if not dict_rows:
            return FieldList()

        defs_list = defs_list_or_none(definitions_path)
        defs_tuple = tuple(defs_list) if defs_list is not None else None
        catalog_opts = (bool(prefer_local), defs_tuple, bool(read_pv), bool(skip_corrupted))

        slots_by_file: dict[str, list[tuple[int, int, int]]] = {}
        metas_by_file: dict[str, list[dict[str, Any]]] = {}
        file_order: list[str] = []
        file_slot_map: dict[str, int] = {}
        entries: list[tuple[int, int]] = []

        for row in dict_rows:
            fp = str(row["file_path"])
            fslot = file_slot_map.get(fp)
            if fslot is None:
                fslot = len(file_order)
                file_slot_map[fp] = fslot
                file_order.append(fp)
                slots_by_file[fp] = []
                metas_by_file[fp] = []
            local_slot = len(slots_by_file[fp])
            slots_by_file[fp].append((int(row["msgOffset"]), int(row["msgLen"]), int(row["subIndex"])))
            metas_by_file[fp].append(_catalog_row_to_field_meta(row))
            entries.append((fslot, local_slot))

        sources = [
            _SourceRef.from_catalog(
                fp,
                slots_by_file[fp],
                metas_by_file[fp],
                catalog_opts=catalog_opts,
            )
            for fp in file_order
        ]
        return FieldList._from_parts(sources, entries)

    select = query

    def open_dataset(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Query matching fields and open them as a single ``xarray.Dataset``."""
        xr_kwargs: dict[str, Any] = {}
        query_filters: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in _XR_OPEN_DATASET_KWARGS:
                xr_kwargs[k] = v
            else:
                query_filters[k] = v

        fl = self.query(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            prefer_local=bool(xr_kwargs.get("prefer_local", False)),
            definitions_path=xr_kwargs.get("definitions_path"),
            skip_corrupted=xr_kwargs.get("errors", "warn") != "raise",
            **query_filters,
        )
        return fl.to_xarray(**xr_kwargs)

    def open_datasets(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        """Query matching fields and open them as ``list[xarray.Dataset]``."""
        xr_kwargs: dict[str, Any] = {}
        query_filters: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in _XR_OPEN_DATASET_KWARGS:
                xr_kwargs[k] = v
            else:
                query_filters[k] = v

        fl = self.query(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            prefer_local=bool(xr_kwargs.get("prefer_local", False)),
            definitions_path=xr_kwargs.get("definitions_path"),
            skip_corrupted=xr_kwargs.get("errors", "warn") != "raise",
            **query_filters,
        )
        return fl.to_datasets(**xr_kwargs)

    def to_zarr_manifest_store(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        dtype: str = "float64",
        zarr_format: int = 3,
        include_jump_info: bool = True,
        duplicate_chunks: Literal["error", "first", "last"] = "error",
        strict_missing: bool = False,
        backend: Literal["auto", "gribx", "virtualizarr", "zarr"] = "auto",
        decode_chunks: bool = True,
        prefer_local: bool = False,
        definitions_path: Sequence[str | os.PathLike[str]] | None = None,
        max_concurrency: int | None = None,
        **filters: Any,
    ) -> Any:
        """Build a virtual Zarr v3 ``GribManifestStore`` directly from SQLite metadata with zero GRIB file I/O."""
        if duplicate_chunks not in ("error", "first", "last"):
            raise ValueError(
                f"unsupported duplicate_chunks {duplicate_chunks!r}; expected 'error', 'first', or 'last'"
            )
        if backend not in ("auto", "gribx", "virtualizarr", "zarr"):
            raise ValueError(
                f"unsupported backend {backend!r}; expected 'auto', 'gribx', 'virtualizarr', or 'zarr'"
            )

        rows = self.query_rows(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        if not rows:
            raise ValueError("no matching GRIB messages found for virtual manifest")

        from ._defs import defs_list_or_none
        from .remote import _assemble_manifest_from_records
        import urllib.parse as _urlparse

        defs_list = defs_list_or_none(definitions_path)
        uri_cache: dict[str, str] = {}
        records: list[dict[str, Any]] = []
        for row in rows:
            fp = str(row.get("file_path") or "").strip()
            if not fp:
                raise ValueError("catalog row has empty 'file_path'")
            parsed_uri = _urlparse.urlsplit(fp)
            scheme = parsed_uri.scheme.lower()
            is_uri = scheme in ("file", "http", "https", "s3", "gs")
            check_path = (parsed_uri.path if is_uri else fp).lower()
            if any(check_path.endswith(ext) for ext in _DEFAULT_ARCHIVE_EXTENSIONS):
                raise ValueError(
                    f"virtual Zarr manifest export requires uncompressed GRIB files, got archive {fp!r}"
                )
            file_uri = uri_cache.get(fp)
            if file_uri is None:
                file_uri = fp if is_uri else Path(fp).resolve().as_uri()
                uri_cache[fp] = file_uri

            offset = int(row["msgOffset"])
            length = int(row["msgLen"])
            sub_index = int(row.get("subIndex") or 0)
            n_pts_raw = row.get("numberOfPoints")
            n_pts = int(n_pts_raw) if n_pts_raw is not None else 0
            if offset < 0:
                raise ValueError(f"invalid negative msgOffset {offset} for {fp!r}")
            if length <= 0:
                raise ValueError(f"invalid non-positive msgLen {length} for {fp!r}")
            if sub_index < 0:
                raise ValueError(f"invalid negative subIndex {sub_index} for {fp!r}")
            if n_pts <= 0:
                raise ValueError(f"invalid non-positive numberOfPoints {n_pts} for {fp!r}")

            geo_dims, geo_shape = _infer_catalog_geo_layout(
                str(row.get("gridType") or ""),
                row.get("Ni"),
                row.get("Nj"),
                n_pts,
            )
            ji_json = row.get("jump_info_json") if include_jump_info else None
            records.append(
                {
                    "file_path": fp,
                    "file_uri": file_uri,
                    "msg_index": int(row["msg_index"]),
                    "sub_index": sub_index,
                    "offset": offset,
                    "length": length,
                    "meta": _catalog_row_to_field_meta(row),
                    "geo_dims": geo_dims,
                    "geo_shape": geo_shape,
                    "grid_coords": None,
                    "jump_info": ji_json,
                }
            )

        store = _assemble_manifest_from_records(
            records,
            dtype=dtype,
            zarr_format=zarr_format,
            duplicate_chunks=duplicate_chunks,
            strict_missing=strict_missing,
            decode_chunks=decode_chunks,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            max_concurrency=max_concurrency,
        )
        if backend == "virtualizarr":
            return store.to_virtualizarr()
        if backend == "zarr":
            return store.as_zarr_store(max_concurrency=max_concurrency)
        return store

    def decode_ranges(
        self,
        entry: Mapping[str, Any] | tuple[str | os.PathLike[str], int, int],
        ranges: Sequence[tuple[int, int] | int],
        *,
        jump_info_json: str | None = None,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> tuple[Any, Any]:
        """Decode spatial/flat grid ranges directly using persisted ``JumpInfo`` and ``pread``."""
        from . import _gribx_rs

        if isinstance(entry, Mapping):
            file_path = os.fspath(entry["file_path"])
            msg_offset = int(entry["msgOffset"])
            sub_index = int(entry.get("subIndex", 0))
            if jump_info_json is None:
                jump_info_json = entry.get("jump_info_json")
        else:
            file_path = os.fspath(entry[0])
            msg_offset = int(entry[1])
            sub_index = int(entry[2])

        return _gribx_rs.decode_catalog_ranges(
            file_path,
            msg_offset,
            sub_index,
            ranges,
            jump_info_json=jump_info_json,
            dtype=dtype,
            missing_value=float(missing_value),
            apply_alternative_row_scan=apply_alternative_row_scan,
        )

    def _resolve_rows_bbox(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
    ) -> tuple[float, float, float, float] | None:
        """Resolve merged spatial ``(west, south, east, north)`` across unique ``md5GridSection``."""
        if not rows:
            return None

        from ._source import normalize_usable_grid_md5

        rep_by_key: dict[tuple[bool, str], list[Mapping[str, Any]]] = {}
        for row in rows:
            md5 = normalize_usable_grid_md5(row.get("md5GridSection"))
            if md5 is not None:
                key = (True, md5)
            else:
                key = (
                    False,
                    f"{row.get('file_path')}:{row.get('msgOffset')}:{row.get('subIndex', 0)}",
                )
            rep_by_key.setdefault(key, []).append(row)

        bboxes: list[tuple[float, float, float, float]] = []
        to_probe: list[tuple[bool, str, Mapping[str, Any]]] = []
        for (cacheable, cache_key), group in rep_by_key.items():
            if cacheable and cache_key in self._grid_bbox_cache:
                cached = self._grid_bbox_cache[cache_key]
                if cached is not None:
                    bboxes.append(cached)
                continue
            chosen = next((r for r in group if os.path.isfile(str(r["file_path"]))), None)
            if chosen is not None:
                to_probe.append((cacheable, cache_key, chosen))

        if to_probe:
            from . import _gribx_rs
            from ._defs import defs_list_or_none

            defs_list = defs_list_or_none(definitions_path)
            for cacheable, cache_key, row in to_probe:
                bbox_val: tuple[float, float, float, float] | None = None
                try:
                    fp = os.fspath(row["file_path"])
                    req = [(fp, [(int(row["msgOffset"]), int(row["msgLen"]), int(row.get("subIndex", 0)))])]
                    opened = _gribx_rs.open_catalog_sources(
                        req,
                        prefer_local=prefer_local,
                        definitions_path=defs_list,
                        skip_corrupted=True,
                    )
                    if opened:
                        idx, _ = opened[0]
                        if len(idx) > 0:
                            spec = idx.grid_spec(0)
                            bbox_val = _stac_grid_bounds_from_spec(
                                spec,
                                coords_getter=lambda _idx=idx: _idx.grid_coordinates(0),
                            )
                except Exception:
                    bbox_val = None
                if cacheable:
                    self._grid_bbox_cache[cache_key] = bbox_val
                if bbox_val is not None:
                    bboxes.append(bbox_val)

        return _stac_merge_bboxes(bboxes)

    @staticmethod
    def _collect_stac_metadata(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Aggregate temporal, forecast, parameter, and file asset metadata from catalog rows."""
        ref_times: set[str] = set()
        valid_times: set[str] = set()
        horizons: set[str] = set()
        short_names: set[str] = set()
        param_ids: set[int] = set()
        levtypes: set[str] = set()
        levels: set[float | int] = set()
        grid_types: set[str] = set()
        centres: set[str] = set()
        editions: set[int] = set()
        file_editions: dict[str, set[int]] = {}
        file_msg_counts: dict[str, int] = {}

        for row in rows:
            sn = row.get("shortName")
            if sn:
                short_names.add(str(sn))
            pid = row.get("paramId")
            if pid is not None:
                param_ids.add(int(pid))
            tol = row.get("typeOfLevel")
            if tol:
                levtypes.add(str(tol))
            lvl = row.get("level")
            if lvl is not None:
                levels.add(lvl)
            gt = row.get("gridType")
            if gt:
                grid_types.add(str(gt))
            ct = row.get("centre")
            if ct:
                centres.add(str(ct))
            ed = row.get("edition")
            if ed is not None:
                ed_i = int(ed)
                editions.add(ed_i)
                fp = str(row["file_path"])
                file_editions.setdefault(fp, set()).add(ed_i)
            fp = str(row["file_path"])
            file_msg_counts[fp] = file_msg_counts.get(fp, 0) + 1

            ref_iso = _stac_format_iso_utc(int(row.get("dataDate") or 0), int(row.get("dataTime") or 0))
            if ref_iso is not None:
                ref_times.add(ref_iso)
            val_iso = _stac_format_iso_utc(
                int(row.get("validityDate") or 0), int(row.get("validityTime") or 0)
            )
            if val_iso is not None:
                valid_times.add(val_iso)
            elif ref_iso is not None:
                valid_times.add(ref_iso)

            horizon = _stac_format_horizon(row.get("step"), row.get("stepUnits"))
            if horizon is not None:
                horizons.add(horizon)

        sorted_refs = sorted(ref_times)
        sorted_valids = sorted(valid_times)
        sorted_horizons = sorted(horizons)
        return {
            "ref_times": sorted_refs,
            "valid_times": sorted_valids,
            "horizons": sorted_horizons,
            "short_names": sorted(short_names),
            "param_ids": sorted(param_ids),
            "levtypes": sorted(levtypes),
            "levels": sorted(levels),
            "grid_types": sorted(grid_types),
            "centres": sorted(centres),
            "editions": editions,
            "file_editions": file_editions,
            "file_msg_counts": file_msg_counts,
        }

    def _rows_to_stac_item(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        item_id: str,
        collection_id: str | None = None,
        asset_href: str | None = None,
        asset_key: str = "data",
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        include_spatial: bool = True,
        properties: Mapping[str, Any] | None = None,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        meta = self._collect_stac_metadata(rows)
        resolved_bbox: tuple[float, float, float, float] | None = None
        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError(f"bbox must have 4 elements [west, south, east, north], got {bbox!r}")
            resolved_bbox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        elif include_spatial and rows:
            resolved_bbox = self._resolve_rows_bbox(
                rows,
                prefer_local=prefer_local,
                definitions_path=definitions_path,
            )

        valids = meta["valid_times"]
        refs = meta["ref_times"]
        horizons = meta["horizons"]

        item_props: dict[str, Any] = {}
        if len(valids) == 1:
            item_props["datetime"] = valids[0]
        elif len(valids) > 1:
            item_props["datetime"] = None
            item_props["start_datetime"] = valids[0]
            item_props["end_datetime"] = valids[-1]
        else:
            item_props["datetime"] = None

        extensions: list[str] = []
        if refs or horizons:
            extensions.append("https://stac-extensions.github.io/forecast/v0.2.0/schema.json")
            if refs:
                item_props["forecast:reference_time"] = refs[0]
                if len(refs) > 1:
                    item_props["grib:reference_times"] = refs
            if len(horizons) == 1:
                item_props["forecast:horizon"] = horizons[0]
            elif horizons:
                item_props["forecast:horizon"] = horizons[0]
                item_props["grib:horizons"] = horizons

        item_props["grib:message_count"] = len(rows)
        if meta["short_names"]:
            item_props["grib:shortName"] = meta["short_names"]
        if meta["param_ids"]:
            item_props["grib:paramId"] = meta["param_ids"]
        if meta["levtypes"]:
            item_props["grib:typeOfLevel"] = meta["levtypes"]
        if meta["levels"]:
            item_props["grib:level"] = meta["levels"]
        if meta["grid_types"]:
            item_props["grib:gridType"] = meta["grid_types"]
        if meta["centres"]:
            item_props["grib:centre"] = meta["centres"]
        if properties:
            item_props.update(properties)

        assets: dict[str, dict[str, Any]] = {}
        file_counts = meta["file_msg_counts"]
        file_eds = meta["file_editions"]
        if asset_href is not None:
            assets[asset_key] = {
                "href": str(asset_href),
                "type": _stac_media_type(meta["editions"]),
                "roles": ["data"],
                "grib:message_count": len(rows),
            }
        elif len(file_counts) == 1:
            fp = next(iter(file_counts))
            assets[asset_key] = {
                "href": Path(fp).resolve().as_uri() if os.path.isabs(fp) else fp,
                "type": _stac_media_type(file_eds.get(fp, meta["editions"])),
                "title": os.path.basename(fp),
                "roles": ["data"],
                "grib:message_count": file_counts[fp],
            }
        else:
            for idx, (fp, cnt) in enumerate(sorted(file_counts.items())):
                stem = _stac_sanitize_id(os.path.basename(fp))
                key = stem if stem not in assets else f"{stem}_{idx}"
                assets[key] = {
                    "href": Path(fp).resolve().as_uri() if os.path.isabs(fp) else fp,
                    "type": _stac_media_type(file_eds.get(fp, meta["editions"])),
                    "title": os.path.basename(fp),
                    "roles": ["data"],
                    "grib:message_count": cnt,
                }

        item: dict[str, Any] = {
            "stac_version": "1.0.0",
            "stac_extensions": extensions,
            "type": "Feature",
            "id": str(item_id),
            "geometry": _stac_bbox_to_geometry(resolved_bbox) if resolved_bbox is not None else None,
            "properties": item_props,
            "links": [],
            "assets": assets,
        }
        if resolved_bbox is not None:
            item["bbox"] = list(resolved_bbox)
        if collection_id is not None:
            item["collection"] = str(collection_id)
        return item

    def to_stac_item(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        item_id: str | None = None,
        collection_id: str | None = None,
        asset_href: str | None = None,
        asset_key: str = "data",
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        include_spatial: bool = True,
        properties: Mapping[str, Any] | None = None,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Project matching catalog rows into a STAC v1.0 Item JSON dictionary."""
        rows = self.query_rows(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        if item_id is None:
            if len({r["file_path"] for r in rows}) == 1 and rows:
                resolved_id = _stac_sanitize_id(Path(rows[0]["file_path"]).stem)
            elif not self._is_memory:
                resolved_id = _stac_sanitize_id(f"{Path(self.db_path).stem}-item")
            else:
                resolved_id = "gribx-item"
        else:
            resolved_id = str(item_id)
        return self._rows_to_stac_item(
            rows,
            item_id=resolved_id,
            collection_id=collection_id,
            asset_href=asset_href,
            asset_key=asset_key,
            bbox=bbox,
            include_spatial=include_spatial,
            properties=properties,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
        )

    def to_stac_items(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        group_by: str = "file",
        collection_id: str | None = None,
        include_spatial: bool = True,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        **filters: Any,
    ) -> list[dict[str, Any]]:
        """Project matching catalog rows into a list of STAC v1.0 Item dicts grouped by ``group_by``."""
        if group_by not in ("file", "reference_time", "message"):
            raise ValueError(
                f"unsupported group_by {group_by!r}; expected 'file', 'reference_time', or 'message'"
            )
        rows = self.query_rows(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        if not rows:
            return []
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for idx, row in enumerate(rows):
            if group_by == "file":
                key = str(row["file_path"])
            elif group_by == "reference_time":
                key = f"{row['dataDate']:08d}_{row['dataTime']:04d}"
            else:
                key = f"{Path(row['file_path']).stem}_{row['msg_index']}_{row['subIndex']}_{idx}"
            grouped.setdefault(key, []).append(row)

        items: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        for key, grp_rows in grouped.items():
            base_id = _stac_sanitize_id(Path(key).stem if group_by == "file" else key)
            cand = base_id
            suffix = 1
            while cand in used_ids:
                cand = f"{base_id}-{suffix}"
                suffix += 1
            used_ids.add(cand)
            items.append(
                self._rows_to_stac_item(
                    grp_rows,
                    item_id=cand,
                    collection_id=collection_id,
                    include_spatial=include_spatial,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                )
            )
        return items

    def to_stac_collection(
        self,
        where: Any = None,
        *,
        filter_by_keys: Mapping[str, Any] | None = None,
        order_by: str | Sequence[str | tuple[str, str]] | None = None,
        limit: int | None = None,
        collection_id: str | None = None,
        title: str | None = None,
        description: str | None = None,
        license: str = "other",
        bbox: tuple[float, float, float, float] | Sequence[float] | None = None,
        include_spatial: bool = True,
        split_antimeridian: bool = False,
        include_items: bool = False,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """Project indexed catalog spatial/temporal bounds and metadata into STAC v1.0 Collection JSON."""
        rows = self.query_rows(
            where=where,
            filter_by_keys=filter_by_keys,
            order_by=order_by,
            limit=limit,
            **filters,
        )
        col_id = (
            str(collection_id)
            if collection_id is not None
            else (_stac_sanitize_id(Path(self.db_path).stem) if not self._is_memory else "gribx-catalog")
        )
        meta = self._collect_stac_metadata(rows)

        resolved_bbox: tuple[float, float, float, float] | None = None
        if bbox is not None:
            if len(bbox) != 4:
                raise ValueError(f"bbox must have 4 elements [west, south, east, north], got {bbox!r}")
            resolved_bbox = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        elif include_spatial and rows:
            resolved_bbox = self._resolve_rows_bbox(
                rows,
                prefer_local=prefer_local,
                definitions_path=definitions_path,
            )

        spatial_bboxes = (
            _stac_split_bbox(resolved_bbox, split_antimeridian=split_antimeridian)
            if resolved_bbox is not None
            else [[-180.0, -90.0, 180.0, 90.0]]
        )

        valids = meta["valid_times"]
        temporal_interval: list[str | None] = [valids[0], valids[-1]] if valids else [None, None]

        extensions: list[str] = []
        if meta["ref_times"] or meta["horizons"]:
            extensions.append("https://stac-extensions.github.io/forecast/v0.2.0/schema.json")

        summaries: dict[str, Any] = {
            "grib:message_count": len(rows),
            "grib:file_count": len(meta["file_msg_counts"]),
        }
        if meta["short_names"]:
            summaries["grib:shortName"] = meta["short_names"]
        if meta["param_ids"]:
            summaries["grib:paramId"] = meta["param_ids"]
        if meta["levtypes"]:
            summaries["grib:typeOfLevel"] = meta["levtypes"]
        if meta["levels"]:
            summaries["grib:level"] = meta["levels"]
        if meta["grid_types"]:
            summaries["grib:gridType"] = meta["grid_types"]
        if meta["centres"]:
            summaries["grib:centre"] = meta["centres"]
        if meta["ref_times"]:
            summaries["forecast:reference_time"] = meta["ref_times"]
        if meta["horizons"]:
            summaries["forecast:horizon"] = meta["horizons"]
        if not rows or resolved_bbox is None:
            summaries["grib:spatial_extent_inferred"] = False
        else:
            summaries["grib:spatial_extent_inferred"] = True

        file_sizes = {f["file_path"]: f["file_size"] for f in self.files()}
        assets: dict[str, dict[str, Any]] = {}
        for idx, (fp, cnt) in enumerate(sorted(meta["file_msg_counts"].items())):
            stem = _stac_sanitize_id(os.path.basename(fp))
            key = stem if stem not in assets else f"{stem}_{idx}"
            asset_obj: dict[str, Any] = {
                "href": Path(fp).resolve().as_uri() if os.path.isabs(fp) else fp,
                "type": _stac_media_type(meta["file_editions"].get(fp, meta["editions"])),
                "title": os.path.basename(fp),
                "roles": ["data"],
                "grib:message_count": cnt,
            }
            if fp in file_sizes:
                asset_obj["file:size"] = int(file_sizes[fp])
            assets[key] = asset_obj

        links: list[dict[str, Any]] = []
        if include_items and rows:
            for item in self._build_collection_items_links(rows, col_id):
                links.append(item)

        collection: dict[str, Any] = {
            "stac_version": "1.0.0",
            "stac_extensions": extensions,
            "type": "Collection",
            "id": col_id,
            "title": title or f"GRIB Catalog ({col_id})",
            "description": description
            or f"STAC v1.0 collection exported from gribx GribCatalog ({len(rows)} messages across {len(meta['file_msg_counts'])} files).",
            "license": str(license),
            "extent": {
                "spatial": {"bbox": spatial_bboxes},
                "temporal": {"interval": [temporal_interval]},
            },
            "summaries": summaries,
            "links": links,
            "assets": assets,
        }
        return collection

    @staticmethod
    def _build_collection_items_links(
        rows: Sequence[Mapping[str, Any]],
        collection_id: str,
    ) -> list[dict[str, Any]]:
        links: list[dict[str, Any]] = []
        seen_files: set[str] = set()
        for row in rows:
            fp = str(row["file_path"])
            if fp in seen_files:
                continue
            seen_files.add(fp)
            href = Path(fp).resolve().as_uri() if os.path.isabs(fp) else fp
            links.append(
                {
                    "rel": "item",
                    "href": href,
                    "type": "application/geo+json",
                    "title": f"{collection_id}/{Path(fp).stem}",
                }
            )
        return links

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()
        return int(row[0]) if row is not None else 0

    def _repr_summary(self) -> tuple[str | None, list[tuple[str, bool]], list[tuple[str, str]], bool]:
        from ._repr import display_path, format_bytes, format_range_or_list, format_value_list

        label = display_path(self.db_path)
        if getattr(self, "_conn", None) is None:
            return label, [("CLOSED", True)], [], True
        try:
            st = self.stats()
        except sqlite3.ProgrammingError:
            return label, [("CLOSED", True)], [], True

        badges: list[tuple[str, bool]] = [
            (f"{st['total_files']} files", False),
            (f"{st['total_messages']} messages", False),
            (format_bytes(st["total_bytes"]), False),
        ]
        if st.get("jump_info_count"):
            badges.append((f"jump={st['jump_info_count']}", False))

        fields: list[tuple[str, str]] = [
            ("db_path", str(st["db_path"])),
            ("files", str(st["total_files"])),
            ("messages", str(st["total_messages"])),
            ("total_size", format_bytes(st["total_bytes"])),
        ]
        if st.get("shortNames"):
            fields.append(("shortNames", format_value_list(st["shortNames"])))
        if st.get("dates"):
            fields.append(("dates", format_range_or_list(st["dates"])))
        return label, badges, fields, False

    def __repr__(self) -> str:
        from ._repr import render_text_card

        label, badges, fields, is_closed = self._repr_summary()
        return render_text_card(
            "gribx.GribCatalog",
            subtitle=label,
            badges=[b for b, _ in badges],
            fields=fields,
            empty_note="Catalog connection is closed." if is_closed else None,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        label, badges, fields, is_closed = self._repr_summary()
        return render_html_card(
            "gribx.GribCatalog",
            subtitle=label,
            badges=badges,
            fields=fields,
            empty_note="Catalog connection is closed." if is_closed else None,
        )


def _infer_catalog_geo_layout(
    grid_type: str,
    ni: Any,
    nj: Any,
    number_of_points: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Infer spatial dimension names and chunk shape purely from catalog SQLite columns."""
    if number_of_points <= 0:
        raise ValueError(f"invalid non-positive numberOfPoints {number_of_points}")
    if ni is not None and nj is not None:
        ni_i = int(ni)
        nj_i = int(nj)
        if ni_i > 0 and nj_i > 0 and ni_i * nj_i == number_of_points:
            if grid_type in ("regular_ll", "regular_gg", "var_res_lat_lon", "miller"):
                return ("latitude", "longitude"), (nj_i, ni_i)
            return ("y", "x"), (nj_i, ni_i)
    return ("values",), (number_of_points,)


def _stac_clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _stac_wrap_lon_180(lon: float) -> float:
    """Wrap longitude in degrees into [-180, 180], preserving +180 for positive inputs."""
    wrapped = ((float(lon) + 180.0) % 360.0) - 180.0
    if wrapped == -180.0 and lon > 0.0:
        return 180.0
    return _stac_clean_zero(wrapped)


def _stac_format_iso_utc(date_int: int, time_int: int) -> str | None:
    """Format GRIB YYYYMMDD date and HHMM time integers into RFC 3339 UTC timestamp."""
    if date_int <= 0:
        return None
    year = int(date_int) // 10000
    month = (int(date_int) // 100) % 100
    day = int(date_int) % 100
    hour = int(time_int) // 100
    minute = int(time_int) % 100
    try:
        dt = datetime.datetime(year, month, day, hour, minute, tzinfo=datetime.timezone.utc)
    except ValueError:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _stac_format_horizon(step_num: Any, step_units: Any) -> str | None:
    """Convert numeric GRIB forecast step and stepUnits to an ISO 8601 duration string."""
    if step_num is None:
        return None
    try:
        val = float(step_num)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    unit = int(step_units) if step_units is not None else 1
    unit_seconds = {
        0: 60.0,
        1: 3600.0,
        2: 86400.0,
        10: 10800.0,
        11: 21600.0,
        12: 43200.0,
        13: 1.0,
    }.get(unit)
    if unit_seconds is None:
        return None
    total_sec = int(round(val * unit_seconds))
    sign = "-" if total_sec < 0 else ""
    rem = abs(total_sec)
    days, rem = divmod(rem, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, seconds = divmod(rem, 60)
    time_parts: list[str] = []
    if hours:
        time_parts.append(f"{hours}H")
    if minutes:
        time_parts.append(f"{minutes}M")
    if seconds or (not days and not time_parts):
        time_parts.append(f"{seconds}S")
    date_part = f"{days}D" if days else ""
    time_part = ("T" + "".join(time_parts)) if time_parts else ""
    return f"{sign}P{date_part}{time_part}"


def _stac_lon_bounds_from_points(
    lons: Sequence[float],
    *,
    expected_global: bool = False,
    step_hint: float | None = None,
) -> tuple[float, float]:
    """Compute minimal covering longitude arc ``(west, east)`` in ``[-180, 180]``.

    Handles ``[0, 360]`` vs ``[-180, 180]``, prime-meridian crossing (e.g. ``[350, 10]``
    -> ``(-10, 10)``), antimeridian crossing (e.g. ``[170, 190]`` -> ``(170, -170)``),
    and true global grids (``(-180, 180)``) without naive min/max collapse.
    """
    if expected_global:
        return (-180.0, 180.0)
    if not lons:
        return (-180.0, 180.0)

    # Deduplicate on [0, 360) with micro-degree rounding to avoid floating-point seam jitter.
    norm = sorted({round(float(x) % 360.0, 9) % 360.0 for x in lons})
    if len(norm) == 1:
        pt = _stac_wrap_lon_180(norm[0])
        return (pt, pt)

    gaps = [norm[i + 1] - norm[i] for i in range(len(norm) - 1)]
    gaps.append((norm[0] + 360.0) - norm[-1])
    max_idx = max(range(len(gaps)), key=gaps.__getitem__)
    max_gap = gaps[max_idx]

    if step_hint is not None and step_hint > 0.0:
        if max_gap <= abs(step_hint) * 1.5 + 1e-6 and (360.0 - max_gap) >= 360.0 - abs(step_hint) * 2.0:
            return (-180.0, 180.0)
    elif len(norm) >= 24 and max_gap <= 15.0 + 1e-6 and (360.0 - max_gap) >= 340.0:
        return (-180.0, 180.0)

    arc_start = norm[(max_idx + 1) % len(norm)]
    arc_end = norm[max_idx]
    west = _stac_wrap_lon_180(arc_start)
    east = _stac_wrap_lon_180(arc_end)
    if west == 180.0 and east != 180.0:
        west = -180.0
    if east == -180.0 and west != -180.0:
        east = 180.0
    return (west, east)


def _stac_grid_bounds_from_spec(
    spec: Mapping[str, Any],
    coords_getter: Any = None,
) -> tuple[float, float, float, float] | None:
    """Extract ``(west, south, east, north)`` in ``[-180, 180] x [-90, 90]`` from ``grid_spec``."""
    family = str(spec.get("family") or spec.get("grid_type") or "")
    if family in ("regular_ll", "regular_gg"):
        lat_first = spec.get("lat_first")
        lat_last = spec.get("lat_last")
        lon_first = spec.get("lon_first")
        lon_last = spec.get("lon_last")
        if lat_first is None or lat_last is None or lon_first is None or lon_last is None:
            return None
        south = max(-90.0, min(float(lat_first), float(lat_last)))
        north = min(90.0, max(float(lat_first), float(lat_last)))
        ni = spec.get("ni")
        di = spec.get("di")
        scanning = spec.get("scanning") or {}
        i_neg = bool(scanning.get("i_scans_negatively", False))
        if ni is not None and di is not None and int(ni) > 1 and float(di) > 0.0:
            ni_i = int(ni)
            di_f = abs(float(di))
            is_global = abs(ni_i * di_f - 360.0) <= max(1e-4, di_f * 1e-3)
            if is_global:
                return (-180.0, south, 180.0, north)
            step = -di_f if i_neg else di_f
            # Include endpoints and midpoint/sample points to disambiguate arc direction cleanly.
            sample_count = min(ni_i, 720)
            if sample_count == ni_i:
                lons = [float(lon_first) + k * step for k in range(ni_i)]
            else:
                lons = [
                    float(lon_first) + round(k * (ni_i - 1) / (sample_count - 1)) * step
                    for k in range(sample_count)
                ]
            west, east = _stac_lon_bounds_from_points(lons, expected_global=False, step_hint=di_f)
            return (west, south, east, north)
        west, east = _stac_lon_bounds_from_points([float(lon_first), float(lon_last)])
        return (west, south, east, north)

    if family in ("reduced_gg", "healpix", "spherical_harmonics"):
        lat_first = spec.get("lat_first")
        lat_last = spec.get("lat_last")
        south = (
            max(-90.0, min(float(lat_first), float(lat_last)))
            if (lat_first is not None and lat_last is not None)
            else -90.0
        )
        north = (
            min(90.0, max(float(lat_first), float(lat_last)))
            if (lat_first is not None and lat_last is not None)
            else 90.0
        )
        return (-180.0, south, 180.0, north)

    if coords_getter is not None:
        try:
            gcoords = coords_getter()
            raw_lats = gcoords.get("latitudes")
            raw_lons = gcoords.get("longitudes")
            if raw_lats is not None and raw_lons is not None:
                lats_flat = [
                    float(v) for v in (raw_lats.ravel().tolist() if hasattr(raw_lats, "ravel") else raw_lats)
                ]
                lons_flat = [
                    float(v) for v in (raw_lons.ravel().tolist() if hasattr(raw_lons, "ravel") else raw_lons)
                ]
                if lats_flat and lons_flat:
                    south = max(-90.0, min(lats_flat))
                    north = min(90.0, max(lats_flat))
                    west, east = _stac_lon_bounds_from_points(lons_flat)
                    return (west, south, east, north)
        except Exception:
            pass

    lat_first = spec.get("lat_first")
    lat_last = spec.get("lat_last")
    lon_first = spec.get("lon_first")
    lon_last = spec.get("lon_last")
    if lat_first is not None and lat_last is not None and lon_first is not None and lon_last is not None:
        south = max(-90.0, min(float(lat_first), float(lat_last)))
        north = min(90.0, max(float(lat_first), float(lat_last)))
        west, east = _stac_lon_bounds_from_points([float(lon_first), float(lon_last)])
        return (west, south, east, north)
    return None


def _stac_merge_bboxes(
    bboxes: Sequence[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    """Merge multiple ``(west, south, east, north)`` boxes preserving antimeridian arcs."""
    if not bboxes:
        return None
    if len(bboxes) == 1:
        return bboxes[0]
    south = min(b[1] for b in bboxes)
    north = max(b[3] for b in bboxes)

    sample_lons: list[float] = []
    for w, _, e, _ in bboxes:
        if w <= -180.0 + 1e-9 and e >= 180.0 - 1e-9:
            return (-180.0, south, 180.0, north)
        w360 = float(w) % 360.0
        e360 = float(e) % 360.0
        span = (e360 - w360) % 360.0
        if span == 0.0 and abs(e - w) > 1e-9:
            return (-180.0, south, 180.0, north)
        steps = max(2, min(16, int(math.ceil(span / 15.0)) + 1)) if span > 0.0 else 1
        if steps == 1:
            sample_lons.append(w360)
        else:
            for k in range(steps):
                sample_lons.append((w360 + span * k / (steps - 1)) % 360.0)
    west, east = _stac_lon_bounds_from_points(sample_lons)
    return (west, south, east, north)


def _stac_bbox_to_geometry(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Convert ``(west, south, east, north)`` into RFC 7946 GeoJSON Polygon or split MultiPolygon."""
    w, s, e, n = bbox
    if w > e:
        poly_east = [[[w, s], [180.0, s], [180.0, n], [w, n], [w, s]]]
        poly_west = [[[-180.0, s], [e, s], [e, n], [-180.0, n], [-180.0, s]]]
        return {"type": "MultiPolygon", "coordinates": [poly_east, poly_west]}
    return {
        "type": "Polygon",
        "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]],
    }


def _stac_split_bbox(
    bbox: tuple[float, float, float, float],
    *,
    split_antimeridian: bool = False,
) -> list[list[float]]:
    w, s, e, n = bbox
    if split_antimeridian and w > e:
        return [[w, s, 180.0, n], [-180.0, s, e, n]]
    return [[w, s, e, n]]


def _stac_media_type(editions: set[int]) -> str:
    if editions == {1}:
        return "application/wmo-GRIB1"
    if editions == {2}:
        return "application/wmo-GRIB2"
    return "application/x-grib"


def _stac_sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip("-")
    return cleaned or "gribx-item"


__all__ = ["GribCatalog"]
