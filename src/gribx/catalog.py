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
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ._query_utils import split_top_level_commas as _split_top_level_commas

sys.dont_write_bytecode = True

_SCHEMA_VERSION = 1
_DEFAULT_GRIB_EXTENSIONS = frozenset({".grib", ".grib2", ".grb", ".grb2"})
_DEFAULT_ARCHIVE_EXTENSIONS = (
    ".grib.gz",
    ".grib2.gz",
    ".grb.gz",
    ".grb2.gz",
    ".grib.zst",
    ".grib2.zst",
    ".grb.zst",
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
    "jump_info_json",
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
    jump_info_json
) VALUES (
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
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
            expanded_num, s_val, e_val, step_val = _expand_numeric_range(
                start_s, end_s, by_s, as_int=as_int
            )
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
                    return (
                        f"({range_col} >= ? AND {range_col} <= ? AND "
                        f"(({range_col} - ?) % ?) = 0)"
                    )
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

    if col not in _LITERAL_SLASH_COLS and any(
        isinstance(item, str) and "/" in item for item in items
    ):
        sub_parts = [_compile_key_value_sql(raw_key, item, params, residuals) for item in items]
        return sub_parts[0] if len(sub_parts) == 1 else "(" + " OR ".join(sub_parts) + ")"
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
        jump_info_json,
    ) = row
    step_val: Any
    if step_num is not None:
        step_val = int(step_num) if float(step_num).is_integer() else step_num
    else:
        step_val = end_step
    level_val: Any = int(level) if float(level).is_integer() else level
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
        "dataType": row["dataType"],
        "gridType": row["gridType"],
        "md5GridSection": row["md5GridSection"],
        "packingType": row["packingType"],
        "bitsPerValue": row["bitsPerValue"],
        "numberOfPoints": row["numberOfPoints"],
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

        if self.readonly:
            if self._is_memory:
                raise ValueError("cannot open an in-memory catalog in readonly mode")
            if not os.path.exists(self.db_path):
                raise FileNotFoundError(f"catalog database not found: {self.db_path!r}")
            uri = f"file:{Path(self.db_path).as_posix()}?mode=ro"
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
            now_ns = str(time.time_ns())
            self._conn.execute(
                "INSERT OR IGNORE INTO catalog_meta(key, value) VALUES ('schema_version', ?)",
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
        if to_scan:
            from . import _gribx_rs
            from ._defs import defs_list_or_none

            defs_list = defs_list_or_none(definitions_path)
            scans = _gribx_rs.scan_catalog_files(
                to_scan,
                include_jump_info=use_jump_info,
                prefer_local=prefer_local,
                skip_corrupted=skip_corrupted,
                definitions_path=defs_list,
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
        return where_sql, params, residuals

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
        order_sql = _normalize_order_by(order_by)
        sql = f"{_ROW_SELECT_SQL.strip()} {where_sql} {order_sql}".strip()
        if limit is not None:
            lim = int(limit)
            if lim < 0:
                raise ValueError(f"limit must be non-negative, got {limit}")
            sql += " LIMIT ?"
            params.append(lim)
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
        order_sql = _normalize_order_by(order_by)
        sql = f"{_ROW_SELECT_SQL.strip()} {where_sql} {order_sql}".strip()
        if limit is not None and not residuals:
            lim = int(limit)
            if lim < 0:
                raise ValueError(f"limit must be non-negative, got {limit}")
            sql += " LIMIT ?"
            params.append(lim)

        raw_rows = self._conn.execute(sql, params).fetchall()
        out = [_row_tuple_to_dict(r) for r in raw_rows]
        if residuals:
            out = [
                row
                for row in out
                if all(_matches_residual(row, rk, rv) for rk, rv in residuals)
            ]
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
        sql = (
            "SELECT COUNT(*) FROM messages AS m JOIN files AS f ON m.file_id = f.file_id "
            f"{where_sql}"
        )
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

    def __len__(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()
        return int(row[0]) if row is not None else 0

    def __repr__(self) -> str:
        st = self.stats()
        return (
            f"GribCatalog(db_path={self.db_path!r}, files={st['total_files']}, "
            f"messages={st['total_messages']})"
        )


__all__ = ["GribCatalog"]
