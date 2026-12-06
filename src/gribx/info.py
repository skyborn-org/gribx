"""Zero-NumPy/zero-xarray pure-Python GRIB1/GRIB2 summary inspection (``gribx info``)."""

from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import GribIndex, _open_lightweight_grib_index
from ._defs import defs_list_or_none
from .filter import _compile_mars_matcher, inspect_grib

sys.dont_write_bytecode = True

_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "param": ("shortName", "paramId"),
    "shortName": ("shortName", "paramId"),
    "levtype": ("typeOfLevel",),
    "typeOfLevel": ("typeOfLevel",),
    "levelist": ("level",),
    "level": ("level",),
    "date": ("dataDate",),
    "dataDate": ("dataDate",),
    "time": ("dataTime",),
    "dataTime": ("dataTime",),
    "step": ("step", "endStep", "stepRange"),
    "endStep": ("endStep", "stepRange"),
    "type": ("dataType",),
    "dataType": ("dataType",),
    "edition": ("edition", "editionNumber"),
    "editionNumber": ("editionNumber", "edition"),
    "perturbationNumber": ("number",),
    "number": ("number",),
    "numberOfForecastsInEnsemble": ("totalNumber",),
    "totalNumber": ("totalNumber",),
}

_NUM_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


def _format_human_bytes(nbytes: int | None) -> str | None:
    if nbytes is None:
        return None
    if nbytes < 1024:
        return f"{nbytes} B"
    val = float(nbytes)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        val /= 1024.0
        if val < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}"
    return f"{nbytes} B"


def _normalize_number(val: Any) -> int | float:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val) if val.is_integer() else val
    return int(val) if str(val).lstrip("+-").isdigit() else float(val)


def _format_level_summary(levels: Sequence[int | float]) -> str:
    if not levels:
        return "-"
    if len(levels) == 1:
        return str(levels[0])
    if len(levels) <= 6:
        return ", ".join(str(lv) for lv in levels)
    if all(isinstance(lv, int) for lv in levels):
        first = int(levels[0])
        last = int(levels[-1])
        if last - first + 1 == len(levels) and list(levels) == list(range(first, last + 1)):
            return f"{first}..{last} ({len(levels)} levels)"
    return f"{levels[0]}, {levels[1]}, ..., {levels[-1]} ({len(levels)} levels)"


def _step_value_for_meta(meta: Mapping[str, Any]) -> Any:
    if "step" in meta and meta["step"] is not None:
        return meta["step"]
    start = meta.get("startStep")
    end = meta.get("endStep")
    step_range = meta.get("stepRange")
    if start is not None and end is not None and start != end and step_range is not None:
        return step_range
    if end is not None:
        return end
    if step_range is not None:
        return step_range
    return start


def _step_sort_key(val: Any) -> tuple[int, float, str]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return (0, float(val), "")
    s = str(val).strip()
    if _NUM_RE.match(s):
        return (0, float(s), s)
    return (1, 0.0, s)


def _strip_cast(raw_key: str) -> str:
    base, _, cast = raw_key.partition(":")
    if cast in ("i", "d", "s", "int", "float", "str"):
        return base.strip()
    return raw_key.strip()


def _meta_candidates(meta: Mapping[str, Any], raw_key: str) -> list[Any]:
    key = _strip_cast(raw_key)
    candidates: list[Any] = []
    if key == "step":
        sv = _step_value_for_meta(meta)
        if sv is not None:
            candidates.append(sv)
    alias_keys = _KEY_ALIASES.get(key, (key,))
    for ak in alias_keys:
        if ak in meta and meta[ak] is not None:
            v = meta[ak]
            if v not in candidates:
                candidates.append(v)
    return candidates


def _split_top_level_commas(raw: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escape = False
    for ch in raw:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and quote is not None:
            buf.append(ch)
            escape = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
            buf.append(ch)
            continue
        if ch == "," and quote is None:
            piece = "".join(buf).strip()
            if piece:
                parts.append(piece)
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _compile_mapping_predicate(mapping: Mapping[str, Any]) -> Callable[[Mapping[str, Any], int], bool]:
    compiled: list[tuple[str, Callable[[Any], bool]]] = [
        (str(k), _compile_mars_matcher(str(k), v)) for k, v in mapping.items()
    ]

    def _pred(meta: Mapping[str, Any], _idx: int) -> bool:
        for key, fn in compiled:
            cands = _meta_candidates(meta, key)
            if not cands or not any(fn(c) for c in cands):
                return False
        return True

    return _pred


def _tokenize_where(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        two = expr[i : i + 2]
        if two in ("&&", "||", "==", "!=", "<>", "<=", ">="):
            tokens.append(("OP", two))
            i += 2
            continue
        if ch in ("(", ")", ",", "!", "=", "<", ">"):
            kind = "OP" if ch in ("!", "=", "<", ">") else ch
            tokens.append((kind, ch))
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n:
                c = expr[i]
                if c == "\\" and i + 1 < n:
                    buf.append(expr[i + 1])
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                buf.append(c)
                i += 1
            tokens.append(("STR", "".join(buf)))
            continue
        j = i
        while j < n and not expr[j].isspace() and expr[j] not in ("(", ")", ",", "!", "=", "<", ">", "&", "|"):
            j += 1
        word = expr[i:j]
        upper = word.upper()
        if upper in ("AND", "OR", "NOT"):
            tokens.append(("KW", upper))
        else:
            tokens.append(("WORD", word))
        i = j
    return tokens


def _coerce_compare_pair(lhs: Any, rhs_tok_kind: str, rhs_raw: str) -> tuple[Any, Any] | None:
    if rhs_tok_kind == "STR":
        if isinstance(lhs, (int, float)) and not isinstance(lhs, bool) and _NUM_RE.match(rhs_raw):
            return float(lhs), float(rhs_raw)
        return str(lhs), rhs_raw
    if rhs_raw.lower() in ("true", "false"):
        rhs_b = rhs_raw.lower() == "true"
        if isinstance(lhs, bool):
            return lhs, rhs_b
        if isinstance(lhs, (int, float)):
            return bool(lhs), rhs_b
        return str(lhs).lower(), rhs_raw.lower()
    if _NUM_RE.match(rhs_raw):
        try:
            return float(lhs), float(rhs_raw)
        except (TypeError, ValueError):
            return None
    return str(lhs), rhs_raw


class _WhereExprCompiler:
    """Minimal zero-dependency recursive-descent compiler for ``where`` strings."""

    def __init__(self, text: str) -> None:
        self.tokens = _tokenize_where(text)
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def compile(self) -> Callable[[Mapping[str, Any], int], bool]:
        if not self.tokens:
            return lambda _m, _i: True
        fn = self._parse_comma_and()
        if self.peek() is not None:
            raise ValueError(f"unexpected token {self.peek()!r} in where expression")
        return fn

    def _parse_comma_and(self) -> Callable[[Mapping[str, Any], int], bool]:
        parts = [self._parse_or()]
        while (tok := self.peek()) is not None and tok[0] == ",":
            self.consume()
            if self.peek() is None:
                break
            parts.append(self._parse_or())
        if len(parts) == 1:
            return parts[0]
        return lambda m, idx: all(p(m, idx) for p in parts)

    def _parse_or(self) -> Callable[[Mapping[str, Any], int], bool]:
        parts = [self._parse_and()]
        while (tok := self.peek()) is not None and (
            (tok[0] == "OP" and tok[1] == "||") or (tok[0] == "KW" and tok[1] == "OR")
        ):
            self.consume()
            parts.append(self._parse_and())
        if len(parts) == 1:
            return parts[0]
        return lambda m, idx: any(p(m, idx) for p in parts)

    def _parse_and(self) -> Callable[[Mapping[str, Any], int], bool]:
        parts = [self._parse_not()]
        while (tok := self.peek()) is not None and (
            (tok[0] == "OP" and tok[1] == "&&") or (tok[0] == "KW" and tok[1] == "AND")
        ):
            self.consume()
            parts.append(self._parse_not())
        if len(parts) == 1:
            return parts[0]
        return lambda m, idx: all(p(m, idx) for p in parts)

    def _parse_not(self) -> Callable[[Mapping[str, Any], int], bool]:
        tok = self.peek()
        if tok is not None and ((tok[0] == "OP" and tok[1] == "!") or (tok[0] == "KW" and tok[1] == "NOT")):
            self.consume()
            inner = self._parse_not()
            return lambda m, idx: not inner(m, idx)
        return self._parse_atom()

    def _parse_atom(self) -> Callable[[Mapping[str, Any], int], bool]:
        tok = self.peek()
        if tok is None:
            raise ValueError("unexpected end of where expression")
        if tok[0] == "(":
            self.consume()
            inner = self._parse_or()
            close = self.peek()
            if close is None or close[0] != ")":
                raise ValueError("unclosed '(' in where expression")
            self.consume()
            return inner
        if tok[0] == "WORD" and tok[1] == "defined":
            self.consume()
            if self.peek() != ("(", "("):
                raise ValueError("expected '(' after defined")
            self.consume()
            key_tok = self.consume()
            if self.peek() != (")", ")"):
                raise ValueError("expected ')' after defined(key)")
            self.consume()
            key = key_tok[1]
            return lambda m, _idx: bool(_meta_candidates(m, key))

        key_tok = self.consume()
        if key_tok[0] != "WORD":
            raise ValueError(f"expected key in where expression, got {key_tok[1]!r}")
        key = key_tok[1]
        op_tok = self.peek()
        if op_tok is None or op_tok[0] != "OP" or op_tok[1] not in ("=", "==", "!=", "<>", "<", "<=", ">", ">="):
            raise ValueError(f"expected comparison operator after {key!r}")
        op = self.consume()[1]
        val_tok = self.peek()
        if val_tok is None or val_tok[0] not in ("WORD", "STR"):
            raise ValueError(f"expected value after {key} {op}")
        val_kind, val_raw = self.consume()

        if op in ("=", "==", "!=", "<>"):
            negate = op in ("!=", "<>")
            matcher = _compile_mars_matcher(key, val_raw)

            def _eval_eq(meta: Mapping[str, Any], idx: int) -> bool:
                if _strip_cast(key) in ("msg_index", "count"):
                    target = idx if _strip_cast(key) == "msg_index" else idx + 1
                    ok = matcher(target)
                    return (not ok) if negate else ok
                cands = _meta_candidates(meta, key)
                ok = bool(cands) and any(matcher(c) for c in cands)
                return (not ok) if negate else ok

            return _eval_eq

        def _eval_cmp(meta: Mapping[str, Any], idx: int) -> bool:
            if _strip_cast(key) in ("msg_index", "count"):
                cands: list[Any] = [idx if _strip_cast(key) == "msg_index" else idx + 1]
            else:
                cands = _meta_candidates(meta, key)
            for c in cands:
                pair = _coerce_compare_pair(c, val_kind, val_raw)
                if pair is None:
                    continue
                lhs_v, rhs_v = pair
                try:
                    if op == "<" and lhs_v < rhs_v:
                        return True
                    if op == "<=" and lhs_v <= rhs_v:
                        return True
                    if op == ">" and lhs_v > rhs_v:
                        return True
                    if op == ">=" and lhs_v >= rhs_v:
                        return True
                except TypeError:
                    continue
            return False

        return _eval_cmp


def _compile_where_predicates_py(where: Any) -> list[Callable[[Mapping[str, Any], int], bool]]:
    if where is None:
        return []
    if isinstance(where, Mapping):
        return [_compile_mapping_predicate(where)]
    if isinstance(where, str):
        clauses = [where]
    elif isinstance(where, Sequence) and not isinstance(where, (bytes, bytearray)):
        clauses = list(where)
    else:
        raise TypeError(f"unsupported where type: {type(where).__name__}")

    preds: list[Callable[[Mapping[str, Any], int], bool]] = []
    for clause in clauses:
        if isinstance(clause, Mapping):
            preds.append(_compile_mapping_predicate(clause))
            continue
        text = str(clause).strip()
        if not text:
            continue
        has_expr_ops = any(op in text for op in ("==", "!=", "<>", "<=", ">=", "<", ">", "&&", "||", "defined(", "(", ")")) or bool(
            re.search(r"(?i)\b(?:and|or|not)\b", text)
        )
        if not has_expr_ops and "=" in text:
            kv: dict[str, Any] = {}
            for item in _split_top_level_commas(text):
                if "=" not in item:
                    raise ValueError(f"expected 'key=value' in where clause, got {item!r}")
                k, v = item.split("=", 1)
                val_s = v.strip()
                if len(val_s) >= 2 and val_s[0] == val_s[-1] and val_s[0] in ('"', "'"):
                    val_s = val_s[1:-1]
                kv[k.strip()] = val_s
            if kv:
                preds.append(_compile_mapping_predicate(kv))
        else:
            preds.append(_WhereExprCompiler(text).compile())
    return preds


def _has_nonempty_where(where: Any) -> bool:
    if where is None:
        return False
    if isinstance(where, Mapping):
        return bool(where)
    if isinstance(where, str):
        return bool(where.strip())
    if isinstance(where, Sequence) and not isinstance(where, (bytes, bytearray)):
        return any(_has_nonempty_where(c) for c in where)
    return True


def _summarize_grid_spec(grid_id: int, spec: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "grid_id": grid_id,
        "family": spec.get("family"),
        "gridType": spec.get("grid_type"),
        "template_number": spec.get("template_number"),
        "number_of_points": spec.get("number_of_points"),
        "md5_grid_section": spec.get("md5_grid_section"),
    }
    ni = spec.get("ni")
    nj = spec.get("nj")
    if ni is not None:
        out["ni"] = ni
    if nj is not None:
        out["nj"] = nj
    if ni is not None and nj is not None:
        out["shape"] = [nj, ni]

    optional_keys = (
        "grid_name",
        "gaussian_kind",
        "is_octahedral",
        "N",
        "lat_first",
        "lat_last",
        "lon_first",
        "lon_last",
        "di",
        "dj",
        "projection",
        "dx_m",
        "dy_m",
        "lad",
        "lov",
        "latin1",
        "latin2",
        "orientation_of_grid",
        "south_pole_on_plane",
        "lat_south_pole",
        "lon_south_pole",
        "angle_of_rotation",
        "standard_parallel",
        "central_longitude",
        "lat0",
        "lon0",
        "scale_factor",
        "false_easting",
        "false_northing",
        "stretching_factor",
        "lat_stretching_pole",
        "lon_stretching_pole",
        "lap",
        "lop",
        "nr",
        "nside",
        "ordering",
        "grid_point_position",
        "J",
        "K",
        "M",
        "truncation",
        "uuid",
        "number_of_grid_used",
        "number_of_grid_in_reference",
        "uv_relative_to_grid",
        "scanning",
        "earth",
    )
    for key in optional_keys:
        if key in spec and spec[key] is not None:
            out[key] = spec[key]
    return out


def _coerce_defs(definitions_path: Any) -> list[str] | None:
    if definitions_path is None:
        return None
    if isinstance(definitions_path, (str, os.PathLike)):
        return [os.fspath(definitions_path)]
    return defs_list_or_none(definitions_path)


def _prepare_source(source: Any) -> tuple[Any, str | None, int | None]:
    if isinstance(source, GribIndex):
        return source, None, None
    if isinstance(source, (str, os.PathLike)):
        path_str = os.fspath(source)
        return path_str, path_str, os.path.getsize(path_str)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return source, None, len(source)
    if isinstance(source, io.BytesIO):
        if source.closed:
            raise ValueError("I/O operation on closed file.")
        raw = source.getvalue() if source.tell() == 0 else source.read()
        return raw, None, len(raw)
    read_fn = getattr(source, "read", None)
    if callable(read_fn):
        raw = read_fn()
        if isinstance(raw, (bytearray, memoryview)):
            raw = bytes(raw)
        return raw, None, len(raw) if isinstance(raw, bytes) else None
    if isinstance(source, (list, tuple)):
        total_len = sum(len(c) for c in source) if all(isinstance(c, (bytes, bytearray, memoryview)) for c in source) else None
        return source, None, total_len
    path_str = os.fspath(source)
    return path_str, path_str, os.path.getsize(path_str)


def info_grib(
    source: Any,
    *,
    where: Any = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    prefer_local: bool = False,
    definitions_path: Any = None,
    skip_corrupted: bool = False,
) -> dict[str, Any]:
    """Return a pure-Python ``ncdump -h`` / ``cdo sinfon``-style summary dict without importing NumPy or xarray."""
    prepared, source_path, file_size_bytes = _prepare_source(source)
    defs_list = _coerce_defs(definitions_path)

    idx = _open_lightweight_grib_index(
        prepared,
        prefer_local=prefer_local,
        definitions_path=defs_list,
        read_pv=False,
        skip_corrupted=skip_corrupted,
    )
    total_messages = len(idx)
    metas = idx.metadata() if total_messages > 0 else []
    skipped_offsets = list(getattr(idx, "skipped_offsets", []))

    has_where = _has_nonempty_where(where)
    has_fbk = bool(filter_by_keys)
    filtered = has_where or has_fbk

    matched_indices = list(range(total_messages))
    if has_where and total_messages > 0:
        is_str_where = isinstance(where, str) or (
            isinstance(where, Sequence)
            and not isinstance(where, (bytes, bytearray))
            and all(isinstance(c, str) for c in where)
        )
        if source_path is not None and is_str_where:
            clauses = [where] if isinstance(where, str) else [c for c in where if c.strip()]
            if clauses:
                recs = inspect_grib(
                    source_path,
                    where=clauses,
                    include_keys=["msg_index"],
                    skip_corrupted=skip_corrupted,
                    prefer_local=prefer_local,
                    definitions_path=defs_list,
                )
                allowed = {int(r["msg_index"]) for r in recs}
                matched_indices = [i for i in matched_indices if i in allowed]
        else:
            preds = _compile_where_predicates_py(where)
            if preds:
                matched_indices = [
                    i for i in matched_indices if all(pred(metas[i], i) for pred in preds)
                ]

    if has_fbk and matched_indices:
        fbk_pred = _compile_mapping_predicate(filter_by_keys or {})
        matched_indices = [i for i in matched_indices if fbk_pred(metas[i], i)]

    editions_set: set[int] = set()
    packing_counts: dict[str, int] = {}
    bpv_set: set[int] = set()
    bitmap_msg_count = 0
    missing_msg_count = 0
    total_missing_values = 0

    data_dates: set[int] = set()
    data_times: set[int] = set()
    validity_dates: set[int] = set()
    validity_times: set[int] = set()
    steps_seen: set[Any] = set()
    step_types: set[str] = set()
    data_types: set[str] = set()
    centres: set[str] = set()

    grids: list[dict[str, Any]] = []
    grid_key_to_id: dict[tuple[Any, ...], int] = {}
    grid_msg_counts: dict[int, int] = {}

    vcoord_first_idx: dict[str, int] = {}
    vcoord_levels: dict[str, set[int | float]] = {}

    var_order: list[tuple[str, str, str, str, str]] = []
    var_groups: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    for msg_idx in matched_indices:
        m = metas[msg_idx]
        ed = int(m.get("edition", 2))
        editions_set.add(ed)

        pk = str(m.get("packingType") or "unknown")
        packing_counts[pk] = packing_counts.get(pk, 0) + 1
        if m.get("bitsPerValue") is not None:
            bpv_set.add(int(m["bitsPerValue"]))

        bmp = bool(m.get("bitmapPresent"))
        n_miss = int(m.get("numberOfMissing") or 0)
        mv_mgmt = int(m.get("missingValueManagementUsed") or 0)
        if bmp:
            bitmap_msg_count += 1
        if bmp or n_miss > 0 or mv_mgmt > 0:
            missing_msg_count += 1
        total_missing_values += n_miss

        if m.get("dataDate") is not None:
            data_dates.add(int(m["dataDate"]))
        if m.get("dataTime") is not None:
            data_times.add(int(m["dataTime"]))
        if m.get("validityDate") is not None:
            validity_dates.add(int(m["validityDate"]))
        if m.get("validityTime") is not None:
            validity_times.add(int(m["validityTime"]))
        sv = _step_value_for_meta(m)
        if sv is not None:
            steps_seen.add(sv)
        if m.get("stepType"):
            step_types.add(str(m["stepType"]))
        if m.get("dataType"):
            data_types.add(str(m["dataType"]))
        if m.get("centre"):
            centres.add(str(m["centre"]))

        gkey = (
            m.get("md5GridSection"),
            m.get("gridType"),
            m.get("numberOfPoints"),
            ed,
        )
        gid = grid_key_to_id.get(gkey)
        if gid is None:
            gid = len(grids) + 1
            grid_key_to_id[gkey] = gid
            spec = idx.grid_spec(msg_idx)
            grids.append(_summarize_grid_spec(gid, spec))
            grid_msg_counts[gid] = 0
        grid_msg_counts[gid] += 1

        tol = str(m.get("typeOfLevel") or "unknown")
        lvl_norm = _normalize_number(m.get("level", 0))
        if tol not in vcoord_first_idx:
            vcoord_first_idx[tol] = msg_idx
            vcoord_levels[tol] = set()
        vcoord_levels[tol].add(lvl_norm)

        sn = str(m.get("shortName") or "unknown")
        cf_var = str(m.get("cfVarName") or sn)
        vname = str(m.get("name") or sn)
        units = str(m.get("units") or "unknown")
        vkey = (sn, cf_var, vname, units, tol)
        grp = var_groups.get(vkey)
        if grp is None:
            var_order.append(vkey)
            grp = {
                "shortName": sn,
                "cfVarName": cf_var,
                "paramId": m.get("paramId"),
                "name": vname,
                "units": units,
                "typeOfLevel": tol,
                "_levels": set(),
                "_editions": set(),
                "_packings": set(),
                "_grid_ids": set(),
                "bitmap_present": False,
                "message_count": 0,
            }
            var_groups[vkey] = grp
        grp["_levels"].add(lvl_norm)
        grp["_editions"].add(ed)
        grp["_packings"].add(pk)
        grp["_grid_ids"].add(gid)
        if bmp or n_miss > 0 or mv_mgmt > 0:
            grp["bitmap_present"] = True
        grp["message_count"] += 1

    for g in grids:
        g["message_count"] = grid_msg_counts[g["grid_id"]]

    vertical_coords_list: list[dict[str, Any]] = []
    for tol, first_idx in vcoord_first_idx.items():
        vc = idx.vertical_coords(index=first_idx)
        lvls = sorted(vcoord_levels[tol])
        vertical_coords_list.append(
            {
                "typeOfLevel": tol,
                "coordinate_system": vc.get("coordinate_system"),
                "units": vc.get("units"),
                "levels": lvls,
                "level_count": len(lvls),
                "level_summary": _format_level_summary(lvls),
                "nv": vc.get("nv", 0),
                "n_model_levels": vc.get("n_model_levels"),
            }
        )

    variables: list[dict[str, Any]] = []
    for vkey in var_order:
        grp = var_groups[vkey]
        lvls = sorted(grp.pop("_levels"))
        eds = sorted(grp.pop("_editions"))
        pks = sorted(grp.pop("_packings"))
        gids = sorted(grp.pop("_grid_ids"))
        grp["levels"] = lvls
        grp["level_count"] = len(lvls)
        grp["level_summary"] = _format_level_summary(lvls)
        grp["editions"] = eds
        grp["packing_types"] = pks
        grp["grid_ids"] = gids
        variables.append(grp)

    sorted_dates = sorted(data_dates)
    sorted_times = sorted(data_times)
    sorted_val_dates = sorted(validity_dates)
    sorted_val_times = sorted(validity_times)
    sorted_steps = sorted(steps_seen, key=_step_sort_key)

    return {
        "source": source_path,
        "file_size_bytes": file_size_bytes,
        "file_size_human": _format_human_bytes(file_size_bytes),
        "editions": sorted(editions_set),
        "total_messages": total_messages,
        "matched_messages": len(matched_indices),
        "filtered": filtered,
        "skipped_corrupted_offsets": skipped_offsets,
        "grids": grids,
        "packing_types": sorted(packing_counts),
        "packing_counts": {k: packing_counts[k] for k in sorted(packing_counts)},
        "bits_per_value": sorted(bpv_set),
        "bitmap_present": bitmap_msg_count > 0,
        "bitmap_message_count": bitmap_msg_count,
        "has_missing_values": missing_msg_count > 0,
        "missing_value_message_count": missing_msg_count,
        "total_missing_values": total_missing_values,
        "coverage": {
            "data_dates": sorted_dates,
            "data_times": sorted_times,
            "date_range": [sorted_dates[0], sorted_dates[-1]] if sorted_dates else None,
            "validity_dates": sorted_val_dates,
            "validity_times": sorted_val_times,
            "steps": sorted_steps,
            "step_types": sorted(step_types),
            "data_types": sorted(data_types),
            "centres": sorted(centres),
        },
        "vertical_coordinates": vertical_coords_list,
        "variables": variables,
    }


def _format_num(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def _format_grid_line(g: Mapping[str, Any]) -> str:
    gid = g.get("grid_id", 1)
    gtype = g.get("gridType") or g.get("family") or "unknown"
    gname = g.get("grid_name")
    gkind = g.get("gaussian_kind")
    label = str(gtype)
    if gname and gkind:
        label = f"{gtype} ({gname}, {gkind})"
    elif gname:
        label = f"{gtype} ({gname})"

    ni = g.get("ni")
    nj = g.get("nj")
    npts = g.get("number_of_points")
    if ni is not None and nj is not None and npts is not None:
        shape_str = f"{ni} x {nj} ({npts} pts)"
    elif npts is not None:
        shape_str = f"{npts} pts"
    else:
        shape_str = "-"

    extras: list[str] = []
    if g.get("N") is not None:
        extras.append(f"N={g['N']}")
    if g.get("lat_first") is not None and g.get("lat_last") is not None:
        extras.append(f"lat=[{_format_num(g['lat_first'])} .. {_format_num(g['lat_last'])}]")
    if g.get("lon_first") is not None and g.get("lon_last") is not None:
        extras.append(f"lon=[{_format_num(g['lon_first'])} .. {_format_num(g['lon_last'])}]")
    if g.get("di") is not None:
        extras.append(f"di={_format_num(g['di'])}")
    if g.get("dj") is not None:
        extras.append(f"dj={_format_num(g['dj'])}")
    if g.get("dx_m") is not None and g.get("dy_m") is not None:
        extras.append(f"dx={_format_num(g['dx_m'])} m dy={_format_num(g['dy_m'])} m")
    if g.get("lad") is not None:
        extras.append(f"LaD={_format_num(g['lad'])}")
    if g.get("lov") is not None:
        extras.append(f"LoV={_format_num(g['lov'])}")
    if g.get("latin1") is not None:
        extras.append(f"Latin1={_format_num(g['latin1'])}")
    if g.get("latin2") is not None:
        extras.append(f"Latin2={_format_num(g['latin2'])}")
    if g.get("lat_south_pole") is not None and g.get("lon_south_pole") is not None:
        extras.append(
            f"south_pole=({_format_num(g['lat_south_pole'])}, {_format_num(g['lon_south_pole'])})"
        )
    if g.get("angle_of_rotation") is not None:
        extras.append(f"rot={_format_num(g['angle_of_rotation'])}")
    if g.get("nside") is not None:
        extras.append(f"Nside={g['nside']}")
    if g.get("ordering") is not None:
        extras.append(f"ordering={g['ordering']}")
    if g.get("J") is not None and g.get("K") is not None and g.get("M") is not None:
        extras.append(f"J={g['J']} K={g['K']} M={g['M']}")
    if g.get("uuid") is not None:
        extras.append(f"uuid={g['uuid']}")
    if g.get("message_count") is not None:
        extras.append(f"msgs={g['message_count']}")

    parts = [f"  #{gid} {label}", shape_str, *extras]
    return "  ".join(parts)


def _format_list_preview(items: Sequence[Any], max_items: int = 8) -> str:
    if not items:
        return "-"
    if len(items) <= max_items:
        return ", ".join(str(x) for x in items)
    return f"{items[0]} .. {items[-1]} ({len(items)} distinct)"


def format_info_summary(summary: Mapping[str, Any]) -> str:
    """Format an ``info_grib()`` summary dictionary in ``ncdump -h`` / ``cdo sinfon`` style."""
    src = summary.get("source") or "<in-memory>"
    fsize_h = summary.get("file_size_human")
    fsize_b = summary.get("file_size_bytes")
    if fsize_h is not None and fsize_b is not None:
        size_part = f" ({fsize_h}, {fsize_b} bytes)" if fsize_b >= 1024 else f" ({fsize_b} bytes)"
    else:
        size_part = ""

    lines: list[str] = [f"gribx info: {src}{size_part}"]

    editions = summary.get("editions") or []
    ed_str = ", ".join(f"GRIB{e}" for e in editions) if editions else "-"
    total = int(summary.get("total_messages", 0))
    matched = int(summary.get("matched_messages", 0))
    filtered = bool(summary.get("filtered", False))

    if filtered:
        msg_str = f"{matched} / {total} matched"
    else:
        msg_str = f"{total}"
    lines.append(f"Edition(s) : {ed_str}")
    lines.append(f"Messages   : {msg_str}")

    if matched == 0:
        lines.append("No matching GRIB messages.")
        return "\n".join(lines)

    cov = summary.get("coverage") or {}
    centres = cov.get("centres") or []
    dtypes = cov.get("data_types") or []
    lines.append(f"Centre     : {_format_list_preview(centres)} | Data type: {_format_list_preview(dtypes)}")

    packings = summary.get("packing_types") or []
    bpvs = summary.get("bits_per_value") or []
    bpv_str = f" ({', '.join(f'{b}-bit' for b in bpvs)})" if bpvs else ""
    lines.append(f"Packing    : {_format_list_preview(packings)}{bpv_str}")

    bmp_present = bool(summary.get("bitmap_present"))
    has_missing = bool(summary.get("has_missing_values"))
    bmp_msgs = int(summary.get("bitmap_message_count", 0))
    miss_msgs = int(summary.get("missing_value_message_count", 0))
    miss_vals = int(summary.get("total_missing_values", 0))
    if bmp_present:
        bmp_str = f"present ({bmp_msgs}/{matched} messages; {miss_vals} missing values)"
    elif has_missing:
        bmp_str = f"none (secondary missing-value mgmt in {miss_msgs}/{matched} messages)"
    else:
        bmp_str = "none"
    lines.append(f"Bitmap     : {bmp_str}")

    dates = cov.get("data_dates") or []
    times = cov.get("data_times") or []
    steps = cov.get("steps") or []
    stypes = cov.get("step_types") or []
    formatted_times = [
        f"{int(t):04d}" if isinstance(t, (int, float)) or str(t).isdigit() else str(t)
        for t in times
    ]
    lines.append(
        f"Dates      : {_format_list_preview(dates)} | Times: {_format_list_preview(formatted_times)}"
    )
    stype_suffix = f" (stepType: {_format_list_preview(stypes)})" if stypes else ""
    lines.append(f"Steps      : {_format_list_preview(steps)}{stype_suffix}")

    grids = summary.get("grids") or []
    lines.append("")
    lines.append(f"Grids ({len(grids)}):")
    for g in grids:
        lines.append(_format_grid_line(g))

    vcoords = summary.get("vertical_coordinates") or []
    if vcoords:
        lines.append("")
        lines.append(f"Vertical Coordinates ({len(vcoords)}):")
        for vc in vcoords:
            tol = vc.get("typeOfLevel", "unknown")
            cs = vc.get("coordinate_system") or "unknown"
            u = vc.get("units") or "-"
            n_lvls = vc.get("level_count", 0)
            lvl_sum = vc.get("level_summary", "-")
            extra_vc = ""
            if vc.get("n_model_levels") is not None:
                extra_vc = f", model_levels={vc['n_model_levels']}"
            lines.append(f"  {tol} ({cs}, {u}{extra_vc}): {n_lvls} level(s) [{lvl_sum}]")

    variables = summary.get("variables") or []
    lines.append("")
    lines.append(f"Variables ({len(variables)}):")
    cols = ["shortName", "cfVarName", "name", "units", "typeOfLevel", "levels", "msgs"]
    rows: list[list[str]] = []
    widths = {c: len(c) for c in cols}
    for v in variables:
        row = [
            str(v.get("shortName", "-")),
            str(v.get("cfVarName", "-")),
            str(v.get("name", "-")),
            str(v.get("units", "-")),
            str(v.get("typeOfLevel", "-")),
            f"{v.get('level_summary', '-')} ({v.get('level_count', 0)})",
            str(v.get("message_count", 0)),
        ]
        for c, cell in zip(cols, row):
            if len(cell) > widths[c]:
                widths[c] = len(cell)
        rows.append(row)

    if rows:
        header = "  ".join(c.ljust(widths[c]) for c in cols)
        lines.append("  " + header)
        lines.append("  " + ("-" * len(header)))
        for row in rows:
            formatted_cells = [
                cell.rjust(widths[c]) if c == "msgs" else cell.ljust(widths[c])
                for c, cell in zip(cols, row)
            ]
            lines.append("  " + "  ".join(formatted_cells))

    return "\n".join(lines)


__all__ = ["format_info_summary", "info_grib"]
