"""Zero-subprocess pure-Rust GRIB1/GRIB2 filter, repack, compare, and header inspection APIs."""

from __future__ import annotations

import asyncio
import datetime
import glob
import os
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal, overload

from . import (
    compare_grib_files,
    filter_grib_files,
    inspect_grib_headers,
    repack_grib_file,
    validate_grib_bytes,
    validate_grib_files,
)
from ._defs import defs_list_or_none

_ASYNC_DEFAULT_CONCURRENCY = 4


def _coerce_input_list(
    inputs: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[str]:
    if isinstance(inputs, (str, os.PathLike)):
        raw = os.fspath(inputs)
        if glob.has_magic(raw):
            matched = sorted(glob.glob(raw, recursive=True))
            if not matched:
                raise FileNotFoundError(f"no GRIB files matched {raw!r}")
            return matched
        return [raw]
    out: list[str] = []
    for item in inputs:
        s = os.fspath(item)
        if glob.has_magic(s):
            out.extend(sorted(glob.glob(s, recursive=True)))
        else:
            out.append(s)
    if not out:
        raise ValueError("at least one input GRIB path is required")
    return out


def filter_grib(
    inputs: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    rules: str | None = None,
    rule_file: str | os.PathLike[str] | None = None,
    where: Any = None,
    set_keys: Any = None,
    output: str | os.PathLike[str] | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    edition: int | None = None,
    append: bool = False,
    atomic: bool = True,
    workers: int | None = None,
    definitions_path: Sequence[str] | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any]:
    """Filter, split, mutate, or repack GRIB1/GRIB2 files in pure Rust with zero subprocesses."""
    input_paths = _coerce_input_list(inputs)
    rule_path_str = os.fspath(rule_file) if rule_file is not None else None
    output_str = os.fspath(output) if output is not None else None
    return filter_grib_files(
        input_paths,
        rule_text=rules,
        rule_path=rule_path_str,
        where_clauses=where,
        set_keys=set_keys,
        output_template=output_str,
        packing=packing,
        bits_per_value=bits_per_value,
        decimal_scale_factor=decimal_scale_factor,
        edition=edition,
        append=append,
        atomic=atomic,
        workers=workers,
        definitions_path=defs_list_or_none(definitions_path),
        compression=compression,
        compression_level=compression_level,
        progress=progress,
    )


async def filter_grib_async(
    inputs: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    rules: str | None = None,
    rule_file: str | os.PathLike[str] | None = None,
    where: Any = None,
    set_keys: Any = None,
    output: str | os.PathLike[str] | None = None,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    edition: int | None = None,
    append: bool = False,
    atomic: bool = True,
    workers: int | None = None,
    definitions_path: Sequence[str] | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
    semaphore: asyncio.Semaphore | None = None,
    max_concurrency: int = _ASYNC_DEFAULT_CONCURRENCY,
) -> dict[str, Any]:
    """Async zero-subprocess wrapper over :func:`filter_grib` with bounded concurrency."""
    sem = semaphore if semaphore is not None else asyncio.Semaphore(max(1, int(max_concurrency)))
    async with sem:
        await asyncio.sleep(0)
        return await asyncio.to_thread(
            filter_grib,
            inputs,
            rules=rules,
            rule_file=rule_file,
            where=where,
            set_keys=set_keys,
            output=output,
            packing=packing,
            bits_per_value=bits_per_value,
            decimal_scale_factor=decimal_scale_factor,
            edition=edition,
            append=append,
            atomic=atomic,
            workers=workers,
            definitions_path=definitions_path,
            compression=compression,
            compression_level=compression_level,
            progress=progress,
        )


def repack_grib(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    packing: str | None = None,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
    edition: int | None = None,
    set_keys: Any = None,
    atomic: bool = True,
    workers: int | None = None,
    definitions_path: Sequence[str] | None = None,
    compression: Literal["auto", "none", "gzip", "zstd"] | str = "auto",
    compression_level: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any]:
    """Repack a GRIB1/GRIB2 file to target packing/precision in bounded-memory Rust wavefronts."""
    return repack_grib_file(
        os.fspath(input_path),
        os.fspath(output_path),
        packing=packing,
        bits_per_value=bits_per_value,
        decimal_scale_factor=decimal_scale_factor,
        edition=edition,
        set_keys=set_keys,
        atomic=atomic,
        workers=workers,
        definitions_path=defs_list_or_none(definitions_path),
        compression=compression,
        compression_level=compression_level,
        progress=progress,
    )


def compare_grib(
    path_a: str | os.PathLike[str],
    path_b: str | os.PathLike[str],
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    header_only: bool = False,
    limit: int | None = None,
    check_metadata: bool = True,
    check_packing: bool = False,
    workers: int | None = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any]:
    """Compare two GRIB1/GRIB2 files in parallel (metadata and decoded data values)."""
    return compare_grib_files(
        os.fspath(path_a),
        os.fspath(path_b),
        atol=atol,
        rtol=rtol,
        header_only=header_only,
        limit=limit,
        check_metadata=check_metadata,
        check_packing=check_packing,
        workers=workers,
        prefer_local=prefer_local,
        definitions_path=defs_list_or_none(definitions_path),
        progress=progress,
    )


def inspect_grib(
    path: str | os.PathLike[str],
    *,
    where: Any = None,
    limit: int | None = None,
    include_keys: Sequence[str] | None = None,
    skip_corrupted: bool = False,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Inspect GRIB1/GRIB2 message headers via seek-only scanner without decoding Section 7."""
    return inspect_grib_headers(
        os.fspath(path),
        where_clauses=where,
        limit=limit,
        include_keys=list(include_keys) if include_keys is not None else None,
        skip_corrupted=skip_corrupted,
        prefer_local=prefer_local,
        definitions_path=defs_list_or_none(definitions_path),
    )


def _walk_dir_files(root: str) -> list[str]:
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            fpath = os.path.join(dirpath, fname)
            if os.path.isfile(fpath):
                files.append(fpath)
    return files


def _expand_validate_inputs(
    inputs: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> tuple[list[str], bool]:
    if isinstance(inputs, (str, os.PathLike)):
        raw = os.fspath(inputs)
        if glob.has_magic(raw):
            matched = sorted(p for p in glob.glob(raw, recursive=True) if os.path.isfile(p))
            if not matched:
                raise FileNotFoundError(f"no GRIB files matched {raw!r}")
            return matched, True
        if os.path.isdir(raw):
            matched = _walk_dir_files(raw)
            if not matched:
                raise FileNotFoundError(f"no GRIB files found in directory {raw!r}")
            return matched, True
        if not os.path.exists(raw):
            raise FileNotFoundError(f"No such file or directory: {raw!r}")
        return [raw], False

    out: list[str] = []
    for item in inputs:
        s = os.fspath(item)
        if glob.has_magic(s):
            out.extend(sorted(p for p in glob.glob(s, recursive=True) if os.path.isfile(p)))
        elif os.path.isdir(s):
            out.extend(_walk_dir_files(s))
        else:
            if not os.path.exists(s):
                raise FileNotFoundError(f"No such file or directory: {s!r}")
            out.append(s)
    if not out:
        raise ValueError("at least one input GRIB path is required")
    return out, True


@overload
def check_grib(
    inputs: bytes | bytearray | memoryview,
    *,
    strict: bool = False,
    workers: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any]: ...


@overload
def check_grib(
    inputs: list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...],
    *,
    strict: bool = False,
    workers: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> list[dict[str, Any]]: ...


@overload
def check_grib(
    inputs: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    strict: bool = False,
    workers: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any] | list[dict[str, Any]]: ...


def check_grib(
    inputs: str | os.PathLike[str] | bytes | bytearray | memoryview | Iterable[str | os.PathLike[str]],
    *,
    strict: bool = False,
    workers: int | None = None,
    progress: bool | Literal["auto", "tty", "line", "off"] | Callable[[dict[str, Any]], None] = False,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Validate GRIB1/GRIB2 structure across files, directories, globs, or bytes.

    By default (``strict=False``), inspects headers, section lengths, section numbers/sequence,
    Section 6/3 bitmap lengths vs grid point counts, and trailing ``7777`` markers without
    decompressing Section 7 payloads. Set ``strict=True`` to also verify Section 7 payload decode.
    """
    if isinstance(inputs, (bytes, bytearray, memoryview)):
        return validate_grib_bytes(inputs, strict=strict)
    paths, is_multi = _expand_validate_inputs(inputs)
    reports = validate_grib_files(paths, strict=strict, workers=workers, progress=progress)
    return reports if is_multi else reports[0]


_LEVTYPE_ABBREVS: dict[str, str] = {
    "pl": "isobaricInhPa",
    "sfc": "surface",
    "ml": "hybrid",
    "pt": "theta",
    "pv": "potentialVorticity",
}
_MARS_DATE_KEYS: frozenset[str] = frozenset(
    {"date", "dataDate", "validityDate", "indexingDate", "monthlyVerificationDate"}
)
_MARS_NUMERIC_KEYS: frozenset[str] = frozenset(
    {
        "level",
        "levelist",
        "topLevel",
        "bottomLevel",
        "step",
        "startStep",
        "endStep",
        "dataTime",
        "validityTime",
        "edition",
        "editionNumber",
        "paramId",
        "number",
        "totalNumber",
        "subCentre",
        "discipline",
        "parameterCategory",
        "parameterNumber",
        "table2Version",
        "gribTablesVersionNo",
        "tablesVersion",
        "localTablesVersion",
        "significanceOfReferenceTime",
        "productionStatusOfProcessedData",
        "productDefinitionTemplateNumber",
        "typeOfFirstFixedSurface",
        "typeOfSecondFixedSurface",
        "bitsPerValue",
        "stepUnits",
        "numberOfPoints",
        "numberOfMissing",
        "numberOfCodedValues",
        "localDefinitionNumber",
    }
)
_MARS_SLASH_KEYS: frozenset[str] = (
    _MARS_DATE_KEYS
    | _MARS_NUMERIC_KEYS
    | frozenset(
        {
            "stepRange",
            "time",
            "valid_time",
            "param",
            "shortName",
            "levtype",
            "typeOfLevel",
            "centre",
            "marsClass",
            "marsType",
            "marsStream",
            "class",
            "type",
            "stream",
            "expver",
            "experimentVersionNumber",
            "dataType",
            "stepType",
            "gridType",
            "packingType",
            "msg_index",
            "count",
        }
    )
)


def _parse_yyyymmdd_ordinal(text: str) -> int:
    t = text.strip()
    if len(t) != 8 or not t.isdigit():
        raise ValueError(f"invalid calendar YYYYMMDD date {text!r}")
    return datetime.date(int(t[:4]), int(t[4:6]), int(t[6:8])).toordinal()


def _int_to_ordinal(val: Any) -> int | None:
    try:
        if isinstance(val, str):
            return _parse_yyyymmdd_ordinal(val)
        n = int(val)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    try:
        return datetime.date(n // 10000, (n // 100) % 100, n % 100).toordinal()
    except ValueError:
        return None


def _compile_mars_single_matcher(base_key: str, cast: str, raw: Any) -> Callable[[Any], bool]:
    if isinstance(raw, str):
        trimmed = raw.strip()
        if base_key == "param":
            if trimmed.isdigit():
                pid = int(trimmed)
                return lambda v: (
                    not isinstance(v, bool)
                    and (
                        (isinstance(v, int) and v == pid)
                        or (isinstance(v, float) and v == pid)
                        or (isinstance(v, str) and v.strip() == trimmed)
                    )
                )
            return lambda v: str(v) == raw
        if base_key == "levtype":
            canon = _LEVTYPE_ABBREVS.get(trimmed)
            if canon is not None and canon != raw:
                return lambda v: v == raw or v == canon
            return lambda v: v == raw
        if cast != "str" and base_key in _MARS_DATE_KEYS:
            if len(trimmed) == 8 and trimmed.isdigit():
                _parse_yyyymmdd_ordinal(trimmed)
                target_int = int(trimmed)
                return lambda v: (
                    not isinstance(v, bool)
                    and (
                        (isinstance(v, int) and v == target_int)
                        or (isinstance(v, float) and v == target_int)
                        or (isinstance(v, str) and v.strip() == trimmed)
                    )
                )
        if cast != "str" and (
            base_key in _MARS_DATE_KEYS
            or base_key in _MARS_NUMERIC_KEYS
            or cast in ("int", "float")
        ):
            try:
                num_i = int(trimmed)
                return lambda v: (
                    not isinstance(v, bool)
                    and (
                        (isinstance(v, (int, float)) and v == num_i)
                        or (isinstance(v, str) and v.strip() == trimmed)
                    )
                )
            except ValueError:
                try:
                    num_f = float(trimmed)
                    return lambda v: (
                        not isinstance(v, bool) and isinstance(v, (int, float)) and v == num_f
                    )
                except ValueError:
                    pass
        return lambda v: v == raw

    if callable(raw):
        return lambda v: bool(raw(v))
    if isinstance(raw, slice):

        def _match_slice(v: Any) -> bool:
            if v is None or v == "undef" or isinstance(v, bool):
                return False
            try:
                if raw.start is not None and v < raw.start:
                    return False
                if raw.stop is not None and v > raw.stop:
                    return False
            except TypeError:
                return False
            return True

        return _match_slice
    if isinstance(raw, re.Pattern):
        return lambda v: v is not None and bool(raw.search(str(v)))
    if isinstance(raw, bool):
        b_int = int(raw)
        return lambda v: (
            (isinstance(v, bool) and v == raw)
            or (not isinstance(v, bool) and isinstance(v, (int, float)) and v == b_int)
        )
    if isinstance(raw, (int, float)):
        return lambda v: not isinstance(v, bool) and isinstance(v, (int, float)) and v == raw
    return lambda v: v == raw


def _compile_mars_matcher(raw_key: str, raw_val: Any) -> Callable[[Any], bool]:
    """Compile a MARS-aware predicate (ranges, `/`-lists, aliases) for one key."""
    base_key, _, cast = raw_key.partition(":")
    if isinstance(raw_val, range):
        return lambda v: (
            not isinstance(v, bool)
            and isinstance(v, (int, float))
            and (isinstance(v, int) or v.is_integer())
            and int(v) in raw_val
        )
    if isinstance(raw_val, (list, tuple, set, frozenset)):
        preds = [_compile_mars_matcher(raw_key, item) for item in raw_val]
        return lambda v: any(p(v) for p in preds)

    if isinstance(raw_val, str) and "/" in raw_val and base_key in _MARS_SLASH_KEYS:
        parts = [p.strip() for p in raw_val.split("/")]
        if any(not p for p in parts):
            raise ValueError(f"invalid empty segment in MARS list/range {raw_val!r}")
        is_range = (len(parts) == 3 and parts[1].lower() == "to") or (
            len(parts) == 5 and parts[1].lower() == "to" and parts[3].lower() == "by"
        )
        if is_range:
            start_s, end_s = parts[0], parts[2]
            by_s = parts[4] if len(parts) == 5 else None
            is_date = base_key in _MARS_DATE_KEYS or (
                len(start_s) == 8
                and len(end_s) == 8
                and start_s.isdigit()
                and end_s.isdigit()
                and base_key not in _MARS_NUMERIC_KEYS
            )
            if is_date:
                s_ord = _parse_yyyymmdd_ordinal(start_s)
                e_ord = _parse_yyyymmdd_ordinal(end_s)
                step_days = int(by_s) if by_s is not None else 1
                if step_days == 0:
                    raise ValueError(f"MARS range stride '/by/0' cannot be zero in {raw_val!r}")

                def _match_date(v: Any) -> bool:
                    cand = _int_to_ordinal(v)
                    if cand is None:
                        return False
                    if step_days > 0:
                        return s_ord <= cand <= e_ord and (cand - s_ord) % step_days == 0
                    return e_ord <= cand <= s_ord and (s_ord - cand) % (-step_days) == 0

                return _match_date

            try:
                s_i = int(start_s)
                e_i = int(end_s)
                b_i = int(by_s) if by_s is not None else 1
                if b_i == 0:
                    raise ValueError(f"MARS range stride '/by/0' cannot be zero in {raw_val!r}")

                def _match_int_range(v: Any) -> bool:
                    if isinstance(v, bool):
                        return False
                    if isinstance(v, int):
                        iv = v
                    elif isinstance(v, float):
                        if not v.is_integer():
                            return False
                        iv = int(v)
                    elif isinstance(v, str):
                        try:
                            iv = int(v.strip())
                        except ValueError:
                            return False
                    else:
                        return False
                    if b_i > 0:
                        return s_i <= iv <= e_i and (iv - s_i) % b_i == 0
                    return e_i <= iv <= s_i and (s_i - iv) % (-b_i) == 0

                return _match_int_range
            except ValueError:
                s_f = float(start_s)
                e_f = float(end_s)
                b_f = float(by_s) if by_s is not None else 1.0
                if b_f == 0.0:
                    raise ValueError(f"MARS range stride '/by/0' cannot be zero in {raw_val!r}")

                def _match_float_range(v: Any) -> bool:
                    if isinstance(v, bool):
                        return False
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        return False
                    tol = 1e-9 * (1.0 + max(abs(fv), abs(s_f), abs(e_f)))
                    in_bounds = (
                        (s_f - tol <= fv <= e_f + tol)
                        if b_f > 0.0
                        else (e_f - tol <= fv <= s_f + tol)
                    )
                    if not in_bounds:
                        return False
                    k = round((fv - s_f) / b_f)
                    return abs(fv - (s_f + k * b_f)) <= tol

                return _match_float_range

        preds = [_compile_mars_single_matcher(base_key, cast, seg) for seg in parts]
        return lambda v: any(p(v) for p in preds)

    return _compile_mars_single_matcher(base_key, cast, raw_val)


__all__ = [
    "check_grib",
    "compare_grib",
    "filter_grib",
    "filter_grib_async",
    "inspect_grib",
    "repack_grib",
]
