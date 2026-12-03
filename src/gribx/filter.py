"""Zero-subprocess pure-Rust GRIB1/GRIB2 filter, repack, compare, and header inspection APIs."""

from __future__ import annotations

import asyncio
import glob
import os
import sys
from collections.abc import Iterable, Sequence
from typing import Any

from . import (
    compare_grib_files,
    filter_grib_files,
    inspect_grib_headers,
    repack_grib_file,
)
from ._defs import defs_list_or_none

sys.dont_write_bytecode = True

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


__all__ = [
    "compare_grib",
    "filter_grib",
    "filter_grib_async",
    "inspect_grib",
    "repack_grib",
]
