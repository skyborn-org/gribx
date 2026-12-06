"""Pure-Rust-backed spherical nearest-grid-point lookup with partial-range decoding."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from typing import Any, Literal, overload

from . import GribIndex, _open_lightweight_grib_index

sys.dont_write_bytecode = True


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
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any]]:
    """Find the ``k`` nearest grid points to ``(lat, lon)`` using JumpPlan partial decoding.

    Returns a list of dicts with ``index``, ``lat``, ``lon``, ``value``,
    ``distance_km``, and ``bearing_deg`` (or ``(points, stats)`` when
    ``return_stats=True``).
    """
    idx = _open_lightweight_grib_index(
        source,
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
