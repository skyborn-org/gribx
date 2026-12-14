"""Opt-in ecCodes fallback decoder for unsupported packings or >24-bit JPEG2000."""

from __future__ import annotations

import tempfile
from typing import Any

import numpy as np


def _load_grib_handle(eccodes, raw_msg: bytes, sub_index: int):
    if sub_index < 0:
        raise IndexError(f"sub_index must be non-negative, got {sub_index}")
    if sub_index == 0:
        return eccodes.codes_new_from_message(raw_msg)

    eccodes.codes_grib_multi_support_on()
    with tempfile.TemporaryFile() as tmp:
        tmp.write(raw_msg)
        tmp.seek(0)
        for cur in range(sub_index + 1):
            gid = eccodes.codes_grib_new_from_file(tmp)
            if gid is None:
                raise IndexError(
                    f"sub_index {sub_index} out of range for GRIB message (stopped at {cur})"
                )
            if cur == sub_index:
                return gid
            eccodes.codes_release(gid)
    raise IndexError(f"sub_index {sub_index} out of range for GRIB message")


def decode_with_eccodes_fallback(
    raw_msg: bytes,
    sub_index: int = 0,
    *,
    dtype: str = "float32",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Decode one GRIB1/GRIB2 message (or submessage) via an opt-in ``eccodes`` installation.

    Parameters
    ----------
    raw_msg:
        Raw bytes of the single GRIB message (as returned by ``GribIndex.raw_message_bytes``).
    sub_index:
        Zero-based submessage index inside a multi-field GRIB2 message.
    dtype:
        Output NumPy floating dtype (``"float32"`` or ``"float64"``).
    missing_value:
        Replacement value for GRIB bitmap/missing entries.
    apply_alternative_row_scan:
        When ``True`` and ``alternativeRowScanning == 1`` on a 2D regular grid, reverse odd rows.
    shape:
        Optional 2D ``(ny, nx)`` grid shape hint for alternative row scanning.
    """
    try:
        import eccodes
    except ImportError as exc:
        raise ImportError(
            "Opt-in fallback requires `eccodes`. Install with `pip install gribx[eccodes]`."
        ) from exc

    np_dtype: np.dtype[Any]
    if dtype in ("float32", "f32"):
        np_dtype = np.dtype(np.float32)
    elif dtype in ("float64", "f64"):
        np_dtype = np.dtype(np.float64)
    else:
        raise ValueError(f"unsupported dtype '{dtype}', expected 'float32' or 'float64'")

    gid = _load_grib_handle(eccodes, raw_msg, sub_index)
    try:
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        bitmap_present = bool(
            eccodes.codes_is_defined(gid, "bitmapPresent")
            and eccodes.codes_get(gid, "bitmapPresent")
        )
        num_missing = (
            int(eccodes.codes_get(gid, "numberOfMissing"))
            if eccodes.codes_is_defined(gid, "numberOfMissing")
            else 0
        )
        mvm_used = (
            int(eccodes.codes_get(gid, "missingValueManagementUsed"))
            if eccodes.codes_is_defined(gid, "missingValueManagementUsed")
            else 0
        )
        missing_mask: np.ndarray | None = None
        if bitmap_present and eccodes.codes_is_defined(gid, "bitmap"):
            bmap = np.asarray(eccodes.codes_get_array(gid, "bitmap"), dtype=np.int64)
            if bmap.size == vals.size:
                missing_mask = bmap == 0
        if missing_mask is None and (bitmap_present or num_missing > 0 or mvm_used != 0):
            mv = (
                float(eccodes.codes_get(gid, "missingValue"))
                if eccodes.codes_is_defined(gid, "missingValue")
                else 9999.0
            )
            if not np.isnan(mv):
                missing_mask = vals == mv

        if apply_alternative_row_scan and eccodes.codes_is_defined(gid, "alternativeRowScanning"):
            if eccodes.codes_get(gid, "alternativeRowScanning"):
                ny_nx = None
                if shape is not None and len(shape) == 2:
                    ny_nx = shape
                elif not (
                    eccodes.codes_is_defined(gid, "PLPresent")
                    and eccodes.codes_get(gid, "PLPresent") == 1
                ):
                    if eccodes.codes_is_defined(gid, "Nj") and eccodes.codes_is_defined(gid, "Ni"):
                        ny = int(eccodes.codes_get(gid, "Nj"))
                        nx = int(eccodes.codes_get(gid, "Ni"))
                    elif eccodes.codes_is_defined(gid, "Ny") and eccodes.codes_is_defined(gid, "Nx"):
                        ny = int(eccodes.codes_get(gid, "Ny"))
                        nx = int(eccodes.codes_get(gid, "Nx"))
                    else:
                        ny, nx = 0, 0
                    if ny > 0 and nx > 0 and ny * nx == vals.size:
                        ny_nx = (ny, nx)
                if ny_nx is not None:
                    grid2d = vals.copy().reshape(ny_nx)
                    grid2d[1::2, :] = grid2d[1::2, ::-1]
                    vals = grid2d.reshape(-1)
                    if missing_mask is not None:
                        mask2d = missing_mask.copy().reshape(ny_nx)
                        mask2d[1::2, :] = mask2d[1::2, ::-1]
                        missing_mask = mask2d.reshape(-1)

        out = vals.astype(np_dtype, copy=True)
        if missing_mask is not None and np.any(missing_mask):
            out[missing_mask] = np_dtype.type(missing_value)
        return np.ascontiguousarray(out)
    finally:
        eccodes.codes_release(gid)


def repack_with_eccodes(
    raw_msg: bytes,
    packing_type: str = "grid_jpeg",
    *,
    bits_per_value: int | None = None,
    decimal_scale_factor: int | None = None,
) -> bytes:
    """Re-encode one GRIB2 message to ``packing_type`` via an opt-in ``eccodes`` installation."""
    try:
        import eccodes
    except ImportError as exc:
        raise ImportError(
            "Opt-in fallback requires `eccodes`. Install with `pip install gribx[eccodes]`."
        ) from exc

    gid = eccodes.codes_new_from_message(raw_msg)
    try:
        vals = eccodes.codes_get_values(gid)
        eccodes.codes_set(gid, "packingType", packing_type)
        if bits_per_value is not None:
            eccodes.codes_set(gid, "bitsPerValue", int(bits_per_value))
        if decimal_scale_factor is not None:
            eccodes.codes_set(gid, "decimalScaleFactor", int(decimal_scale_factor))
        eccodes.codes_set_values(gid, vals)
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)
