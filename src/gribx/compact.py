"""Compact valid-value decoding, NumPy MaskedArray helpers, and Arrow C Data Interface wrappers."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from . import GribArrowArray, _open_lightweight_grib_index

sys.dont_write_bytecode = True


def compact_to_masked_array(
    values: Any,
    validity_bitmap: Any = None,
    n_total: int | None = None,
    *,
    fill_value: float | None = None,
    shape: tuple[int, ...] | None = None,
    copy: bool = False,
) -> np.ma.MaskedArray:
    """Build a ``numpy.ma.MaskedArray`` from compact ``(values, validity_bitmap)`` or ``GribArrowArray``.

    Parameters
    ----------
    values:
        1D NumPy array of valid values (without NaN padding), or a ``GribArrowArray``.
    validity_bitmap:
        Optional packed LSB-first ``uint8`` validity bitmap (bit ``i`` == 1 iff valid).
        When ``None``, all elements are treated as unmasked (``np.ma.nomask``).
    n_total:
        Total logical element count. Required when ``validity_bitmap`` is provided and
        ``shape`` is omitted.
    fill_value:
        Fill value stored in ``MaskedArray.fill_value`` and at masked positions. Defaults to ``np.nan``.
    shape:
        Optional target shape for the resulting ``MaskedArray``.
    copy:
        Force a copy when ``validity_bitmap`` is ``None``.
    """
    fill = np.nan if fill_value is None else fill_value

    if isinstance(values, GribArrowArray):
        masked = values.to_masked(fill_value=float(fill))
        if shape is not None:
            masked = masked.reshape(shape)
        return masked

    vals_arr = np.array(values, copy=copy) if copy else np.asarray(values)
    if validity_bitmap is None:
        if n_total is not None and len(vals_arr) != n_total:
            raise ValueError(
                f"n_total ({n_total}) does not match len(values) ({len(vals_arr)})"
            )
        if shape is not None:
            vals_arr = vals_arr.reshape(shape)
        return np.ma.MaskedArray(vals_arr, mask=np.ma.nomask, fill_value=fill)

    if n_total is None:
        if shape is not None:
            n_total = int(np.prod(shape))
        else:
            raise ValueError(
                "n_total or shape is required when validity_bitmap is provided"
            )

    bmp_arr = np.asarray(validity_bitmap, dtype=np.uint8)
    need_bytes = (n_total + 7) // 8
    if bmp_arr.ndim != 1 or len(bmp_arr) < need_bytes:
        raise ValueError(
            f"validity_bitmap must be 1D uint8 with at least {need_bytes} bytes for n_total={n_total}"
        )

    valid_u8 = np.unpackbits(bmp_arr[:need_bytes], bitorder="little", count=n_total)
    valid_mask = valid_u8.view(np.bool_)
    n_valid = int(valid_u8.sum())
    if len(vals_arr) != n_valid:
        raise ValueError(
            f"values length ({len(vals_arr)}) does not match valid bit count ({n_valid})"
        )

    dense = np.full(n_total, fill, dtype=vals_arr.dtype)
    if n_valid > 0:
        dense[valid_mask] = vals_arr
    mask: np.ndarray = ~valid_mask
    if shape is not None:
        dense = dense.reshape(shape)
        mask = mask.reshape(shape)
    return np.ma.MaskedArray(dense, mask=mask, fill_value=fill)


def decode_compact(
    source: Any,
    index: int = 0,
    *,
    dtype: str = "float32",
    apply_alternative_row_scan: bool = False,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decode one GRIB submessage into compact ``(values, validity_bitmap)`` without NaN padding."""
    idx = _open_lightweight_grib_index(source, **kwargs)
    return idx.decode_one_compact(
        index,
        dtype=dtype,
        apply_alternative_row_scan=apply_alternative_row_scan,
    )


def decode_masked(
    source: Any,
    index: int = 0,
    *,
    dtype: str = "float32",
    fill_value: float | None = None,
    apply_alternative_row_scan: bool = False,
    reshape: bool = False,
    **kwargs: Any,
) -> np.ma.MaskedArray:
    """Decode one GRIB submessage as a ``numpy.ma.MaskedArray`` using compact decode."""
    idx = _open_lightweight_grib_index(source, **kwargs)
    meta = idx.meta_one(index)
    n_total = int(meta["numberOfPoints"])
    shape: tuple[int, ...] | None = None
    if reshape and not meta.get("pl"):
        ni = meta.get("Ni")
        nj = meta.get("Nj")
        if ni is not None and nj is not None and int(ni) * int(nj) == n_total:
            shape = (int(nj), int(ni))
    vals, bmp = idx.decode_one_compact(
        index,
        dtype=dtype,
        apply_alternative_row_scan=apply_alternative_row_scan,
    )
    return compact_to_masked_array(
        vals,
        bmp,
        n_total=n_total,
        fill_value=fill_value,
        shape=shape,
    )


def decode_arrow(
    source: Any,
    index: int = 0,
    *,
    dtype: str = "float32",
    apply_alternative_row_scan: bool = False,
    **kwargs: Any,
) -> GribArrowArray:
    """Decode one GRIB submessage into a zero-copy ``GribArrowArray`` supporting ``__arrow_c_array__``."""
    idx = _open_lightweight_grib_index(source, **kwargs)
    return idx.decode_arrow(
        index,
        dtype=dtype,
        apply_alternative_row_scan=apply_alternative_row_scan,
    )
