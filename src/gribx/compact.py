"""Compact valid-value decoding, NumPy MaskedArray helpers, and Arrow C Data Interface wrappers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import GribArrowArray, GribArrowStream, GribDlpackBuffer, GribIndex, _open_lightweight_grib_index
from ._source import normalize_usable_grid_md5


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
            raise ValueError(f"n_total ({n_total}) does not match len(values) ({len(vals_arr)})")
        if shape is not None:
            vals_arr = vals_arr.reshape(shape)
        return np.ma.MaskedArray(vals_arr, mask=np.ma.nomask, fill_value=fill)

    if n_total is None:
        if shape is not None:
            n_total = int(np.prod(shape))
        else:
            raise ValueError("n_total or shape is required when validity_bitmap is provided")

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
        raise ValueError(f"values length ({len(vals_arr)}) does not match valid bit count ({n_valid})")

    dense: np.ndarray[Any, Any] = np.full(n_total, fill, dtype=vals_arr.dtype)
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
        from .fieldlist import _infer_shape_from_meta

        inferred = _infer_shape_from_meta(meta)
        if len(inferred) == 2:
            shape = inferred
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


def _normalize_indices_arg(indices: int | Sequence[int] | slice | None, total: int) -> list[int] | None:
    if indices is None:
        return None
    if isinstance(indices, bool):
        raise TypeError("indices must be an int, sequence of ints, slice, or None, not bool")
    if isinstance(indices, slice):
        return list(range(*indices.indices(total)))
    if isinstance(indices, int):
        return [indices]
    if isinstance(indices, np.ndarray):
        if indices.ndim != 1:
            raise ValueError(f"indices array must be 1D, got shape {indices.shape}")
        return [int(v) for v in indices.tolist()]
    return [int(v) for v in indices]


def decode_arrow_stream(
    source: Any,
    indices: int | Sequence[int] | slice | None = None,
    *,
    dtype: str = "float32",
    apply_alternative_row_scan: bool = False,
    include_coords: bool = False,
    metadata_keys: Sequence[str] | None = None,
    batch_size: int = 1,
    **kwargs: Any,
) -> GribArrowStream:
    """Export one or more GRIB submessages as an Arrow RecordBatch C Stream (``__arrow_c_stream__``)."""
    idx = _open_lightweight_grib_index(source, **kwargs)
    sel = _normalize_indices_arg(indices, len(idx))
    keys = list(metadata_keys) if metadata_keys is not None else None
    return idx.decode_arrow_stream(
        sel,
        dtype=dtype,
        apply_alternative_row_scan=apply_alternative_row_scan,
        include_coords=include_coords,
        metadata_keys=keys,
        batch_size=batch_size,
    )


def _comparable_grid_spec_value(val: Any) -> Any:
    if isinstance(val, float) and math.isnan(val):
        return ("__nan__",)
    if isinstance(val, dict):
        return {k: _comparable_grid_spec_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return tuple(_comparable_grid_spec_value(v) for v in val)
    return val


def _comparable_grid_spec(idx: GribIndex, msg_idx: int) -> dict[str, Any]:
    spec = idx.grid_spec(msg_idx)
    return {
        k: _comparable_grid_spec_value(v)
        for k, v in spec.items()
        if k not in ("md5_grid_section", "template_number")
    }


def _validate_uniform_grid_index(idx: GribIndex, msg_indices: Sequence[int] | range) -> None:
    if len(msg_indices) <= 1:
        return
    ref_msg = msg_indices[0]
    ref_hash = normalize_usable_grid_md5(idx.grid_hash(ref_msg))
    seen_hashes: set[str] = {ref_hash} if ref_hash is not None else set()
    ref_spec: dict[str, Any] | None = None

    for msg_idx in msg_indices[1:]:
        msg_hash = normalize_usable_grid_md5(idx.grid_hash(msg_idx))
        if msg_hash is not None and msg_hash in seen_hashes:
            continue
        if ref_spec is None:
            ref_spec = _comparable_grid_spec(idx, ref_msg)
        if _comparable_grid_spec(idx, msg_idx) != ref_spec:
            raise ValueError(
                "extract_points_arrow_stream() requires a uniform grid across selected messages; "
                "found heterogeneous grid specifications. Filter indices before extraction."
            )
        if msg_hash is not None:
            seen_hashes.add(msg_hash)


def extract_points_arrow_stream(
    source: Any,
    lats: Any,
    lons: Any,
    *,
    indices: int | Sequence[int] | slice | None = None,
    dtype: str = "float64",
    apply_alternative_row_scan: bool = True,
    include_coords: bool = True,
    metadata_keys: Sequence[str] | None = None,
    batch_size: int = 64,
    **kwargs: Any,
) -> GribArrowStream:
    """Extract nearest grid points across GRIB messages as an Arrow RecordBatch C Stream."""
    idx = _open_lightweight_grib_index(source, **kwargs)
    sel = _normalize_indices_arg(indices, len(idx))
    lats_arr = np.atleast_1d(np.asarray(lats, dtype=np.float64)).ravel()
    lons_arr = np.atleast_1d(np.asarray(lons, dtype=np.float64)).ravel()
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(f"lats shape {lats_arr.shape} must match lons shape {lons_arr.shape}")

    keys = list(metadata_keys) if metadata_keys is not None else None
    if len(idx) == 0 or lats_arr.size == 0 or (sel is not None and len(sel) == 0):
        empty_f64 = np.empty(0, dtype=np.float64)
        return idx.extract_points_arrow_stream(
            sel if sel is not None else [],
            np.empty(0, dtype=np.int64),
            dtype=dtype,
            apply_alternative_row_scan=apply_alternative_row_scan,
            latitudes=empty_f64 if include_coords else None,
            longitudes=empty_f64 if include_coords else None,
            metadata_keys=keys,
            batch_size=batch_size,
        )

    target_msgs: Sequence[int] | range = sel if sel is not None else range(len(idx))
    _validate_uniform_grid_index(idx, target_msgs)

    ref_msg = target_msgs[0]
    flat_indices: list[int] = []
    near_lats: list[float] = []
    near_lons: list[float] = []
    for lat_q, lon_q in zip(lats_arr.tolist(), lons_arr.tolist()):
        pt_idx, pt_lat, pt_lon = idx.nearest_point(ref_msg, float(lat_q), float(lon_q))
        flat_indices.append(int(pt_idx))
        near_lats.append(float(pt_lat))
        near_lons.append(float(pt_lon))

    return idx.extract_points_arrow_stream(
        sel,
        np.asarray(flat_indices, dtype=np.int64),
        dtype=dtype,
        apply_alternative_row_scan=apply_alternative_row_scan,
        latitudes=np.asarray(near_lats, dtype=np.float64) if include_coords else None,
        longitudes=np.asarray(near_lons, dtype=np.float64) if include_coords else None,
        metadata_keys=keys,
        batch_size=batch_size,
    )


def _normalize_dlpack_dtype(dtype: Any) -> str | None:
    if dtype is None:
        return None
    if isinstance(dtype, str):
        return dtype
    name_attr = getattr(dtype, "name", None) or getattr(dtype, "__name__", None)
    text = str(dtype)
    if name_attr == "bfloat16" or text in ("torch.bfloat16", "bfloat16"):
        return "bfloat16"
    if text in ("torch.float16", "float16"):
        return "float16"
    if text in ("torch.float32", "float32"):
        return "float32"
    if text in ("torch.float64", "float64"):
        return "float64"
    np_dt = np.dtype(dtype)
    if np_dt == np.dtype("float16"):
        return "float16"
    if np_dt == np.dtype("float32"):
        return "float32"
    if np_dt == np.dtype("float64"):
        return "float64"
    if getattr(np_dt, "name", None) == "bfloat16":
        return "bfloat16"
    raise ValueError(
        f"unsupported dtype {dtype!r}, expected 'float16', 'bfloat16', 'float32', 'float64', or None"
    )


def decode_dlpack(
    source: Any,
    msg_or_indices: int | Sequence[int] | slice | None = 0,
    *,
    dtype: Any = None,
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
    reshape: bool = True,
    read_only: bool = False,
    max_version: tuple[int, int] | None = None,
    stream: Any = None,
    dl_device: tuple[int, int] | None = None,
    copy: bool | None = None,
    as_capsule: bool = False,
    **kwargs: Any,
) -> GribDlpackBuffer | Any:
    """Decode one GRIB submessage or batch into a zero-copy DLPack v1.0 buffer or capsule.

    By default returns a :class:`GribDlpackBuffer` implementing the Python Array API
    ``__dlpack__`` / ``__dlpack_device__`` and PEP 3118 buffer protocols, compatible with
    ``torch.from_dlpack``, ``jax.dlpack.from_dlpack``, and ``numpy.from_dlpack``.
    Pass ``as_capsule=True`` to obtain the raw ``PyCapsule`` directly.
    """
    idx = _open_lightweight_grib_index(source, **kwargs)
    if isinstance(msg_or_indices, slice):
        sel: Any = list(range(*msg_or_indices.indices(len(idx))))
    elif isinstance(msg_or_indices, np.ndarray):
        if msg_or_indices.ndim != 1:
            raise ValueError(f"msg_or_indices array must be 1D, got shape {msg_or_indices.shape}")
        sel = [int(v) for v in msg_or_indices.tolist()]
    else:
        sel = msg_or_indices
    return idx.decode_dlpack(
        sel,
        dtype=_normalize_dlpack_dtype(dtype),
        missing_value=missing_value,
        apply_alternative_row_scan=apply_alternative_row_scan,
        reshape=reshape,
        read_only=read_only,
        max_version=max_version,
        stream=stream,
        dl_device=dl_device,
        copy=copy,
        as_capsule=as_capsule,
    )
