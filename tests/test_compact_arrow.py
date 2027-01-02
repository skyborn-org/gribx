"""Tests for compact (values, validity_bitmap) decode, MaskedArray, and pure-Rust Arrow C Data Interface."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
import tracemalloc
from typing import Any

import numpy as np
import pytest

import gribx
from gribx import GribArrowArray, GribIndex

sys.dont_write_bytecode = True

try:
    import pyarrow as pa
except ImportError:  # pragma: no cover
    pa = None


class CArrowSchema(ctypes.Structure):
    pass


CArrowSchema._fields_ = [
    ("format", ctypes.c_char_p),
    ("name", ctypes.c_char_p),
    ("metadata", ctypes.c_char_p),
    ("flags", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("children", ctypes.POINTER(ctypes.POINTER(CArrowSchema))),
    ("dictionary", ctypes.POINTER(CArrowSchema)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowSchema))),
    ("private_data", ctypes.c_void_p),
]


class CArrowArray(ctypes.Structure):
    pass


CArrowArray._fields_ = [
    ("length", ctypes.c_int64),
    ("null_count", ctypes.c_int64),
    ("offset", ctypes.c_int64),
    ("n_buffers", ctypes.c_int64),
    ("n_children", ctypes.c_int64),
    ("buffers", ctypes.POINTER(ctypes.c_void_p)),
    ("children", ctypes.POINTER(ctypes.POINTER(CArrowArray))),
    ("dictionary", ctypes.POINTER(CArrowArray)),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowArray))),
    ("private_data", ctypes.c_void_p),
]


class CArrowArrayStream(ctypes.Structure):
    pass


CArrowArrayStream._fields_ = [
    (
        "get_schema",
        ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(CArrowArrayStream), ctypes.POINTER(CArrowSchema)),
    ),
    (
        "get_next",
        ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(CArrowArrayStream), ctypes.POINTER(CArrowArray)),
    ),
    (
        "get_last_error",
        ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(CArrowArrayStream)),
    ),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowArrayStream))),
    ("private_data", ctypes.c_void_p),
]

_PyCapsule_GetPointer = ctypes.pythonapi.PyCapsule_GetPointer
_PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
_PyCapsule_GetPointer.restype = ctypes.c_void_p


def _grid(ni: int = 12, nj: int = 8, *, alt_scan: bool = False) -> dict[str, Any]:
    di = 1.0
    dj = 1.0
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 40.0,
        "latitudeOfLastGridPointInDegrees": 40.0 - (nj - 1) * dj,
        "longitudeOfFirstGridPointInDegrees": 10.0,
        "longitudeOfLastGridPointInDegrees": 10.0 + (ni - 1) * di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 1 if alt_scan else 0,
    }


def _assert_compact_matches_dense(
    idx: GribIndex,
    msg_idx: int,
    *,
    dtype: str,
    alt_scan: bool = False,
) -> None:
    dense = idx.decode_one(msg_idx, dtype=dtype, apply_alternative_row_scan=alt_scan)
    compact_vals, validity_bmp = idx.decode_one_compact(
        msg_idx, dtype=dtype, apply_alternative_row_scan=alt_scan
    )
    n_total = len(dense)
    valid_mask = ~np.isnan(dense)
    expected_valid = dense[valid_mask]

    assert compact_vals.dtype == np.dtype(dtype)
    assert not np.isnan(compact_vals).any()
    assert len(compact_vals) == len(expected_valid)
    if len(expected_valid) > 0:
        max_abs = float(np.max(np.abs(compact_vals - expected_valid)))
        assert max_abs == 0.0

    if validity_bmp is None:
        assert valid_mask.all()
    else:
        assert validity_bmp.dtype == np.uint8
        assert len(validity_bmp) == (n_total + 7) // 8
        unpacked = np.unpackbits(validity_bmp, bitorder="little", count=n_total).astype(bool)
        assert np.array_equal(unpacked, valid_mask)
        # Ensure trailing padding bits in final byte are zeroed
        rem = n_total & 7
        if rem > 0:
            assert (int(validity_bmp[-1]) >> rem) == 0

    masked = gribx.compact_to_masked_array(compact_vals, validity_bmp, n_total=n_total)
    assert isinstance(masked, np.ma.MaskedArray)
    assert len(masked) == n_total
    assert np.array_equal(np.ma.getmaskarray(masked), ~valid_mask)
    if len(expected_valid) > 0:
        assert float(np.max(np.abs(masked.compressed() - expected_valid))) == 0.0


@pytest.mark.parametrize("packing", ["simple", "complex", "complex_spatial", "ccsds", "ieee"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_compact_grib2_bitmapped_and_dense_parity(packing: str, dtype: str) -> None:
    ni, nj = 13, 7
    n = ni * nj
    vals = np.linspace(250.0, 310.0, n, dtype=np.float64)
    vals[0] = np.nan
    vals[5] = np.nan
    vals[17:24] = np.nan
    vals[-1] = np.nan

    kwargs: dict[str, Any] = {"packing": packing}
    if packing != "ieee":
        kwargs["bits_per_value"] = 16
    msg = gribx.encode_grib2_message(vals, {**_grid(ni, nj), "shortName": "t"}, **kwargs)
    idx = GribIndex.from_bytes(msg)
    _assert_compact_matches_dense(idx, 0, dtype=dtype)

    # Also verify non-bitmapped (all valid -> validity_bitmap is None)
    clean_vals = np.linspace(250.0, 310.0, n, dtype=np.float64)
    msg_clean = gribx.encode_grib2_message(clean_vals, {**_grid(ni, nj), "shortName": "t"}, **kwargs)
    idx_clean = GribIndex.from_bytes(msg_clean)
    c_vals, c_bmp = idx_clean.decode_one_compact(0, dtype=dtype)
    assert c_bmp is None
    dense_clean = idx_clean.decode_one(0, dtype=dtype)
    assert float(np.max(np.abs(c_vals - dense_clean))) == 0.0


def test_compact_grib2_complex_embedded_missing_and_alt_scan() -> None:
    ni, nj = 11, 6
    n = ni * nj
    vals = np.linspace(100.0, 200.0, n, dtype=np.float64)
    vals[[0, 1, 9, 14, 29, 30, 52, n - 1]] = np.nan

    for packing in ("complex", "complex_spatial"):
        for missing_mgmt in (1, 2):
            msg = gribx.encode_grib2_message(
                vals,
                {**_grid(ni, nj, alt_scan=True), "shortName": "t"},
                packing=packing,
                bits_per_value=16,
                key_overrides={"missingValueManagementUsed": missing_mgmt},
            )
            idx = GribIndex.from_bytes(msg)
            for alt_scan in (False, True):
                _assert_compact_matches_dense(idx, 0, dtype="float32", alt_scan=alt_scan)
                _assert_compact_matches_dense(idx, 0, dtype="float64", alt_scan=alt_scan)


def test_compact_grib1_and_second_order_boustrophedonic() -> None:
    ni, nj = 10, 5
    n = ni * nj
    vals = np.linspace(260.0, 305.0, n, dtype=np.float64)
    vals[[2, 11, 22, 33, 49]] = np.nan

    msg_grib1 = gribx.encode_grib1_message(
        vals,
        {**_grid(ni, nj, alt_scan=False), "shortName": "t"},
        packing="simple",
        bits_per_value=16,
    )
    idx_grib1 = GribIndex.from_bytes(msg_grib1)
    _assert_compact_matches_dense(idx_grib1, 0, dtype="float32", alt_scan=False)
    _assert_compact_matches_dense(idx_grib1, 0, dtype="float64", alt_scan=False)

    # GRIB2 Template 5.50002 (boustrophedonic second-order) + alternativeRowScanning
    msg_50002 = gribx.encode_grib2_message(
        vals,
        {**_grid(ni, nj, alt_scan=True), "shortName": "t"},
        packing="second_order_50002",
        bits_per_value=16,
    )
    idx_50002 = GribIndex.from_bytes(msg_50002)
    for alt_scan in (False, True):
        _assert_compact_matches_dense(idx_50002, 0, dtype="float32", alt_scan=alt_scan)
        _assert_compact_matches_dense(idx_50002, 0, dtype="float64", alt_scan=alt_scan)
        arrow_50002 = idx_50002.decode_arrow(0, dtype="float64", apply_alternative_row_scan=alt_scan)
        dense_50002 = idx_50002.decode_one(0, dtype="float64", apply_alternative_row_scan=alt_scan)
        valid_mask = ~np.isnan(dense_50002)
        np_arr = arrow_50002.to_numpy()
        assert np.array_equal(~np.isnan(np_arr), valid_mask)
        assert float(np.max(np.abs(np_arr[valid_mask] - dense_50002[valid_mask]))) == 0.0


def test_compact_all_missing_field() -> None:
    ni, nj = 5, 4
    vals = np.full(ni * nj, np.nan, dtype=np.float64)
    msg = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )
    idx = GribIndex.from_bytes(msg)
    c_vals, c_bmp = idx.decode_one_compact(0, dtype="float32")
    assert len(c_vals) == 0
    assert c_bmp is not None
    assert np.all(c_bmp == 0)

    arr_obj = idx.decode_arrow(0, dtype="float32")
    assert len(arr_obj) == ni * nj
    assert arr_obj.null_count == ni * nj


@pytest.mark.parametrize("packing", ["simple", "complex", "complex_spatial", "ccsds"])
def test_compact_jump_plan_partial_ranges_parity(packing: str) -> None:
    ni, nj = 15, 9
    n = ni * nj
    vals = np.linspace(-20.0, 40.0, n, dtype=np.float64)
    vals[[0, 7, 16, 44, 45, 78, 120, n - 1]] = np.nan

    msg = gribx.encode_grib2_message(
        vals,
        {**_grid(ni, nj, alt_scan=True), "shortName": "t"},
        packing=packing,
        bits_per_value=16,
    )
    idx = GribIndex.from_bytes(msg)
    ranges = [(3, 19), (30, 25), (90, 40)]
    total_req = sum(length for _, length in ranges)

    for alt_scan in (False, True):
        for dtype in ("float32", "float64"):
            dense_part = idx.decode_ranges(0, ranges, dtype=dtype, apply_alternative_row_scan=alt_scan)
            c_vals, c_bmp = idx.decode_ranges_compact(
                0, ranges, dtype=dtype, apply_alternative_row_scan=alt_scan
            )
            valid_mask = ~np.isnan(dense_part)
            expected = dense_part[valid_mask]
            assert not np.isnan(c_vals).any()
            assert float(np.max(np.abs(c_vals - expected))) == 0.0
            assert c_bmp is not None
            unpacked = np.unpackbits(c_bmp, bitorder="little", count=total_req).astype(bool)
            assert np.array_equal(unpacked, valid_mask)

            arrow_part = idx.decode_ranges_arrow(0, ranges, dtype=dtype, apply_alternative_row_scan=alt_scan)
            assert len(arrow_part) == total_req
            assert arrow_part.null_count == int((~valid_mask).sum())
            np_from_arrow = arrow_part.to_numpy()
            assert np.array_equal(~np.isnan(np_from_arrow), valid_mask)
            assert float(np.max(np.abs(np_from_arrow[valid_mask] - expected))) == 0.0


def test_arrow_c_data_interface_abi_via_ctypes() -> None:
    ni, nj = 9, 5
    n = ni * nj
    vals = np.linspace(10.0, 54.0, n, dtype=np.float64)
    vals[[1, 8, 15, 44]] = np.nan
    msg = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )
    idx = GribIndex.from_bytes(msg)

    for dtype, expected_fmt, c_float in (
        ("float32", b"f", ctypes.c_float),
        ("float64", b"g", ctypes.c_double),
    ):
        dense = idx.decode_one(0, dtype=dtype)
        valid_mask = ~np.isnan(dense)
        arrow_obj = idx.decode_arrow(0, dtype=dtype)

        schema_cap, array_cap = arrow_obj.__arrow_c_array__()
        schema_ptr = _PyCapsule_GetPointer(schema_cap, b"arrow_schema")
        array_ptr = _PyCapsule_GetPointer(array_cap, b"arrow_array")
        c_schema = CArrowSchema.from_address(schema_ptr)
        c_array = CArrowArray.from_address(array_ptr)

        assert c_schema.format == expected_fmt
        assert c_schema.flags == 2  # ARROW_FLAG_NULLABLE
        assert c_schema.n_children == 0
        assert bool(c_schema.release)

        assert c_array.length == n
        assert c_array.null_count == 4
        assert c_array.offset == 0
        assert c_array.n_buffers == 2
        assert c_array.n_children == 0
        assert c_array.buffers[0] == arrow_obj.validity_ptr
        assert c_array.buffers[1] == arrow_obj.data_ptr
        assert bool(c_array.release)

        # Simulate Arrow consumer moving struct out & clearing capsule release callbacks
        consumed_schema = CArrowSchema()
        ctypes.memmove(ctypes.byref(consumed_schema), schema_ptr, ctypes.sizeof(CArrowSchema))
        c_schema.release = ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowSchema))()

        consumed_array = CArrowArray()
        ctypes.memmove(ctypes.byref(consumed_array), array_ptr, ctypes.sizeof(CArrowArray))
        c_array.release = ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowArray))()

        # Drop original Python wrapper & capsules while consumer still holds moved structs
        del schema_cap, array_cap, arrow_obj
        gc.collect()

        # Consumer reads validity bitmap + data buffer zero-copy
        bmp_bytes = ctypes.string_at(consumed_array.buffers[0], (n + 7) // 8)
        bmp_np = np.frombuffer(bmp_bytes, dtype=np.uint8)
        unpacked = np.unpackbits(bmp_np, bitorder="little", count=n).astype(bool)
        assert np.array_equal(unpacked, valid_mask)

        data_arr = (c_float * n).from_address(consumed_array.buffers[1])
        read_back = np.ctypeslib.as_array(data_arr)
        assert float(np.max(np.abs(read_back[valid_mask] - dense[valid_mask]))) == 0.0

        # Consumer invokes release callbacks
        consumed_schema.release(ctypes.byref(consumed_schema))
        consumed_array.release(ctypes.byref(consumed_array))
        assert not bool(consumed_array.release)
        assert not consumed_array.private_data


def test_arrow_requested_schema_and_no_null_layout() -> None:
    vals = np.arange(16, dtype=np.float32) + 1.5
    msg = gribx.encode_grib2_message(vals, {**_grid(4, 4), "shortName": "t"}, packing="ieee")
    idx = GribIndex.from_bytes(msg)
    arr_f32 = idx.decode_arrow(0, dtype="float32")
    assert arr_f32.null_count == 0
    assert arr_f32.validity_ptr is None
    assert arr_f32.arrow_format == "f"

    schema_cap, array_cap = arr_f32.__arrow_c_array__()
    c_array = CArrowArray.from_address(_PyCapsule_GetPointer(array_cap, b"arrow_array"))
    assert c_array.n_buffers == 2
    assert c_array.buffers[0] is None
    assert c_array.buffers[1] == arr_f32.data_ptr

    # Cast f -> g via requested_schema PyCapsule
    arr_f64 = idx.decode_arrow(0, dtype="float64")
    req_g = arr_f64.__arrow_c_schema__()
    cast_schema_cap, cast_array_cap = arr_f32.__arrow_c_array__(requested_schema=req_g)
    cast_schema = CArrowSchema.from_address(_PyCapsule_GetPointer(cast_schema_cap, b"arrow_schema"))
    cast_array = CArrowArray.from_address(_PyCapsule_GetPointer(cast_array_cap, b"arrow_array"))
    assert cast_schema.format == b"g"
    cast_vals = np.ctypeslib.as_array((ctypes.c_double * 16).from_address(cast_array.buffers[1]))
    assert float(np.max(np.abs(cast_vals - vals.astype(np.float64)))) == 0.0
    del schema_cap, array_cap, req_g, cast_schema_cap, cast_array_cap


def test_arrow_c_data_interface_1000_iter_leak_stress() -> None:
    ni, nj = 64, 32
    vals = np.linspace(0.0, 100.0, ni * nj, dtype=np.float64)
    vals[::7] = np.nan
    msg = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )
    idx = GribIndex.from_bytes(msg)

    # Warm up once before measuring tracemalloc baseline
    _ = idx.decode_arrow(0, dtype="float32").__arrow_c_array__()
    gc.collect()
    tracemalloc.start()
    snap_start = tracemalloc.take_snapshot()

    for _ in range(1000):
        obj = idx.decode_arrow(0, dtype="float32")
        s_cap, a_cap = obj.__arrow_c_array__()
        s_ptr = _PyCapsule_GetPointer(s_cap, b"arrow_schema")
        a_ptr = _PyCapsule_GetPointer(a_cap, b"arrow_array")
        cs = CArrowSchema.from_address(s_ptr)
        ca = CArrowArray.from_address(a_ptr)
        # Simulate consumer release directly
        cs.release(ctypes.byref(cs))
        ca.release(ctypes.byref(ca))
        del s_cap, a_cap, obj

    # Also stress 500 unconsumed capsules dropped by Python GC
    for _ in range(500):
        obj = idx.decode_arrow(0, dtype="float64")
        caps = obj.__arrow_c_array__()
        del caps, obj

    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del snap_start
    assert current < 512 * 1024
    assert peak < 2 * 1024 * 1024


@pytest.mark.skipif(pa is None, reason="pyarrow is not installed")
def test_pyarrow_zero_copy_and_1000_iter_leak_stress() -> None:
    ni, nj = 32, 16
    n = ni * nj
    vals = np.linspace(250.0, 300.0, n, dtype=np.float64)
    vals[::5] = np.nan
    msg_bmp = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )
    msg_clean = gribx.encode_grib2_message(
        np.linspace(250.0, 300.0, n, dtype=np.float64),
        {**_grid(ni, nj), "shortName": "t"},
        packing="simple",
        bits_per_value=16,
    )
    idx_bmp = GribIndex.from_bytes(msg_bmp)
    idx_clean = GribIndex.from_bytes(msg_clean)

    for dtype, expected_pa_type in (("float32", pa.float32()), ("float64", pa.float64())):
        dense = idx_bmp.decode_one(0, dtype=dtype)
        valid_mask = ~np.isnan(dense)
        arrow_obj = idx_bmp.decode_arrow(0, dtype=dtype)
        pa_arr = pa.array(arrow_obj)
        assert pa_arr.type == expected_pa_type
        assert len(pa_arr) == n
        assert pa_arr.null_count == int((~valid_mask).sum())
        bufs = pa_arr.buffers()
        assert bufs[0].address == arrow_obj.validity_ptr
        assert bufs[1].address == arrow_obj.data_ptr
        np_view = pa_arr.to_numpy(zero_copy_only=False)
        assert float(np.max(np.abs(np_view[valid_mask] - dense[valid_mask]))) == 0.0

        clean_obj = idx_clean.decode_arrow(0, dtype=dtype)
        pa_clean = pa.array(clean_obj)
        assert pa_clean.null_count == 0
        assert pa_clean.buffers()[0] is None
        assert pa_clean.buffers()[1].address == clean_obj.data_ptr

    # Verify requested_schema cast via pyarrow.array(..., type=pa.float64())
    arr_f32 = idx_bmp.decode_arrow(0, dtype="float32")
    pa_cast = pa.array(arr_f32, type=pa.float64())
    assert pa_cast.type == pa.float64()
    assert pa_cast.null_count == arr_f32.null_count

    # 1000-iteration pyarrow.array(...) leak stress check
    gc.collect()
    tracemalloc.start()
    for _ in range(1000):
        obj = idx_bmp.decode_arrow(0, dtype="float32")
        arr = pa.array(obj)
        del arr, obj
    gc.collect()
    current, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert current < 512 * 1024


def test_masked_array_helpers_and_from_compact() -> None:
    ni, nj = 6, 4
    vals = np.linspace(1.0, 24.0, ni * nj, dtype=np.float64)
    vals[[0, 7, 13, 23]] = np.nan
    msg = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )

    masked = gribx.decode_masked(msg, dtype="float32", reshape=True, fill_value=-999.0)
    assert isinstance(masked, np.ma.MaskedArray)
    assert masked.shape == (nj, ni)
    assert masked.dtype == np.float32
    assert masked.fill_value == np.float32(-999.0)

    c_vals, c_bmp = gribx.decode_compact(msg, dtype="float32")
    arrow_from_compact = GribArrowArray.from_compact(c_vals, c_bmp, n_total=ni * nj)
    assert len(arrow_from_compact) == ni * nj
    assert arrow_from_compact.null_count == 4
    masked2 = arrow_from_compact.to_masked(fill_value=-999.0).reshape(nj, ni)
    assert np.array_equal(np.ma.getmaskarray(masked), np.ma.getmaskarray(masked2))
    assert float(np.max(np.abs(masked.compressed() - masked2.compressed()))) == 0.0

    arrow_via_helper = gribx.decode_arrow(msg, dtype="float64")
    assert len(arrow_via_helper) == ni * nj
    assert arrow_via_helper.dtype == "float64"


def test_import_gribx_stays_lazy_with_compact_exports() -> None:
    code = (
        "import sys; import gribx; "
        "assert 'numpy' not in sys.modules; "
        "assert 'pyarrow' not in sys.modules; "
        "assert 'polars' not in sys.modules; "
        "assert 'gribx.compact' not in sys.modules; "
        "assert hasattr(gribx, 'GribArrowArray'); "
        "assert hasattr(gribx, 'GribArrowStream'); "
        "assert 'decode_masked' in gribx.__all__; "
        "assert 'decode_compact' in gribx.__all__; "
        "assert 'decode_arrow' in gribx.__all__; "
        "assert 'decode_arrow_stream' in gribx.__all__; "
        "assert 'extract_points_arrow_stream' in gribx.__all__; "
        "assert 'compact_to_masked_array' in gribx.__all__"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def _make_multi_message_stream_bytes() -> tuple[bytes, list[np.ndarray]]:
    ni, nj = 5, 4
    n = ni * nj
    specs = [
        ("t", "isobaricInhPa", 500, 0, [1, 7, 19]),
        ("u", "isobaricInhPa", 850, 6, []),
        ("v", "surface", 0, 12, [0, 10]),
    ]
    raw_msgs: list[bytes] = []
    expected: list[np.ndarray] = []
    for k, (sn, tol, lvl, step, nan_pos) in enumerate(specs):
        vals = np.linspace(250.0 + k * 10.0, 290.0 + k * 10.0, n, dtype=np.float64)
        for p in nan_pos:
            vals[p] = np.nan
        meta = {
            **_grid(ni, nj),
            "shortName": sn,
            "typeOfLevel": tol,
            "level": lvl,
            "dataDate": 20240601,
            "dataTime": 0,
            "step": step,
        }
        raw = gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)
        raw_msgs.append(raw)
        expected.append(vals)
    return b"".join(raw_msgs), expected


def _read_utf8_child(child: CArrowArray) -> list[str]:
    n = child.length
    offsets = (ctypes.c_int32 * (n + 1)).from_address(child.buffers[1])
    total_bytes = int(offsets[n])
    raw = ctypes.string_at(child.buffers[2], total_bytes) if total_bytes > 0 else b""
    return [raw[offsets[i] : offsets[i + 1]].decode("utf-8") for i in range(n)]


def test_arrow_stream_multi_message_ctypes_abi_and_leak_safety() -> None:
    raw, _ = _make_multi_message_stream_bytes()
    idx = GribIndex.from_bytes(raw)
    baseline = gribx.arrow_live_stream_count()

    stream = gribx.decode_arrow_stream(
        idx,
        dtype="float32",
        include_coords=True,
        metadata_keys=["shortName", "typeOfLevel", "level", "dataDate", "dataTime", "step"],
        batch_size=1,
    )
    assert isinstance(stream, gribx.GribArrowStream)
    assert stream.num_batches == 3
    assert stream.dtype == "float32"
    assert stream.schema_names == [
        "msg_index",
        "point_index",
        "latitude",
        "longitude",
        "shortName",
        "typeOfLevel",
        "level",
        "dataDate",
        "dataTime",
        "step",
        "value",
    ]
    assert stream.column_formats == ["l", "l", "g", "g", "u", "u", "g", "l", "l", "l", "f"]

    # Consume stream via raw C ArrowArrayStream ABI.
    cap = stream.__arrow_c_stream__()
    c_stream = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    c_schema = CArrowSchema()
    assert c_stream.get_schema(ctypes.byref(c_stream), ctypes.byref(c_schema)) == 0
    assert c_schema.format == b"+s"
    assert c_schema.n_children == len(stream.schema_names)
    for col_idx, (exp_name, exp_fmt) in enumerate(zip(stream.schema_names, stream.column_formats)):
        ch = c_schema.children[col_idx].contents
        assert ch.name.decode("utf-8") == exp_name
        assert ch.format.decode("utf-8") == exp_fmt
    c_schema.release(ctypes.byref(c_schema))

    seen_batches = 0
    expected_names = ["t", "u", "v"]
    expected_nulls = [3, 0, 2]
    while True:
        batch = CArrowArray()
        assert c_stream.get_next(ctypes.byref(c_stream), ctypes.byref(batch)) == 0
        if not bool(batch.release):
            break
        assert batch.length == 20
        assert batch.n_buffers == 1
        assert batch.buffers[0] is None
        assert batch.n_children == len(stream.schema_names)
        short_names = _read_utf8_child(batch.children[4].contents)
        assert short_names == [expected_names[seen_batches]] * 20
        val_child = batch.children[10].contents
        assert val_child.null_count == expected_nulls[seen_batches]
        dense_ref = idx.decode_one(seen_batches, dtype="float32")
        valid_mask = ~np.isnan(dense_ref)
        if expected_nulls[seen_batches] > 0:
            bmp = np.frombuffer(ctypes.string_at(val_child.buffers[0], 3), dtype=np.uint8)
            unpacked = np.unpackbits(bmp, bitorder="little", count=20).astype(bool)
            assert np.array_equal(unpacked, valid_mask)
        else:
            assert val_child.buffers[0] is None
        vals_np = np.ctypeslib.as_array((ctypes.c_float * 20).from_address(val_child.buffers[1]))
        assert float(np.max(np.abs(vals_np[valid_mask] - dense_ref[valid_mask]))) == 0.0
        batch.release(ctypes.byref(batch))
        seen_batches += 1

    assert seen_batches == 3
    c_stream.release(ctypes.byref(c_stream))
    del cap

    # Concatenated batch_size=2 and unconsumed stream capsule GC must not leak.
    for _ in range(50):
        s_multi = idx.decode_arrow_stream(dtype="float64", batch_size=2)
        c_unconsumed = s_multi.__arrow_c_stream__()
        del c_unconsumed, s_multi

    # Empty selection yields 0 batches cleanly.
    empty_s = idx.decode_arrow_stream([], dtype="float32")
    assert empty_s.num_batches == 0
    ecap = empty_s.__arrow_c_stream__()
    ec = CArrowArrayStream.from_address(_PyCapsule_GetPointer(ecap, b"arrow_array_stream"))
    ebatch = CArrowArray()
    assert ec.get_next(ctypes.byref(ec), ctypes.byref(ebatch)) == 0
    assert not bool(ebatch.release)
    ec.release(ctypes.byref(ec))
    del ecap, empty_s

    # Incompatible requested_schema raises NotImplementedError.
    bad_req = idx.decode_arrow(0, dtype="float32").__arrow_c_schema__()
    with pytest.raises(NotImplementedError):
        stream.__arrow_c_stream__(requested_schema=bad_req)
    del bad_req, stream

    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def test_arrow_stream_point_extraction_and_pyarrow_polars_interop() -> None:
    raw, _ = _make_multi_message_stream_bytes()
    idx = GribIndex.from_bytes(raw)
    baseline = gribx.arrow_live_stream_count()

    # Query 3 coordinates (including a point that is NaN in msg 0, valid in msg 1, NaN in msg 2).
    gcoords = idx.grid_coordinates(0)
    q_lats = [float(gcoords["latitudes"][0]), float(gcoords["latitudes"][1]), float(gcoords["latitudes"][2])]
    q_lons = [
        float(gcoords["longitudes"][0]),
        float(gcoords["longitudes"][2]),
        float(gcoords["longitudes"][0]),
    ]

    pt_stream = gribx.extract_points_arrow_stream(
        idx,
        q_lats,
        q_lons,
        dtype="float64",
        include_coords=True,
        batch_size=2,
    )
    assert pt_stream.num_batches == 2
    assert pt_stream.schema_names == [
        "msg_index",
        "point_index",
        "latitude",
        "longitude",
        "shortName",
        "typeOfLevel",
        "level",
        "dataDate",
        "dataTime",
        "step",
        "value",
    ]

    # Verify via ctypes first so this always runs even without pyarrow/polars.
    cap = pt_stream.__arrow_c_stream__()
    cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    total_rows = 0
    while True:
        batch = CArrowArray()
        assert cs.get_next(ctypes.byref(cs), ctypes.byref(batch)) == 0
        if not bool(batch.release):
            break
        total_rows += int(batch.length)
        batch.release(ctypes.byref(batch))
    assert total_rows == 3 * 3  # 3 messages x 3 points
    cs.release(ctypes.byref(cs))
    del cap

    if pa is not None:
        # Multi-message RecordBatchReader.from_stream roundtrip.
        msg_stream = gribx.decode_arrow_stream(idx, dtype="float32", include_coords=True, batch_size=2)
        reader = pa.RecordBatchReader.from_stream(msg_stream)
        tbl = reader.read_all()
        assert tbl.num_rows == 60
        assert tbl.column_names == msg_stream.schema_names
        assert tbl.schema.field("shortName").type == pa.string()
        assert tbl.schema.field("value").type == pa.float32()
        assert tbl["value"].null_count == 5  # 3 nulls in msg 0 + 0 in msg 1 + 2 in msg 2
        assert tbl["shortName"].to_pylist()[:20] == ["t"] * 20
        assert tbl["shortName"].to_pylist()[20:40] == ["u"] * 20
        assert tbl["shortName"].to_pylist()[40:60] == ["v"] * 20
        del reader, tbl, msg_stream

        # Point-extraction RecordBatchReader.from_stream roundtrip.
        pt_reader = pa.RecordBatchReader.from_stream(pt_stream)
        pt_tbl = pt_reader.read_all()
        assert pt_tbl.num_rows == 9
        assert pt_tbl["shortName"].to_pylist() == ["t", "t", "t", "u", "u", "u", "v", "v", "v"]
        pt_indices = pt_tbl["point_index"].to_pylist()[:3]
        ref_pts = idx.extract_points([0, 1, 2], pt_indices, dtype="float64").ravel()
        got_vals = pt_tbl["value"].to_pylist()
        for got_v, ref_v in zip(got_vals, ref_pts):
            if np.isnan(ref_v):
                assert got_v is None
            else:
                assert got_v is not None
                assert abs(float(got_v) - float(ref_v)) == 0.0
        del pt_reader, pt_tbl

    try:
        import polars as pl  # type: ignore[import-not-found]
    except ImportError:
        pl = None
    if pl is not None:
        df = pl.from_arrow(pt_stream)
        assert df.height == 9
        assert df["shortName"].to_list() == ["t", "t", "t", "u", "u", "u", "v", "v", "v"]
        del df

    del pt_stream
    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def test_arrow_stream_requested_schema_child_validation_and_strided_coords() -> None:
    raw, _ = _make_multi_message_stream_bytes()
    idx = GribIndex.from_bytes(raw)
    baseline = gribx.arrow_live_stream_count()

    # Non-contiguous strided 1D NumPy coordinate arrays must be accepted accurately.
    gcoords = idx.grid_coordinates(0)
    full_lats = np.array(
        [
            float(gcoords["latitudes"][0]),
            999.0,
            float(gcoords["latitudes"][1]),
            999.0,
            float(gcoords["latitudes"][2]),
        ],
        dtype=np.float64,
    )
    full_lons = np.array(
        [
            float(gcoords["longitudes"][0]),
            999.0,
            float(gcoords["longitudes"][2]),
            999.0,
            float(gcoords["longitudes"][0]),
        ],
        dtype=np.float64,
    )
    strided_lats = full_lats[::2]
    strided_lons = full_lons[::2]
    assert not strided_lats.flags["C_CONTIGUOUS"]
    s_strided = gribx.extract_points_arrow_stream(
        idx, strided_lats, strided_lons, dtype="float64", include_coords=True
    )
    s_contig = gribx.extract_points_arrow_stream(
        idx,
        np.ascontiguousarray(strided_lats),
        np.ascontiguousarray(strided_lons),
        dtype="float64",
        include_coords=True,
    )
    assert s_strided.schema_names == s_contig.schema_names

    # Matching requested_schema is accepted cleanly.
    matching_schema = s_strided.__arrow_c_schema__()
    ok_cap = s_strided.__arrow_c_stream__(requested_schema=matching_schema)
    del ok_cap, matching_schema

    # Validate malformed child schemas in requested_schema.
    def _check_mutated_child(target_stream: Any, mutator: Any, exc_type: type[BaseException]) -> None:
        req_cap = target_stream.__arrow_c_schema__()
        req_ptr = _PyCapsule_GetPointer(req_cap, b"arrow_schema")
        c_schema = CArrowSchema.from_address(req_ptr)
        ch = c_schema.children[0].contents
        saved = mutator(ch)
        try:
            with pytest.raises(exc_type):
                target_stream.__arrow_c_stream__(requested_schema=req_cap)
        finally:
            saved(ch)
            del req_cap

    # 1. Child with released callback (release=None) -> ValueError.
    def _clear_release(ch: CArrowSchema):
        orig = ch.release
        ch.release = ctypes.CFUNCTYPE(None, ctypes.POINTER(CArrowSchema))()
        return lambda c: setattr(c, "release", orig)

    _check_mutated_child(s_strided, _clear_release, ValueError)

    # 2. Child with n_children != 0 -> NotImplementedError.
    def _set_nested(ch: CArrowSchema):
        orig = ch.n_children
        ch.n_children = 1
        return lambda c: setattr(c, "n_children", orig)

    _check_mutated_child(s_strided, _set_nested, NotImplementedError)

    # 3. Child with non-null dictionary -> NotImplementedError.
    dummy_dict = CArrowSchema()

    def _set_dict(ch: CArrowSchema):
        orig = ch.dictionary
        ch.dictionary = ctypes.pointer(dummy_dict)
        return lambda c: setattr(c, "dictionary", orig)

    _check_mutated_child(s_strided, _set_dict, NotImplementedError)

    # 4. Child with invalid UTF-8 name -> ValueError.
    bad_utf8 = b"\xff\xfe"

    def _set_bad_utf8(ch: CArrowSchema):
        orig = ch.name
        ch.name = bad_utf8
        return lambda c: setattr(c, "name", orig)

    _check_mutated_child(s_strided, _set_bad_utf8, ValueError)

    del s_strided, s_contig
    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def _collect_arrow_stream_cols(stream: Any) -> dict[str, np.ndarray]:
    """Read msg_index, point_index, latitude, longitude, value columns via Arrow C Stream ABI."""
    names = list(stream.schema_names)
    cap = stream.__arrow_c_stream__()
    cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    chunks: dict[str, list[np.ndarray]] = {n: [] for n in names}
    try:
        while True:
            batch = CArrowArray()
            assert cs.get_next(ctypes.byref(cs), ctypes.byref(batch)) == 0
            if not bool(batch.release):
                break
            try:
                n_rows = int(batch.length)
                for ci, col_name in enumerate(names):
                    ch = batch.children[ci].contents
                    if col_name in ("msg_index", "point_index"):
                        arr = np.ctypeslib.as_array(
                            (ctypes.c_int64 * n_rows).from_address(ch.buffers[1])
                        ).copy()
                    elif col_name in ("latitude", "longitude"):
                        arr = np.ctypeslib.as_array(
                            (ctypes.c_double * n_rows).from_address(ch.buffers[1])
                        ).copy()
                    elif col_name == "value":
                        ctype = ctypes.c_float if stream.dtype == "float32" else ctypes.c_double
                        arr = np.ctypeslib.as_array((ctype * n_rows).from_address(ch.buffers[1])).copy()
                    else:
                        continue
                    chunks[col_name].append(arr)
            finally:
                batch.release(ctypes.byref(batch))
    finally:
        cs.release(ctypes.byref(cs))
        del cap
    return {
        k: np.concatenate(v) if v else np.empty(0)
        for k, v in chunks.items()
        if k in ("msg_index", "point_index", "latitude", "longitude", "value")
    }


@pytest.mark.parametrize("j_consec", [0, 1])
def test_arrow_stream_alternative_row_scanning_odd_row_alignment(j_consec: int) -> None:
    ni, nj = 5, 4
    n = ni * nj
    raw_vals = np.arange(n, dtype=np.float64)
    meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 30.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 40.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
        "jPointsAreConsecutive": j_consec,
        "alternativeRowScanning": 1,
        "shortName": "t",
        "dataDate": 20240601,
        "dataTime": 0,
    }
    raw_msg = gribx.encode_grib2_message(raw_vals, meta, packing="simple", bits_per_value=16)
    two_msgs = raw_msg + raw_msg

    with gribx.open_dataset(raw_msg) as ds:
        ds_lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        ds_lons = np.asarray(ds["longitude"].values, dtype=np.float64)
        ds_vals = np.asarray(ds["t"].values, dtype=np.float64)
        # Map every (lat, lon) coordinate pair to its ground-truth open_dataset value
        ref_map: dict[tuple[float, float], float] = {}
        if j_consec:
            for i, lon in enumerate(ds_lons):
                for j, lat in enumerate(ds_lats):
                    ref_map[(round(float(lat), 6), round(float(lon), 6))] = float(ds_vals[i, j])
        else:
            for j, lat in enumerate(ds_lats):
                for i, lon in enumerate(ds_lons):
                    ref_map[(round(float(lat), 6), round(float(lon), 6))] = float(ds_vals[j, i])

    # 1. extract_points_arrow_stream on even & odd rows/cols (both default True and explicit False)
    q_lats = [float(ds_lats[0]), float(ds_lats[1]), float(ds_lats[1]), float(ds_lats[3])]
    q_lons = [float(ds_lons[0]), float(ds_lons[0]), float(ds_lons[4]), float(ds_lons[1])]
    for alt_flag in (True, False):
        pt_stream = gribx.extract_points_arrow_stream(
            raw_msg,
            q_lats,
            q_lons,
            dtype="float64",
            apply_alternative_row_scan=alt_flag,
            include_coords=True,
        )
        cols = _collect_arrow_stream_cols(pt_stream)
        for la, lo, val in zip(cols["latitude"], cols["longitude"], cols["value"]):
            expected = ref_map[(round(float(la), 6), round(float(lo), 6))]
            assert float(val) == pytest.approx(expected, abs=1e-4)

    # 2. decode_arrow_stream(..., include_coords=True) aligns (lat, lon) with value on odd rows
    for alt_flag in (False, True):
        for bsz in (1, 2):
            stream = gribx.decode_arrow_stream(
                two_msgs,
                dtype="float64",
                apply_alternative_row_scan=alt_flag,
                include_coords=True,
                batch_size=bsz,
            )
            cols = _collect_arrow_stream_cols(stream)
            assert len(cols["value"]) == 2 * n
            for la, lo, val in zip(cols["latitude"], cols["longitude"], cols["value"]):
                expected = ref_map[(round(float(la), 6), round(float(lo), 6))]
                assert float(val) == pytest.approx(expected, abs=1e-4)
            if alt_flag:
                np.testing.assert_allclose(cols["value"][:n], ds_vals.ravel(), atol=1e-4)


def _corrupt_grib2_drt(msg: bytes, new_drt: int) -> bytes:
    """Replace Section 5 Data Representation Template number (bytes 9..11) in a GRIB2 message."""
    buf = bytearray(msg)
    pos = 16  # skip Section 0
    while pos + 5 <= len(buf):
        if buf[pos : pos + 4] == b"7777":
            break
        sec_len = int.from_bytes(buf[pos : pos + 4], "big")
        sec_num = buf[pos + 4]
        if sec_num == 5:
            buf[pos + 9 : pos + 11] = int(new_drt).to_bytes(2, "big")
            return bytes(buf)
        pos += sec_len
    raise AssertionError("Section 5 not found in GRIB2 message")


def _collect_full_stream_with_validity(stream: Any) -> dict[str, Any]:
    """Read all columns plus null bitmap and null counts via the raw Arrow C Stream ABI."""
    names = list(stream.schema_names)
    cap = stream.__arrow_c_stream__()
    cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    chunks: dict[str, list[Any]] = {n: [] for n in names}
    val_valid_chunks: list[np.ndarray] = []
    total_nulls = 0
    try:
        while True:
            batch = CArrowArray()
            assert cs.get_next(ctypes.byref(cs), ctypes.byref(batch)) == 0
            if not bool(batch.release):
                break
            try:
                n_rows = int(batch.length)
                for ci, col_name in enumerate(names):
                    ch = batch.children[ci].contents
                    if col_name in ("msg_index", "point_index", "dataDate", "dataTime", "step"):
                        arr = np.ctypeslib.as_array(
                            (ctypes.c_int64 * n_rows).from_address(ch.buffers[1])
                        ).copy()
                        chunks[col_name].append(arr)
                    elif col_name in ("latitude", "longitude", "level"):
                        arr = np.ctypeslib.as_array(
                            (ctypes.c_double * n_rows).from_address(ch.buffers[1])
                        ).copy()
                        chunks[col_name].append(arr)
                    elif col_name in ("shortName", "typeOfLevel"):
                        chunks[col_name].extend(_read_utf8_child(ch))
                    elif col_name == "value":
                        ctype = ctypes.c_float if stream.dtype == "float32" else ctypes.c_double
                        arr = np.ctypeslib.as_array((ctype * n_rows).from_address(ch.buffers[1])).copy()
                        chunks[col_name].append(arr)
                        total_nulls += int(ch.null_count)
                        if ch.buffers[0]:
                            n_bytes = (n_rows + 7) // 8
                            bmp = np.frombuffer(ctypes.string_at(ch.buffers[0], n_bytes), dtype=np.uint8)
                            valid = np.unpackbits(bmp, bitorder="little", count=n_rows).astype(bool)
                        else:
                            valid = np.ones(n_rows, dtype=bool)
                        val_valid_chunks.append(valid)
            finally:
                batch.release(ctypes.byref(batch))
    finally:
        cs.release(ctypes.byref(cs))
        del cap

    out: dict[str, Any] = {"_valid": np.concatenate(val_valid_chunks), "_null_count": total_nulls}
    for k, v in chunks.items():
        if k in ("shortName", "typeOfLevel"):
            out[k] = v
        else:
            out[k] = np.concatenate(v)
    return out


def test_arrow_stream_parallel_batch_equivalence_and_budget_compliance() -> None:
    ni, nj = 12, 8
    n = ni * nj
    raw_msgs: list[bytes] = []
    for k in range(16):
        vals = np.linspace(240.0 + k * 2.0, 300.0 + k * 2.0, n, dtype=np.float64)
        if k % 3 == 0:
            vals[[0, 5, 19, 47, n - 1]] = np.nan
        meta = {
            **_grid(ni, nj),
            "shortName": "t" if k % 2 == 0 else "u",
            "typeOfLevel": "isobaricInhPa",
            "level": 500 + (k % 4) * 100,
            "dataDate": 20240601,
            "dataTime": 0,
            "step": k * 3,
        }
        raw_msgs.append(gribx.encode_grib2_message(vals, meta, packing="ccsds", bits_per_value=16))
    idx = GribIndex.from_bytes(b"".join(raw_msgs))
    baseline = gribx.arrow_live_stream_count()
    meta_keys = ["shortName", "typeOfLevel", "level", "dataDate", "dataTime", "step"]

    gcoords = idx.grid_coordinates(0)
    q_lats = [
        float(gcoords["latitudes"][0]),
        float(gcoords["latitudes"][2]),
        float(gcoords["latitudes"][5]),
        float(gcoords["latitudes"][7]),
    ]
    q_lons = [
        float(gcoords["longitudes"][0]),
        float(gcoords["longitudes"][5]),
        float(gcoords["longitudes"][9]),
        float(gcoords["longitudes"][11]),
    ]

    for dtype in ("float32", "float64"):
        # 1. MultiMessage: batch_size=1 vs batch_size=8 (with coords + metadata)
        ref_full = _collect_full_stream_with_validity(
            gribx.decode_arrow_stream(
                idx, dtype=dtype, include_coords=True, metadata_keys=meta_keys, batch_size=1
            )
        )
        par_full = _collect_full_stream_with_validity(
            gribx.decode_arrow_stream(
                idx, dtype=dtype, include_coords=True, metadata_keys=meta_keys, batch_size=8
            )
        )
        assert ref_full["_null_count"] == par_full["_null_count"]
        assert np.array_equal(ref_full["_valid"], par_full["_valid"])
        for col in (
            "msg_index",
            "point_index",
            "latitude",
            "longitude",
            "level",
            "dataDate",
            "dataTime",
            "step",
        ):
            assert np.array_equal(ref_full[col], par_full[col])
        assert ref_full["shortName"] == par_full["shortName"]
        assert ref_full["typeOfLevel"] == par_full["typeOfLevel"]
        valid = ref_full["_valid"]
        assert np.array_equal(
            ref_full["value"][valid].view(np.uint32 if dtype == "float32" else np.uint64),
            par_full["value"][valid].view(np.uint32 if dtype == "float32" else np.uint64),
        )

        # 2. PointExtraction: batch_size=1 vs batch_size=64
        ref_pts = _collect_full_stream_with_validity(
            gribx.extract_points_arrow_stream(
                idx, q_lats, q_lons, dtype=dtype, include_coords=True, metadata_keys=meta_keys, batch_size=1
            )
        )
        par_pts = _collect_full_stream_with_validity(
            gribx.extract_points_arrow_stream(
                idx, q_lats, q_lons, dtype=dtype, include_coords=True, metadata_keys=meta_keys, batch_size=64
            )
        )
        assert ref_pts["_null_count"] == par_pts["_null_count"]
        assert np.array_equal(ref_pts["_valid"], par_pts["_valid"])
        for col in (
            "msg_index",
            "point_index",
            "latitude",
            "longitude",
            "level",
            "dataDate",
            "dataTime",
            "step",
        ):
            assert np.array_equal(ref_pts[col], par_pts[col])
        assert ref_pts["shortName"] == par_pts["shortName"]
        valid_pts = ref_pts["_valid"]
        assert np.array_equal(
            ref_pts["value"][valid_pts].view(np.uint32 if dtype == "float32" else np.uint64),
            par_pts["value"][valid_pts].view(np.uint32 if dtype == "float32" else np.uint64),
        )

        # 3. Scoped resource_budget thread-cap compliance
        for cap_threads in (1, 2):
            with gribx.resource_budget(max_threads=cap_threads):
                capped_full = _collect_full_stream_with_validity(
                    gribx.decode_arrow_stream(
                        idx, dtype=dtype, include_coords=False, metadata_keys=meta_keys, batch_size=8
                    )
                )
                capped_pts = _collect_full_stream_with_validity(
                    gribx.extract_points_arrow_stream(
                        idx,
                        q_lats,
                        q_lons,
                        dtype=dtype,
                        include_coords=True,
                        metadata_keys=meta_keys,
                        batch_size=64,
                    )
                )
            assert np.array_equal(capped_full["_valid"], ref_full["_valid"])
            assert np.array_equal(capped_pts["_valid"], ref_pts["_valid"])

    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def test_arrow_stream_parallel_deterministic_first_error() -> None:
    ni, nj = 8, 6
    n = ni * nj
    vals = np.linspace(250.0, 290.0, n, dtype=np.float64)
    good = gribx.encode_grib2_message(
        vals, {**_grid(ni, nj), "shortName": "t"}, packing="simple", bits_per_value=16
    )
    bad_first = _corrupt_grib2_drt(good, 65001)
    bad_second = _corrupt_grib2_drt(good, 65002)
    raw = b"".join([good, good, bad_first, good, bad_second, good])
    idx = GribIndex.from_bytes(raw)
    baseline = gribx.arrow_live_stream_count()

    gcoords = idx.grid_coordinates(0)
    q_lats = [float(gcoords["latitudes"][0]), float(gcoords["latitudes"][2])]
    q_lons = [float(gcoords["longitudes"][0]), float(gcoords["longitudes"][3])]

    for _ in range(5):
        for stream in (
            gribx.decode_arrow_stream(idx, dtype="float64", batch_size=6),
            gribx.extract_points_arrow_stream(idx, q_lats, q_lons, dtype="float64", batch_size=6),
        ):
            cap = stream.__arrow_c_stream__()
            cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
            try:
                batch = CArrowArray()
                rc = cs.get_next(ctypes.byref(cs), ctypes.byref(batch))
                assert rc != 0
                assert not bool(batch.release)
                err_bytes = cs.get_last_error(ctypes.byref(cs))
                assert err_bytes is not None
                err_msg = err_bytes.decode("utf-8")
                assert "65001" in err_msg, f"expected lowest-index error (65001), got: {err_msg}"
            finally:
                cs.release(ctypes.byref(cs))
                del cap, stream

    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def test_arrow_stream_parallel_multicore_speedup_regression() -> None:
    import os
    import time

    if (os.cpu_count() or 1) < 2:
        pytest.skip("requires >= 2 CPU cores")

    ni, nj = 180, 91
    n = ni * nj
    rng = np.random.default_rng(7)
    base = np.linspace(240.0, 310.0, n, dtype=np.float64)
    grid = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 358.0,
        "iDirectionIncrementInDegrees": 2.0,
        "jDirectionIncrementInDegrees": 2.0,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }
    raw = b"".join(
        gribx.encode_grib2_message(
            base + rng.normal(0.0, 2.0, size=n),
            {**grid, "shortName": "t", "step": i},
            packing="ccsds",
            bits_per_value=16,
        )
        for i in range(32)
    )
    idx = GribIndex.from_bytes(raw)
    q_lats = np.linspace(-70.0, 70.0, 24)
    q_lons = np.linspace(10.0, 340.0, 24)

    def drain(stream: Any) -> int:
        cap = stream.__arrow_c_stream__()
        cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
        rows = 0
        try:
            while True:
                batch = CArrowArray()
                assert cs.get_next(ctypes.byref(cs), ctypes.byref(batch)) == 0
                if not bool(batch.release):
                    break
                rows += int(batch.length)
                batch.release(ctypes.byref(batch))
        finally:
            cs.release(ctypes.byref(cs))
            del cap
        return rows

    def min_ms(fn: Any, runs: int = 3) -> float:
        fn()  # warmup
        best = float("inf")
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000.0)
        return best

    with gribx.resource_budget(max_threads=1):
        pts_serial_ms = min_ms(
            lambda: drain(gribx.extract_points_arrow_stream(idx, q_lats, q_lons, batch_size=32))
        )
        full_serial_ms = min_ms(lambda: drain(gribx.decode_arrow_stream(idx, dtype="float32", batch_size=8)))

    pts_parallel_ms = min_ms(
        lambda: drain(gribx.extract_points_arrow_stream(idx, q_lats, q_lons, batch_size=32))
    )
    full_parallel_ms = min_ms(lambda: drain(gribx.decode_arrow_stream(idx, dtype="float32", batch_size=8)))

    assert pts_parallel_ms < pts_serial_ms * 0.85, (
        f"extract_points_arrow_stream did not speed up across cores: "
        f"parallel={pts_parallel_ms:.2f}ms vs serial={pts_serial_ms:.2f}ms"
    )
    assert full_parallel_ms < full_serial_ms * 0.85, (
        f"decode_arrow_stream did not speed up across cores: "
        f"parallel={full_parallel_ms:.2f}ms vs serial={full_serial_ms:.2f}ms"
    )


def _make_zero_point_grib2_message() -> bytes:
    """Build a valid 0-point GRIB2 message from a 1-point regular_ll message."""
    base = bytearray(
        gribx.encode_grib2_message(
            np.array([273.15], dtype=np.float32),
            {
                "gridType": "regular_ll",
                "Ni": 1,
                "Nj": 1,
                "latitudeOfFirstGridPointInDegrees": 0.0,
                "latitudeOfLastGridPointInDegrees": 0.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 0.0,
                "iDirectionIncrementInDegrees": 0.0,
                "jDirectionIncrementInDegrees": 0.0,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
            },
            packing="ieee",
            precision=1,
        )
    )
    pos = 16
    end = len(base) - 4
    while pos < end:
        sec_len = int.from_bytes(base[pos : pos + 4], "big")
        sec_num = base[pos + 4]
        if sec_num == 3:
            base[pos + 6 : pos + 10] = (0).to_bytes(4, "big")
            base[pos + 30 : pos + 34] = (0).to_bytes(4, "big")
            base[pos + 34 : pos + 38] = (0).to_bytes(4, "big")
        elif sec_num == 5:
            base[pos + 5 : pos + 9] = (0).to_bytes(4, "big")
        pos += sec_len
    return bytes(base)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("n_msgs", [1, 2])
def test_arrow_stream_zero_point_message_empty_buffers_are_aligned(dtype: str, n_msgs: int) -> None:
    baseline = gribx.arrow_live_stream_count()
    zero_msg = _make_zero_point_grib2_message()
    idx = GribIndex.from_bytes(zero_msg * n_msgs)

    stream = idx.decode_arrow_stream(
        dtype=dtype,
        include_coords=True,
        metadata_keys=["shortName", "level", "step"],
        batch_size=n_msgs,
    )
    cap = stream.__arrow_c_stream__()
    cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    expected_alignments = [
        8,  # message_index: i64
        8,  # point_index: i64
        8,  # latitude: f64
        8,  # longitude: f64
        4,  # shortName: utf8 (i32 offsets)
        8,  # level: i64
        8,  # step: i64
        4 if dtype == "float32" else 8,  # value: f32 or f64
    ]
    try:
        c_arr = CArrowArray()
        assert cs.get_next(ctypes.byref(cs), ctypes.byref(c_arr)) == 0
        assert bool(c_arr.release)
        try:
            assert c_arr.length == 0
            assert c_arr.n_children == len(expected_alignments)
            for col_i, align in enumerate(expected_alignments):
                child = c_arr.children[col_i].contents
                assert child.length == 0
                for buf_idx in range(1, child.n_buffers):
                    ptr_val = child.buffers[buf_idx]
                    assert ptr_val is not None and ptr_val != 0
                    if buf_idx == 1:
                        assert (ptr_val % align) == 0, (
                            f"col {col_i} buffer {buf_idx} ptr=0x{ptr_val:x} not {align}-byte aligned"
                        )
        finally:
            c_arr.release(ctypes.byref(c_arr))

        if pa is not None:
            pa_table = pa.RecordBatchReader.from_stream(stream).read_all()
            assert pa_table.num_rows == 0
            del pa_table
    finally:
        cs.release(ctypes.byref(cs))
        del cap, stream

    gc.collect()
    assert gribx.arrow_live_stream_count() == baseline


def test_extract_points_arrow_stream_rejects_heterogeneous_grids() -> None:
    base_grid = {
        "gridType": "regular_ll",
        "Ni": 3,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 50.0,
        "latitudeOfLastGridPointInDegrees": 52.0,
        "longitudeOfFirstGridPointInDegrees": 10.0,
        "longitudeOfLastGridPointInDegrees": 12.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "iScansNegatively": 0,
        "jScansPositively": 1,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }
    diff_extent_grid = {
        **base_grid,
        "latitudeOfFirstGridPointInDegrees": 40.0,
        "latitudeOfLastGridPointInDegrees": 42.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "longitudeOfLastGridPointInDegrees": 102.0,
    }
    diff_scan_grid = {**base_grid, "alternativeRowScanning": 1}
    vals = np.arange(9, dtype=np.float64)
    raw = b"".join(
        [
            gribx.encode_grib2_message(vals, {**base_grid, "shortName": "t", "step": 0}),
            gribx.encode_grib2_message(vals, {**diff_extent_grid, "shortName": "t", "step": 6}),
            gribx.encode_grib2_message(vals, {**diff_scan_grid, "shortName": "t", "step": 12}),
            gribx.encode_grib2_message(vals + 1.0, {**base_grid, "shortName": "t", "step": 18}),
        ]
    )

    with pytest.raises(ValueError, match="uniform grid"):
        gribx.extract_points_arrow_stream(raw, [50.0], [10.0])

    with pytest.raises(ValueError, match="uniform grid"):
        gribx.extract_points_arrow_stream(raw, [50.0], [10.0], indices=[0, 2])

    uniform_stream = gribx.extract_points_arrow_stream(raw, [50.0], [10.0], indices=[0, 3])
    cap = uniform_stream.__arrow_c_stream__()
    cs = CArrowArrayStream.from_address(_PyCapsule_GetPointer(cap, b"arrow_array_stream"))
    try:
        rows = 0
        while True:
            batch = CArrowArray()
            assert cs.get_next(ctypes.byref(cs), ctypes.byref(batch)) == 0
            if not bool(batch.release):
                break
            rows += int(batch.length)
            batch.release(ctypes.byref(batch))
        assert rows == 2
    finally:
        cs.release(ctypes.byref(cs))
        del cap, uniform_stream
