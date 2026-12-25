"""Regression tests for Issues #236, #237, and #240 (spectral bounds, batch guards, DRT metadata)."""

from __future__ import annotations

import struct
import sys
import time
from typing import Any

import numpy as np
import pytest

import gribx
from gribx.hypercube import resolve_values_dtype

sys.dont_write_bytecode = True


def _build_minimal_grib2_message(sec3: bytes, sec5: bytes, sec6: bytes, sec7: bytes) -> bytes:
    """Build a valid single-field GRIB2 message from raw sections 3, 5, 6, 7."""
    sec1 = bytearray(21)
    sec1[0:4] = struct.pack(">I", 21)
    sec1[4] = 1
    sec1[5:7] = struct.pack(">H", 98)  # centre=ecmf
    sec1[9] = 2  # tablesVersion
    sec1[12:14] = struct.pack(">H", 2024)
    sec1[14] = 6
    sec1[15] = 1

    sec4 = bytearray(34)
    sec4[0:4] = struct.pack(">I", 34)
    sec4[4] = 4
    sec4[9] = 0  # param cat
    sec4[10] = 0  # param num (t)
    sec4[22] = 100  # isobaricInhPa
    sec4[24:28] = struct.pack(">i", 50000)

    body = bytes(sec1) + sec3 + bytes(sec4) + sec5 + sec6 + sec7
    total_len = 16 + len(body) + 4
    sec0 = b"GRIB" + b"\x00\x00" + bytes([0, 2]) + struct.pack(">Q", total_len)
    return sec0 + body + b"7777"


def _make_gdt3_50_sec3(num_points: int, j: int, k: int, m: int) -> bytes:
    sec3 = bytearray(28)
    sec3[0:4] = struct.pack(">I", 28)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", num_points)
    sec3[12:14] = struct.pack(">H", 50)
    sec3[14:18] = struct.pack(">I", j)
    sec3[18:22] = struct.pack(">I", k)
    sec3[22:26] = struct.pack(">I", m)
    return bytes(sec3)


def _make_gdt3_63_sec3(num_points: int, bif_i: int, bif_j: int, trunc_type: int) -> bytes:
    sec3 = bytearray(121)
    sec3[0:4] = struct.pack(">I", 121)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", num_points)
    sec3[12:14] = struct.pack(">H", 63)
    sec3[14] = 2  # gridPointPosition
    sec3[15:19] = struct.pack(">I", bif_i)
    sec3[19:23] = struct.pack(">I", bif_j)
    sec3[23] = trunc_type
    return bytes(sec3)


def test_issue_236_spectral_truncation_o1_and_overflow_safe() -> None:
    """Issue #236: GDT 3.50 with huge J/K/M must index in O(1) without hang or overflow."""
    sec5 = bytearray(21)
    sec5[0:4] = struct.pack(">I", 21)
    sec5[4] = 5
    sec5[5:9] = struct.pack(">I", 4)
    sec5[9:11] = struct.pack(">H", 50)
    sec6 = b"\x00\x00\x00\x06\x06\xff"
    sec7 = b"\x00\x00\x00\x09\x07\x00\x00\x00\x00"

    # Case 1: M = 2_000_000 with J=0, K=1 -> count is 4 in O(1)
    msg_m = _build_minimal_grib2_message(_make_gdt3_50_sec3(0, 0, 1, 2_000_000), bytes(sec5), sec6, sec7)
    t0 = time.perf_counter()
    idx_m = gribx.GribIndex.from_bytes(msg_m)
    elapsed_m = time.perf_counter() - t0
    assert elapsed_m < 1.0
    assert idx_m.metadata()[0]["numberOfPoints"] == 4

    # Case 2: J=K=M=u32::MAX must not panic on overflow
    msg_max = _build_minimal_grib2_message(
        _make_gdt3_50_sec3(0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF), bytes(sec5), sec6, sec7
    )
    t1 = time.perf_counter()
    idx_max = gribx.GribIndex.from_bytes(msg_max)
    elapsed_max = time.perf_counter() - t1
    assert elapsed_max < 1.0
    assert idx_max.metadata()[0]["numberOfPoints"] > 0


@pytest.mark.parametrize("trunc_type", [77, 88, 99])
def test_issue_236_bifourier_huge_truncation_rejects_fast(trunc_type: int) -> None:
    """Issue #236: Bi-Fourier decode/encode with huge bif_i/bif_j fails fast without OOM."""
    sec3 = _make_gdt3_63_sec3(4, 2_000_000, 2_000_000, trunc_type)
    sec5 = bytearray(35)
    sec5[0:4] = struct.pack(">I", 35)
    sec5[4] = 5
    sec5[5:9] = struct.pack(">I", 4)
    sec5[9:11] = struct.pack(">H", 53)
    sec5[19] = 16  # bpv
    sec5[20] = 77  # sub_trunc Rectangle
    sec5[21] = 1  # keep_axes
    sec5[26:28] = struct.pack(">H", 0)
    sec5[28:30] = struct.pack(">H", 0)
    sec5[30:34] = struct.pack(">I", 4)
    sec5[34] = 1  # IEEE32
    sec6 = b"\x00\x00\x00\x06\x06\xff"
    sec7 = bytearray(21)
    sec7[0:4] = struct.pack(">I", 21)
    sec7[4] = 7

    msg = _build_minimal_grib2_message(sec3, bytes(sec5), sec6, bytes(sec7))
    idx = gribx.GribIndex.from_bytes(msg)

    t0 = time.perf_counter()
    with pytest.raises(Exception):
        idx.decode_one(0)
    assert time.perf_counter() - t0 < 1.0

    t1 = time.perf_counter()
    with pytest.raises(Exception):
        gribx.encode_grib2_message(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            packing="bifourier_complex",
            template=msg,
        )
    assert time.perf_counter() - t1 < 1.0


def test_issue_237_complex_zero_groups_with_bitmap_roundtrip() -> None:
    """Issue #237: DRT 5.2 with ngroups==0 and bitmap decodes cleanly via Python API."""
    # Construct DRT 5.2 message with ngroups == 0 and a 4-point bitmap [1, 0, 1, 0]
    sec3 = bytearray(72)
    sec3[0:4] = struct.pack(">I", 72)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", 4)
    sec3[12:14] = struct.pack(">H", 0)
    sec3[30:34] = struct.pack(">I", 2)
    sec3[34:38] = struct.pack(">I", 2)
    sec3[46:50] = struct.pack(">i", 10_000_000)
    sec3[55:59] = struct.pack(">i", 0)
    sec3[59:63] = struct.pack(">i", 0)
    sec3[63:67] = struct.pack(">i", 10_000_000)
    sec3[67:71] = struct.pack(">i", 10_000_000)

    sec5 = bytearray(47)
    sec5[0:4] = struct.pack(">I", 47)
    sec5[4] = 5
    sec5[5:9] = struct.pack(">I", 2)
    sec5[9:11] = struct.pack(">H", 2)
    sec5[11:15] = struct.pack(">f", 273.15)
    # ngroups = 0 at sec5[31..35]
    sec6 = b"\x00\x00\x00\x07\x06\x00\xa0"  # bitmap indicator 0, bits 1010_0000
    sec7 = b"\x00\x00\x00\x05\x07"

    msg = _build_minimal_grib2_message(bytes(sec3), bytes(sec5), sec6, sec7)
    idx = gribx.GribIndex.from_bytes(msg)
    arr = idx.decode_one(0, dtype="float64")
    expected = np.array([273.15, np.nan, 273.15, np.nan], dtype=np.float64)
    np.testing.assert_allclose(arr, expected, equal_nan=True)


def test_issue_240_drt_200_bits_per_value_and_eccodes_oracle() -> None:
    """Issue #240: DRT 5.200 reads bitsPerValue from sec5[11], not sec5[19]."""
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        # levelValues[1] = 7200 (0x1c20) sets sec5[19] = 0x1c = 28 (> 24)
        vals = [1.0] * 10 + [720.0] * 10 + [730.0] * 10
        eccodes.codes_set(gid, "Ni", len(vals))
        eccodes.codes_set(gid, "Nj", 1)
        eccodes.codes_set(gid, "numberOfDataPoints", len(vals))
        eccodes.codes_set(gid, "packingType", "grid_run_length")
        eccodes.codes_set(gid, "numberOfValues", len(vals))
        eccodes.codes_set(gid, "bitsPerValue", 8)
        eccodes.codes_set(gid, "maxLevelValue", 3)
        eccodes.codes_set(gid, "numberOfLevelValues", 3)
        eccodes.codes_set(gid, "decimalScaleFactor", 1)
        eccodes.codes_set_array(gid, "levelValues", [10, 7200, 7300])
        eccodes.codes_set_values(gid, vals)
        raw = bytes(eccodes.codes_get_message(gid))
        ec_bpv = int(eccodes.codes_get(gid, "bitsPerValue"))
    finally:
        eccodes.codes_release(gid)

    assert ec_bpv == 8
    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.metadata()[0]
    assert meta["packingType"] == "grid_run_length"
    assert meta["bitsPerValue"] == ec_bpv
    assert idx.needs_float64([0]) is False


@pytest.mark.parametrize("unpacked_prec,expected_dtype", [(1, np.float32), (2, np.float64)])
def test_issue_240_drt_51_53_precision_auto_dtype_and_eccodes_oracle(
    unpacked_prec: int, expected_dtype: type[np.floating[Any]]
) -> None:
    """Issue #240: DRT 5.51 and 5.53 extract sec5[34] so values_dtype='auto' preserves float64."""
    eccodes = pytest.importorskip("eccodes")

    # 1. DRT 5.51 (spectral_complex) via ecCodes
    gid_sh = eccodes.codes_grib_new_from_samples("sh_ml_grib2")
    try:
        eccodes.codes_set(gid_sh, "J", 4)
        eccodes.codes_set(gid_sh, "K", 4)
        eccodes.codes_set(gid_sh, "M", 4)
        eccodes.codes_set(gid_sh, "numberOfDataPoints", 30)
        eccodes.codes_set(gid_sh, "packingType", "spectral_complex")
        eccodes.codes_set(gid_sh, "numberOfValues", 30)
        eccodes.codes_set(gid_sh, "subSetJ", 1)
        eccodes.codes_set(gid_sh, "subSetK", 1)
        eccodes.codes_set(gid_sh, "subSetM", 1)
        eccodes.codes_set(gid_sh, "unpackedSubsetPrecision", unpacked_prec)
        eccodes.codes_set(gid_sh, "bitsPerValue", 16)
        n_sh = 30
        sh_vals = np.linspace(1.0 + 1e-11, 2.0 + 2e-11, n_sh, dtype=np.float64)
        eccodes.codes_set_values(gid_sh, sh_vals)
        raw_sh = bytes(eccodes.codes_get_message(gid_sh))
        ec_sh_prec = int(eccodes.codes_get(gid_sh, "unpackedSubsetPrecision"))
        ec_sh_vals = np.asarray(eccodes.codes_get_values(gid_sh), dtype=np.float64)
    finally:
        eccodes.codes_release(gid_sh)

    idx_sh = gribx.GribIndex.from_bytes(raw_sh)
    meta_sh = idx_sh.metadata()[0]
    assert meta_sh["packingType"] == "spectral_complex"
    assert meta_sh["precision"] == ec_sh_prec == unpacked_prec
    assert idx_sh.needs_float64([0]) is (unpacked_prec >= 2)
    with gribx.open_dataset(raw_sh, values_dtype="auto") as ds_sh:
        da_sh = next(iter(ds_sh.data_vars.values()))
        assert da_sh.dtype == np.dtype(expected_dtype)
        if unpacked_prec == 2:
            # Unpacked subset coefficients must preserve full float64 precision
            np.testing.assert_allclose(da_sh.values.ravel(), ec_sh_vals, rtol=1e-12, atol=1e-12)

    # 2. DRT 5.53 (bifourier_complex) via ecCodes
    gid_bf = eccodes.codes_grib_new_from_samples("lambert_bf_grib2")
    try:
        eccodes.codes_set(gid_bf, "biFourierResolutionParameterN", 6)
        eccodes.codes_set(gid_bf, "biFourierResolutionParameterM", 8)
        eccodes.codes_set(gid_bf, "biFourierTruncationType", 88)
        eccodes.codes_set(gid_bf, "numberOfDataPoints", 176)
        eccodes.codes_set(gid_bf, "LxInMetres", 2000)
        eccodes.codes_set(gid_bf, "LyInMetres", 2000)
        eccodes.codes_set(gid_bf, "LuxInMetres", 1800)
        eccodes.codes_set(gid_bf, "LuyInMetres", 1800)
        eccodes.codes_set(gid_bf, "LcxInMetres", 100)
        eccodes.codes_set(gid_bf, "LcyInMetres", 100)
        eccodes.codes_set(gid_bf, "packingType", "bifourier_complex")
        eccodes.codes_set(gid_bf, "numberOfValues", 176)
        eccodes.codes_set(gid_bf, "biFourierSubTruncationType", 99)
        eccodes.codes_set(gid_bf, "biFourierResolutionSubSetParameterN", 3)
        eccodes.codes_set(gid_bf, "biFourierResolutionSubSetParameterM", 3)
        eccodes.codes_set(gid_bf, "biFourierPackingModeForAxes", 1)
        eccodes.codes_set(gid_bf, "unpackedSubsetPrecision", unpacked_prec)
        eccodes.codes_set(gid_bf, "bitsPerValue", 16)
        n_bf = 176
        k_arr = np.arange(n_bf, dtype=np.float64)
        bf_vals = np.sin(k_arr * 0.17) / (1.0 + (k_arr // 4) * 0.5)
        bf_vals[0] = 275.25 + 1e-11
        eccodes.codes_set_values(gid_bf, bf_vals)
        raw_bf = bytes(eccodes.codes_get_message(gid_bf))
        ec_bf_prec = int(eccodes.codes_get(gid_bf, "unpackedSubsetPrecision"))
        ec_bf_vals = np.asarray(eccodes.codes_get_values(gid_bf), dtype=np.float64)
    finally:
        eccodes.codes_release(gid_bf)

    idx_bf = gribx.GribIndex.from_bytes(raw_bf)
    meta_bf = idx_bf.metadata()[0]
    assert meta_bf["packingType"] == "bifourier_complex"
    assert meta_bf["precision"] == ec_bf_prec == unpacked_prec
    assert idx_bf.needs_float64([0]) is (unpacked_prec >= 2)
    with gribx.open_dataset(raw_bf, values_dtype="auto") as ds_bf:
        da_bf = next(iter(ds_bf.data_vars.values()))
        assert da_bf.dtype == np.dtype(expected_dtype)
        if unpacked_prec == 2:
            np.testing.assert_allclose(da_bf.values.ravel(), ec_bf_vals, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "packing_type",
    ["grid_ieee", "spectral_ieee", "spectral_complex", "bifourier_complex"],
)
def test_issue_240_hypercube_python_fallback_auto_dtype(packing_type: str) -> None:
    """Issue #240: Pure-Python resolve_values_dtype fallback recognizes all float64 precision packings."""

    class _MockFieldIndex:
        grib_index = object()  # No needs_float64 attribute -> triggers Python fallback

        def __init__(self, meta: dict[str, Any]) -> None:
            self._meta = meta

        def iter_index(self):
            yield (("t",), [0])

        def meta_for(self, mid: int) -> dict[str, Any]:
            assert mid == 0
            return self._meta

    assert (
        resolve_values_dtype(
            "auto",
            _MockFieldIndex({"packingType": packing_type, "bitsPerValue": 16, "precision": 2}),  # type: ignore[arg-type]
        )
        == np.dtype("float64")
    )
    assert (
        resolve_values_dtype(
            "auto",
            _MockFieldIndex(
                {"packingType": packing_type, "bitsPerValue": 16, "unpackedSubsetPrecision": 2}
            ),  # type: ignore[arg-type]
        )
        == np.dtype("float64")
    )
    assert (
        resolve_values_dtype(
            "auto",
            _MockFieldIndex({"packingType": packing_type, "bitsPerValue": 16, "precision": 1}),  # type: ignore[arg-type]
        )
        == np.dtype("float32")
    )
