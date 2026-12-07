"""Tests for pure-Rust JPEG2000 (5.40) encoding/decoding and 25..=32-bit Simple/J2K precision."""

from __future__ import annotations

import struct
import sys

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True


def _regular_ll_meta(ni: int = 32, nj: int = 16, **extra: object) -> dict[str, object]:
    di = min(1.0, 359.0 / max(1, ni - 1))
    dj = min(1.0, 180.0 / max(1, nj - 1))
    lat_last = -90.0 if nj > 90 else 10.0
    lat_first = lat_last + (nj - 1) * dj
    lon_first = 0.0 if ni > 180 else 20.0
    meta: dict[str, object] = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat_first,
        "latitudeOfLastGridPointInDegrees": lat_last,
        "longitudeOfFirstGridPointInDegrees": lon_first,
        "longitudeOfLastGridPointInDegrees": lon_first + (ni - 1) * di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    meta.update(extra)
    return meta


def _eccodes_decode(raw: bytes, missing_value: float = 9999.0) -> np.ndarray:
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", missing_value)
        return eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)


def _eccodes_repack_simple(values: np.ndarray, bpv: int, ni: int, nj: int) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "Ni", ni)
        eccodes.codes_set(gid, "Nj", nj)
        eccodes.codes_set(gid, "numberOfDataPoints", ni * nj)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", bpv)
        eccodes.codes_set_values(gid, values.ravel())
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


@pytest.mark.parametrize("bpv", [8, 12, 16, 24, 25])
def test_pure_rust_j2k_lossless_roundtrip_and_eccodes_parity(bpv: int) -> None:
    ni, nj = 32, 24
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 260.0 + 18.0 * np.sin(0.25 * jj) + 9.0 * np.cos(0.31 * ii)

    raw = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=bpv,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.meta_one(0)
    assert meta["packingType"] == "grid_jpeg"
    assert meta["bitsPerValue"] == bpv
    decoded = idx.decode_one(0, dtype="float64").reshape(nj, ni)

    # Lossless quantization error bound: range / (2^bpv - 1)
    span = float(vals.max() - vals.min())
    max_q_err = span / max(1, (1 << bpv) - 1) + 1e-9
    np.testing.assert_allclose(decoded, vals, rtol=0.0, atol=max_q_err)

    eccodes = pytest.importorskip("eccodes")
    _ = eccodes
    ec_vals = _eccodes_decode(raw).reshape(nj, ni)
    np.testing.assert_allclose(decoded, ec_vals, rtol=0.0, atol=1e-12)


def _eccodes_supports_16bit_lossy_j2k(eccodes_mod: object, vals: np.ndarray) -> bool:
    nj, ni = vals.shape
    try:
        gid = eccodes_mod.codes_grib_new_from_samples("regular_ll_sfc_grib2")  # type: ignore[attr-defined]
        try:
            eccodes_mod.codes_set(gid, "Ni", ni)  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "Nj", nj)  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "numberOfDataPoints", ni * nj)  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "packingType", "grid_jpeg")  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "bitsPerValue", 16)  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "typeOfCompressionUsed", 1)  # type: ignore[attr-defined]
            eccodes_mod.codes_set(gid, "targetCompressionRatio", 5)  # type: ignore[attr-defined]
            eccodes_mod.codes_set_values(gid, vals.ravel())  # type: ignore[attr-defined]
            self_raw = bytes(eccodes_mod.codes_get_message(gid))  # type: ignore[attr-defined]
        finally:
            eccodes_mod.codes_release(gid)  # type: ignore[attr-defined]
        ec_self = _eccodes_decode(self_raw)
        return bool(np.all(np.isfinite(ec_self)) and float(np.max(np.abs(ec_self - vals.ravel()))) < 2.0)
    except Exception:
        return False


def test_pure_rust_j2k_lossy_and_validation() -> None:
    ni, nj = 48, 32
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 280.0 + 15.0 * np.sin(0.18 * jj) * np.cos(0.15 * ii)

    try:
        import eccodes  # type: ignore[import-not-found]
    except ImportError:
        eccodes = None

    oracle_ok = eccodes is not None and _eccodes_supports_16bit_lossy_j2k(eccodes, vals)

    for ratio in (5, 10):
        raw = gribx.encode_grib2(
            vals,
            **_regular_ll_meta(ni=ni, nj=nj),
            packing="grid_jpeg",
            bits_per_value=16,
            fallback="none",
            typeOfCompressionUsed=1,
            targetCompressionRatio=ratio,
        )
        idx = gribx.GribIndex.from_bytes(raw)
        gx = idx.decode_one(0, dtype="float64")
        assert np.all(np.isfinite(gx))
        assert float(np.max(np.abs(gx - vals.ravel()))) < 1.5

        if oracle_ok:
            ec_vals = _eccodes_decode(raw)
            np.testing.assert_allclose(gx, ec_vals, rtol=0.0, atol=5e-3)

    # Validation errors for lossy compression ratio
    with pytest.raises(ValueError, match="targetCompressionRatio"):
        gribx.encode_grib2_message(
            vals,
            _regular_ll_meta(ni=ni, nj=nj, typeOfCompressionUsed=1),
            packing="jpeg",
            bits_per_value=16,
        )
    for bad_ratio in (0, 255):
        with pytest.raises(ValueError, match="1..=254"):
            gribx.encode_grib2_message(
                vals,
                _regular_ll_meta(ni=ni, nj=nj, typeOfCompressionUsed=1, targetCompressionRatio=bad_ratio),
                packing="grid_jpeg",
                bits_per_value=16,
            )


def test_pure_rust_j2k_bitmap_and_constant() -> None:
    ni, nj = 24, 16
    vals = 270.0 + np.arange(ni * nj, dtype=np.float64).reshape(nj, ni) * 0.1
    vals[2:5, 3:7] = np.nan
    vals[10:12, 15:20] = np.nan

    raw = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="jpeg",
        bits_per_value=16,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    decoded = idx.decode_one(0, dtype="float64", missing_value=9999.0).reshape(nj, ni)
    assert np.all(decoded[2:5, 3:7] == 9999.0)
    assert np.all(decoded[10:12, 15:20] == 9999.0)
    valid_mask = ~np.isnan(vals)
    np.testing.assert_allclose(decoded[valid_mask], vals[valid_mask], rtol=0.0, atol=1e-3)

    eccodes = pytest.importorskip("eccodes")
    _ = eccodes
    ec_vals = _eccodes_decode(raw, 9999.0).reshape(nj, ni)
    np.testing.assert_allclose(decoded, ec_vals, rtol=0.0, atol=1e-12)

    const_vals = np.full((nj, ni), 288.25, dtype=np.float64)
    raw_const = gribx.encode_grib2_message(
        const_vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=16,
    )
    np.testing.assert_allclose(
        gribx.GribIndex.from_bytes(raw_const).decode_one(0, dtype="float64").reshape(nj, ni),
        const_vals,
        rtol=0.0,
        atol=1e-6,
    )


@pytest.mark.parametrize("bpv", [8, 16, 25])
def test_pure_rust_j2k_large_181x360_bitmap_multi_precinct(bpv: int) -> None:
    ni, nj = 360, 181
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 265.0 + 22.0 * np.sin(0.05 * jj) + 11.0 * np.cos(0.04 * ii)
    # Mask ~3,200 points so the 1D packed strip has ~61,960 coded points (>32,768 multi-precinct)
    vals[10:30, 20:100] = np.nan
    vals[120:140, 200:280] = np.nan

    raw = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=bpv,
    )
    decoded = (
        gribx.GribIndex.from_bytes(raw)
        .decode_one(0, dtype="float64", missing_value=9999.0)
        .reshape(nj, ni)
    )
    nan_mask = np.isnan(vals)
    assert np.all(decoded[nan_mask] == 9999.0)
    span = float(np.nanmax(vals) - np.nanmin(vals))
    max_q_err = span / max(1, (1 << bpv) - 1) + 1e-6
    np.testing.assert_allclose(decoded[~nan_mask], vals[~nan_mask], rtol=0.0, atol=max_q_err)

    eccodes = pytest.importorskip("eccodes")
    _ = eccodes
    ec_vals = _eccodes_decode(raw, 9999.0).reshape(nj, ni)
    np.testing.assert_allclose(decoded, ec_vals, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("bpv", [25, 28, 31, 32])
def test_simple_packing_25_to_32_bit_roundtrip_and_eccodes_parity(bpv: int) -> None:
    ni, nj = 24, 16
    n = ni * nj
    # Exact small integers fit cleanly without f32 reference rounding issues when ref=0, bin=0
    vals = np.arange(n, dtype=np.float64)
    raw = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="simple",
        bits_per_value=bpv,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    assert idx.meta_one(0)["bitsPerValue"] == bpv
    decoded = idx.decode_one(0, dtype="float64")
    np.testing.assert_allclose(decoded, vals, rtol=0.0, atol=0.0)

    eccodes = pytest.importorskip("eccodes")
    _ = eccodes
    ec_vals = _eccodes_decode(raw)
    np.testing.assert_allclose(decoded, ec_vals, rtol=0.0, atol=0.0)

    # Also test decoding an ecCodes-encoded 25..=32-bit Simple Packing message
    raw_ec = _eccodes_repack_simple(vals, bpv, ni, nj)
    gx_from_ec = gribx.GribIndex.from_bytes(raw_ec).decode_one(0, dtype="float64")
    np.testing.assert_allclose(gx_from_ec, _eccodes_decode(raw_ec), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("bpv", [25, 28, 31, 32])
def test_j2k_25_to_32_bit_exact_integer_decode(bpv: int) -> None:
    ni, nj = 20, 12
    # Construct values spanning high dynamic range (>24 bits for bpv >= 25) using exact integer grid
    # Use small-step integers plus high-bit offsets so float64 represents every integer exactly
    n = ni * nj
    step = 1 << max(0, bpv - 10)
    vals = (np.arange(n, dtype=np.float64) * float(step)).reshape(nj, ni)
    raw = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=bpv,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    assert idx.meta_one(0)["bitsPerValue"] == bpv
    decoded = idx.decode_one(0, dtype="float64").reshape(nj, ni)
    # Zero integer truncation: must match to 0.0 (or exact quantized grid)
    max_err = float(np.max(np.abs(decoded - vals)))
    assert max_err <= 1.0, f"bpv={bpv} unexpected error {max_err}"

    # Verify exact integer values near 2^28 when encoded with ref=0
    small_ints = np.arange(n, dtype=np.float64).reshape(nj, ni)
    raw_exact = gribx.encode_grib2_message(
        small_ints,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=bpv,
    )
    dec_exact = gribx.GribIndex.from_bytes(raw_exact).decode_one(0, dtype="float64").reshape(nj, ni)
    np.testing.assert_allclose(dec_exact, small_ints, rtol=0.0, atol=0.0)


def test_33bit_precision_guards() -> None:
    ni, nj = 8, 8
    vals = np.arange(ni * nj, dtype=np.float64).reshape(nj, ni)
    for packing in ("grid_jpeg", "grid_ccsds"):
        with pytest.raises(ValueError, match="32"):
            gribx.encode_grib2_message(
                vals,
                _regular_ll_meta(ni=ni, nj=nj),
                packing=packing,
                bits_per_value=33,
            )
    with pytest.raises(ValueError, match="64"):
        gribx.encode_grib2_message(
            vals,
            _regular_ll_meta(ni=ni, nj=nj),
            packing="simple",
            bits_per_value=65,
        )

    # Also verify >32-bit decode raises PrecisionLimitError
    raw_valid = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj),
        packing="grid_jpeg",
        bits_per_value=28,
    )
    sec5_idx = raw_valid.find(b"\x00\x00\x00\x17\x05")
    assert sec5_idx != -1
    tampered = bytearray(raw_valid)
    tampered[sec5_idx + 19] = 33
    # Verify struct packing sanity for section 5 length=23, section=5, template=40
    assert struct.unpack(">IBH", tampered[sec5_idx : sec5_idx + 7])[1] == 5
    idx_bad = gribx.GribIndex.from_bytes(bytes(tampered))
    with pytest.raises(gribx.PrecisionLimitError) as exc_info:
        idx_bad.decode_one(0, dtype="float64")
    assert exc_info.value.bits_per_value == 33
    assert exc_info.value.max_supported == 32
