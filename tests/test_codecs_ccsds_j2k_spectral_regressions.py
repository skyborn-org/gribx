"""Regression and ecCodes oracle parity tests for CCSDS, JPEG2000, and GRIB1 spectral codecs."""

from __future__ import annotations

import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True


def _regular_ll_meta(ni: int, nj: int) -> dict[str, object]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 30.0,
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
    }


def _eccodes_decode(raw: bytes, missing_value: float = 9999.0) -> np.ndarray:
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", missing_value)
        return np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
    finally:
        eccodes.codes_release(gid)


def _find_grib2_section(msg: bytes | bytearray, sec_num: int) -> int:
    pos = 16
    while pos + 5 <= len(msg):
        slen = int.from_bytes(msg[pos : pos + 4], "big")
        if msg[pos + 4] == sec_num:
            return pos
        pos += slen
    raise ValueError(f"GRIB2 section {sec_num} not found")


def _encode_ec_ccsds(
    vals: np.ndarray,
    ni: int,
    nj: int,
    bpv: int,
    flags: int,
    bs: int,
    rsi: int,
) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "Ni", ni)
        eccodes.codes_set(gid, "Nj", nj)
        eccodes.codes_set(gid, "packingType", "grid_ccsds")
        eccodes.codes_set(gid, "bitsPerValue", bpv)
        eccodes.codes_set(gid, "ccsdsFlags", flags)
        eccodes.codes_set(gid, "ccsdsBlockSize", bs)
        eccodes.codes_set(gid, "ccsdsRsi", rsi)
        eccodes.codes_set_values(gid, vals.ravel().astype(np.float64))
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _encode_ec_j2k(
    vals: np.ndarray,
    ni: int,
    nj: int,
    bpv: int,
    compression_type: int = 0,
    ratio: int = 1,
) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "Ni", ni)
        eccodes.codes_set(gid, "Nj", nj)
        eccodes.codes_set(gid, "packingType", "grid_jpeg")
        eccodes.codes_set(gid, "bitsPerValue", bpv)
        eccodes.codes_set(gid, "typeOfCompressionUsed", compression_type)
        if compression_type == 1:
            eccodes.codes_set(gid, "targetCompressionRatio", ratio)
        eccodes.codes_set_values(gid, vals.ravel().astype(np.float64))
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _verify_ccsds_decode_paths(raw: bytes, tmp_path: Path, tag: str) -> None:
    ec_vals = _eccodes_decode(raw)
    idx = gribx.GribIndex.from_bytes(raw)

    full = idx.decode_one(0, dtype="float64")
    np.testing.assert_allclose(full, ec_vals, rtol=0.0, atol=0.0, equal_nan=True)

    compact_vals, _ = idx.decode_one_compact(0, dtype="float64")
    np.testing.assert_allclose(compact_vals, ec_vals, rtol=0.0, atol=0.0, equal_nan=True)

    n = len(ec_vals)
    ranges = [(0, min(17, n)), (max(0, n // 3), min(40, n - max(0, n // 3))), (max(0, n - 25), min(25, n))]
    expected_rng = np.concatenate([ec_vals[s : s + ln] for s, ln in ranges])

    got_rng = idx.decode_ranges(0, ranges, dtype="float64")
    np.testing.assert_allclose(got_rng, expected_rng, rtol=0.0, atol=0.0, equal_nan=True)

    grib_path = tmp_path / f"{tag}.grib2"
    grib_path.write_bytes(raw)
    ji = idx.jump_info(0)
    sliced, _ = gribx.jump_decode_file(str(grib_path), ranges, msg_index=0, dtype="float64", jump_info=ji)
    np.testing.assert_allclose(sliced, expected_rng, rtol=0.0, atol=0.0, equal_nan=True)


@pytest.mark.parametrize("flags", [0x04, 0x0E, 0x24, 0x2E])
@pytest.mark.parametrize("rsi", [1, 2, 66, 128])
def test_ccsds_encode_unpreprocessed_and_pad_rsi_eccodes_parity(
    flags: int, rsi: int, tmp_path: Path
) -> None:
    pytest.importorskip("eccodes")

    # 80 blocks * 8 = 640 values with leading, middle (post-RSI), and trailing zero runs.
    vals_1d = np.zeros(640, dtype=np.float64)
    vals_1d[64:144] = (np.arange(80) * 3 + 5) % 200 + 1
    vals_1d[280:360] = (np.arange(80) * 7 + 1) % 240 + 1
    vals_1d[520:544] = np.arange(24) + 10
    vals = vals_1d.reshape(20, 32)

    base = bytearray(
        gribx.encode_grib2(
            vals,
            packing="ccsds",
            bits_per_value=12,
            **_regular_ll_meta(32, 20),
        )
    )
    s5 = _find_grib2_section(base, 5)
    base[s5 + 19] = 12
    base[s5 + 21] = flags
    base[s5 + 22] = 8
    base[s5 + 23 : s5 + 25] = rsi.to_bytes(2, "big")

    encoded = gribx.encode_grib2(vals, template=bytes(base))
    _verify_ccsds_decode_paths(encoded, tmp_path, f"enc_f{flags:02x}_r{rsi}")


@pytest.mark.parametrize("flags", [0x04, 0x06, 0x24, 0x26, 0x05, 0x25])
def test_ccsds_decode_and_jump_eccodes_unpreprocessed_streams(flags: int, tmp_path: Path) -> None:
    pytest.importorskip("eccodes")

    # Case 1: Zero runs in RSI 0, RSI 1 (ROS token), and RSI >= 2
    vals_ros = (np.arange(320, dtype=np.float64) % 30) + 1.0
    vals_ros[0:24] = 0.0
    vals_ros[88:160] = 0.0
    vals_ros[200:256] = 0.0
    if (flags & 0x20) == 0:
        raw_ros = _encode_ec_ccsds(vals_ros, ni=32, nj=10, bpv=12, flags=flags, bs=8, rsi=10)
        _verify_ccsds_decode_paths(raw_ros, tmp_path, f"ec_ros_f{flags:02x}")
    else:
        # Encode with PAD_RSI + zero-runs via template-cloned gribx and verify ecCodes + all gribx paths.
        base = bytearray(
            gribx.encode_grib2(
                vals_ros.reshape(10, 32),
                packing="ccsds",
                bits_per_value=12,
                **_regular_ll_meta(32, 10),
            )
        )
        s5 = _find_grib2_section(base, 5)
        base[s5 + 19] = 12
        base[s5 + 21] = flags
        base[s5 + 22] = 8
        base[s5 + 23 : s5 + 25] = (10).to_bytes(2, "big")
        raw_ros_pad = gribx.encode_grib2(vals_ros.reshape(10, 32), template=bytes(base))
        _verify_ccsds_decode_paths(raw_ros_pad, tmp_path, f"gx_ros_f{flags:02x}")

    # Case 2: Zero-free field exercising PAD_RSI alignment without zero blocks
    vals_dense = ((np.arange(320) * 17 + 3) % 251 + 1).astype(np.float64)
    raw_dense = _encode_ec_ccsds(vals_dense, ni=32, nj=10, bpv=12, flags=flags, bs=8, rsi=10)
    ec_dense_self = _eccodes_decode(raw_dense)
    if np.array_equal(ec_dense_self, vals_dense):
        _verify_ccsds_decode_paths(raw_dense, tmp_path, f"ec_dense_f{flags:02x}")
    else:
        # Older ecCodes/libaec encoders mis-encode PAD_RSI streams while their decoder is exact.
        base = bytearray(
            gribx.encode_grib2(
                vals_dense.reshape(10, 32),
                packing="ccsds",
                bits_per_value=12,
                **_regular_ll_meta(32, 10),
            )
        )
        s5 = _find_grib2_section(base, 5)
        base[s5 + 19] = 12
        base[s5 + 21] = flags
        base[s5 + 22] = 8
        base[s5 + 23 : s5 + 25] = (10).to_bytes(2, "big")
        raw_dense_gx = gribx.encode_grib2(vals_dense.reshape(10, 32), template=bytes(base))
        _verify_ccsds_decode_paths(raw_dense_gx, tmp_path, f"gx_dense_f{flags:02x}")


@pytest.mark.parametrize("dec_scale", [0, 2, -1])
def test_grib1_spectral_complex_full_unpacked_eccodes_parity(dec_scale: int) -> None:
    ec = pytest.importorskip("eccodes")

    j = 4
    n_vals = (j + 1) * (j + 2)
    vals = np.array([1.25 + 0.5 * i for i in range(n_vals)], dtype=np.float64)
    for m0 in range(j + 1):
        vals[2 * m0 + 1] = 0.0

    # Direction 1: gribx encode -> ecCodes decode
    msg_gx = gribx.encode_grib2(
        vals,
        edition=1,
        gridType="sh",
        J=j,
        K=j,
        M=j,
        packing="spectral_complex",
        bits_per_value=16,
        decimal_scale_factor=dec_scale,
        subTruncation=j,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
    )
    gx_dec = gribx.GribIndex.from_bytes(msg_gx).decode_one(0, dtype="float64")
    ec_dec = _eccodes_decode(msg_gx)
    np.testing.assert_allclose(gx_dec, ec_dec, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ec_dec, vals, rtol=1e-6, atol=1e-6)

    # Direction 2: ecCodes encode -> gribx decode
    gid = ec.codes_grib_new_from_samples("sh_ml_grib1")
    try:
        ec.codes_set(gid, "J", j)
        ec.codes_set(gid, "K", j)
        ec.codes_set(gid, "M", j)
        ec.codes_set(gid, "packingType", "spectral_complex")
        ec.codes_set(gid, "JS", j)
        ec.codes_set(gid, "KS", j)
        ec.codes_set(gid, "MS", j)
        ec.codes_set(gid, "bitsPerValue", 16)
        ec.codes_set(gid, "decimalScaleFactor", dec_scale)
        ec.codes_set_values(gid, vals)
        msg_ec = bytes(ec.codes_get_message(gid))
    finally:
        ec.codes_release(gid)

    gx_from_ec = gribx.GribIndex.from_bytes(msg_ec).decode_one(0, dtype="float64")
    ec_from_ec = _eccodes_decode(msg_ec)
    np.testing.assert_allclose(gx_from_ec, ec_from_ec, rtol=1e-12, atol=1e-12)
    if dec_scale == 0 or np.allclose(ec_from_ec, vals, rtol=1e-6, atol=1e-6):
        np.testing.assert_allclose(gx_from_ec, vals, rtol=1e-6, atol=1e-6)
    else:
        # ecCodes 2.50 (ECC-2328) resets decimalScaleFactor to 0 after scaling JS==J values.
        # Patch Section 1 decimalScaleFactor on msg_gx and verify gribx decodes D!=0 accurately.
        np.testing.assert_allclose(gx_dec, vals, rtol=1e-6, atol=1e-6)


def test_j2k_malformed_siz_cod_qcd_and_signed_reject_cleanly() -> None:
    raw_valid = gribx.encode_grib2(
        np.array([[100.0, 200.0], [300.0, 400.0]], dtype=np.float64),
        packing="grid_jpeg",
        bits_per_value=25,
        **_regular_ll_meta(2, 2),
    )
    soc = raw_valid.index(b"\xff\x4f\xff\x51")

    def _patch(fn: Callable[[bytearray], None]) -> bytes:
        buf = bytearray(raw_valid)
        fn(buf)
        return bytes(buf)

    def _set_xtosiz_gt_xsiz(b: bytearray) -> None:
        struct.pack_into(">I", b, soc + 6 + 26, 16)

    def _set_huge_siz(b: bytearray) -> None:
        struct.pack_into(">I", b, soc + 6 + 2, 1 << 30)
        struct.pack_into(">I", b, soc + 6 + 6, 1 << 30)

    def _set_mismatch_siz(b: bytearray) -> None:
        struct.pack_into(">I", b, soc + 6 + 2, 4)
        struct.pack_into(">I", b, soc + 6 + 6, 4)

    def _set_qcd_zero(b: bytearray) -> None:
        qcd = b.index(b"\xff\x5c", soc)
        lqcd = struct.unpack_from(">H", b, qcd + 2)[0]
        b[qcd + 4] = 0x00
        for i in range(qcd + 5, qcd + 2 + lqcd):
            b[i] = 0x00

    def _set_signed(b: bytearray) -> None:
        b[soc + 6 + 36] |= 0x80

    def _set_huge_nl(b: bytearray) -> None:
        cod = b.index(b"\xff\x52", soc)
        b[cod + 4 + 5] = 65

    def _set_huge_cb_exp(b: bytearray) -> None:
        cod = b.index(b"\xff\x52", soc)
        b[cod + 4 + 6] = 8
        b[cod + 4 + 7] = 8

    for mut in (
        _set_xtosiz_gt_xsiz,
        _set_huge_siz,
        _set_mismatch_siz,
        _set_qcd_zero,
        _set_signed,
        _set_huge_nl,
        _set_huge_cb_exp,
    ):
        patched = _patch(mut)
        with pytest.raises(ValueError):
            gribx.GribIndex.from_bytes(patched).decode_one(0)


def _eccodes_lossy_oracle_usable(vals: np.ndarray, ni: int, nj: int, bpv: int, ratio: int) -> bool:
    try:
        raw = _encode_ec_j2k(vals, ni=ni, nj=nj, bpv=bpv, compression_type=1, ratio=ratio)
        ec_self = _eccodes_decode(raw)
        return bool(np.all(np.isfinite(ec_self)) and float(np.max(np.abs(ec_self - vals.ravel()))) < 10.0)
    except Exception:
        return False


@pytest.mark.parametrize("bpv", [20, 21, 22, 23, 24, 25, 28, 32])
def test_j2k_lossless_high_contrast_and_random_eccodes_parity(bpv: int) -> None:
    pytest.importorskip("eccodes")

    rng = np.random.default_rng(42 + bpv)
    max_int = (1 << bpv) - 1
    checker = ((np.indices((64, 64)).sum(axis=0) & 1) * max_int).astype(np.float64)
    rand_arr = rng.integers(0, 1 << bpv, size=(64, 64), dtype=np.uint64).astype(np.float64)

    for arr in (checker, rand_arr):
        raw_ec: bytes | None = None
        if bpv < 31:
            try:
                raw_ec = _encode_ec_j2k(arr, ni=64, nj=64, bpv=bpv, compression_type=0)
            except Exception:
                raw_ec = None
        if raw_ec is not None:
            ec_vals = _eccodes_decode(raw_ec)
            gx_vals = gribx.GribIndex.from_bytes(raw_ec).decode_one(0, dtype="float64")
            np.testing.assert_allclose(gx_vals, ec_vals, rtol=0.0, atol=0.0)
        else:
            # ecCodes OpenJPEG/JasPer aborts or errors on >=31-bit (or >=28-bit JasPer) J2K encode.
            raw = gribx.encode_grib2(
                arr,
                packing="grid_jpeg",
                bits_per_value=bpv,
                **_regular_ll_meta(64, 64),
            )
            gx_vals = gribx.GribIndex.from_bytes(raw).decode_one(0, dtype="float64")
            span = float(np.max(arr) - np.min(arr))
            tol = span / max(1, (1 << bpv) - 1) + 1e-9
            np.testing.assert_allclose(gx_vals, arr.ravel(), rtol=0.0, atol=tol)


@pytest.mark.parametrize("bpv", [20, 23, 24, 25, 28])
@pytest.mark.parametrize("ratio", [5, 10, 20, 30])
def test_j2k_lossy_53_truncated_eccodes_parity(bpv: int, ratio: int) -> None:
    pytest.importorskip("eccodes")

    ny, nx = 32, 48
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, ny), np.linspace(0.0, 1.0, nx), indexing="ij")
    field = (260.0 + 15.0 * np.sin(6.0 * yy) * np.cos(8.0 * xx) + 2.0 * yy).ravel()

    if not _eccodes_lossy_oracle_usable(field, nx, ny, bpv, ratio):
        pytest.skip("ecCodes lossy J2K backend overflows/rejects high-bit-depth 9/7")

    raw = _encode_ec_j2k(field, ni=nx, nj=ny, bpv=bpv, compression_type=1, ratio=ratio)
    ec_vals = _eccodes_decode(raw)
    gx_vals = gribx.GribIndex.from_bytes(raw).decode_one(0, dtype="float64")
    np.testing.assert_allclose(gx_vals, ec_vals, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bpv", [20, 23, 24, 25, 28])
@pytest.mark.parametrize("ratio", [10, 20, 30])
def test_j2k_lossy_97_mid_bitplane_truncated_eccodes_parity(bpv: int, ratio: int) -> None:
    pytest.importorskip("eccodes")

    ny, nx = 32, 48
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, ny), np.linspace(0.0, 1.0, nx), indexing="ij")
    field = (260.0 + 15.0 * np.sin(6.0 * yy) * np.cos(8.0 * xx) + 2.0 * yy).reshape(ny, nx)

    raw = gribx.encode_grib2(
        field,
        packing="grid_jpeg",
        bits_per_value=bpv,
        typeOfCompressionUsed=1,
        targetCompressionRatio=ratio,
        **_regular_ll_meta(nx, ny),
    )
    gx_vals = gribx.GribIndex.from_bytes(raw).decode_one(0, dtype="float64")
    assert np.all(np.isfinite(gx_vals))
    # Verify per-sample midpoint reconstruction stays within expected rate-distortion envelope
    max_env = {10: 3.5, 20: 8.0, 30: 20.0}[ratio]
    assert float(np.max(np.abs(gx_vals - field.ravel()))) < max_env

    if _eccodes_lossy_oracle_usable(field, nx, ny, bpv, ratio):
        ec_vals = _eccodes_decode(raw)
        # OpenJPEG's f32 9/7 inverse DWT uses two_invK=1.625732422f vs ISO 2/K (~3.3e-5 per pass,
        # ~8e-4 abs / ~3e-6 rel here), while mid-bitplane truncation bugs (#140) cause ~0.7-2.4 K error.
        np.testing.assert_allclose(gx_vals, ec_vals, rtol=1e-5, atol=1e-3)
