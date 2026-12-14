"""Regression and oracle-parity tests for GRIB1/GRIB2 decoder hardening, wide complex arithmetic,
JumpInfo validation/parity, scanning mode combinations, and J2K PCRD budget enforcement.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True


def _make_grib1_msg(sec4: bytes, ni: int = 4, nj: int = 2, sec3: bytes | None = None) -> bytes:
    sec1 = bytearray(28)
    sec1[0:3] = (28).to_bytes(3, "big")
    sec1[3] = 2
    sec1[4] = 98
    sec1[5] = 1
    sec1[6] = 255
    sec1[7] = 0x80 | (0x40 if sec3 is not None else 0x00)
    sec1[8] = 130
    sec1[9] = 100
    sec1[10:12] = (500).to_bytes(2, "big")
    sec1[12] = 24
    sec1[13] = 1
    sec1[14] = 1
    sec1[17] = 1
    sec1[24] = 21

    sec2 = bytearray(32)
    sec2[0:3] = (32).to_bytes(3, "big")
    sec2[4] = 255
    sec2[5] = 0
    struct.pack_into(">HH", sec2, 6, ni, nj)
    sec2[16] = 0x80
    sec2[17:20] = (1000).to_bytes(3, "big")
    sec2[20:23] = (3000).to_bytes(3, "big")
    struct.pack_into(">HH", sec2, 23, 1000, 1000)

    body = bytes(sec1) + bytes(sec2) + (sec3 or b"") + sec4
    total = 8 + len(body) + 4
    sec0 = b"GRIB" + total.to_bytes(3, "big") + bytes([1])
    return sec0 + body + b"7777"


def _make_grib2_msg(
    *,
    ni: int,
    nj: int,
    s5: bytes,
    s7_payload: bytes,
    s6: bytes | None = None,
    scan_mode: int = 0,
    n_points: int | None = None,
) -> bytes:
    pts = ni * nj if n_points is None else n_points
    s1 = bytearray(21)
    struct.pack_into(">IB", s1, 0, 21, 1)
    s1[5:7] = (98).to_bytes(2, "big")
    s1[9] = 2
    struct.pack_into(">HBBBBBB", s1, 12, 2024, 1, 1, 0, 0, 0, 0)

    s3 = bytearray(72)
    struct.pack_into(">IBB", s3, 0, 72, 3, 0)
    struct.pack_into(">IBH", s3, 6, pts, 0, 0)
    struct.pack_into(">II", s3, 30, ni, nj)
    s3[71] = scan_mode

    s4 = bytearray(34)
    struct.pack_into(">IBHH", s4, 0, 34, 4, 0, 0)

    sec6 = struct.pack(">IBB", 6, 6, 255) if s6 is None else s6
    s7 = struct.pack(">IB", 5 + len(s7_payload), 7) + s7_payload
    body = bytes(s1) + bytes(s3) + bytes(s4) + s5 + sec6 + s7
    total = 16 + len(body) + 4
    s0 = b"GRIB" + b"\x00\x00\x00\x02" + struct.pack(">Q", total)
    return s0 + body + b"7777"


def _compact_to_dense(
    vals: np.ndarray, validity: np.ndarray | None, n_total: int
) -> np.ndarray:
    if validity is None:
        return vals.astype(np.float64)
    bits = np.unpackbits(validity, bitorder="little")[:n_total].astype(bool)
    out = np.full(n_total, np.nan, dtype=np.float64)
    out[bits] = vals.astype(np.float64)
    return out


def _arrow_to_dense(
    arr: gribx.GribArrowArray, n_total: int
) -> tuple[np.ndarray, np.ndarray | None] | None:
    try:
        import pyarrow as pa  # type: ignore[import-untyped]
    except ImportError:
        return None
    pa_arr = pa.array(arr)
    out = np.array(
        [np.nan if v is None else float(v) for v in pa_arr.to_pylist()],
        dtype=np.float64,
    )
    assert len(out) == n_total
    valid_mask = np.array([v is not None for v in pa_arr.to_pylist()], dtype=bool)
    return out, valid_mask


def _find_grib2_sec_offset(msg: bytes, target_sec: int) -> int:
    off = 16
    while off + 5 <= len(msg):
        slen = struct.unpack_from(">I", msg, off)[0]
        if msg[off + 4] == target_sec:
            return off
        off += slen
    raise ValueError(f"Section {target_sec} not found")


def _regular_ll_meta(ni: int, nj: int, step: float = 1.0) -> dict[str, object]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 0.0,
        "latitudeOfLastGridPointInDegrees": float(nj - 1) * step,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": float(ni - 1) * step,
        "iDirectionIncrementInDegrees": step,
        "jDirectionIncrementInDegrees": step,
        "iScansNegatively": 0,
        "jScansPositively": 1,
        "jPointsAreConsecutive": 0,
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }


def _decode_sliced_with_jump_info(
    msg: bytes,
    ranges: list[tuple[int, int]],
    ji: gribx.JumpInfo,
    dtype: str = "float64",
) -> np.ndarray:
    sec7_off = _find_grib2_sec_offset(msg, 7)
    prefix = msg[: sec7_off + 5]
    plan = gribx.plan_prefix_byte_ranges(prefix, ranges, jump_info=ji)
    assert plan is not None
    slices = [
        (br, msg[br["msg_rel_offset"] : br["msg_rel_offset"] + br["byte_len"]])
        for br in plan
    ]
    return gribx.decode_sliced_payload(prefix, slices, ranges, dtype=dtype, jump_info=ji)


def test_grib1_second_order_rejects_malformed_secondary_bitmap_and_overflow() -> None:
    for sec_bmp_byte in (0x00, 0xFF):
        s4 = bytearray(24)
        s4[0:3] = len(s4).to_bytes(3, "big")
        s4[3] = 0x50
        s4[10] = 8
        struct.pack_into(">H", s4, 11, 21)
        s4[13] = 0x30
        struct.pack_into(">H", s4, 14, 23)
        struct.pack_into(">H", s4, 16, 1)
        struct.pack_into(">H", s4, 18, 8)
        s4[22] = sec_bmp_byte
        msg = _make_grib1_msg(bytes(s4))
        with pytest.raises(ValueError):
            gribx.GribIndex.from_bytes(msg).decode_one(0)

    for len0, len1 in ((10, (1 << 64) - 10), (1 << 50, 0)):
        s4 = bytearray(26 + 16)
        s4[0:3] = len(s4).to_bytes(3, "big")
        s4[3] = 0x50
        s4[10] = 0
        struct.pack_into(">H", s4, 11, 26)
        s4[13] = 0x08
        struct.pack_into(">H", s4, 14, 26)
        struct.pack_into(">H", s4, 16, 2)
        struct.pack_into(">H", s4, 18, 8)
        s4[22] = 64
        struct.pack_into(">QQ", s4, 25, len0, len1)
        msg = _make_grib1_msg(bytes(s4))
        with pytest.raises(ValueError, match="overflow|exceeds|mismatches"):
            gribx.GribIndex.from_bytes(msg).decode_one(0)


def test_grib2_complex_group_length_wraparound_rejected_across_all_paths() -> None:
    for bpv, drt in ((0, 2), (40, 2), (0, 3)):
        s5_len = 49 if drt == 3 else 47
        s5 = bytearray(s5_len)
        struct.pack_into(">IBIH", s5, 0, s5_len, 5, 16, drt)
        struct.pack_into(">fhhB", s5, 11, 0.0, 0, 0, bpv)
        struct.pack_into(">I", s5, 31, 3)
        struct.pack_into(">I", s5, 42, 0)
        s5[41] = 1
        s5[46] = 64
        if drt == 3:
            s5[47] = 1
            s5[48] = 1

        spd_bits = 16 if drt == 3 else 0
        ref_bytes = (3 * bpv + spd_bits + 7) // 8
        payload = bytearray(ref_bytes + 24)
        if drt == 3:
            payload[0] = 5
            payload[1] = 1
        struct.pack_into(">QQQ", payload, ref_bytes, 10, (1 << 64) - 10, 0)

        msg = _make_grib2_msg(ni=4, nj=4, s5=bytes(s5), s7_payload=bytes(payload))
        idx = gribx.GribIndex.from_bytes(msg)
        with pytest.raises(ValueError):
            idx.decode_one(0)
        with pytest.raises(ValueError):
            idx.decode_ranges(0, [(0, 12)])
        with pytest.raises(ValueError):
            idx.decode_one_compact(0)
        with pytest.raises(ValueError):
            idx.jump_info(0)


@pytest.mark.parametrize("ni,nj", [(4, 3), (1, 4)])
@pytest.mark.parametrize("scan_mode", [0x10, 0x30, 0x70])
def test_alternative_row_scan_with_j_consecutive_and_bitmap(ni: int, nj: int, scan_mode: int) -> None:
    n = ni * nj
    raw_vals = np.arange(n, dtype=np.float64) + 10.0
    if n >= 6:
        raw_vals[4] = np.nan
        raw_vals[5] = np.nan

    base = bytearray(
        gribx.encode_grib2(
            raw_vals,
            **_regular_ll_meta(ni=ni, nj=nj, step=1.0),
            packing="grid_simple",
            bits_per_value=16,
        )
    )
    off = 16
    while off < len(base) - 4:
        slen = struct.unpack_from(">I", base, off)[0]
        if base[off + 4] == 3:
            base[off + 71] = scan_mode
            break
        off += slen

    idx = gribx.GribIndex.from_bytes(bytes(base))
    dense = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True)
    rng_all = idx.decode_ranges(0, [(0, n)], dtype="float64", apply_alternative_row_scan=True)
    rng_split = idx.decode_ranges(
        0,
        [(0, n // 2), (n // 2, n - n // 2)],
        dtype="float64",
        apply_alternative_row_scan=True,
    )
    c_vals, c_bmp = idx.decode_one_compact(0, dtype="float64", apply_alternative_row_scan=True)
    compact_dense = _compact_to_dense(c_vals, c_bmp, n)
    rc_vals, rc_bmp = idx.decode_ranges_compact(
        0, [(0, n)], dtype="float64", apply_alternative_row_scan=True
    )
    rc_dense = _compact_to_dense(rc_vals, rc_bmp, n)
    arrow_res = _arrow_to_dense(
        idx.decode_arrow(0, dtype="float64", apply_alternative_row_scan=True), n
    )

    # Verify expected physical strip reversal along j when jPointsAreConsecutive (0x20) is set
    expected = raw_vals.copy()
    j_consec = (scan_mode & 0x20) != 0
    rows, cols = (ni, nj) if j_consec else (nj, ni)
    if cols > 1:
        for r in range(1, rows, 2):
            s = r * cols
            expected[s : s + cols] = expected[s : s + cols][::-1]

    np.testing.assert_array_equal(dense, expected)
    np.testing.assert_array_equal(rng_all, expected)
    np.testing.assert_array_equal(rng_split, expected)
    np.testing.assert_array_equal(compact_dense, expected)
    np.testing.assert_array_equal(rc_dense, expected)
    if arrow_res is not None:
        np.testing.assert_array_equal(arrow_res[0], expected)


@pytest.mark.parametrize("scan_mode", [0x10, 0x30, 0x50, 0x70])
def test_alternative_row_scan_j_consecutive_eccodes_parity(scan_mode: int) -> None:
    eccodes = pytest.importorskip("eccodes")
    ni, nj = 4, 3
    n = ni * nj
    logical_vals = np.arange(n, dtype=np.float64) + 1.0
    logical_vals[4] = np.nan

    j_consec = (scan_mode & 0x20) != 0
    j_pos = 1 if (scan_mode & 0x40) else 0
    rows, cols = (ni, nj) if j_consec else (nj, ni)

    # Physical storage for alternativeRowScanning=1 snakes every odd strip of length `cols`
    phys_vals = logical_vals.copy()
    if cols > 1:
        for r in range(1, rows, 2):
            s = r * cols
            phys_vals[s : s + cols] = phys_vals[s : s + cols][::-1]

    meta = _regular_ll_meta(ni=ni, nj=nj, step=1.0)
    meta["jScansPositively"] = j_pos
    meta["latitudeOfFirstGridPointInDegrees"] = 0.0 if j_pos else float(nj - 1)
    meta["latitudeOfLastGridPointInDegrees"] = float(nj - 1) if j_pos else 0.0

    # Ground-truth (lat, lon) -> value map from ecCodes for the un-snaked scan mode (scan_mode & ~0x10)
    ref_base = bytearray(
        gribx.encode_grib2(
            logical_vals,
            **meta,
            packing="grid_simple",
            bits_per_value=8,
        )
    )
    off = 16
    while off < len(ref_base) - 4:
        slen = struct.unpack_from(">I", ref_base, off)[0]
        if ref_base[off + 4] == 3:
            ref_base[off + 71] = scan_mode & ~0x10
            break
        off += slen

    h = eccodes.codes_new_from_message(bytes(ref_base))
    try:
        ec_missing = float(eccodes.codes_get(h, "missingValue"))
        ec_data = eccodes.codes_grib_get_data(h)
        ec_map = {
            (round(float(d["lat"]), 6), round(float(d["lon"]), 6)): (
                np.nan if float(d["value"]) == ec_missing else float(d["value"])
            )
            for d in ec_data
        }
    finally:
        eccodes.codes_release(h)

    snaked_base = bytearray(
        gribx.encode_grib2(
            phys_vals,
            **meta,
            packing="grid_simple",
            bits_per_value=8,
        )
    )
    off = 16
    while off < len(snaked_base) - 4:
        slen = struct.unpack_from(">I", snaked_base, off)[0]
        if snaked_base[off + 4] == 3:
            snaked_base[off + 71] = scan_mode
            break
        off += slen
    raw = bytes(snaked_base)

    idx = gribx.GribIndex.from_bytes(raw)
    gx_vals = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True)
    gx_rng = idx.decode_ranges(0, [(0, n)], dtype="float64", apply_alternative_row_scan=True)
    np.testing.assert_array_equal(gx_rng, gx_vals)
    coords = idx.grid_coordinates(0)
    lats_1d = np.asarray(coords["latitudes"], dtype=np.float64)
    lons_1d = np.asarray(coords["longitudes"], dtype=np.float64)
    if j_consec:
        lon_grid, lat_grid = np.meshgrid(lons_1d, lats_1d, indexing="ij")
    else:
        lat_grid, lon_grid = np.meshgrid(lats_1d, lons_1d, indexing="ij")
    gx_map = {
        (round(float(lat), 6), round(float(lon), 6)): float(v)
        for lat, lon, v in zip(lat_grid.ravel(), lon_grid.ravel(), gx_vals, strict=True)
    }
    assert set(gx_map.keys()) == set(ec_map.keys())
    for k, ev in ec_map.items():
        gv = gx_map[k]
        if np.isnan(ev):
            assert np.isnan(gv)
        else:
            assert gv == ev


@pytest.mark.parametrize(
    "bpv,gw,gref,delta,mgmt,order_spd",
    [
        (40, 40, (1 << 38) + 3, (1 << 37) + 9, 0, 0),
        (63, 63, 1 << 62, 1 << 62, 0, 0),  # gref + delta == 2^63 (would flip sign in i64)
        (63, 63, 1 << 62, (1 << 62) - 1, 1, 0),  # gref + delta == i64::MAX (false NaN in i64)
        (64, 0, (1 << 63) + 5, 0, 0, 0),  # bpv=64 gref >= 2^63
        (64, 64, 10, (1 << 64) - 1, 1, 0),  # embedded primary missing at gw=64
        (64, 64, 10, (1 << 64) - 2, 2, 0),  # embedded secondary missing at gw=64
        (63, 63, 1 << 62, 7, 0, 1),  # wide 5.3 order_spd=1
        (64, 64, (1 << 63) + 1, 3, 1, 2),  # wide 5.3 order_spd=2
    ],
)
def test_grib2_wide_complex_cross_path_parity(
    bpv: int,
    gw: int,
    gref: int,
    delta: int,
    mgmt: int,
    order_spd: int,
) -> None:
    drt = 3 if order_spd > 0 else 2
    s5_len = 49 if drt == 3 else 47
    s5 = bytearray(s5_len)
    n_pts = 3 if order_spd == 2 else 2
    struct.pack_into(">IBIH", s5, 0, s5_len, 5, n_pts, drt)
    struct.pack_into(">fhhB", s5, 11, 0.0, 0, 0, bpv)
    s5[22] = mgmt
    struct.pack_into(">I", s5, 31, 1)
    s5[35] = gw
    s5[36] = 0
    struct.pack_into(">I", s5, 37, n_pts)
    s5[41] = 1
    struct.pack_into(">I", s5, 42, n_pts)
    s5[46] = 0
    octets_extra = 8 if order_spd > 0 else 0
    if drt == 3:
        s5[47] = order_spd
        s5[48] = octets_extra

    bit_buf = 0
    bit_len = 0

    def push_bits(val: int, width: int) -> None:
        nonlocal bit_buf, bit_len
        if width > 0:
            bit_buf = (bit_buf << width) | (val & ((1 << width) - 1))
            bit_len += width

    if order_spd >= 1:
        push_bits((1 << 63) + 100, octets_extra * 8)
    if order_spd >= 2:
        push_bits((1 << 63) + 110, octets_extra * 8)
    if order_spd > 0:
        push_bits(5, octets_extra * 8)  # positive bias = 5

    push_bits(gref, bpv)
    while bit_len % 8 != 0:
        push_bits(0, 1)
    for _ in range(n_pts):
        push_bits(delta, gw)
    while bit_len % 8 != 0:
        push_bits(0, 1)
    payload = bit_buf.to_bytes(bit_len // 8, "big") if bit_len > 0 else b""

    msg = _make_grib2_msg(ni=n_pts, nj=1, s5=bytes(s5), s7_payload=payload)
    idx = gribx.GribIndex.from_bytes(msg)

    full = idx.decode_one(0, dtype="float64")
    rng = idx.decode_ranges(0, [(0, n_pts)], dtype="float64")
    c_vals, c_bmp = idx.decode_one_compact(0, dtype="float64")
    c_dense = _compact_to_dense(c_vals, c_bmp, n_pts)
    rc_vals, rc_bmp = idx.decode_ranges_compact(0, [(0, n_pts)], dtype="float64")
    rc_dense = _compact_to_dense(rc_vals, rc_bmp, n_pts)

    ji = idx.jump_info(0)
    assert ji is not None
    ji_rt = gribx.JumpInfo.from_json(ji.to_json())
    sliced = _decode_sliced_with_jump_info(msg, [(0, n_pts)], ji_rt, dtype="float64")

    np.testing.assert_array_equal(rng, full)
    np.testing.assert_array_equal(c_dense, full)
    np.testing.assert_array_equal(rc_dense, full)
    np.testing.assert_array_equal(sliced, full)


def test_grib1_matrix_eccodes_and_primary_bitmap_parity() -> None:
    eccodes = pytest.importorskip("eccodes")

    # 1) Dense NR=2, NC=3 (2x2 -> 24 values) and ecCodes bitmapPresent=1
    for with_bmp in (False, True):
        h = eccodes.codes_grib_new_from_samples("GRIB1")
        try:
            eccodes.codes_set(h, "Ni", 2)
            eccodes.codes_set(h, "Nj", 2)
            eccodes.codes_set(h, "packingType", "grid_simple_matrix")
            eccodes.codes_set(h, "NR", 2)
            eccodes.codes_set(h, "NC", 3)
            eccodes.codes_set(h, "bitsPerValue", 12)
            if with_bmp:
                eccodes.codes_set(h, "bitmapPresent", 1)
            m = eccodes.codes_get(h, "missingValue")
            vals = np.arange(24.0, dtype=np.float64)
            if with_bmp:
                vals[5] = m
                vals[17] = m
            eccodes.codes_set_values(h, vals)
            raw = bytes(eccodes.codes_get_message(h))
        finally:
            eccodes.codes_release(h)

        h2 = eccodes.codes_new_from_message(raw)
        try:
            ec_vals = eccodes.codes_get_values(h2).astype(np.float64)
            if with_bmp:
                ec_vals[ec_vals == m] = np.nan
        finally:
            eccodes.codes_release(h2)

        idx = gribx.GribIndex.from_bytes(raw)
        dense = idx.decode_one(0, dtype="float64")
        batch = idx.decode_batch([0], dtype="float64")[0]
        rng = idx.decode_ranges(0, [(0, 24)], dtype="float64")
        c_vals, c_bmp = idx.decode_one_compact(0, dtype="float64")
        c_dense = _compact_to_dense(c_vals, c_bmp, 24)
        a_res = _arrow_to_dense(idx.decode_arrow(0, dtype="float64"), 24)

        np.testing.assert_array_equal(dense, ec_vals)
        np.testing.assert_array_equal(batch, ec_vals)
        np.testing.assert_array_equal(rng, ec_vals)
        np.testing.assert_array_equal(c_dense, ec_vals)
        if a_res is not None:
            np.testing.assert_array_equal(a_res[0], ec_vals)

    # 2) Primary grid-point bitmap (4 bits -> 1 bit per Ni*Nj grid point expanded to 6 cells each)
    sec3 = bytes.fromhex("0000080c0000a000")  # 4-bit primary bitmap: [1, 0, 1, 0]
    sec4 = bytearray(24 + 12)
    sec4[0:3] = len(sec4).to_bytes(3, "big")
    sec4[3] = 0x10
    sec4[10] = 8
    struct.pack_into(">HH", sec4, 14, 2, 3)
    for i in range(12):
        sec4[24 + i] = i + 1
    raw_pri = _make_grib1_msg(bytes(sec4), ni=2, nj=2, sec3=sec3)
    idx_pri = gribx.GribIndex.from_bytes(raw_pri)
    expected_pri = np.array(
        [1, 2, 3, 4, 5, 6] + [np.nan] * 6 + [7, 8, 9, 10, 11, 12] + [np.nan] * 6,
        dtype=np.float64,
    )
    np.testing.assert_array_equal(idx_pri.decode_one(0, dtype="float64"), expected_pri)
    cv_p, cb_p = idx_pri.decode_one_compact(0, dtype="float64")
    np.testing.assert_array_equal(_compact_to_dense(cv_p, cb_p, 24), expected_pri)
    ap_res = _arrow_to_dense(idx_pri.decode_arrow(0, dtype="float64"), 24)
    if ap_res is not None:
        np.testing.assert_array_equal(ap_res[0], expected_pri)


def test_grib2_second_order_bpv0_ngroups0_boustro_parity_and_oom_guard() -> None:
    eccodes = pytest.importorskip("eccodes")

    def make_msg(drt: int, boustro: int, patch: str) -> bytes:
        h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(h, "Ni", 6)
            eccodes.codes_set(h, "Nj", 4)
            eccodes.codes_set(h, "bitsPerValue", 8)
            eccodes.codes_set(h, "missingValue", 9999.0)
            vals = np.arange(1.0, 25.0, dtype=np.float64)
            vals[6] = 9999.0
            vals[7] = 9999.0
            eccodes.codes_set(h, "bitmapPresent", 1)
            eccodes.codes_set_values(h, vals)
            eccodes.codes_set(h, "dataRepresentationTemplateNumber", drt)
            if drt == 50002:
                eccodes.codes_set(h, "boustrophedonicOrdering", boustro)
            eccodes.codes_set_values(h, vals)
            raw = bytearray(eccodes.codes_get_message(h))
        finally:
            eccodes.codes_release(h)

        off = 16
        while off < len(raw) - 4:
            slen = struct.unpack_from(">I", raw, off)[0]
            if raw[off + 4] == 5:
                if patch == "bpv0":
                    raw[off + 19] = 0
                elif patch == "ngroups0":
                    struct.pack_into(">I", raw, off + 21, 0)
                break
            off += slen
        return bytes(raw)

    for drt, boustro in ((50001, 0), (50002, 0), (50002, 1)):
        for patch in ("bpv0", "ngroups0"):
            raw = make_msg(drt, boustro, patch)
            if patch == "bpv0" and drt == 50002:
                h2 = eccodes.codes_new_from_message(raw)
                try:
                    expected = eccodes.codes_get_values(h2).astype(np.float64)
                    expected[expected == 9999.0] = np.nan
                finally:
                    eccodes.codes_release(h2)
            elif patch == "bpv0":
                expected = np.arange(1.0, 25.0, dtype=np.float64)
                expected[6] = np.nan
                expected[7] = np.nan
            else:
                off = 16
                ref_val = 1.0
                while off < len(raw) - 4:
                    slen = struct.unpack_from(">I", raw, off)[0]
                    if raw[off + 4] == 5:
                        ref_val = float(struct.unpack_from(">f", raw, off + 11)[0])
                        break
                    off += slen
                expected = np.full(24, ref_val, dtype=np.float64)
                expected[6] = np.nan
                expected[7] = np.nan

            idx = gribx.GribIndex.from_bytes(raw)
            dense = idx.decode_one(0, dtype="float64")
            c_vals, c_bmp = idx.decode_one_compact(0, dtype="float64")
            c_dense = _compact_to_dense(c_vals, c_bmp, 24)
            a_res = _arrow_to_dense(idx.decode_arrow(0, dtype="float64"), 24)

            np.testing.assert_array_equal(dense, expected)
            np.testing.assert_array_equal(c_dense, expected)
            if a_res is not None:
                a_dense, a_valid = a_res
                np.testing.assert_array_equal(a_dense, expected)
                if a_valid is not None:
                    np.testing.assert_array_equal(a_valid, ~np.isnan(expected))

    # Negative OOM test: group_length = 1 << 50 in 5.50001 must return ValueError without abort
    s5 = bytearray(32)
    struct.pack_into(">IBIH", s5, 0, 32, 5, 24, 50001)
    struct.pack_into(">fhhBB", s5, 11, 0.0, 0, 0, 8, 0)
    struct.pack_into(">II", s5, 21, 1, 24)
    s5[29] = 0
    s5[30] = 64
    s5[31] = 0
    payload = (1 << 50).to_bytes(8, "big")
    bad_msg = _make_grib2_msg(ni=6, nj=4, s5=bytes(s5), s7_payload=payload)
    with pytest.raises(ValueError):
        gribx.GribIndex.from_bytes(bad_msg).decode_one(0)


def test_jump_info_validation_and_edge_cases(tmp_path: Path) -> None:
    # 1) Case A: Truncated 5.2 payload -> ValueError (no panic)
    s5_52 = bytearray(47)
    struct.pack_into(">IBIH", s5_52, 0, 47, 5, 4, 2)
    struct.pack_into(">fhhB", s5_52, 11, 0.0, 0, 0, 8)
    struct.pack_into(">I", s5_52, 31, 1)
    s5_52[35] = 8
    struct.pack_into(">I", s5_52, 37, 4)
    s5_52[41] = 1
    struct.pack_into(">I", s5_52, 42, 4)
    msg_trunc = _make_grib2_msg(ni=2, nj=2, s5=bytes(s5_52), s7_payload=b"\x00")
    idx_t = gribx.GribIndex.from_bytes(msg_trunc)
    ji_t = idx_t.jump_info(0)
    assert ji_t is not None
    with pytest.raises(ValueError):
        _decode_sliced_with_jump_info(msg_trunc, [(0, 4)], ji_t, dtype="float64")

    # 2) Case B: Malformed JumpInfo JSON -> ValueError
    bad_ji = json.loads(ji_t.to_json())
    bad_ji["ngroups"] = 2
    bad_ji["group_starts"] = [0]
    with pytest.raises(ValueError):
        gribx.JumpInfo.from_json(json.dumps(bad_ji))

    # 3) Non-finite ref_val JSON round-trip + 5.3 trailing SPD parity
    s5_53 = bytearray(49)
    struct.pack_into(">IBIH", s5_53, 0, 49, 5, 5, 3)
    struct.pack_into(">IhhB", s5_53, 11, 0x7FC00000, 0, 0, 8)
    struct.pack_into(">I", s5_53, 31, 1)
    struct.pack_into(">I", s5_53, 37, 2)
    s5_53[41] = 1
    struct.pack_into(">I", s5_53, 42, 2)
    s5_53[47] = 1
    s5_53[48] = 1
    msg_nan = _make_grib2_msg(ni=5, nj=1, s5=bytes(s5_53), s7_payload=bytes([10, 5, 4]))
    ji_nan = gribx.GribIndex.from_bytes(msg_nan).jump_info(0)
    assert ji_nan is not None
    ji_nan_rt = gribx.JumpInfo.from_json(ji_nan.to_json())
    assert "NaN" in ji_nan_rt.to_json()

    struct.pack_into(">I", s5_53, 11, 0)
    msg_trail = _make_grib2_msg(ni=5, nj=1, s5=bytes(s5_53), s7_payload=bytes([10, 5, 4]))
    idx_tr = gribx.GribIndex.from_bytes(msg_trail)
    full_tr = idx_tr.decode_one(0, dtype="float64")
    rng_tr = idx_tr.decode_ranges(0, [(0, 5)], dtype="float64")
    ji_tr = idx_tr.jump_info(0)
    assert ji_tr is not None
    sliced_tr = _decode_sliced_with_jump_info(msg_trail, [(0, 5)], ji_tr, dtype="float64")
    np.testing.assert_array_equal(full_tr, [10.0, 19.0, 24.0, 29.0, 34.0])
    np.testing.assert_array_equal(rng_tr, full_tr)
    np.testing.assert_array_equal(sliced_tr, full_tr)

    # 4) Predefined external bitmap (bitMapIndicator = 1) rejected in jump_decode_file
    s5_0 = bytearray(21)
    struct.pack_into(">IBIH", s5_0, 0, 21, 5, 4, 0)
    struct.pack_into(">fhhB", s5_0, 11, 0.0, 0, 0, 8)
    msg_predef = _make_grib2_msg(
        ni=2,
        nj=2,
        s5=bytes(s5_0),
        s6=struct.pack(">IBB", 6, 6, 1),
        s7_payload=bytes([1, 2, 3, 4]),
    )
    idx_p = gribx.GribIndex.from_bytes(msg_predef)
    with pytest.raises((ValueError, gribx.UnsupportedPackingError), match="unsupported"):
        idx_p.decode_one(0)
    predef_path = tmp_path / "predef_bitmap.grib2"
    predef_path.write_bytes(msg_predef)
    with pytest.raises((ValueError, gribx.UnsupportedPackingError), match="unsupported"):
        gribx.jump_decode_file(str(predef_path), [(0, 4)], dtype="float64")


def test_j2k_lossy_pcrd_budget_and_monotonic_sizes() -> None:
    rng = np.random.default_rng(7)
    for ny, nx in ((128, 128), (256, 256)):
        cb = (np.indices((ny, nx)).sum(axis=0) & 1) * 30000.0
        field = (cb + rng.uniform(0, 5000, size=(ny, nx))).ravel()
        raw_bytes = ny * nx * 2
        prev_len = sys.maxsize
        for ratio in (10, 20, 30, 40, 50, 80, 120):
            msg = gribx.encode_grib2(
                field,
                **_regular_ll_meta(ni=nx, nj=ny, step=0.1),
                packing="grid_jpeg",
                bits_per_value=16,
                fallback="none",
                typeOfCompressionUsed=1,
                targetCompressionRatio=ratio,
            )
            # Extract Section 7 JPEG2000 codestream payload length
            off = 16
            j2k_len = 0
            while off < len(msg) - 4:
                slen = struct.unpack_from(">I", msg, off)[0]
                if msg[off + 4] == 7:
                    j2k_len = slen - 5
                    break
                off += slen
            target = max(raw_bytes // ratio, 64)
            assert j2k_len <= target, f"{ny}x{nx} ratio={ratio}: {j2k_len} > {target}"
            assert len(msg) <= prev_len, f"{ny}x{nx} ratio={ratio}: {len(msg)} > {prev_len}"
            prev_len = len(msg)
