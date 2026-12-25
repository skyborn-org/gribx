"""Parity and byte-read telemetry tests for GribJump second-order and JPEG2000 plans."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

import gribx


def _assert_ranges_bit_exact(
    actual: np.ndarray,
    full_flat: np.ndarray,
    ranges: list[tuple[int, int]],
) -> None:
    expected_parts = [full_flat[start : start + length] for start, length in ranges]
    expected = (
        np.concatenate(expected_parts) if expected_parts else np.empty(0, dtype=full_flat.dtype)
    )
    np.testing.assert_array_equal(actual, expected)


def _bbox_ranges_2d(nx: int, row_start: int, row_end: int, col_start: int, col_end: int) -> list[tuple[int, int]]:
    return [(r * nx + col_start, col_end - col_start) for r in range(row_start, row_end)]


def _extract_j2k_sec7_payload(msg: bytes) -> tuple[int, int, bytes]:
    """Return (sec7_offset, sec7_payload_offset, j2k_codestream) for a single-message GRIB2 buffer."""
    assert msg[:4] == b"GRIB"
    pos = 16
    end = len(msg) - 4
    while pos < end:
        sec_len = struct.unpack_from(">I", msg, pos)[0]
        sec_num = msg[pos + 4]
        if sec_num == 7:
            return pos, pos + 5, msg[pos + 5 : pos + sec_len]
        pos += sec_len
    raise AssertionError("Section 7 not found in GRIB2 message")


def _splice_j2k_sec7(base_msg: bytes, new_codestream: bytes) -> bytes:
    """Replace Section 7 payload of a GRIB2 message and update section/total lengths."""
    sec7_off, _, _ = _extract_j2k_sec7_payload(base_msg)
    new_sec7 = struct.pack(">IB", 5 + len(new_codestream), 7) + new_codestream
    rebuilt = bytearray(base_msg[:sec7_off]) + new_sec7 + b"7777"
    struct.pack_into(">Q", rebuilt, 8, len(rebuilt))
    return bytes(rebuilt)


def _build_multi_tile_j2k_grib2(
    nx: int,
    ny: int,
    tile_w: int,
    tile_h: int,
    bpv: int = 12,
    with_bitmap: bool = False,
) -> bytes:
    """Construct a valid multi-tile ISO 15444-1 codestream inside a GRIB2 5.40 message."""
    assert nx % tile_w == 0 and ny % tile_h == 0
    full_vals = np.zeros(nx * ny, dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            full_vals[y * nx + x] = float((x * 19 + y * 37) % ((1 << bpv) - 1))
    # Pin global min/max in every tile so all tile encodings share exact ref_val=0, scales=0.
    full_vals[0] = 0.0
    full_vals[1] = float((1 << bpv) - 1)

    grid = full_vals.reshape(ny, nx)
    tile_cs_list: list[bytes] = []
    for ty in range(0, ny, tile_h):
        for tx in range(0, nx, tile_w):
            sub = grid[ty : ty + tile_h, tx : tx + tile_w].copy().ravel()
            sub[0] = 0.0
            sub[-1] = float((1 << bpv) - 1)
            grid[ty : ty + tile_h, tx : tx + tile_w] = sub.reshape(tile_h, tile_w)
            t_msg = gribx.encode_grib2_message(
                sub,
                meta={"Ni": tile_w, "Nj": tile_h, "latitudeOfFirstGridPointInDegrees": 10.0, "latitudeOfLastGridPointInDegrees": -10.0, "longitudeOfFirstGridPointInDegrees": 0.0, "longitudeOfLastGridPointInDegrees": 20.0},
                packing="grid_jpeg",
                bits_per_value=bpv,
                decimal_scale_factor=0,
            )
            _, _, t_cs = _extract_j2k_sec7_payload(t_msg)
            tile_cs_list.append(t_cs)

    # Extract main header up to first SOT from tile 0 codestream and update SIZ dimensions.
    cs0 = tile_cs_list[0]
    first_sot = cs0.index(b"\xff\x90")
    main_hdr = bytearray(cs0[:first_sot])
    assert main_hdr[2:4] == b"\xff\x51"
    # SIZ layout after FF51 + Lsiz(2) + Rsiz(2): Xsiz(u32), Ysiz(u32), XOsiz(u32), YOsiz(u32), XTsiz(u32), YTsiz(u32)
    struct.pack_into(">II", main_hdr, 8, nx, ny)
    struct.pack_into(">II", main_hdr, 24, tile_w, tile_h)

    assembled = bytearray(main_hdr)
    for tidx, t_cs in enumerate(tile_cs_list):
        sot_idx = t_cs.index(b"\xff\x90")
        sod_idx = t_cs.index(b"\xff\x93", sot_idx)
        eoc_idx = len(t_cs) - 2
        assert t_cs[eoc_idx:] == b"\xff\xd9"
        tp_body = t_cs[sod_idx + 2 : eoc_idx]
        psot = 12 + 2 + len(tp_body)
        assembled += b"\xff\x90"
        assembled += struct.pack(">HHIBB", 10, tidx, psot, 0, 1)
        assembled += b"\xff\x93"
        assembled += tp_body
    assembled += b"\xff\xd9"

    base_vals = grid.ravel()
    if with_bitmap:
        base_vals = base_vals.copy()
        # Keep coded count identical by appending the multi-tile stream onto an explicit 1D strip?
        # Instead reuse the same number of points or omit NaNs here (bitmapped multi-tile tested via 1D strip).
        raise ValueError("Use _build_bitmapped_multi_tile_j2k_grib2 for bitmapped 2D multi-tile")

    base_msg = gribx.encode_grib2_message(
        base_vals,
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 50.0,
            "latitudeOfLastGridPointInDegrees": -50.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 350.0,
        },
        packing="grid_jpeg",
        bits_per_value=bpv,
        decimal_scale_factor=0,
    )
    return _splice_j2k_sec7(base_msg, bytes(assembled))


def _build_bitmapped_multi_tile_j2k_grib2(
    nx: int,
    ny: int,
    tile_w: int,
    bpv: int = 12,
) -> bytes:
    """Construct a bitmapped GRIB2 5.40 message backed by a 1D multi-tile J2K codestream."""
    n_pts = nx * ny
    rng = np.random.default_rng(42)
    vals = rng.integers(0, (1 << bpv), size=n_pts).astype(np.float64)
    vals[0] = 0.0
    vals[1] = float((1 << bpv) - 1)
    # Mask exactly one row of points so remaining coded points stay cleanly divisible by tile_w.
    assert ny > 2
    vals[nx : nx + nx] = np.nan
    n_coded = int(np.sum(~np.isnan(vals)))
    assert n_coded % tile_w == 0
    coded_vals = vals[~np.isnan(vals)]

    tile_cs_list: list[bytes] = []
    for off in range(0, n_coded, tile_w):
        chunk = coded_vals[off : off + tile_w].copy()
        chunk[0] = 0.0
        chunk[-1] = float((1 << bpv) - 1)
        coded_vals[off : off + tile_w] = chunk
        t_msg = gribx.encode_grib2_message(
            chunk,
            meta={
                "Ni": tile_w,
                "Nj": 1,
                "latitudeOfFirstGridPointInDegrees": 10.0,
                "latitudeOfLastGridPointInDegrees": 10.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 20.0,
            },
            packing="grid_jpeg",
            bits_per_value=bpv,
            decimal_scale_factor=0,
        )
        _, _, t_cs = _extract_j2k_sec7_payload(t_msg)
        tile_cs_list.append(t_cs)

    cs0 = tile_cs_list[0]
    first_sot = cs0.index(b"\xff\x90")
    main_hdr = bytearray(cs0[:first_sot])
    struct.pack_into(">II", main_hdr, 8, n_coded, 1)
    struct.pack_into(">II", main_hdr, 24, tile_w, 1)

    assembled = bytearray(main_hdr)
    for tidx, t_cs in enumerate(tile_cs_list):
        sot_idx = t_cs.index(b"\xff\x90")
        sod_idx = t_cs.index(b"\xff\x93", sot_idx)
        eoc_idx = len(t_cs) - 2
        tp_body = t_cs[sod_idx + 2 : eoc_idx]
        psot = 12 + 2 + len(tp_body)
        assembled += b"\xff\x90"
        assembled += struct.pack(">HHIBB", 10, tidx, psot, 0, 1)
        assembled += b"\xff\x93"
        assembled += tp_body
    assembled += b"\xff\xd9"

    vals[~np.isnan(vals)] = coded_vals
    base_msg = gribx.encode_grib2_message(
        vals,
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 50.0,
            "latitudeOfLastGridPointInDegrees": -50.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 350.0,
        },
        packing="grid_jpeg",
        bits_per_value=bpv,
        decimal_scale_factor=0,
    )
    return _splice_j2k_sec7(base_msg, bytes(assembled))


@pytest.mark.parametrize(
    ("packing", "spd_order", "boustro"),
    [
        ("grid_second_order_50001", 0, False),
        ("grid_second_order_50001", 1, False),
        ("grid_second_order_50001", 2, False),
        ("grid_second_order_50002", 0, False),
        ("grid_second_order_50002", 1, True),
        ("grid_second_order_50002", 2, True),
    ],
)
@pytest.mark.parametrize("with_bitmap", [False, True])
def test_grib2_second_order_partial_ranges_and_telemetry(
    tmp_path: Path,
    packing: str,
    spd_order: int,
    boustro: bool,
    with_bitmap: bool,
) -> None:
    nx, ny = 96, 48
    n_pts = nx * ny
    yy, xx = np.mgrid[0:ny, 0:nx]
    vals = (
        270.0
        + 25.0 * np.sin(xx / 11.0) * np.cos(yy / 9.0)
        + 4.0 * np.cos((xx + yy) / 7.0)
    ).astype(np.float64)
    if with_bitmap:
        vals = vals.copy()
        vals[3:8, 10:18] = np.nan
        vals[25, 0] = np.nan

    overrides: dict[str, int] = {"orderOfSpatialDifferencing": spd_order}
    if boustro:
        overrides["boustrophedonicOrdering"] = 1
    raw = gribx.encode_grib2_message(
        vals.ravel(),
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 45.0,
            "latitudeOfLastGridPointInDegrees": -45.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 356.25,
        },
        packing=packing,
        bits_per_value=14,
        decimal_scale_factor=2,
        key_overrides=overrides,
    )
    grib_path = tmp_path / f"{packing}_spd{spd_order}_{int(with_bitmap)}.grib2"
    grib_path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(grib_path))
    ranges = [
        (0, 0),
        (0, 7),
        (5 * nx + 12, 25),
        (24 * nx + 70, 50),
        (n_pts - 19, 19),
    ]

    for alt_scan in (False, True):
        full = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=alt_scan).ravel()

        got = idx.decode_ranges(
            0, ranges, dtype="float64", apply_alternative_row_scan=alt_scan
        )
        _assert_ranges_bit_exact(got, full, ranges)

        compact_vals, validity = idx.decode_ranges_compact(
            0, ranges, dtype="float64", apply_alternative_row_scan=alt_scan
        )
        expected_parts = [full[s : s + length] for s, length in ranges]
        expected = np.concatenate(expected_parts)
        if with_bitmap:
            assert validity is not None
            valid_bits = np.unpackbits(validity, bitorder="little")[: len(expected)]
            np.testing.assert_array_equal(valid_bits == 0, np.isnan(expected))
            np.testing.assert_array_equal(compact_vals, expected[~np.isnan(expected)])
        else:
            assert validity is None
            np.testing.assert_array_equal(compact_vals, expected)

        with_stats, stats = idx.decode_ranges_with_stats(
            0, ranges, dtype="float64", apply_alternative_row_scan=alt_scan
        )
        _assert_ranges_bit_exact(with_stats, full, ranges)
        expected_strategy = "bitmap_second_order_jump" if with_bitmap else "second_order_jump"
        assert stats.strategy == expected_strategy

        # Northern regional extract confirms significant byte reduction via ByteRangeSource
        north_bbox = _bbox_ranges_2d(nx, row_start=0, row_end=4, col_start=4, col_end=28)
        file_out, file_stats = gribx.jump_decode_file(
            str(grib_path),
            north_bbox,
            msg_index=0,
            dtype="float64",
            apply_alternative_row_scan=alt_scan,
        )
        _assert_ranges_bit_exact(file_out, full, north_bbox)
        assert file_stats.strategy == expected_strategy
        assert file_stats.bytes_read < 0.55 * file_stats.message_bytes
        assert file_stats.savings_ratio > 0.45


@pytest.mark.parametrize(
    "packing",
    [
        "grid_second_order_no_SPD",
        "grid_second_order_SPD1",
        "grid_second_order_SPD2",
        "grid_second_order_SPD3",
        "grid_second_order_boustrophedonic",
    ],
)
def test_grib1_second_order_partial_ranges_and_telemetry(
    tmp_path: Path,
    packing: str,
) -> None:
    nx, ny = 64, 32
    yy, xx = np.mgrid[0:ny, 0:nx]
    vals = (300.0 + 18.0 * np.sin(xx / 8.0) * np.cos(yy / 6.0)).astype(np.float64)

    raw = gribx.encode_grib1_message(
        vals.ravel(),
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "latitudeOfLastGridPointInDegrees": -30.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 354.375,
        },
        packing=packing,
        bits_per_value=12,
        decimal_scale_factor=1,
    )
    grib_path = tmp_path / f"{packing}.grib1"
    grib_path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(grib_path))
    full = idx.decode_one(0, dtype="float64").ravel()
    ranges = _bbox_ranges_2d(nx, row_start=1, row_end=5, col_start=4, col_end=24)

    got = idx.decode_ranges(0, ranges, dtype="float64")
    _assert_ranges_bit_exact(got, full, ranges)

    file_out, stats = gribx.jump_decode_file(str(grib_path), ranges, msg_index=0, dtype="float64")
    _assert_ranges_bit_exact(file_out, full, ranges)
    assert stats.strategy == "second_order_jump"
    assert stats.bytes_read < 0.60 * stats.message_bytes


def test_grib1_eccodes_second_order_variants_parity(tmp_path: Path) -> None:
    eccodes = pytest.importorskip("eccodes")
    nx, ny = 48, 32
    yy, xx = np.mgrid[0:ny, 0:nx]
    vals = (250.0 + 10.0 * np.sin(xx / 6.0) + 5.0 * np.cos(yy / 5.0)).astype(np.float64)
    base_raw = gribx.encode_grib1_message(
        vals.ravel(),
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "latitudeOfLastGridPointInDegrees": -30.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 352.5,
        },
        packing="grid_simple",
        bits_per_value=12,
        decimal_scale_factor=1,
    )
    for variant in (
        "grid_second_order",
        "grid_second_order_SPD3",
        "grid_second_order_boustrophedonic",
        "grid_second_order_constant_width",
        "grid_second_order_row_by_row",
    ):
        gid = eccodes.codes_new_from_message(base_raw)
        try:
            try:
                eccodes.codes_set(gid, "packingType", variant)
            except eccodes.FunctionNotImplementedError:
                continue
            variant_raw = eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)

        p = tmp_path / f"{variant}.grib1"
        p.write_bytes(variant_raw)
        idx = gribx.GribIndex.open(str(p))
        full = idx.decode_one(0, dtype="float64").ravel()
        ranges = _bbox_ranges_2d(nx, row_start=6, row_end=12, col_start=5, col_end=21)

        got = idx.decode_ranges(0, ranges, dtype="float64")
        _assert_ranges_bit_exact(got, full, ranges)
        file_out, stats = gribx.jump_decode_file(str(p), ranges, msg_index=0, dtype="float64")
        _assert_ranges_bit_exact(file_out, full, ranges)
        assert stats.strategy == "second_order_jump"


def test_j2k_single_tile_falls_back_gracefully(tmp_path: Path) -> None:
    nx, ny = 64, 32
    vals = np.linspace(240.0, 310.0, nx * ny, dtype=np.float64)
    raw = gribx.encode_grib2_message(
        vals,
        meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 20.0,
            "latitudeOfLastGridPointInDegrees": -20.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 30.0,
        },
        packing="grid_jpeg",
        bits_per_value=12,
        decimal_scale_factor=1,
    )
    p = tmp_path / "single_tile.grib2"
    p.write_bytes(raw)
    idx = gribx.GribIndex.open(str(p))
    full = idx.decode_one(0, dtype="float64").ravel()
    ranges = [(10, 35), (nx * 15 + 3, 21)]

    got, stats = idx.decode_ranges_with_stats(0, ranges, dtype="float64")
    _assert_ranges_bit_exact(got, full, ranges)
    assert stats.strategy == "full_fallback"

    file_out, file_stats = gribx.jump_decode_file(str(p), ranges, msg_index=0, dtype="float64")
    _assert_ranges_bit_exact(file_out, full, ranges)
    assert file_stats.strategy == "full_fallback"


def test_j2k_multi_tile_partial_ranges_and_telemetry(tmp_path: Path) -> None:
    nx, ny = 256, 128
    for bpv in (12, 24):
        raw = _build_multi_tile_j2k_grib2(nx, ny, tile_w=64, tile_h=64, bpv=bpv)
        p = tmp_path / f"multi_tile_b{bpv}.grib2"
        p.write_bytes(raw)

        idx = gribx.GribIndex.open(str(p))
        for alt_scan in (False, True):
            full = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=alt_scan).ravel()
            # Subset strictly inside one 64x64 tile (tile row=1, tile col=2 -> x=[132..170), y=[70..95))
            ranges = _bbox_ranges_2d(nx, row_start=70, row_end=95, col_start=132, col_end=170)

            got = idx.decode_ranges(
                0, ranges, dtype="float64", apply_alternative_row_scan=alt_scan
            )
            _assert_ranges_bit_exact(got, full, ranges)

            file_out, stats = gribx.jump_decode_file(
                str(p),
                ranges,
                msg_index=0,
                dtype="float64",
                apply_alternative_row_scan=alt_scan,
            )
            _assert_ranges_bit_exact(file_out, full, ranges)
            assert stats.strategy == "j2k_tile_jump"
            assert stats.bytes_read < 0.40 * stats.message_bytes
            assert stats.savings_ratio > 0.60

    # Bitmapped multi-tile 5.40 (ny=65 -> 64 valid rows * 256 = 16384 coded points = 16 tiles of 1024)
    bmp_raw = _build_bitmapped_multi_tile_j2k_grib2(nx=256, ny=65, tile_w=1024, bpv=16)
    p_bmp = tmp_path / "multi_tile_bitmap.grib2"
    p_bmp.write_bytes(bmp_raw)
    idx_bmp = gribx.GribIndex.open(str(p_bmp))
    full_bmp = idx_bmp.decode_one(0, dtype="float64").ravel()
    ranges_bmp = [(256, 256), (256 * 10 + 16, 48)]
    out_bmp, stats_bmp = gribx.jump_decode_file(
        str(p_bmp), ranges_bmp, msg_index=0, dtype="float64"
    )
    _assert_ranges_bit_exact(out_bmp, full_bmp, ranges_bmp)
    assert stats_bmp.strategy == "bitmap_j2k_tile_jump"
    assert stats_bmp.bytes_read < 0.45 * stats_bmp.message_bytes


def test_multi_submessage_and_edge_boundary_slices(tmp_path: Path) -> None:
    nx, ny = 128, 64
    n_pts = nx * ny
    vals = np.array(
        [math.sin(i * 0.05) * 40.0 + 275.0 for i in range(n_pts)],
        dtype=np.float64,
    )
    grid_meta = {
        "Ni": nx,
        "Nj": ny,
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": -45.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 357.1875,
    }
    m_so1 = gribx.encode_grib2_message(
        vals,
        meta=grid_meta,
        packing="grid_second_order_50001",
        bits_per_value=14,
        decimal_scale_factor=2,
    )
    m_so2 = gribx.encode_grib2_message(
        vals + 3.0,
        meta=grid_meta,
        packing="grid_second_order_50002",
        bits_per_value=14,
        decimal_scale_factor=2,
    )
    m_j2k = _build_multi_tile_j2k_grib2(nx, ny, tile_w=64, tile_h=32, bpv=12)
    bundle = gribx.bundle_grib2_messages([m_so1, m_so2, m_j2k])
    p = tmp_path / "mixed_bundle.grib2"
    p.write_bytes(bundle)

    idx = gribx.GribIndex.open(str(p))
    ranges = [(0, 1), (63, 4), (n_pts - 3, 3)]
    batch_out = idx.decode_ranges_batch([0, 1, 2], ranges, dtype="float64")
    assert batch_out.shape == (3, 8)
    for m_idx in range(3):
        full = idx.decode_one(m_idx, dtype="float64").ravel()
        _assert_ranges_bit_exact(batch_out[m_idx], full, ranges)
        file_out, _stats = gribx.jump_decode_file(str(p), ranges, msg_index=m_idx, dtype="float64")
        _assert_ranges_bit_exact(file_out, full, ranges)

    # Multi-submessage edge-boundary slices on GRIB1 file
    g1_a = gribx.encode_grib1_message(
        vals,
        meta=grid_meta,
        packing="grid_second_order_SPD1",
        bits_per_value=12,
        decimal_scale_factor=1,
    )
    g1_b = gribx.encode_grib1_message(
        vals + 1.5,
        meta=grid_meta,
        packing="grid_second_order_boustrophedonic",
        bits_per_value=12,
        decimal_scale_factor=1,
    )
    p1 = tmp_path / "mixed.grib1"
    p1.write_bytes(g1_a + g1_b)
    idx1 = gribx.GribIndex.open(str(p1))
    b1 = idx1.decode_ranges_batch([0, 1], ranges, dtype="float64")
    for m_idx in (0, 1):
        full1 = idx1.decode_one(m_idx, dtype="float64").ravel()
        _assert_ranges_bit_exact(b1[m_idx], full1, ranges)
