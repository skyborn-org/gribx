"""Regression and ecCodes-oracle tests for Issues #238, #241, and #243."""

from __future__ import annotations

import inspect
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True

eccodes = pytest.importorskip("eccodes")


def _extract_grib2_sections(raw: bytes) -> dict[int, bytes]:
    secs: dict[int, bytes] = {}
    pos = 16
    end = len(raw) - 4
    while pos < end:
        slen = struct.unpack(">I", raw[pos : pos + 4])[0]
        snum = raw[pos + 4]
        secs[snum] = raw[pos : pos + slen]
        pos += slen
    return secs


# ---------------------------------------------------------------------------
# Issue #238: Statistical PDTs beyond 4.8/4.11 & DRT 5.53 missing Laplacian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pdt", [9, 10, 12, 42, 43, 46, 47, 209, 212])
def test_issue_238_template_statistical_intervals_beyond_pdt_8_11(pdt: int) -> None:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "tablesVersion", 34)
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
        except eccodes.FileNotFoundError:
            pytest.skip(f"installed ecCodes definitions lack PDT 4.{pdt}")
        eccodes.codes_set(gid, "dataDate", 20260401)
        eccodes.codes_set(gid, "dataTime", 0)
        eccodes.codes_set(gid, "forecastTime", 0)
        eccodes.codes_set(gid, "lengthOfTimeRange", 6)
        eccodes.codes_set(gid, "typeOfStatisticalProcessing", 1)
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        tpl = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    vals = np.linspace(0.0, 10.0, ni * nj, dtype=np.float64).reshape(nj, ni)

    out_end = gribx.encode_grib2(vals, template=tpl, endStep=12)
    gid_end = eccodes.codes_new_from_message(out_end)
    try:
        assert eccodes.codes_get(gid_end, "productDefinitionTemplateNumber") == pdt
        assert eccodes.codes_get(gid_end, "startStep") == 0
        assert eccodes.codes_get(gid_end, "endStep") == 12
        assert eccodes.codes_get(gid_end, "stepRange") == "0-12"
        assert eccodes.codes_get(gid_end, "lengthOfTimeRange") == 12
        assert eccodes.codes_get(gid_end, "hourOfEndOfOverallTimeInterval") == 12
    finally:
        eccodes.codes_release(gid_end)

    out_sr = gribx.encode_grib2(vals, template=tpl, stepRange="6-18", stepType="avg")
    gid_sr = eccodes.codes_new_from_message(out_sr)
    try:
        assert eccodes.codes_get(gid_sr, "startStep") == 6
        assert eccodes.codes_get(gid_sr, "endStep") == 18
        assert eccodes.codes_get(gid_sr, "stepRange") == "6-18"
        assert eccodes.codes_get(gid_sr, "lengthOfTimeRange") == 12
        assert eccodes.codes_get(gid_sr, "typeOfStatisticalProcessing") == 0
        assert eccodes.codes_get(gid_sr, "hourOfEndOfOverallTimeInterval") == 18
    finally:
        eccodes.codes_release(gid_sr)


def test_issue_238_bifourier_5_53_missing_laplacian_sentinel() -> None:
    # Build a valid Bi-Fourier (GDT 3.63, DRT 5.53) template with missing laplacianScalingFactor ([0xff; 4]).
    gid = eccodes.codes_grib_new_from_samples("lambert_bf_grib2")
    try:
        n_vals = len(eccodes.codes_get_values(gid))
        raw = bytearray(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    # Locate Section 5 and overwrite laplacianScalingFactor (s5[22..26]) with missing [0xff; 4].
    pos = 16
    while pos < len(raw) - 4:
        slen = struct.unpack(">I", raw[pos : pos + 4])[0]
        if raw[pos + 4] == 5:
            assert struct.unpack(">H", raw[pos + 9 : pos + 11])[0] == 53
            raw[pos + 22 : pos + 26] = b"\xff\xff\xff\xff"
            break
        pos += slen

    k = np.arange(n_vals, dtype=np.float64)
    new_vals = np.sin(k * 0.17) / (1.0 + (k // 4) * 0.5)
    new_vals[0] = 275.25
    cloned = gribx.encode_grib2(new_vals, template=bytes(raw))
    secs = _extract_grib2_sections(cloned)
    lap_raw = struct.unpack(">I", secs[5][22:26])[0]
    assert lap_raw != 0xFFFF_FFFF
    # Ensure it did NOT decode [0xff; 4] as -2147483647 (-2147.483647 scaled)
    lap_sign_mag = -int(lap_raw & 0x7FFF_FFFF) if (lap_raw & 0x8000_0000) else int(lap_raw)
    assert abs(lap_sign_mag) < 100_000_000
    decoded = gribx.GribIndex.from_bytes(cloned).decode_one(0, dtype="float64")
    np.testing.assert_allclose(decoded, new_vals, atol=1e-2)


# ---------------------------------------------------------------------------
# Issue #241: filter dataTime HHMMSS, EndStep decoupling, SpaceView jConsec
# ---------------------------------------------------------------------------


def test_issue_241_filter_datatime_hhmmss_and_validation(tmp_path: Path) -> None:
    vals = np.array([[270.0, 275.0], [280.0, 285.0]], dtype=np.float64)
    grid = {
        "gridType": "regular_ll",
        "Ni": 2,
        "Nj": 2,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 10.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }
    src_g2 = tmp_path / "in.grib2"
    src_g2.write_bytes(
        gribx.encode_grib2(vals, shortName="t", typeOfLevel="surface", level=0, dataDate=20260501, dataTime=0, **grid)
    )
    out_g2 = tmp_path / "out.grib2"
    gribx.filter_grib(src_g2, rules=f'set dataTime = 123045;\nwrite "{out_g2}";')
    secs2 = _extract_grib2_sections(out_g2.read_bytes())
    assert list(secs2[1][16:19]) == [12, 30, 45]
    assert gribx.GribIndex.from_bytes(out_g2.read_bytes()).meta_one(0)["dataTime"] == 1230

    src_g1 = tmp_path / "in.grib1"
    src_g1.write_bytes(
        gribx.encode_grib2(
            vals,
            edition=1,
            shortName="t",
            typeOfLevel="surface",
            level=0,
            dataDate=20260501,
            dataTime=0,
            **grid,
        )
    )
    out_g1 = tmp_path / "out.grib1"
    gribx.filter_grib(src_g1, rules=f'set dataTime = 123045;\nwrite "{out_g1}";')
    g1_bytes = out_g1.read_bytes()
    assert list(g1_bytes[8 + 15 : 8 + 17]) == [12, 30]
    assert gribx.GribIndex.from_bytes(g1_bytes).meta_one(0)["dataTime"] == 1230

    for bad in (2599, 9999, 126000):
        bad_out = tmp_path / f"bad_{bad}.grib2"
        with pytest.raises(Exception):
            gribx.filter_grib(src_g2, rules=f'set dataTime = {bad};\nwrite "{bad_out}";')


def test_issue_241_filter_endstep_decoupled_from_startstep_vs_eccodes(tmp_path: Path) -> None:
    exe_sibling = Path(sys.executable).with_name("grib_filter")
    grib_filter_bin = shutil.which("grib_filter") or (
        str(exe_sibling) if exe_sibling.exists() else None
    )

    for pdt in (0, 8, 11, 12):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "tablesVersion", 34)
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "dataDate", 20260501)
            eccodes.codes_set(gid, "dataTime", 0)
            eccodes.codes_set(gid, "forecastTime", 0)
            if pdt != 0:
                eccodes.codes_set(gid, "lengthOfTimeRange", 6)
            raw = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        src = tmp_path / f"pdt{pdt}.grib2"
        out_gx = tmp_path / f"pdt{pdt}_gx.grib2"
        src.write_bytes(raw)

        gribx.filter_grib(src, rules=f'set endStep = 12;\nwrite "{out_gx}";')

        gid_gx = eccodes.codes_new_from_message(out_gx.read_bytes())
        gid_ec = eccodes.codes_new_from_message(raw)
        try:
            eccodes.codes_set(gid_ec, "endStep", 12)
            expected_start = 12 if pdt == 0 else 0
            expected_range = "12" if pdt == 0 else "0-12"
            assert eccodes.codes_get(gid_gx, "startStep") == expected_start
            assert eccodes.codes_get(gid_gx, "endStep") == 12
            assert eccodes.codes_get(gid_gx, "stepRange") == expected_range
            for key in ("startStep", "endStep", "stepRange", "validityDate", "validityTime"):
                assert eccodes.codes_get(gid_gx, key) == eccodes.codes_get(gid_ec, key)
        finally:
            eccodes.codes_release(gid_gx)
            eccodes.codes_release(gid_ec)

        if grib_filter_bin is not None:
            out_ec = tmp_path / f"pdt{pdt}_ec.grib2"
            rfile = tmp_path / f"pdt{pdt}.filt"
            rfile.write_text(f'set endStep = 12;\nwrite "{out_ec}";\n', encoding="utf-8")
            proc = subprocess.run(
                [grib_filter_bin, str(rfile), str(src)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stderr

            gid_gx2 = eccodes.codes_new_from_message(out_gx.read_bytes())
            gid_ec2 = eccodes.codes_new_from_message(out_ec.read_bytes())
            try:
                for key in ("startStep", "endStep", "stepRange", "validityDate", "validityTime"):
                    assert eccodes.codes_get(gid_gx2, key) == eccodes.codes_get(gid_ec2, key)
            finally:
                eccodes.codes_release(gid_gx2)
                eccodes.codes_release(gid_ec2)


def test_issue_241_space_view_j_points_are_consecutive(tmp_path: Path) -> None:
    nx, ny = 6, 4
    vals_col_major = np.arange(nx * ny, dtype=np.float64).reshape(nx, ny)
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", "space_view")
        eccodes.codes_set(gid, "Nx", nx)
        eccodes.codes_set(gid, "Ny", ny)
        eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", 9.5)
        eccodes.codes_set(gid, "dx", nx)
        eccodes.codes_set(gid, "dy", ny)
        eccodes.codes_set(gid, "XpInGridLengths", 2.5)
        eccodes.codes_set(gid, "YpInGridLengths", 1.5)
        eccodes.codes_set(gid, "NrInRadiusOfEarth", 6.6107)
        eccodes.codes_set(gid, "jPointsAreConsecutive", 1)
        eccodes.codes_set_values(gid, vals_col_major.ravel())
        raw_j1 = bytes(eccodes.codes_get_message(gid))
        ec_lats = eccodes.codes_get_array(gid, "latitudes")
        ec_lons = eccodes.codes_get_array(gid, "longitudes")
    finally:
        eccodes.codes_release(gid)

    idx = gribx.GribIndex.from_bytes(raw_j1)
    coords = idx.grid_coordinates(0)
    gx_lats = np.asarray(coords["latitudes"], dtype=np.float64)
    gx_lons = np.asarray(coords["longitudes"], dtype=np.float64)
    assert gx_lats.shape == (nx, ny)

    # Compare against row-major (jPointsAreConsecutive=0) transpose
    gid0 = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid0, "gridType", "space_view")
        eccodes.codes_set(gid0, "Nx", nx)
        eccodes.codes_set(gid0, "Ny", ny)
        eccodes.codes_set(gid0, "latitudeOfSubSatellitePointInDegrees", 0.0)
        eccodes.codes_set(gid0, "longitudeOfSubSatellitePointInDegrees", 9.5)
        eccodes.codes_set(gid0, "dx", nx)
        eccodes.codes_set(gid0, "dy", ny)
        eccodes.codes_set(gid0, "XpInGridLengths", 2.5)
        eccodes.codes_set(gid0, "YpInGridLengths", 1.5)
        eccodes.codes_set(gid0, "NrInRadiusOfEarth", 6.6107)
        eccodes.codes_set(gid0, "jPointsAreConsecutive", 0)
        raw_j0 = bytes(eccodes.codes_get_message(gid0))
    finally:
        eccodes.codes_release(gid0)

    c0 = gribx.GribIndex.from_bytes(raw_j0).grid_coordinates(0)
    # ecCodes space_view keeps row-major [j * nx + i] coordinate order regardless of jPointsAreConsecutive
    np.testing.assert_allclose(gx_lats.ravel(), np.asarray(c0["latitudes"]).ravel(), equal_nan=True)
    np.testing.assert_allclose(gx_lons.ravel(), np.asarray(c0["longitudes"]).ravel(), equal_nan=True)
    # In-disk coordinates match ecCodes (ecCodes emits 0.0 for off-disk pixels, gribx emits NaN)
    in_disk = np.isfinite(gx_lats.ravel())
    np.testing.assert_allclose(gx_lats.ravel()[in_disk], ec_lats[in_disk], atol=1e-3)
    del ec_lons


# ---------------------------------------------------------------------------
# Issue #243: bitmapped padded PNG/J2K, HEALPix earth shape, _gribx_rs.pyi
# ---------------------------------------------------------------------------


def _build_bitmapped_padded_2x2_msg(drt: int, bpv: int, payload: bytes) -> bytes:
    # Build base 2x2 regular_ll message, then splice Section 5/6/7 with 3-of-4 bitmap.
    base = gribx.encode_grib2(
        np.zeros((2, 2), dtype=np.float64),
        gridType="regular_ll",
        Ni=2,
        Nj=2,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
    )
    secs = _extract_grib2_sections(base)
    s5 = bytearray(21 if drt == 41 else 23)
    struct.pack_into(">IBIH", s5, 0, len(s5), 5, 3, drt)
    s5[19] = bpv
    if drt == 40:
        s5[20] = 0
        s5[21] = 255
    s6 = bytes([0, 0, 0, 7, 6, 0, 0b1110_0000])
    s7 = struct.pack(">IB", 5 + len(payload), 7) + payload
    body = secs[1] + secs[3] + secs[4] + bytes(s5) + s6 + s7
    total_len = 16 + len(body) + 4
    s0 = b"GRIB" + bytes([0, 0, 0, 2]) + struct.pack(">Q", total_len)
    return s0 + body + b"7777"


def test_issue_243_bitmapped_padded_png_and_j2k_compact_decode() -> None:
    import zlib

    # Minimal valid 2x2 8-bit grayscale PNG encoding [10, 20, 30, 0]
    def _png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFF_FFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = b"\x00\x0a\x14\x00\x1e\x00"
    png_payload = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _png_chunk(b"IEND", b"")
    )
    msg_png = _build_bitmapped_padded_2x2_msg(41, 8, png_payload)
    idx_png = gribx.GribIndex.from_bytes(msg_png)
    dense_png = idx_png.decode_one(0, dtype="float64")
    cvals_png, cbmp_png = idx_png.decode_one_compact(0, dtype="float64")
    arr_png = idx_png.decode_arrow(0, dtype="float64").to_numpy()
    np.testing.assert_allclose(dense_png[:3], [10.0, 20.0, 30.0])
    assert np.isnan(dense_png[3])
    np.testing.assert_allclose(cvals_png, [10.0, 20.0, 30.0])
    assert cbmp_png is not None
    np.testing.assert_allclose(arr_png[:3], [10.0, 20.0, 30.0])
    assert np.isnan(arr_png[3])

    # Valid 2x2 20-bit JPEG2000 codestream encoding [100, 200, 300, 0] (3 valid + 1 bitmapped)
    j2k_full = gribx.encode_grib2(
        np.array([[100.0, 200.0], [300.0, 0.0]], dtype=np.float64),
        gridType="regular_ll",
        Ni=2,
        Nj=2,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing="jpeg",
        bits_per_value=20,
        decimal_scale_factor=0,
    )
    j2k_secs = _extract_grib2_sections(j2k_full)
    j2k_payload = j2k_secs[7][5:]
    # Preserve referenceValue/scales from j2k_secs[5] while setting n_vals=3 and adding bitmap
    s5_j2k = bytearray(j2k_secs[5])
    struct.pack_into(">I", s5_j2k, 5, 3)
    s6_j2k = bytes([0, 0, 0, 7, 6, 0, 0b1110_0000])
    s7_j2k = struct.pack(">IB", 5 + len(j2k_payload), 7) + j2k_payload
    body_j2k = j2k_secs[1] + j2k_secs[3] + j2k_secs[4] + bytes(s5_j2k) + s6_j2k + s7_j2k
    msg_j2k = (
        b"GRIB"
        + bytes([0, 0, 0, 2])
        + struct.pack(">Q", 16 + len(body_j2k) + 4)
        + body_j2k
        + b"7777"
    )
    idx_j2k = gribx.GribIndex.from_bytes(msg_j2k)
    dense_j2k = idx_j2k.decode_one(0, dtype="float64")
    cvals_j2k, cbmp_j2k = idx_j2k.decode_one_compact(0, dtype="float64")
    arr_j2k = idx_j2k.decode_arrow(0, dtype="float64").to_numpy()
    np.testing.assert_allclose(dense_j2k[:3], [100.0, 200.0, 300.0], atol=1e-3)
    assert np.isnan(dense_j2k[3])
    np.testing.assert_allclose(cvals_j2k, [100.0, 200.0, 300.0], atol=1e-3)
    assert cbmp_j2k is not None
    np.testing.assert_allclose(arr_j2k[:3], [100.0, 200.0, 300.0], atol=1e-3)
    assert np.isnan(arr_j2k[3])


def test_issue_243_healpix_custom_earth_shape() -> None:
    nside = 2
    vals = np.linspace(250.0, 310.0, 12 * nside * nside, dtype=np.float64)
    raw = gribx.encode_grib2(
        vals,
        gridType="healpix",
        Nside=nside,
        orderingConvention="ring",
        shapeOfTheEarth=1,
        earthRadiusInMetres=6_371_000.0,
    )
    secs = _extract_grib2_sections(raw)
    assert secs[3][14] == 1
    assert struct.unpack(">I", secs[3][16:20])[0] == 6_371_000

    spec = gribx.GribIndex.from_bytes(raw).grid_spec(0)
    assert spec["grid_type"] == "healpix"
    assert spec["earth"]["radius_m"] == pytest.approx(6_371_000.0)

    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "shapeOfTheEarth") == 1
        assert eccodes.codes_get(gid, "radiusOfTheEarth") == 6_371_000
    finally:
        eccodes.codes_release(gid)


def test_issue_243_pyi_dlpack_catalog_planner_contracts(tmp_path: Path) -> None:
    from gribx import _gribx_rs

    assert hasattr(_gribx_rs.GribDlpackBuffer, "__dlpack__")
    assert hasattr(_gribx_rs.GribDlpackBuffer, "__dlpack_device__")
    sig_dlpack = inspect.signature(_gribx_rs.GribDlpackBuffer.__dlpack__)
    assert list(sig_dlpack.parameters.keys()) == ["self", "stream", "max_version", "dl_device", "copy"]

    p = tmp_path / "sample.grib2"
    p.write_bytes(
        gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            gridType="regular_ll",
            Ni=2,
            Nj=2,
            latitudeOfFirstGridPointInDegrees=10.0,
            latitudeOfLastGridPointInDegrees=0.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=10.0,
            iDirectionIncrementInDegrees=10.0,
            jDirectionIncrementInDegrees=10.0,
        )
    )
    scanned: list[tuple[str, int, int, tuple[int, ...], list[tuple[Any, ...]]]] = (
        _gribx_rs.scan_catalog_files([p])
    )
    assert len(scanned) == 1
    assert isinstance(scanned[0][3], tuple)

    plan = _gribx_rs.plan_io_budget(1, 4, path=p)
    assert isinstance(plan, dict)
