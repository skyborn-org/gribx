"""Oracle and regression tests for grids, projections, and CF CRS handling."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _base_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    meta.update(overrides)
    return meta


@pytest.mark.parametrize("grid_type", ["stretched_rotated_ll", "rotated_gg", "stretched_rotated_gg"])
@pytest.mark.parametrize(("neg_lon", "expected_deg"), [(-10.0, 350.0), (-175.25, 184.75)])
def test_negative_lon_south_pole_eccodes_parity(
    grid_type: str, neg_lon: float, expected_deg: float
) -> None:
    """Negative lon_south_pole encodes as unsigned [0, 360) deg matching ecCodes."""
    eccodes = pytest.importorskip("eccodes")
    import gribx

    is_gg = grid_type.endswith("_gg")
    meta = _base_meta(
        gridType=grid_type,
        Ni=4,
        Nj=4,
        latitudeOfFirstGridPointInDegrees=59.444408 if is_gg else 30.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        latitudeOfLastGridPointInDegrees=-59.444408 if is_gg else 0.0,
        longitudeOfLastGridPointInDegrees=270.0 if is_gg else 30.0,
        iDirectionIncrementInDegrees=90.0 if is_gg else 10.0,
        latitudeOfSouthernPoleInDegrees=-35.0,
        longitudeOfSouthernPoleInDegrees=neg_lon,
        angleOfRotationInDegrees=0.0,
    )
    if is_gg:
        meta["N"] = 2
    else:
        meta["jDirectionIncrementInDegrees"] = 10.0
    if "stretched" in grid_type:
        meta["latitudeOfStretchingPoleInDegrees"] = 90.0
        meta["longitudeOfStretchingPoleInDegrees"] = 0.0
        meta["stretchingFactor"] = 1.0

    raw = gribx.encode_grib2_message(np.arange(16, dtype=np.float64), meta)
    gid = eccodes.codes_new_from_message(raw)
    try:
        ec_lon_sp = float(eccodes.codes_get(gid, "longitudeOfSouthernPoleInDegrees"))
    finally:
        eccodes.codes_release(gid)

    assert ec_lon_sp == pytest.approx(expected_deg, abs=1e-6)
    spec = gribx.GribIndex.from_bytes(raw).grid_spec(0)
    assert spec["lon_south_pole"] == pytest.approx(expected_deg, abs=1e-6)


@pytest.mark.parametrize(
    "grid_type",
    ["stretched_ll", "stretched_rotated_ll", "stretched_gg", "stretched_rotated_gg"],
)
def test_non_polar_schmidt_stretching_continuity_and_no_double_rotation(grid_type: str) -> None:
    """Stretched and stretched-rotated grids are continuous as c -> 1+ without double rotation."""
    import gribx

    is_gg = grid_type.endswith("_gg")
    is_rot = "rotated" in grid_type

    def _coords(c_val: float) -> tuple[np.ndarray, np.ndarray]:
        meta = _base_meta(
            gridType=grid_type,
            Ni=4,
            Nj=4,
            latitudeOfFirstGridPointInDegrees=59.444408 if is_gg else 30.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            latitudeOfLastGridPointInDegrees=-59.444408 if is_gg else -30.0,
            longitudeOfLastGridPointInDegrees=270.0 if is_gg else 60.0,
            iDirectionIncrementInDegrees=90.0 if is_gg else 20.0,
            latitudeOfStretchingPoleInDegrees=45.0,
            longitudeOfStretchingPoleInDegrees=10.0,
            stretchingFactor=c_val,
        )
        if is_gg:
            meta["N"] = 2
        else:
            meta["jDirectionIncrementInDegrees"] = 20.0
        if is_rot:
            meta["latitudeOfSouthernPoleInDegrees"] = -35.0
            meta["longitudeOfSouthernPoleInDegrees"] = 15.0
            meta["angleOfRotationInDegrees"] = 5.0
        raw = gribx.encode_grib2_message(np.arange(16, dtype=np.float64), meta)
        c = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        return c["latitudes"], c["longitudes"]

    lats_1, lons_1 = _coords(1.0)
    lats_eps, lons_eps = _coords(1.0 + 1e-6)
    np.testing.assert_allclose(lats_eps, lats_1, atol=1e-4)
    dlon = ((lons_eps - lons_1 + 540.0) % 360.0) - 180.0
    np.testing.assert_allclose(dlon * np.cos(np.radians(lats_1)), 0.0, atol=1e-4)


def test_grib1_stretched_rotated_and_oblate_eccodes_parity() -> None:
    """GRIB1 DRT 20/24/30/34 and oblate regular_ll/regular_gg match ecCodes grid_spec."""
    eccodes = pytest.importorskip("eccodes")
    import gribx

    for gt in ("stretched_ll", "stretched_gg", "stretched_rotated_ll", "stretched_rotated_gg"):
        gid = eccodes.codes_grib_new_from_samples("GRIB1")
        try:
            eccodes.codes_set(gid, "gridType", gt)
            eccodes.codes_set(gid, "Ni", 4)
            eccodes.codes_set(gid, "Nj", 4)
            if gt.endswith("_gg"):
                eccodes.codes_set(gid, "N", 2)
            else:
                eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 30.0)
                eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 0.0)
                eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 0.0)
                eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 30.0)
            if "rotated" in gt:
                eccodes.codes_set(gid, "latitudeOfSouthernPoleInDegrees", -35.0)
                eccodes.codes_set(gid, "longitudeOfSouthernPoleInDegrees", 15.0)
                eccodes.codes_set(gid, "angleOfRotationInDegrees", 5.0)
            eccodes.codes_set(gid, "latitudeOfStretchingPoleInDegrees", 45.0)
            eccodes.codes_set(gid, "longitudeOfStretchingPoleInDegrees", 10.0)
            eccodes.codes_set(gid, "stretchingFactor", 2.0)
            eccodes.codes_set_values(gid, np.arange(16, dtype=np.float64))
            raw = eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)

        sp = gribx.GribIndex.from_bytes(raw).grid_spec(0)
        assert sp["grid_type"] == gt
        assert sp["number_of_points"] == 16
        assert sp.get("pl") is None
        if "rotated" in gt:
            assert sp["lat_south_pole"] == pytest.approx(-35.0, abs=1e-6)
            assert sp["lon_south_pole"] == pytest.approx(15.0, abs=1e-6)
            assert sp["angle_of_rotation"] == pytest.approx(5.0, abs=1e-4)

    for gt in ("regular_ll", "regular_gg"):
        gid = eccodes.codes_grib_new_from_samples("GRIB1")
        try:
            eccodes.codes_set(gid, "gridType", gt)
            eccodes.codes_set(gid, "Ni", 4)
            eccodes.codes_set(gid, "Nj", 4)
            if gt == "regular_gg":
                eccodes.codes_set(gid, "N", 2)
            eccodes.codes_set(gid, "earthIsOblate", 1)
            eccodes.codes_set_values(gid, np.arange(16, dtype=np.float64))
            raw_ob = eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)

        earth = gribx.GribIndex.from_bytes(raw_ob).grid_spec(0)["earth"]
        assert earth["is_oblate"] is True
        assert earth["major_axis_m"] == pytest.approx(6378160.0)
        assert earth["minor_axis_m"] == pytest.approx(6356775.0)


def test_grib1_miller_pyproj_and_latitude_increment_bounds() -> None:
    """GRIB1 Miller latitudes match pyproj +proj=mill, and ungiven lat increments stay in [-90, 90]."""
    eccodes = pytest.importorskip("eccodes")
    pyproj = pytest.importorskip("pyproj")
    import gribx

    # 1. Ungiven jDirectionIncrement with mismatched lat1 < lat2 and jScansPositively=0
    gid = eccodes.codes_grib_new_from_samples("GRIB1")
    try:
        eccodes.codes_set(gid, "gridType", "regular_ll")
        eccodes.codes_set(gid, "Ni", 3)
        eccodes.codes_set(gid, "Nj", 3)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 30.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 20.0)
        eccodes.codes_set(gid, "jScansPositively", 0)
        eccodes.codes_set(gid, "ijDirectionIncrementGiven", 0)
        eccodes.codes_set_values(gid, np.arange(9, dtype=np.float64))
        raw_ll = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    coords_ll = gribx.GribIndex.from_bytes(raw_ll).grid_coordinates(0)
    assert np.all(np.abs(coords_ll["latitudes"]) <= 90.0)

    # 2. GRIB1 Miller (DRT 9) vs pyproj +proj=mill
    # Build minimal valid GRIB1 message with DRT=9, Ni=3, Nj=3, lat1=0, lat2=60, lon1=0, lon2=60
    gid_m = eccodes.codes_grib_new_from_samples("GRIB1")
    try:
        eccodes.codes_set(gid_m, "gridType", "regular_ll")
        eccodes.codes_set(gid_m, "Ni", 3)
        eccodes.codes_set(gid_m, "Nj", 3)
        eccodes.codes_set(gid_m, "latitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid_m, "latitudeOfLastGridPointInDegrees", 60.0)
        eccodes.codes_set(gid_m, "longitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid_m, "longitudeOfLastGridPointInDegrees", 60.0)
        eccodes.codes_set(gid_m, "jScansPositively", 1)
        eccodes.codes_set_values(gid_m, np.arange(9, dtype=np.float64))
        raw_g1 = bytearray(eccodes.codes_get_message(gid_m))
    finally:
        eccodes.codes_release(gid_m)

    # Section 1 ends at 8 + sec1_len; DRT byte is at sec2_off + 5
    sec1_len = int.from_bytes(raw_g1[8:11], "big")
    sec2_off = 8 + sec1_len
    raw_g1[sec2_off + 5] = 9  # DRT = 9 (miller)

    coords_m = gribx.GribIndex.from_bytes(bytes(raw_g1)).grid_coordinates(0)
    proj_m = pyproj.Proj("+proj=mill +R=6367470 +no_defs")
    _, y0 = proj_m(0.0, 0.0)
    _, y2 = proj_m(0.0, 60.0)
    _, expected_mid_lat = proj_m(0.0, 0.5 * (y0 + y2), inverse=True)
    assert coords_m["latitudes"][1] == pytest.approx(expected_mid_lat, abs=1e-9)


def test_transverse_mercator_missing_increment_and_horizontal_line_oracles() -> None:
    """Verify GDT 3.12 missing Di/Dj fallback and GDT 3.1000 antipodal & rhumb-line interpolation."""
    pyproj = pytest.importorskip("pyproj")
    import gribx

    # 1. Transverse Mercator with missing Di/Dj (0xffff_ffff) & cleared res_flags bits 0x30
    raw_tm = bytearray(
        gribx.encode_grib2_message(
            np.arange(9, dtype=np.float64),
            _base_meta(
                gridType="transverse_mercator",
                Ni=3,
                Nj=3,
                latitudeOfReferencePointInDegrees=49.0,
                longitudeOfReferencePointInDegrees=-2.0,
                scaleFactorAtReferencePoint=0.9996012717,
                XRInMetres=400000.0,
                YRInMetres=-100000.0,
                DiInMetres=5000.0,
                DjInMetres=5000.0,
                X1InMetres=500000.0,
                Y1InMetres=200000.0,
                X2InMetres=510000.0,
                Y2InMetres=210000.0,
                jScansPositively=1,
            ),
        )
    )
    # Locate Section 3 (after Section 0=16, Section 1)
    sec1_len = int.from_bytes(raw_tm[16:20], "big")
    sec2_or_3 = 16 + sec1_len
    if raw_tm[sec2_or_3 + 4] == 2:
        sec2_or_3 += int.from_bytes(raw_tm[sec2_or_3 : sec2_or_3 + 4], "big")
    sec3_off = sec2_or_3
    raw_tm[sec3_off + 46] &= ~0x30
    raw_tm[sec3_off + 60 : sec3_off + 68] = b"\xff" * 8

    coords_tm = gribx.GribIndex.from_bytes(bytes(raw_tm)).grid_coordinates(0)
    tf_tm = pyproj.Transformer.from_crs(
        pyproj.CRS.from_proj4(
            "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +R=6371229 +no_defs"
        ),
        pyproj.CRS.from_proj4("+proj=longlat +R=6371229 +no_defs"),
        always_xy=True,
    )
    xs, ys = np.meshgrid([500000.0, 505000.0, 510000.0], [200000.0, 205000.0, 210000.0])
    lon_ref, lat_ref = tf_tm.transform(xs, ys)
    np.testing.assert_allclose(coords_tm["latitudes"], lat_ref, atol=1e-4)

    # 2. Cross-section (GDT 3.1000): antipodal great-circle & analytical rhumb loxodrome
    def _cross_section_msg(lat1: float, lon1: float, lat2: float, lon2: float, line_type: int) -> bytes:
        base = bytearray(
            gribx.encode_grib2_message(
                np.arange(3, dtype=np.float64),
                _base_meta(
                    gridType="regular_ll",
                    Ni=3,
                    Nj=1,
                    latitudeOfFirstGridPointInDegrees=0.0,
                    latitudeOfLastGridPointInDegrees=0.0,
                    longitudeOfFirstGridPointInDegrees=0.0,
                    longitudeOfLastGridPointInDegrees=20.0,
                    iDirectionIncrementInDegrees=10.0,
                    jDirectionIncrementInDegrees=10.0,
                ),
            )
        )
        s1_len = int.from_bytes(base[16:20], "big")
        s3_off = 16 + s1_len
        s3_len = int.from_bytes(base[s3_off : s3_off + 4], "big")
        # Build 66-byte GDT 3.1000 Section 3 with nv=1, nh=3, nc=0
        s3 = bytearray(66)
        s3[0:4] = len(s3).to_bytes(4, "big")
        s3[4] = 3
        s3[6:10] = (3).to_bytes(4, "big")
        s3[12:14] = (1000).to_bytes(2, "big")
        s3[14] = 6
        s3[30:34] = (3).to_bytes(4, "big")  # nh=3
        s3[34:38] = (0).to_bytes(4, "big")  # basic angle
        s3[38:42] = (1_000_000).to_bytes(4, "big")

        def _enc_s4(deg: float) -> bytes:
            mag = round(abs(deg) * 1_000_000)
            return ((0x8000_0000 | mag) if deg < 0 else mag).to_bytes(4, "big")

        s3[42:46] = _enc_s4(lat1)
        s3[46:50] = round((lon1 % 360.0) * 1_000_000).to_bytes(4, "big")
        s3[50] = 0  # scanning mode
        s3[51:55] = _enc_s4(lat2)
        s3[55:59] = round((lon2 % 360.0) * 1_000_000).to_bytes(4, "big")
        s3[59] = line_type
        s3[60:62] = (1).to_bytes(2, "big")  # nv=1
        s3[62] = 0
        s3[63] = 0
        s3[64:66] = (0).to_bytes(2, "big")  # nc=0
        out = base[:s3_off] + s3 + base[s3_off + s3_len :]
        out[8:16] = len(out).to_bytes(8, "big")
        return bytes(out)

    gc_coords = gribx.GribIndex.from_bytes(_cross_section_msg(0.0, 0.0, 0.0, 180.0, 1)).grid_coordinates(0)
    assert np.all(np.isfinite(gc_coords["latitudes"]))
    assert np.all(np.isfinite(gc_coords["longitudes"]))

    rhumb_coords = gribx.GribIndex.from_bytes(_cross_section_msg(0.0, 0.0, 60.0, 90.0, 0)).grid_coordinates(0)
    psi_30 = math.log(math.tan(math.pi / 4.0 + math.radians(30.0) / 2.0))
    psi_60 = math.log(math.tan(math.pi / 4.0 + math.radians(60.0) / 2.0))
    expected_rhumb_lon = 90.0 * (psi_30 / psi_60)
    assert float(rhumb_coords["latitudes"][0, 1]) == pytest.approx(30.0, abs=1e-9)
    assert float(rhumb_coords["longitudes"][0, 1]) == pytest.approx(expected_rhumb_lon, abs=1e-9)


def test_build_earth_shape_preserves_codes_3_7_9_and_rejects_missing_axes() -> None:
    """Issue #219: shapeOfTheEarth 9 (Airy 1830) and 3/7 (custom oblate) roundtrip cleanly."""
    import gribx

    def _sec3_shape_byte(raw: bytes) -> int:
        s1_len = int.from_bytes(raw[16:20], "big")
        off = 16 + s1_len
        if raw[off + 4] == 2:
            off += int.from_bytes(raw[off : off + 4], "big")
        assert raw[off + 4] == 3
        return raw[off + 14]

    # 1. shapeOfTheEarth=9 (Airy 1830) on varres_ll & transverse_mercator
    raw_vr = gribx.encode_grib2(
        np.zeros((2, 2), dtype=np.float32),
        gridType="varres_ll",
        longitudes=[0.0, 1.0],
        latitudes=[50.0, 51.0],
        shapeOfTheEarth=9,
    )
    assert _sec3_shape_byte(raw_vr) == 9
    earth_vr = gribx.GribIndex.from_bytes(raw_vr).grid_spec(0)["earth"]
    assert earth_vr["is_oblate"] is True
    assert earth_vr["major_axis_m"] == pytest.approx(6_377_563.396, abs=1e-6)
    assert earth_vr["minor_axis_m"] == pytest.approx(6_356_256.909, abs=1e-6)

    tm_kwargs: dict[str, Any] = {
        "gridType": "transverse_mercator",
        "Ni": 2,
        "Nj": 2,
        "latitudeOfReferencePointInDegrees": 49.0,
        "longitudeOfReferencePointInDegrees": -2.0,
        "DiInMetres": 1000.0,
        "DjInMetres": 1000.0,
    }
    raw_tm9 = gribx.encode_grib2(np.zeros((2, 2), dtype=np.float32), shapeOfTheEarth=9, **tm_kwargs)
    assert _sec3_shape_byte(raw_tm9) == 9
    earth_tm9 = gribx.GribIndex.from_bytes(raw_tm9).grid_spec(0)["earth"]
    assert earth_tm9["is_oblate"] is True
    assert earth_tm9["major_axis_m"] == pytest.approx(6_377_563.396, abs=1e-6)
    assert earth_tm9["minor_axis_m"] == pytest.approx(6_356_256.909, abs=1e-6)

    # 2. shapeOfTheEarth=3 (km) and 7 (m) with explicit custom axes
    raw_vr3 = gribx.encode_grib2(
        np.zeros((2, 2), dtype=np.float32),
        gridType="varres_ll",
        longitudes=[0.0, 1.0],
        latitudes=[50.0, 51.0],
        shapeOfTheEarth=3,
        earthMajorAxisInKm=6378.0,
        earthMinorAxisInKm=6356.0,
    )
    assert _sec3_shape_byte(raw_vr3) == 3
    earth_vr3 = gribx.GribIndex.from_bytes(raw_vr3).grid_spec(0)["earth"]
    assert earth_vr3["is_oblate"] is True
    assert earth_vr3["major_axis_m"] == pytest.approx(6_378_000.0, abs=1e-6)
    assert earth_vr3["minor_axis_m"] == pytest.approx(6_356_000.0, abs=1e-6)

    raw_tm7 = gribx.encode_grib2(
        np.zeros((2, 2), dtype=np.float32),
        shapeOfTheEarth=7,
        earthMajorAxisInMetres=6_378_137.0,
        earthMinorAxisInMetres=6_356_752.0,
        **tm_kwargs,
    )
    assert _sec3_shape_byte(raw_tm7) == 7
    earth_tm7 = gribx.GribIndex.from_bytes(raw_tm7).grid_spec(0)["earth"]
    assert earth_tm7["is_oblate"] is True
    assert earth_tm7["major_axis_m"] == pytest.approx(6_378_137.0, abs=1e-3)
    assert earth_tm7["minor_axis_m"] == pytest.approx(6_356_752.0, abs=1e-3)

    # 3. shapeOfTheEarth=3 (km) and 7 (m) across GridSpec & *_lam templates
    grid_cases: list[dict[str, Any]] = [
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 1.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 1.0,
        },
        {
            "gridType": "lambert",
            "Nx": 2,
            "Ny": 2,
            "latitudeOfFirstGridPointInDegrees": 45.0,
            "longitudeOfFirstGridPointInDegrees": 10.0,
            "LaDInDegrees": 45.0,
            "LoVInDegrees": 0.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "Latin1InDegrees": 45.0,
            "Latin2InDegrees": 45.0,
        },
        {
            "gridType": "mercator_lam",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "longitudeOfFirstGridPointInDegrees": 20.0,
            "latitudeOfLastGridPointInDegrees": 11.0,
            "longitudeOfLastGridPointInDegrees": 21.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
        },
    ]
    for gkw in grid_cases:
        raw_3 = gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            shapeOfTheEarth=3,
            earthMajorAxisInKm=6378.0,
            earthMinorAxisInKm=6356.0,
            **gkw,
        )
        assert _sec3_shape_byte(raw_3) == 3
        e_3 = gribx.GribIndex.from_bytes(raw_3).grid_spec(0)["earth"]
        assert e_3["is_oblate"] is True
        assert e_3["major_axis_m"] == pytest.approx(6_378_000.0, abs=1e-6)
        assert e_3["minor_axis_m"] == pytest.approx(6_356_000.0, abs=1e-6)

        raw_7 = gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            shapeOfTheEarth=7,
            earthMajorAxisInMetres=6_378_137.0,
            earthMinorAxisInMetres=6_356_752.0,
            **gkw,
        )
        assert _sec3_shape_byte(raw_7) == 7
        e_7 = gribx.GribIndex.from_bytes(raw_7).grid_spec(0)["earth"]
        assert e_7["is_oblate"] is True
        assert e_7["major_axis_m"] == pytest.approx(6_378_137.0, abs=1e-3)
        assert e_7["minor_axis_m"] == pytest.approx(6_356_752.0, abs=1e-3)

    # 4. Missing axes on 3/7 or unknown shapeOfTheEarth raises ValueError cleanly
    with pytest.raises(ValueError, match="earthMajorAxisInMetres"):
        gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            gridType="varres_ll",
            longitudes=[0.0, 1.0],
            latitudes=[50.0, 51.0],
            shapeOfTheEarth=3,
        )
    with pytest.raises(ValueError, match="unsupported shapeOfTheEarth"):
        gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            gridType="varres_ll",
            longitudes=[0.0, 1.0],
            latitudes=[50.0, 51.0],
            shapeOfTheEarth=250,
        )
