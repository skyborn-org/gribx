"""Parity tests for grid_spec(), metadata keys, CF CRS Mercator, and topLevel/bottomLevel."""

from __future__ import annotations

import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _synth_reduced_ll_grib2(
    *,
    pl: list[int],
    lat_first: float = 10.0,
    lat_last: float = -10.0,
    lon_first: float = 0.0,
    lon_last: float = 350.0,
    dj: float = 10.0,
) -> bytes:
    import gribx

    nj = len(pl)
    n_pts = sum(pl)
    base = bytearray(
        gribx.encode_grib2_message(
            np.arange(n_pts, dtype=np.float64),
            {
                "gridType": "regular_ll",
                "Ni": n_pts,
                "Nj": 1,
                "latitudeOfFirstGridPointInDegrees": lat_first,
                "latitudeOfLastGridPointInDegrees": lat_first,
                "longitudeOfFirstGridPointInDegrees": lon_first,
                "longitudeOfLastGridPointInDegrees": lon_last,
                "iDirectionIncrementInDegrees": 1.0,
                "jDirectionIncrementInDegrees": dj,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
    )
    sec1_len = int.from_bytes(base[16:20], "big")
    sec3_off = 16 + sec1_len
    sec3_len = int.from_bytes(base[sec3_off : sec3_off + 4], "big")

    def _signed4_micro(deg: float) -> bytes:
        raw = int(deg * 1_000_000.0)
        if raw < 0:
            raw = 0x8000_0000 | (-raw)
        return raw.to_bytes(4, "big")

    pl_bytes = b"".join(int(v).to_bytes(2, "big") for v in pl)
    new_sec3_len = 72 + len(pl_bytes)
    sec3 = bytearray(new_sec3_len)
    sec3[0:4] = new_sec3_len.to_bytes(4, "big")
    sec3[4] = 3
    sec3[5] = 0
    sec3[6:10] = n_pts.to_bytes(4, "big")
    sec3[10] = 2  # 2 octets per PL entry
    sec3[11] = 0
    sec3[12:14] = (0).to_bytes(2, "big")  # GDT 3.0
    sec3[14] = 6  # sphere R=6371229 m
    sec3[30:34] = b"\xff\xff\xff\xff"  # Ni missing
    sec3[34:38] = nj.to_bytes(4, "big")
    sec3[46:50] = _signed4_micro(lat_first)
    sec3[50:54] = _signed4_micro(lon_first)
    sec3[54] = 0x10  # j increment given
    sec3[55:59] = _signed4_micro(lat_last)
    sec3[59:63] = _signed4_micro(lon_last)
    sec3[63:67] = b"\xff\xff\xff\xff"
    sec3[67:71] = int(dj * 1_000_000.0).to_bytes(4, "big")
    sec3[71] = 0x00
    sec3[72:] = pl_bytes

    out = bytes(base[:sec3_off]) + bytes(sec3) + bytes(base[sec3_off + sec3_len :])
    total_len = len(out)
    return out[:8] + total_len.to_bytes(8, "big") + out[16:]


def test_irregular_rotated_and_reduced_ll_grid_spec_contracts() -> None:
    import gribx

    # 1. irregular_latlon (GDT 3.130) emits latitudes and longitudes in grid_spec()
    lats = [10.0, -15.5, 45.25]
    lons = [20.0, 330.0, 120.75]
    raw_ir = gribx.encode_grib2_message(
        np.array([270.0, 280.0, 290.0], dtype=np.float64),
        {
            "gridType": "irregular_latlon",
            "numberOfPoints": 3,
            "latitudes": lats,
            "longitudes": lons,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    spec_ir = gribx.GribIndex.from_bytes(raw_ir).grid_spec(0)
    assert spec_ir["family"] == "irregular_latlon"
    assert spec_ir["grid_type"] == "irregular_latlon"
    assert spec_ir["number_of_points"] == 3
    np.testing.assert_allclose(spec_ir["latitudes"], lats)
    np.testing.assert_allclose(spec_ir["longitudes"], lons)

    # 2. rotated_ll (GDT 3.1) emits di and dj in grid_spec()
    raw_rot = gribx.encode_grib2_message(
        np.zeros((3, 4), dtype=np.float64),
        {
            "gridType": "rotated_ll",
            "Ni": 4,
            "Nj": 3,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": -5.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "iDirectionIncrementInDegrees": 5.0,
            "jDirectionIncrementInDegrees": 5.0,
            "latitudeOfSouthernPoleInDegrees": -35.0,
            "longitudeOfSouthernPoleInDegrees": 15.0,
            "angleOfRotationInDegrees": 0.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    spec_rot = gribx.GribIndex.from_bytes(raw_rot).grid_spec(0)
    assert spec_rot["family"] == "projection"
    assert spec_rot["projection"] == "rotated_ll"
    assert spec_rot["di"] == pytest.approx(5.0)
    assert spec_rot["dj"] == pytest.approx(5.0)

    # 3. reduced_ll (GDT 3.0 + PLPresent=1) maps to family "reduced_ll" cleanly
    pl = [6, 8, 6]
    raw_red = _synth_reduced_ll_grib2(
        pl=pl, lat_first=10.0, lat_last=-10.0, lon_first=0.0, lon_last=350.0, dj=10.0
    )
    spec_red = gribx.GribIndex.from_bytes(raw_red).grid_spec(0)
    assert spec_red["family"] == "reduced_ll"
    assert spec_red["grid_type"] == "reduced_ll"
    assert spec_red["pl"] == pl
    assert spec_red["nj"] == 3
    assert spec_red["lat_first"] == pytest.approx(10.0)
    assert spec_red["lat_last"] == pytest.approx(-10.0)
    assert spec_red["dj"] == pytest.approx(10.0)


def test_uuid_of_hgrid_32_hex_parity_and_dual_filter_formats() -> None:
    eccodes = pytest.importorskip("eccodes")
    import gribx

    uuid_hex = "00112233445566778899aabbccddeeff"
    uuid_hyph = "00112233-4455-6677-8899-aabbccddeeff"
    raw = gribx.encode_grib2_message(
        np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64),
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 4,
            "uuidOfHGrid": uuid_hex,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )

    gid = eccodes.codes_new_from_message(raw)
    try:
        ec_uuid = eccodes.codes_get(gid, "uuidOfHGrid")
    finally:
        eccodes.codes_release(gid)
    assert ec_uuid == uuid_hex

    idx = gribx.GribIndex.from_bytes(raw)
    assert idx.metadata()[0]["uuidOfHGrid"] == uuid_hex
    assert idx.meta_one(0)["uuidOfHGrid"] == uuid_hex
    assert idx.build_field_index(["uuidOfHGrid"]) == [((uuid_hex,), [0])]
    assert idx.grid_spec(0)["uuid"] == uuid_hyph

    for query in (uuid_hex, uuid_hex.upper(), uuid_hyph, uuid_hyph.upper()):
        assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"uuidOfHGrid": query})) == 1
        assert idx.build_field_index(["shortName"], filter_by_keys={"uuidOfHGrid": query}) == [
            (("t",), [0])
        ]
    assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"uuidOfHGrid": "f" * 32})) == 0

    # set_unstructured_coords accepts both 32-hex and 36-char hyphenated UUID strings
    clat = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    clon = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    for uuid_arg in (uuid_hex, uuid_hyph):
        idx_u = gribx.GribIndex.from_bytes(raw)
        idx_u.set_unstructured_coords(clat, clon, uuid=uuid_arg)
        coords = idx_u.grid_coordinates(0)
        assert coords["kind"] == "reduced_1d"
        np.testing.assert_allclose(coords["latitudes"], clat)
        np.testing.assert_allclose(coords["longitudes"], clon)


def test_unstructured_grid_earth_shape_parity_across_codes() -> None:
    eccodes = pytest.importorskip("eccodes")
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    uuid_hex = "11223344556677889900aabbccddeeff"
    uuid_hyph = "11223344-5566-7788-9900-aabbccddeeff"
    expected_earth: dict[int, tuple[bool, float | None, float | None, float | None]] = {
        0: (False, 6_367_470.0, None, None),
        1: (False, 6_367_470.0, None, None),
        2: (True, None, 6_378_160.0, 6_356_775.0),
        3: (False, 6_367_470.0, None, None),
        4: (True, None, 6_378_137.0, 6_356_752.314),
        5: (True, None, 6_378_137.0, 6_356_752.314),
        6: (False, 6_371_229.0, None, None),
        7: (False, 6_367_470.0, None, None),
        8: (False, 6_371_200.0, None, None),
        9: (True, None, 6_377_563.396, 6_356_256.909),
        10: (True, None, 6_378_137.0, 6_356_752.314),
        11: (False, 695_990_000.0, None, None),
    }

    raw_api = eccodes.codes_get_api_version()
    c_ver = (
        (raw_api // 10000, (raw_api // 100) % 100, raw_api % 100)
        if isinstance(raw_api, int)
        else tuple(int(p) for p in str(raw_api).strip().split(".")[:3])
    )

    for shape, (exp_oblate, exp_r, exp_maj, exp_min) in expected_earth.items():
        raw = gribx.encode_grib2_message(
            np.zeros(4, dtype=np.float32),
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": 4,
                "shapeOfTheEarth": shape,
                "numberOfGridUsed": 26,
                "numberOfGridInReference": 1,
                "uuidOfHGrid": uuid_hex,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
            },
        )
        idx = gribx.GribIndex.from_bytes(raw)
        meta = idx.metadata()[0]
        assert meta["gridType"] == "unstructured_grid"
        assert meta["numberOfPoints"] == 4
        assert meta["numberOfGridUsed"] == 26
        assert meta["numberOfGridInReference"] == 1
        assert meta["uuidOfHGrid"] == uuid_hex

        spec = idx.grid_spec(0)
        assert spec["family"] == "unstructured"
        assert spec["grid_type"] == "unstructured_grid"
        assert spec["template_number"] == 101
        assert spec["uuid"] == uuid_hyph
        assert spec["number_of_grid_used"] == 26
        assert spec["number_of_grid_in_reference"] == 1
        earth = spec["earth"]
        assert earth["is_oblate"] is exp_oblate
        if exp_r is None:
            assert earth["radius_m"] is None
        else:
            assert earth["radius_m"] == pytest.approx(exp_r, abs=1e-6)
        if exp_maj is None:
            assert earth["major_axis_m"] is None
            assert earth["minor_axis_m"] is None
        else:
            assert earth["major_axis_m"] == pytest.approx(exp_maj, abs=1e-6)
            assert earth["minor_axis_m"] == pytest.approx(exp_min, abs=1e-6)
        assert cf_crs_from_grid_spec(spec) is None

        if shape < 10 or c_ver >= (2, 51, 0):
            gid = eccodes.codes_new_from_message(raw)
            try:
                assert eccodes.codes_get(gid, "gridType") == "unstructured_grid"
                assert eccodes.codes_get(gid, "shapeOfTheEarth") == shape
                assert eccodes.codes_get(gid, "numberOfGridUsed") == 26
                assert eccodes.codes_get(gid, "numberOfGridInReference") == 1
                assert eccodes.codes_get(gid, "uuidOfHGrid") == uuid_hex
                for absent_key in ("earthIsOblate", "earthRadius", "earthMajorAxis", "earthMinorAxis"):
                    with pytest.raises(eccodes.KeyValueNotFoundError):
                        eccodes.codes_get(gid, absent_key)
            finally:
                eccodes.codes_release(gid)

            # Also verify an ecCodes-authored GDT 3.101 message decodes identically
            gid_ec = eccodes.codes_grib_new_from_samples("GRIB2")
            try:
                eccodes.codes_set(gid_ec, "gridDefinitionTemplateNumber", 101)
                eccodes.codes_set(gid_ec, "numberOfDataPoints", 4)
                eccodes.codes_set(gid_ec, "shapeOfTheEarth", shape)
                eccodes.codes_set(gid_ec, "numberOfGridUsed", 26)
                eccodes.codes_set(gid_ec, "numberOfGridInReference", 1)
                eccodes.codes_set(gid_ec, "uuidOfHGrid", uuid_hex)
                eccodes.codes_set_values(gid_ec, [280.0, 281.0, 282.0, 283.0])
                ec_raw = eccodes.codes_get_message(gid_ec)
            finally:
                eccodes.codes_release(gid_ec)

            ec_idx = gribx.GribIndex.from_bytes(ec_raw)
            ec_spec = ec_idx.grid_spec(0)
            assert ec_spec["earth"] == spec["earth"]
            assert ec_idx.meta_one(0)["uuidOfHGrid"] == uuid_hex
            assert ec_idx.meta_one(0)["numberOfGridUsed"] == 26


def test_unstructured_grid_number_of_grid_used_24bit_eccodes_parity() -> None:
    eccodes = pytest.importorskip("eccodes")
    import gribx

    uuid_hex = "00112233445566778899aabbccddeeff"
    vals = np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64)

    for grid_used in (26, 70_000, 16_777_215):
        raw = gribx.encode_grib2_message(
            vals,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": 4,
                "uuidOfHGrid": uuid_hex,
                "numberOfGridUsed": grid_used,
                "numberOfGridInReference": 1,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="simple",
            bits_per_value=16,
        )

        gid = eccodes.codes_new_from_message(raw)
        try:
            ec_grid_used = int(eccodes.codes_get(gid, "numberOfGridUsed"))
            ec_ref = int(eccodes.codes_get(gid, "numberOfGridInReference"))
        finally:
            eccodes.codes_release(gid)
        assert ec_grid_used == grid_used
        assert ec_ref == 1

        idx = gribx.GribIndex.from_bytes(raw)
        assert idx.metadata()[0]["numberOfGridUsed"] == grid_used
        assert idx.meta_one(0)["numberOfGridUsed"] == grid_used
        assert idx.grid_spec(0)["number_of_grid_used"] == grid_used
        assert idx.build_field_index(["numberOfGridUsed"]) == [((grid_used,), [0])]
        assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"numberOfGridUsed": grid_used})) == 1
        if grid_used >= 65_536:
            assert (
                len(
                    gribx.GribIndex.from_bytes(
                        raw, filter_by_keys={"numberOfGridUsed": grid_used & 0xFFFF}
                    )
                )
                == 0
            )

        # Also verify ecCodes-written GDT 3.101 message decodes identically in gribx
        g_ec = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(g_ec, "gridDefinitionTemplateNumber", 101)
            eccodes.codes_set(g_ec, "numberOfPoints", 4)
            eccodes.codes_set(g_ec, "numberOfGridUsed", grid_used)
            eccodes.codes_set(g_ec, "numberOfGridInReference", 1)
            eccodes.codes_set_values(g_ec, vals)
            ec_raw = bytes(eccodes.codes_get_message(g_ec))
        finally:
            eccodes.codes_release(g_ec)

        idx_ec = gribx.GribIndex.from_bytes(ec_raw)
        assert idx_ec.meta_one(0)["numberOfGridUsed"] == grid_used
        assert idx_ec.grid_spec(0)["number_of_grid_used"] == grid_used
        assert len(gribx.GribIndex.from_bytes(ec_raw, filter_by_keys={"numberOfGridUsed": grid_used})) == 1

    with pytest.raises(ValueError, match="16777215"):
        gribx.encode_grib2_message(
            vals,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": 4,
                "uuidOfHGrid": uuid_hex,
                "numberOfGridUsed": 16_777_216,
                "numberOfGridInReference": 1,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="simple",
            bits_per_value=16,
        )


def test_cf_crs_mercator_does_not_map_orientation_to_central_meridian() -> None:
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    crs = cf_crs_from_grid_spec(
        {
            "grid_type": "mercator",
            "lad": 20.0,
            "orientation_of_grid": 15.0,
            "earth": {"is_oblate": False, "radius_m": 6371229.0},
        }
    )
    assert crs is not None
    assert crs["grid_mapping_name"] == "mercator"
    assert crs["standard_parallel"] == 20.0
    assert crs["longitude_of_projection_origin"] == 0.0

    raw = gribx.encode_grib2_message(
        np.zeros((3, 4), dtype=np.float64),
        {
            "gridType": "mercator",
            "Ni": 4,
            "Nj": 3,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "latitudeOfLastGridPointInDegrees": 11.0,
            "longitudeOfLastGridPointInDegrees": 1.5,
            "LaDInDegrees": 20.0,
            "orientationOfTheGridInDegrees": 15.0,
            "DxInMetres": 50000.0,
            "DyInMetres": 50000.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    spec = gribx.GribIndex.from_bytes(raw).grid_spec(0)
    assert spec["orientation_of_grid"] == pytest.approx(15.0)
    crs_encoded = cf_crs_from_grid_spec(spec)
    assert crs_encoded is not None
    assert crs_encoded["longitude_of_projection_origin"] == 0.0


def test_transverse_mercator_and_space_view_eccodes_metadata_parity() -> None:
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # GDT 3.12 Transverse Mercator
    raw_tm = gribx.encode_grib2_message(
        np.zeros((3, 4), dtype=np.float64),
        {
            "gridType": "transverse_mercator",
            "Ni": 4,
            "Nj": 3,
            "latitudeOfReferencePointInDegrees": 12.5,
            "longitudeOfReferencePointInDegrees": 9.0,
            "scaleFactorAtReferencePoint": 0.9996,
            "XRInMetres": 500000.0,
            "YRInMetres": 0.0,
            "DiInMetres": 10000.0,
            "DjInMetres": 10000.0,
            "X1InGridLengths": 4800.0,
            "Y1InGridLengths": 52000.0,
            "X2InGridLengths": 4830.0,
            "Y2InGridLengths": 52020.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    idx_tm = gribx.GribIndex.from_bytes(raw_tm)
    m_tm = idx_tm.metadata()[0]
    gid_tm = eccodes.codes_new_from_message(raw_tm)
    try:
        for k in (
            "latitudeOfReferencePointInDegrees",
            "longitudeOfReferencePointInDegrees",
            "DiInMetres",
            "DjInMetres",
            "X1InGridLengths",
            "Y1InGridLengths",
            "X2InGridLengths",
            "Y2InGridLengths",
            "XRInMetres",
            "YRInMetres",
        ):
            assert m_tm[k] == pytest.approx(eccodes.codes_get(gid_tm, k), rel=1e-6), k
        for absent in (
            "X1InMetres",
            "Y1InMetres",
            "X2InMetres",
            "Y2InMetres",
            "DxInMetres",
            "DyInMetres",
            "latitudeOfFirstGridPointInDegrees",
            "longitudeOfFirstGridPointInDegrees",
        ):
            assert absent not in m_tm, absent
        ec_lar = eccodes.codes_get(gid_tm, "LaR")
        ec_lor = eccodes.codes_get(gid_tm, "LoR")
    finally:
        eccodes.codes_release(gid_tm)

    assert len(gribx.GribIndex.from_bytes(raw_tm, filter_by_keys={"X1InGridLengths": 4800.0})) == 1
    assert len(gribx.GribIndex.from_bytes(raw_tm, filter_by_keys={"LaR": ec_lar, "LoR": ec_lor})) == 1
    spec_tm = idx_tm.grid_spec(0)
    assert spec_tm["lat0"] == pytest.approx(12.5)
    assert spec_tm["lon0"] == pytest.approx(9.0)
    assert spec_tm["di_m"] == pytest.approx(10000.0)
    assert spec_tm["x1"] == pytest.approx(4800.0)

    # GDT 3.90 Space View
    raw_sv = gribx.encode_grib2_message(
        np.zeros((4, 4), dtype=np.float64),
        {
            "gridType": "space_view",
            "Nx": 4,
            "Ny": 4,
            "latitudeOfSubSatellitePointInDegrees": 1.5,
            "longitudeOfSubSatellitePointInDegrees": 10.0,
            "dx": 3600,
            "dy": 3600,
            "XpInGridLengths": 1.5,
            "YpInGridLengths": 1.5,
            "NrInRadiusOfEarth": 6.610839,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    idx_sv = gribx.GribIndex.from_bytes(raw_sv)
    m_sv = idx_sv.metadata()[0]
    gid_sv = eccodes.codes_new_from_message(raw_sv)
    try:
        for k in (
            "latitudeOfSubSatellitePointInDegrees",
            "longitudeOfSubSatellitePointInDegrees",
            "dx",
            "dy",
            "XpInGridLengths",
            "YpInGridLengths",
        ):
            assert m_sv[k] == pytest.approx(eccodes.codes_get(gid_sv, k), rel=1e-6), k
        for absent in (
            "DxInMetres",
            "DyInMetres",
            "latitudeOfFirstGridPointInDegrees",
            "longitudeOfFirstGridPointInDegrees",
        ):
            assert absent not in m_sv, absent
    finally:
        eccodes.codes_release(gid_sv)

    assert len(gribx.GribIndex.from_bytes(raw_sv, filter_by_keys={"dx": 3600, "dy": 3600})) == 1
    assert (
        len(
            gribx.GribIndex.from_bytes(
                raw_sv, filter_by_keys={"latitudeOfSubSatellitePointInDegrees": 1.5}
            )
        )
        == 1
    )
    spec_sv = idx_sv.grid_spec(0)
    assert spec_sv["lap"] == pytest.approx(1.5)
    assert spec_sv["lop"] == pytest.approx(10.0)
    assert spec_sv["dx"] == 3600
    assert spec_sv["dy"] == 3600


def test_top_level_and_bottom_level_pushdown_and_eccodes_parity() -> None:
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # 1. GRIB2 surface, isobaricInhPa, isobaricLayer, and depthBelowLandLayer
    m_sfc = gribx.encode_grib2_message(
        np.zeros((2, 2), dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    m_pl = gribx.encode_grib2_message(
        np.zeros((2, 2), dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    m_soil_a = gribx.encode_grib2_message(
        np.zeros((2, 2), dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "shortName": "stl1",
            "typeOfLevel": "depthBelowLandLayer",
            "topLevel": 0.07,
            "bottomLevel": 0.28,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    m_soil_b = gribx.encode_grib2_message(
        np.zeros((2, 2), dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "shortName": "stl1",
            "typeOfLevel": "depthBelowLandLayer",
            "topLevel": 0.07,
            "bottomLevel": 1.0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )

    # Compare each message against ecCodes double values
    for msg, exp_top, exp_bot in (
        (m_sfc, 0.0, 0.0),
        (m_pl, 500.0, 500.0),
        (m_soil_a, 0.07, 0.28),
        (m_soil_b, 0.07, 1.0),
    ):
        gid = eccodes.codes_new_from_message(msg)
        try:
            assert eccodes.codes_get_double(gid, "topLevel") == pytest.approx(exp_top, abs=1e-6)
            assert eccodes.codes_get_double(gid, "bottomLevel") == pytest.approx(exp_bot, abs=1e-6)
        finally:
            eccodes.codes_release(gid)

    bundle = m_sfc + m_pl + m_soil_a + m_soil_b
    idx = gribx.GribIndex.from_bytes(bundle)
    metas = idx.metadata()
    assert [(m["topLevel"], m["bottomLevel"]) for m in metas] == [
        (0.0, 0.0),
        (500.0, 500.0),
        pytest.approx((0.07, 0.28)),
        pytest.approx((0.07, 1.0)),
    ]
    assert idx.meta_one(2)["bottomLevel"] == pytest.approx(0.28)
    field_index = idx.build_field_index(["topLevel", "bottomLevel"])
    assert len(field_index) == 4
    assert field_index[0] == ((0.0, 0.0), [0])
    assert field_index[1] == ((500.0, 500.0), [1])
    assert field_index[2][0] == pytest.approx((0.07, 0.28)) and field_index[2][1] == [2]
    assert field_index[3][0] == pytest.approx((0.07, 1.0)) and field_index[3][1] == [3]

    # Filter pushdown on topLevel & bottomLevel
    idx_f1 = gribx.GribIndex.from_bytes(
        bundle, filter_by_keys={"typeOfLevel": "depthBelowLandLayer", "bottomLevel": 0.28}
    )
    assert len(idx_f1) == 1
    assert idx_f1.meta_one(0)["bottomLevel"] == pytest.approx(0.28)

    idx_f2 = gribx.GribIndex.from_bytes(bundle, filter_by_keys={"topLevel:int": 500})
    assert len(idx_f2) == 1
    assert idx_f2.meta_one(0)["level"] == 500.0

    # 2. GRIB1 split-level layer (indicator 112: depthBelowLandLayer)
    g1 = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        eccodes.codes_set(g1, "indicatorOfTypeOfLevel", 112)
        eccodes.codes_set(g1, "topLevel", 7)
        eccodes.codes_set(g1, "bottomLevel", 28)
        raw_g1 = bytes(eccodes.codes_get_message(g1))
    finally:
        eccodes.codes_release(g1)

    idx_g1 = gribx.GribIndex.from_bytes(raw_g1)
    assert idx_g1.metadata()[0]["topLevel"] == 7.0
    assert idx_g1.metadata()[0]["bottomLevel"] == 28.0
    assert len(gribx.GribIndex.from_bytes(raw_g1, filter_by_keys={"topLevel": 7, "bottomLevel": 28})) == 1
    assert len(gribx.GribIndex.from_bytes(raw_g1, filter_by_keys={"bottomLevel": 99})) == 0
