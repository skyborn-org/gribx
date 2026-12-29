"""End-to-end integration tests for Projections, Extra Codecs, Extended PDTs, and GRIB1/Bundling."""

from __future__ import annotations

import struct
import sys

import numpy as np
import pytest
import xarray as xr

sys.dont_write_bytecode = True


def _eccodes_decode(raw: bytes) -> tuple[dict[str, object], np.ndarray]:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        info = {
            "edition": int(eccodes.codes_get(gid, "edition")),
            "gridType": str(eccodes.codes_get(gid, "gridType")),
            "packingType": str(eccodes.codes_get(gid, "packingType")),
            "shortName": str(eccodes.codes_get(gid, "shortName")),
            "latitudes": eccodes.codes_get_array(gid, "latitudes") if info_has_coords(eccodes, gid) else None,
            "longitudes": eccodes.codes_get_array(gid, "longitudes")
            if info_has_coords(eccodes, gid)
            else None,
        }
        vals = eccodes.codes_get_values(gid)
        miss = float(eccodes.codes_get(gid, "missingValue"))
        vals = np.where(vals == miss, np.nan, vals)
        return info, vals
    finally:
        eccodes.codes_release(gid)


def info_has_coords(eccodes: object, gid: int) -> bool:
    gt = str(eccodes.codes_get(gid, "gridType"))
    return gt not in ("sh", "unstructured_grid", "albers", "transverse_mercator")


def test_projections_laea_albers_spaceview_tm_unstructured_stretched_roundtrip(tmp_path):
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # 1. LAEA (3.140), Albers (3.31), Transverse Mercator (3.12), Stretched-Rotated LL (3.3), Stretched GG (3.42)
    cases = [
        (
            {
                "gridType": "lambert_azimuthal_equal_area",
                "Nx": 4,
                "Ny": 3,
                "latitudeOfFirstGridPointInDegrees": 45.0,
                "longitudeOfFirstGridPointInDegrees": 5.0,
                "standardParallelInDegrees": 52.0,
                "centralLongitudeInDegrees": 10.0,
                "DxInMetres": 25000.0,
                "DyInMetres": 25000.0,
                "shortName": "t",
                "dataDate": 20240601,
                "dataTime": 0,
            },
            (3, 4),
            True,
        ),
        (
            {
                "gridType": "albers",
                "Nx": 4,
                "Ny": 3,
                "latitudeOfFirstGridPointInDegrees": 30.0,
                "longitudeOfFirstGridPointInDegrees": 250.0,
                "LaDInDegrees": 35.0,
                "LoVInDegrees": 265.0,
                "Latin1InDegrees": 29.5,
                "Latin2InDegrees": 45.5,
                "DxInMetres": 30000.0,
                "DyInMetres": 30000.0,
                "shortName": "t",
                "dataDate": 20240601,
                "dataTime": 0,
            },
            (3, 4),
            True,
        ),
        (
            {
                "gridType": "transverse_mercator",
                "Ni": 4,
                "Nj": 3,
                "latitudeOfReferencePointInDegrees": 0.0,
                "longitudeOfReferencePointInDegrees": 9.0,
                "scaleFactorAtReferencePoint": 0.9996,
                "XRInMetres": 500000.0,
                "YRInMetres": 0.0,
                "DiInMetres": 10000.0,
                "DjInMetres": 10000.0,
                "X1InMetres": 480000.0,
                "Y1InMetres": 5200000.0,
                "X2InMetres": 510000.0,
                "Y2InMetres": 5220000.0,
                "shortName": "t",
                "dataDate": 20240601,
                "dataTime": 0,
            },
            (3, 4),
            True,
        ),
        (
            {
                "gridType": "stretched_rotated_ll",
                "Nx": 4,
                "Ny": 3,
                "latitudeOfFirstGridPointInDegrees": 10.0,
                "latitudeOfLastGridPointInDegrees": -10.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 30.0,
                "latitudeOfSouthernPoleInDegrees": -35.0,
                "longitudeOfSouthernPoleInDegrees": 15.0,
                "angleOfRotationInDegrees": 5.0,
                "stretchingFactor": 2.0,
                "latitudeOfStretchingPoleInDegrees": 80.0,
                "longitudeOfStretchingPoleInDegrees": 20.0,
                "shortName": "t",
                "dataDate": 20240601,
                "dataTime": 0,
            },
            (3, 4),
            False,
        ),
        (
            {
                "gridType": "stretched_gg",
                "Nx": 4,
                "Ny": 4,
                "N": 2,
                "stretchingFactor": 1.8,
                "latitudeOfStretchingPoleInDegrees": 85.0,
                "longitudeOfStretchingPoleInDegrees": 10.0,
                "shortName": "t",
                "dataDate": 20240601,
                "dataTime": 0,
            },
            (4, 4),
            False,
        ),
    ]

    for meta, shape, verify_eccodes_coords in cases:
        vals = np.linspace(260.0, 295.0, int(np.prod(shape)), dtype=np.float64).reshape(shape)
        raw = gribx.encode_grib2(vals, **meta)
        idx = gribx.GribIndex.from_bytes(raw)
        m = idx.meta_one(0)
        assert m["gridType"] == meta["gridType"]
        coords = idx.grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == shape
        decoded = idx.decode_one(0, dtype="float64").reshape(shape)
        np.testing.assert_allclose(decoded, vals, rtol=0.0, atol=1e-2)

        if verify_eccodes_coords:
            ec_info, ec_vals = _eccodes_decode(raw)
            assert ec_info["gridType"] == meta["gridType"]
            np.testing.assert_allclose(ec_vals.reshape(shape), vals, rtol=0.0, atol=1e-2)
            # Note: ecCodes 2.50.0 lacks a built-in iterator for GDT 3.31 (Albers) and 3.12 (Transverse Mercator).
            if meta["gridType"] == "lambert_azimuthal_equal_area":
                np.testing.assert_allclose(
                    coords["latitudes"].ravel(), ec_info["latitudes"], rtol=0.0, atol=1e-4
                )
                np.testing.assert_allclose(
                    coords["longitudes"].ravel(), ec_info["longitudes"], rtol=0.0, atol=1e-4
                )

    # 2. Space View (3.90) with off-disk NaNs
    sv_vals = np.linspace(210.0, 290.0, 16, dtype=np.float64).reshape(4, 4)
    sv_raw = gribx.encode_grib2(
        sv_vals,
        gridType="space_view",
        Nx=4,
        Ny=4,
        LapInDegrees=0.0,
        LopInDegrees=0.0,
        dx=3600,
        dy=3600,
        XpInGridLengths=1.5,
        YpInGridLengths=1.5,
        NrInRadiusOfEarth=6.610839,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    sv_idx = gribx.GribIndex.from_bytes(sv_raw)
    assert sv_idx.meta_one(0)["gridType"] == "space_view"
    sv_coords = sv_idx.grid_coordinates(0)
    assert np.all(np.isfinite(sv_coords["latitudes"]))
    sv_ec, sv_ec_vals = _eccodes_decode(sv_raw)
    assert sv_ec["gridType"] == "space_view"
    np.testing.assert_allclose(sv_ec_vals.reshape(4, 4), sv_vals, rtol=0.0, atol=1e-2)

    # 3. Unstructured Grid (3.101) round-trip via Dataset + to_grib + open_dataset
    test_uuid = "12345678-9abc-def0-1234-56789abcdef0"
    u_vals = np.array([270.1, 275.2, 280.3, 285.4, 290.5], dtype=np.float64)
    ds_u = xr.Dataset(
        {
            "t": xr.DataArray(
                u_vals,
                dims=("values",),
                attrs={
                    "GRIB_gridType": "unstructured_grid",
                    "GRIB_uuidOfHGrid": test_uuid,
                    "GRIB_numberOfGridUsed": 26,
                    "GRIB_numberOfGridInReference": 1,
                },
            )
        },
        attrs={"GRIB_dataDate": 20240601, "GRIB_dataTime": 0},
    )
    u_path = tmp_path / "unstructured.grib2"
    gribx.to_grib(ds_u, u_path, no_warn=True)
    idx_u = gribx.GribIndex.open(str(u_path))
    mu = idx_u.meta_one(0)
    expected_uuid_hex = test_uuid.replace("-", "")
    assert mu["gridType"] == "unstructured_grid"
    assert mu["uuidOfHGrid"] == expected_uuid_hex
    assert mu["numberOfGridUsed"] == 26
    assert idx_u.build_field_index(["uuidOfHGrid"]) == [((expected_uuid_hex,), [0])]

    gid = eccodes.codes_new_from_message(u_path.read_bytes())
    try:
        assert eccodes.codes_get(gid, "gridType") == "unstructured_grid"
        assert eccodes.codes_get(gid, "uuidOfHGrid") == expected_uuid_hex
    finally:
        eccodes.codes_release(gid)

    ds_u_read = xr.open_dataset(u_path, engine="gribx")
    try:
        np.testing.assert_allclose(ds_u_read["t"].values, u_vals, rtol=0.0, atol=1e-2)
    finally:
        ds_u_read.close()


def test_extra_codecs_spectral_log_rle_and_grib1_matrix(tmp_path):
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # 1. Template 5.50 (spectral_simple) & 5.51 (spectral_complex)
    j = 8
    n_spec = (j + 1) * (j + 2)
    rng = np.random.default_rng(7)
    spec_vals = (rng.standard_normal(n_spec) * 10.0).astype(np.float64)
    spec_vals[0] = 280.5
    spec_vals[1 : 2 * (j + 1) : 2] = 0.0

    for packing, expected_pt in [
        ("spectral_simple", "spectral_simple"),
        ("spectral_complex", "spectral_complex"),
    ]:
        raw = gribx.encode_grib2(
            spec_vals,
            gridType="sh",
            J=j,
            K=j,
            M=j,
            packing=packing,
            bits_per_value=16,
            shortName="t",
            dataDate=20240601,
            dataTime=0,
        )
        idx = gribx.GribIndex.from_bytes(raw)
        assert idx.meta_one(0)["packingType"] == expected_pt
        dec = idx.decode_one(0, dtype="float64")
        ec_info, ec_vals = _eccodes_decode(raw)
        assert ec_info["packingType"] == expected_pt
        np.testing.assert_allclose(dec, ec_vals, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(dec, spec_vals, rtol=0.0, atol=5e-2)

    # 2. Template 5.61 (grid_simple_log_preprocessing)
    pos_vals = np.exp(np.linspace(-2.0, 3.0, 24)).reshape(4, 6)
    pos_vals[1, 2] = np.nan
    raw_log = gribx.encode_grib2(
        pos_vals,
        packing="log_simple",
        bits_per_value=16,
        preProcessingParameter=0.1,
        latitudeOfFirstGridPointInDegrees=30.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=50.0,
        shortName="q",
        dataDate=20240601,
        dataTime=0,
    )
    idx_log = gribx.GribIndex.from_bytes(raw_log)
    assert idx_log.meta_one(0)["packingType"] == "grid_simple_log_preprocessing"
    dec_log = idx_log.decode_one(0, dtype="float64").reshape(4, 6)
    ec_log, ec_log_vals = _eccodes_decode(raw_log)
    assert ec_log["packingType"] == "grid_simple_log_preprocessing"
    np.testing.assert_allclose(dec_log, ec_log_vals.reshape(4, 6), rtol=0.0, atol=1e-7, equal_nan=True)
    np.testing.assert_allclose(dec_log, pos_vals, rtol=5e-4, atol=1e-3, equal_nan=True)

    # 3. Template 5.200 (grid_run_length) via to_grib + compression check
    cat = np.zeros((20, 20), dtype=np.float64)
    cat[2:8, 2:10] = 1.0
    cat[10:18, 5:16] = 3.0
    cat[0, 0] = np.nan
    ds_cat = xr.Dataset(
        {
            "t": xr.DataArray(
                cat,
                dims=("latitude", "longitude"),
                coords={
                    "latitude": np.linspace(20.0, 1.0, 20),
                    "longitude": np.linspace(0.0, 19.0, 20),
                },
            )
        },
        attrs={"GRIB_dataDate": 20240601, "GRIB_dataTime": 0},
    )
    rle_path = tmp_path / "rle.grib2"
    simple_path = tmp_path / "simple.grib2"
    gribx.to_grib(ds_cat, rle_path, packing="run_length", bits_per_value=8, decimal_scale_factor=0)
    gribx.to_grib(ds_cat, simple_path, packing="simple", bits_per_value=16)
    assert rle_path.stat().st_size < simple_path.stat().st_size

    rle_bytes = rle_path.read_bytes()
    idx_rle = gribx.GribIndex.from_bytes(rle_bytes)
    assert idx_rle.meta_one(0)["packingType"] == "grid_run_length"
    ec_rle, ec_rle_vals = _eccodes_decode(rle_bytes)
    assert ec_rle["packingType"] == "grid_run_length"
    np.testing.assert_allclose(
        idx_rle.decode_one(0, dtype="float64").reshape(20, 20),
        ec_rle_vals.reshape(20, 20),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        idx_rle.decode_one(0, dtype="float64").reshape(20, 20),
        cat,
        equal_nan=True,
    )

    # 4. GRIB1 grid_simple_matrix decode against ecCodes
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        eccodes.codes_set(gid, "Ni", 2)
        eccodes.codes_set(gid, "Nj", 2)
        eccodes.codes_set(gid, "bitsPerValue", 8)
        eccodes.codes_set_values(gid, [10.0, 20.0, 30.0, 40.0])
        base = bytearray(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)
    # Build minimal valid GRIB1 grid_simple_matrix Section 4 (flag 0x10, 24-byte header + 4x 8-bit vals)
    s1_len = int.from_bytes(base[8:11], "big")
    s2_off = 8 + s1_len
    s2_len = int.from_bytes(base[s2_off : s2_off + 3], "big")
    s4_off = s2_off + s2_len
    sec4 = bytearray(24 + 4)
    sec4[0:3] = len(sec4).to_bytes(3, "big")
    sec4[3] = 0x10
    sec4[4:6] = (0).to_bytes(2, "big")
    sec4[6:10] = struct.pack(">I", 0)
    sec4[10] = 8
    sec4[11:13] = (25).to_bytes(2, "big")
    sec4[14:16] = (1).to_bytes(2, "big")
    sec4[16:18] = (1).to_bytes(2, "big")
    sec4[24:28] = bytes([1, 2, 3, 4])
    mat_msg = bytearray(base[:s4_off]) + sec4 + b"7777"
    mat_msg[4:7] = len(mat_msg).to_bytes(3, "big")
    idx_mat = gribx.GribIndex.from_bytes(bytes(mat_msg))
    assert idx_mat.meta_one(0)["packingType"] == "grid_simple_matrix"
    np.testing.assert_allclose(idx_mat.decode_one(0, dtype="float64"), [1.0, 2.0, 3.0, 4.0])


def test_extended_pdts_satellite_and_dual_layers():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    vals = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    common = dict(
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        dataDate=20240601,
        dataTime=0,
    )

    # 1. Dual surface layer + Extended PDTs (4.2, 4.5, 4.6, 4.40, 4.44, 4.48)
    raw_layer = gribx.encode_grib2(
        vals,
        shortName="t",
        typeOfLevel="depthBelowLandLayer",
        topLevel=0.07,
        bottomLevel=0.28,
        **common,
    )
    gid = eccodes.codes_new_from_message(raw_layer)
    try:
        assert eccodes.codes_get(gid, "typeOfLevel") == "depthBelowLandLayer"
        assert eccodes.codes_get_long(gid, "typeOfFirstFixedSurface") == 106
        assert eccodes.codes_get_long(gid, "scaleFactorOfFirstFixedSurface") == 2
        assert eccodes.codes_get_long(gid, "scaledValueOfFirstFixedSurface") == 7
        assert eccodes.codes_get_long(gid, "typeOfSecondFixedSurface") == 106
        assert eccodes.codes_get_long(gid, "scaleFactorOfSecondFixedSurface") == 2
        assert eccodes.codes_get_long(gid, "scaledValueOfSecondFixedSurface") == 28
    finally:
        eccodes.codes_release(gid)

    raw_iso_layer = gribx.encode_grib2(
        vals,
        shortName="t",
        typeOfLevel="isobaricLayer",
        topLevel=500,
        bottomLevel=850,
        **common,
    )
    gid = eccodes.codes_new_from_message(raw_iso_layer)
    try:
        assert eccodes.codes_get(gid, "typeOfLevel") == "isobaricLayer"
        assert eccodes.codes_get(gid, "topLevel") == 500
        assert eccodes.codes_get(gid, "bottomLevel") == 850
    finally:
        eccodes.codes_release(gid)

    raw_aerosol = gribx.encode_grib2(
        vals,
        discipline=0,
        parameterCategory=20,
        parameterNumber=0,
        productDefinitionTemplateNumber=44,
        aerosolType=62000,
        typeOfSizeInterval=2,
        firstSize=1e-6,
        secondSize=2.5e-6,
        startStep=12,
        typeOfLevel="surface",
        **common,
    )
    idx_aer = gribx.GribIndex.from_bytes(raw_aerosol)
    assert idx_aer.meta_one(0)["startStep"] == 12
    assert idx_aer.meta_one(0)["typeOfLevel"] == "surface"
    gid = eccodes.codes_new_from_message(raw_aerosol)
    try:
        assert eccodes.codes_get(gid, "productDefinitionTemplateNumber") == 44
        assert eccodes.codes_get(gid, "aerosolType") == 62000
        assert eccodes.codes_get(gid, "forecastTime") == 12
    finally:
        eccodes.codes_release(gid)

    raw_prob = gribx.encode_grib2(
        vals,
        shortName="t",
        productDefinitionTemplateNumber=9,
        forecastProbabilityNumber=1,
        totalNumberOfForecastProbabilities=2,
        probabilityType=2,
        lowerLimit=273.15,
        upperLimit=300.0,
        stepType="accum",
        startStep=0,
        endStep=6,
        **common,
    )
    gid = eccodes.codes_new_from_message(raw_prob)
    try:
        assert eccodes.codes_get(gid, "productDefinitionTemplateNumber") == 9
        assert eccodes.codes_get(gid, "probabilityType") == 2
    finally:
        eccodes.codes_release(gid)

    # 2. Read PDT 4.32 satellite metadata from ecCodes-encoded message
    gid_sat = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid_sat, "Ni", 2)
        eccodes.codes_set(gid_sat, "Nj", 2)
        eccodes.codes_set(gid_sat, "productDefinitionTemplateNumber", 32)
        eccodes.codes_set(gid_sat, "NB", 1)
        eccodes.codes_set(gid_sat, "satelliteSeries", 333)
        eccodes.codes_set(gid_sat, "satelliteNumber", 72)
        eccodes.codes_set(gid_sat, "instrumentType", 207)
        eccodes.codes_set(gid_sat, "scaleFactorOfCentralWaveNumber", 0)
        eccodes.codes_set(gid_sat, "scaledValueOfCentralWaveNumber", 92593)
        eccodes.codes_set_values(gid_sat, vals.ravel())
        sat_bytes = bytes(eccodes.codes_get_message(gid_sat))
    finally:
        eccodes.codes_release(gid_sat)
    idx_sat = gribx.GribIndex.from_bytes(sat_bytes)
    ms = idx_sat.meta_one(0)
    assert ms["satelliteSeries"] == 333
    assert ms["satelliteNumber"] == 72
    assert ms["instrumentType"] == 207
    assert ms["NB"] == 1
    assert ms["centralWavelengthInMicrometres"] == pytest.approx(10.8, abs=1e-2)
    assert idx_sat.build_field_index(["satelliteSeries", "instrumentType"]) == [((333, 207), [0])]


def test_grib1_writer_and_grib2_bundling_roundtrip(tmp_path):
    eccodes = pytest.importorskip("eccodes")
    import gribx

    lats = np.array([30.0, 20.0, 10.0], dtype=np.float64)
    lons = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    t = np.linspace(265.0, 298.0, 12, dtype=np.float64).reshape(3, 4)
    t[1, 2] = np.nan
    z = np.linspace(54000.0, 56000.0, 12, dtype=np.float64).reshape(3, 4)

    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t, dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons}
            ),
            "z": xr.DataArray(
                z, dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons}
            ),
        },
        attrs={"GRIB_dataDate": 20240601, "GRIB_dataTime": 1200, "GRIB_typeOfLevel": "isobaricInhPa"},
    )
    ds["t"].attrs["GRIB_level"] = 500
    ds["z"].attrs["GRIB_level"] = 500

    # 1. GRIB1 export via to_grib(..., edition=1)
    g1_path = tmp_path / "out.grib1"
    gribx.to_grib(ds, g1_path, edition=1, bits_per_value=16)
    idx_g1 = gribx.GribIndex.open(str(g1_path))
    assert len(idx_g1) == 2
    assert idx_g1.meta_one(0)["edition"] == 1
    assert idx_g1.meta_one(0)["shortName"] == "t"
    assert idx_g1.meta_one(1)["shortName"] == "z"
    ds_g1 = xr.open_dataset(g1_path, engine="gribx")
    try:
        np.testing.assert_allclose(ds_g1["t"].values, t, rtol=0.0, atol=1e-2, equal_nan=True)
        np.testing.assert_allclose(ds_g1["z"].values, z, rtol=0.0, atol=0.5)
    finally:
        ds_g1.close()

    with open(g1_path, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        try:
            assert eccodes.codes_get(gid, "edition") == 1
            assert eccodes.codes_get(gid, "shortName") == "t"
        finally:
            eccodes.codes_release(gid)

    # 2. GRIB2 multi-submessage bundling via to_grib(..., bundle_submessages=True)
    b_path = tmp_path / "bundled.grib2"
    gribx.to_grib(ds, b_path, packing="complex_spatial", bundle_submessages=True)
    b_bytes = b_path.read_bytes()
    assert b_bytes.count(b"GRIB") == 1
    assert b_bytes.count(b"7777") == 1

    idx_b = gribx.GribIndex.open(str(b_path))
    assert len(idx_b) == 2
    assert idx_b.meta_one(0)["subIndex"] == 0
    assert idx_b.meta_one(1)["subIndex"] == 1
    assert idx_b.meta_one(0)["msgOffset"] == idx_b.meta_one(1)["msgOffset"] == 0

    ds_b = xr.open_dataset(b_path, engine="gribx")
    try:
        np.testing.assert_allclose(ds_b["t"].values, t, rtol=0.0, atol=1e-2, equal_nan=True)
        np.testing.assert_allclose(ds_b["z"].values, z, rtol=0.0, atol=0.5)
    finally:
        ds_b.close()

    # 3. Direct bundle_grib2_messages + encode_grib1_message exports
    m1 = gribx.encode_grib2(
        z,
        shortName="z",
        Ny=3,
        Nx=4,
        latitudeOfFirstGridPointInDegrees=30.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=100.0,
        longitudeOfLastGridPointInDegrees=130.0,
        dataDate=20240601,
        dataTime=1200,
    )
    m2 = gribx.encode_grib2(
        z * 1.1,
        shortName="t",
        Ny=3,
        Nx=4,
        latitudeOfFirstGridPointInDegrees=30.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=100.0,
        longitudeOfLastGridPointInDegrees=130.0,
        dataDate=20240601,
        dataTime=1200,
    )
    bundled_raw = gribx.bundle_grib2_messages([m1, m2])
    assert bundled_raw.count(b"GRIB") == 1
    assert len(gribx.GribIndex.from_bytes(bundled_raw)) == 2

    g1_raw = gribx.encode_grib1_message(
        z.ravel(),
        {
            "shortName": "z",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "Ny": 3,
            "Nx": 4,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "latitudeOfLastGridPointInDegrees": 10.0,
            "longitudeOfFirstGridPointInDegrees": 100.0,
            "longitudeOfLastGridPointInDegrees": 130.0,
            "dataDate": 20240601,
            "dataTime": 1200,
        },
    )
    assert g1_raw[:4] == b"GRIB" and g1_raw[7] == 1


def test_bytesio_context_manager_mutable_memoryview_isolation_and_grib1_float_levels(tmp_path):
    import io
    import gribx

    lats = np.array([30.0, 20.0, 10.0], dtype=np.float64)
    lons = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    t_levels = np.stack(
        [
            np.linspace(255.0, 270.0, 12).reshape(3, 4),
            np.linspace(275.0, 290.0, 12).reshape(3, 4),
        ]
    )
    ds_g2 = xr.Dataset(
        {
            "t": xr.DataArray(
                t_levels,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={
                    "isobaricInhPa": np.array([850.0, 500.0], dtype=np.float64),
                    "latitude": lats,
                    "longitude": lons,
                },
            )
        },
        attrs={"GRIB_dataDate": 20240601, "GRIB_dataTime": 1200},
    )
    g2_path = tmp_path / "src_g2.grib2"
    gribx.to_grib(ds_g2, g2_path)
    raw = g2_path.read_bytes()

    # 1. `with io.BytesIO(...)` context manager exits cleanly (no BufferError) + seek offset respected
    with io.BytesIO(raw) as bio:
        ds_mem = gribx.open_dataset(bio)
        ds_xr = xr.open_dataset(bio, engine="gribx")
        np.testing.assert_allclose(ds_mem["t"].values, t_levels, rtol=0.0, atol=1e-2)
        np.testing.assert_allclose(ds_xr["t"].values, t_levels, rtol=0.0, atol=1e-2)
        ds_mem.close()
        ds_xr.close()

    with io.BytesIO(b"JUNK_PREFIX" + raw) as bio_seek:
        bio_seek.seek(11)
        assert gribx.GribxBackendEntrypoint().guess_can_open(bio_seek) is True
        ds_seek = gribx.open_dataset(bio_seek)
        np.testing.assert_allclose(ds_seek["t"].values, t_levels, rtol=0.0, atol=1e-2)
        ds_seek.close()
    assert gribx.GribxBackendEntrypoint().guess_can_open(bio_seek) is False

    # 2. Mutable bytearray / memoryview(bytearray) / .toreadonly() must isolate against subsequent mutation
    ba = bytearray(raw)
    idx_mv = gribx.GribIndex.from_bytes(memoryview(ba))
    idx_ro = gribx.GribIndex.from_bytes(memoryview(ba).toreadonly())
    idx_ro_bytes = gribx.GribIndex.from_bytes(memoryview(raw))
    expected_0 = idx_mv.decode_one(0, dtype="float64")
    ba[:] = b"\x00" * len(ba)
    np.testing.assert_allclose(idx_mv.decode_one(0, dtype="float64"), expected_0)
    np.testing.assert_allclose(idx_ro.decode_one(0, dtype="float64"), expected_0)
    np.testing.assert_allclose(idx_ro_bytes.decode_one(0, dtype="float64"), expected_0)

    # 3. open_dataset -> to_grib(edition=1) with float64 level coordinates (500.0, 850.0, 0.0)
    ds_opened = gribx.open_dataset(g2_path)
    assert ds_opened["isobaricInhPa"].dtype == np.float64
    g1_out = tmp_path / "roundtrip_g1.grib1"
    gribx.to_grib(ds_opened, g1_out, edition=1)
    ds_opened.close()

    ds_g1_read = gribx.open_dataset(g1_out)
    try:
        np.testing.assert_allclose(ds_g1_read["t"].values, t_levels, rtol=0.0, atol=1e-2)
        np.testing.assert_allclose(ds_g1_read["isobaricInhPa"].values, [850.0, 500.0])
    finally:
        ds_g1_read.close()

    with pytest.raises(ValueError, match="finite whole integer"):
        gribx.encode_grib1_message(
            t_levels[0].ravel(),
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500.5,
                "Ny": 3,
                "Nx": 4,
                "latitudeOfFirstGridPointInDegrees": 30.0,
                "latitudeOfLastGridPointInDegrees": 10.0,
                "longitudeOfFirstGridPointInDegrees": 100.0,
                "longitudeOfLastGridPointInDegrees": 130.0,
            },
        )
