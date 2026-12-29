"""Parity tests for extended GRIB2/GRIB1 grids against ecCodes 2.50.0."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _synth_grib2(
    gdt: int,
    *,
    sample: str = "GRIB2",
    values: np.ndarray | None = None,
    int_keys: dict[str, int] | None = None,
    float_keys: dict[str, float] | None = None,
    array_keys: dict[str, list[int]] | None = None,
) -> bytes:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples(sample)
    try:
        eccodes.codes_set(gid, "gridDefinitionTemplateNumber", gdt)
        if int_keys:
            for k, v in int_keys.items():
                eccodes.codes_set(gid, k, v)
        if float_keys:
            for k, v in float_keys.items():
                eccodes.codes_set(gid, k, v)
        if array_keys:
            for k, v in array_keys.items():
                eccodes.codes_set_array(gid, k, v)
        if values is not None:
            eccodes.codes_set(gid, "packingType", "grid_simple")
            eccodes.codes_set(gid, "bitsPerValue", 16)
            eccodes.codes_set_values(gid, np.asarray(values, dtype=np.float64))
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _synth_grib1(
    drt: int,
    centre: int,
    *,
    values: np.ndarray | None = None,
    int_keys: dict[str, int] | None = None,
    float_keys: dict[str, float] | None = None,
) -> bytes:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples("GRIB1")
    try:
        eccodes.codes_set(gid, "centre", centre)
        eccodes.codes_set(gid, "dataRepresentationType", drt)
        if int_keys:
            for k, v in int_keys.items():
                eccodes.codes_set(gid, k, v)
        if float_keys:
            for k, v in float_keys.items():
                eccodes.codes_set(gid, k, v)
        if values is not None:
            eccodes.codes_set(gid, "bitsPerValue", 16)
            eccodes.codes_set_values(gid, np.asarray(values, dtype=np.float64))
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _require_extended_grids_extension() -> Any:
    import gribx

    probe = _synth_grib2(
        120,
        values=np.arange(6, dtype=np.float64),
        int_keys={
            "numberOfDataBinsAlongRadials": 3,
            "numberOfRadials": 2,
            "latitudeOfCentrePoint": 35_000_000,
            "longitudeOfCentrePoint": 120_000_000,
            "spacingOfBinsAlongRadials": 500,
            "offsetFromOriginToInnerBound": 250,
        },
        array_keys={"startingAzimuth": [0, 900], "azimuthalWidth": [100, 100]},
    )
    idx = gribx.GribIndex.from_bytes(probe)
    if idx.metadata()[0].get("gridType") != "azimuth_range":
        pytest.skip("installed _gribx_rs wheel lacks extended grid bindings")
    return gribx


def test_gdt_3_120_azimuth_range_coords_and_spec_parity():
    gribx = _require_extended_grids_extension()

    nb, nr = 4, 3
    lat_c, lon_c = 35.0, 120.0
    dx, dstart = 500.0, 250.0
    starts = [-50, 900, 1800]  # -5.0, 90.0, 180.0 deg
    widths = [100, -150, 200]  # 1.0, -1.5, 2.0 deg
    vals = np.linspace(10.0, 40.0, nb * nr, dtype=np.float64)

    raw = _synth_grib2(
        120,
        values=vals,
        int_keys={
            "numberOfDataBinsAlongRadials": nb,
            "numberOfRadials": nr,
            "latitudeOfCentrePoint": int(lat_c * 1_000_000),
            "longitudeOfCentrePoint": int(lon_c * 1_000_000),
            "spacingOfBinsAlongRadials": int(dx),
            "offsetFromOriginToInnerBound": int(dstart),
        },
        array_keys={"startingAzimuth": starts, "azimuthalWidth": widths},
    )

    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.metadata()[0]
    assert meta["gridType"] == "azimuth_range"
    assert meta["numberOfPoints"] == nb * nr

    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "azimuth_range"
    assert spec["template_number"] == 120

    coords = idx.grid_coordinates(0)
    assert coords["kind"] == "regular_2d"
    lats = np.asarray(coords["latitudes"], dtype=np.float64)
    lons = np.asarray(coords["longitudes"], dtype=np.float64)
    assert lats.shape == (nr, nb)
    assert lons.shape == (nr, nb)

    # Analytical spherical forward geodesic check
    r_earth = 6_367_470.0
    lat1 = math.radians(lat_c)
    lon1 = math.radians(lon_c)
    for r_i, (st, wd) in enumerate(zip(starts, widths, strict=True)):
        az = math.radians(st * 0.1 + 0.5 * (wd * 0.01))
        for b_i in range(nb):
            rng_m = dstart + (b_i + 0.5) * dx
            delta = rng_m / r_earth
            sin_lat2 = math.sin(lat1) * math.cos(delta) + math.cos(lat1) * math.sin(delta) * math.cos(az)
            exp_lat = math.degrees(math.asin(max(-1.0, min(1.0, sin_lat2))))
            exp_lon = (
                math.degrees(
                    lon1
                    + math.atan2(
                        math.sin(az) * math.sin(delta) * math.cos(lat1),
                        math.cos(delta) - math.sin(lat1) * sin_lat2,
                    )
                )
                % 360.0
            )
            assert abs(lats[r_i, b_i] - exp_lat) < 1e-9
            assert abs((lons[r_i, b_i] - exp_lon + 180.0) % 360.0 - 180.0) < 1e-9

    decoded = idx.decode_one(0, dtype="float64").reshape(nr, nb)
    np.testing.assert_allclose(decoded, vals.reshape(nr, nb), atol=1e-2)


def test_gdt_3_100_triangular_grid_coords_and_spec_parity():
    gribx = _require_extended_grids_extension()
    ni, nd = 4, 10
    nt = nd * (ni + 1) * (ni + 1)
    vals = np.linspace(0.0, 100.0, nt, dtype=np.float64)
    raw = _synth_grib2(
        100,
        values=vals,
        int_keys={
            "n2": 2,
            "n3": 1,
            "Ni": ni,
            "nd": nd,
            "latitudeOfThePolePoint": 90_000_000,
            "longitudeOfThePolePoint": 0,
            "longitudeOfFirstDiamondCentreLine": 36_000_000,
            "totalNumberOfGridPoints": nt,
        },
    )
    idx = gribx.GribIndex.from_bytes(raw)
    assert idx.metadata()[0]["gridType"] == "triangular_grid"
    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "triangular_grid"
    assert spec["template_number"] == 100
    coords = idx.grid_coordinates(0)
    assert coords["kind"] == "reduced_1d"
    assert len(coords["latitudes"]) == nt
    assert len(coords["longitudes"]) == nt
    assert abs(coords["latitudes"][0] - 90.0) < 1e-6
    assert abs(coords["latitudes"][-1] + 90.0) < 1e-6


def test_gdt_3_1000_1100_1200_section_grids():
    gribx = _require_extended_grids_extension()

    raw_1000 = _synth_grib2(
        1000,
        values=np.arange(12, dtype=np.float64),
        int_keys={
            "numberOfHorizontalPoints": 4,
            "numberOfVerticalPoints": 3,
            "La1": 10_000_000,
            "Lo1": 20_000_000,
            "La2": 40_000_000,
            "Lo2": 50_000_000,
            "typeOfHorizontalLine": 1,
        },
    )
    idx_1000 = gribx.GribIndex.from_bytes(raw_1000)
    assert idx_1000.metadata()[0]["gridType"] == "cross_section"
    coords_1000 = idx_1000.grid_coordinates(0)
    assert coords_1000["kind"] == "regular_2d"
    assert coords_1000["latitudes"].shape == (3, 4)

    raw_1100 = _synth_grib2(
        1100,
        values=np.arange(12, dtype=np.float64),
        int_keys={
            "numberOfHorizontalPoints": 4,
            "numberOfTimeSteps": 3,
            "La1": 10_000_000,
            "Lo1": 20_000_000,
            "La2": 10_000_000,
            "Lo2": 50_000_000,
            "year": 2024,
            "month": 5,
            "day": 1,
        },
    )
    idx_1100 = gribx.GribIndex.from_bytes(raw_1100)
    assert idx_1100.metadata()[0]["gridType"] == "Hovmoller"
    coords_1100 = idx_1100.grid_coordinates(0)
    assert coords_1100["kind"] == "regular_2d"
    assert coords_1100["latitudes"].shape == (3, 4)

    raw_1200 = _synth_grib2(
        1200,
        values=np.arange(12, dtype=np.float64),
        int_keys={"numberOfTimeSteps": 4, "numberOfVerticalPoints": 3, "year": 2024, "month": 5, "day": 1},
    )
    idx_1200 = gribx.GribIndex.from_bytes(raw_1200)
    assert idx_1200.metadata()[0]["gridType"] == "time_section"
    assert idx_1200.grid_coordinates(0)["kind"] == "unsupported"


def test_gdt_3_4_3_5_3_130_3_110_parity():
    gribx = _require_extended_grids_extension()

    raw_4 = _synth_grib2(
        4,
        values=np.arange(6, dtype=np.float64),
        int_keys={"Ni": 3, "Nj": 2},
        array_keys={"longitude": [1_000_000, 2_500_000, 5_000_000], "latitude": [10_000_000, 20_000_000]},
    )
    idx_4 = gribx.GribIndex.from_bytes(raw_4)
    assert idx_4.metadata()[0]["gridType"] == "varres_ll"
    c4 = idx_4.grid_coordinates(0)
    assert c4["kind"] == "regular_1d"
    np.testing.assert_allclose(c4["latitudes"], [10.0, 20.0])
    np.testing.assert_allclose(c4["longitudes"], [1.0, 2.5, 5.0])

    raw_5 = _synth_grib2(
        5,
        values=np.arange(6, dtype=np.float64),
        int_keys={"Ni": 3, "Nj": 2},
        float_keys={
            "latitudeOfSouthernPoleInDegrees": -30.0,
            "longitudeOfSouthernPoleInDegrees": 10.0,
            "angleOfRotation": 5.0,
        },
        array_keys={"longitude": [1_000_000, 2_500_000, 5_000_000], "latitude": [10_000_000, 20_000_000]},
    )
    idx_5 = gribx.GribIndex.from_bytes(raw_5)
    assert idx_5.metadata()[0]["gridType"] == "varres_rotated_ll"
    c5 = idx_5.grid_coordinates(0)
    assert c5["kind"] == "regular_2d"
    assert c5["latitudes"].shape == (2, 3)

    raw_130 = _synth_grib2(
        130,
        values=np.array([1.0, 2.0, 3.0]),
        int_keys={"numberOfDataPoints": 3},
        array_keys={
            "latitude": [10_000_000, -15_000_000, 45_000_000],
            "longitude": [20_000_000, -30_000_000, 120_000_000],
        },
    )
    idx_130 = gribx.GribIndex.from_bytes(raw_130)
    assert idx_130.metadata()[0]["gridType"] == "irregular_latlon"
    c130 = idx_130.grid_coordinates(0)
    assert c130["kind"] == "reduced_1d"
    np.testing.assert_allclose(c130["latitudes"], [10.0, -15.0, 45.0])
    np.testing.assert_allclose(c130["longitudes"], [20.0, -30.0, 120.0])

    raw_110 = _synth_grib2(
        110,
        values=np.arange(9, dtype=np.float64),
        int_keys={"Nx": 3, "Ny": 3, "La1": 0, "Lo1": 10_000_000, "Dx": 50_000_000, "Dy": 50_000_000},
    )
    idx_110 = gribx.GribIndex.from_bytes(raw_110)
    assert idx_110.metadata()[0]["gridType"] == "equatorial_azimuthal_equidistant"
    c110 = idx_110.grid_coordinates(0)
    assert c110["kind"] == "regular_2d"
    assert abs(c110["latitudes"][1, 1]) < 1e-12
    assert abs(c110["longitudes"][1, 1] - 10.0) < 1e-12


def test_gdt_3_13_23_33_lam_and_3_61_62_63_bifourier_and_3_53_parity():
    eccodes = pytest.importorskip("eccodes")
    gribx = _require_extended_grids_extension()

    # 3.33 lambert_lam parity against ecCodes iterator
    raw_33 = _synth_grib2(
        33,
        values=np.arange(4, dtype=np.float64),
        int_keys={"Nx": 2, "Ny": 2, "Nux": 2, "Ncx": 1, "Nuy": 2, "Ncy": 1},
        float_keys={
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "La1InDegrees": 45.0,
            "Lo1InDegrees": 10.0,
            "Latin1InDegrees": 45.0,
            "Latin2InDegrees": 45.0,
            "LaDInDegrees": 45.0,
        },
    )
    gid = eccodes.codes_new_from_message(raw_33)
    try:
        ec_lats = eccodes.codes_get_array(gid, "latitudes").reshape(2, 2)
        ec_lons = eccodes.codes_get_array(gid, "longitudes").reshape(2, 2)
        i_neg = bool(eccodes.codes_get(gid, "iScansNegatively"))
        j_pos = bool(eccodes.codes_get(gid, "jScansPositively"))
        j_consec = bool(eccodes.codes_get(gid, "jPointsAreConsecutive"))
        ec_triplets = {
            (round(float(d["lat"]), 5), round(float(d["lon"]) % 360.0, 5)): float(d["value"])
            for d in eccodes.codes_grib_get_data(gid)
        }
    finally:
        eccodes.codes_release(gid)

    exp_lats = ec_lats if j_pos else ec_lats[::-1, :]
    exp_lons = ec_lons if j_pos else ec_lons[::-1, :]
    if i_neg:
        exp_lats = exp_lats[:, ::-1]
        exp_lons = exp_lons[:, ::-1]
    if j_consec:
        exp_lats = exp_lats.T
        exp_lons = exp_lons.T

    idx_33 = gribx.GribIndex.from_bytes(raw_33)
    assert idx_33.metadata()[0]["gridType"] == "lambert_lam"
    c33 = idx_33.grid_coordinates(0)
    assert c33["kind"] == "regular_2d"
    np.testing.assert_allclose(c33["latitudes"].ravel(), exp_lats.ravel(), atol=1e-5)
    np.testing.assert_allclose(c33["longitudes"].ravel(), exp_lons.ravel(), atol=1e-5)
    gx_vals33 = idx_33.decode_one(0)
    gx_triplets = {
        (round(float(la), 5), round(float(lo) % 360.0, 5)): float(v)
        for la, lo, v in zip(c33["latitudes"].ravel(), c33["longitudes"].ravel(), gx_vals33)
    }
    assert gx_triplets == ec_triplets

    for gdt, expected_gt, extra_ints in [
        (13, "mercator_lam", {"Ni": 2, "Nj": 2, "Nux": 2, "Ncx": 1, "Nuy": 2, "Ncy": 1}),
        (23, "polar_stereographic_lam", {"Nx": 2, "Ny": 2, "Nux": 2, "Ncx": 1, "Nuy": 2, "Ncy": 1}),
    ]:
        raw = _synth_grib2(gdt, values=np.arange(4, dtype=np.float64), int_keys=extra_ints)
        idx = gribx.GribIndex.from_bytes(raw)
        assert idx.metadata()[0]["gridType"] == expected_gt
        assert idx.grid_coordinates(0)["kind"] == "regular_2d"

    # 3.63 lambert_bf sample
    gid_bf = eccodes.codes_grib_new_from_samples("lambert_bf_grib2")
    try:
        raw_63 = bytes(eccodes.codes_get_message(gid_bf))
    finally:
        eccodes.codes_release(gid_bf)
    idx_63 = gribx.GribIndex.from_bytes(raw_63)
    assert idx_63.metadata()[0]["gridType"] == "lambert_bf"
    assert idx_63.grid_spec(0)["grid_type"] == "lambert_bf"

    # 3.53 stretched_rotated_sh
    raw_53 = _synth_grib2(
        53,
        sample="sh_ml_grib2",
        int_keys={"J": 10, "K": 10, "M": 10},
        float_keys={
            "latitudeOfSouthernPoleInDegrees": -35.0,
            "longitudeOfSouthernPoleInDegrees": 15.0,
            "angleOfRotation": 5.0,
            "latitudeOfStretchingPoleInDegrees": 45.0,
            "longitudeOfStretchingPoleInDegrees": -10.0,
            "stretchingFactor": 2.5,
        },
    )
    idx_53 = gribx.GribIndex.from_bytes(raw_53)
    assert idx_53.metadata()[0]["gridType"] == "stretched_rotated_sh"
    assert idx_53.grid_coordinates(0)["kind"] == "spectral"


def test_grib1_legacy_and_local_grids_parity():
    gribx = _require_extended_grids_extension()

    raw_192_98 = _synth_grib1(
        192,
        98,
        values=np.arange(6, dtype=np.float64),
        int_keys={"Ni": 3, "Nj": 2, "latitudeOfFirstGridPoint": 12345},
    )
    assert gribx.GribIndex.from_bytes(raw_192_98).metadata()[0]["gridType"] == "ecmwf_ocean"

    raw_192_78 = _synth_grib1(
        192,
        78,
        int_keys={
            "n2": 2,
            "n3": 1,
            "nd": 10,
            "Ni": 4,
            "latitudeOfIcosahedronPole": 90_000_000,
            "longitudeOfIcosahedronPole": 0,
            "longitudeOfFirstDiamondCenterLine": 36_000_000,
        },
    )
    assert gribx.GribIndex.from_bytes(raw_192_78).metadata()[0]["gridType"] == "triangular_grid"

    raw_193_98 = _synth_grib1(
        193,
        98,
        int_keys={"NRj": 4, "Nj": 3},
    )
    assert gribx.GribIndex.from_bytes(raw_193_98).metadata()[0]["gridType"] == "quasi_regular_ll"

    raw_13 = _synth_grib1(13, 98, values=np.arange(4, dtype=np.float64), int_keys={"Nx": 2, "Ny": 2})
    assert gribx.GribIndex.from_bytes(raw_13).metadata()[0]["gridType"] == "oblique_lambert"
