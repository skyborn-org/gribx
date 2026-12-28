"""Round-trip encode/decode and ecCodes parity tests for expanded GRIB2
typeOfLevel coverage and WMO Code Table 3.2 shapeOfTheEarth codes 10 and 11.
"""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
import pytest

import gribx


def _eccodes_c_version(eccodes: Any) -> tuple[int, int, int]:
    raw_api = eccodes.codes_get_api_version()
    if isinstance(raw_api, int):
        return (raw_api // 10000, (raw_api // 100) % 100, raw_api % 100)
    parts = [int(p) for p in str(raw_api).strip().split(".")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _extract_sec4(msg: bytes) -> bytes:
    total_len = struct.unpack(">Q", msg[8:16])[0]
    pos = 16
    end = total_len - 4
    while pos < end:
        sec_len = struct.unpack(">I", msg[pos : pos + 4])[0]
        if msg[pos + 4] == 4:
            return msg[pos : pos + sec_len]
        pos += sec_len
    raise AssertionError("Section 4 not found")


def _base_grid_meta(**extra: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "centre": "ecmf",
        "dataDate": 20260601,
        "dataTime": 0,
        "shortName": "t",
        "gridType": "regular_ll",
        "Ni": 4,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 15.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "stepUnits": 1,
        "stepType": "instant",
        "startStep": 0,
        "packing": "simple",
        "bits_per_value": 16,
    }
    meta.update(extra)
    return meta


@pytest.mark.parametrize(
    ("tol", "level", "expected_t1", "expected_cs", "expected_units", "expect_missing_val"),
    [
        ("theta", 315.0, 107, "isentropic", "K", False),
        ("generalVertical", 12.0, 150, "generalized_vertical_height", "1", False),
        ("hybridHeight", 7.0, 118, "hybrid_height", "1", False),
        ("heightAboveSea", 250.0, 102, "altitude", "m", False),
        ("depthBelowSea", 15.0, 160, "depth", "m", False),
        ("oceanModel", 3.0, 168, "ocean_model", "1", False),
        ("cloudBase", 0.0, 2, "cloud_base", "1", True),
        ("cloudTop", 0.0, 3, "cloud_top", "1", True),
        ("maxWind", 0.0, 6, "max_wind", "1", True),
        ("atmosphere", 0.0, 10, "other", "1", True),
    ],
)
def test_single_surface_type_of_level_roundtrip_and_eccodes_parity(
    tol: str,
    level: float,
    expected_t1: int,
    expected_cs: str,
    expected_units: str,
    expect_missing_val: bool,
) -> None:
    vals = np.linspace(260.0, 295.0, 12, dtype=np.float32).reshape(3, 4)
    kwargs = _base_grid_meta(typeOfLevel=tol)
    if not expect_missing_val:
        kwargs["level"] = level
    if tol == "generalVertical":
        kwargs["nlev"] = 90.0
        kwargs["numberOfVGridUsed"] = 2.0
        kwargs["uuidOfVGrid"] = "0102030405060708090a0b0c0d0e0f10"

    raw = gribx.encode_grib2(vals, **kwargs)
    s4 = _extract_sec4(raw)
    assert s4[22] == expected_t1
    assert s4[28] == 255
    if expect_missing_val:
        assert s4[23] == 0xFF
        assert s4[24:28] == b"\xff\xff\xff\xff"

    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.meta_one(0)
    assert meta["typeOfLevel"] == tol
    if not expect_missing_val:
        assert meta["level"] == pytest.approx(level)

    vc = idx.vertical_coords(index=0)
    assert vc["type_of_level"] == tol
    assert vc["coordinate_system"] == expected_cs
    assert vc["units"] == expected_units

    if tol != "atmosphere":
        from gribx.hypercube import COORD_ATTRS

        assert tol in COORD_ATTRS
        assert COORD_ATTRS[tol]["units"] == expected_units

    # Template cloning override roundtrip from a plain surface message
    tpl = gribx.encode_grib2(vals, **_base_grid_meta(typeOfLevel="surface", level=0.0))
    ov_kwargs: dict[str, Any] = {"typeOfLevel": tol}
    if not expect_missing_val:
        ov_kwargs["level"] = level
    if tol == "generalVertical":
        ov_kwargs["nlev"] = 90.0
        ov_kwargs["numberOfVGridUsed"] = 2.0
        ov_kwargs["uuidOfVGrid"] = "0102030405060708090a0b0c0d0e0f10"
    patched = gribx.encode_grib2(vals, template=tpl, **ov_kwargs)
    p_meta = gribx.GribIndex.from_bytes(patched).meta_one(0)
    assert p_meta["typeOfLevel"] == tol
    p_s4 = _extract_sec4(patched)
    assert p_s4[22] == expected_t1
    assert p_s4[28] == 255
    if expect_missing_val:
        assert p_s4[23] == 0xFF
        assert p_s4[24:28] == b"\xff\xff\xff\xff"

    try:
        import eccodes
    except ImportError:
        return

    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "typeOfLevel") == tol
        assert eccodes.codes_get_long(gid, "typeOfFirstFixedSurface") == expected_t1
        assert eccodes.codes_get_long(gid, "typeOfSecondFixedSurface") == 255
        if not expect_missing_val:
            assert eccodes.codes_get(gid, "level") == pytest.approx(level)
    finally:
        eccodes.codes_release(gid)


@pytest.mark.parametrize(
    ("tol", "top", "bottom", "expected_surf", "expected_cs", "expected_units", "expected_level"),
    [
        ("thetaLayer", 300.0, 315.0, 107, "isentropic", "K", 300.0),
        ("generalVerticalLayer", 5.0, 6.0, 150, "generalized_vertical_height", "1", 5.0),
        ("heightAboveSeaLayer", 100.0, 500.0, 102, "altitude", "m", 100.0),
        ("heightAboveGroundLayer", 2.0, 10.0, 103, "height", "m", 2.0),
        ("depthBelowSeaLayer", 5.0, 25.0, 160, "depth", "m", 5.0),
        ("snowLayer", 1.0, 5.0, 114, "other", "1", 5.0),
        ("soilLayer", 1.0, 5.0, 151, "other", "1", 5.0),
        ("seaIceLayer", 1.0, 5.0, 152, "other", "1", 5.0),
        ("oceanModelLayer", 1.0, 2.0, 168, "ocean_model", "1", 2.0),
    ],
)
def test_dual_surface_layer_type_of_level_roundtrip_and_eccodes_parity(
    tol: str,
    top: float,
    bottom: float,
    expected_surf: int,
    expected_cs: str,
    expected_units: str,
    expected_level: float,
) -> None:
    vals = np.linspace(260.0, 295.0, 12, dtype=np.float32).reshape(3, 4)
    kwargs = _base_grid_meta(typeOfLevel=tol, topLevel=top, bottomLevel=bottom)
    if tol == "generalVerticalLayer":
        kwargs["nlev"] = 90.0
        kwargs["numberOfVGridUsed"] = 2.0
        kwargs["uuidOfVGrid"] = "0102030405060708090a0b0c0d0e0f10"

    raw = gribx.encode_grib2(vals, **kwargs)
    s4 = _extract_sec4(raw)
    assert s4[22] == expected_surf
    assert s4[28] == expected_surf

    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.meta_one(0)
    assert meta["typeOfLevel"] == tol
    assert meta["topLevel"] == pytest.approx(top)
    assert meta["bottomLevel"] == pytest.approx(bottom)
    assert meta["level"] == pytest.approx(expected_level)

    vc = idx.vertical_coords(index=0)
    assert vc["type_of_level"] == tol
    assert vc["coordinate_system"] == expected_cs
    assert vc["units"] == expected_units

    if tol not in ("snowLayer", "soilLayer", "seaIceLayer"):
        from gribx.hypercube import COORD_ATTRS

        assert tol in COORD_ATTRS
        assert COORD_ATTRS[tol]["units"] == expected_units

    try:
        import eccodes
    except ImportError:
        return

    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "typeOfLevel") == tol
        assert eccodes.codes_get_long(gid, "typeOfFirstFixedSurface") == expected_surf
        assert eccodes.codes_get_long(gid, "typeOfSecondFixedSurface") == expected_surf
        assert eccodes.codes_get(gid, "topLevel") == pytest.approx(top)
        assert eccodes.codes_get(gid, "bottomLevel") == pytest.approx(bottom)
        assert eccodes.codes_get(gid, "level") == pytest.approx(expected_level)
    finally:
        eccodes.codes_release(gid)


@pytest.mark.parametrize(
    ("shape", "exp_oblate", "exp_r", "exp_maj", "exp_min"),
    [
        (10, True, None, 6_378_137.0, 6_356_752.314),
        (11, False, 695_990_000.0, None, None),
    ],
)
@pytest.mark.parametrize(
    "grid_kwargs",
    [
        _base_grid_meta(),
        {
            "centre": "ecmf",
            "dataDate": 20260601,
            "dataTime": 0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "gridType": "lambert",
            "Nx": 4,
            "Ny": 3,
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
            "centre": "ecmf",
            "dataDate": 20260601,
            "dataTime": 0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "gridType": "transverse_mercator",
            "Ni": 4,
            "Nj": 3,
            "latitudeOfReferencePointInDegrees": 49.0,
            "longitudeOfReferencePointInDegrees": -2.0,
            "DiInMetres": 1000.0,
            "DjInMetres": 1000.0,
        },
    ],
)
def test_shape_of_the_earth_10_and_11_encode_decode_crs_and_eccodes(
    shape: int,
    exp_oblate: bool,
    exp_r: float | None,
    exp_maj: float | None,
    exp_min: float | None,
    grid_kwargs: dict[str, Any],
) -> None:
    vals = np.linspace(260.0, 295.0, 12, dtype=np.float32).reshape(3, 4)
    kw = dict(grid_kwargs)
    kw["shapeOfTheEarth"] = shape
    kw.setdefault("typeOfLevel", "surface")
    kw.setdefault("level", 0)

    raw = gribx.encode_grib2(vals, **kw)
    idx = gribx.GribIndex.from_bytes(raw)
    spec = idx.grid_spec(0)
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

    from gribx.cf_crs import cf_crs_from_grid_spec

    crs = cf_crs_from_grid_spec(spec)
    assert crs is not None
    if exp_oblate:
        assert crs["semi_major_axis"] == pytest.approx(exp_maj, abs=1e-6)
        assert crs["semi_minor_axis"] == pytest.approx(exp_min, abs=1e-6)
    else:
        assert crs["earth_radius"] == pytest.approx(exp_r, abs=1e-6)

    try:
        import eccodes
    except ImportError:
        return

    if _eccodes_c_version(eccodes) >= (2, 51, 0):
        gid = eccodes.codes_new_from_message(raw)
        try:
            assert eccodes.codes_get_long(gid, "shapeOfTheEarth") == shape
        finally:
            eccodes.codes_release(gid)


def test_xarray_to_grib_and_open_dataset_level_roundtrip(tmp_path: Any) -> None:
    xr = pytest.importorskip("xarray")

    lats = np.array([10.0, 5.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 5.0, 10.0, 15.0], dtype=np.float64)

    for level_dim, coords_vals, exp_units, exp_pos in [
        ("theta", [300.0, 315.0], "K", "up"),
        ("heightAboveSea", [100.0, 500.0], "m", "up"),
        ("depthBelowSea", [5.0, 20.0], "m", "down"),
        ("oceanModel", [1.0, 2.0], "1", "down"),
    ]:
        data = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) + 270.0
        da = xr.DataArray(
            data,
            dims=(level_dim, "latitude", "longitude"),
            coords={
                level_dim: np.array(coords_vals, dtype=np.float64),
                "latitude": lats,
                "longitude": lons,
            },
            name="t",
        )
        out_path = tmp_path / f"{level_dim}.grib2"
        gribx.to_grib(da, out_path)
        ds = gribx.open_dataset(out_path)
        try:
            assert level_dim in ds.coords
            np.testing.assert_allclose(ds.coords[level_dim].values, coords_vals)
            assert ds.coords[level_dim].attrs["units"] == exp_units
            assert ds.coords[level_dim].attrs["positive"] == exp_pos
        finally:
            ds.close()


def test_entire_atmosphere_atmosphere_and_bottom_aliased_layers_parity(tmp_path: Any) -> None:
    xr = pytest.importorskip("xarray")
    eccodes = pytest.importorskip("eccodes")
    cfgrib = pytest.importorskip("cfgrib")

    vals = np.linspace(260.0, 295.0, 12, dtype=np.float32).reshape(3, 4)

    # 1. entireAtmosphere direct + template-cloned (including parameter disambiguation for tcc)
    raw_entire = gribx.encode_grib2(
        vals, **_base_grid_meta(shortName="tcc", typeOfLevel="entireAtmosphere")
    )
    tpl_pl = gribx.encode_grib2(
        vals, **_base_grid_meta(shortName="t", typeOfLevel="isobaricInhPa", level=500.0)
    )
    cloned_entire = gribx.encode_grib2(
        vals, template=tpl_pl, shortName="tcc", typeOfLevel="entireAtmosphere"
    )
    cloned_entire_from_entire = gribx.encode_grib2(
        vals, template=raw_entire, shortName="tcwv"
    )
    assert gribx.GribIndex.from_bytes(cloned_entire_from_entire).meta_one(0)["shortName"] == "tcwv"

    for msg in (raw_entire, cloned_entire):
        s4 = _extract_sec4(msg)
        assert s4[22] == 1
        assert s4[23:28] == b"\xff" * 5
        assert s4[28] == 8
        assert s4[29:34] == b"\xff" * 5
        meta = gribx.GribIndex.from_bytes(msg).meta_one(0)
        assert meta["typeOfLevel"] == "entireAtmosphere"
        assert meta["level"] == 0.0
        assert meta["topLevel"] == 0.0
        assert meta["bottomLevel"] == 0.0

        gid = eccodes.codes_new_from_message(msg)
        try:
            assert eccodes.codes_get(gid, "typeOfLevel") == "entireAtmosphere"
            assert eccodes.codes_get_long(gid, "typeOfFirstFixedSurface") == 1
            assert eccodes.codes_is_missing(gid, "scaleFactorOfFirstFixedSurface")
            assert eccodes.codes_is_missing(gid, "scaledValueOfFirstFixedSurface")
            assert eccodes.codes_get_long(gid, "typeOfSecondFixedSurface") == 8
            assert eccodes.codes_is_missing(gid, "scaleFactorOfSecondFixedSurface")
            assert eccodes.codes_is_missing(gid, "scaledValueOfSecondFixedSurface")
            assert eccodes.codes_get(gid, "level") == 0
        finally:
            eccodes.codes_release(gid)

    # 2. atmosphere (surface code 10, t2=255)
    raw_atmo = gribx.encode_grib2(vals, **_base_grid_meta(typeOfLevel="atmosphere"))
    s4_atmo = _extract_sec4(raw_atmo)
    assert s4_atmo[22] == 10
    assert s4_atmo[23:28] == b"\xff" * 5
    assert s4_atmo[28] == 255
    assert s4_atmo[29:34] == b"\xff" * 5
    gid_atmo = eccodes.codes_new_from_message(raw_atmo)
    try:
        assert eccodes.codes_get(gid_atmo, "typeOfLevel") == "atmosphere"
        assert eccodes.codes_get_long(gid_atmo, "typeOfFirstFixedSurface") == 10
        assert eccodes.codes_get_long(gid_atmo, "typeOfSecondFixedSurface") == 255
        assert eccodes.codes_get(gid_atmo, "level") == 0
    finally:
        eccodes.codes_release(gid_atmo)

    # Compare open_dataset coords vs cfgrib for entireAtmosphere and atmosphere
    for tol, raw_msg in [("entireAtmosphere", raw_entire), ("atmosphere", raw_atmo)]:
        p = tmp_path / f"{tol}.grib2"
        p.write_bytes(raw_msg)
        ds_gx = gribx.open_dataset(p)
        ds_cf = cfgrib.open_dataset(p, indexpath="")
        try:
            assert tol in ds_gx.coords
            assert tol in ds_cf.coords
            assert float(ds_gx.coords[tol].values) == pytest.approx(float(ds_cf.coords[tol].values))
        finally:
            ds_gx.close()
            ds_cf.close()

    # 3. Bottom-aliased layers: snowLayer (114), soilLayer (151), seaIceLayer (152), oceanModelLayer (168)
    for tol in ("snowLayer", "soilLayer", "seaIceLayer", "oceanModelLayer"):
        m1 = gribx.encode_grib2(vals, **_base_grid_meta(typeOfLevel=tol, topLevel=1.0, bottomLevel=5.0))
        m2 = gribx.encode_grib2(vals + 1.0, **_base_grid_meta(typeOfLevel=tol, topLevel=5.0, bottomLevel=10.0))
        bundle = m1 + m2

        assert len(gribx.GribIndex.from_bytes(m1, filter_by_keys={"level": 5.0})) == 1
        assert len(gribx.GribIndex.from_bytes(m1, filter_by_keys={"level": 1.0})) == 0
        assert len(gribx.GribIndex.from_bytes(m1, filter_by_keys={"topLevel": 1.0})) == 1
        assert len(gribx.GribIndex.from_bytes(m1, filter_by_keys={"bottomLevel": 5.0})) == 1

        p = tmp_path / f"{tol}.grib2"
        p.write_bytes(bundle)
        ds_gx = gribx.open_dataset(p)
        ds_cf = cfgrib.open_dataset(p, indexpath="")
        try:
            assert tol in ds_gx.coords
            assert tol in ds_cf.coords
            np.testing.assert_allclose(ds_gx.coords[tol].values, [5.0, 10.0])
            np.testing.assert_allclose(ds_gx.coords[tol].values, ds_cf.coords[tol].values)
        finally:
            ds_gx.close()
            ds_cf.close()

    # 4. xarray to_grib -> open_dataset round-trip for atmosphere and entireAtmosphere
    lats = np.array([10.0, 5.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 5.0, 10.0, 15.0], dtype=np.float64)
    for tol, sn in [("atmosphere", "t"), ("entireAtmosphere", "tcc")]:
        da = xr.DataArray(
            vals,
            dims=("latitude", "longitude"),
            coords={"latitude": lats, "longitude": lons},
            name=sn,
            attrs={"GRIB_typeOfLevel": tol},
        )
        out_p = tmp_path / f"roundtrip_{tol}.grib2"
        gribx.to_grib(da, out_p)
        ds = gribx.open_dataset(out_p)
        try:
            assert tol in ds.coords
            assert float(ds.coords[tol].values) == 0.0
        finally:
            ds.close()
