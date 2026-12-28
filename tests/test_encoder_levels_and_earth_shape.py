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
    ("tol", "top", "bottom", "expected_surf", "expected_cs", "expected_units"),
    [
        ("thetaLayer", 300.0, 315.0, 107, "isentropic", "K"),
        ("generalVerticalLayer", 5.0, 6.0, 150, "generalized_vertical_height", "1"),
        ("heightAboveSeaLayer", 100.0, 500.0, 102, "altitude", "m"),
        ("heightAboveGroundLayer", 2.0, 10.0, 103, "height", "m"),
        ("depthBelowSeaLayer", 5.0, 25.0, 160, "depth", "m"),
        ("oceanModelLayer", 1.0, 2.0, 168, "ocean_model", "1"),
    ],
)
def test_dual_surface_layer_type_of_level_roundtrip_and_eccodes_parity(
    tol: str,
    top: float,
    bottom: float,
    expected_surf: int,
    expected_cs: str,
    expected_units: str,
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

    vc = idx.vertical_coords(index=0)
    assert vc["type_of_level"] == tol
    assert vc["coordinate_system"] == expected_cs
    assert vc["units"] == expected_units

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
