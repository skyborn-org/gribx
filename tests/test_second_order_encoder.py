"""Comprehensive tests for GRIB2 second-order packing (5.50001 / 5.50002) Python & template wiring."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _regular_grid_meta(ni: int = 8, nj: int = 6) -> dict[str, object]:
    return {
        "centre": "ecmf",
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "dataDate": 20240601,
        "dataTime": 1200,
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": 20.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "longitudeOfLastGridPointInDegrees": 135.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
    }


def test_grid_second_order_backward_compatibility_stays_5_3():
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64).reshape(6, 8)
    raw = gribx.encode_grib2(vals, packing="grid_second_order", **_regular_grid_meta())
    meta = gribx.GribIndex.from_bytes(raw).meta_one(0)
    assert meta["dataRepresentationTemplateNumber"] == 3
    assert meta["packingType"] == "grid_complex_spatial_differencing"


@pytest.mark.parametrize(
    "packing_name,expected_drt,boustro,spd_order",
    [
        ("grid_second_order_50001", 50001, False, 2),
        ("second_order_50001", 50001, False, 1),
        ("5.50001", 50001, False, 0),
        ("grid_second_order_50002", 50002, False, 2),
        ("second_order_50002", 50002, True, 2),
        ("5.50002", 50002, True, 1),
    ],
)
def test_second_order_50001_50002_roundtrip_and_eccodes_parity(
    packing_name: str,
    expected_drt: int,
    boustro: bool,
    spd_order: int,
):
    rng = np.random.default_rng(36)
    vals = (270.0 + 15.0 * rng.random((6, 8))).astype(np.float64)
    vals[1, 3] = np.nan
    vals[4, 6] = np.nan

    meta = _regular_grid_meta()
    meta["orderOfSpatialDifferencing"] = spd_order
    if expected_drt == 50002:
        meta["boustrophedonicOrdering"] = boustro

    raw = gribx.encode_grib2(vals, packing=packing_name, bits_per_value=16, **meta)
    gi = gribx.GribIndex.from_bytes(raw)
    m0 = gi.meta_one(0)
    assert m0["dataRepresentationTemplateNumber"] == expected_drt
    assert m0["packingType"] == "grid_second_order"
    assert m0["numberOfMissing"] == 2
    dec = gi.decode_one(0, dtype="float64").reshape(6, 8)
    np.testing.assert_allclose(dec, vals, atol=1e-2, equal_nan=True)

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "dataRepresentationTemplateNumber") == expected_drt
        if expected_drt == 50001:
            expected_ec_ptype = (
                "grid_second_order_no_SPD" if spd_order == 0 else f"grid_second_order_SPD{spd_order}"
            )
            assert eccodes.codes_get(gid, "packingType") == expected_ec_ptype
            assert eccodes.codes_get(gid, "orderOfSPD") == spd_order
        else:
            assert eccodes.codes_get(gid, "packingType") == "grid_second_order"
            assert eccodes.codes_get(gid, "orderOfSPD") == spd_order
            assert eccodes.codes_get(gid, "boustrophedonicOrdering") == int(boustro)
        ec_vals = eccodes.codes_get_values(gid)
        miss = eccodes.codes_get(gid, "missingValue")
        ec_arr = np.where(ec_vals == miss, np.nan, ec_vals).reshape(6, 8)
        np.testing.assert_allclose(ec_arr, vals, atol=1e-2, equal_nan=True)
    finally:
        eccodes.codes_release(gid)


def test_second_order_50002_boustrophedonic_reduced_gg_and_template_cloning(tmp_path):
    pl = [4, 8, 8, 4]
    npts = sum(pl)
    rng = np.random.default_rng(3602)
    vals = 255.0 + 20.0 * rng.random(npts)
    vals[7] = np.nan

    tpl_rgg = gribx.encode_grib2(
        vals,
        centre="ecmf",
        shortName="t",
        typeOfLevel="surface",
        gridType="reduced_gg",
        N=2,
        pl=pl,
        packing="grid_second_order_50002",
        bits_per_value=16,
        orderOfSpatialDifferencing=2,
        boustrophedonicOrdering=True,
    )
    gi_tpl = gribx.GribIndex.from_bytes(tpl_rgg)
    assert gi_tpl.meta_one(0)["dataRepresentationTemplateNumber"] == 50002
    np.testing.assert_allclose(gi_tpl.decode_one(0, dtype="float64"), vals, atol=1e-2, equal_nan=True)

    # Template cloning inherits 5.50002, boustrophedonic, spatial_diff_order, and reduced_gg pl geometry!
    new_vals = 280.0 + 10.0 * rng.random(npts)
    new_vals[14] = np.nan
    cloned = gribx.encode_grib2(
        new_vals,
        template=tpl_rgg,
        key_overrides={"shortName": "2t", "typeOfLevel": "heightAboveGround", "level": 2},
    )
    gi_cloned = gribx.GribIndex.from_bytes(cloned)
    m_cloned = gi_cloned.meta_one(0)
    assert m_cloned["dataRepresentationTemplateNumber"] == 50002
    assert m_cloned["shortName"] == "2t"
    assert m_cloned["pl"] == pl
    np.testing.assert_allclose(gi_cloned.decode_one(0, dtype="float64"), new_vals, atol=1e-2, equal_nan=True)

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(cloned)
    try:
        assert eccodes.codes_get(gid, "dataRepresentationTemplateNumber") == 50002
        assert eccodes.codes_get(gid, "boustrophedonicOrdering") == 1
        assert eccodes.codes_get(gid, "orderOfSPD") == 2
    finally:
        eccodes.codes_release(gid)

    # Also verify non-boustrophedonic 5.50002 reduced_gg clone decodes identically in ecCodes 2.50.0
    tpl_rgg_nob = gribx.encode_grib2(
        vals,
        centre="ecmf",
        shortName="t",
        typeOfLevel="surface",
        gridType="reduced_gg",
        N=2,
        pl=pl,
        packing="grid_second_order_50002",
        bits_per_value=16,
        orderOfSpatialDifferencing=2,
        boustrophedonicOrdering=False,
    )
    cloned_nob = gribx.encode_grib2(new_vals, template=tpl_rgg_nob)
    gid_nob = eccodes.codes_new_from_message(cloned_nob)
    try:
        assert eccodes.codes_get(gid_nob, "boustrophedonicOrdering") == 0
        ec_vals = eccodes.codes_get_values(gid_nob)
        miss = eccodes.codes_get(gid_nob, "missingValue")
        ec_arr = np.where(ec_vals == miss, np.nan, ec_vals)
        np.testing.assert_allclose(ec_arr, new_vals, atol=1e-2, equal_nan=True)
    finally:
        eccodes.codes_release(gid_nob)

    # Constant template (bpv=0) upgrades to bpv=16 on non-constant clone
    const_tpl = gribx.encode_grib2(
        np.full(npts, 273.15),
        centre="ecmf",
        shortName="t",
        typeOfLevel="surface",
        gridType="reduced_gg",
        N=2,
        pl=pl,
        packing="grid_second_order_50001",
        bits_per_value=0,
    )
    upgraded = gribx.encode_grib2(new_vals, template=const_tpl)
    gi_up = gribx.GribIndex.from_bytes(upgraded)
    assert gi_up.meta_one(0)["dataRepresentationTemplateNumber"] == 50001
    assert gi_up.meta_one(0)["bitsPerValue"] == 16
    np.testing.assert_allclose(gi_up.decode_one(0, dtype="float64"), new_vals, atol=1e-2, equal_nan=True)

    # to_grib(..., packing="grid_second_order_50002") works cleanly
    da = xr.DataArray(
        (260.0 + np.arange(48, dtype=np.float64)).reshape(6, 8),
        dims=("latitude", "longitude"),
        coords={"latitude": np.linspace(45.0, 20.0, 6), "longitude": np.linspace(100.0, 135.0, 8)},
        name="t",
    )
    out_file = tmp_path / "so50002.grib2"
    gribx.to_grib(da, out_file, packing="grid_second_order_50002", bits_per_value=16)
    assert gribx.GribIndex.open(str(out_file)).meta_one(0)["dataRepresentationTemplateNumber"] == 50002
