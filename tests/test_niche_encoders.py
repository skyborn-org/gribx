"""Tests for GRIB2 5.50000 (spectral_ieee), GRIB1 grid_ieee, and GRIB1 grid_second_order encoders."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _regular_ll_meta(ni: int = 8, nj: int = 6) -> dict[str, object]:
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


def _sh_meta(j: int = 8) -> dict[str, object]:
    return {
        "centre": "ecmf",
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "dataDate": 20240601,
        "dataTime": 0,
        "gridType": "sh",
        "J": j,
        "K": j,
        "M": j,
    }


def _make_sh_values(j: int, seed: int = 45, dtype: type = np.float64) -> np.ndarray:
    n_vals = (j + 1) * (j + 2)
    rng = np.random.default_rng(seed)
    vals = np.zeros(n_vals, dtype=np.float64)
    idx = 0
    for m in range(j + 1):
        for n in range(m, j + 1):
            scale = 1.0 / (1.0 + n * (n + 1) * 0.05)
            vals[idx] = 280.0 + rng.normal(0.0, 2.0) if n == 0 else rng.normal(0.0, scale)
            vals[idx + 1] = 0.0 if m == 0 else rng.normal(0.0, scale)
            idx += 2
    return vals.astype(dtype)


def _eccodes_decode(raw: bytes) -> tuple[dict[str, object], np.ndarray]:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        info: dict[str, object] = {
            "edition": eccodes.codes_get(gid, "edition"),
            "packingType": eccodes.codes_get(gid, "packingType"),
            "gridType": eccodes.codes_get(gid, "gridType"),
        }
        for key in (
            "dataRepresentationTemplateNumber",
            "unpackedSubsetPrecision",
            "precision",
            "orderOfSPD",
            "boustrophedonicOrdering",
        ):
            if eccodes.codes_is_defined(gid, key):
                try:
                    info[key] = eccodes.codes_get(gid, key)
                except Exception:
                    pass
        vals = eccodes.codes_get_values(gid)
        if eccodes.codes_is_defined(gid, "bitmapPresent") and eccodes.codes_get(gid, "bitmapPresent") == 1:
            miss = eccodes.codes_get(gid, "missingValue")
            vals = np.where(vals == miss, np.nan, vals)
        return info, vals
    finally:
        eccodes.codes_release(gid)


def _assert_exact_with_nans(actual: np.ndarray, expected: np.ndarray, *, atol: float = 0.0) -> None:
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    if np.any(valid):
        max_abs = float(np.max(np.abs(actual[valid] - expected[valid])))
        assert max_abs <= atol, f"max_abs={max_abs} > atol={atol}"


# ---------------------------------------------------------------------------
# 1. GRIB2 Template 5.50000 (spectral_ieee)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision,use_f32", [(1, True), (2, False)])
def test_grib2_spectral_ieee_roundtrip_and_eccodes_parity(precision: int, use_f32: bool):
    j = 10
    vals = _make_sh_values(j, seed=450 + precision, dtype=np.float32 if use_f32 else np.float64)
    expected = vals.astype(np.float64)

    raw = gribx.encode_grib2(vals, packing="spectral_ieee", precision=precision, **_sh_meta(j))
    gi = gribx.GribIndex.from_bytes(raw)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 2
    assert m0["dataRepresentationTemplateNumber"] == 50000
    assert m0["packingType"] == "spectral_ieee"
    assert m0["gridType"] == "sh"
    assert m0["J"] == j

    gx_vals = gi.decode_one(0, dtype="float64")
    _assert_exact_with_nans(gx_vals, expected, atol=0.0)

    ec_info, ec_vals = _eccodes_decode(raw)
    assert ec_info["dataRepresentationTemplateNumber"] == 50000
    assert ec_info["packingType"] == "spectral_ieee"
    assert ec_info["unpackedSubsetPrecision"] == precision
    _assert_exact_with_nans(gx_vals, ec_vals, atol=0.0)
    _assert_exact_with_nans(ec_vals, expected, atol=0.0)


def test_grib2_spectral_ieee_precision_aliases_and_to_grib(tmp_path):
    j = 6
    vals64 = _make_sh_values(j, seed=451, dtype=np.float64)

    # unpackedSubsetPrecision=2 and bits_per_value=64 both select IEEE 64-bit
    raw_usp = gribx.encode_grib2(
        vals64,
        packing="5.50000",
        unpackedSubsetPrecision=2,
        **_sh_meta(j),
    )
    raw_bpv64 = gribx.encode_grib2(
        vals64,
        packing="spectral_ieee",
        bits_per_value=64,
        **_sh_meta(j),
    )
    for raw in (raw_usp, raw_bpv64):
        dec = gribx.GribIndex.from_bytes(raw).decode_one(0, dtype="float64")
        _assert_exact_with_nans(dec, vals64, atol=0.0)
        ec_info, ec_vals = _eccodes_decode(raw)
        assert ec_info["unpackedSubsetPrecision"] == 2
        _assert_exact_with_nans(ec_vals, vals64, atol=0.0)

    # to_grib(..., packing="spectral_ieee", precision=2)
    da = xr.DataArray(
        vals64,
        dims=("values",),
        name="t",
        attrs={
            "GRIB_centre": "ecmf",
            "GRIB_typeOfLevel": "isobaricInhPa",
            "GRIB_level": 500,
            "GRIB_gridType": "sh",
            "GRIB_J": j,
            "GRIB_K": j,
            "GRIB_M": j,
        },
    )
    out_path = tmp_path / "sh_ieee64.grib2"
    gribx.to_grib(da, out_path, packing="spectral_ieee", precision=2)
    gi = gribx.GribIndex.open(str(out_path))
    assert gi.meta_one(0)["dataRepresentationTemplateNumber"] == 50000
    assert gi.meta_one(0)["packingType"] == "spectral_ieee"
    _assert_exact_with_nans(gi.decode_one(0, dtype="float64"), vals64, atol=0.0)


def test_grib2_spectral_ieee_template_cloning_and_repack(tmp_path):
    j = 8
    vals1 = _make_sh_values(j, seed=452, dtype=np.float64)
    vals2 = _make_sh_values(j, seed=453, dtype=np.float64) * 1.25

    tpl64 = gribx.encode_grib2(vals1, packing="spectral_ieee", precision=2, **_sh_meta(j))
    cloned64 = gribx.encode_grib2(
        vals2,
        template=tpl64,
        key_overrides={"shortName": "z", "level": 850},
    )
    gi = gribx.GribIndex.from_bytes(cloned64)
    m0 = gi.meta_one(0)
    assert m0["dataRepresentationTemplateNumber"] == 50000
    assert m0["shortName"] == "z"
    assert m0["level"] == 850
    _assert_exact_with_nans(gi.decode_one(0, dtype="float64"), vals2, atol=0.0)
    ec_info, ec_vals = _eccodes_decode(cloned64)
    assert ec_info["unpackedSubsetPrecision"] == 2
    _assert_exact_with_nans(ec_vals, vals2, atol=0.0)

    # Override precision via bits_per_value=32 when cloning a 64-bit 5.50000 template
    cloned32 = gribx.encode_grib2(vals2, template=tpl64, bits_per_value=32)
    ec_info32, ec_vals32 = _eccodes_decode(cloned32)
    assert ec_info32["unpackedSubsetPrecision"] == 1
    _assert_exact_with_nans(
        gribx.GribIndex.from_bytes(cloned32).decode_one(0, dtype="float64"),
        ec_vals32,
        atol=0.0,
    )

    # Cross-clone spectral_simple -> spectral_ieee and repack_grib
    tpl_simple = gribx.encode_grib2(vals1, packing="spectral_simple", bits_per_value=16, **_sh_meta(j))
    src_path = tmp_path / "sh_simple.grib2"
    ieee_path = tmp_path / "sh_repacked_ieee64.grib2"
    back_path = tmp_path / "sh_repacked_simple.grib2"
    src_path.write_bytes(tpl_simple)

    gribx.repack_grib(str(src_path), str(ieee_path), packing="spectral_ieee", bits_per_value=64)
    gi_rep = gribx.GribIndex.open(str(ieee_path))
    assert gi_rep.meta_one(0)["dataRepresentationTemplateNumber"] == 50000
    src_dec = gribx.GribIndex.open(str(src_path)).decode_one(0, dtype="float64")
    rep_dec = gi_rep.decode_one(0, dtype="float64")
    _assert_exact_with_nans(rep_dec, src_dec, atol=0.0)
    ec_rep_info, ec_rep_vals = _eccodes_decode(ieee_path.read_bytes())
    assert ec_rep_info["unpackedSubsetPrecision"] == 2
    _assert_exact_with_nans(rep_dec, ec_rep_vals, atol=0.0)

    gribx.repack_grib(str(ieee_path), str(back_path), packing="spectral_simple", bits_per_value=16)
    assert gribx.GribIndex.open(str(back_path)).meta_one(0)["packingType"] == "spectral_simple"

    # Cross-check cloning from ecCodes's IFS spectral_ieee sample if present
    eccodes = pytest.importorskip("eccodes")
    ifs_dir = os.path.join(
        os.path.dirname(eccodes.codes_samples_path().split(":")[-1]),
        "ifs_samples",
        "grib1_mlgrib2_ieee64",
    )
    if os.path.isfile(os.path.join(ifs_dir, "sh_ml.tmpl")):
        orig = eccodes.codes_samples_path()
        eccodes.codes_set_samples_path(ifs_dir)
        try:
            gid = eccodes.codes_grib_new_from_samples("sh_ml")
            try:
                ifs_tpl = bytes(eccodes.codes_get_message(gid))
                ifs_j = eccodes.codes_get(gid, "J")
            finally:
                eccodes.codes_release(gid)
        finally:
            eccodes.codes_set_samples_path(orig)
        ifs_vals = _make_sh_values(ifs_j, seed=454, dtype=np.float64)
        ifs_cloned = gribx.encode_grib2(ifs_vals, template=ifs_tpl)
        _, ifs_ec = _eccodes_decode(ifs_cloned)
        ifs_gx = gribx.GribIndex.from_bytes(ifs_cloned).decode_one(0, dtype="float64")
        _assert_exact_with_nans(ifs_gx, ifs_ec, atol=0.0)
        _assert_exact_with_nans(ifs_gx, ifs_vals, atol=0.0)


# ---------------------------------------------------------------------------
# 2. GRIB1 grid_ieee
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision,use_f32", [(1, True), (2, False)])
@pytest.mark.parametrize("with_bitmap", [False, True])
def test_grib1_grid_ieee_roundtrip_and_eccodes_parity(
    precision: int,
    use_f32: bool,
    with_bitmap: bool,
):
    rng = np.random.default_rng(455 + precision)
    vals = (250.0 + 25.0 * rng.standard_normal((6, 8))).astype(
        np.float32 if use_f32 else np.float64
    )
    if with_bitmap:
        vals[0, 2] = np.nan
        vals[3, 5] = np.nan
        vals[5, 7] = np.nan
    expected = vals.astype(np.float64)

    raw = gribx.encode_grib2(
        vals,
        edition=1,
        packing="grid_ieee",
        precision=precision,
        **_regular_ll_meta(8, 6),
    )
    gi = gribx.GribIndex.from_bytes(raw)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 1
    assert m0["packingType"] == "grid_ieee"
    assert m0["numberOfMissing"] == (3 if with_bitmap else 0)

    gx_vals = gi.decode_one(0, dtype="float64").reshape(6, 8)
    _assert_exact_with_nans(gx_vals, expected, atol=0.0)

    ec_info, ec_vals = _eccodes_decode(raw)
    assert ec_info["edition"] == 1
    assert ec_info["packingType"] == "grid_ieee"
    assert ec_info["precision"] == precision
    _assert_exact_with_nans(gx_vals, ec_vals.reshape(6, 8), atol=0.0)
    _assert_exact_with_nans(ec_vals.reshape(6, 8), expected, atol=0.0)


def test_grib1_grid_ieee_reduced_gg_template_to_grib_and_repack(tmp_path):
    pl = [4, 8, 8, 4]
    npts = sum(pl)
    rng = np.random.default_rng(456)
    vals1 = 270.0 + 10.0 * rng.random(npts)
    vals1[5] = np.nan
    vals2 = 280.0 + 12.0 * rng.random(npts)
    vals2[11] = np.nan

    # encode_grib1_message directly with precision=2
    tpl_g1 = gribx.encode_grib1_message(
        vals1,
        {
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "surface",
            "gridType": "reduced_gg",
            "N": 2,
            "pl": pl,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="grid_ieee",
        precision=2,
    )
    # Template cloning preserves local sec1 & reduced_gg GDS + precision=2
    cloned = gribx.encode_grib1_message(
        vals2,
        template=tpl_g1,
        key_overrides={"shortName": "z", "dataDate": 20250102},
    )
    gi = gribx.GribIndex.from_bytes(cloned)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 1
    assert m0["packingType"] == "grid_ieee"
    assert m0["shortName"] == "z"
    assert m0["dataDate"] == 20250102
    assert m0["pl"] == pl
    _assert_exact_with_nans(gi.decode_one(0, dtype="float64"), vals2, atol=0.0)
    ec_info, ec_vals = _eccodes_decode(cloned)
    assert ec_info["precision"] == 2
    _assert_exact_with_nans(ec_vals, vals2, atol=0.0)

    # to_grib(..., edition=1, packing="grid_ieee", precision=2)
    da = xr.DataArray(
        vals2.reshape(4, 6),
        dims=("latitude", "longitude"),
        coords={"latitude": np.linspace(45.0, 30.0, 4), "longitude": np.linspace(100.0, 125.0, 6)},
        name="t",
    )
    out_g1 = tmp_path / "g1_ieee64.grib1"
    gribx.to_grib(da, out_g1, edition=1, packing="grid_ieee", precision=2)
    gi_f = gribx.GribIndex.open(str(out_g1))
    assert gi_f.meta_one(0)["edition"] == 1
    assert gi_f.meta_one(0)["packingType"] == "grid_ieee"
    _assert_exact_with_nans(gi_f.decode_one(0, dtype="float64").reshape(4, 6), vals2.reshape(4, 6), atol=0.0)

    # repack_grib: grid_simple -> grid_ieee (64-bit) -> grid_simple on GRIB1 reduced_gg
    rgg_simple = tmp_path / "rgg_simple.grib1"
    rgg_ieee = tmp_path / "rgg_ieee64.grib1"
    rgg_back = tmp_path / "rgg_back.grib1"
    rgg_simple.write_bytes(
        gribx.encode_grib1_message(
            vals2,
            {
                "centre": "ecmf",
                "shortName": "t",
                "typeOfLevel": "surface",
                "gridType": "reduced_gg",
                "N": 2,
                "pl": pl,
            },
            bits_per_value=16,
        )
    )
    gribx.repack_grib(str(rgg_simple), str(rgg_ieee), packing="grid_ieee", bits_per_value=64)
    assert gribx.GribIndex.open(str(rgg_ieee)).meta_one(0)["packingType"] == "grid_ieee"
    src_vals = gribx.GribIndex.open(str(rgg_simple)).decode_one(0, dtype="float64")
    rep_vals = gribx.GribIndex.open(str(rgg_ieee)).decode_one(0, dtype="float64")
    _assert_exact_with_nans(rep_vals, src_vals, atol=0.0)
    ec_r_info, ec_r_vals = _eccodes_decode(rgg_ieee.read_bytes())
    assert ec_r_info["precision"] == 2
    _assert_exact_with_nans(rep_vals, ec_r_vals, atol=0.0)

    gribx.repack_grib(str(rgg_ieee), str(rgg_back), packing="grid_simple", bits_per_value=16)
    assert gribx.GribIndex.open(str(rgg_back)).meta_one(0)["packingType"] == "grid_simple"


# ---------------------------------------------------------------------------
# 3. GRIB1 grid_second_order
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "packing,expected_ptype,expected_spd,expected_boustro",
    [
        ("grid_second_order", "grid_second_order", 2, False),
        ("grid_second_order_no_SPD", "grid_second_order_no_SPD", 0, False),
        ("grid_second_order_SPD1", "grid_second_order", 1, False),
        ("grid_second_order_SPD2", "grid_second_order", 2, False),
        ("grid_second_order_SPD3", "grid_second_order", 3, False),
        ("grid_second_order_boustrophedonic", "grid_second_order", 2, True),
        ("grid_second_order_no_boustrophedonic", "grid_second_order", 2, False),
    ],
)
@pytest.mark.parametrize("with_bitmap", [False, True])
def test_grib1_grid_second_order_variants_and_eccodes_parity(
    packing: str,
    expected_ptype: str,
    expected_spd: int,
    expected_boustro: bool,
    with_bitmap: bool,
):
    rng = np.random.default_rng(457)
    vals = (265.0 + 20.0 * np.sin(np.linspace(0.0, 6.0, 48))).reshape(6, 8) + 0.5 * rng.random((6, 8))
    if with_bitmap:
        vals[1, 0] = np.nan  # odd row col 0 exercises boustrophedonic bitmap reversal
        vals[3, 7] = np.nan
        vals[4, 4] = np.nan

    raw = gribx.encode_grib2(
        vals,
        edition=1,
        packing=packing,
        bits_per_value=16,
        **_regular_ll_meta(8, 6),
    )
    gi = gribx.GribIndex.from_bytes(raw)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 1
    assert m0["packingType"] == expected_ptype
    assert m0["numberOfMissing"] == (3 if with_bitmap else 0)

    gx_vals = gi.decode_one(0, dtype="float64").reshape(6, 8)
    _assert_exact_with_nans(gx_vals, vals, atol=5e-3)

    ec_info, ec_vals = _eccodes_decode(raw)
    assert ec_info["edition"] == 1
    assert ec_info["orderOfSPD"] == expected_spd
    assert ec_info["boustrophedonicOrdering"] == int(expected_boustro)
    _assert_exact_with_nans(gx_vals, ec_vals.reshape(6, 8), atol=0.0)


def test_grib1_second_order_reduced_gg_constant_all_nan_template_to_grib_and_repack(tmp_path):
    pl = [4, 8, 8, 4]
    npts = sum(pl)
    rng = np.random.default_rng(458)
    vals1 = 260.0 + 15.0 * rng.random(npts)
    vals1[5] = np.nan
    vals2 = 275.0 + 10.0 * rng.random(npts)
    vals2[9] = np.nan

    # reduced_gg with grid_second_order (non-boustro) + template cloning: gribx + ecCodes parity
    tpl_rgg = gribx.encode_grib1_message(
        vals1,
        {
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "surface",
            "gridType": "reduced_gg",
            "N": 2,
            "pl": pl,
        },
        packing="grid_second_order",
        bits_per_value=16,
    )
    cloned_rgg = gribx.encode_grib1_message(
        vals2,
        template=tpl_rgg,
        key_overrides={"shortName": "z"},
    )
    gi_rgg = gribx.GribIndex.from_bytes(cloned_rgg)
    m_rgg = gi_rgg.meta_one(0)
    assert m_rgg["edition"] == 1
    assert m_rgg["packingType"] == "grid_second_order"
    assert m_rgg["shortName"] == "z"
    assert m_rgg["pl"] == pl
    gx_rgg = gi_rgg.decode_one(0, dtype="float64")
    _assert_exact_with_nans(gx_rgg, vals2, atol=5e-3)
    ec_rgg_info, ec_rgg_vals = _eccodes_decode(cloned_rgg)
    assert ec_rgg_info["boustrophedonicOrdering"] == 0
    assert ec_rgg_info["orderOfSPD"] == 2
    _assert_exact_with_nans(gx_rgg, ec_rgg_vals, atol=0.0)

    # reduced_gg with boustrophedonic + template cloning:
    # ecCodes C data_apply_boustrophedonic segfaults on GRIB1 reduced_gg (Ni=missing),
    # so verify round-trip via gribx; non-boustro reduced_gg and regular_ll boustro are
    # cross-checked against ecCodes above and below.
    tpl_so = gribx.encode_grib1_message(
        vals1,
        {
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "surface",
            "gridType": "reduced_gg",
            "N": 2,
            "pl": pl,
        },
        packing="grid_second_order_boustrophedonic",
        bits_per_value=16,
    )
    cloned = gribx.encode_grib1_message(
        vals2,
        template=tpl_so,
        key_overrides={"shortName": "z"},
    )
    gi = gribx.GribIndex.from_bytes(cloned)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 1
    assert m0["packingType"] == "grid_second_order"
    assert m0["shortName"] == "z"
    assert m0["pl"] == pl
    gx_cloned = gi.decode_one(0, dtype="float64")
    _assert_exact_with_nans(gx_cloned, vals2, atol=5e-3)

    # Constant and all-NaN fields in GRIB1 grid_second_order
    const_vals = np.full((6, 8), 273.15, dtype=np.float64)
    raw_const = gribx.encode_grib2(
        const_vals,
        edition=1,
        packing="grid_second_order",
        bits_per_value=16,
        **_regular_ll_meta(8, 6),
    )
    gx_const = gribx.GribIndex.from_bytes(raw_const).decode_one(0, dtype="float64").reshape(6, 8)
    _, ec_const = _eccodes_decode(raw_const)
    _assert_exact_with_nans(gx_const, ec_const.reshape(6, 8), atol=0.0)
    _assert_exact_with_nans(gx_const, const_vals, atol=1e-3)

    nan_vals = np.full((6, 8), np.nan, dtype=np.float64)
    raw_nan = gribx.encode_grib2(
        nan_vals,
        edition=1,
        packing="grid_second_order_boustrophedonic",
        bits_per_value=16,
        **_regular_ll_meta(8, 6),
    )
    gx_nan = gribx.GribIndex.from_bytes(raw_nan).decode_one(0, dtype="float64")
    _, ec_nan = _eccodes_decode(raw_nan)
    assert np.all(np.isnan(gx_nan))
    assert np.all(np.isnan(ec_nan))

    # to_grib(..., edition=1, packing="grid_second_order_boustrophedonic")
    da = xr.DataArray(
        (260.0 + np.arange(48, dtype=np.float64)).reshape(6, 8),
        dims=("latitude", "longitude"),
        coords={"latitude": np.linspace(45.0, 20.0, 6), "longitude": np.linspace(100.0, 135.0, 8)},
        name="t",
    )
    out_so = tmp_path / "g1_so.grib1"
    gribx.to_grib(da, out_so, edition=1, packing="grid_second_order_boustrophedonic", bits_per_value=16)
    gi_so = gribx.GribIndex.open(str(out_so))
    assert gi_so.meta_one(0)["edition"] == 1
    assert gi_so.meta_one(0)["packingType"] == "grid_second_order"
    _, ec_so = _eccodes_decode(out_so.read_bytes())
    _assert_exact_with_nans(gi_so.decode_one(0, dtype="float64"), ec_so, atol=0.0)

    # repack_grib: grid_simple -> grid_second_order_boustrophedonic -> grid_ieee (64-bit)
    src_g1 = tmp_path / "src_g1.grib1"
    rep_so = tmp_path / "rep_so.grib1"
    rep_ieee = tmp_path / "rep_ieee.grib1"
    src_g1.write_bytes(
        gribx.encode_grib2(
            da.values,
            edition=1,
            packing="grid_simple",
            bits_per_value=16,
            **_regular_ll_meta(8, 6),
        )
    )
    gribx.repack_grib(str(src_g1), str(rep_so), packing="grid_second_order_boustrophedonic", bits_per_value=16)
    assert gribx.GribIndex.open(str(rep_so)).meta_one(0)["packingType"] == "grid_second_order"
    dec_so = gribx.GribIndex.open(str(rep_so)).decode_one(0, dtype="float64")
    ec_rep_info, ec_rep_so = _eccodes_decode(rep_so.read_bytes())
    assert ec_rep_info["boustrophedonicOrdering"] == 1
    _assert_exact_with_nans(dec_so, ec_rep_so, atol=0.0)

    gribx.repack_grib(str(rep_so), str(rep_ieee), packing="grid_ieee", bits_per_value=64)
    dec_ieee = gribx.GribIndex.open(str(rep_ieee)).decode_one(0, dtype="float64")
    _assert_exact_with_nans(dec_ieee, dec_so, atol=0.0)


def test_ieee_64bit_auto_values_dtype_and_metadata_precision(tmp_path) -> None:
    # 1. GRIB1 64-bit grid_ieee preserves float64 via open_dataset(..., values_dtype="auto")
    vals64 = (260.0 + np.arange(12, dtype=np.float64) * 1e-11).reshape(3, 4)
    g1_path = tmp_path / "g1_ieee64_auto.grib1"
    g1_path.write_bytes(
        gribx.encode_grib1_message(
            vals64,
            {
                "centre": "ecmf",
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
                **_regular_ll_meta(4, 3),
            },
            packing="grid_ieee",
            bits_per_value=64,
        )
    )
    assert gribx.GribIndex.open(str(g1_path)).meta_one(0)["precision"] == 2
    ds_g1 = gribx.open_dataset(g1_path, values_dtype="auto")
    try:
        assert ds_g1["t"].dtype == np.float64
        np.testing.assert_array_equal(ds_g1["t"].values, vals64)
    finally:
        ds_g1.close()

    # 2. GRIB2 64-bit spectral_ieee (DRT 50000) reports precision=2 and preserves float64
    j = 4
    n_vals = (j + 1) * (j + 2)
    sh64 = np.linspace(1.0 + 1e-12, 2.0 + 2e-12, n_vals, dtype=np.float64)
    sh64_path = tmp_path / "sh_ieee64.grib2"
    sh64_path.write_bytes(
        gribx.encode_grib2(
            sh64,
            packing="spectral_ieee",
            bits_per_value=64,
            centre="ecmf",
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=500,
            dataDate=20240601,
            dataTime=0,
            gridType="sh",
            J=j,
            K=j,
            M=j,
        )
    )
    sh32_path = tmp_path / "sh_ieee32.grib2"
    sh32_path.write_bytes(
        gribx.encode_grib2(
            sh64,
            packing="spectral_ieee",
            bits_per_value=32,
            centre="ecmf",
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=500,
            dataDate=20240601,
            dataTime=0,
            gridType="sh",
            J=j,
            K=j,
            M=j,
        )
    )
    assert gribx.GribIndex.open(str(sh64_path)).meta_one(0)["precision"] == 2
    assert gribx.GribIndex.open(str(sh32_path)).meta_one(0)["precision"] == 1

    ds_sh64 = gribx.open_dataset(sh64_path, values_dtype="auto")
    ds_sh32 = gribx.open_dataset(sh32_path, values_dtype="auto")
    try:
        assert ds_sh64["t"].dtype == np.float64
        np.testing.assert_array_equal(ds_sh64["t"].values, sh64)
        assert ds_sh32["t"].dtype == np.float32
    finally:
        ds_sh64.close()
        ds_sh32.close()
