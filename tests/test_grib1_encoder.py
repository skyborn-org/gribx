"""Comprehensive tests for GRIB1 reduced_gg, sh (spectral_simple/spectral_complex), and template cloning."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def test_grib1_reduced_gaussian_roundtrip_and_eccodes_parity(tmp_path):
    pl = [4, 8, 8, 4]
    npts = sum(pl)
    vals = 260.0 + np.linspace(0.0, 23.0, npts, dtype=np.float64)
    pv = [0.0, 1000.0, 0.5, 0.25]

    raw = gribx.encode_grib1_message(
        vals,
        {
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "hybrid",
            "level": 3,
            "dataDate": 20240601,
            "dataTime": 1200,
            "gridType": "reduced_gg",
            "N": 2,
            "pl": pl,
            "pv": pv,
        },
        bits_per_value=16,
    )
    idx = gribx.GribIndex.from_bytes(raw, read_pv=True)
    meta = idx.meta_one(0)
    assert meta["edition"] == 1
    assert meta["gridType"] == "reduced_gg"
    assert meta["pl"] == pl
    assert meta["N"] == 2
    assert meta["PLPresent"] == 1
    assert meta["PVPresent"] == 1
    assert meta["pv"] == pytest.approx(pv)
    np.testing.assert_allclose(idx.decode_one(0, dtype="float64"), vals, atol=1e-2)

    # Also test to_grib(..., edition=1) on reduced_gg DataArray
    da = xr.DataArray(
        vals,
        dims=("values",),
        name="t",
        attrs={"GRIB_gridType": "reduced_gg", "GRIB_pl": pl, "GRIB_N": 2, "GRIB_typeOfLevel": "surface"},
    )
    out_path = tmp_path / "rgg_g1.grib1"
    gribx.to_grib(da, out_path, edition=1, bits_per_value=16)
    idx_f = gribx.GribIndex.open(str(out_path))
    assert idx_f.meta_one(0)["edition"] == 1
    assert idx_f.meta_one(0)["gridType"] == "reduced_gg"
    assert idx_f.meta_one(0)["pl"] == pl
    np.testing.assert_allclose(idx_f.decode_one(0, dtype="float64"), vals, atol=1e-2)

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "edition") == 1
        assert eccodes.codes_get(gid, "gridType") == "reduced_gg"
        assert eccodes.codes_get_array(gid, "pl").tolist() == pl
        assert eccodes.codes_get_array(gid, "pv").tolist() == pytest.approx(pv)
        np.testing.assert_allclose(eccodes.codes_get_values(gid), vals, atol=1e-2)
    finally:
        eccodes.codes_release(gid)


@pytest.mark.parametrize(
    "packing,expected_ptype",
    [
        ("spectral_simple", "spectral_simple"),
        ("spectral_complex", "spectral_complex"),
    ],
)
def test_grib1_spherical_harmonics_roundtrip_and_eccodes_parity(packing: str, expected_ptype: str):
    j = 10
    n_vals = (j + 1) * (j + 2)
    rng = np.random.default_rng(35)
    vals = np.zeros(n_vals, dtype=np.float64)
    idx = 0
    for m in range(j + 1):
        for n in range(m, j + 1):
            scale = 1.0 / (1.0 + n * (n + 1) * 0.05)
            vals[idx] = 100.0 if n == 0 else rng.normal(0.0, scale)
            vals[idx + 1] = 0.0 if m == 0 else rng.normal(0.0, scale)
            idx += 2

    meta = {
        "centre": "ecmf",
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "dataDate": 20240602,
        "dataTime": 0,
        "gridType": "sh",
        "pentagonalResolutionParameterJ": j,
        "pentagonalResolutionParameterK": j,
        "pentagonalResolutionParameterM": j,
    }
    raw = gribx.encode_grib2(vals, edition=1, packing=packing, bits_per_value=16, **meta)
    gi = gribx.GribIndex.from_bytes(raw)
    m0 = gi.meta_one(0)
    assert m0["edition"] == 1
    assert m0["gridType"] == "sh"
    assert m0["packingType"] == expected_ptype
    assert m0["J"] == j
    assert m0["K"] == j
    assert m0["M"] == j
    dec = gi.decode_one(0, dtype="float64")
    np.testing.assert_allclose(dec, vals, atol=1e-2)

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        assert eccodes.codes_get(gid, "edition") == 1
        assert eccodes.codes_get(gid, "packingType") == expected_ptype
        assert eccodes.codes_get(gid, "J") == j
        np.testing.assert_allclose(eccodes.codes_get_values(gid), vals, atol=1e-2)
    finally:
        eccodes.codes_release(gid)


def test_grib1_template_cloning_preserves_local_sec1_and_gds_and_overrides(tmp_path):
    pl = [4, 8, 8, 4]
    vals = 250.0 + np.linspace(0.0, 23.0, sum(pl), dtype=np.float64)
    base = gribx.encode_grib1_message(
        vals,
        {
            "centre": "ecmf",
            "subCentre": 2,
            "table2Version": 128,
            "indicatorOfParameter": 130,
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240101,
            "dataTime": 600,
            "gridType": "reduced_gg",
            "pl": pl,
        },
        bits_per_value=12,
        decimal_scale_factor=1,
    )

    # Inject local Section 1 extension bytes (sec1[28..]) into GRIB1 template
    s1_len = int.from_bytes(base[8:11], "big")
    assert s1_len == 28
    local_ext = b"\x01\x02\x03\x04ecmwf-g1-local"
    new_s1 = bytearray(base[8 : 8 + s1_len] + local_ext)
    new_s1[0:3] = len(new_s1).to_bytes(3, "big")
    tpl_body = base[:8] + bytes(new_s1) + base[8 + s1_len :]
    tpl = bytearray(tpl_body)
    tpl[4:7] = len(tpl).to_bytes(3, "big")
    tpl_bytes = bytes(tpl)

    new_vals = 270.0 + np.linspace(0.0, 23.0, sum(pl), dtype=np.float64)
    cloned = gribx.encode_grib1_message(
        new_vals,
        template=tpl_bytes,
        key_overrides={
            "centre": "kwbc",
            "shortName": "z",
            "level": 850,
            "dataDate": 20250715,
            "dataTime": 1800,
            "stepType": "accum",
            "stepRange": "6-12",
        },
    )
    cloned_s1_len = int.from_bytes(cloned[8:11], "big")
    assert cloned[8 + 28 : 8 + cloned_s1_len] == local_ext

    # Unsupported key in GRIB1 key_overrides raises ValueError naming that key
    with pytest.raises(ValueError, match="gridType"):
        gribx.encode_grib1_message(new_vals, template=tpl_bytes, key_overrides={"gridType": "regular_ll"})

    meta = gribx.GribIndex.from_bytes(cloned).meta_one(0)
    assert meta["edition"] == 1
    assert meta["centre"] == "kwbc"
    assert meta["shortName"] == "z"
    assert meta["level"] == 850
    assert meta["dataDate"] == 20250715
    assert meta["dataTime"] == 1800
    assert meta["startStep"] == 6
    assert meta["endStep"] == 12
    assert meta["bitsPerValue"] == 12
    assert meta["gridType"] == "reduced_gg"
    assert meta["pl"] == pl
    np.testing.assert_allclose(
        gribx.GribIndex.from_bytes(cloned).decode_one(0, dtype="float64"),
        new_vals,
        atol=0.1,
    )

    # Constant GRIB1 template (bpv=0) auto-upgrades to 16 bits for non-constant values
    const_tpl = gribx.encode_grib1_message(
        np.full(sum(pl), 273.15, dtype=np.float64),
        {"centre": "ecmf", "shortName": "t", "typeOfLevel": "surface", "gridType": "reduced_gg", "pl": pl},
        bits_per_value=0,
    )
    assert gribx.GribIndex.from_bytes(const_tpl).meta_one(0)["bitsPerValue"] == 0
    upgraded = gribx.encode_grib2(new_vals, edition=1, template=const_tpl)
    assert gribx.GribIndex.from_bytes(upgraded).meta_one(0)["bitsPerValue"] == 16
    np.testing.assert_allclose(
        gribx.GribIndex.from_bytes(upgraded).decode_one(0, dtype="float64"), new_vals, atol=1e-2
    )

    # write_grib2_messages(..., edition=1) with template & spectral_complex
    j = 6
    sh_vals = np.linspace(1.0, 10.0, (j + 1) * (j + 2), dtype=np.float64)
    sh_tpl = gribx.encode_grib1_message(
        sh_vals,
        {
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "gridType": "sh",
            "J": j,
        },
        packing="spectral_simple",
        bits_per_value=16,
    )
    batch_path = tmp_path / "g1_batch.grib1"
    gribx.write_grib2_messages(
        str(batch_path),
        [
            (new_vals, {"shortName": "t"}, None, None, None, tpl_bytes, 1, 0),
            (sh_vals, {"level": 700}, "spectral_complex", 16, 0, sh_tpl, 1, 0),
        ],
        edition=1,
    )
    b_idx = gribx.GribIndex.open(str(batch_path))
    assert len(b_idx) == 2
    assert b_idx.meta_one(0)["gridType"] == "reduced_gg"
    assert b_idx.meta_one(1)["packingType"] == "spectral_complex"
    assert b_idx.meta_one(1)["level"] == 700

    # Decode-only GRIB1 template (grid_ieee flag 0x30) rejects unless packing= is overridden
    bad_g1 = bytearray(base)
    s2_len = int.from_bytes(bad_g1[8 + s1_len : 8 + s1_len + 3], "big")
    s4_off = 8 + s1_len + s2_len
    bad_g1[s4_off + 3] = 0x30
    with pytest.raises(ValueError, match="grid_ieee"):
        gribx.encode_grib1_message(new_vals, template=bytes(bad_g1))
    ok_g1 = gribx.encode_grib1_message(new_vals, template=bytes(bad_g1), packing="simple", bits_per_value=16)
    assert gribx.GribIndex.from_bytes(ok_g1).meta_one(0)["packingType"] == "grid_simple"
