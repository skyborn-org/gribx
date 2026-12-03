"""Round-trip GRIB2 writing tests (zero-ecCodes pure-Rust + ecCodes/cfgrib oracle checks)."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _make_latlon_da(
    name: str = "t",
    *,
    lats: np.ndarray | None = None,
    lons: np.ndarray | None = None,
    data: np.ndarray | None = None,
    attrs: dict | None = None,
) -> xr.DataArray:
    if lats is None:
        lats = np.array([20.0, 10.0, 0.0, -10.0], dtype=np.float64)
    if lons is None:
        lons = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    if data is None:
        rng = np.random.default_rng(42)
        data = 260.0 + 30.0 * rng.random((lats.size, lons.size))
    return xr.DataArray(
        data,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name=name,
        attrs=attrs or {},
    )


def test_lookup_grib2_param_standard_vars():
    for sn in ("t", "u", "v", "q", "z", "gh", "sp", "msl", "r", "w", "vo", "d", "2t", "10u", "10v", "tp"):
        spec = gribx.lookup_grib2_param(short_name=sn)
        assert spec is not None, f"lookup failed for {sn!r}"
        assert set(spec.keys()) == {"discipline", "parameterCategory", "parameterNumber"}
        for v in spec.values():
            assert 0 <= v <= 255

    assert gribx.lookup_grib2_param(short_name="nonexistent_var_xyz") is None


@pytest.mark.parametrize(
    "packing,kwargs,atol",
    [
        ("simple", {"bits_per_value": 16}, 1e-2),
        ("simple", {"bits_per_value": 24}, 1e-5),
        ("complex", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial_1", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial", {"bits_per_value": 24}, 1e-5),
        ("ieee", {"precision": 1}, 1e-5),
        ("ieee", {"precision": 2}, 0.0),
        ("png", {"bits_per_value": 8}, 0.25),
        ("png", {"bits_per_value": 16}, 1e-2),
        ("png", {"bits_per_value": 24}, 1e-5),
        ("ccsds", {"bits_per_value": 12}, 2e-2),
        ("ccsds", {"bits_per_value": 16}, 1e-2),
        ("ccsds", {"bits_per_value": 24}, 1e-5),
    ],
)
def test_roundtrip_all_packings_pure(tmp_path, packing, kwargs, atol):
    lats = np.linspace(50.0, 10.0, 5)
    lons = np.linspace(0.0, 40.0, 5)
    arr = np.linspace(250.0, 310.0, 25, dtype=np.float64).reshape(5, 5)
    da = _make_latlon_da("t", lats=lats, lons=lons, data=arr)
    ds = xr.Dataset(
        {"t": da},
        attrs={"GRIB_centre": "ecmf"},
    )
    out = tmp_path / f"pack_{packing}.grib2"
    gribx.to_grib(ds, out, no_warn=True, packing=packing, **kwargs)

    values_dtype = "float64" if packing == "ieee" and kwargs.get("precision") == 2 else "float32"
    ds_back = xr.open_dataset(
        out,
        engine="gribx",
        backend_kwargs={"values_dtype": values_dtype},
    ).load()
    assert "t" in ds_back
    np.testing.assert_allclose(ds_back["t"].values, arr, rtol=0.0, atol=atol)
    np.testing.assert_allclose(ds_back["latitude"].values, lats, atol=1e-6)
    np.testing.assert_allclose(ds_back["longitude"].values, lons, atol=1e-6)


@pytest.mark.parametrize("packing", ["simple", "ccsds", "complex", "complex_spatial", "complex_spatial_1"])
def test_roundtrip_nan_bitmap_constant_and_all_nan(tmp_path, packing):
    lats = np.array([30.0, 20.0, 10.0])
    lons = np.array([10.0, 20.0, 30.0, 40.0])

    # Partial NaN bitmap
    arr_nan = np.array(
        [
            [270.0, np.nan, 275.0, 280.0],
            [np.nan, 285.0, np.nan, 290.0],
            [295.0, 300.0, 305.0, np.nan],
        ],
        dtype=np.float64,
    )
    # Constant field
    arr_const = np.full((3, 4), 273.15, dtype=np.float64)
    # All-NaN field
    arr_all_nan = np.full((3, 4), np.nan, dtype=np.float64)

    ds = xr.Dataset(
        {
            "t": _make_latlon_da("t", lats=lats, lons=lons, data=arr_nan),
            "u": _make_latlon_da("u", lats=lats, lons=lons, data=arr_const),
            "v": _make_latlon_da("v", lats=lats, lons=lons, data=arr_all_nan),
        }
    )
    out = tmp_path / f"special_fields_{packing}.grib2"
    gribx.to_grib(ds, out, no_warn=True, packing=packing, bits_per_value=16)

    ds_back = xr.open_dataset(out, engine="gribx").load()
    np.testing.assert_array_equal(np.isnan(ds_back["t"].values), np.isnan(arr_nan))
    np.testing.assert_allclose(ds_back["t"].values, arr_nan, atol=1e-2, equal_nan=True)
    np.testing.assert_allclose(ds_back["u"].values, arr_const, atol=1e-5)
    assert np.all(np.isnan(ds_back["v"].values))


def test_roundtrip_multilevel_time_step_ensemble_pure(tmp_path):
    times = np.array(["2024-01-15T00:00", "2024-01-15T12:00"], dtype="datetime64[ns]")
    steps = np.array([0, 6], dtype="timedelta64[h]")
    numbers = np.array([1, 2], dtype=np.int64)
    levels = np.array([1000.0, 850.0, 500.0], dtype=np.float64)
    lats = np.array([40.0, 30.0, 20.0])
    lons = np.array([0.0, 10.0, 20.0])

    rng = np.random.default_rng(7)
    data = 240.0 + 50.0 * rng.random((2, 2, 2, 3, 3, 3))
    da = xr.DataArray(
        data,
        dims=("number", "time", "step", "isobaricInhPa", "latitude", "longitude"),
        coords={
            "number": numbers,
            "time": times,
            "step": steps,
            "isobaricInhPa": levels,
            "latitude": lats,
            "longitude": lons,
        },
        name="t",
    )
    out = tmp_path / "hypercube.grib2"
    gribx.to_grib(da, out, no_warn=True, packing="ieee", precision=2)

    ds_back = xr.open_dataset(
        out,
        engine="gribx",
        backend_kwargs={"values_dtype": "float64"},
    ).load()
    assert dict(ds_back["t"].sizes) == {
        "number": 2,
        "time": 2,
        "step": 2,
        "isobaricInhPa": 3,
        "latitude": 3,
        "longitude": 3,
    }
    np.testing.assert_array_equal(ds_back["number"].values, numbers)
    np.testing.assert_array_equal(ds_back["time"].values, times)
    np.testing.assert_array_equal(ds_back["step"].values, steps)
    # gribx stores isobaricInhPa in decreasing order (1000, 850, 500)
    np.testing.assert_allclose(ds_back["isobaricInhPa"].values, levels, atol=1e-6)
    np.testing.assert_allclose(ds_back["t"].values, data, rtol=0.0, atol=0.0)


def test_roundtrip_sn_ns_and_negative_longitudes(tmp_path):
    lats_sn = np.array([-20.0, -10.0, 0.0, 10.0, 20.0])
    lons_neg = np.array([-30.0, -20.0, -10.0, 0.0, 10.0])
    arr_sn = np.arange(25, dtype=np.float64).reshape(5, 5) + 270.0
    da_sn = _make_latlon_da("2t", lats=lats_sn, lons=lons_neg, data=arr_sn)

    out_sn = tmp_path / "sn_neglon.grib2"
    gribx.to_grib(da_sn, out_sn, no_warn=True, packing="ieee", precision=1)

    idx = gribx.GribIndex.open(str(out_sn))
    meta = idx.meta_one(0)
    assert meta["jScansPositively"] == 1
    assert meta["iScansNegatively"] == 0

    ds_sn = xr.open_dataset(out_sn, engine="gribx").load()
    np.testing.assert_allclose(ds_sn["latitude"].values, lats_sn, atol=1e-6)
    np.testing.assert_allclose(ds_sn["t2m"].values, arr_sn, atol=1e-4)

    # N->S and negative i-scan
    lats_ns = np.array([20.0, 10.0, 0.0])
    lons_rev = np.array([20.0, 10.0, 0.0])
    arr_ns = np.arange(9, dtype=np.float64).reshape(3, 3) + 10.0
    da_ns = _make_latlon_da("u", lats=lats_ns, lons=lons_rev, data=arr_ns)
    out_ns = tmp_path / "ns_ineg.grib2"
    gribx.to_grib(da_ns, out_ns, no_warn=True, packing="ieee", precision=1)
    idx_ns = gribx.GribIndex.open(str(out_ns))
    assert idx_ns.meta_one(0)["jScansPositively"] == 0
    assert idx_ns.meta_one(0)["iScansNegatively"] == 1
    ds_ns = xr.open_dataset(out_ns, engine="gribx").load()
    np.testing.assert_allclose(ds_ns["u"].values, arr_ns, atol=1e-5)


def test_roundtrip_regular_gg_and_reduced_gg(tmp_path):
    # Synthetic N=4 regular_gg (8 latitudes, 16 longitudes) using Gauss-Legendre roots
    n = 4
    ny, nx = 2 * n, 4 * n
    lons = np.linspace(0.0, 360.0 - 360.0 / nx, nx)
    roots, _ = np.polynomial.legendre.leggauss(ny)
    gg_lats = np.degrees(np.arcsin(roots))[::-1]

    vals_gg = np.linspace(250.0, 300.0, ny * nx).reshape(ny, nx)
    da_gg = _make_latlon_da("t", lats=gg_lats, lons=lons, data=vals_gg)
    out_gg = tmp_path / "reg_gg.grib2"
    gribx.to_grib(da_gg, out_gg, no_warn=True, packing="ieee", precision=2)
    ds_gg = xr.open_dataset(
        out_gg,
        engine="gribx",
        backend_kwargs={"values_dtype": "float64"},
    ).load()
    assert ds_gg["t"].attrs["GRIB_gridType"] == "regular_gg"
    np.testing.assert_allclose(ds_gg["t"].values, vals_gg, atol=0.0)

    # reduced_gg with pl
    pl = [4, 8, 12, 16, 16, 12, 8, 4]
    npts = sum(pl)
    vals_rgg = np.linspace(1.0, float(npts), npts, dtype=np.float64)
    da_rgg = xr.DataArray(
        vals_rgg,
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 4,
            "GRIB_pl": np.array(pl, dtype=np.int64),
            "GRIB_shortName": "sp",
            "GRIB_typeOfLevel": "surface",
        },
        name="sp",
    )
    out_rgg = tmp_path / "red_gg.grib2"
    gribx.to_grib(da_rgg, out_rgg, no_warn=True, packing="ieee", precision=2)
    ds_rgg = xr.open_dataset(
        out_rgg,
        engine="gribx",
        backend_kwargs={"values_dtype": "float64"},
    ).load()
    assert ds_rgg["sp"].attrs["GRIB_gridType"] == "reduced_gg"
    assert list(ds_rgg["sp"].attrs["GRIB_pl"]) == pl
    np.testing.assert_allclose(ds_rgg["sp"].values, vals_rgg, atol=0.0)


def test_roundtrip_hybrid_pv_and_template_and_append(tmp_path):
    pv = [0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0]
    lats = np.array([30.0, 20.0])
    lons = np.array([0.0, 10.0, 20.0])
    vals_h1 = np.array([[[250.0, 255.0, 260.0], [265.0, 270.0, 275.0]]], dtype=np.float64)
    da_h1 = xr.DataArray(
        vals_h1,
        dims=("hybrid", "latitude", "longitude"),
        coords={"hybrid": [1], "latitude": lats, "longitude": lons},
        attrs={"GRIB_pv": np.array(pv, dtype=np.float64)},
        name="t",
    )
    out = tmp_path / "hybrid_append.grib2"
    gribx.canonical_dataset_to_grib(da_h1, out, mode="wb", no_warn=True, packing="ieee", precision=1)

    # Append a second variable using mode="ab"
    vals_msl = np.array([[101325.0, 101200.0, 101100.0], [100900.0, 100800.0, 100700.0]])
    da_msl = xr.DataArray(
        vals_msl,
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        attrs={"GRIB_typeOfLevel": "meanSea"},
        name="msl",
    )
    gribx.to_grib(da_msl, out, mode="ab", no_warn=True, packing="ieee", precision=1)

    idx = gribx.GribIndex.open(str(out), read_pv=True)
    assert len(idx) == 2
    m0 = idx.meta_one(0)
    assert m0["typeOfLevel"] == "hybrid"
    np.testing.assert_allclose(m0["pv"], pv, rtol=1e-6)
    assert idx.meta_one(1)["typeOfLevel"] == "meanSea"

    # Template cloning via GribIndex.raw_message
    tmpl = idx.raw_message(0)
    new_vals = np.array([[280.0, 281.0, 282.0], [283.0, 284.0, 285.0]], dtype=np.float64)
    cloned_bytes = gribx.encode_grib2_message(new_vals, None, packing="ieee", precision=2, template=tmpl)
    idx_cloned = gribx.GribIndex.from_bytes(cloned_bytes, read_pv=True)
    assert len(idx_cloned) == 1
    assert idx_cloned.meta_one(0)["shortName"] == "t"
    assert idx_cloned.meta_one(0)["typeOfLevel"] == "hybrid"
    np.testing.assert_allclose(idx_cloned.decode_one(0, dtype="float64").reshape(2, 3), new_vals, atol=0.0)


def test_encode_grib2_convenience_and_errors(tmp_path):
    arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    raw = gribx.encode_grib2(
        arr,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing="ieee",
        precision=2,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    assert len(idx) == 1
    np.testing.assert_allclose(idx.decode_one(0, dtype="float64").reshape(2, 2), arr, atol=0.0)

    with pytest.raises(ValueError, match="empty Dataset"):
        gribx.to_grib(xr.Dataset(), tmp_path / "empty.grib2")

    with pytest.raises(ValueError, match="unsupported file mode"):
        gribx.to_grib(_make_latlon_da("t"), tmp_path / "bad_mode.grib2", mode="rb")

    with pytest.raises(ValueError, match="cannot resolve GRIB2 parameter"):
        gribx.to_grib(_make_latlon_da("totally_unknown_var"), tmp_path / "bad_var.grib2", no_warn=True)


@pytest.mark.parametrize(
    "packing,kwargs,atol",
    [
        ("simple", {"bits_per_value": 16}, 1e-2),
        ("complex", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial_1", {"bits_per_value": 16}, 1e-2),
        ("ieee", {"precision": 1}, 5e-5),
        ("ieee", {"precision": 2}, 5e-5),
        ("png", {"bits_per_value": 16}, 1e-2),
        ("ccsds", {"bits_per_value": 16}, 1e-2),
    ],
)
def test_oracle_eccodes_and_cfgrib_cross_read(tmp_path, packing, kwargs, atol):
    eccodes = pytest.importorskip("eccodes")
    cfgrib = pytest.importorskip("cfgrib")
    _ = cfgrib

    lats = np.array([45.0, 35.0, 25.0], dtype=np.float64)
    lons = np.array([-10.0, 0.0, 10.0, 20.0], dtype=np.float64)
    levels = np.array([850.0, 500.0], dtype=np.float64)
    times = np.array(["2024-03-01T00:00", "2024-03-01T12:00"], dtype="datetime64[ns]")
    steps = np.array([0, 6], dtype="timedelta64[h]")

    rng = np.random.default_rng(123)
    data = 250.0 + 40.0 * rng.random((2, 2, 2, 3, 4))
    data[0, 1, 0, 1, 2] = np.nan

    da = xr.DataArray(
        data,
        dims=("time", "step", "isobaricInhPa", "latitude", "longitude"),
        coords={
            "time": times,
            "step": steps,
            "isobaricInhPa": levels,
            "latitude": lats,
            "longitude": lons,
        },
        name="t",
    )
    out = tmp_path / f"oracle_{packing}.grib2"
    gribx.to_grib(da, out, no_warn=True, packing=packing, **kwargs)

    # 1) Read with ecCodes directly
    msg_count = 0
    with open(out, "rb") as fh:
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            try:
                assert eccodes.codes_get(gid, "edition") == 2
                assert eccodes.codes_get(gid, "shortName") == "t"
                assert eccodes.codes_get(gid, "typeOfLevel") == "isobaricInhPa"
                assert eccodes.codes_get(gid, "gridType") == "regular_ll"
                assert eccodes.codes_get(gid, "Ni") == 4
                assert eccodes.codes_get(gid, "Nj") == 3
                if packing == "ieee" and kwargs.get("precision") == 2:
                    ec_vals = eccodes.codes_get_double_array(gid, "values")
                    assert ec_vals.dtype == np.float64
                msg_count += 1
            finally:
                eccodes.codes_release(gid)
    assert msg_count == 8

    # 2) Read with cfgrib engine (cfgrib returns float32 values)
    ds_cf = xr.open_dataset(out, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    ds_gx = xr.open_dataset(
        out,
        engine="gribx",
        backend_kwargs={"values_dtype": "float64" if packing == "ieee" and kwargs.get("precision") == 2 else "float32"},
    ).load()
    assert set(ds_cf.data_vars) == {"t"}
    np.testing.assert_allclose(ds_cf["t"].values, data, rtol=0.0, atol=atol, equal_nan=True)
    np.testing.assert_allclose(ds_cf["t"].values, ds_gx["t"].values, rtol=0.0, atol=5e-5, equal_nan=True)
    if packing == "ieee" and kwargs.get("precision") == 2:
        np.testing.assert_allclose(ds_gx["t"].values, data, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(ds_cf["isobaricInhPa"].values, levels, atol=1e-6)
    np.testing.assert_allclose(ds_cf["latitude"].values, lats, atol=1e-6)


def test_oracle_reduced_gg_hybrid_ensemble_accum(tmp_path):
    eccodes = pytest.importorskip("eccodes")
    pytest.importorskip("cfgrib")

    # Test surface accum (tp) + ensemble number + S->N latitude
    lats = np.array([10.0, 20.0, 30.0])  # S->N
    lons = np.array([0.0, 15.0, 30.0])
    data = np.arange(18, dtype=np.float64).reshape(2, 3, 3) * 0.5
    da = xr.DataArray(
        data,
        dims=("number", "latitude", "longitude"),
        coords={
            "number": [1, 2],
            "time": np.datetime64("2024-06-01T00:00"),
            "step": np.timedelta64(6, "h"),
            "latitude": lats,
            "longitude": lons,
        },
        attrs={"GRIB_stepType": "accum"},
        name="tp",
    )
    out = tmp_path / "oracle_ens_accum.grib2"
    gribx.to_grib(da, out, no_warn=True, packing="simple", bits_per_value=16)

    with open(out, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        assert gid is not None
        try:
            assert eccodes.codes_get(gid, "shortName") == "tp"
            assert eccodes.codes_get(gid, "typeOfLevel") == "surface"
            assert eccodes.codes_get(gid, "stepType") == "accum"
            assert eccodes.codes_get(gid, "number") == 1
        finally:
            eccodes.codes_release(gid)

    ds_cf = xr.open_dataset(out, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    np.testing.assert_allclose(ds_cf["tp"].values, data, atol=1e-3)
    np.testing.assert_allclose(ds_cf["latitude"].values, lats, atol=1e-6)

    # Also test heightAboveGround=2 with 2t against eccodes & cfgrib
    da_2t = _make_latlon_da("2t", lats=lats, lons=lons, data=data[0] + 273.15)
    out_2t = tmp_path / "oracle_2t.grib2"
    gribx.to_grib(da_2t, out_2t, no_warn=True, packing="ieee", precision=1)
    with open(out_2t, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        assert gid is not None
        try:
            assert eccodes.codes_get(gid, "shortName") == "2t"
            assert eccodes.codes_get(gid, "typeOfLevel") == "heightAboveGround"
            assert eccodes.codes_get(gid, "level") == 2
        finally:
            eccodes.codes_release(gid)
    ds_2t = xr.open_dataset(out_2t, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    np.testing.assert_allclose(ds_2t["t2m"].values, data[0] + 273.15, atol=5e-5)

    # Also verify cfgrib cross-read for hybrid (pv) and reduced_gg (pl)
    pv = [0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0]
    da_hyb = xr.DataArray(
        np.array([[[250.0, 255.0, 260.0], [265.0, 270.0, 275.0]]]),
        dims=("hybrid", "latitude", "longitude"),
        coords={"hybrid": [1], "latitude": [30.0, 20.0], "longitude": [0.0, 10.0, 20.0]},
        attrs={"GRIB_pv": np.array(pv)},
        name="t",
    )
    out_hyb = tmp_path / "oracle_hyb.grib2"
    gribx.to_grib(da_hyb, out_hyb, no_warn=True, packing="ieee", precision=1)
    ds_hyb_cf = xr.open_dataset(
        out_hyb,
        engine="cfgrib",
        backend_kwargs={"indexpath": "", "read_keys": ["pv"]},
    ).load()
    assert ds_hyb_cf["t"].attrs["GRIB_NV"] == 6
    np.testing.assert_allclose(ds_hyb_cf["t"].attrs["GRIB_pv"], pv, rtol=1e-6)

    pl = [4, 8, 12, 16, 16, 12, 8, 4]
    da_rgg = xr.DataArray(
        np.arange(sum(pl), dtype=np.float64),
        dims=("values",),
        attrs={
            "GRIB_gridType": "reduced_gg",
            "GRIB_N": 4,
            "GRIB_pl": pl,
            "GRIB_shortName": "sp",
            "GRIB_typeOfLevel": "surface",
        },
        name="sp",
    )
    out_rgg = tmp_path / "oracle_rgg.grib2"
    gribx.to_grib(da_rgg, out_rgg, no_warn=True, packing="ieee", precision=1)
    ds_rgg_cf = xr.open_dataset(out_rgg, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    assert list(ds_rgg_cf["sp"].attrs["GRIB_pl"]) == pl
    np.testing.assert_allclose(ds_rgg_cf["sp"].values, da_rgg.values, atol=1e-5)


@pytest.mark.parametrize(
    "packing,kwargs,atol",
    [
        ("simple", {"bits_per_value": 16}, 1e-2),
        ("complex", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial", {"bits_per_value": 16}, 1e-2),
        ("complex_spatial_1", {"bits_per_value": 16}, 1e-2),
        ("ieee", {"precision": 1}, 0.0),
        ("ieee", {"precision": 2}, 0.0),
        ("png", {"bits_per_value": 16}, 1e-2),
        ("ccsds", {"bits_per_value": 16}, 1e-2),
    ],
)
def test_float32_zero_copy_views_and_endianness(tmp_path, packing, kwargs, atol):
    lats = np.array([40.0, 30.0, 20.0, 10.0], dtype=np.float64)
    lons = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    levels = np.array([1000.0, 850.0, 500.0], dtype=np.float64)

    rng = np.random.default_rng(7)
    base_f32 = (255.0 + 35.0 * rng.random((3, 4, 5))).astype(np.float32)
    base_f32[1, 2, 3] = np.float32(np.nan)

    # 1. Native C-contiguous float32 Dataset
    da_f32 = xr.DataArray(
        base_f32,
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
        name="t",
    )
    out_c = tmp_path / f"f32_c_{packing}.grib2"
    gribx.to_grib(da_f32, out_c, no_warn=True, packing=packing, **kwargs)

    ds_rt = xr.open_dataset(out_c, engine="gribx").load()
    np.testing.assert_allclose(ds_rt["t"].values, base_f32, atol=atol, equal_nan=True)

    # 2. Non-contiguous float32 view (transposed memory layout) & big-endian >f4
    arr_nc = np.asfortranarray(base_f32[0])
    assert not arr_nc.flags.c_contiguous
    raw_nc = gribx.encode_grib2(
        arr_nc,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=1000,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=40.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=40.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing=packing,
        **kwargs,
    )
    np.testing.assert_allclose(
        gribx.GribIndex.from_bytes(raw_nc).decode_one(0, dtype="float32").reshape(4, 5),
        base_f32[0],
        atol=atol,
        equal_nan=True,
    )

    arr_be = base_f32[0].astype(">f4")
    raw_be = gribx.encode_grib2(
        arr_be,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=1000,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=40.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=40.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing=packing,
        **kwargs,
    )
    assert raw_be == raw_nc

    try:
        import eccodes
    except ImportError:
        return

    with open(out_c, "rb") as fh:
        for i in range(3):
            gid = eccodes.codes_grib_new_from_file(fh)
            assert gid is not None
            try:
                ecc_vals = eccodes.codes_get_values(gid).reshape(4, 5)
                if kwargs.get("precision") == 1 and packing == "ieee":
                    mask = ~np.isnan(base_f32[i])
                    np.testing.assert_allclose(ecc_vals[mask], base_f32[i][mask], atol=1e-5)
                else:
                    mask = ~np.isnan(base_f32[i])
                    np.testing.assert_allclose(ecc_vals[mask], base_f32[i][mask], atol=atol)
            finally:
                eccodes.codes_release(gid)


def test_wavefront_many_messages_float32(tmp_path):
    lats = np.linspace(30.0, -30.0, 25, dtype=np.float64)
    lons = np.linspace(0.0, 90.0, 37, dtype=np.float64)
    levels = np.arange(110, 0, -1, dtype=np.float64)  # 110 messages (descending pressure)

    rng = np.random.default_rng(99)
    data = (260.0 + 30.0 * rng.random((110, 25, 37))).astype(np.float32)
    da = xr.DataArray(
        data,
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
        name="t",
    )
    out = tmp_path / "wave_110_f32.grib2"
    gribx.to_grib(da, out, no_warn=True, packing="ieee", precision=1)

    ds = xr.open_dataset(out, engine="gribx").load()
    assert ds["t"].shape == (110, 25, 37)
    np.testing.assert_allclose(ds["t"].values, data, atol=0.0)


def test_compressed_packings_size_reduction_and_metadata(tmp_path):
    lats = np.linspace(89.0, -89.0, 91, dtype=np.float64)
    lons = np.linspace(0.0, 358.0, 180, dtype=np.float64)
    lon2d, lat2d = np.meshgrid(np.radians(lons), np.radians(lats))
    field = (
        5400.0
        + 350.0 * np.sin(lat2d)
        + 80.0 * np.cos(2.0 * lon2d) * (np.sin(lat2d) ** 2)
        + 15.0 * np.sin(lat2d + lon2d)
    )
    da = _make_latlon_da("z", lats=lats, lons=lons, data=field)

    sizes: dict[str, int] = {}
    expected_packing_types = {
        "simple": "grid_simple",
        "ccsds": "grid_ccsds",
        "complex": "grid_complex",
        "complex_spatial_1": "grid_complex_spatial_differencing",
        "complex_spatial": "grid_complex_spatial_differencing",
    }
    for packing, expected_pt in expected_packing_types.items():
        out = tmp_path / f"smooth_{packing}.grib2"
        gribx.to_grib(da, out, no_warn=True, packing=packing, bits_per_value=16)
        sizes[packing] = out.stat().st_size

        idx = gribx.GribIndex.open(str(out))
        assert idx.meta_one(0)["packingType"] == expected_pt
        dec = idx.decode_one(0, dtype="float64").reshape(field.shape)
        np.testing.assert_allclose(dec, field, rtol=0.0, atol=0.02)

    assert sizes["ccsds"] < sizes["simple"]
    assert sizes["complex"] < sizes["simple"]
    assert sizes["complex_spatial_1"] < sizes["complex"]
    assert sizes["complex_spatial"] < sizes["complex_spatial_1"]
    assert sizes["complex_spatial"] * 2 < sizes["simple"]


def test_grib_keys_packing_passthrough_precedence_and_open_file(tmp_path):
    lats = np.linspace(50.0, 10.0, 6)
    lons = np.linspace(0.0, 50.0, 6)
    arr = np.linspace(250.0, 300.0, 36, dtype=np.float64).reshape(6, 6)
    da = _make_latlon_da("t", lats=lats, lons=lons, data=arr)

    # 1. grib_keys passthrough (cfgrib compatibility)
    out_ccsds = tmp_path / "grib_keys_ccsds.grib2"
    gribx.to_grib(
        da,
        out_ccsds,
        no_warn=True,
        grib_keys={"packingType": "grid_ccsds", "bitsPerValue": 12},
    )
    meta_ccsds = gribx.GribIndex.open(str(out_ccsds)).meta_one(0)
    assert meta_ccsds["packingType"] == "grid_ccsds"
    assert meta_ccsds["bitsPerValue"] == 12

    # 2. Explicit kwargs override grib_keys
    out_override = tmp_path / "grib_keys_override.grib2"
    gribx.to_grib(
        da,
        out_override,
        no_warn=True,
        grib_keys={"packingType": "grid_ccsds", "bitsPerValue": 12},
        packing="simple",
    )
    meta_override = gribx.GribIndex.open(str(out_override)).meta_one(0)
    assert meta_override["packingType"] == "grid_simple"
    assert meta_override["bitsPerValue"] == 12

    # 3. Re-writing an opened grid_ccsds Dataset without explicit packing defaults to simple
    ds_opened = xr.open_dataset(
        out_ccsds,
        engine="gribx",
        backend_kwargs={"read_keys": ["packingType", "bitsPerValue"]},
    ).load()
    assert ds_opened["t"].attrs["GRIB_packingType"] == "grid_ccsds"
    assert ds_opened["t"].attrs["GRIB_bitsPerValue"] == 12
    out_default = tmp_path / "rewritten_default.grib2"
    gribx.to_grib(ds_opened, out_default, no_warn=True)
    meta_default = gribx.GribIndex.open(str(out_default)).meta_one(0)
    assert meta_default["packingType"] == "grid_simple"
    assert meta_default["bitsPerValue"] == 16

    # 4. encode_grib2 honors packingType / bitsPerValue and explicit packing precedence
    arr_nl = 250.0 + 30.0 * np.sin(np.linspace(0.0, 6.0, 36)).reshape(6, 6)
    raw_spd_8 = gribx.encode_grib2(
        arr_nl,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=50.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=50.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=8.0,
        packingType="grid_complex_spatial_differencing",
        bitsPerValue=8,
    )
    raw_spd_16 = gribx.encode_grib2(
        arr_nl,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=50.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=50.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=8.0,
        packingType="grid_complex_spatial_differencing",
        bitsPerValue=16,
    )
    idx_spd_8 = gribx.GribIndex.from_bytes(raw_spd_8)
    idx_spd_16 = gribx.GribIndex.from_bytes(raw_spd_16)
    assert idx_spd_8.meta_one(0)["packingType"] == "grid_complex_spatial_differencing"
    assert idx_spd_16.meta_one(0)["packingType"] == "grid_complex_spatial_differencing"
    err_8 = float(np.max(np.abs(idx_spd_8.decode_one(0, dtype="float64").reshape(6, 6) - arr_nl)))
    err_16 = float(np.max(np.abs(idx_spd_16.decode_one(0, dtype="float64").reshape(6, 6) - arr_nl)))
    assert err_16 < 1e-2 < err_8

    raw_prec = gribx.encode_grib2(
        arr,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=50.0,
        latitudeOfLastGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=50.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=8.0,
        packing="simple",
        packingType="grid_ccsds",
        bits_per_value=14,
        bitsPerValue=10,
    )
    meta_prec = gribx.GribIndex.from_bytes(raw_prec).meta_one(0)
    assert meta_prec["packingType"] == "grid_simple"
    assert meta_prec["bitsPerValue"] == 14

    # 5. Top-level gribx.open_file compatibility
    hc_ds = gribx.open_file(out_ccsds)
    assert "t" in hc_ds.variables
    np.testing.assert_allclose(hc_ds.variables["t"].data[:, :], arr, atol=2e-2)


@pytest.mark.parametrize(
    "nside,ordering,packing",
    [
        (2, "ring", "simple"),
        (2, "nested", "simple"),
        (3, "ring", "ccsds"),
        (4, "nested", "ccsds"),
    ],
)
def test_healpix_roundtrip_and_eccodes_parity(tmp_path, nside, ordering, packing):
    npts = 12 * nside * nside
    vals = 260.0 + 30.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, npts, dtype=np.float64))
    # Omit Nside on DataArray to exercise automatic Nside inference
    da = xr.DataArray(
        vals,
        dims=("values",),
        attrs={
            "GRIB_gridType": "healpix",
            "GRIB_orderingConvention": ordering,
            "GRIB_shortName": "t",
            "GRIB_typeOfLevel": "surface",
        },
        name="t",
    )
    out = tmp_path / f"hp_{nside}_{ordering}_{packing}.grib2"
    gribx.to_grib(da, out, no_warn=True, packing=packing, bits_per_value=16)

    idx = gribx.GribIndex.open(str(out))
    meta = idx.meta_one(0)
    assert meta["gridType"] == "healpix"
    assert meta["Nside"] == nside
    assert meta["orderingConvention"] == ordering
    assert meta["gridPointPosition"] == 4
    assert meta["numberOfPoints"] == npts

    ds_gx = xr.open_dataset(out, engine="gribx").load()
    assert ds_gx["t"].dims == ("values",)
    assert ds_gx["t"].attrs["GRIB_gridType"] == "healpix"
    assert ds_gx["t"].attrs["GRIB_Nside"] == nside
    assert ds_gx["t"].attrs["GRIB_orderingConvention"] == ordering
    np.testing.assert_allclose(ds_gx["t"].values, vals, atol=1e-2)

    eccodes = pytest.importorskip("eccodes")
    with open(out, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        assert gid is not None
        try:
            assert eccodes.codes_get(gid, "gridType") == "healpix"
            assert eccodes.codes_get(gid, "Nside") == nside
            assert eccodes.codes_get(gid, "orderingConvention") == ordering
            assert eccodes.codes_get(gid, "gridPointPosition") == 4
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            ec_vals = eccodes.codes_get_values(gid)
            np.testing.assert_allclose(ds_gx["latitude"].values, ec_lats, rtol=0.0, atol=1e-11)
            np.testing.assert_allclose(ds_gx["longitude"].values, ec_lons, rtol=0.0, atol=1e-11)
            np.testing.assert_allclose(ds_gx["t"].values, ec_vals, rtol=0.0, atol=5e-5)
            ds_gx_64 = xr.open_dataset(
                out, engine="gribx", backend_kwargs={"values_dtype": "float64"}
            ).load()
            np.testing.assert_allclose(ds_gx_64["t"].values, ec_vals, rtol=0.0, atol=1e-12)
        finally:
            eccodes.codes_release(gid)


def test_custom_definitions_path_write_lookup(tmp_path):
    defs_dir = tmp_path / "defs"
    g2_local = defs_dir / "grib2" / "localConcepts" / "ecmf"
    g2_local.mkdir(parents=True)
    (g2_local / "shortName.def").write_text(
        "'my_custom_idx' = {\n"
        "    discipline = 0;\n"
        "    parameterCategory = 192;\n"
        "    parameterNumber = 77;\n"
        "    typeOfFirstFixedSurface = 1;\n"
        "}\n",
        encoding="utf-8",
    )
    (g2_local / "paramId.def").write_text(
        "990077 = {\n"
        "    discipline = 0;\n"
        "    parameterCategory = 192;\n"
        "    parameterNumber = 77;\n"
        "    typeOfFirstFixedSurface = 1;\n"
        "}\n",
        encoding="utf-8",
    )

    spec = gribx.lookup_grib2_param(
        short_name="my_custom_idx",
        type_of_level="surface",
        definitions_path=[str(defs_dir)],
    )
    assert spec == {"discipline": 0, "parameterCategory": 192, "parameterNumber": 77}
    assert gribx.lookup_grib2_param(short_name="my_custom_idx") is None

    lats = np.array([20.0, 10.0])
    lons = np.array([0.0, 10.0])
    vals = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    da = _make_latlon_da("my_custom_idx", lats=lats, lons=lons, data=vals)
    out = tmp_path / "custom_defs.grib2"
    gribx.to_grib(
        da,
        out,
        no_warn=True,
        grib_keys={"tablesVersion": 35},
        definitions_path=[str(defs_dir)],
        packing="ieee",
        precision=2,
    )

    idx = gribx.GribIndex.open(str(out), definitions_path=[str(defs_dir)])
    meta = idx.meta_one(0)
    assert meta["shortName"] == "my_custom_idx"
    assert meta["paramId"] == 990077
    ds_back = xr.open_dataset(
        out,
        engine="gribx",
        backend_kwargs={"definitions_path": [str(defs_dir)], "values_dtype": "float64"},
    ).load()
    assert "my_custom_idx" in ds_back
    np.testing.assert_allclose(ds_back["my_custom_idx"].values, vals, atol=0.0)


def test_jpeg_write_pure_rust_and_eccodes_parity(tmp_path):
    da = _make_latlon_da("t")

    out_pure = tmp_path / "pure_jpeg.grib2"
    gribx.to_grib(da, out_pure, no_warn=True, packing="jpeg", bits_per_value=16)
    meta_pure = gribx.GribIndex.open(str(out_pure)).meta_one(0)
    assert meta_pure["packingType"] == "grid_jpeg"
    assert meta_pure["bitsPerValue"] == 16

    raw_lossless = gribx.encode_grib2(
        np.arange(20, dtype=np.float64).reshape(4, 5) + 270.0,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=-10.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=40.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing="grid_jpeg",
        bits_per_value=16,
    )
    idx_ll = gribx.GribIndex.from_bytes(raw_lossless)
    assert idx_ll.meta_one(0)["packingType"] == "grid_jpeg"
    np.testing.assert_allclose(
        idx_ll.decode_one(0, dtype="float64"),
        np.arange(20, dtype=np.float64) + 270.0,
        atol=1e-3,
    )

    pytest.importorskip("eccodes")
    ds_gx = xr.open_dataset(out_pure, engine="gribx").load()
    ds_cf = xr.open_dataset(out_pure, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    np.testing.assert_allclose(ds_gx["t"].values, da.values, atol=1e-2)
    np.testing.assert_allclose(ds_gx["t"].values, ds_cf["t"].values, atol=1e-5)

    out_lossy = tmp_path / "lossy_jpeg.grib2"
    gribx.to_grib(
        da,
        out_lossy,
        no_warn=True,
        packing="grid_jpeg",
        bits_per_value=16,
        grib_keys={"typeOfCompressionUsed": 1, "targetCompressionRatio": 5},
    )
    ds_lossy_gx = xr.open_dataset(out_lossy, engine="gribx").load()
    ds_lossy_cf = xr.open_dataset(out_lossy, engine="cfgrib", backend_kwargs={"indexpath": ""}).load()
    np.testing.assert_allclose(ds_lossy_gx["t"].values, ds_lossy_cf["t"].values, atol=1e-5)

