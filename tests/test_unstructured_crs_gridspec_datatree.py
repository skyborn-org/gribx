"""Tests for unstructured grid coordinate injection, extended cf_crs, GridSpec projections, DataTree write, and from-netcdf CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

sys.dont_write_bytecode = True


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _synthetic_icon_message(
    vals: np.ndarray,
    *,
    short_name: str = "t",
    uuid: str = "12345678-9abc-def0-1234-56789abcdef0",
    level: int = 0,
    type_of_level: str = "surface",
    data_date: int = 20240601,
    data_time: int = 0,
    step: int = 0,
    **extra: Any,
) -> bytes:
    import gribx

    meta: dict[str, Any] = {
        "gridType": "unstructured_grid",
        "numberOfPoints": int(vals.size),
        "uuidOfHGrid": uuid,
        "numberOfGridUsed": 26,
        "numberOfGridInReference": 1,
        "shortName": short_name,
        "typeOfLevel": type_of_level,
        "level": level,
        "dataDate": data_date,
        "dataTime": data_time,
        "forecastTime": step,
    }
    meta.update(extra)
    return gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)


def test_unstructured_user_supplied_coords_nearest_and_polytope(tmp_path: Path) -> None:
    import gribx

    clat = np.array([10.0, 20.0, 30.0, -10.0, 25.0], dtype=np.float64)
    clon = np.array([100.0, 110.0, 120.0, 350.0, 115.0], dtype=np.float64)
    vals_s0 = np.array([280.0, 285.0, 290.0, 275.0, 287.5], dtype=np.float64)
    vals_s6 = vals_s0 + 2.0

    msg0 = _synthetic_icon_message(vals_s0, short_name="t", step=0)
    msg1 = _synthetic_icon_message(vals_s6, short_name="t", step=6)
    grib_path = tmp_path / "icon_cells.grib2"
    grib_path.write_bytes(msg0 + msg1)

    # Without coordinates, unstructured_grid remains unsupported for spatial indexing
    idx_raw = gribx.GribIndex.open(str(grib_path))
    assert idx_raw.grid_coordinates(0)["kind"] == "unsupported"
    with pytest.raises(ValueError, match="unstructured_grid"):
        idx_raw.nearest_points(20.0, 110.0, k=1, index=0)

    # Validation errors on mismatched / partial coordinates
    with pytest.raises(ValueError, match="together"):
        gribx.nearest_points(grib_path, 20.0, 110.0, clat=clat)
    with pytest.raises(ValueError, match="does not match"):
        idx_raw.nearest_points(20.0, 110.0, clat=clat[:3], clon=clon[:3])

    # Direct GribIndex API with explicit clat/clon
    coords = idx_raw.grid_coordinates(0, clat=clat, clon=clon)
    assert coords["kind"] == "reduced_1d"
    np.testing.assert_allclose(coords["latitudes"], clat)
    np.testing.assert_allclose(coords["longitudes"], clon)

    pts, stats = gribx.nearest_points(
        grib_path,
        24.8,
        114.9,
        k=2,
        index=0,
        clat=clat,
        clon=clon,
        return_stats=True,
    )
    assert len(pts) == 2
    assert pts[0]["index"] == 4
    assert pts[0]["value"] == pytest.approx(287.5, abs=1e-2)
    assert pts[1]["index"] == 1
    assert stats["total_points"] == 5

    # Polytope polygon extraction & trajectory extraction with explicit clat/clon
    polygon = [(15.0, 105.0), (15.0, 125.0), (35.0, 125.0), (35.0, 105.0)]
    ds_poly = gribx.extract_polygon(grib_path, polygon, clat=clat, clon=clon)
    try:
        assert ds_poly["t"].shape == (2, 3)
        np.testing.assert_allclose(ds_poly["latitude"].values, [20.0, 30.0, 25.0])
        np.testing.assert_allclose(ds_poly["longitude"].values, [110.0, 120.0, 115.0])
        np.testing.assert_allclose(ds_poly["t"].isel(step=0).values, [285.0, 290.0, 287.5], atol=1e-2)
    finally:
        ds_poly.close()

    ds_traj = gribx.extract_trajectory(
        grib_path,
        times=[np.datetime64("2024-06-01T00:00:00"), np.datetime64("2024-06-01T06:00:00")],
        lats=[20.1, 24.9],
        lons=[110.1, 115.1],
        clat=clat,
        clon=clon,
    )
    try:
        np.testing.assert_allclose(ds_traj["t"].values, [285.0, 289.5], atol=1e-2)
    finally:
        ds_traj.close()

    it = gribx.ExtractionIterator(grib_path, polygon=polygon, coords=(clat, clon))
    recs = list(it)
    assert len(recs) == 2
    np.testing.assert_allclose(recs[0].values, [285.0, 290.0, 287.5], atol=1e-2)

    # xarray open_dataset with injected clat/clon
    with gribx.open_dataset(grib_path, clat=clat, clon=clon) as ds_xr:
        assert "latitude" in ds_xr.coords and "longitude" in ds_xr.coords
        np.testing.assert_allclose(ds_xr["latitude"].values, clat)
        np.testing.assert_allclose(ds_xr["t"].isel(step=1).values, vals_s6, atol=1e-2)


def test_unstructured_paired_clat_clon_and_triangular_coords(tmp_path: Path) -> None:
    import gribx

    clat_deg = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    clon_deg = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    vals = np.array([295.0, 290.0, 285.0, 280.0], dtype=np.float64)

    # 1. Paired tlat/tlon in same file and separate paired coordinate file via coords=
    data_msg = _synthetic_icon_message(vals, short_name="t")
    coords_only = tmp_path / "icon_grid_coords.grib2"
    coords_only.write_bytes(
        gribx.encode_grib2_message(
            clat_deg,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": 4,
                "numberOfGridUsed": 26,
                "numberOfGridInReference": 1,
                "uuidOfHGrid": "12345678-9abc-def0-1234-56789abcdef0",
                "centre": 98,
                "tablesVersion": 34,
                "discipline": 0,
                "parameterCategory": 191,
                "parameterNumber": 1,
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="ieee",
            precision=2,
        )
        + gribx.encode_grib2_message(
            clon_deg,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": 4,
                "numberOfGridUsed": 26,
                "numberOfGridInReference": 1,
                "uuidOfHGrid": "12345678-9abc-def0-1234-56789abcdef0",
                "centre": 98,
                "tablesVersion": 34,
                "discipline": 0,
                "parameterCategory": 191,
                "parameterNumber": 2,
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="ieee",
            precision=2,
        )
    )
    data_only = tmp_path / "icon_data.grib2"
    data_only.write_bytes(data_msg)
    combined = tmp_path / "icon_combined.grib2"
    combined.write_bytes(data_msg + coords_only.read_bytes())

    # External paired GRIB2 coordinate file via coords=
    pts_ext = gribx.nearest_points(data_only, 24.9, 30.1, k=1, coords=coords_only)
    assert pts_ext[0]["index"] == 2
    assert pts_ext[0]["value"] == pytest.approx(285.0, abs=1e-2)

    # Also test NetCDF coordinate source via coords=
    netcdf4_ok = True
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        netcdf4_ok = False
    if netcdf4_ok:
        nc_coords = tmp_path / "grid_coords.nc"
        xr.Dataset(
            {
                "clat": (("cell",), clat_deg, {"units": "degrees_north"}),
                "clon": (("cell",), clon_deg, {"units": "degrees_east"}),
            }
        ).to_netcdf(nc_coords)
        ds_nc_poly = gribx.extract_polygon(
            data_only,
            [(10.0, 15.0), (10.0, 35.0), (30.0, 35.0), (30.0, 15.0)],
            coords=nc_coords,
        )
        try:
            np.testing.assert_allclose(ds_nc_poly["t"].values, [290.0, 285.0], atol=1e-2)
        finally:
            ds_nc_poly.close()

    # 2. Triangular grid (3.100) with user-supplied clat/clon injection
    n_tri = 10 * 2 * 2  # nd=10, Ni=1 -> 40 vertices
    tri_vals = np.linspace(260.0, 299.0, n_tri, dtype=np.float64)
    tri_raw = gribx.encode_grib2_message(
        tri_vals,
        {
            "gridType": "triangular_grid",
            "n2": 1,
            "n3": 1,
            "Ni": 1,
            "nd": 10,
            "gridPointPosition": 0,
            "numberOfPoints": n_tri,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    custom_lat = np.linspace(-40.0, 40.0, n_tri, dtype=np.float64)
    custom_lon = np.linspace(0.0, 350.0, n_tri, dtype=np.float64)
    tri_pts = gribx.nearest_points(
        tri_raw, custom_lat[7], custom_lon[7], k=1, clat=custom_lat, clon=custom_lon
    )
    assert tri_pts[0]["index"] == 7
    assert tri_pts[0]["value"] == pytest.approx(tri_vals[7], abs=1e-2)

    # Same-file combined lookup (with filter_by_keys)
    comb_idx = gribx.GribIndex.open(str(combined))
    assert any(m.get("shortName") == "tlat" for m in comb_idx.metadata())
    ds_comb = gribx.extract_polygon(
        combined,
        [(10.0, 15.0), (10.0, 35.0), (30.0, 35.0), (30.0, 15.0)],
        filter_by_keys={"shortName": "t"},
    )
    try:
        assert ds_comb["t"].size == 2
    finally:
        ds_comb.close()


def test_extended_cf_crs_azimuthal_varres_and_bifourier() -> None:
    pyproj = pytest.importorskip("pyproj")
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    # 1. GDT 3.110 (equatorial_azimuthal_equidistant)
    raw_110 = gribx.encode_grib2(
        np.arange(9, dtype=np.float64).reshape(3, 3),
        gridType="equatorial_azimuthal_equidistant",
        Nx=3,
        Ny=3,
        latitudeOfFirstGridPointInDegrees=10.0,
        longitudeOfFirstGridPointInDegrees=20.0,
        DxInMetres=10_000.0,
        DyInMetres=10_000.0,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    with gribx.open_dataset(raw_110, cf_grid_mapping=True) as ds_110:
        crs_attrs = dict(ds_110.coords["crs"].attrs)
        assert crs_attrs["grid_mapping_name"] == "azimuthal_equidistant"
        assert crs_attrs["latitude_of_projection_origin"] == pytest.approx(10.0)
        assert crs_attrs["longitude_of_projection_origin"] == pytest.approx(20.0)
        assert pyproj.CRS.from_cf(crs_attrs) == pyproj.CRS.from_wkt(crs_attrs["crs_wkt"])

    # 2. GDT 3.4 (varres_ll) & GDT 3.5 (varres_rotated_ll)
    raw_4 = gribx.encode_grib2(
        np.arange(6, dtype=np.float64).reshape(2, 3),
        gridType="varres_ll",
        longitudes=[0.0, 1.5, 4.0],
        latitudes=[40.0, 42.5],
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    with gribx.open_dataset(raw_4, cf_grid_mapping=True) as ds_4:
        attrs_4 = dict(ds_4.coords["crs"].attrs)
        assert attrs_4["grid_mapping_name"] == "latitude_longitude"
        assert pyproj.CRS.from_cf(attrs_4) == pyproj.CRS.from_wkt(attrs_4["crs_wkt"])

    raw_5 = gribx.encode_grib2(
        np.arange(6, dtype=np.float64).reshape(2, 3),
        gridType="varres_rotated_ll",
        longitudes=[-2.0, 0.0, 3.0],
        latitudes=[-1.5, 2.0],
        latitudeOfSouthernPoleInDegrees=-35.0,
        longitudeOfSouthernPoleInDegrees=15.0,
        angleOfRotationInDegrees=5.0,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    with gribx.open_dataset(raw_5, cf_grid_mapping=True) as ds_5:
        attrs_5 = dict(ds_5.coords["crs"].attrs)
        assert attrs_5["grid_mapping_name"] == "rotated_latitude_longitude"
        assert attrs_5["grid_north_pole_latitude"] == pytest.approx(35.0)
        assert pyproj.CRS.from_cf(attrs_5) == pyproj.CRS.from_wkt(attrs_5["crs_wkt"])

    # 3. GDT 3.61, 3.62, 3.63 (Bi-Fourier LAM underlying CRS)
    bf_common = {
        "biFourierResolutionParameterN": 4,
        "biFourierResolutionParameterM": 4,
        "biFourierTruncationType": 88,
        "LxInMetres": 10000,
        "LuxInMetres": 8000,
        "LcxInMetres": 1000,
        "LyInMetres": 10000,
        "LuyInMetres": 8000,
        "LcyInMetres": 1000,
        "discipline": 0,
        "parameterCategory": 0,
        "parameterNumber": 0,
        "packing": "bifourier_complex",
        "bits_per_value": 16,
    }
    bf_cases = [
        (
            "mercator_bf",
            "mercator",
            {
                "LaDInDegrees": 25.0,
                "latitudeOfFirstGridPointInDegrees": 20.0,
                "longitudeOfFirstGridPointInDegrees": 10.0,
                "latitudeOfLastGridPointInDegrees": 30.0,
                "longitudeOfLastGridPointInDegrees": 20.0,
            },
        ),
        (
            "polar_stereographic_bf",
            "polar_stereographic",
            {
                "LaDInDegrees": 60.0,
                "LoVInDegrees": 15.0,
                "latitudeOfFirstGridPointInDegrees": 50.0,
                "longitudeOfFirstGridPointInDegrees": 5.0,
            },
        ),
        (
            "lambert_bf",
            "lambert_conformal_conic",
            {
                "LaDInDegrees": 45.0,
                "LoVInDegrees": 10.0,
                "Latin1InDegrees": 40.0,
                "Latin2InDegrees": 50.0,
                "latitudeOfFirstGridPointInDegrees": 40.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
            },
        ),
    ]
    bf_vals = np.zeros(68, dtype=np.float64)
    for gt, expected_cf_name, extra in bf_cases:
        raw_bf = gribx.encode_grib2(bf_vals, gridType=gt, **bf_common, **extra)
        spec_bf = gribx.GribIndex.from_bytes(raw_bf).grid_spec(0)
        crs_bf = cf_crs_from_grid_spec(spec_bf)
        assert crs_bf is not None
        assert crs_bf["grid_mapping_name"] == expected_cf_name
        assert pyproj.CRS.from_cf(crs_bf) == pyproj.CRS.from_wkt(crs_bf["crs_wkt"])


def test_template_free_projections_dataset_to_grib_roundtrip(tmp_path: Path) -> None:
    import gribx

    try:
        import eccodes
    except ImportError:
        eccodes = None

    vals = np.linspace(265.0, 295.0, 12, dtype=np.float64).reshape(3, 4)
    cases: list[tuple[str, dict[str, Any]]] = [
        (
            "lambert_azimuthal_equal_area",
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
            },
        ),
        (
            "albers",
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
            },
        ),
        (
            "space_view",
            {
                "gridType": "space_view",
                "Nx": 4,
                "Ny": 3,
                "LapInDegrees": 0.0,
                "LopInDegrees": 0.0,
                "dx": 3600,
                "dy": 3600,
                "XpInGridLengths": 1.5,
                "YpInGridLengths": 1.0,
                "NrInRadiusOfEarth": 6.610839,
            },
        ),
        (
            "transverse_mercator",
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
            },
        ),
    ]

    for label, meta in cases:
        raw_src = gribx.encode_grib2(
            vals,
            shortName="t",
            typeOfLevel="surface",
            level=0,
            dataDate=20240601,
            dataTime=1200,
            **meta,
        )
        src_path = tmp_path / f"{label}_src.grib2"
        src_path.write_bytes(raw_src)

        out_path = tmp_path / f"{label}_roundtrip.grib2"
        with gribx.open_dataset(src_path) as ds:
            gribx.to_grib(ds, out_path, no_warn=True)

        idx = gribx.GribIndex.open(str(out_path))
        assert idx.meta_one(0)["gridType"] == label
        with gribx.open_dataset(out_path) as ds_rt:
            np.testing.assert_allclose(ds_rt["t"].to_numpy(), vals, atol=1e-2)

        if eccodes is not None:
            gid = eccodes.codes_new_from_message(out_path.read_bytes())
            try:
                assert eccodes.codes_get(gid, "gridType") == label
                np.testing.assert_allclose(eccodes.codes_get_values(gid).reshape(3, 4), vals, atol=1e-2)
            finally:
                eccodes.codes_release(gid)


def test_datatree_to_grib_multigrid_and_from_netcdf_cli(tmp_path: Path) -> None:
    if not hasattr(xr, "DataTree"):
        pytest.skip("xarray.DataTree is not available")
    netcdf4 = pytest.importorskip("netCDF4")
    _ = netcdf4
    import gribx

    ll_vals = np.linspace(280.0, 291.0, 12, dtype=np.float64).reshape(3, 4)
    lcc_vals = np.linspace(245.0, 268.0, 12, dtype=np.float64).reshape(3, 4)
    sfc_vals = np.linspace(98000.0, 102000.0, 12, dtype=np.float64).reshape(3, 4)

    msg_sfc = gribx.encode_grib2(
        sfc_vals,
        gridType="regular_ll",
        Ni=4,
        Nj=3,
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=30.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        shortName="sp",
        typeOfLevel="surface",
        level=0,
        dataDate=20240601,
        dataTime=0,
    )
    msg_ps_500 = gribx.encode_grib2(
        ll_vals,
        gridType="polar_stereographic",
        Nx=4,
        Ny=3,
        latitudeOfFirstGridPointInDegrees=50.0,
        longitudeOfFirstGridPointInDegrees=250.0,
        LaDInDegrees=60.0,
        LoVInDegrees=255.0,
        DxInMetres=25000.0,
        DyInMetres=25000.0,
        projectionCentreFlag=0,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        dataDate=20240601,
        dataTime=0,
    )
    msg_ll_500 = gribx.encode_grib2(
        ll_vals,
        gridType="regular_ll",
        Ni=4,
        Nj=3,
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=30.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        dataDate=20240601,
        dataTime=0,
    )
    msg_lcc_500 = gribx.encode_grib2(
        lcc_vals,
        gridType="lambert",
        Nx=4,
        Ny=3,
        latitudeOfFirstGridPointInDegrees=30.0,
        longitudeOfFirstGridPointInDegrees=250.0,
        LaDInDegrees=38.5,
        LoVInDegrees=262.5,
        Latin1InDegrees=30.0,
        Latin2InDegrees=60.0,
        DxInMetres=25000.0,
        DyInMetres=25000.0,
        shortName="u",
        typeOfLevel="isobaricInhPa",
        level=500,
        dataDate=20240601,
        dataTime=0,
    )

    multi_path = tmp_path / "multigrid.grib2"
    multi_path.write_bytes(msg_sfc + msg_ps_500 + msg_lcc_500)

    # 1. open_datatree -> to_grib -> open_datatree roundtrip preserves multi-grid groups
    rt_path = tmp_path / "multigrid_roundtrip.grib2"
    with gribx.open_datatree(multi_path) as dt_in:
        assert set(dt_in.children) == {
            "surface",
            "isobaricInhPa_polar_stereographic",
            "isobaricInhPa_lambert",
        }
        gribx.to_grib(dt_in, rt_path, no_warn=True)

    with gribx.open_datatree(rt_path) as dt_out:
        assert set(dt_out.children) == {
            "surface",
            "isobaricInhPa_polar_stereographic",
            "isobaricInhPa_lambert",
        }
        np.testing.assert_allclose(dt_out["surface"].ds["sp"].to_numpy(), sfc_vals, atol=1.0)
        np.testing.assert_allclose(
            dt_out["isobaricInhPa_polar_stereographic"].ds["t"].to_numpy(), ll_vals, atol=1e-2
        )
        np.testing.assert_allclose(dt_out["isobaricInhPa_lambert"].ds["u"].to_numpy(), lcc_vals, atol=1e-2)

    # Empty DataTree must raise ValueError cleanly
    with pytest.raises(ValueError, match="empty DataTree"):
        gribx.to_grib(xr.DataTree(), tmp_path / "empty_dt.grib2")

    # 2. CLI to-netcdf -> from-netcdf roundtrip (single Dataset)
    nc_single = tmp_path / "single.nc"
    grib_single = tmp_path / "single_src.grib2"
    grib_single.write_bytes(msg_ll_500)
    res_to = _run_cli("to-netcdf", str(grib_single), "-o", str(nc_single), "--json")
    assert res_to.returncode == 0, res_to.stderr

    grib_from_nc = tmp_path / "from_single.grib2"
    res_from = _run_cli(
        "from-netcdf",
        str(nc_single),
        "-o",
        str(grib_from_nc),
        "--packing",
        "simple",
        "--bits-per-value",
        "16",
        "--json",
    )
    assert res_from.returncode == 0, res_from.stderr
    payload = json.loads(res_from.stdout)
    assert payload["variables"] == ["t"]
    assert payload["bytes_written"] > 0
    with gribx.open_dataset(grib_from_nc) as ds_nc_rt:
        np.testing.assert_allclose(ds_nc_rt["t"].to_numpy(), ll_vals, atol=1e-2)

    # 3. Multi-group NetCDF4 DataTree -> CLI from-netcdf -> open_datatree
    nc_tree = tmp_path / "multigrid_tree.nc"
    with gribx.open_datatree(multi_path) as dt_nc:
        dt_nc.to_netcdf(nc_tree, engine="netcdf4")
    grib_tree_out = tmp_path / "from_tree_nc.grib2"
    res_tree = _run_cli("from-netcdf", str(nc_tree), str(grib_tree_out), "--json")
    assert res_tree.returncode == 0, res_tree.stderr
    with gribx.open_datatree(grib_tree_out) as dt_from_nc:
        assert set(dt_from_nc.children) == {
            "surface",
            "isobaricInhPa_polar_stereographic",
            "isobaricInhPa_lambert",
        }
        np.testing.assert_allclose(
            dt_from_nc["isobaricInhPa_lambert"].ds["u"].to_numpy(), lcc_vals, atol=1e-2
        )

    # 4. CF-only NetCDF (GRIB_* grid attrs stripped, cf_grid_mapping=True) -> from-netcdf
    nc_cf_only = tmp_path / "cf_only.nc"
    with gribx.open_dataset(grib_single, cf_grid_mapping=True) as ds_cf:
        ds_stripped = ds_cf.copy()
        for k in list(ds_stripped["t"].attrs):
            if k.startswith("GRIB_") and k not in ("GRIB_shortName", "GRIB_typeOfLevel", "GRIB_level"):
                del ds_stripped["t"].attrs[k]
        ds_stripped.to_netcdf(nc_cf_only, engine="netcdf4")
    grib_cf_out = tmp_path / "from_cf_only.grib2"
    res_cf = _run_cli("from-netcdf", str(nc_cf_only), "-o", str(grib_cf_out), "-q")
    assert res_cf.returncode == 0, res_cf.stderr
    with gribx.open_dataset(grib_cf_out) as ds_cf_rt:
        np.testing.assert_allclose(ds_cf_rt["t"].to_numpy(), ll_vals, atol=1e-2)


def test_unstructured_coords_strict_validation_empty_multigrid_and_cli_progress(tmp_path: Path) -> None:
    import gribx

    clat_a = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    clon_a = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    vals_a = np.array([295.0, 290.0, 285.0, 280.0], dtype=np.float64)
    bad_lat = np.array([1.0, 2.0], dtype=np.float64)
    bad_lon = np.array([3.0, 4.0], dtype=np.float64)

    uuid_a = "12345678-9abc-def0-1234-56789abcdef0"
    uuid_b = "abcdef01-2345-6789-abcd-ef0123456789"

    # 1. Wrong-length clat/clon must never silently fall back or omit coordinates
    msg_unpaired = _synthetic_icon_message(vals_a, short_name="t", uuid=uuid_a)
    for fn_call in (
        lambda: gribx.nearest_points(msg_unpaired, 15.0, 20.0, clat=bad_lat, clon=bad_lon),
        lambda: gribx.extract_polygon(
            msg_unpaired,
            [(0.0, 0.0), (0.0, 50.0), (40.0, 50.0), (40.0, 0.0)],
            clat=bad_lat,
            clon=bad_lon,
        ),
        lambda: gribx.open_dataset(msg_unpaired, clat=bad_lat, clon=bad_lon),
    ):
        with pytest.raises(ValueError, match="does not match"):
            fn_call()

    # Even when paired tlat/tlon exist in the same file, explicit mismatched clat/clon rejects
    tlat_a = gribx.encode_grib2_message(
        clat_a,
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 4,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "uuidOfHGrid": uuid_a,
            "centre": 98,
            "tablesVersion": 34,
            "discipline": 0,
            "parameterCategory": 191,
            "parameterNumber": 1,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )
    tlon_a = gribx.encode_grib2_message(
        clon_a,
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 4,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "uuidOfHGrid": uuid_a,
            "centre": 98,
            "tablesVersion": 34,
            "discipline": 0,
            "parameterCategory": 191,
            "parameterNumber": 2,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )
    paired_file = tmp_path / "paired_strict.grib2"
    paired_file.write_bytes(msg_unpaired + tlat_a + tlon_a)
    with pytest.raises(ValueError, match="does not match"):
        gribx.open_dataset(paired_file, clat=bad_lat, clon=bad_lon)
    with pytest.raises(ValueError, match="does not match"):
        gribx.nearest_points(paired_file, 15.0, 20.0, index=0, clat=bad_lat, clon=bad_lon)

    # Triangular grid (3.100) must also reject wrong-length clat/clon cleanly
    n_tri = 10 * 2 * 2
    tri_raw = gribx.encode_grib2_message(
        np.linspace(260.0, 299.0, n_tri, dtype=np.float64),
        {
            "gridType": "triangular_grid",
            "n2": 1,
            "n3": 1,
            "Ni": 1,
            "nd": 10,
            "gridPointPosition": 0,
            "numberOfPoints": n_tri,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    with pytest.raises(ValueError, match="does not match"):
        gribx.open_dataset(tri_raw, clat=bad_lat, clon=bad_lon)

    # 2. Filtered multi-grid unstructured file with two UUIDs sharing numberOfPoints == 4
    vals_b = np.array([250.0, 255.0, 260.0, 265.0], dtype=np.float64)
    msg_b = _synthetic_icon_message(vals_b, short_name="u", uuid=uuid_b)
    two_uuid_path = tmp_path / "two_uuids.grib2"
    two_uuid_path.write_bytes(msg_unpaired + msg_b + tlat_a + tlon_a)

    with gribx.open_dataset(two_uuid_path, filter_by_keys={"shortName": "u"}) as ds_u_raw:
        assert "latitude" not in ds_u_raw.coords
    with gribx.open_dataset(two_uuid_path, filter_by_keys={"shortName": "t"}) as ds_t_paired:
        np.testing.assert_allclose(ds_t_paired["latitude"].values, clat_a, atol=1e-4)
    with pytest.raises(ValueError, match="unstructured_grid"):
        gribx.extract_polygon(
            two_uuid_path,
            [(0.0, 0.0), (0.0, 50.0), (40.0, 50.0), (40.0, 0.0)],
            filter_by_keys={"shortName": "u"},
        )

    # Multi-UUID fallback_source keys each UUID independently (neither overwrites the other)
    clat_b = np.array([-35.0, -25.0, -15.0, -5.0], dtype=np.float64)
    clon_b = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    tlat_b = gribx.encode_grib2_message(
        clat_b,
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 4,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "uuidOfHGrid": uuid_b,
            "centre": 98,
            "tablesVersion": 34,
            "discipline": 0,
            "parameterCategory": 191,
            "parameterNumber": 1,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )
    tlon_b = gribx.encode_grib2_message(
        clon_b,
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 4,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "uuidOfHGrid": uuid_b,
            "centre": 98,
            "tablesVersion": 34,
            "discipline": 0,
            "parameterCategory": 191,
            "parameterNumber": 2,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )
    both_uuid_path = tmp_path / "both_uuids.grib2"
    both_uuid_path.write_bytes(msg_unpaired + msg_b + tlat_a + tlon_a + tlat_b + tlon_b)
    ds_both_u = gribx.extract_polygon(
        both_uuid_path,
        [(-40.0, 90.0), (-40.0, 140.0), (0.0, 140.0), (0.0, 90.0)],
        filter_by_keys={"shortName": "u"},
    )
    try:
        np.testing.assert_allclose(ds_both_u["latitude"].values, clat_b, atol=1e-4)
        np.testing.assert_allclose(ds_both_u["u"].values, vals_b, atol=1e-2)
    finally:
        ds_both_u.close()

    # 3. Empty unstructured grid (numberOfPoints == 0) rejects non-empty clat/clon
    empty_raw = gribx.encode_grib2_message(
        np.array([], dtype=np.float64),
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 0,
            "uuidOfHGrid": uuid_a,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )
    empty_idx = gribx.GribIndex.from_bytes(empty_raw)
    with pytest.raises(ValueError, match="does not match"):
        empty_idx.grid_coordinates(0, clat=bad_lat, clon=bad_lon)
    ok_empty = empty_idx.grid_coordinates(0, clat=[], clon=[])
    assert len(ok_empty["latitudes"]) == 0

    # 4. from-netcdf CLI inherits _add_compression_args (--progress / --progress-mode)
    import importlib.util

    res_help = _run_cli("from-netcdf", "--help")
    assert res_help.returncode == 0
    assert "--progress" in res_help.stdout
    assert "--progress-mode" in res_help.stdout
    nc_engine = next(
        (
            eng
            for mod, eng in (("netCDF4", "netcdf4"), ("h5netcdf", "h5netcdf"), ("scipy", "scipy"))
            if importlib.util.find_spec(mod) is not None
        ),
        None,
    )
    if nc_engine is not None:
        nc_in = tmp_path / "prog_in.nc"
        grib_prog_src = gribx.encode_grib2(
            np.arange(6, dtype=np.float64).reshape(2, 3),
            gridType="regular_ll",
            Ni=3,
            Nj=2,
            latitudeOfFirstGridPointInDegrees=10.0,
            latitudeOfLastGridPointInDegrees=0.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=20.0,
            iDirectionIncrementInDegrees=10.0,
            jDirectionIncrementInDegrees=10.0,
            shortName="t",
            dataDate=20240601,
            dataTime=0,
        )
        grib_prog_in = tmp_path / "prog_src.grib2"
        grib_prog_in.write_bytes(grib_prog_src)
        res_to_prog = _run_cli(
            "to-netcdf",
            str(grib_prog_in),
            "-o",
            str(nc_in),
            "--engine",
            nc_engine,
            "-q",
        )
        assert res_to_prog.returncode == 0, res_to_prog.stderr
        grib_prog_out = tmp_path / "prog_out.grib2"
        res_prog = _run_cli(
            "from-netcdf",
            str(nc_in),
            "-o",
            str(grib_prog_out),
            "--engine",
            nc_engine,
            "--progress-mode",
            "line",
            "-q",
        )
        assert res_prog.returncode == 0, res_prog.stderr
        assert grib_prog_out.exists()


def test_unstructured_dataset_radian_coords_convert_to_degrees() -> None:
    import gribx

    clat_deg = np.array([10.0, 20.0, 30.0, -15.0], dtype=np.float64)
    clon_deg = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    vals = np.array([280.0, 285.0, 290.0, 275.0], dtype=np.float64)
    raw = _synthetic_icon_message(vals, short_name="t")

    for unit_str in ("radian", "rad"):
        ds_grid = xr.Dataset(
            {
                "clat": ("cell", np.deg2rad(clat_deg), {"units": unit_str}),
                "clon": ("cell", np.deg2rad(clon_deg), {"units": unit_str}),
            }
        )
        with gribx.open_dataset(raw, coords=ds_grid) as ds:
            np.testing.assert_allclose(ds["latitude"].values, clat_deg, atol=1e-10)
            np.testing.assert_allclose(ds["longitude"].values, clon_deg, atol=1e-10)
            np.testing.assert_allclose(ds["t"].values, vals, atol=1e-2)

        pts = gribx.nearest_points(raw, 20.05, 110.05, k=1, coords=ds_grid)
        assert pts[0]["index"] == 1
        assert pts[0]["lat"] == pytest.approx(20.0, abs=1e-6)
        assert pts[0]["lon"] == pytest.approx(110.0, abs=1e-6)
        assert pts[0]["value"] == pytest.approx(285.0, abs=1e-2)

        ds_poly = gribx.extract_polygon(
            raw,
            [(15.0, 105.0), (15.0, 125.0), (35.0, 125.0), (35.0, 105.0)],
            coords=ds_grid,
        )
        try:
            np.testing.assert_allclose(ds_poly["latitude"].values, [20.0, 30.0], atol=1e-10)
            np.testing.assert_allclose(ds_poly["t"].values, [285.0, 290.0], atol=1e-2)
        finally:
            ds_poly.close()


def test_mercator_cf_crs_ignores_orientation_of_grid() -> None:
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    vals = np.linspace(260.0, 290.0, 12, dtype=np.float64).reshape(3, 4)
    cases: list[tuple[str, bytes]] = [
        (
            "mercator",
            gribx.encode_grib2_message(
                vals.ravel(),
                {
                    "gridType": "mercator",
                    "Ni": 4,
                    "Nj": 3,
                    "latitudeOfFirstGridPointInDegrees": 10.0,
                    "longitudeOfFirstGridPointInDegrees": 5.0,
                    "latitudeOfLastGridPointInDegrees": 20.0,
                    "longitudeOfLastGridPointInDegrees": 25.0,
                    "LaDInDegrees": 20.0,
                    "orientationOfTheGridInDegrees": 15.0,
                    "DiInMetres": 50000.0,
                    "DjInMetres": 50000.0,
                    "shortName": "t",
                    "dataDate": 20240601,
                    "dataTime": 0,
                },
                packing="simple",
                bits_per_value=16,
            ),
        ),
        (
            "mercator_lam",
            gribx.encode_grib2_message(
                vals.ravel(),
                {
                    "gridType": "mercator_lam",
                    "Ni": 4,
                    "Nj": 3,
                    "latitudeOfFirstGridPointInDegrees": 10.0,
                    "longitudeOfFirstGridPointInDegrees": 5.0,
                    "latitudeOfLastGridPointInDegrees": 20.0,
                    "longitudeOfLastGridPointInDegrees": 25.0,
                    "LaDInDegrees": 20.0,
                    "orientationOfTheGridInDegrees": 15.0,
                    "DiInMetres": 50000.0,
                    "DjInMetres": 50000.0,
                    "shortName": "t",
                    "dataDate": 20240601,
                    "dataTime": 0,
                },
                packing="simple",
                bits_per_value=16,
            ),
        ),
        (
            "mercator_bf",
            gribx.encode_grib2(
                np.zeros(68, dtype=np.float64),
                gridType="mercator_bf",
                biFourierResolutionParameterN=4,
                biFourierResolutionParameterM=4,
                biFourierTruncationType=88,
                LxInMetres=10000,
                LuxInMetres=8000,
                LcxInMetres=1000,
                LyInMetres=10000,
                LuyInMetres=8000,
                LcyInMetres=1000,
                LaDInDegrees=20.0,
                orientationOfTheGridInDegrees=15.0,
                latitudeOfFirstGridPointInDegrees=10.0,
                longitudeOfFirstGridPointInDegrees=5.0,
                latitudeOfLastGridPointInDegrees=20.0,
                longitudeOfLastGridPointInDegrees=25.0,
                discipline=0,
                parameterCategory=0,
                parameterNumber=0,
                packing="bifourier_complex",
                bits_per_value=16,
            ),
        ),
        (
            "grib1_mercator",
            gribx.encode_grib2(
                vals,
                edition=1,
                gridType="mercator",
                Ni=4,
                Nj=3,
                latitudeOfFirstGridPointInDegrees=10.0,
                longitudeOfFirstGridPointInDegrees=5.0,
                latitudeOfLastGridPointInDegrees=20.0,
                longitudeOfLastGridPointInDegrees=25.0,
                LaDInDegrees=20.0,
                orientationOfTheGridInDegrees=15.0,
                DiInMetres=50000.0,
                DjInMetres=50000.0,
                shortName="t",
                dataDate=20240601,
                dataTime=0,
            ),
        ),
    ]

    for label, raw in cases:
        idx = gribx.GribIndex.from_bytes(raw)
        spec = idx.grid_spec(0)
        expected_orient = 0.0 if label == "grib1_mercator" else 15.0
        assert spec["orientation_of_grid"] == pytest.approx(expected_orient, abs=1e-3), label
        crs_info = cf_crs_from_grid_spec(spec)
        assert crs_info is not None, label
        assert crs_info["grid_mapping_name"] == "mercator", label
        assert crs_info["longitude_of_projection_origin"] == pytest.approx(0.0, abs=1e-6), label
        assert 'PARAMETER["Longitude of natural origin",0' in crs_info["crs_wkt"], label


def test_from_netcdf_and_to_grib_cf_scalar_grid_mapping_data_var(tmp_path: Path) -> None:
    import importlib.util

    import gribx

    nc_engine = next(
        (
            eng
            for mod, eng in (("netCDF4", "netcdf4"), ("h5netcdf", "h5netcdf"), ("scipy", "scipy"))
            if importlib.util.find_spec(mod) is not None
        ),
        None,
    )
    if nc_engine is None:
        pytest.skip("no NetCDF writer engine available")

    ny, nx = 3, 4
    vals = np.linspace(270.0, 290.0, ny * nx, dtype=np.float64).reshape(ny, nx)
    lats_2d = np.linspace(35.0, 45.0, ny)[:, None] + np.zeros((1, nx))
    lons_2d = np.zeros((ny, 1)) + np.linspace(250.0, 265.0, nx)[None, :]
    x_m = np.arange(nx, dtype=np.float64) * 50_000.0
    y_m = np.arange(ny, dtype=np.float64) * 50_000.0

    # Standard CF-1.8 NetCDF layout: scalar `crs` stored as a data_var (not in `coordinates`)
    ds_cf = xr.Dataset(
        data_vars={
            "t": (
                ("y", "x"),
                vals,
                {"units": "K", "standard_name": "air_temperature", "grid_mapping": "crs"},
            ),
            "crs": (
                (),
                np.int32(0),
                {
                    "grid_mapping_name": "lambert_conformal_conic",
                    "standard_parallel": [30.0, 60.0],
                    "latitude_of_projection_origin": 40.0,
                    "longitude_of_central_meridian": 260.0,
                },
            ),
        },
        coords={
            "x": ("x", x_m, {"units": "m"}),
            "y": ("y", y_m, {"units": "m"}),
            "latitude": (("y", "x"), lats_2d),
            "longitude": (("y", "x"), lons_2d),
        },
    )
    nc_path = tmp_path / "cf_scalar_crs.nc"
    ds_cf.to_netcdf(nc_path, engine=nc_engine)

    # 1. Direct to_grib on default xr.open_dataset (decode_coords=True leaves `crs` in data_vars)
    out_all = tmp_path / "out_all.grib2"
    out_sel = tmp_path / "out_sel.grib2"
    with xr.open_dataset(nc_path, engine=nc_engine) as ds_default:
        assert "crs" in ds_default.data_vars
        gribx.to_grib(ds_default, out_all, no_warn=True)
        gribx.to_grib(ds_default, out_sel, variables=["t"], no_warn=True)

    for grib_out in (out_all, out_sel):
        idx = gribx.GribIndex.open(str(grib_out))
        assert len(idx) == 1
        meta = idx.meta_one(0)
        assert meta["gridType"] == "lambert"
        assert meta["shortName"] == "t"
        np.testing.assert_allclose(idx.decode_one(0).reshape(ny, nx), vals, atol=1e-2)

    # 2. CLI `gribx from-netcdf` with decode_coords="all"
    out_cli = tmp_path / "out_cli.grib2"
    proc = _run_cli(
        "from-netcdf",
        str(nc_path),
        "-o",
        str(out_cli),
        "--engine",
        nc_engine,
        "--json",
    )
    assert proc.returncode == 0, proc.stderr
    idx_cli = gribx.GribIndex.open(str(out_cli))
    assert len(idx_cli) == 1
    assert idx_cli.meta_one(0)["gridType"] == "lambert"
    np.testing.assert_allclose(idx_cli.decode_one(0).reshape(ny, nx), vals, atol=1e-2)


def _encode_wmo_unstructured_coord(
    vals: np.ndarray,
    *,
    parameter_number: int,
    uuid: str,
    grid_ref: int,
    centre: int = 78,
) -> bytes:
    import gribx

    return gribx.encode_grib2_message(
        vals,
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": int(vals.size),
            "numberOfGridUsed": 26,
            "numberOfGridInReference": grid_ref,
            "uuidOfHGrid": uuid,
            "centre": centre,
            "tablesVersion": 34,
            "discipline": 0,
            "parameterCategory": 191,
            "parameterNumber": parameter_number,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ieee",
        precision=2,
    )


def test_unstructured_staggered_ref_wmo_and_dwd_local_pairing(tmp_path: Path) -> None:
    import gribx

    uuid_shared = "12345678-9abc-def0-1234-56789abcdef0"
    lat_cell = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    lon_cell = np.array([11.0, 12.0, 13.0, 14.0], dtype=np.float64)
    lat_vert = np.array([21.0, 22.0, 23.0, 24.0], dtype=np.float64)
    lon_vert = np.array([31.0, 32.0, 33.0, 34.0], dtype=np.float64)
    lat_edge = np.array([-11.0, -12.0, -13.0, -14.0], dtype=np.float64)
    lon_edge = np.array([101.0, 102.0, 103.0, 104.0], dtype=np.float64)

    msg_cell = _synthetic_icon_message(
        np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64),
        short_name="t",
        uuid=uuid_shared,
        centre=78,
        numberOfGridInReference=1,
    )
    msg_vert = _synthetic_icon_message(
        np.array([284.0, 285.0, 286.0, 287.0], dtype=np.float64),
        short_name="u",
        uuid=uuid_shared,
        centre=78,
        numberOfGridInReference=2,
    )
    msg_edge = _synthetic_icon_message(
        np.array([288.0, 289.0, 290.0, 291.0], dtype=np.float64),
        short_name="v",
        uuid=uuid_shared,
        centre=78,
        numberOfGridInReference=3,
    )
    msg_wgrid = _synthetic_icon_message(
        np.array([292.0, 293.0, 294.0, 295.0], dtype=np.float64),
        short_name="w",
        uuid=uuid_shared,
        centre=78,
        numberOfGridInReference=4,
    )

    coords_bytes = (
        _encode_wmo_unstructured_coord(lat_cell, parameter_number=1, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lon_cell, parameter_number=2, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lat_vert, parameter_number=1, uuid=uuid_shared, grid_ref=2)
        + _encode_wmo_unstructured_coord(lon_vert, parameter_number=2, uuid=uuid_shared, grid_ref=2)
        + _encode_wmo_unstructured_coord(lat_edge, parameter_number=1, uuid=uuid_shared, grid_ref=3)
        + _encode_wmo_unstructured_coord(lon_edge, parameter_number=2, uuid=uuid_shared, grid_ref=3)
    )
    staggered_path = tmp_path / "staggered_icon_dwd.grib2"
    staggered_path.write_bytes(msg_cell + msg_vert + msg_edge + msg_wgrid + coords_bytes)

    # Both prefer_local=False (WMO tlat/ulat/vlat) and prefer_local=True (DWD CLAT/VLAT/ELAT)
    # must bind strictly by numberOfGridInReference without cross-binding vlat/VLAT.
    for prefer_local in (False, True):
        idx = gribx.GribIndex.open(str(staggered_path), prefer_local=prefer_local)
        c0 = idx.grid_coordinates(0)
        c1 = idx.grid_coordinates(1)
        c2 = idx.grid_coordinates(2)
        c3 = idx.grid_coordinates(3)
        np.testing.assert_allclose(c0["latitudes"], lat_cell, atol=1e-4)
        np.testing.assert_allclose(c0["longitudes"], lon_cell, atol=1e-4)
        np.testing.assert_allclose(c1["latitudes"], lat_vert, atol=1e-4)
        np.testing.assert_allclose(c1["longitudes"], lon_vert, atol=1e-4)
        np.testing.assert_allclose(c2["latitudes"], lat_edge, atol=1e-4)
        np.testing.assert_allclose(c2["longitudes"], lon_edge, atol=1e-4)
        assert c3["kind"] == "unsupported"

    # Filtered GribIndex rescan must preserve prefer_local and definitions_path overlay
    overlay_dir = tmp_path / "defs"
    overlay_dir.mkdir()
    local_dir = overlay_dir / "grib2" / "localConcepts" / "edzw"
    local_dir.mkdir(parents=True)
    (local_dir / "shortName.def").write_text(
        "'OVL_VERT' = {\n  discipline = 0 ;\n  parameterCategory = 2 ;\n  parameterNumber = 2 ;\n}\n",
        encoding="utf-8",
    )
    filtered_local = gribx.GribIndex.open(
        str(staggered_path),
        prefer_local=True,
        definitions_path=[str(overlay_dir)],
        filter_by_keys={"shortName": "OVL_VERT"},
    )
    assert len(filtered_local) == 1
    fc = filtered_local.grid_coordinates(0)
    np.testing.assert_allclose(fc["latitudes"], lat_vert, atol=1e-4)
    np.testing.assert_allclose(fc["longitudes"], lon_vert, atol=1e-4)

    # Case-insensitive shortName fallback scoped by numberOfGridInReference (non-WMO triples)
    (local_dir / "shortName.def").write_text(
        "'OVL_VERT' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 2 ;\n"
        "  parameterNumber = 2 ;\n"
        "}\n"
        "'OVL_EDGE' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 2 ;\n"
        "  parameterNumber = 3 ;\n"
        "}\n"
        "'VLAT' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 192 ;\n"
        "  parameterNumber = 10 ;\n"
        "}\n"
        "'VLON' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 192 ;\n"
        "  parameterNumber = 11 ;\n"
        "}\n"
        "'ELAT' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 192 ;\n"
        "  parameterNumber = 12 ;\n"
        "}\n"
        "'ELON' = {\n"
        "  discipline = 0 ;\n"
        "  parameterCategory = 192 ;\n"
        "  parameterNumber = 13 ;\n"
        "}\n",
        encoding="utf-8",
    )

    def _custom_coord(vals: np.ndarray, pnum: int, ref: int) -> bytes:
        return gribx.encode_grib2_message(
            vals,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": int(vals.size),
                "numberOfGridUsed": 26,
                "numberOfGridInReference": ref,
                "uuidOfHGrid": uuid_shared,
                "centre": 78,
                "tablesVersion": 34,
                "discipline": 0,
                "parameterCategory": 192,
                "parameterNumber": pnum,
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="ieee",
            precision=2,
        )

    sn_fallback_path = tmp_path / "shortname_fallback.grib2"
    sn_fallback_path.write_bytes(
        msg_vert
        + msg_edge
        + _custom_coord(lat_vert, 10, 2)
        + _custom_coord(lon_vert, 11, 2)
        + _custom_coord(lat_edge, 12, 3)
        + _custom_coord(lon_edge, 13, 3)
    )
    idx_sn = gribx.GribIndex.open(
        str(sn_fallback_path),
        prefer_local=True,
        definitions_path=[str(overlay_dir)],
        filter_by_keys={"shortName": "OVL_EDGE"},
    )
    sn_c = idx_sn.grid_coordinates(0)
    np.testing.assert_allclose(sn_c["latitudes"], lat_edge, atol=1e-4)
    np.testing.assert_allclose(sn_c["longitudes"], lon_edge, atol=1e-4)

    with gribx.open_dataset(
        sn_fallback_path,
        prefer_local=True,
        definitions_path=[str(overlay_dir)],
        filter_by_keys={"shortName": "OVL_VERT"},
    ) as ds_sn_u:
        np.testing.assert_allclose(ds_sn_u["latitude"].values, lat_vert, atol=1e-4)
        np.testing.assert_allclose(ds_sn_u["longitude"].values, lon_vert, atol=1e-4)


def test_unstructured_empty_coords_index_raises_value_error(tmp_path: Path) -> None:
    import gribx

    vals = np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64)
    raw = _synthetic_icon_message(vals, short_name="t")
    idx = gribx.GribIndex.from_bytes(raw)

    with pytest.raises(ValueError, match="no paired coordinate"):
        gribx.open_dataset(idx, coords=idx)
    with pytest.raises(ValueError, match="no paired coordinate"):
        gribx.nearest_points(idx, 10.0, 20.0, coords=idx)

    # Mismatched numberOfGridInReference in coords= must raise ValueError instead of cross-binding
    uuid_shared = "12345678-9abc-def0-1234-56789abcdef0"
    msg_ref2 = _synthetic_icon_message(vals, short_name="u", uuid=uuid_shared, numberOfGridInReference=2)
    coords_ref1 = _encode_wmo_unstructured_coord(
        np.array([1.0, 2.0, 3.0, 4.0]), parameter_number=1, uuid=uuid_shared, grid_ref=1
    ) + _encode_wmo_unstructured_coord(
        np.array([11.0, 12.0, 13.0, 14.0]), parameter_number=2, uuid=uuid_shared, grid_ref=1
    )
    with pytest.raises(ValueError, match="no paired coordinate"):
        gribx.open_dataset(msg_ref2, coords=coords_ref1)


def test_unstructured_open_dataset_filtered_fallback_source(tmp_path: Path) -> None:
    import gribx

    uuid_shared = "22334455-6677-8899-aabb-ccddeeff0011"
    lat_t = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lon_t = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    lat_u = np.array([-5.0, -15.0, -25.0, -35.0], dtype=np.float64)
    lon_u = np.array([110.0, 120.0, 130.0, 140.0], dtype=np.float64)

    path = tmp_path / "filtered_staggered.grib2"
    path.write_bytes(
        _synthetic_icon_message(
            np.array([1.0, 2.0, 3.0, 4.0]), short_name="t", uuid=uuid_shared, numberOfGridInReference=1
        )
        + _synthetic_icon_message(
            np.array([5.0, 6.0, 7.0, 8.0]), short_name="u", uuid=uuid_shared, numberOfGridInReference=2
        )
        + _encode_wmo_unstructured_coord(lat_t, parameter_number=1, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lon_t, parameter_number=2, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lat_u, parameter_number=1, uuid=uuid_shared, grid_ref=2)
        + _encode_wmo_unstructured_coord(lon_u, parameter_number=2, uuid=uuid_shared, grid_ref=2)
    )

    for use_cache in (False, True):
        with gribx.open_dataset(
            path,
            filter_by_keys={"shortName": "u"},
            cache_index=use_cache,
        ) as ds_u:
            assert "latitude" in ds_u.coords
            np.testing.assert_allclose(ds_u["latitude"].values, lat_u, atol=1e-4)
            np.testing.assert_allclose(ds_u["longitude"].values, lon_u, atol=1e-4)


def test_unstructured_geocache_isolation_across_files(tmp_path: Path) -> None:
    import gribx

    zero_uuid = "0" * 32
    vals = np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64)
    msg_zero = _synthetic_icon_message(
        vals, short_name="t", uuid=zero_uuid, centre=78, numberOfGridInReference=1
    )

    file_a = tmp_path / "unpaired_zero_uuid.grib2"
    file_a.write_bytes(msg_zero)

    lat_b = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    lon_b = np.array([50.0, 60.0, 70.0, 80.0], dtype=np.float64)
    file_b = tmp_path / "paired_zero_uuid_b.grib2"
    file_b.write_bytes(
        msg_zero
        + _encode_wmo_unstructured_coord(lat_b, parameter_number=1, uuid=zero_uuid, grid_ref=1)
        + _encode_wmo_unstructured_coord(lon_b, parameter_number=2, uuid=zero_uuid, grid_ref=1)
    )

    lat_c = np.array([-10.0, -20.0, -30.0, -40.0], dtype=np.float64)
    lon_c = np.array([150.0, 160.0, 170.0, 180.0], dtype=np.float64)
    file_c = tmp_path / "paired_zero_uuid_c.grib2"
    file_c.write_bytes(
        msg_zero
        + _encode_wmo_unstructured_coord(lat_c, parameter_number=1, uuid=zero_uuid, grid_ref=1)
        + _encode_wmo_unstructured_coord(lon_c, parameter_number=2, uuid=zero_uuid, grid_ref=1)
    )

    with gribx.open_dataset(file_a, cache_geo_coords=True) as ds_a:
        assert "latitude" not in ds_a.coords

    with gribx.open_dataset(file_b, cache_geo_coords=True) as ds_b:
        assert "latitude" in ds_b.coords
        np.testing.assert_allclose(ds_b["latitude"].values, lat_b, atol=1e-4)
        np.testing.assert_allclose(ds_b["longitude"].values, lon_b, atol=1e-4)

    with gribx.open_dataset(file_c, cache_geo_coords=True) as ds_c:
        assert "latitude" in ds_c.coords
        np.testing.assert_allclose(ds_c["latitude"].values, lat_c, atol=1e-4)
        np.testing.assert_allclose(ds_c["longitude"].values, lon_c, atol=1e-4)


def test_set_unstructured_coords_updates_hash_and_uuid_ref() -> None:
    import gribx

    uuid_a = "00112233-4455-6677-8899-aabbccddeeff"
    uuid_a_upper = uuid_a.upper()
    uuid_a_hex = uuid_a.replace("-", "")
    vals = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    msg_ref1 = _synthetic_icon_message(vals, short_name="t", uuid=uuid_a, numberOfGridInReference=1)
    msg_ref2 = _synthetic_icon_message(vals, short_name="u", uuid=uuid_a, numberOfGridInReference=2)
    idx = gribx.GribIndex.from_bytes(msg_ref1 + msg_ref2)

    lat1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    lon1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    lat2 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    lon2 = np.array([50.0, 60.0, 70.0, 80.0], dtype=np.float64)

    # Scoped to ref=1: must not leak onto ref=2
    idx.set_unstructured_coords(
        lat1,
        lon1,
        uuid=uuid_a_upper,
        grid_hash=idx.grid_hash(0),
        number_of_grid_in_reference=1,
    )
    c0 = idx.grid_coordinates(0)
    np.testing.assert_allclose(c0["latitudes"], lat1)
    np.testing.assert_allclose(c0["longitudes"], lon1)
    assert idx.grid_coordinates(1)["kind"] == "unsupported"

    # Scoped to ref=2 via normalized 32-hex UUID
    idx.set_unstructured_coords(lat2, lon2, uuid=uuid_a_hex, number_of_grid_in_reference=2)
    c1 = idx.grid_coordinates(1)
    np.testing.assert_allclose(c1["latitudes"], lat2)
    np.testing.assert_allclose(c1["longitudes"], lon2)

    # Passing both grid_hash and uuid without ref updates BOTH by_hash and (uuid, None) wildcard
    idx_both = gribx.GribIndex.from_bytes(msg_ref1 + msg_ref2)
    idx_both.set_unstructured_coords(lat1, lon1, uuid=uuid_a_upper, grid_hash=idx_both.grid_hash(0))
    c_both_0 = idx_both.grid_coordinates(0)
    c_both_1 = idx_both.grid_coordinates(1)
    np.testing.assert_allclose(c_both_0["latitudes"], lat1)
    np.testing.assert_allclose(c_both_1["latitudes"], lat1)


def test_grid_spec_include_coords_unstructured_roundtrip_and_wrappers(tmp_path: Path) -> None:
    import gribx

    uuid_shared = "12345678-9abc-def0-1234-56789abcdef0"
    lat_cell = np.array([5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lon_cell = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    lat_vert = np.array([-10.0, -20.0, -30.0, -40.0, -50.0, -60.0], dtype=np.float64)
    lon_vert = np.array([100.0, 110.0, 120.0, 130.0, 140.0, 150.0], dtype=np.float64)

    msg_cell = _synthetic_icon_message(
        np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64),
        short_name="t",
        uuid=uuid_shared,
        numberOfGridInReference=1,
    )
    msg_vert = _synthetic_icon_message(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
        short_name="u",
        uuid=uuid_shared,
        numberOfGridInReference=2,
    )

    # 1. Unresolved unstructured grid omits coordinates even when include_coords=True
    idx_raw = gribx.GribIndex.from_bytes(msg_cell + msg_vert)
    spec_default = idx_raw.grid_spec(0)
    assert "latitudes" not in spec_default
    assert "longitudes" not in spec_default
    spec_unresolved = idx_raw.grid_spec(0, include_coords=True)
    assert spec_unresolved["family"] == "unstructured"
    assert "latitudes" not in spec_unresolved
    assert "longitudes" not in spec_unresolved

    # 2. Regular grid with include_coords=True stays clean without error
    reg_raw = gribx.encode_grib2_message(
        np.zeros((2, 3), dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 3,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 20.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    spec_reg = gribx.grid_spec(reg_raw, include_coords=True)
    assert spec_reg["family"] == "regular_ll"
    assert "latitudes" not in spec_reg

    # 3. Bound set_unstructured_coords round-trips via grid_spec(..., include_coords=True)
    idx_raw.set_unstructured_coords(lat_cell, lon_cell, uuid=uuid_shared, number_of_grid_in_reference=1)
    idx_raw.set_unstructured_coords(lat_vert, lon_vert, uuid=uuid_shared, number_of_grid_in_reference=2)

    assert "latitudes" not in idx_raw.grid_spec(0)
    assert "latitudes" not in gribx.grid_spec(idx_raw, 0)

    spec_c = idx_raw.grid_spec(0, include_coords=True)
    spec_v = gribx.grid_spec(idx_raw, 1, include_coords=True)
    assert isinstance(spec_c["latitudes"], np.ndarray) and spec_c["latitudes"].dtype == np.float64
    np.testing.assert_allclose(spec_c["latitudes"], lat_cell)
    np.testing.assert_allclose(spec_c["longitudes"], lon_cell)
    np.testing.assert_allclose(spec_v["latitudes"], lat_vert)
    np.testing.assert_allclose(spec_v["longitudes"], lon_vert)

    # 4. Field, FieldList, and Dataset wrappers forward include_coords cleanly
    combined_path = tmp_path / "paired_staggered.grib2"
    combined_path.write_bytes(
        msg_cell
        + msg_vert
        + _encode_wmo_unstructured_coord(lat_cell, parameter_number=1, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lon_cell, parameter_number=2, uuid=uuid_shared, grid_ref=1)
        + _encode_wmo_unstructured_coord(lat_vert, parameter_number=1, uuid=uuid_shared, grid_ref=2)
        + _encode_wmo_unstructured_coord(lon_vert, parameter_number=2, uuid=uuid_shared, grid_ref=2)
    )
    fl = gribx.open_fieldlist(combined_path)
    assert "latitudes" not in fl[0].grid_spec()
    assert "latitudes" not in fl.grid_spec(0)
    fl_spec_v = fl.grid_spec(1, include_coords=True)
    f0_spec = fl[0].grid_spec(include_coords=True)
    np.testing.assert_allclose(f0_spec["latitudes"], lat_cell, atol=1e-4)
    np.testing.assert_allclose(fl_spec_v["latitudes"], lat_vert, atol=1e-4)
    np.testing.assert_allclose(gribx.grid_spec(fl[1], include_coords=True)["longitudes"], lon_vert, atol=1e-4)

    hc_ds = gribx.open_file(combined_path, filter_by_keys={"shortName": "u"})
    assert "latitudes" not in hc_ds.grid_spec()
    hc_spec = gribx.grid_spec(hc_ds, include_coords=True)
    np.testing.assert_allclose(hc_spec["latitudes"], lat_vert, atol=1e-4)
    np.testing.assert_allclose(hc_spec["longitudes"], lon_vert, atol=1e-4)


def test_unstructured_icon_dataset_case_insensitive_disambiguation_and_precedence(
    tmp_path: Path,
) -> None:
    import gribx

    uuid_a = "12345678-9abc-def0-1234-56789abcdef0"
    uuid_b = "fedcba98-7654-3210-fedc-ba9876543210"

    lat_cell = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    lon_cell = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    lat_vert = np.array([-15.0, -5.0, 5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lon_vert = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0], dtype=np.float64)
    lat_edge = np.array([-45.0, -35.0, -25.0, -15.0, -5.0, 5.0, 15.0, 25.0, 35.0], dtype=np.float64)
    lon_edge = np.array([200.0, 210.0, 220.0, 230.0, 240.0, 250.0, 260.0, 270.0, 280.0], dtype=np.float64)

    msg_cell = _synthetic_icon_message(
        np.array([280.0, 281.0, 282.0, 283.0], dtype=np.float64),
        short_name="t",
        uuid=uuid_a,
        numberOfGridInReference=1,
    )
    msg_vert = _synthetic_icon_message(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
        short_name="u",
        uuid=uuid_a,
        numberOfGridInReference=2,
    )
    msg_edge = _synthetic_icon_message(
        np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0], dtype=np.float64),
        short_name="v",
        uuid=uuid_a,
        numberOfGridInReference=3,
    )
    staggered_path = tmp_path / "icon_staggered_fields.grib2"
    staggered_path.write_bytes(msg_cell + msg_vert + msg_edge)

    # 1. Companion xarray Dataset with uppercase CLAT/CLON, VLAT/VLON, ELAT/ELON in radians
    ds_icon = xr.Dataset(
        {
            "CLAT": ("cell", np.deg2rad(lat_cell), {"units": "radian"}),
            "CLON": ("cell", np.deg2rad(lon_cell), {"units": "radian"}),
            "VLAT": ("vertex", np.deg2rad(lat_vert), {"units": "radians"}),
            "VLON": ("vertex", np.deg2rad(lon_vert), {"units": "radians"}),
            "ELAT": ("edge", np.deg2rad(lat_edge), {"units": "rad"}),
            "ELON": ("edge", np.deg2rad(lon_edge), {"units": "rad"}),
        }
    )

    for prefer_local in (False, True):
        pts_v = gribx.nearest_points(
            staggered_path,
            24.9,
            90.1,
            k=1,
            index=1,
            prefer_local=prefer_local,
            coords=ds_icon,
        )
        assert pts_v[0]["index"] == 4
        assert pts_v[0]["lat"] == pytest.approx(25.0, abs=1e-6)
        assert pts_v[0]["lon"] == pytest.approx(90.0, abs=1e-6)

        pts_e = gribx.nearest_points(
            staggered_path,
            -34.9,
            210.1,
            k=1,
            index=2,
            prefer_local=prefer_local,
            coords=ds_icon,
        )
        assert pts_e[0]["index"] == 1
        assert pts_e[0]["lat"] == pytest.approx(-35.0, abs=1e-6)
        assert pts_e[0]["lon"] == pytest.approx(210.0, abs=1e-6)

    with gribx.open_dataset(
        staggered_path,
        filter_by_keys={"shortName": "u"},
        coords=ds_icon,
    ) as ds_v:
        np.testing.assert_allclose(ds_v["latitude"].values, lat_vert, atol=1e-10)
        np.testing.assert_allclose(ds_v["longitude"].values, lon_vert, atol=1e-10)

    with gribx.open_dataset(
        staggered_path,
        filter_by_keys={"shortName": "v"},
        coords=ds_icon,
    ) as ds_e:
        np.testing.assert_allclose(ds_e["latitude"].values, lat_edge, atol=1e-10)
        np.testing.assert_allclose(ds_e["longitude"].values, lon_edge, atol=1e-10)

    # Mapping with uppercase VLAT/VLON / ELAT/ELON works identically
    pts_map = gribx.nearest_points(
        msg_edge,
        -34.9,
        210.1,
        k=1,
        coords={
            "ELAT": xr.DataArray(np.deg2rad(lat_edge), attrs={"units": "rad"}),
            "ELON": xr.DataArray(np.deg2rad(lon_edge), attrs={"units": "rad"}),
        },
    )
    assert pts_map[0]["index"] == 1

    # 2. Equal numberOfPoints disambiguates by numberOfGridInReference & uuidOfHGrid
    lat_v4 = np.array([-1.0, -2.0, -3.0, -4.0], dtype=np.float64)
    lon_v4 = np.array([61.0, 62.0, 63.0, 64.0], dtype=np.float64)
    lat_e4 = np.array([-21.0, -22.0, -23.0, -24.0], dtype=np.float64)
    lon_e4 = np.array([161.0, 162.0, 163.0, 164.0], dtype=np.float64)
    msg_vert4 = _synthetic_icon_message(
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
        short_name="u",
        uuid=uuid_a,
        numberOfGridInReference=2,
    )
    msg_edge4 = _synthetic_icon_message(
        np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64),
        short_name="v",
        uuid=uuid_a,
        numberOfGridInReference=3,
    )
    ds_equal_npts = xr.Dataset(
        {
            "CLAT": ("p", lat_cell),
            "CLON": ("p", lon_cell),
            "VLAT": ("p", lat_v4),
            "VLON": ("p", lon_v4),
            "ELAT": ("p", lat_e4),
            "ELON": ("p", lon_e4),
        }
    )
    with gribx.open_dataset(msg_vert4, coords=ds_equal_npts) as ds_eq_v:
        np.testing.assert_allclose(ds_eq_v["latitude"].values, lat_v4)
        np.testing.assert_allclose(ds_eq_v["longitude"].values, lon_v4)
    with gribx.open_dataset(msg_edge4, coords=ds_equal_npts) as ds_eq_e:
        np.testing.assert_allclose(ds_eq_e["latitude"].values, lat_e4)
        np.testing.assert_allclose(ds_eq_e["longitude"].values, lon_e4)

    # WMO convention Dataset (tlat/ulat/vlat, no elat) resolves vlat as edge (ref=3) and ulat as vertex (ref=2)
    ds_wmo_names = xr.Dataset(
        {
            "tlat": ("p", lat_cell),
            "tlon": ("p", lon_cell),
            "ulat": ("p", lat_v4),
            "ulon": ("p", lon_v4),
            "vlat": ("p", lat_e4),
            "vlon": ("p", lon_e4),
        }
    )
    with gribx.open_dataset(msg_vert4, coords=ds_wmo_names) as ds_wmo_v:
        np.testing.assert_allclose(ds_wmo_v["latitude"].values, lat_v4)
    with gribx.open_dataset(msg_edge4, coords=ds_wmo_names) as ds_wmo_e:
        np.testing.assert_allclose(ds_wmo_e["latitude"].values, lat_e4)

    # uuidOfHGrid disambiguation when multiple pairs share numberOfPoints
    ds_uuid = xr.Dataset(
        {
            "clat": ("p", lat_cell, {"uuidOfHGrid": uuid_b}),
            "clon": ("p", lon_cell, {"uuidOfHGrid": uuid_b}),
            "vlat": ("p", lat_v4, {"uuidOfHGrid": uuid_a, "numberOfGridInReference": 2}),
            "vlon": ("p", lon_v4, {"uuidOfHGrid": uuid_a, "numberOfGridInReference": 2}),
        }
    )
    with gribx.open_dataset(msg_vert4, coords=ds_uuid) as ds_u_match:
        np.testing.assert_allclose(ds_u_match["latitude"].values, lat_v4)

    # 3. Explicit coords= override precedence over embedded paired GRIB coords (fresh and cached GribIndex)
    embedded_msg = (
        msg_vert4
        + _encode_wmo_unstructured_coord(lat_v4, parameter_number=1, uuid=uuid_a, grid_ref=2)
        + _encode_wmo_unstructured_coord(lon_v4, parameter_number=2, uuid=uuid_a, grid_ref=2)
    )
    override_lat = np.array([71.0, 72.0, 73.0, 74.0], dtype=np.float64)
    override_lon = np.array([171.0, 172.0, 173.0, 174.0], dtype=np.float64)
    with gribx.open_dataset(
        embedded_msg,
        filter_by_keys={"shortName": "u"},
        coords={"VLAT": override_lat, "VLON": override_lon},
    ) as ds_override:
        np.testing.assert_allclose(ds_override["latitude"].values, override_lat)
        np.testing.assert_allclose(ds_override["longitude"].values, override_lon)

    idx_cached_override = gribx.GribIndex.from_bytes(embedded_msg)
    cached_spec = idx_cached_override.grid_spec(0, include_coords=True)
    np.testing.assert_allclose(cached_spec["latitudes"], lat_v4, atol=1e-4)
    pts_override = gribx.nearest_points(
        idx_cached_override,
        71.0,
        171.0,
        k=1,
        coords=(override_lat, override_lon),
    )
    assert pts_override[0]["index"] == 0
    assert pts_override[0]["lat"] == pytest.approx(71.0, abs=1e-6)
    assert pts_override[0]["lon"] == pytest.approx(171.0, abs=1e-6)

    # 4. Exact WMO (uuid, ref) beats an earlier wildcard (uuid=0, ref=0) WMO pair in GRIB
    zero_uuid = "0" * 32
    wildcard_coords = _encode_wmo_unstructured_coord(
        np.array([0.0, 0.0, 0.0, 0.0]), parameter_number=1, uuid=zero_uuid, grid_ref=0
    ) + _encode_wmo_unstructured_coord(
        np.array([0.0, 0.0, 0.0, 0.0]), parameter_number=2, uuid=zero_uuid, grid_ref=0
    )
    exact_coords = _encode_wmo_unstructured_coord(
        lat_v4, parameter_number=1, uuid=uuid_a, grid_ref=2
    ) + _encode_wmo_unstructured_coord(lon_v4, parameter_number=2, uuid=uuid_a, grid_ref=2)
    idx_priority = gribx.GribIndex.from_bytes(msg_vert4 + wildcard_coords + exact_coords)
    spec_priority = idx_priority.grid_spec(0, include_coords=True)
    np.testing.assert_allclose(spec_priority["latitudes"], lat_v4, atol=1e-4)
    np.testing.assert_allclose(spec_priority["longitudes"], lon_v4, atol=1e-4)

    # 4b. Non-WMO shortName fallback with unset ref=0 avoids prefer_local=False/True vertex/edge inversion
    # and prefers exact (uuid, ref) over an earlier wildcard shortName pair
    overlay_dir = tmp_path / "defs_staggered_sn"
    local_dir = overlay_dir / "grib2" / "localConcepts" / "edzw"
    local_dir.mkdir(parents=True)
    (local_dir / "shortName.def").write_text(
        "'VLAT' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 20 ;\n}\n"
        "'VLON' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 21 ;\n}\n"
        "'ELAT' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 22 ;\n}\n"
        "'ELON' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 23 ;\n}\n",
        encoding="utf-8",
    )
    grib2_dir = overlay_dir / "grib2"
    (grib2_dir / "shortName.def").write_text(
        "'ulat' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 30 ;\n}\n"
        "'ulon' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 31 ;\n}\n"
        "'vlat' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 20 ;\n}\n"
        "'vlon' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 21 ;\n}\n"
        "'tlat' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 32 ;\n}\n"
        "'tlon' = {\n  discipline = 0 ;\n  parameterCategory = 192 ;\n  parameterNumber = 33 ;\n}\n",
        encoding="utf-8",
    )

    def _custom_sn_coord(vals: np.ndarray, pnum: int, *, uuid_str: str = uuid_a, grid_ref: int = 0) -> bytes:
        return gribx.encode_grib2_message(
            vals,
            {
                "gridType": "unstructured_grid",
                "numberOfPoints": int(vals.size),
                "numberOfGridUsed": 26,
                "numberOfGridInReference": grid_ref,
                "uuidOfHGrid": uuid_str,
                "centre": 78,
                "tablesVersion": 34,
                "discipline": 0,
                "parameterCategory": 192,
                "parameterNumber": pnum,
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
            },
            packing="ieee",
            precision=2,
        )

    # Under prefer_local=True: pnum 20/21 is VLAT/VLON (vertex, ref=2) and 22/23 is ELAT/ELON (edge, ref=3)
    dwd_sn_bytes = (
        msg_vert4
        + msg_edge4
        + _custom_sn_coord(lat_v4, 20)
        + _custom_sn_coord(lon_v4, 21)
        + _custom_sn_coord(lat_e4, 22)
        + _custom_sn_coord(lon_e4, 23)
    )
    idx_dwd_sn = gribx.GribIndex.from_bytes(
        dwd_sn_bytes,
        prefer_local=True,
        definitions_path=[str(overlay_dir)],
    )
    np.testing.assert_allclose(idx_dwd_sn.grid_spec(0, include_coords=True)["latitudes"], lat_v4, atol=1e-4)
    np.testing.assert_allclose(idx_dwd_sn.grid_spec(1, include_coords=True)["latitudes"], lat_e4, atol=1e-4)

    # Under prefer_local=False: pnum 30/31 is ulat/ulon (vertex, ref=2) and 20/21 is vlat/vlon (edge, ref=3)
    # Also verify exact (uuid, ref=2) tlat/tlon beats earlier wildcard (uuid=0, ref=0) ulat/ulon
    wmo_sn_bytes = (
        msg_vert4
        + msg_edge4
        + _custom_sn_coord(lat_v4, 30)
        + _custom_sn_coord(lon_v4, 31)
        + _custom_sn_coord(lat_e4, 20)
        + _custom_sn_coord(lon_e4, 21)
    )
    idx_wmo_sn = gribx.GribIndex.from_bytes(
        wmo_sn_bytes,
        prefer_local=False,
        definitions_path=[str(overlay_dir)],
    )
    np.testing.assert_allclose(idx_wmo_sn.grid_spec(0, include_coords=True)["latitudes"], lat_v4, atol=1e-4)
    np.testing.assert_allclose(idx_wmo_sn.grid_spec(1, include_coords=True)["latitudes"], lat_e4, atol=1e-4)

    wmo_exact_over_wild = (
        msg_vert4
        + _custom_sn_coord(np.array([0.0, 0.0, 0.0, 0.0]), 30, uuid_str=zero_uuid, grid_ref=0)
        + _custom_sn_coord(np.array([0.0, 0.0, 0.0, 0.0]), 31, uuid_str=zero_uuid, grid_ref=0)
        + _custom_sn_coord(lat_v4, 32, uuid_str=uuid_a, grid_ref=2)
        + _custom_sn_coord(lon_v4, 33, uuid_str=uuid_a, grid_ref=2)
    )
    idx_sn_exact = gribx.GribIndex.from_bytes(
        wmo_exact_over_wild,
        prefer_local=False,
        definitions_path=[str(overlay_dir)],
    )
    np.testing.assert_allclose(idx_sn_exact.grid_spec(0, include_coords=True)["latitudes"], lat_v4, atol=1e-4)

    # 5. NetCDF companion file disambiguation when netCDF4 is available (including np.int64 attr ref)
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        netCDF4 = None
    if netCDF4 is not None:
        nc_path = tmp_path / "icon_grid_staggered.nc"
        ds_icon.to_netcdf(nc_path)
        pts_nc = gribx.nearest_points(staggered_path, 24.9, 90.1, k=1, index=1, coords=nc_path)
        assert pts_nc[0]["index"] == 4
        assert pts_nc[0]["lat"] == pytest.approx(25.0, abs=1e-6)

        nc_attr_path = tmp_path / "icon_grid_np_int_attr.nc"
        xr.Dataset(
            {
                "clat": ("p", lat_cell, {"numberOfGridInReference": 1}),
                "clon": ("p", lon_cell, {"numberOfGridInReference": 1}),
                "vlat": ("p", lat_v4, {"numberOfGridInReference": 2}),
                "vlon": ("p", lon_v4, {"numberOfGridInReference": 2}),
            }
        ).to_netcdf(nc_attr_path)
        with gribx.open_dataset(msg_vert4, coords=nc_attr_path) as ds_nc_attr:
            np.testing.assert_allclose(ds_nc_attr["latitude"].values, lat_v4)
            np.testing.assert_allclose(ds_nc_attr["longitude"].values, lon_v4)
