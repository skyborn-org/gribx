"""Tests for O(1) 2D projected corner derivation in gribx.writer."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import writer as gribx_writer

sys.dont_write_bytecode = True


def _sample_2d_geo_coords(
    *,
    grid_type: str,
    ny: int,
    nx: int,
    encode_meta: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact 2D geographic (latitude, longitude) arrays via gribx decoder."""
    raw = gribx.encode_grib2(
        np.zeros((ny, nx), dtype=np.float64),
        gridType=grid_type,
        shortName="2t",
        typeOfLevel="heightAboveGround",
        level=2,
        **encode_meta,
    )
    ds = gribx.open_dataset(raw)
    return (
        np.asarray(ds.coords["latitude"].values, dtype=np.float64),
        np.asarray(ds.coords["longitude"].values, dtype=np.float64),
    )


def _check_eccodes_grid(
    path: Path,
    *,
    expected_grid_type: str,
    expected_values: np.ndarray,
    expected_lats: np.ndarray,
    expected_lons: np.ndarray,
    lat_tol: float = 1e-4,
) -> None:
    eccodes = pytest.importorskip("eccodes")
    with open(path, "rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        assert gid is not None
        try:
            assert eccodes.codes_get(gid, "gridType") == expected_grid_type
            ec_vals = np.asarray(eccodes.codes_get_array(gid, "values"), dtype=np.float64).reshape(
                expected_values.shape
            )
            ec_lats = np.asarray(eccodes.codes_get_array(gid, "latitudes"), dtype=np.float64).reshape(
                expected_lats.shape
            )
            ec_lons = np.asarray(eccodes.codes_get_array(gid, "longitudes"), dtype=np.float64).reshape(
                expected_lons.shape
            )
            i_neg = bool(eccodes.codes_get(gid, "iScansNegatively"))
            j_pos = bool(eccodes.codes_get(gid, "jScansPositively"))
            j_consec = bool(eccodes.codes_get(gid, "jPointsAreConsecutive"))
            if expected_grid_type in ("lambert", "mercator", "polar_stereographic"):
                if not j_pos:
                    ec_lats = ec_lats[::-1, :]
                    ec_lons = ec_lons[::-1, :]
                if i_neg:
                    ec_lats = ec_lats[:, ::-1]
                    ec_lons = ec_lons[:, ::-1]
                if j_consec:
                    ec_lats = ec_lats.T
                    ec_lons = ec_lons.T
            np.testing.assert_allclose(ec_vals, expected_values, atol=1e-2)
            np.testing.assert_allclose(ec_lats, expected_lats, atol=lat_tol)
            lon_diff = ((ec_lons - expected_lons + 180.0) % 360.0) - 180.0
            np.testing.assert_allclose(lon_diff, 0.0, atol=lat_tol)

            if expected_grid_type in ("lambert", "mercator", "polar_stereographic"):
                ec_triplets = {
                    (round(float(d["lat"]), 4), round(float(d["lon"]) % 360.0, 4)): float(
                        d["value"]
                    )
                    for d in eccodes.codes_grib_get_data(gid)
                }
                gx_triplets = {
                    (round(float(la), 4), round(float(lo) % 360.0, 4)): float(v)
                    for la, lo, v in zip(
                        expected_lats.ravel(), expected_lons.ravel(), expected_values.ravel()
                    )
                }
                assert set(gx_triplets.keys()) == set(ec_triplets.keys())
                for pt, exp_v in gx_triplets.items():
                    assert abs(ec_triplets[pt] - exp_v) <= 1e-2
        finally:
            eccodes.codes_release(gid)


def test_lambert_derives_first_corner_and_normalizes_negative_lon(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="lambert",
        ny=ny,
        nx=nx,
        encode_meta={
            "Nx": nx,
            "Ny": ny,
            "latitudeOfFirstGridPointInDegrees": 35.0,
            "longitudeOfFirstGridPointInDegrees": 255.0,
            "LaDInDegrees": 40.0,
            "LoVInDegrees": 260.0,
            "Latin1InDegrees": 35.0,
            "Latin2InDegrees": 45.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "jScansPositively": 1,
        },
    )
    # Express 255..255.4 as negative western-hemisphere longitudes (-105..-104.6)
    lons_west = np.where(lons > 180.0, lons - 360.0, lons)
    data = 270.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 0.5

    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons_west)},
        name="2t",
        attrs={
            "GRIB_gridType": "lambert",
            "GRIB_LaDInDegrees": 40.0,
            "GRIB_LoVInDegrees": 260.0,
            "GRIB_Latin1InDegrees": 35.0,
            "GRIB_Latin2InDegrees": 45.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
            "GRIB_jScansPositively": 1,
        },
    )

    out_path = tmp_path / "lambert.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    idx = gribx.GribIndex.open(str(out_path))
    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "lambert"
    assert spec["lat_first"] == pytest.approx(35.0, abs=1e-5)
    assert spec["lon_first"] == pytest.approx(255.0, abs=1e-5)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
    np.testing.assert_allclose(ds_rt.coords["latitude"].values, lats, atol=1e-4)
    lon_diff = ((ds_rt.coords["longitude"].values - lons + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, atol=1e-4)

    _check_eccodes_grid(
        out_path,
        expected_grid_type="lambert",
        expected_values=data,
        expected_lats=lats,
        expected_lons=lons,
    )


def test_mercator_derives_first_and_last_corners(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="mercator",
        ny=ny,
        nx=nx,
        encode_meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "longitudeOfFirstGridPointInDegrees": 250.0,
            "latitudeOfLastGridPointInDegrees": 10.282615,
            "longitudeOfLastGridPointInDegrees": 250.382801,
            "LaDInDegrees": 20.0,
            "orientationOfTheGridInDegrees": 0.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "jScansPositively": 1,
        },
    )
    lons_west = np.where(lons > 180.0, lons - 360.0, lons)
    data = 280.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 0.25

    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons_west)},
        name="2t",
        attrs={
            "GRIB_gridType": "mercator",
            "GRIB_LaDInDegrees": 20.0,
            "GRIB_orientationOfTheGridInDegrees": 0.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
            "GRIB_jScansPositively": 1,
        },
    )

    out_path = tmp_path / "mercator.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    idx = gribx.GribIndex.open(str(out_path))
    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "mercator"
    assert spec["lat_first"] == pytest.approx(float(lats[0, 0]), abs=1e-5)
    assert spec["lon_first"] == pytest.approx(float(lons[0, 0]), abs=1e-5)
    assert spec["lat_last"] == pytest.approx(float(lats[-1, -1]), abs=1e-5)
    assert spec["lon_last"] == pytest.approx(float(lons[-1, -1]), abs=1e-5)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
    np.testing.assert_allclose(ds_rt.coords["latitude"].values, lats, atol=1e-4)
    lon_diff = ((ds_rt.coords["longitude"].values - lons + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, atol=1e-4)

    _check_eccodes_grid(
        out_path,
        expected_grid_type="mercator",
        expected_values=data,
        expected_lats=lats,
        expected_lons=lons,
    )


def test_polar_stereographic_derives_first_corner(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="polar_stereographic",
        ny=ny,
        nx=nx,
        encode_meta={
            "Nx": nx,
            "Ny": ny,
            "latitudeOfFirstGridPointInDegrees": 60.0,
            "longitudeOfFirstGridPointInDegrees": 255.0,
            "LaDInDegrees": 60.0,
            "LoVInDegrees": 260.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "jScansPositively": 1,
        },
    )
    lons_west = np.where(lons > 180.0, lons - 360.0, lons)
    data = 250.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 0.4

    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons_west)},
        name="2t",
        attrs={
            "GRIB_gridType": "polar_stereographic",
            "GRIB_LaDInDegrees": 60.0,
            "GRIB_LoVInDegrees": 260.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
            "GRIB_jScansPositively": 1,
        },
    )

    out_path = tmp_path / "polar_stereographic.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    idx = gribx.GribIndex.open(str(out_path))
    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "polar_stereographic"
    assert spec["lat_first"] == pytest.approx(60.0, abs=1e-5)
    assert spec["lon_first"] == pytest.approx(255.0, abs=1e-5)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
    np.testing.assert_allclose(ds_rt.coords["latitude"].values, lats, atol=1e-4)
    lon_diff = ((ds_rt.coords["longitude"].values - lons + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, atol=1e-4)

    _check_eccodes_grid(
        out_path,
        expected_grid_type="polar_stereographic",
        expected_values=data,
        expected_lats=lats,
        expected_lons=lons,
    )


@pytest.mark.parametrize("j_pos", [1, 0])
def test_rotated_ll_inverse_rotates_corners_round_trip(tmp_path: Path, j_pos: int) -> None:
    ny, nx = 5, 6
    sp_lat = -35.0
    sp_lon = 170.0
    angle = 12.5
    rlat1, rlat2 = (-10.0, 10.0) if j_pos == 1 else (10.0, -10.0)
    rlon1, rlon2 = 350.0, 15.0

    lats, lons = _sample_2d_geo_coords(
        grid_type="rotated_ll",
        ny=ny,
        nx=nx,
        encode_meta={
            "Ni": nx,
            "Nj": ny,
            "latitudeOfFirstGridPointInDegrees": rlat1,
            "longitudeOfFirstGridPointInDegrees": rlon1,
            "latitudeOfLastGridPointInDegrees": rlat2,
            "longitudeOfLastGridPointInDegrees": rlon2,
            "latitudeOfSouthernPoleInDegrees": sp_lat,
            "longitudeOfSouthernPoleInDegrees": sp_lon,
            "angleOfRotationInDegrees": angle,
            "jScansPositively": j_pos,
        },
    )
    data = 285.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 0.3

    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons)},
        name="2t",
        attrs={
            "GRIB_gridType": "rotated_ll",
            "GRIB_latitudeOfSouthernPoleInDegrees": sp_lat,
            "GRIB_longitudeOfSouthernPoleInDegrees": sp_lon,
            "GRIB_angleOfRotationInDegrees": angle,
        },
    )

    out_path = tmp_path / f"rotated_ll_j{j_pos}.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    idx = gribx.GribIndex.open(str(out_path))
    spec = idx.grid_spec(0)
    assert spec["grid_type"] == "rotated_ll"
    assert spec["lat_first"] == pytest.approx(rlat1, abs=1e-4)
    assert spec["lon_first"] == pytest.approx(rlon1, abs=1e-4)
    assert spec["lat_last"] == pytest.approx(rlat2, abs=1e-4)
    assert spec["lon_last"] == pytest.approx(rlon2, abs=1e-4)
    assert spec["scanning"]["j_scans_positively"] == bool(j_pos)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
    np.testing.assert_allclose(ds_rt.coords["latitude"].values, lats, atol=1e-4)
    lon_diff = ((ds_rt.coords["longitude"].values - lons + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, atol=1e-4)

    _check_eccodes_grid(
        out_path,
        expected_grid_type="rotated_ll",
        expected_values=data,
        expected_lats=lats,
        expected_lons=lons,
    )


def test_rotated_ll_without_south_pole_attrs_does_not_copy_geo_corners(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats = np.linspace(40.0, 45.0, ny)[:, None] * np.ones((1, nx))
    lons = np.ones((ny, 1)) * np.linspace(-10.0, 10.0, nx)[None, :]
    da = xr.DataArray(
        np.zeros((ny, nx), dtype=np.float64),
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons)},
        name="2t",
        attrs={"GRIB_gridType": "rotated_ll"},
    )

    meta = {"gridType": "rotated_ll"}
    gribx_writer._populate_spatial_meta(da, ("y", "x"), "yx", meta)
    assert "latitudeOfFirstGridPointInDegrees" not in meta
    assert "longitudeOfFirstGridPointInDegrees" not in meta
    assert "latitudeOfLastGridPointInDegrees" not in meta
    assert "longitudeOfLastGridPointInDegrees" not in meta

    with pytest.raises(ValueError, match="latitudeOfFirstGridPointInDegrees"):
        gribx.to_grib(da, tmp_path / "rotated_missing_pole.grib2", no_warn=True)


@pytest.mark.parametrize("coord_names", [("latitude", "longitude"), ("lat", "lon")])
def test_transposed_xy_coord_dim_order_and_aliases(
    tmp_path: Path, coord_names: tuple[str, str]
) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="lambert",
        ny=ny,
        nx=nx,
        encode_meta={
            "Nx": nx,
            "Ny": ny,
            "latitudeOfFirstGridPointInDegrees": 35.0,
            "longitudeOfFirstGridPointInDegrees": 255.0,
            "LaDInDegrees": 40.0,
            "LoVInDegrees": 260.0,
            "Latin1InDegrees": 35.0,
            "Latin2InDegrees": 45.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
            "jScansPositively": 1,
        },
    )
    data = 265.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx)
    lat_name, lon_name = coord_names

    # Both data and 2D coordinates stored in transposed ("x", "y") order
    da = xr.DataArray(
        data.T,
        dims=("x", "y"),
        coords={
            lat_name: (("x", "y"), lats.T),
            lon_name: (("x", "y"), (lons - 360.0).T),
        },
        name="2t",
        attrs={
            "GRIB_gridType": "lambert",
            "GRIB_LaDInDegrees": 40.0,
            "GRIB_LoVInDegrees": 260.0,
            "GRIB_Latin1InDegrees": 35.0,
            "GRIB_Latin2InDegrees": 45.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
            "GRIB_jScansPositively": 1,
        },
    )

    out_path = tmp_path / f"lambert_xy_{lat_name}.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    idx = gribx.GribIndex.open(str(out_path))
    spec = idx.grid_spec(0)
    assert spec["ni"] == nx
    assert spec["nj"] == ny
    assert spec["lat_first"] == pytest.approx(35.0, abs=1e-5)
    assert spec["lon_first"] == pytest.approx(255.0, abs=1e-5)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
    np.testing.assert_allclose(ds_rt.coords["latitude"].values, lats, atol=1e-4)


def test_explicit_corner_attrs_preserved_not_overwritten(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="lambert",
        ny=ny,
        nx=nx,
        encode_meta={
            "Nx": nx,
            "Ny": ny,
            "latitudeOfFirstGridPointInDegrees": 35.0,
            "longitudeOfFirstGridPointInDegrees": 255.0,
            "LaDInDegrees": 40.0,
            "LoVInDegrees": 260.0,
            "Latin1InDegrees": 35.0,
            "Latin2InDegrees": 45.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
        },
    )
    data = np.ones((ny, nx), dtype=np.float64) * 275.0
    explicit_lat1 = 36.25
    explicit_lon1 = 256.75

    # Give mismatched 2D coords to verify explicit GRIB_* attrs take precedence
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={
            "latitude": (("y", "x"), lats + 5.0),
            "longitude": (("y", "x"), lons - 360.0 - 5.0),
        },
        name="2t",
        attrs={
            "GRIB_gridType": "lambert",
            "GRIB_latitudeOfFirstGridPointInDegrees": explicit_lat1,
            "GRIB_longitudeOfFirstGridPointInDegrees": explicit_lon1,
            "GRIB_LaDInDegrees": 40.0,
            "GRIB_LoVInDegrees": 260.0,
            "GRIB_Latin1InDegrees": 35.0,
            "GRIB_Latin2InDegrees": 45.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
        },
    )

    out_path = tmp_path / "explicit_preserved.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    spec = gribx.GribIndex.open(str(out_path)).grid_spec(0)
    assert spec["lat_first"] == pytest.approx(explicit_lat1, abs=1e-6)
    assert spec["lon_first"] == pytest.approx(explicit_lon1, abs=1e-6)


def test_o1_corner_extraction_avoids_full_array_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dask = pytest.importorskip("dask")
    dask_array = pytest.importorskip("dask.array")
    computed_blocks: list[tuple[int, int]] = []
    compute_calls = 0
    orig_compute = dask.compute

    def counting_compute(*args, **kwargs):
        nonlocal compute_calls
        compute_calls += 1
        return orig_compute(*args, **kwargs)

    monkeypatch.setattr(dask, "compute", counting_compute)

    def make_block(block_id: tuple[int, int] | None = None, base: float = 0.0) -> np.ndarray:
        assert block_id is not None
        computed_blocks.append(block_id)
        if block_id not in ((0, 0), (2, 2)):
            raise AssertionError(f"interior block {block_id} should never be materialized")
        return np.full((4, 4), base + block_id[0] * 10.0 + block_id[1], dtype=np.float64)

    lat_dk = dask_array.map_blocks(
        lambda block_info=None: make_block(block_info[None]["chunk-location"], base=30.0),
        chunks=((4, 4, 4), (4, 4, 4)),
        dtype=np.float64,
    )
    lon_dk = dask_array.map_blocks(
        lambda block_info=None: make_block(block_info[None]["chunk-location"], base=-120.0),
        chunks=((4, 4, 4), (4, 4, 4)),
        dtype=np.float64,
    )

    da = xr.DataArray(
        np.zeros((12, 12), dtype=np.float64),
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lat_dk), "longitude": (("y", "x"), lon_dk)},
        name="2t",
        attrs={"GRIB_gridType": "mercator"},
    )

    meta = {"gridType": "mercator"}
    gribx_writer._populate_spatial_meta(da, ("y", "x"), "yx", meta)

    assert meta["latitudeOfFirstGridPointInDegrees"] == pytest.approx(30.0)
    assert meta["longitudeOfFirstGridPointInDegrees"] == pytest.approx(240.0)
    assert meta["latitudeOfLastGridPointInDegrees"] == pytest.approx(52.0)
    assert meta["longitudeOfLastGridPointInDegrees"] == pytest.approx(262.0)
    assert set(computed_blocks) == {(0, 0), (2, 2)}
    assert compute_calls == 1

    # First-corner-only grid (lambert) must skip (-1, -1) entirely in a single compute call
    computed_blocks.clear()
    compute_calls = 0
    meta_lam = {"gridType": "lambert"}
    gribx_writer._populate_spatial_meta(da, ("y", "x"), "yx", meta_lam)

    assert meta_lam["latitudeOfFirstGridPointInDegrees"] == pytest.approx(30.0)
    assert meta_lam["longitudeOfFirstGridPointInDegrees"] == pytest.approx(240.0)
    assert "latitudeOfLastGridPointInDegrees" not in meta_lam
    assert set(computed_blocks) == {(0, 0)}
    assert compute_calls == 1


def test_lambert_ignores_nan_at_unused_last_corner() -> None:
    da = xr.DataArray(
        np.zeros((2, 2), dtype=np.float64),
        dims=("y", "x"),
        coords={
            "latitude": (("y", "x"), np.array([[35.0, 35.5], [36.0, np.nan]])),
            "longitude": (("y", "x"), np.array([[-105.0, -104.5], [-105.0, np.nan]])),
        },
        name="2t",
    )
    meta = {"gridType": "lambert"}
    gribx_writer._populate_spatial_meta(da, ("y", "x"), "yx", meta)
    assert meta["latitudeOfFirstGridPointInDegrees"] == pytest.approx(35.0)
    assert meta["longitudeOfFirstGridPointInDegrees"] == pytest.approx(255.0)
    assert "latitudeOfLastGridPointInDegrees" not in meta
    assert "longitudeOfLastGridPointInDegrees" not in meta


@pytest.mark.parametrize(
    ("raw_lon", "expected_lon"),
    [
        (-0.0, 0.0),
        (0.0, 0.0),
        (360.0, 0.0),
        (-1e-16, 0.0),
        (-180.0, 180.0),
        (-105.0, 255.0),
        (725.25, 5.25),
    ],
)
def test_lon_normalization_and_nonfinite_guard(raw_lon: float, expected_lon: float) -> None:
    norm = gribx_writer._normalize_grib2_lon(raw_lon)
    assert norm == pytest.approx(expected_lon)
    assert not math.copysign(1.0, norm) < 0.0 or norm != 0.0
    assert 0.0 <= norm < 360.0

    # Non-finite coordinates must skip silently without setting corner keys
    da_nan = xr.DataArray(
        np.zeros((2, 2), dtype=np.float64),
        dims=("y", "x"),
        coords={
            "latitude": (("y", "x"), np.array([[np.nan, 35.0], [36.0, 36.0]])),
            "longitude": (("y", "x"), np.array([[-105.0, -104.0], [-105.0, -104.0]])),
        },
        name="2t",
    )
    meta = {"gridType": "lambert"}
    gribx_writer._populate_spatial_meta(da_nan, ("y", "x"), "yx", meta)
    assert "latitudeOfFirstGridPointInDegrees" not in meta
    assert "longitudeOfFirstGridPointInDegrees" not in meta


@pytest.mark.parametrize(
    "grid_type",
    [
        "lambert_azimuthal_equal_area",
        "laea",
        "albers",
        "transverse_mercator",
        "equatorial_azimuthal_equidistant",
        "lambert_lam",
        "mercator_lam",
        "polar_stereographic_lam",
    ],
)
def test_additional_projected_grid_types_derive_corners(grid_type: str) -> None:
    lats = np.array([[40.0, 40.5], [41.0, 41.5]], dtype=np.float64)
    lons = np.array([[-10.0, -9.0], [-10.0, -9.0]], dtype=np.float64)
    da = xr.DataArray(
        np.zeros((2, 2), dtype=np.float64),
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons)},
        name="2t",
    )
    meta = {"gridType": grid_type}
    gribx_writer._populate_spatial_meta(da, ("y", "x"), "yx", meta)
    assert meta["latitudeOfFirstGridPointInDegrees"] == pytest.approx(40.0)
    assert meta["longitudeOfFirstGridPointInDegrees"] == pytest.approx(350.0)
    if grid_type in ("mercator", "mercator_lam"):
        assert meta["latitudeOfLastGridPointInDegrees"] == pytest.approx(41.5)
        assert meta["longitudeOfLastGridPointInDegrees"] == pytest.approx(351.0)
    else:
        assert "latitudeOfLastGridPointInDegrees" not in meta


def test_laea_round_trip_via_to_grib(tmp_path: Path) -> None:
    ny, nx = 4, 5
    lats, lons = _sample_2d_geo_coords(
        grid_type="lambert_azimuthal_equal_area",
        ny=ny,
        nx=nx,
        encode_meta={
            "Nx": nx,
            "Ny": ny,
            "latitudeOfFirstGridPointInDegrees": 45.0,
            "longitudeOfFirstGridPointInDegrees": 350.0,
            "standardParallelInDegrees": 52.0,
            "centralLongitudeInDegrees": 10.0,
            "DxInMetres": 10_000.0,
            "DyInMetres": 10_000.0,
        },
    )
    lons_signed = np.where(lons > 180.0, lons - 360.0, lons)
    data = 278.0 + np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) * 0.5
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={"latitude": (("y", "x"), lats), "longitude": (("y", "x"), lons_signed)},
        name="2t",
        attrs={
            "GRIB_gridType": "lambert_azimuthal_equal_area",
            "GRIB_standardParallelInDegrees": 52.0,
            "GRIB_centralLongitudeInDegrees": 10.0,
            "GRIB_DxInMetres": 10_000.0,
            "GRIB_DyInMetres": 10_000.0,
        },
    )

    out_path = tmp_path / "laea.grib2"
    gribx.to_grib(da, out_path, no_warn=True)

    spec = gribx.GribIndex.open(str(out_path)).grid_spec(0)
    assert spec["grid_type"] == "lambert_azimuthal_equal_area"
    assert spec["lat_first"] == pytest.approx(45.0, abs=1e-4)
    assert spec["lon_first"] == pytest.approx(350.0, abs=1e-4)

    ds_rt = gribx.open_dataset(out_path)
    np.testing.assert_allclose(ds_rt["t2m"].values, data, atol=1e-2)
