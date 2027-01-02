"""Tests for optional CF-1.8 grid_mapping / CRS coordinate injection."""

from __future__ import annotations

import ast
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

sys.dont_write_bytecode = True


def _base_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    meta.update(overrides)
    return meta


def _grid_specs_for_all_projections() -> list[tuple[str, str, tuple[int, ...], dict[str, Any]]]:
    """Return ``(label, expected_grid_mapping_name, shape, meta)`` for all 10 projection groups."""
    pl_rgg = [18, 22, 22, 18]
    return [
        (
            "regular_ll",
            "latitude_longitude",
            (3, 4),
            _base_meta(
                gridType="regular_ll",
                Ni=4,
                Nj=3,
                latitudeOfFirstGridPointInDegrees=20.0,
                latitudeOfLastGridPointInDegrees=0.0,
                longitudeOfFirstGridPointInDegrees=0.0,
                longitudeOfLastGridPointInDegrees=30.0,
                iDirectionIncrementInDegrees=10.0,
                jDirectionIncrementInDegrees=10.0,
            ),
        ),
        (
            "regular_gg",
            "latitude_longitude",
            (4, 4),
            _base_meta(
                gridType="regular_gg",
                Ni=4,
                Nj=4,
                N=2,
                latitudeOfFirstGridPointInDegrees=59.444,
                latitudeOfLastGridPointInDegrees=-59.444,
                longitudeOfFirstGridPointInDegrees=0.0,
                longitudeOfLastGridPointInDegrees=270.0,
                iDirectionIncrementInDegrees=90.0,
            ),
        ),
        (
            "reduced_gg",
            "latitude_longitude",
            (sum(pl_rgg),),
            _base_meta(
                gridType="reduced_gg",
                N=2,
                pl=pl_rgg,
                latitudeOfFirstGridPointInDegrees=59.444,
                latitudeOfLastGridPointInDegrees=-59.444,
                longitudeOfFirstGridPointInDegrees=0.0,
                longitudeOfLastGridPointInDegrees=340.0,
            ),
        ),
        (
            "rotated_ll",
            "rotated_latitude_longitude",
            (3, 4),
            _base_meta(
                gridType="rotated_ll",
                Ni=4,
                Nj=3,
                latitudeOfFirstGridPointInDegrees=10.0,
                latitudeOfLastGridPointInDegrees=-10.0,
                longitudeOfFirstGridPointInDegrees=-15.0,
                longitudeOfLastGridPointInDegrees=15.0,
                iDirectionIncrementInDegrees=10.0,
                jDirectionIncrementInDegrees=10.0,
                latitudeOfSouthernPoleInDegrees=-39.25,
                longitudeOfSouthernPoleInDegrees=18.0,
                angleOfRotationInDegrees=0.0,
            ),
        ),
        (
            "rotated_gg",
            "rotated_latitude_longitude",
            (4, 4),
            _base_meta(
                gridType="rotated_gg",
                Ni=4,
                Nj=4,
                N=2,
                latitudeOfFirstGridPointInDegrees=59.444,
                latitudeOfLastGridPointInDegrees=-59.444,
                longitudeOfFirstGridPointInDegrees=0.0,
                longitudeOfLastGridPointInDegrees=270.0,
                iDirectionIncrementInDegrees=90.0,
                latitudeOfSouthernPoleInDegrees=-30.0,
                longitudeOfSouthernPoleInDegrees=10.0,
                angleOfRotationInDegrees=0.0,
            ),
        ),
        (
            "lambert_2sp",
            "lambert_conformal_conic",
            (3, 4),
            _base_meta(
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
            ),
        ),
        (
            "lambert_1sp",
            "lambert_conformal_conic",
            (3, 4),
            _base_meta(
                gridType="lambert",
                Nx=4,
                Ny=3,
                latitudeOfFirstGridPointInDegrees=35.0,
                longitudeOfFirstGridPointInDegrees=260.0,
                LaDInDegrees=38.5,
                LoVInDegrees=262.5,
                Latin1InDegrees=38.5,
                Latin2InDegrees=38.5,
                DxInMetres=3000.0,
                DyInMetres=3000.0,
            ),
        ),
        (
            "polar_stereographic_north",
            "polar_stereographic",
            (3, 4),
            _base_meta(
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
            ),
        ),
        (
            "polar_stereographic_south",
            "polar_stereographic",
            (3, 4),
            _base_meta(
                gridType="polar_stereographic",
                Nx=4,
                Ny=3,
                latitudeOfFirstGridPointInDegrees=-55.0,
                longitudeOfFirstGridPointInDegrees=10.0,
                LaDInDegrees=-60.0,
                LoVInDegrees=0.0,
                DxInMetres=25000.0,
                DyInMetres=25000.0,
                projectionCentreFlag=128,
            ),
        ),
        (
            "mercator",
            "mercator",
            (3, 4),
            _base_meta(
                gridType="mercator",
                Ni=4,
                Nj=3,
                latitudeOfFirstGridPointInDegrees=10.0,
                longitudeOfFirstGridPointInDegrees=0.0,
                latitudeOfLastGridPointInDegrees=30.0,
                longitudeOfLastGridPointInDegrees=30.0,
                LaDInDegrees=20.0,
                DxInMetres=50000.0,
                DyInMetres=50000.0,
            ),
        ),
        (
            "lambert_azimuthal_equal_area",
            "lambert_azimuthal_equal_area",
            (3, 4),
            _base_meta(
                gridType="lambert_azimuthal_equal_area",
                Nx=4,
                Ny=3,
                latitudeOfFirstGridPointInDegrees=45.0,
                longitudeOfFirstGridPointInDegrees=5.0,
                standardParallelInDegrees=52.0,
                centralLongitudeInDegrees=10.0,
                DxInMetres=25000.0,
                DyInMetres=25000.0,
            ),
        ),
        (
            "albers",
            "albers_conical_equal_area",
            (3, 4),
            _base_meta(
                gridType="albers",
                Nx=4,
                Ny=3,
                latitudeOfFirstGridPointInDegrees=30.0,
                longitudeOfFirstGridPointInDegrees=250.0,
                LaDInDegrees=35.0,
                LoVInDegrees=265.0,
                Latin1InDegrees=29.5,
                Latin2InDegrees=45.5,
                DxInMetres=30000.0,
                DyInMetres=30000.0,
            ),
        ),
        (
            "transverse_mercator",
            "transverse_mercator",
            (3, 4),
            _base_meta(
                gridType="transverse_mercator",
                Ni=4,
                Nj=3,
                latitudeOfReferencePointInDegrees=0.0,
                longitudeOfReferencePointInDegrees=9.0,
                scaleFactorAtReferencePoint=0.9996,
                XRInMetres=500000.0,
                YRInMetres=0.0,
                DiInMetres=10000.0,
                DjInMetres=10000.0,
                X1InMetres=480000.0,
                Y1InMetres=5200000.0,
                X2InMetres=510000.0,
                Y2InMetres=5220000.0,
            ),
        ),
        (
            "space_view_geostationary",
            "geostationary",
            (4, 4),
            _base_meta(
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
            ),
        ),
        (
            "space_view_tilted_vertical_perspective",
            "vertical_perspective",
            (4, 4),
            _base_meta(
                gridType="space_view",
                Nx=4,
                Ny=4,
                LapInDegrees=15.0,
                LopInDegrees=0.0,
                dx=3600,
                dy=3600,
                XpInGridLengths=1.5,
                YpInGridLengths=1.5,
                NrInRadiusOfEarth=6.610839,
            ),
        ),
        (
            "healpix",
            "healpix",
            (12 * 2 * 2,),
            _base_meta(
                gridType="healpix",
                Nside=2,
                orderingConvention="ring",
                longitudeOfFirstGridPointInDegrees=45.0,
            ),
        ),
    ]


def test_zero_heavy_gis_runtime_imports_in_src() -> None:
    """Verify no module in src/gribx/ imports pyproj, cartopy, or osgeo."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "gribx"
    forbidden = {"pyproj", "cartopy", "osgeo"}
    for py_file in sorted(src_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (
                        f"{py_file.name} must not import {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, (
                    f"{py_file.name} must not import from {node.module}"
                )


def test_default_false_signatures_and_zero_overhead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Default cf_grid_mapping=False executes zero grid_spec calls and preserves cfgrib parity."""
    import gribx
    from gribx.mfdataset import open_mfdataset
    from gribx.xarray_plugin import GribxBackendEntrypoint, GribxDataStore, open_dataset, open_datasets

    for fn in (
        GribxDataStore.__init__,
        GribxBackendEntrypoint.open_dataset,
        open_dataset,
        open_datasets,
        open_mfdataset,
    ):
        sig = inspect.signature(fn)
        assert "cf_grid_mapping" in sig.parameters
        assert sig.parameters["cf_grid_mapping"].default is False

    assert "cf_grid_mapping" in GribxBackendEntrypoint.open_dataset_parameters

    vals = np.linspace(270.0, 290.0, 12, dtype=np.float64).reshape(3, 4)
    raw = gribx.encode_grib2_message(
        vals.ravel(),
        _base_meta(
            gridType="regular_ll",
            Ni=4,
            Nj=3,
            latitudeOfFirstGridPointInDegrees=20.0,
            latitudeOfLastGridPointInDegrees=0.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=30.0,
            iDirectionIncrementInDegrees=10.0,
            jDirectionIncrementInDegrees=10.0,
        ),
    )
    fpath = tmp_path / "default_false.grib2"
    fpath.write_bytes(raw)

    sys.modules.pop("gribx.cf_crs", None)

    def _forbid_grid_spec(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("grid_spec() must not be called when cf_grid_mapping=False")

    monkeypatch.setattr(gribx._gribx_rs.GribIndex, "grid_spec", _forbid_grid_spec)

    with gribx.open_dataset(fpath) as ds:
        assert "crs" not in ds
        assert "grid_mapping" not in ds["t"].attrs
        assert "gribx.cf_crs" not in sys.modules

    ds_list = gribx.open_datasets(fpath)
    try:
        assert len(ds_list) == 1
        assert "crs" not in ds_list[0]
        assert "grid_mapping" not in ds_list[0]["t"].attrs
    finally:
        for ds_item in ds_list:
            ds_item.close()

    with gribx.open_mfdataset([fpath]) as ds_mf:
        assert "crs" not in ds_mf
        assert "grid_mapping" not in ds_mf["t"].attrs
    assert "gribx.cf_crs" not in sys.modules


def test_all_ten_projections_cf_attrs_and_wkt2(tmp_path: Path) -> None:
    """All 10 GRIB grid families emit valid CF-1.8 crs coords and WKT2 strings."""
    pyproj = pytest.importorskip("pyproj")
    import gribx

    for label, expected_name, shape, meta in _grid_specs_for_all_projections():
        n_pts = int(np.prod(shape))
        vals = np.linspace(260.0, 295.0, n_pts, dtype=np.float64)
        raw = gribx.encode_grib2_message(vals, meta)
        fpath = tmp_path / f"{label}.grib2"
        fpath.write_bytes(raw)

        with gribx.open_dataset(fpath, cf_grid_mapping=True) as ds:
            assert "crs" in ds.coords, f"{label}: crs missing from ds.coords"
            assert "crs" not in ds.data_vars, f"{label}: crs must be a coordinate, not a data_var"
            crs_da = ds.coords["crs"]
            assert crs_da.dtype == np.int32
            assert crs_da.shape == ()
            assert int(crs_da.values) == 0
            assert ds["t"].attrs.get("grid_mapping") == "crs"
            assert crs_da.attrs["grid_mapping_name"] == expected_name
            assert isinstance(crs_da.attrs.get("crs_wkt"), str) and crs_da.attrs["crs_wkt"]
            assert crs_da.attrs["spatial_ref"] == crs_da.attrs["crs_wkt"]

            # WKT2 must parse cleanly in PROJ/pyproj for every single grid including healpix
            wkt_crs = pyproj.CRS.from_wkt(crs_da.attrs["crs_wkt"])
            assert wkt_crs is not None

            if expected_name == "healpix":
                assert crs_da.attrs["healpix_nside"] == 2
                assert crs_da.attrs["refinement_level"] == 1
                assert crs_da.attrs["indexing_scheme"] == "ring"
                assert wkt_crs.coordinate_operation is not None
                assert "healpix" in wkt_crs.coordinate_operation.method_name.lower()
            else:
                cf_crs = pyproj.CRS.from_cf(dict(crs_da.attrs))
                assert cf_crs == wkt_crs, f"{label}: from_cf and from_wkt mismatch"
                if expected_name == "polar_stereographic":
                    expected_lat0 = -90.0 if "south" in label else 90.0
                    assert crs_da.attrs["latitude_of_projection_origin"] == expected_lat0
                    assert crs_da.attrs["standard_parallel"] == (-60.0 if "south" in label else 60.0)
                    assert crs_da.attrs["straight_vertical_longitude_from_pole"] == meta["LoVInDegrees"]
                elif expected_name == "rotated_latitude_longitude":
                    assert (
                        crs_da.attrs["grid_north_pole_latitude"] == -meta["latitudeOfSouthernPoleInDegrees"]
                    )
                    assert "grid_north_pole_longitude" in crs_da.attrs
                    assert crs_da.attrs["north_pole_grid_longitude"] == 0.0
                elif expected_name == "transverse_mercator":
                    assert crs_da.attrs["scale_factor_at_central_meridian"] == pytest.approx(0.9996, rel=1e-6)
                    assert crs_da.attrs["false_easting"] == pytest.approx(500000.0)
                    assert crs_da.attrs["false_northing"] == pytest.approx(0.0)
                elif expected_name == "geostationary":
                    assert crs_da.attrs["latitude_of_projection_origin"] == 0.0
                    assert crs_da.attrs["longitude_of_projection_origin"] == meta["LopInDegrees"]
                    assert crs_da.attrs["sweep_angle_axis"] == "y"
                    assert crs_da.attrs["false_easting"] == 0.0
                    assert crs_da.attrs["false_northing"] == 0.0
                    assert "Geostationary Satellite (Sweep Y)" in wkt_crs.coordinate_operation.method_name


def test_oblate_earth_and_grib1_south_polar_stereographic(tmp_path: Path) -> None:
    """Verify oblate semi-axes and GRIB1 South Polar Stereographic hemisphere sign handling."""
    pyproj = pytest.importorskip("pyproj")
    import gribx

    # Oblate WGS84-like Lambert Conformal Conic (shapeOfTheEarth=4)
    vals = np.linspace(260.0, 290.0, 12, dtype=np.float64)
    raw_oblate = gribx.encode_grib2_message(
        vals,
        _base_meta(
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
            shapeOfTheEarth=4,
        ),
    )
    with gribx.open_dataset(raw_oblate, cf_grid_mapping=True) as ds_ob:
        attrs = ds_ob.coords["crs"].attrs
        assert "earth_radius" not in attrs
        assert attrs["semi_major_axis"] == pytest.approx(6378137.0)
        assert attrs["semi_minor_axis"] == pytest.approx(6356752.314)
        cf_crs = pyproj.CRS.from_cf(dict(attrs))
        wkt_crs = pyproj.CRS.from_wkt(attrs["crs_wkt"])
        assert cf_crs == wkt_crs

    # Synthetic South Polar Stereographic grid_spec matching GRIB1 drt=5 (lad=+60 with south_pole_on_plane=True)
    from gribx.cf_crs import cf_crs_from_grid_spec

    ps_attrs = cf_crs_from_grid_spec(
        {
            "grid_type": "polar_stereographic",
            "south_pole_on_plane": True,
            "lad": 60.0,
            "lov": 15.0,
            "earth": {"is_oblate": False, "radius_m": 6367470.0, "major_axis_m": None, "minor_axis_m": None},
        }
    )
    assert ps_attrs is not None
    assert ps_attrs["latitude_of_projection_origin"] == -90.0
    assert ps_attrs["standard_parallel"] == -60.0
    assert pyproj.CRS.from_cf(ps_attrs) == pyproj.CRS.from_wkt(ps_attrs["crs_wkt"])


def test_o1_grid_spec_calls_per_unique_md5_and_cache_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """grid_spec() is called O(1) per unique md5GridSection regardless of message/variable count."""
    import gribx
    from gribx import cf_crs
    from gribx.cf_crs import _CF_CRS_CACHE, cf_crs_from_grid_spec

    msgs: list[bytes] = []
    vals = np.linspace(260.0, 290.0, 12, dtype=np.float64)
    for hour in (0, 6, 12, 18):
        for level in (500, 850):
            for sname in ("t", "u", "v"):
                msgs.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            "gridType": "lambert",
                            "Nx": 4,
                            "Ny": 3,
                            "latitudeOfFirstGridPointInDegrees": 30.0,
                            "longitudeOfFirstGridPointInDegrees": 250.0,
                            "LaDInDegrees": 38.5,
                            "LoVInDegrees": 262.5,
                            "Latin1InDegrees": 30.0,
                            "Latin2InDegrees": 60.0,
                            "DxInMetres": 25000.0,
                            "DyInMetres": 25000.0,
                            "shortName": sname,
                            "typeOfLevel": "isobaricInhPa",
                            "level": level,
                            "dataDate": 20240601,
                            "dataTime": hour * 100,
                            "step": 0,
                        },
                    )
                )
    fpath = tmp_path / "multi_var_24msgs.grib2"
    fpath.write_bytes(b"".join(msgs))

    grid_spec_calls = 0
    build_calls = 0
    orig_grid_spec = gribx._gribx_rs.GribIndex.grid_spec
    orig_build = cf_crs._build_cf_attrs_and_wkt

    def _counting_grid_spec(self: Any, index: int = 0) -> dict[str, Any]:
        nonlocal grid_spec_calls
        grid_spec_calls += 1
        return orig_grid_spec(self, index)

    def _counting_build(*args: Any, **kwargs: Any) -> dict[str, Any] | None:
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    _CF_CRS_CACHE.clear()
    monkeypatch.setattr(gribx._gribx_rs.GribIndex, "grid_spec", _counting_grid_spec)
    monkeypatch.setattr(cf_crs, "_build_cf_attrs_and_wkt", _counting_build)

    # Single variable across 8 messages -> exactly 1 grid_spec call, 1 build call
    with gribx.open_dataset(fpath, filter_by_keys={"shortName": "t"}, cf_grid_mapping=True) as ds_single:
        assert grid_spec_calls == 1
        assert build_calls == 1
        assert "crs" in ds_single.coords

    # Multi-variable (3 vars, 24 messages) -> O(1) per var, still 0 additional WKT2 builds due to md5 cache
    grid_spec_calls = 0
    with gribx.open_dataset(fpath, cf_grid_mapping=True) as ds:
        assert grid_spec_calls <= len(ds.data_vars)
        assert grid_spec_calls < 24
        assert build_calls == 1
        assert "crs" in ds.coords
        for vname in ("t", "u", "v"):
            assert ds[vname].attrs["grid_mapping"] == "crs"

    # Cached cf_crs_from_grid_spec lookup must be sub-50us
    spec = gribx.GribIndex.open(str(fpath)).grid_spec(0)
    cf_crs_from_grid_spec(spec)
    t0 = time.perf_counter()
    for _ in range(1000):
        cf_crs_from_grid_spec(spec)
    per_call_ms = (time.perf_counter() - t0) * 1000.0 / 1000.0
    assert per_call_ms < 0.05, f"cached cf_crs_from_grid_spec took {per_call_ms:.4f} ms"


def test_multiple_distinct_grids_named_crs_and_crs_1() -> None:
    """Datasets containing distinct spatial grids emit crs, crs_1, ... cleanly."""
    from gribx.cf_crs import resolve_dataset_crs_mapping

    class _FakeIndex:
        def __init__(self, specs: dict[int, dict[str, Any]]) -> None:
            self._specs = specs

        def grid_spec(self, idx: int) -> dict[str, Any]:
            return self._specs[idx]

    class _FakeArray:
        def __init__(self, idx: _FakeIndex, msg_idx: int, md5: str) -> None:
            self.index = idx
            self.field_id_index = {(0,): [msg_idx]}
            self.metas = [{"md5GridSection": md5}, {"md5GridSection": md5}]

    class _FakeVar:
        def __init__(self, data: Any) -> None:
            self.data = data

    class _FakeDs:
        def __init__(self, variables: dict[str, Any]) -> None:
            self.variables = variables

    earth = {"is_oblate": False, "radius_m": 6371229.0, "major_axis_m": None, "minor_axis_m": None}
    fake_idx = _FakeIndex(
        {
            0: {"grid_type": "regular_ll", "md5_grid_section": "md5_a", "earth": earth},
            1: {
                "grid_type": "mercator",
                "md5_grid_section": "md5_b",
                "lad": 20.0,
                "earth": earth,
            },
        }
    )
    fake_ds = _FakeDs(
        {
            "t": _FakeVar(_FakeArray(fake_idx, 0, "md5_a")),
            "u": _FakeVar(_FakeArray(fake_idx, 1, "md5_b")),
            "v": _FakeVar(_FakeArray(fake_idx, 0, "md5_a")),
        }
    )
    var_map, crs_vars = resolve_dataset_crs_mapping(fake_ds)
    assert var_map == {"t": "crs", "u": "crs_1", "v": "crs"}
    assert list(crs_vars.keys()) == ["crs", "crs_1"]
    assert crs_vars["crs"]["grid_mapping_name"] == "latitude_longitude"
    assert crs_vars["crs_1"]["grid_mapping_name"] == "mercator"


def test_open_datasets_open_mfdataset_and_xr_engine_forwarding(tmp_path: Path) -> None:
    """Verify cf_grid_mapping=True works via xr.open_dataset, open_datasets, and open_mfdataset."""
    import gribx

    vals = np.linspace(260.0, 290.0, 12, dtype=np.float64)
    files: list[Path] = []
    for hour in (0, 6):
        msgs = [
            gribx.encode_grib2_message(
                vals + hour,
                _base_meta(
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
                    shortName=sname,
                    dataTime=hour * 100,
                ),
            )
            for sname in ("t", "u")
        ]
        p = tmp_path / f"lcc_{hour:02d}.grib2"
        p.write_bytes(b"".join(msgs))
        files.append(p)

    # 1. xr.open_dataset with GribxBackendEntrypoint + cf_grid_mapping kwarg
    with xr.open_dataset(files[0], engine=gribx.GribxBackendEntrypoint, cf_grid_mapping=True) as ds_xr:
        assert "crs" in ds_xr.coords
        assert ds_xr["t"].attrs["grid_mapping"] == "crs"
        assert ds_xr["u"].attrs["grid_mapping"] == "crs"

    # 2. gribx.open_dataset with backend_kwargs={"cf_grid_mapping": True}
    with gribx.open_dataset(files[0], backend_kwargs={"cf_grid_mapping": True}) as ds_bk:
        assert "crs" in ds_bk.coords
        assert ds_bk["t"].attrs["grid_mapping"] == "crs"

    # 3. gribx.open_datasets(..., cf_grid_mapping=True)
    ds_list = gribx.open_datasets(files[0], cf_grid_mapping=True)
    try:
        assert len(ds_list) == 1
        assert "crs" in ds_list[0].coords
        assert ds_list[0]["t"].attrs["grid_mapping"] == "crs"
        assert ds_list[0]["u"].attrs["grid_mapping"] == "crs"
    finally:
        for ds_item in ds_list:
            ds_item.close()

    # 4. gribx.open_mfdataset(..., cf_grid_mapping=True) across multiple files
    with gribx.open_mfdataset(files, cf_grid_mapping=True) as ds_mf:
        assert "crs" in ds_mf.coords
        assert ds_mf.coords["crs"].shape == ()
        assert ds_mf["t"].attrs["grid_mapping"] == "crs"
        assert ds_mf["u"].attrs["grid_mapping"] == "crs"
        assert ds_mf["t"].shape == (2, 3, 4)


def test_rotated_ll_nonzero_rotation_and_healpix_lon_first_pyproj_parity() -> None:
    """Verify CF CRS matches grid_coordinates/pyproj for non-zero rotation, HEALPix lon_first, and stretched_gg."""
    pyproj = pytest.importorskip("pyproj")
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    # 1. rotated_ll with angle_of_rotation != 0
    vals = np.arange(9, dtype=np.float64)
    raw_rot = gribx.encode_grib2_message(
        vals,
        _base_meta(
            gridType="rotated_ll",
            Ni=3,
            Nj=3,
            latitudeOfFirstGridPointInDegrees=10.0,
            latitudeOfLastGridPointInDegrees=-10.0,
            longitudeOfFirstGridPointInDegrees=-10.0,
            longitudeOfLastGridPointInDegrees=10.0,
            iDirectionIncrementInDegrees=10.0,
            jDirectionIncrementInDegrees=10.0,
            latitudeOfSouthernPoleInDegrees=-35.0,
            longitudeOfSouthernPoleInDegrees=15.0,
            angleOfRotationInDegrees=25.0,
        ),
    )
    idx_rot = gribx.GribIndex.from_bytes(raw_rot)
    spec_rot = idx_rot.grid_spec(0)
    coords_rot = idx_rot.grid_coordinates(0)
    crs_rot = cf_crs_from_grid_spec(spec_rot)
    assert crs_rot is not None
    assert crs_rot["north_pole_grid_longitude"] == 0.0
    tf_rot = pyproj.Transformer.from_crs(
        pyproj.CRS.from_wkt(crs_rot["crs_wkt"]),
        pyproj.CRS.from_proj4("+proj=longlat +R=6371229 +no_defs"),
        always_xy=True,
    )
    rlon_2d, rlat_2d = np.meshgrid([-10.0, 0.0, 10.0], [10.0, 0.0, -10.0])
    lon_crs, lat_crs = tf_rot.transform(rlon_2d, rlat_2d)
    np.testing.assert_allclose(lat_crs, coords_rot["latitudes"], atol=1e-5)
    dlon = ((lon_crs - coords_rot["longitudes"] + 540.0) % 360.0) - 180.0
    np.testing.assert_allclose(dlon, 0.0, atol=1e-5)

    # 2. HEALPix with lon_first = 90.0 -> grid_spec preserves lon_first and WKT2 emits lon_0 = 45.0
    raw_hp = gribx.encode_grib2_message(
        np.arange(12 * 4, dtype=np.float64),
        _base_meta(
            gridType="healpix",
            Nside=2,
            orderingConvention="ring",
            longitudeOfFirstGridPointInDegrees=90.0,
        ),
    )
    idx_hp = gribx.GribIndex.from_bytes(raw_hp)
    spec_hp = idx_hp.grid_spec(0)
    assert spec_hp["lon_first"] == pytest.approx(90.0)
    crs_hp = cf_crs_from_grid_spec(spec_hp)
    assert crs_hp is not None
    assert 'PARAMETER["lon_0",45,' in crs_hp["crs_wkt"]

    # 3. stretched_gg & reduced_stretched_gg emit geographic CF CRS
    for gt in ("stretched_gg", "reduced_stretched_gg"):
        crs_sg = cf_crs_from_grid_spec({"grid_type": gt, "earth_radius_m": 6371229.0})
        assert crs_sg is not None
        assert crs_sg["grid_mapping_name"] == "latitude_longitude"


def _build_ncep_32769_grib2(
    *,
    ni: int,
    nj: int,
    lat1: float,
    lon1: float,
    centre_lat: float,
    centre_lon: float,
    di: float | None,
    dj: float | None,
    scan: int,
    num_points: int,
    last_lat: float | None = None,
    last_lon: float | None = None,
    values: list[int] | None = None,
) -> bytes:
    import struct

    def _signed32(val: int) -> int:
        return (1 << 31) | abs(val) if val < 0 else val

    s1_body = struct.pack(">BHHBBBHBBBBBBB", 1, 7, 0, 38, 0, 1, 2025, 3, 15, 12, 0, 0, 0, 1)
    s1 = struct.pack(">I", 4 + len(s1_body)) + s1_body

    s3 = bytearray(80)
    struct.pack_into(">IBBIB", s3, 0, 80, 3, 0, num_points, 0)
    struct.pack_into(">HB", s3, 12, 32769, 6)
    struct.pack_into(">IIII", s3, 30, ni, nj, 0, 0xFFFF_FFFF)
    raw_di = 0xFFFF_FFFF if di is None else round(di * 1_000_000.0)
    raw_dj = 0xFFFF_FFFF if dj is None else round(dj * 1_000_000.0)
    raw_last_lat = 0xFFFF_FFFF if last_lat is None else _signed32(round(last_lat * 1_000_000.0))
    raw_last_lon = 0xFFFF_FFFF if last_lon is None else _signed32(round(last_lon * 1_000_000.0))
    struct.pack_into(
        ">IIBIIIIBII",
        s3,
        46,
        _signed32(round(lat1 * 1_000_000.0)),
        _signed32(round(lon1 * 1_000_000.0)),
        0x30,
        _signed32(round(centre_lat * 1_000_000.0)),
        _signed32(round(centre_lon * 1_000_000.0)),
        raw_di,
        raw_dj,
        scan,
        raw_last_lat,
        raw_last_lon,
    )

    s4 = bytearray(9 + 25)
    struct.pack_into(">IBHH", s4, 0, len(s4), 4, 0, 0)
    if values is None:
        s5 = struct.pack(">IBIHfhhBB", 21, 5, num_points, 0, 280.0, 0, 0, 0, 0)
        s7 = b"\x00\x00\x00\x05\x07"
    else:
        raw_vals = bytes(values)
        s5 = struct.pack(">IBIHfhhBB", 21, 5, len(raw_vals), 0, 0.0, 0, 0, 8, 0)
        s7 = struct.pack(">IB", 5 + len(raw_vals), 7) + raw_vals
    s6 = b"\x00\x00\x00\x06\x06\xff"
    total = 16 + len(s1) + len(s3) + len(s4) + len(s5) + len(s6) + len(s7) + 4
    s0 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total)
    return s0 + s1 + bytes(s3) + bytes(s4) + s5 + s6 + s7 + b"7777"


def test_ncep_32769_coordinates_and_cf_crs_pyproj_parity() -> None:
    """Verify NCEP 3.32769 coordinates, CF-1.8 / WKT2 CRS, and xarray open_dataset for NH and SH."""
    pyproj = pytest.importorskip("pyproj")
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    cases = [
        # (label, ni, nj, lat1, lon1, centre_lat, centre_lon, di, dj, scan, num_points)
        ("nh_h_pts", 4, 3, -7.491, 215.866, 54.0, 254.0, 0.126, 0.108, 0x40, 12),
        ("nh_v_pts", 4, 3, -7.491, 215.866, 54.0, 254.0, 0.126, 0.108, 0x4E, 12),
        ("nh_v_reduced", 4, 3, -7.491, 215.866, 54.0, 254.0, 0.126, 0.108, 0x4F, 6),
        ("sh_h_pts", 4, 3, -45.0, 10.0, -30.0, 20.0, 0.5, 0.4, 0x40, 12),
    ]

    for label, ni, nj, lat1, lon1, clat, clon, di, dj, scan, npts in cases:
        raw = _build_ncep_32769_grib2(
            ni=ni,
            nj=nj,
            lat1=lat1,
            lon1=lon1,
            centre_lat=clat,
            centre_lon=clon,
            di=di,
            dj=dj,
            scan=scan,
            num_points=npts,
        )
        idx = gribx.GribIndex.from_bytes(raw)
        spec = idx.grid_spec(0)
        coords = idx.grid_coordinates(0)
        assert coords["kind"] == "regular_2d", label
        exp_ny = nj - 1 if (scan & 0x01) and (scan & 0x02) else nj
        exp_nx = ni - 1 if (scan & 0x01) and (scan & 0x08) else ni
        assert coords["latitudes"].shape == (exp_ny, exp_nx), label
        assert coords["longitudes"].shape == (exp_ny, exp_nx), label

        crs_attrs = cf_crs_from_grid_spec(spec)
        assert crs_attrs is not None, label
        assert crs_attrs["grid_mapping_name"] == "rotated_latitude_longitude", label
        cf_crs = pyproj.CRS.from_cf(crs_attrs)
        wkt_crs = pyproj.CRS.from_wkt(crs_attrs["crs_wkt"])
        assert cf_crs == wkt_crs, label

        geog_crs = pyproj.CRS.from_proj4("+proj=longlat +R=6371229 +no_defs")
        inv_tf = pyproj.Transformer.from_crs(geog_crs, cf_crs, always_xy=True)
        fwd_tf = pyproj.Transformer.from_crs(cf_crs, geog_crs, always_xy=True)
        wbd, sbd = inv_tf.transform(lon1, lat1)
        dx_off = 0.5 * di if (scan & 0x08) else 0.0
        dy_off = 0.5 * dj if (scan & 0x02) else 0.0
        rlons = wbd + np.arange(exp_nx, dtype=np.float64) * di + dx_off
        rlats = sbd + np.arange(exp_ny, dtype=np.float64) * dj + dy_off
        rlon_2d, rlat_2d = np.meshgrid(rlons, rlats)
        lon_crs, lat_crs = fwd_tf.transform(rlon_2d, rlat_2d)
        np.testing.assert_allclose(lat_crs, coords["latitudes"], atol=1e-11, err_msg=label)
        dlon = ((lon_crs - coords["longitudes"] + 540.0) % 360.0) - 180.0
        np.testing.assert_allclose(dlon, 0.0, atol=1e-11, err_msg=label)

        with gribx.open_dataset(raw, cf_grid_mapping=True) as ds:
            assert "crs" in ds.coords, label
            assert ds["t"].attrs.get("grid_mapping") == "crs", label
            assert ds["latitude"].dims == ("y", "x"), label
            assert ds["longitude"].dims == ("y", "x"), label
            assert ds["latitude"].shape == (exp_ny, exp_nx), label
            assert ds["longitude"].shape == (exp_ny, exp_nx), label
            assert ds["t"].shape == (exp_ny, exp_nx), label
            np.testing.assert_allclose(ds["latitude"].values, coords["latitudes"], atol=1e-12)
            np.testing.assert_allclose(ds["longitude"].values, coords["longitudes"], atol=1e-12)

    # Verify scanning flags: alternativeRowScanning=1 (regular & reduced B-grid), jPointsAreConsecutive=1,
    # iScansNegatively=1, jScansPositively=0, and antimeridian Di fallback
    raw_alt = _build_ncep_32769_grib2(
        ni=4,
        nj=3,
        lat1=-7.491,
        lon1=215.866,
        centre_lat=54.0,
        centre_lon=254.0,
        di=0.126,
        dj=0.108,
        scan=0x5F,  # j_pos=1, alt_row=1, reduced B-grid (2x3)
        num_points=6,
        values=[0, 1, 2, 5, 4, 3],
    )
    with gribx.open_dataset(raw_alt, cf_grid_mapping=True) as ds_alt:
        assert ds_alt["t"].shape == (2, 3)
        np.testing.assert_allclose(ds_alt["t"].values, np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]))
        c_alt = gribx.GribIndex.from_bytes(raw_alt).grid_coordinates(0)
        np.testing.assert_allclose(ds_alt["latitude"].values, c_alt["latitudes"], atol=1e-12)
        np.testing.assert_allclose(ds_alt["longitude"].values, c_alt["longitudes"], atol=1e-12)

    raw_jcon_neg = _build_ncep_32769_grib2(
        ni=3,
        nj=2,
        lat1=-7.491,
        lon1=215.866,
        centre_lat=54.0,
        centre_lon=254.0,
        di=0.126,
        dj=0.108,
        scan=0x80 | 0x20,  # iScansNegatively=1, jScansPositively=0, jPointsAreConsecutive=1
        num_points=6,
    )
    c_jcon = gribx.GribIndex.from_bytes(raw_jcon_neg).grid_coordinates(0)
    assert c_jcon["kind"] == "regular_2d"
    assert c_jcon["latitudes"].shape == (3, 2)
    with gribx.open_dataset(raw_jcon_neg, cf_grid_mapping=True) as ds_jcon:
        assert ds_jcon["latitude"].dims == ("x", "y")
        assert ds_jcon["t"].shape == (3, 2)

    raw_am = _build_ncep_32769_grib2(
        ni=5,
        nj=2,
        lat1=0.0,
        lon1=170.0,
        centre_lat=0.0,
        centre_lon=0.0,
        di=None,
        dj=None,
        scan=0x40,
        num_points=10,
        last_lat=2.0,
        last_lon=-170.0,
    )
    c_am = gribx.GribIndex.from_bytes(raw_am).grid_coordinates(0)
    np.testing.assert_allclose(c_am["longitudes"][0], [170.0, 175.0, 180.0, 185.0, 190.0], atol=1e-6)


def test_reduced_gg_cf_crs_includes_pl_and_gribx_contract_shapes(tmp_path: Path) -> None:
    """Verify reduced_gg CF CRS exposes pl/bounds and matches gribx cf_grid_mapping False/True contracts."""
    pyproj = pytest.importorskip("pyproj")
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec

    pl_rgg = [18, 22, 22, 18]
    rgg_spec = {
        "grid_type": "reduced_gg",
        "family": "reduced_gg",
        "N": 2,
        "pl": list(pl_rgg),
        "lat_first": 59.444,
        "lat_last": -59.444,
        "lon_first": 0.0,
        "lon_last": 340.0,
        "md5_grid_section": "deadbeef" * 4,
        "earth": {"is_oblate": False, "radius_m": 6371229.0, "major_axis_m": None, "minor_axis_m": None},
    }
    crs_attrs = cf_crs_from_grid_spec(rgg_spec)
    assert crs_attrs is not None
    assert crs_attrs["grid_mapping_name"] == "latitude_longitude"
    assert crs_attrs["grid_type"] == "reduced_gg"
    assert crs_attrs["pl"] == pl_rgg
    assert crs_attrs["N"] == 2
    assert crs_attrs["lat_first"] == pytest.approx(59.444)
    assert crs_attrs["lat_last"] == pytest.approx(-59.444)
    assert pyproj.CRS.from_cf(dict(crs_attrs)) == pyproj.CRS.from_wkt(crs_attrs["crs_wkt"])

    # Mutating returned pl list must not corrupt cached CRS attributes
    crs_attrs["pl"].append(999)
    crs_attrs_cached = cf_crs_from_grid_spec(rgg_spec)
    assert crs_attrs_cached is not None
    assert crs_attrs_cached["pl"] == pl_rgg

    # End-to-end GRIB2 reduced_gg: cf_grid_mapping=False vs cf_grid_mapping=True
    rgg_raw = gribx.encode_grib2_message(
        np.linspace(260.0, 295.0, sum(pl_rgg), dtype=np.float64),
        _base_meta(
            gridType="reduced_gg",
            N=2,
            pl=pl_rgg,
            latitudeOfFirstGridPointInDegrees=59.444,
            latitudeOfLastGridPointInDegrees=-59.444,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=340.0,
        ),
    )
    rgg_path = tmp_path / "reduced_gg_contract.grib2"
    rgg_path.write_bytes(rgg_raw)

    with gribx.open_dataset(rgg_path, cf_grid_mapping=False) as ds_default:
        assert "crs" not in ds_default.coords
        assert ds_default["t"].attrs["GRIB_gridType"] == "reduced_gg"
        np.testing.assert_array_equal(ds_default["t"].attrs["GRIB_pl"], np.asarray(pl_rgg))

    with gribx.open_dataset(rgg_path, cf_grid_mapping=True) as ds_cf:
        assert "crs" in ds_cf.coords
        assert ds_cf["t"].attrs["grid_mapping"] == "crs"
        assert ds_cf.coords["crs"].attrs["grid_mapping_name"] == "latitude_longitude"
        assert list(ds_cf.coords["crs"].attrs["pl"]) == pl_rgg
        assert ds_cf.coords["crs"].attrs["grid_type"] == "reduced_gg"

    # End-to-end GRIB2 nested HEALPix: cf_grid_mapping=False vs cf_grid_mapping=True
    hp_raw = gribx.encode_grib2_message(
        np.linspace(260.0, 295.0, 12 * 2 * 2, dtype=np.float64),
        _base_meta(
            gridType="healpix",
            Nside=2,
            orderingConvention="nested",
            longitudeOfFirstGridPointInDegrees=45.0,
        ),
    )
    hp_path = tmp_path / "healpix_nested_contract.grib2"
    hp_path.write_bytes(hp_raw)

    with gribx.open_dataset(hp_path, cf_grid_mapping=False) as ds_hp_def:
        assert "crs" not in ds_hp_def.coords
        assert ds_hp_def["t"].attrs["GRIB_gridType"] == "healpix"
        assert ds_hp_def["t"].attrs["GRIB_Nside"] == 2
        assert ds_hp_def["t"].attrs["GRIB_orderingConvention"] == "nested"

    with gribx.open_dataset(hp_path, cf_grid_mapping=True) as ds_hp_cf:
        assert "crs" in ds_hp_cf.coords
        assert ds_hp_cf["t"].attrs["grid_mapping"] == "crs"
        assert ds_hp_cf.coords["crs"].attrs["grid_mapping_name"] == "healpix"
        assert ds_hp_cf.coords["crs"].attrs["healpix_nside"] == 2
        assert ds_hp_cf.coords["crs"].attrs["indexing_scheme"] == "nested"


def test_mercator_orientation_of_grid_and_albers_scalar_standard_parallel(tmp_path: Path) -> None:
    import gribx
    from gribx.cf_crs import cf_crs_from_grid_spec
    from gribx.writer import _infer_grib_meta_from_cf_grid_mapping

    pyproj = pytest.importorskip("pyproj")
    xr = pytest.importorskip("xarray")

    merc_spec = {
        "grid_type": "mercator",
        "lad": 20.0,
        "lov": None,
        "orientation_of_grid": 10.0,
        "earth": {"is_oblate": False, "radius_m": 6371229.0},
    }
    merc_attrs = cf_crs_from_grid_spec(merc_spec)
    assert merc_attrs is not None
    assert merc_attrs["longitude_of_projection_origin"] == 10.0
    assert pyproj.CRS.from_cf(dict(merc_attrs)) == pyproj.CRS.from_wkt(merc_attrs["crs_wkt"])

    merc_zero_orient = cf_crs_from_grid_spec(
        {
            "grid_type": "mercator",
            "lad": 0.0,
            "lov": 45.0,
            "orientation_of_grid": 0.0,
            "earth": {"is_oblate": False, "radius_m": 6371229.0},
        }
    )
    assert merc_zero_orient is not None
    assert merc_zero_orient["longitude_of_projection_origin"] == 0.0

    merc_lov_fallback = cf_crs_from_grid_spec(
        {
            "grid_type": "mercator",
            "lad": 15.0,
            "lov": 120.0,
            "orientation_of_grid": None,
            "earth": {"is_oblate": False, "radius_m": 6371229.0},
        }
    )
    assert merc_lov_fallback is not None
    assert merc_lov_fallback["longitude_of_projection_origin"] == 120.0

    merc_raw = gribx.encode_grib2_message(
        np.arange(12, dtype=np.float64),
        _base_meta(
            gridType="mercator",
            Ni=4,
            Nj=3,
            latitudeOfFirstGridPointInDegrees=0.0,
            latitudeOfLastGridPointInDegrees=20.0,
            longitudeOfFirstGridPointInDegrees=10.0,
            longitudeOfLastGridPointInDegrees=40.0,
            LaDInDegrees=20.0,
            orientationOfTheGridInDegrees=10.0,
            DxInMetres=50000.0,
            DyInMetres=50000.0,
        ),
    )
    merc_path = tmp_path / "mercator_orientation.grib2"
    merc_path.write_bytes(merc_raw)
    with gribx.open_dataset(merc_path, cf_grid_mapping=True) as ds_merc:
        assert ds_merc.coords["crs"].attrs["longitude_of_projection_origin"] == pytest.approx(10.0)

    for sp_val in (35.0, [35.0]):
        da_albers = xr.DataArray(
            np.zeros((2, 2), dtype=np.float64),
            dims=("y", "x"),
            coords={
                "crs": xr.Variable(
                    (),
                    np.int32(0),
                    attrs={
                        "grid_mapping_name": "albers_conical_equal_area",
                        "standard_parallel": sp_val,
                        "latitude_of_projection_origin": 40.0,
                        "longitude_of_central_meridian": 265.0,
                    },
                )
            },
            attrs={"grid_mapping": "crs"},
        )
        inferred: dict[str, Any] = {}
        _infer_grib_meta_from_cf_grid_mapping(da_albers, inferred)
        assert inferred["gridType"] == "albers"
        assert inferred["Latin1InDegrees"] == pytest.approx(35.0)
        assert inferred["Latin2InDegrees"] == pytest.approx(35.0)
