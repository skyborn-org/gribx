"""Regression and oracle parity tests for spatial projections, CRS, and Polytope."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _space_view_raw_grib2(
    *,
    nx: int,
    ny: int,
    dx: int,
    dy: int,
    xp: float,
    yp: float,
    lap: float = 0.0,
    lop: float = 9.5,
    nr: float | None = 6.6107,
    shape_of_earth: int = 4,
    major_m: float | None = None,
    minor_m: float | None = None,
    i_neg: int = 0,
    j_pos: int = 0,
    j_consec: int = 0,
) -> bytes:
    import gribx

    meta: dict[str, object] = {
        "gridType": "space_view",
        "shapeOfTheEarth": shape_of_earth,
        "Nx": nx,
        "Ny": ny,
        "LapInDegrees": lap,
        "LopInDegrees": lop,
        "dx": dx,
        "dy": dy,
        "XpInGridLengths": xp,
        "YpInGridLengths": yp,
        "iScansNegatively": i_neg,
        "jScansPositively": j_pos,
        "jPointsAreConsecutive": j_consec,
        "shortName": "t",
        "dataDate": 20240601,
        "dataTime": 0,
    }
    if nr is not None:
        meta["NrInRadiusOfEarth"] = nr
    vals = np.arange(nx * ny, dtype=np.float64) + 1.0
    if shape_of_earth in (3, 7) and major_m is not None and minor_m is not None:
        eccodes = pytest.importorskip("eccodes")
        sf_maj = 3 if shape_of_earth == 3 else 0
        sf_min = 4 if shape_of_earth == 3 else 1
        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "gridType", "space_view")
            eccodes.codes_set(gid, "shapeOfTheEarth", shape_of_earth)
            eccodes.codes_set(gid, "scaleFactorOfEarthMajorAxis", sf_maj)
            eccodes.codes_set(gid, "scaledValueOfEarthMajorAxis", int(round(major_m)))
            eccodes.codes_set(gid, "scaleFactorOfEarthMinorAxis", sf_min)
            eccodes.codes_set(gid, "scaledValueOfEarthMinorAxis", int(round(minor_m * 10.0)))
            eccodes.codes_set(gid, "Nx", nx)
            eccodes.codes_set(gid, "Ny", ny)
            eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", lap)
            eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", lop)
            eccodes.codes_set(gid, "dx", dx)
            eccodes.codes_set(gid, "dy", dy)
            eccodes.codes_set(gid, "XpInGridLengths", xp)
            eccodes.codes_set(gid, "YpInGridLengths", yp)
            if nr is not None:
                eccodes.codes_set(gid, "NrInRadiusOfEarth", nr)
            eccodes.codes_set(gid, "iScansNegatively", i_neg)
            eccodes.codes_set(gid, "jScansPositively", j_pos)
            eccodes.codes_set(gid, "jPointsAreConsecutive", j_consec)
            eccodes.codes_set_values(gid, vals)
            return bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)
    return gribx.encode_grib2_message(vals, meta, packing="ieee", precision=2)


@pytest.mark.parametrize(
    ("shape_code", "a", "b"),
    [
        (2, 6_378_160.0, 6_356_775.0),
        (3, 6_378_137.0, 6_356_752.3),
        (4, 6_378_137.0, 6_356_752.314),
        (5, 6_378_137.0, 6_356_752.314),
        (7, 6_378_169.0, 6_356_583.8),
    ],
)
def test_space_view_oblate_aspect_ratio_matches_pyproj_geos(
    shape_code: int, a: float, b: float
) -> None:
    """Verify SpaceViewGrid::latlons scales ry by minor/major across oblate Earths."""
    pyproj = pytest.importorskip("pyproj")
    import gribx

    nr = 6.6107
    lop = 9.5
    nx, ny = 11, 11
    dx, dy = 12, 12
    xp, yp = 5.0, 5.0
    raw = _space_view_raw_grib2(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        xp=xp,
        yp=yp,
        lap=0.0,
        lop=lop,
        nr=nr,
        shape_of_earth=shape_code,
        major_m=a,
        minor_m=b,
    )
    coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
    gx_lats = np.asarray(coords["latitudes"], dtype=np.float64)
    gx_lons = np.asarray(coords["longitudes"], dtype=np.float64)

    h = (nr - 1.0) * a
    half_angle = math.asin(1.0 / nr)
    rx = 2.0 * half_angle / dx
    ry = 2.0 * half_angle * (b / a) / dy
    crs_geos = pyproj.CRS(f"+proj=geos +h={h} +a={a} +b={b} +lon_0={lop} +sweep=y")
    crs_geo = pyproj.CRS(f"+proj=longlat +a={a} +b={b}")
    transformer = pyproj.Transformer.from_crs(crs_geos, crs_geo, always_xy=True)

    jj, ii = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    xs = h * (ii - xp) * rx
    ys = h * (yp - jj) * ry
    ref_lons, ref_lats = transformer.transform(xs, ys)

    on_disk = np.isfinite(ref_lats)
    assert np.array_equal(np.isfinite(gx_lats), on_disk)
    assert int(np.sum(on_disk)) == 109
    np.testing.assert_allclose(gx_lats[on_disk], ref_lats[on_disk], rtol=0.0, atol=1e-11)
    ref_lons_mod = ref_lons[on_disk] % 360.0
    lon_diff = ((gx_lons[on_disk] - ref_lons_mod + 180.0) % 360.0) - 180.0
    np.testing.assert_allclose(lon_diff, 0.0, rtol=0.0, atol=1e-11)


def test_space_view_oblate_orthographic_polar_limbs_finite() -> None:
    """Verify oblate orthographic polar limb pixels (xp, yp +/- dy/2) stay finite +/-90 deg."""
    import gribx

    raw = _space_view_raw_grib2(
        nx=5,
        ny=5,
        dx=4,
        dy=4,
        xp=2.0,
        yp=2.0,
        lap=0.0,
        lop=9.5,
        nr=float("inf"),
        shape_of_earth=4,
    )
    coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
    lats = np.asarray(coords["latitudes"], dtype=np.float64)
    lons = np.asarray(coords["longitudes"], dtype=np.float64)
    assert np.isfinite(lats[0, 2]) and np.isfinite(lons[0, 2])
    assert np.isfinite(lats[4, 2]) and np.isfinite(lons[4, 2])
    assert lats[0, 2] == pytest.approx(90.0, abs=1e-11)
    assert lats[4, 2] == pytest.approx(-90.0, abs=1e-11)


def test_bbox_antimeridian_intervals_and_grid_membership() -> None:
    """Verify bbox_lon_intervals handles [-180, 180] antimeridian wraps without 360-deg expansion."""
    import gribx

    raw = gribx.encode_grib2_message(
        np.arange(36 * 19, dtype=np.float64),
        {
            "shortName": "t",
            "Ni": 36,
            "Nj": 19,
            "latitudeOfFirstGridPointInDegrees": 90.0,
            "latitudeOfLastGridPointInDegrees": -90.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 350.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
        },
    )
    idx = gribx.GribIndex.from_bytes(raw)
    plan = idx.plan_bbox_ranges(0, 0.0, 20.0, 170.0, -170.0, include_coords=True)
    assert plan["total_points"] == 9
    assert sorted(set(np.asarray(plan["longitudes"]).tolist())) == [170.0, 180.0, 190.0]

    for lon_min, lon_max, exp_count in [
        (170.0, -170.0, 9),
        (150.0, -120.0, 30),
        (350.0, 10.0, 9),
        (-10.0, 10.0, 9),
        (0.0, 360.0, 108),
    ]:
        p = idx.plan_bbox_ranges(0, 0.0, 20.0, lon_min, lon_max, include_coords=True)
        assert p["total_points"] == exp_count


@pytest.mark.parametrize("lon_w,lon_e", [(0.0, 180.0), (-180.0, 0.0), (-90.0, 90.0), (90.0, 270.0)])
def test_polygon_180_deg_hemispheres_not_polar_cap(lon_w: float, lon_e: float) -> None:
    """Verify 180-deg-wide non-polar rectangles stay mid-latitude bands in CW and CCW order."""
    import gribx

    raw = gribx.encode_grib2_message(
        np.arange(36 * 19, dtype=np.float64),
        {
            "shortName": "t",
            "Ni": 36,
            "Nj": 19,
            "latitudeOfFirstGridPointInDegrees": 90.0,
            "latitudeOfLastGridPointInDegrees": -90.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 350.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
        },
    )
    idx = gribx.GribIndex.from_bytes(raw)
    ccw = [(10.0, lon_w), (10.0, lon_e), (50.0, lon_e), (50.0, lon_w)]
    cw = [(10.0, lon_w), (50.0, lon_w), (50.0, lon_e), (10.0, lon_e)]
    for poly in (ccw, cw):
        plan = idx.plan_polygon_ranges(0, poly, include_coords=True)
        lats = np.asarray(plan["latitudes"], dtype=np.float64)
        assert plan["total_points"] == 95
        assert float(np.min(lats)) == pytest.approx(10.0)
        assert float(np.max(lats)) == pytest.approx(50.0)


@pytest.mark.parametrize("grid_type", ["lambert", "polar_stereographic", "mercator"])
@pytest.mark.parametrize("i_neg", [0, 1])
@pytest.mark.parametrize("j_pos", [0, 1])
@pytest.mark.parametrize("j_consec", [0, 1])
def test_projected_scan_flags_pair_with_eccodes_get_data_and_nearest(
    grid_type: str, i_neg: int, j_pos: int, j_consec: int
) -> None:
    """Verify (lat, lon, value) triplet and nearest-point parity across all 8 scan modes."""
    eccodes = pytest.importorskip("eccodes")
    import gribx

    nx, ny = 3, 2
    raw_vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", grid_type)
        if grid_type == "mercator":
            eccodes.codes_set(gid, "Ni", nx)
            eccodes.codes_set(gid, "Nj", ny)
            eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
            eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 100.0)
            eccodes.codes_set(gid, "LaDInDegrees", 20.0)
            eccodes.codes_set(gid, "DiInMetres", 50000.0)
            eccodes.codes_set(gid, "DjInMetres", 50000.0)
        elif grid_type == "polar_stereographic":
            eccodes.codes_set(gid, "Nx", nx)
            eccodes.codes_set(gid, "Ny", ny)
            eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 55.0)
            eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 350.0)
            eccodes.codes_set(gid, "LaDInDegrees", 60.0)
            eccodes.codes_set(gid, "orientationOfTheGridInDegrees", -45.0)
            eccodes.codes_set(gid, "DxInMetres", 50000.0)
            eccodes.codes_set(gid, "DyInMetres", 50000.0)
        else:
            eccodes.codes_set(gid, "Nx", nx)
            eccodes.codes_set(gid, "Ny", ny)
            eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 40.0)
            eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 260.0)
            eccodes.codes_set(gid, "LaDInDegrees", 40.0)
            eccodes.codes_set(gid, "LoVInDegrees", 260.0)
            eccodes.codes_set(gid, "Latin1InDegrees", 30.0)
            eccodes.codes_set(gid, "Latin2InDegrees", 50.0)
            eccodes.codes_set(gid, "DxInMetres", 100000.0)
            eccodes.codes_set(gid, "DyInMetres", 100000.0)
        eccodes.codes_set(gid, "iScansNegatively", i_neg)
        eccodes.codes_set(gid, "jScansPositively", j_pos)
        eccodes.codes_set(gid, "jPointsAreConsecutive", j_consec)
        eccodes.codes_set_values(gid, raw_vals)
        raw = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    gid2 = eccodes.codes_new_from_message(raw)
    try:
        ec_data = eccodes.codes_grib_get_data(gid2)
        ec_pts = [
            (float(d["lat"]), float(d["lon"]) % 360.0, float(d["value"]))
            for d in ec_data
        ]
        # Nearest query near the middle of the domain
        q_lat = float(np.mean([p[0] for p in ec_pts])) + 0.05
        q_lon = float(np.mean([p[1] for p in ec_pts])) - 0.05
        ec_near = eccodes.codes_grib_find_nearest(gid2, q_lat, q_lon)[0]
    finally:
        eccodes.codes_release(gid2)

    idx = gribx.GribIndex.from_bytes(raw)
    coords = idx.grid_coordinates(0)
    gx_vals = np.asarray(idx.decode_one(0), dtype=np.float64).ravel()
    gx_lats = np.asarray(coords["latitudes"], dtype=np.float64).ravel()
    gx_lons = np.asarray(coords["longitudes"], dtype=np.float64).ravel()

    ec_map = {(round(la, 6), round(lo, 6)): val for la, lo, val in ec_pts}
    gx_map = {
        (round(float(la), 6), round(float(lo) % 360.0, 6)): float(val)
        for la, lo, val in zip(gx_lats, gx_lons, gx_vals)
    }
    assert len(gx_map) == 6
    assert set(gx_map.keys()) == set(ec_map.keys())
    for k_pt, ec_v in ec_map.items():
        assert gx_map[k_pt] == pytest.approx(ec_v, abs=1e-6)

    nearest = idx.nearest_points(q_lat, q_lon, k=1, index=0)[0]
    n_idx = int(nearest["index"])
    assert float(nearest["value"]) == pytest.approx(float(ec_near["value"]), abs=1e-6)
    assert float(gx_vals[n_idx]) == pytest.approx(float(ec_near["value"]), abs=1e-6)
    assert float(nearest["lat"]) == pytest.approx(float(ec_near["lat"]), abs=1e-6)
    lon_d = ((float(nearest["lon"]) - float(ec_near["lon"]) + 180.0) % 360.0) - 180.0
    assert abs(lon_d) < 1e-6


@pytest.mark.parametrize("i_neg", [0, 1])
@pytest.mark.parametrize("j_pos", [0, 1])
@pytest.mark.parametrize("j_consec", [0, 1])
def test_space_view_scan_flags_align_latlons_and_values(
    i_neg: int, j_pos: int, j_consec: int
) -> None:
    """Verify SpaceViewGrid::latlons aligns with raw values and ecCodes across scan flags."""
    pyproj = pytest.importorskip("pyproj")
    eccodes = pytest.importorskip("eccodes")
    import gribx

    nx, ny = 5, 3
    dx, dy = 4, 4
    xp, yp = 1.0, 0.5
    lop = 9.5
    nr = 6.6107
    a, b = 6_378_137.0, 6_356_752.314
    raw = _space_view_raw_grib2(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        xp=xp,
        yp=yp,
        lap=0.0,
        lop=lop,
        nr=nr,
        shape_of_earth=4,
        i_neg=i_neg,
        j_pos=j_pos,
        j_consec=j_consec,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    coords = idx.grid_coordinates(0)
    gx_lats = np.asarray(coords["latitudes"], dtype=np.float64).ravel()
    gx_lons = np.asarray(coords["longitudes"], dtype=np.float64).ravel()
    gx_vals = np.asarray(idx.decode_one(0), dtype=np.float64).ravel()

    h = (nr - 1.0) * a
    half_angle = math.asin(1.0 / nr)
    rx = 2.0 * half_angle / dx
    ry = 2.0 * half_angle * (b / a) / dy
    crs_geos = pyproj.CRS(f"+proj=geos +h={h} +a={a} +b={b} +lon_0={lop} +sweep=y")
    crs_geo = pyproj.CRS(f"+proj=longlat +a={a} +b={b}")
    transformer = pyproj.Transformer.from_crs(crs_geos, crs_geo, always_xy=True)

    # SpaceView in ecCodes keeps both coordinates and values in row-major [j * nx + i] order
    # regardless of jPointsAreConsecutive, flipping axes via (nx - 1 - i) and (ny - 1 - j).
    for j in range(ny):
        for i in range(nx):
            k = j * nx + i
            x_ang = (xp - (nx - 1 - i)) * rx if i_neg else (i - xp) * rx
            y_ang = ((ny - 1 - j) - yp) * ry if j_pos else (yp - j) * ry
            ref_lon, ref_lat = transformer.transform(h * x_ang, h * y_ang)
            if math.isfinite(ref_lat):
                assert gx_lats[k] == pytest.approx(ref_lat, abs=1e-11)
                lon_d = ((gx_lons[k] - (ref_lon % 360.0) + 180.0) % 360.0) - 180.0
                assert abs(lon_d) < 1e-11
            else:
                assert math.isnan(gx_lats[k]) and math.isnan(gx_lons[k])
            assert gx_vals[k] == float(k + 1)

    # Verify live ecCodes codes_grib_get_data & codes_grib_find_nearest parity on spherical Earth.
    raw_vals = np.arange(1, nx * ny + 1, dtype=np.float64)
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", "space_view")
        eccodes.codes_set(gid, "shapeOfTheEarth", 6)
        eccodes.codes_set(gid, "Nx", nx)
        eccodes.codes_set(gid, "Ny", ny)
        eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", lop)
        eccodes.codes_set(gid, "dx", 12)
        eccodes.codes_set(gid, "dy", 12)
        eccodes.codes_set(gid, "XpInGridLengths", 1.5)
        eccodes.codes_set(gid, "YpInGridLengths", 0.5)
        eccodes.codes_set(gid, "NrInRadiusOfEarth", nr)
        eccodes.codes_set(gid, "iScansNegatively", i_neg)
        eccodes.codes_set(gid, "jScansPositively", j_pos)
        eccodes.codes_set(gid, "jPointsAreConsecutive", j_consec)
        eccodes.codes_set_values(gid, raw_vals)
        raw_sph = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    gid2 = eccodes.codes_new_from_message(raw_sph)
    try:
        ec_data = eccodes.codes_grib_get_data(gid2)
        ec_pts = [
            (float(d["lat"]), float(d["lon"]) % 360.0, float(d["value"]))
            for d in ec_data
        ]
        q_lat = float(np.mean([p[0] for p in ec_pts])) + 0.15
        q_lon = float(np.mean([p[1] for p in ec_pts])) - 0.15
        ec_near = eccodes.codes_grib_find_nearest(gid2, q_lat, q_lon)[0]
    finally:
        eccodes.codes_release(gid2)

    idx_sph = gribx.GribIndex.from_bytes(raw_sph)
    coords_sph = idx_sph.grid_coordinates(0)
    sph_vals = np.asarray(idx_sph.decode_one(0), dtype=np.float64).ravel()
    sph_lats = np.asarray(coords_sph["latitudes"], dtype=np.float64).ravel()
    sph_lons = np.asarray(coords_sph["longitudes"], dtype=np.float64).ravel()

    assert len(ec_pts) == nx * ny
    for k, (ec_lat, ec_lon, ec_val) in enumerate(ec_pts):
        assert sph_lats[k] == pytest.approx(ec_lat, abs=1e-6)
        lon_d = ((float(sph_lons[k]) - ec_lon + 180.0) % 360.0) - 180.0
        assert abs(lon_d) < 1e-6
        assert sph_vals[k] == pytest.approx(ec_val, abs=1e-6)

    nearest = idx_sph.nearest_points(q_lat, q_lon, k=1, index=0)[0]
    n_idx = int(nearest["index"])
    assert float(nearest["value"]) == pytest.approx(float(ec_near["value"]), abs=1e-6)
    assert float(sph_vals[n_idx]) == pytest.approx(float(ec_near["value"]), abs=1e-6)
    assert float(nearest["lat"]) == pytest.approx(float(ec_near["lat"]), abs=1e-6)
    lon_d = ((float(nearest["lon"]) - float(ec_near["lon"]) + 180.0) % 360.0) - 180.0
    assert abs(lon_d) < 1e-6


@pytest.mark.parametrize(
    ("is_oblate", "a", "b", "nr", "lop"),
    [
        (True, 6_378_169.0, 6_356_583.8, 6.6107, 0.0),
        (True, 6_378_137.0, 6_356_752.314, 6.6107, -75.0),
        (False, 6_371_229.0, 6_371_229.0, 6.610839, 140.7),
    ],
)
def test_cf_crs_equatorial_space_view_is_geostationary_and_matches_latlons(
    is_oblate: bool, a: float, b: float, nr: float, lop: float
) -> None:
    """Verify equatorial space_view emits CF geostationary +proj=geos +sweep=y matching latlons."""
    pyproj = pytest.importorskip("pyproj")
    from gribx.cf_crs import cf_crs_from_grid_spec

    h = (nr - 1.0) * a
    earth = (
        {"is_oblate": True, "major_axis_m": a, "minor_axis_m": b, "radius_m": None}
        if is_oblate
        else {"is_oblate": False, "major_axis_m": None, "minor_axis_m": None, "radius_m": a}
    )
    spec = {
        "grid_type": "space_view",
        "lap": 0.0,
        "lop": lop,
        "nr": nr,
        "earth": earth,
    }
    cf = cf_crs_from_grid_spec(spec)
    assert cf is not None
    assert cf["grid_mapping_name"] == "geostationary"
    assert cf["latitude_of_projection_origin"] == 0.0
    assert cf["longitude_of_projection_origin"] == lop
    assert cf["perspective_point_height"] == pytest.approx(h)
    assert cf["sweep_angle_axis"] == "y"
    assert cf["false_easting"] == 0.0
    assert cf["false_northing"] == 0.0

    wkt_crs = pyproj.CRS.from_wkt(cf["crs_wkt"])
    cf_crs = pyproj.CRS.from_cf({k: v for k, v in cf.items() if k not in ("crs_wkt", "spatial_ref")})
    assert wkt_crs == cf_crs
    assert wkt_crs.coordinate_operation is not None
    assert wkt_crs.coordinate_operation.method_name == "Geostationary Satellite (Sweep Y)"

    crs_geo = pyproj.CRS(f"+proj=longlat +a={a} +b={b}")
    t_wkt = pyproj.Transformer.from_crs(wkt_crs, crs_geo, always_xy=True)
    t_proj = pyproj.Transformer.from_crs(
        f"+proj=geos +h={h} +a={a} +b={b} +lon_0={lop} +sweep=y", crs_geo, always_xy=True
    )
    for alpha, beta in [(0.0, 0.0), (0.091, 0.05), (-0.08, 0.06), (0.10, -0.07)]:
        lon_w, lat_w = t_wkt.transform(h * alpha, h * beta)
        lon_p, lat_p = t_proj.transform(h * alpha, h * beta)
        assert lat_w == pytest.approx(lat_p, abs=1e-11)
        assert lon_w == pytest.approx(lon_p, abs=1e-11)

    # Tilted non-equatorial space_view retains vertical_perspective; infinite nr keeps orthographic
    tilted = cf_crs_from_grid_spec({**spec, "lap": 15.0})
    assert tilted is not None and tilted["grid_mapping_name"] == "vertical_perspective"
    ortho = cf_crs_from_grid_spec({**spec, "nr": float("inf")})
    assert ortho is not None and ortho["grid_mapping_name"] == "orthographic"
