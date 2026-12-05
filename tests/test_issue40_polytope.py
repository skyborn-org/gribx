"""Comprehensive tests for Issue #40: Polytope extract_polygon, 4D extract_trajectory,
native HEALPix/reduced_gg sparse slicing, ExtractionIterator, and md5GridSection guard."""

from __future__ import annotations

import datetime as dt
import sys
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _ref_unwrap_and_mask(
    lats: np.ndarray,
    lons: np.ndarray,
    vertices: list[tuple[float, float]],
) -> np.ndarray:
    """Independent NumPy reference polygon mask (handles antimeridian wrap & polar caps)."""
    eps = 1e-9

    def wrap180(d: float) -> float:
        x = d % 360.0
        if x > 180.0:
            x -= 360.0
        return x

    ring = list(vertices)
    if (
        len(ring) > 3
        and abs(ring[0][0] - ring[-1][0]) < 1e-12
        and abs(wrap180(ring[-1][1] - ring[0][1])) < 1e-12
    ):
        ring.pop()

    n = len(ring)
    ulons = [ring[0][1]]
    ulats = [ring[0][0]]
    for k in range(1, n):
        ulons.append(ulons[-1] + wrap180(ring[k][1] - ring[k - 1][1]))
        ulats.append(ring[k][0])
    lon_end = ulons[-1] + wrap180(ring[0][1] - ring[-1][1])
    winding = round((lon_end - ulons[0]) / 360.0)
    is_polar = winding != 0
    if not is_polar:
        lon_end = ulons[0]
    ulons.append(lon_end)
    ulats.append(ulats[0])

    edges = [
        (ulons[k], ulats[k], ulons[k + 1], ulats[k + 1]) for k in range(n)
    ]
    pole_is_north = (sum(ulats[:-1]) / n) >= 0.0
    u_lon_min = min(min(e[0], e[2]) for e in edges)
    u_lon_max = max(max(e[0], e[2]) for e in edges)

    def pt_seg_dist_sq(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        dx, dy = bx - ax, by - ay
        lsq = dx * dx + dy * dy
        if lsq == 0.0:
            return (px - ax) ** 2 + (py - ay) ** 2
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / lsq))
        return (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2

    def contains(lat: float, lon: float) -> bool:
        lq = lon % 360.0
        if lq >= 360.0 - 1e-12:
            lq = 0.0
        if is_polar:
            edge_min_lat = min(min(e[1], e[3]) for e in edges)
            edge_max_lat = max(max(e[1], e[3]) for e in edges)
            if pole_is_north and lat < edge_min_lat - eps:
                return False
            if not pole_is_north and lat > edge_max_lat + eps:
                return False
            crossings = 0
            for x0, y0, x1, y1 in edges:
                m_lo = int(np.floor((min(x0, x1) - eps - lq) / 360.0))
                m_hi = int(np.ceil((max(x0, x1) + eps - lq) / 360.0))
                for m in range(m_lo, m_hi + 1):
                    xq = lq + m * 360.0
                    if pt_seg_dist_sq(xq, lat, x0, y0, x1, y1) <= eps * eps:
                        return True
                    if (x0 > xq) != (x1 > xq):
                        yc = y0 + (xq - x0) * (y1 - y0) / (x1 - x0)
                        if (pole_is_north and yc > lat) or (not pole_is_north and yc < lat):
                            crossings += 1
            return (crossings % 2) == 0
        else:
            m_lo = int(np.floor((u_lon_min - eps - lq) / 360.0))
            m_hi = int(np.ceil((u_lon_max + eps - lq) / 360.0))
            for m in range(m_lo, m_hi + 1):
                xq = lq + m * 360.0
                inside = False
                on_edge = False
                for x0, y0, x1, y1 in edges:
                    if pt_seg_dist_sq(xq, lat, x0, y0, x1, y1) <= eps * eps:
                        on_edge = True
                        break
                    if (y0 > lat) != (y1 > lat):
                        xc = x0 + (lat - y0) * (x1 - x0) / (y1 - y0)
                        if xq < xc:
                            inside = not inside
                if on_edge or inside:
                    return True
            return False

    flat_lat = np.asarray(lats, dtype=np.float64).ravel()
    flat_lon = np.asarray(lons, dtype=np.float64).ravel()
    return np.array([contains(float(la), float(lo)) for la, lo in zip(flat_lat, flat_lon)], dtype=bool)


def _make_regular_ll_grid(
    ni: int = 36, nj: int = 19, *, alt_scan: bool = False, lon0: float = 0.0
) -> dict[str, Any]:
    di = 360.0 / ni
    dj = 180.0 / (nj - 1)
    lon_last = lon0 + (ni - 1) * di
    if lon_last >= 360.0:
        lon_last -= 360.0
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": lon0,
        "longitudeOfLastGridPointInDegrees": lon_last,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": int(alt_scan),
    }


def _make_reduced_gg_meta(n: int = 8) -> tuple[dict[str, Any], int]:
    pl = [20 + 4 * j for j in range(n)] + [20 + 4 * j for j in range(n - 1, -1, -1)]
    npts = sum(pl)
    return {
        "gridType": "reduced_gg",
        "N": n,
        "pl": pl,
        "latitudeOfFirstGridPointInDegrees": 81.45,
        "latitudeOfLastGridPointInDegrees": -81.45,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 360.0 - 360.0 / max(pl),
    }, npts


def _make_field(n_pts: int, seed: int = 1, *, with_nan: bool = False) -> np.ndarray:
    x = np.arange(n_pts, dtype=np.float64)
    vals = np.round(250.0 + 25.0 * np.sin(0.07 * x + seed) + 7.5 * np.cos(0.13 * x), 3)
    if with_nan:
        vals[::17] = np.nan
    return vals


@pytest.mark.parametrize(
    "polygon",
    [
        # Standard mid-latitude rectangle
        [(20.0, 30.0), (20.0, 120.0), (60.0, 120.0), (60.0, 30.0)],
        # Antimeridian crossing (+165 to -165 across +-180)
        [(10.0, 165.0), (15.0, -165.0), (50.0, -170.0), (45.0, 170.0)],
        # Prime-meridian (0/360) crossing
        [(-20.0, 345.0), (-20.0, 25.0), (25.0, 20.0), (20.0, 350.0)],
        # Concave polygon crossing 0/360
        [(0.0, 350.0), (0.0, 40.0), (30.0, 40.0), (15.0, 15.0), (35.0, 355.0)],
        # North Polar cap
        [(70.0, 0.0), (70.0, 90.0), (70.0, 180.0), (70.0, 270.0)],
        # South Polar cap (CW winding)
        [(-70.0, 0.0), (-70.0, 270.0), (-70.0, 180.0), (-70.0, 90.0)],
    ],
)
@pytest.mark.parametrize("alt_scan", [False, True])
def test_extract_polygon_regular_ll_exact_parity(
    tmp_path: Path, polygon: list[tuple[float, float]], alt_scan: bool
) -> None:
    import gribx

    ni, nj = 36, 19
    grib_path = tmp_path / f"regll_{alt_scan}.grib2"
    grid = _make_regular_ll_grid(ni, nj, alt_scan=alt_scan)
    msgs = []
    for hour in (0, 6):
        for level in (500, 850):
            vals = _make_field(ni * nj, seed=hour + level, with_nan=True).reshape(nj, ni)
            if alt_scan:
                vals_enc = vals.copy()
                vals_enc[1::2, :] = vals_enc[1::2, ::-1]
            else:
                vals_enc = vals
            msgs.append(
                gribx.encode_grib2_message(
                    vals_enc.ravel(),
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": level,
                        "dataDate": 20240701,
                        "dataTime": hour * 100,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
    grib_path.write_bytes(b"".join(msgs))

    ds_poly = gribx.extract_polygon(grib_path, polygon, dtype="float64")
    ds_full = gribx.open_dataset(grib_path, backend_kwargs={"values_dtype": np.float64}).load()
    try:
        lat2d, lon2d = np.meshgrid(ds_full["latitude"].values, ds_full["longitude"].values, indexing="ij")
        mask = _ref_unwrap_and_mask(lat2d, lon2d, polygon)
        ref_vals = ds_full["t"].values.reshape(2, 2, nj * ni)[:, :, mask]

        assert ds_poly["t"].shape == ref_vals.shape
        np.testing.assert_allclose(ds_poly["latitude"].values, lat2d.ravel()[mask], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(ds_poly["longitude"].values, lon2d.ravel()[mask], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(ds_poly["t"].values, ref_vals, rtol=0.0, atol=0.0, equal_nan=True)
    finally:
        ds_full.close()


def test_extract_polygon_geojson_and_regular_gg_parity(tmp_path: Path) -> None:
    import gribx

    # GeoJSON polygon (lon, lat) coordinates crossing antimeridian
    geojson_poly = {
        "type": "Polygon",
        "coordinates": [
            [[165.0, -30.0], [-165.0, -30.0], [-165.0, 30.0], [165.0, 30.0], [165.0, -30.0]]
        ],
    }
    lat_lon_poly = [(-30.0, 165.0), (-30.0, -165.0), (30.0, -165.0), (30.0, 165.0)]

    ni, nj = 32, 16
    roots, _ = np.polynomial.legendre.leggauss(nj)
    gg_lats = np.degrees(np.arcsin(roots))[::-1]
    vals = _make_field(ni * nj, seed=11)
    raw = gribx.encode_grib2_message(
        vals,
        {
            "gridType": "regular_gg",
            "Ni": ni,
            "Nj": nj,
            "N": 8,
            "latitudeOfFirstGridPointInDegrees": float(gg_lats[0]),
            "latitudeOfLastGridPointInDegrees": float(gg_lats[-1]),
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 360.0 - 360.0 / ni,
            "shortName": "z",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240701,
            "dataTime": 0,
        },
        packing="ccsds",
        bits_per_value=16,
    )
    path = tmp_path / "reggg.grib2"
    path.write_bytes(raw)

    ds_geo = gribx.extract_polygon(path, geojson_poly, dtype="float64")
    idx = gribx.GribIndex.open(str(path))
    coords = idx.grid_coordinates(0)
    lat2d, lon2d = np.meshgrid(coords["latitudes"], coords["longitudes"], indexing="ij")
    mask = _ref_unwrap_and_mask(lat2d, lon2d, lat_lon_poly)
    full = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True)
    np.testing.assert_allclose(ds_geo["z"].values, full[mask], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("grid_kind", ["reduced_gg", "healpix_ring", "healpix_nested"])
def test_native_healpix_and_reduced_gg_sparse_slicing_and_savings(
    tmp_path: Path, grid_kind: str
) -> None:
    import gribx

    if grid_kind == "reduced_gg":
        # O48 reduced Gaussian (11,328 pts)
        n = 48
        pl = [20 + 4 * j for j in range(n)] + [20 + 4 * j for j in range(n - 1, -1, -1)]
        npts = sum(pl)
        meta: dict[str, Any] = {
            "gridType": "reduced_gg",
            "N": n,
            "pl": pl,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240702,
            "dataTime": 0,
        }
        polygon = [(10.0, 170.0), (15.0, -170.0), (35.0, -172.0), (32.0, 172.0)]
    else:
        # HEALPix Nside=128 -> 196,608 pixels
        nside = 128
        ordering = "ring" if grid_kind == "healpix_ring" else "nested"
        npts = 12 * nside * nside
        meta = {
            "gridType": "healpix",
            "Nside": nside,
            "orderingConvention": ordering,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240702,
            "dataTime": 0,
        }
        polygon = [(15.0, 350.0), (15.0, 12.0), (35.0, 10.0), (32.0, 352.0)]

    vals = _make_field(npts, seed=42)
    raw = gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)
    grib_path = tmp_path / f"{grid_kind}.grib2"
    grib_path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(grib_path))
    plan = idx.plan_polygon_ranges(0, polygon, include_coords=True)
    selected_pts = int(plan["total_points"])
    assert 0 < selected_pts < npts * 0.05  # < 5% of global grid

    # Verify byte range savings via JumpPlan submessage byte range planner
    byte_ranges = idx.plan_submessage_byte_ranges(0, plan["ranges"])
    assert byte_ranges is not None
    total_bytes_planned = sum(br["byte_len"] for br in byte_ranges)
    assert total_bytes_planned < len(raw) * 0.15

    # Verify bounded memory during native sparse planning & extraction (zero full-grid array alloc!)
    tracemalloc.start()
    ds_poly = gribx.extract_polygon(grib_path, polygon, dtype="float64", cache_index=False)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Full global lats+lons+values in f64 alone would be 3 * npts * 8 bytes; sparse path uses far less.
    assert peak_bytes < npts * 8 + 1_500_000

    # Bit-exact parity (max_abs = 0.0) vs full decode + reference polygon mask
    coords = idx.grid_coordinates(0)
    full_vals = idx.decode_one(0, dtype="float64")
    ref_mask = _ref_unwrap_and_mask(coords["latitudes"], coords["longitudes"], polygon)
    np.testing.assert_allclose(ds_poly["t"].values, full_vals[ref_mask], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        ds_poly["latitude"].values, coords["latitudes"][ref_mask], rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        ds_poly["longitude"].values, coords["longitudes"][ref_mask], rtol=0.0, atol=0.0
    )


def test_extract_trajectory_4d_moving_window_and_point_accuracy(tmp_path: Path) -> None:
    import gribx

    ni, nj = 36, 19
    grid = _make_regular_ll_grid(ni, nj, alt_scan=False)
    hours = (0, 6, 12, 18)
    levels = (500, 850)

    # Split archive across 2 files: file 0 has hours 0, 6; file 1 has hours 12, 18
    files: list[Path] = []
    for f_i, h_pair in enumerate([(0, 6), (12, 18)]):
        chunks = []
        for h in h_pair:
            for lv in levels:
                for sn in ("t", "u"):
                    vals = _make_field(ni * nj, seed=h * 100 + lv + (0 if sn == "t" else 5))
                    chunks.append(
                        gribx.encode_grib2_message(
                            vals,
                            {
                                **grid,
                                "shortName": sn,
                                "typeOfLevel": "isobaricInhPa",
                                "level": lv,
                                "dataDate": 20240701,
                                "dataTime": h * 100,
                            },
                            packing="simple",
                            bits_per_value=16,
                        )
                    )
        p = tmp_path / f"traj_{f_i}.grib2"
        p.write_bytes(b"".join(chunks))
        files.append(p)

    q_times = [dt.datetime(2024, 7, 1, h, 0) for h in hours]
    q_levels = [850, 850, 500, 500]
    # Moving storm track crossing the antimeridian!
    q_lats = [10.0, 20.0, 30.0, 40.0]
    q_lons = [165.0, 175.0, -175.0, -165.0]

    # 1. Point trajectory (window=None)
    ds_pt = gribx.extract_trajectory(
        files,
        times=q_times,
        levels=q_levels,
        lats=q_lats,
        lons=q_lons,
        dtype="float64",
    )
    assert ds_pt["t"].dims == ("obs",)
    assert ds_pt["t"].shape == (4,)

    # Reference verification using open_dataset
    ds_ref = gribx.open_mfdataset(files, backend_kwargs={"values_dtype": np.float64}).load()
    try:
        for w, (h, lv, qlat, qlon) in enumerate(zip(hours, q_levels, q_lats, q_lons)):
            glat = ds_pt["latitude"].values[w]
            glon = ds_pt["longitude"].values[w]
            assert abs(glat - qlat) <= 10.0
            lon_diff = abs(((glon - qlon + 180.0) % 360.0) - 180.0)
            assert lon_diff <= 10.0
            for vn in ("t", "u"):
                ref_v = float(
                    ds_ref[vn]
                    .sel(time=np.datetime64(f"2024-07-01T{h:02d}:00:00"), isobaricInhPa=lv)
                    .sel(latitude=glat, longitude=glon, method="nearest")
                    .values
                )
                np.testing.assert_allclose(ds_pt[vn].values[w], ref_v, rtol=0.0, atol=0.0)
    finally:
        ds_ref.close()

    # 2. 4D moving-window box trajectory (including antimeridian wrap!)
    dlat, dlon = 12.0, 15.0
    ds_win = gribx.extract_trajectory(
        files,
        times=q_times,
        levels=q_levels,
        lats=q_lats,
        lons=q_lons,
        window=(dlat, dlon),
        dtype="float64",
    )
    assert ds_win["t"].dims == ("obs", "point")
    assert ds_win["t"].shape[0] == 4
    assert all(ds_win["n_points"].values > 0)

    # Verify every single moving-window point matches full-grid decode + box mask with max_abs = 0.0
    idx0 = gribx.GribIndex.open(str(files[0]))
    idx1 = gribx.GribIndex.open(str(files[1]))
    all_idxs = [idx0, idx1]
    for w, (h, lv, qlat, qlon) in enumerate(zip(hours, q_levels, q_lats, q_lons)):
        f_i = 0 if h in (0, 6) else 1
        gidx = all_idxs[f_i]
        n_w = int(ds_win["n_points"].values[w])
        box_poly = [
            (qlat - dlat, qlon - dlon),
            (qlat - dlat, qlon + dlon),
            (qlat + dlat, qlon + dlon),
            (qlat + dlat, qlon - dlon),
        ]
        coords = gidx.grid_coordinates(0)
        lat2d, lon2d = np.meshgrid(coords["latitudes"], coords["longitudes"], indexing="ij")
        box_mask = _ref_unwrap_and_mask(lat2d, lon2d, box_poly)
        for vn in ("t", "u"):
            for m_i, m in enumerate(gidx.metadata()):
                if m["shortName"] == vn and int(m["dataTime"]) == h * 100 and int(m["level"]) == lv:
                    full_v = gidx.decode_one(m_i, dtype="float64")
                    np.testing.assert_allclose(
                        ds_win[vn].values[w, :n_w], full_v[box_mask], rtol=0.0, atol=0.0
                    )
                    break


def test_extraction_iterator_file_offset_order_and_grid_hash_guard(tmp_path: Path) -> None:
    import gribx

    grid_a = _make_regular_ll_grid(18, 9)
    grid_b = _make_regular_ll_grid(36, 19)  # Different resolution -> different md5GridSection!

    def build_msg(grid: dict[str, Any], sn: str, level: int, seed: int) -> bytes:
        npts = int(grid["Ni"]) * int(grid["Nj"])
        return gribx.encode_grib2_message(
            _make_field(npts, seed=seed),
            {
                **grid,
                "shortName": sn,
                "typeOfLevel": "isobaricInhPa",
                "level": level,
                "dataDate": 20240703,
                "dataTime": 0,
            },
            packing="simple",
            bits_per_value=16,
        )

    f0 = tmp_path / "arch_0.grib2"
    f1 = tmp_path / "arch_1.grib2"
    f2_diff = tmp_path / "arch_2_diff_res.grib2"

    f0.write_bytes(
        b"".join([build_msg(grid_a, "t", 500, 1), build_msg(grid_a, "t", 850, 2), build_msg(grid_a, "z", 500, 3)])
    )
    f1.write_bytes(
        b"".join([build_msg(grid_a, "t", 500, 4), build_msg(grid_a, "z", 850, 5)])
    )
    f2_diff.write_bytes(build_msg(grid_b, "t", 500, 6))

    hash_a = gribx.GribIndex.open(str(f0)).grid_hash(0)
    hash_b = gribx.GribIndex.open(str(f2_diff)).grid_hash(0)
    assert hash_a != hash_b

    poly = [(-20.0, 20.0), (-20.0, 140.0), (40.0, 140.0), (40.0, 20.0)]

    # 1. Strict (file_index, msg_offset) ordering & bounded-batch streaming
    it = gribx.ExtractionIterator(
        [f0, f1],
        polygon=poly,
        filter_by_keys={"shortName": "t"},
        expected_grid_hash=hash_a.upper(),  # Case-insensitive check
        batch_size=2,
        dtype="float64",
    )
    records = list(it)
    assert len(records) == 3
    keys = [(r.file_index, r.msg_offset, r.sub_index) for r in records]
    assert keys == sorted(keys)
    assert [r.file_index for r in records] == [0, 0, 1]
    assert [r.level for r in records] == [500, 850, 500]
    assert all(r.md5_grid_section == hash_a for r in records)

    # Parity vs extract_polygon
    ds0 = gribx.extract_polygon(f0, poly, filter_by_keys={"shortName": "t"}, expected_grid_hash=hash_a)
    np.testing.assert_allclose(records[0].values, ds0["t"].sel(isobaricInhPa=500).values, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(records[1].values, ds0["t"].sel(isobaricInhPa=850).values, rtol=0.0, atol=0.0)

    # 2. md5GridSection mismatch guard fails loudly across all entry points
    with pytest.raises(gribx.GridHashMismatchError) as exc_info:
        list(
            gribx.ExtractionIterator(
                [f0, f2_diff],
                polygon=poly,
                lock_grid_hash=True,
                batch_size=2,
            )
        )
    assert isinstance(exc_info.value, ValueError)
    assert exc_info.value.expected_hash == hash_a
    assert exc_info.value.actual_hash == hash_b

    with pytest.raises(gribx.GridHashMismatchError):
        gribx.extract_polygon(f0, poly, expected_grid_hash=hash_b)

    with pytest.raises(gribx.GridHashMismatchError):
        gribx.extract_polygon([f0, f2_diff], poly)

    with pytest.raises(gribx.GridHashMismatchError):
        gribx.extract_trajectory(
            [f0, f2_diff],
            lats=[10.0, 10.0],
            lons=[40.0, 40.0],
            expected_grid_hash=hash_a,
        )

    # Low-level Rust guard also fails loudly
    idx_diff = gribx.GribIndex.open(str(f2_diff))
    with pytest.raises(ValueError, match="md5GridSection mismatch"):
        idx_diff.extract_polygon_values([0], poly, expected_grid_hash=hash_a)
    with pytest.raises(ValueError, match="md5GridSection mismatch"):
        idx_diff.decode_moving_windows([0], [[(0, 4)]], expected_grid_hash=hash_a)


def test_top_level_polytope_exports() -> None:
    import gribx

    for sym in (
        "extract_polygon",
        "extract_trajectory",
        "ExtractionIterator",
        "ExtractedRecord",
        "GridHashMismatchError",
    ):
        assert sym in gribx.__all__
        assert getattr(gribx, sym) is not None
