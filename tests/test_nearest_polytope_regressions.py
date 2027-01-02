"""Targeted regression and oracle tests for nearest-point and polytope extraction."""

from __future__ import annotations

import datetime as dt
import io
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx.nearest import nearest_points
from gribx.polytope import ExtractionIterator, extract_polygon, extract_trajectory

sys.dont_write_bytecode = True


def _make_reg_ll_msg(
    *,
    ni: int = 3,
    nj: int = 3,
    lat1: float = 10.0,
    lat2: float = -10.0,
    lon1: float = 0.0,
    lon2: float = 20.0,
    short_name: str = "t",
    data_date: int = 20240701,
    data_time: int = 1200,
    type_of_level: str = "isobaricInhPa",
    level: int = 500,
    values: np.ndarray | None = None,
    val: float = 275.0,
) -> bytes:
    di = (lon2 - lon1) / max(ni - 1, 1) if lon2 >= lon1 else (lon2 + 360.0 - lon1) / max(ni - 1, 1)
    dj = abs(lat1 - lat2) / max(nj - 1, 1)
    arr = (
        np.asarray(values, dtype=np.float64).ravel()
        if values is not None
        else np.full(ni * nj, val, dtype=np.float64)
    )
    return gribx.encode_grib2_message(
        arr,
        {
            "shortName": short_name,
            "dataDate": data_date,
            "dataTime": data_time,
            "typeOfLevel": type_of_level,
            "level": level,
            "Ni": ni,
            "Nj": nj,
            "latitudeOfFirstGridPointInDegrees": lat1,
            "latitudeOfLastGridPointInDegrees": lat2,
            "longitudeOfFirstGridPointInDegrees": lon1,
            "longitudeOfLastGridPointInDegrees": lon2,
            "iDirectionIncrementInDegrees": di,
            "jDirectionIncrementInDegrees": dj,
        },
    )


def test_polar_cap_extreme_vertex_and_horizontal_edge_prime_meridian() -> None:
    raw = _make_reg_ll_msg(
        ni=36,
        nj=19,
        lat1=90.0,
        lat2=-90.0,
        lon1=0.0,
        lon2=350.0,
        values=np.arange(36 * 19, dtype=np.float64),
    )
    idx = gribx.GribIndex.from_bytes(raw)

    # South polar cap with northernmost vertex at (-70.0, 0.0)
    poly_sp_vertex = [(-70.0, 0.0), (-80.0, 90.0), (-80.0, 180.0), (-80.0, 270.0)]
    plan_sp = idx.plan_polygon_ranges(0, poly_sp_vertex, include_coords=True)
    lats_sp = np.asarray(plan_sp["latitudes"])
    lons_sp = np.asarray(plan_sp["longitudes"])
    np.testing.assert_allclose(lons_sp[np.abs(lats_sp - (-70.0)) < 1e-6], [0.0])
    ds_sp = extract_polygon(raw, poly_sp_vertex)
    assert ds_sp["t"].size == int(plan_sp["total_points"])

    # South polar cap with horizontal edge crossing lon=0 at lat=-70.0
    poly_sp_edge = [
        (-70.0, 350.0),
        (-70.0, 10.0),
        (-80.0, 90.0),
        (-80.0, 180.0),
        (-80.0, 270.0),
    ]
    plan_sp_e = idx.plan_polygon_ranges(0, poly_sp_edge, include_coords=True)
    lons_m70 = np.sort(
        np.asarray(plan_sp_e["longitudes"])[np.abs(np.asarray(plan_sp_e["latitudes"]) - (-70.0)) < 1e-6]
    )
    np.testing.assert_allclose(lons_m70, [0.0, 10.0, 350.0])

    # North polar cap with southernmost vertex at (70.0, 0.0) and horizontal edge [350, 10]
    poly_np_vertex = [(70.0, 0.0), (80.0, 90.0), (80.0, 180.0), (80.0, 270.0)]
    plan_np = idx.plan_polygon_ranges(0, poly_np_vertex, include_coords=True)
    lons_p70 = np.asarray(plan_np["longitudes"])[np.abs(np.asarray(plan_np["latitudes"]) - 70.0) < 1e-6]
    np.testing.assert_allclose(lons_p70, [0.0])

    poly_np_edge = [
        (70.0, 350.0),
        (70.0, 10.0),
        (80.0, 90.0),
        (80.0, 180.0),
        (80.0, 270.0),
    ]
    plan_np_e = idx.plan_polygon_ranges(0, poly_np_edge, include_coords=True)
    lons_p70_e = np.sort(
        np.asarray(plan_np_e["longitudes"])[np.abs(np.asarray(plan_np_e["latitudes"]) - 70.0) < 1e-6]
    )
    np.testing.assert_allclose(lons_p70_e, [0.0, 10.0, 350.0])


def test_extract_trajectory_pre_1970_and_mixed_none_epochs() -> None:
    raw = (
        _make_reg_ll_msg(data_date=19400101, data_time=0, val=10.0)
        + _make_reg_ll_msg(data_date=19650701, data_time=1200, val=100.0)
        + _make_reg_ll_msg(data_date=19650702, data_time=1200, val=200.0)
        + _make_reg_ll_msg(data_date=19691231, data_time=2359, val=300.0)
        + _make_reg_ll_msg(data_date=19700101, data_time=100, val=400.0)
    )

    # Exact pre-1970 & post-1970 matching
    query_times = [
        "1940-01-01T00:00:00",
        "1965-07-02T12:00:00",
        "1969-12-31T23:59:00",
        "1970-01-01T01:00:00",
    ]
    ds = extract_trajectory(
        raw,
        times=query_times,
        lats=[0.0] * 4,
        lons=[10.0] * 4,
    )
    np.testing.assert_allclose(ds["t"].values, [10.0, 200.0, 300.0, 400.0])
    expected_dt = np.array(query_times, dtype="datetime64[ns]")
    np.testing.assert_array_equal(ds["time"].values, expected_dt)

    # Also verify exact epoch 0 (1970-01-01T00:00:00) matching
    raw_ep0 = _make_reg_ll_msg(data_date=19691231, data_time=2359, val=300.0) + _make_reg_ll_msg(
        data_date=19700101, data_time=0, val=400.0
    )
    ds_ep0 = extract_trajectory(
        raw_ep0,
        times=["1970-01-01T00:00:00"],
        lats=[0.0],
        lons=[10.0],
    )
    np.testing.assert_allclose(ds_ep0["t"].values, [400.0])
    assert ds_ep0["time"].values[0] == np.datetime64("1970-01-01T00:00:00", "ns")

    # Epoch -1 (1969-12-31T23:59:59Z) must not collide with None under decode_times=True or False
    ds_m1 = extract_trajectory(
        raw,
        times=[-1, None, "1965-07-02T12:00:00"],
        lats=[0.0, 0.0, 0.0],
        lons=[10.0, 10.0, 10.0],
        time_tolerance=dt.timedelta(minutes=2),
        decode_times=True,
    )
    assert ds_m1["time"].values[0] == np.datetime64("1969-12-31T23:59:59", "ns")
    assert np.isnat(ds_m1["time"].values[1])
    assert ds_m1["time"].values[2] == np.datetime64("1965-07-02T12:00:00", "ns")
    np.testing.assert_allclose(ds_m1["t"].values, [300.0, 10.0, 200.0])

    ds_raw_time = extract_trajectory(
        raw,
        times=[-1, None, "1965-07-02T12:00:00"],
        lats=[0.0, 0.0, 0.0],
        lons=[10.0, 10.0, 10.0],
        time_tolerance=dt.timedelta(minutes=2),
        decode_times=False,
    )
    assert ds_raw_time["time"].dtype == np.float64
    assert ds_raw_time["time"].values[0] == -1.0
    assert np.isnan(ds_raw_time["time"].values[1])
    assert ds_raw_time["time"].values[2] < 0.0

    # All-present negative epochs preserve int64 when decode_times=False
    ds_all_int = extract_trajectory(
        raw,
        times=["1940-01-01T00:00:00", "1965-07-02T12:00:00"],
        lats=[0.0, 0.0],
        lons=[10.0, 10.0],
        decode_times=False,
    )
    assert ds_all_int["time"].dtype == np.int64
    assert np.all(ds_all_int["time"].values < 0)

    # time_tolerance matching on negative epochs
    ds_tol = extract_trajectory(
        raw,
        times=["1965-07-02T06:00:00"],
        lats=[0.0],
        lons=[10.0],
        time_tolerance=dt.timedelta(hours=12),
    )
    assert float(ds_tol["t"].values[0]) in (100.0, 200.0)
    ds_tol_close = extract_trajectory(
        raw,
        times=["1965-07-02T10:00:00"],
        lats=[0.0],
        lons=[10.0],
        time_tolerance=dt.timedelta(hours=12),
    )
    np.testing.assert_allclose(ds_tol_close["t"].values, [200.0])


def test_polytope_filter_by_keys_source_parity(tmp_path: Path) -> None:
    msg_t500 = _make_reg_ll_msg(short_name="t", type_of_level="isobaricInhPa", level=500, val=250.0)
    msg_u500 = _make_reg_ll_msg(short_name="u", type_of_level="isobaricInhPa", level=500, val=15.0)
    msg_t850 = _make_reg_ll_msg(short_name="t", type_of_level="isobaricInhPa", level=850, val=280.0)
    msg_z_sfc = _make_reg_ll_msg(short_name="z", type_of_level="surface", level=0, val=100.0)
    raw = msg_t500 + msg_u500 + msg_t850 + msg_z_sfc

    grib_path = tmp_path / "sample.grib2"
    grib_path.write_bytes(raw)
    gidx = gribx.GribIndex.from_bytes(raw)

    filter_cases: list[tuple[dict[str, Any], int, set[str]]] = [
        ({"level": 500}, 2, {"t", "u"}),
        ({"level": 500.0}, 2, {"t", "u"}),
        ({"shortName": ["t", "u"]}, 3, {"t", "u"}),
        ({"typeOfLevel": "isobaricInhPa", "level": [500, 850]}, 3, {"t", "u"}),
        ({"typeOfLevel": "isobaricInhPa", "level": {500, 850}}, 3, {"t", "u"}),
        ({"level:int": 500}, 2, {"t", "u"}),
        ({"level": slice(500, 850)}, 3, {"t", "u"}),
        ({"shortName": re.compile(r"^[tu]$")}, 3, {"t", "u"}),
        ({"level": lambda v: int(v) >= 500}, 3, {"t", "u"}),
        ({"level": range(500, 900, 350)}, 3, {"t", "u"}),
        ({"bitmapPresent": False}, 4, {"t", "u", "z"}),
        ({"shortName": "t", "level": slice(500, 850)}, 2, {"t"}),
    ]

    for fbk, expected_count, expected_vars in filter_cases:
        source_variants: list[Any] = [
            str(grib_path),
            grib_path,
            gidx,
            raw,
            io.BytesIO(raw),
            [msg_t500 + msg_u500, msg_t850 + msg_z_sfc],
        ]
        for src in source_variants:
            recs = list(
                ExtractionIterator(
                    src,
                    points=([0.0], [10.0]),
                    filter_by_keys=fbk,
                )
            )
            assert len(recs) == expected_count, f"src={type(src).__name__} fbk={fbk}"
            assert {r.short_name for r in recs} == expected_vars

            ds = extract_trajectory(
                src if not isinstance(src, io.BytesIO) else io.BytesIO(raw),
                lats=[0.0],
                lons=[10.0],
                filter_by_keys=fbk,
            )
            assert set(ds.data_vars) == expected_vars


def test_nearest_points_space_view_filters_off_disk_nan() -> None:
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", "space_view")
        eccodes.codes_set(gid, "Nx", 5)
        eccodes.codes_set(gid, "Ny", 5)
        eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", 9.5)
        eccodes.codes_set(gid, "dx", 3)
        eccodes.codes_set(gid, "dy", 3)
        eccodes.codes_set(gid, "XpInGridLengths", 2.0)
        eccodes.codes_set(gid, "YpInGridLengths", 2.0)
        eccodes.codes_set(gid, "NrInRadiusOfEarth", 6.6107)
        eccodes.codes_set_values(gid, np.arange(25, dtype=np.float64))
        raw = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    idx = gribx.GribIndex.from_bytes(raw)
    coords = idx.grid_coordinates(0)
    lats = np.asarray(coords["latitudes"], dtype=np.float64)
    lons = np.asarray(coords["longitudes"], dtype=np.float64)
    on_disk = np.isfinite(lats) & np.isfinite(lons)
    on_disk_count = int(np.sum(on_disk))
    assert 0 < on_disk_count < 25

    pts = idx.nearest_points(0.0, 9.5, k=12, index=0)
    assert len(pts) == on_disk_count
    assert all(math.isfinite(p["lat"]) and math.isfinite(p["lon"]) for p in pts)
    assert all(math.isfinite(p["distance_km"]) and math.isfinite(p["bearing_deg"]) for p in pts)

    # All on-disk masked out -> empty list
    masked_all = idx.nearest_points(0.0, 9.5, k=4, index=0, lsm=(~on_disk).ravel())
    assert masked_all == []

    # SelfValues on space_view with k > on_disk_count
    pts_self = idx.nearest_points(0.0, 9.5, k=12, index=0, lsm=True)
    assert 0 < len(pts_self) <= on_disk_count
    assert all(math.isfinite(p["lat"]) and math.isfinite(p["lon"]) for p in pts_self)

    # nearest_point returns valid finite on-disk point
    p_idx, p_lat, p_lon = idx.nearest_point(0, 0.0, 9.5)
    assert on_disk.ravel()[p_idx]
    assert math.isfinite(p_lat) and math.isfinite(p_lon)

    # All-off-disk space_view crop must raise instead of returning NaN
    gid_off = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid_off, "gridType", "space_view")
        eccodes.codes_set(gid_off, "Nx", 5)
        eccodes.codes_set(gid_off, "Ny", 5)
        eccodes.codes_set(gid_off, "latitudeOfSubSatellitePointInDegrees", 0.0)
        eccodes.codes_set(gid_off, "longitudeOfSubSatellitePointInDegrees", 9.5)
        eccodes.codes_set(gid_off, "dx", 3)
        eccodes.codes_set(gid_off, "dy", 3)
        eccodes.codes_set(gid_off, "XpInGridLengths", 100.0)
        eccodes.codes_set(gid_off, "YpInGridLengths", 100.0)
        eccodes.codes_set(gid_off, "NrInRadiusOfEarth", 6.6107)
        eccodes.codes_set_values(gid_off, np.arange(25, dtype=np.float64))
        raw_off = eccodes.codes_get_message(gid_off)
    finally:
        eccodes.codes_release(gid_off)

    idx_off = gribx.GribIndex.from_bytes(raw_off)
    assert idx_off.nearest_points(0.0, 9.5, k=4, index=0) == []
    with pytest.raises(ValueError, match="finite"):
        idx_off.nearest_point(0, 0.0, 9.5)


def test_nearest_points_self_lsm_pole_row_matches_boolean_mask() -> None:
    ni, nj = 144, 2
    for sl in (slice(39, 55), slice(71, 73)):
        vals = np.zeros((nj, ni), dtype=np.float64)
        vals[0, sl] = 1.0
        raw = _make_reg_ll_msg(
            ni=ni,
            nj=nj,
            lat1=90.0,
            lat2=-85.0,
            lon1=0.0,
            lon2=357.5,
            short_name="lsm",
            type_of_level="surface",
            level=0,
            values=vals,
        )
        pts_self = nearest_points(raw, 5.0, 180.0, k=4, lsm=True)
        pts_mask = nearest_points(raw, 5.0, 180.0, k=4, lsm=(vals.ravel() >= 0.5))
        assert [p["index"] for p in pts_self] == [p["index"] for p in pts_mask]
        assert len({p["index"] for p in pts_self}) == len(pts_self)
        for a, b in zip(pts_self, pts_mask):
            assert a["lat"] == b["lat"]
            assert a["lon"] == b["lon"]
            assert a["distance_km"] == b["distance_km"]


def test_healpix_corrupt_nside_rejected_cleanly() -> None:
    nside = 4
    raw = bytearray(
        gribx.encode_grib2_message(
            np.zeros(12 * nside * nside, dtype=np.float64),
            {
                "gridType": "healpix",
                "Nside": nside,
                "orderingConvention": "ring",
                "longitudeOfFirstGridPointInDegrees": 45.0,
                "shortName": "t",
            },
        )
    )
    # Locate Section 3 (section number byte == 3) and overwrite Nside (bytes 31..35) with 1_239_850_263
    pos = 16
    while pos + 5 < len(raw):
        sec_len = int.from_bytes(raw[pos : pos + 4], "big")
        sec_num = raw[pos + 4]
        if sec_num == 3:
            raw[pos + 31 : pos + 35] = (1_239_850_263).to_bytes(4, "big")
            break
        pos += sec_len
    idx = gribx.GribIndex.from_bytes(bytes(raw))
    with pytest.raises((ValueError, RuntimeError)):
        idx.nearest_points(0.0, 45.0, k=1, index=0)
    with pytest.raises((ValueError, RuntimeError)):
        idx.nearest_point(0, 0.0, 45.0)
    with pytest.raises((ValueError, RuntimeError)):
        idx.plan_bbox_ranges(0, -10.0, 10.0, 0.0, 20.0)
