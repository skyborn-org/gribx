"""Regression tests for hypercube extra_coords, filtered pickle/Dask, jPointsAreConsecutive, mfdataset, and FieldList."""

from __future__ import annotations

import math
import pickle
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx.compact import decode_masked
from gribx.fieldlist import _infer_shape_from_meta

sys.dont_write_bytecode = True


def _mk_regular_ll_msg(
    *,
    short_name: str = "t",
    param_id: int = 130,
    level: int = 500,
    type_of_level: str = "isobaricInhPa",
    data_date: int = 20240601,
    data_time: int = 0,
    ni: int = 3,
    nj: int = 2,
    j_consecutive: int = 0,
    values: np.ndarray | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> bytes:
    if values is None:
        values = np.full((nj, ni), float(level), dtype=np.float32)
    meta: dict[str, Any] = {
        "shortName": short_name,
        "paramId": param_id,
        "level": level,
        "typeOfLevel": type_of_level,
        "dataDate": data_date,
        "dataTime": data_time,
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 10.0 * (ni - 1),
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0 / max(nj - 1, 1),
        "jPointsAreConsecutive": j_consecutive,
    }
    if extra_meta:
        meta.update(extra_meta)
    return gribx.encode_grib2_message(values, meta, packing="simple", bits_per_value=16)


def _synth_section3_grib2(gdt: int, values: np.ndarray, *, j_consecutive: int = 0) -> bytes:
    """Synthesize a minimal GRIB2 message with GDT 3.1000 (cross_section) or 3.1100 (Hovmoller)."""
    scan_byte = 0x20 if j_consecutive else 0x00
    if gdt == 1000:
        nh, nv = 4, 3
        sec3 = bytearray(66)
        struct.pack_into(">IBBI", sec3, 0, len(sec3), 3, 0, nh * nv)
        sec3[10] = 0
        sec3[11] = 0
        struct.pack_into(">H", sec3, 12, 1000)
        sec3[14] = 6  # spherical earth
        struct.pack_into(">I", sec3, 30, nh)
        struct.pack_into(">II", sec3, 34, 0, 0xFFFFFFFF)
        struct.pack_into(">iI", sec3, 42, 10_000_000, 20_000_000)
        sec3[50] = scan_byte
        struct.pack_into(">iI", sec3, 51, 40_000_000, 50_000_000)
        sec3[59] = 1
        struct.pack_into(">HBBH", sec3, 60, nv, 100, 0, 0)
    elif gdt == 1100:
        nh, nt = 4, 3
        sec3 = bytearray(83)
        struct.pack_into(">IBBI", sec3, 0, len(sec3), 3, 0, nh * nt)
        sec3[10] = 0
        sec3[11] = 0
        struct.pack_into(">H", sec3, 12, 1100)
        sec3[14] = 6
        struct.pack_into(">BI", sec3, 30, 0, nh)
        struct.pack_into(">II", sec3, 35, 0, 0xFFFFFFFF)
        struct.pack_into(">iI", sec3, 43, 10_000_000, 20_000_000)
        sec3[51] = scan_byte
        struct.pack_into(">iI", sec3, 52, 10_000_000, 50_000_000)
        sec3[60] = 1
        struct.pack_into(">IBiBBiHBBBBB", sec3, 61, nt, 1, 0, 0, 1, 1, 2024, 5, 1, 0, 0, 0)
    else:
        raise ValueError(f"unsupported GDT {gdt}")

    sec1 = bytearray(21)
    struct.pack_into(">IBHB", sec1, 0, 21, 1, 98, 0)
    sec1[7] = 2
    struct.pack_into(">HBBBBB", sec1, 12, 2024, 5, 1, 0, 0, 0)
    sec1[19] = 0
    sec1[20] = 1

    sec4 = bytearray(34)
    struct.pack_into(">IBHH", sec4, 0, 34, 4, 0, 0)
    sec4[9] = 0  # temperature
    sec4[10] = 0
    sec4[22] = 100
    struct.pack_into(">i", sec4, 24, 50000)

    vals_f32 = np.asarray(values, dtype=">f4")
    sec5 = struct.pack(">IBIHB", 12, 5, len(values), 4, 1)

    sec6 = struct.pack(">IBB", 6, 6, 255)
    sec7 = bytearray(5 + vals_f32.nbytes)
    struct.pack_into(">IB", sec7, 0, len(sec7), 7)
    sec7[5:] = vals_f32.tobytes()

    body = bytes(sec1) + bytes(sec3) + bytes(sec4) + bytes(sec5) + sec6 + bytes(sec7)
    sec0 = struct.pack(">4sHBBQ", b"GRIB", 0, 0, 2, 16 + len(body) + 4)
    return sec0 + body + b"7777"


def test_extra_coords_non_squeezed_dim_preserves_data_and_sorted_order() -> None:
    """Issue #86: extra_coords on non-squeezed dims must not NaN-wipe data or misalign order."""
    # Ascending pressure levels in file -> canonical descending order [1000, 850, 500]
    raw = b"".join(
        [
            _mk_regular_ll_msg(
                level=500,
                values=np.full((2, 3), 500.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 5},
            ),
            _mk_regular_ll_msg(
                level=850,
                values=np.full((2, 3), 850.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 8},
            ),
            _mk_regular_ll_msg(
                level=1000,
                values=np.full((2, 3), 1000.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 10},
            ),
        ]
    )

    ds_base = gribx.open_dataset(raw)
    ds_extra = gribx.open_dataset(
        raw,
        backend_kwargs={"extra_coords": {"generatingProcessIdentifier": "isobaricInhPa"}},
    )
    assert ds_extra["isobaricInhPa"].values.tolist() == [1000.0, 850.0, 500.0]
    assert ds_extra["generatingProcessIdentifier"].dims == ("isobaricInhPa",)
    assert ds_extra["generatingProcessIdentifier"].values.tolist() == [10, 8, 5]
    assert np.array_equal(ds_extra["t"].values, ds_base["t"].values, equal_nan=True)

    # Also test via open_datasets (which sets squeeze=False internally) and squeezed dim
    ds_list = gribx.open_datasets(
        raw,
        backend_kwargs={
            "extra_coords": {
                "generatingProcessIdentifier": "isobaricInhPa",
                "centre": "time",
            }
        },
    )
    assert len(ds_list) == 1
    assert ds_list[0]["generatingProcessIdentifier"].values.tolist() == [10, 8, 5]
    assert np.array_equal(ds_list[0]["t"].values, ds_base["t"].values, equal_nan=True)

    # Unsorted time dimension
    raw_unsorted_time = b"".join(
        [
            _mk_regular_ll_msg(
                data_date=20240603,
                values=np.full((2, 3), 3.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 30},
            ),
            _mk_regular_ll_msg(
                data_date=20240601,
                values=np.full((2, 3), 1.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 10},
            ),
            _mk_regular_ll_msg(
                data_date=20240602,
                values=np.full((2, 3), 2.0, dtype=np.float32),
                extra_meta={"generatingProcessIdentifier": 20},
            ),
        ]
    )
    ds_t_base = gribx.open_dataset(raw_unsorted_time)
    ds_t = gribx.open_dataset(
        raw_unsorted_time,
        backend_kwargs={"extra_coords": {"generatingProcessIdentifier": "time"}},
    )
    assert ds_t["generatingProcessIdentifier"].dims == ("time",)
    assert ds_t["generatingProcessIdentifier"].values.tolist() == [10, 20, 30]
    assert np.array_equal(ds_t["t"].values, ds_t_base["t"].values, equal_nan=True)


def _build_filtered_pickle_fixtures(tmp_path: Path) -> tuple[Path, bytes, bytes]:
    u500 = _mk_regular_ll_msg(
        short_name="u", param_id=131, level=500, values=np.full((2, 3), 10.0, dtype=np.float32)
    )
    v500 = _mk_regular_ll_msg(
        short_name="v", param_id=132, level=500, values=np.full((2, 3), 20.0, dtype=np.float32)
    )
    u850 = _mk_regular_ll_msg(
        short_name="u", param_id=131, level=850, values=np.full((2, 3), 30.0, dtype=np.float32)
    )
    v850 = _mk_regular_ll_msg(
        short_name="v", param_id=132, level=850, values=np.full((2, 3), 40.0, dtype=np.float32)
    )
    t500 = _mk_regular_ll_msg(
        short_name="t", param_id=130, level=500, values=np.full((2, 3), 273.0, dtype=np.float32)
    )
    path = tmp_path / "uv.grib2"
    path.write_bytes(u500 + v500 + u850 + v850)
    b0 = gribx.bundle_grib2_messages([u500, v500])
    b1 = gribx.bundle_grib2_messages([u850, v850])
    b3 = gribx.bundle_grib2_messages([u500, v500, t500])
    return path, b0 + b1, b3


def _assert_filtered_pickle_roundtrip(
    tmp_path: Path,
    *,
    chunks: Any,
    distributed_protocol: Any = None,
) -> None:
    path, raw_bundled, b3 = _build_filtered_pickle_fixtures(tmp_path)

    # 1. open_datasets(..., filter_by_keys=...)
    ds_list = gribx.open_datasets(
        path,
        backend_kwargs={"filter_by_keys": {"shortName": "v"}},
        chunks=chunks,
    )
    assert len(ds_list) == 1
    ds_v = ds_list[0]
    rt_pickle = pickle.loads(pickle.dumps(ds_v))
    expected_v = ds_v["v"].compute().values if chunks is not None else ds_v["v"].values
    assert expected_v[:, 0, 0].tolist() == [40.0, 20.0]
    rt_v_vals = rt_pickle["v"].compute().values if chunks is not None else rt_pickle["v"].values
    assert np.array_equal(rt_v_vals, expected_v, equal_nan=True)

    if distributed_protocol is not None:
        frames = distributed_protocol.serialize(ds_v)
        rt_dist = distributed_protocol.deserialize(*frames)
        assert np.array_equal(rt_dist["v"].compute().values, expected_v, equal_nan=True)

    # 2. open_fieldlist(path, filter_by_keys=...).to_xarray(...) and .to_datasets(...)
    fl_v = gribx.open_fieldlist(path, filter_by_keys={"shortName": "v"})
    ds_fl = fl_v.to_xarray(chunks=chunks)
    rt_fl = pickle.loads(pickle.dumps(ds_fl))
    rt_fl_vals = rt_fl["v"].compute().values if chunks is not None else rt_fl["v"].values
    assert np.array_equal(rt_fl_vals, expected_v, equal_nan=True)
    if distributed_protocol is not None:
        rt_fl_dist = distributed_protocol.deserialize(*distributed_protocol.serialize(ds_fl))
        assert np.array_equal(rt_fl_dist["v"].compute().values, expected_v, equal_nan=True)

    ds_fl_list = fl_v.to_datasets(chunks=chunks)
    assert len(ds_fl_list) == 1
    rt_fl_ds = pickle.loads(pickle.dumps(ds_fl_list[0]))
    rt_fl_ds_vals = rt_fl_ds["v"].compute().values if chunks is not None else rt_fl_ds["v"].values
    assert np.array_equal(rt_fl_ds_vals, expected_v, equal_nan=True)

    # 3. Bundled multi-field in-memory GRIB2 with filter_by_keys (Cases A, B, C)
    for sn, exp_vals in (("u", [30.0, 10.0]), ("v", [40.0, 20.0])):
        ds_mem = gribx.open_dataset(raw_bundled, filter_by_keys={"shortName": sn}, chunks=chunks)
        rt_mem = pickle.loads(pickle.dumps(ds_mem))
        ref = ds_mem[sn].compute().values if chunks is not None else ds_mem[sn].values
        assert ref[:, 0, 0].tolist() == exp_vals
        rt_mem_vals = rt_mem[sn].compute().values if chunks is not None else rt_mem[sn].values
        assert np.array_equal(rt_mem_vals, ref, equal_nan=True)
        if distributed_protocol is not None:
            rt_mem_dist = distributed_protocol.deserialize(*distributed_protocol.serialize(ds_mem))
            assert np.array_equal(rt_mem_dist[sn].compute().values, ref, equal_nan=True)

    ds_t = gribx.open_dataset(b3, filter_by_keys={"shortName": "t"}, chunks=chunks)
    rt_t = pickle.loads(pickle.dumps(ds_t))
    ref_t = ds_t["t"].compute().values if chunks is not None else ds_t["t"].values
    rt_t_vals = rt_t["t"].compute().values if chunks is not None else rt_t["t"].values
    assert np.array_equal(rt_t_vals, ref_t, equal_nan=True)


def test_filtered_pickle_roundtrip_unchunked(tmp_path: Path) -> None:
    """Issue #87: filtered open_datasets, open_fieldlist, and bundled memory GRIB2 pickle without dask."""
    _assert_filtered_pickle_roundtrip(tmp_path, chunks=None)


def test_filtered_pickle_and_distributed_roundtrip_file_fieldlist_and_bundled_memory(
    tmp_path: Path,
) -> None:
    """Issue #87: filtered open_datasets, open_fieldlist, and bundled memory GRIB2 with dask chunks."""
    pytest.importorskip("dask")
    try:
        distributed_protocol: Any = __import__("distributed.protocol", fromlist=["serialize"])
    except ImportError:
        distributed_protocol = None
    _assert_filtered_pickle_roundtrip(tmp_path, chunks={}, distributed_protocol=distributed_protocol)


@pytest.mark.parametrize("grid_type", ["regular_ll", "regular_gg", "rotated_ll"])
def test_j_points_are_consecutive_alignment_and_eccodes_parity(grid_type: str) -> None:
    """Issue #88: jPointsAreConsecutive == 1 must align coords and values across all entry points."""
    ni, nj = 4, 3
    vals_flat = np.arange(ni * nj, dtype=np.float64)
    base: dict[str, Any] = {
        "shortName": "t",
        "paramId": 130,
        "level": 500,
        "typeOfLevel": "isobaricInhPa",
        "Ni": ni,
        "Nj": nj,
        "jPointsAreConsecutive": 1,
    }
    if grid_type == "regular_ll":
        base.update(
            {
                "gridType": "regular_ll",
                "latitudeOfFirstGridPointInDegrees": 20.0,
                "latitudeOfLastGridPointInDegrees": 0.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 30.0,
                "iDirectionIncrementInDegrees": 10.0,
                "jDirectionIncrementInDegrees": 10.0,
            }
        )
    elif grid_type == "regular_gg":
        lat0 = math.degrees(math.asin(math.sqrt((15.0 + math.sqrt(120.0)) / 35.0)))
        lat2 = -math.degrees(math.asin(math.sqrt((15.0 - math.sqrt(120.0)) / 35.0)))
        base.update(
            {
                "gridType": "regular_gg",
                "N": 2,
                "latitudeOfFirstGridPointInDegrees": lat0,
                "latitudeOfLastGridPointInDegrees": lat2,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 30.0,
                "iDirectionIncrementInDegrees": 10.0,
            }
        )
    else:
        base.update(
            {
                "gridType": "rotated_ll",
                "latitudeOfFirstGridPointInDegrees": 20.0,
                "latitudeOfLastGridPointInDegrees": 0.0,
                "longitudeOfFirstGridPointInDegrees": 0.0,
                "longitudeOfLastGridPointInDegrees": 30.0,
                "iDirectionIncrementInDegrees": 10.0,
                "jDirectionIncrementInDegrees": 10.0,
                "latitudeOfSouthernPoleInDegrees": -30.0,
                "longitudeOfSouthernPoleInDegrees": 10.0,
            }
        )

    raw = gribx.encode_grib2_message(vals_flat, base, packing="simple", bits_per_value=16)

    # 1. GribIndex.grid_coordinates
    idx = gribx.GribIndex.from_bytes(raw)
    gc = idx.grid_coordinates(0)

    # 2. Field.to_numpy & Field.latlons & decode_masked(reshape=True)
    fl = gribx.open_fieldlist(raw)
    f = fl[0]
    assert f.shape == (ni, nj)
    f_vals = f.to_numpy(dtype="float64")
    f_lats, f_lons = f.latlons()
    assert f_vals.shape == (ni, nj)
    assert f_lats.shape == (ni, nj)
    assert f_lons.shape == (ni, nj)
    np.testing.assert_array_equal(f_vals, vals_flat.reshape(ni, nj))

    masked = decode_masked(raw, dtype="float64", reshape=True)
    assert masked.shape == (ni, nj)
    np.testing.assert_array_equal(masked.data, vals_flat.reshape(ni, nj))

    # 3. open_dataset (with and without geography CF encoding)
    ds = gribx.open_dataset(raw)
    if grid_type in ("regular_ll", "regular_gg"):
        assert ds["t"].dims == ("longitude", "latitude")
        assert ds["t"].shape == (ni, nj)
        lat2d = np.broadcast_to(ds["latitude"].values[None, :], (ni, nj))
        lon2d = np.broadcast_to(ds["longitude"].values[:, None], (ni, nj))
        # GribJump regional 2D subset check
        sub = ds["t"].isel(longitude=slice(1, 3), latitude=slice(1, 3)).values
        np.testing.assert_array_equal(sub, vals_flat.reshape(ni, nj)[1:3, 1:3])
    else:
        assert ds["t"].dims == ("x", "y")
        assert ds["t"].shape == (ni, nj)
        assert gc["latitudes"].shape == (ni, nj)
        assert gc["longitudes"].shape == (ni, nj)
        np.testing.assert_allclose(ds["latitude"].values, gc["latitudes"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(ds["longitude"].values, gc["longitudes"], rtol=0.0, atol=0.0)
        lat2d = ds["latitude"].values
        lon2d = ds["longitude"].values

    np.testing.assert_array_equal(ds["t"].values, vals_flat.reshape(ni, nj))
    np.testing.assert_allclose(f_lats, lat2d, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(f_lons, lon2d, rtol=0.0, atol=0.0)

    # Without geography CF encoding
    ds_no_geo = gribx.open_dataset(raw, backend_kwargs={"encode_cf": ("parameter", "time", "vertical")})
    assert ds_no_geo["t"].dims == ("values",)
    np.testing.assert_allclose(ds_no_geo["latitude"].values, lat2d.ravel(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(ds_no_geo["longitude"].values, lon2d.ravel(), rtol=0.0, atol=0.0)

    # 4. extract_points at an asymmetric interior point (i=2, j=1)
    target_lat = float(lat2d[2, 1])
    target_lon = float(lon2d[2, 1])
    pt_ds = gribx.extract_points(raw, [target_lat], [target_lon])
    assert float(pt_ds["t"].values[0]) == pytest.approx(float(vals_flat.reshape(ni, nj)[2, 1]))
    assert float(pt_ds["latitude"].values[0]) == pytest.approx(target_lat, abs=1e-6)
    assert float(pt_ds["longitude"].values[0]) == pytest.approx(target_lon, abs=1e-6)

    # 5. Optional ecCodes oracle parity when eccodes is installed
    # Note: ecCodes's regular_gg geoiterator ignores jPointsAreConsecutive=1 in codes_grib_get_data,
    # so cross-check regular_gg against jPointsAreConsecutive=0 transposition and ecCodes on regular_ll/rotated_ll.
    if grid_type == "regular_gg":
        raw_j0 = gribx.encode_grib2_message(
            np.ascontiguousarray(vals_flat.reshape(ni, nj).T),
            {**base, "jPointsAreConsecutive": 0},
            packing="simple",
            bits_per_value=16,
        )
        ds_j0 = gribx.open_dataset(raw_j0)
        assert ds_j0["t"].dims == ("latitude", "longitude")
        np.testing.assert_allclose(ds["t"].values, ds_j0["t"].values.T, rtol=0.0, atol=0.0)
        return

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        ec_data = eccodes.codes_grib_get_data(gid)
    finally:
        eccodes.codes_release(gid)

    ec_map = {
        (round(float(pt["lat"]), 5), round(float(pt["lon"]) % 360.0, 5)): float(pt["value"]) for pt in ec_data
    }
    gx_map = {
        (round(float(la), 5), round(float(lo) % 360.0, 5)): float(v)
        for la, lo, v in zip(lat2d.ravel(), lon2d.ravel(), ds["t"].values.ravel())
    }
    assert set(gx_map) == set(ec_map)
    for k in ec_map:
        assert gx_map[k] == ec_map[k]


def test_open_mfdataset_preserves_preprocess_indexers_and_non_concat_vars(tmp_path: Path) -> None:
    """Issue #89: open_mfdataset must preserve LazilyIndexedArray indexers and not drop files 1..N-1."""
    p1 = tmp_path / "d1.grib2"
    p2 = tmp_path / "d2.grib2"
    v1 = np.array([[100.0, 101.0], [200.0, 201.0]], dtype=np.float32)
    v2 = np.array([[110.0, 111.0], [210.0, 211.0]], dtype=np.float32)
    p1.write_bytes(_mk_regular_ll_msg(ni=2, nj=2, data_date=20240101, values=v1))
    p2.write_bytes(_mk_regular_ll_msg(ni=2, nj=2, data_date=20240102, values=v2))

    # 1. sortby("latitude") in preprocess
    ds_mf = gribx.open_mfdataset(
        [p1, p2],
        combine="nested",
        concat_dim="time",
        preprocess=lambda d: d.squeeze("time", drop=True).expand_dims("time").sortby("latitude"),
    )
    ds_ref = xr.concat(
        [gribx.open_dataset(p).expand_dims("time").sortby("latitude") for p in (p1, p2)],
        dim="time",
    )
    assert ds_mf["latitude"].values.tolist() == [0.0, 10.0]
    assert np.array_equal(ds_mf["t"].values, ds_ref["t"].values, equal_nan=True)
    assert ds_mf["t"].sel(latitude=0.0).values[:, 0].tolist() == [200.0, 210.0]

    # 2. Shape-changing isel in preprocess + by_coords
    ds_isel = gribx.open_mfdataset(
        [p1, p2],
        combine="by_coords",
        backend_kwargs={"squeeze": False},
        preprocess=lambda d: d.isel(latitude=slice(0, 1)),
    )
    ds_isel_ref = xr.combine_by_coords(
        [
            gribx.open_dataset(p, backend_kwargs={"squeeze": False}).isel(latitude=slice(0, 1))
            for p in (p1, p2)
        ],
        combine_attrs="override",
    )
    assert np.array_equal(ds_isel["t"].values, ds_isel_ref["t"].values, equal_nan=True)

    # 3. Non-concat-dim variable (time squeezed to scalar coord) must stack all files
    ds_new_dim = gribx.open_mfdataset(
        [p1, p2],
        combine="nested",
        concat_dim="time",
        backend_kwargs={"time_dims": (), "read_keys": ["dataDate"]},
        preprocess=lambda d: d.assign_coords(time=np.int64(d["t"].attrs["GRIB_dataDate"])),
    )
    ds_new_dim_ref = xr.combine_nested(
        [
            gribx.open_dataset(p, backend_kwargs={"time_dims": (), "read_keys": ["dataDate"]}).assign_coords(
                time=np.int64(
                    gribx.open_dataset(p, backend_kwargs={"time_dims": (), "read_keys": ["dataDate"]})[
                        "t"
                    ].attrs["GRIB_dataDate"]
                )
            )
            for p in (p1, p2)
        ],
        concat_dim="time",
        combine_attrs="override",
    )
    assert ds_new_dim["t"].shape == (2, 2, 2)
    assert np.array_equal(ds_new_dim["t"].values, ds_new_dim_ref["t"].values, equal_nan=True)
    assert ds_new_dim["t"].values[1, 0, 0] == 110.0


def test_fieldlist_single_file_filter_no_leak_and_section_grid_shapes(tmp_path: Path) -> None:
    """Issue #90: single-file filter_by_keys must not leak in to_grib/to_xarray/to_datasets, and cross_section/Hovmoller shapes must align."""
    u_msg = _mk_regular_ll_msg(short_name="u", param_id=131, values=np.full((2, 3), 10.0, dtype=np.float32))
    v_msg = _mk_regular_ll_msg(short_name="v", param_id=132, values=np.full((2, 3), 20.0, dtype=np.float32))
    src = tmp_path / "uv.grib2"
    out = tmp_path / "v_only.grib2"
    src.write_bytes(u_msg + v_msg)

    fl = gribx.open_fieldlist(src, filter_by_keys={"shortName": "v"})
    assert len(fl) == 1

    fl.to_grib(out, packing="simple")
    assert [m["shortName"] for m in gribx.GribIndex.open(str(out)).metadata()] == ["v"]

    ds_xr = fl.to_xarray(read_keys=["pv"])
    assert list(ds_xr.data_vars) == ["v"]

    ds_list = fl.to_datasets(read_keys=["pv"])
    assert [list(d.data_vars) for d in ds_list] == [["v"]]

    # _infer_shape_from_meta for cross_section and Hovmoller (with and without Nj)
    assert _infer_shape_from_meta(
        {
            "gridType": "cross_section",
            "numberOfHorizontalPoints": 10,
            "numberOfVerticalPoints": 5,
            "numberOfPoints": 50,
            "jPointsAreConsecutive": 0,
        }
    ) == (5, 10)
    assert _infer_shape_from_meta(
        {
            "gridType": "cross_section",
            "numberOfHorizontalPoints": 10,
            "numberOfVerticalPoints": 5,
            "Nj": 5,
            "numberOfPoints": 50,
            "jPointsAreConsecutive": 1,
        }
    ) == (10, 5)
    assert _infer_shape_from_meta(
        {
            "gridType": "Hovmoller",
            "numberOfHorizontalPoints": 8,
            "numberOfTimeSteps": 4,
            "numberOfPoints": 32,
            "jPointsAreConsecutive": 0,
        }
    ) == (4, 8)
    assert _infer_shape_from_meta(
        {
            "gridType": "Hovmoller",
            "numberOfHorizontalPoints": 8,
            "numberOfTimeSteps": 4,
            "numberOfPoints": 32,
            "jPointsAreConsecutive": 1,
        }
    ) == (8, 4)

    # End-to-end GDT 3.1000 & 3.1100 Field.to_numpy vs open_dataset parity
    for gdt in (1000, 1100):
        for j_consec in (0, 1):
            vals = np.arange(12, dtype=np.float64)
            raw_sec = _synth_section3_grib2(gdt, vals, j_consecutive=j_consec)
            expected_shape = (4, 3) if j_consec else (3, 4)
            fl_sec = gribx.open_fieldlist(raw_sec)
            arr_fl = fl_sec[0].to_numpy(dtype="float64")
            ds_sec = gribx.open_dataset(raw_sec)
            assert arr_fl.shape == expected_shape
            assert ds_sec["t"].shape == expected_shape
            np.testing.assert_allclose(arr_fl, ds_sec["t"].values, rtol=0.0, atol=0.0)
            fl_lats, fl_lons = fl_sec[0].latlons()
            assert fl_lats.shape == expected_shape
            assert fl_lons.shape == expected_shape
            np.testing.assert_allclose(fl_lats, ds_sec["latitude"].values, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(fl_lons, ds_sec["longitude"].values, rtol=0.0, atol=0.0)


def test_hypercube_nearest_grid_point_indices_skips_nonfinite_and_validates() -> None:
    from gribx.hypercube import _nearest_grid_point_indices

    # 1. regular_1d: skips leading NaN/Inf coords and respects jPointsAreConsecutive
    reg_coords = {
        "kind": "regular_1d",
        "latitudes": np.array([np.nan, np.inf, 0.0, 10.0]),
        "longitudes": np.array([np.nan, -np.inf, 0.0, 10.0]),
    }
    idx0, lat0, lon0 = _nearest_grid_point_indices(
        reg_coords, np.array([0.1]), np.array([0.1]), j_points_are_consecutive=False
    )
    assert idx0.tolist() == [2 * 4 + 2]
    assert lat0.tolist() == [0.0] and lon0.tolist() == [0.0]
    idx1, _, _ = _nearest_grid_point_indices(
        reg_coords, np.array([10.0]), np.array([0.1]), j_points_are_consecutive=True
    )
    assert idx1.tolist() == [2 * 4 + 3]

    # Empty and all-non-finite regular_1d grids raise ValueError
    with pytest.raises(ValueError, match="zero points"):
        _nearest_grid_point_indices(
            {"kind": "regular_1d", "latitudes": np.array([]), "longitudes": np.array([0.0])},
            np.array([0.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError, match="zero finite"):
        _nearest_grid_point_indices(
            {"kind": "regular_1d", "latitudes": np.array([np.nan, np.inf]), "longitudes": np.array([0.0])},
            np.array([0.0]),
            np.array([0.0]),
        )

    # 2. regular_2d (SpaceView-style): skips leading NaN, Inf, and partial non-finite pairs
    grid_2d = {
        "kind": "regular_2d",
        "latitudes": np.array([[np.nan, 0.0], [10.0, 20.0]]),
        "longitudes": np.array([[np.nan, np.nan], [10.0, 20.0]]),
    }
    idx_2d, lat_2d, lon_2d = _nearest_grid_point_indices(grid_2d, np.array([0.1]), np.array([0.1]))
    assert idx_2d.tolist() == [2]
    assert lat_2d.tolist() == [10.0] and lon_2d.tolist() == [10.0]

    # Multi-chunk grid where chunk 0 is all-NaN and chunk 1 contains valid finite coordinates
    n_chunk = 262144
    lats_mc = np.full(n_chunk + 3, np.nan, dtype=np.float64)
    lons_mc = np.full(n_chunk + 3, np.nan, dtype=np.float64)
    lats_mc[n_chunk : n_chunk + 3] = [np.nan, 5.0, 15.0]
    lons_mc[n_chunk : n_chunk + 3] = [np.nan, 5.0, 15.0]
    idx_mc, lat_mc, lon_mc = _nearest_grid_point_indices(
        {"kind": "unstructured_1d", "latitudes": lats_mc, "longitudes": lons_mc},
        np.array([5.1, 14.9]),
        np.array([5.1, 14.9]),
    )
    assert idx_mc.tolist() == [n_chunk + 1, n_chunk + 2]
    assert lat_mc.tolist() == [5.0, 15.0] and lon_mc.tolist() == [5.0, 15.0]

    # Empty, mismatched-size, and all-non-finite 2D/irregular grids raise ValueError
    with pytest.raises(ValueError, match="zero points"):
        _nearest_grid_point_indices(
            {"kind": "regular_2d", "latitudes": np.array([]), "longitudes": np.array([])},
            np.array([0.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError, match="same size"):
        _nearest_grid_point_indices(
            {"kind": "regular_2d", "latitudes": np.array([0.0, 1.0]), "longitudes": np.array([0.0])},
            np.array([0.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError, match="zero finite"):
        _nearest_grid_point_indices(
            {
                "kind": "regular_2d",
                "latitudes": np.array([np.nan, np.inf]),
                "longitudes": np.array([np.nan, 0.0]),
            },
            np.array([0.0]),
            np.array([0.0]),
        )

    # 3. Non-finite queries and mismatched query sizes raise ValueError; empty query succeeds
    for bad_lat, bad_lon in [(np.nan, 0.0), (0.0, np.nan), (np.inf, 0.0), (0.0, -np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            _nearest_grid_point_indices(grid_2d, np.array([bad_lat]), np.array([bad_lon]))
    with pytest.raises(ValueError, match="same size"):
        _nearest_grid_point_indices(grid_2d, np.array([0.0, 1.0]), np.array([0.0]))
    e_idx, e_lat, e_lon = _nearest_grid_point_indices(grid_2d, np.array([]), np.array([]))
    assert e_idx.size == 0 and e_lat.size == 0 and e_lon.size == 0


def test_extract_points_space_view_and_nonfinite_query_validation() -> None:
    # Non-finite queries fail immediately before opening the source
    for bad_lat, bad_lon in [(float("nan"), 0.0), (0.0, float("inf")), (float("-inf"), 0.0)]:
        with pytest.raises(ValueError, match="finite"):
            gribx.extract_points(b"", [bad_lat], [bad_lon])

    eccodes = pytest.importorskip("eccodes")

    def _encode_space_view(xp: float, yp: float, base: float) -> bytes:
        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "gridType", "space_view")
            eccodes.codes_set(gid, "Nx", 5)
            eccodes.codes_set(gid, "Ny", 5)
            eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", 0.0)
            eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", 9.5)
            eccodes.codes_set(gid, "dx", 3)
            eccodes.codes_set(gid, "dy", 3)
            eccodes.codes_set(gid, "XpInGridLengths", xp)
            eccodes.codes_set(gid, "YpInGridLengths", yp)
            eccodes.codes_set(gid, "NrInRadiusOfEarth", 6.6107)
            eccodes.codes_set_values(gid, base + np.arange(25, dtype=np.float64))
            return eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)

    raw_sv = _encode_space_view(2.0, 2.0, 100.0)
    ds_full = gribx.open_dataset(raw_sv)
    assert not np.isfinite(float(ds_full["latitude"].values.ravel()[0]))
    pt_ds = gribx.extract_points(raw_sv, [0.0], [9.5])
    assert np.isfinite(float(pt_ds["latitude"].values[0]))
    assert np.isfinite(float(pt_ds["longitude"].values[0]))
    vname = next(iter(ds_full.data_vars))
    assert float(pt_ds[vname].values[0]) == pytest.approx(float(ds_full[vname].values[2, 2]))

    raw_off = _encode_space_view(100.0, 100.0, 0.0)
    with pytest.raises(ValueError, match="zero finite"):
        gribx.extract_points(raw_off, [0.0], [9.5])
