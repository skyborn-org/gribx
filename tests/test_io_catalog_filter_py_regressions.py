"""Targeted regression and oracle tests for I/O safety, metadata filtering, SQL catalog, hypercube, and planner contracts."""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import _gribx_rs, hypercube
from gribx.hypercube import DatasetBuildError, GribFieldIndex, GribxOnDiskArray, compute_index_keys
from gribx.planner import WorkerPoolPlan, _parse_env_size_bytes
from gribx.xarray_plugin import merge_datasets


def _make_grib2_msg(
    values: np.ndarray,
    *,
    short_name: str = "t",
    param_id: int = 130,
    level: float = 500.0,
    type_of_level: str = "isobaricInhPa",
    data_date: int = 20240101,
    data_time: int = 0,
    step: int = 0,
    number: int | None = None,
    total_number: int | None = None,
    packing: str = "grid_simple",
    local_overrides: dict[str, Any] | None = None,
) -> bytes:
    nj, ni = values.shape
    meta: dict[str, Any] = {
        "shortName": short_name,
        "paramId": param_id,
        "level": level,
        "typeOfLevel": type_of_level,
        "dataDate": data_date,
        "dataTime": data_time,
        "step": step,
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 20.0,
        "iDirectionIncrementInDegrees": 20.0 / max(1, ni - 1),
        "jDirectionIncrementInDegrees": 10.0 / max(1, nj - 1),
        "packingType": packing,
    }
    if number is not None:
        meta["number"] = number
    if total_number is not None:
        meta["totalNumber"] = total_number
    if local_overrides:
        meta.update(local_overrides)
    return gribx.encode_grib2_message(values.astype(np.float32), meta, packing=packing)


def test_untrusted_json_escape_and_coalesce_span_overflow_raise_value_error() -> None:
    with pytest.raises(ValueError):
        gribx.parse_remote_index('{"_offset":0,"a":"\\u00中"}')

    jump_cls = getattr(gribx, "JumpInfo", None)
    if jump_cls is not None and hasattr(jump_cls, "from_json"):
        with pytest.raises(ValueError):
            jump_cls.from_json('{"_offset":0,"a":"\\u00中"}')

    with pytest.raises(ValueError):
        _gribx_rs.coalesce_byte_ranges([(0, (1 << 64) - 1, 10)], 65536, 8 * 1024 * 1024)


def test_filter_by_keys_unknown_keys_literal_slash_subindex_and_py_fallbacks(
    tmp_path: Path,
) -> None:
    m_u = _make_grib2_msg(np.full((2, 3), 10.0), short_name="u", param_id=131, level=500.0)
    m_v = _make_grib2_msg(np.full((2, 3), 20.0), short_name="v", param_id=132, level=850.0)
    m_t = _make_grib2_msg(np.full((2, 3), 275.0), short_name="t", param_id=130, level=700.0)
    raw = m_u + m_v + m_t

    p1 = tmp_path / "f1.grib2"
    p2 = tmp_path / "f2.grib2"
    p1.write_bytes(m_u + m_v)
    p2.write_bytes(m_t)

    # 1. Unknown/typo key must match 0 messages everywhere, never silently pass all.
    assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"nonexistent_typo": 123})) == 0
    assert len(gribx.GribIndex.open(str(p1), filter_by_keys={"nonexistent_typo": 123})) == 0
    assert len(gribx.GribIndex.from_chunks([m_u, m_v], filter_by_keys={"nonexistent_typo": 123})) == 0
    assert len(gribx.open_fieldlist(p1, filter_by_keys={"nonexistent_typo": 123})) == 0
    assert len(gribx.open_fieldlist([p1, p2], filter_by_keys={"nonexistent_typo": 123})) == 0

    # Dynamic/uncompiled emitted metadata key filtering (Transverse Mercator reference longitude).
    m_tm1 = _make_grib2_msg(
        np.full((3, 4), 1.0),
        short_name="t",
        param_id=130,
        local_overrides={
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
            "Y1InMetres": 0.0,
            "X2InMetres": 510000.0,
            "Y2InMetres": 20000.0,
        },
    )
    m_tm2 = _make_grib2_msg(
        np.full((3, 4), 2.0),
        short_name="t",
        param_id=130,
        local_overrides={
            "gridType": "transverse_mercator",
            "Ni": 4,
            "Nj": 3,
            "latitudeOfReferencePointInDegrees": 0.0,
            "longitudeOfReferencePointInDegrees": 15.0,
            "scaleFactorAtReferencePoint": 0.9996,
            "XRInMetres": 500000.0,
            "YRInMetres": 0.0,
            "DiInMetres": 10000.0,
            "DjInMetres": 10000.0,
            "X1InMetres": 480000.0,
            "Y1InMetres": 0.0,
            "X2InMetres": 510000.0,
            "Y2InMetres": 20000.0,
        },
    )
    p_tm = tmp_path / "tm.grib2"
    p_tm.write_bytes(m_tm1 + m_tm2)
    assert (
        len(
            gribx.GribIndex.from_bytes(
                m_tm1 + m_tm2,
                filter_by_keys={"longitudeOfReferencePointInDegrees": 9.0},
            )
        )
        == 1
    )
    assert len(gribx.open_fieldlist(p_tm, filter_by_keys={"longitudeOfReferencePointInDegrees": 9.0})) == 1
    assert (
        len(
            gribx.open_fieldlist(
                [p_tm, p2],
                filter_by_keys={"longitudeOfReferencePointInDegrees": 9.0},
            )
        )
        == 1
    )

    # 2. Literal '/' in non-MARS keys like units='m/s' or gridDefinitionDescription must not be split on '/'.
    from gribx.fieldlist import _matches_meta_filter
    from gribx.filter import _compile_mars_matcher

    matcher_units = _compile_mars_matcher("units", "m/s")
    assert matcher_units("m/s") is True
    assert matcher_units("m") is False
    assert matcher_units("s") is False
    assert _matches_meta_filter({"units": "m/s"}, "units", "m/s") is True
    assert _matches_meta_filter({"units": "m"}, "units", "m/s") is False

    meta_u = gribx.GribIndex.from_bytes(m_u).metadata()[0]
    u_units = meta_u["units"]
    assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"units": u_units})) == 2
    assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"units": "m/s"})) == 0
    grid_desc = str(meta_u.get("gridDefinitionDescription", ""))
    if "/" in grid_desc:
        idx_slash = gribx.GribIndex.from_bytes(raw, filter_by_keys={"gridDefinitionDescription": grid_desc})
        assert len(idx_slash) == 3
        assert len(gribx.open_fieldlist(p1, filter_by_keys={"gridDefinitionDescription": grid_desc})) == 2
        assert (
            len(gribx.open_fieldlist([p1, p2], filter_by_keys={"gridDefinitionDescription": grid_desc})) == 3
        )
    assert len(gribx.inspect_grib(p1, where='units == "m/s"')) == 0
    inspected = gribx.inspect_grib(p1, where=f'units == "{u_units}"')
    assert len(inspected) == 2

    # 3. GribFieldIndex.subindex fast path vs string-typed numeric values.
    full_idx = gribx.GribIndex.from_bytes(raw)
    fi = GribFieldIndex.from_grib_index(
        full_idx,
        "<bytes>",
        (*compute_index_keys(), "units", "gridDefinitionDescription"),
    )
    assert len(fi.subindex({"dataDate": "20240101"}).field_ids_index) == len(
        fi.subindex({"date": "20240101"}).field_ids_index
    )
    assert len(fi.subindex({"paramId": "131"}).field_ids_index) == 1
    assert len(fi.subindex({"level": "500"}).field_ids_index) == 1
    assert len(fi.subindex({"level:float": "850"}).field_ids_index) == 1
    assert len(fi.subindex({"units": u_units}).field_ids_index) == 2
    if "/" in grid_desc:
        assert len(fi.subindex({"gridDefinitionDescription": grid_desc}).field_ids_index) == 3

    # 4. Python-only slice / callable filters fall back cleanly instead of raising in Rust.
    p_levels = tmp_path / "levels.grib2"
    p_levels.write_bytes(
        _make_grib2_msg(np.full((2, 3), 270.0), short_name="t", param_id=130, level=500.0)
        + _make_grib2_msg(np.full((2, 3), 275.0), short_name="t", param_id=130, level=700.0)
        + _make_grib2_msg(np.full((2, 3), 280.0), short_name="t", param_id=130, level=850.0)
    )
    hc_slice = hypercube.open_file(p_levels, filter_by_keys={"level": slice(500, 750)})
    assert set(hc_slice.variables["t"].data.shape) >= {2}
    assert sorted(hc_slice.variables["isobaricInhPa"].data.tolist()) == [500.0, 700.0]

    ds_call = gribx.open_dataset(
        p_levels,
        filter_by_keys={"shortName": "t", "level": lambda lv: 650.0 <= float(lv) <= 750.0},
    )
    try:
        assert "t" in ds_call
        assert float(ds_call["isobaricInhPa"].values) == 700.0
    finally:
        ds_call.close()


def test_catalog_sql_compiler_oracle_and_edge_cases(tmp_path: Path) -> None:
    # Build diverse catalog messages across dates, params, levels, numbers, and units.
    msgs_meta: list[tuple[int, str, int, int, float, int]] = [
        (20200101, "t", 130, 0, 500.0, 1),
        (20200102, "u", 131, 6, 850.0, 2),
        (20200103, "t", 130, 12, 700.0, 3),
        (20220501, "v", 132, 0, 500.0, 1),
        (20240101, "u", 131, 18, 1000.0, 4),
        (20240102, "z", 129, 0, 500.0, 2),
        (20240103, "t", 130, 6, 850.0, 5),
        (20240110, "t", 130, 12, 250.0, 6),
    ]
    grib_path = tmp_path / "catalog_oracle.grib2"
    payload = b"".join(
        _make_grib2_msg(
            np.full((2, 2), float(idx), dtype=np.float32),
            short_name=sn,
            param_id=pid,
            data_date=dt,
            data_time=dtime * 100,
            level=lvl,
            number=num,
            total_number=10,
        )
        for idx, (dt, sn, pid, dtime, lvl, num) in enumerate(msgs_meta)
    )
    grib_path.write_bytes(payload)

    cat = gribx.GribCatalog(":memory:")
    cat.update([grib_path])
    try:
        all_rows = cat.query_rows()
        assert len(all_rows) == len(msgs_meta)

        # 1. List choices before a '/' range element must NOT be dropped.
        r_date_list = cat.query_rows(date=["20240110", "20240101/to/20240103"])
        assert {r["dataDate"] for r in r_date_list} == {20240101, 20240102, 20240103, 20240110}

        # 2. param != / > numeric comparisons target m.param_id, not m.short_name string.
        r_ne = cat.query_rows(where="param != 130")
        assert all(r["paramId"] != 130 for r in r_ne)
        assert {r["paramId"] for r in r_ne} == {129, 131, 132}

        r_gt = cat.query_rows(where="param > 130")
        assert {r["paramId"] for r in r_gt} == {131, 132}

        # 3. param range and param slice compile to m.param_id without SQL errors.
        r_prange = cat.query_rows(param="129/to/131")
        assert {r["paramId"] for r in r_prange} == {129, 130, 131}

        r_pslice = cat.query_rows(param=slice(129, 130))
        assert {r["paramId"] for r in r_pslice} == {129, 130}

        # 4. Strided ranges (> 500 elements) inside OR / NOT and on non-dataDate/level columns.
        d0 = datetime.date(2020, 1, 1)

        def _is_even_day(d_int: int) -> bool:
            dt = datetime.date(d_int // 10000, (d_int // 100) % 100, d_int % 100)
            return datetime.date(2020, 1, 1) <= dt <= datetime.date(2025, 1, 1) and ((dt - d0).days % 2 == 0)

        rows_or = cat.query_rows(where="date='20200101/to/20250101/by/2' OR shortName='u'")
        expected_or = {
            r["msg_index"] for r in all_rows if _is_even_day(r["dataDate"]) or r["shortName"] == "u"
        }
        assert {r["msg_index"] for r in rows_or} == expected_or

        rows_not = cat.query_rows(where="NOT (date='20200101/to/20250101/by/2')")
        expected_not = {r["msg_index"] for r in all_rows if not _is_even_day(r["dataDate"])}
        assert {r["msg_index"] for r in rows_not} == expected_not

        rows_vdate = cat.query_rows(validityDate="20200101/to/20250101/by/2")
        expected_vd = {r["msg_index"] for r in all_rows if _is_even_day(r["validityDate"])}
        assert {r["msg_index"] for r in rows_vdate} == expected_vd

        rows_num = cat.query_rows(where="number='1/to/1500/by/2' OR shortName='z'")
        expected_num = {
            r["msg_index"]
            for r in all_rows
            if (1 <= r["number"] <= 1500 and (r["number"] - 1) % 2 == 0) or r["shortName"] == "z"
        }
        assert {r["msg_index"] for r in rows_num} == expected_num

        rows_lvl = cat.query_rows(level="250/to/1500/by/2")
        expected_lvl = {
            r["msg_index"]
            for r in all_rows
            if 250.0 <= r["level"] <= 1500.0
            and int(r["level"]) == r["level"]
            and (int(r["level"]) - 250) % 2 == 0
        }
        assert {r["msg_index"] for r in rows_lvl} == expected_lvl

        # Literal '/' units & file_path in catalog query.
        from gribx.catalog import _compile_key_value_sql

        slash_params: list[Any] = []
        slash_res: list[Any] = []
        slash_sql = _compile_key_value_sql("units", "m/s", slash_params, slash_res)
        assert "m.units = ?" in slash_sql
        assert slash_params == ["m/s"]
        assert slash_res == []
        assert len(cat.query_rows(file_path=str(grib_path))) == len(msgs_meta)
    finally:
        cat.close()


def test_kwargs_forwarding_parity_and_unknown_kwarg_rejection(tmp_path: Path) -> None:
    p = tmp_path / "kwargs_parity.grib2"
    p.write_bytes(
        _make_grib2_msg(np.full((2, 3), 273.15), short_name="t", param_id=130, level=500.0)
        + _make_grib2_msg(np.full((2, 3), 5.0), short_name="u", param_id=131, level=850.0)
    )
    cat = gribx.GribCatalog(":memory:")
    cat.update([p])
    fl = gribx.open_fieldlist(p)
    try:
        # 1. cat.open_dataset(cf_grid_mapping=True) and top-level backend kwargs work.
        ds_cat_crs = cat.open_dataset(
            shortName="t", cf_grid_mapping=True, values_dtype=np.float64, squeeze=False
        )
        try:
            assert ds_cat_crs["t"].dtype == np.float64
            assert ds_cat_crs["t"].dims == ("time", "step", "isobaricInhPa", "latitude", "longitude")
            assert "grid_mapping" in ds_cat_crs["t"].attrs
        finally:
            ds_cat_crs.close()

        # 2. Parity across cat.open_datasets, fl.to_datasets, gribx.open_datasets (top-level vs backend_kwargs).
        ds_cat = cat.open_datasets(values_dtype=np.float64, squeeze=False, time_dims=("valid_time",))
        ds_fl = fl.to_datasets(values_dtype=np.float64, squeeze=False, time_dims=("valid_time",))
        ds_top = gribx.open_datasets(p, values_dtype=np.float64, squeeze=False, time_dims=("valid_time",))
        ds_bk = gribx.open_datasets(
            p,
            backend_kwargs={"values_dtype": np.float64, "squeeze": False, "time_dims": ("valid_time",)},
        )
        try:
            for dlist in (ds_cat, ds_fl, ds_top, ds_bk):
                assert len(dlist) == 2
                for ds in dlist:
                    var = next(iter(ds.data_vars))
                    assert ds[var].dtype == np.float64
                    assert ds[var].dims == ("valid_time", "isobaricInhPa", "latitude", "longitude")
        finally:
            for dlist in (ds_cat, ds_fl, ds_top, ds_bk):
                for ds in dlist:
                    ds.close()

        # 3. Unknown kwargs must raise TypeError instead of being silently ignored.
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            gribx.open_datasets(p, definitely_bogus_kwarg=True)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            fl.to_datasets(definitely_bogus_kwarg=True)
    finally:
        cat.close()


def test_hypercube_duplicate_fancy_index_mixed_undef_and_merge_attrs() -> None:
    # 1. Duplicate fancy indexing must match NumPy fancy indexing bit-for-bit.
    raw = (
        _make_grib2_msg(np.full((2, 3), 500.0), level=500.0)
        + _make_grib2_msg(np.full((2, 3), 850.0), level=850.0)
        + _make_grib2_msg(np.full((2, 3), 1000.0), level=1000.0)
    )
    ds = gribx.open_dataset(raw)
    try:
        cur = ds["t"]._variable._data
        while not isinstance(cur, GribxOnDiskArray):
            cur = cur.array
        full_arr = ds["t"].values
        for idx in ([0, 0, 1], [2, 0, 2, 1], [1, 1]):
            got = cur[idx, :, :]
            exp = full_arr[idx, :, :]
            assert np.array_equal(got, exp, equal_nan=True)
            assert np.array_equal(cur[idx, 0, 0], full_arr[idx, 0, 0], equal_nan=True)
    finally:
        ds.close()

    # Sparse hypercube (missing slot at index 1) + duplicate fancy indexing.
    raw_sparse = (
        _make_grib2_msg(np.full((2, 3), 1.0), short_name="t", param_id=130, data_date=20240101, level=500.0)
        + _make_grib2_msg(
            np.full((2, 3), 2.0), short_name="t", param_id=130, data_date=20240101, level=1000.0
        )
        + _make_grib2_msg(np.full((2, 3), 3.0), short_name="t", param_id=130, data_date=20240102, level=500.0)
    )
    ds_sp = gribx.open_dataset(raw_sparse)
    try:
        cur_sp = ds_sp["t"]._variable._data
        while not isinstance(cur_sp, GribxOnDiskArray):
            cur_sp = cur_sp.array
        full_sp = ds_sp["t"].values
        got_sp = cur_sp[[0, 0, 1], [0, 1, 1], :, :]
        exp_sp = full_sp[np.ix_([0, 0, 1], [0, 1, 1])]
        assert np.array_equal(got_sp, exp_sp, equal_nan=True)
    finally:
        ds_sp.close()

    # 2. Mixed control ('undef' number) + perturbed ensemble (number=1, 2).
    raw_ens = (
        _make_grib2_msg(np.full((2, 3), 270.0), number=None)
        + _make_grib2_msg(np.full((2, 3), 271.0), number=1, total_number=2)
        + _make_grib2_msg(np.full((2, 3), 272.0), number=2, total_number=2)
    )
    with pytest.raises(DatasetBuildError) as build_exc_info:
        gribx.open_dataset(raw_ens)
    build_msg = str(build_exc_info.value)
    assert "filter_by_keys=" in build_msg
    assert "open_datasets" in build_msg
    assert "open_datatree" in build_msg
    assert build_exc_info.value.args[1] == "number"
    assert len(build_exc_info.value.args[2]) == 2
    ens_datasets = gribx.open_datasets(raw_ens)
    try:
        assert len(ens_datasets) == 2
        with_num = [d for d in ens_datasets if "number" in d.coords]
        no_num = [d for d in ens_datasets if "number" not in d.coords]
        assert len(with_num) == 1
        assert len(no_num) == 1
        assert with_num[0]["number"].values.tolist() == [1, 2]
    finally:
        for d in ens_datasets:
            d.close()

    # 3. merge_datasets must not raise KeyError on asymmetric attrs.
    ds1 = xr.Dataset({"a": ("x", [1, 2])}, attrs={"k1": 1, "only_in_ds1": "x"})
    ds2 = xr.Dataset({"b": ("x", [3, 4])}, attrs={"k1": 1})
    ds3 = xr.Dataset({"c": ("x", [5, 6])}, attrs={"k1": 1, "only_in_ds3": "y"})
    merged = merge_datasets([ds1, ds2, ds3])
    assert len(merged) == 3


def test_decode_moving_windows_preserves_order_and_overlaps() -> None:
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    msg = _make_grib2_msg(arr, short_name="t", param_id=130)
    idx = gribx.GribIndex.from_bytes(msg)

    for ranges in (
        [(4, 2), (0, 2)],
        [(0, 3), (2, 3)],
        [(3, 2), (0, 2), (2, 2), (4, 2)],
    ):
        vals, lens = idx.decode_moving_windows([0], [ranges])
        ref = idx.decode_ranges(0, ranges)
        np_ref = np.concatenate([arr.ravel()[s : s + length] for s, length in ranges])
        assert lens.tolist() == [len(ref)]
        assert np.array_equal(vals, ref)
        assert np.array_equal(vals, np_ref)


def test_planner_schema_env_size_and_jump_decode_file_resolution(tmp_path: Path) -> None:
    # 1. WorkerPoolPlan TypedDict keys match plan_worker_pool() output 1:1.
    pool_plan = gribx.plan_worker_pool()
    assert set(pool_plan.keys()) == set(WorkerPoolPlan.__annotations__.keys())

    # 2. _parse_env_size_bytes binary units, floats, and TB match Rust parse_memory_size_string.
    assert _parse_env_size_bytes("1GB") == 1024**3
    assert _parse_env_size_bytes("1.5GB") == int(1.5 * 1024**3)
    assert _parse_env_size_bytes("1TB") == 1024**4
    assert _parse_env_size_bytes("1.5TiB") == int(1.5 * 1024**4)
    assert _parse_env_size_bytes("512KB") == 512 * 1024
    assert _parse_env_size_bytes("2.5MB") == int(2.5 * 1024**2)

    # 3. jump_decode_file honors jump_info.msg_offset when msg_offset=None, msg_index=0,
    # and handles WMO leading bulletin headers before message 0.
    a0 = np.arange(16, dtype=np.float64).reshape(4, 4)
    a1 = np.arange(100, 116, dtype=np.float64).reshape(4, 4)
    m0 = _make_grib2_msg(a0, level=500.0, packing="complex")
    m1 = _make_grib2_msg(a1, level=850.0, packing="complex")

    multi_path = tmp_path / "multi.grib2"
    multi_path.write_bytes(m0 + m1)
    idx = gribx.GribIndex.open(str(multi_path))
    ji1 = idx.build_jump_infos()[1]
    assert ji1.msg_offset > 0
    vals_ji, _ = gribx.jump_decode_file(str(multi_path), [(1, 4)], jump_info=ji1, dtype="float64")
    np.testing.assert_allclose(vals_ji, a1.ravel()[1:5], rtol=0.0, atol=1e-4)

    bundled_path = tmp_path / "bundled.grib2"
    bundled_path.write_bytes(gribx.bundle_grib2_messages([m0, m1]))
    b_idx = gribx.GribIndex.open(str(bundled_path))
    b_jis = b_idx.build_jump_infos()
    assert len(b_jis) == 2
    assert b_jis[1].msg_offset == 0
    assert b_idx.sub_index(1) == 1
    vals_sub1, _ = gribx.jump_decode_file(str(bundled_path), [(1, 4)], jump_info=b_jis[1], dtype="float64")
    np.testing.assert_allclose(vals_sub1, a1.ravel()[1:5], rtol=0.0, atol=1e-4)

    wmo_path = tmp_path / "wmo_prefixed.grib2"
    wmo_path.write_bytes(b"ZCZC 123456\r\nTESTHDR\n" + m0)
    vals_wmo, _ = gribx.jump_decode_file(str(wmo_path), [(0, 4)], dtype="float64")
    assert np.array_equal(vals_wmo, a0.ravel()[:4])
