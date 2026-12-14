"""Regression tests for resource planner scoping, HPC CPU caps, host leases, and remote slicing."""

from __future__ import annotations

import asyncio
import concurrent.futures
from pathlib import Path
import struct
import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _make_reg_ll_meta(
    short_name: str,
    param_id: int,
    *,
    level: int = 500,
    type_of_level: str = "isobaricInhPa",
    step: int = 0,
    ni: int = 6,
    nj: int = 5,
    extra: dict | None = None,
) -> dict:
    meta: dict = {
        "shortName": short_name,
        "paramId": param_id,
        "level": level,
        "typeOfLevel": type_of_level,
        "dataDate": 20240101,
        "dataTime": 0,
        "stepRange": str(step),
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 40.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 50.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }
    if extra:
        meta.update(extra)
    return meta


def _make_lambert_meta(
    short_name: str,
    param_id: int,
    *,
    nx: int = 6,
    ny: int = 5,
) -> dict:
    return {
        "shortName": short_name,
        "paramId": param_id,
        "level": 0,
        "typeOfLevel": "surface",
        "dataDate": 20240101,
        "dataTime": 0,
        "gridType": "lambert",
        "Nx": nx,
        "Ny": ny,
        "latitudeOfFirstGridPointInDegrees": 30.0,
        "longitudeOfFirstGridPointInDegrees": 260.0,
        "LaDInDegrees": 38.5,
        "LoVInDegrees": 262.5,
        "DxInMetres": 50000.0,
        "DyInMetres": 50000.0,
        "Latin1InDegrees": 38.5,
        "Latin2InDegrees": 38.5,
    }


def _bundle_grib2_messages(msgs: list[bytes]) -> bytes:
    """Bundle multiple single-field GRIB2 messages sharing Sec 0/1/3 into one multi-field GRIB2."""
    first = msgs[0]
    assert first[:4] == b"GRIB" and first[-4:] == b"7777"
    parts = [bytearray(first[:-4])]
    for msg in msgs[1:]:
        cursor = 16
        while cursor + 5 <= len(msg) - 4:
            sec_len = struct.unpack(">I", msg[cursor : cursor + 4])[0]
            sec_num = msg[cursor + 4]
            if sec_num >= 4:
                parts.append(bytearray(msg[cursor : cursor + sec_len]))
            cursor += sec_len
    parts.append(bytearray(b"7777"))
    out = b"".join(bytes(p) for p in parts)
    return out[:8] + struct.pack(">Q", len(out)) + out[16:]


def test_resource_budget_context_decorator_thread_safety() -> None:
    @gribx.resource_budget(max_threads=1, max_mem_bytes=32 * 1024 * 1024)
    def work(idx: int) -> tuple[int, int | None]:
        cur = gribx.current_resource_budget()
        return idx, (cur["max_threads"] if cur else None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(work, range(120)))

    assert all(cap == 1 for _, cap in results)
    assert gribx.current_resource_budget() is None
    assert gribx._gribx_rs._current_resource_budget() is None


def test_resource_budget_asyncio_isolation_and_non_lifo_exit(tmp_path: Path) -> None:
    arr = np.arange(20, dtype=np.float32).reshape(4, 5)
    msg = gribx.encode_grib2_message(
        arr,
        _make_reg_ll_meta("t", 130, ni=5, nj=4),
        packing="simple",
        bits_per_value=16,
    )
    src = tmp_path / "async_iso.grib2"
    src.write_bytes(msg * 3)

    async def _run() -> dict[str, object]:
        entered_a = asyncio.Event()
        entered_b = asyncio.Event()
        released_a = asyncio.Event()
        out: dict[str, object] = {}

        async def task_a() -> None:
            async with gribx.resource_budget(
                max_threads=1,
                max_mem_bytes=16 * 1024 * 1024,
                wavefront_bytes=2 * 1024 * 1024,
            ):
                entered_a.set()
                await entered_b.wait()
                out["a_rust_during"] = gribx._gribx_rs._current_resource_budget()
                out["a_plan"] = await asyncio.to_thread(gribx.plan_io_budget, 4, 20, 4)
            released_a.set()

        async def task_b() -> None:
            await entered_a.wait()
            # Task B is unscoped on the exact same event loop OS thread while Task A is paused.
            out["b_unscoped_py"] = gribx.current_resource_budget()
            out["b_unscoped_rs"] = gribx._gribx_rs._current_resource_budget()
            async with gribx.resource_budget(max_threads=2, max_mem_bytes=32 * 1024 * 1024):
                entered_b.set()
                # Wait for Task A to exit FIRST (non-LIFO order).
                await released_a.wait()
                out["b_after_a_exit"] = gribx._gribx_rs._current_resource_budget()
                out["b_filter"] = await gribx.filter_grib_async(
                    src,
                    where={"shortName": "t"},
                    output=tmp_path / "async_iso_out.grib2",
                )

        await asyncio.gather(task_a(), task_b())
        return out

    obs = asyncio.run(_run())
    assert obs["b_unscoped_py"] is None
    assert obs["b_unscoped_rs"] is None
    assert obs["a_rust_during"]["max_threads"] == 1  # type: ignore[index]
    assert obs["a_plan"]["rayon_threads_per_worker"] == 1  # type: ignore[index]
    assert obs["b_after_a_exit"]["max_threads"] == 2  # type: ignore[index]
    assert obs["b_filter"]["matched_messages"] == 3  # type: ignore[index]
    assert gribx.current_resource_budget() is None
    assert gribx._gribx_rs._current_resource_budget() is None


def test_resource_budget_scoped_rayon_and_plan_dataset_chunks(tmp_path: Path) -> None:
    with gribx.resource_budget(max_mem_bytes=512 * 1024 * 1024, wavefront_bytes=1024 * 1024):
        chunks = gribx.plan_dataset_chunks(
            ("time", "latitude", "longitude"),
            (1000, 181, 360),
            geo_ndim=2,
            itemsize=4,
        )
    assert chunks["time"] * 181 * 360 * 4 <= 1024 * 1024
    assert chunks["time"] <= 4

    # Verify decode_batch / write_grib / filter_grib succeed cleanly inside max_threads=1 scope.
    arr = np.arange(30, dtype=np.float32).reshape(5, 6)
    msg = gribx.encode_grib2_message(
        arr,
        _make_reg_ll_meta("t", 130),
        packing="simple",
        bits_per_value=16,
    )
    grib_path = tmp_path / "scoped_ops.grib2"
    grib_path.write_bytes(msg * 4)
    out_path = tmp_path / "scoped_ops_out.grib2"

    with gribx.resource_budget(
        max_threads=1,
        max_mem_bytes=32 * 1024 * 1024,
        wavefront_bytes=4096,
    ):
        idx = gribx.GribIndex.open(str(grib_path))
        decoded = idx.decode_batch([0, 1, 2, 3])
        assert decoded.shape == (4, 30)
        rep = gribx.filter_grib(grib_path, where={"shortName": "t"}, output=out_path)
        assert rep["matched_messages"] == 4
        assert gribx._gribx_rs._current_resource_budget()["max_threads"] == 1  # type: ignore[index]


def test_planner_allocation_cpus_and_ultra_low_wavefront_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAYON_NUM_THREADS", "16")
    sched_mem = {
        "total_bytes": 64 * 1024**3,
        "available_bytes": 48 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 16,
        "allocation_cpus": 4,
        "physical_cpus": 16,
        "numa_nodes": 1,
    }
    io_plan = gribx.plan_io_budget(16, 10_000, 4, mem_info_override=sched_mem)
    assert io_plan["oversubscribed"] is True
    assert io_plan["rayon_threads_per_worker"] == 4

    pool_plan = gribx.plan_worker_pool(
        task_count=4,
        max_workers=4,
        low_ram_ceiling_bytes=0,
        mem_info_override=sched_mem,
    )
    assert pool_plan["num_workers"] == 4
    assert pool_plan["rayon_threads_per_worker"] == 1

    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.setenv("GRIBX_MAX_WAVEFRONT_BYTES", "64M")
    ultra_mem = dict(sched_mem, total_bytes=4 * 1024**3, available_bytes=2 * 1024**3)
    wf_plan = gribx.plan_io_budget(16, 10_000, 4, mem_info_override=ultra_mem)
    assert wf_plan["ultra_low_ram_clamped"] is True
    assert wf_plan["wavefront_bytes"] == 64 * 1024**2

    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()

    def _lease_worker(wid: int) -> None:
        for i in range(25):
            with gribx.acquire_host_lease(1024 * 1024, label=f"w{wid}_{i}", lease_dir=lease_dir):
                assert gribx.active_host_leased_bytes(lease_dir=lease_dir) >= 1024 * 1024

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_lease_worker, range(6)))
    assert gribx.active_host_leased_bytes(lease_dir=lease_dir) == 0


def test_open_remote_sliced_ensemble_multivar_pressure_and_dtype(tmp_path: Path) -> None:
    ni, nj = 6, 5
    # Ensemble members 0 and 1 for temperature at two pressure levels (500 and 850 hPa)
    t_m0_500 = gribx.encode_grib2_message(
        np.full((nj, ni), 250.0, dtype=np.float32),
        _make_reg_ll_meta(
            "t",
            130,
            level=500,
            step=0,
            ni=ni,
            nj=nj,
            extra={
                "number": 0,
                "totalNumber": 2,
                "typeOfEnsembleForecast": 1,
            },
        ),
        packing="simple",
        bits_per_value=16,
    )
    t_m1_500 = gribx.encode_grib2_message(
        np.full((nj, ni), 260.0, dtype=np.float32),
        _make_reg_ll_meta(
            "t",
            130,
            level=500,
            step=0,
            ni=ni,
            nj=nj,
            extra={
                "number": 1,
                "totalNumber": 2,
                "typeOfEnsembleForecast": 3,
            },
        ),
        packing="simple",
        bits_per_value=16,
    )
    t_m0_850 = gribx.encode_grib2_message(
        np.full((nj, ni), 280.0, dtype=np.float32),
        _make_reg_ll_meta(
            "t",
            130,
            level=850,
            step=0,
            ni=ni,
            nj=nj,
            extra={
                "number": 0,
                "totalNumber": 2,
                "typeOfEnsembleForecast": 1,
            },
        ),
        packing="simple",
        bits_per_value=16,
    )
    t_m1_850 = gribx.encode_grib2_message(
        np.full((nj, ni), 290.0, dtype=np.float32),
        _make_reg_ll_meta(
            "t",
            130,
            level=850,
            step=0,
            ni=ni,
            nj=nj,
            extra={
                "number": 1,
                "totalNumber": 2,
                "typeOfEnsembleForecast": 3,
            },
        ),
        packing="simple",
        bits_per_value=16,
    )
    ens_msgs = [t_m0_500, t_m1_500, t_m0_850, t_m1_850]
    ens_blob = b"".join(ens_msgs)
    ens_entries = []
    off = 0
    for idx, msg in enumerate(ens_msgs):
        ens_entries.append({"msg_index": idx, "offset": off, "length": len(msg)})
        off += len(msg)

    def fetch_ens(_url: str, start: int, end: int) -> bytes:
        return ens_blob[start : end + 1]

    ds_full = gribx.open_remote(
        "https://example.invalid/ens.grib2",
        entries=ens_entries,
        fetcher=fetch_ens,
        backend_kwargs={"values_dtype": np.float64},
    )
    ds_sliced = gribx.open_remote(
        "https://example.invalid/ens.grib2",
        entries=ens_entries,
        lat_slice=(10.0, 30.0),
        lon_slice=(10.0, 40.0),
        fetcher=fetch_ens,
        backend_kwargs={"values_dtype": np.float64},
    )
    expected = ds_full["t"].sel(latitude=slice(30.0, 10.0), longitude=slice(10.0, 40.0))
    assert ds_sliced["t"].dtype == np.float64
    assert ds_sliced["t"].dims == expected.dims
    np.testing.assert_array_equal(ds_sliced["isobaricInhPa"].values, expected["isobaricInhPa"].values)
    np.testing.assert_array_equal(ds_sliced["number"].values, expected["number"].values)
    np.testing.assert_allclose(ds_sliced["t"].values, expected.values, rtol=0.0, atol=0.0)

    # Multi-variable differing steps: u at [0, 6], v at [6, 12]
    u0 = gribx.encode_grib2_message(
        np.full((nj, ni), 5.0, dtype=np.float32),
        _make_reg_ll_meta("u", 131, level=0, type_of_level="surface", step=0),
        packing="simple",
        bits_per_value=16,
    )
    u6 = gribx.encode_grib2_message(
        np.full((nj, ni), 6.0, dtype=np.float32),
        _make_reg_ll_meta("u", 131, level=0, type_of_level="surface", step=6),
        packing="simple",
        bits_per_value=16,
    )
    v6 = gribx.encode_grib2_message(
        np.full((nj, ni), 1.5, dtype=np.float32),
        _make_reg_ll_meta("v", 132, level=0, type_of_level="surface", step=6),
        packing="simple",
        bits_per_value=16,
    )
    v12 = gribx.encode_grib2_message(
        np.full((nj, ni), 2.5, dtype=np.float32),
        _make_reg_ll_meta("v", 132, level=0, type_of_level="surface", step=12),
        packing="simple",
        bits_per_value=16,
    )
    mv_msgs = [u0, u6, v6, v12]
    mv_blob = b"".join(mv_msgs)
    mv_entries = []
    off = 0
    for idx, msg in enumerate(mv_msgs):
        mv_entries.append({"msg_index": idx, "offset": off, "length": len(msg)})
        off += len(msg)

    ds_mv = gribx.open_remote(
        "https://example.invalid/mv.grib2",
        entries=mv_entries,
        lat_slice=(10.0, 30.0),
        lon_slice=(10.0, 40.0),
        fetcher=lambda _u, s, e: mv_blob[s : e + 1],
    )
    np.testing.assert_array_equal(
        ds_mv["step"].values, np.array([0, 6, 12], dtype="timedelta64[h]")
    )
    assert np.allclose(ds_mv["u"].isel(step=0).values, 5.0)
    assert np.allclose(ds_mv["u"].isel(step=1).values, 6.0)
    assert np.all(np.isnan(ds_mv["u"].isel(step=2).values))
    assert np.all(np.isnan(ds_mv["v"].isel(step=0).values))
    assert np.allclose(ds_mv["v"].isel(step=1).values, 1.5)
    assert np.allclose(ds_mv["v"].isel(step=2).values, 2.5)

    # Async range_header fetcher + short HTTP 206 truncation error
    async def async_range_hdr_fetcher(_url: str, range_header: str | None = None) -> bytes:
        assert range_header is not None and range_header.startswith("bytes=")
        s_str, e_str = range_header[6:].split("-", 1)
        return mv_blob[int(s_str) : int(e_str) + 1]

    ds_async = asyncio.run(
        gribx.open_remote_async(
            "https://example.invalid/mv.grib2",
            entries=mv_entries,
            lat_slice=(10.0, 30.0),
            lon_slice=(10.0, 40.0),
            fetcher=async_range_hdr_fetcher,
        )
    )
    np.testing.assert_allclose(ds_async["u"].values, ds_mv["u"].values, equal_nan=True)

    with pytest.raises(OSError, match="short HTTP Range response"):
        gribx.open_remote(
            "https://example.invalid/short.grib2",
            entries=ens_entries[:1],
            lat_slice=(10.0, 30.0),
            fetcher=lambda _u, s, e: ens_blob[s : s + max(1, (e - s + 1) // 2)],
        )


def test_open_remote_regular_2d_slicing_and_fallback() -> None:
    nx, ny = 6, 5
    vals = np.arange(nx * ny, dtype=np.float32).reshape(ny, nx)
    msg = gribx.encode_grib2_message(
        vals,
        _make_lambert_meta("t", 130, nx=nx, ny=ny),
        packing="simple",
        bits_per_value=16,
    )
    entries = [{"msg_index": 0, "offset": 0, "length": len(msg)}]
    def fetcher(_u: str, s: int, e: int) -> bytes:
        return msg[s : e + 1]

    ds_full = gribx.open_remote("https://example.invalid/lam.grib2", entries=entries, fetcher=fetcher)
    lats2d = ds_full["latitude"].values
    lons2d = ds_full["longitude"].values
    lat_lo = min(float(lats2d[1, 2]), float(lats2d[3, 4])) - 0.05
    lat_hi = max(float(lats2d[1, 2]), float(lats2d[3, 4])) + 0.05
    lon_lo = min(float(lons2d[1, 1]), float(lons2d[3, 4])) - 0.05
    lon_hi = max(float(lons2d[1, 1]), float(lons2d[3, 4])) + 0.05

    for lat_sel, lon_sel in (
        ((lat_lo, lat_hi), (lon_lo, lon_hi)),
        (slice(lat_lo, lat_hi), slice(lon_lo, lon_hi)),
        (slice(0, 5, 2), slice(1, 6, 2)),
        (slice(4, 0, -1), slice(5, 1, -2)),
    ):
        ds_sub = gribx.open_remote(
            "https://example.invalid/lam.grib2",
            entries=entries,
            lat_slice=lat_sel,
            lon_slice=lon_sel,
            fetcher=fetcher,
        )
        if isinstance(lat_sel, tuple) or isinstance(lat_sel.start, float):
            mask = (
                (lats2d >= lat_lo - 1e-9)
                & (lats2d <= lat_hi + 1e-9)
                & (lons2d >= lon_lo - 1e-9)
                & (lons2d <= lon_hi + 1e-9)
            )
            j_idx = np.flatnonzero(mask.any(axis=1))
            i_idx = np.flatnonzero(mask.any(axis=0))
            expected = ds_full["t"].isel(y=j_idx, x=i_idx)
        else:
            expected = ds_full["t"].isel(y=lat_sel, x=lon_sel)
        assert ds_sub["t"].dims == expected.dims
        np.testing.assert_allclose(ds_sub["t"].values, expected.values, rtol=0.0, atol=0.0)


def test_noaa_idx_multifield_grib2_jump_info_and_straddling_prefix(tmp_path: Path) -> None:
    idx_txt = (
        "1.1:0:d=2024010100:UGRD:500 mb:anl:\n"
        "1.2:0:d=2024010100:VGRD:500 mb:anl:\n"
        "2:800:d=2024010100:TMP:500 mb:anl:\n"
    )
    parsed = gribx.parse_remote_index(idx_txt, 1600)
    assert [(e["short_name"], e["msg_index"], e["offset"]) for e in parsed] == [
        ("UGRD", 0, 0),
        ("VGRD", 1, 0),
        ("TMP", 2, 800),
    ]
    assert parsed[0]["attrs"]["sub_index"] == "0"
    assert parsed[1]["attrs"]["sub_index"] == "1"

    ni, nj = 8, 6
    u_vals = np.full((nj, ni), 12.0, dtype=np.float32)
    v_vals = np.full((nj, ni), -7.0, dtype=np.float32)
    t_vals = np.full((nj, ni), 265.0, dtype=np.float32)
    u_msg = gribx.encode_grib2_message(
        u_vals, _make_reg_ll_meta("u", 131, ni=ni, nj=nj), packing="complex_spatial", bits_per_value=16
    )
    v_msg = gribx.encode_grib2_message(
        v_vals, _make_reg_ll_meta("v", 132, ni=ni, nj=nj), packing="complex_spatial", bits_per_value=16
    )
    bundled = _bundle_grib2_messages([u_msg, v_msg])
    t_msg = gribx.encode_grib2_message(
        t_vals, _make_reg_ll_meta("t", 130, ni=ni, nj=nj), packing="complex_spatial", bits_per_value=16
    )
    blob = bundled + t_msg
    local = tmp_path / "bundled.grib2"
    local.write_bytes(blob)

    idx_str = (
        f"1.1:0:d=2024010100:UGRD:500 mb:anl:\n"
        f"1.2:0:d=2024010100:VGRD:500 mb:anl:\n"
        f"2:{len(bundled)}:d=2024010100:TMP:500 mb:anl:\n"
    )
    ji_list = gribx.GribIndex.open(str(local)).build_jump_infos()
    def fetcher(_u: str, s: int, e: int) -> bytes:
        return blob[s : e + 1]

    for use_ji in (None, ji_list):
        for fbk, exp_vars in (
            ({"shortName": "UGRD"}, {"u"}),
            ({"shortName": "VGRD"}, {"v"}),
            ({"shortName": ("UGRD", "VGRD")}, {"u", "v"}),
        ):
            wmo_fbk = (
                {"shortName": "u"}
                if fbk["shortName"] == "UGRD"
                else {"shortName": "v"}
                if fbk["shortName"] == "VGRD"
                else {"shortName": ("u", "v")}
            )
            ds_oracle = xr.open_dataset(local, engine="gribx", backend_kwargs={"filter_by_keys": wmo_fbk})
            ds_full = gribx.open_remote(
                "https://example.invalid/bundled.grib2",
                index_text=idx_str,
                filter_by_keys=fbk,
                jump_info=use_ji,
                fetcher=fetcher,
            )
            assert set(ds_full.data_vars) == exp_vars
            for v in exp_vars:
                np.testing.assert_allclose(ds_full[v].values, ds_oracle[v].values, rtol=0.0, atol=0.0)

            ds_sliced = gribx.open_remote(
                "https://example.invalid/bundled.grib2",
                index_text=idx_str,
                filter_by_keys=fbk,
                lat_slice=slice(1, 4),
                lon_slice=slice(2, 6),
                jump_info=use_ji,
                prefix_bytes=512,
                fetcher=fetcher,
            )
            assert set(ds_sliced.data_vars) == exp_vars
            for v in exp_vars:
                exp = ds_oracle[v].isel(latitude=slice(1, 4), longitude=slice(2, 6)).values
                np.testing.assert_allclose(ds_sliced[v].values, exp, rtol=0.0, atol=0.0)
            ds_oracle.close()

    # Straddling section header boundary in probe_prefix_needed_bytes (GRIB2 & GRIB1)
    sec7_off = 16
    c = 16
    while c + 5 <= len(t_msg):
        sln = struct.unpack(">I", t_msg[c : c + 4])[0]
        snum = t_msg[c + 4]
        if snum == 7:
            sec7_off = c
            break
        c += sln
    straddle = t_msg[: sec7_off + 2]
    needed = gribx.probe_prefix_needed_bytes(straddle)
    assert needed is not None and needed >= sec7_off + 5

    # Multi-pass prefix probing when Section 2 local section exceeds initial prefix_bytes
    sec2_big = struct.pack(">IB", 4200, 2) + (b"\x00" * (4200 - 5))
    big_hdr_msg = u_msg[:16] + u_msg[16:]
    c1 = 16
    sec1_len = struct.unpack(">I", big_hdr_msg[c1 : c1 + 4])[0]
    with_big_sec2 = (
        big_hdr_msg[: c1 + sec1_len] + sec2_big + big_hdr_msg[c1 + sec1_len :]
    )
    with_big_sec2 = (
        with_big_sec2[:8]
        + struct.pack(">Q", len(with_big_sec2))
        + with_big_sec2[16:]
    )
    ds_big_hdr, st_big_hdr = gribx.open_remote_with_stats(
        "https://example.invalid/big_sec2.grib2",
        entries=[{"msg_index": 0, "offset": 0, "length": len(with_big_sec2)}],
        lat_slice=slice(1, 4),
        lon_slice=slice(2, 6),
        prefix_bytes=512,
        fetcher=lambda _u, s, e: with_big_sec2[s : e + 1],
    )
    assert st_big_hdr.strategy != "full_fetch"
    np.testing.assert_allclose(ds_big_hdr["u"].values, u_vals[1:4, 2:6], rtol=0.0, atol=0.0)

    # GRIB1 straddling Section 2 header boundary
    sec1_g1 = bytearray(28)
    sec1_g1[0:3] = (28).to_bytes(3, "big")
    sec1_g1[7] = 0x80  # has_sec2 = True
    sec2_g1 = bytearray(32)
    sec2_g1[0:3] = (32).to_bytes(3, "big")
    g1_prefix = b"GRIB" + (120).to_bytes(3, "big") + bytes([1]) + bytes(sec1_g1) + bytes(sec2_g1[:2])
    assert gribx.probe_prefix_needed_bytes(g1_prefix) == 8 + 28 + 3

    # regular_2d full_fallback still applies lat_slice/lon_slice
    nx2, ny2 = 6, 5
    lam_vals = np.arange(nx2 * ny2, dtype=np.float32).reshape(ny2, nx2)
    lam_cplx = gribx.encode_grib2_message(
        lam_vals,
        _make_lambert_meta("t", 130, nx=nx2, ny=ny2),
        packing="complex_spatial",
        bits_per_value=16,
    )
    ds_lam_fb, st_lam_fb = gribx.open_remote_with_stats(
        "https://example.invalid/lam_fb.grib2",
        entries=[{"msg_index": 0, "offset": 0, "length": len(lam_cplx)}],
        lat_slice=slice(1, 4),
        lon_slice=slice(2, 5),
        fetcher=lambda _u, s, e: lam_cplx[s : e + 1],
    )
    assert st_lam_fb.strategy == "full_fallback"
    np.testing.assert_allclose(ds_lam_fb["t"].values, lam_vals[1:4, 2:5], rtol=1e-3, atol=1e-3)
