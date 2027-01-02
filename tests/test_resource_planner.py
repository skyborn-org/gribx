"""Tests for cooperative memory probing, resource budgets, FullPos interop, and I/O planner wiring."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = _REPO_ROOT / "src"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    return env


def _make_grid(ni: int = 16, nj: int = 9) -> dict[str, Any]:
    di = 360.0 / ni
    dj = 180.0 / (nj - 1)
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 360.0 - di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }


def _write_sample_grib(
    path: Path,
    *,
    hours: int = 4,
    levels: tuple[int, ...] = (500, 850),
    ni: int = 16,
    nj: int = 9,
) -> int:
    import gribx

    grid = _make_grid(ni=ni, nj=nj)
    chunks: list[bytes] = []
    for hour in range(hours):
        for level in levels:
            vals = np.full(ni * nj, 260.0 + hour + 0.01 * level, dtype=np.float32)
            chunks.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": level,
                        "dataDate": 20240701,
                        "dataTime": hour * 100,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
    path.write_bytes(b"".join(chunks))
    return len(chunks)


def test_planner_module_lazy_import_zero_heavy_deps() -> None:
    code = """
import sys
import gribx

assert "numpy" not in sys.modules
assert "xarray" not in sys.modules
assert "dask" not in sys.modules
assert "aiohttp" not in sys.modules
assert "httpx" not in sys.modules

with gribx.resource_budget(max_mem_bytes=64 * 1024 * 1024, num_workers=2):
    cur = gribx.current_resource_budget()
    assert cur is not None and cur["max_mem_bytes"] == 64 * 1024 * 1024
    chunks = gribx.plan_dataset_chunks(("time", "lat", "lon"), (10, 20, 30), geo_ndim=2, itemsize=4)
    assert chunks["lat"] == 20 and chunks["lon"] == 30

heavy = sorted({"numpy", "xarray", "dask", "aiohttp", "httpx"} & set(sys.modules))
assert not heavy, f"heavyweight modules imported by gribx.planner: {heavy}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_lazy_import_and_probe_system_memory_rss_under_35mib() -> None:
    code = """
import pathlib, resource, sys
import gribx

heavy_before = sorted({"numpy", "xarray", "dask", "aiohttp", "httpx"} & set(sys.modules))
assert not heavy_before, f"heavyweight modules loaded on import gribx: {heavy_before}"

info = gribx.probe_system_memory()
assert isinstance(info, dict)
heavy_after = sorted({"numpy", "xarray", "dask", "aiohttp", "httpx"} & set(sys.modules))
assert not heavy_after, f"heavyweight modules loaded after probe_system_memory(): {heavy_after}"

rss_mib = None
if sys.platform.startswith("linux"):
    status_path = pathlib.Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                rss_mib = int(line.split()[1]) / 1024.0
                break
if rss_mib is None:
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
assert rss_mib < 35.0, f"Peak RSS exceeded 35 MiB: {rss_mib:.2f} MiB"
print(f"RSS_MIB={rss_mib:.2f}")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "RSS_MIB=" in proc.stdout


def test_probe_system_memory_schema() -> None:
    import gribx

    info = gribx.probe_system_memory()
    expected_keys = {
        "total_bytes",
        "available_bytes",
        "process_rss_bytes",
        "compressed_bytes",
        "cgroup_limit_bytes",
        "cgroup_usage_bytes",
        "scheduler_limit_bytes",
        "logical_cpus",
        "allocation_cpus",
        "physical_cpus",
        "numa_nodes",
        "probe_source",
    }
    assert expected_keys.issubset(info.keys())
    assert info["compressed_bytes"] is None or int(info["compressed_bytes"]) >= 0
    assert int(info["total_bytes"]) > 0
    assert int(info["available_bytes"]) > 0
    assert int(info["process_rss_bytes"]) > 0
    assert int(info["logical_cpus"]) >= 1
    assert int(info["allocation_cpus"]) >= 1
    assert int(info["physical_cpus"]) >= 1
    assert int(info["numa_nodes"]) >= 1
    assert isinstance(info["probe_source"], str) and info["probe_source"]


def test_plan_io_budget_low_ram_clamping_oversubscription_and_shared_vs_private() -> None:
    import gribx

    low_mem = {
        "total_bytes": 16 * 1024**3,
        "available_bytes": 8 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 8,
        "allocation_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
    }
    plan_low = gribx.plan_io_budget(
        message_count=32,
        points_per_message=100_000,
        itemsize=4,
        compressed_bytes_per_message=200_000,
        mem_info_override=low_mem,
    )
    expected_keys = {
        "probe_source",
        "total_bytes",
        "available_bytes",
        "process_rss_bytes",
        "logical_cpus",
        "physical_cpus",
        "numa_nodes",
        "numa_aligned",
        "num_workers",
        "rayon_threads_per_worker",
        "per_worker_budget_bytes",
        "budget_bytes",
        "wavefront_bytes",
        "decode_wave_rows",
        "remote_window",
        "extraction_batch_size",
        "shared_mmap_bytes",
        "extra_private_bytes",
        "leased_host_bytes",
        "oversubscribed",
        "low_ram_clamped",
        "ultra_low_ram_clamped",
        "env_recommendations",
        "warnings",
    }
    assert expected_keys.issubset(plan_low.keys())
    assert plan_low["low_ram_clamped"] is True
    assert plan_low["budget_bytes"] <= low_mem["available_bytes"]
    assert plan_low["wavefront_bytes"] >= 1
    assert plan_low["decode_wave_rows"] >= 1
    assert plan_low["remote_window"] >= 1
    assert plan_low["extraction_batch_size"] >= 1
    assert isinstance(plan_low["env_recommendations"], dict)

    high_mem = {
        "total_bytes": 128 * 1024**3,
        "available_bytes": 96 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 32,
        "allocation_cpus": 32,
        "physical_cpus": 16,
        "numa_nodes": 2,
    }
    plan_high = gribx.plan_io_budget(
        message_count=32,
        points_per_message=100_000,
        itemsize=4,
        mem_info_override=high_mem,
    )
    assert plan_high["low_ram_clamped"] is False

    # Shared mmap bytes are counted once; extra_private_bytes scale per worker.
    pool_mem = {
        "total_bytes": 16 * 1024**3,
        "available_bytes": 4 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 8,
        "allocation_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
    }
    plan_shared = gribx.plan_io_budget(
        message_count=16,
        points_per_message=50_000,
        num_workers=4,
        shared_mmap_bytes=1 * 1024**3,
        extra_private_bytes=0,
        mem_info_override=pool_mem,
    )
    plan_private = gribx.plan_io_budget(
        message_count=16,
        points_per_message=50_000,
        num_workers=4,
        shared_mmap_bytes=0,
        extra_private_bytes=1 * 1024**3,
        mem_info_override=pool_mem,
    )
    assert plan_private["oversubscribed"] is True
    assert len(plan_private["warnings"]) >= 1
    assert plan_shared["per_worker_budget_bytes"] >= plan_private["per_worker_budget_bytes"]


def test_plan_worker_pool_with_override() -> None:
    import gribx

    override = {
        "total_bytes": 32 * 1024**3,
        "available_bytes": 16 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 16,
        "allocation_cpus": 16,
        "physical_cpus": 8,
        "numa_nodes": 1,
    }
    pool = gribx.plan_worker_pool(
        task_count=6,
        per_worker_base_bytes=128 * 1024**2,
        extra_private_bytes=64 * 1024**2,
        per_task_bytes=16 * 1024**2,
        max_workers=8,
        threads_per_worker=2,
        shared_mmap_bytes=256 * 1024**2,
        mem_info_override=override,
    )
    assert 1 <= int(pool["num_workers"]) <= 6
    assert int(pool["rayon_threads_per_worker"]) >= 1
    assert int(pool["per_worker_budget_bytes"]) > 0
    assert isinstance(pool["env_recommendations"], dict)


def test_adjust_io_wavefront_shrink_hold_coalesce() -> None:
    import gribx

    def _wave_rows(res: dict[str, Any]) -> int:
        for k in (
            "next_wave_rows",
            "wave_rows",
            "recommended_wave_rows",
            "new_wave_rows",
            "target_wave_rows",
        ):
            if k in res:
                return int(res[k])
        raise AssertionError(f"Missing wave_rows key in {res!r}")

    def _action(res: dict[str, Any]) -> str:
        for k in ("action", "decision", "mode"):
            if k in res:
                return str(res[k]).lower()
        raise AssertionError(f"Missing action key in {res!r}")

    shrink = gribx.adjust_io_wavefront(
        current_wave_rows=16,
        current_wavefront_bytes=64 * 1024**2,
        per_message_bytes=4 * 1024**2,
        baseline_rss_bytes=100 * 1024**2,
        current_rss_bytes=450 * 1024**2,
        available_bytes=64 * 1024**2,
        budget_bytes=256 * 1024**2,
        estimated_working_set_bytes=512 * 1024**2,
        allow_coalesce=True,
        max_wave_rows=64,
    )
    assert _action(shrink) == "shrink"
    assert _wave_rows(shrink) < 16

    hold = gribx.adjust_io_wavefront(
        current_wave_rows=8,
        current_wavefront_bytes=32 * 1024**2,
        per_message_bytes=4 * 1024**2,
        baseline_rss_bytes=100 * 1024**2,
        current_rss_bytes=120 * 1024**2,
        available_bytes=2 * 1024**3,
        budget_bytes=512 * 1024**2,
        estimated_working_set_bytes=128 * 1024**2,
        allow_coalesce=False,
        max_wave_rows=32,
    )
    assert _action(hold) == "hold"
    assert _wave_rows(hold) == 8

    coalesce = gribx.adjust_io_wavefront(
        current_wave_rows=4,
        current_wavefront_bytes=16 * 1024**2,
        per_message_bytes=4 * 1024**2,
        baseline_rss_bytes=100 * 1024**2,
        current_rss_bytes=104 * 1024**2,
        available_bytes=8 * 1024**3,
        budget_bytes=2 * 1024**3,
        estimated_working_set_bytes=256 * 1024**2,
        allow_coalesce=True,
        max_wave_rows=32,
    )
    assert _action(coalesce) == "coalesce"
    assert _wave_rows(coalesce) > 4


def test_resource_budget_fullpos_duck_typing_nested_and_asyncio_isolation() -> None:
    import gribx

    assert gribx.current_resource_budget() is None

    fullpos_worker_plan = {
        "num_workers": 4,
        "rayon_threads_per_worker": 2,
        "per_worker_budget_bytes": 512 * 1024**2,
        "shared_mmap_bytes": 64 * 1024**2,
        "extra_private_bytes": 16 * 1024**2,
        "env_recommendations": {
            "FULLPOS_NUM_WORKERS": "4",
            "SKYBORN_NUM_WORKERS": "4",
            "RAYON_NUM_THREADS": "2",
        },
    }
    fullpos_stream_plan = {
        "num_workers": 2,
        "rayon_threads_per_worker": 3,
        "budget_bytes": 256 * 1024**2,
        "wavefront_bytes": 32 * 1024**2,
        "shared_mmap_bytes": 8 * 1024**2,
        "extra_private_bytes": 4 * 1024**2,
    }

    with gribx.resource_budget(fullpos_worker_plan) as outer:
        assert outer["num_workers"] == 4
        assert outer["max_threads"] == 2
        assert outer["max_mem_bytes"] == (512 + 16) * 4 * 1024**2 + 64 * 1024**2
        assert outer["per_worker_budget_bytes"] == 512 * 1024**2
        assert outer["shared_mmap_bytes"] == 64 * 1024**2
        assert outer["extra_private_bytes"] == 16 * 1024**2
        assert gribx.current_resource_budget() == outer

        with pytest.raises(RuntimeError, match="boom"):
            with gribx.resource_budget(fullpos_stream_plan) as inner:
                assert inner["num_workers"] == 2
                assert inner["max_threads"] == 3
                assert inner["max_mem_bytes"] == (256 + 4) * 2 * 1024**2 + 8 * 1024**2
                assert inner["per_worker_budget_bytes"] == 256 * 1024**2
                assert inner["wavefront_bytes"] == 32 * 1024**2
                raise RuntimeError("boom")

        assert gribx.current_resource_budget() == outer

        # Attribute-based dataclass plan objects (matching FullPos WorkerPoolPlan) work too.
        @dataclass(frozen=True, slots=True)
        class _DataclassPlan:
            num_workers: int
            rayon_threads_per_worker: int
            per_worker_budget_bytes: int
            estimated_total_rss_bytes: int
            shared_mmap_bytes: int
            extra_private_bytes: int

        dc_plan = _DataclassPlan(
            num_workers=4,
            rayon_threads_per_worker=2,
            per_worker_budget_bytes=128 * 1024**2,
            estimated_total_rss_bytes=560 * 1024**2,
            shared_mmap_bytes=16 * 1024**2,
            extra_private_bytes=8 * 1024**2,
        )
        with gribx.resource_budget(dc_plan) as dc_scoped:
            assert dc_scoped["max_mem_bytes"] == 560 * 1024**2
            assert dc_scoped["per_worker_budget_bytes"] == 128 * 1024**2
            assert dc_scoped["num_workers"] == 4
            assert dc_scoped["max_threads"] == 2

        assert gribx.current_resource_budget() == outer

        with gribx.resource_budget(max_mem_bytes=128 * 1024**2) as tightened:
            assert tightened["max_mem_bytes"] == 128 * 1024**2
            assert tightened["num_workers"] == 4

        assert gribx.current_resource_budget() == outer

    assert gribx.current_resource_budget() is None

    async def _run_async() -> None:
        observed: dict[str, Any] = {}

        async def child_task() -> int | None:
            b = gribx.current_resource_budget()
            return b["max_mem_bytes"] if b else None

        async def worker_a() -> None:
            async with gribx.resource_budget(max_mem_bytes=111_000_000, num_workers=2):
                t = asyncio.create_task(child_task())
                await asyncio.sleep(0.01)
                observed["a_mid"] = gribx.current_resource_budget()
                observed["child"] = await t

        async def worker_b() -> None:
            await asyncio.sleep(0.005)
            observed["b_unscoped"] = gribx.current_resource_budget()
            with gribx.resource_budget(max_mem_bytes=222_000_000, num_workers=1):
                await asyncio.sleep(0.01)
                observed["b_scoped"] = gribx.current_resource_budget()
            observed["b_after"] = gribx.current_resource_budget()

        await asyncio.gather(worker_a(), worker_b())
        assert observed["a_mid"]["max_mem_bytes"] == 111_000_000
        assert observed["child"] == 111_000_000
        assert observed["b_unscoped"] is None
        assert observed["b_scoped"]["max_mem_bytes"] == 222_000_000
        assert observed["b_after"] is None

    asyncio.run(_run_async())
    assert gribx.current_resource_budget() is None


def test_host_lease_acquire_release_and_budget_exception_cleanup(tmp_path: Path) -> None:
    import gribx

    lease_dir = tmp_path / "leases"
    lease_dir.mkdir()
    assert gribx.active_host_leased_bytes(lease_dir=lease_dir) == 0

    with gribx.acquire_host_lease(4 * 1024**2, label="test-op", lease_dir=lease_dir) as lease:
        assert isinstance(lease, gribx.HostLease)
        assert lease.bytes == 4 * 1024**2
        assert lease.released is False
        assert Path(lease.path).exists()
        assert gribx.active_host_leased_bytes(lease_dir=lease_dir) >= 4 * 1024**2

    assert lease.released is True
    assert gribx.active_host_leased_bytes(lease_dir=lease_dir) == 0

    with pytest.raises(ValueError, match="abort"):
        with gribx.resource_budget(
            max_mem_bytes=8 * 1024**2,
            lease_bytes=2 * 1024**2,
            lease_label="scoped-test",
            lease_dir=lease_dir,
        ):
            assert gribx.active_host_leased_bytes(lease_dir=lease_dir) >= 2 * 1024**2
            raise ValueError("abort")

    assert gribx.active_host_leased_bytes(lease_dir=lease_dir) == 0
    assert gribx.current_resource_budget() is None


def test_grib_index_estimate_working_set_bytes(tmp_path: Path) -> None:
    import gribx

    path = tmp_path / "ws.grib2"
    n_msgs = _write_sample_grib(path, hours=3, levels=(500, 850), ni=16, nj=9)
    assert n_msgs == 6

    idx = gribx.GribIndex.open(str(path))
    ws_f32 = idx.estimate_working_set_bytes(dtype="float32")
    assert ws_f32["message_count"] == 6
    assert ws_f32["compressed_bytes"] > 0
    assert ws_f32["decoded_bytes"] == 6 * 16 * 9 * 4
    assert ws_f32["shared_mmap_bytes"] >= 0
    assert ws_f32["extra_private_bytes"] >= 0

    ws_sub_f64 = idx.estimate_working_set_bytes(indices=[0, 2], dtype="float64")
    assert ws_sub_f64["message_count"] == 2
    assert ws_sub_f64["decoded_bytes"] == 2 * 16 * 9 * 8


def test_plan_dataset_chunks_and_apply_preferred_chunks_plan(tmp_path: Path) -> None:
    dask = pytest.importorskip("dask")
    _ = dask
    import gribx

    dims = ("time", "isobaricInhPa", "latitude", "longitude")
    shape = (6, 4, 20, 40)
    # 1 message = 20 * 40 * 4 = 3,200 bytes.
    # Budget 25,600 bytes -> up to 8 messages -> full level=4 and time=2.
    chunks = gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4, max_mem_bytes=25_600)
    assert chunks == {"time": 2, "isobaricInhPa": 4, "latitude": 20, "longitude": 40}

    # Tight budget smaller than 1 message never splits horizontal dims.
    tight = gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4, max_mem_bytes=512)
    assert tight == {"time": 1, "isobaricInhPa": 1, "latitude": 20, "longitude": 40}

    # Duck-typed FullPos plan dict inside resource_budget.
    fp_plan = {
        "num_workers": 2,
        "rayon_threads_per_worker": 2,
        "per_worker_budget_bytes": 12_800,
    }
    with gribx.resource_budget(fp_plan):
        scoped_chunks = gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4)
    assert scoped_chunks == {"time": 1, "isobaricInhPa": 4, "latitude": 20, "longitude": 40}

    # Live xarray Dataset integration via open_dataset(..., chunks="plan").
    grib_path = tmp_path / "chunks_plan.grib2"
    _write_sample_grib(grib_path, hours=6, levels=(500, 850), ni=20, nj=10)
    # 1 message float32 = 20 * 10 * 4 = 800 bytes -> budget 3,200 bytes -> 4 msgs (level=2, time=2).
    with gribx.resource_budget(max_mem_bytes=3_200, num_workers=1):
        with gribx.open_dataset(grib_path, chunks="plan") as ds:
            assert ds["t"].chunks is not None
            assert ds["t"].chunks == ((2, 2, 2), (2,), (10,), (20,))

        # Existing chunk modes remain untouched.
        with gribx.open_dataset(grib_path, chunks={}) as ds_pref:
            assert ds_pref["t"].chunks == ((1, 1, 1, 1, 1, 1), (1, 1), (10,), (20,))


def test_grib_writer_estimate_buffer_and_wavefront_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gribx

    out_path = tmp_path / "wavefront.grib2"
    grid = _make_grid(ni=16, nj=9)
    n_msgs = 6
    vals = np.zeros((n_msgs, 9, 16), dtype=np.float32)
    metas = [
        {
            **grid,
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240701,
            "dataTime": h * 100,
            "step": 0,
        }
        for h in range(n_msgs)
    ]

    with gribx.GribWriter(out_path, no_warn=True) as writer:
        est = writer.estimate_buffer_bytes(
            message_count=n_msgs,
            points_per_message=16 * 9,
            bits_per_value=16,
            itemsize=4,
        )
        assert est["message_count"] == n_msgs
        assert est["points_per_message"] == 144
        assert est["input_bytes"] == n_msgs * 144 * 4
        assert est["encoded_bytes"] > 0
        assert est["total_bytes"] >= est["input_bytes"] + est["encoded_bytes"]
        assert est["wavefront_bytes"] >= 1
        assert est["recommended_batch_messages"] >= 1

        call_sizes: list[int] = []
        orig_rs = writer._rs

        class _SpyRs:
            def __getattr__(self, name: str) -> Any:
                return getattr(orig_rs, name)

            def write_batch_contiguous(self, arr_2d: Any, metas_list: Any, *args: Any, **kwargs: Any) -> int:
                call_sizes.append(int(arr_2d.shape[0]))
                return orig_rs.write_batch_contiguous(arr_2d, metas_list, *args, **kwargs)

        monkeypatch.setattr(writer, "_rs", _SpyRs())

        # Single-message footprint ~ 144*4 + 144*2 + 512 = 1376 bytes -> wavefront 2800 => 2 msgs/wave.
        with gribx.resource_budget(wavefront_bytes=2800):
            writer.write_batch(vals, metas, packing="simple", bits_per_value=16)

        assert call_sizes == [2, 2, 2]

    idx = gribx.GribIndex.open(str(out_path))
    assert len(idx) == n_msgs


def test_extraction_iterator_auto_and_budget_bounded(tmp_path: Path) -> None:
    import gribx

    path = tmp_path / "extract.grib2"
    n_msgs = _write_sample_grib(path, hours=4, levels=(500, 850), ni=16, nj=9)

    it_auto = gribx.ExtractionIterator(
        path,
        points=([0.0, 22.5], [0.0, 45.0]),
        batch_size="auto",
    )
    batches_auto = list(it_auto.iter_batches())
    recs_auto = [r for b in batches_auto for r in b]
    assert len(recs_auto) == n_msgs

    with gribx.resource_budget(max_mem_bytes=4096):
        it_tight = gribx.ExtractionIterator(
            path,
            points=([0.0], [0.0]),
            batch_size=16,
        )
        batches_tight = list(it_tight.iter_batches())
        assert sum(len(b) for b in batches_tight) == n_msgs
        assert all(len(b) <= 16 for b in batches_tight)


def test_remote_adaptive_window_bounds_concurrency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gribx
    from gribx import remote

    src_path = tmp_path / "remote_src.grib2"
    n_msgs = _write_sample_grib(src_path, hours=4, levels=(500, 850), ni=16, nj=9)
    raw = src_path.read_bytes()

    idx = gribx.GribIndex.open(str(src_path))
    entries = []
    for i, meta in enumerate(idx.metadata()):
        offset = int(meta["msgOffset"])
        next_offset = int(idx.metadata()[i + 1]["msgOffset"]) if i + 1 < n_msgs else len(raw)
        entries.append(
            {
                "offset": offset,
                "length": next_offset - offset,
                "shortName": meta["shortName"],
                "level": meta["level"],
                "typeOfLevel": meta["typeOfLevel"],
                "dataDate": meta["dataDate"],
                "dataTime": meta["dataTime"],
                "step": meta.get("endStep", meta.get("step", 0)),
            }
        )

    in_flight = 0
    max_observed = 0

    async def _fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        nonlocal in_flight, max_observed
        assert byte_range is not None
        in_flight += 1
        max_observed = max(max_observed, in_flight)
        await asyncio.sleep(0.002)
        in_flight -= 1
        start, end = byte_range
        return raw[start : end + 1]

    # Verify adaptive planner window clamps concurrency below max_concurrency.
    monkeypatch.setattr(
        remote,
        "_resolve_remote_window",
        lambda conc, chunk_b, **kw: max(1, min(conc, 2)),
    )

    out_async = tmp_path / "dl_async.grib2"
    stats = asyncio.run(
        gribx.download_remote_grib_async(
            "https://example.invalid/test.grib2",
            out_async,
            entries=entries,
            fetcher=_fetcher,
            max_gap_bytes=0,
            max_chunk_bytes=512,
            max_concurrency=8,
            validate=True,
        )
    )
    assert stats["written_messages"] == n_msgs
    assert max_observed <= 2

    # Also test real open_remote_async under an active resource_budget without monkeypatch.
    monkeypatch.undo()
    in_flight = 0
    max_observed = 0

    async def _run_open() -> Any:
        with gribx.resource_budget(max_mem_bytes=4 * 1024**2, wavefront_bytes=1024):
            return await gribx.open_remote_async(
                "https://example.invalid/test.grib2",
                entries=entries,
                fetcher=_fetcher,
                max_gap_bytes=0,
                max_chunk_bytes=2048,
                max_concurrency=3,
            )

    ds = asyncio.run(_run_open())
    try:
        assert "t" in ds
        assert max_observed <= 3
    finally:
        ds.close()


def test_resource_budget_duck_typed_thresholds_and_writer_wavefront(tmp_path: Path) -> None:
    import gribx

    duck_plan = {
        "num_workers": 4,
        "rayon_threads_per_worker": 32,
        "per_worker_budget_bytes": 512 * 1024**2,
        "wavefront_bytes": 128 * 1024**2,
        "low_ram_ceiling_bytes": 0,
        "max_wavefront_bytes": 128 * 1024**2,
    }
    with gribx.resource_budget(duck_plan) as scoped:
        assert scoped["max_threads"] == 32
        assert scoped["wavefront_bytes"] == 128 * 1024**2
        assert scoped["low_ram_ceiling_bytes"] == 0
        assert scoped["max_wavefront_bytes"] == 128 * 1024**2
        with gribx.GribWriter(tmp_path / "wf128.grib2", no_warn=True) as writer:
            est = writer.estimate_buffer_bytes(message_count=10, points_per_message=1000)
            assert est["wavefront_bytes"] == 128 * 1024**2


def test_configurable_thresholds_and_fullpos_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    # 1. low_ram_ceiling_bytes=0 and GRIBX_LOW_RAM_CEILING_BYTES=0 disable 32 GiB clamping.
    low_ram_override = {
        "total_bytes": 16 * 1024**3,
        "available_bytes": 12 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "compressed_bytes": 256 * 1024**2,
        "logical_cpus": 8,
        "allocation_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
    }
    clamped_pool = gribx.plan_worker_pool(
        task_count=4,
        per_worker_base_bytes=128 * 1024**2,
        mem_info_override=low_ram_override,
    )
    assert clamped_pool["low_ram_clamped"] is True

    unclamped_arg = gribx.plan_worker_pool(
        task_count=4,
        per_worker_base_bytes=128 * 1024**2,
        mem_info_override=low_ram_override,
        low_ram_ceiling_bytes=0,
    )
    assert unclamped_arg["low_ram_clamped"] is False
    assert unclamped_arg["num_workers"] > 1

    monkeypatch.setenv("GRIBX_LOW_RAM_CEILING_BYTES", "0")
    unclamped_env = gribx.plan_worker_pool(
        task_count=4,
        per_worker_base_bytes=128 * 1024**2,
        mem_info_override=low_ram_override,
    )
    assert unclamped_env["low_ram_clamped"] is False
    assert unclamped_env["num_workers"] > 1
    monkeypatch.delenv("GRIBX_LOW_RAM_CEILING_BYTES")

    # 3. max_wavefront_bytes=128 MiB & resource_budget(wavefront_bytes=128 MiB) surpass 48 MiB default cap.
    big_mem_override = {
        "total_bytes": 256 * 1024**3,
        "available_bytes": 192 * 1024**3,
        "process_rss_bytes": 128 * 1024**2,
        "compressed_bytes": 512 * 1024**2,
        "logical_cpus": 64,
        "allocation_cpus": 64,
        "physical_cpus": 32,
        "numa_nodes": 2,
    }
    default_plan = gribx.plan_io_budget(
        message_count=200,
        points_per_message=1_000_000,
        itemsize=4,
        mem_info_override=big_mem_override,
    )
    assert default_plan["wavefront_bytes"] <= 48 * 1024**2

    expanded_plan = gribx.plan_io_budget(
        message_count=200,
        points_per_message=1_000_000,
        itemsize=4,
        mem_info_override=big_mem_override,
        max_wavefront_bytes=128 * 1024**2,
    )
    assert 48 * 1024**2 < expanded_plan["wavefront_bytes"] <= 128 * 1024**2

    with gribx.resource_budget(wavefront_bytes=128 * 1024**2, max_wavefront_bytes=128 * 1024**2):
        cur = gribx.current_resource_budget()
        assert cur is not None and cur["wavefront_bytes"] == 128 * 1024**2

    # 4. resource_budget(max_threads=32) & RAYON_NUM_THREADS=32 bypass auto 16-thread cap.
    with gribx.resource_budget(max_threads=32):
        scoped_32 = gribx.plan_io_budget(
            message_count=8,
            points_per_message=10_000,
            mem_info_override=big_mem_override,
        )
        assert scoped_32["rayon_threads_per_worker"] == 32

    monkeypatch.setenv("RAYON_NUM_THREADS", "32")
    env_32 = gribx.plan_io_budget(
        message_count=8,
        points_per_message=10_000,
        mem_info_override=big_mem_override,
    )
    assert env_32["rayon_threads_per_worker"] == 32
    monkeypatch.delenv("RAYON_NUM_THREADS")

    # 5. compressed_bytes + numa_aligned parity with FullPos#70.
    probe = gribx.probe_system_memory()
    assert "compressed_bytes" in probe
    if sys.platform == "darwin":
        assert isinstance(probe["compressed_bytes"], int) and probe["compressed_bytes"] >= 0

    numa_pool = gribx.plan_worker_pool(
        task_count=16,
        per_worker_base_bytes=64 * 1024**2,
        mem_info_override=big_mem_override,
    )
    assert isinstance(numa_pool["numa_aligned"], bool)
    assert numa_pool["numa_aligned"] is True
    assert isinstance(expanded_plan["numa_aligned"], bool)


def test_ultra_low_ram_plan_dataset_chunks_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx
    from gribx import planner

    dims = ("time", "isobaricInhPa", "latitude", "longitude")
    shape = (8, 4, 20, 40)

    # Pure-Python fallback / duck-typed ultra-low-RAM host (< 4 GiB) keeps all leading dims at 1.
    ultra_budget = {
        "total_bytes": 4 * 1024**3,
        "available_bytes": 2 * 1024**3,
        "per_worker_budget_bytes": 512 * 1024**2,
        "ultra_low_ram_clamped": True,
    }
    assert gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4, budget=ultra_budget) == {
        "time": 1,
        "isobaricInhPa": 1,
        "latitude": 20,
        "longitude": 40,
    }

    # Explicit ultra_low_ram_ceiling_bytes=0 disables downshift on the fallback path too.
    unclamped_budget = {
        "total_bytes": 4 * 1024**3,
        "available_bytes": 2 * 1024**3,
        "per_worker_budget_bytes": 64 * 1024,
    }
    coalesced = gribx.plan_dataset_chunks(
        dims,
        shape,
        geo_ndim=2,
        itemsize=4,
        budget=unclamped_budget,
        ultra_low_ram_ceiling_bytes=0,
    )
    assert coalesced["isobaricInhPa"] > 1

    # Mocked plan_io_budget ultra_low_ram_clamped=True forces leading dims == 1.
    monkeypatch.setattr(
        planner,
        "_get_rs_attr",
        lambda name: (
            (lambda *a, **kw: {"ultra_low_ram_clamped": True, "wavefront_bytes": 16 * 1024**2})
            if name == "plan_io_budget"
            else None
        ),
    )
    assert gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4) == {
        "time": 1,
        "isobaricInhPa": 1,
        "latitude": 20,
        "longitude": 40,
    }


def test_ultra_low_ram_clamping_rust_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    dims = ("time", "isobaricInhPa", "latitude", "longitude")
    shape = (8, 4, 20, 40)

    for total_gib, avail_gib in ((2, 1), (4, 2)):
        mem = {
            "total_bytes": total_gib * 1024**3,
            "available_bytes": avail_gib * 1024**3,
            "process_rss_bytes": 64 * 1024**2,
            "logical_cpus": 4,
            "allocation_cpus": 4,
            "physical_cpus": 2,
            "numa_nodes": 1,
        }
        plan = gribx.plan_io_budget(
            message_count=64,
            points_per_message=800,
            itemsize=4,
            mem_info_override=mem,
        )
        assert plan["ultra_low_ram_clamped"] is True
        assert plan["decode_wave_rows"] == 1
        assert plan["extraction_batch_size"] == 1
        assert gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=4, budget=plan) == {
            "time": 1,
            "isobaricInhPa": 1,
            "latitude": 20,
            "longitude": 40,
        }

        unclamped = gribx.plan_io_budget(
            message_count=64,
            points_per_message=800,
            itemsize=4,
            mem_info_override=mem,
            ultra_low_ram_ceiling_bytes=0,
        )
        assert unclamped["ultra_low_ram_clamped"] is False
        assert unclamped["decode_wave_rows"] > 1
        assert (
            gribx.plan_dataset_chunks(
                dims,
                shape,
                geo_ndim=2,
                itemsize=4,
                budget=unclamped,
                ultra_low_ram_ceiling_bytes=0,
            )["isobaricInhPa"]
            > 1
        )

    monkeypatch.setenv("GRIBX_ULTRA_LOW_RAM_CEILING_BYTES", "0")
    env_unclamped = gribx.plan_io_budget(
        message_count=64,
        points_per_message=800,
        itemsize=4,
        mem_info_override={
            "total_bytes": 2 * 1024**3,
            "available_bytes": 1 * 1024**3,
            "process_rss_bytes": 64 * 1024**2,
            "logical_cpus": 4,
            "allocation_cpus": 4,
            "physical_cpus": 2,
            "numa_nodes": 1,
        },
    )
    assert env_unclamped["ultra_low_ram_clamped"] is False
    monkeypatch.delenv("GRIBX_ULTRA_LOW_RAM_CEILING_BYTES")

    normal_plan = gribx.plan_io_budget(
        message_count=64,
        points_per_message=800,
        itemsize=4,
        mem_info_override={
            "total_bytes": 16 * 1024**3,
            "available_bytes": 12 * 1024**3,
            "process_rss_bytes": 64 * 1024**2,
            "logical_cpus": 8,
            "allocation_cpus": 8,
            "physical_cpus": 4,
            "numa_nodes": 1,
        },
    )
    assert normal_plan["ultra_low_ram_clamped"] is False


def test_resource_budget_fullpos_preserves_per_worker_budget_without_double_division() -> None:
    import gribx

    @dataclass(frozen=True, slots=True)
    class _WorkerPoolPlan:
        num_workers: int
        rayon_threads_per_worker: int
        per_worker_budget_bytes: int
        estimated_total_rss_bytes: int
        shared_mmap_bytes: int
        extra_private_bytes: int

    high_mem_override = {
        "total_bytes": 64 * 1024**3,
        "available_bytes": 48 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 16,
        "allocation_cpus": 16,
        "physical_cpus": 8,
        "numa_nodes": 1,
    }
    fp_dict = {
        "num_workers": 4,
        "rayon_threads_per_worker": 2,
        "per_worker_budget_bytes": 128 * 1024**2,
        "estimated_total_rss_bytes": 560 * 1024**2,
        "shared_mmap_bytes": 16 * 1024**2,
        "extra_private_bytes": 8 * 1024**2,
    }
    fp_no_total = {
        "num_workers": 4,
        "rayon_threads_per_worker": 2,
        "per_worker_budget_bytes": 128 * 1024**2,
        "shared_mmap_bytes": 16 * 1024**2,
        "extra_private_bytes": 8 * 1024**2,
    }
    fp_dataclass = _WorkerPoolPlan(**fp_dict)

    for candidate in (fp_dict, fp_no_total, fp_dataclass):
        with gribx.resource_budget(candidate):
            p = gribx.plan_io_budget(100, 10000, mem_info_override=high_mem_override)
            assert p["per_worker_budget_bytes"] == 128 * 1024**2
            assert p["ultra_low_ram_clamped"] is False
            assert p["decode_wave_rows"] > 1
            assert p["extraction_batch_size"] > 1

            p_live = gribx.plan_io_budget(100, 10000, use_cooperative_leases=False)
            assert p_live["per_worker_budget_bytes"] == 128 * 1024**2


def test_pathless_plan_io_budget_skips_cwd_probe_and_preserves_explicit_path(
    tmp_path: Path,
) -> None:
    import gribx
    from gribx.planner import IoBudgetPlan

    high_mem = {
        "total_bytes": 64 * 1024**3,
        "available_bytes": 48 * 1024**3,
        "process_rss_bytes": 64 * 1024**2,
        "logical_cpus": 16,
        "allocation_cpus": 16,
        "physical_cpus": 8,
        "numa_nodes": 1,
    }

    plan = gribx.plan_io_budget(
        message_count=1,
        max_chunk_bytes=4096,
        mem_info_override=high_mem,
    )
    assert set(plan.keys()) == set(IoBudgetPlan.__annotations__.keys())
    assert plan["storage_probe_source"] == "no_target_path"
    assert plan["storage_filesystem_kind"] == "unknown"
    assert plan["storage_medium"] == "unknown"
    assert plan["storage_io_cap"] is None
    assert not any("Storage medium" in w for w in plan["warnings"])
    assert plan["warnings"] == []

    empty_path_plan = gribx.plan_io_budget(
        message_count=1,
        max_chunk_bytes=4096,
        mem_info_override=high_mem,
        path="",
    )
    assert empty_path_plan["storage_probe_source"] == "no_target_path"
    assert empty_path_plan["storage_filesystem_kind"] == "unknown"
    assert empty_path_plan["storage_medium"] == "unknown"
    assert empty_path_plan["storage_io_cap"] is None

    direct_probe = gribx.probe_storage_medium(tmp_path)
    explicit_plan = gribx.plan_io_budget(
        message_count=1,
        max_chunk_bytes=4096,
        mem_info_override=high_mem,
        path=tmp_path,
    )
    assert explicit_plan["storage_probe_source"] == direct_probe["probe_source"]
    assert explicit_plan["storage_probe_source"] != "no_target_path"
    assert explicit_plan["storage_filesystem_kind"] == direct_probe["filesystem_kind"]
    assert explicit_plan["storage_medium"] == direct_probe["medium"]
    assert explicit_plan["storage_read_strategy"] == direct_probe["read_strategy"]

    cwd_probe = gribx.probe_storage_medium(None)
    assert cwd_probe["probe_source"] != "no_target_path"
    assert Path(cwd_probe["path"]).resolve() == Path.cwd().resolve()

    # Warm one-time process topology/parallelism caches before timing 200 pathless calls.
    _ = gribx.plan_io_budget(message_count=1, max_chunk_bytes=4096)

    override_best_ms = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        override_plans = [
            gribx.plan_io_budget(
                message_count=1,
                max_chunk_bytes=4096,
                mem_info_override=high_mem,
            )
            for _ in range(200)
        ]
        override_best_ms = min(override_best_ms, (time.perf_counter() - t0) * 1000.0)
    assert len(override_plans) == 200
    assert all(p["storage_probe_source"] == "no_target_path" for p in override_plans)
    assert override_best_ms < 50.0, (
        f"200 pathless override plan_io_budget calls took {override_best_ms:.2f} ms (limit < 50 ms)"
    )

    live_best_ms = float("inf")
    plans: list[Any] = []
    for _ in range(3):
        t0 = time.perf_counter()
        plans = [gribx.plan_io_budget(message_count=1, max_chunk_bytes=4096) for _ in range(200)]
        live_best_ms = min(live_best_ms, (time.perf_counter() - t0) * 1000.0)
    assert len(plans) == 200
    assert all(p["storage_probe_source"] == "no_target_path" for p in plans)
    assert all(p["storage_filesystem_kind"] == "unknown" for p in plans)
    assert all(p["storage_medium"] == "unknown" for p in plans)
    assert all(p["storage_io_cap"] is None for p in plans)
    assert all(not any("Storage medium" in w for w in p["warnings"]) for p in plans)
    assert live_best_ms < 250.0, (
        f"200 pathless live plan_io_budget calls took {live_best_ms:.2f} ms (limit < 250 ms)"
    )


def test_plan_dataset_chunks_does_not_double_divide_per_worker_budget() -> None:
    import gribx
    from gribx import planner

    dims = ("time", "latitude", "longitude")
    shape = (1000, 100, 100)

    # Synthetic IoBudgetPlan-shaped dict with per-worker budget_bytes=2_000_000:
    # must NOT divide by num_workers=4 again (2_000_000 // 20_000 = 100, not 25).
    c_no_workers = gribx.plan_dataset_chunks(
        dims, shape, geo_ndim=2, itemsize=2, budget={"budget_bytes": 2_000_000}
    )
    c_with_workers = gribx.plan_dataset_chunks(
        dims, shape, geo_ndim=2, itemsize=2, budget={"budget_bytes": 2_000_000}, num_workers=4
    )
    assert c_no_workers == c_with_workers
    assert c_with_workers["time"] == 100

    # Real plan_io_budget with num_workers=4 and explicit_max_mem_bytes=400_000_000:
    # per_worker_budget_bytes == budget_bytes == 100_000_000; passing num_workers=4 matches num_workers=None.
    mem_override = {
        "total_bytes": 16 * 1024**3,
        "available_bytes": 8 * 1024**3,
        "process_rss_bytes": 0,
        "logical_cpus": 8,
        "allocation_cpus": 8,
        "physical_cpus": 4,
        "numa_nodes": 1,
    }
    plan = gribx.plan_io_budget(
        num_workers=4,
        explicit_max_mem_bytes=400_000_000,
        mem_info_override=mem_override,
        ultra_low_ram_ceiling_bytes=0,
    )
    assert plan["per_worker_budget_bytes"] == 100_000_000
    assert plan["budget_bytes"] == 100_000_000

    b_none, _ = planner._resolve_per_worker_chunk_budget(
        total_messages=1000,
        geo_points=10_000,
        itemsize=2,
        max_mem_bytes=None,
        num_workers=None,
        budget=plan,
    )
    b_four, _ = planner._resolve_per_worker_chunk_budget(
        total_messages=1000,
        geo_points=10_000,
        itemsize=2,
        max_mem_bytes=None,
        num_workers=4,
        budget=plan,
    )
    assert b_none == b_four
    assert gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=2, budget=plan, num_workers=4) == (
        gribx.plan_dataset_chunks(dims, shape, geo_ndim=2, itemsize=2, budget=plan)
    )

    # Explicit worker-count change (num_workers=8 != plan["num_workers"]=4) scales total 400MB -> 50MB
    b_eight, _ = planner._resolve_per_worker_chunk_budget(
        total_messages=1000,
        geo_points=10_000,
        itemsize=2,
        max_mem_bytes=None,
        num_workers=8,
        budget=plan,
    )
    assert b_eight == min(50_000_000, int(plan["wavefront_bytes"]))
