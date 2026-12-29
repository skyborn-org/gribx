"""Tests for GRIB-message-aligned preferred_chunks and hardened Dask distributed pickling."""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _make_regular_ll_grid(ni: int = 36, nj: int = 19) -> dict[str, Any]:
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
    }


def _make_field(nj: int, ni: int, *, seed: int = 0) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 255.0 + 12.0 * np.sin(0.14 * jj + 0.1 * seed) + 6.0 * np.cos(0.11 * ii - 0.15 * seed)
    return np.round(vals, 2).ravel()


def _make_reduced_gg_meta(*, short_name: str = "t", hour: int = 0) -> tuple[dict[str, Any], int]:
    pl = [18 + 4 * min(i, 19 - i) for i in range(20)]
    meta = {
        "gridType": "reduced_gg",
        "N": 10,
        "pl": pl,
        "latitudeOfFirstGridPointInDegrees": 83.0,
        "latitudeOfLastGridPointInDegrees": -83.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 351.0,
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": hour * 100,
        "step": 0,
    }
    return meta, sum(pl)


def _write_regular_ll_files(
    tmp_path: Path,
    *,
    hours: int = 4,
    levels: tuple[int, ...] = (500, 850),
    ni: int = 36,
    nj: int = 19,
    short_names: tuple[str, ...] = ("t",),
    packing: str = "simple",
) -> tuple[Path, list[Path]]:
    import gribx

    base_grid = _make_regular_ll_grid(ni=ni, nj=nj)
    files: list[Path] = []
    all_bytes: list[bytes] = []
    for hour in range(hours):
        msgs: list[bytes] = []
        for sname in short_names:
            for level in levels:
                seed = hour * 10 + level + (0 if sname == "t" else 100)
                vals = _make_field(nj, ni, seed=seed)
                meta = {
                    **base_grid,
                    "shortName": sname,
                    "typeOfLevel": "isobaricInhPa",
                    "level": level,
                    "dataDate": 20240601,
                    "dataTime": hour * 100,
                    "step": 0,
                }
                msgs.append(gribx.encode_grib2_message(vals, meta, packing=packing, bits_per_value=16))
        payload = b"".join(msgs)
        fpath = tmp_path / f"reg_{hour:02d}.grib2"
        fpath.write_bytes(payload)
        files.append(fpath)
        all_bytes.append(payload)

    combined = tmp_path / "reg_combined.grib2"
    combined.write_bytes(b"".join(all_bytes))
    return combined, files


def _write_reduced_gg_files(tmp_path: Path, *, hours: int = 4) -> tuple[Path, list[Path], int]:
    import gribx

    files: list[Path] = []
    all_bytes: list[bytes] = []
    n_pts = 0
    for hour in range(hours):
        meta, n_pts = _make_reduced_gg_meta(short_name="t", hour=hour)
        vals = 270.0 + hour + np.arange(n_pts, dtype=np.float64) * 0.05
        payload = gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)
        fpath = tmp_path / f"rgg_{hour:02d}.grib2"
        fpath.write_bytes(payload)
        files.append(fpath)
        all_bytes.append(payload)

    combined = tmp_path / "rgg_combined.grib2"
    combined.write_bytes(b"".join(all_bytes))
    return combined, files, n_pts


def test_preferred_chunks_metadata_regular_ll_and_reduced_gg(tmp_path: Path) -> None:
    import gribx

    ni, nj = 36, 19
    combined_ll, files_ll = _write_regular_ll_files(
        tmp_path, hours=4, levels=(500, 850), ni=ni, nj=nj, short_names=("t", "u")
    )

    with gribx.open_dataset(combined_ll) as ds:
        assert ds["t"].encoding["preferred_chunks"] == {
            "time": 1,
            "isobaricInhPa": 1,
            "latitude": nj,
            "longitude": ni,
        }

    ds_list = gribx.open_datasets(combined_ll)
    try:
        assert len(ds_list) >= 1
        for ds in ds_list:
            for vname in ds.data_vars:
                assert ds[vname].encoding["preferred_chunks"] == {
                    "time": 1,
                    "isobaricInhPa": 1,
                    "latitude": nj,
                    "longitude": ni,
                }
    finally:
        for ds in ds_list:
            ds.close()

    with gribx.open_mfdataset(files_ll) as ds_mf:
        assert ds_mf["t"].encoding["preferred_chunks"] == {
            "time": 1,
            "isobaricInhPa": 1,
            "latitude": nj,
            "longitude": ni,
        }

    combined_gg, files_gg, n_pts = _write_reduced_gg_files(tmp_path, hours=4)

    with gribx.open_dataset(combined_gg) as ds_gg:
        assert ds_gg["t"].encoding["preferred_chunks"] == {
            "time": 1,
            "values": n_pts,
        }

    ds_gg_list = gribx.open_datasets(combined_gg)
    try:
        assert ds_gg_list[0]["t"].encoding["preferred_chunks"] == {
            "time": 1,
            "values": n_pts,
        }
    finally:
        for ds in ds_gg_list:
            ds.close()

    with gribx.open_mfdataset(files_gg) as ds_gg_mf:
        assert ds_gg_mf["t"].encoding["preferred_chunks"] == {
            "time": 1,
            "values": n_pts,
        }


def test_tight_64kib_auto_chunking_never_splits_geographic_dims(tmp_path: Path) -> None:
    dask = pytest.importorskip("dask")
    import gribx

    # 180 x 120 float32 = 86,400 bytes per GRIB message (> 64 KiB) to stress-test auto chunking.
    ni, nj = 180, 120
    combined_ll, files_ll = _write_regular_ll_files(
        tmp_path, hours=4, levels=(500,), ni=ni, nj=nj, short_names=("t",)
    )
    combined_gg, files_gg, n_pts = _write_reduced_gg_files(tmp_path, hours=12)

    with dask.config.set({"array.chunk-size": "64KiB"}):
        with gribx.open_dataset(combined_ll, chunks="auto") as ds:
            assert ds["t"].chunksizes["latitude"] == (nj,)
            assert ds["t"].chunksizes["longitude"] == (ni,)
            assert ds["t"].chunksizes["time"] == (1, 1, 1, 1)

        with gribx.open_dataset(combined_ll, chunks={}) as ds_pref:
            assert ds_pref["t"].chunksizes["latitude"] == (nj,)
            assert ds_pref["t"].chunksizes["longitude"] == (ni,)
            assert ds_pref["t"].chunksizes["time"] == (1, 1, 1, 1)

        ds_list = gribx.open_datasets(combined_ll, chunks="auto")
        try:
            for ds in ds_list:
                for vname in ds.data_vars:
                    assert ds[vname].chunksizes["latitude"] == (nj,)
                    assert ds[vname].chunksizes["longitude"] == (ni,)
        finally:
            for ds in ds_list:
                ds.close()

        with gribx.open_mfdataset(files_ll, chunks="auto") as ds_mf:
            assert ds_mf["t"].chunksizes["latitude"] == (nj,)
            assert ds_mf["t"].chunksizes["longitude"] == (ni,)
            assert ds_mf["t"].chunksizes["time"] == (1, 1, 1, 1)

        with gribx.open_dataset(combined_gg, chunks="auto") as ds_gg:
            assert ds_gg["t"].chunksizes["values"] == (n_pts,)

        ds_gg_list = gribx.open_datasets(combined_gg, chunks="auto")
        try:
            assert ds_gg_list[0]["t"].chunksizes["values"] == (n_pts,)
        finally:
            for ds in ds_gg_list:
                ds.close()

        with gribx.open_mfdataset(files_gg, chunks="auto") as ds_gg_mf:
            assert ds_gg_mf["t"].chunksizes["values"] == (n_pts,)


def test_compact_pickle_and_cloudpickle_file_and_bytes_datasets(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    cloudpickle = pytest.importorskip("cloudpickle")
    import gribx

    # Build a multi-MB (> 2 MiB) regular_ll GRIB2 file to verify zero payload bloat in pickles.
    ni, nj = 360, 181
    combined_path, files = _write_regular_ll_files(
        tmp_path,
        hours=16,
        levels=(500, 850),
        ni=ni,
        nj=nj,
        short_names=("t",),
        packing="ieee",
    )
    assert combined_path.stat().st_size > 2 * 1024 * 1024

    with gribx.open_dataset(combined_path, chunks="auto", backend_kwargs={"values_dtype": np.float64}) as ds:
        # Unwrap MemoryCachedArray -> LazilyIndexedArray -> GribxBackendArray -> GribxOnDiskArray
        with gribx.open_dataset(combined_path, backend_kwargs={"values_dtype": np.float64}) as ds_raw:
            from gribx.hypercube import GribxOnDiskArray
            from gribx.xarray_plugin import GribxBackendArray

            cur = ds_raw["t"]._variable._data
            while not isinstance(cur, GribxBackendArray):
                cur = cur.array
            backend_arr = cur
            ondisk_arr = backend_arr.array
            assert isinstance(ondisk_arr, GribxOnDiskArray)

            for obj, label in (
                (ondisk_arr, "GribxOnDiskArray"),
                (backend_arr, "GribxBackendArray"),
                (ds_raw, "xr.Dataset(unchunked)"),
                (ds, "xr.Dataset(chunked)"),
            ):
                p_bytes = pickle.dumps(obj)
                cp_bytes = cloudpickle.dumps(obj)
                assert len(p_bytes) < 16 * 1024, f"{label} pickle too big: {len(p_bytes)} bytes"
                assert len(cp_bytes) < 16 * 1024, f"{label} cloudpickle too big: {len(cp_bytes)} bytes"

            # Verify zero I/O on unpickle until actual compute, then bit-exact full + regional GribJump slice.
            unpickled_ondisk = pickle.loads(pickle.dumps(ondisk_arr))
            assert unpickled_ondisk._index is None
            assert unpickled_ondisk.metas is None
            np.testing.assert_allclose(
                unpickled_ondisk[2, 1, 10:30, 20:50],
                ds_raw["t"]
                .isel(time=2, isobaricInhPa=1, latitude=slice(10, 30), longitude=slice(20, 50))
                .values,
                rtol=0.0,
                atol=0.0,
            )
            assert unpickled_ondisk._index is not None

            unpickled_backend = cloudpickle.loads(cloudpickle.dumps(backend_arr))
            assert unpickled_backend.datastore is None
            assert unpickled_backend.array._index is None

            unpickled_ds = cloudpickle.loads(cloudpickle.dumps(ds))
            reg_expected = ds_raw["t"].isel(latitude=slice(15, 45), longitude=slice(30, 90)).values
            np.testing.assert_allclose(
                unpickled_ds["t"].isel(latitude=slice(15, 45), longitude=slice(30, 90)).compute().values,
                reg_expected,
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(
                unpickled_ds["t"].isel(time=slice(0, 2)).compute().values,
                ds_raw["t"].isel(time=slice(0, 2)).values,
                rtol=0.0,
                atol=0.0,
            )

            with gribx.open_mfdataset(
                files,
                chunks="auto",
                parallel=True,
                backend_kwargs={"values_dtype": np.float64},
            ) as ds_mf:
                mf_pickle = pickle.dumps(ds_mf)
                mf_cpickle = cloudpickle.dumps(ds_mf)
                assert len(mf_pickle) < 16 * 1024, f"mf xr.Dataset pickle too big: {len(mf_pickle)}"
                assert len(mf_cpickle) < 16 * 1024, f"mf xr.Dataset cloudpickle too big: {len(mf_cpickle)}"
                unpickled_mf = pickle.loads(mf_pickle)
                np.testing.assert_allclose(
                    unpickled_mf["t"].isel(latitude=slice(15, 45), longitude=slice(30, 90)).compute().values,
                    reg_expected,
                    rtol=0.0,
                    atol=0.0,
                )

    # Bytes-backed + multi-field bundled GRIB2 message (verifying subIndex > 0 remapping!)
    ni_s, nj_s = 24, 13
    grid_s = _make_regular_ll_grid(ni=ni_s, nj=nj_s)
    t_vals = _make_field(nj_s, ni_s, seed=11)
    u_vals = _make_field(nj_s, ni_s, seed=22)
    m_t = gribx.encode_grib2_message(
        t_vals,
        {
            **grid_s,
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    m_u = gribx.encode_grib2_message(
        u_vals,
        {
            **grid_s,
            "shortName": "u",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    bundled_bytes = gribx._gribx_rs.bundle_grib2_messages([m_t, m_u])

    with gribx.open_dataset(
        bundled_bytes, chunks="auto", backend_kwargs={"values_dtype": np.float64}
    ) as ds_mem:
        expected_u = ds_mem["u"].compute().values
        np.testing.assert_allclose(expected_u, u_vals.reshape(nj_s, ni_s), atol=1e-2)
        ds_mem_roundtrip = cloudpickle.loads(cloudpickle.dumps(ds_mem))
        # Also test double round-trip of memory-backed dataset before computing
        ds_mem_roundtrip2 = pickle.loads(pickle.dumps(ds_mem_roundtrip))
        np.testing.assert_allclose(
            ds_mem_roundtrip2["u"].compute().values,
            expected_u,
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            ds_mem_roundtrip2["u"].isel(latitude=slice(2, 8), longitude=slice(4, 16)).compute().values,
            expected_u[2:8, 4:16],
            rtol=0.0,
            atol=0.0,
        )


_DISTRIBUTED_WORKER_SCRIPT = """
import gc
import os
import sys
from pathlib import Path

import distributed
import numpy as np

import gribx

sys.dont_write_bytecode = True

combined_path = Path(sys.argv[1])
files = [Path(p) for p in sys.argv[2:]]
nj = int(os.environ["GRIBX_TEST_NJ"])
ni = int(os.environ["GRIBX_TEST_NI"])
raw_bytes = combined_path.read_bytes()

with gribx.open_dataset(combined_path, chunks=None, backend_kwargs={"values_dtype": np.float64}) as ds_ref:
    ref_t = ds_ref["t"].values.copy()
    ref_u_reg = ds_ref["u"].isel(latitude=slice(4, 18), longitude=slice(8, 32)).values.copy()

cluster = distributed.LocalCluster(
    n_workers=2,
    threads_per_worker=1,
    processes=True,
    dashboard_address=None,
    silence_logs=50,
)
client = distributed.Client(cluster)
try:
    with gribx.open_dataset(
        combined_path,
        chunks="auto",
        backend_kwargs={"values_dtype": np.float64},
    ) as ds_single:
        assert ds_single["t"].chunksizes["latitude"] == (nj,)
        assert ds_single["t"].chunksizes["longitude"] == (ni,)
        got_t = ds_single["t"].compute().values
        got_u_reg = ds_single["u"].isel(latitude=slice(4, 18), longitude=slice(8, 32)).compute().values
        np.testing.assert_allclose(got_t, ref_t, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_u_reg, ref_u_reg, rtol=0.0, atol=0.0)

    with gribx.open_mfdataset(
        files,
        chunks="auto",
        parallel=True,
        backend_kwargs={"values_dtype": np.float64},
    ) as ds_mf:
        assert ds_mf["t"].chunksizes["latitude"] == (nj,)
        assert ds_mf["t"].chunksizes["longitude"] == (ni,)
        got_mf_t = ds_mf["t"].compute().values
        got_mf_u_reg = ds_mf["u"].isel(latitude=slice(4, 18), longitude=slice(8, 32)).compute().values
        np.testing.assert_allclose(got_mf_t, ref_t, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_mf_u_reg, ref_u_reg, rtol=0.0, atol=0.0)

    with gribx.open_dataset(
        raw_bytes,
        chunks="auto",
        backend_kwargs={"values_dtype": np.float64},
    ) as ds_mem:
        got_mem_reg = ds_mem["u"].isel(latitude=slice(4, 18), longitude=slice(8, 32)).compute().values
        np.testing.assert_allclose(got_mem_reg, ref_u_reg, rtol=0.0, atol=0.0)
finally:
    try:
        client.close(timeout=10)
    finally:
        cluster.close(timeout=10)
    gc.collect()
    sys.stdout.flush()
    sys.stderr.flush()
"""


def test_dask_distributed_client_open_dataset_and_mfdataset(tmp_path: Path) -> None:
    pytest.importorskip("dask")
    pytest.importorskip("distributed")

    ni, nj = 48, 25
    combined_path, files = _write_regular_ll_files(
        tmp_path,
        hours=6,
        levels=(500, 850),
        ni=ni,
        nj=nj,
        short_names=("t", "u"),
        packing="ccsds",
    )

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GRIBX_TEST_NI"] = str(ni)
    env["GRIBX_TEST_NJ"] = str(nj)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            _DISTRIBUTED_WORKER_SCRIPT,
            str(combined_path),
            *(str(p) for p in files),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"distributed subprocess exited {proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
