"""Unit and integration tests for pre-allocated parallel decoding in ``GribxMultiFileArray``."""

from __future__ import annotations

import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import mfdataset as mf_mod
from gribx.mfdataset import GribxMultiFileArray


def _make_grid(ni: int = 24, nj: int = 13) -> dict[str, Any]:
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


def _make_field(nj: int, ni: int, *, seed: int, with_nan: bool = False) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 260.0 + 10.0 * np.sin(0.2 * jj + 0.1 * seed) + 5.0 * np.cos(0.15 * ii - 0.2 * seed)
    vals = np.round(vals, 2)
    if with_nan:
        vals[::4, ::5] = np.nan
    return vals


def _write_single_step_files(
    tmp_path: Path,
    n_files: int,
    *,
    nj: int = 13,
    ni: int = 24,
    with_nan: bool = False,
    packing: str = "ccsds",
) -> tuple[list[Path], Path]:
    grid = _make_grid(ni, nj)
    files: list[Path] = []
    chunks: list[bytes] = []
    for idx in range(n_files):
        vals = _make_field(nj, ni, seed=idx + 1, with_nan=with_nan)
        raw = gribx.encode_grib2_message(
            vals,
            {
                **grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601 + (idx // 24),
                "dataTime": (idx % 24) * 100,
                "step": 0,
            },
            packing=packing,
            bits_per_value=16,
        )
        fpath = tmp_path / f"f_{idx:03d}.grib2"
        fpath.write_bytes(raw)
        files.append(fpath)
        chunks.append(raw)
    combined = tmp_path / "combined.grib2"
    combined.write_bytes(b"".join(chunks))
    return files, combined


def _write_multi_step_files(
    tmp_path: Path,
    file_hours: list[list[int]],
    *,
    nj: int = 11,
    ni: int = 18,
) -> tuple[list[Path], Path]:
    grid = _make_grid(ni, nj)
    files: list[Path] = []
    all_chunks: list[bytes] = []
    for f_i, hours in enumerate(file_hours):
        msgs: list[bytes] = []
        for h in hours:
            vals = _make_field(nj, ni, seed=h + 1)
            msgs.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "surface",
                        "level": 0,
                        "dataDate": 20240601 + (h // 24),
                        "dataTime": (h % 24) * 100,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        payload = b"".join(msgs)
        fpath = tmp_path / f"multi_{f_i:02d}.grib2"
        fpath.write_bytes(payload)
        files.append(fpath)
        all_chunks.append(payload)
    combined = tmp_path / "multi_combined.grib2"
    combined.write_bytes(b"".join(all_chunks))
    return files, combined


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mfdataset_slices_gribjump_and_nan_parity(tmp_path: Path, dtype: Any) -> None:
    files, combined = _write_single_step_files(tmp_path, n_files=8, nj=17, ni=28, with_nan=True)
    with (
        xr.open_dataset(combined, engine="gribx", backend_kwargs={"values_dtype": dtype}) as ds_ref,
        gribx.open_mfdataset(
            files, parallel=True, chunks=None, backend_kwargs={"values_dtype": dtype}
        ) as ds_mf,
    ):
        ref = ds_ref["t"].values
        assert ref.dtype == np.dtype(dtype)

        # Full contiguous, sub-range, strided, negative step, single-file, empty
        for t_idx in [
            slice(None),
            slice(1, 6),
            slice(0, 8, 2),
            slice(1, 8, 3),
            slice(None, None, -1),
            slice(6, 1, -2),
            slice(3, 4),
            slice(5, 5),
            4,
            -1,
        ]:
            got = ds_mf["t"].isel(time=t_idx).values
            exp = ref[t_idx]
            assert got.dtype == np.dtype(dtype)
            assert got.shape == exp.shape
            np.testing.assert_allclose(got, exp, rtol=0.0, atol=0.0, equal_nan=True)

        # Regional GribJump slices combined with contiguous, strided, and negative time slices
        for t_idx in [slice(None), slice(1, 7, 2), slice(7, 0, -2)]:
            got_reg = ds_mf["t"].isel(time=t_idx, latitude=slice(3, 12), longitude=slice(5, 21)).values
            exp_reg = ref[t_idx, 3:12, 5:21]
            assert got_reg.dtype == np.dtype(dtype)
            np.testing.assert_allclose(got_reg, exp_reg, rtol=0.0, atol=0.0, equal_nan=True)

            got_step_reg = (
                ds_mf["t"].isel(time=t_idx, latitude=slice(2, 15, 3), longitude=slice(4, 24, 4)).values
            )
            exp_step_reg = ref[t_idx, 2:15:3, 4:24:4]
            np.testing.assert_allclose(got_step_reg, exp_step_reg, rtol=0.0, atol=0.0, equal_nan=True)


def test_mfdataset_multi_step_per_file_strided_and_negative_slices(tmp_path: Path) -> None:
    files, combined = _write_multi_step_files(tmp_path, [[0, 1, 2], [3, 4, 5, 6], [7, 8]])
    with (
        xr.open_dataset(combined, engine="gribx", backend_kwargs={"values_dtype": np.float64}) as ds_ref,
        gribx.open_mfdataset(
            files, parallel=True, chunks=None, backend_kwargs={"values_dtype": np.float64}
        ) as ds_mf,
    ):
        ref = ds_ref["t"].values
        for t_idx in [
            slice(None),
            slice(1, 8),
            slice(3, 6),  # single-file multi-element contiguous
            slice(0, 9, 2),
            slice(1, 9, 3),
            slice(3, 7, 2),  # single-file strided
            slice(None, None, -1),
            slice(8, 0, -2),
            slice(6, 2, -1),  # single-file negative step hitting local index 0
            slice(5, 3, -1),  # single-file negative step not hitting 0
            slice(4, 4),
        ]:
            got = ds_mf["t"].isel(time=t_idx).values
            exp = ref[t_idx]
            assert got.shape == exp.shape
            np.testing.assert_allclose(got, exp, rtol=0.0, atol=0.0, equal_nan=True)


def test_mfdataset_new_axis_and_non_zero_concat_axis_and_dtype_promotion() -> None:
    arr0 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    arr1 = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) + 100.25
    arr2 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4) + 200.0
    arr3 = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) + 300.5

    # 1. new_axis=True with mixed float32/float64 promotion
    mf_new = GribxMultiFileArray([arr0, arr1, arr2, arr3], 0, new_axis=True)  # type: ignore[arg-type]
    ref_new = np.stack([arr0, arr1, arr2, arr3], axis=0)
    assert mf_new.dtype == np.float64
    for key in [
        (slice(None), slice(None), slice(None), slice(None)),
        (slice(0, 4, 2), 1, slice(0, 3), slice(1, 4)),
        (slice(None, None, -1), slice(None), 2, slice(0, 4, 2)),
        (slice(1, 2), slice(None), slice(None), slice(None)),
        (slice(2, 2), slice(None), slice(None), slice(None)),
        (slice(None), slice(1, 1), slice(None), slice(None)),
        (2, 0, 1, 3),
        (-1, slice(None), 0, slice(None)),
    ]:
        got = mf_new._getitem(key)
        exp = ref_new[key]
        assert got.dtype == np.float64
        assert got.shape == exp.shape
        np.testing.assert_array_equal(got, exp)

    # 2. concat_axis=1 (non-zero concat axis) with integer prefix squeezing out_ax to 0 or keeping out_ax=1
    mf_ax1 = GribxMultiFileArray([arr0, arr1, arr2], 1, new_axis=False)  # type: ignore[arg-type]
    ref_ax1 = np.concatenate([arr0, arr1, arr2], axis=1)
    assert mf_ax1.dtype == np.float64
    for key in [
        (slice(None), slice(None), slice(None)),
        (slice(None), slice(1, 8), slice(1, 3)),
        (1, slice(0, 9, 2), slice(None)),
        (0, slice(8, 0, -2), 2),
        (slice(None), slice(None, None, -1), slice(0, 4, 2)),
        (slice(None), slice(4, 4), slice(None)),
        (slice(0, 0), slice(0, 9), slice(None)),
        (1, 5, slice(None)),
    ]:
        got = mf_ax1._getitem(key)
        exp = ref_ax1[key]
        assert got.dtype == np.float64
        assert got.shape == exp.shape
        np.testing.assert_array_equal(got, exp)


def test_mfdataset_unpickled_lazy_index_concurrent_reads(tmp_path: Path) -> None:
    files, combined = _write_single_step_files(tmp_path, n_files=6, nj=13, ni=20)
    with (
        xr.open_dataset(combined, engine="gribx", backend_kwargs={"values_dtype": np.float64}) as ds_ref,
        gribx.open_mfdataset(
            files, parallel=True, chunks=None, backend_kwargs={"values_dtype": np.float64}
        ) as ds_mf,
    ):
        expected = ds_ref["t"].values
        mf_arr = ds_mf["t"]._variable._data.array
        assert isinstance(mf_arr, GribxMultiFileArray)

        restored = pickle.loads(pickle.dumps(mf_arr))
        assert isinstance(restored, GribxMultiFileArray)
        assert all(arr._index is None for arr in restored.arrays)

        # Two external threads concurrently slice the same unpickled GribxMultiFileArray
        results: list[np.ndarray] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(2, timeout=2.0)

        def _reader(slc: slice) -> None:
            try:
                barrier.wait()
                full_key = (slc,) + (slice(None),) * (len(restored.shape) - 1)
                results.append(np.squeeze(restored._getitem(full_key)))
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_reader, args=(slice(None),))
        t2 = threading.Thread(target=_reader, args=(slice(None, None, -1),))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert not errors
        assert len(results) == 2
        assert all(arr._index is not None for arr in restored.arrays)
        got_sorted = sorted(results, key=lambda a: float(a[0, 0, 0]))
        exp_sorted = sorted([expected, expected[::-1]], key=lambda a: float(a[0, 0, 0]))
        for g, e in zip(got_sorted, exp_sorted):
            np.testing.assert_allclose(g, e, rtol=0.0, atol=0.0)


def test_mfdataset_executes_concurrently_without_stack_or_concatenate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test: fails if multi-file reads revert to serial execution or np.stack/np.concatenate."""
    monkeypatch.setattr(os, "cpu_count", lambda: 4)

    class _BarrierArray:
        def __init__(self, data: np.ndarray, barrier: threading.Barrier | None) -> None:
            self._data = data
            self.shape = data.shape
            self.dtype = data.dtype
            self._barrier = barrier

        def __getitem__(self, key: Any) -> np.ndarray:
            if self._barrier is not None:
                self._barrier.wait()
            return self._data[key]

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("np.stack / np.concatenate must not be called in _getitem_impl")

    monkeypatch.setattr(np, "stack", _forbid)
    monkeypatch.setattr(np, "concatenate", _forbid)

    # 1. Contiguous multi-file slice must run concurrently (Barrier(2) deadlocks if serial!)
    barrier_contig = threading.Barrier(2, timeout=2.0)
    a0 = _BarrierArray(np.full((1, 4, 5), 1.0, dtype=np.float32), barrier_contig)
    a1 = _BarrierArray(np.full((1, 4, 5), 2.0, dtype=np.float32), barrier_contig)
    mf_contig = GribxMultiFileArray([a0, a1], 0, new_axis=False)  # type: ignore[arg-type]
    out = mf_contig._getitem((slice(None), slice(None), slice(None)))
    assert out.shape == (2, 4, 5)
    assert float(out[0, 0, 0]) == 1.0 and float(out[1, 0, 0]) == 2.0

    # 2. Strided and negative-step slices also run concurrently without np.concatenate
    barrier_neg = threading.Barrier(2, timeout=2.0)
    b0 = _BarrierArray(np.full((1, 3, 3), 10.0, dtype=np.float32), barrier_neg)
    b1 = _BarrierArray(np.full((1, 3, 3), 20.0, dtype=np.float32), barrier_neg)
    mf_neg = GribxMultiFileArray([b0, b1], 0, new_axis=False)  # type: ignore[arg-type]
    out_neg = mf_neg._getitem((slice(None, None, -1), slice(None), slice(None)))
    assert float(out_neg[0, 0, 0]) == 20.0 and float(out_neg[1, 0, 0]) == 10.0

    # 3. new_axis=True runs concurrently without np.stack
    barrier_new = threading.Barrier(2, timeout=2.0)
    c0 = _BarrierArray(np.full((3, 3), 7.0, dtype=np.float32), barrier_new)
    c1 = _BarrierArray(np.full((3, 3), 8.0, dtype=np.float32), barrier_new)
    mf_new = GribxMultiFileArray([c0, c1], 0, new_axis=True)  # type: ignore[arg-type]
    out_new = mf_new._getitem((slice(None), slice(None), slice(None)))
    assert out_new.shape == (2, 3, 3)
    assert float(out_new[0, 0, 0]) == 7.0 and float(out_new[1, 0, 0]) == 8.0


def test_mfdataset_single_file_and_empty_bypass_thread_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_pool(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ThreadPoolExecutor must not be used for single-file or empty slices")

    monkeypatch.setattr(mf_mod, "ThreadPoolExecutor", _forbid_pool)

    arrs = [np.full((2, 3, 4), float(i), dtype=np.float32) for i in range(4)]
    mf = GribxMultiFileArray(arrs, 0, new_axis=False)  # type: ignore[arg-type]
    assert mf._getitem((3, slice(None), slice(None))).shape == (3, 4)
    assert mf._getitem((slice(2, 4), slice(None), slice(None))).shape == (2, 3, 4)
    assert mf._getitem((slice(2, 4, 2), slice(None), slice(None))).shape == (1, 3, 4)
    assert mf._getitem((slice(3, 1, -1), slice(None), slice(None))).shape == (2, 3, 4)
    assert mf._getitem((slice(2, 2), slice(None), slice(None))).shape == (0, 3, 4)
    assert mf._getitem((slice(0, 8), slice(1, 1), slice(None))).shape == (8, 0, 4)

    mf_new = GribxMultiFileArray(arrs, 0, new_axis=True)  # type: ignore[arg-type]
    assert mf_new._getitem((1, slice(None), slice(None), slice(None))).shape == (2, 3, 4)
    assert mf_new._getitem((slice(1, 2), slice(None), slice(None), slice(None))).shape == (1, 2, 3, 4)
    assert mf_new._getitem((slice(2, 2), slice(None), slice(None), slice(None))).shape == (0, 2, 3, 4)


def test_mfdataset_worker_pool_bounded_and_exception_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    observed_max_workers: list[int] = []
    real_executor = mf_mod.ThreadPoolExecutor

    class _TrackingExecutor(real_executor):  # type: ignore[valid-type, misc]
        def __init__(self, *args: Any, max_workers: int | None = None, **kwargs: Any) -> None:
            assert max_workers is not None
            observed_max_workers.append(max_workers)
            super().__init__(*args, max_workers=max_workers, **kwargs)

    monkeypatch.setattr(mf_mod, "ThreadPoolExecutor", _TrackingExecutor)

    # 1. Pool size is bounded by cpu_count (2) even with 12 files
    arrs = [np.full((1, 2, 2), float(i), dtype=np.float32) for i in range(12)]
    mf = GribxMultiFileArray(arrs, 0, new_axis=False)  # type: ignore[arg-type]
    out = mf._getitem((slice(None), slice(None), slice(None)))
    assert out.shape == (12, 2, 2)
    assert observed_max_workers == [2]

    # 2. Per-file exception propagates cleanly, cancels pending tasks, and joins in-flight workers
    started = threading.Event()
    finished = threading.Event()
    executed_tail: list[int] = []

    class _FailingOrSlowArray:
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self.shape = (1, 2, 2)
            self.dtype = np.dtype(np.float32)

        def __getitem__(self, key: Any) -> np.ndarray:
            if self._idx == 0:
                started.set()
                time.sleep(0.08)
                finished.set()
                return np.zeros((1, 2, 2), dtype=np.float32)
            if self._idx == 1:
                started.wait(timeout=2.0)
                raise ValueError("corrupted test slice")
            executed_tail.append(self._idx)
            return np.zeros((1, 2, 2), dtype=np.float32)

    failing_mf = GribxMultiFileArray([_FailingOrSlowArray(i) for i in range(10)], 0, new_axis=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="corrupted test slice"):
        failing_mf._getitem((slice(None), slice(None), slice(None)))

    # In-flight worker 0 must have been joined before returning, and tail tasks must be cancelled
    assert finished.is_set()
    assert len(executed_tail) < 8
