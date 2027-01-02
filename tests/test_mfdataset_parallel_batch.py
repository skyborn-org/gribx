"""Integration tests for Rust multi-file parallel batch decode and GribxMultiFileArray."""

from __future__ import annotations

import pickle
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import _gribx_rs
from gribx import mfdataset as mf_mod
from gribx.mfdataset import GribxMultiFileArray


def _make_regular_ll_grid(ni: int = 36, nj: int = 19, *, alt_scan: bool = False) -> dict[str, Any]:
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
        "alternativeRowScanning": 1 if alt_scan else 0,
    }


def _make_field(
    nj: int,
    ni: int,
    *,
    seed: int = 0,
    alt_scan: bool = False,
    with_nan: bool = False,
) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 250.0 + 15.0 * np.sin(0.15 * jj + 0.1 * seed) + 8.0 * np.cos(0.12 * ii - 0.2 * seed)
    vals = np.round(vals, 2)
    if with_nan:
        vals[::4, ::5] = np.nan
    if alt_scan:
        out = vals.copy()
        out[1::2, :] = out[1::2, ::-1]
        return out.ravel()
    return vals.ravel()


@pytest.mark.parametrize("packing", ["simple", "ieee", "ccsds", "complex", "complex_spatial"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("alt_scan", [False, True])
def test_decode_batch_multi_packings_dtypes_and_alt_scan(
    tmp_path: Path,
    packing: str,
    dtype: str,
    alt_scan: bool,
) -> None:
    ni, nj = 32, 16
    grid = _make_regular_ll_grid(ni, nj, alt_scan=alt_scan)
    indexes: list[_gribx_rs.GribIndex] = []
    expected_rows: list[np.ndarray] = []

    for f_i in range(4):
        p = tmp_path / f"f_{packing}_{dtype}_{alt_scan}_{f_i}.grib2"
        vals = _make_field(nj, ni, seed=f_i + 1, alt_scan=alt_scan, with_nan=(f_i == 2))
        raw = gribx.encode_grib2_message(
            vals,
            {
                **grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": f_i * 100,
                "step": 0,
            },
            packing=packing,
            bits_per_value=16,
        )
        p.write_bytes(raw)
        idx = gribx.GribIndex.open(str(p))
        indexes.append(idx)
        expected_rows.append(
            idx.decode_one(0, dtype=dtype, missing_value=float("nan"), apply_alternative_row_scan=True)
        )

    targets = [(indexes[0], 0), (indexes[2], 0), (indexes[1], 0), (indexes[3], 0), (indexes[0], 0)]
    out = _gribx_rs.decode_batch_multi(
        targets,
        dtype=dtype,
        missing_value=float("nan"),
        apply_alternative_row_scan=True,
    )
    assert out.dtype == np.dtype(dtype)
    assert out.shape == (5, nj * ni)
    expected = np.stack(
        [expected_rows[0], expected_rows[2], expected_rows[1], expected_rows[3], expected_rows[0]]
    )
    np.testing.assert_array_equal(out, expected)


def test_decode_batch_multi_filtered_indexes_and_validation(tmp_path: Path) -> None:
    ni, nj = 20, 10
    grid = _make_regular_ll_grid(ni, nj)
    files: list[Path] = []

    for f_i in range(3):
        chunks = []
        for sn in ("u", "t", "v"):
            for lvl in (500, 850):
                vals = _make_field(nj, ni, seed=f_i * 100 + lvl + (1 if sn == "t" else 50))
                chunks.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            **grid,
                            "shortName": sn,
                            "typeOfLevel": "isobaricInhPa",
                            "level": lvl,
                            "dataDate": 20240601,
                            "dataTime": f_i * 100,
                            "step": 0,
                        },
                        packing="simple",
                        bits_per_value=16,
                    )
                )
        p = tmp_path / f"filt_{f_i}.grib2"
        p.write_bytes(b"".join(chunks))
        files.append(p)

    # Open filtered GribIndex handles (populates orig_indices in Rust)
    filt_indexes = [gribx.GribIndex.open(str(p), filter_by_keys={"shortName": "t"}) for p in files]
    assert all(len(idx) == 2 for idx in filt_indexes)

    targets = [(filt_indexes[0], 0), (filt_indexes[0], 1), (filt_indexes[1], 1), (filt_indexes[2], 0)]
    out = _gribx_rs.decode_batch_multi(targets, dtype="float64", apply_alternative_row_scan=True)
    expected = np.stack(
        [
            idx.decode_batch([msg_i], dtype="float64", apply_alternative_row_scan=True)[0]
            for idx, msg_i in targets
        ]
    )
    np.testing.assert_array_equal(out, expected)

    # Empty targets
    empty = _gribx_rs.decode_batch_multi([], dtype="float32")
    assert empty.shape == (0, 0)
    assert empty.dtype == np.float32

    # Out-of-bounds index raises IndexError
    with pytest.raises(IndexError):
        _gribx_rs.decode_batch_multi([(filt_indexes[0], 99)])

    # Non-uniform grid point count raises ValueError
    small_grid = _make_regular_ll_grid(8, 5)
    p_small = tmp_path / "small.grib2"
    p_small.write_bytes(
        gribx.encode_grib2_message(
            _make_field(5, 8, seed=9),
            {
                **small_grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
    )
    idx_small = gribx.GribIndex.open(str(p_small))
    with pytest.raises(ValueError, match="uniform numberOfPoints"):
        _gribx_rs.decode_batch_multi([(filt_indexes[0], 0), (idx_small, 0)])


def test_mfdataset_slice_modes_use_rust_batch_without_stack_or_concat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 24, 13
    grid = _make_regular_ll_grid(ni, nj, alt_scan=True)
    files: list[Path] = []
    all_raw: list[bytes] = []

    # 6 files, 2 times per file (12 total), 2 levels -> tests contiguous, strided, negative-step, and int slicing
    for f_i in range(6):
        msgs = []
        for local_t in range(2):
            hour = f_i * 2 + local_t
            for lvl in (500, 850):
                vals = _make_field(nj, ni, seed=hour * 10 + lvl, alt_scan=True)
                msgs.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            **grid,
                            "shortName": "t",
                            "typeOfLevel": "isobaricInhPa",
                            "level": lvl,
                            "dataDate": 20240601,
                            "dataTime": hour * 100,
                            "step": 0,
                        },
                        packing="ccsds",
                        bits_per_value=16,
                    )
                )
        payload = b"".join(msgs)
        p = tmp_path / f"ts_{f_i:02d}.grib2"
        p.write_bytes(payload)
        files.append(p)
        all_raw.append(payload)

    combined_path = tmp_path / "combined.grib2"
    combined_path.write_bytes(b"".join(all_raw))

    ds_ref = xr.open_dataset(combined_path, engine="gribx", backend_kwargs={"values_dtype": np.float32})
    ds_mf = gribx.open_mfdataset(
        files,
        parallel=True,
        chunks=None,
        backend_kwargs={"values_dtype": np.float32},
    )

    try:
        ref = ds_ref["t"].values
        assert ref.shape == (12, 2, nj, ni)

        # Verify decode_batch_multi is called and np.stack/np.concatenate are NOT called on fast path
        batch_calls = 0
        orig_decode_multi = _gribx_rs.decode_batch_multi

        def spy_decode_multi(*args: Any, **kwargs: Any) -> np.ndarray:
            nonlocal batch_calls
            batch_calls += 1
            return orig_decode_multi(*args, **kwargs)

        def forbid_copy(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("np.stack / np.concatenate should not be called on multi-file fast path")

        monkeypatch.setattr(_gribx_rs, "decode_batch_multi", spy_decode_multi)
        monkeypatch.setattr(mf_mod.np, "stack", forbid_copy)
        monkeypatch.setattr(mf_mod.np, "concatenate", forbid_copy)

        # 1. Full contiguous slice
        np.testing.assert_array_equal(ds_mf["t"].values, ref)
        # 2. Sub-contiguous slice spanning multiple files with squeezed level int
        np.testing.assert_array_equal(ds_mf["t"].isel(time=slice(1, 9), isobaricInhPa=1).values, ref[1:9, 1])
        # 3. Strided slice across files
        np.testing.assert_array_equal(ds_mf["t"].isel(time=slice(0, 12, 3)).values, ref[0:12:3])
        # 4. Negative-step slice across files
        np.testing.assert_array_equal(ds_mf["t"].isel(time=slice(10, 1, -2)).values, ref[10:1:-2])
        # 5. Reversed full slice
        np.testing.assert_array_equal(ds_mf["t"].isel(time=slice(None, None, -1)).values, ref[::-1])

        assert batch_calls == 5
    finally:
        ds_ref.close()
        ds_mf.close()


def test_mfdataset_new_axis_and_inner_concat_axis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 16, 9
    grid = _make_regular_ll_grid(ni, nj)

    # Part A: concat_axis == 1 (concatenate along isobaricInhPa with time as axis 0)
    level_files: list[Path] = []
    all_raw: list[bytes] = []
    for f_i, lvl in enumerate((500, 700, 850)):
        msgs = []
        for hour in (0, 6):
            vals = _make_field(nj, ni, seed=lvl + hour * 7)
            msgs.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": lvl,
                        "dataDate": 20240601,
                        "dataTime": hour * 100,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        payload = b"".join(msgs)
        p = tmp_path / f"lvl_{f_i}.grib2"
        p.write_bytes(payload)
        level_files.append(p)
        all_raw.append(payload)

    combined = tmp_path / "lvl_combined.grib2"
    combined.write_bytes(b"".join(all_raw))

    ds_ref = xr.open_dataset(combined, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    ds_mf = gribx.open_mfdataset(
        level_files,
        combine="by_coords",
        chunks=None,
        backend_kwargs={"values_dtype": np.float64},
    )
    try:
        ds_ref_sorted = ds_ref.sortby("isobaricInhPa")
        ref = ds_ref_sorted["t"].values
        assert ref.shape == (2, 3, nj, ni)
        np.testing.assert_array_equal(ds_mf["isobaricInhPa"].values, ds_ref_sorted["isobaricInhPa"].values)
        np.testing.assert_array_equal(ds_mf["t"].values, ref)
        np.testing.assert_array_equal(
            ds_mf["t"].isel(time=1, isobaricInhPa=slice(None, None, -1)).values, ref[1, ::-1]
        )
        np.testing.assert_array_equal(ds_mf["t"].isel(isobaricInhPa=slice(0, 3, 2)).values, ref[:, ::2])
    finally:
        ds_ref.close()
        ds_mf.close()

    # Part B: new_axis=True directly via GribxMultiFileArray (e.g. stacking ensemble members)
    member_arrays = []
    ds_members = []
    for p in level_files:
        store = mf_mod.GribxDataStore(str(p), values_dtype=np.float64, squeeze=True)
        ds_m = mf_mod._decode_store_to_dataset(store)
        ds_members.append(ds_m)
        ondisk = mf_mod._unwrap_gribx_ondisk_array(ds_m._variables["t"]._data)
        assert ondisk is not None
        member_arrays.append(ondisk)

    try:
        expected_stack = np.stack([ds_m["t"].values for ds_m in ds_members], axis=0)
        mf_new = GribxMultiFileArray(member_arrays, concat_axis=0, new_axis=True)

        batch_calls = 0
        orig_decode_multi = _gribx_rs.decode_batch_multi

        def spy_decode_multi(*args: Any, **kwargs: Any) -> np.ndarray:
            nonlocal batch_calls
            batch_calls += 1
            return orig_decode_multi(*args, **kwargs)

        monkeypatch.setattr(_gribx_rs, "decode_batch_multi", spy_decode_multi)

        # Full slice across new_axis
        out_full = mf_new._getitem((slice(None), slice(None), slice(None), slice(None)))
        np.testing.assert_array_equal(out_full, expected_stack)
        # Reversed new_axis with squeezed inner time axis
        out_rev = mf_new._getitem((slice(None, None, -1), 1, slice(None), slice(None)))
        np.testing.assert_array_equal(out_rev, expected_stack[::-1, 1])
        assert batch_calls == 2
    finally:
        for ds_m in ds_members:
            ds_m.close()


def test_mfdataset_fallbacks_gribjump_sparse_and_eccodes_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 20, 12
    grid = _make_regular_ll_grid(ni, nj)
    files: list[Path] = []

    for hour in range(3):
        vals = _make_field(nj, ni, seed=hour + 1)
        raw = gribx.encode_grib2_message(
            vals,
            {
                **grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": hour * 100,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
        p = tmp_path / f"fb_{hour}.grib2"
        p.write_bytes(raw)
        files.append(p)

    ds_mf = gribx.open_mfdataset(files, chunks=None, backend_kwargs={"values_dtype": np.float64})
    try:
        full = ds_mf["t"].values
        assert full.shape == (3, nj, ni)

        # 1. Strict geographic subset -> must NOT call decode_batch_multi (routes to per-file GribJump)
        def forbid_multi(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("decode_batch_multi should not be called for GribJump regional slices")

        with monkeypatch.context() as m:
            m.setattr(_gribx_rs, "decode_batch_multi", forbid_multi)
            reg = ds_mf["t"].isel(latitude=slice(2, 8), longitude=slice(4, 14)).values
            np.testing.assert_array_equal(reg, full[:, 2:8, 4:14])

        # 2. Sparse missing header slot -> falls back to per-file NaN fill
        mf_arr = ds_mf._variables["t"]._data.array
        assert isinstance(mf_arr, GribxMultiFileArray)
        missing_key = next(iter(mf_arr.arrays[1].field_id_index))
        saved_entry = mf_arr.arrays[1].field_id_index.pop(missing_key)
        try:
            with monkeypatch.context() as m:
                m.setattr(_gribx_rs, "decode_batch_multi", forbid_multi)
                sparse_out = ds_mf["t"].values
                np.testing.assert_array_equal(sparse_out[0], full[0])
                assert np.all(np.isnan(sparse_out[1]))
                np.testing.assert_array_equal(sparse_out[2], full[2])
        finally:
            mf_arr.arrays[1].field_id_index[missing_key] = saved_entry

        # 3. UnsupportedPackingError / PrecisionLimitError behavior
        for err_cls in (_gribx_rs.UnsupportedPackingError, _gribx_rs.PrecisionLimitError):

            def raise_err(*_args: Any, _cls: type[Exception] = err_cls, **_kwargs: Any) -> Any:
                raise _cls("simulated decode error")

            # fallback == "none" -> must re-raise
            with monkeypatch.context() as m:
                m.setattr(_gribx_rs, "decode_batch_multi", raise_err)
                with pytest.raises(err_cls):
                    _ = ds_mf["t"].values

            # fallback == "eccodes" -> must fall back seamlessly to per-file path
            orig_fallbacks = [arr.fallback for arr in mf_arr.arrays]
            try:
                mf_arr.arrays[0].fallback = "eccodes"
                with monkeypatch.context() as m:
                    m.setattr(_gribx_rs, "decode_batch_multi", raise_err)
                    recovered = ds_mf["t"].values
                    np.testing.assert_array_equal(recovered, full)
            finally:
                for arr, fb in zip(mf_arr.arrays, orig_fallbacks):
                    arr.fallback = fb
    finally:
        ds_mf.close()


def test_mfdataset_duck_typed_arrays_and_lazy_index_opening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Non-GribxOnDiskArray duck-typed arrays fall back cleanly without AttributeError
    a0 = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    a1 = (np.arange(2 * 3 * 4, dtype=np.float32) + 100.0).reshape(2, 3, 4)
    a2 = (np.arange(2 * 3 * 4, dtype=np.float32) + 200.0).reshape(2, 3, 4)

    mf_concat = GribxMultiFileArray([a0, a1, a2], concat_axis=0)  # type: ignore[arg-type]
    expected_concat = np.concatenate([a0, a1, a2], axis=0)
    np.testing.assert_array_equal(
        mf_concat._getitem((slice(None), slice(None), slice(None))),
        expected_concat,
    )
    np.testing.assert_array_equal(
        mf_concat._getitem((slice(5, 0, -2), 1, slice(1, 3))),
        expected_concat[5:0:-2, 1, 1:3],
    )
    empty_concat = mf_concat._getitem((slice(None), slice(0, 0), slice(None)))
    assert empty_concat.shape == (6, 0, 4)
    assert empty_concat.dtype == np.float32

    mf_new = GribxMultiFileArray([a0, a1, a2], concat_axis=0, new_axis=True)  # type: ignore[arg-type]
    expected_new = np.stack([a0, a1, a2], axis=0)
    np.testing.assert_array_equal(
        mf_new._getitem((slice(None), slice(None), slice(None), slice(None))),
        expected_new,
    )
    np.testing.assert_array_equal(
        mf_new._getitem((slice(1, 2), slice(None), slice(None), slice(None))),
        expected_new[1:2],
    )
    empty_new = mf_new._getitem((slice(0, 0), slice(None), slice(None), slice(None)))
    assert empty_new.shape == (0, 2, 3, 4)

    # 2. Unpickled GribxMultiFileArray defers arr.index opens on empty slices,
    #    single-file slices, and geographic subsets (opening ONLY referenced files).
    ni, nj = 16, 8
    grid = _make_regular_ll_grid(ni, nj)
    files: list[Path] = []
    for f_i in range(3):
        msgs = []
        for lvl in (500, 850):
            vals = _make_field(nj, ni, seed=f_i * 31 + lvl)
            msgs.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": lvl,
                        "dataDate": 20240601,
                        "dataTime": f_i * 100,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        p = tmp_path / f"lazy_{f_i}.grib2"
        p.write_bytes(b"".join(msgs))
        files.append(p)

    ds_mf = gribx.open_mfdataset(files, chunks=None, backend_kwargs={"values_dtype": np.float32})
    try:
        lazily_arr = ds_mf._variables["t"]._data
        orig_mf = lazily_arr.array
        assert isinstance(orig_mf, GribxMultiFileArray)
        ref = ds_mf["t"].values
        assert ref.shape == (3, 2, nj, ni)
        pickled = pickle.dumps(orig_mf)
        # Squeeze step=0 if present on the pre-squeeze GribxMultiFileArray
        extra_zeros = (0,) * (len(orig_mf.shape) - 4)
    finally:
        ds_mf.close()

    # Empty header slice & empty concat slice must open 0 file indexes
    unpickled_empty = pickle.loads(pickled)
    assert all(arr._index is None for arr in unpickled_empty.arrays)
    out_empty_hdr = unpickled_empty._getitem(
        (slice(None), *extra_zeros, slice(0, 0), slice(None), slice(None))
    )
    assert out_empty_hdr.shape == (3, 0, nj, ni)
    assert sum(arr._index is not None for arr in unpickled_empty.arrays) == 0

    out_empty_concat = unpickled_empty._getitem(
        (slice(0, 0), *extra_zeros, slice(None), slice(None), slice(None))
    )
    assert out_empty_concat.shape == (0, 2, nj, ni)
    assert sum(arr._index is not None for arr in unpickled_empty.arrays) == 0

    # Geographic subset referencing only file 0 and file 2 must NOT open file 1
    unpickled_geo = pickle.loads(pickled)
    out_geo = unpickled_geo._getitem((slice(0, 3, 2), *extra_zeros, 0, slice(2, 6), slice(4, 12)))
    np.testing.assert_array_equal(out_geo, ref[0:3:2, 0, 2:6, 4:12])
    assert unpickled_geo.arrays[0]._index is not None
    assert unpickled_geo.arrays[1]._index is None
    assert unpickled_geo.arrays[2]._index is not None

    # new_axis single-element slice avoids np.stack and opens only the referenced file
    unpickled_single = pickle.loads(pickled)
    mf_new_lazy = GribxMultiFileArray(unpickled_single.arrays, concat_axis=0, new_axis=True)
    with monkeypatch.context() as m:

        def forbid_stack(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("np.stack should not be called for length-1 new_axis slice")

        m.setattr(mf_mod.np, "stack", forbid_stack)
        out_one = mf_new_lazy._getitem((slice(1, 2), 0, *extra_zeros, slice(None), slice(None), slice(None)))
    assert out_one.shape == (1, 2, nj, ni)
    assert unpickled_single.arrays[0]._index is None
    assert unpickled_single.arrays[1]._index is not None
    assert unpickled_single.arrays[2]._index is None


class _RemoteTestServer:
    """Minimal range-capable HTTP server tracking concurrent in-flight requests."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self.blobs = blobs
        self.delay_s = 0.0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.in_flight = 0
        self.peak_in_flight = 0
        self.requests = 0

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_HEAD(self) -> None:
                data = parent.blobs.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self) -> None:
                data = parent.blobs.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                delay = parent.delay_s
                if delay > 0.0:
                    with parent.lock:
                        parent.in_flight += 1
                        parent.requests += 1
                        if parent.in_flight > parent.peak_in_flight:
                            parent.peak_in_flight = parent.in_flight
                    try:
                        if parent.stop_event.wait(delay):
                            return
                    finally:
                        with parent.lock:
                            parent.in_flight -= 1
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",", 1)[0].strip()
                    s_str, e_str = spec.split("-", 1)
                    start = int(s_str) if s_str else 0
                    end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                    chunk = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        class _Server(ThreadingHTTPServer):
            daemon_threads = True
            block_on_close = False

            def handle_error(self, request: Any, client_address: Any) -> None:
                return

        self._srv = _Server(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def reset_stats(self, *, delay_s: float = 0.0) -> None:
        with self.lock:
            self.in_flight = 0
            self.peak_in_flight = 0
            self.requests = 0
        self.delay_s = delay_s

    def close(self) -> None:
        self.stop_event.set()
        self._srv.shutdown()
        self._srv.server_close()


def test_mfdataset_remote_concurrent_slice_equivalence_and_pickle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 20, 11
    grid = _make_regular_ll_grid(ni, nj)
    blobs: dict[str, bytes] = {}
    n_files = 5

    for f_i in range(n_files):
        msgs = []
        for local_t in range(2):
            hour = f_i * 2 + local_t
            for lvl in (500, 850):
                vals = _make_field(nj, ni, seed=hour * 13 + lvl, with_nan=(f_i == 2 and lvl == 850))
                msgs.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            **grid,
                            "shortName": "t",
                            "typeOfLevel": "isobaricInhPa",
                            "level": lvl,
                            "dataDate": 20240601,
                            "dataTime": hour * 100,
                            "step": 0,
                        },
                        packing="simple",
                        bits_per_value=16,
                    )
                )
        blobs[f"/r_{f_i:02d}.grib2"] = b"".join(msgs)

    srv = _RemoteTestServer(blobs)
    try:
        urls = [f"{srv.base_url}/r_{f_i:02d}.grib2" for f_i in range(n_files)]
        ds_remote = gribx.open_mfdataset(
            urls, parallel=True, chunks=None, backend_kwargs={"values_dtype": np.float64}
        )
        try:
            mf_arr = ds_remote._variables["t"]._data.array
            assert isinstance(mf_arr, GribxMultiFileArray)

            # Collect sequential reference by disabling remote parallelization
            with monkeypatch.context() as m:
                m.setattr(GribxMultiFileArray, "_can_parallelize_remote_tasks", lambda self, tasks: False)
                seq_full = ds_remote["t"].values
                seq_sub = ds_remote["t"].isel(time=slice(1, 8), isobaricInhPa=1).values
                seq_stride = ds_remote["t"].isel(time=slice(0, 10, 3)).values
                seq_neg = ds_remote["t"].isel(time=slice(8, 1, -2)).values
                seq_rev = ds_remote["t"].isel(time=slice(None, None, -1)).values
                seq_reg = (
                    ds_remote["t"]
                    .isel(time=slice(1, 9, 2), latitude=slice(2, 8), longitude=slice(3, 15))
                    .values
                )

            # Concurrent remote slices must match sequential bit-for-bit (including NaNs)
            np.testing.assert_array_equal(ds_remote["t"].values, seq_full)
            np.testing.assert_array_equal(
                ds_remote["t"].isel(time=slice(1, 8), isobaricInhPa=1).values, seq_sub
            )
            np.testing.assert_array_equal(ds_remote["t"].isel(time=slice(0, 10, 3)).values, seq_stride)
            np.testing.assert_array_equal(ds_remote["t"].isel(time=slice(8, 1, -2)).values, seq_neg)
            np.testing.assert_array_equal(ds_remote["t"].isel(time=slice(None, None, -1)).values, seq_rev)
            np.testing.assert_array_equal(
                ds_remote["t"].isel(time=slice(1, 9, 2), latitude=slice(2, 8), longitude=slice(3, 15)).values,
                seq_reg,
            )

            # New-axis stacking over remote arrays
            mf_new = GribxMultiFileArray(mf_arr.arrays, concat_axis=0, new_axis=True)
            extra = (0,) * (len(mf_arr.shape) - 4)
            with monkeypatch.context() as m:
                m.setattr(GribxMultiFileArray, "_can_parallelize_remote_tasks", lambda self, tasks: False)
                seq_new = mf_new._getitem(
                    (slice(None), slice(None), *extra, slice(None), slice(None), slice(None))
                )
                seq_new_rev = mf_new._getitem(
                    (slice(None, None, -2), 1, *extra, slice(None), slice(2, 7), slice(4, 12))
                )
            np.testing.assert_array_equal(
                mf_new._getitem((slice(None), slice(None), *extra, slice(None), slice(None), slice(None))),
                seq_new,
            )
            np.testing.assert_array_equal(
                mf_new._getitem((slice(None, None, -2), 1, *extra, slice(None), slice(2, 7), slice(4, 12))),
                seq_new_rev,
            )

            # Pickled / unpickled remote GribxMultiFileArray remains picklable and matches bit-for-bit
            unpickled = pickle.loads(pickle.dumps(mf_arr))
            assert all(arr._index is None for arr in unpickled.arrays)
            unpickled_out = unpickled._getitem((slice(None), *extra, slice(None), slice(None), slice(None)))
            np.testing.assert_array_equal(unpickled_out, seq_full)
        finally:
            ds_remote.close()
    finally:
        srv.close()


def test_mfdataset_remote_concurrent_latency_and_worker_cap() -> None:
    ni, nj = 16, 9
    grid = _make_regular_ll_grid(ni, nj)
    n_files = 8
    delay_s = 0.04
    blobs: dict[str, bytes] = {}
    for f_i in range(n_files):
        vals = _make_field(nj, ni, seed=f_i + 1)
        blobs[f"/lat_{f_i:02d}.grib2"] = gribx.encode_grib2_message(
            vals,
            {
                **grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": f_i * 100,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )

    srv = _RemoteTestServer(blobs)
    try:
        urls = [f"{srv.base_url}/lat_{f_i:02d}.grib2" for f_i in range(n_files)]
        ds = gribx.open_mfdataset(
            urls, parallel=True, chunks=None, backend_kwargs={"values_dtype": np.float64}
        )
        try:
            # Contiguous concat across 8 remote files with 40 ms delay per range request:
            # sequential sum >= 320 ms; concurrent 8-worker fetch completes well below that.
            srv.reset_stats(delay_s=delay_s)
            t0 = time.perf_counter()
            out = ds["t"].values
            elapsed = time.perf_counter() - t0
            assert out.shape == (n_files, nj, ni)
            assert srv.peak_in_flight > 1
            assert srv.peak_in_flight <= mf_mod._MAX_REMOTE_OPEN_WORKERS
            assert elapsed < n_files * delay_s * 0.75

            # Strided concat also executes concurrently
            srv.reset_stats(delay_s=delay_s)
            out_strided = ds["t"].isel(time=slice(None, None, 2)).values
            assert out_strided.shape == (4, nj, ni)
            assert srv.peak_in_flight > 1

            # New-axis stacking also executes concurrently
            mf_arr = ds._variables["t"]._data.array
            assert isinstance(mf_arr, GribxMultiFileArray)
            mf_new = GribxMultiFileArray(mf_arr.arrays, concat_axis=0, new_axis=True)
            srv.reset_stats(delay_s=delay_s)
            extra = (0,) * (len(mf_arr.shape) - 3)
            out_new = mf_new._getitem((slice(None), *extra, slice(None), slice(None), slice(None)))
            assert out_new.shape[0] == n_files
            assert srv.peak_in_flight > 1
        finally:
            ds.close()
    finally:
        srv.close()


def test_mfdataset_remote_inline_fallbacks_and_deterministic_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 16, 9
    grid = _make_regular_ll_grid(ni, nj)
    blobs: dict[str, bytes] = {}
    local_files: list[Path] = []
    for f_i in range(3):
        raw = gribx.encode_grib2_message(
            _make_field(nj, ni, seed=f_i + 1),
            {
                **grid,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": f_i * 100,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
        blobs[f"/fb_{f_i}.grib2"] = raw
        p = tmp_path / f"local_{f_i}.grib2"
        p.write_bytes(raw)
        local_files.append(p)

    def forbid_pool(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ThreadPoolExecutor must not be created for local or single-file slices")

    # 1. Local-only regional fallback must run inline without ThreadPoolExecutor
    ds_local = gribx.open_mfdataset(local_files, chunks=None, backend_kwargs={"values_dtype": np.float64})
    try:
        with monkeypatch.context() as m:
            m.setattr(mf_mod, "ThreadPoolExecutor", forbid_pool)
            reg_local = ds_local["t"].isel(latitude=slice(1, 5), longitude=slice(2, 8)).values
            assert reg_local.shape == (3, 4, 6)
    finally:
        ds_local.close()

    srv = _RemoteTestServer(blobs)
    try:
        urls = [f"{srv.base_url}/fb_{f_i}.grib2" for f_i in range(3)]
        ds_rem = gribx.open_mfdataset(
            urls, parallel=True, chunks=None, backend_kwargs={"values_dtype": np.float64}
        )
        try:
            mf_arr = ds_rem._variables["t"]._data.array
            assert isinstance(mf_arr, GribxMultiFileArray)

            # 2. Single-file remote slice must run inline without ThreadPoolExecutor
            with monkeypatch.context() as m:
                m.setattr(mf_mod, "ThreadPoolExecutor", forbid_pool)
                single_out = ds_rem["t"].isel(time=slice(1, 2)).values
                assert single_out.shape == (1, nj, ni)

            # 3. Custom non-thread-safe remote source must fall back to sequential execution
            class _UnsafeSource:
                pass

            orig_sources = [arr.index._source for arr in mf_arr.arrays]
            try:
                mf_arr.arrays[1].index._source = _UnsafeSource()
                assert not mf_arr._can_parallelize_remote_tasks([(0, ()), (1, ())])
            finally:
                for arr, src in zip(mf_arr.arrays, orig_sources):
                    arr.index._source = src

            # 4. Deterministic error propagation: raise first exception in submission order after workers finish
            completed: list[int] = []
            comp_lock = threading.Lock()

            def _make_failing_getitem(f_idx: int) -> Any:
                def _getitem(_self: Any, _key: Any) -> np.ndarray:
                    if f_idx == 0:
                        time.sleep(0.03)
                        with comp_lock:
                            completed.append(0)
                        raise ValueError("first-task-error")
                    if f_idx == 1:
                        with comp_lock:
                            completed.append(1)
                        raise RuntimeError("second-task-error")
                    time.sleep(0.04)
                    with comp_lock:
                        completed.append(2)
                    return np.zeros((1, nj, ni), dtype=np.float64)

                return _getitem

            with monkeypatch.context() as m:
                for i, arr in enumerate(mf_arr.arrays):
                    m.setattr(arr, "__getitem__", _make_failing_getitem(i).__get__(arr, type(arr)))
                with pytest.raises(ValueError, match="first-task-error"):
                    mf_arr._eval_per_file_slices([(0, ()), (1, ()), (2, ())])
            assert sorted(completed) == [0, 1, 2]

            # 5. parallel=False runs multi-file slices inline and preserves flag across pickle
            ds_seq = gribx.open_mfdataset(
                urls, parallel=False, chunks=None, backend_kwargs={"values_dtype": np.float64}
            )
            try:
                seq_mf_arr = ds_seq._variables["t"]._data.array
                assert isinstance(seq_mf_arr, GribxMultiFileArray)
                assert seq_mf_arr.parallel is False
                with monkeypatch.context() as m:
                    m.setattr(mf_mod, "ThreadPoolExecutor", forbid_pool)
                    seq_out = ds_seq["t"].values
                    assert seq_out.shape == (3, nj, ni)
                    unpickled_seq = pickle.loads(pickle.dumps(seq_mf_arr))
                    assert unpickled_seq.parallel is False
                    extra = (0,) * (len(seq_mf_arr.shape) - 3)
                    unpickled_out = unpickled_seq._getitem(
                        (slice(None), *extra, slice(None), slice(None), slice(None))
                    )
                    np.testing.assert_array_equal(unpickled_out, seq_out)
            finally:
                ds_seq.close()

            # 6. resource_budget(num_workers=1) runs inline; num_workers=2 caps pool and propagates contextvars
            with gribx.resource_budget(num_workers=1):
                with monkeypatch.context() as m:
                    m.setattr(mf_mod, "ThreadPoolExecutor", forbid_pool)
                    out_budget_1 = ds_rem["t"].values
                    assert out_budget_1.shape == (3, nj, ni)

            srv.reset_stats(delay_s=0.04)
            observed_budgets: list[dict[str, Any] | None] = []
            budget_lock = threading.Lock()
            orig_getitems = [arr.__getitem__ for arr in mf_arr.arrays]

            def _make_budget_spy(orig_fn: Any) -> Any:
                def _spy(key: Any) -> np.ndarray:
                    with budget_lock:
                        observed_budgets.append(gribx.current_resource_budget())
                    return orig_fn(key)

                return _spy

            with gribx.resource_budget(num_workers=2, max_mem_bytes=64 * 1024 * 1024):
                with monkeypatch.context() as m:
                    for arr, orig_fn in zip(mf_arr.arrays, orig_getitems):
                        m.setattr(arr, "__getitem__", _make_budget_spy(orig_fn))
                    out_budget_2 = ds_rem["t"].values
            assert out_budget_2.shape == (3, nj, ni)
            assert srv.peak_in_flight <= 2
            assert len(observed_budgets) == 3
            assert all(b is not None and b["max_mem_bytes"] == 64 * 1024 * 1024 for b in observed_budgets)

            # 7. Aliased backing arrays and wrapped thread_safe=False sources disable parallelization
            mf_alias = GribxMultiFileArray([mf_arr.arrays[0], mf_arr.arrays[0]], concat_axis=0)
            assert not mf_alias._can_parallelize_remote_tasks([(0, ()), (1, ())])

            from gribx.remote import FsspecRangeSource, ObstoreRangeSource

            class _UnsafeWrappedTarget:
                thread_safe = False

            orig_sources = [arr.index._source for arr in mf_arr.arrays]
            try:
                mf_arr.arrays[1].index._source = FsspecRangeSource(_UnsafeWrappedTarget(), path="a.grib2")
                assert not mf_arr._can_parallelize_remote_tasks([(0, ()), (1, ())])
                mf_arr.arrays[1].index._source = ObstoreRangeSource(_UnsafeWrappedTarget(), "a.grib2")
                assert not mf_arr._can_parallelize_remote_tasks([(0, ()), (1, ())])
            finally:
                for arr, src in zip(mf_arr.arrays, orig_sources):
                    arr.index._source = src
        finally:
            ds_rem.close()
    finally:
        srv.close()


def test_open_mfdataset_falls_back_on_nonconcat_coord_mismatches(tmp_path: Path) -> None:
    ni, nj = 4, 3

    def _grid_with_lat_dir(*, lat_first: float, lat_last: float, j_pos: int) -> dict[str, Any]:
        return {
            "gridType": "regular_ll",
            "Ni": ni,
            "Nj": nj,
            "latitudeOfFirstGridPointInDegrees": lat_first,
            "latitudeOfLastGridPointInDegrees": lat_last,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 270.0,
            "iDirectionIncrementInDegrees": 90.0,
            "jDirectionIncrementInDegrees": 90.0,
            "iScansNegatively": 0,
            "jScansPositively": j_pos,
            "jPointsAreConsecutive": 0,
            "alternativeRowScanning": 0,
        }

    # 1. Flipped latitudes ([90, 0, -90] vs [-90, 0, 90]) under combine="by_coords"
    grid_ns = _grid_with_lat_dir(lat_first=90.0, lat_last=-90.0, j_pos=0)
    grid_sn = _grid_with_lat_dir(lat_first=-90.0, lat_last=90.0, j_pos=1)
    vals_ns = np.array(
        [
            [10.0, 10.0, 10.0, 10.0],
            [20.0, 20.0, 20.0, 20.0],
            [30.0, 30.0, 30.0, 30.0],
        ],
        dtype=np.float64,
    )
    vals_sn = np.array(
        [
            [35.0, 35.0, 35.0, 35.0],
            [25.0, 25.0, 25.0, 25.0],
            [15.0, 15.0, 15.0, 15.0],
        ],
        dtype=np.float64,
    )
    p_ns = tmp_path / "lat_ns.grib2"
    p_sn = tmp_path / "lat_sn.grib2"
    p_ns.write_bytes(
        gribx.encode_grib2_message(
            vals_ns.ravel(),
            {
                **grid_ns,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 0,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
    )
    p_sn.write_bytes(
        gribx.encode_grib2_message(
            vals_sn.ravel(),
            {
                **grid_sn,
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240601,
                "dataTime": 600,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
    )

    def _open_mf_input(path: Path) -> xr.Dataset:
        return mf_mod._decode_store_to_dataset(mf_mod.GribxDataStore(path, squeeze=False))

    with _open_mf_input(p_ns) as d_ns, _open_mf_input(p_sn) as d_sn:
        assert mf_mod._unwrap_gribx_ondisk_array(d_ns._variables["t"]._data) is not None
        assert mf_mod._unwrap_gribx_ondisk_array(d_sn._variables["t"]._data) is not None
        assert mf_mod._find_lazy_concat_dim([d_ns, d_sn], "by_coords", None) is None
        assert mf_mod._find_lazy_concat_dim([d_ns, d_sn], "concat", "time") is None
        assert mf_mod._find_lazy_concat_dim([d_ns, d_sn], "nested", "time") is None
        with pytest.raises(ValueError, match="latitude"):
            xr.combine_by_coords([d_ns, d_sn], combine_attrs="override", join="outer")
        ref_lat = xr.concat([d_ns, d_sn], dim="time", combine_attrs="override", join="outer")

    with pytest.raises(ValueError, match="latitude"):
        gribx.open_mfdataset([p_ns, p_sn], combine="by_coords")

    for combine_mode in ("concat", "nested"):
        with gribx.open_mfdataset(
            [p_ns, p_sn], combine=combine_mode, concat_dim="time", squeeze=False
        ) as mf_lat:
            np.testing.assert_array_equal(mf_lat["latitude"].values, ref_lat["latitude"].values)
            np.testing.assert_array_equal(mf_lat["t"].values, ref_lat["t"].values)
            assert mf_lat["t"].sel(latitude=90.0).isel(longitude=0).values.ravel().tolist() == [10.0, 15.0]
            assert mf_lat["t"].sel(latitude=-90.0).isel(longitude=0).values.ravel().tolist() == [30.0, 35.0]

    # 2. Swapped vertical levels ([500, 850] vs [850, 500]) under combine="concat" and "nested"
    def _write_levels(path: Path, data_time: int, level_vals: list[tuple[int, float]]) -> None:
        chunks = [
            gribx.encode_grib2_message(
                np.full(nj * ni, fill_v, dtype=np.float64),
                {
                    **grid_ns,
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": lvl,
                    "dataDate": 20240601,
                    "dataTime": data_time,
                    "step": 0,
                },
                packing="simple",
                bits_per_value=16,
            )
            for lvl, fill_v in level_vals
        ]
        path.write_bytes(b"".join(chunks))

    p_lvl0 = tmp_path / "lvl_0.grib2"
    p_lvl1 = tmp_path / "lvl_1.grib2"
    p_disjoint = tmp_path / "lvl_disjoint.grib2"
    _write_levels(p_lvl0, 0, [(850, 100.0), (500, 200.0)])
    _write_levels(p_lvl1, 600, [(500, 110.0), (850, 210.0)])
    _write_levels(p_disjoint, 600, [(200, 300.0), (1000, 400.0)])

    def _assign_swapped_levels(ds: xr.Dataset) -> xr.Dataset:
        if int(ds["time"].dt.hour.item()) == 0:
            # Preserve live GribxOnDiskArray backing while reversing coordinate order to [500, 850].
            return ds.assign_coords(isobaricInhPa=np.array([500.0, 850.0], dtype=np.float64))
        return ds

    with _open_mf_input(p_lvl0) as d_l0, _open_mf_input(p_lvl1) as d_l1:
        d_l0_swapped = _assign_swapped_levels(d_l0)
        assert mf_mod._unwrap_gribx_ondisk_array(d_l0_swapped._variables["t"]._data) is not None
        assert mf_mod._unwrap_gribx_ondisk_array(d_l1._variables["t"]._data) is not None
        assert mf_mod._find_lazy_concat_dim([d_l0_swapped, d_l1], "concat", "time") is None
        assert mf_mod._find_lazy_concat_dim([d_l0_swapped, d_l1], "nested", "time") is None
        ref_swapped = xr.concat([d_l0_swapped, d_l1], dim="time", combine_attrs="override", join="outer")

    for combine_mode in ("concat", "nested"):
        with gribx.open_mfdataset(
            [p_lvl0, p_lvl1],
            combine=combine_mode,
            concat_dim="time",
            preprocess=_assign_swapped_levels,
            squeeze=False,
        ) as mf_swapped:
            np.testing.assert_array_equal(
                mf_swapped["isobaricInhPa"].values, ref_swapped["isobaricInhPa"].values
            )
            np.testing.assert_array_equal(mf_swapped["t"].values, ref_swapped["t"].values)
            assert mf_swapped["t"].sel(isobaricInhPa=500).isel(
                latitude=0, longitude=0
            ).values.ravel().tolist() == [
                100.0,
                110.0,
            ]
            assert mf_swapped["t"].sel(isobaricInhPa=850).isel(
                latitude=0, longitude=0
            ).values.ravel().tolist() == [
                200.0,
                210.0,
            ]

    # 3. Disjoint vertical levels ([500, 850] vs [200, 1000]) fall back cleanly to join="outer"
    with _open_mf_input(p_lvl0) as d_l0, _open_mf_input(p_disjoint) as d_dj:
        assert mf_mod._unwrap_gribx_ondisk_array(d_l0._variables["t"]._data) is not None
        assert mf_mod._unwrap_gribx_ondisk_array(d_dj._variables["t"]._data) is not None
        assert mf_mod._find_lazy_concat_dim([d_l0, d_dj], "concat", "time") is None
        assert mf_mod._find_lazy_concat_dim([d_l0, d_dj], "nested", "time") is None
        ref_disjoint = xr.concat([d_l0, d_dj], dim="time", combine_attrs="override", join="outer")

    for combine_mode in ("concat", "nested"):
        with gribx.open_mfdataset(
            [p_lvl0, p_disjoint],
            combine=combine_mode,
            concat_dim="time",
            squeeze=False,
        ) as mf_disjoint:
            np.testing.assert_array_equal(
                mf_disjoint["isobaricInhPa"].values, ref_disjoint["isobaricInhPa"].values
            )
            np.testing.assert_array_equal(mf_disjoint["t"].values, ref_disjoint["t"].values)
