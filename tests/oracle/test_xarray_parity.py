"""Differential xarray parity, concurrency, read-only, and zero-ecCodes tests for gribx."""

from __future__ import annotations

import concurrent.futures
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True

xr = pytest.importorskip("xarray")


def _cfgrib_samples_dir() -> pathlib.Path | None:
    env_dir = os.environ.get("GRIBX_CFGRIB_SAMPLES")
    if env_dir:
        p = pathlib.Path(env_dir)
        if p.is_dir():
            return p
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents[:5]:
        candidate = parent / "cfgrib" / "tests" / "sample-data"
        if candidate.is_dir():
            return candidate
    return None


def _sample_path(name: str) -> pathlib.Path:
    base = _cfgrib_samples_dir()
    if base is None:
        pytest.skip("cfgrib sample-data directory not found")
    path = base / name
    if not path.is_file():
        pytest.skip(f"sample file not found: {name}")
    return path


def _assert_datasets_parity(
    ds_gx: xr.Dataset,
    ds_cf: xr.Dataset,
    *,
    coord_atol: float = 1e-11,
    data_atol: float = 0.0,
    check_pv: bool = False,
) -> None:
    assert dict(ds_gx.sizes) == dict(ds_cf.sizes)
    assert set(ds_gx.coords) == set(ds_cf.coords)
    assert set(ds_gx.data_vars) == set(ds_cf.data_vars)

    for cname in ds_cf.coords:
        cg = ds_gx.coords[cname]
        cc = ds_cf.coords[cname]
        assert cg.dims == cc.dims, f"coord {cname} dims mismatch: {cg.dims} vs {cc.dims}"
        assert cg.dtype == cc.dtype, f"coord {cname} dtype mismatch: {cg.dtype} vs {cc.dtype}"
        assert dict(cg.attrs) == dict(cc.attrs), f"coord {cname} attrs mismatch"
        if cg.dtype.kind in ("M", "m"):
            np.testing.assert_array_equal(cg.values, cc.values)
        else:
            np.testing.assert_allclose(cg.values, cc.values, rtol=0.0, atol=coord_atol, equal_nan=True)

    for vname in ds_cf.data_vars:
        vg = ds_gx[vname]
        vc = ds_cf[vname]
        assert vg.dims == vc.dims, f"var {vname} dims mismatch"
        assert vg.dtype == vc.dtype, f"var {vname} dtype mismatch"
        np.testing.assert_allclose(vg.values, vc.values, rtol=0.0, atol=data_atol, equal_nan=True)
        for ak, aval in vc.attrs.items():
            assert ak in vg.attrs, f"missing attr {ak} on {vname}"
            if isinstance(aval, np.ndarray):
                np.testing.assert_allclose(vg.attrs[ak], aval, rtol=1e-6, atol=1e-9)
            elif isinstance(aval, float):
                assert vg.attrs[ak] == pytest.approx(aval, rel=1e-9, abs=1e-12), (
                    f"attr {ak} mismatch on {vname}"
                )
            else:
                assert vg.attrs[ak] == aval, f"attr {ak} mismatch on {vname}"
        if check_pv:
            assert "GRIB_pv" in vg.attrs
            np.testing.assert_allclose(vg.attrs["GRIB_pv"], vc.attrs["GRIB_pv"], rtol=1e-6, atol=1e-9)


PARITY_SAMPLES = [
    ("era5-levels-members.grib", 1e-11),
    ("fields_with_missing_values.grib", 1e-11),
    ("alternate-scanning.grib", 1e-11),
    ("scanning_mode_64.grib", 1e-11),
    ("regular_gg_ml.grib", 1e-11),
    ("regular_gg_ml_g2.grib", 1e-11),
    ("reduced_gg.grib", 1e-11),
    ("step_60m.grib", 1e-11),
    ("era5-levels-corrupted.grib", 1e-11),
    ("lambert_grid.grib", 1e-6),
]


@pytest.mark.parametrize("fname,coord_atol", PARITY_SAMPLES)
def test_open_dataset_parity_against_cfgrib(fname: str, coord_atol: float) -> None:
    pytest.importorskip("cfgrib")
    path = _sample_path(fname)

    with (
        xr.open_dataset(path, engine="gribx") as ds_gx,
        xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds_cf,
    ):
        _assert_datasets_parity(ds_gx, ds_cf, coord_atol=coord_atol)


def test_open_dataset_read_keys_pv_parity() -> None:
    pytest.importorskip("cfgrib")
    path = _sample_path("regular_gg_ml.grib")

    with (
        xr.open_dataset(path, engine="gribx", backend_kwargs={"read_keys": ["pv"]}) as ds_gx,
        xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={"indexpath": "", "read_keys": ["pv"]},
        ) as ds_cf,
    ):
        _assert_datasets_parity(ds_gx, ds_cf, check_pv=True)


@pytest.mark.parametrize(
    "fname",
    [
        "era5-levels-members.grib",
        "t_analysis_and_fc_0.grib",
        "hpa_and_pa.grib",
        "t_on_different_level_types.grib",
        "soil-surface-level-mix.grib",
    ],
)
def test_open_datasets_parity_against_cfgrib(fname: str) -> None:
    cfgrib = pytest.importorskip("cfgrib")
    import gribx

    path = _sample_path(fname)
    gx_list = gribx.open_datasets(path)
    cf_list = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    try:
        assert len(gx_list) == len(cf_list)
        for ds_gx, ds_cf in zip(gx_list, cf_list):
            _assert_datasets_parity(ds_gx, ds_cf)
    finally:
        for d in gx_list + cf_list:
            d.close()


def test_backend_entrypoint_registration_and_options() -> None:
    import gribx

    engines = xr.backends.list_engines()
    assert "gribx" in engines
    assert engines["gribx"].__module__ == "gribx.xarray_plugin"

    path = _sample_path("era5-levels-members.grib")
    assert engines["gribx"].guess_can_open(str(path))
    assert engines["gribx"].guess_can_open(path)
    assert not engines["gribx"].guess_can_open("not_a_grib.nc")

    with gribx.open_dataset(
        path,
        backend_kwargs={
            "filter_by_keys": {"shortName": "t"},
            "ignore_keys": ["typeOfLevel"],
            "squeeze": False,
            "values_dtype": np.float64,
            "indexpath": "/should/be/ignored.idx",
        },
    ) as ds:
        assert list(ds.data_vars) == ["t"]
        assert ds["t"].dtype == np.float64
        assert "GRIB_typeOfLevel" not in ds["t"].attrs
        assert ds.sizes["step"] == 1


def _unwrap_ondisk_array(var: xr.DataArray):
    obj = var._variable._data
    while hasattr(obj, "array"):
        obj = obj.array
    return obj


def test_batched_ondisk_array_single_decode_batch_call(monkeypatch: pytest.MonkeyPatch) -> None:
    path = _sample_path("era5-levels-members.grib")
    with xr.open_dataset(path, engine="gribx") as ds:
        var = ds["t"]
        ondisk = _unwrap_ondisk_array(var)
        call_counts: list[int] = []
        real_index = ondisk.index

        class _CountingIndexProxy:
            def __getattr__(self, name: str):
                return getattr(real_index, name)

            def decode_batch(self, indices, **kwargs):
                call_counts.append(len(indices))
                return real_index.decode_batch(indices, **kwargs)

            def decode_ranges_batch(self, msg_indices, ranges, **kwargs):
                call_counts.append(len(msg_indices))
                return real_index.decode_ranges_batch(msg_indices, ranges, **kwargs)

        monkeypatch.setattr(ondisk, "index", _CountingIndexProxy())
        sub = var[0:3, 0:2, :, 10:20, 30:50].values
        assert sub.shape == (3, 2, 2, 10, 20)
        assert call_counts == [12]


def test_read_only_directory_zero_idx_sidecar(tmp_path: pathlib.Path) -> None:
    src = _sample_path("era5-levels-members.grib")
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    dst = ro_dir / src.name
    shutil.copy2(src, dst)

    ro_dir.chmod(0o555)
    try:
        with xr.open_dataset(dst, engine="gribx") as ds:
            arr = ds["z"][0, 0, 0, :, :].values
            assert arr.shape == (61, 120)
            assert np.isfinite(arr).all()
        entries = sorted(p.name for p in ro_dir.iterdir())
        assert entries == [src.name]
        assert not any(name.endswith(".idx") for name in entries)
    finally:
        ro_dir.chmod(0o755)


def test_concurrent_8thread_lock_free_slicing() -> None:
    path = _sample_path("era5-levels-members.grib")
    with xr.open_dataset(path, engine="gribx") as ds:
        expected_t = ds["t"].values.copy()
        expected_z = ds["z"].values.copy()

        def worker(member_idx: int) -> tuple[int, np.ndarray, np.ndarray]:
            t_slice = ds["t"][member_idx, :, :, 5:55, 10:110].values
            z_slice = ds["z"][member_idx, :, :, 5:55, 10:110].values
            return member_idx, t_slice, z_slice

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, m) for m in range(10)]
            for fut in concurrent.futures.as_completed(futures):
                m_idx, t_slice, z_slice = fut.result()
                np.testing.assert_array_equal(t_slice, expected_t[m_idx, :, :, 5:55, 10:110])
                np.testing.assert_array_equal(z_slice, expected_z[m_idx, :, :, 5:55, 10:110])


def test_subprocess_zero_eccodes_runtime() -> None:
    path = _sample_path("era5-levels-members.grib")
    code = (
        "import sys; "
        "sys.modules['eccodes'] = None; "
        "sys.modules['gribapi'] = None; "
        "import xarray as xr, gribx; "
        "ds = xr.open_dataset(sys.argv[1], engine='gribx'); "
        "arr = ds['t'].values; "
        "assert arr.shape == (10, 4, 2, 61, 120); "
        "assert 'eccodes' not in sys.modules or sys.modules['eccodes'] is None; "
        "ds.close(); "
        "print('ZERO_ECCODES_OK')"
    )
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(path)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "ZERO_ECCODES_OK" in proc.stdout


def test_eccodes_fallback_when_unsupported_packing(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("eccodes")
    import gribx

    path = _sample_path("era5-levels-members.grib")
    with xr.open_dataset(path, engine="gribx") as ref_ds:
        expected = ref_ds["t"][0, 0, 0, :, :].values.copy()

    with xr.open_dataset(path, engine="gribx", backend_kwargs={"fallback": "eccodes"}) as ds:
        ondisk = _unwrap_ondisk_array(ds["t"])
        real_index = ondisk.index

        class _FallbackTriggerProxy:
            def __getattr__(self, name: str):
                return getattr(real_index, name)

            def decode_batch(self, *args, **kwargs):
                raise gribx.UnsupportedPackingError("simulated unsupported packing")

            def decode_one(self, *args, **kwargs):
                raise gribx.UnsupportedPackingError("simulated unsupported packing")

        monkeypatch.setattr(ondisk, "index", _FallbackTriggerProxy())
        actual = ds["t"][0, 0, 0, :, :].values
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)


def test_dense_zero_copy_and_sparse_bounded_chunk_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    import gribx.hypercube as hypercube

    path = _sample_path("era5-levels-members.grib")
    with xr.open_dataset(path, engine="gribx") as ref_ds:
        expected = ref_ds["t"].values.copy()

    # 1. Dense zero-copy fast path: scrambled field_id_index order, zero np.full, single decode_batch
    with xr.open_dataset(path, engine="gribx") as ds_dense:
        ondisk = _unwrap_ondisk_array(ds_dense["t"])
        ondisk.field_id_index = dict(reversed(list(ondisk.field_id_index.items())))
        real_index = ondisk.index
        dense_calls: list[int] = []

        class _DenseProxy:
            def __getattr__(self, name: str):
                return getattr(real_index, name)

            def decode_batch(self, indices, **kwargs):
                dense_calls.append(len(indices))
                return real_index.decode_batch(indices, **kwargs)

        class _NoFullNumpy:
            def __getattr__(self, name: str):
                return getattr(np, name)

            def full(self, *args, **kwargs):
                raise AssertionError("np.full must not be called on dense fast path")

        monkeypatch.setattr(ondisk, "index", _DenseProxy())
        monkeypatch.setattr(hypercube, "np", _NoFullNumpy())
        actual_dense = ds_dense["t"].values
        assert dense_calls == [80]
        np.testing.assert_array_equal(actual_dense, expected)

    monkeypatch.undo()

    # 2. Sparse bounded-chunk path: 79/80 fields present -> chunked <=64 ([64, 15]) + NaN gap
    with xr.open_dataset(path, engine="gribx") as ds_sparse:
        ondisk = _unwrap_ondisk_array(ds_sparse["t"])
        ondisk.field_id_index.pop((0, 1, 0))
        real_index = ondisk.index
        sparse_calls: list[int] = []

        class _SparseProxy:
            def __getattr__(self, name: str):
                return getattr(real_index, name)

            def decode_batch(self, indices, **kwargs):
                sparse_calls.append(len(indices))
                return real_index.decode_batch(indices, **kwargs)

        monkeypatch.setattr(ondisk, "index", _SparseProxy())
        actual_sparse = ds_sparse["t"].values
        assert sparse_calls == [64, 15]
        assert np.isnan(actual_sparse[0, 1, 0]).all()
        expected_masked = expected.copy()
        expected_masked[0, 1, 0] = np.nan
        np.testing.assert_allclose(actual_sparse, expected_masked, rtol=0.0, atol=0.0, equal_nan=True)


def test_xarray_missing_value_indicator_and_low_level_parity() -> None:
    import gribx
    import gribx.hypercube as hypercube

    path = _sample_path("fields_with_missing_values.grib")
    expected_indicator = float(np.finfo(np.float32).max)

    # Low-level GribIndex preserves ecCodes' 9999.0 missingValue
    idx = gribx.GribIndex.open(str(path))
    assert idx.meta_one(0)["missingValue"] == 9999.0

    # All xarray paths expose cfgrib-compatible float32 max GRIB_missingValue
    with xr.open_dataset(path, engine="gribx") as ds_xr:
        assert ds_xr["t2m"].attrs["GRIB_missingValue"] == expected_indicator

    with gribx.open_dataset(path) as ds_gx:
        assert ds_gx["t2m"].attrs["GRIB_missingValue"] == expected_indicator

    ds_list = gribx.open_datasets(path)
    try:
        assert len(ds_list) == 1
        assert ds_list[0]["t2m"].attrs["GRIB_missingValue"] == expected_indicator
    finally:
        for d in ds_list:
            d.close()

    with hypercube.extract_points(path, [0.0], [0.0]) as ds_pts:
        assert ds_pts["t2m"].attrs["GRIB_missingValue"] == expected_indicator


def test_grib1_ldn17_sst_total_number_parity(tmp_path: pathlib.Path) -> None:
    eccodes = pytest.importorskip("eccodes")
    pytest.importorskip("cfgrib")
    import gribx

    gid = eccodes.codes_grib_new_from_samples("GRIB1")
    try:
        eccodes.codes_set(gid, "centre", 98)
        eccodes.codes_set(gid, "table2Version", 128)
        eccodes.codes_set(gid, "indicatorOfParameter", 34)  # sst
        eccodes.codes_set(gid, "indicatorOfTypeOfLevel", 1)  # surface
        eccodes.codes_set(gid, "setLocalDefinition", 1)
        eccodes.codes_set(gid, "localDefinitionNumber", 17)
        eccodes.codes_set(gid, "marsClass", "ea")
        eccodes.codes_set(gid, "marsType", "an")
        eccodes.codes_set(gid, "marsStream", "oper")
        eccodes.codes_set(gid, "experimentVersionNumber", "0001")
        eccodes.codes_set(gid, "perturbationNumber", 0)
        raw_msg = bytearray(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    # Set sec1[50] (octet 51, numberOfForecastsInEnsemble slot) to non-zero 51;
    # ecCodes still leaves totalNumber undefined for ldn=17.
    raw_msg[8 + 50] = 51
    grib_path = tmp_path / "sst_ldn17.grib"
    grib_path.write_bytes(bytes(raw_msg))

    gi = gribx.GribIndex.open(str(grib_path))
    meta = gi.meta_one(0)
    assert meta["localDefinitionNumber"] == 17
    assert meta["number"] == 0
    assert "totalNumber" not in meta
    assert meta["missingValue"] == 9999.0

    with (
        xr.open_dataset(grib_path, engine="gribx") as ds_gx,
        xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"indexpath": ""}) as ds_cf,
    ):
        _assert_datasets_parity(ds_gx, ds_cf)
        assert "GRIB_totalNumber" not in ds_gx["sst"].attrs
        assert ds_gx["sst"].attrs["GRIB_missingValue"] == float(np.finfo(np.float32).max)
