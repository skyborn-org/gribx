"""Tests for issue #201: open_datatree, values_dtype='auto', disambiguate_unknown, and missing_value_attr."""

from __future__ import annotations

import io
import logging
import math
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _base_ll_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "centre": "ecmf",
        "gridType": "regular_ll",
        "Ni": 4,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 30.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": 0,
    }
    meta.update(overrides)
    return meta


def _encode_g2_grid(
    vals: np.ndarray,
    *,
    packing: str = "grid_simple",
    bits_per_value: int = 16,
    precision: int = 1,
    **meta_overrides: Any,
) -> bytes:
    return gribx.encode_grib2_message(
        vals,
        _base_ll_meta(**meta_overrides),
        packing=packing,
        bits_per_value=bits_per_value,
        precision=precision,
    )


def test_open_datatree_top_level_and_xarray_entrypoint(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    if not hasattr(xr, "DataTree"):
        pytest.skip("xarray.DataTree is not available in this environment")

    sfc_vals = np.linspace(280.0, 291.0, 12, dtype=np.float64).reshape(3, 4)
    pl_500 = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)
    pl_850 = np.linspace(270.0, 281.0, 12, dtype=np.float64).reshape(3, 4)

    payload = b"".join(
        [
            _encode_g2_grid(sfc_vals, shortName="sp", typeOfLevel="surface", level=0),
            _encode_g2_grid(pl_500, shortName="t", typeOfLevel="isobaricInhPa", level=500),
            _encode_g2_grid(pl_850, shortName="t", typeOfLevel="isobaricInhPa", level=850),
        ]
    )
    path = tmp_path / "mixed_levels.grib2"
    path.write_bytes(payload)

    # Top-level API and standard xarray.open_datatree(engine="gribx")
    with gribx.open_datatree(path) as dt_top, xr.open_datatree(path, engine="gribx") as dt_xr:
        assert "open_datatree" in gribx.__all__
        for dt in (dt_top, dt_xr):
            assert set(dt.children) == {"surface", "isobaricInhPa"}
            assert dt["surface"].ds is not None
            assert dt["isobaricInhPa"].ds is not None
            np.testing.assert_allclose(
                dt["surface"].ds["sp"].to_numpy(), sfc_vals.astype(np.float32), atol=1e-2
            )
            assert tuple(dt["isobaricInhPa"].ds["t"].dims) == ("isobaricInhPa", "latitude", "longitude")
            assert dt["isobaricInhPa"].ds["t"].shape == (2, 3, 4)

    # Also test bytes / BytesIO inputs and group selection
    with gribx.open_datatree(io.BytesIO(payload), group="/surface") as sub_dt:
        assert "sp" in sub_dt.ds
        np.testing.assert_allclose(sub_dt.ds["sp"].to_numpy(), sfc_vals.astype(np.float32), atol=1e-2)

    with gribx.open_datatree(payload, group="isobaricInhPa") as sub_dt2:
        assert "t" in sub_dt2.ds

    with pytest.raises(KeyError, match="not found"):
        gribx.open_datatree(path, group="nonexistent_group")


def test_open_datatree_and_open_groups_autodetect_gribx_engine(tmp_path: Path) -> None:
    import inspect

    from gribx.xarray_plugin import GribxBackendEntrypoint

    assert GribxBackendEntrypoint.supports_groups is True

    engines = xr.backends.plugins.list_engines()
    assert "gribx" in engines
    assert engines["gribx"].supports_groups is True

    if not hasattr(xr, "DataTree"):
        pytest.skip("xarray.DataTree is not available in this environment")

    sfc_vals = np.linspace(280.0, 291.0, 12, dtype=np.float64).reshape(3, 4)
    pl_500 = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)
    pl_850 = np.linspace(270.0, 281.0, 12, dtype=np.float64).reshape(3, 4)

    payload = b"".join(
        [
            _encode_g2_grid(sfc_vals, shortName="sp", typeOfLevel="surface", level=0),
            _encode_g2_grid(pl_500, shortName="t", typeOfLevel="isobaricInhPa", level=500),
            _encode_g2_grid(pl_850, shortName="t", typeOfLevel="isobaricInhPa", level=850),
        ]
    )
    path = tmp_path / "autodetect_groups.grib2"
    path.write_bytes(payload)

    guess_sig = inspect.signature(xr.backends.plugins.guess_engine)
    if "must_support_groups" in guess_sig.parameters:
        assert xr.backends.plugins.guess_engine(path, must_support_groups=True) == "gribx"

    non_grib = tmp_path / "not_grib.txt"
    non_grib.write_bytes(b"hello world")
    assert engines["gribx"].guess_can_open(non_grib) is False

    # Auto-detect engine in xr.open_datatree without explicit engine="gribx"
    with xr.open_datatree(path) as dt:
        assert set(dt.children) == {"surface", "isobaricInhPa"}
        np.testing.assert_allclose(dt["surface"]["sp"].to_numpy(), sfc_vals.astype(np.float32), atol=1e-2)
        assert tuple(dt["isobaricInhPa"]["t"].dims) == ("isobaricInhPa", "latitude", "longitude")
        assert dt["isobaricInhPa"]["t"].shape == (2, 3, 4)

    # Auto-detect engine in xr.open_groups without explicit engine="gribx"
    if hasattr(xr, "open_groups"):
        groups = xr.open_groups(path)
        try:
            assert {"/surface", "/isobaricInhPa"} <= set(groups)
            np.testing.assert_allclose(
                groups["/surface"]["sp"].to_numpy(), sfc_vals.astype(np.float32), atol=1e-2
            )
            assert groups["/isobaricInhPa"]["t"].shape == (2, 3, 4)
        finally:
            for ds in groups.values():
                ds.close()


def test_open_datatree_disambiguates_same_type_of_level_siblings(tmp_path: Path) -> None:
    if not hasattr(xr, "DataTree"):
        pytest.skip("xarray.DataTree is not available in this environment")

    v1 = np.full((3, 4), 2.0, dtype=np.float64)
    v2 = np.full((3, 4), 10.0, dtype=np.float64)
    acc = np.full((3, 4), 0.005, dtype=np.float64)

    payload = b"".join(
        [
            _encode_g2_grid(v1, shortName="2t", typeOfLevel="heightAboveGround", level=2),
            _encode_g2_grid(v2, shortName="10u", typeOfLevel="heightAboveGround", level=10),
            _encode_g2_grid(
                v1, shortName="sp", typeOfLevel="surface", level=0, forecastTime=0, stepType="instant"
            ),
            _encode_g2_grid(
                acc, shortName="tp", typeOfLevel="surface", level=0, startStep=0, endStep=6, stepType="accum"
            ),
        ]
    )
    path = tmp_path / "colliding_groups.grib2"
    path.write_bytes(payload)

    with gribx.open_datatree(path) as dt:
        children = set(dt.children)
        assert {"heightAboveGround_2", "heightAboveGround_10", "surface_instant", "surface_accum"} <= children
        v2_key = "t2m" if "t2m" in dt["heightAboveGround_2"].ds else "2t"
        u10_key = "u10" if "u10" in dt["heightAboveGround_10"].ds else "10u"
        np.testing.assert_allclose(dt["heightAboveGround_2"].ds[v2_key].to_numpy(), 2.0, atol=1e-2)
        np.testing.assert_allclose(dt["heightAboveGround_10"].ds[u10_key].to_numpy(), 10.0, atol=1e-2)


def test_values_dtype_auto_preserves_float64_for_ieee64_and_high_bpv(tmp_path: Path) -> None:
    # Values requiring >24-bit mantissa precision (distinguishable in float64, rounded in float32)
    base = 101325.0 + np.arange(12, dtype=np.float64).reshape(3, 4) * 1.234567890123e-4
    low_vals = np.linspace(270.0, 281.0, 12, dtype=np.float64).reshape(3, 4)

    # 1. Template 5.4 IEEE 64-bit vs IEEE 32-bit
    path_ieee = tmp_path / "ieee_mixed.grib2"
    path_ieee.write_bytes(
        b"".join(
            [
                _encode_g2_grid(
                    base, shortName="sp", typeOfLevel="surface", level=0, packing="grid_ieee", precision=2
                ),
                _encode_g2_grid(
                    low_vals, shortName="t", typeOfLevel="surface", level=0, packing="grid_ieee", precision=1
                ),
            ]
        )
    )

    with gribx.open_dataset(path_ieee, values_dtype="auto") as ds_auto:
        assert ds_auto["sp"].dtype == np.dtype("float64")
        assert ds_auto["t"].dtype == np.dtype("float32")
        np.testing.assert_array_equal(ds_auto["sp"].to_numpy(), base)
        assert not np.array_equal(ds_auto["sp"].to_numpy().astype(np.float32).astype(np.float64), base)

    # 2. Mixed-BPV multi-step variable (step 0 bpv=16, step 1 bpv=32) + mfdataset + datatree
    path_bpv0 = tmp_path / "bpv_step0.grib2"
    path_bpv1 = tmp_path / "bpv_step1.grib2"
    path_bpv0.write_bytes(
        _encode_g2_grid(
            low_vals, shortName="sp", typeOfLevel="surface", level=0, forecastTime=0, bits_per_value=16
        )
    )
    path_bpv1.write_bytes(
        _encode_g2_grid(
            base, shortName="sp", typeOfLevel="surface", level=0, forecastTime=6, bits_per_value=32
        )
    )

    combined_path = tmp_path / "bpv_combined.grib2"
    combined_path.write_bytes(path_bpv0.read_bytes() + path_bpv1.read_bytes())

    with gribx.open_dataset(combined_path, values_dtype="auto") as ds_comb:
        assert ds_comb["sp"].dtype == np.dtype("float64")
        np.testing.assert_allclose(ds_comb["sp"].isel(step=1).to_numpy(), base, rtol=1e-10, atol=1e-8)

    with gribx.open_mfdataset([path_bpv0, path_bpv1], values_dtype="auto", parallel=False) as ds_mf:
        assert ds_mf["sp"].dtype == np.dtype("float64")
        assert ds_mf["sp"].isel(step=0).to_numpy().dtype == np.dtype("float64")
        np.testing.assert_allclose(ds_mf["sp"].isel(step=1).to_numpy(), base, rtol=1e-10, atol=1e-8)

    if hasattr(xr, "DataTree"):
        with gribx.open_datatree(path_ieee, values_dtype="auto") as dt:
            assert dt["surface"].ds["sp"].dtype == np.dtype("float64")
            assert dt["surface"].ds["t"].dtype == np.dtype("float32")

    with pytest.raises(ValueError, match="unsupported values_dtype"):
        gribx.open_dataset(path_ieee, values_dtype="int32")


def test_disambiguate_unknown_grib2_and_grib1_and_missing_value_attr(tmp_path: Path) -> None:
    vals1 = np.full((3, 4), 11.5, dtype=np.float64)
    vals1_s6 = np.full((3, 4), 12.5, dtype=np.float64)
    vals2 = np.full((3, 4), 22.5, dtype=np.float64)
    vals2_s6 = np.full((3, 4), 33.5, dtype=np.float64)

    # Unmapped GRIB2 discipline/category/number pairs (both resolve to paramId=0, shortName="unknown")
    g2_path = tmp_path / "unknown_g2.grib2"
    g2_path.write_bytes(
        b"".join(
            [
                _encode_g2_grid(
                    vals1,
                    discipline=0,
                    parameterCategory=199,
                    parameterNumber=1,
                    typeOfLevel="surface",
                    level=0,
                    forecastTime=0,
                ),
                _encode_g2_grid(
                    vals1_s6,
                    discipline=0,
                    parameterCategory=199,
                    parameterNumber=1,
                    typeOfLevel="surface",
                    level=0,
                    forecastTime=6,
                ),
                _encode_g2_grid(
                    vals2,
                    discipline=0,
                    parameterCategory=199,
                    parameterNumber=2,
                    typeOfLevel="surface",
                    level=0,
                    forecastTime=0,
                ),
                _encode_g2_grid(
                    vals2_s6,
                    discipline=0,
                    parameterCategory=199,
                    parameterNumber=2,
                    typeOfLevel="surface",
                    level=0,
                    forecastTime=6,
                ),
            ]
        )
    )

    # Default legacy cfgrib behavior keeps only one "unknown"
    with gribx.open_dataset(g2_path, errors="ignore") as ds_legacy:
        assert "unknown" in ds_legacy.data_vars
        assert "unknown_d0_c199_n2" not in ds_legacy.data_vars

    # disambiguate_unknown=True keeps BOTH with full coordinate dimensions
    with gribx.open_dataset(g2_path, disambiguate_unknown=True) as ds_clean:
        assert "unknown_d0_c199_n1" in ds_clean.data_vars
        assert "unknown_d0_c199_n2" in ds_clean.data_vars
        np.testing.assert_allclose(ds_clean["unknown_d0_c199_n1"].isel(step=0).to_numpy(), 11.5, atol=1e-2)
        np.testing.assert_allclose(ds_clean["unknown_d0_c199_n1"].isel(step=1).to_numpy(), 12.5, atol=1e-2)
        np.testing.assert_allclose(ds_clean["unknown_d0_c199_n2"].isel(step=0).to_numpy(), 22.5, atol=1e-2)
        np.testing.assert_allclose(ds_clean["unknown_d0_c199_n2"].isel(step=1).to_numpy(), 33.5, atol=1e-2)

    if hasattr(xr, "DataTree"):
        with gribx.open_datatree(g2_path, disambiguate_unknown=True) as dt:
            assert {"unknown_d0_c199_n1", "unknown_d0_c199_n2"} <= set(dt["surface"].ds.data_vars)

    # Unmapped GRIB1 table2Version/indicatorOfParameter pairs
    g1_m1 = gribx.encode_grib1_message(
        vals1,
        _base_ll_meta(table2Version=254, indicatorOfParameter=250, typeOfLevel="surface", level=0),
        bits_per_value=16,
    )
    g1_m2 = gribx.encode_grib1_message(
        vals2,
        _base_ll_meta(table2Version=254, indicatorOfParameter=251, typeOfLevel="surface", level=0),
        bits_per_value=16,
    )
    g1_path = tmp_path / "unknown_g1.grib1"
    g1_path.write_bytes(g1_m1 + g1_m2)

    with gribx.open_dataset(g1_path, disambiguate_unknown=True) as ds_g1:
        assert "unknown_t254_p250" in ds_g1.data_vars
        assert "unknown_t254_p251" in ds_g1.data_vars
        np.testing.assert_allclose(ds_g1["unknown_t254_p250"].to_numpy(), 11.5, atol=1e-2)
        np.testing.assert_allclose(ds_g1["unknown_t254_p251"].to_numpy(), 22.5, atol=1e-2)

    # missing_value_attr modes
    with gribx.open_dataset(g2_path, errors="ignore", missing_value_attr="cfgrib") as ds_cfgrib:
        assert ds_cfgrib["unknown"].attrs["GRIB_missingValue"] == float(np.finfo(np.float32).max)
    with gribx.open_dataset(g2_path, errors="ignore", missing_value_attr="nan") as ds_nan:
        assert math.isnan(ds_nan["unknown"].attrs["GRIB_missingValue"])
    with gribx.open_dataset(g2_path, errors="ignore", missing_value_attr="grib") as ds_grib:
        assert ds_grib["unknown"].attrs["GRIB_missingValue"] == 9999.0
    with pytest.raises(ValueError, match="unsupported missing_value_attr"):
        gribx.open_dataset(g2_path, errors="ignore", missing_value_attr="bad")


def test_import_gribx_stays_lazy_with_open_datatree_export() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, gribx; assert 'open_datatree' in gribx.__all__; assert 'xarray' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _make_capture_logger(name: str) -> tuple[logging.Logger, _ListLogHandler]:
    logger = logging.getLogger(name)
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    handler = _ListLogHandler()
    logger.handlers = [handler]
    return logger, handler


def test_grib_errors_and_log_kwargs_across_xarray_entrypoints(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from gribx import hypercube
    from gribx.xarray_plugin import GribxBackendEntrypoint

    assert "grib_errors" in GribxBackendEntrypoint.open_dataset_parameters
    assert "log" in GribxBackendEntrypoint.open_dataset_parameters

    vals_t = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)
    vals_u = np.linspace(1.0, 12.0, 12, dtype=np.float64).reshape(3, 4)
    bad_prefix = b"GRIB\x00\x00\x50\x01" + b"\x00" * 32

    msg_t_500 = _encode_g2_grid(vals_t, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=0)
    msg_u_850 = _encode_g2_grid(vals_u, shortName="u", typeOfLevel="isobaricInhPa", level=850, forecastTime=0)
    msg_t_500_s6 = _encode_g2_grid(
        vals_t + 1.0, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=6
    )

    # File with BOTH a corrupted GRIB prefix AND a variable merge conflict (isobaricInhPa=500 vs 850)
    corrupt_conflict = tmp_path / "corrupt_conflict.grib2"
    corrupt_conflict.write_bytes(bad_prefix + msg_t_500 + msg_u_850)

    # 1. grib_errors="ignore", errors="raise": skip corrupt prefix, raise on merge conflict
    with pytest.raises(ValueError, match="isobaricInhPa"):
        xr.open_dataset(
            corrupt_conflict,
            engine="gribx",
            backend_kwargs={"grib_errors": "ignore", "errors": "raise", "cache_index": False},
        )

    # 2. grib_errors="raise", errors="ignore": fail on corrupt prefix
    with pytest.raises((ValueError, EOFError)):
        xr.open_dataset(
            corrupt_conflict,
            engine="gribx",
            backend_kwargs={"grib_errors": "raise", "errors": "ignore", "cache_index": False},
        )

    # 3. grib_errors="warn", errors="ignore", custom log: captures corrupt warning only
    log_corrupt, h_corrupt = _make_capture_logger("gribx.test.corrupt_only")
    with xr.open_dataset(
        corrupt_conflict,
        engine="gribx",
        backend_kwargs={
            "grib_errors": "warn",
            "errors": "ignore",
            "log": log_corrupt,
            "cache_index": False,
        },
    ) as ds_w_i:
        assert "t" in ds_w_i.data_vars
        assert "u" not in ds_w_i.data_vars
    msgs_corrupt = [r.getMessage() for r in h_corrupt.records]
    assert any("skipping corrupted GRIB message" in m for m in msgs_corrupt)
    assert not any("skipping variable" in m for m in msgs_corrupt)

    # 4. grib_errors="ignore", errors="warn", custom log: captures merge conflict only
    log_merge, h_merge = _make_capture_logger("gribx.test.merge_only")
    with gribx.open_dataset(
        corrupt_conflict,
        grib_errors="ignore",
        errors="warn",
        log=log_merge,
        cache_index=False,
    ) as ds_i_w:
        assert "t" in ds_i_w.data_vars
    msgs_merge = [r.getMessage() for r in h_merge.records]
    assert not any("skipping corrupted GRIB message" in m for m in msgs_merge)
    assert any("skipping variable" in m for m in msgs_merge)

    # 5. Explicit log=None falls back cleanly to hypercube.LOG
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=hypercube.LOG.name):
        with xr.open_dataset(
            corrupt_conflict,
            engine="gribx",
            backend_kwargs={
                "grib_errors": "warn",
                "errors": "warn",
                "log": None,
                "cache_index": False,
            },
        ) as ds_none_log:
            assert "t" in ds_none_log.data_vars
    cap_msgs = [r.getMessage() for r in caplog.records]
    assert any("skipping corrupted GRIB message" in m for m in cap_msgs)
    assert any("skipping variable" in m for m in cap_msgs)

    # 6. open_datasets and open_datatree accept grib_errors and log
    log_ds, h_ds = _make_capture_logger("gribx.test.open_datasets")
    datasets = gribx.open_datasets(
        corrupt_conflict,
        grib_errors="warn",
        log=log_ds,
        cache_index=False,
    )
    try:
        assert len(datasets) == 2
        assert any("skipping corrupted GRIB message" in r.getMessage() for r in h_ds.records)
    finally:
        for ds in datasets:
            ds.close()

    log_ds_ign, h_ds_ign = _make_capture_logger("gribx.test.open_datasets_ignore")
    datasets_ign = gribx.open_datasets(
        corrupt_conflict,
        grib_errors="ignore",
        log=log_ds_ign,
        cache_index=False,
    )
    try:
        assert len(datasets_ign) == 2
        assert h_ds_ign.records == []
    finally:
        for ds in datasets_ign:
            ds.close()

    if hasattr(xr, "DataTree"):
        log_dt, h_dt = _make_capture_logger("gribx.test.open_datatree")
        with gribx.open_datatree(
            corrupt_conflict,
            grib_errors="warn",
            log=log_dt,
            cache_index=False,
        ) as dt:
            assert len(dt.children) == 2
        assert any("skipping corrupted GRIB message" in r.getMessage() for r in h_dt.records)

        with xr.open_datatree(
            corrupt_conflict,
            engine="gribx",
            grib_errors="ignore",
            cache_index=False,
        ) as dt_xr:
            assert len(dt_xr.children) == 2

    # 7. open_mfdataset: skip_corrupted sets grib_errors without clobbering errors,
    #    and parallel=True/False both honor grib_errors + log.
    mf_step0 = tmp_path / "mf_step0.grib2"
    mf_step6 = tmp_path / "mf_step6.grib2"
    mf_step0.write_bytes(bad_prefix + msg_t_500)
    mf_step6.write_bytes(bad_prefix + msg_t_500_s6)

    for parallel in (False, True):
        log_mf, h_mf = _make_capture_logger(f"gribx.test.mf_warn_{parallel}")
        with gribx.open_mfdataset(
            [mf_step0, mf_step6],
            parallel=parallel,
            grib_errors="warn",
            log=log_mf,
            cache_index=False,
        ) as ds_mf:
            assert ds_mf["t"].shape == (2, 3, 4)
        warn_msgs = [r.getMessage() for r in h_mf.records]
        assert sum("skipping corrupted GRIB message" in m for m in warn_msgs) == 2

        log_mf_ign, h_mf_ign = _make_capture_logger(f"gribx.test.mf_ignore_{parallel}")
        with gribx.open_mfdataset(
            [mf_step0, mf_step6],
            parallel=parallel,
            grib_errors="ignore",
            log=log_mf_ign,
            cache_index=False,
        ) as ds_mf_ign:
            assert ds_mf_ign["t"].shape == (2, 3, 4)
        assert h_mf_ign.records == []

        with pytest.raises((ValueError, EOFError)):
            gribx.open_mfdataset(
                [mf_step0, mf_step6],
                parallel=parallel,
                grib_errors="raise",
                cache_index=False,
            )

    # skip_corrupted=True must not clobber errors="raise"
    mf_conf0 = tmp_path / "mf_conf0.grib2"
    mf_conf6 = tmp_path / "mf_conf6.grib2"
    mf_conf0.write_bytes(bad_prefix + msg_t_500 + msg_u_850)
    mf_conf6.write_bytes(bad_prefix + msg_t_500_s6)
    with pytest.raises(ValueError, match="isobaricInhPa"):
        gribx.open_mfdataset(
            [mf_conf0, mf_conf6],
            skip_corrupted=True,
            errors="raise",
            parallel=True,
            cache_index=False,
        )

    # 8. Invalid grib_errors fails fast with ValueError across all entrypoints
    for call in (
        lambda: xr.open_dataset(mf_step0, engine="gribx", backend_kwargs={"grib_errors": "bad"}),
        lambda: gribx.open_dataset(mf_step0, grib_errors="bad"),
        lambda: gribx.open_datasets(mf_step0, grib_errors="bad"),
        lambda: gribx.open_mfdataset([mf_step0, mf_step6], grib_errors="bad", parallel=True),
        lambda: hypercube.open_file(mf_step0, grib_errors="bad"),
    ):
        with pytest.raises(ValueError, match="unsupported grib_errors"):
            call()
    if hasattr(xr, "DataTree"):
        with pytest.raises(ValueError, match="unsupported grib_errors"):
            gribx.open_datatree(mf_step0, grib_errors="bad")

    # 9. Preserve _source_spec tuple layout for pickled GribxOnDiskArray
    hds = hypercube.open_file(mf_step0, grib_errors="ignore", cache_index=False)
    arr = hds.variables["t"].data
    assert isinstance(arr, hypercube.GribxOnDiskArray)
    assert arr._source_spec[0] == "file"
    assert len(arr._source_spec) == 6
    assert arr._source_spec[5] is True
    roundtripped = pickle.loads(pickle.dumps(arr))
    np.testing.assert_allclose(roundtripped[:, :], vals_t.astype(np.float32), atol=1e-2)


def test_errors_fallback_when_grib_errors_omitted(tmp_path: Path) -> None:
    """When grib_errors is omitted, legacy errors='raise'/'ignore' govern corrupt messages across all 4 entrypoints."""
    from gribx.xarray_plugin import GribxDataStore

    vals_t = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)
    bad_prefix = b"GRIB\x00\x00\x50\x01" + b"\x00" * 32
    msg_0 = _encode_g2_grid(
        vals_t,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        forecastTime=0,
    )
    msg_6 = _encode_g2_grid(
        vals_t + 1.0,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        forecastTime=6,
    )
    corrupt_0 = tmp_path / "legacy_corrupt_0.grib2"
    corrupt_6 = tmp_path / "legacy_corrupt_6.grib2"
    corrupt_0.write_bytes(bad_prefix + msg_0)
    corrupt_6.write_bytes(bad_prefix + msg_6)

    # 1. xr.open_dataset(..., engine="gribx", backend_kwargs={"errors": ...})
    with pytest.raises((ValueError, EOFError)):
        xr.open_dataset(
            corrupt_0,
            engine="gribx",
            backend_kwargs={"errors": "raise", "cache_index": False},
        )
    log_xr, h_xr = _make_capture_logger("gribx.test.legacy_xr_ignore")
    with xr.open_dataset(
        corrupt_0,
        engine="gribx",
        backend_kwargs={"errors": "ignore", "log": log_xr, "cache_index": False},
    ) as ds_xr:
        assert "t" in ds_xr.data_vars
    assert h_xr.records == []

    # 2. GribxDataStore(..., errors=...)
    with pytest.raises((ValueError, EOFError)):
        GribxDataStore(corrupt_0, errors="raise", cache_index=False)
    log_store, h_store = _make_capture_logger("gribx.test.legacy_store_ignore")
    store_ign = GribxDataStore(corrupt_0, errors="ignore", log=log_store, cache_index=False)
    store_ign.close()
    assert h_store.records == []

    # 3. gribx.open_datasets(..., errors=...)
    with pytest.raises((ValueError, EOFError)):
        gribx.open_datasets(corrupt_0, errors="raise", cache_index=False)
    log_dss, h_dss = _make_capture_logger("gribx.test.legacy_open_datasets_ignore")
    dss = gribx.open_datasets(corrupt_0, errors="ignore", log=log_dss, cache_index=False)
    try:
        assert len(dss) == 1
    finally:
        for ds in dss:
            ds.close()
    assert h_dss.records == []

    # 4. gribx.open_mfdataset(..., errors=...) for both parallel=False and parallel=True
    for parallel in (False, True):
        with pytest.raises((ValueError, EOFError)):
            gribx.open_mfdataset(
                [corrupt_0, corrupt_6],
                errors="raise",
                parallel=parallel,
                cache_index=False,
            )
        log_mf, h_mf = _make_capture_logger(f"gribx.test.legacy_mf_ignore_{parallel}")
        with gribx.open_mfdataset(
            [corrupt_0, corrupt_6],
            errors="ignore",
            log=log_mf,
            parallel=parallel,
            cache_index=False,
        ) as ds_mf:
            assert ds_mf["t"].shape == (2, 3, 4)
        assert h_mf.records == []


def _has_memory_cached_array(data: Any) -> bool:
    if hasattr(data, "__dask_graph__"):
        return any(
            isinstance(v, xr.core.indexing.MemoryCachedArray) or "MemoryCachedArray" in repr(v)
            for v in data.__dask_graph__().values()
        )
    cur = data
    for _ in range(8):
        if isinstance(cur, xr.core.indexing.MemoryCachedArray):
            return True
        nxt = getattr(cur, "array", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return False


def test_decode_cf_and_cache_kwargs_across_shared_xarray_readers(tmp_path: Path) -> None:
    from gribx.xarray_plugin import GribxBackendEntrypoint

    sfc_vals = np.linspace(100000.0, 101100.0, 12, dtype=np.float64).reshape(3, 4)
    pl_vals = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)

    msg_sp = _encode_g2_grid(sfc_vals, shortName="sp", typeOfLevel="surface", level=0, forecastTime=6)
    msg_t = _encode_g2_grid(pl_vals, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=6)

    mixed_path = tmp_path / "mixed_decode_cf_cache.grib2"
    mixed_path.write_bytes(msg_sp + msg_t)

    single_path = tmp_path / "single_decode_cf_cache.grib2"
    single_path.write_bytes(msg_t)

    second_path = tmp_path / "second_decode_cf_cache.grib2"
    second_path.write_bytes(
        _encode_g2_grid(pl_vals + 1.0, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=12)
    )

    # 1. gribx.open_datasets: decode_cf=False / True, drop_variables, cf_grid_mapping, cache=False / True
    dss_raw = gribx.open_datasets(
        mixed_path,
        decode_cf=False,
        cf_grid_mapping=True,
        drop_variables=["sp"],
    )
    try:
        assert dss_raw
        assert all("sp" not in ds.variables for ds in dss_raw)
        t_ds_raw = next(ds for ds in dss_raw if "t" in ds.data_vars)
        assert not np.issubdtype(t_ds_raw["time"].dtype, np.datetime64)
        assert not np.issubdtype(t_ds_raw["step"].dtype, np.timedelta64)
        assert "crs" in t_ds_raw.data_vars
        assert "crs" not in t_ds_raw.coords
    finally:
        for ds in dss_raw:
            ds.close()

    dss_cf = gribx.open_datasets(mixed_path, decode_cf=True, cf_grid_mapping=True)
    try:
        t_ds_cf = next(ds for ds in dss_cf if "t" in ds.data_vars)
        assert np.issubdtype(t_ds_cf["time"].dtype, np.datetime64)
        assert np.issubdtype(t_ds_cf["step"].dtype, np.timedelta64)
        assert "crs" in t_ds_cf.coords
    finally:
        for ds in dss_cf:
            ds.close()

    dss_cached = gribx.open_datasets(single_path, cache=True)
    try:
        assert len(dss_cached) == 1
        assert isinstance(dss_cached[0]["t"].variable._data, xr.core.indexing.MemoryCachedArray)
        arr1 = dss_cached[0]["t"].to_numpy()
        assert isinstance(
            dss_cached[0]["t"].variable._data.array,
            xr.core.indexing.NumpyIndexingAdapter,
        )
        np.testing.assert_allclose(arr1, pl_vals.astype(np.float32), atol=1e-2)
    finally:
        for ds in dss_cached:
            ds.close()

    dss_uncached = gribx.open_datasets(single_path, cache=False)
    try:
        assert len(dss_uncached) == 1
        assert not _has_memory_cached_array(dss_uncached[0]["t"].variable._data)
        np.testing.assert_allclose(dss_uncached[0]["t"].to_numpy(), pl_vals.astype(np.float32), atol=1e-2)
    finally:
        for ds in dss_uncached:
            ds.close()

    # 2. GribxBackendEntrypoint.open_groups_as_dict, gribx.open_datatree, xr.open_datatree
    ep = GribxBackendEntrypoint()
    groups_raw = ep.open_groups_as_dict(single_path, decode_cf=False, cache=False)
    try:
        child_raw = next(ds for k, ds in groups_raw.items() if k != "/" and "t" in ds.data_vars)
        assert not np.issubdtype(child_raw["time"].dtype, np.datetime64)
        assert not np.issubdtype(child_raw["step"].dtype, np.timedelta64)
        assert not _has_memory_cached_array(child_raw["t"].variable._data)
    finally:
        for ds in groups_raw.values():
            ds.close()

    groups_cached = ep.open_groups_as_dict(single_path, decode_cf=True, cache=True)
    try:
        child_cached = next(ds for k, ds in groups_cached.items() if k != "/" and "t" in ds.data_vars)
        assert np.issubdtype(child_cached["time"].dtype, np.datetime64)
        assert isinstance(child_cached["t"].variable._data, xr.core.indexing.MemoryCachedArray)
    finally:
        for ds in groups_cached.values():
            ds.close()

    if hasattr(xr, "DataTree"):
        for opener in (
            lambda **kw: gribx.open_datatree(single_path, **kw),
            lambda **kw: xr.open_datatree(single_path, engine="gribx", **kw),
        ):
            with opener(decode_cf=False, cache=False) as dt_raw:
                child = next(c.dataset for c in dt_raw.children.values() if "t" in c.dataset.data_vars)
                assert not np.issubdtype(child["time"].dtype, np.datetime64)
                assert not np.issubdtype(child["step"].dtype, np.timedelta64)
                assert not _has_memory_cached_array(child["t"].variable._data)

            with opener(decode_cf=True, cache=True) as dt_cached:
                child = next(c.dataset for c in dt_cached.children.values() if "t" in c.dataset.data_vars)
                assert np.issubdtype(child["time"].dtype, np.datetime64)
                assert np.issubdtype(child["step"].dtype, np.timedelta64)
                assert _has_memory_cached_array(child["t"].variable._data)
                np.testing.assert_allclose(child["t"].to_numpy(), pl_vals.astype(np.float32), atol=1e-2)

    # 3. FieldList.to_xarray & FieldList.to_datasets: single-index fast path and multi-source fallback path
    fl_single = gribx.open_fieldlist(single_path)
    fl_multi = gribx.open_fieldlist([single_path, second_path])
    for fl in (fl_single, fl_multi):
        with fl.to_xarray(decode_cf=False, cache=False, cf_grid_mapping=True) as ds_raw:
            assert not np.issubdtype(ds_raw["time"].dtype, np.datetime64)
            assert not np.issubdtype(ds_raw["step"].dtype, np.timedelta64)
            assert "crs" in ds_raw.data_vars
            assert "crs" not in ds_raw.coords
            assert not _has_memory_cached_array(ds_raw["t"].variable._data)

        with fl.to_xarray(decode_cf=True, cache=True, cf_grid_mapping=True) as ds_cached:
            assert np.issubdtype(ds_cached["time"].dtype, np.datetime64)
            assert np.issubdtype(ds_cached["step"].dtype, np.timedelta64)
            assert "crs" in ds_cached.coords
            assert _has_memory_cached_array(ds_cached["t"].variable._data)

        dss_fl_raw = fl.to_datasets(decode_cf=False, cache=False)
        try:
            ds_t = next(ds for ds in dss_fl_raw if "t" in ds.data_vars)
            assert not np.issubdtype(ds_t["time"].dtype, np.datetime64)
            assert not np.issubdtype(ds_t["step"].dtype, np.timedelta64)
            assert not _has_memory_cached_array(ds_t["t"].variable._data)
        finally:
            for ds in dss_fl_raw:
                ds.close()

        dss_fl_cached = fl.to_datasets(decode_cf=True, cache=True)
        try:
            ds_t = next(ds for ds in dss_fl_cached if "t" in ds.data_vars)
            assert np.issubdtype(ds_t["time"].dtype, np.datetime64)
            assert np.issubdtype(ds_t["step"].dtype, np.timedelta64)
            assert isinstance(ds_t["t"].variable._data, xr.core.indexing.MemoryCachedArray)
        finally:
            for ds in dss_fl_cached:
                ds.close()

    # 4. chunks with cache=None must not wrap chunked arrays in MemoryCachedArray
    pytest.importorskip("dask")
    dss_chunked = gribx.open_datasets(single_path, chunks="auto", cache=None)
    try:
        assert not _has_memory_cached_array(dss_chunked[0]["t"].variable._data)
        assert dss_chunked[0]["t"].chunks is not None
    finally:
        for ds in dss_chunked:
            ds.close()

    with fl_single.to_xarray(chunks="auto", cache=None) as ds_fl_chunked:
        assert not _has_memory_cached_array(ds_fl_chunked["t"].variable._data)
        assert ds_fl_chunked["t"].chunks is not None

    # 5. Unknown keyword arguments still raise TypeError across all callers
    for bad_call in (
        lambda: gribx.open_datasets(single_path, unknown_kwarg=True),
        lambda: ep.open_groups_as_dict(single_path, unknown_kwarg=True),
        lambda: fl_single.to_xarray(unknown_kwarg=True),
        lambda: fl_single.to_datasets(unknown_kwarg=True),
    ):
        with pytest.raises(TypeError, match="unexpected keyword argument 'unknown_kwarg'"):
            bad_call()
    if hasattr(xr, "DataTree"):
        with pytest.raises(TypeError, match="unexpected keyword argument 'unknown_kwarg'"):
            gribx.open_datatree(single_path, unknown_kwarg=True)


def test_open_mfdataset_decode_cf_cache_and_engine_parity(tmp_path: Path) -> None:
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from gribx.xarray_plugin import GribxBackendEntrypoint

    pl_vals_0 = np.linspace(250.0, 261.0, 12, dtype=np.float64).reshape(3, 4)
    pl_vals_1 = pl_vals_0 + 2.0

    raw_0 = _encode_g2_grid(pl_vals_0, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=6)
    raw_1 = _encode_g2_grid(pl_vals_1, shortName="t", typeOfLevel="isobaricInhPa", level=500, forecastTime=12)

    p0 = tmp_path / "mf_step06.grib2"
    p1 = tmp_path / "mf_step12.grib2"
    p0.write_bytes(raw_0)
    p1.write_bytes(raw_1)
    expected = np.stack([pl_vals_0, pl_vals_1], axis=0).astype(np.float32)

    # 1. decode_cf=False / True with cf_grid_mapping=True and engine=GribxBackendEntrypoint
    with gribx.open_mfdataset(
        [p0, p1],
        decode_cf=False,
        cache=False,
        cf_grid_mapping=True,
        engine=GribxBackendEntrypoint,
    ) as ds_raw:
        assert not np.issubdtype(ds_raw["time"].dtype, np.datetime64)
        assert not np.issubdtype(ds_raw["step"].dtype, np.timedelta64)
        assert "crs" in ds_raw.data_vars
        assert "crs" not in ds_raw.coords
        assert not _has_memory_cached_array(ds_raw["t"].variable._data)
        np.testing.assert_allclose(ds_raw["t"].to_numpy(), expected, atol=1e-2)

    with gribx.open_mfdataset(
        [p0, p1],
        decode_cf=True,
        cache=True,
        cf_grid_mapping=True,
        engine=GribxBackendEntrypoint,
    ) as ds_cached:
        assert np.issubdtype(ds_cached["time"].dtype, np.datetime64)
        assert np.issubdtype(ds_cached["step"].dtype, np.timedelta64)
        assert "crs" in ds_cached.coords
        assert isinstance(ds_cached["t"].variable._data, xr.core.indexing.MemoryCachedArray)
        # Lazy open must not force eager reads into a NumpyIndexingAdapter before indexing.
        assert not isinstance(
            ds_cached["t"].variable._data.array,
            xr.core.indexing.NumpyIndexingAdapter,
        )
        arr = ds_cached["t"].to_numpy()
        assert isinstance(
            ds_cached["t"].variable._data.array,
            xr.core.indexing.NumpyIndexingAdapter,
        )
        np.testing.assert_allclose(arr, expected, atol=1e-2)

    with gribx.open_mfdataset([p0, p1], engine="gribx", cache=False) as ds_str_engine:
        assert not _has_memory_cached_array(ds_str_engine["t"].variable._data)
        np.testing.assert_allclose(ds_str_engine["t"].to_numpy(), expected, atol=1e-2)

    with pytest.raises(ValueError, match="only engine=='gribx' is supported"):
        gribx.open_mfdataset([p0, p1], engine="netcdf4")

    with pytest.raises(TypeError, match="unexpected keyword argument 'unknown_kwarg'"):
        gribx.open_mfdataset([p0, p1], unknown_kwarg=True)

    # 2. chunks must disable MemoryCachedArray even when cache=True or cache=None
    pytest.importorskip("dask")
    for cache_opt in (None, True):
        with gribx.open_mfdataset([p0, p1], chunks="auto", cache=cache_opt) as ds_chunked:
            assert ds_chunked["t"].chunks is not None
            assert not _has_memory_cached_array(ds_chunked["t"].variable._data)
            np.testing.assert_allclose(ds_chunked["t"].to_numpy(), expected, atol=1e-2)

    # 3. Remote HTTP multi-file fixture with decode_cf, cache, and engine=GribxBackendEntrypoint
    idx_0 = (
        json.dumps(
            {
                "param": "t",
                "levtype": "pl",
                "levelist": "500",
                "date": "20240101",
                "time": "0000",
                "step": "6",
                "_offset": 0,
                "_length": len(raw_0),
            }
        )
        + "\n"
    ).encode()
    idx_1 = (
        json.dumps(
            {
                "param": "t",
                "levtype": "pl",
                "levelist": "500",
                "date": "20240101",
                "time": "0000",
                "step": "12",
                "_offset": 0,
                "_length": len(raw_1),
            }
        )
        + "\n"
    ).encode()
    objects: dict[str, bytes] = {
        "/step06.grib2": raw_0,
        "/step06.grib2.index": idx_0,
        "/step12.grib2": raw_1,
        "/step12.grib2.index": idx_1,
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_HEAD(self) -> None:
            payload = objects.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            payload = objects.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_str, e_str = rng[6:].split("-", 1)
                start = int(s_str)
                end = min(int(e_str), len(payload) - 1) if e_str else len(payload) - 1
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        urls = [f"{base_url}/step06.grib2", f"{base_url}/step12.grib2"]

        with gribx.open_mfdataset(
            urls,
            decode_cf=False,
            cache=False,
            engine=GribxBackendEntrypoint,
            header_probe=False,
        ) as ds_rem_raw:
            assert not np.issubdtype(ds_rem_raw["time"].dtype, np.datetime64)
            assert not np.issubdtype(ds_rem_raw["step"].dtype, np.timedelta64)
            assert not _has_memory_cached_array(ds_rem_raw["t"].variable._data)
            np.testing.assert_allclose(ds_rem_raw["t"].to_numpy(), expected, atol=1e-2)

        with gribx.open_mfdataset(
            urls,
            decode_cf=True,
            cache=True,
            engine=GribxBackendEntrypoint,
            header_probe=False,
        ) as ds_rem_cached:
            assert np.issubdtype(ds_rem_cached["time"].dtype, np.datetime64)
            assert np.issubdtype(ds_rem_cached["step"].dtype, np.timedelta64)
            assert isinstance(ds_rem_cached["t"].variable._data, xr.core.indexing.MemoryCachedArray)
            assert not isinstance(
                ds_rem_cached["t"].variable._data.array,
                xr.core.indexing.NumpyIndexingAdapter,
            )
            np.testing.assert_allclose(ds_rem_cached["t"].to_numpy(), expected, atol=1e-2)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_open_datasets_and_datatree_preserve_size_one_geographic_dims(tmp_path: Path) -> None:
    for ni, nj, lat2, lon2 in [(4, 1, 20.0, 30.0), (1, 3, 0.0, 0.0)]:
        raw = gribx.encode_grib2_message(
            np.arange(ni * nj, dtype=np.float64) + 270.0,
            _base_ll_meta(
                shortName="t",
                typeOfLevel="isobaricInhPa",
                level=500,
                Ni=ni,
                Nj=nj,
                latitudeOfFirstGridPointInDegrees=20.0,
                latitudeOfLastGridPointInDegrees=lat2,
                longitudeOfFirstGridPointInDegrees=0.0,
                longitudeOfLastGridPointInDegrees=lon2,
            ),
        )
        p = tmp_path / f"geo_size1_{ni}x{nj}.grib2"
        p.write_bytes(raw)

        with gribx.open_dataset(p) as ds_ref:
            assert ds_ref["t"].dims == ("latitude", "longitude")
            assert ds_ref["t"].shape == (nj, ni)

        dss = gribx.open_datasets(p)
        try:
            assert len(dss) == 1
            assert dss[0]["t"].dims == ("latitude", "longitude")
            assert dss[0]["t"].shape == (nj, ni)
            assert "step" not in dss[0]["t"].dims
        finally:
            for ds in dss:
                ds.close()

        fl = gribx.open_fieldlist(p)
        fl_dss = fl.to_datasets()
        try:
            assert len(fl_dss) == 1
            assert fl_dss[0]["t"].dims == ("latitude", "longitude")
            assert fl_dss[0]["t"].shape == (nj, ni)
        finally:
            for ds in fl_dss:
                ds.close()

        if hasattr(xr, "DataTree"):
            with gribx.open_datatree(p) as dt_open:
                assert dt_open["isobaricInhPa"]["t"].dims == ("latitude", "longitude")
                assert dt_open["isobaricInhPa"]["t"].shape == (nj, ni)
            with fl.to_datatree() as dt_fl:
                assert dt_fl["isobaricInhPa"]["t"].dims == ("latitude", "longitude")
                assert dt_fl["isobaricInhPa"]["t"].shape == (nj, ni)
