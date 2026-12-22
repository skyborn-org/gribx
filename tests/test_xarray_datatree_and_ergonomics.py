"""Tests for issue #201: open_datatree, values_dtype='auto', disambiguate_unknown, and missing_value_attr."""

from __future__ import annotations

import io
import math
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


def _encode_g2_grid(vals: np.ndarray, *, packing: str = "grid_simple", bits_per_value: int = 16, precision: int = 1, **meta_overrides: Any) -> bytes:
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
            np.testing.assert_allclose(dt["surface"].ds["sp"].to_numpy(), sfc_vals.astype(np.float32), atol=1e-2)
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
            _encode_g2_grid(v1, shortName="sp", typeOfLevel="surface", level=0, forecastTime=0, stepType="instant"),
            _encode_g2_grid(acc, shortName="tp", typeOfLevel="surface", level=0, startStep=0, endStep=6, stepType="accum"),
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
                _encode_g2_grid(base, shortName="sp", typeOfLevel="surface", level=0, packing="grid_ieee", precision=2),
                _encode_g2_grid(low_vals, shortName="t", typeOfLevel="surface", level=0, packing="grid_ieee", precision=1),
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
    path_bpv0.write_bytes(_encode_g2_grid(low_vals, shortName="sp", typeOfLevel="surface", level=0, forecastTime=0, bits_per_value=16))
    path_bpv1.write_bytes(_encode_g2_grid(base, shortName="sp", typeOfLevel="surface", level=0, forecastTime=6, bits_per_value=32))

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
                _encode_g2_grid(vals1, discipline=0, parameterCategory=199, parameterNumber=1, typeOfLevel="surface", level=0, forecastTime=0),
                _encode_g2_grid(vals1_s6, discipline=0, parameterCategory=199, parameterNumber=1, typeOfLevel="surface", level=0, forecastTime=6),
                _encode_g2_grid(vals2, discipline=0, parameterCategory=199, parameterNumber=2, typeOfLevel="surface", level=0, forecastTime=0),
                _encode_g2_grid(vals2_s6, discipline=0, parameterCategory=199, parameterNumber=2, typeOfLevel="surface", level=0, forecastTime=6),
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
