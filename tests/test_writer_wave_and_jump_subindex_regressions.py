"""Regressions for writer wave-spectra/precedence/bundling/Section-3 sync and filtered JumpInfo sub_index resolution."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import GribIndex, encode_grib2, open_dataset, to_grib


def _extract_section(raw_msg: bytes, target_sec: int) -> bytes:
    """Return raw bytes of the first ``target_sec`` section in a GRIB2 message."""
    pos = 16
    while pos + 5 <= len(raw_msg):
        if raw_msg[pos : pos + 4] == b"7777":
            break
        sec_len = int.from_bytes(raw_msg[pos : pos + 4], "big")
        sec_num = raw_msg[pos + 4]
        if sec_num == target_sec:
            return raw_msg[pos : pos + sec_len]
        pos += sec_len
    raise AssertionError(f"GRIB2 message missing Section {target_sec}")


def _section4_pdt(raw_msg: bytes) -> int:
    s4 = _extract_section(raw_msg, 4)
    return int.from_bytes(s4[7:9], "big")


def test_to_grib_auto_routes_wave_spectra_without_explicit_pdt(tmp_path: Path) -> None:
    """to_grib() must auto-detect wave dims/attrs and route to GribWriter without crashing on PDT 99/100."""
    dirs = np.array([0.0, 90.0, 180.0], dtype=np.float64)
    freqs = np.array([0.05, 0.15], dtype=np.float64)
    lats = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    lons = np.array([110.0, 115.0, 120.0, 125.0], dtype=np.float64)

    # 1. DataArray with (direction, frequency, latitude, longitude) and NO explicit pdt/wave_spectra
    vals_det = np.arange(1, 3 * 2 * 3 * 4 + 1, dtype=np.float32).reshape(3, 2, 3, 4) * 0.25
    da_det = xr.DataArray(
        vals_det,
        dims=("direction", "frequency", "latitude", "longitude"),
        coords={"direction": dirs, "frequency": freqs, "latitude": lats, "longitude": lons},
        name="d2fd",
    )
    out_det = tmp_path / "auto_wave_det.grib2"
    to_grib(
        da_det,
        out_det,
        bits_per_value=24,
        grib_keys={"discipline": 10, "parameterCategory": 0, "parameterNumber": 0},
        no_warn=True,
    )
    raw_det = out_det.read_bytes()
    assert _section4_pdt(raw_det) == 99
    ds_det = open_dataset(str(out_det))
    try:
        assert ds_det.sizes["directionNumber"] == 3
        assert ds_det.sizes["frequencyNumber"] == 2
        vname = next(iter(ds_det.data_vars))
        np.testing.assert_allclose(ds_det[vname].values, vals_det, rtol=1e-5, atol=1e-5)
    finally:
        ds_det.close()

    # 2. Ensemble wave Dataset with number + direction + frequency dims (PDT 4.100)
    vals_ens = np.arange(1, 2 * 3 * 2 * 3 * 4 + 1, dtype=np.float32).reshape(2, 3, 2, 3, 4) * 0.1
    da_ens = xr.DataArray(
        vals_ens,
        dims=("number", "direction", "frequency", "latitude", "longitude"),
        coords={
            "number": [1, 2],
            "direction": dirs,
            "frequency": freqs,
            "latitude": lats,
            "longitude": lons,
        },
        name="d2fd",
    )
    out_ens = tmp_path / "auto_wave_ens.grib2"
    to_grib(
        da_ens.to_dataset(),
        out_ens,
        bits_per_value=24,
        grib_keys={"discipline": 10, "parameterCategory": 0, "parameterNumber": 0},
        no_warn=True,
    )
    assert _section4_pdt(out_ens.read_bytes()) == 100
    idx_ens = GribIndex.open(str(out_ens))
    assert len(idx_ens.metadata()) == 12
    assert {m["number"] for m in idx_ens.metadata()} == {1, 2}

    # 3. DataArray with GRIB_productDefinitionTemplateNumber=103 in attrs (no direction/frequency dims)
    da_attr_103 = xr.DataArray(
        np.full((3, 4), 2.25, dtype=np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        attrs={
            "GRIB_productDefinitionTemplateNumber": 103,
            "GRIB_discipline": 10,
            "GRIB_parameterCategory": 0,
            "GRIB_parameterNumber": 3,
            "GRIB_typeOfWavePeriodInterval": 2,
            "GRIB_lowerWavePeriodLimit": 8.0,
            "GRIB_upperWavePeriodLimit": 12.5,
        },
        name="swh",
    )
    out_103 = tmp_path / "auto_wave_attr_103.grib2"
    to_grib(da_attr_103, out_103, bits_per_value=24, no_warn=True)
    assert _section4_pdt(out_103.read_bytes()) == 103


def test_grib_writer_route_preserves_ds_da_coord_grib_keys_precedence(tmp_path: Path) -> None:
    """GribWriter route must preserve ds.attrs < da.attrs < coords < grib_keys precedence."""
    lats = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    lons = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    levels = np.array([500.0, 850.0], dtype=np.float64)
    times = np.array(["2025-02-01T00:00", "2025-02-02T00:00"], dtype="datetime64[ns]")

    t_vals = np.linspace(230.0, 290.0, 2 * 2 * 3 * 4, dtype=np.float32).reshape(2, 2, 3, 4)
    u_vals = np.linspace(-10.0, 25.0, 2 * 2 * 3 * 4, dtype=np.float32).reshape(2, 2, 3, 4)

    ds = xr.Dataset(
        data_vars={
            "t": xr.DataArray(
                t_vals,
                dims=("time", "isobaricInhPa", "latitude", "longitude"),
                coords={"time": times, "isobaricInhPa": levels, "latitude": lats, "longitude": lons},
                attrs={"GRIB_centre": "kwbc", "GRIB_subCentre": 2, "GRIB_dataDate": 20210101},
            ),
            "u": xr.DataArray(
                u_vals,
                dims=("time", "isobaricInhPa", "latitude", "longitude"),
                coords={"time": times, "isobaricInhPa": levels, "latitude": lats, "longitude": lons},
                attrs={"GRIB_centre": "rjtd"},
            ),
        },
        attrs={
            "GRIB_centre": "ecmf",
            "GRIB_subCentre": 1,
            "GRIB_level": 1000.0,
            "GRIB_dataDate": 20200101,
        },
    )

    for bundle in (False, True):
        out = tmp_path / f"precedence_bundle_{bundle}.grib2"
        to_grib(
            ds,
            out,
            num_threads=2,
            quantize_bits=12,
            bundle_submessages=bundle,
            grib_keys={"subCentre": 9, "dataTime": 600},
            no_warn=True,
        )
        metas = GribIndex.open(str(out)).metadata()
        assert len(metas) == 8
        t_metas = [m for m in metas if m["shortName"] == "t"]
        u_metas = [m for m in metas if m["shortName"] == "u"]
        assert len(t_metas) == 4
        assert len(u_metas) == 4
        # da.attrs beats ds.attrs
        assert all(m["centre"] == "kwbc" for m in t_metas)
        assert all(m["centre"] == "rjtd" for m in u_metas)
        # grib_keys beats da.attrs and ds.attrs
        assert all(m["subCentre"] == 9 and m["dataTime"] == 600 for m in metas)
        # coords beat ds.attrs and da.attrs
        assert [m["level"] for m in t_metas] == [500, 850, 500, 850]
        assert [m["dataDate"] for m in t_metas] == [20250201, 20250201, 20250202, 20250202]


def test_grib_writer_route_bundles_across_variables(tmp_path: Path) -> None:
    """bundle_submessages=True must emit one multi-field GRIB2 message across variables on GribWriter route."""
    lats = np.array([0.0, 10.0, 20.0], dtype=np.float64)
    lons = np.array([100.0, 110.0, 120.0, 130.0], dtype=np.float64)
    t_arr = np.linspace(250.0, 300.0, 12, dtype=np.float32).reshape(3, 4)
    u_arr = np.linspace(-15.0, 20.0, 12, dtype=np.float32).reshape(3, 4)

    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t_arr, dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons}
            ),
            "u": xr.DataArray(
                u_arr, dims=("latitude", "longitude"), coords={"latitude": lats, "longitude": lons}
            ),
        }
    )

    out_q = tmp_path / "bundled_quantized.grib2"
    to_grib(ds, out_q, bundle_submessages=True, quantize_bits=12, bits_per_value=16, no_warn=True)
    raw_q = out_q.read_bytes()
    assert raw_q.count(b"GRIB") == 1
    idx_q = GribIndex.open(str(out_q))
    assert len(idx_q.metadata()) == 2
    assert [m["shortName"] for m in idx_q.metadata()] == ["t", "u"]
    np.testing.assert_allclose(
        idx_q.decode_one(0, dtype="float64").reshape(3, 4), t_arr, rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        idx_q.decode_one(1, dtype="float64").reshape(3, 4), u_arr, rtol=1e-2, atol=1e-2
    )

    # Also test multi-variable wave spectra bundling (auto-routed to GribWriter)
    dirs = np.array([0.0, 90.0], dtype=np.float64)
    freqs = np.array([0.05, 0.10], dtype=np.float64)
    swh_arr = np.arange(1, 2 * 2 * 3 * 4 + 1, dtype=np.float32).reshape(2, 2, 3, 4) * 0.1
    mwp_arr = np.arange(1, 2 * 2 * 3 * 4 + 1, dtype=np.float32).reshape(2, 2, 3, 4) * 0.2
    wave_ds = xr.Dataset(
        {
            "d2fd": xr.DataArray(
                swh_arr,
                dims=("direction", "frequency", "latitude", "longitude"),
                coords={"direction": dirs, "frequency": freqs, "latitude": lats, "longitude": lons},
                attrs={"GRIB_discipline": 10, "GRIB_parameterCategory": 0, "GRIB_parameterNumber": 0},
            ),
            "swh": xr.DataArray(
                mwp_arr,
                dims=("direction", "frequency", "latitude", "longitude"),
                coords={"direction": dirs, "frequency": freqs, "latitude": lats, "longitude": lons},
                attrs={"GRIB_discipline": 10, "GRIB_parameterCategory": 0, "GRIB_parameterNumber": 3},
            ),
        }
    )
    out_w = tmp_path / "bundled_wave.grib2"
    to_grib(wave_ds, out_w, bundle_submessages=True, bits_per_value=24, no_warn=True)
    raw_w = out_w.read_bytes()
    assert raw_w.count(b"GRIB") == 1
    assert len(GribIndex.open(str(out_w)).metadata()) == 8

    # Also test template_path + quantize_bits + bundle_submessages=True across variables
    tpl_path = tmp_path / "tpl_multi.grib2"
    to_grib(ds, tpl_path, bits_per_value=24, no_warn=True)
    out_tpl = tmp_path / "bundled_tpl_q.grib2"
    to_grib(ds, out_tpl, template=tpl_path, bundle_submessages=True, quantize_bits=12, no_warn=True)
    assert out_tpl.read_bytes().count(b"GRIB") == 1
    assert [m["shortName"] for m in GribIndex.open(str(out_tpl)).metadata()] == ["t", "u"]


def test_hovmoller_time_sync_and_time_section_physical_meaning_of_vertical_coord(tmp_path: Path) -> None:
    """Section 3 Hovmoller/time_section time sync and GDT 3.1200 physicalMeaningOfVerticalCoordinate must work across all paths."""
    hm_da = xr.DataArray(
        np.linspace(1.0, 8.0, 8, dtype=np.float32).reshape(2, 4),
        dims=("time_step", "horizontal"),
        name="2t",
    )
    hm_path = tmp_path / "hov_to_grib.grib2"
    to_grib(
        hm_da,
        hm_path,
        grid_type="Hovmoller",
        bits_per_value=24,
        grib_keys={"dataDate": 20250615, "dataTime": 1830, "second": 45},
        no_warn=True,
    )
    s3_hm = _extract_section(hm_path.read_bytes(), 3)
    assert int.from_bytes(s3_hm[76:78], "big") == 2025
    assert (s3_hm[78], s3_hm[79], s3_hm[80], s3_hm[81], s3_hm[82]) == (6, 15, 18, 30, 45)

    # Also test encode_grib2 directly for Hovmoller and explicit year override
    raw_hm = encode_grib2(
        np.linspace(1.0, 8.0, 8, dtype=np.float32).reshape(2, 4),
        shortName="2t",
        gridType="Hovmoller",
        numberOfHorizontalPoints=4,
        numberOfTimeSteps=2,
        dataDate=20250615,
        dataTime=1215,
    )
    s3_hm_enc = _extract_section(raw_hm, 3)
    assert int.from_bytes(s3_hm_enc[76:78], "big") == 2025
    assert (s3_hm_enc[78], s3_hm_enc[79], s3_hm_enc[80], s3_hm_enc[81], s3_hm_enc[82]) == (6, 15, 12, 15, 0)

    raw_hm_override = encode_grib2(
        np.linspace(1.0, 8.0, 8, dtype=np.float32).reshape(2, 4),
        shortName="2t",
        gridType="Hovmoller",
        numberOfHorizontalPoints=4,
        numberOfTimeSteps=2,
        dataDate=20250615,
        dataTime=1215,
        year=2023,
    )
    s3_hm_ov = _extract_section(raw_hm_override, 3)
    assert int.from_bytes(s3_hm_ov[76:78], "big") == 2023
    assert (s3_hm_ov[78], s3_hm_ov[79], s3_hm_ov[80], s3_hm_ov[81], s3_hm_ov[82]) == (6, 15, 12, 15, 0)

    # Explicit partial overrides (month + hour) alongside dataDate/dataTime without year
    raw_hm_partial = encode_grib2(
        np.linspace(1.0, 8.0, 8, dtype=np.float32).reshape(2, 4),
        shortName="2t",
        gridType="Hovmoller",
        numberOfHorizontalPoints=4,
        numberOfTimeSteps=2,
        dataDate=20250615,
        dataTime=1215,
        month=9,
        hour=18,
    )
    s3_hm_partial = _extract_section(raw_hm_partial, 3)
    assert int.from_bytes(s3_hm_partial[76:78], "big") == 2025
    assert (
        s3_hm_partial[78],
        s3_hm_partial[79],
        s3_hm_partial[80],
        s3_hm_partial[81],
        s3_hm_partial[82],
    ) == (9, 15, 18, 15, 0)

    # GDT 3.1200 time_section: partial year override alongside dataDate/dataTime
    raw_ts_partial = encode_grib2(
        np.linspace(10.0, 60.0, 6, dtype=np.float32).reshape(3, 2),
        shortName="u",
        gridType="time_section",
        numberOfTimeSteps=3,
        numberOfVerticalPoints=2,
        dataDate=20250615,
        dataTime=630,
        year=2022,
        second=12,
        physicalMeaningOfVerticalCoordinate=105,
    )
    s3_ts_partial = _extract_section(raw_ts_partial, 3)
    assert int.from_bytes(s3_ts_partial[29:31], "big") == 2022
    assert (
        s3_ts_partial[31],
        s3_ts_partial[32],
        s3_ts_partial[33],
        s3_ts_partial[34],
        s3_ts_partial[35],
    ) == (6, 15, 6, 30, 12)
    assert s3_ts_partial[38] == 105

    # GDT 3.1200 time_section: physicalMeaningOfVerticalCoordinate & time sync
    raw_ts = encode_grib2(
        np.linspace(10.0, 60.0, 6, dtype=np.float32).reshape(3, 2),
        shortName="u",
        gridType="time_section",
        numberOfTimeSteps=3,
        numberOfVerticalPoints=2,
        dataDate=20250615,
        dataTime=600,
        physicalMeaningOfVerticalCoordinate=105,
    )
    s3_ts = _extract_section(raw_ts, 3)
    assert int.from_bytes(s3_ts[29:31], "big") == 2025
    assert (s3_ts[31], s3_ts[32], s3_ts[33], s3_ts[34], s3_ts[35]) == (6, 15, 6, 0, 0)
    assert s3_ts[38] == 105

    ecc = pytest.importorskip("eccodes") if importlib.util.find_spec("eccodes") else None
    if ecc is not None:
        gid_hm = ecc.codes_new_from_message(raw_hm)
        try:
            assert ecc.codes_get_long(gid_hm, "year") == 2025
            assert ecc.codes_get_long(gid_hm, "month") == 6
            assert ecc.codes_get_long(gid_hm, "day") == 15
        finally:
            ecc.codes_release(gid_hm)

        gid_ts = ecc.codes_new_from_message(raw_ts)
        try:
            assert ecc.codes_get_long(gid_ts, "physicalMeaningOfVerticalCoordinate") == 105
        finally:
            ecc.codes_release(gid_ts)


@pytest.mark.parametrize("packing", ["ccsds", "complex", "complex_spatial"])
def test_jump_decode_filtered_index_submessage_resolution(tmp_path: Path, packing: str) -> None:
    """Issue #239: filtered GribIndex selecting sub_index > 0 (msg_index == 0) must not resolve sub 0."""
    n_pts = 16
    t_vals = np.arange(n_pts, dtype=np.float64) + 100.0
    t_vals[0] = np.nan  # sub 0 has bitmap at index 0
    t_vals[5] = np.nan
    u_vals = np.arange(10, 10 + n_pts, dtype=np.float64)  # sub 1 has NO bitmap
    v_vals = np.arange(50, 50 + n_pts, dtype=np.float64)
    v_vals[1] = np.nan  # sub 2 has a DIFFERENT bitmap

    base_meta: dict[str, Any] = {
        "dataDate": 20260401,
        "dataTime": 0,
        "Ni": 4,
        "Nj": 4,
        "latitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "latitudeOfLastGridPointInDegrees": 3.0,
        "longitudeOfLastGridPointInDegrees": 3.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
    }

    bundled_path = tmp_path / f"bundled_{packing}.grib2"
    gribx.write_grib2_messages(
        str(bundled_path),
        [
            (t_vals, {**base_meta, "shortName": "t"}, packing, 16, 0, 1, None),
            (u_vals, {**base_meta, "shortName": "u"}, packing, 16, 0, 1, None),
            (v_vals, {**base_meta, "shortName": "v"}, packing, 16, 0, 1, None),
        ],
        bundle_submessages=True,
    )
    assert bundled_path.read_bytes().count(b"GRIB") == 1

    idx_u = GribIndex.open(str(bundled_path), filter_by_keys={"shortName": "u"})
    ji_u = idx_u.jump_info(0)
    assert ji_u is not None
    assert ji_u.msg_index == 0
    assert ji_u.sec6_offset is None
    assert ji_u.sec7_payload_offset > 0

    sliced_u, _ = gribx.jump_decode_file(str(bundled_path), [(0, 4)], jump_info=ji_u, dtype="float64")
    np.testing.assert_allclose(sliced_u, [10.0, 11.0, 12.0, 13.0], rtol=1e-6, atol=1e-6)

    full_u, _ = gribx.jump_decode_file(str(bundled_path), [(0, n_pts)], jump_info=ji_u, dtype="float64")
    np.testing.assert_allclose(full_u, u_vals, rtol=1e-6, atol=1e-6)

    idx_v = GribIndex.open(str(bundled_path), filter_by_keys={"shortName": "v"})
    ji_v = idx_v.jump_info(0)
    assert ji_v is not None
    assert ji_v.msg_index == 0
    sliced_v, _ = gribx.jump_decode_file(str(bundled_path), [(0, 4)], jump_info=ji_v, dtype="float64")
    np.testing.assert_allclose(sliced_v, v_vals[:4], equal_nan=True, rtol=1e-6, atol=1e-6)

    # Also test a multi-message file where each message is bundled and filtered index picks msg 1 sub 1
    multi_path = tmp_path / f"multi_bundled_{packing}.grib2"
    m0 = gribx.bundle_grib2_messages(
        [
            gribx.encode_grib2_message(
                t_vals,
                {**base_meta, "shortName": "t", "dataDate": 20260401},
                packing=packing,
                bits_per_value=16,
            ),
            gribx.encode_grib2_message(
                u_vals,
                {**base_meta, "shortName": "u", "dataDate": 20260401},
                packing=packing,
                bits_per_value=16,
            ),
        ]
    )
    m1 = gribx.bundle_grib2_messages(
        [
            gribx.encode_grib2_message(
                t_vals,
                {**base_meta, "shortName": "t", "dataDate": 20260402},
                packing=packing,
                bits_per_value=16,
            ),
            gribx.encode_grib2_message(
                u_vals + 100.0,
                {**base_meta, "shortName": "u", "dataDate": 20260402},
                packing=packing,
                bits_per_value=16,
            ),
        ]
    )
    multi_path.write_bytes(m0 + m1)
    idx_m1_u = GribIndex.open(str(multi_path), filter_by_keys={"shortName": "u", "dataDate": 20260402})
    ji_m1_u = idx_m1_u.jump_info(0)
    assert ji_m1_u is not None
    assert ji_m1_u.msg_index == 0
    assert ji_m1_u.msg_offset > 0
    sliced_m1_u, _ = gribx.jump_decode_file(str(multi_path), [(0, 4)], jump_info=ji_m1_u, dtype="float64")
    np.testing.assert_allclose(sliced_m1_u, [110.0, 111.0, 112.0, 113.0], rtol=1e-6, atol=1e-6)


def test_to_grib_writer_route_forwards_popped_grib_keys_encoding_controls(tmp_path: Path) -> None:
    """to_grib() on GribWriter route must honor packingType/bitsPerValue/decimalScaleFactor/precision in grib_keys."""
    dirs = np.array([0.0, 90.0], dtype=np.float64)
    freqs = np.array([0.05, 0.10], dtype=np.float64)
    lats = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    lons = np.array([110.0, 115.0, 120.0, 125.0], dtype=np.float64)
    wave_vals = np.linspace(0.1, 4.8, 2 * 2 * 3 * 4, dtype=np.float32).reshape(2, 2, 3, 4)
    wave_da = xr.DataArray(
        wave_vals,
        dims=("direction", "frequency", "latitude", "longitude"),
        coords={"direction": dirs, "frequency": freqs, "latitude": lats, "longitude": lons},
        name="d2fd",
    )

    out_wave = tmp_path / "wave_gk_controls.grib2"
    to_grib(
        wave_da,
        out_wave,
        grib_keys={
            "discipline": 10,
            "parameterCategory": 0,
            "parameterNumber": 0,
            "packingType": "grid_ccsds",
            "bitsPerValue": 24,
            "decimalScaleFactor": 1,
        },
        no_warn=True,
    )
    m_wave = GribIndex.open(str(out_wave)).meta_one(0)
    assert m_wave["packingType"] == "grid_ccsds"
    assert m_wave["bitsPerValue"] == 24
    s5_wave = _extract_section(out_wave.read_bytes(), 5)
    assert int.from_bytes(s5_wave[17:19], "big") == 1

    # Also test edition=1 via grib_keys on GribWriter route (triggered by num_threads=2)
    t_da = xr.DataArray(
        np.linspace(250.0, 300.0, 12, dtype=np.float64).reshape(3, 4),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="t",
    )
    out_ed1 = tmp_path / "gk_edition1.grib1"
    to_grib(
        t_da,
        out_ed1,
        num_threads=2,
        grib_keys={"edition": 1, "bitsPerValue": 12},
        no_warn=True,
    )
    raw_ed1 = out_ed1.read_bytes()
    assert raw_ed1[:4] == b"GRIB" and raw_ed1[7] == 1
    assert GribIndex.open(str(out_ed1)).meta_one(0)["bitsPerValue"] == 12

    # Also test quantize_bits + grib_keys encoding controls together (both single and bundled)
    u_da = xr.DataArray(
        np.linspace(-10.0, 20.0, 12, dtype=np.float64).reshape(3, 4),
        dims=("latitude", "longitude"),
        coords={"latitude": lats, "longitude": lons},
        name="u",
    )
    out_q_ieee = tmp_path / "q_gk_ieee.grib2"
    to_grib(
        xr.Dataset({"t": t_da, "u": u_da}),
        out_q_ieee,
        quantize_bits=12,
        bundle_submessages=True,
        grib_keys={
            "packingType": "grid_ieee",
            "precision": 2,
        },
        no_warn=True,
    )
    raw_ieee = out_q_ieee.read_bytes()
    assert raw_ieee.count(b"GRIB") == 1
    metas_ieee = GribIndex.open(str(out_q_ieee)).metadata()
    assert len(metas_ieee) == 2
    assert all(m["packingType"] == "grid_ieee" for m in metas_ieee)
    assert all(m["precision"] == 2 for m in metas_ieee)
