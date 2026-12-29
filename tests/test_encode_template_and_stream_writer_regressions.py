"""Regression and ecCodes-oracle tests for GRIB encoding, template cloning, and streaming writer."""

from __future__ import annotations

from pathlib import Path
import struct
import sys

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True

_BASE_GRID: dict[str, object] = {
    "gridType": "regular_ll",
    "latitudeOfFirstGridPointInDegrees": 20.0,
    "latitudeOfLastGridPointInDegrees": 0.0,
    "longitudeOfFirstGridPointInDegrees": 0.0,
    "longitudeOfLastGridPointInDegrees": 30.0,
    "shortName": "t",
    "typeOfLevel": "isobaricInhPa",
    "level": 500,
}


def _extract_grib2_sec4(raw: bytes) -> bytes:
    pos = 16
    end = len(raw) - 4
    while pos + 5 <= end:
        slen = struct.unpack(">I", raw[pos : pos + 4])[0]
        snum = raw[pos + 4]
        if snum == 4:
            return raw[pos : pos + slen]
        pos += slen
    raise AssertionError("Section 4 not found")


# ---------------------------------------------------------------------------
# Scaling underflow / overflow rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edition", [2, 1])
def test_scaling_rejects_decimal_scale_underflow_and_inf_const_ref(edition: int) -> None:
    varying = np.array([[100.0, 200.0], [150.0, 175.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="decimal_scale_factor|underflow"):
        gribx.encode_grib2(
            varying,
            edition=edition,
            packing="simple",
            bits_per_value=16,
            decimal_scale_factor=-400,
            **_BASE_GRID,
        )

    huge = np.array([[1e40, 2e40], [1.5e40, 1.75e40]], dtype=np.float64)
    with pytest.raises(ValueError, match="decimal_scale_factor|underflow|overflow"):
        gribx.encode_grib2(
            huge,
            edition=edition,
            packing="simple",
            bits_per_value=16,
            decimal_scale_factor=-400,
            **_BASE_GRID,
        )


def test_scaling_rejects_binary_scale_exponent_out_of_f64_bounds() -> None:
    tiny = np.array([[0.0, 1e-310, 5e-311, 2e-311]], dtype=np.float64)
    with pytest.raises(ValueError, match="binary scale"):
        gribx.encode_grib2(
            tiny,
            edition=2,
            packing="simple",
            bits_per_value=16,
            gridType="regular_ll",
            latitudeOfFirstGridPointInDegrees=20.0,
            latitudeOfLastGridPointInDegrees=20.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=30.0,
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=500,
        )

    huge = np.array([[0.0, 1.5e308]], dtype=np.float64)
    with pytest.raises(ValueError, match="binary scale|referenceValue"):
        gribx.encode_grib2(
            huge,
            edition=2,
            packing="simple",
            bits_per_value=1,
            gridType="regular_ll",
            latitudeOfFirstGridPointInDegrees=20.0,
            latitudeOfLastGridPointInDegrees=20.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=10.0,
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=500,
        )


# ---------------------------------------------------------------------------
# Statistical PDT 4.8 / 4.11 template cloning & sub-minute endOfOverallTimeInterval
# ---------------------------------------------------------------------------


def test_statistical_pdt_step_units_conversion_without_start_step() -> None:
    eccodes = pytest.importorskip("eccodes")

    tpl_h = gribx.encode_grib2(
        np.zeros((2, 2)),
        stepType="accum",
        stepUnits=1,
        startStep=6,
        endStep=12,
        **_BASE_GRID,
    )
    out_m = gribx.encode_grib2(np.zeros((2, 2)), template=tpl_h, stepUnits=0)
    gid_m = eccodes.codes_new_from_message(out_m)
    try:
        assert eccodes.codes_get(gid_m, "indicatorOfUnitOfTimeRange") == 0
        assert eccodes.codes_get(gid_m, "forecastTime") == 360
        assert eccodes.codes_get(gid_m, "indicatorOfUnitForTimeRange") == 0
        assert eccodes.codes_get(gid_m, "lengthOfTimeRange") == 360
        assert eccodes.codes_get(gid_m, "stepRange") == "6-12"
    finally:
        eccodes.codes_release(gid_m)

    tpl_m = gribx.encode_grib2(
        np.zeros((2, 2)),
        stepType="accum",
        stepUnits=0,
        startStep=360,
        endStep=720,
        **_BASE_GRID,
    )
    out_h = gribx.encode_grib2(np.zeros((2, 2)), template=tpl_m, stepUnits=1)
    gid_h = eccodes.codes_new_from_message(out_h)
    try:
        assert eccodes.codes_get(gid_h, "indicatorOfUnitOfTimeRange") == 1
        assert eccodes.codes_get(gid_h, "forecastTime") == 6
        assert eccodes.codes_get(gid_h, "lengthOfTimeRange") == 6
        assert eccodes.codes_get(gid_h, "stepRange") == "6-12"
    finally:
        eccodes.codes_release(gid_h)

    tpl_indiv = gribx.encode_grib2(
        np.zeros((2, 2)),
        stepType="accum",
        stepUnits=0,
        startStep=90,
        endStep=180,
        **_BASE_GRID,
    )
    with pytest.raises(ValueError, match="without remainder|startStep"):
        gribx.encode_grib2(np.zeros((2, 2)), template=tpl_indiv, stepUnits=1)


def test_statistical_pdt_mixed_units_date_only_clone_preserves_stat_unit() -> None:
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "Ni", 2)
        eccodes.codes_set(gid, "Nj", 2)
        eccodes.codes_set(gid, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(gid, "dataDate", 20240101)
        eccodes.codes_set(gid, "dataTime", 0)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 1)
        eccodes.codes_set(gid, "forecastTime", 6)
        eccodes.codes_set(gid, "indicatorOfUnitForTimeRange", 0)
        eccodes.codes_set(gid, "lengthOfTimeRange", 90)
        eccodes.codes_set(gid, "yearOfEndOfOverallTimeInterval", 2024)
        eccodes.codes_set(gid, "monthOfEndOfOverallTimeInterval", 1)
        eccodes.codes_set(gid, "dayOfEndOfOverallTimeInterval", 1)
        eccodes.codes_set(gid, "hourOfEndOfOverallTimeInterval", 7)
        eccodes.codes_set(gid, "minuteOfEndOfOverallTimeInterval", 30)
        eccodes.codes_set(gid, "secondOfEndOfOverallTimeInterval", 0)
        eccodes.codes_set(gid, "typeOfStatisticalProcessing", 1)
        eccodes.codes_set_values(gid, [1.0, 2.0, 3.0, 4.0])
        tpl_mixed = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    out_mixed = gribx.encode_grib2(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        template=tpl_mixed,
        dataDate=20240201,
    )
    gid2 = eccodes.codes_new_from_message(out_mixed)
    try:
        assert eccodes.codes_get(gid2, "dataDate") == 20240201
        assert eccodes.codes_get(gid2, "indicatorOfUnitOfTimeRange") == 1
        assert eccodes.codes_get(gid2, "forecastTime") == 6
        assert eccodes.codes_get(gid2, "indicatorOfUnitForTimeRange") == 0
        assert eccodes.codes_get(gid2, "lengthOfTimeRange") == 90
        assert eccodes.codes_get(gid2, "yearOfEndOfOverallTimeInterval") == 2024
        assert eccodes.codes_get(gid2, "monthOfEndOfOverallTimeInterval") == 2
        assert eccodes.codes_get(gid2, "dayOfEndOfOverallTimeInterval") == 1
        assert eccodes.codes_get(gid2, "hourOfEndOfOverallTimeInterval") == 7
        assert eccodes.codes_get(gid2, "minuteOfEndOfOverallTimeInterval") == 30
        assert eccodes.codes_get(gid2, "secondOfEndOfOverallTimeInterval") == 0
    finally:
        eccodes.codes_release(gid2)


def test_statistical_pdt_multi_time_range_preserves_pv_and_section4_length() -> None:
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "Ni", 2)
        eccodes.codes_set(gid, "Nj", 2)
        eccodes.codes_set(gid, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(gid, "numberOfTimeRanges", 2)
        eccodes.codes_set(gid, "PVPresent", 1)
        eccodes.codes_set_array(gid, "pv", [100.0, 200.0])
        eccodes.codes_set_values(gid, [1.0, 2.0, 3.0, 4.0])
        tpl_2tr = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    out_inst = gribx.encode_grib2(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        template=tpl_2tr,
        stepType="instant",
    )
    g_inst = eccodes.codes_new_from_message(out_inst)
    try:
        assert eccodes.codes_get(g_inst, "productDefinitionTemplateNumber") == 0
        assert eccodes.codes_get(g_inst, "section4Length") == 42
        assert len(_extract_grib2_sec4(out_inst)) == 42
        assert eccodes.codes_get_array(g_inst, "pv").tolist() == pytest.approx([100.0, 200.0], abs=0.0)
    finally:
        eccodes.codes_release(g_inst)

    out_stat = gribx.encode_grib2(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        template=tpl_2tr,
        endStep=12,
    )
    g_stat = eccodes.codes_new_from_message(out_stat)
    try:
        assert eccodes.codes_get(g_stat, "productDefinitionTemplateNumber") == 8
        assert eccodes.codes_get(g_stat, "numberOfTimeRanges") == 1
        assert eccodes.codes_get(g_stat, "section4Length") == 66
        assert len(_extract_grib2_sec4(out_stat)) == 66
        assert eccodes.codes_get_array(g_stat, "pv").tolist() == pytest.approx([100.0, 200.0], abs=0.0)
    finally:
        eccodes.codes_release(g_stat)


def test_build_section4_statistical_subminute_seconds_parity() -> None:
    eccodes = pytest.importorskip("eccodes")

    msg = gribx.encode_grib2(
        np.zeros((2, 2)),
        dataDate=20240101,
        dataTime=0,
        second=20,
        stepType="accum",
        stepUnits=13,
        startStep=15,
        endStep=75,
        **_BASE_GRID,
    )
    gid = eccodes.codes_new_from_message(msg)
    try:
        assert eccodes.codes_get(gid, "hourOfEndOfOverallTimeInterval") == 0
        assert eccodes.codes_get(gid, "minuteOfEndOfOverallTimeInterval") == 1
        assert eccodes.codes_get(gid, "secondOfEndOfOverallTimeInterval") == 35
        assert eccodes.codes_get(gid, "lengthOfTimeRange") == 60
    finally:
        eccodes.codes_release(gid)


# ---------------------------------------------------------------------------
# isobaricInPa template level/secondLevel scaling & 32/48-bit Complex inheritance
# ---------------------------------------------------------------------------


def test_isobaric_in_pa_template_preserves_pa_unit_for_level_and_second_level() -> None:
    eccodes = pytest.importorskip("eccodes")

    grid_pa = dict(_BASE_GRID, typeOfLevel="isobaricInPa", level=50)
    tpl_pa = gribx.encode_grib2(np.zeros((2, 2)), **grid_pa)

    out_lvl = gribx.encode_grib2(np.zeros((2, 2)), template=tpl_pa, level=75)
    gid1 = eccodes.codes_new_from_message(out_lvl)
    try:
        assert eccodes.codes_get(gid1, "typeOfLevel") == "isobaricInPa"
        assert eccodes.codes_get(gid1, "level") == 75
        assert eccodes.codes_get(gid1, "scaledValueOfFirstFixedSurface") == 75
    finally:
        eccodes.codes_release(gid1)

    out_lvl2 = gribx.encode_grib2(np.zeros((2, 2)), template=tpl_pa, secondLevel=100)
    gid2 = eccodes.codes_new_from_message(out_lvl2)
    try:
        assert eccodes.codes_get(gid2, "scaledValueOfFirstFixedSurface") == 50
        assert eccodes.codes_get(gid2, "scaledValueOfSecondFixedSurface") == 100
    finally:
        eccodes.codes_release(gid2)

    # hPa template must continue scaling hPa -> Pa (x100)
    tpl_hpa = gribx.encode_grib2(np.zeros((2, 2)), **_BASE_GRID)
    out_hpa = gribx.encode_grib2(np.zeros((2, 2)), template=tpl_hpa, level=50)
    gid3 = eccodes.codes_new_from_message(out_hpa)
    try:
        assert eccodes.codes_get(gid3, "typeOfLevel") == "isobaricInhPa"
        assert eccodes.codes_get(gid3, "level") == 50
        assert eccodes.codes_get(gid3, "scaledValueOfFirstFixedSurface") == 5000
    finally:
        eccodes.codes_release(gid3)


@pytest.mark.parametrize("packing", ["complex", "complex_spatial"])
@pytest.mark.parametrize("bpv", [32, 48])
def test_high_bit_complex_template_cloning_preserves_precision(packing: str, bpv: int) -> None:
    vals = np.array([[100.0, 100.0 + 1e-8], [200.0, 200.0 + 1e-8]], dtype=np.float64)
    tpl = gribx.encode_grib2(vals, packing=packing, bits_per_value=bpv, **_BASE_GRID)
    cloned = gribx.encode_grib2(vals, template=tpl)
    decoded = gribx.GribIndex.from_bytes(cloned).decode_one(0, dtype="float64")
    tol = 1e-6 if bpv == 32 else 1e-12
    assert np.max(np.abs(decoded - vals.ravel())) <= tol


# ---------------------------------------------------------------------------
# GribStreamWriter JumpInfo offsets, msg_index uniqueness, append, write_raw_bytes
# ---------------------------------------------------------------------------


def test_stream_writer_bundled_append_and_raw_jump_info_match_index(tmp_path: Path) -> None:
    a = np.linspace(250.0, 290.0, 12, dtype=np.float32).reshape(3, 4)

    # 1. Bundled multi-group write (2 distinct Section-1 dates) + subsequent write
    p_bun = tmp_path / "bundled.grib2"
    with gribx.GribWriter(p_bun, collect_jump_info=True) as w:
        w.write_batch(
            [a, a + 1.0, a + 2.0],
            [
                {**_BASE_GRID, "dataDate": 20240101},
                {**_BASE_GRID, "dataDate": 20240101, "level": 850},
                {**_BASE_GRID, "dataDate": 20240102},
            ],
            packing="ccsds",
            bits_per_value=16,
            bundle_submessages=True,
        )
        w.write(a + 3.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)
        jis = w.jump_infos
        msg_count = w.message_count

    assert msg_count == 4
    assert [ji.msg_index for ji in jis] == [0, 1, 2, 3]
    idx = gribx.GribIndex.open(str(p_bun))
    assert len(idx) == 4
    metas = idx.metadata()
    for i, ji in enumerate(jis):
        assert ji.msg_offset == metas[i]["msgOffset"]
        assert ji.msg_len == metas[i]["msgLen"]
        np.testing.assert_allclose(idx.decode_one(i).reshape(3, 4), a + float(i), atol=1e-2)

    sidecar = tmp_path / "bundled.jump.json"
    sidecar.write_text(gribx.JumpInfo.sidecar_to_json(jis), encoding="utf-8")
    loaded = gribx.JumpInfo.load(str(sidecar))
    assert [ji.msg_index for ji in loaded] == [0, 1, 2, 3]

    # 2. Append mode starts msg_index after existing submessages
    p_app = tmp_path / "append.grib2"
    with gribx.GribWriter(p_app) as w0:
        w0.write(a, packing="ccsds", bits_per_value=16, **_BASE_GRID)
        w0.write(a + 1.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)

    with gribx.GribWriter(p_app, mode="ab", collect_jump_info=True) as w_app:
        w_app.write(a + 5.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)
        w_app.write(a + 6.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)
        app_jis = w_app.jump_infos
        assert w_app.message_count == 2

    idx_app = gribx.GribIndex.open(str(p_app))
    assert len(idx_app) == 4
    app_metas = idx_app.metadata()
    assert [ji.msg_index for ji in app_jis] == [2, 3]
    assert app_jis[0].msg_offset == app_metas[2]["msgOffset"]
    assert app_jis[1].msg_offset == app_metas[3]["msgOffset"]

    # 3. write_message (write_raw_bytes) counts multi-message buffers identically with/without collect_jump_info
    m0 = gribx.encode_grib2(a, packing="ccsds", bits_per_value=16, **_BASE_GRID)
    m1 = gribx.encode_grib2(a + 2.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)
    raw_pair = m0 + m1
    for collect_ji in (False, True):
        p_raw = tmp_path / f"raw_{collect_ji}.grib2"
        with gribx.GribWriter(p_raw, collect_jump_info=collect_ji) as w_raw:
            w_raw.write_message(raw_pair)
            assert w_raw.message_count == 2
            if collect_ji:
                raw_jis = w_raw.jump_infos
                assert [ji.msg_index for ji in raw_jis] == [0, 1]
                assert [ji.msg_offset for ji in raw_jis] == [0, len(m0)]
                assert [ji.msg_len for ji in raw_jis] == [len(m0), len(m1)]


def test_stream_writer_progress_exception_keeps_state_synced(tmp_path: Path) -> None:
    a = np.linspace(250.0, 290.0, 12, dtype=np.float32).reshape(3, 4)
    p = tmp_path / "prog_err.grib2"
    calls = 0

    def _cb(_prog: dict[str, object]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("stop after wave 1")

    with gribx.GribWriter(p, atomic=False, collect_jump_info=True, progress=_cb) as w:
        with pytest.raises(RuntimeError, match="stop after wave 1"):
            w.write_batch(
                [a, a + 1.0],
                [{**_BASE_GRID, "level": 850}, {**_BASE_GRID, "level": 500}],
                packing="ccsds",
                bits_per_value=16,
                wavefront_bytes=1,
            )
        # Wave 1 (both messages in single write_batch call without wavefront split) or wave 1 was written
        written_before = w.message_count
        bytes_before = w.bytes_written
        assert written_before >= 1
        assert len(w.jump_infos) == written_before
        w.write(a + 2.0, packing="ccsds", bits_per_value=16, **_BASE_GRID)
        assert w.message_count == written_before + 1
        assert w.jump_infos[-1].msg_index == written_before
        assert w.jump_infos[-1].msg_offset == bytes_before


# ---------------------------------------------------------------------------
# GribWriter per-call templates, packing inheritance, key_overrides, GRIB1 checks
# ---------------------------------------------------------------------------


def test_gribwriter_per_call_template_matching_and_packing_inheritance(tmp_path: Path) -> None:
    xr = pytest.importorskip("xarray")

    arr = np.linspace(270.0, 300.0, 12, dtype=np.float32).reshape(3, 4)
    tpl_path = tmp_path / "multi.grib2"
    m_t = gribx.encode_grib2(
        arr,
        **_BASE_GRID,
        packing="ccsds",
        bits_per_value=12,
    )
    m_u = gribx.encode_grib2(
        arr,
        **{**_BASE_GRID, "shortName": "u"},
        packing="ccsds",
        bits_per_value=12,
    )
    tpl_path.write_bytes(m_t + m_u)

    # List input + per-call template=<path> must match 'u' then 't' and inherit CCSDS 12-bit
    out_list = tmp_path / "list_tpl.grib2"
    with gribx.GribWriter(out_list) as w:
        w.write_batch([arr, arr], [{"shortName": "u"}, {"shortName": "t"}], template=tpl_path)
    idx_list = gribx.GribIndex.open(str(out_list))
    assert [(m["shortName"], m["packingType"], m["bitsPerValue"]) for m in idx_list.metadata()] == [
        ("u", "grid_ccsds", 12),
        ("t", "grid_ccsds", 12),
    ]

    # write(), write_batch(ndarray), write_array() on template-less writer inherit per-call template packing
    out_single = tmp_path / "single_tpl.grib2"
    with gribx.GribWriter(out_single) as w:
        w.write(arr, template=m_u)
        w.write_batch(
            np.stack([arr, arr], axis=0), [{"shortName": "u"}, {"shortName": "t"}], template=tpl_path
        )
        da = xr.DataArray(
            arr,
            dims=("latitude", "longitude"),
            coords={"latitude": [20.0, 10.0, 0.0], "longitude": [0.0, 10.0, 20.0, 30.0]},
            name="u",
        )
        w.write_array(da, template=m_u)
    idx_single = gribx.GribIndex.open(str(out_single))
    assert [(m["packingType"], m["bitsPerValue"]) for m in idx_single.metadata()] == [
        ("grid_ccsds", 12),
        ("grid_ccsds", 12),
        ("grid_ccsds", 12),
        ("grid_ccsds", 12),
    ]

    # Explicit writer-level packing overrides per-call template unless packing=None is passed
    out_exp = tmp_path / "explicit_override.grib2"
    with gribx.GribWriter(out_exp, packing="simple", bits_per_value=8) as w:
        w.write(arr, template=m_u)
        w.write(arr, template=m_u, packing=None, bits_per_value=None)
    idx_exp = gribx.GribIndex.open(str(out_exp))
    assert [(m["packingType"], m["bitsPerValue"]) for m in idx_exp.metadata()] == [
        ("grid_simple", 8),
        ("grid_ccsds", 12),
    ]


def test_key_overrides_precedence_and_write_batch_fast_paths(tmp_path: Path) -> None:
    arr = np.linspace(270.0, 300.0, 12, dtype=np.float32).reshape(3, 4)

    # 1. GribWriter.write_batch list + ndarray + call_tpl_path: per-row key_overrides beats writer default
    out_ko = tmp_path / "ko_prec.grib2"
    with gribx.GribWriter(out_ko, key_overrides={"centre": 98}) as w:
        w.write_batch(
            [arr, arr],
            [
                {**_BASE_GRID, "key_overrides": {"centre": 7}},
                {**_BASE_GRID},
            ],
        )
        w.write_batch(
            np.stack([arr, arr], axis=0),
            [
                {**_BASE_GRID, "key_overrides": {"centre": 7}},
                {**_BASE_GRID, "key_overrides": {"centre": 7}},
            ],
        )
    idx_ko = gribx.GribIndex.open(str(out_ko))
    assert [m["centre"] for m in idx_ko.metadata()] == ["kwbc", "ecmf", "kwbc", "kwbc"]

    # 2. write_grib2_messages: per-row key_overrides beats batch key_overrides
    out_wgm = tmp_path / "wgm_ko.grib2"
    wgm_meta = {**_BASE_GRID, "Ni": 4, "Nj": 3}
    gribx.write_grib2_messages(
        str(out_wgm),
        [
            (arr, wgm_meta, "simple", 16, 0, None, 2, 0, {"centre": 7}),
            (arr, wgm_meta, "simple", 16, 0, None, 2, 0, None),
        ],
        key_overrides={"centre": 98},
    )
    assert [m["centre"] for m in gribx.GribIndex.open(str(out_wgm)).metadata()] == ["kwbc", "ecmf"]

    # 3. write_grib_from_template_file: per-row key_overrides beats call key_overrides
    xr = pytest.importorskip("xarray")
    tpl_path = tmp_path / "tpl_ko.grib2"
    tpl_path.write_bytes(
        gribx.encode_grib2(arr, **_BASE_GRID) + gribx.encode_grib2(arr, **{**_BASE_GRID, "shortName": "u"})
    )
    ds = xr.Dataset(
        {
            "t": xr.DataArray(arr, dims=("latitude", "longitude")),
            "u": xr.DataArray(arr, dims=("latitude", "longitude")),
        }
    )
    out_tpl_ko = tmp_path / "tpl_ko_out.grib2"
    gribx.to_grib(
        ds,
        out_tpl_ko,
        template=tpl_path,
        key_overrides={"centre": 98},
    )
    assert [m["centre"] for m in gribx.GribIndex.open(str(out_tpl_ko)).metadata()] == ["ecmf", "ecmf"]
    from gribx import _gribx_rs

    out_tpl_ko2 = tmp_path / "tpl_ko_out2.grib2"
    _gribx_rs.write_grib_from_template_file(
        out_tpl_ko2,
        tpl_path,
        [
            ("t", "t", None, None, None, None, arr.reshape(1, 12), [{}], None, None, None, 1, {"centre": 7}),
            ("u", "u", None, None, None, None, arr.reshape(1, 12), [{}], None, None, None, 1, None),
        ],
        key_overrides={"centre": 98},
    )
    assert [m["centre"] for m in gribx.GribIndex.open(str(out_tpl_ko2)).metadata()] == ["kwbc", "ecmf"]

    # 4. write_batch ndarray & heterogeneous metas honor packingType/bitsPerValue
    out_pack = tmp_path / "nd_pack.grib2"
    with gribx.GribWriter(out_pack) as w:
        w.write_batch(
            np.stack([arr, arr], axis=0),
            [
                {**_BASE_GRID, "packingType": "grid_ccsds", "bitsPerValue": 12},
                {**_BASE_GRID, "shortName": "u", "packingType": "grid_ccsds", "bitsPerValue": 12},
            ],
        )
        w.write_batch(
            np.stack([arr, arr], axis=0),
            [
                {**_BASE_GRID, "packingType": "grid_ccsds", "bitsPerValue": 12},
                {**_BASE_GRID, "shortName": "u", "packingType": "grid_simple", "bitsPerValue": 16},
            ],
        )
    assert [
        (m["packingType"], m["bitsPerValue"]) for m in gribx.GribIndex.open(str(out_pack)).metadata()
    ] == [
        ("grid_ccsds", 12),
        ("grid_ccsds", 12),
        ("grid_ccsds", 12),
        ("grid_simple", 16),
    ]


def test_grib1_template_file_rejects_edition2_and_bundle_submessages(tmp_path: Path) -> None:
    arr = np.linspace(270.0, 300.0, 12, dtype=np.float32).reshape(3, 4)
    g1_tpl = tmp_path / "tpl.grib1"
    g1_tpl.write_bytes(gribx.encode_grib2(arr, edition=1, **_BASE_GRID))

    with gribx.GribWriter(tmp_path / "e1.grib", template=g1_tpl, edition=2) as w:
        with pytest.raises(ValueError, match="edition"):
            w.write(arr)
        with pytest.raises(ValueError, match="edition"):
            w.write_batch([arr, arr])
        with pytest.raises(ValueError, match="edition"):
            w.write_batch(np.stack([arr, arr], axis=0))

    with gribx.GribWriter(tmp_path / "b1.grib", template=g1_tpl) as w:
        with pytest.raises(ValueError, match="bundle_submessages"):
            w.write_batch(np.stack([arr, arr], axis=0), bundle_submessages=True)
        with pytest.raises(ValueError, match="bundle_submessages"):
            w.write_batch([arr, arr], bundle_submessages=True)

    # Implicit edition succeeds and emits GRIB1
    out_ok = tmp_path / "ok.grib1"
    with gribx.GribWriter(out_ok, template=g1_tpl) as w:
        w.write(arr)
    assert gribx.GribIndex.open(str(out_ok)).meta_one(0)["edition"] == 1


# ---------------------------------------------------------------------------
# Edge validation & xarray metadata mismatches (Gaussian lon_last, Lambert, 5.61, 5.200, xarray)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("edition", [2, 1])
def test_gaussian_default_lon_last_shifted_and_negative_scan(edition: int) -> None:
    arr = np.zeros((4, 8), dtype=np.float32)
    m_shift = gribx.encode_grib2(
        arr,
        edition=edition,
        gridType="regular_gg",
        Ni=8,
        Nj=4,
        N=2,
        longitudeOfFirstGridPointInDegrees=10.0,
    )
    meta_shift = gribx.GribIndex.from_bytes(m_shift).meta_one(0)
    assert meta_shift["longitudeOfFirstGridPointInDegrees"] == pytest.approx(10.0, abs=1e-3)
    assert meta_shift["longitudeOfLastGridPointInDegrees"] == pytest.approx(325.0, abs=1e-3)
    assert meta_shift["iDirectionIncrementInDegrees"] == pytest.approx(45.0, abs=1e-3)

    m_neg = gribx.encode_grib2(
        arr,
        edition=edition,
        gridType="regular_gg",
        Ni=8,
        Nj=4,
        N=2,
        longitudeOfFirstGridPointInDegrees=315.0,
        iScansNegatively=1,
    )
    meta_neg = gribx.GribIndex.from_bytes(m_neg).meta_one(0)
    assert meta_neg["longitudeOfFirstGridPointInDegrees"] == pytest.approx(315.0, abs=1e-3)
    assert meta_neg["longitudeOfLastGridPointInDegrees"] == pytest.approx(0.0, abs=1e-3)
    assert meta_neg["iDirectionIncrementInDegrees"] == pytest.approx(45.0, abs=1e-3)

    # Reduced Gaussian shifted origin
    pl = [4, 8, 8, 4]
    m_red = gribx.encode_grib2(
        np.zeros(sum(pl), dtype=np.float32),
        edition=edition,
        gridType="reduced_gg",
        N=2,
        pl=pl,
        longitudeOfFirstGridPointInDegrees=10.0,
    )
    meta_red = gribx.GribIndex.from_bytes(m_red).meta_one(0)
    assert meta_red["longitudeOfLastGridPointInDegrees"] == pytest.approx(325.0, abs=1e-3)


def test_lambert_rejects_out_of_range_latin1_and_latin2() -> None:
    with pytest.raises(ValueError, match="latitude"):
        gribx.encode_grib2(
            np.zeros((2, 2), dtype=np.float32),
            gridType="lambert",
            Ni=2,
            Nj=2,
            latitudeOfFirstGridPointInDegrees=30.0,
            longitudeOfFirstGridPointInDegrees=10.0,
            LaDInDegrees=45.0,
            LoVInDegrees=10.0,
            DxInMetres=10000.0,
            DyInMetres=10000.0,
            Latin1InDegrees=120.0,
            Latin2InDegrees=-120.0,
        )


@pytest.mark.parametrize("bad_param", [float("nan"), float("inf"), float("-inf")])
def test_log_simple_rejects_non_finite_preprocessing_param_on_all_nan_field(bad_param: float) -> None:
    with pytest.raises(ValueError, match="preProcessingParameter"):
        gribx.encode_grib2(
            np.full((2, 2), np.nan, dtype=np.float32),
            preProcessingParameter=bad_param,
            packing="log_simple",
            bits_per_value=16,
            **_BASE_GRID,
        )


@pytest.mark.parametrize("bad_dec", [-1, 300])
def test_run_length_template_clone_rejects_out_of_range_decimal_scale(bad_dec: int) -> None:
    vals = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32)
    tpl = gribx.encode_grib2(vals, packing="run_length", bits_per_value=8, **_BASE_GRID)
    with pytest.raises(ValueError, match="decimal_scale_factor"):
        gribx.encode_grib2(vals, template=tpl, decimal_scale_factor=bad_dec)


@pytest.mark.parametrize("step_type,expected_proc", [("sdiff", 8), ("stdanom", 10), ("sum", 11)])
def test_xarray_writer_statistical_step_types_and_seconds(
    tmp_path: Path,
    step_type: str,
    expected_proc: int,
) -> None:
    xr = pytest.importorskip("xarray")

    da = xr.DataArray(
        np.ones((1, 1, 2, 2), dtype=np.float32),
        dims=("time", "step", "latitude", "longitude"),
        coords={
            "time": [np.datetime64("2024-01-01T00:30:15")],
            "step": [np.timedelta64(6, "h")],
            "latitude": [10.0, 0.0],
            "longitude": [0.0, 10.0],
        },
        attrs={"GRIB_shortName": "tp", "GRIB_stepType": step_type},
    )
    out = tmp_path / f"xr_{step_type}.grib2"
    gribx.to_grib(da, out)
    raw_bytes = out.read_bytes()
    meta = gribx.GribIndex.open(str(out)).meta_one(0)
    assert meta["dataDate"] == 20240101
    assert meta["dataTime"] == 30
    assert raw_bytes[16 + 18] == 15
    assert struct.unpack(">H", _extract_grib2_sec4(raw_bytes)[7:9])[0] == 8
    assert meta["stepType"] == step_type
    assert meta["startStep"] == 0
    assert meta["endStep"] == 6

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw_bytes)
    try:
        assert eccodes.codes_get(gid, "productDefinitionTemplateNumber") == 8
        assert eccodes.codes_get(gid, "second") == 15
        assert eccodes.codes_get(gid, "typeOfStatisticalProcessing") == expected_proc
        assert eccodes.codes_get(gid, "stepRange") == "0-6"
    finally:
        eccodes.codes_release(gid)
