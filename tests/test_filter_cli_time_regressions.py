"""Regression and ecCodes-oracle tests for filter Section 4 mutations, CLI set, time arithmetic, and switch compiler."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

import gribx
from gribx.cli import main as cli_main

sys.dont_write_bytecode = True

eccodes = pytest.importorskip("eccodes")


def _base_grid_meta(short_name: str = "t", param_id: int = 130, level: float = 500.0) -> dict[str, object]:
    return {
        "shortName": short_name,
        "paramId": param_id,
        "level": level,
        "typeOfLevel": "isobaricInhPa",
        "centre": 7,
        "Ni": 3,
        "Nj": 2,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 20.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }


def _make_sample_grib2(pdt: int, setup_fn=None) -> bytes:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(gid, "tablesVersion", 34)
        eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
        if setup_fn is not None:
            setup_fn(gid)
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _rewrite_grib2_sec4_pdt(raw: bytes, new_pdt: int) -> bytes:
    pos = 16
    end = len(raw) - 4
    buf = bytearray(raw)
    while pos + 5 <= end:
        slen = struct.unpack_from(">I", buf, pos)[0]
        snum = buf[pos + 4]
        if snum == 4:
            struct.pack_into(">H", buf, pos + 7, new_pdt)
            return bytes(buf)
        pos += slen
    raise ValueError("Section 4 not found")


# ---------------------------------------------------------------------------
# Multi-field CLI `gribx set` regressions
# ---------------------------------------------------------------------------


def test_cli_set_multifield_partial_and_zero_match_no_duplication(tmp_path: Path) -> None:
    arr_u = np.full((2, 3), 10.0, dtype=np.float32)
    arr_v = np.full((2, 3), 20.0, dtype=np.float32)
    arr_t = np.full((2, 3), 280.0, dtype=np.float32)
    m_u = gribx.encode_grib2_message(arr_u, _base_grid_meta("u", 131, 500.0))
    m_v = gribx.encode_grib2_message(arr_v, _base_grid_meta("v", 132, 500.0))
    m_t = gribx.encode_grib2_message(arr_t, _base_grid_meta("t", 130, 850.0))

    inp = tmp_path / "bundled.grib2"
    inp.write_bytes(gribx.bundle_grib2_messages([m_u, m_v, m_t]))

    # Partial match: only u is mutated; v and t must be preserved once each without duplication
    out_partial = tmp_path / "out_partial.grib2"
    rc = cli_main(["set", str(inp), str(out_partial), "-w", "shortName=u", "-s", "centre=98"])
    assert rc == 0
    metas = gribx.GribIndex.open(str(out_partial)).metadata()
    assert [(m["shortName"], m["centre"]) for m in metas] == [
        ("u", "ecmf"),
        ("v", "kwbc"),
        ("t", "kwbc"),
    ]
    idx_out = gribx.GribIndex.open(str(out_partial))
    np.testing.assert_allclose(idx_out.decode_one(0), arr_u.ravel())
    np.testing.assert_allclose(idx_out.decode_one(1), arr_v.ravel())
    np.testing.assert_allclose(idx_out.decode_one(2), arr_t.ravel())

    # Zero match: all 3 submessages must pass through exactly once each
    out_none = tmp_path / "out_none.grib2"
    rc2 = cli_main(["set", str(inp), str(out_none), "-w", "shortName=z", "-s", "centre=98"])
    assert rc2 == 0
    metas_none = gribx.GribIndex.open(str(out_none)).metadata()
    assert [(m["shortName"], m["centre"]) for m in metas_none] == [
        ("u", "kwbc"),
        ("v", "kwbc"),
        ("t", "kwbc"),
    ]

    # Verify ecCodes reads identical field count and metadata
    with open(out_partial, "rb") as f:
        ecc_fields = []
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                ecc_fields.append(
                    (
                        eccodes.codes_get(gid, "shortName"),
                        eccodes.codes_get(gid, "centre", int),
                    )
                )
            finally:
                eccodes.codes_release(gid)
    assert ecc_fields == [("u", 98), ("v", 7), ("t", 7)]


# ---------------------------------------------------------------------------
# Filter Section 4 PDT offsets, isobaricInPa scaling, time unit & stat interval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pdt", [54, 58, 59, 63, 68, 71, 73])
def test_filter_set_number_and_level_on_extended_ensemble_pdts(tmp_path: Path, pdt: int) -> None:
    def _setup(gid: int) -> None:
        eccodes.codes_set(gid, "perturbationNumber", 1)
        eccodes.codes_set(gid, "numberOfForecastsInEnsemble", 20)
        eccodes.codes_set(gid, "level", 500)

    raw = _make_sample_grib2(pdt, _setup)
    src = tmp_path / f"in_{pdt}.grib2"
    dst = tmp_path / f"out_{pdt}.grib2"
    src.write_bytes(raw)

    rules = f'set number = 7;\nset totalNumber = 50;\nset level = 850;\nwrite "{dst}";'
    gribx.filter_grib(src, rules=rules)

    gid = eccodes.codes_new_from_message(dst.read_bytes())
    try:
        assert eccodes.codes_get(gid, "perturbationNumber") == 7
        assert eccodes.codes_get(gid, "numberOfForecastsInEnsemble") == 50
        assert eccodes.codes_get(gid, "level") == 850
        assert eccodes.codes_get(gid, "typeOfLevel") == "isobaricInhPa"
    finally:
        eccodes.codes_release(gid)

    meta = gribx.GribIndex.from_bytes(dst.read_bytes()).meta_one(0)
    assert meta["number"] == 7
    assert meta["totalNumber"] == 50
    assert meta["level"] == 850.0


def test_filter_pdt44_4byte_forecast_time_and_isobaric_in_pa(tmp_path: Path) -> None:
    # 1. isobaricInPa must not be multiplied by 100
    raw0 = _make_sample_grib2(0)
    src0 = tmp_path / "pl.grib2"
    dst_pa = tmp_path / "pa.grib2"
    dst_pa2 = tmp_path / "pa2.grib2"
    src0.write_bytes(raw0)

    gribx.filter_grib(
        src0,
        rules=f'set typeOfLevel = "isobaricInPa";\nset level = 50;\nwrite "{dst_pa}";',
    )
    gid = eccodes.codes_new_from_message(dst_pa.read_bytes())
    try:
        assert eccodes.codes_get(gid, "typeOfLevel") == "isobaricInPa"
        assert eccodes.codes_get(gid, "level") == 50
        assert eccodes.codes_get(gid, "scaledValueOfFirstFixedSurface") == 50
    finally:
        eccodes.codes_release(gid)

    # Mutating level again on an existing isobaricInPa message must also preserve Pa scaling
    gribx.filter_grib(
        dst_pa,
        rules=f'set level = 75;\nwrite "{dst_pa2}";',
    )
    gid2 = eccodes.codes_new_from_message(dst_pa2.read_bytes())
    try:
        assert eccodes.codes_get(gid2, "typeOfLevel") == "isobaricInPa"
        assert eccodes.codes_get(gid2, "level") == 75
    finally:
        eccodes.codes_release(gid2)

    # 2. PDT 4.44 with 4-byte forecastTime (tablesVersion >= 34 -> sec4_len=47)
    raw44 = _make_sample_grib2(
        44,
        lambda gid: (
            eccodes.codes_set(gid, "forecastTime", 12),
            eccodes.codes_set(gid, "level", 500),
        ),
    )
    src44 = tmp_path / "pdt44.grib2"
    dst44 = tmp_path / "pdt44_out.grib2"
    src44.write_bytes(raw44)
    gribx.filter_grib(
        src44,
        rules=f'set step = 24;\nset level = 700;\nwrite "{dst44}";',
    )
    gid44 = eccodes.codes_new_from_message(dst44.read_bytes())
    try:
        assert eccodes.codes_get(gid44, "forecastTime") == 24
        assert eccodes.codes_get(gid44, "level") == 700
    finally:
        eccodes.codes_release(gid44)


def test_filter_subhourly_step_and_statistical_end_interval(tmp_path: Path) -> None:
    # Sub-hourly unit=0 (minutes) -> set step = 6 must update indicatorOfUnitOfTimeRange to 1 (hours)
    raw_sub = _make_sample_grib2(
        0,
        lambda gid: (
            eccodes.codes_set(gid, "dataDate", 20240101),
            eccodes.codes_set(gid, "dataTime", 0),
            eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 0),
            eccodes.codes_set(gid, "forecastTime", 30),
        ),
    )
    src_sub = tmp_path / "sub.grib2"
    dst_sub = tmp_path / "sub_out.grib2"
    src_sub.write_bytes(raw_sub)
    gribx.filter_grib(src_sub, rules=f'set step = 6;\nwrite "{dst_sub}";')
    gid_sub = eccodes.codes_new_from_message(dst_sub.read_bytes())
    try:
        assert eccodes.codes_get(gid_sub, "indicatorOfUnitOfTimeRange") == 1
        assert eccodes.codes_get(gid_sub, "forecastTime") == 6
        assert eccodes.codes_get(gid_sub, "validityDate") == 20240101
        assert eccodes.codes_get(gid_sub, "validityTime") == 600
    finally:
        eccodes.codes_release(gid_sub)

    # Statistical PDT 4.8 and 4.11: mutating dataDate/dataTime/step updates endOfOverallTimeInterval
    for pdt in (8, 11):
        raw_stat = _make_sample_grib2(
            pdt,
            lambda gid: (
                eccodes.codes_set(gid, "dataDate", 20240101),
                eccodes.codes_set(gid, "dataTime", 0),
                eccodes.codes_set(gid, "forecastTime", 0),
                eccodes.codes_set(gid, "lengthOfTimeRange", 6),
            ),
        )
        src_stat = tmp_path / f"stat_{pdt}.grib2"
        dst_stat = tmp_path / f"stat_{pdt}_out.grib2"
        src_stat.write_bytes(raw_stat)
        gribx.filter_grib(
            src_stat,
            rules=(
                f'set dataDate = 20240310;\n'
                f'set dataTime = 1800;\n'
                f'set step = 12;\n'
                f'write "{dst_stat}";'
            ),
        )
        out_bytes = dst_stat.read_bytes()
        gid_s = eccodes.codes_new_from_message(out_bytes)
        meta_s = gribx.GribIndex.from_bytes(out_bytes).meta_one(0)
        try:
            # 2024-03-10 18:00 + 12h (endStep; forecastTime stays 0) = 2024-03-11 06:00
            assert meta_s["startStep"] == eccodes.codes_get(gid_s, "startStep") == 0
            assert meta_s["endStep"] == eccodes.codes_get(gid_s, "endStep") == 12
            assert meta_s["validityDate"] == eccodes.codes_get(gid_s, "validityDate") == 20240311
            assert meta_s["validityTime"] == eccodes.codes_get(gid_s, "validityTime") == 600
        finally:
            eccodes.codes_release(gid_s)


def _make_sample_grib1_step(tri: int, p1: int, p2: int) -> bytes:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        eccodes.codes_set(gid, "dataDate", 20240101)
        eccodes.codes_set(gid, "dataTime", 0)
        eccodes.codes_set(gid, "unitOfTimeRange", 1)
        eccodes.codes_set(gid, "timeRangeIndicator", tri)
        eccodes.codes_set(gid, "P1", p1)
        eccodes.codes_set(gid, "P2", p2)
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def test_filter_statistical_and_instantaneous_step_mutations_eccodes_parity(
    tmp_path: Path,
) -> None:
    # 1. GRIB2 PDT 4.8 [0..6]: set step, set startStep, set endStep, and invalid startStep > endStep
    raw_g2_stat = _make_sample_grib2(
        8,
        lambda gid: (
            eccodes.codes_set(gid, "dataDate", 20240101),
            eccodes.codes_set(gid, "dataTime", 0),
            eccodes.codes_set(gid, "forecastTime", 0),
            eccodes.codes_set(gid, "endStep", 6),
        ),
    )
    src_g2_stat = tmp_path / "g2_stat.grib2"
    src_g2_stat.write_bytes(raw_g2_stat)

    for key, val in (("step", 9), ("startStep", 3), ("endStep", 9)):
        out_gx = tmp_path / f"g2_stat_{key}.grib2"
        gribx.filter_grib(src_g2_stat, rules=f'set {key} = {val};\nwrite "{out_gx}";')
        out_bytes = out_gx.read_bytes()
        gid_gx = eccodes.codes_new_from_message(out_bytes)
        gid_ec = eccodes.codes_new_from_message(raw_g2_stat)
        meta_gx = gribx.GribIndex.from_bytes(out_bytes).meta_one(0)
        try:
            eccodes.codes_set(gid_ec, key, val)
            for k in (
                "forecastTime",
                "lengthOfTimeRange",
                "startStep",
                "endStep",
                "step",
                "stepRange",
                "validityDate",
                "validityTime",
            ):
                assert eccodes.codes_get(gid_gx, k) == eccodes.codes_get(gid_ec, k), (
                    f"GRIB2 PDT 4.8 set {key}={val} mismatch on {k}"
                )
            assert meta_gx["startStep"] == eccodes.codes_get(gid_ec, "startStep")
            assert meta_gx["endStep"] == eccodes.codes_get(gid_ec, "endStep")
            assert meta_gx["stepRange"] == eccodes.codes_get(gid_ec, "stepRange")
            assert meta_gx["validityDate"] == eccodes.codes_get(gid_ec, "validityDate")
            assert meta_gx["validityTime"] == eccodes.codes_get(gid_ec, "validityTime")
        finally:
            eccodes.codes_release(gid_gx)
            eccodes.codes_release(gid_ec)

    with pytest.raises(Exception):
        gribx.filter_grib(
            src_g2_stat,
            rules=f'set startStep = 9;\nwrite "{tmp_path / "g2_stat_err.grib2"}";',
        )

    # 2. GRIB2 PDT 4.0 instantaneous (forecastTime=6)
    raw_g2_inst = _make_sample_grib2(
        0,
        lambda gid: (
            eccodes.codes_set(gid, "dataDate", 20240101),
            eccodes.codes_set(gid, "dataTime", 0),
            eccodes.codes_set(gid, "forecastTime", 6),
        ),
    )
    src_g2_inst = tmp_path / "g2_inst.grib2"
    src_g2_inst.write_bytes(raw_g2_inst)

    for key, val in (("step", 9), ("startStep", 3), ("endStep", 9)):
        out_gx = tmp_path / f"g2_inst_{key}.grib2"
        gribx.filter_grib(src_g2_inst, rules=f'set {key} = {val};\nwrite "{out_gx}";')
        gid_gx = eccodes.codes_new_from_message(out_gx.read_bytes())
        gid_ec = eccodes.codes_new_from_message(raw_g2_inst)
        try:
            eccodes.codes_set(gid_ec, key, val)
            for k in (
                "forecastTime",
                "startStep",
                "endStep",
                "step",
                "stepRange",
                "validityDate",
                "validityTime",
            ):
                assert eccodes.codes_get(gid_gx, k) == eccodes.codes_get(gid_ec, k), (
                    f"GRIB2 PDT 4.0 set {key}={val} mismatch on {k}"
                )
        finally:
            eccodes.codes_release(gid_gx)
            eccodes.codes_release(gid_ec)

    # 3. GRIB1 TRI=4 [0..6]: set step, set startStep, set endStep, and invalid startStep > endStep
    raw_g1_stat = _make_sample_grib1_step(4, 0, 6)
    src_g1_stat = tmp_path / "g1_stat.grib1"
    src_g1_stat.write_bytes(raw_g1_stat)

    for key, val in (("step", 9), ("startStep", 3), ("endStep", 9)):
        out_gx = tmp_path / f"g1_stat_{key}.grib1"
        gribx.filter_grib(src_g1_stat, rules=f'set {key} = {val};\nwrite "{out_gx}";')
        out_bytes = out_gx.read_bytes()
        gid_gx = eccodes.codes_new_from_message(out_bytes)
        gid_ec = eccodes.codes_new_from_message(raw_g1_stat)
        meta_gx = gribx.GribIndex.from_bytes(out_bytes).meta_one(0)
        try:
            eccodes.codes_set(gid_ec, key, val)
            for k in (
                "P1",
                "P2",
                "startStep",
                "endStep",
                "step",
                "stepRange",
                "validityDate",
                "validityTime",
            ):
                assert eccodes.codes_get(gid_gx, k) == eccodes.codes_get(gid_ec, k), (
                    f"GRIB1 TRI=4 set {key}={val} mismatch on {k}"
                )
            assert meta_gx["startStep"] == eccodes.codes_get(gid_ec, "startStep")
            assert meta_gx["endStep"] == eccodes.codes_get(gid_ec, "endStep")
            assert meta_gx["stepRange"] == eccodes.codes_get(gid_ec, "stepRange")
            assert meta_gx["validityDate"] == eccodes.codes_get(gid_ec, "validityDate")
            assert meta_gx["validityTime"] == eccodes.codes_get(gid_ec, "validityTime")
        finally:
            eccodes.codes_release(gid_gx)
            eccodes.codes_release(gid_ec)

    with pytest.raises(Exception):
        gribx.filter_grib(
            src_g1_stat,
            rules=f'set startStep = 9;\nwrite "{tmp_path / "g1_stat_err.grib1"}";',
        )

    # 4. GRIB1 TRI=0 instantaneous (P1=6, P2=0)
    raw_g1_inst = _make_sample_grib1_step(0, 6, 0)
    src_g1_inst = tmp_path / "g1_inst.grib1"
    src_g1_inst.write_bytes(raw_g1_inst)

    for key, val in (("step", 9), ("startStep", 3), ("endStep", 9)):
        out_gx = tmp_path / f"g1_inst_{key}.grib1"
        gribx.filter_grib(src_g1_inst, rules=f'set {key} = {val};\nwrite "{out_gx}";')
        gid_gx = eccodes.codes_new_from_message(out_gx.read_bytes())
        gid_ec = eccodes.codes_new_from_message(raw_g1_inst)
        try:
            eccodes.codes_set(gid_ec, key, val)
            for k in (
                "P1",
                "P2",
                "startStep",
                "endStep",
                "step",
                "stepRange",
                "validityDate",
                "validityTime",
            ):
                assert eccodes.codes_get(gid_gx, k) == eccodes.codes_get(gid_ec, k), (
                    f"GRIB1 TRI=0 set {key}={val} mismatch on {k}"
                )
        finally:
            eccodes.codes_release(gid_gx)
            eccodes.codes_release(gid_ec)


def test_filter_rejects_unsupported_pdt_and_no_surface_pdt(tmp_path: Path) -> None:
    # PDT 4.99 (wave spectra) has no fixed surfaces -> set level must fail cleanly
    raw99 = _make_sample_grib2(99)
    src99 = tmp_path / "pdt99.grib2"
    src99.write_bytes(raw99)
    with pytest.raises(Exception):
        gribx.filter_grib(src99, rules=f'set level = 10;\nwrite "{tmp_path / "o99.grib2"}";')

    # Unsupported PDT (4.999) -> must raise instead of silently writing wrong offsets
    raw999 = _rewrite_grib2_sec4_pdt(_make_sample_grib2(0), 999)
    src999 = tmp_path / "pdt999.grib2"
    src999.write_bytes(raw999)
    with pytest.raises(Exception):
        gribx.filter_grib(src999, rules=f'set level = 10;\nwrite "{tmp_path / "o999.grib2"}";')


# ---------------------------------------------------------------------------
# Time arithmetic: O(1) large steps, overflow safety, units 3..7 statistical block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unit,expected_end_step",
    [
        (3, 720),
        (4, 8760),
        (5, 87600),
        (6, 262800),
        (7, 876000),
    ],
)
def test_statistical_units_3_to_7_end_of_overall_time_interval_parity(
    unit: int, expected_end_step: int
) -> None:
    raw = gribx.encode_grib2_message(
        np.zeros((2, 2), dtype=np.float64),
        meta={
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 10.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
            "shortName": "tp",
            "dataDate": 20240101,
            "dataTime": 0,
            "productDefinitionTemplateNumber": 8,
            "indicatorOfUnitOfTimeRange": unit,
            "forecastTime": 0,
            "stepType": "accum",
            "startStep": 0,
            "endStep": 1,
            "typeOfStatisticalProcessing": 1,
            "lengthOfTimeRange": 1,
            "indicatorOfUnitForTimeRange": unit,
        },
    )
    gid = eccodes.codes_new_from_message(raw)
    meta = gribx.GribIndex.from_bytes(raw).meta_one(0)
    try:
        assert meta["endStep"] == eccodes.codes_get(gid, "endStep") == expected_end_step
        assert meta["validityDate"] == eccodes.codes_get(gid, "validityDate")
        assert meta["validityTime"] == eccodes.codes_get(gid, "validityTime")
        assert (
            eccodes.codes_get(gid, "yearOfEndOfOverallTimeInterval") * 10000
            + eccodes.codes_get(gid, "monthOfEndOfOverallTimeInterval") * 100
            + eccodes.codes_get(gid, "dayOfEndOfOverallTimeInterval")
        ) == meta["validityDate"]
    finally:
        eccodes.codes_release(gid)


def test_large_forecast_time_century_unit_no_hang_or_overflow() -> None:
    gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(gid, "dataDate", 20240101)
        eccodes.codes_set(gid, "dataTime", 0)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 7)
        eccodes.codes_set(gid, "forecastTime", 2_000_000_000)
        raw = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    metas = gribx.GribIndex.from_bytes(raw).metadata()
    assert len(metas) == 1
    assert metas[0]["validityTime"] == 0

    # Missing-sentinel forecastTime (0xFFFF_FFFF -> -2_147_483_647) with unit=2 (days) and unit=3 (months)
    for unit in (2, 3):
        pos = 16
        buf = bytearray(raw)
        while pos + 5 <= len(buf) - 4:
            slen = struct.unpack_from(">I", buf, pos)[0]
            if buf[pos + 4] == 4:
                buf[pos + 17] = unit
                buf[pos + 18 : pos + 22] = b"\xff\xff\xff\xff"
                break
            pos += slen
        metas_sent = gribx.GribIndex.from_bytes(bytes(buf)).metadata()
        assert len(metas_sent) == 1


# ---------------------------------------------------------------------------
# O(1) switch compiler: multi-branch param == <int> & set level -> topLevel
# ---------------------------------------------------------------------------


def test_switch_compiler_param_int_and_level_toplevel_cascade(tmp_path: Path) -> None:
    vals = np.full((2, 3), 280.0, dtype=np.float32)
    m_t = gribx.encode_grib2_message(vals, _base_grid_meta("t", 130, 500.0))
    m_u = gribx.encode_grib2_message(vals, _base_grid_meta("u", 131, 500.0))

    src = tmp_path / "in.grib2"
    src.write_bytes(m_t + m_u)

    # 1. Multi-branch numeric `param == <int>`
    out_t = tmp_path / "out_t.grib2"
    out_u = tmp_path / "out_u.grib2"
    rep = gribx.filter_grib(
        src,
        rules=(
            f'if (param == 130) {{ write "{out_t}"; }}\n'
            f'else if (param == 131) {{ write "{out_u}"; }}'
        ),
    )
    assert rep["matched_messages"] == 2
    assert rep["used_switch_fast_path"] is True
    assert gribx.GribIndex.open(str(out_t)).meta_one(0)["shortName"] == "t"
    assert gribx.GribIndex.open(str(out_u)).meta_one(0)["shortName"] == "u"

    # 2. Mixed `param == 130` and `param == "u"`
    out_mix_t = tmp_path / "mix_t.grib2"
    out_mix_u = tmp_path / "mix_u.grib2"
    rep_mix = gribx.filter_grib(
        src,
        rules=(
            f'if (param == 130) {{ write "{out_mix_t}"; }}\n'
            f'else if (param == "u") {{ write "{out_mix_u}"; }}'
        ),
    )
    assert rep_mix["matched_messages"] == 2
    assert gribx.GribIndex.open(str(out_mix_t)).meta_one(0)["shortName"] == "t"
    assert gribx.GribIndex.open(str(out_mix_u)).meta_one(0)["shortName"] == "u"

    # 3. Cascading `set level = 850` followed by `if (topLevel == 850)`
    out_850 = tmp_path / "out_850.grib2"
    rep_casc = gribx.filter_grib(
        src,
        rules=(
            f'if (topLevel == 500) {{ set level = 850; }}\n'
            f'if (topLevel == 850) {{ write "{out_850}"; }}'
        ),
    )
    assert rep_casc["matched_messages"] == 2
    metas_850 = gribx.GribIndex.open(str(out_850)).metadata()
    assert len(metas_850) == 2
    assert all(m["level"] == 850.0 for m in metas_850)
