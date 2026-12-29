"""Comprehensive tests for extended GRIB2 template key_overrides and Section 1/2/4 patching."""

from __future__ import annotations

import struct
import sys

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _extract_grib2_sections(raw: bytes) -> dict[int, bytes]:
    assert raw[:4] == b"GRIB"
    assert raw[-4:] == b"7777"
    sections: dict[int, bytes] = {0: raw[:16]}
    pos = 16
    end = len(raw) - 4
    while pos < end:
        sec_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        sec_num = raw[pos + 4]
        sections[sec_num] = raw[pos : pos + sec_len]
        pos += sec_len
    assert pos == end
    return sections


def _replace_grib2_section(raw: bytes, sec_num: int, new_sec: bytes) -> bytes:
    secs = _extract_grib2_sections(raw)
    secs[sec_num] = new_sec
    ordered = [secs[0]] + [secs[n] for n in sorted(secs) if n > 0] + [b"7777"]
    out = bytearray(b"".join(ordered))
    out[8:16] = struct.pack(">Q", len(out))
    return bytes(out)


def _base_template(
    *,
    centre: str | int = "ecmf",
    production_status: int = 0,
    pv: list[float] | None = None,
    step_type: str = "instant",
    step_range: str | int = 6,
    sec2_bytes: bytes | None = None,
) -> bytes:
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64).reshape(6, 8)
    meta: dict[str, object] = {
        "centre": centre,
        "subCentre": 0,
        "dataDate": 20240501,
        "dataTime": 1200,
        "productionStatusOfProcessedData": production_status,
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "gridType": "regular_ll",
        "Ni": 8,
        "Nj": 6,
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": 20.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "longitudeOfLastGridPointInDegrees": 135.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "stepUnits": 1,
        "stepType": step_type,
        "stepRange": step_range,
        "packing": "simple",
        "bits_per_value": 16,
    }
    if pv is not None:
        meta["pv"] = pv
        meta["typeOfLevel"] = "hybrid"
        meta["level"] = 2
    raw = gribx.encode_grib2(vals, **meta)
    if sec2_bytes is not None:
        raw = _replace_grib2_section(raw, 2, sec2_bytes)
    return raw


def test_key_overrides_rejects_unsupported_and_readonly_keys():
    tpl = _base_template()
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64)

    for bad_key in ("gridType", "Ni", "edition", "nonExistentKey"):
        with pytest.raises(ValueError, match=bad_key):
            gribx.encode_grib2_message(vals, template=tpl, key_overrides={bad_key: 1})

        with pytest.raises(ValueError, match=bad_key):
            gribx.encode_grib2(vals.reshape(6, 8), template=tpl, key_overrides={bad_key: 1})


def test_key_overrides_section1_and_precedence_over_meta(tmp_path):
    tpl = _base_template()
    vals = np.linspace(265.0, 295.0, 48, dtype=np.float64).reshape(6, 8)

    out = gribx.encode_grib2(
        vals,
        template=tpl,
        shortName="t",
        startStep=0,
        endStep=0,
        dataType="fc",
        key_overrides={
            "tablesVersion": 34,
            "localTablesVersion": 2,
            "significanceOfReferenceTime": 3,
            "productionStatusOfProcessedData": 2,
            "typeOfProcessedData": "pf",
            "paramId": 129,
            "stepType": "accum",
            "stepRange": "6-12",
        },
    )
    meta = gribx.GribIndex.from_bytes(out).meta_one(0)
    assert meta["tablesVersion"] == 34
    assert meta["localTablesVersion"] == 2
    assert meta["significanceOfReferenceTime"] == 3
    assert meta["productionStatusOfProcessedData"] == 2
    assert meta["typeOfProcessedData"] == "pf"
    assert meta["dataType"] == "pf"
    assert meta["shortName"] == "z"
    assert meta["stepType"] == "accum"
    assert meta["startStep"] == 6
    assert meta["endStep"] == 12

    # to_grib(..., key_overrides=...) & write_grib2_messages(..., key_overrides=...)
    da = xr.DataArray(vals, dims=("latitude", "longitude"), name="t")
    out_path = tmp_path / "ko_to_grib.grib2"
    gribx.to_grib(
        da,
        out_path,
        template=tpl,
        key_overrides={"tablesVersion": 33, "typeOfProcessedData": 0},
    )
    m_file = gribx.GribIndex.open(str(out_path)).meta_one(0)
    assert m_file["tablesVersion"] == 33
    assert m_file["typeOfProcessedData"] == "an"

    batch_path = tmp_path / "ko_batch.grib2"
    gribx.write_grib2_messages(
        str(batch_path),
        [
            (vals.ravel(), None, None, None, None, 1, tpl, 0, {"tablesVersion": 31}),
            (vals.ravel(), None, None, None, None, 1, tpl, 0, {"tablesVersion": 32}),
        ],
        key_overrides={"localTablesVersion": 5},
    )
    metas = gribx.GribIndex.open(str(batch_path)).metadata()
    assert [m["tablesVersion"] for m in metas] == [31, 32]
    assert [m["localTablesVersion"] for m in metas] == [5, 5]

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(out)
    try:
        assert eccodes.codes_get(gid, "tablesVersion") == 34
        assert eccodes.codes_get(gid, "localTablesVersion") == 2
        assert eccodes.codes_get(gid, "significanceOfReferenceTime") == 3
        assert eccodes.codes_get(gid, "productionStatusOfProcessedData") == 2
        assert eccodes.codes_get(gid, "typeOfProcessedData") == "pf"
        assert eccodes.codes_get(gid, "shortName") == "z"
    finally:
        eccodes.codes_release(gid)


def test_key_overrides_section2_mars_centre98_and_82():
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64)

    # Centre 98 ECMWF MARS Section 2 with trailing custom payload
    s2_98 = bytes(
        [
            0,
            0,
            0,
            21,
            2,
            0,
            1,  # ldn = 1
            0,
            1,  # class = od
            0,
            9,  # type = fc
            4,
            1,  # stream = oper
            ord("0"),
            ord("0"),
            ord("0"),
            ord("1"),
            0xAA,
            0xBB,
            0xCC,
            0xDD,
        ]
    )
    tpl98 = _base_template(centre="ecmf", sec2_bytes=s2_98)
    out98 = gribx.encode_grib2_message(
        vals,
        template=tpl98,
        key_overrides={
            "grib2LocalSectionNumber": 15,
            "class": "ea",
            "type": "an",
            "stream": "enda",
            "expver": "ab",
        },
    )
    secs98 = _extract_grib2_sections(out98)
    assert secs98[2][-4:] == b"\xaa\xbb\xcc\xdd"
    m98 = gribx.GribIndex.from_bytes(out98).meta_one(0)
    assert m98["localDefinitionNumber"] == 15
    assert m98["marsClass"] == "ea"
    assert m98["marsType"] == "an"
    assert m98["marsStream"] == "enda"
    assert m98["experimentVersionNumber"] == "ab  "

    # Integer expver 42 -> "0042" and integer MARS codes
    out98_int = gribx.encode_grib2_message(
        vals,
        template=tpl98,
        key_overrides={
            "marsClass": 23,
            "marsType": 2,
            "marsStream": 1030,
            "experimentVersionNumber": 42,
        },
    )
    m98_int = gribx.GribIndex.from_bytes(out98_int).meta_one(0)
    assert m98_int["marsClass"] == "ea"
    assert m98_int["marsType"] == "an"
    assert m98_int["marsStream"] == "enda"
    assert m98_int["experimentVersionNumber"] == "0042"

    # Centre 82 (u8 class/type, u16 stream, 4B expver; 11+ payload bytes per local_sec2.rs)
    s2_82 = bytes(
        [
            0,
            0,
            0,
            19,
            2,
            0,
            1,  # ldn = 1
            1,  # class u8
            9,  # type u8
            4,
            1,  # stream u16
            ord("0"),
            ord("0"),
            ord("0"),
            ord("1"),
            0,
            0,
            7,  # local padding + marsModel
            0x7F,
        ]
    )
    tpl82 = _base_template(centre=82, sec2_bytes=s2_82)
    out82 = gribx.encode_grib2_message(
        vals,
        template=tpl82,
        key_overrides={
            "marsClass": "ea",
            "marsType": "an",
            "marsStream": "enda",
            "expver": "8201",
        },
    )
    secs82 = _extract_grib2_sections(out82)
    assert secs82[2][7] == 23
    assert secs82[2][8] == 2
    assert secs82[2][-1] == 0x7F
    assert gribx.GribIndex.from_bytes(out82).meta_one(0)["experimentVersionNumber"] == "8201"

    # Invalid expver / unknown marsClass / missing Sec 2 fail cleanly
    with pytest.raises(ValueError, match="experimentVersionNumber"):
        gribx.encode_grib2_message(vals, template=tpl98, key_overrides={"expver": "toolong"})
    with pytest.raises(ValueError, match="MARS class"):
        gribx.encode_grib2_message(vals, template=tpl98, key_overrides={"marsClass": "nope"})
    tpl_no_s2 = _base_template(centre="ecmf", sec2_bytes=None)
    with pytest.raises(ValueError, match="Section 2"):
        gribx.encode_grib2_message(vals, template=tpl_no_s2, key_overrides={"marsClass": "ea"})


def test_key_overrides_section4_process_second_surface_and_ensemble():
    pv = [0.0, 200.0, 1000.0, 0.0, 0.5, 1.0]
    tpl = _base_template(pv=pv)
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64)

    # 1. Process/cutoff + second fixed surface + ensemble promotion (4.0 -> 4.11) preserving pv
    out = gribx.encode_grib2_message(
        vals,
        template=tpl,
        key_overrides={
            "typeOfGeneratingProcess": 4,
            "backgroundProcess": 12,
            "generatingProcessIdentifier": 99,
            "hoursAfterDataCutoff": 3,
            "minutesAfterDataCutoff": 45,
            "typeOfLevel": "hybrid",
            "level": 3,
            "typeOfSecondFixedSurface": 100,
            "bottomLevel": 850.0,
            "typeOfEnsembleForecast": 3,
            "perturbationNumber": 7,
            "totalNumber": 50,
            "stepType": "accum",
            "stepRange": "6-12",
        },
    )
    secs = _extract_grib2_sections(out)
    assert struct.unpack(">H", secs[4][7:9])[0] == 11
    assert secs[4][11] == 4
    assert secs[4][12] == 12
    assert secs[4][13] == 99
    assert struct.unpack(">H", secs[4][14:16])[0] == 3
    assert secs[4][16] == 45
    assert secs[4][22] == 105
    assert secs[4][28] == 100
    assert secs[4][29] == 0
    assert struct.unpack(">I", secs[4][30:34])[0] == 85_000
    assert secs[4][34:37] == bytes([3, 7, 50])

    idx = gribx.GribIndex.from_bytes(out)
    meta = idx.meta_one(0)
    assert meta["typeOfGeneratingProcess"] == 4
    assert meta["backgroundProcess"] == 12
    assert meta["generatingProcessIdentifier"] == 99
    assert meta["number"] == 7
    assert meta["totalNumber"] == 50
    assert idx.vertical_coords(0)["pv"] == pytest.approx(pv)

    # 2. Layer override & nullable second surface clearing
    out_layer = gribx.encode_grib2_message(
        vals,
        template=tpl,
        key_overrides={
            "typeOfLevel": "depthBelowLandLayer",
            "topLevel": 0.07,
            "bottomLevel": 0.28,
            "scaleFactorOfSecondFixedSurface": 2,
            "scaledValueOfSecondFixedSurface": 28,
        },
    )
    assert gribx.GribIndex.from_bytes(out_layer).meta_one(0)["typeOfLevel"] == "depthBelowLandLayer"
    s4_layer = _extract_grib2_sections(out_layer)[4]
    assert s4_layer[29] == 2
    assert struct.unpack(">I", s4_layer[30:34])[0] == 28

    out_cleared = gribx.encode_grib2_message(
        vals,
        template=out_layer,
        key_overrides={
            "scaleFactorOfSecondFixedSurface": None,
            "scaledValueOfSecondFixedSurface": None,
        },
    )
    s4_cleared = _extract_grib2_sections(out_cleared)[4]
    assert s4_cleared[29] == 0xFF
    assert s4_cleared[30:34] == b"\xff\xff\xff\xff"
