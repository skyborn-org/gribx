"""Tests for ecCodes 2.51.0 registry upgrade, PDT 4.208-4.212 decoding, and GDT 3.140 flags."""

from __future__ import annotations

import struct
import sys

import numpy as np

sys.dont_write_bytecode = True


def _split_grib2_sections(raw: bytes) -> list[bytes]:
    assert raw[:4] == b"GRIB" and raw[-4:] == b"7777"
    sections: list[bytes] = [raw[:16]]
    pos = 16
    end = len(raw) - 4
    while pos < end:
        sec_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        sections.append(raw[pos : pos + sec_len])
        pos += sec_len
    assert pos == end
    return sections


def _reassemble_grib2(sections: list[bytes], discipline: int | None = None) -> bytes:
    buf = bytearray()
    for sec in sections:
        buf.extend(sec)
    buf.extend(b"7777")
    if discipline is not None:
        buf[6] = discipline
    struct.pack_into(">Q", buf, 8, len(buf))
    return bytes(buf)


def _build_pdt_208_to_212_section4(pdt: int) -> bytes:
    is_chem = pdt in (210, 211, 212)
    is_leps = pdt in (208, 209, 211)
    is_refc = pdt in (208, 209)
    is_stat = pdt in (209, 212)

    body = bytearray()
    # template.4.parameter.def: category, number
    body.extend((20, 2) if is_chem else (0, 0))
    # template.4.chemical.def
    if is_chem:
        body.extend(struct.pack(">H", 5))  # constituentType = 5 (NO2)
    # template.4.postproc.def
    body.extend(struct.pack(">HHB", 140, 98, 7))
    # template.4.generating_process.def + template.4.forecast_time.def (11 bytes)
    body.extend(struct.pack(">BBBHBBi", 2, 255, 10, 0xFFFF, 0xFF, 1, 6))
    # template.4.horizontal.def (12 bytes): 500 hPa isobaricInhPa
    body.extend(struct.pack(">BBIBBI", 100, 0, 50000, 255, 0xFF, 0xFFFFFFFF))
    # template.4.leps.def (9 bytes: type=3, pert > 255, total=500)
    if is_leps:
        pert = 301 if pdt == 211 else 300
        body.extend(struct.pack(">BII", 3, pert, 500))
    # template.4.reforecast.def (7 bytes)
    if is_refc:
        body.extend(struct.pack(">HBBBBB", 2025, 11, 15, 12, 30, 0))
    # template.4.statistical.def (24 bytes: end=2024-06-01 12:00, nr=1, accum, len=6h)
    if is_stat:
        body.extend(struct.pack(">HBBBBBBIBBBIBI", 2024, 6, 1, 12, 0, 0, 1, 0, 1, 2, 1, 6, 0xFF, 0))

    sec4_len = 9 + len(body)
    return struct.pack(">IBHH", sec4_len, 4, 0, pdt) + bytes(body)


def test_registry_version_and_master_tables_37_38() -> None:
    import gribx

    info = gribx.registry_info()
    assert info["eccodes_version"] == "2.51.0"

    vals = np.linspace(0.1, 0.6, 6, dtype=np.float64).reshape(2, 3)
    base = gribx.encode_grib2(
        vals,
        gridType="regular_ll",
        Ni=3,
        Nj=2,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    sections = _split_grib2_sections(base)

    for tv in (37, 38):
        sec1 = bytearray(sections[1])
        sec1[9] = tv
        # Set parameter to discipline=10, category=0, number=21 -> ust (140215)
        sec4 = bytearray(sections[3])
        sec4[9] = 0
        sec4[10] = 21
        msg = _reassemble_grib2(
            [sections[0], bytes(sec1), sections[2], bytes(sec4), *sections[4:]], discipline=10
        )
        idx = gribx.GribIndex.from_bytes(msg)
        meta = idx.meta_one(0)
        assert meta["tablesVersion"] == tv
        assert meta["gridDefinitionDescription"] == "Latitude/longitude"
        assert meta["paramId"] == 140215
        assert meta["shortName"] == "ust"


def test_pdt_208_to_212_synthetic_message_decoding() -> None:
    import gribx

    vals = np.linspace(1.0, 6.0, 6, dtype=np.float64).reshape(2, 3)
    base = gribx.encode_grib2(
        vals,
        gridType="regular_ll",
        Ni=3,
        Nj=2,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    sections = _split_grib2_sections(base)

    for pdt in (208, 209, 210, 211, 212):
        sec4 = _build_pdt_208_to_212_section4(pdt)
        msg = _reassemble_grib2([sections[0], sections[1], sections[2], sec4, *sections[4:]], discipline=0)
        idx = gribx.GribIndex.from_bytes(msg)
        meta = idx.meta_one(0)

        assert meta["typeOfLevel"] == "isobaricInhPa"
        assert meta["level"] == 500.0
        assert meta["inputProcessIdentifier"] == 140
        assert meta["inputOriginatingCentre"] == 98
        assert meta["typeOfPostProcessing"] == 7
        assert (
            len(
                gribx.GribIndex.from_bytes(
                    msg,
                    filter_by_keys={
                        "inputProcessIdentifier": 140,
                        "inputOriginatingCentre": 98,
                        "typeOfPostProcessing": 7,
                    },
                )
            )
            == 1
        )

        if pdt in (208, 209, 211):
            expected_pert = 301 if pdt == 211 else 300
            assert meta["number"] == expected_pert
            assert meta["totalNumber"] == 500
            assert (
                len(
                    gribx.GribIndex.from_bytes(
                        msg,
                        filter_by_keys={"number": expected_pert, "totalNumber": 500},
                    )
                )
                == 1
            )
        else:
            assert "number" not in meta
            assert "totalNumber" not in meta

        if pdt in (208, 209):
            assert meta["YearOfModelVersion"] == 2025
            assert meta["MonthOfModelVersion"] == 11
            assert meta["DayOfModelVersion"] == 15
            assert meta["HourOfModelVersion"] == 12
            assert meta["MinuteOfModelVersion"] == 30
            assert meta["SecondOfModelVersion"] == 0
            assert meta["modelVersionDate"] == 20251115
            assert meta["modelVersionTime"] == 1230
            assert (
                len(
                    gribx.GribIndex.from_bytes(
                        msg,
                        filter_by_keys={
                            "YearOfModelVersion": 2025,
                            "modelVersionDate": 20251115,
                        },
                    )
                )
                == 1
            )

        if pdt in (210, 211, 212):
            assert meta["constituentType"] == 5
            assert meta["shortName"] == "unknown"
            assert (
                len(
                    gribx.GribIndex.from_bytes(
                        msg,
                        filter_by_keys={"constituentType": 5},
                    )
                )
                == 1
            )

        if pdt in (209, 212):
            assert meta["stepType"] == "accum"
            assert meta["startStep"] == 6
            assert meta["endStep"] == 12
            assert meta["validityDate"] == 20240601
            assert meta["validityTime"] == 1200
        else:
            assert meta["stepType"] == "instant"
            assert meta["startStep"] == 6
            assert meta["endStep"] == 6

        decoded = idx.decode_one(0, dtype="float64").reshape(2, 3)
        np.testing.assert_allclose(decoded, vals, rtol=0.0, atol=1e-2)


def test_gdt_3_140_resolution_flags_and_gdt_3_30_parity() -> None:
    import gribx

    vals = np.linspace(260.0, 290.0, 12, dtype=np.float64).reshape(3, 4)

    for uv_rel in (False, True):
        expected_flags = 0x38 if uv_rel else 0x30
        raw_laea = gribx.encode_grib2(
            vals,
            gridType="lambert_azimuthal_equal_area",
            Nx=4,
            Ny=3,
            latitudeOfFirstGridPointInDegrees=45.0,
            longitudeOfFirstGridPointInDegrees=5.0,
            standardParallelInDegrees=52.0,
            centralLongitudeInDegrees=10.0,
            DxInMetres=25000.0,
            DyInMetres=25000.0,
            uvRelativeToGrid=uv_rel,
            shortName="t",
            dataDate=20240601,
            dataTime=0,
        )
        raw_lcc = gribx.encode_grib2(
            vals,
            gridType="lambert",
            Nx=4,
            Ny=3,
            latitudeOfFirstGridPointInDegrees=45.0,
            longitudeOfFirstGridPointInDegrees=5.0,
            LaDInDegrees=52.0,
            LoVInDegrees=10.0,
            Latin1InDegrees=52.0,
            Latin2InDegrees=52.0,
            DxInMetres=25000.0,
            DyInMetres=25000.0,
            uvRelativeToGrid=uv_rel,
            shortName="t",
            dataDate=20240601,
            dataTime=0,
        )

        idx_laea = gribx.GribIndex.from_bytes(raw_laea)
        idx_lcc = gribx.GribIndex.from_bytes(raw_lcc)
        m_laea = idx_laea.meta_one(0)
        m_lcc = idx_lcc.meta_one(0)

        assert m_laea["gridType"] == "lambert_azimuthal_equal_area"
        assert m_laea["resolutionAndComponentFlags"] == expected_flags
        assert m_laea["iDirectionIncrementGiven"] == 1
        assert m_laea["jDirectionIncrementGiven"] == 1
        assert m_laea["uvRelativeToGrid"] == int(uv_rel)
        assert m_laea["uvRelativeToGrid"] == m_lcc["uvRelativeToGrid"]

        assert (
            len(
                gribx.GribIndex.from_bytes(
                    raw_laea,
                    filter_by_keys={
                        "resolutionAndComponentFlags": expected_flags,
                        "iDirectionIncrementGiven": 1,
                        "jDirectionIncrementGiven": 1,
                        "uvRelativeToGrid": int(uv_rel),
                    },
                )
            )
            == 1
        )
        assert (
            len(
                gribx.GribIndex.from_bytes(
                    raw_lcc,
                    filter_by_keys={"uvRelativeToGrid": int(uv_rel)},
                )
            )
            == 1
        )
        fi = idx_laea.build_field_index(
            [
                "resolutionAndComponentFlags",
                "iDirectionIncrementGiven",
                "jDirectionIncrementGiven",
                "uvRelativeToGrid",
            ]
        )
        assert fi == [((expected_flags, 1, 1, int(uv_rel)), [0])]


def test_pdt_208_and_211_template_cloning_preserves_offsets() -> None:
    import gribx

    vals = np.linspace(1.0, 6.0, 6, dtype=np.float64).reshape(2, 3)
    base = gribx.encode_grib2(
        vals,
        gridType="regular_ll",
        Ni=3,
        Nj=2,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        shortName="t",
        dataDate=20240601,
        dataTime=0,
    )
    sections = _split_grib2_sections(base)

    for pdt in (208, 211):
        sec4 = _build_pdt_208_to_212_section4(pdt)
        tpl = _reassemble_grib2([sections[0], sections[1], sections[2], sec4, *sections[4:]], discipline=0)
        cloned = gribx.encode_grib2(
            vals + 2.0,
            template=tpl,
            startStep=12,
            generatingProcessIdentifier=77,
        )
        meta = gribx.GribIndex.from_bytes(cloned).meta_one(0)
        cloned_sec4 = _split_grib2_sections(cloned)[3]
        assert struct.unpack(">H", cloned_sec4[7:9])[0] == pdt
        assert meta["startStep"] == 12
        assert meta["generatingProcessIdentifier"] == 77
        assert meta["inputProcessIdentifier"] == 140
        assert meta["inputOriginatingCentre"] == 98
        assert meta["typeOfPostProcessing"] == 7
        assert meta["typeOfLevel"] == "isobaricInhPa"
        assert meta["level"] == 500.0
        assert meta["number"] == (301 if pdt == 211 else 300)
        assert meta["totalNumber"] == 500
