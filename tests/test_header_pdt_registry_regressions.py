"""Regression and ecCodes oracle parity tests for header scanning, PDTs, local sections, validation, and registry."""

from __future__ import annotations

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

import gribx

sys.dont_write_bytecode = True


def _split_grib2_sections(raw: bytes) -> dict[int, bytes]:
    pos = 16
    spans: dict[int, bytes] = {}
    while pos < len(raw) - 4:
        slen = int.from_bytes(raw[pos : pos + 4], "big")
        spans[raw[pos + 4]] = raw[pos : pos + slen]
        pos += slen
    return spans


def test_grib1_gribex_underflow_no_panic() -> None:
    """Malformed GRIB1 GRIBEX >16 MiB header with small Section 4 length must not panic."""
    for msg_start in (0, 4, 8):
        for sec4_len in (0, 1, 5, 119):
            buf = bytearray(msg_start + 8 + 28 + 4)
            if msg_start >= 4:
                buf[0:4] = b"7777"
            buf[msg_start : msg_start + 8] = b"GRIB\x80\x00\x00\x01"
            buf[msg_start + 8 : msg_start + 11] = (28).to_bytes(3, "big")
            s4_off = msg_start + 8 + 28
            buf[s4_off : s4_off + 3] = sec4_len.to_bytes(3, "big")
            idx = gribx.GribIndex.from_bytes(bytes(buf))
            assert len(idx) == 0


def test_probe_file_metadata_multimember_zip_and_tar(tmp_path: Path) -> None:
    """probe_file_metadata must handle multi-member .zip and .tar archives without panicking."""
    eccodes = pytest.importorskip("eccodes")

    g = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g, "shortName", "t")
        msg_a = bytes(eccodes.codes_get_message(g))
        eccodes.codes_set(g, "level", 850)
        msg_b = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)

    zpath = tmp_path / "two_members.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.grib2", msg_a)
        zf.writestr("b.grib2", msg_b)

    tpath = tmp_path / "two_members.tar"
    with tarfile.open(tpath, "w") as tf:
        for name, payload in (("a.grib2", msg_a), ("b.grib2", msg_b)):
            ti = tarfile.TarInfo(name=name)
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))

    for arch in (zpath, tpath):
        probed = gribx.probe_file_metadata(str(arch))
        indexed = gribx.GribIndex.open(str(arch)).metadata()
        assert len(probed) == 2
        assert len(indexed) == 2
        assert [m["level"] for m in probed] == [m["level"] for m in indexed]
        assert [m["shortName"] for m in probed] == [m["shortName"] for m in indexed]


def test_filter_by_keys_all_projection_and_unstructured_post_keys() -> None:
    """Filtering on projection/unstructured/list post keys must not silently bypass mismatches."""
    eccodes = pytest.importorskip("eccodes")

    g = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g, "gridDefinitionTemplateNumber", 101)
        eccodes.codes_set(g, "numberOfGridUsed", 12)
        eccodes.codes_set(g, "numberOfGridInReference", 1)
        raw101 = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)

    assert len(gribx.GribIndex.from_bytes(raw101, filter_by_keys={"numberOfGridUsed": 12})) == 1
    assert len(gribx.GribIndex.from_bytes(raw101, filter_by_keys={"numberOfGridUsed": 99999})) == 0
    assert len(gribx.GribIndex.from_bytes(raw101, filter_by_keys={"numberOfGridInReference": 1})) == 1
    assert len(gribx.GribIndex.from_bytes(raw101, filter_by_keys={"numberOfGridInReference": 9})) == 0

    g2 = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        raw_ll = bytes(eccodes.codes_get_message(g2))
    finally:
        eccodes.codes_release(g2)

    mismatches = [
        ("standardParallelInDegrees", 45.0),
        ("centralLongitudeInDegrees", 10.0),
        ("uuidOfHGrid", "00000000-0000-0000-0000-000000000000"),
        ("Xo", 12345),
        ("Yo", 12345),
        ("stretchingFactor", 2.5),
        ("latitudeOfStretchingPoleInDegrees", 45.0),
        ("longitudeOfStretchingPoleInDegrees", 45.0),
        ("LapInDegrees", 0.0),
        ("LopInDegrees", 0.0),
        ("XpInGridLengths", 100.0),
        ("YpInGridLengths", 100.0),
        ("NrInRadiusOfEarth", 6.6),
        ("scaleFactorAtReferencePoint", 0.9996),
        ("XRInMetres", 500_000.0),
        ("YRInMetres", 0.0),
        ("pl", 4),
        ("pv", 4),
    ]
    for key, val in mismatches:
        assert len(gribx.GribIndex.from_bytes(raw_ll, filter_by_keys={key: val})) == 0, key


def test_grib2_concept_missing_sentinels_aerosol_gdt101_and_satellite_parity() -> None:
    """Missing FieldVal sentinels, aerosol constituentType alias, GDT 101, and satellite PDTs match ecCodes."""
    eccodes = pytest.importorskip("eccodes")

    def oracle(raw: bytes) -> tuple[tuple[str, int, str, str, str], tuple[str, int, str, str, str]]:
        g = eccodes.codes_new_from_message(raw)
        try:
            ec = (
                eccodes.codes_get_string(g, "shortName"),
                int(eccodes.codes_get_long(g, "paramId")),
                eccodes.codes_get_string(g, "name"),
                eccodes.codes_get_string(g, "units"),
                eccodes.codes_get_string(g, "cfVarName"),
            )
        finally:
            eccodes.codes_release(g)
        m = gribx.GribIndex.from_bytes(raw).metadata()[0]
        gx = (m["shortName"], int(m["paramId"]), m["name"], m["units"], m["cfVarName"])
        return ec, gx

    # 1. CAMS PM2.5 (PDT 44, missing 2nd size)
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g, "centre", 98)
        eccodes.codes_set(g, "tablesVersion", 34)
        eccodes.codes_set(g, "productDefinitionTemplateNumber", 44)
        eccodes.codes_set(g, "discipline", 0)
        eccodes.codes_set(g, "parameterCategory", 20)
        eccodes.codes_set(g, "parameterNumber", 0)
        eccodes.codes_set(g, "aerosolType", 62026)
        eccodes.codes_set(g, "typeOfSizeInterval", 5)
        eccodes.codes_set(g, "scaleFactorOfFirstSize", 7)
        eccodes.codes_set(g, "scaledValueOfFirstSize", 25)
        eccodes.codes_set_missing(g, "scaleFactorOfSecondSize")
        eccodes.codes_set_missing(g, "scaledValueOfSecondSize")
        raw_pm25 = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    ec, gx = oracle(raw_pm25)
    assert gx == ec and gx[0] == "pm2p5"

    # 2. CAMS AOD 550nm (PDT 48, missing 2nd wavelength)
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g, "centre", 98)
        eccodes.codes_set(g, "tablesVersion", 34)
        eccodes.codes_set(g, "productDefinitionTemplateNumber", 48)
        eccodes.codes_set(g, "discipline", 0)
        eccodes.codes_set(g, "parameterCategory", 20)
        eccodes.codes_set(g, "parameterNumber", 102)
        eccodes.codes_set(g, "aerosolType", 62012)
        eccodes.codes_set(g, "typeOfWavelengthInterval", 11)
        eccodes.codes_set(g, "scaleFactorOfFirstWavelength", 9)
        eccodes.codes_set(g, "scaledValueOfFirstWavelength", 550)
        eccodes.codes_set_missing(g, "scaleFactorOfSecondWavelength")
        eccodes.codes_set_missing(g, "scaledValueOfSecondWavelength")
        eccodes.codes_set(g, "typeOfFirstFixedSurface", 1)
        eccodes.codes_set(g, "typeOfSecondFixedSurface", 8)
        raw_aod = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    ec, gx = oracle(raw_aod)
    assert gx == ec and gx[0] == "soaod550"

    # 3. Aerosol constituentType alias (PDT 44, vions)
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g, "centre", 98)
        eccodes.codes_set(g, "tablesVersion", 34)
        eccodes.codes_set(g, "productDefinitionTemplateNumber", 44)
        eccodes.codes_set(g, "discipline", 0)
        eccodes.codes_set(g, "parameterCategory", 20)
        eccodes.codes_set(g, "parameterNumber", 81)
        eccodes.codes_set(g, "aerosolType", 0)
        eccodes.codes_set(g, "typeOfFirstFixedSurface", 1)
        eccodes.codes_set(g, "typeOfSecondFixedSurface", 8)
        raw_vions = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    ec, gx = oracle(raw_vions)
    assert gx == ec and gx[0] == "vions"

    # Tier-2 pushdown must agree for shortName and constituentType
    assert len(gribx.GribIndex.from_bytes(raw_vions, filter_by_keys={"shortName": "vions"})) == 1
    assert len(gribx.GribIndex.from_bytes(raw_vions, filter_by_keys={"constituentType": 0})) == 1

    # 4. GDT 3.101 numberOfGridInReference -> tlat (250003)
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g, "centre", 98)
        eccodes.codes_set(g, "tablesVersion", 34)
        eccodes.codes_set(g, "gridDefinitionTemplateNumber", 101)
        eccodes.codes_set(g, "numberOfGridUsed", 12)
        eccodes.codes_set(g, "numberOfGridInReference", 1)
        eccodes.codes_set(g, "discipline", 0)
        eccodes.codes_set(g, "parameterCategory", 191)
        eccodes.codes_set(g, "parameterNumber", 1)
        raw_101 = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    ec, gx = oracle(raw_101)
    assert gx == ec and gx[0] == "tlat"
    assert len(gribx.GribIndex.from_bytes(raw_101, filter_by_keys={"shortName": "tlat"})) == 1

    # 5. Simulated Satellite PDT 4.32 (centre=80)
    g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g, "centre", 80)
        eccodes.codes_set(g, "tablesVersion", 34)
        eccodes.codes_set(g, "productDefinitionTemplateNumber", 32)
        eccodes.codes_set(g, "NB", 1)
        eccodes.codes_set(g, "satelliteSeries", 331)
        eccodes.codes_set(g, "satelliteNumber", 52)
        eccodes.codes_set(g, "instrumentType", 205)
        eccodes.codes_set(g, "discipline", 3)
        eccodes.codes_set(g, "parameterCategory", 1)
        eccodes.codes_set(g, "parameterNumber", 14)
        raw_sat = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    ec, gx = oracle(raw_sat)
    assert gx == ec and gx[0] == "synme5_bt_cl"
    assert len(gribx.GribIndex.from_bytes(raw_sat, filter_by_keys={"shortName": "synme5_bt_cl"})) == 1


def test_extended_pdts_oracle_parity() -> None:
    """PDTs 34, 49, 92..99, 104, 108..116, 40033, 40034 match ecCodes metadata."""
    eccodes = pytest.importorskip("eccodes")

    pdts = [
        34,
        49,
        92,
        93,
        94,
        95,
        96,
        97,
        98,
        99,
        104,
        108,
        109,
        110,
        111,
        112,
        113,
        114,
        115,
        116,
        40033,
        40034,
    ]
    for pdt in pdts:
        g = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        try:
            eccodes.codes_set(g, "tablesVersion", 34)
            eccodes.codes_set(g, "productDefinitionTemplateNumber", pdt)
            for k, v in [
                ("typeOfFirstFixedSurface", 100),
                ("scaleFactorOfFirstFixedSurface", 0),
                ("scaledValueOfFirstFixedSurface", 50000),
                ("perturbationNumber", 4),
                ("numberOfForecastsInEnsemble", 20),
                ("forecastTime", 3),
                ("lengthOfTimeRange", 6),
                ("typeOfStatisticalProcessing", 1),
            ]:
                try:
                    eccodes.codes_set(g, k, v)
                except Exception:
                    pass
            raw = bytes(eccodes.codes_get_message(g))
        finally:
            eccodes.codes_release(g)

        g2 = eccodes.codes_new_from_message(raw)
        try:
            ec_step_type = eccodes.codes_get_string(g2, "stepType")
            ec_tol = (
                eccodes.codes_get_string(g2, "typeOfLevel")
                if eccodes.codes_is_defined(g2, "typeOfLevel")
                else None
            )
            ec_lvl = (
                float(eccodes.codes_get(g2, "level"))
                if eccodes.codes_is_defined(g2, "level")
                else None
            )
            ec_num = (
                int(eccodes.codes_get_long(g2, "number"))
                if eccodes.codes_is_defined(g2, "number")
                else None
            )
            ec_tot = (
                int(eccodes.codes_get_long(g2, "totalNumber"))
                if eccodes.codes_is_defined(g2, "totalNumber")
                else None
            )
            ec_start = (
                eccodes.codes_get_string(g2, "startStep")
                if eccodes.codes_is_defined(g2, "startStep")
                else None
            )
            ec_end = (
                eccodes.codes_get_string(g2, "endStep")
                if eccodes.codes_is_defined(g2, "endStep")
                else None
            )
            ec_vdate = (
                int(eccodes.codes_get_long(g2, "validityDate"))
                if eccodes.codes_is_defined(g2, "validityDate")
                else None
            )
            ec_vtime = (
                int(eccodes.codes_get_long(g2, "validityTime"))
                if eccodes.codes_is_defined(g2, "validityTime")
                else None
            )
        finally:
            eccodes.codes_release(g2)

        gx = gribx.GribIndex.from_bytes(raw).metadata()[0]
        assert gx["stepType"] == ec_step_type, f"PDT {pdt} stepType"
        if ec_tol is not None:
            assert gx["typeOfLevel"] == ec_tol, f"PDT {pdt} typeOfLevel"
        if ec_lvl is not None:
            assert gx["level"] == ec_lvl, f"PDT {pdt} level"
        assert gx.get("number") == ec_num, f"PDT {pdt} number"
        assert gx.get("totalNumber") == ec_tot, f"PDT {pdt} totalNumber"
        if ec_start is not None:
            assert str(gx["startStep"]) == ec_start, f"PDT {pdt} startStep"
        if ec_end is not None:
            assert str(gx["endStep"]) == ec_end, f"PDT {pdt} endStep"
        if ec_vdate is not None:
            assert gx["validityDate"] == ec_vdate, f"PDT {pdt} validityDate"
        if ec_vtime is not None:
            assert gx["validityTime"] == ec_vtime, f"PDT {pdt} validityTime"


def test_grib2_nr2_statistical_step_type_and_end_step_parity() -> None:
    """numberOfTimeRange == 2 must match ecCodes on stepType and MTG2 endStep."""
    eccodes = pytest.importorskip("eccodes")
    ec_ver = tuple(int(p) for p in eccodes.__version__.split(".")[:2])

    for tv in (20, 34):
        for procs in ([0, 1], [1, 0], [0, 0]):
            for ttis in ([2, 2], [1, 2], [2, 1], [1, 1]):
                if (tv == 20 or ec_ver < (2, 50)) and ttis == [1, 1]:
                    continue  # ecCodes < 2.50 or pre-MTG2 requires typeOfTimeIncrement == 2
                for lens in ([6, 12], [12, 6]):
                    g = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
                    try:
                        eccodes.codes_set(g, "tablesVersion", tv)
                        eccodes.codes_set(g, "productDefinitionTemplateNumber", 8)
                        eccodes.codes_set(g, "forecastTime", 3)
                        eccodes.codes_set(g, "numberOfTimeRange", 2)
                        eccodes.codes_set_array(g, "typeOfStatisticalProcessing", procs)
                        eccodes.codes_set_array(g, "typeOfTimeIncrement", ttis)
                        eccodes.codes_set_array(g, "lengthOfTimeRange", lens)
                        raw = bytes(eccodes.codes_get_message(g))
                    finally:
                        eccodes.codes_release(g)

                    g2 = eccodes.codes_new_from_message(raw)
                    try:
                        ec = (
                            eccodes.codes_get_string(g2, "stepType"),
                            eccodes.codes_get_string(g2, "startStep"),
                            eccodes.codes_get_string(g2, "endStep"),
                        )
                    finally:
                        eccodes.codes_release(g2)

                    m = gribx.GribIndex.from_bytes(raw).metadata()[0]
                    if tv == 20 or ec_ver >= (2, 50):
                        assert (m["stepType"], str(m["startStep"]), str(m["endStep"])) == ec, (
                            f"tv={tv} procs={procs} ttis={ttis} lens={lens}"
                        )
                    else:
                        exp_st = "avg" if procs[1] == 0 else "accum"
                        assert (
                            m["stepType"],
                            str(m["startStep"]),
                            str(m["endStep"]),
                        ) == (exp_st, ec[1], str(3 + max(lens))), (
                            f"tv={tv} procs={procs} ttis={ttis} lens={lens}"
                        )

    # Explicit MTG2 tablesVersion=34 with ttis=[1, 1] matches ecCodes 2.50+ spec
    g_11 = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g_11, "tablesVersion", 34)
        eccodes.codes_set(g_11, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(g_11, "forecastTime", 3)
        eccodes.codes_set(g_11, "numberOfTimeRange", 2)
        eccodes.codes_set_array(g_11, "typeOfStatisticalProcessing", [0, 1])
        eccodes.codes_set_array(g_11, "typeOfTimeIncrement", [1, 1])
        eccodes.codes_set_array(g_11, "lengthOfTimeRange", [6, 18])
        raw_11 = bytes(eccodes.codes_get_message(g_11))
    finally:
        eccodes.codes_release(g_11)
    m_11 = gribx.GribIndex.from_bytes(raw_11).metadata()[0]
    assert (m_11["stepType"], m_11["startStep"], m_11["endStep"]) == ("accum", 3, 21)


def test_local_sec2_sign_magnitude_grib1_ldn30_and_uerra_expver() -> None:
    """FMULTM/FMULTE sign-magnitude, GRIB1 ldn=30 offsets, and UERRA Tier-1 expver."""
    eccodes = pytest.importorskip("eccodes")

    # 1. Meteo-France FMULTM/FMULTE
    g = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g, "centre", 85)
        eccodes.codes_set(g, "setLocalDefinition", 1)
        eccodes.codes_set(g, "grib2LocalSectionNumber", 1)
        eccodes.codes_set(g, "FMULTM", -42)
        eccodes.codes_set(g, "FMULTE", -3)
        raw85 = bytes(eccodes.codes_get_message(g))
    finally:
        eccodes.codes_release(g)
    f85 = gribx.open_fieldlist(raw85)[0]
    assert f85.get("FMULTM") == -42
    assert f85.get("FMULTE") == -3

    # 2. GRIB1 ECMWF ldn=30
    g1 = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib1")
    try:
        eccodes.codes_set(g1, "centre", 98)
        eccodes.codes_set(g1, "setLocalDefinition", 1)
        eccodes.codes_set(g1, "localDefinitionNumber", 30)
        expected = {
            "oceanAtmosphereCoupling": 1,
            "legBaseDate": 20200101,
            "legBaseTime": 1200,
            "legNumber": 2,
            "referenceDate": 20200101,
            "climateDateFrom": 19900101,
            "climateDateTo": 20101231,
        }
        for k, v in expected.items():
            eccodes.codes_set(g1, k, v)
        raw30 = bytes(eccodes.codes_get_message(g1))
    finally:
        eccodes.codes_release(g1)
    f30 = gribx.open_fieldlist(raw30)[0]
    for k, v in expected.items():
        assert f30.get(k) == v, k

    # 3. UERRA prefix expver must not be clobbered by trailing null ECMWF expver bytes
    g_u = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g_u, "centre", 98)
        eccodes.codes_set(g_u, "productionStatusOfProcessedData", 8)
        eccodes.codes_set(g_u, "setLocalDefinition", 1)
        eccodes.codes_set(g_u, "grib2LocalSectionNumber", 1)
        eccodes.codes_set(g_u, "experimentVersionNumber", "uera")
        raw_u = bytearray(eccodes.codes_get_message(g_u))
    finally:
        eccodes.codes_release(g_u)
    spans = _split_grib2_sections(bytes(raw_u))
    if 2 in spans and len(spans[2]) >= 23:
        # Locate Section 2 and zero trailing ECMWF expver while keeping UERRA prefix expver
        s2_off = 16 + len(spans[1])
        raw_u[s2_off + 7 : s2_off + 11] = b"uera"
        raw_u[s2_off + 19 : s2_off + 23] = b"\x00\x00\x00\x00"
        idx = gribx.GribIndex.from_bytes(
            bytes(raw_u), filter_by_keys={"experimentVersionNumber": "uera"}
        )
        assert len(idx) == 1


def test_validator_reg_92_1_3_and_padded_grib1() -> None:
    """Validator & scanner reject Sec7->Sec5->Sec7 / Sec7->Sec6->Sec7 and accept padded GRIB1."""
    eccodes = pytest.importorskip("eccodes")

    g2 = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        raw_g2 = bytes(eccodes.codes_get_message(g2))
    finally:
        eccodes.codes_release(g2)
    spans = _split_grib2_sections(raw_g2)

    for mid in (5, 6):
        bad_g2 = bytearray(raw_g2[:-4] + spans[mid] + spans[7] + b"7777")
        bad_g2[8:16] = len(bad_g2).to_bytes(8, "big")
        rep = gribx.validate_grib_bytes(bytes(bad_g2))
        assert rep["valid"] is False
        assert any(i["code"] == "INVALID_SECTION_SEQUENCE" for i in rep["issues"])
        assert len(gribx.GribIndex.from_bytes(bytes(bad_g2))) == 0

    g1 = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib1")
    try:
        raw_g1 = bytearray(eccodes.codes_get_message(g1))
    finally:
        eccodes.codes_release(g1)
    old_len = int.from_bytes(raw_g1[4:7], "big")
    padded = bytearray(raw_g1[:-4] + b"\x00\x00\x00\x00" + b"7777")
    padded[4:7] = (old_len + 4).to_bytes(3, "big")
    rep_p = gribx.validate_grib_bytes(bytes(padded))
    assert rep_p["valid"] is True
    assert len(gribx.GribIndex.from_bytes(bytes(padded))) == 1


def test_grib1_mixed_centre_cache_and_grib1_unmatched_param_parity(tmp_path: Path) -> None:
    """GRIB1 centre-aware GDS cache and unmatched parameter resolution match ecCodes."""
    eccodes = pytest.importorskip("eccodes")

    for c, t, p in ((98, 172, 48), (98, 128, 61), (7, 2, 58)):
        g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
        try:
            eccodes.codes_set(g, "centre", c)
            eccodes.codes_set(g, "table2Version", t)
            eccodes.codes_set(g, "indicatorOfParameter", p)
            raw = bytes(eccodes.codes_get_message(g))
        finally:
            eccodes.codes_release(g)

        g2 = eccodes.codes_new_from_message(raw)
        try:
            ec = tuple(
                eccodes.codes_get_string(g2, k)
                for k in ("paramId", "shortName", "name", "units", "cfVarName")
            )
        finally:
            eccodes.codes_release(g2)

        m = gribx.GribIndex.from_bytes(raw).metadata()[0]
        gx = (str(m["paramId"]), m["shortName"], m["name"], m["units"], m["cfVarName"])
        assert gx == ec

    # Negative sub-hourly stepRange filtering and mixed-centre GRIB1 GDS isolation
    g_neg = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g_neg, "productDefinitionTemplateNumber", 8)
        eccodes.codes_set(g_neg, "indicatorOfUnitOfTimeRange", 0)
        eccodes.codes_set(g_neg, "forecastTime", -60)
        eccodes.codes_set(g_neg, "indicatorOfUnitForTimeRange", 0)
        eccodes.codes_set(g_neg, "lengthOfTimeRange", 30)
        raw_neg = bytes(eccodes.codes_get_message(g_neg))
    finally:
        eccodes.codes_release(g_neg)
    m_neg = gribx.GribIndex.from_bytes(raw_neg).metadata()[0]
    assert m_neg["stepRange"] == "-60m--30m"
    assert len(gribx.GribIndex.from_bytes(raw_neg, filter_by_keys={"step": -0.5})) == 1
    assert len(gribx.GribIndex.from_bytes(raw_neg, filter_by_keys={"step": 0.5})) == 0

    # Mixed-centre GRIB1 with identical GDS (DRT 192: centre=98 vs centre=78)
    g1_98 = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        eccodes.codes_set(g1_98, "centre", 98)
        raw_192_98 = bytearray(eccodes.codes_get_message(g1_98))
    finally:
        eccodes.codes_release(g1_98)
    sec1_len = int.from_bytes(raw_192_98[8:11], "big")
    gds_off = 8 + sec1_len
    raw_192_98[gds_off + 5] = 192
    raw_192_78 = bytearray(raw_192_98)
    raw_192_78[8 + 4] = 78
    metas_mixed = gribx.GribIndex.from_bytes(bytes(raw_192_98 + raw_192_78)).metadata()
    assert len(metas_mixed) == 2
    assert metas_mixed[0]["gridType"] != metas_mixed[1]["gridType"]

    # Deterministic centre="lfpw" -> 84 when mutating/filtering
    g_lfpw = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        raw_lfpw_src = bytes(eccodes.codes_get_message(g_lfpw))
    finally:
        eccodes.codes_release(g_lfpw)
    src_lfpw = tmp_path / "lfpw_src.grib2"
    dst_lfpw = tmp_path / "lfpw_dst.grib2"
    src_lfpw.write_bytes(raw_lfpw_src)
    gribx.filter_grib(src_lfpw, set_keys={"centre": "lfpw"}, output=dst_lfpw)
    mutated = dst_lfpw.read_bytes()
    assert gribx.GribIndex.from_bytes(mutated).metadata()[0]["centre"] == "lfpw"
    g_chk = eccodes.codes_new_from_message(mutated)
    try:
        assert int(eccodes.codes_get_long(g_chk, "centre")) == 84
    finally:
        eccodes.codes_release(g_chk)


def test_g2_isobaric_fractional_hpa_roundtrip_filter_and_xarray(tmp_path: Path) -> None:
    """Issue #221: sub-100-Pa stays Pa, >=100-Pa fractional hPa preserves decimals without collision."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("xarray")

    kw: dict[str, object] = {
        "gridType": "regular_ll",
        "Ni": 2,
        "Nj": 2,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 10.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
        "dataDate": 20240601,
        "dataTime": 0,
    }
    m_200 = gribx.encode_grib2(
        np.ones((2, 2), np.float32),
        typeOfFirstFixedSurface=100,
        scaleFactorOfFirstFixedSurface=0,
        scaledValueOfFirstFixedSurface=200,
        **kw,
    )
    m_250 = gribx.encode_grib2(
        np.full((2, 2), 2.0, np.float32),
        typeOfFirstFixedSurface=100,
        scaleFactorOfFirstFixedSurface=0,
        scaledValueOfFirstFixedSurface=250,
        **kw,
    )
    m_50 = gribx.encode_grib2(
        np.full((2, 2), 3.0, np.float32),
        typeOfFirstFixedSurface=100,
        scaleFactorOfFirstFixedSurface=0,
        scaledValueOfFirstFixedSurface=50,
        **kw,
    )

    metas = gribx.GribIndex.from_bytes(m_200 + m_250).metadata()
    assert [m["level"] for m in metas] == [2.0, 2.5]
    assert [m["typeOfLevel"] for m in metas] == ["isobaricInhPa", "isobaricInhPa"]

    m50_meta = gribx.GribIndex.from_bytes(m_50).meta_one(0)
    assert m50_meta["level"] == 50.0
    assert m50_meta["typeOfLevel"] == "isobaricInPa"

    idx_250 = gribx.GribIndex.from_bytes(m_200 + m_250, filter_by_keys={"level": 2.5})
    assert len(idx_250) == 1
    assert idx_250.meta_one(0)["level"] == 2.5
    np.testing.assert_allclose(idx_250.decode_one(0), 2.0)

    grib_path = tmp_path / "fractional_hpa.grib2"
    grib_path.write_bytes(m_200 + m_250)
    ds = gribx.open_dataset(grib_path).load()
    assert "isobaricInhPa" in ds.coords
    # isobaricInhPa uses stored_direction="decreasing" (high pressure to low pressure).
    np.testing.assert_allclose(ds["isobaricInhPa"].values, [2.5, 2.0])
    var_name = next(iter(ds.data_vars))
    np.testing.assert_allclose(ds[var_name].sel(isobaricInhPa=2.0).values, 1.0)
    np.testing.assert_allclose(ds[var_name].sel(isobaricInhPa=2.5).values, 2.0)

    m_rt = gribx.encode_grib2(
        np.full((2, 2), 4.0, np.float32),
        typeOfLevel="isobaricInhPa",
        level=2.5,
        **kw,
    )
    rt_meta = gribx.GribIndex.from_bytes(m_rt).meta_one(0)
    assert rt_meta["typeOfLevel"] == "isobaricInhPa"
    assert rt_meta["level"] == 2.5


def test_pdt_cluster_satellite_refperiod_tile_and_grib1_pv_eccodes_parity() -> None:
    """Verify ecCodes 2.51.0 parity for cluster, satellite, refperiod, tile, and GRIB1 PV."""
    eccodes = pytest.importorskip("eccodes")
    np = pytest.importorskip("numpy")

    # 1. Cluster PDTs 4.3, 4.4, 4.13, 4.14
    for pdt in (3, 4, 13, 14):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "numberOfForecastsInEnsemble", 50)
            eccodes.codes_set(gid, "clusterIdentifier", 3)
            if pdt in (3, 13):
                eccodes.codes_set(gid, "NH", 1)
                eccodes.codes_set(gid, "NL", 2)
            else:
                eccodes.codes_set(gid, "numberOfClusterHighResolution", 1)
                eccodes.codes_set(gid, "numberOfClusterLowResolution", 2)
            eccodes.codes_set(gid, "totalNumberOfClusters", 5)
            eccodes.codes_set(gid, "scaleFactorOfStandardDeviation", 2)
            eccodes.codes_set(gid, "scaledValueOfStandardDeviation", 1234)
            eccodes.codes_set(gid, "scaleFactorOfDistanceFromEnsembleMean", 3)
            eccodes.codes_set(gid, "scaledValueOfDistanceFromEnsembleMean", 5678)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_tot = int(eccodes.codes_get_long(gid, "totalNumber"))
            ec_num = int(eccodes.codes_get_long(gid, "number"))
            ec_nens = int(eccodes.codes_get_long(gid, "numberOfForecastsInEnsemble"))
        finally:
            eccodes.codes_release(gid)

        m = gribx.GribIndex.from_bytes(raw).meta_one(0)
        assert m["totalNumber"] == ec_tot == 5
        assert m["totalNumberOfClusters"] == 5
        assert m["number"] == ec_num == 3
        assert m["numberOfForecastsInEnsemble"] == ec_nens == 50
        assert m["scaleFactorOfStandardDeviation"] == 2
        assert m["scaledValueOfStandardDeviation"] == 1234
        assert m["scaleFactorOfDistanceFromEnsembleMean"] == 3
        assert m["scaledValueOfDistanceFromEnsembleMean"] == 5678
        assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys={"numberOfForecastsInEnsemble": 50})) == 1

    # 2. Satellite PDTs 4.31 and 4.35
    for pdt in (31, 35):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            if pdt == 35:
                eccodes.codes_set(gid, "qualityValueAssociatedWithParameter", 2)
            eccodes.codes_set(gid, "NB", 1)
            eccodes.codes_set(gid, "scaleFactorOfCentralWaveNumber", 200)
            eccodes.codes_set(gid, "scaledValueOfCentralWaveNumber", 92593)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_sf = int(eccodes.codes_get_long(gid, "scaleFactorOfCentralWaveNumber"))
        finally:
            eccodes.codes_release(gid)

        m = gribx.GribIndex.from_bytes(raw).meta_one(0)
        assert m["scaleFactorOfCentralWaveNumber"] == ec_sf == 200
        if pdt == 35:
            assert m["qualityValueAssociatedWithParameter"] == 2

    # 3. Reference-period PDTs 4.105, 4.106, 4.107, 4.112
    for pdt in (105, 106, 107, 112):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
        try:
            eccodes.codes_set(gid, "tablesVersion", 34)
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "discipline", 0)
            eccodes.codes_set(gid, "parameterCategory", 0)
            eccodes.codes_set(gid, "parameterNumber", 0)
            eccodes.codes_set(gid, "typeOfStatisticalProcessing", 0)
            eccodes.codes_set(gid, "typeOfReferenceDataset", 1)
            eccodes.codes_set(gid, "typeOfRelationToReferenceDataset", 0)
            eccodes.codes_set(gid, "yearOfStartOfReferencePeriod", 1991)
            eccodes.codes_set(gid, "monthOfStartOfReferencePeriod", 1)
            eccodes.codes_set(gid, "dayOfStartOfReferencePeriod", 1)
            eccodes.codes_set(gid, "sampleSizeOfReferencePeriod", 30)
            eccodes.codes_set(gid, "typeOfStatisticalProcessingForTimeRangeForReferencePeriod", 0)
            eccodes.codes_set(gid, "indicatorOfUnitForTimeRangeForReferencePeriod", 4)
            eccodes.codes_set(gid, "lengthOfTimeRangeForReferencePeriod", 30)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_sn = eccodes.codes_get_string(gid, "shortName")
            ec_name = eccodes.codes_get_string(gid, "name")
            ec_pid = int(eccodes.codes_get_long(gid, "paramId"))
        finally:
            eccodes.codes_release(gid)

        m = gribx.GribIndex.from_bytes(raw).meta_one(0)
        assert m["typeOfReferenceDataset"] == 1
        assert m["typeOfRelationToReferenceDataset"] == 0
        assert m["numberOfAdditionalParametersForReferencePeriod"] == 0
        assert m["startDateOfReferencePeriod"] == 19910101
        assert m["sampleSizeOfReferencePeriod"] == 30
        raw_api = eccodes.codes_get_api_version()
        c_ver = (
            (raw_api // 10000, (raw_api // 100) % 100, raw_api % 100)
            if isinstance(raw_api, int)
            else tuple(int(p) for p in str(raw_api).strip().split(".")[:3])
        )
        if c_ver >= (2, 51, 0):
            assert m["shortName"] == ec_sn == "ta"
            assert m["name"] == ec_name
            assert m["paramId"] == ec_pid
        else:
            assert m["shortName"] == "ta"
            assert ec_sn in ("ta", "t_a")

    # 4. Generalised tile PDTs 4.113..4.116
    for pdt in (113, 114, 115, 116):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "tileClassification", 1)
            eccodes.codes_set(gid, "typeOfTile", 10)
            eccodes.codes_set(gid, "numberOfUsedTileAttributesForTileAttributeCombination", 2)
            eccodes.codes_set_array(gid, "attributeOfTile", [2, 4])
            eccodes.codes_set(gid, "uuidOfDataGroup", "0123456789abcdef0123456789abcdef")
            raw = bytes(eccodes.codes_get_message(gid))
            ec_combo = eccodes.codes_get_string(gid, "combinationOfAttributesOfTile")
            ec_uuid = eccodes.codes_get_string(gid, "uuidOfDataGroup")
        finally:
            eccodes.codes_release(gid)

        m = gribx.GribIndex.from_bytes(raw).meta_one(0)
        assert m["attributeOfTile"] == [2, 4]
        assert m["combinationOfAttributesOfTile"] == ec_combo == "snow_ice"
        assert m["uuidOfDataGroup"] == ec_uuid == "0123456789abcdef0123456789abcdef"

    tile_msgs = []
    for attrs in ([2, 4], [2, 3]):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 113)
            eccodes.codes_set(gid, "tileClassification", 1)
            eccodes.codes_set(gid, "typeOfTile", 10)
            eccodes.codes_set(gid, "numberOfUsedTileAttributesForTileAttributeCombination", 2)
            eccodes.codes_set_array(gid, "attributeOfTile", attrs)
            tile_msgs.append(bytes(eccodes.codes_get_message(gid)))
        finally:
            eccodes.codes_release(gid)

    tile_idx = gribx.GribIndex.from_bytes(b"".join(tile_msgs))
    assert tile_idx.build_field_index(["attributeOfTile"]) == [
        (((2, 4),), [0]),
        (((2, 3),), [1]),
    ]
    assert tile_idx.build_field_index(["attributeOfTile"], {"attributeOfTile": 2}) == [
        (((2, 4),), [0]),
        (((2, 3),), [1]),
    ]
    assert tile_idx.build_field_index(["attributeOfTile"], {"attributeOfTile": 4}) == [
        (((2, 4),), [0]),
    ]
    assert tile_idx.build_field_index(["attributeOfTile"], {"attributeOfTile": 3}) == [
        (((2, 3),), [1]),
    ]
    assert tile_idx.build_field_index(["attributeOfTile"], {"attributeOfTile": 9}) == []

    # 5. Rotated GRIB1 PV with pv_loc == 255 and mixed-edition PV cache isolation
    g1 = eccodes.codes_grib_new_from_samples("rotated_gg_ml_grib1")
    try:
        eccodes.codes_set(g1, "PVPresent", 1)
        eccodes.codes_set_array(g1, "pv", [1.0, 9.0, 0.5, 0.25])
        raw_g1 = bytearray(eccodes.codes_get_message(g1))
        ec_pv_g1 = np.asarray(eccodes.codes_get_double_array(g1, "pv"))
    finally:
        eccodes.codes_release(g1)
    # Force pv_loc = 255 (byte 4 of GRIB1 Section 2, immediately after Sec1)
    sec1_len = int.from_bytes(raw_g1[8:11], "big")
    raw_g1[8 + sec1_len + 4] = 255

    g2 = eccodes.codes_grib_new_from_samples("regular_gg_ml_grib2")
    try:
        eccodes.codes_set(g2, "PVPresent", 1)
        eccodes.codes_set_array(g2, "pv", [1.0, 9.0, 0.5, 0.25])
        raw_g2 = bytes(eccodes.codes_get_message(g2))
        ec_pv_g2 = np.asarray(eccodes.codes_get_double_array(g2, "pv"))
    finally:
        eccodes.codes_release(g2)

    metas = gribx.GribIndex.from_bytes(bytes(raw_g1) + raw_g2, read_pv=True).metadata()
    assert len(metas) == 2
    np.testing.assert_allclose(metas[0]["pv"], ec_pv_g1)
    np.testing.assert_allclose(metas[1]["pv"], ec_pv_g2)

    for grid_type, drt in (("mercator", 1), ("lambert", 3), ("lambert", 13)):
        gid = eccodes.codes_grib_new_from_samples("GRIB1")
        try:
            eccodes.codes_set(gid, "gridType", grid_type)
            if drt == 13:
                eccodes.codes_set(gid, "dataRepresentationType", 13)
            eccodes.codes_set(gid, "PVPresent", 1)
            eccodes.codes_set_array(gid, "pv", [1.0, 9.0, 0.5, 0.25])
            raw_proj = bytearray(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        sec1_len = int.from_bytes(raw_proj[8:11], "big")
        raw_proj[8 + sec1_len + 4] = 255  # force pv_loc == 255

        gid_chk = eccodes.codes_new_from_message(bytes(raw_proj))
        try:
            ec_pv_proj = eccodes.codes_get_double_array(gid_chk, "pv")
        finally:
            eccodes.codes_release(gid_chk)

        gx_proj = gribx.GribIndex.from_bytes(bytes(raw_proj), read_pv=True).meta_one(0)
        np.testing.assert_allclose(gx_proj["pv"], ec_pv_proj)


def test_pdt_51_and_92_to_98_localtime_statistical_and_template_parity(tmp_path: Path) -> None:
    """PDT 4.51 and 4.92-4.98 match ecCodes metadata, filter pushdown, and Section 4 patching."""
    eccodes = pytest.importorskip("eccodes")
    np = pytest.importorskip("numpy")

    for pdt in (51, 92, 93, 94, 95, 96, 97, 98):
        has_postproc = pdt in (93, 94, 97, 98)
        has_eps = pdt in (92, 94, 96, 98)
        has_loc_stat = pdt in (95, 96, 97, 98)
        tsp_cases = (0, 1, 2, 3) if has_loc_stat else (None,)

        for tsp in tsp_cases:
            g = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            try:
                eccodes.codes_set(g, "centre", 98)
                eccodes.codes_set(g, "tablesVersion", 34)
                eccodes.codes_set(g, "productDefinitionTemplateNumber", pdt)
                eccodes.codes_set(g, "discipline", 0)
                eccodes.codes_set(g, "parameterCategory", 0)
                eccodes.codes_set(g, "parameterNumber", 0)
                eccodes.codes_set(g, "typeOfFirstFixedSurface", 103)
                eccodes.codes_set(g, "scaleFactorOfFirstFixedSurface", 0)
                eccodes.codes_set(g, "scaledValueOfFirstFixedSurface", 2)
                if has_postproc:
                    eccodes.codes_set(g, "inputProcessIdentifier", 123)
                    eccodes.codes_set(g, "inputOriginatingCentre", 98)
                    eccodes.codes_set(g, "typeOfPostProcessing", 7)
                if has_eps:
                    eccodes.codes_set(g, "perturbationNumber", 4)
                    eccodes.codes_set(g, "numberOfForecastsInEnsemble", 20)
                if has_loc_stat:
                    assert tsp is not None
                    eccodes.codes_set(g, "typeOfStatisticalProcessing", tsp)
                    eccodes.codes_set(g, "indicatorOfUnitForTimeRange", 1)
                    eccodes.codes_set(g, "lengthOfTimeRange", 6)
                    eccodes.codes_set(g, "numberOfStatisticallyProcessedFieldsForLocalTime", 3)
                if pdt != 51:
                    eccodes.codes_set(g, "localTimeMethod", 1)
                ni = int(eccodes.codes_get_long(g, "Ni"))
                nj = int(eccodes.codes_get_long(g, "Nj"))
                raw = bytes(eccodes.codes_get_message(g))
            finally:
                eccodes.codes_release(g)

            g2 = eccodes.codes_new_from_message(raw)
            try:
                ec_meta = {
                    k: eccodes.codes_get(g2, k)
                    for k in (
                        "shortName",
                        "paramId",
                        "stepType",
                        "typeOfLevel",
                        "level",
                        "number",
                        "totalNumber",
                        "inputProcessIdentifier",
                        "inputOriginatingCentre",
                        "typeOfPostProcessing",
                        "typeOfStatisticalProcessing",
                        "indicatorOfUnitForTimeRange",
                        "lengthOfTimeRange",
                        "numberOfStatisticallyProcessedFieldsForLocalTime",
                        "localTimeMethod",
                        "numberOfForecastsUsedInLocalTime",
                    )
                    if eccodes.codes_is_defined(g2, k)
                }
            finally:
                eccodes.codes_release(g2)

            gx = gribx.GribIndex.from_bytes(raw).meta_one(0)
            assert gx["shortName"] == ec_meta["shortName"], (pdt, tsp)
            assert gx["paramId"] == ec_meta["paramId"], (pdt, tsp)
            assert gx["stepType"] == ec_meta["stepType"] == "instant", (pdt, tsp)
            assert gx["typeOfLevel"] == ec_meta["typeOfLevel"], (pdt, tsp)
            assert gx["level"] == float(ec_meta["level"]), (pdt, tsp)
            if has_eps:
                assert gx["number"] == ec_meta["number"] == 4
                assert gx["totalNumber"] == ec_meta["totalNumber"] == 20
            if has_postproc:
                assert gx["inputProcessIdentifier"] == 123
                assert gx["inputOriginatingCentre"] == 98
                assert gx["typeOfPostProcessing"] == 7
            if has_loc_stat:
                assert gx["typeOfStatisticalProcessing"] == ec_meta["typeOfStatisticalProcessing"]
                assert gx["indicatorOfUnitForTimeRange"] == ec_meta["indicatorOfUnitForTimeRange"]
                assert gx["lengthOfTimeRange"] == ec_meta["lengthOfTimeRange"] == 6
                assert (
                    gx["numberOfStatisticallyProcessedFieldsForLocalTime"]
                    == ec_meta["numberOfStatisticallyProcessedFieldsForLocalTime"]
                    == 3
                )
            if pdt != 51:
                assert gx["localTimeMethod"] == ec_meta["localTimeMethod"] == 1
                assert gx["numberOfForecastsUsedInLocalTime"] == 0

            fbk: dict[str, object] = {"shortName": ec_meta["shortName"]}
            if has_loc_stat:
                fbk["typeOfStatisticalProcessing"] = tsp
                fbk["lengthOfTimeRange"] = 6
            if has_postproc:
                fbk["inputProcessIdentifier"] = 123
                fbk["typeOfPostProcessing"] = 7
            assert len(gribx.GribIndex.from_bytes(raw, filter_by_keys=fbk)) == 1

            # Template cloning exercises compute_grib2_pdt_layout Section 4 offsets
            if tsp in (None, 1):
                vals = np.linspace(270.0, 290.0, nj * ni, dtype=np.float64).reshape(nj, ni)
                clone_kw: dict[str, object] = {
                    "template": raw,
                    "typeOfLevel": "isobaricInhPa",
                    "level": 850,
                    "generatingProcessIdentifier": 77,
                }
                if pdt == 51:
                    clone_kw["startStep"] = 12
                if has_eps:
                    clone_kw["number"] = 9
                    clone_kw["totalNumber"] = 30
                cloned = gribx.encode_grib2(vals, **clone_kw)
                c_meta = gribx.GribIndex.from_bytes(cloned).meta_one(0)
                assert c_meta["typeOfLevel"] == "isobaricInhPa"
                assert c_meta["level"] == 850.0
                assert c_meta["generatingProcessIdentifier"] == 77
                if pdt == 51:
                    assert c_meta["startStep"] == 12
                if has_eps:
                    assert c_meta["number"] == 9
                    assert c_meta["totalNumber"] == 30

                g_chk = eccodes.codes_new_from_message(cloned)
                try:
                    assert int(eccodes.codes_get_long(g_chk, "productDefinitionTemplateNumber")) == pdt
                    assert eccodes.codes_get_string(g_chk, "typeOfLevel") == "isobaricInhPa"
                    assert float(eccodes.codes_get(g_chk, "level")) == 850.0
                    assert int(eccodes.codes_get_long(g_chk, "generatingProcessIdentifier")) == 77
                    if pdt == 51:
                        assert int(eccodes.codes_get_long(g_chk, "startStep")) == 12
                    if has_eps:
                        assert int(eccodes.codes_get_long(g_chk, "perturbationNumber")) == 9
                        assert int(eccodes.codes_get_long(g_chk, "numberOfForecastsInEnsemble")) == 30
                    if has_loc_stat:
                        assert int(eccodes.codes_get_long(g_chk, "typeOfStatisticalProcessing")) == 1
                        assert int(eccodes.codes_get_long(g_chk, "lengthOfTimeRange")) == 6
                finally:
                    eccodes.codes_release(g_chk)

    # Filter mutation on Section 4 level & ensemble number via compute_grib2_pdt_layout
    g96 = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(g96, "productDefinitionTemplateNumber", 96)
        eccodes.codes_set(g96, "typeOfFirstFixedSurface", 100)
        eccodes.codes_set(g96, "scaleFactorOfFirstFixedSurface", 0)
        eccodes.codes_set(g96, "scaledValueOfFirstFixedSurface", 50000)
        eccodes.codes_set(g96, "perturbationNumber", 2)
        eccodes.codes_set(g96, "numberOfForecastsInEnsemble", 10)
        eccodes.codes_set(g96, "typeOfStatisticalProcessing", 1)
        eccodes.codes_set(g96, "lengthOfTimeRange", 6)
        raw96 = bytes(eccodes.codes_get_message(g96))
    finally:
        eccodes.codes_release(g96)

    src96 = tmp_path / "pdt96.grib2"
    dst96 = tmp_path / "pdt96_mut.grib2"
    src96.write_bytes(raw96)
    gribx.filter_grib(src96, output=dst96, set_keys={"level": 700, "number": 5})
    mut96_meta = gribx.GribIndex.open(str(dst96)).meta_one(0)
    assert mut96_meta["level"] == 700.0
    assert mut96_meta["number"] == 5
    assert mut96_meta["typeOfStatisticalProcessing"] == 1
    assert mut96_meta["lengthOfTimeRange"] == 6
