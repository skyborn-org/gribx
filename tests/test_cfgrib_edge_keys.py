"""Comprehensive tests for cfgrib-compatible edge metadata keys & lazy complex numberOfMissing."""

from __future__ import annotations

import logging
import struct
import sys

import numpy as np
import pytest

import gribx
from gribx.hypercube import read_data_var_attrs

sys.dont_write_bytecode = True


def _build_grib2_complex_embedded_missing(drt: int = 3, mgmt: int = 2) -> bytes:
    """Build a GRIB2 5.2 or 5.3 message with embedded missing values and no Section 6 bitmap."""
    # Start from a clean 2x2 simple message, then replace Sections 5, 6, 7
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64).reshape(2, 2)
    base = gribx.encode_grib2(
        vals,
        centre="ecmf",
        shortName="tp",
        typeOfLevel="surface",
        level=0,
        dataDate=20240501,
        dataTime=600,
        stepType="accum",
        stepRange="6-12",
        tablesVersion=32,
        localTablesVersion=1,
        significanceOfReferenceTime=1,
        productionStatusOfProcessedData=0,
        typeOfProcessedData=1,
        typeOfGeneratingProcess=2,
        backgroundProcess=7,
        generatingProcessIdentifier=144,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
        packing="simple",
        bits_per_value=8,
    )
    # Parse sections 0..=4
    pos = 16
    secs = {}
    while pos < len(base) - 4:
        slen = struct.unpack(">I", base[pos : pos + 4])[0]
        snum = base[pos + 4]
        secs[snum] = base[pos : pos + slen]
        pos += slen

    # Construct 1 group of 4 values (width=8, nbits_group_val=0 -> group_ref=val):
    # primary_sub = -9999.0 (f32 -> typeOfOriginalFieldValues=0), secondary_sub = -8888.0
    # mgmt=2 -> group_ref == 255 is primary missing, 254 is secondary missing.
    # Let's make 1 group with ref = 255 (all 4 points missing if width=0) OR width=8 with 4 values: [1, 255, 254, 2]
    # Actually simplest: width=8 -> group_ref=0, vals=[1, 255, 254, 2] -> missing count = 2 for mgmt=2, 1 for mgmt=1!
    sec5_len = 49 if drt == 3 else 47
    sec5 = bytearray(sec5_len)
    sec5[0:4] = struct.pack(">I", sec5_len)
    sec5[4] = 5
    sec5[5:9] = struct.pack(">I", 4)  # numberOfCodedValues = 4
    sec5[9:11] = struct.pack(">H", drt)
    sec5[11:15] = struct.pack(">f", 0.0)  # ref = 0.0
    sec5[15:17] = struct.pack(">H", 0)  # bin_scale = 0
    sec5[17:19] = struct.pack(">H", 0)  # dec_scale = 0
    sec5[19] = 8  # bpv = 8
    sec5[20] = 0  # float original values
    sec5[21] = 1  # general group splitting
    sec5[22] = mgmt  # missingValueManagementUsed (1 or 2)
    sec5[23:27] = struct.pack(">f", -9999.0)
    sec5[27:31] = struct.pack(">f", -8888.0)
    sec5[31:35] = struct.pack(">I", 1)  # ngroups = 1
    sec5[35] = 8  # ref_group_width = 8
    sec5[36] = 0  # nbits_group_width = 0
    sec5[37:41] = struct.pack(">I", 4)  # ref_group_length = 4
    sec5[41] = 1  # length_increment = 1
    sec5[42:46] = struct.pack(">I", 4)  # true_last_group_length = 4
    sec5[46] = 0  # nbits_scaled_group_length = 0
    if drt == 3:
        sec5[47] = 1  # orderOfSPD = 1
        sec5[48] = 1  # n_octets_extra = 1

    sec6 = struct.pack(">IBB", 6, 6, 255)  # no bitmap

    # Section 7 payload for 1 group, ngroups=1, ref_bpv=8, width=8, len=4:
    # For drt=3 order=1, n_octets_extra=1: [h0(1B)=10, dmin(1B)=0], then group_ref (8 bits = 0), group_width (0 bits), group_len (0 bits), packed values: [1, 255, 254, 2]
    if drt == 3:
        payload = bytes([10, 0, 0, 1, 255, 254, 2])
    else:
        payload = bytes([0, 1, 255, 254, 2])
    sec7 = struct.pack(">IB", 5 + len(payload), 7) + payload

    out = bytearray(base[:16] + secs[1] + secs[3] + secs[4] + bytes(sec5) + sec6 + sec7 + b"7777")
    out[8:16] = struct.pack(">Q", len(out))
    return bytes(out)


def test_cfgrib_edge_keys_and_eccodes_crosscheck():
    # GRIB2 with pv & pl (reduced_gg)
    pl = [4, 8, 8, 4]
    pv = [0.0, 1000.0, 0.5, 0.25]
    vals_g2 = np.linspace(260.0, 290.0, sum(pl), dtype=np.float64)
    vals_g2[0] = np.nan
    g2_raw = gribx.encode_grib2(
        vals_g2,
        centre="ecmf",
        shortName="t",
        typeOfLevel="hybrid",
        level=2,
        dataDate=20240501,
        dataTime=600,
        stepType="accum",
        stepRange="6-12",
        tablesVersion=32,
        localTablesVersion=1,
        significanceOfReferenceTime=1,
        productionStatusOfProcessedData=0,
        typeOfProcessedData="af",
        typeOfGeneratingProcess=2,
        backgroundProcess=9,
        generatingProcessIdentifier=144,
        gridType="reduced_gg",
        N=2,
        pl=pl,
        pv=pv,
        packing="simple",
        bits_per_value=16,
    )
    gi2 = gribx.GribIndex.from_bytes(g2_raw, read_pv=True)
    m2 = gi2.meta_one(0)
    assert m2["editionNumber"] == 2
    assert m2["stepRange"] == "6-12"
    assert m2["tablesVersion"] == 32
    assert m2["localTablesVersion"] == 1
    assert m2["significanceOfReferenceTime"] == 1
    assert m2["productionStatusOfProcessedData"] == 0
    assert m2["typeOfProcessedData"] == "af"
    assert m2["generatingProcessIdentifier"] == 144
    assert m2["backgroundProcess"] == 9
    assert m2["typeOfGeneratingProcess"] == 2
    assert "missingValueManagementUsed" not in m2
    assert m2["numberOfCodedValues"] == sum(pl) - 1
    assert m2["numberOfMissing"] == 1
    assert m2["PLPresent"] == 1
    assert m2["PVPresent"] == 1
    assert "table2Version" not in m2

    # Native key pushdown & build_field_index work for all new keys
    f_idx = gi2.build_field_index(
        [
            "editionNumber",
            "stepRange",
            "tablesVersion",
            "localTablesVersion",
            "significanceOfReferenceTime",
            "productionStatusOfProcessedData",
            "typeOfProcessedData",
            "typeOfProcessedData:int",
            "generatingProcessIdentifier",
            "backgroundProcess",
            "typeOfGeneratingProcess",
            "numberOfCodedValues",
            "PLPresent",
            "PVPresent",
        ],
        filter_by_keys={"typeOfProcessedData": "af", "editionNumber": 2},
    )
    assert f_idx is not None and len(f_idx) == 1
    assert f_idx[0][0] == (2, "6-12", 32, 1, 1, 0, "af", 2, 144, 9, 2, sum(pl) - 1, 1, 1)

    # GRIB1 table2Version & gribTablesVersionNo
    g1_raw = gribx.encode_grib1_message(
        vals_g2,
        {
            "centre": "ecmf",
            "table2Version": 128,
            "generatingProcessIdentifier": 142,
            "indicatorOfParameter": 130,
            "typeOfLevel": "hybrid",
            "level": 2,
            "gridType": "reduced_gg",
            "pl": pl,
            "pv": pv,
        },
        bits_per_value=16,
    )
    gi1 = gribx.GribIndex.from_bytes(g1_raw, read_pv=False)
    m1 = gi1.meta_one(0)
    assert m1["editionNumber"] == 1
    assert m1["table2Version"] == 128
    assert m1["generatingProcessIdentifier"] == 142
    assert m1["stepRange"] == "0"
    assert m1["PLPresent"] == 1
    assert m1["PVPresent"] == 1  # Still 1 even with read_pv=False because nv > 0
    assert m1["numberOfCodedValues"] == sum(pl) - 1
    assert "tablesVersion" not in m1
    assert "typeOfProcessedData" not in m1

    f_idx1 = gi1.build_field_index(["gribTablesVersionNo", "table2Version", "PVPresent"])
    assert f_idx1 == [((128, 128, 1), [0])]

    eccodes = pytest.importorskip("eccodes")
    gid2 = eccodes.codes_new_from_message(g2_raw)
    try:
        for k in (
            "editionNumber",
            "stepRange",
            "tablesVersion",
            "localTablesVersion",
            "significanceOfReferenceTime",
            "productionStatusOfProcessedData",
            "typeOfProcessedData",
            "generatingProcessIdentifier",
            "backgroundProcess",
            "typeOfGeneratingProcess",
            "numberOfCodedValues",
            "PLPresent",
            "PVPresent",
        ):
            assert m2[k] == eccodes.codes_get(gid2, k), f"mismatch on key {k}"
    finally:
        eccodes.codes_release(gid2)


def test_lazy_complex_embedded_number_of_missing():
    msg_m2 = _build_grib2_complex_embedded_missing(drt=3, mgmt=2)
    msg_m1 = _build_grib2_complex_embedded_missing(drt=2, mgmt=1)
    combined = msg_m2 + msg_m1

    gi = gribx.GribIndex.from_bytes(combined)
    # O(1) metadata() does NOT scan Section 7
    bulk = gi.metadata()
    assert bulk[0]["numberOfCodedValues"] == 4
    assert bulk[0]["numberOfMissing"] == 0
    assert bulk[0]["missingValueManagementUsed"] == 2
    assert bulk[0]["primaryMissingValueSubstitute"] == pytest.approx(-9999.0)
    assert bulk[0]["secondaryMissingValueSubstitute"] == pytest.approx(-8888.0)
    assert bulk[1]["numberOfMissing"] == 0

    # Lazy meta_one(i) computes exact embedded missing count
    m0 = gi.meta_one(0)
    m1 = gi.meta_one(1)
    assert m0["numberOfMissing"] == 2
    assert m1["numberOfMissing"] == 1
    assert m0["numberOfCodedValues"] == 4
    assert m1["numberOfCodedValues"] == 4

    # Native build_field_index & filter_by_keys also compute exact numberOfMissing lazily
    fi = gi.build_field_index(
        ["numberOfMissing", "primaryMissingValueSubstitute", "secondaryMissingValueSubstitute"]
    )
    assert fi is not None
    assert fi[0][0][0] == 2
    assert fi[1][0][0] == 1

    gi_filtered = gribx.GribIndex.from_bytes(combined, filter_by_keys={"numberOfMissing": 2})
    assert len(gi_filtered) == 1
    assert gi_filtered.meta_one(0)["missingValueManagementUsed"] == 2

    eccodes = pytest.importorskip("eccodes")
    for idx_i, raw in enumerate((msg_m2, msg_m1)):
        gid = eccodes.codes_new_from_message(raw)
        try:
            assert gi.meta_one(idx_i)["numberOfMissing"] == eccodes.codes_get(gid, "numberOfMissing")
            assert gi.meta_one(idx_i)["numberOfCodedValues"] == eccodes.codes_get(gid, "numberOfCodedValues")
        finally:
            eccodes.codes_release(gid)


def test_read_data_var_attrs_errors_and_internal_key_exemption(caplog):
    first = {"shortName": "t", "units": "K", "numberOfMissing": 0}

    with pytest.raises(KeyError, match="missingRequiredKey"):
        read_data_var_attrs(
            first,
            ["missingRequiredKey"],
            required_keys=("missingRequiredKey",),
            errors="raise",
        )

    # Internal GRID_TYPE_MAP / EXTRA_DATA_ATTRIBUTES_KEYS absent keys must NOT raise or warn
    attrs_ok = read_data_var_attrs(
        first,
        ["shortName", "PLPresent", "Nx"],
        required_keys=("shortName",),
        errors="raise",
    )
    assert attrs_ok["GRIB_shortName"] == "t"

    with caplog.at_level(logging.WARNING):
        read_data_var_attrs(
            first,
            ["missingWarnKey"],
            required_keys=("missingWarnKey",),
            errors="warn",
        )
    assert any("missingWarnKey" in rec.message for rec in caplog.records)


def test_metadata_cached_bulk_equals_uncached_meta_one_homogeneous_and_heterogeneous():
    # 1. Homogeneous multi-message GRIB2 (varying level, shortName, stepRange, number/totalNumber)
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64).reshape(6, 8)
    grid = {
        "gridType": "regular_ll",
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": 20.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "longitudeOfLastGridPointInDegrees": 135.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
    }
    msgs_homo = [
        gribx.encode_grib2(
            vals, centre="ecmf", shortName="t", typeOfLevel="isobaricInhPa", level=500, stepRange=0, **grid
        ),
        gribx.encode_grib2(
            vals + 1.0,
            centre="ecmf",
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=850,
            stepRange=6,
            **grid,
        ),
        gribx.encode_grib2(
            vals + 2.0,
            centre="ecmf",
            shortName="u",
            typeOfLevel="isobaricInhPa",
            level=850,
            stepRange=6,
            **grid,
        ),
        gribx.encode_grib2(
            vals + 3.0,
            centre="ecmf",
            shortName="u",
            typeOfLevel="isobaricInhPa",
            level=850,
            stepType="accum",
            stepRange="6-12",
            number=3,
            totalNumber=10,
            dataType="pf",
            **grid,
        ),
        gribx.encode_grib2(
            vals + 4.0,
            centre="ecmf",
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=250,
            stepRange=12,
            **grid,
        ),
    ]
    gi_homo = gribx.GribIndex.from_bytes(b"".join(msgs_homo))
    assert gi_homo.metadata() == [gi_homo.meta_one(i) for i in range(len(gi_homo))]

    # 2. Heterogeneous mixed GRIB1 + GRIB2 + reduced_gg + pv + optional MARS/ensemble disappearing & appearing
    pl = [4, 8, 8, 4]
    pv = [0.0, 1000.0, 0.5, 0.25]
    rgg_vals = np.linspace(250.0, 280.0, sum(pl), dtype=np.float64)
    g1_msg = gribx.encode_grib1_message(
        rgg_vals,
        {
            "centre": "ecmf",
            "table2Version": 128,
            "indicatorOfParameter": 130,
            "typeOfLevel": "hybrid",
            "level": 2,
            "gridType": "reduced_gg",
            "pl": pl,
            "pv": pv,
        },
    )
    g2_ens = gribx.encode_grib2(
        vals,
        centre="ecmf",
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
        number=2,
        totalNumber=20,
        dataType="pf",
        **grid,
    )
    g2_no_ens = gribx.encode_grib2(
        vals,
        centre="kwbc",
        shortName="gh",
        typeOfLevel="surface",
        level=0,
        tablesVersion=34,
        typeOfProcessedData="an",
        **grid,
    )
    gi_hetero = gribx.GribIndex.from_bytes(g2_ens + g2_no_ens + g1_msg + g2_ens, read_pv=True)
    assert gi_hetero.metadata() == [gi_hetero.meta_one(i) for i in range(len(gi_hetero))]
