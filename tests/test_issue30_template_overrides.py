"""Comprehensive tests for Issue #30: Section 1/4 template overrides, packing inheritance, and sub_index selection."""

from __future__ import annotations

import datetime
import struct
import sys
import warnings

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _extract_grib2_sections(raw: bytes) -> dict[int, bytes]:
    """Parse raw single-message GRIB2 bytes into a {sec_num: sec_bytes} map."""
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
    """Replace or insert a GRIB2 section cleanly and update Section 0 total length."""
    secs = _extract_grib2_sections(raw)
    secs[sec_num] = new_sec
    ordered = [secs[0]] + [secs[n] for n in sorted(secs) if n > 0] + [b"7777"]
    out = bytearray(b"".join(ordered))
    out[8:16] = struct.pack(">Q", len(out))
    return bytes(out)


def _inject_custom_sec2(raw: bytes, payload: bytes) -> bytes:
    """Insert a custom local-use Section 2 into a single GRIB2 message."""
    sec2 = struct.pack(">IB", 5 + len(payload), 2) + payload
    return _replace_grib2_section(raw, 2, sec2)


def _make_base_template(
    *,
    ni: int = 8,
    nj: int = 6,
    packing: str = "simple",
    bits_per_value: int | None = 16,
    decimal_scale_factor: int | None = 0,
    precision: int = 1,
    values: np.ndarray | None = None,
    custom_sec2: bytes | None = None,
    **extra_meta: object,
) -> bytes:
    if values is None:
        jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
        values = 265.0 + 12.0 * np.sin(0.4 * jj) + 5.0 * np.cos(0.3 * ii)
    meta: dict[str, object] = {
        "centre": "ecmf",
        "subCentre": 0,
        "dataDate": 20230510,
        "dataTime": 600,
        "generatingProcessIdentifier": 128,
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": 20.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "longitudeOfLastGridPointInDegrees": 135.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "stepUnits": 1,
        "stepType": "instant",
        "packing": packing,
    }
    if bits_per_value is not None:
        meta["bits_per_value"] = bits_per_value
    if decimal_scale_factor is not None:
        meta["decimal_scale_factor"] = decimal_scale_factor
    if packing == "ieee":
        meta["precision"] = precision
    if "stepRange" not in extra_meta:
        meta.setdefault("startStep", 6)
        meta.setdefault("endStep", 6)
    meta.update(extra_meta)
    raw = gribx.encode_grib2(values, **meta)
    if custom_sec2 is not None:
        raw = _inject_custom_sec2(raw, custom_sec2)
    return raw


def test_section1_and_section4_binary_overrides_and_sec2_sec3_verbatim():
    custom_s2 = b"\xde\xad\xbe\xefecmwf-local-mars-metadata-v1"
    tpl = _make_base_template(custom_sec2=custom_s2, generatingProcessIdentifier=142)
    tpl_secs = _extract_grib2_sections(tpl)

    rng = np.random.default_rng(7)
    new_vals = 280.0 + 15.0 * rng.random((6, 8))

    out = gribx.encode_grib2(
        new_vals,
        template=tpl,
        centre="kwbc",
        subCentre=11,
        dataDate=20250715,
        dataTime=123045,
        generatingProcessIdentifier=99,
        shortName="gh",
        typeOfLevel="isobaricInhPa",
        level=250,
        stepRange=18,
    )
    out_secs = _extract_grib2_sections(out)
    # Section 2 and Section 3 MUST be 100% bit-for-bit identical.
    assert out_secs[2] == tpl_secs[2]
    assert out_secs[3] == tpl_secs[3]

    meta = gribx.GribIndex.from_bytes(out).meta_one(0)
    assert meta["centre"] == "kwbc"
    assert meta["subCentre"] == 11
    assert meta["dataDate"] == 20250715
    assert meta["dataTime"] == 1230
    assert out_secs[1][16:19] == bytes([12, 30, 45])
    assert out_secs[4][13] == 99
    assert meta["shortName"] == "gh"
    assert meta["typeOfLevel"] == "isobaricInhPa"
    assert meta["level"] == 250
    assert meta["startStep"] == 18
    assert meta["endStep"] == 18

    # Numeric centre code & isobaricInPa override
    out_num = gribx.encode_grib2(
        new_vals,
        template=tpl,
        centre=7,
        dataTime=1800,
        typeOfLevel="isobaricInPa",
        level=70000,
        stepRange="24",
    )
    meta_num = gribx.GribIndex.from_bytes(out_num).meta_one(0)
    assert meta_num["centre"] == "kwbc"
    assert meta_num["dataTime"] == 1800
    assert meta_num["level"] == 700
    assert meta_num["startStep"] == 24

    # Cross-discipline switch (meteorological 0 -> oceanographic 10 "swh" and local 192 "sst")
    out_ocean = gribx.encode_grib2(
        new_vals,
        template=tpl,
        shortName="swh",
        typeOfLevel="surface",
        level=0,
    )
    ocean_secs = _extract_grib2_sections(out_ocean)
    assert ocean_secs[0][6] == 10  # Section 0 discipline updated!
    assert ocean_secs[4][9] == 0
    assert ocean_secs[4][10] == 3
    meta_ocean = gribx.GribIndex.from_bytes(out_ocean).meta_one(0)
    assert meta_ocean["shortName"] == "swh"
    assert meta_ocean["typeOfLevel"] == "surface"

    # eccodes parity verification if installed
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(out)
    try:
        assert eccodes.codes_get(gid, "centre") == "kwbc"
        assert eccodes.codes_get(gid, "subCentre") == 11
        assert eccodes.codes_get(gid, "dataDate") == 20250715
        assert eccodes.codes_get(gid, "hour") == 12
        assert eccodes.codes_get(gid, "minute") == 30
        assert eccodes.codes_get(gid, "second") == 45
        assert eccodes.codes_get(gid, "generatingProcessIdentifier") == 99
        assert eccodes.codes_get(gid, "shortName") == "gh"
        assert eccodes.codes_get(gid, "typeOfLevel") == "isobaricInhPa"
        assert eccodes.codes_get(gid, "level") == 250
        assert eccodes.codes_get(gid, "step") == 18
        np.testing.assert_allclose(eccodes.codes_get_values(gid), new_vals.ravel(), atol=1e-2)
    finally:
        eccodes.codes_release(gid)


def test_second_surface_cleared_when_switching_layer_to_single_surface():
    tpl_layer = _make_base_template(
        shortName="t",
        typeOfLevel="depthBelowLandLayer",
        topLevel=0,
        bottomLevel=7,
    )
    layer_secs = _extract_grib2_sections(tpl_layer)
    # Template has valid second surface (not all 0xFF)
    assert layer_secs[4][28:34] != b"\xff" * 6

    vals = np.full((6, 8), 288.5, dtype=np.float64)
    out = gribx.encode_grib2(
        vals,
        template=tpl_layer,
        typeOfLevel="isobaricInhPa",
        level=850,
    )
    out_secs = _extract_grib2_sections(out)
    assert out_secs[4][22] == 100  # isobaric surface
    assert out_secs[4][28:34] == b"\xff" * 6  # second surface cleared!
    meta = gribx.GribIndex.from_bytes(out).meta_one(0)
    assert meta["typeOfLevel"] == "isobaricInhPa"
    assert meta["level"] == 850


@pytest.mark.parametrize("pdt_base,extra", [(0, {}), (1, {"dataType": "pf", "number": 3, "totalNumber": 10})])
def test_pdt_promotion_and_demotion_preserves_pv_and_sec2_sec3(pdt_base: int, extra: dict):
    pv = [0.0, 200.0, 1000.0, 0.0, 0.5, 1.0]
    custom_s2 = b"kwbc-custom-s2-block-42"
    tpl_inst = _make_base_template(
        centre="kwbc",
        typeOfLevel="hybrid",
        level=2,
        pv=pv,
        custom_sec2=custom_s2,
        dataDate=20240228,
        dataTime=1800,
        startStep=3,
        endStep=3,
        stepType="instant",
        **extra,
    )
    inst_secs = _extract_grib2_sections(tpl_inst)
    assert struct.unpack(">H", inst_secs[4][7:9])[0] == pdt_base

    vals = np.linspace(1.0, 48.0, 48, dtype=np.float64).reshape(6, 8)
    # 1. Promote PDT 0->8 or 1->11 with statistical stepType and stepRange="6-12"
    promoted = gribx.encode_grib2(
        vals,
        template=tpl_inst,
        shortName="tp",
        typeOfLevel="surface",
        level=0,
        stepType="accum",
        stepRange="6-12",
    )
    prom_secs = _extract_grib2_sections(promoted)
    expected_stat_pdt = 8 if pdt_base == 0 else 11
    assert struct.unpack(">H", prom_secs[4][7:9])[0] == expected_stat_pdt
    assert struct.unpack(">I", prom_secs[4][0:4])[0] == len(prom_secs[4])
    assert len(prom_secs[4]) == len(inst_secs[4]) + 24
    assert prom_secs[2] == inst_secs[2]
    assert prom_secs[3] == inst_secs[3]
    # Verify trailing PV bytes preserved identically (6 * 4 = 24 bytes)
    assert prom_secs[4][-24:] == inst_secs[4][-24:]

    p_idx = gribx.GribIndex.from_bytes(promoted)
    p_meta = p_idx.meta_one(0)
    assert p_meta["stepType"] == "accum"
    assert p_meta["startStep"] == 6
    assert p_meta["endStep"] == 12
    assert p_idx.vertical_coords(0)["pv"] == pytest.approx(pv)
    # Leap-year UTC end-of-interval check: 2024-02-28 18:00 + 12h = 2024-02-29 06:00
    assert p_meta["validityDate"] == 20240229
    assert p_meta["validityTime"] == 600

    # 2. Update statistical PDT 8/11 (change dataDate/stepRange/stepType -> recompute UTC end & length)
    updated = gribx.encode_grib2(
        vals,
        template=promoted,
        dataDate=20240301,
        dataTime=2100,
        stepType="max",
        stepRange="12-24",
    )
    u_secs = _extract_grib2_sections(updated)
    assert struct.unpack(">H", u_secs[4][7:9])[0] == expected_stat_pdt
    assert u_secs[4][-24:] == inst_secs[4][-24:]
    u_meta = gribx.GribIndex.from_bytes(updated).meta_one(0)
    assert u_meta["stepType"] == "max"
    assert u_meta["startStep"] == 12
    assert u_meta["endStep"] == 24
    # 2024-03-01 21:00 + 24h = 2024-03-02 21:00
    assert u_meta["validityDate"] == 20240302
    assert u_meta["validityTime"] == 2100

    # 3. Demote PDT 8->0 or 11->1 via stepType="instant"
    demoted = gribx.encode_grib2(
        vals,
        template=updated,
        stepType="instant",
        stepRange=18,
    )
    d_secs = _extract_grib2_sections(demoted)
    assert struct.unpack(">H", d_secs[4][7:9])[0] == pdt_base
    assert struct.unpack(">I", d_secs[4][0:4])[0] == len(d_secs[4])
    assert len(d_secs[4]) == len(inst_secs[4])
    assert d_secs[4][-24:] == inst_secs[4][-24:]
    d_meta = gribx.GribIndex.from_bytes(demoted).meta_one(0)
    assert d_meta["stepType"] == "instant"
    assert d_meta["startStep"] == 18
    assert d_meta["endStep"] == 18

    eccodes = pytest.importorskip("eccodes")
    for msg, expected_sr in ((promoted, "6-12"), (updated, "12-24"), (demoted, "18")):
        gid = eccodes.codes_new_from_message(msg)
        try:
            assert eccodes.codes_get_array(gid, "pv").tolist() == pytest.approx(pv)
            assert eccodes.codes_get(gid, "stepRange") == expected_sr
        finally:
            eccodes.codes_release(gid)


def test_step_range_in_template_free_grib2_and_grib1():
    vals = np.linspace(0.0, 10.0, 20, dtype=np.float64).reshape(4, 5)
    grid = {
        "gridType": "regular_ll",
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": -10.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 40.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }
    raw_g2 = gribx.encode_grib2(
        vals,
        shortName="tp",
        typeOfLevel="surface",
        level=0,
        stepType="accum",
        stepRange="6-12",
        **grid,
    )
    m2 = gribx.GribIndex.from_bytes(raw_g2).meta_one(0)
    assert m2["startStep"] == 6
    assert m2["endStep"] == 12
    assert m2["stepType"] == "accum"

    raw_g1 = gribx.encode_grib2(
        vals,
        edition=1,
        shortName="tp",
        typeOfLevel="surface",
        level=0,
        stepType="accum",
        stepRange="0-6",
        **grid,
    )
    m1 = gribx.GribIndex.from_bytes(raw_g1).meta_one(0)
    assert m1["edition"] == 1
    assert m1["startStep"] == 0
    assert m1["endStep"] == 6


@pytest.mark.parametrize(
    "packing,bpv,dec_scale,prec,expected_ptype,atol",
    [
        ("simple", 16, 0, 1, "grid_simple", 1e-2),
        ("ccsds", 14, 0, 1, "grid_ccsds", 2e-2),
        ("complex", 16, 0, 1, "grid_complex", 1e-2),
        ("complex_spatial", 16, 0, 1, "grid_complex_spatial_differencing", 1e-2),
        ("jpeg", 16, 0, 1, "grid_jpeg", 1e-2),
        ("png", 16, 0, 1, "grid_png", 1e-2),
        ("ieee", None, None, 1, "grid_ieee", 2e-5),
        ("ieee", None, None, 2, "grid_ieee", 0.0),
    ],
)
@pytest.mark.parametrize("inherit_arg", [None, "template"])
def test_template_packing_inheritance_all_codecs(
    packing: str,
    bpv: int | None,
    dec_scale: int | None,
    prec: int,
    expected_ptype: str,
    atol: float,
    inherit_arg: str | None,
):
    tpl = _make_base_template(
        ni=12,
        nj=8,
        packing=packing,
        bits_per_value=bpv,
        decimal_scale_factor=dec_scale,
        precision=prec,
    )
    rng = np.random.default_rng(123)
    # High-precision float64 values to also catch float32 truncation under ieee precision=2
    new_vals = (273.15 + 1e-7 * np.arange(96, dtype=np.float64)).reshape(8, 12) + 5.0 * rng.random((8, 12))

    cloned = gribx.encode_grib2(
        new_vals,
        template=tpl,
        packing=inherit_arg,
    )
    idx = gribx.GribIndex.from_bytes(cloned)
    meta = idx.meta_one(0)
    assert meta["packingType"] == expected_ptype
    if bpv is not None and packing not in ("complex", "complex_spatial"):
        assert meta["bitsPerValue"] == bpv
    if packing == "ieee":
        tpl_secs = _extract_grib2_sections(tpl)
        cloned_secs = _extract_grib2_sections(cloned)
        assert cloned_secs[5][11] == tpl_secs[5][11]

    decoded = idx.decode_one(0, dtype="float64").reshape(8, 12)
    np.testing.assert_allclose(decoded, new_vals, rtol=0.0, atol=atol)


def test_template_packing_override_bpv_and_decimal_scale():
    tpl = _make_base_template(packing="ccsds", bits_per_value=16, decimal_scale_factor=0)
    vals = np.linspace(260.0, 290.0, 48, dtype=np.float64).reshape(6, 8)
    cloned = gribx.encode_grib2(
        vals,
        template=tpl,
        packing="template",
        bits_per_value=8,
        decimal_scale_factor=1,
    )
    idx = gribx.GribIndex.from_bytes(cloned)
    meta = idx.meta_one(0)
    assert meta["packingType"] == "grid_ccsds"
    assert meta["bitsPerValue"] == 8
    sec5 = _extract_grib2_sections(cloned)[5]
    assert struct.unpack(">H", sec5[17:19])[0] == 1
    np.testing.assert_allclose(idx.decode_one(0, dtype="float64").reshape(6, 8), vals, atol=0.3)


def test_constant_template_bpv0_guard_never_flattens_nonconstant_values():
    const_vals = np.zeros((6, 8), dtype=np.float64)
    tpl_const = _make_base_template(
        values=const_vals,
        packing="simple",
        bits_per_value=0,
    )
    tpl_meta = gribx.GribIndex.from_bytes(tpl_const).meta_one(0)
    assert tpl_meta["bitsPerValue"] == 0

    # Non-constant values MUST upgrade from bpv=0 to bpv=16 automatically
    non_const = np.linspace(1.0, 48.0, 48, dtype=np.float64).reshape(6, 8)
    cloned = gribx.encode_grib2(non_const, template=tpl_const)
    idx = gribx.GribIndex.from_bytes(cloned)
    assert idx.meta_one(0)["bitsPerValue"] == 16
    np.testing.assert_allclose(idx.decode_one(0, dtype="float64").reshape(6, 8), non_const, atol=1e-2)

    # New constant field preserves bpv=0
    new_const = np.full((6, 8), 42.5, dtype=np.float64)
    cloned_const = gribx.encode_grib2(new_const, template=tpl_const)
    idx_c = gribx.GribIndex.from_bytes(cloned_const)
    assert idx_c.meta_one(0)["bitsPerValue"] == 0
    np.testing.assert_allclose(idx_c.decode_one(0, dtype="float64"), 42.5)

    # Explicit bits_per_value=0 IS honored even if requested explicitly
    explicit_zero = gribx.encode_grib2(non_const, template=tpl_const, bits_per_value=0)
    idx_z = gribx.GribIndex.from_bytes(explicit_zero)
    assert idx_z.meta_one(0)["bitsPerValue"] == 0


@pytest.mark.parametrize("drt", [50000, 50001, 50002])
def test_decode_only_template_drt_errors_cleanly_unless_packing_overridden(drt: int):
    base = _make_base_template(packing="simple", bits_per_value=16)
    sec5_mut = bytearray(_extract_grib2_sections(base)[5])
    sec5_mut[9:11] = struct.pack(">H", drt)
    bad_tpl = _replace_grib2_section(base, 5, bytes(sec5_mut))

    vals = np.linspace(270.0, 290.0, 48, dtype=np.float64).reshape(6, 8)
    with pytest.raises(ValueError, match=rf"5\.{drt}.*packing="):
        gribx.encode_grib2(vals, template=bad_tpl)
    with pytest.raises(ValueError, match=rf"5\.{drt}.*packing="):
        gribx.encode_grib2(vals, template=bad_tpl, packing="template")

    # Succeeds cleanly when explicit packing= override is supplied
    ok = gribx.encode_grib2(vals, template=bad_tpl, packing="simple", bits_per_value=16)
    idx = gribx.GribIndex.from_bytes(ok)
    assert idx.meta_one(0)["packingType"] == "grid_simple"
    np.testing.assert_allclose(idx.decode_one(0, dtype="float64").reshape(6, 8), vals, atol=1e-2)


def test_multi_submessage_template_selection_and_write_grib2_messages(tmp_path):
    # Create a bundled 2-submessage GRIB2 buffer:
    # sub_index=0: shortName="t", packing="simple", bpv=16, grid 6x8
    # sub_index=1: shortName="u", packing="ccsds", bpv=12, grid 4x5 (different grid!)
    da0 = xr.DataArray(
        np.linspace(260.0, 290.0, 48).reshape(6, 8),
        dims=("latitude", "longitude"),
        coords={"latitude": np.linspace(45.0, 20.0, 6), "longitude": np.linspace(0.0, 35.0, 8)},
        name="t",
        attrs={"GRIB_centre": "ecmf", "GRIB_typeOfLevel": "isobaricInhPa"},
    )
    da1 = xr.DataArray(
        np.linspace(-20.0, 20.0, 20).reshape(4, 5),
        dims=("latitude", "longitude"),
        coords={"latitude": np.linspace(10.0, -5.0, 4), "longitude": np.linspace(50.0, 70.0, 5)},
        name="u",
        attrs={"GRIB_centre": "kwbc", "GRIB_typeOfLevel": "isobaricInhPa"},
    )
    bundle_path = tmp_path / "bundle_tpl.grib2"
    # Build two separate messages with different packings and concatenate as bundled template
    m0 = gribx.encode_grib2(
        da0.values,
        shortName="t",
        centre="ecmf",
        dataDate=20220101,
        typeOfLevel="isobaricInhPa",
        level=500,
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=45.0,
        latitudeOfLastGridPointInDegrees=20.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=35.0,
        iDirectionIncrementInDegrees=5.0,
        jDirectionIncrementInDegrees=5.0,
        packing="simple",
        bits_per_value=16,
    )
    m1 = _inject_custom_sec2(
        gribx.encode_grib2(
            da1.values,
            shortName="u",
            centre="kwbc",
            dataDate=20220202,
            typeOfLevel="isobaricInhPa",
            level=850,
            gridType="regular_ll",
            latitudeOfFirstGridPointInDegrees=10.0,
            latitudeOfLastGridPointInDegrees=-5.0,
            longitudeOfFirstGridPointInDegrees=50.0,
            longitudeOfLastGridPointInDegrees=70.0,
            iDirectionIncrementInDegrees=5.0,
            jDirectionIncrementInDegrees=5.0,
            packing="ccsds",
            bits_per_value=12,
        ),
        b"sub1-sec2-tag",
    )
    # Also make a single GRIB message containing two bundled sub-messages (Sec 0 + Sec 1 + Sec 2..7 + Sec 2..7 + 7777)
    s0_0 = _extract_grib2_sections(m0)
    s1_1 = _extract_grib2_sections(m1)
    bundled_inner = (
        s0_0[1]
        + s0_0[3]
        + s0_0[4]
        + s0_0[5]
        + s0_0[6]
        + s0_0[7]
        + s1_1[2]
        + s1_1[3]
        + s1_1[4]
        + s1_1[5]
        + s1_1[6]
        + s1_1[7]
        + b"7777"
    )
    bundled = bytearray(s0_0[0] + bundled_inner)
    bundled[8:16] = struct.pack(">Q", len(bundled))
    bundle_bytes = bytes(bundled)
    bundle_path.write_bytes(bundle_bytes)

    # Clone sub_index=1 via encode_grib2
    new_u = np.linspace(-5.0, 15.0, 20, dtype=np.float64).reshape(4, 5)
    cloned_sub1 = gribx.encode_grib2(new_u, template=bundle_bytes, sub_index=1, shortName="v")
    sub1_secs = _extract_grib2_sections(cloned_sub1)
    assert sub1_secs[2] == s1_1[2]
    assert sub1_secs[3] == s1_1[3]
    idx1 = gribx.GribIndex.from_bytes(cloned_sub1)
    meta1 = idx1.meta_one(0)
    assert meta1["packingType"] == "grid_ccsds"
    assert meta1["bitsPerValue"] == 12
    assert meta1["shortName"] == "v"
    assert meta1["level"] == 850
    np.testing.assert_allclose(idx1.decode_one(0, dtype="float64").reshape(4, 5), new_u, atol=2e-2)

    # Out-of-range sub_index reports requested sub_index and total count (2)
    with pytest.raises(ValueError, match=r"sub_index=3 out of range.*2 submessage"):
        gribx.encode_grib2(new_u, template=bundle_bytes, sub_index=3)

    # to_grib with sub_index=1 on bare DataArray
    out_path = tmp_path / "cloned_sub1.grib2"
    bare_da = xr.DataArray(new_u, dims=("latitude", "longitude"), name="v")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        gribx.to_grib(bare_da, out_path, template=bundle_bytes, sub_index=1)
    assert not any("2024-01-01" in str(w.message) for w in rec)
    idx_file = gribx.GribIndex.open(str(out_path))
    assert idx_file.meta_one(0)["packingType"] == "grid_ccsds"
    assert idx_file.meta_one(0)["level"] == 850

    # Direct write_grib2_messages with BOTH 7-tuple and prompt's 8-tuple layout
    batch_path = tmp_path / "batch_tuples.grib2"
    gribx.write_grib2_messages(
        str(batch_path),
        [
            # 7-tuple: (values, meta, packing, bpv, dec_scale, precision, template)
            (da0.values.ravel(), {"dataDate": 20250101}, None, None, None, 1, bundle_bytes),
            # 8-tuple: (values, meta, packing, bpv, dec_scale, template, edition, sub_index)
            (new_u.ravel(), {"shortName": "v"}, None, None, None, bundle_bytes, 2, 1),
        ],
    )
    b_idx = gribx.GribIndex.open(str(batch_path))
    assert len(b_idx.metadata()) == 2
    assert b_idx.meta_one(0)["packingType"] == "grid_simple"
    assert b_idx.meta_one(0)["dataDate"] == 20250101
    assert b_idx.meta_one(1)["packingType"] == "grid_ccsds"
    assert b_idx.meta_one(1)["shortName"] == "v"
    assert b_idx.meta_one(1)["level"] == 850


def test_to_grib_with_template_does_not_inject_synthetic_defaults(tmp_path):
    custom_s2 = b"ecmwf-preserved-sec2"
    tpl = _make_base_template(
        centre="kwbc",
        subCentre=5,
        dataDate=20210815,
        dataTime=1800,
        generatingProcessIdentifier=77,
        shortName="u",
        typeOfLevel="isobaricInhPa",
        level=250,
        stepType="avg",
        stepRange="6-12",
        packing="ccsds",
        bits_per_value=14,
        custom_sec2=custom_s2,
    )
    tpl_secs = _extract_grib2_sections(tpl)

    # Bare DataArray with NO attrs, NO coords, NO grib_keys, NO no_warn=True
    vals = np.linspace(-10.0, 35.0, 48, dtype=np.float64).reshape(6, 8)
    bare_da = xr.DataArray(vals, dims=("latitude", "longitude"))
    out_file = tmp_path / "bare_cloned.grib2"

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        gribx.to_grib(bare_da, out_file, template=tpl)

    # Must NOT emit synthetic 2024-01-01 warning!
    assert not any("2024-01-01" in str(w.message) for w in rec)

    out_secs = _extract_grib2_sections(out_file.read_bytes())
    assert out_secs[2] == tpl_secs[2]
    assert out_secs[3] == tpl_secs[3]

    meta = gribx.GribIndex.open(str(out_file)).meta_one(0)
    assert meta["centre"] == "kwbc"
    assert meta["subCentre"] == 5
    assert meta["dataDate"] == 20210815
    assert meta["dataTime"] == 1800
    assert out_secs[4][13] == 77
    assert out_secs[0][6] == 0
    assert out_secs[4][9] == 2
    assert out_secs[4][10] == 2
    assert meta["shortName"] in ("u", "avg_u")
    assert meta["typeOfLevel"] == "isobaricInhPa"
    assert meta["level"] == 250
    assert meta["stepType"] == "avg"
    assert meta["startStep"] == 6
    assert meta["endStep"] == 12
    assert meta["packingType"] == "grid_ccsds"
    assert meta["bitsPerValue"] == 14
    np.testing.assert_allclose(
        gribx.GribIndex.open(str(out_file)).decode_one(0, dtype="float64").reshape(6, 8),
        vals,
        atol=2e-2,
    )

    # Selective grib_keys override + explicit time/level coordinates
    out_selective = tmp_path / "selective_cloned.grib2"
    da_coords = xr.DataArray(
        vals,
        dims=("latitude", "longitude"),
        coords={"time": np.datetime64("2026-04-01T12:00:00")},
        name="t",
    )
    gribx.to_grib(
        da_coords,
        out_selective,
        template=tpl,
        grib_keys={"level": 500, "centre": "ecmf"},
    )
    m_sel = gribx.GribIndex.open(str(out_selective)).meta_one(0)
    assert m_sel["centre"] == "ecmf"
    assert m_sel["dataDate"] == 20260401
    assert m_sel["dataTime"] == 1200
    assert m_sel["level"] == 500
    # Unchanged fields from template remain preserved:
    assert m_sel["subCentre"] == 5
    assert m_sel["typeOfLevel"] == "isobaricInhPa"
    assert m_sel["stepType"] == "avg"
    assert m_sel["startStep"] == 6
    assert m_sel["endStep"] == 12
    assert m_sel["packingType"] == "grid_ccsds"
    assert m_sel["bitsPerValue"] == 14

    # Float32 DataArray with template (bits_per_value=None) must NOT raise TypeError
    da_f32 = xr.DataArray(vals.astype(np.float32), dims=("latitude", "longitude"))
    out_f32 = tmp_path / "f32_cloned.grib2"
    gribx.to_grib(da_f32, out_f32, template=tpl)
    assert gribx.GribIndex.open(str(out_f32)).meta_one(0)["bitsPerValue"] == 14

    # DataArray carrying stale GRIB_startStep/endStep attrs overridden cleanly by grib_keys['stepRange']
    da_stale = xr.DataArray(
        vals,
        dims=("latitude", "longitude"),
        attrs={"GRIB_startStep": 0, "GRIB_endStep": 3},
    )
    out_sr = tmp_path / "override_steprange.grib2"
    gribx.to_grib(da_stale, out_sr, template=tpl, grib_keys={"stepRange": "12-18"})
    m_sr = gribx.GribIndex.open(str(out_sr)).meta_one(0)
    assert m_sr["startStep"] == 12
    assert m_sr["endStep"] == 18

    # Verify datetime usage in test doesn't leave unused import warning
    assert isinstance(datetime.date(2026, 4, 1), datetime.date)
