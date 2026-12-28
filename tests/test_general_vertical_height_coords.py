"""Integration and ecCodes differential parity tests for GRIB2 generalized vertical
height coordinates (typeOfFirstFixedSurface=150) and non-hybrid vertical_coords gating.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

import gribx
from gribx.hypercube import COORD_ATTRS


def _extract_grib2_sections(msg: bytes) -> dict[int, bytes]:
    total_len = struct.unpack(">Q", msg[8:16])[0]
    pos = 16
    end = total_len - 4
    secs: dict[int, bytes] = {}
    while pos < end:
        sec_len = struct.unpack(">I", msg[pos : pos + 4])[0]
        sec_num = msg[pos + 4]
        secs[sec_num] = msg[pos : pos + sec_len]
        pos += sec_len
    return secs


def _make_regular_ll_base(
    *,
    type_of_level: str = "surface",
    level: float = 0.0,
    pv: list[float] | None = None,
    nlev: float | None = None,
    number_of_vgrid_used: float | None = None,
    uuid_of_vgrid: str | None = None,
) -> bytes:
    vals = np.linspace(250.0, 290.0, 12, dtype=np.float64).reshape(3, 4)
    meta: dict[str, object] = {
        "centre": "edzw",
        "dataDate": 20240601,
        "dataTime": 0,
        "shortName": "t",
        "typeOfLevel": type_of_level,
        "level": level,
        "gridType": "regular_ll",
        "Ni": 4,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 15.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "stepUnits": 1,
        "stepType": "instant",
        "startStep": 0,
        "packing": "simple",
        "bits_per_value": 16,
    }
    if pv is not None:
        meta["pv"] = pv
    if nlev is not None:
        meta["nlev"] = nlev
    if number_of_vgrid_used is not None:
        meta["numberOfVGridUsed"] = number_of_vgrid_used
    if uuid_of_vgrid is not None:
        meta["uuidOfVGrid"] = uuid_of_vgrid
    return gribx.encode_grib2(vals, **meta)


def _patch_surface_and_tail(msg: bytes, t1: int, t2: int, nv: int, tail: bytes) -> bytes:
    secs = _extract_grib2_sections(msg)
    s4 = bytearray(secs[4])
    old_nv = struct.unpack(">H", s4[5:7])[0]
    base_len = len(s4) - 4 * old_nv
    s4 = s4[:base_len]
    s4[5:7] = struct.pack(">H", nv)
    s4[22] = t1
    s4[28] = t2
    s4.extend(tail)
    s4[0:4] = struct.pack(">I", len(s4))

    out = bytearray(msg[:16])
    for num in sorted(secs):
        out.extend(bytes(s4) if num == 4 else secs[num])
    out.extend(b"7777")
    out[8:16] = struct.pack(">Q", len(out))
    return bytes(out)


@pytest.mark.parametrize("read_pv", [False, True])
def test_general_vertical_metadata_and_vertical_coords_no_bogus_pv_ak_bk(read_pv: bool) -> None:
    uuid_raw = bytes(range(1, 17))
    uuid_hex = uuid_raw.hex()
    tail = struct.pack(">ff16s", 90.0, 2.0, uuid_raw)
    sfc = _make_regular_ll_base()
    gv_msg = _patch_surface_and_tail(sfc, 150, 255, 6, tail)
    gv_layer_msg = _patch_surface_and_tail(sfc, 150, 150, 6, tail)

    # Include a consecutive level-150 message (different level) plus a hybrid message with NV=6
    # to test both the fast diff cache path and Section-3+NV cache isolation.
    gv_lvl2 = gribx.encode_grib2(
        np.linspace(240.0, 280.0, 12, dtype=np.float64),
        template=gv_msg,
        level=2,
    )
    hyb_msg = _make_regular_ll_base(
        type_of_level="hybrid",
        level=1,
        pv=[0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0],
    )

    idx = gribx.GribIndex.from_bytes(gv_msg + gv_lvl2 + gv_layer_msg + hyb_msg, read_pv=read_pv)

    fl = gribx.FieldList.from_bytes(
        gv_msg + gv_lvl2 + gv_layer_msg + hyb_msg,
        read_keys=("pv", "nlev", "numberOfVGridUsed", "uuidOfVGrid") if read_pv else (),
    )
    assert len(fl) == 4
    assert fl[0].metadata("PVPresent") == 0
    assert fl[0].metadata("pv", default=None) is None
    assert fl[0].metadata("nlev") == 90.0
    assert fl[0].metadata("numberOfVGridUsed") == 2.0
    assert fl[0].metadata("uuidOfVGrid") == uuid_hex

    metas = idx.metadata()
    for pos in (0, 1, 2):
        m = metas[pos]
        assert m["PVPresent"] == 0
        assert "pv" not in m
        assert m["NV"] == 6
        assert m["nlev"] == 90.0
        assert m["numberOfVGridUsed"] == 2.0
        assert m["uuidOfVGrid"] == uuid_hex
    assert metas[0]["typeOfLevel"] == "generalVertical"
    assert metas[2]["typeOfLevel"] == "generalVerticalLayer"
    assert metas[3]["typeOfLevel"] == "hybrid"
    assert metas[3]["PVPresent"] == 1
    assert "nlev" not in metas[3]
    assert "uuidOfVGrid" not in metas[3]

    vc0 = idx.vertical_coords(index=0)
    assert vc0["type_of_level"] == "generalVertical"
    assert vc0["coordinate_system"] == "generalized_vertical_height"
    assert vc0["units"] == "1"
    assert vc0["nv"] == 6
    assert vc0["n_model_levels"] is None
    assert vc0["pv"] is None
    assert vc0["ak"] is None
    assert vc0["bk"] is None
    assert vc0["nlev"] == 90.0
    assert vc0["numberOfVGridUsed"] == 2.0
    assert vc0["uuidOfVGrid"] == uuid_hex

    vc2 = idx.vertical_coords(index=2)
    assert vc2["type_of_level"] == "generalVerticalLayer"
    assert vc2["coordinate_system"] == "generalized_vertical_height"
    assert vc2["n_model_levels"] is None
    assert vc2["pv"] is None
    assert vc2["ak"] is None
    assert vc2["bk"] is None

    # Hybrid message still lazily populates ak/bk even when read_pv=False
    vc3 = idx.vertical_coords(index=3)
    assert vc3["type_of_level"] == "hybrid"
    assert vc3["n_model_levels"] == 2
    assert vc3["ak"] == pytest.approx([0.0, 5000.0, 10000.0])
    assert vc3["bk"] == pytest.approx([0.0, 0.25, 1.0])
    assert vc3["nlev"] is None
    assert vc3["uuidOfVGrid"] is None


def test_populate_vertical_entry_gates_ak_bk_strictly_on_hybrid() -> None:
    sfc = _make_regular_ll_base()
    # Non-hybrid even-NV levels must NEVER synthesize n_model_levels or ak/bk
    hybrid_height = _patch_surface_and_tail(sfc, 118, 255, 2, struct.pack(">ff", 100.0, 0.5))
    sigma_even = _patch_surface_and_tail(
        sfc, 104, 255, 4, struct.pack(">ffff", 0.0, 0.5, 0.8, 1.0)
    )
    depth_sea = _patch_surface_and_tail(sfc, 160, 255, 2, struct.pack(">ff", 0.0, 10.0))

    idx = gribx.GribIndex.from_bytes(hybrid_height + sigma_even + depth_sea, read_pv=True)

    vc_hh = idx.vertical_coords(index=0)
    assert vc_hh["type_of_level"] == "hybridHeight"
    assert vc_hh["coordinate_system"] == "hybrid_height"
    assert vc_hh["nv"] == 2
    assert vc_hh["pv"] == pytest.approx([100.0, 0.5])
    assert vc_hh["n_model_levels"] is None
    assert vc_hh["ak"] is None
    assert vc_hh["bk"] is None

    vc_sig = idx.vertical_coords(index=1)
    assert vc_sig["type_of_level"] == "sigma"
    assert vc_sig["nv"] == 4
    assert vc_sig["pv"] == pytest.approx([0.0, 0.5, 0.8, 1.0])
    assert vc_sig["n_model_levels"] is None
    assert vc_sig["ak"] is None
    assert vc_sig["bk"] is None

    vc_sea = idx.vertical_coords(index=2)
    assert vc_sea["nv"] == 2
    assert vc_sea["n_model_levels"] is None
    assert vc_sea["ak"] is None
    assert vc_sea["bk"] is None


def test_filter_by_keys_pvpresent_and_uuid_formats(tmp_path) -> None:
    uuid_hex = "0102030405060708090a0b0c0d0e0f10"
    uuid_hyph = "01020304-0506-0708-090a-0b0c0d0e0f10"
    uuid_upper = "01020304-0506-0708-090A-0B0C0D0E0F10"

    gv_msg = _make_regular_ll_base(
        type_of_level="generalVertical",
        level=7.0,
        nlev=90.0,
        number_of_vgrid_used=3.0,
        uuid_of_vgrid=uuid_hyph,
    )
    hyb_msg = _make_regular_ll_base(
        type_of_level="hybrid",
        level=1.0,
        pv=[0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0],
    )
    blob = gv_msg + hyb_msg
    fpath = tmp_path / "gv_hyb.grib2"
    fpath.write_bytes(blob)

    f0 = gribx.GribIndex.from_bytes(blob, filter_by_keys={"PVPresent": 0})
    assert [m["typeOfLevel"] for m in f0.metadata()] == ["generalVertical"]

    f1 = gribx.GribIndex.from_bytes(blob, filter_by_keys={"PVPresent": 1})
    assert [m["typeOfLevel"] for m in f1.metadata()] == ["hybrid"]

    fl_all = gribx.FieldList.from_bytes(blob)
    assert [f.metadata("typeOfLevel") for f in fl_all.sel(PVPresent=0)] == ["generalVertical"]
    assert [f.metadata("typeOfLevel") for f in fl_all.sel(PVPresent=1)] == ["hybrid"]

    for q in (uuid_hex, uuid_hyph, uuid_upper):
        fu = gribx.GribIndex.from_bytes(blob, filter_by_keys={"uuidOfVGrid": q})
        assert len(fu.metadata()) == 1
        assert fu.metadata()[0]["uuidOfVGrid"] == uuid_hex

        ds_u = gribx.open_file(str(fpath), filter_by_keys={"uuidOfVGrid": q})
        assert ds_u.vertical_coords()["uuidOfVGrid"] == uuid_hex
        assert ds_u.vertical_coords()["nlev"] == 90.0

        fl_sel = fl_all.sel(uuidOfVGrid=q)
        assert len(fl_sel) == 1
        assert fl_sel[0].metadata("uuidOfVGrid") == uuid_hex

    assert len(gribx.GribIndex.from_bytes(blob, filter_by_keys={"nlev": 90}).metadata()) == 1
    assert len(gribx.GribIndex.from_bytes(blob, filter_by_keys={"nlev": 90.0}).metadata()) == 1
    assert (
        len(gribx.GribIndex.from_bytes(blob, filter_by_keys={"numberOfVGridUsed": 3}).metadata())
        == 1
    )


def test_encode_and_template_patching_level_150_and_surface_nv_cleanup() -> None:
    vals = np.linspace(250.0, 280.0, 12, dtype=np.float64)
    uuid_hex = "112233445566778899aabbccddeeff00"

    # Reject invalid combinations
    with pytest.raises(ValueError, match="PVPresent=0"):
        _make_regular_ll_base(type_of_level="generalVertical", level=1.0, pv=[1.0, 2.0])
    with pytest.raises(ValueError, match="150"):
        _make_regular_ll_base(type_of_level="surface", nlev=90.0)

    # Encode generalVertical & generalVerticalLayer from scratch
    gv_raw = _make_regular_ll_base(
        type_of_level="generalVertical",
        level=12.0,
        nlev=90.0,
        number_of_vgrid_used=4.0,
        uuid_of_vgrid=uuid_hex,
    )
    gv_secs = _extract_grib2_sections(gv_raw)
    assert len(gv_secs[4]) == 58
    assert struct.unpack(">H", gv_secs[4][5:7])[0] == 6
    assert gv_secs[4][22] == 150

    gv_layer_raw = gribx.encode_grib2(
        vals,
        centre="edzw",
        shortName="t",
        typeOfLevel="generalVerticalLayer",
        topLevel=5.0,
        bottomLevel=6.0,
        nlev=90.0,
        numberOfVGridUsed=4.0,
        uuidOfVGrid=uuid_hex,
        gridType="regular_ll",
        Ni=4,
        Nj=3,
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=15.0,
        iDirectionIncrementInDegrees=5.0,
        jDirectionIncrementInDegrees=5.0,
        packing="simple",
        bits_per_value=16,
    )
    gv_layer_meta = gribx.GribIndex.from_bytes(gv_layer_raw).meta_one(0)
    assert gv_layer_meta["typeOfLevel"] == "generalVerticalLayer"
    assert gv_layer_meta["topLevel"] == 5.0
    assert gv_layer_meta["bottomLevel"] == 6.0
    assert gv_layer_meta["uuidOfVGrid"] == uuid_hex

    # Patch generalVertical -> surface: clears NV=0 and strips 24 trailing bytes
    sfc_from_gv = gribx.encode_grib2(vals, template=gv_raw, typeOfLevel="surface", level=0)
    s4_from_gv = _extract_grib2_sections(sfc_from_gv)[4]
    assert len(s4_from_gv) == 34
    assert struct.unpack(">H", s4_from_gv[5:7])[0] == 0
    assert s4_from_gv[22] == 1
    m_from_gv = gribx.GribIndex.from_bytes(sfc_from_gv, read_pv=True).meta_one(0)
    assert m_from_gv["typeOfLevel"] == "surface"
    assert m_from_gv["PVPresent"] == 0
    assert "pv" not in m_from_gv
    assert "nlev" not in m_from_gv

    # Patch hybrid (NV=6) -> surface: clears NV=0 and strips 24 trailing bytes
    hyb_raw = _make_regular_ll_base(
        type_of_level="hybrid",
        level=2.0,
        pv=[0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0],
    )
    sfc_from_hyb = gribx.encode_grib2(vals, template=hyb_raw, typeOfLevel="surface", level=0)
    s4_from_hyb = _extract_grib2_sections(sfc_from_hyb)[4]
    assert len(s4_from_hyb) == 34
    assert struct.unpack(">H", s4_from_hyb[5:7])[0] == 0
    assert s4_from_hyb[22] == 1

    # Also test key_overrides patching surface -> generalVertical
    gv_from_sfc = gribx.encode_grib2_message(
        vals,
        template=sfc_from_gv,
        key_overrides={
            "typeOfLevel": "generalVertical",
            "level": 3.0,
            "nlev": 60.0,
            "numberOfVGridUsed": 1.0,
            "uuidOfVGrid": uuid_hex,
        },
    )
    m_gv2 = gribx.GribIndex.from_bytes(gv_from_sfc).meta_one(0)
    assert m_gv2["typeOfLevel"] == "generalVertical"
    assert m_gv2["PVPresent"] == 0
    assert m_gv2["nlev"] == 60.0
    assert m_gv2["numberOfVGridUsed"] == 1.0
    assert m_gv2["uuidOfVGrid"] == uuid_hex

    # Malformed short Section 4 (NV=6 declared, trailing 24B omitted) must not misparse PDT bytes
    # and must raise InvalidTemplate when patching surface/generalVertical.
    sfc_raw = _make_regular_ll_base(type_of_level="surface")
    malformed_pdt0 = _patch_surface_and_tail(sfc_raw, 150, 255, 6, b"")
    m_bad = gribx.GribIndex.from_bytes(malformed_pdt0, read_pv=True).meta_one(0)
    assert m_bad["PVPresent"] == 0
    assert "pv" not in m_bad
    assert "nlev" not in m_bad
    assert "uuidOfVGrid" not in m_bad
    with pytest.raises(ValueError, match="truncated"):
        gribx.encode_grib2(vals, template=malformed_pdt0, typeOfLevel="surface", level=0)


def test_eccodes_differential_parity_general_vertical() -> None:
    eccodes = pytest.importorskip("eccodes")

    uuid_hex = "0102030405060708090a0b0c0d0e0f10"
    # 1. ecCodes -> gribx
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "typeOfLevel", "generalVertical")
        eccodes.codes_set(gid, "level", 14)
        eccodes.codes_set(gid, "nlev", 90.0)
        eccodes.codes_set(gid, "numberOfVGridUsed", 2.0)
        eccodes.codes_set(gid, "uuidOfVGrid", uuid_hex)
        ec_buf = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    idx = gribx.GribIndex.from_bytes(ec_buf, read_pv=True)
    m = idx.meta_one(0)
    assert m["typeOfLevel"] == "generalVertical"
    assert m["level"] == 14.0
    assert m["NV"] == 6
    assert m["PVPresent"] == 0
    assert "pv" not in m
    assert m["nlev"] == 90.0
    assert m["numberOfVGridUsed"] == 2.0
    assert m["uuidOfVGrid"] == uuid_hex

    # 2. gribx -> ecCodes
    gx_buf = _make_regular_ll_base(
        type_of_level="generalVertical",
        level=25.0,
        nlev=120.0,
        number_of_vgrid_used=5.0,
        uuid_of_vgrid="aabbccddeeff00112233445566778899",
    )
    gid2 = eccodes.codes_new_from_message(gx_buf)
    try:
        assert eccodes.codes_get(gid2, "typeOfLevel") == "generalVertical"
        assert eccodes.codes_get(gid2, "level") == 25
        assert eccodes.codes_get(gid2, "NV") == 6
        assert eccodes.codes_get(gid2, "PVPresent") == 0
        assert eccodes.codes_get(gid2, "nlev") == 120.0
        assert eccodes.codes_get(gid2, "numberOfVGridUsed") == 5.0
        assert eccodes.codes_get(gid2, "uuidOfVGrid") == "aabbccddeeff00112233445566778899"
        with pytest.raises(eccodes.KeyValueNotFoundError):
            eccodes.codes_get_array(gid2, "pv")
    finally:
        eccodes.codes_release(gid2)


def test_coord_attrs_has_general_vertical_and_hybrid_height() -> None:
    assert "generalVertical" in COORD_ATTRS
    assert "generalVerticalLayer" in COORD_ATTRS
    assert "hybridHeight" in COORD_ATTRS
    assert COORD_ATTRS["generalVertical"]["units"] == "1"
    assert COORD_ATTRS["hybridHeight"]["standard_name"] == "atmosphere_hybrid_height_coordinate"
