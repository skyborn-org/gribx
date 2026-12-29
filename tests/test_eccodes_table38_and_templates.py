"""Tests for Table 38 PDTs, Section 1 calendar, NCEP 3.32769, unstructured grid names, and catalog/filter keys."""

from __future__ import annotations

import pathlib
import struct
import sys

import pytest

import gribx

sys.dont_write_bytecode = True


def _eccodes_api_tuple(eccodes_mod: object) -> tuple[int, int, int]:
    raw = eccodes_mod.codes_get_api_version()
    if isinstance(raw, int):
        return (raw // 10000, (raw // 100) % 100, raw % 100)
    parts = [int(p) for p in str(raw).strip().split(".")[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _grib_signed(val: int, bits: int) -> int:
    if val < 0:
        return (1 << (bits - 1)) | abs(val)
    return val


def _assemble_grib2(
    s1: bytes,
    s3: bytes,
    s4: bytes,
    *,
    num_points: int = 4,
) -> bytes:
    s5 = struct.pack(">IBIHfHHBB", 21, 5, num_points, 0, 0.0, 0, 0, 0, 0)
    s6 = b"\x00\x00\x00\x06\x06\xff"
    s7 = b"\x00\x00\x00\x05\x07"
    total = 16 + len(s1) + len(s3) + len(s4) + len(s5) + len(s6) + len(s7) + 4
    s0 = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total)
    return s0 + s1 + s3 + s4 + s5 + s6 + s7 + b"7777"


def _make_sec1(
    *,
    centre: int = 98,
    tables_version: int = 38,
    calendar_tail: bytes = b"",
) -> bytes:
    body = struct.pack(
        ">BHHBBBHBBBBBBB",
        1,
        centre,
        0,
        tables_version,
        0,
        1,
        2025,
        3,
        15,
        12,
        0,
        0,
        0,
        1,
    )
    sec1_len = 4 + len(body) + len(calendar_tail)
    return struct.pack(">I", sec1_len) + body + calendar_tail


def _make_regular_sec3(ni: int = 2, nj: int = 2) -> bytes:
    s3 = bytearray(72)
    struct.pack_into(">IBBIB", s3, 0, 72, 3, 0, ni * nj, 0)
    struct.pack_into(">HB", s3, 12, 0, 6)
    struct.pack_into(">II", s3, 30, ni, nj)
    struct.pack_into(">iiBiiII", s3, 46, 0, 0, 0x30, 1_000_000, 1_000_000, 1_000_000, 1_000_000)
    s3[71] = 0x40
    return bytes(s3)


def _make_unstructured_sec3(
    grid_used: int = 5,
    grid_ref: int = 1,
    uuid_bytes: bytes = bytes.fromhex("0123456789abcdef0123456789abcdef"),
) -> bytes:
    s3 = bytearray(35)
    struct.pack_into(">IBBIB", s3, 0, 35, 3, 0, 4, 0)
    struct.pack_into(">HB", s3, 12, 101, 6)
    s3[15] = (grid_used >> 16) & 0xFF
    s3[16] = (grid_used >> 8) & 0xFF
    s3[17] = grid_used & 0xFF
    s3[18] = grid_ref & 0xFF
    s3[19:35] = uuid_bytes
    return bytes(s3)


def _make_ncep_32769_sec3(
    *,
    ni: int = 4,
    nj: int = 3,
    num_points: int = 12,
    lat1_micro: int = -15_000_000,
    lon1_micro: int = -20_000_000,
    centre_lat_micro: int = 38_000_000,
    centre_lon_micro: int = 260_000_000,
    di_micro: int = 125_000,
    dj_micro: int = 125_000,
    scan: int = 0x40,
    basic_angle: int = 0,
    subdiv: int = 0xFFFF_FFFF,
    last_lat_micro: int | None = -30_000_000,
    last_lon_micro: int | None = 40_000_000,
) -> bytes:
    s3 = bytearray(80)
    struct.pack_into(">IBBIB", s3, 0, 80, 3, 0, num_points, 0)
    struct.pack_into(">HB", s3, 12, 32769, 6)
    struct.pack_into(">IIII", s3, 30, ni, nj, basic_angle, subdiv)
    struct.pack_into(
        ">IIBIIIIB",
        s3,
        46,
        _grib_signed(lat1_micro, 32),
        _grib_signed(lon1_micro, 32),
        0x30,
        _grib_signed(centre_lat_micro, 32),
        _grib_signed(centre_lon_micro, 32),
        di_micro,
        dj_micro,
        scan,
    )
    raw_last_lat = 0xFFFF_FFFF if last_lat_micro is None else _grib_signed(last_lat_micro, 32)
    raw_last_lon = 0xFFFF_FFFF if last_lon_micro is None else (last_lon_micro & 0xFFFF_FFFF)
    struct.pack_into(">II", s3, 72, raw_last_lat, raw_last_lon)
    return bytes(s3)


def _make_pdt_sec4(pdt: int, body_len: int, patches: dict[int, bytes] | None = None, nv: int = 0) -> bytes:
    sec4_len = 9 + body_len + nv * 4
    s4 = bytearray(sec4_len)
    struct.pack_into(">IBHH", s4, 0, sec4_len, 4, nv, pdt)
    if patches:
        for off, raw in patches.items():
            s4[off : off + len(raw)] = raw
    return bytes(s4)


def test_registry_version_and_unstructured_grid_names():
    info = gribx.registry_info()
    assert info["eccodes_version"] == "2.51.0"

    msg_ecmf = _assemble_grib2(_make_sec1(centre=98), _make_unstructured_sec3(5, 1), _make_pdt_sec4(0, 25))
    meta = gribx.GribIndex.from_bytes(msg_ecmf).meta_one(0)
    assert meta["unstructuredGridType"] == "eORCA1"
    assert meta["unstructuredGridSubtype"] == "T"
    assert meta["gridName"] == "eORCA1_T"

    msg_undef = _assemble_grib2(_make_sec1(centre=98), _make_unstructured_sec3(0, 0), _make_pdt_sec4(0, 25))
    meta_undef = gribx.GribIndex.from_bytes(msg_undef).meta_one(0)
    assert meta_undef["gridName"] == "undefined"

    msg_other = _assemble_grib2(_make_sec1(centre=78), _make_unstructured_sec3(5, 1), _make_pdt_sec4(0, 25))
    meta_other = gribx.GribIndex.from_bytes(msg_other).meta_one(0)
    assert "gridName" not in meta_other


def test_section1_calendar_templates_and_ncep_32769():
    for tmpl, tail, exp_cal, exp_off in [
        (0, struct.pack(">HB", 0, 4), 4, None),
        (1, struct.pack(">HH", 1, _grib_signed(-25, 16)), None, -25),
        (2, struct.pack(">HBH", 2, 3, _grib_signed(-125, 16)), 3, -125),
    ]:
        msg = _assemble_grib2(_make_sec1(calendar_tail=tail), _make_regular_sec3(), _make_pdt_sec4(0, 25))
        meta = gribx.GribIndex.from_bytes(msg).meta_one(0)
        assert meta["calendarIdPresent"] == 1
        assert meta["calendarIdentificationTemplateNumber"] == tmpl
        assert meta.get("typeOfCalendar") == exp_cal
        assert meta.get("paleontologicalOffset") == exp_off

    msg_ncep = _assemble_grib2(
        _make_sec1(centre=7), _make_ncep_32769_sec3(), _make_pdt_sec4(0, 25), num_points=12
    )
    idx_ncep = gribx.GribIndex.from_bytes(msg_ncep)
    meta_ncep = idx_ncep.meta_one(0)
    assert meta_ncep["gridType"] == "ncep_32769"
    assert meta_ncep["centreLatitudeInDegrees"] == pytest.approx(38.0)
    assert meta_ncep["centreLongitudeInDegrees"] == pytest.approx(260.0)
    assert meta_ncep["Di"] == 125_000
    assert meta_ncep["Dj"] == 125_000
    assert meta_ncep["latitudeOfGridPoints"] == -30_000_000
    assert meta_ncep["longitudeOfGridPoints"] == 40_000_000
    spec_ncep = idx_ncep.grid_spec(0)
    assert spec_ncep["scanning_mode"] == 0x40
    assert spec_ncep["staggered"] is False
    coords_ncep = idx_ncep.grid_coordinates(0)
    assert coords_ncep["kind"] == "regular_2d"
    assert coords_ncep["latitudes"].shape == (3, 4)

    # Reduced B-grid stagger (scan=0x4F) and unequal-row stagger (scan=0x49)
    msg_red_b = _assemble_grib2(
        _make_sec1(centre=7),
        _make_ncep_32769_sec3(num_points=0, scan=0x4F, last_lat_micro=None, last_lon_micro=None),
        _make_pdt_sec4(0, 25),
        num_points=6,
    )
    idx_red_b = gribx.GribIndex.from_bytes(msg_red_b)
    assert idx_red_b.grid_spec(0)["staggered"] is True
    coords_red_b = idx_red_b.grid_coordinates(0)
    assert coords_red_b["kind"] == "regular_2d"
    assert coords_red_b["latitudes"].shape == (2, 3)

    msg_uneq = _assemble_grib2(
        _make_sec1(centre=7),
        _make_ncep_32769_sec3(num_points=0, scan=0x49, last_lat_micro=None, last_lon_micro=None),
        _make_pdt_sec4(0, 25),
        num_points=10,
    )
    coords_uneq = gribx.GribIndex.from_bytes(msg_uneq).grid_coordinates(0)
    assert coords_uneq["kind"] == "reduced_1d"
    assert coords_uneq["latitudes"].shape == (10,)

    # Missing paleontologicalOffset (0xFFFF) must stay absent
    msg_cal_miss = _assemble_grib2(
        _make_sec1(calendar_tail=struct.pack(">HBH", 2, 3, 0xFFFF)),
        _make_regular_sec3(),
        _make_pdt_sec4(0, 25),
    )
    meta_cal_miss = gribx.GribIndex.from_bytes(msg_cal_miss).meta_one(0)
    assert meta_cal_miss["calendarIdPresent"] == 1
    assert "paleontologicalOffset" not in meta_cal_miss


def test_table38_pdts_leps_mutation_and_unsupported_observability(tmp_path: pathlib.Path):
    # PDT 4.117 (large ensemble 4-byte number & totalNumber)
    s4_117 = _make_pdt_sec4(
        117,
        34,
        patches={
            11: bytes([1]),
            15: bytes([1]),
            22: bytes([100]),
            28: bytes([255]),
            34: bytes([3]),
            35: struct.pack(">II", 312, 600),
        },
    )
    msg_117 = _assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_117)
    meta_117 = gribx.GribIndex.from_bytes(msg_117).meta_one(0)
    assert meta_117["pdtSupported"] is True
    assert meta_117["shortName"] == "t"
    assert meta_117["number"] == 312
    assert meta_117["totalNumber"] == 600

    src = tmp_path / "leps117.grib2"
    dst = tmp_path / "leps117_mut.grib2"
    src.write_bytes(msg_117)
    gribx.filter_grib(src, rules=f'set number = 420; set totalNumber = 777; write "{dst}";')
    meta_mut = gribx.GribIndex.open(str(dst)).meta_one(0)
    assert meta_mut["number"] == 420
    assert meta_mut["totalNumber"] == 777

    # PDT 4.143 (random field + 4-byte ensemble) & 4.213 (chem postproc LEPS stat)
    s4_143 = _make_pdt_sec4(
        143,
        52,
        patches={
            11: bytes([1]),
            15: bytes([1]),
            22: struct.pack(">HH", 17, 64),
            40: bytes([1]),
            53: struct.pack(">II", 500, 1000),
        },
    )
    meta_143 = gribx.GribIndex.from_bytes(
        _assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_143)
    ).meta_one(0)
    assert meta_143["pdtSupported"] is True
    assert meta_143["number"] == 500
    assert meta_143["totalNumber"] == 1000

    s4_213 = _make_pdt_sec4(
        213,
        65,
        patches={
            11: struct.pack(">HHHB", 5, 1, 98, 2),
            18: bytes([1]),
            22: bytes([1]),
            29: bytes([100]),
            41: bytes([3]),
            42: struct.pack(">II", 260, 520),
            50: struct.pack(">HBBBBBBIBBBIBI", 2025, 3, 15, 18, 0, 0, 1, 0, 1, 2, 1, 6, 0xFF, 0),
        },
    )
    meta_213 = gribx.GribIndex.from_bytes(
        _assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_213)
    ).meta_one(0)
    assert meta_213["pdtSupported"] is True
    assert meta_213["number"] == 260
    assert meta_213["totalNumber"] == 520

    # Unsupported PDT preserves silent "unknown" fallback while flagging pdtSupported=False
    msg_unk = _assemble_grib2(
        _make_sec1(),
        _make_regular_sec3(),
        _make_pdt_sec4(9999, 25, patches={9: bytes([255]), 10: bytes([255])}),
    )
    meta_unk = gribx.GribIndex.from_bytes(msg_unk).meta_one(0)
    assert meta_unk["pdtSupported"] is False
    assert meta_unk["shortName"] == "unknown"
    assert meta_unk["typeOfLevel"] == "unknown"

    # PDT 4.141 truncated 37-byte message must fail filter_grib layout check, while 39-byte succeeds
    s4_141_trunc = _make_pdt_sec4(141, 28, patches={30: struct.pack(">HBBBBB", 2025, 6, 15, 0, 0, 0)})
    trunc_141_path = tmp_path / "trunc141.grib2"
    trunc_141_path.write_bytes(_assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_141_trunc))
    with pytest.raises(Exception, match="truncated Section 4 for PDT 4.141"):
        gribx.filter_grib(trunc_141_path, rules=f'set startStep = 6; write "{tmp_path / "out141.grib2"}";')

    s4_141_ok = _make_pdt_sec4(141, 30, patches={30: struct.pack(">HBBBBB", 2025, 6, 15, 0, 0, 0)})
    ok_141_path = tmp_path / "ok141.grib2"
    ok_141_path.write_bytes(_assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_141_ok))
    gribx.filter_grib(ok_141_path, rules=f'set startStep = 6; write "{tmp_path / "out141_ok.grib2"}";')
    meta_141 = gribx.GribIndex.open(str(tmp_path / "out141_ok.grib2")).meta_one(0)
    assert meta_141["YearOfModelVersion"] == 2025
    assert meta_141["startStep"] == 6


def test_filter_and_catalog_grid_and_vertical_keys(tmp_path: pathlib.Path):
    h_uuid = "0123456789abcdef0123456789abcdef"
    v_uuid = "fedcba9876543210fedcba9876543210"
    pv_tail = struct.pack(">ff", 90.0, 2.0) + bytes.fromhex(v_uuid)
    s4_genvert = _make_pdt_sec4(
        0,
        25,
        patches={
            11: bytes([1]),
            15: bytes([1]),
            22: bytes([150]),
            28: bytes([255]),
            34: pv_tail,
        },
        nv=6,
    )
    msg_gv = _assemble_grib2(
        _make_sec1(),
        _make_unstructured_sec3(5, 1, bytes.fromhex(h_uuid)),
        s4_genvert,
    )
    s4_reg = _make_pdt_sec4(0, 25, patches={11: bytes([1]), 15: bytes([1]), 22: bytes([1]), 28: bytes([255])})
    msg_reg = _assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_reg)

    grib_dir = tmp_path / "data"
    grib_dir.mkdir()
    (grib_dir / "a.grib2").write_bytes(msg_gv)
    (grib_dir / "b.grib2").write_bytes(msg_reg)

    filtered = gribx.GribIndex.open(
        str(grib_dir / "a.grib2"),
        filter_by_keys={
            "uuidOfHGrid": h_uuid,
            "numberOfGridUsed": 5,
            "numberOfGridInReference": 1,
            "PVPresent": 0,
            "nlev": 90,
            "uuidOfVGrid": v_uuid,
        },
    )
    assert len(filtered) == 1

    with gribx.GribCatalog.build(grib_dir, tmp_path / "cat.sqlite") as cat:
        hits = cat.query(
            uuidOfHGrid=h_uuid,
            numberOfGridUsed=5,
            numberOfGridInReference=1,
            PVPresent=0,
            nlev=90,
            uuidOfVGrid=v_uuid,
        )
        assert len(hits) == 1
        assert hits[0]["bottomLevel"] == 0
        assert hits[0]["uuidOfHGrid"] == h_uuid
        assert hits[0]["numberOfGridUsed"] == 5
        assert hits[0]["numberOfGridInReference"] == 1
        assert hits[0]["PVPresent"] == 0
        assert hits[0]["nlev"] == 90
        assert hits[0]["uuidOfVGrid"] == v_uuid

    # Schema v1 SQLite backward-compatibility when opened with readonly=True
    import sqlite3

    v1_db = tmp_path / "v1_legacy.sqlite"
    with gribx.GribCatalog.build(grib_dir, v1_db):
        pass
    conn = sqlite3.connect(str(v1_db))
    try:
        conn.executescript(
            """
            CREATE TABLE messages_v1 AS SELECT
                id, file_id, msg_index, sub_index, msg_offset, msg_len, edition, centre,
                param_id, short_name, name, units, cf_var_name, data_date, data_time,
                validity_date, validity_time, step_type, step_units, start_step, end_step,
                step_num, type_of_level, level, data_type, grid_type, md5_grid_section,
                packing_type, bits_per_value, number_of_points, ni, nj, number, total_number,
                jump_info_json
            FROM messages;
            DROP TABLE messages;
            ALTER TABLE messages_v1 RENAME TO messages;
            UPDATE catalog_meta SET value = '1' WHERE key = 'schema_version';
            """
        )
        conn.commit()
    finally:
        conn.close()

    with gribx.GribCatalog.open(v1_db, readonly=True) as ro_v1:
        rows_all = ro_v1.query_rows()
        assert len(rows_all) == 2
        assert rows_all[0]["uuidOfHGrid"] is None
        assert rows_all[0]["PVPresent"] == 0
        assert ro_v1.query_rows(PVPresent=0)
        assert ro_v1.query_rows(uuidOfHGrid=h_uuid) == []
        assert ro_v1.count() == 2
        assert ro_v1.count(PVPresent=0) == 2
        assert ro_v1.count(uuidOfHGrid=h_uuid) == 0
        assert ro_v1.query_rows(order_by="bottomLevel")


def test_live_eccodes_251_table38_and_grid_parity():
    eccodes = pytest.importorskip("eccodes")
    if _eccodes_api_tuple(eccodes) < (2, 51, 0):
        pytest.skip("requires ecCodes >= 2.51.0")

    # 1. Unstructured gridName / unstructuredGridType / unstructuredGridSubtype
    msg_unstr = _assemble_grib2(_make_sec1(centre=98), _make_unstructured_sec3(5, 1), _make_pdt_sec4(0, 25))
    h_unstr = eccodes.codes_new_from_message(msg_unstr)
    try:
        exp_type = eccodes.codes_get(h_unstr, "unstructuredGridType")
        exp_sub = eccodes.codes_get(h_unstr, "unstructuredGridSubtype")
        exp_name = eccodes.codes_get(h_unstr, "gridName")
    finally:
        eccodes.codes_release(h_unstr)
    act_unstr = gribx.GribIndex.from_bytes(msg_unstr).meta_one(0)
    assert act_unstr["unstructuredGridType"] == exp_type
    assert act_unstr["unstructuredGridSubtype"] == exp_sub
    assert act_unstr["gridName"] == exp_name

    # 2. Section 1 calendar template 2
    msg_cal = _assemble_grib2(
        _make_sec1(calendar_tail=struct.pack(">HBH", 2, 3, _grib_signed(-125, 16))),
        _make_regular_sec3(),
        _make_pdt_sec4(0, 25),
    )
    h_cal = eccodes.codes_new_from_message(msg_cal)
    try:
        exp_cal_tmpl = int(eccodes.codes_get(h_cal, "calendarIdentificationTemplateNumber"))
        exp_cal_type = int(eccodes.codes_get(h_cal, "typeOfCalendar"))
        exp_cal_off = int(eccodes.codes_get(h_cal, "paleontologicalOffset"))
    finally:
        eccodes.codes_release(h_cal)
    act_cal = gribx.GribIndex.from_bytes(msg_cal).meta_one(0)
    assert act_cal["calendarIdentificationTemplateNumber"] == exp_cal_tmpl
    assert act_cal["typeOfCalendar"] == exp_cal_type
    assert act_cal["paleontologicalOffset"] == exp_cal_off

    # 3. NCEP 3.32769
    msg_ncep = _assemble_grib2(
        _make_sec1(centre=7), _make_ncep_32769_sec3(), _make_pdt_sec4(0, 25), num_points=12
    )
    h_ncep = eccodes.codes_new_from_message(msg_ncep)
    try:
        exp_gt = eccodes.codes_get(h_ncep, "gridType")
        exp_clat = eccodes.codes_get(h_ncep, "centreLatitudeInDegrees")
        exp_clon = eccodes.codes_get(h_ncep, "centreLongitudeInDegrees")
        exp_di = eccodes.codes_get(h_ncep, "Di")
        exp_dj = eccodes.codes_get(h_ncep, "Dj")
    finally:
        eccodes.codes_release(h_ncep)
    act_ncep = gribx.GribIndex.from_bytes(msg_ncep).meta_one(0)
    assert act_ncep["gridType"] == exp_gt
    assert act_ncep["centreLatitudeInDegrees"] == pytest.approx(exp_clat)
    assert act_ncep["centreLongitudeInDegrees"] == pytest.approx(exp_clon)
    assert act_ncep["Di"] == exp_di
    assert act_ncep["Dj"] == exp_dj

    # 4. PDT 4.117 & 4.213 parity (Table 38)
    s4_117 = _make_pdt_sec4(
        117,
        34,
        patches={
            11: bytes([1]),
            15: bytes([1]),
            22: bytes([100]),
            28: bytes([255]),
            34: bytes([3]),
            35: struct.pack(">II", 312, 600),
        },
    )
    msg_117 = _assemble_grib2(_make_sec1(), _make_regular_sec3(), s4_117)
    h_117 = eccodes.codes_new_from_message(msg_117)
    try:
        exp_117_sn = eccodes.codes_get(h_117, "shortName")
        exp_117_num = eccodes.codes_get(h_117, "number")
        exp_117_tot = eccodes.codes_get(h_117, "totalNumber")
    finally:
        eccodes.codes_release(h_117)
    act_117 = gribx.GribIndex.from_bytes(msg_117).meta_one(0)
    assert act_117["shortName"] == exp_117_sn
    assert act_117["number"] == exp_117_num
    assert act_117["totalNumber"] == exp_117_tot
