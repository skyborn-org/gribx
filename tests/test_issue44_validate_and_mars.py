"""Tests for Issue #44: pure-Rust gribx validate / check_grib() and MARS-style range/list queries."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True


def _build_grib1_msg(
    *,
    values_u8: bytes = b"\x00\x01\x02\x03",
    date_ymd: tuple[int, int, int] = (2024, 1, 15),
    hour: int = 12,
    level: int = 850,
    bitmap: bytes | None = None,
) -> bytes:
    y, m, d = date_ymd
    century = (y - 1) // 100 + 1
    yoc = y - (century - 1) * 100
    sec1 = bytearray(28)
    sec1[0:3] = (28).to_bytes(3, "big")
    sec1[3] = 128
    sec1[4] = 98
    sec1[5] = 1
    sec1[6] = 255
    sec1[7] = 0xC0 if bitmap is not None else 0x80
    sec1[8] = 130  # t
    sec1[9] = 100  # isobaricInhPa
    sec1[10:12] = struct.pack(">H", level)
    sec1[12] = yoc
    sec1[13] = m
    sec1[14] = d
    sec1[15] = hour
    sec1[16] = 0
    sec1[17] = 1
    sec1[24] = century

    sec2 = bytearray(32)
    sec2[0:3] = (32).to_bytes(3, "big")
    sec2[4] = 255
    sec2[5] = 0
    sec2[6:10] = struct.pack(">HH", 2, 2)
    sec2[10:13] = (10_000).to_bytes(3, "big")
    sec2[13:16] = (20_000).to_bytes(3, "big")
    sec2[16] = 0x80
    sec2[17:20] = (20_000).to_bytes(3, "big")
    sec2[20:23] = (30_000).to_bytes(3, "big")
    sec2[23:27] = struct.pack(">HH", 10_000, 10_000)
    sec2[27] = 0x40

    sec3 = b""
    if bitmap is not None:
        s3_len = 6 + len(bitmap)
        sec3 = s3_len.to_bytes(3, "big") + bytes([4, 0, 0]) + bitmap

    sec4_len = 11 + len(values_u8)
    sec4 = bytearray(sec4_len)
    sec4[0:3] = sec4_len.to_bytes(3, "big")
    sec4[3] = 0x00
    sec4[4:6] = struct.pack(">H", 0)
    sec4[6:10] = bytes.fromhex("42640000")
    sec4[10] = 8
    sec4[11:] = values_u8

    total_len = 8 + len(sec1) + len(sec2) + len(sec3) + len(sec4) + 4
    hdr = b"GRIB" + total_len.to_bytes(3, "big") + bytes([1])
    return hdr + bytes(sec1) + bytes(sec2) + sec3 + bytes(sec4) + b"7777"


def _build_grib2_parts(
    *,
    date_ymd: tuple[int, int, int] = (2024, 1, 15),
    hour: int = 0,
    step_hours: int = 0,
    cat: int = 0,
    num: int = 0,
    surface_type: int = 100,
    level_scaled: int = 50_000,
    ni: int = 2,
    nj: int = 2,
    sec6_override: bytes | None = None,
    sec7_payload: bytes | None = None,
    bpv: int = 16,
) -> tuple[bytes, bytes, bytes, bytes, bytes, bytes]:
    y, m, d = date_ymd
    sec1 = bytearray(21)
    sec1[0:4] = struct.pack(">I", 21)
    sec1[4] = 1
    sec1[5:7] = struct.pack(">H", 98)
    sec1[9] = 35
    sec1[10] = 1
    sec1[11] = 1
    sec1[12:14] = struct.pack(">H", y)
    sec1[14] = m
    sec1[15] = d
    sec1[16] = hour
    sec1[20] = 1

    n_pts = ni * nj
    sec3 = bytearray(72)
    sec3[0:4] = struct.pack(">I", 72)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", n_pts)
    sec3[30:34] = struct.pack(">I", ni)
    sec3[34:38] = struct.pack(">I", nj)
    sec3[46:50] = struct.pack(">i", 0)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x30
    sec3[55:59] = struct.pack(">i", 1_000_000)
    sec3[59:63] = struct.pack(">i", 1_000_000)
    sec3[63:67] = struct.pack(">I", 1_000_000)
    sec3[67:71] = struct.pack(">I", 1_000_000)
    sec3[71] = 0x40

    sec4 = bytearray(34)
    sec4[0:4] = struct.pack(">I", 34)
    sec4[4] = 4
    sec4[9] = cat
    sec4[10] = num
    sec4[11] = 2
    sec4[17] = 1  # hours
    sec4[18:22] = struct.pack(">I", step_hours)
    sec4[22] = surface_type
    sec4[23] = 0
    sec4[24:28] = struct.pack(">I", level_scaled)
    sec4[28] = 255

    n_coded = n_pts
    sec5_tail = struct.pack(">fhhBB", 250.0, 0, 0, bpv, 0)
    sec5 = struct.pack(">IBIH", 11 + len(sec5_tail), 5, n_coded, 0) + sec5_tail
    sec6 = sec6_override if sec6_override is not None else struct.pack(">IBB", 6, 6, 255)
    if sec7_payload is None:
        need_bytes = (n_coded * bpv + 7) // 8
        sec7_payload = bytes(i % 251 for i in range(need_bytes))
    sec7 = struct.pack(">IB", 5 + len(sec7_payload), 7) + sec7_payload
    return bytes(sec1), bytes(sec3), bytes(sec4), sec5, sec6, sec7


def _wrap_grib2(sections: list[bytes], *, end_marker: bytes = b"7777") -> bytes:
    body = b"".join(sections)
    total_len = 16 + len(body) + len(end_marker)
    hdr = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    return hdr + body + end_marker


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *args],
        capture_output=True,
        text=True,
        timeout=15,
        env=env,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. check_grib() & gribx validate tests
# ---------------------------------------------------------------------------


def test_validate_valid_files_dirs_globs_and_bytes(tmp_path: Path) -> None:
    g1 = _build_grib1_msg(bitmap=b"\xf0")
    s1, s3, s4, s5, s6, s7 = _build_grib2_parts()
    g2 = _wrap_grib2([s1, s3, s4, s5, s6, s7])
    # Multi-submessage GRIB2 with bitmap + reused bitmap (254)
    _, _, s4_b, s5_b, _, s7_b = _build_grib2_parts(cat=2, num=2, level_scaled=85_000)
    s6_bmp = struct.pack(">IBB", 7, 6, 0) + b"\xf0"
    s6_reuse = struct.pack(">IBB", 6, 6, 254)
    g2_multi = _wrap_grib2([s1, s3, s4, s5, s6_bmp, s7, s4_b, s5_b, s6_reuse, s7_b])

    d = tmp_path / "corpus"
    sub = d / "nested"
    sub.mkdir(parents=True)
    f1 = d / "a.grib1"
    f2 = d / "b.grib2"
    f3 = sub / "c.grib2"
    f1.write_bytes(g1)
    f2.write_bytes(g2 + g2_multi)
    f3.write_bytes(g2_multi)

    r1 = gribx.check_grib(f1, strict=True)
    assert isinstance(r1, dict)
    assert r1 == {"valid": True, "file": str(f1), "message_count": 1, "issues": []}

    r2 = gribx.check_grib(f2, strict=True)
    assert r2["valid"] is True
    assert r2["message_count"] == 2
    assert r2["issues"] == []

    # Directory & recursive glob return list of diagnostics
    r_dir = gribx.check_grib(d)
    assert isinstance(r_dir, list)
    assert len(r_dir) == 3
    assert all(item["valid"] is True for item in r_dir)

    r_glob = gribx.check_grib(str(d / "**" / "*.grib2"))
    assert isinstance(r_glob, list)
    assert len(r_glob) == 2
    assert all(item["valid"] is True for item in r_glob)

    # In-memory bytes
    r_bytes = gribx.check_grib(g2, strict=True)
    assert r_bytes["valid"] is True
    assert r_bytes["message_count"] == 1

    # CLI valid single file + directory
    res_ok = _run_cli("validate", str(f2), "--strict", "--json")
    assert res_ok.returncode == 0
    parsed = json.loads(res_ok.stdout)
    assert parsed["valid"] is True
    assert parsed["message_count"] == 2

    res_dir = _run_cli("validate", str(d), "--json")
    assert res_dir.returncode == 0
    assert len(json.loads(res_dir.stdout)) == 3


def test_validate_detects_all_structural_corruptions(tmp_path: Path) -> None:
    s1, s3, s4, s5, s6, s7 = _build_grib2_parts()
    valid_g2 = _wrap_grib2([s1, s3, s4, s5, s6, s7])

    # 1. Empty file
    empty_f = tmp_path / "empty.grib2"
    empty_f.write_bytes(b"")
    rep_empty = gribx.check_grib(empty_f)
    assert rep_empty["valid"] is False
    assert rep_empty["issues"][0]["code"] == "EMPTY_FILE"

    # 2. Truncated message (cut off last 3 bytes)
    trunc_f = tmp_path / "truncated.grib2"
    trunc_f.write_bytes(valid_g2[:-3])
    rep_trunc = gribx.check_grib(trunc_f)
    assert rep_trunc["valid"] is False
    assert rep_trunc["message_count"] == 1
    assert any(i["code"] == "TRUNCATED_MESSAGE" for i in rep_trunc["issues"])

    # 3. Missing trailing '7777'
    no7777_f = tmp_path / "no7777.grib2"
    no7777_f.write_bytes(_wrap_grib2([s1, s3, s4, s5, s6, s7], end_marker=b"0000"))
    rep_no7777 = gribx.check_grib(no7777_f)
    assert rep_no7777["valid"] is False
    assert any(i["code"] == "MISSING_END_MARKER" for i in rep_no7777["issues"])

    # 4. Inconsistent section length (Sec 4 header claims 500 bytes inside shorter message)
    bad_s4 = bytearray(s4)
    bad_s4[0:4] = struct.pack(">I", 500)
    bad_len_f = tmp_path / "bad_seclen.grib2"
    bad_len_f.write_bytes(_wrap_grib2([s1, s3, bytes(bad_s4), s5, s6, s7]))
    rep_bad_len = gribx.check_grib(bad_len_f)
    assert rep_bad_len["valid"] is False
    assert any(
        i["code"] == "INCONSISTENT_SECTION_LENGTH" and i["section"] == 4
        for i in rep_bad_len["issues"]
    )

    # 5. GRIB1 inconsistent Section 4 length
    g1_valid = bytearray(_build_grib1_msg())
    # Corrupt Section 4 coded length (at offset 8 + 28 + 32 = 68)
    g1_valid[68:71] = (999).to_bytes(3, "big")
    g1_bad_f = tmp_path / "bad_g1_seclen.grib1"
    g1_bad_f.write_bytes(bytes(g1_valid))
    rep_g1_bad = gribx.check_grib(g1_bad_f)
    assert rep_g1_bad["valid"] is False
    assert any(
        i["code"] == "INCONSISTENT_SECTION_LENGTH" and i["section"] == 4
        for i in rep_g1_bad["issues"]
    )

    # 6. Section 6 bitmap length vs grid point count mismatch (4x4 = 16 pts -> needs 2B, give 1B)
    s1_16, s3_16, s4_16, s5_16, _, s7_16 = _build_grib2_parts(ni=4, nj=4)
    bad_s6 = struct.pack(">IBB", 7, 6, 0) + b"\xff"  # 1 byte instead of 2 bytes
    bad_bmp_f = tmp_path / "bad_bitmap.grib2"
    bad_bmp_f.write_bytes(_wrap_grib2([s1_16, s3_16, s4_16, s5_16, bad_s6, s7_16]))
    rep_bmp = gribx.check_grib(bad_bmp_f)
    assert rep_bmp["valid"] is False
    assert any(
        i["code"] == "BITMAP_LENGTH_MISMATCH" and i["section"] == 6 for i in rep_bmp["issues"]
    )

    # 7. Invalid Section number (Section 9) and out-of-order Section sequence (Sec 4 before Sec 3)
    bad_secnum = bytearray(s5)
    bad_secnum[4] = 9
    bad_secnum_f = tmp_path / "bad_secnum.grib2"
    bad_secnum_f.write_bytes(_wrap_grib2([s1, s3, s4, bytes(bad_secnum), s6, s7]))
    rep_secnum = gribx.check_grib(bad_secnum_f)
    assert rep_secnum["valid"] is False
    assert any(
        i["code"] == "INVALID_SECTION_NUMBER" and i["section"] == 9
        for i in rep_secnum["issues"]
    )

    bad_seq_f = tmp_path / "bad_seq.grib2"
    bad_seq_f.write_bytes(_wrap_grib2([s1, s4, s3, s5, s6, s7]))
    rep_seq = gribx.check_grib(bad_seq_f)
    assert rep_seq["valid"] is False
    assert any(i["code"] == "INVALID_SECTION_SEQUENCE" for i in rep_seq["issues"])

    # CLI returns non-zero exit code on invalid file
    cli_bad = _run_cli("validate", str(bad_bmp_f), "--json")
    assert cli_bad.returncode == 1
    cli_json = json.loads(cli_bad.stdout)
    assert cli_json["valid"] is False
    assert any(i["code"] == "BITMAP_LENGTH_MISMATCH" for i in cli_json["issues"])


def test_validate_strict_payload_decode_vs_default_header_only(tmp_path: Path) -> None:
    # 4 points * 16 bits = 8 bytes required in Section 7, but supply only 2 bytes (consistent lengths!)
    s1, s3, s4, s5, s6, _ = _build_grib2_parts(ni=2, nj=2, bpv=16, sec7_payload=b"\x01\x02")
    short_payload_g2 = _wrap_grib2([s1, s3, s4, s5, s6, struct.pack(">IB", 7, 7) + b"\x01\x02"])
    f = tmp_path / "bad_sec7_payload.grib2"
    f.write_bytes(short_payload_g2)

    # Default mode does NOT decompress Section 7 payload -> structurally valid
    rep_default = gribx.check_grib(f, strict=False)
    assert rep_default["valid"] is True
    assert rep_default["issues"] == []
    assert _run_cli("validate", str(f)).returncode == 0

    # Strict mode verifies Section 7 decode -> catches truncated payload
    rep_strict = gribx.check_grib(f, strict=True)
    assert rep_strict["valid"] is False
    assert any(
        i["code"] == "PAYLOAD_DECODE_ERROR" and i["section"] == 7 for i in rep_strict["issues"]
    )
    cli_strict = _run_cli("validate", str(f), "--strict", "--json")
    assert cli_strict.returncode == 1
    assert json.loads(cli_strict.stdout)["valid"] is False


# ---------------------------------------------------------------------------
# 2. MARS-style range, list, calendar date, and alias queries
# ---------------------------------------------------------------------------


def _build_mars_corpus(path: Path) -> None:
    """Create a multi-date (leap + non-leap), multi-step, multi-level, multi-param GRIB2 bundle."""
    dates = [
        (2023, 2, 28),
        (2023, 3, 1),
        (2023, 3, 2),
        (2024, 1, 30),
        (2024, 1, 31),
        (2024, 2, 1),
        (2024, 2, 28),
        (2024, 2, 29),
        (2024, 3, 1),
        (2024, 3, 2),
    ]
    steps = [0, 6, 12, 24, 36, 48, 72]
    levels_pa = [50_000, 70_000, 75_000, 85_000, 100_000]
    params = [
        (0, 0),  # t (paramId 130)
        (2, 2),  # u (paramId 131)
    ]

    chunks: list[bytes] = []
    for ymd in dates:
        for st in steps:
            for cat, num in params:
                for lvl in levels_pa:
                    vals = np.full(4, float(lvl // 100 + st), dtype=np.float64)
                    raw = gribx.encode_grib2_message(
                        vals,
                        {
                            "gridType": "regular_ll",
                            "Ni": 2,
                            "Nj": 2,
                            "latitudeOfFirstGridPointInDegrees": 10.0,
                            "latitudeOfLastGridPointInDegrees": 20.0,
                            "longitudeOfFirstGridPointInDegrees": 20.0,
                            "longitudeOfLastGridPointInDegrees": 30.0,
                            "iDirectionIncrementInDegrees": 10.0,
                            "jDirectionIncrementInDegrees": 10.0,
                            "shortName": "t" if (cat, num) == (0, 0) else "u",
                            "typeOfLevel": "isobaricInhPa",
                            "level": lvl // 100,
                            "dataDate": ymd[0] * 10000 + ymd[1] * 100 + ymd[2],
                            "dataTime": 0,
                            "startStep": st,
                            "endStep": st,
                        },
                        packing="simple",
                        bits_per_value=16,
                    )
                    chunks.append(raw)
    # Also add one surface field on 2024-02-29 step 0 for levtype='sfc' tests
    sfc_raw = gribx.encode_grib2_message(
        np.full(4, 288.0, dtype=np.float64),
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 20.0,
            "longitudeOfFirstGridPointInDegrees": 20.0,
            "longitudeOfLastGridPointInDegrees": 30.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
            "shortName": "sp",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240229,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    chunks.append(sfc_raw)
    path.write_bytes(b"".join(chunks))


def test_mars_filter_by_keys_calendar_ranges_lists_and_aliases(tmp_path: Path) -> None:
    corpus = tmp_path / "mars.grib2"
    _build_mars_corpus(corpus)

    # 1. Calendar-aware leap-year date range (20240228/to/20240301 -> includes 20240229)
    idx_leap = gribx.GribIndex.open(
        str(corpus),
        filter_by_keys={"date": "20240228/to/20240301", "param": "t", "levelist": "500"},
    )
    dates_leap = sorted({m["dataDate"] for m in idx_leap.metadata()})
    assert dates_leap == [20240228, 20240229, 20240301]

    # 2. Leap-year vs non-leap-year /by/2 day stride!
    idx_leap_by2 = gribx.GribIndex.open(
        str(corpus),
        filter_by_keys={"date": "20240228/to/20240302/by/2", "param": "t", "level": 500, "step": 0},
    )
    assert sorted(m["dataDate"] for m in idx_leap_by2.metadata()) == [20240228, 20240301]

    idx_nonleap_by2 = gribx.GribIndex.open(
        str(corpus),
        filter_by_keys={"date": "20230228/to/20230302/by/2", "param": "t", "level": 500, "step": 0},
    )
    assert sorted(m["dataDate"] for m in idx_nonleap_by2.metadata()) == [20230228, 20230302]

    # 3. Month-boundary rollover 20240130/to/20240202
    idx_roll = gribx.GribIndex.open(
        str(corpus),
        filter_by_keys={"date": "20240130/to/20240202", "param": "t", "level": 500, "step": 0},
    )
    assert sorted(m["dataDate"] for m in idx_roll.metadata()) == [20240130, 20240131, 20240201]

    # 4. Step range, numeric level range, /-delimited lists, and MARS aliases via open_dataset
    ds = gribx.open_dataset(
        str(corpus),
        filter_by_keys={
            "date": "20240228/to/20240301",
            "step": "0/to/24/by/12",
            "levelist": "500/to/1000/by/250",
            "param": "t/u",
            "levtype": "isobaricInhPa",
        },
    )
    assert set(ds.data_vars) == {"t", "u"}
    assert set(ds["isobaricInhPa"].to_numpy().tolist()) == {500.0, 750.0, 1000.0}
    assert ds["t"].shape[:2] == (3, 3)  # 3 dates x 3 steps (0, 12, 24)

    # 4b. Step range 0/to/72/by/6
    ds_72 = gribx.open_dataset(
        str(corpus),
        filter_by_keys={
            "date": "20240229",
            "step": "0/to/72/by/6",
            "level": 500,
            "param": "t",
        },
    )
    assert ds_72["t"].shape == (7, 2, 2)  # steps 0, 6, 12, 24, 36, 48, 72 (all divisible by 6)

    # 5. /-delimited level list + numeric paramId via param + levtype='pl' / 'sfc'
    ds_list = gribx.open_dataset(
        str(corpus),
        filter_by_keys={
            "date": "20240229",
            "step": "0/12",
            "levelist": "500/700/850",
            "param": 130,
            "levtype": "pl",
        },
    )
    assert set(ds_list.data_vars) == {"t"}
    assert set(ds_list["isobaricInhPa"].to_numpy().tolist()) == {500.0, 700.0, 850.0}

    ds_sfc = gribx.open_dataset(str(corpus), filter_by_keys={"levtype": "sfc"})
    assert set(ds_sfc.data_vars) == {"sp"}

    # 6. Python GribFieldIndex.subindex fallback path parity
    full_idx = gribx.GribIndex.open(str(corpus))
    field_idx = gribx.hypercube.GribFieldIndex.from_grib_index(
        full_idx,
        str(corpus),
        gribx.hypercube.compute_index_keys(("time", "step")),
        metas=full_idx.metadata(),
    )
    sub = field_idx.subindex(
        {"date": "20240228/to/20240301", "levelist": "500/850", "param": "130", "levtype": "pl"}
    )
    matched_metas = [sub.meta_for(fids[0]) for _, fids in sub.iter_index()]
    assert {m["dataDate"] for m in matched_metas} == {20240228, 20240229, 20240301}
    assert {m["level"] for m in matched_metas} == {500.0, 850.0}
    assert {m["shortName"] for m in matched_metas} == {"t"}

    # 7. Invalid calendar date or /by/0 stride raises ValueError
    with pytest.raises(ValueError, match="calendar"):
        gribx.GribIndex.open(str(corpus), filter_by_keys={"date": "20230229/to/20230301"})
    with pytest.raises(ValueError, match="zero"):
        gribx.GribIndex.open(str(corpus), filter_by_keys={"step": "0/to/12/by/0"})


def test_mars_filter_grib_inspect_and_cli_where(tmp_path: Path) -> None:
    corpus = tmp_path / "mars_cli.grib2"
    _build_mars_corpus(corpus)

    # 1. inspect_grib with MARS range, list, and aliases
    recs = gribx.inspect_grib(
        corpus,
        where="date=20240228/to/20240302/by/2,step=0/to/24/by/12,levelist=500/700/850,param=t,levtype=pl",
    )
    assert len(recs) == 2 * 3 * 3  # 2 dates (0228, 0301) * 3 steps (0, 12, 24) * 3 levels (500, 700, 850)
    assert {r["dataDate"] for r in recs} == {20240228, 20240301}
    assert {r["endStep"] for r in recs} == {0, 12, 24}
    assert {r["level"] for r in recs} == {500.0, 700.0, 850.0}
    assert {r["shortName"] for r in recs} == {"t"}

    # 2. filter_grib with dict where + existing expression syntax compatibility
    out_grib = tmp_path / "filtered_mars.grib2"
    rep = gribx.filter_grib(
        corpus,
        where={
            "date": "20240228/to/20240301",
            "levelist": "500/to/1000/by/250",
            "param": "130/131",
            "step": "6/12",
        },
        output=out_grib,
    )
    assert rep["written_messages"] == 3 * 3 * 2 * 2  # 3 dates * 3 levels * 2 params * 2 steps
    assert gribx.check_grib(out_grib, strict=True)["valid"] is True

    # Existing expression syntax must remain intact
    legacy_recs = gribx.inspect_grib(
        corpus,
        where="shortName == 't' && level <= 700 && dataDate == 20240229 && step == 0",
    )
    assert len(legacy_recs) == 2  # levels 500, 700

    # 3. CLI `gribx ls -w ...` & `gribx copy -w ...`
    ls_res = _run_cli(
        "ls",
        str(corpus),
        "-w",
        "date=20240228/to/20240301",
        "-w",
        "step=0/to/24/by/12",
        "-w",
        "levelist=500/700",
        "-w",
        "param=130",
        "--json",
    )
    assert ls_res.returncode == 0
    ls_rows = json.loads(ls_res.stdout)
    assert len(ls_rows) == 3 * 3 * 2
    assert {r["dataDate"] for r in ls_rows} == {20240228, 20240229, 20240301}
    assert {r["level"] for r in ls_rows} == {500.0, 700.0}

    copy_out = tmp_path / "cli_mars_copy.grib2"
    copy_res = _run_cli(
        "copy",
        str(corpus),
        str(copy_out),
        "-w",
        "levtype=sfc",
    )
    assert copy_res.returncode == 0
    assert len(gribx.inspect_grib(copy_out)) == 1
    assert gribx.inspect_grib(copy_out)[0]["shortName"] == "sp"


def test_check_grib_lazy_import_without_numpy() -> None:
    code = """
import sys
import gribx
import gribx.cli
assert not ({"numpy", "xarray", "pandas"} & set(sys.modules))
assert callable(gribx.check_grib)
"""
    res = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
    )
    assert res.returncode == 0
