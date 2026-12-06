"""Tests for Issue #68: zero-NumPy/zero-xarray 'gribx info' summary API and CLI."""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx.info import format_info_summary, info_grib

sys.dont_write_bytecode = True


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_cli(*cli_args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"CLI failed rc={proc.returncode}: {cli_args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _compress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd as py_zstd

        return py_zstd.compress(data)
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            pytest.skip("neither Python compression.zstd nor zstd CLI is available")
        proc = subprocess.run(
            [zstd_bin, "-q", "-c", "-"],
            input=data,
            capture_output=True,
            check=True,
        )
        return proc.stdout


def _make_reg_ll_meta(ni: int = 12, nj: int = 7) -> dict[str, Any]:
    di = 360.0 / ni
    dj = 180.0 / (nj - 1)
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 360.0 - di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }


def _make_sample_grib2_messages() -> list[bytes]:
    ni, nj = 12, 7
    meta = _make_reg_ll_meta(ni, nj)
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    msgs: list[bytes] = []
    for date in (20240701, 20240702):
        for level in (500, 850):
            for sn in ("t", "z"):
                base = 270.0 if sn == "t" else 5400.0
                vals = (base + 0.01 * level + 2.0 * np.sin(0.2 * jj) + np.cos(0.3 * ii)).ravel()
                if date == 20240701 and sn == "t" and level == 500:
                    vals = vals.copy()
                    vals[0] = np.nan
                msgs.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            **meta,
                            "shortName": sn,
                            "typeOfLevel": "isobaricInhPa",
                            "level": level,
                            "dataDate": date,
                            "dataTime": 1200,
                            "startStep": 6 if date == 20240702 else 0,
                        },
                        packing="simple",
                        bits_per_value=16,
                    )
                )
    return msgs


def _build_grib1_msg(
    *,
    short_name: str = "t",
    level: int = 850,
    data_date: int = 20240701,
    data_time: int = 0,
    with_bitmap: bool = False,
) -> bytes:
    ni, nj = 8, 5
    vals = np.linspace(260.0, 290.0, ni * nj, dtype=np.float64)
    if with_bitmap:
        vals[0] = np.nan
    return gribx.encode_grib1_message(
        vals,
        {
            **_make_reg_ll_meta(ni, nj),
            "shortName": short_name,
            "typeOfLevel": "isobaricInhPa",
            "level": level,
            "dataDate": data_date,
            "dataTime": data_time,
            "step": 0,
        },
        bits_per_value=16,
    )


def _build_grib2_sec3_message(sec3: bytes, n_points: int, short_name: str = "t") -> bytes:
    sec1 = bytearray(21)
    sec1[0:4] = struct.pack(">I", 21)
    sec1[4] = 1
    sec1[5:7] = struct.pack(">H", 98)
    sec1[9] = 35
    sec1[10] = 1
    sec1[11] = 1
    sec1[12:14] = struct.pack(">H", 2024)
    sec1[14] = 7
    sec1[15] = 1
    sec1[20] = 1

    sec4 = bytearray(34)
    sec4[0:4] = struct.pack(">I", 34)
    sec4[4] = 4
    sec4[9] = 0
    sec4[10] = 0 if short_name == "t" else 2
    sec4[11] = 2
    sec4[18] = 1
    sec4[22] = 1
    sec4[28] = 255

    sec5 = struct.pack(">IBIHfhhBB", 21, 5, n_points, 0, 273.15, 0, 0, 0, 0)
    sec6 = struct.pack(">IBB", 6, 6, 255)
    sec7 = struct.pack(">IB", 5, 7)

    total_len = 16 + len(sec1) + len(sec3) + len(sec4) + len(sec5) + len(sec6) + len(sec7) + 4
    hdr = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    return hdr + bytes(sec1) + sec3 + bytes(sec4) + sec5 + sec6 + sec7 + b"7777"


def _make_sec3_regular_gg(n: int = 4) -> tuple[bytes, int]:
    ni, nj = 2 * n, 2 * n
    sec3 = bytearray(72)
    sec3[0:4] = struct.pack(">I", 72)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", ni * nj)
    sec3[12:14] = struct.pack(">H", 40)
    sec3[14] = 6
    sec3[30:34] = struct.pack(">I", ni)
    sec3[34:38] = struct.pack(">I", nj)
    sec3[46:50] = struct.pack(">i", 79_000_000)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x30
    sec3[55:59] = struct.pack(">i", -79_000_000)
    sec3[59:63] = struct.pack(">i", 360_000_000 - 360_000_000 // ni)
    sec3[63:67] = struct.pack(">I", 360_000_000 // ni)
    sec3[67:71] = struct.pack(">I", n)
    sec3[71] = 0x00
    return bytes(sec3), ni * nj


def _make_sec3_reduced_gg(n: int, pl: list[int]) -> tuple[bytes, int]:
    nj = len(pl)
    npts = sum(pl)
    sec3 = bytearray(72 + 2 * nj)
    sec3[0:4] = struct.pack(">I", len(sec3))
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", npts)
    sec3[10] = 2
    sec3[11] = 1
    sec3[12:14] = struct.pack(">H", 40)
    sec3[14] = 6
    sec3[30:34] = struct.pack(">I", 0xFFFF_FFFF)
    sec3[34:38] = struct.pack(">I", nj)
    sec3[46:50] = struct.pack(">i", 80_000_000)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x00
    sec3[55:59] = struct.pack(">i", -80_000_000)
    sec3[59:63] = struct.pack(">i", 350_000_000)
    sec3[63:67] = struct.pack(">I", 0xFFFF_FFFF)
    sec3[67:71] = struct.pack(">I", n)
    sec3[71] = 0x00
    for idx, cnt in enumerate(pl):
        sec3[72 + 2 * idx : 74 + 2 * idx] = struct.pack(">H", cnt)
    return bytes(sec3), npts


def test_info_grib2_and_grib1_and_mixed(tmp_path: Path) -> None:
    msgs2 = _make_sample_grib2_messages()
    grib2_path = tmp_path / "sample.grib2"
    grib2_path.write_bytes(b"".join(msgs2))

    rep2 = info_grib(grib2_path)
    assert rep2["source"] == str(grib2_path)
    assert rep2["file_size_bytes"] == grib2_path.stat().st_size
    assert rep2["file_size_human"] is not None
    assert rep2["editions"] == [2]
    assert rep2["total_messages"] == 8
    assert rep2["matched_messages"] == 8
    assert rep2["filtered"] is False
    assert rep2["packing_types"] == ["grid_simple"]
    assert rep2["bitmap_present"] is True
    assert rep2["bitmap_message_count"] == 1
    assert rep2["has_missing_values"] is True
    assert rep2["total_missing_values"] == 1
    assert rep2["coverage"]["data_dates"] == [20240701, 20240702]
    assert rep2["coverage"]["data_times"] == [1200]
    assert rep2["coverage"]["steps"] == [0, 6]
    assert len(rep2["grids"]) == 1
    assert rep2["grids"][0]["gridType"] == "regular_ll"
    assert rep2["grids"][0]["ni"] == 12
    assert rep2["grids"][0]["nj"] == 7
    assert rep2["grids"][0]["number_of_points"] == 84
    assert len(rep2["variables"]) == 2
    by_sn = {v["shortName"]: v for v in rep2["variables"]}
    assert by_sn["t"]["levels"] == [500, 850]
    assert by_sn["t"]["level_count"] == 2
    assert by_sn["t"]["message_count"] == 4
    assert by_sn["t"]["units"] == "K"
    assert by_sn["z"]["typeOfLevel"] == "isobaricInhPa"

    text2 = format_info_summary(rep2)
    assert "GRIB2" in text2
    assert "regular_ll" in text2
    assert "grid_simple" in text2
    assert "isobaricInhPa" in text2
    assert "Temperature" in text2

    # GRIB1
    grib1_msg = _build_grib1_msg(with_bitmap=True)
    grib1_path = tmp_path / "sample.grib1"
    grib1_path.write_bytes(grib1_msg)

    rep1 = info_grib(grib1_path)
    assert rep1["editions"] == [1]
    assert rep1["total_messages"] == 1
    assert rep1["matched_messages"] == 1
    assert rep1["bitmap_present"] is True
    assert rep1["grids"][0]["gridType"] == "regular_ll"
    assert rep1["variables"][0]["shortName"] == "t"
    assert "GRIB1" in format_info_summary(rep1)

    # Mixed GRIB1 + GRIB2
    mixed_path = tmp_path / "mixed.grib"
    mixed_path.write_bytes(grib1_msg + b"".join(msgs2[:2]))
    rep_mix = info_grib(mixed_path)
    assert rep_mix["editions"] == [1, 2]
    assert rep_mix["total_messages"] == 3
    assert "GRIB1, GRIB2" in format_info_summary(rep_mix)


def test_info_multigrid_gaussian_projection_and_in_memory(tmp_path: Path) -> None:
    # Combine regular_ll, lambert projection, F4, O2, and N2 grids
    reg_ll = gribx.encode_grib2_message(
        np.full((5, 8), 275.0, dtype=np.float64),
        {**_make_reg_ll_meta(8, 5), "shortName": "t", "level": 500, "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    lambert = gribx.encode_grib2_message(
        np.full((6, 8), 5400.0, dtype=np.float64),
        {
            "gridType": "lambert",
            "Nx": 8,
            "Ny": 6,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "longitudeOfFirstGridPointInDegrees": 260.0,
            "LaDInDegrees": 38.5,
            "LoVInDegrees": 262.5,
            "Latin1InDegrees": 38.5,
            "Latin2InDegrees": 42.0,
            "DxInMetres": 12000.0,
            "DyInMetres": 12000.0,
            "shortName": "z",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240701,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    sec3_f4, n_f4 = _make_sec3_regular_gg(4)
    msg_f4 = _build_grib2_sec3_message(sec3_f4, n_f4, short_name="t")
    sec3_o2, n_o2 = _make_sec3_reduced_gg(2, [20, 24, 24, 20])
    msg_o2 = _build_grib2_sec3_message(sec3_o2, n_o2, short_name="t")
    sec3_n2, n_n2 = _make_sec3_reduced_gg(2, [18, 22, 22, 18])
    msg_n2 = _build_grib2_sec3_message(sec3_n2, n_n2, short_name="t")

    bundle = reg_ll + lambert + msg_f4 + msg_o2 + msg_n2
    multi_path = tmp_path / "multigrid.grib2"
    multi_path.write_bytes(bundle)

    rep = info_grib(multi_path)
    assert rep["total_messages"] == 5
    assert len(rep["grids"]) == 5
    grid_names = {g.get("grid_name") for g in rep["grids"] if g.get("grid_name")}
    assert grid_names == {"F4", "O2", "N2"}
    lam_grid = next(g for g in rep["grids"] if g["gridType"] == "lambert")
    assert lam_grid["projection"] == "lambert"
    assert lam_grid["dx_m"] == 12000.0
    assert lam_grid["latin1"] == pytest.approx(38.5)

    text = format_info_summary(rep)
    assert "Grids (5):" in text
    assert "O2, octahedral" in text
    assert "N2, reduced" in text
    assert "F4, full" in text
    assert "LaD=38.5" in text

    # Raw bytes, BytesIO, and GribIndex sources
    rep_bytes = info_grib(bundle)
    rep_bio = info_grib(io.BytesIO(bundle))
    idx = gribx.GribIndex.from_bytes(bundle)
    rep_idx = info_grib(idx)

    assert rep_bytes["source"] is None
    assert rep_bytes["file_size_bytes"] == len(bundle)
    assert rep_bio["file_size_bytes"] == len(bundle)
    assert rep_idx["file_size_bytes"] is None
    assert rep_bytes["grids"] == rep["grids"]
    assert rep_bio["variables"] == rep["variables"]
    assert rep_idx["total_messages"] == 5


def test_info_archives_and_cli_mars_filtering_and_empty(tmp_path: Path) -> None:
    msgs = _make_sample_grib2_messages()
    raw = b"".join(msgs)

    zip_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", b"sidecar")
        zf.writestr("a.grib2", b"".join(msgs[:4]))
        zf.writestr("b.grib2", b"".join(msgs[4:]))

    tar_path = tmp_path / "sample.tar"
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="all.grib2")
        info.size = len(raw)
        tf.addfile(info, io.BytesIO(raw))

    gz_path = tmp_path / "sample.grib.gz"
    gz_path.write_bytes(gzip.compress(raw))

    zst_path = tmp_path / "sample.grib.zst"
    zst_path.write_bytes(_compress_zstd(raw))

    for arch_path in (zip_path, tar_path, gz_path, zst_path):
        proc = _run_cli("info", str(arch_path), "--json")
        payload = json.loads(proc.stdout)
        assert payload["total_messages"] == 8
        assert payload["matched_messages"] == 8
        assert len(payload["variables"]) == 2

    # CLI -w MARS filtering + --json
    f_proc = _run_cli(
        "info",
        str(zip_path),
        "-w",
        "shortName=t",
        "-w",
        "levelist=500/850",
        "-w",
        "date=20240701/to/20240701",
        "--json",
    )
    f_payload = json.loads(f_proc.stdout)
    assert f_payload["total_messages"] == 8
    assert f_payload["matched_messages"] == 2
    assert f_payload["filtered"] is True
    assert f_payload["coverage"]["data_dates"] == [20240701]
    assert [v["shortName"] for v in f_payload["variables"]] == ["t"]
    assert f_payload["variables"][0]["levels"] == [500, 850]

    # Python API filter_by_keys + where on BytesIO
    bio_filtered = info_grib(
        io.BytesIO(raw),
        where="shortName == 'z' && level <= 500",
        filter_by_keys={"date": "20240702"},
    )
    assert bio_filtered["total_messages"] == 8
    assert bio_filtered["matched_messages"] == 1
    assert bio_filtered["variables"][0]["shortName"] == "z"
    assert bio_filtered["variables"][0]["levels"] == [500]

    # Human-readable CLI output + --prefer-local + --definitions-path + -o atomic write
    defs_dir = tmp_path / "defs"
    defs_dir.mkdir()
    out_txt = tmp_path / "info.txt"
    txt_proc = _run_cli(
        "info",
        str(gz_path),
        "--prefer-local",
        "--definitions-path",
        str(defs_dir),
        "-o",
        str(out_txt),
    )
    assert txt_proc.stdout == ""
    txt_content = out_txt.read_text(encoding="utf-8")
    assert "gribx info:" in txt_content
    assert "Variables (2):" in txt_content
    assert not list(tmp_path.glob("*.tmp.*"))

    # Empty filter match: clean non-crashing behavior (exit 0, matched=0, total>0)
    empty_match_json = _run_cli("info", str(zip_path), "-w", "shortName=nonexistent", "--json")
    assert empty_match_json.returncode == 0
    empty_payload = json.loads(empty_match_json.stdout)
    assert empty_payload["total_messages"] == 8
    assert empty_payload["matched_messages"] == 0
    assert empty_payload["filtered"] is True
    assert empty_payload["variables"] == []
    assert empty_payload["grids"] == []

    empty_match_txt = _run_cli("info", str(zip_path), "-w", "shortName=nonexistent")
    assert empty_match_txt.returncode == 0
    assert "0 / 8 matched" in empty_match_txt.stdout
    assert "No matching GRIB messages." in empty_match_txt.stdout

    # Empty file: clean graceful handling
    empty_file = tmp_path / "empty.grib2"
    empty_file.write_bytes(b"")
    rep_empty = info_grib(empty_file)
    assert rep_empty["total_messages"] == 0
    assert rep_empty["matched_messages"] == 0
    assert "No matching GRIB messages." in format_info_summary(rep_empty)


def test_info_zero_numpy_xarray_pandas_isolation(tmp_path: Path) -> None:
    msgs = _make_sample_grib2_messages()[:2]
    sample = tmp_path / "iso.grib2"
    sample.write_bytes(b"".join(msgs))

    # 1. Python API: gribx.info_grib(...)
    py_probe = f"""
import sys
import gribx
assert "info_grib" in gribx.__all__
rep = gribx.info_grib({str(sample)!r}, where="shortName=t")
assert rep["matched_messages"] == 1
txt = gribx.info.format_info_summary(rep)
assert "Temperature" in txt
heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy modules imported by info_grib: {{heavy}}"
"""
    proc_py = subprocess.run(
        [sys.executable, "-B", "-c", py_probe],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc_py.returncode == 0, proc_py.stderr

    # 2. CLI: gribx info ... (text & --json)
    for cli_args in (
        ["info", str(sample)],
        ["info", str(sample), "-w", "shortName=t", "--json"],
    ):
        cli_probe = (
            "import sys; from gribx.cli import main; "
            f"rc = main({cli_args!r}); assert rc == 0; "
            "heavy = sorted({'numpy', 'xarray', 'pandas'} & set(sys.modules)); "
            "assert not heavy, f'CLI info imported heavy deps: {heavy}'"
        )
        proc_cli = subprocess.run(
            [sys.executable, "-B", "-c", cli_probe],
            capture_output=True,
            text=True,
            timeout=30,
            env=_subproc_env(),
        )
        assert proc_cli.returncode == 0, proc_cli.stderr
