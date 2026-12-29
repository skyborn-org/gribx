"""Tests for transparent reading of compressed & archive GRIB containers."""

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
import xarray as xr

import gribx

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
_ZSTD_SEEKABLE_MAGIC = 0x184D2A5E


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


def _make_reg_ll_meta(ni: int = 16, nj: int = 9) -> dict[str, Any]:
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


def _make_sample_messages() -> list[bytes]:
    ni, nj = 16, 9
    meta = _make_reg_ll_meta(ni, nj)
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    msgs: list[bytes] = []
    for level in (500, 850):
        for sn in ("t", "z"):
            base = 265.0 if sn == "t" else 5300.0
            vals = np.round(base + 0.02 * level + 3.0 * np.sin(0.3 * jj) + 1.5 * np.cos(0.25 * ii), 2).ravel()
            if sn == "t" and level == 500:
                vals[0] = np.nan
            msgs.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **meta,
                        "shortName": sn,
                        "typeOfLevel": "isobaricInhPa",
                        "level": level,
                        "dataDate": 20240701,
                        "dataTime": 1200,
                        "step": 6,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
    return msgs


def _compress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd as py_zstd  # Python 3.14+ stdlib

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


def _assert_matches_reference(container_path: Path, ref_ds: xr.Dataset, ref_msgs: list[bytes]) -> None:
    idx = gribx.GribIndex.open(str(container_path))
    assert len(idx) == len(ref_msgs)

    # Order preservation and per-message / batch / GribJump decode parity.
    metas = idx.metadata()
    assert [(m["shortName"], int(m["level"])) for m in metas] == [
        ("t", 500),
        ("z", 500),
        ("t", 850),
        ("z", 850),
    ]

    ref_idx_single = gribx.GribIndex.from_bytes(b"".join(ref_msgs))
    for i in range(len(ref_msgs)):
        got = idx.decode_one(i, dtype="float64")
        exp = ref_idx_single.decode_one(i, dtype="float64")
        np.testing.assert_allclose(got, exp, rtol=0, atol=0, equal_nan=True)

        # GribJump partial range decode compatibility
        got_jump = idx.decode_ranges(i, [(5, 17), (40, 12)], dtype="float64")
        exp_jump = np.concatenate([exp[5:22], exp[40:52]])
        np.testing.assert_allclose(got_jump, exp_jump, rtol=0, atol=0, equal_nan=True)

    # Rayon parallel decode_batch compatibility
    batch_got = idx.decode_batch(list(range(len(ref_msgs))), dtype="float32")
    batch_exp = ref_idx_single.decode_batch(list(range(len(ref_msgs))), dtype="float32")
    np.testing.assert_allclose(batch_got, batch_exp, rtol=0, atol=0, equal_nan=True)

    # open_dataset / open_datasets / open_fieldlist
    ds = gribx.open_dataset(container_path)
    assert set(ds.data_vars) == set(ref_ds.data_vars)
    for v in ref_ds.data_vars:
        np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    dss = gribx.open_datasets(container_path)
    assert len(dss) == 1
    for v in ref_ds.data_vars:
        np.testing.assert_allclose(dss[0][v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    fl = gribx.open_fieldlist(container_path)
    assert len(fl) == len(ref_msgs)
    for i in range(len(ref_msgs)):
        np.testing.assert_allclose(
            fl[i].values,
            ref_idx_single.decode_one(i, dtype="float32").reshape(ds["t"].shape[-2:]),
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_zip_store_deflate_sidecars_and_cli(tmp_path: Path) -> None:
    msgs = _make_sample_messages()
    plain_path = tmp_path / "plain.grib2"
    plain_path.write_bytes(b"".join(msgs))
    ref_ds = gribx.open_dataset(plain_path)

    # 1. Pure STORE zip with directory + non-GRIB sidecars + multiple GRIB members
    store_zip = tmp_path / "bundle_store.zip"
    with zipfile.ZipFile(store_zip, "w") as zf:
        zf.writestr("docs/", b"", compress_type=zipfile.ZIP_STORED)
        zf.writestr("docs/README.txt", b"non-grib sidecar", compress_type=zipfile.ZIP_STORED)
        zf.writestr("01_500.grib2", b"".join(msgs[:2]), compress_type=zipfile.ZIP_STORED)
        zf.writestr("metadata.json", b'{"source":"test"}', compress_type=zipfile.ZIP_STORED)
        zf.writestr("02_850.grib2", b"".join(msgs[2:]), compress_type=zipfile.ZIP_STORED)
    _assert_matches_reference(store_zip, ref_ds, msgs)

    # 2. Mixed DEFLATE + STORE zip
    deflate_zip = tmp_path / "bundle_deflate.zip"
    with zipfile.ZipFile(deflate_zip, "w") as zf:
        zf.writestr("sidecar.txt", b"skip me", compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("part1.grib2", b"".join(msgs[:2]), compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("part2.grib2", b"".join(msgs[2:]), compress_type=zipfile.ZIP_STORED)
    _assert_matches_reference(deflate_zip, ref_ds, msgs)

    # 3. CLI ls / count / validate / repack on DEFLATE zip
    ls_res = _run_cli("ls", str(deflate_zip), "--json")
    ls_plain = _run_cli("ls", str(plain_path), "--json")
    ls_recs = json.loads(ls_res.stdout)
    plain_recs = json.loads(ls_plain.stdout)
    assert [(r["shortName"], r["level"]) for r in ls_recs] == [
        (r["shortName"], r["level"]) for r in plain_recs
    ]

    cnt_res = _run_cli("count", str(deflate_zip), "--json")
    assert json.loads(cnt_res.stdout)["count"] == 4

    val_res = _run_cli("validate", str(deflate_zip), "--strict", "--json")
    val_json = json.loads(val_res.stdout)
    assert val_json["valid"] is True
    assert val_json["message_count"] == 4

    repacked = tmp_path / "repacked_from_zip.grib2"
    _run_cli("repack", str(deflate_zip), str(repacked), "--packing", "grid_simple")
    repacked_ds = gribx.open_dataset(repacked)
    for v in ref_ds.data_vars:
        np.testing.assert_allclose(
            repacked_ds[v].values, ref_ds[v].values, rtol=1e-5, atol=1e-3, equal_nan=True
        )


@pytest.mark.parametrize("tar_fmt", [tarfile.USTAR_FORMAT, tarfile.PAX_FORMAT, tarfile.GNU_FORMAT])
def test_tar_formats_with_sidecars_and_cli(tmp_path: Path, tar_fmt: int) -> None:
    msgs = _make_sample_messages()
    plain_path = tmp_path / "plain.grib2"
    plain_path.write_bytes(b"".join(msgs))
    ref_ds = gribx.open_dataset(plain_path)

    tar_path = tmp_path / f"bundle_{tar_fmt}.tar"
    with tarfile.open(tar_path, "w", format=tar_fmt) as tf:
        for name, payload in [
            ("README.txt", b"ignored text sidecar"),
            ("part1.grib2", b"".join(msgs[:2])),
            ("meta.json", b"{}"),
            ("part2.grib2", b"".join(msgs[2:])),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

    _assert_matches_reference(tar_path, ref_ds, msgs)

    cnt_res = _run_cli("count", str(tar_path), "--json")
    assert json.loads(cnt_res.stdout)["count"] == 4
    val_res = _run_cli("validate", str(tar_path), "--strict", "--json")
    assert json.loads(val_res.stdout)["valid"] is True

    repacked = tmp_path / f"repacked_{tar_fmt}.grib2"
    _run_cli("repack", str(tar_path), str(repacked), "--packing", "grid_simple")
    assert len(gribx.GribIndex.open(str(repacked))) == 4


def test_gzip_single_multi_member_tar_gz_and_cli(tmp_path: Path) -> None:
    msgs = _make_sample_messages()
    plain_path = tmp_path / "plain.grib2"
    plain_path.write_bytes(b"".join(msgs))
    ref_ds = gribx.open_dataset(plain_path)

    # Multi-member concatenated gzip (.grib.gz)
    gz_path = tmp_path / "multi.grib.gz"
    gz_bytes = gzip.compress(b"".join(msgs[:2])) + gzip.compress(b"".join(msgs[2:]))
    gz_path.write_bytes(gz_bytes)
    _assert_matches_reference(gz_path, ref_ds, msgs)

    # .tar.gz transparent support
    tgz_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, payload in [
            ("README.md", b"# sidecar"),
            ("a.grib2", b"".join(msgs[:2])),
            ("b.grib2", b"".join(msgs[2:])),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    _assert_matches_reference(tgz_path, ref_ds, msgs)

    # CLI on .grib.gz
    assert json.loads(_run_cli("count", str(gz_path), "--json").stdout)["count"] == 4
    assert json.loads(_run_cli("validate", str(gz_path), "--strict", "--json").stdout)["valid"] is True
    repacked = tmp_path / "repacked_gz.grib2"
    _run_cli("repack", str(gz_path), str(repacked), "--packing", "grid_simple")
    assert len(gribx.GribIndex.open(str(repacked))) == 4


def test_zstd_normal_seekable_frame_tar_zst_and_cli(tmp_path: Path) -> None:
    msgs = _make_sample_messages()
    plain_path = tmp_path / "plain.grib2"
    plain_path.write_bytes(b"".join(msgs))
    ref_ds = gribx.open_dataset(plain_path)

    # Multi-frame zstd + seekable skippable frame (0x184D2A5E)
    skippable_payload = b"seek_table_stub"
    skippable_frame = struct.pack("<II", _ZSTD_SEEKABLE_MAGIC, len(skippable_payload)) + skippable_payload
    zst_bytes = _compress_zstd(b"".join(msgs[:2])) + _compress_zstd(b"".join(msgs[2:])) + skippable_frame
    zst_path = tmp_path / "seekable.grib.zst"
    zst_path.write_bytes(zst_bytes)
    _assert_matches_reference(zst_path, ref_ds, msgs)

    # Skippable frame at very beginning of .grib.zst
    lead_zst = tmp_path / "leading_skippable.grib.zst"
    lead_zst.write_bytes(skippable_frame + _compress_zstd(b"".join(msgs)))
    _assert_matches_reference(lead_zst, ref_ds, msgs)

    # .tar.zst
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        payload = b"".join(msgs)
        info = tarfile.TarInfo(name="all.grib2")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tzst_path = tmp_path / "bundle.tar.zst"
    tzst_path.write_bytes(_compress_zstd(tar_buf.getvalue()))
    _assert_matches_reference(tzst_path, ref_ds, msgs)

    # CLI on .grib.zst
    assert json.loads(_run_cli("count", str(zst_path), "--json").stdout)["count"] == 4
    assert json.loads(_run_cli("validate", str(zst_path), "--strict", "--json").stdout)["valid"] is True
    repacked = tmp_path / "repacked_zst.grib2"
    _run_cli("repack", str(zst_path), str(repacked), "--packing", "grid_simple")
    assert len(gribx.GribIndex.open(str(repacked))) == 4


def test_archive_safety_limits_and_corrupted_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    msgs = _make_sample_messages()
    raw = b"".join(msgs)

    gz_path = tmp_path / "bounded.grib.gz"
    gz_path.write_bytes(gzip.compress(raw))

    zst_path = tmp_path / "bounded.grib.zst"
    zst_path.write_bytes(_compress_zstd(raw))

    zip_path = tmp_path / "bounded.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a.grib2", raw)

    # Enforce GRIBX_MAX_ARCHIVE_BYTES limit across gzip, zstd, and deflate zip.
    monkeypatch.setenv("GRIBX_MAX_ARCHIVE_BYTES", "64")
    for p in (gz_path, zst_path, zip_path):
        with pytest.raises(OSError, match="exceeds limit"):
            gribx.GribIndex.open(str(p))

    monkeypatch.delenv("GRIBX_MAX_ARCHIVE_BYTES")

    # Truncated gzip & truncated zstd fail loudly on GribIndex.open and report invalid in check_grib
    bad_gz = tmp_path / "trunc.grib.gz"
    bad_gz.write_bytes(gzip.compress(raw)[:-6])
    with pytest.raises(OSError):
        gribx.GribIndex.open(str(bad_gz))
    rep_gz = gribx.check_grib(bad_gz)
    assert rep_gz["valid"] is False

    bad_zst = tmp_path / "trunc.grib.zst"
    bad_zst.write_bytes(_compress_zstd(raw)[:-6])
    with pytest.raises(OSError):
        gribx.GribIndex.open(str(bad_zst))
    rep_zst = gribx.check_grib(bad_zst)
    assert rep_zst["valid"] is False

    # Sidecar-only archive produces 0 messages cleanly and fails validation cleanly
    empty_zip = tmp_path / "sidecar_only.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("README.txt", b"hello")
    assert len(gribx.GribIndex.open(str(empty_zip))) == 0
    rep_empty = gribx.check_grib(empty_zip)
    assert rep_empty["valid"] is False
    cli_bad = _run_cli("validate", str(empty_zip), "--json", check=False)
    assert cli_bad.returncode == 1

    # Corrupt GRIB payload inside valid archive container is caught by validate
    bad_grib_zip = tmp_path / "corrupt_grib.zip"
    with zipfile.ZipFile(bad_grib_zip, "w") as zf:
        zf.writestr("bad.grib2", msgs[0][:-3])
    rep_bad_inner = gribx.check_grib(bad_grib_zip)
    assert rep_bad_inner["valid"] is False
    assert any(i["code"] == "TRUNCATED_MESSAGE" for i in rep_bad_inner["issues"])
    assert _run_cli("validate", str(bad_grib_zip), "--json", check=False).returncode == 1

    # CLI filter/copy works transparently on archive input
    filtered_out = tmp_path / "filtered_from_zip.grib2"
    _run_cli("copy", "-w", "shortName=t,level=500", str(zip_path), str(filtered_out))
    assert len(gribx.GribIndex.open(str(filtered_out))) == 1
