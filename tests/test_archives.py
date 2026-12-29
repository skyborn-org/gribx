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


def _make_raw_zstd_frame(payload: bytes) -> bytes:
    """Build a valid RFC 8878 single-segment raw-block ZSTD frame (< 256 bytes)."""
    assert len(payload) < 256
    block_hdr = ((len(payload) << 3) | 1).to_bytes(3, "little")
    return b"\x28\xb5\x2f\xfd\x20" + bytes([len(payload)]) + block_hdr + payload


def test_guess_can_open_and_xarray_autodetect_grib1_archives_and_wmo(tmp_path: Path) -> None:
    ep = gribx.GribxBackendEntrypoint()
    msgs = _make_sample_messages()
    raw_g2 = b"".join(msgs)
    plain_g2 = tmp_path / "ref.grib2"
    plain_g2.write_bytes(raw_g2)
    ref_ds = gribx.open_dataset(plain_g2).load()

    # 1. GRIB1 extensions (.grib1, .grb1) autodetect via xarray.open_dataset without engine="gribx"
    g1_vals = np.linspace(260.0, 280.0, 16 * 9, dtype=np.float64)
    g1_msg = gribx.encode_grib1_message(
        g1_vals,
        {
            **_make_reg_ll_meta(16, 9),
            "centre": "ecmf",
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240701,
            "dataTime": 1200,
        },
        bits_per_value=16,
    )
    for ext in (".grib1", ".grb1"):
        p = tmp_path / f"sample{ext}"
        p.write_bytes(g1_msg)
        assert ep.guess_can_open(p) is True
        assert ep.guess_can_open(str(p)) is True
        with xr.open_dataset(p) as ds:
            assert "t" in ds.data_vars
            np.testing.assert_allclose(ds["t"].values.ravel(), g1_vals, atol=1e-2)

    # 2. Compound compressed extensions (.grib2.gz, .grib2.zst)
    gz_path = tmp_path / "sample.grib2.gz"
    gz_path.write_bytes(gzip.compress(raw_g2))
    assert ep.guess_can_open(gz_path) is True
    with xr.open_dataset(gz_path) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    zst_path = tmp_path / "sample.grib2.zst"
    gribx.repack_grib(plain_g2, zst_path, compression="zstd")
    assert ep.guess_can_open(zst_path) is True
    with xr.open_dataset(zst_path) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    # 3. Generic container extensions (.zip, .tar, .tar.gz, .gz) containing GRIB
    zip_named = tmp_path / "named.zip"
    with zipfile.ZipFile(zip_named, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", b"sidecar before grib")
        zf.writestr("nested/data.grib2", raw_g2)
    assert ep.guess_can_open(zip_named) is True
    with xr.open_dataset(zip_named) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    zip_extless = tmp_path / "extless.zip"
    with zipfile.ZipFile(zip_extless, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("README.txt", b"sidecar")
        zf.writestr("payload.bin", raw_g2)
    assert ep.guess_can_open(zip_extless) is True
    with xr.open_dataset(zip_extless) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    tar_path = tmp_path / "bundle.tar"
    with tarfile.open(tar_path, "w") as tf:
        for name, payload in [("README.txt", b"sidecar"), ("fields.grib2", raw_g2)]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(tar_path) is True
    with xr.open_dataset(tar_path) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    tgz_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        for name, payload in [("README.md", b"# sidecar"), ("fields.grib2", raw_g2)]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(tgz_path) is True
    with xr.open_dataset(tgz_path) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    generic_gz = tmp_path / "payload.gz"
    generic_gz.write_bytes(gzip.compress(raw_g2))
    assert ep.guess_can_open(generic_gz) is True
    with xr.open_dataset(generic_gz) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    # 4. WMO-prefixed GRIB across file, buffers, BytesIO, and seekable streams
    wmo_prefix = b"\x01\r\r\n001 \r\r\nGRIBXXXX YTXA85 KWBC 011200\r\r\n"
    wmo_blob = wmo_prefix + raw_g2
    wmo_path = tmp_path / "wmo_bulletin.bin"
    wmo_path.write_bytes(wmo_blob)

    assert ep.guess_can_open(wmo_path) is True
    with xr.open_dataset(wmo_path) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    assert ep.guess_can_open(wmo_blob) is True
    assert ep.guess_can_open(bytearray(wmo_blob)) is True
    assert ep.guess_can_open(memoryview(wmo_blob)) is True

    with io.BytesIO(b"LEAD" + wmo_blob) as bio:
        bio.seek(4)
        assert ep.guess_can_open(bio) is True
        assert bio.tell() == 4
        with xr.open_dataset(bio) as ds:
            for v in ref_ds.data_vars:
                np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    with open(wmo_path, "rb") as stream:
        assert ep.guess_can_open(stream) is True
        assert stream.tell() == 0

    with open(plain_g2, "rb") as stream:
        assert ep.guess_can_open(stream) is True
        assert stream.tell() == 0
        with xr.open_dataset(stream, cache_geo_coords=False) as ds:
            for v in ref_ds.data_vars:
                np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    # Container buffers & streams preserve cursor position
    for container_bytes in (
        zip_named.read_bytes(),
        tar_path.read_bytes(),
        tgz_path.read_bytes(),
        generic_gz.read_bytes(),
    ):
        assert ep.guess_can_open(container_bytes) is True
        assert ep.guess_can_open(memoryview(container_bytes)) is True
        with io.BytesIO(container_bytes) as bio:
            assert ep.guess_can_open(bio) is True
            assert bio.tell() == 0
        with io.BytesIO(b"PAD" + container_bytes) as bio_off:
            bio_off.seek(3)
            assert ep.guess_can_open(bio_off) is True
            assert bio_off.tell() == 3


def test_guess_can_open_rejects_non_grib_and_corrupted_containers(tmp_path: Path) -> None:
    ep = gribx.GribxBackendEntrypoint()

    # Non-GRIB .zip (Zarr-like zip store)
    zarr_zip = tmp_path / "store.zip"
    with zipfile.ZipFile(zarr_zip, "w") as zf:
        zf.writestr(".zgroup", b'{"zarr_format": 2}')
        zf.writestr("temp/.zarray", b'{"chunks": [10], "dtype": "<f4"}')
        zf.writestr("temp/0", b"\x00" * 40)
    assert ep.guess_can_open(zarr_zip) is False
    assert ep.guess_can_open(zarr_zip.read_bytes()) is False

    # Non-GRIB .tar
    non_grib_tar = tmp_path / "other.tar"
    with tarfile.open(non_grib_tar, "w") as tf:
        payload = b"CDF\x01not a grib dataset"
        info = tarfile.TarInfo(name="sample.nc")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(non_grib_tar) is False
    assert ep.guess_can_open(non_grib_tar.read_bytes()) is False

    # Non-GRIB .gz and .tar.gz
    non_grib_gz = tmp_path / "other.gz"
    non_grib_gz.write_bytes(gzip.compress(b"CDF\x01not a grib file"))
    assert ep.guess_can_open(non_grib_gz) is False
    assert ep.guess_can_open(non_grib_gz.read_bytes()) is False

    non_grib_tgz = tmp_path / "other.tar.gz"
    with tarfile.open(non_grib_tgz, "w:gz") as tf:
        payload = b"hello world"
        info = tarfile.TarInfo(name="notes.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(non_grib_tgz) is False
    assert ep.guess_can_open(non_grib_tgz.read_bytes()) is False

    # Non-GRIB .zst (RFC 8878 raw-block frame + skippable frame)
    non_grib_zst = tmp_path / "other.zst"
    non_grib_zst.write_bytes(_make_raw_zstd_frame(b"CDF\x01not a grib file"))
    assert ep.guess_can_open(non_grib_zst) is False
    assert ep.guess_can_open(non_grib_zst.read_bytes()) is False

    # Non-GRIB .nc and .nc.gz
    nc_path = tmp_path / "sample.nc"
    nc_path.write_bytes(b"CDF\x01\x00\x00\x00\x00")
    assert ep.guess_can_open(nc_path) is False
    nc_gz = tmp_path / "sample.nc.gz"
    nc_gz.write_bytes(gzip.compress(b"CDF\x01\x00\x00\x00\x00"))
    assert ep.guess_can_open(nc_gz) is False

    # Truncated / corrupted container headers return False cleanly and restore seekable cursor
    corrupt_blobs = [
        ("bad.gz", b"\x1f\x8b\x08\x00corrupt"),
        ("bad.zip", b"PK\x03\x04truncated_zip_header"),
        ("bad.zst", b"\x28\xb5\x2f\xfd\xff\xff"),
        ("bad.tar", b"x" * 257 + b"ustar\x00" + b"y" * 249),
    ]
    for name, blob in corrupt_blobs:
        p = tmp_path / name
        p.write_bytes(blob)
        assert ep.guess_can_open(p) is False
        with open(p, "rb") as stream:
            assert ep.guess_can_open(stream) is False
            assert stream.tell() == 0

    # Incomplete GRIB magic / truncated Section 0 / unsupported edition byte
    assert ep.guess_can_open(b"GRIB") is False
    assert ep.guess_can_open(b"GRIB\x00\x00\x00\x02") is False
    assert ep.guess_can_open(b"GRIB\x00\x00\x10\x01") is False
    assert ep.guess_can_open(b"GRIB\x01\x00\x00\x02" + (64).to_bytes(8, "big")) is False
    assert ep.guess_can_open(b"GRIB\x00\x00\x00\x02" + (0).to_bytes(8, "big")) is False
    assert ep.guess_can_open(b"GRIB\x00\x00\x00\x09" + (64).to_bytes(8, "big")) is False


def test_guess_can_open_zstd_large_tar_sidecar_and_zip_unreadable_member(tmp_path: Path) -> None:
    ep = gribx.GribxBackendEntrypoint()
    msgs = _make_sample_messages()
    raw_g2 = b"".join(msgs)
    plain_g2 = tmp_path / "plain.grib2"
    plain_g2.write_bytes(raw_g2)
    ref_ds = gribx.open_dataset(plain_g2).load()

    # 1. Generic .zst (no .grib2 inner suffix), raw bytes, memoryview, BytesIO, seekable stream, and .tar.zst
    zst_grib = tmp_path / "payload.zst"
    gribx.repack_grib(plain_g2, zst_grib, compression="zstd")
    zst_bytes = zst_grib.read_bytes()

    assert ep.guess_can_open(zst_grib) is True
    assert ep.guess_can_open(zst_bytes) is True
    assert ep.guess_can_open(memoryview(zst_bytes)) is True
    with io.BytesIO(zst_bytes) as bio:
        assert ep.guess_can_open(bio) is True
        assert bio.tell() == 0
    with io.BytesIO(b"PAD" + zst_bytes) as bio_off:
        bio_off.seek(3)
        assert ep.guess_can_open(bio_off) is True
        assert bio_off.tell() == 3
    with open(zst_grib, "rb") as stream:
        assert ep.guess_can_open(stream) is True
        assert stream.tell() == 0
    with xr.open_dataset(zst_grib) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    # Leading skippable frame + compressed GRIB2 in .zst stream
    skippable = struct.pack("<II", _ZSTD_SEEKABLE_MAGIC, 16) + b"seek_table_bytes"
    skip_zst = tmp_path / "skip_payload.zst"
    skip_zst.write_bytes(skippable + zst_bytes)
    assert ep.guess_can_open(skip_zst) is True
    with open(skip_zst, "rb") as stream:
        assert ep.guess_can_open(stream) is True
        assert stream.tell() == 0

    # Non-GRIB .zst compressed by Rust zstd must still return False
    non_grib_zst_path = tmp_path / "big_non_grib.zst"
    raw_non_grib = b"CDF\x01" + os.urandom(256 * 1024)
    # Build a valid multi-raw-block ZSTD frame (> 64 KiB) without requiring external zstd CLI
    frame = bytearray(b"\x28\xb5\x2f\xfd\x00\x40")
    block_size = 64 * 1024
    for off in range(0, len(raw_non_grib), block_size):
        chunk = raw_non_grib[off : off + block_size]
        is_last = 1 if (off + block_size >= len(raw_non_grib)) else 0
        frame.extend(((len(chunk) << 3) | is_last).to_bytes(3, "little"))
        frame.extend(chunk)
    non_grib_zst_path.write_bytes(bytes(frame))
    assert ep.guess_can_open(non_grib_zst_path) is False
    assert ep.guess_can_open(bytes(frame)) is False
    with open(non_grib_zst_path, "rb") as stream:
        assert ep.guess_can_open(stream) is False
        assert stream.tell() == 0

    # 2. .tar.gz with >64 KiB leading README.txt before forecast.grib2 (and extensionless GRIB)
    big_readme = b"Documentation header line.\n" * 3000  # ~81 KiB (> 64 KiB)
    tgz_large_sidecar = tmp_path / "large_sidecar.tar.gz"
    with tarfile.open(tgz_large_sidecar, "w:gz") as tf:
        for name, payload in [("README.txt", big_readme), ("forecast.grib2", raw_g2)]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(tgz_large_sidecar) is True
    assert ep.guess_can_open(tgz_large_sidecar.read_bytes()) is True
    with xr.open_dataset(tgz_large_sidecar) as ds:
        for v in ref_ds.data_vars:
            np.testing.assert_allclose(ds[v].values, ref_ds[v].values, rtol=0, atol=0, equal_nan=True)

    tgz_large_sidecar_extless = tmp_path / "large_sidecar_extless.tar.gz"
    with tarfile.open(tgz_large_sidecar_extless, "w:gz") as tf:
        for name, payload in [("README.txt", big_readme), ("payload.bin", raw_g2)]:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    assert ep.guess_can_open(tgz_large_sidecar_extless) is True

    # Non-GRIB .tar.gz whose first member is huge (> 1 MiB budget) returns False cleanly in O(1)
    tgz_huge_non_grib = tmp_path / "huge_non_grib.tar.gz"
    huge_payload = b"CDF\x01" + (b"\x00" * (2 * 1024 * 1024))
    with tarfile.open(tgz_huge_non_grib, "w:gz") as tf:
        info = tarfile.TarInfo(name="large.nc")
        info.size = len(huge_payload)
        tf.addfile(info, io.BytesIO(huge_payload))
    assert ep.guess_can_open(tgz_huge_non_grib) is False

    # 3. ZIP with an unsupported compression method (method=93) member before a valid GRIB2 member
    zip_mixed_methods = tmp_path / "mixed_methods.zip"
    with zipfile.ZipFile(zip_mixed_methods, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("unsupported.bin", b"placeholder_for_method_93")
        zf.writestr("valid_payload.bin", raw_g2)
    # Patch the first member's compression method to 93 (ZSTD) in both LFH and Central Directory
    raw_zip = bytearray(zip_mixed_methods.read_bytes())
    # LFH compression method is at offset 8..10
    raw_zip[8:10] = struct.pack("<H", 93)
    # Central Directory entry starts with PK\x01\x02; method is at +10..+12
    cd_off = raw_zip.index(b"PK\x01\x02")
    raw_zip[cd_off + 10 : cd_off + 12] = struct.pack("<H", 93)
    zip_mixed_methods.write_bytes(bytes(raw_zip))
    assert ep.guess_can_open(zip_mixed_methods) is True
    assert ep.guess_can_open(bytes(raw_zip)) is True

    # ZIP with an encrypted flag on member 0 followed by a readable GRIB2 member 1
    zip_encrypted_first = tmp_path / "encrypted_first.zip"
    with zipfile.ZipFile(zip_encrypted_first, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("secret.bin", b"not_grib_encrypted_bytes")
        zf.writestr("readable_payload.bin", raw_g2)
    raw_enc_zip = bytearray(zip_encrypted_first.read_bytes())
    # Set bit 0 (encrypted flag) in LFH general purpose bit flag (offset 6..8) and CD (+8..+10)
    raw_enc_zip[6:8] = struct.pack("<H", struct.unpack_from("<H", raw_enc_zip, 6)[0] | 0x1)
    cd_enc_off = raw_enc_zip.index(b"PK\x01\x02")
    raw_enc_zip[cd_enc_off + 8 : cd_enc_off + 10] = struct.pack(
        "<H", struct.unpack_from("<H", raw_enc_zip, cd_enc_off + 8)[0] | 0x1
    )
    zip_encrypted_first.write_bytes(bytes(raw_enc_zip))
    assert ep.guess_can_open(zip_encrypted_first) is True
