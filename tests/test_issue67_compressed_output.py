"""Tests for Issue #67: transparent compressed output (.grib.gz / .grib.zst) and progress."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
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


def _decompress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd as py_zstd  # Python 3.14+ stdlib

        return py_zstd.decompress(data)
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is not None:
            proc = subprocess.run(
                [zstd_bin, "-d", "-q", "-c", "-"],
                input=data,
                capture_output=True,
                check=True,
            )
            return proc.stdout
        return b""


def _has_external_zstd() -> bool:
    try:
        from compression import zstd as _py_zstd  # noqa: F401

        return True
    except ImportError:
        return shutil.which("zstd") is not None


def _make_sample_dataset() -> xr.Dataset:
    lats = np.array([45.0, 30.0, 15.0, 0.0], dtype=np.float64)
    lons = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    levels = np.array([500.0, 850.0], dtype=np.float64)

    jj, ii = np.meshgrid(np.arange(lats.size), np.arange(lons.size), indexing="ij")
    t_vals = np.stack(
        [
            250.0 + 2.0 * jj + 0.5 * ii,
            275.0 + 1.5 * jj + 0.5 * ii,
        ],
        axis=0,
    )
    t_vals[0, 1, 2] = np.nan
    z_vals = np.stack(
        [
            5400.0 + 10.0 * jj + 3.0 * ii,
            1450.0 + 8.0 * jj + 2.0 * ii,
        ],
        axis=0,
    )
    return xr.Dataset(
        {
            "t": xr.DataArray(
                t_vals,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
            ),
            "z": xr.DataArray(
                z_vals,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
            ),
        },
        attrs={"GRIB_dataDate": 20260701, "GRIB_dataTime": 1200, "GRIB_centre": "ecmf"},
    )


def _assert_datasets_bit_exact(actual: xr.Dataset, expected: xr.Dataset) -> None:
    assert set(actual.data_vars) == set(expected.data_vars)
    for v in expected.data_vars:
        a = actual[v].values
        e = expected[v].values
        np.testing.assert_array_equal(np.isnan(a), np.isnan(e))
        diff = np.abs(a - e)
        finite = np.isfinite(diff)
        assert float(np.max(diff[finite])) == 0.0


@pytest.mark.parametrize(
    ("suffix", "expected_magic"),
    [
        (".grib.gz", b"\x1f\x8b"),
        (".grib2.gz", b"\x1f\x8b"),
        (".grib.zst", b"\x28\xb5\x2f\xfd"),
        (".grib2.zst", b"\x28\xb5\x2f\xfd"),
    ],
)
def test_to_grib_compressed_extensions_and_roundtrip(
    tmp_path: Path,
    suffix: str,
    expected_magic: bytes,
) -> None:
    ds = _make_sample_dataset()
    plain_path = tmp_path / "ref.grib2"
    gribx.to_grib(ds, plain_path, packing="ieee", precision=2)
    ref_ds = gribx.open_dataset(plain_path).load()
    ref_raw = plain_path.read_bytes()

    out_path = tmp_path / f"sample{suffix}"
    gribx.to_grib(ds, out_path, packing="ieee", precision=2)
    raw = out_path.read_bytes()
    assert raw[: len(expected_magic)] == expected_magic

    ds_back = gribx.open_dataset(out_path).load()
    _assert_datasets_bit_exact(ds_back, ref_ds)

    if suffix.endswith(".gz"):
        decompressed = gzip.decompress(raw)
        assert decompressed == ref_raw
        idx_dec = gribx.GribIndex.from_bytes(decompressed)
        assert len(idx_dec) == 4
    elif _has_external_zstd():
        decompressed = _decompress_zstd(raw)
        assert decompressed == ref_raw
        idx_dec = gribx.GribIndex.from_bytes(decompressed)
        assert len(idx_dec) == 4

    # Also test template_path cloning & bundle_submessages into compressed output
    tpl_out = tmp_path / f"tpl_cloned{suffix}"
    gribx.to_grib(ds, tpl_out, template=plain_path, bundle_submessages=True)
    assert tpl_out.read_bytes()[: len(expected_magic)] == expected_magic
    _assert_datasets_bit_exact(gribx.open_dataset(tpl_out).load(), ref_ds)


@pytest.mark.parametrize("suffix", [".grib.gz", ".grib2.gz", ".grib.zst", ".grib2.zst"])
def test_gribwriter_compressed_and_counters(tmp_path: Path, suffix: str) -> None:
    ds = _make_sample_dataset()
    plain_path = tmp_path / "ref.grib2"
    gribx.to_grib(ds, plain_path, packing="simple", bits_per_value=16)
    ref_bytes = plain_path.read_bytes()
    ref_idx = gribx.GribIndex.from_bytes(ref_bytes)

    out_path = tmp_path / f"stream{suffix}"
    with gribx.GribWriter(out_path, no_warn=True) as w:
        assert w.compression == ("gzip" if suffix.endswith(".gz") else "zstd")
        w.write_array(ds["t"], packing="simple", bits_per_value=16)
        w.write_array(ds["z"], packing="simple", bits_per_value=16)

    assert w.closed
    assert w.message_count == 4
    assert w.raw_bytes_written == w.bytes_written == len(ref_bytes)
    assert w.compressed_bytes_written == out_path.stat().st_size
    assert 0 < w.compressed_bytes_written < w.raw_bytes_written

    got_idx = gribx.GribIndex.open(str(out_path))
    assert len(got_idx) == len(ref_idx)
    for i in range(len(ref_idx)):
        np.testing.assert_allclose(
            got_idx.decode_one(i, dtype="float64"),
            ref_idx.decode_one(i, dtype="float64"),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
        )


def test_explicit_compression_overrides_and_level_validation(tmp_path: Path) -> None:
    ds = _make_sample_dataset()

    # Explicit compression="none" on .gz path produces uncompressed GRIB
    plain_on_gz = tmp_path / "uncompressed.grib2.gz"
    gribx.to_grib(ds, plain_on_gz, compression="none")
    assert plain_on_gz.read_bytes()[:4] == b"GRIB"
    assert len(gribx.GribIndex.from_bytes(plain_on_gz.read_bytes())) == 4

    # Explicit compression="gzip" / "zstd" on plain .grib2 path
    gz_on_plain = tmp_path / "actually_gzip.grib2"
    gribx.to_grib(ds, gz_on_plain, compression="gzip", compression_level=9)
    gz_bytes = gz_on_plain.read_bytes()
    assert gz_bytes[:2] == b"\x1f\x8b"
    assert len(gribx.GribIndex.from_bytes(gzip.decompress(gz_bytes))) == 4

    zst_on_plain = tmp_path / "actually_zstd.grib2"
    gribx.to_grib(ds, zst_on_plain, compression="zstd", compression_level=19)
    zst_bytes = zst_on_plain.read_bytes()
    assert zst_bytes[:4] == b"\x28\xb5\x2f\xfd"
    assert len(gribx.GribIndex.open(str(zst_on_plain))) == 4

    # Fast level vs high level
    gz_fast = tmp_path / "fast.grib.gz"
    gribx.to_grib(ds, gz_fast, compression="gzip", compression_level=1)
    assert len(gribx.GribIndex.open(str(gz_fast))) == 4

    # Validation guards
    with pytest.raises(ValueError, match="unsupported compression"):
        gribx.to_grib(ds, tmp_path / "bad.grib2", compression="lz4")
    with pytest.raises(ValueError, match="gzip compression_level"):
        gribx.to_grib(ds, tmp_path / "bad.grib.gz", compression_level=10)
    with pytest.raises(ValueError, match="zstd compression_level"):
        gribx.to_grib(ds, tmp_path / "bad.grib.zst", compression_level=23)
    with pytest.raises(ValueError, match="zstd compression_level"):
        gribx.GribWriter(tmp_path / "bad2.grib.zst", compression_level=0)


@pytest.mark.parametrize("ext", [".grib.gz", ".grib.zst"])
def test_multi_member_append_roundtrip(tmp_path: Path, ext: str) -> None:
    ds = _make_sample_dataset()
    out = tmp_path / f"append_multi{ext}"

    gribx.to_grib(ds, out, variables=["t"], packing="ieee", precision=2, mode="wb")
    gribx.to_grib(ds, out, variables=["z"], packing="ieee", precision=2, mode="ab")

    with gribx.GribWriter(out, append=True, no_warn=True) as w:
        w.write_array(ds["t"].isel(isobaricInhPa=0), packing="ieee", precision=2)

    idx = gribx.GribIndex.open(str(out))
    assert len(idx) == 5
    metas = idx.metadata()
    assert [m["shortName"] for m in metas] == ["t", "t", "z", "z", "t"]

    raw = out.read_bytes()
    if ext.endswith(".gz"):
        dec = gzip.decompress(raw)
        assert len(gribx.GribIndex.from_bytes(dec)) == 5
    elif _has_external_zstd():
        dec = _decompress_zstd(raw)
        assert len(gribx.GribIndex.from_bytes(dec)) == 5


def test_jump_info_rejected_and_atomic_cleanup_on_error(tmp_path: Path) -> None:
    ds = _make_sample_dataset()
    gz_path = tmp_path / "no_jump.grib.gz"
    zst_path = tmp_path / "no_jump.grib.zst"

    with pytest.raises(ValueError, match="compression"):
        gribx.to_grib(ds, gz_path, return_jump_info=True)
    with pytest.raises(ValueError, match="compression"):
        gribx.to_grib(ds, zst_path, jump_info_path=tmp_path / "sidecar.json")
    with pytest.raises(ValueError, match="compression"):
        gribx.GribWriter(gz_path, collect_jump_info=True)
    with pytest.raises(ValueError, match="compression"):
        gribx.GribWriter(zst_path, jump_info_path=tmp_path / "sidecar.json")

    # Atomic cleanup on error preserves existing target and deletes .tmp files
    sentinel = b"existing-sentinel"
    gz_path.write_bytes(sentinel)
    with pytest.raises(RuntimeError, match="boom"):
        with gribx.GribWriter(gz_path, atomic=True, no_warn=True) as w:
            w.write_array(ds["t"])
            raise RuntimeError("boom")
    assert gz_path.read_bytes() == sentinel
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]


def test_repack_and_filter_compressed_outputs(tmp_path: Path) -> None:
    ds = _make_sample_dataset()
    src = tmp_path / "src.grib2"
    gribx.to_grib(ds, src, packing="ieee", precision=2)
    ref_ds = gribx.open_dataset(src).load()

    # repack_grib -> .grib2.gz and .grib2.zst
    rep_gz = tmp_path / "repacked.grib2.gz"
    rep_zst = tmp_path / "repacked.grib2.zst"
    r1 = gribx.repack_grib(src, rep_gz, packing="grid_ccsds", bits_per_value=16)
    r2 = gribx.repack_grib(src, rep_zst, packing="grid_simple", bits_per_value=24, compression_level=5)
    assert r1["written_messages"] == 4
    assert r2["written_messages"] == 4
    assert rep_gz.read_bytes()[:2] == b"\x1f\x8b"
    assert rep_zst.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    assert len(gribx.GribIndex.open(str(rep_gz))) == 4
    assert len(gribx.GribIndex.open(str(rep_zst))) == 4

    # filter_grib single-pass passthrough with rule template -> .grib.gz & .grib.zst
    split_tpl = str(tmp_path / "split_[shortName].grib.gz")
    f_rep = gribx.filter_grib(src, output=split_tpl)
    assert f_rep["written_messages"] == 4
    t_gz = tmp_path / "split_t.grib.gz"
    z_gz = tmp_path / "split_z.grib.gz"
    assert t_gz.read_bytes()[:2] == b"\x1f\x8b"
    assert z_gz.read_bytes()[:2] == b"\x1f\x8b"
    assert len(gribx.GribIndex.from_bytes(gzip.decompress(t_gz.read_bytes()))) == 2
    assert len(gribx.GribIndex.from_bytes(gzip.decompress(z_gz.read_bytes()))) == 2

    # filter_grib mutating + append on .grib.zst
    mut_zst = tmp_path / "mutated.grib.zst"
    gribx.filter_grib(src, where="shortName=t", set_keys={"centre": "kwbc"}, output=mut_zst)
    gribx.filter_grib(src, where="shortName=z", output=mut_zst, append=True)
    idx_mut = gribx.GribIndex.open(str(mut_zst))
    assert len(idx_mut) == 4
    assert [m["centre"] for m in idx_mut.metadata()] == ["kwbc", "kwbc", "ecmf", "ecmf"]

    # filter_grib explicit compression="none" on .gz path
    override_gz = tmp_path / "plain_override.grib2.gz"
    gribx.filter_grib(src, output=override_gz, compression="none")
    assert override_gz.read_bytes()[:4] == b"GRIB"
    _assert_datasets_bit_exact(gribx.open_dataset(override_gz).load(), ref_ds)


def test_cli_repack_copy_set_compressed_and_progress(tmp_path: Path) -> None:
    ds = _make_sample_dataset()
    src = tmp_path / "cli_src.grib2"
    gribx.to_grib(ds, src, packing="ieee", precision=2)

    # 1. repack --compression zstd --compression-level 3 --progress --json
    rep_zst = tmp_path / "cli_repack.grib2.zst"
    p_rep = _run_cli(
        "repack",
        str(src),
        str(rep_zst),
        "--packing",
        "grid_simple",
        "--compression",
        "zstd",
        "--compression-level",
        "3",
        "--progress",
        "--json",
    )
    rep_json = json.loads(p_rep.stdout)
    assert rep_json["written_messages"] == 4
    assert rep_zst.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    assert "ETA=done" in p_rep.stderr
    assert "zstd" in p_rep.stderr
    assert "\x1b[" not in p_rep.stderr

    # 2. copy -> .grib.gz with --progress --json
    copy_gz = tmp_path / "cli_copy.grib.gz"
    p_copy = _run_cli(
        "copy",
        str(src),
        str(copy_gz),
        "-w",
        "shortName=t",
        "--progress",
        "--json",
    )
    copy_json = json.loads(p_copy.stdout)
    assert copy_json["written_messages"] == 2
    assert copy_gz.read_bytes()[:2] == b"\x1f\x8b"
    assert "ETA=done" in p_copy.stderr
    assert len(gribx.GribIndex.open(str(copy_gz))) == 2

    # 3. set -> .grib.gz and explicit --compression none with --progress --json
    set_gz = tmp_path / "cli_set.grib.gz"
    p_set = _run_cli(
        "set",
        str(src),
        "-o",
        str(set_gz),
        "-s",
        "centre=kwbc",
        "--compression-level",
        "6",
        "--progress",
        "--json",
    )
    set_json = json.loads(p_set.stdout)
    assert set_json["modified_messages"] == 4
    assert set_gz.read_bytes()[:2] == b"\x1f\x8b"
    assert "ETA=done" in p_set.stderr
    idx_set = gribx.GribIndex.open(str(set_gz))
    assert all(m["centre"] == "kwbc" for m in idx_set.metadata())

    set_none = tmp_path / "cli_set_none.grib.gz"
    _run_cli(
        "set",
        str(src),
        "-o",
        str(set_none),
        "-s",
        "centre=edzw",
        "--compression",
        "none",
        "--no-progress",
        "--quiet",
    )
    assert set_none.read_bytes()[:4] == b"GRIB"


def test_progress_callable_and_stderr_across_apis(tmp_path: Path) -> None:
    ds = _make_sample_dataset()
    src = tmp_path / "prog_src.grib2"
    gribx.to_grib(ds, src, packing="simple", bits_per_value=16)

    def _assert_events(events: list[dict[str, Any]], expected_msgs: int, expect_compressed: bool) -> None:
        assert events, "expected at least one progress callback event"
        last = events[-1]
        assert set(last.keys()) == {
            "messages_done",
            "messages_total",
            "raw_bytes",
            "compressed_bytes",
            "elapsed_s",
            "done",
        }
        assert last["done"] is True
        assert last["messages_done"] == expected_msgs
        assert last["messages_total"] == expected_msgs
        assert last["raw_bytes"] > 0
        assert last["compressed_bytes"] > 0
        if expect_compressed:
            assert last["compressed_bytes"] < last["raw_bytes"]
        assert last["elapsed_s"] >= 0.0

    # 1. to_grib callback
    ev_to: list[dict[str, Any]] = []
    gribx.to_grib(ds, tmp_path / "p_to.grib.zst", progress=ev_to.append)
    _assert_events(ev_to, 4, expect_compressed=True)

    # 2. GribWriter callback
    ev_gw: list[dict[str, Any]] = []
    with gribx.GribWriter(tmp_path / "p_gw.grib.gz", progress=ev_gw.append, no_warn=True) as w:
        w.write_array(ds["t"])
        w.write_array(ds["z"])
    _assert_events(ev_gw, 4, expect_compressed=True)

    # 3. repack_grib callback
    ev_rep: list[dict[str, Any]] = []
    gribx.repack_grib(src, tmp_path / "p_rep.grib.zst", packing="grid_simple", progress=ev_rep.append)
    _assert_events(ev_rep, 4, expect_compressed=True)

    # 4. filter_grib callback (passthrough)
    ev_flt: list[dict[str, Any]] = []
    gribx.filter_grib(src, output=tmp_path / "p_flt.grib.gz", progress=ev_flt.append)
    _assert_events(ev_flt, 4, expect_compressed=True)

    # 5. progress=True writes pure-Rust stderr progress line with zero GIL overhead
    code = f"""
import gribx
ds = gribx.open_dataset({str(src)!r}).load()
gribx.to_grib(ds, {str(tmp_path / 'subproc_prog.grib.zst')!r}, progress=True)
with gribx.GribWriter({str(tmp_path / 'subproc_gw.grib.gz')!r}, progress=True) as w:
    w.write_array(ds["t"])
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert "WRITE" in proc.stderr
    assert "ETA=done" in proc.stderr
    assert "zstd" in proc.stderr
    assert "gzip" in proc.stderr
    assert "\x1b[" not in proc.stderr
