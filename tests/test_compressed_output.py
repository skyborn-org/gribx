"""Tests for transparent compressed output (.grib.gz / .grib.zst) and progress."""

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


def _subproc_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    if extra:
        env.update(extra)
    return env


def _run_cli(
    *cli_args: str,
    check: bool = True,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(env_extra),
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
gribx.to_grib(ds, {str(tmp_path / "subproc_prog.grib.zst")!r}, progress=True)
with gribx.GribWriter({str(tmp_path / "subproc_gw.grib.gz")!r}, progress=True) as w:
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


def test_progress_modes_env_overrides_and_validation(tmp_path: Path) -> None:
    ds = _make_sample_dataset()
    src = tmp_path / "modes_src.grib2"
    gribx.to_grib(ds, src, packing="simple", bits_per_value=16)

    with pytest.raises(ValueError, match="progress mode"):
        gribx.to_grib(ds, tmp_path / "bad_mode.grib2", progress="bogus")
    with pytest.raises(TypeError, match="progress must be"):
        gribx.to_grib(ds, tmp_path / "bad_type.grib2", progress=123)  # type: ignore[arg-type]

    # progress="line", "off", "auto" + GRIBX_PROGRESS=off / line + progress=False never turned on by env
    script = f"""
import gribx
ds = gribx.open_dataset({str(src)!r}).load()
gribx.to_grib(ds, {str(tmp_path / "mode_off.grib.zst")!r}, progress="off")
gribx.to_grib(ds, {str(tmp_path / "mode_line.grib.zst")!r}, progress="line")
gribx.to_grib(ds, {str(tmp_path / "mode_auto.grib.gz")!r}, progress="auto")
"""
    p_normal = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert p_normal.returncode == 0, p_normal.stderr
    assert "\r" not in p_normal.stderr
    lines = [ln for ln in p_normal.stderr.splitlines() if ln.strip()]
    assert not any("mode_off.grib.zst" in ln for ln in lines)
    assert any("mode_line.grib.zst" in ln and "[pid=" in ln and "ETA=done" in ln for ln in lines)
    assert any("mode_auto.grib.gz" in ln and "[pid=" in ln and "ETA=done" in ln for ln in lines)

    # GRIBX_PROGRESS=off suppresses progress=True and progress="line"
    p_env_off = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env({"GRIBX_PROGRESS": "off"}),
    )
    assert p_env_off.returncode == 0, p_env_off.stderr
    assert p_env_off.stderr == ""

    # GRIBX_PROGRESS=line must NOT enable progress when progress=False
    quiet_script = f"""
import gribx
ds = gribx.open_dataset({str(src)!r}).load()
gribx.to_grib(ds, {str(tmp_path / "stay_quiet.grib.zst")!r}, progress=False)
with gribx.GribWriter({str(tmp_path / "stay_quiet_gw.grib.gz")!r}, progress=False) as w:
    w.write_array(ds["t"])
"""
    p_quiet = subprocess.run(
        [sys.executable, "-B", "-c", quiet_script],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env({"GRIBX_PROGRESS": "line"}),
    )
    assert p_quiet.returncode == 0, p_quiet.stderr
    assert p_quiet.stderr == ""

    # CLI --progress-mode line and gribx filter --progress --compression
    cli_line_out = tmp_path / "cli_mode_line.grib.zst"
    p_cli_line = _run_cli(
        "repack",
        str(src),
        str(cli_line_out),
        "--progress-mode",
        "line",
        "--quiet",
    )
    assert "\r" not in p_cli_line.stderr
    assert "[pid=" in p_cli_line.stderr
    assert "cli_mode_line.grib.zst" in p_cli_line.stderr
    assert "ETA=done" in p_cli_line.stderr

    flt_out = tmp_path / "cli_filter_prog.grib.gz"
    p_flt = _run_cli(
        "filter",
        str(src),
        "-w",
        "shortName=t",
        "-o",
        str(flt_out),
        "--compression",
        "gzip",
        "--progress",
        "--json",
    )
    assert json.loads(p_flt.stdout)["written_messages"] == 2
    assert flt_out.read_bytes()[:2] == b"\x1f\x8b"
    assert "ETA=done" in p_flt.stderr


def test_progress_concurrency_subprocesses_multiprocessing_and_threads(tmp_path: Path) -> None:
    import re

    ds = _make_sample_dataset()
    src = tmp_path / "conc_src.grib2"
    gribx.to_grib(ds, src, packing="simple", bits_per_value=16)

    # 1. 4-way concurrent CLI subprocesses sharing a single captured stderr pipe
    r_fd, w_fd = os.pipe()
    procs: list[subprocess.Popen[str]] = []
    outs = [tmp_path / f"sub_conc_{i}.grib.zst" for i in range(4)]
    try:
        for out in outs:
            p = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "gribx.cli",
                    "repack",
                    str(src),
                    str(out),
                    "--packing",
                    "grid_simple",
                    "--progress",
                    "--quiet",
                ],
                stdout=subprocess.PIPE,
                stderr=w_fd,
                text=True,
                env=_subproc_env(),
            )
            procs.append(p)
    finally:
        os.close(w_fd)

    chunks: list[bytes] = []
    with os.fdopen(r_fd, "rb") as rf:
        while True:
            buf = rf.read(4096)
            if not buf:
                break
            chunks.append(buf)
    for p in procs:
        out_txt, _ = p.communicate(timeout=30)
        assert p.returncode == 0, out_txt

    pipe_stderr = b"".join(chunks).decode("utf-8")
    assert "\r" not in pipe_stderr
    pipe_lines = [ln for ln in pipe_stderr.splitlines() if ln.strip()]
    assert len(pipe_lines) >= 4
    done_lines = [ln for ln in pipe_lines if "ETA=done" in ln]
    assert len(done_lines) == 4
    pids_seen: set[int] = set()
    for ln in pipe_lines:
        m = re.match(r"^\[pid=(\d+)\]\s+\S+\s+WRITE\s+\[[^\]]+\].*$", ln)
        assert m is not None, f"torn or malformed line: {ln!r}"
        pids_seen.add(int(m.group(1)))
    assert pids_seen == {p.pid for p in procs}

    # 2. multiprocessing child process detects non-MainProcess -> line mode with [pid=...]
    mp_script = tmp_path / "mp_worker_test.py"
    mp_out = tmp_path / "mp_child.grib.zst"
    mp_script.write_text(
        f"""
import multiprocessing as mp
import sys
sys.dont_write_bytecode = True
import gribx

def _worker(src_p: str, out_p: str) -> None:
    ds = gribx.open_dataset(src_p).load()
    gribx.to_grib(ds, out_p, progress=True)

if __name__ == "__main__":
    proc = mp.Process(target=_worker, args=({str(src)!r}, {str(mp_out)!r}))
    proc.start()
    proc.join(timeout=30)
    assert proc.exitcode == 0, f"child exited {{proc.exitcode}}"
""",
        encoding="utf-8",
    )
    p_mp = subprocess.run(
        [sys.executable, "-B", str(mp_script)],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert p_mp.returncode == 0, p_mp.stderr
    assert "\r" not in p_mp.stderr
    assert "[pid=" in p_mp.stderr
    assert "mp_child.grib.zst" in p_mp.stderr
    assert "ETA=done" in p_mp.stderr
    assert len(gribx.GribIndex.open(str(mp_out))) == 4

    # 3. Multi-threaded concurrent to_grib(..., progress=True)
    thr_outs = [tmp_path / f"thr_{i}.grib.zst" for i in range(4)]
    thr_script = f"""
from concurrent.futures import ThreadPoolExecutor
import gribx

ds = gribx.open_dataset({str(src)!r}).load()
outs = {[str(p) for p in thr_outs]!r}
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(gribx.to_grib, ds, p, progress=True) for p in outs]
    for f in futs:
        f.result()
"""
    p_thr = subprocess.run(
        [sys.executable, "-B", "-c", thr_script],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert p_thr.returncode == 0, p_thr.stderr
    assert "\r" not in p_thr.stderr
    thr_done = [ln for ln in p_thr.stderr.splitlines() if "ETA=done" in ln]
    assert len(thr_done) == 4
    for p in thr_outs:
        assert len(gribx.GribIndex.open(str(p))) == 4


def test_jump_info_sidecar_atomic_temp_creation_cleanup_and_concurrency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from gribx.writer import _write_jump_info_sidecar

    ds = _make_sample_dataset()
    src = tmp_path / "sidecar_src.grib2"
    gribx.to_grib(ds, src, packing="grid_complex", bits_per_value=16)
    ji_list = gribx.GribIndex.open(str(src)).build_jump_infos()
    assert len(ji_list) > 0

    # 1. Creates missing parent directory and cleans up unique temp files
    nested_dir = tmp_path / "nested" / "sub"
    sidecar = nested_dir / "jumps.json"
    _write_jump_info_sidecar(sidecar, ji_list)
    assert sidecar.exists()
    assert not [p for p in nested_dir.iterdir() if ".tmp." in p.name]

    # 2. Failed write preserves existing sidecar and leaves zero orphan .tmp files
    sentinel = '{"sentinel": true}'
    sidecar.write_text(sentinel, encoding="utf-8")
    monkeypatch.setattr(
        gribx.JumpInfo,
        "sidecar_to_json",
        staticmethod(lambda _infos: (_ for _ in ()).throw(RuntimeError("serialize boom"))),
    )
    with pytest.raises(RuntimeError, match="serialize boom"):
        _write_jump_info_sidecar(sidecar, ji_list)
    assert sidecar.read_text(encoding="utf-8") == sentinel
    assert not [p for p in nested_dir.iterdir() if ".tmp." in p.name]

    # 3. Concurrent writes to the same sidecar path succeed without mkstemp collision
    monkeypatch.undo()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_write_jump_info_sidecar, sidecar, ji_list) for _ in range(16)]
        for f in futs:
            f.result()
    assert not [p for p in nested_dir.iterdir() if ".tmp." in p.name]
    assert gribx.JumpInfo.sidecar_from_json(sidecar.read_text(encoding="utf-8"))

    # 4. JumpInfo.save (Rust atomic_write_string) also creates missing dirs & cleans unique temp files
    ji0 = ji_list[0]
    rs_dir = tmp_path / "rs_nested" / "sub"
    rs_out = rs_dir / "single.json"
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(ji0.save, rs_out) for _ in range(12)]
        for f in futs:
            f.result()
    assert rs_out.exists()
    assert not [p for p in rs_dir.iterdir() if ".tmp." in p.name]
    assert gribx.JumpInfo.from_json(rs_out.read_text(encoding="utf-8")).msg_index == ji0.msg_index
