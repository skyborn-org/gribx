"""Tests for PEP 562 lazy imports, zero heavy deps on CLI/filter, and single-pass streaming filter."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    return env


def _run_py(code: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _make_grid(ni: int = 16, nj: int = 9) -> dict[str, Any]:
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


def _make_field(nj: int, ni: int, seed: int) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    return np.round(260.0 + 10.0 * np.sin(0.2 * jj + 0.1 * seed) + 5.0 * np.cos(0.15 * ii), 2).ravel()


def _write_sample_grib(path: Path, *, hours: int = 24, levels: tuple[int, ...] = (500, 850)) -> None:
    import gribx

    ni, nj = 16, 9
    grid = _make_grid(ni, nj)
    chunks: list[bytes] = []
    for hour in range(hours):
        for level in levels:
            for sn in ("t", "z"):
                vals = _make_field(nj, ni, seed=hour * 10 + level + (0 if sn == "t" else 7))
                chunks.append(
                    gribx.encode_grib2_message(
                        vals,
                        {
                            **grid,
                            "shortName": sn,
                            "typeOfLevel": "isobaricInhPa",
                            "level": level,
                            "dataDate": 20240701,
                            "dataTime": hour * 100,
                            "step": 0,
                        },
                        packing="simple",
                        bits_per_value=16,
                    )
                )
    path.write_bytes(b"".join(chunks))


def test_import_gribx_lazy_no_heavy_deps_and_low_peak_rss() -> None:
    code = """
import pathlib, resource, sys
import gribx
heavy = sorted({"numpy", "xarray", "pandas"} & set(sys.modules))
assert not heavy, f"heavy modules imported on import gribx: {heavy}"
# Linux fork+exec preserves the parent's hiwater_rss in RUSAGE_SELF, so read VmHWM when available.
rss_mib = None
if sys.platform.startswith("linux"):
    status_path = pathlib.Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                rss_mib = int(line.split()[1]) / 1024.0
                break
if rss_mib is None:
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = raw_rss / (1024.0 * 1024.0) if sys.platform == "darwin" else raw_rss / 1024.0
assert rss_mib < 75.0, f"Peak RSS too high on import gribx: {rss_mib:.2f} MiB"
print(f"RSS_MIB={rss_mib:.2f}")
"""
    res = _run_py(code)
    assert "RSS_MIB=" in res.stdout


def test_filter_inspect_and_cli_do_not_import_heavy_deps(tmp_path: Path) -> None:
    src_grib = tmp_path / "sample.grib2"
    _write_sample_grib(src_grib, hours=2, levels=(500,))

    out_grib = tmp_path / "filtered_py.grib2"
    py_code = f"""
import sys
import gribx
headers = gribx.inspect_grib({str(src_grib)!r})
assert len(headers) == 4
rep = gribx.filter_grib({str(src_grib)!r}, where="shortName == 't'", output={str(out_grib)!r})
assert rep["written_messages"] == 2
heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy modules imported by inspect/filter: {{heavy}}"
"""
    _run_py(py_code)
    assert out_grib.exists()

    # Run `python3 -B -m gribx.cli ls` and `filter` and verify sys.modules does not include numpy/xarray/pandas
    cli_out = tmp_path / "filtered_cli.grib2"
    for cli_args in (
        ["ls", str(src_grib), "--json"],
        ["filter", str(src_grib), "--where", "shortName == 't'", "-o", str(cli_out), "--json"],
    ):
        probe = (
            "import runpy, sys; "
            f"sys.argv = ['gribx.cli', *{cli_args!r}]; "
            "rc = 0\n"
            "try:\n"
            "    runpy.run_module('gribx.cli', run_name='__main__')\n"
            "except SystemExit as exc:\n"
            "    rc = int(exc.code or 0)\n"
            "assert rc == 0, f'CLI failed with rc={rc}'\n"
            "heavy = sorted({'numpy', 'xarray', 'pandas'} & set(sys.modules))\n"
            "assert not heavy, f'heavy modules imported by CLI: {heavy}'\n"
        )
        _run_py(probe)
    assert cli_out.exists()


def test_all_exports_resolve_cache_and_xarray_plugin(tmp_path: Path) -> None:
    from gribx import _defs, hypercube

    assert hypercube.defs_list_or_none is _defs.defs_list_or_none
    assert _defs.defs_list_or_none(("a", "b")) == ["a", "b"]
    assert _defs.defs_list_or_none(None) is None

    # Verify every __all__ symbol resolves via getattr and appears in __dir__, in an isolated subprocess
    resolve_code = """
import gribx
d = dir(gribx)
for sym in gribx.__all__:
    assert sym in d, f"{sym} missing from dir(gribx)"
    obj = getattr(gribx, sym)
    assert obj is not None or sym == "__version__"
    assert sym in gribx.__dict__, f"{sym} not cached in gribx.__dict__"
print("ALL_EXPORTS_OK", len(gribx.__all__))
"""
    res = _run_py(resolve_code)
    assert "ALL_EXPORTS_OK" in res.stdout

    # Verify xr.open_dataset(..., engine="gribx") works cleanly in a fresh subprocess
    src_grib = tmp_path / "xr_check.grib2"
    _write_sample_grib(src_grib, hours=2, levels=(500, 850))
    xr_code = f"""
import xarray as xr
ds = xr.open_dataset({str(src_grib)!r}, engine="gribx")
try:
    assert "t" in ds and "z" in ds
    assert ds["t"].shape == (2, 2, 9, 16)
finally:
    ds.close()
"""
    _run_py(xr_code)

    # Also verify in-process xarray plugin matches direct open_file
    ds = xr.open_dataset(src_grib, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    try:
        assert ds["t"].shape == (2, 2, 9, 16)
        assert float(ds["t"].mean()) > 200.0
    finally:
        ds.close()


def test_missing_gribx_rs_fallback_stubs() -> None:
    code = """
import importlib.abc
import sys

class BlockRs(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "gribx._gribx_rs":
            raise ImportError("mocked missing _gribx_rs")
        return None

sys.meta_path.insert(0, BlockRs())
import gribx
import gribx.cli

assert not ({"numpy", "xarray", "pandas"} & set(sys.modules))
assert isinstance(gribx.__version__, str)
for fn, args in (
    (gribx.filter_grib, ("in.grib2",)),
    (gribx.inspect_grib, ("in.grib2",)),
    (gribx.repack_grib, ("in.grib2", "out.grib2")),
    (gribx.compare_grib, ("a.grib2", "b.grib2")),
    (gribx.GribIndex.open, ("in.grib2",)),
):
    try:
        fn(*args)
    except RuntimeError as exc:
        assert "not built" in str(exc)
    else:
        raise AssertionError(f"Expected RuntimeError for {fn}")
"""
    _run_py(code)


def test_stream_filter_24h_switch_append_atomic_and_async(tmp_path: Path) -> None:
    import gribx

    src_grib = tmp_path / "bundle_24h.grib2"
    _write_sample_grib(src_grib, hours=24, levels=(500,))

    # 1. 24-hour O(1) switch split with atomic=True
    split_dir = tmp_path / "split_24h"
    split_dir.mkdir()
    branches = "\n".join(
        f'  {"if" if h == 0 else "else if"} (dataTime == {h * 100:04d}) {{ write "{split_dir.as_posix()}/h_{h:02d}.grib2"; }}'
        for h in range(24)
    )
    rules = f'if (shortName is "t") {{\n{branches}\n}}\n'

    rep = gribx.filter_grib(src_grib, rules=rules, atomic=True)
    assert rep["total_messages"] == 48
    assert rep["matched_messages"] == 24
    assert rep["written_messages"] == 24
    assert rep["used_passthrough"] is True
    assert rep["used_switch_fast_path"] is True
    assert len(rep["output_files"]) == 24
    assert not list(split_dir.glob("*.tmp.*"))

    for h in range(24):
        p = split_dir / f"h_{h:02d}.grib2"
        assert p.exists()
        hdrs = gribx.inspect_grib(p)
        assert len(hdrs) == 1
        assert hdrs[0]["shortName"] == "t"
        assert hdrs[0]["dataTime"] == h * 100

    # Optional SHA256 parity vs ecCodes grib_filter if installed
    grib_filter_bin = shutil.which("grib_filter")
    if grib_filter_bin is not None:
        ecc_dir = tmp_path / "ecc_24h"
        ecc_dir.mkdir()
        ecc_branches = "\n".join(
            f'  {"if" if h == 0 else "else if"} (dataTime == {h * 100:04d}) {{ write "{ecc_dir.as_posix()}/h_{h:02d}.grib2"; }}'
            for h in range(24)
        )
        ecc_rule = tmp_path / "ecc_24h.rules"
        ecc_rule.write_text(
            f'if (shortName is "t") {{\n{ecc_branches}\n}}\n',
            encoding="utf-8",
        )
        subprocess.run([grib_filter_bin, str(ecc_rule), str(src_grib)], check=True, timeout=15)
        for h in range(24):
            g_sha = hashlib.sha256((split_dir / f"h_{h:02d}.grib2").read_bytes()).hexdigest()
            e_sha = hashlib.sha256((ecc_dir / f"h_{h:02d}.grib2").read_bytes()).hexdigest()
            assert g_sha == e_sha

    # 2. append=True preserves existing bytes and appends matching messages
    h0_path = split_dir / "h_00.grib2"
    first_bytes = h0_path.read_bytes()
    rep_append = gribx.filter_grib(
        src_grib,
        where="shortName == 't' && dataTime == 0",
        output=h0_path,
        append=True,
        atomic=True,
    )
    assert rep_append["written_messages"] == 1
    assert h0_path.read_bytes() == first_bytes + first_bytes
    assert len(gribx.inspect_grib(h0_path)) == 2

    # 3. filter_grib_async parity with sync filter_grib
    async_dir = tmp_path / "split_async"
    async_dir.mkdir()
    async_branches = "\n".join(
        f'  {"if" if h == 0 else "else if"} (dataTime == {h * 100:04d}) {{ write "{async_dir.as_posix()}/h_{h:02d}.grib2"; }}'
        for h in range(24)
    )
    async_rules = f'if (shortName is "t") {{\n{async_branches}\n}}\n'
    rep_async = asyncio.run(gribx.filter_grib_async(src_grib, rules=async_rules, atomic=True))
    assert rep_async["written_messages"] == 24
    assert rep_async["used_passthrough"] is True
    for h in range(1, 24):
        assert (async_dir / f"h_{h:02d}.grib2").read_bytes() == (split_dir / f"h_{h:02d}.grib2").read_bytes()


def test_stream_filter_over_64_destinations_lru_eviction(tmp_path: Path) -> None:
    import gribx

    # 72 distinct levels * 2 visits per level = 144 messages, forcing > 64 LRU evictions and reopens
    ni, nj = 8, 5
    grid = _make_grid(ni, nj)
    src_grib = tmp_path / "many_dests.grib2"
    levels = list(range(100, 172))  # 72 distinct levels
    expected_by_level: dict[int, bytes] = {lvl: b"" for lvl in levels}

    chunks: list[bytes] = []
    for round_idx in range(2):
        for lvl in levels:
            vals = _make_field(nj, ni, seed=lvl + round_idx * 100)
            raw = gribx.encode_grib2_message(
                vals,
                {
                    **grid,
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": lvl,
                    "dataDate": 20240701,
                    "dataTime": round_idx * 100,
                    "step": 0,
                },
                packing="simple",
                bits_per_value=16,
            )
            chunks.append(raw)
            expected_by_level[lvl] += raw
    src_grib.write_bytes(b"".join(chunks))

    out_dir = tmp_path / "out_72"
    out_dir.mkdir()
    rep = gribx.filter_grib(
        src_grib,
        output=f"{out_dir.as_posix()}/lvl_[level].grib2",
        atomic=True,
    )
    assert rep["total_messages"] == 144
    assert rep["written_messages"] == 144
    assert rep["used_passthrough"] is True
    assert len(rep["output_files"]) == 72
    assert not list(out_dir.glob("*.tmp.*"))

    for lvl in levels:
        p = out_dir / f"lvl_{lvl}.grib2"
        assert p.exists()
        assert p.read_bytes() == expected_by_level[lvl]
        hdrs = gribx.inspect_grib(p)
        assert [h["dataTime"] for h in hdrs] == [0, 100]
