"""Tests for unified CLI flags (--version, --pretty, --compression, --progress) and TTY guards."""

from __future__ import annotations

import argparse
from dataclasses import replace
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx import cli as gribx_cli

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _has_netcdf_backend() -> bool:
    return importlib.util.find_spec("xarray") is not None and any(
        importlib.util.find_spec(mod) is not None for mod in ("netCDF4", "h5netcdf", "scipy")
    )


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
        timeout=90,
        env=_subproc_env(),
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"CLI failed rc={proc.returncode}: {cli_args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _write_grib_bundle(path: Path, *, num_messages: int = 8, ni: int = 12, nj: int = 7) -> None:
    lat1, lat2 = 30.0, 0.0
    lon1, lon2 = 0.0, 55.0
    di = (lon2 - lon1) / (ni - 1)
    dj = abs(lat1 - lat2) / (nj - 1)
    base_meta: dict[str, Any] = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat1,
        "latitudeOfLastGridPointInDegrees": lat2,
        "longitudeOfFirstGridPointInDegrees": lon1,
        "longitudeOfLastGridPointInDegrees": lon2,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }
    grid = np.linspace(260.0, 300.0, ni * nj, dtype=np.float64)
    msgs: list[bytes] = []
    for i in range(num_messages):
        vals = grid + float(i)
        msgs.append(
            gribx.encode_grib2_message(
                vals,
                {
                    **base_meta,
                    "shortName": "t" if i % 2 == 0 else "z",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 500 + 50 * i,
                    "dataDate": 20240701,
                    "dataTime": 1200,
                    "step": 6 * (i + 1),
                },
                packing="simple",
                bits_per_value=16,
            )
        )
    path.write_bytes(b"".join(msgs))


def _collect_leaf_subparsers(
    parser: argparse.ArgumentParser,
    prefix: tuple[str, ...] = (),
) -> dict[tuple[str, ...], argparse.ArgumentParser]:
    out: dict[tuple[str, ...], argparse.ArgumentParser] = {}
    subparsers_actions = [
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    ]
    if not subparsers_actions:
        if prefix:
            out[prefix] = parser
        return out
    for sp_action in subparsers_actions:
        for name, subparser in sp_action.choices.items():
            out.update(_collect_leaf_subparsers(subparser, prefix + (name,)))
    return out


def _parser_option_strings(parser: argparse.ArgumentParser) -> set[str]:
    opts: set[str] = set()
    for action in parser._actions:
        opts.update(action.option_strings)
    return opts


def test_cli_version_flags() -> None:
    expected = f"gribx {gribx.__version__}"
    for flag in ("--version", "-V"):
        proc = _run_cli(flag)
        assert proc.returncode == 0
        assert proc.stdout.strip() == expected
        assert proc.stderr == ""


def test_all_json_subcommands_register_pretty_and_emit_indented_json(tmp_path: Path) -> None:
    parser = gribx_cli.build_parser()
    leaves = _collect_leaf_subparsers(parser)
    json_subcommands = {
        cmd: opts for cmd, opts in ((k, _parser_option_strings(p)) for k, p in leaves.items()) if "--json" in opts
    }
    assert len(json_subcommands) == 21
    missing_pretty = [cmd for cmd, opts in json_subcommands.items() if "--pretty" not in opts]
    assert missing_pretty == []

    bundle = tmp_path / "sample.grib2"
    _write_grib_bundle(bundle, num_messages=2, ni=6, nj=5)
    copy_out = tmp_path / "copied.grib2"
    filter_out = tmp_path / "filtered.grib2"
    repack_out = tmp_path / "repacked.grib2"
    set_out = tmp_path / "set.grib2"
    nc_out = tmp_path / "sample.nc"
    from_nc_out = tmp_path / "from_nc.grib2"
    db_path = tmp_path / "cat.sqlite"

    commands: list[list[str]] = [
        ["ls", str(bundle)],
        ["dump", str(bundle), "-n", "1"],
        ["copy", str(bundle), str(copy_out)],
        ["filter", str(bundle), "-w", "shortName=t", "-o", str(filter_out)],
        ["compare", str(bundle), str(copy_out)],
        ["repack", str(bundle), str(repack_out), "--packing", "grid_simple"],
        ["nearest", str(bundle), "--lat", "15.0", "--lon", "20.0", "-n", "1"],
        ["count", str(bundle)],
        ["set", str(bundle), "-o", str(set_out), "-s", "centre=kwbc"],
        ["get-data", str(bundle), "-n", "1", "--point-limit", "3"],
        ["stats", str(bundle), "-n", "1"],
        ["validate", str(bundle)],
        ["catalog", "build", str(bundle), "-d", str(db_path)],
        ["catalog", "update", str(db_path)],
        ["catalog", "ls", str(db_path)],
        ["catalog", "query", str(db_path), "-w", "shortName=t"],
        ["info", str(bundle)],
        ["doctor", "--path", str(tmp_path)],
    ]
    if _has_netcdf_backend():
        commands.extend(
            [
                ["to-netcdf", str(bundle), str(nc_out), "-w", "shortName=t"],
                ["from-netcdf", str(nc_out), str(from_nc_out)],
            ]
        )

    for argv in commands:
        compact = _run_cli(*argv, "--json")
        pretty = _run_cli(*argv, "--json", "--pretty")
        compact_obj = json.loads(compact.stdout)
        pretty_obj = json.loads(pretty.stdout)
        if argv[0] != "doctor":
            assert compact_obj == pretty_obj
        else:
            assert compact_obj["gribx_version"] == pretty_obj["gribx_version"]
        assert "\n" not in compact.stdout.strip()
        assert "\n" in pretty.stdout.strip()
        assert "  " in pretty.stdout


def test_to_netcdf_compression_codecs_and_legacy_integer_shim(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Unit-level resolution checks run unconditionally even without optional NetCDF backends.
    assert gribx_cli._resolve_netcdf_compression("auto", None) == (False, 0)
    assert gribx_cli._resolve_netcdf_compression("auto", 6) == (True, 6)
    assert gribx_cli._resolve_netcdf_compression("none", None) == (False, 0)
    assert gribx_cli._resolve_netcdf_compression("zlib", None) == (True, 4)
    assert gribx_cli._resolve_netcdf_compression("zlib", 4) == (True, 4)
    assert capsys.readouterr().err == ""

    assert gribx_cli._resolve_netcdf_compression("4", None) == (True, 4)
    legacy_err = capsys.readouterr().err
    assert "deprecated" in legacy_err.lower()
    assert "--compression zlib --compression-level 4" in legacy_err

    with pytest.raises(ValueError, match="unsupported to-netcdf --compression"):
        gribx_cli._resolve_netcdf_compression("bogus", None)
    with pytest.raises(ValueError, match="cannot combine legacy integer"):
        gribx_cli._resolve_netcdf_compression("4", 6)
    with pytest.raises(ValueError, match="0..9"):
        gribx_cli._resolve_netcdf_compression("zlib", 12)

    bundle = tmp_path / "nc_src.grib2"
    _write_grib_bundle(bundle, num_messages=2, ni=6, nj=5)

    if _has_netcdf_backend():
        # 1. Explicit string codec + integer level: --compression zlib --compression-level 4
        nc_zlib = tmp_path / "out_zlib.nc"
        p_zlib = _run_cli(
            "to-netcdf",
            str(bundle),
            str(nc_zlib),
            "-w",
            "shortName=t",
            "--compression",
            "zlib",
            "--compression-level",
            "4",
            "--json",
        )
        assert p_zlib.stderr == ""
        rep_zlib = json.loads(p_zlib.stdout)
        assert nc_zlib.is_file()
        assert rep_zlib["bytes_written"] > 0

        # 2. Explicit --compression none
        nc_none = tmp_path / "out_none.nc"
        p_none = _run_cli(
            "to-netcdf",
            str(bundle),
            str(nc_none),
            "-w",
            "shortName=t",
            "--compression",
            "none",
            "--json",
        )
        assert p_none.stderr == ""
        assert nc_none.is_file()
        assert json.loads(p_none.stdout)["bytes_written"] > 0

        # 3. Legacy integer --compression 4 -> succeeds with deprecation warning on stderr
        nc_legacy = tmp_path / "out_legacy.nc"
        p_legacy = _run_cli(
            "to-netcdf",
            str(bundle),
            str(nc_legacy),
            "-w",
            "shortName=t",
            "--compression",
            "4",
            "--json",
        )
        assert nc_legacy.is_file()
        assert json.loads(p_legacy.stdout)["bytes_written"] > 0
        assert "deprecated" in p_legacy.stderr.lower()
        assert "--compression zlib --compression-level 4" in p_legacy.stderr

    if importlib.util.find_spec("xarray") is not None:
        # 4. Invalid codec and conflicting legacy + explicit level fail cleanly
        p_bad_codec = _run_cli(
            "to-netcdf",
            str(bundle),
            str(tmp_path / "bad.nc"),
            "--compression",
            "bogus",
            check=False,
        )
        assert p_bad_codec.returncode == 1
        assert "gribx: error:" in p_bad_codec.stderr

        p_conflict = _run_cli(
            "to-netcdf",
            str(bundle),
            str(tmp_path / "conflict.nc"),
            "--compression",
            "4",
            "--compression-level",
            "6",
            check=False,
        )
        assert p_conflict.returncode == 1
        assert "gribx: error:" in p_conflict.stderr


def test_tty_guard_for_stats_nearest_and_catalog_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    bundle = data_dir / "tty_extended.grib2"
    _write_grib_bundle(bundle, num_messages=8, ni=10, nj=6)
    db_path = tmp_path / "tty_cat.sqlite"
    _run_cli("catalog", "build", str(bundle), "-d", str(db_path))

    test_cfg = replace(
        gribx_cli.DEFAULT_TTY_GUARD_CONFIG,
        stats_max_messages=3,
        nearest_max_messages=2,
        catalog_ls_max_rows=3,
        catalog_query_max_rows=2,
    )
    monkeypatch.setattr(gribx_cli, "DEFAULT_TTY_GUARD_CONFIG", test_cfg)

    class _TtyStdout(io.StringIO):
        def isatty(self) -> bool:
            return True

    # 1. Interactive TTY without flags -> bounded preview + stderr hint
    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["stats", str(bundle)]) == 0
    stats_lines = [ln for ln in tty_out.getvalue().splitlines() if ln.strip()]
    assert len(stats_lines) == 2 + 3
    err_stats = capsys.readouterr().err
    assert "--all" in err_stats and "-n/--limit" in err_stats

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["nearest", str(bundle), "--lat", "15.0", "--lon", "20.0"]) == 0
    assert tty_out.getvalue().count("# msg[") == 2
    err_near = capsys.readouterr().err
    assert "--all" in err_near and "-n/--limit" in err_near

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["catalog", "ls", str(db_path)]) == 0
    cat_ls_lines = [ln for ln in tty_out.getvalue().splitlines() if ln.strip()]
    assert len(cat_ls_lines) == 2 + 3
    err_cat_ls = capsys.readouterr().err
    assert "--all" in err_cat_ls and "-n/--limit" in err_cat_ls

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["catalog", "query", str(db_path)]) == 0
    cat_q_lines = [ln for ln in tty_out.getvalue().splitlines() if ln.strip()]
    assert len(cat_q_lines) == 2 + 2
    err_cat_q = capsys.readouterr().err
    assert "--all" in err_cat_q and "-n/--limit" in err_cat_q

    # 2. --all bypasses interactive truncation with zero stderr hints
    for argv, expected_count in (
        (["stats", str(bundle), "--all", "--json"], 8),
        (["nearest", str(bundle), "--lat", "15.0", "--lon", "20.0", "--all", "--json"], 8),
        (["catalog", "ls", str(db_path), "--all", "--json"], 8),
        (["catalog", "query", str(db_path), "--all", "--json"], 8),
    ):
        tty_out = _TtyStdout()
        monkeypatch.setattr(sys, "stdout", tty_out)
        assert gribx_cli.main(argv) == 0
        assert len(json.loads(tty_out.getvalue())) == expected_count
        assert capsys.readouterr().err == ""

    # 3. Piped subprocess (non-TTY) emits full output and zero stderr hints
    for argv, expected_count in (
        (["stats", str(bundle), "--json"], 8),
        (["nearest", str(bundle), "--lat", "15.0", "--lon", "20.0", "--json"], 8),
        (["catalog", "ls", str(db_path), "--json"], 8),
        (["catalog", "query", str(db_path), "--json"], 8),
    ):
        proc = _run_cli(*argv)
        assert len(json.loads(proc.stdout)) == expected_count
        assert proc.stderr == ""


def test_progress_flags_on_long_running_commands(tmp_path: Path) -> None:
    bundle_a = tmp_path / "prog_a.grib2"
    bundle_b = tmp_path / "prog_b.grib2"
    _write_grib_bundle(bundle_a, num_messages=4, ni=8, nj=6)
    _write_grib_bundle(bundle_b, num_messages=4, ni=8, nj=6)
    nc_out = tmp_path / "prog.nc"
    db_path = tmp_path / "prog.sqlite"

    # Build catalog first for update test, then test build + update with progress
    cases: list[tuple[list[str], str]] = [
        (["stats", str(bundle_a), "--json"], "stats"),
        (["validate", str(bundle_a), "--json"], "validate"),
        (["compare", str(bundle_a), str(bundle_b), "--json"], "compare"),
        (["catalog", "build", str(bundle_a), "-d", str(db_path), "--json"], "catalog build"),
        (["catalog", "update", str(db_path), "--json"], "catalog update"),
    ]
    if _has_netcdf_backend():
        cases.insert(
            0,
            (["to-netcdf", str(bundle_a), str(nc_out), "-w", "shortName=t", "--json"], "to-netcdf"),
        )

    for argv, label in cases:
        # --progress (auto -> line on non-TTY stderr pipe)
        p_auto = _run_cli(*argv, "--progress")
        parsed_auto = json.loads(p_auto.stdout)
        assert parsed_auto is not None
        assert label in p_auto.stderr
        assert "ETA=done" in p_auto.stderr
        assert "\r" not in p_auto.stderr

        # --progress-mode line
        p_line = _run_cli(*argv, "--progress-mode", "line")
        parsed_line = json.loads(p_line.stdout)
        assert parsed_line is not None
        assert "[pid=" in p_line.stderr
        assert label in p_line.stderr
        assert "ETA=done" in p_line.stderr
        assert "\r" not in p_line.stderr

        # --progress-mode off -> silent stderr
        p_off = _run_cli(*argv, "--progress-mode", "off")
        assert json.loads(p_off.stdout) is not None
        assert p_off.stderr == ""

        # --no-progress -> silent stderr
        p_no = _run_cli(*argv, "--no-progress")
        assert json.loads(p_no.stdout) is not None
        assert p_no.stderr == ""

    # --progress-mode tty emits carriage-return updates to stderr without polluting stdout
    p_tty = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "gribx.cli",
            "stats",
            str(bundle_a),
            "--json",
            "--progress-mode",
            "tty",
        ],
        capture_output=True,
        timeout=90,
        env=_subproc_env(),
    )
    assert p_tty.returncode == 0
    assert len(json.loads(p_tty.stdout.decode("utf-8"))) == 4
    assert b"\r" in p_tty.stderr
    assert b"ETA=done" in p_tty.stderr
    assert p_tty.stderr.endswith(b"\n")
