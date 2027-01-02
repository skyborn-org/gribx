"""Automated CLI contract tests: parser introspection, version, progress, TTY guard, and to-netcdf compression."""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx.cli import (
    SUBCOMMAND_SPECS,
    TtyGuardConfig,
    _pick_netcdf_engine,
    _resolve_netcdf_compression,
    build_parser,
    main,
)


def _has_netcdf_backend() -> bool:
    return any(
        importlib.util.find_spec(mod) is not None for mod in ("netcdfrust", "netCDF4", "h5netcdf", "scipy")
    )


def _collect_leaf_parsers(
    parser: argparse.ArgumentParser, prefix: tuple[str, ...] = ()
) -> dict[str, argparse.ArgumentParser]:
    """Recursively collect every leaf subparser keyed by space-separated command name."""
    subparsers_actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    if not subparsers_actions:
        return {" ".join(prefix): parser} if prefix else {}

    leaves: dict[str, argparse.ArgumentParser] = {}
    for sp_action in subparsers_actions:
        for name, sub in sp_action.choices.items():
            leaves.update(_collect_leaf_parsers(sub, (*prefix, name)))
    return leaves


def _actions_by_opt(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    mapping: dict[str, argparse.Action] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            mapping[opt] = action
    return mapping


def _make_sample_grib(path: Path, n_levels: int = 4) -> Path:
    """Write a small multi-message synthetic GRIB2 file for CLI tests."""
    grid = {
        "gridType": "regular_ll",
        "Ni": 4,
        "Nj": 3,
        "latitudeOfFirstGridPointInDegrees": 12.0,
        "latitudeOfLastGridPointInDegrees": 10.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 3.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }
    buf = bytearray()
    for idx in range(n_levels):
        data = np.full(12, 270.0 + idx * 5.0, dtype=np.float64)
        buf.extend(
            gribx.encode_grib2_message(
                data,
                {
                    **grid,
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 1000 - idx * 50,
                    "dataDate": 20240701,
                    "dataTime": 0,
                    "step": idx * 6,
                },
                packing="simple",
                bits_per_value=16,
            )
        )
    path.write_bytes(bytes(buf))
    return path


class _FakeTtyStdout(io.StringIO):
    def isatty(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 1. Version flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_cli_version_flags(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main([flag])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert gribx.__version__ in captured.out
    assert "gribx" in captured.out
    assert captured.err == ""


# ---------------------------------------------------------------------------
# 2. Parser-introspection contract assertions
# ---------------------------------------------------------------------------


def test_parser_contract_all_leaves_covered_by_specs() -> None:
    parser = build_parser()
    leaves = _collect_leaf_parsers(parser)
    assert set(leaves.keys()) == set(SUBCOMMAND_SPECS.keys())
    assert len(leaves) == 21


def test_parser_contract_json_implies_pretty() -> None:
    leaves = _collect_leaf_parsers(build_parser())
    for cmd, sub in leaves.items():
        opts = _actions_by_opt(sub)
        spec = SUBCOMMAND_SPECS[cmd]
        if spec.json_output:
            assert "--json" in opts, f"{cmd!r} missing --json"
            assert "--pretty" in opts, f"{cmd!r} has --json without --pretty"
        if "--json" in opts:
            assert "--pretty" in opts, f"{cmd!r} defines --json without --pretty"


def test_parser_contract_tty_guard_implies_all_and_config_field() -> None:
    leaves = _collect_leaf_parsers(build_parser())
    cfg = TtyGuardConfig()
    guarded_cmds = [cmd for cmd, spec in SUBCOMMAND_SPECS.items() if spec.tty_preview]
    assert set(guarded_cmds) == {
        "ls",
        "dump",
        "get-data",
        "probe-remote",
        "stats",
        "nearest",
        "catalog ls",
        "catalog query",
    }
    for cmd in guarded_cmds:
        opts = _actions_by_opt(leaves[cmd])
        assert "--all" in opts, f"{cmd!r} missing --all for TTY guard"
        field_name = SUBCOMMAND_SPECS[cmd].tty_config_field
        assert field_name is not None
        assert hasattr(cfg, field_name), f"TtyGuardConfig missing {field_name!r}"
        assert isinstance(getattr(cfg, field_name), int)


def test_parser_contract_compression_is_string_codec_with_level() -> None:
    leaves = _collect_leaf_parsers(build_parser())
    for cmd, sub in leaves.items():
        opts = _actions_by_opt(sub)
        if "--compression" in opts:
            comp_action = opts["--compression"]
            assert comp_action.type is not int, f"{cmd!r} --compression must accept codec strings, not int"
            assert "--compression-level" in opts, f"{cmd!r} defines --compression without --compression-level"


def test_parser_contract_progress_implies_progress_mode_choices() -> None:
    leaves = _collect_leaf_parsers(build_parser())
    for cmd, sub in leaves.items():
        opts = _actions_by_opt(sub)
        if "--progress" in opts or "--progress-mode" in opts:
            assert "--progress" in opts, f"{cmd!r} has --progress-mode without --progress"
            assert "--progress-mode" in opts, f"{cmd!r} has --progress without --progress-mode"
            mode_action = opts["--progress-mode"]
            assert list(mode_action.choices or []) == ["auto", "tty", "line", "off"], (
                f"{cmd!r} --progress-mode choices mismatch: {mode_action.choices!r}"
            )


# ---------------------------------------------------------------------------
# 3. End-to-end progress tests (CLI + Python APIs)
# ---------------------------------------------------------------------------


def test_validate_cli_and_api_progress(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    src = _make_sample_grib(tmp_path / "sample.grib2", n_levels=3)

    # Python API callback
    events: list[dict[str, Any]] = []
    rep = gribx.check_grib(src, progress=events.append)
    assert rep["valid"] is True
    assert len(events) >= 3
    assert events[-1]["done"] is True
    assert events[-1]["messages_done"] == 3

    # CLI --progress-mode line with --json and --json --pretty
    rc = main(["validate", str(src), "--json", "--progress-mode", "line"])
    assert rc == 0
    captured = capfd.readouterr()
    assert "\n" not in captured.out.strip()
    payload = json.loads(captured.out)
    assert payload["valid"] is True
    assert "CHECK" in captured.err

    rc_pretty = main(["validate", str(src), "--json", "--pretty", "--progress-mode", "line"])
    assert rc_pretty == 0
    captured_pretty = capfd.readouterr()
    assert "\n" in captured_pretty.out.strip()
    assert json.loads(captured_pretty.out)["valid"] is True
    assert "CHECK" in captured_pretty.err


def test_compare_cli_and_api_progress(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    a = _make_sample_grib(tmp_path / "a.grib2", n_levels=3)
    b = _make_sample_grib(tmp_path / "b.grib2", n_levels=3)

    events: list[dict[str, Any]] = []
    rep = gribx.compare_grib(a, b, progress=events.append)
    assert rep["is_equal"] is True
    assert len(events) >= 3
    assert events[-1]["done"] is True
    assert events[-1]["messages_done"] == 3

    rc = main(["compare", str(a), str(b), "--json", "--progress-mode", "line"])
    assert rc == 0
    captured = capfd.readouterr()
    assert "\n" not in captured.out.strip()
    assert json.loads(captured.out)["is_equal"] is True
    assert "CMP" in captured.err


def test_catalog_build_and_update_cli_and_api_progress(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "gribs"
    data_dir.mkdir()
    _make_sample_grib(data_dir / "f1.grib2", n_levels=2)
    db_path = tmp_path / "cat.sqlite"

    # Python API build + update callbacks
    build_events: list[dict[str, Any]] = []
    cat = gribx.GribCatalog.build(data_dir, db_path, progress=build_events.append)
    try:
        assert len(build_events) >= 2
        assert build_events[-1]["done"] is True
        assert build_events[-1]["messages_done"] == 2

        _make_sample_grib(data_dir / "f2.grib2", n_levels=2)
        update_events: list[dict[str, Any]] = []
        stats = cat.update(data_dir, progress=update_events.append)
        assert stats["scanned"] == 1
        assert len(update_events) >= 2
        assert update_events[-1]["done"] is True
        assert update_events[-1]["messages_done"] == 2
    finally:
        cat.close()

    # CLI catalog build & update with --progress-mode line
    cli_db = tmp_path / "cli_cat.sqlite"
    rc_build = main(
        [
            "catalog",
            "build",
            str(data_dir),
            "--db",
            str(cli_db),
            "--json",
            "--progress-mode",
            "line",
        ]
    )
    assert rc_build == 0
    out_build = capfd.readouterr()
    assert "\n" not in out_build.out.strip()
    assert json.loads(out_build.out)["total_messages"] == 4
    assert "INDEX" in out_build.err

    _make_sample_grib(data_dir / "f3.grib2", n_levels=1)
    rc_upd = main(
        [
            "catalog",
            "update",
            str(cli_db),
            str(data_dir),
            "--json",
            "--progress-mode",
            "line",
        ]
    )
    assert rc_upd == 0
    out_upd = capfd.readouterr()
    assert json.loads(out_upd.out)["scanned"] == 1
    assert "INDEX" in out_upd.err


def test_stats_and_to_netcdf_cli_progress(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = _make_sample_grib(tmp_path / "stats.grib2", n_levels=3)

    rc_stats = main(["stats", str(src), "--json", "--progress-mode", "line"])
    assert rc_stats == 0
    out_stats = capsys.readouterr()
    assert len(json.loads(out_stats.out)) == 3
    assert "STATS" in out_stats.err

    if _has_netcdf_backend():
        nc_out = tmp_path / "out.nc"
        rc_nc = main(
            [
                "to-netcdf",
                str(src),
                "-o",
                str(nc_out),
                "--json",
                "--progress-mode",
                "line",
            ]
        )
        assert rc_nc == 0
        out_nc = capsys.readouterr()
        assert json.loads(out_nc.out)["output_path"] == str(nc_out)
        assert "NETCDF" in out_nc.err
        assert nc_out.exists()


# ---------------------------------------------------------------------------
# 4. Interactive TTY guard tests for stats, nearest, catalog ls, catalog query
# ---------------------------------------------------------------------------


def test_tty_guard_stats_and_nearest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = _make_sample_grib(tmp_path / "many.grib2", n_levels=6)
    small_cfg = TtyGuardConfig(stats_max_messages=2, nearest_max_messages=2)
    monkeypatch.setattr("gribx.cli.DEFAULT_TTY_GUARD_CONFIG", small_cfg)

    for argv, capped_lines, full_lines in [
        (["stats", str(src)], 4, 8),
        (["nearest", str(src), "--lat", "10.5", "--lon", "1.5"], 6, 18),
    ]:
        # TTY mode caps output and emits stderr hint
        fake_tty = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty)
        rc = main(argv)
        assert rc == 0
        err = capsys.readouterr().err
        assert "--all" in err
        lines = [ln for ln in fake_tty.getvalue().splitlines() if ln.strip()]
        assert len(lines) == capped_lines

        # --all bypasses cap with zero stderr hint
        fake_tty_all = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty_all)
        rc_all = main([*argv, "--all"])
        assert rc_all == 0
        assert capsys.readouterr().err == ""
        lines_all = [ln for ln in fake_tty_all.getvalue().splitlines() if ln.strip()]
        assert len(lines_all) == full_lines

        # -o / --output bypasses cap with zero stderr hint
        out_file = tmp_path / f"{argv[0]}.txt"
        fake_tty_file = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty_file)
        rc_file = main([*argv, "-o", str(out_file)])
        assert rc_file == 0
        assert capsys.readouterr().err == ""
        file_lines = [ln for ln in out_file.read_text().splitlines() if ln.strip()]
        assert len(file_lines) == full_lines

    # Piped (non-TTY) stdout emits all rows with zero stderr hint
    pipe_out = io.StringIO()
    monkeypatch.setattr("sys.stdout", pipe_out)
    rc_pipe = main(["stats", str(src)])
    assert rc_pipe == 0
    assert capsys.readouterr().err == ""
    assert len([ln for ln in pipe_out.getvalue().splitlines() if ln.strip()]) == 8


def test_tty_guard_catalog_ls_and_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "cat_gribs"
    data_dir.mkdir()
    _make_sample_grib(data_dir / "m.grib2", n_levels=6)
    db_path = tmp_path / "guard.sqlite"
    cat = gribx.GribCatalog.build(data_dir, db_path)
    cat.close()

    small_cfg = TtyGuardConfig(catalog_ls_max_rows=2, catalog_query_max_rows=2)
    monkeypatch.setattr("gribx.cli.DEFAULT_TTY_GUARD_CONFIG", small_cfg)

    for argv in [
        ["catalog", "ls", str(db_path)],
        ["catalog", "query", str(db_path), "-w", "shortName=t"],
    ]:
        fake_tty = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty)
        rc = main(argv)
        assert rc == 0
        assert "--all" in capsys.readouterr().err
        lines = [ln for ln in fake_tty.getvalue().splitlines() if ln.strip()]
        assert len(lines) == 4  # header + separator + 2 rows

        fake_tty_all = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty_all)
        rc_all = main([*argv, "--all"])
        assert rc_all == 0
        assert capsys.readouterr().err == ""
        assert len([ln for ln in fake_tty_all.getvalue().splitlines() if ln.strip()]) == 8

        # Explicit -n / --limit bypasses TTY cap
        fake_tty_lim = _FakeTtyStdout()
        monkeypatch.setattr("sys.stdout", fake_tty_lim)
        rc_lim = main([*argv, "-n", "4"])
        assert rc_lim == 0
        assert capsys.readouterr().err == ""
        assert len([ln for ln in fake_tty_lim.getvalue().splitlines() if ln.strip()]) == 6


# ---------------------------------------------------------------------------
# 5. to-netcdf compression standardization & deprecation shim
# ---------------------------------------------------------------------------


def test_to_netcdf_compression_codecs_and_deprecation_shim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parser = build_parser()

    # Always verify codec/level resolution & deprecation shim without needing a NetCDF backend.
    args_zlib = parser.parse_args(
        ["to-netcdf", "in.grib2", "-o", "out.nc", "--compression", "zlib", "--compression-level", "4"]
    )
    assert _resolve_netcdf_compression(args_zlib) == ("zlib", 4)
    assert capsys.readouterr().err == ""

    args_none = parser.parse_args(["to-netcdf", "in.grib2", "-o", "out.nc", "--compression", "none"])
    assert _resolve_netcdf_compression(args_none) == ("none", None)
    assert capsys.readouterr().err == ""

    args_legacy = parser.parse_args(["to-netcdf", "in.grib2", "-o", "out.nc", "--compression", "4"])
    assert _resolve_netcdf_compression(args_legacy) == ("zlib", 4)
    legacy_resolve_err = capsys.readouterr().err
    assert "deprecated" in legacy_resolve_err.lower()
    assert "--compression zlib --compression-level 4" in legacy_resolve_err

    args_bad = parser.parse_args(["to-netcdf", "in.grib2", "-o", "out.nc", "--compression", "bogus"])
    with pytest.raises(ValueError, match="invalid --compression"):
        _resolve_netcdf_compression(args_bad)

    if not _has_netcdf_backend():
        return

    src = _make_sample_grib(tmp_path / "nc_src.grib2", n_levels=2)

    out_zlib = tmp_path / "zlib.nc"
    rc_zlib = main(
        [
            "to-netcdf",
            str(src),
            "-o",
            str(out_zlib),
            "--compression",
            "zlib",
            "--compression-level",
            "4",
        ]
    )
    assert rc_zlib == 0
    assert capsys.readouterr().err == ""
    assert out_zlib.exists()

    out_none = tmp_path / "none.nc"
    rc_none = main(["to-netcdf", str(src), "-o", str(out_none), "--compression", "none"])
    assert rc_none == 0
    assert capsys.readouterr().err == ""
    assert out_none.exists()

    # Legacy integer --compression 4 emits deprecation warning on stderr and succeeds
    out_legacy = tmp_path / "legacy.nc"
    rc_legacy = main(["to-netcdf", str(src), "-o", str(out_legacy), "--compression", "4"])
    assert rc_legacy == 0
    legacy_err = capsys.readouterr().err
    assert "deprecated" in legacy_err.lower()
    assert "--compression zlib --compression-level 4" in legacy_err
    assert out_legacy.exists()

    # Invalid codec fails cleanly
    out_bad = tmp_path / "bad.nc"
    rc_bad = main(["to-netcdf", str(src), "-o", str(out_bad), "--compression", "bogus"])
    assert rc_bad != 0
    assert "invalid --compression" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# 6. Structured JSON stderr error contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ["info", "{missing}"],
        ["ls", "{missing}"],
        ["dump", "{missing}"],
        ["stats", "{missing}"],
        ["validate", "{missing}"],
        ["count", "{missing}"],
        ["catalog", "query", "{missing}"],
    ],
)
def test_cli_error_envelope_json_vs_plain_text(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = str(tmp_path / "nonexistent.grib2")
    resolved = [tok.format(missing=missing) for tok in argv]

    # Without --json: plain-text stderr error
    rc_text = main(resolved)
    cap_text = capsys.readouterr()
    assert rc_text == 1
    assert cap_text.out == ""
    assert cap_text.err.startswith("gribx: error: ")

    # With --json: structured JSON error payload on stderr
    rc_json = main([*resolved, "--json"])
    cap_json = capsys.readouterr()
    assert rc_json == 1
    assert cap_json.out == ""
    assert "\n" not in cap_json.err.strip()
    payload = json.loads(cap_json.err)
    assert set(payload.keys()) == {"error"}
    assert isinstance(payload["error"]["type"], str) and payload["error"]["type"]
    assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]

    # With --json --pretty: pretty-printed JSON error payload on stderr
    rc_pretty = main([*resolved, "--json", "--pretty"])
    cap_pretty = capsys.readouterr()
    assert rc_pretty == 1
    assert cap_pretty.out == ""
    assert "\n" in cap_pretty.err.strip()
    assert json.loads(cap_pretty.err) == payload


# ---------------------------------------------------------------------------
# 7. First-class netcdf-rust CLI engine support
# ---------------------------------------------------------------------------


def test_netcdf_rust_engine_parser_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_parser()
    leaves = _collect_leaf_parsers(parser)
    for cmd in ("to-netcdf", "from-netcdf"):
        engine_action = _actions_by_opt(leaves[cmd])["--engine"]
        assert engine_action.choices is not None
        assert list(engine_action.choices) == ["netcdf-rust", "netcdf4", "h5netcdf", "scipy"]

    # Explicit engine always takes precedence regardless of installed packages.
    assert _pick_netcdf_engine("netcdf4") == "netcdf4"
    assert _pick_netcdf_engine("netcdf-rust") == "netcdf-rust"

    # Auto-detection prioritizes netcdf-rust ahead of netCDF4/h5netcdf/scipy.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in ("netcdfrust", "netCDF4", "h5netcdf", "scipy") else None,
    )
    assert _pick_netcdf_engine(None) == "netcdf-rust"

    # Falls back in order when netcdfrust is absent.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in ("netCDF4", "h5netcdf", "scipy") else None,
    )
    assert _pick_netcdf_engine(None) == "netcdf4"

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name in ("h5netcdf", "scipy") else None,
    )
    assert _pick_netcdf_engine(None) == "h5netcdf"

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: object() if name == "scipy" else None,
    )
    assert _pick_netcdf_engine(None) == "scipy"

    # Raises RuntimeError naming active subcommand and netcdf-rust when no backend is installed.
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match=r"to-netcdf.*netcdf-rust.*netCDF4.*h5netcdf.*scipy"):
        _pick_netcdf_engine(None)
    with pytest.raises(RuntimeError, match=r"from-netcdf.*netcdf-rust.*netCDF4.*h5netcdf.*scipy"):
        _pick_netcdf_engine(None, command="from-netcdf")


def test_to_netcdf_dispatches_netcdf_rust_with_zlib_and_atomic_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys
    import types

    src = _make_sample_grib(tmp_path / "dispatch_src.grib2", n_levels=2)
    out_nc = tmp_path / "dispatch_out.nc"
    calls: list[dict[str, Any]] = []

    fake_mod = types.ModuleType("netcdfrust")

    def _fake_to_netcdf(
        obj: Any,
        path: Any,
        *,
        encoding: Any = None,
        atomic: bool = True,
    ) -> dict[str, Any]:
        calls.append({"vars": list(obj.data_vars), "path": str(path), "encoding": encoding, "atomic": atomic})
        Path(path).write_bytes(b"FAKE-NC4")
        return {"output_path": str(path)}

    fake_mod.to_netcdf = _fake_to_netcdf  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "netcdfrust", fake_mod)

    rc = main(
        [
            "to-netcdf",
            str(src),
            "-o",
            str(out_nc),
            "--engine",
            "netcdf-rust",
            "--compression",
            "zlib",
            "--compression-level",
            "4",
            "--json",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert cap.err == ""
    report = json.loads(cap.out)
    assert report["engine"] == "netcdf-rust"
    assert report["variables"] == ["t"]
    assert out_nc.read_bytes() == b"FAKE-NC4"
    assert not list(tmp_path.glob("*.tmp.*"))
    assert len(calls) == 1
    assert calls[0]["atomic"] is False
    assert calls[0]["encoding"] == {"t": {"zlib": True, "complevel": 4}}
    assert calls[0]["path"] != str(out_nc)


def test_netcdf_rust_cli_roundtrip_and_compression(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if importlib.util.find_spec("netcdfrust") is None:
        pytest.skip("netcdf-rust not installed")

    import xarray as xr

    src = _make_sample_grib(tmp_path / "rt_src.grib2", n_levels=2)

    for label, comp_args in (
        ("auto", ["--compression", "auto"]),
        ("none", ["--compression", "none"]),
        ("zlib", ["--compression", "zlib", "--compression-level", "4"]),
    ):
        nc_path = tmp_path / f"rt_{label}.nc"
        rc_to = main(
            [
                "to-netcdf",
                str(src),
                "-o",
                str(nc_path),
                "--engine",
                "netcdf-rust",
                *comp_args,
                "--json",
            ]
        )
        assert rc_to == 0
        cap_to = capsys.readouterr()
        assert cap_to.err == ""
        rep_to = json.loads(cap_to.out)
        assert rep_to["engine"] == "netcdf-rust"
        assert rep_to["variables"] == ["t"]
        assert nc_path.exists()
        assert not list(tmp_path.glob("*.tmp.*"))

        grib_out = tmp_path / f"rt_{label}.grib2"
        rc_from = main(
            [
                "from-netcdf",
                str(nc_path),
                "-o",
                str(grib_out),
                "--engine",
                "netcdf-rust",
                "--json",
            ]
        )
        assert rc_from == 0
        cap_from = capsys.readouterr()
        assert cap_from.err == ""
        rep_from = json.loads(cap_from.out)
        assert rep_from["engine"] == "netcdf-rust"
        assert grib_out.exists()

        with (
            xr.open_dataset(src, engine="gribx") as ds_orig,
            xr.open_dataset(grib_out, engine="gribx") as ds_rt,
        ):
            np.testing.assert_allclose(ds_rt["t"].values, ds_orig["t"].values, rtol=0.0, atol=1e-2)
