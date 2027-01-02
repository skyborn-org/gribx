"""Tests for dynamic StorageMedium I/O routing, gribx doctor, probe-remote, and TTY CLI guards."""

from __future__ import annotations

from dataclasses import replace
import http.server
import io
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest

import gribx
from gribx import cli as gribx_cli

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
    *cli_args: str, check: bool = True, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(extra_env),
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"CLI failed rc={proc.returncode}: {cli_args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _make_grid_meta(ni: int = 12, nj: int = 7) -> dict[str, Any]:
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


def _write_grib_bundle(path: Path, *, num_messages: int = 6, ni: int = 12, nj: int = 7) -> bytes:
    meta = _make_grid_meta(ni=ni, nj=nj)
    msgs: list[bytes] = []
    for idx in range(num_messages):
        vals = np.linspace(260.0 + idx, 300.0 + idx, ni * nj, dtype=np.float64)
        msgs.append(
            gribx.encode_grib2_message(
                vals,
                {
                    **meta,
                    "shortName": "t" if idx % 2 == 0 else "z",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 500 + 50 * (idx % 4),
                    "dataDate": 20240701,
                    "dataTime": 0,
                    "step": idx * 6,
                },
                packing="simple",
                bits_per_value=16,
            )
        )
    raw = b"".join(msgs)
    path.write_bytes(raw)
    return raw


def test_probe_storage_medium_and_policy_routing_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = tmp_path / "sample.grib2"
    _write_grib_bundle(sample, num_messages=3)

    auto_info = gribx.planner.probe_storage_medium(sample)
    assert set(auto_info.keys()) >= {
        "path",
        "filesystem_kind",
        "medium",
        "policy",
        "read_strategy",
        "mmap_allowed",
        "sequential_read_buffer_bytes",
        "probe_source",
    }
    assert auto_info["filesystem_kind"] in {"local", "network", "fuse", "unknown"}
    assert auto_info["medium"] in {"solid_state", "rotational", "network_or_tape", "unknown"}
    assert auto_info["policy"] == "auto"
    assert int(auto_info["sequential_read_buffer_bytes"]) >= 4096

    seq_info = gribx.planner.probe_storage_medium(sample, policy="force_sequential")
    assert seq_info["policy"] == "force_sequential"
    assert seq_info["read_strategy"] == "sequential_read"
    assert seq_info["mmap_allowed"] is False

    mmap_info = gribx.planner.probe_storage_medium(sample, policy="force_mmap")
    assert mmap_info["policy"] == "force_mmap"
    assert mmap_info["read_strategy"] == "mmap_random"
    assert mmap_info["mmap_allowed"] is True

    with pytest.raises(ValueError, match="invalid storage I/O policy"):
        gribx.planner.probe_storage_medium(sample, policy="invalid-policy")

    # Verify decoded values and metadata are identical across force_mmap vs force_sequential.
    monkeypatch.setenv("GRIBX_STORAGE_IO_POLICY", "force_mmap")
    idx_mmap = gribx.GribIndex.open(str(sample))
    vals_mmap = [idx_mmap.decode_one(i, dtype="float64") for i in range(len(idx_mmap))]
    meta_mmap = idx_mmap.metadata()

    monkeypatch.setenv("GRIBX_STORAGE_IO_POLICY", "force_sequential")
    idx_seq = gribx.GribIndex.open(str(sample))
    vals_seq = [idx_seq.decode_one(i, dtype="float64") for i in range(len(idx_seq))]
    meta_seq = idx_seq.metadata()

    assert meta_seq == meta_mmap
    for a, b in zip(vals_seq, vals_mmap):
        np.testing.assert_array_equal(a, b)

    plan = gribx.plan_io_budget(message_count=4, points_per_message=100)
    assert plan["storage_filesystem_kind"] in {"local", "network", "fuse", "unknown"}
    assert plan["storage_medium"] in {"solid_state", "rotational", "network_or_tape", "unknown"}
    assert plan["storage_read_strategy"] in {"mmap_random", "mmap_sequential", "sequential_read"}


def test_cli_doctor_json_schema_human_panel_and_lazy_imports(tmp_path: Path) -> None:
    proc_json = _run_cli("doctor", "--path", str(tmp_path), "--json")
    rep1 = json.loads(proc_json.stdout)
    proc_json2 = _run_cli("doctor", "--path", str(tmp_path), "--json")
    rep2 = json.loads(proc_json2.stdout)

    required_top = {
        "gribx_version",
        "extension_version",
        "python_version",
        "platform",
        "zero_c_guarantee",
        "registry",
        "memory",
        "storage_medium",
        "planner",
        "active_resource_budget",
    }
    assert required_top.issubset(rep1.keys())
    assert set(rep1.keys()) == set(rep2.keys())
    assert rep1["zero_c_guarantee"]["pure_rust"] is True
    assert rep1["zero_c_guarantee"]["c_library_dependencies"] == []
    assert rep1["zero_c_guarantee"]["eccodes_runtime_required"] is False
    assert rep1["registry"]["eccodes_version"] == "2.51.0"
    assert int(rep1["memory"]["total_bytes"]) > 0
    assert Path(rep1["storage_medium"]["path"]) == tmp_path

    proc_human = _run_cli("doctor", "--path", str(tmp_path))
    assert "gribx doctor" in proc_human.stdout
    assert "Zero-C Guarantee" in proc_human.stdout
    assert "Storage Medium" in proc_human.stdout

    probe_code = (
        "import sys; from gribx.cli import main; "
        f"rc = main(['doctor', '--path', {str(tmp_path)!r}, '--json']); assert rc == 0; "
        "heavy = sorted({'numpy', 'xarray', 'pandas', 'eccodes', 'cfgrib'} & set(sys.modules)); "
        "assert not heavy, f'doctor imported heavyweight deps: {heavy}'"
    )
    lazy_proc = subprocess.run(
        [sys.executable, "-B", "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert lazy_proc.returncode == 0, lazy_proc.stderr


def _start_range_http_server(
    payload: bytes, *, delay_seconds: float = 0.0
) -> tuple[socketserver.ThreadingTCPServer, int]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            if delay_seconds > 0.0:
                time.sleep(delay_seconds)
            total = len(payload)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng[6:].split(",", 1)[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else total - 1
                end = min(end, total - 1)
                if start < 0 or start >= total or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                body = payload[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(payload)

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def test_cli_probe_remote_json_human_and_error_timeout_handling(tmp_path: Path) -> None:
    payload = _write_grib_bundle(tmp_path / "remote_src.grib2", num_messages=3)

    server, port = _start_range_http_server(payload)
    try:
        url = f"http://127.0.0.1:{port}/forecast.grib2"
        proc_json = _run_cli("probe-remote", url, "--json", "--pretty")
        data = json.loads(proc_json.stdout)
        assert data["url"] == url
        assert data["count"] == 3
        assert len(data["entries"]) == 3
        assert [e["msg_index"] for e in data["entries"]] == [0, 1, 2]
        assert data["entries"][0]["offset"] == 0

        proc_human = _run_cli("probe-remote", url)
        assert "Remote GRIB probe:" in proc_human.stdout
        assert "short_name" in proc_human.stdout

        proc_conc = _run_cli("probe-remote", url, "--stride", "auto", "--max-concurrency", "4", "--json")
        conc_data = json.loads(proc_conc.stdout)
        assert conc_data["count"] == 3
        assert [e["msg_index"] for e in conc_data["entries"]] == [0, 1, 2]

        for bad_conc in ("0", "-2"):
            bad_conc_proc = _run_cli("probe-remote", url, "--max-concurrency", bad_conc, check=False)
            assert bad_conc_proc.returncode == 1
            assert "--max-concurrency" in bad_conc_proc.stderr
            assert "Traceback" not in bad_conc_proc.stderr
    finally:
        server.shutdown()
        server.server_close()

    # Slow server triggers bounded timeout cleanly with zero traceback.
    slow_server, slow_port = _start_range_http_server(payload, delay_seconds=0.8)
    try:
        slow_url = f"http://127.0.0.1:{slow_port}/slow.grib2"
        timeout_proc = _run_cli(
            "probe-remote",
            slow_url,
            "--connect-timeout",
            "0.2",
            "--read-timeout",
            "0.15",
            "--max-retries",
            "0",
            check=False,
        )
        assert timeout_proc.returncode == 1
        assert "gribx: error:" in timeout_proc.stderr
        assert "Traceback" not in timeout_proc.stderr
    finally:
        slow_server.shutdown()
        slow_server.server_close()

    bad_scheme = _run_cli("probe-remote", "ftp://example.com/a.grib2", check=False)
    assert bad_scheme.returncode == 1
    assert "http://" in bad_scheme.stderr and "Traceback" not in bad_scheme.stderr


def test_cli_tty_guard_bounds_interactive_output_and_preserves_piped_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle = tmp_path / "tty_guard.grib2"
    _write_grib_bundle(bundle, num_messages=8, ni=12, nj=7)

    # Use tighter thresholds in unit test so fixture stays tiny and fast.
    test_cfg = replace(
        gribx_cli.DEFAULT_TTY_GUARD_CONFIG,
        ls_max_messages=3,
        dump_max_messages=2,
        get_data_max_messages=1,
        get_data_max_points=5,
    )
    monkeypatch.setattr(gribx_cli, "DEFAULT_TTY_GUARD_CONFIG", test_cfg)

    class _TtyStdout(io.StringIO):
        def isatty(self) -> bool:
            return True

    # 1. Interactive TTY without flags -> bounded preview + actionable stderr hint.
    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["ls", str(bundle)]) == 0
    ls_lines = [ln for ln in tty_out.getvalue().splitlines() if ln.strip()]
    assert len(ls_lines) == 2 + 3  # header + separator + 3 rows
    err_ls = capsys.readouterr().err
    assert "--all" in err_ls and "-n/--limit" in err_ls

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["dump", str(bundle)]) == 0
    assert tty_out.getvalue().count("=== Message ") == 2
    err_dump = capsys.readouterr().err
    assert "--all" in err_dump and "-n/--limit" in err_dump

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["get-data", str(bundle)]) == 0
    gd_text = tty_out.getvalue()
    assert gd_text.count("# msg[") == 1
    assert "n=5" in gd_text
    err_gd = capsys.readouterr().err
    assert "--point-limit" in err_gd and "--all" in err_gd

    # 2. Explicit --all or -n / --point-limit disables truncation even on TTY.
    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["ls", str(bundle), "--all"]) == 0
    assert len([ln for ln in tty_out.getvalue().splitlines() if ln.strip()]) == 2 + 8
    assert capsys.readouterr().err == ""

    tty_out = _TtyStdout()
    monkeypatch.setattr(sys, "stdout", tty_out)
    assert gribx_cli.main(["get-data", str(bundle), "-n", "2", "--point-limit", "10"]) == 0
    assert tty_out.getvalue().count("# msg[") == 2
    assert "n=10" in tty_out.getvalue()
    assert capsys.readouterr().err == ""

    # 3. Non-TTY piped subprocess -> full ecCodes-compatible output with zero stderr hints.
    pipe_ls = _run_cli("ls", str(bundle))
    assert len([ln for ln in pipe_ls.stdout.splitlines() if ln.strip()]) == 2 + 8
    assert pipe_ls.stderr == ""

    pipe_gd = _run_cli("get-data", str(bundle), "--json")
    gd_json = json.loads(pipe_gd.stdout)
    assert len(gd_json) == 8
    assert all(len(m["points"]) == 12 * 7 for m in gd_json)
    assert pipe_gd.stderr == ""


def test_cli_broken_pipe_safety_zero_tracebacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = tmp_path / "pipe_test.grib2"
    _write_grib_bundle(bundle, num_messages=6, ni=12, nj=7)

    class _BrokenStdout(io.StringIO):
        def write(self, s: str) -> int:
            _ = s
            raise BrokenPipeError("simulated downstream pipe close")

    for argv in (
        ["doctor", "--json"],
        ["ls", str(bundle)],
        ["dump", str(bundle)],
        ["get-data", str(bundle)],
    ):
        monkeypatch.setattr(sys, "stdout", _BrokenStdout())
        rc = gribx_cli.main(argv)
        assert rc == 0

    # Also test real OS pipe truncation via Popen + immediate stdout.close().
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "gribx.cli", "get-data", str(bundle)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_subproc_env(),
    )
    assert proc.stdout is not None
    proc.stdout.close()
    _, stderr = proc.communicate(timeout=15)
    assert proc.returncode == 0
    assert "Traceback" not in stderr
    assert "BrokenPipeError" not in stderr


def test_cli_doctor_path_plumbs_target_path_to_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_dir = tmp_path / "target_mount"
    other_dir.mkdir()
    cwd_dir = tmp_path / "cwd_mount"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    seen_probe_paths: list[str | None] = []
    seen_plan_paths: list[str | None] = []
    orig_probe = gribx.planner.probe_storage_medium
    orig_plan = gribx.planner.plan_io_budget

    def _spy_probe(path=None, policy=None):
        seen_probe_paths.append(os.fspath(path) if path is not None else None)
        res = orig_probe(path=path, policy=policy)
        if path is not None and Path(path) == other_dir:
            res = dict(res)
            res["filesystem_kind"] = "network"
            res["medium"] = "network_or_tape"
            res["read_strategy"] = "sequential_read"
        return res

    def _spy_plan(*args, **kwargs):
        p = kwargs.get("path")
        seen_plan_paths.append(os.fspath(p) if p is not None else None)
        res = orig_plan(*args, **kwargs)
        if p is not None and Path(p) == other_dir:
            res = dict(res)
            res["storage_filesystem_kind"] = "network"
            res["storage_medium"] = "network_or_tape"
            res["storage_read_strategy"] = "sequential_read"
            res["storage_io_cap"] = 2
        return res

    monkeypatch.setattr(gribx.planner, "probe_storage_medium", _spy_probe)
    monkeypatch.setattr(gribx.planner, "plan_io_budget", _spy_plan)

    rep = gribx_cli._collect_doctor_report(str(other_dir))
    assert seen_probe_paths == [str(other_dir)]
    assert seen_plan_paths == [str(other_dir)]
    assert rep["storage_medium"]["medium"] == "network_or_tape"
    assert rep["planner"]["storage_medium"] == "network_or_tape"
    assert rep["planner"]["storage_filesystem_kind"] == "network"
    assert rep["planner"]["storage_read_strategy"] == "sequential_read"

    # Also verify real Rust plan_io_budget(path=...) agrees with probe_storage_medium(path).
    monkeypatch.undo()
    real_storage = gribx.planner.probe_storage_medium(other_dir)
    real_plan = gribx.plan_io_budget(path=other_dir)
    assert real_plan["storage_medium"] == real_storage["medium"]
    assert real_plan["storage_filesystem_kind"] == real_storage["filesystem_kind"]
    assert real_plan["storage_read_strategy"] == real_storage["read_strategy"]
    if Path("/dev/shm").is_dir():
        shm_storage = gribx.planner.probe_storage_medium("/dev/shm")
        shm_plan = gribx.plan_io_budget(path="/dev/shm")
        assert shm_plan["storage_medium"] == shm_storage["medium"]
        assert shm_plan["storage_filesystem_kind"] == shm_storage["filesystem_kind"]
