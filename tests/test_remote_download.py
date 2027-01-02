"""Mocked HTTP Range, probe, retry, S3-redirect, and selective GRIB download tests."""

from __future__ import annotations

import asyncio
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import threading
import time
import tracemalloc
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest

import gribx
from gribx import remote as gribx_remote

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_grid_meta(
    ni: int = 8,
    nj: int = 5,
    *,
    short_name: str = "t",
    level: int = 0,
    type_of_level: str = "surface",
    data_date: int = 20240601,
    data_time: int = 0,
    step: int = 0,
    **extra: Any,
) -> dict[str, Any]:
    di = 360.0 / ni
    dj = 180.0 / (nj - 1)
    meta: dict[str, Any] = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 90.0,
        "latitudeOfLastGridPointInDegrees": -90.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 360.0 - di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "shortName": short_name,
        "typeOfLevel": type_of_level,
        "level": level,
        "dataDate": data_date,
        "dataTime": data_time,
        "step": step,
    }
    meta.update(extra)
    return meta


def _encode_msg(
    *,
    ni: int = 8,
    nj: int = 5,
    seed: int = 1,
    packing: str = "simple",
    bits_per_value: int = 16,
    with_nan_mask: bool = False,
    **meta_kw: Any,
) -> bytes:
    y = np.linspace(-1.0, 1.0, nj, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, ni, endpoint=False, dtype=np.float64)[None, :]
    arr = 275.0 + 12.0 * np.cos(y + 0.1 * seed) + 3.0 * np.sin(x + 0.2 * seed)
    if with_nan_mask:
        mask = ((np.arange(nj)[:, None] * 5 + np.arange(ni)[None, :] * 3 + seed) % 4) == 0
        arr = np.where(mask, np.nan, arr)
    kwargs: dict[str, Any] = {"packing": packing}
    if packing == "simple":
        kwargs["bits_per_value"] = bits_per_value
    return gribx.encode_grib2_message(arr, _make_grid_meta(ni, nj, **meta_kw), **kwargs)


class _QuietHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _start_mock_server(
    blobs: dict[str, bytes],
    *,
    transient_plan: dict[str, list[tuple[int, dict[str, str]]]] | None = None,
    slow_paths: dict[str, float] | None = None,
    force_200_paths: set[str] | None = None,
):
    lock = threading.Lock()
    requests: list[dict[str, Any]] = []
    plan = {k: list(v) for k, v in (transient_plan or {}).items()}
    slow = dict(slow_paths or {})
    force_200 = set(force_200_paths or set())

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_HEAD(self) -> None:
            with lock:
                requests.append({"method": "HEAD", "path": self.path, "range": None})
            data = blobs.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            rng = self.headers.get("Range")
            with lock:
                requests.append({"method": "GET", "path": self.path, "range": rng})
                planned = plan.get(self.path)
                queued = planned.pop(0) if planned else None
            delay = slow.get(self.path, 0.0)
            if delay > 0.0:
                time.sleep(delay)
            if queued is not None:
                code, hdrs = queued
                self.send_response(code)
                for hk, hv in hdrs.items():
                    self.send_header(hk, hv)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data = blobs.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            if rng and rng.startswith("bytes=") and self.path not in force_200:
                spec = rng[6:].split(",", 1)[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                chunk = data[start : end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    server = _QuietHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, requests, lock, f"http://127.0.0.1:{server.server_address[1]}"


def test_exports_and_lazy_import_hygiene() -> None:
    expected = {
        "download_remote_grib",
        "download_remote_grib_async",
        "probe_remote_index",
        "probe_remote_index_async",
    }
    assert expected <= set(gribx.__all__)
    assert expected <= set(gribx_remote.__all__)
    for name in expected:
        assert getattr(gribx, name) is getattr(gribx_remote, name)

    code = """
import sys
import gribx
from gribx import (
    download_remote_grib,
    download_remote_grib_async,
    parse_index,
    probe_remote_index,
    probe_remote_index_async,
)
assert callable(download_remote_grib)
assert callable(download_remote_grib_async)
assert callable(parse_index)
assert callable(probe_remote_index)
assert callable(probe_remote_index_async)
heavy = sorted({"numpy", "xarray", "pandas"} & set(sys.modules))
assert not heavy, f"heavy modules imported eagerly: {heavy}"
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(_REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_candidate_index_urls_extensions_and_deduplication() -> None:
    assert gribx_remote._candidate_index_urls("https://example.org/data/run.grib2?x=1") == [
        "https://example.org/data/run.grib2.index?x=1",
        "https://example.org/data/run.index?x=1",
        "https://example.org/data/run.grib2.idx?x=1",
        "https://example.org/data/run.idx?x=1",
    ]
    assert gribx_remote._candidate_index_urls("https://example.org/data/RUN.GRB2") == [
        "https://example.org/data/RUN.GRB2.index",
        "https://example.org/data/RUN.index",
        "https://example.org/data/RUN.GRB2.idx",
        "https://example.org/data/RUN.idx",
    ]
    assert gribx_remote._candidate_index_urls("s3://bucket/a.grb") == [
        "s3://bucket/a.grb.index",
        "s3://bucket/a.index",
        "s3://bucket/a.grb.idx",
        "s3://bucket/a.idx",
    ]
    assert gribx_remote._candidate_index_urls("https://example.org/data/gfs.t00z.pgrb2.0p25.f000") == [
        "https://example.org/data/gfs.t00z.pgrb2.0p25.f000.index",
        "https://example.org/data/gfs.t00z.pgrb2.0p25.f000.idx",
    ]
    # Preserves percent-encoded path segments verbatim
    assert gribx_remote._candidate_index_urls("https://example.org/2026-12-06T06%3A00/f.grib") == [
        "https://example.org/2026-12-06T06%3A00/f.grib.index",
        "https://example.org/2026-12-06T06%3A00/f.index",
        "https://example.org/2026-12-06T06%3A00/f.grib.idx",
        "https://example.org/2026-12-06T06%3A00/f.idx",
    ]


def test_s3_301_region_redirect_sync_and_async(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert (
        gribx_remote._rewrite_s3_region_redirect(
            "https://my-bucket.s3.amazonaws.com/dir/obj.grib2?v=1",
            301,
            {"x-amz-bucket-region": "eu-central-1"},
        )
        == "https://my-bucket.s3.eu-central-1.amazonaws.com/dir/obj.grib2?v=1"
    )
    assert (
        gribx_remote._rewrite_s3_region_redirect(
            "https://my-bucket.s3.amazonaws.com/dir/obj.grib2",
            301,
            {"location": "https://other.example/x", "x-amz-bucket-region": "eu-central-1"},
        )
        is None
    )

    msg = _encode_msg(short_name="t", level=500, type_of_level="isobaricInhPa")
    idx_bytes = (
        json.dumps(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500,
                "_offset": 0,
                "_length": len(msg),
            }
        )
        + "\n"
    ).encode("utf-8")

    seen_hosts: list[str] = []

    class _FakeResp:
        def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
            self.status = status
            self.reason = "Moved Permanently" if status == 301 else "OK"
            self.headers = http.client.HTTPMessage()
            for k, v in headers.items():
                self.headers[k] = v
            self._headers_list = list(headers.items())
            self._body = body
            self.will_close = False

        def getheaders(self) -> list[tuple[str, str]]:
            return list(self._headers_list)

        def read(self) -> bytes:
            return self._body

    class _FakeHTTPSConnection:
        def __init__(self, host: str, timeout: float = 10.0) -> None:
            self.host = host
            self.timeout = timeout
            self._last_req: tuple[str, str, dict[str, str]] = ("GET", "/", {})

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            seen_hosts.append(self.host)
            self._last_req = (method, path, dict(headers or {}))

        def getresponse(self) -> _FakeResp:
            _, path, req_hdrs = self._last_req
            if self.host == "demo-bucket.s3.amazonaws.com":
                return _FakeResp(301, {"x-amz-bucket-region": "eu-central-1"}, b"")
            assert self.host == "demo-bucket.s3.eu-central-1.amazonaws.com"
            if path.endswith(".index"):
                return _FakeResp(200, {"Content-Length": str(len(idx_bytes))}, idx_bytes)
            rng = req_hdrs.get("Range", "")
            s_str, e_str = rng.removeprefix("bytes=").split("-", 1)
            s, e = int(s_str), min(int(e_str), len(msg) - 1)
            chunk = msg[s : e + 1]
            return _FakeResp(
                206,
                {"Content-Range": f"bytes {s}-{e}/{len(msg)}", "Content-Length": str(len(chunk))},
                chunk,
            )

        def close(self) -> None:
            return

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConnection)
    out_sync = tmp_path / "s3_sync.grib2"
    stats_sync = gribx.download_remote_grib("s3://demo-bucket/file.grib2", out_sync)
    assert stats_sync["written_messages"] == 1
    assert stats_sync["full_object_bytes"] == len(msg)
    assert seen_hosts[0] == "demo-bucket.s3.amazonaws.com"
    assert "demo-bucket.s3.eu-central-1.amazonaws.com" in seen_hosts

    # Async session compatibility: both aiohttp (context manager) and httpx (awaitable)
    class _AsyncSessionCM:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls: list[str] = []

        def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
            self.calls.append(url)
            parsed = urllib.parse.urlsplit(url)
            req_hdrs = headers or {}

            class _Resp:
                def __init__(self) -> None:
                    if parsed.netloc == "demo-bucket.s3.amazonaws.com":
                        self.status = 301
                        self.status_code = 301
                        self.headers = {"x-amz-bucket-region": "eu-central-1"}
                        self._data = b""
                    elif parsed.path.endswith(".index"):
                        self.status = 200
                        self.status_code = 200
                        self.headers = {"Content-Length": str(len(idx_bytes))}
                        self._data = idx_bytes
                    else:
                        rng = req_hdrs.get("Range", "")
                        s_str, e_str = rng.removeprefix("bytes=").split("-", 1)
                        s, e = int(s_str), min(int(e_str), len(msg) - 1)
                        self._data = msg[s : e + 1]
                        self.status = 206
                        self.status_code = 206
                        self.headers = {
                            "Content-Range": f"bytes {s}-{e}/{len(msg)}",
                            "Content-Length": str(len(self._data)),
                        }
                    self.content = self._data

                def raise_for_status(self) -> None:
                    if self.status >= 300:
                        raise RuntimeError(f"http {self.status}")

                async def read(self) -> bytes:
                    return self._data

            if self.mode == "aiohttp":

                class _CM:
                    async def __aenter__(self) -> _Resp:
                        return _Resp()

                    async def __aexit__(self, *args: Any) -> None:
                        return None

                return _CM()

            async def _coro() -> _Resp:
                return _Resp()

            return _coro()

    for idx_m, mode in enumerate(("aiohttp", "httpx")):
        sess = _AsyncSessionCM(mode)
        out_async = tmp_path / f"s3_{mode}_{idx_m}.grib2"
        stats_a = asyncio.run(
            gribx.download_remote_grib_async(
                "s3://demo-bucket/file.grib2",
                out_async,
                session=sess,
            )
        )
        assert stats_a["written_messages"] == 1
        assert stats_a["full_object_bytes"] == len(msg)
        assert any("demo-bucket.s3.eu-central-1.amazonaws.com" in c for c in sess.calls)


def test_transient_retries_retry_after_and_no_retry_on_4xx_or_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Retry-After capped at 10.0s
    d_cap = gribx_remote._compute_retry_delay(0, 0.5, {"Retry-After": "99"})
    assert d_cap == 10.0
    d_exact = gribx_remote._compute_retry_delay(0, 0.0, {"Retry-After": "0.02"})
    assert d_exact == pytest.approx(0.02, abs=1e-6)

    msg = _encode_msg(short_name="t")
    idx_bytes = (json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg)}) + "\n").encode("utf-8")
    blobs = {
        "/ok.grib2": msg,
        "/ok.grib2.index": idx_bytes,
        "/slow.grib2": msg,
        "/slow.grib2.index": idx_bytes,
        "/bad403.grib2": msg,
        "/bad403.grib2.index": idx_bytes,
    }
    transient_plan = {
        "/ok.grib2.index": [(503, {"Retry-After": "0.01"}), (429, {"Retry-After": "0.01"})],
        "/ok.grib2": [(502, {}), (504, {})],
        "/bad403.grib2.index": [(403, {})],
        "/bad403.grib2": [(416, {})],
    }
    server, reqs, lock, base = _start_mock_server(
        blobs,
        transient_plan=transient_plan,
        slow_paths={"/slow.grib2.index": 0.45},
    )
    try:
        out_ok = tmp_path / "retried.grib2"
        stats = gribx.download_remote_grib(
            f"{base}/ok.grib2",
            out_ok,
            max_retries=3,
            retry_backoff=0.01,
        )
        assert stats["written_messages"] == 1
        assert stats["written_bytes"] == len(msg)

        # 403 must NOT retry (and when index is explicit 403, immediate failure after 1 attempt)
        with lock:
            reqs.clear()
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            gribx.download_remote_grib(
                f"{base}/bad403.grib2",
                tmp_path / "fail403.grib2",
                index_url=f"{base}/bad403.grib2.index",
                max_retries=3,
                retry_backoff=0.01,
            )
        assert exc_info.value.code == 403
        with lock:
            assert len([r for r in reqs if r["path"] == "/bad403.grib2.index"]) == 1

        # 416 on object pull must NOT retry
        with lock:
            reqs.clear()
        with pytest.raises(urllib.error.HTTPError) as exc_416:
            gribx.download_remote_grib(
                f"{base}/bad403.grib2",
                tmp_path / "fail416.grib2",
                index_text=idx_bytes.decode("utf-8"),
                max_retries=3,
                retry_backoff=0.01,
            )
        assert exc_416.value.code == 416
        with lock:
            assert len([r for r in reqs if r["path"] == "/bad403.grib2"]) == 1

        # TimeoutError must NOT retry
        with lock:
            reqs.clear()
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            gribx.download_remote_grib(
                f"{base}/slow.grib2",
                tmp_path / "fail_timeout.grib2",
                connect_timeout=0.15,
                read_timeout=0.15,
                max_retries=3,
                retry_backoff=0.2,
            )
        assert (time.monotonic() - t0) < 0.4
        with lock:
            assert len([r for r in reqs if r["path"] == "/slow.grib2.index"]) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_enhanced_entry_matcher_and_normalize_entries() -> None:
    raw_entries = [
        {
            "shortName": "t",
            "paramId": 130,
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
            "endStep": 6,
            "stepRange": "0-6",
            "_offset": 0,
            "_length": 100,
            "domain": "g",
        },
        {
            "short_name": "u",
            "param_id": 131,
            "type_of_level": "isobaricInhPa",
            "level": 850.0,
            "date": "2024-06-01",
            "time": "1200",
            "step": "12",
            "offset": 100,
            "length": None,
        },
    ]
    norm = gribx_remote._normalize_entries(raw_entries, total_file_bytes=250)
    assert norm[0]["offset"] == 0 and norm[0]["length"] == 100
    assert norm[0]["date"] == "20240601" and norm[0]["time"] == "0000"
    assert norm[1]["offset"] == 100 and norm[1]["length"] == 150
    assert norm[1]["date"] == "20240601" and norm[1]["time"] == "1200"

    m_fn = gribx_remote._compile_entry_matcher(lambda e: e.get("short_name") == "u")
    assert not m_fn(norm[0]) and m_fn(norm[1])

    m_per_key = gribx_remote._compile_entry_matcher(
        {
            "shortName": lambda s: s in ("t", "q"),
            "level": lambda lv: 400.0 <= lv <= 600.0,
            "stepRange": "0-6",
            "dataDate": 20240601,
            "dataTime": 0,
        }
    )
    assert m_per_key(norm[0])
    assert not m_per_key(norm[1])

    m_iso = gribx_remote._compile_entry_matcher({"date": "2024-06-01", "time": 1200})
    assert not m_iso(norm[0]) and m_iso(norm[1])


def test_probe_remote_index_variable_and_fixed_stride_regular_discovery() -> None:
    # 1. Variable stride with 0x00 padding between messages (no sidecar)
    m0 = _encode_msg(ni=8, nj=5, short_name="t", level=500, type_of_level="isobaricInhPa", seed=1)
    m1 = _encode_msg(
        ni=8,
        nj=5,
        short_name="u",
        level=850,
        type_of_level="isobaricInhPa",
        packing="ieee",
        with_nan_mask=True,
        seed=2,
    )
    m2 = _encode_msg(ni=8, nj=5, short_name="v", level=850, type_of_level="isobaricInhPa", seed=3)
    var_blob = m0 + (b"\x00" * 32) + m1 + m2

    # 2. Fixed stride small (n_slots <= max_probe_messages) and large (O(log N) discovery)
    # 12 hourly steps x 3 variables = 36 slots, each padded to fixed stride
    raw_slots: list[bytes] = []
    for hr in range(12):
        for var_i, (sn, lv) in enumerate((("t", 500), ("u", 850), ("v", 850))):
            raw_slots.append(
                _encode_msg(
                    ni=8,
                    nj=5,
                    short_name=sn,
                    level=lv,
                    type_of_level="isobaricInhPa",
                    data_date=20240601,
                    data_time=hr * 100,
                    seed=hr * 10 + var_i,
                )
            )
    max_slot_len = max(len(x) for x in raw_slots)
    fixed_stride = ((max_slot_len + 64) + 63) // 64 * 64
    fixed_blob = b"".join(x.ljust(fixed_stride, b"\x00") for x in raw_slots)

    # 3. Irregular fixed-stride file (same stride, corrupted inner variable at midpoint)
    irreg_slots = list(raw_slots)
    irreg_slots[len(irreg_slots) // 2] = _encode_msg(
        ni=8,
        nj=5,
        short_name="q",
        level=700,
        type_of_level="isobaricInhPa",
        data_date=20240601,
        data_time=600,
        seed=99,
    )
    irreg_blob = b"".join(x.ljust(fixed_stride, b"\x00") for x in irreg_slots)

    blobs = {
        "/var.grib2": var_blob,
        "/fixed.grib2": fixed_blob,
        "/irreg.grib2": irreg_blob,
    }
    server, reqs, lock, base = _start_mock_server(blobs)
    try:
        # Variable-stride auto fallback
        var_entries = gribx.probe_remote_index(f"{base}/var.grib2", stride_bytes="auto", probe_bytes=128)
        assert [e["short_name"] for e in var_entries] == ["t", "u", "v"]
        assert [e["length"] for e in var_entries] == [len(m0), len(m1), len(m2)]
        assert var_entries[1]["offset"] == len(m0) + 32

        # Variable-stride max_probe_messages cap
        capped = gribx.probe_remote_index(f"{base}/var.grib2", max_probe_messages=2)
        assert len(capped) == 2

        # Fixed-stride small: all 36 slots probed directly when max_probe_messages=64
        all_probed = gribx.probe_remote_index(
            f"{base}/fixed.grib2", stride_bytes="auto", max_probe_messages=64
        )
        assert len(all_probed) == 36
        assert all(not e.get("_inferred") for e in all_probed)
        assert all(e["length"] == len(raw_slots[i]) for i, e in enumerate(all_probed))

        # Fixed-stride large: O(log N) regular discovery when max_probe_messages=10 < 36
        with lock:
            reqs.clear()
        inferred_sync = gribx.probe_remote_index(
            f"{base}/fixed.grib2",
            stride_bytes="auto",
            max_probe_messages=10,
            probe_bytes=256,
        )
        with lock:
            sync_req_count = len(reqs)
        assert len(inferred_sync) == 36
        assert sync_req_count < 24  # far fewer than 36 slots
        assert any(e.get("_inferred") for e in inferred_sync)
        assert inferred_sync[25]["short_name"] == "u"
        assert inferred_sync[25]["time"] == "0800"
        assert inferred_sync[25]["length"] == len(raw_slots[25])

        # Async parity
        inferred_async = asyncio.run(
            gribx.probe_remote_index_async(
                f"{base}/fixed.grib2",
                stride_bytes=fixed_stride,
                max_probe_messages=10,
                probe_bytes=256,
            )
        )
        assert [(e["offset"], e["length"], e["short_name"], e["time"]) for e in inferred_async] == [
            (e["offset"], e["length"], e["short_name"], e["time"]) for e in inferred_sync
        ]

        # Irregular large fixed-stride file must fail loudly with ValueError
        with pytest.raises(ValueError, match="irregular"):
            gribx.probe_remote_index(
                f"{base}/irreg.grib2",
                stride_bytes="auto",
                max_probe_messages=10,
            )
    finally:
        server.shutdown()
        server.server_close()


def test_open_remote_precedence_and_download_remote_grib_e2e(tmp_path: Path) -> None:
    ni, nj = 16, 9
    m_t500 = _encode_msg(ni=ni, nj=nj, short_name="t", level=500, type_of_level="isobaricInhPa", seed=1)
    m_u850 = _encode_msg(ni=ni, nj=nj, short_name="u", level=850, type_of_level="isobaricInhPa", seed=2)
    m_v850 = _encode_msg(ni=ni, nj=nj, short_name="v", level=850, type_of_level="isobaricInhPa", seed=3)
    m_t850 = _encode_msg(ni=ni, nj=nj, short_name="t", level=850, type_of_level="isobaricInhPa", seed=4)

    stride = ((max(len(m_t500), len(m_u850), len(m_v850), len(m_t850)) + 128) // 64) * 64
    fixed_blob = b"".join(m.ljust(stride, b"\x00") for m in (m_t500, m_u850, m_v850, m_t850))
    # Sidecar with duplicate span (two entries pointing to same (offset, length) for m_t500)
    raw_blob = m_t500 + m_u850 + m_v850 + m_t850
    off1 = len(m_t500)
    off2 = off1 + len(m_u850)
    off3 = off2 + len(m_v850)
    stem_idx = "\n".join(
        [
            json.dumps(
                {
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 500,
                    "_offset": 0,
                    "_length": len(m_t500),
                }
            ),
            json.dumps(
                {
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 500,
                    "_offset": 0,
                    "_length": len(m_t500),
                }
            ),
            json.dumps(
                {
                    "shortName": "u",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 850,
                    "_offset": off1,
                    "_length": len(m_u850),
                }
            ),
            json.dumps(
                {
                    "shortName": "v",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 850,
                    "_offset": off2,
                    "_length": len(m_v850),
                }
            ),
            json.dumps(
                {
                    "shortName": "t",
                    "typeOfLevel": "isobaricInhPa",
                    "level": 850,
                    "_offset": off3,
                    "_length": len(m_t850),
                }
            ),
        ]
    )

    blobs = {
        "/ecmwf_like.grib2": raw_blob,
        "/ecmwf_like.index": stem_idx.encode("utf-8"),
        "/nosidecar.grib2": fixed_blob,
    }
    server, _, _, base = _start_mock_server(blobs)
    try:
        # 1. open_remote precedence: inline entries -> index_text -> sidecar -> header_probe
        inline_entries = [
            {
                "shortName": "v",
                "typeOfLevel": "isobaricInhPa",
                "level": 850,
                "_offset": off2,
                "_length": len(m_v850),
            }
        ]
        ds_entries = gribx.open_remote(f"{base}/ecmwf_like.grib2", entries=inline_entries)
        assert list(ds_entries.data_vars) == ["v"]

        ds_text = gribx.open_remote(
            f"{base}/ecmwf_like.grib2",
            index_text=stem_idx,
            filter_by_keys={"shortName": "u"},
        )
        assert list(ds_text.data_vars) == ["u"]

        # Stem .index discovery (ECMWF Open Data style: <stem>.index)
        ds_stem = gribx.open_remote(f"{base}/ecmwf_like.grib2", filter_by_keys={"shortName": "u"})
        assert list(ds_stem.data_vars) == ["u"]

        # Header probe fallback when sidecar is missing
        ds_probe = asyncio.run(
            gribx.open_remote_async(
                f"{base}/nosidecar.grib2",
                header_probe=True,
                filter_by_keys={"shortName": "t", "level": 500},
            )
        )
        assert list(ds_probe.data_vars) == ["t"]

        # 2. download_remote_grib with span deduplication + coalescing + strict validation
        out_dedup = tmp_path / "dedup_coalesced.grib2"
        stats_dedup = gribx.download_remote_grib(
            f"{base}/ecmwf_like.grib2",
            out_dedup,
            filter_by_keys={"shortName": "t"},
            max_gap_bytes=16384,
            strict=True,
        )
        assert stats_dedup["index_source"] == "sidecar"
        assert stats_dedup["total_messages"] == 5
        assert stats_dedup["matched_messages"] == 3  # two duplicate t500 + one t850
        assert stats_dedup["written_messages"] == 2
        assert stats_dedup["ranges_before_coalesce"] == 2
        assert stats_dedup["range_requests"] == 1  # coalesced across gap
        assert stats_dedup["written_bytes"] == len(m_t500) + len(m_t850)
        assert out_dedup.stat().st_size == stats_dedup["written_bytes"]
        assert stats_dedup["full_object_bytes"] == len(raw_blob)
        assert stats_dedup["bytes_saved"] == len(raw_blob) - stats_dedup["downloaded_bytes"]
        assert gribx.check_grib(out_dedup, strict=True)["valid"] is True

        # overwrite=False guard
        with pytest.raises(FileExistsError):
            gribx.download_remote_grib(f"{base}/ecmwf_like.grib2", out_dedup, overwrite=False)

        # 3. download_remote_grib_async on inferred fixed-stride file (padding stripped!)
        slots_multi: list[bytes] = []
        for hr in range(6):
            for sn, lv in (("t", 500), ("u", 850)):
                slots_multi.append(
                    _encode_msg(
                        ni=ni,
                        nj=nj,
                        short_name=sn,
                        level=lv,
                        type_of_level="isobaricInhPa",
                        data_date=20240601,
                        data_time=hr * 100,
                        seed=hr + lv,
                    )
                )
        s_len = ((max(len(x) for x in slots_multi) + 64) // 64) * 64
        blob_multi = b"".join(x.ljust(s_len, b"\x00") for x in slots_multi)
        out_multi = tmp_path / "multi_inferred.grib2"

        # Serve via HTTP so total_file_bytes is exposed on 206 Content-Range
        srv2, _, _, base2 = _start_mock_server({"/multi.grib2": blob_multi})
        try:
            stats_m = asyncio.run(
                gribx.download_remote_grib_async(
                    f"{base2}/multi.grib2",
                    out_multi,
                    stride_bytes="auto",
                    max_probe_messages=4,
                    max_gap_bytes=0,
                    filter_by_keys={"shortName": "u", "time": [0, 300, 500]},
                    strict=True,
                )
            )
            assert stats_m["index_source"] == "probe"
            assert stats_m["total_messages"] == 12
            assert stats_m["written_messages"] == 3
            assert stats_m["written_bytes"] == len(slots_multi[1]) + len(slots_multi[7]) + len(
                slots_multi[11]
            )
            assert stats_m["full_object_bytes"] == len(blob_multi)
            assert stats_m["savings_ratio"] > 0.5
            rep = gribx.check_grib(out_multi, strict=True)
            assert rep["valid"] is True and rep["message_count"] == 3
            ds_dl = gribx.open_dataset(out_multi)
            assert "u" in ds_dl.data_vars
            ds_dl.close()
        finally:
            srv2.shutdown()
            srv2.server_close()
    finally:
        server.shutdown()
        server.server_close()


def test_download_streaming_bounded_memory_and_atomic_cleanup(tmp_path: Path) -> None:
    # Build a multi-message stream where total size >> max_chunk_bytes to verify O(max_chunk_bytes) peak memory
    msg = _encode_msg(ni=360, nj=181, short_name="t", packing="simple", bits_per_value=16, seed=7)
    n_msgs = 64  # ~64 * ~130 KiB ~= 8.3 MiB
    entries = [
        {"offset": i * len(msg), "length": len(msg), "shortName": "t", "level": i} for i in range(n_msgs)
    ]

    def _fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        s, e = byte_range
        out = bytearray()
        cur = s
        while cur <= e:
            in_msg = cur % len(msg)
            take = min(e - cur + 1, len(msg) - in_msg)
            out.extend(msg[in_msg : in_msg + take])
            cur += take
        return bytes(out)

    max_chunk = 512 * 1024
    out_sync = tmp_path / "stream_sync.grib2"
    tracemalloc.start()
    try:
        stats_s = gribx.download_remote_grib(
            "https://example.org/big.grib2",
            out_sync,
            entries=entries,
            fetcher=_fetcher,
            max_gap_bytes=0,
            max_chunk_bytes=max_chunk,
            max_concurrency=4,
            validate=False,
        )
        _, peak_sync = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    total_written = n_msgs * len(msg)
    assert stats_s["written_bytes"] == total_written
    assert stats_s["range_requests"] >= total_written // max_chunk
    assert peak_sync < max_chunk * 8  # strictly O(window * max_chunk_bytes), not O(total_written)

    out_async = tmp_path / "stream_async.grib2"
    tracemalloc.start()
    try:
        stats_a = asyncio.run(
            gribx.download_remote_grib_async(
                "https://example.org/big.grib2",
                out_async,
                entries=entries,
                fetcher=_fetcher,
                max_gap_bytes=0,
                max_chunk_bytes=max_chunk,
                max_concurrency=4,
                validate=False,
            )
        )
        _, peak_async = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert stats_a["written_bytes"] == total_written
    assert peak_async < max_chunk * 8

    # Atomic failure cleanup: corrupted payload fails validation and leaves no .tmp or partial output
    bad_target = tmp_path / "keep.grib2"
    bad_target.write_bytes(b"ORIGINAL")

    def _corrupt_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        return b"X" * (byte_range[1] - byte_range[0] + 1)

    with pytest.raises(ValueError, match="framing"):
        gribx.download_remote_grib(
            "https://example.org/bad.grib2",
            bad_target,
            entries=[{"offset": 0, "length": 64, "shortName": "t"}],
            fetcher=_corrupt_fetcher,
        )
    assert bad_target.read_bytes() == b"ORIGINAL"
    assert not list(tmp_path.glob(".gribx_dl_*.tmp"))


def test_open_remote_noaa_and_ecmwf_aliases_and_span_dedup() -> None:
    ni, nj = 12, 7
    m_t500 = _encode_msg(ni=ni, nj=nj, short_name="t", level=500, type_of_level="isobaricInhPa", seed=1)
    m_z500 = _encode_msg(ni=ni, nj=nj, short_name="gh", level=500, type_of_level="isobaricInhPa", seed=2)
    m_2t = _encode_msg(ni=ni, nj=nj, short_name="2t", level=2, type_of_level="heightAboveGround", seed=3)

    noaa_blob = m_t500 + m_z500
    # NOAA .idx uses TMP / HGT / "500 mb" and may contain duplicate (offset, length) entries
    noaa_idx = "\n".join(
        [
            "1:0:d=2024060100:TMP:500 mb:anl:",
            "2:0:d=2024060100:TMP:500 mb:anl:",
            f"3:{len(m_t500)}:d=2024060100:HGT:500 mb:anl:",
        ]
    )
    ecmwf_idx = "\n".join(
        [
            json.dumps(
                {
                    "domain": "g",
                    "date": "20240601",
                    "time": "0000",
                    "step": "0",
                    "levtype": "sfc",
                    "param": "2t",
                    "_offset": 0,
                    "_length": len(m_2t),
                }
            ),
        ]
    )

    blobs = {
        "/noaa.grib2": noaa_blob,
        "/noaa.grib2.idx": noaa_idx.encode("utf-8"),
        "/ecmwf.grib2": m_2t,
        "/ecmwf.index": ecmwf_idx.encode("utf-8"),
    }
    server, reqs, lock, base = _start_mock_server(blobs)
    try:
        ds_noaa, st_noaa = gribx.open_remote_with_stats(
            f"{base}/noaa.grib2",
            filter_by_keys={"shortName": "TMP", "typeOfLevel": "mb", "level": 500},
        )
        assert "t" in ds_noaa.data_vars
        assert ds_noaa["t"].shape == (nj, ni)
        # Span deduplication ensures duplicate matching entries are fetched only once
        assert st_noaa.bytes_read == len(m_t500)
        assert st_noaa.ranges_before == 1
        ds_noaa.close()

        ds_noaa_hgt = asyncio.run(
            gribx.open_remote_async(
                f"{base}/noaa.grib2",
                filter_by_keys={"shortName": "HGT", "typeOfLevel": "mb", "level": 500},
            )
        )
        assert "gh" in ds_noaa_hgt.data_vars
        assert ds_noaa_hgt["gh"].shape == (nj, ni)
        ds_noaa_hgt.close()

        ds_ecmwf = asyncio.run(
            gribx.open_remote_async(
                f"{base}/ecmwf.grib2",
                filter_by_keys={"param": "2t", "levtype": "sfc"},
            )
        )
        assert "t2m" in ds_ecmwf.data_vars
        assert ds_ecmwf["t2m"].shape == (nj, ni)
        ds_ecmwf.close()

        # Also check sync open_remote on ECMWF aliases
        with lock:
            reqs.clear()
        ds_ecmwf_sync = gribx.open_remote(
            f"{base}/ecmwf.grib2",
            filter_by_keys={"param": "2t", "levtype": "sfc"},
        )
        assert "t2m" in ds_ecmwf_sync.data_vars
        ds_ecmwf_sync.close()
    finally:
        server.shutdown()
        server.server_close()


def test_transient_transport_error_retry_and_fatal_error_no_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    msg = _encode_msg(short_name="t")
    idx_bytes = (json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg)}) + "\n").encode("utf-8")

    # 1. Helper classification check
    assert gribx_remote._is_transient_transport_error(ConnectionResetError(104, "reset"))
    assert gribx_remote._is_transient_transport_error(
        urllib.error.URLError(ConnectionResetError(104, "reset"))
    )
    assert gribx_remote._is_transient_transport_error(http.client.RemoteDisconnected("bye"))
    assert gribx_remote._is_transient_transport_error(http.client.IncompleteRead(b"ab", 10))
    assert not gribx_remote._is_transient_transport_error(TimeoutError("timed out"))
    assert not gribx_remote._is_transient_transport_error(ssl.SSLError("bad cert"))
    assert not gribx_remote._is_transient_transport_error(socket.gaierror(-2, "dns"))
    assert not gribx_remote._is_transient_transport_error(urllib.error.URLError(ssl.SSLError("bad cert")))
    assert not gribx_remote._is_transient_transport_error(urllib.error.URLError(socket.gaierror(-2, "dns")))

    # 2. _fetch_http_sync_with_meta recovers from URLError(ConnectionResetError)
    attempts = {"n": 0}

    class _FakeRespCtx:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self.headers = {"Content-Length": str(len(body))}
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeRespCtx:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeOpener:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def open(self, req: Any, timeout: float = 10.0) -> _FakeRespCtx:
            attempts["n"] += 1
            if self.mode == "reset_twice" and attempts["n"] <= 2:
                raise urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
            if self.mode == "ssl":
                raise urllib.error.URLError(ssl.SSLError("handshake failed"))
            if self.mode == "dns":
                raise urllib.error.URLError(socket.gaierror(-2, "name not known"))
            return _FakeRespCtx(msg if req.get_header("Range") else idx_bytes)

    monkeypatch.setattr(gribx_remote, "_build_opener", lambda _allow: _FakeOpener("reset_twice"))
    body, status, _ = gribx_remote._fetch_http_sync_with_meta(
        "https://example.org/x.grib2",
        (0, len(msg) - 1),
        connect_timeout=5.0,
        read_timeout=5.0,
        allow_env_proxy=False,
        max_retries=3,
        retry_backoff=0.0,
    )
    assert status == 200 and body == msg and attempts["n"] == 3

    # Fatal SSL and DNS errors must NOT retry
    for mode, expected_exc in (("ssl", urllib.error.URLError), ("dns", urllib.error.URLError)):
        attempts["n"] = 0
        monkeypatch.setattr(gribx_remote, "_build_opener", lambda _allow, _m=mode: _FakeOpener(_m))
        with pytest.raises(expected_exc):
            gribx_remote._fetch_http_sync_with_meta(
                "https://example.org/x.grib2",
                (0, 15),
                connect_timeout=5.0,
                read_timeout=5.0,
                allow_env_proxy=False,
                max_retries=3,
                retry_backoff=0.0,
            )
        assert attempts["n"] == 1

    # 3. _HttpKeepAliveClient recovers from ConnectionResetError across retries
    ka_calls = {"n": 0}

    class _ResetHTTPSConn:
        def __init__(self, host: str, timeout: float = 10.0) -> None:
            self.host = host

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            ka_calls["n"] += 1
            if ka_calls["n"] <= 3:
                raise ConnectionResetError(104, "reset by peer")

        def getresponse(self) -> Any:
            class _R:
                status = 206
                reason = "Partial Content"
                will_close = False
                headers = http.client.HTTPMessage()

                def getheaders(self) -> list[tuple[str, str]]:
                    return [("Content-Range", f"bytes 0-{len(msg) - 1}/{len(msg)}")]

                def read(self) -> bytes:
                    return msg

            return _R()

        def close(self) -> None:
            return

    monkeypatch.setattr(http.client, "HTTPSConnection", _ResetHTTPSConn)
    out_ka = tmp_path / "ka_reset.grib2"
    stats_ka = gribx.download_remote_grib(
        "https://example.org/ka.grib2",
        out_ka,
        entries=[{"offset": 0, "length": len(msg), "shortName": "t"}],
        max_retries=3,
        retry_backoff=0.0,
    )
    assert stats_ka["written_messages"] == 1
    assert ka_calls["n"] == 4

    # 4. Async session recovers from ConnectionResetError
    sess_calls = {"n": 0}

    class _ResetSession:
        async def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
            sess_calls["n"] += 1
            if sess_calls["n"] <= 2:
                raise ConnectionResetError(104, "Connection reset by peer")

            class _Resp:
                status_code = 206
                headers = {
                    "Content-Range": f"bytes 0-{len(msg) - 1}/{len(msg)}",
                    "Content-Length": str(len(msg)),
                }
                content = msg

                def raise_for_status(self) -> None:
                    return

            return _Resp()

    out_sess = tmp_path / "sess_reset.grib2"
    stats_sess = asyncio.run(
        gribx.download_remote_grib_async(
            "https://example.org/sess.grib2",
            out_sess,
            entries=[{"offset": 0, "length": len(msg), "shortName": "t"}],
            session=_ResetSession(),
            max_retries=3,
            retry_backoff=0.0,
        )
    )
    assert stats_sess["written_messages"] == 1
    assert sess_calls["n"] == 3


def test_sync_remote_bounded_concurrency_speedup_and_inline_bypass(tmp_path: Path) -> None:
    ni, nj = 24, 13
    n_msgs = 6
    msgs = [
        _encode_msg(
            ni=ni,
            nj=nj,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 1,
            packing="simple",
            bits_per_value=16,
        )
        for i in range(n_msgs)
    ]
    # Separate messages with padding > max_gap_bytes=0 so each message is its own coalesced range.
    pad = b"\x00" * 128
    blob_parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    offset = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 * (i + 1),
                "_offset": offset,
                "_length": len(m),
            }
        )
        blob_parts.append(m)
        offset += len(m)
        blob_parts.append(pad)
        offset += len(pad)
    blob = b"".join(blob_parts)
    idx_bytes = ("\n".join(json.dumps(e) for e in entries) + "\n").encode("utf-8")

    delay_s = 0.05
    state_lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    class _DelayedRangeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/multi.grib2.index":
                self.send_response(200)
                self.send_header("Content-Length", str(len(idx_bytes)))
                self.end_headers()
                self.wfile.write(idx_bytes)
                return
            if self.path != "/multi.grib2":
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            with state_lock:
                state["in_flight"] += 1
                state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
            try:
                time.sleep(delay_s)
                if rng and rng.startswith("bytes="):
                    s_str, e_str = rng[6:].split("-", 1)
                    s, e = int(s_str), min(int(e_str), len(blob) - 1)
                    chunk = blob[s : e + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {s}-{e}/{len(blob)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            finally:
                with state_lock:
                    state["in_flight"] -= 1

    server = _QuietHTTPServer(("127.0.0.1", 0), _DelayedRangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    url = f"{base}/multi.grib2"

    try:
        # 1. open_remote (full pull): max_concurrency=1 vs max_concurrency=4
        state["max_in_flight"] = 0
        t0 = time.monotonic()
        ds_seq = gribx.open_remote(url, max_gap_bytes=0, max_concurrency=1)
        elapsed_seq = time.monotonic() - t0
        assert state["max_in_flight"] == 1

        state["max_in_flight"] = 0
        t0 = time.monotonic()
        ds_par = gribx.open_remote(url, max_gap_bytes=0, max_concurrency=4)
        elapsed_par = time.monotonic() - t0
        assert state["max_in_flight"] >= 2
        assert state["max_in_flight"] <= 4
        assert elapsed_par < elapsed_seq * 0.75
        np.testing.assert_allclose(ds_par["t"].values, ds_seq["t"].values, rtol=0.0, atol=0.0)
        ds_seq.close()
        ds_par.close()

        # 2. open_remote (sliced pull across prefix and data requests)
        state["max_in_flight"] = 0
        ds_slice_seq = gribx.open_remote(
            url,
            lat_slice=slice(60.0, -60.0),
            lon_slice=slice(30.0, 180.0),
            max_gap_bytes=0,
            prefix_bytes=256,
            max_concurrency=1,
        )
        assert state["max_in_flight"] == 1

        state["max_in_flight"] = 0
        ds_slice_par = gribx.open_remote(
            url,
            lat_slice=slice(60.0, -60.0),
            lon_slice=slice(30.0, 180.0),
            max_gap_bytes=0,
            prefix_bytes=256,
            max_concurrency=4,
        )
        assert state["max_in_flight"] >= 2
        assert state["max_in_flight"] <= 4
        np.testing.assert_allclose(ds_slice_par["t"].values, ds_slice_seq["t"].values, rtol=0.0, atol=0.0)
        ds_slice_seq.close()
        ds_slice_par.close()

        # 3. download_remote_grib: max_concurrency=1 vs max_concurrency=4
        out_seq = tmp_path / "dl_seq.grib2"
        state["max_in_flight"] = 0
        t0 = time.monotonic()
        st_seq = gribx.download_remote_grib(url, out_seq, max_gap_bytes=0, max_concurrency=1)
        dl_elapsed_seq = time.monotonic() - t0
        assert state["max_in_flight"] == 1

        out_par = tmp_path / "dl_par.grib2"
        state["max_in_flight"] = 0
        t0 = time.monotonic()
        st_par = gribx.download_remote_grib(url, out_par, max_gap_bytes=0, max_concurrency=4)
        dl_elapsed_par = time.monotonic() - t0
        assert state["max_in_flight"] >= 2
        assert state["max_in_flight"] <= 4
        assert dl_elapsed_par < dl_elapsed_seq * 0.75
        assert out_par.read_bytes() == out_seq.read_bytes() == b"".join(msgs)
        assert st_par["written_bytes"] == st_seq["written_bytes"]
        assert st_par["full_object_bytes"] == len(blob)

        # 4. HttpRangeSource.read_ranges: preserves exact order & respects max_concurrency
        req_spans = [(e["_offset"], e["_length"]) for e in reversed(entries)]
        expected_chunks = list(reversed(msgs))
        with gribx.HttpRangeSource(url, max_concurrency=4) as src:
            state["max_in_flight"] = 0
            t0 = time.monotonic()
            got_seq = src.read_ranges(req_spans, max_gap_bytes=0, max_concurrency=1)
            hr_elapsed_seq = time.monotonic() - t0
            assert state["max_in_flight"] == 1
            assert got_seq == expected_chunks

            state["max_in_flight"] = 0
            t0 = time.monotonic()
            got_par = src.read_ranges(req_spans, max_gap_bytes=0)
            hr_elapsed_par = time.monotonic() - t0
            assert state["max_in_flight"] >= 2
            assert state["max_in_flight"] <= 4
            assert hr_elapsed_par < hr_elapsed_seq * 0.75
            assert got_par == expected_chunks
            assert src.total_len() == len(blob)
    finally:
        server.shutdown()
        server.server_close()

    # 5. max_concurrency=1 bypasses ThreadPoolExecutor and executes inline on the calling thread
    main_tid = threading.get_ident()
    seen_tids: set[int] = set()

    def _inline_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        seen_tids.add(threading.get_ident())
        assert byte_range is not None
        return blob[byte_range[0] : byte_range[1] + 1]

    out_inline = tmp_path / "inline.grib2"
    gribx.download_remote_grib(
        url,
        out_inline,
        entries=entries,
        fetcher=_inline_fetcher,
        max_gap_bytes=0,
        max_concurrency=1,
    )
    assert seen_tids == {main_tid}


def test_sync_remote_connection_pool_thread_safety_retries_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    n_msgs = 8
    msgs = [
        _encode_msg(
            ni=10,
            nj=6,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 10,
        )
        for i in range(n_msgs)
    ]
    pad = b"\x00" * 64
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    off = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 * (i + 1),
                "_offset": off,
                "_length": len(m),
            }
        )
        parts.append(m)
        off += len(m)
        parts.append(pad)
        off += len(pad)
    blob = b"".join(parts)

    # Inject transient 503 responses on the server while verifying every HTTPConnection is
    # exclusively owned by a single thread at a time and closed cleanly on exit.
    transient = {"/flaky.grib2": [(503, {}), (503, {})]}
    server, _, _, base = _start_mock_server(
        {"/flaky.grib2": blob},
        transient_plan=transient,
        slow_paths={"/flaky.grib2": 0.01},
    )

    real_http_conn = http.client.HTTPConnection
    conn_lock = threading.Lock()
    stats = {"opened": 0, "closed": 0, "concurrent_violations": 0, "reset_injected": 0}

    class _TrackedHTTPConnection(real_http_conn):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._busy_lock = threading.Lock()
            self._closed_tracked = False
            with conn_lock:
                stats["opened"] += 1

        def request(self, method: str, url: str, *args: Any, **kwargs: Any) -> None:
            if not self._busy_lock.acquire(blocking=False):
                with conn_lock:
                    stats["concurrent_violations"] += 1
                self._busy_lock.acquire()
            try:
                with conn_lock:
                    inject_reset = stats["reset_injected"] < 2
                    if inject_reset:
                        stats["reset_injected"] += 1
                if inject_reset:
                    raise ConnectionResetError(104, "simulated parallel reset")
                super().request(method, url, *args, **kwargs)
            except BaseException:
                self._busy_lock.release()
                raise

        def getresponse(self) -> http.client.HTTPResponse:
            try:
                return super().getresponse()
            finally:
                self._busy_lock.release()

        def close(self) -> None:
            with conn_lock:
                if not self._closed_tracked:
                    self._closed_tracked = True
                    stats["closed"] += 1
            super().close()

    monkeypatch.setattr(http.client, "HTTPConnection", _TrackedHTTPConnection)
    url = f"{base}/flaky.grib2"
    try:
        # 1. open_remote parallel pull + retries + cleanup
        ds = gribx.open_remote(
            url,
            entries=entries,
            max_gap_bytes=0,
            max_concurrency=4,
            max_retries=4,
            retry_backoff=0.0,
        )
        assert ds["t"].shape == (n_msgs, 6, 10)
        ds.close()
        assert stats["concurrent_violations"] == 0
        assert stats["opened"] >= 2
        assert stats["closed"] == stats["opened"]

        # 2. download_remote_grib parallel pull + cleanup
        out_dl = tmp_path / "safe_dl.grib2"
        dl_stats = gribx.download_remote_grib(
            url,
            out_dl,
            entries=entries,
            max_gap_bytes=0,
            max_concurrency=4,
            max_retries=4,
            retry_backoff=0.0,
        )
        assert dl_stats["written_messages"] == n_msgs
        assert out_dl.read_bytes() == b"".join(msgs)
        assert stats["concurrent_violations"] == 0
        assert stats["closed"] == stats["opened"]

        # 3. HttpRangeSource.read_ranges parallel pull + close()
        spans = [(e["_offset"], e["_length"]) for e in entries]
        with gribx.HttpRangeSource(url, max_concurrency=4, max_retries=4, retry_backoff=0.0) as src:
            got = src.read_ranges(spans, max_gap_bytes=0)
            assert got == msgs
        assert stats["concurrent_violations"] == 0
        assert stats["closed"] == stats["opened"]
    finally:
        server.shutdown()
        server.server_close()

    # 4. Concurrent S3 301 region redirects share synchronized redirect host cache cleanly
    s3_lock = threading.Lock()
    s3_opened = 0
    s3_closed = 0
    s3_redirect_hits = 0

    class _FakeS3Resp:
        def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
            self.status = status
            self.reason = "Moved Permanently" if status == 301 else "Partial Content"
            self.headers = http.client.HTTPMessage()
            for k, v in headers.items():
                self.headers[k] = v
            self._headers_list = list(headers.items())
            self._body = body
            self.will_close = False

        def getheaders(self) -> list[tuple[str, str]]:
            return list(self._headers_list)

        def read(self) -> bytes:
            return self._body

    class _FakeS3HTTPSConnection:
        def __init__(self, host: str, timeout: float = 10.0) -> None:
            nonlocal s3_opened
            self.host = host
            self.timeout = timeout
            self._closed = False
            self._last_hdrs: dict[str, str] = {}
            with s3_lock:
                s3_opened += 1

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            self._last_hdrs = dict(headers or {})

        def getresponse(self) -> _FakeS3Resp:
            nonlocal s3_redirect_hits
            if self.host == "demo-bucket.s3.amazonaws.com":
                with s3_lock:
                    s3_redirect_hits += 1
                return _FakeS3Resp(301, {"x-amz-bucket-region": "us-west-2"}, b"")
            assert self.host == "demo-bucket.s3.us-west-2.amazonaws.com"
            rng = self._last_hdrs.get("Range", "")
            s_str, e_str = rng.removeprefix("bytes=").split("-", 1)
            s, e = int(s_str), min(int(e_str), len(blob) - 1)
            chunk = blob[s : e + 1]
            return _FakeS3Resp(
                206,
                {"Content-Range": f"bytes {s}-{e}/{len(blob)}", "Content-Length": str(len(chunk))},
                chunk,
            )

        def close(self) -> None:
            nonlocal s3_closed
            with s3_lock:
                if not self._closed:
                    self._closed = True
                    s3_closed += 1

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeS3HTTPSConnection)
    out_s3 = tmp_path / "s3_parallel.grib2"
    s3_stats = gribx.download_remote_grib(
        "s3://demo-bucket/multi.grib2",
        out_s3,
        entries=entries,
        max_gap_bytes=0,
        max_concurrency=4,
    )
    assert s3_stats["written_messages"] == n_msgs
    assert out_s3.read_bytes() == b"".join(msgs)
    assert s3_redirect_hits >= 1
    assert s3_closed == s3_opened


def test_sync_download_memory_window_bounds_in_flight_buffers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    n_msgs = 10
    msgs = [
        _encode_msg(
            ni=16,
            nj=9,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 20,
        )
        for i in range(n_msgs)
    ]
    pad = b"\x00" * 64
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    off = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 * (i + 1),
                "_offset": off,
                "_length": len(m),
            }
        )
        parts.append(m)
        off += len(m)
        parts.append(pad)
        off += len(pad)
    blob = b"".join(parts)

    window_cap = 2
    monkeypatch.setattr(
        gribx_remote,
        "_resolve_remote_window",
        lambda conc, chunk_b, **kw: max(1, min(int(conc), window_cap)),
    )

    lock = threading.Lock()
    tracker = {"in_flight": 0, "max_in_flight": 0, "fetched": 0, "written": 0, "max_live_buffers": 0}

    def _window_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        with lock:
            tracker["in_flight"] += 1
            tracker["max_in_flight"] = max(tracker["max_in_flight"], tracker["in_flight"])
        try:
            time.sleep(0.015)
            chunk = blob[byte_range[0] : byte_range[1] + 1]
        finally:
            with lock:
                tracker["in_flight"] -= 1
                tracker["fetched"] += 1
                live = tracker["fetched"] - tracker["written"]
                tracker["max_live_buffers"] = max(tracker["max_live_buffers"], live)
        return chunk

    real_write = gribx_remote._write_coalesced_chunk_items

    def _tracked_write(*args: Any, **kwargs: Any) -> int:
        with lock:
            live_before = tracker["fetched"] - tracker["written"]
            assert live_before <= window_cap
        written = real_write(*args, **kwargs)
        with lock:
            tracker["written"] += 1
        return written

    monkeypatch.setattr(gribx_remote, "_write_coalesced_chunk_items", _tracked_write)

    out_path = tmp_path / "windowed.grib2"
    stats = gribx.download_remote_grib(
        "https://example.invalid/windowed.grib2",
        out_path,
        entries=entries,
        fetcher=_window_fetcher,
        max_gap_bytes=0,
        max_concurrency=8,
        validate=True,
    )
    assert stats["written_messages"] == n_msgs
    assert out_path.read_bytes() == b"".join(msgs)
    assert tracker["max_in_flight"] == window_cap
    assert tracker["max_live_buffers"] <= window_cap


def test_http_range_source_reuses_executor_without_client_leak() -> None:
    n_msgs = 6
    msgs = [
        _encode_msg(
            ni=10,
            nj=6,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 30,
        )
        for i in range(n_msgs)
    ]
    pad = b"\x00" * 64
    parts: list[bytes] = []
    spans: list[tuple[int, int]] = []
    off = 0
    for m in msgs:
        spans.append((off, len(m)))
        parts.append(m)
        off += len(m)
        parts.append(pad)
        off += len(pad)
    blob = b"".join(parts)

    server, _, _, base = _start_mock_server({"/reuse.grib2": blob})
    url = f"{base}/reuse.grib2"
    try:
        # Inline paths (single coalesced range or max_concurrency=1) do not create an executor.
        with gribx.HttpRangeSource(url, max_concurrency=4) as inline_src:
            assert inline_src.read_ranges([spans[0]], max_gap_bytes=0) == [msgs[0]]
            assert inline_src._executor is None
            assert inline_src.read_ranges(spans, max_gap_bytes=0, max_concurrency=1) == msgs
            assert inline_src._executor is None

        # 20 repeated parallel read_ranges() calls reuse one executor and bound keep-alive clients.
        src = gribx.HttpRangeSource(url, max_concurrency=4)
        first_executor = None
        for _ in range(20):
            got = src.read_ranges(spans, max_gap_bytes=0)
            assert got == msgs
            assert src._executor is not None
            if first_executor is None:
                first_executor = src._executor
            else:
                assert src._executor is first_executor
        assert len(src._client._clients) <= 4
        assert src._executor_workers == 4

        # Larger per-call concurrency cleanly resizes an idle executor.
        got_resized = src.read_ranges(spans, max_gap_bytes=0, max_concurrency=6)
        assert got_resized == msgs
        assert src._executor is not None
        assert src._executor is not first_executor
        assert src._executor_workers == 6

        src.close()
        assert src._executor is None
        assert src._executor_workers == 0
        assert len(src._client._clients) == 0
        # Repeated close is idempotent.
        src.close()
        assert len(src._client._clients) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_custom_sync_fetcher_defaults_single_threaded_and_honors_explicit_concurrency(
    tmp_path: Path,
) -> None:
    n_msgs = 6
    msgs = [
        _encode_msg(
            ni=10,
            nj=6,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 40,
        )
        for i in range(n_msgs)
    ]
    pad = b"\x00" * 64
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    off = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 * (i + 1),
                "_offset": off,
                "_length": len(m),
            }
        )
        parts.append(m)
        off += len(m)
        parts.append(pad)
        off += len(pad)
    blob = b"".join(parts)

    main_tid = threading.get_ident()
    lock = threading.Lock()
    state: dict[str, Any] = {"in_flight": 0, "max_in_flight": 0, "tids": set()}

    def _reset_state() -> None:
        with lock:
            state["in_flight"] = 0
            state["max_in_flight"] = 0
            state["tids"] = set()

    def _custom_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
            state["tids"].add(threading.get_ident())
        try:
            time.sleep(0.025)
            return blob[byte_range[0] : byte_range[1] + 1]
        finally:
            with lock:
                state["in_flight"] -= 1

    url = "https://example.invalid/custom_fetcher.grib2"

    # 1. open_remote defaults to single-threaded execution for custom sync fetcher.
    _reset_state()
    ds_default = gribx.open_remote(url, entries=entries, fetcher=_custom_fetcher, max_gap_bytes=0)
    assert state["max_in_flight"] == 1
    assert state["tids"] == {main_tid}

    # 2. download_remote_grib defaults to single-threaded execution for custom sync fetcher.
    _reset_state()
    out_default = tmp_path / "custom_default.grib2"
    st_default = gribx.download_remote_grib(
        url,
        out_default,
        entries=entries,
        fetcher=_custom_fetcher,
        max_gap_bytes=0,
    )
    assert st_default["written_messages"] == n_msgs
    assert state["max_in_flight"] == 1
    assert state["tids"] == {main_tid}

    # 3. Explicit max_concurrency=4 enables parallel execution even with a custom sync fetcher.
    _reset_state()
    ds_parallel = gribx.open_remote(
        url,
        entries=entries,
        fetcher=_custom_fetcher,
        max_gap_bytes=0,
        max_concurrency=4,
    )
    assert state["max_in_flight"] >= 2
    assert state["max_in_flight"] <= 4
    np.testing.assert_allclose(ds_parallel["t"].values, ds_default["t"].values, rtol=0.0, atol=0.0)
    ds_default.close()
    ds_parallel.close()

    _reset_state()
    out_parallel = tmp_path / "custom_parallel.grib2"
    st_parallel = gribx.download_remote_grib(
        url,
        out_parallel,
        entries=entries,
        fetcher=_custom_fetcher,
        max_gap_bytes=0,
        max_concurrency=4,
    )
    assert st_parallel["written_messages"] == n_msgs
    assert out_parallel.read_bytes() == out_default.read_bytes() == b"".join(msgs)
    assert state["max_in_flight"] >= 2
    assert state["max_in_flight"] <= 4

    # 4. Invalid explicit max_concurrency is rejected cleanly.
    with pytest.raises(ValueError, match="max_concurrency"):
        gribx.open_remote(url, entries=entries, fetcher=_custom_fetcher, max_concurrency=0)
    with pytest.raises(ValueError, match="max_concurrency"):
        gribx.download_remote_grib(
            url, tmp_path / "bad_conc.grib2", entries=entries, fetcher=_custom_fetcher, max_concurrency=-1
        )
    with pytest.raises(TypeError, match="max_concurrency"):
        gribx.open_remote(url, entries=entries, fetcher=_custom_fetcher, max_concurrency=True)
    with pytest.raises(ValueError, match="max_concurrency"):
        gribx.HttpRangeSource(url, max_concurrency=0)


def test_keepalive_pool_and_http_range_source_close_safety() -> None:
    msg_a = _encode_msg(ni=8, nj=5, short_name="t", level=500, type_of_level="isobaricInhPa", seed=51)
    msg_b = _encode_msg(ni=8, nj=5, short_name="t", level=850, type_of_level="isobaricInhPa", seed=52)
    pad = b"\x00" * 64
    blob = msg_a + pad + msg_b
    spans = [(0, len(msg_a)), (len(msg_a) + len(pad), len(msg_b))]
    server, _, _, base = _start_mock_server({"/close_safety.grib2": blob})
    url = f"{base}/close_safety.grib2"
    try:
        # 1. Pool rejects requests after close() and never leaks clients under concurrent close().
        pool = gribx_remote._ThreadSafeHttpKeepAlivePool(timeout=5.0, allow_env_proxy=False)
        barrier = threading.Barrier(5)
        errors: list[BaseException] = []
        err_lock = threading.Lock()

        def _worker() -> None:
            barrier.wait()
            for _ in range(10):
                try:
                    pool._get_client()
                except RuntimeError:
                    return
                except BaseException as exc:
                    with err_lock:
                        errors.append(exc)
                    return

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        barrier.wait()
        pool.close()
        for t in threads:
            t.join(timeout=5.0)
            assert not t.is_alive()

        assert errors == []
        assert len(pool._clients) == 0
        with pytest.raises(RuntimeError, match="closed"):
            pool._get_client()
        with pytest.raises(RuntimeError, match="closed"):
            pool.fetch_with_meta(url, (0, 3))
        assert len(pool._clients) == 0
        pool.close()

        # 2. HttpRangeSource shuts down executor & pool and rejects subsequent reads cleanly.
        src = gribx.HttpRangeSource(url, max_concurrency=4)
        assert src.read_ranges(spans, max_gap_bytes=0) == [msg_a, msg_b]
        assert src._executor is not None
        assert len(src._client._clients) >= 1
        src.close()
        assert src._executor is None
        assert len(src._client._clients) == 0
        with pytest.raises(RuntimeError, match="closed"):
            src.read_ranges(spans, max_gap_bytes=0)
        with pytest.raises(RuntimeError, match="closed"):
            src.read_range(0, len(msg_a))
        with pytest.raises(RuntimeError, match="closed"):
            src(url, (0, len(msg_a) - 1))
        assert src._executor is None
        assert len(src._client._clients) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_remote_window_planner_short_circuit_and_budget_aware_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from gribx import planner as gribx_planner

    n_msgs = 6
    msgs = [
        _encode_msg(
            ni=10,
            nj=6,
            short_name="t",
            level=100 * (i + 1),
            type_of_level="isobaricInhPa",
            seed=i + 60,
        )
        for i in range(n_msgs)
    ]
    pad = b"\x00" * 64
    parts: list[bytes] = []
    entries: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    off = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 * (i + 1),
                "_offset": off,
                "_length": len(m),
            }
        )
        spans.append((off, len(m)))
        parts.append(m)
        off += len(m)
        parts.append(pad)
        off += len(pad)
    blob = b"".join(parts)

    real_plan = gribx_planner.plan_io_budget
    plan_calls: list[dict[str, Any]] = []

    def _spy_plan_io_budget(*args: Any, **kwargs: Any) -> Any:
        active = gribx_planner.current_resource_budget()
        res = dict(real_plan(*args, **kwargs))
        if active is not None and active.get("max_mem_bytes") is not None:
            if int(active["max_mem_bytes"]) <= 2 * 1024 * 1024:
                res["remote_window"] = 2
        else:
            res["remote_window"] = 4
        plan_calls.append({"active": active, "remote_window": res["remote_window"]})
        return res

    monkeypatch.setattr(gribx_planner, "plan_io_budget", _spy_plan_io_budget)

    # 1. Direct _resolve_remote_window short-circuits when conc <= 1 or message_count <= 1.
    assert gribx_remote._resolve_remote_window(1, 8 * 1024 * 1024, message_count=10) == 1
    assert gribx_remote._resolve_remote_window(4, 8 * 1024 * 1024, message_count=1) == 1
    assert len(plan_calls) == 0

    in_flight_lock = threading.Lock()
    inflight = {"cur": 0, "max": 0}

    class _TrackedDelayHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path != "/cache.grib2":
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            with in_flight_lock:
                inflight["cur"] += 1
                inflight["max"] = max(inflight["max"], inflight["cur"])
            try:
                time.sleep(0.015)
                assert rng and rng.startswith("bytes=")
                s_str, e_str = rng[6:].split("-", 1)
                s, e = int(s_str), min(int(e_str), len(blob) - 1)
                chunk = blob[s : e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            finally:
                with in_flight_lock:
                    inflight["cur"] -= 1

    server = _QuietHTTPServer(("127.0.0.1", 0), _TrackedDelayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/cache.grib2"
    try:
        # 2. Single-range, single-coalesced, and max_concurrency=1 calls never invoke plan_io_budget.
        with gribx.HttpRangeSource(url, max_concurrency=4) as src:
            assert src.read_ranges([spans[0]], max_gap_bytes=0) == [msgs[0]]
            assert src.read_ranges(spans, max_gap_bytes=0, max_concurrency=1) == msgs
            assert src.read_ranges(spans, max_gap_bytes=1024) == msgs
            assert len(plan_calls) == 0

            # 3. 20 repeated multi-range calls invoke plan_io_budget at most once (cached).
            inflight["max"] = 0
            for _ in range(20):
                assert src.read_ranges(spans, max_gap_bytes=0) == msgs
            assert len(plan_calls) == 1
            assert inflight["max"] >= 3
            assert inflight["max"] <= 4

            # 4. Entering a tighter resource_budget invalidates/recomputes and honors the tighter window.
            inflight["max"] = 0
            with gribx.resource_budget(max_mem_bytes=2 * 1024 * 1024, wavefront_bytes=1024 * 1024):
                assert src.read_ranges(spans, max_gap_bytes=0) == msgs
                calls_after_enter = len(plan_calls)
                assert calls_after_enter == 2
                assert inflight["max"] <= 2
                for _ in range(5):
                    assert src.read_ranges(spans, max_gap_bytes=0) == msgs
                assert len(plan_calls) == calls_after_enter
                assert inflight["max"] <= 2

            # 5. Exiting resource_budget reuses the default cached entry with zero extra planner probes.
            assert src.read_ranges(spans, max_gap_bytes=0) == msgs
            assert len(plan_calls) == 2

            # 6. Mutating a planner env override invalidates _window_cache and re-invokes plan_io_budget.
            seen_env: list[str | None] = []
            prev_spy = gribx_planner.plan_io_budget

            def _env_spy(*args: Any, **kwargs: Any) -> Any:
                seen_env.append(os.environ.get("GRIBX_MAX_MEM_BYTES"))
                return prev_spy(*args, **kwargs)

            monkeypatch.setattr(gribx_planner, "plan_io_budget", _env_spy)
            monkeypatch.setenv("GRIBX_MAX_MEM_BYTES", str(2 * 1024 * 1024))
            assert src.read_ranges(spans, max_gap_bytes=0) == msgs
            assert seen_env == [str(2 * 1024 * 1024)]
            assert len(plan_calls) == 3
            # Repeating with the same env override hits cache with zero extra planner probes.
            assert src.read_ranges(spans, max_gap_bytes=0) == msgs
            assert len(plan_calls) == 3
            monkeypatch.delenv("GRIBX_MAX_MEM_BYTES")
            monkeypatch.setattr(gribx_planner, "plan_io_budget", _spy_plan_io_budget)

        # 7. open_remote and download_remote_grib skip plan_io_budget for mc=1 or single coalesced pull.
        plan_calls.clear()
        ds_mc1 = gribx.open_remote(url, entries=entries, max_gap_bytes=0, max_concurrency=1)
        ds_mc1.close()
        ds_single = gribx.open_remote(url, entries=entries, max_gap_bytes=1024, max_concurrency=4)
        ds_single.close()
        out_mc1 = tmp_path / "mc1.grib2"
        gribx.download_remote_grib(url, out_mc1, entries=entries, max_gap_bytes=0, max_concurrency=1)
        out_single = tmp_path / "single_coalesced.grib2"
        gribx.download_remote_grib(url, out_single, entries=entries, max_gap_bytes=1024, max_concurrency=4)
        assert len(plan_calls) == 0

        # 8. Single-entry unsliced async open/download short-circuits before calling plan_io_budget.
        ds_async_single = asyncio.run(
            gribx.open_remote_async(url, entries=[entries[0]], max_gap_bytes=0, max_concurrency=4)
        )
        ds_async_single.close()
        out_async_single = tmp_path / "async_single.grib2"
        asyncio.run(
            gribx.download_remote_grib_async(
                url, out_async_single, entries=[entries[0]], max_gap_bytes=0, max_concurrency=4
            )
        )
        assert len(plan_calls) == 0
    finally:
        server.shutdown()
        server.server_close()


def test_single_message_sliced_pull_concurrency_and_single_range_bounds() -> None:
    # 1. Single-message regional slice yields multiple disjoint Section 7 ranges and runs concurrently.
    msg = _encode_msg(
        ni=64,
        nj=20,
        short_name="t",
        level=500,
        type_of_level="isobaricInhPa",
        seed=71,
        packing="simple",
        bits_per_value=16,
    )
    entries = [
        {
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "_offset": 0,
            "_length": len(msg),
        }
    ]
    lock = threading.Lock()
    state = {"in_flight": 0, "max_in_flight": 0}

    def _sync_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        try:
            time.sleep(0.02)
            return msg[byte_range[0] : byte_range[1] + 1]
        finally:
            with lock:
                state["in_flight"] -= 1

    async def _async_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        state["in_flight"] += 1
        state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        try:
            await asyncio.sleep(0.02)
            return msg[byte_range[0] : byte_range[1] + 1]
        finally:
            state["in_flight"] -= 1

    url = "https://example.invalid/single_sliced.grib2"
    ds_ref = gribx.open_remote(
        url,
        entries=entries,
        fetcher=lambda _u, rng: msg[rng[0] : rng[1] + 1],
        lat_slice=slice(60.0, -60.0),
        lon_slice=slice(30.0, 90.0),
        max_gap_bytes=0,
        prefix_bytes=256,
        max_concurrency=1,
    )

    state["in_flight"] = 0
    state["max_in_flight"] = 0
    ds_sync, st_sync = gribx.open_remote_with_stats(
        url,
        entries=entries,
        fetcher=_sync_fetcher,
        lat_slice=slice(60.0, -60.0),
        lon_slice=slice(30.0, 90.0),
        max_gap_bytes=0,
        prefix_bytes=256,
        max_concurrency=4,
    )
    assert st_sync.ranges_after >= 4
    assert state["max_in_flight"] >= 2
    assert state["max_in_flight"] <= 4
    np.testing.assert_allclose(ds_sync["t"].values, ds_ref["t"].values, rtol=0.0, atol=0.0)
    ds_sync.close()

    state["in_flight"] = 0
    state["max_in_flight"] = 0
    ds_async, st_async = asyncio.run(
        gribx.open_remote_async_with_stats(
            url,
            entries=entries,
            fetcher=_async_fetcher,
            lat_slice=slice(60.0, -60.0),
            lon_slice=slice(30.0, 90.0),
            max_gap_bytes=0,
            prefix_bytes=256,
            max_concurrency=4,
        )
    )
    assert st_async.ranges_after >= 4
    assert state["max_in_flight"] >= 2
    assert state["max_in_flight"] <= 4
    np.testing.assert_allclose(ds_async["t"].values, ds_ref["t"].values, rtol=0.0, atol=0.0)
    ds_async.close()
    ds_ref.close()

    # 2. Single-range HttpRangeSource.read_ranges validates short reads and slices oversize payloads.
    mode = {"kind": "short"}

    class _EdgeRangeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            payload = b"12345" if mode["kind"] == "short" else b"0123456789EXTRA"
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(payload) - 1}/100")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = _QuietHTTPServer(("127.0.0.1", 0), _EdgeRangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    edge_url = f"http://127.0.0.1:{server.server_address[1]}/edge.grib2"
    try:
        with gribx.HttpRangeSource(edge_url, max_concurrency=4) as src:
            mode["kind"] = "short"
            with pytest.raises(OSError, match="short HTTP Range response"):
                src.read_ranges([(0, 10)], max_gap_bytes=0)

            mode["kind"] = "oversize"
            got = src.read_ranges([(0, 10)], max_gap_bytes=0)
            assert got == [b"0123456789"]
    finally:
        server.shutdown()
        server.server_close()


def test_open_remote_async_offloads_decode_and_planning_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simple_msg = _encode_msg(ni=16, nj=9, short_name="t", level=500, type_of_level="isobaricInhPa")
    ccsds_msg = _encode_msg(
        ni=16,
        nj=9,
        short_name="t",
        level=500,
        type_of_level="isobaricInhPa",
        packing="ccsds",
    )
    simple_entries = [
        {
            "offset": 0,
            "length": len(simple_msg),
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
        }
    ]
    ccsds_entries = [
        {
            "offset": 0,
            "length": len(ccsds_msg),
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
        }
    ]

    recorded_tids: dict[str, list[int]] = {
        "open_from_chunks": [],
        "collect_bitmap": [],
        "plan_sliced": [],
        "finalize_sliced": [],
        "finalize_tail": [],
    }

    orig_open_from_chunks = gribx_remote._open_from_chunks_and_slice
    orig_collect_bitmap = gribx_remote._collect_bitmap_tail_spans
    orig_plan_sliced = gribx_remote._plan_sliced_pull
    orig_finalize_sliced = gribx_remote._finalize_sliced_pull
    orig_finalize_tail = gribx_remote._finalize_tail_fallback

    def _wrap_open_from_chunks(*args: Any, **kwargs: Any) -> Any:
        recorded_tids["open_from_chunks"].append(threading.get_ident())
        return orig_open_from_chunks(*args, **kwargs)

    def _wrap_collect_bitmap(*args: Any, **kwargs: Any) -> Any:
        recorded_tids["collect_bitmap"].append(threading.get_ident())
        return orig_collect_bitmap(*args, **kwargs)

    def _wrap_plan_sliced(*args: Any, **kwargs: Any) -> Any:
        recorded_tids["plan_sliced"].append(threading.get_ident())
        return orig_plan_sliced(*args, **kwargs)

    def _wrap_finalize_sliced(*args: Any, **kwargs: Any) -> Any:
        recorded_tids["finalize_sliced"].append(threading.get_ident())
        return orig_finalize_sliced(*args, **kwargs)

    def _wrap_finalize_tail(*args: Any, **kwargs: Any) -> Any:
        recorded_tids["finalize_tail"].append(threading.get_ident())
        return orig_finalize_tail(*args, **kwargs)

    monkeypatch.setattr(gribx_remote, "_open_from_chunks_and_slice", _wrap_open_from_chunks)
    monkeypatch.setattr(gribx_remote, "_collect_bitmap_tail_spans", _wrap_collect_bitmap)
    monkeypatch.setattr(gribx_remote, "_plan_sliced_pull", _wrap_plan_sliced)
    monkeypatch.setattr(gribx_remote, "_finalize_sliced_pull", _wrap_finalize_sliced)
    monkeypatch.setattr(gribx_remote, "_finalize_tail_fallback", _wrap_finalize_tail)

    async def _run() -> int:
        loop_tid = threading.get_ident()

        async def _fetch_simple(_u: str, rng: tuple[int, int] | None) -> bytes:
            if rng is None:
                return simple_msg
            return simple_msg[rng[0] : rng[1] + 1]

        async def _fetch_ccsds(_u: str, rng: tuple[int, int] | None) -> bytes:
            if rng is None:
                return ccsds_msg
            return ccsds_msg[rng[0] : rng[1] + 1]

        # 1. Full-fetch path
        ds_full, st_full = await gribx.open_remote_async_with_stats(
            "https://example.invalid/simple.grib2",
            entries=simple_entries,
            fetcher=_fetch_simple,
        )
        try:
            assert st_full.strategy == "full_fetch"
            assert "t" in ds_full
        finally:
            ds_full.close()

        # 2. Sliced-pull path
        ds_sliced, st_sliced = await gribx.open_remote_async_with_stats(
            "https://example.invalid/simple.grib2",
            entries=simple_entries,
            fetcher=_fetch_simple,
            lat_slice=slice(60.0, -60.0),
            lon_slice=slice(30.0, 90.0),
            prefix_bytes=256,
        )
        try:
            assert st_sliced.strategy != "full_fallback"
            assert "t" in ds_sliced
        finally:
            ds_sliced.close()

        # 3. Tail-fallback path (CCSDS without jump_info falls back to full message)
        ds_fallback, st_fallback = await gribx.open_remote_async_with_stats(
            "https://example.invalid/ccsds.grib2",
            entries=ccsds_entries,
            fetcher=_fetch_ccsds,
            lat_slice=slice(60.0, -60.0),
            lon_slice=slice(30.0, 90.0),
            prefix_bytes=256,
        )
        try:
            assert st_fallback.strategy == "full_fallback"
            assert "t" in ds_fallback
        finally:
            ds_fallback.close()

        return loop_tid

    loop_tid = asyncio.run(_run())
    for name, tids in recorded_tids.items():
        assert tids, f"expected {name} to be called"
        assert all(tid != loop_tid for tid in tids), f"{name} ran on event-loop thread {loop_tid}"


def test_download_remote_grib_async_offloads_disk_io_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    msg0 = _encode_msg(short_name="t", level=500, type_of_level="isobaricInhPa", seed=1)
    msg1 = _encode_msg(short_name="t", level=850, type_of_level="isobaricInhPa", seed=2)
    blob = msg0 + msg1
    entries = [
        {"offset": 0, "length": len(msg0), "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 500},
        {
            "offset": len(msg0),
            "length": len(msg1),
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 850,
        },
    ]

    recorded_tids: dict[str, list[int]] = {
        "makedirs": [],
        "write_batch": [],
        "flush": [],
        "fsync": [],
        "replace": [],
    }
    orig_makedirs = os.makedirs
    orig_write_items = gribx_remote._write_coalesced_chunk_items
    orig_fdopen = os.fdopen
    orig_fsync = os.fsync
    orig_replace = os.replace

    out_dir = tmp_path / "nested_async_dl"
    out_path = out_dir / "subset.grib2"

    class _TrackedFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def write(self, data: Any) -> int:
            return int(self._inner.write(data))

        def flush(self) -> None:
            recorded_tids["flush"].append(threading.get_ident())
            self._inner.flush()

        def fileno(self) -> int:
            return int(self._inner.fileno())

        def close(self) -> None:
            self._inner.close()

    def _wrap_makedirs(name: Any, *args: Any, **kwargs: Any) -> Any:
        if os.fspath(name) == str(out_dir):
            recorded_tids["makedirs"].append(threading.get_ident())
        return orig_makedirs(name, *args, **kwargs)

    def _wrap_write_items(*args: Any, **kwargs: Any) -> int:
        recorded_tids["write_batch"].append(threading.get_ident())
        return orig_write_items(*args, **kwargs)

    def _wrap_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        return _TrackedFile(orig_fdopen(fd, *args, **kwargs))

    def _wrap_fsync(fd: int) -> None:
        recorded_tids["fsync"].append(threading.get_ident())
        orig_fsync(fd)

    def _wrap_replace(src: Any, dst: Any) -> None:
        if os.fspath(dst) == str(out_path):
            recorded_tids["replace"].append(threading.get_ident())
        orig_replace(src, dst)

    monkeypatch.setattr(os, "makedirs", _wrap_makedirs)
    monkeypatch.setattr(gribx_remote, "_write_coalesced_chunk_items", _wrap_write_items)
    monkeypatch.setattr(os, "fdopen", _wrap_fdopen)
    monkeypatch.setattr(os, "fsync", _wrap_fsync)
    monkeypatch.setattr(os, "replace", _wrap_replace)

    async def _fetcher(_u: str, rng: tuple[int, int] | None) -> bytes:
        if rng is None:
            return blob
        return blob[rng[0] : rng[1] + 1]

    async def _run() -> tuple[int, dict[str, Any]]:
        loop_tid = threading.get_ident()
        stats = await gribx.download_remote_grib_async(
            "https://example.invalid/dl.grib2",
            out_path,
            entries=entries,
            fetcher=_fetcher,
            validate=True,
        )
        return loop_tid, stats

    loop_tid, stats = asyncio.run(_run())
    assert stats["written_messages"] == 2
    assert out_path.read_bytes() == blob
    assert list(out_dir.glob(".gribx_dl_*.tmp")) == []
    for name, tids in recorded_tids.items():
        assert tids, f"expected {name} to be called"
        assert all(tid != loop_tid for tid in tids), f"{name} ran on event-loop thread {loop_tid}"


def test_async_remote_event_loop_heartbeat_responsiveness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    msg0 = _encode_msg(ni=16, nj=9, short_name="t", level=500, type_of_level="isobaricInhPa", seed=1)
    msg1 = _encode_msg(ni=16, nj=9, short_name="t", level=850, type_of_level="isobaricInhPa", seed=2)
    blob = msg0 + msg1
    entries = [
        {"offset": 0, "length": len(msg0), "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 500},
        {
            "offset": len(msg0),
            "length": len(msg1),
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 850,
        },
    ]

    orig_open_from_chunks = gribx_remote._open_from_chunks_and_slice
    orig_write_items = gribx_remote._write_coalesced_chunk_items
    orig_fsync = os.fsync

    def _slow_open_from_chunks(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.08)
        return orig_open_from_chunks(*args, **kwargs)

    def _slow_write_items(*args: Any, **kwargs: Any) -> int:
        time.sleep(0.06)
        return orig_write_items(*args, **kwargs)

    def _slow_fsync(fd: int) -> None:
        time.sleep(0.06)
        orig_fsync(fd)

    monkeypatch.setattr(gribx_remote, "_open_from_chunks_and_slice", _slow_open_from_chunks)
    monkeypatch.setattr(gribx_remote, "_write_coalesced_chunk_items", _slow_write_items)
    monkeypatch.setattr(os, "fsync", _slow_fsync)

    async def _fetcher(_u: str, rng: tuple[int, int] | None) -> bytes:
        await asyncio.sleep(0.002)
        if rng is None:
            return blob
        return blob[rng[0] : rng[1] + 1]

    async def _measure_heartbeat(coro_fn: Any) -> tuple[float, int]:
        stop = False
        lags_ms: list[float] = []

        async def _heartbeat() -> None:
            interval = 0.005
            prev = time.perf_counter()
            while not stop:
                await asyncio.sleep(interval)
                now = time.perf_counter()
                lags_ms.append(max(0.0, (now - prev - interval) * 1000.0))
                prev = now

        hb = asyncio.create_task(_heartbeat())
        try:
            await coro_fn()
        finally:
            stop = True
            await hb
        return (max(lags_ms) if lags_ms else 0.0), len(lags_ms)

    async def _run_all() -> tuple[tuple[float, int], tuple[float, int]]:
        async def _open_concurrent() -> None:
            dss = await asyncio.gather(
                *(
                    gribx.open_remote_async(
                        "https://example.invalid/hb.grib2",
                        entries=entries,
                        fetcher=_fetcher,
                    )
                    for _ in range(3)
                )
            )
            for ds in dss:
                ds.close()

        async def _download_one() -> None:
            await gribx.download_remote_grib_async(
                "https://example.invalid/hb.grib2",
                tmp_path / "hb_out.grib2",
                entries=entries,
                fetcher=_fetcher,
                validate=True,
            )

        open_res = await _measure_heartbeat(_open_concurrent)
        dl_res = await _measure_heartbeat(_download_one)
        return open_res, dl_res

    (open_max_lag, open_beats), (dl_max_lag, dl_beats) = asyncio.run(_run_all())
    # Blocking decode/fsync sleeps 60-80 ms; if offloading is reverted, max lag spikes >= 60 ms.
    assert open_beats >= 5
    assert open_max_lag < 45.0, f"open_remote_async stalled event loop: max_lag={open_max_lag:.1f}ms"
    assert dl_beats >= 8
    assert dl_max_lag < 45.0, f"download_remote_grib_async stalled event loop: max_lag={dl_max_lag:.1f}ms"


def test_download_remote_grib_async_cancellation_cleans_up_temp_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    msgs = [
        _encode_msg(short_name="t", level=500 + 50 * i, type_of_level="isobaricInhPa", seed=i + 1)
        for i in range(3)
    ]
    blob = b"".join(msgs)
    entries = []
    off = 0
    for i, m in enumerate(msgs):
        entries.append(
            {
                "offset": off,
                "length": len(m),
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500 + 50 * i,
            }
        )
        off += len(m)

    # 1. Cancel while awaiting the second HTTP batch after the first batch has been written.
    out_fetch_cancel = tmp_path / "cancel_during_fetch.grib2"

    async def _run_cancel_during_fetch() -> None:
        fetch_calls = 0
        second_fetch_started = asyncio.Event()

        async def _fetcher(_u: str, rng: tuple[int, int] | None) -> bytes:
            nonlocal fetch_calls
            fetch_calls += 1
            if fetch_calls == 2:
                second_fetch_started.set()
                await asyncio.sleep(5.0)
            assert rng is not None
            return blob[rng[0] : rng[1] + 1]

        task = asyncio.create_task(
            gribx.download_remote_grib_async(
                "https://example.invalid/cancel_fetch.grib2",
                out_fetch_cancel,
                entries=entries,
                fetcher=_fetcher,
                max_gap_bytes=0,
                max_chunk_bytes=len(msgs[0]),
                max_concurrency=1,
                validate=True,
            )
        )
        await asyncio.wait_for(second_fetch_started.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_cancel_during_fetch())
    assert not out_fetch_cancel.exists()
    assert list(tmp_path.glob(".gribx_dl_*.tmp")) == []

    # 2. Cancel while a worker thread is actively writing a batch to disk.
    out_write_cancel = tmp_path / "cancel_during_write.grib2"
    write_entered = threading.Event()
    allow_write_finish = threading.Event()
    orig_write_items = gribx_remote._write_coalesced_chunk_items

    def _blocking_write_items(*args: Any, **kwargs: Any) -> int:
        write_entered.set()
        allow_write_finish.wait(timeout=5.0)
        return orig_write_items(*args, **kwargs)

    monkeypatch.setattr(gribx_remote, "_write_coalesced_chunk_items", _blocking_write_items)

    async def _run_cancel_during_write() -> None:
        async def _fetcher(_u: str, rng: tuple[int, int] | None) -> bytes:
            assert rng is not None
            return blob[rng[0] : rng[1] + 1]

        task = asyncio.create_task(
            gribx.download_remote_grib_async(
                "https://example.invalid/cancel_write.grib2",
                out_write_cancel,
                entries=entries,
                fetcher=_fetcher,
                max_gap_bytes=0,
                max_chunk_bytes=len(msgs[0]),
                max_concurrency=1,
                validate=True,
            )
        )
        while not write_entered.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        await asyncio.sleep(0.01)
        allow_write_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_cancel_during_write())
    assert not out_write_cancel.exists()
    assert list(tmp_path.glob(".gribx_dl_*.tmp")) == []


def _start_concurrent_tracking_server(
    blobs: dict[str, bytes],
    *,
    delay_seconds: float,
):
    lock = threading.Lock()
    stats: dict[str, Any] = {"in_flight": 0, "max_in_flight": 0, "requests": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            rng = self.headers.get("Range")
            with lock:
                stats["requests"] += 1
                stats["in_flight"] += 1
                if stats["in_flight"] > stats["max_in_flight"]:
                    stats["max_in_flight"] = stats["in_flight"]
            try:
                if delay_seconds > 0.0:
                    time.sleep(delay_seconds)
                data = blobs.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",", 1)[0].strip()
                    s_str, e_str = spec.split("-", 1)
                    start = int(s_str) if s_str else 0
                    end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                    chunk = data[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)
            finally:
                with lock:
                    stats["in_flight"] -= 1

    server = _QuietHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, stats, lock, f"http://127.0.0.1:{port}"


def _build_fixed_stride_archive(
    n_times: int,
    vars_spec: tuple[tuple[str, int], ...],
) -> tuple[bytes, int, list[bytes]]:
    raw_slots: list[bytes] = []
    for hr in range(n_times):
        for var_i, (sn, lv) in enumerate(vars_spec):
            raw_slots.append(
                _encode_msg(
                    ni=8,
                    nj=5,
                    short_name=sn,
                    level=lv,
                    type_of_level="isobaricInhPa",
                    data_date=20240601,
                    data_time=hr * 100,
                    seed=hr * 10 + var_i,
                )
            )
    max_slot_len = max(len(x) for x in raw_slots)
    fixed_stride = ((max_slot_len + 64) + 63) // 64 * 64
    fixed_blob = b"".join(x.ljust(fixed_stride, b"\x00") for x in raw_slots)
    return fixed_blob, fixed_stride, raw_slots


def test_sync_fixed_stride_probe_concurrent_speedup(tmp_path: Path) -> None:
    # 8 hourly steps x 3 variables = 24 fixed-stride slots (small-archive full probe)
    fixed_blob, fixed_stride, raw_slots = _build_fixed_stride_archive(8, (("t", 500), ("u", 850), ("v", 850)))
    # 8 hourly steps x 8 variables = 64 fixed-stride slots (large regular discovery with ensure_slots)
    large_vars = tuple((sn, lv) for sn in ("t", "u", "v", "q") for lv in (500, 850))
    large_blob, _large_stride, _ = _build_fixed_stride_archive(8, large_vars)

    server, stats, lock, base = _start_concurrent_tracking_server(
        {"/fixed.grib2": fixed_blob, "/large.grib2": large_blob},
        delay_seconds=0.025,
    )

    def _reset_stats() -> None:
        with lock:
            stats["in_flight"] = 0
            stats["max_in_flight"] = 0
            stats["requests"] = 0

    try:
        url = f"{base}/fixed.grib2"

        # 1. probe_remote_index: max_concurrency=1 vs max_concurrency=8
        _reset_stats()
        t0 = time.monotonic()
        entries_seq = gribx.probe_remote_index(
            url, stride_bytes="auto", max_probe_messages=64, max_concurrency=1
        )
        dt_seq = time.monotonic() - t0
        with lock:
            seq_max_in_flight = stats["max_in_flight"]

        _reset_stats()
        t0 = time.monotonic()
        entries_par = gribx.probe_remote_index(
            url, stride_bytes="auto", max_probe_messages=64, max_concurrency=8
        )
        dt_par = time.monotonic() - t0
        with lock:
            par_max_in_flight = stats["max_in_flight"]

        assert len(entries_seq) == len(raw_slots) == 24
        assert entries_par == entries_seq
        assert seq_max_in_flight == 1
        assert par_max_in_flight >= 4
        assert dt_seq / max(dt_par, 1e-6) >= 3.0

        # 2. open_remote forwards eff_max_concurrency into fixed-stride probing
        _reset_stats()
        t0 = time.monotonic()
        ds_seq = gribx.open_remote(
            url,
            stride_bytes="auto",
            max_probe_messages=64,
            filter_by_keys={"shortName": "t"},
            max_concurrency=1,
        )
        dt_open_seq = time.monotonic() - t0
        with lock:
            open_seq_in_flight = stats["max_in_flight"]

        _reset_stats()
        t0 = time.monotonic()
        ds_par = gribx.open_remote(
            url,
            stride_bytes="auto",
            max_probe_messages=64,
            filter_by_keys={"shortName": "t"},
            max_concurrency=8,
        )
        dt_open_par = time.monotonic() - t0
        with lock:
            open_par_in_flight = stats["max_in_flight"]

        np.testing.assert_allclose(ds_par["t"].values, ds_seq["t"].values, rtol=0.0, atol=0.0)
        ds_seq.close()
        ds_par.close()
        assert open_seq_in_flight == 1
        assert open_par_in_flight >= 4
        assert dt_open_seq / max(dt_open_par, 1e-6) >= 3.0

        # 3. download_remote_grib forwards eff_max_concurrency into fixed-stride probing
        out_seq = tmp_path / "dl_seq.grib2"
        out_par = tmp_path / "dl_par.grib2"
        _reset_stats()
        t0 = time.monotonic()
        st_seq = gribx.download_remote_grib(
            url,
            out_seq,
            stride_bytes="auto",
            max_probe_messages=64,
            filter_by_keys={"shortName": "t"},
            max_concurrency=1,
        )
        dt_dl_seq = time.monotonic() - t0
        with lock:
            dl_seq_in_flight = stats["max_in_flight"]

        _reset_stats()
        t0 = time.monotonic()
        st_par = gribx.download_remote_grib(
            url,
            out_par,
            stride_bytes="auto",
            max_probe_messages=64,
            filter_by_keys={"shortName": "t"},
            max_concurrency=8,
        )
        dt_dl_par = time.monotonic() - t0
        with lock:
            dl_par_in_flight = stats["max_in_flight"]

        assert st_par["written_messages"] == st_seq["written_messages"] == 8
        assert out_par.read_bytes() == out_seq.read_bytes()
        assert dl_seq_in_flight == 1
        assert dl_par_in_flight >= 4
        assert dt_dl_seq / max(dt_dl_par, 1e-6) >= 3.0

        # 4. Large regular discovery (anchor, template, and verification stages via ensure_slots) runs concurrently
        large_url = f"{base}/large.grib2"
        _reset_stats()
        inferred_seq = gribx.probe_remote_index(
            large_url, stride_bytes="auto", max_probe_messages=10, max_concurrency=1
        )
        with lock:
            large_seq_in_flight = stats["max_in_flight"]

        _reset_stats()
        inferred_par = gribx.probe_remote_index(
            large_url, stride_bytes="auto", max_probe_messages=10, max_concurrency=8
        )
        with lock:
            large_par_in_flight = stats["max_in_flight"]

        assert len(inferred_par) == 64
        assert inferred_par == inferred_seq
        assert large_seq_in_flight == 1
        assert large_par_in_flight >= 3
        assert fixed_stride > 0
    finally:
        server.shutdown()
        server.server_close()


def test_probe_remote_index_custom_sync_fetcher_concurrency_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_blob, fixed_stride, raw_slots = _build_fixed_stride_archive(6, (("t", 500), ("u", 850)))
    main_tid = threading.get_ident()
    lock = threading.Lock()
    state: dict[str, Any] = {"in_flight": 0, "max_in_flight": 0, "tids": set()}

    def _reset() -> None:
        with lock:
            state["in_flight"] = 0
            state["max_in_flight"] = 0
            state["tids"] = set()

    def _custom_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        with lock:
            state["in_flight"] += 1
            state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
            state["tids"].add(threading.get_ident())
        try:
            time.sleep(0.015)
            return fixed_blob[byte_range[0] : byte_range[1] + 1]
        finally:
            with lock:
                state["in_flight"] -= 1

    # 1. Verify probe_remote_index resolves default max_concurrency=1 for custom sync fetcher
    #    and forwards explicit max_concurrency > 1 when requested.
    seen_max_conc: list[int] = []
    orig_impl = gribx_remote._probe_remote_index_sync_impl

    def _spy_impl(*args: Any, **kwargs: Any) -> tuple[list[dict[str, Any]], int | None]:
        seen_max_conc.append(int(kwargs.get("max_concurrency", 1)))
        return orig_impl(*args, **kwargs)

    monkeypatch.setattr(gribx_remote, "_probe_remote_index_sync_impl", _spy_impl)
    url = "https://example.invalid/custom_probe.grib2"

    _reset()
    entries_default = gribx.probe_remote_index(
        url, stride_bytes=fixed_stride, max_probe_messages=32, fetcher=_custom_fetcher
    )
    assert len(entries_default) == len(raw_slots)
    assert seen_max_conc[-1] == 1
    assert state["max_in_flight"] == 1
    assert state["tids"] == {main_tid}

    _reset()
    entries_explicit = gribx.probe_remote_index(
        url,
        stride_bytes=fixed_stride,
        max_probe_messages=32,
        fetcher=_custom_fetcher,
        max_concurrency=4,
    )
    assert len(entries_explicit) == len(raw_slots)
    assert seen_max_conc[-1] == 4

    # 2. Direct _probe_remote_index_sync_impl with known total_bytes:
    #    max_concurrency=1 stays single-threaded and never creates a ThreadPoolExecutor;
    #    explicit max_concurrency=4 runs concurrently across workers.
    _reset()
    entries_serial, _ = orig_impl(
        url,
        stride_bytes=fixed_stride,
        probe_bytes=4096,
        max_probe_messages=32,
        fetch_obj_range=lambda rng: _custom_fetcher(url, rng),
        get_total_bytes=lambda: len(fixed_blob),
        prefer_local=False,
        defs_list=None,
        max_concurrency=1,
    )
    assert len(entries_serial) == len(raw_slots)
    assert state["max_in_flight"] == 1
    assert state["tids"] == {main_tid}

    _reset()
    entries_par, _ = orig_impl(
        url,
        stride_bytes=fixed_stride,
        probe_bytes=4096,
        max_probe_messages=32,
        fetch_obj_range=lambda rng: _custom_fetcher(url, rng),
        get_total_bytes=lambda: len(fixed_blob),
        prefer_local=False,
        defs_list=None,
        max_concurrency=4,
    )
    assert entries_par == entries_serial
    assert 2 <= state["max_in_flight"] <= 4

    # 3. Invalid max_concurrency is rejected cleanly.
    with pytest.raises(ValueError, match="max_concurrency"):
        gribx.probe_remote_index(url, fetcher=_custom_fetcher, max_concurrency=0)
    with pytest.raises(TypeError, match="max_concurrency"):
        gribx.probe_remote_index(url, fetcher=_custom_fetcher, max_concurrency=True)


def test_probe_remote_index_sync_concurrent_and_async_parity() -> None:
    # 12 hourly steps x 3 variables = 36 fixed-stride slots
    fixed_blob, fixed_stride, raw_slots = _build_fixed_stride_archive(
        12, (("t", 500), ("u", 850), ("v", 850))
    )

    # Irregular archive 1: corrupted variable at midpoint block
    irreg_var_slots = list(raw_slots)
    irreg_var_slots[len(irreg_var_slots) // 2] = _encode_msg(
        ni=8,
        nj=5,
        short_name="q",
        level=700,
        type_of_level="isobaricInhPa",
        data_date=20240601,
        data_time=600,
        seed=99,
    )
    irreg_var_blob = b"".join(x.ljust(fixed_stride, b"\x00") for x in irreg_var_slots)

    # Irregular archive 2: corrupted magic at last slot
    irreg_magic_buf = bytearray(fixed_blob)
    last_slot_off = (len(raw_slots) - 1) * fixed_stride
    irreg_magic_buf[last_slot_off : last_slot_off + 4] = b"NOPE"
    irreg_magic_blob = bytes(irreg_magic_buf)

    # Irregular archive 3: corrupted time key inside first time block (slot 2)
    irreg_first_slots = list(raw_slots)
    irreg_first_slots[2] = _encode_msg(
        ni=8,
        nj=5,
        short_name="v",
        level=850,
        type_of_level="isobaricInhPa",
        data_date=20240601,
        data_time=900,
        seed=77,
    )
    irreg_first_blob = b"".join(x.ljust(fixed_stride, b"\x00") for x in irreg_first_slots)

    server, _reqs, _lock, base = _start_mock_server(
        {
            "/fixed.grib2": fixed_blob,
            "/irreg_var.grib2": irreg_var_blob,
            "/irreg_magic.grib2": irreg_magic_blob,
            "/irreg_first.grib2": irreg_first_blob,
        }
    )
    try:
        # Regular archive parity: small full-probe and large inferred discovery
        for max_probe in (64, 10):
            sync_1 = gribx.probe_remote_index(
                f"{base}/fixed.grib2",
                stride_bytes="auto",
                max_probe_messages=max_probe,
                probe_bytes=256,
                max_concurrency=1,
            )
            sync_8 = gribx.probe_remote_index(
                f"{base}/fixed.grib2",
                stride_bytes="auto",
                max_probe_messages=max_probe,
                probe_bytes=256,
                max_concurrency=8,
            )
            async_8 = asyncio.run(
                gribx.probe_remote_index_async(
                    f"{base}/fixed.grib2",
                    stride_bytes="auto",
                    max_probe_messages=max_probe,
                    probe_bytes=256,
                    max_concurrency=8,
                )
            )
            assert sync_8 == sync_1 == async_8

        # Irregular archive ValueError message parity across sync(1), sync(8), and async(8)
        error_cases: list[tuple[str, int | str, int]] = [
            ("/irreg_var.grib2", "auto", 10),
            ("/irreg_magic.grib2", fixed_stride, 10),
            ("/irreg_first.grib2", fixed_stride, 10),
        ]
        for path, stride_arg, max_probe in error_cases:
            url = f"{base}{path}"
            with pytest.raises(ValueError) as exc_sync_1:
                gribx.probe_remote_index(
                    url, stride_bytes=stride_arg, max_probe_messages=max_probe, max_concurrency=1
                )
            with pytest.raises(ValueError) as exc_sync_8:
                gribx.probe_remote_index(
                    url, stride_bytes=stride_arg, max_probe_messages=max_probe, max_concurrency=8
                )
            with pytest.raises(ValueError) as exc_async_8:
                asyncio.run(
                    gribx.probe_remote_index_async(
                        url, stride_bytes=stride_arg, max_probe_messages=max_probe, max_concurrency=8
                    )
                )
            assert str(exc_sync_8.value) == str(exc_sync_1.value) == str(exc_async_8.value)
    finally:
        server.shutdown()
        server.server_close()


def _start_redirect_test_server(
    routes: dict[str, tuple[int, dict[str, str], bytes]],
) -> tuple[_QuietHTTPServer, list[dict[str, Any]], threading.Lock, str]:
    lock = threading.Lock()
    recorded: list[dict[str, Any]] = []

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            with lock:
                recorded.append({"method": "GET", "path": self.path, "headers": hdrs})
            entry = routes.get(self.path)
            if entry is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status, resp_hdrs, body = entry
            self.send_response(status)
            for hk, hv in resp_hdrs.items():
                self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

    server = _QuietHTTPServer(("127.0.0.1", 0), _RedirectHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, recorded, lock, f"http://127.0.0.1:{server.server_address[1]}"


def test_build_opener_blocks_non_http_handlers_and_schemes(tmp_path: Path) -> None:
    secret_file = tmp_path / "secret.txt"
    secret_file.write_bytes(b"LOCAL_SECRET")
    file_uri = secret_file.as_uri()

    for allow_env_proxy in (False, True):
        opener = gribx_remote._build_opener(allow_env_proxy)
        assert not any(
            isinstance(
                handler,
                (
                    urllib.request.FileHandler,
                    urllib.request.FTPHandler,
                    urllib.request.DataHandler,
                ),
            )
            for handler in opener.handlers
        )
        for disallowed_url in (
            file_uri,
            "ftp://example.invalid/data.grib2",
            "data:text/plain,secret",
        ):
            with pytest.raises(urllib.error.URLError):
                opener.open(disallowed_url, timeout=2.0)


def test_redirect_rejects_disallowed_schemes_across_clients(tmp_path: Path) -> None:
    secret_file = tmp_path / "local_secret.txt"
    secret_file.write_bytes(b"LOCAL_SECRET_BYTES")
    file_uri = secret_file.as_uri()

    server, _reqs, _lock, base = _start_redirect_test_server(
        {
            "/to-file": (302, {"Location": file_uri}, b""),
            "/to-ftp": (307, {"Location": "ftp://example.invalid/a.grib2"}, b""),
            "/to-data": (303, {"Location": "data:text/plain,leaked"}, b""),
        }
    )
    try:
        for allow_env_proxy in (False, True):
            client = gribx_remote._HttpKeepAliveClient(timeout=5.0, allow_env_proxy=allow_env_proxy)
            try:
                for path in ("/to-file", "/to-ftp", "/to-data"):
                    with pytest.raises(urllib.error.HTTPError):
                        client.fetch_with_meta(f"{base}{path}", None, max_retries=0)
                with pytest.raises(urllib.error.URLError):
                    client.fetch_with_meta(file_uri, None, max_retries=0)
            finally:
                client.close()

        for path in ("/to-file", "/to-ftp", "/to-data"):
            with pytest.raises(urllib.error.HTTPError):
                gribx_remote._fetch_http_sync_with_meta(
                    f"{base}{path}",
                    None,
                    connect_timeout=5.0,
                    read_timeout=5.0,
                    allow_env_proxy=False,
                    max_retries=0,
                )

        with gribx.HttpRangeSource(f"{base}/to-file") as src:
            with pytest.raises(urllib.error.HTTPError):
                src.read_range(0, 4)
    finally:
        server.shutdown()
        server.server_close()


def test_redirect_cross_origin_strips_auth_and_suppresses_provider() -> None:
    sensitive_lower = {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-amz-security-token",
        "x-amz-date",
        "x-amz-content-sha256",
    }

    routes_a: dict[str, tuple[int, dict[str, str], bytes]] = {}
    routes_b: dict[str, tuple[int, dict[str, str], bytes]] = {}
    server_a, reqs_a, lock_a, base_a = _start_redirect_test_server(routes_a)
    server_b, reqs_b, lock_b, base_b = _start_redirect_test_server(routes_b)
    try:
        routes_a.update(
            {
                "/redirect-cross": (302, {"Location": f"{base_b}/target"}, b""),
                "/bounce-start": (302, {"Location": f"{base_b}/bounce-mid"}, b""),
                "/bounce-end": (200, {}, b"BOUNCE_OK"),
                "/same-origin-src": (302, {"Location": f"{base_a}/same-origin-dst"}, b""),
                "/same-origin-dst": (200, {}, b"SAME_OK"),
            }
        )
        routes_b.update(
            {
                "/target": (200, {}, b"CROSS_OK"),
                "/bounce-mid": (302, {"Location": f"{base_a}/bounce-end"}, b""),
            }
        )

        provider_calls: list[str] = []

        def _header_provider(_method: str, target_url: str, _base_headers: dict[str, str]) -> dict[str, str]:
            provider_calls.append(target_url)
            return {
                "Authorization": "Bearer top-secret-token",
                "Proxy-Authorization": "Basic cHJveHk6c2VjcmV0",
                "Cookie": "session=secret-cookie",
                "X-Amz-Security-Token": "sts-token-123",
                "X-Amz-Date": "20250101T000000Z",
                "X-Amz-Content-Sha256": "UNSIGNED-PAYLOAD",
            }

        for allow_env_proxy in (False, True):
            client = gribx_remote._HttpKeepAliveClient(
                timeout=5.0,
                allow_env_proxy=allow_env_proxy,
                header_provider=_header_provider,
            )
            try:
                # 1. Cross-origin redirect strips sensitive headers and suppresses provider.
                provider_calls.clear()
                with lock_a:
                    reqs_a.clear()
                with lock_b:
                    reqs_b.clear()
                body, status, _ = client.fetch_with_meta(f"{base_a}/redirect-cross", None, max_retries=0)
                assert status == 200 and body == b"CROSS_OK"
                assert provider_calls == [f"{base_a}/redirect-cross"]
                with lock_a:
                    assert sensitive_lower <= set(reqs_a[0]["headers"])
                with lock_b:
                    assert len(reqs_b) == 1
                    assert not (sensitive_lower & set(reqs_b[0]["headers"]))

                # 2. Multi-hop bounce back to original origin keeps auth permanently suppressed.
                provider_calls.clear()
                with lock_a:
                    reqs_a.clear()
                with lock_b:
                    reqs_b.clear()
                body_b, status_b, _ = client.fetch_with_meta(f"{base_a}/bounce-start", None, max_retries=0)
                assert status_b == 200 and body_b == b"BOUNCE_OK"
                assert provider_calls == [f"{base_a}/bounce-start"]
                with lock_b:
                    assert len(reqs_b) == 1
                    assert not (sensitive_lower & set(reqs_b[0]["headers"]))
                with lock_a:
                    end_reqs = [r for r in reqs_a if r["path"] == "/bounce-end"]
                    assert len(end_reqs) == 1
                    assert not (sensitive_lower & set(end_reqs[0]["headers"]))

                # 3. Same-origin redirect preserves header_provider and auth headers.
                provider_calls.clear()
                with lock_a:
                    reqs_a.clear()
                body_s, status_s, _ = client.fetch_with_meta(f"{base_a}/same-origin-src", None, max_retries=0)
                assert status_s == 200 and body_s == b"SAME_OK"
                assert provider_calls == [
                    f"{base_a}/same-origin-src",
                    f"{base_a}/same-origin-dst",
                ]
                with lock_a:
                    dst_reqs = [r for r in reqs_a if r["path"] == "/same-origin-dst"]
                    assert len(dst_reqs) == 1
                    assert sensitive_lower <= set(dst_reqs[0]["headers"])
            finally:
                client.close()

        # 4. Pooled HttpRangeSource suppresses auth on redirected request without corrupting pool.
        provider_calls.clear()
        with lock_a:
            reqs_a.clear()
        with lock_b:
            reqs_b.clear()
        with gribx.HttpRangeSource(
            f"{base_a}/redirect-cross",
            header_provider=_header_provider,
            max_concurrency=1,
        ) as src:
            assert src.read_range(0, 8) == b"CROSS_OK"
        with lock_b:
            assert len(reqs_b) == 1
            assert not (sensitive_lower & set(reqs_b[0]["headers"]))
    finally:
        server_a.shutdown()
        server_a.server_close()
        server_b.shutdown()
        server_b.server_close()


def test_redirect_https_to_http_downgrade_and_s3_regional_preserves_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sensitive_lower = {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-amz-security-token",
        "x-amz-date",
        "x-amz-content-sha256",
    }

    class _FakeResp(io.BytesIO):
        def __init__(self, status: int, reason: str, headers_dict: dict[str, str], body: bytes) -> None:
            super().__init__(body)
            self.status = status
            self.code = status
            self.reason = reason
            self.headers = http.client.HTTPMessage()
            for k, v in headers_dict.items():
                self.headers[k] = v
            self._headers_list = list(headers_dict.items())
            self.will_close = False
            self.msg = reason
            self.version = 11

        def getheaders(self) -> list[tuple[str, str]]:
            return list(self._headers_list)

        def info(self) -> http.client.HTTPMessage:
            return self.headers

        def getcode(self) -> int:
            return self.status

        def geturl(self) -> str:
            return str(getattr(self, "url", ""))

        def isclosed(self) -> bool:
            return self.closed

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    recorded: list[tuple[str, str, str, dict[str, str]]] = []

    def _make_conn_cls(scheme: str) -> type:
        class _FakeConn:
            debuglevel = 0
            _http_vsn = 11

            def __init__(self, host: str, timeout: float = 10.0, **_kwargs: Any) -> None:
                self.host = host
                self.timeout = timeout
                self.sock = None
                self._last_path = "/"

            def set_debuglevel(self, _level: int) -> None:
                return

            def request(
                self,
                method: str,
                path: str,
                _body: Any = None,
                headers: dict[str, str] | None = None,
                **_kwargs: Any,
            ) -> None:
                self._last_path = path
                hdrs = {k.lower(): v for k, v in (headers or {}).items()}
                recorded.append((scheme, self.host, path, hdrs))

            def getresponse(self) -> _FakeResp:
                if scheme == "https" and self._last_path == "/downgrade":
                    return _FakeResp(302, "Found", {"Location": "http://auth.example/downgraded"}, b"")
                if scheme == "http" and self._last_path == "/downgraded":
                    return _FakeResp(200, "OK", {"Content-Length": "10"}, b"DOWNGRADED")
                if scheme == "https" and self._last_path == "/same-origin":
                    return _FakeResp(302, "Found", {"Location": "https://AUTH.EXAMPLE:443/same-target"}, b"")
                if scheme == "https" and self._last_path == "/same-target":
                    return _FakeResp(200, "OK", {"Content-Length": "7"}, b"SAME443")
                if scheme == "https" and self.host == "mybucket.s3.amazonaws.com":
                    return _FakeResp(301, "Moved Permanently", {"x-amz-bucket-region": "eu-central-1"}, b"")
                if scheme == "https" and self.host == "mybucket.s3.eu-central-1.amazonaws.com":
                    return _FakeResp(200, "OK", {"Content-Length": "5"}, b"S3_OK")
                return _FakeResp(404, "Not Found", {"Content-Length": "0"}, b"")

            def close(self) -> None:
                return

        return _FakeConn

    monkeypatch.setattr(http.client, "HTTPSConnection", _make_conn_cls("https"))
    monkeypatch.setattr(http.client, "HTTPConnection", _make_conn_cls("http"))

    provider_calls: list[str] = []

    def _header_provider(_method: str, target_url: str, _base_headers: dict[str, str]) -> dict[str, str]:
        provider_calls.append(target_url)
        return {
            "Authorization": "Bearer https-only-secret",
            "Proxy-Authorization": "Basic cHJveHk6c2VjcmV0",
            "Cookie": "sid=https-only",
            "X-Amz-Security-Token": "tok-https",
            "X-Amz-Date": "20250101T000000Z",
            "X-Amz-Content-Sha256": "UNSIGNED-PAYLOAD",
        }

    for allow_env_proxy in (False, True):
        client = gribx_remote._HttpKeepAliveClient(
            timeout=5.0,
            allow_env_proxy=allow_env_proxy,
            header_provider=_header_provider,
        )
        try:
            # 1. https -> http scheme downgrade strips all sensitive headers and suppresses provider.
            recorded.clear()
            provider_calls.clear()
            body, status, _ = client.fetch_with_meta("https://auth.example/downgrade", None, max_retries=0)
            assert status == 200 and body == b"DOWNGRADED"
            assert provider_calls == ["https://auth.example/downgrade"]
            assert len(recorded) == 2
            assert recorded[0][0] == "https" and sensitive_lower <= set(recorded[0][3])
            assert recorded[1][0] == "http" and recorded[1][2] == "/downgraded"
            assert not (sensitive_lower & set(recorded[1][3]))

            # 2. Same-origin https -> https (uppercase host + explicit :443) preserves auth.
            recorded.clear()
            provider_calls.clear()
            body_same, status_same, _ = client.fetch_with_meta(
                "https://auth.example/same-origin", None, max_retries=0
            )
            assert status_same == 200 and body_same == b"SAME443"
            assert provider_calls == [
                "https://auth.example/same-origin",
                "https://AUTH.EXAMPLE:443/same-target",
            ]
            assert len(recorded) == 2
            assert sensitive_lower <= set(recorded[1][3])
        finally:
            client.close()

        # 3. Legitimate S3 https regional 301 rewrite preserves SigV4 provider and re-signs region.
        recorded.clear()
        s3_client = gribx_remote._HttpKeepAliveClient(
            timeout=5.0,
            allow_env_proxy=allow_env_proxy,
            header_provider=gribx_remote._make_sigv4_header_provider(
                {
                    "access_key_id": "AKIA_TEST",
                    "secret_access_key": "SECRET_TEST",
                    "session_token": "TOK_TEST",
                }
            ),
        )
        try:
            s3_body, s3_status, _ = s3_client.fetch_with_meta("s3://mybucket/obj.grib2", None, max_retries=0)
            assert s3_status == 200 and s3_body == b"S3_OK"
            assert len(recorded) == 2
            assert recorded[0][1] == "mybucket.s3.amazonaws.com"
            assert recorded[1][1] == "mybucket.s3.eu-central-1.amazonaws.com"
            assert "/eu-central-1/s3/aws4_request" in recorded[1][3]["authorization"]
            assert recorded[1][3]["x-amz-security-token"] == "TOK_TEST"
        finally:
            s3_client.close()


def test_http_keepalive_userinfo_url_and_fixed_stride_probe_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    msg = _encode_msg(step=0)

    class _UserinfoHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "https://cross.invalid/target")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(msg)))
            self.send_header("Host-Seen", self.headers.get("Host", ""))
            self.end_headers()
            self.wfile.write(msg)

        def log_message(self, format: str, *args: Any) -> None:
            _ = (format, args)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _UserinfoHandler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        port = srv.server_address[1]
        client = gribx_remote._HttpKeepAliveClient(timeout=5.0, allow_env_proxy=False)
        try:
            body, status, hdrs = client.fetch_with_meta(
                f"http://alice:secret@127.0.0.1:{port}/a.grib2",
                None,
                max_retries=0,
            )
            assert status == 200
            assert body == msg
            assert hdrs.get("host-seen") == f"127.0.0.1:{port}"
        finally:
            client.close()
    finally:
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=5.0)

    # Userinfo redirect strips sensitive headers cross-origin without InvalidURL
    recorded_hosts: list[tuple[str, dict[str, str]]] = []

    class _RedirectConn:
        def __init__(self, host: str, timeout: float = 5.0) -> None:
            assert "@" not in host
            self.host = host
            self.timeout = timeout
            self._path = "/"

        def request(self, _m: str, path: str, headers: dict[str, str] | None = None) -> None:
            self._path = path
            recorded_hosts.append((self.host, {k.lower(): v for k, v in (headers or {}).items()}))

        def getresponse(self) -> Any:
            class _R:
                def __init__(self, st: int, hdrs: dict[str, str], b: bytes) -> None:
                    self.status = st
                    self.reason = "OK"
                    self.headers = hdrs
                    self._b = b
                    self.will_close = True

                def getheaders(self) -> list[tuple[str, str]]:
                    return list(self.headers.items())

                def read(self) -> bytes:
                    return self._b

            if self.host == "origin.example":
                return _R(302, {"Location": "https://other.example/next"}, b"")
            return _R(200, {"Content-Length": "2"}, b"OK")

        def close(self) -> None:
            return

    monkeypatch.setattr(http.client, "HTTPSConnection", _RedirectConn)
    auth_client = gribx_remote._HttpKeepAliveClient(
        timeout=5.0,
        allow_env_proxy=False,
        header_provider=lambda _m, _u, _h: {"Authorization": "Bearer secret"},
    )
    try:
        out_b, out_s, _ = auth_client.fetch_with_meta(
            "https://bob:pw@origin.example/start", None, max_retries=0
        )
        assert out_s == 200 and out_b == b"OK"
        assert recorded_hosts[0][0] == "origin.example"
        assert "authorization" in recorded_hosts[0][1]
        assert recorded_hosts[1][0] == "other.example"
        assert "authorization" not in recorded_hosts[1][1]
    finally:
        auth_client.close()

    # Fixed-stride n_slots <= max_probe_messages raises ValueError (sync & async) on EOF or oversized msg
    stride = len(msg) + 64
    padded0 = msg + (b"\x00" * 64)
    trunc_total_len = 2 * stride

    def _sync_trunc_fetch(rng: tuple[int, int]) -> bytes:
        s, e = rng
        if s == stride and e == stride + 3:
            return b"GRIB"
        if s >= stride:
            return b""
        return padded0[s : e + 1]

    async def _async_trunc_fetch(rng: tuple[int, int]) -> bytes:
        return _sync_trunc_fetch(rng)

    with pytest.raises(ValueError, match="unexpected EOF probing slot 1"):
        gribx_remote._probe_remote_index_sync_impl(
            "https://example.invalid/trunc.grib2",
            stride_bytes=stride,
            probe_bytes=max(256, len(msg)),
            max_probe_messages=8,
            fetch_obj_range=_sync_trunc_fetch,
            get_total_bytes=lambda: trunc_total_len,
            prefer_local=False,
            defs_list=None,
        )

    with pytest.raises(ValueError, match="unexpected EOF probing slot 1"):
        asyncio.run(
            gribx_remote._probe_remote_index_async_impl(
                "https://example.invalid/trunc.grib2",
                stride_bytes=stride,
                probe_bytes=max(256, len(msg)),
                max_probe_messages=8,
                fetch_obj_range=_async_trunc_fetch,
                get_total_bytes=lambda: trunc_total_len,
                prefer_local=False,
                defs_list=None,
            )
        )

    # Slot 1 longer than stride_bytes raises ValueError in both sync and async (when n_slots <= max_probe_messages)
    big_msg = _encode_msg(ni=32, nj=32, step=6)
    assert len(big_msg) > stride
    oversized_blob = padded0 + big_msg
    # Make slot 1 start at offset=stride inside a mock file whose total length is 2 * stride
    # (simulating remote header/size where slot 1's GRIB TotalLength exceeds fixed_stride)
    fake_slot1_hdr = bytearray(big_msg)
    total_len = 2 * stride

    def _sync_oversized_fetch(rng: tuple[int, int]) -> bytes:
        s, e = rng
        if s >= stride:
            rel_s = s - stride
            rel_e = e - stride
            return bytes(fake_slot1_hdr[rel_s : rel_e + 1])
        return oversized_blob[s : e + 1]

    async def _async_oversized_fetch(rng: tuple[int, int]) -> bytes:
        return _sync_oversized_fetch(rng)

    with pytest.raises(ValueError, match="exceeds stride_bytes"):
        gribx_remote._probe_remote_index_sync_impl(
            "https://example.invalid/oversized.grib2",
            stride_bytes=stride,
            probe_bytes=max(256, len(big_msg)),
            max_probe_messages=8,
            fetch_obj_range=_sync_oversized_fetch,
            get_total_bytes=lambda: total_len,
            prefer_local=False,
            defs_list=None,
        )

    with pytest.raises(ValueError, match="exceeds stride_bytes"):
        asyncio.run(
            gribx_remote._probe_remote_index_async_impl(
                "https://example.invalid/oversized.grib2",
                stride_bytes=stride,
                probe_bytes=max(256, len(big_msg)),
                max_probe_messages=8,
                fetch_obj_range=_async_oversized_fetch,
                get_total_bytes=lambda: total_len,
                prefer_local=False,
                defs_list=None,
            )
        )
