"""Tests for lazy range-backed data store and URL/fsspec dispatch in open_dataset."""

from __future__ import annotations

import builtins
import io
import json
import pickle
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import hypercube, remote as gribx_remote

sys.dont_write_bytecode = True


def _make_grib2_message(
    short_name: str,
    base_val: float,
    *,
    step: int = 0,
    level: int = 0,
    ni: int = 40,
    nj: int = 40,
) -> bytes:
    vals = np.arange(ni * nj, dtype=np.float64) * 0.25 + base_val
    meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 50.0,
        "latitudeOfLastGridPointInDegrees": 11.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 39.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "shortName": short_name,
        "typeOfLevel": "surface" if level == 0 else "isobaricInhPa",
        "level": level,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
    }
    return gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)


def _build_multi_step_grib2() -> tuple[bytes, list[tuple[int, int, str, int]], str, str]:
    """Return (blob, [(offset, length, shortName, step), ...], ndjson_index, wgrib2_idx)."""
    specs = [
        ("t", 270.0, 0),
        ("t", 275.0, 6),
        ("t", 280.0, 12),
        ("t", 285.0, 18),
    ]
    buf = bytearray()
    spans: list[tuple[int, int, str, int]] = []
    ndjson_lines: list[str] = []
    idx_lines: list[str] = []
    for idx_i, (sname, base_val, step) in enumerate(specs, start=1):
        msg = _make_grib2_message(sname, base_val, step=step, level=500)
        off = len(buf)
        buf.extend(msg)
        ln = len(msg)
        spans.append((off, ln, sname, step))
        ndjson_lines.append(
            json.dumps(
                {
                    "param": sname,
                    "levtype": "pl",
                    "levelist": "500",
                    "date": "20240601",
                    "time": "0000",
                    "step": str(step),
                    "_offset": off,
                    "_length": ln,
                }
            )
        )
        step_label = "anl" if step == 0 else f"{step} hour fcst"
        idx_lines.append(f"{idx_i}:{off}:d=2024060100:TMP:500 mb:{step_label}:")
    return bytes(buf), spans, "\n".join(ndjson_lines) + "\n", "\n".join(idx_lines) + "\n"


class _QuietRangeServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _start_range_server(blobs: dict[str, bytes]):
    lock = threading.Lock()
    requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_HEAD(self) -> None:
            with lock:
                requests.append({"method": "HEAD", "path": self.path, "range": None, "bytes": 0})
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
            data = blobs.get(self.path)
            if data is None:
                with lock:
                    requests.append({"method": "GET", "path": self.path, "range": None, "bytes": 0})
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng[6:].split(",", 1)[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = min(int(e_str) if e_str else len(data) - 1, len(data) - 1)
                chunk = data[start : end + 1]
                with lock:
                    requests.append(
                        {"method": "GET", "path": self.path, "range": (start, end), "bytes": len(chunk)}
                    )
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
                return
            with lock:
                requests.append({"method": "GET", "path": self.path, "range": None, "bytes": len(data)})
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)

    server = _QuietRangeServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, requests, lock, f"http://127.0.0.1:{server.server_address[1]}"


class _TrackingSeekableFile:
    """Seekable file-like object mimicking an open fsspec file that forbids full-file read()."""

    def __init__(self, data: bytes, *, path: str = "bucket/data.grib2") -> None:
        self._data = data
        self._pos = 0
        self.size = len(data)
        self.path = path
        self.closed = False
        self.read_calls: list[tuple[int, int]] = []

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = len(self._data) + offset
        return self._pos

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            raise AssertionError("full-file .read() must not be called on seekable fsspec streams")
        start = self._pos
        end = min(len(self._data), start + size)
        self._pos = end
        chunk = self._data[start:end]
        self.read_calls.append((start, len(chunk)))
        return chunk

    def close(self) -> None:
        self.closed = True


class _MockFsspecFS:
    """In-memory fsspec-like filesystem tracking range reads, storage_options, and close()."""

    def __init__(self, files: dict[str, bytes], storage_options: dict[str, Any]) -> None:
        self.files = files
        self.storage_options = dict(storage_options)
        self.cat_file_calls: list[tuple[str, int | None, int | None]] = []
        self.cat_ranges_calls: list[tuple[list[str], list[int], list[int]]] = []
        self.closed = False

    def size(self, path: str) -> int:
        if path not in self.files:
            raise FileNotFoundError(path)
        return len(self.files[path])

    def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        self.cat_file_calls.append((path, start, end))
        data = self.files[path]
        return data[start:end]

    def cat_ranges(self, paths: list[str], starts: list[int], ends: list[int]) -> list[bytes]:
        self.cat_ranges_calls.append((list(paths), list(starts), list(ends)))
        out: list[bytes] = []
        for p, s, e in zip(paths, starts, ends):
            if p not in self.files:
                raise FileNotFoundError(p)
            out.append(self.files[p][s:e])
        return out

    def close(self) -> None:
        self.closed = True


def _install_mock_fsspec(
    monkeypatch: pytest.MonkeyPatch,
    files_by_path: dict[str, bytes],
) -> tuple[list[tuple[str, dict[str, Any]]], list[_MockFsspecFS]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    created_fs: list[_MockFsspecFS] = []

    def _url_to_fs(url: str, **kwargs: Any) -> tuple[_MockFsspecFS, str]:
        calls.append((url, dict(kwargs)))
        _, _, rest = url.partition("://")
        fs = _MockFsspecFS(files_by_path, kwargs)
        created_fs.append(fs)
        return fs, rest

    core_mod = types.ModuleType("fsspec.core")
    core_mod.url_to_fs = _url_to_fs  # type: ignore[attr-defined]
    fsspec_mod = types.ModuleType("fsspec")
    fsspec_mod.core = core_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fsspec", fsspec_mod)
    monkeypatch.setitem(sys.modules, "fsspec.core", core_mod)
    return calls, created_fs


def test_source_classification_and_guess_can_open_remote_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_open(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"local open() must not be called for remote URLs: {args!r}")

    monkeypatch.setattr(builtins, "open", _forbid_open)

    ep = gribx.GribxBackendEntrypoint()
    assert ep.guess_can_open("https://example.com/forecast.grib2") is True
    assert ep.guess_can_open("https://example.com/forecast.grib1") is True
    assert ep.guess_can_open("https://example.com/forecast.grb1") is True
    assert ep.guess_can_open("http://example.com/forecast.grb?token=123") is True
    assert ep.guess_can_open("s3://bucket/path/data.grib") is True
    assert ep.guess_can_open("gs://bucket/path/data.grb2") is True
    assert ep.guess_can_open("abfs://container/path/data.grib2") is True
    assert ep.guess_can_open("simplecache::s3://bucket/data.grib2") is True
    assert ep.guess_can_open("https://example.com/forecast.grib2.gz") is True
    assert ep.guess_can_open("s3://bucket/path/data.grib2.zst") is True
    assert ep.guess_can_open("gs://bucket/path/data.grib1.gz") is True
    assert ep.guess_can_open("simplecache::s3://bucket/data.grb1.zst?sig=abc") is True
    assert ep.guess_can_open("https://example.com/data.nc") is False
    assert ep.guess_can_open("https://example.com/data.nc.gz") is False
    assert ep.guess_can_open("https://example.com/archive.zip") is False
    assert ep.guess_can_open("https://example.com/archive.tar.gz") is False
    assert ep.guess_can_open("s3://bucket/data.zst") is False
    assert ep.guess_can_open("s3://bucket/no_extension") is False

    assert hypercube.classify_grib_source("s3://bucket/a.grib2") == "remote_url"
    assert hypercube.classify_grib_source("https://host/a.grib2") == "remote_url"
    assert hypercube.classify_grib_source("C:\\data\\a.grib2") == "local"
    assert hypercube.classify_grib_source("/tmp/a.grib2") == "local"
    assert hypercube.classify_grib_source(b"GRIB") == "memory"
    assert hypercube.classify_grib_source(io.BytesIO(b"GRIB")) == "memory"
    assert hypercube.classify_grib_source(_TrackingSeekableFile(b"GRIB")) == "seekable_stream"


def test_http_open_dataset_lazy_sidecar_and_slice_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, spans, ndjson_text, _ = _build_multi_step_grib2()
    local_path = tmp_path / "forecast.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    def _forbid_local_open(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("GribIndex.open must not be called for remote URLs")

    monkeypatch.setattr(hypercube.GribIndex, "open", staticmethod(_forbid_local_open))
    # Also verify HTTP works even when fsspec is not installed.
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, reqs, lock, base_url = _start_range_server(
        {
            "/forecast.grib2": blob,
            "/forecast.grib2.index": ndjson_text.encode("utf-8"),
        }
    )
    try:
        url = f"{base_url}/forecast.grib2"
        ds = xr.open_dataset(url, engine="gribx")
        try:
            # Inspect dims, coords, and attrs without downloading message payloads.
            assert ds.sizes == expected.sizes
            assert list(ds.data_vars) == list(expected.data_vars)
            np.testing.assert_allclose(ds["latitude"].to_numpy(), expected["latitude"].to_numpy())
            np.testing.assert_allclose(ds["longitude"].to_numpy(), expected["longitude"].to_numpy())
            assert ds["t"].attrs["GRIB_shortName"] == "t"

            with lock:
                grib_bytes_at_open = sum(r["bytes"] for r in reqs if r["path"] == "/forecast.grib2")
                full_gets = [r for r in reqs if r["path"] == "/forecast.grib2" and r["range"] is None]
            assert full_gets == []
            assert grib_bytes_at_open < len(blob) * 0.25

            # Slice a single step -> should download only that one message's byte range.
            with lock:
                reqs_before_slice = len(reqs)
            step2 = ds["t"].isel(step=2).to_numpy()
            np.testing.assert_allclose(step2, expected["t"].isel(step=2).to_numpy())
            with lock:
                slice_reqs = [r for r in reqs[reqs_before_slice:] if r["path"] == "/forecast.grib2"]
            assert len(slice_reqs) == 1
            assert slice_reqs[0]["bytes"] == spans[2][1]

            # Slice two adjacent steps -> coalesced into a single HTTP Range request.
            with lock:
                reqs_before_adj = len(reqs)
            adj = ds["t"].isel(step=slice(0, 2)).to_numpy()
            np.testing.assert_allclose(adj, expected["t"].isel(step=slice(0, 2)).to_numpy())
            with lock:
                adj_reqs = [r for r in reqs[reqs_before_adj:] if r["path"] == "/forecast.grib2"]
            assert len(adj_reqs) == 1
            assert adj_reqs[0]["bytes"] == spans[0][1] + spans[1][1]
        finally:
            ds.close()
    finally:
        server.shutdown()
        server.server_close()


def test_http_open_dataset_header_probe_and_explicit_index_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, spans, _, idx_text = _build_multi_step_grib2()
    local_path = tmp_path / "probe.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, reqs, lock, base_url = _start_range_server(
        {
            "/data.grib2": blob,
            "/custom/sidecar.idx": idx_text.encode("utf-8"),
        }
    )
    try:
        # 1. Header probe mode (no sidecar at default path).
        with gribx.open_dataset(f"{base_url}/data.grib2", header_probe=True) as ds:
            assert ds.sizes == expected.sizes
            with lock:
                open_bytes = sum(r["bytes"] for r in reqs if r["path"] == "/data.grib2")
            assert open_bytes < len(blob) * 0.25
            got = ds["t"].isel(step=1).to_numpy()
            np.testing.assert_allclose(got, expected["t"].isel(step=1).to_numpy())

        # 2. Explicit index_url with wgrib2 .idx format (no lengths in file).
        with lock:
            reqs.clear()
        with gribx.open_dataset(
            f"{base_url}/data.grib2",
            index_url=f"{base_url}/custom/sidecar.idx",
        ) as ds:
            assert ds.sizes == expected.sizes
            got = ds["t"].isel(step=3).to_numpy()
            np.testing.assert_allclose(got, expected["t"].isel(step=3).to_numpy())
            with lock:
                assert any(r["path"] == "/custom/sidecar.idx" for r in reqs)
                assert any(r["bytes"] == spans[3][1] for r in reqs if r["path"] == "/data.grib2")
    finally:
        server.shutdown()
        server.server_close()


def test_cloud_url_missing_fsspec_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fsspec", None)
    with pytest.raises(ImportError, match="pip install fsspec"):
        xr.open_dataset("s3://bucket/forecast.grib2", engine="gribx")
    with pytest.raises(ImportError, match="pip install fsspec"):
        gribx.open_dataset("gs://bucket/forecast.grib2")


def test_mocked_s3_url_storage_options_lazy_reads_and_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, spans, ndjson_text, _ = _build_multi_step_grib2()
    local_path = tmp_path / "s3_ref.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    fs_calls, created_fs = _install_mock_fsspec(
        monkeypatch,
        {
            "my-bucket/forecast.grib2": blob,
            "my-bucket/forecast.grib2.index": ndjson_text.encode("utf-8"),
        },
    )

    storage_opts = {"anon": True, "client_kwargs": {"endpoint_url": "https://s3.example.test"}}
    ds = xr.open_dataset(
        "s3://my-bucket/forecast.grib2",
        engine="gribx",
        backend_kwargs={"storage_options": storage_opts},
    )
    assert len(fs_calls) == 1
    assert fs_calls[0] == ("s3://my-bucket/forecast.grib2", storage_opts)
    fs = created_fs[0]

    # Open must only read sidecar + small header prefixes.
    open_data_bytes = sum(
        (e - s)
        for p, s, e in fs.cat_file_calls
        if p == "my-bucket/forecast.grib2" and s is not None and e is not None
    ) + sum(
        (e - s)
        for paths, starts, ends in fs.cat_ranges_calls
        for p, s, e in zip(paths, starts, ends)
        if p == "my-bucket/forecast.grib2"
    )
    assert open_data_bytes < len(blob) * 0.25

    # Slice one step and check exact match and minimal byte read.
    calls_before = len(fs.cat_file_calls)
    val = ds["t"].isel(step=1).to_numpy()
    np.testing.assert_allclose(val, expected["t"].isel(step=1).to_numpy())
    new_calls = fs.cat_file_calls[calls_before:]
    assert new_calls == [("my-bucket/forecast.grib2", spans[1][0], spans[1][0] + spans[1][1])]

    # Pickle round-trip of the lazy BackendArray preserves URL and storage_options without downloading.
    backend_arr = ds["t"].variable._data.array
    raw_pickle = pickle.dumps(backend_arr)
    assert len(raw_pickle) < len(blob) // 2
    restored = pickle.loads(raw_pickle)
    restored_slice = restored[xr.core.indexing.BasicIndexer((2, slice(None), slice(None)))]
    np.testing.assert_allclose(restored_slice, expected["t"].isel(step=2).to_numpy())
    assert len(fs_calls) == 2
    assert fs_calls[1] == ("s3://my-bucket/forecast.grib2", storage_opts)

    # Resource cleanup on ds.close().
    assert not fs.closed
    ds.close()
    assert fs.closed

    # Top-level storage_options forwarding on gribx.open_dataset without requiring dask.
    with gribx.open_dataset(
        "s3://my-bucket/forecast.grib2",
        storage_options=storage_opts,
    ) as top_ds:
        np.testing.assert_allclose(
            top_ds["t"].isel(step=0).to_numpy(),
            expected["t"].isel(step=0).to_numpy(),
        )


def test_mocked_s3_url_dask_chunks_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("dask")
    blob, _, ndjson_text, _ = _build_multi_step_grib2()
    local_path = tmp_path / "s3_dask_ref.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    _install_mock_fsspec(
        monkeypatch,
        {
            "my-bucket/forecast.grib2": blob,
            "my-bucket/forecast.grib2.index": ndjson_text.encode("utf-8"),
        },
    )
    storage_opts = {"anon": True}
    with gribx.open_dataset(
        "s3://my-bucket/forecast.grib2",
        storage_options=storage_opts,
        chunks="auto",
    ) as dask_ds:
        assert dask_ds["t"].chunks is not None
        computed = dask_ds["t"].isel(step=0).compute().to_numpy()
        np.testing.assert_allclose(computed, expected["t"].isel(step=0).to_numpy())


def test_seekable_fsspec_file_no_full_read_and_lazy_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, spans, _, _ = _build_multi_step_grib2()
    local_path = tmp_path / "seekable_ref.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )

    fh = _TrackingSeekableFile(blob)
    with xr.open_dataset(fh, engine="gribx") as ds:
        assert ds.sizes == expected.sizes
        bytes_at_open = sum(n for _, n in fh.read_calls)
        assert bytes_at_open < len(blob) * 0.25

        calls_before = len(fh.read_calls)
        got = ds["t"].isel(step=3).to_numpy()
        np.testing.assert_allclose(got, expected["t"].isel(step=3).to_numpy())
        slice_reads = fh.read_calls[calls_before:]
        assert slice_reads == [(spans[3][0], spans[3][1])]


def test_http_close_releases_underlying_range_source(monkeypatch: pytest.MonkeyPatch) -> None:
    blob, _, ndjson_text, _ = _build_multi_step_grib2()
    closed_flags: list[bool] = []
    orig_close = gribx_remote.HttpRangeSource.close

    def _tracked_close(self: gribx_remote.HttpRangeSource) -> None:
        closed_flags.append(True)
        orig_close(self)

    monkeypatch.setattr(gribx_remote.HttpRangeSource, "close", _tracked_close)
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, _, _, base_url = _start_range_server(
        {
            "/cleanup.grib2": blob,
            "/cleanup.grib2.index": ndjson_text.encode("utf-8"),
        }
    )
    try:
        ds = xr.open_dataset(f"{base_url}/cleanup.grib2", engine="gribx")
        assert closed_flags == []
        ds.close()
        assert closed_flags == [True]
        # Second close is idempotent.
        ds.close()
        assert closed_flags == [True]
    finally:
        server.shutdown()
        server.server_close()


def test_remote_grib1_and_multi_variable_lazy_slice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ni, nj = 40, 40
    vals_a = np.arange(ni * nj, dtype=np.float64) * 0.1 + 260.0
    vals_b = np.arange(ni * nj, dtype=np.float64) * 0.1 + 290.0
    base_meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 50.0,
        "latitudeOfLastGridPointInDegrees": 11.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 39.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "dataDate": 20240601,
        "dataTime": 0,
        "stepRange": 0,
    }
    msg_850 = gribx.encode_grib1_message(vals_a, {**base_meta, "level": 850}, bits_per_value=16)
    msg_500 = gribx.encode_grib1_message(vals_b, {**base_meta, "level": 500}, bits_per_value=16)
    grib1_blob = msg_850 + msg_500
    local_grib1 = tmp_path / "sample.grib"
    local_grib1.write_bytes(grib1_blob)
    expected = xr.open_dataset(local_grib1, engine="gribx").load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, reqs, lock, base_url = _start_range_server({"/sample.grib": grib1_blob})
    try:
        # Default header_probe=None auto-falls back to header probing when sidecar 404s.
        with xr.open_dataset(f"{base_url}/sample.grib", engine="gribx") as ds:
            assert ds.sizes == expected.sizes
            with lock:
                open_bytes = sum(r["bytes"] for r in reqs if r["path"] == "/sample.grib")
            assert open_bytes < len(grib1_blob) * 0.35

            with lock:
                reqs_before = len(reqs)
            got = ds["t"].sel(isobaricInhPa=500.0).to_numpy()
            np.testing.assert_allclose(got, expected["t"].sel(isobaricInhPa=500.0).to_numpy())
            with lock:
                slice_reqs = [r for r in reqs[reqs_before:] if r["path"] == "/sample.grib"]
            assert len(slice_reqs) == 1
            assert slice_reqs[0]["bytes"] == len(msg_500)

        # Explicit header_probe=False raises when no sidecar exists.
        with pytest.raises(Exception):
            xr.open_dataset(
                f"{base_url}/sample.grib",
                engine="gribx",
                backend_kwargs={"header_probe": False},
            )
    finally:
        server.shutdown()
        server.server_close()


def test_fsspec_open_file_wrapper_and_filter_by_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg_t = _make_grib2_message("t", 270.0, step=0, level=500)
    msg_z = _make_grib2_message("z", 54000.0, step=0, level=500)
    blob = msg_t + msg_z
    local_path = tmp_path / "multi_var.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    fs = _MockFsspecFS({"bucket/multi_var.grib2": blob}, {})

    class _MockOpenFile:
        def __init__(self, filesystem: _MockFsspecFS, path: str) -> None:
            self.fs = filesystem
            self.path = path

        def open(self) -> Any:
            raise AssertionError("OpenFile.open() should not be needed when fs supports cat_file")

    of = _MockOpenFile(fs, "bucket/multi_var.grib2")
    ep = gribx.GribxBackendEntrypoint()
    assert ep.guess_can_open(of) is True
    assert ep.guess_can_open(_MockOpenFile(fs, "bucket/multi_var.grib1")) is True
    assert ep.guess_can_open(_MockOpenFile(fs, "bucket/multi_var.grib2.gz")) is True
    assert ep.guess_can_open(_MockOpenFile(fs, "bucket/multi_var.grib2.zst")) is True
    assert ep.guess_can_open(_MockOpenFile(fs, "bucket/multi_var.nc.gz")) is False

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    with xr.open_dataset(of, engine="gribx") as ds:
        assert set(ds.data_vars) == {"t", "z"}
        calls_before = len(fs.cat_file_calls)
        z_vals = ds["z"].to_numpy()
        np.testing.assert_allclose(z_vals, expected["z"].to_numpy())
        new_calls = fs.cat_file_calls[calls_before:]
        assert new_calls == [("bucket/multi_var.grib2", len(msg_t), len(msg_t) + len(msg_z))]


def test_remote_header_probe_rejects_zero_len_and_oversized_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Crafted GRIB2 message claiming total_len=0 must fail fast instead of looping at offset=0.
    valid_msg = bytearray(_make_grib2_message("t", 270.0, step=0, level=500))
    valid_msg[8:16] = (0).to_bytes(8, "big")
    read_offsets: list[tuple[int, int]] = []

    class _ZeroLenRangeSource:
        def total_len(self) -> int:
            return len(valid_msg)

        def read_range(self, offset: int, length: int) -> bytes:
            read_offsets.append((offset, length))
            return bytes(valid_msg[offset : offset + length])

        def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
            return [self.read_range(o, n) for o, n in ranges]

    with pytest.raises(ValueError, match="invalid GRIB message length"):
        gribx_remote.open_remote_grib_index(_ZeroLenRangeSource())
    assert len(read_offsets) == 1

    # 2. Crafted GRIB2 header claiming huge Section 1 length (> max_probe_bytes) must fail before read_range.
    huge_sec1_hdr = bytearray(64)
    huge_sec1_hdr[0:4] = b"GRIB"
    huge_sec1_hdr[7] = 2
    huge_sec1_hdr[8:16] = (512 * 1024 * 1024).to_bytes(8, "big")
    huge_sec1_hdr[16:20] = (64 * 1024 * 1024).to_bytes(4, "big")
    huge_sec1_hdr[20] = 1
    huge_calls: list[tuple[int, int]] = []

    def _forbid_oversized_fetch(offset: int, length: int) -> bytes:
        huge_calls.append((offset, length))
        raise AssertionError(f"unexpected oversized range fetch: offset={offset}, length={length}")

    with pytest.raises(ValueError, match="exceeding max_probe_bytes"):
        gribx_remote._inspect_header_prefix_full(
            bytes(huge_sec1_hdr),
            0,
            fetch_extra=_forbid_oversized_fetch,
            max_probe_bytes=1024 * 1024,
        )
    assert huge_calls == []


def test_wgrib2_idx_short_name_filter_falls_back_to_header_inspection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg_t = _make_grib2_message("t", 270.0, step=0, level=500)
    msg_u = _make_grib2_message("u", 10.0, step=0, level=500)
    msg_t_850 = _make_grib2_message("t", 285.0, step=0, level=850)
    blob = msg_t + msg_u + msg_t_850
    off_u = len(msg_t)
    off_t850 = len(msg_t) + len(msg_u)
    wgrib2_idx = (
        f"1:0:d=2024060100:TMP:500 mb:anl:\n"
        f"2:{off_u}:d=2024060100:UGRD:500 mb:anl:\n"
        f"3:{off_t850}:d=2024060100:TMP:850 mb:anl:\n"
    ).encode()

    local_path = tmp_path / "wgrib2_filter.grib2"
    local_path.write_bytes(blob)
    expected = xr.open_dataset(
        local_path,
        engine="gribx",
        backend_kwargs={"filter_by_keys": {"shortName": "t", "level": 500}},
    ).load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, reqs, lock, base_url = _start_range_server(
        {
            "/gfs.grib2": blob,
            "/gfs.grib2.idx": wgrib2_idx,
        }
    )
    try:
        with gribx.open_dataset(
            f"{base_url}/gfs.grib2",
            filter_by_keys={"shortName": "t", "level": 500},
        ) as ds:
            assert set(ds.data_vars) == {"t"}
            np.testing.assert_allclose(ds["t"].to_numpy(), expected["t"].to_numpy())
            with lock:
                # Prefiltered on level=500 before header inspection, so level=850 payload was never read.
                data_gets = [r for r in reqs if r["path"] == "/gfs.grib2"]
                assert all(r["range"][1] < off_t850 for r in data_gets if r["range"] is not None)
    finally:
        server.shutdown()
        server.server_close()


def test_remote_bundled_multi_submessage_grib2_header_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg_t = _make_grib2_message("t", 270.0, step=0, level=500)
    msg_z = _make_grib2_message("z", 54000.0, step=0, level=500)
    bundled_blob = gribx.bundle_grib2_messages([msg_t, msg_z])
    # Verify test fixture is indeed a single GRIB2 envelope with 2 submessages.
    assert bundled_blob.count(b"GRIB") == 1

    local_path = tmp_path / "bundled.grib2"
    local_path.write_bytes(bundled_blob)
    expected = xr.open_dataset(local_path, engine="gribx").load()

    monkeypatch.setattr(
        hypercube.GribIndex,
        "open",
        staticmethod(lambda *a, **k: (_ for _ in ()).throw(AssertionError("local open called"))),
    )
    monkeypatch.setitem(sys.modules, "fsspec", None)

    server, _, _, base_url = _start_range_server({"/bundled.grib2": bundled_blob})
    try:
        with xr.open_dataset(f"{base_url}/bundled.grib2", engine="gribx") as ds:
            assert set(ds.data_vars) == {"t", "z"}
            np.testing.assert_allclose(ds["t"].to_numpy(), expected["t"].to_numpy())
            np.testing.assert_allclose(ds["z"].to_numpy(), expected["z"].to_numpy())
    finally:
        server.shutdown()
        server.server_close()


class _MemoryRangeSource:
    """In-memory ByteRangeSource for deterministic remote header-probe tests."""

    def __init__(self, data: bytes, url: str = "memory://grid.grib2") -> None:
        self._data = data
        self.url = url

    def total_len(self) -> int:
        return len(self._data)

    def read_range(self, offset: int, length: int) -> bytes:
        return self._data[offset : offset + length]

    def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
        return [self.read_range(off, ln) for off, ln in ranges]

    def close(self) -> None:
        pass


def _make_domain_grid_message(
    *,
    edition: int,
    lat0: float,
    lon0: float,
    short_name: str = "t",
    base_val: float = 280.0,
    step: int = 0,
    ni: int = 8,
    nj: int = 8,
) -> bytes:
    vals = np.full((nj, ni), base_val, dtype=np.float64)
    meta = {
        "shortName": short_name,
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat0,
        "latitudeOfLastGridPointInDegrees": lat0 - (nj - 1),
        "longitudeOfFirstGridPointInDegrees": lon0,
        "longitudeOfLastGridPointInDegrees": lon0 + (ni - 1),
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
        "stepRange": str(step),
    }
    if edition == 1:
        return gribx.encode_grib1_message(vals, meta, bits_per_value=16)
    return gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)


def _strip_grib1_sec2_bytes(raw: bytes) -> bytes:
    sec1_len = int.from_bytes(raw[8:11], "big")
    sec2_off = 8 + sec1_len
    sec2_len = int.from_bytes(raw[sec2_off : sec2_off + 3], "big")
    out = bytearray(raw[:sec2_off] + raw[sec2_off + sec2_len :])
    out[8 + 7] &= ~0x80
    out[4:7] = len(out).to_bytes(3, "big")
    return bytes(out)


def _grib2_sections_from(msg: bytes, start_sec_num: int) -> bytes:
    body_end = len(msg) - 4
    cursor = 16
    while cursor + 5 <= body_end:
        sec_len = int.from_bytes(msg[cursor : cursor + 4], "big")
        sec_num = msg[cursor + 4]
        if sec_num == start_sec_num:
            return msg[cursor:body_end]
        cursor += sec_len
    raise AssertionError(f"section {start_sec_num} not found in GRIB2 message")


def _build_multi_grid_grib2_envelope(raw_a1: bytes, raw_a2: bytes, raw_b: bytes) -> bytes:
    """Build one GRIB2 message containing sub 0 (Grid A), sub 1 (shared Grid A), and sub 2 (Grid B)."""
    out = bytearray()
    out.extend(raw_a1[:-4])
    out.extend(_grib2_sections_from(raw_a2, 4))
    out.extend(_grib2_sections_from(raw_b, 3))
    out.extend(b"7777")
    out[8:16] = len(out).to_bytes(8, "big")
    return bytes(out)


def test_prefix_grid_section_md5_matches_local_index_grib1_and_grib2() -> None:
    zero_md5 = "0" * 32
    for edition in (1, 2):
        raw_a = _make_domain_grid_message(edition=edition, lat0=50.0, lon0=0.0, short_name="t")
        raw_b = _make_domain_grid_message(edition=edition, lat0=-10.0, lon0=110.0, short_name="t")

        local_a = gribx.GribIndex.from_bytes(raw_a).meta_one(0)["md5GridSection"]
        local_b = gribx.GribIndex.from_bytes(raw_b).meta_one(0)["md5GridSection"]
        pref_a = gribx._gribx_rs.inspect_grib_prefix(raw_a)["meta"]["md5GridSection"]
        pref_b = gribx._gribx_rs.inspect_grib_prefix(raw_b)["meta"]["md5GridSection"]

        assert local_a != zero_md5
        assert local_b != zero_md5
        assert local_a != local_b
        assert pref_a == local_a
        assert pref_b == local_b

    # Multi-submessage GRIB2 with shared Section 3 (sub 0 & 1) and switched Section 3 (sub 2).
    g2_a1 = _make_domain_grid_message(edition=2, lat0=50.0, lon0=0.0, short_name="t")
    g2_a2 = _make_domain_grid_message(edition=2, lat0=50.0, lon0=0.0, short_name="u")
    g2_b = _make_domain_grid_message(edition=2, lat0=-10.0, lon0=110.0, short_name="v")
    multi_env = _build_multi_grid_grib2_envelope(g2_a1, g2_a2, g2_b)
    local_multi = gribx.GribIndex.from_bytes(multi_env)
    assert len(local_multi) == 3

    md5s = [
        gribx._gribx_rs.inspect_grib_prefix(multi_env, sub_index=i)["meta"]["md5GridSection"]
        for i in range(3)
    ]
    for i in range(3):
        assert md5s[i] == local_multi.meta_one(i)["md5GridSection"]
        assert md5s[i] != zero_md5
    assert md5s[0] == md5s[1]
    assert md5s[1] != md5s[2]

    # GRIB1 without Section 2 has all-zero placeholder md5GridSection in both scanners.
    g1_no_gds = _strip_grib1_sec2_bytes(
        _make_domain_grid_message(edition=1, lat0=50.0, lon0=0.0, short_name="t")
    )
    assert gribx.GribIndex.from_bytes(g1_no_gds).meta_one(0)["md5GridSection"] == zero_md5
    assert gribx._gribx_rs.inspect_grib_prefix(g1_no_gds)["meta"]["md5GridSection"] == zero_md5


@pytest.mark.parametrize("edition", [1, 2])
def test_sequential_distinct_remote_grids_geocache_parity(edition: int) -> None:
    raw_a = _make_domain_grid_message(edition=edition, lat0=50.0, lon0=0.0, base_val=280.0)
    raw_b = _make_domain_grid_message(edition=edition, lat0=-10.0, lon0=110.0, base_val=295.0)
    expected_a = gribx.GribIndex.from_bytes(raw_a).grid_coordinates(0)
    expected_b = gribx.GribIndex.from_bytes(raw_b).grid_coordinates(0)

    hypercube.GEOCACHE.clear()
    try:
        with xr.open_dataset(
            _MemoryRangeSource(raw_a, f"memory://grid_a_e{edition}.grib"),
            engine="gribx",
            header_probe=True,
            cache_geo_coords=True,
        ) as dsa:
            lat_a = dsa["latitude"].to_numpy().copy()
            lon_a = dsa["longitude"].to_numpy().copy()

        with xr.open_dataset(
            _MemoryRangeSource(raw_b, f"memory://grid_b_e{edition}.grib"),
            engine="gribx",
            header_probe=True,
            cache_geo_coords=True,
        ) as dsb:
            lat_b = dsb["latitude"].to_numpy().copy()
            lon_b = dsb["longitude"].to_numpy().copy()

        np.testing.assert_allclose(lat_a, expected_a["latitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(lon_a, expected_a["longitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(lat_b, expected_b["latitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(lon_b, expected_b["longitudes"], rtol=0, atol=0)

        cached_hashes = {k[0] for k in hypercube.GEOCACHE}
        assert "0" * 32 not in cached_hashes
        assert len(cached_hashes) == 2
    finally:
        hypercube.GEOCACHE.clear()


@pytest.mark.parametrize("edition", [1, 2])
def test_single_file_multi_grid_remote_index_coordinates(edition: int) -> None:
    raw_a = _make_domain_grid_message(edition=edition, lat0=50.0, lon0=0.0, short_name="t")
    raw_b = _make_domain_grid_message(edition=edition, lat0=-10.0, lon0=110.0, short_name="u")
    expected_a = gribx.GribIndex.from_bytes(raw_a).grid_coordinates(0)
    expected_b = gribx.GribIndex.from_bytes(raw_b).grid_coordinates(0)

    ridx = gribx_remote.open_remote_grib_index(
        _MemoryRangeSource(raw_a + raw_b, f"memory://multi_e{edition}.grib"),
        header_probe=True,
    )
    try:
        assert len(ridx) == 2
        assert ridx.meta_one(0)["md5GridSection"] != ridx.meta_one(1)["md5GridSection"]
        c0 = ridx.grid_coordinates(0)
        c1 = ridx.grid_coordinates(1)
        np.testing.assert_allclose(c0["latitudes"], expected_a["latitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(c0["longitudes"], expected_a["longitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(c1["latitudes"], expected_b["latitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(c1["longitudes"], expected_b["longitudes"], rtol=0, atol=0)
    finally:
        ridx.close()


def test_remote_mixed_grid_hypercube_split_and_virtual_manifest_guard() -> None:
    raw_a = _make_domain_grid_message(edition=2, lat0=50.0, lon0=0.0, short_name="t", base_val=280.0)
    raw_b = _make_domain_grid_message(edition=2, lat0=-10.0, lon0=110.0, short_name="u", base_val=12.0)
    expected_a = gribx.GribIndex.from_bytes(raw_a).grid_coordinates(0)
    expected_b = gribx.GribIndex.from_bytes(raw_b).grid_coordinates(0)

    hypercube.GEOCACHE.clear()
    datasets = gribx.open_datasets(
        _MemoryRangeSource(raw_a + raw_b, "memory://mixed_split.grib2"),
        header_probe=True,
    )
    try:
        assert len(datasets) == 2
        by_var = {next(iter(ds.data_vars)): ds for ds in datasets}
        assert set(by_var) == {"t", "u"}
        np.testing.assert_allclose(
            by_var["t"]["latitude"].to_numpy(), expected_a["latitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_var["t"]["longitude"].to_numpy(), expected_a["longitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_var["u"]["latitude"].to_numpy(), expected_b["latitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_var["u"]["longitude"].to_numpy(), expected_b["longitudes"], rtol=0, atol=0
        )
    finally:
        for ds in datasets:
            ds.close()
        hypercube.GEOCACHE.clear()


def test_all_zero_grid_md5_defensive_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    from gribx import cf_crs
    from gribx._source import is_usable_grid_md5, normalize_usable_grid_md5

    zero_md5 = "0" * 32
    for invalid in (None, "", "   ", "undef", "UNDEF", "unknown", "UNKNOWN", zero_md5, "0000", 123):
        assert not is_usable_grid_md5(invalid)
        assert normalize_usable_grid_md5(invalid) is None
    assert is_usable_grid_md5("0123456789abcdef0123456789abcdef")
    assert normalize_usable_grid_md5(" 0123456789ABCDEF0123456789ABCDEF ") == (
        "0123456789abcdef0123456789abcdef"
    )

    raw_a = _make_domain_grid_message(edition=2, lat0=50.0, lon0=0.0, short_name="t")
    raw_b = _make_domain_grid_message(edition=2, lat0=-10.0, lon0=110.0, short_name="u")
    expected_a = gribx.GribIndex.from_bytes(raw_a).grid_coordinates(0)
    expected_b = gribx.GribIndex.from_bytes(raw_b).grid_coordinates(0)
    meta_a = dict(gribx.GribIndex.from_bytes(raw_a).meta_one(0), md5GridSection=zero_md5)
    meta_b = dict(gribx.GribIndex.from_bytes(raw_b).meta_one(0), md5GridSection=zero_md5)

    # 1. RemoteGribIndex does not collide on synthetic all-zero md5GridSection.
    ridx = gribx_remote.RemoteGribIndex(
        _MemoryRangeSource(raw_a + raw_b, "memory://synthetic_zero.grib2"),
        [(0, len(raw_a), 0), (len(raw_a), len(raw_b), 0)],
        [meta_a, meta_b],
        grid_prefixes={"msg_0": (raw_a, 0), "msg_1": (raw_b, 0)},
    )
    try:
        np.testing.assert_allclose(
            ridx.grid_coordinates(0)["latitudes"], expected_a["latitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            ridx.grid_coordinates(1)["latitudes"], expected_b["latitudes"], rtol=0, atol=0
        )
    finally:
        ridx.close()

    # 2. GEOCACHE ignores synthetic all-zero md5GridSection when building distinct datasets.
    hypercube.GEOCACHE.clear()
    try:
        orig_inspect = gribx._gribx_rs.inspect_grib_prefix

        def _zero_md5_inspect(*args: Any, **kwargs: Any) -> dict[str, Any]:
            out = orig_inspect(*args, **kwargs)
            out["meta"]["md5GridSection"] = zero_md5
            return out

        monkeypatch.setattr(gribx._gribx_rs, "inspect_grib_prefix", _zero_md5_inspect)
        with xr.open_dataset(
            _MemoryRangeSource(raw_a, "memory://zero_a.grib2"),
            engine="gribx",
            header_probe=True,
            cache_geo_coords=True,
        ) as dsa:
            lat_a = dsa["latitude"].to_numpy().copy()
        with xr.open_dataset(
            _MemoryRangeSource(raw_b, "memory://zero_b.grib2"),
            engine="gribx",
            header_probe=True,
            cache_geo_coords=True,
        ) as dsb:
            lat_b = dsb["latitude"].to_numpy().copy()

        np.testing.assert_allclose(lat_a, expected_a["latitudes"], rtol=0, atol=0)
        np.testing.assert_allclose(lat_b, expected_b["latitudes"], rtol=0, atol=0)
        assert not any(k[0] == zero_md5 for k in hypercube.GEOCACHE)
    finally:
        hypercube.GEOCACHE.clear()

    # 3. _prefix_grid_signature and _assemble_manifest_from_records reject distinct 8x8 all-zero grids.
    assert gribx_remote._prefix_grid_signature(meta_a) != gribx_remote._prefix_grid_signature(meta_b)
    rec_a = {
        "file_path": "a.grib2",
        "file_uri": "memory://a.grib2",
        "msg_index": 0,
        "sub_index": 0,
        "offset": 0,
        "length": len(raw_a),
        "meta": meta_a,
        "grid_spec": gribx.GribIndex.from_bytes(raw_a).grid_spec(0),
        "grid_coords": expected_a,
        "jump_info": None,
    }
    rec_b = {
        "file_path": "b.grib2",
        "file_uri": "memory://b.grib2",
        "msg_index": 0,
        "sub_index": 0,
        "offset": 0,
        "length": len(raw_b),
        "meta": meta_b,
        "grid_spec": gribx.GribIndex.from_bytes(raw_b).grid_spec(0),
        "grid_coords": expected_b,
        "jump_info": None,
    }
    with pytest.raises(ValueError, match="mixed grid geometries"):
        gribx_remote._assemble_manifest_from_records(
            [rec_a, rec_b],
            dtype="float32",
            zarr_format=3,
            duplicate_chunks="error",
            strict_missing=True,
            decode_chunks=False,
            prefer_local=False,
            definitions_path=None,
        )

    # Same grid with two steps and synthetic all-zero md5GridSection still assembles cleanly.
    meta_a_step6 = dict(meta_a, forecastTime=6, step=6, endStep=6, startStep=6, stepRange="6")
    rec_a_step6 = dict(rec_a, msg_index=1, offset=len(raw_a), meta=meta_a_step6)
    store = gribx_remote._assemble_manifest_from_records(
        [rec_a, rec_a_step6],
        dtype="float32",
        zarr_format=3,
        duplicate_chunks="error",
        strict_missing=True,
        decode_chunks=False,
        prefer_local=False,
        definitions_path=None,
    )
    assert store is not None

    # 4. cf_crs_from_grid_spec does not collide across distinct projections with all-zero md5.
    cf_crs._CF_CRS_CACHE.clear()
    try:
        spec_lcc_1 = {
            "grid_type": "lambert",
            "md5_grid_section": zero_md5,
            "earth_shape_code": 6,
            "latin1": 30.0,
            "latin2": 60.0,
            "lad": 45.0,
            "lov": -97.0,
        }
        spec_lcc_2 = {
            "grid_type": "lambert",
            "md5_grid_section": zero_md5,
            "earth_shape_code": 6,
            "latin1": 20.0,
            "latin2": 50.0,
            "lad": 35.0,
            "lov": 10.0,
        }
        crs_1 = cf_crs.cf_crs_from_grid_spec(spec_lcc_1)
        crs_2 = cf_crs.cf_crs_from_grid_spec(spec_lcc_2)
        assert crs_1 is not None and crs_2 is not None
        assert crs_1["longitude_of_central_meridian"] != crs_2["longitude_of_central_meridian"]
        assert not any(k[0] == zero_md5 for k in cf_crs._CF_CRS_CACHE)
    finally:
        cf_crs._CF_CRS_CACHE.clear()

    # 5. Non-regular-LL grids with synthetic all-zero md5GridSection still distinguish full geometry.
    lambert_base = {
        "md5GridSection": zero_md5,
        "gridType": "lambert",
        "numberOfPoints": 64,
        "Nx": 8,
        "Ny": 8,
        "latitudeOfFirstGridPointInDegrees": 30.0,
        "longitudeOfFirstGridPointInDegrees": -100.0,
        "LaDInDegrees": 45.0,
        "LoVInDegrees": -97.0,
        "Latin1InDegrees": 30.0,
        "Latin2InDegrees": 60.0,
        "DxInMetres": 3000.0,
        "DyInMetres": 3000.0,
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": 0,
        "step": 0,
        "endStep": 0,
    }
    lambert_shifted = dict(lambert_base, LoVInDegrees=-80.0, shortName="u")
    assert gribx_remote._prefix_grid_signature(lambert_base) == gribx_remote._prefix_grid_signature(
        dict(lambert_base)
    )
    assert gribx_remote._prefix_grid_signature(lambert_base) != gribx_remote._prefix_grid_signature(
        lambert_shifted
    )
    with pytest.raises(ValueError, match="mixed grid geometries"):
        gribx_remote._assemble_manifest_from_records(
            [
                {
                    "file_path": "lcc_a.grib2",
                    "file_uri": "memory://lcc_a.grib2",
                    "msg_index": 0,
                    "sub_index": 0,
                    "offset": 0,
                    "length": 128,
                    "meta": lambert_base,
                    "geo_dims": ("y", "x"),
                    "geo_shape": (8, 8),
                    "grid_coords": None,
                    "jump_info": None,
                },
                {
                    "file_path": "lcc_b.grib2",
                    "file_uri": "memory://lcc_b.grib2",
                    "msg_index": 1,
                    "sub_index": 0,
                    "offset": 128,
                    "length": 128,
                    "meta": lambert_shifted,
                    "geo_dims": ("y", "x"),
                    "geo_shape": (8, 8),
                    "grid_coords": None,
                    "jump_info": None,
                },
            ],
            dtype="float32",
            zarr_format=3,
            duplicate_chunks="error",
            strict_missing=True,
            decode_chunks=False,
            prefer_local=False,
            definitions_path=None,
        )

    rotated_a = {
        "md5GridSection": zero_md5,
        "gridType": "rotated_ll",
        "numberOfPoints": 64,
        "Nx": 8,
        "Ny": 8,
        "latitudeOfFirstGridPointInDegrees": -5.0,
        "longitudeOfFirstGridPointInDegrees": -5.0,
        "latitudeOfSouthernPoleInDegrees": -35.0,
        "longitudeOfSouthernPoleInDegrees": 10.0,
        "angleOfRotationInDegrees": 0.0,
    }
    rotated_b = dict(rotated_a, latitudeOfSouthernPoleInDegrees=-40.0)
    assert gribx_remote._prefix_grid_signature(rotated_a) != gribx_remote._prefix_grid_signature(rotated_b)

    rgg_a = {
        "md5GridSection": zero_md5,
        "gridType": "reduced_gg",
        "numberOfPoints": 40,
        "N": 2,
        "pl": [8, 12, 12, 8],
    }
    rgg_b = dict(rgg_a, pl=[6, 14, 14, 6])
    assert gribx_remote._prefix_grid_signature(rgg_a) != gribx_remote._prefix_grid_signature(rgg_b)

    hp_a = {
        "md5GridSection": zero_md5,
        "gridType": "healpix",
        "numberOfPoints": 192,
        "Nside": 4,
        "orderingConvention": "nested",
        "gridPointPosition": 4,
    }
    hp_b = dict(hp_a, orderingConvention="ring")
    assert gribx_remote._prefix_grid_signature(hp_a) != gribx_remote._prefix_grid_signature(hp_b)

    # 6. ExtractionIterator does not reuse plan_cache or fuse point batches on synthetic all-zero hashes.
    from gribx import polytope as gribx_polytope

    raw_a_val = _make_domain_grid_message(edition=2, lat0=50.0, lon0=0.0, short_name="t", base_val=280.0)
    raw_b_val = _make_domain_grid_message(edition=2, lat0=-10.0, lon0=110.0, short_name="u", base_val=295.0)
    real_idx = gribx.GribIndex.from_bytes(raw_a_val + raw_b_val)

    class _ZeroHashGribIndexProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def grid_hash(self, index: int) -> str:
            _ = index
            return zero_md5

        def metadata(self) -> list[dict[str, Any]]:
            return [dict(m, md5GridSection=zero_md5) for m in self._inner.metadata()]

        def meta_one(self, index: int) -> dict[str, Any]:
            return dict(self._inner.meta_one(index), md5GridSection=zero_md5)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    proxy_idx = _ZeroHashGribIndexProxy(real_idx)
    monkeypatch.setattr(
        gribx_polytope,
        "_open_filtered_index",
        lambda *args, **kwargs: (proxy_idx, False),
    )

    pt_records = list(
        gribx_polytope.ExtractionIterator(
            raw_a_val + raw_b_val,
            points=([45.0], [3.0]),
            batch_size=8,
        )
    )
    assert len(pt_records) == 2
    np.testing.assert_allclose(pt_records[0].latitudes, [45.0], rtol=0, atol=0)
    np.testing.assert_allclose(pt_records[0].longitudes, [3.0], rtol=0, atol=0)
    np.testing.assert_allclose(pt_records[0].values, [280.0], rtol=0, atol=0)
    np.testing.assert_allclose(pt_records[1].latitudes, [-10.0], rtol=0, atol=0)
    np.testing.assert_allclose(pt_records[1].longitudes, [110.0], rtol=0, atol=0)
    np.testing.assert_allclose(pt_records[1].values, [295.0], rtol=0, atol=0)

    bbox_records = list(
        gribx_polytope.ExtractionIterator(
            raw_a_val + raw_b_val,
            bbox=(-15.0, 50.0, 0.0, 120.0),
            batch_size=8,
        )
    )
    assert len(bbox_records) == 2
    assert float(bbox_records[0].latitudes[0]) == 50.0
    assert float(bbox_records[1].latitudes[0]) == -10.0


class _CountingByteRangeSource:
    """In-memory ByteRangeSource recording every requested byte span."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.read_range_calls: list[tuple[int, int]] = []
        self.read_ranges_calls: list[list[tuple[int, int]]] = []

    def reset_counts(self) -> None:
        self.read_range_calls.clear()
        self.read_ranges_calls.clear()

    @property
    def total_bytes_read(self) -> int:
        single = sum(ln for _, ln in self.read_range_calls)
        batched = sum(ln for call in self.read_ranges_calls for _, ln in call)
        return single + batched

    def total_len(self) -> int:
        return len(self._data)

    def read_range(self, offset: int, length: int) -> bytes:
        self.read_range_calls.append((offset, length))
        return self._data[offset : offset + length]

    def read_ranges(self, ranges: list[tuple[int, int]] | Any) -> list[bytes]:
        span_list = [(int(off), int(ln)) for off, ln in ranges]
        self.read_ranges_calls.append(span_list)
        return [self._data[off : off + ln] for off, ln in span_list]


def _make_packed_grib2_message(
    short_name: str,
    base_val: float,
    *,
    step: int = 0,
    level: int = 500,
    ni: int = 60,
    nj: int = 50,
    packing: str = "simple",
    bits_per_value: int = 16,
    precision: int | None = None,
    with_bitmap: bool = False,
    alternative_row_scan: bool = False,
    constant: bool = False,
) -> bytes:
    n_pts = ni * nj
    if constant:
        vals = np.full(n_pts, base_val, dtype=np.float64)
    else:
        vals = np.arange(n_pts, dtype=np.float64) * 0.125 + base_val
    if with_bitmap:
        vals = vals.copy()
        vals[::7] = np.nan
    j_inc = 0.5 if nj > 100 else 1.0
    i_inc = 0.5 if ni > 200 else 1.0
    lat0 = 80.0 if nj > 100 else 50.0
    meta: dict[str, Any] = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat0,
        "latitudeOfLastGridPointInDegrees": lat0 - float(nj - 1) * j_inc,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": float(ni - 1) * i_inc,
        "iDirectionIncrementInDegrees": i_inc,
        "jDirectionIncrementInDegrees": j_inc,
        "shortName": short_name,
        "typeOfLevel": "surface" if level == 0 else "isobaricInhPa",
        "level": level,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
    }
    if alternative_row_scan:
        meta["scanningMode"] = 16
    kwargs: dict[str, Any] = {"packing": packing}
    if packing == "ieee":
        kwargs["precision"] = 1 if precision is None else precision
    else:
        kwargs["bits_per_value"] = 0 if constant else bits_per_value
    return gribx.encode_grib2_message(vals, meta, **kwargs)


def _build_ndjson_for_messages(messages: list[bytes], specs: list[tuple[str, int]]) -> tuple[bytes, str]:
    buf = bytearray()
    lines: list[str] = []
    for msg, (sname, step) in zip(messages, specs):
        off = len(buf)
        buf.extend(msg)
        ln = len(msg)
        lines.append(
            json.dumps(
                {
                    "param": sname,
                    "levtype": "pl",
                    "levelist": "500",
                    "date": "20240601",
                    "time": "0000",
                    "step": str(step),
                    "_offset": off,
                    "_length": ln,
                }
            )
        )
    return bytes(buf), "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    ("packing", "with_bitmap", "alt_scan", "values_dtype"),
    [
        ("simple", False, False, "float32"),
        ("simple", False, False, "float64"),
        ("simple", False, True, "float32"),
        ("simple", True, False, "float32"),
        ("ieee", False, False, "float32"),
        ("complex", False, False, "float32"),
        ("ccsds", False, False, "float32"),
    ],
)
def test_remote_partial_decode_equivalence_over_http(
    packing: str,
    with_bitmap: bool,
    alt_scan: bool,
    values_dtype: str,
) -> None:
    """Regional 2D slices and point selections over HTTP match full decode + NumPy slicing bit-for-bit."""
    specs = [("t", 0), ("t", 6), ("t", 12)]
    msgs = [
        _make_packed_grib2_message(
            sname,
            260.0 + i * 5.0,
            step=step,
            ni=60,
            nj=50,
            packing=packing,
            with_bitmap=with_bitmap,
            alternative_row_scan=alt_scan,
        )
        for i, (sname, step) in enumerate(specs)
    ]
    blob, ndjson = _build_ndjson_for_messages(msgs, specs)

    ref_idx = gribx.GribIndex.from_bytes(blob)
    ref_full = ref_idx.decode_batch(
        [0, 1, 2],
        dtype=values_dtype,
        missing_value=float("nan"),
        apply_alternative_row_scan=True,
    ).reshape(3, 50, 60)

    server, _, _, base_url = _start_range_server(
        {"/data.grib2": blob, "/data.grib2.index": ndjson.encode("utf-8")}
    )
    try:
        ds = gribx.open_dataset(f"{base_url}/data.grib2", values_dtype=values_dtype)
        try:
            # Regional 2D slice -> routes through RemoteGribIndex.decode_ranges_batch
            lat_sl = slice(10, 22)
            lon_sl = slice(15, 35)
            got_region = ds["t"].isel(latitude=lat_sl, longitude=lon_sl).values
            expected_region = ref_full[:, lat_sl, lon_sl]
            assert got_region.dtype == expected_region.dtype
            assert np.array_equal(got_region, expected_region, equal_nan=True)

            # Non-contiguous / unsorted / duplicate point selection -> routes through extract_points
            lat_pts = [40, 5, 40, 12]
            lon_pts = [55, 2, 18]
            got_pts = ds["t"].isel(latitude=lat_pts, longitude=lon_pts).values
            expected_pts = ref_full[:, np.asarray(lat_pts)[:, None], np.asarray(lon_pts)[None, :]]
            assert got_pts.dtype == expected_pts.dtype
            assert np.array_equal(got_pts, expected_pts, equal_nan=True)

            # Single point selection
            got_single = ds["t"].isel(latitude=17, longitude=29).values
            expected_single = ref_full[:, 17, 29]
            assert np.array_equal(got_single, expected_single, equal_nan=True)
        finally:
            ds.close()
    finally:
        server.shutdown()
        server.server_close()


def test_remote_partial_decode_multi_submessage_equivalence() -> None:
    """Multi-submessage GRIB2 (sub_index > 0) partial decode matches full decode bit-for-bit."""
    m0 = _make_packed_grib2_message("t", 270.0, step=0, ni=40, nj=30, packing="simple")
    m1 = _make_packed_grib2_message("u", 10.0, step=0, ni=40, nj=30, packing="simple")
    m2 = _make_packed_grib2_message("v", -5.0, step=0, ni=40, nj=30, packing="simple")
    bundled = gribx.bundle_grib2_messages([m0, m1, m2])

    ref_idx = gribx.GribIndex.from_bytes(bundled)
    ref_full = ref_idx.decode_batch(
        [0, 1, 2],
        dtype="float32",
        missing_value=float("nan"),
        apply_alternative_row_scan=True,
    ).reshape(3, 30, 40)

    server, _, _, base_url = _start_range_server({"/multi.grib2": bundled})
    try:
        ds = gribx.open_dataset(f"{base_url}/multi.grib2", header_probe=True, values_dtype="float32")
        try:
            for msg_i, vname in enumerate(("t", "u", "v")):
                got_region = ds[vname].isel(latitude=slice(5, 15), longitude=slice(8, 20)).values
                assert np.array_equal(got_region, ref_full[msg_i, 5:15, 8:20], equal_nan=True)

                got_pts = ds[vname].isel(latitude=[20, 3, 20], longitude=[35, 1]).values
                exp_pts = ref_full[msg_i][np.asarray([20, 3, 20])[:, None], np.asarray([35, 1])[None, :]]
                assert np.array_equal(got_pts, exp_pts, equal_nan=True)
        finally:
            ds.close()
    finally:
        server.shutdown()
        server.server_close()


def test_remote_partial_decode_regression_guard_counting_source() -> None:
    """Regional slice and point queries transfer strictly fewer bytes than full-message fetches."""
    specs = [("t", step) for step in (0, 6, 12, 18)]
    msgs = [
        _make_packed_grib2_message(
            sname,
            260.0 + i * 3.0,
            step=step,
            ni=200,
            nj=160,
            packing="simple",
            bits_per_value=16,
        )
        for i, (sname, step) in enumerate(specs)
    ]
    blob, _ = _build_ndjson_for_messages(msgs, specs)
    total_msg_bytes = sum(len(m) for m in msgs)
    src = _CountingByteRangeSource(blob)

    idx = gribx_remote.open_remote_grib_index(src, header_probe=True, max_gap_bytes=0)
    try:
        # Prefixes were cached during open_remote_grib_index; clear counters before slicing.
        src.reset_counts()

        # Small regional window: 8 rows x 16 cols out of 160 x 200 (~0.4% of grid)
        ranges = [(j * 200 + 40, 16) for j in range(50, 58)]
        got_region = idx.decode_ranges_batch([0, 1, 2, 3], ranges, dtype="float32")
        region_bytes = src.total_bytes_read
        assert len(src.read_ranges_calls) == 1
        assert len(src.read_range_calls) == 0
        assert region_bytes < total_msg_bytes // 10, (
            f"expected partial byte-range fetch, transferred {region_bytes} vs full {total_msg_bytes}"
        )

        ref_idx = gribx.GribIndex.from_bytes(blob)
        expected_region = ref_idx.decode_ranges_batch([0, 1, 2, 3], ranges, dtype="float32")
        assert np.array_equal(got_region, expected_region, equal_nan=True)

        # Discrete station points across all 4 messages
        src.reset_counts()
        pts = [12000, 5, 31999, 12000, 6]
        got_pts = idx.extract_points([0, 1, 2, 3], pts, dtype="float32")
        pts_bytes = src.total_bytes_read
        assert len(src.read_ranges_calls) == 1
        assert pts_bytes < total_msg_bytes // 20
        expected_pts = ref_idx.extract_points([0, 1, 2, 3], pts, dtype="float32")
        assert np.array_equal(got_pts, expected_pts, equal_nan=True)
    finally:
        idx.close()


def test_remote_partial_decode_mixed_fallback_preserves_order() -> None:
    """Mixed batch of sliceable (simple) and non-sliceable (complex) messages preserves exact row order."""
    m0 = _make_packed_grib2_message("t", 270.0, step=0, ni=40, nj=30, packing="simple")
    m1 = _make_packed_grib2_message("t", 275.0, step=6, ni=40, nj=30, packing="complex")
    m2 = _make_packed_grib2_message("t", 280.0, step=12, ni=40, nj=30, packing="simple")
    m3 = _make_packed_grib2_message("t", 285.0, step=18, ni=40, nj=30, packing="ccsds")
    blob = m0 + m1 + m2 + m3
    src = _CountingByteRangeSource(blob)
    idx = gribx_remote.open_remote_grib_index(src, header_probe=True, max_gap_bytes=0)
    ref_idx = gribx.GribIndex.from_bytes(blob)
    try:
        batch = [3, 0, 1, 2, 1, 0]
        ranges = [(100, 12), (450, 8)]
        got_r = idx.decode_ranges_batch(batch, ranges, dtype="float32", apply_alternative_row_scan=True)
        exp_r = ref_idx.decode_ranges_batch(batch, ranges, dtype="float32", apply_alternative_row_scan=True)
        assert np.array_equal(got_r, exp_r, equal_nan=True)

        pts = [900, 15, 900, 16, 42]
        got_p = idx.extract_points(batch, pts, dtype="float64", apply_alternative_row_scan=True)
        exp_p = ref_idx.extract_points(batch, pts, dtype="float64", apply_alternative_row_scan=True)
        assert np.array_equal(got_p, exp_p, equal_nan=True)
    finally:
        idx.close()


def test_remote_partial_decode_worker_reopen_and_bounded_prefix_cache() -> None:
    """Reopened RemoteGribIndex lazily fetches missing prefixes with max_gap_bytes=0 and honors cache bounds."""
    specs = [("t", step) for step in (0, 6, 12, 18)]
    msgs = [
        _make_packed_grib2_message(sname, 260.0 + i * 2.0, step=step, ni=160, nj=120, packing="simple")
        for i, (sname, step) in enumerate(specs)
    ]
    blob, ndjson = _build_ndjson_for_messages(msgs, specs)
    total_msg_bytes = sum(len(m) for m in msgs)
    ref_idx = gribx.GribIndex.from_bytes(blob)

    # 1. Worker reopen via HTTP (empty prefix cache -> lazy prefix fetch with max_gap_bytes=0)
    server, requests, lock, base_url = _start_range_server(
        {"/worker.grib2": blob, "/worker.grib2.index": ndjson.encode("utf-8")}
    )
    try:
        orig_idx = gribx_remote.open_remote_grib_index(f"{base_url}/worker.grib2", max_gap_bytes=0)
        spec = orig_idx.source_spec
        orig_idx.close()

        assert spec[0] == "remote"
        _, url, storage_options, entries_spans, prefer_local, defs_tuple, max_gap, max_chunk = spec
        reopened = gribx_remote.reopen_remote_grib_index(
            url,
            storage_options=storage_options,
            entries_spans=entries_spans,
            prefer_local=prefer_local,
            definitions_path=list(defs_tuple) if defs_tuple else None,
            max_gap_bytes=max_gap,
            max_chunk_bytes=max_chunk,
        )
        try:
            assert len(reopened._msg_prefixes) == 0
            with lock:
                requests.clear()

            ranges = [(20 * 160 + 10, 12), (21 * 160 + 10, 12)]
            got_first = reopened.decode_ranges_batch([0, 1, 2, 3], ranges, dtype="float32")
            with lock:
                first_bytes = sum(r["bytes"] for r in requests)
                requests.clear()

            assert first_bytes < total_msg_bytes // 5
            assert len(reopened._msg_prefixes) == 4
            exp = ref_idx.decode_ranges_batch([0, 1, 2, 3], ranges, dtype="float32")
            assert np.array_equal(got_first, exp, equal_nan=True)

            # Second slice reuses cached prefixes -> transfers even fewer bytes
            got_second = reopened.decode_ranges_batch([0, 1, 2, 3], ranges, dtype="float32")
            with lock:
                second_bytes = sum(r["bytes"] for r in requests)
            assert second_bytes < first_bytes
            assert np.array_equal(got_second, exp, equal_nan=True)
        finally:
            reopened.close()
    finally:
        server.shutdown()
        server.server_close()

    # 2. Bounded prefix cache eviction + transparent re-fetch
    src = _CountingByteRangeSource(blob)
    entries = []
    off = 0
    for m in msgs:
        entries.append((off, len(m), 0))
        off += len(m)
    bounded = gribx_remote.RemoteGribIndex(
        src,
        entries,
        metas=None,
        max_prefix_cache_entries=2,
        max_prefix_cache_bytes=4096,
        max_gap_bytes=0,
    )
    try:
        got = bounded.extract_points([0, 1, 2, 3], [0, 100, 500], dtype="float32")
        assert len(bounded._msg_prefixes) <= 2
        assert bounded._msg_prefixes_bytes <= 4096
        exp_pts = ref_idx.extract_points([0, 1, 2, 3], [0, 100, 500], dtype="float32")
        assert np.array_equal(got, exp_pts, equal_nan=True)

        # 3. Concurrent multi-threaded cache stress on shared bounded RemoteGribIndex
        exp_ranges = ref_idx.decode_ranges_batch([0, 1, 2, 3], [(15, 25), (300, 40)], dtype="float32")

        def _worker(it: int) -> None:
            if it % 2 == 0:
                out = bounded.decode_ranges_batch([0, 1, 2, 3], [(15, 25), (300, 40)], dtype="float32")
                assert np.array_equal(out, exp_ranges, equal_nan=True)
            else:
                out = bounded.extract_points([0, 1, 2, 3], [0, 100, 500], dtype="float32")
                assert np.array_equal(out, exp_pts, equal_nan=True)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker, it) for it in range(64)]
            for fut in futs:
                fut.result()
        assert len(bounded._msg_prefixes) <= 2
        assert 0 <= bounded._msg_prefixes_bytes <= 4096
    finally:
        bounded.close()


def test_remote_partial_decode_edge_cases_and_error_propagation() -> None:
    """Empty inputs, constant fields (bpv=0), bounds errors, and UnsupportedPackingError propagate cleanly."""
    m_const = _make_packed_grib2_message("t", 273.15, step=0, ni=20, nj=20, packing="simple", constant=True)
    src = _CountingByteRangeSource(m_const)
    idx = gribx_remote.open_remote_grib_index(src, header_probe=True, max_gap_bytes=0)
    try:
        # Constant field (bpv=0): zero payload network reads required
        src.reset_counts()
        got_const = idx.decode_ranges_batch([0], [(10, 5)], dtype="float32")
        assert src.total_bytes_read == 0
        assert got_const.shape == (1, 5)
        np.testing.assert_allclose(got_const, np.full((1, 5), 273.15, dtype=np.float32), atol=1e-4)

        # Empty indices / ranges / points
        assert idx.decode_ranges_batch([], [(0, 4)], dtype="float32").shape == (0, 4)
        assert idx.decode_ranges_batch([0], [], dtype="float64").shape == (1, 0)
        assert idx.extract_points([], [0, 1], dtype="float32").shape == (0, 2)
        assert idx.extract_points([0], [], dtype="float64").shape == (1, 0)

        # Out-of-bounds message index, negative point index, and non-integer point indices
        with pytest.raises(IndexError):
            idx.decode_ranges_batch([5], [(0, 2)])
        with pytest.raises(ValueError, match="non-negative"):
            idx.extract_points([0], [-1])
        with pytest.raises(TypeError, match="integers"):
            idx.extract_points([0], [True, False])
        with pytest.raises(TypeError, match="integers"):
            idx.extract_points([0], [0.5, 1.5])
    finally:
        idx.close()

    # UnsupportedPackingError propagation (used by GribxOnDiskArray._try_decode_geo_subset for eccodes fallback)
    m_simple = _make_packed_grib2_message("t", 270.0, step=0, ni=10, nj=10, packing="simple")
    # Patch GRIB2 Section 5 Data Representation Template Number to an unsupported template (65534)
    raw = bytearray(m_simple)
    cursor = 16
    while cursor + 5 < len(raw):
        sec_len = int.from_bytes(raw[cursor : cursor + 4], "big")
        sec_num = raw[cursor + 4]
        if sec_num == 5:
            raw[cursor + 9 : cursor + 11] = (65534).to_bytes(2, "big")
            break
        cursor += sec_len
    bad_src = _CountingByteRangeSource(bytes(raw))
    bad_idx = gribx_remote.RemoteGribIndex(
        bad_src,
        [(0, len(raw), 0)],
        metas=None,
        max_gap_bytes=0,
    )
    try:
        with pytest.raises(gribx.UnsupportedPackingError):
            bad_idx.decode_ranges_batch([0], [(0, 4)], dtype="float32")
        with pytest.raises(gribx.UnsupportedPackingError):
            bad_idx.extract_points([0], [0, 1], dtype="float32")
    finally:
        bad_idx.close()


def _make_triangular_grib2_message() -> bytes:
    n_tri = 10 * 2 * 2  # nd=10, Ni=1 -> 40 vertices
    tri_vals = np.linspace(260.0, 299.0, n_tri, dtype=np.float64)
    return gribx.encode_grib2_message(
        tri_vals,
        {
            "gridType": "triangular_grid",
            "n2": 1,
            "n3": 1,
            "Ni": 1,
            "nd": 10,
            "gridPointPosition": 0,
            "numberOfPoints": n_tri,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )


def test_inspect_grib_prefix_grid_spec_and_triangular_coords() -> None:
    msg = _make_grib2_message("t", 270.0, step=0, level=500, ni=12, nj=10)
    local_spec = gribx.GribIndex.from_bytes(msg).grid_spec(0)

    default_info = gribx._gribx_rs.inspect_grib_prefix(msg, include_coords=False)
    assert "grid_spec" not in default_info

    spec_info = gribx._gribx_rs.inspect_grib_prefix(
        msg,
        include_coords=False,
        include_grid_spec=True,
    )
    assert spec_info["grid_coords"] is None
    assert spec_info["grid_spec"] == local_spec

    tri_msg = _make_triangular_grib2_message()
    tri_local = gribx.GribIndex.from_bytes(tri_msg).grid_spec(0, include_coords=False)
    tri_local_coords = gribx.GribIndex.from_bytes(tri_msg).grid_spec(0, include_coords=True)

    tri_no_coords = gribx._gribx_rs.inspect_grib_prefix(
        tri_msg,
        include_coords=False,
        include_grid_spec=True,
    )["grid_spec"]
    assert tri_no_coords == tri_local
    assert "latitudes" not in tri_no_coords
    assert "longitudes" not in tri_no_coords

    tri_with_coords = gribx._gribx_rs.inspect_grib_prefix(
        tri_msg,
        include_coords=True,
        include_grid_spec=True,
    )["grid_spec"]
    assert set(tri_with_coords.keys()) == set(tri_local_coords.keys())
    np.testing.assert_allclose(tri_with_coords["latitudes"], tri_local_coords["latitudes"])
    np.testing.assert_allclose(tri_with_coords["longitudes"], tri_local_coords["longitudes"])


def test_remote_grid_spec_parity_caching_and_cf_grid_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, _, ndjson_idx, _ = _build_multi_step_grib2()
    local_idx = gribx.GribIndex.from_bytes(blob)
    expected_spec = local_idx.grid_spec(0)

    # 1. Counting source: cached Section 3 prefix serves grid_spec with zero payload reads
    src = _CountingByteRangeSource(blob)
    with gribx_remote.open_remote_grib_index(src, header_probe=True, max_gap_bytes=0) as ridx:
        src.reset_counts()
        got_spec = ridx.grid_spec(0)
        assert got_spec == expected_spec
        assert src.total_bytes_read == 0

        # Mutating returned dict/nested dicts must not corrupt cached state
        got_spec["grid_type"] = "corrupted"
        got_spec["earth"]["radius_m"] = -1.0
        got_spec["scanning"]["i_scans_negatively"] = not got_spec["scanning"]["i_scans_negatively"]
        fresh_spec = ridx.grid_spec(0)
        assert fresh_spec == expected_spec
        assert src.total_bytes_read == 0

        # Bounds checks
        with pytest.raises(IndexError):
            ridx.grid_spec(-1)
        with pytest.raises(IndexError):
            ridx.grid_spec(len(ridx))

    # 1b. Uncached prefix fallback (e.g. worker reopen) reads only header prefix, never Section 7
    uncached_src = _CountingByteRangeSource(blob)
    with gribx_remote.RemoteGribIndex(
        uncached_src,
        [(0, len(blob) // 4, 0)],
        metas=None,
        max_gap_bytes=0,
    ) as uncached_ridx:
        uncached_src.reset_counts()
        assert uncached_ridx.grid_spec(0) == expected_spec
        bytes_after_first = uncached_src.total_bytes_read
        assert 0 < bytes_after_first < len(blob) // 4
        # Subsequent call hits cache with zero extra reads
        assert uncached_ridx.grid_spec(0) == expected_spec
        assert uncached_src.total_bytes_read == bytes_after_first

    # 2. Triangular grid include_coords=True via RemoteGribIndex
    tri_blob = _make_triangular_grib2_message()
    tri_local_coords = gribx.GribIndex.from_bytes(tri_blob).grid_spec(0, include_coords=True)
    tri_src = _CountingByteRangeSource(tri_blob)
    with gribx_remote.open_remote_grib_index(tri_src, header_probe=True) as tri_ridx:
        tri_src.reset_counts()
        tri_remote_no_coords = tri_ridx.grid_spec(0, include_coords=False)
        tri_remote_coords = tri_ridx.grid_spec(0, include_coords=True)
        assert tri_src.total_bytes_read == 0
        assert "latitudes" not in tri_remote_no_coords
        np.testing.assert_allclose(tri_remote_coords["latitudes"], tri_local_coords["latitudes"])
        np.testing.assert_allclose(tri_remote_coords["longitudes"], tri_local_coords["longitudes"])

    # 3. Remote Field, FieldList, Dataset, and xarray open_dataset(..., cf_grid_mapping=True)
    monkeypatch.setitem(sys.modules, "fsspec", None)
    server, reqs, lock, base_url = _start_range_server(
        {
            "/forecast.grib2": blob,
            "/forecast.grib2.index": ndjson_idx.encode("utf-8"),
        }
    )
    try:
        url = f"{base_url}/forecast.grib2"
        with gribx.open_fieldlist(url, header_probe=False) as fl:
            with lock:
                reqs_before = len(reqs)
            assert fl.grid_spec() == expected_spec
            assert fl[0].grid_spec() == expected_spec
            with lock:
                assert len(reqs) == reqs_before

        from gribx.xarray_plugin import GribxDataStore

        store = GribxDataStore(url, header_probe=False)
        try:
            assert store.ds is not None
            with lock:
                reqs_before = len(reqs)
            assert store.ds.grid_spec() == expected_spec
            with lock:
                assert len(reqs) == reqs_before
        finally:
            store.close()

        with lock:
            reqs_before_xr = len(reqs)
        with xr.open_dataset(
            url,
            engine="gribx",
            backend_kwargs={"cf_grid_mapping": True, "header_probe": False},
        ) as xr_ds:
            assert "crs" in xr_ds.coords
            assert xr_ds["t"].attrs.get("grid_mapping") == "crs"
            assert xr_ds.coords["crs"].attrs.get("grid_mapping_name") == "latitude_longitude"
            with lock:
                grib_bytes = sum(r["bytes"] for r in reqs[reqs_before_xr:] if r["path"] == "/forecast.grib2")
            assert grib_bytes < len(blob) * 0.4
    finally:
        server.shutdown()
        server.server_close()


def test_remote_grib_index_context_manager_and_point_indices_errors() -> None:
    msg = _make_grib2_message("t", 270.0, step=0, level=500, ni=10, nj=10)
    closed_calls: list[int] = []

    class _ClosableRangeSource(_CountingByteRangeSource):
        def close(self) -> None:
            closed_calls.append(1)

    src = _ClosableRangeSource(msg)
    with gribx_remote.RemoteGribIndex(
        src,
        [(0, len(msg), 0)],
        metas=None,
        owns_source=True,
    ) as ridx:
        with pytest.raises(TypeError, match="point_indices") as type_exc:
            ridx.extract_points([0], [True, False])
        assert "flat_indices" not in str(type_exc.value)

        with pytest.raises(TypeError, match="point_indices") as float_exc:
            ridx.extract_points([0], [0.5])
        assert "flat_indices" not in str(float_exc.value)

        with pytest.raises(ValueError, match="point_indices") as neg_exc:
            ridx.extract_points([0], [-3])
        assert "flat_indices" not in str(neg_exc.value)

    assert closed_calls == [1]
    with pytest.raises(ValueError, match="closed RemoteGribIndex"):
        ridx.raw_message_bytes(0)


def test_missing_sidecar_error_hints_and_chaining(tmp_path: Path) -> None:
    import asyncio
    import urllib.error

    msg = _make_grib2_message("t", 270.0, step=0, level=500, ni=10, nj=10)
    server, _, _, base_url = _start_range_server({"/nosidecar.grib2": msg})
    url = f"{base_url}/nosidecar.grib2"
    try:
        for label, call in (
            ("open_remote", lambda: gribx.open_remote(url)),
            ("open_remote_async", lambda: asyncio.run(gribx.open_remote_async(url))),
            (
                "download_remote_grib",
                lambda: gribx.download_remote_grib(url, tmp_path / "sync_out.grib2"),
            ),
            (
                "download_remote_grib_async",
                lambda: asyncio.run(gribx.download_remote_grib_async(url, tmp_path / "async_out.grib2")),
            ),
        ):
            with pytest.raises(FileNotFoundError) as exc_info:
                call()
            err_text = str(exc_info.value)
            assert url in err_text, f"{label}: missing URL in {err_text!r}"
            assert "header_probe=True" in err_text, f"{label}: missing header_probe hint in {err_text!r}"
            assert "index_url" in err_text, f"{label}: missing index_url hint in {err_text!r}"
            assert isinstance(exc_info.value.__cause__, urllib.error.HTTPError), (
                f"{label}: expected HTTPError __cause__, got {exc_info.value.__cause__!r}"
            )
    finally:
        server.shutdown()
        server.server_close()
