"""Tests for unified lazy remote index dispatch across open_datasets, open_datatree, open_mfdataset, and open_fieldlist."""

from __future__ import annotations

import io
import json
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import remote as gribx_remote

sys.dont_write_bytecode = True


def _encode_field(
    short_name: str,
    base_val: float,
    *,
    type_of_level: str = "surface",
    level: int = 0,
    date: int = 20240601,
    step: int = 0,
    ni: int = 32,
    nj: int = 32,
) -> tuple[bytes, np.ndarray]:
    arr = (np.arange(ni * nj, dtype=np.float64) * 0.25 + base_val).reshape(nj, ni)
    meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 50.0,
        "latitudeOfLastGridPointInDegrees": 50.0 - (nj - 1),
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": float(ni - 1),
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "shortName": short_name,
        "typeOfLevel": type_of_level,
        "level": level,
        "dataDate": date,
        "dataTime": 0,
        "forecastTime": step,
    }
    raw = gribx.encode_grib2_message(arr.ravel(), meta, packing="simple", bits_per_value=16)
    return raw, arr


def _build_multi_hypercube_blob() -> tuple[bytes, str, dict[str, np.ndarray]]:
    """Build a multi-hypercube GRIB2 blob (surface sp + isobaric t at 500/850 hPa) with NDJSON sidecar."""
    specs = [
        ("sp", 100000.0, "surface", 0, "sfc", ""),
        ("t", 250.0, "isobaricInhPa", 500, "pl", "500"),
        ("t", 280.0, "isobaricInhPa", 850, "pl", "850"),
    ]
    buf = bytearray()
    lines: list[str] = []
    expected: dict[str, np.ndarray] = {}
    for sn, base, tol, lvl, levtype, levelist in specs:
        raw, arr = _encode_field(sn, base, type_of_level=tol, level=lvl)
        off = len(buf)
        buf.extend(raw)
        entry: dict[str, Any] = {
            "param": sn,
            "levtype": levtype,
            "date": "20240601",
            "time": "0000",
            "step": "0",
            "_offset": off,
            "_length": len(raw),
        }
        if levelist:
            entry["levelist"] = levelist
        lines.append(json.dumps(entry))
        expected[f"{sn}_{lvl}"] = arr
    return bytes(buf), "\n".join(lines) + "\n", expected


def _build_single_step_blob(step: int, base_val: float) -> tuple[bytes, str, np.ndarray]:
    raw, arr = _encode_field("t", base_val, type_of_level="isobaricInhPa", level=500, step=step)
    sidecar = (
        json.dumps(
            {
                "param": "t",
                "levtype": "pl",
                "levelist": "500",
                "date": "20240601",
                "time": "0000",
                "step": str(step),
                "_offset": 0,
                "_length": len(raw),
            }
        )
        + "\n"
    )
    return raw, sidecar, arr


class _RangeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _serve_range_blobs(blobs: dict[str, bytes]):
    lock = threading.Lock()
    log: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_HEAD(self) -> None:
            with lock:
                log.append({"method": "HEAD", "path": self.path, "range": None, "bytes": 0})
            payload = blobs.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            payload = blobs.get(self.path)
            if payload is None:
                with lock:
                    log.append({"method": "GET", "path": self.path, "range": None, "bytes": 0})
                self.send_response(404)
                self.end_headers()
                return
            hdr = self.headers.get("Range")
            if hdr and hdr.startswith("bytes="):
                s_str, e_str = hdr[6:].split(",", 1)[0].strip().split("-", 1)
                start = int(s_str) if s_str else 0
                end = min(int(e_str) if e_str else len(payload) - 1, len(payload) - 1)
                chunk = payload[start : end + 1]
                with lock:
                    log.append(
                        {"method": "GET", "path": self.path, "range": (start, end), "bytes": len(chunk)}
                    )
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
                return
            with lock:
                log.append({"method": "GET", "path": self.path, "range": None, "bytes": len(payload)})
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(payload)

    srv = _RangeHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, log, lock, f"http://127.0.0.1:{srv.server_address[1]}"


class _NoFullReadSeekable:
    """Seekable stream that fails immediately if full-stream .read() is called."""

    def __init__(self, data: bytes, *, path: str = "mem://bucket/sample.grib2") -> None:
        self._data = data
        self._pos = 0
        self.size = len(data)
        self.path = path
        self.closed = False
        self.read_ranges: list[tuple[int, int]] = []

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
            raise AssertionError("full-stream read() must not be called on seekable streams")
        start = self._pos
        end = min(len(self._data), start + size)
        self._pos = end
        chunk = self._data[start:end]
        self.read_ranges.append((start, len(chunk)))
        return chunk

    def close(self) -> None:
        self.closed = True


class _TrackingRangeSource:
    """In-memory ByteRangeSource tracking range reads and close state."""

    def __init__(self, data: bytes, *, url: str = "memory://range.grib2") -> None:
        self._data = data
        self.url = url
        self.closed = False
        self.calls: list[tuple[int, int]] = []

    def total_len(self) -> int:
        return len(self._data)

    def read_range(self, offset: int, length: int) -> bytes:
        if self.closed:
            raise ValueError("ByteRangeSource already closed")
        self.calls.append((offset, length))
        return self._data[offset : offset + length]

    def read_ranges(self, ranges: list[tuple[int, int]]) -> list[bytes]:
        return [self.read_range(off, ln) for off, ln in ranges]

    def close(self) -> None:
        self.closed = True


class _FakeFsspecFS:
    """Minimal fsspec filesystem double supporting cat_file and sidecar open."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self._files = dict(files)
        self.cat_file_calls: list[tuple[str, int, int]] = []

    def size(self, path: str) -> int:
        return len(self._files[path])

    def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
        data = self._files[path]
        s = 0 if start is None else start
        e = len(data) if end is None else end
        self.cat_file_calls.append((path, s, e))
        return data[s:e]

    def open(self, path: str, mode: str = "rb") -> io.BytesIO:
        _ = mode
        if path not in self._files:
            raise FileNotFoundError(path)
        return io.BytesIO(self._files[path])


class _FakeFsspecOpenFile:
    """Minimal fsspec.core.OpenFile double backed by _FakeFsspecFS."""

    def __init__(
        self, data: bytes, *, path: str = "bucket/multi.grib2", sidecar: bytes | None = None
    ) -> None:
        files = {path: data}
        if sidecar is not None:
            files[f"{path}.index"] = sidecar
        self.fs = _FakeFsspecFS(files)
        self.path = path

    def open(self) -> Any:
        raise AssertionError("OpenFile.open() should not be needed when fs supports cat_file")


def test_open_datasets_and_datatree_remote_http_lazy_and_refcounted_close() -> None:
    blob, sidecar, expected = _build_multi_hypercube_blob()
    srv, log, lock, base_url = _serve_range_blobs(
        {
            "/multi.grib2": blob,
            "/custom.index": sidecar.encode("utf-8"),
        }
    )
    try:
        url = f"{base_url}/multi.grib2"
        idx_url = f"{base_url}/custom.index"

        datasets = gribx.open_datasets(url, index_url=idx_url, header_probe=False)
        assert len(datasets) == 2

        with lock:
            grib_gets = [r for r in log if r["path"] == "/multi.grib2" and r["method"] == "GET"]
        assert grib_gets
        assert all(r["range"] is not None for r in grib_gets), "must never issue full-file GET"
        assert sum(r["bytes"] for r in grib_gets) < len(blob)

        by_var = {next(iter(ds.data_vars)): ds for ds in datasets}
        assert set(by_var) == {"sp", "t"}

        # Closing one dataset must NOT break reading the other dataset.
        by_var["sp"].close()
        np.testing.assert_allclose(
            by_var["t"]["t"].sel(isobaricInhPa=500).to_numpy(), expected["t_500"], atol=1e-1
        )
        np.testing.assert_allclose(
            by_var["t"]["t"].sel(isobaricInhPa=850).to_numpy(), expected["t_850"], atol=1e-1
        )
        by_var["t"].close()

        # open_datatree with header_probe=True (no sidecar) and group selection
        log.clear()
        dt_full = gribx.open_datatree(url, header_probe=True)
        with lock:
            probe_gets = [r for r in log if r["path"] == "/multi.grib2" and r["method"] == "GET"]
        assert all(r["range"] is not None for r in probe_gets)
        assert sum(r["bytes"] for r in probe_gets) < len(blob)
        np.testing.assert_allclose(dt_full["surface"].dataset["sp"].to_numpy(), expected["sp_0"], atol=1e-1)
        dt_full.close()

        # xr.open_datatree via engine="gribx" with group=...
        dt_grp = xr.open_datatree(
            url,
            engine="gribx",
            group="isobaricInhPa",
            backend_kwargs={"index_url": idx_url},
        )
        np.testing.assert_allclose(
            dt_grp.dataset["t"].sel(isobaricInhPa=500).to_numpy(), expected["t_500"], atol=1e-1
        )
        dt_grp.close()

        # xr.open_dataset and gribx.open_dataset with group=... over remote HTTP
        ds_xr_grp = xr.open_dataset(
            url,
            engine="gribx",
            group="isobaricInhPa",
            backend_kwargs={"index_url": idx_url, "header_probe": False},
        )
        np.testing.assert_allclose(
            ds_xr_grp["t"].sel(isobaricInhPa=500).to_numpy(), expected["t_500"], atol=1e-1
        )
        ds_xr_grp.close()

        ds_top_grp = gribx.open_dataset(url, group="/surface", header_probe=True)
        np.testing.assert_allclose(ds_top_grp["sp"].to_numpy(), expected["sp_0"], atol=1e-1)
        ds_top_grp.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_open_dataset_group_closes_unselected_and_keeps_selected_readable_until_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, sidecar, expected = _build_multi_hypercube_blob()
    closed_indices: list[gribx_remote.RemoteGribIndex] = []
    orig_close = gribx_remote.RemoteGribIndex.close

    def _tracked_close(self: gribx_remote.RemoteGribIndex) -> None:
        if self._source is not None:
            closed_indices.append(self)
        orig_close(self)

    monkeypatch.setattr(gribx_remote.RemoteGribIndex, "close", _tracked_close)

    # Single non-root group: unselected group closes immediately, selected stays readable until ds.close()
    of = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    ds = gribx.open_dataset(of, group="surface")
    assert len(closed_indices) == 0
    assert sum(e - s for _, s, e in of.fs.cat_file_calls) < len(blob)

    vals = ds["sp"].to_numpy()
    np.testing.assert_allclose(vals, expected["sp_0"], atol=1e-1)
    assert len(closed_indices) == 0

    ds.close()
    assert len(closed_indices) == 1

    # Root group ("/" and "") closes all child datasets and the shared RemoteGribIndex immediately
    of_root = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    ds_root = xr.open_dataset(of_root, engine="gribx", group="/")
    assert len(ds_root.data_vars) == 0
    assert len(closed_indices) == 2
    ds_root.close()

    of_empty = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    ds_empty = gribx.open_dataset(of_empty, group="")
    assert len(ds_empty.data_vars) == 0
    assert len(closed_indices) == 3
    ds_empty.close()

    # Nonexistent group closes owned RemoteGribIndex before raising KeyError
    of_bad = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    with pytest.raises(KeyError, match="nonexistent"):
        xr.open_dataset(of_bad, engine="gribx", group="nonexistent")
    assert len(closed_indices) == 4


def test_open_datatree_group_closes_unselected_and_keeps_selected_readable_until_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, sidecar, expected = _build_multi_hypercube_blob()
    closed_indices: list[gribx_remote.RemoteGribIndex] = []
    orig_close = gribx_remote.RemoteGribIndex.close

    def _tracked_close(self: gribx_remote.RemoteGribIndex) -> None:
        if self._source is not None:
            closed_indices.append(self)
        orig_close(self)

    monkeypatch.setattr(gribx_remote.RemoteGribIndex, "close", _tracked_close)

    of = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    dt = gribx.open_datatree(of, group="surface")
    # Unselected group (/isobaricInhPa) was closed, but selected group (/surface) must keep RemoteGribIndex open.
    assert len(closed_indices) == 0
    assert sum(e - s for _, s, e in of.fs.cat_file_calls) < len(blob)

    vals = dt.dataset["sp"].to_numpy()
    np.testing.assert_allclose(vals, expected["sp_0"], atol=1e-1)
    assert len(closed_indices) == 0

    dt.close()
    assert len(closed_indices) == 1

    # Requesting a nonexistent group must close the owned RemoteGribIndex before raising KeyError.
    of_bad = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    with pytest.raises(KeyError, match="nonexistent"):
        gribx.open_datatree(of_bad, group="nonexistent")
    assert len(closed_indices) == 2


def test_open_datasets_seekable_stream_and_range_source() -> None:
    blob, _, expected = _build_multi_hypercube_blob()
    stream = _NoFullReadSeekable(blob)
    datasets = gribx.open_datasets(stream, header_probe=True)
    assert len(datasets) == 2
    assert sum(ln for _, ln in stream.read_ranges) < len(blob)
    for ds in datasets:
        if "sp" in ds:
            np.testing.assert_allclose(ds["sp"].to_numpy(), expected["sp_0"], atol=1e-1)
        ds.close()

    rsrc = _TrackingRangeSource(blob)
    datasets2 = gribx.open_datasets(rsrc, header_probe=True)
    assert len(datasets2) == 2
    assert sum(ln for _, ln in rsrc.calls) < len(blob)
    for ds in datasets2:
        ds.close()


def test_open_mfdataset_remote_urls_parallel_and_mixed_local(tmp_path: Path) -> None:
    raw0, idx0, arr0 = _build_single_step_blob(0, 260.0)
    raw6, idx6, arr6 = _build_single_step_blob(6, 270.0)
    raw12, idx12, arr12 = _build_single_step_blob(12, 280.0)

    srv, log, lock, base_url = _serve_range_blobs(
        {
            "/step0.grib2": raw0,
            "/step0.grib2.index": idx0.encode("utf-8"),
            "/step6.grib2": raw6,
            "/step6.grib2.index": idx6.encode("utf-8"),
            "/step12.grib2": raw12,
            "/step12.grib2.index": idx12.encode("utf-8"),
        }
    )
    try:
        urls = [f"{base_url}/step0.grib2", f"{base_url}/step6.grib2", f"{base_url}/step12.grib2"]

        for parallel in (True, False):
            log.clear()
            ds = gribx.open_mfdataset(urls, parallel=parallel, header_probe=False)
            with lock:
                grib_gets = [r for r in log if r["path"].endswith(".grib2") and r["method"] == "GET"]
            assert grib_gets
            assert all(r["range"] is not None for r in grib_gets), "must not download full files"
            assert sum(r["bytes"] for r in grib_gets) < len(raw0) + len(raw6) + len(raw12)

            vals = ds["t"].to_numpy()
            assert vals.shape == (3, 32, 32)
            np.testing.assert_allclose(vals[0], arr0, atol=1e-1)
            np.testing.assert_allclose(vals[1], arr6, atol=1e-1)
            np.testing.assert_allclose(vals[2], arr12, atol=1e-1)
            ds.close()

        # Mixed local + remote list
        local_p = tmp_path / "step0.grib2"
        local_p.write_bytes(raw0)
        ds_mixed = gribx.open_mfdataset([local_p, f"{base_url}/step6.grib2"], parallel=True)
        vals_mixed = ds_mixed["t"].to_numpy()
        assert vals_mixed.shape == (2, 32, 32)
        np.testing.assert_allclose(vals_mixed[0], arr0, atol=1e-1)
        np.testing.assert_allclose(vals_mixed[1], arr6, atol=1e-1)
        ds_mixed.close()

        # Remote HTTP 404 must propagate as HTTP/network error, NOT local FileNotFoundError
        with pytest.raises((urllib.error.HTTPError, OSError)) as exc_info:
            gribx.open_mfdataset([f"{base_url}/missing.grib2"], header_probe=True)
        assert not isinstance(exc_info.value, FileNotFoundError)
    finally:
        srv.shutdown()
        srv.server_close()

    # Nonexistent local path still raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        gribx.open_mfdataset([tmp_path / "does_not_exist.grib2"])


def test_open_mfdataset_fsspec_open_files_closes_all_handles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw0, idx0, arr0 = _build_single_step_blob(0, 265.0)
    raw6, idx6, arr6 = _build_single_step_blob(6, 275.0)
    of0 = _FakeFsspecOpenFile(raw0, path="bucket/s0.grib2", sidecar=idx0.encode("utf-8"))
    of6 = _FakeFsspecOpenFile(raw6, path="bucket/s6.grib2", sidecar=idx6.encode("utf-8"))

    closed_count = 0
    orig_close = gribx_remote.RemoteGribIndex.close

    def _tracked_close(self: gribx_remote.RemoteGribIndex) -> None:
        nonlocal closed_count
        if self._source is not None:
            closed_count += 1
        orig_close(self)

    monkeypatch.setattr(gribx_remote.RemoteGribIndex, "close", _tracked_close)

    ds = gribx.open_mfdataset([of0, of6], parallel=True)
    assert closed_count == 0
    assert sum(e - s for _, s, e in of0.fs.cat_file_calls) < len(raw0)
    assert sum(e - s for _, s, e in of6.fs.cat_file_calls) < len(raw6)

    vals = ds["t"].to_numpy()
    np.testing.assert_allclose(vals[0], arr0, atol=1e-1)
    np.testing.assert_allclose(vals[1], arr6, atol=1e-1)

    ds.close()
    assert closed_count == 2


def test_open_fieldlist_remote_http_fsspec_seekable_range_and_cleanup() -> None:
    blob, sidecar, expected = _build_multi_hypercube_blob()
    srv, log, lock, base_url = _serve_range_blobs(
        {
            "/multi.grib2": blob,
            "/multi.grib2.index": sidecar.encode("utf-8"),
        }
    )
    try:
        url = f"{base_url}/multi.grib2"

        # 1. Remote HTTP URL with sidecar
        with gribx.open_fieldlist(url, header_probe=False) as fl:
            assert len(fl) == 3
            with lock:
                grib_gets = [r for r in log if r["path"] == "/multi.grib2" and r["method"] == "GET"]
            assert all(r["range"] is not None for r in grib_gets)
            assert sum(r["bytes"] for r in grib_gets) < len(blob)

            sub = fl.sel(shortName="t", level=500)
            assert len(sub) == 1
            np.testing.assert_allclose(sub[0].to_numpy(), expected["t_500"], atol=1e-1)
            np.testing.assert_allclose(sub.to_numpy()[0], expected["t_500"], atol=1e-1)

            ds = sub.to_xarray()
            np.testing.assert_allclose(ds["t"].to_numpy(), expected["t_500"], atol=1e-1)
            ds.close()

        # After context manager exit, owned RemoteGribIndex is closed
        with pytest.raises(ValueError, match="closed"):
            _ = fl[0].to_numpy()

        # 2. Remote URL list
        fl_list = gribx.open_fieldlist([url, url], filter_by_keys={"shortName": "sp"})
        assert len(fl_list) == 2
        fl_list.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # 3. fsspec OpenFile with owned cleanup
    of = _FakeFsspecOpenFile(blob, path="bucket/multi.grib2", sidecar=sidecar.encode("utf-8"))
    fl_fs = gribx.open_fieldlist(of)
    assert sum(e - s for _, s, e in of.fs.cat_file_calls) < len(blob)
    np.testing.assert_allclose(fl_fs.sel(shortName="sp")[0].to_numpy(), expected["sp_0"], atol=1e-1)
    fl_fs.close()
    with pytest.raises(ValueError, match="closed"):
        _ = fl_fs[0].to_numpy()

    # 4. Seekable stream (must NOT call full-stream read())
    stream = _NoFullReadSeekable(blob)
    with gribx.open_fieldlist(stream, header_probe=True) as fl_s:
        assert len(fl_s) == 3
        assert sum(ln for _, ln in stream.read_ranges) < len(blob)
        np.testing.assert_allclose(
            fl_s.sel(shortName="t", level=850)[0].to_numpy(), expected["t_850"], atol=1e-1
        )

    # 5. ByteRangeSource + direct RemoteGribIndex via FieldList.from_grib_index
    rsrc = _TrackingRangeSource(blob)
    ridx = gribx_remote.open_remote_grib_index(rsrc, header_probe=True)
    fl_idx = gribx.FieldList.from_grib_index(ridx, source="memory://range.grib2")
    assert len(fl_idx) == 3
    assert sum(ln for _, ln in rsrc.calls) < len(blob)
    np.testing.assert_allclose(fl_idx.sel(shortName="sp")[0].to_numpy(), expected["sp_0"], atol=1e-1)
    # Caller-owned RemoteGribIndex is NOT closed by FieldList.close()
    fl_idx.close()
    assert not rsrc.closed
    ridx.close()


def test_open_mfdataset_bytesio_and_multi_url_index_url_validation() -> None:
    raw0, idx0, arr0 = _build_single_step_blob(0, 260.0)
    raw6, idx6, arr6 = _build_single_step_blob(6, 270.0)

    # 1. Single BytesIO and list of BytesIO buffers work without TypeError
    ds_single = gribx.open_mfdataset(io.BytesIO(raw0))
    try:
        np.testing.assert_allclose(ds_single["t"].to_numpy(), arr0, atol=1e-1)
    finally:
        ds_single.close()

    ds_multi_bio = gribx.open_mfdataset([io.BytesIO(raw0), io.BytesIO(raw6)], parallel=True)
    try:
        vals = ds_multi_bio["t"].to_numpy()
        assert vals.shape == (2, 32, 32)
        np.testing.assert_allclose(vals[0], arr0, atol=1e-1)
        np.testing.assert_allclose(vals[1], arr6, atol=1e-1)
    finally:
        ds_multi_bio.close()

    # 2. Multi-URL index_url rejects single string and mismatched lengths, accepts per-URL sequence
    srv, _, _, base_url = _serve_range_blobs(
        {
            "/step0.grib2": raw0,
            "/custom0.idx": idx0.encode("utf-8"),
            "/step6.grib2": raw6,
            "/custom6.idx": idx6.encode("utf-8"),
        }
    )
    try:
        urls = [f"{base_url}/step0.grib2", f"{base_url}/step6.grib2"]
        idx_urls = [f"{base_url}/custom0.idx", f"{base_url}/custom6.idx"]

        with pytest.raises(ValueError, match="single index_url"):
            gribx.open_mfdataset(urls, index_url=idx_urls[0])

        with pytest.raises(ValueError, match="length"):
            gribx.open_mfdataset(urls, index_url=[idx_urls[0]])

        ds_seq = gribx.open_mfdataset(urls, index_url=idx_urls, header_probe=False, parallel=True)
        try:
            vals_seq = ds_seq["t"].to_numpy()
            assert vals_seq.shape == (2, 32, 32)
            np.testing.assert_allclose(vals_seq[0], arr0, atol=1e-1)
            np.testing.assert_allclose(vals_seq[1], arr6, atol=1e-1)
        finally:
            ds_seq.close()

        with pytest.raises(ValueError, match="single index_url"):
            gribx.open_fieldlist(urls, index_url=idx_urls[0])

        fl_seq = gribx.open_fieldlist(urls, index_url=idx_urls, header_probe=False)
        try:
            assert len(fl_seq) == 2
            np.testing.assert_allclose(fl_seq[0].to_numpy(), arr0, atol=1e-1)
            np.testing.assert_allclose(fl_seq[1].to_numpy(), arr6, atol=1e-1)
        finally:
            fl_seq.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_open_fieldlist_remote_list_forwards_filter_by_keys_and_derived_views_do_not_close_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blob, sidecar, expected = _build_multi_hypercube_blob()
    srv, _, _, base_url = _serve_range_blobs(
        {
            "/multi.grib2": blob,
            "/multi.grib2.index": sidecar.encode("utf-8"),
        }
    )
    try:
        url = f"{base_url}/multi.grib2"

        # 1. Verify filter_by_keys is forwarded into every open_remote_grib_index call on remote lists
        seen_filters: list[Any] = []
        orig_open_remote = gribx_remote.open_remote_grib_index

        def _spy_open_remote(*args: Any, **kwargs: Any) -> Any:
            seen_filters.append(kwargs.get("filter_by_keys"))
            return orig_open_remote(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(gribx_remote, "open_remote_grib_index", _spy_open_remote)
            fl_list = gribx.open_fieldlist(
                [url, url],
                filter_by_keys={"shortName": "sp"},
                header_probe=False,
            )
        try:
            assert seen_filters == [{"shortName": "sp"}, {"shortName": "sp"}]
            assert len(fl_list) == 2
            np.testing.assert_allclose(fl_list[0].to_numpy(), expected["sp_0"], atol=1e-1)
        finally:
            fl_list.close()

        # After closing the owning list FieldList, its remote indexes are closed
        with pytest.raises(ValueError, match="closed"):
            _ = fl_list[0].to_numpy()

        # 2. Closing derived views (sel, head, slice, filter, order_by, concat_fieldlists)
        #    must NEVER close the parent FieldList's owned RemoteGribIndex.
        fl_parent = gribx.open_fieldlist(url, header_probe=False)
        try:
            sub_sel = fl_parent.sel(shortName="sp")
            sub_sel.close()
            sub_head = fl_parent.head(2)
            sub_head.close()
            sub_slice = fl_parent[:1]
            sub_slice.close()
            sub_concat = gribx.concat_fieldlists(fl_parent, sub_sel)
            sub_concat.close()

            # Parent remains fully open and readable
            np.testing.assert_allclose(
                fl_parent.sel(shortName="t", level=500)[0].to_numpy(),
                expected["t_500"],
                atol=1e-1,
            )
        finally:
            fl_parent.close()

        # Once parent closes, underlying RemoteGribIndex IS closed
        with pytest.raises(ValueError, match="closed"):
            _ = fl_parent[0].to_numpy()

        # 3. Single remote open_fieldlist(..., filter_by_keys=...) transfers ownership cleanly
        fl_filtered_owner = gribx.open_fieldlist(url, filter_by_keys={"shortName": "sp"}, header_probe=False)
        sub_of_filtered = fl_filtered_owner.head(1)
        sub_of_filtered.close()
        np.testing.assert_allclose(fl_filtered_owner[0].to_numpy(), expected["sp_0"], atol=1e-1)
        fl_filtered_owner.close()
        with pytest.raises(ValueError, match="closed"):
            _ = fl_filtered_owner[0].to_numpy()
    finally:
        srv.shutdown()
        srv.server_close()


def test_open_mfdataset_closes_remote_handles_on_base_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw0, idx0, _ = _build_single_step_blob(0, 265.0)
    raw6, idx6, _ = _build_single_step_blob(6, 275.0)
    of0 = _FakeFsspecOpenFile(raw0, path="bucket/s0.grib2", sidecar=idx0.encode("utf-8"))
    of6 = _FakeFsspecOpenFile(raw6, path="bucket/s6.grib2", sidecar=idx6.encode("utf-8"))

    opened_count = 0
    closed_count = 0
    orig_open_remote = gribx_remote.open_remote_grib_index
    orig_close = gribx_remote.RemoteGribIndex.close

    def _interrupt_on_second(*args: Any, **kwargs: Any) -> Any:
        nonlocal opened_count
        opened_count += 1
        if opened_count == 2:
            raise KeyboardInterrupt("simulated interrupt during parallel open")
        return orig_open_remote(*args, **kwargs)

    def _tracked_close(self: gribx_remote.RemoteGribIndex) -> None:
        nonlocal closed_count
        if self._source is not None:
            closed_count += 1
        orig_close(self)

    monkeypatch.setattr(gribx_remote, "open_remote_grib_index", _interrupt_on_second)
    monkeypatch.setattr(gribx_remote.RemoteGribIndex, "close", _tracked_close)

    with pytest.raises(KeyboardInterrupt, match="simulated interrupt"):
        gribx.open_mfdataset([of0, of6], parallel=True)
    assert closed_count == 1
