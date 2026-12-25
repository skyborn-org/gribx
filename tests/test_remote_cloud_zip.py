"""Tests for AWS SigV4 signing, duck-typed obstore/fsspec ByteRangeSource adapters, and remote Range ZIP probing."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import types
from typing import Any
import zipfile
import zlib

import numpy as np
import pytest

import gribx
from gribx import remote as gribx_remote

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_grib_msg(short_name: str, base_val: float, level: int = 0) -> bytes:
    ni, nj = 4, 3
    vals = np.arange(ni * nj, dtype=np.float64) * 0.5 + base_val
    meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 10.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 15.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "shortName": short_name,
        "typeOfLevel": "surface" if level == 0 else "isobaricInhPa",
        "level": level,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    return gribx.encode_grib2_message(vals, meta, packing="simple", bits_per_value=16)


class _QuietRangeServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _start_range_server(blobs: dict[str, bytes]):
    lock = threading.Lock()
    requests: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            with lock:
                requests.append({"method": "HEAD", "path": self.path, "headers": hdrs, "bytes": 0})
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
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            data = blobs.get(self.path)
            if data is None:
                with lock:
                    requests.append({"method": "GET", "path": self.path, "headers": hdrs, "bytes": 0})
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
                        {"method": "GET", "path": self.path, "headers": hdrs, "bytes": len(chunk)}
                    )
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(chunk)
                return
            with lock:
                requests.append({"method": "GET", "path": self.path, "headers": hdrs, "bytes": len(data)})
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)

    server = _QuietRangeServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, requests, lock, f"http://127.0.0.1:{server.server_address[1]}"


def _build_zip64_bytes(name: str, payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFF_FFFF
    name_b = name.encode("utf-8")
    out = bytearray()
    out += struct.pack(
        "<4sHHHHHIIIHH",
        b"PK\x03\x04",
        45,
        0,
        0,
        0,
        0,
        crc,
        len(payload),
        len(payload),
        len(name_b),
        0,
    )
    out += name_b + payload
    cd_off = len(out)
    z64_extra = struct.pack("<HHQQQ", 0x0001, 24, len(payload), len(payload), 0)
    cd = (
        struct.pack(
            "<4sHHHHHHIIIHHHHHII",
            b"PK\x01\x02",
            45,
            45,
            0,
            0,
            0,
            0,
            crc,
            0xFFFF_FFFF,
            0xFFFF_FFFF,
            len(name_b),
            len(z64_extra),
            0,
            0,
            0,
            0,
            0xFFFF_FFFF,
        )
        + name_b
        + z64_extra
    )
    out += cd
    z64_eocd_off = len(out)
    out += struct.pack(
        "<4sQHHIIQQQQ",
        b"PK\x06\x06",
        44,
        45,
        45,
        0,
        0,
        1,
        1,
        len(cd),
        cd_off,
    )
    out += struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_eocd_off, 1)
    out += struct.pack(
        "<4sHHHHIIH",
        b"PK\x05\x06",
        0,
        0,
        0xFFFF,
        0xFFFF,
        0xFFFF_FFFF,
        0xFFFF_FFFF,
        0,
    )
    return bytes(out)


def test_aws_sigv4_known_s3_and_vanilla_test_vectors() -> None:
    # Official AWS S3 SigV4 GET Object test vector (with Range: bytes=0-9).
    hdrs = gribx.sign_aws_sigv4(
        "GET",
        "https://examplebucket.s3.amazonaws.com/test.txt",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-east-1",
        service="s3",
        headers={"Range": "bytes=0-9"},
        timestamp="20130524T000000Z",
    )
    assert hdrs["Host"] == "examplebucket.s3.amazonaws.com"
    assert hdrs["X-Amz-Date"] == "20130524T000000Z"
    assert (
        hdrs["X-Amz-Content-Sha256"]
        == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert hdrs["Authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )

    # Official AWS S3 GET Bucket Lifecycle test vector (query parameter canonicalization).
    lc_hdrs = gribx.sign_aws_sigv4(
        "GET",
        "https://examplebucket.s3.amazonaws.com/?lifecycle",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        region="us-east-1",
        service="s3",
        timestamp="20130524T000000Z",
    )
    assert (
        "Signature=fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
        in lc_hdrs["Authorization"]
    )

    # Official AWS SigV4 get-vanilla test vector (non-S3 service, no x-amz-content-sha256).
    van_hdrs = gribx.sign_aws_sigv4(
        "GET",
        "https://example.amazonaws.com/",
        access_key_id="AKIDEXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
        region="us-east-1",
        service="service",
        timestamp="20150830T123600Z",
    )
    assert "X-Amz-Content-Sha256" not in van_hdrs
    assert van_hdrs["Authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
        "SignedHeaders=host;x-amz-date, "
        "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
    )

    # Session token, UNSIGNED-PAYLOAD, and automatic S3 host region detection.
    tok_hdrs = gribx.sign_aws_sigv4(
        "GET",
        "https://mybucket.s3.eu-west-1.amazonaws.com/forecast.grib2?b=2&a=1",
        access_key_id="AKIA_TEST",
        secret_access_key="SECRET_TEST",
        session_token="SESSION_TOK_123",
        unsigned_payload=True,
        timestamp="20240601T120000Z",
    )
    assert tok_hdrs["X-Amz-Security-Token"] == "SESSION_TOK_123"
    assert tok_hdrs["X-Amz-Content-Sha256"] == "UNSIGNED-PAYLOAD"
    assert "/20240601/eu-west-1/s3/aws4_request" in tok_hdrs["Authorization"]
    assert "x-amz-security-token" in tok_hdrs["Authorization"]

    with pytest.raises(ValueError, match="access_key_id"):
        gribx.sign_aws_sigv4(
            "GET",
            "https://examplebucket.s3.amazonaws.com/x",
            access_key_id="",
            secret_access_key="",
        )


def test_http_range_source_with_sigv4_and_open_remote() -> None:
    m0 = _make_grib_msg("t", 270.0)
    m1 = _make_grib_msg("u", 10.0)
    blob = m0 + m1
    idx_text = "\n".join(
        [
            json.dumps({"_offset": 0, "_length": len(m0), "param": "t"}),
            json.dumps({"_offset": len(m0), "_length": len(m1), "param": "u"}),
        ]
    ).encode("utf-8")

    server, reqs, lock, base_url = _start_range_server(
        {"/run.grib2": blob, "/run.grib2.index": idx_text}
    )
    try:
        sig_cfg = {
            "access_key_id": "AKIA_LOCAL",
            "secret_access_key": "SECRET_LOCAL",
            "region": "us-west-2",
        }
        with gribx.HttpRangeSource(f"{base_url}/run.grib2", aws_sigv4=sig_cfg) as src:
            assert isinstance(src, gribx.ByteRangeSource)
            assert src.total_len() == len(blob)
            assert src.read_range(0, 4) == b"GRIB"
            parts = src.read_ranges([(0, 4), (len(m0), 4)])
            assert parts == [b"GRIB", b"GRIB"]

        with lock:
            signed_reqs = [r for r in reqs if r["path"] == "/run.grib2"]
        assert signed_reqs
        for req in signed_reqs:
            assert req["headers"].get("authorization", "").startswith("AWS4-HMAC-SHA256 ")
            assert "/us-west-2/s3/aws4_request" in req["headers"]["authorization"]
            assert "x-amz-date" in req["headers"]
            assert "x-amz-content-sha256" in req["headers"]

        fetcher = gribx.make_sigv4_fetcher(**sig_cfg)
        ds = gribx.open_remote(
            f"{base_url}/run.grib2",
            filter_by_keys={"shortName": "t"},
            fetcher=fetcher,
        )
        assert "t" in ds.data_vars
        assert abs(float(ds["t"].values[0, 0]) - 270.0) < 1e-2
    finally:
        server.shutdown()
        server.server_close()


def test_duck_typed_obstore_and_fsspec_range_adapters() -> None:
    m0 = _make_grib_msg("t", 280.0)
    m1 = _make_grib_msg("v", -5.0)
    grib_blob = m0 + m1
    idx_text = "\n".join(
        [
            json.dumps({"_offset": 0, "_length": len(m0), "param": "t"}),
            json.dumps({"_offset": len(m0), "_length": len(m1), "param": "v"}),
        ]
    )

    # 1. Duck-typed obstore store using start/end signature.
    class _FakeObstoreEnd:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.calls: list[str] = []

        def head(self, path: str) -> dict[str, Any]:
            self.calls.append(f"head:{path}")
            return {"size": len(self._data)}

        def get_range(self, path: str, *, start: int, end: int) -> bytes:
            self.calls.append(f"get_range:{start}:{end}")
            return self._data[start:end]

        def get_ranges(self, path: str, *, starts: list[int], ends: list[int]) -> list[bytes]:
            self.calls.append(f"get_ranges:{len(starts)}")
            return [self._data[s:e] for s, e in zip(starts, ends)]

        def get(self, path: str) -> Any:
            self.calls.append(f"get:{path}")

            class _Resp:
                def __init__(self, b: bytes) -> None:
                    self._b = b

                def bytes(self) -> bytes:
                    return self._b

            return _Resp(self._data)

    # 2. Duck-typed obstore store using start/length signature.
    class _FakeObstoreLen:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def head(self, path: str) -> dict[str, Any]:
            return {"size": len(self._data)}

        def get_range(self, path: str, *, start: int, length: int) -> bytes:
            return self._data[start : start + length]

        def get_ranges(self, path: str, *, starts: list[int], lengths: list[int]) -> list[bytes]:
            return [self._data[s : s + ln] for s, ln in zip(starts, lengths)]

    ob_end = _FakeObstoreEnd(grib_blob)
    src_ob = gribx.ObstoreRangeSource(ob_end, "era5/sample.grib2")
    assert isinstance(src_ob, gribx.ByteRangeSource)
    assert src_ob.total_len() == len(grib_blob)
    assert src_ob.read_range(0, 4) == b"GRIB"
    assert src_ob.read_ranges([(0, 4), (len(m0), 4)]) == [b"GRIB", b"GRIB"]
    assert any(c.startswith("get_ranges:") for c in ob_end.calls)

    ds_ob = gribx.open_remote(
        "s3://bucket/era5/sample.grib2",
        index_text=idx_text,
        filter_by_keys={"shortName": "v"},
        fetcher=src_ob,
    )
    assert "v" in ds_ob.data_vars
    assert abs(float(ds_ob["v"].values[0, 0]) - (-5.0)) < 1e-2

    src_ob_len = gribx.ObstoreRangeSource(_FakeObstoreLen(grib_blob), "era5/sample.grib2")
    assert src_ob_len.read_range(len(m0), 4) == b"GRIB"
    assert src_ob_len.read_ranges([(0, 4), (len(m0), 4)]) == [b"GRIB", b"GRIB"]

    # 3. Duck-typed fsspec filesystem adapter (cat_file + cat_ranges + size).
    class _FakeFsspecFs:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.cat_ranges_called = False

        def size(self, path: str) -> int:
            return len(self._data)

        def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
            return self._data[start:end]

        def cat_ranges(self, paths: list[str], starts: list[int], ends: list[int]) -> list[bytes]:
            self.cat_ranges_called = True
            return [self._data[s:e] for s, e in zip(starts, ends)]

    fs_mock = _FakeFsspecFs(grib_blob)
    src_fs = gribx.FsspecRangeSource(fs_mock, "bucket/sample.grib2")
    assert isinstance(src_fs, gribx.ByteRangeSource)
    assert src_fs.total_len() == len(grib_blob)
    assert src_fs.read_range(0, 4) == b"GRIB"
    assert src_fs.read_ranges([(0, 4), (len(m0), 4)]) == [b"GRIB", b"GRIB"]
    assert fs_mock.cat_ranges_called is True

    ds_fs = gribx.open_remote(
        "gs://bucket/sample.grib2",
        index_text=idx_text,
        filter_by_keys={"shortName": "t"},
        fetcher=src_fs,
    )
    assert "t" in ds_fs.data_vars
    assert abs(float(ds_fs["t"].values[0, 0]) - 280.0) < 1e-2

    # 4. Duck-typed fsspec open seekable file-like object.
    bio = io.BytesIO(grib_blob)
    src_fh = gribx.FsspecRangeSource(bio)
    assert src_fh.total_len() == len(grib_blob)
    assert src_fh.read_range(len(m0), 4) == b"GRIB"


def test_remote_zip_range_probing_and_selective_extraction() -> None:
    g_store = _make_grib_msg("t", 275.0, level=500)
    g_deflate = _make_grib_msg("u", 12.5, level=850)
    large_unused = b"P" * (256 * 1024)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("large_padding.bin", large_unused, compress_type=zipfile.ZIP_STORED)
        zf.writestr("fields/temp_store.grib2", g_store, compress_type=zipfile.ZIP_STORED)
        zf.writestr("fields/wind_deflate.grib2", g_deflate, compress_type=zipfile.ZIP_DEFLATED)
    zip_bytes = buf.getvalue()

    zip64_bytes = _build_zip64_bytes("z64_field.grib2", g_store)

    # Corrupted CRC copy of the archive
    corrupt_zip = bytearray(zip_bytes)
    cd_idx = corrupt_zip.find(b"PK\x01\x02")
    # Find the CD entry for fields/wind_deflate.grib2 and flip its CRC byte
    deflate_cd = corrupt_zip.find(b"fields/wind_deflate.grib2", cd_idx)
    corrupt_zip[deflate_cd - 46 + 16] ^= 0xFF

    server, reqs, lock, base_url = _start_range_server(
        {
            "/bundle.zip": zip_bytes,
            "/zip64.zip": zip64_bytes,
            "/corrupt.zip": bytes(corrupt_zip),
        }
    )
    try:
        # 1. Probe Central Directory over HTTP Range without downloading the 256 KiB archive body.
        entries = gribx.probe_remote_zip(f"{base_url}/bundle.zip")
        assert [e["name"] for e in entries] == [
            "large_padding.bin",
            "fields/temp_store.grib2",
            "fields/wind_deflate.grib2",
        ]
        assert entries[1]["method"] == 0
        assert entries[2]["method"] == 8

        with lock:
            probe_bytes = sum(r["bytes"] for r in reqs if r["path"] == "/bundle.zip")
        assert probe_bytes < 8192

        # 2. Resolve exact payload offset for STORE member & verify direct sub-range bytes.
        store_off = gribx.resolve_remote_zip_entry_offset(f"{base_url}/bundle.zip", entries[1])
        assert zip_bytes[store_off : store_off + len(g_store)] == g_store

        # 3. Extract STORE and DEFLATE GRIB entries individually and decode into GribIndex.
        got_store = gribx.read_remote_zip_entry(f"{base_url}/bundle.zip", entries[1])
        assert got_store == g_store
        idx_store = gribx.GribIndex.from_bytes(got_store)
        assert idx_store.meta_one(0)["shortName"] == "t"
        assert abs(float(idx_store.decode_one(0)[0]) - 275.0) < 1e-2

        got_deflate = gribx.read_remote_zip_entry(
            f"{base_url}/bundle.zip", "fields/wind_deflate.grib2"
        )
        assert got_deflate == g_deflate
        idx_def = gribx.GribIndex.from_bytes(got_deflate)
        assert idx_def.meta_one(0)["shortName"] == "u"
        assert abs(float(idx_def.decode_one(0)[0]) - 12.5) < 1e-2

        # Total HTTP bytes transferred across probe + both GRIB entries must stay << 256 KiB archive size.
        with lock:
            total_transferred = sum(r["bytes"] for r in reqs if r["path"] == "/bundle.zip")
        assert total_transferred < 24 * 1024
        assert total_transferred < len(zip_bytes) // 8

        # 4. Zip64 central directory probe + read over Range HTTP.
        z64_entries = gribx.probe_remote_zip(f"{base_url}/zip64.zip")
        assert len(z64_entries) == 1
        assert z64_entries[0]["name"] == "z64_field.grib2"
        assert gribx.read_remote_zip_entry(f"{base_url}/zip64.zip", z64_entries[0]) == g_store

        # 5. CRC32 mismatch on remote DEFLATE entry raises ValueError.
        bad_entries = gribx.probe_remote_zip(f"{base_url}/corrupt.zip")
        with pytest.raises(ValueError, match="CRC32"):
            gribx.read_remote_zip_entry(f"{base_url}/corrupt.zip", bad_entries[2])

        # 6. Works identically over duck-typed ObstoreRangeSource & FsspecRangeSource.
        src_fh = gribx.FsspecRangeSource(io.BytesIO(zip_bytes))
        fh_entries = gribx.probe_remote_zip(src_fh)
        assert len(fh_entries) == 3
        assert gribx.read_remote_zip_entry(src_fh, fh_entries[2]) == g_deflate

        # 7. Arbitrary Mapping (e.g. MappingProxyType) is accepted as ZIP entry descriptor.
        ro_entry = types.MappingProxyType(fh_entries[1])
        assert gribx.resolve_remote_zip_entry_offset(src_fh, ro_entry) == store_off
        assert gribx.read_remote_zip_entry(src_fh, ro_entry) == g_store
    finally:
        server.shutdown()
        server.server_close()


def test_aws_sigv4_query_plus_uri_encoding_and_header_dedup() -> None:
    # Query canonicalization preserves literal '+' as '%2B' rather than decoding to space.
    assert (
        gribx_remote._canonical_query("versionId=a+b&k=1%202&flag")
        == "flag=&k=1%202&versionId=a%2Bb"
    )
    # S3 URI canonicalization preserves '%2F' inside object-key segments.
    assert (
        gribx_remote._canonical_uri("/bucket/a%2Fb+c d", service="s3")
        == "/bucket/a%2Fb%2Bc%20d"
    )
    # Non-S3 URI canonicalization collapses leading '//', normalizes segments, and double-encodes.
    assert (
        gribx_remote._canonical_uri("//foo/bar/../baz qux", service="sts")
        == "/foo/baz%2520qux"
    )
    assert (
        gribx_remote._canonical_uri("/documents and settings/", service="service")
        == "/documents%2520and%2520settings/"
    )

    # Case-insensitive header deduplication avoids duplicate X-Amz-* / Host keys.
    hdrs = gribx.sign_aws_sigv4(
        "GET",
        "https://examplebucket.s3.amazonaws.com/test.txt?versionId=a+b",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        session_token="TOK_NEW",
        region="us-east-1",
        service="s3",
        headers={
            "host": "examplebucket.s3.amazonaws.com",
            "x-amz-date": "20000101T000000Z",
            "x-amz-content-sha256": "stale",
            "x-amz-security-token": "TOK_OLD",
            "Range": "bytes=0-3",
        },
        timestamp="20130524T000000Z",
    )
    lower_keys = [k.lower() for k in hdrs]
    assert len(lower_keys) == len(set(lower_keys))
    assert hdrs["X-Amz-Date"] == "20130524T000000Z"
    assert hdrs["X-Amz-Security-Token"] == "TOK_NEW"
    assert hdrs["X-Amz-Content-Sha256"] != "stale"
    assert hdrs["Range"] == "bytes=0-3"


def test_http_range_source_head_without_content_length_falls_back_to_range_get() -> None:
    payload = _make_grib_msg("t", 265.0)
    seen_methods: list[str] = []

    class _NoContentLengthHeadHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:
            seen_methods.append("HEAD")
            self.send_response(200)
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self) -> None:
            seen_methods.append("GET")
            rng = self.headers.get("Range")
            if rng == "bytes=0-0":
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 0-0/{len(payload)}")
                self.send_header("Content-Length", "1")
                self.end_headers()
                self.wfile.write(payload[:1])
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = _QuietRangeServer(("127.0.0.1", 0), _NoContentLengthHeadHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/item.grib2"
        with gribx.HttpRangeSource(url) as src:
            assert src.total_len() == len(payload)
            assert seen_methods == ["HEAD", "GET"]
    finally:
        server.shutdown()
        server.server_close()


def test_range_sources_zero_length_and_negative_spans() -> None:
    blob = _make_grib_msg("t", 270.0)
    server, reqs, lock, base_url = _start_range_server({"/sample.grib2": blob})
    try:
        with gribx.HttpRangeSource(f"{base_url}/sample.grib2") as http_src:
            assert http_src.read_ranges([(5, 0), (0, 0)]) == [b"", b""]
            with lock:
                assert len(reqs) == 0
            assert http_src.read_ranges([(8, 0), (0, 4), (12, 0)]) == [b"", b"GRIB", b""]
            with pytest.raises(ValueError, match="non-negative"):
                http_src.read_ranges([(-1, 4)])
            with pytest.raises(ValueError, match="non-negative"):
                http_src.read_ranges([(0, -2)])
    finally:
        server.shutdown()
        server.server_close()

    class _StrictObstore:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.batch_calls: list[tuple[list[int], list[int]]] = []

        def get_ranges(self, path: str, *, starts: list[int], ends: list[int]) -> list[bytes]:
            for s, e in zip(starts, ends):
                assert e > s, "zero-length span must not reach obstore.get_ranges"
            self.batch_calls.append((starts, ends))
            return [self._data[s:e] for s, e in zip(starts, ends)]

    ob = _StrictObstore(blob)
    src_ob = gribx.ObstoreRangeSource(ob, "sample.grib2")
    assert src_ob.read_ranges([(4, 0)]) == [b""]
    assert ob.batch_calls == []
    assert src_ob.read_ranges([(3, 0), (0, 4), (7, 0)]) == [b"", b"GRIB", b""]
    assert ob.batch_calls == [([0], [4])]
    with pytest.raises(ValueError, match="non-negative"):
        src_ob.read_ranges([(-1, 2)])
    with pytest.raises(ValueError, match="non-negative"):
        src_ob.read_ranges([(0, -1)])

    class _StrictFsspec:
        def __init__(self, data: bytes) -> None:
            self._data = data
            self.batch_calls: list[tuple[list[int], list[int]]] = []

        def cat_ranges(
            self, paths: list[str], starts: list[int], ends: list[int]
        ) -> list[bytes]:
            for s, e in zip(starts, ends):
                assert e > s, "zero-length span must not reach fsspec.cat_ranges"
            self.batch_calls.append((starts, ends))
            return [self._data[s:e] for s, e in zip(starts, ends)]

    fs = _StrictFsspec(blob)
    src_fs = gribx.FsspecRangeSource(fs, "sample.grib2")
    assert src_fs.read_ranges([(0, 0), (2, 0)]) == [b"", b""]
    assert fs.batch_calls == []
    assert src_fs.read_ranges([(0, 4), (1, 0)]) == [b"GRIB", b""]
    assert fs.batch_calls == [([0], [4])]
    with pytest.raises(ValueError, match="non-negative"):
        src_fs.read_ranges([(-2, 4)])
    with pytest.raises(ValueError, match="non-negative"):
        src_fs.read_ranges([(0, -3)])


def test_remote_zip_malformed_bounds_and_deflate_cap_rejection() -> None:
    payload = _make_grib_msg("t", 272.0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a.grib2", payload, compress_type=zipfile.ZIP_DEFLATED)
    raw_zip = bytearray(buf.getvalue())

    # 1. Oversized LFH extra_len pushing payload past EOF must fail on resolve.
    bad_lfh = bytearray(raw_zip)
    struct.pack_into("<H", bad_lfh, 28, 0xFFFF)
    src_bad_lfh = gribx.FsspecRangeSource(io.BytesIO(bytes(bad_lfh)))
    entries = gribx.probe_remote_zip(src_bad_lfh)
    with pytest.raises(ValueError, match="extends past end of archive"):
        gribx.resolve_remote_zip_entry_offset(src_bad_lfh, entries[0])

    # 2. Crafted DEFLATE entry claiming huge compressed_size > max_bytes must fail before payload read.
    reads: list[tuple[int, int]] = []

    class _CountingSrc:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def total_len(self) -> int:
            return len(self._data)

        def read_range(self, offset: int, length: int) -> bytes:
            reads.append((offset, length))
            return self._data[offset : offset + length]

        def read_ranges(self, ranges: Any) -> list[bytes]:
            return [self.read_range(o, ln) for o, ln in ranges]

    src_cap = _CountingSrc(bytes(raw_zip))
    good_entries = gribx.probe_remote_zip(src_cap)
    reads.clear()
    fake_entry = dict(good_entries[0])
    fake_entry["compressed_size"] = 10_000_000
    fake_entry["uncompressed_size"] = 16
    with pytest.raises(ValueError, match="compressed size"):
        gribx.read_remote_zip_entry(src_cap, fake_entry, max_bytes=128)
    assert reads == []


def test_cloud_adapters_lazy_imports_and_exports() -> None:
    expected = {
        "ByteRangeSource",
        "FsspecRangeSource",
        "HttpRangeSource",
        "ObstoreRangeSource",
        "make_sigv4_fetcher",
        "probe_remote_zip",
        "read_remote_zip_entry",
        "resolve_remote_zip_entry_offset",
        "sign_aws_sigv4",
    }
    assert expected <= set(gribx.__all__)
    assert expected <= set(gribx_remote.__all__)

    code = """
import sys
import gribx
from gribx import (
    FsspecRangeSource,
    HttpRangeSource,
    ObstoreRangeSource,
    probe_remote_zip,
    sign_aws_sigv4,
)
assert callable(sign_aws_sigv4)
assert callable(probe_remote_zip)
assert ObstoreRangeSource is not None
assert FsspecRangeSource is not None
assert HttpRangeSource is not None
for mod in ("numpy", "xarray", "boto3", "obstore", "fsspec", "pyarrow", "polars"):
    assert mod not in sys.modules, f"unexpected eager import: {mod}"
"""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{_REPO_ROOT / 'src'}{os.pathsep}{existing_pp}"
        if existing_pp
        else str(_REPO_ROOT / "src")
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
