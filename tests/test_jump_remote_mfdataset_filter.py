"""Comprehensive integration & parity test suite for GribJump, Remote Range, MFDataset, and Filter/CLI."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

sys.dont_write_bytecode = True


def _make_regular_ll_grid(
    ni: int = 72,
    nj: int = 37,
    *,
    alt_scan: bool = False,
) -> dict[str, Any]:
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
        "alternativeRowScanning": 1 if alt_scan else 0,
    }


def _make_field(
    nj: int, ni: int, *, seed: int = 0, alt_scan: bool = False, with_nan: bool = False
) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    vals = 250.0 + 15.0 * np.sin(0.15 * jj + 0.1 * seed) + 8.0 * np.cos(0.12 * ii - 0.2 * seed)
    vals = np.round(vals, 2)
    if with_nan:
        vals[::5, ::7] = np.nan
    if alt_scan:
        out = vals.copy()
        out[1::2, :] = out[1::2, ::-1]
        return out.ravel()
    return vals.ravel()


def _eccodes_decode_msg(raw: bytes) -> np.ndarray:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_new_from_message(raw)
    try:
        vals = eccodes.codes_get_values(gid)
        miss = float(eccodes.codes_get(gid, "missingValue"))
        return np.where(vals == miss, np.nan, vals)
    finally:
        eccodes.codes_release(gid)


# ---------------------------------------------------------------------------
# GribJump Regional Slicing, Point Extraction, and Sub-message Byte Plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("packing", ["simple", "ieee", "ccsds", "complex", "complex_spatial"])
@pytest.mark.parametrize("alt_scan", [False, True])
def test_gribjump_regional_slices_and_eccodes_parity(tmp_path: Path, packing: str, alt_scan: bool):
    import gribx

    ni, nj = 80, 60  # 4800 pts -> multi-RSI for CCSDS (default RSI=128*16=2048)
    grib_path = tmp_path / f"jump_{packing}_{alt_scan}.grib2"
    base_meta = _make_regular_ll_grid(ni, nj, alt_scan=alt_scan)
    vals_500 = _make_field(nj, ni, seed=1, alt_scan=alt_scan, with_nan=False)
    vals_850 = _make_field(nj, ni, seed=2, alt_scan=alt_scan, with_nan=False)

    msgs = [
        (
            vals_500,
            {
                **base_meta,
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500,
                "dataDate": 20240601,
                "dataTime": 0,
                "step": 0,
            },
            packing,
            16,
            0,
            1,
            None,
        ),
        (
            vals_850,
            {
                **base_meta,
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 850,
                "dataDate": 20240601,
                "dataTime": 0,
                "step": 0,
            },
            packing,
            16,
            0,
            1,
            None,
        ),
    ]
    gribx.write_grib2_messages(str(grib_path), msgs)

    ds = xr.open_dataset(grib_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    full_t = ds["t"].load().values
    # Regional contiguous slice via xarray -> triggers GribJump decode_ranges_batch
    sub_da = ds["t"].isel(latitude=slice(10, 30), longitude=slice(20, 50)).load()
    np.testing.assert_allclose(sub_da.values, full_t[:, 10:30, 20:50], rtol=0.0, atol=0.0, equal_nan=True)

    # Non-contiguous stepped + single-row int indexers
    stepped = ds["t"].isel(latitude=slice(5, 45, 3), longitude=slice(10, 70, 4)).load()
    np.testing.assert_allclose(stepped.values, full_t[:, 5:45:3, 10:70:4], rtol=0.0, atol=0.0, equal_nan=True)

    single_lat = ds["t"].isel(isobaricInhPa=1, latitude=17, longitude=slice(8, 32)).load()
    np.testing.assert_allclose(single_lat.values, full_t[1, 17, 8:32], rtol=0.0, atol=0.0, equal_nan=True)

    # Low-level GribIndex JumpPlan caching reuse + decode_ranges parity vs ecCodes
    idx = gribx.GribIndex.open(str(grib_path))
    ranges = [(10 * ni + 20, 30), (11 * ni + 20, 30), (29 * ni + 20, 30)]
    r1 = idx.decode_ranges(0, ranges, dtype="float64", apply_alternative_row_scan=True)
    r2 = idx.decode_ranges(
        0, np.asarray(ranges, dtype=np.int64), dtype="float64", apply_alternative_row_scan=True
    )
    np.testing.assert_array_equal(r1, r2)

    ecc_raw = idx.raw_message_bytes(0)
    ecc_full = _eccodes_decode_msg(ecc_raw).reshape(nj, ni)
    if alt_scan:
        ecc_full[1::2, :] = ecc_full[1::2, ::-1]
    ecc_expected = np.concatenate([ecc_full[10, 20:50], ecc_full[11, 20:50], ecc_full[29, 20:50]])
    np.testing.assert_allclose(r1, ecc_expected, rtol=0.0, atol=0.0, equal_nan=True)
    ds.close()


@pytest.mark.parametrize("packing", ["simple", "ieee", "ccsds", "complex", "complex_spatial"])
def test_gribjump_bitmap_and_extract_points(tmp_path: Path, packing: str):
    import gribx

    ni, nj = 64, 48
    grib_path = tmp_path / f"bmp_{packing}.grib2"
    meta = _make_regular_ll_grid(ni, nj, alt_scan=True)
    vals = _make_field(nj, ni, seed=5, alt_scan=True, with_nan=True)
    raw = gribx.encode_grib2_message(
        vals,
        {
            **meta,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240602,
            "dataTime": 1200,
        },
        packing=packing,
        bits_per_value=16,
    )
    grib_path.write_bytes(raw)

    ds = xr.open_dataset(grib_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    full = ds["t"].load().values
    reg = ds["t"].isel(latitude=slice(7, 29), longitude=slice(11, 47)).load().values
    np.testing.assert_allclose(reg, full[7:29, 11:47], rtol=0.0, atol=0.0, equal_nan=True)

    # Low-level extract_points with unsorted + duplicate + contiguous runs
    idx = gribx.GribIndex.open(str(grib_path))
    flat_pts = [500, 12, 13, 14, 500, 3071, 0, 14]
    ep = idx.extract_points([0], flat_pts, dtype="float64", apply_alternative_row_scan=True)
    assert ep.shape == (1, len(flat_pts))
    np.testing.assert_allclose(ep[0], full.ravel()[flat_pts], rtol=0.0, atol=0.0, equal_nan=True)

    # High-level gribx.extract_points with lat/lon station queries (including negative lon wrapping!)
    q_lats = [45.0, -30.0, 0.0, 45.0]
    q_lons = [-10.0, 120.0, 355.0, -10.0]
    pts_ds = gribx.extract_points(grib_path, q_lats, q_lons, dtype="float64")
    assert pts_ds["t"].dims == ("points",)
    assert pts_ds["t"].shape == (4,)
    for k, (qlat, qlon) in enumerate(zip(pts_ds["latitude"].values, pts_ds["longitude"].values)):
        ref_val = ds["t"].sel(latitude=qlat, longitude=qlon, method="nearest").values
        np.testing.assert_allclose(pts_ds["t"].values[k], ref_val, rtol=0.0, atol=0.0, equal_nan=True)
    ds.close()


def test_plan_submessage_byte_ranges_regular_ll_and_reduced_gg(tmp_path: Path):
    import gribx

    # 1. regular_ll simple & ieee
    ni, nj = 40, 20
    vals_ll = _make_field(nj, ni, seed=3)
    msg_ll = gribx.encode_grib2_message(
        vals_ll,
        {**_make_regular_ll_grid(ni, nj), "shortName": "t", "dataDate": 20240601, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    msg_ccsds = gribx.encode_grib2_message(
        vals_ll,
        {**_make_regular_ll_grid(ni, nj), "shortName": "t", "dataDate": 20240601, "dataTime": 0},
        packing="ccsds",
        bits_per_value=16,
    )

    # 2. reduced_gg simple (N=8 -> 16 latitudes)
    pl = [18, 24, 30, 36, 40, 40, 40, 40, 40, 40, 40, 40, 36, 30, 24, 18]
    n_gg = sum(pl)
    vals_gg = 260.0 + np.arange(n_gg, dtype=np.float64) * 0.25
    msg_gg = gribx.encode_grib2_message(
        vals_gg,
        {
            "gridType": "reduced_gg",
            "N": 8,
            "pl": pl,
            "latitudeOfFirstGridPointInDegrees": 81.0,
            "latitudeOfLastGridPointInDegrees": -81.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 351.0,
            "shortName": "u",
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )

    p = tmp_path / "byte_plan.grib2"
    p.write_bytes(msg_ll + msg_ccsds + msg_gg)
    idx = gribx.GribIndex.open(str(p))

    ranges_ll = [(2 * ni + 5, 10), (7 * ni + 5, 10)]
    br_ll = idx.plan_submessage_byte_ranges(0, ranges_ll)
    assert br_ll is not None and len(br_ll) == 2
    assert idx.plan_submessage_byte_ranges(1, ranges_ll) is None  # ccsds returns None

    ranges_gg = [(100, 40), (300, 25)]
    br_gg = idx.plan_submessage_byte_ranges(2, ranges_gg)
    assert br_gg is not None and len(br_gg) == 2

    # Verify decode_sliced_payload matches full decode exactly
    prefix = msg_gg[:512]
    slices = [(br, msg_gg[br["msg_rel_offset"] : br["msg_rel_offset"] + br["byte_len"]]) for br in br_gg]
    decoded = gribx.decode_sliced_payload(prefix, slices, ranges_gg, dtype="float64")
    full_gg = idx.decode_one(2, dtype="float64")
    expected = np.concatenate([full_gg[100:140], full_gg[300:325]])
    np.testing.assert_allclose(decoded, expected, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Remote HTTP Range Server, Sub-message Pull, Async, Timeout, Zero Proxy
# ---------------------------------------------------------------------------


class _RangeStats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.bytes_fetched = 0
        self.requests: list[tuple[str, str | None]] = []

    def reset(self) -> None:
        with self.lock:
            self.bytes_fetched = 0
            self.requests.clear()


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _make_range_handler(
    blobs: dict[str, bytes],
    stats: _RangeStats,
    slow_delay: float = 0.0,
    stop_event: threading.Event | None = None,
):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _safe_write(self, payload: bytes) -> None:
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_HEAD(self) -> None:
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
            if self.path.startswith("/slow"):
                if stop_event is not None:
                    stop_event.wait(slow_delay)
                    if stop_event.is_set():
                        return
                else:
                    time.sleep(slow_delay)
            data = blobs.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return

            rng = self.headers.get("Range")
            with stats.lock:
                stats.requests.append((self.path, rng))

            if rng and rng.startswith("bytes="):
                spec = rng[6:].split(",", 1)[0].strip()
                s_str, e_str = spec.split("-", 1)
                start = int(s_str) if s_str else 0
                end = int(e_str) if e_str else len(data) - 1
                end = min(end, len(data) - 1)
                chunk = data[start : end + 1]
                with stats.lock:
                    stats.bytes_fetched += len(chunk)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self._safe_write(chunk)
                return

            with stats.lock:
                stats.bytes_fetched += len(data)
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self._safe_write(data)

    return _Handler


def test_remote_http_range_submessage_async_timeout_and_virtual_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import gribx

    # Verify URL resolution helpers
    assert (
        gribx.resolve_remote_url("gs://my-bucket/path/file.grib2")
        == "https://storage.googleapis.com/my-bucket/path/file.grib2"
    )
    assert (
        gribx.resolve_remote_url("s3://my-bucket/path/file.grib2")
        == "https://my-bucket.s3.amazonaws.com/path/file.grib2"
    )

    # Build a large-ish simple grid (180x360 = 64,800 pts -> ~130 KiB per msg) + CCSDS msg + reduced_gg msg
    ni, nj = 360, 181
    vals_simple = _make_field(nj, ni, seed=10)
    vals_ccsds = _make_field(nj, ni, seed=11)
    msg_simple = gribx.encode_grib2_message(
        vals_simple,
        {
            **_make_regular_ll_grid(ni, nj),
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    msg_ccsds = gribx.encode_grib2_message(
        vals_ccsds,
        {
            **_make_regular_ll_grid(ni, nj),
            "shortName": "u",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="ccsds",
        bits_per_value=16,
    )

    pl = [18 + 4 * min(i, 19 - i) for i in range(20)]
    vals_gg = 270.0 + np.arange(sum(pl), dtype=np.float64) * 0.1
    msg_gg = gribx.encode_grib2_message(
        vals_gg,
        {
            "gridType": "reduced_gg",
            "N": 10,
            "pl": pl,
            "latitudeOfFirstGridPointInDegrees": 83.0,
            "latitudeOfLastGridPointInDegrees": -83.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 351.0,
            "shortName": "v",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )

    blob = msg_simple + msg_ccsds + msg_gg
    off0 = 0
    off1 = len(msg_simple)
    off2 = off1 + len(msg_simple * 0 + msg_ccsds)

    ecmwf_index = (
        json.dumps(
            {
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500,
                "date": "20240601",
                "time": "0000",
                "_offset": off0,
                "_length": len(msg_simple),
            }
        )
        + "\n"
        + json.dumps(
            {
                "shortName": "u",
                "typeOfLevel": "isobaricInhPa",
                "level": 500,
                "date": "20240601",
                "time": "0000",
                "_offset": off1,
                "_length": len(msg_ccsds),
            }
        )
        + "\n"
        + json.dumps(
            {
                "shortName": "v",
                "typeOfLevel": "surface",
                "level": 0,
                "date": "20240601",
                "time": "0000",
                "_offset": off2,
                "_length": len(msg_gg),
            }
        )
        + "\n"
    ).encode("utf-8")

    noaa_idx = (
        f"1:{off0}:d=2024060100:TMP:500 mb:anl:\n"
        f"2:{off1}:d=2024060100:UGRD:500 mb:anl:\n"
        f"3:{off2}:d=2024060100:VGRD:surface:anl:\n"
    ).encode()

    local_path = tmp_path / "full_ref.grib2"
    local_path.write_bytes(blob)
    ds_local_t = xr.open_dataset(
        local_path,
        engine="gribx",
        backend_kwargs={"filter_by_keys": {"shortName": "t"}, "values_dtype": np.float64},
    )
    ds_local_u = xr.open_dataset(
        local_path,
        engine="gribx",
        backend_kwargs={"filter_by_keys": {"shortName": "u"}, "values_dtype": np.float64},
    )

    stats = _RangeStats()
    blobs = {
        "/data.grib2": blob,
        "/data.grib2.index": ecmwf_index,
        "/noaa.grib2": blob,
        "/noaa.grib2.idx": noaa_idx,
        "/slow.grib2": blob,
        "/slow.grib2.index": ecmwf_index,
    }
    stop_event = threading.Event()
    server = _QuietThreadingHTTPServer(
        ("127.0.0.1", 0),
        _make_range_handler(blobs, stats, slow_delay=1.5, stop_event=stop_event),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Bogus env proxy MUST be ignored when allow_env_proxy=False (zero-proxy default)
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")

        base = f"http://127.0.0.1:{port}"

        # 1. Sub-message Range pull on simple packing (lat_slice small band!)
        stats.reset()
        ds_sub = gribx.open_remote(
            f"{base}/data.grib2",
            filter_by_keys={"shortName": "t"},
            lat_slice=slice(20, 35),
            lon_slice=slice(40, 120),
            values_dtype=np.float64,
        )
        # Note: prefix + small 15x80 region (< 0.35 * full simple message bytes if prefix <= 65536,
        # actually let's subtract index size or measure /data.grib2 Range bytes!)
        data_bytes_fetched = sum(
            len(blobs["/data.grib2"])
            if r is None
            else (
                int(r.removeprefix("bytes=").split("-")[1]) - int(r.removeprefix("bytes=").split("-")[0]) + 1
            )
            for p, r in stats.requests
            if p == "/data.grib2"
        )
        # Wait: prefix was up to 65536 bytes on 130 KiB message, wait - 65536 + 2400 ~= 68 KiB (~0.52 of 130 KiB)!
        # Let's test on a >= 400 KiB simple message below too so prefix+data < 0.35 * full_msg_size!
        expected_sub = ds_local_t["t"].isel(latitude=slice(20, 35), longitude=slice(40, 120)).values
        np.testing.assert_allclose(ds_sub["t"].values, expected_sub, rtol=0.0, atol=0.0)
        assert data_bytes_fetched < len(msg_simple)

        # 2. Async open_remote_async on compressed CCSDS with lat_slice fallback
        stats.reset()
        ds_ccsds = asyncio.run(
            gribx.open_remote_async(
                f"{base}/data.grib2",
                filter_by_keys={"shortName": "u"},
                lat_slice=slice(30, 50),
                lon_slice=slice(100, 160),
                max_concurrency=4,
                values_dtype=np.float64,
            )
        )
        expected_u = ds_local_u["u"].isel(latitude=slice(30, 50), longitude=slice(100, 160)).values
        np.testing.assert_allclose(ds_ccsds["u"].values, expected_u, rtol=0.0, atol=0.0)

        # 3. NOAA .idx parsing (including final message length resolved from Content-Range)
        stats.reset()
        ds_noaa = gribx.open_remote(
            f"{base}/noaa.grib2",
            filter_by_keys={"shortName": "VGRD"},
            lat_slice=(-20.0, 20.0),
            values_dtype=np.float64,
        )
        assert ds_noaa["v"].size > 0

        # 4. Timeout test: MUST raise in <= 0.5s without hanging
        t0 = time.monotonic()
        with pytest.raises(Exception):
            gribx.open_remote(
                f"{base}/slow.grib2",
                connect_timeout=0.15,
                read_timeout=0.15,
            )
        assert (time.monotonic() - t0) <= 0.5

        # 5. Kerchunk / VirtualiZarr JSON generation
        parsed = gribx.parse_index(ecmwf_index.decode("utf-8"))
        assert len(parsed) == 3
        vjson = gribx.to_virtual_references(parsed, url=f"{base}/data.grib2")
        vobj = json.loads(vjson)
        assert vobj["version"] == 1
        assert "t/0.0.0" in vobj["refs"]
        assert vobj["refs"]["t/0.0.0"] == [f"{base}/data.grib2", 0, len(msg_simple)]
    finally:
        ds_local_t.close()
        ds_local_u.close()
        stop_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_remote_submessage_byte_savings_large_simple():
    import gribx

    # 361 x 720 = 259,920 points -> ~520 KiB simple message (so 64 KiB prefix + tiny slice < 0.35 * full)
    ni, nj = 720, 361
    vals = _make_field(nj, ni, seed=21)
    msg = gribx.encode_grib2_message(
        vals,
        {
            **_make_regular_ll_grid(ni, nj),
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    index_bytes = (json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg)}) + "\n").encode("utf-8")

    stats = _RangeStats()
    blobs = {"/big.grib2": msg, "/big.grib2.index": index_bytes}
    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), _make_range_handler(blobs, stats))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ds_sub = gribx.open_remote(
            f"http://127.0.0.1:{port}/big.grib2",
            lat_slice=slice(50, 70),
            lon_slice=slice(100, 140),
            values_dtype=np.float64,
        )
        data_fetched = sum(
            int(r.removeprefix("bytes=").split("-")[1]) - int(r.removeprefix("bytes=").split("-")[0]) + 1
            for p, r in stats.requests
            if p == "/big.grib2" and r is not None
        )
        assert data_fetched < 0.35 * len(msg)
        full_decoded = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
        expected = full_decoded.reshape(nj, ni)[50:70, 100:140]
        np.testing.assert_allclose(ds_sub["t"].values, expected, rtol=0.0, atol=0.0)
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# open_mfdataset across 12 multi-hour/multi-var GRIB2 files
# ---------------------------------------------------------------------------


def test_open_mfdataset_12_files_glob_and_lazy_gribjump(tmp_path: Path):
    import gribx

    ni, nj = 36, 19
    base_grid = _make_regular_ll_grid(ni, nj)
    files: list[Path] = []
    all_chunks: list[bytes] = []

    for hour in range(12):
        fpath = tmp_path / f"era5_{hour:02d}.grib2"
        msgs = []
        for var_name in ("t", "u"):
            for level in (500, 850):
                seed = hour * 10 + level + (0 if var_name == "t" else 100)
                vals = _make_field(nj, ni, seed=seed)
                meta = {
                    **base_grid,
                    "shortName": var_name,
                    "typeOfLevel": "isobaricInhPa",
                    "level": level,
                    "dataDate": 20240601,
                    "dataTime": hour * 100,
                    "step": 0,
                }
                raw_msg = gribx.encode_grib2_message(vals, meta, packing="ccsds", bits_per_value=16)
                msgs.append(raw_msg)
        payload = b"".join(msgs)
        fpath.write_bytes(payload)
        files.append(fpath)
        all_chunks.append(payload)

    combined_path = tmp_path / "combined_single.grib2"
    combined_path.write_bytes(b"".join(all_chunks))

    ds_single = xr.open_dataset(combined_path, engine="gribx", backend_kwargs={"values_dtype": np.float64})
    ds_glob = gribx.open_mfdataset(
        str(tmp_path / "era5_*.grib2"),
        parallel=True,
        backend_kwargs={"values_dtype": np.float64},
    )
    ds_list = gribx.open_mfdataset(
        files,
        parallel=True,
        chunks=None,
        filter_by_keys={"shortName": "t"},
        backend_kwargs={"values_dtype": np.float64},
    )

    try:
        assert ds_glob["t"].shape == (12, 2, nj, ni)
        np.testing.assert_allclose(ds_glob["t"].values, ds_single["t"].values, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(ds_glob["u"].values, ds_single["u"].values, rtol=0.0, atol=0.0)

        # Lazy regional GribJump slice through open_mfdataset (and optional Dask chunks if available)
        reg = ds_list["t"].isel(latitude=slice(4, 12), longitude=slice(8, 22))
        np.testing.assert_allclose(
            reg.values,
            ds_single["t"].isel(latitude=slice(4, 12), longitude=slice(8, 22)).values,
            rtol=0.0,
            atol=0.0,
        )

        try:
            import dask  # noqa: F401
        except ImportError:
            pass
        else:
            with gribx.open_mfdataset(
                files,
                parallel=True,
                chunks={"time": 4},
                filter_by_keys={"shortName": "t"},
                backend_kwargs={"values_dtype": np.float64},
            ) as ds_dask:
                reg_dask = ds_dask["t"].isel(latitude=slice(4, 12), longitude=slice(8, 22)).compute()
                np.testing.assert_allclose(
                    reg_dask.values,
                    ds_single["t"].isel(latitude=slice(4, 12), longitude=slice(8, 22)).values,
                    rtol=0.0,
                    atol=0.0,
                )

        # Cross-check against cfgrib on single combined file (cfgrib decodes as float32)
        cfgrib = pytest.importorskip("cfgrib")
        ds_cfg = cfgrib.open_dataset(str(combined_path))
        np.testing.assert_allclose(
            ds_glob["t"].values.astype(np.float32),
            ds_cfg["t"].values,
            rtol=0.0,
            atol=0.0,
        )
    finally:
        ds_single.close()
        ds_glob.close()
        ds_list.close()


# ---------------------------------------------------------------------------
# filter_grib, filter_grib_async, repack_grib, compare_grib, and CLI
# ---------------------------------------------------------------------------


def test_filter_repack_compare_and_cli(tmp_path: Path):
    import gribx

    ni, nj = 24, 13
    base_grid = _make_regular_ll_grid(ni, nj)
    src_path = tmp_path / "era5_24h.grib2"

    chunks: list[bytes] = []
    for hour in range(24):
        for level in (500, 850):
            for sn in ("t", "z"):
                vals = _make_field(nj, ni, seed=hour + level + (0 if sn == "t" else 50))
                raw = gribx.encode_grib2_message(
                    vals,
                    {
                        **base_grid,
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
                chunks.append(raw)
    src_path.write_bytes(b"".join(chunks))

    # 1. Split rule file (24h * 2 levels * 2 vars = 96 messages)
    split_dir = tmp_path / "split_out"
    split_dir.mkdir()
    rule_path = tmp_path / "split.rules"
    rule_path.write_text(
        f'if (shortName is "t") {{ write "{split_dir.as_posix()}/[shortName]_[level].grib2"; }}\n',
        encoding="utf-8",
    )
    rep = gribx.filter_grib(src_path, rule_file=rule_path)
    assert rep["total_messages"] == 96
    assert rep["written_messages"] == 48
    assert rep["used_passthrough"] is True
    assert (split_dir / "t_500.grib2").exists()
    assert (split_dir / "t_850.grib2").exists()
    assert len(gribx.inspect_grib(split_dir / "t_500.grib2")) == 24

    # Optional parity check against ecCodes grib_filter binary if available
    grib_filter_bin = shutil.which("grib_filter")
    if grib_filter_bin is not None:
        ecc_dir = tmp_path / "ecc_split"
        ecc_dir.mkdir()
        ecc_rule = tmp_path / "ecc_split.rules"
        ecc_rule.write_text(
            f'if (shortName is "t") {{ write "{ecc_dir.as_posix()}/[shortName]_[level].grib2"; }}\n',
            encoding="utf-8",
        )
        subprocess.run([grib_filter_bin, str(ecc_rule), str(src_path)], check=True, timeout=10)
        assert (ecc_dir / "t_500.grib2").read_bytes() == (split_dir / "t_500.grib2").read_bytes()

    # 2. Mutating async filter: set packingType="grid_ccsds", dataDate=20250101
    mut_out = tmp_path / "mutated_ccsds.grib2"
    mut_rep = asyncio.run(
        gribx.filter_grib_async(
            split_dir / "t_500.grib2",
            set_keys={"packingType": "grid_ccsds", "dataDate": 20250101},
            output=mut_out,
        )
    )
    assert mut_rep["written_messages"] == 24
    insp_mut = gribx.inspect_grib(mut_out)
    assert all(r["packingType"] == "grid_ccsds" and r["dataDate"] == 20250101 for r in insp_mut)

    # 3. repack_grib + compare_grib
    repacked = tmp_path / "repacked_spd.grib2"
    repack_rep = gribx.repack_grib(
        split_dir / "t_500.grib2",
        repacked,
        packing="grid_complex_spatial_differencing",
        bits_per_value=16,
    )
    assert repack_rep["written_messages"] == 24
    cmp_rep = gribx.compare_grib(
        split_dir / "t_500.grib2",
        repacked,
        atol=1e-4,
        rtol=1e-5,
    )
    assert cmp_rep["is_equal"] is True
    assert cmp_rep["global_max_abs"] == 0.0

    # 4. CLI tests (ls, dump, copy, filter, compare, repack) + SIGPIPE broken pipe
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}

    def run_cli(*cli_args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
            check=check,
        )

    ls_res = run_cli("ls", str(src_path), "--where", "shortName == 't'", "--limit", "5", "--json")
    assert len(json.loads(ls_res.stdout)) == 5

    dump_res = run_cli("dump", str(split_dir / "t_500.grib2"), "--limit", "1", "--values", "--json")
    dump_json = json.loads(dump_res.stdout)
    assert dump_json[0]["values_stats"]["count"] == ni * nj

    cli_copy = tmp_path / "cli_copy.grib2"
    run_cli("copy", str(src_path), str(cli_copy), "--where", "shortName == 't' && level == 500")
    assert len(gribx.inspect_grib(cli_copy)) == 24

    cli_repack = tmp_path / "cli_repack.grib2"
    run_cli("repack", str(cli_copy), str(cli_repack), "--packing", "grid_ccsds", "--bits-per-value", "16")
    cmp_cli = run_cli("compare", str(cli_copy), str(cli_repack), "--atol", "1e-4", "--json")
    assert json.loads(cmp_cli.stdout)["is_equal"] is True

    cli_filter_out = tmp_path / "cli_filtered.grib2"
    run_cli("filter", str(src_path), "--where", "level == 850", "-o", str(cli_filter_out))
    assert len(gribx.inspect_grib(cli_filter_out)) == 48

    # SIGPIPE / BrokenPipe test: `gribx ls <96 msgs> | head -n 5` must exit 0 silently!
    proc = subprocess.Popen(
        [sys.executable, "-B", "-m", "gribx.cli", "ls", str(src_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    # Read just 100 bytes then close stdout pipe to trigger BrokenPipeError in CLI
    _ = proc.stdout.read(100)
    proc.stdout.close()
    rc = proc.wait(timeout=5)
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
    proc.stderr.close()
    assert rc == 0
    assert "BrokenPipeError" not in stderr_txt
    assert "Traceback" not in stderr_txt


# ---------------------------------------------------------------------------
# Regression tests for remote, mfdataset, and filter edge cases
# ---------------------------------------------------------------------------


def test_mfdataset_descending_noncontiguous_levels_no_scrambling(tmp_path: Path):
    import gribx

    ni, nj = 16, 9
    grid = _make_regular_ll_grid(ni, nj)

    def write_levels(path: Path, levels_vals: list[tuple[int, float]]) -> None:
        chunks = []
        for lvl, val in levels_vals:
            arr = np.full((nj, ni), val, dtype=np.float64)
            chunks.append(
                gribx.encode_grib2_message(
                    arr,
                    {
                        **grid,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": lvl,
                        "dataDate": 20240601,
                        "dataTime": 0,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        path.write_bytes(b"".join(chunks))

    pa = tmp_path / "levels_a.grib2"
    pb = tmp_path / "levels_b.grib2"
    write_levels(pa, [(850, 285.0), (500, 250.0)])
    write_levels(pb, [(1000, 300.0), (925, 292.5)])

    ds_mf = gribx.open_mfdataset(
        [pa, pb], combine="by_coords", chunks=None, backend_kwargs={"values_dtype": np.float64}
    )
    ds_a = xr.open_dataset(pa, engine="gribx", backend_kwargs={"values_dtype": np.float64, "squeeze": False})
    ds_b = xr.open_dataset(pb, engine="gribx", backend_kwargs={"values_dtype": np.float64, "squeeze": False})
    ds_ref = xr.combine_by_coords([ds_a, ds_b], combine_attrs="override").squeeze(
        ["time", "step"], drop=False
    )

    try:
        np.testing.assert_array_equal(ds_mf["isobaricInhPa"].values, ds_ref["isobaricInhPa"].values)
        np.testing.assert_allclose(ds_mf["t"].values, ds_ref["t"].values, rtol=0.0, atol=0.0)
        for lvl, expected in [(1000, 300.0), (925, 292.5), (850, 285.0), (500, 250.0)]:
            np.testing.assert_allclose(ds_mf["t"].sel(isobaricInhPa=lvl).values, expected, rtol=0.0, atol=0.0)
    finally:
        ds_mf.close()
        ds_a.close()
        ds_b.close()


def test_repack_ieee_to_ccsds_preserves_dynamic_range(tmp_path: Path):
    import gribx

    ni, nj = 24, 13
    grid = _make_regular_ll_grid(ni, nj)
    vals = np.linspace(180.57, 345.24, ni * nj, dtype=np.float64)

    ieee_path = tmp_path / "in_ieee.grib2"
    ccsds_path = tmp_path / "out_ccsds.grib2"
    raw = gribx.encode_grib2_message(
        vals,
        {**grid, "shortName": "t", "typeOfLevel": "surface", "level": 0, "dataDate": 20240601, "dataTime": 0},
        packing="ieee",
        precision=1,
    )
    ieee_path.write_bytes(raw)

    gribx.repack_grib(ieee_path, ccsds_path, packing="grid_ccsds")
    insp = gribx.inspect_grib(ccsds_path)
    assert len(insp) == 1
    assert insp[0]["packingType"] == "grid_ccsds"
    assert insp[0]["bitsPerValue"] == 16

    cmp_rep = gribx.compare_grib(ieee_path, ccsds_path, atol=0.02, rtol=1e-4)
    assert cmp_rep["is_equal"] is True
    decoded = gribx.GribIndex.open(str(ccsds_path)).decode_one(0, dtype="float64")
    assert decoded.max() - decoded.min() > 160.0


def test_remote_large_bitmap_fallback_over_64k(tmp_path: Path):
    import gribx

    ni, nj = 1440, 721
    grid = _make_regular_ll_grid(ni, nj)
    vals = _make_field(nj, ni, seed=7, with_nan=True)
    msg = gribx.encode_grib2_message(
        vals,
        {**grid, "shortName": "t", "typeOfLevel": "surface", "level": 0, "dataDate": 20240601, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    local = tmp_path / "bmp_big.grib2"
    local.write_bytes(msg)
    ds_local = xr.open_dataset(local, engine="gribx", backend_kwargs={"values_dtype": np.float64})

    idx_bytes = (json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg)}) + "\n").encode("utf-8")
    stats = _RangeStats()
    blobs = {"/bmp.grib2": msg, "/bmp.grib2.index": idx_bytes}
    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), _make_range_handler(blobs, stats))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/bmp.grib2"
        ds_rem = gribx.open_remote(
            url, lat_slice=(20.0, 40.0), lon_slice=(10.0, 30.0), values_dtype=np.float64
        )
        ds_async = asyncio.run(
            gribx.open_remote_async(
                url, lat_slice=(20.0, 40.0), lon_slice=(10.0, 30.0), values_dtype=np.float64
            )
        )
        expected = ds_local["t"].sel(latitude=slice(40.0, 20.0), longitude=slice(10.0, 30.0)).values
        np.testing.assert_allclose(ds_rem["t"].values, expected, rtol=0.0, atol=0.0, equal_nan=True)
        np.testing.assert_allclose(ds_async["t"].values, expected, rtol=0.0, atol=0.0, equal_nan=True)
    finally:
        ds_local.close()
        server.shutdown()
        server.server_close()


def test_remote_wraparound_lon_slice_alt_scan_parity(tmp_path: Path):
    import gribx

    ni, nj = 72, 37
    grid = _make_regular_ll_grid(ni, nj, alt_scan=True)
    vals = _make_field(nj, ni, seed=19, alt_scan=True)
    msg = gribx.encode_grib2_message(
        vals,
        {**grid, "shortName": "t", "typeOfLevel": "surface", "level": 0, "dataDate": 20240601, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    local = tmp_path / "alt_wrap.grib2"
    local.write_bytes(msg)
    ds_local = xr.open_dataset(local, engine="gribx", backend_kwargs={"values_dtype": np.float64})

    idx_bytes = (json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg)}) + "\n").encode("utf-8")
    stats = _RangeStats()
    blobs = {"/alt.grib2": msg, "/alt.grib2.index": idx_bytes}
    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), _make_range_handler(blobs, stats))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ds_rem = gribx.open_remote(
            f"http://127.0.0.1:{port}/alt.grib2",
            lat_slice=(20.0, 40.0),
            lon_slice=(350.0, 10.0),
            values_dtype=np.float64,
        )
        lons = ds_local["longitude"].values
        lon_mask = (lons >= 350.0 - 1e-9) | (lons <= 10.0 + 1e-9)
        lats = ds_local["latitude"].values
        lat_mask = (lats >= 20.0 - 1e-9) & (lats <= 40.0 + 1e-9)
        expected = (
            ds_local["t"].isel(latitude=np.flatnonzero(lat_mask), longitude=np.flatnonzero(lon_mask)).values
        )
        np.testing.assert_allclose(ds_rem["t"].values, expected, rtol=0.0, atol=0.0)
    finally:
        ds_local.close()
        server.shutdown()
        server.server_close()


def test_remote_timeouts_do_not_double_or_ignore_read_timeout():
    import gribx

    stats = _RangeStats()
    blobs = {"/slow.grib2": b"GRIB", "/slow.grib2.index": b"{}\n"}
    stop_event = threading.Event()
    server = _QuietThreadingHTTPServer(
        ("127.0.0.1", 0),
        _make_range_handler(blobs, stats, slow_delay=1.5, stop_event=stop_event),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/slow.grib2"

        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            gribx.open_remote(url, index_url=None, connect_timeout=0.2, read_timeout=0.2)
        assert (time.monotonic() - t0) < 0.45

        t1 = time.monotonic()
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            asyncio.run(gribx.open_remote_async(url, index_url=None, connect_timeout=0.2, read_timeout=0.2))
        assert (time.monotonic() - t1) < 0.45

        async def slow_async_fetcher(target_url: str, headers: dict[str, str] | None = None) -> bytes:
            await asyncio.sleep(2.0)
            return b""

        t2 = time.monotonic()
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            asyncio.run(
                gribx.open_remote_async(
                    url,
                    connect_timeout=10.0,
                    read_timeout=0.15,
                    fetcher=slow_async_fetcher,
                )
            )
        assert (time.monotonic() - t2) < 0.45
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
