from __future__ import annotations

import asyncio
import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

import gribx


def _make_grid_meta(ni: int, nj: int, **extra: Any) -> dict[str, Any]:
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
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    meta.update(extra)
    return meta


def _make_smooth_field(nj: int, ni: int, *, with_nan_mask: bool = False, seed: int = 1) -> np.ndarray:
    y = np.linspace(-1.0, 1.0, nj, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, ni, endpoint=False, dtype=np.float64)[None, :]
    arr = 275.0 + 18.0 * np.cos(y * 1.3 + seed * 0.2) + 4.5 * np.sin(2.0 * x + y)
    if with_nan_mask:
        mask = ((np.arange(nj)[:, None] * 7 + np.arange(ni)[None, :] * 3 + seed) % 5) == 0
        arr = np.where(mask, np.nan, arr)
    return arr


class _RangeTracker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[tuple[str, str | None]] = []

    def bytes_for(self, path: str, blobs: dict[str, bytes]) -> int:
        with self.lock:
            total = 0
            for p, rng in self.requests:
                if p != path:
                    continue
                if rng is None:
                    total += len(blobs[path])
                else:
                    s_str, e_str = rng.removeprefix("bytes=").split("-", 1)
                    total += int(e_str) - int(s_str) + 1
            return total


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


def _start_range_server(blobs: dict[str, bytes]):
    tracker = _RangeTracker()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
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
            data = blobs.get(self.path)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            rng = self.headers.get("Range")
            with tracker.lock:
                tracker.requests.append((self.path, rng))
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

    server = _QuietThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, tracker, f"http://127.0.0.1:{server.server_address[1]}"


def test_positioned_file_source_jump_and_stats_bit_exact(tmp_path: Path) -> None:
    ni, nj = 360, 181
    dense = _make_smooth_field(nj, ni, with_nan_mask=False, seed=3)
    masked = _make_smooth_field(nj, ni, with_nan_mask=True, seed=5)

    msgs = [
        gribx.encode_grib2_message(
            dense, _make_grid_meta(ni, nj, shortName="t"), packing="simple", bits_per_value=16
        ),
        gribx.encode_grib2_message(
            masked, _make_grid_meta(ni, nj, shortName="u"), packing="ieee", precision=1
        ),
        gribx.encode_grib2_message(
            masked, _make_grid_meta(ni, nj, shortName="v"), packing="simple", bits_per_value=16
        ),
    ]
    msg_ccsds, ji_ccsds = gribx.encode_grib2_message(
        masked,
        _make_grid_meta(ni, nj, shortName="z"),
        packing="ccsds",
        bits_per_value=16,
        capture_jump_info=True,
    )
    assert ji_ccsds is not None
    msg_c2, ji_c2 = gribx.encode_grib2_message(
        dense,
        _make_grid_meta(ni, nj, shortName="q"),
        packing="complex",
        bits_per_value=16,
        capture_jump_info=True,
    )
    assert ji_c2 is not None
    msg_c3, ji_c3 = gribx.encode_grib2_message(
        dense,
        _make_grid_meta(ni, nj, shortName="w"),
        packing="complex_spatial",
        bits_per_value=16,
        capture_jump_info=True,
    )
    assert ji_c3 is not None

    all_msgs = msgs + [msg_ccsds, msg_c2, msg_c3]
    grib_path = tmp_path / "positioned_multi.grib2"
    grib_path.write_bytes(b"".join(all_msgs))

    idx = gribx.GribIndex.open(str(grib_path))
    ranges = [(70 * ni + 40, 32), (110 * ni + 120, 48)]

    ji_map = {3: ji_ccsds, 4: ji_c2, 5: ji_c3}
    expected_strategies = {
        0: "simple_slice",
        1: "bitmap_ieee_slice",
        2: "bitmap_simple_slice",
        3: "bitmap_ccsds_rsi_jump",
        4: "complex_group_jump",
        5: "complex_spatial_prefix",
    }

    for msg_idx in range(len(all_msgs)):
        ji = ji_map.get(msg_idx)
        sliced, stats = gribx.jump_decode_file(
            str(grib_path),
            ranges,
            msg_index=msg_idx,
            dtype="float64",
            jump_info=ji,
        )
        assert isinstance(stats, gribx.JumpStats)
        assert stats.strategy == expected_strategies[msg_idx]
        assert stats.message_bytes == len(all_msgs[msg_idx])
        assert stats.bytes_read < stats.message_bytes
        assert stats.savings_ratio > 0.3
        assert stats.ranges_before == 2
        assert stats.ranges_after >= 1

        full = idx.decode_one(msg_idx, dtype="float64")
        expected = np.concatenate([full[s : s + ln] for s, ln in ranges])
        np.testing.assert_allclose(sliced, expected, rtol=0.0, atol=0.0, equal_nan=True)

        # Also check GribIndex.decode_ranges_with_stats parity
        sliced2, stats2 = idx.decode_ranges_with_stats(msg_idx, ranges, dtype="float64", jump_info=ji)
        assert stats2.strategy == expected_strategies[msg_idx]
        np.testing.assert_allclose(sliced2, expected, rtol=0.0, atol=0.0, equal_nan=True)

    # Zero default .idx/.jump sidecars created
    assert [p.name for p in tmp_path.iterdir()] == ["positioned_multi.grib2"]


def test_remote_bitmap_cold_jump_simple_and_ieee() -> None:
    # 720 x 361 = 259,920 points -> Section 6 bitmap = 32,490 bytes, IEEE f32 Section 7 ~ 832 KiB
    ni, nj = 720, 361
    field_ieee = _make_smooth_field(nj, ni, with_nan_mask=True, seed=11)
    field_simple = _make_smooth_field(nj, ni, with_nan_mask=True, seed=17)

    msg_ieee = gribx.encode_grib2_message(
        field_ieee,
        _make_grid_meta(ni, nj, shortName="t"),
        packing="ieee",
        precision=1,
    )
    msg_simple = gribx.encode_grib2_message(
        field_simple,
        _make_grid_meta(ni, nj, shortName="u"),
        packing="simple",
        bits_per_value=16,
    )

    blob = msg_ieee + msg_simple
    index_lines = [
        json.dumps({"shortName": "t", "_offset": 0, "_length": len(msg_ieee)}),
        json.dumps({"shortName": "u", "_offset": len(msg_ieee), "_length": len(msg_simple)}),
    ]
    blobs = {
        "/bmp.grib2": blob,
        "/bmp.grib2.index": ("\n".join(index_lines) + "\n").encode("utf-8"),
    }

    server, tracker, base = _start_range_server(blobs)
    try:
        # Force compact header probe (4096 B < 32.5 KiB bitmap) so remote.py fetches ONLY
        # compact Section 6 bitmap first, runs BitmapJumpIndex::rank(), and pulls Section 7 spans.
        ds_ieee, stats_ieee = gribx.open_remote_with_stats(
            f"{base}/bmp.grib2",
            filter_by_keys={"shortName": "t"},
            lat_slice=slice(150, 175),
            lon_slice=slice(200, 260),
            prefix_bytes=4096,
            values_dtype=np.float64,
        )
        assert stats_ieee.strategy == "bitmap_ieee_slice"
        assert stats_ieee.bytes_read == tracker.bytes_for("/bmp.grib2", blobs)
        assert stats_ieee.bytes_read < 0.15 * len(msg_ieee)

        full_ieee = gribx.GribIndex.from_bytes(msg_ieee).decode_one(0, dtype="float64").reshape(nj, ni)
        expected_ieee = full_ieee[150:175, 200:260]
        np.testing.assert_allclose(ds_ieee["t"].values, expected_ieee, rtol=0.0, atol=0.0, equal_nan=True)

        # Async cold jump on bitmapped Simple 5.0
        with tracker.lock:
            tracker.requests.clear()
        ds_simple, stats_simple = asyncio.run(
            gribx.open_remote_async_with_stats(
                f"{base}/bmp.grib2",
                filter_by_keys={"shortName": "u"},
                lat_slice=slice(180, 200),
                lon_slice=slice(300, 350),
                prefix_bytes=4096,
                values_dtype=np.float64,
            )
        )
        assert stats_simple.strategy == "bitmap_simple_slice"
        assert stats_simple.bytes_read == tracker.bytes_for("/bmp.grib2", blobs)
        assert stats_simple.bytes_read < 0.20 * len(msg_simple)

        full_simple = gribx.GribIndex.from_bytes(msg_simple).decode_one(0, dtype="float64").reshape(nj, ni)
        expected_simple = full_simple[180:200, 300:350]
        np.testing.assert_allclose(ds_simple["u"].values, expected_simple, rtol=0.0, atol=0.0, equal_nan=True)
    finally:
        server.shutdown()
        server.server_close()


def test_to_grib_ccsds_opt_in_jump_info_virtual_refs_and_remote_warm_jump(tmp_path: Path) -> None:
    ni, nj = 360, 181
    lats = np.linspace(90.0, -90.0, nj, dtype=np.float64)
    lons = np.linspace(0.0, 360.0 - 360.0 / ni, ni, dtype=np.float64)
    data_t = _make_smooth_field(nj, ni, with_nan_mask=False, seed=7)
    data_u = _make_smooth_field(nj, ni, with_nan_mask=True, seed=9)
    ds = xr.Dataset(
        {
            "t": (("latitude", "longitude"), data_t),
            "u": (("latitude", "longitude"), data_u),
        },
        coords={"latitude": lats, "longitude": lons},
    )

    # 1. Default to_grib(..., packing="ccsds") writes ZERO .idx or .jump sidecars and returns None
    default_grib = tmp_path / "default_ccsds.grib2"
    ret = gribx.to_grib(ds, default_grib, packing="ccsds", bits_per_value=16, no_warn=True)
    assert ret is None
    assert [p.name for p in tmp_path.iterdir()] == ["default_ccsds.grib2"]

    # 2. Opt-in sidecar + capture during to_grib(..., packing="ccsds")
    opt_grib = tmp_path / "opt_ccsds.grib2"
    sidecar_path = tmp_path / "opt_ccsds.jump.json"
    jump_infos = gribx.to_grib(
        ds,
        opt_grib,
        packing="ccsds",
        bits_per_value=16,
        no_warn=True,
        jump_info_path=sidecar_path,
        return_jump_info=True,
    )
    assert jump_infos is not None and len(jump_infos) == 2
    assert sidecar_path.exists()
    assert not any(p.name.endswith(".idx") for p in tmp_path.iterdir())

    # Round-trip sidecar JSON load
    loaded_jis = gribx.JumpInfo.load(str(sidecar_path))
    assert len(loaded_jis) == 2
    assert loaded_jis[0].rsi_bit_offsets == jump_infos[0].rsi_bit_offsets

    # Build remote index entries & embed JumpInfo into Kerchunk/VirtualiZarr JSON
    idx_local = gribx.GribIndex.open(str(opt_grib))
    metas = idx_local.metadata()
    raw_blob = opt_grib.read_bytes()
    remote_entries = [
        {
            "msg_index": i,
            "short_name": m["shortName"],
            "offset": m["msgOffset"],
            "length": m["msgLen"],
        }
        for i, m in enumerate(metas)
    ]
    index_ndjson = (
        "\n".join(
            json.dumps(
                {
                    "shortName": m["shortName"],
                    "_offset": m["msgOffset"],
                    "_length": m["msgLen"],
                }
            )
            for m in metas
        )
        + "\n"
    )

    base_url = "http://example.invalid/opt_ccsds.grib2"
    vjson_with_ji = gribx.to_virtual_references(remote_entries, url=base_url, jump_info=jump_infos)
    vobj = json.loads(vjson_with_ji)
    assert vobj["version"] == 1
    assert "t/0.0.0" in vobj["refs"]
    assert "jump_info" in vobj
    assert "t/0.0.0" in vobj["jump_info"]
    assert "u/1.0.0" in vobj["jump_info"]

    # Default to_virtual_references without jump_info omits "jump_info" key
    vobj_plain = json.loads(gribx.to_virtual_references(remote_entries, url=base_url))
    assert "jump_info" not in vobj_plain

    blobs = {
        "/opt_ccsds.grib2": raw_blob,
        "/opt_ccsds.grib2.index": index_ndjson.encode("utf-8"),
        "/opt_ccsds.jump.json": sidecar_path.read_bytes(),
    }
    server, tracker, base = _start_range_server(blobs)
    try:
        # Warm jump using embedded Kerchunk virtual_refs JSON
        ds_sub_t, st_t = gribx.open_remote_with_stats(
            f"{base}/opt_ccsds.grib2",
            filter_by_keys={"shortName": "t"},
            lat_slice=slice(80, 95),
            lon_slice=slice(100, 140),
            jump_info=vjson_with_ji,
            values_dtype=np.float64,
        )
        assert st_t.strategy == "ccsds_rsi_jump"
        assert st_t.bytes_read < 0.50 * metas[0]["msgLen"]
        full_t = idx_local.decode_one(0, dtype="float64").reshape(nj, ni)
        np.testing.assert_allclose(ds_sub_t["t"].values, full_t[80:95, 100:140], rtol=0.0, atol=0.0)

        # Warm jump on bitmapped CCSDS using explicit sidecar URL
        with tracker.lock:
            tracker.requests.clear()
        ds_sub_u, st_u = gribx.open_remote_with_stats(
            f"{base}/opt_ccsds.grib2",
            filter_by_keys={"shortName": "u"},
            lat_slice=slice(120, 135),
            lon_slice=slice(150, 190),
            jump_info_url=f"{base}/opt_ccsds.jump.json",
            values_dtype=np.float64,
        )
        assert st_u.strategy == "bitmap_ccsds_rsi_jump"
        assert st_u.bytes_read < 0.65 * metas[1]["msgLen"]
        full_u = idx_local.decode_one(1, dtype="float64").reshape(nj, ni)
        np.testing.assert_allclose(
            ds_sub_u["u"].values, full_u[120:135, 150:190], rtol=0.0, atol=0.0, equal_nan=True
        )
    finally:
        server.shutdown()
        server.server_close()


def test_remote_complex_warm_jump_and_virtual_refs_sidecar(tmp_path: Path) -> None:
    ni, nj = 360, 181
    lats = np.linspace(90.0, -90.0, nj, dtype=np.float64)
    lons = np.linspace(0.0, 360.0 - 360.0 / ni, ni, dtype=np.float64)
    data_q = _make_smooth_field(nj, ni, with_nan_mask=False, seed=19)
    ds = xr.Dataset(
        {"q": (("latitude", "longitude"), data_q)},
        coords={"latitude": lats, "longitude": lons},
    )
    c_grib = tmp_path / "complex.grib2"
    ji_list = gribx.to_grib(
        ds, c_grib, packing="complex", bits_per_value=16, no_warn=True, return_jump_info=True
    )
    assert ji_list is not None and len(ji_list) == 1
    assert ji_list[0].packing == "complex"
    assert ji_list[0].group_starts is not None and len(ji_list[0].group_starts) > 2

    raw_blob = c_grib.read_bytes()
    idx_local = gribx.GribIndex.open(str(c_grib))
    meta0 = idx_local.meta_one(0)
    idx_ndjson = (
        json.dumps(
            {"shortName": meta0["shortName"], "_offset": meta0["msgOffset"], "_length": meta0["msgLen"]}
        )
        + "\n"
    )
    vjson = gribx.to_virtual_references(
        [{"msg_index": 0, "short_name": meta0["shortName"], "offset": 0, "length": len(raw_blob)}],
        url="http://example.invalid/complex.grib2",
        jump_info=ji_list,
    )
    blobs = {
        "/complex.grib2": raw_blob,
        "/complex.grib2.index": idx_ndjson.encode("utf-8"),
    }
    server, _, base = _start_range_server(blobs)
    try:
        ds_sub, st = gribx.open_remote_with_stats(
            f"{base}/complex.grib2",
            lat_slice=slice(90, 110),
            lon_slice=slice(120, 170),
            jump_info=vjson,
            values_dtype=np.float64,
        )
        assert st.strategy == "complex_group_jump"
        assert st.bytes_read < 0.35 * len(raw_blob)
        full_q = idx_local.decode_one(0, dtype="float64").reshape(nj, ni)
        np.testing.assert_allclose(ds_sub["q"].values, full_q[90:110, 120:170], rtol=0.0, atol=0.0)
    finally:
        server.shutdown()
        server.server_close()


def test_zero_idx_created_in_readonly_directory(tmp_path: Path) -> None:
    ro_dir = tmp_path / "ro_grib"
    ro_dir.mkdir()
    grib_file = ro_dir / "sample.grib2"
    ni, nj = 24, 12
    vals = _make_smooth_field(nj, ni, with_nan_mask=True, seed=2)
    msg = gribx.encode_grib2_message(vals, _make_grid_meta(ni, nj), packing="simple", bits_per_value=16)
    grib_file.write_bytes(msg)

    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
    try:
        ds = gribx.open_dataset(str(grib_file)).load()
        assert "t" in ds
        arr, st = gribx.jump_decode_file(str(grib_file), [(ni + 2, 8)], dtype="float64")
        assert arr.shape == (8,)
        assert st.strategy == "bitmap_simple_slice"
        assert [p.name for p in ro_dir.iterdir()] == ["sample.grib2"]
    finally:
        os.chmod(ro_dir, stat.S_IRWXU)
