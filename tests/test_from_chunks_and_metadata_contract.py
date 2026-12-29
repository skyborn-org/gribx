"""Tests for GribIndex.from_chunks and grid_spec / vertical_coords."""

from __future__ import annotations

import json
import os
import pickle
import struct
import subprocess
import sys
import tracemalloc
from typing import Any

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True


def _regular_ll_meta(ni: int = 12, nj: int = 8, **extra: Any) -> dict[str, Any]:
    di = min(2.0, 350.0 / max(1, ni))
    dj = min(2.0, 160.0 / max(1, nj - 1))
    lat_last = -80.0 if nj > 16 else 20.0
    lat_first = lat_last + (nj - 1) * dj
    meta: dict[str, Any] = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat_first,
        "latitudeOfLastGridPointInDegrees": lat_last,
        "longitudeOfFirstGridPointInDegrees": 10.0,
        "longitudeOfLastGridPointInDegrees": 10.0 + (ni - 1) * di,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 500,
        "dataDate": 20240601,
        "dataTime": 0,
        "step": 0,
    }
    meta.update(extra)
    return meta


def _build_grib2_sec3_message(sec3: bytes, n_points: int, short_name: str = "t") -> bytes:
    """Build a minimal valid GRIB2 constant-field message with a custom Section 3."""
    sec1 = bytearray(21)
    sec1[0:4] = struct.pack(">I", 21)
    sec1[4] = 1
    sec1[5:7] = struct.pack(">H", 98)
    sec1[9] = 35
    sec1[10] = 1
    sec1[11] = 1
    sec1[12:14] = struct.pack(">H", 2024)
    sec1[14] = 6
    sec1[15] = 1
    sec1[20] = 1

    sec4 = bytearray(34)
    sec4[0:4] = struct.pack(">I", 34)
    sec4[4] = 4
    sec4[9] = 0
    sec4[10] = 0 if short_name == "t" else 2
    sec4[11] = 2
    sec4[18] = 1
    sec4[22] = 1
    sec4[28] = 255

    sec5 = struct.pack(">IBIHfhhBB", 21, 5, n_points, 0, 273.15, 0, 0, 0, 0)
    sec6 = struct.pack(">IBB", 6, 6, 255)
    sec7 = struct.pack(">IB", 5, 7)

    total_len = 16 + len(sec1) + len(sec3) + len(sec4) + len(sec5) + len(sec6) + len(sec7) + 4
    hdr = b"GRIB\x00\x00\x00\x02" + struct.pack(">Q", total_len)
    return hdr + bytes(sec1) + sec3 + bytes(sec4) + sec5 + sec6 + sec7 + b"7777"


def _make_sec3_regular_gg(n: int = 4) -> tuple[bytes, int]:
    ni, nj = 2 * n, 2 * n
    sec3 = bytearray(72)
    sec3[0:4] = struct.pack(">I", 72)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", ni * nj)
    sec3[12:14] = struct.pack(">H", 40)
    sec3[14] = 6
    sec3[30:34] = struct.pack(">I", ni)
    sec3[34:38] = struct.pack(">I", nj)
    sec3[46:50] = struct.pack(">i", 79_000_000)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x30
    sec3[55:59] = struct.pack(">i", -79_000_000)
    sec3[59:63] = struct.pack(">i", 360_000_000 - 360_000_000 // ni)
    sec3[63:67] = struct.pack(">I", 360_000_000 // ni)
    sec3[67:71] = struct.pack(">I", n)
    sec3[71] = 0x00
    return bytes(sec3), ni * nj


def _make_sec3_reduced_gg(n: int, pl: list[int]) -> tuple[bytes, int]:
    nj = len(pl)
    npts = sum(pl)
    sec3 = bytearray(72 + 2 * nj)
    sec3[0:4] = struct.pack(">I", len(sec3))
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", npts)
    sec3[10] = 2  # 2-byte pl entries
    sec3[11] = 1
    sec3[12:14] = struct.pack(">H", 40)
    sec3[14] = 6
    sec3[30:34] = struct.pack(">I", 0xFFFF_FFFF)
    sec3[34:38] = struct.pack(">I", nj)
    sec3[46:50] = struct.pack(">i", 80_000_000)
    sec3[50:54] = struct.pack(">i", 0)
    sec3[54] = 0x00
    sec3[55:59] = struct.pack(">i", -80_000_000)
    sec3[59:63] = struct.pack(">i", 350_000_000)
    sec3[63:67] = struct.pack(">I", 0xFFFF_FFFF)
    sec3[67:71] = struct.pack(">I", n)
    sec3[71] = 0x00
    for idx, cnt in enumerate(pl):
        sec3[72 + 2 * idx : 74 + 2 * idx] = struct.pack(">H", cnt)
    return bytes(sec3), npts


def _make_sec3_healpix(nside: int = 2) -> tuple[bytes, int]:
    npts = 12 * nside * nside
    sec3 = bytearray(42)
    sec3[0:4] = struct.pack(">I", 42)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", npts)
    sec3[12:14] = struct.pack(">H", 150)
    sec3[14] = 6
    sec3[31:35] = struct.pack(">I", nside)
    sec3[35:39] = struct.pack(">I", 45_000_000)
    sec3[39] = 4
    sec3[40] = 0  # ring ordering
    sec3[41] = 0
    return bytes(sec3), npts


def _make_sec3_sh(j: int = 10, k: int = 10, m: int = 10) -> tuple[bytes, int]:
    npts = 2 * ((j + 1) * (j + 2) // 2)
    sec3 = bytearray(28)
    sec3[0:4] = struct.pack(">I", 28)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", npts)
    sec3[12:14] = struct.pack(">H", 50)
    sec3[14:18] = struct.pack(">i", j)
    sec3[18:22] = struct.pack(">i", k)
    sec3[22:26] = struct.pack(">i", m)
    return bytes(sec3), npts


def _make_sec3_unstructured() -> tuple[bytes, int]:
    npts = 16
    sec3 = bytearray(35)
    sec3[0:4] = struct.pack(">I", 35)
    sec3[4] = 3
    sec3[6:10] = struct.pack(">I", npts)
    sec3[12:14] = struct.pack(">H", 101)
    sec3[14] = 6
    sec3[16:19] = struct.pack(">HB", 26, 1)
    sec3[19:35] = bytes(range(16))
    return bytes(sec3), npts


def test_from_chunks_boundary_splits_memoryview_and_gribjump() -> None:
    ni, nj = 16, 12
    msgs: list[bytes] = []
    arrays: list[np.ndarray] = []
    for lvl in (500, 700, 850):
        arr = (250.0 + lvl * 0.01 + np.arange(ni * nj, dtype=np.float64) * 0.1).reshape(nj, ni)
        arrays.append(arr)
        msgs.append(
            gribx.encode_grib2_message(
                arr,
                _regular_ll_meta(ni=ni, nj=nj, level=lvl),
                packing="simple",
                bits_per_value=16,
            )
        )

    # Multi-field bundled message too
    bundled = gribx.bundle_grib2_messages([msgs[0], msgs[1]])
    stream = b"".join(msgs) + bundled

    # Split at adversarial boundaries: mid-magic ("GR" | "IB"), empty chunks, mid-header, mid-section7
    split_pts = [
        0,
        2,
        2,
        10,
        len(msgs[0]) - 3,
        len(msgs[0]) + 17,
        len(msgs[0]) + len(msgs[1]) + 2,
        len(stream),
    ]
    mv = memoryview(stream)
    chunks = [mv[a:b] for a, b in zip(split_pts[:-1], split_pts[1:])]
    # Also include an explicit empty bytes chunk
    chunks.insert(2, b"")

    idx_ref = gribx.GribIndex.from_bytes(stream)
    idx_chunks = gribx.GribIndex.from_chunks(chunks)
    assert len(idx_chunks) == len(idx_ref) == 5

    # Verify logical offsets, metadata, raw_message_bytes, and full decode parity
    assert idx_chunks.metadata() == idx_ref.metadata()
    for i in range(len(idx_ref)):
        assert idx_chunks.raw_message_bytes(i) == idx_ref.raw_message_bytes(i)
        np.testing.assert_allclose(
            idx_chunks.decode_one(i, dtype="float64"),
            idx_ref.decode_one(i, dtype="float64"),
            rtol=0.0,
            atol=0.0,
        )

    # Batch decode via decode_batch_f64_file / decode_batch_f32_file
    np.testing.assert_allclose(
        idx_chunks.decode_batch([0, 2, 4], dtype="float64"),
        idx_ref.decode_batch([0, 2, 4], dtype="float64"),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        idx_chunks.decode_batch([1, 3], dtype="float32"),
        idx_ref.decode_batch([1, 3], dtype="float32"),
        rtol=0.0,
        atol=0.0,
    )

    # GribJump range decoding & byte-range planning across chunks
    ranges = [(5, 10), (40, 12)]
    np.testing.assert_allclose(
        idx_chunks.decode_ranges(2, ranges, dtype="float64"),
        idx_ref.decode_ranges(2, ranges, dtype="float64"),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        idx_chunks.decode_ranges_batch([0, 2, 4], ranges, dtype="float64"),
        idx_ref.decode_ranges_batch([0, 2, 4], ranges, dtype="float64"),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        idx_chunks.extract_points([0, 1, 2], [3, 25, 100], dtype="float64"),
        idx_ref.extract_points([0, 1, 2], [3, 25, 100], dtype="float64"),
        rtol=0.0,
        atol=0.0,
    )
    assert idx_chunks.plan_submessage_byte_ranges(2, ranges) == idx_ref.plan_submessage_byte_ranges(2, ranges)


def test_from_chunks_zero_copy_memory_footprint_and_open_fieldset_remote() -> None:
    # Build 4 x 256 KiB messages (~1 MiB total) inside one parent buffer
    ni, nj = 256, 512
    vals = np.linspace(260.0, 300.0, ni * nj, dtype=np.float64).reshape(nj, ni)
    msg_tmpl = gribx.encode_grib2_message(
        vals,
        _regular_ll_meta(ni=ni, nj=nj, level=500),
        packing="simple",
        bits_per_value=16,
    )
    msgs = [
        gribx.encode_grib2_message(
            vals + i,
            _regular_ll_meta(ni=ni, nj=nj, level=500 + i * 100),
            packing="simple",
            bits_per_value=16,
        )
        for i in range(4)
    ]
    _ = msg_tmpl
    parent = b"".join(msgs)
    views: list[memoryview] = []
    pos = 0
    mv_parent = memoryview(parent)
    for m in msgs:
        views.append(mv_parent[pos : pos + len(m)])
        pos += len(m)

    tracemalloc.start()
    try:
        idx = gribx.GribIndex.from_chunks(views)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(idx) == 4
    # Zero-copy PyBufBacking should avoid copying the >1 MiB payload in Python allocations
    assert peak_bytes < len(parent) // 2

    # open_fieldset without b"".join (isobaricInhPa is ordered decreasing: [800, 700, 600, 500])
    ds_fs = gribx.open_fieldset(msgs, values_dtype=np.float64)
    assert ds_fs.variables["t"].data.shape == (4, nj, ni)
    np.testing.assert_allclose(ds_fs.variables["t"].data[1, :4, :4], vals[:4, :4] + 2, atol=1e-2)

    # open_remote mock using fetcher (covers both full pull & CCSDS fallback paths)
    ccsds_msgs = [
        gribx.encode_grib2_message(
            np.arange(48, dtype=np.float64).reshape(6, 8) + 270.0 + k,
            _regular_ll_meta(ni=8, nj=6, level=500 + k * 100),
            packing="ccsds",
            bits_per_value=16,
        )
        for k in range(3)
    ]
    blob = b"".join(ccsds_msgs)
    idx_lines = []
    off = 0
    for k, m in enumerate(ccsds_msgs):
        idx_lines.append(
            json.dumps({"shortName": "t", "level": 500 + k * 100, "_offset": off, "_length": len(m)})
        )
        off += len(m)
    idx_bytes = ("\n".join(idx_lines) + "\n").encode("utf-8")

    def fake_fetcher(url: str, headers: dict[str, str] | None = None) -> bytes:
        if url.endswith(".index"):
            return idx_bytes
        if headers and "Range" in headers:
            s, e = headers["Range"].removeprefix("bytes=").split("-")
            return blob[int(s) : int(e) + 1]
        return blob

    ds_rem = gribx.open_remote(
        "https://example.invalid/test.grib2",
        fetcher=fake_fetcher,
        values_dtype=np.float64,
    )
    assert ds_rem["t"].shape == (3, 6, 8)
    np.testing.assert_allclose(
        ds_rem["t"].values[1],
        np.arange(48, dtype=np.float64).reshape(6, 8) + 271.0,
        atol=1e-2,
    )

    ds_rem_slice = gribx.open_remote(
        "https://example.invalid/test.grib2",
        lat_slice=slice(1, 4),
        lon_slice=slice(2, 6),
        fetcher=fake_fetcher,
        values_dtype=np.float64,
    )
    assert ds_rem_slice["t"].shape == (3, 3, 4)


def test_grid_spec_all_six_families() -> None:
    # 1. regular_ll
    raw_ll = gribx.encode_grib2_message(
        np.zeros((8, 12), dtype=np.float64),
        _regular_ll_meta(ni=12, nj=8),
        packing="simple",
        bits_per_value=8,
    )
    spec_ll = gribx.grid_spec(raw_ll)
    assert spec_ll["family"] == "regular_ll"
    assert spec_ll["grid_type"] == "regular_ll"
    assert spec_ll["ni"] == 12 and spec_ll["nj"] == 8
    assert spec_ll["number_of_points"] == 96
    assert isinstance(spec_ll["scanning"]["i_scans_negatively"], bool)
    assert isinstance(spec_ll["uv_relative_to_grid"], bool)
    assert spec_ll["earth"]["is_oblate"] is False

    # 2a. Full Gaussian (F4)
    sec3_f4, n_f4 = _make_sec3_regular_gg(4)
    spec_f4 = gribx.grid_spec(_build_grib2_sec3_message(sec3_f4, n_f4))
    assert spec_f4["family"] == "regular_gg"
    assert spec_f4["gaussian_kind"] == "full"
    assert spec_f4["is_octahedral"] is False
    assert spec_f4["grid_name"] == "F4"
    assert spec_f4["N"] == 4

    # 2b. Octahedral Gaussian (O2)
    sec3_o2, n_o2 = _make_sec3_reduced_gg(2, [20, 24, 24, 20])
    spec_o2 = gribx.grid_spec(_build_grib2_sec3_message(sec3_o2, n_o2))
    assert spec_o2["family"] == "reduced_gg"
    assert spec_o2["gaussian_kind"] == "octahedral"
    assert spec_o2["is_octahedral"] is True
    assert spec_o2["grid_name"] == "O2"
    assert spec_o2["pl"] == [20, 24, 24, 20]

    # 2c. Classical Reduced Gaussian (N2)
    sec3_n2, n_n2 = _make_sec3_reduced_gg(2, [18, 22, 22, 18])
    spec_n2 = gribx.grid_spec(_build_grib2_sec3_message(sec3_n2, n_n2))
    assert spec_n2["family"] == "reduced_gg"
    assert spec_n2["gaussian_kind"] == "reduced"
    assert spec_n2["is_octahedral"] is False
    assert spec_n2["grid_name"] == "N2"

    # 3. HEALPix (H2)
    sec3_hp, n_hp = _make_sec3_healpix(2)
    spec_hp = gribx.grid_spec(_build_grib2_sec3_message(sec3_hp, n_hp))
    assert spec_hp["family"] == "healpix"
    assert spec_hp["nside"] == 2
    assert spec_hp["ordering"] == "ring"
    assert spec_hp["grid_name"] == "H2"

    # 4. Projection (lambert)
    raw_lam = gribx.encode_grib2_message(
        np.zeros((6, 8), dtype=np.float64),
        {
            "gridType": "lambert",
            "Nx": 8,
            "Ny": 6,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "longitudeOfFirstGridPointInDegrees": 260.0,
            "LaDInDegrees": 38.5,
            "LoVInDegrees": 262.5,
            "Latin1InDegrees": 38.5,
            "Latin2InDegrees": 42.0,
            "DxInMetres": 12000.0,
            "DyInMetres": 12000.0,
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=8,
    )
    spec_lam = gribx.grid_spec(raw_lam)
    assert spec_lam["family"] == "projection"
    assert spec_lam["projection"] == "lambert"
    assert spec_lam["ni"] == 8 and spec_lam["nj"] == 6
    assert spec_lam["dx_m"] == 12000.0 and spec_lam["dy_m"] == 12000.0
    assert spec_lam["latin1"] == pytest.approx(38.5)
    assert spec_lam["latin2"] == pytest.approx(42.0)

    # 5. Spherical harmonics (T10)
    sec3_sh, n_sh = _make_sec3_sh(10, 10, 10)
    spec_sh = gribx.grid_spec(_build_grib2_sec3_message(sec3_sh, n_sh))
    assert spec_sh["family"] == "spherical_harmonics"
    assert spec_sh["grid_name"] == "T10"
    assert spec_sh["J"] == 10 and spec_sh["K"] == 10 and spec_sh["M"] == 10
    assert spec_sh["truncation"] == {"J": 10, "K": 10, "M": 10}

    # 6. Unstructured
    sec3_un, n_un = _make_sec3_unstructured()
    spec_un = gribx.grid_spec(_build_grib2_sec3_message(sec3_un, n_un))
    assert spec_un["family"] == "unstructured"
    assert spec_un["number_of_grid_used"] == 26
    assert spec_un["number_of_grid_in_reference"] == 1
    assert isinstance(spec_un["uuid"], str) and "-" in spec_un["uuid"]


def test_vertical_coords_hybrid_lazy_pv_and_multi_type(tmp_path) -> None:
    ni, nj = 6, 4
    pv = [0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0]
    msgs = []
    for lvl in (2, 1):
        msgs.append(
            gribx.encode_grib2_message(
                np.full((nj, ni), 250.0 + lvl, dtype=np.float64),
                _regular_ll_meta(
                    ni=ni,
                    nj=nj,
                    shortName="t",
                    typeOfLevel="hybrid",
                    level=lvl,
                    pv=pv,
                ),
                packing="simple",
                bits_per_value=16,
            )
        )
    for lvl in (850, 500):
        msgs.append(
            gribx.encode_grib2_message(
                np.full((nj, ni), 270.0 + lvl * 0.01, dtype=np.float64),
                _regular_ll_meta(
                    ni=ni,
                    nj=nj,
                    shortName="u",
                    typeOfLevel="isobaricInhPa",
                    level=lvl,
                ),
                packing="simple",
                bits_per_value=16,
            )
        )
    fpath = tmp_path / "multi_vertical.grib2"
    fpath.write_bytes(b"".join(msgs))

    # Open with read_pv=False — vertical_coords MUST still lazily read PV and populate ak/bk!
    idx = gribx.GribIndex.open(str(fpath), read_pv=False)
    assert "pv" not in idx.meta_one(0)

    vc_hybrid = idx.vertical_coords(index=0)
    assert vc_hybrid["type_of_level"] == "hybrid"
    assert vc_hybrid["coordinate_system"] == "hybrid_sigma_pressure"
    assert vc_hybrid["units"] == "1"
    assert vc_hybrid["nv"] == 6
    assert vc_hybrid["n_model_levels"] == 2
    np.testing.assert_allclose(vc_hybrid["pv"], pv, atol=1e-6)
    np.testing.assert_allclose(vc_hybrid["ak"], [0.0, 5000.0, 10000.0], atol=1e-6)
    np.testing.assert_allclose(vc_hybrid["bk"], [0.0, 0.25, 1.0], atol=1e-6)
    assert "by_type" not in vc_hybrid

    vc_isobaric = idx.vertical_coords(filter_by_keys={"typeOfLevel": "isobaricInhPa"})
    assert vc_isobaric["type_of_level"] == "isobaricInhPa"
    assert vc_isobaric["coordinate_system"] == "isobaric"
    assert vc_isobaric["units"] == "hPa"
    assert vc_isobaric["levels"] == [500.0, 850.0]
    assert vc_isobaric["ak"] is None and vc_isobaric["bk"] is None

    vc_all = idx.vertical_coords()
    assert vc_all["types_of_level"] == ["hybrid", "isobaricInhPa"]
    assert set(vc_all["by_type"].keys()) == {"hybrid", "isobaricInhPa"}
    assert vc_all["by_type"]["hybrid"]["levels"] == [1.0, 2.0]
    assert vc_all["by_type"]["hybrid"]["n_model_levels"] == 2
    assert vc_all["by_type"]["isobaricInhPa"]["levels"] == [500.0, 850.0]

    # Dataset.grid_spec() & Dataset.vertical_coords() (and pickle safety!)
    hc_ds = gribx.open_file(str(fpath), filter_by_keys={"typeOfLevel": "hybrid"})
    assert hc_ds.grid_spec()["family"] == "regular_ll"
    assert hc_ds.vertical_coords(filter_by_keys={"typeOfLevel": "hybrid"})["n_model_levels"] == 2
    hc_unpickled = pickle.loads(pickle.dumps(hc_ds))
    assert hc_unpickled.grid_spec()["ni"] == ni
    assert hc_unpickled.vertical_coords(index=0)["ak"] is not None


def test_zero_numpy_xarray_pandas_import_isolation(tmp_path) -> None:
    # Build a small hybrid GRIB2 file without writing private paths
    raw = gribx.encode_grib2_message(
        np.full((4, 6), 275.0, dtype=np.float64),
        _regular_ll_meta(
            ni=6,
            nj=4,
            typeOfLevel="hybrid",
            level=1,
            pv=[0.0, 5000.0, 10000.0, 0.0, 0.25, 1.0],
        ),
        packing="simple",
        bits_per_value=16,
    )
    fpath = tmp_path / "iso.grib2"
    fpath.write_bytes(raw)

    script = (
        "import json, sys; "
        "import gribx; "
        "path = sys.argv[1]; "
        "idx = gribx.GribIndex.open(path); "
        "gs1 = gribx.grid_spec(idx); "
        "gs2 = gribx.grid_spec(path); "
        "vc1 = gribx.vertical_coords(idx); "
        "vc2 = gribx.vertical_coords(path); "
        "heavy = [m for m in ('numpy', 'xarray', 'pandas') if m in sys.modules]; "
        "print(json.dumps({'heavy': heavy, 'family': gs1['family'], 'gs_eq': gs1 == gs2, 'vc_eq': vc1 == vc2, 'n_model': vc1['n_model_levels']}))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(fpath)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    assert res["heavy"] == [], f"Unexpected heavy imports: {res['heavy']}"
    assert res["family"] == "regular_ll"
    assert res["gs_eq"] is True
    assert res["vc_eq"] is True
    assert res["n_model"] == 2

    # Unstructured grid_spec(include_coords=False) must also avoid importing NumPy/xarray/pandas
    sec3_un, n_un = _make_sec3_unstructured()
    un_path = tmp_path / "iso_unstructured.grib2"
    un_path.write_bytes(_build_grib2_sec3_message(sec3_un, n_un))
    script_un = (
        "import json, sys; "
        "import gribx; "
        "path = sys.argv[1]; "
        "idx = gribx.GribIndex.open(path); "
        "gs_default = gribx.grid_spec(idx); "
        "gs_opt = gribx.grid_spec(path, include_coords=True); "
        "heavy = [m for m in ('numpy', 'xarray', 'pandas') if m in sys.modules]; "
        "print(json.dumps({'heavy': heavy, 'family': gs_default['family'], 'has_lats': 'latitudes' in gs_default, 'opt_has_lats': 'latitudes' in gs_opt}))"
    )
    proc_un = subprocess.run(
        [sys.executable, "-B", "-c", script_un, str(un_path)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
    )
    res_un = json.loads(proc_un.stdout.strip())
    assert res_un["heavy"] == [], f"Unexpected heavy imports on unstructured grid_spec: {res_un['heavy']}"
    assert res_un["family"] == "unstructured"
    assert res_un["has_lats"] is False
    assert res_un["opt_has_lats"] is False
