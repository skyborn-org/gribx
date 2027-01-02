"""Tests for Zarr v3 ManifestStore, Icechunk commits (#197), and STAC v1.0 catalog exports (#198)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import http.client
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    return env


def _grid_meta(
    *,
    ni: int = 8,
    nj: int = 5,
    lat_first: float = 20.0,
    lat_last: float = 0.0,
    lon_first: float = 0.0,
    lon_last: float = 35.0,
    di: float = 5.0,
    dj: float = 5.0,
) -> dict[str, Any]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat_first,
        "latitudeOfLastGridPointInDegrees": lat_last,
        "longitudeOfFirstGridPointInDegrees": lon_first,
        "longitudeOfLastGridPointInDegrees": lon_last,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0 if lat_first >= lat_last else 1,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }


def _make_field_f64(
    seed: float,
    *,
    ni: int = 8,
    nj: int = 5,
    with_nan: bool = False,
) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    arr = seed + 0.37 * jj + 0.19 * ii
    if with_nan:
        arr[0, 0] = np.nan
        arr[-1, -1] = np.nan
    return arr


def _encode_msg(
    vals: np.ndarray,
    *,
    short_name: str,
    date: int,
    time: int = 0,
    step: int = 0,
    type_of_level: str = "isobaricInhPa",
    level: float = 500.0,
    packing: str = "simple",
    bits_per_value: int = 24,
    grid_meta: dict[str, Any] | None = None,
) -> bytes:
    gm = grid_meta or _grid_meta(ni=vals.shape[1], nj=vals.shape[0])
    return gribx.encode_grib2_message(
        vals.ravel(),
        {
            **gm,
            "shortName": short_name,
            "typeOfLevel": type_of_level,
            "level": level,
            "dataDate": date,
            "dataTime": time,
            "forecastTime": step,
        },
        packing=packing,
        bits_per_value=bits_per_value,
    )


class _MockIcechunkStore:
    def __init__(self, snapshot_data: dict[str, Any] | None = None) -> None:
        state = snapshot_data or {"bytes": {}, "vrefs": {}}
        self.bytes_map: dict[str, bytes] = dict(state["bytes"])
        self.vrefs: dict[str, tuple[str, int, int]] = dict(state["vrefs"])

    def exists(self, key: str) -> bool:
        return key in self.bytes_map or key in self.vrefs

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.exists(key)

    def __setitem__(self, key: str, value: bytes) -> None:
        self.bytes_map[key] = bytes(value)

    def set_virtual_ref(self, key: str, location: str, *, offset: int, length: int) -> None:
        self.vrefs[key] = (location, int(offset), int(length))


class _MockIcechunkSession:
    def __init__(self, repo: _MockIcechunkRepository, branch: str) -> None:
        self._repo = repo
        self._branch = branch
        head = repo.branches.get(branch)
        snap = repo.snapshots[head] if head is not None else None
        self.store = _MockIcechunkStore(snap)
        self.committed = False

    def commit(self, message: str, *, author: str | None = None) -> str:
        snap_id = f"snap_{len(self._repo.snapshots) + 1}"
        self._repo.snapshots[snap_id] = {
            "bytes": dict(self.store.bytes_map),
            "vrefs": dict(self.store.vrefs),
            "message": message,
            "author": author,
        }
        self._repo.branches[self._branch] = snap_id
        self.committed = True
        return snap_id


class _MockIcechunkRepository:
    def __init__(self) -> None:
        self.branches: dict[str, str] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.sessions: list[_MockIcechunkSession] = []

    def writable_session(self, branch: str = "main") -> _MockIcechunkSession:
        sess = _MockIcechunkSession(self, branch)
        self.sessions.append(sess)
        return sess


def test_lazy_exports_and_zero_optional_deps_at_import(tmp_path: Path) -> None:
    assert "to_zarr_manifest_store" in gribx.__all__
    assert "commit_to_icechunk" in gribx.__all__
    assert gribx.to_zarr_manifest_store is gribx.remote.to_zarr_manifest_store
    assert gribx.commit_to_icechunk is gribx.remote.commit_to_icechunk

    f = tmp_path / "tiny.grib2"
    f.write_bytes(_encode_msg(_make_field_f64(270.0), short_name="t", date=20240501))
    cat_db = tmp_path / "cat.sqlite"
    with gribx.GribCatalog.build(f, cat_db) as cat:
        stac = cat.to_stac_collection()
        assert stac["stac_version"] == "1.0.0"

    code = f"""
import sys
import gribx
import gribx.catalog
import gribx.remote

cat = gribx.GribCatalog.open({str(cat_db)!r}, readonly=True)
try:
    col = cat.to_stac_collection()
    assert col["type"] == "Collection"
finally:
    cat.close()

forbidden = {{"zarr", "virtualizarr", "icechunk", "pystac", "xarray", "dask", "pandas", "eccodes", "cfgrib", "numpy"}}
loaded = sorted(forbidden & set(sys.modules))
assert not loaded, f"unexpected heavyweight imports: {{loaded}}"
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=20,
        env=_subproc_env(),
        check=True,
    )


def test_missing_optional_dependencies_raise_actionable_import_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grib_file = tmp_path / "sample.grib2"
    grib_file.write_bytes(_encode_msg(_make_field_f64(280.0), short_name="t", date=20240501))
    store = gribx.to_zarr_manifest_store(grib_file)

    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(ImportError, match="zarr"):
        gribx.to_zarr_manifest_store(grib_file, backend="zarr")
    with pytest.raises(ImportError, match="pip install zarr"):
        store.open_zarr()

    monkeypatch.setitem(sys.modules, "virtualizarr", None)
    with pytest.raises(ImportError, match="virtualizarr"):
        gribx.to_zarr_manifest_store(grib_file, backend="virtualizarr")
    with pytest.raises(ImportError, match="pip install virtualizarr"):
        store.to_virtualizarr()

    monkeypatch.setitem(sys.modules, "icechunk", None)
    with pytest.raises(ImportError, match="icechunk"):
        gribx.commit_to_icechunk(store, tmp_path / "icechunk_repo")

    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match="xarray"):
        store.to_xarray()


def test_manifest_store_multifile_f64_roundtrip_and_missing_chunks(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    f1 = runs / "day1.grib2"
    f2 = runs / "day2.grib2"

    t_d1_s0 = _make_field_f64(260.0, with_nan=True)
    t_d1_s6 = _make_field_f64(265.0, with_nan=True)
    t_d2_s0 = _make_field_f64(270.0, with_nan=True)
    # Day 2 step 6 intentionally omitted for 't' to verify sparse missing-chunk semantics.
    u_d1_s0 = _make_field_f64(5.0, with_nan=False)
    u_d2_s0 = _make_field_f64(10.0, with_nan=False)

    m_t10 = _encode_msg(t_d1_s0, short_name="t", date=20240601, step=0, packing="ccsds", bits_per_value=24)
    m_t16 = _encode_msg(t_d1_s6, short_name="t", date=20240601, step=6, packing="complex", bits_per_value=24)
    m_u10 = _encode_msg(u_d1_s0, short_name="u", date=20240601, step=0, packing="simple", bits_per_value=24)
    f1.write_bytes(m_t10 + m_t16 + m_u10)

    m_t20 = _encode_msg(t_d2_s0, short_name="t", date=20240602, step=0, packing="ccsds", bits_per_value=24)
    m_u20 = _encode_msg(u_d2_s0, short_name="u", date=20240602, step=0, packing="simple", bits_per_value=24)
    f2.write_bytes(m_t20 + m_u20)

    store = gribx.to_zarr_manifest_store(str(runs / "*.grib2"), dtype="float64")
    v3_manifest = store.to_zarr_v3_manifest()
    assert v3_manifest["zarr_format"] == 3
    assert v3_manifest["node_type"] == "group"
    assert v3_manifest["arrays"]["t"]["data_type"] == "float64"
    assert v3_manifest["arrays"]["t"]["shape"] == [2, 2, 5, 8]
    assert v3_manifest["arrays"]["t"]["chunk_grid"]["configuration"]["chunk_shape"] == [1, 1, 5, 8]
    assert store.codec_descriptors["t"]["codec_id"] == "gribx.grib2"
    assert store.codec_descriptors["t"]["chunks"]["0.0.0.0"]["has_jump_info"] is True

    # Exact byte-range offsets preserved without duplicating GRIB2 bytes.
    ref_t16 = store.get_chunk_ref("t", "0.1.0.0")
    assert ref_t16 is not None
    assert ref_t16["offset"] == len(m_t10)
    assert ref_t16["length"] == len(m_t16)
    assert store.read_chunk_bytes("t", "0.1.0.0") == m_t16

    # Missing chunks explicitly tracked & never fabricated.
    assert "1.1.0.0" in store.missing_chunks["t"]
    assert store.get_chunk_ref("t", "1.1.0.0") is None
    missing_arr = store.decode_chunk("t", "1.1.0.0")
    assert missing_arr.shape == (1, 1, 5, 8)
    assert np.isnan(missing_arr).all()

    with pytest.raises(ValueError, match="missing virtual chunks"):
        gribx.to_zarr_manifest_store(str(runs / "*.grib2"), strict_missing=True)

    # Direct f64 round-trip parity against GribIndex.decode_one.
    idx1 = gribx.GribIndex.open(str(f1))
    idx2 = gribx.GribIndex.open(str(f2))
    ref_00 = idx1.decode_one(0, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8)
    ref_01 = idx1.decode_one(1, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8)
    ref_10 = idx2.decode_one(0, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8)
    np.testing.assert_allclose(
        store.decode_chunk("t", "0.0.0.0")[0, 0], ref_00, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        store.decode_chunk("t", "0.1.0.0")[0, 0], ref_01, rtol=1e-11, atol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        store.decode_chunk("t", "1.0.0.0")[0, 0], ref_10, rtol=1e-11, atol=1e-12, equal_nan=True
    )

    # Virtual references JSON preserves JumpInfo and matches Kerchunk v1 schema.
    vdoc = json.loads(store.to_virtual_references_json())
    assert vdoc["version"] == 1
    assert "t/0.0.0.0" in vdoc["refs"]
    assert "t/1.1.0.0" not in vdoc["refs"]
    assert "t/0.0.0.0" in vdoc["jump_info"]

    # Optional real Zarr & xarray round-trip when installed.
    zarr_mod = pytest.importorskip("zarr")
    grp = zarr_mod.open_group(store.as_zarr_store(), mode="r")
    t_zarr = grp["t"][:]
    assert t_zarr.dtype == np.float64
    np.testing.assert_allclose(t_zarr[0, 0], ref_00, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(t_zarr[0, 1], ref_01, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(t_zarr[1, 0], ref_10, rtol=1e-11, atol=1e-12, equal_nan=True)
    assert np.isnan(t_zarr[1, 1]).all()

    pytest.importorskip("xarray")
    ds = store.to_xarray()
    np.testing.assert_allclose(ds["t"].values[0, 0], ref_00, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(ds["t"].values[1, 0], ref_10, rtol=1e-11, atol=1e-12, equal_nan=True)
    assert np.isnan(ds["t"].values[1, 1]).all()


def test_manifest_store_bundled_submessages_and_pitfall_guards(tmp_path: Path) -> None:
    bundled_path = tmp_path / "bundled.grib2"
    vals_t = _make_field_f64(275.0)
    vals_u = _make_field_f64(12.5)
    m_t = _encode_msg(vals_t, short_name="t", date=20240701)
    m_u = _encode_msg(vals_u, short_name="u", date=20240701)
    bundled_path.write_bytes(gribx.bundle_grib2_messages([m_t, m_u]))

    store = gribx.to_zarr_manifest_store(bundled_path)
    assert store.codec_descriptors["t"]["chunks"]["0.0"]["sub_index"] == 0
    assert store.codec_descriptors["u"]["chunks"]["0.0"]["sub_index"] == 1
    assert store.get_chunk_ref("t", "0.0")["offset"] == store.get_chunk_ref("u", "0.0")["offset"]
    idx = gribx.GribIndex.open(str(bundled_path))
    np.testing.assert_allclose(
        store.decode_chunk("t", "0.0"),
        idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        store.decode_chunk("u", "0.0"),
        idx.decode_one(1, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8),
        rtol=1e-11,
        atol=1e-12,
    )

    # Duplicate chunk guard (no silent overwrite unless duplicate_chunks!='error').
    dup_a = tmp_path / "dup_a.grib2"
    dup_b = tmp_path / "dup_b.grib2"
    dup_a.write_bytes(m_t)
    dup_b.write_bytes(_encode_msg(_make_field_f64(299.0), short_name="t", date=20240701))
    with pytest.raises(ValueError, match="duplicate virtual chunk"):
        gribx.to_zarr_manifest_store([dup_a, dup_b])
    store_last = gribx.to_zarr_manifest_store([dup_a, dup_b], duplicate_chunks="last")
    assert Path(dup_b).resolve().as_uri() == store_last.get_chunk_ref("t", "0.0")["path"]

    # Grid mismatch guard (no silent index corruption across incompatible grids, same OR different vars).
    diff_grid = tmp_path / "diff_grid.grib2"
    diff_grid.write_bytes(
        _encode_msg(
            _make_field_f64(250.0, ni=4, nj=3),
            short_name="t",
            date=20240702,
            grid_meta=_grid_meta(ni=4, nj=3, lat_first=10.0, lat_last=0.0, lon_first=0.0, lon_last=15.0),
        )
    )
    with pytest.raises(ValueError, match="mixed grid geometries"):
        gribx.to_zarr_manifest_store([dup_a, diff_grid])

    mixed_var_grid = tmp_path / "mixed_var_grid.grib2"
    mixed_var_grid.write_bytes(
        m_t
        + _encode_msg(
            _make_field_f64(15.0, ni=4, nj=3),
            short_name="u",
            date=20240701,
            grid_meta=_grid_meta(ni=4, nj=3, lat_first=10.0, lat_last=0.0, lon_first=0.0, lon_last=15.0),
        )
    )
    with pytest.raises(ValueError, match="mixed grid geometries"):
        gribx.to_zarr_manifest_store(mixed_var_grid)
    filtered_u = gribx.to_zarr_manifest_store(mixed_var_grid, filter_by_keys={"shortName": "u"})
    assert filtered_u.arrays["u"]["shape"] == [3, 4]


def test_manifest_store_from_remote_entries_without_specs_and_v3_dtypes(tmp_path: Path) -> None:
    raw = _encode_msg(_make_field_f64(281.25), short_name="t", date=20240805, bits_per_value=24)
    entries = [
        {"msg_index": 0, "short_name": "t", "offset": 0, "length": len(raw)},
        {"msg_index": 2, "short_name": "t", "offset": 0, "length": len(raw)},
    ]

    def mock_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range == (0, len(raw) - 1)
        return raw

    store = gribx.to_zarr_manifest_store(
        entries,
        url="https://example.invalid/no_specs.grib2",
        fetcher=mock_fetcher,
    )
    assert "0.0.0" in store.manifest["t"]
    assert "2.0.0" in store.manifest["t"]
    assert store.missing_chunks["t"] == ("1.0.0",)
    assert store.arrays["t"]["shape"] == [3, 1, 1]
    expected = gribx.GribIndex.from_bytes(raw).decode_one(0, dtype="float64", apply_alternative_row_scan=True)
    np.testing.assert_allclose(store.decode_chunk("t", "0.0.0"), expected, rtol=1e-11, atol=1e-12)

    # Verify Zarr v2->v3 dtype mapping does not misclassify <i8 as float64.
    int_vjson = json.dumps(
        {
            "version": 1,
            "refs": {
                ".zgroup": '{"zarr_format":2}',
                "idx_arr/.zarray": json.dumps(
                    {
                        "shape": [2],
                        "chunks": [1],
                        "dtype": "<i8",
                        "compressor": None,
                        "filters": None,
                        "fill_value": 0,
                        "order": "C",
                        "zarr_format": 2,
                    }
                ),
                "idx_arr/.zattrs": '{"_ARRAY_DIMENSIONS": ["x"]}',
                "idx_arr/0": ["https://example.invalid/a.bin", 0, 8],
                "idx_arr/1": ["https://example.invalid/a.bin", 8, 8],
            },
        }
    )
    int_store = gribx.to_zarr_manifest_store(int_vjson)
    assert int_store.arrays["idx_arr"]["data_type"] == "int64"


def test_manifest_store_from_remote_virtual_refs_and_fetcher(tmp_path: Path) -> None:
    vals = _make_field_f64(288.5, with_nan=True)
    raw = _encode_msg(vals, short_name="t", date=20240801, packing="ccsds", bits_per_value=24)
    idx = gribx.GribIndex.open(str(tmp_path / "ref.grib2")) if False else gribx.GribIndex.from_bytes(raw)
    ji = idx.jump_info(0)
    url = "https://example.invalid/forecast.grib2"
    vjson = gribx.to_virtual_references(
        [{"var_name": "t", "chunk_key": "0.0", "url": url, "offset": 0, "length": len(raw)}],
        specs=[
            {
                "name": "t",
                "shape": [5, 8],
                "chunks": [5, 8],
                "dtype": "<f8",
                "dims": ["latitude", "longitude"],
                "codec_id": "gribx.grib2",
            }
        ],
        jump_info={"t/0.0": ji},
    )

    calls: list[tuple[str, tuple[int, int] | None]] = []

    def mock_fetcher(req_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        calls.append((req_url, byte_range))
        assert req_url == url
        assert byte_range == (0, len(raw) - 1)
        return raw

    store = gribx.to_zarr_manifest_store(vjson, fetcher=mock_fetcher)
    decoded = store.decode_chunk("t", "0.0")
    assert calls == [(url, (0, len(raw) - 1))]
    expected = idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8)
    np.testing.assert_allclose(decoded, expected, rtol=1e-11, atol=1e-12, equal_nan=True)

    # Corrupted length <= 0 rejected cleanly.
    bad_vjson = json.dumps({"version": 1, "refs": {"t/0.0": [url, 0, 0]}})
    with pytest.raises(ValueError, match="invalid virtual chunk reference"):
        gribx.to_zarr_manifest_store(bad_vjson)


def test_commit_to_icechunk_transactional_and_overwrite_guards(tmp_path: Path) -> None:
    f1 = tmp_path / "f1.grib2"
    f2 = tmp_path / "f2.grib2"
    m1 = _encode_msg(_make_field_f64(260.0, with_nan=True), short_name="t", date=20240901, bits_per_value=24)
    m2 = _encode_msg(_make_field_f64(270.0, with_nan=True), short_name="t", date=20240902, bits_per_value=24)
    f1.write_bytes(m1)
    f2.write_bytes(m2)

    repo = _MockIcechunkRepository()
    receipt = gribx.commit_to_icechunk(
        [f1, f2],
        repo,
        branch="main",
        message="Initial GRIB2 virtual commit",
        author="test-bot",
    )
    assert receipt["snapshot_id"] == "snap_1"
    assert receipt["virtual_chunks_committed"] == 2
    assert "t" in receipt["arrays"]

    snap = repo.snapshots["snap_1"]
    assert "t/c/0/0/0" in snap["vrefs"]
    assert "t/c/1/0/0" in snap["vrefs"]
    assert "t/zarr.json" in snap["bytes"]
    # Verify NO Zarr v2 keys or v2 inline coordinate chunk keys leaked into Icechunk Zarr v3 store.
    for stored_key in snap["bytes"]:
        assert not stored_key.endswith((".zgroup", ".zmetadata", ".zarray", ".zattrs"))
        assert (
            stored_key == "zarr.json"
            or stored_key.endswith("/zarr.json")
            or "/c/" in stored_key
            or stored_key.endswith("/c")
        )
    assert "latitude/c/0" in snap["bytes"]
    assert "latitude/0" not in snap["bytes"]

    # Read back committed virtual byte ranges & validate f64 parity.
    for key, orig_path in (("t/c/0/0/0", f1), ("t/c/1/0/0", f2)):
        loc, off, ln = snap["vrefs"][key]
        assert loc == orig_path.resolve().as_uri()
        with open(orig_path, "rb") as fh:
            fh.seek(off)
            chunk_bytes = fh.read(ln)
        c_idx = gribx.GribIndex.from_bytes(chunk_bytes)
        d_idx = gribx.GribIndex.open(str(orig_path))
        np.testing.assert_allclose(
            c_idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True),
            d_idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True),
            rtol=1e-11,
            atol=1e-12,
            equal_nan=True,
        )

    # Default mode="error" refuses silent overwrite and does NOT commit.
    with pytest.raises(FileExistsError, match="already exists"):
        gribx.commit_to_icechunk([f1, f2], repo, branch="main")
    assert len(repo.snapshots) == 1
    assert repo.sessions[-1].committed is False

    # Explicit mode="overwrite" creates a new transactional snapshot.
    receipt2 = gribx.commit_to_icechunk([f1, f2], repo, branch="main", mode="overwrite")
    assert receipt2["snapshot_id"] == "snap_2"
    assert len(repo.snapshots) == 2

    # Explicit mode="append" adds a new variable without overwriting existing 't' (also on mapping-only store).
    f3 = tmp_path / "f3.grib2"
    f3.write_bytes(_encode_msg(_make_field_f64(15.0), short_name="u", date=20240901))
    receipt3 = gribx.commit_to_icechunk(f3, repo, branch="main", mode="append")
    assert receipt3["snapshot_id"] == "snap_3"
    snap3 = repo.snapshots["snap_3"]
    assert "t/c/0/0/0" in snap3["vrefs"]
    assert "u/c/0/0" in snap3["vrefs"]

    # Verify mapping-only store (__contains__ without .exists()) respects mode="append" without overwriting.
    class _MappingOnlyStore:
        def __init__(self) -> None:
            self.data: dict[str, bytes] = {"t/zarr.json": b"KEEP_META", "t/c/0/0/0": b"KEEP_CHUNK"}
            self.vrefs: dict[str, tuple[str, int, int]] = {"t/c/0/0/0": ("file:///orig", 0, 10)}

        def __contains__(self, key: object) -> bool:
            return key in self.data or key in self.vrefs

        def __setitem__(self, key: str, val: bytes) -> None:
            self.data[key] = bytes(val)

        def set_virtual_ref(self, key: str, loc: str, *, offset: int, length: int) -> None:
            self.vrefs[key] = (loc, offset, length)

    class _MappingSession:
        def __init__(self) -> None:
            self.store = _MappingOnlyStore()

        def commit(self, msg: str) -> str:
            return "snap_map"

    class _MappingRepo:
        def __init__(self) -> None:
            self.session = _MappingSession()

        def writable_session(self, branch: str = "main") -> _MappingSession:
            return self.session

    map_repo = _MappingRepo()
    gribx.commit_to_icechunk([f1, f2], map_repo, mode="append")
    assert map_repo.session.store.data["t/zarr.json"] == b"KEEP_META"
    assert map_repo.session.store.vrefs["t/c/0/0/0"] == ("file:///orig", 0, 10)
    assert "t/c/1/0/0" in map_repo.session.store.vrefs


def test_catalog_stac_v1_collection_and_items(tmp_path: Path) -> None:
    data_dir = tmp_path / "stac_data"
    data_dir.mkdir()
    f1 = data_dir / "fc_20240301.grib2"
    f2 = data_dir / "fc_20240302.grib2"
    gm = _grid_meta(ni=8, nj=5, lat_first=40.0, lat_last=20.0, lon_first=10.0, lon_last=45.0, di=5.0, dj=5.0)
    f1.write_bytes(
        _encode_msg(_make_field_f64(260.0), short_name="t", date=20240301, time=0, step=6, grid_meta=gm)
        + _encode_msg(_make_field_f64(10.0), short_name="u", date=20240301, time=0, step=12, grid_meta=gm)
    )
    f2.write_bytes(
        _encode_msg(_make_field_f64(265.0), short_name="t", date=20240302, time=1200, step=6, grid_meta=gm)
    )

    db_path = tmp_path / "stac.sqlite"
    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        col = cat.to_stac_collection(collection_id="ecmwf-sample", include_items=True)
        # Ensure strict JSON serializability.
        col = json.loads(json.dumps(col))
        assert col["stac_version"] == "1.0.0"
        assert col["type"] == "Collection"
        assert col["id"] == "ecmwf-sample"
        assert col["extent"]["spatial"]["bbox"] == [[10.0, 20.0, 45.0, 40.0]]
        assert col["extent"]["temporal"]["interval"] == [["2024-03-01T06:00:00Z", "2024-03-02T18:00:00Z"]]
        assert col["summaries"]["grib:message_count"] == 3
        assert col["summaries"]["grib:file_count"] == 2
        assert col["summaries"]["grib:shortName"] == ["t", "u"]
        assert col["summaries"]["forecast:reference_time"] == [
            "2024-03-01T00:00:00Z",
            "2024-03-02T12:00:00Z",
        ]
        assert col["summaries"]["forecast:horizon"] == ["PT12H", "PT6H"]
        assert len(col["links"]) == 2
        assert all(lk["rel"] == "item" for lk in col["links"])
        assert len(col["assets"]) == 2
        for asset in col["assets"].values():
            assert asset["href"].startswith("file://")
            assert asset["roles"] == ["data"]
            assert asset["type"] == "application/wmo-GRIB2"

        items = cat.to_stac_items(collection_id="ecmwf-sample", group_by="file")
        assert len(items) == 2
        it0 = items[0]
        assert it0["stac_version"] == "1.0.0"
        assert it0["type"] == "Feature"
        assert it0["collection"] == "ecmwf-sample"
        assert it0["bbox"] == [10.0, 20.0, 45.0, 40.0]
        assert it0["geometry"]["type"] == "Polygon"
        assert it0["properties"]["datetime"] is None
        assert it0["properties"]["start_datetime"] == "2024-03-01T06:00:00Z"
        assert it0["properties"]["end_datetime"] == "2024-03-01T12:00:00Z"
        assert it0["properties"]["forecast:reference_time"] == "2024-03-01T00:00:00Z"

        single_item = cat.to_stac_item(date=20240302)
        assert single_item["properties"]["datetime"] == "2024-03-02T18:00:00Z"
        assert single_item["properties"]["forecast:horizon"] == "PT6H"


def test_catalog_stac_antimeridian_prime_meridian_global_and_empty(tmp_path: Path) -> None:
    # 1. Prime-meridian crossing in [0, 360]: lon 350..10 must become [-10, 10], NOT [-180, 180] or [0, 355].
    pm_file = tmp_path / "pm.grib2"
    pm_gm = _grid_meta(
        ni=5, nj=3, lat_first=10.0, lat_last=0.0, lon_first=350.0, lon_last=10.0, di=5.0, dj=5.0
    )
    pm_file.write_bytes(
        _encode_msg(_make_field_f64(270.0, ni=5, nj=3), short_name="t", date=20240401, grid_meta=pm_gm)
    )
    with gribx.GribCatalog.build(pm_file, tmp_path / "pm.sqlite") as cat:
        col_pm = cat.to_stac_collection()
        assert col_pm["extent"]["spatial"]["bbox"] == [[-10.0, 0.0, 10.0, 10.0]]

    # 2. Antimeridian crossing in [0, 360]: lon 170..190 -> RFC 7946 [170, -170] & split MultiPolygon.
    am_file = tmp_path / "am.grib2"
    am_gm = _grid_meta(
        ni=5, nj=3, lat_first=15.0, lat_last=-5.0, lon_first=170.0, lon_last=190.0, di=5.0, dj=10.0
    )
    am_file.write_bytes(
        _encode_msg(_make_field_f64(270.0, ni=5, nj=3), short_name="t", date=20240401, grid_meta=am_gm)
    )
    with gribx.GribCatalog.build(am_file, tmp_path / "am.sqlite") as cat:
        col_am = cat.to_stac_collection()
        assert col_am["extent"]["spatial"]["bbox"] == [[170.0, -5.0, -170.0, 15.0]]
        col_split = cat.to_stac_collection(split_antimeridian=True)
        assert col_split["extent"]["spatial"]["bbox"] == [
            [170.0, -5.0, 180.0, 15.0],
            [-180.0, -5.0, -170.0, 15.0],
        ]
        item_am = cat.to_stac_item()
        assert item_am["bbox"] == [170.0, -5.0, -170.0, 15.0]
        assert item_am["geometry"]["type"] == "MultiPolygon"
        assert len(item_am["geometry"]["coordinates"]) == 2

    # 3. Two separate files flanking the antimeridian ([170, 180] and [-180, -170]) merge cleanly.
    flank_dir = tmp_path / "flank"
    flank_dir.mkdir()
    (flank_dir / "w.grib2").write_bytes(
        _encode_msg(
            _make_field_f64(270.0, ni=3, nj=2),
            short_name="t",
            date=20240401,
            grid_meta=_grid_meta(
                ni=3, nj=2, lat_first=10.0, lat_last=0.0, lon_first=170.0, lon_last=180.0, di=5.0, dj=10.0
            ),
        )
    )
    (flank_dir / "e.grib2").write_bytes(
        _encode_msg(
            _make_field_f64(272.0, ni=3, nj=2),
            short_name="t",
            date=20240401,
            grid_meta=_grid_meta(
                ni=3, nj=2, lat_first=10.0, lat_last=0.0, lon_first=-180.0, lon_last=-170.0, di=5.0, dj=10.0
            ),
        )
    )
    with gribx.GribCatalog.build(flank_dir, tmp_path / "flank.sqlite") as cat:
        col_flank = cat.to_stac_collection()
        assert col_flank["extent"]["spatial"]["bbox"] == [[170.0, 0.0, -170.0, 10.0]]

    # 4. Global [0, 360) grid -> [-180, 180].
    glob_file = tmp_path / "global.grib2"
    glob_gm = _grid_meta(
        ni=36, nj=19, lat_first=90.0, lat_last=-90.0, lon_first=0.0, lon_last=350.0, di=10.0, dj=10.0
    )
    glob_file.write_bytes(
        _encode_msg(_make_field_f64(270.0, ni=36, nj=19), short_name="t", date=20240401, grid_meta=glob_gm)
    )
    with gribx.GribCatalog.build(glob_file, tmp_path / "glob.sqlite") as cat:
        col_glob = cat.to_stac_collection()
        assert col_glob["extent"]["spatial"]["bbox"] == [[-180.0, -90.0, 180.0, 90.0]]

    # 5. Empty & partial catalogs handle missing rows/files cleanly.
    with gribx.GribCatalog(":memory:") as empty_cat:
        empty_col = empty_cat.to_stac_collection()
        assert empty_col["stac_version"] == "1.0.0"
        assert empty_col["extent"]["temporal"]["interval"] == [[None, None]]
        assert empty_col["summaries"]["grib:message_count"] == 0
        assert empty_col["summaries"]["grib:spatial_extent_inferred"] is False
        empty_item = empty_cat.to_stac_item()
        assert empty_item["geometry"] is None
        assert "bbox" not in empty_item

    # Partial catalog: delete indexed file from disk and verify STAC export succeeds gracefully.
    pm_file.unlink()
    with gribx.GribCatalog.open(tmp_path / "pm.sqlite", readonly=True) as partial_cat:
        partial_col = partial_cat.to_stac_collection()
        assert partial_col["summaries"]["grib:message_count"] == 1
        assert partial_col["summaries"]["grib:spatial_extent_inferred"] is False


def test_to_zarr_manifest_store_wave_spectra_multi_bin(tmp_path: Path) -> None:
    wp = tmp_path / "wave_multi.grib2"
    expected: dict[tuple[int, int], np.ndarray] = {}
    with gribx.GribWriter(wp, pdt=99, bits_per_value=24) as w:
        for dn in (1, 2):
            for fn in (1, 2):
                arr = np.full((3, 4), float(dn * 10 + fn), dtype=np.float64)
                expected[(dn, fn)] = arr
                w.write(
                    arr,
                    discipline=10,
                    parameterCategory=0,
                    parameterNumber=3,
                    dataDate=20260315,
                    dataTime=600,
                    startStep=0,
                    gridType="regular_ll",
                    Ni=4,
                    Nj=3,
                    latitudeOfFirstGridPointInDegrees=2.0,
                    longitudeOfFirstGridPointInDegrees=0.0,
                    latitudeOfLastGridPointInDegrees=0.0,
                    longitudeOfLastGridPointInDegrees=3.0,
                    iDirectionIncrementInDegrees=1.0,
                    jDirectionIncrementInDegrees=1.0,
                    waveDirectionNumber=dn,
                    waveFrequencyNumber=fn,
                    waveDirections=[0.0, 90.0],
                    waveFrequencies=[0.1, 0.2],
                )

    store = gribx.to_zarr_manifest_store(wp)
    vname = next(
        k
        for k in store.arrays
        if k
        not in (
            "latitude",
            "longitude",
            "time",
            "step",
            "valid_time",
            "surface",
            "unknown",
            "directionNumber",
            "frequencyNumber",
        )
    )
    vmeta = store.arrays[vname]
    assert vmeta["dimension_names"] == ["directionNumber", "frequencyNumber", "latitude", "longitude"]
    assert vmeta["shape"] == [2, 2, 3, 4]
    assert vmeta["chunk_grid"]["configuration"]["chunk_shape"] == [1, 1, 3, 4]

    for di, dn in enumerate((1, 2)):
        for fi, fn in enumerate((1, 2)):
            chunk = store.decode_chunk(vname, f"{di}.{fi}.0.0")
            assert chunk.shape == (1, 1, 3, 4)
            np.testing.assert_allclose(chunk[0, 0], expected[(dn, fn)], rtol=1e-5, atol=1e-5)

    zarr = pytest.importorskip("zarr")
    if int(zarr.__version__.split(".", 1)[0]) >= 3:
        pytest.importorskip("xarray")
        ds = store.to_xarray()
        try:
            assert ds[vname].dims == ("directionNumber", "frequencyNumber", "latitude", "longitude")
            assert ds[vname].shape == (2, 2, 3, 4)
            assert list(ds.coords["directionNumber"].values) == [1, 2]
            assert list(ds.coords["frequencyNumber"].values) == [1, 2]
            for di, dn in enumerate((1, 2)):
                for fi, fn in enumerate((1, 2)):
                    np.testing.assert_allclose(
                        ds[vname].isel(directionNumber=di, frequencyNumber=fi).values,
                        expected[(dn, fn)],
                        rtol=1e-5,
                        atol=1e-5,
                    )
        finally:
            ds.close()


def _start_range_http_server(
    payload: bytes,
    *,
    delay_s: float = 0.0,
    keep_alive: bool = False,
) -> tuple[socketserver.TCPServer, str, dict[str, int]]:
    stats = {"in_flight": 0, "peak": 0, "requests": 0, "connections": 0}
    stats_lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1" if keep_alive else "HTTP/1.0"

        def setup(self) -> None:
            super().setup()
            with stats_lock:
                stats["connections"] += 1

        def do_GET(self) -> None:
            with stats_lock:
                stats["in_flight"] += 1
                stats["requests"] += 1
                if stats["in_flight"] > stats["peak"]:
                    stats["peak"] = stats["in_flight"]
            try:
                if delay_s > 0.0:
                    time.sleep(delay_s)
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    s_str, e_str = rng[6:].split("-", 1)
                    start = int(s_str)
                    end = int(e_str) if e_str else len(payload) - 1
                    chunk = payload[start : end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    if keep_alive:
                        self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    if keep_alive:
                        self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        self.wfile.write(payload)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
            finally:
                with stats_lock:
                    stats["in_flight"] -= 1

        def log_message(self, format: str, *args: object) -> None:
            pass

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        block_on_close = False

        def handle_error(self, request: object, client_address: object) -> None:
            return

    srv = _ThreadedServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{port}/forecast.grib2", stats


def test_zarr_v3_manifest_adapter_equivalence_local_http_missing_and_byte_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zarr_mod = pytest.importorskip("zarr")
    if int(zarr_mod.__version__.split(".", 1)[0]) < 3:
        pytest.skip("requires Zarr v3")
    pytest.importorskip("xarray")
    from zarr.core.buffer import default_buffer_prototype

    # 1. Local multi-chunk manifest with a missing NaN chunk.
    runs = tmp_path / "local_runs"
    runs.mkdir()
    f1 = runs / "day1.grib2"
    f2 = runs / "day2.grib2"
    m00 = _encode_msg(_make_field_f64(260.0, with_nan=True), short_name="t", date=20240601, step=0)
    m01 = _encode_msg(_make_field_f64(265.0, with_nan=True), short_name="t", date=20240601, step=6)
    m10 = _encode_msg(_make_field_f64(270.0, with_nan=True), short_name="t", date=20240602, step=0)
    f1.write_bytes(m00 + m01)
    f2.write_bytes(m10)

    local_store = gribx.to_zarr_manifest_store(str(runs / "*.grib2"), dtype="float64")
    adapter = local_store.as_zarr_store()
    proto = default_buffer_prototype()

    # Metadata & inline coordinate keys resolve synchronously without calling asyncio.to_thread.
    orig_to_thread = asyncio.to_thread

    async def _forbid_to_thread(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("metadata key must not offload to worker thread")

    monkeypatch.setattr(asyncio, "to_thread", _forbid_to_thread)

    async def _check_meta_sync() -> None:
        root_buf = await adapter.get("zarr.json", proto)
        arr_buf = await adapter.get("t/zarr.json", proto)
        coord_buf = await adapter.get("latitude/c/0", proto)
        v2_buf = await adapter.get(".zgroup", proto)
        v2_arr_buf = await adapter.get("t/.zarray", proto)
        unk_chunk_buf = await adapter.get("t/c/9/9/0/0", proto)
        unk_var_buf = await adapter.get("unknown_var/c/0", proto)
        assert root_buf is not None and root_buf.to_bytes() == local_store["zarr.json"]
        assert arr_buf is not None and arr_buf.to_bytes() == local_store["t/zarr.json"]
        assert coord_buf is not None and coord_buf.to_bytes() == local_store["latitude/c/0"]
        assert v2_buf is None
        assert v2_arr_buf is None
        assert unk_chunk_buf is None
        assert unk_var_buf is None

    asyncio.run(_check_meta_sync())
    monkeypatch.setattr(asyncio, "to_thread", orig_to_thread)

    # Direct get_partial_values parity (chunks, missing NaN chunk, unknown key, byte-range slices, generator input).
    sync_00 = local_store["t/c/0/0/0/0"]
    sync_01 = local_store["t/c/0/1/0/0"]
    sync_10 = local_store["t/c/1/0/0/0"]
    sync_11_nan = local_store["t/c/1/1/0/0"]

    async def _check_partial_and_guards() -> None:
        assert await adapter.get_partial_values(proto, []) == []
        req_specs = (
            ("t/c/0/0/0/0", None),
            ("t/c/0/1/0/0", (8, 32)),
            ("t/c/1/0/0/0", SimpleNamespace(start=0, end=16)),
            ("t/c/1/0/0/0", SimpleNamespace(offset=16)),
            ("t/c/1/0/0/0", SimpleNamespace(suffix=24)),
            ("t/c/1/1/0/0", None),
            ("t/c/9/9/0/0", None),
            ("t/.zattrs", None),
        )
        # Pass generator to verify get_partial_values materializes iterables safely.
        results = await adapter.get_partial_values(proto, (item for item in req_specs))
        assert len(results) == len(req_specs)
        assert results[0].to_bytes() == sync_00
        assert results[1].to_bytes() == sync_01[8:32]
        assert results[2].to_bytes() == sync_10[0:16]
        assert results[3].to_bytes() == sync_10[16:]
        assert results[4].to_bytes() == sync_10[-24:]
        assert results[5].to_bytes() == sync_11_nan
        assert results[6] is None
        assert results[7] is None

        with pytest.raises(PermissionError):
            await adapter.set("t/c/0/0/0/0", results[0])
        with pytest.raises(PermissionError):
            await adapter.delete("t/c/0/0/0/0")

    asyncio.run(_check_partial_and_guards())

    # open_zarr() and to_xarray() parity against synchronous decode_chunk.
    grp = local_store.open_zarr()
    t_zarr = grp["t"][:]
    ds = local_store.to_xarray()
    try:
        t_xr = ds["t"].values
    finally:
        ds.close()
    for ci, cj in ((0, 0), (0, 1), (1, 0), (1, 1)):
        expected = local_store.decode_chunk("t", f"{ci}.{cj}.0.0")[0, 0]
        np.testing.assert_allclose(t_zarr[ci, cj], expected, rtol=0.0, atol=0.0, equal_nan=True)
        np.testing.assert_allclose(t_xr[ci, cj], expected, rtol=0.0, atol=0.0, equal_nan=True)

    # 2. Remote HTTP URL parity over a real threaded HTTP server.
    payload = m00 + m01 + m10
    spans = [(0, len(m00)), (len(m00), len(m01)), (len(m00) + len(m01), len(m10))]
    srv, url, stats = _start_range_http_server(payload)
    try:
        vjson = gribx.to_virtual_references(
            [
                {"var_name": "t", "chunk_key": f"{i}.0.0", "url": url, "offset": off, "length": ln}
                for i, (off, ln) in enumerate(spans)
            ],
            specs=[
                {
                    "name": "t",
                    "shape": [3, 5, 8],
                    "chunks": [1, 5, 8],
                    "dtype": "<f8",
                    "dims": ["step", "latitude", "longitude"],
                    "codec_id": "gribx.grib2",
                }
            ],
        )
        remote_store = gribx.to_zarr_manifest_store(vjson)
        remote_adapter = remote_store.as_zarr_store()

        async def _check_remote_partial() -> list[Any]:
            return await remote_adapter.get_partial_values(
                proto,
                [(f"t/c/{i}/0/0", None) for i in range(3)],
            )

        remote_bufs = asyncio.run(_check_remote_partial())
        for i in range(3):
            assert remote_bufs[i].to_bytes() == remote_store[f"t/c/{i}/0/0"]

        remote_grp = remote_store.open_zarr()
        remote_ds = remote_store.to_xarray()
        try:
            for i in range(3):
                expected = remote_store.decode_chunk("t", f"{i}.0.0")[0]
                np.testing.assert_allclose(remote_grp["t"][i], expected, rtol=0.0, atol=0.0, equal_nan=True)
                np.testing.assert_allclose(
                    remote_ds["t"].values[i], expected, rtol=0.0, atol=0.0, equal_nan=True
                )
        finally:
            remote_ds.close()
        assert stats["requests"] >= 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_zarr_v3_manifest_adapter_async_concurrency_nonblocking_and_multi_loop() -> None:
    zarr_mod = pytest.importorskip("zarr")
    if int(zarr_mod.__version__.split(".", 1)[0]) < 3:
        pytest.skip("requires Zarr v3")
    from zarr.core.buffer import default_buffer_prototype

    num_chunks = 8
    delay_s = 0.04
    msgs: list[bytes] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for i in range(num_chunks):
        msg = _encode_msg(_make_field_f64(260.0 + i), short_name="t", date=20240801, step=i * 6)
        msgs.append(msg)
        spans.append((offset, len(msg)))
        offset += len(msg)
    blob = b"".join(msgs)

    url = "https://example.invalid/async_chunks.grib2"
    vjson = gribx.to_virtual_references(
        [
            {"var_name": "t", "chunk_key": f"{i}.0.0", "url": url, "offset": off, "length": ln}
            for i, (off, ln) in enumerate(spans)
        ],
        specs=[
            {
                "name": "t",
                "shape": [num_chunks, 5, 8],
                "chunks": [1, 5, 8],
                "dtype": "<f8",
                "dims": ["step", "latitude", "longitude"],
                "codec_id": "gribx.grib2",
            }
        ],
    )

    state_lock = threading.Lock()
    state = {"in_flight": 0, "peak": 0}

    def latency_fetcher(_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        assert byte_range is not None
        with state_lock:
            state["in_flight"] += 1
            if state["in_flight"] > state["peak"]:
                state["peak"] = state["in_flight"]
        try:
            time.sleep(delay_s)
            start, end = byte_range
            return blob[start : end + 1]
        finally:
            with state_lock:
                state["in_flight"] -= 1

    # 1. Explicit max_concurrency=8 overlaps fetches and keeps the event loop responsive.
    store = gribx.to_zarr_manifest_store(vjson, fetcher=latency_fetcher, max_concurrency=8)
    adapter = store.as_zarr_store()
    proto = default_buffer_prototype()
    key_ranges = [(f"t/c/{i}/0/0", None) for i in range(num_chunks)]
    expected_bytes = [
        gribx.GribIndex.from_bytes(msgs[i])
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .astype(np.float64)
        .tobytes(order="C")
        for i in range(num_chunks)
    ]

    async def _run_with_heartbeat(
        target_adapter: Any, keys: list[tuple[str, None]]
    ) -> tuple[list[Any], float, int]:
        stop = asyncio.Event()
        ticks = 0

        async def _heartbeat() -> None:
            nonlocal ticks
            while not stop.is_set():
                await asyncio.sleep(0.005)
                ticks += 1

        hb = asyncio.create_task(_heartbeat())
        await asyncio.sleep(0)
        t0 = time.perf_counter()
        out = await target_adapter.get_partial_values(proto, keys)
        elapsed = time.perf_counter() - t0
        stop.set()
        await hb
        return out, elapsed, ticks

    state["in_flight"] = 0
    state["peak"] = 0
    out_loop1, elapsed_s, ticks = asyncio.run(_run_with_heartbeat(adapter, key_ranges))
    assert [buf.to_bytes() for buf in out_loop1] == expected_bytes
    assert ticks >= 3, f"event loop stalled during chunk reads (heartbeat ticks={ticks})"
    assert state["peak"] > 1, f"expected concurrent chunk fetches, observed peak={state['peak']}"
    assert elapsed_s < num_chunks * delay_s * 0.75, (
        f"expected concurrent execution well below sequential {num_chunks * delay_s:.3f}s, got {elapsed_s:.3f}s"
    )

    # 2. Reuse the exact same adapter across a second, distinct asyncio event loop.
    out_loop2, _, ticks_loop2 = asyncio.run(_run_with_heartbeat(adapter, key_ranges[:4]))
    assert [buf.to_bytes() for buf in out_loop2] == expected_bytes[:4]
    assert ticks_loop2 >= 2

    # 3. Custom fetcher with default max_concurrency=None safely caps concurrency to 1
    #    while still offloading off the event loop so heartbeat ticks.
    safe_store = gribx.to_zarr_manifest_store(vjson, fetcher=latency_fetcher)
    safe_adapter = safe_store.as_zarr_store()
    state["in_flight"] = 0
    state["peak"] = 0
    out_safe, _, ticks_safe = asyncio.run(_run_with_heartbeat(safe_adapter, key_ranges[:3]))
    assert [buf.to_bytes() for buf in out_safe] == expected_bytes[:3]
    assert state["peak"] == 1
    assert ticks_safe >= 3

    # 4. Explicit concurrency cap (e.g. max_concurrency=3) is strictly respected.
    capped_adapter = safe_store.as_zarr_store(max_concurrency=3)
    state["in_flight"] = 0
    state["peak"] = 0
    out_capped, _, _ = asyncio.run(_run_with_heartbeat(capped_adapter, key_ranges))
    assert [buf.to_bytes() for buf in out_capped] == expected_bytes
    assert 1 < state["peak"] <= 3

    # 5. Invalid max_concurrency values are rejected cleanly.
    with pytest.raises(ValueError, match="max_concurrency"):
        safe_store.as_zarr_store(max_concurrency=0)
    with pytest.raises(TypeError, match="max_concurrency"):
        safe_store.as_zarr_store(max_concurrency=True)

    # 6. Default manifest concurrency honors active resource_budget(num_workers=...).
    unbounded_store = gribx.to_zarr_manifest_store(vjson)
    assert unbounded_store.as_zarr_store()._max_concurrency == 8
    with gribx.resource_budget(num_workers=2):
        budgeted_adapter = unbounded_store.as_zarr_store()
        assert budgeted_adapter._max_concurrency == 2
        created_in_budget = gribx.to_zarr_manifest_store(vjson)
        assert created_in_budget._max_concurrency == 2
        assert created_in_budget.as_zarr_store()._max_concurrency == 2
    explicit_store = gribx.to_zarr_manifest_store(vjson, max_concurrency=4)
    with gribx.resource_budget(num_workers=2):
        assert explicit_store.as_zarr_store()._max_concurrency == 4


def _build_remote_chunks_manifest(
    url: str,
    num_chunks: int,
) -> tuple[bytes, list[bytes], list[tuple[int, int]], str]:
    msgs: list[bytes] = []
    spans: list[tuple[int, int]] = []
    offset = 0
    for i in range(num_chunks):
        msg = _encode_msg(_make_field_f64(260.0 + i), short_name="t", date=20240801, step=i * 6)
        msgs.append(msg)
        spans.append((offset, len(msg)))
        offset += len(msg)
    blob = b"".join(msgs)
    vjson = gribx.to_virtual_references(
        [
            {"var_name": "t", "chunk_key": f"{i}.0.0", "url": url, "offset": off, "length": ln}
            for i, (off, ln) in enumerate(spans)
        ],
        specs=[
            {
                "name": "t",
                "shape": [num_chunks, 5, 8],
                "chunks": [1, 5, 8],
                "dtype": "<f8",
                "dims": ["step", "latitude", "longitude"],
                "codec_id": "gribx.grib2",
            }
        ],
    )
    return blob, msgs, spans, vjson


def test_manifest_store_reuses_http_keepalive_connections(tmp_path: Path) -> None:
    num_chunks = 12
    blob, msgs, spans, placeholder_vjson = _build_remote_chunks_manifest(
        "http://placeholder.invalid/chunks.grib2", num_chunks
    )
    srv, url, stats = _start_range_http_server(blob, keep_alive=True)
    vjson = placeholder_vjson.replace("http://placeholder.invalid/chunks.grib2", url)
    try:
        # 1. Sequential reads reuse a single TCP connection across all 12 chunks.
        with gribx.to_zarr_manifest_store(vjson) as store:
            assert store._http_pool is None
            for i in range(num_chunks):
                raw = store.read_chunk_bytes("t", f"{i}.0.0")
                assert raw == msgs[i]
            assert stats["requests"] == num_chunks
            assert stats["connections"] == 1
            assert store._http_pool is not None
            assert len(store._http_pool._clients) == 1

        # 2. Local-file manifests and custom-fetcher stores never allocate an HTTP pool.
        local_file = tmp_path / "local_chunks.grib2"
        local_file.write_bytes(blob)
        local_vjson = placeholder_vjson.replace(
            "http://placeholder.invalid/chunks.grib2", local_file.as_uri()
        )
        local_store = gribx.to_zarr_manifest_store(local_vjson)
        assert local_store.read_chunk_bytes("t", "0.0.0") == msgs[0]
        assert local_store._http_pool is None

        custom_store = gribx.to_zarr_manifest_store(
            vjson,
            fetcher=lambda _u, rng: blob[rng[0] : rng[1] + 1],
        )
        assert custom_store.read_chunk_bytes("t", "0.0.0") == msgs[0]
        assert custom_store._http_pool is None

        # 3. Concurrent Zarr v3 and xarray reads bound TCP connections to active workers.
        zarr_mod = pytest.importorskip("zarr")
        if int(zarr_mod.__version__.split(".", 1)[0]) >= 3:
            from zarr.core.buffer import default_buffer_prototype

            stats["connections"] = 0
            stats["requests"] = 0
            with gribx.to_zarr_manifest_store(vjson, max_concurrency=3) as conc_store:
                adapter = conc_store.as_zarr_store(max_concurrency=3)
                proto = default_buffer_prototype()
                keys = [(f"t/c/{i}/0/0", None) for i in range(num_chunks)]

                async def _read_bounded() -> list[Any]:
                    loop = asyncio.get_running_loop()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                        loop.set_default_executor(executor)
                        return await adapter.get_partial_values(proto, keys)

                bufs = asyncio.run(_read_bounded())
                assert len(bufs) == num_chunks
                assert stats["requests"] == num_chunks
                assert 1 <= stats["connections"] <= 3
                assert conc_store._http_pool is not None
                assert len(conc_store._http_pool._clients) <= 3

                # Concurrent burst over the default asyncio.to_thread executor stays bounded to max_concurrency.
                stats["connections"] = 0
                stats["requests"] = 0
                with gribx.to_zarr_manifest_store(vjson, max_concurrency=3) as burst_store:
                    burst_adapter = burst_store.as_zarr_store(max_concurrency=3)
                    burst_keys = [(f"t/c/{i % num_chunks}/0/0", None) for i in range(64)]
                    burst_out = asyncio.run(burst_adapter.get_partial_values(proto, burst_keys))
                    assert len(burst_out) == 64
                    assert stats["requests"] == 64
                    assert 1 <= stats["connections"] <= 3
                    assert burst_store._http_pool is not None
                    assert len(burst_store._http_pool._idle) <= 3
                    assert len(burst_store._http_pool._active) == 0

                # Zarr open_zarr + xarray to_xarray parity on the same pooled store.
                grp = conc_store.open_zarr(max_concurrency=3)
                arr = grp["t"][:]
                ds = conc_store.to_xarray(max_concurrency=3)
                try:
                    xr_vals = ds["t"].values
                finally:
                    ds.close()
                for i in range(num_chunks):
                    expected = _make_field_f64(260.0 + i)
                    np.testing.assert_allclose(arr[i], expected, rtol=0.0, atol=1e-4)
                    np.testing.assert_allclose(xr_vals[i], expected, rtol=0.0, atol=1e-4)
                assert 1 <= stats["connections"] <= 3
                assert stats["connections"] < stats["requests"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_manifest_store_caches_s3_region_redirect(monkeypatch: pytest.MonkeyPatch) -> None:
    num_chunks = 4
    s3_url = "s3://demo-bucket/forecast/chunks.grib2"
    blob, msgs, _, vjson = _build_remote_chunks_manifest(s3_url, num_chunks)

    host_hits: dict[str, int] = {}
    hits_lock = threading.Lock()

    class _FakeResp:
        def __init__(self, status: int, headers: list[tuple[str, str]], body: bytes) -> None:
            self.status = status
            self.reason = "Moved Permanently" if status == 301 else "Partial Content"
            self._headers = headers
            self.headers = http.client.HTTPMessage()
            for k, v in headers:
                self.headers[k] = v
            self._body = body
            self.will_close = False

        def getheaders(self) -> list[tuple[str, str]]:
            return list(self._headers)

        def read(self) -> bytes:
            return self._body

    class _FakeHTTPSConnection:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout
            self._last_resp: _FakeResp | None = None

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            with hits_lock:
                host_hits[self.host] = host_hits.get(self.host, 0) + 1
            if self.host == "demo-bucket.s3.amazonaws.com":
                self._last_resp = _FakeResp(
                    301,
                    [("x-amz-bucket-region", "us-west-2"), ("Content-Length", "0")],
                    b"",
                )
                return
            assert self.host == "demo-bucket.s3.us-west-2.amazonaws.com"
            rng = (headers or {}).get("Range", "")
            assert rng.startswith("bytes=")
            s_str, e_str = rng[6:].split("-", 1)
            start, end = int(s_str), int(e_str)
            chunk = blob[start : end + 1]
            self._last_resp = _FakeResp(
                206,
                [
                    ("Content-Range", f"bytes {start}-{end}/{len(blob)}"),
                    ("Content-Length", str(len(chunk))),
                ],
                chunk,
            )

        def getresponse(self) -> _FakeResp:
            assert self._last_resp is not None
            return self._last_resp

        def close(self) -> None:
            return

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConnection)

    with gribx.to_zarr_manifest_store(vjson) as store:
        for i in range(num_chunks):
            assert store.read_chunk_bytes("t", f"{i}.0.0") == msgs[i]
        assert host_hits.get("demo-bucket.s3.amazonaws.com") == 1
        assert host_hits.get("demo-bucket.s3.us-west-2.amazonaws.com") == num_chunks

    # Concurrent threads share the cached redirect without corrupting pool state.
    host_hits.clear()
    with gribx.to_zarr_manifest_store(vjson, max_concurrency=4) as conc_store:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(
                pool.map(lambda i: conc_store.read_chunk_bytes("t", f"{i}.0.0"), range(num_chunks))
            )
        assert results == msgs
        assert host_hits.get("demo-bucket.s3.us-west-2.amazonaws.com") == num_chunks
        assert host_hits.get("demo-bucket.s3.amazonaws.com", 0) >= 1


def test_manifest_store_pickle_deepcopy_fork_and_closed_scope(tmp_path: Path) -> None:
    import copy
    import pickle

    num_chunks = 2
    blob, msgs, _, placeholder_vjson = _build_remote_chunks_manifest(
        "http://placeholder.invalid/serial.grib2", num_chunks
    )
    local_file = tmp_path / "serial.grib2"
    local_file.write_bytes(blob)
    local_vjson = placeholder_vjson.replace("http://placeholder.invalid/serial.grib2", local_file.as_uri())

    # Open local store is picklable and deepcopyable; closed store stays closed after unpickling.
    store = gribx.to_zarr_manifest_store(local_vjson)
    restored = pickle.loads(pickle.dumps(store))
    assert restored.read_chunk_bytes("t", "0.0.0") == msgs[0]
    cloned = copy.deepcopy(store)
    assert cloned.read_chunk_bytes("t", "1.0.0") == msgs[1]
    store.close()
    with pytest.raises(RuntimeError, match="closed"):
        store.read_chunk_bytes("t", "0.0.0")
    closed_restored = pickle.loads(pickle.dumps(store))
    with pytest.raises(RuntimeError, match="closed"):
        closed_restored.read_chunk_bytes("t", "0.0.0")

    # Custom-fetcher store also rejects reads after close().
    custom_store = gribx.to_zarr_manifest_store(
        local_vjson,
        fetcher=lambda _u, rng: blob[rng[0] : rng[1] + 1],
    )
    custom_store.close()
    with pytest.raises(RuntimeError, match="closed"):
        custom_store.read_chunk_bytes("t", "0.0.0")

    # Remote store remains picklable/deepcopyable even after activating its HTTP pool,
    # and post-fork child discards parent sockets instead of sharing FDs/TLS state.
    srv, url, _ = _start_range_http_server(blob, keep_alive=True)
    vjson = placeholder_vjson.replace("http://placeholder.invalid/serial.grib2", url)
    try:
        with gribx.to_zarr_manifest_store(vjson) as rstore:
            assert rstore.read_chunk_bytes("t", "0.0.0") == msgs[0]
            assert rstore._http_pool is not None
            assert len(rstore._http_pool._idle) == 1
            parent_client = rstore._http_pool._idle[0]
            r_unpickled = pickle.loads(pickle.dumps(rstore))
            try:
                assert r_unpickled._http_pool is None
                assert r_unpickled.read_chunk_bytes("t", "1.0.0") == msgs[1]
            finally:
                r_unpickled.close()

            if hasattr(os, "fork"):
                read_fd, write_fd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    try:
                        os.close(read_fd)
                        assert rstore._http_pool is not None
                        child_client, child_gen = rstore._http_pool._checkout_client()
                        rstore._http_pool._checkin_client(child_client, child_gen)
                        ok = (
                            child_client is not parent_client
                            and rstore.read_chunk_bytes("t", "1.0.0") == msgs[1]
                        )
                        os.write(write_fd, b"OK" if ok else b"FAIL")
                    except BaseException as exc:
                        os.write(write_fd, f"ERR:{exc}".encode())
                    finally:
                        os.close(write_fd)
                        os._exit(0)
                os.close(write_fd)
                child_msg = os.read(read_fd, 4096)
                os.close(read_fd)
                _, status = os.waitpid(pid, 0)
                assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
                assert child_msg == b"OK", child_msg
                assert rstore.read_chunk_bytes("t", "0.0.0") == msgs[0]
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_keepalive_error_body_retries_redirects_ssl_eof_and_proxy_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ssl
    import urllib.error

    from gribx.remote import _ThreadSafeHttpKeepAlivePool

    # 1. HTTP 401/403/404 preserve response body and do not retry; 429/503 retry and succeed.
    req_counts: dict[str, int] = {}

    class _StatusHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            req_counts[self.path] = req_counts.get(self.path, 0) + 1
            count = req_counts[self.path]
            if self.path in ("/e401", "/e403", "/e404"):
                code = int(self.path[2:])
                body = f"denied-{code}".encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path in ("/r429", "/r503") and count == 1:
                code = int(self.path[2:])
                body = b"retry-me"
                self.send_response(code)
                self.send_header("Retry-After", "0")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path in ("/redir302", "/redir307"):
                self.send_response(int(self.path[6:]))
                self.send_header("Location", "/final")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b"payload-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _StatusHandler)
    srv.daemon_threads = True
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    pool = _ThreadSafeHttpKeepAlivePool(timeout=5.0, allow_env_proxy=False)
    try:
        # Bogus proxy env vars must be ignored when allow_env_proxy=False.
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")

        for code in (401, 403, 404):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                pool.fetch(f"{base}/e{code}", None, max_retries=2, retry_backoff=0.0)
            assert exc_info.value.code == code
            assert exc_info.value.read() == f"denied-{code}".encode()
            assert req_counts[f"/e{code}"] == 1

        for code in (429, 503):
            body, _ = pool.fetch(f"{base}/r{code}", None, max_retries=2, retry_backoff=0.0)
            assert body == b"payload-ok"
            assert req_counts[f"/r{code}"] == 2

        for code in (302, 307):
            req_counts["/final"] = 0
            body, _ = pool.fetch(f"{base}/redir{code}", None, max_retries=1, retry_backoff=0.0)
            assert body == b"payload-ok"
            assert req_counts[f"/redir{code}"] == 1
            assert req_counts["/final"] == 1
    finally:
        pool.close()
        srv.shutdown()
        srv.server_close()

    # 2. Reused HTTPS socket hitting ssl.SSLEOFError reconnects once; cert error fails immediately.
    tls_calls = 0

    class _FakeTlsResp:
        status = 200
        reason = "OK"
        will_close = False
        headers = http.client.HTTPMessage()

        def getheaders(self) -> list[tuple[str, str]]:
            return [("Content-Length", "2")]

        def read(self) -> bytes:
            return b"ok"

    class _FakeTlsConn:
        def __init__(self, host: str, timeout: float | None = None) -> None:
            self.host = host
            self.timeout = timeout

        def request(self, method: str, path: str, headers: dict[str, str] | None = None) -> None:
            nonlocal tls_calls
            tls_calls += 1
            if path == "/eof" and tls_calls == 2:
                raise ssl.SSLEOFError("EOF occurred in violation of protocol")
            if path == "/cert":
                raise ssl.SSLCertVerificationError("certificate verify failed")

        def getresponse(self) -> _FakeTlsResp:
            return _FakeTlsResp()

        def close(self) -> None:
            return

    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeTlsConn)
    tls_pool = _ThreadSafeHttpKeepAlivePool(timeout=5.0, allow_env_proxy=False)
    try:
        body, _ = tls_pool.fetch("https://example.invalid/eof", None, max_retries=0, retry_backoff=0.0)
        assert body == b"ok"
        body2, _ = tls_pool.fetch("https://example.invalid/eof", None, max_retries=0, retry_backoff=0.0)
        assert body2 == b"ok"
        assert tls_calls == 3  # initial + stale EOF + fresh retry

        tls_calls = 0
        with pytest.raises(ssl.SSLCertVerificationError):
            tls_pool.fetch("https://example.invalid/cert", None, max_retries=2, retry_backoff=0.0)
        assert tls_calls == 1
    finally:
        tls_pool.close()


def test_http_keepalive_client_close_is_thread_safe() -> None:
    from gribx.remote import _HttpKeepAliveClient

    client = _HttpKeepAliveClient(timeout=2.0, allow_env_proxy=False)
    stop = threading.Event()
    errors: list[BaseException] = []

    def _mutate() -> None:
        i = 0
        while not stop.is_set():
            key = ("http", f"host-{i % 16}.invalid")
            with client._conns_lock:
                client._conns[key] = http.client.HTTPConnection(key[1], timeout=1.0)
            i += 1

    def _closer() -> None:
        for _ in range(50):
            try:
                client.close()
            except BaseException as exc:
                errors.append(exc)
                return

    t_mut = threading.Thread(target=_mutate)
    t_close = threading.Thread(target=_closer)
    t_mut.start()
    t_close.start()
    t_close.join()
    stop.set()
    t_mut.join()
    client.close()
    assert not errors


def test_manifest_store_http_pool_lifecycle_and_multi_loop_pruning() -> None:
    num_chunks = 6
    blob, msgs, _, placeholder_vjson = _build_remote_chunks_manifest(
        "http://placeholder.invalid/lifecycle.grib2", num_chunks
    )
    srv, url, _ = _start_range_http_server(blob, keep_alive=True)
    vjson = placeholder_vjson.replace("http://placeholder.invalid/lifecycle.grib2", url)
    try:
        # 1. Context manager and close() close pooled sockets and reject further remote reads.
        with gribx.to_zarr_manifest_store(vjson) as store:
            assert store.read_chunk_bytes("t", "0.0.0") == msgs[0]
            pool = store._http_pool
            assert pool is not None
            assert len(pool._clients) == 1
        assert store._http_pool is None
        assert pool._closed is True
        assert len(pool._clients) == 0
        store.close()  # idempotent
        with pytest.raises(RuntimeError, match="closed"):
            store.read_chunk_bytes("t", "1.0.0")

        # 2. GC finalizer closes the pool automatically if close() was not called.
        unclosed = gribx.to_zarr_manifest_store(vjson)
        assert unclosed.read_chunk_bytes("t", "0.0.0") == msgs[0]
        gc_pool = unclosed._http_pool
        assert gc_pool is not None
        assert gc_pool._closed is False
        del unclosed
        gc.collect()
        assert gc_pool._closed is True
        assert len(gc_pool._clients) == 0

        # 3. Discarding a Zarr v3 adapter does not close the shared store pool,
        #    and reusing one store across multiple asyncio.run loops prunes dead-thread clients.
        zarr_mod = pytest.importorskip("zarr")
        if int(zarr_mod.__version__.split(".", 1)[0]) >= 3:
            from zarr.core.buffer import default_buffer_prototype

            proto = default_buffer_prototype()
            keys = [(f"t/c/{i}/0/0", None) for i in range(4)]
            with gribx.to_zarr_manifest_store(vjson, max_concurrency=2) as shared_store:
                adapter_a = shared_store.as_zarr_store(max_concurrency=2)
                asyncio.run(adapter_a.get_partial_values(proto, keys[:2]))
                del adapter_a
                gc.collect()
                assert shared_store._http_pool is not None
                assert shared_store._http_pool._closed is False

                adapter_b = shared_store.as_zarr_store(max_concurrency=2)
                for _ in range(4):

                    async def _run_loop() -> list[Any]:
                        loop = asyncio.get_running_loop()
                        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                            loop.set_default_executor(executor)
                            return await adapter_b.get_partial_values(proto, keys)

                    out = asyncio.run(_run_loop())
                    assert len(out) == 4
                    assert len(shared_store._http_pool._clients) <= 2
    finally:
        srv.shutdown()
        srv.server_close()
