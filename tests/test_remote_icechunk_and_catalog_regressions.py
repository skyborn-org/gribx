"""Regression tests for Icechunk async/URI/codecs (#233), remote slicing/dtype/coords (#235), and catalog/FieldList matching (#242)."""

from __future__ import annotations

import asyncio
import json
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _reg_ll_meta(
    short_name: str,
    *,
    ni: int = 6,
    nj: int = 4,
    lat_first: float = 15.0,
    lat_last: float = 0.0,
    lon_first: float = 0.0,
    lon_last: float = 25.0,
    di: float = 5.0,
    dj: float = 5.0,
    date: int = 20240229,
    time: int = 0,
    step: int = 0,
    type_of_level: str = "isobaricInhPa",
    level: float = 500.0,
    j_consec: int = 0,
    alt_scan: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "shortName": short_name,
        "typeOfLevel": type_of_level,
        "level": level,
        "dataDate": date,
        "dataTime": time,
        "forecastTime": step,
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
        "jPointsAreConsecutive": j_consec,
        "alternativeRowScanning": alt_scan,
    }
    if extra:
        meta.update(extra)
    return meta


def _lambert_meta(
    short_name: str,
    *,
    nx: int = 6,
    ny: int = 4,
    j_consec: int = 0,
) -> dict[str, Any]:
    return {
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240229,
        "dataTime": 0,
        "gridType": "lambert",
        "Nx": nx,
        "Ny": ny,
        "latitudeOfFirstGridPointInDegrees": 30.0,
        "longitudeOfFirstGridPointInDegrees": 260.0,
        "LaDInDegrees": 38.5,
        "LoVInDegrees": 262.5,
        "DxInMetres": 50000.0,
        "DyInMetres": 50000.0,
        "Latin1InDegrees": 38.5,
        "Latin2InDegrees": 38.5,
        "jPointsAreConsecutive": j_consec,
    }


def _blob_with_entries(msgs: list[bytes]) -> tuple[bytes, list[dict[str, int]]]:
    entries: list[dict[str, int]] = []
    off = 0
    for idx, m in enumerate(msgs):
        entries.append({"msg_index": idx, "offset": off, "length": len(m)})
        off += len(m)
    return b"".join(msgs), entries


# ---------------------------------------------------------------------------
# Issue #233: commit_to_icechunk async store, file:/// URI parsing, zarr.json codecs
# ---------------------------------------------------------------------------


class _AsyncZarrV3Store:
    def __init__(self, snap: dict[str, Any] | None = None, *, require_buffer: bool = False) -> None:
        state = snap or {"bytes": {}, "vrefs": {}}
        self.bytes_map: dict[str, bytes] = dict(state["bytes"])
        self.vrefs: dict[str, tuple[str, int, int]] = dict(state["vrefs"])
        self.require_buffer = require_buffer

    async def exists(self, key: str) -> bool:
        await asyncio.sleep(0)
        return key in self.bytes_map or key in self.vrefs

    async def set(self, key: str, value: Any) -> None:
        await asyncio.sleep(0)
        if self.require_buffer and isinstance(value, (bytes, bytearray)):
            raise TypeError("expected Zarr Buffer, got raw bytes")
        if hasattr(value, "to_bytes"):
            self.bytes_map[key] = value.to_bytes()
        else:
            self.bytes_map[key] = bytes(value)

    async def set_virtual_ref(self, key: str, location: str, *, offset: int, length: int) -> None:
        await asyncio.sleep(0)
        self.vrefs[key] = (location, int(offset), int(length))


class _AsyncSession:
    def __init__(self, repo: _AsyncRepo, branch: str, *, require_buffer: bool = False) -> None:
        self._repo = repo
        self._branch = branch
        head = repo.branches.get(branch)
        snap = repo.snapshots[head] if head is not None else None
        self.store = _AsyncZarrV3Store(snap, require_buffer=require_buffer)
        self.committed = False

    async def commit(self, message: str, *, author: str | None = None) -> str:
        await asyncio.sleep(0)
        snap_id = f"async_snap_{len(self._repo.snapshots) + 1}"
        self._repo.snapshots[snap_id] = {
            "bytes": dict(self.store.bytes_map),
            "vrefs": dict(self.store.vrefs),
            "message": message,
            "author": author,
        }
        self._repo.branches[self._branch] = snap_id
        self.committed = True
        return snap_id


class _AsyncRepo:
    def __init__(self, *, require_buffer: bool = False) -> None:
        self.branches: dict[str, str] = {}
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.sessions: list[_AsyncSession] = []
        self.require_buffer = require_buffer

    def writable_session(self, branch: str = "main") -> _AsyncSession:
        sess = _AsyncSession(self, branch, require_buffer=self.require_buffer)
        self.sessions.append(sess)
        return sess


def test_commit_to_icechunk_async_store_codecs_and_missing_writer(tmp_path: Path) -> None:
    f = tmp_path / "sample.grib2"
    vals = np.linspace(260.0, 280.0, 24, dtype=np.float64).reshape(4, 6)
    msg = gribx.encode_grib2_message(
        vals,
        _reg_ll_meta("t", packing="simple") if False else _reg_ll_meta("t"),
        packing="simple",
        bits_per_value=24,
    )
    f.write_bytes(msg)

    repo = _AsyncRepo()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        receipt = gribx.commit_to_icechunk(f, repo, branch="main", author="ci-test")

    unawaited = [
        w for w in caught if issubclass(w.category, RuntimeWarning) and "was never awaited" in str(w.message)
    ]
    assert not unawaited
    assert receipt["snapshot_id"] == "async_snap_1"
    assert receipt["virtual_chunks_committed"] == 1

    snap = repo.snapshots["async_snap_1"]
    assert "zarr.json" in snap["bytes"]
    assert "t/zarr.json" in snap["bytes"]
    assert "latitude/c/0" in snap["bytes"]
    assert "t/c/0/0" in snap["vrefs"]

    # Zarr v3 metadata must preserve the full GRIB codec pipeline rather than stripped bytes-only codecs.
    t_meta = json.loads(snap["bytes"]["t/zarr.json"].decode("utf-8"))
    codec_names = [c["name"] for c in t_meta["codecs"]]
    assert codec_names == ["bytes", "gribx.grib2"]
    assert t_meta["codecs"][1]["configuration"]["bits_per_value"] == 24

    # mode="error" checks async exists cleanly without spurious FileExistsError on initial commit,
    # and raises FileExistsError on duplicate commit without unawaited-coroutine warnings.
    with warnings.catch_warnings(record=True) as caught_dup:
        warnings.simplefilter("always")
        with pytest.raises(FileExistsError, match="already exists"):
            gribx.commit_to_icechunk(f, repo, branch="main", mode="error")
    assert not [
        w
        for w in caught_dup
        if issubclass(w.category, RuntimeWarning) and "was never awaited" in str(w.message)
    ]
    assert len(repo.snapshots) == 1

    receipt2 = gribx.commit_to_icechunk(f, repo, branch="main", mode="overwrite")
    assert receipt2["snapshot_id"] == "async_snap_2"

    # Store without any metadata writer must fail explicitly rather than committing zero metadata.
    class _NoWriterStore:
        def exists(self, key: str) -> bool:
            return False

        def set_virtual_ref(self, key: str, location: str, *, offset: int, length: int) -> None:
            raise AssertionError("set_virtual_ref must not run when store cannot persist metadata")

    class _NoWriterRepo:
        def writable_session(self, branch: str = "main") -> Any:
            return types.SimpleNamespace(store=_NoWriterStore(), commit=lambda msg: "never")

    with pytest.raises(TypeError, match="set_sync"):
        gribx.commit_to_icechunk(f, _NoWriterRepo())

    # If zarr is installed, verify automatic Zarr Buffer adaptation on stores rejecting raw bytes.
    zarr_mod = pytest.importorskip("zarr")
    if int(str(getattr(zarr_mod, "__version__", "2")).split(".", 1)[0]) >= 3:
        buf_repo = _AsyncRepo(require_buffer=True)
        buf_receipt = gribx.commit_to_icechunk(f, buf_repo, branch="main")
        assert buf_receipt["virtual_chunks_committed"] == 1
        assert "t/zarr.json" in buf_repo.snapshots["async_snap_1"]["bytes"]


def test_commit_to_icechunk_file_uri_prefix_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_containers: list[tuple[str, tuple[str, str]]] = []

    class _FakeRepoConfig:
        @classmethod
        def default(cls) -> _FakeRepoConfig:
            return cls()

        def set_virtual_chunk_container(self, container: tuple[str, tuple[str, str]]) -> None:
            recorded_containers.append(container)

    fake_store = _AsyncZarrV3Store()
    fake_session = types.SimpleNamespace(store=fake_store, commit=lambda msg: "fake_snap")
    fake_repo = types.SimpleNamespace(writable_session=lambda branch="main": fake_session)

    fake_icechunk = types.SimpleNamespace(
        RepositoryConfig=_FakeRepoConfig,
        VirtualChunkContainer=lambda prefix, store: (prefix, store),
        local_filesystem_store=lambda path: ("local_store", path),
        http_store=lambda prefix: ("http_store", prefix),
        local_filesystem_storage=lambda path: ("local_storage", path),
        Repository=types.SimpleNamespace(open_or_create=lambda storage, config=None: fake_repo),
    )
    monkeypatch.setitem(sys.modules, "icechunk", fake_icechunk)

    vrefs_json = json.dumps(
        {
            "version": 1,
            "refs": {
                ".zgroup": '{"zarr_format":2}',
                "t/.zarray": json.dumps(
                    {
                        "shape": [3, 4, 6],
                        "chunks": [1, 4, 6],
                        "dtype": "<f8",
                        "compressor": None,
                        "filters": [{"id": "gribx.grib2"}],
                        "fill_value": "NaN",
                        "order": "C",
                        "zarr_format": 2,
                    }
                ),
                "t/.zattrs": '{"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"]}',
                "t/0.0.0": ["file:///foo.grib2", 0, 128],
                "t/1.0.0": ["file:///tmp/my%20data/bar.grib2", 0, 128],
                "t/2.0.0": ["https://example.invalid/grib/baz.grib2?token=abc", 0, 128],
            },
        }
    )

    store = gribx.to_zarr_manifest_store(vrefs_json)
    receipt = gribx.commit_to_icechunk(store, tmp_path / "repo")
    assert receipt["snapshot_id"] == "fake_snap"
    assert ("file:///", ("local_store", "/")) in recorded_containers
    assert ("file:///tmp/my%20data/", ("local_store", "/tmp/my data/")) in recorded_containers
    assert (
        "https://example.invalid/grib/",
        ("http_store", "https://example.invalid/grib/"),
    ) in recorded_containers


# ---------------------------------------------------------------------------
# Issue #235: regional slicing jPointsAreConsecutive=1, mixed grids, values_dtype, None/wave dims
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alt_scan", [0, 1])
def test_open_remote_sliced_j_points_are_consecutive_regular_ll_and_lambert(
    tmp_path: Path,
    alt_scan: int,
) -> None:
    ni, nj = 6, 4
    vals_col = np.arange(ni * nj, dtype=np.float32).reshape(ni, nj) + 10.0
    msg_ll = gribx.encode_grib2_message(
        vals_col,
        _reg_ll_meta("t", ni=ni, nj=nj, j_consec=1, alt_scan=alt_scan),
        packing="simple",
        bits_per_value=16,
    )
    p_ll = tmp_path / f"jconsec_ll_{alt_scan}.grib2"
    p_ll.write_bytes(msg_ll)
    ds_local_ll = xr.open_dataset(p_ll, engine="gribx")
    entries_ll = [{"msg_index": 0, "offset": 0, "length": len(msg_ll)}]

    try:
        for lat_sel, lon_sel in (
            ((5.0, 15.0), (5.0, 20.0)),
            (slice(1, 3), slice(1, 5)),
            (slice(3, 0, -1), slice(5, 1, -2)),
        ):
            ds_rem = gribx.open_remote(
                "https://example.invalid/jconsec_ll.grib2",
                entries=entries_ll,
                lat_slice=lat_sel,
                lon_slice=lon_sel,
                fetcher=lambda _u, s, e: msg_ll[s : e + 1],
            )
            ds_async = asyncio.run(
                gribx.open_remote_async(
                    "https://example.invalid/jconsec_ll.grib2",
                    entries=entries_ll,
                    lat_slice=lat_sel,
                    lon_slice=lon_sel,
                    fetcher=lambda _u, s, e: msg_ll[s : e + 1],
                )
            )
            if isinstance(lat_sel, tuple):
                expected = ds_local_ll["t"].sel(
                    latitude=slice(lat_sel[1], lat_sel[0]),
                    longitude=slice(lon_sel[0], lon_sel[1]),
                )
            else:
                expected = ds_local_ll["t"].isel(latitude=lat_sel, longitude=lon_sel)
            assert ds_rem["t"].dims == ("longitude", "latitude")
            assert ds_rem["t"].shape == expected.shape
            np.testing.assert_array_equal(ds_rem["latitude"].values, expected["latitude"].values)
            np.testing.assert_array_equal(ds_rem["longitude"].values, expected["longitude"].values)
            np.testing.assert_allclose(ds_rem["t"].values, expected.values, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(ds_async["t"].values, expected.values, rtol=0.0, atol=0.0)
    finally:
        ds_local_ll.close()

    if alt_scan == 0:
        vals_lam = np.arange(ni * nj, dtype=np.float32).reshape(ni, nj) + 100.0
        msg_lam = gribx.encode_grib2_message(
            vals_lam,
            _lambert_meta("t", nx=ni, ny=nj, j_consec=1),
            packing="simple",
            bits_per_value=16,
        )
        p_lam = tmp_path / "jconsec_lam.grib2"
        p_lam.write_bytes(msg_lam)
        ds_local_lam = xr.open_dataset(p_lam, engine="gribx")
        entries_lam = [{"msg_index": 0, "offset": 0, "length": len(msg_lam)}]
        try:
            lats2d = ds_local_lam["latitude"].values
            lons2d = ds_local_lam["longitude"].values
            lat_lo = min(float(lats2d[1, 1]), float(lats2d[4, 2])) - 0.05
            lat_hi = max(float(lats2d[1, 1]), float(lats2d[4, 2])) + 0.05
            lon_lo = min(float(lons2d[1, 1]), float(lons2d[4, 2])) - 0.05
            lon_hi = max(float(lons2d[1, 1]), float(lons2d[4, 2])) + 0.05

            for lat_sel, lon_sel in (
                ((lat_lo, lat_hi), (lon_lo, lon_hi)),
                (slice(1, 3), slice(2, 5)),
                (slice(3, 0, -1), slice(5, 1, -2)),
            ):
                ds_lam = gribx.open_remote(
                    "https://example.invalid/jconsec_lam.grib2",
                    entries=entries_lam,
                    lat_slice=lat_sel,
                    lon_slice=lon_sel,
                    fetcher=lambda _u, s, e: msg_lam[s : e + 1],
                )
                if isinstance(lat_sel, tuple):
                    mask = (
                        (lats2d >= lat_lo - 1e-9)
                        & (lats2d <= lat_hi + 1e-9)
                        & (lons2d >= lon_lo - 1e-9)
                        & (lons2d <= lon_hi + 1e-9)
                    )
                    i_idx = np.flatnonzero(mask.any(axis=1))
                    j_idx = np.flatnonzero(mask.any(axis=0))
                    expected_lam = ds_local_lam["t"].isel(x=i_idx, y=j_idx)
                else:
                    expected_lam = ds_local_lam["t"].isel(y=lat_sel, x=lon_sel)
                assert ds_lam["t"].dims == ("x", "y")
                assert ds_lam["latitude"].dims == ("x", "y")
                assert ds_lam["longitude"].dims == ("x", "y")
                assert ds_lam["t"].shape == expected_lam.shape
                np.testing.assert_allclose(ds_lam["t"].values, expected_lam.values, rtol=0.0, atol=0.0)
        finally:
            ds_local_lam.close()


def test_open_remote_sliced_mixed_grids_rejected_and_filtered() -> None:
    m_t = gribx.encode_grib2_message(
        np.full((4, 6), 270.0, dtype=np.float32),
        _reg_ll_meta("t", ni=6, nj=4, lat_first=15.0, lat_last=0.0, lon_first=0.0, lon_last=25.0),
        packing="simple",
        bits_per_value=16,
    )
    m_u = gribx.encode_grib2_message(
        np.arange(8 * 12, dtype=np.float32).reshape(8, 12),
        _reg_ll_meta(
            "u",
            ni=12,
            nj=8,
            lat_first=35.0,
            lat_last=0.0,
            lon_first=0.0,
            lon_last=55.0,
        ),
        packing="simple",
        bits_per_value=16,
    )
    blob, entries = _blob_with_entries([m_t, m_u])

    with pytest.raises(ValueError, match="mixed grid geometries"):
        gribx.open_remote(
            "https://example.invalid/mixed.grib2",
            entries=entries,
            lat_slice=(0.0, 20.0),
            lon_slice=(0.0, 20.0),
            fetcher=lambda _u, s, e: blob[s : e + 1],
        )

    with pytest.raises(ValueError, match="mixed grid geometries"):
        asyncio.run(
            gribx.open_remote_async(
                "https://example.invalid/mixed.grib2",
                entries=entries,
                lat_slice=(0.0, 20.0),
                lon_slice=(0.0, 20.0),
                fetcher=lambda _u, s, e: blob[s : e + 1],
            )
        )

    # Filtering to a single grid succeeds with u's exact 12x8 coordinates and values.
    ds_u = gribx.open_remote(
        "https://example.invalid/mixed.grib2",
        entries=[
            {
                "msg_index": 0,
                "short_name": "t",
                "offset": entries[0]["offset"],
                "length": entries[0]["length"],
            },
            {
                "msg_index": 1,
                "short_name": "u",
                "offset": entries[1]["offset"],
                "length": entries[1]["length"],
            },
        ],
        filter_by_keys={"shortName": "u"},
        lat_slice=(0.0, 20.0),
        lon_slice=(0.0, 20.0),
        fetcher=lambda _u, s, e: blob[s : e + 1],
    )
    assert ds_u["u"].shape == (5, 5)
    expected_u = np.arange(8 * 12, dtype=np.float32).reshape(8, 12)[3:8, 0:5]
    np.testing.assert_allclose(ds_u["u"].values, expected_u, rtol=0.0, atol=0.0)


def test_open_remote_values_dtype_auto_and_invalid_rejected() -> None:
    vals16 = np.linspace(250.0, 290.0, 24, dtype=np.float64).reshape(4, 6)
    vals64 = np.linspace(1.0, 2.0, 24, dtype=np.float64).reshape(4, 6) + 1e-10
    m_t = gribx.encode_grib2_message(vals16, _reg_ll_meta("t"), packing="simple", bits_per_value=16)
    m_u = gribx.encode_grib2_message(vals64, _reg_ll_meta("u"), packing="ieee", precision=2)
    blob, entries = _blob_with_entries([m_t, m_u])

    def fetcher(_u: str, s: int, e: int) -> bytes:
        return blob[s : e + 1]

    ds_full_auto = gribx.open_remote(
        "https://example.invalid/auto.grib2",
        entries=entries,
        fetcher=fetcher,
        values_dtype="auto",
    )
    ds_sliced_auto = gribx.open_remote(
        "https://example.invalid/auto.grib2",
        entries=entries,
        lat_slice=slice(1, 3),
        lon_slice=slice(2, 5),
        fetcher=fetcher,
        values_dtype="auto",
    )
    ds_async_auto = asyncio.run(
        gribx.open_remote_async(
            "https://example.invalid/auto.grib2",
            entries=entries,
            lat_slice=slice(1, 3),
            lon_slice=slice(2, 5),
            fetcher=fetcher,
            values_dtype="auto",
        )
    )
    assert ds_full_auto["t"].dtype == np.float32
    assert ds_full_auto["u"].dtype == np.float64
    assert ds_sliced_auto["t"].dtype == np.float32
    assert ds_sliced_auto["u"].dtype == np.float64
    assert ds_async_auto["t"].dtype == np.float32
    assert ds_async_auto["u"].dtype == np.float64
    np.testing.assert_allclose(
        ds_sliced_auto["u"].values,
        ds_full_auto["u"].isel(latitude=slice(1, 3), longitude=slice(2, 5)).values,
        rtol=0.0,
        atol=0.0,
    )

    for is_sliced in (False, True):
        kw = {"lat_slice": slice(1, 3), "lon_slice": slice(2, 5)} if is_sliced else {}
        with pytest.raises(ValueError, match="unsupported values_dtype"):
            gribx.open_remote(
                "https://example.invalid/auto.grib2",
                entries=entries,
                fetcher=fetcher,
                values_dtype="int32",
                **kw,
            )
        with pytest.raises(ValueError, match="unsupported values_dtype"):
            asyncio.run(
                gribx.open_remote_async(
                    "https://example.invalid/auto.grib2",
                    entries=entries,
                    fetcher=fetcher,
                    values_dtype="int32",
                    **kw,
                )
            )


def test_none_number_separation_and_sliced_wave_spectra(tmp_path: Path) -> None:
    # 1. Deterministic (number=None) + Ensemble (number=1) and (number=0, 1)
    det_vals = np.full((4, 6), 11.0, dtype=np.float32)
    ens0_vals = np.full((4, 6), 15.0, dtype=np.float32)
    ens1_vals = np.full((4, 6), 22.0, dtype=np.float32)

    m_det = gribx.encode_grib2_message(
        det_vals,
        _reg_ll_meta("t", extra={"productDefinitionTemplateNumber": 0}),
        packing="simple",
        bits_per_value=16,
    )
    m_ens0 = gribx.encode_grib2_message(
        ens0_vals,
        _reg_ll_meta("t", extra={"number": 0, "totalNumber": 2, "typeOfEnsembleForecast": 1}),
        packing="simple",
        bits_per_value=16,
    )
    m_ens1 = gribx.encode_grib2_message(
        ens1_vals,
        _reg_ll_meta("t", extra={"number": 1, "totalNumber": 2, "typeOfEnsembleForecast": 3}),
        packing="simple",
        bits_per_value=16,
    )

    p_det_ens1 = tmp_path / "det_ens1.grib2"
    p_det_ens1.write_bytes(m_det + m_ens1)
    store1 = gribx.to_zarr_manifest_store(p_det_ens1, duplicate_chunks="error")
    assert store1.arrays["t"]["shape"] == [2, 4, 6]
    assert store1.arrays["t"]["dimension_names"] == ["number", "latitude", "longitude"]
    np.testing.assert_allclose(store1.decode_chunk("t", "0.0.0")[0], det_vals)
    np.testing.assert_allclose(store1.decode_chunk("t", "1.0.0")[0], ens1_vals)

    blob1, entries1 = _blob_with_entries([m_det, m_ens1])
    ds_det_ens1 = gribx.open_remote(
        "https://example.invalid/det_ens1.grib2",
        entries=entries1,
        lat_slice=slice(1, 3),
        lon_slice=slice(2, 5),
        fetcher=lambda _u, s, e: blob1[s : e + 1],
    )
    assert ds_det_ens1["t"].dims == ("number", "latitude", "longitude")
    assert ds_det_ens1["t"].shape == (2, 2, 3)
    np.testing.assert_allclose(ds_det_ens1["t"].isel(number=0).values, det_vals[1:3, 2:5])
    np.testing.assert_allclose(ds_det_ens1["t"].isel(number=1).values, ens1_vals[1:3, 2:5])

    # Det (None) + Ens (0, 1) must not collide on slot 0.
    p_det_01 = tmp_path / "det_ens01.grib2"
    p_det_01.write_bytes(m_det + m_ens0 + m_ens1)
    store01 = gribx.to_zarr_manifest_store(p_det_01, duplicate_chunks="error")
    assert store01.arrays["t"]["shape"] == [3, 4, 6]
    np.testing.assert_allclose(store01.decode_chunk("t", "0.0.0")[0], det_vals)
    np.testing.assert_allclose(store01.decode_chunk("t", "1.0.0")[0], ens0_vals)
    np.testing.assert_allclose(store01.decode_chunk("t", "2.0.0")[0], ens1_vals)

    blob01, entries01 = _blob_with_entries([m_det, m_ens0, m_ens1])
    ds_det_01 = gribx.open_remote(
        "https://example.invalid/det_ens01.grib2",
        entries=entries01,
        lat_slice=slice(1, 3),
        lon_slice=slice(2, 5),
        fetcher=lambda _u, s, e: blob01[s : e + 1],
    )
    assert ds_det_01["t"].shape == (3, 2, 3)
    np.testing.assert_allclose(ds_det_01["t"].isel(number=0).values, det_vals[1:3, 2:5])
    np.testing.assert_allclose(ds_det_01["t"].isel(number=1).values, ens0_vals[1:3, 2:5])
    np.testing.assert_allclose(ds_det_01["t"].isel(number=2).values, ens1_vals[1:3, 2:5])

    # 2. PDT 4.99 wave spectra preserves (directionNumber, frequencyNumber, latitude, longitude) in sliced open_remote.
    wp = tmp_path / "wave_sliced.grib2"
    expected_bins: dict[tuple[int, int], np.ndarray] = {}
    with gribx.GribWriter(wp, pdt=99, bits_per_value=24) as w:
        for dn in (1, 2):
            for fn in (1, 2):
                arr = np.full((3, 4), float(dn * 10 + fn), dtype=np.float64)
                expected_bins[(dn, fn)] = arr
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

    wave_blob = wp.read_bytes()
    idx_wave = gribx.GribIndex.open(str(wp))
    wave_entries = [
        {"msg_index": i, "offset": int(m["msgOffset"]), "length": int(m["msgLen"])}
        for i, m in enumerate(idx_wave.metadata())
    ]
    ds_wave = gribx.open_remote(
        "https://example.invalid/wave.grib2",
        entries=wave_entries,
        lat_slice=slice(0, 2),
        lon_slice=slice(1, 3),
        fetcher=lambda _u, s, e: wave_blob[s : e + 1],
    )
    vname = next(iter(ds_wave.data_vars))
    assert ds_wave[vname].dims == ("directionNumber", "frequencyNumber", "latitude", "longitude")
    assert ds_wave[vname].shape == (2, 2, 2, 2)
    assert list(ds_wave.coords["directionNumber"].values) == [1, 2]
    assert list(ds_wave.coords["frequencyNumber"].values) == [1, 2]
    for di, dn in enumerate((1, 2)):
        for fi, fn in enumerate((1, 2)):
            np.testing.assert_allclose(
                ds_wave[vname].isel(directionNumber=di, frequencyNumber=fi).values,
                expected_bins[(dn, fn)][0:2, 1:3],
                rtol=1e-5,
                atol=1e-5,
            )


# ---------------------------------------------------------------------------
# Issue #242: catalog-backed FieldList.sel(), GribCatalog choices SQL, readonly URI quoting
# ---------------------------------------------------------------------------


def _build_query_corpus(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vals = np.full((4, 6), 270.0, dtype=np.float32)
    msgs: list[bytes] = []
    for dt in (20240228, 20240229, 20240301):
        for sn in ("t", "u", "v"):
            for lv in (500.0, 850.0):
                msgs.append(
                    gribx.encode_grib2_message(
                        vals,
                        _reg_ll_meta(sn, date=dt, level=lv, step=0),
                        packing="simple",
                        bits_per_value=16,
                    )
                )
    for st in (6, 12, 24):
        msgs.append(
            gribx.encode_grib2_message(
                vals,
                _reg_ll_meta("t", date=20240229, level=1000.0, step=st),
                packing="simple",
                bits_per_value=16,
            )
        )
    p = root / "corpus.grib2"
    p.write_bytes(b"".join(msgs))
    return p


def test_catalog_backed_fieldlist_sel_mars_and_cast_parity(tmp_path: Path) -> None:
    grib_path = _build_query_corpus(tmp_path / "data")
    db_path = tmp_path / "catalog.sqlite"
    fl_direct = gribx.open_fieldlist(grib_path)

    with gribx.GribCatalog.build(grib_path, db_path) as cat:
        fl_cat = cat.query()
        assert len(fl_cat) == len(fl_direct)

        queries: list[dict[str, Any]] = [
            {"level": "500/850"},
            {"level": "500"},
            {"date": "20240228/to/20240301"},
            {"date": "20240228/to/20240229"},
            {"param": "t/u"},
            {"param": "130"},
            {"step": "0/to/12/by/6"},
            {"param:str": "t"},
            {"param:int": 130},
            {"date:int": 20240229},
            {"levelist:int": 500},
            {"levtype:str": "pl"},
            {"levtype:str": "isobaricInhPa"},
        ]
        for q in queries:
            got_cat = fl_cat.sel(**q)
            got_dir = fl_direct.sel(**q)
            assert len(got_cat) == len(got_dir), f"count mismatch for {q!r}: {len(got_cat)} vs {len(got_dir)}"
            assert len(got_cat) > 0, f"expected non-empty match for {q!r}"
            assert [(f["shortName"], f["dataDate"], f["level"], f["step"]) for f in got_cat] == [
                (f["shortName"], f["dataDate"], f["level"], f["step"]) for f in got_dir
            ]
        assert len(fl_cat.sel(**{"param:str": "130"})) == len(fl_cat.sel(param=130))


def test_catalog_choices_sql_mars_expansion_and_readonly_special_uri(tmp_path: Path) -> None:
    grib_path = _build_query_corpus(tmp_path / "data")
    special_dir = tmp_path / "dir with space#frag?q=1%20"
    special_dir.mkdir()
    db_path = special_dir / "cat#1?mode=bad%name.sqlite"

    with gribx.GribCatalog.build(grib_path, db_path) as cat:
        rows_step = cat.query_rows(shortName="t", level=1000, step=["6/to/12/by/6", 24])
        assert sorted(int(r["step"]) for r in rows_step) == [6, 12, 24]

        rows_step_in = cat.query_rows("shortName = 't' AND level = 1000 AND step IN ('6/to/12/by/6', 24)")
        assert sorted(int(r["step"]) for r in rows_step_in) == [6, 12, 24]

        rows_param = cat.query_rows(date=20240229, level=500, param=["t/u", "v"])
        assert sorted(r["shortName"] for r in rows_param) == ["t", "u", "v"]

        rows_param_in = cat.query_rows("date = 20240229 AND level = 500 AND param IN ('t/u', 'v')")
        assert sorted(r["shortName"] for r in rows_param_in) == ["t", "u", "v"]

    with gribx.GribCatalog(db_path, readonly=True) as ro_cat:
        ro_rows = ro_cat.query_rows(param=["t/u"], level="500/850", date="20240228/to/20240229")
        assert len(ro_rows) == 8
