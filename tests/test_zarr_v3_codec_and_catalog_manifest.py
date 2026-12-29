"""Tests for Zarr v3 BytesBytesCodec plugins and zero-I/O GribCatalog manifest export."""

from __future__ import annotations

import builtins
import io
import os
import subprocess
import sys
from pathlib import Path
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


def _require_zarr_v3() -> Any:
    zarr_mod = pytest.importorskip("zarr")
    major = int(str(getattr(zarr_mod, "__version__", "2")).split(".", 1)[0])
    if major < 3:
        pytest.skip(f"requires zarr>=3, found {getattr(zarr_mod, '__version__', 'unknown')}")
    return zarr_mod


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


def _encode_grib2(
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


def _encode_grib1_regular_ll(vals: np.ndarray, *, short_name: str = "t", date: int = 20240601) -> bytes:
    gm = _grid_meta(ni=vals.shape[1], nj=vals.shape[0])
    return gribx.encode_grib1_message(
        vals.ravel(),
        {
            **gm,
            "centre": "ecmf",
            "shortName": short_name,
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": date,
            "dataTime": 0,
        },
        bits_per_value=16,
    )


def test_zarr_codec_lazy_import_and_missing_optional_dependency() -> None:
    assert "Grib1Codec" in gribx.__all__
    assert "Grib2Codec" in gribx.__all__

    # Importing gribx alone must never import zarr or numpy eagerly.
    code_lazy = """
import sys
import gribx

forbidden = {"zarr", "icechunk", "virtualizarr", "numpy", "xarray"}
loaded = sorted(forbidden & set(sys.modules))
assert not loaded, f"unexpected eager imports on import gribx: {loaded}"
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code_lazy],
        capture_output=True,
        text=True,
        timeout=20,
        env=_subproc_env(),
        check=True,
    )

    # Even when zarr is absent, importing gribx and gribx.zarr_codec succeeds cleanly,
    # and instantiating / parsing codecs raises an actionable ImportError.
    code_missing_zarr = """
import sys
sys.modules["zarr"] = None
sys.modules["zarr.abc"] = None
sys.modules["zarr.abc.codec"] = None
sys.modules["zarr.core"] = None
sys.modules["zarr.core.common"] = None

import gribx
from gribx import zarr_codec

for cls in (gribx.Grib1Codec, gribx.Grib2Codec, zarr_codec.Grib1Codec, zarr_codec.Grib2Codec):
    try:
        cls()
    except ImportError as exc:
        assert "zarr" in str(exc).lower()
    else:
        raise AssertionError(f"expected ImportError for {cls}")
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code_missing_zarr],
        capture_output=True,
        text=True,
        timeout=20,
        env=_subproc_env(),
        check=True,
    )


def test_zarr_codec_configuration_and_error_guards() -> None:
    _require_zarr_v3()
    from zarr.core.buffer import default_buffer_prototype

    from gribx.zarr_codec import Grib1Codec, Grib2Codec

    c1 = Grib1Codec.from_dict({"name": "gribx.grib1"})
    assert c1.sub_index == 0
    assert c1.apply_alternative_row_scan is False
    assert Grib1Codec.from_dict(c1.to_dict()) == c1

    c2 = Grib2Codec(
        sub_index=1,
        apply_alternative_row_scan=True,
        packing_type="grid_ccsds",
        bits_per_value=24,
        prefer_local=True,
        definitions_path=("/tmp/defs",),
    )
    assert Grib2Codec.from_dict(c2.to_dict()) == c2

    with pytest.raises(ValueError, match="non-negative"):
        Grib2Codec(sub_index=-1)
    with pytest.raises(ValueError, match="Unsupported configuration"):
        Grib2Codec.from_dict({"name": "gribx.grib2", "configuration": {"unknown_key": 1}})
    with pytest.raises(NotImplementedError):
        c2.compute_encoded_size(128, None)

    from zarr.core.array_spec import ArrayConfig, ArraySpec
    from zarr.dtype import parse_dtype

    int_dt = parse_dtype("int32", zarr_format=3)
    with pytest.raises(ValueError, match="float32 and float64"):
        c2.validate(
            shape=(5, 8),
            dtype=int_dt,
            chunk_grid=None,
        )

    proto = default_buffer_prototype()
    bad_buf = proto.buffer.from_bytes(b"NOTGRIB123456")
    spec = ArraySpec(
        shape=(5, 8),
        dtype=parse_dtype("float64", zarr_format=3),
        fill_value=float("nan"),
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=proto,
    )
    with pytest.raises(ValueError, match="GRIB"):
        c2._decode_sync(bad_buf, spec)

    g1_bytes = _encode_grib1_regular_ll(_make_field_f64(250.0))
    g2_bytes = _encode_grib2(_make_field_f64(250.0), short_name="t", date=20240601)
    with pytest.raises(ValueError, match="expected GRIB edition 2, got edition 1"):
        Grib2Codec()._decode_sync(proto.buffer.from_bytes(g1_bytes), spec)
    with pytest.raises(ValueError, match="expected GRIB edition 1, got edition 2"):
        Grib1Codec()._decode_sync(proto.buffer.from_bytes(g2_bytes), spec)


def test_zarr_codec_entrypoints_and_grib1_grib2_decode_parity(tmp_path: Path) -> None:
    zarr_mod = _require_zarr_v3()
    import zarr.abc.codec as zarr_abc_codec
    import zarr.registry as zarr_registry

    from gribx.zarr_codec import Grib1Codec, Grib2Codec

    assert issubclass(Grib1Codec, zarr_abc_codec.BytesBytesCodec)
    assert issubclass(Grib2Codec, zarr_abc_codec.BytesBytesCodec)

    # Entry points must resolve automatically when package metadata is installed.
    import importlib.metadata as importlib_metadata

    ep_names = {ep.name: ep.value for ep in importlib_metadata.entry_points(group="zarr.codecs")}
    assert ep_names["gribx.grib1"] == "gribx.zarr_codec:Grib1Codec"
    assert ep_names["gribx.grib2"] == "gribx.zarr_codec:Grib2Codec"
    assert zarr_registry.get_codec_class("gribx.grib1") is Grib1Codec
    assert zarr_registry.get_codec_class("gribx.grib2") is Grib2Codec

    vals_g1 = _make_field_f64(255.0)
    raw_g1 = _encode_grib1_regular_ll(vals_g1, short_name="t")
    f_g1 = tmp_path / "g1.grib1"
    f_g1.write_bytes(raw_g1)

    vals_g2_t = _make_field_f64(270.0, with_nan=True)
    vals_g2_u = _make_field_f64(8.0)
    m_t = _encode_grib2(vals_g2_t, short_name="t", date=20240602, packing="ccsds", bits_per_value=24)
    m_u = _encode_grib2(vals_g2_u, short_name="u", date=20240602, packing="simple", bits_per_value=24)
    bundled_g2 = gribx.bundle_grib2_messages([m_t, m_u])
    f_g2 = tmp_path / "bundled.grib2"
    f_g2.write_bytes(bundled_g2)

    store_g1 = gribx.to_zarr_manifest_store(f_g1, dtype="float64", decode_chunks=False)
    assert store_g1.arrays["t"]["codecs"][0]["name"] == "bytes"
    assert store_g1.arrays["t"]["codecs"][1]["name"] == "gribx.grib1"
    grp1 = zarr_mod.open_group(store_g1.as_zarr_store(), mode="r")
    ref_g1 = (
        gribx.GribIndex.from_bytes(raw_g1)
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .reshape(5, 8)
    )
    np.testing.assert_allclose(grp1["t"][:], ref_g1, rtol=1e-11, atol=1e-12, equal_nan=True)

    store_g2 = gribx.to_zarr_manifest_store(f_g2, dtype="float32", decode_chunks=False)
    assert store_g2.arrays["u"]["codecs"][1]["name"] == "gribx.grib2"
    assert store_g2.arrays["u"]["codecs"][1]["configuration"]["sub_index"] == 1
    grp2 = zarr_mod.open_group(store_g2.as_zarr_store(), mode="r")
    idx2 = gribx.GribIndex.from_bytes(bundled_g2)
    ref_t = idx2.decode_one(0, dtype="float32", apply_alternative_row_scan=True).reshape(5, 8)
    ref_u = idx2.decode_one(1, dtype="float32", apply_alternative_row_scan=True).reshape(5, 8)
    np.testing.assert_allclose(grp2["t"][:], ref_t, rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(grp2["u"][:], ref_u, rtol=1e-6, atol=1e-6, equal_nan=True)

    # Attempting to write via a decode-only codec raises NotImplementedError.
    import asyncio

    with pytest.raises(NotImplementedError, match="decode-only"):
        asyncio.run(Grib2Codec()._encode_single(None, None))


def test_catalog_to_zarr_manifest_store_zero_file_io_and_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = tmp_path / "catalog_runs"
    runs.mkdir()
    f1 = runs / "day1.grib2"
    f2 = runs / "day2.grib2"

    m_t10 = _encode_grib2(
        _make_field_f64(260.0, with_nan=True), short_name="t", date=20240601, step=0, packing="ccsds"
    )
    m_t16 = _encode_grib2(
        _make_field_f64(265.0, with_nan=True), short_name="t", date=20240601, step=6, packing="complex"
    )
    m_u10 = _encode_grib2(_make_field_f64(5.0), short_name="u", date=20240601, step=0, packing="simple")
    f1.write_bytes(m_t10 + m_t16 + m_u10)

    m_t20 = _encode_grib2(
        _make_field_f64(270.0, with_nan=True), short_name="t", date=20240602, step=0, packing="ccsds"
    )
    f2.write_bytes(m_t20)

    db_path = tmp_path / "catalog.sqlite"
    with gribx.GribCatalog.build(runs, db_path, include_jump_info=True) as built:
        assert built.stats()["total_messages"] == 4

    with gribx.GribCatalog.open(db_path, readonly=True) as cat:
        grib_paths = {os.path.abspath(f1), os.path.abspath(f2)}
        io_hits: list[str] = []

        orig_builtin_open = builtins.open
        orig_io_open = io.open
        orig_path_open = Path.open
        orig_os_open = os.open
        orig_grib_open = gribx.GribIndex.open
        orig_rs_grib_open = gribx._gribx_rs.GribIndex.open
        orig_open_catalog_sources = gribx._gribx_rs.open_catalog_sources

        def _check_target(file_arg: Any, label: str) -> None:
            try:
                cand = os.path.abspath(os.fspath(file_arg))
            except (TypeError, ValueError):
                return
            if cand in grib_paths or cand.endswith((".grib", ".grib2", ".grb", ".grb2")):
                io_hits.append(f"{label}:{cand}")

        def spy_builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            _check_target(file, "builtins.open")
            return orig_builtin_open(file, *args, **kwargs)

        def spy_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            _check_target(file, "io.open")
            return orig_io_open(file, *args, **kwargs)

        def spy_path_open(self_path: Path, *args: Any, **kwargs: Any) -> Any:
            _check_target(self_path, "Path.open")
            return orig_path_open(self_path, *args, **kwargs)

        def spy_os_open(path_arg: Any, *args: Any, **kwargs: Any) -> int:
            _check_target(path_arg, "os.open")
            return orig_os_open(path_arg, *args, **kwargs)

        def spy_grib_open(*args: Any, **kwargs: Any) -> Any:
            io_hits.append("GribIndex.open")
            return orig_grib_open(*args, **kwargs)

        def spy_rs_grib_open(*args: Any, **kwargs: Any) -> Any:
            io_hits.append("_gribx_rs.GribIndex.open")
            return orig_rs_grib_open(*args, **kwargs)

        def spy_open_catalog_sources(*args: Any, **kwargs: Any) -> Any:
            io_hits.append("open_catalog_sources")
            return orig_open_catalog_sources(*args, **kwargs)

        monkeypatch.setattr(builtins, "open", spy_builtin_open)
        monkeypatch.setattr(io, "open", spy_io_open)
        monkeypatch.setattr(Path, "open", spy_path_open)
        monkeypatch.setattr(os, "open", spy_os_open)
        monkeypatch.setattr(gribx.GribIndex, "open", staticmethod(spy_grib_open))
        monkeypatch.setattr(gribx._gribx_rs.GribIndex, "open", staticmethod(spy_rs_grib_open))
        monkeypatch.setattr(gribx._gribx_rs, "open_catalog_sources", spy_open_catalog_sources)

        store = cat.to_zarr_manifest_store(dtype="float64", decode_chunks=False)
        filtered_store = cat.to_zarr_manifest_store(
            where="shortName = 't'", dtype="float64", decode_chunks=False
        )
        assert io_hits == [], f"expected zero GRIB file I/O during manifest export, got {io_hits}"

    assert store.arrays["t"]["shape"] == [2, 2, 5, 8]
    assert store.arrays["t"]["codecs"][0]["name"] == "bytes"
    assert store.arrays["t"]["codecs"][1]["name"] == "gribx.grib2"
    assert "1.1.0.0" in store.missing_chunks["t"]
    assert store.codec_descriptors["t"]["chunks"]["0.0.0.0"]["has_jump_info"] is True
    assert list(filtered_store.manifest.keys()) == ["t"]

    ref_t16 = store.get_chunk_ref("t", "0.1.0.0")
    assert ref_t16 is not None
    assert ref_t16["offset"] == len(m_t10)
    assert ref_t16["length"] == len(m_t16)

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
    assert np.isnan(store.decode_chunk("t", "1.1.0.0")).all()

    with pytest.raises(ValueError, match="no matching GRIB messages"):
        with gribx.GribCatalog.open(db_path, readonly=True) as cat:
            cat.to_zarr_manifest_store(shortName="nonexistent_var")

    zarr_mod = _require_zarr_v3()
    grp = zarr_mod.open_group(store.as_zarr_store(), mode="r")
    t_arr = grp["t"][:]
    np.testing.assert_allclose(t_arr[0, 0], ref_00, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(t_arr[0, 1], ref_01, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(t_arr[1, 0], ref_10, rtol=1e-11, atol=1e-12, equal_nan=True)
    assert np.isnan(t_arr[1, 1]).all()

    xr = pytest.importorskip("xarray")
    ds_zarr = xr.open_zarr(store.as_zarr_store(), consolidated=False, decode_timedelta=True)
    ds_eng = xr.open_dataset(store.as_zarr_store(), engine="zarr", consolidated=False, decode_timedelta=True)
    for ds in (ds_zarr, ds_eng):
        np.testing.assert_allclose(ds["t"].values[0, 0], ref_00, rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ds["t"].values[0, 1], ref_01, rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ds["t"].values[1, 0], ref_10, rtol=1e-11, atol=1e-12, equal_nan=True)
        assert np.isnan(ds["t"].values[1, 1]).all()


def test_commit_to_icechunk_zarr_open_and_xarray_roundtrip(tmp_path: Path) -> None:
    zarr_mod = _require_zarr_v3()
    import zarr.abc.store as zarr_abc_store
    import zarr.core.buffer as zarr_buffer

    f1 = tmp_path / "f1.grib2"
    f2 = tmp_path / "f2.grib2"
    m1 = _encode_grib2(
        _make_field_f64(260.0, with_nan=True), short_name="t", date=20240901, bits_per_value=24
    )
    m2 = _encode_grib2(
        _make_field_f64(275.0, with_nan=True), short_name="t", date=20240902, bits_per_value=24
    )
    f1.write_bytes(m1)
    f2.write_bytes(m2)

    class _VirtualZarrV3SessionStore(zarr_abc_store.Store):
        supports_writes = True
        supports_deletes = False
        supports_listing = True
        supports_partial_writes = False

        def __init__(self, state: dict[str, Any], *, read_only: bool = False) -> None:
            super().__init__(read_only=read_only)
            self._state = state

        def with_read_only(self, read_only: bool = False) -> _VirtualZarrV3SessionStore:
            return _VirtualZarrV3SessionStore(self._state, read_only=read_only)

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, _VirtualZarrV3SessionStore)
                and other._state is self._state
                and other.read_only == self.read_only
            )

        async def get(self, key: str, prototype: Any = None, byte_range: Any = None) -> Any:
            if prototype is None:
                prototype = zarr_buffer.default_buffer_prototype()
            if key in self._state["bytes"]:
                raw = self._state["bytes"][key]
            elif key in self._state["vrefs"]:
                loc, off, ln = self._state["vrefs"][key]
                assert loc.startswith("file://")
                from urllib.request import url2pathname
                from urllib.parse import urlsplit

                local_p = url2pathname(urlsplit(loc).path)
                with open(local_p, "rb") as fh:
                    fh.seek(off)
                    raw = fh.read(ln)
            else:
                return None
            if byte_range is not None:
                start = getattr(byte_range, "start", None)
                end = getattr(byte_range, "end", None)
                raw = raw[start:end]
            buf_cls = getattr(prototype, "buffer", prototype)
            return buf_cls.from_bytes(raw)

        async def get_partial_values(self, prototype: Any, key_ranges: Any) -> list[Any]:
            return [await self.get(k, prototype, byte_range=br) for k, br in key_ranges]

        async def exists(self, key: str) -> bool:
            return key in self._state["bytes"] or key in self._state["vrefs"]

        async def set(self, key: str, value: Any) -> None:
            self._state["bytes"][key] = value.to_bytes() if hasattr(value, "to_bytes") else bytes(value)

        async def set_virtual_ref(self, key: str, loc: str, *, offset: int, length: int) -> None:
            self._state["vrefs"][key] = (loc, int(offset), int(length))

        async def delete(self, key: str) -> None:
            raise NotImplementedError

        async def list(self) -> Any:
            for k in list(self._state["bytes"]) + list(self._state["vrefs"]):
                yield k

        async def list_prefix(self, prefix: str) -> Any:
            for k in list(self._state["bytes"]) + list(self._state["vrefs"]):
                if k.startswith(prefix):
                    yield k

        async def list_dir(self, prefix: str) -> Any:
            norm = prefix.rstrip("/")
            pfx = f"{norm}/" if norm else ""
            seen: set[str] = set()
            for k in list(self._state["bytes"]) + list(self._state["vrefs"]):
                if not k.startswith(pfx):
                    continue
                head = k[len(pfx) :].split("/", 1)[0]
                if head and head not in seen:
                    seen.add(head)
                    yield head

    state: dict[str, Any] = {"bytes": {}, "vrefs": {}}
    sess_store = _VirtualZarrV3SessionStore(state)

    class _Repo:
        def writable_session(self, branch: str = "main") -> Any:
            del branch
            return type(
                "_Sess",
                (),
                {"store": sess_store, "commit": lambda _self, _msg: "snap_v3"},
            )()

    receipt = gribx.commit_to_icechunk([f1, f2], _Repo(), branch="main")
    assert receipt["snapshot_id"] == "snap_v3"

    grp = zarr_mod.open_group(sess_store, mode="r")
    ref1 = (
        gribx.GribIndex.open(str(f1))
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .reshape(5, 8)
    )
    ref2 = (
        gribx.GribIndex.open(str(f2))
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .reshape(5, 8)
    )
    arr = grp["t"][:]
    assert arr.shape == (2, 5, 8)
    np.testing.assert_allclose(arr[0], ref1, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(arr[1], ref2, rtol=1e-11, atol=1e-12, equal_nan=True)

    xr = pytest.importorskip("xarray")
    ds_zarr = xr.open_zarr(sess_store, consolidated=False, decode_timedelta=True)
    ds_eng = xr.open_dataset(sess_store, engine="zarr", consolidated=False, decode_timedelta=True)
    for ds in (ds_zarr, ds_eng):
        np.testing.assert_allclose(ds["t"].values[0], ref1, rtol=1e-11, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(ds["t"].values[1], ref2, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_commit_to_real_icechunk_repo_zarr_open_roundtrip(tmp_path: Path) -> None:
    zarr_mod = _require_zarr_v3()
    icechunk = pytest.importorskip("icechunk")

    f1 = tmp_path / "f1.grib2"
    f2 = tmp_path / "f2.grib2"
    m1 = _encode_grib2(
        _make_field_f64(260.0, with_nan=True), short_name="t", date=20240901, bits_per_value=24
    )
    m2 = _encode_grib2(
        _make_field_f64(275.0, with_nan=True), short_name="t", date=20240902, bits_per_value=24
    )
    f1.write_bytes(m1)
    f2.write_bytes(m2)
    ref1 = (
        gribx.GribIndex.open(str(f1))
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .reshape(5, 8)
    )
    ref2 = (
        gribx.GribIndex.open(str(f2))
        .decode_one(0, dtype="float64", apply_alternative_row_scan=True)
        .reshape(5, 8)
    )

    repo_dir = tmp_path / "real_icechunk_repo"
    receipt_real = gribx.commit_to_icechunk([f1, f2], repo_dir, branch="main")
    assert receipt_real["virtual_chunks_committed"] == 2
    real_repo = icechunk.Repository.open(storage=icechunk.local_filesystem_storage(str(repo_dir)))
    ro_sess = real_repo.readonly_session(branch="main")
    real_grp = zarr_mod.open_group(ro_sess.store, mode="r")
    np.testing.assert_allclose(real_grp["t"][:][0], ref1, rtol=1e-11, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(real_grp["t"][:][1], ref2, rtol=1e-11, atol=1e-12, equal_nan=True)


def test_mixed_sub_index_per_variable_rejected_without_decode_chunks(tmp_path: Path) -> None:
    m_s0 = _encode_grib2(_make_field_f64(260.0), short_name="t", date=20240601, step=0)
    m_s6 = _encode_grib2(_make_field_f64(275.0), short_name="t", date=20240601, step=6)
    bundled = tmp_path / "bundled_steps.grib2"
    bundled.write_bytes(gribx.bundle_grib2_messages([m_s0, m_s6]))

    # decode_chunks=True supports per-chunk sub_index decoding cleanly.
    store_decoded = gribx.to_zarr_manifest_store(bundled, decode_chunks=True)
    idx = gribx.GribIndex.open(str(bundled))
    np.testing.assert_allclose(
        store_decoded.decode_chunk("t", "0.0.0")[0],
        idx.decode_one(0, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        store_decoded.decode_chunk("t", "1.0.0")[0],
        idx.decode_one(1, dtype="float64", apply_alternative_row_scan=True).reshape(5, 8),
        rtol=1e-11,
        atol=1e-12,
    )

    # decode_chunks=False and commit_to_icechunk must reject heterogeneous sub_index values
    # rather than silently emitting array-level sub_index=0.
    with pytest.raises(ValueError, match="multiple bundled sub_index"):
        gribx.to_zarr_manifest_store(bundled, decode_chunks=False)

    class _DummyRepo:
        def writable_session(self, branch: str = "main") -> Any:
            raise AssertionError("commit must fail before opening a session")

    with pytest.raises(ValueError, match="multiple bundled sub_index"):
        gribx.commit_to_icechunk(store_decoded, _DummyRepo(), branch="main")


def test_catalog_manifest_record_validation_and_uri_preservation() -> None:
    def _insert_row(
        cat: gribx.GribCatalog,
        *,
        file_path: str,
        msg_offset: int = 0,
        msg_len: int = 128,
        sub_index: int = 0,
        number_of_points: int = 40,
        ni: int | None = 8,
        nj: int | None = 5,
    ) -> None:
        with cat._conn:
            cur = cat._conn.execute(
                "INSERT INTO files(file_path, mtime_ns, file_size, message_count, scanned_at_ns) "
                "VALUES (?, 1, 1024, 1, 1)",
                (file_path,),
            )
            fid = cur.lastrowid
            cat._conn.execute(
                """
                INSERT INTO messages (
                    file_id, msg_index, sub_index, msg_offset, msg_len, edition, centre,
                    param_id, short_name, name, units, cf_var_name, data_date, data_time,
                    validity_date, validity_time, step_type, step_units, start_step, end_step,
                    step_num, type_of_level, level, data_type, grid_type, md5_grid_section,
                    packing_type, bits_per_value, number_of_points, ni, nj, number, total_number,
                    jump_info_json
                ) VALUES (
                    ?, 0, ?, ?, ?, 2, 'ecmf',
                    130, 't', 'Temperature', 'K', 't', 20240601, 0,
                    20240601, 0, 'instant', 1, '0', '0',
                    0.0, 'surface', 0.0, 'fc', 'regular_ll', 'abc123',
                    'grid_simple', 16, ?, ?, ?, NULL, NULL, NULL
                )
                """,
                (fid, sub_index, msg_offset, msg_len, number_of_points, ni, nj),
            )

    for kwargs, pattern in (
        ({"file_path": ""}, "empty 'file_path'"),
        ({"file_path": "/tmp/a.grib2", "number_of_points": 0, "ni": None, "nj": None}, "numberOfPoints"),
        ({"file_path": "/tmp/a.grib2", "msg_offset": -1}, "msgOffset"),
        ({"file_path": "/tmp/a.grib2", "msg_len": 0}, "msgLen"),
        ({"file_path": "/tmp/a.grib2", "sub_index": -1}, "subIndex"),
        ({"file_path": "/tmp/a.tar.gz"}, "uncompressed GRIB"),
        ({"file_path": "https://example.invalid/data/fc.grib2.gz?sig=1"}, "uncompressed GRIB"),
    ):
        with gribx.GribCatalog(":memory:") as cat:
            _insert_row(cat, **kwargs)
            with pytest.raises(ValueError, match=pattern):
                cat.to_zarr_manifest_store()

    for uri in (
        "file:///data/sample.grib2",
        "https://example.invalid/forecast.grib2?token=abc",
        "s3://bucket/forecast.grib2",
        "gs://bucket/forecast.grib2",
    ):
        with gribx.GribCatalog(":memory:") as cat:
            _insert_row(cat, file_path=uri, msg_offset=64, msg_len=256)
            store = cat.to_zarr_manifest_store()
            ref = store.get_chunk_ref("t", "0.0")
            assert ref is not None
            assert ref["path"] == uri
            assert ref["offset"] == 64
            assert ref["length"] == 256


def test_zarr_codec_accepts_plain_dtype_without_to_native_dtype() -> None:
    _require_zarr_v3()
    from zarr.core.buffer import default_buffer_prototype

    from gribx.zarr_codec import Grib1Codec, Grib2Codec

    for codec_cls in (Grib1Codec, Grib2Codec):
        codec = codec_cls()
        codec.validate(shape=(5, 8), dtype=np.dtype("float64"), chunk_grid=None)
        codec.validate(shape=(5, 8), dtype=np.dtype("float32"), chunk_grid=None)
        with pytest.raises(ValueError, match="float32 and float64"):
            codec.validate(shape=(5, 8), dtype=np.dtype("int32"), chunk_grid=None)

    raw_g2 = _encode_grib2(_make_field_f64(270.0), short_name="t", date=20240601)
    proto = default_buffer_prototype()
    chunk_buf = proto.buffer.from_bytes(raw_g2)

    class _PlainDtypeChunkSpec:
        shape = (5, 8)
        dtype = np.dtype("float64")
        prototype = proto

    decoded_buf = Grib2Codec()._decode_sync(chunk_buf, _PlainDtypeChunkSpec())
    got = np.frombuffer(decoded_buf.to_bytes(), dtype="<f8").reshape(5, 8)
    ref = gribx.GribIndex.from_bytes(raw_g2).decode_one(0, dtype="float64").reshape(5, 8)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)
