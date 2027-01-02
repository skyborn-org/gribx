"""Tests for unified fieldset classification, zero-copy FieldList reuse, and xarray plugin dispatch."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import hypercube
from gribx.xarray_plugin import GribxBackendEntrypoint


def _grid_meta(ni: int = 4, nj: int = 3) -> dict[str, Any]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 30.0,
        "iDirectionIncrementInDegrees": 10.0,
        "jDirectionIncrementInDegrees": 10.0,
    }


def _encode_field(
    *,
    short_name: str,
    type_of_level: str,
    level: int,
    step: int = 0,
    offset: float = 0.0,
    ni: int = 4,
    nj: int = 3,
) -> bytes:
    vals = np.arange(nj * ni, dtype=np.float64).reshape(nj, ni) + 270.0 + offset
    return gribx.encode_grib2_message(
        vals,
        {
            **_grid_meta(ni=ni, nj=nj),
            "shortName": short_name,
            "typeOfLevel": type_of_level,
            "level": level,
            "dataDate": 20250115,
            "dataTime": 0,
            "startStep": step,
            "endStep": step,
        },
        packing="simple",
        bits_per_value=16,
    )


def _write_sample_grib(path: Path) -> tuple[Path, list[bytes]]:
    msgs = [
        _encode_field(short_name="t", type_of_level="isobaricInhPa", level=850, step=0, offset=1.0),
        _encode_field(short_name="t", type_of_level="isobaricInhPa", level=500, step=0, offset=2.0),
        _encode_field(short_name="t", type_of_level="isobaricInhPa", level=850, step=6, offset=3.0),
        _encode_field(short_name="t", type_of_level="isobaricInhPa", level=500, step=6, offset=4.0),
        _encode_field(short_name="z", type_of_level="isobaricInhPa", level=850, step=0, offset=10.0),
        _encode_field(short_name="z", type_of_level="isobaricInhPa", level=500, step=0, offset=20.0),
        _encode_field(short_name="z", type_of_level="isobaricInhPa", level=850, step=6, offset=30.0),
        _encode_field(short_name="z", type_of_level="isobaricInhPa", level=500, step=6, offset=40.0),
        _encode_field(short_name="2t", type_of_level="heightAboveGround", level=2, step=0, offset=5.0),
        _encode_field(short_name="2t", type_of_level="heightAboveGround", level=2, step=6, offset=6.0),
    ]
    path.write_bytes(b"".join(msgs))
    return path, msgs


class _RawBytesWrapper:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def raw_message_bytes(self) -> bytes:
        return self._payload


class _ExternalMessageWrapper:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def message(self) -> bytes:
        return self._payload


class _MappingMessageWrapper(Mapping[str, Any]):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._meta = {"shortName": "t"}

    def message(self) -> bytes:
        return self._payload

    def __getitem__(self, key: str) -> Any:
        return self._meta[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._meta)

    def __len__(self) -> int:
        return len(self._meta)


def test_classify_grib_source_and_display_label(tmp_path: Path) -> None:
    src_path, msgs = _write_sample_grib(tmp_path / "classify.grib2")
    other_path = tmp_path / "other.grib2"
    other_path.write_bytes(msgs[0])

    fl = gribx.open_fieldlist(src_path)
    fl_multi = gribx.open_fieldlist([src_path, other_path])
    fl_empty = fl.sel(shortName="nonexistent")
    field0 = fl[0]

    # Chunk sequences remain "chunks"
    assert hypercube.classify_grib_source(msgs) == "chunks"
    assert hypercube.classify_grib_source(tuple(msgs)) == "chunks"
    assert hypercube.classify_grib_source([bytearray(msgs[0]), memoryview(msgs[1])]) == "chunks"
    assert hypercube.classify_grib_source([]) == "chunks"
    assert hypercube.classify_grib_source(()) == "chunks"
    assert hypercube.source_display_label(msgs) == "<chunks>"

    # FieldList, Field, Mapping, raw_message_bytes wrapper, non-bytes sequences/iterables -> "fieldset"
    assert hypercube.classify_grib_source(fl) == "fieldset"
    assert hypercube.classify_grib_source(fl_multi) == "fieldset"
    assert hypercube.classify_grib_source(fl_empty) == "fieldset"
    assert hypercube.classify_grib_source(field0) == "fieldset"
    assert hypercube.classify_grib_source({"a": msgs[0]}) == "fieldset"
    assert hypercube.classify_grib_source({}) == "fieldset"
    assert hypercube.classify_grib_source([field0]) == "fieldset"
    assert hypercube.classify_grib_source((field0,)) == "fieldset"
    assert hypercube.classify_grib_source([{"values": np.zeros((3, 4))}]) == "fieldset"
    assert hypercube.classify_grib_source(_RawBytesWrapper(msgs[0])) == "fieldset"
    assert hypercube.classify_grib_source(f for f in fl[:2]) == "fieldset"

    # Display labels never call os.fspath on fieldsets
    assert hypercube.source_display_label(fl) == str(src_path)
    assert hypercube.source_display_label(field0) == str(src_path)
    assert hypercube.source_display_label(fl_multi) == "<fieldset>"
    assert hypercube.source_display_label(fl_empty) == "<fieldset>"
    assert hypercube.source_display_label({"a": msgs[0]}) == "<fieldset>"
    assert hypercube.source_display_label([field0]) == "<fieldset>"
    assert hypercube.source_display_label(_RawBytesWrapper(msgs[0])) == "<fieldset>"

    # Invalid non-fieldset objects fall through to "local" and raise TypeError via os.fspath
    assert hypercube.classify_grib_source(42) == "local"
    assert hypercube.classify_grib_source(object()) == "local"
    with pytest.raises(TypeError):
        hypercube.source_display_label(42)


def test_guess_can_open_fieldlist_and_field_only(tmp_path: Path) -> None:
    src_path, msgs = _write_sample_grib(tmp_path / "guess.grib2")
    fl = gribx.open_fieldlist(src_path)
    sub = fl.sel(shortName="t")
    field0 = sub[0]
    ep = GribxBackendEntrypoint()

    assert ep.guess_can_open(fl) is True
    assert ep.guess_can_open(sub) is True
    assert ep.guess_can_open(field0) is True

    # Generic containers must NOT be hijacked by xarray auto-detection
    assert ep.guess_can_open({}) is False
    assert ep.guess_can_open([]) is False
    assert ep.guess_can_open(()) is False
    assert ep.guess_can_open({"a": msgs[0]}) is False
    assert ep.guess_can_open([field0]) is False
    assert ep.guess_can_open(msgs) is False
    assert ep.guess_can_open(123) is False

    # xr.open_dataset without engine="gribx" auto-selects GribxBackendEntrypoint
    ds_auto = xr.open_dataset(sub)
    ds_ref = sub.to_xarray()
    try:
        assert "t" in ds_auto.data_vars
        np.testing.assert_allclose(ds_auto["t"].values, ds_ref["t"].values)
    finally:
        ds_auto.close()
        ds_ref.close()

    ds_field_auto = xr.open_dataset(field0)
    ds_field_ref = field0.to_xarray()
    try:
        assert "t" in ds_field_auto.data_vars
        np.testing.assert_allclose(ds_field_auto["t"].values, ds_field_ref["t"].values)
    finally:
        ds_field_auto.close()
        ds_field_ref.close()


def test_open_apis_across_all_fieldset_types(tmp_path: Path) -> None:
    src_path, msgs = _write_sample_grib(tmp_path / "all_types.grib2")
    fl = gribx.open_fieldlist(src_path)
    sub_iso = fl.sel(typeOfLevel="isobaricInhPa")
    sub_t = fl.sel(shortName="t")
    field0 = sub_t[0]

    arr0 = np.arange(12, dtype=np.float64).reshape(3, 4) + 275.0
    arr1 = np.arange(12, dtype=np.float64).reshape(3, 4) + 285.0
    dict_base = {
        **_grid_meta(ni=4, nj=3),
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "dataDate": 20250115,
        "dataTime": 0,
        "packing": "ieee",
        "precision": 2,
    }
    list_of_dicts = [
        {"values": arr0, "level": 850, **dict_base},
        {"values": arr1, "level": 500, **dict_base},
    ]

    homogeneous_inputs: list[tuple[str, Any, set[str]]] = [
        ("filtered_fieldlist", sub_iso, {"t", "z"}),
        ("single_field", field0, {"t"}),
        ("list_of_fields", list(sub_t), {"t"}),
        ("dict_of_bytes", {"a": msgs[0], "b": msgs[1]}, {"t"}),
        ("dict_of_fields", {"f0": sub_t[0], "f1": sub_t[1]}, {"t"}),
        ("list_of_dicts", list_of_dicts, {"t"}),
        ("raw_wrapper", _RawBytesWrapper(msgs[0]), {"t"}),
        ("ext_message_list", [_ExternalMessageWrapper(msgs[0]), _ExternalMessageWrapper(msgs[1])], {"t"}),
        ("mapping_message_list", [_MappingMessageWrapper(msgs[0]), _MappingMessageWrapper(msgs[1])], {"t"}),
    ]

    for name, obj, expected_vars in homogeneous_inputs:
        ds_xr = xr.open_dataset(obj, engine="gribx")
        try:
            assert set(ds_xr.data_vars) == expected_vars, f"xr.open_dataset failed for {name}"
        finally:
            ds_xr.close()

        ds_gx = gribx.open_dataset(obj)
        try:
            assert set(ds_gx.data_vars) == expected_vars, f"gribx.open_dataset failed for {name}"
        finally:
            ds_gx.close()

        dss = gribx.open_datasets(obj)
        try:
            assert len(dss) >= 1, f"gribx.open_datasets failed for {name}"
            got_vars = {v for d in dss for v in d.data_vars}
            assert got_vars == expected_vars, f"gribx.open_datasets vars mismatch for {name}"
        finally:
            for d in dss:
                d.close()

        dt = gribx.open_datatree(obj)
        try:
            dt_vars = {v for child in dt.children.values() for v in child.dataset.data_vars}
            assert dt_vars == expected_vars, f"gribx.open_datatree vars mismatch for {name}"
        finally:
            dt.close()

    # Heterogeneous FieldList and Mapping fieldset partition cleanly in open_datasets, open_datatree, open_groups_as_dict
    other_path = tmp_path / "extra.grib2"
    other_path.write_bytes(msgs[8])
    fl_multi = gribx.open_fieldlist([src_path, other_path])
    hetero_map = {"t850": msgs[0], "t2m": msgs[8]}

    for obj in (fl, fl_multi, hetero_map):
        dss = gribx.open_datasets(obj)
        try:
            assert len(dss) >= 2
        finally:
            for d in dss:
                d.close()

        dt = gribx.open_datatree(obj)
        try:
            assert len(dt.children) >= 2
        finally:
            dt.close()

        groups = GribxBackendEntrypoint().open_groups_as_dict(obj)
        try:
            assert len(groups) >= 3  # "/" plus at least 2 level groups
        finally:
            for d in groups.values():
                d.close()

    # Direct open_fieldset with single Field
    hc_single = gribx.open_fieldset(field0)
    assert "t" in hc_single.variables


def test_zero_copy_single_source_fieldlist_and_field_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_path, _ = _write_sample_grib(tmp_path / "zero_copy.grib2")
    fl = gribx.open_fieldlist(src_path)
    sub = fl.sel(shortName="t", level=500)
    field0 = sub[0]

    raw_calls: list[int] = []
    orig_raw = gribx.GribIndex.raw_message_bytes

    def spy_raw(self: Any, idx: int) -> bytes:
        raw_calls.append(idx)
        return orig_raw(self, idx)

    monkeypatch.setattr(gribx.GribIndex, "raw_message_bytes", spy_raw)

    # Filtered single-source FieldList across all xarray entrypoints
    ds1 = gribx.open_dataset(sub)
    ds2 = xr.open_dataset(sub, engine="gribx")
    ds3 = xr.open_dataset(sub)
    dss = gribx.open_datasets(sub)
    dt = gribx.open_datatree(sub)
    try:
        assert "t" in ds1.data_vars
        assert "t" in ds2.data_vars
        assert "t" in ds3.data_vars
        assert len(dss) == 1
        assert "t" in dss[0].data_vars
        assert len(dt.children) == 1
    finally:
        ds1.close()
        ds2.close()
        ds3.close()
        for d in dss:
            d.close()
        dt.close()

    # Single Field across all xarray entrypoints
    ds_f = gribx.open_dataset(field0)
    dss_f = gribx.open_datasets(field0)
    dt_f = gribx.open_datatree(field0)
    try:
        assert "t" in ds_f.data_vars
        assert len(dss_f) == 1
        assert len(dt_f.children) == 1
    finally:
        ds_f.close()
        for d in dss_f:
            d.close()
        dt_f.close()

    assert raw_calls == []


def test_fieldset_options_parity_single_source_and_general(tmp_path: Path) -> None:
    src_path, msgs = _write_sample_grib(tmp_path / "opts.grib2")
    fl = gribx.open_fieldlist(src_path)
    sub_iso = fl.sel(typeOfLevel="isobaricInhPa")
    dict_fs = {f"m{i}": m for i, m in enumerate(msgs[:8])}

    for obj in (sub_iso, dict_fs):
        ds = gribx.open_dataset(
            obj,
            filter_by_keys={"shortName": "t", "level": 500},
            backend_kwargs={
                "read_keys": ["centre"],
                "squeeze": False,
                "values_dtype": np.float64,
            },
        )
        try:
            assert set(ds.data_vars) == {"t"}
            assert ds["t"].dtype == np.float64
            assert "isobaricInhPa" in ds["t"].dims
            assert "GRIB_centre" in ds["t"].attrs
        finally:
            ds.close()

        dss = gribx.open_datasets(
            obj,
            backend_kwargs={
                "filter_by_keys": {"shortName": "t"},
                "read_keys": ["centre"],
                "squeeze": False,
                "values_dtype": np.float64,
            },
        )
        try:
            assert len(dss) == 1
            assert dss[0]["t"].dtype == np.float64
            assert "GRIB_centre" in dss[0]["t"].attrs
        finally:
            for d in dss:
                d.close()

    # Optional dask chunks check (guarded for environments without dask)
    if pytest.importorskip("dask", reason="dask not installed"):
        for obj in (sub_iso.sel(shortName="t"), {"a": msgs[0], "b": msgs[1]}):
            ds_c = gribx.open_dataset(obj, chunks="auto")
            try:
                assert ds_c["t"].chunks is not None
            finally:
                ds_c.close()


def test_empty_and_invalid_fieldset_errors(tmp_path: Path) -> None:
    src_path, _ = _write_sample_grib(tmp_path / "errors.grib2")
    fl = gribx.open_fieldlist(src_path)
    empty_fl = fl.sel(shortName="nonexistent")

    # Empty FieldList: EOFError for open_dataset, [] for open_datasets, empty DataTree for open_datatree
    with pytest.raises(EOFError):
        gribx.open_dataset(empty_fl)
    with pytest.raises(EOFError):
        xr.open_dataset(empty_fl, engine="gribx")
    assert gribx.open_datasets(empty_fl) == []
    dt_empty = gribx.open_datatree(empty_fl)
    try:
        assert len(dt_empty.children) == 0
    finally:
        dt_empty.close()

    # Empty dict and empty list raise EOFError
    for empty_obj in ({}, []):
        with pytest.raises(EOFError):
            gribx.open_dataset(empty_obj)
        with pytest.raises(EOFError):
            gribx.open_datasets(empty_obj)
        with pytest.raises(EOFError):
            gribx.open_datatree(empty_obj)

    # Unsupported entry types raise TypeError
    for bad_fieldset in ([123], {"a": 123}):
        with pytest.raises(TypeError):
            gribx.open_dataset(bad_fieldset)
        with pytest.raises(TypeError):
            gribx.open_datasets(bad_fieldset)

    # Invalid non-fieldset objects preserve TypeError propagation
    for bad_obj in (123, object()):
        with pytest.raises(TypeError):
            gribx.open_dataset(bad_obj)
        with pytest.raises(TypeError):
            gribx.open_datasets(bad_obj)
