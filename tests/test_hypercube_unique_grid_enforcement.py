"""Tests for hypercube unique-grid enforcement across local, remote, projected, and fallback paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import hypercube
from gribx import remote as gribx_remote
from gribx.hypercube import (
    DATA_ATTRIBUTES_KEYS,
    DatasetBuildError,
    GribFieldIndex,
    compute_index_keys,
    enforce_unique_grid,
)


class _MemoryRangeSource:
    """Minimal in-memory ByteRangeSource for lazy remote hypercube tests."""

    def __init__(self, data: bytes, url: str = "memory://mixed_grid.grib2") -> None:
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


class _PlaceholderMd5IndexProxy:
    """Duck-typed GribIndex wrapper replacing md5GridSection with a placeholder digest."""

    def __init__(self, inner: Any, placeholder: str) -> None:
        self._inner = inner
        self._placeholder = placeholder

    def metadata(self) -> list[dict[str, Any]]:
        return [dict(meta, md5GridSection=self._placeholder) for meta in self._inner.metadata()]

    def meta_one(self, index: int) -> dict[str, Any]:
        return dict(self._inner.meta_one(index), md5GridSection=self._placeholder)

    def grid_coordinates(self, index: int) -> dict[str, Any]:
        return self._inner.grid_coordinates(index)

    def decode_batch(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.decode_batch(*args, **kwargs)

    def decode_one(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.decode_one(*args, **kwargs)

    def sub_index(self, index: int) -> int:
        return int(self._inner.sub_index(index))

    def raw_message_bytes(self, index: int) -> bytes:
        return bytes(self._inner.raw_message_bytes(index))

    def __len__(self) -> int:
        return len(self._inner)


def _make_regular_ll_msg(
    *,
    lat0: float,
    lon0: float,
    step: int,
    val: float,
    short_name: str = "t",
    edition: int = 2,
    ni: int = 8,
    nj: int = 8,
) -> bytes:
    arr = np.full((nj, ni), val, dtype=np.float64)
    meta = {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat0,
        "latitudeOfLastGridPointInDegrees": lat0 - float(nj - 1),
        "longitudeOfFirstGridPointInDegrees": lon0,
        "longitudeOfLastGridPointInDegrees": lon0 + float(ni - 1),
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
        "stepRange": str(step),
    }
    if edition == 1:
        return gribx.encode_grib1_message(arr.ravel(), meta, bits_per_value=16)
    return gribx.encode_grib2_message(arr.ravel(), meta, packing="simple", bits_per_value=16)


def _make_lambert_msg(
    *,
    lov: float,
    step: int,
    val: float,
    short_name: str = "t",
    nx: int = 8,
    ny: int = 8,
) -> bytes:
    arr = np.full((ny, nx), val, dtype=np.float64)
    meta = {
        "gridType": "lambert",
        "Nx": nx,
        "Ny": ny,
        "latitudeOfFirstGridPointInDegrees": 35.0,
        "longitudeOfFirstGridPointInDegrees": 255.0,
        "LaDInDegrees": 40.0,
        "LoVInDegrees": lov,
        "Latin1InDegrees": 35.0,
        "Latin2InDegrees": 45.0,
        "DxInMetres": 10_000.0,
        "DyInMetres": 10_000.0,
        "jScansPositively": 1,
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
        "stepRange": str(step),
    }
    return gribx.encode_grib2_message(arr.ravel(), meta, packing="simple", bits_per_value=16)


def _make_rotated_ll_msg(
    *,
    south_pole_lat: float,
    south_pole_lon: float,
    step: int,
    val: float,
    short_name: str = "t",
    nx: int = 8,
    ny: int = 8,
) -> bytes:
    arr = np.full((ny, nx), val, dtype=np.float64)
    meta = {
        "gridType": "rotated_ll",
        "Ni": nx,
        "Nj": ny,
        "latitudeOfFirstGridPointInDegrees": -5.0,
        "longitudeOfFirstGridPointInDegrees": 355.0,
        "latitudeOfLastGridPointInDegrees": 2.0,
        "longitudeOfLastGridPointInDegrees": 2.0,
        "latitudeOfSouthernPoleInDegrees": south_pole_lat,
        "longitudeOfSouthernPoleInDegrees": south_pole_lon,
        "angleOfRotationInDegrees": 0.0,
        "jScansPositively": 1,
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
        "stepRange": str(step),
    }
    return gribx.encode_grib2_message(arr.ravel(), meta, packing="simple", bits_per_value=16)


def _make_reduced_gg_msg(
    *,
    pl: list[int],
    step: int,
    val: float,
    short_name: str = "t",
) -> bytes:
    npts = sum(pl)
    arr = np.full(npts, val, dtype=np.float64)
    meta = {
        "gridType": "reduced_gg",
        "N": len(pl) // 2,
        "pl": pl,
        "shortName": short_name,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240601,
        "dataTime": 0,
        "forecastTime": step,
        "stepRange": str(step),
    }
    return gribx.encode_grib2_message(arr, meta, packing="simple", bits_per_value=16)


@pytest.mark.parametrize("edition", [1, 2])
def test_same_variable_distinct_regular_ll_grids_reject_and_split_local_and_remote(
    tmp_path: Path,
    edition: int,
) -> None:
    msg_a = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0, edition=edition)
    msg_b = _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=295.0, edition=edition)
    raw = msg_a + msg_b
    grib_path = tmp_path / f"mixed_same_shape_e{edition}.grib{edition}"
    grib_path.write_bytes(raw)

    idx_a = gribx.GribIndex.from_bytes(msg_a)
    idx_b = gribx.GribIndex.from_bytes(msg_b)
    md5_a = idx_a.meta_one(0)["md5GridSection"]
    md5_b = idx_b.meta_one(0)["md5GridSection"]
    coords_a = idx_a.grid_coordinates(0)
    coords_b = idx_b.grid_coordinates(0)
    assert md5_a != md5_b

    expected_by_lat0 = {
        50.0: (coords_a["latitudes"], coords_a["longitudes"], 280.0),
        -10.0: (coords_b["latitudes"], coords_b["longitudes"], 295.0),
    }

    sources: list[tuple[Any, dict[str, Any]]] = [
        (raw, {}),
        (grib_path, {}),
        (_MemoryRangeSource(raw, f"memory://mixed_e{edition}.grib"), {"header_probe": True}),
    ]

    for source, extra_kw in sources:
        with pytest.raises(DatasetBuildError) as exc_info:
            xr.open_dataset(source, engine="gribx", **extra_kw)
        err = exc_info.value
        assert err.args[1] == "md5GridSection"
        suggested = err.args[2]
        assert suggested == [{"md5GridSection": md5_a}, {"md5GridSection": md5_b}]
        msg_text = str(err)
        assert "md5GridSection" in msg_text
        assert "open_datasets" in msg_text
        assert "open_datatree" in msg_text

        # Every suggested filter_by_keys opens its exact grid with bit-exact coords and values.
        opened_lat0s: set[float] = set()
        for fbk in suggested:
            with xr.open_dataset(
                source,
                engine="gribx",
                backend_kwargs={"filter_by_keys": fbk, "cache_index": False, **extra_kw},
            ) as ds_one:
                lat0 = float(ds_one["latitude"].values[0])
                opened_lat0s.add(lat0)
                exp_lat, exp_lon, exp_val = expected_by_lat0[lat0]
                np.testing.assert_allclose(ds_one["latitude"].values, exp_lat, rtol=0, atol=0)
                np.testing.assert_allclose(ds_one["longitude"].values, exp_lon, rtol=0, atol=0)
                np.testing.assert_allclose(
                    ds_one["t"].values, np.full((8, 8), exp_val, dtype=np.float32), rtol=0, atol=0
                )
        assert opened_lat0s == {50.0, -10.0}

        # open_datasets splits into 2 datasets with exact coords and data.
        dss = gribx.open_datasets(source, **extra_kw)
        try:
            assert len(dss) == 2
            seen_lat0s: set[float] = set()
            for ds in dss:
                assert ds["t"].shape == (8, 8)
                lat0 = float(ds["latitude"].values[0])
                seen_lat0s.add(lat0)
                exp_lat, exp_lon, exp_val = expected_by_lat0[lat0]
                np.testing.assert_allclose(ds["latitude"].values, exp_lat, rtol=0, atol=0)
                np.testing.assert_allclose(ds["longitude"].values, exp_lon, rtol=0, atol=0)
                np.testing.assert_allclose(
                    ds["t"].values, np.full((8, 8), exp_val, dtype=np.float32), rtol=0, atol=0
                )
            assert seen_lat0s == {50.0, -10.0}
        finally:
            for ds in dss:
                ds.close()

        # open_datatree also produces two distinct non-root groups without merging grids.
        dt = gribx.open_datatree(source, **extra_kw)
        try:
            child_nodes = [dt[name] for name in dt.children]
            assert len(child_nodes) == 2
            dt_lat0s = {float(node.ds["latitude"].values[0]) for node in child_nodes}
            assert dt_lat0s == {50.0, -10.0}
        finally:
            dt.close()

    # FieldList.to_xarray / to_datasets also reject and split cleanly.
    fl = gribx.open_fieldlist(grib_path)
    with pytest.raises(DatasetBuildError) as fl_exc:
        fl.to_xarray()
    assert fl_exc.value.args[1] == "md5GridSection"
    fl_dss = fl.to_datasets()
    try:
        assert len(fl_dss) == 2
        assert {float(ds["latitude"].values[0]) for ds in fl_dss} == {50.0, -10.0}
    finally:
        for ds in fl_dss:
            ds.close()

    # Multi-value md5GridSection filter narrows cleanly without recursion errors.
    narrowed = gribx.open_datasets(raw, filter_by_keys={"md5GridSection": [md5_a, md5_b]})
    try:
        assert len(narrowed) == 2
        assert {float(ds["latitude"].values[0]) for ds in narrowed} == {50.0, -10.0}
    finally:
        for ds in narrowed:
            ds.close()


def test_multi_variable_multi_grid_merges_compatible_variables_per_grid() -> None:
    raw = (
        _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0, short_name="t")
        + _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=5.0, short_name="u")
        + _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=295.0, short_name="t")
        + _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=-3.0, short_name="u")
    )
    dss = gribx.open_datasets(raw)
    try:
        assert len(dss) == 2
        by_lat0 = {float(ds["latitude"].values[0]): ds for ds in dss}
        assert set(by_lat0) == {50.0, -10.0}
        assert set(by_lat0[50.0].data_vars) == {"t", "u"}
        assert set(by_lat0[-10.0].data_vars) == {"t", "u"}
        np.testing.assert_allclose(by_lat0[50.0]["t"].values, np.full((8, 8), 280.0), rtol=0, atol=0)
        np.testing.assert_allclose(by_lat0[50.0]["u"].values, np.full((8, 8), 5.0), rtol=0, atol=0)
        np.testing.assert_allclose(by_lat0[-10.0]["t"].values, np.full((8, 8), 295.0), rtol=0, atol=0)
        np.testing.assert_allclose(by_lat0[-10.0]["u"].values, np.full((8, 8), -3.0), rtol=0, atol=0)
    finally:
        for ds in dss:
            ds.close()


def test_distinct_same_shape_lambert_rotated_ll_and_reduced_gg_grids() -> None:
    # 1. Lambert Conformal (same 8x8 shape, distinct central meridian LoVInDegrees).
    lcc_a = _make_lambert_msg(lov=260.0, step=0, val=275.0)
    lcc_b = _make_lambert_msg(lov=280.0, step=6, val=290.0)
    lcc_raw = lcc_a + lcc_b
    exp_lcc_a = gribx.GribIndex.from_bytes(lcc_a).grid_coordinates(0)
    exp_lcc_b = gribx.GribIndex.from_bytes(lcc_b).grid_coordinates(0)

    with pytest.raises(DatasetBuildError) as lcc_exc:
        xr.open_dataset(lcc_raw, engine="gribx")
    assert lcc_exc.value.args[1] == "md5GridSection"
    lcc_dss = gribx.open_datasets(lcc_raw)
    try:
        assert len(lcc_dss) == 2
        by_lov = {float(ds["t"].attrs["GRIB_LoVInDegrees"]): ds for ds in lcc_dss}
        assert set(by_lov) == {260.0, 280.0}
        np.testing.assert_allclose(
            by_lov[260.0]["latitude"].values, exp_lcc_a["latitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_lov[260.0]["longitude"].values, exp_lcc_a["longitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(by_lov[260.0]["t"].values, np.full((8, 8), 275.0), rtol=0, atol=0)
        np.testing.assert_allclose(
            by_lov[280.0]["latitude"].values, exp_lcc_b["latitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_lov[280.0]["longitude"].values, exp_lcc_b["longitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(by_lov[280.0]["t"].values, np.full((8, 8), 290.0), rtol=0, atol=0)
    finally:
        for ds in lcc_dss:
            ds.close()

    # 2. Rotated lat-lon (same 8x8 shape, distinct southern pole latitude).
    rot_a = _make_rotated_ll_msg(south_pole_lat=-35.0, south_pole_lon=10.0, step=0, val=265.0)
    rot_b = _make_rotated_ll_msg(south_pole_lat=-50.0, south_pole_lon=10.0, step=6, val=285.0)
    rot_raw = rot_a + rot_b
    exp_rot_a = gribx.GribIndex.from_bytes(rot_a).grid_coordinates(0)
    exp_rot_b = gribx.GribIndex.from_bytes(rot_b).grid_coordinates(0)

    with pytest.raises(DatasetBuildError) as rot_exc:
        xr.open_dataset(rot_raw, engine="gribx")
    assert rot_exc.value.args[1] == "md5GridSection"
    rot_dss = gribx.open_datasets(rot_raw)
    try:
        assert len(rot_dss) == 2
        by_sp = {float(ds["t"].attrs["GRIB_latitudeOfSouthernPoleInDegrees"]): ds for ds in rot_dss}
        assert set(by_sp) == {-35.0, -50.0}
        np.testing.assert_allclose(
            by_sp[-35.0]["latitude"].values, exp_rot_a["latitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_sp[-35.0]["longitude"].values, exp_rot_a["longitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(by_sp[-35.0]["t"].values, np.full((8, 8), 265.0), rtol=0, atol=0)
        np.testing.assert_allclose(
            by_sp[-50.0]["latitude"].values, exp_rot_b["latitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_sp[-50.0]["longitude"].values, exp_rot_b["longitudes"].reshape(8, 8), rtol=0, atol=0
        )
        np.testing.assert_allclose(by_sp[-50.0]["t"].values, np.full((8, 8), 285.0), rtol=0, atol=0)
    finally:
        for ds in rot_dss:
            ds.close()

    # 3. Reduced Gaussian (same numberOfPoints=40 and N=2, distinct pl row counts).
    pl_a = [8, 12, 12, 8]
    pl_b = [6, 14, 14, 6]
    rgg_a = _make_reduced_gg_msg(pl=pl_a, step=0, val=260.0)
    rgg_b = _make_reduced_gg_msg(pl=pl_b, step=6, val=300.0)
    rgg_raw = rgg_a + rgg_b
    exp_rgg_a = gribx.GribIndex.from_bytes(rgg_a).grid_coordinates(0)
    exp_rgg_b = gribx.GribIndex.from_bytes(rgg_b).grid_coordinates(0)

    with pytest.raises(DatasetBuildError) as rgg_exc:
        xr.open_dataset(rgg_raw, engine="gribx")
    assert rgg_exc.value.args[1] == "md5GridSection"
    rgg_dss = gribx.open_datasets(rgg_raw)
    try:
        assert len(rgg_dss) == 2
        by_pl = {tuple(int(x) for x in ds["t"].attrs["GRIB_pl"]): ds for ds in rgg_dss}
        assert set(by_pl) == {tuple(pl_a), tuple(pl_b)}
        np.testing.assert_allclose(
            by_pl[tuple(pl_a)]["latitude"].values, exp_rgg_a["latitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_pl[tuple(pl_a)]["longitude"].values, exp_rgg_a["longitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(by_pl[tuple(pl_a)]["t"].values, np.full(40, 260.0), rtol=0, atol=0)
        np.testing.assert_allclose(
            by_pl[tuple(pl_b)]["latitude"].values, exp_rgg_b["latitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(
            by_pl[tuple(pl_b)]["longitude"].values, exp_rgg_b["longitudes"], rtol=0, atol=0
        )
        np.testing.assert_allclose(by_pl[tuple(pl_b)]["t"].values, np.full(40, 300.0), rtol=0, atol=0)
    finally:
        for ds in rgg_dss:
            ds.close()


@pytest.mark.parametrize("placeholder", ["0" * 32, "", "undef"])
def test_unusable_md5_fallback_rejects_and_splits_regular_ll_and_multi_key(
    monkeypatch: pytest.MonkeyPatch,
    placeholder: str,
) -> None:
    msg_a = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0)
    msg_b = _make_regular_ll_msg(lat0=50.0, lon0=110.0, step=6, val=290.0)
    msg_c = _make_regular_ll_msg(lat0=-10.0, lon0=0.0, step=12, val=300.0)
    raw = msg_a + msg_b + msg_c

    orig_inspect = gribx._gribx_rs.inspect_grib_prefix

    def _patched_inspect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_inspect(*args, **kwargs)
        out["meta"]["md5GridSection"] = placeholder
        return out

    monkeypatch.setattr(gribx._gribx_rs, "inspect_grib_prefix", _patched_inspect)

    src = _MemoryRangeSource(raw, "memory://placeholder_multi.grib2")
    with pytest.raises(DatasetBuildError) as exc_info:
        xr.open_dataset(src, engine="gribx", header_probe=True)
    assert exc_info.value.args[1] != "md5GridSection"
    assert len(exc_info.value.args[2]) >= 2

    # Recursive multi-key fallback split separates all 3 domains cleanly.
    dss = gribx.open_datasets(src, header_probe=True)
    try:
        assert len(dss) == 3
        corners = {
            (float(ds["latitude"].values[0]), float(ds["longitude"].values[0])): float(ds["t"].values[0, 0])
            for ds in dss
        }
        assert corners == {
            (50.0, 0.0): 280.0,
            (50.0, 110.0): 290.0,
            (-10.0, 0.0): 300.0,
        }
    finally:
        for ds in dss:
            ds.close()

    # Same-header messages (identical step/time/level/paramId) on two grids with placeholder MD5
    # collapse into one field_ids_index row and must still split cleanly per message.
    same_hdr_raw = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0) + _make_regular_ll_msg(
        lat0=-10.0, lon0=110.0, step=0, val=295.0
    )
    same_hdr_src = _MemoryRangeSource(same_hdr_raw, "memory://placeholder_same_hdr.grib2")
    with pytest.raises(DatasetBuildError):
        xr.open_dataset(same_hdr_src, engine="gribx", header_probe=True)
    same_hdr_dss = gribx.open_datasets(same_hdr_src, header_probe=True)
    try:
        assert len(same_hdr_dss) == 2
        assert {float(ds["latitude"].values[0]) for ds in same_hdr_dss} == {50.0, -10.0}
    finally:
        for ds in same_hdr_dss:
            ds.close()


def test_unusable_md5_fallback_for_projected_reduced_gg_and_ignore_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zero_md5 = "0" * 32
    orig_inspect = gribx._gribx_rs.inspect_grib_prefix

    def _zero_inspect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_inspect(*args, **kwargs)
        out["meta"]["md5GridSection"] = zero_md5
        return out

    monkeypatch.setattr(gribx._gribx_rs, "inspect_grib_prefix", _zero_inspect)

    # 1. Lambert fallback splits on LoVInDegrees under synthetic all-zero MD5.
    lcc_raw = _make_lambert_msg(lov=260.0, step=0, val=275.0) + _make_lambert_msg(
        lov=280.0, step=6, val=290.0
    )
    lcc_src = _MemoryRangeSource(lcc_raw, "memory://zero_lcc.grib2")
    with pytest.raises(DatasetBuildError) as lcc_exc:
        xr.open_dataset(lcc_src, engine="gribx", header_probe=True)
    assert lcc_exc.value.args[1] == "LoVInDegrees"
    lcc_dss = gribx.open_datasets(lcc_src, header_probe=True)
    try:
        assert len(lcc_dss) == 2
        assert {float(ds["t"].attrs["GRIB_LoVInDegrees"]) for ds in lcc_dss} == {260.0, 280.0}
    finally:
        for ds in lcc_dss:
            ds.close()

    # 2. Reduced Gaussian fallback splits on sequence-valued `pl` and supports filter_by_keys={'pl': ...}.
    pl_a = [8, 12, 12, 8]
    pl_b = [6, 14, 14, 6]
    rgg_raw = _make_reduced_gg_msg(pl=pl_a, step=0, val=260.0) + _make_reduced_gg_msg(
        pl=pl_b, step=6, val=300.0
    )
    rgg_src = _MemoryRangeSource(rgg_raw, "memory://zero_rgg.grib2")
    with pytest.raises(DatasetBuildError) as rgg_exc:
        xr.open_dataset(rgg_src, engine="gribx", header_probe=True)
    assert rgg_exc.value.args[1] == "pl"
    assert rgg_exc.value.args[2] == [{"pl": tuple(pl_a)}, {"pl": tuple(pl_b)}]

    rgg_dss = gribx.open_datasets(rgg_src, header_probe=True)
    try:
        assert len(rgg_dss) == 2
        by_pl = {tuple(int(x) for x in ds["t"].attrs["GRIB_pl"]): ds for ds in rgg_dss}
        assert set(by_pl) == {tuple(pl_a), tuple(pl_b)}
        np.testing.assert_allclose(by_pl[tuple(pl_a)]["t"].values, np.full(40, 260.0), rtol=0, atol=0)
        np.testing.assert_allclose(by_pl[tuple(pl_b)]["t"].values, np.full(40, 300.0), rtol=0, atol=0)
    finally:
        for ds in rgg_dss:
            ds.close()

    # Local open_dataset with filter_by_keys={'pl': tuple(pl_a)} also filters cleanly.
    with xr.open_dataset(
        rgg_raw,
        engine="gribx",
        backend_kwargs={"filter_by_keys": {"pl": tuple(pl_a)}},
    ) as ds_pl_a:
        assert tuple(int(x) for x in ds_pl_a["t"].attrs["GRIB_pl"]) == tuple(pl_a)
        np.testing.assert_allclose(ds_pl_a["t"].values, np.full(40, 260.0), rtol=0, atol=0)

    # 3. Single-grid multi-step dataset with synthetic all-zero MD5 still opens as one hypercube.
    single_raw = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0) + _make_regular_ll_msg(
        lat0=50.0, lon0=0.0, step=6, val=282.0
    )
    with xr.open_dataset(
        _MemoryRangeSource(single_raw, "memory://zero_single.grib2"),
        engine="gribx",
        header_probe=True,
    ) as ds_single:
        assert ds_single["t"].shape == (2, 8, 8)
        np.testing.assert_allclose(ds_single["t"].values[0], np.full((8, 8), 280.0), rtol=0, atol=0)
        np.testing.assert_allclose(ds_single["t"].values[1], np.full((8, 8), 282.0), rtol=0, atol=0)

    # 4. ignore_keys=("md5GridSection",) falls back to geometry keys instead of silently merging.
    monkeypatch.setattr(gribx._gribx_rs, "inspect_grib_prefix", orig_inspect)
    mixed_raw = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0) + _make_regular_ll_msg(
        lat0=-10.0, lon0=110.0, step=6, val=295.0
    )
    with pytest.raises(DatasetBuildError) as ign_exc:
        xr.open_dataset(mixed_raw, engine="gribx", backend_kwargs={"ignore_keys": ("md5GridSection",)})
    assert ign_exc.value.args[1] != "md5GridSection"
    ign_dss = gribx.open_datasets(mixed_raw, ignore_keys=("md5GridSection",))
    try:
        assert len(ign_dss) == 2
        assert {float(ds["latitude"].values[0]) for ds in ign_dss} == {50.0, -10.0}
    finally:
        for ds in ign_dss:
            ds.close()


def test_remote_wgrib2_sidecar_allows_md5_grid_section_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    msg_a = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0)
    msg_b = _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=295.0)
    raw = msg_a + msg_b
    md5_a = gribx.GribIndex.from_bytes(msg_a).meta_one(0)["md5GridSection"]
    md5_b = gribx.GribIndex.from_bytes(msg_b).meta_one(0)["md5GridSection"]
    idx_text = f"1:0:d=2024060100:TMP:surface:anl:\n2:{len(msg_a)}:d=2024060100:TMP:surface:6 hour fcst:\n"

    monkeypatch.setattr(
        gribx_remote,
        "_fetch_sidecar_text_from_source",
        lambda *args, **kwargs: idx_text,
    )

    src = _MemoryRangeSource(raw, "memory://wgrib2_mixed.grib2")
    with xr.open_dataset(
        src,
        engine="gribx",
        index_url="memory://wgrib2_mixed.grib2.idx",
        filter_by_keys={"md5GridSection": md5_a},
    ) as dsa:
        assert float(dsa["latitude"].values[0]) == 50.0
        np.testing.assert_allclose(dsa["t"].values, np.full((8, 8), 280.0), rtol=0, atol=0)

    with xr.open_dataset(
        src,
        engine="gribx",
        index_url="memory://wgrib2_mixed.grib2.idx",
        filter_by_keys={"md5GridSection": md5_b},
    ) as dsb:
        assert float(dsb["latitude"].values[0]) == -10.0
        np.testing.assert_allclose(dsb["t"].values, np.full((8, 8), 295.0), rtol=0, atol=0)


def test_single_grid_non_regression_attrs_parity_and_o1_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "md5GridSection" not in DATA_ATTRIBUTES_KEYS

    raw = (
        _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0, short_name="t")
        + _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=6, val=285.0, short_name="t")
        + _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=10.0, short_name="u")
        + _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=6, val=12.0, short_name="u")
    )

    with xr.open_dataset(raw, engine="gribx") as ds:
        assert ds["t"].shape == (2, 8, 8)
        assert ds["u"].shape == (2, 8, 8)
        assert "GRIB_md5GridSection" not in ds["t"].attrs
        assert "GRIB_md5GridSection" not in ds["u"].attrs
        assert ds["t"].attrs["GRIB_gridType"] == "regular_ll"
        assert ds["t"].attrs["GRIB_numberOfPoints"] == 64

    dss = gribx.open_datasets(raw)
    try:
        assert len(dss) == 1
        assert "GRIB_md5GridSection" not in dss[0]["t"].attrs
    finally:
        for ds in dss:
            ds.close()

    dt = gribx.open_datatree(raw)
    try:
        assert list(dt.children) == ["surface"]
        assert "GRIB_md5GridSection" not in dt["surface"].ds["t"].attrs
    finally:
        dt.close()

    # Verify O(1) fast path: enforce_unique_grid makes zero meta_for FFI calls on usable md5GridSection.
    gidx = gribx.GribIndex.from_bytes(raw)
    fi = GribFieldIndex.from_grib_index(gidx, "<bytes>", compute_index_keys())
    _, var_fi = fi.partition_by("paramId")[0]
    meta_calls = 0
    orig_meta_for = GribFieldIndex.meta_for

    def _spy_meta_for(self: GribFieldIndex, msg_idx: int) -> dict[str, Any]:
        nonlocal meta_calls
        meta_calls += 1
        return orig_meta_for(self, msg_idx)

    monkeypatch.setattr(GribFieldIndex, "meta_for", _spy_meta_for)
    enforce_unique_grid(var_fi, "regular_ll")
    assert meta_calls == 0

    # Verify direct proxy fallback invokes meta_for and catches distinct grids when md5 is placeholder.
    mixed_idx = gribx.GribIndex.from_bytes(
        _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0)
        + _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=295.0)
    )
    proxy_fi = GribFieldIndex.from_grib_index(
        _PlaceholderMd5IndexProxy(mixed_idx, "0" * 32),  # type: ignore[arg-type]
        "<proxy>",
        compute_index_keys(),
    )
    with pytest.raises(DatasetBuildError) as proxy_exc:
        enforce_unique_grid(proxy_fi, "regular_ll")
    assert proxy_exc.value.args[1] in (
        "longitudeOfFirstGridPointInDegrees",
        "latitudeOfFirstGridPointInDegrees",
    )
    assert meta_calls == 2
    sub_first = proxy_fi.subindex(proxy_exc.value.args[2][0])
    assert sum(len(mids) for _, mids in sub_first.iter_index()) == 1
    assert hypercube.open_from_index(sub_first).variables["t"].data.shape == (8, 8)


def test_fallback_defined_vs_missing_geometry_key_and_remote_meta_undef_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zero_md5 = "0" * 32
    raw_same = _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0) + _make_regular_ll_msg(
        lat0=50.0, lon0=0.0, step=6, val=285.0
    )
    base_idx = gribx.GribIndex.from_bytes(raw_same)

    class _MixedDefinedMissingProxy(_PlaceholderMd5IndexProxy):
        def __init__(self, inner: Any, key: str, defined_val: Any) -> None:
            super().__init__(inner, zero_md5)
            self._key = key
            self._defined_val = defined_val

        def _patch(self, i: int, meta: dict[str, Any]) -> dict[str, Any]:
            out = dict(meta, md5GridSection=zero_md5)
            if i == 0:
                out[self._key] = self._defined_val
            else:
                out[self._key] = None
            return out

        def metadata(self) -> list[dict[str, Any]]:
            return [self._patch(i, m) for i, m in enumerate(self._inner.metadata())]

        def meta_one(self, index: int) -> dict[str, Any]:
            return self._patch(index, self._inner.meta_one(index))

    # 1. Mixed defined vs None/missing on both scalar (di) and sequence (pl) geometry keys raises & splits.
    for key, def_val, expected_fbk_val in (
        ("iDirectionIncrementInDegrees", 1.0, 1.0),
        ("pl", [8, 8, 8, 8], (8, 8, 8, 8)),
    ):
        proxy = _MixedDefinedMissingProxy(base_idx, key, def_val)
        fi = GribFieldIndex.from_grib_index(proxy, "<proxy>", compute_index_keys())  # type: ignore[arg-type]
        with pytest.raises(DatasetBuildError) as exc_info:
            enforce_unique_grid(fi, "regular_ll")
        assert exc_info.value.args[1] == key
        assert exc_info.value.args[2] == [{key: expected_fbk_val}, {key: "undef"}]
        sub_def = fi.subindex(exc_info.value.args[2][0])
        sub_undef = fi.subindex(exc_info.value.args[2][1])
        assert [mid for _, mids in sub_def.iter_index() for mid in mids] == [0]
        assert [mid for _, mids in sub_undef.iter_index() for mid in mids] == [1]

    # 2. Remote _meta_matches_filter_keys handles None/missing consistently with GribFieldIndex.subindex.
    meta_with_none = {"shortName": "t", "pl": None, "iDirectionIncrementInDegrees": None}
    meta_missing: dict[str, Any] = {"shortName": "t"}
    meta_defined = {"shortName": "t", "pl": [8, 8, 8, 8], "iDirectionIncrementInDegrees": 1.0}

    assert gribx_remote._meta_matches_filter_keys(meta_with_none, {"pl": "undef"}) is True
    assert gribx_remote._meta_matches_filter_keys(meta_missing, {"pl": "undef"}) is True
    assert gribx_remote._meta_matches_filter_keys(meta_defined, {"pl": "undef"}) is False
    assert gribx_remote._meta_matches_filter_keys(meta_with_none, {"pl": (8, 8, 8, 8)}) is False
    assert gribx_remote._meta_matches_filter_keys(meta_missing, {"pl": (8, 8, 8, 8)}) is False
    assert gribx_remote._meta_matches_filter_keys(meta_defined, {"pl": (8, 8, 8, 8)}) is True

    assert (
        gribx_remote._meta_matches_filter_keys(meta_with_none, {"iDirectionIncrementInDegrees": "undef"})
        is True
    )
    assert (
        gribx_remote._meta_matches_filter_keys(meta_missing, {"iDirectionIncrementInDegrees": "undef"})
        is True
    )
    assert (
        gribx_remote._meta_matches_filter_keys(meta_with_none, {"iDirectionIncrementInDegrees": 1.0}) is False
    )
    assert (
        gribx_remote._meta_matches_filter_keys(meta_missing, {"iDirectionIncrementInDegrees": 1.0}) is False
    )
    assert gribx_remote._meta_matches_filter_keys(meta_defined, {"iDirectionIncrementInDegrees": 1.0}) is True

    # 3. Multi-variable open_dataset under placeholder MD5 reports all grids in index, not only first var.
    multi_var_raw = (
        _make_regular_ll_msg(lat0=50.0, lon0=0.0, step=0, val=280.0, short_name="t")
        + _make_regular_ll_msg(lat0=-10.0, lon0=110.0, step=6, val=295.0, short_name="t")
        + _make_regular_ll_msg(lat0=20.0, lon0=40.0, step=0, val=10.0, short_name="u")
    )
    orig_inspect = gribx._gribx_rs.inspect_grib_prefix

    def _zero_inspect(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = orig_inspect(*args, **kwargs)
        out["meta"]["md5GridSection"] = zero_md5
        return out

    monkeypatch.setattr(gribx._gribx_rs, "inspect_grib_prefix", _zero_inspect)
    with pytest.raises(DatasetBuildError) as mv_exc:
        xr.open_dataset(
            _MemoryRangeSource(multi_var_raw, "memory://zero_multivar.grib2"),
            engine="gribx",
            header_probe=True,
        )
    split_key = mv_exc.value.args[1]
    assert len(mv_exc.value.args[2]) == 3
    assert len({entry[split_key] for entry in mv_exc.value.args[2]}) == 3
