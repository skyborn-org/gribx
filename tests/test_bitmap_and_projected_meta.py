"""Tests for bitmapPresent/numberOfMissing read keys and projected GRID_TYPE_MAP alignment."""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _require_bitmap_meta_extension() -> Any:
    import gribx

    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        raw = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.meta_one(0)
    assert "bitmapPresent" in meta
    assert "numberOfMissing" in meta
    return gribx


def _synth_grib2_bitmap(
    *,
    short_name: str,
    use_bitmap: bool,
    n_missing: int,
    nx: int = 4,
    ny: int = 3,
    step: int = 0,
) -> tuple[bytes, int, int]:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        n_pts = nx * ny
        eccodes.codes_set(gid, "Ni", nx)
        eccodes.codes_set(gid, "Nj", ny)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 15.0)
        eccodes.codes_set(gid, "iDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "jDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "shortName", short_name)
        eccodes.codes_set(gid, "step", step)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", 16)

        vals = np.linspace(270.0, 290.0, n_pts, dtype=np.float64)
        if use_bitmap:
            mv = float(eccodes.codes_get(gid, "missingValue"))
            eccodes.codes_set(gid, "bitmapPresent", 1)
            vals[:n_missing] = mv
        else:
            eccodes.codes_set(gid, "bitmapPresent", 0)
        eccodes.codes_set_values(gid, vals)
        ec_bmp = int(eccodes.codes_get(gid, "bitmapPresent"))
        ec_miss = int(eccodes.codes_get(gid, "numberOfMissing"))
        return bytes(eccodes.codes_get_message(gid)), ec_bmp, ec_miss
    finally:
        eccodes.codes_release(gid)


def _synth_grib1_bitmap(
    *,
    short_name: str,
    use_bitmap: bool,
    n_missing: int,
    nx: int = 4,
    ny: int = 3,
) -> tuple[bytes, int, int]:
    eccodes = pytest.importorskip("eccodes")
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib1")
    try:
        n_pts = nx * ny
        eccodes.codes_set(gid, "Ni", nx)
        eccodes.codes_set(gid, "Nj", ny)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 15.0)
        eccodes.codes_set(gid, "iDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "jDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "shortName", short_name)
        eccodes.codes_set(gid, "bitsPerValue", 16)

        vals = np.linspace(270.0, 290.0, n_pts, dtype=np.float64)
        if use_bitmap:
            mv = float(eccodes.codes_get(gid, "missingValue"))
            eccodes.codes_set(gid, "bitmapPresent", 1)
            vals[:n_missing] = mv
        else:
            eccodes.codes_set(gid, "bitmapPresent", 0)
        eccodes.codes_set_values(gid, vals)
        ec_bmp = int(eccodes.codes_get(gid, "bitmapPresent"))
        ec_miss = int(eccodes.codes_get(gid, "numberOfMissing"))
        return bytes(eccodes.codes_get_message(gid)), ec_bmp, ec_miss
    finally:
        eccodes.codes_release(gid)


def _split_grib2_sections(raw: bytes) -> tuple[bytes, list[tuple[int, bytes]]]:
    assert raw[:4] == b"GRIB"
    assert raw[-4:] == b"7777"
    header = raw[:16]
    cursor = 16
    end = len(raw) - 4
    sections: list[tuple[int, bytes]] = []
    while cursor < end:
        sec_len = struct.unpack(">I", raw[cursor : cursor + 4])[0]
        sec_num = raw[cursor + 4]
        sections.append((sec_num, raw[cursor : cursor + sec_len]))
        cursor += sec_len
    return header, sections


def _build_multi_submessage_grib2_with_reused_bitmap(
    n_missing_bmp: int = 3,
) -> bytes:
    """Build a single GRIB2 message with:
    - submessage 0 (t): inline bitmap (indicator=0) with ``n_missing_bmp`` missing points
    - submessage 1 (u): reused bitmap (indicator=254) referencing submessage 0's bitmap
    - submessage 2 (z): no bitmap (indicator=255)
    """
    m0, _, _ = _synth_grib2_bitmap(short_name="t", use_bitmap=True, n_missing=n_missing_bmp, step=0)
    m1, _, _ = _synth_grib2_bitmap(short_name="u", use_bitmap=True, n_missing=n_missing_bmp, step=0)
    m2, _, _ = _synth_grib2_bitmap(short_name="z", use_bitmap=False, n_missing=0, step=0)

    hdr, secs0 = _split_grib2_sections(m0)
    _, secs1 = _split_grib2_sections(m1)
    _, secs2 = _split_grib2_sections(m2)

    sec1 = next(b for n, b in secs0 if n == 1)
    sec3 = next(b for n, b in secs0 if n == 3)

    body = bytearray(sec1)
    body.extend(sec3)
    for n, b in secs0:
        if n in (4, 5, 6, 7):
            body.extend(b)
    for n, b in secs1:
        if n in (4, 5, 7):
            body.extend(b)
        elif n == 6:
            # Indicator 254: reuse previous bitmap within the same GRIB2 message
            body.extend(struct.pack(">IBB", 6, 6, 254))
    for n, b in secs2:
        if n in (4, 5, 6, 7):
            body.extend(b)

    total_len = 16 + len(body) + 4
    out_hdr = hdr[:8] + struct.pack(">Q", total_len)
    return out_hdr + bytes(body) + b"7777"


def test_hypercube_submessage_view_and_grid_type_map() -> None:
    from gribx.hypercube import GRID_TYPE_MAP, SubmessageView, read_data_var_attrs

    view = SubmessageView(
        {
            "bitmapPresent": 0,
            "numberOfMissing": 0,
            "DiInMetres": 50000.0,
            "DjInMetres": 50000.0,
            "orientationOfTheGridInDegrees": 260.0,
            "projectionCentreFlag": 128,
        },
        sub_index=0,
    )
    assert view["bitmapPresent"] == 0
    assert view["bitmapPresent:int"] == 0
    assert view["numberOfMissing"] == 0
    attrs = read_data_var_attrs(
        view,
        [
            "bitmapPresent",
            "numberOfMissing",
            "DiInMetres",
            "DjInMetres",
            "orientationOfTheGridInDegrees",
            "projectionCentreFlag",
        ],
    )
    assert attrs["GRIB_bitmapPresent"] == 0
    assert isinstance(attrs["GRIB_bitmapPresent"], int)
    assert attrs["GRIB_numberOfMissing"] == 0
    assert isinstance(attrs["GRIB_numberOfMissing"], int)
    assert attrs["GRIB_DiInMetres"] == 50000.0
    assert attrs["GRIB_DjInMetres"] == 50000.0
    assert attrs["GRIB_orientationOfTheGridInDegrees"] == 260.0
    assert attrs["GRIB_projectionCentreFlag"] == 128

    for gt in ("mercator", "mercator_lam"):
        keys = set(GRID_TYPE_MAP[gt])
        assert {"DiInMetres", "DjInMetres", "orientationOfTheGridInDegrees"}.issubset(keys)

    for gt in ("polar_stereographic", "polar_stereographic_lam"):
        keys = set(GRID_TYPE_MAP[gt])
        assert {
            "DxInMetres",
            "DyInMetres",
            "orientationOfTheGridInDegrees",
            "projectionCentreFlag",
        }.issubset(keys)

    for gt in ("lambert", "lambert_lam"):
        keys = set(GRID_TYPE_MAP[gt])
        assert {"LaDInDegrees", "LoVInDegrees", "DxInMetres", "DyInMetres"}.issubset(keys)


@pytest.mark.parametrize(
    ("use_bitmap", "n_missing"),
    [
        (False, 0),
        (True, 5),
        (True, 12),  # all-NaN field
    ],
)
def test_grib2_bitmap_present_and_number_of_missing_parity(
    tmp_path: Path, use_bitmap: bool, n_missing: int
) -> None:
    gribx = _require_bitmap_meta_extension()
    raw, ec_bmp, ec_miss = _synth_grib2_bitmap(
        short_name="t",
        use_bitmap=use_bitmap,
        n_missing=n_missing,
    )
    path = tmp_path / f"grib2_bmp_{use_bitmap}_{n_missing}.grib2"
    path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(path))
    m_one = idx.meta_one(0)
    m_all = idx.metadata()[0]
    for m in (m_one, m_all):
        assert isinstance(m["bitmapPresent"], int)
        assert isinstance(m["numberOfMissing"], int)
        assert m["bitmapPresent"] == ec_bmp
        assert m["numberOfMissing"] == ec_miss

    ds = gribx.open_dataset(str(path), read_keys=["bitmapPresent", "numberOfMissing"])
    try:
        da = ds["t"]
        assert da.attrs["GRIB_bitmapPresent"] == ec_bmp
        assert isinstance(da.attrs["GRIB_bitmapPresent"], int)
        assert da.attrs["GRIB_numberOfMissing"] == ec_miss
        assert isinstance(da.attrs["GRIB_numberOfMissing"], int)
    finally:
        ds.close()


@pytest.mark.parametrize(
    ("use_bitmap", "n_missing"),
    [
        (False, 0),
        (True, 4),
        (True, 12),  # all-NaN field
    ],
)
def test_grib1_bitmap_present_and_number_of_missing_parity(
    tmp_path: Path, use_bitmap: bool, n_missing: int
) -> None:
    gribx = _require_bitmap_meta_extension()
    raw, ec_bmp, ec_miss = _synth_grib1_bitmap(
        short_name="t",
        use_bitmap=use_bitmap,
        n_missing=n_missing,
    )
    path = tmp_path / f"grib1_bmp_{use_bitmap}_{n_missing}.grib"
    path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(path))
    m = idx.meta_one(0)
    assert isinstance(m["bitmapPresent"], int)
    assert isinstance(m["numberOfMissing"], int)
    assert m["bitmapPresent"] == ec_bmp
    assert m["numberOfMissing"] == ec_miss

    ds = gribx.open_dataset(str(path), read_keys=["bitmapPresent", "numberOfMissing"])
    try:
        da = ds["t"]
        assert da.attrs["GRIB_bitmapPresent"] == ec_bmp
        assert da.attrs["GRIB_numberOfMissing"] == ec_miss
    finally:
        ds.close()


def test_grib2_reused_bitmap_254_and_filter_by_keys_pushdown(tmp_path: Path) -> None:
    gribx = _require_bitmap_meta_extension()
    eccodes = pytest.importorskip("eccodes")

    blob = _build_multi_submessage_grib2_with_reused_bitmap(n_missing_bmp=3)
    path = tmp_path / "multi_reused_254.grib2"
    path.write_bytes(blob)

    # Cross-check ecCodes count for every submessage in the packed file
    ec_pairs: list[tuple[int, int]] = []
    eccodes.codes_grib_multi_support_on()
    try:
        with open(path, "rb") as f:
            while True:
                gid = eccodes.codes_grib_new_from_file(f)
                if gid is None:
                    break
                try:
                    ec_pairs.append(
                        (
                            int(eccodes.codes_get(gid, "bitmapPresent")),
                            int(eccodes.codes_get(gid, "numberOfMissing")),
                        )
                    )
                finally:
                    eccodes.codes_release(gid)
    finally:
        eccodes.codes_grib_multi_support_off()
    assert ec_pairs == [(1, 3), (1, 3), (0, 0)]

    idx = gribx.GribIndex.open(str(path))
    assert len(idx) == 3
    for i, (exp_bmp, exp_miss) in enumerate(ec_pairs):
        m = idx.meta_one(i)
        assert m["bitmapPresent"] == exp_bmp
        assert m["numberOfMissing"] == exp_miss

    # filter_by_keys={"bitmapPresent": 1} via open_dataset + GribIndex.open (Tier-2 pushdown)
    ds_bmp = gribx.open_dataset(
        str(path),
        filter_by_keys={"bitmapPresent": 1},
        read_keys=["bitmapPresent", "numberOfMissing"],
    )
    try:
        assert set(ds_bmp.data_vars) == {"t", "u"}
        for vname in ("t", "u"):
            assert ds_bmp[vname].attrs["GRIB_bitmapPresent"] == 1
            assert ds_bmp[vname].attrs["GRIB_numberOfMissing"] == 3
    finally:
        ds_bmp.close()

    ds_nobmp = gribx.open_dataset(
        str(path),
        filter_by_keys={"bitmapPresent": 0},
        read_keys=["bitmapPresent", "numberOfMissing"],
    )
    try:
        assert set(ds_nobmp.data_vars) == {"z"}
        assert ds_nobmp["z"].attrs["GRIB_bitmapPresent"] == 0
        assert ds_nobmp["z"].attrs["GRIB_numberOfMissing"] == 0
    finally:
        ds_nobmp.close()

    # Check direct GribIndex pushdown when supported
    idx_filt = gribx.GribIndex.open(str(path), filter_by_keys={"bitmapPresent": 1})
    assert len(idx_filt) == 2
    assert [idx_filt.meta_one(i)["shortName"] for i in range(2)] == ["t", "u"]


def test_mercator_metadata_and_xarray_attrs_parity(tmp_path: Path) -> None:
    gribx = _require_bitmap_meta_extension()
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "shortName", "t")
        eccodes.codes_set(gid, "gridDefinitionTemplateNumber", 10)
        eccodes.codes_set(gid, "Ni", 4)
        eccodes.codes_set(gid, "Nj", 3)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 20.0)
        eccodes.codes_set(gid, "LaDInDegrees", 20.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 11.0)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 21.5)
        eccodes.codes_set(gid, "orientationOfTheGridInDegrees", 15.0)
        eccodes.codes_set(gid, "DiInMetres", 50000.0)
        eccodes.codes_set(gid, "DjInMetres", 60000.0)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", 16)
        eccodes.codes_set_values(gid, np.linspace(270.0, 290.0, 12, dtype=np.float64))
        raw = bytes(eccodes.codes_get_message(gid))
        ec_di = float(eccodes.codes_get(gid, "DiInMetres"))
        ec_dj = float(eccodes.codes_get(gid, "DjInMetres"))
        ec_dx = float(eccodes.codes_get(gid, "DxInMetres"))
        ec_dy = float(eccodes.codes_get(gid, "DyInMetres"))
        ec_orient = float(eccodes.codes_get(gid, "orientationOfTheGridInDegrees"))
    finally:
        eccodes.codes_release(gid)

    path = tmp_path / "mercator.grib2"
    path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(path))
    m = idx.meta_one(0)
    assert m["gridType"] == "mercator"
    assert m["DiInMetres"] == pytest.approx(ec_di)
    assert m["DjInMetres"] == pytest.approx(ec_dj)
    assert m["DxInMetres"] == pytest.approx(ec_dx)
    assert m["DyInMetres"] == pytest.approx(ec_dy)
    assert m["orientationOfTheGridInDegrees"] == pytest.approx(ec_orient)

    ds = gribx.open_dataset(str(path))
    try:
        da = ds["t"]
        assert da.attrs["GRIB_gridType"] == "mercator"
        assert da.attrs["GRIB_DiInMetres"] == pytest.approx(ec_di)
        assert da.attrs["GRIB_DjInMetres"] == pytest.approx(ec_dj)
        assert da.attrs["GRIB_orientationOfTheGridInDegrees"] == pytest.approx(ec_orient)
    finally:
        ds.close()


@pytest.mark.parametrize("proj_flag", [0, 128])
def test_polar_stereographic_metadata_and_xarray_attrs_parity(
    tmp_path: Path, proj_flag: int
) -> None:
    gribx = _require_bitmap_meta_extension()
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "shortName", "t")
        eccodes.codes_set(gid, "gridDefinitionTemplateNumber", 20)
        eccodes.codes_set(gid, "Nx", 4)
        eccodes.codes_set(gid, "Ny", 3)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 60.0 if proj_flag == 0 else -60.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 250.0)
        eccodes.codes_set(gid, "LaDInDegrees", 60.0 if proj_flag == 0 else -60.0)
        eccodes.codes_set(gid, "orientationOfTheGridInDegrees", 260.0)
        eccodes.codes_set(gid, "DxInMetres", 50000.0)
        eccodes.codes_set(gid, "DyInMetres", 55000.0)
        eccodes.codes_set(gid, "projectionCentreFlag", proj_flag)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", 16)
        eccodes.codes_set_values(gid, np.linspace(240.0, 270.0, 12, dtype=np.float64))
        raw = bytes(eccodes.codes_get_message(gid))
        ec_dx = float(eccodes.codes_get(gid, "DxInMetres"))
        ec_dy = float(eccodes.codes_get(gid, "DyInMetres"))
        ec_orient = float(eccodes.codes_get(gid, "orientationOfTheGridInDegrees"))
        ec_flag = int(eccodes.codes_get(gid, "projectionCentreFlag"))
    finally:
        eccodes.codes_release(gid)

    path = tmp_path / f"polar_stereo_{proj_flag}.grib2"
    path.write_bytes(raw)

    idx = gribx.GribIndex.open(str(path))
    m = idx.meta_one(0)
    assert m["gridType"] == "polar_stereographic"
    assert m["DxInMetres"] == pytest.approx(ec_dx)
    assert m["DyInMetres"] == pytest.approx(ec_dy)
    assert m["orientationOfTheGridInDegrees"] == pytest.approx(ec_orient)
    assert m["LoVInDegrees"] == pytest.approx(ec_orient)
    assert m["projectionCentreFlag"] == ec_flag
    assert isinstance(m["projectionCentreFlag"], int)

    ds = gribx.open_dataset(str(path))
    try:
        da = ds["t"]
        assert da.attrs["GRIB_gridType"] == "polar_stereographic"
        assert da.attrs["GRIB_DxInMetres"] == pytest.approx(ec_dx)
        assert da.attrs["GRIB_DyInMetres"] == pytest.approx(ec_dy)
        assert da.attrs["GRIB_orientationOfTheGridInDegrees"] == pytest.approx(ec_orient)
        assert da.attrs["GRIB_projectionCentreFlag"] == ec_flag
    finally:
        ds.close()
