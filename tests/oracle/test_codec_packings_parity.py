"""Parity tests for codec packings (Templates 5.40/5.41/5.42), 6 map projections, and opt-in eccodes fallback."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _sample_dir(kind: str) -> pathlib.Path | None:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    if kind == "eccodes":
        env = os.environ.get("GRIBX_ECCODES_SAMPLES")
        p = pathlib.Path(env) if env else repo_root.parent / "eccodes" / "samples"
    else:
        env = os.environ.get("GRIBX_CFGRIB_SAMPLES")
        p = pathlib.Path(env) if env else repo_root.parent / "cfgrib" / "tests" / "sample-data"
    return p if p.is_dir() else None


def _repack_grib2(
    sample_name: str,
    packing_type: str,
    *,
    bpv: int | None = None,
    with_bitmap: bool = False,
    constant: bool = False,
    extra_keys: dict[str, int | float] | None = None,
    grid_dims: tuple[int, int] | None = None,
) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples(sample_name)
    try:
        if grid_dims is not None:
            nx, ny = grid_dims
            eccodes.codes_set(gid, "Ni", nx)
            eccodes.codes_set(gid, "Nj", ny)
            eccodes.codes_set(gid, "numberOfDataPoints", nx * ny)
            n = nx * ny
        else:
            n = eccodes.codes_get_values(gid).size
        if constant:
            ref_val = float(eccodes.codes_get(gid, "referenceValue"))
            new_vals = np.full(n, ref_val, dtype=np.float64)
        else:
            idx = np.arange(n, dtype=np.float64)
            new_vals = 280.0 + 18.0 * np.sin(idx * 0.031) + 4.5 * np.cos(idx * 0.13)

        if with_bitmap:
            eccodes.codes_set(gid, "missingValue", 9999.0)
            new_vals[7:21] = 9999.0
            new_vals[-19:-4] = 9999.0
            eccodes.codes_set(gid, "bitmapPresent", 1)

        eccodes.codes_set(gid, "packingType", packing_type)
        if bpv is not None:
            eccodes.codes_set(gid, "bitsPerValue", bpv)
        if extra_keys:
            for k, v in extra_keys.items():
                eccodes.codes_set(gid, k, v)
        eccodes.codes_set_values(gid, new_vals)
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _eccodes_decode(raw: bytes, missing_value: float = 9999.0) -> np.ndarray:
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        eccodes.codes_set(gid, "missingValue", missing_value)
        return eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)


def test_jpeg2000_5_40_matrix_and_precision_guard():
    pytest.importorskip("eccodes")
    import gribx

    # 8, 12, 16, 24, 25-bit + constant + bitmap
    cases = [
        {"bpv": 8, "constant": False, "with_bitmap": False},
        {"bpv": 12, "constant": False, "with_bitmap": False},
        {"bpv": 16, "constant": False, "with_bitmap": False},
        {"bpv": 24, "constant": False, "with_bitmap": False},
        {"bpv": 25, "constant": False, "with_bitmap": False},
        {"bpv": 16, "constant": False, "with_bitmap": True},
        {"bpv": 0, "constant": True, "with_bitmap": False},
        {"bpv": 0, "constant": True, "with_bitmap": True},
    ]
    for kw in cases:
        raw = _repack_grib2("regular_ll_sfc_grib2", "grid_jpeg", **kw)
        ec_vals = _eccodes_decode(raw, 9999.0)
        idx = gribx.GribIndex.from_bytes(raw)
        gx_vals = idx.decode_one(0, dtype="float64", missing_value=9999.0)
        max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
        assert max_abs <= 1e-12, f"grid_jpeg {kw} max_abs={max_abs}"

    # Precision guard: >32-bit JPEG2000 must raise PrecisionLimitError, never truncate
    raw_25 = _repack_grib2("regular_ll_sfc_grib2", "grid_jpeg", bpv=25)
    sec5_pos = raw_25.find(b"\x00\x00\x00\x17\x05")
    assert sec5_pos != -1
    raw_33 = bytearray(raw_25)
    raw_33[sec5_pos + 19] = 33
    idx_33 = gribx.GribIndex.from_bytes(bytes(raw_33))
    meta_33 = idx_33.metadata()[0]
    assert meta_33["bitsPerValue"] == 33
    with pytest.raises(gribx.PrecisionLimitError) as exc_info:
        idx_33.decode_one(0, dtype="float64")
    assert exc_info.value.bits_per_value == 33
    assert exc_info.value.max_supported == 32
    assert exc_info.value.msg_offset == meta_33["msgOffset"]
    assert exc_info.value.msg_len == meta_33["msgLen"]
    assert exc_info.value.sub_index == meta_33["subIndex"]

    # Opt-in eccodes fallback parity on 25-bit JPEG2000
    from gribx.fallback import decode_with_eccodes_fallback

    idx_25 = gribx.GribIndex.from_bytes(raw_25)
    meta_25 = idx_25.metadata()[0]
    fb_vals = decode_with_eccodes_fallback(
        idx_25.raw_message_bytes(0),
        meta_25["subIndex"],
        dtype="float64",
        missing_value=float("nan"),
    )
    ec_25 = _eccodes_decode(raw_25)
    np.testing.assert_allclose(fb_vals, ec_25, rtol=0.0, atol=0.0)


def test_png_5_41_matrix_parity():
    pytest.importorskip("eccodes")
    import gribx

    cases = [
        {"bpv": 4, "constant": False, "with_bitmap": False},
        {"bpv": 8, "constant": False, "with_bitmap": False},
        {"bpv": 16, "constant": False, "with_bitmap": False},
        {"bpv": 24, "constant": False, "with_bitmap": False},
        {"bpv": 32, "constant": False, "with_bitmap": False},
        {"bpv": 16, "constant": False, "with_bitmap": True},
        {"bpv": 0, "constant": True, "with_bitmap": False},
        {"bpv": 0, "constant": True, "with_bitmap": True},
    ]
    for kw in cases:
        raw = _repack_grib2("regular_ll_sfc_grib2", "grid_png", grid_dims=(64, 64), **kw)
        ec_vals = _eccodes_decode(raw, 9999.0)
        idx = gribx.GribIndex.from_bytes(raw)
        gx_vals = idx.decode_one(0, dtype="float64", missing_value=9999.0)
        max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
        assert max_abs <= 1e-12, f"grid_png {kw} max_abs={max_abs}"


def test_ccsds_5_42_matrix_parity():
    pytest.importorskip("eccodes")
    import gribx

    cases = [
        {"bpv": 8, "extra_keys": {"ccsdsBlockSize": 16, "ccsdsRsi": 64}},
        {"bpv": 12, "extra_keys": {"ccsdsBlockSize": 32, "ccsdsRsi": 128}},
        {"bpv": 16, "extra_keys": {"ccsdsBlockSize": 32, "ccsdsRsi": 128}},
        {"bpv": 24, "extra_keys": {"ccsdsBlockSize": 64, "ccsdsRsi": 256}},
        {"bpv": 16, "with_bitmap": True, "extra_keys": {"ccsdsBlockSize": 32, "ccsdsRsi": 128}},
        {"bpv": 12, "extra_keys": {"ccsdsFlags": 0x0E, "ccsdsBlockSize": 32, "ccsdsRsi": 128}},
        {"bpv": 12, "extra_keys": {"ccsdsFlags": 0x2E, "ccsdsBlockSize": 16, "ccsdsRsi": 64}},
        {"bpv": 0, "constant": True, "with_bitmap": False},
        {"bpv": 0, "constant": True, "with_bitmap": True},
    ]
    for kw in cases:
        raw = _repack_grib2("regular_ll_sfc_grib2", "grid_ccsds", **kw)
        ec_vals = _eccodes_decode(raw, 9999.0)
        idx = gribx.GribIndex.from_bytes(raw)
        gx_vals = idx.decode_one(0, dtype="float64", missing_value=9999.0)
        max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
        assert max_abs <= 1e-12, f"grid_ccsds {kw} max_abs={max_abs}"


def test_six_map_projections_parity():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # 1. rotated_ll (GRIB1 + GRIB2 with non-zero south pole & angle of rotation)
    for sample in ("rotated_ll_sfc_grib1", "rotated_ll_sfc_grib2"):
        gid = eccodes.codes_grib_new_from_samples(sample)
        try:
            eccodes.codes_set(gid, "latitudeOfSouthernPoleInDegrees", -35.0)
            eccodes.codes_set(gid, "longitudeOfSouthernPoleInDegrees", 15.0)
            eccodes.codes_set(gid, "angleOfRotationInDegrees", 12.5)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            nx = int(eccodes.codes_get(gid, "Nx"))
            ny = int(eccodes.codes_get(gid, "Ny"))
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (ny, nx)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    # 2. rotated_gg (GRIB1 + GRIB2)
    for sample in ("rotated_gg_sfc_grib1", "rotated_gg_sfc_grib2"):
        gid = eccodes.codes_grib_new_from_samples(sample)
        try:
            raw = bytes(eccodes.codes_get_message(gid))
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            nx = int(eccodes.codes_get(gid, "Nx"))
            ny = int(eccodes.codes_get(gid, "Ny"))
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (ny, nx)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    # 3. reduced_rotated_gg (GRIB1 + GRIB2 with non-zero south pole & angle of rotation)
    for sample in ("reduced_rotated_gg_sfc_grib1", "reduced_rotated_gg_sfc_grib2"):
        gid = eccodes.codes_grib_new_from_samples(sample)
        try:
            eccodes.codes_set(gid, "latitudeOfSouthernPoleInDegrees", -30.0)
            eccodes.codes_set(gid, "longitudeOfSouthernPoleInDegrees", 25.0)
            eccodes.codes_set(gid, "angleOfRotationInDegrees", 7.25)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "reduced_1d"
        np.testing.assert_allclose(coords["latitudes"], ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"], ec_lons, rtol=0.0, atol=1e-5)

    # 4. polar_stereographic (GRIB1 + GRIB2 Northern & Southern hemisphere)
    for sample, lad in (
        ("polar_stereographic_sfc_grib1", 60.0),
        ("polar_stereographic_sfc_grib2", 60.0),
        ("polar_stereographic_sfc_grib2", -60.0),
    ):
        gid = eccodes.codes_grib_new_from_samples(sample)
        try:
            eccodes.codes_set(gid, "DxInMetres", 25000)
            eccodes.codes_set(gid, "DyInMetres", 25000)
            if sample.endswith("grib2"):
                eccodes.codes_set(gid, "LaDInDegrees", lad)
                eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 55.0 if lad > 0 else -55.0)
                eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 350.0)
                eccodes.codes_set(gid, "orientationOfTheGridInDegrees", -45.0)
            raw = bytes(eccodes.codes_get_message(gid))
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            nx = int(eccodes.codes_get(gid, "Nx"))
            ny = int(eccodes.codes_get(gid, "Ny"))
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (ny, nx)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    # 5. lambert (GRIB1 lambert_grid.grib + GRIB2 sphere & oblate)
    cfgrib_dir = _sample_dir("cfgrib")
    if cfgrib_dir is not None and (cfgrib_dir / "lambert_grid.grib").is_file():
        fpath = cfgrib_dir / "lambert_grid.grib"
        with open(fpath, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
        try:
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            nx = int(eccodes.codes_get(gid, "Nx"))
            ny = int(eccodes.codes_get(gid, "Ny"))
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.open(str(fpath)).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (ny, nx)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    for shape_of_earth, latin2 in ((6, 38.5), (5, 45.0)):
        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "gridType", "lambert")
            eccodes.codes_set(gid, "shapeOfTheEarth", shape_of_earth)
            eccodes.codes_set(gid, "Nx", 12)
            eccodes.codes_set(gid, "Ny", 10)
            eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 30.0)
            eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 260.0)
            eccodes.codes_set(gid, "LaDInDegrees", 38.5)
            eccodes.codes_set(gid, "LoVInDegrees", 262.5)
            eccodes.codes_set(gid, "Latin1InDegrees", 38.5)
            eccodes.codes_set(gid, "Latin2InDegrees", latin2)
            eccodes.codes_set(gid, "DxInMetres", 12000.0)
            eccodes.codes_set(gid, "DyInMetres", 12000.0)
            eccodes.codes_set_values(gid, np.zeros(120, dtype=np.float64))
            raw = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)
        gid2 = eccodes.codes_new_from_message(raw)
        try:
            ec_lats = eccodes.codes_get_array(gid2, "latitudes")
            ec_lons = eccodes.codes_get_array(gid2, "longitudes")
        finally:
            eccodes.codes_release(gid2)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (10, 12)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    # 6. mercator (cfgrib ds.waveh.5.grib + GRIB2 oblate)
    if cfgrib_dir is not None and (cfgrib_dir / "ds.waveh.5.grib").is_file():
        fpath = cfgrib_dir / "ds.waveh.5.grib"
        with open(fpath, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
        try:
            ec_lats = eccodes.codes_get_array(gid, "latitudes")
            ec_lons = eccodes.codes_get_array(gid, "longitudes")
            nx = int(eccodes.codes_get(gid, "Nx"))
            ny = int(eccodes.codes_get(gid, "Ny"))
        finally:
            eccodes.codes_release(gid)
        coords = gribx.GribIndex.open(str(fpath)).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (ny, nx)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)

    for sample, shape_earth in (("GRIB1", None), ("GRIB2", 5)):
        gid = eccodes.codes_grib_new_from_samples(sample)
        try:
            eccodes.codes_set(gid, "gridType", "mercator")
            if shape_earth is not None:
                eccodes.codes_set(gid, "shapeOfTheEarth", shape_earth)
            eccodes.codes_set(gid, "Ni", 8)
            eccodes.codes_set(gid, "Nj", 6)
            eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", -20.0)
            eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 100.0)
            eccodes.codes_set(gid, "LaDInDegrees", 20.0)
            eccodes.codes_set(gid, "DiInMetres", 50000.0)
            eccodes.codes_set(gid, "DjInMetres", 50000.0)
            eccodes.codes_set_values(gid, np.zeros(48, dtype=np.float64))
            raw = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)
        gid2 = eccodes.codes_new_from_message(raw)
        try:
            ec_lats = eccodes.codes_get_array(gid2, "latitudes")
            ec_lons = eccodes.codes_get_array(gid2, "longitudes")
        finally:
            eccodes.codes_release(gid2)
        coords = gribx.GribIndex.from_bytes(raw).grid_coordinates(0)
        assert coords["kind"] == "regular_2d"
        assert coords["latitudes"].shape == (6, 8)
        np.testing.assert_allclose(coords["latitudes"].ravel(), ec_lats, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(coords["longitudes"].ravel(), ec_lons, rtol=0.0, atol=1e-5)


def test_eccodes_fallback_bifourier_multifield_and_lazy_import():
    eccodes = pytest.importorskip("eccodes")
    import gribx
    from gribx.fallback import decode_with_eccodes_fallback

    # 1. Bifourier complex sample native decode & eccodes fallback parity
    ec_dir = _sample_dir("eccodes")
    if ec_dir is not None and (ec_dir / "lambert_bf_grib2.tmpl").is_file():
        fpath = ec_dir / "lambert_bf_grib2.tmpl"
        idx = gribx.GribIndex.open(str(fpath))
        meta = idx.metadata()[0]
        native_vals = idx.decode_one(0, dtype="float64")
        fb_vals = decode_with_eccodes_fallback(
            idx.raw_message_bytes(0), meta["subIndex"], dtype="float64"
        )
        with open(fpath, "rb") as f:
            gid = eccodes.codes_grib_new_from_file(f)
        try:
            ec_vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)
        np.testing.assert_allclose(native_vals, ec_vals, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(fb_vals, ec_vals, rtol=0.0, atol=1e-12)

    # 2. Multi-field GRIB2 sub_index support in fallback
    gid1 = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    gid2 = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    multi = eccodes.codes_grib_multi_new()
    try:
        v1 = np.full(eccodes.codes_get(gid1, "numberOfPoints"), 275.5, dtype=np.float64)
        v2 = np.arange(eccodes.codes_get(gid2, "numberOfPoints"), dtype=np.float64) * 0.25 + 280.0
        eccodes.codes_set_values(gid1, v1)
        eccodes.codes_set_values(gid2, v2)
        eccodes.codes_grib_multi_append(gid1, 4, multi)
        eccodes.codes_grib_multi_append(gid2, 4, multi)
        import tempfile

        with tempfile.TemporaryFile() as tmp:
            eccodes.codes_grib_multi_write(multi, tmp)
            tmp.seek(0)
            raw_multi = tmp.read()
    finally:
        eccodes.codes_grib_multi_release(multi)
        eccodes.codes_release(gid1)
        eccodes.codes_release(gid2)

    idx_m = gribx.GribIndex.from_bytes(raw_multi)
    assert len(idx_m) == 2
    assert idx_m.metadata()[1]["subIndex"] == 1
    fb1 = decode_with_eccodes_fallback(idx_m.raw_message_bytes(1), sub_index=1, dtype="float64")
    np.testing.assert_allclose(fb1, idx_m.decode_one(1, dtype="float64"), rtol=0.0, atol=1e-12)

    # 3. Lazy import check in isolated subprocess without eccodes
    code = (
        "import sys; sys.modules['eccodes'] = None; "
        "import gribx.fallback as fb; "
        "fb.decode_with_eccodes_fallback(b'GRIB')"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode != 0
    assert "pip install gribx[eccodes]" in proc.stderr


def test_corrupted_message_recovery():
    import gribx

    cfgrib_dir = _sample_dir("cfgrib")
    if cfgrib_dir is None or not (cfgrib_dir / "era5-levels-corrupted.grib").is_file():
        pytest.skip("era5-levels-corrupted.grib not found")

    fpath = cfgrib_dir / "era5-levels-corrupted.grib"
    idx_strict = gribx.GribIndex.open(str(fpath), skip_corrupted=False)
    assert len(idx_strict) == 0
    assert idx_strict.skipped_offsets == []

    idx_skip = gribx.GribIndex.open(str(fpath), skip_corrupted=True)
    assert len(idx_skip) > 0
    assert idx_skip.skipped_offsets == [0]
