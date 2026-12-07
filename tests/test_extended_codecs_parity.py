"""Oracle parity tests for Bi-Fourier (5.53) and extended codecs (5.1, 5.40000/5.40010, 5.50000/5.50001/5.50002, 33..64-bit)."""

from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True


def _eccodes_sample_dir() -> pathlib.Path | None:
    env = os.environ.get("GRIBX_ECCODES_SAMPLES")
    if env:
        p = pathlib.Path(env)
        return p if p.is_dir() else None
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    p = repo_root.parent / "eccodes" / "samples"
    return p if p.is_dir() else None


def _eccodes_decode(raw: bytes, missing_value: float = np.nan) -> np.ndarray:
    import eccodes

    gid = eccodes.codes_new_from_message(raw)
    try:
        mv = 9999.0 if np.isnan(missing_value) else float(missing_value)
        eccodes.codes_set(gid, "missingValue", mv)
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        if np.isnan(missing_value):
            bmp = eccodes.codes_get(gid, "bitmapPresent")
            if bmp:
                vals = np.where(vals == mv, np.nan, vals)
        return vals
    finally:
        eccodes.codes_release(gid)


def _bifourier_coeff_count(trunc_type: int, ni: int, nj: int) -> int:
    if trunc_type == 77:
        return 4 * (ni + 1) * (nj + 1)
    if trunc_type == 99:
        if nj == 0:
            return 0
        return sum(4 * (ni - (j * ni) // nj + 1) for j in range(nj + 1))
    # 88 = Elliptic
    total = 4 * (ni + 1)
    if nj > 0:
        for j in range(1, nj):
            zi = (ni / nj) * np.sqrt(max(0.0, float(nj * nj - j * j)))
            total += 4 * (int(zi + 1e-10) + 1)
        total += 4  # j == nj -> itrunc = 0
    return total


def _has_64bit_packing_ext() -> bool:
    import gribx

    try:
        gribx.encode_grib2_message(
            np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64),
            {
                "ni": 2,
                "nj": 2,
                "latFirst": 1.0,
                "latLast": 0.0,
                "lonFirst": 0.0,
                "lonLast": 1.0,
            },
            packing="simple",
            bits_per_value=64,
        )
        return True
    except (ValueError, TypeError):
        return False


def _gribx_decode(raw: bytes) -> tuple[dict, np.ndarray]:
    import gribx

    idx = gribx.GribIndex.from_bytes(raw)
    meta = idx.metadata()[0]
    try:
        arr = np.asarray(idx.decode_one(0, dtype="float64"), dtype=np.float64)
    except gribx.UnsupportedPackingError:
        if not _has_64bit_packing_ext():
            pytest.skip("requires _gribx_rs build with extended codec support")
        raise
    return meta, arr


def test_bifourier_5_53_sample_and_synthetic_parity():
    eccodes = pytest.importorskip("eccodes")
    sample_dir = _eccodes_sample_dir()
    if sample_dir is not None and (sample_dir / "lambert_bf_grib2.tmpl").is_file():
        raw = (sample_dir / "lambert_bf_grib2.tmpl").read_bytes()
        ec_vals = _eccodes_decode(raw)
        meta, gx_vals = _gribx_decode(raw)
        assert meta["packingType"] == "bifourier_complex"
        assert np.max(np.abs(gx_vals - ec_vals)) == 0.0

    # Synthesize 5.53 with non-empty packed tail across truncations & precisions
    for grid_type in ("lambert_bf", "mercator_bf", "polar_stereographic_bf"):
        for bif_trunc, sub_trunc, sub_n, sub_m, prec in [
            (88, 99, 3, 3, 2),
            (77, 77, 2, 2, 1),
            (88, 88, 4, 4, 2),
        ]:
            gid = eccodes.codes_grib_new_from_samples("lambert_bf_grib2")
            try:
                eccodes.codes_set(gid, "gridType", grid_type)
                eccodes.codes_set(gid, "biFourierResolutionParameterN", 6)
                eccodes.codes_set(gid, "biFourierResolutionParameterM", 8)
                eccodes.codes_set(gid, "biFourierTruncationType", bif_trunc)
                eccodes.codes_set(gid, "LxInMetres", 2000)
                eccodes.codes_set(gid, "LyInMetres", 2000)
                eccodes.codes_set(gid, "LuxInMetres", 1800)
                eccodes.codes_set(gid, "LuyInMetres", 1800)
                eccodes.codes_set(gid, "LcxInMetres", 100)
                eccodes.codes_set(gid, "LcyInMetres", 100)
                eccodes.codes_set(gid, "packingType", "bifourier_complex")
                eccodes.codes_set(gid, "biFourierSubTruncationType", sub_trunc)
                eccodes.codes_set(gid, "biFourierResolutionSubSetParameterN", sub_n)
                eccodes.codes_set(gid, "biFourierResolutionSubSetParameterM", sub_m)
                eccodes.codes_set(gid, "biFourierPackingModeForAxes", 1)
                eccodes.codes_set(gid, "unpackedSubsetPrecision", prec)
                eccodes.codes_set(gid, "bitsPerValue", 16)

                n_vals = _bifourier_coeff_count(bif_trunc, 6, 8)
                k = np.arange(n_vals, dtype=np.float64)
                vals = np.sin(k * 0.17) / (1.0 + (k // 4) * 0.5)
                vals[0] = 275.25
                eccodes.codes_set_values(gid, vals)
                raw = bytes(eccodes.codes_get_message(gid))
            finally:
                eccodes.codes_release(gid)

            ec_vals = _eccodes_decode(raw)
            meta, gx_vals = _gribx_decode(raw)
            assert meta["packingType"] == "bifourier_complex"
            assert np.max(np.abs(gx_vals - ec_vals)) == 0.0


def test_template_5_1_grid_simple_matrix_parity():
    eccodes = pytest.importorskip("eccodes")

    for mat_bmp in (0, 1):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "Ni", 3)
            eccodes.codes_set(gid, "Nj", 2)
            eccodes.codes_set(gid, "numberOfDataPoints", 6)
            if mat_bmp:
                eccodes.codes_set(gid, "bitmapPresent", 1)
                eccodes.codes_set(gid, "missingValue", 9999.0)
                vals = np.array([1.25, 9999.0, 3.5, 4.75, 9999.0, 6.0], dtype=np.float64)
                eccodes.codes_set_values(gid, vals)
            eccodes.codes_set(gid, "packingType", "grid_simple_matrix")
            eccodes.codes_set(gid, "NR", 1)
            eccodes.codes_set(gid, "NC", 1)
            eccodes.codes_set(gid, "matrixBitmapsPresent", mat_bmp)
            raw_tpl = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        gid2 = eccodes.codes_new_from_message(raw_tpl)
        try:
            eccodes.codes_set(gid2, "bitsPerValue", 16)
            if mat_bmp:
                eccodes.codes_set(gid2, "missingValue", 9999.0)
                vals = np.array([1.25, 9999.0, 3.5, 4.75, 9999.0, 6.0], dtype=np.float64)
            else:
                vals = np.arange(6, dtype=np.float64) * 1.25 + 250.0
            eccodes.codes_set_values(gid2, vals)
            raw = bytes(eccodes.codes_get_message(gid2))
        finally:
            eccodes.codes_release(gid2)

        ec_vals = _eccodes_decode(raw)
        meta, gx_vals = _gribx_decode(raw)
        assert meta["packingType"] == "grid_simple_matrix"
        np.testing.assert_array_equal(np.isnan(gx_vals), np.isnan(ec_vals))
        valid = ~np.isnan(ec_vals)
        assert np.max(np.abs(gx_vals[valid] - ec_vals[valid])) == 0.0


def test_templates_5_40000_and_5_40010_parity():
    eccodes = pytest.importorskip("eccodes")

    # 5.40000 (experimental JPEG2000)
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "Ni", 8)
        eccodes.codes_set(gid, "Nj", 6)
        eccodes.codes_set(gid, "dataRepresentationTemplateNumber", 40000)
        eccodes.codes_set(gid, "bitsPerValue", 16)
        vals = 260.0 + np.arange(48, dtype=np.float64) * 0.5
        eccodes.codes_set_values(gid, vals)
        raw_j2k = bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)

    ec_j2k = _eccodes_decode(raw_j2k)
    meta_j2k, gx_j2k = _gribx_decode(raw_j2k)
    assert meta_j2k["packingType"] == "grid_jpeg"
    assert np.max(np.abs(gx_j2k - ec_j2k)) == 0.0

    # 5.40010 (experimental PNG: synthesize 5.41 via ecCodes and patch DRT 41 -> 40010)
    gid_png = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid_png, "Ni", 8)
        eccodes.codes_set(gid_png, "Nj", 6)
        eccodes.codes_set(gid_png, "packingType", "grid_png")
        eccodes.codes_set(gid_png, "bitsPerValue", 16)
        vals = 260.0 + np.arange(48, dtype=np.float64) * 0.5
        eccodes.codes_set_values(gid_png, vals)
        raw_png41 = bytes(eccodes.codes_get_message(gid_png))
        s5_off = int(eccodes.codes_get(gid_png, "offsetSection5"))
    finally:
        eccodes.codes_release(gid_png)

    ec_png = _eccodes_decode(raw_png41)
    raw_png40010 = bytearray(raw_png41)
    assert int.from_bytes(raw_png40010[s5_off + 9 : s5_off + 11], "big") == 41
    raw_png40010[s5_off + 9 : s5_off + 11] = (40010).to_bytes(2, "big")
    meta_png, gx_png = _gribx_decode(bytes(raw_png40010))
    assert meta_png["packingType"] == "grid_png"
    assert np.max(np.abs(gx_png - ec_png)) == 0.0


def test_templates_5_50000_5_50001_and_5_50002_parity():
    eccodes = pytest.importorskip("eccodes")

    # 5.50000 (spectral_ieee) - load ecCodes's native IFS spectral_ieee sample
    # (`codes_set(gid, 'packingType', 'spectral_ieee')` on sh_ml_grib2 does not repack read-only sec7).
    orig_samples = eccodes.codes_samples_path()
    candidate_paths: list[str] = []
    for seg in orig_samples.split(":"):
        p = pathlib.Path(seg)
        if p.name == "samples":
            candidate_paths.append(str(p.parent / "ifs_samples" / "grib1_mlgrib2_ieee64"))
    candidate_paths.append("/MEMFS/ifs_samples/grib1_mlgrib2_ieee64")
    ifs_search_path = ":".join(dict.fromkeys(candidate_paths))
    eccodes.codes_set_samples_path(ifs_search_path)
    try:
        try:
            gid_sh = eccodes.codes_grib_new_from_samples("sh_ml")
        except eccodes.CodesInternalError as exc:
            pytest.skip(f"ecCodes IFS spectral_ieee sample 'sh_ml' unavailable: {exc}")
        try:
            raw_sh = bytes(eccodes.codes_get_message(gid_sh))
        finally:
            eccodes.codes_release(gid_sh)
    finally:
        eccodes.codes_set_samples_path(orig_samples)

    ec_sh = _eccodes_decode(raw_sh)
    meta_sh, gx_sh = _gribx_decode(raw_sh)
    assert meta_sh["packingType"] == "spectral_ieee"
    assert np.max(np.abs(gx_sh - ec_sh)) == 0.0

    # 5.50001 and 5.50002 (grid_second_order, with/without boustrophedonic & bitmap)
    for drt, boust, with_bmp in [
        (50001, None, False),
        (50001, None, True),
        (50002, 0, False),
        (50002, 1, False),
        (50002, 1, True),
    ]:
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "Ni", 8)
            eccodes.codes_set(gid, "Nj", 6)
            eccodes.codes_set(gid, "bitsPerValue", 16)
            vals = 250.0 + 15.0 * np.sin(np.arange(48, dtype=np.float64) * 0.21)
            if with_bmp:
                eccodes.codes_set(gid, "missingValue", 9999.0)
                vals[5] = 9999.0
                vals[23] = 9999.0
                eccodes.codes_set(gid, "bitmapPresent", 1)
            eccodes.codes_set_values(gid, vals)
            eccodes.codes_set(gid, "dataRepresentationTemplateNumber", drt)
            if boust is not None:
                eccodes.codes_set(gid, "boustrophedonicOrdering", boust)
            eccodes.codes_set_values(gid, vals)
            raw = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        ec_vals = _eccodes_decode(raw)
        meta, gx_vals = _gribx_decode(raw)
        assert meta["packingType"] == "grid_second_order"
        np.testing.assert_array_equal(np.isnan(gx_vals), np.isnan(ec_vals))
        valid = ~np.isnan(ec_vals)
        assert np.max(np.abs(gx_vals[valid] - ec_vals[valid])) == 0.0


def test_33_to_64_bit_precision_parity():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    # ecCodes grid_simple supports encoding up to 53-bit
    for bpv in (33, 40, 48, 53):
        gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(gid, "Ni", 6)
            eccodes.codes_set(gid, "Nj", 4)
            eccodes.codes_set(gid, "packingType", "grid_simple")
            eccodes.codes_set(gid, "bitsPerValue", bpv)
            vals = 100.0 + np.arange(24, dtype=np.float64) * 1.234567890123
            eccodes.codes_set_values(gid, vals)
            raw = bytes(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        ec_vals = _eccodes_decode(raw)
        meta, gx_vals = _gribx_decode(raw)
        assert meta["bitsPerValue"] == bpv
        assert np.max(np.abs(gx_vals - ec_vals)) == 0.0

    # Round-trip 33..64-bit via gribx.encode_grib2_message if rebuilt extension supports it
    try:
        vals64 = 100.0 + np.arange(24, dtype=np.float64) * 1.234567890123
        raw64 = gribx.encode_grib2_message(
            vals64,
            {"ni": 6, "nj": 4, "latFirst": 30.0, "latLast": 0.0, "lonFirst": 0.0, "lonLast": 50.0},
            packing="simple",
            bits_per_value=64,
        )
        _, dec64 = _gribx_decode(raw64)
        assert np.max(np.abs(dec64 - vals64)) < 1e-9
    except (ValueError, TypeError):
        pytest.skip("gribx-py extension not yet rebuilt with 64-bit simple encoder support")
