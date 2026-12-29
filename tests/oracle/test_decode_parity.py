"""Differential data, metadata, and coordinate parity tests comparing gribx against ecCodes 2.50.0 & cfgrib."""

from __future__ import annotations

import os
import pathlib
import resource
import sys
import time

import numpy as np
import pytest

sys.dont_write_bytecode = True

SUPPORTED_PACKINGS = {
    "grid_simple",
    "grid_complex",
    "grid_complex_spatial_differencing",
    "grid_ieee",
    "grid_second_order",
    "grid_second_order_no_SPD",
    "grid_second_order_SPD1",
    "grid_second_order_SPD2",
    "grid_second_order_SPD3",
    "grid_second_order_no_boustrophedonic",
    "grid_second_order_boustrophedonic",
    "grid_second_order_row_by_row",
    "grid_second_order_constant_width",
    "grid_second_order_general_grib1",
    "grid_jpeg",
    "grid_png",
    "grid_ccsds",
    "spectral_simple",
    "spectral_complex",
    "spectral_ieee",
    "bifourier_complex",
    "grid_simple_matrix",
}

UNSUPPORTED_PACKINGS: set[str] = set()


def _resolve_corpus_dirs() -> list[tuple[str, pathlib.Path]]:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates = [
        (
            "eccodes_samples",
            os.environ.get("GRIBX_ECCODES_SAMPLES"),
            repo_root.parent / "eccodes" / "samples",
        ),
        (
            "cfgrib_samples",
            os.environ.get("GRIBX_CFGRIB_SAMPLES"),
            repo_root.parent / "cfgrib" / "tests" / "sample-data",
        ),
    ]
    out: list[tuple[str, pathlib.Path]] = []
    for label, env_val, default_path in candidates:
        p = pathlib.Path(env_val) if env_val else default_path
        if p.is_dir():
            out.append((label, p))
    return out


def _collect_grib_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for _, base in _resolve_corpus_dirs():
        for ext in ("*.tmpl", "*.grib", "*.grib2"):
            for p in sorted(base.glob(ext)):
                with open(p, "rb") as f:
                    if f.read(4) == b"GRIB":
                        files.append(p)
    return files


def _iter_eccodes_records(path: pathlib.Path):
    import eccodes

    eccodes.codes_grib_multi_support_on()
    with open(path, "rb") as f:
        while True:
            try:
                gid = eccodes.codes_grib_new_from_file(f)
            except Exception:
                break
            if gid is None:
                break
            yield gid


def _get_ec_opt(eccodes, gid, key: str):
    if not eccodes.codes_is_defined(gid, key):
        return None
    try:
        return eccodes.codes_get(gid, key)
    except Exception:
        return None


def _repack_sample_in_memory(
    sample_name: str,
    packing_type: str,
    *,
    with_bitmap: bool = False,
    order_spd: int | None = None,
    precision: int | None = None,
    missing_mgmt: int | None = None,
) -> bytes:
    import eccodes

    gid = eccodes.codes_grib_new_from_samples(sample_name)
    try:
        vals = eccodes.codes_get_values(gid).copy()
        # Use smooth structured field with small variation so SPD/complex differences are exercised
        n = vals.size
        rng = np.arange(n, dtype=np.float64)
        new_vals = 280.0 + 15.0 * np.sin(rng * 0.03) + 2.5 * np.cos(rng * 0.17)
        if with_bitmap or missing_mgmt:
            eccodes.codes_set(gid, "missingValue", 9999.0)
            new_vals[10:25] = 9999.0
            new_vals[-17:-5] = 9999.0
            if with_bitmap:
                eccodes.codes_set(gid, "bitmapPresent", 1)
        eccodes.codes_set(gid, "packingType", packing_type)
        if order_spd is not None:
            eccodes.codes_set(gid, "orderOfSpatialDifferencing", order_spd)
        if precision is not None:
            eccodes.codes_set(gid, "precision", precision)
        if missing_mgmt is not None:
            eccodes.codes_set(gid, "missingValueManagementUsed", missing_mgmt)
        eccodes.codes_set_values(gid, new_vals)
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def test_decode_data_and_metadata_parity_across_corpus():
    eccodes = pytest.importorskip("eccodes")
    if not eccodes.__version__.startswith(("2.50", "2.51")):
        pytest.skip(
            f"ecCodes 2.50.x/2.51.x required for oracle corpus parity (installed {eccodes.__version__})"
        )

    import gribx

    files = _collect_grib_files()
    if not files:
        pytest.skip("No local ecCodes/cfgrib sample corpus found")

    checked_data = 0
    checked_meta = 0
    checked_coords = 0
    checked_rejected = 0

    meta_keys = [
        "md5GridSection",
        "gridType",
        "packingType",
        "numberOfPoints",
        "NV",
        "Nx",
        "Ny",
        "N",
        "J",
        "K",
        "M",
        "iScansNegatively",
        "jScansPositively",
        "jPointsAreConsecutive",
        "alternativeRowScanning",
        "uvRelativeToGrid",
        "number",
        "totalNumber",
        "stepUnits",
    ]

    for grib_file in files:
        read_pv = grib_file.name in {
            "regular_gg_ml.grib",
            "regular_gg_ml_g2.grib",
            "era5-levels-members.grib",
        }
        idx = gribx.GribIndex.open(str(grib_file), read_pv=read_pv)
        gx_metas = idx.metadata()
        ec_rows = []
        for gid in _iter_eccodes_records(grib_file):
            try:
                ec_meta = {k: _get_ec_opt(eccodes, gid, k) for k in meta_keys}
                ec_meta["level"] = (
                    float(eccodes.codes_get(gid, "level")) if eccodes.codes_is_defined(gid, "level") else 0.0
                )
                if eccodes.codes_is_defined(gid, "PLPresent") and eccodes.codes_get(gid, "PLPresent") == 1:
                    ec_meta["pl"] = eccodes.codes_get_array(gid, "pl").tolist()
                else:
                    ec_meta["pl"] = None
                if read_pv and ec_meta["NV"]:
                    ec_meta["pv"] = eccodes.codes_get_array(gid, "pv")
                else:
                    ec_meta["pv"] = None

                packing = ec_meta["packingType"]
                vals = (
                    eccodes.codes_get_values(gid)
                    if (packing in SUPPORTED_PACKINGS or packing in UNSUPPORTED_PACKINGS)
                    else None
                )

                coords = None
                gtype = ec_meta["gridType"]
                try:
                    if gtype in {"regular_ll", "regular_gg"}:
                        coords = (
                            eccodes.codes_get_array(gid, "distinctLatitudes"),
                            eccodes.codes_get_array(gid, "distinctLongitudes"),
                        )
                    elif gtype in {"reduced_gg", "reduced_ll"}:
                        coords = (
                            eccodes.codes_get_array(gid, "latitudes"),
                            eccodes.codes_get_array(gid, "longitudes"),
                        )
                except eccodes.WrongGridError:
                    coords = None

                ec_rows.append((ec_meta, vals, coords))
            finally:
                eccodes.codes_release(gid)

        assert len(gx_metas) == len(ec_rows), f"Submessage count mismatch in {grib_file.name}"

        for i, ((ec_meta, ec_vals, ec_coords), gm) in enumerate(zip(ec_rows, gx_metas)):
            checked_meta += 1
            for k in meta_keys:
                if ec_meta[k] is None or ec_meta[k] == 2147483647:
                    continue
                if k == "N" and ec_meta["gridType"] == "sh":
                    # In GRIB1 spectral_complex, `N` is an internal Sec 4 octet offset, not Gaussian N
                    continue
                if k == "md5GridSection":
                    assert gm[k] == ec_meta[k], f"{grib_file.name}[{i}] md5 mismatch"
                elif k in {
                    "gridType",
                    "packingType",
                    "numberOfPoints",
                    "NV",
                    "Nx",
                    "Ny",
                    "N",
                    "J",
                    "K",
                    "M",
                    "iScansNegatively",
                    "jScansPositively",
                    "jPointsAreConsecutive",
                    "alternativeRowScanning",
                    "uvRelativeToGrid",
                    "number",
                    "totalNumber",
                    "stepUnits",
                }:
                    assert gm.get(k) == ec_meta[k], (
                        f"{grib_file.name}[{i}] key {k}: gribx={gm.get(k)!r} ec={ec_meta[k]!r}"
                    )

            assert gm["level"] == pytest.approx(ec_meta["level"], abs=1e-9), f"{grib_file.name}[{i}] level"

            if ec_meta["pl"] is not None:
                assert gm.get("pl") == ec_meta["pl"], f"{grib_file.name}[{i}] pl mismatch"

            if ec_meta["pv"] is not None:
                np.testing.assert_allclose(gm["pv"], ec_meta["pv"], rtol=1e-6, atol=1e-9)

            if ec_coords is not None:
                checked_coords += 1
                gcoords = idx.grid_coordinates(i)
                ec_lats, ec_lons = ec_coords
                np.testing.assert_allclose(gcoords["latitudes"], ec_lats, rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(gcoords["longitudes"], ec_lons, rtol=0.0, atol=1e-11)

            packing = ec_meta["packingType"]
            if packing in SUPPORTED_PACKINGS and ec_vals is not None:
                checked_data += 1
                gx_vals = idx.decode_one(
                    i, dtype="float64", missing_value=9999.0, apply_alternative_row_scan=False
                )
                assert gx_vals.shape == ec_vals.shape
                if packing == "spectral_complex":
                    np.testing.assert_allclose(gx_vals, ec_vals, rtol=1e-10, atol=1e-11)
                else:
                    max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
                    assert max_abs <= 1e-12, f"{grib_file.name}[{i}] ({packing}) max_abs={max_abs}"
            elif packing in UNSUPPORTED_PACKINGS:
                checked_rejected += 1
                with pytest.raises(gribx.UnsupportedPackingError) as exc_info:
                    idx.decode_one(i, dtype="float64")
                assert exc_info.value.msg_offset == gm["msgOffset"]
                assert exc_info.value.msg_len == gm["msgLen"]
                assert exc_info.value.sub_index == gm["subIndex"]

    assert checked_meta >= 800
    assert checked_data >= 750
    assert checked_coords >= 700
    assert checked_rejected == 0


def test_cfgrib_get_values_in_order_and_nan_parity():
    pytest.importorskip("eccodes")
    cfgrib = pytest.importorskip("cfgrib")

    import gribx

    cfgrib_dir = next(
        (p for lbl, p in _resolve_corpus_dirs() if lbl == "cfgrib_samples"),
        None,
    )
    if cfgrib_dir is None:
        pytest.skip("cfgrib sample-data not found")

    for fname in (
        "alternate-scanning.grib",
        "fields_with_missing_values.grib",
        "scanning_mode_64.grib",
        "era5-levels-members.grib",
        "reduced_gg.grib",
    ):
        fpath = cfgrib_dir / fname
        if not fpath.is_file():
            continue
        stream = cfgrib.FileStream(str(fpath))
        idx = gribx.GribIndex.open(str(fpath))
        metas = idx.metadata()
        for msg_i, (_, msg) in enumerate(stream.items()):
            g = metas[msg_i]
            shape = (g["Ny"], g["Nx"]) if "Ny" in g and "Nx" in g else (g["numberOfPoints"],)
            ec_ordered = cfgrib.dataset.get_values_in_order(msg, shape).astype(np.float32)
            mv = msg.get("missingValue", g["missingValue"])
            ec_ordered = np.where(ec_ordered == np.float32(mv), np.float32(np.nan), ec_ordered)
            gx_ordered = idx.decode_one(
                msg_i,
                dtype="float32",
                missing_value=float("nan"),
                apply_alternative_row_scan=True,
            )
            np.testing.assert_allclose(gx_ordered, ec_ordered, rtol=0.0, atol=0.0, equal_nan=True)


def test_grib1_second_order_matrix_parity():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    modes = [
        ("grid_second_order", False),
        ("grid_second_order", True),
        ("grid_second_order_no_SPD", False),
        ("grid_second_order_SPD1", False),
        ("grid_second_order_SPD2", False),
        ("grid_second_order_SPD3", False),
        ("grid_second_order_no_boustrophedonic", False),
        ("grid_second_order_boustrophedonic", False),
        ("grid_second_order_boustrophedonic", True),
        ("grid_second_order_row_by_row", False),
        ("grid_second_order_row_by_row", True),
        ("grid_second_order_constant_width", False),
        ("grid_second_order_constant_width", True),
        ("grid_second_order_general_grib1", False),
        ("grid_second_order_general_grib1", True),
    ]

    for packing, with_bmp in modes:
        raw = _repack_sample_in_memory("regular_ll_sfc_grib1", packing, with_bitmap=with_bmp)
        idx = gribx.GribIndex.from_bytes(raw)
        assert len(idx) == 1
        gx_vals = idx.decode_one(0, dtype="float64", missing_value=9999.0)

        gid = eccodes.codes_new_from_message(raw)
        try:
            ec_vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)

        max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
        assert max_abs <= 1e-12, f"GRIB1 {packing} bitmap={with_bmp} max_abs={max_abs}"


def test_grib2_complex_spd_ieee_and_spectral_simple_parity():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    cases = [
        ("regular_ll_sfc_grib2", "grid_complex", {"missing_mgmt": None}),
        ("regular_ll_sfc_grib2", "grid_complex", {"missing_mgmt": 1}),
        ("regular_ll_sfc_grib2", "grid_complex_spatial_differencing", {"order_spd": 1}),
        ("regular_ll_sfc_grib2", "grid_complex_spatial_differencing", {"order_spd": 2}),
        ("regular_ll_sfc_grib2", "grid_complex_spatial_differencing", {"order_spd": 2, "missing_mgmt": 1}),
        ("regular_ll_sfc_grib2", "grid_ieee", {"precision": 1}),
        ("regular_ll_sfc_grib2", "grid_ieee", {"precision": 2}),
        ("regular_ll_sfc_grib2", "grid_ieee", {"precision": 1, "with_bitmap": True}),
    ]

    for sample, packing, kw in cases:
        raw = _repack_sample_in_memory(sample, packing, **kw)
        idx = gribx.GribIndex.from_bytes(raw)
        gx_vals = idx.decode_one(0, dtype="float64", missing_value=9999.0)
        gid = eccodes.codes_new_from_message(raw)
        try:
            ec_vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)
        max_abs = float(np.max(np.abs(gx_vals - ec_vals)))
        assert max_abs <= 1e-12, f"GRIB2 {packing} {kw} max_abs={max_abs}"

    # Spectral simple (5.50) test from sh_pl_grib2 sample
    gid_sh = eccodes.codes_grib_new_from_samples("sh_pl_grib2")
    try:
        vals = eccodes.codes_get_values(gid_sh)
        eccodes.codes_set(gid_sh, "packingType", "spectral_simple")
        eccodes.codes_set_values(gid_sh, vals)
        raw_sh = bytes(eccodes.codes_get_message(gid_sh))
        ec_sh = eccodes.codes_get_values(gid_sh)
    finally:
        eccodes.codes_release(gid_sh)

    idx_sh = gribx.GribIndex.from_bytes(raw_sh)
    assert idx_sh.metadata()[0]["packingType"] == "spectral_simple"
    gx_sh = idx_sh.decode_one(0, dtype="float64")
    np.testing.assert_allclose(gx_sh, ec_sh, rtol=0.0, atol=1e-12)


def test_rayon_batch_decode_parity_and_speed_benchmark():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    cfgrib_dir = next(
        (p for lbl, p in _resolve_corpus_dirs() if lbl == "cfgrib_samples"),
        None,
    )
    if cfgrib_dir is None:
        pytest.skip("cfgrib sample-data not found")

    fpath = cfgrib_dir / "era5-levels-members.grib"
    if not fpath.is_file():
        pytest.skip("era5-levels-members.grib not found")

    idx = gribx.GribIndex.open(str(fpath))
    n_msgs = len(idx)
    assert n_msgs == 160

    t0 = time.perf_counter()
    batch = idx.decode_batch(list(range(n_msgs)), dtype="float32", apply_alternative_row_scan=True)
    gx_dt = time.perf_counter() - t0

    assert batch.shape == (n_msgs, idx.metadata()[0]["numberOfPoints"])
    assert batch.dtype == np.float32

    t1 = time.perf_counter()
    ec_list = []
    for gid in _iter_eccodes_records(fpath):
        try:
            ec_list.append(eccodes.codes_get_values(gid).astype(np.float32))
        finally:
            eccodes.codes_release(gid)
    ec_dt = time.perf_counter() - t1
    ec_arr = np.stack(ec_list, axis=0)

    np.testing.assert_allclose(batch, ec_arr, rtol=0.0, atol=0.0, equal_nan=True)
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert rss_kb > 0
    assert gx_dt < max(ec_dt * 2.0, 0.2)
