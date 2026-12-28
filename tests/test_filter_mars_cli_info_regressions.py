"""Regression tests for filter, MARS key parsing, CLI, info, and ecCodes fallback."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx.cli import _looks_like_text_rule_file, _try_extract_simple_fbk
from gribx.fallback import decode_with_eccodes_fallback
from gribx.info import _tokenize_where

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    return env


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
        capture_output=True,
        text=True,
        timeout=90,
        env=_subproc_env(),
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"CLI failed rc={proc.returncode}: {cli_args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _reg_ll_meta(
    ni: int = 3,
    nj: int = 2,
    *,
    short_name: str = "t",
    param_id: int = 130,
    level: float = 500.0,
    type_of_level: str = "isobaricInhPa",
    alt_scan: bool = False,
) -> dict[str, Any]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 10.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 10.0,
        "iDirectionIncrementInDegrees": 10.0 / max(1, ni - 1),
        "jDirectionIncrementInDegrees": 10.0 / max(1, nj - 1),
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": int(alt_scan),
        "shortName": short_name,
        "paramId": param_id,
        "level": level,
        "typeOfLevel": type_of_level,
        "dataDate": 20240101,
        "dataTime": 0,
    }


def test_eccodes_fallback_preserves_9999_without_bitmap_and_with_bitmap() -> None:
    eccodes = pytest.importorskip("eccodes")

    data_no_bm = np.array(
        [[9998.0, 9999.0, 10000.0], [10001.0, 10002.0, 10003.0]],
        dtype=np.float32,
    )
    msg_no_bm = gribx.encode_grib2_message(
        data_no_bm,
        _reg_ll_meta(short_name="z", param_id=129),
    )
    native = gribx.GribIndex.from_bytes(msg_no_bm).decode_one(0)
    fb = decode_with_eccodes_fallback(msg_no_bm, dtype="float32", missing_value=float("nan"))
    np.testing.assert_array_equal(fb, native)
    assert fb[1] == 9999.0

    # Bitmapped message with 9999.0 at both a masked (NaN) and an unmasked point.
    data_bm = np.array(
        [[np.nan, 9999.0, 10000.0], [10001.0, np.nan, 10003.0]],
        dtype=np.float32,
    )
    msg_bm = gribx.encode_grib2_message(
        data_bm,
        _reg_ll_meta(short_name="z", param_id=129),
    )
    native_bm = gribx.GribIndex.from_bytes(msg_bm).decode_one(0)
    fb_bm = decode_with_eccodes_fallback(msg_bm, dtype="float32", missing_value=float("nan"))
    assert np.isnan(fb_bm[0]) and np.isnan(fb_bm[4])
    assert fb_bm[1] == 9999.0
    np.testing.assert_array_equal(fb_bm, native_bm)

    # Confirm alternativeRowScanning uses Nj/Ni when shape=None.
    gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(gid, "Ni", 3)
        eccodes.codes_set(gid, "Nj", 2)
        eccodes.codes_set(gid, "alternativeRowScanning", 1)
        eccodes.codes_set_values(gid, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        raw_alt = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    fb_alt = decode_with_eccodes_fallback(
        raw_alt, dtype="float64", apply_alternative_row_scan=True, shape=None
    )
    np.testing.assert_allclose(fb_alt, [1.0, 2.0, 3.0, 6.0, 5.0, 4.0])


def test_eccodes_fallback_nj_ni_mock_when_ny_nx_undefined(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    defined = {"missingValue", "bitmapPresent", "numberOfMissing", "alternativeRowScanning", "Nj", "Ni"}

    fake_ec = types.SimpleNamespace(
        codes_new_from_message=lambda _raw: 1,
        codes_get_values=lambda _gid: fake_vals,
        codes_is_defined=lambda _gid, k: k in defined,
        codes_get=lambda _gid, k: {
            "missingValue": 9999.0,
            "bitmapPresent": 0,
            "numberOfMissing": 0,
            "alternativeRowScanning": 1,
            "Nj": 2,
            "Ni": 3,
        }[k],
        codes_release=lambda _gid: None,
    )
    monkeypatch.setitem(sys.modules, "eccodes", fake_ec)

    out = decode_with_eccodes_fallback(
        b"GRIB", dtype="float64", apply_alternative_row_scan=True, shape=None
    )
    np.testing.assert_allclose(out, [10.0, 20.0, 30.0, 60.0, 50.0, 40.0])


@pytest.mark.parametrize(
    "bad_expr",
    [
        "shortName==t | shortName==u",
        "level>500 & shortName=t",
        "(shortName==t | shortName==u)",
        "defined(",
        "defined(a",
        "(",
    ],
)
def test_info_where_rejects_malformed_expressions_without_hang_or_index_error(bad_expr: str) -> None:
    raw = gribx.encode_grib2_message(
        np.ones((2, 3), dtype=np.float32),
        _reg_ll_meta(),
    )
    if "&" in bad_expr or "|" in bad_expr:
        with pytest.raises(ValueError):
            _tokenize_where(bad_expr)
    with pytest.raises(ValueError):
        gribx.info_grib(raw, where=bad_expr)


def test_cli_simple_fbk_and_rule_file_detection(tmp_path: Path) -> None:
    assert _try_extract_simple_fbk(["shortName == 't' or shortName == 'u'"]) is None
    assert _try_extract_simple_fbk(["shortName == 't' and level == 500"]) is None
    assert _try_extract_simple_fbk(["not shortName == 't'"]) is None
    assert _try_extract_simple_fbk(["(shortName == 't')"]) is None
    assert _try_extract_simple_fbk(["shortName == 't' == 'u'"]) is None
    assert _try_extract_simple_fbk(["shortName == or"]) is None
    assert _try_extract_simple_fbk(["shortName == 't'", "level == 500"]) == {
        "shortName": "t",
        "level": 500,
    }

    rule_file = tmp_path / "filter_rules.txt"
    rule_file.write_text('if (shortName == "t") { write "out.grib2"; }\n', encoding="utf-8")
    assert _looks_like_text_rule_file(str(rule_file)) is True

    binary_samples = {
        "sample.grib2.gz": b"\x1f\x8b\x08\x00\x00\x00\x00\x00",
        "sample.grib2.zst": b"\x28\xb5\x2f\xfd\x00\x00",
        "sample.zip": b"PK\x03\x04\x14\x00\x00\x00",
        "sample.bz2": b"BZh91AY&SY",
        "sample.xz": b"\xfd7zXZ\x00\x00",
        "sample.tar": (b"header" + b"\x00" * 251 + b"ustar\x00" + b"00" + b"\x00" * 247),
        "wmo_prefixed.bin": b"ZCZC 001\r\nGRIB\x00\x00\x00\x02",
        "nulls.bin": b"set x = 1;\x00\x01",
    }
    for fname, payload in binary_samples.items():
        p = tmp_path / fname
        p.write_bytes(payload)
        assert _looks_like_text_rule_file(str(p)) is False


def test_cli_to_netcdf_boolean_or_and_repack_set_keys_literal_path(tmp_path: Path) -> None:
    vals = np.full((2, 3), 280.0, dtype=np.float32)
    m_t = gribx.encode_grib2_message(vals, _reg_ll_meta(short_name="t", param_id=130), packing="grid_simple")
    m_u = gribx.encode_grib2_message(vals + 5.0, _reg_ll_meta(short_name="u", param_id=131), packing="grid_simple")
    src = tmp_path / "tu.grib2"
    src.write_bytes(m_t + m_u)

    # 1. repack_grib with set_keys must default to grid_ccsds and treat [...] literally.
    bracket_dir = tmp_path / "run_[01]"
    bracket_dir.mkdir()
    out_lit = bracket_dir / "repacked.grib2"
    rep = gribx.repack_grib(src, out_lit, set_keys={"centre": 98})
    assert rep["written_messages"] == 2
    assert out_lit.exists()
    insp = gribx.inspect_grib(out_lit)
    assert all(r["packingType"] == "grid_ccsds" for r in insp)
    assert all(r["centre"] == "ecmf" for r in insp)

    # CLI repack -s centre=98 also defaults to grid_ccsds.
    out_cli = tmp_path / "cli_[02].grib2"
    _run_cli("repack", str(src), str(out_cli), "-s", "centre=98", "-q")
    assert out_cli.exists()
    insp_cli = gribx.inspect_grib(out_cli)
    assert all(r["packingType"] == "grid_ccsds" for r in insp_cli)
    assert all(r["centre"] == "ecmf" for r in insp_cli)

    # 2. to-netcdf -w with boolean 'or' must match both t and u (never empty NetCDF).
    has_nc = any(
        importlib.util.find_spec(m) is not None for m in ("netCDF4", "h5netcdf", "scipy")
    )
    if importlib.util.find_spec("xarray") is not None and has_nc:
        import xarray as xr

        nc_out = tmp_path / "or_filtered.nc"
        _run_cli("to-netcdf", str(src), str(nc_out), "-w", "shortName == 't' or shortName == 'u'")
        with xr.open_dataset(nc_out) as ds:
            assert set(ds.data_vars) == {"t", "u"}


def test_non_mars_slash_keys_literal_filter_and_grib_filter(tmp_path: Path) -> None:
    eccodes = pytest.importorskip("eccodes")

    g_ll = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(g_ll, "centre", 98)
        eccodes.codes_set(g_ll, "shortName", "u")
        raw_u = eccodes.codes_get_message(g_ll)
    finally:
        eccodes.codes_release(g_ll)

    # Significant wave height (discipline=10, cat=0, num=3) has standard units == "m".
    vals = np.full((2, 3), 1.5, dtype=np.float32)
    meta_swh = _reg_ll_meta(short_name="swh", param_id=140229, type_of_level="surface", level=0.0)
    meta_swh.update({"discipline": 10, "parameterCategory": 0, "parameterNumber": 3})
    raw_m = gribx.encode_grib2_message(vals, meta_swh)

    idx_ll = gribx.GribIndex.from_bytes(
        raw_u, filter_by_keys={"gridDefinitionDescription": "Latitude/longitude"}
    )
    assert len(idx_ll) == 1

    # Overlay defining units="m/s" for u (0, 2, 2, isobaricInhPa=100) to test exact '/' matching vs "m".
    defs_dir = tmp_path / "defs"
    ecmf_dir = defs_dir / "grib2" / "localConcepts" / "ecmf"
    ecmf_dir.mkdir(parents=True)
    units_rule = (
        "'m/s' = {\n"
        "  discipline = 0;\n"
        "  parameterCategory = 2;\n"
        "  parameterNumber = 2;\n"
        "  typeOfFirstFixedSurface = 100;\n"
        "}\n"
    )
    for target_dir in (defs_dir / "grib2", ecmf_dir):
        for fname in ("units.def", "units.lte33.def", "units.chemsplit.def", "units.legacy.def"):
            (target_dir / fname).write_text(units_rule, encoding="utf-8")

    bundle = raw_u + raw_m
    idx_units = gribx.GribIndex.from_bytes(
        bundle, filter_by_keys={"units": "m/s"}, definitions_path=[str(defs_dir)]
    )
    assert len(idx_units) == 1
    assert idx_units.metadata()[0]["shortName"] == "u"

    src = tmp_path / "um.grib2"
    src.write_bytes(bundle)
    out_ms = tmp_path / "only_ms.grib2"
    out_not_ms = tmp_path / "not_ms.grib2"
    gribx.filter_grib(src, where=['units == "m/s"'], definitions_path=[str(defs_dir)], output=out_ms)
    gribx.filter_grib(src, where=['units != "m/s"'], definitions_path=[str(defs_dir)], output=out_not_ms)
    assert len(gribx.GribIndex.open(str(out_ms))) == 1
    assert gribx.GribIndex.open(str(out_ms)).metadata()[0]["shortName"] == "u"
    assert len(gribx.GribIndex.open(str(out_not_ms))) == 1
    assert gribx.GribIndex.open(str(out_not_ms), definitions_path=[str(defs_dir)]).metadata()[0]["units"] == "m"


def test_grib1_mutations_step_split_level_and_param_oracle(tmp_path: Path) -> None:
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib1")
    try:
        eccodes.codes_set(gid, "centre", 98)
        eccodes.codes_set(gid, "table2Version", 128)
        eccodes.codes_set(gid, "indicatorOfParameter", 130)
        eccodes.codes_set(gid, "indicatorOfTypeOfLevel", 112)
        eccodes.codes_set(gid, "topLevel", 0)
        eccodes.codes_set(gid, "bottomLevel", 7)
        eccodes.codes_set(gid, "step", 6)
        eccodes.codes_set_values(gid, [280.0] * eccodes.codes_get(gid, "numberOfPoints"))
        raw_g1 = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    src = tmp_path / "in.grib1"
    src.write_bytes(raw_g1)

    out_264 = tmp_path / "step264.grib1"
    gribx.filter_grib(src, set_keys={"step": 264}, output=out_264)
    g_check = eccodes.codes_new_from_message(out_264.read_bytes())
    try:
        assert eccodes.codes_get(g_check, "step") == 264
        assert eccodes.codes_get(g_check, "timeRangeIndicator") == 10
    finally:
        eccodes.codes_release(g_check)

    out_12 = tmp_path / "step12.grib1"
    gribx.filter_grib(out_264, set_keys={"step": 12}, output=out_12)
    g_check2 = eccodes.codes_new_from_message(out_12.read_bytes())
    try:
        assert eccodes.codes_get(g_check2, "step") == 12
    finally:
        eccodes.codes_release(g_check2)

    out_layer = tmp_path / "layer.grib1"
    gribx.filter_grib(
        src,
        rules=f'set level = 2; set bottomLevel = 28; set shortName = "u"; write "{out_layer}";',
    )
    g_layer = eccodes.codes_new_from_message(out_layer.read_bytes())
    try:
        assert eccodes.codes_get(g_layer, "topLevel") == 2
        assert eccodes.codes_get(g_layer, "bottomLevel") == 28
        assert eccodes.codes_get(g_layer, "shortName") == "u"
        assert eccodes.codes_get(g_layer, "indicatorOfParameter") == 131
    finally:
        eccodes.codes_release(g_layer)


def test_compare_grib_non_finite_infinities(tmp_path: Path) -> None:
    meta = _reg_ll_meta(ni=2, nj=2)
    m_inf = gribx.encode_grib2_message(
        np.array([[np.inf, 1.0], [2.0, 3.0]], dtype=np.float32), meta=meta, packing="grid_ieee"
    )
    m_zero = gribx.encode_grib2_message(
        np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32), meta=meta, packing="grid_ieee"
    )
    m_ninf = gribx.encode_grib2_message(
        np.array([[-np.inf, 1.0], [2.0, 3.0]], dtype=np.float32), meta=meta, packing="grid_ieee"
    )

    p_inf = tmp_path / "inf.grib2"
    p_zero = tmp_path / "zero.grib2"
    p_ninf = tmp_path / "ninf.grib2"
    p_inf.write_bytes(m_inf)
    p_zero.write_bytes(m_zero)
    p_ninf.write_bytes(m_ninf)

    for rtol in (0.0, 1e-5):
        rep_z = gribx.compare_grib(p_inf, p_zero, rtol=rtol)
        assert rep_z["is_equal"] is False
        assert rep_z["differing_messages"][0]["value_mismatches"] == 1
        assert not np.isnan(rep_z["global_rmse"])

        rep_n = gribx.compare_grib(p_inf, p_ninf, rtol=rtol)
        assert rep_n["is_equal"] is False
        assert rep_n["differing_messages"][0]["value_mismatches"] == 1

        rep_s = gribx.compare_grib(p_inf, p_inf, rtol=rtol)
        assert rep_s["is_equal"] is True
        assert rep_s["global_rmse"] == 0.0


def test_filter_centre_switch_param_sync_and_subhourly_step(tmp_path: Path) -> None:
    eccodes = pytest.importorskip("eccodes")

    gid = eccodes.codes_grib_new_from_samples("regular_ll_pl_grib2")
    try:
        eccodes.codes_set(gid, "centre", 251)
        eccodes.codes_set(gid, "indicatorOfUnitOfTimeRange", 0)
        eccodes.codes_set(gid, "forecastTime", 30)
        eccodes.codes_set(gid, "typeOfSecondFixedSurface", 100)
        eccodes.codes_set(gid, "scaleFactorOfSecondFixedSurface", 0)
        eccodes.codes_set(gid, "scaledValueOfSecondFixedSurface", 100000)
        eccodes.codes_set_values(gid, [280.0] * eccodes.codes_get(gid, "numberOfPoints"))
        raw = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    src = tmp_path / "edge.grib2"
    src.write_bytes(raw)

    out_250 = tmp_path / "c250.grib2"
    out_other = tmp_path / "cother.grib2"
    out_sync = tmp_path / "sync.grib2"
    rules = (
        f'if (centre == "ecmf") {{ write "{tmp_path / "cecmf.grib2"}"; }}\n'
        f'else if (centre == 250) {{ write "{out_250}"; }}\n'
        f'else {{ write "{out_other}"; }}\n'
        f'set shortName = "u";\n'
        f'if (paramId == 131 && stepRange == "30m" && bottomLevel == 1000) {{\n'
        f'  set paramId = 132;\n'
        f'  if (shortName == "v") {{ write "{out_sync}"; }}\n'
        f'}}'
    )
    rep = gribx.filter_grib(src, rules=rules)
    assert rep["written_messages"] == 2
    assert not out_250.exists()
    assert out_other.exists()
    assert out_sync.exists()
    assert gribx.inspect_grib(out_sync)[0]["shortName"] == "v"


def test_multifile_filter_and_repack_preserve_unstructured_and_vgrid_uuids(tmp_path: Path) -> None:
    vals = np.linspace(250.0, 290.0, 6, dtype=np.float64).reshape(2, 3)

    # File A interns several distinct parameter/level/centre strings before File B is merged.
    file_a_msgs = [
        gribx.encode_grib2_message(
            vals,
            _reg_ll_meta(short_name=sn, param_id=pid, level=lvl, type_of_level=tol)
            | {"centre": centre, "stepType": stype},
        )
        for sn, pid, lvl, tol, centre, stype in [
            ("t", 130, 500.0, "isobaricInhPa", 98, "instant"),
            ("u", 131, 700.0, "isobaricInhPa", 7, "instant"),
            ("v", 132, 850.0, "isobaricInhPa", 78, "instant"),
            ("z", 129, 0.0, "surface", 74, "avg"),
        ]
    ]

    h_uuid = "112233445566778899aabbccddeeff01"
    v_uuid = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    gv_unstructured = gribx.encode_grib2_message(
        vals.ravel(),
        {
            "gridType": "unstructured_grid",
            "numberOfPoints": 6,
            "uuidOfHGrid": h_uuid,
            "numberOfGridUsed": 26,
            "numberOfGridInReference": 1,
            "centre": 78,
            "shortName": "t",
            "paramId": 130,
            "typeOfLevel": "generalVertical",
            "level": 12.0,
            "nlev": 90.0,
            "numberOfVGridUsed": 3.0,
            "uuidOfVGrid": v_uuid,
            "dataDate": 20240601,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    ctrl_msg = gribx.encode_grib2_message(vals, _reg_ll_meta(short_name="t", param_id=130, level=200.0))

    file_a = tmp_path / "seed_a.grib2"
    file_b = tmp_path / "target_b.grib2"
    file_a.write_bytes(b"".join(file_a_msgs))
    file_b.write_bytes(gv_unstructured + ctrl_msg)

    tpl_out = tmp_path / "out_[uuidOfHGrid]_[uuidOfVGrid].grib2"
    rules = (
        f'if (uuidOfHGrid == "{h_uuid}" && uuidOfVGrid == "{v_uuid}") {{\n'
        f'  write "{tpl_out}";\n'
        f"}}"
    )
    rep_rules = gribx.filter_grib([file_a, file_b], rules=rules, workers=2)
    assert rep_rules["total_messages"] == 6
    assert rep_rules["matched_messages"] == 1
    assert rep_rules["written_messages"] == 1

    expected_tpl = tmp_path / f"out_{h_uuid}_{v_uuid}.grib2"
    assert expected_tpl.exists()
    assert rep_rules["output_files"] == [str(expected_tpl)]

    idx_tpl = gribx.GribIndex.open(str(expected_tpl))
    assert len(idx_tpl) == 1
    meta_tpl = idx_tpl.meta_one(0)
    assert meta_tpl["uuidOfHGrid"] == h_uuid
    assert meta_tpl["uuidOfVGrid"] == v_uuid

    filtered_ccsds = tmp_path / "filtered_ccsds.grib2"
    rep_where = gribx.filter_grib(
        [file_a, file_b],
        where=[f"uuidOfHGrid == '{h_uuid}'", f"uuidOfVGrid == '{v_uuid}'"],
        packing="grid_ccsds",
        output=filtered_ccsds,
        workers=2,
    )
    assert rep_where["written_messages"] == 1
    meta_ccsds = gribx.GribIndex.open(str(filtered_ccsds)).meta_one(0)
    assert meta_ccsds["packingType"] == "grid_ccsds"
    assert meta_ccsds["uuidOfHGrid"] == h_uuid
    assert meta_ccsds["uuidOfVGrid"] == v_uuid

    repacked = tmp_path / "repacked.grib2"
    rep_repack = gribx.repack_grib(
        expected_tpl,
        repacked,
        packing="grid_ccsds",
        set_keys={"centre": 98},
        workers=2,
    )
    assert rep_repack["written_messages"] == 1
    meta_rep = gribx.GribIndex.open(str(repacked)).meta_one(0)
    assert meta_rep["centre"] == "ecmf"
    assert meta_rep["packingType"] == "grid_ccsds"
    assert meta_rep["uuidOfHGrid"] == h_uuid
    assert meta_rep["uuidOfVGrid"] == v_uuid
    np.testing.assert_allclose(
        gribx.GribIndex.open(str(repacked)).decode_one(0),
        idx_tpl.decode_one(0),
        atol=1e-2,
    )


def test_filter_set_typeoflevel_surfaces_layers_general_vertical_and_eccodes_parity(
    tmp_path: Path,
) -> None:
    eccodes = pytest.importorskip("eccodes")

    vals = np.array([[250.0, 251.0], [252.0, 253.0]], dtype=np.float32)
    msg_500 = gribx.encode_grib2_message(
        vals,
        {
            "gridType": "regular_ll",
            "Ni": 2,
            "Nj": 2,
            "latitudeOfFirstGridPointInDegrees": 1.0,
            "latitudeOfLastGridPointInDegrees": 0.0,
            "longitudeOfFirstGridPointInDegrees": 0.0,
            "longitudeOfLastGridPointInDegrees": 1.0,
            "iDirectionIncrementInDegrees": 1.0,
            "jDirectionIncrementInDegrees": 1.0,
            "shortName": "t",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
        },
    )
    src = tmp_path / "in_500.grib2"
    src.write_bytes(msg_500)

    def _ec_keys(raw: bytes) -> dict[str, Any]:
        gid = eccodes.codes_new_from_message(raw)
        try:
            return {
                "typeOfLevel": eccodes.codes_get(gid, "typeOfLevel"),
                "t1": eccodes.codes_get_long(gid, "typeOfFirstFixedSurface"),
                "sf1": eccodes.codes_get(gid, "scaleFactorOfFirstFixedSurface"),
                "sv1": eccodes.codes_get(gid, "scaledValueOfFirstFixedSurface"),
                "t2": eccodes.codes_get_long(gid, "typeOfSecondFixedSurface"),
                "sf2": eccodes.codes_get(gid, "scaleFactorOfSecondFixedSurface"),
                "sv2": eccodes.codes_get(gid, "scaledValueOfSecondFixedSurface"),
                "level": eccodes.codes_get(gid, "level"),
                "NV": eccodes.codes_get(gid, "NV"),
            }
        finally:
            eccodes.codes_release(gid)

    # 1. Parity across single, valueless, layer, and dual-valueless targets.
    targets = (
        "surface",
        "cloudBase",
        "meanSea",
        "depthBelowLandLayer",
        "isobaricLayer",
        "hybridLayer",
        "entireAtmosphere",
    )
    for tol in targets:
        gid = eccodes.codes_new_from_message(msg_500)
        try:
            eccodes.codes_set(gid, "typeOfLevel", tol)
            ec_raw = eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)
        ec_info = _ec_keys(ec_raw)

        out_sk = tmp_path / f"{tol}_sk.grib2"
        gribx.filter_grib([str(src)], set_keys={"typeOfLevel": tol}, output=str(out_sk))
        sk_bytes = out_sk.read_bytes()
        assert gribx.validate_grib_bytes(sk_bytes, strict=True)["valid"] is True
        gx_meta = gribx.GribIndex.from_bytes(sk_bytes).meta_one(0)
        gx_ec_info = _ec_keys(sk_bytes)

        assert gx_meta["typeOfLevel"] == ec_info["typeOfLevel"], tol
        assert gx_ec_info == ec_info, tol

        out_rules = tmp_path / f"{tol}_rules.grib2"
        gribx.filter_grib(
            [str(src)],
            rules=f'set typeOfLevel = "{tol}"; write "{out_rules}";',
        )
        assert out_rules.read_bytes() == sk_bytes

    # "generalVertical" appends NV=6 / 24-byte tail & clears stale sf1/sv1; with level=14 it
    # matches ecCodes 2.51.0 1:1.
    out_gv = tmp_path / "generalVertical_sk.grib2"
    gribx.filter_grib([str(src)], set_keys={"typeOfLevel": "generalVertical"}, output=str(out_gv))
    gv_bytes = out_gv.read_bytes()
    assert gribx.validate_grib_bytes(gv_bytes, strict=True)["valid"] is True
    gv_ec = _ec_keys(gv_bytes)
    assert gv_ec["typeOfLevel"] == "generalVertical"
    assert gv_ec["t1"] == 150
    assert gv_ec["t2"] == 255
    assert gv_ec["NV"] == 6
    assert gv_ec["level"] == 0

    gid_gv = eccodes.codes_new_from_message(msg_500)
    try:
        eccodes.codes_set(gid_gv, "typeOfLevel", "generalVertical")
        eccodes.codes_set(gid_gv, "level", 14)
        ec_gv14 = _ec_keys(eccodes.codes_get_message(gid_gv))
    finally:
        eccodes.codes_release(gid_gv)
    out_gv14 = tmp_path / "generalVertical_lvl14.grib2"
    gribx.filter_grib(
        [str(src)],
        set_keys={"typeOfLevel": "generalVertical", "level": 14},
        output=str(out_gv14),
    )
    gv14_bytes = out_gv14.read_bytes()
    assert gribx.validate_grib_bytes(gv14_bytes, strict=True)["valid"] is True
    assert _ec_keys(gv14_bytes) == ec_gv14

    # "atmosphere" clears sf1/sv1 to missing per WMO valueless surface semantics.
    out_atmo = tmp_path / "atmosphere.grib2"
    gribx.filter_grib([str(src)], set_keys={"typeOfLevel": "atmosphere"}, output=str(out_atmo))
    atmo_bytes = out_atmo.read_bytes()
    assert gribx.validate_grib_bytes(atmo_bytes, strict=True)["valid"] is True
    atmo_meta = gribx.GribIndex.from_bytes(atmo_bytes).meta_one(0)
    assert atmo_meta["typeOfLevel"] == "atmosphere"
    assert atmo_meta["level"] == 0.0
    atmo_ec = _ec_keys(atmo_bytes)
    assert atmo_ec["t1"] == 10
    assert atmo_ec["t2"] == 255
    assert atmo_ec["level"] == 0

    # 2. Layer typeOfLevel + topLevel + bottomLevel parity (including depthBelowLandLayer).
    for tol, top_val, bot_val in (
        ("depthBelowLandLayer", 0, 7),
        ("isobaricLayer", 500, 850),
        ("oceanModelLayer", 1, 5),
    ):
        gid = eccodes.codes_new_from_message(msg_500)
        try:
            eccodes.codes_set(gid, "typeOfLevel", tol)
            eccodes.codes_set(gid, "topLevel", top_val)
            eccodes.codes_set(gid, "bottomLevel", bot_val)
            ec_layer = _ec_keys(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

        out_layer = tmp_path / f"{tol}_bounds.grib2"
        gribx.filter_grib(
            [str(src)],
            set_keys={
                "typeOfLevel": tol,
                "topLevel": top_val,
                "bottomLevel": bot_val,
            },
            output=str(out_layer),
        )
        layer_bytes = out_layer.read_bytes()
        assert gribx.validate_grib_bytes(layer_bytes, strict=True)["valid"] is True
        assert _ec_keys(layer_bytes) == ec_layer
        m_layer = gribx.GribIndex.from_bytes(layer_bytes).meta_one(0)
        assert m_layer["typeOfLevel"] == tol
        assert m_layer["topLevel"] == float(top_val)
        assert m_layer["bottomLevel"] == float(bot_val)

    # Two-step set bottomLevel on depthBelowLandLayer (whose sf2/sv2 were initially missing).
    dbl_missing_bot = tmp_path / "depthBelowLandLayer_sk.grib2"
    dbl_with_bot = tmp_path / "depthBelowLandLayer_bot28.grib2"
    gribx.filter_grib(
        [str(dbl_missing_bot)],
        set_keys={"topLevel": 7, "bottomLevel": 28},
        output=str(dbl_with_bot),
    )
    m_bot = gribx.GribIndex.from_bytes(dbl_with_bot.read_bytes()).meta_one(0)
    assert m_bot["topLevel"] == 7.0
    assert m_bot["bottomLevel"] == 28.0

    # 3. generalVertical -> surface strips NV=6 / 24-byte tail cleanly even with repack.
    gv_path = tmp_path / "generalVertical_sk.grib2"
    back_path = tmp_path / "surface_from_gv.grib2"
    gribx.filter_grib(
        [str(gv_path)],
        rules=f'set typeOfLevel = "surface"; set packingType = "grid_ieee"; write "{back_path}";',
    )
    back_bytes = back_path.read_bytes()
    assert gribx.validate_grib_bytes(back_bytes, strict=True)["valid"] is True
    back_ec = _ec_keys(back_bytes)
    assert back_ec["typeOfLevel"] == "surface"
    assert back_ec["NV"] == 0
    assert back_ec["t2"] == 255
    assert back_ec["level"] == 0

    # 4. Unknown typeOfLevel must raise instead of silently no-oping.
    with pytest.raises(NotImplementedError, match="unsupported GRIB2 typeOfLevel"):
        gribx.filter_grib(
            [str(src)],
            set_keys={"typeOfLevel": "nonExistentLevel"},
            output=str(tmp_path / "unknown.grib2"),
        )

    # 5. validate_grib_bytes rejects truncated t1=150 Section 4.
    buf = bytearray(msg_500)
    # Locate Section 4 at 16 + len(S1) + len(S3).
    s1_len = int.from_bytes(buf[16:20], "big")
    s3_off = 16 + s1_len
    s3_len = int.from_bytes(buf[s3_off : s3_off + 4], "big")
    s4_off = s3_off + s3_len
    buf[s4_off + 22] = 150
    rep_nv0 = gribx.validate_grib_bytes(bytes(buf))
    assert rep_nv0["valid"] is False
    assert any(
        i["code"] == "INVALID_SECTION_LENGTH" and i["section"] == 4 for i in rep_nv0["issues"]
    )
    buf[s4_off + 5 : s4_off + 7] = (6).to_bytes(2, "big")
    rep_nv6_short = gribx.validate_grib_bytes(bytes(buf))
    assert rep_nv6_short["valid"] is False
    assert any(
        i["code"] == "INVALID_SECTION_LENGTH" and i["section"] == 4
        for i in rep_nv6_short["issues"]
    )


def test_filter_and_repack_cross_surface_param_and_unknown_lookup_errors(
    tmp_path: Path,
) -> None:
    eccodes = pytest.importorskip("eccodes")

    vals = np.array([[280.0, 281.0], [282.0, 283.0]], dtype=np.float32)
    base_grid = {
        "gridType": "regular_ll",
        "Ni": 2,
        "Nj": 2,
        "latitudeOfFirstGridPointInDegrees": 1.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 1.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "centre": "ecmf",
    }
    msg_pl = gribx.encode_grib2_message(
        vals,
        {**base_grid, "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 500},
    )
    msg_sfc = gribx.encode_grib2_message(
        vals,
        {**base_grid, "shortName": "z", "typeOfLevel": "surface", "level": 0},
    )
    msg_g1 = gribx.encode_grib1_message(
        vals,
        {
            **base_grid,
            "table2Version": 128,
            "indicatorOfParameter": 130,
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
        },
        bits_per_value=16,
    )

    pl_src = tmp_path / "pl.grib2"
    sfc_src = tmp_path / "sfc.grib2"
    g1_src = tmp_path / "pl.grib1"
    pl_src.write_bytes(msg_pl)
    sfc_src.write_bytes(msg_sfc)
    g1_src.write_bytes(msg_g1)

    def _ec_param_surface(raw: bytes) -> dict[str, Any]:
        gid = eccodes.codes_new_from_message(raw)
        try:
            return {
                "shortName": eccodes.codes_get(gid, "shortName"),
                "paramId": eccodes.codes_get_long(gid, "paramId"),
                "discipline": eccodes.codes_get_long(gid, "discipline"),
                "parameterCategory": eccodes.codes_get_long(gid, "parameterCategory"),
                "parameterNumber": eccodes.codes_get_long(gid, "parameterNumber"),
                "typeOfLevel": eccodes.codes_get(gid, "typeOfLevel"),
                "level": eccodes.codes_get(gid, "level"),
                "t1": eccodes.codes_get_long(gid, "typeOfFirstFixedSurface"),
                "sf1": eccodes.codes_get(gid, "scaleFactorOfFirstFixedSurface"),
                "sv1": eccodes.codes_get(gid, "scaledValueOfFirstFixedSurface"),
                "t2": eccodes.codes_get_long(gid, "typeOfSecondFixedSurface"),
                "sf2": eccodes.codes_get(gid, "scaleFactorOfSecondFixedSurface"),
                "sv2": eccodes.codes_get(gid, "scaledValueOfSecondFixedSurface"),
            }
        finally:
            eccodes.codes_release(gid)

    # 1. Cross-surface shortName/paramId parity on isobaricInhPa and surface via filter_grib + repack_grib
    for src_tag, src_path, src_bytes in (
        ("pl", pl_src, msg_pl),
        ("sfc", sfc_src, msg_sfc),
    ):
        for key, val in (
            ("shortName", "2t"),
            ("paramId", 167),
            ("shortName", "10u"),
            ("paramId", 165),
            ("shortName", "msl"),
            ("paramId", 151),
            ("shortName", "t"),
            ("paramId", 130),
        ):
            gid = eccodes.codes_new_from_message(src_bytes)
            try:
                eccodes.codes_set(gid, key, val)
                ec_expected = _ec_param_surface(eccodes.codes_get_message(gid))
            finally:
                eccodes.codes_release(gid)

            # For valueless surface targets (msl=101), gribx resets stale sf1/sv1 to missing (level=0)
            # instead of carrying over source pressure-level sf1=0/sv1=50000.
            expected = dict(ec_expected)
            if val in ("msl", 151):
                expected["sf1"] = 2147483647
                expected["sv1"] = 2147483647
                expected["level"] = 0

            out_sk = tmp_path / f"{src_tag}_{key}_{val}_sk.grib2"
            gribx.filter_grib([str(src_path)], set_keys={key: val}, output=str(out_sk))
            sk_bytes = out_sk.read_bytes()
            assert gribx.validate_grib_bytes(sk_bytes, strict=True)["valid"] is True
            assert _ec_param_surface(sk_bytes) == expected, (src_tag, key, val)
            gx_meta = gribx.GribIndex.from_bytes(sk_bytes).meta_one(0)
            assert gx_meta["shortName"] == expected["shortName"]
            assert gx_meta["paramId"] == expected["paramId"]
            assert gx_meta["typeOfLevel"] == expected["typeOfLevel"]
            assert gx_meta["level"] == float(expected["level"])

            out_rules = tmp_path / f"{src_tag}_{key}_{val}_rules.grib2"
            rhs = f'"{val}"' if isinstance(val, str) else str(val)
            gribx.filter_grib([str(src_path)], rules=f'set {key} = {rhs}; write "{out_rules}";')
            assert out_rules.read_bytes() == sk_bytes

            out_rep = tmp_path / f"{src_tag}_{key}_{val}_rep.grib2"
            gribx.repack_grib(str(src_path), str(out_rep), set_keys={key: val})
            rep_bytes = out_rep.read_bytes()
            assert gribx.validate_grib_bytes(rep_bytes, strict=True)["valid"] is True
            assert _ec_param_surface(rep_bytes) == expected, ("repack", src_tag, key, val)

    # 1b. Layer (depthBelowLandLayer 0..28) -> single-surface 2t / msl clears stale second surface
    msg_layer = gribx.encode_grib2_message(
        vals,
        {
            **base_grid,
            "shortName": "t",
            "typeOfLevel": "depthBelowLandLayer",
            "topLevel": 0,
            "bottomLevel": 28,
        },
    )
    layer_src = tmp_path / "layer.grib2"
    layer_src.write_bytes(msg_layer)
    for sn_target, exp_pid, exp_tol, exp_lvl, exp_t1, exp_sf1, exp_sv1 in (
        ("2t", 167, "heightAboveGround", 2, 103, 0, 2),
        ("msl", 151, "meanSea", 0, 101, 2147483647, 2147483647),
    ):
        gid_l = eccodes.codes_new_from_message(msg_layer)
        try:
            eccodes.codes_set(gid_l, "shortName", sn_target)
            ec_layer_sn = eccodes.codes_get(gid_l, "shortName")
            ec_layer_pid = eccodes.codes_get_long(gid_l, "paramId")
            ec_layer_t1 = eccodes.codes_get_long(gid_l, "typeOfFirstFixedSurface")
            assert ec_layer_sn == sn_target
            assert ec_layer_pid == exp_pid
            assert ec_layer_t1 == exp_t1
        finally:
            eccodes.codes_release(gid_l)

        out_layer = tmp_path / f"layer_to_{sn_target}.grib2"
        gribx.filter_grib([str(layer_src)], set_keys={"shortName": sn_target}, output=str(out_layer))
        out_layer_bytes = out_layer.read_bytes()
        assert gribx.validate_grib_bytes(out_layer_bytes, strict=True)["valid"] is True
        ec_got = _ec_param_surface(out_layer_bytes)
        assert ec_got["shortName"] == sn_target
        assert ec_got["paramId"] == exp_pid
        assert ec_got["typeOfLevel"] == exp_tol
        assert ec_got["level"] == exp_lvl
        assert ec_got["t1"] == exp_t1
        assert ec_got["sf1"] == exp_sf1
        assert ec_got["sv1"] == exp_sv1
        assert ec_got["t2"] == 255
        assert ec_got["sf2"] == 2147483647
        assert ec_got["sv2"] == 2147483647

    # 2. Unknown shortName / paramId / centre must raise NotImplementedError in BOTH GRIB2 and GRIB1
    for ed_tag, src_path in (("grib2", pl_src), ("grib1", g1_src)):
        for key, val in (
            ("shortName", "bogus_xyz"),
            ("paramId", 999999999),
            ("centre", "bogus_ctr"),
        ):
            never_sk = tmp_path / f"never_{ed_tag}_{key}_sk.grib"
            with pytest.raises(NotImplementedError):
                gribx.filter_grib([str(src_path)], set_keys={key: val}, output=str(never_sk))
            assert not never_sk.exists()

            never_rules = tmp_path / f"never_{ed_tag}_{key}_rules.grib"
            rhs = f'"{val}"' if isinstance(val, str) else str(val)
            with pytest.raises(NotImplementedError):
                gribx.filter_grib(
                    [str(src_path)],
                    rules=f'set {key} = {rhs}; write "{never_rules}";',
                )
            assert not never_rules.exists()

            never_rep = tmp_path / f"never_{ed_tag}_{key}_rep.grib"
            with pytest.raises(NotImplementedError):
                gribx.repack_grib(str(src_path), str(never_rep), set_keys={key: val})
            assert not never_rep.exists()
