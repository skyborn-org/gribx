"""Tests for pure-Rust nearest_points with partial decoding and CLI subcommands."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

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


def _make_reg_ll_meta(
    ni: int = 36,
    nj: int = 19,
    *,
    lat1: float = 90.0,
    lat2: float = -90.0,
    lon1: float = 0.0,
    lon2: float = 350.0,
    alt_scan: bool = False,
) -> dict[str, Any]:
    span_lon = lon2 - lon1 if lon2 >= lon1 else lon2 + 360.0 - lon1
    di = span_lon / (ni - 1)
    dj = abs(lat1 - lat2) / (nj - 1)
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat1,
        "latitudeOfLastGridPointInDegrees": lat2,
        "longitudeOfFirstGridPointInDegrees": lon1,
        "longitudeOfLastGridPointInDegrees": lon2,
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": int(alt_scan),
    }


def _make_sample_bundle(path: Path) -> None:
    ni, nj = 36, 19
    meta = _make_reg_ll_meta(ni, nj)
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    msgs: list[bytes] = []
    for level in (500, 850):
        for sn in ("t", "z"):
            base = 270.0 if sn == "t" else 5400.0
            vals = np.round(
                base + 0.5 * level * 0.01 + 4.0 * np.sin(0.25 * jj) + 2.0 * np.cos(0.2 * ii), 2
            ).ravel()
            if sn == "t" and level == 500:
                vals[0] = np.nan
            msgs.append(
                gribx.encode_grib2_message(
                    vals,
                    {
                        **meta,
                        "shortName": sn,
                        "typeOfLevel": "isobaricInhPa",
                        "level": level,
                        "dataDate": 20240701,
                        "dataTime": 1200,
                        "step": 6,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
    path.write_bytes(b"".join(msgs))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.229
    phi1 = np.deg2rad(lat1)
    phi2 = np.deg2rad(lat2)
    dlat = phi2 - phi1
    dlon = np.deg2rad(((lon2 - lon1 + 180.0) % 360.0) - 180.0)
    a = np.sin(0.5 * dlat) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(0.5 * dlon) ** 2)
    return float(2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(max(0.0, 1.0 - a))))


def test_nearest_points_eccodes_parity_regular_and_gaussian(tmp_path: Path) -> None:
    eccodes = pytest.importorskip("eccodes")

    # 1. regular_ll 0..360 and -180..180 with wrapping query longitudes and alternativeRowScanning
    cases = [
        ("reg_0_360", _make_reg_ll_meta(36, 19, lon1=0.0, lon2=350.0, alt_scan=False), 23.4, -121.2),
        ("reg_wrap_neg", _make_reg_ll_meta(36, 19, lon1=-180.0, lon2=170.0, alt_scan=False), -14.2, 353.0),
    ]
    for label, grid_meta, qlat, qlon in cases:
        ni, nj = grid_meta["Ni"], grid_meta["Nj"]
        vals = np.linspace(240.0, 310.0, ni * nj, dtype=np.float64)
        raw = gribx.encode_grib2_message(
            vals,
            {**grid_meta, "shortName": "t", "dataDate": 20240701, "dataTime": 0},
            packing="simple",
            bits_per_value=16,
        )
        p = tmp_path / f"{label}.grib2"
        p.write_bytes(raw)

        gid = eccodes.codes_new_from_message(raw)
        try:
            ecc1 = eccodes.codes_grib_find_nearest(gid, qlat, qlon, npoints=1)
            ecc4 = eccodes.codes_grib_find_nearest(gid, qlat, qlon, npoints=4)
        finally:
            eccodes.codes_release(gid)

        gx1 = gribx.nearest_points(p, qlat, qlon, k=1)
        assert len(gx1) == 1
        assert gx1[0]["index"] == ecc1[0]["index"]
        assert gx1[0]["lat"] == pytest.approx(ecc1[0]["lat"], abs=1e-6)
        assert ((gx1[0]["lon"] - ecc1[0]["lon"] + 180.0) % 360.0) - 180.0 == pytest.approx(0.0, abs=1e-6)
        assert gx1[0]["value"] == pytest.approx(ecc1[0]["value"], abs=1e-6)
        assert gx1[0]["distance_km"] == pytest.approx(ecc1[0]["distance"], rel=1e-6, abs=1e-4)
        assert 0.0 <= gx1[0]["bearing_deg"] < 360.0

        gx4 = gribx.nearest_points(p, qlat, qlon, k=4)
        assert len(gx4) == 4
        assert gx4[0]["index"] == gx1[0]["index"]
        assert [r["index"] for r in gx4] == sorted(
            [r["index"] for r in gx4],
            key=lambda idx: next(pt["distance_km"] for pt in gx4 if pt["index"] == idx),
        )
        assert {r["index"] for r in gx4} == {r["index"] for r in ecc4}

    # Verify alternativeRowScanning un-reverses odd rows cleanly to match logical xarray/lat-lon value
    alt_meta = _make_reg_ll_meta(36, 19, lon1=0.0, lon2=350.0, alt_scan=True)
    vals_2d = np.linspace(240.0, 310.0, 36 * 19, dtype=np.float64).reshape(19, 36)
    vals_phys = vals_2d.copy()
    vals_phys[1::2, :] = vals_phys[1::2, ::-1]
    alt_raw = gribx.encode_grib2_message(
        vals_phys.ravel(),
        {**alt_meta, "shortName": "t", "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    alt_gx = gribx.nearest_points(alt_raw, 41.8, 372.6, k=4)
    assert alt_gx[0]["lat"] == pytest.approx(40.0, abs=1e-6)
    assert alt_gx[0]["lon"] == pytest.approx(10.0, abs=1e-6)
    assert alt_gx[0]["value"] == pytest.approx(vals_2d[5, 1], abs=0.02)

    # 2. regular_gg (N=32) and reduced_gg (N=32) parity vs ecCodes
    for sample_name in ("regular_gg_sfc_grib2", "reduced_gg_pl_32_grib2"):
        try:
            gid = eccodes.codes_grib_new_from_samples(sample_name)
        except eccodes.CodesInternalError:
            continue
        try:
            npts = eccodes.codes_get(gid, "numberOfPoints")
            eccodes.codes_set_values(gid, np.linspace(250.0, 300.0, npts, dtype=np.float64))
            raw = eccodes.codes_get_message(gid)
            ecc1 = eccodes.codes_grib_find_nearest(gid, 31.2, -118.4, npoints=1)
            ecc4_center = eccodes.codes_grib_find_nearest(gid, 30.7, -119.5, npoints=4)
        finally:
            eccodes.codes_release(gid)

        gx1 = gribx.nearest_points(raw, 31.2, -118.4, k=1)
        assert gx1[0]["index"] == ecc1[0]["index"]
        assert gx1[0]["lat"] == pytest.approx(ecc1[0]["lat"], abs=1e-6)
        assert gx1[0]["value"] == pytest.approx(ecc1[0]["value"], abs=1e-6)
        assert gx1[0]["distance_km"] == pytest.approx(ecc1[0]["distance"], rel=1e-6, abs=1e-4)

        gx4_center = gribx.nearest_points(raw, 30.7, -119.5, k=4)
        assert {r["index"] for r in gx4_center} == {r["index"] for r in ecc4_center}
        for r in gx4_center:
            match = next(e for e in ecc4_center if e["index"] == r["index"])
            assert r["distance_km"] == pytest.approx(match["distance"], rel=1e-6, abs=1e-4)
            assert r["value"] == pytest.approx(match["value"], abs=1e-6)

    # 3. is_lsm=True parity vs ecCodes (when land exists in enclosing cell) + distant land fallback
    lsm_meta = _make_reg_ll_meta(18, 10, lon1=0.0, lon2=340.0)
    lsm_vals = np.zeros(18 * 10, dtype=np.float64)
    lsm_vals[3 * 18 + 12] = 1.0  # (lat=30, lon=240=-120), further than (lat=30, lon=260=-100)
    lsm_raw = gribx.encode_grib2_message(
        lsm_vals,
        {**lsm_meta, "shortName": "lsm", "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=8,
    )
    gid = eccodes.codes_new_from_message(lsm_raw)
    try:
        ecc_lsm = eccodes.codes_grib_find_nearest(gid, 35.0, -105.0, is_lsm=True, npoints=1)
    finally:
        eccodes.codes_release(gid)
    gx_lsm = gribx.nearest_points(lsm_raw, 35.0, -105.0, k=1, lsm=True)
    assert gx_lsm[0]["index"] == ecc_lsm[0]["index"] == 3 * 18 + 12
    assert gx_lsm[0]["value"] == pytest.approx(1.0)

    # Distant land beyond immediate 4-corner cell
    lsm_far = np.zeros(18 * 10, dtype=np.float64)
    lsm_far[5 * 18 + 12] = 1.0
    lsm_far_raw = gribx.encode_grib2_message(
        lsm_far,
        {**lsm_meta, "shortName": "lsm", "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=8,
    )
    gx_far = gribx.nearest_points(lsm_far_raw, 35.0, -100.0, k=1, lsm=True)
    assert gx_far[0]["index"] == 5 * 18 + 12
    assert gx_far[0]["value"] == pytest.approx(1.0)


@pytest.mark.parametrize("ordering", ["ring", "nested"])
def test_nearest_points_healpix(ordering: str) -> None:
    nside = 8
    npix = 12 * nside * nside
    vals = np.arange(npix, dtype=np.float64) * 0.25 + 200.0
    raw = gribx.encode_grib2_message(
        vals,
        {
            "gridType": "healpix",
            "Nside": nside,
            "orderingConvention": ordering,
            "longitudeOfFirstGridPointInDegrees": 45.0,
            "shortName": "t",
            "dataDate": 20240701,
            "dataTime": 0,
        },
        packing="simple",
        bits_per_value=16,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    coords = idx.grid_coordinates(0)
    lats = coords["latitudes"]
    lons = coords["longitudes"]

    qlat, qlon = -22.5, -45.0
    pts, stats = gribx.nearest_points(raw, qlat, qlon, k=4, return_stats=True)
    assert len(pts) == 4
    assert stats["used_sliced_payload"] is True
    assert stats["decoded_points"] <= 4
    assert stats["total_points"] == npix

    dists = np.array([_haversine_km(qlat, qlon, float(la), float(lo)) for la, lo in zip(lats, lons)])
    expected_top4 = list(np.argsort(dists, kind="stable")[:4])
    assert [p["index"] for p in pts] == expected_top4
    for p in pts:
        assert p["value"] == pytest.approx(vals[p["index"]], abs=0.05)


@pytest.mark.parametrize(
    "proj_meta",
    [
        {
            "gridType": "lambert",
            "Nx": 24,
            "Ny": 18,
            "latitudeOfFirstGridPointInDegrees": 30.0,
            "longitudeOfFirstGridPointInDegrees": 260.0,
            "LaDInDegrees": 40.0,
            "LoVInDegrees": 265.0,
            "DxInMetres": 25_000.0,
            "DyInMetres": 25_000.0,
            "Latin1InDegrees": 35.0,
            "Latin2InDegrees": 45.0,
        },
        {
            "gridType": "polar_stereographic",
            "Nx": 20,
            "Ny": 20,
            "latitudeOfFirstGridPointInDegrees": 55.0,
            "longitudeOfFirstGridPointInDegrees": 330.0,
            "LaDInDegrees": 60.0,
            "LoVInDegrees": 0.0,
            "DxInMetres": 30_000.0,
            "DyInMetres": 30_000.0,
        },
        {
            "gridType": "mercator",
            "Ni": 22,
            "Nj": 16,
            "latitudeOfFirstGridPointInDegrees": -15.0,
            "longitudeOfFirstGridPointInDegrees": 100.0,
            "LaDInDegrees": 0.0,
            "orientationOfTheGridInDegrees": 0.0,
            "DiInMetres": 50_000.0,
            "DjInMetres": 50_000.0,
            "latitudeOfLastGridPointInDegrees": -7.5,
            "longitudeOfLastGridPointInDegrees": 110.0,
        },
    ],
)
def test_nearest_points_projected_grids(proj_meta: dict[str, Any]) -> None:
    nx = proj_meta.get("Nx") or proj_meta["Ni"]
    ny = proj_meta.get("Ny") or proj_meta["Nj"]
    vals = np.linspace(10.0, 50.0, nx * ny, dtype=np.float64)
    raw = gribx.encode_grib2_message(
        vals,
        {**proj_meta, "shortName": "t", "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    idx = gribx.GribIndex.from_bytes(raw)
    coords = idx.grid_coordinates(0)
    lats = np.asarray(coords["latitudes"]).ravel()
    lons = np.asarray(coords["longitudes"]).ravel()
    qlat = float(np.mean(lats)) + 0.1
    qlon = float(np.mean(lons)) - 0.1

    pts = gribx.nearest_points(idx, qlat, qlon, k=4)
    assert len(pts) == 4
    dists = np.array([_haversine_km(qlat, qlon, float(la), float(lo)) for la, lo in zip(lats, lons)])
    expected_top4 = list(np.argsort(dists, kind="stable")[:4])
    assert [p["index"] for p in pts] == expected_top4


def test_nearest_points_partial_decode_savings_and_external_lsm(tmp_path: Path) -> None:
    ni, nj = 180, 91  # 16,380 grid points
    meta = _make_reg_ll_meta(ni, nj)
    vals = np.linspace(220.0, 315.0, ni * nj, dtype=np.float64)

    for packing, expect_sliced in (("simple", True), ("ieee", True), ("ccsds", False)):
        raw = gribx.encode_grib2_message(
            vals,
            {**meta, "shortName": "t", "dataDate": 20240701, "dataTime": 0},
            packing=packing,
            bits_per_value=16,
        )
        pts, stats = gribx.nearest_points(raw, 37.5, -122.4, k=4, return_stats=True)
        assert len(pts) == 4
        assert stats["total_points"] == ni * nj
        assert stats["decoded_points"] <= 4
        assert stats["used_sliced_payload"] is expect_sliced
        if expect_sliced:
            assert 0 < stats["sliced_bytes"] <= 32

    # External LSM GRIB file constraining nearest point to a specific index
    lsm_arr = np.zeros(ni * nj, dtype=np.float64)
    target_idx = 20 * ni + 45
    lsm_arr[target_idx] = 1.0
    lsm_path = tmp_path / "lsm.grib2"
    lsm_path.write_bytes(
        gribx.encode_grib2_message(
            lsm_arr,
            {**meta, "shortName": "lsm", "dataDate": 20240701, "dataTime": 0},
            packing="simple",
            bits_per_value=8,
        )
    )
    field_raw = gribx.encode_grib2_message(
        vals,
        {**meta, "shortName": "t", "dataDate": 20240701, "dataTime": 0},
        packing="simple",
        bits_per_value=16,
    )
    pts_ext = gribx.nearest_points(field_raw, -60.0, 300.0, k=1, lsm=lsm_path)
    assert len(pts_ext) == 1
    assert pts_ext[0]["index"] == target_idx


def test_lazy_api_and_cli_lightweight_imports(tmp_path: Path) -> None:
    sample = tmp_path / "sample.grib2"
    _make_sample_bundle(sample)

    # 1. import gribx + gribx.nearest_points must not import numpy/xarray/pandas
    code = f"""
import sys
import gribx
assert "nearest_points" in gribx.__all__
pts = gribx.nearest_points({str(sample)!r}, 25.0, -110.0, k=2)
assert len(pts) == 2
heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy modules imported: {{heavy}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, proc.stderr

    # 2. CLI `nearest` and `count` must not import numpy/xarray/pandas
    for cli_args in (
        ["count", str(sample), "-w", "shortName=t", "--json"],
        [
            "nearest",
            str(sample),
            "--lat",
            "25.0",
            "--lon",
            "-110.0",
            "-k",
            "2",
            "-w",
            "shortName=t",
            "--json",
        ],
    ):
        probe = (
            "import runpy, sys; "
            f"sys.argv = ['gribx.cli', *{cli_args!r}]; "
            "runpy.run_module('gribx.cli', run_name='__main__')"
        )
        # Verify separately with sys.modules check after main()
        probe2 = (
            "import sys; from gribx.cli import main; "
            f"rc = main({cli_args!r}); assert rc == 0; "
            "heavy = sorted({'numpy', 'xarray', 'pandas'} & set(sys.modules)); "
            "assert not heavy, f'CLI imported heavy deps: {heavy}'"
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-c", probe2],
            capture_output=True,
            text=True,
            timeout=30,
            env=_subproc_env(),
        )
        assert p2.returncode == 0, f"{probe}\n{p2.stderr}"


def test_cli_subcommands_nearest_count_set_getdata_stats_tonetcdf(tmp_path: Path) -> None:
    sample = tmp_path / "bundle.grib2"
    _make_sample_bundle(sample)

    # 1. count (text + -w key=value + --json + atomic -o)
    c_plain = _run_cli("count", str(sample))
    assert c_plain.stdout.strip() == "4"

    c_filtered = _run_cli("count", str(sample), "-w", "shortName=t,level=500", "--json")
    c_payload = json.loads(c_filtered.stdout)
    assert c_payload["count"] == 1

    c_out = tmp_path / "count.json"
    _run_cli("count", str(sample), str(sample), "-w", "shortName=z", "--json", "-o", str(c_out))
    assert json.loads(c_out.read_text(encoding="utf-8"))["count"] == 4
    assert not list(tmp_path.glob("*.tmp.*"))

    # 2. nearest (--lat/--lon, -k, -w key=value, --json, atomic -o)
    near_out = tmp_path / "nearest.json"
    _run_cli(
        "nearest",
        str(sample),
        "--lat",
        "12.3",
        "--lon",
        "-45.6",
        "-k",
        "4",
        "-w",
        "shortName=z,level=850",
        "--json",
        "-o",
        str(near_out),
    )
    near_data = json.loads(near_out.read_text(encoding="utf-8"))
    assert len(near_data) == 1
    assert near_data[0]["shortName"] == "z"
    assert near_data[0]["level"] == 850
    assert len(near_data[0]["points"]) == 4
    assert near_data[0]["decode_stats"]["used_sliced_payload"] is True
    assert not list(tmp_path.glob("*.tmp.*"))

    # 3. set (wrapping key_overrides: tablesVersion, typeOfProcessedData, stepType, stepRange, perturbationNumber)
    set_out = tmp_path / "updated.grib2"
    set_proc = _run_cli(
        "set",
        str(sample),
        "-o",
        str(set_out),
        "-w",
        "shortName=t,level=500",
        "-s",
        "tablesVersion=34,typeOfProcessedData=pf,stepType=accum,stepRange=6-12,perturbationNumber=7,totalNumber=50",
        "--json",
    )
    set_rep = json.loads(set_proc.stdout)
    assert set_rep["total_messages"] == 4
    assert set_rep["modified_messages"] == 1
    assert set_rep["written_messages"] == 4
    assert not list(tmp_path.glob("*.tmp.*"))

    idx_set = gribx.GribIndex.open(str(set_out))
    metas = idx_set.metadata()
    assert len(metas) == 4
    t500 = [m for m in metas if m["shortName"] == "t" and m["level"] == 500][0]
    assert t500["tablesVersion"] == 34
    assert t500["typeOfProcessedData"] == "pf"
    assert t500["stepType"] == "accum"
    assert t500["startStep"] == 6
    assert t500["endStep"] == 12
    assert t500["number"] == 7
    assert t500["totalNumber"] == 50
    # Unmatched messages copied untouched
    z850 = [m for m in metas if m["shortName"] == "z" and m["level"] == 850][0]
    assert z850["stepType"] == "instant"

    # 4. get-data (-w key=value, --skip-missing, --json, atomic -o)
    gd_out = tmp_path / "getdata.json"
    _run_cli(
        "get-data",
        str(sample),
        "-w",
        "shortName=t,level=500",
        "--skip-missing",
        "--json",
        "-o",
        str(gd_out),
    )
    gd_data = json.loads(gd_out.read_text(encoding="utf-8"))
    assert len(gd_data) == 1
    assert len(gd_data[0]["points"]) == 36 * 19 - 1

    # 5. stats (-w key=value, --json, atomic -o)
    st_out = tmp_path / "stats.json"
    _run_cli("stats", str(sample), "-w", "shortName=t", "--json", "-o", str(st_out))
    st_data = json.loads(st_out.read_text(encoding="utf-8"))
    assert len(st_data) == 2
    assert st_data[0]["nan_count"] == 1
    assert st_data[1]["nan_count"] == 0
    assert st_data[1]["min"] < st_data[1]["mean"] < st_data[1]["max"]

    # 6. to-netcdf (when xarray + netcdf backend available)
    has_nc = any(
        __import__("importlib.util").util.find_spec(m) is not None
        for m in ("netcdfrust", "netCDF4", "h5netcdf", "scipy")
    )
    if has_nc:
        nc_out = tmp_path / "out.nc"
        nc_proc = _run_cli(
            "to-netcdf",
            str(sample),
            "-w",
            "shortName=z",
            "-o",
            str(nc_out),
            "--json",
        )
        nc_rep = json.loads(nc_proc.stdout)
        assert nc_rep["variables"] == ["z"]
        assert nc_out.exists()
        assert not list(tmp_path.glob("*.tmp.*"))
        ds_nc = xr.open_dataset(nc_out)
        ds_grb = xr.open_dataset(
            sample, engine="gribx", backend_kwargs={"filter_by_keys": {"shortName": "z"}}
        )
        try:
            np.testing.assert_allclose(ds_nc["z"].values, ds_grb["z"].values, rtol=0.0, atol=0.0)
        finally:
            ds_nc.close()
            ds_grb.close()
