"""Tests for opt-in persistent directory catalog (GribCatalog) & CLI."""

from __future__ import annotations

import json
import os
import sqlite3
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


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "gribx.cli", *cli_args],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"CLI failed rc={proc.returncode}: {cli_args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _grid_meta(ni: int = 8, nj: int = 5) -> dict[str, Any]:
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 35.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }


def _make_field_values(seed: float, ni: int = 8, nj: int = 5) -> np.ndarray:
    jj, ii = np.meshgrid(np.arange(nj, dtype=np.float64), np.arange(ni, dtype=np.float64), indexing="ij")
    return np.round(seed + 0.5 * jj + 0.25 * ii, 2).ravel()


def _encode_msg(
    *,
    short_name: str,
    date: int,
    time: int = 0,
    step: int = 0,
    type_of_level: str = "isobaricInhPa",
    level: float = 500.0,
    seed: float = 270.0,
    packing: str = "simple",
    ni: int = 8,
    nj: int = 5,
) -> bytes:
    vals = _make_field_values(seed, ni=ni, nj=nj)
    return gribx.encode_grib2_message(
        vals,
        {
            **_grid_meta(ni, nj),
            "shortName": short_name,
            "typeOfLevel": type_of_level,
            "level": level,
            "dataDate": date,
            "dataTime": time,
            "forecastTime": step,
        },
        packing=packing,
        bits_per_value=16,
    )


def _create_corpus(root: Path) -> dict[str, Path]:
    sub_a = root / "2024_02"
    sub_b = root / "2024_03"
    sub_a.mkdir(parents=True, exist_ok=True)
    sub_b.mkdir(parents=True, exist_ok=True)

    f_feb28 = sub_a / "day_20240228.grib2"
    f_feb29 = sub_a / "day_20240229.grib2"
    f_mar01 = sub_b / "day_20240301.grib2"
    f_mar02 = sub_b / "day_20240302.grib2"
    f_sfc = root / "surface.grib2"

    for path, date, base in (
        (f_feb28, 20240228, 260.0),
        (f_feb29, 20240229, 265.0),
        (f_mar01, 20240301, 270.0),
        (f_mar02, 20240302, 275.0),
    ):
        chunks = []
        for idx, (sn, lvl, step, t) in enumerate(
            [
                ("t", 500, 0, 0),
                ("t", 500, 6, 1200),
                ("t", 850, 6, 1200),
                ("u", 500, 12, 1200),
            ]
        ):
            chunks.append(
                _encode_msg(
                    short_name=sn,
                    date=date,
                    time=t,
                    step=step,
                    level=lvl,
                    seed=base + idx * 10.0,
                )
            )
        path.write_bytes(b"".join(chunks))

    f_sfc.write_bytes(
        _encode_msg(
            short_name="sp",
            date=20240229,
            time=1200,
            step=0,
            type_of_level="surface",
            level=0.0,
            seed=1010.0,
        )
    )
    return {
        "feb28": f_feb28,
        "feb29": f_feb29,
        "mar01": f_mar01,
        "mar02": f_mar02,
        "sfc": f_sfc,
    }


def test_opt_in_and_lazy_import_without_numpy(tmp_path: Path) -> None:
    f = tmp_path / "sample.grib2"
    f.write_bytes(_encode_msg(short_name="t", date=20240701))

    # Standard paths must never implicitly create catalog or sidecar files.
    idx = gribx.GribIndex.open(str(f))
    assert len(idx) == 1
    ds = gribx.open_dataset(str(f))
    assert "t" in ds
    assert list(tmp_path.iterdir()) == [f]

    # Importing gribx / gribx.catalog / gribx.cli must not import numpy/xarray/pandas.
    code = """
import sys
import gribx
import gribx.catalog
import gribx.cli
assert not ({"numpy", "xarray", "pandas"} & set(sys.modules))
assert "GribCatalog" in gribx.__all__
assert gribx.GribCatalog is gribx.catalog.GribCatalog
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=15,
        env=_subproc_env(),
        check=True,
    )


def test_rust_scanner_compact_tuples_wal_and_btree_indexes(tmp_path: Path) -> None:
    corpus = _create_corpus(tmp_path / "data")
    # Verify low-level Rust scanner returns compact tuples (not per-message dicts).
    batches = gribx._gribx_rs.scan_catalog_files([str(corpus["feb28"]), str(corpus["sfc"])])
    assert len(batches) == 2
    fpath, mtime_ns, fsize, skipped, rows = batches[0]
    assert fpath == str(corpus["feb28"].resolve()) or os.path.abspath(fpath) == os.path.abspath(
        corpus["feb28"]
    )
    assert isinstance(mtime_ns, int)
    assert fsize == corpus["feb28"].stat().st_size
    assert skipped == ()
    assert len(rows) == 4
    assert isinstance(rows[0], tuple)
    assert len(rows[0]) == 40

    db_path = tmp_path / "catalog.sqlite"
    with gribx.GribCatalog.build(tmp_path / "data", db_path) as cat:
        stats = cat.stats()
        assert stats["total_files"] == 5
        assert stats["total_messages"] == 17

        # Verify SQLite WAL mode & B-tree index usage
        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert mode.lower() == "wal"
        finally:
            conn.close()

        plan_sn = cat.explain_query_plan(shortName="t")
        assert any("idx_messages_short_name" in p for p in plan_sn), plan_sn

        plan_dt = cat.explain_query_plan(date="20240228/to/20240301")
        assert any("idx_messages_date_time" in p for p in plan_dt), plan_dt

        plan_lvl = cat.explain_query_plan(levtype="pl", level=500)
        assert any("idx_messages_level" in p for p in plan_lvl), plan_lvl


def test_mars_predicate_pushdown_fieldlist_and_xarray(tmp_path: Path) -> None:
    data_dir = tmp_path / "grib_dir"
    corpus = _create_corpus(data_dir)
    db_path = tmp_path / "cat.sqlite"

    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        # 1. MARS date range (including leap day 20240229), step range, levelist, param, levtype
        rows = cat.query_rows(
            date="20240228/to/20240302/by/2",
            step="0/to/12/by/6",
            levtype="pl",
            levelist="500/850",
            param="t/131",
        )
        assert {r["dataDate"] for r in rows} == {20240228, 20240301}
        assert {r["shortName"] for r in rows} == {"t", "u"}
        assert len(rows) == 8

        # 2. Query by md5GridSection & gridType
        md5_val = rows[0]["md5GridSection"]
        assert cat.count(gridType="regular_ll", md5GridSection=md5_val) == 17

        # 3. Boolean where expression & tuple list
        expr_rows = cat.query_rows(
            where="shortName == 't' && level <= 500 && dataDate >= 20240229 && step == 6"
        )
        assert len(expr_rows) == 3
        assert {r["dataDate"] for r in expr_rows} == {20240229, 20240301, 20240302}

        tup_rows = cat.query_rows(where=[("shortName", "==", "sp"), ("levtype", "==", "sfc")])
        assert len(tup_rows) == 1
        assert tup_rows[0]["paramId"] == 134

        # 4. Lazy FieldList & multi-file xarray conversion
        fl = cat.select(where="param=t,levtype=pl,level=500/850,date=20240228/to/20240301,step=6")
        assert isinstance(fl, gribx.FieldList)
        assert len(fl) == 6  # 3 dates x 2 levels
        np.testing.assert_allclose(fl[0].to_numpy().ravel(), _make_field_values(270.0), atol=1e-2)

        ds = fl.to_xarray()
        assert "t" in ds
        assert ds["t"].shape == (3, 2, 5, 8)
        assert set(ds["isobaricInhPa"].to_numpy().tolist()) == {500.0, 850.0}

        # Convenience GribCatalog.open_dataset
        ds2 = cat.open_dataset(shortName="t", levtype="pl", level="500/850", date="20240229", step=6)
        assert ds2["t"].shape == (2, 5, 8)
        np.testing.assert_allclose(
            ds2["t"].sel(isobaricInhPa=500).to_numpy().ravel(), _make_field_values(275.0), atol=1e-2
        )

        # Invalid calendar date / stride 0 raise ValueError
        with pytest.raises(ValueError, match="calendar"):
            cat.query_rows(date="20230229/to/20230301")
        with pytest.raises(ValueError, match="zero"):
            cat.query_rows(step="0/to/12/by/0")

    # 5. Unrelated files are NEVER touched when querying matched files!
    # Remove feb28, mar01, mar02, and sfc AFTER building catalog, then query ONLY feb29:
    for key in ("feb28", "mar01", "mar02", "sfc"):
        corpus[key].unlink()
    with gribx.GribCatalog.open(db_path, readonly=True) as ro_cat:
        fl_feb29 = ro_cat.query(date=20240229, shortName="t", step=6, level=500)
        assert len(fl_feb29) == 1
        np.testing.assert_allclose(fl_feb29[0].to_numpy().ravel(), _make_field_values(275.0), atol=1e-2)


def test_incremental_update_skip_rescan_and_prune(tmp_path: Path) -> None:
    data_dir = tmp_path / "inc_data"
    corpus = _create_corpus(data_dir)
    db_path = tmp_path / "inc.sqlite"

    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        # Unchanged re-update skips every file (0 scanned)
        rep0 = cat.update(data_dir)
        assert rep0["scanned"] == 0
        assert rep0["skipped"] == 5
        assert rep0["pruned"] == 0
        assert rep0["total_messages"] == 17

        # Modify one file, add one file, delete one file
        new_msg = _encode_msg(short_name="t", date=20240303, level=500, step=0, seed=280.0)
        (data_dir / "day_20240303.grib2").write_bytes(new_msg)
        corpus["sfc"].write_bytes(
            corpus["sfc"].read_bytes()
            + _encode_msg(
                short_name="2t", date=20240229, type_of_level="heightAboveGround", level=2.0, seed=295.0
            )
        )
        # Bump mtime explicitly to guarantee mtime_ns differs even on coarse clocks
        st = corpus["sfc"].stat()
        os.utime(corpus["sfc"], ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        corpus["mar02"].unlink()

        rep1 = cat.update(data_dir)
        assert rep1["scanned"] == 2  # modified sfc + new mar03
        assert rep1["skipped"] == 3  # feb28, feb29, mar01 untouched
        assert rep1["pruned"] == 1  # mar02 deleted
        assert rep1["total_files"] == 5
        # 17 - 4 (mar02) + 1 (mar03) + 1 (extra sfc msg) = 15
        assert rep1["total_messages"] == 15
        assert cat.count(date=20240302) == 0
        assert cat.count(date=20240303) == 1
        assert cat.count(shortName="2t") == 1


def test_multifield_submessage_and_jump_info_decode_ranges(tmp_path: Path) -> None:
    data_dir = tmp_path / "mf_jump"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Bundled multi-field GRIB2 message (sub_index 0 = t, sub_index 1 = u)
    m_t = _encode_msg(short_name="t", date=20240701, level=500, seed=250.0)
    m_u = _encode_msg(short_name="u", date=20240701, level=500, seed=12.0)
    bundled = gribx.bundle_grib2_messages([m_t, m_u])
    f_multi = data_dir / "bundled.grib2"
    f_multi.write_bytes(bundled)

    # 2. CCSDS file for JumpInfo persistence + direct partial range decode
    ccsds_vals = np.linspace(260.0, 290.0, 40, dtype=np.float64)
    m_ccsds = gribx.encode_grib2_message(
        ccsds_vals,
        {
            **_grid_meta(8, 5),
            "shortName": "z",
            "typeOfLevel": "isobaricInhPa",
            "level": 500,
            "dataDate": 20240702,
            "dataTime": 0,
            "step": 6,
        },
        packing="ccsds",
        bits_per_value=16,
    )
    f_ccsds = data_dir / "ccsds.grib2"
    f_ccsds.write_bytes(m_ccsds)

    db_path = tmp_path / "jump_cat.sqlite"
    with gribx.GribCatalog.build(data_dir, db_path, include_jump_info=True) as cat:
        assert cat.stats()["jump_info_count"] >= 1

        # Select ONLY sub_index=1 from the multi-field GRIB2 message
        fl_u = cat.query(shortName="u")
        assert len(fl_u) == 1
        assert fl_u[0].sub_index == 1
        np.testing.assert_allclose(fl_u[0].to_numpy().ravel(), _make_field_values(12.0), atol=1e-2)
        ds_u = fl_u.to_xarray()
        assert list(ds_u.data_vars) == ["u"]

        # Verify JumpInfo was persisted and direct offset range decode works
        z_rows = cat.query_rows(shortName="z")
        assert len(z_rows) == 1
        assert z_rows[0]["jump_info_json"] is not None
        partial_arr, jstats = cat.decode_ranges(z_rows[0], [(0, 4), (20, 5)], dtype="float64")
        expected = np.concatenate([ccsds_vals[0:4], ccsds_vals[20:25]])
        np.testing.assert_allclose(partial_arr, expected, atol=1e-2)
        assert jstats.bytes_read > 0


def test_cli_catalog_build_update_ls_query(tmp_path: Path) -> None:
    data_dir = tmp_path / "cli_data"
    corpus = _create_corpus(data_dir)
    db_path = tmp_path / "cli_cat.sqlite"

    # 1. build
    res_build = _run_cli("catalog", "build", str(data_dir), "-d", str(db_path), "--jump-info", "--json")
    b_stats = json.loads(res_build.stdout)
    assert b_stats["total_files"] == 5
    assert b_stats["total_messages"] == 17

    # 2. ls (--files and filtered messages)
    res_files = _run_cli("catalog", "ls", str(db_path), "--files", "--json")
    files_json = json.loads(res_files.stdout)
    assert len(files_files := files_json) == 5
    assert sum(f["message_count"] for f in files_files) == 17

    res_ls = _run_cli("catalog", "ls", str(db_path), "-w", "shortName=t,level=500", "--json")
    ls_rows = json.loads(res_ls.stdout)
    assert len(ls_rows) == 8

    # 3. query (--count, --json, and GRIB export -o)
    res_cnt = _run_cli(
        "catalog", "query", str(db_path), "-w", "date=20240228/to/20240229,param=t", "--count", "--json"
    )
    assert json.loads(res_cnt.stdout)["count"] == 6

    out_grib = tmp_path / "subset.grib2"
    _run_cli("catalog", "query", str(db_path), "-w", "levtype=sfc", "-o", str(out_grib))
    assert out_grib.is_file()
    assert gribx.check_grib(out_grib, strict=True)["valid"] is True
    assert len(gribx.inspect_grib(out_grib)) == 1

    # 4. update after deleting one file
    corpus["mar02"].unlink()
    res_upd = _run_cli("catalog", "update", str(db_path), "--json")
    u_rep = json.loads(res_upd.stdout)
    assert u_rep["pruned"] == 1
    assert u_rep["skipped"] == 4
    assert u_rep["total_messages"] == 13
