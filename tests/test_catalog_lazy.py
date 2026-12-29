"""Tests for truly lazy zero-pread GribCatalog.query() and archive containers."""

from __future__ import annotations

import gzip
import io
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx

sys.dont_write_bytecode = True

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
_ZSTD_SEEKABLE_MAGIC = 0x184D2A5E


def _assert_bit_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)
    finite = np.isfinite(expected)
    if np.any(finite):
        assert float(np.max(np.abs(actual[finite] - expected[finite]))) == 0.0


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if _REPO_SRC.is_dir():
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_REPO_SRC}{os.pathsep}{existing}" if existing else str(_REPO_SRC)
    return env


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
    edition: int = 2,
    ni: int = 8,
    nj: int = 5,
) -> bytes:
    vals = _make_field_values(seed, ni=ni, nj=nj)
    meta = {
        **_grid_meta(ni, nj),
        "shortName": short_name,
        "typeOfLevel": type_of_level,
        "level": level,
        "dataDate": date,
        "dataTime": time,
        "startStep": step,
        "endStep": step,
    }
    if edition == 1:
        return gribx.encode_grib1_message(vals, meta, bits_per_value=16)
    return gribx.encode_grib2_message(vals, meta, packing=packing, bits_per_value=16)


def _compress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd as py_zstd

        return py_zstd.compress(data)
    except ImportError:
        zstd_bin = shutil.which("zstd")
        if zstd_bin is None:
            pytest.skip("neither Python compression.zstd nor zstd CLI is available")
        proc = subprocess.run(
            [zstd_bin, "-q", "-c", "-"],
            input=data,
            capture_output=True,
            check=True,
        )
        return proc.stdout


def _create_corpus(root: Path) -> dict[str, Path]:
    sub_a = root / "2024_02"
    sub_b = root / "2024_03"
    sub_a.mkdir(parents=True, exist_ok=True)
    sub_b.mkdir(parents=True, exist_ok=True)

    f_feb28 = sub_a / "day_20240228.grib2"
    f_feb29 = sub_a / "day_20240229.grib2"
    f_mar01 = sub_b / "day_20240301.grib2"
    f_mar02 = sub_b / "day_20240302.grib2"
    f_sfc = root / "surface.grib"

    for path, date, base in (
        (f_feb28, 20240228, 260.0),
        (f_feb29, 20240229, 265.0),
        (f_mar01, 20240301, 270.0),
        (f_mar02, 20240302, 275.0),
    ):
        chunks = [
            _encode_msg(short_name=sn, date=date, time=t, step=step, level=lvl, seed=base + idx * 10.0)
            for idx, (sn, lvl, step, t) in enumerate(
                [
                    ("t", 500, 0, 0),
                    ("t", 500, 6, 1200),
                    ("t", 850, 6, 1200),
                    ("u", 500, 12, 1200),
                ]
            )
        ]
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
            edition=1,
        )
    )
    return {
        "feb28": f_feb28,
        "feb29": f_feb29,
        "mar01": f_mar01,
        "mar02": f_mar02,
        "sfc": f_sfc,
    }


def test_query_zero_open_catalog_sources_and_narrowed_materialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "corpus"
    corpus = _create_corpus(data_dir)
    db_path = tmp_path / "catalog.sqlite"

    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        open_calls: list[tuple[list[tuple[str, list[tuple[int, int, int]]]], dict[str, Any]]] = []
        orig_open = gribx._gribx_rs.open_catalog_sources

        def spy_open(file_requests, **kwargs):
            copied = [(str(fp), list(reqs)) for fp, reqs in file_requests]
            open_calls.append((copied, dict(kwargs)))
            return orig_open(file_requests, **kwargs)

        monkeypatch.setattr(gribx._gribx_rs, "open_catalog_sources", spy_open)

        # 1. query() and all metadata/collection operations must invoke open_catalog_sources 0 times!
        fl = cat.query(shortName="t")
        assert len(fl) == 12
        assert open_calls == []

        f0 = fl[0]
        assert f0.shape == (5, 8)
        assert f0.sub_index == 0
        meta_full = f0.metadata()
        assert meta_full["shortName"] == "t"
        assert meta_full["level"] == 500
        assert f0.metadata("shortName", "level") == ("t", 500)
        assert f0["editionNumber"] == 2
        assert f0.get("missingKey", "fallback") == "fallback"
        assert "shortName" in f0
        assert "missingKey" not in f0

        sliced = fl[:2]
        assert len(sliced) == 2

        sub_sel = fl.sel(date=[20240229, 20240301], level=500, step=6)
        assert len(sub_sel) == 2
        assert fl.sel(levtype="pl", levelist=850).metadata("dataDate") == [
            20240228,
            20240229,
            20240301,
            20240302,
        ]
        assert fl.sel(levtype="isobaricInhPa", param="t", level=850).unique_values("date") == {
            "date": [20240228, 20240229, 20240301, 20240302]
        }

        ordered = fl.order_by("level", "date", ascending=[False, True])
        assert ordered[:4].metadata("level") == [850, 850, 850, 850]

        grouped = fl.group_by("level")
        assert set(grouped.keys()) == {500, 850}
        assert len(grouped[500]) == 8

        isel_sub = fl.isel(level=0)
        assert len(isel_sub) == 8
        assert fl.unique_values("level", "step") == {"level": [500, 850], "step": [0.0, 6.0]}
        batches = list(fl.batched(5))
        assert [len(b) for b in batches] == [5, 5, 2]
        assert open_calls == []

        # 2. Materializing sub_sel opens ONLY the narrowed 2 files & 1 message span each!
        arr = sub_sel.to_numpy(dtype="float64")
        assert arr.shape == (2, 5, 8)
        assert len(open_calls) == 1
        req_files = open_calls[0][0]
        assert {fp for fp, _ in req_files} == {
            str(corpus["feb29"].resolve()),
            str(corpus["mar01"].resolve()),
        }
        assert all(len(reqs) == 1 for _, reqs in req_files)

        # 3. Repeated materializations on sub_sel reuse cached handles (0 extra Rust calls)!
        arr2 = sub_sel.to_numpy(dtype="float64")
        np.testing.assert_allclose(arr2, arr, rtol=0.0, atol=0.0)
        _ = sub_sel[0].values
        _ = sub_sel[1].to_numpy()
        _ = sub_sel[0].raw_message_bytes()
        ds = sub_sel.to_xarray()
        try:
            assert "t" in ds
        finally:
            ds.close()
        dss = sub_sel.to_datasets()
        for d in dss:
            d.close()
        out_grib = tmp_path / "sub_sel.grib2"
        sub_sel.to_grib(out_grib)
        assert len(open_calls) == 1

        # 4. Materializing a different slice from the parent fl opens ONLY the missing span(s)!
        other = fl.sel(date=20240228, level=850)
        assert len(other) == 1
        _ = other.to_numpy()
        assert len(open_calls) == 2
        assert open_calls[1][0][0][0] == str(corpus["feb28"].resolve())
        assert len(open_calls[1][0][0][1]) == 1

        # 5. Unrelated files deleted AFTER query() do not break narrowing or materializing surviving file!
        fl_all = cat.query()
        assert len(fl_all) == 17
        assert len(open_calls) == 2

    for k in ("feb28", "mar01", "mar02", "sfc"):
        corpus[k].unlink()

    with gribx.GribCatalog.open(db_path, readonly=True) as ro_cat:
        fl_ro = ro_cat.query()
        surviving = fl_ro.sel(date=20240229, shortName="t", level=500, step=6)
        assert len(surviving) == 1
        vals = surviving.to_numpy(dtype="float64")
        assert vals.shape == (1, 5, 8)


def test_lazy_catalog_query_does_not_import_numpy_or_xarray(tmp_path: Path) -> None:
    data_dir = tmp_path / "lazy_imp"
    _create_corpus(data_dir)
    db_path = tmp_path / "lazy_imp.sqlite"
    gribx.GribCatalog.build(data_dir, db_path).close()

    code = f"""
import sys
import gribx

cat = gribx.GribCatalog.open({str(db_path)!r}, readonly=True)
fl = cat.query(shortName="t")
assert len(fl) == 12
sub = fl.sel(level=500).order_by("date", "step")
assert len(sub) == 8
assert sub.unique_values("level") == {{"level": [500]}}
assert len(sub.metadata("shortName", "level")) == 8
assert sub[0].metadata("shortName") == "t"
assert len(list(sub.batched(3))) == 3
cat.close()

heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy modules imported unexpectedly: {{heavy}}"
print("CATALOG_LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CATALOG_LAZY_OK" in proc.stdout


def test_bit_exact_xarray_datasets_grib_and_multifield_parity(tmp_path: Path) -> None:
    data_dir = tmp_path / "parity"
    corpus = _create_corpus(data_dir)

    # Also add a bundled multi-field GRIB2 message
    m_t = _encode_msg(short_name="t", date=20240305, level=700, seed=255.0)
    m_u = _encode_msg(short_name="u", date=20240305, level=700, seed=15.0)
    f_bundled = data_dir / "bundled.grib2"
    f_bundled.write_bytes(gribx.bundle_grib2_messages([m_t, m_u]))

    db_path = tmp_path / "parity.sqlite"
    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        # 1. Single-file reuse path vs gribx.open_dataset
        fl_one = cat.query(file=str(corpus["feb29"].resolve()), shortName="t")
        ds_cat_fl = fl_one.to_xarray(backend_kwargs={"values_dtype": np.float64})
        ds_open = cat.open_dataset(
            file=str(corpus["feb29"].resolve()), shortName="t", values_dtype=np.float64
        )
        ds_ref = gribx.open_dataset(
            corpus["feb29"],
            filter_by_keys={"shortName": "t"},
            backend_kwargs={"values_dtype": np.float64},
        )
        try:
            _assert_bit_exact(ds_cat_fl["t"].values, ds_ref["t"].values)
            _assert_bit_exact(ds_open["t"].values, ds_ref["t"].values)
        finally:
            ds_cat_fl.close()
            ds_open.close()
            ds_ref.close()

        # 2. Multi-file query -> to_xarray & cat.open_dataset parity
        fl_multi = cat.query(shortName="t", levtype="pl", level=500, step=6)
        ds_multi = fl_multi.to_xarray(backend_kwargs={"values_dtype": np.float64})
        ds_cat_open = cat.open_dataset(
            shortName="t", levtype="pl", level=500, step=6, values_dtype=np.float64
        )
        ref_multi = gribx.open_dataset(
            b"".join(
                p.read_bytes() for p in (corpus["feb28"], corpus["feb29"], corpus["mar01"], corpus["mar02"])
            ),
            filter_by_keys={"shortName": "t", "level": 500, "step": 6},
            backend_kwargs={"values_dtype": np.float64},
        )
        try:
            _assert_bit_exact(ds_multi["t"].values, ref_multi["t"].values)
            _assert_bit_exact(ds_cat_open["t"].values, ref_multi["t"].values)
        finally:
            ds_multi.close()
            ds_cat_open.close()
            ref_multi.close()

        # 3. Heterogeneous GRIB1 + GRIB2 -> to_datasets() and open_datasets() parity
        fl_all = cat.query()
        dss_fl = fl_all.to_datasets(backend_kwargs={"values_dtype": np.float64})
        dss_cat = cat.open_datasets(values_dtype=np.float64)
        assert len(dss_fl) == len(dss_cat) >= 2
        for d1, d2 in zip(dss_fl, dss_cat):
            assert set(d1.data_vars) == set(d2.data_vars)
            for v in d1.data_vars:
                _assert_bit_exact(d1[v].values, d2[v].values)
            d1.close()
            d2.close()

        # 4. Bundled sub_index=1 extraction, grid_spec, latlons, and to_grib roundtrip
        fl_u = cat.query(date=20240305, shortName="u")
        assert len(fl_u) == 1
        assert fl_u[0].sub_index == 1
        assert fl_u[0].grid_spec()["grid_type"] == "regular_ll"
        lats, lons = fl_u[0].latlons()
        assert lats.shape == (5, 8) and lons.shape == (5, 8)
        out_u = tmp_path / "sub_u.grib2"
        fl_u.to_grib(out_u)
        reopened = gribx.open_fieldlist(out_u)
        assert len(reopened) == 1
        _assert_bit_exact(reopened.to_numpy(dtype="float64"), fl_u.to_numpy(dtype="float64"))

        # 5. Query by file list & where="file == '...'" (paths containing '/')
        fl_by_files = cat.query(
            file=[str(corpus["feb28"].resolve()), str(corpus["feb29"].resolve())], shortName="u"
        )
        assert len(fl_by_files) == 2
        fl_where_file = cat.query(where=f"file == {str(corpus['feb29'].resolve())!r} && shortName == 'u'")
        assert len(fl_where_file) == 1

        # 6. Heterogeneous edition conversion via to_grib(edition=2)
        out_ed2 = tmp_path / "unified_ed2.grib2"
        cat.query(date=20240229, step=0).to_grib(out_ed2, edition=2)
        fl_ed2 = gribx.open_fieldlist(out_ed2)
        assert set(fl_ed2.metadata("edition")) == {2}
        assert len(fl_ed2) == 2
        _assert_bit_exact(
            fl_ed2.order_by("level").to_numpy(dtype="float64"),
            cat.query(date=20240229, step=0).order_by("level").to_numpy(dtype="float64"),
        )


def test_catalog_archive_containers_build_update_query_decode_and_ranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arch_dir = tmp_path / "archives"
    arch_dir.mkdir(parents=True, exist_ok=True)

    m1 = _encode_msg(short_name="t", date=20240701, level=500, step=0, seed=260.0)
    m2 = _encode_msg(short_name="t", date=20240701, level=850, step=6, seed=275.0)
    m3 = _encode_msg(short_name="u", date=20240702, level=500, step=6, seed=14.0)
    m4 = _encode_msg(short_name="z", date=20240703, level=500, step=12, seed=5400.0, packing="ccsds")

    # 1. .zip with sidecar + mixed STORE / DEFLATE + multi-member
    zip_path = arch_dir / "part_a.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("README.txt", b"non-grib sidecar", compress_type=zipfile.ZIP_STORED)
        zf.writestr("m1.grib2", m1, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("m2.grib2", m2, compress_type=zipfile.ZIP_STORED)

    # 2. .grib.gz (multi-member concatenated gzip)
    gz_path = arch_dir / "part_b.grib.gz"
    gz_path.write_bytes(gzip.compress(m3) + gzip.compress(m1))

    # 3. .grib.zst (including seekable skippable frame + CCSDS message for JumpInfo)
    skippable = struct.pack("<II", _ZSTD_SEEKABLE_MAGIC, 4) + b"stub"
    zst_path = arch_dir / "part_c.grib.zst"
    zst_path.write_bytes(skippable + _compress_zstd(m4))

    # 4. .tar and .tar.gz and .tar.zst and .grib2.gz and .grib2.zst
    tar_path = arch_dir / "part_d.tar"
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="d.grib2")
        info.size = len(m2)
        tf.addfile(info, io.BytesIO(m2))

    tgz_path = arch_dir / "part_e.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        info = tarfile.TarInfo(name="e.grib2")
        info.size = len(m3)
        tf.addfile(info, io.BytesIO(m3))

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        info = tarfile.TarInfo(name="f.grib2")
        info.size = len(m1)
        tf.addfile(info, io.BytesIO(m1))
    tzst_path = arch_dir / "part_f.tzst"
    tzst_path.write_bytes(_compress_zstd(tar_buf.getvalue()))

    g2gz_path = arch_dir / "part_g.grib2.gz"
    g2gz_path.write_bytes(gzip.compress(m4))

    g2zst_path = arch_dir / "part_h.grib2.zst"
    g2zst_path.write_bytes(_compress_zstd(m2))

    # Plain file as well
    plain_path = arch_dir / "plain.grib2"
    plain_path.write_bytes(m1)

    # Test include_archives=False ignores containers and persists across update()
    db_no_arch = tmp_path / "no_arch.sqlite"
    with gribx.GribCatalog.build(arch_dir, db_no_arch, include_archives=False) as cat_plain:
        assert cat_plain.stats()["total_files"] == 1
        assert cat_plain.stats()["total_messages"] == 1
        rep_unchanged = cat_plain.update()
        assert rep_unchanged["total_files"] == 1
        assert rep_unchanged["skipped"] == 1

    # Full build with include_archives=True (default) + JumpInfo
    db_arch = tmp_path / "arch.sqlite"
    with gribx.GribCatalog.build(arch_dir, db_arch, include_jump_info=True) as cat:
        st = cat.stats()
        assert st["total_files"] == 9
        # zip(2) + gz(2) + zst(1) + tar(1) + tgz(1) + tzst(1) + g2gz(1) + g2zst(1) + plain(1) = 11
        assert st["total_messages"] == 11

        # Incremental update skips all 9 untouched archives
        rep0 = cat.update(arch_dir)
        assert rep0["scanned"] == 0
        assert rep0["skipped"] == 9

        # Modify zip archive and verify incremental rescan
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("m1.grib2", m1, compress_type=zipfile.ZIP_DEFLATED)
        st_zip = zip_path.stat()
        os.utime(zip_path, ns=(st_zip.st_atime_ns, st_zip.st_mtime_ns + 1_000_000_000))
        rep1 = cat.update(arch_dir)
        assert rep1["scanned"] == 1
        assert rep1["skipped"] == 8
        assert rep1["total_messages"] == 10

        # Lazy query on containers invokes open_catalog_sources 0 times until materialized
        open_calls: list[Any] = []
        orig_open = gribx._gribx_rs.open_catalog_sources

        def spy_open(file_requests, **kwargs):
            open_calls.append(list(file_requests))
            return orig_open(file_requests, **kwargs)

        monkeypatch.setattr(gribx._gribx_rs, "open_catalog_sources", spy_open)

        fl_zip = cat.query(file=str(zip_path.resolve()))
        fl_gz = cat.query(file=str(gz_path.resolve()))
        fl_zst = cat.query(file=str(zst_path.resolve()))
        assert len(fl_zip) == 1
        assert len(fl_gz) == 2
        assert len(fl_zst) == 1
        assert fl_gz.unique_values("shortName") == {"shortName": ["t", "u"]}
        assert open_calls == []

        # Bit-exact parity against GribIndex.open on each container
        for fl_container, cpath in ((fl_zip, zip_path), (fl_gz, gz_path), (fl_zst, zst_path)):
            ref_idx = gribx.GribIndex.open(str(cpath))
            ref_arr = ref_idx.decode_batch(list(range(len(ref_idx))), dtype="float64").reshape(
                len(ref_idx), 5, 8
            )
            got_arr = fl_container.to_numpy(dtype="float64")
            assert float(np.max(np.abs(got_arr - ref_arr))) == 0.0

        # xarray parity for multi-member .grib.gz
        ds_gz = cat.open_dataset(file=str(gz_path.resolve()), shortName="u", values_dtype=np.float64)
        ds_gz_ref = gribx.open_dataset(
            gz_path,
            filter_by_keys={"shortName": "u"},
            backend_kwargs={"values_dtype": np.float64},
        )
        try:
            assert float(np.max(np.abs(ds_gz["u"].values - ds_gz_ref["u"].values))) == 0.0
        finally:
            ds_gz.close()
            ds_gz_ref.close()

        # JumpInfo decode_ranges works cleanly on compressed .grib.zst & .grib2.gz containers too
        z_rows = cat.query_rows(file=str(zst_path.resolve()), shortName="z")
        assert len(z_rows) == 1
        assert z_rows[0]["jump_info_json"] is not None
        partial_arr, _ = cat.decode_ranges(z_rows[0], [(2, 5), (15, 6)], dtype="float64")
        ref_z = gribx.GribIndex.from_bytes(m4).decode_one(0, dtype="float64")
        expected_partial = np.concatenate([ref_z[2:7], ref_z[15:21]])
        assert float(np.max(np.abs(partial_arr - expected_partial))) == 0.0
