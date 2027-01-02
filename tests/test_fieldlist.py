"""Tests for Lazy FieldList / Field collection layer for heterogeneous GRIB workflows."""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = _REPO_ROOT / "src"


def _make_grid(ni: int = 8, nj: int = 5, *, lat0: float = 40.0, lon0: float = 0.0) -> dict[str, Any]:
    di = 360.0 / ni
    dj = 80.0 / max(nj - 1, 1)
    return {
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": lat0,
        "latitudeOfLastGridPointInDegrees": lat0 - dj * (nj - 1),
        "longitudeOfFirstGridPointInDegrees": lon0,
        "longitudeOfLastGridPointInDegrees": lon0 + di * (ni - 1),
        "iDirectionIncrementInDegrees": di,
        "jDirectionIncrementInDegrees": dj,
        "iScansNegatively": 0,
        "jScansPositively": 0,
        "jPointsAreConsecutive": 0,
        "alternativeRowScanning": 0,
    }


def _make_values(nj: int, ni: int, base: float) -> np.ndarray:
    jj, ii = np.meshgrid(
        np.arange(nj, dtype=np.float64),
        np.arange(ni, dtype=np.float64),
        indexing="ij",
    )
    return np.round(base + 0.5 * jj + 0.1 * ii, 2)


def _encode_heterogeneous_messages() -> list[tuple[dict[str, Any], np.ndarray, bytes]]:
    import gribx

    grid_main = _make_grid(8, 5)
    items: list[tuple[dict[str, Any], np.ndarray, bytes]] = []

    # 1. GRIB1 surface temperature (2t)
    v_g1_sfc = _make_values(5, 8, 285.0)
    m_g1_sfc = {
        **grid_main,
        "shortName": "2t",
        "paramId": 167,
        "typeOfLevel": "surface",
        "level": 0,
        "dataDate": 20240701,
        "dataTime": 0,
        "startStep": 0,
        "endStep": 0,
    }
    raw_g1_sfc = gribx.encode_grib1_message(v_g1_sfc.ravel(), m_g1_sfc, bits_per_value=16)
    items.append(({**m_g1_sfc, "edition": 1}, v_g1_sfc, raw_g1_sfc))

    # 2. GRIB1 isobaric temperature at 850 hPa
    v_g1_850 = _make_values(5, 8, 275.0)
    m_g1_850 = {
        **grid_main,
        "shortName": "t",
        "paramId": 130,
        "typeOfLevel": "isobaricInhPa",
        "level": 850,
        "dataDate": 20240701,
        "dataTime": 0,
        "startStep": 0,
        "endStep": 0,
    }
    raw_g1_850 = gribx.encode_grib1_message(v_g1_850.ravel(), m_g1_850, bits_per_value=16)
    items.append(({**m_g1_850, "edition": 1}, v_g1_850, raw_g1_850))

    # 3. GRIB2 isobaric t & z across levels (850, 500, 200) and steps (0, 6, 12)
    for step in (6, 0, 12):
        for level in (850, 200, 500):
            for sn, base in (("t", 220.0 + level * 0.05 + step), ("z", 5000.0 + level * 5.0 + step)):
                vals = _make_values(5, 8, base)
                meta = {
                    **grid_main,
                    "shortName": sn,
                    "typeOfLevel": "isobaricInhPa",
                    "level": level,
                    "dataDate": 20240702,
                    "dataTime": 1200,
                    "startStep": step,
                    "endStep": step,
                }
                raw = gribx.encode_grib2_message(vals.ravel(), meta, packing="simple", bits_per_value=16)
                items.append(({**meta, "edition": 2}, vals, raw))

    return items


def _build_bundled_grib2_bytes() -> tuple[bytes, list[np.ndarray]]:
    import gribx

    grid = _make_grid(6, 4)
    msgs: list[bytes] = []
    arrays: list[np.ndarray] = []
    for idx, (sn, lvl, base) in enumerate((("t", 850, 270.0), ("t", 500, 250.0), ("u", 500, 12.5))):
        arr = _make_values(4, 6, base + idx)
        arrays.append(arr)
        msgs.append(
            gribx.encode_grib2_message(
                arr.ravel(),
                {
                    **grid,
                    "shortName": sn,
                    "typeOfLevel": "isobaricInhPa",
                    "level": lvl,
                    "dataDate": 20240703,
                    "dataTime": 0,
                    "step": 0,
                },
                packing="simple",
                bits_per_value=16,
            )
        )
    return gribx.bundle_grib2_messages(msgs), arrays


def test_lazy_imports_and_zero_heavy_deps_during_metadata_ops(tmp_path: Path) -> None:
    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "hetero.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pythonpath_parts = [str(_REPO_SRC)]
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        pythonpath_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    out_copy = tmp_path / "copied.grib"
    code = f"""
import sys
import gribx

assert "gribx.fieldlist" not in sys.modules
assert not ({{"numpy", "xarray", "pandas"}} & set(sys.modules))

fl = gribx.open_fieldlist({str(grib_path)!r})
assert "gribx.fieldlist" in sys.modules
assert len(fl) == {len(items)}
sub = fl.sel(edition=2, shortName="t").order_by("level", "step")
assert len(sub) == 9
uv = sub.unique_values("level", "step")
assert uv == {{"level": [200, 500, 850], "step": [0.0, 6.0, 12.0]}}
metas = sub.metadata("shortName", "level", "step")
assert len(metas) == 9
sub.to_grib({str(out_copy)!r})

heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy deps imported during metadata/passthrough workflow: {{heavy}}"
print("LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LAZY_OK" in proc.stdout
    assert out_copy.is_file()


def test_zero_payload_decode_verified_with_spy_and_corrupt_section7(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "spy.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))

    decode_calls: list[tuple[str, Any]] = []
    orig_decode_one = gribx.GribIndex.decode_one
    orig_decode_batch = gribx.GribIndex.decode_batch

    def spy_decode_one(self, index, *args, **kwargs):
        decode_calls.append(("decode_one", index))
        return orig_decode_one(self, index, *args, **kwargs)

    def spy_decode_batch(self, indices, *args, **kwargs):
        decode_calls.append(("decode_batch", list(indices)))
        return orig_decode_batch(self, indices, *args, **kwargs)

    monkeypatch.setattr(gribx.GribIndex, "decode_one", spy_decode_one)
    monkeypatch.setattr(gribx.GribIndex, "decode_batch", spy_decode_batch)

    fl = gribx.open_fieldlist(grib_path)
    assert len(fl) == len(items)
    f0 = fl[0]
    _ = f0.shape
    _ = f0.metadata("shortName", "level")
    _ = f0.grid_spec()

    sub = fl.sel(edition=2, shortName="t").order_by("level", "step")
    _ = sub[1:5]
    _ = sub.isel(level=0)
    _ = sub.group_by("level")
    _ = sub.unique_values("level", "step")
    _ = sub.metadata("shortName", "level", "step")
    _ = fl[:2] + fl[-2:]
    _ = gribx.concat_fieldlists([fl[:1], fl[1:2]])
    passthru_out = tmp_path / "passthru.grib"
    sub.to_grib(passthru_out)

    assert decode_calls == [], f"unexpected payload decode calls: {decode_calls}"

    # Decoding happens only on .to_numpy() / .values
    arr = sub[0].values
    assert arr.shape == (5, 8)
    assert len(decode_calls) == 1

    batch_arr = sub.to_numpy(dtype="float64")
    assert batch_arr.shape == (9, 5, 8)
    assert len(decode_calls) == 2

    # Also prove Section 7 is untouched by writing a GRIB2 message with truncated/invalid Section 7 payload
    good_raw = bytearray(items[2][2])
    # Flip Section 5 template to an unsupported packing (e.g. template=255) while keeping valid lengths
    sec5_idx = good_raw.find(b"\x00\x00\x00\x15\x05")
    assert sec5_idx != -1
    good_raw[sec5_idx + 10] = 255  # unsupported DRT number in Section 5 byte 11 (offset 10 from sec5 start)
    bad_payload_bytes = bytes(good_raw)

    fl_bad = gribx.open_fieldlist([items[0][2], bad_payload_bytes])
    assert len(fl_bad) == 2
    assert fl_bad.sel(edition=2).metadata("shortName") == ["t"]
    assert fl_bad.order_by("edition")[0].metadata("edition") == 1
    assert fl_bad[0].to_numpy().shape == (5, 8)
    with pytest.raises(gribx.UnsupportedPackingError):
        _ = fl_bad[1].to_numpy()


def test_sources_concat_sequence_indexing_and_slicing(tmp_path: Path) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    f1 = tmp_path / "part_01.grib"
    f2 = tmp_path / "part_02.grib"
    f1.write_bytes(b"".join(raw for _, _, raw in items[:4]))
    f2.write_bytes(b"".join(raw for _, _, raw in items[4:]))

    # Single file path
    fl_single = gribx.open_fieldlist(f1)
    assert len(fl_single) == 4

    # Glob pattern
    fl_glob = gribx.open_fieldlist(str(tmp_path / "part_*.grib"))
    assert len(fl_glob) == len(items)

    # Non-matching glob raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        gribx.open_fieldlist(str(tmp_path / "does_not_exist_*.grib2"))

    # File list via FieldList.from_files
    fl_files = gribx.FieldList.from_files([f1, f2])
    assert len(fl_files) == len(items)

    # bytes / bytearray / memoryview / BytesIO / file-like / chunks / GribIndex
    blob = b"".join(raw for _, _, raw in items[:3])
    fl_bytes = gribx.open_fieldlist(blob)
    fl_ba = gribx.open_fieldlist(bytearray(blob))
    fl_mv = gribx.open_fieldlist(memoryview(blob))
    fl_bio = gribx.open_fieldlist(io.BytesIO(blob))
    fl_chunks = gribx.open_fieldlist([raw for _, _, raw in items[:3]])
    idx_direct = gribx.GribIndex.from_bytes(blob)
    fl_idx = gribx.open_fieldlist(idx_direct)

    for cand in (fl_bytes, fl_ba, fl_mv, fl_bio, fl_chunks, fl_idx):
        assert len(cand) == 3
        assert cand.metadata("shortName") == ["2t", "t", "t"]

    class _DummyStream:
        name = "inmem.grib"

        def read(self) -> bytes:
            return blob

    fl_stream = gribx.open_fieldlist(_DummyStream())
    assert len(fl_stream) == 3
    assert fl_stream[0].source == "inmem.grib"

    # Concatenation: +, FieldList.concat, concat_fieldlists
    fl_f2 = gribx.open_fieldlist(f2)
    fl_plus = fl_single + fl_f2
    fl_concat1 = gribx.concat_fieldlists(fl_single, fl_f2)
    fl_concat2 = gribx.concat_fieldlists([fl_single, fl_f2])
    fl_concat3 = gribx.FieldList.concat([fl_single, fl_f2])
    fl_plus_field = fl_single + fl_f2[0]
    fl_field_plus = fl_single[0] + fl_f2

    assert len(fl_plus) == len(items)
    assert len(fl_concat1) == len(items)
    assert len(fl_concat2) == len(items)
    assert len(fl_concat3) == len(items)
    assert len(fl_plus_field) == 5
    assert len(fl_field_plus) == len(fl_f2) + 1

    # Multi-source batched decode across separate files/GribIndex objects
    multi_t = fl_files.sel(shortName="t").order_by("edition", "level", "step")
    multi_arr = multi_t.to_numpy(dtype="float64")
    assert multi_arr.shape == (10, 5, 8)
    np.testing.assert_allclose(multi_arr[0], items[1][1], atol=1e-2)

    # Empty FieldList edge cases
    empty = fl_files.sel(shortName="nonexistent_var")
    assert len(empty) == 0
    assert not empty
    assert empty.to_numpy().shape == (0,)
    assert empty.to_datasets() == []
    assert empty.unique_values("shortName") == {"shortName": []}
    with pytest.raises(EOFError):
        _ = empty.to_xarray()
    empty_out = tmp_path / "empty.grib2"
    empty.to_grib(empty_out)
    assert empty_out.read_bytes() == b""

    # Sequence indexing, negative indexing, slicing, boolean & integer list indexing
    assert isinstance(fl_plus[0], gribx.Field)
    assert fl_plus[-1].metadata("edition") == 2
    sl = fl_plus[1:5]
    assert isinstance(sl, gribx.FieldList)
    assert len(sl) == 4
    picked = fl_plus[[0, -1]]
    assert len(picked) == 2
    assert picked[0].metadata("shortName") == "2t"
    mask = [i in (0, 1) for i in range(len(fl_plus))]
    assert len(fl_plus[mask]) == 2


def test_declarative_metadata_ops_sel_isel_order_group_unique(tmp_path: Path) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "ops.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))

    fl = gribx.open_fieldlist(grib_path)

    # .sel with scalar, sequence, slice, regex, callable, computed keys, typed keys
    sel_t = fl.sel(shortName="t")
    assert len(sel_t) == 10  # 1 GRIB1 + 9 GRIB2

    sel_levels = fl.sel(edition=2, shortName="t", level=[200, 850])
    assert len(sel_levels) == 6
    assert set(sel_levels.metadata("level")) == {200, 850}

    sel_slice = fl.sel(edition=2, shortName="z", level=slice(400, 900))
    assert len(sel_slice) == 6
    assert set(sel_slice.metadata("level")) == {500, 850}

    sel_regex = fl.sel(typeOfLevel=re.compile(r"^isobaric"))
    assert len(sel_regex) == len(items) - 1

    sel_callable = fl.sel(level=lambda lv: lv >= 500, step=lambda st: st >= 6.0)
    assert len(sel_callable) == 8

    sel_computed = fl.sel(step=12.0, shortName="t")
    assert len(sel_computed) == 3

    # .isel positional & key-based
    assert fl.isel(0) == fl[0]
    assert len(fl.isel(slice(0, 3))) == 3
    assert len(fl.isel([0, 2, 4])) == 3
    assert set(fl.sel(edition=2).isel(level=0).metadata("level")) == {200}
    assert set(fl.sel(edition=2).isel(level=[0, 2], step=slice(1, 3)).metadata("step")) == {6.0, 12.0}

    # .order_by multi-key with mixed ascending
    ordered = fl.sel(edition=2).order_by("shortName", "level", "step", ascending=[True, False, True])
    meta_rows = ordered.metadata("shortName", "level", "step")
    expected_rows = sorted(
        meta_rows,
        key=lambda r: (r[0], -r[1], r[2]),
    )
    assert meta_rows == expected_rows

    # Dict form order_by
    ordered_dict = fl.sel(edition=2, shortName="t").order_by({"level": "desc", "step": "asc"})
    assert ordered_dict.metadata("level", "step") == [
        (850, 0.0),
        (850, 6.0),
        (850, 12.0),
        (500, 0.0),
        (500, 6.0),
        (500, 12.0),
        (200, 0.0),
        (200, 6.0),
        (200, 12.0),
    ]

    # .group_by single and multi-key
    by_edition = fl.group_by("edition")
    assert set(by_edition.keys()) == {1, 2}
    assert len(by_edition[1]) == 2
    assert len(by_edition[2]) == len(items) - 2

    by_tol_sn = fl.group_by("typeOfLevel", "shortName")
    assert len(by_tol_sn[("surface", "2t")]) == 1
    assert len(by_tol_sn[("isobaricInhPa", "t")]) == 10
    assert len(by_tol_sn[("isobaricInhPa", "z")]) == 9

    # .unique_values & .metadata
    uv = fl.unique_values("edition", "typeOfLevel", "level")
    assert uv["edition"] == [1, 2]
    assert uv["typeOfLevel"] == ["isobaricInhPa", "surface"]
    assert uv["level"] == [0, 200, 500, 850]

    assert fl.sel(shortName="2t").metadata("shortName", "missingKey", default="NA", astype=dict) == [
        {"shortName": "2t", "missingKey": "NA"}
    ]
    f0 = fl[0]
    assert f0["shortName"] == "2t"
    assert f0.get("missingKey", 42) == 42
    assert "shortName" in f0
    assert "missingKey" not in f0


def test_materialization_batched_latlons_and_bundled_submessages(tmp_path: Path) -> None:
    import gribx

    bundled_bytes, expected_arrays = _build_bundled_grib2_bytes()
    fl = gribx.open_fieldlist(bundled_bytes)
    assert len(fl) == 3
    assert [f.sub_index for f in fl] == [0, 1, 2]

    # Decode each submessage individually and stacked
    for idx, (field, exp) in enumerate(zip(fl, expected_arrays)):
        np.testing.assert_allclose(field.to_numpy(dtype="float64"), exp, atol=1e-2)
        lats, lons = field.latlons()
        assert lats.shape == (4, 6)
        assert lons.shape == (4, 6)

    stacked = fl.to_numpy(dtype="float64")
    assert stacked.shape == (3, 4, 6)
    for i, exp in enumerate(expected_arrays):
        np.testing.assert_allclose(stacked[i], exp, atol=1e-2)

    # .batched(batch_size)
    batches = list(fl.batched(2))
    assert [len(b) for b in batches] == [2, 1]
    assert isinstance(batches[0], gribx.FieldList)
    np.testing.assert_allclose(batches[0].to_numpy(dtype="float64")[1], expected_arrays[1], atol=1e-2)

    # Extract single submessage via to_grib roundtrip (must NOT write all 3 submessages!)
    out_single = tmp_path / "sub_1_only.grib2"
    fl.sel(level=500, shortName="u").to_grib(out_single)
    reopened = gribx.open_fieldlist(out_single)
    assert len(reopened) == 1
    assert reopened[0].metadata("shortName", "level") == ("u", 500)
    np.testing.assert_allclose(reopened[0].to_numpy(dtype="float64"), expected_arrays[2], atol=1e-2)

    # Heterogeneous shape guard in to_numpy
    other_grid = _make_grid(3, 2)
    other_raw = gribx.encode_grib2_message(
        np.ones((2, 3), dtype=np.float64).ravel(),
        {
            **other_grid,
            "shortName": "2t",
            "typeOfLevel": "heightAboveGround",
            "level": 2,
            "dataDate": 20240703,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
    )
    mixed = fl + gribx.open_fieldlist(other_raw)
    with pytest.raises(ValueError, match="uniform field shapes"):
        _ = mixed.to_numpy()


def test_to_grib_roundtrip_repack_append_and_edition_convert(tmp_path: Path) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    src_path = tmp_path / "all.grib"
    src_path.write_bytes(b"".join(raw for _, _, raw in items))

    fl = gribx.open_fieldlist(src_path)

    # 1. Filtered + reordered roundtrip passthrough
    subset = fl.sel(edition=2, shortName="t").order_by("level", "step")
    out_sub = tmp_path / "subset.grib2"
    subset.to_grib(out_sub)
    fl_sub = gribx.open_fieldlist(out_sub)
    assert len(fl_sub) == len(subset)
    assert fl_sub.metadata("shortName", "level", "step") == subset.metadata("shortName", "level", "step")
    np.testing.assert_allclose(fl_sub.to_numpy(dtype="float64"), subset.to_numpy(dtype="float64"), atol=0.0)

    # 2. Append mode
    fl.sel(edition=1, shortName="2t").to_grib(out_sub, mode="ab")
    fl_appended = gribx.open_fieldlist(out_sub)
    assert len(fl_appended) == len(subset) + 1
    assert fl_appended[-1].metadata("edition", "shortName") == (1, "2t")

    # 3. Repack + set_keys via Rust filter_grib_files
    out_repacked = tmp_path / "repacked.grib2"
    subset.to_grib(
        out_repacked,
        packing="complex",
        bits_per_value=12,
        set_keys={"centre": 7},
    )
    fl_rep = gribx.open_fieldlist(out_repacked)
    assert len(fl_rep) == len(subset)
    assert set(fl_rep.metadata("centre")) == {"kwbc"}
    assert set(fl_rep.metadata("bitsPerValue")) == {12}
    np.testing.assert_allclose(fl_rep.to_numpy(dtype="float64"), subset.to_numpy(dtype="float64"), atol=0.1)

    # 4. Edition conversion (GRIB1 + GRIB2 -> pure GRIB2)
    out_ed2 = tmp_path / "unified_grib2.grib2"
    fl.sel(shortName="t", level=850).to_grib(out_ed2, edition=2)
    fl_ed2 = gribx.open_fieldlist(out_ed2)
    assert set(fl_ed2.metadata("edition")) == {2}
    assert len(fl_ed2) == 4


def test_to_xarray_to_datasets_and_open_fieldset_interop(tmp_path: Path) -> None:
    import xarray as xr
    import gribx

    items = _encode_heterogeneous_messages()
    src_path = tmp_path / "xr_interop.grib"
    src_path.write_bytes(b"".join(raw for _, _, raw in items))

    fl = gribx.open_fieldlist(src_path)

    # Intact single-file to_xarray(filter_by_keys=...)
    ds_intact = fl.to_xarray(
        filter_by_keys={"edition": 2, "typeOfLevel": "isobaricInhPa"},
        backend_kwargs={"values_dtype": np.float64},
    )
    try:
        assert set(ds_intact.data_vars) == {"t", "z"}
        assert ds_intact["t"].shape == (3, 3, 5, 8)
    finally:
        ds_intact.close()

    # Homogeneous GRIB2 subset -> single Dataset matching gribx.open_dataset
    g2_iso = fl.sel(edition=2, typeOfLevel="isobaricInhPa")
    ds = g2_iso.to_xarray(backend_kwargs={"values_dtype": np.float64})
    try:
        assert isinstance(ds, xr.Dataset)
        assert set(ds.data_vars) == {"t", "z"}
        assert ds["t"].shape == (3, 3, 5, 8)  # (step=3, isobaricInhPa=3, lat=5, lon=8)
        ref = gribx.open_dataset(
            src_path, filter_by_keys={"edition": 2}, backend_kwargs={"values_dtype": np.float64}
        )
        try:
            np.testing.assert_allclose(ds["t"].values, ref["t"].values)
            np.testing.assert_allclose(ds["z"].values, ref["z"].values)
        finally:
            ref.close()
    finally:
        ds.close()

    # Heterogeneous full collection -> to_datasets splits cleanly
    datasets = fl.to_datasets()
    assert len(datasets) >= 2
    all_vars = {v for d in datasets for v in d.data_vars}
    assert {"t2m", "t", "z"} <= all_vars or {"2t", "t", "z"} <= all_vars
    for d in datasets:
        d.close()

    # Existing open_fieldset interop with FieldList and Field
    hc_fl = gribx.open_fieldset(g2_iso.sel(shortName="t"))
    assert "t" in hc_fl.variables
    assert hc_fl.variables["t"].data.shape == (3, 3, 5, 8)


def test_zero_meta_one_in_sel_slice_zero_copy_xarray_and_streaming_to_grib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tracemalloc
    import gribx

    # Build a ~6 MiB GRIB2 archive (60 messages * ~102 KB each)
    ni, nj = 256, 200
    grid = _make_grid(ni, nj)
    vals = _make_values(nj, ni, 270.0).ravel()
    msgs = [
        gribx.encode_grib2_message(
            vals,
            {
                **grid,
                "shortName": "t" if i % 2 == 0 else "z",
                "typeOfLevel": "isobaricInhPa",
                "level": 100 + (i % 10) * 100,
                "dataDate": 20240704,
                "dataTime": 0,
                "startStep": i,
                "endStep": i,
            },
            packing="simple",
            bits_per_value=16,
        )
        for i in range(60)
    ]
    src = tmp_path / "streaming.grib2"
    src.write_bytes(b"".join(msgs))
    total_bytes = src.stat().st_size
    assert total_bytes > 2 * 1024 * 1024

    fl = gribx.open_fieldlist(src)

    # 1. sel(level=slice(...)) must evaluate via Rust build_field_index with zero meta_one() calls
    meta_one_calls: list[int] = []
    orig_meta_one = gribx.GribIndex.meta_one

    def spy_meta_one(self, idx):
        meta_one_calls.append(idx)
        return orig_meta_one(self, idx)

    monkeypatch.setattr(gribx.GribIndex, "meta_one", spy_meta_one)
    sub = fl.sel(shortName="t", level=slice(200, 600))
    assert len(sub) > 0
    assert meta_one_calls == []

    # 2. Single-source subset to_xarray & to_datasets must NOT copy raw_message_bytes
    raw_calls: list[int] = []
    orig_raw = gribx.GribIndex.raw_message_bytes

    def spy_raw(self, idx):
        raw_calls.append(idx)
        return orig_raw(self, idx)

    monkeypatch.setattr(gribx.GribIndex, "raw_message_bytes", spy_raw)
    ds_sub = fl.sel(shortName="t", level=500).to_xarray()
    try:
        assert "t" in ds_sub
    finally:
        ds_sub.close()
    dss = fl.sel(level=500).to_datasets()
    for d in dss:
        d.close()
    assert raw_calls == []

    # 3. Streaming to_grib() must not buffer all raw messages in Python RAM simultaneously
    monkeypatch.undo()
    out_path = tmp_path / "streamed_out.grib2"
    tracemalloc.start()
    try:
        fl.to_grib(out_path)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert out_path.stat().st_size == total_bytes
    # Peak traced Python memory during streaming passthrough should stay far below full file size
    assert peak_bytes < total_bytes * 0.4, f"peak_bytes={peak_bytes} vs total_bytes={total_bytes}"


def test_optional_eccodes_and_cfgrib_samples_parity() -> None:
    import gribx

    eccodes = pytest.importorskip("eccodes")
    samples_to_load = ("regular_ll_sfc_grib1", "regular_ll_sfc_grib2")
    raw_msgs: list[bytes] = []
    for name in samples_to_load:
        try:
            gid = eccodes.codes_grib_new_from_samples(name)
        except Exception:
            continue
        try:
            raw_msgs.append(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

    if len(raw_msgs) < 2:
        pytest.skip("eccodes regular_ll_sfc_grib1/grib2 samples unavailable")

    fl = gribx.open_fieldlist(b"".join(raw_msgs))
    assert len(fl) == 2
    assert fl.unique_values("edition") == {"edition": [1, 2]}
    datasets = fl.to_datasets()
    assert len(datasets) >= 1
    for d in datasets:
        d.close()


def test_head_and_tail_slicing_and_validation(tmp_path: Path) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "head_tail.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)

    # Default n=5
    h5 = fl.head()
    t5 = fl.tail()
    assert isinstance(h5, gribx.FieldList)
    assert isinstance(t5, gribx.FieldList)
    assert len(h5) == 5
    assert len(t5) == 5
    assert h5 == fl[:5]
    assert t5 == fl[-5:]

    # Explicit counts, numpy scalar, and clamping when n > len(self)
    assert fl.head(2) == fl[:2]
    assert fl.tail(3) == fl[-3:]
    assert fl.head(np.int64(3)) == fl[:3]  # type: ignore[arg-type]
    assert fl.tail(np.int64(2)) == fl[-2:]  # type: ignore[arg-type]
    assert fl.head(len(fl) + 50) == fl
    assert fl.tail(len(fl) + 50) == fl

    # n <= 0 returns empty FieldList
    for non_pos in (0, -1, -100):
        assert len(fl.head(non_pos)) == 0
        assert len(fl.tail(non_pos)) == 0

    # Empty FieldList
    empty = gribx.FieldList()
    assert len(empty.head()) == 0
    assert len(empty.tail()) == 0
    assert len(empty.head(0)) == 0
    assert len(empty.tail(0)) == 0

    # Non-integer n (including bool) raises TypeError
    for bad_n in (1.5, "3", None, True, False):
        with pytest.raises(TypeError):
            fl.head(bad_n)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fl.tail(bad_n)  # type: ignore[arg-type]


def test_ls_and_field_table_behavior(tmp_path: Path) -> None:
    import gribx
    from gribx._repr import FieldTable

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "ls_hetero.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)

    # Full ls() with default keys
    tbl = fl.ls()
    assert isinstance(tbl, FieldTable)
    assert len(tbl) == len(fl)
    assert bool(tbl) is True
    assert tbl.columns == ("shortName", "typeOfLevel", "level", "dataDate", "endStep", "gridType", "edition")
    assert tbl["shortName"] == fl.metadata("shortName")
    assert tbl["edition"][:2] == [1, 1]
    assert set(tbl["edition"][2:]) == {2}
    assert tbl[0] == (
        "2t",
        "surface",
        0,
        20240701,
        0,
        "regular_ll",
        1,
    )
    assert list(tbl)[:2] == [tbl[0], tbl[1]]

    # Slice and to_dict
    sliced = tbl[:3]
    assert isinstance(sliced, FieldTable)
    assert len(sliced) == 3
    assert sliced.columns == tbl.columns
    as_dict = sliced.to_dict()
    assert list(as_dict.keys()) == list(tbl.columns)
    assert as_dict["shortName"] == ["2t", "t", "t"]
    assert as_dict["edition"] == [1, 1, 2]

    # Column KeyError and invalid index TypeError
    with pytest.raises(KeyError):
        _ = tbl["doesNotExist"]
    with pytest.raises(TypeError):
        _ = tbl[True]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = tbl[1.5]  # type: ignore[index]

    # Positive n, negative n (trailing), n=0, and clamping
    head3 = fl.ls(3)
    assert len(head3) == 3
    assert head3["shortName"] == fl.head(3).metadata("shortName")
    assert "... (" in repr(head3)
    assert "... (" in head3._repr_html_()

    tail4 = fl.ls(-4)
    assert len(tail4) == 4
    assert tail4["shortName"] == fl.tail(4).metadata("shortName")
    assert tail4["level"] == fl.tail(4).metadata("level")

    assert len(fl.ls(0)) == 0
    assert bool(fl.ls(0)) is False
    assert "(no rows selected)" in repr(fl.ls(0))
    assert len(fl.ls(len(fl) + 100)) == len(fl)
    assert len(fl.ls(-(len(fl) + 100))) == len(fl)

    # Custom keys, extra_keys (with dedup), missing key -> None, and empty keys
    custom = fl.ls(2, keys=["shortName", "nonExistentKey"], extra_keys=["edition", "shortName"])
    assert custom.columns == ("shortName", "nonExistentKey", "edition")
    assert custom["nonExistentKey"] == [None, None]
    assert custom["edition"] == [1, 1]

    extra_only = fl.ls(2, extra_keys=["dataTime", "shortName"])
    assert extra_only.columns[-1] == "dataTime"
    assert extra_only.columns.count("shortName") == 1

    no_keys = fl.ls(2, keys=())
    assert len(no_keys) == 2
    assert no_keys.columns == ()
    assert list(no_keys) == [(), ()]

    # Invalid n raises TypeError
    for bad_n in (1.5, "2", True):
        with pytest.raises(TypeError):
            fl.ls(bad_n)  # type: ignore[arg-type]

    # Empty FieldList
    empty_tbl = gribx.FieldList().ls()
    assert len(empty_tbl) == 0
    assert bool(empty_tbl) is False
    assert empty_tbl.to_dict() == {c: [] for c in empty_tbl.columns}
    assert "(empty FieldList)" in repr(empty_tbl)
    assert "(empty FieldList)" in empty_tbl._repr_html_()

    # HTML escaping in FieldTable._repr_html_
    xss_tbl = FieldTable(("col<1>",), (("<script>alert(1)</script>",),), title="gribx.Test")
    html_out = xss_tbl._repr_html_()
    assert "gx-card" in html_out
    assert "gx-table" in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
    assert "&lt;1&gt;" in html_out


def test_describe_heterogeneous_filters_and_edge_cases(tmp_path: Path) -> None:
    import gribx
    from gribx._repr import FieldTable

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "describe_hetero.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)

    desc = fl.describe()
    assert isinstance(desc, FieldTable)
    assert desc.columns == (
        "shortName",
        "count",
        "typeOfLevel",
        "level",
        "dataDate",
        "endStep",
        "gridType",
        "edition",
    )
    as_dict = desc.to_dict()
    assert as_dict["shortName"] == ["2t", "t", "z"]
    assert as_dict["count"] == [1, 10, 9]
    assert as_dict["edition"] == ["1", "1, 2", "2"]
    assert as_dict["level"] == ["0.0", "200.0, 500.0, 850.0", "200.0, 500.0, 850.0"]

    # Text and HTML repr
    text_out = repr(desc)
    html_out = desc._repr_html_()
    assert "gribx.FieldList.describe" in text_out
    assert "3 parameters" in text_out
    assert "shortName" in text_out
    assert "gx-card" in html_out
    assert "<th scope='col'>shortName</th>" in html_out
    assert "<td>2t</td>" in html_out

    # Filter by single and multiple *params
    desc_t = fl.describe("t")
    assert desc_t["shortName"] == ["t"]
    assert desc_t["count"] == [10]

    desc_two = fl.describe("2t", "z")
    assert desc_two["shortName"] == ["2t", "z"]
    assert desc_two["count"] == [1, 9]

    desc_missing_param = fl.describe("no_such_var")
    assert len(desc_missing_param) == 0
    assert "(empty FieldList)" in repr(desc_missing_param)

    # Custom keys including missing metadata key and empty keys
    desc_custom = fl.describe("t", keys=["level", "missingMetaKey", "shortName", "count"])
    assert desc_custom.columns == ("shortName", "count", "level", "missingMetaKey")
    assert desc_custom["missingMetaKey"] == [None]
    assert desc_custom["level"] == ["200.0, 500.0, 850.0"]

    desc_no_keys = fl.describe("t", keys=())
    assert desc_no_keys.columns == ("shortName", "count")
    assert list(desc_no_keys) == [("t", 10)]

    # Empty FieldList
    empty_desc = gribx.FieldList().describe()
    assert len(empty_desc) == 0
    assert empty_desc.to_dict() == {c: [] for c in empty_desc.columns}
    assert "(empty FieldList)" in repr(empty_desc)
    assert "(empty FieldList)" in empty_desc._repr_html_()


def test_inspection_methods_zero_decode_and_no_heavy_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "inspect_zero_decode.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))

    decode_calls: list[str] = []

    def fail_decode_one(*_args: Any, **_kwargs: Any) -> Any:
        decode_calls.append("decode_one")
        raise AssertionError("decode_one must not be called")

    def fail_decode_batch(*_args: Any, **_kwargs: Any) -> Any:
        decode_calls.append("decode_batch")
        raise AssertionError("decode_batch must not be called")

    monkeypatch.setattr(gribx.GribIndex, "decode_one", fail_decode_one)
    monkeypatch.setattr(gribx.GribIndex, "decode_batch", fail_decode_batch)

    fl = gribx.open_fieldlist(grib_path)
    _ = fl.head(3)
    _ = fl.tail(3)
    ls_tbl = fl.ls(4, extra_keys=["missingKey"])
    desc_tbl = fl.describe("t", "z", keys=["level", "missingKey"])
    _ = repr(ls_tbl)
    _ = ls_tbl._repr_html_()
    _ = repr(desc_tbl)
    _ = desc_tbl._repr_html_()
    assert decode_calls == []

    # Verify zero eager pandas/numpy/xarray imports in a clean subprocess
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pythonpath_parts = [str(_REPO_SRC)]
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        pythonpath_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    code = f"""
import sys
import gribx

fl = gribx.open_fieldlist({str(grib_path)!r})
h = fl.head(3)
t = fl.tail(3)
ls_tbl = fl.ls(5, extra_keys=["missingKey"])
desc_tbl = fl.describe("t", "z")
_ = repr(ls_tbl)
_ = ls_tbl._repr_html_()
_ = repr(desc_tbl)
_ = desc_tbl._repr_html_()
assert len(h) == 3 and len(t) == 3 and len(ls_tbl) == 5 and len(desc_tbl) == 2
heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavy deps imported during inspection: {{heavy}}"
print("INSPECT_LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "INSPECT_LAZY_OK" in proc.stdout


def test_order_by_kwargs_custom_value_lists_and_backwards_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "order_by_ext.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)

    # Ensure order_by never decodes Section 7 payloads
    def fail_decode(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("order_by must not decode Section 7")

    monkeypatch.setattr(gribx.GribIndex, "decode_one", fail_decode)
    monkeypatch.setattr(gribx.GribIndex, "decode_batch", fail_decode)

    # Keyword arguments with custom value-order list + descending direction
    sub_g2 = fl.sel(edition=2, step=0.0)
    ordered_kw = sub_g2.order_by(shortName=["z", "t"], level="descending")
    assert ordered_kw.metadata("shortName", "level") == [
        ("z", 850),
        ("z", 500),
        ("z", 200),
        ("t", 850),
        ("t", 500),
        ("t", 200),
    ]

    # Mapping form with custom value-order tuple + direction string
    ordered_map = sub_g2.order_by({"shortName": ("z", "t"), "level": "descending"})
    assert ordered_map.metadata("shortName", "level") == ordered_kw.metadata("shortName", "level")

    # Unlisted values placed deterministically after listed values
    ordered_unlisted = fl.sel(step=0.0).order_by(shortName=["z"], level="asc")
    short_names = ordered_unlisted.metadata("shortName")
    assert short_names[:3] == ["z", "z", "z"]
    # Unlisted shortNames ("2t", "t") sorted deterministically after "z"
    assert short_names[3:] == ["2t", "t", "t", "t", "t"]

    # Duplicate values in custom order list keep first occurrence priority
    ordered_dup = sub_g2.order_by(level=[500, 850, 500], shortName="asc")
    assert ordered_dup.metadata("level", "shortName") == [
        (500, "t"),
        (500, "z"),
        (850, "t"),
        (850, "z"),
        (200, "t"),
        (200, "z"),
    ]

    # Mixed positional + keyword arguments and existing ascending=False behavior
    ordered_pos_desc = sub_g2.order_by("level", ascending=False)
    assert ordered_pos_desc.metadata("level") == [850, 850, 500, 500, 200, 200]

    ordered_mixed = sub_g2.order_by("shortName", level=[500, 200, 850])
    assert ordered_mixed.metadata("shortName", "level") == [
        ("t", 500),
        ("t", 200),
        ("t", 850),
        ("z", 500),
        ("z", 200),
        ("z", 850),
    ]

    # Empty FieldList
    assert len(gribx.FieldList().order_by(shortName=["u", "v"], level="desc")) == 0

    # Validation errors
    with pytest.raises(ValueError, match="at least one metadata key"):
        fl.order_by()
    with pytest.raises(ValueError, match="unsupported sort direction"):
        fl.order_by(level="sideways")
    with pytest.raises(TypeError, match="unsupported sort direction"):
        fl.order_by(level=123)
    with pytest.raises(TypeError, match="unsupported sort direction"):
        fl.order_by({"level": 123})


def test_unique_and_get_single_multi_empty_and_zero_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    p1 = tmp_path / "part1.grib"
    p2 = tmp_path / "part2.grib"
    p1.write_bytes(b"".join(raw for _, _, raw in items[:4]))
    p2.write_bytes(b"".join(raw for _, _, raw in items[4:]))

    fl_single = gribx.open_fieldlist(b"".join(raw for _, _, raw in items))
    fl_multi = gribx.open_fieldlist([p1, p2])
    fl_empty = gribx.FieldList()

    def fail_decode(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("unique/get must not decode Section 7")

    monkeypatch.setattr(gribx.GribIndex, "decode_one", fail_decode)
    monkeypatch.setattr(gribx.GribIndex, "decode_batch", fail_decode)

    for fl in (fl_single, fl_multi):
        # Single-key unique -> list
        assert fl.unique("shortName") == ["2t", "t", "z"]
        assert fl.unique("level") == [0, 200, 500, 850]

        # Multi-key unique (variadic and sequence) -> dict
        multi_u = fl.unique("shortName", "edition")
        assert multi_u == {"shortName": ["2t", "t", "z"], "edition": [1, 2]}
        assert fl.unique(["shortName", "edition"]) == multi_u

        # sort=False preserves first-seen order
        unsorted_levels = fl.unique("level", sort=False)
        assert isinstance(unsorted_levels, list)
        assert unsorted_levels[0] == 0
        assert set(unsorted_levels) == {0, 200, 500, 850}

        # No-arg unique -> all metadata keys dict
        all_u = fl.unique()
        assert isinstance(all_u, dict)
        assert "shortName" in all_u and all_u["shortName"] == ["2t", "t", "z"]

        # FieldList.get matches Field.get across all entries
        assert fl.get("shortName") == [f.get("shortName") for f in fl]
        assert fl.get("missingMetaKey", "fallback") == ["fallback"] * len(fl)
        assert fl.get("level:str") == [str(lv) for lv in fl.get("level")]

    # Empty FieldList
    assert fl_empty.unique("shortName") == []
    assert fl_empty.unique("shortName", "level") == {"shortName": [], "level": []}
    assert fl_empty.unique() == {}
    assert fl_empty.get("shortName") == []
    assert fl_empty.get("missingKey", "fallback") == []


def test_fieldlist_latlons_and_data_uniform_and_heterogeneous_grids(tmp_path: Path) -> None:
    import gribx

    items = _encode_heterogeneous_messages()
    p1 = tmp_path / "g1.grib"
    p2 = tmp_path / "g2.grib"
    p1.write_bytes(b"".join(raw for _, _, raw in items[:2]))  # GRIB1
    p2.write_bytes(b"".join(raw for _, _, raw in items[2:6]))  # GRIB2, same 5x8 grid

    fl_single = gribx.open_fieldlist(p2)
    fl_multi = gribx.open_fieldlist([p1, p2])  # GRIB1 + GRIB2 on identical 5x8 grid
    fl_empty = gribx.FieldList()

    # Empty FieldList
    e_lats, e_lons = fl_empty.latlons()
    assert e_lats.shape == (0,) and e_lons.shape == (0,)
    assert fl_empty.data().shape == (0,)
    assert fl_empty.data(dtype="float32").dtype == np.float32

    for fl in (fl_single, fl_multi):
        lats, lons = fl.latlons()
        f0_lats, f0_lons = fl[0].latlons()
        np.testing.assert_allclose(lats, f0_lats)
        np.testing.assert_allclose(lons, f0_lons)
        assert lats.shape == (5, 8) and lons.shape == (5, 8)

        flat_lats, flat_lons = fl.latlons(flatten=True)
        assert flat_lats.shape == (40,) and flat_lons.shape == (40,)

        stacked = fl.data()
        assert stacked.dtype == np.float64
        assert stacked.shape == (2 + len(fl), 5, 8)
        np.testing.assert_allclose(stacked[0], lats)
        np.testing.assert_allclose(stacked[1], lons)
        np.testing.assert_allclose(stacked[2:], fl.to_numpy(dtype="float64"))

        stacked_flat = fl.data(dtype="float32", flatten=True)
        assert stacked_flat.dtype == np.float32
        assert stacked_flat.shape == (2 + len(fl), 40)

    # Heterogeneous grid shape mismatch -> ValueError with guidance
    diff_shape_raw = gribx.encode_grib2_message(
        np.ones((2, 3), dtype=np.float64).ravel(),
        {
            **_make_grid(3, 2),
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240703,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
    )
    mixed_shape = fl_single + gribx.open_fieldlist(diff_shape_raw)
    with pytest.raises(ValueError, match=r"uniform grid.*\.sel\(\.\.\.\)"):
        mixed_shape.latlons()
    with pytest.raises(ValueError, match=r"uniform grid.*\.sel\(\.\.\.\)"):
        mixed_shape.data()

    # Same shape (5x8) but shifted coordinates -> ValueError with guidance
    shifted_grid_raw = gribx.encode_grib2_message(
        np.ones((5, 8), dtype=np.float64).ravel(),
        {
            **_make_grid(8, 5, lat0=60.0, lon0=10.0),
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240703,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
    )
    mixed_coords = fl_single + gribx.open_fieldlist(shifted_grid_raw)
    with pytest.raises(ValueError, match=r"heterogeneous grid coordinates.*\.sel\(\.\.\.\)"):
        mixed_coords.latlons()
    with pytest.raises(ValueError, match=r"heterogeneous grid coordinates.*\.sel\(\.\.\.\)"):
        mixed_coords.data()

    # Sub-rtol longitude drift (0.0005 deg) near 180 deg must still fail the 1e-6 deg tolerance
    lon180_base_raw = gribx.encode_grib2_message(
        np.ones((5, 8), dtype=np.float64).ravel(),
        {
            **_make_grid(8, 5, lat0=40.0, lon0=180.0),
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240701,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
    )
    lon180_drift_raw = gribx.encode_grib2_message(
        np.ones((5, 8), dtype=np.float64).ravel(),
        {
            **_make_grid(8, 5, lat0=40.0, lon0=180.0005),
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "dataDate": 20240702,
            "dataTime": 0,
            "startStep": 0,
            "endStep": 0,
        },
    )
    drifted_lon = gribx.open_fieldlist(lon180_base_raw) + gribx.open_fieldlist(lon180_drift_raw)
    with pytest.raises(ValueError, match=r"heterogeneous grid coordinates.*\.sel\(\.\.\.\)"):
        drifted_lon.latlons()
    with pytest.raises(ValueError, match=r"heterogeneous grid coordinates.*\.sel\(\.\.\.\)"):
        drifted_lon.data()


def test_fieldlist_to_datatree_single_multi_empty_and_missing_datatree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xarray as xr
    import gribx

    items = _encode_heterogeneous_messages()
    full_path = tmp_path / "dt_full.grib"
    full_path.write_bytes(b"".join(raw for _, _, raw in items))
    p1 = tmp_path / "dt_p1.grib"
    p2 = tmp_path / "dt_p2.grib"
    p1.write_bytes(b"".join(raw for _, _, raw in items[:2]))
    p2.write_bytes(b"".join(raw for _, _, raw in items[2:]))

    fl_single = gribx.open_fieldlist(full_path)
    fl_multi = gribx.open_fieldlist([p1, p2])

    # Single-source fast path matches gribx.open_datatree
    with fl_single.to_datatree() as dt_single, gribx.open_datatree(full_path) as dt_ref:
        assert isinstance(dt_single, xr.DataTree)
        assert set(dt_single.children.keys()) == set(dt_ref.children.keys())
        for child_name in dt_ref.children:
            assert set(dt_single[child_name].data_vars) == set(dt_ref[child_name].data_vars)
            for vname in dt_ref[child_name].data_vars:
                np.testing.assert_allclose(
                    dt_single[child_name][vname].values,
                    dt_ref[child_name][vname].values,
                )

    # Filtered single-source subset with group selection
    with fl_single.sel(edition=2).to_datatree(group="/isobaricInhPa") as dt_grp:
        assert isinstance(dt_grp, xr.DataTree)
        assert set(dt_grp.data_vars) == {"t", "z"}

    # Multi-source fallback matches gribx.open_datatree
    with fl_multi.to_datatree() as dt_multi, gribx.open_datatree(full_path) as dt_ref:
        assert isinstance(dt_multi, xr.DataTree)
        assert set(dt_multi.children.keys()) == set(dt_ref.children.keys())

    # Empty FieldList -> empty root DataTree
    with gribx.FieldList().to_datatree() as dt_empty:
        assert isinstance(dt_empty, xr.DataTree)
        assert len(dt_empty.children) == 0

    # Clear ImportError when xarray lacks DataTree
    import builtins
    import gribx.xarray_plugin as xp

    real_import = builtins.__import__

    def block_dt_common(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "xarray.backends.common":
            raise ImportError("simulated older xarray")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_dt_common)
    monkeypatch.setattr(xp.xr, "DataTree", None, raising=False)
    with pytest.raises(ImportError, match=r"DataTree.*pip install"):
        fl_single.sel(edition=2, level=500).to_datatree()


def test_fieldlist_to_pandas_full_grid_point_and_missing_pandas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pd = pytest.importorskip("pandas")
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "to_pandas.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)

    sub = fl.sel(edition=2, shortName="t", step=0.0).order_by("level")
    lats, lons = sub.latlons()

    # Full-grid export with metadata columns and datetime
    df_full = sub.to_pandas(columns=["shortName", "level"])
    assert isinstance(df_full, pd.DataFrame)
    assert list(df_full.columns) == ["lat", "lon", "value", "datetime", "shortName", "level"]
    assert len(df_full) == len(sub) * lats.size
    np.testing.assert_allclose(df_full["lat"].to_numpy()[: lats.size], lats.ravel())
    np.testing.assert_allclose(df_full["lon"].to_numpy()[: lons.size], lons.ravel())
    np.testing.assert_allclose(df_full["value"].to_numpy(), sub.to_numpy(dtype="float64").ravel())
    assert pd.api.types.is_datetime64_any_dtype(df_full["datetime"])
    assert list(df_full["level"].unique()) == [200, 500, 850]

    # Single-point export (exact grid point and wrapped negative longitude)
    target_lat = float(lats[1, 6])
    target_lon = float(lons[1, 6])
    df_pt = sub.to_pandas(latitude=target_lat, longitude=target_lon - 360.0, columns="level")
    assert len(df_pt) == len(sub)
    assert list(df_pt.columns) == ["lat", "lon", "value", "datetime", "level"]
    np.testing.assert_allclose(df_pt["lat"].to_numpy(), target_lat)
    np.testing.assert_allclose(df_pt["lon"].to_numpy(), target_lon)
    expected_vals = sub.to_numpy(dtype="float64")[:, 1, 6]
    np.testing.assert_allclose(df_pt["value"].to_numpy(), expected_vals)

    # include_datetime=False omits datetime column
    df_no_dt = sub.to_pandas(latitude=target_lat, longitude=target_lon, include_datetime=False)
    assert list(df_no_dt.columns) == ["lat", "lon", "value"]

    # Empty FieldList
    df_empty = gribx.FieldList().to_pandas(columns=["shortName"])
    assert isinstance(df_empty, pd.DataFrame)
    assert len(df_empty) == 0
    assert list(df_empty.columns) == ["lat", "lon", "value", "datetime", "shortName"]

    # Partial lat/lon raises ValueError
    with pytest.raises(ValueError, match="both latitude and longitude"):
        sub.to_pandas(latitude=10.0)

    # Missing pandas raises clear ImportError with installation guidance
    import builtins

    real_import = builtins.__import__

    def block_pandas(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pandas" or name.startswith("pandas."):
            raise ImportError("No module named 'pandas'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pandas)
    with pytest.raises(ImportError, match=r"pip install pandas"):
        sub.to_pandas()


def test_nearest_point_index_skips_nonfinite_and_rejects_invalid_inputs() -> None:
    from gribx._pandas_export import _nearest_point_index

    # Leading NaN/Inf coordinates (e.g. off-disk geostationary SpaceView pixels)
    lats = np.array([np.nan, np.inf, 0.0, 10.0])
    lons = np.array([np.nan, 0.0, 0.0, 10.0])
    assert _nearest_point_index(lats, lons, latitude=0.1, longitude=0.1) == 2

    # Partial non-finite coordinate pair (finite lat, NaN lon) must also be skipped
    assert (
        _nearest_point_index(
            np.array([0.0, 5.0]),
            np.array([np.nan, 5.0]),
            latitude=0.0,
            longitude=0.0,
        )
        == 1
    )

    # All non-finite grid raises ValueError
    with pytest.raises(ValueError, match="zero finite"):
        _nearest_point_index(np.array([np.nan, np.inf]), np.array([np.nan, 0.0]), 0.0, 0.0)

    # Empty grid raises ValueError
    with pytest.raises(ValueError, match="zero points"):
        _nearest_point_index(np.array([]), np.array([]), 0.0, 0.0)

    # Mismatched coordinate array sizes raise ValueError
    with pytest.raises(ValueError, match="same size"):
        _nearest_point_index(np.array([0.0, 1.0]), np.array([0.0]), 0.0, 0.0)

    # Non-finite target coordinates raise ValueError
    valid = np.array([0.0, 10.0])
    for bad_lat, bad_lon in [(np.nan, 0.0), (0.0, np.nan), (np.inf, 0.0), (0.0, -np.inf)]:
        with pytest.raises(ValueError, match="finite"):
            _nearest_point_index(valid, valid, latitude=bad_lat, longitude=bad_lon)


def test_fieldlist_to_pandas_point_partial_decode_and_error_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pd = pytest.importorskip("pandas")
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "to_pandas_errors.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)
    sub = fl.sel(edition=2, shortName="t", step=0.0).order_by("level")
    lats, lons = sub.latlons()
    expected_vals = sub.to_numpy(dtype="float64")[:, 1, 6]

    # Point export must use partial Rust nearest_point + extract_points (no full-grid to_numpy)
    orig_to_numpy = gribx.FieldList.to_numpy

    def forbid_full_decode(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("point export must not call FieldList.to_numpy")

    monkeypatch.setattr(gribx.FieldList, "to_numpy", forbid_full_decode)
    df_pt = sub.to_pandas(latitude=float(lats[1, 6]), longitude=float(lons[1, 6]), dtype="float32")
    assert df_pt["value"].dtype == np.dtype("float32")
    np.testing.assert_allclose(df_pt["lat"].to_numpy(), float(lats[1, 6]))
    np.testing.assert_allclose(df_pt["lon"].to_numpy(), float(lons[1, 6]))
    np.testing.assert_allclose(df_pt["value"].to_numpy(), expected_vals.astype("float32"))
    monkeypatch.setattr(gribx.FieldList, "to_numpy", orig_to_numpy)

    # Heterogeneous multi-grid point export (interleaved 8x5 and 6x4 grids)
    # preserves exact field order and values without full-grid decode
    grid_alt = _make_grid(6, 4, lat0=30.0, lon0=5.0)
    vals_a0 = _make_values(5, 8, 250.0)
    vals_b0 = _make_values(4, 6, 300.0)
    vals_a1 = _make_values(5, 8, 260.0)
    meta_a = {
        **_make_grid(8, 5),
        "shortName": "t",
        "typeOfLevel": "isobaricInhPa",
        "level": 850,
        "dataDate": 20240702,
        "dataTime": 1200,
        "startStep": 0,
        "endStep": 0,
    }
    meta_b = {**meta_a, **grid_alt, "level": 500}
    meta_a1 = {**meta_a, "level": 200}
    het_path = tmp_path / "to_pandas_het_grids.grib2"
    het_path.write_bytes(
        b"".join(
            [
                gribx.encode_grib2_message(vals_a0.ravel(), meta_a, packing="simple", bits_per_value=16),
                gribx.encode_grib2_message(vals_b0.ravel(), meta_b, packing="simple", bits_per_value=16),
                gribx.encode_grib2_message(vals_a1.ravel(), meta_a1, packing="simple", bits_per_value=16),
            ]
        )
    )
    het = gribx.open_fieldlist(het_path)
    q_lat = float(lats[1, 6])
    q_lon = float(lons[1, 6])
    monkeypatch.setattr(gribx.FieldList, "to_numpy", forbid_full_decode)
    df_het = het.to_pandas(latitude=q_lat, longitude=q_lon, columns="level")
    monkeypatch.setattr(gribx.FieldList, "to_numpy", orig_to_numpy)
    assert isinstance(df_het, pd.DataFrame)
    assert list(df_het["level"]) == [850, 500, 200]
    exp_lats = []
    exp_lons = []
    exp_vals = []
    for fld in het:
        f_lat, f_lon = fld.latlons()
        f_val = fld.to_numpy(dtype="float64", flatten=True)
        p_idx, p_lat, p_lon = fld.grib_index.nearest_point(fld.index, q_lat, q_lon)
        assert f_lat.size in (40, 24) and f_lon.size == f_lat.size
        exp_lats.append(p_lat)
        exp_lons.append(p_lon)
        exp_vals.append(f_val[p_idx])
    np.testing.assert_allclose(df_het["lat"].to_numpy(), exp_lats)
    np.testing.assert_allclose(df_het["lon"].to_numpy(), exp_lons)
    np.testing.assert_allclose(df_het["value"].to_numpy(), exp_vals)

    # Heterogeneous full-grid export still falls back per field cleanly
    df_het_full = het.to_pandas(columns="level")
    assert len(df_het_full) == 40 + 24 + 40
    assert list(df_het_full["level"].unique()) == [850, 500, 200]

    # Non-finite target coordinates raise ValueError on both uniform and empty FieldLists
    for bad_lat, bad_lon in [(float("nan"), 0.0), (0.0, float("inf")), (float("-inf"), 0.0)]:
        with pytest.raises(ValueError, match="finite"):
            sub.to_pandas(latitude=bad_lat, longitude=bad_lon)
        with pytest.raises(ValueError, match="finite"):
            gribx.FieldList().to_pandas(latitude=bad_lat, longitude=bad_lon)

    # Invalid dtype propagates immediately without per-field fallback retries
    field_calls = 0
    orig_field_to_numpy = gribx.Field.to_numpy

    def counting_field_to_numpy(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal field_calls
        field_calls += 1
        return orig_field_to_numpy(self, *args, **kwargs)

    monkeypatch.setattr(gribx.Field, "to_numpy", counting_field_to_numpy)
    with pytest.raises((TypeError, ValueError)):
        sub.to_pandas(dtype="not_a_dtype")
    with pytest.raises((TypeError, ValueError)):
        sub.to_pandas(latitude=float(lats[1, 6]), longitude=float(lons[1, 6]), dtype="not_a_dtype")
    with pytest.raises((TypeError, ValueError)):
        gribx.FieldList().to_pandas(dtype="not_a_dtype")
    assert field_calls == 0

    # Non-heterogeneous ValueError from latlons() must not trigger per-field fallback retries
    field_latlon_calls = 0

    def non_het_latlons(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("gridType='sh' does not provide latitude/longitude coordinates")

    def counting_field_latlons(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal field_latlon_calls
        field_latlon_calls += 1
        raise AssertionError("must not retry per-field on non-heterogeneous ValueError")

    monkeypatch.setattr(gribx.FieldList, "latlons", non_het_latlons)
    monkeypatch.setattr(gribx.Field, "latlons", counting_field_latlons)
    with pytest.raises(ValueError, match="does not provide latitude/longitude"):
        sub.to_pandas()
    assert field_latlon_calls == 0


def test_fieldlist_to_pandas_space_view_skips_off_disk_nan(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    eccodes = pytest.importorskip("eccodes")
    import gribx

    def _encode_space_view(xp: float, yp: float, base: float) -> bytes:
        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "gridType", "space_view")
            eccodes.codes_set(gid, "Nx", 5)
            eccodes.codes_set(gid, "Ny", 5)
            eccodes.codes_set(gid, "latitudeOfSubSatellitePointInDegrees", 0.0)
            eccodes.codes_set(gid, "longitudeOfSubSatellitePointInDegrees", 9.5)
            eccodes.codes_set(gid, "dx", 3)
            eccodes.codes_set(gid, "dy", 3)
            eccodes.codes_set(gid, "XpInGridLengths", xp)
            eccodes.codes_set(gid, "YpInGridLengths", yp)
            eccodes.codes_set(gid, "NrInRadiusOfEarth", 6.6107)
            eccodes.codes_set_values(gid, base + np.arange(25, dtype=np.float64))
            return eccodes.codes_get_message(gid)
        finally:
            eccodes.codes_release(gid)

    raw_sv = _encode_space_view(2.0, 2.0, 100.0) + _encode_space_view(2.0, 2.0, 200.0)
    sv_path = tmp_path / "space_view.grib2"
    sv_path.write_bytes(raw_sv)
    fl_sv = gribx.open_fieldlist(sv_path)
    lats, lons = fl_sv[0].latlons()
    # Off-disk corner pixels must be NaN so naive np.argmin would fail
    assert not np.isfinite(lats.ravel()[0]) and not np.isfinite(lons.ravel()[0])

    df_sv = fl_sv.to_pandas(latitude=0.0, longitude=9.5)
    assert len(df_sv) == 2
    assert np.all(np.isfinite(df_sv["lat"].to_numpy()))
    assert np.all(np.isfinite(df_sv["lon"].to_numpy()))
    assert np.all(np.isfinite(df_sv["value"].to_numpy()))
    expected_sv = fl_sv.to_numpy(dtype="float64")[:, 2, 2]
    np.testing.assert_allclose(df_sv["value"].to_numpy(), expected_sv)

    # All-off-disk SpaceView crop must raise ValueError instead of returning NaN
    off_path = tmp_path / "space_view_off_disk.grib2"
    off_path.write_bytes(_encode_space_view(100.0, 100.0, 0.0))
    fl_off = gribx.open_fieldlist(off_path)
    with pytest.raises(ValueError, match="finite"):
        fl_off.to_pandas(latitude=0.0, longitude=9.5)


def test_fieldlist_extended_metadata_ops_stay_lazy_no_heavy_imports(tmp_path: Path) -> None:
    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "lazy_ext.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pythonpath_parts = [str(_REPO_SRC)]
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        pythonpath_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    code = f"""
import sys
import gribx
import gribx.fieldlist

fl = gribx.open_fieldlist({str(grib_path)!r})
ordered = fl.order_by(shortName=["z", "t"], level="descending")
uniq_sn = ordered.unique("shortName", sort=False)
uniq_pair = ordered.unique("shortName", "level")
levels = ordered.get("level")
assert uniq_sn[0] == "z" and "level" in uniq_pair and len(levels) == len(fl)
heavy = sorted({{"numpy", "xarray", "pandas", "dask"}} & set(sys.modules))
assert not heavy, f"heavy deps imported eagerly: {{heavy}}"
print("FIELDLIST_LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FIELDLIST_LAZY_OK" in proc.stdout


def test_field_table_bounded_repr_to_string_and_edge_cases() -> None:
    from gribx._repr import MAX_TABLE_ROWS, FieldTable

    cols = ("shortName", "typeOfLevel", "level", "dataDate")
    rows = [(f"p{i}", "isobaricInhPa", 100 + (i % 900), 20250101 + (i % 28)) for i in range(5000)]
    tbl = FieldTable(cols, rows, title="gribx.FieldList.ls", badges=("5000 rows", "5000 total"))

    # Programmatic access remains completely unclipped
    assert len(tbl) == 5000
    assert tbl.max_rows == MAX_TABLE_ROWS
    assert tbl[0] == rows[0]
    assert tbl[-1] == rows[-1]
    assert len(tbl["shortName"]) == 5000
    assert len(tbl[:3]) == 3
    assert len(tbl.to_dict()["shortName"]) == 5000

    # Bounded __repr__() and _repr_html_()
    text_out = repr(tbl)
    html_out = tbl._repr_html_()
    uncapped_html = FieldTable(
        cols,
        rows,
        title="gribx.FieldList.ls",
        badges=("5000 rows", "5000 total"),
        max_rows=None,
    )._repr_html_()

    omitted = 5000 - MAX_TABLE_ROWS
    assert f"... ({omitted} rows omitted)" in text_out
    assert f"... ({omitted} rows omitted)" in html_out
    assert "p0" in text_out and "p4999" in text_out
    assert "p2500" not in text_out
    assert "<td>p0</td>" in html_out and "<td>p4999</td>" in html_out
    assert "<td>p2500</td>" not in html_out
    # 1 header <tr> + MAX_TABLE_ROWS data <tr> + 1 omission <tr>
    assert html_out.count("<tr>") == MAX_TABLE_ROWS + 2
    assert len(html_out.encode("utf-8")) < len(uncapped_html.encode("utf-8")) * 0.1

    # to_string(max_rows=None) returns all rows with aligned headers
    full_text = tbl.to_string(max_rows=None)
    assert "omitted" not in full_text
    assert "p0" in full_text and "p2500" in full_text and "p4999" in full_text
    full_lines = full_text.splitlines()
    header_idx = next(
        i
        for i, line in enumerate(full_lines)
        if line.startswith("    ") and "shortName" in line and "dataDate" in line
    )
    assert set(full_lines[header_idx + 1].strip().replace(" ", "")) == {"-"}
    # 5000 data lines after header + separator
    assert len(full_lines) - (header_idx + 2) == 5000

    # to_string(max_rows=10) bounds to 10 preview rows (5 head + 5 tail)
    bounded_text = tbl.to_string(max_rows=10)
    assert "... (4990 rows omitted)" in bounded_text
    assert "p4 " in bounded_text and "p5 " not in bounded_text
    assert "p4995" in bounded_text and "p4994" not in bounded_text
    bounded_lines = bounded_text.splitlines()
    b_header_idx = next(
        i
        for i, line in enumerate(bounded_lines)
        if line.startswith("    ") and "shortName" in line and "dataDate" in line
    )
    # 5 head + 1 omission + 5 tail = 11 lines after header + separator
    assert len(bounded_lines) - (b_header_idx + 2) == 11

    # Combined display cap and subsetted total notice
    subset_tbl = FieldTable(cols, rows[:200], total=5000, max_rows=10)
    subset_text = repr(subset_tbl)
    subset_html = subset_tbl._repr_html_()
    assert "... (190 rows omitted)" in subset_text
    assert "... (4800 more)" in subset_text
    assert "... (190 rows omitted)" in subset_html
    assert "... (4800 more)" in subset_html

    # Edge cases: max_rows=0, max_rows=1, invalid max_rows
    zero_cap = FieldTable(cols, rows[:5], max_rows=0)
    assert "... (5 rows omitted)" in repr(zero_cap)
    assert "... (5 rows omitted)" in zero_cap._repr_html_()
    assert "p0" not in repr(zero_cap)

    one_cap = FieldTable(cols, rows[:2], max_rows=1)
    assert "... (1 row omitted)" in repr(one_cap)
    assert "p0" in repr(one_cap) and "p1" not in repr(one_cap)

    for bad_limit in (-1, -100):
        with pytest.raises(ValueError):
            FieldTable(cols, rows[:2], max_rows=bad_limit)
        with pytest.raises(ValueError):
            tbl.to_string(max_rows=bad_limit)
    for bad_type in (True, 1.5, "10"):
        with pytest.raises(TypeError):
            FieldTable(cols, rows[:2], max_rows=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            tbl.to_string(max_rows=bad_type)  # type: ignore[arg-type]

    # Zero-column table (both capped and uncapped) and empty table
    zero_col = FieldTable((), [(), (), ()], total=5, max_rows=2)
    zero_col_text = repr(zero_col)
    zero_col_html = zero_col._repr_html_()
    assert "... (1 row omitted)" in zero_col_text
    assert "... (2 more)" in zero_col_text
    assert "colspan='1'" in zero_col_html
    assert "... (1 row omitted)" in zero_col_html
    assert "... (2 more)" in zero_col_html

    empty_tbl = FieldTable(cols, (), empty_note="(no entries)")
    assert "(no entries)" in repr(empty_tbl)
    assert "(no entries)" in empty_tbl._repr_html_()

    # HTML escaping preserved under capping
    xss_rows = [(f"<script>{i}</script>", f"val&{i}") for i in range(10)]
    xss_tbl = FieldTable(("col<a>", "col&b"), xss_rows, max_rows=4)
    xss_html = xss_tbl._repr_html_()
    assert "<script>" not in xss_html
    assert "&lt;script&gt;0&lt;/script&gt;" in xss_html
    assert "&lt;script&gt;9&lt;/script&gt;" in xss_html
    assert "&lt;a&gt;" in xss_html
    assert "... (6 rows omitted)" in xss_html


def _write_alt_scan_grib_files(
    tmp_path: Path,
    *,
    prefix: str,
    n_files: int,
    ni: int,
    nj: int,
    base_temp: float,
    file_step: float,
    level_step: float,
    nan_target: tuple[int, int] | None = None,
) -> list[Path]:
    import gribx

    grid_alt = {**_make_grid(ni, nj), "alternativeRowScanning": 1}
    files: list[Path] = []
    for f_i in range(n_files):
        msgs: list[bytes] = []
        for lvl_i, lvl in enumerate((500, 850)):
            vals = _make_values(nj, ni, base_temp + f_i * file_step + lvl_i * level_step)
            if nan_target == (f_i, lvl_i):
                vals = vals.copy()
                vals[1, 2] = np.nan
            raw_vals = vals.copy()
            raw_vals[1::2, :] = raw_vals[1::2, ::-1]
            msgs.append(
                gribx.encode_grib2_message(
                    raw_vals.ravel(),
                    {
                        **grid_alt,
                        "shortName": "t",
                        "typeOfLevel": "isobaricInhPa",
                        "level": lvl,
                        "dataDate": 20240701 + f_i,
                        "dataTime": 0,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        p = tmp_path / f"{prefix}_{f_i}.grib2"
        p.write_bytes(b"".join(msgs))
        files.append(p)
    return files


def test_fieldlist_multifile_to_numpy_uses_decode_batch_multi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx
    from gribx import _gribx_rs

    ni, nj = 8, 6
    files = _write_alt_scan_grib_files(
        tmp_path,
        prefix="mf",
        n_files=4,
        ni=ni,
        nj=nj,
        base_temp=260.0,
        file_step=5.0,
        level_step=2.5,
        nan_target=(2, 1),
    )

    fl = gribx.open_fieldlist(files)
    # Interleave order across files to verify exact entry ordering
    interleaved = fl[::2] + fl[1::2]
    assert len(interleaved) == 8

    # Collect baseline output via serial per-index decode_batch fallback
    serial_refs: dict[tuple[str, bool, float, bool | None], np.ndarray] = {}
    cases: list[tuple[str, bool, float, bool | None]] = [
        ("float32", False, float("nan"), None),
        ("float64", False, float("nan"), None),
        ("float16", False, float("nan"), None),
        ("int32", False, -9999.0, True),
        ("float32", True, -999.0, False),
    ]
    with monkeypatch.context() as m:
        m.setattr(_gribx_rs, "decode_batch_multi", None)
        for dt, flat, mv, alt in cases:
            serial_refs[(dt, flat, mv, alt)] = interleaved.to_numpy(
                dtype=dt,
                flatten=flat,
                missing_value=mv,
                apply_alternative_row_scan=alt,
            )

    # Spy on _gribx_rs.decode_batch_multi and verify one call per to_numpy
    calls: list[tuple[int, str, bool]] = []
    orig_decode_multi = _gribx_rs.decode_batch_multi

    def spy_decode_multi(targets: Any, **kwargs: Any) -> np.ndarray:
        calls.append((len(targets), str(kwargs.get("dtype")), bool(kwargs.get("apply_alternative_row_scan"))))
        return orig_decode_multi(targets, **kwargs)

    monkeypatch.setattr(_gribx_rs, "decode_batch_multi", spy_decode_multi)

    for dt, flat, mv, alt in cases:
        calls.clear()
        got = interleaved.to_numpy(
            dtype=dt,
            flatten=flat,
            missing_value=mv,
            apply_alternative_row_scan=alt,
        )
        expected = serial_refs[(dt, flat, mv, alt)]
        assert len(calls) == 1, f"expected single decode_batch_multi call for dtype={dt}, got {calls}"
        assert calls[0][0] == len(interleaved)
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        np.testing.assert_array_equal(got, expected)

    # Verify single-source non-catalog fast path still uses idx.decode_batch directly
    single_fl = gribx.open_fieldlist(files[0])
    calls.clear()
    single_arr = single_fl.to_numpy(dtype="float32")
    assert calls == []
    assert single_arr.shape == (2, nj, ni)


def test_fieldlist_catalog_query_uses_decode_batch_multi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx
    from gribx import _gribx_rs

    ni, nj = 8, 5
    grid = _make_grid(ni, nj)
    data_dir = tmp_path / "cat_data"
    data_dir.mkdir()
    for f_i in range(4):
        msgs = []
        for sn, base in (("t", 270.0 + f_i * 3.0), ("u", 10.0 + f_i)):
            vals = _make_values(nj, ni, base)
            msgs.append(
                gribx.encode_grib2_message(
                    vals.ravel(),
                    {
                        **grid,
                        "shortName": sn,
                        "typeOfLevel": "isobaricInhPa",
                        "level": 500,
                        "dataDate": 20240701 + f_i,
                        "dataTime": 0,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        (data_dir / f"day_{f_i}.grib2").write_bytes(b"".join(msgs))

    db_path = tmp_path / "cat.sqlite"
    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        # Baseline serial outputs
        with monkeypatch.context() as m:
            m.setattr(_gribx_rs, "decode_batch_multi", None)
            fl_ref = cat.query(shortName="t", order_by="dataDate")
            ref_np = fl_ref.to_numpy(dtype="float32")
            ref_vals = fl_ref.values
            ref_data = fl_ref.data(dtype="float64")
            ref_df = fl_ref.to_pandas()

        calls: list[int] = []
        orig_decode_multi = _gribx_rs.decode_batch_multi

        def spy_decode_multi(targets: Any, **kwargs: Any) -> np.ndarray:
            calls.append(len(targets))
            return orig_decode_multi(targets, **kwargs)

        monkeypatch.setattr(_gribx_rs, "decode_batch_multi", spy_decode_multi)

        # Fresh lazy catalog query -> materialize + single decode_batch_multi call per extraction
        fl_multi = cat.query(shortName="t", order_by="dataDate")
        assert len(fl_multi) == 4

        calls.clear()
        got_np = fl_multi.to_numpy(dtype="float32")
        assert calls == [4]
        np.testing.assert_array_equal(got_np, ref_np)

        calls.clear()
        got_vals = fl_multi.values
        assert calls == [4]
        np.testing.assert_array_equal(got_vals, ref_vals)

        calls.clear()
        got_data = fl_multi.data(dtype="float64")
        assert calls == [4]
        np.testing.assert_array_equal(got_data, ref_data)

        calls.clear()
        got_df = fl_multi.to_pandas()
        assert calls == [4]
        assert list(got_df.columns) == list(ref_df.columns)
        np.testing.assert_array_equal(got_df["value"].to_numpy(), ref_df["value"].to_numpy())

        # Single-file catalog query -> single (idx, entry_alt) group uses idx.decode_batch directly
        fl_one_file = cat.query(dataDate=20240701)
        assert len(fl_one_file) == 2
        calls.clear()
        one_arr = fl_one_file.to_numpy(dtype="float32")
        assert calls == []
        assert one_arr.shape == (2, nj, ni)


def test_fieldlist_mixed_remote_and_row_scan_preserves_order_and_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx
    from gribx import _gribx_rs

    class _DuckRemoteIndex:
        """Duck-typed RemoteGribIndex wrapper that is NOT an instance of _gribx_rs.GribIndex."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.decode_batch_calls: list[tuple[list[int], bool]] = []

        def __len__(self) -> int:
            return len(self._inner)

        def meta_one(self, idx: int) -> dict[str, Any]:
            return self._inner.meta_one(idx)

        def metadata(self) -> list[dict[str, Any]]:
            return self._inner.metadata()

        def decode_one(self, idx: int, **kwargs: Any) -> np.ndarray:
            return self._inner.decode_one(idx, **kwargs)

        def decode_batch(self, indices: list[int], **kwargs: Any) -> np.ndarray:
            self.decode_batch_calls.append((list(indices), bool(kwargs.get("apply_alternative_row_scan"))))
            return self._inner.decode_batch(indices, **kwargs)

        def raw_message_bytes(self, idx: int) -> bytes:
            return self._inner.raw_message_bytes(idx)

        def sub_index(self, idx: int) -> int:
            return self._inner.sub_index(idx)

    # Part A: Mixed local GribIndex (2 handles) + duck-typed RemoteGribIndex (1 handle)
    ni, nj = 8, 6  # 48 points
    local_paths = _write_alt_scan_grib_files(
        tmp_path,
        prefix="mix",
        n_files=3,
        ni=ni,
        nj=nj,
        base_temp=250.0,
        file_step=10.0,
        level_step=3.0,
    )

    fl_l0 = gribx.open_fieldlist(local_paths[0])
    fl_l1 = gribx.open_fieldlist(local_paths[1])
    duck_remote = _DuckRemoteIndex(gribx.GribIndex.open(str(local_paths[2])))
    fl_remote = gribx.FieldList.from_grib_index(duck_remote)

    # Interleave local0, remote, local1, local0, remote, local1
    mixed_fl = fl_l0[0:1] + fl_remote[0:1] + fl_l1[0:1] + fl_l0[1:2] + fl_remote[1:2] + fl_l1[1:2]
    assert len(mixed_fl) == 6

    with monkeypatch.context() as m:
        m.setattr(_gribx_rs, "decode_batch_multi", None)
        ref_mixed = mixed_fl.to_numpy(dtype="float32")

    duck_remote.decode_batch_calls.clear()
    multi_calls: list[tuple[int, bool]] = []
    orig_decode_multi = _gribx_rs.decode_batch_multi

    def spy_decode_multi(targets: Any, **kwargs: Any) -> np.ndarray:
        for handle, _ in targets:
            assert isinstance(handle, _gribx_rs.GribIndex)
        multi_calls.append((len(targets), bool(kwargs.get("apply_alternative_row_scan"))))
        return orig_decode_multi(targets, **kwargs)

    monkeypatch.setattr(_gribx_rs, "decode_batch_multi", spy_decode_multi)

    got_mixed = mixed_fl.to_numpy(dtype="float32")
    assert multi_calls == [(4, True)]
    assert duck_remote.decode_batch_calls == [([0, 1], True)]
    np.testing.assert_array_equal(got_mixed, ref_mixed)

    # Part B: Mixed 1D (HEALPix Nside=2 -> 48 pts) and 2D (6x8 regular_ll with alt_scan -> 48 pts)
    # under flatten=True and apply_alternative_row_scan=None
    hp_paths: list[Path] = []
    for f_i in range(2):
        vals_1d = np.round(100.0 + f_i * 20.0 + np.arange(48, dtype=np.float64) * 0.25, 2)
        raw_1d = gribx.encode_grib2_message(
            vals_1d,
            {
                "gridType": "healpix",
                "Nside": 2,
                "orderingConvention": "ring",
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240710 + f_i,
                "dataTime": 0,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
        p = tmp_path / f"hp_{f_i}.grib2"
        p.write_bytes(raw_1d)
        hp_paths.append(p)

    fl_hp0 = gribx.open_fieldlist(hp_paths[0])
    fl_hp1 = gribx.open_fieldlist(hp_paths[1])
    assert fl_hp0[0].shape == (48,)
    assert fl_l0[0].shape == (6, 8)

    # Interleave 2D, 1D, 2D, 1D across 4 distinct local files
    mixed_dim_fl = fl_l0[0:1] + fl_hp0[0:1] + fl_l1[0:1] + fl_hp1[0:1]

    with monkeypatch.context() as m:
        m.setattr(_gribx_rs, "decode_batch_multi", None)
        ref_mixed_dim = mixed_dim_fl.to_numpy(dtype="float64", flatten=True, apply_alternative_row_scan=None)

    multi_calls.clear()
    got_mixed_dim = mixed_dim_fl.to_numpy(dtype="float64", flatten=True, apply_alternative_row_scan=None)
    # 2 multi-handle local buckets: one with alt_scan=True (2D files), one with alt_scan=False (1D files)
    assert sorted(multi_calls) == [(2, False), (2, True)]
    assert got_mixed_dim.shape == (4, 48)
    np.testing.assert_array_equal(got_mixed_dim, ref_mixed_dim)


def test_sel_and_order_by_remapping_composite_predicates_and_zero_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    import gribx

    items = _encode_heterogeneous_messages()
    grib_path = tmp_path / "remapping_core.grib"
    grib_path.write_bytes(b"".join(raw for _, _, raw in items))
    fl = gribx.open_fieldlist(grib_path)
    sub_g2 = fl.sel(edition=2, step=0.0)
    assert len(sub_g2) == 6

    # Ensure neither sel nor order_by ever decodes Section 7 payloads
    def fail_decode(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("remapping sel/order_by must not decode Section 7")

    monkeypatch.setattr(gribx.GribIndex, "decode_one", fail_decode)
    monkeypatch.setattr(gribx.GribIndex, "decode_batch", fail_decode)

    # Track meta_one() calls to guarantee indexed remapping stays zero-meta_one
    meta_one_calls: list[int] = []
    orig_meta_one = gribx.GribIndex.meta_one

    def spy_meta_one(self: Any, idx: int) -> dict[str, Any]:
        meta_one_calls.append(idx)
        return orig_meta_one(self, idx)

    monkeypatch.setattr(gribx.GribIndex, "meta_one", spy_meta_one)

    remap = {"param_level": "{shortName}_{level:.0f}"}

    # 1. Scalar, non-Cartesian list, regex, callable, format spec, and constant templates
    sel_scalar = sub_g2.sel(param_level="t_850", remapping=remap)
    assert sel_scalar.metadata("shortName", "level") == [("t", 850)]

    sel_list = sub_g2.sel(param_level=["t_850", "z_200"], remapping=remap)
    assert sorted(sel_list.metadata("shortName", "level")) == [("t", 850), ("z", 200)]

    sel_regex = sub_g2.sel(param_level=re.compile(r"^z_(200|850)$"), remapping=remap)
    assert sorted(sel_regex.metadata("shortName", "level")) == [("z", 200), ("z", 850)]

    sel_callable = sub_g2.sel(param_level=lambda v: v.endswith("_500"), remapping=remap)
    assert sorted(sel_callable.metadata("shortName", "level")) == [("t", 500), ("z", 500)]

    sel_fmt = sub_g2.sel(
        {"param_ed": "t_02"},
        remapping={"param_ed": "{shortName}_{edition:02d}"},
    )
    assert sorted(sel_fmt.metadata("shortName", "level")) == [("t", 200), ("t", 500), ("t", 850)]

    sel_float_raw = sub_g2.sel(
        param_level="t_500.0",
        remapping={"param_level": "{shortName}_{level}"},
    )
    assert sel_float_raw.metadata("shortName", "level") == [("t", 500)]

    sel_const = sub_g2.sel(tag="const", remapping={"tag": "const"})
    assert len(sel_const) == len(sub_g2)
    assert len(sub_g2.sel(tag="other", remapping={"tag": "const"})) == 0

    # 2. Shadowed real GRIB key skips Rust raw-key pushdown and takes precedence
    sel_shadow = sub_g2.sel(
        shortName=["t_850", "z_500"],
        remapping={"shortName": "{shortName}_{level:.0f}"},
    )
    assert sorted(sel_shadow.metadata("shortName", "level")) == [("t", 850), ("z", 500)]

    # Combine shadowed remapped key with raw scalar (Rust pushdown) and raw slice
    sel_combo = sub_g2.sel(
        shortName="t_500",
        level=slice(200, 600),
        edition=2,
        remapping={"shortName": "{shortName}_{level:.0f}"},
    )
    assert sel_combo.metadata("shortName", "level") == [("t", 500)]

    # 3. Unused remapping entries must not trigger extra key lookups or fallback
    sel_unused = sub_g2.sel(
        param_level="t_200",
        remapping={"param_level": "{shortName}_{level:.0f}", "unused": "{doesNotExist}"},
    )
    assert sel_unused.metadata("shortName", "level") == [("t", 200)]

    # All indexed remapping queries above must have made zero meta_one() calls
    assert meta_one_calls == []

    # 4. Missing / "undef" source keys yield None (never "None" or "undef"), no attribute traversal
    assert len(sub_g2.sel(k="t_None", remapping={"k": "{shortName}_{nonexistentKey}"})) == 0
    assert len(sub_g2.sel(k="t_undef", remapping={"k": "{shortName}_{number}"})) == 0
    assert len(sub_g2.sel(k=None, remapping={"k": "{shortName}_{nonexistentKey}"})) == len(sub_g2)
    assert len(sub_g2.sel(k=None, remapping={"k": "{shortName.__class__}"})) == len(sub_g2)
    assert len(sub_g2.sel(k=str(str), remapping={"k": "{shortName.__class__}"})) == 0

    # 5. order_by with remapping: positional, descending, kwargs custom list, dict form, shadowed key
    ord_pos = sub_g2.order_by("param_level", ascending=False, remapping=remap)
    assert ord_pos.metadata("shortName", "level") == [
        ("z", 850),
        ("z", 500),
        ("z", 200),
        ("t", 850),
        ("t", 500),
        ("t", 200),
    ]

    custom_order = ["z_200", "t_850", "z_850"]
    ord_kw = sub_g2.order_by(param_level=custom_order, remapping=remap)
    assert ord_kw.metadata("shortName", "level")[:3] == [("z", 200), ("t", 850), ("z", 850)]

    ord_dict = sub_g2.order_by({"param_level": custom_order}, remapping=remap)
    assert ord_dict.metadata("shortName", "level") == ord_kw.metadata("shortName", "level")

    ord_shadow = sub_g2.order_by(
        shortName=["z_200", "t_500"],
        remapping={"shortName": "{shortName}_{level:.0f}"},
    )
    assert ord_shadow.metadata("shortName", "level")[:2] == [("z", 200), ("t", 500)]

    # Verify single _eval_keys_per_entry call and unused remapping entries excluded
    eval_calls: list[list[str]] = []
    orig_eval = gribx.FieldList._eval_keys_per_entry

    def spy_eval(self: Any, keys: Any, *, default: Any = None) -> list[tuple[Any, ...]]:
        eval_calls.append(list(keys))
        return orig_eval(self, keys, default=default)

    monkeypatch.setattr(gribx.FieldList, "_eval_keys_per_entry", spy_eval)
    ord_single = sub_g2.order_by(
        "param_level",
        "level",
        remapping={"param_level": "{shortName}_{level:.0f}", "unused": "{nonexistent}"},
    )
    assert len(ord_single) == 6
    assert eval_calls == [["shortName", "level"]]

    # Empty FieldList + remapping works and still validates invalid remapping
    empty_fl = gribx.FieldList()
    assert len(empty_fl.sel(param_level="t_850", remapping=remap)) == 0
    assert len(empty_fl.order_by("param_level", remapping=remap)) == 0

    # 6. Validation errors (TypeError / ValueError) for both sel and order_by
    for fn in (
        lambda r: sub_g2.sel(param_level="t_850", remapping=r),
        lambda r: sub_g2.order_by("param_level", remapping=r),
        lambda r: empty_fl.sel(param_level="t_850", remapping=r),
        lambda r: empty_fl.order_by("param_level", remapping=r),
    ):
        with pytest.raises(TypeError):
            fn(["param_level"])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fn({1: "{shortName}"})  # type: ignore[dict-item]
        with pytest.raises(TypeError):
            fn({"param_level": 123})  # type: ignore[dict-item]
        with pytest.raises(ValueError):
            fn({"param_level": "{}"})
        with pytest.raises(ValueError):
            fn({"param_level": "{0}_{1}"})
        with pytest.raises(ValueError):
            fn({"param_level": "{shortName"})
        with pytest.raises(ValueError):
            fn({"param_level": "{level:{width}}"})


def test_remapping_catalog_lazy_and_multi_source_fieldlist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gribx

    ni, nj = 8, 5
    grid = _make_grid(ni, nj)
    data_dir = tmp_path / "remap_cat"
    data_dir.mkdir()
    paths: list[Path] = []
    for day_offset, level in ((0, 500), (1, 850)):
        msgs = []
        for sn, base in (("t", 270.0 + day_offset), ("z", 5000.0 + day_offset)):
            vals = _make_values(nj, ni, base)
            msgs.append(
                gribx.encode_grib2_message(
                    vals.ravel(),
                    {
                        **grid,
                        "shortName": sn,
                        "typeOfLevel": "isobaricInhPa",
                        "level": level,
                        "dataDate": 20240701 + day_offset,
                        "dataTime": 0,
                        "step": 0,
                    },
                    packing="simple",
                    bits_per_value=16,
                )
            )
        p = data_dir / f"day_{day_offset}.grib2"
        p.write_bytes(b"".join(msgs))
        paths.append(p)

    remap = {"param_level": "{shortName}_{level:.0f}"}

    # 1. Catalog-lazy FieldList: sel and order_by with remapping & shadowed key
    db_path = tmp_path / "remap_cat.sqlite"
    with gribx.GribCatalog.build(data_dir, db_path) as cat:
        cat_fl = cat.query()
        assert len(cat_fl) == 4

        cat_sel = cat_fl.sel(param_level=["t_500", "z_850"], remapping=remap)
        assert sorted(cat_sel.metadata("shortName", "level")) == [("t", 500), ("z", 850)]

        cat_shadow = cat_fl.sel(
            shortName="z_500",
            remapping={"shortName": "{shortName}_{level:.0f}"},
        )
        assert cat_shadow.metadata("shortName", "level") == [("z", 500)]

        cat_missing = cat_fl.sel(k=None, remapping={"k": "{shortName}_{missingKey}"})
        assert len(cat_missing) == 4

        cat_ord = cat_fl.order_by(
            param_level=["z_850", "t_500", "z_500", "t_850"],
            remapping=remap,
        )
        assert cat_ord.metadata("shortName", "level") == [
            ("z", 850),
            ("t", 500),
            ("z", 500),
            ("t", 850),
        ]

        # 2. Mixed multi-source FieldList (indexed source + catalog-lazy source)
        fl0 = gribx.open_fieldlist(paths[0])
        mixed_fl = fl0 + cat.query(dataDate=20240702)
        assert len(mixed_fl) == 4
        mixed_sel = mixed_fl.sel(param_level=["t_500", "z_850"], remapping=remap)
        assert sorted(mixed_sel.metadata("shortName", "level")) == [("t", 500), ("z", 850)]

        mixed_ord = mixed_fl.order_by("param_level", ascending=False, remapping=remap)
        assert mixed_ord.metadata("shortName", "level") == [
            ("z", 850),
            ("z", 500),
            ("t", 850),
            ("t", 500),
        ]

    # 3. Non-catalog fallback path (when build_field_index returns None)
    fl_multi = gribx.open_fieldlist(paths[0]) + gribx.open_fieldlist(paths[1])
    monkeypatch.setattr(gribx.GribIndex, "build_field_index", lambda *_a, **_kw: None)
    fb_sel = fl_multi.sel(
        shortName=["t_850", "z_500"],
        remapping={"shortName": "{shortName}_{level:.0f}"},
    )
    assert sorted(fb_sel.metadata("shortName", "level")) == [("t", 850), ("z", 500)]


def test_fieldlist_single_source_mixed_1d_and_2d_alt_scan_flatten(tmp_path: Path) -> None:
    import gribx

    ni, nj = 8, 6  # 48 points
    grid_alt = {**_make_grid(ni, nj), "alternativeRowScanning": 1}

    def _encode_1d(seq: int) -> tuple[np.ndarray, bytes]:
        vals = np.round(100.0 + seq * 25.0 + np.arange(48, dtype=np.float64) * 0.25, 2)
        raw = gribx.encode_grib2_message(
            vals,
            {
                "gridType": "healpix",
                "Nside": 2,
                "orderingConvention": "ring",
                "shortName": "t",
                "typeOfLevel": "surface",
                "level": 0,
                "dataDate": 20240710 + seq,
                "dataTime": 0,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
        return vals, raw

    def _encode_2d_alt(seq: int) -> tuple[np.ndarray, bytes]:
        logical = _make_values(nj, ni, 250.0 + seq * 15.0)
        snaked = logical.copy()
        snaked[1::2, :] = snaked[1::2, ::-1]
        raw = gribx.encode_grib2_message(
            snaked.ravel(),
            {
                **grid_alt,
                "shortName": "t",
                "typeOfLevel": "isobaricInhPa",
                "level": 500 + seq * 100,
                "dataDate": 20240710 + seq,
                "dataTime": 0,
                "step": 0,
            },
            packing="simple",
            bits_per_value=16,
        )
        return logical.ravel(), raw

    v1d_a, m1d_a = _encode_1d(0)
    v1d_b, m1d_b = _encode_1d(1)
    v2d_a, m2d_a = _encode_2d_alt(0)
    v2d_b, m2d_b = _encode_2d_alt(1)

    class _SingleSourceSpy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.calls: list[tuple[list[int], bool]] = []

        def __len__(self) -> int:
            return len(self._inner)

        def metadata(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.metadata(*args, **kwargs)

        def meta_one(self, idx: int) -> Any:
            return self._inner.meta_one(idx)

        def decode_one(self, idx: int, **kwargs: Any) -> np.ndarray:
            return self._inner.decode_one(idx, **kwargs)

        def decode_batch(self, indices: list[int], **kwargs: Any) -> np.ndarray:
            self.calls.append((list(indices), bool(kwargs.get("apply_alternative_row_scan"))))
            return self._inner.decode_batch(indices, **kwargs)

        def raw_message_bytes(self, idx: int) -> bytes:
            return self._inner.raw_message_bytes(idx)

        def sub_index(self, idx: int) -> int:
            return self._inner.sub_index(idx)

    # Test both [1D, 2D] and [2D, 1D] orders in single GRIB2 files
    for order_name, payloads, expected_rows in (
        ("1d_then_2d", [m1d_a, m2d_a], [v1d_a, v2d_a]),
        ("2d_then_1d", [m2d_a, m1d_a], [v2d_a, v1d_a]),
        ("interleaved", [m1d_a, m2d_a, m1d_b, m2d_b], [v1d_a, v2d_a, v1d_b, v2d_b]),
    ):
        grib_path = tmp_path / f"single_{order_name}.grib2"
        grib_path.write_bytes(b"".join(payloads))

        fl = gribx.open_fieldlist(grib_path)
        assert len(fl._sources) == 1
        got = fl.to_numpy(dtype="float64", flatten=True)
        assert got.shape == (len(payloads), 48)
        for i, exp in enumerate(expected_rows):
            per_entry = fl[i].to_numpy(dtype="float64").ravel()
            np.testing.assert_array_equal(got[i], per_entry)
            np.testing.assert_allclose(got[i], exp, atol=0.05)

        spy = _SingleSourceSpy(gribx.GribIndex.open(str(grib_path)))
        spy_fl = gribx.FieldList.from_grib_index(spy)
        spy_got = spy_fl.to_numpy(dtype="float64", flatten=True)
        np.testing.assert_array_equal(spy_got, got)
        assert len(spy.calls) == 2
        assert {alt for _, alt in spy.calls} == {False, True}

        # Explicit apply_alternative_row_scan=False keeps single-batch fast path
        spy.calls.clear()
        _ = spy_fl.to_numpy(dtype="float64", flatten=True, apply_alternative_row_scan=False)
        assert spy.calls == [(list(range(len(payloads))), False)]

        if order_name == "interleaved":
            # Homogeneous 1D-only or 2D-only subsets keep single-batch fast path
            spy.calls.clear()
            got_1d_only = spy_fl[[0, 2]].to_numpy(dtype="float64", flatten=True)
            assert spy.calls == [([0, 2], False)]
            np.testing.assert_array_equal(got_1d_only, got[[0, 2]])

            spy.calls.clear()
            got_2d_only = spy_fl[[1, 3]].to_numpy(dtype="float64", flatten=True)
            assert spy.calls == [([1, 3], True)]
            np.testing.assert_array_equal(got_2d_only, got[[1, 3]])
