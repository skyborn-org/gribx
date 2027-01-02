"""Comprehensive tests for file-path multi-message template cloning in to_grib and streaming GribWriter."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _extract_grib2_sections(raw: bytes) -> dict[int, bytes]:
    assert raw[:4] == b"GRIB"
    assert raw[-4:] == b"7777"
    sections: dict[int, bytes] = {0: raw[:16]}
    pos = 16
    end = len(raw) - 4
    while pos < end:
        sec_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        sec_num = raw[pos + 4]
        sections[sec_num] = raw[pos : pos + sec_len]
        pos += sec_len
    assert pos == end
    return sections


def _inject_sec2(raw: bytes, payload: bytes) -> bytes:
    secs = _extract_grib2_sections(raw)
    secs[2] = struct.pack(">IB", 5 + len(payload), 2) + payload
    ordered = [secs[0]] + [secs[n] for n in sorted(secs) if n > 0] + [b"7777"]
    out = bytearray(b"".join(ordered))
    out[8:16] = struct.pack(">Q", len(out))
    return bytes(out)


def _grid_meta(ni: int = 6, nj: int = 4) -> dict[str, object]:
    return {
        "centre": "ecmf",
        "dataDate": 20250201,
        "dataTime": 1200,
        "gridType": "regular_ll",
        "Ni": ni,
        "Nj": nj,
        "latitudeOfFirstGridPointInDegrees": 45.0,
        "latitudeOfLastGridPointInDegrees": 30.0,
        "longitudeOfFirstGridPointInDegrees": 10.0,
        "longitudeOfLastGridPointInDegrees": 35.0,
        "iDirectionIncrementInDegrees": 5.0,
        "jDirectionIncrementInDegrees": 5.0,
        "iScansNegatively": 0,
        "jScansPositively": 0,
    }


def _build_multivar_template_file(
    path: Path,
    *,
    ni: int = 6,
    nj: int = 4,
    levels: tuple[int, ...] = (850, 500),
    variables: tuple[str, ...] = ("t", "u", "z"),
    interleaved: bool = False,
    packing: str = "simple",
    bits_per_value: int = 16,
    sec2_tag: bytes | None = None,
) -> bytes:
    base = _grid_meta(ni=ni, nj=nj)
    chunks: list[bytes] = []
    if interleaved:
        pairs = [(lvl, var) for lvl in levels for var in variables]
    else:
        pairs = [(lvl, var) for var in variables for lvl in levels]

    for idx, (lvl, var) in enumerate(pairs):
        vals = np.full((nj, ni), 250.0 + idx, dtype=np.float64)
        msg = gribx.encode_grib2(
            vals,
            **base,
            shortName=var,
            typeOfLevel="isobaricInhPa",
            level=lvl,
            stepUnits=1,
            startStep=6,
            endStep=6,
            packing=packing,
            bits_per_value=bits_per_value,
        )
        if sec2_tag is not None:
            msg = _inject_sec2(msg, sec2_tag + f"-{var}-{lvl}".encode("ascii"))
        chunks.append(msg)

    raw = b"".join(chunks)
    path.write_bytes(raw)
    return raw


def test_lazy_import_gribwriter_and_zero_xarray_on_numpy_write(tmp_path: Path) -> None:
    assert "GribWriter" in gribx.__all__
    assert "GribWriter" in dir(gribx)

    repo_src = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}{os.pathsep}{existing}" if existing else str(repo_src)

    out_file = tmp_path / "lazy_write.grib2"
    code = f"""
import sys
import gribx
assert "xarray" not in sys.modules
assert "numpy" not in sys.modules
from gribx import GribWriter
assert "xarray" not in sys.modules
import numpy as np
vals = np.linspace(260.0, 290.0, 12, dtype=np.float32).reshape(3, 4)
with GribWriter({str(out_file)!r}) as w:
    w.write(
        vals,
        shortName="t",
        typeOfLevel="surface",
        level=0,
        dataDate=20250101,
        dataTime=0,
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=30.0,
        iDirectionIncrementInDegrees=10.0,
        jDirectionIncrementInDegrees=10.0,
    )
assert "xarray" not in sys.modules, "GribWriter.write should not import xarray"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    idx = gribx.GribIndex.open(str(out_file))
    assert len(idx) == 1
    assert idx.meta_one(0)["shortName"] == "t"


def test_to_grib_multimessage_file_template_cloning_interleaved_and_nan(tmp_path: Path) -> None:
    tpl_path = tmp_path / "tpl_interleaved.grib2"
    _build_multivar_template_file(
        tpl_path,
        ni=6,
        nj=4,
        levels=(850, 500),
        variables=("t", "u", "z"),
        interleaved=True,
        packing="ccsds",
        bits_per_value=16,
        sec2_tag=b"custom-sec2",
    )

    lats = np.array([45.0, 40.0, 35.0, 30.0])
    lons = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    levels = np.array([850.0, 500.0])

    rng = np.random.default_rng(123)
    t_vals = 260.0 + 25.0 * rng.random((2, 4, 6))
    t_vals[0, 1, 2] = np.nan
    t_vals[1, 3, 5] = np.nan
    u_vals = -10.0 + 20.0 * rng.random((2, 4, 6))
    z_vals = 50000.0 + 3000.0 * rng.random((2, 4, 6))

    ds = xr.Dataset(
        {
            "t": xr.DataArray(
                t_vals,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
            ),
            "u": xr.DataArray(
                u_vals,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
            ),
            "z": xr.DataArray(
                z_vals,
                dims=("isobaricInhPa", "latitude", "longitude"),
                coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
            ),
        }
    )

    out_path = tmp_path / "cloned_from_file.grib2"
    sidecar_path = tmp_path / "cloned_from_file.jump.json"
    jis = gribx.to_grib(
        ds,
        out_path,
        template=tpl_path,
        grib_keys={"dataDate": 20260601},
        key_overrides={"centre": "kwbc"},
        jump_info_path=sidecar_path,
        return_jump_info=True,
    )
    assert jis is not None and len(jis) == 6
    assert sidecar_path.exists()

    idx = gribx.GribIndex.open(str(out_path))
    assert len(idx) == 6
    metas = idx.metadata()
    assert [m["shortName"] for m in metas] == ["t", "t", "u", "u", "z", "z"]
    assert [m["level"] for m in metas] == [850, 500, 850, 500, 850, 500]
    for m in metas:
        assert m["centre"] == "kwbc"
        assert m["dataDate"] == 20260601
        assert m["packingType"] == "grid_ccsds"
        assert m["bitsPerValue"] == 16

    # Check Section 2 and Section 3 verbatim preservation against matching template messages
    tpl_idx = gribx.GribIndex.open(str(tpl_path))
    tpl_bytes = tpl_path.read_bytes()
    out_bytes = out_path.read_bytes()
    t_tpl_sub = [tpl_idx.meta_one(i) for i in (0, 3)]
    for out_i, tpl_meta in enumerate(t_tpl_sub):
        o_meta = metas[out_i]
        o_msg = out_bytes[o_meta["msgOffset"] : o_meta["msgOffset"] + o_meta["msgLen"]]
        t_msg = tpl_bytes[tpl_meta["msgOffset"] : tpl_meta["msgOffset"] + tpl_meta["msgLen"]]
        o_secs = _extract_grib2_sections(o_msg)
        t_secs = _extract_grib2_sections(t_msg)
        assert o_secs[2] == t_secs[2]
        assert o_secs[3] == t_secs[3]

    # Round-trip decode with NaN bitmap verification
    ds_back = xr.open_dataset(out_path, engine="gribx").load()
    np.testing.assert_array_equal(np.isnan(ds_back["t"].values), np.isnan(t_vals))
    np.testing.assert_allclose(ds_back["t"].values, t_vals, atol=2e-2, equal_nan=True)
    np.testing.assert_allclose(ds_back["u"].values, u_vals, atol=2e-2)
    np.testing.assert_allclose(ds_back["z"].values, z_vals, atol=5.0)


def test_to_grib_template_file_strict_subset_variables_and_append(tmp_path: Path) -> None:
    tpl_path = tmp_path / "tpl.grib2"
    _build_multivar_template_file(
        tpl_path,
        ni=6,
        nj=4,
        levels=(1000, 850, 500),
        variables=("t", "u"),
        packing="simple",
        bits_per_value=16,
    )

    lats = np.array([45.0, 40.0, 35.0, 30.0])
    lons = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    ds_sub = xr.Dataset(
        {
            "t": xr.DataArray(
                np.full((2, 4, 6), 275.0),
                dims=("t_level", "lat", "lon"),
                coords={"lat": lats, "lon": lons},
            ),
            "u": xr.DataArray(
                np.linspace(5.0, 25.0, 3 * 4 * 6, dtype=np.float64).reshape(3, 4, 6),
                dims=("isobaricInhPa", "lat", "lon"),
                coords={"isobaricInhPa": [1000.0, 850.0, 500.0], "lat": lats, "lon": lons},
            ),
        }
    )

    # strict=True rejects 2 fields vs 3 template messages for 't'
    bad_out = tmp_path / "should_not_exist.grib2"
    with pytest.raises(ValueError, match="strict=True"):
        gribx.to_grib(ds_sub, bad_out, template=str(tpl_path), strict=True)
    assert not bad_out.exists()

    # variables=["u"] ignores non-selected 't' template messages even with strict=True
    u_only_out = tmp_path / "u_only.grib2"
    gribx.to_grib(
        ds_sub,
        u_only_out,
        template=tpl_path,
        variables=["u"],
        strict=True,
        packing="complex",
        bits_per_value=20,
        decimal_scale_factor=1,
    )
    u_idx = gribx.GribIndex.open(str(u_only_out))
    assert len(u_idx) == 3
    assert [m["shortName"] for m in u_idx.metadata()] == ["u", "u", "u"]
    assert all(m["packingType"] == "grid_complex" for m in u_idx.metadata())
    assert all(0 < m["bitsPerValue"] <= 20 for m in u_idx.metadata())
    u_raw = u_only_out.read_bytes()
    u0_meta = u_idx.meta_one(0)
    u0_secs = _extract_grib2_sections(u_raw[u0_meta["msgOffset"] : u0_meta["msgOffset"] + u0_meta["msgLen"]])
    assert struct.unpack(">h", u0_secs[5][17:19])[0] == 1  # decimal_scale_factor=1 honored

    # strict=False allows leading subset (2 levels out of 3 for 't') and append=True appends cleanly
    da_t_2 = xr.DataArray(
        np.full((2, 4, 6), 275.0),
        dims=("isobaricInhPa", "lat", "lon"),
        coords={"isobaricInhPa": [1000.0, 850.0], "lat": lats, "lon": lons},
        name="t",
    )
    gribx.to_grib(
        da_t_2,
        u_only_out,
        template=tpl_path,
        strict=False,
        append=True,
    )
    appended_idx = gribx.GribIndex.open(str(u_only_out))
    assert len(appended_idx) == 5
    assert [m["shortName"] for m in appended_idx.metadata()] == ["u", "u", "u", "t", "t"]
    assert [m["level"] for m in appended_idx.metadata()] == [1000, 850, 500, 1000, 850]

    # Too many fields exceeds template even with strict=False
    ds_too_many = xr.DataArray(
        np.zeros((4, 4, 6)),
        dims=("isobaricInhPa", "lat", "lon"),
        coords={"isobaricInhPa": [1000.0, 850.0, 500.0, 200.0], "lat": lats, "lon": lons},
        name="t",
    )
    with pytest.raises(ValueError, match="exceeding"):
        gribx.to_grib(ds_too_many, tmp_path / "too_many.grib2", template=tpl_path, strict=False)

    # Missing variable in template raises ValueError
    da_unknown = xr.DataArray(np.zeros((4, 6)), dims=("latitude", "longitude"), name="q")
    with pytest.raises(ValueError, match="no template messages matched"):
        gribx.to_grib(da_unknown, tmp_path / "missing_var.grib2", template=tpl_path)


def test_to_grib_template_file_values_layout_paramid_and_grib1(tmp_path: Path) -> None:
    # 1. Reduced Gaussian ('values' 1D layout) + paramId matching
    pl = [4, 8, 8, 4]
    n_pts = sum(pl)
    rgg_tpl = tmp_path / "rgg_tpl.grib2"
    m0 = gribx.encode_grib2(
        np.linspace(260.0, 300.0, n_pts),
        centre="ecmf",
        shortName="t",
        typeOfLevel="surface",
        level=0,
        gridType="reduced_gg",
        N=2,
        pl=pl,
        latitudeOfFirstGridPointInDegrees=60.0,
        latitudeOfLastGridPointInDegrees=-60.0,
    )
    rgg_tpl.write_bytes(m0)

    vals_new = np.linspace(250.0, 290.0, n_pts, dtype=np.float32)
    vals_new[5] = np.nan
    da_rgg = xr.DataArray(
        vals_new,
        dims=("values",),
        name="custom_temp_name",
        attrs={"GRIB_paramId": 130},
    )
    out_rgg = tmp_path / "rgg_out.grib2"
    gribx.to_grib(da_rgg, out_rgg, template=rgg_tpl)
    idx_rgg = gribx.GribIndex.open(str(out_rgg))
    assert len(idx_rgg) == 1
    assert idx_rgg.meta_one(0)["gridType"] == "reduced_gg"
    assert idx_rgg.meta_one(0)["paramId"] == 130
    decoded_rgg = idx_rgg.decode_one(0, dtype="float64")
    np.testing.assert_array_equal(np.isnan(decoded_rgg), np.isnan(vals_new))
    np.testing.assert_allclose(decoded_rgg, vals_new, atol=1e-2, equal_nan=True)

    # 2. GRIB1 multi-message template file cloning
    g1_tpl = tmp_path / "g1_tpl.grib1"
    g1_m0 = gribx.encode_grib1_message(
        np.linspace(260.0, 290.0, 24),
        {**_grid_meta(6, 4), "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 850},
        bits_per_value=16,
    )
    g1_m1 = gribx.encode_grib1_message(
        np.linspace(-5.0, 15.0, 24),
        {**_grid_meta(6, 4), "shortName": "u", "typeOfLevel": "isobaricInhPa", "level": 850},
        bits_per_value=16,
    )
    g1_tpl.write_bytes(g1_m0 + g1_m1)

    lats = np.array([45.0, 40.0, 35.0, 30.0])
    lons = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    ds_g1 = xr.Dataset(
        {
            "t": xr.DataArray(
                np.full((4, 6), 281.5),
                dims=("latitude", "longitude"),
                coords={"latitude": lats, "longitude": lons},
            ),
            "u": xr.DataArray(
                np.full((4, 6), 7.25),
                dims=("latitude", "longitude"),
                coords={"latitude": lats, "longitude": lons},
            ),
        }
    )
    out_g1 = tmp_path / "g1_out.grib1"
    gribx.to_grib(ds_g1, out_g1, template=g1_tpl, edition=1)
    idx_g1 = gribx.GribIndex.open(str(out_g1))
    assert len(idx_g1) == 2
    assert all(m["edition"] == 1 for m in idx_g1.metadata())
    np.testing.assert_allclose(idx_g1.decode_one(0, dtype="float64"), 281.5, atol=1e-2)
    np.testing.assert_allclose(idx_g1.decode_one(1, dtype="float64"), 7.25, atol=1e-2)


def test_gribwriter_streaming_atomic_abort_and_append(tmp_path: Path) -> None:
    out_path = tmp_path / "streamed.grib2"
    base_meta = _grid_meta(5, 4)

    # 1. Atomic write: target not created until clean exit; temp file cleaned up
    with gribx.GribWriter(out_path, atomic=True) as w:
        assert not out_path.exists()
        tmp_files = [p for p in tmp_path.iterdir() if ".tmp." in p.name]
        assert len(tmp_files) == 1

        arr_f32 = np.linspace(260.0, 280.0, 20, dtype=np.float32).reshape(4, 5)
        arr_f32[1, 2] = np.nan
        n_bytes = w.write(
            arr_f32,
            **base_meta,
            shortName="t",
            typeOfLevel="isobaricInhPa",
            level=1000,
            packing="simple",
            bits_per_value=16,
        )
        assert n_bytes > 0
        w.flush()
        assert not out_path.exists()

    assert out_path.exists()
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert w.closed
    assert w.message_count == 1
    with pytest.raises(ValueError, match="closed"):
        w.write(np.zeros((4, 5)), **base_meta, shortName="t")

    # 2. Exception inside atomic context manager preserves previous file & deletes temp
    orig_bytes = out_path.read_bytes()
    jump_sidecar = tmp_path / "aborted.jump.json"
    with pytest.raises(RuntimeError, match="abort"):
        with gribx.GribWriter(
            out_path,
            atomic=True,
            collect_jump_info=True,
            jump_info_path=jump_sidecar,
        ) as w2:
            w2.write(
                np.full((4, 5), 300.0),
                **base_meta,
                shortName="t",
                typeOfLevel="surface",
                level=0,
                packing="ccsds",
            )
            raise RuntimeError("abort")

    assert out_path.read_bytes() == orig_bytes
    assert not jump_sidecar.exists()
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]

    # 3. Append mode ('ab' and append=True) preserves existing message and appends batch + raw
    batch_arr = np.stack(
        [np.full((4, 5), 270.0, dtype=np.float32), np.full((4, 5), 275.0, dtype=np.float32)],
        axis=0,
    )
    raw_msg = gribx.encode_grib2(
        np.full((4, 5), 15.0, dtype=np.float64),
        **base_meta,
        shortName="u",
        typeOfLevel="isobaricInhPa",
        level=500,
        packing="ccsds",
        bits_per_value=16,
    )
    sidecar_ok = tmp_path / "streamed.jump.json"
    with gribx.GribWriter(
        out_path,
        mode="ab",
        collect_jump_info=True,
        jump_info_path=sidecar_ok,
    ) as w_app:
        w_app.write_batch(
            batch_arr,
            [
                {**base_meta, "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 850},
                {**base_meta, "shortName": "t", "typeOfLevel": "isobaricInhPa", "level": 500},
            ],
            packing="ccsds",
            bits_per_value=16,
        )
        w_app.write_message(memoryview(raw_msg))

    assert sidecar_ok.exists()
    idx = gribx.GribIndex.open(str(out_path))
    assert len(idx) == 4
    assert [m["level"] for m in idx.metadata()] == [1000, 850, 500, 500]
    assert [m["shortName"] for m in idx.metadata()] == ["t", "t", "t", "u"]
    loaded_jis = gribx.JumpInfo.load(str(sidecar_ok))
    assert len(loaded_jis) == 3  # 2 CCSDS from batch + 1 CCSDS raw_msg
    assert loaded_jis[0].msg_offset == len(orig_bytes)
    np.testing.assert_array_equal(np.isnan(idx.decode_one(0).reshape(4, 5)), np.isnan(arr_f32))


def test_gribwriter_write_array_and_template_file_and_eccodes_parity(tmp_path: Path) -> None:
    tpl_path = tmp_path / "tpl_stream.grib2"
    _build_multivar_template_file(
        tpl_path,
        ni=6,
        nj=4,
        levels=(850, 500),
        variables=("t", "u"),
        packing="ccsds",
        bits_per_value=16,
    )

    lats = np.array([45.0, 40.0, 35.0, 30.0])
    lons = np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    levels = np.array([850.0, 500.0])

    t_f32 = np.linspace(255.0, 285.0, 2 * 4 * 6, dtype=np.float32).reshape(2, 4, 6)
    t_f32[0, 0, 0] = np.nan
    da_t = xr.DataArray(
        t_f32,
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
        name="t",
    )
    da_u = xr.DataArray(
        np.full((2, 4, 6), 8.5, dtype=np.float32),
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={"isobaricInhPa": levels, "latitude": lats, "longitude": lons},
        name="u",
    )

    out_path = tmp_path / "stream_tpl.grib2"
    with gribx.GribWriter(
        out_path,
        template=tpl_path,
        collect_jump_info=True,
    ) as w:
        w.write_array(da_t, grib_keys={"dataDate": 20260701})
        w.write_array(da_u, grib_keys={"dataDate": 20260701})
        jis = w.jump_infos
        assert len(jis) == 4
        assert w.message_count == 4

    ds_back = xr.open_dataset(out_path, engine="gribx").load()
    np.testing.assert_array_equal(np.isnan(ds_back["t"].values), np.isnan(t_f32))
    np.testing.assert_allclose(ds_back["t"].values, t_f32, atol=2e-2, equal_nan=True)
    np.testing.assert_allclose(ds_back["u"].values, 8.5, atol=2e-2)

    eccodes = pytest.importorskip("eccodes")
    with open(out_path, "rb") as fh:
        gids = []
        while True:
            gid = eccodes.codes_grib_new_from_file(fh)
            if gid is None:
                break
            gids.append(gid)
    try:
        assert len(gids) == 4
        assert [eccodes.codes_get(g, "shortName") for g in gids] == ["t", "t", "u", "u"]
        assert [eccodes.codes_get(g, "level") for g in gids] == [850, 500, 850, 500]
        assert all(eccodes.codes_get(g, "dataDate") == 20260701 for g in gids)
        vals0 = eccodes.codes_get_array(gids[0], "values")
        missing0 = eccodes.codes_get(gids[0], "missingValue")
        assert vals0[0] == missing0
    finally:
        for g in gids:
            eccodes.codes_release(g)

    cfgrib = pytest.importorskip("cfgrib")
    cfgrib_datasets = cfgrib.open_datasets(str(out_path))
    assert len(cfgrib_datasets) >= 1
    merged = xr.merge(cfgrib_datasets, compat="override")
    try:
        np.testing.assert_array_equal(np.isnan(merged["t"].values), np.isnan(t_f32))
        np.testing.assert_allclose(merged["t"].values, t_f32, atol=2e-2, equal_nan=True)
        np.testing.assert_allclose(merged["u"].values, 8.5, atol=2e-2)
    finally:
        for d in cfgrib_datasets:
            d.close()


def test_gribwriter_progress_callback_reads_writer_state_without_deadlock(tmp_path: Path) -> None:
    grid = _grid_meta(ni=6, nj=4)
    metas = [{**grid, "shortName": "t", "typeOfLevel": "surface", "level": i} for i in range(4)]
    fields = [np.full((4, 6), 270.0 + i, dtype=np.float32) for i in range(4)]
    fields_2d = np.stack([f.ravel() for f in fields], axis=0)

    seen_bytes: list[int] = []
    seen_counts: list[int] = []
    seen_done: list[bool] = []
    writer_holder: list[gribx.GribWriter] = []

    def _on_progress(prog: dict[str, object]) -> None:
        w_ref = writer_holder[0]
        seen_bytes.append(w_ref.bytes_written)
        seen_counts.append(w_ref.message_count)
        assert w_ref.raw_bytes_written >= 0
        assert w_ref.compressed_bytes_written >= 0
        _ = w_ref.closed
        seen_done.append(bool(prog["done"]))

    out_path = tmp_path / "progress_no_deadlock.grib2"
    stop_reader = threading.Event()
    observed_reader_bytes: list[int] = []

    with gribx.GribWriter(out_path, progress=_on_progress) as w:
        writer_holder.append(w)

        def _concurrent_reader() -> None:
            while not stop_reader.is_set():
                observed_reader_bytes.append(w.bytes_written)
                _ = w.message_count
                _ = w.closed

        reader = threading.Thread(target=_concurrent_reader)
        reader.start()
        try:
            # 1) Non-contiguous list path -> write_batch
            w.write_batch(fields, metas)
            # 2) Contiguous 3D array path -> write_batch_contiguous
            w.write_batch(np.stack(fields, axis=0), metas)
            # 3) Direct Rust write_batch_contiguous entry point
            w._rs.write_batch_contiguous(fields_2d, metas)
        finally:
            stop_reader.set()
            reader.join()

    assert len(seen_bytes) >= 4
    assert all(b > 0 for b in seen_bytes)
    assert seen_done[-1] is True
    assert observed_reader_bytes == sorted(observed_reader_bytes)
    assert len(gribx.GribIndex.open(str(out_path))) == 12
