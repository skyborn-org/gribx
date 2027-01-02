"""Regression tests for complex spatial packing, Template 5.200 RLE, and template wavefront streaming."""

from __future__ import annotations

import struct
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import gribx

sys.dont_write_bytecode = True


def _extract_sec5(raw: bytes) -> bytes:
    pos = 16
    end = len(raw) - 4
    while pos < end:
        sec_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        if raw[pos + 4] == 5:
            return raw[pos : pos + sec_len]
        pos += sec_len
    raise AssertionError("Section 5 not found")


def test_complex_spatial_61_to_64_bit_oscillating_extrema_and_eccodes_parity() -> None:
    grid = dict(
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=20.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=30.0,
        shortName="t",
        typeOfLevel="isobaricInhPa",
        level=500,
    )
    osc_100 = np.array([[0.0, 100.0, 0.0, 100.0], [0.0, 100.0, 0.0, 100.0]], dtype=np.float64)
    osc_1 = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]], dtype=np.float64)

    eccodes = None
    try:
        import eccodes as _ec  # type: ignore[import-not-found]

        eccodes = _ec
    except Exception:
        pass

    for arr in (osc_100, osc_1):
        for bpv in (61, 62, 63, 64):
            for packing in ("complex", "complex_spatial_1", "complex_spatial"):
                msg = gribx.encode_grib2(arr, packing=packing, bits_per_value=bpv, **grid)
                got = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
                assert float(np.max(np.abs(got - arr.ravel()))) <= 1e-12, (
                    f"gribx mismatch packing={packing} bpv={bpv}"
                )

                sec5 = _extract_sec5(msg)
                drt = struct.unpack(">H", sec5[9:11])[0]
                if drt == 3:
                    assert 1 <= sec5[48] <= 8

        if eccodes is not None:
            for bpv in (25, 32, 48, 53, 56):
                for packing in ("complex", "complex_spatial_1", "complex_spatial"):
                    msg = gribx.encode_grib2(arr, packing=packing, bits_per_value=bpv, **grid)
                    got = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
                    assert float(np.max(np.abs(got - arr.ravel()))) <= 1e-9
                    gid = eccodes.codes_new_from_message(msg)
                    try:
                        ec_vals = eccodes.codes_get_values(gid)
                    finally:
                        eccodes.codes_release(gid)
                    assert float(np.max(np.abs(ec_vals - got))) <= 1e-12, (
                        f"ecCodes mismatch packing={packing} bpv={bpv}"
                    )


def test_run_length_range_one_and_subbyte_padding_with_eccodes_oracle() -> None:
    eccodes = pytest.importorskip("eccodes")

    def _grid_for(n: int) -> dict[str, object]:
        return dict(
            gridType="regular_ll",
            latitudeOfFirstGridPointInDegrees=10.0,
            latitudeOfLastGridPointInDegrees=0.0,
            longitudeOfFirstGridPointInDegrees=0.0,
            longitudeOfLastGridPointInDegrees=max(1.0, float(n - 1)),
            shortName="t",
            typeOfLevel="surface",
            level=0,
        )

    # 1) range == 1 with explicit bpv=2 (2 distinct levels + repeats) must not hang
    arr_r1 = np.array([[1.0, 1.0, 2.0, 2.0]], dtype=np.float64)
    msg_r1 = gribx.encode_grib2(arr_r1, packing="run_length", bits_per_value=2, **_grid_for(4))
    got_r1 = gribx.GribIndex.from_bytes(msg_r1).decode_one(0, dtype="float64")
    np.testing.assert_array_equal(got_r1, arr_r1.ravel())
    gid = eccodes.codes_new_from_message(msg_r1)
    try:
        np.testing.assert_array_equal(eccodes.codes_get_values(gid), arr_r1.ravel())
    finally:
        eccodes.codes_release(gid)

    # 2) auto bpv=0 with 254 distinct levels + repeats must pick bpv=16 and not hang
    arr_254 = np.concatenate([np.arange(254, dtype=np.float64), [0.0, 0.0]]).reshape(16, 16)
    msg_254 = gribx.encode_grib2(arr_254, packing="run_length", bits_per_value=0, **_grid_for(256))
    sec5_254 = _extract_sec5(msg_254)
    assert sec5_254[11] == 16
    got_254 = gribx.GribIndex.from_bytes(msg_254).decode_one(0, dtype="float64")
    np.testing.assert_array_equal(got_254, arr_254.ravel())
    gid = eccodes.codes_new_from_message(msg_254)
    try:
        np.testing.assert_array_equal(eccodes.codes_get_values(gid), arr_254.ravel())
    finally:
        eccodes.codes_release(gid)

    # 3) Explicit reproducer cases for trailing zero tokens across bpv in 2..=6
    explicit_cases = [
        (2, [1.0, np.nan, 1.0]),
        (3, [1.0, 2.0, 1.0]),
        (4, [1.0, 2.0, 1.0]),
        (4, [1.0, 1.0, 2.0, 2.0, 1.0]),
        (5, [1.0, 2.0]),
        (6, [1.0, 2.0, 1.0]),
    ]
    for bpv, vals in explicit_cases:
        a = np.array(vals, dtype=np.float64).reshape(1, len(vals))
        msg = gribx.encode_grib2(a, packing="run_length", bits_per_value=bpv, **_grid_for(len(vals)))
        got = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
        np.testing.assert_allclose(got, a.ravel(), atol=0.0, equal_nan=True)
        gid = eccodes.codes_new_from_message(msg)
        try:
            eccodes.codes_set(gid, "missingValue", -9999.0)
            ec_vals = eccodes.codes_get_values(gid)
        finally:
            eccodes.codes_release(gid)
        expected = np.where(np.isnan(a.ravel()), -9999.0, a.ravel())
        np.testing.assert_allclose(ec_vals, expected, atol=0.0)

    # 4) Sweep bpv in {2, 3, 4, 5, 6, 7, 8, 12, 16} across lengths 1..=16
    for bpv in (2, 3, 4, 5, 6, 7, 8, 12, 16):
        for n in range(1, 17):
            vals = np.array([float((i % 2) + 1) for i in range(n)], dtype=np.float64)
            if n >= 3:
                vals[-1] = np.nan
            a = vals.reshape(1, n)
            msg = gribx.encode_grib2(a, packing="run_length", bits_per_value=bpv, **_grid_for(n))
            got = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
            np.testing.assert_allclose(got, a.ravel(), atol=0.0, equal_nan=True)
            gid = eccodes.codes_new_from_message(msg)
            try:
                eccodes.codes_set(gid, "missingValue", -9999.0)
                ec_vals = eccodes.codes_get_values(gid)
            finally:
                eccodes.codes_release(gid)
            expected = np.where(np.isnan(a.ravel()), -9999.0, a.ravel())
            np.testing.assert_allclose(ec_vals, expected, atol=0.0)


def test_write_array_template_file_wavefront_chunking_parity(tmp_path: Path) -> None:
    tpl_path = tmp_path / "tpl_wavefront.grib2"
    levels = [1000, 850, 500, 200]
    msgs = []
    for i, lvl in enumerate(levels):
        msgs.append(
            gribx.encode_grib2(
                np.full((4, 6), 250.0 + i, dtype=np.float32),
                shortName="t",
                typeOfLevel="isobaricInhPa",
                level=lvl,
                generatingProcessIdentifier=10 + i,
                stepRange=str(6 * (i + 1)),
                gridType="regular_ll",
                latitudeOfFirstGridPointInDegrees=45.0,
                latitudeOfLastGridPointInDegrees=30.0,
                longitudeOfFirstGridPointInDegrees=10.0,
                longitudeOfLastGridPointInDegrees=35.0,
            )
        )
    tpl_path.write_bytes(b"".join(msgs))

    da = xr.DataArray(
        np.arange(4 * 4 * 6, dtype=np.float32).reshape(4, 4, 6),
        dims=("isobaricInhPa", "latitude", "longitude"),
        coords={
            "isobaricInhPa": np.array(levels, dtype=np.float64),
            "latitude": np.array([45.0, 40.0, 35.0, 30.0]),
            "longitude": np.array([10.0, 15.0, 20.0, 25.0, 30.0, 35.0]),
        },
        name="t",
    )

    for strict in (True, False):
        mono_path = tmp_path / f"mono_strict_{strict}.grib2"
        with gribx.GribWriter(mono_path, template=tpl_path) as w:
            w.write_array(da, strict=strict, wavefront_bytes=None)
        mono_bytes = mono_path.read_bytes()

        # Test both init-level template=tpl_path and per-call template=tpl_path
        # with wavefront_bytes forcing step=1 and step=2, plus resource_budget.
        for label, wb in (("step1", 400), ("step2", 1200)):
            chunk_init_path = tmp_path / f"chunk_init_{strict}_{label}.grib2"
            with gribx.GribWriter(chunk_init_path, template=tpl_path) as w:
                w.write_array(da, strict=strict, wavefront_bytes=wb)
            assert chunk_init_path.read_bytes() == mono_bytes

            chunk_call_path = tmp_path / f"chunk_call_{strict}_{label}.grib2"
            with gribx.GribWriter(chunk_call_path) as w:
                w.write_array(da, template=tpl_path, strict=strict, wavefront_bytes=wb)
            assert chunk_call_path.read_bytes() == mono_bytes

        budget_path = tmp_path / f"budget_{strict}.grib2"
        with gribx.resource_budget(wavefront_bytes=1200):
            with gribx.GribWriter(budget_path, template=tpl_path) as w:
                w.write_array(da, strict=strict)
        assert budget_path.read_bytes() == mono_bytes

        idx = gribx.GribIndex.open(str(mono_path))
        metas = idx.metadata()
        assert [m["generatingProcessIdentifier"] for m in metas] == [10, 11, 12, 13]
        assert [m["level"] for m in metas] == levels
        assert [m["stepRange"] for m in metas] == ["6", "12", "18", "24"]

    # Also verify strict=True rejects full-length mismatch even when chunked
    da_short = da.isel(isobaricInhPa=slice(0, 2))
    with pytest.raises(ValueError, match="strict=True"):
        with gribx.GribWriter(tmp_path / "bad_strict.grib2", template=tpl_path) as w:
            w.write_array(da_short, strict=True, wavefront_bytes=400)

    # Under strict=False, writing 2 fields selects template entries [0, 1] across step=1 chunks
    short_ok_path = tmp_path / "short_nonstrict.grib2"
    with gribx.GribWriter(short_ok_path, template=tpl_path) as w:
        w.write_array(da_short, strict=False, wavefront_bytes=400)
    idx_short = gribx.GribIndex.open(str(short_ok_path))
    assert [m["generatingProcessIdentifier"] for m in idx_short.metadata()] == [10, 11]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_encode_writable_concurrent_mutation_and_readonly_pin_safety(
    tmp_path: Path, dtype: type[np.floating]
) -> None:
    from gribx import _gribx_rs

    shape = (32, 32)
    n_pts = shape[0] * shape[1]
    meta = {
        "gridType": "regular_ll",
        "ni": shape[1],
        "nj": shape[0],
        "latitudeOfFirstGridPointInDegrees": 31.0,
        "latitudeOfLastGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfLastGridPointInDegrees": 31.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
        "shortName": "t",
        "typeOfLevel": "surface",
        "level": 0,
    }
    precision = 1 if dtype is np.float32 else 2

    # 1) Read-only contiguous arrays retain exact IEEE parity and release PEP 3118 pin cleanly.
    ro_arr = np.linspace(250.0, 310.0, n_pts, dtype=dtype).reshape(shape)
    ro_arr.flags.writeable = False
    ref_before = sys.getrefcount(ro_arr)

    raw_msg = _gribx_rs.encode_grib2_message(
        ro_arr,
        meta,
        packing="ieee",
        precision=precision,
    )
    assert sys.getrefcount(ro_arr) == ref_before
    decoded = gribx.GribIndex.from_bytes(raw_msg).decode_one(0, dtype="float64").reshape(shape)
    np.testing.assert_allclose(decoded, ro_arr, rtol=0.0, atol=0.0)

    ro_grib1 = _gribx_rs.encode_grib1_message(ro_arr, meta, bits_per_value=16)
    g1_vals = gribx.GribIndex.from_bytes(ro_grib1).decode_one(0, dtype="float64").reshape(shape)
    np.testing.assert_allclose(g1_vals, ro_arr, rtol=0.0, atol=0.05)

    ro_2d = np.tile(ro_arr.ravel(), (2, 1))
    ro_2d.flags.writeable = False
    ro_writer_path = tmp_path / f"ro_{dtype.__name__}.grib2"
    with gribx.GribWriter(ro_writer_path) as w:
        w._rs.write_one(ro_arr, meta, packing="ieee", precision=precision)
        w._rs.write_batch([(ro_arr, meta, "ieee", None, None, precision, None, None, None)])
        w._rs.write_batch_contiguous(ro_2d, [meta, meta], packing="ieee", precision=precision)
    ro_idx = gribx.GribIndex.open(str(ro_writer_path))
    assert len(ro_idx) == 4
    for msg_i in range(4):
        ro_vals = ro_idx.decode_one(msg_i, dtype="float64").reshape(shape)
        np.testing.assert_allclose(ro_vals, ro_arr, rtol=0.0, atol=0.0)
    assert sys.getrefcount(ro_arr) == ref_before

    # 2) Read-only view of a writable base must snapshot-copy rather than race with base mutation.
    base_buf = np.full(shape, 273.15, dtype=dtype)
    ro_view = base_buf.view()
    ro_view.flags.writeable = False
    stop_view = threading.Event()

    def _mutate_base() -> None:
        toggle = False
        while not stop_view.is_set():
            base_buf[:] = 290.0 if toggle else 273.15
            toggle = not toggle

    t_view = threading.Thread(target=_mutate_base)
    t_view.start()
    try:
        for _ in range(25):
            msg = _gribx_rs.encode_grib2_message(
                ro_view,
                meta,
                packing="ieee",
                precision=precision,
            )
            vals = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
            assert np.all(vals == vals[0])
    finally:
        stop_view.set()
        t_view.join()

    # 3) Writable array concurrent in-place mutation + resize((0,), refcheck=False) must not UAF or tear.
    mut_arr = np.full(shape, 280.0, dtype=dtype)
    stop_mut = threading.Event()

    def _mutate_writable() -> None:
        toggle = False
        while not stop_mut.is_set():
            mut_arr[:] = 300.0 if toggle else 280.0
            toggle = not toggle

    t_mut = threading.Thread(target=_mutate_writable)
    t_mut.start()
    mut_path = tmp_path / f"mut_{dtype.__name__}.grib2"
    try:
        with gribx.GribWriter(mut_path) as w:
            for _ in range(25):
                msg = _gribx_rs.encode_grib2_message(
                    mut_arr,
                    meta,
                    packing="ieee",
                    precision=precision,
                )
                vals = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
                assert np.all(vals == vals[0])
                w._rs.write_one(mut_arr, meta, packing="ieee", precision=precision)
    finally:
        stop_mut.set()
        t_mut.join()

    mut_idx = gribx.GribIndex.open(str(mut_path))
    assert len(mut_idx) == 25
    for msg_i in range(25):
        mut_vals = mut_idx.decode_one(msg_i, dtype="float64")
        assert np.all(mut_vals == mut_vals[0])

    # Concurrent resize((0,), refcheck=False) on writable buffers must either snapshot cleanly or raise ValueError.
    for _ in range(15):
        ephemeral = np.full(shape, 260.0, dtype=dtype)
        ready = threading.Barrier(2)

        def _shrink_worker(arr: np.ndarray = ephemeral, barrier: threading.Barrier = ready) -> None:
            barrier.wait()
            arr.resize((0,), refcheck=False)

        shrinker = threading.Thread(target=_shrink_worker)
        shrinker.start()
        try:
            ready.wait()
            try:
                msg = _gribx_rs.encode_grib2_message(
                    ephemeral,
                    meta,
                    packing="ieee",
                    precision=precision,
                )
            except ValueError:
                pass
            else:
                vals = gribx.GribIndex.from_bytes(msg).decode_one(0, dtype="float64")
                np.testing.assert_allclose(vals, 260.0, rtol=0.0, atol=0.0)
        finally:
            shrinker.join()


def test_writer_paths_preserve_masked_array_nan_bitmap(tmp_path: Path) -> None:
    grid_meta = dict(
        gridType="regular_ll",
        latitudeOfFirstGridPointInDegrees=10.0,
        latitudeOfLastGridPointInDegrees=0.0,
        longitudeOfFirstGridPointInDegrees=0.0,
        longitudeOfLastGridPointInDegrees=10.0,
        shortName="t",
        typeOfLevel="surface",
        level=0,
    )
    mask_2x2 = np.array([[False, False], [False, True]], dtype=bool)
    ma_f64 = np.ma.array([[1.0, 2.0], [3.0, 9999.0]], mask=mask_2x2, dtype=np.float64)
    ma_f32 = np.ma.array([[1.0, 2.0], [3.0, 9999.0]], mask=mask_2x2, dtype=np.float32)
    ma_i64 = np.ma.array([[1, 2], [3, 9999]], mask=mask_2x2, dtype=np.int64)
    expected = np.array([1.0, 2.0, 3.0, np.nan], dtype=np.float64)

    # 1. encode_grib2 across float64, float32, and int64 MaskedArrays
    for ma_case in (ma_f64, ma_f32, ma_i64):
        raw = gribx.encode_grib2(ma_case, **grid_meta)
        idx = gribx.GribIndex.from_bytes(raw)
        assert idx.meta_one(0)["bitmapPresent"] == 1
        got = idx.decode_one(0, dtype="float64")
        np.testing.assert_allclose(got, expected, atol=1e-4, equal_nan=True)

    # 2. GribWriter.write
    write_path = tmp_path / "masked_write.grib2"
    with gribx.GribWriter(write_path) as w:
        w.write(ma_f64, **grid_meta)
    idx_w = gribx.GribIndex.open(str(write_path))
    assert idx_w.meta_one(0)["bitmapPresent"] == 1
    np.testing.assert_allclose(idx_w.decode_one(0, dtype="float64"), expected, atol=1e-4, equal_nan=True)

    # 3. GribWriter.write_batch (both 3D MaskedArray fast path and sequence of MaskedArrays)
    masked_3d = np.ma.array(
        [
            [[1.0, 2.0], [3.0, 9999.0]],
            [[4.0, 9999.0], [6.0, 7.0]],
        ],
        mask=[
            [[False, False], [False, True]],
            [[False, True], [False, False]],
        ],
        dtype=np.float64,
    )
    nd_out_path = tmp_path / "masked_nd_out.grib2"
    with gribx.GribWriter(nd_out_path) as w:
        w.write_batch(masked_3d, [dict(grid_meta, step=0), dict(grid_meta, step=6)])
    idx_bnd = gribx.GribIndex.open(str(nd_out_path))
    assert len(idx_bnd) == 2
    assert idx_bnd.meta_one(0)["bitmapPresent"] == 1
    assert idx_bnd.meta_one(1)["bitmapPresent"] == 1
    np.testing.assert_allclose(idx_bnd.decode_one(0, dtype="float64"), expected, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(
        idx_bnd.decode_one(1, dtype="float64"),
        np.array([4.0, np.nan, 6.0, 7.0], dtype=np.float64),
        atol=1e-4,
        equal_nan=True,
    )

    seq_out_path = tmp_path / "masked_seq_out.grib2"
    with gribx.GribWriter(seq_out_path) as w:
        w.write_batch(
            [ma_f64, ma_i64],
            [
                dict(grid_meta, packing="simple", bits_per_value=16, step=0),
                dict(grid_meta, packing="ieee", bits_per_value=64, step=6),
            ],
        )
    idx_bseq = gribx.GribIndex.open(str(seq_out_path))
    assert len(idx_bseq) == 2
    for msg_i in range(2):
        assert idx_bseq.meta_one(msg_i)["bitmapPresent"] == 1
        np.testing.assert_allclose(
            idx_bseq.decode_one(msg_i, dtype="float64"), expected, atol=1e-4, equal_nan=True
        )

    tpl_out_path = tmp_path / "masked_tpl_out.grib2"
    with gribx.GribWriter(tpl_out_path) as w:
        w.write_batch([ma_f64, ma_i64], template=write_path)
    idx_btpl = gribx.GribIndex.open(str(tpl_out_path))
    assert len(idx_btpl) == 2
    for msg_i in range(2):
        assert idx_btpl.meta_one(msg_i)["bitmapPresent"] == 1
        np.testing.assert_allclose(
            idx_btpl.decode_one(msg_i, dtype="float64"), expected, atol=1e-4, equal_nan=True
        )

    # 4. to_grib with MaskedArray-backed DataArray
    da = xr.DataArray(
        ma_f64,
        dims=("latitude", "longitude"),
        coords={
            "latitude": np.array([10.0, 0.0], dtype=np.float64),
            "longitude": np.array([0.0, 10.0], dtype=np.float64),
        },
        name="t",
    )
    togrib_path = tmp_path / "masked_togrib.grib2"
    gribx.to_grib(da, togrib_path)
    idx_tg = gribx.GribIndex.open(str(togrib_path))
    assert idx_tg.meta_one(0)["bitmapPresent"] == 1
    np.testing.assert_allclose(idx_tg.decode_one(0, dtype="float64"), expected, atol=1e-4, equal_nan=True)
