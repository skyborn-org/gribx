"""Regression tests for complex spatial packing, Template 5.200 RLE, and template wavefront streaming."""

from __future__ import annotations

import struct
import sys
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
