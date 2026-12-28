"""Tests for GRIB2 wave spectra PDTs (4.99-4.104), Section 3.1000-3.1200, mantissa quantization, and parallel encode pool."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

import gribx
from gribx import (
    GribIndex,
    GribWriter,
    encode_grib2,
    open_dataset,
    to_grib,
)


def _section4_pdt(raw_msg: bytes) -> int:
    """Walk GRIB2 Sections 0..4 and return ``productDefinitionTemplateNumber``."""
    pos = 16  # skip 16-byte Section 0
    while pos + 5 <= len(raw_msg):
        if raw_msg[pos : pos + 4] == b"7777":
            break
        sec_len = int.from_bytes(raw_msg[pos : pos + 4], "big")
        sec_num = raw_msg[pos + 4]
        if sec_num == 4:
            return int.from_bytes(raw_msg[pos + 7 : pos + 9], "big")
        pos += sec_len
    raise AssertionError("GRIB2 message missing Section 4")


def _decode_all_messages(path: Path) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Read raw GRIB2 metadata dicts and decoded float arrays for every message in ``path``."""
    raw = path.read_bytes()
    idx = GribIndex.from_bytes(raw)
    n = len(idx.metadata())
    metas: list[dict[str, Any]] = []
    pos = 0
    for i in range(n):
        m = dict(idx.meta_one(i))
        msg_start = raw.find(b"GRIB", pos)
        assert msg_start >= 0
        msg_len = int.from_bytes(raw[msg_start + 8 : msg_start + 16], "big")
        m["productDefinitionTemplateNumber"] = _section4_pdt(raw[msg_start : msg_start + msg_len])
        pos = msg_start + msg_len
        metas.append(m)
    arrays = [np.asarray(idx.decode_one(i, dtype="float64")) for i in range(n)]
    return metas, arrays


def _ll_keys(ny: int, nx: int, **extra: Any) -> dict[str, Any]:
    """Return minimal valid ``regular_ll`` metadata keys for a ``(ny, nx)`` array."""
    base: dict[str, Any] = {
        "dataDate": 20260301,
        "dataTime": 0,
        "Ni": nx,
        "Nj": ny,
        "latitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 0.0,
        "latitudeOfLastGridPointInDegrees": float(max(0, ny - 1)),
        "longitudeOfLastGridPointInDegrees": float(max(0, nx - 1)),
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
    }
    base.update(extra)
    return base


def _sample_wave_spectra_cfg(pdt: int = 99) -> dict[str, Any]:
    """Return shared explicit-list or formula wave spectra metadata."""
    if pdt in (101, 102):
        return {
            "waveDirectionNumber": 1,
            "numberOfWaveDirections": 4,
            "waveFrequencyNumber": 1,
            "numberOfWaveFrequencies": 3,
            "typeOfWaveDirectionSequence": 1,
            "directionSequenceParameters": [(0, 0), (0, 90)],
            "typeOfWaveFrequencySequence": 2,
            "frequencySequenceParameters": [(3, 50), (1, 10)],
        }
    return {
        "waveDirectionNumber": 1,
        "waveFrequencyNumber": 1,
        "waveDirections": [0.0, 90.0, 180.0, 270.0],
        "waveFrequencies": [0.05, 0.10, 0.25],
        "directionScaleFactor": 1,
        "frequencyScaleFactor": 3,
    }


def test_pdt_452_reserved_rejected_cleanly(tmp_path: Path) -> None:
    """WMO reserved PDT 4.52 must fail loudly with guidance toward 4.99-4.104."""
    arr = np.linspace(0.1, 1.2, 12, dtype=np.float32).reshape(3, 4)
    da = xr.DataArray(
        arr,
        dims=("latitude", "longitude"),
        coords={"latitude": [10.0, 20.0, 30.0], "longitude": [100.0, 105.0, 110.0, 115.0]},
        name="swh",
    )
    out = tmp_path / "bad_452.grib2"
    for bad_pdt in (4.52, "4.52", 52):
        with pytest.raises(ValueError, match="4.99"):
            to_grib(da, out, pdt=bad_pdt, no_warn=True)
        with pytest.raises(ValueError, match="4.99"):
            with GribWriter(out, pdt=bad_pdt) as writer:
                writer.write(arr)
    with pytest.raises(ValueError, match="4.99"):
        encode_grib2(arr, shortName="swh", pdt=4.52)


@pytest.mark.parametrize("pdt", [99, 100, 101, 102])
def test_wave_spectra_pdt_499_to_4102_roundtrip(tmp_path: Path, pdt: int) -> None:
    """Wave spectra PDTs 4.99-4.102 round-trip through GribWriter and gribx parsers."""
    out = tmp_path / f"wave_pdt_{pdt}.grib2"
    arr = np.linspace(0.01, 2.5, 24, dtype=np.float32).reshape(4, 6)
    ws_cfg = _sample_wave_spectra_cfg(pdt)
    extra: dict[str, Any] = {
        "discipline": 10,
        "parameterCategory": 0,
        "parameterNumber": 3,
        "dataDate": 20260315,
        "dataTime": 600,
        "Ni": 6,
        "Nj": 4,
        "latitudeOfFirstGridPointInDegrees": 0.0,
        "longitudeOfFirstGridPointInDegrees": 100.0,
        "latitudeOfLastGridPointInDegrees": 3.0,
        "longitudeOfLastGridPointInDegrees": 105.0,
        "iDirectionIncrementInDegrees": 1.0,
        "jDirectionIncrementInDegrees": 1.0,
    }
    if pdt in (100, 102):
        extra.update(
            {
                "typeOfEnsembleForecast": 3,
                "perturbationNumber": 4,
                "numberOfForecastsInEnsemble": 25,
            }
        )

    with GribWriter(
        out,
        pdt=f"4.{pdt}",
        wave_spectra=ws_cfg,
        bits_per_value=24,
        grib_keys=extra,
    ) as writer:
        writer.write(arr)

    metas, arrays = _decode_all_messages(out)
    assert len(metas) == 1
    meta = metas[0]
    assert meta["productDefinitionTemplateNumber"] == pdt
    assert meta["numberOfDirections"] == 4
    assert meta["numberOfFrequencies"] == 3
    assert meta["directionNumber"] == 1
    assert meta["frequencyNumber"] == 1
    if pdt in (99, 100):
        assert meta["scaleFactorOfWaveDirections"] == 1
        assert meta["scaledValuesOfWaveDirections"] == [0, 900, 1800, 2700]
        np.testing.assert_allclose(meta["waveDirections"], [0.0, 90.0, 180.0, 270.0])
        assert meta["scaleFactorOfWaveFrequencies"] == 3
        assert meta["scaledValuesOfWaveFrequencies"] == [50, 100, 250]
        np.testing.assert_allclose(meta["waveFrequencies"], [0.05, 0.10, 0.25])
    else:
        assert meta["typeOfWaveDirectionSequence"] == 1
        assert meta["numberOfWaveDirectionSequenceParameters"] == 2
        assert meta["directionSequenceParameters"] == [(0, 0), (0, 90)]
        assert meta["typeOfWaveFrequencySequence"] == 2
        assert meta["numberOfWaveFrequencySequenceParameters"] == 2
        assert meta["frequencySequenceParameters"] == [(3, 50), (1, 10)]
    if pdt in (100, 102):
        assert meta["number"] == 4
        assert meta["totalNumber"] == 25
    np.testing.assert_allclose(arrays[0].reshape(4, 6), arr, rtol=1e-5, atol=1e-5)

    ecc = pytest.importorskip("eccodes") if importlib.util.find_spec("eccodes") else None
    if ecc is not None:
        gid = ecc.codes_new_from_message(out.read_bytes())
        try:
            assert ecc.codes_get_long(gid, "productDefinitionTemplateNumber") == pdt
            assert ecc.codes_get_long(gid, "waveDirectionNumber") == 1
            assert ecc.codes_get_long(gid, "numberOfWaveDirections") == 4
            assert ecc.codes_get_long(gid, "waveFrequencyNumber") == 1
            assert ecc.codes_get_long(gid, "numberOfWaveFrequencies") == 3
            if pdt in (99, 100):
                dirs = ecc.codes_get_long_array(gid, "scaledValuesOfWaveDirections")
                freqs = ecc.codes_get_long_array(gid, "scaledValuesOfWaveFrequencies")
                assert list(dirs) == [0, 900, 1800, 2700]
                assert list(freqs) == [50, 100, 250]
            ecc_vals = ecc.codes_get_double_array(gid, "values").reshape(4, 6)
            np.testing.assert_allclose(ecc_vals, arr.astype(np.float64), rtol=1e-5, atol=1e-5)
        finally:
            ecc.codes_release(gid)


def test_wave_spectra_xarray_hypercube_and_period_range_4103_4104(tmp_path: Path) -> None:
    """2D wave spectra Dataset round-trips via to_grib and PDT 4.103/4.104 encode cleanly."""
    dirs_deg = np.array([0.0, 90.0, 180.0], dtype=np.float64)
    freqs_hz = np.array([0.05, 0.15], dtype=np.float64)
    lats = np.array([10.0, 15.0, 20.0], dtype=np.float64)
    lons = np.array([110.0, 115.0, 120.0, 125.0], dtype=np.float64)
    spec_vals = np.arange(1, 3 * 2 * 3 * 4 + 1, dtype=np.float32).reshape(3, 2, 3, 4) * 0.25

    da = xr.DataArray(
        spec_vals,
        dims=("direction", "frequency", "latitude", "longitude"),
        coords={
            "direction": dirs_deg,
            "frequency": freqs_hz,
            "latitude": lats,
            "longitude": lons,
        },
        name="d2fd",
    )
    out = tmp_path / "spectra_4d.grib2"
    to_grib(
        da,
        out,
        pdt=4.99,
        bits_per_value=24,
        grib_keys={"discipline": 10, "parameterCategory": 0, "parameterNumber": 0},
        no_warn=True,
    )
    ds = open_dataset(str(out))
    try:
        assert "directionNumber" in ds.dims
        assert "frequencyNumber" in ds.dims
        assert ds.sizes["directionNumber"] == 3
        assert ds.sizes["frequencyNumber"] == 2
        vname = next(iter(ds.data_vars))
        np.testing.assert_allclose(ds[vname].values, spec_vals, rtol=1e-5, atol=1e-5)
    finally:
        ds.close()

    # Period-range PDT 4.103 & 4.104
    pr_out = tmp_path / "wave_period_103_104.grib2"
    field = np.full((3, 4), 2.25, dtype=np.float32)
    with GribWriter(
        pr_out,
        bits_per_value=24,
        grib_keys=_ll_keys(
            3,
            4,
            discipline=10,
            parameterCategory=0,
            parameterNumber=3,
            typeOfWavePeriodInterval=2,
            lowerWavePeriodLimit=8.0,
            upperWavePeriodLimit=12.5,
        ),
    ) as w:
        w.write(field, pdt="4.103")
        w.write(field + 0.5, pdt="4.104", perturbationNumber=2, numberOfForecastsInEnsemble=10)

    metas, _ = _decode_all_messages(pr_out)
    assert [m["productDefinitionTemplateNumber"] for m in metas] == [103, 104]


def test_wave_spectra_validation_errors(tmp_path: Path) -> None:
    """Invalid wave bin definitions and mismatched deterministic/ensemble PDTs must error."""
    arr = np.ones((2, 2), dtype=np.float32)
    out = tmp_path / "invalid_ws.grib2"
    ll = _ll_keys(2, 2)
    with pytest.raises(ValueError, match="numberOfWaveDirections"):
        with GribWriter(out, pdt=99) as w:
            w.write(
                arr,
                **ll,
                wave_spectra={
                    "numberOfWaveDirections": 4,
                    "waveDirections": [0.0, 90.0],
                    "waveFrequencies": [0.1, 0.2],
                },
            )
    with pytest.raises(ValueError, match="non-negative"):
        with GribWriter(out, pdt=99) as w:
            w.write(
                arr,
                **ll,
                wave_spectra={
                    "waveDirections": [0.0, 90.0],
                    "waveFrequencies": [-0.05, 0.1],
                },
            )
    with pytest.raises(ValueError, match="deterministic"):
        with GribWriter(out, pdt=99) as w:
            w.write(arr, **ll, number=1, totalNumber=10, wave_spectra=_sample_wave_spectra_cfg(99))


def test_extended_section3_cross_section_hovmoller_time_section_roundtrip(tmp_path: Path) -> None:
    """Section 3.1000, 3.1100, and 3.1200 round-trip cleanly through writer APIs."""
    # 3.1000 cross_section via xarray
    cs_vals = np.linspace(220.0, 290.0, 12, dtype=np.float32).reshape(3, 4)
    cs_da = xr.DataArray(
        cs_vals,
        dims=("vertical", "horizontal"),
        coords={"vertical": [1000.0, 500.0, 200.0]},
        name="t",
    )
    cs_path = tmp_path / "cross_section.grib2"
    to_grib(
        cs_da,
        cs_path,
        grid_type="cross_section",
        bits_per_value=24,
        grib_keys={
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "longitudeOfFirstGridPointInDegrees": 100.0,
            "latitudeOfLastGridPointInDegrees": 30.0,
            "longitudeOfLastGridPointInDegrees": 130.0,
            "verticalMeaning": 100,
        },
        no_warn=True,
    )
    cs_metas, cs_arrays = _decode_all_messages(cs_path)
    assert cs_metas[0]["gridType"] == "cross_section"
    np.testing.assert_allclose(cs_arrays[0].reshape(3, 4), cs_vals, rtol=1e-5, atol=1e-5)

    # 3.1100 Hovmoller & 3.1200 time_section via GribWriter
    hm_path = tmp_path / "hovmoller.grib2"
    hm_vals = np.linspace(1.0, 8.0, 8, dtype=np.float32).reshape(2, 4)
    with GribWriter(
        hm_path,
        grid_type="Hovmoller",
        bits_per_value=24,
        grib_keys={
            "shortName": "2t",
            "numberOfHorizontalPoints": 4,
            "numberOfTimeSteps": 2,
            "dataDate": 20260401,
            "dataTime": 1200,
            "timeIncrement": 6,
            "indicatorOfUnitOfTimeRange": 1,
        },
    ) as w:
        w.write(hm_vals)
    hm_metas, hm_arrays = _decode_all_messages(hm_path)
    assert hm_metas[0]["gridType"] == "Hovmoller"
    np.testing.assert_allclose(hm_arrays[0].reshape(2, 4), hm_vals, rtol=1e-5, atol=1e-5)

    ts_path = tmp_path / "time_section.grib2"
    ts_da = xr.DataArray(
        np.linspace(10.0, 60.0, 6, dtype=np.float32).reshape(3, 2),
        dims=("time_step", "vertical"),
        coords={"vertical": [1000.0, 500.0]},
        name="u",
    )
    to_grib(
        ts_da,
        ts_path,
        grid_type="time_section",
        bits_per_value=24,
        grib_keys={"dataDate": 20260402, "timeIncrement": 3, "indicatorOfUnitOfTimeRange": 1},
        no_warn=True,
    )
    ts_metas, ts_arrays = _decode_all_messages(ts_path)
    assert ts_metas[0]["gridType"] == "time_section"
    np.testing.assert_allclose(ts_arrays[0].reshape(3, 2), ts_da.values, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("packing", ["grid_simple", "grid_ccsds", "grid_jpeg", "grid_ieee"])
def test_quantize_bits_none_is_exact_lossless_bypass(tmp_path: Path, packing: str) -> None:
    """``quantize_bits=None`` must produce identical bytes to unquantized encoding."""
    arr = np.linspace(-15.12345, 42.98765, 64, dtype=np.float32).reshape(8, 8)
    base_keys = _ll_keys(8, 8, shortName="2t")
    p_base = tmp_path / f"{packing}_base.grib2"
    p_none = tmp_path / f"{packing}_none.grib2"
    bpv = 24 if packing != "grid_ieee" else 32
    precision = 2 if packing == "grid_ieee" else 1
    vals_in = arr.astype(np.float64) if packing == "grid_ieee" else arr

    with GribWriter(p_base, packing=packing, bits_per_value=bpv, precision=precision, grib_keys=base_keys) as w:
        w.write(vals_in)
    with GribWriter(
        p_none,
        packing=packing,
        bits_per_value=bpv,
        precision=precision,
        quantize_bits=None,
        grib_keys=base_keys,
    ) as w:
        w.write(vals_in)
    assert p_base.read_bytes() == p_none.read_bytes()


def test_quantize_validation_and_bounds_never_clamped(tmp_path: Path) -> None:
    """Out-of-range quantize_bits, booleans, and invalid modes must error loudly."""
    arr = np.ones((4, 4), dtype=np.float32)
    out = tmp_path / "bad_q.grib2"
    keys = _ll_keys(4, 4, shortName="2t")
    for bad_q in (0, -2, True, 24):
        with pytest.raises(ValueError):
            with GribWriter(out, quantize_bits=bad_q, grib_keys=keys) as w:
                w.write(arr)
    with pytest.raises(ValueError, match="quantize"):
        with GribWriter(out, quantize_bits=12, quantize_mode="stochastic", grib_keys=keys) as w:
            w.write(arr)
    # float64 supports 1..=52 bits cleanly
    ok64 = tmp_path / "ok64.grib2"
    arr64 = np.linspace(1.0, 2.0, 16, dtype=np.float64).reshape(4, 4)
    with GribWriter(
        ok64,
        packing="grid_ieee",
        precision=2,
        quantize_bits=36,
        grib_keys=keys,
    ) as w:
        w.write(arr64)
    _, decoded = _decode_all_messages(ok64)
    np.testing.assert_allclose(decoded[0].reshape(4, 4), arr64, rtol=1e-9, atol=1e-9)

    bad64 = tmp_path / "bad64.grib2"
    with pytest.raises(ValueError, match="52"):
        with GribWriter(bad64, packing="grid_ieee", precision=2, quantize_bits=53, grib_keys=keys) as w:
            w.write(arr64)


@pytest.mark.parametrize("packing", ["grid_ccsds", "grid_jpeg"])
@pytest.mark.parametrize("mode", ["round", "truncate"])
def test_quantize_bounded_error_compression_and_bitmap_preservation(
    tmp_path: Path,
    packing: str,
    mode: str,
) -> None:
    """Mantissa quantization improves CCSDS/J2K compression within bit bound and preserves NaNs/constants."""
    yy, _xx = np.mgrid[0:64, 0:64]
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.08, size=(64, 64)).astype(np.float32)
    smooth = (20.0 + 1.5 * np.cos(yy * 0.05) + noise).astype(np.float32)
    masked = smooth.copy()
    masked[3, 7] = np.nan
    masked[19, 24] = np.nan
    const_field = np.full((64, 64), 1013.25, dtype=np.float32)

    p_lossless = tmp_path / f"{packing}_{mode}_lossless.grib2"
    p_quant = tmp_path / f"{packing}_{mode}_q5.grib2"
    keys = _ll_keys(64, 64, shortName="2t")

    with GribWriter(p_lossless, packing=packing, bits_per_value=24, grib_keys=keys) as w:
        w.write(masked)
        w.write(const_field)
    with GribWriter(
        p_quant,
        packing=packing,
        bits_per_value=24,
        quantize_bits=5,
        quantize_mode=mode,
        grib_keys=keys,
    ) as w:
        w.write(masked)
        w.write(const_field)

    assert p_quant.stat().st_size < p_lossless.stat().st_size
    metas, arrays = _decode_all_messages(p_quant)
    assert metas[0]["bitsPerValue"] == 24
    assert metas[1]["bitsPerValue"] == 0

    dec_masked = arrays[0].reshape(64, 64)
    np.testing.assert_array_equal(np.isnan(dec_masked), np.isnan(masked))
    valid = ~np.isnan(masked)
    max_rel = float(np.max(np.abs(dec_masked[valid] - masked[valid]) / np.abs(masked[valid])))
    assert max_rel <= 2.0 ** (-4)
    np.testing.assert_allclose(arrays[1].reshape(64, 64), const_field, rtol=1e-6, atol=1e-6)


def test_parallel_batch_encode_pool_parity_and_validation(tmp_path: Path) -> None:
    """Parallel encode pool matches num_threads=1 byte-for-byte and validates pool parameters."""
    n_msgs = 8
    arrs = np.stack(
        [
            np.linspace(250.0 + k, 305.0 + k, 64, dtype=np.float32).reshape(8, 8)
            for k in range(n_msgs)
        ],
        axis=0,
    )
    da = xr.DataArray(
        arrs,
        dims=("step", "latitude", "longitude"),
        coords={
            "step": [k * 6 for k in range(n_msgs)],
            "latitude": np.linspace(-35.0, 35.0, 8),
            "longitude": np.linspace(0.0, 35.0, 8),
        },
        name="t2m",
    )

    with pytest.raises(ValueError, match="num_threads"):
        to_grib(da, tmp_path / "bad_threads.grib2", num_threads=0, no_warn=True)
    with pytest.raises(ValueError, match="wavefront_bytes"):
        to_grib(da, tmp_path / "bad_wf.grib2", wavefront_bytes=0, no_warn=True)

    p_ser = tmp_path / "pool_ser.grib2"
    p_par = tmp_path / "pool_par.grib2"
    common_kw: dict[str, Any] = {
        "packing": "grid_ccsds",
        "bits_per_value": 16,
        "quantize_bits": 10,
        "quantize_mode": "round",
        "wavefront_bytes": 512,
        "grib_keys": {"shortName": "2t", "dataDate": 20260301},
        "no_warn": True,
    }
    to_grib(da, p_ser, num_threads=1, **common_kw)
    to_grib(da, p_par, num_threads=4, **common_kw)
    assert p_ser.read_bytes() == p_par.read_bytes()

    ds = gribx.open_dataset(str(p_par))
    try:
        assert ds.sizes["step"] == n_msgs
        np.testing.assert_allclose(ds["t2m"].values, arrs, rtol=1e-2, atol=1e-2)
    finally:
        ds.close()


def test_float_pdt_4101_key_overrides_and_to_grib_formula_wave_spectra(tmp_path: Path) -> None:
    """Float PDTs 4.101-4.104 resolve exactly without 4.10 truncation and formula DataArrays encode."""
    arr = np.linspace(0.05, 1.25, 12, dtype=np.float32).reshape(3, 4)
    ws_formula = _sample_wave_spectra_cfg(101)
    ws_formula_meta = {
        **ws_formula,
        "discipline": 10,
        "parameterCategory": 0,
        "parameterNumber": 3,
    }

    # 1. Ambiguous floats (4.1 / 4.100) must reject loudly rather than silently mapping to PDT 4.10
    for bad_float in (4.1, 4.100):
        with pytest.raises(ValueError, match="ambiguous"):
            encode_grib2(arr, shortName="swh", pdt=bad_float)
        with pytest.raises(ValueError, match="ambiguous"):
            with GribWriter(tmp_path / "bad_f.grib2", grib_keys=_ll_keys(4, 3)) as w:
                w.write(arr, key_overrides={"pdt": bad_float})

    # 2. GribWriter.write / write_batch / write_array normalize key_overrides={'pdt': 4.101}
    p_write = tmp_path / "ko_write_4101.grib2"
    with GribWriter(p_write, bits_per_value=24, grib_keys=_ll_keys(4, 3, **ws_formula_meta)) as w:
        w.write(arr, key_overrides={"pdt": 4.101})

    p_batch = tmp_path / "ko_batch_4102.grib2"
    with GribWriter(p_batch, bits_per_value=24) as w:
        w.write_batch(
            [arr],
            [_ll_keys(4, 3, **ws_formula_meta, perturbationNumber=2, numberOfForecastsInEnsemble=5)],
            key_overrides={"pdt": 4.102},
        )

    p_arr = tmp_path / "ko_arr_4101.grib2"
    da_2d = xr.DataArray(
        arr,
        dims=("latitude", "longitude"),
        coords={"latitude": [0.0, 1.0, 2.0], "longitude": [100.0, 101.0, 102.0, 103.0]},
        name="swh",
    )
    with GribWriter(p_arr, bits_per_value=24, grib_keys=ws_formula_meta) as w:
        w.write_array(da_2d, key_overrides={"pdt": 4.101}, no_warn=True)

    assert _decode_all_messages(p_write)[0][0]["productDefinitionTemplateNumber"] == 101
    assert _decode_all_messages(p_batch)[0][0]["productDefinitionTemplateNumber"] == 102
    assert _decode_all_messages(p_arr)[0][0]["productDefinitionTemplateNumber"] == 101

    # 3. to_grib(..., pdt=4.101, wave_spectra=...) on DataArray with float direction/frequency coords
    dirs_deg = np.array([0.0, 90.0, 180.0, 270.0], dtype=np.float64)
    freqs_hz = np.array([0.05, 0.10, 0.25], dtype=np.float64)
    lats = np.array([10.0, 15.0, 20.0], dtype=np.float64)
    lons = np.array([110.0, 115.0, 120.0, 125.0], dtype=np.float64)
    spec_4d = np.arange(1, 4 * 3 * 3 * 4 + 1, dtype=np.float32).reshape(4, 3, 3, 4) * 0.1
    da_formula = xr.DataArray(
        spec_4d,
        dims=("direction", "frequency", "latitude", "longitude"),
        coords={
            "direction": dirs_deg,
            "frequency": freqs_hz,
            "latitude": lats,
            "longitude": lons,
        },
        name="d2fd",
    )
    p_formula_xr = tmp_path / "spectra_4d_formula_4101.grib2"
    to_grib(
        da_formula,
        p_formula_xr,
        pdt=4.101,
        wave_spectra=ws_formula,
        bits_per_value=24,
        grib_keys={"discipline": 10, "parameterCategory": 0, "parameterNumber": 0},
        no_warn=True,
    )
    metas_4d, arrays_4d = _decode_all_messages(p_formula_xr)
    assert len(metas_4d) == 12
    assert all(m["productDefinitionTemplateNumber"] == 101 for m in metas_4d)
    assert np.allclose(np.stack(arrays_4d).reshape(4, 3, 3, 4), spec_4d, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("pdt", [99, 102])
def test_wave_spectra_template_cloning_preserves_bins_and_rejects_surface_override(
    tmp_path: Path, pdt: int
) -> None:
    """Cloning PDT 4.99/4.102 preserves wave bins/headers across step/process overrides."""
    tpl_path = tmp_path / f"wave_tpl_{pdt}.grib2"
    arr = np.linspace(0.1, 2.4, 12, dtype=np.float64).reshape(3, 4)
    extra: dict[str, Any] = {
        **_ll_keys(4, 3, discipline=10, parameterCategory=0, parameterNumber=3, startStep=0),
        **_sample_wave_spectra_cfg(pdt),
    }
    if pdt == 102:
        extra.update(
            {
                "typeOfEnsembleForecast": 3,
                "perturbationNumber": 2,
                "numberOfForecastsInEnsemble": 10,
            }
        )
    with GribWriter(tpl_path, pdt=pdt, bits_per_value=24, grib_keys=extra) as w:
        w.write(arr)

    tpl_bytes = tpl_path.read_bytes()
    cloned = encode_grib2(
        arr * 2.0,
        template=tpl_bytes,
        startStep=6,
        generatingProcessIdentifier=42,
    )
    meta_after = GribIndex.from_bytes(cloned).meta_one(0)
    assert _section4_pdt(cloned) == pdt
    assert meta_after["numberOfDirections"] == 4
    assert meta_after["numberOfFrequencies"] == 3
    assert meta_after["directionNumber"] == 1
    assert meta_after["frequencyNumber"] == 1
    assert meta_after["startStep"] == 6
    assert meta_after["generatingProcessIdentifier"] == 42
    if pdt == 102:
        assert meta_after["number"] == 2
        assert meta_after["totalNumber"] == 10
    np.testing.assert_allclose(
        GribIndex.from_bytes(cloned).decode_one(0, dtype="float64").reshape(3, 4),
        arr * 2.0,
        rtol=1e-5,
        atol=1e-5,
    )

    with pytest.raises(ValueError, match="no fixed surfaces"):
        encode_grib2(arr, template=tpl_bytes, typeOfLevel="isobaricInhPa", level=500)

    # xarray to_grib(..., template=...) on surface-less PDT 4.99/4.102 must also succeed cleanly.
    ds = open_dataset(str(tpl_path))
    try:
        vname = next(iter(ds.data_vars))
        out_xr = tmp_path / f"wave_xr_cloned_{pdt}.grib2"
        to_grib(ds[vname], out_xr, template=tpl_path, grib_keys={"startStep": 9}, no_warn=True)
        m_xr = GribIndex.open(str(out_xr)).meta_one(0)
        assert _section4_pdt(out_xr.read_bytes()) == pdt
        assert m_xr["numberOfDirections"] == 4
        assert m_xr["numberOfFrequencies"] == 3
        assert m_xr["startStep"] == 9
        out_xr_scaled = tmp_path / f"wave_xr_scaled_{pdt}.grib2"
        to_grib(ds[vname] * 1.5, out_xr_scaled, template=tpl_path, grib_keys={"startStep": 12}, no_warn=True)
        assert _section4_pdt(out_xr_scaled.read_bytes()) == pdt
        assert GribIndex.open(str(out_xr_scaled)).meta_one(0)["startStep"] == 12
        with pytest.raises(ValueError, match="no fixed surfaces"):
            to_grib(
                ds[vname],
                tmp_path / f"wave_xr_bad_{pdt}.grib2",
                template=tpl_path,
                grib_keys={"typeOfLevel": "surface"},
                no_warn=True,
            )
    finally:
        ds.close()
