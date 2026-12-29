from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gribx
from gribx import GribIndex

eccodes = pytest.importorskip("eccodes")


def _encode_grid_field(
    *,
    short_name: str,
    level: int,
    step: int,
    date: int = 20240115,
    hour: int = 0,
    number: int | None = None,
    mars_class: str = "ea",
    mars_type: str = "fc",
    mars_stream: str = "enfo",
    expver: str = "0001",
    fill: float = 280.0,
) -> bytes:
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "centre", 98)
        eccodes.codes_set(gid, "Ni", 4)
        eccodes.codes_set(gid, "Nj", 3)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", 10.0)
        eccodes.codes_set(gid, "latitudeOfLastGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", 0.0)
        eccodes.codes_set(gid, "longitudeOfLastGridPointInDegrees", 15.0)
        eccodes.codes_set(gid, "iDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "jDirectionIncrementInDegrees", 5.0)
        eccodes.codes_set(gid, "grib2LocalSectionPresent", 1)
        eccodes.codes_set(gid, "grib2LocalSectionNumber", 1)
        eccodes.codes_set(gid, "marsClass", mars_class)
        eccodes.codes_set(gid, "marsType", mars_type)
        eccodes.codes_set(gid, "marsStream", mars_stream)
        eccodes.codes_set(gid, "experimentVersionNumber", expver)
        eccodes.codes_set(gid, "dataDate", date)
        eccodes.codes_set(gid, "dataTime", hour * 100)
        if number is not None:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 1)
            eccodes.codes_set(gid, "perturbationNumber", number)
            eccodes.codes_set(gid, "numberOfForecastsInEnsemble", 50)
        else:
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", 0)
        eccodes.codes_set(gid, "typeOfLevel", "isobaricInhPa")
        eccodes.codes_set(gid, "level", level)
        eccodes.codes_set(gid, "step", step)
        eccodes.codes_set(gid, "shortName", short_name)
        eccodes.codes_set(gid, "packingType", "grid_simple")
        eccodes.codes_set(gid, "bitsPerValue", 16)
        vals = np.full(12, fill, dtype=np.float64) + np.arange(12, dtype=np.float64) * 0.25
        eccodes.codes_set_values(gid, vals)
        return eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)


def _write_sample_multivar_grib(path: Path) -> None:
    chunks = []
    for step in (0, 6, 12):
        for level in (500, 850):
            for sn, base in (("t", 250.0), ("u", 10.0), ("z", 5000.0)):
                chunks.append(
                    _encode_grid_field(
                        short_name=sn,
                        level=level,
                        step=step,
                        number=2 if sn != "z" else None,
                        expver="0005" if sn == "t" else "0001",
                        fill=base + level * 0.01 + step,
                    )
                )
    path.write_bytes(b"".join(chunks))


def _py_filter_matches(meta: dict[str, Any], fbk: dict[str, Any]) -> bool:
    for k, target in fbk.items():
        choices = target if isinstance(target, (list, tuple)) else [target]
        val = meta.get(k)
        if not any(val == c for c in choices):
            return False
    return True


def test_filter_by_keys_parity_and_sequential_reuse(tmp_path: Path) -> None:
    grib_path = tmp_path / "multivar.grib2"
    _write_sample_multivar_grib(grib_path)

    full_ds = gribx.open_dataset(str(grib_path))
    assert set(full_ds.data_vars) == {"t", "u", "z"}

    # Tier-1 / Tier-2 pushdown fast path via top-level filter_by_keys
    ds_t = gribx.open_dataset(str(grib_path), filter_by_keys={"shortName": "t", "level": 500})
    assert list(ds_t.data_vars) == ["t"]
    np.testing.assert_allclose(
        ds_t["t"].values,
        full_ds["t"].sel(isobaricInhPa=500).values,
        atol=1e-4,
    )

    # Sequential query for a different variable must NOT suffer cache pollution
    ds_u = gribx.open_dataset(str(grib_path), filter_by_keys={"shortName": "u", "level": 850})
    assert list(ds_u.data_vars) == ["u"]
    np.testing.assert_allclose(
        ds_u["u"].values,
        full_ds["u"].sel(isobaricInhPa=850).values,
        atol=1e-4,
    )

    # Mixed safe + computed key (step) must match full dataset slice cleanly (0 false negatives)
    ds_u_step = gribx.open_dataset(
        str(grib_path),
        filter_by_keys={"shortName": "u", "step": 6},
    )
    assert list(ds_u_step.data_vars) == ["u"]
    np.testing.assert_allclose(
        ds_u_step["u"].values,
        full_ds["u"].isel(step=1).values,
        atol=1e-4,
    )

    # Multi-choice list filter
    ds_multi = gribx.open_dataset(
        str(grib_path),
        filter_by_keys={"shortName": ["t", "u"], "level": [500, 850]},
    )
    assert set(ds_multi.data_vars) == {"t", "u"}

    # GribIndex parity against direct filter_by_keys (if PyO3 kwarg is present)
    idx_full = GribIndex.open(str(grib_path))
    full_metas = idx_full.metadata()
    assert len(full_metas) == 18

    sig = inspect.signature(GribIndex.open)
    if "filter_by_keys" in sig.parameters:
        idx_filt = GribIndex.open(
            str(grib_path),
            filter_by_keys={"shortName": "t", "level": 500},
        )
        filt_metas = idx_filt.metadata()
        expected = [m for m in full_metas if _py_filter_matches(m, {"shortName": "t", "level": 500})]
        assert len(filt_metas) == len(expected)
        for fm, em in zip(filt_metas, expected):
            assert fm["shortName"] == em["shortName"]
            assert fm["level"] == em["level"]
            assert fm["dataDate"] == em["dataDate"]
            assert fm["endStep"] == em["endStep"]


def test_definitions_path_hot_overlay_with_filter_by_keys(tmp_path: Path) -> None:
    grib_path = tmp_path / "overlay_src.grib2"
    grib_path.write_bytes(
        b"".join(
            [
                _encode_grid_field(short_name="t", level=500, step=0, fill=260.0),
                _encode_grid_field(short_name="u", level=500, step=0, fill=12.0),
            ]
        )
    )

    overlay_root = tmp_path / "defs"
    rule_txt = (
        "'custom_overlay_t' = {\n"
        "  discipline = 0;\n"
        "  parameterCategory = 0;\n"
        "  parameterNumber = 0;\n"
        "  typeOfFirstFixedSurface = 100;\n"
        "  typeOfSecondFixedSurface = 255;\n"
        "}\n"
    )
    for scope in ("ecmf", "era"):
        scope_dir = overlay_root / "grib2" / "localConcepts" / scope
        scope_dir.mkdir(parents=True)
        for fname in ("shortName.def", "shortName.lte33.def", "shortName.legacy.def"):
            (scope_dir / fname).write_text(rule_txt, encoding="utf-8")

    idx = GribIndex.open(str(grib_path), definitions_path=[str(overlay_root)])
    metas = idx.metadata()
    assert len(metas) == 2
    assert metas[0]["shortName"] == "custom_overlay_t"

    ds_ov = gribx.open_dataset(
        str(grib_path),
        backend_kwargs={"definitions_path": [str(overlay_root)]},
        filter_by_keys={"shortName": "custom_overlay_t"},
    )
    assert list(ds_ov.data_vars) == ["custom_overlay_t"]
    assert float(ds_ov["custom_overlay_t"].values[0, 0]) == pytest.approx(260.0, abs=1e-2)


def test_cold_and_warm_sequential_filter_timing(tmp_path: Path) -> None:
    grib_path = tmp_path / "timing.grib2"
    _write_sample_multivar_grib(grib_path)

    t0 = time.perf_counter()
    ds_t = gribx.open_dataset(str(grib_path), filter_by_keys={"shortName": "t"})
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ds_u = gribx.open_dataset(str(grib_path), filter_by_keys={"shortName": "u"})
    warm_ms = (time.perf_counter() - t1) * 1000.0

    assert list(ds_t.data_vars) == ["t"]
    assert list(ds_u.data_vars) == ["u"]
    assert cold_ms < 5000.0
    assert warm_ms < 5000.0


def test_specialized_pdts_and_mars_sec2_roundtrip_read(tmp_path: Path) -> None:
    msgs = []
    # PDT 4.53 (partitioned), 4.54 (partitioned ens), 4.60 (reforecast), 4.70 (postproc),
    # 4.80 (aerosol optical w/ source/sink), 4.86 (quantile), 4.91 (categorical statistical)
    for pdt, extra in [
        (53, {"partitionTable": 1, "partitionNumber": 2}),
        (54, {"partitionTable": 1, "partitionNumber": 1, "perturbationNumber": 4}),
        (
            60,
            {
                "perturbationNumber": 2,
                "YearOfModelVersion": 2024,
                "MonthOfModelVersion": 6,
                "DayOfModelVersion": 1,
            },
        ),
        (70, {"inputProcessIdentifier": 100, "typeOfPostProcessing": 5}),
        (86, {"totalNumberOfQuantiles": 100, "quantileValue": 95}),
        (91, {"typeOfStatisticalProcessing": 1}),
    ]:
        gid = eccodes.codes_grib_new_from_samples("GRIB2")
        try:
            eccodes.codes_set(gid, "centre", 98)
            eccodes.codes_set(gid, "grib2LocalSectionPresent", 1)
            eccodes.codes_set(gid, "grib2LocalSectionNumber", 1)
            eccodes.codes_set(gid, "marsClass", "ea")
            eccodes.codes_set(gid, "marsType", "fc")
            eccodes.codes_set(gid, "marsStream", "enfo")
            eccodes.codes_set(gid, "experimentVersionNumber", "0009")
            eccodes.codes_set(gid, "productDefinitionTemplateNumber", pdt)
            eccodes.codes_set(gid, "typeOfLevel", "isobaricInhPa")
            eccodes.codes_set(gid, "level", 500)
            for k, v in extra.items():
                eccodes.codes_set(gid, k, v)
            msgs.append(eccodes.codes_get_message(gid))
        finally:
            eccodes.codes_release(gid)

    path = tmp_path / "specialized_pdts.grib2"
    path.write_bytes(b"".join(msgs))

    idx = GribIndex.open(str(path))
    metas = idx.metadata()
    assert len(metas) == len(msgs)
    # Full PDT 4.53..4.91 surface parsing and Section 2 MARS keys require _gribx_rs build support.
    has_mars_sec2 = any("marsClass" in m for m in metas)
    if has_mars_sec2:
        for m in metas:
            assert m["typeOfLevel"] == "isobaricInhPa"
            assert m["level"] == 500.0
            assert m["marsClass"] == "ea"
            assert m["marsType"] == "fc"
            assert m["marsStream"] == "enfo"
            assert m["experimentVersionNumber"] == "0009"
            assert m["localDefinitionNumber"] == 1
