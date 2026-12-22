"""Differential metadata parity tests comparing gribx against ecCodes 2.51.0."""

from __future__ import annotations

import os
import pathlib
import sys
import pytest

sys.dont_write_bytecode = True

ORACLE_KEYS = [
    "edition",
    "centre",
    "centreDescription",
    "subCentre",
    "paramId",
    "shortName",
    "name",
    "units",
    "cfName",
    "cfVarName",
    "typeOfLevel",
    "level",
    "stepType",
    "dataDate",
    "dataTime",
    "endStep",
    "validityDate",
    "validityTime",
    "dataType",
    "gridDefinitionDescription",
]


def _resolve_corpus_dirs() -> list[tuple[str, pathlib.Path]]:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates = [
        (
            "eccodes_samples",
            os.environ.get("GRIBX_ECCODES_SAMPLES"),
            repo_root.parent / "eccodes" / "samples",
        ),
        (
            "cfgrib_samples",
            os.environ.get("GRIBX_CFGRIB_SAMPLES"),
            repo_root.parent / "cfgrib" / "tests" / "sample-data",
        ),
    ]
    out: list[tuple[str, pathlib.Path]] = []
    for label, env_val, default_path in candidates:
        p = pathlib.Path(env_val) if env_val else default_path
        if p.is_dir():
            out.append((label, p))
    return out


def _read_eccodes_oracle(path: pathlib.Path) -> list[dict]:
    import eccodes

    eccodes.codes_grib_multi_support_on()
    rows: list[dict] = []
    with open(path, "rb") as f:
        while True:
            try:
                h = eccodes.codes_grib_new_from_file(f)
            except Exception:
                break
            if h is None:
                break
            try:
                row = {}
                for k in ORACLE_KEYS:
                    if not eccodes.codes_is_defined(h, k):
                        row[k] = None
                        continue
                    try:
                        if k == "level":
                            row[k] = float(eccodes.codes_get(h, k))
                        else:
                            row[k] = eccodes.codes_get(h, k)
                    except eccodes.KeyValueNotFoundError:
                        row[k] = None
                rows.append(row)
            finally:
                eccodes.codes_release(h)
    return rows


def _eccodes_c_api_version(eccodes_mod: object) -> str:
    raw = eccodes_mod.codes_get_api_version()
    if isinstance(raw, int):
        major = raw // 10000
        minor = (raw // 100) % 100
        patch = raw % 100
        return f"{major}.{minor}.{patch}"
    return str(raw).strip()


def test_registry_parity_against_eccodes_corpus():
    eccodes = pytest.importorskip("eccodes")
    import gribx

    embedded_ver = gribx.registry_info()["eccodes_version"]
    c_api_ver = _eccodes_c_api_version(eccodes)
    if c_api_ver.split(".")[:2] != embedded_ver.split(".")[:2]:
        pytest.skip(
            f"installed ecCodes C library {c_api_ver} (python {eccodes.__version__}) "
            f"does not match embedded registry {embedded_ver}"
        )

    corpora = _resolve_corpus_dirs()
    if not corpora:
        pytest.skip("No local ecCodes/cfgrib sample corpus found")

    grib_files: list[pathlib.Path] = []
    for _, root in corpora:
        for p in sorted(root.iterdir()):
            if not (p.name.endswith(".tmpl") or p.name.endswith(".grib")):
                continue
            with open(p, "rb") as f:
                if f.read(4) == b"GRIB":
                    grib_files.append(p)

    assert grib_files, "Expected at least one GRIB file in sample corpora"

    total_messages = 0
    mismatches: list[str] = []

    for path in grib_files:
        expected_rows = _read_eccodes_oracle(path)
        actual_rows = gribx.probe_file_metadata(str(path))
        if len(actual_rows) != len(expected_rows):
            mismatches.append(
                f"{path.name}: message count actual={len(actual_rows)} != expected={len(expected_rows)}"
            )
            continue
        for idx, (exp, act) in enumerate(zip(expected_rows, actual_rows)):
            total_messages += 1
            for k in ORACLE_KEYS:
                ev = exp[k]
                if ev is None:
                    continue
                av = act[k]
                if k == "level":
                    if abs(float(av) - float(ev)) > 1e-9:
                        mismatches.append(f"{path.name}[{idx}].{k}: actual={av!r} != expected={ev!r}")
                elif av != ev:
                    mismatches.append(f"{path.name}[{idx}].{k}: actual={av!r} != expected={ev!r}")

    assert not mismatches, (
        f"Found {len(mismatches)} mismatches across {total_messages} messages:\n"
        + "\n".join(mismatches[:40])
    )
    assert total_messages >= 800, f"Expected >= 800 messages tested, got {total_messages}"
