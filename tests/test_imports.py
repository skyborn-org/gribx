"""Single-source version and basic import checks for gribx."""

from __future__ import annotations

import ast
from importlib import metadata
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
_DOCS_SNIPPET_RE = re.compile(
    r"(?P<tab>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*\{\s*code\s*:\s*\[(?P<body>.*?)\]\.join\(['\"]\\n['\"]\)",
    re.DOTALL,
)


def _normalize_pep440(ver: str) -> str:
    # Normalize Cargo pre-release style (e.g. 0.1.0-alpha.0) to PEP 440 (0.1.0a0) if used later.
    return re.sub(r"-alpha\.(\d+)", r"a\1", re.sub(r"-beta\.(\d+)", r"b\1", ver))


def _extract_readme_python_snippets(readme_text: str) -> dict[str, str]:
    return {
        f"README.md#snippet-{idx}": match.group(1)
        for idx, match in enumerate(_PYTHON_FENCE_RE.finditer(readme_text), start=1)
    }


def _extract_docs_app_snippets(app_js_text: str) -> dict[str, str]:
    snippets: dict[str, str] = {}
    for match in _DOCS_SNIPPET_RE.finditer(app_js_text):
        tab = match.group("tab")
        raw_lines = [line.strip().rstrip(",") for line in match.group("body").splitlines() if line.strip()]
        code_lines = [str(ast.literal_eval(item)) for item in raw_lines]
        snippets[f"docs/app.js#{tab}"] = "\n".join(code_lines)
    return snippets


def _extract_gribx_symbols(python_source: str) -> set[str]:
    tree = ast.parse(python_source)
    symbols: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "gribx":
            symbols.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module == "gribx":
            for alias in node.names:
                if alias.name != "*":
                    symbols.add(alias.name)
    return symbols


def _find_missing_documented_exports(
    snippets: dict[str, str],
    exported_names: set[str],
    module: Any,
) -> list[str]:
    errors: list[str] = []
    for source_name, code in sorted(snippets.items()):
        for symbol in sorted(_extract_gribx_symbols(code)):
            if symbol not in exported_names:
                errors.append(f"{source_name}: gribx.{symbol} is missing from gribx.__all__")
            try:
                getattr(module, symbol)
            except AttributeError:
                errors.append(f"{source_name}: gribx.{symbol} does not resolve at runtime")
    return errors


def test_version_present():
    import gribx
    from gribx import _gribx_rs

    assert gribx.__version__ == _gribx_rs.__version__
    assert _normalize_pep440(gribx.__version__) == metadata.version("gribx")


def test_registry_info():
    import gribx

    info = gribx.registry_info()
    assert info["eccodes_version"] == "2.51.0"
    assert info["inflate_ms"] < 50.0
    assert info["unique_predicates"] > 3000


def test_top_level_open_file_export():
    import gribx
    from gribx import hypercube

    assert "open_file" in gribx.__all__
    assert "open_fieldset" in gribx.__all__
    assert "encode_grib1_message" in gribx.__all__
    assert "bundle_grib2_messages" in gribx.__all__
    assert gribx.open_file is hypercube.open_file
    assert gribx.open_fieldset is hypercube.open_fieldset


@pytest.mark.parametrize("initial", [False, True])
def test_import_preserves_dont_write_bytecode(tmp_path: Path, initial: bool) -> None:
    """Importing gribx and every module in src/gribx must not mutate sys.dont_write_bytecode."""
    pkg_dir = Path(__file__).resolve().parents[1] / "src" / "gribx"
    module_names = ["gribx"] + [
        f"gribx.{p.stem}"
        for p in sorted(pkg_dir.glob("*.py"))
        if p.stem != "__init__"
    ]
    env = os.environ.copy()
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env["PYTHONPYCACHEPREFIX"] = str(tmp_path / "pycache")
    src_dir = str(pkg_dir.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    script = (
        "import importlib, sys\n"
        f"sys.dont_write_bytecode = {initial!r}\n"
        f"mods = {module_names!r}\n"
        "for name in mods:\n"
        "    importlib.import_module(name)\n"
        f"    assert sys.dont_write_bytecode is {initial!r}, "
        "f'{name} mutated sys.dont_write_bytecode to {sys.dont_write_bytecode!r}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_top_level_probe_storage_medium_export(tmp_path: Path):
    import gribx
    from gribx import planner

    assert "probe_storage_medium" in gribx.__all__
    assert gribx.probe_storage_medium is planner.probe_storage_medium

    info = gribx.probe_storage_medium(tmp_path)
    assert isinstance(info, dict)
    assert "medium" in info
    assert "read_strategy" in info

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            (
                "import sys, gribx; "
                "assert 'gribx.planner' not in sys.modules; "
                "fn = gribx.probe_storage_medium; "
                "assert 'gribx.planner' in sys.modules and callable(fn)"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_check_grib_returns_valid_key(tmp_path: Path):
    import gribx

    raw = gribx.encode_grib2_message(
        [273.15, 280.0, 290.0, 300.0],
        {
            "shortName": "t",
            "typeOfLevel": "surface",
            "level": 0,
            "gridType": "regular_ll",
            "Nx": 2,
            "Ny": 2,
            "latitudeOfFirstGridPointInDegrees": 10.0,
            "latitudeOfLastGridPointInDegrees": 20.0,
            "longitudeOfFirstGridPointInDegrees": 20.0,
            "longitudeOfLastGridPointInDegrees": 30.0,
            "iDirectionIncrementInDegrees": 10.0,
            "jDirectionIncrementInDegrees": 10.0,
            "jScansPositively": 1,
            "dataDate": 20240115,
            "dataTime": 0,
        },
    )
    sample_path = tmp_path / "valid_sample.grib2"
    sample_path.write_bytes(raw)

    for source in (sample_path, raw):
        report = gribx.check_grib(source, strict=True)
        assert isinstance(report, dict)
        assert "valid" in report
        assert report["valid"] is True
        assert "ok" not in report


def test_documented_snippets_exports_and_check_grib_key():
    import gribx

    readme_path = _REPO_ROOT / "README.md"
    docs_app_path = _REPO_ROOT / "docs" / "app.js"

    readme_snippets = _extract_readme_python_snippets(readme_path.read_text(encoding="utf-8"))
    docs_snippets = _extract_docs_app_snippets(docs_app_path.read_text(encoding="utf-8"))
    assert readme_snippets, "Expected Python snippets in README.md"
    assert docs_snippets, "Expected CODE_SNIPPETS entries in docs/app.js"

    all_snippets = {**readme_snippets, **docs_snippets}
    discovered_symbols = {
        sym for code in all_snippets.values() for sym in _extract_gribx_symbols(code)
    }
    assert "probe_storage_medium" in discovered_symbols
    assert "check_grib" in discovered_symbols

    exported = set(gribx.__all__)
    errors = _find_missing_documented_exports(all_snippets, exported, gribx)
    assert not errors, "Broken documented gribx exports:\n" + "\n".join(errors)

    # Verify the check catches missing exports if a documented symbol is removed from __all__.
    reduced_errors = _find_missing_documented_exports(
        all_snippets,
        exported - {"probe_storage_medium"},
        gribx,
    )
    assert any("probe_storage_medium" in err for err in reduced_errors)

    # Verify docs/app.js batch snippet uses val["valid"] and never val["ok"].
    batch_code = docs_snippets["docs/app.js#batch"]
    assert 'val["valid"]' in batch_code
    assert 'val["ok"]' not in batch_code
