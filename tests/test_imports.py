"""Single-source version and basic import checks for gribx."""

from __future__ import annotations

from importlib import metadata
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


def _normalize_pep440(ver: str) -> str:
    # Normalize Cargo pre-release style (e.g. 0.1.0-alpha.0) to PEP 440 (0.1.0a0) if used later.
    return re.sub(r"-alpha\.(\d+)", r"a\1", re.sub(r"-beta\.(\d+)", r"b\1", ver))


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

