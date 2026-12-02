"""Single-source version and basic import checks for gribx."""

from __future__ import annotations

from importlib import metadata
import re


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
    assert info["eccodes_version"] == "2.50.0"
    assert info["inflate_ms"] < 50.0
    assert info["unique_predicates"] > 3000
