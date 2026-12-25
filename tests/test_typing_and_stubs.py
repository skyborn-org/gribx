"""Tests for Python >=3.10 metadata, PEP 561 py.typed, _gribx_rs.pyi parity, and startup hygiene."""

from __future__ import annotations

import ast
from importlib import resources
import inspect
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = _REPO_ROOT / "src"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _parse_stub_exports(pyi_path: Path) -> tuple[set[str], dict[str, set[str]], dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"))
    top: set[str] = set()
    cls_members: dict[str, set[str]] = {}
    fn_params: dict[str, list[str]] = {}
    cls_params: dict[str, dict[str, list[str]]] = {}

    def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
        names = (
            [a.arg for a in fn.args.posonlyargs]
            + [a.arg for a in fn.args.args]
            + [a.arg for a in fn.args.kwonlyargs]
        )
        if names and names[0] == "self":
            names = names[1:]
        return names

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top.add(node.name)
            fn_params.setdefault(node.name, _param_names(node))
        elif isinstance(node, ast.ClassDef):
            top.add(node.name)
            members: set[str] = set()
            method_params: dict[str, list[str]] = {}
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    members.add(item.name)
                    method_params.setdefault(item.name, _param_names(item))
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    members.add(item.target.id)
            cls_members[node.name] = members
            cls_params[node.name] = method_params
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            top.add(node.target.id)

    return top, cls_members, fn_params, cls_params


def test_py_typed_marker_present() -> None:
    import gribx

    marker_via_file = Path(gribx.__file__).resolve().with_name("py.typed")
    assert marker_via_file.is_file(), f"Missing py.typed at {marker_via_file}"

    pkg_files = resources.files("gribx")
    assert pkg_files.joinpath("py.typed").is_file(), "gribx/py.typed missing from package resources"


def test_rust_stub_1to1_export_and_signature_parity() -> None:
    import gribx
    from gribx import _gribx_rs

    installed_pyi = Path(gribx.__file__).resolve().with_name("_gribx_rs.pyi")
    repo_pyi = _REPO_SRC / "gribx" / "_gribx_rs.pyi"
    pyi_candidates = [p for p in (installed_pyi, repo_pyi) if p.is_file()]
    assert pyi_candidates, "Could not locate _gribx_rs.pyi"

    rt_top = {
        name for name in dir(_gribx_rs) if not (name.startswith("__") and name.endswith("__"))
    }
    if hasattr(_gribx_rs, "__version__"):
        rt_top.add("__version__")

    checked_dunders = {
        "__len__",
        "__arrow_c_schema__",
        "__arrow_c_array__",
        "__arrow_c_stream__",
        "__dlpack__",
        "__dlpack_device__",
    }

    for pyi_path in pyi_candidates:
        stub_top, stub_classes, fn_params, cls_params = _parse_stub_exports(pyi_path)
        assert rt_top == stub_top, (
            f"Top-level stub mismatch in {pyi_path}: "
            f"missing={sorted(rt_top - stub_top)}, extra={sorted(stub_top - rt_top)}"
        )

        for cls_name, stub_members in stub_classes.items():
            cls = getattr(_gribx_rs, cls_name)
            base_dir = set(dir(object))
            if issubclass(cls, BaseException):
                base_dir |= set(dir(type(cls.__mro__[1]())))
            rt_members = {
                m
                for m in dir(cls)
                if m not in base_dir
                and (not (m.startswith("__") and m.endswith("__")) or m in checked_dunders)
            }
            if issubclass(cls, BaseException):
                assert not (rt_members - stub_members), (
                    f"{cls_name} extra runtime attrs in {pyi_path}: {sorted(rt_members - stub_members)}"
                )
            else:
                stub_cmp = stub_members - {"__repr__", "__init__"}
                rt_cmp = rt_members - {"__init__"}
                assert rt_cmp == stub_cmp, (
                    f"{cls_name} member mismatch in {pyi_path}: "
                    f"missing={sorted(rt_cmp - stub_cmp)}, extra={sorted(stub_cmp - rt_cmp)}"
                )

            for method_name, expected_params in cls_params[cls_name].items():
                target = cls if method_name == "__init__" else getattr(cls, method_name, None)
                if target is None:
                    continue
                try:
                    sig = inspect.signature(target)
                except (ValueError, TypeError):
                    continue
                actual_params = [p.name for p in sig.parameters.values() if p.name != "self"]
                assert actual_params == expected_params, (
                    f"{cls_name}.{method_name} signature mismatch in {pyi_path}: "
                    f"runtime={actual_params}, stub={expected_params}"
                )

        for fn_name, expected_params in fn_params.items():
            target = getattr(_gribx_rs, fn_name)
            try:
                sig = inspect.signature(target)
            except (ValueError, TypeError):
                continue
            actual_params = [p.name for p in sig.parameters.values()]
            assert actual_params == expected_params, (
                f"{fn_name} signature mismatch in {pyi_path}: "
                f"runtime={actual_params}, stub={expected_params}"
            )


def test_all_package_modules_preserve_future_annotations() -> None:
    import gribx

    pkg_dir = _REPO_SRC / "gribx" if (_REPO_SRC / "gribx").is_dir() else Path(gribx.__file__).resolve().parent
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files, f"No Python modules found in {pkg_dir}"

    missing = [
        p.name
        for p in py_files
        if "from __future__ import annotations" not in p.read_text(encoding="utf-8")
    ]
    assert not missing, f"Modules missing 'from __future__ import annotations': {missing}"


def test_startup_hygiene_zero_heavyweight_imports(tmp_path: Path) -> None:
    sample_path = tmp_path / "tiny_info.grib2"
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
    sample_path.write_bytes(raw)

    code = f"""
import sys
import gribx
import gribx.info
summary = gribx.info_grib({str(sample_path)!r})
assert summary["total_messages"] == 1
heavy = sorted({{"numpy", "xarray", "pandas"}} & set(sys.modules))
assert not heavy, f"heavyweight modules imported by gribx/gribx.info: {{heavy}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        env=_subproc_env(),
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pyproject_requires_py310_and_ruff_up() -> None:
    from importlib import metadata
    import gribx

    pkg_dir = Path(gribx.__file__).resolve().parent
    is_source_tree = (_REPO_SRC / "gribx").is_dir() and pkg_dir == (_REPO_SRC / "gribx").resolve()
    if not is_source_tree:
        meta = metadata.metadata("gribx")
        assert meta["Requires-Python"] == ">=3.10"
        assert "Programming Language :: Python :: 3.9" not in meta.get_all("Classifier", [])

    if not _PYPROJECT.is_file():
        return
    raw_text = _PYPROJECT.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(raw_text)
        proj = data["project"]
        assert proj["requires-python"] == ">=3.10"
        assert "Programming Language :: Python :: 3.9" not in proj["classifiers"]
        assert data["tool"]["ruff"]["target-version"] == "py310"
        assert "UP" in data["tool"]["ruff"]["lint"]["select"]
        assert data["tool"]["mypy"]["python_version"] == "3.10"
    else:
        assert 'requires-python = ">=3.10"' in raw_text
        assert "Programming Language :: Python :: 3.9" not in raw_text
        assert 'target-version = "py310"' in raw_text
        assert '"UP"' in raw_text
        assert 'python_version = "3.10"' in raw_text


def test_overload_public_apis_runtime_contracts(tmp_path: Path) -> None:
    import numpy as np
    import xarray as xr
    import gribx

    da = xr.DataArray(
        np.array([[273.15, 280.0], [290.0, 300.0]], dtype=np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": [10.0, 20.0], "longitude": [20.0, 30.0]},
        name="t",
    )
    out_path = tmp_path / "overload.grib2"
    ret_none = gribx.to_grib(da, out_path, no_warn=True, return_jump_info=False)
    assert ret_none is None

    ret_ji = gribx.to_grib(da, out_path, no_warn=True, packing="ccsds", return_jump_info=True)
    assert isinstance(ret_ji, list) and len(ret_ji) == 1
    assert isinstance(ret_ji[0], gribx.JumpInfo)

    pts = gribx.nearest_points(out_path, 15.0, 25.0, k=1, return_stats=False)
    assert isinstance(pts, list) and len(pts) == 1

    pts_with_stats = gribx.nearest_points(out_path, 15.0, 25.0, k=1, return_stats=True)
    assert isinstance(pts_with_stats, tuple) and len(pts_with_stats) == 2
    assert isinstance(pts_with_stats[0], list) and isinstance(pts_with_stats[1], dict)

    rep_bytes = gribx.check_grib(out_path.read_bytes())
    assert isinstance(rep_bytes, dict) and rep_bytes["valid"] is True

    rep_list = gribx.check_grib([out_path])
    assert isinstance(rep_list, list) and len(rep_list) == 1 and rep_list[0]["valid"] is True
