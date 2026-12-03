"""gribx: Pure-Rust GRIB1/GRIB2 decoding core, compiled ecCodes registry, and xarray backend."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pkgutil import extend_path
from typing import Any

sys.dont_write_bytecode = True

# Allow `PYTHONPATH=src` dev runs to discover the compiled `_gribx_rs` extension in site-packages.
__path__ = extend_path(__path__, __name__)

try:
    from ._gribx_rs import (
        GribIndex,
        PrecisionLimitError,
        UnsupportedPackingError,
        __version__,
        build_virtual_references_json,
        bundle_grib2_messages,
        coalesce_byte_ranges,
        compare_grib_files,
        decode_sliced_payload,
        encode_grib1_message,
        encode_grib2_message,
        filter_grib_files,
        inspect_grib_headers,
        inspect_grib_prefix,
        lookup_grib2_param,
        parse_remote_index,
        plan_prefix_byte_ranges,
        probe_file_metadata,
        registry_info,
        repack_grib_file,
        resolve_metadata,
        scan_files_parallel,
        write_grib2_messages,
    )
except ImportError:  # pragma: no cover
    try:
        __version__ = _pkg_version("gribx")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

    class UnsupportedPackingError(NotImplementedError):
        pass

    class PrecisionLimitError(ValueError):
        pass

    class GribIndex:  # type: ignore[no-redef]
        @staticmethod
        def open(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

        @staticmethod
        def from_bytes(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

    def _not_built(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    registry_info = _not_built
    probe_file_metadata = _not_built
    resolve_metadata = _not_built
    lookup_grib2_param = _not_built
    encode_grib2_message = _not_built
    encode_grib1_message = _not_built
    bundle_grib2_messages = _not_built
    write_grib2_messages = _not_built
    inspect_grib_prefix = _not_built
    plan_prefix_byte_ranges = _not_built
    decode_sliced_payload = _not_built
    parse_remote_index = _not_built
    coalesce_byte_ranges = _not_built
    build_virtual_references_json = _not_built
    scan_files_parallel = _not_built
    filter_grib_files = _not_built
    repack_grib_file = _not_built
    compare_grib_files = _not_built
    inspect_grib_headers = _not_built


from .filter import (  # noqa: E402
    compare_grib,
    filter_grib,
    filter_grib_async,
    inspect_grib,
    repack_grib,
)

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "DatasetBuildError": (".hypercube", "DatasetBuildError"),
    "clear_index_cache": (".hypercube", "clear_index_cache"),
    "extract_points": (".hypercube", "extract_points"),
    "open_fieldset": (".hypercube", "open_fieldset"),
    "open_file": (".hypercube", "open_file"),
    "open_mfdataset": (".mfdataset", "open_mfdataset"),
    "coalesce_ranges": (".remote", "coalesce_ranges"),
    "open_remote": (".remote", "open_remote"),
    "open_remote_async": (".remote", "open_remote_async"),
    "parse_index": (".remote", "parse_index"),
    "resolve_remote_url": (".remote", "resolve_remote_url"),
    "to_virtual_references": (".remote", "to_virtual_references"),
    "canonical_dataset_to_grib": (".writer", "canonical_dataset_to_grib"),
    "encode_grib2": (".writer", "encode_grib2"),
    "to_grib": (".writer", "to_grib"),
    "GribxBackendEntrypoint": (".xarray_plugin", "GribxBackendEntrypoint"),
    "open_dataset": (".xarray_plugin", "open_dataset"),
    "open_datasets": (".xarray_plugin", "open_datasets"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {"hypercube", "mfdataset", "remote", "writer", "xarray_plugin"}
)


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        mod = importlib.import_module(mod_rel, __name__)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "DatasetBuildError",
    "GribIndex",
    "GribxBackendEntrypoint",
    "PrecisionLimitError",
    "UnsupportedPackingError",
    "__version__",
    "build_virtual_references_json",
    "bundle_grib2_messages",
    "canonical_dataset_to_grib",
    "clear_index_cache",
    "coalesce_byte_ranges",
    "coalesce_ranges",
    "compare_grib",
    "compare_grib_files",
    "decode_sliced_payload",
    "encode_grib1_message",
    "encode_grib2",
    "encode_grib2_message",
    "extract_points",
    "filter_grib",
    "filter_grib_async",
    "filter_grib_files",
    "inspect_grib",
    "inspect_grib_headers",
    "inspect_grib_prefix",
    "lookup_grib2_param",
    "open_dataset",
    "open_datasets",
    "open_fieldset",
    "open_file",
    "open_mfdataset",
    "open_remote",
    "open_remote_async",
    "parse_index",
    "parse_remote_index",
    "plan_prefix_byte_ranges",
    "probe_file_metadata",
    "registry_info",
    "repack_grib",
    "repack_grib_file",
    "resolve_metadata",
    "resolve_remote_url",
    "scan_files_parallel",
    "to_grib",
    "to_virtual_references",
    "write_grib2_messages",
]
