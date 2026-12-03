"""gribx: Pure-Rust GRIB1/GRIB2 decoding core, compiled ecCodes registry, and xarray backend."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pkgutil import extend_path

sys.dont_write_bytecode = True

# Allow `PYTHONPATH=src` dev runs to discover the compiled `_gribx_rs` extension in site-packages.
__path__ = extend_path(__path__, __name__)

try:
    from ._gribx_rs import (
        GribIndex,
        PrecisionLimitError,
        UnsupportedPackingError,
        __version__,
        bundle_grib2_messages,
        encode_grib1_message,
        encode_grib2_message,
        lookup_grib2_param,
        probe_file_metadata,
        registry_info,
        resolve_metadata,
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

    def registry_info():  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def probe_file_metadata(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def resolve_metadata(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def lookup_grib2_param(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def encode_grib2_message(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def encode_grib1_message(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def bundle_grib2_messages(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")

    def write_grib2_messages(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("gribx._gribx_rs extension is not built")


from .hypercube import DatasetBuildError, clear_index_cache, open_fieldset, open_file  # noqa: E402
from .writer import canonical_dataset_to_grib, encode_grib2, to_grib  # noqa: E402
from .xarray_plugin import GribxBackendEntrypoint, open_dataset, open_datasets  # noqa: E402

__all__ = [
    "DatasetBuildError",
    "GribIndex",
    "GribxBackendEntrypoint",
    "PrecisionLimitError",
    "UnsupportedPackingError",
    "__version__",
    "bundle_grib2_messages",
    "canonical_dataset_to_grib",
    "clear_index_cache",
    "encode_grib1_message",
    "encode_grib2",
    "encode_grib2_message",
    "lookup_grib2_param",
    "open_dataset",
    "open_datasets",
    "open_fieldset",
    "open_file",
    "probe_file_metadata",
    "registry_info",
    "resolve_metadata",
    "to_grib",
    "write_grib2_messages",
]
