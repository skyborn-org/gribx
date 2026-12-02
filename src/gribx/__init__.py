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
        probe_file_metadata,
        registry_info,
        resolve_metadata,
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


from .hypercube import DatasetBuildError, clear_index_cache  # noqa: E402
from .xarray_plugin import GribxBackendEntrypoint, open_dataset, open_datasets  # noqa: E402

__all__ = [
    "DatasetBuildError",
    "GribIndex",
    "GribxBackendEntrypoint",
    "PrecisionLimitError",
    "UnsupportedPackingError",
    "__version__",
    "clear_index_cache",
    "open_dataset",
    "open_datasets",
    "probe_file_metadata",
    "registry_info",
    "resolve_metadata",
]
