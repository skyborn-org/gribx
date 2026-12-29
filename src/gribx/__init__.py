"""gribx: Pure-Rust GRIB1/GRIB2 decoding core, compiled ecCodes registry, and xarray backend."""

from __future__ import annotations

import importlib
import sys
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pkgutil import extend_path
from typing import TYPE_CHECKING, Any

sys.dont_write_bytecode = True

# Allow `PYTHONPATH=src` dev runs to discover the compiled `_gribx_rs` extension in site-packages.
__path__ = extend_path(__path__, __name__)

try:
    from ._gribx_rs import (
        GribArrowArray,
        GribArrowStream,
        GribDlpackBuffer,
        GribIndex,
        JumpInfo,
        JumpStats,
        PrecisionLimitError,
        UnsupportedPackingError,
        __version__,
        arrow_live_stream_count,
        build_virtual_references_json,
        bundle_grib2_messages,
        coalesce_byte_ranges,
        compare_grib_files,
        decode_sliced_payload,
        dlpack_abi_version,
        dlpack_live_buffer_count,
        encode_grib1_message,
        encode_grib2_message,
        filter_grib_files,
        inspect_grib_headers,
        inspect_grib_prefix,
        jump_decode_file,
        lookup_grib2_param,
        parse_remote_index,
        plan_prefix_byte_ranges,
        probe_file_metadata,
        probe_prefix_needed_bytes,
        registry_info,
        repack_grib_file,
        resolve_metadata,
        scan_files_parallel,
        validate_grib_bytes,
        validate_grib_files,
        write_grib2_messages,
    )
except ImportError:  # pragma: no cover
    try:
        __version__ = _pkg_version("gribx")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

    class UnsupportedPackingError(NotImplementedError):  # type: ignore[no-redef]
        pass

    class PrecisionLimitError(ValueError):  # type: ignore[no-redef]
        pass

    class GribArrowArray:  # type: ignore[no-redef]
        @staticmethod
        def from_compact(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

    class GribArrowStream:  # type: ignore[no-redef]
        pass

    class GribDlpackBuffer:  # type: ignore[no-redef]
        pass

    class GribIndex:  # type: ignore[no-redef]
        @staticmethod
        def open(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

        @staticmethod
        def from_bytes(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

        @staticmethod
        def from_chunks(*args, **kwargs):
            raise RuntimeError("gribx._gribx_rs extension is not built")

        def grid_spec(self, index: int = 0, include_coords: bool = False) -> dict[str, Any]:
            raise RuntimeError("gribx._gribx_rs extension is not built")

        def vertical_coords(
            self,
            index: int | None = None,
            filter_by_keys: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            raise RuntimeError("gribx._gribx_rs extension is not built")

    class JumpInfo:  # type: ignore[no-redef]
        pass

    class JumpStats:  # type: ignore[no-redef]
        pass

    def _not_built(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("gribx._gribx_rs extension is not built")

    registry_info = _not_built
    probe_file_metadata = _not_built
    resolve_metadata = _not_built
    lookup_grib2_param = _not_built
    encode_grib2_message = _not_built
    encode_grib1_message = _not_built
    bundle_grib2_messages = _not_built
    write_grib2_messages = _not_built
    probe_prefix_needed_bytes = _not_built
    inspect_grib_prefix = _not_built
    plan_prefix_byte_ranges = _not_built
    decode_sliced_payload = _not_built
    dlpack_abi_version = _not_built
    dlpack_live_buffer_count = _not_built
    arrow_live_stream_count = _not_built
    jump_decode_file = _not_built
    parse_remote_index = _not_built
    coalesce_byte_ranges = _not_built
    build_virtual_references_json = _not_built
    scan_files_parallel = _not_built
    filter_grib_files = _not_built
    repack_grib_file = _not_built
    compare_grib_files = _not_built
    inspect_grib_headers = _not_built
    validate_grib_files = _not_built
    validate_grib_bytes = _not_built


from .filter import (  # noqa: E402
    check_grib,
    compare_grib,
    filter_grib,
    filter_grib_async,
    inspect_grib,
    repack_grib,
)


def _open_lightweight_grib_index(
    source: Any,
    *,
    prefer_local: bool = False,
    definitions_path: Any = None,
    read_pv: bool = False,
    skip_corrupted: bool = False,
) -> GribIndex:
    """Resolve a path, bytes/memoryview, chunk sequence, stream, or ``GribIndex`` without importing numpy."""
    if isinstance(source, GribIndex):
        return source
    from ._defs import defs_list_or_none

    defs_list = defs_list_or_none(definitions_path)
    if isinstance(source, (bytes, memoryview)):
        return GribIndex.from_bytes(
            source,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
    if isinstance(source, bytearray):
        return GribIndex.from_bytes(
            bytes(source),
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
    if isinstance(source, (list, tuple)):
        return GribIndex.from_chunks(
            source,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
    import io as _io
    import os as _os

    if isinstance(source, _io.BytesIO):
        if source.closed:
            raise ValueError("I/O operation on closed file.")
        raw = source.getvalue() if source.tell() == 0 else source.read()
        return GribIndex.from_bytes(
            raw,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
    read_fn = getattr(source, "read", None)
    if callable(read_fn):
        raw = read_fn()
        if isinstance(raw, (bytearray, memoryview)):
            raw = bytes(raw)
        return GribIndex.from_bytes(
            raw,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            read_pv=read_pv,
            skip_corrupted=skip_corrupted,
        )
    return GribIndex.open(
        _os.fspath(source),
        prefer_local=prefer_local,
        definitions_path=defs_list,
        read_pv=read_pv,
        skip_corrupted=skip_corrupted,
    )


def grid_spec(
    source: Any,
    index: int = 0,
    include_coords: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return pure-Python structured grid metadata without importing NumPy or xarray."""
    grid_spec_fn = None if isinstance(source, GribIndex) else getattr(source, "grid_spec", None)
    if callable(grid_spec_fn):
        try:
            return grid_spec_fn(index=index, include_coords=include_coords)
        except TypeError:
            if index == 0:
                try:
                    return grid_spec_fn(include_coords=include_coords)
                except TypeError:
                    pass
            if not include_coords:
                return grid_spec_fn(index=index)
            raise
    idx = _open_lightweight_grib_index(source, **kwargs)
    return idx.grid_spec(index, include_coords=include_coords)


def vertical_coords(
    source: Any,
    index: int | None = None,
    filter_by_keys: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return pure-Python vertical coordinate metadata without importing NumPy or xarray."""
    if not isinstance(source, GribIndex) and callable(getattr(source, "vertical_coords", None)):
        return source.vertical_coords(index=index, filter_by_keys=filter_by_keys)
    idx = _open_lightweight_grib_index(source, **kwargs)
    return idx.vertical_coords(index=index, filter_by_keys=filter_by_keys)

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "compact_to_masked_array": (".compact", "compact_to_masked_array"),
    "decode_arrow": (".compact", "decode_arrow"),
    "decode_arrow_stream": (".compact", "decode_arrow_stream"),
    "decode_compact": (".compact", "decode_compact"),
    "decode_dlpack": (".compact", "decode_dlpack"),
    "decode_masked": (".compact", "decode_masked"),
    "extract_points_arrow_stream": (".compact", "extract_points_arrow_stream"),
    "DatasetBuildError": (".hypercube", "DatasetBuildError"),
    "ExtractedRecord": (".polytope", "ExtractedRecord"),
    "ExtractionIterator": (".polytope", "ExtractionIterator"),
    "Field": (".fieldlist", "Field"),
    "FieldList": (".fieldlist", "FieldList"),
    "Grib1Codec": (".zarr_codec", "Grib1Codec"),
    "Grib2Codec": (".zarr_codec", "Grib2Codec"),
    "GribCatalog": (".catalog", "GribCatalog"),
    "GridHashMismatchError": (".polytope", "GridHashMismatchError"),
    "clear_index_cache": (".hypercube", "clear_index_cache"),
    "concat_fieldlists": (".fieldlist", "concat_fieldlists"),
    "extract_points": (".hypercube", "extract_points"),
    "extract_polygon": (".polytope", "extract_polygon"),
    "extract_trajectory": (".polytope", "extract_trajectory"),
    "info_grib": (".info", "info_grib"),
    "open_fieldlist": (".fieldlist", "open_fieldlist"),
    "open_fieldset": (".hypercube", "open_fieldset"),
    "open_file": (".hypercube", "open_file"),
    "open_mfdataset": (".mfdataset", "open_mfdataset"),
    "ByteRangeSource": (".remote", "ByteRangeSource"),
    "FsspecRangeSource": (".remote", "FsspecRangeSource"),
    "HttpRangeSource": (".remote", "HttpRangeSource"),
    "ObstoreRangeSource": (".remote", "ObstoreRangeSource"),
    "coalesce_ranges": (".remote", "coalesce_ranges"),
    "commit_to_icechunk": (".remote", "commit_to_icechunk"),
    "download_remote_grib": (".remote", "download_remote_grib"),
    "download_remote_grib_async": (".remote", "download_remote_grib_async"),
    "make_sigv4_fetcher": (".remote", "make_sigv4_fetcher"),
    "open_remote": (".remote", "open_remote"),
    "open_remote_async": (".remote", "open_remote_async"),
    "open_remote_async_with_stats": (".remote", "open_remote_async_with_stats"),
    "open_remote_with_stats": (".remote", "open_remote_with_stats"),
    "parse_index": (".remote", "parse_index"),
    "probe_remote_index": (".remote", "probe_remote_index"),
    "probe_remote_index_async": (".remote", "probe_remote_index_async"),
    "probe_remote_zip": (".remote", "probe_remote_zip"),
    "read_remote_zip_entry": (".remote", "read_remote_zip_entry"),
    "resolve_remote_url": (".remote", "resolve_remote_url"),
    "resolve_remote_zip_entry_offset": (".remote", "resolve_remote_zip_entry_offset"),
    "sign_aws_sigv4": (".remote", "sign_aws_sigv4"),
    "to_virtual_references": (".remote", "to_virtual_references"),
    "to_zarr_manifest_store": (".remote", "to_zarr_manifest_store"),
    "GribWriter": (".writer", "GribWriter"),
    "HostLease": (".planner", "HostLease"),
    "acquire_host_lease": (".planner", "acquire_host_lease"),
    "active_host_leased_bytes": (".planner", "active_host_leased_bytes"),
    "adjust_io_wavefront": (".planner", "adjust_io_wavefront"),
    "canonical_dataset_to_grib": (".writer", "canonical_dataset_to_grib"),
    "current_resource_budget": (".planner", "current_resource_budget"),
    "encode_grib2": (".writer", "encode_grib2"),
    "nearest_points": (".nearest", "nearest_points"),
    "plan_dataset_chunks": (".planner", "plan_dataset_chunks"),
    "plan_io_budget": (".planner", "plan_io_budget"),
    "plan_worker_pool": (".planner", "plan_worker_pool"),
    "probe_storage_medium": (".planner", "probe_storage_medium"),
    "probe_system_memory": (".planner", "probe_system_memory"),
    "resource_budget": (".planner", "resource_budget"),
    "to_grib": (".writer", "to_grib"),
    "GribxBackendEntrypoint": (".xarray_plugin", "GribxBackendEntrypoint"),
    "open_dataset": (".xarray_plugin", "open_dataset"),
    "open_datasets": (".xarray_plugin", "open_datasets"),
    "open_datatree": (".xarray_plugin", "open_datatree"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset(
    {
        "catalog",
        "compact",
        "fieldlist",
        "hypercube",
        "info",
        "mfdataset",
        "nearest",
        "planner",
        "polytope",
        "remote",
        "writer",
        "xarray_plugin",
        "zarr_codec",
    }
)

if TYPE_CHECKING:
    from . import (
        catalog as catalog,
        compact as compact,
        fieldlist as fieldlist,
        hypercube as hypercube,
        info as info,
        mfdataset as mfdataset,
        nearest as nearest,
        planner as planner,
        polytope as polytope,
        remote as remote,
        writer as writer,
        xarray_plugin as xarray_plugin,
        zarr_codec as zarr_codec,
    )
    from .catalog import GribCatalog as GribCatalog
    from .compact import (
        compact_to_masked_array as compact_to_masked_array,
        decode_arrow as decode_arrow,
        decode_arrow_stream as decode_arrow_stream,
        decode_compact as decode_compact,
        decode_dlpack as decode_dlpack,
        decode_masked as decode_masked,
        extract_points_arrow_stream as extract_points_arrow_stream,
    )
    from .fieldlist import (
        Field as Field,
        FieldList as FieldList,
        concat_fieldlists as concat_fieldlists,
        open_fieldlist as open_fieldlist,
    )
    from .hypercube import (
        DatasetBuildError as DatasetBuildError,
        clear_index_cache as clear_index_cache,
        extract_points as extract_points,
        open_fieldset as open_fieldset,
        open_file as open_file,
    )
    from .info import info_grib as info_grib
    from .mfdataset import open_mfdataset as open_mfdataset
    from .nearest import nearest_points as nearest_points
    from .planner import (
        HostLease as HostLease,
        acquire_host_lease as acquire_host_lease,
        active_host_leased_bytes as active_host_leased_bytes,
        adjust_io_wavefront as adjust_io_wavefront,
        current_resource_budget as current_resource_budget,
        plan_dataset_chunks as plan_dataset_chunks,
        plan_io_budget as plan_io_budget,
        plan_worker_pool as plan_worker_pool,
        probe_storage_medium as probe_storage_medium,
        probe_system_memory as probe_system_memory,
        resource_budget as resource_budget,
    )
    from .polytope import (
        ExtractedRecord as ExtractedRecord,
        ExtractionIterator as ExtractionIterator,
        GridHashMismatchError as GridHashMismatchError,
        extract_polygon as extract_polygon,
        extract_trajectory as extract_trajectory,
    )
    from .remote import (
        ByteRangeSource as ByteRangeSource,
        FsspecRangeSource as FsspecRangeSource,
        HttpRangeSource as HttpRangeSource,
        ObstoreRangeSource as ObstoreRangeSource,
        coalesce_ranges as coalesce_ranges,
        commit_to_icechunk as commit_to_icechunk,
        download_remote_grib as download_remote_grib,
        download_remote_grib_async as download_remote_grib_async,
        make_sigv4_fetcher as make_sigv4_fetcher,
        open_remote as open_remote,
        open_remote_async as open_remote_async,
        open_remote_async_with_stats as open_remote_async_with_stats,
        open_remote_with_stats as open_remote_with_stats,
        parse_index as parse_index,
        probe_remote_index as probe_remote_index,
        probe_remote_index_async as probe_remote_index_async,
        probe_remote_zip as probe_remote_zip,
        read_remote_zip_entry as read_remote_zip_entry,
        resolve_remote_url as resolve_remote_url,
        resolve_remote_zip_entry_offset as resolve_remote_zip_entry_offset,
        sign_aws_sigv4 as sign_aws_sigv4,
        to_virtual_references as to_virtual_references,
        to_zarr_manifest_store as to_zarr_manifest_store,
    )
    from .writer import (
        GribWriter as GribWriter,
        canonical_dataset_to_grib as canonical_dataset_to_grib,
        encode_grib2 as encode_grib2,
        to_grib as to_grib,
    )
    from .xarray_plugin import (
        GribxBackendEntrypoint as GribxBackendEntrypoint,
        open_dataset as open_dataset,
        open_datasets as open_datasets,
        open_datatree as open_datatree,
    )
    from .zarr_codec import (
        Grib1Codec as Grib1Codec,
        Grib2Codec as Grib2Codec,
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
    "ByteRangeSource",
    "DatasetBuildError",
    "ExtractedRecord",
    "ExtractionIterator",
    "Field",
    "FieldList",
    "FsspecRangeSource",
    "Grib1Codec",
    "Grib2Codec",
    "GribArrowArray",
    "GribArrowStream",
    "GribCatalog",
    "GribDlpackBuffer",
    "GridHashMismatchError",
    "GribIndex",
    "GribWriter",
    "GribxBackendEntrypoint",
    "HostLease",
    "HttpRangeSource",
    "JumpInfo",
    "JumpStats",
    "ObstoreRangeSource",
    "PrecisionLimitError",
    "UnsupportedPackingError",
    "__version__",
    "acquire_host_lease",
    "active_host_leased_bytes",
    "adjust_io_wavefront",
    "arrow_live_stream_count",
    "build_virtual_references_json",
    "bundle_grib2_messages",
    "canonical_dataset_to_grib",
    "check_grib",
    "clear_index_cache",
    "coalesce_byte_ranges",
    "coalesce_ranges",
    "commit_to_icechunk",
    "compact_to_masked_array",
    "compare_grib",
    "compare_grib_files",
    "concat_fieldlists",
    "current_resource_budget",
    "decode_arrow",
    "decode_arrow_stream",
    "decode_compact",
    "decode_dlpack",
    "decode_masked",
    "decode_sliced_payload",
    "dlpack_abi_version",
    "dlpack_live_buffer_count",
    "download_remote_grib",
    "download_remote_grib_async",
    "encode_grib1_message",
    "encode_grib2",
    "encode_grib2_message",
    "extract_points",
    "extract_points_arrow_stream",
    "extract_polygon",
    "extract_trajectory",
    "filter_grib",
    "filter_grib_async",
    "filter_grib_files",
    "grid_spec",
    "info_grib",
    "inspect_grib",
    "inspect_grib_headers",
    "inspect_grib_prefix",
    "jump_decode_file",
    "lookup_grib2_param",
    "make_sigv4_fetcher",
    "nearest_points",
    "open_dataset",
    "open_datasets",
    "open_datatree",
    "open_fieldlist",
    "open_fieldset",
    "open_file",
    "open_mfdataset",
    "open_remote",
    "open_remote_async",
    "open_remote_async_with_stats",
    "open_remote_with_stats",
    "parse_index",
    "parse_remote_index",
    "plan_dataset_chunks",
    "plan_io_budget",
    "plan_worker_pool",
    "plan_prefix_byte_ranges",
    "probe_file_metadata",
    "probe_prefix_needed_bytes",
    "probe_remote_index",
    "probe_remote_index_async",
    "probe_remote_zip",
    "probe_storage_medium",
    "probe_system_memory",
    "read_remote_zip_entry",
    "registry_info",
    "repack_grib",
    "repack_grib_file",
    "resolve_metadata",
    "resolve_remote_url",
    "resolve_remote_zip_entry_offset",
    "resource_budget",
    "scan_files_parallel",
    "sign_aws_sigv4",
    "to_grib",
    "to_virtual_references",
    "to_zarr_manifest_store",
    "validate_grib_bytes",
    "validate_grib_files",
    "vertical_coords",
    "write_grib2_messages",
]
