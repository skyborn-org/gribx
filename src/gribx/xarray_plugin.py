"""Lock-free xarray BackendEntrypoint and high-level open_dataset/open_datasets APIs for gribx."""

from __future__ import annotations

import gzip
import importlib
import io
import logging
import os
import tarfile
import threading
import urllib.parse
import zipfile
import zlib
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr
from xarray.backends.common import AbstractDataStore, BackendArray, BackendEntrypoint

from . import _gribx_rs, hypercube

_GRIB_EXTENSIONS = {".grib", ".grib1", ".grib2", ".grb", ".grb1", ".grb2"}
_COMPRESSED_EXTENSIONS = frozenset({".gz", ".zst"})
_GRIB_HEADER_PROBE_BYTES = 4096
_TAR_BLOCK_SIZE = 512
_INITIAL_DECOMPRESSED_PROBE_BYTES = _TAR_BLOCK_SIZE + _GRIB_HEADER_PROBE_BYTES
_COMPRESSED_TAR_PROBE_BYTES = 1024 * 1024
_ZSTD_STREAM_INPUT_PROBE_BYTES = 256 * 1024
_ZSTD_TAR_STREAM_INPUT_PROBE_BYTES = 2 * 1024 * 1024
_MAX_ZSTD_SKIPPABLE_FRAMES = 16
_MAX_ARCHIVE_MEMBER_PROBES = 16
_MAX_ZIP_ENTRY_SCAN = 4096
_ZIP_LFH_SIG = b"PK\x03\x04"
_ZIP_EOCD_SIG = b"PK\x05\x06"
_GZIP_MAGIC = b"\x1f\x8b"
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_ZSTD_SKIPPABLE_MASK = 0xFFFF_FFF0
_ZSTD_SKIPPABLE_BASE = 0x184D_2A50


def _has_grib_extension(path: str) -> bool:
    """Return ``True`` if ``path`` ends with a GRIB extension or a compressed GRIB suffix."""
    base, ext = os.path.splitext(path.lower())
    if ext in _GRIB_EXTENSIONS:
        return True
    if ext in _COMPRESSED_EXTENSIONS:
        _, inner_ext = os.path.splitext(base)
        return inner_ext in _GRIB_EXTENSIONS
    return False


def _is_grib_header_at(buf: bytes | bytearray | memoryview, idx: int) -> bool:
    """Validate GRIB1 (>=12 B, length >=12) or GRIB2 (>=16 B, reserved 0x0000, length >=16) Section 0."""
    rem = len(buf) - idx
    if rem < 12 or buf[idx : idx + 4] != b"GRIB":
        return False
    edition = buf[idx + 7]
    if edition == 2:
        if rem < 16 or buf[idx + 4] != 0 or buf[idx + 5] != 0:
            return False
        return int.from_bytes(buf[idx + 8 : idx + 16], "big") >= 16
    if edition == 1:
        raw_len = (buf[idx + 4] << 16) | (buf[idx + 5] << 8) | buf[idx + 6]
        return raw_len >= 12
    return False


def _prefix_has_grib_header(prefix: bytes | bytearray | memoryview) -> bool:
    """Scan up to ``_GRIB_HEADER_PROBE_BYTES`` for a valid GRIB1 or GRIB2 Section 0 header."""
    buf = bytes(prefix[:_GRIB_HEADER_PROBE_BYTES])
    limit = len(buf) - 12
    start = 0
    while start <= limit:
        idx = buf.find(b"GRIB", start)
        if idx < 0 or idx > limit:
            return False
        if _is_grib_header_at(buf, idx):
            return True
        start = idx + 4
    return False


def _is_zstd_magic(head: bytes) -> bool:
    if len(head) < 4:
        return False
    if head[:4] == _ZSTD_MAGIC:
        return True
    le = int.from_bytes(head[:4], "little")
    return (le & _ZSTD_SKIPPABLE_MASK) == _ZSTD_SKIPPABLE_BASE


def _is_tar_header_block(block: bytes) -> bool:
    if len(block) < _TAR_BLOCK_SIZE or block[257:262] != b"ustar":
        return False
    raw_chksum = block[148:156].strip(b"\x00 ")
    if not raw_chksum:
        return False
    try:
        stored = int(raw_chksum, 8)
    except ValueError:
        return False
    computed = sum(block[:148]) + 8 * 0x20 + sum(block[156:_TAR_BLOCK_SIZE])
    return computed == stored


def _detect_container_kind(head: bytes) -> str | None:
    """Mirror ``detect_container_kind_from_prefix`` in ``rust/gribx-core/src/archive.rs``."""
    if _is_grib_header_at(head, 0):
        return None
    if head[:4] in (_ZIP_LFH_SIG, _ZIP_EOCD_SIG):
        return "zip"
    if head[:2] == _GZIP_MAGIC:
        return "gzip"
    if _is_zstd_magic(head):
        return "zstd"
    if len(head) >= _TAR_BLOCK_SIZE and _is_tar_header_block(head[:_TAR_BLOCK_SIZE]):
        return "tar"
    return None


def _zip_stream_has_grib(stream: Any) -> bool:
    try:
        with zipfile.ZipFile(stream, "r") as zf:
            regular_members: list[zipfile.ZipInfo] = []
            for info in zf.infolist()[:_MAX_ZIP_ENTRY_SCAN]:
                if info.is_dir():
                    continue
                if _has_grib_extension(info.filename):
                    return True
                if info.file_size > 0 and len(regular_members) < _MAX_ARCHIVE_MEMBER_PROBES:
                    regular_members.append(info)
            for info in regular_members:
                try:
                    with zf.open(info, "r") as member:
                        head = member.read(_GRIB_HEADER_PROBE_BYTES)
                except (
                    zipfile.BadZipFile,
                    NotImplementedError,
                    RuntimeError,
                    EOFError,
                    OSError,
                    zlib.error,
                ):
                    continue
                if _prefix_has_grib_header(head):
                    return True
    except (zipfile.BadZipFile, RuntimeError, EOFError, OSError, zlib.error):
        return False
    return False


def _tar_stream_has_grib(stream: Any) -> bool:
    try:
        with tarfile.open(fileobj=stream, mode="r:") as tf:
            probed = 0
            while probed < _MAX_ARCHIVE_MEMBER_PROBES:
                try:
                    member = tf.next()
                except (tarfile.TarError, EOFError, OSError):
                    return False
                if member is None:
                    return False
                if not member.isfile():
                    continue
                if _has_grib_extension(member.name):
                    return True
                probed += 1
                try:
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    with extracted:
                        head = extracted.read(_GRIB_HEADER_PROBE_BYTES)
                except (tarfile.TarError, EOFError, OSError):
                    return False
                if _prefix_has_grib_header(head):
                    return True
    except (tarfile.TarError, EOFError, OSError):
        return False
    return False


class _BoundedPrefixStream:
    """Streaming file-like wrapper prepending a probed prefix and enforcing a byte budget."""

    def __init__(self, prefix: bytes, stream: Any, remaining_budget: int) -> None:
        self._prefix = prefix
        self._pos = 0
        self._stream = stream
        self.remaining = max(0, remaining_budget)

    def read(self, size: int = -1) -> bytes:
        out = bytearray()
        if self._pos < len(self._prefix):
            if size < 0:
                take = len(self._prefix) - self._pos
            else:
                take = min(size, len(self._prefix) - self._pos)
            out.extend(self._prefix[self._pos : self._pos + take])
            self._pos += take
            if size >= 0 and len(out) >= size:
                return bytes(out)
        if self.remaining <= 0:
            return bytes(out)
        need = self.remaining if size < 0 else min(size - len(out), self.remaining)
        if need <= 0:
            return bytes(out)
        chunk = self._stream.read(need)
        if chunk:
            self.remaining -= len(chunk)
            out.extend(chunk)
        return bytes(out)


def _tar_streaming_has_grib(prefix: bytes, stream: Any, max_bytes: int) -> bool:
    """Inspect a compressed TAR stream sequentially within a strict decompressed byte budget."""
    bounded: Any = _BoundedPrefixStream(prefix, stream, max_bytes - len(prefix))
    try:
        with tarfile.open(fileobj=bounded, mode="r|", bufsize=_GRIB_HEADER_PROBE_BYTES) as tf:
            probed = 0
            while probed < _MAX_ARCHIVE_MEMBER_PROBES:
                try:
                    member = tf.next()
                except (tarfile.TarError, EOFError, OSError, zlib.error):
                    return False
                if member is None:
                    return False
                if not member.isfile():
                    if member.size > bounded.remaining:
                        return False
                    continue
                if _has_grib_extension(member.name):
                    return True
                probed += 1
                read_len = 0
                try:
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        with extracted:
                            head = extracted.read(_GRIB_HEADER_PROBE_BYTES)
                        read_len = len(head)
                        if _prefix_has_grib_header(head):
                            return True
                except (tarfile.TarError, EOFError, OSError, zlib.error):
                    return False
                # Bail out before advancing past a single member larger than the remaining budget.
                unconsumed = max(0, member.size - read_len)
                if unconsumed > bounded.remaining:
                    return False
    except (tarfile.TarError, EOFError, OSError, zlib.error):
        return False
    return False


def _tar_first_member_decision(prefix: bytes, max_bytes: int) -> bool | None:
    """Inspect the first TAR member from a small decompressed prefix.

    Returns ``True`` if member 0 is GRIB, ``False`` if member 0 alone exceeds ``max_bytes``
    or ends the archive, or ``None`` if scanning subsequent members within ``max_bytes`` is needed.
    """
    try:
        with io.BytesIO(prefix) as tar_buf:
            with tarfile.open(fileobj=tar_buf, mode="r:") as tf:
                member = tf.next()
                if member is None:
                    return False
                if member.isfile():
                    if _has_grib_extension(member.name):
                        return True
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        with extracted:
                            head = extracted.read(_GRIB_HEADER_PROBE_BYTES)
                        if _prefix_has_grib_header(head):
                            return True
                if member.size > max_bytes:
                    return False
    except (tarfile.TarError, EOFError, OSError):
        return None
    return None


def _gzip_stream_has_grib(stream: Any) -> bool:
    try:
        with gzip.GzipFile(fileobj=stream, mode="rb") as gz:
            first = gz.read(_INITIAL_DECOMPRESSED_PROBE_BYTES)
            if len(first) >= _TAR_BLOCK_SIZE and _is_tar_header_block(first[:_TAR_BLOCK_SIZE]):
                return _tar_streaming_has_grib(first, gz, _COMPRESSED_TAR_PROBE_BYTES)
            return _prefix_has_grib_header(first)
    except (OSError, EOFError, zlib.error):
        return False


def _open_python_zstd_stream(stream: Any) -> Any | None:
    """Return a streaming ZSTD reader from stdlib ``compression.zstd`` (3.14+) or optional ``zstandard``."""
    try:
        py_zstd = importlib.import_module("compression.zstd")
    except ImportError:
        py_zstd = None
    if py_zstd is not None:
        return py_zstd.open(stream, "rb")
    try:
        zstandard = importlib.import_module("zstandard")
    except ImportError:
        return None
    return zstandard.ZstdDecompressor().stream_reader(stream, closefd=False)


def _skip_zstd_skippable_frames(stream: Any) -> None:
    """Advance past leading RFC 8878 skippable frames on a seekable stream."""
    for _ in range(_MAX_ZSTD_SKIPPABLE_FRAMES):
        hdr = stream.read(8)
        if len(hdr) < 8:
            stream.seek(-len(hdr), os.SEEK_CUR)
            return
        magic = int.from_bytes(hdr[:4], "little")
        if (magic & _ZSTD_SKIPPABLE_MASK) != _ZSTD_SKIPPABLE_BASE:
            stream.seek(-8, os.SEEK_CUR)
            return
        frame_size = int.from_bytes(hdr[4:8], "little")
        stream.seek(frame_size, os.SEEK_CUR)


def _zstd_prefix_via_rust(
    source: str | bytes | bytearray | memoryview,
    max_bytes: int,
    *,
    allow_truncated: bool = False,
) -> bytes | None:
    rs_fn = getattr(_gribx_rs, "decompress_zstd_prefix", None)
    if rs_fn is None:
        return None
    try:
        return bytes(rs_fn(source, max_bytes, allow_truncated))
    except Exception:
        return None


def _zstd_source_has_grib(source: str | bytes | bytearray | memoryview) -> bool:
    """Probe a ZSTD file path or zero-copy buffer via bounded Rust decompression."""
    rs_fn = getattr(_gribx_rs, "decompress_zstd_prefix", None)
    if rs_fn is not None:
        first = _zstd_prefix_via_rust(source, _INITIAL_DECOMPRESSED_PROBE_BYTES)
        if first is None:
            return False
        if len(first) >= _TAR_BLOCK_SIZE and _is_tar_header_block(first[:_TAR_BLOCK_SIZE]):
            decision = _tar_first_member_decision(first, _COMPRESSED_TAR_PROBE_BYTES)
            if decision is not None:
                return decision
            expanded = _zstd_prefix_via_rust(source, _COMPRESSED_TAR_PROBE_BYTES)
            if expanded is None:
                return False
            with io.BytesIO(expanded) as tar_buf:
                return _tar_stream_has_grib(tar_buf)
        return _prefix_has_grib_header(first)

    if isinstance(source, str):
        try:
            with open(source, "rb") as f:
                return _zstd_stream_has_grib(f)
        except OSError:
            return False
    with io.BytesIO(source) as bio:
        return _zstd_stream_has_grib(bio)


def _zstd_stream_has_grib(stream: Any) -> bool:
    if isinstance(stream, io.BytesIO):
        pos = stream.tell()
        with stream.getbuffer() as view:
            return _zstd_source_has_grib(view[pos:])

    rs_fn = getattr(_gribx_rs, "decompress_zstd_prefix", None)
    if rs_fn is not None:
        try:
            _skip_zstd_skippable_frames(stream)
            data_pos = stream.tell()
            chunk = stream.read(_ZSTD_STREAM_INPUT_PROBE_BYTES)
        except Exception:
            return False
        if not isinstance(chunk, (bytes, bytearray)) or not chunk:
            return False
        first = _zstd_prefix_via_rust(
            bytes(chunk),
            _INITIAL_DECOMPRESSED_PROBE_BYTES,
            allow_truncated=(len(chunk) == _ZSTD_STREAM_INPUT_PROBE_BYTES),
        )
        if first is None:
            return False
        if len(first) >= _TAR_BLOCK_SIZE and _is_tar_header_block(first[:_TAR_BLOCK_SIZE]):
            decision = _tar_first_member_decision(first, _COMPRESSED_TAR_PROBE_BYTES)
            if decision is not None:
                return decision
            try:
                stream.seek(data_pos)
                tar_chunk = stream.read(_ZSTD_TAR_STREAM_INPUT_PROBE_BYTES)
            except Exception:
                return False
            if not isinstance(tar_chunk, (bytes, bytearray)) or not tar_chunk:
                return False
            expanded = _zstd_prefix_via_rust(
                bytes(tar_chunk),
                _COMPRESSED_TAR_PROBE_BYTES,
                allow_truncated=(len(tar_chunk) == _ZSTD_TAR_STREAM_INPUT_PROBE_BYTES),
            )
            if expanded is None:
                return False
            with io.BytesIO(expanded) as tar_buf:
                return _tar_stream_has_grib(tar_buf)
        return _prefix_has_grib_header(first)

    reader = _open_python_zstd_stream(stream)
    if reader is None:
        return False
    try:
        with reader:
            first = reader.read(_INITIAL_DECOMPRESSED_PROBE_BYTES)
            if not isinstance(first, (bytes, bytearray)):
                return False
            first_bytes = bytes(first)
            if len(first_bytes) >= _TAR_BLOCK_SIZE and _is_tar_header_block(first_bytes[:_TAR_BLOCK_SIZE]):
                return _tar_streaming_has_grib(first_bytes, reader, _COMPRESSED_TAR_PROBE_BYTES)
            return _prefix_has_grib_header(first_bytes)
    except Exception:
        return False


def _probe_container_stream(stream: Any, kind: str) -> bool:
    if kind == "zip":
        return _zip_stream_has_grib(stream)
    if kind == "tar":
        return _tar_stream_has_grib(stream)
    if kind == "gzip":
        return _gzip_stream_has_grib(stream)
    if kind == "zstd":
        return _zstd_stream_has_grib(stream)
    return False


def _probe_head_or_container(head: bytes, probe_container: Callable[[str], bool]) -> bool:
    if _is_grib_header_at(head, 0):
        return True
    kind = _detect_container_kind(head)
    if kind is not None:
        return probe_container(kind)
    return _prefix_has_grib_header(head)


def _probe_buffer(data: bytes | bytearray | memoryview) -> bool:
    try:
        head = bytes(data[:_GRIB_HEADER_PROBE_BYTES])
    except Exception:
        return False

    def _probe(kind: str) -> bool:
        if kind == "zstd":
            return _zstd_source_has_grib(data)
        try:
            with io.BytesIO(data) as bio:
                return _probe_container_stream(bio, kind)
        except Exception:
            return False

    return _probe_head_or_container(head, _probe)


def _probe_seekable_stream(stream: Any, *, path_hint: str | None = None) -> bool:
    pos: int | None = None
    try:
        pos = stream.tell()
        head = stream.read(_GRIB_HEADER_PROBE_BYTES)
        if not isinstance(head, (bytes, bytearray)):
            return False
        head_bytes = bytes(head)

        def _probe(kind: str) -> bool:
            if kind == "zstd" and path_hint is not None and pos == 0:
                return _zstd_source_has_grib(path_hint)
            stream.seek(pos)
            return _probe_container_stream(stream, kind)

        return _probe_head_or_container(head_bytes, _probe)
    except Exception:
        return False
    finally:
        if pos is not None:
            try:
                stream.seek(pos)
            except Exception:
                pass


def compute_preferred_chunks(
    dims: Sequence[Hashable],
    shape: tuple[int, ...],
    geo_ndim: int,
) -> dict[Hashable, int]:
    """Return GRIB-message-aligned preferred chunks (1 per leading slice, full horizontal field)."""
    if len(dims) != len(shape):
        raise ValueError(f"dims {dims!r} and shape {shape!r} must have the same length")
    n_lead = max(0, len(dims) - max(0, int(geo_ndim)))
    preferred: dict[Hashable, int] = {}
    for i, (dim, size) in enumerate(zip(dims, shape)):
        preferred[dim] = 1 if i < n_lead else int(size)
    return preferred


def _prune_preferred_chunks(ds: xr.Dataset) -> None:
    """Drop squeezed dimensions from ``encoding['preferred_chunks']`` so keys match ``var.dims``."""
    for var in ds._variables.values():
        pref = var.encoding.get("preferred_chunks")
        if isinstance(pref, Mapping):
            var.encoding["preferred_chunks"] = {d: pref[d] for d in var.dims if d in pref}


def apply_preferred_chunks(ds: xr.Dataset, chunks: Any) -> xr.Dataset:
    """Chunk ``ds`` while honoring GRIB-message-aligned ``encoding['preferred_chunks']``."""
    if chunks is None:
        return ds
    if not isinstance(chunks, (int, Mapping)) and chunks not in ("auto", "plan"):
        raise ValueError(f"chunks must be an int, dict, 'auto', 'plan', or None. Instead found {chunks!r}.")

    import dask.array as da

    per_var_chunks: dict[Hashable, dict[Hashable, tuple[int, ...]]] = {}
    merged_dim_chunks: dict[Hashable, Any] = {}
    consistent = True

    for name, var in ds._variables.items():
        pref = var.encoding.get("preferred_chunks")
        if not isinstance(pref, Mapping) or not pref:
            continue
        dims = var.dims
        shape = var.shape
        if len(dims) != len(shape):
            continue
        preferred_chunk_shape = tuple(
            max(1, int(pref.get(d, s))) if s > 0 else 0 for d, s in zip(dims, shape)
        )

        if chunks == {}:
            req_shape: tuple[Any, ...] = preferred_chunk_shape
        elif chunks == "auto":
            req_list: list[Any] = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if s > 1 and p == s:
                    req_list.append(s)
                else:
                    req_list.append("auto")
            req_shape = tuple(req_list)
        elif chunks == "plan":
            from .planner import plan_dataset_chunks

            geo_ndim = 0
            for d, s in zip(reversed(dims), reversed(shape)):
                if int(pref.get(d, s)) == int(s):
                    geo_ndim += 1
                else:
                    break
            itemsize = int(var.dtype.itemsize) if getattr(var, "dtype", None) is not None else 4
            planned = plan_dataset_chunks(dims, shape, geo_ndim, itemsize=itemsize)
            req_shape = tuple(planned[d] for d in dims)
        elif isinstance(chunks, Mapping):
            req_list = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if d in chunks:
                    val = chunks[d]
                    req_list.append(p if val is None else val)
                else:
                    req_list.append(p)
            req_shape = tuple(req_list)
        else:
            c_int = int(chunks)
            req_list = []
            for d, s, p in zip(dims, shape, preferred_chunk_shape):
                if c_int == -1:
                    req_list.append(s)
                elif s > 1 and p == s:
                    req_list.append(s)
                else:
                    req_list.append(c_int)
            req_shape = tuple(req_list)

        resolved_tuple = da.core.normalize_chunks(
            req_shape,
            shape=shape,
            dtype=var.dtype,
            previous_chunks=preferred_chunk_shape,
        )
        var_chunk_map = dict(zip(dims, resolved_tuple))
        per_var_chunks[name] = var_chunk_map
        for d, c_tup in var_chunk_map.items():
            prev = merged_dim_chunks.get(d)
            if prev is None:
                merged_dim_chunks[d] = c_tup
            elif prev != c_tup:
                consistent = False

    close_fn = ds._close
    if not per_var_chunks:
        out = ds.chunk("auto" if chunks == "plan" else chunks)
        if close_fn is not None:
            out.set_close(close_fn)
        return out

    if consistent:
        if isinstance(chunks, Mapping):
            for d, val in chunks.items():
                if d in ds.dims and d not in merged_dim_chunks:
                    merged_dim_chunks[d] = val
        out = ds.chunk(merged_dim_chunks)
        if close_fn is not None:
            out.set_close(close_fn)
        return out

    new_vars = dict(ds._variables)
    for name, var_chunk_map in per_var_chunks.items():
        new_vars[name] = new_vars[name].chunk(var_chunk_map)
    out = ds._replace(new_vars)
    if close_fn is not None:
        out.set_close(close_fn)
    return out


class GribxBackendArray(BackendArray):
    """Lock-free xarray BackendArray delegating basic slices to ``GribxOnDiskArray``."""

    def __init__(
        self,
        datastore: GribxDataStore,
        array: hypercube.GribxOnDiskArray,
    ) -> None:
        self.datastore = datastore
        self.shape = array.shape
        self.dtype = array.dtype
        self.array = array

    def __getstate__(self) -> tuple[hypercube.GribxOnDiskArray, tuple[int, ...], np.dtype[Any]]:
        return (self.array, self.shape, self.dtype)

    def __setstate__(
        self,
        state: tuple[hypercube.GribxOnDiskArray, tuple[int, ...], np.dtype[Any]],
    ) -> None:
        array, shape, dtype = state
        self.datastore = None  # type: ignore[assignment]
        self.array = array
        self.shape = shape
        self.dtype = dtype

    def __getitem__(
        self,
        key: xr.core.indexing.ExplicitIndexer,
    ) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._getitem,
        )

    def _getitem(self, key: tuple[Any, ...]) -> np.ndarray:
        return self.array[key]


class GribxDataStore(AbstractDataStore):
    """Read-only lock-free ``xr.AbstractDataStore`` backed by ``gribx.hypercube``."""

    def __init__(
        self,
        filename_or_obj: Any,
        *,
        field_index: hypercube.GribFieldIndex | None = None,
        lock: Any = None,
        indexpath: str = "",
        filter_by_keys: dict[str, Any] | None = None,
        read_keys: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
        squeeze: bool = True,
        time_dims: Iterable[str] = ("time", "step"),
        errors: str = "warn",
        grib_errors: str | None = None,
        log: logging.Logger | None = None,
        extra_coords: dict[str, str] | None = None,
        coords_as_attributes: dict[str, str] | None = None,
        cache_geo_coords: bool = True,
        cache_index: bool = True,
        values_dtype: Any = hypercube.DEFAULT_VALUES_DTYPE,
        fallback: str = "none",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        grib_index: Any = None,
        cf_grid_mapping: bool = False,
        disambiguate_unknown: bool = False,
        missing_value_attr: str = "cfgrib",
        clat: Any = None,
        clon: Any = None,
        coords: Any = None,
        storage_options: Mapping[str, Any] | None = None,
        index_url: str | None = None,
        header_probe: bool | None = None,
    ) -> None:
        _ = (lock, indexpath)  # Accepted for cfgrib API parity; gribx is lock-free and indexless.
        resolved_grib_errors = hypercube._resolve_grib_errors(grib_errors, errors)
        self.cf_grid_mapping = bool(cf_grid_mapping)
        self._crs_coord_names: tuple[str, ...] = ()
        self._remote_index: Any = None
        source_kind = hypercube.classify_grib_source(filename_or_obj) if field_index is None else None
        if field_index is not None:
            _ = (cache_index, storage_options, index_url, header_probe)
            self.ds: hypercube.Dataset | None = hypercube.open_from_index(
                field_index,
                read_keys=list(read_keys),
                time_dims=tuple(time_dims),
                extra_coords=extra_coords,
                errors=errors,
                log=log,
                encode_cf=encode_cf,
                squeeze=squeeze,
                coords_as_attributes=coords_as_attributes,
                cache_geo_coords=cache_geo_coords,
                values_dtype=values_dtype,
                fallback=fallback,
                disambiguate_unknown=disambiguate_unknown,
                missing_value_attr=missing_value_attr,
            )
        elif source_kind in hypercube.REMOTE_SOURCE_KINDS:
            from . import remote as _remote

            fbk = dict(filter_by_keys or {})
            read_keys_list = list(read_keys)
            time_dims_tuple = tuple(time_dims)
            remote_idx = _remote.open_remote_grib_index(
                filename_or_obj,
                storage_options=storage_options,
                index_url=index_url,
                header_probe=header_probe,
                filter_by_keys=fbk or None,
                prefer_local=prefer_local,
                definitions_path=hypercube.defs_list_or_none(definitions_path),
            )
            self._remote_index = remote_idx
            try:
                source_label = hypercube.source_display_label(filename_or_obj)
                ignored = set(ignore_keys)
                index_keys = [
                    k
                    for k in hypercube.compute_index_keys(time_dims_tuple, extra_coords, fbk)
                    if k not in ignored
                ]
                filtered = hypercube.GribFieldIndex.from_grib_index(
                    remote_idx,  # type: ignore[arg-type]
                    source_label,
                    index_keys,
                    filter_by_keys=fbk,
                    source_spec=remote_idx.source_spec,
                )
                self.ds = hypercube.open_from_index(
                    filtered,
                    read_keys=read_keys_list,
                    time_dims=time_dims_tuple,
                    extra_coords=extra_coords,
                    errors=errors,
                    encode_cf=encode_cf,
                    squeeze=squeeze,
                    coords_as_attributes=coords_as_attributes,
                    cache_geo_coords=cache_geo_coords,
                    values_dtype=values_dtype,
                    fallback=fallback,
                    disambiguate_unknown=disambiguate_unknown,
                    missing_value_attr=missing_value_attr,
                )
            except BaseException:
                self.close()
                raise
        elif source_kind == "fieldset":
            _ = (storage_options, index_url, header_probe)
            eff_cache_geo = cache_geo_coords
            has_explicit_coords = clat is not None or clon is not None or coords is not None
            if has_explicit_coords:
                eff_cache_geo = False
            read_keys_list = list(read_keys)
            time_dims_tuple = tuple(time_dims)
            fl = _as_fieldlist_if_loaded(filename_or_obj)
            reused_field_index: Any = None
            if fl is not None:
                if not fl._entries:
                    raise EOFError("No valid GRIB message found in empty FieldList")
                fl._materialize_catalog_sources()
                fl_bk: dict[str, Any] = {
                    "filter_by_keys": dict(filter_by_keys or {}),
                    "read_keys": read_keys_list,
                    "ignore_keys": list(ignore_keys),
                    "time_dims": time_dims_tuple,
                    "extra_coords": extra_coords,
                    "errors": errors,
                    "prefer_local": prefer_local,
                    "definitions_path": definitions_path,
                }
                if fl._can_reuse_single_index(fl_bk):
                    reused_field_index = fl._build_single_source_field_index(fl_bk)
            if reused_field_index is not None:
                if has_explicit_coords:
                    from .nearest import _resolve_unstructured_coords

                    _resolve_unstructured_coords(
                        reused_field_index.grib_index,
                        clat=clat,
                        clon=clon,
                        coords=coords,
                        fallback_source=None,
                        prefer_local=prefer_local,
                        definitions_path=definitions_path,
                    )
                self.ds = hypercube.open_from_index(
                    reused_field_index,
                    read_keys=read_keys_list,
                    time_dims=time_dims_tuple,
                    extra_coords=extra_coords,
                    errors=errors,
                    log=log,
                    encode_cf=encode_cf,
                    squeeze=squeeze,
                    coords_as_attributes=coords_as_attributes,
                    cache_geo_coords=eff_cache_geo,
                    values_dtype=values_dtype,
                    fallback=fallback,
                    disambiguate_unknown=disambiguate_unknown,
                    missing_value_attr=missing_value_attr,
                )
            else:
                fieldset_target = fl if fl is not None else filename_or_obj
                eff_cache_index = False if has_explicit_coords else cache_index
                is_partial_filtered = False
                if has_explicit_coords and grib_index is None:
                    chunks_source = hypercube._fieldset_to_chunks(
                        fieldset_target,
                        definitions_path=hypercube.defs_list_or_none(definitions_path),
                    )
                    grib_index, is_partial_filtered = hypercube._open_grib_index_with_status(
                        chunks_source,
                        read_keys=read_keys_list,
                        errors=errors,
                        grib_errors=resolved_grib_errors,
                        log=log,
                        prefer_local=prefer_local,
                        definitions_path=hypercube.defs_list_or_none(definitions_path),
                        cache_index=eff_cache_index,
                        filter_by_keys=filter_by_keys or None,
                    )
                    from .nearest import _resolve_unstructured_coords

                    _resolve_unstructured_coords(
                        grib_index,
                        clat=clat,
                        clon=clon,
                        coords=coords,
                        fallback_source=(chunks_source if filter_by_keys else None),
                        prefer_local=prefer_local,
                        definitions_path=definitions_path,
                    )
                    fieldset_target = chunks_source
                self.ds = hypercube.open_fieldset(
                    fieldset_target,
                    errors=errors,
                    grib_errors=resolved_grib_errors,
                    log=log,
                    indexpath=indexpath,
                    filter_by_keys=filter_by_keys,
                    read_keys=read_keys_list,
                    time_dims=time_dims_tuple,
                    extra_coords=extra_coords,
                    ignore_keys=ignore_keys,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                    cache_index=eff_cache_index,
                    grib_index=grib_index,
                    _is_partial_filtered=is_partial_filtered,
                    encode_cf=encode_cf,
                    squeeze=squeeze,
                    coords_as_attributes=coords_as_attributes,
                    cache_geo_coords=eff_cache_geo,
                    values_dtype=values_dtype,
                    fallback=fallback,
                    disambiguate_unknown=disambiguate_unknown,
                    missing_value_attr=missing_value_attr,
                )
        else:
            eff_cache_geo = cache_geo_coords
            eff_cache_index = cache_index
            has_explicit_coords = clat is not None or clon is not None or coords is not None
            if has_explicit_coords:
                eff_cache_geo = False
                eff_cache_index = False
            is_partial_filtered = False
            if has_explicit_coords or filter_by_keys:
                if grib_index is None:
                    if isinstance(filename_or_obj, hypercube.GribIndex):
                        grib_index = filename_or_obj
                    else:
                        grib_index, is_partial_filtered = hypercube._open_grib_index_with_status(
                            filename_or_obj,
                            read_keys=list(read_keys),
                            errors=errors,
                            grib_errors=resolved_grib_errors,
                            log=log,
                            prefer_local=prefer_local,
                            definitions_path=hypercube.defs_list_or_none(definitions_path),
                            cache_index=eff_cache_index,
                            filter_by_keys=filter_by_keys or None,
                        )
                has_unstructured_fn = getattr(grib_index, "has_unstructured_grids", None)
                needs_unstructured = has_explicit_coords or (
                    has_unstructured_fn() if callable(has_unstructured_fn) else True
                )
                if needs_unstructured:
                    from .nearest import _resolve_unstructured_coords

                    fb_source = (
                        filename_or_obj
                        if filter_by_keys and not callable(getattr(filename_or_obj, "read", None))
                        else None
                    )
                    _resolve_unstructured_coords(
                        grib_index,
                        clat=clat,
                        clon=clon,
                        coords=coords,
                        fallback_source=fb_source,
                        prefer_local=prefer_local,
                        definitions_path=definitions_path,
                    )
            self.ds = hypercube.open_file(
                filename_or_obj,
                errors=errors,
                grib_errors=resolved_grib_errors,
                log=log,
                indexpath=indexpath,
                filter_by_keys=filter_by_keys,
                read_keys=read_keys,
                time_dims=tuple(time_dims),
                extra_coords=extra_coords,
                ignore_keys=ignore_keys,
                prefer_local=prefer_local,
                definitions_path=definitions_path,
                cache_index=eff_cache_index,
                grib_index=grib_index,
                _is_partial_filtered=is_partial_filtered,
                encode_cf=encode_cf,
                squeeze=squeeze,
                coords_as_attributes=coords_as_attributes,
                cache_geo_coords=eff_cache_geo,
                values_dtype=values_dtype,
                fallback=fallback,
                disambiguate_unknown=disambiguate_unknown,
                missing_value_attr=missing_value_attr,
            )

    def open_store_variable(self, var: hypercube.Variable) -> xr.Variable:
        assert self.ds is not None
        if isinstance(var.data, np.ndarray):
            data: Any = var.data
        else:
            wrapped_array = GribxBackendArray(self, var.data)
            data = xr.core.indexing.LazilyIndexedArray(wrapped_array)
        encoding = self.ds.encoding.copy()
        encoding["original_shape"] = var.data.shape
        if isinstance(var.data, hypercube.GribxOnDiskArray):
            encoding["preferred_chunks"] = compute_preferred_chunks(
                var.dimensions,
                var.data.shape,
                var.data.geo_ndim,
            )
        return xr.Variable(var.dimensions, data, var.attributes.copy(), encoding)

    def __getstate__(self) -> tuple[None]:
        return (None,)

    def __setstate__(self, state: tuple[None]) -> None:
        _ = state
        self.ds = None
        self._remote_index = None

    def get_variables(self) -> xr.core.utils.Frozen[Any, xr.Variable]:
        assert self.ds is not None
        if not self.cf_grid_mapping:
            return xr.core.utils.FrozenDict(
                (k, self.open_store_variable(v)) for k, v in self.ds.variables.items()
            )
        from .cf_crs import resolve_dataset_crs_mapping

        var_grid_map, crs_vars = resolve_dataset_crs_mapping(self.ds)
        self._crs_coord_names = tuple(crs_vars.keys())
        out: dict[Any, xr.Variable] = {}
        for k, v in self.ds.variables.items():
            xv = self.open_store_variable(v)
            crs_name = var_grid_map.get(k)
            if crs_name is not None:
                xv.attrs["grid_mapping"] = crs_name
            out[k] = xv
        for crs_name, crs_attrs in crs_vars.items():
            out[crs_name] = xr.Variable((), np.int32(0), dict(crs_attrs))
        return xr.core.utils.FrozenDict(out)

    def get_attrs(self) -> xr.core.utils.Frozen[Any, Any]:
        assert self.ds is not None
        return xr.core.utils.Frozen(self.ds.attributes)

    def get_dimensions(self) -> xr.core.utils.Frozen[Any, Any]:
        assert self.ds is not None
        return xr.core.utils.Frozen(self.ds.dimensions)

    def get_encoding(self) -> dict[str, set[str]]:
        dims = self.get_dimensions()
        return {"unlimited_dims": {k for k, v in dims.items() if v is None}}

    def close(self) -> None:
        remote_idx = getattr(self, "_remote_index", None)
        if remote_idx is not None:
            self._remote_index = None
            remote_idx.close()
        self.ds = None


def _decode_store_to_dataset(
    store: GribxDataStore,
    *,
    mask_and_scale: bool = True,
    decode_times: bool = True,
    concat_characters: bool = True,
    decode_coords: bool = True,
    drop_variables: Iterable[str] | None = None,
    use_cftime: bool | None = None,
    decode_timedelta: bool | None = None,
    decode_cf: bool | None = None,
    cache: bool | None = None,
) -> xr.Dataset:
    if decode_cf is False:
        mask_and_scale = False
        decode_times = False
        concat_characters = False
        decode_coords = False
        decode_timedelta = False
    with xr.core.utils.close_on_error(store):
        vars_dict, attrs = store.load()
        encoding = store.get_encoding()
        vars_dict, attrs, coord_names = xr.conventions.decode_cf_variables(
            vars_dict,
            attrs,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )
        if store.cf_grid_mapping and decode_coords is not False:
            coord_names = set(coord_names)
            coord_names.update(store._crs_coord_names)
        ds = xr.Dataset(vars_dict, attrs=attrs)
        ds = ds.set_coords(coord_names.intersection(vars_dict))
        if cache is True:
            for var in ds.variables.values():
                if isinstance(var._data, xr.core.indexing.LazilyIndexedArray):
                    var.data = xr.core.indexing.MemoryCachedArray(var._data)
        ds.set_close(store.close)
        ds.encoding = encoding
    return ds


class GribxBackendEntrypoint(BackendEntrypoint):
    """Pure-Rust GRIB1/GRIB2 xarray BackendEntrypoint (zero locks, zero .idx sidecars)."""

    description = "Open GRIB files (.grib, .grib2, .grb and .grb2) in Xarray using gribx"
    url = "https://github.com/skyborn-org/gribx"
    supports_groups = True
    open_dataset_parameters = (
        "filename_or_obj",
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
        "lock",
        "indexpath",
        "filter_by_keys",
        "read_keys",
        "ignore_keys",
        "encode_cf",
        "squeeze",
        "time_dims",
        "errors",
        "grib_errors",
        "log",
        "extra_coords",
        "coords_as_attributes",
        "cache_geo_coords",
        "cache_index",
        "values_dtype",
        "fallback",
        "prefer_local",
        "definitions_path",
        "cf_grid_mapping",
        "disambiguate_unknown",
        "missing_value_attr",
        "clat",
        "clon",
        "coords",
        "storage_options",
        "index_url",
        "header_probe",
    )

    def guess_can_open(self, filename_or_obj: Any) -> bool:
        if hypercube.is_fieldlist_or_field(filename_or_obj):
            return True
        if isinstance(filename_or_obj, (bytes, bytearray, memoryview)):
            return _probe_buffer(filename_or_obj)
        if isinstance(filename_or_obj, io.BytesIO):
            if filename_or_obj.closed:
                return False
            pos = filename_or_obj.tell()
            with filename_or_obj.getbuffer() as view:
                head = view[pos : pos + _GRIB_HEADER_PROBE_BYTES].tobytes()

            def _probe_bio(kind: str) -> bool:
                try:
                    if kind == "zstd":
                        with filename_or_obj.getbuffer() as view:
                            return _zstd_source_has_grib(view[pos:])
                    if pos == 0:
                        return _probe_container_stream(filename_or_obj, kind)
                    with filename_or_obj.getbuffer() as view:
                        with io.BytesIO(view[pos:]) as sub:
                            return _probe_container_stream(sub, kind)
                except Exception:
                    return False
                finally:
                    if not filename_or_obj.closed:
                        filename_or_obj.seek(pos)

            return _probe_head_or_container(head, _probe_bio)
        if hypercube.is_remote_url(filename_or_obj):
            raw_url = str(filename_or_obj)
            if "::" in raw_url.split("://", 1)[0]:
                raw_url = raw_url.split("::", 1)[1]
            url_path = urllib.parse.urlsplit(raw_url).path
            return _has_grib_extension(url_path)
        if hypercube.is_fsspec_open_file(filename_or_obj):
            return _has_grib_extension(str(getattr(filename_or_obj, "path", "")))
        if callable(getattr(filename_or_obj, "read", None)):
            if callable(getattr(filename_or_obj, "seek", None)) and callable(
                getattr(filename_or_obj, "tell", None)
            ):
                return _probe_seekable_stream(filename_or_obj)
            return False
        if not isinstance(filename_or_obj, (str, os.PathLike)):
            return False
        path_str = os.fspath(filename_or_obj)
        if _has_grib_extension(path_str):
            return True
        try:
            with open(path_str, "rb") as f:
                return _probe_seekable_stream(f, path_hint=path_str)
        except OSError:
            return False

    def open_dataset(
        self,
        filename_or_obj: Any,
        *,
        mask_and_scale: bool = True,
        decode_times: bool = True,
        concat_characters: bool = True,
        decode_coords: bool = True,
        drop_variables: Iterable[str] | None = None,
        use_cftime: bool | None = None,
        decode_timedelta: bool | None = None,
        lock: Any = None,
        indexpath: str = "",
        filter_by_keys: dict[str, Any] = {},
        read_keys: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        encode_cf: Sequence[str] = ("parameter", "time", "geography", "vertical"),
        squeeze: bool = True,
        time_dims: Iterable[str] = ("time", "step"),
        errors: str = "warn",
        grib_errors: str | None = None,
        log: logging.Logger | None = None,
        extra_coords: dict[str, str] = {},
        coords_as_attributes: dict[str, str] = {},
        cache_geo_coords: bool = True,
        cache_index: bool = True,
        values_dtype: Any = hypercube.DEFAULT_VALUES_DTYPE,
        fallback: str = "none",
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        cf_grid_mapping: bool = False,
        disambiguate_unknown: bool = False,
        missing_value_attr: str = "cfgrib",
        clat: Any = None,
        clon: Any = None,
        coords: Any = None,
        storage_options: Mapping[str, Any] | None = None,
        index_url: str | None = None,
        header_probe: bool | None = None,
    ) -> xr.Dataset:
        store = GribxDataStore(
            filename_or_obj,
            lock=lock,
            indexpath=indexpath,
            filter_by_keys=filter_by_keys,
            read_keys=read_keys,
            ignore_keys=ignore_keys,
            encode_cf=encode_cf,
            squeeze=squeeze,
            time_dims=time_dims,
            errors=errors,
            grib_errors=grib_errors,
            log=log,
            extra_coords=extra_coords,
            coords_as_attributes=coords_as_attributes,
            cache_geo_coords=cache_geo_coords,
            cache_index=cache_index,
            values_dtype=values_dtype,
            fallback=fallback,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            cf_grid_mapping=cf_grid_mapping,
            disambiguate_unknown=disambiguate_unknown,
            missing_value_attr=missing_value_attr,
            clat=clat,
            clon=clon,
            coords=coords,
            storage_options=storage_options,
            index_url=index_url,
            header_probe=header_probe,
        )
        return _decode_store_to_dataset(
            store,
            mask_and_scale=mask_and_scale,
            decode_times=decode_times,
            concat_characters=concat_characters,
            decode_coords=decode_coords,
            drop_variables=drop_variables,
            use_cftime=use_cftime,
            decode_timedelta=decode_timedelta,
        )

    def open_groups_as_dict(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        **kwargs: Any,
    ) -> dict[str, xr.Dataset]:
        bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
            kwargs,
            caller="open_groups_as_dict",
        )
        datasets = _open_datasets_from_config(
            filename_or_obj,
            bk,
            decode_kwargs,
            chunks=forward_kwargs.get("chunks"),
        )
        return _build_datatree_groups_dict(datasets, group=group)

    def open_datatree(
        self,
        filename_or_obj: Any,
        *,
        group: str | None = None,
        **kwargs: Any,
    ) -> Any:
        groups_dict = self.open_groups_as_dict(
            filename_or_obj,
            group=group,
            **kwargs,
        )
        return _datatree_from_groups_dict(groups_dict)


def open_dataset(
    path: Any,
    *,
    filter_by_keys: Mapping[str, Any] | None = None,
    backend_kwargs: Mapping[str, Any] | None = None,
    cf_grid_mapping: bool = False,
    storage_options: Mapping[str, Any] | None = None,
    index_url: str | None = None,
    header_probe: bool | None = None,
    **kwargs: Any,
) -> xr.Dataset:
    """Return an ``xr.Dataset`` from a GRIB file, URL, ``bytes`` buffer, or stream using ``GribxBackendEntrypoint``."""
    if "engine" in kwargs and kwargs["engine"] not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")
    # Pass the BackendEntrypoint class directly to bypass xarray's full entry_points() scan.
    kwargs = dict(kwargs)
    kwargs["engine"] = GribxBackendEntrypoint
    if (
        cf_grid_mapping
        or filter_by_keys is not None
        or backend_kwargs is not None
        or storage_options is not None
        or index_url is not None
        or header_probe is not None
    ):
        merged_bk = dict(backend_kwargs or {})
        if cf_grid_mapping:
            merged_bk["cf_grid_mapping"] = True
        if storage_options is not None:
            merged_bk["storage_options"] = storage_options
        if index_url is not None:
            merged_bk["index_url"] = index_url
        if header_probe is not None:
            merged_bk["header_probe"] = header_probe
        if filter_by_keys is not None:
            existing_fbk = merged_bk.get("filter_by_keys")
            if isinstance(existing_fbk, Mapping):
                merged_fbk = dict(existing_fbk)
                merged_fbk.update(filter_by_keys)
            else:
                merged_fbk = dict(filter_by_keys)
            merged_bk["filter_by_keys"] = merged_fbk
        kwargs["backend_kwargs"] = merged_bk
    chunks = kwargs.get("chunks")
    if chunks is not None and not any(
        k in kwargs
        for k in ("chunked_array_type", "overwrite_encoded_chunks", "inline_array", "from_array_kwargs")
    ):
        chunks = kwargs.pop("chunks")
        ds = xr.open_dataset(path, **kwargs)
        return apply_preferred_chunks(ds, chunks)
    return xr.open_dataset(path, **kwargs)


def merge_datasets(datasets: Sequence[xr.Dataset], **kwargs: Any) -> list[xr.Dataset]:
    """Merge compatible per-variable Datasets while preserving CF coordinate encodings."""
    merged: list[xr.Dataset] = []
    first: list[xr.Dataset] = []
    merge_kwargs = dict(kwargs)
    merge_kwargs.setdefault("compat", "no_conflicts")

    for ds in datasets:
        ds.attrs.pop("history", None)
        for i, existing in enumerate(merged):
            if existing.attrs.keys() == ds.attrs.keys() and all(
                existing.attrs[k] == ds.attrs[k] for k in existing.attrs
            ):
                try:
                    combined = xr.merge([existing, ds], **merge_kwargs)
                    combined.attrs.update(ds.attrs)
                    merged[i] = combined
                    break
                except Exception:
                    pass
        else:
            merged.append(ds)
            first.append(ds)

    preserve_encoding_fields = ["source", "units", "calendar", "dtype"]
    for i, base_ds in enumerate(first):
        for var in base_ds.coords:
            out_encoding = {
                key: base_ds[var].encoding[key]
                for key in preserve_encoding_fields
                if key in base_ds[var].encoding
            }
            merged[i][var].encoding.update(out_encoding)

    return merged


def _raw_open_datasets_from_index(
    field_index: hypercube.GribFieldIndex,
    path_str: str,
    backend_kwargs: dict[str, Any],
    decode_kwargs: dict[str, Any],
) -> list[xr.Dataset]:
    fbks: list[dict[str, Any]] = []
    datasets: list[xr.Dataset] = []
    try:
        store = GribxDataStore(path_str, field_index=field_index, **backend_kwargs)
        datasets.append(_decode_store_to_dataset(store, **decode_kwargs))
    except hypercube.DatasetBuildError as ex:
        if len(ex.args) < 3:
            raise
        fbks.extend(ex.args[2])

    for fbk in fbks:
        sub = field_index.subindex(fbk)
        datasets.extend(_raw_open_datasets_from_index(sub, path_str, backend_kwargs, decode_kwargs))
    return datasets


_DECODE_PARAM_NAMES = frozenset(
    {
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
        "decode_cf",
        "cache",
    }
)
_BACKEND_KWARG_NAMES = frozenset(
    {
        "values_dtype",
        "squeeze",
        "time_dims",
        "read_keys",
        "encode_cf",
        "errors",
        "grib_errors",
        "log",
        "extra_coords",
        "ignore_keys",
        "cache_geo_coords",
        "coords_as_attributes",
        "prefer_local",
        "definitions_path",
        "fallback",
        "cache_index",
        "cf_grid_mapping",
        "disambiguate_unknown",
        "missing_value_attr",
        "lock",
        "indexpath",
        "clat",
        "clon",
        "coords",
        "storage_options",
        "index_url",
        "header_probe",
    }
)


def _merge_open_kwargs(
    kwargs: Mapping[str, Any],
    *,
    backend_kwargs: Mapping[str, Any] | None = None,
    cf_grid_mapping: bool = False,
    caller: str = "open_datasets",
    extra_allowed_keys: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split and validate top-level kwargs into ``(backend_kwargs, decode_kwargs, forward_kwargs)``."""
    work = dict(kwargs)
    if "engine" in work and work.pop("engine") not in ("gribx", GribxBackendEntrypoint):
        raise ValueError("only engine=='gribx' is supported")
    raw_bk = work.pop("backend_kwargs", None)
    bk = dict(backend_kwargs if backend_kwargs is not None else (raw_bk or {}))
    if cf_grid_mapping:
        bk["cf_grid_mapping"] = True

    top_fbk = work.pop("filter_by_keys", None)
    if top_fbk is not None:
        existing_fbk = bk.get("filter_by_keys")
        merged_fbk = dict(existing_fbk) if isinstance(existing_fbk, Mapping) else {}
        merged_fbk.update(top_fbk)
        bk["filter_by_keys"] = merged_fbk

    for k in tuple(work):
        if k in _BACKEND_KWARG_NAMES:
            bk[k] = work.pop(k)

    decode_kwargs: dict[str, Any] = {}
    for k in tuple(work):
        if k in _DECODE_PARAM_NAMES:
            decode_kwargs[k] = work.pop(k)

    forward_kwargs: dict[str, Any] = {}
    allowed_extra = frozenset({"chunks"}) | extra_allowed_keys
    for k in tuple(work):
        if k in allowed_extra:
            forward_kwargs[k] = work.pop(k)

    if work:
        unexpected = next(iter(work))
        raise TypeError(f"{caller}() got an unexpected keyword argument {unexpected!r}")

    return bk, decode_kwargs, forward_kwargs


class _SharedRemoteCloseManager:
    """Thread-safe reference-counted owner for a shared ``RemoteGribIndex`` across multiple Datasets."""

    def __init__(self, remote_index: Any, refcount: int) -> None:
        self._remote_index: Any = remote_index
        self._remaining: int = int(refcount)
        self._lock = threading.Lock()

    def release(self) -> None:
        with self._lock:
            self._remaining -= 1
            if self._remaining <= 0:
                idx = self._remote_index
                self._remote_index = None
            else:
                idx = None
        if idx is not None:
            idx.close()


class _SharedRemoteCloser:
    """Picklable per-Dataset close callback releasing a shared ``RemoteGribIndex`` reference."""

    def __init__(
        self,
        manager: _SharedRemoteCloseManager,
        prev_close: Callable[[], None] | None = None,
    ) -> None:
        self._manager: _SharedRemoteCloseManager | None = manager
        self._prev_close: Callable[[], None] | None = prev_close
        self._closed = False

    def __call__(self) -> None:
        prev = self._prev_close
        self._prev_close = None
        if prev is not None:
            prev()
        if self._closed:
            return
        self._closed = True
        mgr = self._manager
        self._manager = None
        if mgr is not None:
            mgr.release()

    def __getstate__(self) -> tuple[None]:
        return (None,)

    def __setstate__(self, state: tuple[None]) -> None:
        _ = state
        self._manager = None
        self._prev_close = None
        self._closed = True


def _as_fieldlist_if_loaded(source: Any) -> Any | None:
    """Return ``source`` as a ``FieldList`` if it is a ``FieldList`` or single ``Field``, else ``None``."""
    fl_cls, field_cls = hypercube.fieldlist_or_field_types()
    if fl_cls is not None and isinstance(source, fl_cls):
        return source
    if field_cls is not None and isinstance(source, field_cls):
        assert fl_cls is not None
        return fl_cls._from_parts((source._src,), ((0, source._msg_idx),))
    return None


def _open_datasets_from_config(
    path: Any,
    bk: dict[str, Any],
    decode_kwargs: Mapping[str, Any],
    *,
    chunks: Any = None,
) -> list[xr.Dataset]:
    """Build merged per-hypercube ``xr.Dataset`` instances from parsed backend/decode options."""
    source_label = hypercube.source_display_label(path)
    bk_work = dict(bk)
    squeeze = bk_work.get("squeeze", True)
    bk_work["squeeze"] = False

    read_keys = list(bk_work.get("read_keys", ()))
    errors = bk_work.get("errors", "warn")
    grib_errors = hypercube._resolve_grib_errors(bk_work.get("grib_errors"), errors)
    log = bk_work.get("log", None)
    prefer_local = bk_work.get("prefer_local", False)
    definitions_path = bk_work.get("definitions_path", None)
    time_dims = tuple(bk_work.get("time_dims", ("time", "step")))
    extra_coords = bk_work.get("extra_coords", None)
    ignore_keys = set(bk_work.get("ignore_keys", ()))
    base_fbk = dict(bk_work.get("filter_by_keys", {}))
    cache_index = bk_work.get("cache_index", True)
    disambiguate_unknown = bool(bk_work.get("disambiguate_unknown", False))
    hypercube._validate_missing_value_attr(str(bk_work.get("missing_value_attr", "cfgrib")))
    clat = bk_work.pop("clat", None)
    clon = bk_work.pop("clon", None)
    coords = bk_work.pop("coords", None)
    storage_options = bk_work.pop("storage_options", None)
    index_url = bk_work.pop("index_url", None)
    header_probe = bk_work.pop("header_probe", None)
    has_explicit_coords = clat is not None or clon is not None or coords is not None
    if has_explicit_coords:
        bk_work["cache_geo_coords"] = False

    remote_idx: Any = None
    reused_root_index: hypercube.GribFieldIndex | None = None
    open_target: Any = path
    source_kind = hypercube.classify_grib_source(path)
    is_remote = source_kind in hypercube.REMOTE_SOURCE_KINDS
    if is_remote:
        from . import remote as _remote

        remote_idx = _remote.open_remote_grib_index(
            path,
            storage_options=storage_options,
            index_url=index_url,
            header_probe=header_probe,
            filter_by_keys=base_fbk or None,
            prefer_local=prefer_local,
            definitions_path=hypercube.defs_list_or_none(definitions_path),
        )
        grib_index: Any = remote_idx
        source_spec: Any = remote_idx.source_spec
    else:
        if source_kind == "fieldset":
            fl = _as_fieldlist_if_loaded(path)
            if fl is not None:
                if not fl._entries:
                    return []
                fl._materialize_catalog_sources()
                if fl._can_reuse_single_index(bk_work):
                    reused_root_index = fl._build_single_source_field_index(bk_work)
                    grib_index = reused_root_index.grib_index
            if reused_root_index is None:
                open_target = hypercube._fieldset_to_chunks(
                    fl if fl is not None else path,
                    definitions_path=hypercube.defs_list_or_none(definitions_path),
                )
        if reused_root_index is None:
            grib_index, is_partial_filtered = hypercube._open_grib_index_with_status(
                open_target,
                read_keys=read_keys,
                errors=errors,
                grib_errors=grib_errors,
                log=log,
                prefer_local=prefer_local,
                definitions_path=hypercube.defs_list_or_none(definitions_path),
                cache_index=(False if has_explicit_coords else cache_index),
                filter_by_keys=base_fbk or None,
            )
            source_spec = hypercube._build_source_spec(
                open_target,
                read_keys=read_keys,
                errors=errors,
                grib_errors=grib_errors,
                prefer_local=prefer_local,
                definitions_path=definitions_path,
                filter_by_keys=base_fbk if is_partial_filtered else None,
            )

    try:
        if reused_root_index is not None:
            if has_explicit_coords:
                from .nearest import _resolve_unstructured_coords

                _resolve_unstructured_coords(
                    grib_index,
                    clat=clat,
                    clon=clon,
                    coords=coords,
                    fallback_source=None,
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                )
            root_index = reused_root_index
        else:
            if has_explicit_coords or (base_fbk and not is_remote):
                from .nearest import _resolve_unstructured_coords

                _resolve_unstructured_coords(
                    grib_index,
                    clat=clat,
                    clon=clon,
                    coords=coords,
                    fallback_source=(open_target if (base_fbk and not is_remote) else None),
                    prefer_local=prefer_local,
                    definitions_path=definitions_path,
                )
            index_keys = [
                k
                for k in hypercube.compute_index_keys(time_dims, extra_coords, base_fbk)
                if k not in ignore_keys
            ]
            root_index = hypercube.GribFieldIndex.from_grib_index(
                grib_index,
                source_label,
                index_keys,
                filter_by_keys=base_fbk,
                source_spec=source_spec,
            )

        raw_datasets: list[xr.Dataset] = []
        for param_id, param_index, _ in sorted(
            hypercube._partition_variable_groups(
                root_index,
                disambiguate_unknown=disambiguate_unknown,
            ),
            key=lambda item: (item[0], item[2] or ""),
        ):
            param_bk = bk_work.copy()
            param_fbk = dict(base_fbk)
            param_fbk["paramId"] = param_id
            param_bk["filter_by_keys"] = param_fbk
            raw_datasets.extend(
                _raw_open_datasets_from_index(param_index, source_label, param_bk, dict(decode_kwargs))
            )

        type_of_level_datasets: dict[str, list[xr.Dataset]] = {}
        for ds in raw_datasets:
            seen_types: set[str] = set()
            for _, da in ds.data_vars.items():
                type_of_level = da.attrs.get("GRIB_typeOfLevel", "undef")
                if type_of_level not in seen_types:
                    seen_types.add(type_of_level)
                    type_of_level_datasets.setdefault(type_of_level, []).append(ds)

        merged: list[xr.Dataset] = []
        for type_of_level in sorted(type_of_level_datasets):
            for ds in merge_datasets(
                type_of_level_datasets[type_of_level],
                join="exact",
                combine_attrs="identical",
                compat="no_conflicts",
            ):
                out = ds.squeeze() if squeeze else ds
                if squeeze:
                    _prune_preferred_chunks(out)
                if chunks is not None:
                    out = apply_preferred_chunks(out, chunks)
                merged.append(out)
    except BaseException:
        if remote_idx is not None:
            remote_idx.close()
        raise

    if remote_idx is not None:
        if not merged:
            remote_idx.close()
        else:
            manager = _SharedRemoteCloseManager(remote_idx, len(merged))
            for out in merged:
                out.set_close(_SharedRemoteCloser(manager, prev_close=out._close))
    return merged


def _sanitize_group_token(value: Any) -> str:
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        text = str(int(float(value)))
    else:
        text = str(value)
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in text)
    return cleaned.strip("_") or "unknown"


def _dataset_group_token(ds: xr.Dataset, key: str, base_type: str) -> str | None:
    first_da = next(iter(ds.data_vars.values()), None)
    if key == "level":
        if base_type in ds.coords and ds.coords[base_type].ndim == 0:
            val = ds.coords[base_type].to_numpy().item()
            return _sanitize_group_token(val)
        if first_da is not None and "GRIB_level" in first_da.attrs:
            return _sanitize_group_token(first_da.attrs["GRIB_level"])
        return None
    if first_da is not None and f"GRIB_{key}" in first_da.attrs:
        return _sanitize_group_token(first_da.attrs[f"GRIB_{key}"])
    if key == "edition" and "GRIB_edition" in ds.attrs:
        return _sanitize_group_token(ds.attrs["GRIB_edition"])
    return None


def _build_datatree_groups_dict(
    datasets: list[xr.Dataset],
    *,
    group: str | None = None,
) -> dict[str, xr.Dataset]:
    """Arrange merged per-hypercube datasets into a coordinate-free root DataTree mapping."""
    shared_attrs: dict[str, Any] = {}
    if datasets:
        candidate_attrs = {k: v for k, v in datasets[0].attrs.items() if k != "history"}
        for k, v in candidate_attrs.items():
            if all(k in ds.attrs and ds.attrs[k] == v for ds in datasets[1:]):
                shared_attrs[k] = v

    groups: dict[str, xr.Dataset] = {"/": xr.Dataset(attrs=shared_attrs)}
    by_base: dict[str, list[xr.Dataset]] = {}
    for ds in datasets:
        first_da = next(iter(ds.data_vars.values()), None)
        raw_base = first_da.attrs.get("GRIB_typeOfLevel", "unknown") if first_da is not None else "unknown"
        base = _sanitize_group_token(raw_base)
        by_base.setdefault(base, []).append(ds)

    discriminating_keys = ("stepType", "level", "gridType", "dataType", "edition", "shortName")
    for base, bucket in by_base.items():
        if len(bucket) == 1:
            names = [base]
        else:
            names = [base] * len(bucket)
            for key in discriminating_keys:
                tokens = [_dataset_group_token(ds, key, base) for ds in bucket]
                non_null = [t for t in tokens if t is not None]
                if len(non_null) >= 2 and len(set(non_null)) > 1:
                    names = [f"{cur}_{tok}" if tok is not None else cur for cur, tok in zip(names, tokens)]
                    if len(set(names)) == len(bucket):
                        break

        for name, ds in zip(names, bucket):
            path = f"/{name}"
            if path in groups:
                idx = 2
                while f"/{name}_{idx}" in groups:
                    idx += 1
                path = f"/{name}_{idx}"
            groups[path] = ds

    if group is None or group in ("", "/"):
        return groups

    norm = "/" + group.strip("/")
    if norm not in groups:
        available = sorted(k for k in groups if k != "/")
        for ds in datasets:
            ds.close()
        raise KeyError(f"group {group!r} not found; available groups: {available!r}")

    selected = groups[norm]
    for ds in datasets:
        if ds is not selected:
            ds.close()
    return {"/": selected}


def _datatree_from_groups_dict(groups_dict: dict[str, xr.Dataset]) -> Any:
    try:
        from xarray.backends.common import datatree_from_dict_with_io_cleanup

        return datatree_from_dict_with_io_cleanup(groups_dict)
    except ImportError:
        dt_cls = getattr(xr, "DataTree", None)
        if dt_cls is None:
            for ds in groups_dict.values():
                ds.close()
            raise ImportError(
                "xarray>=2024.10 with DataTree is required for open_datatree() / FieldList.to_datatree(); "
                "upgrade with: pip install 'xarray>=2024.10'"
            )
        return dt_cls.from_dict(groups_dict)


def open_datasets(
    path: Any,
    backend_kwargs: dict[str, Any] | None = None,
    *,
    cf_grid_mapping: bool = False,
    **kwargs: Any,
) -> list[xr.Dataset]:
    """Open a GRIB file, ``bytes`` buffer, or stream grouping incompatible hypercubes into Datasets.

    Reuses a single opened ``GribIndex`` across all ``paramId`` variables and
    recursive ``DatasetBuildError`` splits, matching ``cfgrib.open_datasets``.
    """
    bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
        kwargs,
        backend_kwargs=backend_kwargs,
        cf_grid_mapping=cf_grid_mapping,
        caller="open_datasets",
    )
    return _open_datasets_from_config(
        path,
        bk,
        decode_kwargs,
        chunks=forward_kwargs.get("chunks"),
    )


def open_datatree(
    path: Any,
    *,
    group: str | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    backend_kwargs: Mapping[str, Any] | None = None,
    cf_grid_mapping: bool = False,
    **kwargs: Any,
) -> Any:
    """Open a GRIB file, ``bytes`` buffer, or stream directly as an ``xarray.DataTree``."""
    merged_kwargs = dict(kwargs)
    if filter_by_keys is not None:
        existing_fbk = merged_kwargs.get("filter_by_keys")
        combined_fbk = dict(existing_fbk) if isinstance(existing_fbk, Mapping) else {}
        combined_fbk.update(filter_by_keys)
        merged_kwargs["filter_by_keys"] = combined_fbk

    bk, decode_kwargs, forward_kwargs = _merge_open_kwargs(
        merged_kwargs,
        backend_kwargs=backend_kwargs,
        cf_grid_mapping=cf_grid_mapping,
        caller="open_datatree",
    )
    datasets = _open_datasets_from_config(
        path,
        bk,
        decode_kwargs,
        chunks=forward_kwargs.get("chunks"),
    )
    groups_dict = _build_datatree_groups_dict(datasets, group=group)
    return _datatree_from_groups_dict(groups_dict)
