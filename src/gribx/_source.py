"""Lightweight, zero-heavy-dependency GRIB source classification helpers."""

from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from . import GribIndex

_RAW_BUFFER_TYPES = (bytes, bytearray, memoryview)

_REMOTE_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+://")
_CHAINED_REMOTE_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+::[A-Za-z][A-Za-z0-9+.-]+://")

REMOTE_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "remote_url",
        "seekable_stream",
        "fsspec_open_file",
        "range_source",
    }
)

_UNUSABLE_GRID_MD5S: frozenset[str] = frozenset({"", "undef", "unknown", "0" * 32})


def normalize_usable_grid_md5(val: Any) -> str | None:
    """Return a normalized usable ``md5GridSection`` hex string, or ``None`` if missing/placeholder."""
    if not isinstance(val, str):
        return None
    norm = val.strip().lower()
    if norm in _UNUSABLE_GRID_MD5S or not any(ch != "0" for ch in norm):
        return None
    return norm


def is_usable_grid_md5(val: Any) -> bool:
    """Return True if ``val`` is a usable non-placeholder ``md5GridSection`` hex string."""
    return normalize_usable_grid_md5(val) is not None


def is_remote_url(source: Any) -> bool:
    """Return True if ``source`` is a remote URL string (e.g. ``http://``, ``s3://``, ``gs://``)."""
    if not isinstance(source, str):
        return False
    if _CHAINED_REMOTE_URL_RE.match(source):
        return True
    if not _REMOTE_URL_RE.match(source):
        return False
    scheme = source.split("://", 1)[0].lower()
    return scheme != "file"


def is_http_url(url: str) -> bool:
    """Return True if ``url`` is a plain ``http://`` or ``https://`` URL."""
    if "::" in url.split("://", 1)[0]:
        return False
    scheme = url.split("://", 1)[0].lower()
    return scheme in ("http", "https")


def is_byte_range_source(source: Any) -> bool:
    """Return True if ``source`` is a duck-typed ``ByteRangeSource``."""
    return (
        not isinstance(source, (str, bytes, bytearray, memoryview, os.PathLike))
        and callable(getattr(source, "read_range", None))
        and callable(getattr(source, "total_len", None))
    )


def is_fsspec_open_file(source: Any) -> bool:
    """Return True if ``source`` is an unopened ``fsspec.core.OpenFile``-like object."""
    return (
        not isinstance(source, (str, bytes, bytearray, memoryview, os.PathLike))
        and not callable(getattr(source, "read", None))
        and callable(getattr(source, "open", None))
        and getattr(source, "fs", None) is not None
        and isinstance(getattr(source, "path", None), str)
    )


def is_seekable_stream(source: Any) -> bool:
    """Return True if ``source`` is a seekable binary stream (excluding ``io.BytesIO``)."""
    if isinstance(source, (bytes, bytearray, memoryview, io.BytesIO, str, os.PathLike)):
        return False
    if not (
        callable(getattr(source, "read", None))
        and callable(getattr(source, "seek", None))
        and callable(getattr(source, "tell", None))
    ):
        return False
    seekable_fn = getattr(source, "seekable", None)
    if callable(seekable_fn):
        try:
            return bool(seekable_fn())
        except Exception:
            return False
    return True


def _is_raw_chunk_sequence(source: Any) -> bool:
    """Return True if ``source`` is a ``list`` or ``tuple`` of raw byte-buffer chunks."""
    return isinstance(source, (list, tuple)) and all(isinstance(item, _RAW_BUFFER_TYPES) for item in source)


def fieldlist_or_field_types() -> tuple[type[Any] | None, type[Any] | None]:
    """Return ``(FieldList, Field)`` classes if ``gribx.fieldlist`` is already loaded."""
    mod = sys.modules.get("gribx.fieldlist")
    if mod is None:
        return None, None
    return getattr(mod, "FieldList", None), getattr(mod, "Field", None)


def is_fieldlist_or_field(source: Any) -> bool:
    """Return True if ``source`` is a ``gribx.FieldList`` or ``gribx.Field`` instance."""
    fl_cls, field_cls = fieldlist_or_field_types()
    return (fl_cls is not None and isinstance(source, fl_cls)) or (
        field_cls is not None and isinstance(source, field_cls)
    )


def classify_grib_source(source: Any) -> str:
    """Classify ``source`` into local, memory, chunks, fieldset, grib_index, remote_url, seekable_stream, fsspec_open_file, range_source, or stream."""
    if isinstance(source, GribIndex):
        return "grib_index"
    if isinstance(source, (bytes, bytearray, memoryview, io.BytesIO)):
        return "memory"
    if is_remote_url(source):
        return "remote_url"
    if isinstance(source, (str, os.PathLike)):
        return "local"
    if is_byte_range_source(source):
        return "range_source"
    if is_fsspec_open_file(source):
        return "fsspec_open_file"
    if is_seekable_stream(source):
        return "seekable_stream"
    if callable(getattr(source, "read", None)):
        return "stream"
    if _is_raw_chunk_sequence(source):
        return "chunks"
    if is_fieldlist_or_field(source):
        return "fieldset"
    if isinstance(source, Mapping) or callable(getattr(source, "raw_message_bytes", None)):
        return "fieldset"
    if isinstance(source, (Sequence, Iterable)):
        return "fieldset"
    return "local"


def is_remote_source(source: Any) -> bool:
    """Return True if ``source`` should be opened lazily via ``open_remote_grib_index``."""
    return classify_grib_source(source) in REMOTE_SOURCE_KINDS


def source_display_label(source: Any) -> str:
    """Return a non-consuming display label for a path, URL, bytes buffer, chunks, fieldset, or file-like source."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return "<bytes>"
    if isinstance(source, io.BytesIO):
        return "<BytesIO>"
    if is_remote_url(source):
        return str(source)
    if isinstance(source, (str, os.PathLike)):
        return os.fspath(source)
    if is_byte_range_source(source):
        url = getattr(source, "url", None) or getattr(source, "path", None)
        return str(url) if isinstance(url, str) and url else "<range-source>"
    if is_fsspec_open_file(source):
        return str(getattr(source, "path", "<fsspec>"))
    if callable(getattr(source, "read", None)):
        name = getattr(source, "path", None) or getattr(source, "name", None)
        return str(name) if isinstance(name, (str, os.PathLike)) else "<file-like>"
    if _is_raw_chunk_sequence(source):
        return "<chunks>"
    fl_cls, field_cls = fieldlist_or_field_types()
    if field_cls is not None and isinstance(source, field_cls):
        return str(source.source)
    if fl_cls is not None and isinstance(source, fl_cls):
        sources: Sequence[Any] = getattr(source, "_sources", ())
        if len(sources) == 1:
            return str(sources[0].label)
        return "<fieldset>"
    if classify_grib_source(source) == "fieldset":
        return "<fieldset>"
    return os.fspath(source)


def resolve_per_source_index_urls(
    sources: Sequence[Any],
    index_url: str | Sequence[str | None] | None,
) -> list[str | None]:
    """Validate and map ``index_url`` per source without broadcasting one URL across multiple sources."""
    n = len(sources)
    if index_url is None:
        return [None] * n
    if isinstance(index_url, str):
        if n > 1:
            raise ValueError(
                "a single index_url string cannot be applied to multiple sources; "
                "pass a sequence of index URLs (or None entries) matching the number of sources"
            )
        return [index_url] * n
    if isinstance(index_url, Sequence) and not isinstance(index_url, (bytes, bytearray)):
        urls = list(index_url)
        if len(urls) != n:
            raise ValueError(f"index_url sequence length ({len(urls)}) must match number of sources ({n})")
        for entry in urls:
            if entry is not None and not isinstance(entry, str):
                raise TypeError(f"index_url entries must be str or None, got {type(entry).__name__}")
        return urls
    raise TypeError(
        f"index_url must be a str, sequence of str | None, or None, got {type(index_url).__name__}"
    )
