"""Lightweight, zero-heavy-dependency GRIB source classification helpers."""

from __future__ import annotations

import io
import os
import re
from typing import Any

from . import GribIndex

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


def classify_grib_source(source: Any) -> str:
    """Classify ``source`` into local, memory, chunks, grib_index, remote_url, seekable_stream, fsspec_open_file, range_source, or stream."""
    if isinstance(source, GribIndex):
        return "grib_index"
    if isinstance(source, (bytes, bytearray, memoryview, io.BytesIO)):
        return "memory"
    if isinstance(source, (list, tuple)):
        return "chunks"
    if is_remote_url(source):
        return "remote_url"
    if is_byte_range_source(source):
        return "range_source"
    if is_fsspec_open_file(source):
        return "fsspec_open_file"
    if is_seekable_stream(source):
        return "seekable_stream"
    if callable(getattr(source, "read", None)):
        return "stream"
    return "local"


def is_remote_source(source: Any) -> bool:
    """Return True if ``source`` should be opened lazily via ``open_remote_grib_index``."""
    return classify_grib_source(source) in REMOTE_SOURCE_KINDS


def source_display_label(source: Any) -> str:
    """Return a non-consuming display label for a path, URL, bytes buffer, chunks, or file-like source."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return "<bytes>"
    if isinstance(source, (list, tuple)):
        return "<chunks>"
    if isinstance(source, io.BytesIO):
        return "<BytesIO>"
    if is_remote_url(source):
        return str(source)
    if is_byte_range_source(source):
        url = getattr(source, "url", None) or getattr(source, "path", None)
        return str(url) if isinstance(url, str) and url else "<range-source>"
    if is_fsspec_open_file(source):
        return str(getattr(source, "path", "<fsspec>"))
    if callable(getattr(source, "read", None)):
        name = getattr(source, "path", None) or getattr(source, "name", None)
        return str(name) if isinstance(name, (str, os.PathLike)) else "<file-like>"
    return os.fspath(source)
