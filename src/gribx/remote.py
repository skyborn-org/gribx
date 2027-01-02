"""Remote GRIB HTTP Range client, index parsers, Kerchunk/VirtualiZarr references, and async reader."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import datetime
import glob
import hashlib
import hmac
import http.client
import importlib
import inspect
import io
import itertools
import json
import math
import os
import posixpath
import random
import socket
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from collections import OrderedDict
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
    Sized,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, runtime_checkable

from . import _gribx_rs
from ._defs import defs_list_or_none
from ._source import normalize_usable_grid_md5

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

    from . import hypercube as hypercube

_DEFAULT_PREFIX_BYTES = 65536
_DEFAULT_MAX_GAP_BYTES = 65536
_DEFAULT_MAX_CHUNK_BYTES = 8 * 1024 * 1024
_DEFAULT_MAX_CONCURRENCY = 8
_DEFAULT_PROBE_BYTES = 4096
_DEFAULT_MAX_PROBE_MESSAGES = 256
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_RETRY_BACKOFF = 0.5
_RETRY_AFTER_CAP_SECONDS = 10.0
_MAX_PREFIX_PROBE_PASSES = 16
_MAX_PLANNER_CACHE_ENTRIES = 16
_DEFAULT_REMOTE_PREFIX_CACHE_MAX_ENTRIES = 1024
_DEFAULT_REMOTE_PREFIX_CACHE_MAX_BYTES = 16 * 1024 * 1024
_PLANNER_ENV_KEYS: tuple[str, ...] = (
    "GRIBX_NUM_WORKERS",
    "SKYBORN_NUM_WORKERS",
    "FULLPOS_NUM_WORKERS",
    "GRIBX_MAX_MEM_BYTES",
    "RAYON_NUM_THREADS",
    "GRIBX_COOPERATIVE_LEASES",
    "SKYBORN_COOPERATIVE_LEASES",
    "GRIBX_LOW_RAM_CEILING_BYTES",
    "SKYBORN_LOW_RAM_CEILING_BYTES",
    "FULLPOS_LOW_RAM_CEILING_BYTES",
    "GRIBX_ULTRA_LOW_RAM_CEILING_BYTES",
    "SKYBORN_ULTRA_LOW_RAM_CEILING_BYTES",
    "FULLPOS_ULTRA_LOW_RAM_CEILING_BYTES",
    "GRIBX_MAX_WAVEFRONT_BYTES",
    "SKYBORN_MAX_WAVEFRONT_BYTES",
)


def _entry_sub_index(entry: Mapping[str, Any]) -> int:
    raw_sub = entry.get("sub_index")
    if raw_sub is not None:
        try:
            return max(0, int(raw_sub))
        except (TypeError, ValueError):
            pass
    attrs = entry.get("attrs")
    if isinstance(attrs, Mapping):
        attr_sub = attrs.get("sub_index")
        if attr_sub is not None:
            try:
                return max(0, int(attr_sub))
            except (TypeError, ValueError):
                pass
        wgrib_msg = attrs.get("wgrib_msg")
        if isinstance(wgrib_msg, str) and "." in wgrib_msg:
            _, _, sub_part = wgrib_msg.partition(".")
            if sub_part.strip().isdigit():
                return max(0, int(sub_part.strip()) - 1)
    return 0


def _rs_probe_prefix_needed_bytes(
    prefix_bytes: bytes | bytearray | memoryview, sub_index: int = 0
) -> int | None:
    fn: Any = _gribx_rs.probe_prefix_needed_bytes
    if sub_index > 0:
        return fn(prefix_bytes, sub_index=sub_index)
    return fn(prefix_bytes)


def _rs_inspect_grib_prefix(
    prefix_bytes: bytes | bytearray | memoryview,
    *,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
    include_coords: bool = True,
    has_jump_info: bool = False,
    sub_index: int = 0,
) -> dict[str, Any]:
    fn: Any = _gribx_rs.inspect_grib_prefix
    if sub_index > 0:
        return fn(
            prefix_bytes,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
            include_coords=include_coords,
            has_jump_info=has_jump_info,
            sub_index=sub_index,
        )
    return fn(
        prefix_bytes,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        include_coords=include_coords,
        has_jump_info=has_jump_info,
    )


def _rs_plan_prefix_byte_ranges(
    prefix_bytes: bytes | bytearray | memoryview,
    ranges: Any,
    *,
    apply_alternative_row_scan: bool = False,
    jump_info: Any = None,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    sub_index: int = 0,
) -> list[dict[str, Any]] | None:
    fn: Any = _gribx_rs.plan_prefix_byte_ranges
    if sub_index > 0:
        return fn(
            prefix_bytes,
            ranges,
            apply_alternative_row_scan=apply_alternative_row_scan,
            jump_info=jump_info,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=max_chunk_bytes,
            sub_index=sub_index,
        )
    return fn(
        prefix_bytes,
        ranges,
        apply_alternative_row_scan=apply_alternative_row_scan,
        jump_info=jump_info,
        max_gap_bytes=max_gap_bytes,
        max_chunk_bytes=max_chunk_bytes,
    )


def _rs_decode_sliced_payload(
    prefix_bytes: bytes | bytearray | memoryview,
    slices: Any,
    ranges: Any,
    *,
    dtype: str = "float64",
    missing_value: float = float("nan"),
    apply_alternative_row_scan: bool = False,
    jump_info: Any = None,
    sub_index: int = 0,
) -> Any:
    fn: Any = _gribx_rs.decode_sliced_payload
    if sub_index > 0:
        return fn(
            prefix_bytes,
            slices,
            ranges,
            dtype=dtype,
            missing_value=missing_value,
            apply_alternative_row_scan=apply_alternative_row_scan,
            jump_info=jump_info,
            sub_index=sub_index,
        )
    return fn(
        prefix_bytes,
        slices,
        ranges,
        dtype=dtype,
        missing_value=missing_value,
        apply_alternative_row_scan=apply_alternative_row_scan,
        jump_info=jump_info,
    )


def _resolve_sync_max_concurrency(
    max_concurrency: int | None,
    *,
    has_custom_fetcher: bool,
) -> int:
    if max_concurrency is None:
        return 1 if has_custom_fetcher else _DEFAULT_MAX_CONCURRENCY
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise TypeError(f"max_concurrency must be an integer >= 1 or None, got {max_concurrency!r}")
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency!r}")
    return max_concurrency


def _resolve_manifest_max_concurrency(
    max_concurrency: int | None,
    *,
    has_custom_fetcher: bool,
) -> int:
    if max_concurrency is not None:
        return _resolve_sync_max_concurrency(max_concurrency, has_custom_fetcher=has_custom_fetcher)
    if has_custom_fetcher:
        return 1
    active: Mapping[str, Any] | None = None
    try:
        from .planner import current_resource_budget

        active = current_resource_budget()
    except (ImportError, AttributeError, RuntimeError):
        active = None
    if isinstance(active, Mapping) and active.get("num_workers") is not None:
        return max(1, min(_DEFAULT_MAX_CONCURRENCY, int(active["num_workers"])))
    return _DEFAULT_MAX_CONCURRENCY


def _next_pow2(value: int) -> int:
    n = max(1, int(value))
    return 1 << (n - 1).bit_length()


_PlannerBudgetKey = tuple[tuple[tuple[str, Any], ...] | None, tuple[str | None, ...]]


def _current_budget_cache_key() -> _PlannerBudgetKey:
    active: Mapping[str, Any] | None = None
    try:
        from .planner import current_resource_budget

        active = current_resource_budget()
    except (ImportError, AttributeError, RuntimeError):
        active = None
    active_key = tuple(sorted(active.items())) if active is not None else None
    env_key = tuple(os.environ.get(k) for k in _PLANNER_ENV_KEYS)
    return active_key, env_key


def _known_entry_count(entries: Iterable[Mapping[str, Any]] | None) -> int | None:
    if isinstance(entries, Sized) and not isinstance(entries, (str, bytes, Mapping)):
        return len(entries)
    return None


def _resolve_remote_window(
    max_concurrency: int,
    max_chunk_bytes: int,
    *,
    message_count: int | None = None,
    compressed_bytes_per_message: int = 0,
) -> int:
    conc = max(1, int(max_concurrency))
    if conc <= 1 or (message_count is not None and int(message_count) <= 1):
        return 1
    chunk_b = max(1, int(max_chunk_bytes))
    fallback = max(1, min(conc, 2 if chunk_b >= 512 * 1024 else 4))
    try:
        from .planner import plan_io_budget

        plan = plan_io_budget(
            message_count=max(1, int(message_count)) if message_count is not None else 1,
            compressed_bytes_per_message=max(0, int(compressed_bytes_per_message)),
            max_chunk_bytes=chunk_b,
        )
        planned = int(plan.get("remote_window") or fallback)
        return max(1, min(conc, planned))
    except (ImportError, AttributeError, RuntimeError):
        return fallback


def _resolve_effective_chunk_bytes(max_chunk_bytes: int) -> int:
    chunk_b = max(1, int(max_chunk_bytes))
    try:
        from .planner import current_resource_budget

        active = current_resource_budget()
    except (ImportError, AttributeError, RuntimeError):
        return chunk_b
    if active is None:
        return chunk_b
    wf = active.get("wavefront_bytes")
    if wf is not None:
        return max(1, min(chunk_b, int(wf)))
    mem = active.get("max_mem_bytes")
    if mem is not None:
        try:
            from .planner import plan_io_budget

            plan = plan_io_budget(max_chunk_bytes=chunk_b)
            planned_wf = plan.get("wavefront_bytes")
            if planned_wf is not None:
                return max(1, min(chunk_b, int(planned_wf)))
        except (ImportError, AttributeError, RuntimeError):
            return max(1, min(chunk_b, int(mem)))
    return chunk_b


_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_TRANSPORT_ERRORS = (
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    http.client.RemoteDisconnected,
    http.client.IncompleteRead,
)
_GRIB_SUFFIXES = (".grib2", ".grb2", ".grib", ".grb")


def _is_transient_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ssl.SSLError, socket.gaierror)):
        return False
    if isinstance(exc, _TRANSIENT_TRANSPORT_ERRORS):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, ssl.SSLError, socket.gaierror)):
            return False
        if isinstance(reason, _TRANSIENT_TRANSPORT_ERRORS):
            return True
    cause = getattr(exc, "__cause__", None) or getattr(exc, "os_error", None)
    if isinstance(cause, BaseException) and cause is not exc:
        return _is_transient_transport_error(cause)
    return False


def resolve_remote_url(url: str) -> str:
    """Resolve ``gs://`` and ``s3://`` URIs into direct HTTPS object-storage URLs."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme == "gs":
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        base = f"https://storage.googleapis.com/{bucket}/{key}"
        return f"{base}?{parsed.query}" if parsed.query else base
    if scheme == "s3":
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        base = f"https://{bucket}.s3.amazonaws.com/{key}"
        return f"{base}?{parsed.query}" if parsed.query else base
    return url


def _candidate_index_urls(url: str) -> list[str]:
    parsed = urllib.parse.urlsplit(url)
    query = f"?{parsed.query}" if parsed.query else ""
    base = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    path_lower = parsed.path.lower()
    candidates: list[str] = []
    matched_ext: str | None = None
    for ext in _GRIB_SUFFIXES:
        if path_lower.endswith(ext):
            matched_ext = ext
            break
    if matched_ext is not None:
        stem_path = parsed.path[: -len(matched_ext)]
        stem = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, stem_path, "", ""))
        candidates.extend(
            [
                f"{base}.index{query}",
                f"{stem}.index{query}",
                f"{base}.idx{query}",
                f"{stem}.idx{query}",
            ]
        )
    else:
        candidates.extend([f"{base}.index{query}", f"{base}.idx{query}"])
    return list(dict.fromkeys(candidates))


def parse_index(text: str, total_file_bytes: int | None = None) -> list[dict[str, Any]]:
    """Auto-detect and parse ECMWF NDJSON ``.index`` or NOAA/NCEP wgrib2 ``.idx`` text."""
    entries = _gribx_rs.parse_remote_index(text, total_file_bytes)
    for entry in entries:
        if "sub_index" not in entry:
            entry["sub_index"] = _entry_sub_index(entry)
    return entries


def coalesce_ranges(
    spans: Iterable[Any],
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
) -> list[dict[str, Any]]:
    """Coalesce byte spans ``(id, offset, length)`` / dicts into bounded HTTP Range requests."""
    return _gribx_rs.coalesce_byte_ranges(list(spans), max_gap_bytes, max_chunk_bytes)


def to_virtual_references(
    entries: Iterable[Any],
    specs: Iterable[dict[str, Any]] | None = None,
    *,
    url: str | None = None,
    jump_info: Any = None,
) -> str:
    """Build a Kerchunk v1 / VirtualiZarr JSON document from remote index or chunk-ref entries."""
    specs_list = list(specs) if specs is not None else None
    return _gribx_rs.build_virtual_references_json(entries, specs_list, default_url=url, jump_info=jump_info)


def _effective_timeout(connect_timeout: float, read_timeout: float) -> float:
    return max(1e-3, min(float(connect_timeout), float(read_timeout)))


_ALLOWED_HTTP_SCHEMES = frozenset({"http", "https"})
_HOST_HEADER_SET = frozenset({"host"})
_SENSITIVE_REDIRECT_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-amz-security-token",
        "x-amz-date",
        "x-amz-content-sha256",
    }
)
_PROVIDER_RESIGN_STRIP_HEADERS = _SENSITIVE_REDIRECT_HEADERS | _HOST_HEADER_SET


def _validate_http_url(url: str) -> urllib.parse.SplitResult:
    """Validate that ``url`` uses http/https with a non-empty host and valid port."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_HTTP_SCHEMES or not parsed.netloc or not parsed.hostname:
        raise urllib.error.URLError(
            f"Unsupported URL scheme {parsed.scheme!r}: only http and https are allowed"
        )
    _ = parsed.port
    return parsed


def _url_origin(url: str) -> tuple[str, str, int | None]:
    """Return normalized ``(scheme, hostname, effective_port)`` origin tuple."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        if scheme == "http":
            port = 80
        elif scheme == "https":
            port = 443
    return (scheme, host, port)


def _is_cross_origin_or_downgrade(
    from_origin: tuple[str, str, int | None],
    to_origin: tuple[str, str, int | None],
) -> bool:
    """Return True when redirecting across origins or downgrading https -> http."""
    if from_origin[0] == "https" and to_origin[0] == "http":
        return True
    return from_origin != to_origin


def _strip_headers(headers: MutableMapping[str, str], names_lower: frozenset[str]) -> None:
    """Remove all keys matching ``names_lower`` case-insensitively."""
    for key in [k for k in headers if k.lower() in names_lower]:
        del headers[key]


class _SafeHTTPRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTPRedirectHandler restricted to http/https that strips auth on cross-origin or downgrade."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        try:
            _validate_http_url(newurl)
        except (urllib.error.URLError, ValueError) as exc:
            raise urllib.error.HTTPError(
                newurl,
                code,
                f"{msg} - Redirection to url '{newurl}' is not allowed",
                headers,
                fp,
            ) from exc

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None

        orig_origin = _url_origin(req.full_url)
        new_origin = _url_origin(newurl)
        if orig_origin != new_origin:
            _strip_headers(new_req.headers, _HOST_HEADER_SET)
            _strip_headers(new_req.unredirected_hdrs, _HOST_HEADER_SET)

        state = getattr(req, "_gribx_redirect_state", None)
        was_suppressed = bool(getattr(req, "_gribx_auth_suppressed", False)) or bool(
            isinstance(state, dict) and state.get("auth_suppressed")
        )
        suppressed = was_suppressed or _is_cross_origin_or_downgrade(orig_origin, new_origin)
        if isinstance(state, dict):
            state["auth_suppressed"] = suppressed
            if suppressed:
                state["header_provider"] = None
            new_req._gribx_redirect_state = state  # type: ignore[attr-defined]
        new_req._gribx_auth_suppressed = suppressed  # type: ignore[attr-defined]

        if suppressed:
            _strip_headers(new_req.headers, _SENSITIVE_REDIRECT_HEADERS)
            _strip_headers(new_req.unredirected_hdrs, _SENSITIVE_REDIRECT_HEADERS)
        elif isinstance(state, dict) and state.get("header_provider") is not None:
            provider = state["header_provider"]
            _strip_headers(new_req.headers, _PROVIDER_RESIGN_STRIP_HEADERS)
            _strip_headers(new_req.unredirected_hdrs, _PROVIDER_RESIGN_STRIP_HEADERS)
            base_hdrs = {k: v for k, v in new_req.headers.items()}
            signed = provider(new_req.get_method(), newurl, base_hdrs)
            for k, v in signed.items():
                new_req.add_header(str(k), str(v))
        return new_req


def _build_opener(allow_env_proxy: bool) -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.ProxyHandler() if allow_env_proxy else urllib.request.ProxyHandler({}),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        _SafeHTTPRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
    ]
    if hasattr(http.client, "HTTPSConnection"):
        handlers.append(urllib.request.HTTPSHandler())
    for handler in handlers:
        opener.add_handler(handler)
    return opener


def _rewrite_s3_region_redirect(
    url: str,
    status: int,
    headers: Mapping[str, str],
) -> str | None:
    if status != 301:
        return None
    if headers.get("location"):
        return None
    region = (headers.get("x-amz-bucket-region") or "").strip()
    if not region or not all(ch.isascii() and (ch.isalnum() or ch == "-") for ch in region):
        return None
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    suffix = ".s3.amazonaws.com"
    if not host.lower().endswith(suffix) or len(host) <= len(suffix):
        return None
    bucket = host[: -len(suffix)]
    new_netloc = f"{bucket}.s3.{region}.amazonaws.com"
    if parsed.port is not None:
        new_netloc = f"{new_netloc}:{parsed.port}"
    return urllib.parse.urlunsplit(("https", new_netloc, parsed.path, parsed.query, ""))


def _extract_total_bytes_from_headers(
    status: int,
    headers: Mapping[str, str],
    body_len: int | None = None,
) -> int | None:
    if status == 206:
        cr = headers.get("content-range", "")
        if "/" in cr:
            tail = cr.rsplit("/", 1)[1].strip()
            if tail.isdigit():
                return int(tail)
        return None
    if status == 200:
        cl = headers.get("content-length")
        if cl is not None:
            cl_str = str(cl).strip()
            if cl_str.isdigit():
                return int(cl_str)
        if body_len is not None:
            return int(body_len)
    return None


def _compute_retry_delay(
    attempt: int,
    retry_backoff: float,
    headers: Mapping[str, str] | None = None,
) -> float:
    base = max(0.0, float(retry_backoff)) * (2**attempt)
    jitter = random.uniform(0.0, 0.25 * base) if base > 0.0 else 0.0
    delay = min(_RETRY_AFTER_CAP_SECONDS, base + jitter)
    if headers:
        ra = headers.get("retry-after")
        if ra is None:
            for k, v in headers.items():
                if str(k).lower() == "retry-after":
                    ra = v
                    break
        if ra is not None:
            try:
                ra_val = float(str(ra).strip())
            except ValueError:
                ra_val = -1.0
            if ra_val >= 0.0:
                delay = min(_RETRY_AFTER_CAP_SECONDS, max(delay, ra_val))
    return max(0.0, min(_RETRY_AFTER_CAP_SECONDS, delay))


def _extract_http_error_info(exc: BaseException) -> tuple[int | None, dict[str, str]]:
    status = getattr(exc, "code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    raw_headers = getattr(exc, "headers", None)
    resp = getattr(exc, "response", None)
    if resp is not None:
        if status is None:
            status = getattr(resp, "status_code", None)
        if raw_headers is None:
            raw_headers = getattr(resp, "headers", None)
    hdrs: dict[str, str] = {}
    if raw_headers is not None:
        try:
            hdrs = {str(k).lower(): str(v) for k, v in raw_headers.items()}
        except Exception:
            hdrs = {}
    return (int(status) if status is not None else None), hdrs


def _host_port_from_split(parsed: urllib.parse.SplitResult) -> str:
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    return f"{host}:{port}" if port is not None else host


class _HttpKeepAliveClient:
    """Lightweight persistent HTTP/HTTPS connection pool for direct zero-proxy Range pulls."""

    def __init__(
        self,
        timeout: float,
        allow_env_proxy: bool,
        header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
        *,
        redirect_hosts: dict[str, str] | None = None,
        redirect_lock: threading.Lock | None = None,
    ) -> None:
        self.timeout = timeout
        self.allow_env_proxy = allow_env_proxy
        self._header_provider = header_provider
        self._conns: dict[tuple[str, str], http.client.HTTPConnection] = {}
        self._conns_lock = threading.Lock()
        self._closed = False
        self._opener: urllib.request.OpenerDirector | None = None
        self._redirect_hosts: dict[str, str] = redirect_hosts if redirect_hosts is not None else {}
        self._redirect_lock = redirect_lock

    def _drop_conn(self, key: tuple[str, str], conn: http.client.HTTPConnection) -> None:
        with self._conns_lock:
            if self._conns.get(key) is conn:
                self._conns.pop(key, None)
        try:
            conn.close()
        except Exception:
            pass

    def _apply_cached_redirect(self, url: str) -> str:
        parsed = urllib.parse.urlsplit(url)
        host_port = _host_port_from_split(parsed)
        if self._redirect_lock is not None:
            with self._redirect_lock:
                new_netloc = self._redirect_hosts.get(host_port)
        else:
            new_netloc = self._redirect_hosts.get(host_port)
        if new_netloc:
            return urllib.parse.urlunsplit(("https", new_netloc, parsed.path, parsed.query, ""))
        return url

    def _remember_redirect(self, orig_url: str, rewritten_url: str) -> None:
        orig_host_port = _host_port_from_split(urllib.parse.urlsplit(orig_url))
        new_host_port = _host_port_from_split(urllib.parse.urlsplit(rewritten_url))
        if orig_host_port and new_host_port:
            if self._redirect_lock is not None:
                with self._redirect_lock:
                    self._redirect_hosts[orig_host_port] = new_host_port
            else:
                self._redirect_hosts[orig_host_port] = new_host_port

    def fetch(
        self,
        url: str,
        byte_range: tuple[int, int] | None,
        *,
        method: str = "GET",
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    ) -> tuple[bytes, dict[str, str]]:
        body, _, resp_headers = self.fetch_with_meta(
            url,
            byte_range,
            method=method,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        return body, resp_headers

    def fetch_with_meta(
        self,
        url: str,
        byte_range: tuple[int, int] | None,
        *,
        method: str = "GET",
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    ) -> tuple[bytes, int, dict[str, str]]:
        current_url = self._apply_cached_redirect(resolve_remote_url(url))
        _validate_http_url(current_url)
        current_origin = _url_origin(current_url)
        auth_suppressed = False
        retries = max(0, int(max_retries))
        s3_redirected = False
        redirect_count = 0
        attempt = 0

        while True:
            use_opener = self.allow_env_proxy
            if not use_opener:
                parsed = _validate_http_url(current_url)
                scheme = parsed.scheme.lower()
                path = parsed.path or "/"
                if parsed.query:
                    path = f"{path}?{parsed.query}"
                headers: dict[str, str] = {"Connection": "keep-alive"}
                if byte_range is not None:
                    headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
                if not auth_suppressed and self._header_provider is not None:
                    signed = self._header_provider(method, current_url, headers)
                    headers.update({str(k): str(v) for k, v in signed.items()})
                if auth_suppressed:
                    _strip_headers(headers, _SENSITIVE_REDIRECT_HEADERS)
                host_port = _host_port_from_split(parsed)
                key = (scheme, host_port)
                for sock_try in range(2):
                    with self._conns_lock:
                        if self._closed:
                            raise RuntimeError("HTTP keep-alive client is closed")
                        conn = self._conns.get(key)
                        reused_conn = conn is not None
                        if conn is None:
                            cls = (
                                http.client.HTTPSConnection
                                if scheme == "https"
                                else http.client.HTTPConnection
                            )
                            conn = cls(host_port, timeout=self.timeout)
                            self._conns[key] = conn
                    try:
                        conn.request(method, path, headers=headers)
                        resp = conn.getresponse()
                        status = resp.status
                        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                        body = b"" if method == "HEAD" else resp.read()
                        if resp.will_close:
                            self._drop_conn(key, conn)

                        if status == 301 and not s3_redirected:
                            rewritten = _rewrite_s3_region_redirect(current_url, status, resp_headers)
                            if rewritten is not None:
                                self._remember_redirect(current_url, rewritten)
                                current_url = rewritten
                                current_origin = _url_origin(current_url)
                                s3_redirected = True
                                break
                        if 300 <= status < 400:
                            if status == 304:
                                if byte_range is not None and body:
                                    body = body[byte_range[0] : byte_range[1] + 1]
                                return body, status, resp_headers
                            location = resp_headers.get("location")
                            if status in (301, 302, 303, 307, 308) and location:
                                redirect_count += 1
                                if redirect_count > urllib.request.HTTPRedirectHandler.max_redirections:
                                    raise urllib.error.HTTPError(
                                        current_url,
                                        status,
                                        resp.reason,
                                        resp.headers,
                                        io.BytesIO(body),
                                    )
                                next_url = urllib.parse.urljoin(current_url, location.strip())
                                try:
                                    _validate_http_url(next_url)
                                except (urllib.error.URLError, ValueError) as exc:
                                    raise urllib.error.HTTPError(
                                        next_url,
                                        status,
                                        f"{resp.reason} - Redirection to url {next_url!r} is not allowed",
                                        resp.headers,
                                        io.BytesIO(body),
                                    ) from exc
                                next_origin = _url_origin(next_url)
                                if _is_cross_origin_or_downgrade(current_origin, next_origin):
                                    auth_suppressed = True
                                current_origin = next_origin
                                current_url = next_url
                                if status == 303:
                                    method = "GET"
                                break
                            raise urllib.error.HTTPError(
                                current_url, status, resp.reason, resp.headers, io.BytesIO(body)
                            )
                        if status in _TRANSIENT_HTTP_STATUSES:
                            if attempt < retries:
                                delay = _compute_retry_delay(attempt, retry_backoff, resp_headers)
                                if delay > 0.0:
                                    time.sleep(delay)
                                attempt += 1
                                break
                            raise urllib.error.HTTPError(
                                current_url, status, resp.reason, resp.headers, io.BytesIO(body)
                            )
                        if status >= 400:
                            raise urllib.error.HTTPError(
                                current_url, status, resp.reason, resp.headers, io.BytesIO(body)
                            )
                        if status == 200 and "content-length" not in resp_headers and body:
                            resp_headers["content-length"] = str(len(body))
                        if byte_range is not None and status == 200 and body:
                            body = body[byte_range[0] : byte_range[1] + 1]
                        return body, status, resp_headers
                    except urllib.error.HTTPError:
                        raise
                    except TimeoutError:
                        self._drop_conn(key, conn)
                        raise
                    except (http.client.HTTPException, OSError) as exc:
                        self._drop_conn(key, conn)
                        if isinstance(exc, socket.gaierror):
                            raise
                        if isinstance(exc, ssl.SSLError):
                            if isinstance(exc, ssl.SSLEOFError) and reused_conn and sock_try == 0:
                                continue
                            raise
                        if sock_try == 1:
                            if _is_transient_transport_error(exc) and attempt < retries:
                                delay = _compute_retry_delay(attempt, retry_backoff)
                                if delay > 0.0:
                                    time.sleep(delay)
                                attempt += 1
                                break
                            raise
                if not use_opener:
                    continue

            if self._opener is None:
                self._opener = _build_opener(self.allow_env_proxy)
            headers_fb: dict[str, str] = {}
            if byte_range is not None:
                headers_fb["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
            if not auth_suppressed and self._header_provider is not None:
                signed_fb = self._header_provider(method, current_url, headers_fb)
                headers_fb.update({str(k): str(v) for k, v in signed_fb.items()})
            if auth_suppressed:
                _strip_headers(headers_fb, _SENSITIVE_REDIRECT_HEADERS)
            redirect_state: dict[str, Any] = {
                "auth_suppressed": auth_suppressed,
                "header_provider": None if auth_suppressed else self._header_provider,
            }
            req = urllib.request.Request(current_url, headers=headers_fb, method=method)
            req._gribx_redirect_state = redirect_state  # type: ignore[attr-defined]
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
                    body = b"" if method == "HEAD" else resp.read()
                if status == 200 and "content-length" not in resp_headers and body:
                    resp_headers["content-length"] = str(len(body))
                if byte_range is not None and status == 200 and body:
                    body = body[byte_range[0] : byte_range[1] + 1]
                return body, status, resp_headers
            except urllib.error.HTTPError as exc:
                auth_suppressed = auth_suppressed or bool(redirect_state.get("auth_suppressed"))
                err_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                if exc.code == 301 and not s3_redirected:
                    rewritten = _rewrite_s3_region_redirect(current_url, 301, err_headers)
                    if rewritten is not None:
                        self._remember_redirect(current_url, rewritten)
                        current_url = rewritten
                        current_origin = _url_origin(current_url)
                        s3_redirected = True
                        continue
                if exc.code in _TRANSIENT_HTTP_STATUSES and attempt < retries:
                    delay = _compute_retry_delay(attempt, retry_backoff, err_headers)
                    if delay > 0.0:
                        time.sleep(delay)
                    attempt += 1
                    continue
                raise
            except TimeoutError:
                raise
            except (http.client.HTTPException, OSError) as exc:
                auth_suppressed = auth_suppressed or bool(redirect_state.get("auth_suppressed"))
                if _is_transient_transport_error(exc) and attempt < retries:
                    delay = _compute_retry_delay(attempt, retry_backoff)
                    if delay > 0.0:
                        time.sleep(delay)
                    attempt += 1
                    continue
                if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
                    raise exc.reason
                raise

    def close(self) -> None:
        with self._conns_lock:
            self._closed = True
            conns = list(self._conns.values())
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


class _ThreadSafeHttpKeepAlivePool:
    """Thread-safe bounded LIFO pool of ``_HttpKeepAliveClient`` instances with shared redirect cache."""

    def __init__(
        self,
        timeout: float,
        allow_env_proxy: bool,
        header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
        *,
        max_size: int | None = None,
    ) -> None:
        self.timeout = timeout
        self.allow_env_proxy = allow_env_proxy
        self.max_size = None if max_size is None else max(1, int(max_size))
        self._header_provider = header_provider
        self._lock = threading.Lock()
        self._idle: list[_HttpKeepAliveClient] = []
        self._active: set[_HttpKeepAliveClient] = set()
        self._redirect_hosts: dict[str, str] = {}
        self._gen = 0
        self._pid = os.getpid()
        self._closed = False

    @property
    def _clients(self) -> list[_HttpKeepAliveClient]:
        with self._lock:
            return [*self._idle, *self._active]

    def _checkout_client(self) -> tuple[_HttpKeepAliveClient, int]:
        with self._lock:
            if self._closed:
                raise RuntimeError("HTTP keep-alive pool is closed")
            cur_pid = os.getpid()
            if cur_pid != self._pid:
                # Discard inherited parent sockets after fork without closing shared TLS state.
                self._idle.clear()
                self._active.clear()
                self._gen += 1
                self._pid = cur_pid
            if self._idle:
                client = self._idle.pop()
            else:
                client = _HttpKeepAliveClient(
                    self.timeout,
                    self.allow_env_proxy,
                    header_provider=self._header_provider,
                    redirect_hosts=self._redirect_hosts,
                    redirect_lock=self._lock,
                )
            self._active.add(client)
            return client, self._gen

    def _checkin_client(self, client: _HttpKeepAliveClient, client_gen: int) -> None:
        close_client = False
        with self._lock:
            self._active.discard(client)
            cur_pid = os.getpid()
            if cur_pid != self._pid:
                self._idle.clear()
                self._active.clear()
                self._gen += 1
                self._pid = cur_pid
                return
            if (
                self._closed
                or client_gen != self._gen
                or (self.max_size is not None and len(self._idle) >= self.max_size)
            ):
                close_client = True
            else:
                self._idle.append(client)
        if close_client:
            client.close()

    def _get_client(self) -> _HttpKeepAliveClient:
        client, _ = self._checkout_client()
        return client

    def fetch(
        self,
        url: str,
        byte_range: tuple[int, int] | None,
        *,
        method: str = "GET",
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
        timeout: float | None = None,
    ) -> tuple[bytes, dict[str, str]]:
        body, _, resp_headers = self.fetch_with_meta(
            url,
            byte_range,
            method=method,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            timeout=timeout,
        )
        return body, resp_headers

    def fetch_with_meta(
        self,
        url: str,
        byte_range: tuple[int, int] | None,
        *,
        method: str = "GET",
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
        timeout: float | None = None,
    ) -> tuple[bytes, int, dict[str, str]]:
        client, client_gen = self._checkout_client()
        try:
            if timeout is None:
                return client.fetch_with_meta(
                    url,
                    byte_range,
                    method=method,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                )
            prev_timeout = client.timeout
            client.timeout = timeout
            try:
                return client.fetch_with_meta(
                    url,
                    byte_range,
                    method=method,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                )
            finally:
                client.timeout = prev_timeout
        finally:
            self._checkin_client(client, client_gen)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._gen += 1
            cur_pid = os.getpid()
            if cur_pid != self._pid:
                self._idle.clear()
                self._active.clear()
                self._pid = cur_pid
                return
            clients = [*self._idle, *self._active]
            self._idle.clear()
            self._active.clear()
        for client in clients:
            client.close()


_MapResT = TypeVar("_MapResT")


def _read_observed_total(state_lock: threading.Lock, observed_total: list[int | None]) -> int | None:
    with state_lock:
        return observed_total[0]


def _map_bounded_sync(
    items: Sequence[Any],
    fn: Callable[[Any], _MapResT],
    max_workers: int,
    *,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> list[_MapResT]:
    """Evaluate ``fn`` over ``items`` in bounded parallel batches while preserving order."""
    if not items:
        return []
    w_size = max(1, int(max_workers))
    if w_size <= 1 or len(items) <= 1:
        return [fn(item) for item in items]

    def _run_batch(pool: concurrent.futures.ThreadPoolExecutor) -> list[_MapResT]:
        results: list[_MapResT] = []
        for start in range(0, len(items), w_size):
            chunk = items[start : start + w_size]
            futures = [pool.submit(fn, item) for item in chunk]
            try:
                for fut in futures:
                    results.append(fut.result())
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
        return results

    if executor is not None:
        return _run_batch(executor)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(w_size, len(items))) as pool:
        return _run_batch(pool)


def _fetch_coalesced_sync(
    coalesced: Sequence[Mapping[str, Any]],
    fetch_range: Callable[[tuple[int, int]], bytes],
    window: int,
    *,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> list[bytes]:
    """Fetch coalesced byte ranges in bounded parallel windows while preserving input order."""
    return _map_bounded_sync(
        coalesced,
        lambda cr: fetch_range((int(cr["start"]), int(cr["end_inclusive"]))),
        window,
        executor=executor,
    )


def _maybe_apply_s3_redirect(
    current_url: str,
    status: int | None,
    headers: Mapping[str, str],
    s3_redirected: bool,
    redirect_cache: dict[str, str] | None,
) -> str | None:
    if s3_redirected or status != 301:
        return None
    rewritten = _rewrite_s3_region_redirect(current_url, 301, headers)
    if rewritten is None:
        return None
    if redirect_cache is not None:
        orig_netloc = urllib.parse.urlsplit(current_url).netloc
        new_netloc = urllib.parse.urlsplit(rewritten).netloc
        if orig_netloc and new_netloc:
            redirect_cache[orig_netloc] = new_netloc
    return rewritten


def _fetch_http_sync_with_meta(
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    method: str = "GET",
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    redirect_cache: dict[str, str] | None = None,
) -> tuple[bytes, int, dict[str, str]]:
    current_url = resolve_remote_url(url)
    if redirect_cache:
        parsed = urllib.parse.urlsplit(current_url)
        new_netloc = redirect_cache.get(parsed.netloc)
        if new_netloc:
            current_url = urllib.parse.urlunsplit(("https", new_netloc, parsed.path, parsed.query, ""))
    _validate_http_url(current_url)
    timeout = _effective_timeout(connect_timeout, read_timeout)
    headers: dict[str, str] = {}
    if byte_range is not None:
        start, end_inclusive = byte_range
        headers["Range"] = f"bytes={start}-{end_inclusive}"
    opener = _build_opener(allow_env_proxy)
    retries = max(0, int(max_retries))
    s3_redirected = False
    attempt = 0

    while True:
        req = urllib.request.Request(current_url, headers=headers, method=method)
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                resp_headers = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
                body = b"" if method == "HEAD" else resp.read()
            if status == 200 and "content-length" not in resp_headers and body:
                resp_headers["content-length"] = str(len(body))
            if byte_range is not None and status == 200 and body:
                start, end_inclusive = byte_range
                body = body[start : end_inclusive + 1]
            return body, status, resp_headers
        except TimeoutError:
            raise
        except urllib.error.HTTPError as exc:
            err_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            rewritten = _maybe_apply_s3_redirect(
                current_url, exc.code, err_headers, s3_redirected, redirect_cache
            )
            if rewritten is not None:
                current_url = rewritten
                s3_redirected = True
                continue
            if exc.code in _TRANSIENT_HTTP_STATUSES and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff, err_headers)
                if delay > 0.0:
                    time.sleep(delay)
                attempt += 1
                continue
            raise
        except (http.client.HTTPException, OSError) as exc:
            if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
                raise exc.reason
            if _is_transient_transport_error(exc) and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff)
                if delay > 0.0:
                    time.sleep(delay)
                attempt += 1
                continue
            raise


def _fetch_http_sync(
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    method: str = "GET",
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
) -> tuple[bytes, dict[str, str]]:
    body, _, resp_headers = _fetch_http_sync_with_meta(
        url,
        byte_range,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        allow_env_proxy=allow_env_proxy,
        method=method,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    )
    return body, resp_headers


def _probe_content_length_sync(
    url: str,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    fetcher: Callable[..., Any] | None = None,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
) -> int | None:
    if fetcher is not None:
        return None
    try:
        _, status, hdrs = _fetch_http_sync_with_meta(
            url,
            None,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            method="HEAD",
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        total = _extract_total_bytes_from_headers(status, hdrs)
        if total is not None:
            return total
    except Exception:
        pass
    try:
        _, status, hdrs = _fetch_http_sync_with_meta(
            url,
            (0, 0),
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            method="GET",
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        return _extract_total_bytes_from_headers(status, hdrs)
    except Exception:
        pass
    return None


_FETCHER_SPEC_CACHE: dict[Any, tuple[bool, bool, bool, bool, int]] = {}


def _analyze_fetcher(fetcher: Any) -> tuple[bool, bool, bool, bool, int]:
    try:
        cached = _FETCHER_SPEC_CACHE.get(fetcher)
        if cached is not None:
            return cached
        hashable = True
    except TypeError:
        hashable = False

    params = inspect.signature(fetcher).parameters
    has_headers = "headers" in params
    has_timeout = "timeout" in params
    has_byte_range = "byte_range" in params
    has_range_header = "range_header" in params
    pos_count = sum(
        1
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    spec = (has_headers, has_timeout, has_byte_range, has_range_header, pos_count)
    if hashable:
        if len(_FETCHER_SPEC_CACHE) >= 256:
            _FETCHER_SPEC_CACHE.clear()
        _FETCHER_SPEC_CACHE[fetcher] = spec
    return spec


def _invoke_sync_fetcher(
    fetcher: Callable[..., Any],
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
) -> bytes:
    resolved = resolve_remote_url(url)
    has_headers, has_timeout, has_byte_range, has_range_header, pos_count = _analyze_fetcher(fetcher)
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range is not None else None
    kwargs: dict[str, Any] = {}
    if has_headers:
        kwargs["headers"] = headers
    if has_timeout:
        kwargs["timeout"] = _effective_timeout(connect_timeout, read_timeout)
    if has_byte_range:
        kwargs["byte_range"] = byte_range
        return bytes(fetcher(resolved, **kwargs))
    if has_range_header:
        kwargs["range_header"] = headers["Range"] if headers else None
        return bytes(fetcher(resolved, **kwargs))
    if has_headers:
        return bytes(fetcher(resolved, **kwargs))

    if pos_count >= 3:
        if byte_range is None:
            return bytes(fetcher(resolved, None, None, **kwargs))
        return bytes(fetcher(resolved, byte_range[0], byte_range[1], **kwargs))
    if pos_count == 2:
        return bytes(fetcher(resolved, byte_range, **kwargs))
    if byte_range is not None:
        raise TypeError("custom fetcher must accept a byte_range/headers/start+end argument for Range pulls")
    return bytes(fetcher(resolved, **kwargs))


async def _invoke_async_fetcher(
    fetcher: Callable[..., Any],
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
) -> bytes:
    if inspect.iscoroutinefunction(fetcher):
        resolved = resolve_remote_url(url)
        has_headers, has_timeout, has_byte_range, has_range_header, pos_count = _analyze_fetcher(fetcher)
        headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range is not None else None
        kwargs: dict[str, Any] = {}
        if has_headers:
            kwargs["headers"] = headers
        if has_timeout:
            kwargs["timeout"] = _effective_timeout(connect_timeout, read_timeout)
        if has_byte_range:
            kwargs["byte_range"] = byte_range
            res = await fetcher(resolved, **kwargs)
            return bytes(res)
        if has_range_header:
            kwargs["range_header"] = headers["Range"] if headers else None
            res = await fetcher(resolved, **kwargs)
            return bytes(res)
        if has_headers:
            res = await fetcher(resolved, **kwargs)
            return bytes(res)
        if pos_count >= 3:
            res = await (
                fetcher(resolved, None, None, **kwargs)
                if byte_range is None
                else fetcher(resolved, byte_range[0], byte_range[1], **kwargs)
            )
            return bytes(res)
        if pos_count == 2:
            res = await fetcher(resolved, byte_range, **kwargs)
            return bytes(res)
        res = await fetcher(resolved, **kwargs)
        return bytes(res)

    res_or_coro = await asyncio.to_thread(
        _invoke_sync_fetcher,
        fetcher,
        url,
        byte_range,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
    )
    if inspect.isawaitable(res_or_coro):
        return bytes(await res_or_coro)
    return bytes(res_or_coro)


def _invoke_sync_fetcher_with_retry(
    fetcher: Callable[..., Any],
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
) -> bytes:
    retries = max(0, int(max_retries))
    for attempt in range(retries + 1):
        try:
            return _invoke_sync_fetcher(
                fetcher,
                url,
                byte_range,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            )
        except TimeoutError:
            raise
        except Exception as exc:
            status, hdrs = _extract_http_error_info(exc)
            if status in _TRANSIENT_HTTP_STATUSES and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff, hdrs)
                if delay > 0.0:
                    time.sleep(delay)
                continue
            raise
    raise RuntimeError("unreachable")


async def _invoke_async_fetcher_with_retry(
    fetcher: Callable[..., Any],
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
    req_timeout: float,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
) -> bytes:
    retries = max(0, int(max_retries))
    for attempt in range(retries + 1):
        try:
            return await asyncio.wait_for(
                _invoke_async_fetcher(
                    fetcher,
                    url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                ),
                timeout=req_timeout,
            )
        except (TimeoutError, asyncio.TimeoutError):
            raise
        except Exception as exc:
            status, hdrs = _extract_http_error_info(exc)
            if status in _TRANSIENT_HTTP_STATUSES and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff, hdrs)
                if delay > 0.0:
                    await asyncio.sleep(delay)
                continue
            raise
    raise RuntimeError("unreachable")


async def _consume_async_session_response(
    resp: Any,
    byte_range: tuple[int, int] | None,
    method: str,
) -> tuple[bytes, int, dict[str, str], Any]:
    status_raw = getattr(resp, "status", None)
    if status_raw is None:
        status_raw = getattr(resp, "status_code", None)
    status = 200 if status_raw is None else int(status_raw)
    raw_hdrs = getattr(resp, "headers", None)
    resp_headers = {str(k).lower(): str(v) for k, v in raw_hdrs.items()} if raw_hdrs else {}
    if status == 301 or status in _TRANSIENT_HTTP_STATUSES:
        return b"", status, resp_headers, resp
    resp.raise_for_status()
    if method == "HEAD":
        data = b""
    elif callable(getattr(resp, "read", None)):
        maybe_bytes = resp.read()
        data = bytes(await maybe_bytes) if inspect.isawaitable(maybe_bytes) else bytes(maybe_bytes)
    elif callable(getattr(resp, "aread", None)):
        data = bytes(await resp.aread())
    elif hasattr(resp, "content"):
        data = bytes(resp.content)
    else:
        raise TypeError("session response must implement read(), aread(), or content")
    if status == 200 and "content-length" not in resp_headers and data:
        resp_headers["content-length"] = str(len(data))
    if byte_range is not None and status == 200 and data:
        data = data[byte_range[0] : byte_range[1] + 1]
    return data, status, resp_headers, resp


async def _fetch_session_async_with_meta(
    session: Any,
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    req_timeout: float,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    redirect_cache: dict[str, str] | None = None,
    method: str = "GET",
) -> tuple[bytes, int, dict[str, str]]:
    current_url = resolve_remote_url(url)
    if redirect_cache:
        parsed = urllib.parse.urlsplit(current_url)
        new_netloc = redirect_cache.get(parsed.netloc)
        if new_netloc:
            current_url = urllib.parse.urlunsplit(("https", new_netloc, parsed.path, parsed.query, ""))
    _validate_http_url(current_url)
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range is not None else {}
    retries = max(0, int(max_retries))
    s3_redirected = False

    async def _single_req(target: str) -> tuple[bytes, int, dict[str, str], Any]:
        req_fn: Any = getattr(session, "head", None) if method == "HEAD" else getattr(session, "get")
        if method == "HEAD" and not callable(req_fn):
            req_fn = getattr(session, "get")
        req_obj = req_fn(target, headers=headers)
        if hasattr(req_obj, "__aenter__"):
            async with req_obj as resp:
                return await _consume_async_session_response(resp, byte_range, method)
        if inspect.isawaitable(req_obj):
            resp = await req_obj
            try:
                return await _consume_async_session_response(resp, byte_range, method)
            finally:
                aclose = getattr(resp, "aclose", None)
                if callable(aclose):
                    maybe_close = aclose()
                    if inspect.isawaitable(maybe_close):
                        await maybe_close
        raise TypeError("session.get() must return an async context manager or awaitable response")

    attempt = 0
    while True:
        try:
            data, status, resp_headers, resp_obj = await asyncio.wait_for(
                _single_req(current_url), timeout=req_timeout
            )
        except (TimeoutError, asyncio.TimeoutError):
            raise
        except Exception as exc:
            status_err, hdrs_err = _extract_http_error_info(exc)
            rewritten = _maybe_apply_s3_redirect(
                current_url, status_err, hdrs_err, s3_redirected, redirect_cache
            )
            if rewritten is not None:
                current_url = rewritten
                s3_redirected = True
                continue
            if status_err in _TRANSIENT_HTTP_STATUSES and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff, hdrs_err)
                if delay > 0.0:
                    await asyncio.sleep(delay)
                attempt += 1
                continue
            if _is_transient_transport_error(exc) and attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff)
                if delay > 0.0:
                    await asyncio.sleep(delay)
                attempt += 1
                continue
            raise

        if status == 301:
            rewritten = _maybe_apply_s3_redirect(
                current_url, 301, resp_headers, s3_redirected, redirect_cache
            )
            if rewritten is not None:
                current_url = rewritten
                s3_redirected = True
                continue
            resp_obj.raise_for_status()
        if status in _TRANSIENT_HTTP_STATUSES:
            if attempt < retries:
                delay = _compute_retry_delay(attempt, retry_backoff, resp_headers)
                if delay > 0.0:
                    await asyncio.sleep(delay)
                attempt += 1
                continue
            resp_obj.raise_for_status()
        return data, status, resp_headers


def _normalize_date_token(val: Any) -> str | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return f"{val:08d}" if val >= 0 else str(val)
    s = str(val).strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        s = f"{s[:4]}{s[5:7]}{s[8:10]}"
    return s


def _compile_entry_matcher(
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
) -> Callable[[Mapping[str, Any]], bool]:
    if filter_by_keys is None:
        return lambda _entry: True
    if callable(filter_by_keys):
        return filter_by_keys
    if not filter_by_keys:
        return lambda _entry: True
    from .filter import _compile_mars_matcher

    checks: list[Callable[[Mapping[str, Any], Mapping[str, Any]], bool]] = []
    for key, raw_target in filter_by_keys.items():
        is_pred_callable = callable(raw_target)
        pred = raw_target if is_pred_callable else _compile_mars_matcher(key, raw_target)
        if key in ("shortName", "short_name", "param"):

            def _chk_param(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _pred: Any = pred,
                _is_cb: bool = is_pred_callable,
            ) -> bool:
                sn = entry.get("short_name") or attrs.get("param") or attrs.get("shortName")
                pid = entry.get("param_id")
                if _is_cb:
                    return (sn is not None and bool(_pred(sn))) or (
                        sn is None and pid is not None and bool(_pred(int(pid)))
                    )
                return bool(_pred(sn) or (pid is not None and _pred(int(pid))))

            checks.append(_chk_param)
        elif key in ("paramId", "param_id"):

            def _chk_pid(entry: Mapping[str, Any], attrs: Mapping[str, Any], _pred: Any = pred) -> bool:
                val = entry.get("param_id")
                if val is None:
                    val = attrs.get("paramId")
                return val is not None and bool(_pred(int(val)))

            checks.append(_chk_pid)
        elif key in ("typeOfLevel", "type_of_level", "levtype"):

            def _chk_tol(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _pred: Any = pred,
                _is_cb: bool = is_pred_callable,
            ) -> bool:
                val = entry.get("type_of_level") or attrs.get("levtype") or attrs.get("typeOfLevel")
                if _is_cb:
                    return val is not None and bool(_pred(val))
                return bool(_pred(val))

            checks.append(_chk_tol)
        elif key in ("level", "levelist"):

            def _chk_lvl(entry: Mapping[str, Any], attrs: Mapping[str, Any], _pred: Any = pred) -> bool:
                val = entry.get("level")
                if val is None:
                    val = attrs.get("levelist") if attrs.get("levelist") is not None else attrs.get("level")
                return val is not None and bool(_pred(float(val)))

            checks.append(_chk_lvl)
        elif key in ("dataDate", "date"):
            raw_choices = (
                list(raw_target)
                if (not is_pred_callable and isinstance(raw_target, (list, tuple, set)))
                else ([] if is_pred_callable else [raw_target])
            )
            norm_date_choices = {tok for c in raw_choices if (tok := _normalize_date_token(c)) is not None}

            def _chk_date(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _pred: Any = pred,
                _is_cb: bool = is_pred_callable,
                _norm_choices: set[str] = norm_date_choices,
            ) -> bool:
                val = entry.get("date")
                if val is None:
                    val = attrs.get("dataDate") if attrs.get("dataDate") is not None else attrs.get("date")
                if val is None:
                    return False
                if _is_cb:
                    return bool(_pred(val))
                norm_val = _normalize_date_token(val)
                if norm_val is not None and norm_val in _norm_choices:
                    return True
                if bool(_pred(val)):
                    return True
                if norm_val is not None:
                    if bool(_pred(norm_val)):
                        return True
                    if norm_val.isdigit() and bool(_pred(int(norm_val))):
                        return True
                return False

            checks.append(_chk_date)
        elif key in ("dataTime", "time"):
            choices = (
                list(raw_target)
                if (not is_pred_callable and isinstance(raw_target, (list, tuple, set)))
                else ([] if is_pred_callable else [raw_target])
            )
            norm_choices = {str(c).zfill(4) if str(c).isdigit() else str(c) for c in choices}

            def _chk_time(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _pred: Any = pred,
                _is_cb: bool = is_pred_callable,
                _norm_choices: set[str] = norm_choices,
            ) -> bool:
                val = entry.get("time")
                if val is None:
                    val = attrs.get("dataTime") if attrs.get("dataTime") is not None else attrs.get("time")
                if val is None:
                    return False
                if _is_cb:
                    return bool(_pred(val))
                norm_val = str(val).zfill(4) if str(val).isdigit() else str(val)
                return (
                    norm_val in _norm_choices
                    or bool(_pred(val))
                    or (str(val).isdigit() and bool(_pred(int(val))))
                )

            checks.append(_chk_time)
        elif key in ("step", "endStep", "startStep", "stepRange"):

            def _chk_step(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _key: str = key,
                _pred: Any = pred,
                _is_cb: bool = is_pred_callable,
            ) -> bool:
                val = attrs.get("stepRange") if _key == "stepRange" else None
                if val is None:
                    val = entry.get("step")
                if val is None:
                    val = attrs.get(_key) or attrs.get("stepRange") or attrs.get("endStep")
                if val is None:
                    return False
                if _is_cb:
                    return bool(_pred(val))
                return bool(_pred(val)) or (isinstance(val, str) and val.isdigit() and bool(_pred(int(val))))

            checks.append(_chk_step)
        elif key == "number":

            def _chk_num(entry: Mapping[str, Any], attrs: Mapping[str, Any], _pred: Any = pred) -> bool:
                val = entry.get("number")
                if val is None:
                    val = attrs.get("number")
                return val is not None and bool(_pred(int(val)))

            checks.append(_chk_num)
        else:

            def _chk_attr(
                entry: Mapping[str, Any],
                attrs: Mapping[str, Any],
                _key: str = key,
                _pred: Any = pred,
            ) -> bool:
                val = attrs.get(_key)
                if val is None:
                    val = entry.get(_key)
                return val is not None and bool(_pred(val))

            checks.append(_chk_attr)

    checks_tuple = tuple(checks)

    def _matches(entry: Mapping[str, Any]) -> bool:
        attrs = entry.get("attrs", {})
        for chk in checks_tuple:
            if not chk(entry, attrs):
                return False
        return True

    return _matches


def _normalize_lon_range(lon_arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return boolean mask of ``lon_arr`` points inside ``[lo, hi]`` modulo 360 degrees."""
    import numpy as np

    lo_m = lo % 360.0
    hi_m = hi % 360.0
    arr_m = np.mod(lon_arr, 360.0)
    if abs(hi - lo) >= 360.0 - 1e-12:
        return np.ones(lon_arr.shape, dtype=bool)
    if lo_m <= hi_m:
        return (arr_m >= lo_m - 1e-9) & (arr_m <= hi_m + 1e-9)
    return (arr_m >= lo_m - 1e-9) | (arr_m <= hi_m + 1e-9)


def _is_coord_selector(sel: Any, axis_size: int | None) -> bool:
    if sel is None:
        return False
    if isinstance(sel, tuple):
        return True
    if isinstance(sel, slice):
        if sel.step is not None:
            return False
        if isinstance(sel.start, float) or isinstance(sel.stop, float):
            return True
        if sel.start is not None and sel.stop is not None and sel.start < 0 and sel.stop > 0:
            return True
        if axis_size is None:
            return True
        return False
    return False


def _slice_bounds(sel: Any) -> tuple[float, float]:
    if isinstance(sel, tuple):
        if len(sel) != 2:
            raise ValueError(f"coordinate bounds tuple must have length 2, got {sel!r}")
        a, b = float(sel[0]), float(sel[1])
        return (min(a, b), max(a, b))
    if isinstance(sel, slice):
        a = -90.0 if sel.start is None else float(sel.start)
        b = 90.0 if sel.stop is None else float(sel.stop)
        return (min(a, b), max(a, b))
    raise TypeError(f"unsupported coordinate slice {sel!r}")


def _lon_slice_bounds(lon_slice: Any) -> tuple[float, float]:
    if isinstance(lon_slice, tuple):
        if len(lon_slice) != 2:
            raise ValueError(f"coordinate bounds tuple must have length 2, got {lon_slice!r}")
        return (float(lon_slice[0]), float(lon_slice[1]))
    if isinstance(lon_slice, slice):
        return (
            0.0 if lon_slice.start is None else float(lon_slice.start),
            360.0 if lon_slice.stop is None else float(lon_slice.stop),
        )
    raise TypeError(f"unsupported longitude slice {lon_slice!r}")


def _axis_mask_1d(sel: Any, size: int) -> np.ndarray:
    import numpy as np

    mask = np.zeros(size, dtype=bool)
    if isinstance(sel, slice):
        mask[sel] = True
    else:
        mask[[int(idx) for idx in sel]] = True
    return mask


def _resolve_2d_indices(
    lats2d: np.ndarray,
    lons2d: np.ndarray,
    lat_slice: Any,
    lon_slice: Any,
    *,
    j_consec: bool = False,
) -> tuple[list[int], list[int]]:
    import numpy as np

    if j_consec:
        nx, ny = lats2d.shape
    else:
        ny, nx = lats2d.shape
    lat_is_coord = _is_coord_selector(lat_slice, ny)
    lon_is_coord = _is_coord_selector(lon_slice, nx)
    if lat_is_coord or lon_is_coord:
        mask = np.ones(lats2d.shape, dtype=bool)
        if lat_slice is not None:
            if lat_is_coord:
                lo, hi = _slice_bounds(lat_slice)
                mask &= (lats2d >= lo - 1e-9) & (lats2d <= hi + 1e-9)
            else:
                lat_mask = _axis_mask_1d(lat_slice, ny)
                mask &= lat_mask[None, :] if j_consec else lat_mask[:, None]
        if lon_slice is not None:
            if lon_is_coord:
                lo, hi = _lon_slice_bounds(lon_slice)
                mask &= _normalize_lon_range(lons2d, lo, hi)
            else:
                lon_mask = _axis_mask_1d(lon_slice, nx)
                mask &= lon_mask[:, None] if j_consec else lon_mask[None, :]
        if j_consec:
            i_idx = np.flatnonzero(mask.any(axis=1)).tolist()
            j_idx = np.flatnonzero(mask.any(axis=0)).tolist()
        else:
            j_idx = np.flatnonzero(mask.any(axis=1)).tolist()
            i_idx = np.flatnonzero(mask.any(axis=0)).tolist()
    else:
        if lat_slice is None:
            j_idx = list(range(ny))
        elif isinstance(lat_slice, slice):
            j_idx = list(range(*lat_slice.indices(ny)))
        else:
            j_idx = [int(j) for j in lat_slice]

        if lon_slice is None:
            i_idx = list(range(nx))
        elif isinstance(lon_slice, slice):
            i_idx = list(range(*lon_slice.indices(nx)))
        else:
            i_idx = [int(i) for i in lon_slice]

    if not j_idx or not i_idx:
        raise ValueError("regional lat_slice/lon_slice selected zero grid points")
    return j_idx, i_idx


def _plan_2d_regular_ranges(
    outer_idx: list[int],
    inner_idx: list[int],
    inner_size: int,
    out_geo: dict[str, Any],
) -> list[tuple[int, int]]:
    from . import hypercube

    ranges = hypercube._build_contiguous_ranges_2d(outer_idx, inner_idx, inner_size)
    if ranges is not None:
        return ranges
    outer_strict = all(outer_idx[k] > outer_idx[k - 1] for k in range(1, len(outer_idx)))
    inner_strict = all(inner_idx[k] > inner_idx[k - 1] for k in range(1, len(inner_idx)))
    if outer_strict and inner_strict:
        pts = [o * inner_size + i for o in outer_idx for i in inner_idx]
    else:
        o_sorted = sorted(set(outer_idx))
        i_sorted = sorted(set(inner_idx))
        o_pos = {v: k for k, v in enumerate(o_sorted)}
        i_pos = {v: k for k, v in enumerate(i_sorted)}
        out_geo["decode_shape"] = (len(o_sorted), len(i_sorted))
        out_geo["post_ix"] = ([o_pos[v] for v in outer_idx], [i_pos[v] for v in inner_idx])
        pts = [o * inner_size + i for o in o_sorted for i in i_sorted]
    return hypercube._build_contiguous_ranges_1d(pts) or []


def _resolve_regional_ranges(
    grid_coords: Mapping[str, Any],
    meta: Mapping[str, Any],
    lat_slice: Any,
    lon_slice: Any,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Compute coalesced ``RangeSpec`` list and output grid metadata for ``lat_slice`` / ``lon_slice``."""
    import numpy as np

    from . import hypercube

    kind = grid_coords["kind"]
    j_consec = bool(int(meta.get("jPointsAreConsecutive", 0)))
    if kind == "regular_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        ny = int(lats.size)
        nx = int(lons.size)

        if lat_slice is None:
            j_idx = list(range(ny))
        elif _is_coord_selector(lat_slice, ny):
            lo, hi = _slice_bounds(lat_slice)
            j_idx = np.flatnonzero((lats >= lo - 1e-9) & (lats <= hi + 1e-9)).tolist()
        elif isinstance(lat_slice, slice):
            j_idx = list(range(*lat_slice.indices(ny)))
        else:
            j_idx = [int(j) for j in lat_slice]

        if lon_slice is None:
            i_idx = list(range(nx))
        elif _is_coord_selector(lon_slice, nx):
            lo, hi = _lon_slice_bounds(lon_slice)
            mask = _normalize_lon_range(lons, lo, hi)
            i_idx = np.flatnonzero(mask).tolist()
        elif isinstance(lon_slice, slice):
            i_idx = list(range(*lon_slice.indices(nx)))
        else:
            i_idx = [int(i) for i in lon_slice]

        if not j_idx or not i_idx:
            raise ValueError("regional lat_slice/lon_slice selected zero grid points")

        outer_idx, inner_idx = (i_idx, j_idx) if j_consec else (j_idx, i_idx)
        inner_size = ny if j_consec else nx
        out_geo: dict[str, Any] = {
            "kind": "regular_1d",
            "dims": ("longitude", "latitude") if j_consec else ("latitude", "longitude"),
            "shape": (len(outer_idx), len(inner_idx)),
            "latitudes": lats[j_idx],
            "longitudes": lons[i_idx],
            "alt_scan": True,
        }
        ranges = _plan_2d_regular_ranges(outer_idx, inner_idx, inner_size, out_geo)
        return ranges, out_geo

    if kind == "reduced_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        mask = np.ones(lats.shape, dtype=bool)
        if lat_slice is not None:
            if _is_coord_selector(lat_slice, None):
                lo, hi = _slice_bounds(lat_slice)
                mask &= (lats >= lo - 1e-9) & (lats <= hi + 1e-9)
            elif isinstance(lat_slice, slice):
                idx_mask = np.zeros(lats.shape, dtype=bool)
                idx_mask[lat_slice] = True
                mask &= idx_mask
        if lon_slice is not None:
            lo, hi = _lon_slice_bounds(lon_slice)
            mask &= _normalize_lon_range(lons, lo, hi)
        pts = np.flatnonzero(mask).tolist()
        if not pts:
            raise ValueError("regional lat_slice/lon_slice selected zero reduced_gg points")
        ranges = hypercube._build_contiguous_ranges_1d(pts) or []
        return ranges, {
            "kind": "reduced_1d",
            "dims": ("values",),
            "shape": (len(pts),),
            "latitudes": lats[pts],
            "longitudes": lons[pts],
            "alt_scan": False,
        }

    if kind == "regular_2d":
        lats2d = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons2d = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        j_idx, i_idx = _resolve_2d_indices(lats2d, lons2d, lat_slice, lon_slice, j_consec=j_consec)
        outer_idx, inner_idx = (i_idx, j_idx) if j_consec else (j_idx, i_idx)
        inner_size = int(lats2d.shape[1])
        out_geo = {
            "kind": "regular_2d",
            "dims": ("x", "y") if j_consec else ("y", "x"),
            "shape": (len(outer_idx), len(inner_idx)),
            "latitudes": lats2d[np.ix_(outer_idx, inner_idx)],
            "longitudes": lons2d[np.ix_(outer_idx, inner_idx)],
            "alt_scan": True,
        }
        ranges = _plan_2d_regular_ranges(outer_idx, inner_idx, inner_size, out_geo)
        return ranges, out_geo

    raise ValueError(f"sub-message regional slicing is not supported for grid kind {kind!r}")


def _msg_int_meta(meta: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        raw = meta.get(key)
        if raw is not None and raw != "undef":
            return int(raw)
    return None


def _msg_number(meta: Mapping[str, Any]) -> int | None:
    return _msg_int_meta(meta, "number", "perturbationNumber")


def _msg_direction(meta: Mapping[str, Any]) -> int | None:
    return _msg_int_meta(meta, "directionNumber", "waveDirectionNumber")


def _msg_frequency(meta: Mapping[str, Any]) -> int | None:
    return _msg_int_meta(meta, "frequencyNumber", "waveFrequencyNumber")


def _collect_optional_int_axis(
    groups: Iterable[Iterable[Mapping[str, Any]]],
    extractor: Callable[[Mapping[str, Any]], int | None],
) -> tuple[list[int | None], list[int], dict[int | None, int]]:
    """Collect ordered keys, coordinate values, and slot map for an optional integer axis.

    Separates ``None`` (e.g. deterministic messages) into its own leading slot
    whenever any variable mixes ``None`` and defined integer coordinates.
    """
    group_list = [list(metas) for metas in groups]
    defined = sorted({val for metas in group_list for m in metas if (val := extractor(m)) is not None})
    if not defined:
        return [], [], {}
    has_mixed_none = any(
        any(extractor(m) is None for m in metas) and any(extractor(m) is not None for m in metas)
        for metas in group_list
    )
    if has_mixed_none:
        sentinel = -1 if defined[0] > -1 else defined[0] - 1
        keys: list[int | None] = [None, *defined]
        coord_vals = [sentinel, *defined]
    else:
        keys = list(defined)
        coord_vals = list(defined)
    return keys, coord_vals, {k: i for i, k in enumerate(keys)}


def _meta_needs_float64(meta: Mapping[str, Any]) -> bool:
    bpv = int(meta.get("bitsPerValue") or 0)
    prec = int(meta.get("precision") or 0)
    return bpv > 24 or (meta.get("packingType") == "grid_ieee" and prec >= 2)


def _grid_geometry_fallback_key(meta: Mapping[str, Any]) -> tuple[Any, ...]:
    from . import hypercube

    grid_type = str(meta.get("gridType") or "")
    return (
        grid_type,
        int(meta.get("numberOfPoints", 0) or 0),
        *(
            (k, hypercube._normalize_grid_meta_value(meta.get(k)))
            for k in hypercube._fallback_grid_geometry_keys(grid_type)
        ),
    )


def _fingerprint_grid_coords(gcoords: Mapping[str, Any]) -> str:
    h = hashlib.md5()
    h.update(str(gcoords.get("kind") or "").encode("utf-8"))
    for key in ("latitudes", "longitudes", "x", "y"):
        arr = gcoords.get(key)
        if arr is None:
            continue
        h.update(b"\0")
        h.update(key.encode("utf-8"))
        if hasattr(arr, "shape") and hasattr(arr, "tobytes"):
            h.update(repr(arr.shape).encode("utf-8"))
            h.update(repr(getattr(arr, "dtype", "")).encode("utf-8"))
            try:
                h.update(memoryview(arr))
            except (TypeError, ValueError):
                h.update(arr.tobytes())
        else:
            h.update(repr(arr).encode("utf-8"))
    return h.hexdigest()


def _prefix_grid_signature(meta: Mapping[str, Any]) -> tuple[Any, ...]:
    md5 = normalize_usable_grid_md5(meta.get("md5GridSection"))
    if md5 is None:
        return ("", *_grid_geometry_fallback_key(meta))
    return (
        md5,
        str(meta.get("gridType") or ""),
        int(meta.get("numberOfPoints", 0)),
        int(meta.get("Ni", meta.get("Nx", 0)) or 0),
        int(meta.get("Nj", meta.get("Ny", 0)) or 0),
        int(meta.get("jPointsAreConsecutive", 0)),
    )


def _build_dataset_from_sliced_messages(
    inspected: list[dict[str, Any]],
    decoded_arrays: list[np.ndarray],
    geo_info: dict[str, Any],
    *,
    decode_times: bool = True,
    values_dtype: Any = None,
    raw_values_dtype: Any = None,
) -> xr.Dataset:
    """Assemble an ``xr.Dataset`` from sub-message HTTP Range decoded regional arrays."""
    import numpy as np
    import xarray as xr

    from . import hypercube

    if values_dtype is None:
        values_dtype = np.dtype("float32")
    is_auto_dtype = hypercube._is_auto_values_dtype(raw_values_dtype)
    by_var: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for info, arr in zip(inspected, decoded_arrays):
        meta = info["meta"]
        vname = _var_name_from_meta(meta)
        by_var.setdefault(vname, []).append((meta, arr))

    geo_dims: tuple[str, ...] = geo_info["dims"]
    geo_shape: tuple[int, ...] = geo_info["shape"]
    decode_shape: tuple[int, ...] = geo_info.get("decode_shape", geo_shape)
    post_ix: tuple[list[int], list[int]] | None = geo_info.get("post_ix")
    xr_vars: dict[str, xr.Variable] = {}

    if geo_info["kind"] == "regular_1d":
        xr_vars["latitude"] = xr.Variable(
            ("latitude",), geo_info["latitudes"], hypercube.COORD_ATTRS["latitude"].copy()
        )
        xr_vars["longitude"] = xr.Variable(
            ("longitude",), geo_info["longitudes"], hypercube.COORD_ATTRS["longitude"].copy()
        )
    elif geo_info["kind"] == "regular_2d":
        xr_vars["latitude"] = xr.Variable(
            geo_dims, geo_info["latitudes"], hypercube.COORD_ATTRS["latitude"].copy()
        )
        xr_vars["longitude"] = xr.Variable(
            geo_dims, geo_info["longitudes"], hypercube.COORD_ATTRS["longitude"].copy()
        )
    else:
        xr_vars["latitude"] = xr.Variable(
            ("values",), geo_info["latitudes"], hypercube.COORD_ATTRS["latitude"].copy()
        )
        xr_vars["longitude"] = xr.Variable(
            ("values",), geo_info["longitudes"], hypercube.COORD_ATTRS["longitude"].copy()
        )

    # Compute unified coordinate unions across all variables so multi-variable datasets
    # never collide on differing coordinate lengths or silently mislabel shifted axes.
    var_meta_groups = [[m for m, _ in items] for items in by_var.values()]
    all_number_keys, all_numbers, number_map = _collect_optional_int_axis(var_meta_groups, _msg_number)
    all_dir_keys, all_directions, direction_map = _collect_optional_int_axis(var_meta_groups, _msg_direction)
    all_freq_keys, all_frequencies, frequency_map = _collect_optional_int_axis(
        var_meta_groups, _msg_frequency
    )
    all_times = sorted({hypercube.from_grib_date_time(m) for items in by_var.values() for m, _ in items})
    all_steps = sorted({hypercube.from_grib_step(m) for items in by_var.values() for m, _ in items})

    var_tol: dict[str, str] = {}
    tol_level_sets: dict[str, set[float]] = {}
    for vname, items in by_var.items():
        tols = {str(m.get("typeOfLevel", "surface")) for m, _ in items}
        tol = next(iter(tols)) if len(tols) == 1 else "level"
        var_tol[vname] = tol
        lvl_set = tol_level_sets.setdefault(tol, set())
        for m, _ in items:
            lvl_set.add(float(m.get("level", 0.0)))

    all_levels_by_tol: dict[str, list[float]] = {}
    for tol, lvl_set in tol_level_sets.items():
        tol_attrs = hypercube.COORD_ATTRS.get(tol, {})
        descending = tol_attrs.get("stored_direction") == "decreasing"
        all_levels_by_tol[tol] = sorted(lvl_set, reverse=descending)

    if all_numbers:
        n_arr = np.array(all_numbers, dtype="int64")
        xr_vars["number"] = xr.Variable(
            ("number",) if len(all_numbers) > 1 else (),
            n_arr if len(all_numbers) > 1 else n_arr[0],
            hypercube.COORD_ATTRS["number"].copy(),
        )
    t_arr = np.array(all_times, dtype="int64")
    xr_vars["time"] = xr.Variable(
        ("time",) if len(all_times) > 1 else (),
        t_arr if len(all_times) > 1 else t_arr[0],
        hypercube.COORD_ATTRS["time"].copy(),
    )
    s_arr = np.array(all_steps, dtype="float64")
    xr_vars["step"] = xr.Variable(
        ("step",) if len(all_steps) > 1 else (),
        s_arr if len(all_steps) > 1 else s_arr[0],
        hypercube.COORD_ATTRS["step"].copy(),
    )
    valid_dims, valid_data = hypercube.build_valid_time(xr_vars["time"].data, xr_vars["step"].data)
    xr_vars["valid_time"] = xr.Variable(
        valid_dims,
        valid_data,
        hypercube.COORD_ATTRS["valid_time"].copy(),
    )
    for tol, levels in all_levels_by_tol.items():
        lv_arr = np.array(levels, dtype="float64")
        xr_vars[tol] = xr.Variable(
            (tol,) if len(levels) > 1 else (),
            lv_arr if len(levels) > 1 else lv_arr[0],
            hypercube.COORD_ATTRS.get(tol, {"long_name": tol, "units": "1"}).copy(),
        )
    for cname, cvals in (("directionNumber", all_directions), ("frequencyNumber", all_frequencies)):
        if cvals:
            c_arr = np.array(cvals, dtype="int64")
            xr_vars[cname] = xr.Variable(
                (cname,) if len(cvals) > 1 else (),
                c_arr if len(cvals) > 1 else c_arr[0],
                hypercube.COORD_ATTRS.get(
                    cname,
                    {
                        "long_name": f"original GRIB coordinate for key: {cname}({cname})",
                        "units": "1",
                    },
                ).copy(),
            )

    time_map = {t: i for i, t in enumerate(all_times)}
    step_map = {s: i for i, s in enumerate(all_steps)}
    level_maps = {tol: {lv: i for i, lv in enumerate(lvs)} for tol, lvs in all_levels_by_tol.items()}

    first_meta = inspected[0]["meta"]
    for vname, items in by_var.items():
        tol = var_tol[vname]
        levels = all_levels_by_tol[tol]
        var_dtype = (
            np.dtype("float64" if any(_meta_needs_float64(m) for m, _ in items) else "float32")
            if is_auto_dtype
            else values_dtype
        )
        var_has_number = len(all_number_keys) > 1 and any(_msg_number(m) is not None for m, _ in items)
        var_has_dir = len(all_dir_keys) > 1 and any(_msg_direction(m) is not None for m, _ in items)
        var_has_freq = len(all_freq_keys) > 1 and any(_msg_frequency(m) is not None for m, _ in items)

        lead_dims: list[str] = []
        lead_shape: list[int] = []
        if var_has_number:
            lead_dims.append("number")
            lead_shape.append(len(all_number_keys))
        if len(all_times) > 1:
            lead_dims.append("time")
            lead_shape.append(len(all_times))
        if len(all_steps) > 1:
            lead_dims.append("step")
            lead_shape.append(len(all_steps))
        if len(levels) > 1:
            lead_dims.append(tol)
            lead_shape.append(len(levels))
        if var_has_dir:
            lead_dims.append("directionNumber")
            lead_shape.append(len(all_dir_keys))
        if var_has_freq:
            lead_dims.append("frequencyNumber")
            lead_shape.append(len(all_freq_keys))

        full_shape = tuple(lead_shape) + geo_shape
        out_arr = np.full(full_shape, np.nan, dtype=var_dtype)
        lv_map = level_maps[tol]
        for m, arr in items:
            reshaped = arr.astype(var_dtype, copy=False).reshape(decode_shape)
            if post_ix is not None:
                reshaped = reshaped[np.ix_(post_ix[0], post_ix[1])]
            idx_parts: list[int] = []
            if var_has_number:
                idx_parts.append(number_map[_msg_number(m)])
            if len(all_times) > 1:
                idx_parts.append(time_map[hypercube.from_grib_date_time(m)])
            if len(all_steps) > 1:
                idx_parts.append(step_map[hypercube.from_grib_step(m)])
            if len(levels) > 1:
                idx_parts.append(lv_map[float(m.get("level", 0.0))])
            if var_has_dir:
                idx_parts.append(direction_map[_msg_direction(m)])
            if var_has_freq:
                idx_parts.append(frequency_map[_msg_frequency(m)])
            if idx_parts:
                out_arr[tuple(idx_parts)] = reshaped
            else:
                out_arr[...] = reshaped

        attrs = {
            f"GRIB_{k}": items[0][0][k]
            for k in (hypercube.DATA_ATTRIBUTES_KEYS + hypercube.EXTRA_DATA_ATTRIBUTES_KEYS)
            if k in items[0][0]
        }
        attrs["long_name"] = items[0][0].get("name", vname)
        attrs["units"] = items[0][0].get("units", "1")
        if "cfName" in items[0][0] and items[0][0]["cfName"] not in ("unknown", "undef"):
            attrs["standard_name"] = items[0][0]["cfName"]
        coord_keys = [
            *(("number",) if all_numbers and any(_msg_number(m) is not None for m, _ in items) else ()),
            "time",
            "step",
            "valid_time",
            tol,
            *(
                ("directionNumber",)
                if all_directions and any(_msg_direction(m) is not None for m, _ in items)
                else ()
            ),
            *(
                ("frequencyNumber",)
                if all_frequencies and any(_msg_frequency(m) is not None for m, _ in items)
                else ()
            ),
            "latitude",
            "longitude",
        ]
        attrs["coordinates"] = " ".join(coord_keys)
        xr_vars[vname] = xr.Variable(tuple(lead_dims) + geo_dims, out_arr, attrs)

    global_attrs = {f"GRIB_{k}": first_meta[k] for k in hypercube.GLOBAL_ATTRIBUTES_KEYS if k in first_meta}
    global_attrs["Conventions"] = "CF-1.7"
    decoded_vars, decoded_attrs, coord_names = xr.conventions.decode_cf_variables(
        xr_vars,
        global_attrs,
        mask_and_scale=True,
        decode_times=decode_times,
        concat_characters=True,
        decode_coords=True,
    )
    ds = xr.Dataset(decoded_vars, attrs=decoded_attrs)
    ds = ds.set_coords(coord_names.intersection(decoded_vars))
    return ds


def _apply_region_isel(
    ds: xr.Dataset,
    lat_slice: Any,
    lon_slice: Any,
    grid_coords: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> xr.Dataset:
    if lat_slice is None and lon_slice is None:
        return ds
    import numpy as np

    kind = grid_coords["kind"]
    if kind == "regular_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        sel: dict[str, Any] = {}
        if lat_slice is not None:
            if _is_coord_selector(lat_slice, int(lats.size)):
                lo, hi = _slice_bounds(lat_slice)
                sel["latitude"] = np.flatnonzero((lats >= lo - 1e-9) & (lats <= hi + 1e-9))
            else:
                sel["latitude"] = lat_slice
        if lon_slice is not None:
            if _is_coord_selector(lon_slice, int(lons.size)):
                lo, hi = _lon_slice_bounds(lon_slice)
                sel["longitude"] = np.flatnonzero(_normalize_lon_range(lons, lo, hi))
            else:
                sel["longitude"] = lon_slice
        return ds.isel(sel).load()
    if kind == "regular_2d":
        lats2d = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons2d = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        j_consec = bool(int(meta.get("jPointsAreConsecutive", 0)))
        j_idx, i_idx = _resolve_2d_indices(lats2d, lons2d, lat_slice, lon_slice, j_consec=j_consec)
        return ds.isel(y=j_idx, x=i_idx).load()
    if kind == "reduced_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        mask = np.ones(lats.shape, dtype=bool)
        if lat_slice is not None:
            if _is_coord_selector(lat_slice, None):
                lo, hi = _slice_bounds(lat_slice)
                mask &= (lats >= lo - 1e-9) & (lats <= hi + 1e-9)
            elif isinstance(lat_slice, slice):
                idx_mask = np.zeros(lats.shape, dtype=bool)
                idx_mask[lat_slice] = True
                mask &= idx_mask
        if lon_slice is not None:
            lo, hi = _lon_slice_bounds(lon_slice)
            mask &= _normalize_lon_range(lons, lo, hi)
        return ds.isel(values=np.flatnonzero(mask)).load()
    return ds.load()


def _finalize_entries(
    idx_text: str | None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    total_file_bytes: int | None,
    *,
    entries: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if entries is None:
        if idx_text is None:
            raise ValueError("either idx_text or entries must be provided")
        entries = parse_index(idx_text, total_file_bytes=total_file_bytes)
    elif total_file_bytes is not None and any(e.get("length") is None for e in entries):
        if idx_text is not None:
            entries = parse_index(idx_text, total_file_bytes=total_file_bytes)
        else:
            entries = _normalize_entries(entries, total_file_bytes=total_file_bytes)
    if filter_by_keys:
        matcher = _compile_entry_matcher(filter_by_keys)
        matched = [e for e in entries if matcher(e)]
    else:
        matched = list(entries)
    if not matched:
        raise ValueError(f"no remote index entries matched filter_by_keys={filter_by_keys!r}")
    for e in matched:
        if e.get("length") is None:
            raise ValueError(
                f"remote index entry {e.get('msg_index')} missing byte length and server did not expose total size"
            )
    return matched


def _validate_coalesced_buffer_len(cr: Mapping[str, Any], buf: bytes) -> None:
    expected_len = int(cr["end_inclusive"]) - int(cr["start"]) + 1
    if len(buf) < expected_len:
        raise OSError(
            f"short HTTP Range response for bytes={cr['start']}-{cr['end_inclusive']}: "
            f"expected {expected_len}, got {len(buf)}"
        )


def _extract_coalesced_items(
    coalesced: Sequence[Mapping[str, Any]],
    buffers: Sequence[bytes],
) -> dict[int, bytes]:
    out: dict[int, bytes] = {}
    for cr, buf in zip(coalesced, buffers):
        _validate_coalesced_buffer_len(cr, buf)
        for it in cr["items"]:
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            out[int(it["id"])] = buf[rel : rel + ln]
    return out


def _extract_coalesced_views(
    coalesced: Sequence[Mapping[str, Any]],
    buffers: Sequence[bytes],
) -> dict[int, memoryview]:
    out: dict[int, memoryview] = {}
    for cr, buf in zip(coalesced, buffers):
        _validate_coalesced_buffer_len(cr, buf)
        mv = memoryview(buf)
        for it in cr["items"]:
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            out[int(it["id"])] = mv[rel : rel + ln]
    return out


def _resolve_jump_info_map(
    jump_info: Any,
    matched: Sequence[Mapping[str, Any]],
) -> dict[int, Any]:
    """Normalize opt-in ``JumpInfo`` (object, list, dict, JSON text, or file path) per matched msg."""
    if jump_info is None:
        return {}

    parsed_pairs: list[tuple[str | None, Any]] = []
    if isinstance(jump_info, _gribx_rs.JumpInfo):
        parsed_pairs.append((None, jump_info))
    elif isinstance(jump_info, os.PathLike):
        with open(os.fspath(jump_info), encoding="utf-8") as fh:
            parsed_pairs.extend(_gribx_rs.JumpInfo.sidecar_from_json(fh.read()))
    elif isinstance(jump_info, str):
        s = jump_info.strip()
        if s.startswith("{") or s.startswith("["):
            parsed_pairs.extend(_gribx_rs.JumpInfo.sidecar_from_json(s))
        else:
            with open(jump_info, encoding="utf-8") as fh:
                parsed_pairs.extend(_gribx_rs.JumpInfo.sidecar_from_json(fh.read()))
    elif isinstance(jump_info, Mapping):
        if "version" in jump_info and ("refs" in jump_info or "entries" in jump_info):
            import json as _json

            parsed_pairs.extend(_gribx_rs.JumpInfo.sidecar_from_json(_json.dumps(jump_info)))
        elif "kind" in jump_info and "sec7_payload_offset" in jump_info:
            import json as _json

            parsed_pairs.append((None, _gribx_rs.JumpInfo.from_json(_json.dumps(jump_info))))
        else:
            for k, v in jump_info.items():
                ji = (
                    v
                    if isinstance(v, _gribx_rs.JumpInfo)
                    else _gribx_rs.JumpInfo.from_json(v)
                    if isinstance(v, str)
                    else v
                )
                parsed_pairs.append((str(k), ji))
    else:
        for item in jump_info:
            if isinstance(item, _gribx_rs.JumpInfo):
                parsed_pairs.append((None, item))
            elif isinstance(item, str):
                parsed_pairs.extend(_gribx_rs.JumpInfo.sidecar_from_json(item))
            elif isinstance(item, Mapping):
                import json as _json

                parsed_pairs.append((None, _gribx_rs.JumpInfo.from_json(_json.dumps(item))))
            else:
                parsed_pairs.append((None, item))

    by_key: dict[str, Any] = {}
    by_msg_idx: dict[int, Any] = {}
    by_offset_list: dict[int, list[Any]] = {}
    for key, ji in parsed_pairs:
        if key is not None:
            by_key[key] = ji
            if key.isdigit():
                by_msg_idx[int(key)] = ji
        if hasattr(ji, "msg_index"):
            by_msg_idx.setdefault(int(ji.msg_index), ji)
        if hasattr(ji, "msg_offset") and int(ji.msg_offset) >= 0:
            by_offset_list.setdefault(int(ji.msg_offset), []).append(ji)

    by_offset_sub: dict[tuple[int, int], Any] = {}
    by_offset: dict[int, Any] = {}
    for off_val, ji_list in by_offset_list.items():
        ji_list.sort(key=lambda obj: int(getattr(obj, "msg_index", 0)))
        if len(ji_list) == 1:
            by_offset[off_val] = ji_list[0]
        for sub_pos, ji_obj in enumerate(ji_list):
            sub_val = int(getattr(ji_obj, "sub_index", sub_pos))
            by_offset_sub.setdefault((off_val, sub_val), ji_obj)

    resolved: dict[int, Any] = {}
    for i, entry in enumerate(matched):
        idx = int(entry.get("msg_index", i))
        off = int(entry.get("offset", 0))
        sub_idx = _entry_sub_index(entry)
        short_name = entry.get("short_name") or entry.get("shortName") or "var"
        chunk_key = entry.get("chunk_key") or f"{short_name}/{idx}.{sub_idx}.0"
        alt_chunk_key = f"{short_name}/{idx}.0.0"
        if chunk_key in by_key:
            resolved[i] = by_key[chunk_key]
        elif alt_chunk_key in by_key and sub_idx == 0:
            resolved[i] = by_key[alt_chunk_key]
        elif idx in by_msg_idx and int(getattr(by_msg_idx[idx], "msg_offset", off)) == off:
            resolved[i] = by_msg_idx[idx]
        elif (off, sub_idx) in by_offset_sub:
            resolved[i] = by_offset_sub[(off, sub_idx)]
        elif sub_idx == 0 and off in by_offset:
            resolved[i] = by_offset[off]
        elif idx in by_msg_idx and not by_offset_list:
            resolved[i] = by_msg_idx[idx]
        elif len(matched) == 1 and len(parsed_pairs) == 1:
            resolved[i] = parsed_pairs[0][1]
    return resolved


def _collect_bitmap_tail_spans(
    matched: Sequence[Mapping[str, Any]],
    prefixes: Mapping[int, bytes],
) -> list[tuple[int, int, int]]:
    tail_spans: list[tuple[int, int, int]] = []
    for i, entry in enumerate(matched):
        needed = _rs_probe_prefix_needed_bytes(prefixes[i], _entry_sub_index(entry))
        if needed is None:
            continue
        msg_len = int(entry["length"])
        target = min(msg_len, int(needed))
        have = len(prefixes[i])
        if target > have:
            tail_spans.append((i, int(entry["offset"]) + have, target - have))
    return tail_spans


def _plan_sliced_pull(
    matched: Sequence[Mapping[str, Any]],
    prefixes: Mapping[int, bytes],
    lat_slice: Any,
    lon_slice: Any,
    *,
    max_gap_bytes: int,
    max_chunk_bytes: int,
    resolved_ji: Mapping[int, Any] | None = None,
    prefer_local: bool = False,
    definitions_path: list[str] | None = None,
) -> (
    tuple[
        list[dict[str, Any]],
        list[tuple[int, int]],
        dict[str, Any],
        list[list[dict[str, Any]]],
        list[tuple[int, int]],
        list[dict[str, Any]],
        dict[tuple[int, int], bytes],
        int,
        str,
    ]
    | None
):
    ji_map = resolved_ji or {}
    inspected: list[dict[str, Any]] = []
    for i in range(len(matched)):
        sub_idx = _entry_sub_index(matched[i])
        try:
            info = _rs_inspect_grib_prefix(
                prefixes[i],
                prefer_local=prefer_local,
                definitions_path=definitions_path,
                include_coords=(i == 0),
                has_jump_info=(i in ji_map),
                sub_index=sub_idx,
            )
        except Exception:
            return None
        inspected.append(info)

    if not inspected:
        return None

    first_info = inspected[0]
    first_sig = _prefix_grid_signature(first_info["meta"])
    for msg_i, info in enumerate(inspected[1:], start=1):
        sig_i = _prefix_grid_signature(info["meta"])
        if sig_i != first_sig:
            raise ValueError(
                f"mixed grid geometries in sliced remote source ({first_sig!r} vs {sig_i!r} "
                f"at matched index {msg_i}); filter to a single grid via filter_by_keys"
            )
    if any(not info.get("can_slice_bytes", False) for info in inspected):
        return None
    ranges, geo_info = _resolve_regional_ranges(
        first_info["grid_coords"], first_info["meta"], lat_slice, lon_slice
    )
    alt_scan = bool(geo_info.get("alt_scan", False))
    all_spans: list[tuple[int, int, int]] = []
    per_msg_plans: list[list[dict[str, Any]]] = []
    span_id_map: list[tuple[int, int]] = []
    cached_slices: dict[tuple[int, int], bytes] = {}
    ranges_before = 0
    has_bitmap = False
    has_ccsds = False
    has_complex = False
    has_complex_spd = False
    has_ieee = False

    for msg_i in range(len(matched)):
        ji = ji_map.get(msg_i)
        sub_idx = _entry_sub_index(matched[msg_i])
        planned = _rs_plan_prefix_byte_ranges(
            prefixes[msg_i],
            ranges,
            apply_alternative_row_scan=alt_scan,
            jump_info=ji,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=max_chunk_bytes,
            sub_index=sub_idx,
        )
        if planned is None:
            return None
        per_msg_plans.append(planned)
        ranges_before += len(planned)
        meta_i = inspected[msg_i]["meta"]
        if meta_i.get("bitmapPresent"):
            has_bitmap = True
        pt = str(meta_i.get("packingType", ""))
        if "ccsds" in pt:
            has_ccsds = True
        elif "complex_spatial" in pt:
            has_complex_spd = True
        elif "complex" in pt:
            has_complex = True
        elif "ieee" in pt:
            has_ieee = True

        base_off = int(matched[msg_i]["offset"])
        pref = prefixes[msg_i]
        for slice_j, br in enumerate(planned):
            rel = int(br["msg_rel_offset"])
            blen = int(br["byte_len"])
            if rel + blen <= len(pref):
                cached_slices[(msg_i, slice_j)] = pref[rel : rel + blen]
            else:
                sid = len(all_spans)
                span_id_map.append((msg_i, slice_j))
                all_spans.append((sid, base_off + rel, blen))

    coalesced_data = coalesce_ranges(all_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes)
    prefix_strat = "bitmap_" if has_bitmap else ""
    if has_ccsds:
        strategy = f"{prefix_strat}ccsds_rsi_jump"
    elif has_complex_spd:
        strategy = f"{prefix_strat}complex_spatial_prefix"
    elif has_complex:
        strategy = f"{prefix_strat}complex_group_jump"
    elif has_ieee:
        strategy = f"{prefix_strat}ieee_slice"
    else:
        strategy = f"{prefix_strat}simple_slice"

    return (
        inspected,
        ranges,
        geo_info,
        per_msg_plans,
        span_id_map,
        coalesced_data,
        cached_slices,
        ranges_before,
        strategy,
    )


def _decode_sliced_pull(
    matched: Sequence[Mapping[str, Any]],
    inspected: list[dict[str, Any]],
    prefixes: Mapping[int, bytes],
    ranges: list[tuple[int, int]],
    geo_info: dict[str, Any],
    per_msg_plans: list[list[dict[str, Any]]],
    span_id_map: list[tuple[int, int]],
    coalesced_data: Sequence[Mapping[str, Any]],
    data_buffers: Sequence[bytes],
    cached_slices: Mapping[tuple[int, int], bytes],
    *,
    dtype_str: str,
    decode_times: bool,
    values_dtype: np.dtype[Any],
    raw_values_dtype: Any = None,
    resolved_ji: Mapping[int, Any] | None = None,
) -> xr.Dataset:
    from . import hypercube

    alt_scan = bool(geo_info.get("alt_scan", False))
    ji_map = resolved_ji or {}
    matched_len = len(matched)
    fetched_slices: list[list[tuple[dict[str, Any], bytes]]] = [[] for _ in range(matched_len)]
    for (msg_i, slice_j), buf in cached_slices.items():
        fetched_slices[msg_i].append((per_msg_plans[msg_i][slice_j], buf))
    for cr, buf in zip(coalesced_data, data_buffers):
        _validate_coalesced_buffer_len(cr, buf)
        for it in cr["items"]:
            sid = int(it["id"])
            msg_i, slice_j = span_id_map[sid]
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            fetched_slices[msg_i].append((per_msg_plans[msg_i][slice_j], buf[rel : rel + ln]))

    if hypercube._is_auto_values_dtype(raw_values_dtype):
        var_needs_f64: dict[str, bool] = {}
        msg_vnames: list[str] = []
        for info in inspected:
            m = info["meta"]
            vname = _var_name_from_meta(m)
            msg_vnames.append(vname)
            if _meta_needs_float64(m):
                var_needs_f64[vname] = True
            else:
                var_needs_f64.setdefault(vname, False)
        msg_dtypes = ["float64" if var_needs_f64[vname] else "float32" for vname in msg_vnames]
    else:
        msg_dtypes = [dtype_str] * matched_len

    decoded_arrays = [
        _rs_decode_sliced_payload(
            prefixes[msg_i],
            fetched_slices[msg_i],
            ranges,
            dtype=msg_dtypes[msg_i],
            missing_value=float("nan"),
            apply_alternative_row_scan=alt_scan,
            jump_info=ji_map.get(msg_i),
            sub_index=_entry_sub_index(matched[msg_i]),
        )
        for msg_i in range(matched_len)
    ]
    return _build_dataset_from_sliced_messages(
        inspected,
        decoded_arrays,
        geo_info,
        decode_times=decode_times,
        values_dtype=values_dtype,
        raw_values_dtype=raw_values_dtype,
    )


_BACKEND_PARAM_NAMES = frozenset(
    {
        "lock",
        "indexpath",
        "filter_by_keys",
        "read_keys",
        "ignore_keys",
        "encode_cf",
        "squeeze",
        "time_dims",
        "errors",
        "extra_coords",
        "coords_as_attributes",
        "cache_geo_coords",
        "cache_index",
        "values_dtype",
        "fallback",
        "prefer_local",
        "definitions_path",
    }
)
_DECODE_PARAM_NAMES = frozenset(
    {
        "mask_and_scale",
        "decode_times",
        "concat_characters",
        "decode_coords",
        "drop_variables",
        "use_cftime",
        "decode_timedelta",
    }
)


def _finalize_sliced_pull(
    matched: Sequence[Mapping[str, Any]],
    plan: tuple[
        list[dict[str, Any]],
        list[tuple[int, int]],
        dict[str, Any],
        list[list[dict[str, Any]]],
        list[tuple[int, int]],
        list[dict[str, Any]],
        dict[tuple[int, int], bytes],
        int,
        str,
    ],
    prefixes: Mapping[int, bytes],
    data_buffers: Sequence[bytes],
    *,
    bytes_read: int,
    msg_total_bytes: int,
    stats_out: list[Any] | None,
    dtype_str: str,
    decode_times: bool,
    values_dtype: np.dtype[Any],
    raw_values_dtype: Any = None,
    resolved_ji: Mapping[int, Any] | None,
) -> xr.Dataset:
    (
        inspected,
        ranges,
        geo_info,
        per_msg_plans,
        span_id_map,
        coalesced_data,
        cached_slices,
        ranges_before,
        strategy,
    ) = plan
    total_read = bytes_read + sum(len(b) for b in data_buffers)
    ds = _decode_sliced_pull(
        matched,
        inspected,
        prefixes,
        ranges,
        geo_info,
        per_msg_plans,
        span_id_map,
        coalesced_data,
        data_buffers,
        cached_slices,
        dtype_str=dtype_str,
        decode_times=decode_times,
        values_dtype=values_dtype,
        raw_values_dtype=raw_values_dtype,
        resolved_ji=resolved_ji,
    )
    _record_jump_stats(
        stats_out,
        total_read,
        msg_total_bytes,
        ranges_before,
        len(coalesced_data),
        strategy,
    )
    return ds


def _coalesce_tail_spans(
    matched: Sequence[Mapping[str, Any]],
    prefixes: Mapping[int, bytes],
    *,
    max_gap_bytes: int,
    max_chunk_bytes: int,
) -> list[dict[str, Any]]:
    seen: set[tuple[int, int]] = set()
    tail_spans: list[tuple[int, int, int]] = []
    for i, e in enumerate(matched):
        key = (int(e["offset"]), int(e["length"]))
        if key in seen:
            continue
        seen.add(key)
        if int(e["length"]) > len(prefixes[i]):
            tail_spans.append((i, int(e["offset"]) + len(prefixes[i]), int(e["length"]) - len(prefixes[i])))
    if not tail_spans:
        return []
    return coalesce_ranges(tail_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes)


def _finalize_tail_fallback(
    matched: Sequence[Mapping[str, Any]],
    prefixes: dict[int, bytes],
    tail_coalesced: Sequence[Mapping[str, Any]],
    tail_buffers: Sequence[bytes],
    *,
    bytes_read: int,
    msg_total_bytes: int,
    prefix_coalesced_len: int,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    dataset_kwargs: Mapping[str, Any],
    lat_slice: Any,
    lon_slice: Any,
    stats_out: list[Any] | None,
) -> xr.Dataset:
    total_read = bytes_read + sum(len(b) for b in tail_buffers)
    tails = _extract_coalesced_items(tail_coalesced, tail_buffers) if tail_coalesced else {}
    seen_spans: set[tuple[int, int]] = set()
    chunk_spans: list[tuple[int, int]] = []
    msg_chunks: list[bytes | memoryview] = []
    for i, e in enumerate(matched):
        span_key = (int(e["offset"]), int(e["length"]))
        pref_i = prefixes.pop(i)
        tail_i = tails.pop(i, b"")
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        chunk_spans.append(span_key)
        msg_chunks.append(pref_i + tail_i)
    msg0 = bytes(msg_chunks[0])
    ds = _open_from_chunks_and_slice(
        msg_chunks,
        filter_by_keys,
        dataset_kwargs,
        prefix0=msg0,
        lat_slice=lat_slice,
        lon_slice=lon_slice,
        matched_entries=matched,
        chunk_spans=chunk_spans,
        sub_index0=_entry_sub_index(matched[0]),
    )
    _record_jump_stats(
        stats_out,
        total_read,
        msg_total_bytes,
        len(matched),
        prefix_coalesced_len + len(tail_coalesced),
        "full_fallback",
    )
    return ds


def _make_async_range_fetcher(
    url: str,
    *,
    sem: asyncio.Semaphore,
    fetcher: Callable[..., Any] | None,
    session: Any,
    connect_timeout: float,
    read_timeout: float,
    req_timeout: float,
    max_retries: int,
    retry_backoff: float,
    allow_env_proxy: bool,
    redirect_cache: dict[str, str],
    observed_total: list[int | None],
) -> Callable[[str, tuple[int, int] | None], Coroutine[Any, Any, bytes]]:
    async def fetch_range(target_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        async with sem:
            if fetcher is not None:
                return await _invoke_async_fetcher_with_retry(
                    fetcher,
                    target_url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    req_timeout=req_timeout,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                )
            if session is not None:
                data, status, hdrs = await _fetch_session_async_with_meta(
                    session,
                    target_url,
                    byte_range,
                    req_timeout=req_timeout,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                    redirect_cache=redirect_cache,
                )
                if target_url == url:
                    tot = _extract_total_bytes_from_headers(status, hdrs, len(data))
                    if tot is not None:
                        observed_total[0] = tot
                return data

            def _sync_call() -> tuple[bytes, int, dict[str, str]]:
                return _fetch_http_sync_with_meta(
                    target_url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    allow_env_proxy=allow_env_proxy,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                    redirect_cache=redirect_cache,
                )

            data, status, hdrs = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=req_timeout)
            if target_url == url:
                tot = _extract_total_bytes_from_headers(status, hdrs, len(data))
                if tot is not None:
                    observed_total[0] = tot
            return data

    return fetch_range


def _open_from_chunks_and_slice(
    chunks: Sequence[bytes | bytearray | memoryview],
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    dataset_kwargs: Mapping[str, Any],
    *,
    prefix0: bytes | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
    matched_entries: Sequence[Mapping[str, Any]] | None = None,
    chunk_spans: Sequence[tuple[int, int]] | None = None,
    sub_index0: int = 0,
) -> xr.Dataset:
    from . import hypercube
    from .xarray_plugin import GribxDataStore, _decode_store_to_dataset, apply_preferred_chunks

    ds_kwargs = dict(dataset_kwargs)
    chunks_arg = ds_kwargs.pop("chunks", None)
    backend_kwargs = dict(ds_kwargs.pop("backend_kwargs", None) or {})
    decode_kwargs: dict[str, Any] = {}
    for key, val in ds_kwargs.items():
        if key in _DECODE_PARAM_NAMES:
            decode_kwargs[key] = val
        elif key in _BACKEND_PARAM_NAMES:
            backend_kwargs.setdefault(key, val)
        else:
            raise TypeError(f"unexpected dataset keyword argument {key!r}")

    fbk_map: dict[str, Any] = dict(backend_kwargs.get("filter_by_keys") or {})
    if isinstance(filter_by_keys, Mapping):
        fbk_map.update(filter_by_keys)
    if fbk_map:
        backend_kwargs["filter_by_keys"] = fbk_map

    read_keys = backend_kwargs.get("read_keys", ())
    errors = str(backend_kwargs.get("errors", "warn"))
    prefer_local = bool(backend_kwargs.get("prefer_local", False))
    definitions_path = backend_kwargs.get("definitions_path", None)
    time_dims = tuple(backend_kwargs.get("time_dims", ("time", "step")))
    extra_coords = backend_kwargs.get("extra_coords", None)
    ignore_keys = set(backend_kwargs.get("ignore_keys", ()))
    chunk_list = list(chunks)

    has_explicit_sub_info = bool(
        matched_entries
        and any(
            e.get("sub_index") is not None
            or (
                isinstance(e.get("attrs"), Mapping)
                and (e["attrs"].get("sub_index") is not None or isinstance(e["attrs"].get("wgrib_msg"), str))
            )
            for e in matched_entries
        )
    )
    use_binary_fbk = bool(fbk_map) and not has_explicit_sub_info and not callable(filter_by_keys)

    grib_index = hypercube.open_grib_index(
        chunk_list,
        read_keys=read_keys,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=False,
        filter_by_keys=fbk_map if use_binary_fbk else None,
    )

    field_index: hypercube.GribFieldIndex | None = None
    allowed_set: set[int] | None = None
    if matched_entries and chunk_spans and len(chunk_spans) == len(chunk_list) and has_explicit_sub_info:
        span_to_chunk = {span: k for k, span in enumerate(chunk_spans)}
        allowed_subs_by_chunk: dict[int, set[int]] = {}
        for entry in matched_entries:
            ck = span_to_chunk.get((int(entry["offset"]), int(entry["length"])))
            if ck is not None:
                allowed_subs_by_chunk.setdefault(ck, set()).add(_entry_sub_index(entry))
        cur_chunk = -1
        allowed_indices: list[int] = []
        for m_idx in range(len(grib_index)):
            sub_i = int(grib_index.sub_index(m_idx))
            if m_idx == 0 or sub_i == 0:
                cur_chunk += 1
            if sub_i in allowed_subs_by_chunk.get(cur_chunk, ()):
                allowed_indices.append(m_idx)
        if len(allowed_indices) < len(grib_index):
            allowed_set = set(allowed_indices)
    elif callable(filter_by_keys):
        matcher = _compile_entry_matcher(filter_by_keys)
        allowed_set = {m_idx for m_idx, meta in enumerate(grib_index.metadata()) if matcher(meta)}

    if allowed_set is not None or (fbk_map and has_explicit_sub_info):
        index_keys = [
            k
            for k in hypercube.compute_index_keys(time_dims, extra_coords, fbk_map or None)
            if k not in ignore_keys
        ]
        source_spec = hypercube._build_source_spec(
            chunk_list,
            read_keys=list(read_keys),
            errors=errors,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
        )
        base_fi = None
        if fbk_map:
            cand_fi = hypercube.GribFieldIndex.from_grib_index(
                grib_index,
                "<chunks>",
                index_keys,
                filter_by_keys=fbk_map,
                source_spec=source_spec,
            )
            if cand_fi.field_ids_index:
                base_fi = cand_fi
        if base_fi is None:
            base_fi = hypercube.GribFieldIndex.from_grib_index(
                grib_index,
                "<chunks>",
                index_keys,
                filter_by_keys=None,
                source_spec=source_spec,
            )
        if allowed_set is not None:
            filtered_rows = [
                (hdr, kept)
                for hdr, mids in base_fi.field_ids_index
                if (kept := [m for m in mids if m in allowed_set])
            ]
            field_index = hypercube.GribFieldIndex(
                grib_index,
                base_fi.metas,
                "<chunks>",
                index_keys,
                filtered_rows,
                filter_by_keys=fbk_map or None,
                source_spec=source_spec,
                _key_to_col=base_fi._key_to_col,
            )
        else:
            field_index = base_fi

    store = GribxDataStore(
        chunk_list,
        field_index=field_index,
        grib_index=grib_index,
        **backend_kwargs,
    )
    ds = _decode_store_to_dataset(store, **decode_kwargs)
    if chunks_arg is not None:
        ds = apply_preferred_chunks(ds, chunks_arg)
    if lat_slice is None and lon_slice is None:
        return ds
    assert prefix0 is not None
    first_info = _rs_inspect_grib_prefix(
        prefix0,
        prefer_local=prefer_local,
        definitions_path=defs_list_or_none(definitions_path),
        sub_index=sub_index0,
    )
    return _apply_region_isel(ds, lat_slice, lon_slice, first_info["grid_coords"], first_info["meta"])


def _missing_sidecar_error(url: str, last_err: Exception) -> FileNotFoundError:
    return FileNotFoundError(
        f"No .idx or .index sidecar found for {url!r} ({type(last_err).__name__}: {last_err}). "
        "Pass header_probe=True to discover GRIB headers via byte-range probing, "
        "or pass index_url=... to specify an explicit sidecar URL."
    )


def _is_missing_index_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (400, 403, 404, 405, 410)
    if isinstance(exc, urllib.error.URLError):
        return False
    status, _ = _extract_http_error_info(exc)
    if status is not None:
        return status in (400, 403, 404, 405, 410)
    return isinstance(exc, (FileNotFoundError, KeyError, LookupError))


def _initial_prefix_len(entry: Mapping[str, Any], ji: Any, prefix_bytes: int) -> int:
    msg_len = int(entry["length"])
    if ji is not None and hasattr(ji, "sec7_payload_offset"):
        # Header + optional Section 6 bitmap ends right at sec7_payload_offset!
        return min(msg_len, max(512, int(ji.sec7_payload_offset)))
    return min(msg_len, max(512, int(prefix_bytes)))


def _record_jump_stats(
    stats_out: list[Any] | None,
    bytes_read: int,
    message_bytes: int,
    ranges_before: int,
    ranges_after: int,
    strategy: str,
) -> Any:
    st = _gribx_rs.JumpStats(
        int(bytes_read),
        int(message_bytes),
        int(ranges_before),
        int(ranges_after),
        strategy,
    )
    if stats_out is not None:
        stats_out.append(st)
    return st


def _normalize_entries(
    entries: Iterable[Mapping[str, Any]],
    *,
    total_file_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Normalize snake_case or ecCodes camelCase remote index entries into canonical dicts."""
    normalized: list[dict[str, Any]] = []
    _core_skip = frozenset(
        {
            "msg_index",
            "offset",
            "_offset",
            "length",
            "_length",
            "short_name",
            "shortName",
            "param_id",
            "paramId",
            "type_of_level",
            "typeOfLevel",
            "level",
            "date",
            "dataDate",
            "time",
            "dataTime",
            "step",
            "endStep",
            "number",
            "attrs",
            "_inferred",
        }
    )

    for idx, raw in enumerate(entries):
        off_raw = raw.get("offset")
        if off_raw is None:
            off_raw = raw.get("_offset")
        if off_raw is None:
            raise ValueError(f"remote index entry {idx} missing 'offset' / '_offset'")
        offset = int(off_raw)
        if offset < 0:
            raise ValueError(f"remote index entry {idx} has negative offset {offset}")

        len_raw = raw.get("length")
        if len_raw is None:
            len_raw = raw.get("_length")
        length = int(len_raw) if len_raw is not None else None
        if length is not None and length < 0:
            raise ValueError(f"remote index entry {idx} has negative length {length}")

        msg_idx_raw = raw.get("msg_index")
        msg_index = int(msg_idx_raw) if msg_idx_raw is not None else idx

        short_name_raw = raw.get("short_name")
        if short_name_raw is None:
            short_name_raw = raw.get("shortName")
        if short_name_raw is None:
            short_name_raw = raw.get("param")
        short_name = str(short_name_raw) if short_name_raw is not None else None

        param_id_raw = raw.get("param_id")
        if param_id_raw is None:
            param_id_raw = raw.get("paramId")
        param_id = int(param_id_raw) if param_id_raw is not None else None

        tol_raw = raw.get("type_of_level")
        if tol_raw is None:
            tol_raw = raw.get("typeOfLevel")
        if tol_raw is None:
            tol_raw = raw.get("levtype")
        type_of_level = str(tol_raw) if tol_raw is not None else None

        level_raw = raw.get("level")
        if level_raw is None:
            level_raw = raw.get("levelist")
        level: float | None
        if level_raw is None:
            level = None
        else:
            try:
                level = float(level_raw)
            except (TypeError, ValueError):
                level = None

        date_raw = raw.get("date")
        if date_raw is None:
            date_raw = raw.get("dataDate")
        date_str = _normalize_date_token(date_raw)

        time_raw = raw.get("time")
        if time_raw is None:
            time_raw = raw.get("dataTime")
        if time_raw is None:
            time_str = None
        else:
            t_s = str(time_raw).strip()
            time_str = t_s.zfill(4) if t_s.isdigit() else t_s

        step_raw = raw.get("step")
        if step_raw is None:
            step_raw = raw.get("endStep")
        if step_raw is None:
            step_raw = raw.get("stepRange")
        step_str = str(step_raw) if step_raw is not None else None

        number_raw = raw.get("number")
        number = int(number_raw) if number_raw is not None else None

        raw_attrs = raw.get("attrs")
        attrs: dict[str, Any] = dict(raw_attrs) if isinstance(raw_attrs, Mapping) else {}
        for k, v in raw.items():
            if k not in _core_skip and v is not None and k not in attrs:
                attrs[str(k)] = v

        item: dict[str, Any] = {
            "msg_index": msg_index,
            "offset": offset,
            "length": length,
            "short_name": short_name,
            "param_id": param_id,
            "type_of_level": type_of_level,
            "level": level,
            "date": date_str,
            "time": time_str,
            "step": step_str,
            "number": number,
            "attrs": attrs,
            "sub_index": _entry_sub_index({"sub_index": raw.get("sub_index"), "attrs": attrs}),
        }
        if raw.get("_inferred"):
            item["_inferred"] = True
        normalized.append(item)

    if total_file_bytes is not None and any(e["length"] is None for e in normalized):
        order = sorted(range(len(normalized)), key=lambda i: normalized[i]["offset"])
        for pos, idx in enumerate(order):
            if normalized[idx]["length"] is None:
                if pos + 1 < len(order):
                    nxt_off = normalized[order[pos + 1]]["offset"]
                    normalized[idx]["length"] = max(0, nxt_off - normalized[idx]["offset"])
                else:
                    normalized[idx]["length"] = max(0, int(total_file_bytes) - normalized[idx]["offset"])
    return normalized


def _entry_from_prefix_info(
    msg_index: int,
    offset: int,
    info: Mapping[str, Any],
) -> dict[str, Any]:
    meta = info["meta"]
    msg_len = int(info["msg_len"])
    attrs: dict[str, Any] = {}
    for k, v in meta.items():
        if v is not None and not isinstance(v, (list, dict)):
            attrs[str(k)] = v
    step_val = meta.get("endStep")
    if step_val is None or step_val == "unavailable":
        step_val = meta.get("stepRange")
    raw_entry: dict[str, Any] = {
        "msg_index": msg_index,
        "offset": int(offset),
        "length": msg_len,
        "shortName": meta.get("shortName"),
        "paramId": meta.get("paramId"),
        "typeOfLevel": meta.get("typeOfLevel"),
        "level": meta.get("level"),
        "dataDate": meta.get("dataDate"),
        "dataTime": meta.get("dataTime"),
        "step": step_val,
        "number": meta.get("number"),
        "attrs": attrs,
    }
    return _normalize_entries([raw_entry])[0]


def _regular_var_key(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    attrs = entry.get("attrs") or {}
    return (
        entry.get("short_name"),
        entry.get("param_id"),
        entry.get("type_of_level"),
        entry.get("level"),
        entry.get("number"),
        attrs.get("stepType"),
        attrs.get("dataType"),
    )


def _regular_time_key(entry: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    return (
        entry.get("date"),
        entry.get("time"),
        entry.get("step"),
    )


def _parse_grib_datetime(date_str: str | None, time_str: str | None) -> datetime.datetime | None:
    if not date_str or len(date_str) != 8 or not date_str.isdigit():
        return None
    t_norm = (time_str or "0000").strip()
    if not t_norm.isdigit():
        return None
    t_norm = t_norm.zfill(4)
    hh = int(t_norm[:2])
    mm = int(t_norm[2:4])
    if hh >= 24 or mm >= 60:
        return None
    try:
        return datetime.datetime(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]), hh, mm)
    except ValueError:
        return None


def _compute_time_progression(
    t0: tuple[str | None, str | None, str | None],
    t1: tuple[str | None, str | None, str | None],
) -> Callable[[int], tuple[str | None, str | None, str | None]]:
    d0, tm0, s0 = t0
    d1, tm1, s1 = t1
    if (d0, tm0) != (d1, tm1):
        if s0 != s1:
            raise ValueError(f"irregular time/step progression from {t0!r} to {t1!r}")
        dt0 = _parse_grib_datetime(d0, tm0)
        dt1 = _parse_grib_datetime(d1, tm1)
        if dt0 is None or dt1 is None or dt1 <= dt0:
            raise ValueError(f"non-monotonic or unparseable date/time progression {t0!r} -> {t1!r}")
        delta = dt1 - dt0

        def _predict_dt(block_idx: int) -> tuple[str | None, str | None, str | None]:
            dt = dt0 + delta * block_idx
            return (f"{dt.year:04d}{dt.month:02d}{dt.day:02d}", f"{dt.hour:02d}{dt.minute:02d}", s0)

        return _predict_dt

    if s0 != s1 and s0 is not None and s1 is not None:
        try:
            i0 = int(s0)
            i1 = int(s1)
        except ValueError as exc:
            raise ValueError(f"cannot infer non-integer step progression {s0!r} -> {s1!r}") from exc
        step_delta = i1 - i0
        if step_delta <= 0:
            raise ValueError(f"non-monotonic step progression {s0!r} -> {s1!r}")

        def _predict_step(block_idx: int) -> tuple[str | None, str | None, str | None]:
            return (d0, tm0, str(i0 + step_delta * block_idx))

        return _predict_step

    raise ValueError(f"cannot infer time progression from {t0!r} to {t1!r}")


def _build_inferred_regular_entries(
    n_slots: int,
    stride: int,
    template: Sequence[Mapping[str, Any]],
    probed_cache: Mapping[int, dict[str, Any]],
    predict_time: Callable[[int], tuple[str | None, str | None, str | None]],
) -> list[dict[str, Any]]:
    k_per_time = len(template)
    n_times = n_slots // k_per_time
    out: list[dict[str, Any]] = []
    for block_idx in range(n_times):
        pred_date, pred_time, pred_step = predict_time(block_idx)
        for inner_idx in range(k_per_time):
            slot_idx = block_idx * k_per_time + inner_idx
            existing = probed_cache.get(slot_idx)
            if existing is not None:
                entry = dict(existing)
                entry["attrs"] = dict(existing.get("attrs", {}))
                entry.pop("_inferred", None)
                out.append(entry)
                continue
            tmpl = template[inner_idx]
            attrs = dict(tmpl.get("attrs", {}))
            if pred_date is not None:
                attrs["dataDate"] = int(pred_date) if pred_date.isdigit() else pred_date
            if pred_time is not None:
                attrs["dataTime"] = int(pred_time) if pred_time.isdigit() else pred_time
            if pred_step is not None:
                step_val: Any = int(pred_step) if pred_step.isdigit() else pred_step
                attrs["endStep"] = step_val
                attrs["startStep"] = step_val
                attrs["stepRange"] = pred_step
            out.append(
                {
                    "msg_index": slot_idx,
                    "offset": slot_idx * stride,
                    "length": tmpl["length"],
                    "short_name": tmpl.get("short_name"),
                    "param_id": tmpl.get("param_id"),
                    "type_of_level": tmpl.get("type_of_level"),
                    "level": tmpl.get("level"),
                    "date": pred_date,
                    "time": pred_time,
                    "step": pred_step,
                    "number": tmpl.get("number"),
                    "attrs": attrs,
                    "_inferred": True,
                }
            )
    return out


def _inspect_probe_bytes(
    hdr: bytes,
    offset: int,
    msg_index: int,
    *,
    prefer_local: bool,
    defs_list: list[str] | None,
    fetch_extra: Callable[[int, int], bytes] | None = None,
    total_file_bytes: int | None = None,
) -> dict[str, Any]:
    for step_i in range(4):
        needed = _gribx_rs.probe_prefix_needed_bytes(hdr)
        if needed is not None and int(needed) > len(hdr) and fetch_extra is not None:
            extra_end = offset + int(needed) - 1
            if total_file_bytes is not None:
                extra_end = min(extra_end, total_file_bytes - 1)
            if extra_end >= offset + len(hdr):
                hdr = hdr + fetch_extra(offset + len(hdr), extra_end)
        try:
            info = _gribx_rs.inspect_grib_prefix(
                hdr,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                include_coords=False,
            )
            return _entry_from_prefix_info(msg_index, offset, info)
        except ValueError:
            if fetch_extra is None or step_i == 3:
                raise
            next_needed = _gribx_rs.probe_prefix_needed_bytes(hdr)
            if next_needed is not None and int(next_needed) > len(hdr):
                grow_target = int(next_needed)
            else:
                grow_target = max(len(hdr) * 4, 65536)
                if len(hdr) >= 16 and hdr[:4] == b"GRIB" and hdr[7] == 2:
                    grow_target = min(grow_target, int.from_bytes(hdr[8:16], "big"))
            extra_end = offset + grow_target - 1
            if total_file_bytes is not None:
                extra_end = min(extra_end, total_file_bytes - 1)
            if extra_end < offset + len(hdr):
                raise
            hdr = hdr + fetch_extra(offset + len(hdr), extra_end)
    raise RuntimeError("unreachable")


def _validate_probe_args(
    stride_bytes: int | Literal["auto"] | None,
    probe_bytes: int,
    max_probe_messages: int,
) -> tuple[int | Literal["auto"] | None, int, int]:
    if stride_bytes is not None and stride_bytes != "auto":
        if isinstance(stride_bytes, bool) or not isinstance(stride_bytes, int) or stride_bytes <= 0:
            raise ValueError(
                f"stride_bytes must be a positive integer, 'auto', or None, got {stride_bytes!r}"
            )
    p_bytes = int(probe_bytes)
    if p_bytes < 64:
        raise ValueError(f"probe_bytes must be >= 64, got {probe_bytes!r}")
    m_msgs = int(max_probe_messages)
    if m_msgs < 1:
        raise ValueError(f"max_probe_messages must be >= 1, got {max_probe_messages!r}")
    return stride_bytes, p_bytes, m_msgs


def _validate_fixed_stride_slot_entry(
    ent: dict[str, Any] | None,
    s_idx: int,
    fixed_stride: int,
) -> dict[str, Any]:
    if ent is None:
        raise ValueError(f"unexpected EOF probing slot {s_idx}")
    if int(ent["length"]) > fixed_stride:
        raise ValueError(f"slot {s_idx} length ({ent['length']}) exceeds stride_bytes ({fixed_stride})")
    return ent


def _collect_fixed_stride_slots(
    entry0: dict[str, Any],
    rest: Sequence[tuple[dict[str, Any] | None, bytes]],
    fixed_stride: int,
) -> list[dict[str, Any]]:
    entries = [entry0]
    for s_idx, (ent, _) in enumerate(rest, start=1):
        entries.append(_validate_fixed_stride_slot_entry(ent, s_idx, fixed_stride))
    return entries


def _probe_remote_index_sync_impl(
    url: str,
    *,
    stride_bytes: int | Literal["auto"] | None,
    probe_bytes: int,
    max_probe_messages: int,
    fetch_obj_range: Callable[[tuple[int, int]], bytes],
    get_total_bytes: Callable[[], int | None],
    prefer_local: bool,
    defs_list: list[str] | None,
    max_concurrency: int = 1,
    executor: concurrent.futures.ThreadPoolExecutor | None = None,
) -> tuple[list[dict[str, Any]], int | None]:
    stride_bytes, probe_bytes, max_probe_messages = _validate_probe_args(
        stride_bytes, probe_bytes, max_probe_messages
    )
    eff_workers = max(1, int(max_concurrency))
    owned_executor: concurrent.futures.ThreadPoolExecutor | None = None
    probed_by_slot: dict[int, dict[str, Any]] = {}

    def run_batch(fn: Callable[[int], _MapResT], items: Sequence[int]) -> list[_MapResT]:
        nonlocal owned_executor
        if not items or eff_workers <= 1 or len(items) <= 1:
            return [fn(item) for item in items]
        pool = executor
        if pool is None:
            if owned_executor is None:
                owned_executor = concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers)
            pool = owned_executor
        return _map_bounded_sync(items, fn, eff_workers, executor=pool)

    def fetch_window(off: int, length: int) -> bytes:
        tot = get_total_bytes()
        end = off + length - 1
        if tot is not None:
            if off >= tot:
                return b""
            end = min(end, tot - 1)
        if end < off:
            return b""
        return fetch_obj_range((off, end))

    def probe_at(
        off: int, msg_index: int, *, allow_pad_skip: bool = False
    ) -> tuple[dict[str, Any] | None, bytes]:
        hdr = fetch_window(off, probe_bytes)
        if not hdr:
            return None, b""
        if hdr[:4] != b"GRIB":
            if allow_pad_skip:
                pad = hdr.find(b"GRIB")
                if pad > 0 and all(b == 0 for b in hdr[:pad]):
                    off = off + pad
                    hdr = hdr[pad:]
                    if len(hdr) < probe_bytes:
                        extra = fetch_window(off + len(hdr), probe_bytes - len(hdr))
                        if extra:
                            hdr = hdr + extra
                elif all(b == 0 for b in hdr):
                    tot = get_total_bytes()
                    if tot is None or off + len(hdr) >= tot:
                        return None, b""
            if hdr[:4] != b"GRIB":
                raise ValueError(f"expected GRIB magic at offset {off}")

        entry = _inspect_probe_bytes(
            hdr,
            off,
            msg_index,
            prefer_local=prefer_local,
            defs_list=defs_list,
            fetch_extra=lambda s, e: fetch_obj_range((s, e)),
            total_file_bytes=get_total_bytes(),
        )
        return entry, hdr

    try:
        entry0, hdr0 = probe_at(0, 0)
        if entry0 is None:
            raise ValueError(f"empty remote GRIB object at {url!r}")
        probed_by_slot[0] = entry0
        msg0_len = int(entry0["length"])
        total_bytes = get_total_bytes()

        if total_bytes is not None and msg0_len == total_bytes:
            return [entry0], total_bytes

        fixed_stride: int | None = None
        n_slots: int | None = None

        if isinstance(stride_bytes, int):
            if msg0_len > stride_bytes:
                raise ValueError(f"message 0 length ({msg0_len}) exceeds fixed stride_bytes ({stride_bytes})")
            stride_val = stride_bytes
            fixed_stride = stride_val
            if total_bytes is not None:
                if total_bytes % stride_val != 0:
                    raise ValueError(
                        f"total_file_bytes ({total_bytes}) is not divisible by stride_bytes ({stride_val})"
                    )
                n_slots = total_bytes // stride_val
                check_slots = sorted({idx for idx in (1, n_slots // 2, n_slots - 1) if 0 < idx < n_slots})
                if check_slots:
                    magics = run_batch(lambda idx: fetch_window(idx * stride_val, 4), check_slots)
                    for s_idx, magic in zip(check_slots, magics):
                        if magic != b"GRIB":
                            raise ValueError(
                                f"expected GRIB magic at slot {s_idx} (offset {s_idx * stride_val})"
                            )
        elif stride_bytes == "auto" and total_bytes is not None:
            tail0 = hdr0[msg0_len:] if len(hdr0) > msg0_len else b""
            if len(tail0) < 4:
                tail0 = fetch_window(msg0_len, 4096)
            pad_idx = tail0.find(b"GRIB")
            if pad_idx != -1 and all(b == 0 for b in tail0[:pad_idx]):
                cand = msg0_len + pad_idx
                if cand > 0 and total_bytes % cand == 0:
                    n_cand = total_bytes // cand
                    check_slots = sorted({idx for idx in (1, n_cand // 2, n_cand - 1) if 0 < idx < n_cand})
                    magics = (
                        run_batch(lambda idx: fetch_window(idx * cand, 4), check_slots) if check_slots else []
                    )
                    if all(m == b"GRIB" for m in magics):
                        fixed_stride = cand
                        n_slots = n_cand

        if fixed_stride is not None:
            fs = fixed_stride

            def probe_slot(s_idx: int) -> tuple[dict[str, Any] | None, bytes]:
                return probe_at(s_idx * fs, s_idx)

            if n_slots is None:
                # No total_bytes exposed (e.g. custom headerless fetcher): probe sequentially by stride
                entries = [entry0]
                for s_idx in range(1, max_probe_messages):
                    ent, _ = probe_slot(s_idx)
                    if ent is None:
                        break
                    if int(ent["length"]) > fs:
                        raise ValueError(f"slot {s_idx} length ({ent['length']}) exceeds stride_bytes ({fs})")
                    entries.append(ent)
                return entries, get_total_bytes()

            if n_slots <= max_probe_messages:
                rest = run_batch(probe_slot, list(range(1, n_slots)))
                return _collect_fixed_stride_slots(entry0, rest, fs), total_bytes

            def get_slot(s_idx: int) -> dict[str, Any]:
                cached = probed_by_slot.get(s_idx)
                if cached is not None:
                    return cached
                ent, _ = probe_slot(s_idx)
                valid = _validate_fixed_stride_slot_entry(ent, s_idx, fs)
                probed_by_slot[s_idx] = valid
                return valid

            def ensure_slots(indices: Sequence[int]) -> None:
                missing = [idx for idx in dict.fromkeys(indices) if idx not in probed_by_slot]
                if not missing:
                    return
                res = run_batch(probe_slot, missing)
                for idx, (ent, _) in zip(missing, res):
                    probed_by_slot[idx] = _validate_fixed_stride_slot_entry(ent, idx, fs)

            t0 = _regular_time_key(entry0)
            lo = 0
            hi = 1
            while hi < n_slots:
                if _regular_time_key(get_slot(hi)) != t0:
                    break
                lo = hi
                hi *= 2
            if hi >= n_slots:
                if _regular_time_key(get_slot(n_slots - 1)) == t0:
                    raise ValueError(
                        "cannot infer regular structure: all slots share the same time key and exceed max_probe_messages"
                    )
                hi = n_slots - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if _regular_time_key(get_slot(mid)) == t0:
                    lo = mid
                else:
                    hi = mid
            slots_per_time = hi
            if slots_per_time <= 0 or slots_per_time >= n_slots:
                raise ValueError(f"cannot infer regular structure with slots_per_time={slots_per_time}")
            if n_slots % slots_per_time != 0:
                raise ValueError(
                    f"irregular fixed-stride structure: n_slots={n_slots} not divisible by slots_per_time={slots_per_time}"
                )
            if slots_per_time > max(max_probe_messages * 16, 4096):
                raise ValueError(f"slots_per_time={slots_per_time} exceeds regular-structure probe budget")

            ensure_slots(list(range(1, slots_per_time)))
            template = [probed_by_slot[j] for j in range(slots_per_time)]
            for j, ent in enumerate(template):
                if _regular_time_key(ent) != t0:
                    raise ValueError(f"irregular time key at slot {j} within first block")

            first_b1 = get_slot(slots_per_time)
            if (
                _regular_var_key(first_b1) != _regular_var_key(template[0])
                or first_b1["length"] != template[0]["length"]
            ):
                raise ValueError("irregular inner variable cycle at second time block")
            predict_time = _compute_time_progression(t0, _regular_time_key(first_b1))

            n_times = n_slots // slots_per_time
            anchor_blocks = sorted({b for b in (1, 2, n_times // 2, n_times - 1) if 1 <= b < n_times})
            anchor_inners = sorted({0, slots_per_time // 2, slots_per_time - 1})
            ensure_slots([b * slots_per_time + j for b in anchor_blocks for j in anchor_inners])
            for b in anchor_blocks:
                expected_t = predict_time(b)
                for j in anchor_inners:
                    ent = probed_by_slot[b * slots_per_time + j]
                    if _regular_var_key(ent) != _regular_var_key(template[j]):
                        raise ValueError(f"irregular variable at block {b}, inner slot {j}")
                    if _regular_time_key(ent) != expected_t:
                        raise ValueError(f"irregular time at block {b}, inner slot {j}: {ent!r}")
                    if ent["length"] != template[j]["length"]:
                        raise ValueError(f"irregular message length at block {b}, inner slot {j}")

            return (
                _build_inferred_regular_entries(n_slots, fs, template, probed_by_slot, predict_time),
                total_bytes,
            )

        # Variable-stride sequential header-hop
        entries = [entry0]
        offset = int(entry0["offset"]) + msg0_len
        while len(entries) < max_probe_messages:
            tot = get_total_bytes()
            if tot is not None and offset >= tot:
                break
            ent, _ = probe_at(offset, len(entries), allow_pad_skip=True)
            if ent is None:
                break
            entries.append(ent)
            offset = int(ent["offset"]) + int(ent["length"])
        return entries, get_total_bytes()
    finally:
        if owned_executor is not None:
            owned_executor.shutdown(wait=True)


def probe_remote_index(
    url: str,
    stride_bytes: int | Literal["auto"] | None = None,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    prefer_local: bool = False,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    max_concurrency: int | None = None,
) -> list[dict[str, Any]]:
    """Discover GRIB message offsets and metadata via HTTP Range header probes without sidecars.

    When ``max_concurrency`` is ``None`` (default), the built-in HTTP client uses up to
    ``8`` concurrent Range requests for fixed-stride probing, while custom synchronous
    ``fetcher`` callables default to ``1`` (single-threaded) unless an explicit
    ``max_concurrency >= 1`` is set.
    """
    eff_max_concurrency = _resolve_sync_max_concurrency(
        max_concurrency,
        has_custom_fetcher=fetcher is not None,
    )
    http_client = (
        _ThreadSafeHttpKeepAlivePool(
            _effective_timeout(connect_timeout, read_timeout),
            allow_env_proxy,
            max_size=eff_max_concurrency,
        )
        if fetcher is None
        else None
    )
    observed_total: list[int | None] = [None]
    state_lock = threading.Lock()
    defs_list = defs_list_or_none(definitions_path)

    def get_total_bytes() -> int | None:
        with state_lock:
            return observed_total[0]

    def fetch_obj_range(byte_range: tuple[int, int]) -> bytes:
        if fetcher is not None:
            return _invoke_sync_fetcher_with_retry(
                fetcher,
                url,
                byte_range,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
            )
        assert http_client is not None
        body, status, hdrs = http_client.fetch_with_meta(
            url,
            byte_range,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        tot = _extract_total_bytes_from_headers(status, hdrs, len(body))
        if tot is not None:
            with state_lock:
                observed_total[0] = tot
        return body

    try:
        entries, _ = _probe_remote_index_sync_impl(
            url,
            stride_bytes=stride_bytes,
            probe_bytes=probe_bytes,
            max_probe_messages=max_probe_messages,
            fetch_obj_range=fetch_obj_range,
            get_total_bytes=get_total_bytes,
            prefer_local=prefer_local,
            defs_list=defs_list,
            max_concurrency=eff_max_concurrency,
        )
        return entries
    finally:
        if http_client is not None:
            http_client.close()


async def _probe_remote_index_async_impl(
    url: str,
    *,
    stride_bytes: int | Literal["auto"] | None,
    probe_bytes: int,
    max_probe_messages: int,
    fetch_obj_range: Callable[[tuple[int, int]], Any],
    get_total_bytes: Callable[[], int | None],
    prefer_local: bool,
    defs_list: list[str] | None,
) -> tuple[list[dict[str, Any]], int | None]:
    stride_bytes, probe_bytes, max_probe_messages = _validate_probe_args(
        stride_bytes, probe_bytes, max_probe_messages
    )
    probed_by_slot: dict[int, dict[str, Any]] = {}

    async def fetch_window(off: int, length: int) -> bytes:
        tot = get_total_bytes()
        end = off + length - 1
        if tot is not None:
            if off >= tot:
                return b""
            end = min(end, tot - 1)
        if end < off:
            return b""
        return await fetch_obj_range((off, end))

    async def probe_at(
        off: int, msg_index: int, *, allow_pad_skip: bool = False
    ) -> tuple[dict[str, Any] | None, bytes]:
        hdr = await fetch_window(off, probe_bytes)
        if not hdr:
            return None, b""
        if hdr[:4] != b"GRIB":
            if allow_pad_skip:
                pad = hdr.find(b"GRIB")
                if pad > 0 and all(b == 0 for b in hdr[:pad]):
                    off = off + pad
                    hdr = hdr[pad:]
                    if len(hdr) < probe_bytes:
                        extra = await fetch_window(off + len(hdr), probe_bytes - len(hdr))
                        if extra:
                            hdr = hdr + extra
                elif all(b == 0 for b in hdr):
                    tot = get_total_bytes()
                    if tot is None or off + len(hdr) >= tot:
                        return None, b""
            if hdr[:4] != b"GRIB":
                raise ValueError(f"expected GRIB magic at offset {off}")

        tot = get_total_bytes()
        for step_i in range(4):
            needed = _gribx_rs.probe_prefix_needed_bytes(hdr)
            if needed is not None and int(needed) > len(hdr):
                extra_end = off + int(needed) - 1
                if tot is not None:
                    extra_end = min(extra_end, tot - 1)
                if extra_end >= off + len(hdr):
                    hdr = hdr + await fetch_obj_range((off + len(hdr), extra_end))
            try:
                info = _gribx_rs.inspect_grib_prefix(
                    hdr,
                    prefer_local=prefer_local,
                    definitions_path=defs_list,
                    include_coords=False,
                )
                return _entry_from_prefix_info(msg_index, off, info), hdr
            except ValueError:
                if step_i == 3:
                    raise
                next_needed = _gribx_rs.probe_prefix_needed_bytes(hdr)
                if next_needed is not None and int(next_needed) > len(hdr):
                    grow_target = int(next_needed)
                else:
                    grow_target = max(len(hdr) * 4, 65536)
                    if len(hdr) >= 16 and hdr[:4] == b"GRIB" and hdr[7] == 2:
                        grow_target = min(grow_target, int.from_bytes(hdr[8:16], "big"))
                extra_end = off + grow_target - 1
                if tot is not None:
                    extra_end = min(extra_end, tot - 1)
                if extra_end < off + len(hdr):
                    raise
                hdr = hdr + await fetch_obj_range((off + len(hdr), extra_end))
        raise RuntimeError("unreachable")

    entry0, hdr0 = await probe_at(0, 0)
    if entry0 is None:
        raise ValueError(f"empty remote GRIB object at {url!r}")
    probed_by_slot[0] = entry0
    msg0_len = int(entry0["length"])
    total_bytes = get_total_bytes()

    if total_bytes is not None and msg0_len == total_bytes:
        return [entry0], total_bytes

    fixed_stride: int | None = None
    n_slots: int | None = None

    if isinstance(stride_bytes, int):
        if msg0_len > stride_bytes:
            raise ValueError(f"message 0 length ({msg0_len}) exceeds fixed stride_bytes ({stride_bytes})")
        fixed_stride = stride_bytes
        if total_bytes is not None:
            if total_bytes % fixed_stride != 0:
                raise ValueError(
                    f"total_file_bytes ({total_bytes}) is not divisible by stride_bytes ({fixed_stride})"
                )
            n_slots = total_bytes // fixed_stride
            check_slots = sorted({idx for idx in (1, n_slots // 2, n_slots - 1) if 0 < idx < n_slots})
            if check_slots:
                magics = await asyncio.gather(*(fetch_window(idx * fixed_stride, 4) for idx in check_slots))
                for s_idx, magic in zip(check_slots, magics):
                    if magic != b"GRIB":
                        raise ValueError(
                            f"expected GRIB magic at slot {s_idx} (offset {s_idx * fixed_stride})"
                        )
    elif stride_bytes == "auto" and total_bytes is not None:
        tail0 = hdr0[msg0_len:] if len(hdr0) > msg0_len else b""
        if len(tail0) < 4:
            tail0 = await fetch_window(msg0_len, 4096)
        pad_idx = tail0.find(b"GRIB")
        if pad_idx != -1 and all(b == 0 for b in tail0[:pad_idx]):
            cand = msg0_len + pad_idx
            if cand > 0 and total_bytes % cand == 0:
                n_cand = total_bytes // cand
                check_slots = sorted({idx for idx in (1, n_cand // 2, n_cand - 1) if 0 < idx < n_cand})
                magics = (
                    await asyncio.gather(*(fetch_window(idx * cand, 4) for idx in check_slots))
                    if check_slots
                    else []
                )
                if all(m == b"GRIB" for m in magics):
                    fixed_stride = cand
                    n_slots = n_cand

    if fixed_stride is not None:
        if n_slots is None:
            entries = [entry0]
            for s_idx in range(1, max_probe_messages):
                ent, _ = await probe_at(s_idx * fixed_stride, s_idx)
                if ent is None:
                    break
                if int(ent["length"]) > fixed_stride:
                    raise ValueError(
                        f"slot {s_idx} length ({ent['length']}) exceeds stride_bytes ({fixed_stride})"
                    )
                entries.append(ent)
            return entries, get_total_bytes()

        if n_slots <= max_probe_messages:
            rest = await asyncio.gather(
                *(probe_at(s_idx * fixed_stride, s_idx) for s_idx in range(1, n_slots))
            )
            return _collect_fixed_stride_slots(entry0, rest, fixed_stride), total_bytes

        async def get_slot(s_idx: int) -> dict[str, Any]:
            cached = probed_by_slot.get(s_idx)
            if cached is not None:
                return cached
            ent, _ = await probe_at(s_idx * fixed_stride, s_idx)
            valid = _validate_fixed_stride_slot_entry(ent, s_idx, fixed_stride)
            probed_by_slot[s_idx] = valid
            return valid

        async def ensure_slots(indices: Sequence[int]) -> None:
            missing = [idx for idx in dict.fromkeys(indices) if idx not in probed_by_slot]
            if not missing:
                return
            res = await asyncio.gather(*(probe_at(idx * fixed_stride, idx) for idx in missing))
            for idx, (ent, _) in zip(missing, res):
                probed_by_slot[idx] = _validate_fixed_stride_slot_entry(ent, idx, fixed_stride)

        t0 = _regular_time_key(entry0)
        lo = 0
        hi = 1
        while hi < n_slots:
            if _regular_time_key(await get_slot(hi)) != t0:
                break
            lo = hi
            hi *= 2
        if hi >= n_slots:
            if _regular_time_key(await get_slot(n_slots - 1)) == t0:
                raise ValueError(
                    "cannot infer regular structure: all slots share the same time key and exceed max_probe_messages"
                )
            hi = n_slots - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _regular_time_key(await get_slot(mid)) == t0:
                lo = mid
            else:
                hi = mid
        slots_per_time = hi
        if slots_per_time <= 0 or slots_per_time >= n_slots:
            raise ValueError(f"cannot infer regular structure with slots_per_time={slots_per_time}")
        if n_slots % slots_per_time != 0:
            raise ValueError(
                f"irregular fixed-stride structure: n_slots={n_slots} not divisible by slots_per_time={slots_per_time}"
            )
        if slots_per_time > max(max_probe_messages * 16, 4096):
            raise ValueError(f"slots_per_time={slots_per_time} exceeds regular-structure probe budget")

        await ensure_slots(list(range(1, slots_per_time)))
        template = [probed_by_slot[j] for j in range(slots_per_time)]
        for j, ent in enumerate(template):
            if _regular_time_key(ent) != t0:
                raise ValueError(f"irregular time key at slot {j} within first block")

        first_b1 = await get_slot(slots_per_time)
        if (
            _regular_var_key(first_b1) != _regular_var_key(template[0])
            or first_b1["length"] != template[0]["length"]
        ):
            raise ValueError("irregular inner variable cycle at second time block")
        predict_time = _compute_time_progression(t0, _regular_time_key(first_b1))

        n_times = n_slots // slots_per_time
        anchor_blocks = sorted({b for b in (1, 2, n_times // 2, n_times - 1) if 1 <= b < n_times})
        anchor_inners = sorted({0, slots_per_time // 2, slots_per_time - 1})
        await ensure_slots([b * slots_per_time + j for b in anchor_blocks for j in anchor_inners])
        for b in anchor_blocks:
            expected_t = predict_time(b)
            for j in anchor_inners:
                ent = probed_by_slot[b * slots_per_time + j]
                if _regular_var_key(ent) != _regular_var_key(template[j]):
                    raise ValueError(f"irregular variable at block {b}, inner slot {j}")
                if _regular_time_key(ent) != expected_t:
                    raise ValueError(f"irregular time at block {b}, inner slot {j}: {ent!r}")
                if ent["length"] != template[j]["length"]:
                    raise ValueError(f"irregular message length at block {b}, inner slot {j}")

        return (
            _build_inferred_regular_entries(n_slots, fixed_stride, template, probed_by_slot, predict_time),
            total_bytes,
        )

    entries = [entry0]
    offset = int(entry0["offset"]) + msg0_len
    while len(entries) < max_probe_messages:
        tot = get_total_bytes()
        if tot is not None and offset >= tot:
            break
        ent, _ = await probe_at(offset, len(entries), allow_pad_skip=True)
        if ent is None:
            break
        entries.append(ent)
        offset = int(ent["offset"]) + int(ent["length"])
    return entries, get_total_bytes()


async def probe_remote_index_async(
    url: str,
    stride_bytes: int | Literal["auto"] | None = None,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    session: Any = None,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    prefer_local: bool = False,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
) -> list[dict[str, Any]]:
    """Async counterpart to :func:`probe_remote_index` with bounded concurrency."""
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    req_timeout = _effective_timeout(connect_timeout, read_timeout)
    observed_total: list[int | None] = [None]
    redirect_cache: dict[str, str] = {}
    defs_list = defs_list_or_none(definitions_path)

    async def fetch_obj_range(byte_range: tuple[int, int]) -> bytes:
        async with sem:
            if fetcher is not None:
                return await _invoke_async_fetcher_with_retry(
                    fetcher,
                    url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    req_timeout=req_timeout,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                )
            if session is not None:
                data, status, hdrs = await _fetch_session_async_with_meta(
                    session,
                    url,
                    byte_range,
                    req_timeout=req_timeout,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                    redirect_cache=redirect_cache,
                )
                tot = _extract_total_bytes_from_headers(status, hdrs, len(data))
                if tot is not None:
                    observed_total[0] = tot
                return data

            def _sync_call() -> tuple[bytes, int, dict[str, str]]:
                return _fetch_http_sync_with_meta(
                    url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    allow_env_proxy=allow_env_proxy,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                    redirect_cache=redirect_cache,
                )

            data, status, hdrs = await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=req_timeout)
            tot = _extract_total_bytes_from_headers(status, hdrs, len(data))
            if tot is not None:
                observed_total[0] = tot
            return data

    entries, _ = await _probe_remote_index_async_impl(
        url,
        stride_bytes=stride_bytes,
        probe_bytes=probe_bytes,
        max_probe_messages=max_probe_messages,
        fetch_obj_range=fetch_obj_range,
        get_total_bytes=lambda: observed_total[0],
        prefer_local=prefer_local,
        defs_list=defs_list,
    )
    return entries


def _resolve_remote_entries_sync(
    url: str,
    *,
    index_url: str | None,
    index_text: str | None,
    entries: Iterable[Mapping[str, Any]] | None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    stride_bytes: int | Literal["auto"] | None,
    header_probe: bool,
    probe_bytes: int,
    max_probe_messages: int,
    connect_timeout: float,
    read_timeout: float,
    max_retries: int,
    retry_backoff: float,
    allow_env_proxy: bool,
    fetcher: Callable[..., Any] | None,
    prefer_local: bool,
    defs_list: list[str] | None,
    fetch_fn: Callable[[str, tuple[int, int] | None], bytes],
    fetch_obj_range: Callable[[tuple[int, int]], bytes],
    observed_total: list[int | None],
    max_concurrency: int = 1,
    get_total_bytes: Callable[[], int | None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    idx_text_eff: str | None = None
    index_source: str
    raw_entries: list[dict[str, Any]]
    read_total = get_total_bytes if get_total_bytes is not None else (lambda: observed_total[0])

    if entries is not None:
        index_source = "entries"
        raw_entries = _normalize_entries(entries)
    elif index_text is not None:
        index_source = "index_text"
        idx_text_eff = index_text
        raw_entries = parse_index(idx_text_eff)
    elif index_url is not None:
        index_source = "index_url"
        idx_text_eff = fetch_fn(index_url, None).decode("utf-8")
        raw_entries = parse_index(idx_text_eff)
    elif stride_bytes is not None:
        index_source = "probe"
        raw_entries, _ = _probe_remote_index_sync_impl(
            url,
            stride_bytes=stride_bytes,
            probe_bytes=probe_bytes,
            max_probe_messages=max_probe_messages,
            fetch_obj_range=fetch_obj_range,
            get_total_bytes=read_total,
            prefer_local=prefer_local,
            defs_list=defs_list,
            max_concurrency=max_concurrency,
        )
    else:
        last_err: Exception | None = None
        for cand in _candidate_index_urls(url):
            try:
                idx_text_eff = fetch_fn(cand, None).decode("utf-8")
                break
            except Exception as exc:
                if not _is_missing_index_error(exc):
                    raise
                last_err = exc
        if idx_text_eff is not None:
            index_source = "sidecar"
            raw_entries = parse_index(idx_text_eff)
        elif header_probe:
            index_source = "probe"
            raw_entries, _ = _probe_remote_index_sync_impl(
                url,
                stride_bytes=None,
                probe_bytes=probe_bytes,
                max_probe_messages=max_probe_messages,
                fetch_obj_range=fetch_obj_range,
                get_total_bytes=read_total,
                prefer_local=prefer_local,
                defs_list=defs_list,
                max_concurrency=max_concurrency,
            )
        else:
            assert last_err is not None
            raise _missing_sidecar_error(url, last_err) from last_err

    if observed_total[0] is None and any(e.get("length") is None for e in raw_entries):
        observed_total[0] = _probe_content_length_sync(
            url,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            fetcher=fetcher,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
    matched = _finalize_entries(
        idx_text_eff,
        filter_by_keys,
        observed_total[0],
        entries=raw_entries,
    )
    return raw_entries, matched, index_source


async def _resolve_remote_entries_async(
    url: str,
    *,
    index_url: str | None,
    index_text: str | None,
    entries: Iterable[Mapping[str, Any]] | None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    stride_bytes: int | Literal["auto"] | None,
    header_probe: bool,
    probe_bytes: int,
    max_probe_messages: int,
    connect_timeout: float,
    read_timeout: float,
    req_timeout: float,
    max_retries: int,
    retry_backoff: float,
    allow_env_proxy: bool,
    fetcher: Callable[..., Any] | None,
    session: Any,
    prefer_local: bool,
    defs_list: list[str] | None,
    fetch_fn: Callable[[str, tuple[int, int] | None], Any],
    fetch_obj_range: Callable[[tuple[int, int]], Any],
    observed_total: list[int | None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    idx_text_eff: str | None = None
    index_source: str
    raw_entries: list[dict[str, Any]]

    if entries is not None:
        index_source = "entries"
        raw_entries = _normalize_entries(entries)
    elif index_text is not None:
        index_source = "index_text"
        idx_text_eff = index_text
        raw_entries = parse_index(idx_text_eff)
    elif index_url is not None:
        index_source = "index_url"
        idx_text_eff = (await fetch_fn(index_url, None)).decode("utf-8")
        raw_entries = parse_index(idx_text_eff)
    elif stride_bytes is not None:
        index_source = "probe"
        raw_entries, _ = await _probe_remote_index_async_impl(
            url,
            stride_bytes=stride_bytes,
            probe_bytes=probe_bytes,
            max_probe_messages=max_probe_messages,
            fetch_obj_range=fetch_obj_range,
            get_total_bytes=lambda: observed_total[0],
            prefer_local=prefer_local,
            defs_list=defs_list,
        )
    else:
        last_err: Exception | None = None
        for cand in _candidate_index_urls(url):
            try:
                idx_text_eff = (await fetch_fn(cand, None)).decode("utf-8")
                break
            except Exception as exc:
                if not _is_missing_index_error(exc):
                    raise
                last_err = exc
        if idx_text_eff is not None:
            index_source = "sidecar"
            raw_entries = parse_index(idx_text_eff)
        elif header_probe:
            index_source = "probe"
            raw_entries, _ = await _probe_remote_index_async_impl(
                url,
                stride_bytes=None,
                probe_bytes=probe_bytes,
                max_probe_messages=max_probe_messages,
                fetch_obj_range=fetch_obj_range,
                get_total_bytes=lambda: observed_total[0],
                prefer_local=prefer_local,
                defs_list=defs_list,
            )
        else:
            assert last_err is not None
            raise _missing_sidecar_error(url, last_err) from last_err

    if observed_total[0] is None and any(e.get("length") is None for e in raw_entries):
        if session is not None and fetcher is None:
            await fetch_obj_range((0, 0))
        else:
            observed_total[0] = await asyncio.wait_for(
                asyncio.to_thread(
                    _probe_content_length_sync,
                    url,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    allow_env_proxy=allow_env_proxy,
                    fetcher=fetcher,
                    max_retries=max_retries,
                    retry_backoff=retry_backoff,
                ),
                timeout=req_timeout,
            )
    matched = _finalize_entries(
        idx_text_eff,
        filter_by_keys,
        observed_total[0],
        entries=raw_entries,
    )
    return raw_entries, matched, index_source


def _resolve_values_dtype_spec(dataset_kwargs: Mapping[str, Any]) -> tuple[Any, np.dtype[Any]]:
    import numpy as np

    from . import hypercube

    backend_kw = dataset_kwargs.get("backend_kwargs") or {}
    raw = dataset_kwargs.get("values_dtype")
    if raw is None and isinstance(backend_kw, Mapping):
        raw = backend_kw.get("values_dtype")
    if raw is None:
        raw = np.float32
    return raw, hypercube.resolve_values_dtype(raw)


def _finalize_full_fetch_sync(
    matched: Sequence[Mapping[str, Any]],
    matched_raw: Sequence[Mapping[str, Any]],
    spans: Sequence[tuple[int, int, int]],
    chunk_spans: Sequence[tuple[int, int]],
    coalesced: Sequence[Mapping[str, Any]],
    buffers: list[bytes],
    *,
    msg_total_bytes: int,
    filter_by_keys: Any,
    dataset_kwargs: Mapping[str, Any],
    stats_out: list[Any] | None,
) -> xr.Dataset:
    bytes_read = sum(len(b) for b in buffers)
    msg_views = _extract_coalesced_views(coalesced, buffers)
    msg_chunks: list[bytes | memoryview] = [msg_views[i] for i in range(len(matched))]
    del msg_views, buffers
    ds = _open_from_chunks_and_slice(
        msg_chunks,
        filter_by_keys,
        dataset_kwargs,
        matched_entries=matched_raw,
        chunk_spans=chunk_spans,
    )
    _record_jump_stats(
        stats_out,
        bytes_read,
        msg_total_bytes,
        len(spans),
        len(coalesced),
        "full_fetch",
    )
    return ds


def _write_coalesced_window_items(
    fh: Any,
    window_items: Sequence[Mapping[str, Any]],
    buffers: list[bytes],
    unique_entries: Sequence[Mapping[str, Any]],
    *,
    validate: bool,
    strict: bool,
    prefer_local: bool,
    defs_list: list[str] | None,
    probe_bytes: int,
) -> tuple[int, int]:
    dl_bytes = 0
    wr_bytes = 0
    for cr_idx, cr in enumerate(window_items):
        buf = buffers[cr_idx]
        buffers[cr_idx] = b""
        dl_bytes += len(buf)
        wr_bytes += _write_coalesced_chunk_items(
            fh,
            cr,
            buf,
            unique_entries,
            validate=validate,
            strict=strict,
            prefer_local=prefer_local,
            defs_list=defs_list,
            probe_bytes=probe_bytes,
        )
        del buf
    return dl_bytes, wr_bytes


def open_remote(
    url: str,
    index_url: str | None = None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    *,
    index_text: str | None = None,
    entries: Iterable[Mapping[str, Any]] | None = None,
    stride_bytes: int | Literal["auto"] | None = None,
    header_probe: bool = False,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    jump_info: Any = None,
    jump_info_url: str | None = None,
    prefix_bytes: int = _DEFAULT_PREFIX_BYTES,
    stats_out: list[Any] | None = None,
    max_concurrency: int | None = None,
    **dataset_kwargs: Any,
) -> xr.Dataset:
    """Open a remote GRIB2/GRIB1 object via HTTP Range requests using ``.index`` / ``.idx`` sidecars or header probes.

    When ``lat_slice`` or ``lon_slice`` is specified, only message header prefixes
    are pulled first; for fixed-width packings (Simple ``5.0`` / IEEE ``5.4`` with or
    without a Section 6 bitmap), only the compact bitmap (if needed) and coalesced
    Section 7 spans are downloaded. With opt-in ``jump_info`` / ``jump_info_url``,
    CCSDS (``5.42``) and Complex (``5.2``/``5.3``) messages also perform partial jumps.

    When ``max_concurrency`` is ``None`` (default), the built-in HTTP client uses up to
    ``8`` concurrent Range requests, while custom synchronous ``fetcher`` callables
    default to ``1`` (single-threaded) unless an explicit ``max_concurrency >= 1`` is set.
    """
    import numpy as np

    eff_max_concurrency = _resolve_sync_max_concurrency(
        max_concurrency,
        has_custom_fetcher=fetcher is not None,
    )

    http_client = (
        _ThreadSafeHttpKeepAlivePool(
            _effective_timeout(connect_timeout, read_timeout),
            allow_env_proxy,
            max_size=eff_max_concurrency,
        )
        if fetcher is None
        else None
    )
    observed_total: list[int | None] = [None]
    state_lock = threading.Lock()
    executor: concurrent.futures.ThreadPoolExecutor | None = None
    backend_kw = dataset_kwargs.get("backend_kwargs") or {}
    prefer_local = bool(dataset_kwargs.get("prefer_local", backend_kw.get("prefer_local", False)))
    defs_list = defs_list_or_none(
        dataset_kwargs.get("definitions_path", backend_kw.get("definitions_path", None))
    )

    def fetch(target_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if fetcher is not None:
            return _invoke_sync_fetcher_with_retry(
                fetcher,
                target_url,
                byte_range,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
            )
        assert http_client is not None
        body, status, hdrs = http_client.fetch_with_meta(
            target_url,
            byte_range,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        if target_url == url:
            tot = _extract_total_bytes_from_headers(status, hdrs, len(body))
            if tot is not None:
                with state_lock:
                    observed_total[0] = tot
        return body

    try:
        _, matched_raw, _ = _resolve_remote_entries_sync(
            url,
            index_url=index_url,
            index_text=index_text,
            entries=entries,
            filter_by_keys=filter_by_keys,
            stride_bytes=stride_bytes,
            header_probe=header_probe,
            probe_bytes=probe_bytes,
            max_probe_messages=max_probe_messages,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            allow_env_proxy=allow_env_proxy,
            fetcher=fetcher,
            prefer_local=prefer_local,
            defs_list=defs_list,
            fetch_fn=fetch,
            fetch_obj_range=lambda rng: fetch(url, rng),
            observed_total=observed_total,
            max_concurrency=eff_max_concurrency,
            get_total_bytes=lambda: _read_observed_total(state_lock, observed_total),
        )
        is_sliced = lat_slice is not None or lon_slice is not None
        matched = [dict(e) for e in _deduplicate_matched_spans(matched_raw, include_sub_index=is_sliced)]
        msg_total_bytes = sum(int(e["length"]) for e in matched)
        eff_chunk_bytes = _resolve_effective_chunk_bytes(max_chunk_bytes)
        avg_msg_bytes = msg_total_bytes // max(1, len(matched))
        window: int | None = 1 if eff_max_concurrency <= 1 else None

        def fetch_coalesced(coalesced: Sequence[Mapping[str, Any]]) -> list[bytes]:
            nonlocal executor, window
            if eff_max_concurrency <= 1 or len(coalesced) <= 1:
                return _fetch_coalesced_sync(
                    coalesced,
                    lambda rng: fetch(url, rng),
                    1,
                )
            if window is None:
                window = _resolve_remote_window(
                    eff_max_concurrency,
                    eff_chunk_bytes,
                    message_count=max(len(matched), len(coalesced)),
                    compressed_bytes_per_message=avg_msg_bytes,
                )
            if window > 1 and executor is None:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=window)
            return _fetch_coalesced_sync(
                coalesced,
                lambda rng: fetch(url, rng),
                window,
                executor=executor,
            )

        eff_ji_input = jump_info
        if eff_ji_input is None and jump_info_url is not None:
            eff_ji_input = fetch(jump_info_url, None).decode("utf-8")
        resolved_ji = _resolve_jump_info_map(eff_ji_input, matched)

        decode_times = bool(dataset_kwargs.get("decode_times", True))
        raw_values_dtype, values_dtype = _resolve_values_dtype_spec(dataset_kwargs)
        dtype_str = "float64" if values_dtype == np.dtype("float64") else "float32"

        if not is_sliced:
            spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(matched)]
            chunk_spans = [(int(e["offset"]), int(e["length"])) for e in matched]
            coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes)
            buffers = fetch_coalesced(coalesced)
            return _finalize_full_fetch_sync(
                matched,
                matched_raw,
                spans,
                chunk_spans,
                coalesced,
                buffers,
                msg_total_bytes=msg_total_bytes,
                filter_by_keys=filter_by_keys,
                dataset_kwargs=dataset_kwargs,
                stats_out=stats_out,
            )

        prefix_spans = [
            (i, int(e["offset"]), _initial_prefix_len(e, resolved_ji.get(i), prefix_bytes))
            for i, e in enumerate(matched)
        ]
        prefix_coalesced = coalesce_ranges(
            prefix_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes
        )
        pref_buffers = fetch_coalesced(prefix_coalesced)
        bytes_read = sum(len(b) for b in pref_buffers)
        prefixes = _extract_coalesced_items(prefix_coalesced, pref_buffers)

        for _ in range(_MAX_PREFIX_PROBE_PASSES):
            bmp_tail_spans = _collect_bitmap_tail_spans(matched, prefixes)
            if not bmp_tail_spans:
                break
            bmp_coalesced = coalesce_ranges(
                bmp_tail_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes
            )
            bmp_buffers = fetch_coalesced(bmp_coalesced)
            bytes_read += sum(len(b) for b in bmp_buffers)
            bmp_tails = _extract_coalesced_items(bmp_coalesced, bmp_buffers)
            if not bmp_tails:
                break
            for idx, tail_bytes in bmp_tails.items():
                prefixes[idx] = prefixes[idx] + tail_bytes

        plan = _plan_sliced_pull(
            matched,
            prefixes,
            lat_slice,
            lon_slice,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=eff_chunk_bytes,
            resolved_ji=resolved_ji,
            prefer_local=prefer_local,
            definitions_path=defs_list,
        )
        if plan is not None:
            data_buffers = fetch_coalesced(plan[5])
            return _finalize_sliced_pull(
                matched,
                plan,
                prefixes,
                data_buffers,
                bytes_read=bytes_read,
                msg_total_bytes=msg_total_bytes,
                stats_out=stats_out,
                dtype_str=dtype_str,
                decode_times=decode_times,
                values_dtype=values_dtype,
                raw_values_dtype=raw_values_dtype,
                resolved_ji=resolved_ji,
            )

        tail_coalesced = _coalesce_tail_spans(
            matched,
            prefixes,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=eff_chunk_bytes,
        )
        tail_buffers = fetch_coalesced(tail_coalesced)
        return _finalize_tail_fallback(
            matched,
            prefixes,
            tail_coalesced,
            tail_buffers,
            bytes_read=bytes_read,
            msg_total_bytes=msg_total_bytes,
            prefix_coalesced_len=len(prefix_coalesced),
            filter_by_keys=filter_by_keys,
            dataset_kwargs=dataset_kwargs,
            lat_slice=lat_slice,
            lon_slice=lon_slice,
            stats_out=stats_out,
        )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if http_client is not None:
            http_client.close()


def open_remote_with_stats(*args: Any, **kwargs: Any) -> tuple[xr.Dataset, Any]:
    """Convenience wrapper around :func:`open_remote` returning ``(dataset, JumpStats)``."""
    stats_out: list[Any] = []
    kwargs["stats_out"] = stats_out
    ds = open_remote(*args, **kwargs)
    return ds, stats_out[0]


async def open_remote_async(
    url: str,
    index_url: str | None = None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    session: Any = None,
    *,
    index_text: str | None = None,
    entries: Iterable[Mapping[str, Any]] | None = None,
    stride_bytes: int | Literal["auto"] | None = None,
    header_probe: bool = False,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    jump_info: Any = None,
    jump_info_url: str | None = None,
    prefix_bytes: int = _DEFAULT_PREFIX_BYTES,
    stats_out: list[Any] | None = None,
    **dataset_kwargs: Any,
) -> xr.Dataset:
    """Async counterpart to :func:`open_remote` with bounded concurrency (``asyncio.Semaphore``)."""
    import numpy as np

    is_sliced = lat_slice is not None or lon_slice is not None
    eff_chunk_bytes = _resolve_effective_chunk_bytes(max_chunk_bytes)
    initial_msg_count = None if is_sliced else _known_entry_count(entries)
    window = _resolve_remote_window(
        max_concurrency,
        eff_chunk_bytes,
        message_count=initial_msg_count,
    )
    sem = asyncio.Semaphore(window)
    req_timeout = _effective_timeout(connect_timeout, read_timeout)
    observed_total: list[int | None] = [None]
    redirect_cache: dict[str, str] = {}
    backend_kw = dataset_kwargs.get("backend_kwargs") or {}
    prefer_local = bool(dataset_kwargs.get("prefer_local", backend_kw.get("prefer_local", False)))
    defs_list = defs_list_or_none(
        dataset_kwargs.get("definitions_path", backend_kw.get("definitions_path", None))
    )

    fetch_range = _make_async_range_fetcher(
        url,
        sem=sem,
        fetcher=fetcher,
        session=session,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        req_timeout=req_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        allow_env_proxy=allow_env_proxy,
        redirect_cache=redirect_cache,
        observed_total=observed_total,
    )

    async def gather_coalesced(coalesced: Sequence[Mapping[str, Any]]) -> list[bytes]:
        if not coalesced:
            return []
        buffers: list[bytes] = []
        w_size = max(1, window)
        for w_start in range(0, len(coalesced), w_size):
            batch = coalesced[w_start : w_start + w_size]
            buffers.extend(
                await asyncio.gather(
                    *(fetch_range(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in batch)
                )
            )
        return buffers

    _, matched_raw, _ = await _resolve_remote_entries_async(
        url,
        index_url=index_url,
        index_text=index_text,
        entries=entries,
        filter_by_keys=filter_by_keys,
        stride_bytes=stride_bytes,
        header_probe=header_probe,
        probe_bytes=probe_bytes,
        max_probe_messages=max_probe_messages,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        req_timeout=req_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        allow_env_proxy=allow_env_proxy,
        fetcher=fetcher,
        session=session,
        prefer_local=prefer_local,
        defs_list=defs_list,
        fetch_fn=fetch_range,
        fetch_obj_range=lambda rng: fetch_range(url, rng),
        observed_total=observed_total,
    )
    matched = [dict(e) for e in _deduplicate_matched_spans(matched_raw, include_sub_index=is_sliced)]
    msg_total_bytes = sum(int(e["length"]) for e in matched)
    avg_msg_bytes = msg_total_bytes // max(1, len(matched))
    window = _resolve_remote_window(
        max_concurrency,
        eff_chunk_bytes,
        message_count=None if is_sliced else len(matched),
        compressed_bytes_per_message=avg_msg_bytes,
    )

    eff_ji_input = jump_info
    if eff_ji_input is None and jump_info_url is not None:
        eff_ji_input = (await fetch_range(jump_info_url, None)).decode("utf-8")
    resolved_ji = _resolve_jump_info_map(eff_ji_input, matched)

    decode_times = bool(dataset_kwargs.get("decode_times", True))
    raw_values_dtype, values_dtype = _resolve_values_dtype_spec(dataset_kwargs)
    dtype_str = "float64" if values_dtype == np.dtype("float64") else "float32"

    if not is_sliced:
        spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(matched)]
        chunk_spans = [(int(e["offset"]), int(e["length"])) for e in matched]
        coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes)
        buffers = await gather_coalesced(coalesced)
        bytes_read = sum(len(b) for b in buffers)
        msg_views = _extract_coalesced_views(coalesced, buffers)
        msg_chunks: list[bytes | memoryview] = [msg_views[i] for i in range(len(matched))]
        del msg_views, buffers
        ds = await asyncio.to_thread(
            _open_from_chunks_and_slice,
            msg_chunks,
            filter_by_keys,
            dataset_kwargs,
            matched_entries=matched_raw,
            chunk_spans=chunk_spans,
        )
        _record_jump_stats(
            stats_out,
            bytes_read,
            msg_total_bytes,
            len(spans),
            len(coalesced),
            "full_fetch",
        )
        return ds

    prefix_spans = [
        (i, int(e["offset"]), _initial_prefix_len(e, resolved_ji.get(i), prefix_bytes))
        for i, e in enumerate(matched)
    ]
    prefix_coalesced = coalesce_ranges(
        prefix_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes
    )
    pref_buffers = await gather_coalesced(prefix_coalesced)
    bytes_read = sum(len(b) for b in pref_buffers)
    prefixes = _extract_coalesced_items(prefix_coalesced, pref_buffers)

    for _ in range(_MAX_PREFIX_PROBE_PASSES):
        bmp_tail_spans = await asyncio.to_thread(_collect_bitmap_tail_spans, matched, prefixes)
        if not bmp_tail_spans:
            break
        bmp_coalesced = coalesce_ranges(
            bmp_tail_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes
        )
        bmp_buffers = await gather_coalesced(bmp_coalesced)
        bytes_read += sum(len(b) for b in bmp_buffers)
        bmp_tails = _extract_coalesced_items(bmp_coalesced, bmp_buffers)
        if not bmp_tails:
            break
        for idx, tail_bytes in bmp_tails.items():
            prefixes[idx] = prefixes[idx] + tail_bytes

    plan = await asyncio.to_thread(
        _plan_sliced_pull,
        matched,
        prefixes,
        lat_slice,
        lon_slice,
        max_gap_bytes=max_gap_bytes,
        max_chunk_bytes=eff_chunk_bytes,
        resolved_ji=resolved_ji,
        prefer_local=prefer_local,
        definitions_path=defs_list,
    )
    if plan is not None:
        data_buffers = await gather_coalesced(plan[5])
        return await asyncio.to_thread(
            _finalize_sliced_pull,
            matched,
            plan,
            prefixes,
            data_buffers,
            bytes_read=bytes_read,
            msg_total_bytes=msg_total_bytes,
            stats_out=stats_out,
            dtype_str=dtype_str,
            decode_times=decode_times,
            values_dtype=values_dtype,
            raw_values_dtype=raw_values_dtype,
            resolved_ji=resolved_ji,
        )

    tail_coalesced = _coalesce_tail_spans(
        matched,
        prefixes,
        max_gap_bytes=max_gap_bytes,
        max_chunk_bytes=eff_chunk_bytes,
    )
    tail_buffers = await gather_coalesced(tail_coalesced) if tail_coalesced else []
    return await asyncio.to_thread(
        _finalize_tail_fallback,
        matched,
        prefixes,
        tail_coalesced,
        tail_buffers,
        bytes_read=bytes_read,
        msg_total_bytes=msg_total_bytes,
        prefix_coalesced_len=len(prefix_coalesced),
        filter_by_keys=filter_by_keys,
        dataset_kwargs=dataset_kwargs,
        lat_slice=lat_slice,
        lon_slice=lon_slice,
        stats_out=stats_out,
    )


async def open_remote_async_with_stats(*args: Any, **kwargs: Any) -> tuple[xr.Dataset, Any]:
    """Convenience async wrapper around :func:`open_remote_async` returning ``(dataset, JumpStats)``."""
    stats_out: list[Any] = []
    kwargs["stats_out"] = stats_out
    ds = await open_remote_async(*args, **kwargs)
    return ds, stats_out[0]


def _deduplicate_matched_spans(
    matched: Sequence[Mapping[str, Any]],
    *,
    include_sub_index: bool = False,
) -> list[Mapping[str, Any]]:
    seen: set[tuple[int, ...]] = set()
    unique: list[Mapping[str, Any]] = []
    for entry in matched:
        key: tuple[int, ...] = (
            (int(entry["offset"]), int(entry["length"]), _entry_sub_index(entry))
            if include_sub_index
            else (int(entry["offset"]), int(entry["length"]))
        )
        if key not in seen:
            seen.add(key)
            unique.append(entry)
    return unique


def _validate_downloaded_message(
    mv: memoryview,
    entry: Mapping[str, Any],
    *,
    validate: bool,
    strict: bool,
    prefer_local: bool,
    defs_list: list[str] | None,
    probe_bytes: int,
) -> None:
    ln = len(mv)
    if ln < 12 or bytes(mv[:4]) != b"GRIB" or bytes(mv[-4:]) != b"7777":
        raise ValueError(f"invalid GRIB message framing at offset {entry['offset']} (len={ln})")
    ed = mv[7]
    if ed == 2:
        if ln < 16 or int.from_bytes(mv[8:16], "big") != ln:
            raise ValueError(f"GRIB2 declared length mismatch at offset {entry['offset']}")
    if validate:
        rep = _gribx_rs.validate_grib_bytes(mv, strict=strict)
        if not rep.get("valid", False) or int(rep.get("message_count", 0)) != 1:
            raise ValueError(f"GRIB validation failed at offset {entry['offset']}: {rep.get('issues', [])!r}")
    if entry.get("_inferred"):
        pref_len = min(ln, max(probe_bytes, 4096))
        pref = bytes(mv[:pref_len])
        sub_idx = _entry_sub_index(entry)
        for _ in range(_MAX_PREFIX_PROBE_PASSES):
            needed = _rs_probe_prefix_needed_bytes(pref, sub_idx)
            if needed is None or int(needed) <= len(pref):
                break
            next_len = min(ln, int(needed))
            if next_len <= len(pref):
                break
            pref = bytes(mv[:next_len])
        try:
            info = _rs_inspect_grib_prefix(
                pref,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                include_coords=False,
                sub_index=sub_idx,
            )
        except ValueError:
            if len(pref) < ln:
                info = _rs_inspect_grib_prefix(
                    bytes(mv),
                    prefer_local=prefer_local,
                    definitions_path=defs_list,
                    include_coords=False,
                    sub_index=sub_idx,
                )
            else:
                raise
        if int(info["msg_len"]) != ln:
            raise ValueError(
                f"inferred GRIB length mismatch at offset {entry['offset']}: expected {ln}, got {info['msg_len']}"
            )
        actual = _entry_from_prefix_info(int(entry.get("msg_index", 0)), int(entry["offset"]), info)
        if _regular_var_key(actual) != _regular_var_key(entry) or _regular_time_key(
            actual
        ) != _regular_time_key(entry):
            raise ValueError(
                f"inferred GRIB header mismatch at offset {entry['offset']}: expected {entry!r}, got {actual!r}"
            )


def _write_coalesced_chunk_items(
    fh: Any,
    cr: Mapping[str, Any],
    buf: bytes,
    unique_entries: Sequence[Mapping[str, Any]],
    *,
    validate: bool,
    strict: bool,
    prefer_local: bool,
    defs_list: list[str] | None,
    probe_bytes: int,
) -> int:
    _validate_coalesced_buffer_len(cr, buf)
    written = 0
    mv_buf = memoryview(buf)
    try:
        for it in cr["items"]:
            eid = int(it["id"])
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            mv = mv_buf[rel : rel + ln]
            try:
                _validate_downloaded_message(
                    mv,
                    unique_entries[eid],
                    validate=validate,
                    strict=strict,
                    prefer_local=prefer_local,
                    defs_list=defs_list,
                    probe_bytes=probe_bytes,
                )
                fh.write(mv)
                written += ln
            finally:
                mv.release()
    finally:
        mv_buf.release()
    return written


def _build_transfer_stats(
    *,
    url: str,
    out_path: str,
    index_source: str,
    total_messages: int,
    matched_messages: int,
    written_messages: int,
    written_bytes: int,
    downloaded_bytes: int,
    full_object_bytes: int | None,
    range_requests: int,
    ranges_before_coalesce: int,
) -> dict[str, Any]:
    if full_object_bytes is not None:
        saved = max(0, int(full_object_bytes) - int(downloaded_bytes))
        bytes_saved: int | None = saved
        savings_ratio: float | None = (saved / full_object_bytes) if full_object_bytes > 0 else 0.0
    else:
        bytes_saved = None
        savings_ratio = None
    return {
        "url": str(url),
        "output": out_path,
        "index_source": index_source,
        "total_messages": total_messages,
        "matched_messages": matched_messages,
        "written_messages": written_messages,
        "written_bytes": written_bytes,
        "downloaded_bytes": downloaded_bytes,
        "full_object_bytes": full_object_bytes,
        "bytes_saved": bytes_saved,
        "savings_ratio": savings_ratio,
        "range_requests": range_requests,
        "ranges_before_coalesce": ranges_before_coalesce,
    }


def download_remote_grib(
    url: str,
    output: str | os.PathLike[str],
    *,
    index_url: str | None = None,
    index_text: str | None = None,
    entries: Iterable[Mapping[str, Any]] | None = None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None = None,
    stride_bytes: int | Literal["auto"] | None = None,
    header_probe: bool = False,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    max_concurrency: int | None = None,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    prefer_local: bool = False,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    validate: bool = True,
    strict: bool = False,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Selectively download matching GRIB messages via coalesced HTTP Range requests to ``output``.

    When ``max_concurrency`` is ``None`` (default), the built-in HTTP client uses up to
    ``8`` concurrent Range requests, while custom synchronous ``fetcher`` callables
    default to ``1`` (single-threaded) unless an explicit ``max_concurrency >= 1`` is set.
    """
    eff_max_concurrency = _resolve_sync_max_concurrency(
        max_concurrency,
        has_custom_fetcher=fetcher is not None,
    )
    out_path = os.fspath(output)
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    if not overwrite and os.path.exists(out_path):
        raise FileExistsError(f"output path already exists: {out_path!r}")

    http_client = (
        _ThreadSafeHttpKeepAlivePool(
            _effective_timeout(connect_timeout, read_timeout),
            allow_env_proxy,
            max_size=eff_max_concurrency,
        )
        if fetcher is None
        else None
    )
    observed_total: list[int | None] = [None]
    state_lock = threading.Lock()
    defs_list = defs_list_or_none(definitions_path)

    def fetch(target_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if fetcher is not None:
            return _invoke_sync_fetcher_with_retry(
                fetcher,
                target_url,
                byte_range,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
            )
        assert http_client is not None
        body, status, hdrs = http_client.fetch_with_meta(
            target_url,
            byte_range,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
        )
        if target_url == url:
            tot = _extract_total_bytes_from_headers(status, hdrs, len(body))
            if tot is not None:
                with state_lock:
                    observed_total[0] = tot
        return body

    try:
        all_entries, matched, index_source = _resolve_remote_entries_sync(
            url,
            index_url=index_url,
            index_text=index_text,
            entries=entries,
            filter_by_keys=filter_by_keys,
            stride_bytes=stride_bytes,
            header_probe=header_probe,
            probe_bytes=probe_bytes,
            max_probe_messages=max_probe_messages,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            allow_env_proxy=allow_env_proxy,
            fetcher=fetcher,
            prefer_local=prefer_local,
            defs_list=defs_list,
            fetch_fn=fetch,
            fetch_obj_range=lambda rng: fetch(url, rng),
            observed_total=observed_total,
            max_concurrency=eff_max_concurrency,
            get_total_bytes=lambda: _read_observed_total(state_lock, observed_total),
        )

        unique_entries = _deduplicate_matched_spans(matched)
        eff_chunk_bytes = _resolve_effective_chunk_bytes(max_chunk_bytes)
        spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(unique_entries)]
        coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes)
        if eff_max_concurrency <= 1 or len(coalesced) <= 1:
            window = 1
        else:
            avg_msg_bytes = sum(int(e["length"]) for e in unique_entries) // max(1, len(unique_entries))
            window = _resolve_remote_window(
                eff_max_concurrency,
                eff_chunk_bytes,
                message_count=len(unique_entries),
                compressed_bytes_per_message=avg_msg_bytes,
            )

        downloaded_bytes = 0
        written_bytes = 0
        fd, tmp_path = tempfile.mkstemp(prefix=".gribx_dl_", suffix=".tmp", dir=out_dir)
        try:
            with os.fdopen(fd, "wb") as fh, contextlib.ExitStack() as stack:
                pool = (
                    stack.enter_context(
                        concurrent.futures.ThreadPoolExecutor(max_workers=min(window, len(coalesced)))
                    )
                    if window > 1 and len(coalesced) > 1
                    else None
                )
                for w_start in range(0, len(coalesced), window):
                    window_items = coalesced[w_start : w_start + window]
                    buffers = _fetch_coalesced_sync(
                        window_items,
                        lambda rng: fetch(url, rng),
                        window,
                        executor=pool,
                    )
                    dl_delta, wr_delta = _write_coalesced_window_items(
                        fh,
                        window_items,
                        buffers,
                        unique_entries,
                        validate=validate,
                        strict=strict,
                        prefer_local=prefer_local,
                        defs_list=defs_list,
                        probe_bytes=probe_bytes,
                    )
                    downloaded_bytes += dl_delta
                    written_bytes += wr_delta
                    del buffers
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        return _build_transfer_stats(
            url=url,
            out_path=out_path,
            index_source=index_source,
            total_messages=len(all_entries),
            matched_messages=len(matched),
            written_messages=len(unique_entries),
            written_bytes=written_bytes,
            downloaded_bytes=downloaded_bytes,
            full_object_bytes=observed_total[0],
            range_requests=len(coalesced),
            ranges_before_coalesce=len(spans),
        )
    finally:
        if http_client is not None:
            http_client.close()


async def download_remote_grib_async(
    url: str,
    output: str | os.PathLike[str],
    *,
    index_url: str | None = None,
    index_text: str | None = None,
    entries: Iterable[Mapping[str, Any]] | None = None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None = None,
    stride_bytes: int | Literal["auto"] | None = None,
    header_probe: bool = False,
    probe_bytes: int = _DEFAULT_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    session: Any = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    validate: bool = True,
    strict: bool = False,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Async counterpart to :func:`download_remote_grib` with bounded streaming memory."""
    out_path = os.fspath(output)
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."

    def _prepare_download_target() -> None:
        os.makedirs(out_dir, exist_ok=True)
        if not overwrite and os.path.exists(out_path):
            raise FileExistsError(f"output path already exists: {out_path!r}")

    await asyncio.to_thread(_prepare_download_target)

    eff_chunk_bytes = _resolve_effective_chunk_bytes(max_chunk_bytes)
    sem = asyncio.Semaphore(
        _resolve_remote_window(
            max_concurrency,
            eff_chunk_bytes,
            message_count=_known_entry_count(entries),
        )
    )
    req_timeout = _effective_timeout(connect_timeout, read_timeout)
    observed_total: list[int | None] = [None]
    redirect_cache: dict[str, str] = {}
    defs_list = defs_list_or_none(definitions_path)

    fetch_range = _make_async_range_fetcher(
        url,
        sem=sem,
        fetcher=fetcher,
        session=session,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        req_timeout=req_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        allow_env_proxy=allow_env_proxy,
        redirect_cache=redirect_cache,
        observed_total=observed_total,
    )

    all_entries, matched, index_source = await _resolve_remote_entries_async(
        url,
        index_url=index_url,
        index_text=index_text,
        entries=entries,
        filter_by_keys=filter_by_keys,
        stride_bytes=stride_bytes,
        header_probe=header_probe,
        probe_bytes=probe_bytes,
        max_probe_messages=max_probe_messages,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        req_timeout=req_timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        allow_env_proxy=allow_env_proxy,
        fetcher=fetcher,
        session=session,
        prefer_local=prefer_local,
        defs_list=defs_list,
        fetch_fn=fetch_range,
        fetch_obj_range=lambda rng: fetch_range(url, rng),
        observed_total=observed_total,
    )

    unique_entries = _deduplicate_matched_spans(matched)
    spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(unique_entries)]
    coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes)

    # Bound in-flight chunk buffers to planned remote_window rather than O(total_download_bytes).
    if len(coalesced) <= 1:
        window = 1
    else:
        avg_msg_bytes = sum(int(e["length"]) for e in unique_entries) // max(1, len(unique_entries))
        window = _resolve_remote_window(
            max_concurrency,
            eff_chunk_bytes,
            message_count=len(unique_entries),
            compressed_bytes_per_message=avg_msg_bytes,
        )
    downloaded_bytes = 0
    written_bytes = 0
    io_lock = threading.Lock()
    fh: Any = None
    tmp_path: str | None = None
    io_closed = False
    replaced = False

    def _open_temp_file() -> None:
        nonlocal fh, tmp_path
        with io_lock:
            if io_closed:
                return
            fd, path = tempfile.mkstemp(prefix=".gribx_dl_", suffix=".tmp", dir=out_dir)
            try:
                handle = os.fdopen(fd, "wb")
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                try:
                    os.unlink(path)
                except OSError:
                    pass
                raise
            fh = handle
            tmp_path = path

    def _write_batch(batch: Sequence[Mapping[str, Any]], buffers: list[bytes]) -> tuple[int, int]:
        with io_lock:
            if fh is None or io_closed:
                return 0, 0
            batch_downloaded = 0
            batch_written = 0
            for cr_idx, cr in enumerate(batch):
                buf = buffers[cr_idx]
                buffers[cr_idx] = b""
                batch_downloaded += len(buf)
                batch_written += _write_coalesced_chunk_items(
                    fh,
                    cr,
                    buf,
                    unique_entries,
                    validate=validate,
                    strict=strict,
                    prefer_local=prefer_local,
                    defs_list=defs_list,
                    probe_bytes=probe_bytes,
                )
                del buf
            return batch_downloaded, batch_written

    def _finalize_temp_file() -> None:
        nonlocal fh, io_closed, replaced
        with io_lock:
            if fh is None or tmp_path is None or io_closed:
                return
            handle = fh
            fh = None
            io_closed = True
            try:
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                handle.close()
            os.replace(tmp_path, out_path)
            replaced = True

    def _cleanup_temp_file() -> None:
        nonlocal fh, io_closed
        with io_lock:
            io_closed = True
            handle = fh
            fh = None
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
            if tmp_path is not None and not replaced:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    try:
        await asyncio.to_thread(_open_temp_file)
        for w_start in range(0, len(coalesced), window):
            batch = coalesced[w_start : w_start + window]
            buffers = list(
                await asyncio.gather(
                    *(fetch_range(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in batch)
                )
            )
            batch_dl, batch_wr = await asyncio.to_thread(_write_batch, batch, buffers)
            downloaded_bytes += batch_dl
            written_bytes += batch_wr
            del buffers
        await asyncio.to_thread(_finalize_temp_file)
    except BaseException:
        try:
            await asyncio.to_thread(_cleanup_temp_file)
        except BaseException:
            _cleanup_temp_file()
        raise

    return _build_transfer_stats(
        url=url,
        out_path=out_path,
        index_source=index_source,
        total_messages=len(all_entries),
        matched_messages=len(matched),
        written_messages=len(unique_entries),
        written_bytes=written_bytes,
        downloaded_bytes=downloaded_bytes,
        full_object_bytes=observed_total[0],
        range_requests=len(coalesced),
        ranges_before_coalesce=len(spans),
    )


def _import_optional_package(
    module_name: str,
    *,
    feature: str,
    package_name: str | None = None,
) -> Any:
    """Lazily import an optional ecosystem package with an actionable ``ImportError``."""
    pkg = package_name or module_name.split(".", 1)[0]
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for {feature}. Install it with: pip install {pkg}"
        ) from exc
    if mod is None:
        raise ImportError(
            f"Optional dependency {pkg!r} is required for {feature}. Install it with: pip install {pkg}"
        )
    return mod


def _normalize_manifest_dtype(dtype: str) -> tuple[str, str, str]:
    """Return ``(rust_dtype, zarr_v2_dtype, zarr_v3_dtype)`` without silent precision loss."""
    raw = str(dtype).strip().lower()
    if raw in ("float64", "f64", "<f8", "f8"):
        return "float64", "<f8", "float64"
    if raw in ("float32", "f32", "<f4", "f4"):
        return "float32", "<f4", "float32"
    raise ValueError(f"unsupported manifest dtype {dtype!r}; expected 'float64' or 'float32'")


def _resolve_local_grib_paths(
    source: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[str]:
    """Expand file paths, globs, or directories into sorted absolute GRIB file paths."""
    if isinstance(source, (str, os.PathLike)):
        raw_items = [os.fspath(source)]
    else:
        raw_items = [os.fspath(p) for p in source]
    if not raw_items:
        raise ValueError("source path list cannot be empty")

    found: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        if glob.has_magic(raw):
            matched = sorted(p for p in glob.glob(raw, recursive=True) if os.path.isfile(p))
            if not matched:
                raise FileNotFoundError(f"no GRIB files matched pattern {raw!r}")
            for p in matched:
                ap = os.path.abspath(p)
                if ap not in seen:
                    seen.add(ap)
                    found.append(ap)
        elif os.path.isdir(raw):
            dir_matches: list[str] = []
            for root, dirs, files in os.walk(raw):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for fname in sorted(files):
                    if not fname.startswith(".") and fname.lower().endswith(_GRIB_SUFFIXES):
                        dir_matches.append(os.path.abspath(os.path.join(root, fname)))
            if not dir_matches:
                raise FileNotFoundError(f"no GRIB files found in directory {raw!r}")
            for ap in dir_matches:
                if ap not in seen:
                    seen.add(ap)
                    found.append(ap)
        elif os.path.isfile(raw):
            ap = os.path.abspath(raw)
            if ap not in seen:
                seen.add(ap)
                found.append(ap)
        else:
            raise FileNotFoundError(f"GRIB source path not found: {raw!r}")
    return found


def _is_remote_uri(text: str) -> bool:
    low = text.strip().lower()
    return low.startswith(("http://", "https://", "s3://", "gs://"))


def _local_path_from_uri(location: str) -> str | None:
    if location.startswith("file://"):
        parsed = urllib.parse.urlsplit(location)
        return urllib.request.url2pathname(parsed.path)
    if "://" not in location:
        return location
    return None


def _encode_inline_array_bytes(values: Any, dtype_code: str) -> tuple[bytes, list[int]]:
    """Serialize coordinate values to C-order little-endian bytes without importing NumPy unless needed."""
    import numpy as np

    arr = np.asarray(values, dtype=np.dtype(dtype_code))
    return arr.tobytes(order="C"), [int(d) for d in arr.shape]


def _make_zarr_v3_array_meta(
    *,
    shape: Sequence[int],
    chunks: Sequence[int],
    data_type: str,
    fill_value: Any,
    dimension_names: Sequence[str],
    attributes: Mapping[str, Any],
    codecs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": [int(s) for s in shape],
        "data_type": str(data_type),
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [int(c) for c in chunks]},
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"},
        },
        "fill_value": fill_value,
        "codecs": [dict(c) for c in codecs],
        "dimension_names": list(dimension_names),
        "attributes": dict(attributes),
    }


def _make_zarr_v2_array_meta(
    *,
    shape: Sequence[int],
    chunks: Sequence[int],
    dtype_v2: str,
    fill_value: Any,
    filters: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "zarr_format": 2,
        "shape": [int(s) for s in shape],
        "chunks": [int(c) for c in chunks],
        "dtype": str(dtype_v2),
        "compressor": None,
        "filters": filters,
        "fill_value": fill_value,
        "order": "C",
    }


def _parse_zarr_chunk_key(
    key: str,
    known_vars: Mapping[str, Sequence[int]],
) -> tuple[str, tuple[int, ...]] | None:
    """Parse either Zarr v2 (``var/0.0.0`` / ``var/0``) or Zarr v3 (``var/c/0/0/0`` / ``var/c``) chunk keys."""
    if "/" not in key:
        return None
    var_name, _, rest = key.partition("/")
    grid_shape = known_vars.get(var_name)
    if grid_shape is None or not rest:
        return None
    if rest.startswith(".") or rest in ("zarr.json", ".zarray", ".zattrs"):
        return None

    ndim = len(grid_shape)
    if rest == "c" and ndim == 0:
        return var_name, ()
    if rest.startswith("c/"):
        parts = rest[2:].split("/")
        if len(parts) != ndim or not all(p.isdigit() for p in parts):
            return None
        coords = tuple(int(p) for p in parts)
    else:
        if ndim == 0 and rest == "0":
            return var_name, ()
        parts = rest.split(".")
        if len(parts) != ndim or not all(p.isdigit() for p in parts):
            return None
        coords = tuple(int(p) for p in parts)

    if any(c < 0 or c >= bound for c, bound in zip(coords, grid_shape)):
        return None
    return var_name, coords


def _chunk_dot_key(coords: tuple[int, ...]) -> str:
    return ".".join(str(c) for c in coords) if coords else "0"


def _chunk_v3_key(var_name: str, coords: tuple[int, ...]) -> str:
    if not coords:
        return f"{var_name}/c"
    return f"{var_name}/c/" + "/".join(str(c) for c in coords)


def _chunk_v2_key(var_name: str, coords: tuple[int, ...]) -> str:
    return f"{var_name}/{_chunk_dot_key(coords)}"


class GribManifestStore(MutableMapping[str, bytes]):
    """Zarr v3 ManifestStore & Zarr v2/v3 read-only virtual store backed by GRIB byte ranges.

    Preserves exact ``(path, offset, length)`` references, ``GribJump`` / packing codec
    descriptors, and explicit missing-chunk tracking without duplicating GRIB2 payloads.
    """

    def __init__(
        self,
        *,
        arrays: Mapping[str, Mapping[str, Any]],
        array_v2_meta: Mapping[str, Mapping[str, Any]],
        array_v2_attrs: Mapping[str, Mapping[str, Any]],
        manifest: Mapping[str, Mapping[str, Mapping[str, Any]]],
        missing_chunks: Mapping[str, Sequence[str]],
        codec_descriptors: Mapping[str, Mapping[str, Any]],
        inline_chunks: Mapping[str, bytes],
        virtual_references_json: str,
        dtype: str = "float64",
        zarr_format: int = 3,
        decode_chunks: bool = True,
        fetcher: Callable[..., Any] | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        allow_env_proxy: bool = False,
        prefer_local: bool = False,
        definitions_path: list[str] | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        self.zarr_format = int(zarr_format)
        self.version = self.zarr_format
        self.dtype = str(dtype)
        self._decode_chunks = bool(decode_chunks)
        self._fetcher = fetcher
        self._connect_timeout = float(connect_timeout)
        self._read_timeout = float(read_timeout)
        self._allow_env_proxy = bool(allow_env_proxy)
        self._prefer_local = bool(prefer_local)
        self._definitions_path = definitions_path
        self._explicit_max_concurrency = max_concurrency
        self._max_concurrency = _resolve_manifest_max_concurrency(
            max_concurrency,
            has_custom_fetcher=fetcher is not None,
        )

        self.arrays: dict[str, dict[str, Any]] = {k: dict(v) for k, v in arrays.items()}
        self._array_v2_meta: dict[str, dict[str, Any]] = {k: dict(v) for k, v in array_v2_meta.items()}
        self._array_v2_attrs: dict[str, dict[str, Any]] = {k: dict(v) for k, v in array_v2_attrs.items()}
        self.manifest: dict[str, dict[str, dict[str, Any]]] = {
            var: {ck: dict(ref) for ck, ref in cmap.items()} for var, cmap in manifest.items()
        }
        self.missing_chunks: dict[str, tuple[str, ...]] = {
            var: tuple(keys) for var, keys in missing_chunks.items() if keys
        }
        self.codec_descriptors: dict[str, dict[str, Any]] = {
            var: dict(desc) for var, desc in codec_descriptors.items()
        }
        self.virtual_references_json = str(virtual_references_json)
        self._refs_doc = json.loads(self.virtual_references_json)
        self.refs: dict[str, Any] = dict(self._refs_doc.get("refs", {}))

        self._data_grid_shapes: dict[str, tuple[int, ...]] = {}
        self._coord_grid_shapes: dict[str, tuple[int, ...]] = {}
        for name, meta in self.arrays.items():
            shape = tuple(int(s) for s in meta["shape"])
            chunk_shape = tuple(int(c) for c in meta["chunk_grid"]["configuration"]["chunk_shape"])
            grid = tuple(max(1, math.ceil(s / c)) for s, c in zip(shape, chunk_shape)) if shape else ()
            if name in self.manifest or name in self.codec_descriptors:
                self._data_grid_shapes[name] = grid
            else:
                self._coord_grid_shapes[name] = grid

        self._meta_bytes: dict[str, bytes] = dict(inline_chunks)
        root_v3 = {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {
                "Conventions": "CF-1.7",
                "gribx:virtual_manifest": True,
            },
        }
        self._meta_bytes["zarr.json"] = json.dumps(root_v3, separators=(",", ":")).encode("utf-8")
        self._meta_bytes[".zgroup"] = b'{"zarr_format":2}'

        consolidated: dict[str, Any] = {".zgroup": {"zarr_format": 2}}
        for name, meta in self.arrays.items():
            v3_served = dict(meta)
            if self._decode_chunks and name in self._data_grid_shapes:
                v3_served["codecs"] = [{"name": "bytes", "configuration": {"endian": "little"}}]
            self._meta_bytes[f"{name}/zarr.json"] = json.dumps(v3_served, separators=(",", ":")).encode(
                "utf-8"
            )
            v2_arr = self._array_v2_meta[name]
            v2_att = self._array_v2_attrs[name]
            self._meta_bytes[f"{name}/.zarray"] = json.dumps(v2_arr, separators=(",", ":")).encode("utf-8")
            self._meta_bytes[f"{name}/.zattrs"] = json.dumps(v2_att, separators=(",", ":")).encode("utf-8")
            consolidated[f"{name}/.zarray"] = v2_arr
            consolidated[f"{name}/.zattrs"] = v2_att
        self._meta_bytes[".zmetadata"] = json.dumps(
            {"zarr_consolidated_format": 1, "metadata": consolidated},
            separators=(",", ":"),
        ).encode("utf-8")

        self._all_known_grids: dict[str, tuple[int, ...]] = {
            **self._data_grid_shapes,
            **self._coord_grid_shapes,
        }
        self._http_pool_lock = threading.Lock()
        self._http_pool: _ThreadSafeHttpKeepAlivePool | None = None
        self._http_pool_finalizer: weakref.finalize | None = None
        self._closed = False

    def _get_http_pool(self) -> _ThreadSafeHttpKeepAlivePool:
        with self._http_pool_lock:
            if self._closed:
                raise RuntimeError("GribManifestStore is closed")
            if self._http_pool is None:
                pool = _ThreadSafeHttpKeepAlivePool(
                    _effective_timeout(self._connect_timeout, self._read_timeout),
                    self._allow_env_proxy,
                    max_size=self._max_concurrency,
                )
                self._http_pool = pool
                self._http_pool_finalizer = weakref.finalize(self, pool.close)
            return self._http_pool

    def close(self) -> None:
        """Close any persistent HTTP keep-alive sockets owned by this store."""
        with self._http_pool_lock:
            self._closed = True
            pool = self._http_pool
            self._http_pool = None
            finalizer = self._http_pool_finalizer
            self._http_pool_finalizer = None
        if finalizer is not None:
            finalizer.detach()
        if pool is not None:
            pool.close()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_http_pool_lock"] = None
        state["_http_pool"] = None
        state["_http_pool_finalizer"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._http_pool_lock = threading.Lock()
        self._http_pool = None
        self._http_pool_finalizer = None

    def __enter__(self) -> GribManifestStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def to_virtual_references_json(self) -> str:
        """Return the underlying Kerchunk v1 / VirtualiZarr JSON document."""
        return self.virtual_references_json

    def to_zarr_v3_manifest(self) -> dict[str, Any]:
        """Return a pure-Python Zarr v3 ManifestStore dictionary with codec descriptors."""
        return {
            "zarr_format": 3,
            "node_type": "group",
            "arrays": {k: dict(v) for k, v in self.arrays.items()},
            "manifest": {
                var: {ck: dict(ref) for ck, ref in cmap.items()} for var, cmap in self.manifest.items()
            },
            "missing_chunks": {k: list(v) for k, v in self.missing_chunks.items()},
            "codec_descriptors": {k: dict(v) for k, v in self.codec_descriptors.items()},
        }

    def get_chunk_ref(self, var_name: str, chunk_key: str | Sequence[int]) -> dict[str, Any] | None:
        """Return the virtual byte-range reference dict for ``(var_name, chunk_key)``, or ``None`` if missing."""
        key = chunk_key if isinstance(chunk_key, str) else _chunk_dot_key(tuple(int(c) for c in chunk_key))
        return self.manifest.get(var_name, {}).get(key)

    def read_chunk_bytes(self, var_name: str, chunk_key: str | Sequence[int]) -> bytes:
        """Read exact compressed GRIB message bytes ``[offset : offset + length]`` for a virtual chunk."""
        if self._closed:
            raise RuntimeError("GribManifestStore is closed")
        ref = self.get_chunk_ref(var_name, chunk_key)
        if ref is None:
            raise KeyError(f"missing virtual chunk {var_name}/{chunk_key}")
        location = str(ref["path"])
        offset = int(ref["offset"])
        length = int(ref["length"])
        if offset < 0 or length <= 0:
            raise ValueError(
                f"invalid chunk byte range offset={offset}, length={length} for {var_name}/{chunk_key}"
            )

        local_path = _local_path_from_uri(location)
        if local_path is not None:
            with open(local_path, "rb") as fh:
                fh.seek(offset)
                raw = fh.read(length)
            if len(raw) != length:
                raise EOFError(
                    f"short read on {local_path!r} at offset={offset}: expected {length} bytes, got {len(raw)}"
                )
            return raw

        byte_range = (offset, offset + length - 1)
        if self._fetcher is not None:
            raw = _invoke_sync_fetcher_with_retry(
                self._fetcher,
                location,
                byte_range,
                connect_timeout=self._connect_timeout,
                read_timeout=self._read_timeout,
            )
        else:
            raw, _ = self._get_http_pool().fetch(location, byte_range)
        if len(raw) != length:
            raise EOFError(
                f"short remote read on {location!r} at range={byte_range}: expected {length} bytes, got {len(raw)}"
            )
        return raw

    def decode_chunk(
        self,
        var_name: str,
        chunk_key: str | Sequence[int],
        *,
        dtype: str | None = None,
    ) -> Any:
        """Decode a single virtual GRIB chunk into a NumPy array (returning NaN-fill for missing chunks)."""
        import numpy as np

        arr_meta = self.arrays.get(var_name)
        if arr_meta is None:
            raise KeyError(f"unknown array {var_name!r} in manifest store")
        chunk_shape = tuple(int(c) for c in arr_meta["chunk_grid"]["configuration"]["chunk_shape"])
        rust_dt, v2_dt, _ = _normalize_manifest_dtype(dtype or str(arr_meta.get("data_type") or self.dtype))
        np_dt = np.dtype(v2_dt)

        ref = self.get_chunk_ref(var_name, chunk_key)
        if ref is None:
            dot = (
                chunk_key if isinstance(chunk_key, str) else _chunk_dot_key(tuple(int(c) for c in chunk_key))
            )
            if dot in self.missing_chunks.get(var_name, ()):
                return np.full(chunk_shape, np.nan, dtype=np_dt)
            raise KeyError(f"unknown chunk {var_name}/{dot}")

        raw = self.read_chunk_bytes(var_name, chunk_key)
        if len(raw) < 12 or raw[:4] != b"GRIB":
            raise ValueError(f"virtual chunk {var_name}/{chunk_key} does not start with 'GRIB' magic bytes")

        sub_index = int(ref.get("sub_index", 0))
        codec_desc = self.codec_descriptors.get(var_name, {})
        alt_scan = bool(
            ref.get("apply_alternative_row_scan", codec_desc.get("apply_alternative_row_scan", False))
        )
        idx = _gribx_rs.GribIndex.from_bytes(
            raw,
            prefer_local=self._prefer_local,
            definitions_path=self._definitions_path,
        )
        if sub_index < 0 or sub_index >= len(idx):
            raise ValueError(
                f"virtual chunk {var_name}/{chunk_key} sub_index={sub_index} out of range (len={len(idx)})"
            )
        decoded = idx.decode_one(
            sub_index,
            dtype=rust_dt,
            missing_value=float("nan"),
            apply_alternative_row_scan=alt_scan,
        )
        arr_out = np.asarray(decoded, dtype=np_dt)
        if arr_out.size == math.prod(chunk_shape):
            return arr_out.reshape(chunk_shape)
        if math.prod(chunk_shape) == 1:
            return arr_out
        return arr_out.reshape(chunk_shape)

    def as_zarr_store(self, *, max_concurrency: int | None = None) -> Any:
        """Return a Zarr v2/v3 compatible Store object backed by this manifest."""
        zarr = _import_optional_package("zarr", feature="Zarr store adapter")
        major = int(str(getattr(zarr, "__version__", "2")).split(".", 1)[0])
        if major < 3:
            return self
        return _wrap_zarr_v3_store(self, max_concurrency=max_concurrency)

    def open_zarr(self, mode: str = "r", *, max_concurrency: int | None = None) -> Any:
        """Open this virtual manifest store as a ``zarr.Group`` (requires optional ``zarr``)."""
        if mode != "r":
            raise PermissionError("GribManifestStore is read-only; use mode='r'")
        zarr = _import_optional_package("zarr", feature="GribManifestStore.open_zarr")
        return zarr.open_group(self.as_zarr_store(max_concurrency=max_concurrency), mode="r")

    def to_xarray(self, *, max_concurrency: int | None = None, **kwargs: Any) -> Any:
        """Open this virtual manifest store as an ``xarray.Dataset`` (requires ``xarray`` and ``zarr``)."""
        xr = _import_optional_package("xarray", feature="GribManifestStore.to_xarray")
        _import_optional_package("zarr", feature="GribManifestStore.to_xarray")
        open_kwargs = {"engine": "zarr", "consolidated": False, "decode_timedelta": True, **kwargs}
        return xr.open_dataset(self.as_zarr_store(max_concurrency=max_concurrency), **open_kwargs)

    def to_virtualizarr(self) -> Any:
        """Convert into a ``virtualizarr.manifests.ManifestStore`` (requires optional ``virtualizarr``)."""
        _import_optional_package("virtualizarr", feature="GribManifestStore.to_virtualizarr")
        manifests_mod = _import_optional_package(
            "virtualizarr.manifests",
            feature="GribManifestStore.to_virtualizarr",
            package_name="virtualizarr",
        )
        chunk_manifest_cls = getattr(manifests_mod, "ChunkManifest")
        manifest_store_cls = getattr(manifests_mod, "ManifestStore")
        manifest_group_cls = getattr(manifests_mod, "ManifestGroup", None)
        manifest_array_cls = getattr(manifests_mod, "ManifestArray", None)
        if manifest_group_cls is None or manifest_array_cls is None:
            return manifest_store_cls(self._refs_doc)

        zarrays: dict[str, Any] = {}
        for var_name, v3_meta in self.arrays.items():
            if var_name not in self.manifest:
                continue
            entries: dict[str, dict[str, Any]] = {}
            for ck, ref in self.manifest[var_name].items():
                entries[ck] = {
                    "path": ref["path"],
                    "offset": int(ref["offset"]),
                    "length": int(ref["length"]),
                }
            cm = chunk_manifest_cls(entries=entries, shape=self._data_grid_shapes[var_name])
            zarrays[var_name] = manifest_array_cls(metadata=v3_meta, chunkmanifest=cm)
        group = manifest_group_cls(arrays=zarrays, attributes={"Conventions": "CF-1.7"})
        return manifest_store_cls(group=group)

    def _resolve_chunk_bytes_for_key(self, key: str) -> bytes | None:
        parsed = _parse_zarr_chunk_key(key, self._all_known_grids)
        if parsed is None:
            return None
        var_name, coords = parsed
        dot_key = _chunk_dot_key(coords)
        if var_name in self._coord_grid_shapes:
            return self._meta_bytes.get(_chunk_v2_key(var_name, coords))
        if not self._decode_chunks:
            if self.get_chunk_ref(var_name, dot_key) is None:
                return None
            return self.read_chunk_bytes(var_name, dot_key)
        if self.get_chunk_ref(var_name, dot_key) is None and dot_key not in self.missing_chunks.get(
            var_name, ()
        ):
            return None
        arr = self.decode_chunk(var_name, dot_key)
        return bytes(arr.tobytes(order="C"))

    def __getitem__(self, key: str) -> bytes:
        if key in self._meta_bytes:
            return self._meta_bytes[key]
        raw = self._resolve_chunk_bytes_for_key(key)
        if raw is None:
            raise KeyError(key)
        return raw

    def __setitem__(self, key: str, value: bytes) -> None:
        raise PermissionError("GribManifestStore is read-only")

    def __delitem__(self, key: str) -> None:
        raise PermissionError("GribManifestStore is read-only")

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self._meta_bytes:
            return True
        parsed = _parse_zarr_chunk_key(key, self._all_known_grids)
        if parsed is None:
            return False
        var_name, coords = parsed
        if var_name in self._coord_grid_shapes:
            return _chunk_v2_key(var_name, coords) in self._meta_bytes
        dot_key = _chunk_dot_key(coords)
        return self.get_chunk_ref(var_name, dot_key) is not None

    def _iter_all_keys(self) -> list[str]:
        keys: list[str] = [
            ".zgroup",
            ".zmetadata",
            "zarr.json",
        ]
        for name in self.arrays:
            keys.append(f"{name}/.zarray")
            keys.append(f"{name}/.zattrs")
            keys.append(f"{name}/zarr.json")
        for k in self._meta_bytes:
            if k not in keys:
                keys.append(k)
        for var_name, cmap in self.manifest.items():
            for dot_key in cmap:
                coords = (
                    tuple(int(p) for p in dot_key.split("."))
                    if dot_key != "0" or self._data_grid_shapes.get(var_name)
                    else ()
                )
                keys.append(_chunk_v2_key(var_name, coords))
        return keys

    def __iter__(self) -> Iterator[str]:
        return iter(self._iter_all_keys())

    def __len__(self) -> int:
        return len(self._iter_all_keys())

    def _repr_summary(
        self,
    ) -> tuple[
        list[tuple[str, bool]],
        list[tuple[str, str]],
        tuple[str, Sequence[str], list[tuple[str, str, str, str, str, str]], int] | None,
        str | None,
    ]:
        from ._repr import MAX_PREVIEW_ROWS

        if self._closed:
            return [("CLOSED", True)], [], None, "Manifest store is closed."

        n_arrays = len(self.arrays)
        n_data = len(self._data_grid_shapes)
        n_coords = len(self._coord_grid_shapes)
        total_manifest_chunks = sum(len(cmap) for cmap in self.manifest.values())
        total_missing_chunks = sum(len(keys) for keys in self.missing_chunks.values())

        badges: list[tuple[str, bool]] = [
            (f"zarr v{self.zarr_format}", False),
            (f"{n_arrays} arrays", False),
            (f"{total_manifest_chunks} chunks", False),
        ]
        if total_missing_chunks > 0:
            badges.append((f"{total_missing_chunks} missing", False))

        fields: list[tuple[str, str]] = [
            ("zarr_format", str(self.zarr_format)),
            ("dtype", self.dtype),
            ("arrays", f"{n_arrays} ({n_data} data, {n_coords} coords)"),
            ("manifest_chunks", str(total_manifest_chunks)),
            ("missing_chunks", str(total_missing_chunks)),
            ("decode_chunks", str(self._decode_chunks)),
        ]

        if n_arrays == 0:
            return badges, fields, None, "(empty GribManifestStore)"

        rows: list[tuple[str, str, str, str, str, str]] = []
        for name, meta in list(self.arrays.items())[:MAX_PREVIEW_ROWS]:
            shape = tuple(meta.get("shape", ()))
            chunk_cfg = meta.get("chunk_grid", {}).get("configuration", {})
            chunk_shape = tuple(chunk_cfg.get("chunk_shape", ()))
            arr_dtype = str(meta.get("data_type", self.dtype))
            m_cnt = len(self.manifest.get(name, {}))
            miss_cnt = len(self.missing_chunks.get(name, ()))
            rows.append((name, str(shape), str(chunk_shape), arr_dtype, str(m_cnt), str(miss_cnt)))

        heading = (
            f"Arrays (showing {len(rows)} of {n_arrays})" if n_arrays > len(rows) else f"Arrays ({n_arrays})"
        )
        table = (
            heading,
            ("array", "shape", "chunks", "dtype", "manifest_chunks", "missing_chunks"),
            rows,
            n_arrays,
        )
        return badges, fields, table, None

    def __repr__(self) -> str:
        from ._repr import render_text_card

        badges, fields, table, empty_note = self._repr_summary()
        return render_text_card(
            "gribx.GribManifestStore",
            badges=[b for b, _ in badges],
            fields=fields,
            table=table,
            empty_note=empty_note,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        badges, fields, table, empty_note = self._repr_summary()
        return render_html_card(
            "gribx.GribManifestStore",
            badges=badges,
            fields=fields,
            table=table,
            empty_note=empty_note,
        )


def _wrap_zarr_v3_store(
    manifest_store: GribManifestStore,
    *,
    max_concurrency: int | None = None,
) -> Any:
    """Wrap ``GribManifestStore`` into a ``zarr.abc.store.Store`` when Zarr v3 is installed."""
    abc_store_mod = _import_optional_package("zarr.abc.store", feature="Zarr v3 Store", package_name="zarr")
    store_cls = getattr(abc_store_mod, "Store")
    if max_concurrency is not None:
        eff_max_concurrency = _resolve_manifest_max_concurrency(
            max_concurrency,
            has_custom_fetcher=manifest_store._fetcher is not None,
        )
    elif getattr(manifest_store, "_explicit_max_concurrency", None) is not None:
        eff_max_concurrency = manifest_store._max_concurrency
    else:
        eff_max_concurrency = _resolve_manifest_max_concurrency(
            None,
            has_custom_fetcher=manifest_store._fetcher is not None,
        )

    class _ZarrV3ManifestAdapter(store_cls):  # type: ignore[misc, valid-type]
        supports_writes = False
        supports_deletes = False
        supports_listing = True
        supports_partial_writes = False

        def __init__(self, inner: GribManifestStore, *, concurrency: int) -> None:
            try:
                super().__init__(read_only=True)
            except TypeError:
                super().__init__()
            self._inner = inner
            self._is_open = True
            self._max_concurrency = concurrency
            self._sem_lock = threading.Lock()
            self._loop_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
                weakref.WeakKeyDictionary()
            )

        def __eq__(self, other: object) -> bool:
            return (
                isinstance(other, _ZarrV3ManifestAdapter)
                and other._inner is self._inner
                and other._max_concurrency == self._max_concurrency
            )

        def _get_semaphore(self) -> asyncio.Semaphore:
            loop = asyncio.get_running_loop()
            with self._sem_lock:
                try:
                    sem = self._loop_semaphores.get(loop)
                    if sem is None:
                        sem = asyncio.Semaphore(self._max_concurrency)
                        self._loop_semaphores[loop] = sem
                    return sem
                except TypeError:
                    return asyncio.Semaphore(self._max_concurrency)

        @staticmethod
        def _slice_byte_range(raw: bytes, byte_range: Any) -> bytes:
            if byte_range is None:
                return raw
            if isinstance(byte_range, tuple):
                start, end = byte_range
                return raw[start:end]
            if hasattr(byte_range, "start") and hasattr(byte_range, "end"):
                return raw[byte_range.start : byte_range.end]
            if hasattr(byte_range, "offset"):
                return raw[byte_range.offset :]
            if hasattr(byte_range, "suffix"):
                return raw[-byte_range.suffix :] if byte_range.suffix > 0 else b""
            return raw

        @staticmethod
        def _is_v2_meta_key(key: str) -> bool:
            return key in (".zgroup", ".zmetadata") or key.endswith(("/.zarray", "/.zattrs"))

        async def get(self, key: str, prototype: Any = None, byte_range: Any = None) -> Any:
            if self._is_v2_meta_key(key):
                return None
            if prototype is None:
                buf_mod = _import_optional_package(
                    "zarr.core.buffer", feature="Zarr v3 Store", package_name="zarr"
                )
                prototype = buf_mod.default_buffer_prototype()
            meta_raw = self._inner._meta_bytes.get(key)
            if meta_raw is not None:
                raw = meta_raw
            else:
                parsed = _parse_zarr_chunk_key(key, self._inner._all_known_grids)
                if parsed is None:
                    return None
                var_name, coords = parsed
                if var_name in self._inner._coord_grid_shapes:
                    coord_raw = self._inner._meta_bytes.get(_chunk_v2_key(var_name, coords))
                    if coord_raw is None:
                        return None
                    raw = coord_raw
                else:
                    dot_key = _chunk_dot_key(coords)
                    if self._inner.get_chunk_ref(var_name, dot_key) is None and (
                        not self._inner._decode_chunks
                        or dot_key not in self._inner.missing_chunks.get(var_name, ())
                    ):
                        return None
                    sem = self._get_semaphore()
                    async with sem:
                        try:
                            raw = await asyncio.to_thread(self._inner.__getitem__, key)
                        except KeyError:
                            return None
            raw = self._slice_byte_range(raw, byte_range)
            buf_cls = getattr(prototype, "buffer", prototype)
            if hasattr(buf_cls, "from_bytes"):
                return buf_cls.from_bytes(raw)
            return buf_cls.from_buffer(raw)

        async def get_partial_values(self, prototype: Any, key_ranges: Any) -> list[Any]:
            items = list(key_ranges)
            if not items:
                return []
            return list(
                await asyncio.gather(
                    *(self.get(key, prototype, byte_range=byte_range) for key, byte_range in items)
                )
            )

        async def exists(self, key: str) -> bool:
            if self._is_v2_meta_key(key):
                return False
            return key in self._inner

        async def set(self, key: str, value: Any) -> None:
            raise PermissionError("GribManifestStore is read-only")

        async def delete(self, key: str) -> None:
            raise PermissionError("GribManifestStore is read-only")

        def _v3_keys(self) -> list[str]:
            keys: list[str] = ["zarr.json"]
            for name in self._inner.arrays:
                keys.append(f"{name}/zarr.json")
            for k in self._inner._meta_bytes:
                if "/c/" in k or k.endswith("/c"):
                    keys.append(k)
            for var_name, cmap in self._inner.manifest.items():
                grid = self._inner._data_grid_shapes.get(var_name, ())
                for dot_key in cmap:
                    coords = tuple(int(p) for p in dot_key.split(".")) if (dot_key != "0" or grid) else ()
                    keys.append(_chunk_v3_key(var_name, coords))
            return keys

        async def list(self) -> Any:
            for k in self._v3_keys():
                yield k

        async def list_prefix(self, prefix: str) -> Any:
            for k in self._v3_keys():
                if k.startswith(prefix):
                    yield k

        async def list_dir(self, prefix: str) -> Any:
            norm = prefix.rstrip("/")
            seen: set[str] = set()
            pfx = f"{norm}/" if norm else ""
            for k in self._v3_keys():
                if not k.startswith(pfx):
                    continue
                tail = k[len(pfx) :]
                head = tail.split("/", 1)[0]
                if head and head not in seen:
                    seen.add(head)
                    yield head

    return _ZarrV3ManifestAdapter(manifest_store, concurrency=eff_max_concurrency)


def _var_name_from_meta(meta: Mapping[str, Any]) -> str:
    vname = meta.get("cfVarName") or meta.get("shortName") or f"paramId_{meta.get('paramId', 0)}"
    if vname in ("unknown", "undef"):
        vname = meta.get("shortName") or f"paramId_{meta.get('paramId', 0)}"
    return str(vname)


def _build_manifest_from_local_files(
    paths: list[str],
    *,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None,
    dtype: str,
    zarr_format: int,
    include_jump_info: bool,
    duplicate_chunks: Literal["error", "first", "last"],
    strict_missing: bool,
    decode_chunks: bool,
    prefer_local: bool,
    definitions_path: list[str] | None,
    max_concurrency: int | None = None,
) -> GribManifestStore:
    matcher = _compile_entry_matcher(filter_by_keys) if filter_by_keys else None

    records: list[dict[str, Any]] = []
    grid_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

    for fpath in paths:
        file_uri = Path(fpath).resolve().as_uri()
        idx = _gribx_rs.GribIndex.open(
            fpath,
            prefer_local=prefer_local,
            definitions_path=definitions_path,
        )
        metas = idx.metadata()
        for msg_i, meta in enumerate(metas):
            if matcher is not None:
                match_probe = {
                    "shortName": meta.get("shortName"),
                    "short_name": meta.get("shortName"),
                    "paramId": meta.get("paramId"),
                    "typeOfLevel": meta.get("typeOfLevel"),
                    "level": meta.get("level"),
                    "dataDate": meta.get("dataDate"),
                    "dataTime": meta.get("dataTime"),
                    "step": meta.get("endStep", meta.get("step")),
                    "number": meta.get("number"),
                    "attrs": meta,
                }
                if not matcher(match_probe):
                    continue

            md5 = normalize_usable_grid_md5(meta.get("md5GridSection"))
            if md5 is not None:
                cached_grid = grid_cache.get(md5)
                if cached_grid is None:
                    cached_grid = (idx.grid_spec(msg_i), idx.grid_coordinates(msg_i))
                    grid_cache[md5] = cached_grid
                gspec, gcoords = cached_grid
            else:
                gspec, gcoords = idx.grid_spec(msg_i), idx.grid_coordinates(msg_i)

            ji_obj: Any = None
            if include_jump_info:
                try:
                    ji_obj = idx.jump_info(msg_i)
                except Exception:
                    ji_obj = None

            records.append(
                {
                    "file_path": fpath,
                    "file_uri": file_uri,
                    "msg_index": msg_i,
                    "sub_index": int(meta.get("subIndex", 0)),
                    "offset": int(meta["msgOffset"]),
                    "length": int(meta["msgLen"]),
                    "meta": meta,
                    "grid_spec": gspec,
                    "grid_coords": gcoords,
                    "jump_info": ji_obj,
                }
            )

    return _assemble_manifest_from_records(
        records,
        dtype=dtype,
        zarr_format=zarr_format,
        duplicate_chunks=duplicate_chunks,
        strict_missing=strict_missing,
        decode_chunks=decode_chunks,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        max_concurrency=max_concurrency,
    )


def _assemble_manifest_from_records(
    records: list[dict[str, Any]],
    *,
    dtype: str,
    zarr_format: int,
    duplicate_chunks: Literal["error", "first", "last"],
    strict_missing: bool,
    decode_chunks: bool,
    prefer_local: bool,
    definitions_path: list[str] | None,
    max_concurrency: int | None = None,
) -> GribManifestStore:
    """Assemble a ``GribManifestStore`` from pre-resolved message records without file I/O."""
    from . import hypercube

    rust_dt, v2_dt, v3_dt = _normalize_manifest_dtype(dtype)
    if not records:
        raise ValueError("no matching GRIB messages found for virtual manifest")

    # Group by variable and validate one shared grid across all variables.
    by_var: dict[str, list[dict[str, Any]]] = {}
    shared_grid_sig: tuple[Any, tuple[int, ...], tuple[str, ...]] | None = None
    for rec in records:
        meta = rec["meta"]
        vname = _var_name_from_meta(meta)
        geo_dims = rec.get("geo_dims")
        geo_shape = rec.get("geo_shape")
        if geo_dims is None or geo_shape is None:
            gcoords = rec.get("grid_coords") or {}
            kind = str(gcoords.get("kind") or "")
            if kind == "regular_1d":
                j_consec = int(meta.get("jPointsAreConsecutive", 0))
                ny = int(meta.get("Nj", len(gcoords["latitudes"])))
                nx = int(meta.get("Ni", len(gcoords["longitudes"])))
                geo_dims = ("longitude", "latitude") if j_consec else ("latitude", "longitude")
                geo_shape = (nx, ny) if j_consec else (ny, nx)
            elif kind == "regular_2d":
                j_consec = int(meta.get("jPointsAreConsecutive", 0))
                ny = int(meta.get("Nj", gcoords["latitudes"].shape[1 if j_consec else 0]))
                nx = int(meta.get("Nx", meta.get("Ni", gcoords["latitudes"].shape[0 if j_consec else 1])))
                geo_dims = ("x", "y") if j_consec else ("y", "x")
                geo_shape = (nx, ny) if j_consec else (ny, nx)
            else:
                n_pts = int(meta.get("numberOfPoints", 0))
                geo_dims = ("values",)
                geo_shape = (n_pts,)

        if any(int(d) <= 0 for d in geo_shape):
            raise ValueError(f"invalid non-positive spatial shape {geo_shape!r} for variable {vname!r}")
        md5_sig = normalize_usable_grid_md5(meta.get("md5GridSection"))
        if md5_sig is not None:
            grid_id: Any = md5_sig
        elif rec.get("grid_coords"):
            grid_id = ("coords", _fingerprint_grid_coords(rec["grid_coords"]))
        else:
            grid_id = ("meta", _grid_geometry_fallback_key(meta))
        sig = (grid_id, geo_shape, geo_dims)
        if shared_grid_sig is not None and shared_grid_sig != sig:
            raise ValueError(
                f"mixed grid geometries in source ({shared_grid_sig!r} vs {sig!r} for variable {vname!r}); "
                "filter to a single grid via filter_by_keys"
            )
        shared_grid_sig = sig
        rec["geo_dims"] = geo_dims
        rec["geo_shape"] = geo_shape
        by_var.setdefault(vname, []).append(rec)

    var_meta_groups = [[r["meta"] for r in recs] for recs in by_var.values()]
    all_number_keys, all_numbers, number_map = _collect_optional_int_axis(var_meta_groups, _msg_number)
    all_dir_keys, all_directions, direction_map = _collect_optional_int_axis(var_meta_groups, _msg_direction)
    all_freq_keys, all_frequencies, frequency_map = _collect_optional_int_axis(
        var_meta_groups, _msg_frequency
    )
    all_times = sorted({hypercube.from_grib_date_time(rec["meta"]) for rec in records})
    all_steps = sorted({hypercube.from_grib_step(rec["meta"]) for rec in records})

    var_tol: dict[str, str] = {}
    tol_level_sets: dict[str, set[float]] = {}
    for vname, recs in by_var.items():
        tols = {str(r["meta"].get("typeOfLevel", "surface")) for r in recs}
        if len(tols) > 1:
            raise ValueError(
                f"variable {vname!r} mixes multiple typeOfLevel values {sorted(tols)!r}; "
                "filter by typeOfLevel first"
            )
        tol = next(iter(tols))
        var_tol[vname] = tol
        lvl_set = tol_level_sets.setdefault(tol, set())
        for r in recs:
            lvl_set.add(float(r["meta"].get("level", 0.0)))

    all_levels_by_tol: dict[str, list[float]] = {}
    for tol, lvl_set in tol_level_sets.items():
        tol_attrs = hypercube.COORD_ATTRS.get(tol, {})
        descending = tol_attrs.get("stored_direction") == "decreasing"
        all_levels_by_tol[tol] = sorted(lvl_set, reverse=descending)

    time_map = {t: i for i, t in enumerate(all_times)}
    step_map = {s: i for i, s in enumerate(all_steps)}
    level_maps = {tol: {lv: i for i, lv in enumerate(lvs)} for tol, lvs in all_levels_by_tol.items()}

    arrays_v3: dict[str, dict[str, Any]] = {}
    arrays_v2: dict[str, dict[str, Any]] = {}
    attrs_v2: dict[str, dict[str, Any]] = {}
    inline_chunks: dict[str, bytes] = {}
    manifest: dict[str, dict[str, dict[str, Any]]] = {}
    missing_chunks: dict[str, list[str]] = {}
    codec_descriptors: dict[str, dict[str, Any]] = {}

    vref_entries: list[dict[str, Any]] = []
    vref_specs: list[dict[str, Any]] = []
    jump_map: dict[str, Any] = {}

    def _add_inline_coord(
        cname: str,
        vals: Any,
        *,
        dtype_code: str,
        v3_dtype: str,
        dims: Sequence[str],
        attrs: Mapping[str, Any],
        fill_val: Any,
    ) -> None:
        raw_bytes, shape = _encode_inline_array_bytes(vals, dtype_code)
        chunks = list(shape)
        c_attrs = dict(attrs)
        c_attrs["_ARRAY_DIMENSIONS"] = list(dims)
        arrays_v3[cname] = _make_zarr_v3_array_meta(
            shape=shape,
            chunks=chunks,
            data_type=v3_dtype,
            fill_value=fill_val,
            dimension_names=dims,
            attributes=c_attrs,
            codecs=[{"name": "bytes", "configuration": {"endian": "little"}}],
        )
        arrays_v2[cname] = _make_zarr_v2_array_meta(
            shape=shape,
            chunks=chunks,
            dtype_v2=dtype_code,
            fill_value=fill_val,
        )
        attrs_v2[cname] = c_attrs
        zero_coords = tuple(0 for _ in shape)
        inline_chunks[_chunk_v2_key(cname, zero_coords)] = raw_bytes
        inline_chunks[_chunk_v3_key(cname, zero_coords)] = raw_bytes

    first_rec = records[0]
    first_gcoords = first_rec.get("grid_coords") or {}
    geo_dims0 = first_rec["geo_dims"]
    if str(first_gcoords.get("kind")) == "regular_1d":
        _add_inline_coord(
            "latitude",
            first_gcoords["latitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=("latitude",),
            attrs=hypercube.COORD_ATTRS["latitude"],
            fill_val="NaN",
        )
        _add_inline_coord(
            "longitude",
            first_gcoords["longitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=("longitude",),
            attrs=hypercube.COORD_ATTRS["longitude"],
            fill_val="NaN",
        )
    elif str(first_gcoords.get("kind")) == "regular_2d":
        _add_inline_coord(
            "latitude",
            first_gcoords["latitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=geo_dims0,
            attrs=hypercube.COORD_ATTRS["latitude"],
            fill_val="NaN",
        )
        _add_inline_coord(
            "longitude",
            first_gcoords["longitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=geo_dims0,
            attrs=hypercube.COORD_ATTRS["longitude"],
            fill_val="NaN",
        )
    elif "latitudes" in first_gcoords and "longitudes" in first_gcoords:
        _add_inline_coord(
            "latitude",
            first_gcoords["latitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=("values",),
            attrs=hypercube.COORD_ATTRS["latitude"],
            fill_val="NaN",
        )
        _add_inline_coord(
            "longitude",
            first_gcoords["longitudes"],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=("values",),
            attrs=hypercube.COORD_ATTRS["longitude"],
            fill_val="NaN",
        )

    if all_numbers:
        _add_inline_coord(
            "number",
            all_numbers if len(all_numbers) > 1 else all_numbers[0],
            dtype_code="<i8",
            v3_dtype="int64",
            dims=("number",) if len(all_numbers) > 1 else (),
            attrs=hypercube.COORD_ATTRS["number"],
            fill_val=0,
        )

    _add_inline_coord(
        "time",
        all_times if len(all_times) > 1 else all_times[0],
        dtype_code="<i8",
        v3_dtype="int64",
        dims=("time",) if len(all_times) > 1 else (),
        attrs=hypercube.COORD_ATTRS["time"],
        fill_val=0,
    )
    _add_inline_coord(
        "step",
        all_steps if len(all_steps) > 1 else all_steps[0],
        dtype_code="<f8",
        v3_dtype="float64",
        dims=("step",) if len(all_steps) > 1 else (),
        attrs=hypercube.COORD_ATTRS["step"],
        fill_val="NaN",
    )

    import numpy as np

    t_arr = np.array(all_times if len(all_times) > 1 else all_times[0], dtype="int64")
    s_arr = np.array(all_steps if len(all_steps) > 1 else all_steps[0], dtype="float64")
    valid_dims, valid_data = hypercube.build_valid_time(t_arr, s_arr)
    _add_inline_coord(
        "valid_time",
        valid_data,
        dtype_code="<i8",
        v3_dtype="int64",
        dims=valid_dims,
        attrs=hypercube.COORD_ATTRS["valid_time"],
        fill_val=0,
    )

    for tol, levels in all_levels_by_tol.items():
        _add_inline_coord(
            tol,
            levels if len(levels) > 1 else levels[0],
            dtype_code="<f8",
            v3_dtype="float64",
            dims=(tol,) if len(levels) > 1 else (),
            attrs=hypercube.COORD_ATTRS.get(tol, {"long_name": tol, "units": "1"}),
            fill_val="NaN",
        )

    for cname, cvals in (("directionNumber", all_directions), ("frequencyNumber", all_frequencies)):
        if cvals:
            _add_inline_coord(
                cname,
                cvals if len(cvals) > 1 else cvals[0],
                dtype_code="<i8",
                v3_dtype="int64",
                dims=(cname,) if len(cvals) > 1 else (),
                attrs=hypercube.COORD_ATTRS.get(
                    cname,
                    {
                        "long_name": f"original GRIB coordinate for key: {cname}({cname})",
                        "units": "1",
                    },
                ),
                fill_val=0,
            )

    for vname, recs in by_var.items():
        tol = var_tol[vname]
        levels = all_levels_by_tol[tol]
        var_has_number = len(all_number_keys) > 1 and any(_msg_number(r["meta"]) is not None for r in recs)
        var_has_dir = len(all_dir_keys) > 1 and any(_msg_direction(r["meta"]) is not None for r in recs)
        var_has_freq = len(all_freq_keys) > 1 and any(_msg_frequency(r["meta"]) is not None for r in recs)

        lead_dims: list[str] = []
        lead_shape: list[int] = []
        if var_has_number:
            lead_dims.append("number")
            lead_shape.append(len(all_number_keys))
        if len(all_times) > 1:
            lead_dims.append("time")
            lead_shape.append(len(all_times))
        if len(all_steps) > 1:
            lead_dims.append("step")
            lead_shape.append(len(all_steps))
        if len(levels) > 1:
            lead_dims.append(tol)
            lead_shape.append(len(levels))
        if var_has_dir:
            lead_dims.append("directionNumber")
            lead_shape.append(len(all_dir_keys))
        if var_has_freq:
            lead_dims.append("frequencyNumber")
            lead_shape.append(len(all_freq_keys))

        geo_dims = recs[0]["geo_dims"]
        geo_shape = recs[0]["geo_shape"]
        full_dims = tuple(lead_dims) + tuple(geo_dims)
        full_shape = tuple(lead_shape) + tuple(geo_shape)
        chunk_shape = tuple([1] * len(lead_shape)) + tuple(geo_shape)
        alt_scan = len(geo_shape) == 2

        lv_map = level_maps[tol]
        by_lead: dict[tuple[int, ...], dict[str, Any]] = {}
        for rec in recs:
            m = rec["meta"]
            lead_idx_parts: list[int] = []
            if var_has_number:
                lead_idx_parts.append(number_map[_msg_number(m)])
            if len(all_times) > 1:
                lead_idx_parts.append(time_map[hypercube.from_grib_date_time(m)])
            if len(all_steps) > 1:
                lead_idx_parts.append(step_map[hypercube.from_grib_step(m)])
            if len(levels) > 1:
                lead_idx_parts.append(lv_map[float(m.get("level", 0.0))])
            if var_has_dir:
                lead_idx_parts.append(direction_map[_msg_direction(m)])
            if var_has_freq:
                lead_idx_parts.append(frequency_map[_msg_frequency(m)])
            lead_idx = tuple(lead_idx_parts)

            if lead_idx in by_lead:
                if duplicate_chunks == "error":
                    existing_ref = by_lead[lead_idx]
                    raise ValueError(
                        f"duplicate virtual chunk coordinate {lead_idx} for variable {vname!r}: "
                        f"{existing_ref['file_uri']}@{existing_ref['offset']} vs {rec['file_uri']}@{rec['offset']}"
                    )
                if duplicate_chunks == "first":
                    continue
            by_lead[lead_idx] = rec

        first_meta = recs[0]["meta"]
        edition = int(first_meta.get("edition", first_meta.get("editionNumber", 2)))
        codec_id = "gribx.grib1" if edition == 1 else "gribx.grib2"
        packing_type = str(first_meta.get("packingType", "grid_simple"))
        bits_per_value = int(first_meta.get("bitsPerValue", 16))
        codec_desc: dict[str, Any] = {
            "codec_id": codec_id,
            "edition": edition,
            "packing_type": packing_type,
            "bits_per_value": bits_per_value,
            "apply_alternative_row_scan": alt_scan,
            "rust_dtype": rust_dt,
            "chunks": {},
        }

        var_manifest: dict[str, dict[str, Any]] = {}
        var_missing: list[str] = []
        geo_zeros = tuple(0 for _ in geo_shape)
        lead_ranges = [range(n) for n in lead_shape] if lead_shape else [range(1)]
        grid_iter = itertools.product(*lead_ranges) if lead_shape else [()]
        for lead_idx in grid_iter:
            full_chunk_coords = tuple(lead_idx) + geo_zeros
            dot_key = _chunk_dot_key(full_chunk_coords)
            rec_opt = by_lead.get(lead_idx)
            if rec_opt is None:
                var_missing.append(dot_key)
                continue

            ref_dict: dict[str, Any] = {
                "path": rec_opt["file_uri"],
                "offset": int(rec_opt["offset"]),
                "length": int(rec_opt["length"]),
                "sub_index": int(rec_opt["sub_index"]),
                "apply_alternative_row_scan": alt_scan,
            }
            ji_obj = rec_opt.get("jump_info")
            if isinstance(ji_obj, str):
                ref_dict["jump_info"] = json.loads(ji_obj)
                jump_map[f"{vname}/{dot_key}"] = ji_obj
            elif ji_obj is not None:
                ref_dict["jump_info"] = json.loads(ji_obj.to_json())
                jump_map[f"{vname}/{dot_key}"] = ji_obj
            var_manifest[dot_key] = ref_dict
            codec_desc["chunks"][dot_key] = {
                "sub_index": int(rec_opt["sub_index"]),
                "packing_type": str(rec_opt["meta"].get("packingType", packing_type)),
                "has_jump_info": ji_obj is not None,
            }
            vref_entries.append(
                {
                    "var_name": vname,
                    "chunk_key": dot_key,
                    "url": rec_opt["file_uri"],
                    "offset": int(rec_opt["offset"]),
                    "length": int(rec_opt["length"]),
                }
            )

        if var_missing:
            missing_chunks[vname] = var_missing
        manifest[vname] = var_manifest
        codec_descriptors[vname] = codec_desc

        attrs: dict[str, Any] = {
            f"GRIB_{k}": first_meta[k]
            for k in (hypercube.DATA_ATTRIBUTES_KEYS + hypercube.EXTRA_DATA_ATTRIBUTES_KEYS)
            if k in first_meta
        }
        attrs["long_name"] = first_meta.get("name", vname)
        attrs["units"] = first_meta.get("units", "1")
        if "cfName" in first_meta and first_meta["cfName"] not in ("unknown", "undef"):
            attrs["standard_name"] = first_meta["cfName"]
        coord_keys = [
            *(("number",) if all_numbers and any(_msg_number(r["meta"]) is not None for r in recs) else ()),
            "time",
            "step",
            "valid_time",
            tol,
            *(
                ("directionNumber",)
                if all_directions and any(_msg_direction(r["meta"]) is not None for r in recs)
                else ()
            ),
            *(
                ("frequencyNumber",)
                if all_frequencies and any(_msg_frequency(r["meta"]) is not None for r in recs)
                else ()
            ),
            *(("latitude", "longitude") if "latitude" in arrays_v3 else ()),
        ]
        attrs["coordinates"] = " ".join(coord_keys)
        attrs["_ARRAY_DIMENSIONS"] = list(full_dims)
        attrs["gribx:codec"] = codec_id
        attrs["gribx:packing_type"] = packing_type

        sub_indices = {int(c["sub_index"]) for c in codec_desc["chunks"].values()}
        if len(sub_indices) > 1 and not decode_chunks:
            raise ValueError(
                f"variable {vname!r} spans multiple bundled sub_index values {sorted(sub_indices)!r}, "
                "which cannot be represented by a single array-level Zarr v3 codec with decode_chunks=False"
            )
        codec_cfg: dict[str, Any] = {
            "packing_type": packing_type,
            "bits_per_value": bits_per_value,
            "apply_alternative_row_scan": alt_scan,
        }
        if len(sub_indices) == 1:
            only_sub = next(iter(sub_indices))
            if only_sub != 0:
                codec_cfg["sub_index"] = only_sub
        v3_codecs: list[dict[str, Any]] = [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": codec_id, "configuration": codec_cfg},
        ]
        arrays_v3[vname] = _make_zarr_v3_array_meta(
            shape=full_shape,
            chunks=chunk_shape,
            data_type=v3_dt,
            fill_value="NaN",
            dimension_names=full_dims,
            attributes=attrs,
            codecs=v3_codecs,
        )
        arrays_v2[vname] = _make_zarr_v2_array_meta(
            shape=full_shape,
            chunks=chunk_shape,
            dtype_v2=v2_dt,
            fill_value="NaN",
            filters=None if decode_chunks else [{"id": codec_id}],
        )
        attrs_v2[vname] = attrs
        vref_specs.append(
            {
                "name": vname,
                "shape": list(full_shape),
                "chunks": list(chunk_shape),
                "dtype": v2_dt,
                "dims": list(full_dims),
                "attrs": {k: str(v) for k, v in attrs.items() if k != "_ARRAY_DIMENSIONS"},
                "codec_id": codec_id,
            }
        )

    if strict_missing and missing_chunks:
        raise ValueError(f"missing virtual chunks detected: {missing_chunks!r}")

    vrefs_json = to_virtual_references(
        vref_entries,
        specs=vref_specs,
        jump_info=jump_map or None,
    )
    return GribManifestStore(
        arrays=arrays_v3,
        array_v2_meta=arrays_v2,
        array_v2_attrs=attrs_v2,
        manifest=manifest,
        missing_chunks=missing_chunks,
        codec_descriptors=codec_descriptors,
        inline_chunks=inline_chunks,
        virtual_references_json=vrefs_json,
        dtype=rust_dt,
        zarr_format=zarr_format,
        decode_chunks=decode_chunks,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        max_concurrency=max_concurrency,
    )


_ZARR_V2_TO_V3_DTYPE: dict[str, str] = {
    "<f8": "float64",
    ">f8": "float64",
    "f8": "float64",
    "float64": "float64",
    "<f4": "float32",
    ">f4": "float32",
    "f4": "float32",
    "float32": "float32",
    "<i8": "int64",
    ">i8": "int64",
    "i8": "int64",
    "int64": "int64",
    "<i4": "int32",
    ">i4": "int32",
    "i4": "int32",
    "int32": "int32",
    "<i2": "int16",
    ">i2": "int16",
    "i2": "int16",
    "int16": "int16",
    "|i1": "int8",
    "i1": "int8",
    "int8": "int8",
    "<u8": "uint64",
    ">u8": "uint64",
    "u8": "uint64",
    "uint64": "uint64",
    "<u4": "uint32",
    ">u4": "uint32",
    "u4": "uint32",
    "uint32": "uint32",
    "<u2": "uint16",
    ">u2": "uint16",
    "u2": "uint16",
    "uint16": "uint16",
    "|u1": "uint8",
    "u1": "uint8",
    "uint8": "uint8",
    "|b1": "bool",
    "b1": "bool",
    "bool": "bool",
}


def _zarr_v3_dtype_from_v2(v2_dt: str, default_v3_dt: str) -> str:
    return _ZARR_V2_TO_V3_DTYPE.get(v2_dt.strip().lower(), default_v3_dt)


def _infer_shape_from_chunk_keys(chunks_map: Mapping[str, Any]) -> tuple[list[int], list[int]]:
    """Infer ``(shape, chunks)`` when Kerchunk/virtual refs omit ``.zarray`` specs."""
    if not chunks_map:
        return [0], [1]
    parsed: list[tuple[int, ...]] = []
    for k in chunks_map:
        parts = k.split(".")
        if not all(p.isdigit() for p in parts):
            return [], []
        parsed.append(tuple(int(p) for p in parts))
    ndims = {len(p) for p in parsed}
    if len(ndims) != 1:
        return [], []
    ndim = next(iter(ndims))
    shape = [max(c[d] for c in parsed) + 1 for d in range(ndim)]
    return shape, [1] * ndim


def _build_manifest_from_virtual_refs(
    vrefs_json: str,
    *,
    dtype: str,
    zarr_format: int,
    duplicate_chunks: Literal["error", "first", "last"],
    strict_missing: bool,
    decode_chunks: bool,
    fetcher: Callable[..., Any] | None,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    prefer_local: bool,
    definitions_path: list[str] | None,
    max_concurrency: int | None = None,
) -> GribManifestStore:
    doc = json.loads(vrefs_json)
    if not isinstance(doc, Mapping) or "refs" not in doc or not isinstance(doc["refs"], Mapping):
        raise ValueError("virtual references JSON must be a mapping containing 'refs'")

    refs = doc["refs"]
    raw_jump = doc.get("jump_info")
    jump_by_key: dict[str, Any] = dict(raw_jump) if isinstance(raw_jump, Mapping) else {}

    rust_dt, default_v2_dt, default_v3_dt = _normalize_manifest_dtype(dtype)
    var_zarray: dict[str, dict[str, Any]] = {}
    var_zattrs: dict[str, dict[str, Any]] = {}
    raw_chunks_by_var: dict[str, dict[str, tuple[str, int, int]]] = {}

    for key, val in refs.items():
        if key == ".zgroup":
            continue
        if key.endswith("/.zarray"):
            var_name = key[: -len("/.zarray")]
            var_zarray[var_name] = json.loads(val) if isinstance(val, str) else dict(val)
        elif key.endswith("/.zattrs"):
            var_name = key[: -len("/.zattrs")]
            var_zattrs[var_name] = json.loads(val) if isinstance(val, str) else dict(val)
        elif isinstance(val, (list, tuple)) and len(val) == 3:
            var_name, _, chunk_key = key.partition("/")
            if not chunk_key:
                var_name, chunk_key = "var", key
            url_val, off_val, len_val = str(val[0]), int(val[1]), int(val[2])
            if not url_val or off_val < 0 or len_val <= 0:
                raise ValueError(f"invalid virtual chunk reference at {key!r}: {val!r}")
            cmap = raw_chunks_by_var.setdefault(var_name, {})
            if chunk_key in cmap and duplicate_chunks == "error":
                raise ValueError(f"duplicate chunk key {key!r}")
            if chunk_key not in cmap or duplicate_chunks == "last":
                cmap[chunk_key] = (url_val, off_val, len_val)

    all_vars = sorted(set(var_zarray) | set(raw_chunks_by_var))
    if not all_vars:
        raise ValueError("virtual references contain no arrays or chunk entries")

    arrays_v3: dict[str, dict[str, Any]] = {}
    arrays_v2: dict[str, dict[str, Any]] = {}
    attrs_v2: dict[str, dict[str, Any]] = {}
    manifest: dict[str, dict[str, dict[str, Any]]] = {}
    missing_chunks: dict[str, list[str]] = {}
    codec_descriptors: dict[str, dict[str, Any]] = {}

    for vname in all_vars:
        zarr_meta = var_zarray.get(vname)
        zatt = dict(var_zattrs.get(vname, {}))
        chunks_map = raw_chunks_by_var.get(vname, {})
        if zarr_meta is not None:
            shape = [int(s) for s in zarr_meta["shape"]]
            chunks = [int(c) for c in zarr_meta["chunks"]]
            v2_dt = str(zarr_meta.get("dtype") or default_v2_dt)
            v3_dt = _zarr_v3_dtype_from_v2(v2_dt, default_v3_dt)
            filters = zarr_meta.get("filters")
            codec_id = (
                str(filters[0]["id"])
                if isinstance(filters, list) and filters and isinstance(filters[0], Mapping)
                else "gribx.grib2"
            )
        else:
            shape, chunks = _infer_shape_from_chunk_keys(chunks_map)
            v2_dt = default_v2_dt
            v3_dt = default_v3_dt
            codec_id = "gribx.grib2"

        dims = list(zatt.get("_ARRAY_DIMENSIONS") or [f"dim_{i}" for i in range(len(shape))])
        zatt["_ARRAY_DIMENSIONS"] = dims
        grid_bounds = [max(1, math.ceil(s / c)) for s, c in zip(shape, chunks)] if (shape and chunks) else []

        var_manifest: dict[str, dict[str, Any]] = {}
        var_missing: list[str] = []
        chunk_codecs: dict[str, Any] = {}

        def _make_ref(dot_k: str, u: str, o: int, ln: int, ndim: int = len(shape)) -> dict[str, Any]:
            ref_entry: dict[str, Any] = {
                "path": u,
                "offset": o,
                "length": ln,
                "sub_index": 0,
                "apply_alternative_row_scan": ndim >= 2,
            }
            full_k = f"{vname}/{dot_k}"
            if full_k in jump_by_key:
                ref_entry["jump_info"] = jump_by_key[full_k]
            chunk_codecs[dot_k] = {"sub_index": 0, "has_jump_info": full_k in jump_by_key}
            return ref_entry

        if grid_bounds:
            for coords in itertools.product(*(range(b) for b in grid_bounds)):
                dot_key = _chunk_dot_key(coords)
                if dot_key not in chunks_map:
                    var_missing.append(dot_key)
                    continue
                u, o, ln = chunks_map[dot_key]
                var_manifest[dot_key] = _make_ref(dot_key, u, o, ln)
        else:
            for dot_key, (u, o, ln) in chunks_map.items():
                var_manifest[dot_key] = _make_ref(dot_key, u, o, ln)

        if var_missing:
            missing_chunks[vname] = var_missing
        manifest[vname] = var_manifest
        codec_descriptors[vname] = {
            "codec_id": codec_id,
            "apply_alternative_row_scan": len(shape) >= 2,
            "rust_dtype": rust_dt,
            "chunks": chunk_codecs,
        }
        fill_val: Any = 0 if v3_dt.startswith(("int", "uint")) else (False if v3_dt == "bool" else "NaN")
        arrays_v3[vname] = _make_zarr_v3_array_meta(
            shape=shape,
            chunks=chunks,
            data_type=v3_dt,
            fill_value=fill_val,
            dimension_names=dims,
            attributes=zatt,
            codecs=[
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": codec_id, "configuration": {"apply_alternative_row_scan": len(shape) >= 2}},
            ],
        )
        arrays_v2[vname] = _make_zarr_v2_array_meta(
            shape=shape,
            chunks=chunks,
            dtype_v2=v2_dt,
            fill_value=fill_val,
            filters=None if decode_chunks else [{"id": codec_id}],
        )
        attrs_v2[vname] = zatt

    if strict_missing and missing_chunks:
        raise ValueError(f"missing virtual chunks detected: {missing_chunks!r}")

    return GribManifestStore(
        arrays=arrays_v3,
        array_v2_meta=arrays_v2,
        array_v2_attrs=attrs_v2,
        manifest=manifest,
        missing_chunks=missing_chunks,
        codec_descriptors=codec_descriptors,
        inline_chunks={},
        virtual_references_json=vrefs_json,
        dtype=rust_dt,
        zarr_format=zarr_format,
        decode_chunks=decode_chunks,
        fetcher=fetcher,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        allow_env_proxy=allow_env_proxy,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        max_concurrency=max_concurrency,
    )


def to_zarr_manifest_store(
    source: str | os.PathLike[str] | Mapping[str, Any] | Iterable[Any],
    *,
    specs: Iterable[Mapping[str, Any]] | None = None,
    url: str | None = None,
    jump_info: Any = None,
    filter_by_keys: Mapping[str, Any] | Callable[[Mapping[str, Any]], bool] | None = None,
    dtype: str = "float64",
    zarr_format: int = 3,
    include_jump_info: bool = True,
    duplicate_chunks: Literal["error", "first", "last"] = "error",
    strict_missing: bool = False,
    backend: Literal["auto", "gribx", "virtualizarr", "zarr"] = "auto",
    fetcher: Callable[..., Any] | None = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
    prefer_local: bool = False,
    definitions_path: Sequence[str | os.PathLike[str]] | None = None,
    decode_chunks: bool = True,
    max_concurrency: int | None = None,
) -> Any:
    """Build a Zarr v3 ``GribManifestStore`` (or optional ``virtualizarr``/``zarr`` store) from GRIB sources.

    Supports local files, glob patterns, multi-file archives, remote GRIB URLs, pre-parsed
    index entries, and Kerchunk/VirtualiZarr JSON documents while keeping ``zarr``,
    ``virtualizarr``, ``icechunk``, and ``xarray`` strictly optional.
    """
    if duplicate_chunks not in ("error", "first", "last"):
        raise ValueError(
            f"unsupported duplicate_chunks {duplicate_chunks!r}; expected 'error', 'first', or 'last'"
        )
    if backend not in ("auto", "gribx", "virtualizarr", "zarr"):
        raise ValueError(
            f"unsupported backend {backend!r}; expected 'auto', 'gribx', 'virtualizarr', or 'zarr'"
        )

    defs_list = defs_list_or_none(definitions_path)
    specs_dicts: list[dict[str, Any]] | None = [dict(s) for s in specs] if specs is not None else None

    store: GribManifestStore
    vrefs_json: str | None = None
    local_paths: list[str] | None = None

    if isinstance(source, GribManifestStore):
        store = source
    elif isinstance(source, Mapping):
        vrefs_json = (
            json.dumps(source)
            if "refs" in source
            else to_virtual_references([source], specs=specs_dicts, url=url, jump_info=jump_info)
        )
    elif isinstance(source, str) and source.lstrip().startswith("{"):
        vrefs_json = source
    elif isinstance(source, str) and _is_remote_uri(source):
        entries_list = probe_remote_index(
            source,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            fetcher=fetcher,
            allow_env_proxy=allow_env_proxy,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            max_concurrency=max_concurrency,
        )
        if filter_by_keys:
            matcher = _compile_entry_matcher(filter_by_keys)
            entries_list = [e for e in entries_list if matcher(e)]
        vrefs_json = to_virtual_references(entries_list, specs=specs_dicts, url=source, jump_info=jump_info)
    elif isinstance(source, (str, os.PathLike)):
        local_paths = _resolve_local_grib_paths(source)
    else:
        items = list(source)
        if not items:
            raise ValueError("source iterable cannot be empty")
        if all(isinstance(item, Mapping) for item in items):
            vrefs_json = to_virtual_references(items, specs=specs_dicts, url=url, jump_info=jump_info)
        else:
            local_paths = _resolve_local_grib_paths(items)

    if vrefs_json is not None:
        store = _build_manifest_from_virtual_refs(
            vrefs_json,
            dtype=dtype,
            zarr_format=zarr_format,
            duplicate_chunks=duplicate_chunks,
            strict_missing=strict_missing,
            decode_chunks=decode_chunks,
            fetcher=fetcher,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            max_concurrency=max_concurrency,
        )
    elif local_paths is not None:
        store = _build_manifest_from_local_files(
            local_paths,
            filter_by_keys=filter_by_keys,
            dtype=dtype,
            zarr_format=zarr_format,
            include_jump_info=include_jump_info,
            duplicate_chunks=duplicate_chunks,
            strict_missing=strict_missing,
            decode_chunks=decode_chunks,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            max_concurrency=max_concurrency,
        )

    if backend == "virtualizarr":
        return store.to_virtualizarr()
    if backend == "zarr":
        return store.as_zarr_store(max_concurrency=max_concurrency)
    return store


def _run_coro_sync(awaitable: Awaitable[Any]) -> Any:
    async def _await_value() -> Any:
        return await awaitable

    coro = awaitable if inspect.iscoroutine(awaitable) else _await_value()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _virtual_chunk_prefix_from_uri(uri: str) -> str | None:
    """Return a normalized directory URL prefix for Icechunk ``VirtualChunkContainer``."""
    raw = str(uri).strip()
    if not raw:
        return None
    if raw.startswith("file://"):
        parsed = urllib.parse.urlsplit(raw)
        dir_path = posixpath.dirname(parsed.path or "/")
        if not dir_path.endswith("/"):
            dir_path += "/"
        return urllib.parse.urlunsplit(("file", parsed.netloc, dir_path, "", ""))
    if "://" in raw:
        parsed = urllib.parse.urlsplit(raw)
        dir_path = parsed.path.rsplit("/", 1)[0] + "/" if "/" in parsed.path else "/"
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, dir_path, "", ""))
    if "/" in raw or os.sep in raw:
        parent = Path(raw).resolve().parent.as_uri()
        return parent if parent.endswith("/") else parent + "/"
    return None


def _resolve_icechunk_repository(
    repository: Any,
    manifest_store: GribManifestStore,
    *,
    authorize_virtual_chunk_access: bool,
) -> tuple[Any, Any]:
    """Return ``(repo_obj, optional_icechunk_module)`` from an existing repo or path."""
    if hasattr(repository, "writable_session"):
        return repository, None

    icechunk = _import_optional_package("icechunk", feature="commit_to_icechunk")
    if isinstance(repository, (str, os.PathLike)):
        repo_path = os.fspath(repository)
        storage = icechunk.local_filesystem_storage(repo_path)
    else:
        storage = repository

    config = None
    if authorize_virtual_chunk_access and hasattr(icechunk, "RepositoryConfig"):
        try:
            config = icechunk.RepositoryConfig.default()
            prefixes = sorted(
                {
                    pfx
                    for cmap in manifest_store.manifest.values()
                    for ref in cmap.values()
                    if (pfx := _virtual_chunk_prefix_from_uri(str(ref["path"]))) is not None
                }
            )
            if (
                prefixes
                and hasattr(icechunk, "VirtualChunkContainer")
                and hasattr(config, "set_virtual_chunk_container")
            ):
                for pfx in prefixes:
                    if pfx.startswith("file://"):
                        local_dir = _local_path_from_uri(pfx)
                        cont_store = (
                            icechunk.local_filesystem_store(local_dir) if local_dir is not None else None
                        )
                    else:
                        cont_store = icechunk.http_store(pfx) if hasattr(icechunk, "http_store") else None
                    if cont_store is not None:
                        config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(pfx, cont_store))
        except Exception:
            config = None

    repo = (
        icechunk.Repository.open_or_create(storage=storage, config=config)
        if config is not None
        else icechunk.Repository.open_or_create(storage=storage)
    )
    return repo, icechunk


def commit_to_icechunk(
    source: Any,
    repository: Any,
    *,
    branch: str = "main",
    message: str = "Commit GRIB virtual references from gribx",
    mode: Literal["error", "overwrite", "append"] = "error",
    author: str | None = None,
    authorize_virtual_chunk_access: bool = True,
    validate_refs: bool = True,
    strict_missing: bool = False,
    **store_kwargs: Any,
) -> dict[str, Any]:
    """Transactionally commit GRIB virtual chunk references and Zarr v3 metadata to Icechunk.

    Accepts either a real Icechunk repository/path (lazily importing ``icechunk`` with a clear
    ``ImportError`` when absent) or any duck-typed repository implementing
    ``writable_session(branch)`` with ``session.store.set_virtual_ref(...)`` and ``session.commit(...)``.
    Refuses to silently overwrite existing chunks unless ``mode='overwrite'`` or ``mode='append'``.
    """
    if mode not in ("error", "overwrite", "append"):
        raise ValueError(f"unsupported commit mode {mode!r}; expected 'error', 'overwrite', or 'append'")

    manifest_store = (
        source
        if isinstance(source, GribManifestStore)
        else to_zarr_manifest_store(source, strict_missing=strict_missing, **store_kwargs)
    )
    if strict_missing and manifest_store.missing_chunks:
        raise ValueError(f"cannot commit with missing virtual chunks: {manifest_store.missing_chunks!r}")

    for var_name, cmap in manifest_store.manifest.items():
        sub_indices = {int(ref.get("sub_index", 0)) for ref in cmap.values()}
        if len(sub_indices) > 1:
            raise ValueError(
                f"variable {var_name!r} spans multiple bundled sub_index values {sorted(sub_indices)!r}; "
                "Icechunk Zarr v3 array codecs require a uniform sub_index per variable"
            )

    if validate_refs:
        for var_name, cmap in manifest_store.manifest.items():
            for dot_key, ref in cmap.items():
                loc = str(ref.get("path") or "")
                off = int(ref.get("offset", -1))
                ln = int(ref.get("length", 0))
                if not loc or off < 0 or ln <= 0:
                    raise ValueError(
                        f"invalid virtual reference for {var_name}/{dot_key}: path={loc!r}, offset={off}, length={ln}"
                    )

    repo, _ = _resolve_icechunk_repository(
        repository,
        manifest_store,
        authorize_virtual_chunk_access=authorize_virtual_chunk_access,
    )
    session = repo.writable_session(branch)
    store = session.store

    set_vref_fn = getattr(store, "set_virtual_ref", None)
    if not callable(set_vref_fn):
        raise TypeError("Icechunk session store does not expose 'set_virtual_ref'")

    set_sync_fn = getattr(store, "set_sync", None)
    set_async_fn = getattr(store, "set", None)
    setitem_fn = getattr(store, "__setitem__", None)
    if not (callable(set_sync_fn) or callable(set_async_fn) or callable(setitem_fn)):
        raise TypeError(
            "Icechunk session store does not expose 'set_sync', 'set', or '__setitem__' to persist metadata"
        )

    # Guard against accidental silent overwrite of existing arrays or chunks.
    def _icechunk_key_exists(target_store: Any, key: str) -> bool:
        checker = getattr(target_store, "exists_sync", None) or getattr(target_store, "exists", None)
        if callable(checker):
            res = checker(key)
            if inspect.isawaitable(res):
                res = _run_coro_sync(res)
            return bool(res)
        return hasattr(target_store, "__contains__") and key in target_store

    use_zarr_buffer = [False]

    def _to_zarr_buffer(raw_bytes: bytes) -> Any:
        buf_mod = _import_optional_package(
            "zarr.core.buffer", feature="commit_to_icechunk", package_name="zarr"
        )
        proto = buf_mod.default_buffer_prototype()
        buf_cls = getattr(proto, "buffer", proto)
        if hasattr(buf_cls, "from_bytes"):
            return buf_cls.from_bytes(raw_bytes)
        return buf_cls.from_buffer(raw_bytes)

    def _write_meta_bytes(key: str, raw_bytes: bytes) -> None:
        if callable(set_sync_fn):
            res = set_sync_fn(key, raw_bytes)
            if inspect.isawaitable(res):
                _run_coro_sync(res)
            return
        if callable(set_async_fn):
            payload = _to_zarr_buffer(raw_bytes) if use_zarr_buffer[0] else raw_bytes
            try:
                res = set_async_fn(key, payload)
                if inspect.isawaitable(res):
                    _run_coro_sync(res)
            except TypeError:
                if use_zarr_buffer[0]:
                    raise
                zbuf = _to_zarr_buffer(raw_bytes)
                use_zarr_buffer[0] = True
                res = set_async_fn(key, zbuf)
                if inspect.isawaitable(res):
                    _run_coro_sync(res)
            return
        store[key] = raw_bytes

    if mode == "error":
        for var_name in manifest_store.manifest:
            v3_key = f"{var_name}/zarr.json"
            if _icechunk_key_exists(store, v3_key):
                raise FileExistsError(
                    f"target array {var_name!r} already exists on branch {branch!r}; "
                    "pass mode='overwrite' or mode='append' explicitly"
                )

    # Persist Zarr v3 metadata (with full GRIB codec pipeline for data arrays) and inline coords.
    for meta_key, raw_bytes in manifest_store._meta_bytes.items():
        is_v3_meta = meta_key == "zarr.json" or meta_key.endswith("/zarr.json")
        is_v3_coord_chunk = "/c/" in meta_key or meta_key.endswith("/c")
        if not (is_v3_meta or is_v3_coord_chunk):
            continue
        if mode == "append" and _icechunk_key_exists(store, meta_key):
            continue
        payload_bytes = raw_bytes
        if meta_key.endswith("/zarr.json"):
            arr_name = meta_key[: -len("/zarr.json")]
            if arr_name in manifest_store._data_grid_shapes and arr_name in manifest_store.arrays:
                payload_bytes = json.dumps(manifest_store.arrays[arr_name], separators=(",", ":")).encode(
                    "utf-8"
                )
        _write_meta_bytes(meta_key, payload_bytes)

    committed_chunks = 0
    for var_name, cmap in manifest_store.manifest.items():
        for dot_key, ref in cmap.items():
            coords = (
                tuple(int(p) for p in dot_key.split("."))
                if (dot_key != "0" or manifest_store._data_grid_shapes.get(var_name))
                else ()
            )
            chunk_path = _chunk_v3_key(var_name, coords)
            if _icechunk_key_exists(store, chunk_path):
                if mode == "error":
                    raise FileExistsError(
                        f"virtual chunk {chunk_path!r} already exists; pass mode='overwrite' explicitly"
                    )
                if mode == "append":
                    continue
            vref_res = set_vref_fn(
                chunk_path,
                str(ref["path"]),
                offset=int(ref["offset"]),
                length=int(ref["length"]),
            )
            if inspect.isawaitable(vref_res):
                _run_coro_sync(vref_res)
            committed_chunks += 1

    commit_kwargs: dict[str, Any] = {}
    if author is not None:
        try:
            sig = inspect.signature(session.commit)
            if "author" in sig.parameters:
                commit_kwargs["author"] = author
        except (ValueError, TypeError):
            pass
    snapshot_id = session.commit(message, **commit_kwargs)
    if inspect.isawaitable(snapshot_id):
        snapshot_id = _run_coro_sync(snapshot_id)

    return {
        "snapshot_id": snapshot_id,
        "branch": branch,
        "message": message,
        "mode": mode,
        "arrays": list(manifest_store.arrays.keys()),
        "virtual_chunks_committed": committed_chunks,
        "missing_chunks": {k: list(v) for k, v in manifest_store.missing_chunks.items()},
        "codec_descriptors": manifest_store.codec_descriptors,
        "virtual_references_json": manifest_store.virtual_references_json,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib AWS SigV4, Duck-Typed ByteRangeSource Adapters, and Remote ZIP
# ---------------------------------------------------------------------------

_DEFAULT_ZIP_MAX_MEMBERS = 4096
_DEFAULT_ZIP_MAX_CD_BYTES = 64 * 1024 * 1024
_DEFAULT_ZIP_INITIAL_TAIL_BYTES = 4096


def _extract_s3_region_from_host(host: str) -> str | None:
    lower = host.lower().rstrip(".")
    for suffix in (".amazonaws.com", ".amazonaws.com.cn"):
        if not lower.endswith(suffix):
            continue
        prefix = lower[: -len(suffix)]
        parts = prefix.split(".")
        for idx, part in enumerate(parts):
            if part == "s3" and idx + 1 < len(parts):
                cand = parts[idx + 1]
                if cand and cand != "dualstack":
                    return cand
                if cand == "dualstack" and idx + 2 < len(parts):
                    return parts[idx + 2]
            if part.startswith("s3-") and len(part) > 3:
                return part[3:]
    return None


def _format_sigv4_timestamp(
    timestamp: datetime.datetime | str | None,
) -> tuple[str, str]:
    if timestamp is None:
        dt = datetime.datetime.now(datetime.timezone.utc)
        amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
        return amz_date, amz_date[:8]
    if isinstance(timestamp, str):
        ts = timestamp.strip()
        if len(ts) != 16 or ts[8] != "T" or not ts.endswith("Z"):
            raise ValueError(f"timestamp string must match YYYYMMDDTHHMMSSZ, got {timestamp!r}")
        return ts, ts[:8]
    dt = (
        timestamp.replace(tzinfo=datetime.timezone.utc)
        if timestamp.tzinfo is None
        else timestamp.astimezone(datetime.timezone.utc)
    )
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    return amz_date, amz_date[:8]


def _canonical_uri(path: str, *, service: str) -> str:
    if not path:
        return "/"
    if service == "s3":
        # S3 preserves path segments without dot/slash collapsing; encode each
        # segment individually so '%2F' inside an object key stays '%2F'.
        raw = path if path.startswith("/") else f"/{path}"
        return "/".join(urllib.parse.quote(urllib.parse.unquote(seg), safe="-_.~") for seg in raw.split("/"))
    # Non-S3 SigV4: collapse leading '//' (posixpath.normpath keeps leading '//'
    # per POSIX), normalize segments, and URI-encode each segment twice.
    norm_in = "/" + path.lstrip("/") if path.startswith("/") else path
    norm = posixpath.normpath(norm_in)
    if path.endswith("/") and not norm.endswith("/"):
        norm = f"{norm}/"
    if not norm.startswith("/"):
        norm = f"/{norm}"
    return (
        "/".join(
            urllib.parse.quote(
                urllib.parse.quote(urllib.parse.unquote(seg), safe="-_.~"),
                safe="-_.~",
            )
            for seg in norm.split("/")
        )
        or "/"
    )


def _canonical_query(query: str) -> str:
    if not query:
        return ""
    encoded_pairs: list[tuple[str, str]] = []
    for part in query.split("&"):
        if not part:
            continue
        if "=" in part:
            raw_k, raw_v = part.split("=", 1)
        else:
            raw_k, raw_v = part, ""
        # Use unquote (not parse_qsl/unquote_plus) so literal '+' encodes as '%2B'.
        dec_k = urllib.parse.unquote(raw_k)
        dec_v = urllib.parse.unquote(raw_v)
        encoded_pairs.append(
            (
                urllib.parse.quote(dec_k, safe="-_.~"),
                urllib.parse.quote(dec_v, safe="-_.~"),
            )
        )
    encoded_pairs.sort()
    return "&".join(f"{k}={v}" for k, v in encoded_pairs)


def _sigv4_host_header(parsed: urllib.parse.SplitResult) -> str:
    host = (parsed.hostname or "").lower()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = parsed.port
    scheme = parsed.scheme.lower()
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        return f"{host}:{port}"
    return host


def _hmac_sha256(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def sign_aws_sigv4(
    method: str,
    url: str,
    *,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    session_token: str | None = None,
    region: str | None = None,
    service: str = "s3",
    headers: Mapping[str, str] | None = None,
    payload: bytes | None = None,
    unsigned_payload: bool = False,
    timestamp: datetime.datetime | str | None = None,
    include_content_sha256: bool | None = None,
) -> dict[str, str]:
    """Sign an HTTP request with AWS Signature Version 4 using Python stdlib only.

    Returns a header dictionary containing ``Host``, ``X-Amz-Date``,
    ``Authorization`` (plus ``X-Amz-Content-Sha256`` for S3 and
    ``X-Amz-Security-Token`` when ``session_token`` is set), preserving any
    caller-supplied headers such as ``Range``.
    """
    ak = access_key_id if access_key_id is not None else os.environ.get("AWS_ACCESS_KEY_ID")
    sk = secret_access_key if secret_access_key is not None else os.environ.get("AWS_SECRET_ACCESS_KEY")
    st = session_token if session_token is not None else os.environ.get("AWS_SESSION_TOKEN")
    if not ak or not sk:
        raise ValueError(
            "AWS SigV4 signing requires access_key_id and secret_access_key "
            "(or AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY environment variables)"
        )

    resolved_url = resolve_remote_url(url)
    parsed = urllib.parse.urlsplit(resolved_url)
    host_val = _sigv4_host_header(parsed)
    if not host_val:
        raise ValueError(f"cannot sign URL without host: {url!r}")

    eff_region = (
        region
        or _extract_s3_region_from_host(parsed.hostname or "")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-east-1"
    )
    amz_date, date_stamp = _format_sigv4_timestamp(timestamp)
    payload_hash = (
        "UNSIGNED-PAYLOAD"
        if unsigned_payload
        else hashlib.sha256(b"" if payload is None else payload).hexdigest()
    )
    emit_sha256 = (service == "s3") if include_content_sha256 is None else bool(include_content_sha256)

    # Normalize headers (case-insensitive merge without duplicate keys).
    lower_map: dict[str, str] = {}
    out_headers: dict[str, str] = {}
    key_by_lower: dict[str, str] = {}

    def _set_header(name: str, value: str) -> None:
        lk = name.lower()
        prev_key = key_by_lower.pop(lk, None)
        if prev_key is not None and prev_key != name:
            out_headers.pop(prev_key, None)
        key_by_lower[lk] = name
        out_headers[name] = value
        lower_map[lk] = " ".join(value.split())

    if headers:
        for raw_k, raw_v in headers.items():
            clean_k = str(raw_k).strip()
            if clean_k.lower() == "authorization":
                continue
            _set_header(clean_k, str(raw_v).strip())

    if "host" not in lower_map:
        _set_header("Host", host_val)

    _set_header("X-Amz-Date", amz_date)

    if emit_sha256:
        _set_header("X-Amz-Content-Sha256", payload_hash)

    if st:
        _set_header("X-Amz-Security-Token", st)

    sorted_keys = sorted(lower_map.keys())
    canonical_headers = "".join(f"{k}:{lower_map[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)

    canonical_request = "\n".join(
        [
            method.upper(),
            _canonical_uri(parsed.path, service=service),
            _canonical_query(parsed.query),
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    credential_scope = f"{date_stamp}/{eff_region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    k_date = _hmac_sha256(f"AWS4{sk}".encode(), date_stamp.encode("utf-8"))
    k_region = _hmac_sha256(k_date, eff_region.encode("utf-8"))
    k_service = _hmac_sha256(k_region, service.encode("utf-8"))
    k_signing = _hmac_sha256(k_service, b"aws4_request")
    signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

    out_headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={ak}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return out_headers


def _make_sigv4_header_provider(
    sigv4_cfg: bool | Mapping[str, Any],
) -> Callable[[str, str, dict[str, str]], Mapping[str, str]]:
    cfg = dict(sigv4_cfg) if isinstance(sigv4_cfg, Mapping) else {}

    def _sign(method: str, target_url: str, base_headers: dict[str, str]) -> Mapping[str, str]:
        sign_hdrs = {k: v for k, v in base_headers.items() if k.lower() != "connection"}
        return sign_aws_sigv4(method, target_url, headers=sign_hdrs, **cfg)

    return _sign


def make_sigv4_fetcher(
    *,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    session_token: str | None = None,
    region: str | None = None,
    service: str = "s3",
    unsigned_payload: bool = False,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
) -> Callable[..., bytes]:
    """Return a reusable AWS SigV4-authenticated Range fetcher callable for ``open_remote``."""
    sig_cfg: dict[str, Any] = {
        "access_key_id": access_key_id,
        "secret_access_key": secret_access_key,
        "session_token": session_token,
        "region": region,
        "service": service,
        "unsigned_payload": unsigned_payload,
    }
    provider = _make_sigv4_header_provider(sig_cfg)
    timeout_eff = _effective_timeout(connect_timeout, read_timeout)

    def _fetcher(
        url: str,
        byte_range: tuple[int, int] | None = None,
        *,
        timeout: float | None = None,
    ) -> bytes:
        client = _HttpKeepAliveClient(
            timeout if timeout is not None else timeout_eff,
            allow_env_proxy,
            header_provider=provider,
        )
        try:
            body, _, _ = client.fetch_with_meta(
                url,
                byte_range,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
            )
            return body
        finally:
            client.close()

    return _fetcher


def _validate_byte_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int, int]]:
    non_empty: list[tuple[int, int, int]] = []
    for idx, (off, ln) in enumerate(ranges):
        o = int(off)
        n = int(ln)
        if o < 0 or n < 0:
            raise ValueError(f"offset ({o}) and length ({n}) must be non-negative")
        if n > 0:
            non_empty.append((idx, o, n))
    return non_empty


@runtime_checkable
class ByteRangeSource(Protocol):
    """Duck-typed protocol for positioned byte-range readers (HTTP, obstore, fsspec, local)."""

    def total_len(self) -> int | None: ...

    def read_range(self, offset: int, length: int) -> bytes: ...

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]: ...


class HttpRangeSource:
    """Zero-dependency HTTP/HTTPS/S3/GCS ``ByteRangeSource`` with optional AWS SigV4 signing."""

    def __init__(
        self,
        url: str,
        *,
        connect_timeout: float = 10.0,
        read_timeout: float = 30.0,
        allow_env_proxy: bool = False,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
        aws_sigv4: bool | Mapping[str, Any] | None = None,
        header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
        total_length: int | None = None,
        max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    ) -> None:
        self.url = resolve_remote_url(url)
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._max_concurrency = _resolve_sync_max_concurrency(
            max_concurrency,
            has_custom_fetcher=False,
        )
        self._total_len: int | None = total_length
        self._state_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._executor_workers: int = 0
        self._executor_in_use: int = 0
        self._closed = False
        self._window_cache: dict[tuple[_PlannerBudgetKey, int, int], int] = {}
        self._chunk_bytes_cache: dict[tuple[_PlannerBudgetKey, int], int] = {}
        provider = header_provider
        if provider is None and aws_sigv4:
            provider = _make_sigv4_header_provider(aws_sigv4)
        self._client = _ThreadSafeHttpKeepAlivePool(
            _effective_timeout(connect_timeout, read_timeout),
            allow_env_proxy,
            header_provider=provider,
        )

    def _acquire_executor(self, target_workers: int) -> concurrent.futures.ThreadPoolExecutor:
        retired: concurrent.futures.ThreadPoolExecutor | None = None
        with self._executor_lock:
            if self._closed:
                raise RuntimeError("HttpRangeSource is closed")
            if self._executor is None:
                self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=target_workers)
                self._executor_workers = target_workers
            elif target_workers > self._executor_workers and self._executor_in_use == 0:
                retired = self._executor
                self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=target_workers)
                self._executor_workers = target_workers
            self._executor_in_use += 1
            executor = self._executor
        if retired is not None:
            retired.shutdown(wait=True)
        return executor

    def _release_executor(self) -> None:
        with self._executor_lock:
            self._executor_in_use = max(0, self._executor_in_use - 1)

    def _resolve_effective_chunk_bytes_cached(
        self,
        max_chunk_bytes: int,
    ) -> tuple[int, _PlannerBudgetKey]:
        chunk_b = max(1, int(max_chunk_bytes))
        budget_key = _current_budget_cache_key()
        if budget_key[0] is None:
            return chunk_b, budget_key
        cache_key = (budget_key, chunk_b)
        with self._state_lock:
            cached = self._chunk_bytes_cache.get(cache_key)
        if cached is not None:
            return cached, budget_key
        resolved = _resolve_effective_chunk_bytes(chunk_b)
        with self._state_lock:
            if len(self._chunk_bytes_cache) >= _MAX_PLANNER_CACHE_ENTRIES:
                self._chunk_bytes_cache.clear()
            self._chunk_bytes_cache[cache_key] = resolved
        return resolved, budget_key

    def _resolve_cached_window(
        self,
        budget_key: _PlannerBudgetKey,
        eff_conc: int,
        eff_chunk_bytes: int,
        *,
        message_count: int,
        compressed_bytes_per_message: int,
    ) -> int:
        chunk_bucket = _next_pow2(eff_chunk_bytes)
        cache_key = (budget_key, eff_conc, chunk_bucket)
        with self._state_lock:
            cached = self._window_cache.get(cache_key)
        if cached is not None:
            return cached
        resolved = _resolve_remote_window(
            eff_conc,
            chunk_bucket,
            message_count=message_count,
            compressed_bytes_per_message=compressed_bytes_per_message,
        )
        with self._state_lock:
            if len(self._window_cache) >= _MAX_PLANNER_CACHE_ENTRIES:
                self._window_cache.clear()
            self._window_cache[cache_key] = resolved
        return resolved

    def total_len(self) -> int | None:
        with self._state_lock:
            cached = self._total_len
        if cached is not None:
            return cached
        for method, rng in (("HEAD", None), ("GET", (0, 0))):
            try:
                body, status, hdrs = self._client.fetch_with_meta(
                    self.url,
                    rng,
                    method=method,
                    max_retries=self._max_retries,
                    retry_backoff=self._retry_backoff,
                )
                tot = _extract_total_bytes_from_headers(status, hdrs, None if method == "HEAD" else len(body))
                if tot is not None:
                    with self._state_lock:
                        self._total_len = tot
                    return tot
            except Exception:
                continue
        return None

    def read_range(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise ValueError(f"offset ({offset}) and length ({length}) must be non-negative")
        if length == 0:
            return b""
        end_incl = offset + length - 1
        body, status, hdrs = self._client.fetch_with_meta(
            self.url,
            (offset, end_incl),
            max_retries=self._max_retries,
            retry_backoff=self._retry_backoff,
        )
        tot = _extract_total_bytes_from_headers(status, hdrs, len(body))
        if tot is not None:
            with self._state_lock:
                self._total_len = tot
        return body

    def read_ranges(
        self,
        ranges: Sequence[tuple[int, int]],
        *,
        max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
        max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
        max_concurrency: int | None = None,
    ) -> list[bytes]:
        eff_conc = (
            self._max_concurrency
            if max_concurrency is None
            else _resolve_sync_max_concurrency(max_concurrency, has_custom_fetcher=False)
        )
        with self._executor_lock:
            if self._closed:
                raise RuntimeError("HttpRangeSource is closed")
        if not ranges:
            return []
        results = [b""] * len(ranges)
        non_empty = _validate_byte_ranges(ranges)
        if not non_empty:
            return results
        if len(non_empty) == 1:
            idx, off, ln = non_empty[0]
            buf = self.read_range(off, ln)
            if len(buf) < ln:
                raise OSError(
                    f"short HTTP Range response for bytes={off}-{off + ln - 1}: expected {ln}, got {len(buf)}"
                )
            results[idx] = buf[:ln]
            return results
        eff_chunk_bytes, active_budget_key = self._resolve_effective_chunk_bytes_cached(max_chunk_bytes)
        coalesced = coalesce_ranges(non_empty, max_gap_bytes=max_gap_bytes, max_chunk_bytes=eff_chunk_bytes)
        if eff_conc <= 1 or len(coalesced) <= 1:
            buffers = _fetch_coalesced_sync(
                coalesced,
                lambda rng: self.read_range(rng[0], rng[1] - rng[0] + 1),
                1,
            )
        else:
            avg_range_bytes = sum(ln for _, _, ln in non_empty) // max(1, len(non_empty))
            window = self._resolve_cached_window(
                active_budget_key,
                eff_conc,
                eff_chunk_bytes,
                message_count=len(non_empty),
                compressed_bytes_per_message=avg_range_bytes,
            )
            if window > 1:
                executor = self._acquire_executor(max(self._max_concurrency, window))
                try:
                    buffers = _fetch_coalesced_sync(
                        coalesced,
                        lambda rng: self.read_range(rng[0], rng[1] - rng[0] + 1),
                        window,
                        executor=executor,
                    )
                finally:
                    self._release_executor()
            else:
                buffers = _fetch_coalesced_sync(
                    coalesced,
                    lambda rng: self.read_range(rng[0], rng[1] - rng[0] + 1),
                    1,
                )
        extracted = _extract_coalesced_items(coalesced, buffers)
        for idx, _, _ in non_empty:
            results[idx] = extracted[idx]
        return results

    def __call__(
        self,
        url: str,
        byte_range: tuple[int, int] | None = None,
        *,
        timeout: float | None = None,
    ) -> bytes:
        target = resolve_remote_url(url)
        body, status, hdrs = self._client.fetch_with_meta(
            target,
            byte_range,
            max_retries=self._max_retries,
            retry_backoff=self._retry_backoff,
            timeout=timeout,
        )
        if target == self.url:
            tot = _extract_total_bytes_from_headers(status, hdrs, len(body))
            if tot is not None:
                with self._state_lock:
                    self._total_len = tot
        return body

    def close(self) -> None:
        with self._executor_lock:
            self._closed = True
            executor = self._executor
            self._executor = None
            self._executor_workers = 0
        if executor is not None:
            executor.shutdown(wait=True)
        self._client.close()

    def __enter__(self) -> HttpRangeSource:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class ObstoreRangeSource:
    """Duck-typed ``ByteRangeSource`` adapter for ``obstore`` object-store clients (zero hard dep)."""

    def __init__(
        self,
        store: Any,
        path: str,
        *,
        total_length: int | None = None,
    ) -> None:
        self.store = store
        self.path = path
        self._total_len: int | None = total_length
        self._range_mode: str | None = None
        self._ranges_mode: str | None = None

    def _detect_range_mode(self, fn: Any) -> str:
        if self._range_mode is not None:
            return self._range_mode
        try:
            params = inspect.signature(fn).parameters
            if "end" in params:
                self._range_mode = "end"
            elif "length" in params:
                self._range_mode = "length"
            else:
                self._range_mode = "end"
        except (ValueError, TypeError):
            self._range_mode = "end"
        return self._range_mode

    def _detect_ranges_mode(self, fn: Any) -> str:
        if self._ranges_mode is not None:
            return self._ranges_mode
        try:
            params = inspect.signature(fn).parameters
            if "ends" in params:
                self._ranges_mode = "ends"
            elif "lengths" in params:
                self._ranges_mode = "lengths"
            else:
                self._ranges_mode = "ends"
        except (ValueError, TypeError):
            self._ranges_mode = "ends"
        return self._ranges_mode

    def total_len(self) -> int | None:
        if self._total_len is not None:
            return self._total_len
        head_fn = getattr(self.store, "head", None)
        if callable(head_fn):
            meta = head_fn(self.path)
            size = meta.get("size") if isinstance(meta, Mapping) else getattr(meta, "size", None)
            if size is not None:
                self._total_len = int(size)
                return self._total_len
        return None

    def read_range(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise ValueError(f"offset ({offset}) and length ({length}) must be non-negative")
        if length == 0:
            return b""
        get_range_fn = getattr(self.store, "get_range", None)
        if callable(get_range_fn):
            mode = self._detect_range_mode(get_range_fn)
            if mode == "length":
                res = get_range_fn(self.path, start=offset, length=length)
            else:
                res = get_range_fn(self.path, start=offset, end=offset + length)
            return bytes(res)
        get_fn = getattr(self.store, "get", None)
        if callable(get_fn):
            res = get_fn(self.path, options={"range": (offset, offset + length)})
            raw = res.bytes() if callable(getattr(res, "bytes", None)) else res
            return bytes(raw)
        raise TypeError("obstore store object must implement get_range() or get()")

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        if not ranges:
            return []
        results = [b""] * len(ranges)
        non_empty = _validate_byte_ranges(ranges)
        if not non_empty:
            return results
        get_ranges_fn = getattr(self.store, "get_ranges", None)
        if callable(get_ranges_fn):
            starts = [o for _, o, _ in non_empty]
            mode = self._detect_ranges_mode(get_ranges_fn)
            if mode == "lengths":
                lengths = [n for _, _, n in non_empty]
                res = get_ranges_fn(self.path, starts=starts, lengths=lengths)
            else:
                ends = [o + n for _, o, n in non_empty]
                res = get_ranges_fn(self.path, starts=starts, ends=ends)
            for (idx, _, _), chunk in zip(non_empty, res):
                results[idx] = bytes(chunk)
            return results
        for idx, o, n in non_empty:
            results[idx] = self.read_range(o, n)
        return results

    def __call__(
        self,
        url: str,
        byte_range: tuple[int, int] | None = None,
        *,
        timeout: float | None = None,
    ) -> bytes:
        _ = (url, timeout)
        if byte_range is not None:
            start, end_incl = byte_range
            return self.read_range(start, end_incl - start + 1)
        get_fn = getattr(self.store, "get", None)
        if callable(get_fn):
            res = get_fn(self.path)
            raw = res.bytes() if callable(getattr(res, "bytes", None)) else res
            return bytes(raw)
        tot = self.total_len()
        if tot is None:
            raise RuntimeError("cannot read full object from obstore source without get() or total_len()")
        return self.read_range(0, tot)


class FsspecRangeSource:
    """Duck-typed ``ByteRangeSource`` adapter for ``fsspec`` filesystems or seekable binary files."""

    def __init__(
        self,
        fs_or_file: Any,
        path: str | None = None,
        *,
        total_length: int | None = None,
        owns_target: bool = False,
    ) -> None:
        self._target = fs_or_file
        self.path = path
        self._total_len: int | None = total_length
        self._owns_target = bool(owns_target)
        self._closed = False
        self._lock = threading.Lock()
        self._is_file_like = callable(getattr(fs_or_file, "seek", None)) and callable(
            getattr(fs_or_file, "read", None)
        )
        if not self._is_file_like and path is None:
            raise ValueError("path is required when wrapping an fsspec filesystem object")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_target:
            close_fn = getattr(self._target, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> FsspecRangeSource:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def total_len(self) -> int | None:
        if self._total_len is not None:
            return self._total_len
        if self._is_file_like:
            size_attr = getattr(self._target, "size", None)
            if isinstance(size_attr, int):
                self._total_len = size_attr
                return self._total_len
            with self._lock:
                cur = self._target.tell()
                self._target.seek(0, os.SEEK_END)
                end_pos = int(self._target.tell())
                self._target.seek(cur, os.SEEK_SET)
            self._total_len = end_pos
            return self._total_len

        assert self.path is not None
        size_fn = getattr(self._target, "size", None)
        if callable(size_fn):
            val = size_fn(self.path)
            if val is not None:
                self._total_len = int(val)
                return self._total_len
        info_fn = getattr(self._target, "info", None)
        if callable(info_fn):
            meta = info_fn(self.path)
            if isinstance(meta, Mapping) and meta.get("size") is not None:
                self._total_len = int(meta["size"])
                return self._total_len
        return None

    def read_range(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise ValueError(f"offset ({offset}) and length ({length}) must be non-negative")
        if length == 0:
            return b""
        if self._is_file_like:
            with self._lock:
                self._target.seek(offset, os.SEEK_SET)
                data = self._target.read(length)
            return bytes(data)

        assert self.path is not None
        cat_file_fn = getattr(self._target, "cat_file", None)
        if callable(cat_file_fn):
            return bytes(cat_file_fn(self.path, start=offset, end=offset + length))
        open_fn = getattr(self._target, "open", None)
        if callable(open_fn):
            with open_fn(self.path, "rb") as fh:
                fh.seek(offset, os.SEEK_SET)
                return bytes(fh.read(length))
        raise TypeError("fsspec object must provide cat_file(), open(), or seek()/read()")

    def read_ranges(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        if not ranges:
            return []
        results = [b""] * len(ranges)
        non_empty = _validate_byte_ranges(ranges)
        if not non_empty:
            return results
        if not self._is_file_like and self.path is not None:
            cat_ranges_fn = getattr(self._target, "cat_ranges", None)
            if callable(cat_ranges_fn):
                paths = [self.path] * len(non_empty)
                starts = [o for _, o, _ in non_empty]
                ends = [o + n for _, o, n in non_empty]
                res = cat_ranges_fn(paths, starts, ends)
                chunks = res.values() if isinstance(res, Mapping) else res
                for (idx, _, _), chunk in zip(non_empty, chunks):
                    results[idx] = bytes(chunk)
                return results
        for idx, o, n in non_empty:
            results[idx] = self.read_range(o, n)
        return results

    def __call__(
        self,
        url: str,
        byte_range: tuple[int, int] | None = None,
        *,
        timeout: float | None = None,
    ) -> bytes:
        _ = (url, timeout)
        if byte_range is not None:
            start, end_incl = byte_range
            return self.read_range(start, end_incl - start + 1)
        if not self._is_file_like and self.path is not None:
            cat_file_fn = getattr(self._target, "cat_file", None)
            if callable(cat_file_fn):
                return bytes(cat_file_fn(self.path))
        tot = self.total_len()
        if tot is None:
            raise RuntimeError("cannot determine full object length from fsspec source")
        return self.read_range(0, tot)


@contextlib.contextmanager
def _open_zip_range_source(
    source_or_url: str | ByteRangeSource,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    max_retries: int,
    retry_backoff: float,
    aws_sigv4: bool | Mapping[str, Any] | None,
    header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None,
    total_length: int | None,
) -> Iterator[tuple[ByteRangeSource, str, int]]:
    should_close = isinstance(source_or_url, str)
    if isinstance(source_or_url, str):
        src: ByteRangeSource = HttpRangeSource(
            source_or_url,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            aws_sigv4=aws_sigv4,
            header_provider=header_provider,
            total_length=total_length,
        )
        label = source_or_url
    else:
        src = source_or_url
        label = str(
            getattr(source_or_url, "url", None) or getattr(source_or_url, "path", None) or "<remote.zip>"
        )
    try:
        tot = total_length if total_length is not None else src.total_len()
        if tot is None:
            raise ValueError(f"cannot determine total byte length for remote ZIP {label!r}")
        yield src, label, int(tot)
    finally:
        if should_close and isinstance(src, HttpRangeSource):
            src.close()


def probe_remote_zip(
    source_or_url: str | ByteRangeSource,
    *,
    max_members: int = _DEFAULT_ZIP_MAX_MEMBERS,
    max_cd_bytes: int = _DEFAULT_ZIP_MAX_CD_BYTES,
    initial_tail_bytes: int = _DEFAULT_ZIP_INITIAL_TAIL_BYTES,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    aws_sigv4: bool | Mapping[str, Any] | None = None,
    header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
    total_length: int | None = None,
) -> list[dict[str, Any]]:
    """Probe the Central Directory of a remote ``.zip`` archive via Range requests without downloading payloads."""
    with _open_zip_range_source(
        source_or_url,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        allow_env_proxy=allow_env_proxy,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        aws_sigv4=aws_sigv4,
        header_provider=header_provider,
        total_length=total_length,
    ) as (src, label, tot):
        return _gribx_rs.probe_zip_entries_from_source(
            tot,
            src.read_range,
            label=label,
            max_members=max_members,
            max_cd_bytes=max_cd_bytes,
            initial_tail_bytes=initial_tail_bytes,
        )


def _lookup_zip_entry(
    src: ByteRangeSource,
    tot: int,
    entry: Mapping[str, Any] | str,
    label: str,
) -> Mapping[str, Any]:
    if isinstance(entry, Mapping):
        return entry
    entries = _gribx_rs.probe_zip_entries_from_source(int(tot), src.read_range, label=label)
    for item in entries:
        if item.get("name") == entry:
            return item
    raise KeyError(f"ZIP entry {entry!r} not found in {label!r}")


def resolve_remote_zip_entry_offset(
    source_or_url: str | ByteRangeSource,
    entry: Mapping[str, Any] | str,
    *,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    aws_sigv4: bool | Mapping[str, Any] | None = None,
    header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
    total_length: int | None = None,
) -> int:
    """Resolve the exact payload byte offset of one entry inside a remote ``.zip`` archive."""
    with _open_zip_range_source(
        source_or_url,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        allow_env_proxy=allow_env_proxy,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        aws_sigv4=aws_sigv4,
        header_provider=header_provider,
        total_length=total_length,
    ) as (src, label, tot):
        resolved = _lookup_zip_entry(src, tot, entry, label)
        return int(_gribx_rs.resolve_zip_entry_offset_from_source(tot, src.read_range, resolved, label=label))


def read_remote_zip_entry(
    source_or_url: str | ByteRangeSource,
    entry: Mapping[str, Any] | str,
    *,
    max_bytes: int | None = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
    max_retries: int = _DEFAULT_MAX_RETRIES,
    retry_backoff: float = _DEFAULT_RETRY_BACKOFF,
    aws_sigv4: bool | Mapping[str, Any] | None = None,
    header_provider: Callable[[str, str, dict[str, str]], Mapping[str, str]] | None = None,
    total_length: int | None = None,
) -> bytes:
    """Read (and decompress/CRC32-verify) one entry from a remote ``.zip`` without fetching other members."""
    with _open_zip_range_source(
        source_or_url,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        allow_env_proxy=allow_env_proxy,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
        aws_sigv4=aws_sigv4,
        header_provider=header_provider,
        total_length=total_length,
    ) as (src, label, tot):
        resolved = _lookup_zip_entry(src, tot, entry, label)
        return bytes(
            _gribx_rs.read_zip_entry_from_source(
                tot, src.read_range, resolved, label=label, max_bytes=max_bytes
            )
        )


_DEFAULT_LAZY_HEADER_PROBE_BYTES = 512
_MAX_HEADER_PROBE_BYTES = 16 * 1024 * 1024
_SIDECAR_FILTER_KEYS = frozenset(
    {
        "shortName",
        "short_name",
        "param",
        "paramId",
        "param_id",
        "typeOfLevel",
        "type_of_level",
        "levtype",
        "level",
        "levelist",
        "dataDate",
        "date",
        "dataTime",
        "time",
        "step",
        "endStep",
        "stepRange",
        "number",
    }
)
_WGRIB2_AMBIGUOUS_FILTER_KEYS = frozenset(
    {
        "shortName",
        "short_name",
        "param",
        "paramId",
        "param_id",
        "typeOfLevel",
        "type_of_level",
        "levtype",
    }
)


def _import_fsspec_for_url(url: str) -> Any:
    try:
        import fsspec
    except ImportError as exc:
        raise ImportError(
            f"Opening remote URL {url!r} requires 'fsspec' (and the matching protocol "
            "filesystem package such as 's3fs', 'gcsfs', or 'adlfs'). "
            "Install it with: pip install fsspec"
        ) from exc
    return fsspec


def _open_range_source(
    source: Any,
    *,
    storage_options: Mapping[str, Any] | None = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    allow_env_proxy: bool = False,
) -> tuple[ByteRangeSource, bool, str | None, Any, str | None]:
    """Open a ``ByteRangeSource`` from a URL, seekable stream, ``OpenFile``, or existing range source.

    Returns ``(range_source, owns_source, url_str, fsspec_fs, fsspec_path)``.
    """
    from . import hypercube

    opts = dict(storage_options) if storage_options else {}
    if hypercube.is_remote_url(source):
        url = str(source)
        if hypercube.is_http_url(url) and not opts:
            http_src = HttpRangeSource(
                url,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                allow_env_proxy=allow_env_proxy,
            )
            return http_src, True, url, None, None
        fsspec = _import_fsspec_for_url(url)
        core_mod = getattr(fsspec, "core", None)
        url_to_fs = getattr(core_mod, "url_to_fs", None)
        if callable(url_to_fs):
            fs, fs_path = url_to_fs(url, **opts)
            return FsspecRangeSource(fs, fs_path, owns_target=True), True, url, fs, fs_path
        opened = fsspec.open(url, "rb", **opts)
        open_fn = getattr(opened, "open", None)
        if callable(open_fn) and not callable(getattr(opened, "read", None)):
            fh = open_fn()
        else:
            fh = opened
        return (
            FsspecRangeSource(fh, owns_target=True),
            True,
            url,
            getattr(fh, "fs", None),
            getattr(fh, "path", None),
        )

    if hypercube.is_byte_range_source(source):
        url_attr = getattr(source, "url", None)
        return source, False, (url_attr if isinstance(url_attr, str) else None), None, None

    if hypercube.is_fsspec_open_file(source):
        fs = getattr(source, "fs", None)
        fs_path = getattr(source, "path", None)
        return FsspecRangeSource(fs, fs_path, owns_target=False), False, None, fs, fs_path

    if hypercube.is_seekable_stream(source):
        fs = getattr(source, "fs", None)
        fs_path = getattr(source, "path", None)
        return FsspecRangeSource(source, owns_target=False), False, None, fs, fs_path

    raise TypeError(f"unsupported remote GRIB source type: {type(source).__name__}")


def _fetch_sidecar_text_from_source(
    target: str,
    *,
    range_source: ByteRangeSource,
    fsspec_fs: Any,
    storage_options: Mapping[str, Any] | None,
) -> str:
    from . import hypercube

    if hypercube.is_remote_url(target) and hypercube.is_http_url(target) and not storage_options:
        if isinstance(range_source, HttpRangeSource):
            return range_source(target, None).decode("utf-8")
        with HttpRangeSource(target) as tmp_http:
            return tmp_http(target, None).decode("utf-8")

    if fsspec_fs is not None:
        cat_file = getattr(fsspec_fs, "cat_file", None)
        if callable(cat_file):
            return bytes(cat_file(target)).decode("utf-8")
        open_fn = getattr(fsspec_fs, "open", None)
        if callable(open_fn):
            with open_fn(target, "rb") as fh:
                return bytes(fh.read()).decode("utf-8")

    if hypercube.is_remote_url(target):
        fsspec = _import_fsspec_for_url(target)
        opts = dict(storage_options) if storage_options else {}
        with fsspec.open(target, "rb", **opts) as fh:
            return bytes(fh.read()).decode("utf-8")

    raise FileNotFoundError(f"cannot fetch sidecar index {target!r}")


def _candidate_fsspec_sidecar_paths(fs_path: str) -> list[str]:
    lower = fs_path.lower()
    for ext in _GRIB_SUFFIXES:
        if lower.endswith(ext):
            stem = fs_path[: -len(ext)]
            return [f"{fs_path}.index", f"{stem}.index", f"{fs_path}.idx", f"{stem}.idx"]
    return [f"{fs_path}.index", f"{fs_path}.idx"]


def _is_missing_sidecar_error(exc: Exception) -> bool:
    return isinstance(exc, (FileNotFoundError, KeyError, PermissionError)) or _is_missing_index_error(exc)


def _inspect_header_prefix_full(
    hdr: bytes,
    offset: int,
    *,
    sub_index: int = 0,
    prefer_local: bool = False,
    defs_list: list[str] | None = None,
    fetch_extra: Callable[[int, int], bytes] | None = None,
    total_file_bytes: int | None = None,
    max_probe_bytes: int = _MAX_HEADER_PROBE_BYTES,
) -> tuple[dict[str, Any], bytes]:
    probe_cap = max(64, int(max_probe_bytes))
    for step_i in range(4):
        needed = _gribx_rs.probe_prefix_needed_bytes(hdr, sub_index=sub_index)
        if needed is not None and int(needed) > len(hdr) and fetch_extra is not None:
            needed_int = int(needed)
            if needed_int > probe_cap:
                raise ValueError(
                    f"GRIB header probe at offset {offset} requires {needed_int} bytes, "
                    f"exceeding max_probe_bytes={probe_cap}"
                )
            extra_len = needed_int - len(hdr)
            if total_file_bytes is not None:
                extra_len = min(extra_len, max(0, total_file_bytes - (offset + len(hdr))))
            if extra_len > 0:
                hdr = hdr + fetch_extra(offset + len(hdr), extra_len)
        try:
            info = _gribx_rs.inspect_grib_prefix(
                hdr,
                prefer_local=prefer_local,
                definitions_path=defs_list,
                include_coords=False,
                sub_index=sub_index,
            )
            return info, hdr
        except ValueError:
            if fetch_extra is None or step_i == 3:
                raise
            next_needed = _gribx_rs.probe_prefix_needed_bytes(hdr, sub_index=sub_index)
            if next_needed is not None and int(next_needed) > len(hdr):
                grow_target = int(next_needed)
                if grow_target > probe_cap:
                    raise ValueError(
                        f"GRIB header probe at offset {offset} requires {grow_target} bytes, "
                        f"exceeding max_probe_bytes={probe_cap}"
                    )
            else:
                grow_target = max(len(hdr) * 4, 65536)
                if len(hdr) >= 16 and hdr[:4] == b"GRIB" and hdr[7] == 2:
                    raw_total = int.from_bytes(hdr[8:16], "big")
                    if raw_total <= 0:
                        raise ValueError(f"invalid GRIB2 message length {raw_total} at offset {offset}")
                    grow_target = min(grow_target, raw_total)
                grow_target = min(grow_target, probe_cap)
            extra_len = grow_target - len(hdr)
            if total_file_bytes is not None:
                extra_len = min(extra_len, max(0, total_file_bytes - (offset + len(hdr))))
            if extra_len <= 0:
                raise
            hdr = hdr + fetch_extra(offset + len(hdr), extra_len)
    raise RuntimeError("unreachable")


def _validated_msg_len(info: Mapping[str, Any], offset: int) -> int:
    msg_len = int(info["msg_len"])
    if msg_len <= 0:
        raise ValueError(f"invalid GRIB message length {msg_len} at offset {offset}")
    return msg_len


def _meta_matches_filter_keys(meta: Mapping[str, Any], filter_by_keys: Mapping[str, Any]) -> bool:
    from .hypercube import _compile_filter_matcher, _matches_meta_filter_key

    for key, raw_target in filter_by_keys.items():
        key_str = str(key)
        matcher = _compile_filter_matcher(key_str, raw_target)
        if not _matches_meta_filter_key(meta, key_str, matcher):
            return False
    return True


def _copy_grid_spec(spec: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, val in spec.items():
        if isinstance(val, dict):
            copied[key] = dict(val)
        elif isinstance(val, list):
            copied[key] = list(val)
        elif hasattr(val, "copy") and callable(val.copy):
            copied[key] = val.copy()
        else:
            copied[key] = val
    return copied


class RemoteGribIndex:
    """Lazy byte-range-backed duck-typed ``GribIndex`` for remote URLs and seekable streams."""

    def __init__(
        self,
        source: ByteRangeSource,
        entries: Sequence[tuple[int, int, int]],
        metas: list[dict[str, Any]] | None,
        *,
        grid_prefixes: dict[str, tuple[bytes, int]] | None = None,
        msg_prefixes: Mapping[int, bytes] | None = None,
        max_prefix_cache_entries: int = _DEFAULT_REMOTE_PREFIX_CACHE_MAX_ENTRIES,
        max_prefix_cache_bytes: int = _DEFAULT_REMOTE_PREFIX_CACHE_MAX_BYTES,
        owns_source: bool = False,
        url: str | None = None,
        storage_options: Mapping[str, Any] | None = None,
        prefer_local: bool = False,
        definitions_path: Sequence[str] | None = None,
        max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
        max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    ) -> None:
        self._source: ByteRangeSource | None = source
        self._owns_source = bool(owns_source)
        self._entries: tuple[tuple[int, int, int], ...] = tuple(
            (int(off), int(ln), int(sub)) for off, ln, sub in entries
        )
        self._metas: list[dict[str, Any]] | None = metas
        self._grid_prefixes: dict[str, tuple[bytes, int]] = dict(grid_prefixes or {})
        self._grid_coords_cache: dict[str, dict[str, Any]] = {}
        self._grid_spec_cache: dict[tuple[str, bool], dict[str, Any]] = {}
        self._msg_grid_keys: dict[int, str] = {}
        self._cache_lock = threading.Lock()
        self._max_prefix_cache_entries = max(0, int(max_prefix_cache_entries))
        self._max_prefix_cache_bytes = max(0, int(max_prefix_cache_bytes))
        self._msg_prefixes: OrderedDict[int, bytes] = OrderedDict()
        self._msg_prefixes_bytes: int = 0
        if msg_prefixes:
            for msg_idx, pref in msg_prefixes.items():
                self._put_msg_prefix(int(msg_idx), bytes(pref))
        self._url = url
        self._storage_options = dict(storage_options) if storage_options else None
        self._prefer_local = bool(prefer_local)
        self._defs_list = defs_list_or_none(definitions_path)
        self._max_gap_bytes = int(max_gap_bytes)
        self._max_chunk_bytes = int(max_chunk_bytes)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def source_spec(self) -> tuple[Any, ...]:
        if self._url is not None:
            return (
                "remote",
                self._url,
                self._storage_options,
                self._entries,
                self._prefer_local,
                tuple(self._defs_list or ()),
                self._max_gap_bytes,
                self._max_chunk_bytes,
            )
        return (
            "memory",
            False,
            self._prefer_local,
            tuple(self._defs_list or ()),
            True,
        )

    def _require_source(self) -> ByteRangeSource:
        if self._source is None:
            raise ValueError("I/O operation on closed RemoteGribIndex")
        return self._source

    def metadata(self) -> list[dict[str, Any]]:
        if self._metas is None:
            raise RuntimeError("RemoteGribIndex metadata is unavailable after worker reopen")
        return self._metas

    def meta_one(self, idx: int) -> dict[str, Any]:
        if self._metas is not None:
            return self._metas[idx]
        off, ln, sub = self._entries[idx]
        src = self._require_source()
        hdr = src.read_range(off, min(ln, _DEFAULT_LAZY_HEADER_PROBE_BYTES))
        info, _ = _inspect_header_prefix_full(
            hdr,
            off,
            sub_index=sub,
            prefer_local=self._prefer_local,
            defs_list=self._defs_list,
            fetch_extra=src.read_range,
        )
        return dict(info["meta"])

    def sub_index(self, idx: int) -> int:
        return self._entries[idx][2]

    def grid_coordinates(self, idx: int) -> dict[str, Any]:
        meta = self.meta_one(idx)
        grid_key = normalize_usable_grid_md5(meta.get("md5GridSection")) or f"msg_{idx}"
        with self._cache_lock:
            cached = self._grid_coords_cache.get(grid_key)
            if cached is not None:
                return cached
        prefix_entry = self._grid_prefixes.get(grid_key)
        if prefix_entry is not None:
            hdr, sub = prefix_entry
        else:
            off, ln, sub = self._entries[idx]
            src = self._require_source()
            hdr = src.read_range(off, min(ln, _DEFAULT_LAZY_HEADER_PROBE_BYTES))
            _, hdr = _inspect_header_prefix_full(
                hdr,
                off,
                sub_index=sub,
                prefer_local=self._prefer_local,
                defs_list=self._defs_list,
                fetch_extra=src.read_range,
            )
        info = _gribx_rs.inspect_grib_prefix(
            hdr,
            prefer_local=self._prefer_local,
            definitions_path=self._defs_list,
            include_coords=True,
            sub_index=sub,
        )
        coords = dict(info["grid_coords"])
        with self._cache_lock:
            existing = self._grid_coords_cache.get(grid_key)
            if existing is not None:
                return existing
            self._grid_coords_cache[grid_key] = coords
        return coords

    def grid_spec(self, index: int = 0, include_coords: bool = False) -> dict[str, Any]:
        idx = int(index)
        n_entries = len(self._entries)
        if idx < 0 or idx >= n_entries:
            raise IndexError(f"submessage index {idx} out of range (len={n_entries})")
        include_coords_flag = bool(include_coords)
        meta: dict[str, Any] | None = self._metas[idx] if self._metas is not None else None
        grid_key: str | None = (
            normalize_usable_grid_md5(meta.get("md5GridSection")) or f"msg_{idx}"
            if meta is not None
            else None
        )
        with self._cache_lock:
            if grid_key is None:
                grid_key = self._msg_grid_keys.get(idx)
            if grid_key is not None:
                cached = self._grid_spec_cache.get((grid_key, include_coords_flag))
                if cached is not None:
                    return _copy_grid_spec(cached)
                prefix_entry = self._grid_prefixes.get(grid_key)
            else:
                prefix_entry = None
        if prefix_entry is not None:
            hdr, sub = prefix_entry
        else:
            msg_pref = self._get_msg_prefix(idx)
            if msg_pref is not None:
                hdr = msg_pref
                sub = self._entries[idx][2]
            else:
                off, ln, sub = self._entries[idx]
                src = self._require_source()
                hdr = src.read_range(off, min(ln, _DEFAULT_LAZY_HEADER_PROBE_BYTES))
                info_hdr, hdr = _inspect_header_prefix_full(
                    hdr,
                    off,
                    sub_index=sub,
                    prefer_local=self._prefer_local,
                    defs_list=self._defs_list,
                    fetch_extra=src.read_range,
                    total_file_bytes=off + ln,
                )
                if meta is None:
                    meta = dict(info_hdr["meta"])
                    grid_key = normalize_usable_grid_md5(meta.get("md5GridSection")) or f"msg_{idx}"
        want_coords = include_coords_flag and (meta is None or meta.get("gridType") == "triangular_grid")
        info = _gribx_rs.inspect_grib_prefix(
            hdr,
            prefer_local=self._prefer_local,
            definitions_path=self._defs_list,
            include_coords=want_coords,
            sub_index=sub,
            include_grid_spec=True,
        )
        if grid_key is None:
            meta_info = info["meta"]
            grid_key = normalize_usable_grid_md5(meta_info.get("md5GridSection")) or f"msg_{idx}"
        spec = dict(info["grid_spec"])
        cache_key = (grid_key, include_coords_flag)
        with self._cache_lock:
            self._msg_grid_keys[idx] = grid_key
            self._grid_prefixes.setdefault(grid_key, (hdr, sub))
            existing = self._grid_spec_cache.get(cache_key)
            if existing is not None:
                return _copy_grid_spec(existing)
            self._grid_spec_cache[cache_key] = spec
        return _copy_grid_spec(spec)

    def raw_message_bytes(self, idx: int) -> bytes:
        off, ln, _ = self._entries[idx]
        return self._require_source().read_range(off, ln)

    def _fetch_chunks_for_indices(
        self,
        indices: Sequence[int],
    ) -> tuple[Any, list[int]]:
        src = self._require_source()
        unique_spans: dict[tuple[int, int], int] = {}
        span_list: list[tuple[int, int, int]] = []
        msg_to_span: list[tuple[int, int]] = []
        for idx in indices:
            off, ln, sub = self._entries[int(idx)]
            span_key = (off, ln)
            sid = unique_spans.get(span_key)
            if sid is None:
                sid = len(span_list)
                unique_spans[span_key] = sid
                span_list.append((sid, off, ln))
            msg_to_span.append((sid, sub))

        eff_chunk_bytes = _resolve_effective_chunk_bytes(self._max_chunk_bytes)
        coalesced = coalesce_ranges(
            span_list,
            max_gap_bytes=self._max_gap_bytes,
            max_chunk_bytes=eff_chunk_bytes,
        )
        if len(coalesced) == 1:
            cr0 = coalesced[0]
            buffers = [src.read_range(int(cr0["start"]), int(cr0["end_inclusive"]) - int(cr0["start"]) + 1)]
        else:
            req_ranges = [
                (int(cr["start"]), int(cr["end_inclusive"]) - int(cr["start"]) + 1) for cr in coalesced
            ]
            buffers = src.read_ranges(req_ranges)
        views = _extract_coalesced_views(coalesced, buffers)
        chunks = [views[sid] for sid in range(len(span_list))]
        tmp_idx = _gribx_rs.GribIndex.from_chunks(
            chunks,
            prefer_local=self._prefer_local,
            definitions_path=self._defs_list,
        )
        if len(tmp_idx) == len(chunks) and all(sub == 0 for _, sub in msg_to_span):
            local_indices = [sid for sid, _ in msg_to_span]
            return tmp_idx, local_indices

        # Multi-submessage mapping: walk tmp_idx by incrementing chunk id whenever sub_index resets to 0.
        span_sub_to_local: dict[tuple[int, int], int] = {}
        cur_span = -1
        for local_i in range(len(tmp_idx)):
            sub_i = int(tmp_idx.sub_index(local_i))
            if sub_i == 0:
                cur_span += 1
            span_sub_to_local[(cur_span, sub_i)] = local_i
        local_indices = [span_sub_to_local[(sid, sub)] for sid, sub in msg_to_span]
        return tmp_idx, local_indices

    def decode_batch(
        self,
        indices: Sequence[int],
        *,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> Any:
        import numpy as np

        if not indices:
            return np.empty((0, 0), dtype=np.dtype(dtype))
        tmp_idx, local_indices = self._fetch_chunks_for_indices(indices)
        return tmp_idx.decode_batch(
            local_indices,
            dtype=dtype,
            missing_value=missing_value,
            apply_alternative_row_scan=apply_alternative_row_scan,
        )

    def decode_one(
        self,
        idx: int,
        *,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> Any:
        tmp_idx, local_indices = self._fetch_chunks_for_indices([idx])
        return tmp_idx.decode_one(
            local_indices[0],
            dtype=dtype,
            missing_value=missing_value,
            apply_alternative_row_scan=apply_alternative_row_scan,
        )

    def _get_msg_prefix(self, idx: int) -> bytes | None:
        with self._cache_lock:
            cached = self._msg_prefixes.get(idx)
            if cached is not None:
                self._msg_prefixes.move_to_end(idx)
            return cached

    def _put_msg_prefix(self, idx: int, prefix: bytes) -> None:
        if self._max_prefix_cache_entries <= 0 or self._max_prefix_cache_bytes <= 0:
            return
        pref_len = len(prefix)
        if pref_len > self._max_prefix_cache_bytes:
            return
        with self._cache_lock:
            existing = self._msg_prefixes.pop(idx, None)
            if existing is not None:
                self._msg_prefixes_bytes -= len(existing)
            while self._msg_prefixes and (
                len(self._msg_prefixes) >= self._max_prefix_cache_entries
                or self._msg_prefixes_bytes + pref_len > self._max_prefix_cache_bytes
            ):
                _, evicted = self._msg_prefixes.popitem(last=False)
                self._msg_prefixes_bytes -= len(evicted)
            self._msg_prefixes[idx] = prefix
            self._msg_prefixes_bytes += pref_len

    def _ensure_prefixes(self, unique_indices: Sequence[int]) -> dict[int, bytes]:
        prefixes: dict[int, bytes] = {}
        missing: list[int] = []
        for idx in unique_indices:
            cached = self._get_msg_prefix(idx)
            if cached is not None:
                prefixes[idx] = cached
            else:
                missing.append(idx)
        if not missing:
            return prefixes

        src = self._require_source()
        prefix_spans = [
            (
                pos,
                self._entries[idx][0],
                min(self._entries[idx][1], _DEFAULT_LAZY_HEADER_PROBE_BYTES),
            )
            for pos, idx in enumerate(missing)
        ]
        eff_chunk_bytes = _resolve_effective_chunk_bytes(self._max_chunk_bytes)
        coalesced = coalesce_ranges(
            prefix_spans,
            max_gap_bytes=0,
            max_chunk_bytes=eff_chunk_bytes,
        )
        req_ranges = [(int(cr["start"]), int(cr["end_inclusive"]) - int(cr["start"]) + 1) for cr in coalesced]
        if isinstance(src, HttpRangeSource):
            buffers = src.read_ranges(req_ranges, max_gap_bytes=0, max_chunk_bytes=eff_chunk_bytes)
        else:
            buffers = src.read_ranges(req_ranges)
        raw_map = _extract_coalesced_items(coalesced, buffers)

        for pos, idx in enumerate(missing):
            off, ln, sub = self._entries[idx]
            _, hdr = _inspect_header_prefix_full(
                raw_map[pos],
                off,
                sub_index=sub,
                prefer_local=self._prefer_local,
                defs_list=self._defs_list,
                fetch_extra=src.read_range,
                total_file_bytes=off + ln,
            )
            prefixes[idx] = hdr
            self._put_msg_prefix(idx, hdr)
        return prefixes

    def _decode_partial_batch(
        self,
        indices: Sequence[int],
        norm_ranges: list[tuple[int, int]],
        out_cols: int,
        *,
        dtype: str,
        missing_value: float,
        apply_alternative_row_scan: bool,
        gather_inverse: Any = None,
        fallback_point_indices: Any = None,
    ) -> Any:
        import numpy as np

        np_dtype = np.dtype(dtype)
        n_entries = len(self._entries)
        idx_list: list[int] = []
        unique_indices: list[int] = []
        seen: set[int] = set()
        for raw_idx in indices:
            idx = int(raw_idx)
            if idx < 0 or idx >= n_entries:
                raise IndexError(f"submessage index {idx} out of range (len={n_entries})")
            idx_list.append(idx)
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(idx)

        if not idx_list:
            return np.empty((0, out_cols), dtype=np_dtype)
        if out_cols == 0:
            return np.empty((len(idx_list), 0), dtype=np_dtype)

        prefixes = self._ensure_prefixes(unique_indices)
        eff_chunk_bytes = _resolve_effective_chunk_bytes(self._max_chunk_bytes)

        sliced_indices: list[int] = []
        fallback_indices: list[int] = []
        per_msg_plans: dict[int, list[dict[str, Any]]] = {}
        cached_slices: dict[tuple[int, int], bytes] = {}
        all_spans: list[tuple[int, int, int]] = []
        span_id_map: list[tuple[int, int]] = []

        for idx in unique_indices:
            off, _, sub = self._entries[idx]
            pref = prefixes[idx]
            planned = _rs_plan_prefix_byte_ranges(
                pref,
                norm_ranges,
                apply_alternative_row_scan=apply_alternative_row_scan,
                max_gap_bytes=self._max_gap_bytes,
                max_chunk_bytes=eff_chunk_bytes,
                sub_index=sub,
            )
            if planned is None:
                fallback_indices.append(idx)
                continue
            sliced_indices.append(idx)
            per_msg_plans[idx] = planned
            for slice_j, br in enumerate(planned):
                rel = int(br["msg_rel_offset"])
                blen = int(br["byte_len"])
                if rel + blen <= len(pref):
                    cached_slices[(idx, slice_j)] = pref[rel : rel + blen]
                else:
                    sid = len(all_spans)
                    span_id_map.append((idx, slice_j))
                    all_spans.append((sid, off + rel, blen))

        decoded_by_idx: dict[int, Any] = {}

        if sliced_indices:
            fetched_slots: dict[int, list[tuple[dict[str, Any], bytes] | None]] = {
                idx: [None] * len(per_msg_plans[idx]) for idx in sliced_indices
            }
            for (idx, slice_j), buf in cached_slices.items():
                fetched_slots[idx][slice_j] = (per_msg_plans[idx][slice_j], buf)

            if all_spans:
                src = self._require_source()
                coalesced = coalesce_ranges(
                    all_spans,
                    max_gap_bytes=self._max_gap_bytes,
                    max_chunk_bytes=eff_chunk_bytes,
                )
                req_ranges = [
                    (int(cr["start"]), int(cr["end_inclusive"]) - int(cr["start"]) + 1) for cr in coalesced
                ]
                if isinstance(src, HttpRangeSource):
                    data_buffers = src.read_ranges(
                        req_ranges,
                        max_gap_bytes=0,
                        max_chunk_bytes=eff_chunk_bytes,
                    )
                else:
                    data_buffers = src.read_ranges(req_ranges)
                for cr, buf in zip(coalesced, data_buffers):
                    _validate_coalesced_buffer_len(cr, buf)
                    for it in cr["items"]:
                        sid = int(it["id"])
                        idx, slice_j = span_id_map[sid]
                        rel = int(it["rel_offset"])
                        ln = int(it["length"])
                        fetched_slots[idx][slice_j] = (per_msg_plans[idx][slice_j], buf[rel : rel + ln])

            for idx in sliced_indices:
                _, _, sub = self._entries[idx]
                ordered_slices = [slot for slot in fetched_slots[idx] if slot is not None]
                if len(ordered_slices) != len(per_msg_plans[idx]):
                    raise RuntimeError(f"incomplete fetched byte slices for message index {idx}")
                row = _rs_decode_sliced_payload(
                    prefixes[idx],
                    ordered_slices,
                    norm_ranges,
                    dtype=dtype,
                    missing_value=missing_value,
                    apply_alternative_row_scan=apply_alternative_row_scan,
                    sub_index=sub,
                )
                if gather_inverse is not None:
                    row = row[gather_inverse]
                decoded_by_idx[idx] = row

        if fallback_indices:
            tmp_idx, local_indices = self._fetch_chunks_for_indices(fallback_indices)
            if fallback_point_indices is not None:
                fb_arr = tmp_idx.extract_points(
                    local_indices,
                    fallback_point_indices,
                    dtype=dtype,
                    missing_value=missing_value,
                    apply_alternative_row_scan=apply_alternative_row_scan,
                )
            else:
                fb_arr = tmp_idx.decode_ranges_batch(
                    local_indices,
                    norm_ranges,
                    dtype=dtype,
                    missing_value=missing_value,
                    apply_alternative_row_scan=apply_alternative_row_scan,
                )
            for row_i, idx in enumerate(fallback_indices):
                decoded_by_idx[idx] = fb_arr[row_i]

        out = np.empty((len(idx_list), out_cols), dtype=np_dtype)
        for out_i, idx in enumerate(idx_list):
            out[out_i] = decoded_by_idx[idx]
        return out

    def decode_ranges_batch(
        self,
        indices: Sequence[int],
        ranges: Sequence[tuple[int, int]],
        *,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> Any:
        norm_ranges: list[tuple[int, int]] = []
        total_pts = 0
        for item in ranges:
            start = int(item[0])
            ln = int(item[1])
            if start < 0 or ln < 0:
                raise ValueError(f"range ({start}, {ln}) must have non-negative start and length")
            norm_ranges.append((start, ln))
            total_pts += ln
        return self._decode_partial_batch(
            indices,
            norm_ranges,
            total_pts,
            dtype=dtype,
            missing_value=missing_value,
            apply_alternative_row_scan=apply_alternative_row_scan,
        )

    def extract_points(
        self,
        indices: Sequence[int],
        point_indices: Any,
        *,
        dtype: str = "float32",
        missing_value: float = float("nan"),
        apply_alternative_row_scan: bool = False,
    ) -> Any:
        import numpy as np

        raw_pts = np.asarray(point_indices)
        if raw_pts.ndim != 1:
            raise ValueError(f"point_indices must be 1-D, got shape {raw_pts.shape}")
        if raw_pts.dtype == np.dtype(bool) or (
            raw_pts.size > 0 and not np.issubdtype(raw_pts.dtype, np.integer)
        ):
            raise TypeError("point_indices entries must be integers")
        pts_arr = raw_pts.astype(np.int64, copy=False)
        if pts_arr.size > 0 and int(np.min(pts_arr)) < 0:
            bad = int(pts_arr[pts_arr < 0][0])
            raise ValueError(f"point_indices entries must be non-negative, got {bad}")

        n_out = int(pts_arr.size)
        if n_out == 0:
            return self._decode_partial_batch(
                indices,
                [],
                0,
                dtype=dtype,
                missing_value=missing_value,
                apply_alternative_row_scan=apply_alternative_row_scan,
            )

        unique_pts, inverse = np.unique(pts_arr, return_inverse=True)
        diffs = np.diff(unique_pts)
        breaks = np.flatnonzero(diffs != 1) + 1
        starts = np.concatenate(([0], breaks))
        ends = np.concatenate((breaks, [unique_pts.size]))
        norm_ranges = [(int(unique_pts[s]), int(e - s)) for s, e in zip(starts, ends)]
        is_identity = unique_pts.size == n_out and bool(np.array_equal(unique_pts, pts_arr))
        return self._decode_partial_batch(
            indices,
            norm_ranges,
            n_out,
            dtype=dtype,
            missing_value=missing_value,
            apply_alternative_row_scan=apply_alternative_row_scan,
            gather_inverse=None if is_identity else inverse,
            fallback_point_indices=pts_arr,
        )

    def close(self) -> None:
        src = self._source
        self._source = None
        if src is not None and self._owns_source:
            close_fn = getattr(src, "close", None)
            if callable(close_fn):
                close_fn()

    def __enter__(self) -> RemoteGribIndex:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _repr_summary(
        self,
    ) -> tuple[
        str | None,
        list[tuple[str, bool]],
        list[tuple[str, str]],
        tuple[str, Sequence[str], list[tuple[str, str, str, str, str, str]], int] | None,
        str | None,
    ]:
        from ._repr import (
            MAX_PREVIEW_ROWS,
            display_path,
            format_range_or_list,
            format_value_list,
            sanitize_display_url,
        )

        if self._url:
            clean_url = sanitize_display_url(self._url)
            subtitle = display_path(clean_url) or clean_url
            source_label = clean_url
        elif self._source is not None:
            source_label = type(self._source).__name__
            subtitle = source_label
        else:
            source_label = "<stream>"
            subtitle = None

        if self._source is None:
            return subtitle, [("CLOSED", True)], [], None, "Remote index is closed."

        n_msgs = len(self._entries)
        badges: list[tuple[str, bool]] = [(f"{n_msgs} messages", False)]
        fields: list[tuple[str, str]] = [
            ("source", source_label),
            ("messages", str(n_msgs)),
        ]

        if n_msgs == 0:
            return subtitle, badges, fields, None, "(empty RemoteGribIndex)"

        if self._metas is None:
            badges.append(("lazy metadata", False))
            fields.append(("metadata", "lazy (not cached)"))
            return subtitle, badges, fields, None, None

        editions = sorted({f"GRIB{m['edition']}" for m in self._metas if m.get("edition") is not None})
        for ed in editions:
            badges.append((ed, False))

        short_names = sorted({str(m["shortName"]) for m in self._metas if m.get("shortName") is not None})
        if short_names:
            fields.append(("shortNames", format_value_list(short_names)))
        dates = sorted({str(m["dataDate"]) for m in self._metas if m.get("dataDate") is not None})
        if dates:
            fields.append(("dates", format_range_or_list(dates)))

        preview_rows: list[tuple[str, str, str, str, str, str]] = []
        for idx, meta in enumerate(self._metas[:MAX_PREVIEW_ROWS]):
            preview_rows.append(
                (
                    str(idx),
                    str(meta.get("shortName", "?")),
                    str(meta.get("typeOfLevel", "?")),
                    str(meta.get("level", "?")),
                    str(meta.get("dataDate", "?")),
                    str(meta.get("endStep", meta.get("step", "?"))),
                )
            )
        heading = (
            f"Messages (showing {len(preview_rows)} of {n_msgs})"
            if n_msgs > len(preview_rows)
            else f"Messages ({n_msgs})"
        )
        table = (
            heading,
            ("#", "shortName", "typeOfLevel", "level", "dataDate", "endStep"),
            preview_rows,
            n_msgs,
        )
        return subtitle, badges, fields, table, None

    def __repr__(self) -> str:
        from ._repr import render_text_card

        subtitle, badges, fields, table, empty_note = self._repr_summary()
        return render_text_card(
            "gribx.RemoteGribIndex",
            subtitle=subtitle,
            badges=[b for b, _ in badges],
            fields=fields,
            table=table,
            empty_note=empty_note,
        )

    def _repr_html_(self) -> str:
        from ._repr import render_html_card

        subtitle, badges, fields, table, empty_note = self._repr_summary()
        return render_html_card(
            "gribx.RemoteGribIndex",
            subtitle=subtitle,
            badges=badges,
            fields=fields,
            table=table,
            empty_note=empty_note,
        )


def open_remote_grib_index(
    source: Any,
    *,
    storage_options: Mapping[str, Any] | None = None,
    index_url: str | None = None,
    header_probe: bool | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    probe_bytes: int = _DEFAULT_LAZY_HEADER_PROBE_BYTES,
    max_probe_messages: int = _DEFAULT_MAX_PROBE_MESSAGES,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
) -> RemoteGribIndex:
    """Discover remote GRIB message offsets via sidecar or header probing without downloading payloads."""
    range_source, owns_source, url_str, fsspec_fs, fsspec_path = _open_range_source(
        source,
        storage_options=storage_options,
    )
    defs_list = defs_list_or_none(definitions_path)
    p_bytes = max(64, int(probe_bytes))
    m_msgs = max(1, int(max_probe_messages))

    try:
        sidecar_entries: list[dict[str, Any]] | None = None
        idx_text: str | None = None

        if index_url is not None:
            idx_text = _fetch_sidecar_text_from_source(
                index_url,
                range_source=range_source,
                fsspec_fs=fsspec_fs,
                storage_options=storage_options,
            )
            sidecar_entries = parse_index(idx_text)
        elif header_probe is not True:
            candidates: list[str] = []
            if url_str is not None and fsspec_fs is None:
                candidates = _candidate_index_urls(url_str)
            elif fsspec_path is not None and fsspec_fs is not None:
                candidates = _candidate_fsspec_sidecar_paths(fsspec_path)

            last_err: Exception | None = None
            for cand in candidates:
                try:
                    idx_text = _fetch_sidecar_text_from_source(
                        cand,
                        range_source=range_source,
                        fsspec_fs=fsspec_fs,
                        storage_options=storage_options,
                    )
                    break
                except Exception as exc:
                    if not _is_missing_sidecar_error(exc):
                        raise
                    last_err = exc

            if idx_text is not None:
                sidecar_entries = parse_index(idx_text)
            elif header_probe is False:
                if last_err is not None:
                    raise last_err
                raise FileNotFoundError(
                    f"no .index or .idx sidecar found for {source!r} and header_probe=False"
                )

        total_bytes: int | None = None
        entries_spans: list[tuple[int, int, int]] = []
        metas: list[dict[str, Any]] = []
        grid_prefixes: dict[str, tuple[bytes, int]] = {}
        msg_prefixes: dict[int, bytes] = {}
        msg_prefixes_bytes = 0

        def _record_msg_prefix(msg_idx: int, pref: bytes) -> None:
            nonlocal msg_prefixes_bytes
            plen = len(pref)
            if (
                len(msg_prefixes) < _DEFAULT_REMOTE_PREFIX_CACHE_MAX_ENTRIES
                and msg_prefixes_bytes + plen <= _DEFAULT_REMOTE_PREFIX_CACHE_MAX_BYTES
            ):
                msg_prefixes[msg_idx] = pref
                msg_prefixes_bytes += plen

        if sidecar_entries is not None:
            if any(e.get("length") is None for e in sidecar_entries):
                total_bytes = range_source.total_len()
                if total_bytes is not None and idx_text is not None:
                    sidecar_entries = parse_index(idx_text, total_file_bytes=total_bytes)
                elif total_bytes is not None:
                    sidecar_entries = _normalize_entries(sidecar_entries, total_file_bytes=total_bytes)

            selected = list(sidecar_entries)
            fallback_header_filter = False
            if filter_by_keys:
                is_wgrib2_sidecar = any(
                    isinstance(e.get("attrs"), Mapping)
                    and any(k in e["attrs"] for k in ("level_desc", "wgrib_msg", "d"))
                    for e in selected
                )
                matcher = _compile_entry_matcher(filter_by_keys)
                prefiltered = [e for e in selected if matcher(e)]
                if prefiltered:
                    selected = prefiltered
                elif is_wgrib2_sidecar:
                    # wgrib2 .idx uses NCEP abbreviations (e.g. TMP) rather than WMO shortName/typeOfLevel;
                    # prefilter on unambiguous keys and verify full filter_by_keys via header inspection.
                    non_ambiguous_fbk = {
                        k: v
                        for k, v in filter_by_keys.items()
                        if str(k) in _SIDECAR_FILTER_KEYS and str(k) not in _WGRIB2_AMBIGUOUS_FILTER_KEYS
                    }
                    if non_ambiguous_fbk:
                        sub_matcher = _compile_entry_matcher(non_ambiguous_fbk)
                        selected = [e for e in selected if sub_matcher(e)]
                    fallback_header_filter = True
                elif all(str(k) in _SIDECAR_FILTER_KEYS for k in filter_by_keys):
                    selected = []

            if selected:
                prefix_spans = [
                    (
                        i,
                        int(e["offset"]),
                        min(int(e["length"]), p_bytes) if e.get("length") is not None else p_bytes,
                    )
                    for i, e in enumerate(selected)
                ]
                # Use max_gap_bytes=0 so header prefix reads never pull intervening Section 7 payloads.
                coalesced = coalesce_ranges(
                    prefix_spans,
                    max_gap_bytes=0,
                    max_chunk_bytes=_resolve_effective_chunk_bytes(max_chunk_bytes),
                )
                if len(coalesced) == 1:
                    cr0 = coalesced[0]
                    bufs = [
                        range_source.read_range(
                            int(cr0["start"]), int(cr0["end_inclusive"]) - int(cr0["start"]) + 1
                        )
                    ]
                else:
                    req_ranges = [
                        (int(cr["start"]), int(cr["end_inclusive"]) - int(cr["start"]) + 1)
                        for cr in coalesced
                    ]
                    if isinstance(range_source, HttpRangeSource):
                        bufs = range_source.read_ranges(req_ranges, max_gap_bytes=0)
                    else:
                        bufs = range_source.read_ranges(req_ranges)
                prefix_map = _extract_coalesced_items(coalesced, bufs)
                for i, e in enumerate(selected):
                    off = int(e["offset"])
                    sub = int(e.get("sub_index", 0))
                    info, hdr = _inspect_header_prefix_full(
                        prefix_map[i],
                        off,
                        sub_index=sub,
                        prefer_local=prefer_local,
                        defs_list=defs_list,
                        fetch_extra=range_source.read_range,
                        total_file_bytes=total_bytes,
                    )
                    ln = int(e["length"]) if e.get("length") is not None else _validated_msg_len(info, off)
                    if ln <= 0:
                        raise ValueError(f"invalid GRIB message length {ln} at offset {off}")
                    meta = dict(info["meta"])
                    if (
                        fallback_header_filter
                        and filter_by_keys
                        and not _meta_matches_filter_keys(meta, filter_by_keys)
                    ):
                        continue
                    entries_spans.append((off, ln, sub))
                    metas.append(meta)
                    msg_idx = len(metas) - 1
                    _record_msg_prefix(msg_idx, hdr)
                    gkey = normalize_usable_grid_md5(meta.get("md5GridSection")) or f"msg_{msg_idx}"
                    grid_prefixes.setdefault(gkey, (hdr, sub))
        else:
            total_bytes = range_source.total_len()
            offset = 0
            while len(entries_spans) < m_msgs:
                if total_bytes is not None and offset >= total_bytes:
                    break
                read_len = min(p_bytes, total_bytes - offset) if total_bytes is not None else p_bytes
                if read_len <= 0:
                    break
                hdr = range_source.read_range(offset, read_len)
                if not hdr:
                    break
                if hdr[:4] != b"GRIB":
                    pad = hdr.find(b"GRIB")
                    if pad > 0 and all(b == 0 for b in hdr[:pad]):
                        offset += pad
                        hdr = hdr[pad:]
                    elif all(b == 0 for b in hdr):
                        break
                    if hdr[:4] != b"GRIB":
                        raise ValueError(f"expected GRIB magic at offset {offset}")
                info, hdr = _inspect_header_prefix_full(
                    hdr,
                    offset,
                    sub_index=0,
                    prefer_local=prefer_local,
                    defs_list=defs_list,
                    fetch_extra=range_source.read_range,
                    total_file_bytes=total_bytes,
                )
                msg_len = _validated_msg_len(info, offset)
                msg_end = offset + msg_len if total_bytes is None else min(total_bytes, offset + msg_len)
                meta = dict(info["meta"])
                entries_spans.append((offset, msg_len, 0))
                metas.append(meta)
                msg_idx = len(metas) - 1
                _record_msg_prefix(msg_idx, hdr)
                gkey = normalize_usable_grid_md5(meta.get("md5GridSection")) or f"msg_{msg_idx}"
                grid_prefixes.setdefault(gkey, (hdr, 0))

                if int(info.get("edition", 0)) == 2:
                    cur_sec_off = int(info.get("data_sec_offset", 0))
                    sub_idx = 1
                    while len(entries_spans) < m_msgs:
                        if cur_sec_off <= 0 or cur_sec_off + 4 > len(hdr):
                            break
                        sec7_len = int.from_bytes(hdr[cur_sec_off : cur_sec_off + 4], "big")
                        if sec7_len < 5 or cur_sec_off + sec7_len + 4 >= msg_len:
                            break
                        try:
                            sub_info, hdr = _inspect_header_prefix_full(
                                hdr,
                                offset,
                                sub_index=sub_idx,
                                prefer_local=prefer_local,
                                defs_list=defs_list,
                                fetch_extra=range_source.read_range,
                                total_file_bytes=msg_end,
                            )
                        except ValueError:
                            break
                        sub_meta = dict(sub_info["meta"])
                        entries_spans.append((offset, msg_len, sub_idx))
                        metas.append(sub_meta)
                        sub_msg_idx = len(metas) - 1
                        _record_msg_prefix(sub_msg_idx, hdr)
                        sub_gkey = (
                            normalize_usable_grid_md5(sub_meta.get("md5GridSection")) or f"msg_{sub_msg_idx}"
                        )
                        grid_prefixes.setdefault(sub_gkey, (hdr, sub_idx))
                        cur_sec_off = int(sub_info.get("data_sec_offset", 0))
                        sub_idx += 1

                offset += msg_len

        if not entries_spans and not filter_by_keys:
            raise EOFError(f"No valid GRIB message found: {source!r}")

        return RemoteGribIndex(
            range_source,
            entries_spans,
            metas,
            grid_prefixes=grid_prefixes,
            msg_prefixes=msg_prefixes,
            owns_source=owns_source,
            url=url_str,
            storage_options=storage_options,
            prefer_local=prefer_local,
            definitions_path=defs_list,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=max_chunk_bytes,
        )
    except Exception:
        if owns_source:
            close_fn = getattr(range_source, "close", None)
            if callable(close_fn):
                close_fn()
        raise


def reopen_remote_grib_index(
    url: str,
    *,
    storage_options: Mapping[str, Any] | None = None,
    entries_spans: Sequence[tuple[int, int, int]] = (),
    prefer_local: bool = False,
    definitions_path: Sequence[str] | None = None,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
) -> RemoteGribIndex:
    """Reopen a ``RemoteGribIndex`` on a Dask worker from serialized URL, options, and byte spans."""
    range_source, owns_source, url_str, _, _ = _open_range_source(
        url,
        storage_options=storage_options,
    )
    return RemoteGribIndex(
        range_source,
        entries_spans,
        metas=None,
        owns_source=owns_source,
        url=url_str or url,
        storage_options=storage_options,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        max_gap_bytes=max_gap_bytes,
        max_chunk_bytes=max_chunk_bytes,
    )


__all__ = [
    "ByteRangeSource",
    "FsspecRangeSource",
    "GribManifestStore",
    "HttpRangeSource",
    "ObstoreRangeSource",
    "coalesce_ranges",
    "commit_to_icechunk",
    "download_remote_grib",
    "download_remote_grib_async",
    "make_sigv4_fetcher",
    "open_remote",
    "open_remote_async",
    "open_remote_async_with_stats",
    "open_remote_with_stats",
    "parse_index",
    "probe_remote_index",
    "probe_remote_index_async",
    "probe_remote_zip",
    "read_remote_zip_entry",
    "resolve_remote_url",
    "resolve_remote_zip_entry_offset",
    "sign_aws_sigv4",
    "to_virtual_references",
    "to_zarr_manifest_store",
]
