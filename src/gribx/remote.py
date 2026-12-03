"""Remote GRIB HTTP Range client, index parsers, Kerchunk/VirtualiZarr references, and async reader."""

from __future__ import annotations

import asyncio
import http.client
import inspect
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import xarray as xr

from . import _gribx_rs, hypercube

sys.dont_write_bytecode = True

_DEFAULT_PREFIX_BYTES = 65536
_DEFAULT_MAX_GAP_BYTES = 65536
_DEFAULT_MAX_CHUNK_BYTES = 8 * 1024 * 1024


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
    return [f"{base}.index{query}", f"{base}.idx{query}"]


def parse_index(text: str, total_file_bytes: int | None = None) -> list[dict[str, Any]]:
    """Auto-detect and parse ECMWF NDJSON ``.index`` or NOAA/NCEP wgrib2 ``.idx`` text."""
    return _gribx_rs.parse_remote_index(text, total_file_bytes)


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
) -> str:
    """Build a Kerchunk v1 / VirtualiZarr JSON document from remote index or chunk-ref entries."""
    specs_list = list(specs) if specs is not None else None
    return _gribx_rs.build_virtual_references_json(entries, specs_list, default_url=url)


def _effective_timeout(connect_timeout: float, read_timeout: float) -> float:
    return max(1e-3, min(float(connect_timeout), float(read_timeout)))


def _build_opener(allow_env_proxy: bool) -> urllib.request.OpenerDirector:
    if allow_env_proxy:
        return urllib.request.build_opener()
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _HttpKeepAliveClient:
    """Lightweight persistent HTTP/HTTPS connection pool for direct zero-proxy Range pulls."""

    def __init__(self, timeout: float, allow_env_proxy: bool) -> None:
        self.timeout = timeout
        self.allow_env_proxy = allow_env_proxy
        self._conns: dict[tuple[str, str], http.client.HTTPConnection] = {}
        self._opener: urllib.request.OpenerDirector | None = None

    def fetch(
        self,
        url: str,
        byte_range: tuple[int, int] | None,
        *,
        method: str = "GET",
    ) -> tuple[bytes, dict[str, str]]:
        resolved = resolve_remote_url(url)
        if not self.allow_env_proxy:
            parsed = urllib.parse.urlsplit(resolved)
            scheme = parsed.scheme.lower()
            if scheme in ("http", "https") and parsed.netloc:
                path = parsed.path or "/"
                if parsed.query:
                    path = f"{path}?{parsed.query}"
                headers: dict[str, str] = {"Connection": "keep-alive"}
                if byte_range is not None:
                    headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
                key = (scheme, parsed.netloc)
                for attempt in range(2):
                    conn = self._conns.get(key)
                    if conn is None:
                        cls = (
                            http.client.HTTPSConnection
                            if scheme == "https"
                            else http.client.HTTPConnection
                        )
                        conn = cls(parsed.netloc, timeout=self.timeout)
                        self._conns[key] = conn
                    try:
                        conn.request(method, path, headers=headers)
                        resp = conn.getresponse()
                        status = resp.status
                        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                        body = b"" if method == "HEAD" else resp.read()
                        if resp.will_close:
                            self._conns.pop(key, None)
                            conn.close()
                        if 300 <= status < 400:
                            break
                        if status >= 400:
                            raise urllib.error.HTTPError(
                                resolved, status, resp.reason, resp.headers, None
                            )
                        if byte_range is not None and status == 200 and body:
                            body = body[byte_range[0] : byte_range[1] + 1]
                        return body, resp_headers
                    except urllib.error.HTTPError:
                        raise
                    except TimeoutError:
                        self._conns.pop(key, None)
                        try:
                            conn.close()
                        except Exception:
                            pass
                        raise
                    except (http.client.HTTPException, OSError):
                        self._conns.pop(key, None)
                        try:
                            conn.close()
                        except Exception:
                            pass
                        if attempt == 1:
                            raise

        if self._opener is None:
            self._opener = _build_opener(self.allow_env_proxy)
        headers_fb: dict[str, str] = {}
        if byte_range is not None:
            headers_fb["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        req = urllib.request.Request(resolved, headers=headers_fb, method=method)
        with self._opener.open(req, timeout=self.timeout) as resp:
            status = getattr(resp, "status", 200)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
            body = b"" if method == "HEAD" else resp.read()
        if byte_range is not None and status == 200 and body:
            body = body[byte_range[0] : byte_range[1] + 1]
        return body, resp_headers

    def close(self) -> None:
        for conn in self._conns.values():
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()


def _fetch_http_sync(
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    method: str = "GET",
) -> tuple[bytes, dict[str, str]]:
    resolved = resolve_remote_url(url)
    timeout = _effective_timeout(connect_timeout, read_timeout)
    headers: dict[str, str] = {}
    if byte_range is not None:
        start, end_inclusive = byte_range
        headers["Range"] = f"bytes={start}-{end_inclusive}"
    req = urllib.request.Request(resolved, headers=headers, method=method)
    opener = _build_opener(allow_env_proxy)
    with opener.open(req, timeout=timeout) as resp:
        status = getattr(resp, "status", 200)
        resp_headers = {k.lower(): v for k, v in resp.headers.items()} if resp.headers else {}
        body = b"" if method == "HEAD" else resp.read()
    if byte_range is not None and status == 200 and body:
        start, end_inclusive = byte_range
        body = body[start : end_inclusive + 1]
    return body, resp_headers


def _probe_content_length_sync(
    url: str,
    *,
    connect_timeout: float,
    read_timeout: float,
    allow_env_proxy: bool,
    fetcher: Callable[..., Any] | None = None,
) -> int | None:
    if fetcher is not None:
        return None
    try:
        _, hdrs = _fetch_http_sync(
            url,
            None,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            method="HEAD",
        )
        if "content-length" in hdrs:
            return int(hdrs["content-length"])
    except Exception:
        pass
    try:
        _, hdrs = _fetch_http_sync(
            url,
            (0, 0),
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            allow_env_proxy=allow_env_proxy,
            method="GET",
        )
        cr = hdrs.get("content-range", "")
        if "/" in cr:
            tail = cr.rsplit("/", 1)[1].strip()
            if tail.isdigit():
                return int(tail)
    except Exception:
        pass
    return None


def _invoke_sync_fetcher(
    fetcher: Callable[..., Any],
    url: str,
    byte_range: tuple[int, int] | None,
    *,
    connect_timeout: float,
    read_timeout: float,
) -> bytes:
    resolved = resolve_remote_url(url)
    sig = inspect.signature(fetcher)
    params = sig.parameters
    headers = (
        {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"}
        if byte_range is not None
        else None
    )
    kwargs: dict[str, Any] = {}
    if "headers" in params:
        kwargs["headers"] = headers
    if "timeout" in params:
        kwargs["timeout"] = _effective_timeout(connect_timeout, read_timeout)
    if "byte_range" in params:
        kwargs["byte_range"] = byte_range
        return bytes(fetcher(resolved, **kwargs))
    if "range_header" in params:
        kwargs["range_header"] = headers["Range"] if headers else None
        return bytes(fetcher(resolved, **kwargs))
    if "headers" in params:
        return bytes(fetcher(resolved, **kwargs))

    pos_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) >= 3:
        if byte_range is None:
            return bytes(fetcher(resolved, None, None, **kwargs))
        return bytes(fetcher(resolved, byte_range[0], byte_range[1], **kwargs))
    if len(pos_params) == 2:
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
        sig = inspect.signature(fetcher)
        params = sig.parameters
        headers = (
            {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"}
            if byte_range is not None
            else None
        )
        kwargs: dict[str, Any] = {}
        if "headers" in params:
            kwargs["headers"] = headers
        if "timeout" in params:
            kwargs["timeout"] = _effective_timeout(connect_timeout, read_timeout)
        if "byte_range" in params:
            kwargs["byte_range"] = byte_range
            res = await fetcher(resolved, **kwargs)
            return bytes(res)
        if "headers" in params:
            res = await fetcher(resolved, **kwargs)
            return bytes(res)
        pos_params = [
            p
            for p in params.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) >= 3:
            res = await (
                fetcher(resolved, None, None, **kwargs)
                if byte_range is None
                else fetcher(resolved, byte_range[0], byte_range[1], **kwargs)
            )
            return bytes(res)
        if len(pos_params) == 2:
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


def _match_entry(entry: Mapping[str, Any], filter_by_keys: Mapping[str, Any] | None) -> bool:
    if not filter_by_keys:
        return True
    attrs = entry.get("attrs", {})
    for key, raw_target in filter_by_keys.items():
        choices = (
            list(raw_target)
            if isinstance(raw_target, (list, tuple, set))
            else [raw_target]
        )
        if key in ("shortName", "short_name", "param"):
            val = entry.get("short_name") or attrs.get("param")
            if str(val) not in {str(c) for c in choices}:
                return False
        elif key in ("paramId", "param_id"):
            val = entry.get("param_id")
            if val is None or int(val) not in {int(c) for c in choices}:
                return False
        elif key in ("typeOfLevel", "type_of_level", "levtype"):
            val = entry.get("type_of_level") or attrs.get("levtype")
            if str(val) not in {str(c) for c in choices}:
                return False
        elif key in ("level", "levelist"):
            val = entry.get("level")
            if val is None or not any(abs(float(val) - float(c)) < 1e-9 for c in choices):
                return False
        elif key in ("dataDate", "date"):
            val = entry.get("date")
            if val is None or str(val) not in {str(c) for c in choices}:
                return False
        elif key in ("dataTime", "time"):
            val = entry.get("time")
            if val is None:
                return False
            norm_val = str(val).zfill(4) if str(val).isdigit() else str(val)
            norm_choices = {str(c).zfill(4) if str(c).isdigit() else str(c) for c in choices}
            if norm_val not in norm_choices:
                return False
        elif key in ("step", "endStep", "startStep"):
            val = entry.get("step")
            if val is None or str(val) not in {str(c) for c in choices}:
                return False
        elif key == "number":
            val = entry.get("number")
            if val is None or int(val) not in {int(c) for c in choices}:
                return False
        else:
            val = attrs.get(key)
            if val is None or str(val) not in {str(c) for c in choices}:
                return False
    return True


def _normalize_lon_range(lon_arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return boolean mask of ``lon_arr`` points inside ``[lo, hi]`` modulo 360 degrees."""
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


def _resolve_regional_ranges(
    grid_coords: Mapping[str, Any],
    meta: Mapping[str, Any],
    lat_slice: Any,
    lon_slice: Any,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Compute coalesced ``RangeSpec`` list and output grid metadata for ``lat_slice`` / ``lon_slice``."""
    kind = grid_coords["kind"]
    if kind == "regular_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        ny = int(lats.size)
        nx = int(lons.size)

        if lat_slice is None:
            j_idx = list(range(ny))
        elif _is_coord_selector(lat_slice, ny):
            lo, hi = _slice_bounds(lat_slice)
            j_idx = [int(j) for j in np.flatnonzero((lats >= lo - 1e-9) & (lats <= hi + 1e-9))]
        elif isinstance(lat_slice, slice):
            j_idx = list(range(*lat_slice.indices(ny)))
        else:
            j_idx = [int(j) for j in lat_slice]

        if lon_slice is None:
            i_idx = list(range(nx))
        elif _is_coord_selector(lon_slice, nx):
            lo, hi = (
                (float(lon_slice[0]), float(lon_slice[1]))
                if isinstance(lon_slice, tuple)
                else (
                    0.0 if lon_slice.start is None else float(lon_slice.start),
                    360.0 if lon_slice.stop is None else float(lon_slice.stop),
                )
            )
            mask = _normalize_lon_range(lons, lo, hi)
            i_idx = [int(i) for i in np.flatnonzero(mask)]
        elif isinstance(lon_slice, slice):
            i_idx = list(range(*lon_slice.indices(nx)))
        else:
            i_idx = [int(i) for i in lon_slice]

        if not j_idx or not i_idx:
            raise ValueError("regional lat_slice/lon_slice selected zero grid points")

        ranges = hypercube._build_contiguous_ranges_2d(j_idx, i_idx, nx)
        if ranges is None:
            j_strict = all(j_idx[k] > j_idx[k - 1] for k in range(1, len(j_idx)))
            i_strict = all(i_idx[k] > i_idx[k - 1] for k in range(1, len(i_idx)))
            if j_strict and i_strict:
                pts = [j * nx + i for j in j_idx for i in i_idx]
                ranges = hypercube._build_contiguous_ranges_1d(pts) or []
                return ranges, {
                    "kind": "regular_1d",
                    "dims": ("latitude", "longitude"),
                    "shape": (len(j_idx), len(i_idx)),
                    "latitudes": lats[j_idx],
                    "longitudes": lons[i_idx],
                    "alt_scan": True,
                }
            # Non-monotonic fallback: emit individual sorted point runs
            pts = sorted({j * nx + i for j in j_idx for i in i_idx})
            ranges = hypercube._build_contiguous_ranges_1d(pts) or []
            return ranges, {
                "kind": "reduced_1d",
                "dims": ("values",),
                "shape": (len(pts),),
                "latitudes": np.array([lats[p // nx] for p in pts], dtype=np.float64),
                "longitudes": np.array([lons[p % nx] for p in pts], dtype=np.float64),
                "alt_scan": True,
            }

        return ranges, {
            "kind": "regular_1d",
            "dims": ("latitude", "longitude"),
            "shape": (len(j_idx), len(i_idx)),
            "latitudes": lats[j_idx],
            "longitudes": lons[i_idx],
            "alt_scan": True,
        }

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
            lo, hi = (
                (float(lon_slice[0]), float(lon_slice[1]))
                if isinstance(lon_slice, tuple)
                else (
                    0.0 if lon_slice.start is None else float(lon_slice.start),
                    360.0 if lon_slice.stop is None else float(lon_slice.stop),
                )
            )
            mask &= _normalize_lon_range(lons, lo, hi)
        pts = [int(p) for p in np.flatnonzero(mask)]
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
        ny, nx = lats2d.shape
        j_idx = list(range(*(lat_slice.indices(ny) if isinstance(lat_slice, slice) else (0, ny, 1))))
        i_idx = list(range(*(lon_slice.indices(nx) if isinstance(lon_slice, slice) else (0, nx, 1))))
        ranges = hypercube._build_contiguous_ranges_2d(j_idx, i_idx, nx)
        assert ranges is not None
        return ranges, {
            "kind": "regular_2d",
            "dims": ("y", "x"),
            "shape": (len(j_idx), len(i_idx)),
            "latitudes": lats2d[np.ix_(j_idx, i_idx)],
            "longitudes": lons2d[np.ix_(j_idx, i_idx)],
            "alt_scan": True,
        }

    raise ValueError(f"sub-message regional slicing is not supported for grid kind {kind!r}")


def _build_dataset_from_sliced_messages(
    inspected: list[dict[str, Any]],
    decoded_arrays: list[np.ndarray],
    geo_info: dict[str, Any],
    *,
    decode_times: bool = True,
    values_dtype: np.dtype[Any] = np.dtype("float32"),
) -> xr.Dataset:
    """Assemble an ``xr.Dataset`` from sub-message HTTP Range decoded regional arrays."""
    by_var: dict[str, list[tuple[dict[str, Any], np.ndarray]]] = {}
    for info, arr in zip(inspected, decoded_arrays):
        meta = info["meta"]
        vname = meta.get("cfVarName") or meta.get("shortName") or f"paramId_{meta.get('paramId', 0)}"
        if vname in ("unknown", "undef"):
            vname = meta.get("shortName", vname)
        by_var.setdefault(str(vname), []).append((meta, arr))

    geo_dims: tuple[str, ...] = geo_info["dims"]
    geo_shape: tuple[int, ...] = geo_info["shape"]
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
            ("y", "x"), geo_info["latitudes"], hypercube.COORD_ATTRS["latitude"].copy()
        )
        xr_vars["longitude"] = xr.Variable(
            ("y", "x"), geo_info["longitudes"], hypercube.COORD_ATTRS["longitude"].copy()
        )
    else:
        xr_vars["latitude"] = xr.Variable(
            ("values",), geo_info["latitudes"], hypercube.COORD_ATTRS["latitude"].copy()
        )
        xr_vars["longitude"] = xr.Variable(
            ("values",), geo_info["longitudes"], hypercube.COORD_ATTRS["longitude"].copy()
        )

    first_meta = inspected[0]["meta"]
    for vname, items in by_var.items():
        # Group by (time, step, level) if multiple messages exist
        times = sorted({hypercube.from_grib_date_time(m) for m, _ in items})
        steps = sorted({hypercube.from_grib_step(m) for m, _ in items})
        tols = {m.get("typeOfLevel", "surface") for m, _ in items}
        tol = next(iter(tols)) if len(tols) == 1 else "level"
        levels = sorted({float(m.get("level", 0.0)) for m, _ in items})

        lead_dims: list[str] = []
        lead_shape: list[int] = []
        slot_maps: list[dict[Any, int]] = []

        if len(times) > 1:
            lead_dims.append("time")
            lead_shape.append(len(times))
            slot_maps.append({t: i for i, t in enumerate(times)})
        if len(steps) > 1:
            lead_dims.append("step")
            lead_shape.append(len(steps))
            slot_maps.append({s: i for i, s in enumerate(steps)})
        if len(levels) > 1:
            lead_dims.append(tol)
            lead_shape.append(len(levels))
            slot_maps.append({lv: i for i, lv in enumerate(levels)})

        full_shape = tuple(lead_shape) + geo_shape
        out_arr = np.full(full_shape, np.nan, dtype=values_dtype)
        for m, arr in items:
            reshaped = arr.astype(values_dtype, copy=False).reshape(geo_shape)
            idx_parts: list[int] = []
            if len(times) > 1:
                idx_parts.append(slot_maps[len(idx_parts)][hypercube.from_grib_date_time(m)])
            if len(steps) > 1:
                idx_parts.append(slot_maps[len(idx_parts)][hypercube.from_grib_step(m)])
            if len(levels) > 1:
                idx_parts.append(slot_maps[len(idx_parts)][float(m.get("level", 0.0))])
            if idx_parts:
                out_arr[tuple(idx_parts)] = reshaped
            else:
                out_arr[...] = reshaped

        if "time" not in xr_vars:
            t_arr = np.array(times, dtype="int64")
            xr_vars["time"] = xr.Variable(
                ("time",) if len(times) > 1 else (),
                t_arr if len(times) > 1 else t_arr[0],
                hypercube.COORD_ATTRS["time"].copy(),
            )
        if "step" not in xr_vars:
            s_arr = np.array(steps, dtype="float64")
            xr_vars["step"] = xr.Variable(
                ("step",) if len(steps) > 1 else (),
                s_arr if len(steps) > 1 else s_arr[0],
                hypercube.COORD_ATTRS["step"].copy(),
            )
        if tol not in xr_vars:
            lv_arr = np.array(levels, dtype="float64")
            xr_vars[tol] = xr.Variable(
                (tol,) if len(levels) > 1 else (),
                lv_arr if len(levels) > 1 else lv_arr[0],
                hypercube.COORD_ATTRS.get(tol, {"long_name": tol, "units": "1"}).copy(),
            )

        attrs = {
            f"GRIB_{k}": items[0][0][k]
            for k in (hypercube.DATA_ATTRIBUTES_KEYS + hypercube.EXTRA_DATA_ATTRIBUTES_KEYS)
            if k in items[0][0]
        }
        attrs["long_name"] = items[0][0].get("name", vname)
        attrs["units"] = items[0][0].get("units", "1")
        if "cfName" in items[0][0] and items[0][0]["cfName"] not in ("unknown", "undef"):
            attrs["standard_name"] = items[0][0]["cfName"]
        xr_vars[vname] = xr.Variable(tuple(lead_dims) + geo_dims, out_arr, attrs)

    global_attrs = {
        f"GRIB_{k}": first_meta[k]
        for k in hypercube.GLOBAL_ATTRIBUTES_KEYS
        if k in first_meta
    }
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
                lo, hi = (
                    (float(lon_slice[0]), float(lon_slice[1]))
                    if isinstance(lon_slice, tuple)
                    else (
                        0.0 if lon_slice.start is None else float(lon_slice.start),
                        360.0 if lon_slice.stop is None else float(lon_slice.stop),
                    )
                )
                sel["longitude"] = np.flatnonzero(_normalize_lon_range(lons, lo, hi))
            else:
                sel["longitude"] = lon_slice
        return ds.isel(sel).load()
    if kind == "reduced_1d":
        lats = np.asarray(grid_coords["latitudes"], dtype=np.float64)
        lons = np.asarray(grid_coords["longitudes"], dtype=np.float64)
        mask = np.ones(lats.shape, dtype=bool)
        if lat_slice is not None and _is_coord_selector(lat_slice, None):
            lo, hi = _slice_bounds(lat_slice)
            mask &= (lats >= lo - 1e-9) & (lats <= hi + 1e-9)
        if lon_slice is not None:
            lo, hi = (
                (float(lon_slice[0]), float(lon_slice[1]))
                if isinstance(lon_slice, tuple)
                else (
                    0.0 if lon_slice.start is None else float(lon_slice.start),
                    360.0 if lon_slice.stop is None else float(lon_slice.stop),
                )
            )
            mask &= _normalize_lon_range(lons, lo, hi)
        return ds.isel(values=np.flatnonzero(mask)).load()
    return ds.load()


def _finalize_entries(
    idx_text: str,
    filter_by_keys: Mapping[str, Any] | None,
    total_file_bytes: int | None,
) -> list[dict[str, Any]]:
    entries = parse_index(idx_text, total_file_bytes=total_file_bytes)
    matched = [e for e in entries if _match_entry(e, filter_by_keys)]
    if not matched:
        raise ValueError(f"no remote index entries matched filter_by_keys={filter_by_keys!r}")
    for e in matched:
        if e.get("length") is None:
            raise ValueError(
                f"remote index entry {e.get('msg_index')} missing byte length and server did not expose total size"
            )
    return matched


def _extract_coalesced_items(
    coalesced: Sequence[Mapping[str, Any]],
    buffers: Sequence[bytes],
) -> dict[int, bytes]:
    out: dict[int, bytes] = {}
    for cr, buf in zip(coalesced, buffers):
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
        mv = memoryview(buf)
        for it in cr["items"]:
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            out[int(it["id"])] = mv[rel : rel + ln]
    return out


def _plan_sliced_pull(
    matched: Sequence[Mapping[str, Any]],
    prefixes: Mapping[int, bytes],
    lat_slice: Any,
    lon_slice: Any,
    *,
    max_gap_bytes: int,
    max_chunk_bytes: int,
) -> tuple[
    list[dict[str, Any]],
    list[tuple[int, int]],
    dict[str, Any],
    list[list[dict[str, Any]]],
    list[tuple[int, int]],
    list[dict[str, Any]],
] | None:
    inspected: list[dict[str, Any]] = []
    for i in range(len(matched)):
        try:
            info = _gribx_rs.inspect_grib_prefix(prefixes[i], include_coords=(i == 0))
        except Exception:
            return None
        if not info.get("can_slice_bytes", False):
            return None
        inspected.append(info)

    if not inspected:
        return None

    first_info = inspected[0]
    ranges, geo_info = _resolve_regional_ranges(
        first_info["grid_coords"], first_info["meta"], lat_slice, lon_slice
    )
    alt_scan = bool(geo_info.get("alt_scan", False))
    all_spans: list[tuple[int, int, int]] = []
    per_msg_plans: list[list[dict[str, Any]]] = []
    span_id_map: list[tuple[int, int]] = []
    for msg_i in range(len(matched)):
        planned = _gribx_rs.plan_prefix_byte_ranges(
            prefixes[msg_i], ranges, apply_alternative_row_scan=alt_scan
        )
        if planned is None:
            return None
        per_msg_plans.append(planned)
        base_off = int(matched[msg_i]["offset"])
        for slice_j, br in enumerate(planned):
            sid = len(all_spans)
            span_id_map.append((msg_i, slice_j))
            all_spans.append((sid, base_off + int(br["msg_rel_offset"]), int(br["byte_len"])))

    coalesced_data = coalesce_ranges(
        all_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes
    )
    return inspected, ranges, geo_info, per_msg_plans, span_id_map, coalesced_data


def _decode_sliced_pull(
    matched_len: int,
    inspected: list[dict[str, Any]],
    prefixes: Mapping[int, bytes],
    ranges: list[tuple[int, int]],
    geo_info: dict[str, Any],
    per_msg_plans: list[list[dict[str, Any]]],
    span_id_map: list[tuple[int, int]],
    coalesced_data: Sequence[Mapping[str, Any]],
    data_buffers: Sequence[bytes],
    *,
    dtype_str: str,
    decode_times: bool,
    values_dtype: np.dtype[Any],
) -> xr.Dataset:
    alt_scan = bool(geo_info.get("alt_scan", False))
    fetched_slices: list[list[tuple[dict[str, Any], bytes]]] = [[] for _ in range(matched_len)]
    for cr, buf in zip(coalesced_data, data_buffers):
        for it in cr["items"]:
            sid = int(it["id"])
            msg_i, slice_j = span_id_map[sid]
            rel = int(it["rel_offset"])
            ln = int(it["length"])
            fetched_slices[msg_i].append((per_msg_plans[msg_i][slice_j], buf[rel : rel + ln]))

    decoded_arrays = [
        _gribx_rs.decode_sliced_payload(
            prefixes[msg_i],
            fetched_slices[msg_i],
            ranges,
            dtype=dtype_str,
            missing_value=float("nan"),
            apply_alternative_row_scan=alt_scan,
        )
        for msg_i in range(matched_len)
    ]
    return _build_dataset_from_sliced_messages(
        inspected,
        decoded_arrays,
        geo_info,
        decode_times=decode_times,
        values_dtype=values_dtype,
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


def _open_from_chunks_and_slice(
    chunks: Sequence[bytes | bytearray | memoryview],
    filter_by_keys: Mapping[str, Any] | None,
    dataset_kwargs: Mapping[str, Any],
    *,
    prefix0: bytes | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
) -> xr.Dataset:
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

    if filter_by_keys and "filter_by_keys" not in backend_kwargs:
        backend_kwargs["filter_by_keys"] = dict(filter_by_keys)

    read_keys = backend_kwargs.get("read_keys", ())
    errors = str(backend_kwargs.get("errors", "warn"))
    prefer_local = bool(backend_kwargs.get("prefer_local", False))
    definitions_path = backend_kwargs.get("definitions_path", None)
    chunk_list = list(chunks)
    grib_index = hypercube.open_grib_index(
        chunk_list,
        read_keys=read_keys,
        errors=errors,
        prefer_local=prefer_local,
        definitions_path=definitions_path,
        cache_index=False,
    )
    store = GribxDataStore(chunk_list, grib_index=grib_index, **backend_kwargs)
    ds = _decode_store_to_dataset(store, **decode_kwargs)
    if chunks_arg is not None:
        ds = apply_preferred_chunks(ds, chunks_arg)
    if lat_slice is None and lon_slice is None:
        return ds
    assert prefix0 is not None
    first_info = _gribx_rs.inspect_grib_prefix(prefix0)
    return _apply_region_isel(ds, lat_slice, lon_slice, first_info["grid_coords"], first_info["meta"])


def _is_missing_index_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (400, 403, 404, 405, 410)
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, ConnectionError)):
            return False
        return False
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status in (400, 403, 404, 405, 410)
    return isinstance(exc, (FileNotFoundError, KeyError, LookupError))


def open_remote(
    url: str,
    index_url: str | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    **dataset_kwargs: Any,
) -> xr.Dataset:
    """Open a remote GRIB2/GRIB1 object via HTTP Range requests using ``.index`` / ``.idx`` sidecars.

    When ``lat_slice`` or ``lon_slice`` is specified, only message header prefixes
    are pulled first; for uncompressed fixed-width packings (Simple ``5.0`` /
    IEEE ``5.4`` without bitmap), only the coalesced sub-message Section 7 byte
    spans are downloaded.
    """

    http_client = (
        _HttpKeepAliveClient(_effective_timeout(connect_timeout, read_timeout), allow_env_proxy)
        if fetcher is None
        else None
    )

    def fetch(target_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        if fetcher is not None:
            return _invoke_sync_fetcher(
                fetcher,
                target_url,
                byte_range,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            )
        assert http_client is not None
        body, _ = http_client.fetch(target_url, byte_range)
        return body

    try:
        idx_text: str | None = None
        last_err: Exception | None = None
        candidates = [index_url] if index_url is not None else _candidate_index_urls(url)
        for cand in candidates:
            try:
                idx_text = fetch(cand, None).decode("utf-8")
                break
            except Exception as exc:
                if index_url is not None or not _is_missing_index_error(exc):
                    raise
                last_err = exc
        if idx_text is None:
            assert last_err is not None
            raise last_err

        entries = parse_index(idx_text)
        total_bytes: int | None = None
        if any(e.get("length") is None for e in entries):
            total_bytes = _probe_content_length_sync(
                url,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                allow_env_proxy=allow_env_proxy,
                fetcher=fetcher,
            )
        matched = _finalize_entries(idx_text, filter_by_keys, total_bytes)

        decode_times = bool(dataset_kwargs.get("decode_times", True))
        values_dtype = np.dtype(dataset_kwargs.get("values_dtype", np.float32))
        dtype_str = "float64" if values_dtype == np.dtype("float64") else "float32"

        if lat_slice is None and lon_slice is None:
            spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(matched)]
            coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes)
            buffers = [fetch(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in coalesced]
            msg_views = _extract_coalesced_views(coalesced, buffers)
            msg_chunks = [msg_views[i] for i in range(len(matched))]
            del msg_views, buffers
            return _open_from_chunks_and_slice(msg_chunks, filter_by_keys, dataset_kwargs)

        prefix_spans = [
            (i, int(e["offset"]), min(int(e["length"]), _DEFAULT_PREFIX_BYTES))
            for i, e in enumerate(matched)
        ]
        prefix_coalesced = coalesce_ranges(
            prefix_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes
        )
        pref_buffers = [
            fetch(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in prefix_coalesced
        ]
        prefixes = _extract_coalesced_items(prefix_coalesced, pref_buffers)

        plan = _plan_sliced_pull(
            matched,
            prefixes,
            lat_slice,
            lon_slice,
            max_gap_bytes=max_gap_bytes,
            max_chunk_bytes=max_chunk_bytes,
        )
        if plan is not None:
            inspected, ranges, geo_info, per_msg_plans, span_id_map, coalesced_data = plan
            data_buffers = [
                fetch(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in coalesced_data
            ]
            return _decode_sliced_pull(
                len(matched),
                inspected,
                prefixes,
                ranges,
                geo_info,
                per_msg_plans,
                span_id_map,
                coalesced_data,
                data_buffers,
                dtype_str=dtype_str,
                decode_times=decode_times,
                values_dtype=values_dtype,
            )

        tail_spans = [
            (i, int(e["offset"]) + len(prefixes[i]), int(e["length"]) - len(prefixes[i]))
            for i, e in enumerate(matched)
            if int(e["length"]) > len(prefixes[i])
        ]
        tails: dict[int, bytes] = {}
        if tail_spans:
            tail_coalesced = coalesce_ranges(
                tail_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes
            )
            tail_buffers = [
                fetch(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in tail_coalesced
            ]
            tails = _extract_coalesced_items(tail_coalesced, tail_buffers)

        msg0 = prefixes.pop(0) + tails.pop(0, b"")
        msg_chunks = [
            msg0 if i == 0 else (prefixes.pop(i) + tails.pop(i, b""))
            for i in range(len(matched))
        ]
        return _open_from_chunks_and_slice(
            msg_chunks,
            filter_by_keys,
            dataset_kwargs,
            prefix0=msg0,
            lat_slice=lat_slice,
            lon_slice=lon_slice,
        )
    finally:
        if http_client is not None:
            http_client.close()


async def open_remote_async(
    url: str,
    index_url: str | None = None,
    filter_by_keys: Mapping[str, Any] | None = None,
    lat_slice: Any = None,
    lon_slice: Any = None,
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
    max_gap_bytes: int = _DEFAULT_MAX_GAP_BYTES,
    max_chunk_bytes: int = _DEFAULT_MAX_CHUNK_BYTES,
    max_concurrency: int = 8,
    fetcher: Callable[..., Any] | None = None,
    allow_env_proxy: bool = False,
    session: Any = None,
    **dataset_kwargs: Any,
) -> xr.Dataset:
    """Async counterpart to :func:`open_remote` with bounded concurrency (``asyncio.Semaphore``)."""
    sem = asyncio.Semaphore(max(1, int(max_concurrency)))
    req_timeout = _effective_timeout(connect_timeout, read_timeout)

    async def fetch_range(target_url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        async with sem:
            if fetcher is not None:
                return await asyncio.wait_for(
                    _invoke_async_fetcher(
                        fetcher,
                        target_url,
                        byte_range,
                        connect_timeout=connect_timeout,
                        read_timeout=read_timeout,
                    ),
                    timeout=req_timeout,
                )
            if session is not None:
                resolved = resolve_remote_url(target_url)
                headers = (
                    {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"}
                    if byte_range is not None
                    else {}
                )

                async def _aiohttp_get() -> bytes:
                    async with session.get(resolved, headers=headers) as resp:
                        resp.raise_for_status()
                        data = await resp.read()
                        if byte_range is not None and getattr(resp, "status", 200) == 200:
                            data = data[byte_range[0] : byte_range[1] + 1]
                        return bytes(data)

                return await asyncio.wait_for(_aiohttp_get(), timeout=req_timeout)

            def _sync_call() -> bytes:
                body, _ = _fetch_http_sync(
                    target_url,
                    byte_range,
                    connect_timeout=connect_timeout,
                    read_timeout=read_timeout,
                    allow_env_proxy=allow_env_proxy,
                )
                return body

            return await asyncio.wait_for(asyncio.to_thread(_sync_call), timeout=req_timeout)

    async def gather_coalesced(coalesced: Sequence[Mapping[str, Any]]) -> list[bytes]:
        return list(
            await asyncio.gather(
                *(fetch_range(url, (int(cr["start"]), int(cr["end_inclusive"]))) for cr in coalesced)
            )
        )

    idx_text: str | None = None
    last_err: Exception | None = None
    candidates = [index_url] if index_url is not None else _candidate_index_urls(url)
    for cand in candidates:
        try:
            idx_text = (await fetch_range(cand, None)).decode("utf-8")
            break
        except Exception as exc:
            if index_url is not None or not _is_missing_index_error(exc):
                raise
            last_err = exc
    if idx_text is None:
        assert last_err is not None
        raise last_err

    entries = parse_index(idx_text)
    total_bytes: int | None = None
    if any(e.get("length") is None for e in entries):
        total_bytes = await asyncio.wait_for(
            asyncio.to_thread(
                _probe_content_length_sync,
                url,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                allow_env_proxy=allow_env_proxy,
                fetcher=fetcher,
            ),
            timeout=req_timeout,
        )
    matched = _finalize_entries(idx_text, filter_by_keys, total_bytes)

    decode_times = bool(dataset_kwargs.get("decode_times", True))
    values_dtype = np.dtype(dataset_kwargs.get("values_dtype", np.float32))
    dtype_str = "float64" if values_dtype == np.dtype("float64") else "float32"

    if lat_slice is None and lon_slice is None:
        spans = [(i, int(e["offset"]), int(e["length"])) for i, e in enumerate(matched)]
        coalesced = coalesce_ranges(spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes)
        buffers = await gather_coalesced(coalesced)
        msg_views = _extract_coalesced_views(coalesced, buffers)
        msg_chunks = [msg_views[i] for i in range(len(matched))]
        del msg_views, buffers
        return _open_from_chunks_and_slice(msg_chunks, filter_by_keys, dataset_kwargs)

    prefix_spans = [
        (i, int(e["offset"]), min(int(e["length"]), _DEFAULT_PREFIX_BYTES))
        for i, e in enumerate(matched)
    ]
    prefix_coalesced = coalesce_ranges(
        prefix_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes
    )
    pref_buffers = await gather_coalesced(prefix_coalesced)
    prefixes = _extract_coalesced_items(prefix_coalesced, pref_buffers)

    plan = _plan_sliced_pull(
        matched,
        prefixes,
        lat_slice,
        lon_slice,
        max_gap_bytes=max_gap_bytes,
        max_chunk_bytes=max_chunk_bytes,
    )
    if plan is not None:
        inspected, ranges, geo_info, per_msg_plans, span_id_map, coalesced_data = plan
        data_buffers = await gather_coalesced(coalesced_data)
        return _decode_sliced_pull(
            len(matched),
            inspected,
            prefixes,
            ranges,
            geo_info,
            per_msg_plans,
            span_id_map,
            coalesced_data,
            data_buffers,
            dtype_str=dtype_str,
            decode_times=decode_times,
            values_dtype=values_dtype,
        )

    tail_spans = [
        (i, int(e["offset"]) + len(prefixes[i]), int(e["length"]) - len(prefixes[i]))
        for i, e in enumerate(matched)
        if int(e["length"]) > len(prefixes[i])
    ]
    tails: dict[int, bytes] = {}
    if tail_spans:
        tail_coalesced = coalesce_ranges(
            tail_spans, max_gap_bytes=max_gap_bytes, max_chunk_bytes=max_chunk_bytes
        )
        tail_buffers = await gather_coalesced(tail_coalesced)
        tails = _extract_coalesced_items(tail_coalesced, tail_buffers)

    msg0 = prefixes.pop(0) + tails.pop(0, b"")
    msg_chunks = [
        msg0 if i == 0 else (prefixes.pop(i) + tails.pop(i, b""))
        for i in range(len(matched))
    ]
    return _open_from_chunks_and_slice(
        msg_chunks,
        filter_by_keys,
        dataset_kwargs,
        prefix0=msg0,
        lat_slice=lat_slice,
        lon_slice=lon_slice,
    )


__all__ = [
    "coalesce_ranges",
    "open_remote",
    "open_remote_async",
    "parse_index",
    "resolve_remote_url",
    "to_virtual_references",
]
