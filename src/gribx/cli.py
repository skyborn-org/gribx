"""Pure-Rust-backed ``gribx`` CLI (ls, dump, copy, filter, compare, repack, nearest, count, set, get-data, stats, to-netcdf, from-netcdf)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import importlib.util
import json
import math
import os
import platform
import re
import signal
import sys
import tempfile
import time
from urllib.parse import urlsplit
from contextlib import contextmanager
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from . import GribIndex, __version__, encode_grib1_message, encode_grib2_message
from ._query_utils import split_top_level_commas as _split_top_level_commas
from .fieldlist import _extract_single_grib2_submessage
from .filter import check_grib, compare_grib, filter_grib, inspect_grib, repack_grib

_DEFAULT_LS_KEYS = [
    "msg_index",
    "edition",
    "dataDate",
    "dataTime",
    "shortName",
    "typeOfLevel",
    "level",
    "step",
    "gridType",
    "packingType",
]

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")

_MAX_REMOTE_CONNECT_TIMEOUT_S = 300.0
_MAX_REMOTE_READ_TIMEOUT_S = 600.0
_MAX_REMOTE_RETRIES = 10


@dataclass(frozen=True)
class TtyGuardConfig:
    """Explicit interactive TTY preview limits to prevent terminal flooding."""

    ls_max_messages: int = 50
    dump_max_messages: int = 5
    get_data_max_messages: int = 1
    get_data_max_points: int = 40
    probe_remote_max_messages: int = 50
    stats_max_messages: int = 50
    nearest_max_messages: int = 20
    catalog_ls_max_rows: int = 50
    catalog_query_max_rows: int = 50


DEFAULT_TTY_GUARD_CONFIG = TtyGuardConfig()


@dataclass(frozen=True)
class SubcommandSpec:
    """Declarative capability traits attached uniformly to each CLI subcommand."""

    json_output: bool = False
    json_sort_keys: bool = False
    tty_preview: bool = False
    tty_config_field: str | None = None
    progress: bool = False
    compression_kind: Literal["none", "grib", "netcdf"] = "none"


SUBCOMMAND_SPECS: dict[str, SubcommandSpec] = {
    "ls": SubcommandSpec(json_output=True, tty_preview=True, tty_config_field="ls_max_messages"),
    "dump": SubcommandSpec(json_output=True, tty_preview=True, tty_config_field="dump_max_messages"),
    "copy": SubcommandSpec(json_output=True, progress=True, compression_kind="grib"),
    "filter": SubcommandSpec(json_output=True, progress=True, compression_kind="grib"),
    "compare": SubcommandSpec(json_output=True, progress=True),
    "repack": SubcommandSpec(json_output=True, progress=True, compression_kind="grib"),
    "nearest": SubcommandSpec(json_output=True, tty_preview=True, tty_config_field="nearest_max_messages"),
    "count": SubcommandSpec(json_output=True),
    "set": SubcommandSpec(json_output=True, progress=True, compression_kind="grib"),
    "get-data": SubcommandSpec(json_output=True, tty_preview=True, tty_config_field="get_data_max_messages"),
    "stats": SubcommandSpec(
        json_output=True, tty_preview=True, tty_config_field="stats_max_messages", progress=True
    ),
    "to-netcdf": SubcommandSpec(json_output=True, progress=True, compression_kind="netcdf"),
    "from-netcdf": SubcommandSpec(json_output=True, progress=True, compression_kind="grib"),
    "validate": SubcommandSpec(json_output=True, progress=True),
    "catalog build": SubcommandSpec(json_output=True, progress=True),
    "catalog update": SubcommandSpec(json_output=True, progress=True),
    "catalog ls": SubcommandSpec(json_output=True, tty_preview=True, tty_config_field="catalog_ls_max_rows"),
    "catalog query": SubcommandSpec(
        json_output=True, tty_preview=True, tty_config_field="catalog_query_max_rows"
    ),
    "info": SubcommandSpec(json_output=True),
    "doctor": SubcommandSpec(json_output=True, json_sort_keys=True),
    "probe-remote": SubcommandSpec(
        json_output=True,
        json_sort_keys=True,
        tty_preview=True,
        tty_config_field="probe_remote_max_messages",
    ),
}


def _is_interactive_stdout(output_path: str | None = None) -> bool:
    if output_path is not None:
        return False
    isatty = getattr(sys.stdout, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except Exception:
        return False


def _resolve_tty_message_limit(
    explicit_limit: int | None,
    *,
    show_all: bool,
    output_path: str | None,
    max_preview: int,
) -> tuple[int | None, int | None]:
    if show_all or explicit_limit is not None or not _is_interactive_stdout(output_path):
        return explicit_limit, None
    return max_preview + 1, max_preview


def _resolve_command_tty_limit(
    command: str,
    explicit_limit: int | None,
    *,
    show_all: bool,
    output_path: str | None,
) -> tuple[int | None, int | None]:
    spec = SUBCOMMAND_SPECS[command]
    if not spec.tty_preview or spec.tty_config_field is None:
        return explicit_limit, None
    max_preview = int(getattr(DEFAULT_TTY_GUARD_CONFIG, spec.tty_config_field))
    return _resolve_tty_message_limit(
        explicit_limit,
        show_all=show_all,
        output_path=output_path,
        max_preview=max_preview,
    )


def _apply_tty_record_cap(
    records: list[dict[str, Any]],
    tty_cap: int | None,
) -> tuple[list[dict[str, Any]], bool]:
    if tty_cap is not None and len(records) > tty_cap:
        return records[:tty_cap], True
    return records, False


def _emit_tty_hint(message: str) -> None:
    sys.stderr.write(message if message.endswith("\n") else message + "\n")


def _emit_tty_preview_hint(
    tty_cap: int | None,
    *,
    unit: str = "messages",
    limit_flag: str = "-n/--limit <N>",
) -> None:
    if tty_cap is None:
        return
    _emit_tty_hint(
        f"gribx: interactive TTY preview capped at {tty_cap} {unit}; "
        f"pass {limit_flag} or --all (or pipe output) to view all."
    )


def _format_json(
    payload: Any,
    args: argparse.Namespace,
    *,
    sort_keys: bool = False,
) -> str:
    return json.dumps(
        payload,
        indent=2 if getattr(args, "pretty", False) else None,
        sort_keys=sort_keys,
    )


class _CliProgressReporter:
    """Lightweight stderr progress reporter matching Rust ProgressReporter semantics."""

    def __init__(
        self,
        label: str,
        mode: bool | Literal["auto", "tty", "line", "off"],
        *,
        total: int | None = None,
        target_name: str | None = None,
    ) -> None:
        self._label = label
        self._total = total
        self._target = Path(target_name).name if target_name else None
        self._start = time.monotonic()
        self._last_draw: float | None = None
        self._pid = os.getpid()
        self._finished = False

        env_raw = os.environ.get("GRIBX_PROGRESS", "").strip().lower()
        effective_req: str
        if mode is False or mode == "off" or env_raw in ("off", "0", "false", "no", "none"):
            effective_req = "off"
        elif env_raw in ("tty", "line"):
            effective_req = env_raw
        elif mode is True or mode == "auto":
            effective_req = "auto"
        else:
            effective_req = str(mode)

        if effective_req == "off":
            self._mode = "off"
            self._finished = True
        elif effective_req == "tty":
            self._mode = "tty"
        elif effective_req == "line":
            self._mode = "line"
        else:
            isatty = getattr(sys.stderr, "isatty", None)
            is_tty = bool(isatty()) if callable(isatty) else False
            term_dumb = os.environ.get("TERM", "").strip().lower() == "dumb"
            self._mode = "tty" if (is_tty and not term_dumb) else "line"

    def _format(self, done_count: int, *, done: bool) -> str:
        bar_width = 24
        if self._total is not None:
            if self._total == 0:
                frac = 1.0 if done else 0.0
            else:
                frac = max(0.0, min(1.0, done_count / self._total))
            filled = min(bar_width, round(frac * bar_width))
            count_part = f"{done_count}/{self._total} msg ({frac * 100.0:.1f}%)"
        else:
            filled = bar_width
            count_part = f"{done_count} msg"
        bar = "#" * filled + "-" * (bar_width - filled)
        elapsed = time.monotonic() - self._start
        eta_part = "ETA=done" if done else f"elapsed={int(elapsed // 60):02d}:{int(elapsed % 60):02d}"
        body = f"{self._label:<5}  [{bar}] {count_part} | {eta_part}"
        if self._mode == "line":
            prefix = f"[pid={self._pid}] "
            if self._target:
                prefix += f"{self._target} "
            return f"{prefix}{body}\n"
        target_prefix = f"{self._target} " if self._target else "  "
        suffix = "\n" if done else ""
        return f"\r\x1b[2K{target_prefix}{body}{suffix}"

    def update(self, done_count: int) -> None:
        if self._mode == "off" or self._finished:
            return
        now = time.monotonic()
        throttle = 0.1 if self._mode == "tty" else 2.0
        if self._last_draw is not None and (now - self._last_draw) < throttle:
            return
        self._last_draw = now
        sys.stderr.write(self._format(done_count, done=False))
        sys.stderr.flush()

    def finish(self, done_count: int) -> None:
        if self._mode == "off" or self._finished:
            return
        self._finished = True
        sys.stderr.write(self._format(done_count, done=True))
        sys.stderr.flush()


def _install_sigpipe_handler() -> None:
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)


def _silence_broken_stdout() -> None:
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, sys.stdout.fileno())
        finally:
            os.close(devnull_fd)
    except Exception:
        try:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        except Exception:
            pass


def _write_line(line: str) -> None:
    sys.stdout.write(line + "\n")


@contextmanager
def _atomic_open_binary(path: str | os.PathLike[str]) -> Iterator[Any]:
    target = Path(path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            yield fh
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_write_text(path: str | os.PathLike[str], text: str) -> int:
    data = text.encode("utf-8")
    with _atomic_open_binary(path) as fh:
        fh.write(data)
    return len(data)


def _emit_output(text: str, output_path: str | None = None) -> None:
    if output_path is not None:
        _atomic_write_text(output_path, text if text.endswith("\n") else text + "\n")
    else:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _format_where_literal(val: str, cast: str | None = None) -> str:
    raw = val.strip()
    if cast == "s":
        unquoted = raw[1:-1] if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"') else raw
        return json.dumps(unquoted)
    if cast == "i":
        return str(int(raw))
    if cast == "d":
        return repr(float(raw))
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        return raw
    low = raw.lower()
    if low in ("true", "false"):
        return low
    if _INT_RE.match(raw) or _FLOAT_RE.match(raw):
        return raw
    return json.dumps(raw)


def _normalize_where_clauses(clauses: Sequence[str] | None) -> list[str] | None:
    if not clauses:
        return None
    out: list[str] = []
    for clause in clauses:
        text = clause.strip()
        if not text:
            continue
        if any(op in text for op in ("==", "!=", "<=", ">=", "<", ">", "&&", "||", " is ", "defined(")):
            out.append(text)
            continue
        if "=" not in text:
            out.append(text)
            continue
        for item in _split_top_level_commas(text):
            if "=" not in item:
                out.append(item)
                continue
            key_part, val_part = item.split("=", 1)
            key_part = key_part.strip()
            val_part = val_part.strip()
            cast: str | None = None
            if ":" in key_part:
                k_base, k_cast = key_part.rsplit(":", 1)
                if k_cast in ("i", "d", "s"):
                    key_part = k_base.strip()
                    cast = k_cast
            if cast is None and ("/" in val_part or key_part in ("date", "levelist", "levtype", "param")):
                out.append(f"{key_part}={val_part}")
            elif (
                "/" in val_part
                and "/to/" not in val_part.lower()
                and not (len(val_part) >= 2 and val_part[0] == val_part[-1] and val_part[0] in ("'", '"'))
            ):
                alts = [
                    f"{key_part} == {_format_where_literal(v, cast)}"
                    for v in val_part.split("/")
                    if v.strip()
                ]
                out.append("(" + " || ".join(alts) + ")" if alts else "false")
            else:
                out.append(f"{key_part} == {_format_where_literal(val_part, cast)}")
    return out or None


def _parse_typed_value(raw_val: str, cast: str | None = None) -> Any:
    val = raw_val.strip()
    if cast == "s":
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            return val[1:-1]
        return val
    if cast == "i":
        return int(val)
    if cast == "d":
        return float(val)
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    low = val.lower()
    if low in ("none", "null"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    return val


def _parse_set_key_overrides(set_args: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in set_args:
        for item in _split_top_level_commas(raw):
            if "=" not in item:
                raise ValueError(f"set argument must be 'key=value', got {item!r}")
            key_part, val_part = item.split("=", 1)
            key = key_part.strip()
            cast: str | None = None
            if ":" in key:
                k_base, k_cast = key.rsplit(":", 1)
                if k_cast in ("i", "d", "s"):
                    key = k_base.strip()
                    cast = k_cast
            if not key:
                raise ValueError(f"empty key in set argument {item!r}")
            overrides[key] = _parse_typed_value(val_part, cast)
    return overrides


def _format_cell(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _cmd_ls(args: argparse.Namespace) -> int:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else _DEFAULT_LS_KEYS
    query_limit, tty_cap = _resolve_command_tty_limit(
        "ls",
        args.limit,
        show_all=args.all,
        output_path=None,
    )
    records = inspect_grib(
        args.path,
        where=_normalize_where_clauses(args.where),
        limit=query_limit,
        include_keys=keys if args.keys else None,
        skip_corrupted=args.skip_corrupted,
    )
    records, truncated = _apply_tty_record_cap(records, tty_cap)
    if args.json:
        _write_line(_format_json(records, args))
        if truncated:
            _emit_tty_preview_hint(tty_cap)
        return 0

    if not records:
        return 0

    widths = {k: len(k) for k in keys}
    rows: list[list[str]] = []
    for rec in records:
        row = [_format_cell(rec.get(k)) for k in keys]
        for k, cell in zip(keys, row):
            if len(cell) > widths[k]:
                widths[k] = len(cell)
        rows.append(row)

    header = "  ".join(k.ljust(widths[k]) for k in keys)
    _write_line(header)
    _write_line("-" * len(header))
    for row in rows:
        _write_line("  ".join(cell.ljust(widths[k]) for k, cell in zip(keys, row)))
    if truncated:
        _emit_tty_preview_hint(tty_cap)
    return 0


def _cmd_dump(args: argparse.Namespace) -> int:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else None
    query_limit, tty_cap = _resolve_command_tty_limit(
        "dump",
        args.limit,
        show_all=args.all,
        output_path=None,
    )
    records = inspect_grib(
        args.path,
        where=_normalize_where_clauses(args.where),
        limit=query_limit,
        include_keys=keys,
        skip_corrupted=args.skip_corrupted,
    )
    records, truncated = _apply_tty_record_cap(records, tty_cap)
    if args.values:
        import numpy as np

        idx = GribIndex.open(args.path, skip_corrupted=args.skip_corrupted)
        for rec in records:
            msg_idx = int(rec["msg_index"])
            arr = idx.decode_one(msg_idx, dtype="float64", apply_alternative_row_scan=True)
            finite = arr[np.isfinite(arr)]
            rec["values_stats"] = {
                "count": int(arr.size),
                "finite": int(finite.size),
                "nan_count": int(arr.size - finite.size),
                "min": float(np.min(finite)) if finite.size else None,
                "max": float(np.max(finite)) if finite.size else None,
                "mean": float(np.mean(finite)) if finite.size else None,
            }

    if args.json:
        _write_line(_format_json(records, args))
        if truncated:
            _emit_tty_preview_hint(tty_cap)
        return 0

    for i, rec in enumerate(records):
        if i > 0:
            _write_line("")
        _write_line(f"=== Message {rec.get('msg_index', i)} ===")
        for k, v in rec.items():
            _write_line(f"  {k}: {v}")
    if truncated:
        _emit_tty_preview_hint(tty_cap)
    return 0


def _cmd_copy(args: argparse.Namespace) -> int:
    if args.output is not None:
        inputs = args.paths
        output = args.output
    else:
        if len(args.paths) < 2:
            raise ValueError("copy requires <input...> <output> or -o/--output")
        inputs = args.paths[:-1]
        output = args.paths[-1]

    rep = filter_grib(
        inputs,
        where=_normalize_where_clauses(args.where),
        set_keys=args.set or None,
        output=output,
        packing=args.packing,
        bits_per_value=args.bits_per_value,
        decimal_scale_factor=args.decimal_scale,
        edition=args.edition,
        append=args.append,
        workers=args.workers,
        compression=args.compression,
        compression_level=args.compression_level,
        progress=_resolve_cli_progress(args),
    )
    if args.json:
        _write_line(_format_json(rep, args))
    elif not args.quiet:
        _write_line(
            f"Copied {rep['written_messages']}/{rep['total_messages']} messages "
            f"({rep['bytes_written']} bytes) -> {', '.join(rep['output_files'])}"
        )
    return 0


_NON_RULE_SUFFIXES = (
    ".grib",
    ".grib1",
    ".grib2",
    ".grb",
    ".grb1",
    ".grb2",
    ".gz",
    ".zst",
    ".zstd",
    ".zip",
    ".tar",
    ".bz2",
    ".xz",
    ".tgz",
)


def _looks_like_text_rule_file(path: str) -> bool:
    if path.lower().endswith(_NON_RULE_SUFFIXES):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    if not head:
        return False
    if head.startswith(
        (
            b"GRIB",
            b"\x1f\x8b",
            b"PK\x03\x04",
            b"PK\x05\x06",
            b"PK\x01\x02",
            b"\x28\xb5\x2f\xfd",
            b"BZh",
            b"\xfd7zXZ\x00",
        )
    ):
        return False
    if len(head) >= 4 and (int.from_bytes(head[:4], "little") & 0xFFFF_FFF0) == 0x184D_2A50:
        return False
    if len(head) >= 263 and head[257:262] == b"ustar":
        return False
    if b"\x00" in head:
        return False
    if b"GRIB" in head[:512]:
        return False
    try:
        head.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _cmd_filter(args: argparse.Namespace) -> int:
    rules_path = args.rules
    inputs = list(args.inputs)
    if (
        rules_path is None
        and args.rule_text is None
        and not args.where
        and args.output is None
        and len(inputs) >= 2
        and _looks_like_text_rule_file(inputs[0])
    ):
        rules_path = inputs[0]
        inputs = inputs[1:]

    rep = filter_grib(
        inputs,
        rules=args.rule_text,
        rule_file=rules_path,
        where=_normalize_where_clauses(args.where),
        set_keys=args.set or None,
        output=args.output,
        packing=args.packing,
        bits_per_value=args.bits_per_value,
        decimal_scale_factor=args.decimal_scale,
        edition=args.edition,
        append=args.append,
        workers=args.workers,
        compression=args.compression,
        compression_level=args.compression_level,
        progress=_resolve_cli_progress(args),
    )
    for line in rep.get("printed", []):
        _write_line(line)
    if args.json:
        _write_line(_format_json(rep, args))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    rep = compare_grib(
        args.file_a,
        args.file_b,
        atol=args.atol,
        rtol=args.rtol,
        header_only=args.header_only,
        limit=args.limit,
        check_metadata=not args.no_metadata,
        check_packing=args.check_packing,
        workers=args.workers,
        progress=_resolve_cli_progress(args),
    )
    if args.json:
        _write_line(_format_json(rep, args))
    else:
        status = "EQUAL" if rep["is_equal"] else "DIFFERENT"
        _write_line(
            f"{status}: left={rep['left_count']} right={rep['right_count']} "
            f"matched={rep['matched_count']}/{rep['compared_count']} "
            f"max_abs={rep['global_max_abs']:.6g} rmse={rep['global_rmse']:.6g}"
        )
        for dm in rep["differing_messages"]:
            _write_line(
                f"  msg[{dm['msg_index']}] {dm['shortName']} level={dm['level']} "
                f"max_abs={dm['max_abs']:.6g} val_diff={dm['value_mismatches']} "
                f"meta_diff={dm['metadata_diffs']}"
            )
    return 0 if rep["is_equal"] else 1


def _cmd_repack(args: argparse.Namespace) -> int:
    rep = repack_grib(
        args.input_path,
        args.output_path,
        packing=args.packing,
        bits_per_value=args.bits_per_value,
        decimal_scale_factor=args.decimal_scale,
        edition=args.edition,
        set_keys=args.set or None,
        workers=args.workers,
        compression=args.compression,
        compression_level=args.compression_level,
        progress=_resolve_cli_progress(args),
    )
    if args.json:
        _write_line(_format_json(rep, args))
    elif not args.quiet:
        _write_line(
            f"Repacked {rep['written_messages']} messages ({rep['bytes_written']} bytes) -> {args.output_path}"
        )
    return 0


def _cmd_nearest(args: argparse.Namespace) -> int:
    from .nearest import _resolve_lsm

    where_clauses = _normalize_where_clauses(args.where)
    idx = GribIndex.open(args.path, skip_corrupted=args.skip_corrupted)
    tty_cap: int | None = None
    truncated = False
    if args.index is not None:
        if args.index < 0 or args.index >= len(idx):
            raise IndexError(f"message index {args.index} out of range (len={len(idx)})")
        meta = idx.meta_one(args.index)
        records = [
            {
                "msg_index": args.index,
                "shortName": meta.get("shortName"),
                "typeOfLevel": meta.get("typeOfLevel"),
                "level": meta.get("level"),
                "dataDate": meta.get("dataDate"),
                "dataTime": meta.get("dataTime"),
                "step": meta.get("step"),
                "gridType": meta.get("gridType"),
            }
        ]
    else:
        query_limit, tty_cap = _resolve_command_tty_limit(
            "nearest",
            args.limit,
            show_all=args.all,
            output_path=args.output,
        )
        records = inspect_grib(
            args.path,
            where=where_clauses,
            limit=query_limit,
            include_keys=[
                "msg_index",
                "shortName",
                "typeOfLevel",
                "level",
                "dataDate",
                "dataTime",
                "step",
                "gridType",
            ],
            skip_corrupted=args.skip_corrupted,
        )
        records, truncated = _apply_tty_record_cap(records, tty_cap)

    if args.lsm_self:
        resolved_lsm: Any = True
    elif args.lsm is not None:
        resolved_lsm = _resolve_lsm(
            args.lsm,
            lsm_index=0,
            prefer_local=False,
            definitions_path=None,
            skip_corrupted=args.skip_corrupted,
        )
    else:
        resolved_lsm = None

    results: list[dict[str, Any]] = []
    for rec in records:
        msg_idx = int(rec["msg_index"])
        pts, stats = idx.nearest_points_with_stats(
            args.lat,
            args.lon,
            k=args.k,
            index=msg_idx,
            lsm=resolved_lsm,
        )
        results.append(
            {
                "msg_index": msg_idx,
                "shortName": rec.get("shortName"),
                "typeOfLevel": rec.get("typeOfLevel"),
                "level": rec.get("level"),
                "dataDate": rec.get("dataDate"),
                "dataTime": rec.get("dataTime"),
                "step": rec.get("step"),
                "gridType": rec.get("gridType"),
                "query": {"lat": args.lat, "lon": args.lon, "k": args.k},
                "points": pts,
                "decode_stats": stats,
            }
        )

    if args.json:
        _emit_output(_format_json(results, args), args.output)
        if truncated:
            _emit_tty_preview_hint(tty_cap)
        return 0

    lines: list[str] = []
    for item in results:
        lines.append(
            f"# msg[{item['msg_index']}] {item.get('shortName', '-')} "
            f"level={item.get('level', '-')} ({item.get('gridType', '-')})"
        )
        lines.append("index       lat        lon             value  distance_km  bearing_deg")
        for pt in item["points"]:
            val_str = f"{pt['value']:.6g}" if pt["value"] == pt["value"] else "NaN"
            lines.append(
                f"{pt['index']:<9d}  {pt['lat']:>8.4f}  {pt['lon']:>9.4f}  "
                f"{val_str:>16s}  {pt['distance_km']:>11.3f}  {pt['bearing_deg']:>11.2f}"
            )
    _emit_output("\n".join(lines), args.output)
    if truncated:
        _emit_tty_preview_hint(tty_cap)
    return 0


def _cmd_count(args: argparse.Namespace) -> int:
    where_clauses = _normalize_where_clauses(args.where)
    file_counts: list[dict[str, Any]] = []
    total = 0
    for path in args.paths:
        recs = inspect_grib(
            path,
            where=where_clauses,
            include_keys=["msg_index"],
            skip_corrupted=args.skip_corrupted,
        )
        c = len(recs)
        total += c
        file_counts.append({"path": path, "count": c})

    if args.json:
        payload = {"count": total, "files": file_counts}
        _emit_output(_format_json(payload, args), args.output)
    else:
        _emit_output(str(total), args.output)
    return 0


def _cmd_set(args: argparse.Namespace) -> int:
    if args.output is not None:
        if len(args.paths) != 1:
            raise ValueError("set with -o/--output expects a single <input> path")
        input_path = args.paths[0]
        output_path = args.output
    else:
        if len(args.paths) != 2:
            raise ValueError("set requires <input> <output> or <input> -o/--output <output>")
        input_path, output_path = args.paths

    if not args.set:
        raise ValueError("set requires at least one -s/--set key=value override")

    raw_overrides = _parse_set_key_overrides(args.set)
    packing = args.packing
    bpv = args.bits_per_value
    dec_scale = args.decimal_scale

    if "packingType" in raw_overrides:
        pt = raw_overrides.pop("packingType")
        if packing is None and pt is not None:
            packing = str(pt)
    if "bitsPerValue" in raw_overrides:
        bpv_v = raw_overrides.pop("bitsPerValue")
        if bpv is None and bpv_v is not None:
            bpv = int(bpv_v)
    if "decimalScaleFactor" in raw_overrides:
        dec_v = raw_overrides.pop("decimalScaleFactor")
        if dec_scale is None and dec_v is not None:
            dec_scale = int(dec_v)

    key_overrides = raw_overrides or None
    where_clauses = _normalize_where_clauses(args.where)
    idx = GribIndex.open(input_path, skip_corrupted=args.skip_corrupted)

    if where_clauses is not None:
        matched_recs = inspect_grib(
            input_path,
            where=where_clauses,
            include_keys=["msg_index"],
            skip_corrupted=args.skip_corrupted,
        )
        matched_set = {int(r["msg_index"]) for r in matched_recs}
    else:
        matched_set = set(range(len(idx)))

    from .writer import GribWriter

    target = Path(output_path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)

    modified_count = 0
    written_count = 0
    bytes_written = 0
    with GribWriter(
        target,
        atomic=True,
        compression=args.compression,
        compression_level=args.compression_level,
        progress=_resolve_cli_progress(args),
    ) as writer:
        for msg_idx in range(len(idx)):
            if msg_idx not in matched_set:
                if args.strict:
                    continue
                raw_msg = _extract_single_grib2_submessage(
                    idx.raw_message_bytes(msg_idx),
                    idx.sub_index(msg_idx),
                )
                writer.write_message(raw_msg)
                bytes_written += len(raw_msg)
                written_count += 1
                continue

            raw = idx.raw_message_bytes(msg_idx)
            meta = idx.meta_one(msg_idx)
            edition = int(meta["edition"])
            vals = idx.decode_one(msg_idx, dtype="float64", apply_alternative_row_scan=False)
            if edition == 2:
                encoded = encode_grib2_message(
                    vals,
                    template=raw,
                    packing=packing,
                    bits_per_value=bpv,
                    decimal_scale_factor=dec_scale,
                    sub_index=idx.sub_index(msg_idx),
                    key_overrides=key_overrides,
                )
            elif edition == 1:
                encoded = encode_grib1_message(
                    vals,
                    template=raw,
                    packing=packing,
                    bits_per_value=bpv,
                    decimal_scale_factor=dec_scale,
                    key_overrides=key_overrides,
                )
            else:
                raise ValueError(f"unsupported GRIB edition {edition}")
            writer.write_message(encoded)
            bytes_written += len(encoded)
            modified_count += 1
            written_count += 1
    report = {
        "total_messages": len(idx),
        "modified_messages": modified_count,
        "written_messages": written_count,
        "bytes_written": bytes_written,
        "output_file": str(output_path),
    }
    if args.json:
        _write_line(_format_json(report, args))
    elif not args.quiet:
        _write_line(
            f"Updated {modified_count}/{written_count} messages ({bytes_written} bytes) -> {output_path}"
        )
    return 0


def _flatten_grid_coords(gcoords: dict[str, Any], j_consec: bool = False) -> tuple[Any, Any]:
    import numpy as np

    kind = gcoords["kind"]
    if kind == "regular_1d":
        lats_1d = np.asarray(gcoords["latitudes"], dtype=np.float64)
        lons_1d = np.asarray(gcoords["longitudes"], dtype=np.float64)
        nj = int(lats_1d.size)
        ni = int(lons_1d.size)
        if j_consec:
            lats = np.tile(lats_1d, ni)
            lons = np.repeat(lons_1d, nj)
        else:
            lats = np.repeat(lats_1d, ni)
            lons = np.tile(lons_1d, nj)
        return lats, lons
    if "latitudes" in gcoords and "longitudes" in gcoords:
        return (
            np.asarray(gcoords["latitudes"], dtype=np.float64).ravel(),
            np.asarray(gcoords["longitudes"], dtype=np.float64).ravel(),
        )
    raise ValueError(f"get-data does not support grid kind {kind!r}")


def _cmd_get_data(args: argparse.Namespace) -> int:
    where_clauses = _normalize_where_clauses(args.where)
    query_limit, tty_msg_cap = _resolve_command_tty_limit(
        "get-data",
        args.limit,
        show_all=args.all,
        output_path=args.output,
    )
    tty_pt_cap = (
        None
        if (args.all or args.point_limit is not None or not _is_interactive_stdout(args.output))
        else DEFAULT_TTY_GUARD_CONFIG.get_data_max_points
    )
    records = inspect_grib(
        args.path,
        where=where_clauses,
        limit=query_limit,
        include_keys=["msg_index", "shortName", "typeOfLevel", "level", "dataDate", "dataTime", "step"],
        skip_corrupted=args.skip_corrupted,
    )
    records, msg_truncated = _apply_tty_record_cap(records, tty_msg_cap)
    idx = GribIndex.open(args.path, skip_corrupted=args.skip_corrupted)

    json_msgs: list[dict[str, Any]] = []
    text_lines: list[str] = []
    fmt_spec = f".{args.precision}g"
    pts_truncated = False

    for rec in records:
        msg_idx = int(rec["msg_index"])
        gcoords = idx.grid_coordinates(msg_idx)
        spec = idx.grid_spec(msg_idx)
        j_consec = bool(spec.get("scanning", {}).get("j_points_are_consecutive", False))
        lats, lons = _flatten_grid_coords(gcoords, j_consec=j_consec)
        vals = idx.decode_one(msg_idx, dtype="float64", apply_alternative_row_scan=True).ravel()

        raw_n_pts = min(int(lats.size), int(lons.size), int(vals.size))
        if args.point_limit is not None:
            n_pts = min(raw_n_pts, max(0, int(args.point_limit)))
        elif tty_pt_cap is not None and raw_n_pts > tty_pt_cap:
            n_pts = tty_pt_cap
            pts_truncated = True
        else:
            n_pts = raw_n_pts

        lats_list = lats[:n_pts].tolist()
        lons_list = lons[:n_pts].tolist()
        vals_list = vals[:n_pts].tolist()

        if args.json:
            pts_list: list[dict[str, float | None]] = []
            for la, lo, v in zip(lats_list, lons_list, vals_list):
                is_nan = math.isnan(v)
                if args.skip_missing and is_nan:
                    continue
                pts_list.append(
                    {
                        "lat": la,
                        "lon": lo,
                        "value": None if is_nan else v,
                    }
                )
            json_msgs.append(
                {
                    "msg_index": msg_idx,
                    "shortName": rec.get("shortName"),
                    "typeOfLevel": rec.get("typeOfLevel"),
                    "level": rec.get("level"),
                    "dataDate": rec.get("dataDate"),
                    "dataTime": rec.get("dataTime"),
                    "step": rec.get("step"),
                    "points": pts_list,
                }
            )
        else:
            text_lines.append(
                f"# msg[{msg_idx}] {rec.get('shortName', '-')} level={rec.get('level', '-')} n={n_pts}"
            )
            text_lines.append("Latitude    Longitude    Value")
            for la, lo, v in zip(lats_list, lons_list, vals_list):
                is_nan = math.isnan(v)
                if args.skip_missing and is_nan:
                    continue
                v_str = "NaN" if is_nan else format(v, fmt_spec)
                text_lines.append(f"{la:9.4f}  {lo:10.4f}  {v_str}")

    if args.json:
        _emit_output(_format_json(json_msgs, args), args.output)
    else:
        _emit_output("\n".join(text_lines), args.output)
    if msg_truncated or pts_truncated:
        _emit_tty_hint(
            "gribx: interactive TTY preview capped "
            f"(max_messages={DEFAULT_TTY_GUARD_CONFIG.get_data_max_messages}, "
            f"max_points={DEFAULT_TTY_GUARD_CONFIG.get_data_max_points}); "
            "pass -n/--limit <N>, --point-limit <N>, or --all (or pipe/redirect output) to view all."
        )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    import numpy as np

    where_clauses = _normalize_where_clauses(args.where)
    query_limit, tty_cap = _resolve_command_tty_limit(
        "stats",
        args.limit,
        show_all=args.all,
        output_path=args.output,
    )
    records = inspect_grib(
        args.path,
        where=where_clauses,
        limit=query_limit,
        include_keys=["msg_index", "shortName", "typeOfLevel", "level", "dataDate", "dataTime", "step"],
        skip_corrupted=args.skip_corrupted,
    )
    records, truncated = _apply_tty_record_cap(records, tty_cap)
    idx = GribIndex.open(args.path, skip_corrupted=args.skip_corrupted)
    progress = _CliProgressReporter(
        "STATS",
        _resolve_cli_progress(args),
        total=len(records),
        target_name=args.path,
    )

    stats_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records, start=1):
        msg_idx = int(rec["msg_index"])
        arr = idx.decode_one(msg_idx, dtype="float64", apply_alternative_row_scan=True)
        finite = arr[np.isfinite(arr)]
        n_total = int(arr.size)
        n_finite = int(finite.size)
        stats_rows.append(
            {
                "msg_index": msg_idx,
                "shortName": rec.get("shortName"),
                "typeOfLevel": rec.get("typeOfLevel"),
                "level": rec.get("level"),
                "dataDate": rec.get("dataDate"),
                "dataTime": rec.get("dataTime"),
                "step": rec.get("step"),
                "count": n_total,
                "finite_count": n_finite,
                "nan_count": n_total - n_finite,
                "min": float(np.min(finite)) if n_finite else None,
                "max": float(np.max(finite)) if n_finite else None,
                "mean": float(np.mean(finite)) if n_finite else None,
                "std": float(np.std(finite)) if n_finite else None,
            }
        )
        progress.update(i)
    progress.finish(len(stats_rows))

    if args.json:
        _emit_output(_format_json(stats_rows, args), args.output)
        if truncated:
            _emit_tty_preview_hint(tty_cap)
        return 0

    if not stats_rows:
        if args.output is not None:
            _emit_output("", args.output)
        return 0

    cols = ["msg_index", "shortName", "level", "count", "nan_count", "min", "max", "mean", "std"]
    str_rows: list[list[str]] = []
    widths = {c: len(c) for c in cols}
    for r in stats_rows:
        row: list[str] = []
        for c in cols:
            v = r[c]
            if v is None:
                s = "-"
            elif isinstance(v, float):
                s = f"{v:.6g}"
            else:
                s = str(v)
            row.append(s)
            if len(s) > widths[c]:
                widths[c] = len(s)
        str_rows.append(row)

    header = "  ".join(c.ljust(widths[c]) for c in cols)
    lines = [header, "-" * len(header)]
    for row in str_rows:
        lines.append("  ".join(cell.ljust(widths[c]) for c, cell in zip(cols, row)))
    _emit_output("\n".join(lines), args.output)
    if truncated:
        _emit_tty_preview_hint(tty_cap)
    return 0


_NETCDF_ENGINES: tuple[tuple[str, str], ...] = (
    ("netcdfrust", "netcdf-rust"),
    ("netCDF4", "netcdf4"),
    ("h5netcdf", "h5netcdf"),
    ("scipy", "scipy"),
)
_NETCDF_ENGINE_CHOICES: tuple[str, ...] = tuple(eng for _, eng in _NETCDF_ENGINES)


def _pick_netcdf_engine(requested: str | None, *, command: str = "to-netcdf") -> str:
    if requested is not None:
        return requested
    for mod_name, eng_name in _NETCDF_ENGINES:
        if importlib.util.find_spec(mod_name) is not None:
            return eng_name
    raise RuntimeError(
        f"{command} requires a NetCDF backend (install 'netcdf-rust', 'netCDF4', 'h5netcdf', or 'scipy')"
    )


_SIMPLE_FBK_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SIMPLE_FBK_QUOTED_RE = re.compile(r"""^(?:"[^"\\]*"|'[^'\\]*')$""")
_SIMPLE_FBK_BARE_RE = re.compile(r"^[A-Za-z0-9_.\-+/:]+$")
_SIMPLE_FBK_KEYWORDS = frozenset({"and", "or", "not", "in", "is"})


def _try_extract_simple_fbk(clauses: Sequence[str] | None) -> dict[str, Any] | None:
    if not clauses:
        return {}
    fbk: dict[str, Any] = {}
    for c in clauses:
        if "==" not in c:
            return None
        left, right = c.split("==", 1)
        key = left.strip()
        val_raw = right.strip()
        if not key or key in fbk or not _SIMPLE_FBK_KEY_RE.match(key):
            return None
        if _SIMPLE_FBK_QUOTED_RE.match(val_raw):
            pass
        elif _SIMPLE_FBK_BARE_RE.match(val_raw) and val_raw.lower() not in _SIMPLE_FBK_KEYWORDS:
            pass
        else:
            return None
        fbk[key] = _parse_typed_value(val_raw)
    return fbk


def _resolve_netcdf_compression(args: argparse.Namespace) -> tuple[str, int | None]:
    raw = getattr(args, "compression", "auto")
    level: int | None = getattr(args, "compression_level", None)
    if raw is None:
        codec = "auto"
    else:
        text = str(raw).strip().lower()
        if text in ("auto", "none", "zlib"):
            codec = text
        elif _INT_RE.match(text):
            legacy_level = int(text)
            if legacy_level < 0 or legacy_level > 9:
                raise ValueError(f"--compression integer level must be in [0, 9], got {legacy_level}")
            sys.stderr.write(
                "gribx: warning: passing an integer to --compression is deprecated; "
                f"use --compression zlib --compression-level {legacy_level} instead.\n"
            )
            if level is not None and level != legacy_level:
                raise ValueError(
                    f"conflicting legacy --compression {legacy_level} and --compression-level {level}"
                )
            codec = "zlib"
            level = legacy_level
        else:
            raise ValueError(
                f"invalid --compression value {raw!r} for to-netcdf; expected 'auto', 'none', or 'zlib'"
            )
    if level is not None and (level < 0 or level > 9):
        raise ValueError(f"--compression-level must be in [0, 9], got {level}")
    if codec == "none":
        if level is not None:
            raise ValueError("--compression-level cannot be used with --compression none")
        return "none", None
    if codec == "zlib":
        return "zlib", 4 if level is None else level
    if level is not None:
        return "zlib", level
    return "auto", None


def _prepare_netcdf_rust_dataset(ds: Any, xr: Any) -> Any:
    """Attach CF ``coordinates`` attrs so non-dimension coords round-trip via netcdf-rust."""
    encode_coords = getattr(getattr(xr, "conventions", None), "encode_dataset_coordinates", None)
    if encode_coords is None:
        return ds
    encoded_vars, encoded_attrs = encode_coords(ds)
    ds_out = ds.copy(deep=False)
    for name in ds_out.data_vars:
        if "coordinates" not in ds_out[name].attrs:
            coords_attr = encoded_vars[name].attrs.get("coordinates")
            if coords_attr:
                ds_out[name] = ds_out[name].assign_attrs(coordinates=coords_attr)
    if "coordinates" not in ds_out.attrs and "coordinates" in encoded_attrs:
        ds_out.attrs = {**ds_out.attrs, "coordinates": encoded_attrs["coordinates"]}
    return ds_out


def _cmd_to_netcdf(args: argparse.Namespace) -> int:
    if args.output is not None:
        output_path = args.output
    elif args.output_path is not None:
        output_path = args.output_path
    else:
        raise ValueError("to-netcdf requires <output> or -o/--output")

    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("to-netcdf requires xarray to be installed") from exc

    engine = _pick_netcdf_engine(args.engine, command="to-netcdf")
    comp_codec, comp_level = _resolve_netcdf_compression(args)
    where_clauses = _normalize_where_clauses(args.where)
    simple_fbk = _try_extract_simple_fbk(where_clauses)
    progress_mode = _resolve_cli_progress(args)

    target = Path(output_path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", suffix=".nc", dir=str(parent))
    os.close(fd)

    tmp_grib_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if simple_fbk is not None:
            ds = xr.open_dataset(
                args.input_path,
                engine="gribx",
                backend_kwargs={"filter_by_keys": simple_fbk} if simple_fbk else None,
            )
        else:
            tmp_grib_dir = tempfile.TemporaryDirectory(prefix="gribx_nc_", ignore_cleanup_errors=True)
            filtered_grib = os.path.join(tmp_grib_dir.name, "filtered.grib2")
            rep = filter_grib(args.input_path, where=where_clauses, output=filtered_grib)
            if rep["written_messages"] == 0:
                raise ValueError("no GRIB messages matched -w filter")
            ds = xr.open_dataset(filtered_grib, engine="gribx")

        try:
            var_names = [str(v) for v in ds.data_vars]
            progress = _CliProgressReporter(
                "NETCDF",
                progress_mode,
                total=len(var_names),
                target_name=str(target),
            )
            progress.update(0)
            encoding: dict[str, dict[str, Any]] | None = None
            if (
                comp_codec == "zlib"
                and comp_level is not None
                and engine in ("netcdf-rust", "netcdf4", "h5netcdf")
            ):
                encoding = {str(v): {"zlib": True, "complevel": int(comp_level)} for v in ds.data_vars}
            if engine == "netcdf-rust":
                try:
                    import netcdfrust
                except ImportError as exc:
                    raise RuntimeError(
                        "to-netcdf with --engine netcdf-rust requires 'netcdf-rust' to be installed"
                    ) from exc
                netcdfrust.to_netcdf(
                    _prepare_netcdf_rust_dataset(ds, xr),
                    tmp_name,
                    encoding=encoding,
                    atomic=False,
                )
            else:
                ds.to_netcdf(tmp_name, engine=cast(Any, engine), encoding=encoding)
            progress.finish(len(var_names))
        finally:
            ds.close()
            del ds
            if tmp_grib_dir is not None:
                gc.collect()

        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        if tmp_grib_dir is not None:
            tmp_grib_dir.cleanup()

    bytes_written = target.stat().st_size
    report = {
        "input_path": str(args.input_path),
        "output_path": str(target),
        "engine": engine,
        "variables": var_names,
        "bytes_written": bytes_written,
    }
    if args.json:
        _write_line(_format_json(report, args))
    elif not args.quiet:
        _write_line(
            f"Converted {args.input_path} -> {target} ({bytes_written} bytes, engine={engine}, vars={len(var_names)})"
        )
    return 0


def _collect_nc_var_names(nc_obj: Any, variables: Sequence[str] | None) -> list[str]:
    if variables is not None:
        return list(variables)
    if hasattr(nc_obj, "subtree"):
        names: list[str] = []
        seen: set[str] = set()
        for node in nc_obj.subtree:
            local_ds = node.to_dataset(inherit=False)
            for v in local_ds.data_vars:
                sv = str(v)
                if sv not in seen:
                    seen.add(sv)
                    names.append(sv)
        return names
    return [str(v) for v in nc_obj.data_vars]


def _cmd_from_netcdf(args: argparse.Namespace) -> int:
    if args.output is not None:
        output_path = args.output
    elif args.output_path is not None:
        output_path = args.output_path
    else:
        raise ValueError("from-netcdf requires <output> or -o/--output")

    try:
        import xarray as xr
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("from-netcdf requires xarray to be installed") from exc

    from .writer import to_grib

    engine = _pick_netcdf_engine(args.engine, command="from-netcdf")
    target = Path(output_path)
    parent = target.parent if str(target.parent) else Path(".")
    parent.mkdir(parents=True, exist_ok=True)

    variables: list[str] | None = None
    if args.var:
        variables = []
        for raw_v in args.var:
            for item in _split_top_level_commas(raw_v):
                tok = item.strip()
                if tok:
                    variables.append(tok)

    grib_keys = _parse_set_key_overrides(args.set) if args.set else None

    dt_cls = getattr(xr, "DataTree", None)
    nc_obj: Any
    if dt_cls is not None and engine != "scipy":
        try:
            nc_obj = xr.open_datatree(args.input_path, engine=cast(Any, engine), decode_coords="all")
        except Exception:
            nc_obj = xr.open_dataset(args.input_path, engine=cast(Any, engine), decode_coords="all")
    else:
        nc_obj = xr.open_dataset(args.input_path, engine=cast(Any, engine), decode_coords="all")

    try:
        var_names = _collect_nc_var_names(nc_obj, variables)
        write_kwargs: dict[str, Any] = {
            "no_warn": bool(args.no_warn or args.quiet or args.json),
            "grib_keys": grib_keys,
            "template": args.template,
            "variables": variables,
            "compression": args.compression,
            "compression_level": args.compression_level,
            "progress": _resolve_cli_progress(args),
        }
        if args.packing is not None:
            write_kwargs["packing"] = args.packing
        if args.bits_per_value is not None:
            write_kwargs["bits_per_value"] = args.bits_per_value
        if args.decimal_scale is not None:
            write_kwargs["decimal_scale_factor"] = args.decimal_scale
        if args.edition is not None:
            write_kwargs["edition"] = args.edition
        to_grib(nc_obj, target, **write_kwargs)
    finally:
        nc_obj.close()

    bytes_written = target.stat().st_size
    report = {
        "input_path": str(args.input_path),
        "output_path": str(target),
        "engine": engine,
        "variables": var_names,
        "bytes_written": bytes_written,
    }
    if args.json:
        _write_line(_format_json(report, args))
    elif not args.quiet:
        _write_line(
            f"Converted {args.input_path} -> {target} ({bytes_written} bytes, engine={engine}, vars={len(var_names)})"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    target = args.paths[0] if len(args.paths) == 1 else args.paths
    result = check_grib(
        target,
        strict=args.strict,
        workers=args.workers,
        progress=_resolve_cli_progress(args),
    )
    reports = result if isinstance(result, list) else [result]
    all_valid = all(bool(r["valid"]) for r in reports)
    if args.json:
        _write_line(_format_json(result, args))
    else:
        for rep in reports:
            status = "VALID" if rep["valid"] else "INVALID"
            _write_line(
                f"{status}: {rep['file']} (messages={rep['message_count']}, issues={len(rep['issues'])})"
            )
            for iss in rep["issues"]:
                _write_line(
                    f"  msg={iss['message_index']} offset={iss['offset']} "
                    f"sec={iss['section']} [{iss['code']}] {iss['detail']}"
                )
    return 0 if all_valid else 1


_DEFAULT_CATALOG_LS_KEYS = [
    "file_path",
    "msg_index",
    "dataDate",
    "dataTime",
    "shortName",
    "typeOfLevel",
    "level",
    "step",
    "gridType",
]


def _format_table(records: Sequence[dict[str, Any]], keys: Sequence[str]) -> str:
    if not records:
        return ""
    widths = {k: len(k) for k in keys}
    rows: list[list[str]] = []
    for rec in records:
        row = [_format_cell(rec.get(k)) for k in keys]
        for k, cell in zip(keys, row):
            if len(cell) > widths[k]:
                widths[k] = len(cell)
        rows.append(row)
    header = "  ".join(k.ljust(widths[k]) for k in keys)
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[k]) for k, cell in zip(keys, row)))
    return "\n".join(lines)


def _cmd_catalog_build(args: argparse.Namespace) -> int:
    from .catalog import GribCatalog

    inputs: Any = args.paths[0] if len(args.paths) == 1 else args.paths
    with GribCatalog.build(
        inputs,
        db_path=args.db,
        recursive=not args.no_recursive,
        pattern=args.pattern,
        include_jump_info=args.jump_info,
        prefer_local=args.prefer_local,
        skip_corrupted=args.skip_corrupted,
        progress=_resolve_cli_progress(args),
    ) as cat:
        stats = cat.stats()
    if args.json:
        _write_line(_format_json(stats, args))
    elif not args.quiet:
        _write_line(
            f"Built catalog {stats['db_path']} "
            f"(files={stats['total_files']}, messages={stats['total_messages']}, "
            f"jump_info={stats['jump_info_count']})"
        )
    return 0


def _cmd_catalog_update(args: argparse.Namespace) -> int:
    from .catalog import GribCatalog

    inputs: Any = None
    if args.paths:
        inputs = args.paths[0] if len(args.paths) == 1 else args.paths
    with GribCatalog(args.db, readonly=False) as cat:
        report = cat.update(
            inputs,
            recursive=not args.no_recursive,
            pattern=args.pattern,
            include_jump_info=True if args.jump_info else None,
            prune=not args.no_prune,
            prefer_local=args.prefer_local,
            skip_corrupted=args.skip_corrupted,
            progress=_resolve_cli_progress(args),
        )
        report["db_path"] = cat.db_path
    if args.json:
        _write_line(_format_json(report, args))
    elif not args.quiet:
        _write_line(
            f"Updated catalog {report['db_path']} "
            f"(scanned={report['scanned']}, skipped={report['skipped']}, "
            f"pruned={report['pruned']}, total_messages={report['total_messages']})"
        )
    return 0


def _cmd_catalog_ls(args: argparse.Namespace) -> int:
    from .catalog import GribCatalog

    query_limit, tty_cap = _resolve_command_tty_limit(
        "catalog ls",
        args.limit,
        show_all=args.all,
        output_path=args.output,
    )
    with GribCatalog(args.db, readonly=True) as cat:
        if args.files:
            records = cat.files()
            if query_limit is not None:
                records = records[: max(0, int(query_limit))]
            keys = (
                [k.strip() for k in args.keys.split(",") if k.strip()]
                if args.keys
                else ["file_path", "message_count", "file_size", "mtime_ns"]
            )
            unit = "files"
        else:
            where = args.where if args.where else None
            records = cat.query_rows(where=where, limit=query_limit)
            keys = (
                [k.strip() for k in args.keys.split(",") if k.strip()]
                if args.keys
                else _DEFAULT_CATALOG_LS_KEYS
            )
            unit = "rows"

    records, truncated = _apply_tty_record_cap(records, tty_cap)
    if args.json:
        _emit_output(_format_json(records, args), args.output)
        if truncated:
            _emit_tty_preview_hint(tty_cap, unit=unit)
        return 0

    table = _format_table(records, keys)
    if table:
        _emit_output(table, args.output)
    elif args.output is not None:
        _emit_output("", args.output)
    if truncated:
        _emit_tty_preview_hint(tty_cap, unit=unit)
    return 0


def _cmd_catalog_query(args: argparse.Namespace) -> int:
    from .catalog import GribCatalog

    where = args.where if args.where else None
    with GribCatalog(args.db, readonly=True) as cat:
        if args.count:
            matched = cat.count(where=where)
            if args.json:
                _emit_output(_format_json({"count": matched}, args), args.output)
            else:
                _emit_output(str(matched), args.output)
            return 0

        if (
            args.output is not None
            and not args.json
            and Path(args.output).suffix.lower()
            in (
                ".grib",
                ".grib2",
                ".grb",
                ".grb2",
            )
        ):
            fl = cat.query(where=where, order_by=args.order_by, limit=args.limit)
            fl.to_grib(args.output)
            if not args.quiet:
                _write_line(f"Wrote {len(fl)} matched message(s) to {args.output}")
            return 0

        query_limit, tty_cap = _resolve_command_tty_limit(
            "catalog query",
            args.limit,
            show_all=args.all,
            output_path=args.output,
        )
        records = cat.query_rows(where=where, order_by=args.order_by, limit=query_limit)
        keys = (
            [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else _DEFAULT_CATALOG_LS_KEYS
        )

    records, truncated = _apply_tty_record_cap(records, tty_cap)
    if args.json:
        _emit_output(_format_json(records, args), args.output)
        if truncated:
            _emit_tty_preview_hint(tty_cap, unit="rows")
        return 0

    table = _format_table(records, keys)
    if table:
        _emit_output(table, args.output)
    elif args.output is not None:
        _emit_output("", args.output)
    if truncated:
        _emit_tty_preview_hint(tty_cap, unit="rows")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from .info import format_info_summary, info_grib

    summary = info_grib(
        args.path,
        where=_normalize_where_clauses(args.where),
        prefer_local=args.prefer_local,
        definitions_path=args.definitions_path,
        skip_corrupted=args.skip_corrupted,
    )
    if args.json:
        _emit_output(_format_json(summary, args), args.output)
    else:
        _emit_output(format_info_summary(summary), args.output)
    return 0


def _format_mib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "none"
    return f"{num_bytes / (1024 * 1024):.1f} MiB ({num_bytes} B)"


def _collect_doctor_report(target_path: str | None = None) -> dict[str, Any]:
    from . import __version__, _gribx_rs, registry_info
    from .planner import (
        current_resource_budget,
        plan_io_budget,
        probe_storage_medium,
        probe_system_memory,
    )

    probe_target = target_path if target_path is not None else os.getcwd()
    mem = probe_system_memory()
    storage = probe_storage_medium(probe_target)
    plan = plan_io_budget(mem_info_override=mem, path=probe_target)
    reg = registry_info()
    budget = current_resource_budget()
    eccodes_spec = importlib.util.find_spec("eccodes")

    return {
        "gribx_version": __version__,
        "extension_version": getattr(_gribx_rs, "__version__", __version__),
        "python_version": platform.python_version(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "sys_platform": sys.platform,
        },
        "zero_c_guarantee": {
            "pure_rust": True,
            "c_library_dependencies": [],
            "eccodes_runtime_required": False,
            "optional_eccodes_python_detected": eccodes_spec is not None,
        },
        "registry": reg,
        "memory": mem,
        "storage_medium": storage,
        "planner": {
            "num_workers": plan["num_workers"],
            "rayon_threads_per_worker": plan["rayon_threads_per_worker"],
            "per_worker_budget_bytes": plan["per_worker_budget_bytes"],
            "budget_bytes": plan["budget_bytes"],
            "wavefront_bytes": plan["wavefront_bytes"],
            "decode_wave_rows": plan["decode_wave_rows"],
            "remote_window": plan["remote_window"],
            "extraction_batch_size": plan["extraction_batch_size"],
            "low_ram_clamped": plan["low_ram_clamped"],
            "ultra_low_ram_clamped": plan["ultra_low_ram_clamped"],
            "oversubscribed": plan["oversubscribed"],
            "storage_filesystem_kind": plan["storage_filesystem_kind"],
            "storage_medium": plan["storage_medium"],
            "storage_read_strategy": plan["storage_read_strategy"],
            "storage_io_cap": plan["storage_io_cap"],
            "env_recommendations": plan["env_recommendations"],
            "warnings": plan["warnings"],
        },
        "active_resource_budget": budget,
    }


def _format_doctor_report(rep: dict[str, Any]) -> str:
    mem = rep["memory"]
    storage = rep["storage_medium"]
    reg = rep["registry"]
    plan = rep["planner"]
    plat = rep["platform"]
    zero_c = rep["zero_c_guarantee"]
    lines = [
        f"gribx doctor v{rep['gribx_version']} (ext={rep['extension_version']}, python={rep['python_version']})",
        f"  Platform        : {plat['system']} {plat['release']} ({plat['machine']}, {plat['sys_platform']})",
        "  Zero-C Guarantee: pure_rust=true, c_library_dependencies=[], eccodes_runtime_required=false "
        f"(optional eccodes-python={'found' if zero_c['optional_eccodes_python_detected'] else 'not installed'})",
        f"  Registry        : ecCodes v{reg['eccodes_version']}, inflate={reg['inflate_ms']:.2f} ms, "
        f"keys={reg['key_count']}, predicates={reg['unique_predicates']}, tables={reg['code_table_count']}",
        f"  Memory ({mem['probe_source']}): total={_format_mib(mem['total_bytes'])}, "
        f"available={_format_mib(mem['available_bytes'])}, rss={_format_mib(mem['process_rss_bytes'])}",
        f"  CPU Topology    : logical={mem['logical_cpus']}, alloc={mem['allocation_cpus']}, "
        f"physical={mem['physical_cpus']}, numa_nodes={mem['numa_nodes']}",
        f"  Storage Medium  : path={storage['path']}",
        f"    fs={storage['filesystem_kind']}, medium={storage['medium']}, policy={storage['policy']}, "
        f"read_strategy={storage['read_strategy']}, mmap_allowed={storage['mmap_allowed']}, "
        f"seq_buf={_format_mib(storage['sequential_read_buffer_bytes'])} ({storage['probe_source']})",
        f"  Planner Budget  : workers={plan['num_workers']}, rayon_threads={plan['rayon_threads_per_worker']}, "
        f"per_worker={_format_mib(plan['per_worker_budget_bytes'])}, wavefront={_format_mib(plan['wavefront_bytes'])}, "
        f"storage_io_cap={plan['storage_io_cap']}",
    ]
    if plan["warnings"]:
        lines.append("  Warnings:")
        for w in plan["warnings"]:
            lines.append(f"    - {w}")
    return "\n".join(lines)


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = _collect_doctor_report(args.path)
    if args.json:
        _emit_output(_format_json(report, args, sort_keys=True), args.output)
    else:
        _emit_output(_format_doctor_report(report), args.output)
    return 0


def _parse_stride_arg(raw: str | None) -> int | Literal["auto"] | None:
    if raw is None:
        return None
    s = raw.strip()
    if s.lower() == "auto":
        return "auto"
    val = int(s)
    if val <= 0:
        raise ValueError(f"--stride must be a positive integer or 'auto', got {raw!r}")
    return val


def _validate_positive_timeout(value: float, *, name: str, max_value: float) -> float:
    if not math.isfinite(value) or value <= 0.0 or value > max_value:
        raise ValueError(f"{name} must be finite in (0, {max_value}], got {value!r}")
    return float(value)


def _cmd_probe_remote(args: argparse.Namespace) -> int:
    from .remote import probe_remote_index

    parsed = urlsplit(args.url.strip())
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"probe-remote requires a valid http:// or https:// URL, got {args.url!r}")
    connect_timeout = _validate_positive_timeout(
        args.connect_timeout,
        name="--connect-timeout",
        max_value=_MAX_REMOTE_CONNECT_TIMEOUT_S,
    )
    read_timeout = _validate_positive_timeout(
        args.read_timeout,
        name="--read-timeout",
        max_value=_MAX_REMOTE_READ_TIMEOUT_S,
    )
    if args.max_retries < 0 or args.max_retries > _MAX_REMOTE_RETRIES:
        raise ValueError(f"--max-retries must be in [0, {_MAX_REMOTE_RETRIES}], got {args.max_retries}")
    if args.probe_bytes < 64:
        raise ValueError(f"--probe-bytes must be >= 64, got {args.probe_bytes}")
    if args.max_messages < 1:
        raise ValueError(f"--max-messages must be >= 1, got {args.max_messages}")
    if args.max_concurrency is not None and args.max_concurrency < 1:
        raise ValueError(f"--max-concurrency must be >= 1, got {args.max_concurrency}")

    stride = _parse_stride_arg(args.stride)
    entries = probe_remote_index(
        args.url.strip(),
        stride_bytes=stride,
        probe_bytes=args.probe_bytes,
        max_probe_messages=args.max_messages,
        connect_timeout=connect_timeout,
        read_timeout=read_timeout,
        max_retries=args.max_retries,
        allow_env_proxy=args.allow_env_proxy,
        prefer_local=args.prefer_local,
        definitions_path=args.definitions_path,
        max_concurrency=args.max_concurrency,
    )

    if args.json:
        payload = {
            "url": args.url.strip(),
            "count": len(entries),
            "entries": entries,
        }
        _emit_output(_format_json(payload, args, sort_keys=True), args.output)
        return 0

    tty_cap = (
        None
        if (args.all or not _is_interactive_stdout(args.output))
        else DEFAULT_TTY_GUARD_CONFIG.probe_remote_max_messages
    )
    shown, truncated = _apply_tty_record_cap(entries, tty_cap)
    keys = ["msg_index", "offset", "length", "short_name", "type_of_level", "level", "date", "time", "step"]
    table = _format_table(shown, keys)
    header = f"Remote GRIB probe: {args.url.strip()} ({len(entries)} message(s))"
    text = f"{header}\n{table}" if table else header
    _emit_output(text, args.output)
    if truncated:
        _emit_tty_preview_hint(tty_cap, limit_flag="-n/--max-messages <N>")
    return 0


def _apply_subcommand_spec(subparser: argparse.ArgumentParser, name: str) -> None:
    """Attach standard capability flags declared in :data:`SUBCOMMAND_SPECS`."""
    spec = SUBCOMMAND_SPECS[name]
    if spec.tty_preview:
        subparser.add_argument(
            "--all",
            action="store_true",
            help="Disable interactive TTY preview truncation.",
        )
    if spec.compression_kind == "grib":
        subparser.add_argument(
            "--compression",
            choices=["auto", "none", "gzip", "zstd"],
            default="auto",
            help="Output compression format (default: auto, inferred from .gz/.zst extension).",
        )
        subparser.add_argument(
            "--compression-level",
            type=int,
            default=None,
            help="Compression level (gzip: 0-9, zstd: 1-22).",
        )
    elif spec.compression_kind == "netcdf":
        subparser.add_argument(
            "--compression",
            default="auto",
            metavar="{auto,none,zlib}",
            help="NetCDF compression codec (auto, none, zlib; integer 0-9 is deprecated).",
        )
        subparser.add_argument(
            "--compression-level",
            type=int,
            default=None,
            help="NetCDF zlib compression level (0-9).",
        )
    if spec.progress:
        subparser.add_argument(
            "--progress",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Show progress bar on stderr.",
        )
        subparser.add_argument(
            "--progress-mode",
            choices=["auto", "tty", "line", "off"],
            default=None,
            help="Progress bar rendering mode (auto, tty, line, or off).",
        )
    if spec.json_output:
        subparser.add_argument("--json", action="store_true", help="Emit JSON output.")
        subparser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")


def _resolve_cli_progress(args: argparse.Namespace) -> bool | Literal["auto", "tty", "line", "off"]:
    if getattr(args, "progress", None) is False or getattr(args, "progress_mode", None) == "off":
        return False
    mode = getattr(args, "progress_mode", None)
    if mode is not None:
        m = str(mode)
        if m == "auto":
            return "auto"
        if m == "tty":
            return "tty"
        if m == "line":
            return "line"
        if m == "off":
            return "off"
        raise ValueError(f"unsupported progress mode {mode!r}")
    if getattr(args, "progress", None) is True:
        return "auto"
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gribx",
        description="Pure-Rust GRIB1/GRIB2 inspection, filtering, repacking, nearest-point, and comparison CLI.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ls
    p_ls = sub.add_parser("ls", help="List GRIB message headers.")
    p_ls.add_argument("path", help="Input GRIB file path.")
    p_ls.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_ls.add_argument("-p", "--keys", default=None, help="Comma-separated header keys.")
    p_ls.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to list.")
    p_ls.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    _apply_subcommand_spec(p_ls, "ls")
    p_ls.set_defaults(func=_cmd_ls)

    # dump
    p_dump = sub.add_parser("dump", help="Dump detailed GRIB message metadata.")
    p_dump.add_argument("path", help="Input GRIB file path.")
    p_dump.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_dump.add_argument("-p", "--keys", default=None, help="Comma-separated header keys.")
    p_dump.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to dump.")
    p_dump.add_argument("--values", action="store_true", help="Include decoded value summary stats.")
    p_dump.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    _apply_subcommand_spec(p_dump, "dump")
    p_dump.set_defaults(func=_cmd_dump)

    # copy
    p_copy = sub.add_parser("copy", help="Copy or subset GRIB messages.")
    p_copy.add_argument("paths", nargs="+", help="Input GRIB file(s) followed by output path.")
    p_copy.add_argument("-o", "--output", default=None, help="Explicit output file/template.")
    p_copy.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_copy.add_argument("-s", "--set", action="append", default=[], help="Key mutation key=value.")
    p_copy.add_argument("--packing", default=None, help="Target packingType.")
    p_copy.add_argument("--bits-per-value", type=int, default=None, help="Target bitsPerValue.")
    p_copy.add_argument("--decimal-scale", type=int, default=None, help="Target decimalScaleFactor.")
    p_copy.add_argument("--edition", type=int, choices=[1, 2], default=None, help="GRIB edition filter.")
    p_copy.add_argument("--append", action="store_true", help="Append to output file.")
    p_copy.add_argument("--workers", type=int, default=None, help="Worker thread count.")
    p_copy.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_copy, "copy")
    p_copy.set_defaults(func=_cmd_copy)

    # filter
    p_filter = sub.add_parser("filter", help="Run ecCodes-style grib_filter rules or where clauses.")
    p_filter.add_argument(
        "inputs", nargs="+", help="Input GRIB file(s) (or rule_file followed by GRIB files)."
    )
    p_filter.add_argument("-r", "--rules", default=None, help="Path to filter rules file.")
    p_filter.add_argument("-e", "--rule-text", default=None, help="Inline filter rules text.")
    p_filter.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_filter.add_argument("-s", "--set", action="append", default=[], help="Key mutation key=value.")
    p_filter.add_argument("-o", "--output", default=None, help="Output file or [key] path template.")
    p_filter.add_argument("--packing", default=None, help="Target packingType.")
    p_filter.add_argument("--bits-per-value", type=int, default=None, help="Target bitsPerValue.")
    p_filter.add_argument("--decimal-scale", type=int, default=None, help="Target decimalScaleFactor.")
    p_filter.add_argument("--edition", type=int, choices=[1, 2], default=None, help="GRIB edition filter.")
    p_filter.add_argument("--append", action="store_true", help="Append to output file.")
    p_filter.add_argument("--workers", type=int, default=None, help="Worker thread count.")
    _apply_subcommand_spec(p_filter, "filter")
    p_filter.set_defaults(func=_cmd_filter)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare headers and values between two GRIB files.")
    p_cmp.add_argument("file_a", help="Left GRIB file path.")
    p_cmp.add_argument("file_b", help="Right GRIB file path.")
    p_cmp.add_argument("--atol", type=float, default=0.0, help="Absolute tolerance.")
    p_cmp.add_argument("--rtol", type=float, default=0.0, help="Relative tolerance.")
    p_cmp.add_argument("--header-only", action="store_true", help="Skip data value comparison.")
    p_cmp.add_argument("--check-packing", action="store_true", help="Compare packingType/bitsPerValue.")
    p_cmp.add_argument("--no-metadata", action="store_true", help="Skip header metadata comparison.")
    p_cmp.add_argument("-n", "--limit", type=int, default=None, help="Maximum diffs to report.")
    p_cmp.add_argument("--workers", type=int, default=None, help="Worker thread count.")
    _apply_subcommand_spec(p_cmp, "compare")
    p_cmp.set_defaults(func=_cmd_compare)

    # repack
    p_repack = sub.add_parser("repack", help="Repack a GRIB file to target packing or bit depth.")
    p_repack.add_argument("input_path", help="Input GRIB file path.")
    p_repack.add_argument("output_path", help="Output GRIB file path.")
    p_repack.add_argument("--packing", default=None, help="Target packingType (default: grid_ccsds).")
    p_repack.add_argument("--bits-per-value", type=int, default=None, help="Target bitsPerValue.")
    p_repack.add_argument("--decimal-scale", type=int, default=None, help="Target decimalScaleFactor.")
    p_repack.add_argument("--edition", type=int, choices=[1, 2], default=None, help="Require GRIB edition.")
    p_repack.add_argument("-s", "--set", action="append", default=[], help="Key mutation key=value.")
    p_repack.add_argument("--workers", type=int, default=None, help="Worker thread count.")
    p_repack.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_repack, "repack")
    p_repack.set_defaults(func=_cmd_repack)

    # nearest
    p_near = sub.add_parser(
        "nearest",
        help="Find k nearest grid points to (lat, lon) using partial-range decoding.",
    )
    p_near.add_argument("path", help="Input GRIB file path.")
    p_near.add_argument("--lat", type=float, required=True, help="Query latitude in degrees.")
    p_near.add_argument("--lon", type=float, required=True, help="Query longitude in degrees.")
    p_near.add_argument("-k", "--npoints", dest="k", type=int, default=1, help="Number of nearest points.")
    p_near.add_argument("--lsm", default=None, help="Optional land-sea mask GRIB file path.")
    p_near.add_argument("--lsm-self", action="store_true", help="Treat target field (>= 0.5) as LSM.")
    p_near.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_near.add_argument("--index", type=int, default=None, help="Explicit 0-based message index.")
    p_near.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to query.")
    p_near.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_near.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_near, "nearest")
    p_near.set_defaults(func=_cmd_nearest)

    # count
    p_count = sub.add_parser("count", help="Count matching GRIB messages.")
    p_count.add_argument("paths", nargs="+", help="Input GRIB file path(s).")
    p_count.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_count.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_count.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_count, "count")
    p_count.set_defaults(func=_cmd_count)

    # set
    p_set = sub.add_parser("set", help="Set GRIB header/template keys via key_overrides.")
    p_set.add_argument("paths", nargs="+", help="Input GRIB path (and output path if -o is omitted).")
    p_set.add_argument("-o", "--output", default=None, help="Output GRIB file path (written atomically).")
    p_set.add_argument("-s", "--set", action="append", default=[], help="Key override key=value.")
    p_set.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_set.add_argument("-S", "--strict", action="store_true", help="Only write messages matching -w.")
    p_set.add_argument("--packing", default=None, help="Target packingType.")
    p_set.add_argument("--bits-per-value", type=int, default=None, help="Target bitsPerValue.")
    p_set.add_argument("--decimal-scale", type=int, default=None, help="Target decimalScaleFactor.")
    p_set.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_set.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_set, "set")
    p_set.set_defaults(func=_cmd_set)

    # get-data
    p_data = sub.add_parser("get-data", help="Print (lat, lon, value) grid points.")
    p_data.add_argument("path", help="Input GRIB file path.")
    p_data.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_data.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to output.")
    p_data.add_argument("--point-limit", type=int, default=None, help="Maximum points per message.")
    p_data.add_argument("--skip-missing", action="store_true", help="Omit missing/NaN grid points.")
    p_data.add_argument("--precision", type=int, default=6, help="Significant digits for value formatting.")
    p_data.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_data.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_data, "get-data")
    p_data.set_defaults(func=_cmd_get_data)

    # stats
    p_stats = sub.add_parser("stats", help="Compute summary statistics per matching message.")
    p_stats.add_argument("path", help="Input GRIB file path.")
    p_stats.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_stats.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to summarize.")
    p_stats.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_stats.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_stats, "stats")
    p_stats.set_defaults(func=_cmd_stats)

    # to-netcdf
    p_nc = sub.add_parser(
        "to-netcdf", help="Convert a GRIB file to NetCDF (requires xarray + NetCDF backend)."
    )
    p_nc.add_argument("input_path", help="Input GRIB file path.")
    p_nc.add_argument("output_path", nargs="?", default=None, help="Output NetCDF file path.")
    p_nc.add_argument(
        "-o", "--output", default=None, help="Explicit output NetCDF path (written atomically)."
    )
    p_nc.add_argument(
        "-w", "--where", action="append", default=[], help="Filter expression (e.g. key=value)."
    )
    p_nc.add_argument("--engine", default=None, choices=list(_NETCDF_ENGINE_CHOICES), help="NetCDF backend.")
    p_nc.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_nc, "to-netcdf")
    p_nc.set_defaults(func=_cmd_to_netcdf)

    # from-netcdf
    p_fnc = sub.add_parser("from-netcdf", help="Convert a NetCDF file (Dataset or DataTree) to GRIB1/GRIB2.")
    p_fnc.add_argument("input_path", help="Input NetCDF file path.")
    p_fnc.add_argument("output_path", nargs="?", default=None, help="Output GRIB file path.")
    p_fnc.add_argument("-o", "--output", default=None, help="Explicit output GRIB path (written atomically).")
    p_fnc.add_argument("--engine", default=None, choices=list(_NETCDF_ENGINE_CHOICES), help="NetCDF backend.")
    p_fnc.add_argument(
        "-v", "--var", action="append", default=[], help="Variable name(s) to encode (repeatable)."
    )
    p_fnc.add_argument(
        "--packing", default=None, help="GRIB packing type (e.g. simple, ccsds, complex, ieee)."
    )
    p_fnc.add_argument("--bits-per-value", type=int, default=None, help="Bits per coded value.")
    p_fnc.add_argument("--decimal-scale", type=int, default=None, help="Decimal scale factor.")
    p_fnc.add_argument(
        "--edition", type=int, default=None, choices=[1, 2], help="Target GRIB edition (1 or 2)."
    )
    p_fnc.add_argument("--template", default=None, help="Optional GRIB template file path.")
    p_fnc.add_argument("-s", "--set", action="append", default=[], help="GRIB key=value metadata override.")
    p_fnc.add_argument("--no-warn", action="store_true", help="Suppress writer fallback warnings.")
    p_fnc.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_fnc, "from-netcdf")
    p_fnc.set_defaults(func=_cmd_from_netcdf)

    # validate
    p_val = sub.add_parser(
        "validate",
        help="Validate GRIB1/GRIB2 structure and optional Section 7 decode.",
    )
    p_val.add_argument(
        "paths",
        nargs="+",
        help="Input GRIB file(s), directories, or glob patterns.",
    )
    p_val.add_argument(
        "--strict",
        action="store_true",
        help="Also verify Section 7 payload decode.",
    )
    p_val.add_argument("--workers", type=int, default=None, help="Worker thread count.")
    _apply_subcommand_spec(p_val, "validate")
    p_val.set_defaults(func=_cmd_validate)

    # catalog
    p_cat = sub.add_parser(
        "catalog",
        help="Build, update, list, and query opt-in SQLite GRIB catalogs.",
    )
    cat_sub = p_cat.add_subparsers(dest="catalog_command", required=True)

    p_cat_build = cat_sub.add_parser("build", help="Build a persistent SQLite GRIB catalog.")
    p_cat_build.add_argument("paths", nargs="+", help="GRIB files, directories, or glob patterns.")
    p_cat_build.add_argument("-d", "--db", default=None, help="Output catalog SQLite path.")
    p_cat_build.add_argument("--no-recursive", action="store_true", help="Do not recurse subdirectories.")
    p_cat_build.add_argument("--pattern", default=None, help="Filename glob pattern filter (e.g. '*.grib2').")
    p_cat_build.add_argument(
        "--jump-info", action="store_true", help="Persist serialized JumpInfo for CCSDS/Complex fields."
    )
    p_cat_build.add_argument("--prefer-local", action="store_true", help="Prefer local ecCodes concepts.")
    p_cat_build.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_cat_build.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_cat_build, "catalog build")
    p_cat_build.set_defaults(func=_cmd_catalog_build)

    p_cat_upd = cat_sub.add_parser("update", help="Incrementally update an existing GRIB catalog.")
    p_cat_upd.add_argument("db", help="Catalog SQLite database path.")
    p_cat_upd.add_argument("paths", nargs="*", help="Optional override paths (defaults to stored roots).")
    p_cat_upd.add_argument("--no-recursive", action="store_true", help="Do not recurse subdirectories.")
    p_cat_upd.add_argument("--pattern", default=None, help="Filename glob pattern filter.")
    p_cat_upd.add_argument(
        "--jump-info", action="store_true", help="Persist serialized JumpInfo for CCSDS/Complex fields."
    )
    p_cat_upd.add_argument("--no-prune", action="store_true", help="Keep deleted files in catalog.")
    p_cat_upd.add_argument("--prefer-local", action="store_true", help="Prefer local ecCodes concepts.")
    p_cat_upd.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_cat_upd.add_argument("-q", "--quiet", action="store_true", help="Suppress summary line.")
    _apply_subcommand_spec(p_cat_upd, "catalog update")
    p_cat_upd.set_defaults(func=_cmd_catalog_update)

    p_cat_ls = cat_sub.add_parser("ls", help="List indexed entries or files in a catalog.")
    p_cat_ls.add_argument("db", help="Catalog SQLite database path.")
    p_cat_ls.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_cat_ls.add_argument("-p", "--keys", default=None, help="Comma-separated columns to print.")
    p_cat_ls.add_argument("-n", "--limit", type=int, default=None, help="Maximum rows to list.")
    p_cat_ls.add_argument("--files", action="store_true", help="List indexed files instead of messages.")
    p_cat_ls.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_cat_ls, "catalog ls")
    p_cat_ls.set_defaults(func=_cmd_catalog_ls)

    p_cat_q = cat_sub.add_parser("query", help="Query a catalog via indexed SQL predicate pushdown.")
    p_cat_q.add_argument("db", help="Catalog SQLite database path.")
    p_cat_q.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_cat_q.add_argument("-p", "--keys", default=None, help="Comma-separated columns to print.")
    p_cat_q.add_argument("--order-by", default=None, help="Comma-separated sort columns.")
    p_cat_q.add_argument("-n", "--limit", type=int, default=None, help="Maximum rows to return.")
    p_cat_q.add_argument("--count", action="store_true", help="Print only matched message count.")
    p_cat_q.add_argument(
        "-o", "--output", default=None, help="Output file (.grib2 exports GRIB messages; else text/JSON)."
    )
    p_cat_q.add_argument(
        "-q", "--quiet", action="store_true", help="Suppress summary line when writing GRIB."
    )
    _apply_subcommand_spec(p_cat_q, "catalog query")
    p_cat_q.set_defaults(func=_cmd_catalog_query)

    # info
    p_info = sub.add_parser(
        "info",
        help="Print ncdump -h / cdo sinfon-style summary of a GRIB file or archive.",
    )
    p_info.add_argument("path", help="Input GRIB file or archive path.")
    p_info.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_info.add_argument("--prefer-local", action="store_true", help="Prefer local ecCodes concepts.")
    p_info.add_argument(
        "--definitions-path",
        action="append",
        default=None,
        help="Optional ecCodes definitions overlay directory (repeatable).",
    )
    p_info.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_info.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_info, "info")
    p_info.set_defaults(func=_cmd_info)

    # doctor
    p_doc = sub.add_parser(
        "doctor",
        help="Report runtime memory, storage medium, planner, registry, and zero-C diagnostics.",
    )
    p_doc.add_argument(
        "--path", default=None, help="Target path/directory for storage-medium probing (default: cwd)."
    )
    p_doc.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_doc, "doctor")
    p_doc.set_defaults(func=_cmd_doctor)

    # probe-remote
    p_prem = sub.add_parser(
        "probe-remote",
        help="Probe GRIB message offsets and metadata from an HTTP(S) Range-capable URL.",
    )
    p_prem.add_argument("url", help="Remote HTTP/HTTPS GRIB URL.")
    p_prem.add_argument("--stride", default=None, help="Fixed byte stride or 'auto'.")
    p_prem.add_argument(
        "--probe-bytes", type=int, default=65536, help="Header probe window in bytes (default: 65536)."
    )
    p_prem.add_argument(
        "-n",
        "--limit",
        "--max-messages",
        dest="max_messages",
        type=int,
        default=64,
        help="Maximum messages to probe (default: 64).",
    )
    p_prem.add_argument(
        "--connect-timeout", type=float, default=10.0, help="HTTP connect timeout in seconds (default: 10)."
    )
    p_prem.add_argument(
        "--read-timeout", type=float, default=30.0, help="HTTP read timeout in seconds (default: 30)."
    )
    p_prem.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Bounded retry count on transient HTTP failures (default: 2).",
    )
    p_prem.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Maximum concurrent HTTP Range probes for fixed-stride discovery (default: 8).",
    )
    p_prem.add_argument(
        "--allow-env-proxy",
        action="store_true",
        help="Allow HTTP(S)_PROXY environment variables (default: off).",
    )
    p_prem.add_argument("--prefer-local", action="store_true", help="Prefer local ecCodes concepts.")
    p_prem.add_argument(
        "--definitions-path",
        action="append",
        default=None,
        help="Optional ecCodes definitions overlay directory (repeatable).",
    )
    p_prem.add_argument("-o", "--output", default=None, help="Write output atomically to path.")
    _apply_subcommand_spec(p_prem, "probe-remote")
    p_prem.set_defaults(func=_cmd_probe_remote)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _install_sigpipe_handler()
    parser = build_parser()
    args = parser.parse_args(argv)
    wants_json = bool(getattr(args, "json", False))
    try:
        rc = int(args.func(args))
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0
    except Exception as exc:
        if wants_json:
            payload = {"error": {"type": type(exc).__name__, "message": str(exc)}}
            indent = 2 if getattr(args, "pretty", False) else None
            sys.stderr.write(json.dumps(payload, indent=indent) + "\n")
        else:
            sys.stderr.write(f"gribx: error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
