"""Pure-Rust-backed ``gribx`` CLI (ls, dump, copy, filter, compare, repack)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Sequence
from typing import Any

from . import GribIndex
from .filter import check_grib, compare_grib, filter_grib, inspect_grib, repack_grib

sys.dont_write_bytecode = True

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


def _format_cell(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _cmd_ls(args: argparse.Namespace) -> int:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else _DEFAULT_LS_KEYS
    records = inspect_grib(
        args.path,
        where=args.where or None,
        limit=args.limit,
        include_keys=keys if args.keys else None,
        skip_corrupted=args.skip_corrupted,
    )
    if args.json:
        _write_line(json.dumps(records, indent=2 if args.pretty else None))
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
    return 0


def _cmd_dump(args: argparse.Namespace) -> int:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else None
    records = inspect_grib(
        args.path,
        where=args.where or None,
        limit=args.limit,
        include_keys=keys,
        skip_corrupted=args.skip_corrupted,
    )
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
        _write_line(json.dumps(records, indent=2))
        return 0

    for i, rec in enumerate(records):
        if i > 0:
            _write_line("")
        _write_line(f"=== Message {rec.get('msg_index', i)} ===")
        for k, v in rec.items():
            _write_line(f"  {k}: {v}")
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
        where=args.where or None,
        set_keys=args.set or None,
        output=output,
        packing=args.packing,
        bits_per_value=args.bits_per_value,
        decimal_scale_factor=args.decimal_scale,
        edition=args.edition,
        append=args.append,
        workers=args.workers,
    )
    if args.json:
        _write_line(json.dumps(rep, indent=2))
    elif not args.quiet:
        _write_line(
            f"Copied {rep['written_messages']}/{rep['total_messages']} messages "
            f"({rep['bytes_written']} bytes) -> {', '.join(rep['output_files'])}"
        )
    return 0


def _looks_like_text_rule_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        return head != b"GRIB"
    except OSError:
        return False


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
        where=args.where or None,
        set_keys=args.set or None,
        output=args.output,
        packing=args.packing,
        bits_per_value=args.bits_per_value,
        decimal_scale_factor=args.decimal_scale,
        edition=args.edition,
        append=args.append,
        workers=args.workers,
    )
    for line in rep.get("printed", []):
        _write_line(line)
    if args.json:
        _write_line(json.dumps(rep, indent=2))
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
    )
    if args.json:
        _write_line(json.dumps(rep, indent=2))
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
    )
    if args.json:
        _write_line(json.dumps(rep, indent=2))
    elif not args.quiet:
        _write_line(
            f"Repacked {rep['written_messages']} messages ({rep['bytes_written']} bytes) -> {args.output_path}"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    target = args.paths[0] if len(args.paths) == 1 else args.paths
    result = check_grib(target, strict=args.strict, workers=args.workers)
    reports = result if isinstance(result, list) else [result]
    all_valid = all(bool(r["valid"]) for r in reports)
    if args.json:
        _write_line(json.dumps(result, indent=2))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gribx",
        description="Pure-Rust GRIB1/GRIB2 inspection, filtering, repacking, and comparison CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ls
    p_ls = sub.add_parser("ls", help="List GRIB message headers.")
    p_ls.add_argument("path", help="Input GRIB file path.")
    p_ls.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_ls.add_argument("-p", "--keys", default=None, help="Comma-separated header keys.")
    p_ls.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to list.")
    p_ls.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_ls.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ls.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    p_ls.set_defaults(func=_cmd_ls)

    # dump
    p_dump = sub.add_parser("dump", help="Dump detailed GRIB message metadata.")
    p_dump.add_argument("path", help="Input GRIB file path.")
    p_dump.add_argument("-w", "--where", action="append", default=[], help="Filter expression.")
    p_dump.add_argument("-p", "--keys", default=None, help="Comma-separated header keys.")
    p_dump.add_argument("-n", "--limit", type=int, default=None, help="Maximum messages to dump.")
    p_dump.add_argument("--values", action="store_true", help="Include decoded value summary stats.")
    p_dump.add_argument("--skip-corrupted", action="store_true", help="Skip corrupted frames.")
    p_dump.add_argument("--json", action="store_true", help="Emit JSON output.")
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
    p_copy.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_copy.set_defaults(func=_cmd_copy)

    # filter
    p_filter = sub.add_parser("filter", help="Run ecCodes-style grib_filter rules or where clauses.")
    p_filter.add_argument("inputs", nargs="+", help="Input GRIB file(s) (or rule_file followed by GRIB files).")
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
    p_filter.add_argument("--json", action="store_true", help="Emit JSON report.")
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
    p_cmp.add_argument("--json", action="store_true", help="Emit JSON report.")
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
    p_repack.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_repack.set_defaults(func=_cmd_repack)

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
    p_val.add_argument("--json", action="store_true", help="Emit JSON diagnostics.")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _install_sigpipe_handler()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = int(args.func(args))
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        _silence_broken_stdout()
        return 0
    except Exception as exc:
        sys.stderr.write(f"gribx: error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
