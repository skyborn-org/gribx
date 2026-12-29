# Contributing to gribx

Thank you for contributing to **gribx** — a pure-Rust GRIB1/GRIB2 decoding core, compiled `ecCodes` registry, and lock-free `xarray` backend.

## Core Engineering Invariants

1. **Zero `libeccodes` compile-time or default runtime linkage**: The compiled extension (`gribx._gribx_rs`) must never link against `libeccodes`, `libopenjp2`, `libaec`, or `libpng`. Keep C-library fallback strictly isolated inside [`src/gribx/fallback.py`](src/gribx/fallback.py) behind `fallback="eccodes"`.
2. **Single-source versioning**: `[workspace.package].version` in [`Cargo.toml`](Cargo.toml) is the single source of truth. All sub-crates in `rust/*/Cargo.toml` must use `version.workspace = true`, and [`pyproject.toml`](pyproject.toml) must keep `dynamic = ["version"]`.
3. **Never silently truncate precision**: For JPEG2000 (`5.40`), keep the Pitfall #6 guard rejecting `bits_per_value > 24` with `PrecisionLimitError` so callers never receive silently truncated outputs.
4. **Zero `.idx` disk sidecars & zero bytecode clutter**: Never write `.idx` files to disk or leave `__pycache__` / `.pyc` / `target/` artifacts in the workspace. Always run Python with `PYTHONDONTWRITEBYTECODE=1` or `python3 -B`.
5. **Privacy & local path hygiene**: Never commit confidential meteorological datasets, personal filesystem paths, or credentials.

## Development Setup (macOS Zero-SSD RAM Disk)

On macOS, [`tools/with_ramdisk.sh`](tools/with_ramdisk.sh) mounts a `3 GiB` APFS RAM disk (`GribxRAM`) with `.metadata_never_index`, exports `CARGO_TARGET_DIR`, `TMPDIR`, and `PYTHONDONTWRITEBYTECODE=1`, and prevents SSD write amplification:

```bash
# Run Rust tests in RAM
./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude gribx-py

# Build a release wheel in RAM and install without leaving bytecode
./tools/with_ramdisk.sh sh -c 'maturin build --release --out "$TMPDIR/wheels" && python3 -B -m pip install --no-deps --force-reinstall --no-cache-dir "$TMPDIR"/wheels/gribx-*.whl'

# Refresh the compiled ecCodes GXRG registry if updating definitions
./tools/with_ramdisk.sh python3 -B tools/update_eccodes_defs.py --tag 2.50.0

# Clean or eject the RAM disk when finished
./tools/with_ramdisk.sh --clean
./tools/with_ramdisk.sh --eject
```

On Linux and Windows, use standard `cargo` and `maturin` commands with `PYTHONDONTWRITEBYTECODE=1`.

## Local Verification Checklist

Before opening a pull request, run all formatting, lint, Rust, and Python verification gates (`tools/fast_verify.py` unifies CI and local checks):

```bash
# 1. Static hygiene gate (Ruff --no-cache, Mypy --cache-dir=/dev/null, guardrails & CPD)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene

# 2. Rust formatting, rustdoc, and Clippy quality gate (use --ramdisk on macOS)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk

# 3. Rust unit tests (via RAM disk on macOS; standard cargo on Linux/Windows)
RUSTFLAGS="-D warnings" ./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude gribx-py

# 4. Python & full oracle parity suites (run on Linux/CI or a remote compute node; avoid raw local macOS pytest)
# PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/test_imports.py tests/test_pure_grib.py
# PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider -v tests/

# 5. Privacy path scan (must return zero matches)
rg -n "/[U]sers/|/[V]olumes/" rust src tests .github README.md ARCHITECTURE.md CONTRIBUTING.md SECURITY.md docs
```

## AI & Coding Agent Policy

AI coding assistants are welcome under active human supervision. You are responsible for reviewing, understanding, and locally verifying every line in your pull request before submission. Unreviewed automated PRs may be closed without review.

## Security

Please **do not** open public issues for security vulnerabilities. Follow [`SECURITY.md`](SECURITY.md) to submit a private report via GitHub Security Advisories.
