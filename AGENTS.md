# gribx Agent & Developer Guide (`AGENTS.md`)

**gribx** (`gribx`) is a Pure-Rust WMO GRIB1/GRIB2 decoder, encoder, streaming filter/writer, and zero-lock `xarray` backend for Python (`>= 3.10`), backed by a 4-crate Rust workspace (`rust/`) compiled into a single PyO3 extension (`gribx._gribx_rs`) with **zero** runtime `libeccodes`, `libopenjp2`, `libaec`, or `libpng` C library dependencies and **zero** `.idx` disk sidecar files.

> **§0 Startup Hygiene (PEP 562 Lazy Boundary)**: `import gribx` uses PEP 562 (`__getattr__` / `__dir__` in `src/gribx/__init__.py`) and `from __future__ import annotations` across every module in `src/gribx/`. Importing `gribx` or invoking `info_grib`, `filter_grib`, `repack_grib`, `compare_grib`, `inspect_grib`, `check_grib`, `grid_spec`, `vertical_coords`, or the `gribx` CLI must **never** eagerly import `numpy`, `xarray`, `dask`, `pandas`, `eccodes`, or `cfgrib`. This boundary is enforced in CI by `tools/check_ci_guardrails.py`, Ruff `TID251` (`pyproject.toml`), and `tests/test_typing_and_stubs.py`.

---

## 1. Capability Routing Matrix

Always route tasks to the native `gribx` APIs below instead of shelling out to `eccodes`/`wgrib2`/`cdo`, building `.idx` sidecars, or writing pure-Python decode/packing loops.

| Task | Native `gribx` API | Common Anti-Pattern / Fallback to Avoid |
| :--- | :--- | :--- |
| GRIB1/2 scanning, header probing & batch decode | `GribIndex.open`, `GribIndex.from_bytes`, `GribIndex.from_chunks`, `open_file`, `open_fieldlist`, `FieldList`, `decode_compact`, `decode_masked`, `decode_arrow`, `info_grib`, `grid_spec`, `vertical_coords`, `resolve_metadata` | Do not spawn `grib_ls`/`grib_get` subprocesses, create `.idx` files, or import `eccodes`/`cfgrib` for standard WMO/ECMWF GRIB1/2 files. |
| Filtered reading & metadata pushdown | `open_dataset(..., filter_by_keys=...)`, `open_datasets`, `open_fieldlist(..., filter_by_keys=...)`, `GribCatalog` (`build`, `open`, `update`, `query`, `open_dataset`) | Do not decode all messages into Python and filter in NumPy/xarray; push `filter_by_keys` into Rust (`FilterPredicate`) or SQLite `GribCatalog`. |
| Remote HTTP/S3/GCS & archive range reads | `open_remote`, `open_remote_async`, `open_remote_with_stats`, `probe_remote_index`, `download_remote_grib`, `coalesce_ranges`, `to_virtual_references`; `.zip`/`.tar`/`.gz`/`.zst` via `open_file` / `info_grib` / `filter_grib` | Do not download multi-GB remote GRIB files just to extract a variable, level, or region; use HTTP `Range` coalescing and `GribJump` prefix/range pulls. |
| Polytope & nearest-point spatial extraction | `extract_polygon`, `extract_trajectory`, `extract_points`, `ExtractionIterator`, `nearest_points`, `jump_decode_file` | Do not decode entire global fields on Python loops to pick station points, polygons, or flight trajectories; use `GribJump` partial bit-stream slicing. |
| Streaming & wavefront GRIB1/2 writing | `to_grib`, `encode_grib2`, `canonical_dataset_to_grib`, `GribWriter`, `encode_grib2_message`, `encode_grib1_message`, `bundle_grib2_messages` | Do not assemble massive multi-message `Vec<u8>` buffers in memory before writing; use `GribWriter` / `to_grib` bounded wavefront streaming (`OutputCompression` `.gz`/`.zst`, atomic temp rename). |
| CLI, filtering, repacking, diffing & validation | `gribx` CLI (`info`, `ls`, `dump`, `copy`, `filter`, `compare`, `repack`, `nearest`, `count`, `set`, `get-data`, `stats`, `to-netcdf`, `validate`, `catalog`); Python `filter_grib`, `filter_grib_async`, `repack_grib`, `compare_grib`, `inspect_grib`, `check_grib` | Do not call external `grib_filter` / `grib_copy` / `grib_compare` binaries or write custom Python byte splitters. |
| `xarray` backend & multi-file datasets | `open_dataset(..., engine="gribx")`, `open_datasets`, `open_mfdataset`, `GribxBackendEntrypoint`, `cf_grid_mapping=True`, `chunks="auto"` / `chunks="plan"` | Do not bypass `preferred_chunks` with arbitrary spatial chunk splits (`xarray` chunking along lat/lon splits single GRIB messages and breaks zero-copy `GribJump` slicing). |
| Low-RAM sizing, scoped budgets & host leases | `resource_budget`, `plan_io_budget`, `plan_worker_pool`, `plan_dataset_chunks`, `probe_system_memory`, `adjust_io_wavefront`, `current_resource_budget`, `acquire_host_lease`, `HostLease` | Do not launch `ProcessPoolExecutor(os.cpu_count())` or uncapped Rayon batches on <= 32 GiB hosts or shared HPC nodes; coordinate RSS via `resource_budget` and `plan_worker_pool`. |

---

## 2. Dynamic Resource Planner & Zero-Swap Concurrency Invariants

`gribx` pairs intra-process `rayon` parallelism with OS/cgroup/HPC memory probing (`rust/gribx-core/src/planner.rs`, `src/gribx/planner.py`) so multi-message decoding, encoding, filtering, and remote streaming stay within memory ceilings without swap.

### Planner Recipes

#### Recipe A: Scoped `resource_budget(...)` (Sync, Async, Decorator, or Cross-Library Plan)

`resource_budget` propagates constraints across Python `contextvars` and Rust thread-local storage (`ActiveResourceBudget`) without leaking across concurrent `asyncio` tasks, and accepts either explicit keyword bounds or duck-typed `WorkerPoolPlan` / `StreamRegridPlan` objects/mappings without double-dividing `per_worker_budget_bytes`:

```python
import gribx

with gribx.resource_budget(max_mem_bytes=2 * 1024**3, max_threads=4, max_wavefront_bytes=32 * 1024**2):
    ds = gribx.open_dataset("era5.grib2", chunks="plan")
    gribx.to_grib(ds, "out.grib2", packing="ccsds")
```

#### Recipe B: Sizing I/O Wavefronts & Worker Pools (`plan_io_budget`, `plan_worker_pool`)

```python
from concurrent.futures import ProcessPoolExecutor
import gribx

mem = gribx.probe_system_memory()
io_plan = gribx.plan_io_budget(
    message_count=128,
    points_per_message=721 * 1440,
    itemsize=4,
    compressed_bytes_per_message=1_200_000,
)
pool_plan = gribx.plan_worker_pool(
    task_count=16,
    per_worker_base_bytes=128 * 1024**2,
    extra_private_bytes=64 * 1024**2,
)
# Under <= 32 GiB total RAM, pool_plan["low_ram_clamped"] clamps num_workers = 1
# and emits RAYON_NUM_THREADS / GRIBX_NUM_WORKERS recommendations.
with gribx.resource_budget(pool_plan):
    with ProcessPoolExecutor(max_workers=pool_plan["num_workers"]) as pool:
        ...
```

#### Recipe C: Closed-Loop Wavefront Governor (`adjust_io_wavefront`) & Writer/Iterator Sizing

```python
import gribx

adj = gribx.adjust_io_wavefront(
    current_wave_rows=16,
    current_wavefront_bytes=16 * 1024**2,
    per_message_bytes=4 * 1024**2,
    baseline_rss_bytes=baseline_rss,
    current_rss_bytes=gribx.probe_system_memory()["process_rss_bytes"],
    available_bytes=io_plan["available_bytes"],
    budget_bytes=io_plan["budget_bytes"],
    estimated_working_set_bytes=64 * 1024**2,
)
# adj["action"] is "shrink" (0.5x), "hold", or "coalesce" (2x)
```

- Use `GribWriter.estimate_buffer_bytes(...)` to size streaming write buffers, `ExtractionIterator(..., batch_size="auto")` for bounded polytope streaming, and `open_dataset(..., chunks="plan")` / `plan_dataset_chunks(...)` for GRIB-aligned Dask chunking.

### Planner & Concurrency Implementation Invariants

1. **Static topology caching vs. live probes (`rust/gribx-core/src/planner.rs`)**:
   - Immutable hardware topology (`physical_cpus`, `numa_nodes`) from Linux sysfs (`/sys/devices/system/cpu/cpu*/{online,topology/*}`, `/sys/devices/system/node`) is cached once via `OnceLock` in `probe_linux_topology`.
   - `probe_system_memory_impl` computes `allocation_cpus = probe_allocation_parallelism()` **once** and derives `logical_cpus` via `effective_parallelism_with_alloc(allocation_cpus)` to avoid double-probing scheduler environment variables.
   - **Never** cache live memory (`MemAvailable`, macOS VM stats, Windows memory), process RSS (`VmRSS` / `probe_process_rss_bytes()`), cgroup usage (`memory.current`), or environment variables (`RAYON_NUM_THREADS`, `GRIBX_*`, `SKYBORN_*`, `FULLPOS_*`, scheduler env vars). Every probe must observe live pressure.
2. **Mandatory scoped thread cap & GIL detachment (`run_with_thread_cap` / `ffi.rs`)**:
   - Every multi-message decode, write/encode, filter/repack, remote fetch, catalog scan, and `xarray` parallel path in `gribx-core` **must** execute under `crate::planner::scoped_thread_cap()` / `run_with_thread_cap` / `run_with_scoped_threads`.
   - In `rust/gribx-py`, **never** call raw `py.detach(` outside `rust/gribx-py/src/ffi.rs` (enforced by `clippy.toml` `disallowed-methods` and `tools/check_ci_guardrails.py`). Always use `crate::ffi::detach_scoped` (for Rayon-parallel work) or `crate::ffi::detach_serial` (for serial OS/I/O work).
3. **Closed-loop dynamic wavefronts (`adjust_io_wavefront`)**:
   - Decode batch paths (`run_decode_wavefronts` + `adjust_next_decode_wave` in `rust/gribx-core/src/decode/mod.rs`) and auto-planned write paths (`wavefront_bytes == 0` via `WriteWaveCursor` in `rust/gribx-core/src/encode/mod.rs` and `rust/gribx-core/src/encode/writer.rs`) **must** call `adjust_io_wavefront` + `probe_process_rss_bytes()` between waves to dynamically **coalesce** (`2x`) when actual output & RSS stay well under budget and dynamically **shrink** (`0.5x`) under memory pressure.
   - Explicit caller `wavefront_bytes > 0` **must** preserve exact deterministic wave boundaries without dynamic coalescing/shrinking.

---

## 3. Code Reuse, Deduplication & Zero-Bloat Guardrails

All PRs must pass `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene` (which runs Ruff on `src tests tools .github/scripts`, Mypy 3.10/3.12 on `src/gribx tools`, `actionlint`, `tools/check_contrast.py`, and `tools/check_ci_guardrails.py --cpd --cpd-threshold 0.3`) with zero guardrail violations:

- **Shared bit-packing & encode primitives (`rust/gribx-core/src/encode/common.rs`)**: Reuse `write_bits_acc`, `write_bits_u32_acc`, `align_bits_acc`, `scan_slice`, `scan_values`, `compute_scale_params`, and `quantize_nonneg*` instead of duplicating bit-accumulators or min/max/NaN scanners.
- **Shared decode sinks & wavefronts (`rust/gribx-core/src/decode/`)**: Reuse `CcsdsSampleSink` / `ComplexI64Sink` sample sinks and the unified `run_decode_wavefronts` driver in `decode/mod.rs` across both slice-backed (`decode_batch_*_managed`) and `GribFile`-backed (`decode_batch_*_file`) paths.
- **Shared dynamic write wavefront & I/O helpers (`rust/gribx-core/src/encode/mod.rs`)**: Reuse `WriteWaveCursor`, `write_encoded_messages_tracked`, `flush_writer`, and `map_io_err` across GRIB1/GRIB2 wavefront encoders and `GribStreamWriter` (`encode/writer.rs`).
- **Shared PyO3 FFI helpers (`rust/gribx-py/src/ffi.rs`)**: Reuse `detach_scoped`, `detach_serial`, `SendMutPtr`, `OutputBuf`, `alloc_uninit_array1` / `alloc_uninit_array2`, `alloc_empty_array1` / `alloc_empty_array2`, and `parse_compact_dtype` instead of duplicating NumPy allocation or GIL-detachment glue.
- **Dependency, linkage & safety invariants**:
  - **Zero C library linkage**: Never link `libeccodes`, `libopenjp2`, `libaec`, or `libpng` (verified on Linux via `ldd` and macOS via `otool -L`).
  - **Zero unused crates & minimal binary size**: Release wheel size must stay `<= 3,670,016` bytes (`3.5 MiB`).
  - **Zero `unsafe` in pure-Rust codecs**: Keep `decode/` and `encode/` 100% safe Rust; `unsafe` is strictly isolated to PyO3/NumPy zero-copy buffer handoff (`rust/gribx-py/src/ffi.rs`), `memmap2` (`header.rs`), and OS FFI probes/locks (`planner.rs`).
  - **Guardrail hygiene**: Never add `#[allow(dead_code)]`, bare `#[allow(clippy::<safety_lint>)]` (fix the site or use `#[expect(clippy::..., reason = "...")]` so stale suppressions fail CI), milestone test names (`test_phase*`, `test_audit*`), issue-numbered test filenames (`test_*_<num>.py`), roadmap stage filenames, or library-branded internal Python helpers (`_np_*`, `_xr_*`).
  - **Module-level safety boundary lints**: `bitstream.rs`, `archive.rs`, and `validate.rs` enforce `#![cfg_attr(not(test), deny(clippy::arithmetic_side_effects, clippy::indexing_slicing, clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap))]`; `j2k/mod.rs` enforces `#![cfg_attr(not(test), deny(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap))]`.
  - **Property testing & fuzzing**: `rust/gribx-core/tests/property_invariants.rs` runs deterministic-free `proptest` suites (`failure_persistence: None`, scaled by `PROPTEST_CASES`: `32` in PR CI, `256` on `main`/weekly); standalone `fuzz/` (`cargo-fuzz`, excluded from workspace) exercises untrusted GRIB, GribJump, J2K, container, and filter/index parsers with bounded memory caps.

---

## 4. Hot-Path Performance & Paired `--release` A/B Benchmark Gate

### Hot-Path Engineering Checklist

1. **Zero full-grid temporary buffers on common paths**: Decode directly into caller `OutputSlice<'_>` (`f32`/`f64`) backed by NumPy memory; stream encoded messages directly through bounded wavefronts into `BufWriter<File>`.
2. **Zero per-sample bounds checks, divisions, or branches in inner loops**: Validate bitmap/payload lengths up front (`need_bytes`, `n_points`), hoist `bin_scale`/`dec_scale`/`ref_val` invariants outside sample loops, and split bitmap vs. non-bitmap loops cleanly.
3. **Zero pre-zeroing `resize` before full overwrite**: Allocate target NumPy arrays uninitialized in `ffi.rs` (`PyArray::new`) when every element is written, and avoid `vec![0; n]` / `resize(n, 0)` when immediately overwriting all elements.
4. **LUTs for small bounded tables**: Use precomputed lookup tables (`codes_pow2`, `codes_pow10`, bit-unpacking masks) instead of runtime `f64::powi` / `powf` inside inner loops.
5. **SIMD-friendly finite/min/max scanning**: Use unrolled 8-wide branchless finiteness checks and independent `min0..min3` / `max0..max3` accumulators (`scan_slice_with_edition` in `encode/common.rs`).

### Mandatory `--release` Wheel & Paired A/B Benchmark Gate

For any hot-path PR or release candidate:

1. **Release wheel size & linkage gate**:
   - Build with `maturin build --release` and verify wheel size `<= 3,670,016` bytes (`3.5 MiB`), `gribx/py.typed` + `gribx/_gribx_rs.pyi` present, and zero `lib(eccodes|openjp2|aec|png)` linkage.
2. **Paired interleaved `--release` A/B microbenchmark vs. previous release tag**:
   - Run interleaved A/B trials (`A-B-A-B...`) against the previous release tag in `--release` on **both**:
     - **64-field multi-message** decode & wavefront encode workloads (verifying multi-wave `run_decode_wavefronts` and dynamic `WriteWaveCursor` coalescing/throughput), AND
     - **`721×1440` ERA5-scale** single- & multi-field encode/decode workloads across `Simple` (`5.0`), `Complex`/`SPD` (`5.2`/`5.3`), `CCSDS` (`5.42`), and `JPEG2000` (`5.40`), plus `probe_system_memory` / `plan_io_budget` call latency.

---

## 5. Build, Verification & Hygiene Commands

`tools/fast_verify.py` is the single source of truth shared by `.pre-commit-config.yaml`, `.github/workflows/ci.yml` (`hygiene-check` and `rust-quality`), and local verification. Install the git hooks once per clone so commits are checked automatically before push:

```bash
pre-commit install
pre-commit run --all-files
```

Run static checks locally with bytecode disabled and no on-disk caches; run heavy Rust/wheel/pytest suites in a clean temporary workspace or RAM disk (on macOS use `tools/with_ramdisk.sh`, then `--clean` / `--eject`):

```bash
# 1. Diff-aware local verification (auto-selects Python/Rust/tools/check_contrast.py checks from git diff; skip local pytest on macOS)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --no-pytest --ramdisk

# 2. Full CI-parity hygiene gate (Ruff check & format --check on src tests tools .github/scripts,
#    Mypy 3.10 & 3.12 on src/gribx tools, actionlint, tools/check_contrast.py, guardrails & CPD <= 0.3%)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --hygiene
ruff format --check --no-cache src tests tools .github/scripts
ruff format --no-cache src tests tools .github/scripts  # auto-format Python files

# 3. Full CI-parity Rust quality gate (workspace + fuzz cargo fmt,
#    --all-features rustdoc -D warnings, Clippy Tier 1 & 2 across default,
#    --all-features, --no-default-features, and fuzz/Cargo.toml)
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py --rust-quality --ramdisk

# 4. Rust workspace tests (via RAM disk on macOS) & pytest (Linux/Windows or remote compute node)
RUSTFLAGS="-D warnings" PROPTEST_CASES=128 ./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude gribx-py --offline
# On Linux/Windows or remote compute node (avoid running pytest locally on macOS):
# PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -p no:cacheprovider

# 5. Standalone crate security checks (mirrors .github/workflows/security.yml without committing fuzz/Cargo.lock)
(
  set -euo pipefail
  trap 'rm -f fuzz/Cargo.lock' EXIT
  cargo generate-lockfile --manifest-path fuzz/Cargo.toml
  cargo audit --file fuzz/Cargo.lock
  cargo deny --manifest-path fuzz/Cargo.toml --config deny.toml check advisories licenses bans sources
)

# 6. Documentation build (mirrors CI docs-build & .readthedocs.yaml without compiling Rust;
#    run in Linux CI / an isolated venv on remote compute, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  python3 -B -m venv "$TMPDIR/docs-venv" &&
  "$TMPDIR/docs-venv/bin/python" -B -m pip install --no-cache-dir -r docs/requirements.txt &&
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/docs-venv/bin/python" -B tools/build_docs.py --output "$TMPDIR/gribx-docs-html"
'

# 7. Source distribution (sdist) build & unpacked rebuild smoke test (mirrors CI build_sdist;
#    run on Linux/CI/compute node, or on macOS strictly via RAM disk)
./tools/with_ramdisk.sh sh -c '
  set -euo pipefail
  PYTHONDONTWRITEBYTECODE=1 maturin sdist --out "$TMPDIR/sdist-out"
  mkdir -p "$TMPDIR/sdist-verify/src" "$TMPDIR/sdist-verify/target"
  tar -xzf "$TMPDIR/sdist-out"/gribx-*.tar.gz -C "$TMPDIR/sdist-verify/src"
  UNPACKED=$(find "$TMPDIR/sdist-verify/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)
  cd "$TMPDIR/sdist-verify"
  python3 -B -m venv "$TMPDIR/sdist-verify/venv"
  "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir "maturin>=1.0,<2.0" numpy xarray
  CARGO_TARGET_DIR="$TMPDIR/sdist-verify/target" PYTHONDONTWRITEBYTECODE=1 \
    "$TMPDIR/sdist-verify/venv/bin/python" -B -m pip install --no-cache-dir --no-build-isolation --no-deps "$UNPACKED"
  PYTHONDONTWRITEBYTECODE=1 "$TMPDIR/sdist-verify/venv/bin/python" -B -c "import gribx; print(gribx.__version__, gribx.registry_info())"
'

# 8. Eject macOS RAM disk when finished
tools/with_ramdisk.sh --eject
```

- **Standalone manifest coverage guardrail**: `tools/check_ci_guardrails.py` parses `[workspace].exclude` in root `Cargo.toml` and fails if any excluded directory containing a `Cargo.toml` (such as `fuzz/Cargo.toml`) is missing from `.github/workflows/security.yml` or `.github/dependabot.yml`.
- **Hygiene invariants**: Never leave `.idx` sidecars, `__pycache__` directories, `.pyc` files, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, or `target/` artifacts in tracked workspaces.

---

## 6. Code Topology & Cross-Layer Modification Map

### Crate & Package Dependency DAG

```text
  gribx-defc (offline ecCodes definition compiler -> GXRG v1 blob)
       │
       ▼
  gribx-registry (OnceLock<Registry> compact arena + runtime definitions_path overlays)
       │
       ▼
  gribx-core (pure-Rust mmap, header, decode, encode, j2k, grid, planner, remote, filter, catalog)
       │
       ▼
  gribx-py (PyO3 + numpy zero-copy bindings -> gribx._gribx_rs)
       │
       ▼
  src/gribx/ (PEP 562 lazy Python API, xarray backend, remote HTTP, CLI, planner, writer)
```

### Subsystem Map

| Subsystem | Rust (`rust/gribx-core/src/`) | Python (`src/gribx/`) & Bindings |
| :--- | :--- | :--- |
| **Decode & Jump Slicing** | `decode/{mod,grib1,grib2,codecs,extra_codecs,compact,scanning,spectral,bifourier,legacy_packing,jump,jump_info}.rs` | `compact.py`, `polytope.py`, `rust/gribx-py/src/lib.rs` |
| **Encode & Streaming Write** | `encode/{mod,common,packing,complex,ccsds,extra_codecs,second_order,sections,template,grib1,writer}.rs`, `progress.rs` | `writer.py`, `rust/gribx-py/src/writer.rs` |
| **JPEG2000 Pure-Rust Codec** | `j2k/{mod,mq,dwt,tier1,tier2,encoder,decoder}.rs` | Routed automatically for Template `5.40` (`encode` & `25..=32`-bit `decode`) |
| **Header, Filter, MARS & PDTs** | `header.rs`, `filter.rs`, `mars.rs`, `local_sec2.rs`, `pdt_ext.rs`, `validate.rs`, `bitstream.rs`, `error.rs` | `filter.py`, `cli.py`, `_defs.py` |
| **Grids, Projections & Spatial** | `grid.rs`, `grids_ext.rs`, `healpix.rs`, `projections.rs`, `nearest.rs`, `polytope.rs` | `nearest.py`, `polytope.py`, `cf_crs.py` |
| **Resource Planner & Leases** | `planner.rs` | `planner.py`, `rust/gribx-py/src/{planner,ffi}.rs` |
| **Remote, Archives & Catalog** | `remote_index.rs`, `range_source.rs`, `archive.rs`, `catalog.rs` | `remote.py`, `catalog.py`, `rust/gribx-py/src/catalog.rs` |
| **`xarray` Backend & Hypercube** | `header.rs` (`FilterPredicate`, `Backing::Chunks`), `decode/jump.rs` | `xarray_plugin.py`, `hypercube.py`, `mfdataset.py`, `_query_utils.py`, `fieldlist.py`, `cf_crs.py` |
| **CLI, Info & Optional Fallback** | `header.rs`, `filter.rs`, `validate.rs` | `cli.py`, `info.py`, `fallback.py` (opt-in `gribx[eccodes]` escape hatch only) |

### "Edit A -> Also Check B" High-Coupling Invariants

1. **PyO3 exports (`rust/gribx-py/src/*.rs`) -> Stubs (`src/gribx/_gribx_rs.pyi`)**:
   - Any added, removed, or re-signatured PyO3 function, class, method, property, or exception in `rust/gribx-py/src/` **must** be mirrored 1:1 in `src/gribx/_gribx_rs.pyi` (verified parameter-for-parameter by `tests/test_typing_and_stubs.py`).
2. **Public Python symbols (`src/gribx/*.py`) -> Lazy Exports (`src/gribx/__init__.py`)**:
   - Any new public symbol or submodule intended for `gribx.<name>` **must** be registered in `_LAZY_IMPORTS` (or `_LAZY_SUBMODULES`), the `if TYPE_CHECKING:` block, and `__all__` in `src/gribx/__init__.py`, and if relevant added to `ImportError` fallback stubs while keeping `numpy`/`xarray`/`dask`/`pandas`/`eccodes`/`cfgrib` out of top-level imports.
3. **Version bumps -> Single-source workspace (`Cargo.toml`)**:
   - Update `[workspace.package].version` in root `Cargo.toml` only; all `rust/*/Cargo.toml` crates inherit `version.workspace = true`, `pyproject.toml` uses `dynamic = ["version"]`, and `rust/gribx-py` re-exports `__version__` from `CARGO_PKG_VERSION`.
4. **Backward compatibility (`#[pyo3(signature = (...))]`)**:
   - Never break positional or keyword backward compatibility on existing `#[pyo3(signature = (...))]` entry points or Python public APIs; append new optional parameters with defaults at the end of signatures.
5. **Planner / FFI changes (`planner.rs` / `ffi.rs`) -> Multi-layer budget propagation**:
   - Changes to `ActiveResourceBudget` fields or `scoped_thread_cap()` **must** stay synchronized across `rust/gribx-core/src/planner.rs`, `rust/gribx-py/src/ffi.rs` (`read_py_context_budget_slow`), `rust/gribx-py/src/planner.rs`, and `src/gribx/planner.py`.
