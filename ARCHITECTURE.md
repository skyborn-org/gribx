# gribx Architecture

## Overview

`gribx` is structured as a 4-crate Rust workspace (`rust/`) paired with a pure-Python `xarray` hypercube and backend layer (`src/gribx/`). The design eliminates C `libeccodes` runtime dependencies, `.idx` disk sidecar files, and global `ECCODES_LOCK` contention while delivering bit-exact WMO decoding directly into NumPy memory.

## 4-Crate Rust Workspace

1. **`gribx-defc`** (`rust/gribx-defc/`):
   - Offline compiler (`eccodes-defc` binary, invoked via [`tools/update_eccodes_defs.py`](tools/update_eccodes_defs.py)) that parses upstream `ecCodes` `definitions/` concept and code-table trees into a deterministic, deduplicated **`GXRG` v1** binary image (`rust/gribx-registry/assets/eccodes-defs.bin.zst`, ~274 KiB zstd-compressed).
   - Encodes concept tables (`paramId`, `shortName`, `name`, `units`, `cfName`, `cfVarName`, `typeOfLevel`, `stepType`, `MTG2SwitchConcept`, `MTG2SwitchViaTablesVersionConcept`), 14 WMO/MARS code-table kinds, mode masks (`MAIN`, `LTE33`, `CHEMSPLIT`, `LEGACY`), and deduplicated condition predicates (`PredicateDef`).

2. **`gribx-registry`** (`rust/gribx-registry/`):
   - Runtime low-RSS compact-arena loader inflating the embedded `GXRG` blob once via `OnceLock<Registry>` with zero `HashMap` bucket overhead for parameter lookup.
   - Builds sorted-slice `O(log B)` parameter indices (`ParamIndexG1` keyed by `(table2Version, indicatorOfParameter)` and `ParamIndexG2` keyed by `(discipline, parameterCategory, parameterNumber)`).
   - Evaluates concept predicates and time-range specifications (`dispatch.rs`, `eval.rs`, `time.rs`) and supports runtime `Arc` overlays from user-supplied `definitions_path` directories (`prefer_local`).

3. **`gribx-core`** (`rust/gribx-core/`):
   - **Zero-copy `mmap` scanner (`header.rs`)**: Maps GRIB files read-only via `memmap2::Mmap` with `MADV_RANDOM` (`Advice::Random` on Unix), scans GRIB1 (`section 1..=4`, including `>16 MiB` `0x800000` GRIBEX length encoding) and GRIB2 (`section 1..=7`, including multi-field submessages) into lightweight `SubmessageRef` spans, and supports `skip_corrupted` recovery recording `skipped_offsets`.
   - **Metadata resolution & grid parsing (`grid.rs`, `header.rs`)**: Deduplicates repeated grid definitions, `pv` vertical level arrays, and `md5_grid_section` hex digests across Rayon workers (`>= 64` submessages). Parses `regular_ll`, `reduced_ll`, `regular_gg`, `reduced_gg`, `rotated_*`, `stretched_*`, `lambert`, `mercator`, `polar_stereographic`, `albers`, `lambert_azimuthal_equal_area`, and `sh` grids.
   - **Pure-Rust decoders (`decode/`)**:
     - `grib1.rs`: `grid_simple`, `grid_ieee`, `data_dummy_field`, all 4 `grid_second_order*` variants (`general`, `row_by_row`, `constant_width`, `general_grib1`), `spectral_simple`, and `spectral_complex`.
     - `grib2.rs`: Templates `5.0` (Simple), `5.2` (Complex), `5.3` (Complex + Spatial Differencing), `5.4` (IEEE), `5.40` (JPEG2000), `5.41` (PNG), `5.42` (CCSDS/AEC), `5.50` (Spectral Simple), and `5.51` (Spectral Complex).
     - `codecs.rs`: Pure-Rust `hayro-jpeg2000` (`5.40` with strict Pitfall #6 `bpv <= 24` guard raising `PrecisionLimitExceeded`), `png` (`5.41`), and `rust-aec` (`5.42`).
     - `scanning.rs` & `spectral.rs`: Fused bitmap + simple unpacking, boustrophedonic un-reordering, alternative row scanning, and shared spectral complex unpacking.
   - **Wavefront `MADV_DONTNEED` (`decode/mod.rs`, `header.rs`)**: `decode_batch_f32_managed` and `decode_batch_f64_managed` process batches larger than 16 MiB in `~48 MiB` wavefronts via Rayon (`par_chunks_exact_mut`), then call `release_submessage_pages` on strictly page-aligned (`64 KiB` on `aarch64`, `4 KiB` elsewhere) interior spans with `UncheckedAdvice::DontNeed` so consumed file-backed pages leave process RSS immediately.

4. **`gribx-py`** (`rust/gribx-py/`):
   - PyO3 (`0.30`) + `numpy` extension module exposing `gribx._gribx_rs` (`GribIndex`, `UnsupportedPackingError`, `PrecisionLimitError`, `registry_info`, `probe_file_metadata`, `resolve_metadata`, and single-source `__version__`).
   - Allocates target NumPy arrays once, transfers exclusive raw buffer pointers via `SendMutPtr` into `py.detach(...)` with the GIL completely released, and writes decoded `f32`/`f64` samples directly into NumPy memory with zero intermediate copies.

## Python `xarray` & Fallback Layer (`src/gribx/`)

- **`xarray_plugin.py`**: Registers `GribxBackendEntrypoint` under the `xarray.backends` entry point (`gribx`), implements `GribxDataStore`, `open_dataset`, and `open_datasets` (which reuses a single `GribIndex` across all `paramId` hypercubes and `DatasetBuildError` splits).
- **`hypercube.py`**: Builds CF-compliant hypercube dimensions, time/vertical/geography coordinates, and `GribxOnDiskArray`. Uses a dense zero-copy fast path when `len(matched_targets) == expected_fields` (single `_decode_indices` call + `.reshape(array_field_shape)` with no `np.full` duplicate allocation) and a bounded-chunk path (`<= 64` rows, `~16 MiB` staging cap) for sparse slices.
- **`fallback.py` & `errors.py`**: Optional runtime escape hatch (`fallback="eccodes"`) triggered only when explicitly requested and a field raises `UnsupportedPackingError` or `PrecisionLimitError`. Requires `pip install "gribx[eccodes]"`; never imported or linked in default pure-Rust execution.
