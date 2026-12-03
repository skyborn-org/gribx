# gribx Architecture (`v0.1.3`)

## Overview

`gribx` is structured as a 4-crate Rust workspace (`rust/`) paired with a pure-Python `xarray`, remote streaming, and CLI layer (`src/gribx/`). The design eliminates C `libeccodes` runtime dependencies, `.idx` disk sidecar files, and global `ECCODES_LOCK` contention while delivering bit-exact WMO GRIB1/GRIB2 decoding and encoding directly into NumPy memory.

## 4-Crate Rust Workspace

1. **`gribx-defc`** (`rust/gribx-defc/`):
   - Offline compiler (`eccodes-defc` binary in `src/bin/eccodes_defc.rs`, invoked via [`tools/update_eccodes_defs.py`](tools/update_eccodes_defs.py)) using `parser.rs`, `compiler.rs`, and `format.rs` to compile upstream `ecCodes` `definitions/` concept and code-table trees into a deterministic, deduplicated **`GXRG` v1** binary image (`rust/gribx-registry/assets/eccodes-defs.bin.zst`, ~274 KiB zstd-compressed).
   - Encodes concept tables (`paramId`, `shortName`, `name`, `units`, `cfName`, `cfVarName`, `typeOfLevel`, `stepType`, `MTG2SwitchConcept`, `MTG2SwitchViaTablesVersionConcept`), 14 WMO/MARS code-table kinds, mode masks (`MAIN`, `LTE33`, `CHEMSPLIT`, `LEGACY`), and deduplicated condition predicates (`PredicateDef`).

2. **`gribx-registry`** (`rust/gribx-registry/`):
   - Runtime low-RSS compact-arena loader (`loader.rs`) inflating the embedded `GXRG` blob once via `OnceLock<Registry>` with zero `HashMap` bucket overhead for parameter lookup.
   - Builds sorted-slice `O(log B)` parameter indices (`ParamIndexG1` keyed by `(table2Version, indicatorOfParameter)` and `ParamIndexG2` keyed by `(discipline, parameterCategory, parameterNumber)`).
   - Evaluates concept predicates and time-range specifications (`dispatch.rs`, `eval.rs`, `time.rs`) and supports runtime `Arc` overlays from user-supplied `definitions_path` directories (`prefer_local`).

3. **`gribx-core`** (`rust/gribx-core/`):
   - **Zero-copy `mmap` & multi-chunk scanner (`header.rs`)**: Maps GRIB files read-only via `memmap2::Mmap` (`MADV_RANDOM` / `Advice::Random`), scans GRIB1 (`section 1..=4`, including `>16 MiB` `0x800000` GRIBEX length encoding) and GRIB2 (`section 1..=7`, including multi-field submessages) into `SubmessageRef` spans, and supports `skip_corrupted` recovery (`skipped_offsets`). `Backing::Chunks` (`from_chunks_with_options`) provides zero-copy multi-buffer indexing (`GribIndex.from_chunks`), scanning whole messages directly inside their source chunk while stitching only cross-chunk boundary messages, tracking `submessage_logical_offsets`, and lazily reading `pv` via `read_submessage_pv`.
   - **Wavefront `MADV_DONTNEED` (`decode/mod.rs`, `header.rs`)**: `decode_batch_f32_managed`, `decode_batch_f64_managed`, `decode_batch_f32_file`, and `decode_batch_f64_file` process large batches in `~48 MiB` wavefronts via Rayon (`par_chunks_exact_mut`), then call `release_submessage_pages` on strictly page-aligned (`64 KiB` on `aarch64`, `4 KiB` elsewhere) interior spans with `UncheckedAdvice::DontNeed` so consumed file-backed pages leave process RSS immediately.
   - **Grid, projection & vertical metadata (`grid.rs`, `healpix.rs`, `projections.rs`, `pdt_ext.rs`)**: Deduplicates grid definitions, `pv` vertical arrays, and `md5_grid_section` digests across Rayon workers (`>= 64` submessages). Supports `regular_ll`, `reduced_ll`, `regular_gg`, `reduced_gg` (including octahedral `O*` vs reduced `N*` detection via `is_octahedral_pl`), `healpix` (`3.150`), `lambert`, `mercator`, `polar_stereographic`, `albers` (`3.31`), `lambert_azimuthal_equal_area` (`3.140`), `space_view` (`3.90`), `transverse_mercator` (`3.12`), `unstructured_grid` (`3.101`), `rotated_*`/`stretched_*`, and `sh` grids, plus `grid_spec` / `vertical_coords` helpers (`grid_family_and_name`, `vertical_coordinate_system_and_units`) and extended PDTs (`4.2`–`4.48`, `4.32`–`4.34`).
   - **Pure-Rust decoders (`decode/`)**:
     - `grib1.rs` & `extra_codecs.rs`: `grid_simple`, `grid_ieee`, `data_dummy_field`, all 4 `grid_second_order*` variants (`general`, `row_by_row`, `constant_width`, `general_grib1`), `grid_simple_matrix`, `spectral_simple`, and `spectral_complex`.
     - `grib2.rs`, `codecs.rs`, `extra_codecs.rs`: Templates `5.0` (Simple), `5.2` (Complex), `5.3` (Complex + Spatial Differencing), `5.4` (IEEE), `5.40` (JPEG2000), `5.41` (PNG via `png`), `5.42` (CCSDS/AEC via `rust-aec`), `5.50` (Spectral Simple), `5.51` (Spectral Complex), `5.61` (Simple Log Preprocessing), and `5.200` (Run-Length). Template `5.40` routes `<= 24`-bit codestreams through `hayro-jpeg2000` and `25..=32`-bit payloads through `j2k::decode_j2k_u32`, raising `PrecisionLimitExceeded` only above 32 bits.
     - `scanning.rs` & `spectral.rs`: Fused bitmap + simple unpacking, boustrophedonic un-reordering, alternative row scanning, and shared spectral unpacking.
     - `jump.rs` (**`GribJump` partial slicing & byte-range planning**): `BitmapJumpIndex` (64-bit word prefix-popcount `rank`), `CcsdsRsiIndex`, `ComplexGroupIndex`, `JumpPlan` (`build_jump_plan`, `decode_grib_ranges`), and `plan_submessage_byte_ranges` / `decode_submessage_sliced_payload` for sub-message regional slicing and HTTP Range pulls.
   - **Pure-Rust ISO/IEC 15444-1 JPEG2000 codec (`j2k/`)**:
     - `mq.rs`: 47-state MQ arithmetic encoder/decoder with `0xFF` byte-stuffing and clean termination.
     - `dwt.rs`: 5/3 reversible lifting in `i64` (zero `i32` overflow up to 32-bit, including 1D degenerate strips) and 9/7 irreversible lifting in `f64`.
     - `tier1.rs` & `tier2.rs`: EBCOT Tier-1 bit-plane coder (`u64` magnitudes + sign, SPP/MRP/Cleanup passes, per-pass truncation, code-block style flags) and Tier-2 tag-tree / packet progression (`LRCP`, `RLCP`, `RPCL`, `PCRL`, `CPRL`, `SOP`/`EPH`).
     - `encoder.rs` & `decoder.rs`: `encode_j2k_u32` (lossless and target-ratio lossy `5.40` raw J2K codestreams) and `decode_j2k_u32` supporting up to 32-bit unsigned/signed components.
   - **Pure-Rust GRIB1 & GRIB2 encoders (`encode/`)**:
     - `packing.rs`, `complex.rs`, `ccsds.rs`, `extra_codecs.rs`, `sections.rs`, `template.rs`, `grib1.rs`, `mod.rs`: Complete 10-template GRIB2 encoder coverage (`5.0` up to 32-bit, `5.2`/`5.3`, `5.4`, `5.40`, `5.41`, `5.42`, `5.50`/`5.51`, `5.61`, `5.200`), GRIB1 encoder (with IBM `f32` conversion), template cloning (`encode_from_template`), multi-submessage bundling, and bounded `48 MiB` wavefront streaming writers (`encode_and_write_grib2_wavefront`, `encode_and_write_grib1_wavefront`).
   - **Streaming filter & inspection engine (`filter.rs`)**:
     - `ecCodes grib_filter` rule parser and O(1) `HashMap` equality-switch compiler.
     - Single-pass sequential streaming pass-through (`4 MiB` `BufReader`, `4 KiB` header prefetch, bounded 64-FD LRU `128 KiB` `BufWriter` cache with atomic `.tmp.<pid>` renames), alongside `repack_grib_file`, `compare_grib_files`, and `inspect_grib_headers`.
   - **Remote index & virtual references (`remote_index.rs`)**:
     - Auto-detecting ECMWF NDJSON `.index` and NOAA `wgrib2` `.idx` parsers (`parse_remote_index`), HTTP Range coalescing (`coalesce_byte_ranges`), Kerchunk v1 / VirtualiZarr reference JSON emission (`build_virtual_references_json`, `build_virtual_dataset_references_json`), and Rayon parallel multi-file header scanning (`scan_files_metadata_parallel_with_options`).

4. **`gribx-py`** (`rust/gribx-py/`):
   - PyO3 (`0.30`) + `numpy` extension module exposing `gribx._gribx_rs` (`GribIndex` with `open`, `from_bytes`, `from_chunks`, `open_parallel`, `UnsupportedPackingError`, `PrecisionLimitError`, `registry_info`, `probe_file_metadata`, `resolve_metadata`, `encode_grib1_message`, `encode_grib2_message`, `write_grib2_messages`, `filter_grib_files`, `repack_grib_file`, `compare_grib_files`, `inspect_grib_headers`, `parse_remote_index`, `coalesce_byte_ranges`, `build_virtual_references_json`, `GribJump` slicing helpers, and single-source `__version__`).
   - Allocates target NumPy arrays once, transfers exclusive raw buffer pointers via `SendMutPtr` into `py.detach(...)` with the GIL completely released, and writes decoded `f32`/`f64` samples directly into NumPy memory with zero intermediate copies.

## Python `xarray`, Remote, CLI & Writer Layer (`src/gribx/`)

- **`__init__.py` & `_defs.py`**: Implements PEP 562 `__getattr__` / `__dir__` lazy imports so `numpy`, `xarray`, and `pandas` stay unloaded during `import gribx`, `filter_grib`, `inspect_grib`, or `gribx` CLI invocations.
- **`xarray_plugin.py` & `mfdataset.py`**: Registers `GribxBackendEntrypoint` (`engine="gribx"`), `GribxDataStore`, `open_dataset`, `open_datasets`, and parallel `open_mfdataset` (`GribxMultiFileArray` preserving `GribJump` partial slicing). Enforces GRIB-message-aligned `preferred_chunks` (`compute_preferred_chunks`, `apply_preferred_chunks`) so `chunks="auto"` / `chunks={}` never split horizontal dimensions, and hardens Dask Distributed pickling (`__getstate__`/`__setstate__` omitting `mmap` handles and `GribxDataStore` references).
- **`hypercube.py`**: Builds CF-compliant hypercube dimensions, coordinates, and `GribxOnDiskArray` with a dense zero-copy fast path, `GribJump` slice acceleration, lazy index reopening on unpickle, `open_file`, `open_fieldset`, and `extract_points`.
- **`remote.py`**: Sync (`open_remote`) and async (`open_remote_async`) cloud-native GRIB streaming over HTTP `Range` requests with `gs://`/`s3://` URL resolution, zero-proxy defaults, `coalesce_ranges`, zero-copy `GribIndex.from_chunks`, and `to_virtual_references` for Kerchunk/VirtualiZarr.
- **`writer.py`, `filter.py` & `cli.py`**: High-level `to_grib` / `encode_grib2` writer, `filter_grib` / `filter_grib_async` / `repack_grib` / `compare_grib` / `inspect_grib`, and the zero-subprocess `gribx` CLI (`ls`, `dump`, `copy`, `filter`, `compare`, `repack`).
- **`fallback.py`**: Optional runtime escape hatch (`fallback="eccodes"`) triggered only when explicitly requested and a field raises `UnsupportedPackingError` or `PrecisionLimitError`. Requires `pip install "gribx[eccodes]"`; never imported or linked in default pure-Rust execution.
