# Changelog

All notable changes to `gribx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-03

### Added
- **Pure-Rust JPEG2000 (`5.40`) encoder & `>24-bit` decoder (#18)**: implemented a zero-dependency ISO/IEC 15444-1 JPEG2000 codec (`rust/gribx-core/src/j2k/`: 47-state MQ arithmetic coder, `i64` 5/3 reversible & `f64` 9/7 irreversible 1D/2D DWT, EBCOT Tier-1, multi-precinct Tier-2) enabling native lossless/lossy `packing="grid_jpeg"`/`"jpeg"` writing (with `fallback="none"`) and lossless `25..=32-bit` JPEG2000 decoding without `f32` truncation, completing all 10 major GRIB2 packing codecs in pure Rust.
- **32-bit Simple Packing (`5.0`) encoding (#18)**: lifted the Simple Packing encoder `bits_per_value` cap from `24` to `32` per the WMO GRIB2 specification with a 4-byte aligned fast path.
- **Structured zero-`xarray` metadata contract (#21)**: added `grid_spec()` and `vertical_coords()` on `GribIndex`, `Dataset`, and top-level `gribx` (covering Full/Octahedral/Reduced Gaussian `F`/`O`/`N`, `regular_ll`, `HEALPix`, projections, spherical harmonics, unstructured grids, and lazy `pv`/`ak`/`bk` vertical coefficients with zero `numpy`/`xarray`/`pandas` imports).
- **GRIB-message-aligned `preferred_chunks` & hardened Dask Distributed pickling (#19)**: exposed `preferred_chunks` across `open_dataset`, `open_datasets`, and `open_mfdataset` so `chunks="auto"` and `chunks={}` never split horizontal GRIB messages, and implemented lightweight `__getstate__`/`__setstate__` on `GribxOnDiskArray`, `GribxBackendArray`, and `GribxMultiFileArray` (zero `mmap` handle serialization, preserving lazy `GribJump` slicing across worker processes).

### Performance
- **Zero-copy multi-buffer `GribIndex.from_chunks` (#20)**: added `Backing::Chunks` in `gribx-core` and `GribIndex.from_chunks(...)` in `gribx-py`, replacing contiguous `b"".join(...)` concatenation in `open_remote`, `open_remote_async`, and `open_fieldset` with zero-copy chunk views (~100% Python heap allocation reduction and ~98% RSS delta reduction on multi-chunk loads).

### Changed
- Promoted package status classifier from `Development Status :: 3 - Alpha` to `Development Status :: 4 - Beta`.
- Updated `ARCHITECTURE.md`, `README.md`, and the bilingual documentation site (`docs/`) for `v0.2.0`; added optional `--assignee` / mention support to the monthly upstream watch workflow.

## [0.1.2] - 2026-12-03

### Added
- **Pure-Rust GribJump partial decoding (#14)**: added `decode_ranges_batch`, `extract_points`, and `plan_submessage_byte_ranges` plus lazy `GribxOnDiskArray` slice acceleration for `simple`, `ieee`, `ccsds`, `complex`, and `complex_spatial` packings.
- **Cloud-native remote GRIB streaming (#15)**: added `open_remote`, `open_remote_async`, `parse_index` (auto-detecting ECMWF NDJSON `.index` and NOAA `wgrib2` `.idx`), `coalesce_ranges`, sub-message regional HTTP `Range` pulls, `gs://`/`s3://` URI resolution, zero-proxy defaults with strict timeouts, and `to_virtual_references` for Kerchunk/VirtualiZarr.
- **Parallel multi-file datasets (#16)**: added `open_mfdataset` and `GribIndex.open_parallel` with lazy `GribxMultiFileArray` slicing preserving GribJump without eager full-array materialization.
- **Zero-subprocess pure-Rust CLI & `grib_filter` engine (#17)**: added `gribx` console script (`ls`, `dump`, `copy`, `filter`, `compare`, `repack`), `filter_grib`, `filter_grib_async`, `repack_grib`, `compare_grib`, and `inspect_grib` with `ecCodes grib_filter` rule syntax and an O(1) `HashMap` equality-switch compiler.
- **Full codec, projection, template & GRIB1 writer coverage (#4–#13)**: added pure-Rust CCSDS/AEC (`5.42`) and Complex/Spatial Differencing (`5.2`/`5.3`) encoders, extra codecs (`5.200`, `5.61`, `5.50`, `5.51`, GRIB1 matrix), HEALPix (`3.150`) and extended projections (LAEA, Albers, SpaceView, Transverse Mercator, Unstructured, Stretched), extended PDTs (`4.2`–`4.48`), GRIB1 writer & GRIB2 multi-submessage bundling, `BytesIO`/`open_fieldset`/`definitions_path`, and opt-in ecCodes fallback for >24-bit JPEG2000.
- **Release & upstream automation**: added monthly zero-dependency upstream watch workflow, GitHub release category config, and automated release notes publishing.

### Performance
- **Single-pass sequential streaming pass-through**: implemented O(1)-memory single-pass `BufReader` (`4 MiB`) + bounded 64-FD LRU `BufWriter` scatter writer with atomic `.tmp.<pid>` renames and `4 KiB` header prefetch in `filter_grib`, eliminating multi-thread random-seek stalls on single files.
- **PEP 562 lazy Python imports**: deferred `xarray`/`pandas`/`numpy` imports in `gribx/__init__.py` and `gribx.cli` until an `xarray` or array-dump API is accessed, cutting CLI and pure-Rust startup time by ~20x and Peak RSS by ~108 MiB.

### Fixed
- **Windows concurrent `pread` race**: replaced `try_clone()` + shared-offset `seek` in `filter.rs` with `std::os::windows::fs::FileExt::seek_read` to eliminate thread offset races in multi-field filtering.
- **Linux subprocess RSS check**: read `/proc/self/status` `VmHWM` in isolated RSS tests so fork+exec processes do not inherit the `pytest` parent high-water mark.

## [0.1.1] - 2026-12-02

### Added
- Zero-copy wavefront GRIB2 writer, redesigned hero branding, and interactive docs scrub ruler.

## [0.1.0] - 2026-12-02

### Added
- Initial pure-Rust GRIB1/GRIB2 decoder, compiled embedded ecCodes 2.50.0 registry, GRIB2 encoder (`to_grib`), `xarray` backend, and cross-platform wheels.

[Unreleased]: https://github.com/skyborn-org/gribx/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/skyborn-org/gribx/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/skyborn-org/gribx/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/skyborn-org/gribx/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skyborn-org/gribx/releases/tag/v0.1.0
