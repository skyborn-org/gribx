# Changelog

All notable changes to `gribx` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.1] - 2027-01-02

### Added
- **Rust prefix `grid_spec` inspection & remote contract fixes (#389)**: exposed `grid_spec` directly from Rust prefix inspection without full-file scans and resolved remote contract edge cases.
- **`FieldList` API extensions & bounded `FieldTable` previews (#368, #379)**: extended core `FieldList` APIs while delegating heavy exports lazily, and bounded `FieldTable` `repr` previews with aligned plain-text columns.
- **`reduced_gg` CF CRS attributes & `xarray` reader parity (#366, #369, #390)**: attached `reduced_gg` `pl` arrays and grid bounds to CF CRS metadata, set `supports_groups = True` on `GribxBackendEntrypoint`, and accepted `decode_cf` and `cache` kwargs in the shared `xarray` reader path.
- **Structured CLI JSON error envelopes (#380)**: emitted structured JSON error envelopes on `stderr` when `--json` is active.
- **Portal navigation, theme sync & WCAG 2.2 AA contrast auditing (#375, #376, #377, #381, #386, #388)**: unified portal navigation, theme/contrast synchronization, build-time docs manifest, full-width topbar layout with priority-plus overflow menu, expanded footer hit areas with zh-CN ecosystem labels, desktop scroll-ruler `aria-controls`, semantic `--line-control` token, and SVG/control-border contrast checks in `tools/check_contrast.py`.

### Performance
- **Parallel Arrow C Stream batch decoding (#387)**: parallelized multi-message Arrow stream batch decoding through centralized Rayon dispatch in `gribx-core` (`6.37×` faster point extraction and `1.25×` faster stream decode with `−86%` RSS delta in paired benchmarks).
- **Bounded per-store HTTP keep-alive pool in `GribManifestStore` (#384)**: added a bounded LIFO connection pool capped at `max_concurrency` with pickle/`os.fork()` PID safety and TLS EOF retry (`11.7×` sequential / `2.5–2.9×` concurrent speedup while holding socket count within `max_concurrency`).
- **Non-blocking async remote offload (#378)**: offloaded blocking decode and disk I/O inside async remote APIs via `asyncio.to_thread`.

### Fixed
- **Non-finite coordinate handling in nearest-point lookups (#391, #393)**: skipped non-finite coordinates, hardened query validation, and routed `FieldList.to_pandas` through Rust partial nearest-point decode (closes `#385`), and applied matching finite-only selection and validation in `hypercube._nearest_grid_point_indices` (closes `#392`).

### Changed
- **Internal deduplication & CI hardening (#362, #364, #365, #382, #383)**: unified `i64` and `i128` bitmap scaling into a generic helper in `gribx-core`, added `build_sdist` unpacked rebuild verification and guardrails, resolved verified base refs for `hygiene-check` on non-PR events, added diff-aware contrast routing to `tools/fast_verify.py`, and added concurrency control to `eccodes-sync`.

## [0.9.0] - 2026-12-31

### Added
- **Prefix-planned remote partial decode, concurrent remote slices & unified lazy dispatch (#299, #324, #336, #356, #358)**: added prefix-planned partial decode methods to `RemoteGribIndex`, unified lazy range-backed remote index dispatch across `open_dataset`, `open_datasets`, `open_datatree`, `open_mfdataset`, and `open_fieldlist`, enabled concurrent remote file-slice fetches in `GribxMultiFileArray`, and bounded thread-pool concurrency for sync remote range reads.
- **`FieldList` inspection, unified views & expanded `guess_can_open` (#316, #334, #335)**: added `FieldList.head()`, `tail()`, `ls()`, and `describe()` inspection methods, unified plain-text and escaped HTML inspection views, and expanded `guess_can_open` detection for GRIB1, compressed archives, and WMO headers.
- **`ecCodes 2.51.0` Table 38 parity, unstructured ICON & 2D CRS inversion (#275–#277, #291)**: aligned `ecCodes 2.51.0` Table 38 concepts, accessors, and missing PDT/GDS templates; expanded GRIB2 `typeOfLevel` and WMO `shapeOfTheEarth` `10`/`11` support; exposed unstructured `grid_spec` coordinates and ICON vertex/edge pairing; and added 2D coordinate inversion with CF-1.8 CRS metadata for NCEP GDT `3.32769`.
- **Searchable `/reference/` documentation & WCAG 2.2 AA accessibility (#311, #317–#329, #352–#361)**: added a searchable MkDocs Material `/reference/` subsite with static API/CLI extraction, shared high-contrast token stylesheets with contrast checks, keyboard navigation, and Skyborn ecosystem links.

### Performance
- **Centralized type-erased Rayon dispatch & ELF/wheel guardrails (#373, closes #372)**: moved all non-test Rayon pools, work-stealing `WorkerRange`, `SlotBuffer<T>`, and range-split dispatchers behind `#[inline(never)]` boundaries in `rust/gribx-core/src/parallel.rs`, reducing ELF `.text` (`-155,712 B` / `-2.96%`), `.eh_frame` (`-18,920 B` / `-5.05%`), `.gcc_except_table` (`-13,812 B` / `-10.88%`), Rayon symbols (`391 -> 104`, `-73.40%`), and stripped Linux wheel size (`3,449,332 -> 3,381,780 B` / `3.23 MiB`), enforced by static Rayon guards and zero-rebuild `--elf-profile` CI gates (`RAYON_SYMBOL_CAP = 220`, `WHEEL_MAX_BYTES = 3,584,000`). On pinned `x86_64` paired benchmarks, `from_bytes` improved `-11.28%` (200 msgs) and `-50.47%` (1,000 msgs), and `decode_batch` improved `-1.39%` (`float32`) / `-2.81%` (`float64`) with bit-exact parity (`max_abs = 0.0`).
- **Multi-file parallel batch decode, cross-message concept cache & Zarr partial reads (#284, #332, #333, #357)**: added direct single-buffer Rust multi-file parallel batch decoding, cross-message concept caching with borrowed `FieldMap`, monomorphization cuts across `encode`/`validate`, and offloaded partial Zarr manifest chunk reads.

### Fixed
- **Grid/PDT/section parity, `filter` mutations & planner guards (#268–#274, #285–#290, #339, #347, #349)**: resolved cluster/satellite/reference-period/wave-spectra/tile PDTs, PDT `4.51`/`4.92–4.98`, GRIB1 PV cache, 24-bit `numberOfGridUsed` & single-byte `shapeOfTheEarth` for GDT `3.101`, generalized vertical height coordinates (surface `150`), `uuidOfHGrid`/`uuidOfVGrid` interner remapping, decoupled `step`/`startStep`/`endStep` and `typeOfLevel` mutations, real grid section MD5 computation in remote prefix/range scanners, unique grid definitions per variable hypercube, and skipping CWD storage probes when `plan_io_budget` has no target path.
- **Diagnostics, CLI contract & code hygiene (#296–#298, #302–#304, #313, #314, #370, #371)**: enriched Python decode/hypercube errors with recovery hints, added `grib_errors`/`log` kwargs, standardized CLI contracts with end-to-end Rust progress, exported `probe_storage_medium`, migrated valid `#[allow]` attributes to `#[expect]`, removed dead helpers and stale `noqa` directives, and enabled `RUF100`.

## [0.8.1] - 2026-12-26

### Added
- **Zarr v3 `BytesBytesCodec` plugins & zero-I/O catalog manifest export (#249, closes #228)**: added `src/gribx/zarr_codec.py` (`Grib1Codec` `"gribx.grib1"`, `Grib2Codec` `"gribx.grib2"`) registered under `[project.entry-points."zarr.codecs"]`, and `GribCatalog.to_zarr_manifest_store(...)` constructing virtual Zarr v3 `GribManifestStore` objects directly from SQLite catalog metadata with zero GRIB file I/O (rejecting compressed archives, validating byte spans/editions/`sub_index`, and supporting `duplicate_chunks` and `backend="auto"|"gribx"|"virtualizarr"|"zarr"`).
- **Unstructured coordinates, extended `cf_crs`, `GridSpec` builders, `DataTree` write & `from-netcdf` CLI (#250, closes #231)**: added `GribIndex.set_unstructured_coords(...)`, `nearest_point(...)`, `grid_coordinates(...)`, and `with_injected_latlons` for user-supplied or paired `clat`/`clon` unstructured coordinates (`3.100`/`3.101`, with strict validation and radian-to-degree conversion); extended `src/gribx/cf_crs.py` for `equatorial_azimuthal_equidistant`, variable-resolution lat/lon, and Bi-Fourier grids alongside template-free `GridSpec` builders (`laea`, `albers`, `space_view`, `transverse_mercator`); added `xarray.DataTree` multi-group writing to `to_grib(...)` and `GribWriter`; and added `gribx from-netcdf`, expanding the pure-Rust CLI to 18 subcommands.
- **Partial decode plans for second-order & JPEG2000 (#251, closes #230)**: added `SecondOrderGroupIndex` (`rust/gribx-core/src/decode/second_order.rs`) and `J2kJumpIndex` / `DwtRoiPlan` (`rust/gribx-core/src/j2k/jump.rs`, `dwt.rs`, `tier2.rs`) wired into `JumpPlan` (`JumpPlan::SecondOrder`, `JumpPlan::J2k`) for byte-range partial decoding of GRIB1/GRIB2 second-order fields and multi-tile JPEG2000 (`5.40`) regions of interest, with graceful `FullFallback` on single-tile codestreams.
- **`f16`/`bf16` DLPack export, Arrow C Stream & cloud ZIP range adapters (#252, closes #232)**: added direct IEEE-754 `float16` and `bfloat16` (`kDLBfloat=4`) DLPack paths (`NarrowFloatKind`, `decode_submessage_narrow_u16`, `decode_batch_narrow_u16_file`, `dlpack.rs`); added zero-dependency pure-Rust Arrow C Stream (`GribArrowStream`, `__arrow_c_stream__`, `decode_arrow_stream`, `extract_points_arrow_stream`, `arrow_live_stream_count`) for multi-message and point-extraction queries; and added pure-stdlib AWS SigV4 signing (`sign_aws_sigv4`, `make_sigv4_fetcher`), `ByteRangeSource` adapters (`HttpRangeSource`, `ObstoreRangeSource`, `FsspecRangeSource`), and remote ZIP central-directory probing/entry reads (`probe_remote_zip`, `resolve_remote_zip_entry_offset`, `read_remote_zip_entry`).
- **GitHub issue forms & citation metadata (#227)**: added `.github/ISSUE_TEMPLATE/{bug_report.yml,feature_request.yml,config.yml}` and `CITATION.cff`.

### Changed
- **Release wheel size optimization (#252)**: enabled `opt-level = "s"` on `gribx-py` in `[profile.release]` and `[profile.dist]` (while keeping `gribx-core` at `opt-level = 3`) so combined wheels remain within the `3.5 MiB` budget.

### Fixed
- **Remote Icechunk, slicing/coords, catalog & `FieldList` parity (#244)**: fixed `commit_to_icechunk` async store handling, codec specs, and `file://` URI prefix parsing; fixed `open_remote` 2D regular/Lambert slicing (`jPointsAreConsecutive`), `values_dtype="auto"` resolution, and `None` `number` separation; fixed `GribCatalog.query` SQL slash/MARS expansion and readonly `file:` URI handling; and unified/hoisted `FieldList.sel()` filter compilation.
- **Spectral/Bi-Fourier bounds, complex zero-groups & DRT `5.200`/`5.51`/`5.53` precision (#245)**: bounded spectral/Bi-Fourier truncation parameters against OOM and integer overflow (`decode/bifourier.rs`, `decode/spectral.rs`), fixed `5.2`/`5.3` complex zero-width group bitmap round-trips (`encode/packing.rs`, `decode/grib2.rs`), and aligned `DRT 5.200`/`5.51`/`5.53` `bits_per_value` / `needs_float64` metadata (`hypercube.py`, `grid.rs`, `header.rs`).
- **Template intervals, `filter` time/step, `space_view` scan, padded codecs, HEALPix earth & stubs (#246)**: resolved template statistical interval metadata beyond PDT `4.8`/`4.11` (`encode/template.rs`), fixed `filter.rs` `dataTime` `HHMMSS` handling and decoupled `endStep`/`startStep`, fixed `space_view` `jPointsAreConsecutive` scanning (`projections.rs`), handled bitmapped padded PNG/J2K compact decode (`decode/codecs.rs`, `decode/compact.rs`, `j2k/decoder.rs`), supported custom HEALPix earth shapes (`encode/sections.rs`), and synced `_gribx_rs.pyi` stubs.
- **Writer wave-spectra routing, `ds.attrs` precedence, bundling, Sec3 sync & filtered `JumpPlan` (#247)**: fixed `to_grib` auto-routing for wave spectra without explicit `pdt`, preserved `ds`/`da`/`coord` `grib_keys` precedence, enabled cross-variable `bundle_submessages`, synced Section 3 `3.1100`/`3.1200` time fields individually, forwarded popped `grib_keys` encoding controls, and resolved filtered `GribIndex` `sub_index` in `jump_decode` (`rust/gribx-py/src/lib.rs`, `writer.rs`).
- **Projection scan, J2K/GRIB1 second-order, Arrow, CRS, unstructured & Zarr codec fixes (#256, #253–#255)**: restored row-major `[j * nx + i]` ordering in `SpaceViewGrid::latlons()` (`projections.rs`, regardless of `jPointsAreConsecutive`, #253); fixed `alternativeRowScanning=1` odd-row mirroring and alignment in `decode_arrow_stream` (`arrow_ffi.rs::expand_grid_coords`), `extract_points_arrow_stream` (`compact.py`, `rust/gribx-py/src/lib.rs`), and `decode/scanning.rs::alt_row_scan_dims` (#255); fixed wide 63-bit GRIB1 second-order and multi-tile/SOP-EPH JPEG2000 partial decode edge cases (`decode/second_order.rs`, `decode/grib1.rs`, `decode/grib2.rs::ComplexInts::apply_scaled_with_bitmap`, `j2k/jump.rs`, `j2k/tier2.rs`); updated `cf_crs.py` Mercator origin to prefer `orientation_of_grid`, attached CF `grid_mapping` coordinates and skipped scalar `grid_mapping` data variables in `writer.py`, and passed `decode_coords="all"` in `_cmd_from_netcdf` (`src/gribx/cli.py`) to preserve CF `grid_mapping` variables (#255); converted radian unstructured coordinates across all `coords` inputs in `nearest.py`; and replaced `to_native_dtype` calls in `zarr_codec.py` with `_to_native_dtype` for plain NumPy dtype compatibility.

## [0.8.0] - 2026-12-23

### Added
- **Zero-copy DLPack v1.0 tensor export (#203)**: added pure-Rust `rust/gribx-py/src/dlpack.rs` (`GribDlpackBuffer`, `dlpack_abi_version`, `dlpack_live_buffer_count`), `GribIndex.decode_dlpack(...)`, and `gribx.decode_dlpack(...)` exporting `DLManagedTensorVersioned` (`"dltensor_versioned"`) and legacy (`"dltensor"`) capsules alongside `__dlpack__`, `__dlpack_device__`, and PEP 3118 buffer protocol support for zero-copy ingestion by PyTorch, JAX, and NumPy with zero external C dependencies.
- **`xarray.DataTree`, `values_dtype="auto"` & unknown-parameter disambiguation (#204)**: added `gribx.open_datatree(...)` and `GribxBackendEntrypoint.open_datatree(...)` for hierarchical multi-group GRIB opening; added `values_dtype="auto"` (`resolve_values_dtype` and `GribIndex.needs_float64`) to auto-promote `>24`-bit or 64-bit IEEE fields to `float64`; and added `disambiguate_unknown=True` (`_partition_variable_groups` / `_unknown_param_identity`) to split colliding unmapped `paramId=0` / `"unknown"` parameters by `(discipline, parameterCategory, parameterNumber)` or `(table2Version, indicatorOfParameter)`.
- **Dynamic `StorageMedium` I/O routing, `gribx doctor`, `probe-remote` & TTY guards (#205)**: added OS-native `rust/gribx-core/src/storage_medium.rs` (`StorageMedium`, `FilesystemKind`, `StorageIoPolicy`, `ReadStrategy`, `StorageMediumConfig`, `GRIBX_STORAGE_IO_POLICY` / `SKYBORN_STORAGE_IO_POLICY`) routing SSD/RAM files to `mmap_random`, verified local unknown media to `mmap_sequential`, and rotational HDDs, network filesystems (`NFS`/`Lustre`/`GPFS`/`CIFS`/`FUSE`), and tape/offline stubs to `SIGBUS`-safe `sequential_read` with concurrency caps (`storage_io_cap`); exposed `gribx.probe_storage_medium()` (`StorageMediumInfo`); added `gribx doctor` (runtime memory, storage medium, planner, registry, and zero-C diagnostics) and `gribx probe-remote` (HTTP Range offset/metadata prober), expanding the pure-Rust CLI to 17 subcommands; and added `TtyGuardConfig` interactive TTY preview truncation across `ls`, `dump`, `get-data`, and `probe-remote` (`--all` to disable).
- **Lakehouse Zarr v3 `ManifestStore`, Icechunk commits & STAC v1.0 catalog export (#206)**: added Zarr v3 `GribManifestStore` and `gribx.to_zarr_manifest_store(...)` (supporting local paths, globs, remote URLs, and Kerchunk/VirtualiZarr refs with `backend="auto"|"gribx"|"zarr"|"virtualizarr"`); added transactional `gribx.commit_to_icechunk(...)` (`error`/`overwrite`/`append` modes, `VirtualChunkContainer` configuration, strict missing-chunk checks); and added `GribCatalog.to_stac_item(...)`, `to_stac_items(...)`, and `to_stac_collection(...)` (STAC v1.0 JSON projection with spatial bbox/antimeridian splitting and forecast extension summaries).
- **Upgraded embedded `ecCodes` registry to `2.51.0` & extended PDT/GDT parity (#208)**: compiled `rust/gribx-registry/assets/eccodes-defs.bin.zst` from upstream `ecCodes 2.51.0` (`MT 37/38` Master TablesVersion support), added decoding/concept dispatch for post-processed ensemble re-forecast and atmospheric chemical templates `PDT 4.208–4.212` (`PostProcessedPdtInfo`, `is_pdt_chemical`, `is_statistical_pdt`), and exposed `GDT 3.140` (`Laea`) `resolutionAndComponentFlags`, `iDirectionIncrementGiven`, and `jDirectionIncrementGiven` keys.
- **Ocean wave spectra (`4.99–4.104`), Section `3.1000–3.1200` encoding, `quantize_bits` & `EncodePool` (#209)**: implemented GRIB2 Section 4 encoding for 2D ocean wave spectra (`PDT 4.99–4.102`, explicit bins & formula) and wave period-range (`PDT 4.103–4.104`) templates while cleanly rejecting WMO-reserved `PDT 4.52`; implemented Section `3.1000–3.1200` Grid Definition encoding (`cross_section`, `hovmoller`, `time_section`); added opt-in IEEE-754 mantissa quantization (`quantize_bits`, `quantize_mode="round"|"truncate"`); and added parallel `EncodePool` / `EncodePoolConfig` (`num_threads`, `wavefront_bytes`) across `to_grib` and `GribWriter`.
- **Interactive site Architecture Atlas, promo poster & Read the Docs config (#193, #210)**: added `docs/atlas.html`, `.readthedocs.yaml`, `docs/assets/gribx-promo-poster.jpg`, and scroll-ruler choreography, and updated the Architecture Atlas to reflect `ecCodes 2.51.0`, wave spectra/Section `3.1000–3.1200`, and all 17 CLI subcommands.

### Changed
- **Workspace Rust safety, disallowed-methods & cross-OS/fuzz CI gates (#194)**: enabled workspace `[workspace.lints.rust] unsafe_op_in_unsafe_fn = "deny"` and `[workspace.lints.clippy] undocumented_unsafe_blocks = "deny"`, expanded `clippy.toml` `disallowed-methods` (`std::fs::remove_dir_all`, `std::process::exit`, `std::str::from_utf8_unchecked`, `std::mem::transmute`, `std::env::set_var`), added cross-OS (`macos-latest`, `windows-latest`) and `--all-features`/`--no-default-features`/`fuzz` Clippy Tier 2 + `cargo doc -D warnings` gates, and extended Ruff/mypy coverage to `tools/` and `.github/scripts/`.
- **Build & dependency maintenance (#189, #191)**: split CI `release` (`cgu=4`, no incremental) and `dist` (fat LTO, `cgu=1`, symbol stripping) Cargo profiles, tightened CPD clone gate to `0.3%`, and bumped `proptest` from `1.10.0` to `1.12.0`.

### Fixed
- **Template Section 4 PDT, wave spectra manifest, `doctor --path`, `GribStreamWriter` & IEEE precision + `ecCodes 2.51.0` parity (#212–#216, #222)**: unified Section 4 PDT layout patching onto `compute_grib2_pdt_layout` (rejecting explicit surface overrides on surface-less templates and preventing implicit `0.0` level overrides), added `directionNumber`/`frequencyNumber` dimensions in wave spectra Zarr manifests, plumbed `--path` through `gribx doctor` and `plan_io_budget`, routed `GribStreamWriter` `collect_jump_info=True` through `EncodePool::encode_batch_with_jump_info` (preserving `quantize` options), set `ieee_precision` for `drt == 4`/`50000` (`SubmessageMeta::needs_float64` in DLPack), and updated test parity for `ecCodes 2.51.0` and shared-filesystem execution.
- **WMO `scaleFactor`, GRIB1 row-by-row second-order, custom earth shapes & alternative-row slicing (#217–#220, #223)**: unified WMO GRIB2 sign-magnitude `scaleFactor` (`0x80` sign bit) decoding across `grid.rs` and `projections.rs`; hardened GRIB1 `grid_second_order_row_by_row` (`decode_grib1_second_order_to_ints`) against all-masked rows and mismatched group counts; added `shapeOfTheEarth` `9` and `3`/`7` custom major/minor axes across non-projection and `*_lam` grids (raising `ValueError` instead of coercing to spherical `6`); and wired `plan_submessage_byte_ranges_with_options` through `logical_to_physical_ranges` for alternative-row slicing.
- **Fractional hPa precision for GRIB2 isobaric levels (#221, #224)**: consolidated duplicate `G2Level` fixed-surface logic into single-source `gribx_registry::compute_g2_surface_level`, preserving fractional hPa precision (`v / 100.0`) for `typeOfFirstFixedSurface == 100` (`isobaricInhPa`) while retaining `scale_first == Some(0) && v.abs() < 100.0` `isobaricInPa` compatibility.

## [0.7.1] - 2026-12-19

### Fixed
- **UTF-8 multi-byte escape char-boundary panics (#184, #186)**: fixed `rust/gribx-core/src/filter.rs` (`tokenize`) and sibling `rust/gribx-defc/src/parser.rs` (`Cursor::parse_quoted`) to decode full UTF-8 scalars via `.chars().next()` and advance by `len_utf8()` after `\` inside quoted strings (including escaped newlines and trailing backslashes), eliminating char-boundary panics and reporting accurate Unicode scalars on unexpected characters.
- **Untrusted codec dimensions & group-count OOM guards (#185, #186)**: validated channel/alpha count, image dimensions (`n_vals..=n_points`, capped by shared `MAX_J2K_SAMPLES`), and bit depth before calling `hayro-jpeg2000` decode in `decode_grib2_jpeg2000`; tightened `png::Limits` and validated IHDR dimensions and output buffer size before allocating in `decode_grib2_png`; and bounded `ngroups <= n_vals` (`num_groups <= expected_coded` in GRIB1) with checked descriptor byte-size arithmetic before allocating in `decode/grib2.rs`, `decode/jump.rs`, `decode/legacy_packing.rs`, and `decode/grib1.rs`.

### Security
- **Production Rust safety guardrails, property testing & fuzzing harness (#182, #183)**: added two-tier Clippy safety gates (`--all-targets` plus panic-free production `--lib --bins` checks), module-level `#![cfg_attr(not(test), deny(...))]` bounds/overflow/cast lints on `bitstream.rs`, `archive.rs`, `validate.rs`, and `j2k/`, a 10-property `proptest` invariant suite (`rust/gribx-core/tests/property_invariants.rs`, dev-dependency only with zero wheel impact), a standalone `fuzz/` crate with 5 `cargo-fuzz` targets, and CI diff guards banning newly added bare `#[allow(clippy::<safety_lint>)]` under `rust/`.

## [0.7.0] - 2026-12-15

### Fixed
- **Decoders, codecs & encoders (#85–#163 across #165, #166, #172, #174)**: fixed CCSDS `DATA_PREPROCESS=0`, JPEG2000 bounds/midpoint & `20–24`-bit routing to pure-Rust `j2k`, GRIB1 `spectral_complex`, Template `5.3` `63–64`-bit SPD, Template `5.200` RLE, second-order/complex/matrix/`JumpInfo`/PCRD budget edge cases, scaling bounds, PDT `4.8`/`4.11` templates, and streaming writer wavefront handling.
- **Grids, projections, CF CRS & spatial extraction (#85–#163 across #169, #170, #171)**: fixed rotated/stretched grids, GRIB1 grids, triangular/Miller/Transverse Mercator projections, CF CRS attributes, SpaceView aspect/CRS, Polytope longitude wrapping & projected scan order, polar-cap boundary probes, pre-1970 epochs, NaN/filter parity, pole-row `SelfValues`, and spherical-cap/HEALPix bounds.
- **Headers, PDTs, local Section 2, registry & time math (#85–#163 across #167, #173)**: fixed GRIB1/GRIB2 header scanning, PDT layouts, Section 4 PDT mutations, local Section 2 parsing, validation & concept parity, O(1) time math, and switch lowering.
- **xarray, catalog, remote, planner, filter & CLI (#85–#163 across #164, #168, #175, #176)**: fixed `extra_coords`, filtered pickle/`FieldList`, `jPointsAreConsecutive`, `open_mfdataset`, scoped resource budget propagation, HPC CPU/lease/wavefront planning, multi-field/2D remote slicing, SQL compilation, CLI multi-field `set`, and filter/MARS/GRIB1/compare/info/fallback edge cases.

### Performance
- **Zero-unsafe decode, encode & planner acceleration (#177–#180)**: added `FastBitReader`, slice-iterated `ComplexI64Sink`, and fused `ComplexSpdScaledSink` for Complex `5.2`/`5.3` & unaligned Simple `5.0`, fused CCSDS `5.42` unpacking, batched bit writers, vectorizable scan, CCSDS convexity, peeled J2K DWT, cached OS/cgroup topology in `planner.rs` (~7x–8x faster `probe_system_memory`/`plan_io_budget`), and unified decode/encode dynamic wavefront scheduling (`1.3x–3.0x` faster on ERA5 `721x1440` Complex/CCSDS/Simple-12 encode & decode with bit-exact parity and `0` CPD clones).

### Changed
- **Upgraded `hayro-jpeg2000` to `0.6.0` (#82)**: adapted `DecodeSettings` via a shared `hayro_decode_settings` helper in `rust/gribx-core/src/decode/codecs.rs`.
- **Repository engineering guardrails (#179)**: added `AGENTS.md` codifying zero-clone reuse, dynamic planner invariants, and `--release` A/B benchmark gates.
- **Version-free launch promo video & demo GIF**: refreshed `docs/assets/gribx-promo.mp4` and `docs/assets/gribx-demo.gif` to a version-free evergreen cut reflecting the dynamic resource planner and 15 pure-Rust CLI subcommands.

## [0.6.3] - 2026-12-14

### Changed
- **Cross-module Python & Rust deduplication (#79, #83)**: extracted shared GRIB query/index/source utilities (`src/gribx/_query_utils.py`, consolidated `remote.py` & `hypercube.py` helpers), unified pure-Rust encoder scanning/scaling/bitmap/grid helpers (`rust/gribx-core/src/encode/common.rs`) and RLE/reconstruct/fallback decode helpers, centralized PyO3 GIL-release/buffer shims in `rust/gribx-py/src/ffi.rs` (`OutputBuf` + `detach_dyn`), removed dead `#[allow(dead_code)]` code in `projections.rs`, and trimmed built-in CPD duplication across all 86 source files from `1.20%` (43 clones) to `0.00%` (`0` clones).
- **Thread-budget enforcement & lean PyO3 boundary (#79, #83)**: removed redundant `rayon` from `rust/gribx-py/Cargo.toml`, moved multi-file/batch parallelism into `rust/gribx-core` (`open_and_resolve_files_parallel`, `open_catalog_sources_parallel`, `get_or_build_jump_plan`, `decode_ranges_batch`) guarded by `run_with_scoped_threads` and `#[cold] install_in_capped_pool`, and forbade unguarded `Python::detach` calls via `clippy.toml` (`-D clippy::disallowed_methods`).
- **Architectural CI guardrails & faster verification (#79, #83)**: added `tools/check_ci_guardrails.py`, `tools/fast_verify.py`, and `tests/test_ci_guardrails.py`; enabled Ruff `TID251` banned-imports checks outside exempted lazy-load modules; and wired `cargo-nextest`, Python 3.10+3.12 `mypy`, wheel `py.typed`/`.pyi` verification, and `security.yml` lockfile checks into CI.
- **Expanded downstream `upstream-watch` Track B monitoring (#80, #81)**: added multi-branch tracking (`watch_branches`, `branch_baselines`), cycle branch discovery (`branch_pattern`), `html_tarball` release checks (MPI-M CDO), dash-revision SemVer comparisons, and `Source-Drift Digest` reporting across `ecmwf-ifs/openifs` (`CY49R1`), `esmf-org/esmf`, `pangeo-data/xESMF`, `mpimet/cdo`, `TEOS-10/GSW-Python`, `TEOS-10/GSW-C`, and `xgcm/xgcm`, backed by `tests/test_upstream_watch.py`.

### Performance
- **Targeted size/speed tuning & zero core I/O regression (#79, #83)**: scoped `opt-level = "s"` to cold binding/table crates (`pyo3`, `numpy`, `gribx-defc`, `gribx-registry`) while keeping core encode/decode crates at `opt-level = 3` and full `strip = "symbols"`, preserving `<3 MiB` self-contained wheels (`2.98 MiB` Linux `cp312`) with zero `.symtab`/`.strtab` bloat and no core read/write throughput regression.

## [0.6.2] - 2026-12-08

### Added
- **Dynamic OS/cgroup/HPC resource planner & safe `FullPos` interoperability (#76, #77)**: zero-subprocess `gribx.probe_system_memory()` (Linux `/proc/meminfo`, `/proc/self/status`, nested cgroup v1/v2, Slurm/PBS/LSF/SGE, sysfs physical cores & NUMA; macOS `libSystem` incl. `compressed_bytes`; Windows `kernel32` + `JobObjectExtendedLimitInformation` + beyond-EOF `LockFileEx`), overflow-safe `u128` `plan_io_budget`, `plan_worker_pool`, closed-loop `adjust_io_wavefront` (`"shrink" | "hold" | "coalesce"`), `shared_mmap_bytes` vs. `extra_private_bytes` accounting, `prefer_physical_cores` & `numa_aligned` snapping, configurable safety thresholds (`low_ram_ceiling_bytes` 32 GiB default / `0` disables, `ultra_low_ram_ceiling_bytes` 4 GiB default downshift-to-1 / `0` disables, `max_wavefront_bytes` 48 MiB default, `GRIBX_MAX_DEFAULT_WORKERS` 16 default, `min_worker_budget_bytes` 64 MiB default), opt-in OS-file-lock cooperative `HostLease` ledger (`acquire_host_lease`, `active_host_leased_bytes`), sync/async `gribx.resource_budget(...)` supporting duck-typed `FullPos` `WorkerPoolPlan`/`StreamRegridPlan` dicts & `@dataclass` objects without double-dividing `per_worker_budget_bytes`, shared env guards (`GRIBX_*` -> `SKYBORN_*` -> `FULLPOS_*`, `RAYON_NUM_THREADS`), `plan_dataset_chunks` / `chunks="plan"`, `GribIndex.estimate_working_set_bytes`, `GribWriter.estimate_buffer_bytes`, `ExtractionIterator(batch_size="auto")`, adaptive remote HTTP Range window, and hot-path wiring into `decode_batch`, `encode`, `GribWriter`, `filter_grib`, `repack_grib`, `compare_grib_files`, `catalog`, and `validate`.

### Performance
- **Low-footprint planner & bounded decode/write memory**: zero external dependencies added (`Cargo.lock` external crates unchanged; `+99.41 KiB` Linux `cp312` wheel delta); zero eager imports of `numpy`/`xarray`/`dask`/`aiohttp`/`httpx` (`21.52 MiB` fresh-process `probe_system_memory()` RSS; `542.8 µs` probe / `9.03 µs` `resource_budget` enter+exit / `1.85 µs` `estimate_working_set_bytes`); tight `resource_budget(24 MiB, wf=4 MiB)` lowers decode `VmHWM` by `36.86 MiB` (`274.70 MiB -> 237.84 MiB`) while preserving `MADV_DONTNEED` page release and `-6.1%` / `-32.1%` faster large-batch decode/write.

### Changed
- **Test naming normalization (`e0c0b44`)**: normalized test file names and internal process identifiers across `tests/` to descriptive functional names.

## [0.6.1] - 2026-12-07

### Added
- **Raw byte-range selective GRIB downloader (#74)**: added `download_remote_grib` and `download_remote_grib_async` supporting `filter_by_keys` (combinations of `shortName`/`param`, `paramId`, `dataDate`/`date`, `dataTime`/`time`, `step`/`stepRange`, `typeOfLevel`/`levtype`, `level`/`levelist`, `number`, per-key callables, and callable entry predicates), `(offset, length)` submessage span deduplication, `coalesce_ranges` merging, default `allow_env_proxy=False`, external `aiohttp`/`httpx` `session=` or `fetcher=` injection, `O(max_chunk_bytes)` bounded-memory streaming atomic file writes, `GRIB...7777`/Header/Strict validation, and 13-key transfer telemetry (`matched_messages`, `written_bytes`, `downloaded_bytes`, `full_object_bytes`, `bytes_saved`, `savings_ratio`, `range_requests`, `ranges_before_coalesce`).
- **Sidecar-free remote index & header probing (#74)**: added `probe_remote_index` / `probe_remote_index_async` and unified `index_text`, `entries`, `stride_bytes` (`int | "auto"` with `O(log N)` regular-structure discovery, anchor checks, and zero-padding stripping), and `header_probe=True` support across `open_remote`, `open_remote_async`, `download_remote_grib`, and `download_remote_grib_async`.

### Fixed
- **Cloud HTTP Range & alias compatibility (#74)**: added `<stem>.index` discovery before `.grib2.index` fallback (ECMWF Open Data), automatic AWS S3 `301` (`x-amz-bucket-region`) host rewriting with per-client caching, bounded exponential backoff + jitter (`max_retries`, `retry_backoff`, capped `Retry-After`) for transient HTTP `429`/`500`/`502`/`503`/`504` and socket resets while keeping `TimeoutError`/`404`/`SSLError`/DNS failures non-retriable, and prevented `open_remote*` from re-filtering already-matched message chunks with index-level aliases (`param`/`levtype`, NOAA `TMP`/`mb`).
- **Test portability across ecCodes installations**: derived `ifs_samples` paths dynamically for filesystem-backed `libeccodes` (`test_templates_5_50000_5_50001_and_5_50002_parity`), gated strict 16-bit lossy JPEG2000 oracle parity when `libeccodes` links legacy `libjasper` (`test_pure_rust_j2k_lossy_and_validation`), and skipped corpus oracle parity cleanly when `eccodes != 2.50.x`.

### Performance
- **Zero-NumPy/zero-xarray remote download & probe startup**: moved `numpy` and `xarray` imports out of top-level `gribx.remote` so `download_remote_grib*`, `probe_remote_index*`, and `parse_index` keep heavy scientific dependencies unloaded.

## [0.6.0] - 2026-12-06

### Added
- **Transparent compressed GRIB output & multi-process Rust progress bar (#67, #71)**: added `compression` (`"auto"`, `"none"`, `"gzip"`, `"zstd"`), `compression_level`, and pure-Rust stderr `progress` (`bool | "auto" | "tty" | "line" | "off" | callable` plus `GRIBX_PROGRESS` override) across `GribWriter`, `to_grib`, `repack_grib`, `filter_grib`, and CLI (`copy`, `filter`, `repack`, `set`). Single `write_all` atomic frames (`< PIPE_BUF`), zero-import child-process checks, HPC rank env detection, and `ACTIVE_PROGRESS_BARS` concurrency downgrading keep concurrent multi-process/multi-thread runs free of `\r` clobbering or torn lines.
- **Pure-Rust `gribx info` summary CLI & `info_grib()` (#68, #69)**: added `gribx info` (`ncdump -h` / `cdo sinfon`-style summary for GRIB files and archives with `--where`, `--json`, `-o/--output`) and `gribx.info_grib()` with zero `numpy`/`xarray`/`pandas` import overhead, expanding the pure-Rust CLI to 15 subcommands.
- **Native Linux `aarch64` (`manylinux2014_aarch64`) wheels**: expanded Linux wheel builds onto native `ubuntu-24.04-arm` runners (`quay.io/pypa/manylinux2014_aarch64:latest`) and `CI/python-test` (`ubuntu-24.04-arm`), growing the release matrix to 30 prebuilt wheels across 5 platforms × `cp310`–`cp315`.

### Performance
- **Truly lazy zero-`pread` `GribCatalog.query()` & archive container cataloging (#66, #70)**: kept `GribCatalog.query()` SQLite-only so querying returns a lazy `FieldList` without calling `open_catalog_sources` or reading GRIB bytes until array decoding, alongside transparent `.zip`/`.tar`/`.grib.gz`/`.grib.zst` archive container discovery and indexing.
- **Lean `zstd` static linkage**: disabled unused `zstd` default features (`legacy`, `zdict_builder`, `arrays`) in `Cargo.toml` to keep `--profile dist` wheels compact without sacrificing runtime compression/decompression throughput.

### Changed
- **Drop EOL Python 3.9 & complete PEP 561 typing (#65, #72)**: bumped `requires-python` to `>=3.10`, updated Ruff (`py310` + `UP`) and CI `mypy src/gribx` static checking, added `src/gribx/py.typed` (packaged inside built wheels), synced `src/gribx/_gribx_rs.pyi` to 1:1 runtime parity, preserved `from __future__ import annotations` lazy imports across `src/gribx/`, and added `@overload`/`Literal` return precision on multi-return public APIs.

## [0.5.0] - 2026-12-06

### Added
- **Streaming `GribWriter` & multi-message file-path template cloning (#53, #62)**: pure-Rust streaming `GribWriter` (`BufWriter<File>`, context-manager atomic `.tmp` replacement, append mode `mode="ab"`/`append=True`, `write`, Rayon-parallel `write_batch`, zero-copy `write_array` for `xarray.DataArray`, raw `write_message`, and on-the-fly `JumpInfo` collection) plus file-path multi-message `template` cloning, `variables=`, and `append=` support in `to_grib`.
- **Opt-in SQLite `GribCatalog` & `gribx catalog` CLI (#54, #64)**: persistent directory catalog `gribx.GribCatalog` (`build`, `open`, incremental `update` via `(file_path, mtime_ns, file_size)` fingerprinting, SQL-pushed `query` returning a lazy `FieldList`, `query_rows`, `open_dataset`, `open_datasets`, `decode_ranges`, `count`, `files`, `stats`, and MARS/where predicate compilation) backed by a Rayon-parallel Rust scanner, plus `gribx catalog` (`build`, `update`, `ls`, `query`), expanding the pure-Rust CLI to 14 subcommands.
- **Transparent compressed & archive GRIB reading (#55, #63)**: magic-byte container detection (`ContainerKind`) and transparent reading of `.zip` (Store zero-copy `MmapSlice` & Deflate, ZIP64), `.tar` (POSIX USTAR/PAX/GNU), `.grib.gz` (single & multi-member gzip), `.grib.zst` (standard & seekable zstd frames), and nested `.tar.gz`/`.tar.zst` across `GribIndex.open`, `open_dataset`, `open_datasets`, `open_fieldlist`, `filter_grib`, `validate_grib_files`, and CLI commands, with automatic non-GRIB sidecar skipping and `GRIBX_MAX_ARCHIVE_BYTES` decompression-bomb protection (reusing workspace `flate2`/`zstd`/`crc32fast`).
- **Optional CF-1.8 `grid_mapping` / CRS coordinate injection (#56, #61)**: opt-in `cf_grid_mapping=True` across `open_dataset`, `open_datasets`, `open_mfdataset`, and `xr.open_dataset(..., engine="gribx", backend_kwargs={"cf_grid_mapping": True})`, synthesizing CF-1.8 `crs` scalar coordinates with `grid_mapping_name`, projection/ellipsoid attributes, and ISO 19162 WKT2 `crs_wkt` for `latitude_longitude`, `rotated_latitude_longitude`, `lambert_conformal_conic`, `polar_stereographic`, `mercator`, `lambert_azimuthal_equal_area`, `albers_conical_equal_area`, `transverse_mercator`, `vertical_perspective`, `orthographic`, and `healpix` while preserving default behavior unchanged.

### Performance
- **Linux `MADV_WILLNEED` page-range prefetching (#58, #59)**: Linux-only coalesced page-aligned `MADV_WILLNEED` advisory prefetching in `GribIndex` for batch decoding, single large-message (`>= 16 KiB`) decoding, and strict validation to reduce cold mmap/NFS page-fault stalls, remaining a compile-time no-op on macOS and Windows.

### Fixed
- **xarray `GRIB_missingValue` & GRIB1 MARS `ldn=17`/`ldn=23` parity (#57, #60)**: aligned xarray DataArray `GRIB_missingValue` attribute to `MISSING_VALUE_INDICATOR` (`float32` max, matching `cfgrib`), fixed GRIB1 ECMWF local definition `ldn=17` (SST/sea-ice) so `totalNumber` is not spuriously populated, and added GRIB1 `ldn=23` (`number` and `totalNumber`) parsing.

### Changed
- Updated `README.md`, `ARCHITECTURE.md`, `CHANGELOG.md`, bilingual documentation site (`docs/`), and the 1080p60 launch promo film & demo GIF for `v0.5.0`.

## [0.4.0] - 2026-12-05

### Added
- **Lazy `FieldList` & `Field` collection layer (#43, #46)**: added `gribx.open_fieldlist`, `FieldList` (`from_files`, `from_bytes`, `from_grib_index`, `sel`, `isel`, `order_by`, `group_by`, `unique_values`, `batched`, `to_numpy`, `to_grib`, `to_xarray`, `to_datasets`), `Field`, and `concat_fieldlists` alongside `gribx.open_fieldset`, featuring lazy virtual message handles, Rust `build_field_index` `sel()` predicate pushdown, `GribIndex` reuse in `to_xarray`/`to_datasets`, and zero-copy passthrough `to_grib` streaming.
- **Polytope polygon, 4D trajectory & sparse `HEALPix`/`reduced_gg` extraction (#40, #49)**: added `gribx.extract_polygon`, `gribx.extract_trajectory`, `ExtractionIterator`, `ExtractedRecord`, and `GridHashMismatchError` with native sparse `HEALPix` (`3.150`) and `reduced_gg` slicing, coalesced `JumpPlan` byte-range decoding, and streaming `expected_grid_hash` (`md5GridSection`) validation.
- **`ByteRangeSource`, remote bitmap jump & opt-in `JumpInfo`/`JumpStats` (#39, #51)**: introduced the pure-Rust `ByteRangeSource` positioned/remote/chunked byte-range I/O trait (`PositionedFileSource`, `ChunkedRangeSource`, `RemoteRangeSource`, `CountingRangeSource`), cold Section 6 / GRIB1 BMS bitmap handling in `GribJump`, opt-in `JumpInfo` sidecars (`jump_info`, `build_jump_infos`, `JumpInfo.sidecar_to_json`/`sidecar_from_json`) and `JumpStats` telemetry (`open_remote_with_stats`, `open_remote_async_with_stats`, `to_virtual_references(..., jump_info=...)`).
- **Compact valid-values bitmaps & pure-Rust Arrow C Data Interface (#41, #47)**: added zero-NaN-padding `decode_compact`, `decode_masked`, `compact_to_masked_array`, `decode_arrow`, and `GribArrowArray` (`__arrow_c_schema__`, `__arrow_c_array__`, `from_compact`, `to_masked`, `to_numpy`) plus `GribIndex.decode_one_compact`, `GribIndex.decode_ranges_compact`, `GribIndex.decode_arrow`, and `GribIndex.decode_ranges_arrow` for zero-copy Arrow interop.
- **Pure-Rust `check_grib`/`validate` & native MARS query syntax (#44, #48)**: added structural and optional Section 7 decode verification via `gribx.check_grib`, `validate_grib_files`, `validate_grib_bytes`, and `gribx validate [--strict]`, plus native MARS query syntax (`date=YYYYMMDD/to/YYYYMMDD/by/N`, `levelist=500/850`, `param=t/u`, `levtype=pl`/`sfc`/`ml`/`pt`/`pv`) across `-w`/`where` and `filter_by_keys`.
- **GRIB2 `5.50000` (`spectral_ieee`) & GRIB1 `grid_ieee` / `grid_second_order` encoders (#45, #50)**: implemented native Rust encoding for GRIB2 Template `5.50000` (`spectral_ieee`, 32/64-bit) and GRIB1 `grid_ieee` (`32`/`64`-bit) and `grid_second_order` (including `orderOfSPD` and boustrophedonic ordering) across `encode_grib1_message`, `encode_grib2_message`, `to_grib`, `filter_grib`, and `repack_grib`.
- **`JumpPlan`-accelerated `nearest_points` & expanded pure-Rust CLI (#42, #52)**: added `gribx.nearest_points` (spherical k-NN with partial-range `JumpPlan` decode, optional `lsm` land-sea mask, and `return_stats`) and six new zero-subprocess CLI subcommands (`nearest`, `count`, `set`, `get-data`, `stats`, `to-netcdf`) with atomic output writes.

### Fixed
- **Cross-PR integration hardening (#46–#52)**: fixed `nearest_points` Section 6 / GRIB1 BMS bitmap decoding on masked grids, aligned CLI MARS `-w` expression translation across subcommands, and updated CI wheel budget parity gates.

### Performance
- **Zero-precision-change Python hot-path speedups**: added lazy per-key column caching (`dict.fromkeys`), O(1) `_key_to_col` lookups, and single-pass `partition_by` in `GribFieldIndex`; added O(1) full-axis & contiguous `slice` bypasses and O(K) direct dict lookups in `GribxOnDiskArray`; reused `md5GridSection` shapes in `FieldList.to_numpy`; pre-compiled MARS matchers in `remote._finalize_entries`; indexed waypoint lookups in `extract_trajectory`; and hoisted loop-invariant coordinate conversions in `writer._build_messages_for_var` (cutting `ERA5 O320`/`SH` `open_dataset` latency by 33%–41% and hypercube assembly by 2.2x–4.6x with bit-exact parity).

### Changed
- Updated `README.md`, `CHANGELOG.md`, bilingual documentation site (`docs/`), and the 1080p60 launch promo film & demo GIF for `v0.4.0`.

## [0.3.2] - 2026-12-05

### Added
- **Extended GRIB2 template `key_overrides` (#34)**: expanded binary Section 1 (`tablesVersion`, `localTablesVersion`, `significanceOfReferenceTime`, `productionStatusOfProcessedData`, `typeOfProcessedData`), Section 2 MARS (`localDefinitionNumber`, `marsClass`/`class`, `marsType`/`type`, `marsStream`/`stream` via reverse registry lookup, `experimentVersionNumber`, skipping TIGGE/UERRA/CRRA/DestinE prefixes), and Section 4 (`typeOfGeneratingProcess`, `backgroundProcess`, cutoff hours/minutes, second fixed surface / layer overrides, ensemble keys + PDT `4.0→4.1` & `4.8→4.11` promotion) patching while keeping untouched bytes verbatim; added strict validation raising explicitly on unsupported/read-only `key_overrides` across `encode_grib2_message`, `encode_grib1_message`, `write_grib2_messages`, `encode_grib2`, and `to_grib`.
- **Pure-Rust GRIB1 `reduced_gg`, `sh`, and template cloning (#35)**: added GRIB1 reduced Gaussian (`drt=4` with `pv`/`pl` and bitmap), spherical harmonics (`drt=50` with `spectral_simple` and `spectral_complex`), and `encode_grib1_from_template` (cloning Section 1 local bytes and Section 2 GDS verbatim, inheriting packing/scale parameters with `bpv=0` non-constant safety promotion, and wiring through `encode_grib1_message`, `encode_grib2_message(..., edition=1)`, and `to_grib(..., edition=1, template=...)`).
- **Pure-Rust ECMWF `grid_second_order` (`5.50001` / `5.50002`) encoder (#36)**: implemented native Rust `5.50001` and `5.50002` encoding (`orderOfSPD` `0/1/2`, optional boustrophedonic odd-row scanning on regular & reduced grids, NaN bitmaps, and O(N) greedy group partitioning), wired `packing="grid_second_order_50001"` / `"grid_second_order_50002"` and enabled seamless `packing="template"` / `None` inheritance on `5.50001`/`5.50002` templates while preserving `packing="grid_second_order"` -> WMO `5.3`.
- **Remaining `<1%` `cfgrib` read-key & complex-packing missing parity (#37)**: added zero-heap-allocation lazy `count_grib2_complex_missing` / `exact_number_of_missing` for GRIB2 `5.2`/`5.3` embedded missing values (`missingValueManagementUsed != 0`, `bitMapIndicator == 255`), exposed 17 additional header/derived keys (`editionNumber`, `stepRange`, `tablesVersion`, `table2Version`, `localTablesVersion`, `significanceOfReferenceTime`, `productionStatusOfProcessedData`, `typeOfProcessedData`, `generatingProcessIdentifier`, `backgroundProcess`, `typeOfGeneratingProcess`, `missingValueManagementUsed`, `primaryMissingValueSubstitute`, `secondaryMissingValueSubstitute`, `numberOfCodedValues`, `PLPresent`, `PVPresent`), and wired strict `errors="raise"/"warn"` validation for unknown `read_keys` in `open_dataset`.

### Performance
- **Copy-and-diff bulk metadata construction (#37)**: added `PyMetaCache::prev` template snapshot reuse (`PyDict_Copy` + minimal changed-field patching) in `GribIndex::metadata()`, eliminating empty-dict resize cascades and cutting 2,192-message ERA5 O320 `metadata()` latency by **52.9%–67.4%** vs `v0.3.1` while maintaining exact type/value parity with `meta_one()`.

## [0.3.1] - 2026-12-05

### Added
- **Bitmap & projected metadata parity (#29)**: exposed `bitmapPresent` (`0`/`1`) and `numberOfMissing` (`int`) in Rust `SubmessageMeta`, PyO3 `submessage_meta_to_pydict`, `read_keys`, and Tier-2 `filter_by_keys` pushdown (O(1) via GRIB2 Section 5/6 with GRIB1 BMS and indicator `254` reuse support); added raw WMO `projectionCentreFlag` (`0`/`128`) and aligned `DiInMetres`, `DjInMetres`, and `orientationOfTheGridInDegrees` for `mercator` and `polar_stereographic` grids while preserving backward-compatible `DxInMetres`/`DyInMetres`/`LoVInDegrees` keys.
- **Template-cloning Section 1/4 overrides, packing inheritance & multi-submessage `sub_index` (#30)**: extended `encode_from_template`, `encode_grib2_message`, `write_grib2_messages`, `encode_grib2`, and `to_grib` with binary Section 0/1/4 header patching (`centre`, `subCentre`, `generatingProcessIdentifier`, `dataDate`, `dataTime`, `paramId`/`shortName`, `typeOfLevel`, `level`, `stepRange`, `startStep`/`endStep`/`stepType`, PDT `0↔8` and `1↔11` transitions preserving `pv`) while keeping Section 2 and Section 3 bytes bit-for-bit verbatim; added `packing=None`/`"template"` inheritance (with constant-template `bpv=0` non-constant safety promotion to `16`-bit and clear errors for decode-only DRTs `5.50000`–`5.50002`) and `sub_index` selection on multi-submessage bundled templates.
- **O(1) projected corner auto-derivation in `yx` layout (#31)**: `to_grib` automatically derives missing `latitudeOfFirstGridPointInDegrees` / `longitudeOfFirstGridPointInDegrees` (and last-corner lat/lon where required, e.g. `mercator`, plus exact inverse spherical rotation for `rotated_ll`) from 2D `latitude`/`longitude` coordinates (handling `(x, y)` transposes, WMO `[0, 360)` longitude normalization, explicit `GRIB_*` preservation, and single-call batched `dask.compute(...)` for lazy coordinates without full-grid materialization).

### Fixed
- **Template write default preservation (#30)**: prevented `to_grib(..., template=...)` from injecting synthetic fallback defaults (`20240101`, `"ecmf"`, `"surface"`, `step=0`, `level=0`) over untouched template headers and preserved `float64` precision when `bits_per_value=None`.
- **Cross-platform wheel matrix parity (#32)**: aligned macOS (`arm64`, `x86_64`) and Windows (`win_amd64`) release wheel matrices with Linux (`cp39`–`cp315`, 28 wheels total) using `uv --managed-python`, added explicit 28-wheel and `<= 2.5 MiB` parity gates in `.github/workflows/build-wheels.yml`, and added Python `3.9` to `.github/workflows/ci.yml`.

## [0.3.0] - 2026-12-04

### Added
- Pure-Rust Bi-Fourier complex packing (`5.53`, ALADIN/AROME) and Bi-Fourier LAM grids (`3.61`–`3.63`, elliptic/rectangular/diamond truncation) with exact `max_abs = 0.0` parity vs `ecCodes 2.50.0` (#23).
- Legacy & edge GRIB2 packings (`5.1` simple matrix, `5.40000`/`5.40010` legacy JPEG2000/PNG aliases, `5.50000` `spectral_ieee`, `5.50001`/`5.50002` `grid_second_order` including boustrophedonic ordering) and `33..=64-bit` Simple/Complex decoding & encoding (#24).
- Pure-Rust radar azimuth-range (`3.120`), icosahedral triangular (`3.100`), cross-section (`3.1000`), and Hovmöller (`3.1100`–`3.1200`) grids (#22).
- Remaining ecCodes GRIB2 & GRIB1 grids/projections (`3.4`/`3.5`, `3.13`/`3.23`/`3.33`, `3.53`, `3.110`, `3.130`, GRIB1 `13`/`80`/`192.78`/`192.98`/`193.98`/`6`/`7`/`9`) (#25).
- Specialized Section 4 PDTs (`4.51`–`4.91`) and Section 2 / GRIB1 MARS local-use metadata (`mars.*` keys and `definitions_path` overlay support) (#26).
- Read-only `Dataset.sizes` property on `gribx.hypercube.Dataset` and top-level zero-plugin-scan `gribx.open_dataset(path, filter_by_keys=...)` (#27).

### Performance
- Decoupled lightweight `GribFile` offsets and two-tier conservative Rust `filter_by_keys` predicate pushdown (#27): `7.5×` faster selective opening and `4.09×` lower peak memory on 2,000-message archives while keeping lazy import Peak RSS at `29.3 MiB`.

### Fixed
- Isolated the Dask Distributed pickling test in a clean child subprocess (`tests/test_xarray_dask_chunks_pickle.py`) to eliminate Python 3.12 shutdown `exit 134` aborts in `oracle-parity` CI.

### Changed
- Updated `ARCHITECTURE.md`, `README.md`, bilingual documentation site (`docs/`), and the 1080p60 launch promo film & demo GIF for `v0.3.0`.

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

[Unreleased]: https://github.com/skyborn-org/gribx/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/skyborn-org/gribx/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/skyborn-org/gribx/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/skyborn-org/gribx/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/skyborn-org/gribx/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/skyborn-org/gribx/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/skyborn-org/gribx/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/skyborn-org/gribx/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/skyborn-org/gribx/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/skyborn-org/gribx/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/skyborn-org/gribx/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/skyborn-org/gribx/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/skyborn-org/gribx/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/skyborn-org/gribx/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/skyborn-org/gribx/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/skyborn-org/gribx/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/skyborn-org/gribx/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/skyborn-org/gribx/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/skyborn-org/gribx/releases/tag/v0.1.0
