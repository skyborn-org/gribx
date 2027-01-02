<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/gribx-wordmark-dark.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/gribx-wordmark.svg" alt="GRIBX" height="32" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/gribx-logo.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/gribx-logo.svg" alt="gribx emblem" width="112" height="112" />
  </picture>
</p>

<h1 align="center">gribx</h1>

<p align="center">
  <strong>Pure-Rust GRIB1/GRIB2 reader and GRIB2 writer for NumPy and xarray.</strong><br />
  <sub>Zero <code>libeccodes</code> runtime dependencies, zero <code>.idx</code> sidecar files, and bit-exact WMO parity.</sub>
</p>

<p align="center">
  <a href="https://pypi.org/project/gribx/"><img src="https://img.shields.io/pypi/v/gribx?style=flat-square&color=1E6AF5" alt="PyPI" /></a>
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/ci.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/security.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/build-wheels.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://gribx.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-0D4F8B?style=flat-square" alt="docs: Read the Docs" /></a>
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-101014?style=flat-square" alt="macOS · Linux · Windows" />
  <a href="https://github.com/skyborn-org/gribx/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://gribx.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="#highlights">Highlights</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#supported-formats">Supported Formats</a> ·
  <a href="#skyborn-ecosystem">Ecosystem</a> ·
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/gribx-demo.gif" alt="gribx overview — pure-Rust GRIB1/GRIB2 decoder and writer" width="100%" />
</p>
<p align="center">
  <sub><i>26.25 s launch film showcase — <a href="https://github.com/skyborn-org/gribx/blob/main/docs/assets/gribx-promo.mp4">watch 1080p60 MP4 with soundtrack</a></i></sub>
</p>

---

<a id="highlights"></a>
## Highlights

- **Zero `libeccodes` runtime & PEP 561 typed**: Self-contained `<=3.42 MiB` (`3,584,000 B`; `~3.23 MiB` Linux `cp312`) prebuilt wheels for **Linux (`manylinux2014 x86_64 / aarch64`)**, **macOS (`arm64 / x86_64`)**, and **Windows (`win_amd64`)** (Python `>=3.10`), shipping `py.typed` and 1:1 `_gribx_rs.pyi` stubs with an embedded **`ecCodes 2.51.0`** WMO & MARS parameter registry (`MT 37/38`, `PDT 4.208–4.212`, `GDT 3.140` resolution flags); depends only on `numpy` and `xarray`.
- **Zero `.idx` sidecars, `StorageMedium` routing & Linux `MADV_WILLNEED`**: Scans GRIB1/GRIB2 headers directly in memory with lock-free multi-threaded decoding, dynamic `StorageMedium` probing (`SolidState` `mmap_random` vs. `Rotational` / `NetworkOrTape` `sequential_read` via `probe_storage_medium` and `GRIBX_STORAGE_IO_POLICY`), and Linux-only coalesced `MADV_WILLNEED` page prefetching for cold mmap/NFS reads.
- **Symmetric compressed I/O & streaming `GribWriter`**: Reads `.zip` (Store/Deflate/ZIP64), `.tar` (USTAR/PAX/GNU), `.grib.gz`, `.grib.zst`, and `.tar.gz`/`.tar.zst` containers transparently, and writes `.grib.gz` / `.grib.zst` transparently via `GribWriter`, `to_grib` (supporting `Dataset`, `DataArray`, and `DataTree`), `repack_grib`, `filter_grib`, and CLI (`compression="auto"`), with a multi-process-safe pure-Rust progress bar (`progress=True|"auto"|"line"|"off"|callable`, `GRIBX_PROGRESS`), multi-message file-path `template` cloning, template-free `GridSpec` projection builders, opt-in mantissa `quantize_bits` (`"round"` / `"truncate"`), and bounded parallel `EncodePool` (`num_threads`, `wavefront_bytes`).
- **Lazy `GribCatalog`, STAC v1.0 & CF-1.8 CRS injection**: Persistent SQLite directory catalog `gribx.GribCatalog` (`build`, `update`, zero-`pread` lazy SQLite `query`, archive container indexing, `open_dataset`, zero-I/O `to_zarr_manifest_store`, and STAC v1.0 `to_stac_item` / `to_stac_items` / `to_stac_collection` export) backed by Rayon parallel scanning, plus opt-in `cf_grid_mapping=True` synthesizing CF-1.8 `crs` coordinates and ISO 19162 WKT2 `crs_wkt` (including `reduced_gg` `pl` arrays and grid bounds, `equatorial_azimuthal_equidistant`, variable-resolution lat/lon, and Bi-Fourier grids).
- **Lazy `FieldList`, `open_datatree`, `Polytope` & `nearest_points`**: `gribx.open_fieldlist` (and `open_fieldset`) lazy message collections with extended core APIs, `sel()` pushdown, lazy heavy-export delegation, bounded `FieldTable` `repr` previews, and `head()`/`tail()`/`ls()`/`describe()` inspection, `gribx.open_datatree` (`xarray.DataTree` multi-group opening with `GribxBackendEntrypoint.supports_groups = True`) with `values_dtype="auto"` and `disambiguate_unknown=True` for unmapped parameters, user-supplied unstructured `clat`/`clon` coordinates (`GribIndex.set_unstructured_coords`) and ICON vertex/edge pairing, Polytope-style `extract_polygon` / 4D `extract_trajectory` / `ExtractionIterator` on sparse `HEALPix` & `reduced_gg`, and finite-safe `JumpPlan`-accelerated `nearest_points` with optional land-sea mask (`lsm`).
- **Read, jump, Lakehouse Zarr v3 / Icechunk & zero-copy Arrow / DLPack v1.0**: Zero-plugin-scan `gribx.open_dataset(..., filter_by_keys=...)` (`7.5×` faster selective open, forwarding `decode_cf` and `cache` kwargs), `GribJump` + `ByteRangeSource` remote slicing (including partial decode plans for GRIB1/GRIB2 second-order and multi-tile JPEG2000, `JumpInfo` / `JumpStats` via `open_remote_with_stats`, and `HttpRangeSource` / `ObstoreRangeSource` / `FsspecRangeSource` + `sign_aws_sigv4` + `probe_remote_zip`), zero-decode selective raw-byte cloud downloads (`download_remote_grib` / `download_remote_grib_async` with `asyncio.to_thread` offload, inline `index_text`, and `probe_remote_index`), Zarr v3 `BytesBytesCodec` plugins (`Grib1Codec` `"gribx.grib1"`, `Grib2Codec` `"gribx.grib2"`), `GribManifestStore` (with bounded LIFO HTTP keep-alive pooling) & transactional Icechunk commits (`commit_to_icechunk`), compact valid-values bitmaps (`decode_compact`, `decode_masked`), Rayon-parallel pure-Rust Arrow C Data Interface & C Stream (`decode_arrow` / `GribArrowArray` / `decode_arrow_stream` / `extract_points_arrow_stream` / `GribArrowStream.__arrow_c_stream__`), and zero-copy DLPack v1.0 tensor export (`decode_dlpack` / `GribDlpackBuffer` across `float32`, `float64`, `float16`, and `bfloat16` for PyTorch, JAX, and NumPy).
- **Zero-copy chunks, metadata contract & Dask hardening**: `GribIndex.from_chunks` multi-buffer indexing, lightweight Rust prefix `grid_spec()` / `vertical_coords()` APIs (zero `xarray`/`numpy` import), and GRIB-message-aligned `preferred_chunks` with process-safe Dask Distributed pickling.
- **Dynamic resource planner & `FullPos` interoperability**: Zero-subprocess `probe_system_memory()` (OS, cgroup v1/v2, Slurm/PBS/LSF/SGE, NUMA) + `probe_storage_medium()` I/O concurrency caps, overflow-safe `u128` `plan_io_budget` / `plan_worker_pool`, closed-loop `adjust_io_wavefront`, sync/async `resource_budget(...)` (accepting explicit kwargs or duck-typed `FullPos` plans without double-dividing `per_worker_budget_bytes`), `plan_dataset_chunks` / `chunks="plan"`, configurable safety ceilings (`low_ram_ceiling_bytes`, `ultra_low_ram_ceiling_bytes`, `max_wavefront_bytes`) with shared `GRIBX_*` / `SKYBORN_*` / `FULLPOS_*` env vars, opt-in OS-file-lock `HostLease`, and `GribIndex.estimate_working_set_bytes` / `GribWriter.estimate_buffer_bytes`.
- **Zero-subprocess CLI, `check_grib`, TTY guards & MARS syntax**: 18-command pure-Rust `gribx` CLI (`info`, `ls`, `dump`, `copy`, `filter`, `compare`, `repack`, `nearest`, `count`, `set`, `get-data`, `stats`, `to-netcdf`, `from-netcdf`, `validate`, `catalog`, `doctor`, `probe-remote`) with structured `--json` stderr error envelopes and interactive TTY preview caps (`--all` to override), `gribx.check_grib` structural/strict validation, and native MARS query syntax (`date=.../to/.../by/...`, `levelist`, `param`, `levtype`).
- **Bit-exact WMO codecs, encoders & projections**: Verified `max_abs = 0.0` across full GRIB1/GRIB2 read & write codecs (`<=64-bit` Simple/Complex, `5.1` Matrix, `5.40` JPEG2000, `5.53` Bi-Fourier ALADIN/AROME, `5.50000` `spectral_ieee`, GRIB1 `grid_ieee` & `grid_second_order`), radar `3.120`, icosahedral `3.100`, cross-section/Hovmöller `3.1000`–`3.1200` encoding, and PDTs `4.51`–`4.91`, wave spectra `4.99`–`4.104`, & `4.208`–`4.212` + MARS Section 2.

---

<a id="benchmarks"></a>
## Benchmarks

Measured on multi-grid GRIB files (`465 MiB` to `3.63 GiB`, 26-core Intel Xeon Gold 5320, Linux `x86_64`, 26 threads):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/benchmarks.svg" />
    <img src="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/benchmarks.svg" alt="GRIB benchmarks: gribx vs cfgrib wall-clock time and peak memory" width="100%" />
  </picture>
</p>

| Mode & Size | `gribx` | `cfgrib` Cold | `cfgrib` Warm (`.idx`) | Peak RSS | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `open_datasets` · `3.63 GiB` (4,392 msgs) | **`2.61 s`** | `99.85 s` | `68.87 s` | `7.4 vs 8.0 GiB` | **`38.3×`** |
| `open_datasets` · `1.82 GiB` (2,196 msgs) | **`1.47 s`** | `35.89 s` | `17.42 s` | `3.8 vs 4.1 GiB` | **`24.4×`** |
| `open_datasets` · `465 MiB` (549 msgs) | **`0.64 s`** | `13.60 s` | `6.97 s` | `1.1 vs 1.2 GiB` | **`21.4×`** |
| `Raw decode` · `465 MiB` (549 msgs) | **`0.09 s`** | `2.01 s` | — | `max_abs = 0.0` | **`22.3×`** |

---

<a id="quick-start"></a>
## Quick Start

```bash
pip install gribx
```

### Read (`xarray` & Multi-Grid)

```python
import gribx
import xarray as xr

# Zero-plugin-scan fast path (supports .grib/.grib2 as well as .zip, .tar, .grib.gz, .grib.zst)
ds = gribx.open_dataset(
    "forecast_levels.grib.zst",
    filter_by_keys={"typeOfLevel": "isobaricInhPa"},
    values_dtype="auto",         # auto-select float64 when bitsPerValue > 24 or 64-bit IEEE
    disambiguate_unknown=True,   # split colliding unmapped parameters by WMO discipline/category/number
    cf_grid_mapping=True,        # opt-in CF-1.8 crs scalar coordinate + WKT2 crs_wkt
)

# Opt-in persistent SQLite catalog with Rayon parallel scanning, SQL pushdown & STAC v1.0 export
cat = gribx.GribCatalog.build("runs/", "catalog.sqlite")
fl_cat = cat.query(shortName="t", level=500)
stac_col = cat.to_stac_collection(collection_id="era5-runs")
stac_items = cat.to_stac_items(group_by="file")

# Drop-in xarray engine & DataTree multi-group opening
ds_xr = xr.open_dataset(
    "forecast_levels.grib",
    engine="gribx",
    backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},
)
dt = gribx.open_datatree("multi_grid.grib")

# Multi-grid split across mixed grid types and vertical coordinates
datasets = gribx.open_datasets("multi_grid.grib")

# cfgrib-compatible hypercube reader
hc = gribx.open_file("forecast_levels.grib")

# Lazy FieldList, fieldset & MARS-style filtering
fl = gribx.open_fieldlist("forecast_levels.grib").sel(param="t", levtype="pl", levelist=[500, 850])
ds_fl = fl.to_xarray()
ds_fs = gribx.open_fieldset([raw_msg_a, raw_msg_b])

# Lazy GribJump regional slicing, polygon/4D trajectory & nearest-point lookup (with optional LSM)
sub = ds["t"].isel(latitude=slice(10, 30), longitude=slice(20, 50)).load()
poly = gribx.extract_polygon("forecast_levels.grib", [(20.0, 100.0), (45.0, 100.0), (45.0, 130.0), (20.0, 130.0)])
traj = gribx.extract_trajectory("forecast_levels.grib", [(39.9, 116.4, "2024-01-01T00:00:00", 500)])
pts = gribx.nearest_points("forecast_levels.grib", 39.9, 116.4, k=4, lsm="lsm.grib")

# Zero-copy DLPack v1.0 tensor export (float32/float64/float16/bfloat16), Arrow C Data Interface / Stream & compact MaskedArray decode
dl_buf = gribx.decode_dlpack("forecast_levels.grib", 0)  # pass to torch/jax/np.from_dlpack
arrow_arr = gribx.decode_arrow("forecast_levels.grib", 0)
schema_cap, array_cap = arrow_arr.__arrow_c_array__()
arrow_stream = gribx.decode_arrow_stream("forecast_levels.grib")
masked = gribx.decode_masked("forecast_levels.grib", 0)

# Parallel multi-file dataset opening (preserves lazy GribJump & aligned Dask chunks)
mf = gribx.open_mfdataset("runs/era5_*.grib2", parallel=True, chunks="auto")

# Remote HTTP Range pull, Zarr v3 ManifestStore / Icechunk commits & zero-decode selective download
rem, jstats = gribx.open_remote_with_stats(
    "https://example.org/forecast.grib2",
    lat_slice=(20.0, 45.0),
    lon_slice=(100.0, 130.0),
)
store = gribx.to_zarr_manifest_store("runs/era5_*.grib2")
commit = gribx.commit_to_icechunk(store, "icechunk_repo/")
dl_stats = gribx.download_remote_grib(
    "https://example.org/daily_archive.grb2",
    "subset_t_500.grb2",
    filter_by_keys={"shortName": "t", "level": 500},
    stride_bytes="auto",
)

# Lightweight structured grid & vertical metadata (zero numpy/xarray import overhead)
gs = gribx.grid_spec("forecast_levels.grib")
vc = gribx.vertical_coords("forecast_levels.grib")
```

### Filter, Validate, Repack & CLI (`gribx`)

```python
import gribx

# Pure-Rust structural/strict validation, MARS filters, parallel repacking & comparison
report_val = gribx.check_grib("era5_24h.grib2", strict=True)
gribx.filter_grib("era5_24h.grib2", rule_file="split.rules")
gribx.repack_grib("in.grib2", "out_ccsds.grib2", packing="grid_ccsds", bits_per_value=16)
report = gribx.compare_grib("in.grib2", "out_ccsds.grib2", atol=1e-4)
```

```bash
gribx info forecast.grib.zst
gribx doctor --path runs/
gribx probe-remote https://example.org/forecast.grib2 --stride auto -n 10
gribx ls forecast.grib2 -w "date=20240101/to/20240103/by/1,levtype=pl,levelist=500/850,param=t"
gribx catalog build runs/ -d catalog.sqlite
gribx catalog query catalog.sqlite -w "shortName=t,level=500"
gribx validate forecast.grib2 --strict
gribx nearest forecast.grib2 --lat 39.9 --lon 116.4 -k 4 --lsm lsm.grib
gribx count forecast.grib2 -w "shortName=t"
gribx set forecast.grib2 -o patched.grib2 -s centre=ecmf -w "level=500"
gribx get-data forecast.grib2 --skip-missing -n 1
gribx stats forecast.grib2 --json
gribx to-netcdf forecast.grib2 -o forecast.nc
gribx from-netcdf forecast.nc -o roundtrip.grib2 --packing ccsds
gribx repack forecast.grib2 compact.grib2.zst --packing grid_ccsds --bits-per-value 16 --progress
gribx compare forecast.grib2 compact.grib2.zst --atol 1e-4
```

### Write GRIB1 & GRIB2 (`gribx.to_grib`)

```python
import gribx

# Pure-Rust GRIB2 encoding: simple, complex, complex_spatial, ieee, jpeg, png, ccsds, spectral_ieee (5.50000), log_simple, run_length
gribx.to_grib(ds, "output.grib2", packing="ccsds", bits_per_value=16)

# Bundle compatible fields into multi-submessage GRIB2 or write GRIB1 (grid_simple, grid_ieee, grid_second_order, spectral_*)
gribx.to_grib(ds, "bundled.grib2", packing="complex_spatial", bundle_submessages=True)
gribx.to_grib(ds, "legacy.grib1", edition=1, packing="grid_second_order", bits_per_value=16)

# Multi-message file-path template cloning + variable filtering / append mode
gribx.to_grib(ds, "templated.grib2", template="ref.grib2")

# Streaming Rust GribWriter (atomic wb or append ab, write_batch / write_array / write_message),
# mantissa quantization, explicit EncodePool thread/wavefront tuning & 2D wave spectra (PDT 4.99–4.104)
with gribx.GribWriter(
    "streamed.grib2",
    template="ref.grib2",
    packing="ccsds",
    quantize_bits=12,
    num_threads=4,
    wavefront_bytes=16 * 1024**2,
) as writer:
    writer.write_array(ds["t"])

# Also supports cfgrib-style grib_keys passthrough (explicit kwargs take precedence)
gribx.to_grib(
    ds,
    "output_spd.grib2",
    grib_keys={"packingType": "grid_complex_spatial_differencing", "bitsPerValue": 16},
)
```

### Dynamic Resource Planner & `FullPos` Budget Interoperability

```python
import gribx

# Probe host, cgroup v1/v2, HPC scheduler limits, storage medium, and CPU/NUMA topology (zero subprocesses)
mem = gribx.probe_system_memory()
storage = gribx.probe_storage_medium("runs/")
io_plan = gribx.plan_io_budget(message_count=200, points_per_message=1_038_240)
pool_plan = gribx.plan_worker_pool(task_count=16, prefer_physical_cores=True)

# Scope explicit budgets & safety ceilings across decode/write/catalog/filter hot paths
with gribx.resource_budget(
    max_mem_bytes=8 * 1024**3,
    num_workers=4,
    wavefront_bytes=24 * 1024**2,
    low_ram_ceiling_bytes=32 * 1024**3,
    ultra_low_ram_ceiling_bytes=4 * 1024**3,
    max_wavefront_bytes=48 * 1024**2,
):
    ds = gribx.open_mfdataset("runs/era5_*.grib2", parallel=True, chunks="plan")

# Zero-coupling FullPos interoperability: pass a duck-typed WorkerPoolPlan / StreamRegridPlan
# (mapping or @dataclass) directly without double-dividing per_worker_budget_bytes
with gribx.resource_budget(fullpos_plan):
    chunks = gribx.plan_dataset_chunks(("time", "latitude", "longitude"), (120, 721, 1440), geo_ndim=2)

# Pre-flight working-set / write-buffer estimation & opt-in OS-file-lock HostLease
idx = gribx.GribIndex.open("forecast_levels.grib")
est_read = idx.estimate_working_set_bytes()
with gribx.GribWriter("streamed.grib2") as writer:
    est_write = writer.estimate_buffer_bytes(message_count=24, points_per_message=1_038_240)
with gribx.acquire_host_lease(2 * 1024**3, label="worker-0"):
    active_bytes = gribx.active_host_leased_bytes()
```

Environment overrides resolve in `GRIBX_*` → `SKYBORN_*` → `FULLPOS_*` precedence (including `GRIBX_MAX_MEM_BYTES`, `GRIBX_NUM_WORKERS`, `GRIBX_LOW_RAM_CEILING_BYTES`, `GRIBX_ULTRA_LOW_RAM_CEILING_BYTES`, `GRIBX_MAX_WAVEFRONT_BYTES`, `GRIBX_MAX_DEFAULT_WORKERS`, `GRIBX_WORKER_MIN_BUDGET_BYTES`, and `GRIBX_COOPERATIVE_LEASES`).

For full API reference, low-level batch decoding, and custom table overlays, see the [Documentation on Read the Docs](https://gribx.readthedocs.io/en/latest/).

---

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/skyborn-org/gribx/main/docs/assets/architecture-pipeline.svg" alt="Pure-Rust GRIB1 and GRIB2 decoding pipeline" width="100%" /><br />
  <sub>Pure-Rust memory-mapped scanning, WMO metadata resolution, parallel template codecs, and direct-to-NumPy output.</sub>
</p>

---

<a id="supported-formats"></a>
## Supported Formats

| Category | Coverage |
| :--- | :--- |
| **GRIB1 Read & Write** | Read `grid_simple`, `grid_simple_matrix`, `grid_ieee`, 4× `grid_second_order*`, `spectral_simple`, `spectral_complex`; Write GRIB1 (`edition=1`, `grid_simple`, `grid_ieee`, `grid_second_order`, `spectral_simple`, `spectral_complex`) |
| **GRIB2 Read** | `5.0` Simple (`<=64b`), `5.1` Matrix, `5.2`/`5.3` Complex/SPD (`<=64b`), `5.4` IEEE, `5.40` JPEG2000 (`<=32b`), `5.41` PNG, `5.42` CCSDS/AEC, `5.50`/`5.51` Spectral, `5.53` Bi-Fourier (ALADIN/AROME), `5.61` Log, `5.200` RLE, legacy `5.40000`/`5.40010` & `5.50000`–`5.50002` |
| **GRIB2 Write** | `simple` (`5.0`, `<=32b`), `complex`/`complex_spatial` (`5.2`/`5.3`), `ieee` (`5.4`), `jpeg` (`5.40`, lossless & lossy), `png` (`5.41`), `ccsds` (`5.42`), `spectral_simple`/`spectral_complex`/`spectral_ieee` (`5.50`/`5.51`/`5.50000`), `grid_second_order_50001`/`50002`, `log_simple` (`5.61`), `run_length` (`5.200`), mantissa `quantize_bits`, `EncodePool` (`num_threads`, `wavefront_bytes`), submessage bundling (`bundle_submessages=True`) |
| **Projections** | `regular_ll`/`reduced_ll`, `regular_gg`/`reduced_gg`, `rotated_*`/`stretched_*` (`3.1`–`3.5`, `3.41`–`3.43`), `lambert` (`3.30`/`3.33`), `laea` (`3.140` + resolution flags), `albers` (`3.31`), `mercator` (`3.10`/`3.13`), `transverse_mercator` (`3.12`), `polar_stereographic` (`3.20`/`3.23`), `space_view` (`3.90`), `icosahedral` (`3.100`), `unstructured_grid` (`3.101`), `equatorial_azimuthal` (`3.110`), `radar` (`3.120`), `irregular_latlon` (`3.130`), `healpix` (`3.150`), `bi_fourier` LAM (`3.61`–`3.63`), `cross_section`/`hovmoller`/`time_section` (`3.1000`–`3.1200` read & write), `sh` (`3.50`/`3.53`), GRIB1 `13`/`80`/`192`/`193` |
| **PDTs & MARS** | Embedded `ecCodes 2.51.0` (`MT 37/38`), Section 4 PDTs `4.0`–`4.91`, ocean wave spectra `4.99`–`4.104` (read & write), and `4.208`–`4.212` (ensemble re-forecast & chemical post-processed), GRIB1/GRIB2 MARS Section 2 local-use metadata & custom `definitions_path` overlay |
| **Containers, Catalog & Lakehouse** | Symmetric `.grib.gz`/`.grib.zst` read & write (plus `.zip`, `.tar`, `.tar.gz`/`.tar.zst` read); SQLite `GribCatalog` + STAC v1.0 (`to_stac_item`/`items`/`collection`) + zero-I/O `to_zarr_manifest_store`; Zarr v3 `Grib1Codec`/`Grib2Codec`, `GribManifestStore` & Icechunk (`commit_to_icechunk`); cloud `ByteRangeSource` (`HttpRangeSource`/`ObstoreRangeSource`/`FsspecRangeSource`, `sign_aws_sigv4`, `probe_remote_zip`); zero-copy DLPack v1.0 (`f32`/`f64`/`f16`/`bf16`) & Arrow C Data/Stream; opt-in CF-1.8 `cf_grid_mapping` / WKT2 CRS |

---

<a id="skyborn-ecosystem"></a>
## Skyborn Ecosystem

`gribx` is part of the [Skyborn (`skyborn-org`)](https://github.com/skyborn-org) scientific Python ecosystem. Each package is independently installable without requiring the umbrella `skyborn` package.

| Package / Repo | PyPI (`pip install`) | Python Import | Core Role | Links |
| :--- | :--- | :--- | :--- | :--- |
| **`gribx`** | `gribx` | `import gribx` | Pure-Rust GRIB1/GRIB2 reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/gribx) · [Docs](https://gribx.readthedocs.io/en/latest/) |
| **`netcdf-rust`** | `netcdf-rust` | `import netcdfrust` | Pure-Rust NetCDF-3/4 (HDF5) reader, writer &amp; `xarray` backend | [GitHub](https://github.com/skyborn-org/netcdf-rust) · [Docs](https://netcdf-rust.readthedocs.io/en/latest/) |
| **`regionmaskx`** | `regionmaskx` | `import regionmaskx` | Pure-Rust spatial masking, fractional overlap &amp; zonal reductions | [GitHub](https://github.com/skyborn-org/regionmaskx) · [Docs](https://regionmaskx.readthedocs.io/en/latest/) |
| **`skyborn-plot`** | `skyborn-plot` | `import skybornplot` | Pure-Rust NCL-style vector, streamline, LIC, raster &amp; contour plotting | [GitHub](https://github.com/skyborn-org/skyborn-plot) · [Docs](https://skyborn-plot.readthedocs.io/en/latest/) |
| **`skyborn-tutorials`** | — *(tutorials)* | `skyborn_tutorials` | Executed end-to-end notebooks &amp; offline synthetic scientific workflows | [GitHub](https://github.com/skyborn-org/skyborn-tutorials) |

---

<a id="license"></a>
## License

Licensed under the [Apache License, Version 2.0](https://github.com/skyborn-org/gribx/blob/main/LICENSE). See [`NOTICE`](https://github.com/skyborn-org/gribx/blob/main/NOTICE) for attribution details.
