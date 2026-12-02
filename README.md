<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/gribx-wordmark-dark.svg" />
    <img src="docs/assets/gribx-wordmark.svg" alt="GRIBX" height="32" />
  </picture>
</p>

<p align="center">
  <img src="docs/assets/gribx-logo.svg" alt="gribx atmospheric cobalt emblem" width="128" height="128" />
</p>

<h1 align="center">gribx</h1>

<p align="center">
  <strong>Pure-Rust GRIB1/GRIB2 decoding core, compiled <code>ecCodes 2.50.0</code> registry, and zero-lock <code>xarray</code> backend.</strong><br />
  <sub>Zero <code>libeccodes</code> runtime dependencies, zero <code>.idx</code> disk sidecars, and wavefront <code>MADV_DONTNEED</code> memory control directly into NumPy arrays.</sub>
</p>

<p align="center">
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/ci.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/security.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/skyborn-org/gribx/actions/workflows/build-wheels.yml"><img src="https://github.com/skyborn-org/gribx/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://gribx.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-0D4F8B?style=flat-square" alt="docs: Read the Docs" /></a>
  <img src="https://img.shields.io/badge/macOS_%C2%B7_Linux_%C2%B7_Windows-0F172A?style=flat-square" alt="macOS · Linux · Windows" />
  <img src="https://img.shields.io/badge/ecCodes_GXRG-2.50.0-0D9488?style=flat-square" alt="ecCodes GXRG: 2.50.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-475569?style=flat-square" alt="Apache-2.0" /></a>
</p>

<p align="center">
  <a href="docs/index.html">Documentation</a> ·
  <a href="#why-gribx">Why gribx</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#supported-templates-and-projections">Supported Formats</a> ·
  <a href="#contributing">Contributing</a> ·
  <a href="#license">License</a>
</p>

---

<a id="why-gribx"></a>
## Why gribx

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/why-gribx-dark.svg" />
    <img src="docs/assets/why-gribx.svg" alt="Why gribx: Zero libeccodes Runtime, Zero .idx &amp; Lock-Free, Bit-Exact WMO Parity, Wavefront Low-RSS Control" width="100%" />
  </picture>
</p>

- **Zero `libeccodes` runtime dependency**: Ships a ~274 KiB zstd-compressed `ecCodes 2.50.0` concept and code-table registry (`GXRG` v1) compiled directly into a self-contained wheel (`numpy` + `xarray` only).
- **Zero `.idx` disk files & zero `ECCODES_LOCK`**: Scans GRIB1/GRIB2 sections over read-only `mmap` (`MADV_RANDOM`) and decodes across threads via lock-free Rayon parallelism.
- **Bit-exact WMO parity**: Verified `max_abs = 0.0` across real ERA5 L137 archives (`465.2 MiB` to `3.63 GiB`) and `cfgrib` / `eccodes` oracle suites.
- **Wavefront low-RSS memory control**: Streams large multi-thousand-message batches in bounded `48 MiB` wavefronts directly into NumPy buffers and releases consumed `mmap` pages with interior `MADV_DONTNEED`.
- **Optional `eccodes` escape hatch**: `pip install "gribx[eccodes]"` enables opt-in `fallback="eccodes"` for >24-bit JPEG2000 or exotic templates without compile-time C linkage.
- **Single-source versioning**: `[workspace.package].version` in `Cargo.toml` drives all four Rust crates, Python wheel metadata (`dynamic = ["version"]` in `pyproject.toml`), and `gribx.__version__`.

---

<a id="benchmarks"></a>
## Verified ERA5 L137 Benchmarks

Measured on real ERA5 full 137-model-level (`L137`) files (`26-core Intel Xeon Gold 5320`, Linux `x86_64`, `RAYON_NUM_THREADS=26`) comparing `gribx` (zero `.idx` files) against `cfgrib` (cold scan and warm `.idx` cache) and `eccodes` C decode loops:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-era5-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-era5.svg" />
    <img src="docs/assets/benchmarks-era5.svg" alt="ERA5 L137 benchmarks: gribx vs cfgrib wall-clock time and peak RSS" width="100%" />
  </picture>
</p>

| Workload (`ERA5 L137`) | Size / Msgs | `gribx` | `cfgrib` Cold | `cfgrib` Warm (`.idx`) | Speedup &amp; Peak RSS | `max_abs` |
| :--- | :---: | ---: | ---: | ---: | :--- | ---: |
| `open_datasets` (1h, `read_keys=["pv"]`) | `465.2 MiB` · 549 | **`0.636 s`** (`open 0.500 s`, `decode 0.136 s`) | `13.596 s` | `6.972 s` | **`21.4×` cold / `11.0×` warm** · RSS `1403.9` vs `1403.9 MiB` | **`0.0`** |
| `FullPos` 5-call `open_dataset` (`vo, d, t, lnsp, q`) | `465.2 MiB` · 549 | **`2.143 s`** (`open 2.021 s`, `decode 0.122 s`) | `10.264 s` | — | **`4.8×` total / `33.6×` decode** · RSS `1164.0` vs `1245.7 MiB` | **`0.0`** |
| Raw decode (1h) | `465.2 MiB` · 549 | **`0.090 s`** | `2.012 s` (`eccodes` C loop) | — | **`22.3×` faster** than `eccodes` C loop | **`0.0`** |
| `open_datasets` (4h) | `1.82 GiB` · 2,196 | **`1.469 s`** | `35.887 s` | `17.420 s` | **`24.4×` cold / `11.9×` warm** · RSS `3885.4` vs `4240.8 MiB` | **`0.0`** |
| Selective `t + q` (4h) | `1.82 GiB` | **`2.154 s`** | `16.021 s` | — | **`7.4×` cold** | **`0.0`** |
| `open_datasets` (8h) | `3.63 GiB` · 4,392 | **`2.609 s`** (`open 1.722 s`, `decode 0.887 s`) | `99.847 s` | `68.868 s` | **`38.3×` cold / `26.4×` warm** · RSS `7615.9` vs `8233.0 MiB` (`+191.4 MiB` over `7424.4 MiB` array) | **`0.0`** |
| Selective `t + q` (8h) | `3.63 GiB` | **`1.063 s`** (`open 0.524 s`, `decode 0.540 s`) | `29.930 s` | — | **`28.1×` cold** · RSS `4179.7` vs `4794.7 MiB` | **`0.0`** |

---

<a id="architecture"></a>
## Architecture

<p align="center">
  <img src="docs/assets/architecture-pipeline.svg" alt="4-stage pure-Rust GRIB1 and GRIB2 decoding pipeline" width="100%" /><br />
  <sub><strong>Four-crate pipeline:</strong> <code>mmap (MADV_RANDOM)</code> → <code>GXRG</code> <code>ecCodes 2.50.0</code> registry &amp; hypercube filter → lock-free Rayon SIMD decoders → direct-to-NumPy + wavefront <code>MADV_DONTNEED</code>. (<a href="ARCHITECTURE.md">ARCHITECTURE.md</a>)</sub>
</p>

---

<a id="quick-start"></a>
## Quick Start

### Installation

```bash
# Pure-Rust wheel (zero libeccodes; depends only on numpy and xarray)
pip install gribx

# Optional runtime fallback for >24-bit JPEG2000 or exotic packing templates
pip install "gribx[eccodes]"
```

### 1. Drop-In `xarray` Engine

```python
import xarray as xr

ds = xr.open_dataset(
    "era5_levels.grib",
    engine="gribx",
    backend_kwargs={"filter_by_keys": {"typeOfLevel": "isobaricInhPa"}},
)
temp = ds["t"].load()
```

### 2. Multi-Grid `open_datasets` &amp; `FullPos` (Spectral + Reduced Gaussian N320)

```python
import gribx

# Reuses a single mmap GribIndex across all paramId & gridType hypercubes
datasets = gribx.open_datasets("fc_fullpos_l137.grib")
for ds in datasets:
    print(list(ds.data_vars), ds.dims)

# Selective filtering on multi-GiB ERA5 L137 files
tq_sets = gribx.open_datasets(
    "era5_8h_3.63GiB.grib",
    backend_kwargs={"filter_by_keys": {"shortName": ["t", "q"]}},
)
```

### 3. Low-Level `GribIndex.open` &amp; `decode_batch`

```python
import gribx

idx = gribx.GribIndex.open("era5_1h.grib", read_pv=True)
t_indices = [
    i for i, meta in enumerate(idx.metadata())
    if meta["shortName"] == "t" and meta["typeOfLevel"] == "hybrid"
]
# Lock-free Rayon wavefront decode directly into a contiguous NumPy ndarray
slab = idx.decode_batch(t_indices, dtype="float32")
coords = idx.grid_coordinates(t_indices[0])
```

### 4. Custom Definitions, Corrupted Recovery &amp; Opt-In `eccodes` Fallback

```python
import gribx
import xarray as xr

# Skip truncated/corrupted frames at the Rust scanner level
idx = gribx.GribIndex.open("stream.grib2", skip_corrupted=True)
print("Skipped offsets:", idx.skipped_offsets)

# Overlay custom ecCodes definitions and opt into fallback="eccodes" for bpv > 24 J2K
ds = xr.open_dataset(
    "custom_center.grib2",
    engine="gribx",
    backend_kwargs={
        "definitions_path": ["./local_defs"],
        "prefer_local": True,
        "errors": "ignore",
        "fallback": "eccodes",
    },
)
```

---

<a id="supported-templates-and-projections"></a>
## Supported Templates &amp; Projections

### Packing Templates

| Edition | Template / Packing Type | Engine | Notes |
| :--- | :--- | :--- | :--- |
| **GRIB1** | `grid_simple`, `grid_ieee`, `data_dummy_field` | Pure Rust | Bit-exact IEEE-32/64 &amp; IBM float conversion |
| **GRIB1** | All 4 `grid_second_order*` variants (`general`, `row_by_row`, `constant_width`, `general_grib1`) | Pure Rust | Full boustrophedonic &amp; spatial-differencing support |
| **GRIB1** | `spectral_simple`, `spectral_complex` | Pure Rust | Triangular truncation with Laplacian scaling |
| **GRIB2** | `5.0` Simple, `5.2` Complex, `5.3` Complex + Spatial Differencing, `5.4` IEEE Float | Pure Rust | Direct bitstream &amp; group unpacking |
| **GRIB2** | `5.40` JPEG2000 | Pure Rust (`hayro-jpeg2000`) | Supports `bits_per_value <= 24`; raises `PrecisionLimitError` for `bpv > 24` (Pitfall #6 guard) unless `fallback="eccodes"` |
| **GRIB2** | `5.41` PNG, `5.42` CCSDS / AEC | Pure Rust (`png`, `rust-aec`) | Zero C `libpng` or `libaec` linkage |
| **GRIB2** | `5.50` Spectral Simple, `5.51` Spectral Complex | Pure Rust | Full ECMWF `FullPos` spherical harmonics support |

### Grid Projections (`gridType`)

| `gridType` | Geometry &amp; Coordinate Expansion |
| :--- | :--- |
| `regular_ll`, `reduced_ll` | Regular and quasi-regular latitude/longitude grids with `pl` support |
| `regular_gg`, `reduced_gg` | Regular and reduced Gaussian grids (e.g., ECMWF `N320`, `O1280`) |
| `rotated_*` | `rotated_ll`, `rotated_gg`, `reduced_rotated_gg`, `stretched_rotated_*` |
| `lambert` | Lambert conformal conic (`GRIB1` DRT 3 / `GRIB2` GDT 30) |
| `mercator` | Mercator projection (`GRIB1` DRT 1 / `GRIB2` GDT 10) |
| `polar_stereographic` | North &amp; South polar stereographic (`GRIB1` DRT 5 / `GRIB2` GDT 20) |
| `sh` | Spherical harmonics (`J`, `K`, `M` truncation parameters) |

---

<a id="contributing"></a>
## Contributing &amp; Development

On macOS, build and test inside a zero-SSD-write RAM disk via [`tools/with_ramdisk.sh`](tools/with_ramdisk.sh):

```bash
./tools/with_ramdisk.sh python3 -B tools/update_eccodes_defs.py --tag 2.50.0
./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude gribx-py
./tools/with_ramdisk.sh maturin build --release
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), and [`SECURITY.md`](SECURITY.md) for lint/test gates, single-source Cargo versioning rules, and private vulnerability reporting.

---

<a id="license"></a>
## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [`NOTICE`](NOTICE) for attribution details.
