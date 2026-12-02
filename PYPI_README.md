# gribx

Fast pure-Rust GRIB1/GRIB2 reader and GRIB2 writer for NumPy and xarray — zero runtime C library dependencies, zero `.idx` sidecars.

## Install

```bash
pip install gribx
```

## Quick Start

```python
import xarray as xr
import gribx

ds = xr.open_dataset("forecast.grib2", engine="gribx")
gribx.to_grib(ds, "output.grib2")
```

Documentation: <https://gribx.readthedocs.io/en/latest/>
