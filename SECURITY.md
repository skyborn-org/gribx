# Security Policy

## Architecture & Attack Surface

`gribx` decodes untrusted binary GRIB1 and GRIB2 files using pure-Rust, bounds-checked parsers and decoders (`gribx-core`, `hayro-jpeg2000`, `png`, `rust-aec`) without linking C libraries (`libeccodes`, `libopenjp2`, `libaec`, or `libpng`) at compile time or default runtime. Dependencies are continuously checked against RustSec advisories and license/source rules in [`deny.toml`](deny.toml) via [`.github/workflows/security.yml`](.github/workflows/security.yml).

## Supported Versions

Security fixes are provided for the current minor release series on `main`:

| Version | Supported |
| --- | --- |
| `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, discussions, or pull requests.

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/skyborn-org/gribx/security/advisories/new) for `skyborn-org/gribx` so maintainers can investigate and prepare a coordinated fix prior to public disclosure.

When submitting a report, please include:

- Affected `gribx` version (`python3 -B -c "import gribx; print(gribx.__version__)"`) and installation method (PyPI wheel, source build, or `gribx[eccodes]`)
- Operating system, architecture, and Python version
- Minimal reproduction steps or malformed GRIB1/GRIB2 sample triggering the issue
- Expected vs. actual behavior and potential security impact (for example, out-of-bounds read/panic, integer overflow in section lengths/bitmaps, unbounded memory allocation, or unsafe `mmap` handling)

## Disclosure Process

1. Maintainers acknowledge receipt and assess severity and affected versions.
2. A fix is developed and verified in private alongside a regression test.
3. A patched release is published under Apache-2.0 and an advisory is disclosed with reporter credit if requested.

## Verifying Release Artifacts

Official release wheels and `SHA256SUMS.txt` published by [`.github/workflows/build-wheels.yml`](.github/workflows/build-wheels.yml) include SLSA build provenance attestations. You can verify any downloaded wheel or checksum file using the [GitHub CLI](https://cli.github.com/):

```bash
gh attestation verify <wheel-file>.whl --repo skyborn-org/gribx
gh attestation verify SHA256SUMS.txt --repo skyborn-org/gribx
```

To also verify local checksums against the attested `SHA256SUMS.txt`:

```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
```
