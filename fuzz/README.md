# gribx Fuzzing Harness (`cargo-fuzz`)

Standalone `libFuzzer` targets for untrusted GRIB1/GRIB2, GribJump, JPEG2000,
archive container, and filter/index parser entry points. This crate is excluded
from the main Cargo workspace so it never impacts workspace `Cargo.lock`,
`cargo deny`, `cargo test`, `cargo clippy`, or release wheels.

## Prerequisites

```bash
cargo +nightly install cargo-fuzz
```

## Running Targets

Run any target from the repository root with a bounded time budget:

```bash
cargo +nightly fuzz run fuzz_scan_and_decode -- -max_total_time=60
cargo +nightly fuzz run fuzz_jump_decode -- -max_total_time=60
cargo +nightly fuzz run fuzz_j2k_decode -- -max_total_time=60
cargo +nightly fuzz run fuzz_archive_open -- -max_total_time=60
cargo +nightly fuzz run fuzz_filter_and_index -- -max_total_time=60
```

Each target caps decoded grid allocations (`<= 65_536` points) so libFuzzer stays
fast and avoids spurious OOM aborts while exercising parser bounds and codecs.

## Turning Crash Artifacts into Regression Tests

1. Minimize the failing input:
   ```bash
   cargo +nightly fuzz tmin fuzz_scan_and_decode fuzz/artifacts/fuzz_scan_and_decode/crash-...
   ```
2. Reproduce the exact failure:
   ```bash
   cargo +nightly fuzz run fuzz_scan_and_decode fuzz/artifacts/fuzz_scan_and_decode/crash-...
   ```
3. Add the minimized byte sequence as a deterministic regression test in
   `rust/gribx-core/tests/property_invariants.rs`, fix the root cause in
   `rust/gribx-core`, and remove the local artifact file before committing.
