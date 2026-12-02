## Summary

Describe the problem solved or improvement made by this pull request.

## Checklist

- [ ] Changes are cleanly scoped to this PR
- [ ] No local machine paths, temporary files, `.idx` files, or `target/` artifacts committed
- [ ] `cargo fmt --all -- --check` passes
- [ ] `cargo clippy --workspace --all-targets -- -A clippy::all -D clippy::correctness` passes
- [ ] `cargo test --profile fast-test --workspace --exclude gribx-py` passes
- [ ] `pytest -p no:cacheprovider` passes (including numerical/metadata parity & low-RSS checks)
- [ ] Compiled wheel preserves zero `libeccodes` / `libopenjp2` / `libaec` dynamic linkage
