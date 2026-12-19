#![no_main]

use std::path::Path;

use gribx_core::archive::{
    detect_container_kind_from_prefix, open_container_bytes_with_limits, ContainerKind,
};
use libfuzzer_sys::fuzz_target;

const MAX_MEMBERS: usize = 32;
const MAX_DECOMPRESSED_BYTES: usize = 256 * 1024;

fuzz_target!(|data: &[u8]| {
    let label = Path::new("fuzz.bin");
    if let Some(kind) = detect_container_kind_from_prefix(data) {
        let _ = open_container_bytes_with_limits(
            data.to_vec(),
            label,
            kind,
            MAX_MEMBERS,
            MAX_DECOMPRESSED_BYTES,
        );
    }
    for kind in [
        ContainerKind::Zip,
        ContainerKind::Tar,
        ContainerKind::Gzip,
        ContainerKind::Zstd,
    ] {
        let _ = open_container_bytes_with_limits(
            data.to_vec(),
            label,
            kind,
            MAX_MEMBERS,
            MAX_DECOMPRESSED_BYTES,
        );
    }
});
