#![no_main]

use gribx_core::j2k::decode_j2k_u32;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = decode_j2k_u32(data);
});
