#![no_main]

use gribx_core::filter::{parse_filter_expr, parse_filter_rules};
use gribx_core::remote_index::{parse_ecmwf_index, parse_noaa_idx};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = parse_filter_expr(text);
        let _ = parse_filter_rules(text);
        let _ = parse_ecmwf_index(text);
        let _ = parse_noaa_idx(text, Some(data.len() as u64));
    }
});
