#![no_main]

use gribx_core::bitstream::OutputSlice;
use gribx_core::decode::{
    decode_submessage, decode_submessage_compact, CompactDtype, DecodeOptions,
};
use gribx_core::header::{extract_submessage_grid, scan_bytes};
use gribx_core::validate::validate_grib_bytes;
use libfuzzer_sys::fuzz_target;

const MAX_POINTS: usize = 65_536;

fuzz_target!(|data: &[u8]| {
    let _ = validate_grib_bytes(data, "fuzz", true);
    for sub in scan_bytes(data).iter().take(4) {
        let grid = extract_submessage_grid(data, sub);
        if grid.number_of_points == 0 || grid.number_of_points > MAX_POINTS {
            continue;
        }
        let mut out = vec![0.0_f32; grid.number_of_points];
        let mut os = OutputSlice::F32(&mut out);
        let _ = decode_submessage(data, sub, &grid, DecodeOptions::default(), &mut os);
        let _ = decode_submessage_compact(
            data,
            sub,
            &grid,
            DecodeOptions::default(),
            CompactDtype::F32,
        );
    }
});
