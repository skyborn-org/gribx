#![no_main]

use gribx_core::bitstream::OutputSlice;
use gribx_core::decode::{build_jump_plan, decode_grib_ranges, DecodeOptions, RangeSpec};
use gribx_core::header::{extract_submessage_grid, scan_bytes};
use libfuzzer_sys::fuzz_target;

const MAX_POINTS: usize = 65_536;

fuzz_target!(|data: &[u8]| {
    for sub in scan_bytes(data).iter().take(4) {
        let grid = extract_submessage_grid(data, sub);
        if grid.number_of_points == 0 || grid.number_of_points > MAX_POINTS {
            continue;
        }
        if let Ok(plan) = build_jump_plan(data, sub, &grid) {
            let n = grid.number_of_points;
            let len = (n / 2).max(1).min(64).min(n);
            let ranges = [RangeSpec { start: 0, len }];
            let mut out = vec![0.0_f32; len];
            let mut os = OutputSlice::F32(&mut out);
            let _ = decode_grib_ranges(
                data,
                sub,
                &grid,
                Some(&plan),
                DecodeOptions::default(),
                &ranges,
                &mut os,
            );
        }
    }
});
