//! Property-based invariant suite for `gribx-core` using `proptest`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use std::path::Path;

use gribx_core::archive::{
    detect_container_kind_from_prefix, open_container_bytes_with_limits, ContainerKind,
    DEFAULT_MAX_ARCHIVE_MEMBERS,
};
use gribx_core::bitstream::{
    ibm_to_f64, read_bits_unchecked, signed1_opt, signed2, signed4, BitReader, OutputSlice,
};
use gribx_core::decode::{
    build_jump_plan, decode_grib_ranges, decode_submessage, decode_submessage_compact,
    CompactDtype, DecodeOptions, RangeSpec,
};
use gribx_core::encode::{
    encode_grib1_message_with_packing, encode_grib2_message, encode_ibm_f32, encode_signed1,
    encode_signed2, encode_signed4, BitWriter, Grib1EncodeSpec, Grib1Packing, Grib2EncodeSpec,
    GridSpec, InputValues, PackingSpec, DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS,
    DEFAULT_CCSDS_RSI,
};
use gribx_core::filter::{parse_filter_expr, parse_filter_rules};
use gribx_core::header::{extract_submessage_grid, scan_bytes};
use gribx_core::j2k::{decode_j2k_u32, encode_j2k_u32};
use gribx_core::remote_index::{parse_ecmwf_index, parse_noaa_idx};
use gribx_core::validate::validate_grib_bytes;
use proptest::prelude::*;

const MAX_FUZZ_GRID_POINTS: usize = 200_000;
const MAX_FUZZ_ARCHIVE_BYTES: usize = 256 * 1024;

fn prop_config() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(32);
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

fn mask_u64(width: usize) -> u64 {
    if width == 0 {
        0
    } else if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn regular_grid(ni: u32, nj: u32) -> GridSpec {
    GridSpec::RegularLl {
        ni,
        nj,
        lat_first: 10.0,
        lat_last: 10.0 - f64::from(nj.saturating_sub(1)),
        lon_first: 0.0,
        lon_last: f64::from(ni.saturating_sub(1)),
        di: Some(1.0),
        dj: Some(1.0),
        i_scans_negatively: false,
        j_scans_positively: false,
        j_points_are_consecutive: false,
        alternative_row_scanning: false,
        uv_relative_to_grid: false,
    }
}

fn make_grib2_spec(ni: u32, nj: u32) -> Grib2EncodeSpec {
    Grib2EncodeSpec {
        grid: regular_grid(ni, nj),
        ..Grib2EncodeSpec::default()
    }
}

fn make_grib1_spec(ni: u32, nj: u32) -> Grib1EncodeSpec {
    Grib1EncodeSpec {
        grid: regular_grid(ni, nj),
        ..Grib1EncodeSpec::default()
    }
}

fn decode_all_f64(bytes: &[u8]) -> Vec<f64> {
    let subs = scan_bytes(bytes);
    assert!(!subs.is_empty(), "expected at least one GRIB message");
    let sub = &subs[0];
    let grid = extract_submessage_grid(bytes, sub);
    let mut out = vec![0.0_f64; grid.number_of_points];
    let mut os = OutputSlice::F64(&mut out);
    decode_submessage(bytes, sub, &grid, DecodeOptions::default(), &mut os)
        .expect("decode valid encoded message");
    out
}

fn assert_nan_parity(expected: &[f64], actual: &[f64], label: &str) {
    assert_eq!(expected.len(), actual.len(), "{label}: length mismatch");
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        assert_eq!(
            e.is_nan(),
            a.is_nan(),
            "{label}: NaN bitmap mismatch at index {i} (expected={e}, actual={a})"
        );
    }
}

fn assert_bounded_error(expected: &[f64], actual: &[f64], max_abs: f64, label: &str) {
    assert_nan_parity(expected, actual, label);
    for (i, (&e, &a)) in expected.iter().zip(actual.iter()).enumerate() {
        if !e.is_nan() {
            assert!(
                a.is_finite(),
                "{label}: non-finite decoded value at {i}: {a}"
            );
            let diff = (e - a).abs();
            assert!(
                diff <= max_abs,
                "{label}: error {diff} exceeds {max_abs} at {i} (expected={e}, actual={a})"
            );
        }
    }
}

fn decode_with_caps(bytes: &[u8]) {
    let _ = validate_grib_bytes(bytes, "fuzz", true);
    let subs = scan_bytes(bytes);
    for sub in subs.iter().take(4) {
        let grid = extract_submessage_grid(bytes, sub);
        if grid.number_of_points == 0 || grid.number_of_points > MAX_FUZZ_GRID_POINTS {
            continue;
        }
        let mut out_f32 = vec![0.0_f32; grid.number_of_points];
        let mut os = OutputSlice::F32(&mut out_f32);
        let _ = decode_submessage(bytes, sub, &grid, DecodeOptions::default(), &mut os);
        let _ = decode_submessage_compact(
            bytes,
            sub,
            &grid,
            DecodeOptions::default(),
            CompactDtype::F32,
        );
        if let Ok(plan) = build_jump_plan(bytes, sub, &grid) {
            let n = grid.number_of_points;
            let len = (n / 2).max(1).min(64).min(n);
            let ranges = [RangeSpec { start: 0, len }];
            let mut sub_out = vec![0.0_f32; len];
            let mut sub_os = OutputSlice::F32(&mut sub_out);
            let _ = decode_grib_ranges(
                bytes,
                sub,
                &grid,
                Some(&plan),
                DecodeOptions::default(),
                &ranges,
                &mut sub_os,
            );
        }
    }
}

proptest! {
    #![proptest_config(prop_config())]

    // -----------------------------------------------------------------------
    // 1. Bitstream & numeric helpers
    // -----------------------------------------------------------------------

    #[test]
    fn prop_bit_writer_reader_roundtrip(
        pairs in prop::collection::vec((0u8..=64, any::<u64>()), 1..64)
    ) {
        let mut writer = BitWriter::new();
        let mut expected = Vec::with_capacity(pairs.len());
        for &(w, raw) in &pairs {
            let masked = raw & mask_u64(usize::from(w));
            writer.write_bits(masked, w);
            expected.push((usize::from(w), masked));
        }
        let bytes = writer.finish();
        let mut reader = BitReader::new(&bytes);
        let mut bit_pos = 0usize;
        for (w, want) in expected {
            let got = reader.read_u64(w).expect("in-bounds bit read");
            prop_assert_eq!(got, want);
            if w > 0 {
                prop_assert_eq!(read_bits_unchecked(&bytes, bit_pos, w), want);
            }
            bit_pos += w;
        }
    }

    #[test]
    fn prop_ibm_float_roundtrip(
        sign in prop::bool::ANY,
        exp10 in -30.0f32..30.0f32,
        mant in 1.0f32..10.0f32,
        is_zero in prop::bool::ANY,
    ) {
        let x = if is_zero {
            0.0f32
        } else {
            let mag = mant * 10.0f32.powf(exp10);
            if sign { -mag } else { mag }
        };
        prop_assume!(x.is_finite());
        let raw = u32::from_be_bytes(encode_ibm_f32(f64::from(x)));
        let got = ibm_to_f64(raw);
        if x == 0.0 {
            prop_assert_eq!(got, 0.0);
        } else {
            prop_assert_eq!(got.is_sign_negative(), x.is_sign_negative());
            let rel = (got - f64::from(x)).abs() / f64::from(x).abs();
            prop_assert!(rel <= 1e-6, "IBM rel error {rel} for x={x}, got={got}");
        }
    }

    #[test]
    fn prop_sign_magnitude_roundtrip(
        v1 in -126i64..=127i64,
        v2 in -32767i64..=32767i64,
        v4 in -2_147_483_647i64..=2_147_483_647i64,
    ) {
        let b1 = encode_signed1(v1).expect("valid signed1");
        prop_assert_eq!(signed1_opt(b1), Some(v1));

        let b2 = encode_signed2(v2).expect("valid signed2");
        prop_assert_eq!(signed2(&b2), v2);

        let b4 = encode_signed4(v4).expect("valid signed4");
        prop_assert_eq!(signed4(&b4), v4);
    }

    #[test]
    fn prop_bit_reader_adversarial_positions_never_panic(
        data in prop::collection::vec(any::<u8>(), 0..=64),
        pos_sel in prop_oneof![
            0usize..=1024,
            (usize::MAX - 16)..=usize::MAX,
        ],
        nbits in 0usize..=128,
        slice_len in 0usize..=16,
    ) {
        let mut r = BitReader::new_at_bit(&data, pos_sel);
        let _ = r.remaining_bits();
        r.align_to_byte();
        let _ = r.read_u64(nbits);
        let mut r2 = BitReader::new_at_bit(&data, pos_sel);
        let _ = r2.read_signed_sm(nbits);
        let mut r3 = BitReader::new_at_bit(&data, pos_sel);
        let mut dst = vec![0u64; slice_len];
        let _ = r3.read_u64_slice(nbits, &mut dst);
    }

    // -----------------------------------------------------------------------
    // 2. Untrusted random & mutated byte parsing (zero panics)
    // -----------------------------------------------------------------------

    #[test]
    fn prop_random_bytes_parsers_never_panic(
        bytes in prop::collection::vec(any::<u8>(), 0..=2048),
    ) {
        decode_with_caps(&bytes);
        let _ = decode_j2k_u32(&bytes);
        if let Some(kind) = detect_container_kind_from_prefix(&bytes) {
            let _ = open_container_bytes_with_limits(
                bytes.clone(),
                Path::new("fuzz.bin"),
                kind,
                DEFAULT_MAX_ARCHIVE_MEMBERS,
                MAX_FUZZ_ARCHIVE_BYTES,
            );
        }
        for kind in [
            ContainerKind::Zip,
            ContainerKind::Tar,
            ContainerKind::Gzip,
            ContainerKind::Zstd,
        ] {
            let _ = open_container_bytes_with_limits(
                bytes.clone(),
                Path::new("fuzz.bin"),
                kind,
                16,
                MAX_FUZZ_ARCHIVE_BYTES,
            );
        }
        let text = String::from_utf8_lossy(&bytes);
        let _ = parse_filter_expr(&text);
        let _ = parse_filter_rules(&text);
        let _ = parse_ecmwf_index(&text);
        let _ = parse_noaa_idx(&text, Some(bytes.len() as u64));
    }

    #[test]
    fn prop_mutated_valid_messages_never_panic(
        packing_choice in 0u8..8,
        truncate_at in 0usize..=1024,
        mut_idx in 0usize..=1024,
        xor_byte in any::<u8>(),
    ) {
        let ni = 6u32;
        let nj = 4u32;
        let values: Vec<f64> = (0..(ni * nj) as usize)
            .map(|i| if i == 5 { f64::NAN } else { (i as f64) * 0.5 + 270.0 })
            .collect();
        let bytes = match packing_choice {
            0 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Simple { bits_per_value: 16, decimal_scale_factor: 0 },
            )
            .expect("simple"),
            1 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Complex { bits_per_value: 16, decimal_scale_factor: 0, spatial_diff_order: 0 },
            )
            .expect("complex"),
            2 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Complex { bits_per_value: 16, decimal_scale_factor: 0, spatial_diff_order: 2 },
            )
            .expect("complex spd"),
            3 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Ccsds {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                    rsi: DEFAULT_CCSDS_RSI,
                    flags: DEFAULT_CCSDS_FLAGS,
                },
            )
            .expect("ccsds"),
            4 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Jpeg2000 {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            )
            .expect("j2k"),
            5 => encode_grib2_message(
                InputValues::F64(&values),
                &make_grib2_spec(ni, nj),
                PackingSpec::Png { bits_per_value: 16, decimal_scale_factor: 0 },
            )
            .expect("png"),
            6 => {
                let discrete: Vec<f64> = (0..(ni * nj) as usize).map(|i| ((i % 4) + 1) as f64).collect();
                encode_grib2_message(
                    InputValues::F64(&discrete),
                    &make_grib2_spec(ni, nj),
                    PackingSpec::RunLength { bits_per_value: 8, decimal_scale_factor: 0 },
                )
                .expect("rle")
            }
            _ => encode_grib1_message_with_packing(
                InputValues::F64(&values),
                &make_grib1_spec(ni, nj),
                Grib1Packing::Simple,
                16,
                0,
            )
            .expect("grib1"),
        };

        let mut mutated = bytes.clone();
        if !mutated.is_empty() {
            let idx = mut_idx % mutated.len();
            mutated[idx] ^= xor_byte;
        }
        decode_with_caps(&mutated);

        let cut = truncate_at.min(bytes.len());
        decode_with_caps(&bytes[..cut]);
    }

    // -----------------------------------------------------------------------
    // 3. Multi-packing GRIB2 & GRIB1 encode -> decode round-trip parity
    // -----------------------------------------------------------------------

    #[test]
    fn prop_grib2_packings_roundtrip_parity(
        ni in 2u32..=18,
        nj in 2u32..=18,
        base in -200.0f64..350.0f64,
        amp in 0.0f64..100.0f64,
        with_nan in prop::bool::ANY,
        nan_stride in 3usize..=11,
        constant in prop::bool::ANY,
        preprocess in prop::bool::ANY,
        j2k_bpv in prop_oneof![Just(12u8), Just(16u8), Just(20u8), Just(24u8), Just(30u8)],
        spd_order in 0u8..=2,
    ) {
        let n = (ni * nj) as usize;
        let values: Vec<f64> = (0..n)
            .map(|i| {
                if with_nan && i % nan_stride == 0 {
                    f64::NAN
                } else if constant {
                    base
                } else {
                    base + amp * ((i as f64) * 0.37).sin()
                }
            })
            .collect();
        let finite_count = values.iter().filter(|v| v.is_finite()).count();
        prop_assume!(finite_count >= 1);

        let spec = make_grib2_spec(ni, nj);
        let range = if constant { 0.0 } else { amp * 2.0 };
        let tol_16 = (range / 65_535.0) * 2.0 + 1e-3;
        let tol_20 = (range / 1_048_575.0) * 2.0 + 1e-3;

        let simple = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Simple { bits_per_value: 16, decimal_scale_factor: 0 },
        )
        .expect("simple encode");
        prop_assert!(validate_grib_bytes(&simple, "simple", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&simple), tol_16, "simple-16");

        let complex = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Complex {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: spd_order,
            },
        )
        .expect("complex encode");
        prop_assert!(validate_grib_bytes(&complex, "complex", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&complex), tol_16, "complex");

        let ieee64 = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Ieee { precision: 2 },
        )
        .expect("ieee64 encode");
        prop_assert!(validate_grib_bytes(&ieee64, "ieee64", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&ieee64), 0.0, "ieee-f64");

        let png = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Png { bits_per_value: 16, decimal_scale_factor: 0 },
        )
        .expect("png encode");
        prop_assert!(validate_grib_bytes(&png, "png", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&png), tol_16, "png-16");

        let ccsds_flags = if preprocess {
            DEFAULT_CCSDS_FLAGS
        } else {
            DEFAULT_CCSDS_FLAGS & !gribx_core::encode::CCSDS_FLAG_DATA_PREPROCESS
        };
        let ccsds = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                rsi: DEFAULT_CCSDS_RSI,
                flags: ccsds_flags,
            },
        )
        .expect("ccsds encode");
        prop_assert!(validate_grib_bytes(&ccsds, "ccsds", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&ccsds), tol_16, "ccsds-16");

        let j2k_tol = if j2k_bpv >= 20 {
            tol_20
        } else {
            (range / ((1u64 << j2k_bpv) - 1) as f64) * 2.0 + 1e-3
        };
        let j2k = encode_grib2_message(
            InputValues::F64(&values),
            &spec,
            PackingSpec::Jpeg2000 {
                bits_per_value: j2k_bpv,
                decimal_scale_factor: 0,
                compression_type: 0,
                compression_ratio: 255,
            },
        )
        .expect("j2k encode");
        prop_assert!(validate_grib_bytes(&j2k, "j2k", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&j2k), j2k_tol, "j2k");

        let rle_vals: Vec<f64> = (0..n)
            .map(|i| {
                if with_nan && i % nan_stride == 0 {
                    f64::NAN
                } else if constant {
                    1.0
                } else {
                    ((i % 5) + 1) as f64
                }
            })
            .collect();
        let rle = encode_grib2_message(
            InputValues::F64(&rle_vals),
            &spec,
            PackingSpec::RunLength {
                bits_per_value: 8,
                decimal_scale_factor: 0,
            },
        )
        .expect("rle encode");
        prop_assert!(validate_grib_bytes(&rle, "rle", true).valid);
        assert_bounded_error(&rle_vals, &decode_all_f64(&rle), 1e-6, "rle");
    }

    #[test]
    fn prop_grib1_simple_and_second_order_roundtrip(
        ni in 2u32..=16,
        nj in 2u32..=16,
        base in -100.0f64..320.0f64,
        amp in 0.1f64..80.0f64,
        with_nan in prop::bool::ANY,
        spd_order in 0u8..=2,
    ) {
        let n = (ni * nj) as usize;
        let values: Vec<f64> = (0..n)
            .map(|i| {
                if with_nan && i % 7 == 1 {
                    f64::NAN
                } else {
                    base + amp * ((i as f64) * 0.29).cos()
                }
            })
            .collect();
        let spec = make_grib1_spec(ni, nj);
        let tol = (amp * 2.0 / 65_535.0) * 2.0 + 1e-3;

        let simple = encode_grib1_message_with_packing(
            InputValues::F64(&values),
            &spec,
            Grib1Packing::Simple,
            16,
            0,
        )
        .expect("grib1 simple");
        prop_assert!(validate_grib_bytes(&simple, "g1-simple", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&simple), tol, "g1-simple");

        let so = encode_grib1_message_with_packing(
            InputValues::F64(&values),
            &spec,
            Grib1Packing::SecondOrder {
                spatial_diff_order: spd_order,
                boustrophedonic: false,
            },
            16,
            0,
        )
        .expect("grib1 second-order");
        prop_assert!(validate_grib_bytes(&so, "g1-so", true).valid);
        assert_bounded_error(&values, &decode_all_f64(&so), tol, "g1-so");
    }

    // -----------------------------------------------------------------------
    // 4. GribJump partial slicing parity
    // -----------------------------------------------------------------------

    #[test]
    fn prop_jump_ranges_match_full_decode(
        ni in 4u32..=20,
        nj in 4u32..=20,
        packing_kind in 0u8..=3,
        with_nan in prop::bool::ANY,
        range_pairs in prop::collection::vec((0usize..400, 1usize..32), 1..=6),
    ) {
        let n = (ni * nj) as usize;
        let values: Vec<f64> = (0..n)
            .map(|i| {
                if with_nan && i % 9 == 2 {
                    f64::NAN
                } else {
                    250.0 + 0.125 * (i as f64)
                }
            })
            .collect();
        let packing = match packing_kind {
            0 => PackingSpec::Simple { bits_per_value: 16, decimal_scale_factor: 0 },
            1 => PackingSpec::Complex { bits_per_value: 16, decimal_scale_factor: 0, spatial_diff_order: 0 },
            2 => PackingSpec::Complex { bits_per_value: 16, decimal_scale_factor: 0, spatial_diff_order: 2 },
            _ => PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                rsi: DEFAULT_CCSDS_RSI,
                flags: DEFAULT_CCSDS_FLAGS,
            },
        };
        let bytes = encode_grib2_message(
            InputValues::F64(&values),
            &make_grib2_spec(ni, nj),
            packing,
        )
        .expect("encode jump msg");
        let subs = scan_bytes(&bytes);
        let sub = &subs[0];
        let grid = extract_submessage_grid(&bytes, sub);
        let full = decode_all_f64(&bytes);
        let plan = build_jump_plan(&bytes, sub, &grid).expect("jump plan");

        let ranges: Vec<RangeSpec> = range_pairs
            .into_iter()
            .map(|(s, l)| {
                let start = s % n;
                let len = l.min(n - start);
                RangeSpec { start, len }
            })
            .collect();
        let total_pts: usize = ranges.iter().map(|r| r.len).sum();
        let mut sliced = vec![0.0_f64; total_pts];
        let mut os = OutputSlice::F64(&mut sliced);
        decode_grib_ranges(
            &bytes,
            sub,
            &grid,
            Some(&plan),
            DecodeOptions::default(),
            &ranges,
            &mut os,
        )
        .expect("jump decode");

        let mut cursor = 0usize;
        for r in &ranges {
            for k in 0..r.len {
                let expected = full[r.start + k];
                let actual = sliced[cursor];
                if expected.is_nan() {
                    prop_assert!(actual.is_nan(), "expected NaN at range {}+{}", r.start, k);
                } else {
                    prop_assert_eq!(actual.to_bits(), expected.to_bits());
                }
                cursor += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. Direct in-repo JPEG2000 1..=32-bit lossless round-trip
    // -----------------------------------------------------------------------

    #[test]
    fn prop_j2k_u32_lossless_roundtrip(
        width in 1usize..=32,
        height in 1usize..=32,
        bit_depth in 1u8..=32,
        raw_samples in prop::collection::vec(any::<u32>(), 1024),
    ) {
        let count = width * height;
        let mask = if bit_depth == 32 {
            u32::MAX
        } else {
            (1u32 << bit_depth) - 1
        };
        let input: Vec<u32> = raw_samples.into_iter().take(count).map(|v| v & mask).collect();
        let codestream = encode_j2k_u32(&input, width, height, bit_depth, false, 255)
            .expect("j2k lossless encode");
        let decoded = decode_j2k_u32(&codestream).expect("j2k decode");
        prop_assert_eq!(decoded.width, width);
        prop_assert_eq!(decoded.height, height);
        prop_assert_eq!(decoded.bit_depth, bit_depth);
        prop_assert_eq!(decoded.samples, input);
    }
}
