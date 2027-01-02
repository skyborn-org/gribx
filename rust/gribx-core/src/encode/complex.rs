//! Pure-Rust GRIB2 Template `5.2` (Complex Packing) and Template `5.3`
//! (Complex Packing with Spatial Differencing) encoder.
//!
//! Uses only public primitives from [`crate::encode::packing`] (`InputValues`,
//! `BitWriter`, `encode_signed2`, `build_section6`) and produces byte-aligned
//! group descriptor arrays matching [`crate::decode::grib2`] and `ecCodes`.

use crate::bitstream::{codes_pow10, codes_pow2};
use crate::decode::{build_complex_jump_info_from_capture, JumpInfo};
use crate::encode::common::{
    append_nan_section6 as append_section6_direct, bits_needed_u64 as bits_needed,
    compute_scale_params, quantize_nonneg, scan_values, split_groups_dynamic, Group, InputFloat,
    ScaleParams,
};
use crate::encode::packing::{encode_signed2, DirectBitWriter, InputValues};
use crate::error::EncodeError;

#[inline(always)]
fn bits_needed_u32(val: u32) -> u8 {
    if val == 0 {
        0
    } else {
        (32 - val.leading_zeros()) as u8
    }
}

fn quantize_slice_into<T: InputFloat, const HAS_DEC: bool, const HAS_NAN: bool>(
    slice: &[T],
    out: &mut Vec<i32>,
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
) {
    if !HAS_NAN {
        out.extend(slice.iter().map(|&v| {
            let scaled = if HAS_DEC {
                v.as_f64() * d_factor
            } else {
                v.as_f64()
            };
            quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int) as i32
        }));
    } else {
        for &v in slice {
            if !v.is_nan_val() {
                let scaled = if HAS_DEC {
                    v.as_f64() * d_factor
                } else {
                    v.as_f64()
                };
                out.push(quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int) as i32);
            }
        }
    }
}

fn quantize_coded_values(
    values: InputValues<'_>,
    n_coded: usize,
    has_nan: bool,
    requested_bpv: u8,
    scale: &ScaleParams,
) -> Vec<i32> {
    let d_factor = if scale.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(scale.dec_scale as i32)
    };
    let ref_f64 = scale.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(scale.bin_scale as i32));
    let max_int = (1u64 << requested_bpv) - 1;
    let max_int_f = max_int as f64;

    let mut out = Vec::with_capacity(n_coded);
    match (values, scale.dec_scale == 0, has_nan) {
        (InputValues::F32(s), true, false) => {
            quantize_slice_into::<f32, false, false>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F32(s), true, true) => {
            quantize_slice_into::<f32, false, true>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F32(s), false, false) => {
            quantize_slice_into::<f32, true, false>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F32(s), false, true) => {
            quantize_slice_into::<f32, true, true>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F64(s), true, false) => {
            quantize_slice_into::<f64, false, false>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F64(s), true, true) => {
            quantize_slice_into::<f64, false, true>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F64(s), false, false) => {
            quantize_slice_into::<f64, true, false>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        (InputValues::F64(s), false, true) => {
            quantize_slice_into::<f64, true, true>(
                s, &mut out, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
    }
    out
}

/// Apply spatial differencing in-place and return `(extras, bias, octets_extra)`.
fn apply_spatial_differencing(vals: &mut [i32], order: u8) -> ([i32; 2], i32, u8) {
    let n = vals.len();
    let mut extras = [0i32; 2];
    if order == 0 || n <= order as usize {
        return (extras, 0, 0);
    }

    extras[0] = vals[0];
    if order == 1 {
        let mut min_diff = i32::MAX;
        let mut prev = vals[0];
        for v in vals.iter_mut().skip(1) {
            let cur = *v;
            let d = cur - prev;
            *v = d;
            if d < min_diff {
                min_diff = d;
            }
            prev = cur;
        }
        let bias = min_diff;
        for v in vals.iter_mut().skip(1) {
            *v -= bias;
        }
        // Decoder overwrites vals[0] with extras[0]; match vals[1] to avoid artificial jump in group 0.
        vals[0] = vals[1];

        let extra_bits = bits_needed_u32(extras[0] as u32).max(1);
        let bias_bits = bits_needed((bias as i64).unsigned_abs() + 1) + 1;
        let octets = extra_bits.max(bias_bits).div_ceil(8).clamp(1, 4);
        return (extras, bias, octets);
    }

    // order == 2
    extras[1] = vals[1];
    let mut min_diff = i32::MAX;
    let mut penultimate = vals[0];
    let mut last = vals[1];
    for v in vals.iter_mut().skip(2) {
        let cur = *v;
        let d = cur - 2 * last + penultimate;
        *v = d;
        if d < min_diff {
            min_diff = d;
        }
        penultimate = last;
        last = cur;
    }
    let bias = min_diff;
    for v in vals.iter_mut().skip(2) {
        *v -= bias;
    }
    vals[0] = vals[2];
    vals[1] = vals[2];

    let max_extra = (extras[0] as u32).max(extras[1] as u32);
    let extra_bits = bits_needed_u32(max_extra).max(1);
    let bias_bits = bits_needed((bias as i64).unsigned_abs() + 1) + 1;
    let octets = extra_bits.max(bias_bits).div_ceil(8).clamp(1, 4);
    (extras, bias, octets)
}

#[expect(
    clippy::too_many_arguments,
    reason = "serializes WMO Section 5 complex-packing header directly from all template 5.2/5.3 fields"
)]
fn append_section5_complex(
    out: &mut Vec<u8>,
    n_coded: usize,
    drt: u16,
    scale: &ScaleParams,
    bpv: u8,
    ngroups: usize,
    ref_group_widths: u8,
    nbits_group_widths: u8,
    ref_group_lengths: u32,
    len_inc: u8,
    true_len_last: u32,
    nbits_group_lengths: u8,
    order_spd: u8,
    octets_extra: u8,
) -> Result<(), EncodeError> {
    let sec_len: usize = if drt == 3 { 49 } else { 47 };
    let start = out.len();
    out.resize(start + sec_len, 0);
    let sec5 = &mut out[start..start + sec_len];

    sec5[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&drt.to_be_bytes());
    sec5[11..15].copy_from_slice(&scale.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(scale.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(scale.dec_scale as i64)?);
    sec5[19] = bpv;
    sec5[20] = 0; // floating-point original field
    sec5[21] = 1; // general group splitting
    sec5[22] = 0; // missing value management unused (Section 6 bitmap handles NaNs)
    sec5[23..27].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    sec5[27..31].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    sec5[31..35].copy_from_slice(&(ngroups as u32).to_be_bytes());
    sec5[35] = ref_group_widths;
    sec5[36] = nbits_group_widths;
    sec5[37..41].copy_from_slice(&ref_group_lengths.to_be_bytes());
    sec5[41] = len_inc;
    sec5[42..46].copy_from_slice(&true_len_last.to_be_bytes());
    sec5[46] = nbits_group_lengths;
    if drt == 3 {
        sec5[47] = order_spd;
        sec5[48] = octets_extra;
    }
    Ok(())
}

/// Append GRIB2 Sections 5, 6, and 7 using Template `5.2` (`spatial_diff_order == 0`)
/// or Template `5.3` (`spatial_diff_order` in `1 | 2`).
pub fn append_complex_sections_5_6_7(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
) -> Result<(), EncodeError> {
    append_complex_sections_5_6_7_with_jump_info(
        out,
        values,
        bits_per_value,
        decimal_scale_factor,
        spatial_diff_order,
        None,
    )
}

/// Append GRIB2 Sections 5 (`5.2`/`5.3`), 6, and 7, optionally capturing [`JumpInfo`] group
/// offsets directly from the encoder without re-scanning the bitstream.
pub fn append_complex_sections_5_6_7_with_jump_info(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
    jump_out: Option<&mut Option<JumpInfo>>,
) -> Result<(), EncodeError> {
    if bits_per_value > 24 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("complex packing bits_per_value={bits_per_value} exceeds max 24"),
        });
    }
    if spatial_diff_order > 2 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "unsupported GRIB2 complex spatial_diff_order={spatial_diff_order}; expected 0, 1, or 2"
            ),
        });
    }

    let scan = scan_values(values)?;
    let effective_order = if spatial_diff_order == 0 || scan.n_coded <= spatial_diff_order as usize
    {
        0u8
    } else {
        spatial_diff_order
    };
    let drt: u16 = if effective_order == 0 { 2 } else { 3 };
    let scale = compute_scale_params(&scan, bits_per_value, decimal_scale_factor, None)?;

    if scale.is_constant || scan.n_coded == 0 {
        append_section5_complex(
            out,
            scan.n_coded,
            drt,
            &scale,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            0,
            effective_order,
            0,
        )?;
        let sec6_start = out.len();
        append_section6_direct(out, values, scan.has_nan);
        let sec6_len = out.len() - sec6_start;
        let sec7_start = out.len();
        out.extend_from_slice(&[0, 0, 0, 5, 7]);
        if let Some(slot) = jump_out {
            *slot = Some(build_complex_jump_info_from_capture(
                0,
                0,
                0,
                scan.has_nan.then_some(sec6_start as u64),
                scan.has_nan.then_some(sec6_len as u64),
                (sec7_start + 5) as u64,
                0,
                drt,
                0,
                0,
                0,
                scan.n_coded,
                scale.ref_f32 as f64,
                codes_pow2(scale.bin_scale as i32),
                codes_pow10(-(scale.dec_scale as i32) as i64),
                effective_order,
                0,
                [0, 0],
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        }
        return Ok(());
    }

    let mut sec_val =
        quantize_coded_values(values, scan.n_coded, scan.has_nan, bits_per_value, &scale);
    let (extras, bias, octets_extra) = apply_spatial_differencing(&mut sec_val, effective_order);
    let groups = split_groups_dynamic(&sec_val);
    let ngroups = groups.len();

    let max_ref = groups.iter().map(|g| g.min_val as u32).max().unwrap_or(0);
    let bpv = bits_needed_u32(max_ref);

    let mut min_width = u8::MAX;
    let mut max_width = 0u8;
    let mut total_val_bits = 0usize;
    for g in &groups {
        let w = g.width();
        if w < min_width {
            min_width = w;
        }
        if w > max_width {
            max_width = w;
        }
        total_val_bits += g.len() * (w as usize);
    }
    if ngroups == 0 {
        min_width = 0;
    }
    let ref_group_widths = min_width;
    let nbits_group_widths = bits_needed_u32((max_width - ref_group_widths) as u32);

    let (ref_group_lengths, true_len_last, nbits_group_lengths) = if ngroups <= 1 {
        let len0 = groups.first().map_or(0, Group::len) as u32;
        (len0, len0, 0u8)
    } else {
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        for g in &groups[..ngroups - 1] {
            let l = g.len();
            if l < min_len {
                min_len = l;
            }
            if l > max_len {
                max_len = l;
            }
        }
        let last_len = groups[ngroups - 1].len();
        (
            min_len as u32,
            last_len as u32,
            bits_needed((max_len - min_len) as u64),
        )
    };

    let spd_bits = if effective_order > 0 {
        (1 + effective_order as usize) * (octets_extra as usize) * 8
    } else {
        0
    };
    let ref_bytes = (spd_bits + ngroups * (bpv as usize)).div_ceil(8);
    let width_bytes = (ngroups * (nbits_group_widths as usize)).div_ceil(8);
    let len_bytes = (ngroups * (nbits_group_lengths as usize)).div_ceil(8);
    let val_bytes = total_val_bits.div_ceil(8);
    let hdr_bytes = ref_bytes + width_bytes + len_bytes;
    let sec7_len = 5 + hdr_bytes + val_bytes;
    let sec5_len = if drt == 3 { 49 } else { 47 };
    let sec6_len = if scan.has_nan {
        6 + values.len().div_ceil(8)
    } else {
        6
    };
    out.reserve(sec5_len + sec6_len + sec7_len);

    append_section5_complex(
        out,
        scan.n_coded,
        drt,
        &scale,
        bpv,
        ngroups,
        ref_group_widths,
        nbits_group_widths,
        ref_group_lengths,
        1,
        true_len_last,
        nbits_group_lengths,
        effective_order,
        octets_extra,
    )?;

    let sec6_start = out.len();
    append_section6_direct(out, values, scan.has_nan);

    let sec7_start = out.len();
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    if let Some(slot) = jump_out {
        let mut group_starts = Vec::with_capacity(ngroups + 1);
        let mut group_bit_offsets = Vec::with_capacity(ngroups);
        let mut group_refs = Vec::with_capacity(ngroups);
        let mut group_widths = Vec::with_capacity(ngroups);
        let mut vpos = 0usize;
        let mut bpos = 0u64;
        group_starts.push(0);
        for g in &groups {
            let gl = g.len();
            let gw = g.width() as u16;
            group_refs.push(g.min_val as u64);
            group_widths.push(gw);
            group_bit_offsets.push(bpos);
            vpos += gl;
            bpos += (gl as u64) * (gw as u64);
            group_starts.push(vpos);
        }
        *slot = Some(build_complex_jump_info_from_capture(
            0,
            0,
            0,
            scan.has_nan.then_some(sec6_start as u64),
            scan.has_nan.then_some(sec6_len as u64),
            (sec7_start + 5) as u64,
            (sec7_len - 5) as u64,
            drt,
            bpv,
            0,
            ngroups,
            scan.n_coded,
            scale.ref_f32 as f64,
            codes_pow2(scale.bin_scale as i32),
            codes_pow10(-(scale.dec_scale as i32) as i64),
            effective_order,
            octets_extra,
            [extras[0] as u64, extras[1] as u64],
            bias as i64,
            hdr_bytes,
            group_starts,
            group_bit_offsets,
            group_refs,
            group_widths,
        ));
    }

    // Section 7 payload: byte-aligned [SPD + group_refs] | [group_widths] | [group_lengths] | [packed_vals]
    {
        let mut bw = DirectBitWriter::new(out);
        if effective_order > 0 {
            let extra_bits = octets_extra * 8;
            for &ex in extras[..effective_order as usize].iter() {
                bw.write_bits(ex as u64, extra_bits);
            }
            let sign_bit = if bias < 0 {
                1u64 << (extra_bits - 1)
            } else {
                0
            };
            bw.write_bits(sign_bit | (bias.unsigned_abs() as u64), extra_bits);
        }
        for g in &groups {
            bw.write_bits(g.min_val as u64, bpv);
        }
        bw.align_to_byte();

        for g in &groups {
            bw.write_bits((g.width() - ref_group_widths) as u64, nbits_group_widths);
        }
        bw.align_to_byte();

        for (idx, g) in groups.iter().enumerate() {
            let scaled = if idx + 1 == ngroups {
                0u64
            } else {
                (g.len() - ref_group_lengths as usize) as u64
            };
            bw.write_bits(scaled, nbits_group_lengths);
        }
        bw.align_to_byte();

        let mut pos = 0usize;
        for g in &groups {
            let gl = g.len();
            let w = g.width();
            if w > 0 {
                let min_v = g.min_val as i32;
                for &v in &sec_val[pos..pos + gl] {
                    bw.write_bits((v - min_v) as u64, w);
                }
            }
            pos += gl;
        }
        bw.align_to_byte();
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::common::{
        assert_close_with_nans_for_test as assert_close_with_nans,
        decode_single_f64_for_test as decode_single_f64, max_quant_tol_for_test as max_quant_tol,
    };
    use crate::encode::packing::{append_grib2_sections_5_6_7, PackingSpec};
    use crate::encode::sections::{
        build_section0, build_section1, build_section3, build_section4, Grib2EncodeSpec, GridSpec,
    };
    use crate::header::scan_bytes;

    fn make_spec(ni: u32, nj: u32) -> Grib2EncodeSpec {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni,
            nj,
            lat_first: 60.0,
            lat_last: -60.0,
            lon_first: 0.0,
            lon_last: 357.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec
    }

    fn build_complex_message(
        values: InputValues<'_>,
        ni: u32,
        nj: u32,
        bits_per_value: u8,
        decimal_scale_factor: i16,
        spatial_diff_order: u8,
    ) -> Result<Vec<u8>, EncodeError> {
        let spec = make_spec(ni, nj);
        let s1 = build_section1(&spec);
        let s3 = build_section3(&spec)?;
        let s4 = build_section4(&spec)?;

        let mut out = Vec::with_capacity(256 + values.len() * 2);
        out.resize(16, 0);
        out.extend_from_slice(&s1);
        out.extend_from_slice(&s3);
        out.extend_from_slice(&s4);
        append_complex_sections_5_6_7(
            &mut out,
            values,
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order,
        )?;
        out.extend_from_slice(b"7777");
        let total_len = out.len() as u64;
        out[0..16].copy_from_slice(&build_section0(spec.discipline, total_len));
        Ok(out)
    }

    #[test]
    fn complex_orders_bpv_dec_scale_and_f32_f64_parity() {
        let n = 48usize;
        let f32_vals: Vec<f32> = (0..n)
            .map(|i| 250.0 + 30.0 * ((i as f32) * 0.23).sin() + 0.1 * (i as f32))
            .collect();
        let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| v as f64).collect();

        for order in [0u8, 1, 2] {
            for bpv in [8u8, 12, 16, 24] {
                for dec_scale in [0i16, 2] {
                    let msg32 = build_complex_message(
                        InputValues::F32(&f32_vals),
                        8,
                        6,
                        bpv,
                        dec_scale,
                        order,
                    )
                    .unwrap();
                    let msg64 = build_complex_message(
                        InputValues::F64(&f64_vals),
                        8,
                        6,
                        bpv,
                        dec_scale,
                        order,
                    )
                    .unwrap();
                    assert_eq!(
                        msg32, msg64,
                        "f32 vs f64 byte parity mismatch for order={order} bpv={bpv} D={dec_scale}"
                    );

                    let (meta, dec) = decode_single_f64(&msg64);
                    let expected_drt = if order == 0 { 2 } else { 3 };
                    let expected_packing = if order == 0 {
                        "grid_complex"
                    } else {
                        "grid_complex_spatial_differencing"
                    };
                    assert_eq!(meta.packing_type, expected_packing);
                    let subs = scan_bytes(&msg64);
                    let sec5 = subs[0].sections[5].unwrap().slice(&msg64);
                    let drt = u16::from_be_bytes([sec5[9], sec5[10]]);
                    assert_eq!(drt, expected_drt);

                    let tol = max_quant_tol(&f64_vals, bpv, dec_scale);
                    assert_close_with_nans(
                        &dec,
                        &f64_vals,
                        tol,
                        &format!("order={order} bpv={bpv} D={dec_scale}"),
                    );
                }
            }
        }
    }

    #[test]
    fn complex_constant_all_nan_and_sparse_nan() {
        // Constant field -> ngroups=0, bpv=0, Sec7=[0,0,0,5,7]
        for order in [0u8, 1, 2] {
            let const_vals = vec![273.15_f64; 25];
            let msg =
                build_complex_message(InputValues::F64(&const_vals), 5, 5, 16, 0, order).unwrap();
            let subs = scan_bytes(&msg);
            let sec5 = subs[0].sections[5].unwrap().slice(&msg);
            let sec7 = subs[0].sections[7].unwrap().slice(&msg);
            assert_eq!(sec5[19], 0, "constant field bpv must be 0");
            assert_eq!(
                u32::from_be_bytes([sec5[31], sec5[32], sec5[33], sec5[34]]),
                0,
                "constant field ngroups must be 0"
            );
            assert_eq!(sec7, &[0, 0, 0, 5, 7]);
            let (_, dec) = decode_single_f64(&msg);
            assert_close_with_nans(&dec, &const_vals, 1e-4, "constant");
        }

        // All-NaN field -> n_coded=0, ngroups=0, bpv=0, Sec7=[0,0,0,5,7]
        for order in [0u8, 1, 2] {
            let nan_vals = vec![f64::NAN; 16];
            let msg =
                build_complex_message(InputValues::F64(&nan_vals), 4, 4, 16, 0, order).unwrap();
            let subs = scan_bytes(&msg);
            let sec5 = subs[0].sections[5].unwrap().slice(&msg);
            let sec7 = subs[0].sections[7].unwrap().slice(&msg);
            assert_eq!(u16::from_be_bytes([sec5[9], sec5[10]]), 2);
            assert_eq!(sec5[19], 0);
            assert_eq!(sec7, &[0, 0, 0, 5, 7]);
            let (_, dec) = decode_single_f64(&msg);
            assert!(dec.iter().all(|v| v.is_nan()));
        }

        // Sparse NaNs (leading, consecutive, trailing)
        let mut sparse = vec![f64::NAN; 24];
        sparse[0] = f64::NAN;
        sparse[1] = 100.5;
        sparse[2] = 102.25;
        sparse[5] = 105.75;
        sparse[6] = 108.0;
        sparse[12] = 112.5;
        sparse[19] = 99.25;
        sparse[22] = 98.5;
        for order in [0u8, 1, 2] {
            let msg = build_complex_message(InputValues::F64(&sparse), 6, 4, 16, 0, order).unwrap();
            let (_, dec) = decode_single_f64(&msg);
            assert_close_with_nans(&dec, &sparse, 1e-3, &format!("sparse order={order}"));
        }
    }

    #[test]
    fn complex_tiny_grids_and_drt3_fallback() {
        for len in 1usize..=5 {
            let vals: Vec<f64> = (0..len).map(|i| -12.5 + (i as f64) * 7.25).collect();
            for order in [0u8, 1, 2] {
                let msg =
                    build_complex_message(InputValues::F64(&vals), len as u32, 1, 16, 0, order)
                        .unwrap();
                let subs = scan_bytes(&msg);
                let sec5 = subs[0].sections[5].unwrap().slice(&msg);
                let drt = u16::from_be_bytes([sec5[9], sec5[10]]);
                if order == 0 || len <= order as usize {
                    assert_eq!(drt, 2, "len={len} order={order} must fall back to DRT 5.2");
                } else {
                    assert_eq!(drt, 3, "len={len} order={order} must use DRT 5.3");
                }
                let (_, dec) = decode_single_f64(&msg);
                assert_close_with_nans(&dec, &vals, 1e-3, &format!("tiny len={len} order={order}"));
            }
        }
    }

    #[test]
    fn complex_random_high_entropy_noise() {
        // Deterministic LCG high-entropy noise
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut vals = Vec::with_capacity(512);
        for _ in 0..512 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            vals.push(-500.0 + u * 1000.0);
        }

        for order in [0u8, 1, 2] {
            for bpv in [8u8, 12, 16, 24] {
                let msg =
                    build_complex_message(InputValues::F64(&vals), 32, 16, bpv, 0, order).unwrap();
                let (_, dec) = decode_single_f64(&msg);
                let tol = max_quant_tol(&vals, bpv, 0);
                assert_close_with_nans(&dec, &vals, tol, &format!("noise order={order} bpv={bpv}"));
            }
        }
    }

    #[test]
    fn complex_smooth_weather_grid_compresses_over_simple_16bit() {
        let ni = 180usize;
        let nj = 90usize;
        let n = ni * nj; // 16,200 points (2-deg global smooth synoptic field)
        let mut field = Vec::with_capacity(n);
        for j in 0..nj {
            let lat = -89.0 + 178.0 * (j as f64) / ((nj - 1) as f64);
            for i in 0..ni {
                let lon = 360.0 * (i as f64) / (ni as f64);
                let t = 285.0 - 35.0 * (lat.to_radians()).sin().powi(2)
                    + 6.0 * (lon.to_radians()).cos() * (lat.to_radians()).cos()
                    + 2.0 * (lat.to_radians() + lon.to_radians()).sin();
                field.push(t);
            }
        }

        let mut simple_567 = Vec::new();
        append_grib2_sections_5_6_7(
            &mut simple_567,
            InputValues::F64(&field),
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            Some(ni as u32),
            Some(nj as u32),
        )
        .unwrap();

        let mut sizes = [0usize; 3];
        for order in [0u8, 1, 2] {
            let msg =
                build_complex_message(InputValues::F64(&field), ni as u32, nj as u32, 16, 0, order)
                    .unwrap();
            let (_, dec) = decode_single_f64(&msg);
            let tol = max_quant_tol(&field, 16, 0);
            assert_close_with_nans(&dec, &field, tol, &format!("weather order={order}"));

            let subs = scan_bytes(&msg);
            let s5 = subs[0].sections[5].unwrap().slice(&msg).len();
            let s6 = subs[0].sections[6].unwrap().slice(&msg).len();
            let s7 = subs[0].sections[7].unwrap().slice(&msg).len();
            sizes[order as usize] = s5 + s6 + s7;
        }

        eprintln!(
            "180x90 (16,200 pts) Sec5+6+7 bytes: simple16={}, order0={} ({:.2}x), order1={} ({:.2}x), order2={} ({:.2}x)",
            simple_567.len(),
            sizes[0],
            simple_567.len() as f64 / sizes[0] as f64,
            sizes[1],
            simple_567.len() as f64 / sizes[1] as f64,
            sizes[2],
            simple_567.len() as f64 / sizes[2] as f64,
        );

        assert!(
            sizes[0] < simple_567.len(),
            "order=0 ({}) did not compress vs simple ({})",
            sizes[0],
            simple_567.len()
        );
        assert!(
            sizes[1] < sizes[0],
            "order=1 ({}) did not beat order=0 ({})",
            sizes[1],
            sizes[0]
        );
        assert!(
            sizes[2] < sizes[1],
            "order=2 ({}) did not beat order=1 ({})",
            sizes[2],
            sizes[1]
        );
        // Order-2 SPD on smooth 16-bit 2D weather grid achieves >2x compression vs Simple-16.
        assert!(
            sizes[2] * 2 < simple_567.len(),
            "order=2 ({}) expected < 50% of simple ({})",
            sizes[2],
            simple_567.len()
        );
    }

    #[test]
    fn complex_rejects_invalid_inputs() {
        let vals = [1.0_f64, 2.0, 3.0];
        let mut out = Vec::new();
        assert!(
            append_complex_sections_5_6_7(&mut out, InputValues::F64(&vals), 25, 0, 0).is_err()
        );
        assert!(
            append_complex_sections_5_6_7(&mut out, InputValues::F64(&vals), 16, 0, 3).is_err()
        );
        let inf_vals = [1.0_f64, f64::INFINITY, 2.0];
        assert!(
            append_complex_sections_5_6_7(&mut out, InputValues::F64(&inf_vals), 16, 0, 1).is_err()
        );
    }
}
