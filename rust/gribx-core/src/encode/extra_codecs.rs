//! Pure-Rust GRIB2 Section 5/6/7 encoders for remaining templates:
//! - Template `5.50` (`spectral_simple`)
//! - Template `5.51` (`spectral_complex`)
//! - Template `5.61` (`grid_simple_log_preprocessing`)
//! - Template `5.200` (`grid_run_length`)

use crate::encode::packing::{encode_signed2, encode_signed4, DirectBitWriter, InputValues};
use crate::error::EncodeError;

#[derive(Debug, Clone, Copy)]
struct ScaleParams {
    ref_f32: f32,
    bin_scale: i16,
    dec_scale: i16,
    bpv: u8,
    is_constant: bool,
}

#[inline]
fn f32_step_down(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1)
    }
}

#[inline]
fn f32_step_up(x: f32) -> f32 {
    if x.is_nan() || x == f32::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits + 1)
    } else {
        f32::from_bits(bits - 1)
    }
}

#[inline(always)]
fn quantize_nonneg(c: f64, max_int_f: f64, max_int: u64) -> u64 {
    if c <= 0.0 {
        0
    } else if c >= max_int_f {
        max_int
    } else {
        (c + 0.5) as u64
    }
}

fn input_to_f64_vec(values: InputValues<'_>, allow_nan: bool) -> Result<Vec<f64>, EncodeError> {
    let mut out = Vec::with_capacity(values.len());
    match values {
        InputValues::F32(s) => {
            for &v in s {
                if v.is_nan() {
                    if !allow_nan {
                        return Err(EncodeError::InvalidParameter {
                            msg: "NaN value is not permitted in this packing template".to_string(),
                        });
                    }
                    out.push(f64::NAN);
                } else if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("non-finite value {v} cannot be encoded in GRIB2"),
                    });
                } else {
                    out.push(v as f64);
                }
            }
        }
        InputValues::F64(s) => {
            for &v in s {
                if v.is_nan() {
                    if !allow_nan {
                        return Err(EncodeError::InvalidParameter {
                            msg: "NaN value is not permitted in this packing template".to_string(),
                        });
                    }
                    out.push(f64::NAN);
                } else if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("non-finite value {v} cannot be encoded in GRIB2"),
                    });
                } else {
                    out.push(v);
                }
            }
        }
    }
    Ok(out)
}

fn compute_scale_params_from_minmax(
    n_coded: usize,
    min_raw: f64,
    max_raw: f64,
    requested_bpv: u8,
    requested_dec_scale: i16,
) -> Result<ScaleParams, EncodeError> {
    if requested_bpv > 24 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("bits_per_value={requested_bpv} exceeds max 24"),
        });
    }
    if n_coded == 0 {
        return Ok(ScaleParams {
            ref_f32: 0.0,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }
    if requested_bpv == 0 || min_raw == max_raw {
        let mut ref_f32 = min_raw as f32;
        if !ref_f32.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("constant value {min_raw} overflows IEEE f32 referenceValue"),
            });
        }
        if ref_f32 == 0.0 && ref_f32.is_sign_negative() {
            ref_f32 = 0.0;
        }
        return Ok(ScaleParams {
            ref_f32,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let d_factor = 10.0_f64.powi(requested_dec_scale as i32);
    let min_scaled = min_raw * d_factor;
    let max_scaled = max_raw * d_factor;
    if !min_scaled.is_finite() || !max_scaled.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled range [{min_scaled}, {max_scaled}] overflows with decimal_scale_factor={requested_dec_scale}"
            ),
        });
    }

    let mut ref_f32 = min_scaled as f32;
    if !ref_f32.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("scaled minimum {min_scaled} overflows IEEE f32 referenceValue"),
        });
    }
    if (ref_f32 as f64) > min_scaled {
        ref_f32 = f32_step_down(ref_f32);
    }
    if ref_f32 == 0.0 && min_scaled >= 0.0 {
        ref_f32 = 0.0;
    }

    let ref_f64 = ref_f32 as f64;
    let range = max_scaled - ref_f64;
    if range <= 0.0 {
        return Ok(ScaleParams {
            ref_f32: min_raw as f32,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let max_int = ((1u64 << requested_bpv) - 1) as f64;
    let ratio = range / max_int;
    let mut e = ratio.log2().ceil() as i32;
    while e > -32767 && (range * 2.0_f64.powi(-(e - 1))).round() <= max_int {
        e -= 1;
    }
    while e < 32767 && (range * 2.0_f64.powi(-e)).round() > max_int {
        e += 1;
    }
    if !(-32767..=32767).contains(&e) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale factor {e} out of WMO signed2 range"),
        });
    }

    Ok(ScaleParams {
        ref_f32,
        bin_scale: e as i16,
        dec_scale: requested_dec_scale,
        bpv: requested_bpv,
        is_constant: false,
    })
}

fn pack_simple_values_into(dst: &mut Vec<u8>, values: &[f64], sp: &ScaleParams) {
    if sp.is_constant || sp.bpv == 0 || values.is_empty() {
        return;
    }
    let d_factor = if sp.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(sp.dec_scale as i32)
    };
    let ref_f64 = sp.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int = (1u64 << sp.bpv) - 1;
    let max_int_f = max_int as f64;

    match sp.bpv {
        8 => {
            let start = dst.len();
            dst.resize(start + values.len(), 0);
            let out_slice = &mut dst[start..start + values.len()];
            if sp.dec_scale == 0 {
                for (&v, slot) in values.iter().zip(out_slice.iter_mut()) {
                    *slot = quantize_nonneg((v - ref_f64) * inv_bin, max_int_f, max_int) as u8;
                }
            } else {
                for (&v, slot) in values.iter().zip(out_slice.iter_mut()) {
                    *slot = quantize_nonneg((v * d_factor - ref_f64) * inv_bin, max_int_f, max_int)
                        as u8;
                }
            }
        }
        16 => {
            let start = dst.len();
            let n_bytes = values.len() * 2;
            dst.resize(start + n_bytes, 0);
            let out_slice = &mut dst[start..start + n_bytes];
            if sp.dec_scale == 0 {
                for (&v, slot) in values.iter().zip(out_slice.chunks_exact_mut(2)) {
                    let q = quantize_nonneg((v - ref_f64) * inv_bin, max_int_f, max_int) as u16;
                    slot.copy_from_slice(&q.to_be_bytes());
                }
            } else {
                for (&v, slot) in values.iter().zip(out_slice.chunks_exact_mut(2)) {
                    let q = quantize_nonneg((v * d_factor - ref_f64) * inv_bin, max_int_f, max_int)
                        as u16;
                    slot.copy_from_slice(&q.to_be_bytes());
                }
            }
        }
        24 => {
            let start = dst.len();
            let n_bytes = values.len() * 3;
            dst.resize(start + n_bytes, 0);
            let out_slice = &mut dst[start..start + n_bytes];
            if sp.dec_scale == 0 {
                for (&v, slot) in values.iter().zip(out_slice.chunks_exact_mut(3)) {
                    let q = quantize_nonneg((v - ref_f64) * inv_bin, max_int_f, max_int) as u32;
                    slot[0] = ((q >> 16) & 0xff) as u8;
                    slot[1] = ((q >> 8) & 0xff) as u8;
                    slot[2] = (q & 0xff) as u8;
                }
            } else {
                for (&v, slot) in values.iter().zip(out_slice.chunks_exact_mut(3)) {
                    let q = quantize_nonneg((v * d_factor - ref_f64) * inv_bin, max_int_f, max_int)
                        as u32;
                    slot[0] = ((q >> 16) & 0xff) as u8;
                    slot[1] = ((q >> 8) & 0xff) as u8;
                    slot[2] = (q & 0xff) as u8;
                }
            }
        }
        bpv => {
            let mut bw = DirectBitWriter::new(dst);
            if sp.dec_scale == 0 {
                for &v in values {
                    let q = quantize_nonneg((v - ref_f64) * inv_bin, max_int_f, max_int);
                    bw.write_bits(q, bpv);
                }
            } else {
                for &v in values {
                    let q = quantize_nonneg((v * d_factor - ref_f64) * inv_bin, max_int_f, max_int);
                    bw.write_bits(q, bpv);
                }
            }
            bw.align_to_byte();
        }
    }
}

fn append_nan_section6(out: &mut Vec<u8>, values: InputValues<'_>, has_nan: bool) {
    if !has_nan {
        out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        return;
    }
    let bmp_bytes = values.len().div_ceil(8);
    let sec_len = 6 + bmp_bytes;
    let start = out.len();
    out.resize(start + sec_len, 0);
    let sec6 = &mut out[start..start + sec_len];
    sec6[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec6[4] = 6;
    sec6[5] = 0;
    match values {
        InputValues::F32(sl) => {
            for (i, &v) in sl.iter().enumerate() {
                if !v.is_nan() {
                    sec6[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
                }
            }
        }
        InputValues::F64(sl) => {
            for (i, &v) in sl.iter().enumerate() {
                if !v.is_nan() {
                    sec6[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
                }
            }
        }
    }
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.50` (`spectral_simple`).
///
/// Section 5 (`24` bytes):
/// - `sec5[5..9]`: `numberOfValues` (`values.len()`)
/// - `sec5[9..11]`: DRT `50`
/// - `sec5[11..15]`: `referenceValue` (`f32` BE over `values[1..]`)
/// - `sec5[15..17]`: `binaryScaleFactor` (`signed2`)
/// - `sec5[17..19]`: `decimalScaleFactor` (`signed2`)
/// - `sec5[19]`: `bitsPerValue`
/// - `sec5[20..24]`: `realPartOf00` (`values[0]` as `f32` BE)
pub fn append_spectral_simple_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
) -> Result<(), EncodeError> {
    let vals = input_to_f64_vec(values.into(), false)?;
    if vals.is_empty() {
        return Err(EncodeError::InvalidParameter {
            msg: "Template 5.50 requires at least 1 spectral coefficient (realPartOf00)"
                .to_string(),
        });
    }

    let mut real_part_00 = vals[0] as f32;
    if !real_part_00.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("Template 5.50 realPartOf00 {} overflows IEEE f32", vals[0]),
        });
    }
    if real_part_00 == 0.0 && real_part_00.is_sign_negative() {
        real_part_00 = 0.0;
    }

    let tail = &vals[1..];
    let sp = if tail.is_empty() {
        compute_scale_params_from_minmax(0, 0.0, 0.0, bits_per_value, decimal_scale_factor)?
    } else {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in tail {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        compute_scale_params_from_minmax(
            tail.len(),
            min_v,
            max_v,
            bits_per_value,
            decimal_scale_factor,
        )?
    };

    let payload_len = if sp.is_constant || sp.bpv == 0 || tail.is_empty() {
        0
    } else {
        (tail.len() * sp.bpv as usize).div_ceil(8)
    };
    out.reserve(24 + 6 + 5 + payload_len);

    // Section 5 (24 bytes)
    let s5_start = out.len();
    out.resize(s5_start + 24, 0);
    let sec5 = &mut out[s5_start..s5_start + 24];
    sec5[0..4].copy_from_slice(&24u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(vals.len() as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&50u16.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20..24].copy_from_slice(&real_part_00.to_be_bytes());

    // Section 6 (no bitmap)
    out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

    // Section 7
    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);
    pack_simple_values_into(out, tail, &sp);
    Ok(())
}

fn estimate_laplacian_operator(vals: &[f64], pen_j: usize, sub_k: usize) -> f64 {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let mut count = 0usize;

    let mut maxv = pen_j + 1;
    let mut mmax = 0usize;
    let mut sub_k_rem = sub_k as isize;
    let mut idx = 0usize;

    while maxv > 0 {
        let mut hcount = 0usize;
        if sub_k_rem >= 0 {
            let hc = (sub_k_rem as usize) + 1;
            idx += 2 * hc;
            hcount = hc;
            sub_k_rem -= 1;
        }
        for n in (mmax + hcount)..=pen_j {
            let re = vals[idx];
            let im = if mmax == 0 { 0.0 } else { vals[idx + 1] };
            idx += 2;
            let amp = re.abs().max(im.abs());
            if amp > 0.0 && n > 0 {
                let x = ((n * (n + 1)) as f64).ln();
                let y = amp.ln();
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_xy += x * y;
                count += 1;
            }
        }
        maxv -= 1;
        mmax += 1;
    }

    if count < 2 {
        return 0.0;
    }
    let nf = count as f64;
    let denom = nf * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    let slope = (nf * sum_xy - sum_x * sum_y) / denom;
    (-slope).clamp(-5.0, 5.0)
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.51` (`spectral_complex`).
///
/// Packs the pentagonal subset `(0..=sub_k, 0..=sub_k)` as uncompressed IEEE `f32`
/// pairs in the Section 7 prefix (`unpackedSubsetPrecision = 1`), applies Laplacian
/// scaling `(n*(n+1))^p` to the remaining spectral coefficients, and simple-packs them.
#[allow(clippy::too_many_arguments)]
pub fn append_spectral_complex_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    j: u32,
    k: u32,
    m: u32,
    sub_j: u16,
    sub_k: u16,
    sub_m: u16,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    laplacian_operator: Option<f64>,
) -> Result<(), EncodeError> {
    if j != k || j != m || sub_j != sub_k || sub_j != sub_m {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "Template 5.51 requires triangular truncation J=K=M ({j},{k},{m}) and sub_j=sub_k=sub_m ({sub_j},{sub_k},{sub_m})"
            ),
        });
    }
    let pen_j = j as usize;
    let sub_k_us = sub_k as usize;
    if sub_k_us > pen_j {
        return Err(EncodeError::InvalidParameter {
            msg: format!("Template 5.51 sub_k ({sub_k_us}) exceeds J ({pen_j})"),
        });
    }

    let vals = input_to_f64_vec(values.into(), false)?;
    let n_vals = (pen_j + 1) * (pen_j + 2);
    if vals.len() != n_vals {
        return Err(EncodeError::GridSizeMismatch {
            expected: n_vals,
            actual: vals.len(),
        });
    }

    let ts = ((sub_k_us + 1) * (sub_k_us + 2)) as u32;

    if sub_k_us == pen_j {
        let d_factor = if decimal_scale_factor == 0 {
            1.0
        } else {
            10.0_f64.powi(decimal_scale_factor as i32)
        };
        let s5_start = out.len();
        out.resize(s5_start + 35, 0);
        let sec5 = &mut out[s5_start..s5_start + 35];
        sec5[0..4].copy_from_slice(&35u32.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&(n_vals as u32).to_be_bytes());
        sec5[9..11].copy_from_slice(&51u16.to_be_bytes());
        sec5[15..17].copy_from_slice(&encode_signed2(0)?);
        sec5[17..19].copy_from_slice(&encode_signed2(decimal_scale_factor as i64)?);
        sec5[19] = 0;
        sec5[20..24].copy_from_slice(&encode_signed4(0)?);
        sec5[24..26].copy_from_slice(&sub_j.to_be_bytes());
        sec5[26..28].copy_from_slice(&sub_k.to_be_bytes());
        sec5[28..30].copy_from_slice(&sub_m.to_be_bytes());
        sec5[30..34].copy_from_slice(&ts.to_be_bytes());
        sec5[34] = 1;

        out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

        let payload_len = n_vals * 4;
        let sec7_len = 5 + payload_len;
        out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
        out.push(7);
        for &v in &vals {
            let vf = (v * d_factor) as f32;
            out.extend_from_slice(&vf.to_be_bytes());
        }
        return Ok(());
    }

    let p_raw = match laplacian_operator {
        Some(p) => {
            if !p.is_finite() {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("Template 5.51 non-finite laplacian_operator {p}"),
                });
            }
            p
        }
        None => estimate_laplacian_operator(&vals, pen_j, sub_k_us),
    };
    let p_scaled = (p_raw * 1_000_000.0).round() as i64;
    let p_bytes = encode_signed4(p_scaled)?;
    let p_eff = (p_scaled as f64) / 1_000_000.0;

    let mut op_factors = vec![1.0_f64; pen_j + 1];
    for (n, slot) in op_factors.iter_mut().enumerate().skip(1) {
        *slot = ((n * (n + 1)) as f64).powf(p_eff);
    }

    let h_pairs = (sub_k_us + 1) * (sub_k_us + 2) / 2;
    let total_pairs = n_vals / 2;
    let packed_pairs = total_pairs - h_pairs;

    let mut unpacked_prefix = Vec::with_capacity(h_pairs * 8);
    let mut packed_vals = Vec::with_capacity(packed_pairs * 2);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;

    let mut maxv = pen_j + 1;
    let mut mmax = 0usize;
    let mut sub_k_rem = sub_k_us as isize;
    let mut idx = 0usize;

    while maxv > 0 {
        let mut hcount = 0usize;
        if sub_k_rem >= 0 {
            let hc = (sub_k_rem as usize) + 1;
            for _ in 0..hc {
                let re = vals[idx] as f32;
                let im = vals[idx + 1] as f32;
                unpacked_prefix.extend_from_slice(&re.to_be_bytes());
                unpacked_prefix.extend_from_slice(&im.to_be_bytes());
                idx += 2;
            }
            hcount = hc;
            sub_k_rem -= 1;
        }

        for n in (mmax + hcount)..=pen_j {
            let operat = op_factors[n];
            let re_s = vals[idx] * operat;
            if !re_s.is_finite() {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("Laplacian-scaled spectral coefficient overflowed at n={n}"),
                });
            }
            if re_s < min_v {
                min_v = re_s;
            }
            if re_s > max_v {
                max_v = re_s;
            }
            packed_vals.push(re_s);

            if mmax == 0 {
                // `decode_spectral_complex` forces imag=0.0 for m=0 and discards u1.
                packed_vals.push(f64::NAN);
            } else {
                let im_s = vals[idx + 1] * operat;
                if !im_s.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("Laplacian-scaled spectral coefficient overflowed at n={n}"),
                    });
                }
                if im_s < min_v {
                    min_v = im_s;
                }
                if im_s > max_v {
                    max_v = im_s;
                }
                packed_vals.push(im_s);
            }
            idx += 2;
        }

        maxv -= 1;
        mmax += 1;
    }

    let n_coded_packed = packed_pairs * 2;
    let sp = compute_scale_params_from_minmax(
        n_coded_packed,
        min_v,
        max_v,
        bits_per_value,
        decimal_scale_factor,
    )?;

    let packed_byte_len = if sp.is_constant || sp.bpv == 0 {
        0
    } else {
        (n_coded_packed * sp.bpv as usize).div_ceil(8)
    };

    out.reserve(35 + 6 + 5 + unpacked_prefix.len() + packed_byte_len);

    // Section 5 (35 bytes)
    let s5_start = out.len();
    out.resize(s5_start + 35, 0);
    let sec5 = &mut out[s5_start..s5_start + 35];
    sec5[0..4].copy_from_slice(&35u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_vals as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&51u16.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20..24].copy_from_slice(&p_bytes);
    sec5[24..26].copy_from_slice(&sub_j.to_be_bytes());
    sec5[26..28].copy_from_slice(&sub_k.to_be_bytes());
    sec5[28..30].copy_from_slice(&sub_m.to_be_bytes());
    sec5[30..34].copy_from_slice(&ts.to_be_bytes());
    sec5[34] = 1; // IEEE 32-bit unpacked subset

    // Section 6 (no bitmap)
    out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

    // Section 7
    let sec7_len = 5 + unpacked_prefix.len() + packed_byte_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);
    out.extend_from_slice(&unpacked_prefix);

    if !sp.is_constant && sp.bpv > 0 {
        let d_factor = if sp.dec_scale == 0 {
            1.0
        } else {
            10.0_f64.powi(sp.dec_scale as i32)
        };
        let ref_f64 = sp.ref_f32 as f64;
        let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
        let max_int = (1u64 << sp.bpv) - 1;
        let max_int_f = max_int as f64;

        let mut bw = DirectBitWriter::new(out);
        for &v in &packed_vals {
            if v.is_nan() {
                bw.write_bits(0, sp.bpv);
            } else {
                let scaled = if sp.dec_scale == 0 { v } else { v * d_factor };
                let q = quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int);
                bw.write_bits(q, sp.bpv);
            }
        }
        bw.align_to_byte();
    }

    Ok(())
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.50000` (`spectral_ieee`,
/// ECMWF local spherical harmonics IEEE floating-point packing).
///
/// Section 5 (`29` bytes):
/// - `sec5[5..9]`: `numberOfValues` (`(j + 1) * (j + 2)`)
/// - `sec5[9..11]`: DRT `50000`
/// - `sec5[11..15]`: `referenceValue` (`0.0_f32` BE)
/// - `sec5[15..17]`: `binaryScaleFactor` (`0`)
/// - `sec5[17..19]`: `decimalScaleFactor` (`0`)
/// - `sec5[19]`: `bitsPerValue` (`0`)
/// - `sec5[20..24]`: `laplacianScalingFactor` (`0`)
/// - `sec5[24..28]`: `TS` (`(j + 1) * (j + 2)`)
/// - `sec5[28]`: `unpackedSubsetPrecision` (`1` = IEEE 32-bit, `2` = IEEE 64-bit)
#[allow(clippy::too_many_arguments)]
pub fn append_spectral_ieee_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    j: u32,
    k: u32,
    m: u32,
    precision: u8,
) -> Result<(), EncodeError> {
    if precision != 1 && precision != 2 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!(
                "Template 5.50000 unpackedSubsetPrecision={precision} must be 1 (32-bit) or 2 (64-bit)"
            ),
        });
    }
    if j != k || j != m {
        return Err(EncodeError::InvalidParameter {
            msg: format!("Template 5.50000 requires triangular truncation J=K=M ({j},{k},{m})"),
        });
    }

    let values = values.into();
    let expected = (j as usize + 1) * (j as usize + 2);
    if values.len() != expected {
        return Err(EncodeError::GridSizeMismatch {
            expected,
            actual: values.len(),
        });
    }

    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("Template 5.50000 does not permit non-finite value {v}"),
                    });
                }
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("Template 5.50000 does not permit non-finite value {v}"),
                    });
                }
            }
        }
    }

    let elem_bytes = if precision == 1 { 4 } else { 8 };
    let payload_len = expected * elem_bytes;
    out.reserve(29 + 6 + 5 + payload_len);

    // Section 5 (29 bytes)
    let s5_start = out.len();
    out.resize(s5_start + 29, 0);
    let sec5 = &mut out[s5_start..s5_start + 29];
    sec5[0..4].copy_from_slice(&29u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(expected as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&50000u16.to_be_bytes());
    sec5[24..28].copy_from_slice(&(expected as u32).to_be_bytes());
    sec5[28] = precision;

    // Section 6 (no bitmap)
    out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

    // Section 7
    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);
    match (values, precision) {
        (InputValues::F32(sl), 1) => {
            for &v in sl {
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
        (InputValues::F32(sl), _) => {
            for &v in sl {
                out.extend_from_slice(&(v as f64).to_be_bytes());
            }
        }
        (InputValues::F64(sl), 1) => {
            for &v in sl {
                out.extend_from_slice(&(v as f32).to_be_bytes());
            }
        }
        (InputValues::F64(sl), _) => {
            for &v in sl {
                out.extend_from_slice(&v.to_be_bytes());
            }
        }
    }

    Ok(())
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.61` (`grid_simple_log_preprocessing`).
///
/// Chooses shift `b` (`preProcessingParameter`) so `v + b > 0` (when `None`, `b = 1.0 - min_val`
/// if `min_val < 1.0`, else `0.0`), transforms valid values to `ln(v + b)`, and simple-packs them
/// with an automatic Section 6 bitmap when NaNs are present.
pub fn append_log_simple_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    pre_processing_parameter: Option<f32>,
) -> Result<(), EncodeError> {
    if bits_per_value > 24 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("Template 5.61 bits_per_value={bits_per_value} exceeds max 24"),
        });
    }

    let values = values.into();
    let mut n_coded = 0usize;
    let mut has_nan = false;
    let mut min_raw = f64::INFINITY;
    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if v.is_nan() {
                    has_nan = true;
                    continue;
                }
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("non-finite value {v} cannot be encoded in GRIB2"),
                    });
                }
                let vf = v as f64;
                n_coded += 1;
                if vf < min_raw {
                    min_raw = vf;
                }
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if v.is_nan() {
                    has_nan = true;
                    continue;
                }
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: format!("non-finite value {v} cannot be encoded in GRIB2"),
                    });
                }
                n_coded += 1;
                if v < min_raw {
                    min_raw = v;
                }
            }
        }
    }

    let b_f32: f32 = if n_coded == 0 {
        pre_processing_parameter.unwrap_or(0.0)
    } else if let Some(b_user) = pre_processing_parameter {
        if !b_user.is_finite() || min_raw + (b_user as f64) <= 0.0 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "Template 5.61 preProcessingParameter={b_user} must satisfy min_val + b > 0 (min_val={min_raw})"
                ),
            });
        }
        b_user
    } else if min_raw < 1.0 {
        let mut b = (1.0 - min_raw) as f32;
        if !b.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("Template 5.61 shift for min_val={min_raw} overflows IEEE f32"),
            });
        }
        while min_raw + (b as f64) <= 0.0 {
            b = f32_step_up(b);
            if !b.is_finite() {
                return Err(EncodeError::InvalidParameter {
                    msg: format!("Template 5.61 shift for min_val={min_raw} overflows IEEE f32"),
                });
            }
        }
        b
    } else {
        0.0
    };

    let b_f64 = b_f32 as f64;
    let mut log_vals = Vec::with_capacity(n_coded);
    let mut min_log = f64::INFINITY;
    let mut max_log = f64::NEG_INFINITY;
    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if !v.is_nan() {
                    let vf = v as f64;
                    let y = (vf + b_f64).ln();
                    if !y.is_finite() {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!("ln({vf} + {b_f64}) is non-finite"),
                        });
                    }
                    if y < min_log {
                        min_log = y;
                    }
                    if y > max_log {
                        max_log = y;
                    }
                    log_vals.push(y);
                }
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if !v.is_nan() {
                    let y = (v + b_f64).ln();
                    if !y.is_finite() {
                        return Err(EncodeError::InvalidParameter {
                            msg: format!("ln({v} + {b_f64}) is non-finite"),
                        });
                    }
                    if y < min_log {
                        min_log = y;
                    }
                    if y > max_log {
                        max_log = y;
                    }
                    log_vals.push(y);
                }
            }
        }
    }

    let sp = compute_scale_params_from_minmax(
        n_coded,
        min_log,
        max_log,
        bits_per_value,
        decimal_scale_factor,
    )?;

    let payload_len = if sp.is_constant || sp.bpv == 0 || n_coded == 0 {
        0
    } else {
        (n_coded * sp.bpv as usize).div_ceil(8)
    };
    let sec6_len = if has_nan {
        6 + values.len().div_ceil(8)
    } else {
        6
    };
    out.reserve(24 + sec6_len + 5 + payload_len);

    // Section 5 (24 bytes)
    let s5_start = out.len();
    out.resize(s5_start + 24, 0);
    let sec5 = &mut out[s5_start..s5_start + 24];
    sec5[0..4].copy_from_slice(&24u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&61u16.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20..24].copy_from_slice(&b_f32.to_be_bytes());

    append_nan_section6(out, values, has_nan);

    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);
    pack_simple_values_into(out, &log_vals, &sp);
    Ok(())
}

#[inline]
fn count_rle_tokens(run_len: usize, range: u64) -> usize {
    if run_len <= 1 {
        return 1;
    }
    let mut rem = (run_len - 1) as u64;
    let mut n = 1usize;
    while rem > 0 {
        rem /= range;
        n += 1;
    }
    n
}

#[inline]
fn quantize_rle_sample(v: f64, d_factor: f64, dec_zero: bool) -> Result<i32, EncodeError> {
    if v.is_nan() {
        return Ok(-1);
    }
    if !v.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("non-finite value {v} cannot be encoded in GRIB2"),
        });
    }
    let scaled = if dec_zero { v } else { v * d_factor };
    if !scaled.is_finite() || scaled <= -0.5 || scaled >= (u16::MAX as f64) + 0.5 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "Template 5.200 quantized value {} out of u16 range (0..=65535)",
                scaled.round()
            ),
        });
    }
    let q = if scaled < 0.0 {
        0i32
    } else {
        (scaled + 0.5) as i32
    };
    Ok(q)
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.200` (`grid_run_length`).
///
/// Quantizes non-NaN values to `u16` categorical levels scaled by `10^decimal_scale_factor`,
/// maps NaNs to level `0` (missing), and emits RLE packets compatible with `ecCodes`.
/// Passing `bits_per_value = 0` automatically selects `8` (or `16` when `mvl >= 255`).
pub fn append_run_length_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    bits_per_value: u8,
    decimal_scale_factor: u8,
    level_values: Option<&[u16]>,
) -> Result<(), EncodeError> {
    let values = values.into();
    let n_total = values.len();
    let d_factor = 10.0_f64.powi(decimal_scale_factor as i32);
    let dec_zero = decimal_scale_factor == 0;

    let mut seen = [0u64; 1024];
    let track_unique = level_values.is_none();
    let mut runs: Vec<(i32, usize)> = Vec::with_capacity((n_total / 16).clamp(16, 65536));

    macro_rules! scan_rle_slice {
        ($sl:expr) => {{
            for &v in $sl {
                let key = quantize_rle_sample(v as f64, d_factor, dec_zero)?;
                if track_unique && key >= 0 {
                    let k = key as usize;
                    seen[k >> 6] |= 1u64 << (k & 63);
                }
                if let Some(last) = runs.last_mut() {
                    if last.0 == key {
                        last.1 += 1;
                        continue;
                    }
                }
                runs.push((key, 1));
            }
        }};
    }

    match values {
        InputValues::F32(sl) => scan_rle_slice!(sl),
        InputValues::F64(sl) => scan_rle_slice!(sl),
    }

    let table: Vec<u16> = match level_values {
        Some(t) => {
            if t.is_empty() || t.len() > u16::MAX as usize {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "Template 5.200 level_values length {} must be in 1..=65535",
                        t.len()
                    ),
                });
            }
            t.to_vec()
        }
        None => {
            let mut uniq = Vec::new();
            for (word_idx, &word) in seen.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let bit = w.trailing_zeros() as usize;
                    uniq.push(((word_idx << 6) | bit) as u16);
                    w &= w - 1;
                }
            }
            if uniq.is_empty() {
                uniq.push(0);
            }
            if uniq.len() > u16::MAX as usize {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "Template 5.200 unique level count {} exceeds 65535",
                        uniq.len()
                    ),
                });
            }
            uniq
        }
    };

    let mv = table.len();
    let mvl = mv;
    let bpv = if bits_per_value == 0 {
        if mvl < 255 {
            8u8
        } else {
            16u8
        }
    } else {
        bits_per_value
    };
    if bpv == 0 || bpv > 24 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("Template 5.200 bits_per_value={bpv} must be in 1..=24"),
        });
    }
    let max_code = (1u64 << bpv) - 1;
    if (mvl as u64) >= max_code {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "Template 5.200 bits_per_value={bpv} (max={max_code}) leaves zero range for mvl={mvl}"
            ),
        });
    }
    let range = max_code - (mvl as u64);

    // Map run keys (-1 => 0 missing, 0..=65535 => 1..=mv) in O(1) per run.
    let mut val_to_code = vec![0u16; 65536];
    for (idx, &lv) in table.iter().enumerate() {
        val_to_code[lv as usize] = (idx + 1) as u16;
    }
    for (key, _) in &mut runs {
        if *key < 0 {
            *key = 0;
        } else {
            let code = val_to_code[*key as usize];
            if code == 0 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "Template 5.200 quantized level {} missing from level_values",
                        *key
                    ),
                });
            }
            *key = code as i32;
        }
    }

    // Avoid odd-token trailing 0-nibble ambiguity in ecCodes when bpv == 4.
    if bpv == 4 {
        let total_toks: usize = runs.iter().map(|&(_, l)| count_rle_tokens(l, range)).sum();
        if total_toks % 2 == 1 {
            if let Some(pos) = runs.iter().position(|&(_, l)| {
                l >= 3 && count_rle_tokens(l - 1, range) == count_rle_tokens(l, range)
            }) {
                let (lvl, l) = runs[pos];
                runs[pos].1 = l - 1;
                runs.insert(pos + 1, (lvl, 1));
            }
        }
    }

    let total_tokens: usize = runs.iter().map(|&(_, l)| count_rle_tokens(l, range)).sum();
    let payload_len = (total_tokens * bpv as usize).div_ceil(8);
    let sec5_len = 17 + 2 * mv;
    out.reserve(sec5_len + 6 + 5 + payload_len);

    // Section 5
    let s5_start = out.len();
    out.resize(s5_start + sec5_len, 0);
    let sec5 = &mut out[s5_start..s5_start + sec5_len];
    sec5[0..4].copy_from_slice(&(sec5_len as u32).to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_total as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&200u16.to_be_bytes());
    sec5[11] = bpv;
    sec5[12..14].copy_from_slice(&(mvl as u16).to_be_bytes());
    sec5[14..16].copy_from_slice(&(mv as u16).to_be_bytes());
    sec5[16] = decimal_scale_factor;
    for (i, &lv) in table.iter().enumerate() {
        sec5[17 + 2 * i..19 + 2 * i].copy_from_slice(&lv.to_be_bytes());
    }

    // Section 6 (no bitmap; missing encoded as level 0)
    out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

    // Section 7
    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    let mvl_u64 = mvl as u64;
    if bpv == 8 {
        for &(lvl, len) in &runs {
            out.push(lvl as u8);
            if len > 1 {
                let mut rem = (len - 1) as u64;
                while rem > 0 {
                    let digit = rem % range;
                    rem /= range;
                    out.push((mvl_u64 + 1 + digit) as u8);
                }
            }
        }
    } else if bpv == 16 {
        for &(lvl, len) in &runs {
            out.extend_from_slice(&(lvl as u16).to_be_bytes());
            if len > 1 {
                let mut rem = (len - 1) as u64;
                while rem > 0 {
                    let digit = rem % range;
                    rem /= range;
                    out.extend_from_slice(&((mvl_u64 + 1 + digit) as u16).to_be_bytes());
                }
            }
        }
    } else {
        let mut bw = DirectBitWriter::new(out);
        for &(lvl, len) in &runs {
            bw.write_bits(lvl as u64, bpv);
            if len > 1 {
                let mut rem = (len - 1) as u64;
                while rem > 0 {
                    let digit = rem % range;
                    rem /= range;
                    bw.write_bits(mvl_u64 + 1 + digit, bpv);
                }
            }
        }
        bw.align_to_byte();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    use crate::bitstream::{signed2, signed4, u16_be, OutputSlice};
    use crate::decode::extra_codecs::{
        decode_grib1_matrix, decode_grib2_log_simple, decode_grib2_run_length,
    };
    use crate::decode::scanning::grib2_bitmap;
    use crate::decode::spectral::{decode_spectral_complex, UnpackedFloatFormat};
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::encode::{
        build_section0, build_section1, build_section3, build_section4, Grib2EncodeSpec, GridSpec,
    };
    use crate::header::GribFile;

    fn build_grib2_msg_with_5_6_7<F>(spec: &Grib2EncodeSpec, append_fn: F) -> Vec<u8>
    where
        F: FnOnce(&mut Vec<u8>) -> Result<(), EncodeError>,
    {
        let s1 = build_section1(spec);
        let s3 = build_section3(spec).unwrap();
        let s4 = build_section4(spec).unwrap();
        let mut msg = Vec::new();
        msg.resize(16, 0);
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s3);
        msg.extend_from_slice(&s4);
        append_fn(&mut msg).unwrap();
        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[0..16].copy_from_slice(&build_section0(spec.discipline, total));
        msg
    }

    fn run_eccodes_python(script: &str, stdin_bytes: &[u8]) -> Option<Vec<u8>> {
        let mut child = Command::new("python3")
            .arg("-B")
            .arg("-c")
            .arg(script)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(stdin_bytes).ok()?;
        }
        let output = child.wait_with_output().ok()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if stderr.contains("No module named 'eccodes'")
                || (stderr.contains("eccodes") && stderr.contains("ModuleNotFoundError"))
                || stderr.contains("Unable to load ecCodes")
                || stderr.contains("Cannot find the ecCodes library")
            {
                return None;
            }
            panic!(
                "ecCodes Python cross-check failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                stderr
            );
        }
        Some(output.stdout)
    }

    fn parse_f64_lines(stdout: &[u8]) -> Vec<f64> {
        String::from_utf8(stdout.to_vec())
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>().unwrap())
            .collect()
    }

    #[test]
    fn spectral_simple_5_50_roundtrip_and_eccodes_crosscheck() {
        let j = 4u32;
        let n_vals = ((j + 1) * (j + 2)) as usize;
        let mut vals = vec![0.0_f64; n_vals];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = (i as f64) * 0.5 - 4.25;
        }
        for m0 in 0..=(j as usize) {
            vals[2 * m0 + 1] = 0.0;
        }

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };
        let msg = build_grib2_msg_with_5_6_7(&spec, |out| {
            append_spectral_simple_sections_5_6_7(out, &vals, 16, 0)
        });

        // Decode with gribx-core's own decode_submessage (Template 5.50).
        let gf = GribFile::from_bytes(msg.clone());
        let sub = &gf.submessages()[0];
        let mut grid = crate::grid::GridInfo::default();
        grid.number_of_points = n_vals;
        let mut decoded = vec![0.0_f64; n_vals];
        let mut os = OutputSlice::F64(&mut decoded);
        decode_submessage(gf.as_bytes(), sub, &grid, DecodeOptions::default(), &mut os).unwrap();
        for (i, (&orig, &got)) in vals.iter().zip(decoded.iter()).enumerate() {
            assert!(
                (orig - got).abs() < 1e-3,
                "5.50 idx={i} orig={orig} got={got}"
            );
        }

        // Cross-check with ecCodes 2.50.0.
        let py = r#"
import sys, eccodes as ec
data = sys.stdin.buffer.read()
gid = ec.codes_new_from_message(data)
assert ec.codes_get(gid, 'dataRepresentationTemplateNumber') == 50
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))
"#;
        if let Some(stdout) = run_eccodes_python(py, &msg) {
            let ec_vals = parse_f64_lines(&stdout);
            assert_eq!(ec_vals.len(), n_vals);
            for (i, (&g, &e)) in decoded.iter().zip(ec_vals.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-12,
                    "5.50 ecCodes diff idx={i}: {g} vs {e}"
                );
            }
        }
    }

    #[test]
    fn spectral_complex_5_51_roundtrip_and_eccodes_crosscheck() {
        let j = 6u32;
        let sub_k = 2u16;
        let n_vals = ((j + 1) * (j + 2)) as usize;
        let mut vals = vec![0.0_f64; n_vals];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = ((i as f64) * 0.37).sin() * 10.0 / (1.0 + (i as f64) * 0.1);
        }
        for m0 in 0..=(j as usize) {
            vals[2 * m0 + 1] = 0.0;
        }

        for lap_opt in [None, Some(0.5_f64)] {
            let mut spec = Grib2EncodeSpec::default();
            spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };
            let msg = build_grib2_msg_with_5_6_7(&spec, |out| {
                append_spectral_complex_sections_5_6_7(
                    out, &vals, j, j, j, sub_k, sub_k, sub_k, 16, 0, lap_opt,
                )
            });

            let gf = GribFile::from_bytes(msg.clone());
            let sub = &gf.submessages()[0];
            let mut grid = crate::grid::GridInfo::default();
            grid.number_of_points = n_vals;
            grid.j_param = Some(j);
            grid.k_param = Some(j);
            grid.m_param = Some(j);
            let mut decoded = vec![0.0_f64; n_vals];
            let mut os = OutputSlice::F64(&mut decoded);
            decode_submessage(gf.as_bytes(), sub, &grid, DecodeOptions::default(), &mut os)
                .unwrap();

            for (i, (&orig, &got)) in vals.iter().zip(decoded.iter()).enumerate() {
                assert!(
                    (orig - got).abs() < 2e-3,
                    "5.51 lap={lap_opt:?} idx={i} orig={orig} got={got}"
                );
            }

            // Direct check against decode_spectral_complex.
            let sec5 = sub.sections[5].unwrap().slice(gf.as_bytes());
            let sec7 = sub.sections[7].unwrap().slice(gf.as_bytes());
            let tpl = &sec5[11..];
            let ref_val = crate::bitstream::f32_be(&tpl[0..4]) as f64;
            let bin_scale = signed2(&tpl[4..6]) as i32;
            let dec_scale = signed2(&tpl[6..8]) as i32;
            let bpv = tpl[8];
            let lap = (signed4(&tpl[9..13]) as f64) / 1_000_000.0;
            let sj = u16_be(&tpl[13..15]) as usize;
            let sk = u16_be(&tpl[15..17]) as usize;
            let sm = u16_be(&tpl[17..19]) as usize;
            let mut direct = vec![0.0_f64; n_vals];
            let mut dos = OutputSlice::F64(&mut direct);
            decode_spectral_complex(
                &sec7[5..],
                bpv,
                ref_val,
                bin_scale,
                dec_scale,
                lap,
                sj,
                sk,
                sm,
                j as usize,
                j as usize,
                j as usize,
                UnpackedFloatFormat::Ieee32,
                false,
                &mut dos,
            )
            .unwrap();
            assert_eq!(decoded, direct);

            // Cross-check with ecCodes 2.50.0.
            let py = r#"
import sys, eccodes as ec
data = sys.stdin.buffer.read()
gid = ec.codes_new_from_message(data)
assert ec.codes_get(gid, 'dataRepresentationTemplateNumber') == 51
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))
"#;
            if let Some(stdout) = run_eccodes_python(py, &msg) {
                let ec_vals = parse_f64_lines(&stdout);
                assert_eq!(ec_vals.len(), n_vals);
                for (i, (&g, &e)) in decoded.iter().zip(ec_vals.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-10,
                        "5.51 ecCodes diff idx={i}: {g} vs {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn log_simple_5_61_roundtrip_bitmap_and_eccodes_crosscheck() {
        let vals = vec![-2.0, -1.0, f64::NAN, 0.0, 1.0, 2.5, 10.0, 100.0];
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 30.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let msg = build_grib2_msg_with_5_6_7(&spec, |out| {
            append_log_simple_sections_5_6_7(out, &vals, 16, 0, None)
        });

        let gf = GribFile::from_bytes(msg.clone());
        let sub = &gf.submessages()[0];
        let sec5 = sub.sections[5].unwrap().slice(gf.as_bytes());
        let sec6 = sub.sections[6].map(|s| s.slice(gf.as_bytes()));
        let sec7 = sub.sections[7].unwrap().slice(gf.as_bytes());
        let bmp = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index).unwrap();

        let mut decoded = vec![0.0_f64; vals.len()];
        let mut os = OutputSlice::F64(&mut decoded);
        decode_grib2_log_simple(
            &sec5[11..],
            &sec7[5..],
            sub,
            vals.len(),
            bmp,
            f64::NAN,
            &mut os,
        )
        .unwrap();

        for (i, (&orig, &got)) in vals.iter().zip(decoded.iter()).enumerate() {
            if orig.is_nan() {
                assert!(got.is_nan(), "5.61 idx={i} expected NaN");
            } else {
                assert!(
                    (orig - got).abs() < 1e-2,
                    "5.61 idx={i} orig={orig} got={got}"
                );
            }
        }

        // Cross-check with ecCodes 2.50.0.
        let py = r#"
import sys, eccodes as ec
data = sys.stdin.buffer.read()
gid = ec.codes_new_from_message(data)
assert ec.codes_get(gid, 'dataRepresentationTemplateNumber') == 61
ec.codes_set(gid, 'missingValue', -9999.0)
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))
"#;
        if let Some(stdout) = run_eccodes_python(py, &msg) {
            let ec_vals = parse_f64_lines(&stdout);
            assert_eq!(ec_vals.len(), vals.len());
            for (i, (&g, &e)) in decoded.iter().zip(ec_vals.iter()).enumerate() {
                if g.is_nan() {
                    assert_eq!(e, -9999.0, "5.61 idx={i} expected missing");
                } else {
                    assert!(
                        (g - e).abs() < 1e-9,
                        "5.61 ecCodes diff idx={i}: {g} vs {e}"
                    );
                }
            }
        }

        // Also test ecCodes-generated 5.61 decoded by decode_grib2_log_simple.
        let gen_py = r#"
import sys, eccodes as ec
gid = ec.codes_grib_new_from_samples('regular_ll_sfc_grib2')
ec.codes_set(gid, 'Ni', 3)
ec.codes_set(gid, 'Nj', 2)
ec.codes_set(gid, 'numberOfDataPoints', 6)
ec.codes_set(gid, 'packingType', 'grid_simple_log_preprocessing')
ec.codes_set(gid, 'bitsPerValue', 16)
ec.codes_set(gid, 'decimalScaleFactor', 1)
ec.codes_set(gid, 'bitmapPresent', 1)
m = ec.codes_get(gid, 'missingValue')
ec.codes_set_values(gid, [-3.5, m, 0.0, 4.2, 18.7, 99.1])
sys.stdout.buffer.write(ec.codes_get_message(gid))
ec.codes_release(gid)
"#;
        if let Some(ec_msg) = run_eccodes_python(gen_py, &[]) {
            let gf2 = GribFile::from_bytes(ec_msg.clone());
            let sub2 = &gf2.submessages()[0];
            let s5 = sub2.sections[5].unwrap().slice(gf2.as_bytes());
            let s6 = sub2.sections[6].map(|s| s.slice(gf2.as_bytes()));
            let s7 = sub2.sections[7].unwrap().slice(gf2.as_bytes());
            let bmp2 = grib2_bitmap(s6, sub2.msg_offset, sub2.msg_len, sub2.sub_index).unwrap();
            let mut dec2 = vec![0.0_f64; 6];
            let mut os2 = OutputSlice::F64(&mut dec2);
            decode_grib2_log_simple(&s5[11..], &s7[5..], sub2, 6, bmp2, -9999.0, &mut os2).unwrap();
            let ec_read = run_eccodes_python(
                "import sys, eccodes as ec\ngid=ec.codes_new_from_message(sys.stdin.buffer.read())\ne=ec.codes_get_values(gid)\nec.codes_release(gid)\nfor v in e: print(repr(float(v)))",
                &ec_msg,
            )
            .unwrap();
            let expected = parse_f64_lines(&ec_read);
            for (i, (&g, &e)) in dec2.iter().zip(expected.iter()).enumerate() {
                if e == 9999.0 {
                    assert_eq!(g, -9999.0);
                } else {
                    assert!(
                        (g - e).abs() < 1e-10,
                        "5.61 ecCodes->rust idx={i}: {g} vs {e}"
                    );
                }
            }
        }
    }

    #[test]
    fn run_length_5_200_roundtrip_and_eccodes_crosscheck() {
        let mut vals = vec![f64::NAN, 0.0, 0.0, 1.5, 1.5, 1.5];
        vals.extend(std::iter::repeat_n(3.0, 25));
        vals.extend_from_slice(&[f64::NAN, f64::NAN, 0.0]);

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: vals.len() as u32,
            nj: 1,
            lat_first: 0.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: (vals.len() - 1) as f64,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        for bpv in [0u8, 4, 8, 12] {
            let msg = build_grib2_msg_with_5_6_7(&spec, |out| {
                append_run_length_sections_5_6_7(out, &vals, bpv, 1, None)
            });

            let gf = GribFile::from_bytes(msg.clone());
            let sub = &gf.submessages()[0];
            let sec5 = sub.sections[5].unwrap().slice(gf.as_bytes());
            let sec6 = sub.sections[6].map(|s| s.slice(gf.as_bytes()));
            let sec7 = sub.sections[7].unwrap().slice(gf.as_bytes());
            let bmp = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index).unwrap();

            let mut decoded = vec![0.0_f64; vals.len()];
            let mut os = OutputSlice::F64(&mut decoded);
            decode_grib2_run_length(
                &sec5[11..],
                &sec7[5..],
                sub,
                vals.len(),
                bmp,
                -9999.0,
                &mut os,
            )
            .unwrap();

            for (i, (&orig, &got)) in vals.iter().zip(decoded.iter()).enumerate() {
                if orig.is_nan() {
                    assert_eq!(got, -9999.0, "5.200 bpv={bpv} idx={i}");
                } else {
                    assert!(
                        (orig - got).abs() < 1e-12,
                        "5.200 bpv={bpv} idx={i}: {orig} vs {got}"
                    );
                }
            }

            let py = r#"
import sys, eccodes as ec
data = sys.stdin.buffer.read()
gid = ec.codes_new_from_message(data)
assert ec.codes_get(gid, 'dataRepresentationTemplateNumber') == 200
ec.codes_set(gid, 'missingValue', -9999.0)
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))
"#;
            if let Some(stdout) = run_eccodes_python(py, &msg) {
                let ec_vals = parse_f64_lines(&stdout);
                assert_eq!(ec_vals, decoded, "5.200 bpv={bpv} ecCodes mismatch");
            }
        }

        // Also test ecCodes-generated 5.200 (long run 500 + decimalScaleFactor=1 + missing=0) decoded by Rust.
        let gen_py = r#"
import sys, eccodes as ec
gid = ec.codes_grib_new_from_samples('regular_ll_sfc_grib2')
vals = [1.0]*20 + [9999.0]*5 + [2.0]*500 + [3.0]*3
ec.codes_set(gid, 'Ni', len(vals))
ec.codes_set(gid, 'Nj', 1)
ec.codes_set(gid, 'numberOfDataPoints', len(vals))
ec.codes_set(gid, 'packingType', 'grid_run_length')
ec.codes_set(gid, 'numberOfValues', len(vals))
ec.codes_set(gid, 'bitsPerValue', 8)
ec.codes_set(gid, 'maxLevelValue', 3)
ec.codes_set(gid, 'numberOfLevelValues', 3)
ec.codes_set(gid, 'decimalScaleFactor', 1)
ec.codes_set_array(gid, 'levelValues', [10, 20, 30])
ec.codes_set_values(gid, vals)
sys.stdout.buffer.write(ec.codes_get_message(gid))
ec.codes_release(gid)
"#;
        if let Some(ec_msg) = run_eccodes_python(gen_py, &[]) {
            let gf = GribFile::from_bytes(ec_msg);
            let sub = &gf.submessages()[0];
            let sec5 = sub.sections[5].unwrap().slice(gf.as_bytes());
            let sec7 = sub.sections[7].unwrap().slice(gf.as_bytes());
            let mut dec = vec![0.0_f64; 528];
            let mut os = OutputSlice::F64(&mut dec);
            decode_grib2_run_length(&sec5[11..], &sec7[5..], sub, 528, None, f64::NAN, &mut os)
                .unwrap();
            assert_eq!(dec[0..20], vec![1.0; 20]);
            assert!(dec[20..25].iter().all(|v| v.is_nan()));
            assert_eq!(dec[25..525], vec![2.0; 500]);
            assert_eq!(dec[525..528], vec![3.0; 3]);
        }
    }

    #[test]
    fn grib1_matrix_decoder_matches_eccodes() {
        let gen_py = r#"
import sys, eccodes as ec
# 1) Scalar matrix (NR=0, NC=0) with bitmap and NC1=1 coefficient
gid = ec.codes_grib_new_from_samples('regular_ll_sfc_grib1')
ec.codes_set(gid, 'Ni', 2)
ec.codes_set(gid, 'Nj', 2)
ec.codes_set(gid, 'packingType', 'grid_simple_matrix')
ec.codes_set(gid, 'bitsPerValue', 16)
ec.codes_set(gid, 'bitmapPresent', 1)
m = ec.codes_get(gid, 'missingValue')
ec.codes_set_values(gid, [10.5, m, 30.25, 40.75])
sys.stdout.buffer.write(ec.codes_get_message(gid))
ec.codes_release(gid)
"#;
        if let Some(ec_msg) = run_eccodes_python(gen_py, &[]) {
            let gf = GribFile::from_bytes(ec_msg.clone());
            let sub = &gf.submessages()[0];
            let sec1 = sub.sections[1].unwrap().slice(gf.as_bytes());
            let sec3 = sub.sections[3].map(|s| s.slice(gf.as_bytes()));
            let sec4 = sub.sections[4].unwrap().slice(gf.as_bytes());
            let dec_scale = signed2(&sec1[26..28]) as i32;
            let bin_scale = signed2(&sec4[4..6]) as i32;
            let ref_val = crate::bitstream::ibm_to_f64(crate::bitstream::u32_be(&sec4[6..10]));
            let bmp = crate::decode::scanning::grib1_bitmap(
                sec3,
                sub.msg_offset,
                sub.msg_len,
                sub.sub_index,
            )
            .unwrap();
            let mut dec = vec![0.0_f64; 4];
            let mut os = OutputSlice::F64(&mut dec);
            decode_grib1_matrix(
                sec4, sub, 4, bin_scale, dec_scale, ref_val, bmp, -9999.0, &mut os,
            )
            .unwrap();

            let ec_read = run_eccodes_python(
                "import sys, eccodes as ec\ngid=ec.codes_new_from_message(sys.stdin.buffer.read())\nec.codes_set(gid,'missingValue',-9999.0)\ne=ec.codes_get_values(gid)\nec.codes_release(gid)\nfor v in e: print(repr(float(v)))",
                &ec_msg,
            )
            .unwrap();
            let expected = parse_f64_lines(&ec_read);
            for (i, (&g, &e)) in dec.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-6,
                    "GRIB1 matrix scalar idx={i}: {g} vs {e}"
                );
            }
        }

        let gen_py_2d = r#"
import sys, eccodes as ec
# 2) 2D matrix (NR=2, NC=3) with bitmap
gid = ec.codes_grib_new_from_samples('regular_ll_sfc_grib1')
ec.codes_set(gid, 'Ni', 2)
ec.codes_set(gid, 'Nj', 2)
ec.codes_set(gid, 'packingType', 'grid_simple_matrix')
ec.codes_set(gid, 'bitsPerValue', 12)
ec.codes_set(gid, 'NR', 2)
ec.codes_set(gid, 'NC', 3)
ec.codes_set(gid, 'bitmapPresent', 1)
m = ec.codes_get(gid, 'missingValue')
vals = [float(i) for i in range(24)]
vals[5] = m
vals[17] = m
ec.codes_set_values(gid, vals)
sys.stdout.buffer.write(ec.codes_get_message(gid))
ec.codes_release(gid)
"#;
        if let Some(ec_msg) = run_eccodes_python(gen_py_2d, &[]) {
            let gf = GribFile::from_bytes(ec_msg.clone());
            let sub = &gf.submessages()[0];
            let sec1 = sub.sections[1].unwrap().slice(gf.as_bytes());
            let sec3 = sub.sections[3].map(|s| s.slice(gf.as_bytes()));
            let sec4 = sub.sections[4].unwrap().slice(gf.as_bytes());
            let dec_scale = signed2(&sec1[26..28]) as i32;
            let bin_scale = signed2(&sec4[4..6]) as i32;
            let ref_val = crate::bitstream::ibm_to_f64(crate::bitstream::u32_be(&sec4[6..10]));
            let bmp = crate::decode::scanning::grib1_bitmap(
                sec3,
                sub.msg_offset,
                sub.msg_len,
                sub.sub_index,
            )
            .unwrap();
            let mut dec = vec![0.0_f64; 24];
            let mut os = OutputSlice::F64(&mut dec);
            decode_grib1_matrix(
                sec4, sub, 4, bin_scale, dec_scale, ref_val, bmp, -9999.0, &mut os,
            )
            .unwrap();

            let ec_read = run_eccodes_python(
                "import sys, eccodes as ec\ngid=ec.codes_new_from_message(sys.stdin.buffer.read())\nec.codes_set(gid,'missingValue',-9999.0)\ne=ec.codes_get_values(gid)\nec.codes_release(gid)\nfor v in e: print(repr(float(v)))",
                &ec_msg,
            )
            .unwrap();
            let expected = parse_f64_lines(&ec_read);
            for (i, (&g, &e)) in dec.iter().zip(expected.iter()).enumerate() {
                assert!((g - e).abs() < 1e-6, "GRIB1 matrix 2D idx={i}: {g} vs {e}");
            }
        }
    }

    #[test]
    fn extra_encoders_edge_cases_constant_nan_sub_eq_pen_and_validation() {
        // 5.50 constant tail and decimalScaleFactor=2
        let vals_550 = vec![-2.5_f32, 3.25, 3.25, 3.25];
        let mut out = Vec::new();
        append_spectral_simple_sections_5_6_7(&mut out, &vals_550, 12, 2).unwrap();
        assert_eq!(out[19], 0); // constant tail sets bpv=0

        // Reject NaN in spectral
        assert!(matches!(
            append_spectral_simple_sections_5_6_7(
                &mut Vec::new(),
                [1.0_f64, f64::NAN].as_slice(),
                16,
                0
            ),
            Err(EncodeError::InvalidParameter { .. })
        ));

        // 5.51 sub_k == pen_j (all unpacked) + dec_scale=2
        let j = 2u32;
        let n_vals = ((j + 1) * (j + 2)) as usize;
        let vals_551: Vec<f32> = (0..n_vals).map(|i| i as f32 * 0.25).collect();
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };
        let msg = build_grib2_msg_with_5_6_7(&spec, |buf| {
            append_spectral_complex_sections_5_6_7(
                buf,
                &vals_551,
                j,
                j,
                j,
                2,
                2,
                2,
                16,
                2,
                Some(0.5),
            )
        });
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let mut grid = crate::grid::GridInfo::default();
        grid.number_of_points = n_vals;
        grid.j_param = Some(j);
        grid.k_param = Some(j);
        grid.m_param = Some(j);
        let mut dec = vec![0.0_f64; n_vals];
        let mut os = OutputSlice::F64(&mut dec);
        decode_submessage(gf.as_bytes(), sub, &grid, DecodeOptions::default(), &mut os).unwrap();
        for (i, (&orig, &got)) in vals_551.iter().zip(dec.iter()).enumerate() {
            assert!((orig as f64 - got).abs() < 1e-4, "5.51 sub==pen idx={i}");
        }

        // 5.61 constant negative & all-NaN & invalid shift
        let mut out_const = Vec::new();
        append_log_simple_sections_5_6_7(&mut out_const, [-5.0_f64; 4].as_slice(), 16, 0, None)
            .unwrap();
        assert_eq!(out_const[19], 0);
        let mut out_nan = Vec::new();
        append_log_simple_sections_5_6_7(&mut out_nan, [f64::NAN; 4].as_slice(), 16, 0, None)
            .unwrap();
        assert!(matches!(
            append_log_simple_sections_5_6_7(
                &mut Vec::new(),
                [-5.0_f64; 2].as_slice(),
                16,
                0,
                Some(5.0)
            ),
            Err(EncodeError::InvalidParameter { .. })
        ));

        // 5.200 explicit level_values & >255 levels auto bpv=16
        let many_levels: Vec<f64> = (0..300).map(|i| i as f64).collect();
        let mut out_rle = Vec::new();
        append_run_length_sections_5_6_7(&mut out_rle, &many_levels, 0, 0, None).unwrap();
        assert_eq!(out_rle[11], 16); // auto-selected bpv=16
        assert!(matches!(
            append_run_length_sections_5_6_7(
                &mut Vec::new(),
                [1.0_f64, 2.0].as_slice(),
                8,
                0,
                Some(&[1])
            ),
            Err(EncodeError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn spectral_ieee_5_50000_roundtrip_prec1_and_prec2() {
        use crate::encode::{encode_grib2_message, PackingSpec};
        use crate::header::extract_submessage_meta;
        use gribx_registry::Registry;

        let j = 4u32;
        let n_vals = ((j + 1) * (j + 2)) as usize;
        let vals32: Vec<f32> = (0..n_vals).map(|i| (i as f32 - 10.0) * 0.125).collect();
        let vals64: Vec<f64> = (0..n_vals)
            .map(|i| 100.0 + (i as f64) * 1.234567890123e-2)
            .collect();

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };

        let msg1 = encode_grib2_message(&vals32, &spec, PackingSpec::SpectralIeee { precision: 1 })
            .unwrap();
        let gf1 = GribFile::from_bytes(msg1);
        let sub1 = &gf1.submessages()[0];
        let meta1 = extract_submessage_meta(gf1.as_bytes(), sub1, Registry::global(), false, true);
        assert_eq!(meta1.packing_type, "spectral_ieee");
        assert_eq!(meta1.drt_number, Some(50000));
        let mut dec1 = vec![0.0_f64; n_vals];
        decode_submessage(
            gf1.as_bytes(),
            sub1,
            &meta1.grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut dec1),
        )
        .unwrap();
        for (&orig, &got) in vals32.iter().zip(dec1.iter()) {
            assert_eq!(got, orig as f64);
        }

        let msg2 = encode_grib2_message(&vals64, &spec, PackingSpec::SpectralIeee { precision: 2 })
            .unwrap();
        let gf2 = GribFile::from_bytes(msg2);
        let sub2 = &gf2.submessages()[0];
        let meta2 = extract_submessage_meta(gf2.as_bytes(), sub2, Registry::global(), false, true);
        assert_eq!(meta2.packing_type, "spectral_ieee");
        let mut dec2 = vec![0.0_f64; n_vals];
        decode_submessage(
            gf2.as_bytes(),
            sub2,
            &meta2.grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut dec2),
        )
        .unwrap();
        for (&orig, &got) in vals64.iter().zip(dec2.iter()) {
            assert_eq!(got, orig);
        }
    }
}
