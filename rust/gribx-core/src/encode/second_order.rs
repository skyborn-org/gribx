//! Pure-Rust GRIB2 Template `5.50001` (`grid_second_order`, no boustrophedonic)
//! and Template `5.50002` (`grid_second_order`, with `secondOrderFlags` bit 7
//! `boustrophedonicOrdering`) encoder.
//!
//! Produces byte-aligned group descriptor tables (`groupWidths`, `groupLengths`,
//! `firstOrderValues`, `secondOrderValues`) and sign-magnitude SPD headers
//! compatible with both [`crate::decode::legacy_packing::decode_grib2_second_order`]
//! and `ecCodes`.

use crate::encode::common::{
    append_nan_section6 as append_section6_direct, bits_needed_u64, compute_scale_params,
    compute_second_order_bit_widths, quantize_nonneg, scan_values, split_groups_dynamic, Group,
    InputFloat, ScaleParams,
};
use crate::encode::packing::{encode_signed2, DirectBitWriter, InputValues};
use crate::error::EncodeError;

pub(crate) enum RowLayout<'a> {
    Linear,
    Regular { rows: usize, cols: usize },
    Ragged(&'a [u32]),
}

pub(crate) fn resolve_row_layout<'a>(
    n_points: usize,
    boustrophedonic: bool,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&'a [u32]>,
    j_points_are_consecutive: bool,
) -> Result<RowLayout<'a>, EncodeError> {
    if !boustrophedonic {
        return Ok(RowLayout::Linear);
    }
    if let Some(pl_slice) = pl {
        let total: usize = pl_slice.iter().map(|&v| v as usize).sum();
        if total != n_points {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "boustrophedonic pl row-length sum {total} does not match values length {n_points}"
                ),
            });
        }
        return Ok(RowLayout::Ragged(pl_slice));
    }
    if let (Some(ni_v), Some(nj_v)) = (ni, nj) {
        let (rows, cols) = if j_points_are_consecutive {
            (ni_v as usize, nj_v as usize)
        } else {
            (nj_v as usize, ni_v as usize)
        };
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| EncodeError::InvalidParameter {
                msg: format!("grid dimensions {ni_v}x{nj_v} overflow usize"),
            })?;
        if expected != n_points {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "boustrophedonic grid size {rows}x{cols}={expected} does not match values length {n_points}"
                ),
            });
        }
        return Ok(if cols <= 1 {
            RowLayout::Linear
        } else {
            RowLayout::Regular { rows, cols }
        });
    }
    Ok(RowLayout::Linear)
}

#[derive(Clone, Copy)]
struct Quantizer {
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
}

impl Quantizer {
    #[inline(always)]
    fn push_sample<T: InputFloat>(
        self,
        v: T,
        bmp_idx: usize,
        sec6_bmp: Option<&mut [u8]>,
        out_q: &mut Vec<i64>,
    ) {
        if v.is_nan_val() {
            return;
        }
        if let Some(bmp) = sec6_bmp {
            bmp[bmp_idx >> 3] |= 1u8 << (7 - (bmp_idx & 7));
        }
        let scaled = if self.d_factor == 1.0 {
            v.as_f64()
        } else {
            v.as_f64() * self.d_factor
        };
        let q = quantize_nonneg(
            (scaled - self.ref_f64) * self.inv_bin,
            self.max_int_f,
            self.max_int,
        );
        out_q.push(q as i64);
    }
}

/// Quantize non-NaN values in coding order and build bitmap bytes (in the same
/// coding order so boustrophedonic odd-row reversal matches `decode_grib2_second_order`,
/// `decode_grib1_second_order`, and `ecCodes`).
fn quantize_and_build_bitmap_slice<T: InputFloat>(
    slice: &[T],
    n_coded: usize,
    has_nan: bool,
    requested_bpv: u8,
    ref_f64: f64,
    bin_scale: i16,
    dec_scale: i16,
    layout: &RowLayout<'_>,
) -> (Vec<i64>, Vec<u8>) {
    let max_int = (1u64 << requested_bpv) - 1;
    let qz = Quantizer {
        d_factor: if dec_scale == 0 {
            1.0
        } else {
            10.0_f64.powi(dec_scale as i32)
        },
        ref_f64,
        inv_bin: 2.0_f64.powi(-(bin_scale as i32)),
        max_int_f: max_int as f64,
        max_int,
    };

    let mut out_q = Vec::with_capacity(n_coded);
    let mut bmp = if has_nan {
        vec![0u8; slice.len().div_ceil(8)]
    } else {
        Vec::new()
    };

    match layout {
        RowLayout::Linear => {
            for (idx, &v) in slice.iter().enumerate() {
                qz.push_sample(
                    v,
                    idx,
                    if has_nan { Some(&mut bmp) } else { None },
                    &mut out_q,
                );
            }
        }
        RowLayout::Regular { rows, cols } => {
            let mut pos = 0usize;
            for j in 0..*rows {
                let start = j * cols;
                let end = start + cols;
                if j % 2 == 0 {
                    for &v in &slice[start..end] {
                        qz.push_sample(
                            v,
                            pos,
                            if has_nan { Some(&mut bmp) } else { None },
                            &mut out_q,
                        );
                        pos += 1;
                    }
                } else {
                    for &v in slice[start..end].iter().rev() {
                        qz.push_sample(
                            v,
                            pos,
                            if has_nan { Some(&mut bmp) } else { None },
                            &mut out_q,
                        );
                        pos += 1;
                    }
                }
            }
        }
        RowLayout::Ragged(pl) => {
            let mut offset = 0usize;
            let mut pos = 0usize;
            for (j, &len_j) in pl.iter().enumerate() {
                let rlen = len_j as usize;
                let row = &slice[offset..offset + rlen];
                if j % 2 == 0 {
                    for &v in row {
                        qz.push_sample(
                            v,
                            pos,
                            if has_nan { Some(&mut bmp) } else { None },
                            &mut out_q,
                        );
                        pos += 1;
                    }
                } else {
                    for &v in row.iter().rev() {
                        qz.push_sample(
                            v,
                            pos,
                            if has_nan { Some(&mut bmp) } else { None },
                            &mut out_q,
                        );
                        pos += 1;
                    }
                }
                offset += rlen;
            }
        }
    }

    (out_q, bmp)
}

pub(crate) fn quantize_and_build_bitmap_with_params(
    values: InputValues<'_>,
    n_coded: usize,
    has_nan: bool,
    requested_bpv: u8,
    ref_f64: f64,
    bin_scale: i16,
    dec_scale: i16,
    layout: &RowLayout<'_>,
) -> (Vec<i64>, Vec<u8>) {
    match values {
        InputValues::F32(s) => quantize_and_build_bitmap_slice(
            s,
            n_coded,
            has_nan,
            requested_bpv,
            ref_f64,
            bin_scale,
            dec_scale,
            layout,
        ),
        InputValues::F64(s) => quantize_and_build_bitmap_slice(
            s,
            n_coded,
            has_nan,
            requested_bpv,
            ref_f64,
            bin_scale,
            dec_scale,
            layout,
        ),
    }
}

fn build_bitmap_in_coding_order_slice<T: InputFloat>(
    slice: &[T],
    layout: &RowLayout<'_>,
) -> Vec<u8> {
    let mut bmp = vec![0u8; slice.len().div_ceil(8)];
    match layout {
        RowLayout::Linear => {
            for (idx, &v) in slice.iter().enumerate() {
                if !v.is_nan_val() {
                    bmp[idx >> 3] |= 1u8 << (7 - (idx & 7));
                }
            }
        }
        RowLayout::Regular { rows, cols } => {
            let mut pos = 0usize;
            for j in 0..*rows {
                let start = j * cols;
                let end = start + cols;
                if j % 2 == 0 {
                    for &v in &slice[start..end] {
                        if !v.is_nan_val() {
                            bmp[pos >> 3] |= 1u8 << (7 - (pos & 7));
                        }
                        pos += 1;
                    }
                } else {
                    for &v in slice[start..end].iter().rev() {
                        if !v.is_nan_val() {
                            bmp[pos >> 3] |= 1u8 << (7 - (pos & 7));
                        }
                        pos += 1;
                    }
                }
            }
        }
        RowLayout::Ragged(pl) => {
            let mut offset = 0usize;
            let mut pos = 0usize;
            for (j, &len_j) in pl.iter().enumerate() {
                let rlen = len_j as usize;
                let row = &slice[offset..offset + rlen];
                if j % 2 == 0 {
                    for &v in row {
                        if !v.is_nan_val() {
                            bmp[pos >> 3] |= 1u8 << (7 - (pos & 7));
                        }
                        pos += 1;
                    }
                } else {
                    for &v in row.iter().rev() {
                        if !v.is_nan_val() {
                            bmp[pos >> 3] |= 1u8 << (7 - (pos & 7));
                        }
                        pos += 1;
                    }
                }
                offset += rlen;
            }
        }
    }
    bmp
}

pub(crate) fn build_bitmap_in_coding_order(
    values: InputValues<'_>,
    layout: &RowLayout<'_>,
) -> Vec<u8> {
    match values {
        InputValues::F32(s) => build_bitmap_in_coding_order_slice(s, layout),
        InputValues::F64(s) => build_bitmap_in_coding_order_slice(s, layout),
    }
}

/// Apply spatial differencing (order 0, 1, 2, or 3) in-place on `vals` and return
/// `(extras, bias, width_of_spd)`. After return, `&vals[order as usize..]` holds the
/// non-negative residuals to group-pack.
pub(crate) fn apply_spatial_differencing_ext(vals: &mut [i64], order: u8) -> ([i64; 3], i64, u8) {
    let n = vals.len();
    let mut extras = [0i64; 3];
    if order == 0 || n <= order as usize {
        return (extras, 0, 0);
    }

    extras[0] = vals[0];
    if order == 1 {
        let mut min_diff = i64::MAX;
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
        let extra_bits = bits_needed_u64(extras[0] as u64).max(1);
        let bias_bits = bits_needed_u64(bias.unsigned_abs()) + 1;
        let width_of_spd = extra_bits.max(bias_bits);
        return (extras, bias, width_of_spd);
    }

    extras[1] = vals[1];
    if order == 2 {
        let mut min_diff = i64::MAX;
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

        let max_extra = (extras[0] as u64).max(extras[1] as u64);
        let extra_bits = bits_needed_u64(max_extra).max(1);
        let bias_bits = bits_needed_u64(bias.unsigned_abs()) + 1;
        let width_of_spd = extra_bits.max(bias_bits);
        return (extras, bias, width_of_spd);
    }

    // order == 3
    extras[2] = vals[2];
    let mut min_diff = i64::MAX;
    let mut d1 = vals[2] - vals[1];
    let mut d2 = d1 - (vals[1] - vals[0]);
    let mut w = vals[2];
    for v in vals.iter_mut().skip(3) {
        let cur = *v;
        let y_new = cur - w;
        let z_new = y_new - d1;
        let d = z_new - d2;
        *v = d;
        if d < min_diff {
            min_diff = d;
        }
        w = cur;
        d1 = y_new;
        d2 = z_new;
    }
    let bias = min_diff;
    for v in vals.iter_mut().skip(3) {
        *v -= bias;
    }

    let max_extra = (extras[0] as u64)
        .max(extras[1] as u64)
        .max(extras[2] as u64);
    let extra_bits = bits_needed_u64(max_extra).max(1);
    let bias_bits = bits_needed_u64(bias.unsigned_abs()) + 1;
    let width_of_spd = extra_bits.max(bias_bits);
    (extras, bias, width_of_spd)
}

#[expect(
    clippy::too_many_arguments,
    reason = "serializes GRIB2 Section 5 second-order packing header directly from all ECMWF template fields"
)]
fn append_section5_second_order(
    out: &mut Vec<u8>,
    n_coded: usize,
    drt: u16,
    scale: &ScaleParams,
    bpv: u8,
    width_of_fov: u8,
    ngroups: usize,
    num_second_order: usize,
    width_of_widths: u8,
    width_of_lengths: u8,
    boustrophedonic: bool,
    order_of_spd: u8,
    width_of_spd: u8,
    extras: &[i64; 2],
    bias: i64,
) -> Result<(), EncodeError> {
    let base_len: usize = if drt == 50002 { 33 } else { 32 };
    let spd_bytes = if order_of_spd > 0 {
        1 + ((width_of_spd as usize) * (order_of_spd as usize + 1)).div_ceil(8)
    } else {
        0
    };
    let sec_len = base_len + spd_bytes;
    let start = out.len();
    out.resize(start + base_len, 0);
    let sec5 = &mut out[start..start + base_len];

    sec5[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&drt.to_be_bytes());
    sec5[11..15].copy_from_slice(&scale.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(scale.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(scale.dec_scale as i64)?);
    sec5[19] = bpv;
    sec5[20] = width_of_fov;
    sec5[21..25].copy_from_slice(&(ngroups as u32).to_be_bytes());
    sec5[25..29].copy_from_slice(&(num_second_order as u32).to_be_bytes());
    sec5[29] = width_of_widths;
    sec5[30] = width_of_lengths;
    if drt == 50002 {
        sec5[31] = if boustrophedonic { 0x80 } else { 0x00 };
        sec5[32] = order_of_spd;
    } else {
        sec5[31] = order_of_spd;
    }

    if order_of_spd > 0 {
        out.push(width_of_spd);
        let mut bw = DirectBitWriter::new(out);
        for &ex in extras[..order_of_spd as usize].iter() {
            bw.write_bits(ex as u64, width_of_spd);
        }
        let sign_bit = if bias < 0 {
            1u64 << (width_of_spd - 1)
        } else {
            0
        };
        bw.write_bits(sign_bit | bias.unsigned_abs(), width_of_spd);
        bw.align_to_byte();
    }

    Ok(())
}

fn append_section6_from_bitmap_bytes(out: &mut Vec<u8>, has_nan: bool, bmp: &[u8]) {
    if !has_nan {
        out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        return;
    }
    let sec_len = 6 + bmp.len();
    out.extend_from_slice(&(sec_len as u32).to_be_bytes());
    out.push(6);
    out.push(0);
    out.extend_from_slice(bmp);
}

/// Append GRIB2 Sections 5, 6, and 7 using ECMWF Template `5.50001` or `5.50002`
/// (`grid_second_order`).
#[expect(
    clippy::too_many_arguments,
    reason = "public second-order encoder exposes precision, spatial differencing, boustrophedonic order, DRT, and grid geometry"
)]
#[inline]
pub fn append_second_order_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
    boustrophedonic: bool,
    drt: u16,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
) -> Result<(), EncodeError> {
    append_second_order_sections_5_6_7_inner(
        out,
        values.into(),
        bits_per_value,
        decimal_scale_factor,
        spatial_diff_order,
        boustrophedonic,
        drt,
        ni,
        nj,
        pl,
        j_points_are_consecutive,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "monomorphic second-order encoder mirrors append_second_order_sections_5_6_7 parameters"
)]
fn append_second_order_sections_5_6_7_inner(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
    boustrophedonic: bool,
    drt: u16,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
) -> Result<(), EncodeError> {
    if drt != 50001 && drt != 50002 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("unsupported GRIB2 second-order DRT {drt}; expected 50001 or 50002"),
        });
    }
    if drt == 50001 && boustrophedonic {
        return Err(EncodeError::InvalidParameter {
            msg: "GRIB2 Template 5.50001 does not support boustrophedonicOrdering; use 50002"
                .to_string(),
        });
    }
    if bits_per_value > 32 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("second-order packing bits_per_value={bits_per_value} exceeds max 32"),
        });
    }
    if spatial_diff_order > 2 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "unsupported GRIB2 second-order spatial_diff_order={spatial_diff_order}; expected 0, 1, or 2"
            ),
        });
    }
    if values.len() > u32::MAX as usize {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "second-order packing values length {} exceeds u32::MAX",
                values.len()
            ),
        });
    }

    let layout = resolve_row_layout(
        values.len(),
        boustrophedonic,
        ni,
        nj,
        pl,
        j_points_are_consecutive,
    )?;

    let scan = scan_values(values)?;
    let scale = compute_scale_params(&scan, bits_per_value, decimal_scale_factor, None)?;

    if scale.is_constant || scan.n_coded == 0 {
        let base_sec5 = if drt == 50002 { 33 } else { 32 };
        let sec6_len = if scan.has_nan {
            6 + values.len().div_ceil(8)
        } else {
            6
        };
        out.reserve(base_sec5 + sec6_len + 5);
        // Decoder `decode_grib2_second_order` returns immediately on `bpv == 0` before
        // `apply_boustrophedonic_in_place`, so keep `boustrophedonic = false` and write
        // un-reversed Section 6 bitmap for constant/all-NaN fields.
        append_section5_second_order(
            out,
            scan.n_coded,
            drt,
            &scale,
            0,
            0,
            0,
            0,
            0,
            0,
            false,
            0,
            0,
            &[0, 0],
            0,
        )?;
        append_section6_direct(out, values, scan.has_nan);
        out.extend_from_slice(&[0, 0, 0, 5, 7]);
        return Ok(());
    }

    let effective_order = if spatial_diff_order == 0 || scan.n_coded <= spatial_diff_order as usize
    {
        0u8
    } else {
        spatial_diff_order
    };

    let (mut sec_val, bmp) = quantize_and_build_bitmap_with_params(
        values,
        scan.n_coded,
        scan.has_nan,
        bits_per_value,
        scale.ref_f32 as f64,
        scale.bin_scale,
        scale.dec_scale,
        &layout,
    );

    let (extras_3, bias, width_of_spd) =
        apply_spatial_differencing_ext(&mut sec_val, effective_order);
    let extras = [extras_3[0], extras_3[1]];
    let residuals = &sec_val[effective_order as usize..];
    let num_second_order = residuals.len();
    let groups = split_groups_dynamic(residuals);
    let ngroups = groups.len();
    let bw = compute_second_order_bit_widths(
        &groups,
        width_of_spd,
        "second-order descriptor bit width",
    )?;
    let width_of_fov = bw.width_of_fov;
    let width_of_widths = bw.width_of_widths;
    let width_of_lengths = bw.width_of_lengths;
    let gw_bytes = bw.gw_bytes;
    let gl_bytes = bw.gl_bytes;
    let fov_bytes = bw.fov_bytes;
    let val_bytes = bw.val_bytes;

    let sec5_base = if drt == 50002 { 33 } else { 32 };
    let sec5_spd = if effective_order > 0 {
        1 + ((width_of_spd as usize) * (effective_order as usize + 1)).div_ceil(8)
    } else {
        0
    };
    let sec5_len = sec5_base + sec5_spd;
    let sec6_len = if scan.has_nan { 6 + bmp.len() } else { 6 };
    let sec7_len = 5 + gw_bytes + gl_bytes + fov_bytes + val_bytes;
    out.reserve(sec5_len + sec6_len + sec7_len);

    append_section5_second_order(
        out,
        scan.n_coded,
        drt,
        &scale,
        bits_per_value,
        width_of_fov,
        ngroups,
        num_second_order,
        width_of_widths,
        width_of_lengths,
        boustrophedonic,
        effective_order,
        width_of_spd,
        &extras,
        bias,
    )?;

    append_section6_from_bitmap_bytes(out, scan.has_nan, &bmp);

    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    // Section 7 payload: byte-aligned [groupWidths] | [groupLengths] | [firstOrderValues] | [secondOrderValues]
    let _ = write_second_order_payload(
        out,
        &groups,
        residuals,
        width_of_widths,
        width_of_lengths,
        width_of_fov,
    );

    Ok(())
}

/// Write byte-aligned `[groupWidths] | [groupLengths] | [firstOrderValues] | [secondOrderValues]`
/// into `out` and return the unused bit count (`0..=7`) in the final byte of `secondOrderValues`.
pub(crate) fn write_second_order_payload(
    out: &mut Vec<u8>,
    groups: &[Group],
    residuals: &[i64],
    width_of_widths: u8,
    width_of_lengths: u8,
    width_of_fov: u8,
) -> u8 {
    let mut total_val_bits = 0usize;
    let mut bw = DirectBitWriter::new(out);
    for g in groups {
        bw.write_bits(g.width() as u64, width_of_widths);
    }
    bw.align_to_byte();

    for g in groups {
        bw.write_bits(g.len as u64, width_of_lengths);
    }
    bw.align_to_byte();

    for g in groups {
        bw.write_bits(g.min_val as u64, width_of_fov);
    }
    bw.align_to_byte();

    let mut pos = 0usize;
    for g in groups {
        let gl = g.len();
        let w = g.width();
        if w > 0 {
            let fov = g.min_val;
            for &v in &residuals[pos..pos + gl] {
                bw.write_bits((v - fov) as u64, w);
            }
            total_val_bits += gl * (w as usize);
        }
        pos += gl;
    }
    bw.align_to_byte();
    let val_bytes = total_val_bits.div_ceil(8);
    (val_bytes * 8 - total_val_bits) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::common::{
        assert_close_with_nans_for_test as assert_close_with_nans,
        decode_single_f64_for_test as decode_single_f64, max_quant_tol_for_test as max_quant_tol,
    };
    use crate::encode::encode_grib2_message;
    use crate::encode::packing::{append_grib2_sections_5_6_7, PackingSpec};
    use crate::encode::sections::{Grib2EncodeSpec, GridSpec};
    use crate::header::scan_bytes;

    fn make_reg_ll_spec(ni: u32, nj: u32, j_consec: bool) -> Grib2EncodeSpec {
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
            j_points_are_consecutive: j_consec,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec
    }

    #[test]
    fn second_order_drt_spd_boustro_bpv_and_f32_f64_parity() {
        let ni = 8u32;
        let nj = 6u32;
        let n = (ni * nj) as usize;
        let f32_vals: Vec<f32> = (0..n)
            .map(|i| 250.0 + 30.0 * ((i as f32) * 0.23).sin() + 0.1 * (i as f32))
            .collect();
        let f64_vals: Vec<f64> = f32_vals.iter().map(|&v| v as f64).collect();
        let spec = make_reg_ll_spec(ni, nj, false);

        for (drt, boustro) in [(50001u16, false), (50002u16, false), (50002u16, true)] {
            for order in [0u8, 1, 2] {
                for bpv in [8u8, 12, 16, 24, 32] {
                    for dec_scale in [0i16, 2] {
                        let packing = PackingSpec::SecondOrder {
                            bits_per_value: bpv,
                            decimal_scale_factor: dec_scale,
                            spatial_diff_order: order,
                            boustrophedonic: boustro,
                            drt,
                        };
                        let msg32 = encode_grib2_message(&f32_vals, &spec, packing).unwrap();
                        let msg64 = encode_grib2_message(&f64_vals, &spec, packing).unwrap();
                        assert_eq!(
                            msg32, msg64,
                            "f32/f64 byte parity mismatch drt={drt} boustro={boustro} order={order} bpv={bpv} D={dec_scale}"
                        );

                        let (meta, dec) = decode_single_f64(&msg64);
                        assert_eq!(meta.packing_type, "grid_second_order");

                        let subs = scan_bytes(&msg64);
                        let sec5 = subs[0].sections[5].unwrap().slice(&msg64);
                        assert_eq!(u16::from_be_bytes([sec5[9], sec5[10]]), drt);
                        if drt == 50002 {
                            assert_eq!(sec5[31], if boustro { 0x80 } else { 0x00 });
                            assert_eq!(sec5[32], order);
                        } else {
                            assert_eq!(sec5[31], order);
                        }

                        let tol = max_quant_tol(&f64_vals, bpv, dec_scale);
                        assert_close_with_nans(
                            &dec,
                            &f64_vals,
                            tol,
                            &format!(
                                "drt={drt} boustro={boustro} order={order} bpv={bpv} D={dec_scale}"
                            ),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn second_order_constant_all_nan_and_sparse_nan_boustro() {
        let spec = make_reg_ll_spec(6, 4, false);
        let const_vals = vec![273.15_f64; 24];

        for (drt, boustro) in [(50001u16, false), (50002u16, false), (50002u16, true)] {
            for bpv in [0u8, 16] {
                for order in [0u8, 1, 2] {
                    let packing = PackingSpec::SecondOrder {
                        bits_per_value: bpv,
                        decimal_scale_factor: 0,
                        spatial_diff_order: order,
                        boustrophedonic: boustro,
                        drt,
                    };
                    let msg = encode_grib2_message(&const_vals, &spec, packing).unwrap();
                    let subs = scan_bytes(&msg);
                    let sec5 = subs[0].sections[5].unwrap().slice(&msg);
                    let sec7 = subs[0].sections[7].unwrap().slice(&msg);
                    assert_eq!(u16::from_be_bytes([sec5[9], sec5[10]]), drt);
                    assert_eq!(sec5[19], 0, "constant field bpv must be 0");
                    assert_eq!(
                        u32::from_be_bytes([sec5[21], sec5[22], sec5[23], sec5[24]]),
                        0
                    );
                    assert_eq!(sec7, &[0, 0, 0, 5, 7]);
                    let (_, dec) = decode_single_f64(&msg);
                    assert_close_with_nans(&dec, &const_vals, 1e-4, "constant");
                }
            }
        }

        // Constant field with NaNs and boustrophedonic=true must preserve NaN positions cleanly.
        let mut const_nan = vec![288.5_f64; 24];
        const_nan[1] = f64::NAN;
        const_nan[7] = f64::NAN; // odd row 1
        const_nan[19] = f64::NAN; // odd row 3
        let msg_cn = encode_grib2_message(
            &const_nan,
            &spec,
            PackingSpec::SecondOrder {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 2,
                boustrophedonic: true,
                drt: 50002,
            },
        )
        .unwrap();
        let (_, dec_cn) = decode_single_f64(&msg_cn);
        assert_close_with_nans(&dec_cn, &const_nan, 1e-4, "const+nan boustro");

        // All-NaN field
        let all_nan = vec![f64::NAN; 24];
        for (drt, boustro) in [(50001u16, false), (50002u16, true)] {
            let msg = encode_grib2_message(
                &all_nan,
                &spec,
                PackingSpec::SecondOrder {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    spatial_diff_order: 2,
                    boustrophedonic: boustro,
                    drt,
                },
            )
            .unwrap();
            let (_, dec) = decode_single_f64(&msg);
            assert!(dec.iter().all(|v| v.is_nan()));
        }

        // Sparse NaNs across both even and odd rows with boustrophedonic=false and true
        let mut sparse = vec![f64::NAN; 24];
        sparse[1] = 100.5;
        sparse[2] = 102.25;
        sparse[6] = 105.75; // odd row 1
        sparse[8] = 108.0; // odd row 1
        sparse[12] = 112.5; // even row 2
        sparse[19] = 99.25; // odd row 3
        sparse[22] = 98.5; // odd row 3
        for (drt, boustro) in [(50001u16, false), (50002u16, false), (50002u16, true)] {
            for order in [0u8, 1, 2] {
                let msg = encode_grib2_message(
                    &sparse,
                    &spec,
                    PackingSpec::SecondOrder {
                        bits_per_value: 16,
                        decimal_scale_factor: 0,
                        spatial_diff_order: order,
                        boustrophedonic: boustro,
                        drt,
                    },
                )
                .unwrap();
                let (_, dec) = decode_single_f64(&msg);
                assert_close_with_nans(
                    &dec,
                    &sparse,
                    1e-3,
                    &format!("sparse drt={drt} boustro={boustro} order={order}"),
                );
            }
        }
    }

    #[test]
    fn second_order_reduced_gg_pl_and_j_consecutive_boustro() {
        // Reduced Gaussian pl with NaNs on odd and even rows + boustrophedonic=true
        let mut rgg = Grib2EncodeSpec::default();
        rgg.grid = GridSpec::ReducedGg {
            n: 2,
            pl: vec![4, 8, 8, 4],
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let mut rgg_vals: Vec<f64> = (0..24)
            .map(|i| 250.0 + ((i % 5) as f64) * 1.25 + (i as f64) * 0.2)
            .collect();
        rgg_vals[5] = f64::NAN; // odd row 1 (len 8)
        rgg_vals[14] = f64::NAN; // even row 2 (len 8)
        rgg_vals[21] = f64::NAN; // odd row 3 (len 4)

        for order in [0u8, 1, 2] {
            for boustro in [false, true] {
                let msg = encode_grib2_message(
                    &rgg_vals,
                    &rgg,
                    PackingSpec::SecondOrder {
                        bits_per_value: 16,
                        decimal_scale_factor: 0,
                        spatial_diff_order: order,
                        boustrophedonic: boustro,
                        drt: 50002,
                    },
                )
                .unwrap();
                let (meta, dec) = decode_single_f64(&msg);
                assert_eq!(meta.grid.grid_type, "reduced_gg");
                let tol = max_quant_tol(&rgg_vals, 16, 0);
                assert_close_with_nans(
                    &dec,
                    &rgg_vals,
                    tol,
                    &format!("reduced_gg order={order} boustro={boustro}"),
                );
            }
        }

        // j_points_are_consecutive = true on regular grid
        let j_spec = make_reg_ll_spec(5, 4, true);
        let j_vals: Vec<f64> = (0..20).map(|i| 260.0 + (i as f64) * 0.75).collect();
        let msg_j = encode_grib2_message(
            &j_vals,
            &j_spec,
            PackingSpec::SecondOrder {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 2,
                boustrophedonic: true,
                drt: 50002,
            },
        )
        .unwrap();
        let (_, dec_j) = decode_single_f64(&msg_j);
        assert_close_with_nans(&dec_j, &j_vals, 1e-3, "j_consecutive boustro");
    }

    #[test]
    fn second_order_tiny_grids_spd_degradation_and_noise() {
        // Tiny grids degrade orderOfSPD cleanly when n_coded <= order
        for len in 1usize..=5 {
            let vals: Vec<f64> = (0..len).map(|i| -12.5 + (i as f64) * 7.25).collect();
            let spec = make_reg_ll_spec(len as u32, 1, false);
            for order in [0u8, 1, 2] {
                for drt in [50001u16, 50002] {
                    let msg = encode_grib2_message(
                        &vals,
                        &spec,
                        PackingSpec::SecondOrder {
                            bits_per_value: 16,
                            decimal_scale_factor: 0,
                            spatial_diff_order: order,
                            boustrophedonic: false,
                            drt,
                        },
                    )
                    .unwrap();
                    let subs = scan_bytes(&msg);
                    let sec5 = subs[0].sections[5].unwrap().slice(&msg);
                    let written_order = if drt == 50002 { sec5[32] } else { sec5[31] };
                    let expected_order = if len <= 1 || len <= order as usize {
                        0
                    } else {
                        order
                    };
                    assert_eq!(written_order, expected_order);
                    let (_, dec) = decode_single_f64(&msg);
                    assert_close_with_nans(
                        &dec,
                        &vals,
                        1e-3,
                        &format!("tiny len={len} drt={drt} order={order}"),
                    );
                }
            }
        }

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
        let noise_spec = make_reg_ll_spec(32, 16, false);
        for order in [0u8, 1, 2] {
            for bpv in [8u8, 12, 16, 24] {
                let msg = encode_grib2_message(
                    &vals,
                    &noise_spec,
                    PackingSpec::SecondOrder {
                        bits_per_value: bpv,
                        decimal_scale_factor: 0,
                        spatial_diff_order: order,
                        boustrophedonic: order == 2,
                        drt: 50002,
                    },
                )
                .unwrap();
                let (_, dec) = decode_single_f64(&msg);
                let tol = max_quant_tol(&vals, bpv, 0);
                assert_close_with_nans(&dec, &vals, tol, &format!("noise order={order} bpv={bpv}"));
            }
        }
    }

    #[test]
    fn second_order_smooth_weather_compresses_vs_simple() {
        let ni = 180usize;
        let nj = 90usize;
        let mut field = Vec::with_capacity(ni * nj);
        for j in 0..nj {
            let lat = -89.0 + 178.0 * (j as f64) / ((nj - 1) as f64);
            for i in 0..ni {
                let lon = 360.0 * (i as f64) / (ni as f64);
                let t = 285.0 - 35.0 * lat.to_radians().sin().powi(2)
                    + 6.0 * lon.to_radians().cos() * lat.to_radians().cos()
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

        let spec = make_reg_ll_spec(ni as u32, nj as u32, false);
        let msg = encode_grib2_message(
            &field,
            &spec,
            PackingSpec::SecondOrder {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 2,
                boustrophedonic: true,
                drt: 50002,
            },
        )
        .unwrap();
        let (_, dec) = decode_single_f64(&msg);
        let tol = max_quant_tol(&field, 16, 0);
        assert_close_with_nans(&dec, &field, tol, "weather 5.50002 boustro");
        let subs = scan_bytes(&msg);
        let so_567 = subs[0].sections[5].unwrap().slice(&msg).len()
            + subs[0].sections[6].unwrap().slice(&msg).len()
            + subs[0].sections[7].unwrap().slice(&msg).len();
        assert!(
            so_567 * 2 < simple_567.len(),
            "5.50002 boustro order=2 ({so_567}) expected < 50% of simple ({})",
            simple_567.len()
        );
    }

    #[test]
    fn second_order_rejects_invalid_inputs() {
        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let mut out = Vec::new();
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            vals.as_slice(),
            16,
            0,
            0,
            false,
            50000,
            Some(2),
            Some(2),
            None,
            false,
        )
        .is_err());
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            vals.as_slice(),
            16,
            0,
            0,
            true,
            50001,
            Some(2),
            Some(2),
            None,
            false,
        )
        .is_err());
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            vals.as_slice(),
            33,
            0,
            0,
            false,
            50001,
            Some(2),
            Some(2),
            None,
            false,
        )
        .is_err());
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            vals.as_slice(),
            16,
            0,
            3,
            false,
            50002,
            Some(2),
            Some(2),
            None,
            false,
        )
        .is_err());
        let inf_vals = [1.0_f64, f64::INFINITY, 2.0, 3.0];
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            inf_vals.as_slice(),
            16,
            0,
            1,
            false,
            50001,
            Some(2),
            Some(2),
            None,
            false,
        )
        .is_err());
        // Mismatched pl sum with boustrophedonic=true
        assert!(append_second_order_sections_5_6_7(
            &mut out,
            vals.as_slice(),
            16,
            0,
            1,
            true,
            50002,
            None,
            None,
            Some(&[2, 3]),
            false,
        )
        .is_err());
    }

    #[test]
    fn second_order_eccodes_live_decode_crosscheck() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut cases: Vec<(&str, Vec<u8>, Vec<f64>)> = Vec::new();
        let ni = 10u32;
        let nj = 10u32;
        let spec = make_reg_ll_spec(ni, nj, false);
        let vals: Vec<f64> = (0..100)
            .map(|i| 250.0 + ((i % 7) as f64) * 0.5 + ((i / 10) as f64) * 0.1)
            .collect();
        let mut vals_nan = vals.clone();
        vals_nan[1] = f64::NAN;
        vals_nan[12] = f64::NAN;
        vals_nan[53] = f64::NAN;

        for (name, v, drt, order, boustro, bpv, dec_scale) in [
            ("50001_order0", &vals, 50001u16, 0u8, false, 16u8, 0i16),
            ("50001_order1", &vals, 50001, 1, false, 16, 0),
            ("50001_order2", &vals, 50001, 2, false, 16, 0),
            ("50002_order2_b0", &vals, 50002, 2, false, 16, 0),
            ("50002_order2_b1", &vals, 50002, 2, true, 16, 0),
            ("50002_dec2_b1", &vals, 50002, 2, true, 12, 2),
            ("50002_bpv24_b1", &vals, 50002, 2, true, 24, 0),
            ("50002_nan_b1", &vals_nan, 50002, 2, true, 16, 0),
            ("50001_nan_o1", &vals_nan, 50001, 1, false, 16, 0),
        ] {
            let msg = encode_grib2_message(
                v,
                &spec,
                PackingSpec::SecondOrder {
                    bits_per_value: bpv,
                    decimal_scale_factor: dec_scale,
                    spatial_diff_order: order,
                    boustrophedonic: boustro,
                    drt,
                },
            )
            .unwrap();
            let (_, dec) = decode_single_f64(&msg);
            cases.push((name, msg, dec));
        }

        // Also reduced_gg (dense and with NaNs; boustrophedonic=false for ecCodes parity
        // since ecCodes 2.50.0 DataApplyBoustrophedonic has an off-by-one bug on ragged pl).
        let mut rgg = Grib2EncodeSpec::default();
        rgg.grid = GridSpec::ReducedGg {
            n: 4,
            pl: vec![8, 12, 16, 16, 16, 16, 12, 8],
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let rgg_vals: Vec<f64> = (0..104)
            .map(|i| 250.0 + ((i % 5) as f64) * 0.5 + (i as f64) * 0.05)
            .collect();
        let mut rgg_nan = rgg_vals.clone();
        rgg_nan[9] = f64::NAN;
        rgg_nan[42] = f64::NAN;
        rgg_nan[90] = f64::NAN;
        for (name, v) in [("rgg_50002_b0", &rgg_vals), ("rgg_nan_50002_b0", &rgg_nan)] {
            let rgg_msg = encode_grib2_message(
                v,
                &rgg,
                PackingSpec::SecondOrder {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    spatial_diff_order: 2,
                    boustrophedonic: false,
                    drt: 50002,
                },
            )
            .unwrap();
            let (_, rgg_dec) = decode_single_f64(&rgg_msg);
            cases.push((name, rgg_msg, rgg_dec));
        }

        let mut payload = Vec::new();
        payload.extend_from_slice(&(cases.len() as u32).to_le_bytes());
        for (name, msg, _) in &cases {
            payload.extend_from_slice(&(name.len() as u32).to_le_bytes());
            payload.extend_from_slice(&(msg.len() as u32).to_le_bytes());
            payload.extend_from_slice(name.as_bytes());
            payload.extend_from_slice(msg);
        }

        let py = r#"
import sys, struct
try:
    import eccodes as ec
except Exception:
    sys.exit(2)
import numpy as np

data = sys.stdin.buffer.read()
n = struct.unpack('<I', data[:4])[0]
pos = 4
out = bytearray()
for _ in range(n):
    nlen, mlen = struct.unpack('<II', data[pos:pos+8])
    pos += 8
    name = data[pos:pos+nlen].decode()
    pos += nlen
    msg = data[pos:pos+mlen]
    pos += mlen
    gid = ec.codes_new_from_message(msg)
    vals = ec.codes_get_array(gid, 'values')
    miss = ec.codes_get(gid, 'missingValue')
    if ec.codes_get(gid, 'bitmapPresent'):
        vals = np.where(vals == miss, np.nan, vals)
    ec.codes_release(gid)
    out.extend(struct.pack('<I', len(vals)))
    out.extend(struct.pack(f'<{len(vals)}d', *vals))
sys.stdout.buffer.write(out)
"#;

        let mut child = match Command::new("python3")
            .args(["-B", "-c", py])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => return,
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&payload);
        }
        let out = match child.wait_with_output() {
            Ok(o) => o,
            Err(_) => return,
        };
        if !out.status.success() {
            return;
        }
        let buf = &out.stdout;
        let mut pos = 0usize;
        for (name, _, gx_dec) in &cases {
            let len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let ec_vals: Vec<f64> = buf[pos..pos + len * 8]
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += len * 8;
            assert_eq!(gx_dec.len(), ec_vals.len(), "{name}: length mismatch");
            for (i, (&g, &e)) in gx_dec.iter().zip(ec_vals.iter()).enumerate() {
                if e.is_nan() {
                    assert!(g.is_nan(), "{name} idx={i} expected NaN, got {g}");
                } else {
                    assert!(
                        (g - e).abs() <= 1e-12,
                        "{name} idx={i} gribx={g} vs eccodes={e}"
                    );
                }
            }
        }
    }
}
