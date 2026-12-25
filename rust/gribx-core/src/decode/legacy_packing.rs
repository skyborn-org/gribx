//! Pure-Rust GRIB2 decoders for legacy and experimental packing templates:
//! - Template `5.1` (`grid_simple_matrix`)
//! - Template `5.50000` (`spectral_ieee`)
//! - Template `5.50001` (`grid_second_order`, no boustrophedonic)
//! - Template `5.50002` (`grid_second_order`, with `secondOrderFlags` / `boustrophedonicOrdering`)

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, signed2, signed4, u16_be, u32_be, BitReader, OutputSlice,
};
use crate::decode::scanning::{
    apply_boustrophedonic_in_place, apply_scaled_i128_with_bitmap, apply_scaled_i64_with_bitmap,
    expand_matrix_bitmap, unpack_simple_into, BitmapRef,
};
use crate::decode::spectral::{
    decode_spectral_complex, spectral_triangular_count, UnpackedFloatFormat,
};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::SubmessageRef;

/// Decode GRIB2 Template `5.1` (`grid_simple_matrix`).
///
/// Section 5 template layout (`tpl = &sec5[11..]`):
/// - `tpl[0..4]`: `referenceValue` (`f32` BE)
/// - `tpl[4..6]`: `binaryScaleFactor` (`signed2`)
/// - `tpl[6..8]`: `decimalScaleFactor` (`signed2`)
/// - `tpl[8]`: `bitsPerValue` (`u8`)
/// - `tpl[9]`: `matrixBitmapsPresent` (`0 | 1`)
/// - `tpl[10..14]`: `numberOfCodedValues` (`u32` BE)
/// - `tpl[14..16]`: `NR` (`firstDimension`, `u16` BE)
/// - `tpl[16..18]`: `NC` (`secondDimension`, `u16` BE)
/// - `tpl[18]`: `firstDimensionCoordinateValueDefinition`
/// - `tpl[19]`: `NC1`
/// - `tpl[20]`: `secondDimensionCoordinateValueDefinition`
/// - `tpl[21]`: `NC2`
/// - `tpl[22]`: `firstDimensionPhysicalSignificance`
/// - `tpl[23]`: `secondDimensionPhysicalSignificance`
/// - `tpl[24 .. 24 + 4*(NC1 + NC2)]`: `coefsFirst` and `coefsSecond` (`f32` BE each)
/// - optional `secondaryBitmaps` if `matrixBitmapsPresent == 1`.
#[allow(clippy::too_many_arguments)]
pub fn decode_grib2_matrix(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 24 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.1 shorter than 24 bytes",
        });
    }
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];
    let matrix_bitmaps_present = tpl[9];
    let nr = u16_be(&tpl[14..16]) as usize;
    let nc = u16_be(&tpl[16..18]) as usize;
    let nc1 = tpl[19] as usize;
    let nc2 = tpl[21] as usize;

    let coef_bytes = nc1
        .checked_add(nc2)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 Template 5.1 coordinate coefficient count overflow".to_string(),
        })?;
    let coef_end = 24usize
        .checked_add(coef_bytes)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 Template 5.1 header offset overflow".to_string(),
        })?;
    if tpl.len() < coef_end {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.1 coordinate coefficients truncated",
        });
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    if matrix_bitmaps_present == 0 {
        return unpack_simple_into(
            payload,
            bpv,
            n_points,
            ref_val,
            s,
            d,
            bitmap,
            missing_value,
            out,
        );
    }

    if matrix_bitmaps_present != 1 {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 Template 5.1 invalid matrixBitmapsPresent={matrix_bitmaps_present}"
            ),
        });
    }

    let primary_bmp = bitmap.ok_or_else(|| DecodeError::InvalidData {
        msg: "GRIB2 Template 5.1 matrixBitmapsPresent=1 requires Section 6 primary bitmap"
            .to_string(),
    })?;
    let datum_size = if nr > 0 && nc > 0 {
        nr.checked_mul(nc).ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 Template 5.1 datumSize (NR * NC) overflow".to_string(),
        })?
    } else {
        1
    };
    if datum_size > 1 && n_points % datum_size != 0 {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 Template 5.1 numberOfDataPoints={n_points} not divisible by datumSize={datum_size}"
            ),
        });
    }
    let primary_len = n_points / datum_size;
    if primary_bmp.bytes.len() < primary_len.div_ceil(8) {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.1 primary bitmap shorter than numberOfDataMatrices",
        });
    }

    let active_matrices = primary_bmp.count_valid(primary_len)?;
    let sec_bmp_bits =
        active_matrices
            .checked_mul(datum_size)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB2 Template 5.1 secondary bitmap bit count overflow".to_string(),
            })?;
    let sec_bmp_slice = &tpl[coef_end..];
    if sec_bmp_slice.len() < sec_bmp_bits.div_ceil(8) {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.1 secondary bitmap truncated",
        });
    }

    let sec_bmp = BitmapRef {
        bytes: sec_bmp_slice,
    };
    let expanded = expand_matrix_bitmap(primary_bmp, primary_len, datum_size, Some(sec_bmp));

    unpack_simple_into(
        payload,
        bpv,
        n_points,
        ref_val,
        s,
        d,
        Some(BitmapRef { bytes: &expanded }),
        missing_value,
        out,
    )
}

/// Decode GRIB2 Template `5.50000` (`spectral_ieee`, ECMWF local spherical harmonics IEEE packing).
///
/// Section 5 template layout (`tpl = &sec5[11..]`):
/// - `tpl[0..4]`: `referenceValue` (`f32` BE)
/// - `tpl[4..6]`: `binaryScaleFactor` (`signed2`)
/// - `tpl[6..8]`: `decimalScaleFactor` (`signed2`)
/// - `tpl[8]`: `bitsPerValue` (`u8`)
/// - `tpl[9..13]`: `laplacianScalingFactor` (`signed4`, in units of `10^-6`)
/// - `tpl[13..17]`: `TS` (`u32` BE, total values in unpacked subset `(sub_j + 1) * (sub_j + 2)`)
/// - `tpl[17]`: `unpackedSubsetPrecision` (`0`=IBM32, `1`=IEEE32, `2`=IEEE64)
pub fn decode_grib2_spectral_ieee(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 18 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.50000 shorter than 18 bytes",
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];
    let laplacian = (signed4(&tpl[9..13]) as f64) / 1_000_000.0;
    let ts = u32_be(&tpl[13..17]) as usize;
    let unpacked_prec = tpl[17];

    let fmt = match unpacked_prec {
        0 => UnpackedFloatFormat::Ibm32,
        1 => UnpackedFloatFormat::Ieee32,
        2 => UnpackedFloatFormat::Ieee64,
        other => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported Template 5.50000 unpackedSubsetPrecision {other}"),
            });
        }
    };

    let pen_j_u32 = grid.j_param.unwrap_or(0);
    let pen_j = pen_j_u32 as usize;
    let pen_k = grid.k_param.unwrap_or(pen_j_u32) as usize;
    let pen_m = grid.m_param.unwrap_or(pen_j_u32) as usize;
    let n_vals = spectral_triangular_count(pen_j)?;

    // Real GRIB2 Template 5.50000 (`spectral_ieee`) stores all `(J+1)*(J+2)` coefficients
    // uncompressed at `unpackedSubsetPrecision` (ecCodes `template.7.50000.def` passes
    // `(J, J, J)` regardless of legacy `TS` in Section 5). Only fall back to `TS`-derived
    // `sub_j` when payload contains a synthetic hybrid packed subset.
    let (sub_j, sub_k, sub_m) = if n_vals
        .checked_mul(fmt.byte_size())
        .is_some_and(|need| payload.len() >= need)
    {
        (pen_j, pen_j, pen_j)
    } else if ts >= 2 {
        let s = (((1.0 + 4.0 * (ts as f64)).sqrt() - 3.0) / 2.0).round() as usize;
        if spectral_triangular_count(s).ok() != Some(ts) {
            return Err(DecodeError::InvalidData {
                msg: format!("Template 5.50000 TS={ts} is not a valid triangular truncation count"),
            });
        }
        (s, s, s)
    } else {
        return Err(DecodeError::InvalidData {
            msg: format!("Template 5.50000 invalid TS={ts}"),
        });
    };

    decode_spectral_complex(
        payload, bpv, ref_val, bin_scale, dec_scale, laplacian, sub_j, sub_k, sub_m, pen_j, pen_k,
        pen_m, fmt, false, out,
    )
}

#[inline]
fn fill_constant_with_bitmap(
    n_points: usize,
    ref_val: f64,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    if let Some(bmp) = bitmap {
        let need = n_points.div_ceil(8);
        if bmp.bytes.len() < need {
            return Err(DecodeError::Truncated {
                offset: bmp.bytes.len(),
                msg: "bitmap shorter than numberOfPoints",
            });
        }
        for i in 0..n_points {
            out.set(
                i,
                if bmp.is_valid(i) {
                    ref_val
                } else {
                    missing_value
                },
            );
        }
    } else {
        out.fill(ref_val);
    }
    Ok(())
}

/// Decode GRIB2 Template `5.50001` (`grid_second_order`, no boustrophedonic) and
/// Template `5.50002` (`grid_second_order`, with `secondOrderFlags` bit 7 `boustrophedonicOrdering`).
#[allow(clippy::too_many_arguments)]
pub fn decode_grib2_second_order(
    tpl: &[u8],
    drt: u16,
    payload: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let _ = decode_grib2_second_order_inner(
        tpl,
        drt,
        payload,
        sub,
        grid,
        n_points,
        bitmap,
        missing_value,
        true,
        out,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_grib2_second_order_inner(
    tpl: &[u8],
    drt: u16,
    payload: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    apply_boustro: bool,
    out: &mut OutputSlice<'_>,
) -> Result<bool, DecodeError> {
    if tpl.len() < 9 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 second-order template shorter than 9 bytes",
        });
    }
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8] as usize;

    let min_len = if drt == 50002 { 22 } else { 21 };
    if tpl.len() < min_len {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 second-order template header truncated",
        });
    }

    let width_of_fov = tpl[9] as usize;
    let ngroups = u32_be(&tpl[10..14]) as usize;
    let _num_second_order = u32_be(&tpl[14..18]) as usize;
    let width_of_widths = tpl[18] as usize;
    let width_of_lengths = tpl[19] as usize;
    let (boustrophedonic, order_of_spd, spd_off) = if drt == 50002 {
        ((tpl[20] & 0x80) != 0, tpl[21] as usize, 22usize)
    } else {
        (false, tpl[20] as usize, 21usize)
    };

    if order_of_spd > 3 {
        return Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB2 second-order orderOfSPD={order_of_spd}"),
        });
    }
    if width_of_widths > 64 || width_of_lengths > 64 || width_of_fov > 64 {
        return Err(DecodeError::InvalidData {
            msg: "GRIB2 second-order descriptor bit width exceeds 64".to_string(),
        });
    }

    if ngroups == 0 {
        fill_constant_with_bitmap(n_points, ref_val, bitmap, missing_value, out)?;
        if boustrophedonic && apply_boustro {
            apply_boustrophedonic_in_place(out, grid);
        }
        return Ok(boustrophedonic);
    }

    let mut spd_vals = [0i128; 3];
    let mut bias = 0i128;
    let mut width_of_spd = 0usize;
    if order_of_spd > 0 {
        if tpl.len() <= spd_off {
            return Err(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB2 second-order template missing widthOfSPD",
            });
        }
        width_of_spd = tpl[spd_off] as usize;
        if width_of_spd > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("GRIB2 second-order widthOfSPD={width_of_spd} exceeds 64"),
            });
        }
        let spd_bytes = (width_of_spd * (order_of_spd + 1)).div_ceil(8);
        if tpl.len() < spd_off + 1 + spd_bytes {
            return Err(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB2 second-order SPD descriptors truncated",
            });
        }
        let mut r_spd = BitReader::new(&tpl[spd_off + 1..spd_off + 1 + spd_bytes]);
        for slot in spd_vals[..order_of_spd].iter_mut() {
            *slot = r_spd.read_u64(width_of_spd)? as i128;
        }
        bias = r_spd.read_signed_sm(width_of_spd)? as i128;
    }

    let n_vals = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if ngroups > n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB2 second-order ngroups {ngroups} exceeds coded value count {n_vals}"),
        });
    }

    let gw_bytes = width_of_widths
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order group widths size overflow".to_string(),
        })?
        .div_ceil(8);
    let gl_bytes = width_of_lengths
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order group lengths size overflow".to_string(),
        })?
        .div_ceil(8);
    let fov_bytes = width_of_fov
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order first-order values size overflow".to_string(),
        })?
        .div_ceil(8);
    let hdr_bytes = gw_bytes
        .checked_add(gl_bytes)
        .and_then(|v| v.checked_add(fov_bytes))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order Section 7 table size overflow".to_string(),
        })?;
    if payload.len() < hdr_bytes {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 second-order Section 7 descriptor tables truncated",
        });
    }

    let mut cur = 0usize;
    let mut gw_reader = BitReader::new(&payload[cur..cur + gw_bytes]);
    let mut group_widths = Vec::with_capacity(ngroups);
    let mut max_gw = 0usize;
    for _ in 0..ngroups {
        let gw = gw_reader.read_u64(width_of_widths)? as usize;
        if gw > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("GRIB2 second-order group width {gw} exceeds 64"),
            });
        }
        if gw > max_gw {
            max_gw = gw;
        }
        group_widths.push(gw);
    }
    cur += gw_bytes;

    let mut gl_reader = BitReader::new(&payload[cur..cur + gl_bytes]);
    let mut group_lengths = Vec::with_capacity(ngroups);
    let mut sum_lengths = 0usize;
    for _ in 0..ngroups {
        let gl = gl_reader.read_u64(width_of_lengths)? as usize;
        sum_lengths = sum_lengths
            .checked_add(gl)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB2 second-order group length sum overflow".to_string(),
            })?;
        group_lengths.push(gl);
    }
    cur += gl_bytes;

    let mut fov_reader = BitReader::new(&payload[cur..cur + fov_bytes]);
    let mut first_order = Vec::with_capacity(ngroups);
    for _ in 0..ngroups {
        first_order.push(fov_reader.read_u64(width_of_fov)?);
    }
    cur += fov_bytes;

    let n_coded =
        sum_lengths
            .checked_add(order_of_spd)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB2 second-order coded count overflow".to_string(),
            })?;
    let expected_coded = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if n_coded < expected_coded || n_coded > expected_coded.max(order_of_spd) {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 second-order decoded {n_coded} coded values, expected {expected_coded}"
            ),
        });
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);
    let mut val_reader = BitReader::new(&payload[cur..]);

    let use_i64 = width_of_fov <= 32 && max_gw <= 32 && width_of_spd <= 32 && bpv <= 32;
    if use_i64 {
        let mut ints = vec![0i64; n_coded];
        let mut n = order_of_spd;
        for i in 0..ngroups {
            let gw = group_widths[i];
            let gl = group_lengths[i];
            let fov = first_order[i] as i64;
            if gw > 0 {
                for _ in 0..gl {
                    ints[n] = fov + val_reader.read_u64(gw)? as i64;
                    n += 1;
                }
            } else {
                ints[n..n + gl].fill(fov);
                n += gl;
            }
        }
        let spd64 = [spd_vals[0] as i64, spd_vals[1] as i64, spd_vals[2] as i64];
        reconstruct_spd(&mut ints, &spd64, order_of_spd, bias as i64);
        apply_scaled_i64_with_bitmap(
            &ints,
            s,
            ref_val,
            d,
            false,
            bitmap,
            n_points,
            missing_value,
            out,
        )?;
    } else {
        let mut ints = vec![0i128; n_coded];
        let mut n = order_of_spd;
        for i in 0..ngroups {
            let gw = group_widths[i];
            let gl = group_lengths[i];
            let fov = first_order[i] as i128;
            if gw > 0 {
                for _ in 0..gl {
                    ints[n] = fov + val_reader.read_u64(gw)? as i128;
                    n += 1;
                }
            } else {
                ints[n..n + gl].fill(fov);
                n += gl;
            }
        }
        reconstruct_spd(&mut ints, &spd_vals, order_of_spd, bias);
        apply_scaled_i128_with_bitmap(
            &ints,
            s,
            ref_val,
            d,
            false,
            bitmap,
            n_points,
            missing_value,
            out,
        )?;
    }

    if boustrophedonic && apply_boustro {
        apply_boustrophedonic_in_place(out, grid);
    }
    Ok(boustrophedonic)
}

pub(crate) trait SpdInt: Copy {
    fn wrapping_add(self, rhs: Self) -> Self;
    fn wrapping_sub(self, rhs: Self) -> Self;
}

impl SpdInt for i64 {
    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }

    #[inline(always)]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
}

impl SpdInt for i128 {
    #[inline(always)]
    fn wrapping_add(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }

    #[inline(always)]
    fn wrapping_sub(self, rhs: Self) -> Self {
        self.wrapping_sub(rhs)
    }
}

/// Reconstruct GRIB1/GRIB2 spatial-differenced (`order_of_spd` 1..=3) integers in-place.
pub(crate) fn reconstruct_spd<T: SpdInt>(
    ints: &mut [T],
    spd_vals: &[T],
    order_of_spd: usize,
    bias: T,
) {
    for (dst, &sv) in ints.iter_mut().zip(spd_vals.iter().take(order_of_spd)) {
        *dst = sv;
    }
    match order_of_spd {
        1 if ints.len() > 1 => {
            let mut y = ints[0];
            for slot in ints.iter_mut().skip(1) {
                y = y.wrapping_add(*slot).wrapping_add(bias);
                *slot = y;
            }
        }
        2 if ints.len() > 2 => {
            let mut y = ints[1].wrapping_sub(ints[0]);
            let mut z = ints[1];
            for slot in ints.iter_mut().skip(2) {
                y = y.wrapping_add(*slot).wrapping_add(bias);
                z = z.wrapping_add(y);
                *slot = z;
            }
        }
        3 if ints.len() > 3 => {
            let mut y = ints[2].wrapping_sub(ints[1]);
            let mut z = y.wrapping_sub(ints[1].wrapping_sub(ints[0]));
            let mut w = ints[2];
            for slot in ints.iter_mut().skip(3) {
                z = z.wrapping_add(*slot).wrapping_add(bias);
                y = y.wrapping_add(z);
                w = w.wrapping_add(y);
                *slot = w;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::grib2::decode_grib2;
    use crate::encode::packing::DirectBitWriter;
    use crate::header::{SectionSpan, SubmessageRef};

    fn make_sub_with_sec5_6_7(
        s5_off: usize,
        s5_len: usize,
        s6_off: Option<(usize, usize)>,
        s7_off: usize,
        s7_len: usize,
        msg_len: usize,
    ) -> SubmessageRef {
        let mut sub = SubmessageRef {
            msg_offset: 0,
            msg_len,
            sub_index: 0,
            edition: 2,
            discipline: 0,
            sections: [None; 8],
            md5_grid_section: [0; 16],
        };
        sub.sections[5] = Some(SectionSpan {
            offset: s5_off,
            len: s5_len,
        });
        if let Some((o, l)) = s6_off {
            sub.sections[6] = Some(SectionSpan { offset: o, len: l });
        }
        sub.sections[7] = Some(SectionSpan {
            offset: s7_off,
            len: s7_len,
        });
        sub
    }

    #[test]
    fn template_5_1_matrix_dense_and_secondary_bitmap() {
        // 1. Dense 5.1 (matrixBitmapsPresent = 0)
        let mut buf = Vec::new();
        let s5_off = 0usize;
        let mut s5 = vec![0u8; 35];
        s5[0..4].copy_from_slice(&35u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&1u16.to_be_bytes());
        s5[11..15].copy_from_slice(&10.0_f32.to_be_bytes());
        s5[19] = 8; // bpv
        s5[20] = 0; // matrixBitmapsPresent = 0
        s5[21..25].copy_from_slice(&4u32.to_be_bytes());
        s5[25..27].copy_from_slice(&2u16.to_be_bytes()); // NR=2
        s5[27..29].copy_from_slice(&2u16.to_be_bytes()); // NC=2
        buf.extend_from_slice(&s5);

        let s6_off = buf.len();
        buf.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        let s7_off = buf.len();
        buf.extend_from_slice(&[0, 0, 0, 9, 7, 1, 2, 3, 4]);

        let sub = make_sub_with_sec5_6_7(s5_off, 35, Some((s6_off, 6)), s7_off, 9, buf.len());
        let mut grid = GridInfo::default();
        grid.number_of_points = 4;

        let mut out = vec![0.0_f64; 4];
        let mut os = OutputSlice::F64(&mut out);
        decode_grib2(&buf, &sub, &grid, f64::NAN, &mut os).unwrap();
        assert_eq!(out, vec![11.0, 12.0, 13.0, 14.0]);

        // 2. Secondary bitmap (NR=2, NC=2, 2 matrices = 8 points; matrix 0 all missing, matrix 1 [1, NaN, 3, 4])
        let mut buf2 = Vec::new();
        let mut s5_2 = vec![0u8; 36];
        s5_2[0..4].copy_from_slice(&36u32.to_be_bytes());
        s5_2[4] = 5;
        s5_2[5..9].copy_from_slice(&3u32.to_be_bytes());
        s5_2[9..11].copy_from_slice(&1u16.to_be_bytes());
        s5_2[11..15].copy_from_slice(&0.0_f32.to_be_bytes());
        s5_2[19] = 8;
        s5_2[20] = 1; // matrixBitmapsPresent = 1
        s5_2[21..25].copy_from_slice(&3u32.to_be_bytes());
        s5_2[25..27].copy_from_slice(&2u16.to_be_bytes()); // NR=2
        s5_2[27..29].copy_from_slice(&2u16.to_be_bytes()); // NC=2
        s5_2[35] = 0b1011_0000; // secondary bitmap for matrix 1: [1, 0, 1, 1]
        buf2.extend_from_slice(&s5_2);

        let s6_2_off = buf2.len();
        buf2.extend_from_slice(&[0, 0, 0, 7, 6, 0, 0b0100_0000]); // primary: [0, 1]
        let s7_2_off = buf2.len();
        buf2.extend_from_slice(&[0, 0, 0, 8, 7, 1, 3, 4]);

        let sub2 = make_sub_with_sec5_6_7(0, 36, Some((s6_2_off, 7)), s7_2_off, 8, buf2.len());
        grid.number_of_points = 8;
        let mut out2 = vec![0.0_f64; 8];
        let mut os2 = OutputSlice::F64(&mut out2);
        decode_grib2(&buf2, &sub2, &grid, -9999.0, &mut os2).unwrap();
        assert_eq!(
            out2,
            vec![-9999.0, -9999.0, -9999.0, -9999.0, 1.0, -9999.0, 3.0, 4.0]
        );
    }

    #[test]
    fn template_5_50001_and_5_50002_second_order_and_boustrophedonic() {
        // Build 3x4 grid (ni=4, nj=3, 12 points) using 5.50002 with boustrophedonic=1
        // Coded values in boustrophedonic order:
        // row 0: [1, 2, 3, 4]
        // row 1 (reversed): [8, 7, 6, 5] -> after boustrophedonic un-reverse: [5, 6, 7, 8]
        // row 2: [9, 10, 11, 12]
        let raw_ints: [u64; 12] = [1, 2, 3, 4, 8, 7, 6, 5, 9, 10, 11, 12];
        // Pack as 2 groups (len 6 each), order_of_spd = 0, fov = [1, 5], gw = [3, 4]
        let mut sec5 = vec![0u8; 33];
        sec5[0..4].copy_from_slice(&33u32.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&12u32.to_be_bytes());
        sec5[9..11].copy_from_slice(&50002u16.to_be_bytes());
        sec5[11..15].copy_from_slice(&0.0_f32.to_be_bytes());
        sec5[19] = 8; // bpv
        sec5[20] = 4; // widthOfFirstOrderValues
        sec5[21..25].copy_from_slice(&2u32.to_be_bytes()); // ngroups=2
        sec5[25..29].copy_from_slice(&12u32.to_be_bytes());
        sec5[29] = 4; // widthOfWidths
        sec5[30] = 4; // widthOfLengths
        sec5[31] = 0x80; // boustrophedonicOrdering = 1
        sec5[32] = 0; // orderOfSPD = 0

        let mut sec7 = vec![0, 0, 0, 0, 7];
        {
            let mut bw = DirectBitWriter::new(&mut sec7);
            // groupWidths: [3, 4]
            bw.write_bits(3, 4);
            bw.write_bits(4, 4);
            bw.align_to_byte();
            // groupLengths: [6, 6]
            bw.write_bits(6, 4);
            bw.write_bits(6, 4);
            bw.align_to_byte();
            // firstOrderValues: [1, 5]
            bw.write_bits(1, 4);
            bw.write_bits(5, 4);
            bw.align_to_byte();
            // deltas: group 0 (len 6, w 3): raw_ints[0..6] - 1
            for &v in &raw_ints[0..6] {
                bw.write_bits(v - 1, 3);
            }
            // group 1 (len 6, w 4): raw_ints[6..12] - 5
            for &v in &raw_ints[6..12] {
                bw.write_bits(v - 5, 4);
            }
            bw.align_to_byte();
        }
        let s7_len = sec7.len();
        sec7[0..4].copy_from_slice(&(s7_len as u32).to_be_bytes());

        let mut msg = Vec::new();
        msg.extend_from_slice(&sec5);
        let s6_off = msg.len();
        msg.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        let s7_off = msg.len();
        msg.extend_from_slice(&sec7);

        let sub = make_sub_with_sec5_6_7(0, 33, Some((s6_off, 6)), s7_off, s7_len, msg.len());
        let mut grid = GridInfo::default();
        grid.number_of_points = 12;
        grid.ni = Some(4);
        grid.nj = Some(3);

        let mut out = vec![0.0_f64; 12];
        let mut os = OutputSlice::F64(&mut out);
        decode_grib2(&msg, &sub, &grid, f64::NAN, &mut os).unwrap();
        assert_eq!(
            out,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
    }

    #[test]
    fn template_5_50000_spectral_ieee_decode() {
        // J=K=M=2 -> 12 coeffs; TS=6 (sub_j=1 -> 2*3=6 coeffs unpacked)
        let coeffs: Vec<f64> = (0..12).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let mut sec5 = vec![0u8; 29];
        sec5[0..4].copy_from_slice(&29u32.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&12u32.to_be_bytes());
        sec5[9..11].copy_from_slice(&50000u16.to_be_bytes());
        sec5[11..15].copy_from_slice(&0.0_f32.to_be_bytes());
        sec5[19] = 0; // bpv = 0 for packed tail = ref_val (0.0)
        sec5[20..24].copy_from_slice(&0u32.to_be_bytes()); // lap=0
        sec5[24..28].copy_from_slice(&6u32.to_be_bytes()); // TS=6 (sub_j=1)
        sec5[28] = 2; // IEEE64

        // Spectral complex iteration order for J=2, sub_j=1:
        // m=0: n=0 (insub), n=1 (insub), n=2 (packed, imag=0)
        // m=1: n=1 (insub), n=2 (packed)
        // m=2: n=2 (packed)
        // Total insub = 3 pairs = 6 floats
        let mut sec7 = vec![0, 0, 0, 0, 7];
        for v in &coeffs[0..6] {
            sec7.extend_from_slice(&v.to_be_bytes());
        }
        let s7_len = sec7.len();
        sec7[0..4].copy_from_slice(&(s7_len as u32).to_be_bytes());

        let mut msg = Vec::new();
        msg.extend_from_slice(&sec5);
        let s6_off = msg.len();
        msg.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        let s7_off = msg.len();
        msg.extend_from_slice(&sec7);

        let sub = make_sub_with_sec5_6_7(0, 29, Some((s6_off, 6)), s7_off, s7_len, msg.len());
        let mut grid = GridInfo::default();
        grid.number_of_points = 12;
        grid.j_param = Some(2);
        grid.k_param = Some(2);
        grid.m_param = Some(2);

        let mut out = vec![0.0_f64; 12];
        let mut os = OutputSlice::F64(&mut out);
        decode_grib2(&msg, &sub, &grid, f64::NAN, &mut os).unwrap();
        assert_eq!(&out[0..4], &coeffs[0..4]);
        assert_eq!(out[4], 0.0);
        assert_eq!(out[5], 0.0);
        assert_eq!(&out[6..8], &coeffs[4..6]);
        assert_eq!(&out[8..12], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn legacy_5_50000_50001_50002_40000_eccodes_live_crosscheck() {
        use std::process::Command;

        let py = r#"
import sys, struct
try:
    import eccodes as ec
except Exception:
    sys.exit(2)
import numpy as np

msgs = []

# 1. 5.50000 spectral_ieee
gid = ec.codes_grib_new_from_samples('sh_ml_grib2')
ec.codes_set(gid, 'packingType', 'spectral_ieee')
msgs.append(('spectral_ieee', bytes(ec.codes_get_message(gid)), ec.codes_get_values(gid)))
ec.codes_release(gid)

# 2. 5.50001 and 5.50002 (boustrophedonic=0/1)
for drt, boust in [(50001, None), (50002, 0), (50002, 1)]:
    g = ec.codes_grib_new_from_samples('regular_ll_sfc_grib2')
    ec.codes_set(g, 'Ni', 6)
    ec.codes_set(g, 'Nj', 4)
    ec.codes_set(g, 'bitsPerValue', 16)
    vals = 250.0 + 12.0 * np.sin(np.arange(24, dtype=np.float64) * 0.25)
    ec.codes_set_values(g, vals)
    ec.codes_set(g, 'dataRepresentationTemplateNumber', drt)
    if boust is not None:
        ec.codes_set(g, 'boustrophedonicOrdering', boust)
    ec.codes_set_values(g, vals)
    msgs.append(('grid_second_order', bytes(ec.codes_get_message(g)), ec.codes_get_values(g)))
    ec.codes_release(g)

# 3. 5.40000 grid_jpeg
gj = ec.codes_grib_new_from_samples('regular_ll_sfc_grib2')
ec.codes_set(gj, 'Ni', 6)
ec.codes_set(gj, 'Nj', 4)
ec.codes_set(gj, 'dataRepresentationTemplateNumber', 40000)
ec.codes_set(gj, 'bitsPerValue', 16)
ec.codes_set_values(gj, 260.0 + np.arange(24, dtype=np.float64) * 0.5)
msgs.append(('grid_jpeg', bytes(ec.codes_get_message(gj)), ec.codes_get_values(gj)))
ec.codes_release(gj)

sys.stdout.buffer.write(struct.pack('<I', len(msgs)))
for pt, raw, dec in msgs:
    pt_b = pt.encode()
    sys.stdout.buffer.write(struct.pack('<III', len(pt_b), len(raw), len(dec)))
    sys.stdout.buffer.write(pt_b)
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.write(struct.pack(f'<{len(dec)}d', *dec))
"#;
        let out = match Command::new("python3")
            .args(["-B", "-c", py])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
        {
            Ok(o) => o,
            Err(_) => return,
        };
        if !out.status.success() {
            return;
        }
        let buf = &out.stdout;
        let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let mut pos = 4usize;
        for _ in 0..count {
            let pt_len = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            let raw_len = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let dec_len = u32::from_le_bytes(buf[pos + 8..pos + 12].try_into().unwrap()) as usize;
            pos += 12;
            let expected_pt = std::str::from_utf8(&buf[pos..pos + pt_len]).unwrap();
            pos += pt_len;
            let raw = &buf[pos..pos + raw_len];
            pos += raw_len;
            let ec_vals: Vec<f64> = buf[pos..pos + dec_len * 8]
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            pos += dec_len * 8;

            let gf = crate::header::GribFile::from_bytes(raw.to_vec());
            let sub = &gf.submessages()[0];
            let meta = crate::header::extract_submessage_meta(
                gf.as_bytes(),
                sub,
                gribx_registry::Registry::global(),
                false,
                false,
            );
            assert_eq!(meta.packing_type, expected_pt);
            let mut gx_vals = vec![0.0_f64; meta.grid.number_of_points];
            let mut os = OutputSlice::F64(&mut gx_vals);
            crate::decode::decode_submessage(
                gf.as_bytes(),
                sub,
                &meta.grid,
                crate::decode::DecodeOptions::default(),
                &mut os,
            )
            .unwrap();
            assert_eq!(gx_vals.len(), ec_vals.len());
            for (i, (&g, &e)) in gx_vals.iter().zip(ec_vals.iter()).enumerate() {
                assert_eq!(g, e, "{expected_pt} mismatch at {i}: {g} vs {e}");
            }
        }
    }

    #[test]
    fn grib2_second_order_rejects_ngroups_exceeding_n_vals() {
        let mut tpl = vec![0u8; 22];
        tpl[10..14].copy_from_slice(&u32::MAX.to_be_bytes());
        let mut out = vec![0.0_f64; 16];
        let mut os = OutputSlice::F64(&mut out);
        let grid = GridInfo::default();
        let sub = make_sub_with_sec5_6_7(0, 33, None, 33, 5, 38);
        for drt in [50001u16, 50002u16] {
            let err = decode_grib2_second_order_inner(
                &tpl,
                drt,
                &[],
                &sub,
                &grid,
                16,
                None,
                f64::NAN,
                false,
                &mut os,
            )
            .unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));
        }
    }

    #[test]
    fn grib2_spectral_ieee_huge_j_param_returns_error_without_overflow() {
        let mut tpl = vec![0u8; 18];
        tpl[13..17].copy_from_slice(&2u32.to_be_bytes()); // TS = 2
        tpl[17] = 1; // IEEE32
        let mut grid = GridInfo::default();
        grid.j_param = Some(u32::MAX);
        grid.k_param = Some(u32::MAX);
        grid.m_param = Some(u32::MAX);
        let sub = make_sub_with_sec5_6_7(0, 29, None, 29, 5, 34);
        let mut out = vec![0.0_f64; 8];
        let mut os = OutputSlice::F64(&mut out);
        let err = decode_grib2_spectral_ieee(&tpl, &[0u8; 16], &sub, &grid, &mut os).unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));
    }
}
