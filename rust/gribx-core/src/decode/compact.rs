//! Compact `(values, validity_bitmap)` and Arrow-ready `[validity_bitmap, dense_values]`
//! decoders for GRIB1/GRIB2 submessages and `JumpPlan` partial ranges.
//!
//! - `validity_bitmap` uses Arrow's packed LSB-first bit ordering:
//!   bit `i` is `(bitmap[i >> 3] >> (i & 7)) & 1`, where `1` means valid and `0` means null/missing.
//! - Compact decode omits missing/null elements from `values` completely (zero NaN padding).
//! - Arrow decode produces `n_total` contiguous values plus `Option<Vec<u8>>` (`None` when
//!   `null_count == 0`) ready for zero-copy Arrow C Data Interface export.

use std::sync::{Arc, OnceLock};

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, ibm_to_f64, signed2, u16_be, u32_be, OutputSlice,
};
use crate::decode::codecs::{
    decode_grib2_ccsds, decode_grib2_jpeg2000_inner, decode_grib2_png_inner,
};
use crate::decode::extra_codecs::{decode_grib1_matrix, decode_grib2_log_simple};
use crate::decode::grib1::{decode_grib1_second_order_to_ints, decode_ieee_slice};
use crate::decode::grib2::{decode_grib2_complex_to_ints, ComplexInts};
use crate::decode::jump::{
    build_jump_plan, expand_logical_ranges, for_each_complex_range_sample,
    for_each_complex_range_sample_i128, get_or_build_jump_plan, scale_i64_sample,
    submessage_bitmap, unpack_ieee_ranges, unpack_simple_ranges, validate_ranges, BitmapJumpIndex,
    ComplexGroupIndex, JumpPlan, RangeSpec,
};
use crate::decode::legacy_packing::{decode_grib2_matrix, decode_grib2_second_order_inner};
use crate::decode::scanning::{
    alt_row_scan_dims, grib1_bitmap, grib2_bitmap, unpack_simple_into, BitmapRef,
};
use crate::decode::{decode_submessage, decoded_value_count, DecodeOptions};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::{GribFile, SubmessageMeta, SubmessageRef};

/// Output floating-point precision for compact and Arrow decodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactDtype {
    F32,
    F64,
}

/// Typed contiguous floating-point values buffer.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactValues {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl CompactValues {
    #[inline]
    pub fn empty(dtype: CompactDtype) -> Self {
        match dtype {
            CompactDtype::F32 => Self::F32(Vec::new()),
            CompactDtype::F64 => Self::F64(Vec::new()),
        }
    }

    #[inline]
    pub fn with_len_zeroed(dtype: CompactDtype, len: usize) -> Self {
        match dtype {
            CompactDtype::F32 => Self::F32(vec![0.0_f32; len]),
            CompactDtype::F64 => Self::F64(vec![0.0_f64; len]),
        }
    }

    #[inline]
    pub fn with_capacity(dtype: CompactDtype, cap: usize) -> Self {
        match dtype {
            CompactDtype::F32 => Self::F32(Vec::with_capacity(cap)),
            CompactDtype::F64 => Self::F64(Vec::with_capacity(cap)),
        }
    }

    #[inline]
    pub fn dtype(&self) -> CompactDtype {
        match self {
            Self::F32(_) => CompactDtype::F32,
            Self::F64(_) => CompactDtype::F64,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn push_f64(&mut self, v: f64) {
        match self {
            Self::F32(vec) => vec.push(v as f32),
            Self::F64(vec) => vec.push(v),
        }
    }

    #[inline]
    pub fn reverse_range(&mut self, start: usize, end: usize) {
        match self {
            Self::F32(vec) => vec[start..end].reverse(),
            Self::F64(vec) => vec[start..end].reverse(),
        }
    }

    #[inline]
    pub fn as_output_slice(&mut self) -> OutputSlice<'_> {
        match self {
            Self::F32(vec) => OutputSlice::F32(vec.as_mut_slice()),
            Self::F64(vec) => OutputSlice::F64(vec.as_mut_slice()),
        }
    }

    #[inline]
    fn extend_from_slice_range(&mut self, src: &Self, start: usize, end: usize) {
        match (self, src) {
            (Self::F32(dst), Self::F32(s)) => dst.extend_from_slice(&s[start..end]),
            (Self::F64(dst), Self::F64(s)) => dst.extend_from_slice(&s[start..end]),
            _ => unreachable!("mismatched CompactValues dtype"),
        }
    }
}

/// Compact decoded field containing only valid values and an optional LSB-first validity bitmap.
#[derive(Debug, Clone, PartialEq)]
pub struct CompactDecodeResult {
    /// Contiguous valid values (`len == n_valid`, no NaN padding).
    pub values: CompactValues,
    /// Packed LSB-first Arrow validity bitmap (`ceil(n_total / 8)` bytes), or `None` if all
    /// `n_total` points are valid (`n_valid == n_total`).
    pub validity_bitmap: Option<Vec<u8>>,
    /// Total logical grid or requested point count.
    pub n_total: usize,
    /// Number of valid (non-missing) points (`== values.len()`).
    pub n_valid: usize,
}

impl CompactDecodeResult {
    #[inline]
    pub fn null_count(&self) -> usize {
        self.n_total.saturating_sub(self.n_valid)
    }

    /// Convert compact `(values, validity_bitmap)` into Arrow's `[validity, dense_values]` layout.
    ///
    /// When `validity_bitmap` is `None` (`null_count == 0`), moves `values` with zero copies.
    pub fn into_arrow_result(self, fill_missing: f64) -> ArrowDecodeResult {
        let null_count = self.null_count();
        let n_total = self.n_total;
        let Some(bmp) = self.validity_bitmap else {
            return ArrowDecodeResult {
                values: self.values,
                validity_bitmap: None,
                n_total,
                null_count: 0,
            };
        };

        let values = match self.values {
            CompactValues::F32(compact) => {
                let fill = fill_missing as f32;
                let mut dense = vec![fill; n_total];
                let mut ci = 0usize;
                for (i, slot) in dense.iter_mut().enumerate() {
                    if get_bit_lsb(&bmp, i) {
                        *slot = compact[ci];
                        ci += 1;
                    }
                }
                CompactValues::F32(dense)
            }
            CompactValues::F64(compact) => {
                let mut dense = vec![fill_missing; n_total];
                let mut ci = 0usize;
                for (i, slot) in dense.iter_mut().enumerate() {
                    if get_bit_lsb(&bmp, i) {
                        *slot = compact[ci];
                        ci += 1;
                    }
                }
                CompactValues::F64(dense)
            }
        };

        ArrowDecodeResult {
            values,
            validity_bitmap: Some(bmp),
            n_total,
            null_count,
        }
    }
}

/// Arrow C Data Interface buffer pair for primitive `float32` / `float64` arrays.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrowDecodeResult {
    /// Contiguous `n_total` values buffer (`buffers[1]`).
    pub values: CompactValues,
    /// Packed LSB-first validity bitmap (`buffers[0]`), or `None` when `null_count == 0`.
    pub validity_bitmap: Option<Vec<u8>>,
    pub n_total: usize,
    pub null_count: usize,
}

#[inline(always)]
fn set_bit_lsb(bitmap: &mut [u8], idx: usize) {
    bitmap[idx >> 3] |= 1u8 << (idx & 7);
}

#[inline(always)]
fn get_bit_lsb(bitmap: &[u8], idx: usize) -> bool {
    ((bitmap[idx >> 3] >> (idx & 7)) & 1) != 0
}

#[inline]
fn swap_bit_lsb(bitmap: &mut [u8], a: usize, b: usize) {
    let ba = get_bit_lsb(bitmap, a);
    let bb = get_bit_lsb(bitmap, b);
    if ba != bb {
        bitmap[a >> 3] ^= 1u8 << (a & 7);
        bitmap[b >> 3] ^= 1u8 << (b & 7);
    }
}

#[inline]
fn reverse_bits_range_lsb(bitmap: &mut [u8], start: usize, len: usize) {
    if len <= 1 {
        return;
    }
    let half = len >> 1;
    let end = start + len - 1;
    for k in 0..half {
        swap_bit_lsb(bitmap, start + k, end - k);
    }
}

/// Count set bits in `bitmap[start .. start + len)` (LSB-first) using popcount on full bytes.
fn count_ones_lsb_range(bitmap: &[u8], start: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let end = start + len;
    let first_byte = start >> 3;
    let last_byte = (end - 1) >> 3;
    let start_bit = start & 7;
    let end_bit = end & 7;

    if first_byte == last_byte {
        let lo_mask = 0xffu8 << start_bit;
        let hi_mask = if end_bit == 0 {
            0xffu8
        } else {
            (1u8 << end_bit) - 1
        };
        return (bitmap[first_byte] & lo_mask & hi_mask).count_ones() as usize;
    }

    let mut total = (bitmap[first_byte] & (0xffu8 << start_bit)).count_ones() as usize;
    for &b in &bitmap[first_byte + 1..last_byte] {
        total += b.count_ones() as usize;
    }
    let hi_mask = if end_bit == 0 {
        0xffu8
    } else {
        (1u8 << end_bit) - 1
    };
    total += (bitmap[last_byte] & hi_mask).count_ones() as usize;
    total
}

/// Convert a GRIB MSB-first bitmap slice covering `n_bits` points into an Arrow LSB-first bitmap.
///
/// Returns `(lsb_bitmap, n_valid)` with trailing unused bits in the final byte zeroed.
pub fn msb_bitmap_to_lsb(msb_bytes: &[u8], n_bits: usize) -> Result<(Vec<u8>, usize), DecodeError> {
    let need_bytes = n_bits.div_ceil(8);
    if msb_bytes.len() < need_bytes {
        return Err(DecodeError::Truncated {
            offset: msb_bytes.len(),
            msg: "bitmap section shorter than numberOfPoints",
        });
    }
    if n_bits == 0 {
        return Ok((Vec::new(), 0));
    }

    let mut out = vec![0u8; need_bytes];
    let full_bytes = n_bits >> 3;
    let rem_bits = n_bits & 7;
    let mut valid = 0usize;

    let full_words = full_bytes >> 3;
    for w in 0..full_words {
        let base = w * 8;
        let word = u64::from_ne_bytes([
            msb_bytes[base],
            msb_bytes[base + 1],
            msb_bytes[base + 2],
            msb_bytes[base + 3],
            msb_bytes[base + 4],
            msb_bytes[base + 5],
            msb_bytes[base + 6],
            msb_bytes[base + 7],
        ]);
        valid += word.count_ones() as usize;
        let lsb_word = word.reverse_bits().swap_bytes();
        out[base..base + 8].copy_from_slice(&lsb_word.to_ne_bytes());
    }

    for i in (full_words * 8)..full_bytes {
        let b = msb_bytes[i];
        valid += b.count_ones() as usize;
        out[i] = b.reverse_bits();
    }

    if rem_bits > 0 {
        let mask = 0xffu8 << (8 - rem_bits);
        let b = msb_bytes[full_bytes] & mask;
        valid += b.count_ones() as usize;
        out[full_bytes] = b.reverse_bits();
    }

    Ok((out, valid))
}

fn reverse_compact_rows_uniform(
    values: &mut CompactValues,
    validity: &mut [u8],
    rows: usize,
    cols: usize,
) {
    if cols <= 1 {
        return;
    }
    let mut v_cursor = 0usize;
    for j in 0..rows {
        let start = j * cols;
        let row_valid = count_ones_lsb_range(validity, start, cols);
        if j % 2 == 1 {
            reverse_bits_range_lsb(validity, start, cols);
            if row_valid > 1 {
                values.reverse_range(v_cursor, v_cursor + row_valid);
            }
        }
        v_cursor += row_valid;
    }
}

fn reverse_compact_boustrophedonic(
    values: &mut CompactValues,
    validity: &mut [u8],
    grid: &GridInfo,
) {
    let n_points = grid.number_of_points;
    if let Some(pl) = grid.pl.as_ref() {
        let mut offset = 0usize;
        let mut v_cursor = 0usize;
        for (j, &len_j) in pl.iter().enumerate() {
            let rlen = len_j as usize;
            if offset + rlen > n_points {
                break;
            }
            let row_valid = count_ones_lsb_range(validity, offset, rlen);
            if j % 2 == 1 {
                reverse_bits_range_lsb(validity, offset, rlen);
                if row_valid > 1 {
                    values.reverse_range(v_cursor, v_cursor + row_valid);
                }
            }
            offset += rlen;
            v_cursor += row_valid;
        }
    } else if let (Some(ni), Some(nj)) = (grid.ni, grid.nj) {
        let (rows, cols) = if grid.j_points_are_consecutive {
            (ni as usize, nj as usize)
        } else {
            (nj as usize, ni as usize)
        };
        if rows.saturating_mul(cols) <= n_points {
            reverse_compact_rows_uniform(values, validity, rows, cols);
        }
    }
}

fn reverse_compact_alt_row_scan(values: &mut CompactValues, validity: &mut [u8], grid: &GridInfo) {
    let Some((rows, cols)) = alt_row_scan_dims(grid) else {
        return;
    };
    reverse_compact_rows_uniform(values, validity, rows, cols);
}

fn reverse_validity_boustrophedonic(validity: &mut [u8], grid: &GridInfo) {
    let n_points = grid.number_of_points;
    if let Some(pl) = grid.pl.as_ref() {
        let mut offset = 0usize;
        for (j, &len_j) in pl.iter().enumerate() {
            let rlen = len_j as usize;
            if offset + rlen > n_points {
                break;
            }
            if j % 2 == 1 {
                reverse_bits_range_lsb(validity, offset, rlen);
            }
            offset += rlen;
        }
    } else if let (Some(ni), Some(nj)) = (grid.ni, grid.nj) {
        let (rows, cols) = if grid.j_points_are_consecutive {
            (ni as usize, nj as usize)
        } else {
            (nj as usize, ni as usize)
        };
        if cols <= 1 || rows.saturating_mul(cols) > n_points {
            return;
        }
        for j in (1..rows).step_by(2) {
            reverse_bits_range_lsb(validity, j * cols, cols);
        }
    }
}

fn reverse_validity_alt_row_scan(validity: &mut [u8], grid: &GridInfo) {
    let Some((rows, cols)) = alt_row_scan_dims(grid) else {
        return;
    };
    for j in (1..rows).step_by(2) {
        reverse_bits_range_lsb(validity, j * cols, cols);
    }
}

#[inline]
fn scale_f64(raw: f64, ref_val: f64, bin_scale: f64, dec_scale: f64) -> f64 {
    let base = (raw * bin_scale) + ref_val;
    if dec_scale == 1.0 {
        base
    } else {
        base * dec_scale
    }
}

fn compact_from_dense_nan(dense: CompactValues, n_points: usize) -> CompactDecodeResult {
    let mut values = CompactValues::with_capacity(dense.dtype(), n_points);
    let mut validity = vec![0u8; n_points.div_ceil(8)];
    match dense {
        CompactValues::F32(src) => {
            for (i, &v) in src[..n_points].iter().enumerate() {
                if !v.is_nan() {
                    set_bit_lsb(&mut validity, i);
                    match &mut values {
                        CompactValues::F32(dst) => dst.push(v),
                        _ => unreachable!(),
                    }
                }
            }
        }
        CompactValues::F64(src) => {
            for (i, &v) in src[..n_points].iter().enumerate() {
                if !v.is_nan() {
                    set_bit_lsb(&mut validity, i);
                    match &mut values {
                        CompactValues::F64(dst) => dst.push(v),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }
    let n_valid = values.len();
    let validity_bitmap = if n_valid == n_points {
        None
    } else {
        Some(validity)
    };
    CompactDecodeResult {
        values,
        validity_bitmap,
        n_total: n_points,
        n_valid,
    }
}

trait ComplexIntSample: Copy {
    fn is_sentinel(self) -> bool;
    fn to_f64(self) -> f64;
}

impl ComplexIntSample for i64 {
    #[inline(always)]
    fn is_sentinel(self) -> bool {
        self == i64::MAX
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl ComplexIntSample for i128 {
    #[inline(always)]
    fn is_sentinel(self) -> bool {
        self == i128::MIN
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic compact complex decoder takes integer samples, GRIB scaling factors, sentinel flag, bitmap, and target dtype"
)]
fn compact_complex_ints<T: ComplexIntSample>(
    ints: &[T],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    if let Some(bmp) = bitmap {
        let need_bytes = n_points.div_ceil(8);
        if bmp.bytes.len() < need_bytes {
            return Err(DecodeError::Truncated {
                offset: bmp.bytes.len(),
                msg: "bitmap shorter than numberOfPoints",
            });
        }
    } else if ints.len() < n_points {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "coded value count {} smaller than numberOfPoints {}",
                ints.len(),
                n_points
            ),
        });
    }

    let mut values = CompactValues::with_capacity(dtype, ints.len().min(n_points));
    let mut validity = vec![0u8; n_points.div_ceil(8)];

    match bitmap {
        None => {
            for (i, &xv) in ints[..n_points].iter().enumerate() {
                if check_sentinel && xv.is_sentinel() {
                    continue;
                }
                set_bit_lsb(&mut validity, i);
                values.push_f64(scale_f64(xv.to_f64(), ref_val, bin_scale, dec_scale));
            }
        }
        Some(bmp) => {
            let mut ci = 0usize;
            for i in 0..n_points {
                if !bmp.is_valid(i) {
                    continue;
                }
                if ci >= ints.len() {
                    return Err(DecodeError::InvalidData {
                        msg: "coded values exhausted before bitmap finished".to_string(),
                    });
                }
                let xv = ints[ci];
                ci += 1;
                if check_sentinel && xv.is_sentinel() {
                    continue;
                }
                set_bit_lsb(&mut validity, i);
                values.push_f64(scale_f64(xv.to_f64(), ref_val, bin_scale, dec_scale));
            }
        }
    }

    let n_valid = values.len();
    let validity_bitmap = if n_valid == n_points {
        None
    } else {
        Some(validity)
    };
    Ok(CompactDecodeResult {
        values,
        validity_bitmap,
        n_total: n_points,
        n_valid,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards i64 complex samples, GRIB scaling factors, bitmap, and target dtype to compact_complex_ints"
)]
fn compact_complex_i64(
    ints: &[i64],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    compact_complex_ints(
        ints,
        bin_scale,
        ref_val,
        dec_scale,
        check_sentinel,
        bitmap,
        n_points,
        dtype,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards i128 complex samples, GRIB scaling factors, bitmap, and target dtype to compact_complex_ints"
)]
fn compact_complex_i128(
    ints: &[i128],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    compact_complex_ints(
        ints,
        bin_scale,
        ref_val,
        dec_scale,
        check_sentinel,
        bitmap,
        n_points,
        dtype,
    )
}

fn precheck_compact_bitmap(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    dtype: CompactDtype,
    bitmap: Option<BitmapRef<'_>>,
) -> Result<(Option<(Vec<u8>, usize)>, Option<CompactDecodeResult>), DecodeError> {
    let n_points = grid.number_of_points;
    let Some(bmp) = bitmap else {
        let mut values = CompactValues::with_len_zeroed(dtype, n_points);
        let mut os = values.as_output_slice();
        decode_submessage(data, sub, grid, opts, &mut os)?;
        return Ok((
            None,
            Some(CompactDecodeResult {
                values,
                validity_bitmap: None,
                n_total: n_points,
                n_valid: n_points,
            }),
        ));
    };

    let (lsb_bmp, n_valid) = msb_bitmap_to_lsb(bmp.bytes, n_points)?;
    if n_valid == 0 {
        let validity_bitmap = if n_points == 0 { None } else { Some(lsb_bmp) };
        return Ok((
            None,
            Some(CompactDecodeResult {
                values: CompactValues::empty(dtype),
                validity_bitmap,
                n_total: n_points,
                n_valid: 0,
            }),
        ));
    }
    if n_valid == n_points {
        let mut values = CompactValues::with_len_zeroed(dtype, n_points);
        let mut os = values.as_output_slice();
        decode_submessage(data, sub, grid, opts, &mut os)?;
        return Ok((
            None,
            Some(CompactDecodeResult {
                values,
                validity_bitmap: None,
                n_total: n_points,
                n_valid: n_points,
            }),
        ));
    }

    Ok((Some((lsb_bmp, n_valid)), None))
}

fn has_embedded_missing_or_secondary_bmp(data: &[u8], sub: &SubmessageRef) -> Option<bool> {
    match sub.edition {
        1 => {
            let sec4 = sub.sections[4]?.slice(data);
            if sec4.len() < 6 {
                return None;
            }
            let data_flag = sec4[3];
            let sh = (data_flag & 0x80) != 0;
            let complex = (data_flag & 0x40) != 0;
            let int_pts = (data_flag & 0x20) != 0;
            let add_flag = (data_flag & 0x10) != 0;
            let bin_scale = signed2(&sec4[4..6]) as i32;
            let is_dummy = !sh && !complex && bin_scale == -32767;
            let is_matrix_expanded = !sh
                && !complex
                && !int_pts
                && add_flag
                && sec4.len() >= 24
                && ((sec4[13] & 0x0c) != 0
                    || (u16_be(&sec4[14..16]) > 0 && u16_be(&sec4[16..18]) > 0));
            Some(is_dummy || is_matrix_expanded)
        }
        2 => {
            let sec5 = sub.sections[5]?.slice(data);
            if sec5.len() < 11 {
                return None;
            }
            let drt = u16_be(&sec5[9..11]);
            let tpl = &sec5[11..];
            let res = match drt {
                1 => tpl.len() >= 10 && tpl[9] == 1,
                2 | 3 => tpl.len() >= 12 && tpl[11] != 0,
                200 => true,
                _ => false,
            };
            Some(res)
        }
        _ => None,
    }
}

fn is_boustrophedonic_active(data: &[u8], sub: &SubmessageRef) -> bool {
    match sub.edition {
        1 => {
            let Some(sec4) = sub.sections[4].map(|s| s.slice(data)) else {
                return false;
            };
            if sec4.len() < 14 {
                return false;
            }
            let data_flag = sec4[3];
            let sh = (data_flag & 0x80) != 0;
            let complex = (data_flag & 0x40) != 0;
            !sh && complex && (sec4[13] & 0x04) != 0
        }
        2 => {
            let Some(sec5) = sub.sections[5].map(|s| s.slice(data)) else {
                return false;
            };
            if sec5.len() < 11 {
                return false;
            }
            let drt = u16_be(&sec5[9..11]);
            drt == 50002 && sec5.len() >= 11 + 22 && (sec5[11 + 20] & 0x80) != 0
        }
        _ => false,
    }
}

/// Decode one [`SubmessageRef`] into compact contiguous valid values + optional LSB-first validity bitmap.
pub fn decode_submessage_compact(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    let n_points = grid.number_of_points;
    match sub.edition {
        1 => decode_grib1_compact(data, sub, grid, opts, dtype),
        2 => decode_grib2_compact(data, sub, grid, opts, dtype, n_points),
        other => Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB edition {other}"),
        }),
    }
}

fn decode_grib1_compact(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    let sec1 = sub.sections[1]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 missing Section 1",
        })?
        .slice(data);
    let sec3 = sub.sections[3].map(|s| s.slice(data));
    let sec4 = sub.sections[4]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 missing Section 4",
        })?
        .slice(data);

    if sec1.len() < 28 || sec4.len() < 11 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 Section 1 or Section 4 too short",
        });
    }

    let dec_scale = signed2(&sec1[26..28]) as i32;
    let data_flag = sec4[3];
    let sh = (data_flag & 0x80) != 0;
    let complex = (data_flag & 0x40) != 0;
    let int_pts = (data_flag & 0x20) != 0;
    let add_flag = (data_flag & 0x10) != 0;
    let bin_scale = signed2(&sec4[4..6]) as i32;
    let ref_val = ibm_to_f64(u32_be(&sec4[6..10]));
    let n_points = grid.number_of_points;
    let total_values = decoded_value_count(data, sub, grid);
    let bitmap = grib1_bitmap(sec3, sub.msg_offset, sub.msg_len, sub.sub_index)?;

    if !sh
        && !complex
        && !int_pts
        && add_flag
        && bin_scale != -32767
        && (total_values != n_points || (sec4.len() >= 24 && (sec4[13] & 0x0c) != 0))
    {
        let mut dense = CompactValues::with_len_zeroed(dtype, total_values);
        {
            let mut os = dense.as_output_slice();
            let dense_opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: opts.apply_alternative_row_scan,
            };
            decode_submessage(data, sub, grid, dense_opts, &mut os)?;
        }
        return if bitmap.is_some() {
            Ok(compact_from_dense_nan(dense, total_values))
        } else {
            Ok(CompactDecodeResult {
                values: dense,
                validity_bitmap: None,
                n_total: total_values,
                n_valid: total_values,
            })
        };
    }

    if !sh && !complex && bin_scale == -32767 {
        let validity_bitmap = if n_points == 0 {
            None
        } else {
            Some(vec![0u8; n_points.div_ceil(8)])
        };
        return Ok(CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap,
            n_total: n_points,
            n_valid: 0,
        });
    }

    let (partial, done) = precheck_compact_bitmap(data, sub, grid, opts, dtype, bitmap)?;
    if let Some(res) = done {
        return Ok(res);
    }
    let Some(bmp) = bitmap else {
        return Err(DecodeError::InvalidData {
            msg: "missing bitmap after partial compact precheck".to_string(),
        });
    };
    let Some((mut lsb_bmp, n_valid)) = partial else {
        return Err(DecodeError::InvalidData {
            msg: "missing partial bitmap state after precheck".to_string(),
        });
    };

    let mut values = CompactValues::with_len_zeroed(dtype, n_valid);
    if !sh && !complex {
        let mut os = values.as_output_slice();
        if int_pts && add_flag {
            if sec4.len() < 12 {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 grid_ieee Section 4 shorter than 12 bytes",
                });
            }
            decode_ieee_slice(&sec4[12..], sec4[11], n_valid, None, f64::NAN, &mut os)?;
        } else if !add_flag {
            let bpv = sec4[10];
            let s = codes_pow2(bin_scale);
            let d = codes_pow10(-dec_scale as i64);
            unpack_simple_into(
                &sec4[11..],
                bpv,
                n_valid,
                ref_val,
                s,
                d,
                None,
                f64::NAN,
                &mut os,
            )?;
        } else {
            decode_grib1_matrix(
                sec4,
                sub,
                n_valid,
                bin_scale,
                dec_scale,
                ref_val,
                None,
                f64::NAN,
                &mut os,
            )?;
        }
    } else if !sh && complex {
        let (ints, s, rv, d, boustro) = decode_grib1_second_order_to_ints(
            sec4,
            grid,
            bin_scale,
            dec_scale,
            ref_val,
            Some(bmp),
        )?;
        {
            let mut os = values.as_output_slice();
            ints.apply_scaled_with_bitmap(s, rv, d, false, None, n_valid, f64::NAN, &mut os)?;
        }
        if boustro {
            reverse_compact_boustrophedonic(&mut values, &mut lsb_bmp, grid);
        }
    } else {
        let mut dense = CompactValues::with_len_zeroed(dtype, n_points);
        {
            let mut os = dense.as_output_slice();
            let dense_opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: opts.apply_alternative_row_scan,
            };
            decode_submessage(data, sub, grid, dense_opts, &mut os)?;
        }
        return Ok(compact_from_dense_nan(dense, n_points));
    }

    if opts.apply_alternative_row_scan {
        reverse_compact_alt_row_scan(&mut values, &mut lsb_bmp, grid);
    }

    Ok(CompactDecodeResult {
        values,
        validity_bitmap: Some(lsb_bmp),
        n_total: n_points,
        n_valid,
    })
}

fn decode_grib2_compact(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    dtype: CompactDtype,
    n_points: usize,
) -> Result<CompactDecodeResult, DecodeError> {
    let sec5 = sub.sections[5]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 missing Section 5",
        })?
        .slice(data);
    let sec6 = sub.sections[6].map(|s| s.slice(data));
    let sec7 = sub.sections[7]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 missing Section 7",
        })?
        .slice(data);

    if sec5.len() < 11 || sec7.len() < 5 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Section 5 or Section 7 too short",
        });
    }

    let drt = u16_be(&sec5[9..11]);
    let tpl = &sec5[11..];
    let payload = &sec7[5..];
    let bitmap = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index)?;

    if drt == 2 || drt == 3 {
        let unpacked = decode_grib2_complex_to_ints(tpl, drt, payload, n_points, bitmap)?;
        if unpacked.missing_mgmt == 0 {
            match bitmap {
                None => {
                    let mut values = CompactValues::with_len_zeroed(dtype, n_points);
                    {
                        let mut os = values.as_output_slice();
                        unpacked.ints.apply_scaled_with_bitmap(
                            unpacked.bin_scale,
                            unpacked.ref_val,
                            unpacked.dec_scale,
                            false,
                            None,
                            n_points,
                            f64::NAN,
                            &mut os,
                        )?;
                    }
                    if opts.apply_alternative_row_scan {
                        let mut os = values.as_output_slice();
                        crate::decode::scanning::apply_alternative_row_scanning_in_place(
                            &mut os, grid,
                        );
                    }
                    return Ok(CompactDecodeResult {
                        values,
                        validity_bitmap: None,
                        n_total: n_points,
                        n_valid: n_points,
                    });
                }
                Some(bmp) => {
                    let (mut lsb_bmp, n_valid) = msb_bitmap_to_lsb(bmp.bytes, n_points)?;
                    if n_valid == 0 {
                        let validity_bitmap = if n_points == 0 { None } else { Some(lsb_bmp) };
                        return Ok(CompactDecodeResult {
                            values: CompactValues::empty(dtype),
                            validity_bitmap,
                            n_total: n_points,
                            n_valid: 0,
                        });
                    }
                    let mut values = CompactValues::with_len_zeroed(dtype, n_valid);
                    {
                        let mut os = values.as_output_slice();
                        unpacked.ints.apply_scaled_with_bitmap(
                            unpacked.bin_scale,
                            unpacked.ref_val,
                            unpacked.dec_scale,
                            false,
                            None,
                            n_valid,
                            f64::NAN,
                            &mut os,
                        )?;
                    }
                    if n_valid == n_points {
                        if opts.apply_alternative_row_scan {
                            let mut os = values.as_output_slice();
                            crate::decode::scanning::apply_alternative_row_scanning_in_place(
                                &mut os, grid,
                            );
                        }
                        return Ok(CompactDecodeResult {
                            values,
                            validity_bitmap: None,
                            n_total: n_points,
                            n_valid,
                        });
                    }
                    if opts.apply_alternative_row_scan {
                        reverse_compact_alt_row_scan(&mut values, &mut lsb_bmp, grid);
                    }
                    return Ok(CompactDecodeResult {
                        values,
                        validity_bitmap: Some(lsb_bmp),
                        n_total: n_points,
                        n_valid,
                    });
                }
            }
        } else {
            let mut res = match unpacked.ints {
                ComplexInts::Const(rv) => match bitmap {
                    None => {
                        let mut values = CompactValues::with_len_zeroed(dtype, n_points);
                        values.as_output_slice().fill(rv);
                        CompactDecodeResult {
                            values,
                            validity_bitmap: None,
                            n_total: n_points,
                            n_valid: n_points,
                        }
                    }
                    Some(bmp) => {
                        let (lsb_bmp, n_valid) = msb_bitmap_to_lsb(bmp.bytes, n_points)?;
                        let mut values = CompactValues::with_len_zeroed(dtype, n_valid);
                        values.as_output_slice().fill(rv);
                        CompactDecodeResult {
                            values,
                            validity_bitmap: if n_valid == n_points {
                                None
                            } else {
                                Some(lsb_bmp)
                            },
                            n_total: n_points,
                            n_valid,
                        }
                    }
                },
                ComplexInts::I64(sec_val) => compact_complex_i64(
                    &sec_val,
                    unpacked.bin_scale,
                    unpacked.ref_val,
                    unpacked.dec_scale,
                    true,
                    bitmap,
                    n_points,
                    dtype,
                )?,
                ComplexInts::I128(sec_val) => compact_complex_i128(
                    &sec_val,
                    unpacked.bin_scale,
                    unpacked.ref_val,
                    unpacked.dec_scale,
                    true,
                    bitmap,
                    n_points,
                    dtype,
                )?,
            };
            if opts.apply_alternative_row_scan {
                if let Some(bmp) = res.validity_bitmap.as_mut() {
                    reverse_compact_alt_row_scan(&mut res.values, bmp, grid);
                } else {
                    let mut os = res.values.as_output_slice();
                    crate::decode::scanning::apply_alternative_row_scanning_in_place(&mut os, grid);
                }
            }
            return Ok(res);
        }
    }

    if drt == 200 || (drt == 1 && tpl.len() >= 10 && tpl[9] == 1) {
        let mut dense = CompactValues::with_len_zeroed(dtype, n_points);
        {
            let mut os = dense.as_output_slice();
            let dense_opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: opts.apply_alternative_row_scan,
            };
            decode_submessage(data, sub, grid, dense_opts, &mut os)?;
        }
        return Ok(compact_from_dense_nan(dense, n_points));
    }

    let (partial, done) = precheck_compact_bitmap(data, sub, grid, opts, dtype, bitmap)?;
    if let Some(res) = done {
        return Ok(res);
    }
    let Some((mut lsb_bmp, n_valid)) = partial else {
        return Err(DecodeError::InvalidData {
            msg: "missing partial bitmap state after precheck".to_string(),
        });
    };

    let mut values = CompactValues::with_len_zeroed(dtype, n_valid);
    let mut boustro = false;
    {
        let mut os = values.as_output_slice();
        match drt {
            0 => {
                if tpl.len() < 10 {
                    return Err(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 Template 5.0 shorter than 10 bytes",
                    });
                }
                let ref_val = f32_be(&tpl[0..4]) as f64;
                let bin_scale = signed2(&tpl[4..6]) as i32;
                let dec_scale = signed2(&tpl[6..8]) as i32;
                let bpv = tpl[8];
                let s = codes_pow2(bin_scale);
                let d = codes_pow10(-dec_scale as i64);
                unpack_simple_into(
                    payload,
                    bpv,
                    n_valid,
                    ref_val,
                    s,
                    d,
                    None,
                    f64::NAN,
                    &mut os,
                )?;
            }
            1 => {
                decode_grib2_matrix(tpl, payload, sub, n_valid, None, f64::NAN, &mut os)?;
            }
            4 => {
                if tpl.is_empty() {
                    return Err(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 Template 5.4 missing precision byte",
                    });
                }
                decode_ieee_slice(payload, tpl[0], n_valid, None, f64::NAN, &mut os)?;
            }
            40 | 40000 => {
                decode_grib2_jpeg2000_inner(
                    tpl,
                    payload,
                    sub,
                    n_valid,
                    n_points,
                    None,
                    f64::NAN,
                    &mut os,
                )?;
            }
            41 | 40010 => {
                decode_grib2_png_inner(
                    tpl,
                    payload,
                    sub,
                    n_valid,
                    n_points,
                    None,
                    f64::NAN,
                    &mut os,
                )?;
            }
            42 => {
                decode_grib2_ccsds(tpl, payload, sub, n_valid, None, f64::NAN, &mut os)?;
            }
            61 => {
                decode_grib2_log_simple(tpl, payload, sub, n_valid, None, f64::NAN, &mut os)?;
            }
            50001 | 50002 => {
                boustro = decode_grib2_second_order_inner(
                    tpl,
                    drt,
                    payload,
                    sub,
                    grid,
                    n_valid,
                    None,
                    f64::NAN,
                    false,
                    &mut os,
                )?;
            }
            _ => {
                let mut dense = CompactValues::with_len_zeroed(dtype, n_points);
                {
                    let mut dense_os = dense.as_output_slice();
                    let dense_opts = DecodeOptions {
                        missing_value: f64::NAN,
                        apply_alternative_row_scan: opts.apply_alternative_row_scan,
                    };
                    decode_submessage(data, sub, grid, dense_opts, &mut dense_os)?;
                }
                return Ok(compact_from_dense_nan(dense, n_points));
            }
        }
    }

    if boustro {
        reverse_compact_boustrophedonic(&mut values, &mut lsb_bmp, grid);
    }
    if opts.apply_alternative_row_scan {
        reverse_compact_alt_row_scan(&mut values, &mut lsb_bmp, grid);
    }

    Ok(CompactDecodeResult {
        values,
        validity_bitmap: Some(lsb_bmp),
        n_total: n_points,
        n_valid,
    })
}

/// Decode one [`SubmessageRef`] directly into Arrow `[validity_bitmap, dense_values]` buffers.
pub fn decode_submessage_arrow(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    dtype: CompactDtype,
) -> Result<ArrowDecodeResult, DecodeError> {
    let n_points = decoded_value_count(data, sub, grid);
    let bmp_opt = submessage_bitmap(data, sub)?;
    let special_missing = has_embedded_missing_or_secondary_bmp(data, sub).unwrap_or(false);

    if bmp_opt.is_none() && !special_missing {
        let mut values = CompactValues::with_len_zeroed(dtype, n_points);
        let mut os = values.as_output_slice();
        decode_submessage(data, sub, grid, opts, &mut os)?;
        return Ok(ArrowDecodeResult {
            values,
            validity_bitmap: None,
            n_total: n_points,
            null_count: 0,
        });
    }

    if let Some(bmp) = bmp_opt {
        if !special_missing && n_points == grid.number_of_points {
            let (mut lsb_bmp, n_valid) = msb_bitmap_to_lsb(bmp.bytes, n_points)?;
            let mut values = CompactValues::with_len_zeroed(dtype, n_points);
            {
                let mut os = values.as_output_slice();
                let dense_opts = DecodeOptions {
                    missing_value: f64::NAN,
                    apply_alternative_row_scan: opts.apply_alternative_row_scan,
                };
                decode_submessage(data, sub, grid, dense_opts, &mut os)?;
            }
            if n_valid == n_points {
                return Ok(ArrowDecodeResult {
                    values,
                    validity_bitmap: None,
                    n_total: n_points,
                    null_count: 0,
                });
            }
            if is_boustrophedonic_active(data, sub) {
                reverse_validity_boustrophedonic(&mut lsb_bmp, grid);
            }
            if opts.apply_alternative_row_scan {
                reverse_validity_alt_row_scan(&mut lsb_bmp, grid);
            }
            return Ok(ArrowDecodeResult {
                values,
                validity_bitmap: Some(lsb_bmp),
                n_total: n_points,
                null_count: n_points - n_valid,
            });
        }
    }

    Ok(decode_submessage_compact(data, sub, grid, opts, dtype)?.into_arrow_result(f64::NAN))
}

fn slice_compact_ranges(full: &CompactDecodeResult, ranges: &[RangeSpec]) -> CompactDecodeResult {
    let dtype = full.values.dtype();
    let total_req: usize = ranges.iter().map(|r| r.len).sum();
    if total_req == 0 {
        return CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: None,
            n_total: 0,
            n_valid: 0,
        };
    }
    let Some(src_bmp) = full.validity_bitmap.as_deref() else {
        let mut values = CompactValues::with_capacity(dtype, total_req);
        for &r in ranges {
            if r.len > 0 {
                values.extend_from_slice_range(&full.values, r.start, r.start + r.len);
            }
        }
        return CompactDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            n_valid: total_req,
        };
    };

    let mut values = CompactValues::with_capacity(dtype, total_req.min(full.n_valid));
    let mut out_bmp = vec![0u8; total_req.div_ceil(8)];
    let mut out_bit = 0usize;
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        let v_start = count_ones_lsb_range(src_bmp, 0, r.start);
        let v_len = count_ones_lsb_range(src_bmp, r.start, r.len);
        values.extend_from_slice_range(&full.values, v_start, v_start + v_len);
        for k in 0..r.len {
            if get_bit_lsb(src_bmp, r.start + k) {
                set_bit_lsb(&mut out_bmp, out_bit);
            }
            out_bit += 1;
        }
    }
    let n_valid = values.len();
    let validity_bitmap = if n_valid == total_req {
        None
    } else {
        Some(out_bmp)
    };
    CompactDecodeResult {
        values,
        validity_bitmap,
        n_total: total_req,
        n_valid,
    }
}

fn decode_complex_ranges_compact(
    idx: &ComplexGroupIndex,
    payload: &[u8],
    n_vals: usize,
    ranges: &[RangeSpec],
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    let total_req = validate_ranges(ranges, n_vals, usize::MAX)?;
    if total_req == 0 {
        return Ok(CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: None,
            n_total: 0,
            n_valid: 0,
        });
    }
    if idx.ngroups == 0 {
        let mut values = CompactValues::with_len_zeroed(dtype, total_req);
        values.as_output_slice().fill(idx.ref_val);
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            n_valid: total_req,
        });
    }
    if idx.missing_mgmt == 0 {
        let mut values = CompactValues::with_len_zeroed(dtype, total_req);
        let mut os = values.as_output_slice();
        crate::decode::decode_complex_ranges(idx, payload, n_vals, f64::NAN, ranges, &mut os)?;
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            n_valid: total_req,
        });
    }

    if idx.order_spd == 0 {
        let buf_vals = &payload[idx.hdr_bytes..];
        let total_coded = *idx.group_starts.last().unwrap_or(&0);
        let mut values = CompactValues::with_capacity(dtype, total_req);
        let mut validity = vec![0u8; total_req.div_ceil(8)];
        let mut out_idx = 0usize;

        for &req in ranges {
            if req.len == 0 {
                continue;
            }
            if req.start >= total_coded {
                // Missing-mgmt != 0 with 0 raw coded values still produces valid ref_val in decode_complex_ranges
                let v =
                    scale_i64_sample(0, true, idx.ref_val, idx.bin_scale, idx.dec_scale, f64::NAN);
                for k in 0..req.len {
                    set_bit_lsb(&mut validity, out_idx + k);
                    values.push_f64(v);
                }
                out_idx += req.len;
                continue;
            }

            let mut written = if idx.is_wide() {
                for_each_complex_range_sample_i128(idx, buf_vals, req, |rel, xv| {
                    if xv != i128::MIN {
                        set_bit_lsb(&mut validity, out_idx + rel);
                        values.push_f64(scale_f64(
                            xv as f64,
                            idx.ref_val,
                            idx.bin_scale,
                            idx.dec_scale,
                        ));
                    }
                })?
            } else {
                for_each_complex_range_sample(idx, buf_vals, req, |rel, xv| {
                    if xv != i64::MAX {
                        set_bit_lsb(&mut validity, out_idx + rel);
                        values.push_f64(scale_f64(
                            xv as f64,
                            idx.ref_val,
                            idx.bin_scale,
                            idx.dec_scale,
                        ));
                    }
                })?
            };

            while written < req.len {
                let v =
                    scale_i64_sample(0, true, idx.ref_val, idx.bin_scale, idx.dec_scale, f64::NAN);
                set_bit_lsb(&mut validity, out_idx + written);
                values.push_f64(v);
                written += 1;
            }
            out_idx += req.len;
        }

        let n_valid = values.len();
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: if n_valid == total_req {
                None
            } else {
                Some(validity)
            },
            n_total: total_req,
            n_valid,
        });
    }

    // Template 5.3 with missing_mgmt != 0: decode requested ranges with NaN missing sentinel, then compact.
    let mut dense = CompactValues::with_len_zeroed(dtype, total_req);
    {
        let mut os = dense.as_output_slice();
        crate::decode::decode_complex_ranges(idx, payload, n_vals, f64::NAN, ranges, &mut os)?;
    }
    Ok(compact_from_dense_nan(dense, total_req))
}

/// Decode requested logical grid-point `ranges` of one submessage into compact valid values
/// plus an optional LSB-first Arrow validity bitmap, using `JumpPlan` skipping.
pub fn decode_grib_ranges_compact(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    dtype: CompactDtype,
) -> Result<CompactDecodeResult, DecodeError> {
    let n_points = decoded_value_count(data, sub, grid);
    let total_req = validate_ranges(ranges, n_points, usize::MAX)?;
    if total_req == 0 {
        return Ok(CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: None,
            n_total: 0,
            n_valid: 0,
        });
    }

    let owned_plan;
    let active_plan = match plan {
        Some(p) => p,
        None => {
            owned_plan = build_jump_plan(data, sub, grid)?;
            &owned_plan
        }
    };

    if matches!(active_plan, JumpPlan::FullFallback) {
        let full = decode_submessage_compact(data, sub, grid, opts, dtype)?;
        return Ok(slice_compact_ranges(&full, ranges));
    }

    let bmp_opt = submessage_bitmap(data, sub)?;
    let needs_alt_scan = opts.apply_alternative_row_scan && alt_row_scan_dims(grid).is_some();

    let is_complex_missing = matches!(active_plan, JumpPlan::Complex(c) if c.missing_mgmt != 0);
    let is_dummy_simple = matches!(active_plan, JumpPlan::Simple { is_dummy: true, .. });

    if is_dummy_simple {
        return Ok(CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: Some(vec![0u8; total_req.div_ceil(8)]),
            n_total: total_req,
            n_valid: 0,
        });
    }

    if bmp_opt.is_none() && !needs_alt_scan {
        if let JumpPlan::Complex(complex_idx) = active_plan {
            if is_complex_missing {
                let sec7 = sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data);
                return decode_complex_ranges_compact(
                    complex_idx,
                    &sec7[5..],
                    n_points,
                    ranges,
                    dtype,
                );
            }
        }
        let mut values = CompactValues::with_len_zeroed(dtype, total_req);
        let mut os = values.as_output_slice();
        crate::decode::decode_grib_ranges(
            data,
            sub,
            grid,
            Some(active_plan),
            opts,
            ranges,
            &mut os,
        )?;
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            n_valid: total_req,
        });
    }

    let segs = match active_plan {
        crate::decode::jump::JumpPlan::SecondOrder(so) => {
            crate::decode::second_order::expand_logical_ranges_with_boustro(
                ranges,
                grid,
                opts.apply_alternative_row_scan,
                so.boustrophedonic(),
            )
        }
        _ => expand_logical_ranges(ranges, grid, opts.apply_alternative_row_scan),
    };
    let Some(bmp) = bmp_opt else {
        // No bitmap, only `needs_alt_scan` is active.
        if let JumpPlan::Complex(complex_idx) = active_plan {
            if is_complex_missing {
                let sec7 = sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data);
                let phys_ranges: Vec<RangeSpec> = segs
                    .iter()
                    .map(|s| RangeSpec {
                        start: s.phys_start,
                        len: s.len,
                    })
                    .collect();
                let mut res = decode_complex_ranges_compact(
                    complex_idx,
                    &sec7[5..],
                    n_points,
                    &phys_ranges,
                    dtype,
                )?;
                if let Some(validity) = res.validity_bitmap.as_mut() {
                    let mut v_cursor = 0usize;
                    for s in &segs {
                        let seg_valid = count_ones_lsb_range(validity, s.out_offset, s.len);
                        if s.reverse {
                            reverse_bits_range_lsb(validity, s.out_offset, s.len);
                            if seg_valid > 1 {
                                res.values.reverse_range(v_cursor, v_cursor + seg_valid);
                            }
                        }
                        v_cursor += seg_valid;
                    }
                } else {
                    for s in &segs {
                        if s.reverse && s.len > 1 {
                            res.values.reverse_range(s.out_offset, s.out_offset + s.len);
                        }
                    }
                }
                return Ok(res);
            }
        }
        let mut values = CompactValues::with_len_zeroed(dtype, total_req);
        let mut os = values.as_output_slice();
        crate::decode::decode_grib_ranges(
            data,
            sub,
            grid,
            Some(active_plan),
            opts,
            ranges,
            &mut os,
        )?;
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            n_valid: total_req,
        });
    };

    // Bitmap is present: resolve BitmapJumpIndex without reallocating if cached on plan.
    let owned_bmp_idx;
    let bmp_idx = match active_plan {
        JumpPlan::Simple { bitmap, .. } | JumpPlan::Ieee { bitmap, .. } => match bitmap.as_ref() {
            Some(bi) => bi,
            None => {
                owned_bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                &owned_bmp_idx
            }
        },
        JumpPlan::Ccsds(c) => match c.bitmap.as_ref() {
            Some(bi) => bi,
            None => {
                owned_bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                &owned_bmp_idx
            }
        },
        JumpPlan::Complex(c) => match c.bitmap.as_ref() {
            Some(bi) => bi,
            None => {
                owned_bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                &owned_bmp_idx
            }
        },
        JumpPlan::SecondOrder(so) => match so.bitmap.as_ref() {
            Some(bi) => bi,
            None => {
                owned_bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                &owned_bmp_idx
            }
        },
        JumpPlan::J2k(j2k) => match j2k.bitmap.as_ref() {
            Some(bi) => bi,
            None => {
                owned_bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                &owned_bmp_idx
            }
        },
        JumpPlan::FullFallback => unreachable!(),
    };

    let mut coded_ranges = Vec::with_capacity(segs.len());
    let mut total_coded = 0usize;
    for s in &segs {
        let c_start = bmp_idx.rank(&bmp, s.phys_start);
        let c_end = bmp_idx.rank(&bmp, s.phys_start + s.len);
        let c_len = c_end - c_start;
        coded_ranges.push(RangeSpec {
            start: c_start,
            len: c_len,
        });
        total_coded += c_len;
    }

    if total_coded == 0 {
        return Ok(CompactDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: Some(vec![0u8; total_req.div_ceil(8)]),
            n_total: total_req,
            n_valid: 0,
        });
    }

    let n_vals = bmp_idx.total_valid();
    let (coded_values, coded_validity) = match active_plan {
        JumpPlan::Simple {
            payload_offset,
            payload_len,
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            ..
        } => {
            let payload = &data[*payload_offset..*payload_offset + *payload_len];
            let mut v = CompactValues::with_len_zeroed(dtype, total_coded);
            let mut os = v.as_output_slice();
            unpack_simple_ranges(
                payload,
                *bpv,
                n_vals,
                *ref_val,
                *bin_scale,
                *dec_scale,
                &coded_ranges,
                &mut os,
            )?;
            (v, None)
        }
        JumpPlan::Ieee {
            payload_offset,
            payload_len,
            precision,
            ..
        } => {
            let payload = &data[*payload_offset..*payload_offset + *payload_len];
            let mut v = CompactValues::with_len_zeroed(dtype, total_coded);
            let mut os = v.as_output_slice();
            unpack_ieee_ranges(payload, *precision, n_vals, &coded_ranges, &mut os)?;
            (v, None)
        }
        JumpPlan::Ccsds(ccsds_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let mut v = CompactValues::with_len_zeroed(dtype, total_coded);
            let mut os = v.as_output_slice();
            ccsds_idx.decode_ranges(&sec7[5..], n_vals, &coded_ranges, &mut os)?;
            (v, None)
        }
        JumpPlan::Complex(complex_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let compact_coded = decode_complex_ranges_compact(
                complex_idx,
                &sec7[5..],
                n_vals,
                &coded_ranges,
                dtype,
            )?;
            (compact_coded.values, compact_coded.validity_bitmap)
        }
        JumpPlan::SecondOrder(so_idx) => {
            let sec_slice = if sub.edition == 1 {
                sub.sections[4]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB1 missing Section 4",
                    })?
                    .slice(data)
            } else {
                sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data)
            };
            let mut v = CompactValues::with_len_zeroed(dtype, total_coded);
            let mut os = v.as_output_slice();
            so_idx.decode_coded_ranges(sec_slice, n_vals, &coded_ranges, &mut os)?;
            (v, None)
        }
        JumpPlan::J2k(j2k_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let mut v = CompactValues::with_len_zeroed(dtype, total_coded);
            let mut os = v.as_output_slice();
            j2k_idx.decode_coded_ranges(&sec7[5..], &coded_ranges, &mut os)?;
            (v, None)
        }
        JumpPlan::FullFallback => unreachable!(),
    };

    let mut validity = vec![0u8; total_req.div_ceil(8)];
    if let Some(c_bmp) = coded_validity {
        let mut values = CompactValues::with_capacity(dtype, coded_values.len());
        let mut c_idx = 0usize;
        let mut v_idx = 0usize;
        for s in &segs {
            let v_start = values.len();
            for k in 0..s.len {
                if bmp.is_valid(s.phys_start + k) {
                    if get_bit_lsb(&c_bmp, c_idx) {
                        let out_pos = if s.reverse {
                            s.out_offset + (s.len - 1 - k)
                        } else {
                            s.out_offset + k
                        };
                        set_bit_lsb(&mut validity, out_pos);
                        values.extend_from_slice_range(&coded_values, v_idx, v_idx + 1);
                        v_idx += 1;
                    }
                    c_idx += 1;
                }
            }
            if s.reverse && values.len() - v_start > 1 {
                values.reverse_range(v_start, values.len());
            }
        }
        let n_valid = values.len();
        return Ok(CompactDecodeResult {
            values,
            validity_bitmap: if n_valid == total_req {
                None
            } else {
                Some(validity)
            },
            n_total: total_req,
            n_valid,
        });
    }

    let mut values = coded_values;
    let mut v_cursor = 0usize;
    for s in &segs {
        let v_start = v_cursor;
        for k in 0..s.len {
            if bmp.is_valid(s.phys_start + k) {
                let out_pos = if s.reverse {
                    s.out_offset + (s.len - 1 - k)
                } else {
                    s.out_offset + k
                };
                set_bit_lsb(&mut validity, out_pos);
                v_cursor += 1;
            }
        }
        if s.reverse && v_cursor - v_start > 1 {
            values.reverse_range(v_start, v_cursor);
        }
    }

    let n_valid = values.len();
    Ok(CompactDecodeResult {
        values,
        validity_bitmap: if n_valid == total_req {
            None
        } else {
            Some(validity)
        },
        n_total: total_req,
        n_valid,
    })
}

/// Decode requested logical grid-point `ranges` directly into Arrow `[validity_bitmap, dense_values]`.
pub fn decode_grib_ranges_arrow(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    dtype: CompactDtype,
) -> Result<ArrowDecodeResult, DecodeError> {
    let n_points = decoded_value_count(data, sub, grid);
    let total_req = validate_ranges(ranges, n_points, usize::MAX)?;
    if total_req == 0 {
        return Ok(ArrowDecodeResult {
            values: CompactValues::empty(dtype),
            validity_bitmap: None,
            n_total: 0,
            null_count: 0,
        });
    }

    let owned_plan;
    let active_plan = match plan {
        Some(p) => p,
        None => {
            owned_plan = build_jump_plan(data, sub, grid)?;
            &owned_plan
        }
    };

    let bmp_opt = submessage_bitmap(data, sub)?;
    let is_complex_missing = matches!(active_plan, JumpPlan::Complex(c) if c.missing_mgmt != 0);
    let is_dummy_simple = matches!(active_plan, JumpPlan::Simple { is_dummy: true, .. });

    if !matches!(active_plan, JumpPlan::FullFallback)
        && bmp_opt.is_none()
        && !is_complex_missing
        && !is_dummy_simple
    {
        let mut values = CompactValues::with_len_zeroed(dtype, total_req);
        let mut os = values.as_output_slice();
        crate::decode::decode_grib_ranges(
            data,
            sub,
            grid,
            Some(active_plan),
            opts,
            ranges,
            &mut os,
        )?;
        return Ok(ArrowDecodeResult {
            values,
            validity_bitmap: None,
            n_total: total_req,
            null_count: 0,
        });
    }

    Ok(
        decode_grib_ranges_compact(data, sub, grid, Some(active_plan), opts, ranges, dtype)?
            .into_arrow_result(f64::NAN),
    )
}

/// Prefetch and decode a slice of submessage indices into Arrow buffers in parallel.
///
/// Honors `crate::parallel::run_with_scoped_threads`, preserves exact `msg_indices` order,
/// avoids Rayon dispatch when `msg_indices.len() <= 1`, and reports the lowest-index error
/// deterministically when one or more submessages fail to decode.
pub fn decode_submessage_arrow_batch(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    msg_indices: &[usize],
    opts: DecodeOptions,
    dtype: CompactDtype,
) -> Result<Vec<ArrowDecodeResult>, DecodeError> {
    if msg_indices.is_empty() {
        return Ok(Vec::new());
    }
    let subs = file.submessages();
    let decode_one = |msg_idx: usize| -> Result<ArrowDecodeResult, DecodeError> {
        let meta = metas.get(msg_idx).ok_or_else(|| DecodeError::InvalidData {
            msg: format!(
                "submessage index {msg_idx} out of range (len={})",
                metas.len()
            ),
        })?;
        let file_idx = match orig_indices {
            Some(map) => *map.get(msg_idx).ok_or_else(|| DecodeError::InvalidData {
                msg: format!(
                    "orig_indices index {msg_idx} out of range (len={})",
                    map.len()
                ),
            })?,
            None => msg_idx,
        };
        let sub = subs.get(file_idx).ok_or_else(|| DecodeError::InvalidData {
            msg: format!("file submessage index {file_idx} out of range"),
        })?;
        file.prefetch_submessage_index(file_idx);
        decode_submessage_arrow(
            file.submessage_bytes(file_idx),
            sub,
            &meta.grid,
            opts,
            dtype,
        )
    };

    if msg_indices.len() == 1 {
        return Ok(vec![decode_one(msg_indices[0])?]);
    }

    crate::parallel::run_with_scoped_threads(|| {
        crate::parallel::par_try_collect(msg_indices.len(), 1, |i| decode_one(msg_indices[i]))
    })
}

/// Resolve or build cached [`JumpPlan`] entries and decode requested `ranges` across multiple
/// submessages into Arrow buffers in parallel.
///
/// Honors `crate::parallel::run_with_scoped_threads`, preserves exact `msg_indices` order,
/// avoids Rayon dispatch when `msg_indices.len() <= 1`, and reports the lowest-index error
/// deterministically when one or more submessages fail to decode.
#[expect(
    clippy::too_many_arguments,
    reason = "public batch Arrow range decoder takes file backing, metadata, cached jump plans, message indices, decode options, ranges, and target dtype"
)]
pub fn decode_grib_ranges_arrow_batch(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    dtype: CompactDtype,
) -> Result<Vec<ArrowDecodeResult>, DecodeError> {
    if msg_indices.is_empty() {
        return Ok(Vec::new());
    }
    let subs = file.submessages();
    let decode_one = |msg_idx: usize| -> Result<ArrowDecodeResult, DecodeError> {
        let plan = get_or_build_jump_plan(file, metas, orig_indices, plans, msg_idx)?;
        let file_idx = match orig_indices {
            Some(map) => map[msg_idx],
            None => msg_idx,
        };
        let sub = &subs[file_idx];
        decode_grib_ranges_arrow(
            file.submessage_bytes(file_idx),
            sub,
            &metas[msg_idx].grid,
            Some(plan),
            opts,
            ranges,
            dtype,
        )
    };

    if msg_indices.len() == 1 {
        return Ok(vec![decode_one(msg_indices[0])?]);
    }

    crate::parallel::run_with_scoped_threads(|| {
        crate::parallel::par_try_collect(msg_indices.len(), 1, |i| decode_one(msg_indices[i]))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        encode_grib1_message, encode_grib2_message, Grib1EncodeSpec, Grib2EncodeSpec, GridSpec,
        InputValues, PackingSpec,
    };
    use crate::header::{extract_submessage_grid, GribFile};

    fn regular_grid_spec(ni: u32, nj: u32, alt_scan: bool) -> GridSpec {
        GridSpec::RegularLl {
            ni,
            nj,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(1.0),
            dj: Some(1.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: alt_scan,
            uv_relative_to_grid: false,
        }
    }

    #[test]
    fn msb_to_lsb_bitmap_roundtrip_and_tail_mask() {
        // Points 0, 2, 7, 9 valid out of 10 points
        // Byte 0 MSB: 1010_0001 = 0xA1 -> LSB: 1000_0101 = 0x85
        // Byte 1 MSB: 01_111111 (junk in lower 6 bits) -> masked 0100_0000 -> LSB: 0000_0010 = 0x02
        let msb = [0xA1u8, 0x7Fu8];
        let (lsb, n_valid) = msb_bitmap_to_lsb(&msb, 10).unwrap();
        assert_eq!(n_valid, 4);
        assert_eq!(lsb, vec![0x85u8, 0x02u8]);
        for i in 0..10 {
            let expected = matches!(i, 0 | 2 | 7 | 9);
            assert_eq!(get_bit_lsb(&lsb, i), expected, "bit {i}");
        }
    }

    #[test]
    fn compact_grib2_simple_bitmap_and_alt_scan_matches_dense() {
        let ni = 4u32;
        let nj = 3u32;
        let n = (ni * nj) as usize;
        let vals = vec![
            1.0,
            f64::NAN,
            3.0,
            4.0, // row 0
            5.0,
            6.0,
            f64::NAN,
            8.0, // row 1 (odd!)
            f64::NAN,
            10.0,
            11.0,
            f64::NAN, // row 2
        ];
        let spec = Grib2EncodeSpec {
            grid: regular_grid_spec(ni, nj, true),
            ..Default::default()
        };
        let packing = PackingSpec::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        };
        let msg = encode_grib2_message(InputValues::F64(&vals), &spec, packing).unwrap();
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let grid = extract_submessage_grid(gf.as_bytes(), sub);

        for alt_scan in [false, true] {
            let opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: alt_scan,
            };
            let mut dense = vec![0.0_f64; n];
            decode_submessage(
                gf.submessage_bytes(0),
                sub,
                &grid,
                opts,
                &mut OutputSlice::F64(&mut dense),
            )
            .unwrap();

            let compact = decode_submessage_compact(
                gf.submessage_bytes(0),
                sub,
                &grid,
                opts,
                CompactDtype::F64,
            )
            .unwrap();
            assert_eq!(compact.n_total, n);
            assert_eq!(compact.n_valid, 8);
            assert_eq!(compact.values.len(), 8);
            let arrow = compact.into_arrow_result(f64::NAN);
            let bmp = arrow.validity_bitmap.as_ref().unwrap();
            let CompactValues::F64(arrow_vals) = arrow.values else {
                unreachable!();
            };
            for i in 0..n {
                if dense[i].is_nan() {
                    assert!(!get_bit_lsb(bmp, i));
                } else {
                    assert!(get_bit_lsb(bmp, i));
                    assert_eq!(arrow_vals[i], dense[i]);
                }
            }
        }
    }

    #[test]
    fn compact_grib2_complex_missing_and_ranges_match_dense() {
        let ni = 6u32;
        let nj = 4u32;
        let n = (ni * nj) as usize;
        let mut vals = vec![0.0_f64; n];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = if i % 5 == 0 || i == 1 || i == n - 1 {
                f64::NAN
            } else {
                270.0 + (i as f64) * 0.5
            };
        }
        let spec = Grib2EncodeSpec {
            grid: regular_grid_spec(ni, nj, false),
            ..Default::default()
        };
        let packing = PackingSpec::Complex {
            bits_per_value: 16,
            decimal_scale_factor: 1,
            spatial_diff_order: 2,
        };
        let msg = encode_grib2_message(InputValues::F64(&vals), &spec, packing).unwrap();
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let grid = extract_submessage_grid(gf.as_bytes(), sub);
        let opts = DecodeOptions::default();

        let ranges = [
            RangeSpec { start: 2, len: 9 },
            RangeSpec { start: 15, len: 9 },
        ];
        let mut dense_ranges = vec![0.0_f64; 18];
        crate::decode::decode_grib_ranges(
            gf.submessage_bytes(0),
            sub,
            &grid,
            None,
            opts,
            &ranges,
            &mut OutputSlice::F64(&mut dense_ranges),
        )
        .unwrap();

        let compact = decode_grib_ranges_compact(
            gf.submessage_bytes(0),
            sub,
            &grid,
            None,
            opts,
            &ranges,
            CompactDtype::F64,
        )
        .unwrap();
        let arrow = compact.into_arrow_result(f64::NAN);
        let bmp = arrow.validity_bitmap.as_ref().unwrap();
        let CompactValues::F64(arrow_vals) = arrow.values else {
            unreachable!();
        };
        for i in 0..18 {
            if dense_ranges[i].is_nan() {
                assert!(!get_bit_lsb(bmp, i));
            } else {
                assert!(get_bit_lsb(bmp, i));
                assert_eq!(arrow_vals[i], dense_ranges[i]);
            }
        }
    }

    #[test]
    fn compact_grib1_bitmap_matches_dense() {
        let ni = 4u32;
        let nj = 3u32;
        let n = (ni * nj) as usize;
        let vals = vec![
            280.0,
            f64::NAN,
            282.0,
            283.0,
            284.0,
            285.0,
            f64::NAN,
            287.0,
            288.0,
            289.0,
            290.0,
            f64::NAN,
        ];
        let spec = Grib1EncodeSpec {
            grid: regular_grid_spec(ni, nj, false),
            ..Default::default()
        };
        let msg = encode_grib1_message(InputValues::F64(&vals), &spec, 16, 0).unwrap();
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let grid = extract_submessage_grid(gf.as_bytes(), sub);
        let opts = DecodeOptions::default();

        let mut dense = vec![0.0_f64; n];
        decode_submessage(
            gf.submessage_bytes(0),
            sub,
            &grid,
            opts,
            &mut OutputSlice::F64(&mut dense),
        )
        .unwrap();

        let compact =
            decode_submessage_compact(gf.submessage_bytes(0), sub, &grid, opts, CompactDtype::F32)
                .unwrap();
        assert_eq!(compact.n_total, n);
        assert_eq!(compact.n_valid, 9);
        assert!(compact.validity_bitmap.is_some());
        let arrow =
            decode_submessage_arrow(gf.submessage_bytes(0), sub, &grid, opts, CompactDtype::F64)
                .unwrap();
        let bmp = arrow.validity_bitmap.as_ref().unwrap();
        let CompactValues::F64(arrow_vals) = arrow.values else {
            unreachable!();
        };
        for i in 0..n {
            if dense[i].is_nan() {
                assert!(!get_bit_lsb(bmp, i));
            } else {
                assert!(get_bit_lsb(bmp, i));
                assert_eq!(arrow_vals[i], dense[i]);
            }
        }
    }

    #[test]
    fn compact_bitmapped_padded_png_and_j2k_match_dense() {
        use crate::encode::sections::{
            build_section0, build_section1, build_section3, build_section4, Grib2EncodeSpec,
            GridSpec,
        };

        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 2,
                nj: 2,
                lat_first: 10.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 10.0,
                di: Some(10.0),
                dj: Some(10.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };
        let s1 = build_section1(&spec);
        let s3 = build_section3(&spec).unwrap();
        let s4 = build_section4(&spec).unwrap();

        // Build padded 2x2 PNG message (n_valid=3, n_points=4)
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[10, 20, 30, 0]).unwrap();
        }
        // Build padded 2x2 20-bit J2K message (n_valid=3, n_points=4)
        let j2k_bytes =
            crate::j2k::encode_j2k_u32(&[100, 200, 300, 0], 2, 2, 20, false, 255).unwrap();

        for (drt, bpv, payload, expected) in [
            (41u16, 8u8, png_bytes, vec![10.0_f64, 20.0, 30.0]),
            (40u16, 20u8, j2k_bytes, vec![100.0_f64, 200.0, 300.0]),
        ] {
            let mut msg = vec![0u8; 16];
            msg.extend_from_slice(&s1);
            msg.extend_from_slice(&s3);
            msg.extend_from_slice(&s4);

            let mut s5 = vec![0u8; if drt == 41 { 21 } else { 23 }];
            let s5_len = s5.len() as u32;
            s5[0..4].copy_from_slice(&s5_len.to_be_bytes());
            s5[4] = 5;
            s5[5..9].copy_from_slice(&3u32.to_be_bytes());
            s5[9..11].copy_from_slice(&drt.to_be_bytes());
            s5[19] = bpv;
            if drt == 40 {
                s5[20] = 0; // lossless
                s5[21] = 255;
            }
            msg.extend_from_slice(&s5);

            // Section 6: bitmap 0b1110_0000 (first 3 valid, 4th missing)
            msg.extend_from_slice(&[0, 0, 0, 7, 6, 0, 0b1110_0000]);

            let s7_len = (5 + payload.len()) as u32;
            msg.extend_from_slice(&s7_len.to_be_bytes());
            msg.push(7);
            msg.extend_from_slice(&payload);
            msg.extend_from_slice(b"7777");
            let total_len = msg.len() as u64;
            msg[0..16].copy_from_slice(&build_section0(0, total_len));

            let gf = GribFile::from_bytes(msg);
            let sub = &gf.submessages()[0];
            let grid = extract_submessage_grid(gf.as_bytes(), sub);
            let opts = DecodeOptions::default();

            let mut dense = vec![0.0_f64; 4];
            decode_submessage(
                gf.submessage_bytes(0),
                sub,
                &grid,
                opts,
                &mut OutputSlice::F64(&mut dense),
            )
            .unwrap();
            assert_eq!(&dense[..3], expected.as_slice());
            assert!(dense[3].is_nan());

            let compact = decode_submessage_compact(
                gf.submessage_bytes(0),
                sub,
                &grid,
                opts,
                CompactDtype::F64,
            )
            .unwrap();
            assert_eq!(compact.n_total, 4);
            assert_eq!(compact.n_valid, 3);
            let CompactValues::F64(cvals) = compact.values else {
                unreachable!();
            };
            assert_eq!(cvals, expected);
        }
    }

    fn build_multi_message_fixture(n_msgs: usize) -> (GribFile, Vec<SubmessageMeta>) {
        let ni = 8u32;
        let nj = 6u32;
        let n = (ni * nj) as usize;
        let mut raw = Vec::new();
        for m in 0..n_msgs {
            let mut vals: Vec<f64> = (0..n)
                .map(|i| 250.0 + m as f64 * 5.0 + i as f64 * 0.25)
                .collect();
            if m % 2 == 0 {
                vals[0] = f64::NAN;
                vals[7] = f64::NAN;
                vals[n - 1] = f64::NAN;
            }
            let spec = Grib2EncodeSpec {
                grid: regular_grid_spec(ni, nj, false),
                ..Default::default()
            };
            let packing = PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            };
            let msg = encode_grib2_message(InputValues::F64(&vals), &spec, packing).unwrap();
            raw.extend_from_slice(&msg);
        }
        let gf = GribFile::from_bytes(raw);
        let reg = gribx_registry::Registry::global();
        let metas: Vec<SubmessageMeta> = gf
            .submessages()
            .iter()
            .enumerate()
            .map(|(i, sub)| {
                crate::header::extract_submessage_meta(
                    gf.submessage_bytes(i),
                    sub,
                    reg,
                    false,
                    false,
                )
            })
            .collect();
        (gf, metas)
    }

    fn assert_arrow_result_bit_exact(a: &ArrowDecodeResult, b: &ArrowDecodeResult) {
        assert_eq!(a.n_total, b.n_total);
        assert_eq!(a.null_count, b.null_count);
        assert_eq!(a.validity_bitmap, b.validity_bitmap);
        match (&a.values, &b.values) {
            (CompactValues::F32(va), CompactValues::F32(vb)) => {
                assert_eq!(va.len(), vb.len());
                for (i, (&x, &y)) in va.iter().zip(vb.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "f32 bit mismatch at {i}");
                }
            }
            (CompactValues::F64(va), CompactValues::F64(vb)) => {
                assert_eq!(va.len(), vb.len());
                for (i, (&x, &y)) in va.iter().zip(vb.iter()).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "f64 bit mismatch at {i}");
                }
            }
            _ => panic!("mismatched CompactValues variants"),
        }
    }

    #[test]
    fn decode_submessage_arrow_batch_matches_serial_and_orig_indices() {
        let (gf, metas) = build_multi_message_fixture(8);
        let opts = DecodeOptions::default();

        for dtype in [CompactDtype::F32, CompactDtype::F64] {
            let empty = decode_submessage_arrow_batch(&gf, &metas, None, &[], opts, dtype).unwrap();
            assert!(empty.is_empty());

            let all_indices: Vec<usize> = (0..metas.len()).collect();
            let batch = decode_submessage_arrow_batch(&gf, &metas, None, &all_indices, opts, dtype)
                .unwrap();
            assert_eq!(batch.len(), metas.len());
            for (i, res) in batch.iter().enumerate() {
                let serial = decode_submessage_arrow(
                    gf.submessage_bytes(i),
                    &gf.submessages()[i],
                    &metas[i].grid,
                    opts,
                    dtype,
                )
                .unwrap();
                assert_arrow_result_bit_exact(res, &serial);
            }

            // Verify orig_indices remapping (reverse order)
            let orig: Vec<usize> = (0..metas.len()).rev().collect();
            let remapped_metas: Vec<SubmessageMeta> =
                orig.iter().map(|&idx| metas[idx].clone()).collect();
            let remapped = decode_submessage_arrow_batch(
                &gf,
                &remapped_metas,
                Some(&orig),
                &all_indices,
                opts,
                dtype,
            )
            .unwrap();
            for (i, res) in remapped.iter().enumerate() {
                let file_idx = orig[i];
                let serial = decode_submessage_arrow(
                    gf.submessage_bytes(file_idx),
                    &gf.submessages()[file_idx],
                    &metas[file_idx].grid,
                    opts,
                    dtype,
                )
                .unwrap();
                assert_arrow_result_bit_exact(res, &serial);
            }
        }
    }

    #[test]
    fn decode_grib_ranges_arrow_batch_matches_serial_and_caches_plans() {
        let (gf, metas) = build_multi_message_fixture(8);
        let opts = DecodeOptions::default();
        let ranges = [
            RangeSpec { start: 0, len: 5 },
            RangeSpec { start: 10, len: 6 },
            RangeSpec { start: 40, len: 8 },
        ];
        let all_indices: Vec<usize> = (0..metas.len()).collect();

        for dtype in [CompactDtype::F32, CompactDtype::F64] {
            let plans: Vec<OnceLock<Arc<JumpPlan>>> =
                (0..metas.len()).map(|_| OnceLock::new()).collect();
            let empty = decode_grib_ranges_arrow_batch(
                &gf,
                &metas,
                None,
                &plans,
                &[],
                opts,
                &ranges,
                dtype,
            )
            .unwrap();
            assert!(empty.is_empty());

            let batch = decode_grib_ranges_arrow_batch(
                &gf,
                &metas,
                None,
                &plans,
                &all_indices,
                opts,
                &ranges,
                dtype,
            )
            .unwrap();
            assert_eq!(batch.len(), metas.len());
            for (i, res) in batch.iter().enumerate() {
                assert!(plans[i].get().is_some(), "jump plan {i} should be cached");
                let serial = decode_grib_ranges_arrow(
                    gf.submessage_bytes(i),
                    &gf.submessages()[i],
                    &metas[i].grid,
                    plans[i].get().map(Arc::as_ref),
                    opts,
                    &ranges,
                    dtype,
                )
                .unwrap();
                assert_arrow_result_bit_exact(res, &serial);
            }
        }
    }

    #[test]
    fn arrow_batch_decoders_report_deterministic_first_error_and_respect_thread_cap() {
        let (gf, metas) = build_multi_message_fixture(6);
        let opts = DecodeOptions::default();
        let ranges = [RangeSpec { start: 0, len: 4 }];
        let plans: Vec<OnceLock<Arc<JumpPlan>>> =
            (0..metas.len()).map(|_| OnceLock::new()).collect();

        // Two distinct out-of-range errors at batch positions 2 and 4 -> position 2 (index 99) must win every time.
        let bad_indices = [0, 1, 99, 3, 123, 5];
        for _ in 0..8 {
            let err_sub = decode_submessage_arrow_batch(
                &gf,
                &metas,
                None,
                &bad_indices,
                opts,
                CompactDtype::F64,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err_sub.contains("99"),
                "expected lowest-index error (99), got: {err_sub}"
            );

            let err_rng = decode_grib_ranges_arrow_batch(
                &gf,
                &metas,
                None,
                &plans,
                &bad_indices,
                opts,
                &ranges,
                CompactDtype::F64,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err_rng.contains("99"),
                "expected lowest-index range error (99), got: {err_rng}"
            );
        }

        // Verify execution under an active scoped resource budget with max_threads=1.
        let _guard =
            crate::planner::ScopedBudgetGuard::push(crate::planner::ActiveResourceBudget {
                max_mem_bytes: None,
                num_workers: None,
                max_threads: Some(1),
                wavefront_bytes: None,
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                low_ram_ceiling_bytes: None,
                max_wavefront_bytes: None,
            });
        assert_eq!(crate::planner::scoped_thread_cap(), Some(1));
        let all_indices: Vec<usize> = (0..metas.len()).collect();
        let capped_sub =
            decode_submessage_arrow_batch(&gf, &metas, None, &all_indices, opts, CompactDtype::F32)
                .unwrap();
        let capped_rng = decode_grib_ranges_arrow_batch(
            &gf,
            &metas,
            None,
            &plans,
            &all_indices,
            opts,
            &ranges,
            CompactDtype::F32,
        )
        .unwrap();
        assert_eq!(capped_sub.len(), metas.len());
        assert_eq!(capped_rng.len(), metas.len());
    }

    #[test]
    fn grib1_matrix_arrow_decode_and_range_slice() {
        let raw_vals: Vec<u8> = (1u8..=16u8).collect();
        let msg = crate::test_support::build_grib1_matrix_message(&raw_vals, 2, 2);
        let gf = GribFile::from_bytes(msg);
        let reg = gribx_registry::Registry::default();
        let subs = gf.submessages();
        let meta =
            crate::header::extract_submessage_meta(gf.as_bytes(), &subs[0], &reg, false, false);

        let full = decode_submessage_arrow(
            gf.as_bytes(),
            &subs[0],
            &meta.grid,
            DecodeOptions::default(),
            CompactDtype::F64,
        )
        .unwrap();
        assert_eq!(full.n_total, 16);
        assert_eq!(full.null_count, 0);
        let CompactValues::F64(full_vals) = full.values else {
            panic!("expected F64 CompactValues");
        };
        assert_eq!(full_vals, (1..=16).map(f64::from).collect::<Vec<f64>>());

        let sliced = decode_grib_ranges_arrow(
            gf.as_bytes(),
            &subs[0],
            &meta.grid,
            None,
            DecodeOptions::default(),
            &[RangeSpec { start: 4, len: 4 }],
            CompactDtype::F64,
        )
        .unwrap();
        assert_eq!(sliced.n_total, 4);
        assert_eq!(sliced.null_count, 0);
        let CompactValues::F64(sliced_vals) = sliced.values else {
            panic!("expected F64 CompactValues");
        };
        assert_eq!(sliced_vals, vec![5.0, 6.0, 7.0, 8.0]);
    }
}
