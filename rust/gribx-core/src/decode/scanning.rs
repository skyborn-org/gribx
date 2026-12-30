//! Bitmap parsing, fused simple unpacking, boustrophedonic un-reordering,
//! and `cfgrib`-style `alternativeRowScanning` odd-row flip.

use crate::bitstream::{read_bits_unchecked, FastBitReader, OutputSlice};
use crate::error::DecodeError;
use crate::grid::GridInfo;

/// Bitmap slice (MSB-first per byte: bit `i` is `(bytes[i >> 3] >> (7 - (i & 7))) & 1 != 0`).
#[derive(Debug, Clone, Copy)]
pub struct BitmapRef<'a> {
    pub bytes: &'a [u8],
}

impl<'a> BitmapRef<'a> {
    #[inline]
    pub fn is_valid(&self, idx: usize) -> bool {
        let byte_idx = idx >> 3;
        if byte_idx >= self.bytes.len() {
            return false;
        }
        let shift = 7 - (idx & 7);
        ((self.bytes[byte_idx] >> shift) & 1) != 0
    }

    pub fn count_valid(&self, n_points: usize) -> Result<usize, DecodeError> {
        let need_bytes = n_points.div_ceil(8);
        if self.bytes.len() < need_bytes {
            return Err(DecodeError::Truncated {
                offset: self.bytes.len(),
                msg: "bitmap section shorter than numberOfPoints",
            });
        }
        let full_bytes = n_points >> 3;
        let rem_bits = n_points & 7;
        let mut count = 0usize;
        for &b in &self.bytes[..full_bytes] {
            count += b.count_ones() as usize;
        }
        if rem_bits > 0 {
            let mask = 0xffu8 << (8 - rem_bits);
            count += (self.bytes[full_bytes] & mask).count_ones() as usize;
        }
        Ok(count)
    }
}

/// Extract GRIB1 Section 3 bitmap if present.
pub fn grib1_bitmap<'a>(
    sec3: Option<&'a [u8]>,
    msg_offset: usize,
    msg_len: usize,
    sub_index: u32,
) -> Result<Option<BitmapRef<'a>>, DecodeError> {
    let Some(s3) = sec3 else {
        return Ok(None);
    };
    if s3.len() < 6 {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "GRIB1 Section 3 shorter than 6 bytes",
        });
    }
    let table_ref = u16::from_be_bytes([s3[4], s3[5]]);
    if table_ref != 0 {
        return Err(DecodeError::UnsupportedTemplate {
            edition: 1,
            packing_type: format!("predefined_bitmap_{table_ref}"),
            template: Some(table_ref),
            msg_offset,
            msg_len,
            sub_index,
        });
    }
    Ok(Some(BitmapRef { bytes: &s3[6..] }))
}

/// Extract GRIB2 Section 6 bitmap if present (`bitMapIndicator == 0`).
pub fn grib2_bitmap<'a>(
    sec6: Option<&'a [u8]>,
    msg_offset: usize,
    msg_len: usize,
    sub_index: u32,
) -> Result<Option<BitmapRef<'a>>, DecodeError> {
    let Some(s6) = sec6 else {
        return Ok(None);
    };
    if s6.len() < 6 {
        return Err(DecodeError::Truncated {
            offset: 0,
            msg: "GRIB2 Section 6 shorter than 6 bytes",
        });
    }
    let indicator = s6[5];
    match indicator {
        0 => Ok(Some(BitmapRef { bytes: &s6[6..] })),
        255 => Ok(None),
        ind => Err(DecodeError::UnsupportedTemplate {
            edition: 2,
            packing_type: format!("predefined_bitmap_{ind}"),
            template: Some(ind as u16),
            msg_offset,
            msg_len,
            sub_index,
        }),
    }
}

#[inline(always)]
pub(crate) fn read_packed_bits(packed: &[u8], bit_pos: &mut usize, width: usize) -> u64 {
    debug_assert!((1..=64).contains(&width));
    let bp = *bit_pos;
    *bit_pos = bp + width;
    let byte_idx = bp >> 3;
    let bit_off = bp & 7;
    if width <= 57 && byte_idx + 8 <= packed.len() {
        let word = u64::from_be_bytes([
            packed[byte_idx],
            packed[byte_idx + 1],
            packed[byte_idx + 2],
            packed[byte_idx + 3],
            packed[byte_idx + 4],
            packed[byte_idx + 5],
            packed[byte_idx + 6],
            packed[byte_idx + 7],
        ]);
        return (word << bit_off) >> (64 - width);
    }
    read_bits_unchecked(packed, bp, width)
}

pub(crate) trait FloatSlot: Copy {
    fn from_f64(v: f64) -> Self;
}

impl FloatSlot for f32 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl FloatSlot for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}

#[inline(always)]
pub(crate) fn scale_sample<T: FloatSlot, const UNIT_D: bool>(
    raw: f64,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
) -> T {
    let base = (raw * bin_scale) + ref_val;
    T::from_f64(if UNIT_D { base } else { base * dec_scale })
}

#[inline]
fn fill_constant_with_bitmap<T: FloatSlot>(
    dst: &mut [T],
    bmp: &[u8],
    n_points: usize,
    val: T,
    missing: T,
) {
    let full_bytes = n_points >> 3;
    for (dst8, &bmp_byte) in dst[..full_bytes * 8]
        .chunks_exact_mut(8)
        .zip(&bmp[..full_bytes])
    {
        if bmp_byte == 0xff {
            dst8.fill(val);
        } else if bmp_byte == 0x00 {
            dst8.fill(missing);
        } else {
            let mut mask = 0x80u8;
            for slot in dst8.iter_mut() {
                *slot = if (bmp_byte & mask) != 0 { val } else { missing };
                mask >>= 1;
            }
        }
    }
    let rem = n_points & 7;
    if rem > 0 {
        let bmp_byte = bmp[full_bytes];
        let mut mask = 0x80u8;
        for slot in &mut dst[full_bytes * 8..n_points] {
            *slot = if (bmp_byte & mask) != 0 { val } else { missing };
            mask >>= 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unpack_simple_bitmap_typed<T: FloatSlot, const UNIT_D: bool>(
    packed: &[u8],
    bmp: &[u8],
    width: usize,
    n_points: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    missing_value: f64,
    dst: &mut [T],
) {
    let missing = T::from_f64(missing_value);
    let mut bit_pos = 0usize;
    let full_bytes = n_points >> 3;
    for (dst8, &bmp_byte) in dst[..full_bytes * 8]
        .chunks_exact_mut(8)
        .zip(&bmp[..full_bytes])
    {
        if bmp_byte == 0xff {
            for slot in dst8.iter_mut() {
                let raw = read_packed_bits(packed, &mut bit_pos, width) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            }
        } else if bmp_byte == 0x00 {
            dst8.fill(missing);
        } else {
            let mut mask = 0x80u8;
            for slot in dst8.iter_mut() {
                if (bmp_byte & mask) != 0 {
                    let raw = read_packed_bits(packed, &mut bit_pos, width) as f64;
                    *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
                } else {
                    *slot = missing;
                }
                mask >>= 1;
            }
        }
    }
    let rem = n_points & 7;
    if rem > 0 {
        let bmp_byte = bmp[full_bytes];
        let mut mask = 0x80u8;
        for slot in &mut dst[full_bytes * 8..n_points] {
            if (bmp_byte & mask) != 0 {
                let raw = read_packed_bits(packed, &mut bit_pos, width) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            } else {
                *slot = missing;
            }
            mask >>= 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_unpack_simple_typed(
    packed: &[u8],
    width: usize,
    n_points: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    out: &mut OutputSlice<'_>,
) {
    let unit_d = dec_scale == 1.0;
    match (out, unit_d) {
        (OutputSlice::F64(dst), true) => unpack_simple_typed::<f64, true>(
            packed,
            width,
            n_points,
            ref_val,
            bin_scale,
            dec_scale,
            &mut dst[..n_points],
        ),
        (OutputSlice::F64(dst), false) => unpack_simple_typed::<f64, false>(
            packed,
            width,
            n_points,
            ref_val,
            bin_scale,
            dec_scale,
            &mut dst[..n_points],
        ),
        (OutputSlice::F32(dst), true) => unpack_simple_typed::<f32, true>(
            packed,
            width,
            n_points,
            ref_val,
            bin_scale,
            dec_scale,
            &mut dst[..n_points],
        ),
        (OutputSlice::F32(dst), false) => unpack_simple_typed::<f32, false>(
            packed,
            width,
            n_points,
            ref_val,
            bin_scale,
            dec_scale,
            &mut dst[..n_points],
        ),
    }
}

/// Unpack WMO simple-packed bits directly into `OutputSlice`, applying optional bitmap in-place.
#[allow(clippy::too_many_arguments)]
pub fn unpack_simple_into(
    packed: &[u8],
    bpv: u8,
    n_points: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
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
    if bpv > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("simple packing bitsPerValue={bpv} exceeds max 64"),
        });
    }

    if let Some(bmp) = bitmap {
        let need_bytes = n_points.div_ceil(8);
        if bmp.bytes.len() < need_bytes {
            return Err(DecodeError::Truncated {
                offset: bmp.bytes.len(),
                msg: "bitmap shorter than numberOfPoints",
            });
        }
        if bpv == 0 {
            match out {
                OutputSlice::F32(dst) => fill_constant_with_bitmap(
                    &mut dst[..n_points],
                    bmp.bytes,
                    n_points,
                    ref_val as f32,
                    missing_value as f32,
                ),
                OutputSlice::F64(dst) => fill_constant_with_bitmap(
                    &mut dst[..n_points],
                    bmp.bytes,
                    n_points,
                    ref_val,
                    missing_value,
                ),
            }
            return Ok(());
        }
        let n_vals = bmp.count_valid(n_points)?;
        if n_vals == 0 {
            match out {
                OutputSlice::F32(dst) => dst[..n_points].fill(missing_value as f32),
                OutputSlice::F64(dst) => dst[..n_points].fill(missing_value),
            }
            return Ok(());
        }
        let width = bpv as usize;
        let total_bits = width
            .checked_mul(n_vals)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "packed bit count overflow".to_string(),
            })?;
        if total_bits.div_ceil(8) > packed.len() {
            return Err(DecodeError::Truncated {
                offset: packed.len(),
                msg: "packed data shorter than bitsPerValue * numberOfCodedValues",
            });
        }
        if n_vals == n_points {
            dispatch_unpack_simple_typed(
                packed, width, n_points, ref_val, bin_scale, dec_scale, out,
            );
            return Ok(());
        }
        let unit_d = dec_scale == 1.0;
        match (out, unit_d) {
            (OutputSlice::F64(dst), true) => unpack_simple_bitmap_typed::<f64, true>(
                packed,
                bmp.bytes,
                width,
                n_points,
                ref_val,
                bin_scale,
                dec_scale,
                missing_value,
                &mut dst[..n_points],
            ),
            (OutputSlice::F64(dst), false) => unpack_simple_bitmap_typed::<f64, false>(
                packed,
                bmp.bytes,
                width,
                n_points,
                ref_val,
                bin_scale,
                dec_scale,
                missing_value,
                &mut dst[..n_points],
            ),
            (OutputSlice::F32(dst), true) => unpack_simple_bitmap_typed::<f32, true>(
                packed,
                bmp.bytes,
                width,
                n_points,
                ref_val,
                bin_scale,
                dec_scale,
                missing_value,
                &mut dst[..n_points],
            ),
            (OutputSlice::F32(dst), false) => unpack_simple_bitmap_typed::<f32, false>(
                packed,
                bmp.bytes,
                width,
                n_points,
                ref_val,
                bin_scale,
                dec_scale,
                missing_value,
                &mut dst[..n_points],
            ),
        }
        return Ok(());
    }

    if bpv == 0 {
        out.fill(ref_val);
        return Ok(());
    }

    let width = bpv as usize;
    let total_bits = width
        .checked_mul(n_points)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "packed bit count overflow".to_string(),
        })?;
    if total_bits.div_ceil(8) > packed.len() {
        return Err(DecodeError::Truncated {
            offset: packed.len(),
            msg: "packed data shorter than bitsPerValue * numberOfPoints",
        });
    }

    dispatch_unpack_simple_typed(packed, width, n_points, ref_val, bin_scale, dec_scale, out);
    Ok(())
}

fn unpack_simple_typed<T: FloatSlot, const UNIT_D: bool>(
    packed: &[u8],
    width: usize,
    n_points: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    dst: &mut [T],
) {
    match width {
        8 => {
            for (slot, &b) in dst.iter_mut().zip(&packed[..n_points]) {
                *slot = scale_sample::<T, UNIT_D>(b as f64, ref_val, bin_scale, dec_scale);
            }
        }
        16 => {
            let quad_chunks = n_points / 4;
            let quad_bytes = quad_chunks * 8;
            for (dst4, inp8) in dst[..quad_chunks * 4]
                .chunks_exact_mut(4)
                .zip(packed[..quad_bytes].chunks_exact(8))
            {
                let r0 = u16::from_be_bytes([inp8[0], inp8[1]]) as f64;
                let r1 = u16::from_be_bytes([inp8[2], inp8[3]]) as f64;
                let r2 = u16::from_be_bytes([inp8[4], inp8[5]]) as f64;
                let r3 = u16::from_be_bytes([inp8[6], inp8[7]]) as f64;
                dst4[0] = scale_sample::<T, UNIT_D>(r0, ref_val, bin_scale, dec_scale);
                dst4[1] = scale_sample::<T, UNIT_D>(r1, ref_val, bin_scale, dec_scale);
                dst4[2] = scale_sample::<T, UNIT_D>(r2, ref_val, bin_scale, dec_scale);
                dst4[3] = scale_sample::<T, UNIT_D>(r3, ref_val, bin_scale, dec_scale);
            }
            for (slot, chunk) in dst[quad_chunks * 4..]
                .iter_mut()
                .zip(packed[quad_bytes..n_points * 2].chunks_exact(2))
            {
                let raw = u16::from_be_bytes([chunk[0], chunk[1]]) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            }
        }
        12 => {
            let pairs = n_points / 2;
            for (dst2, chunk) in dst[..pairs * 2]
                .chunks_exact_mut(2)
                .zip(packed[..pairs * 3].chunks_exact(3))
            {
                let b0 = chunk[0] as u32;
                let b1 = chunk[1] as u32;
                let b2 = chunk[2] as u32;
                let v0 = ((b0 << 4) | (b1 >> 4)) as f64;
                let v1 = (((b1 & 0x0f) << 8) | b2) as f64;
                dst2[0] = scale_sample::<T, UNIT_D>(v0, ref_val, bin_scale, dec_scale);
                dst2[1] = scale_sample::<T, UNIT_D>(v1, ref_val, bin_scale, dec_scale);
            }
            if n_points & 1 == 1 {
                let base = pairs * 3;
                let v0 = (((packed[base] as u32) << 4) | ((packed[base + 1] as u32) >> 4)) as f64;
                dst[n_points - 1] = scale_sample::<T, UNIT_D>(v0, ref_val, bin_scale, dec_scale);
            }
        }
        24 => {
            for (slot, chunk) in dst.iter_mut().zip(packed[..n_points * 3].chunks_exact(3)) {
                let raw = (((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32))
                    as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            }
        }
        32 => {
            for (slot, chunk) in dst.iter_mut().zip(packed[..n_points * 4].chunks_exact(4)) {
                let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            }
        }
        64 => {
            for (slot, chunk) in dst.iter_mut().zip(packed[..n_points * 8].chunks_exact(8)) {
                let raw = u64::from_be_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
            }
        }
        _ => {
            let mut reader = FastBitReader::new(packed);
            let nbits = width as u32;
            if nbits <= 32 {
                for slot in dst.iter_mut() {
                    let raw = reader.read_u32_fast(nbits) as f64;
                    *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
                }
            } else {
                for slot in dst.iter_mut() {
                    let raw = reader.read_u64_fast(nbits) as f64;
                    *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
                }
            }
        }
    }
}

trait ScaledInt: Copy + PartialEq {
    const MISSING_SENTINEL: Self;

    fn to_f64(self) -> f64;
}

impl ScaledInt for i64 {
    const MISSING_SENTINEL: Self = i64::MAX;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl ScaledInt for i128 {
    const MISSING_SENTINEL: Self = i128::MIN;

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_scaled_typed<I: ScaledInt, T: FloatSlot, const UNIT_D: bool>(
    ints: &[I],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    missing_value: f64,
    dst: &mut [T],
) -> Result<(), DecodeError> {
    let missing = T::from_f64(missing_value);
    match bitmap {
        None => {
            if ints.len() < n_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "coded value count {} smaller than numberOfPoints {}",
                        ints.len(),
                        n_points
                    ),
                });
            }
            if check_sentinel {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = if xv == I::MISSING_SENTINEL {
                        missing
                    } else {
                        scale_sample::<T, UNIT_D>(xv.to_f64(), ref_val, bin_scale, dec_scale)
                    };
                }
            } else {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = scale_sample::<T, UNIT_D>(xv.to_f64(), ref_val, bin_scale, dec_scale);
                }
            }
        }
        Some(bmp) => {
            let need_bytes = n_points.div_ceil(8);
            if bmp.bytes.len() < need_bytes {
                return Err(DecodeError::Truncated {
                    offset: bmp.bytes.len(),
                    msg: "bitmap shorter than numberOfPoints",
                });
            }
            let mut ci = 0usize;
            for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                if bmp.is_valid(i) {
                    if ci >= ints.len() {
                        return Err(DecodeError::InvalidData {
                            msg: "coded values exhausted before bitmap finished".to_string(),
                        });
                    }
                    let xv = ints[ci];
                    ci += 1;
                    *slot = if check_sentinel && xv == I::MISSING_SENTINEL {
                        missing
                    } else {
                        scale_sample::<T, UNIT_D>(xv.to_f64(), ref_val, bin_scale, dec_scale)
                    };
                } else {
                    *slot = missing;
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_scaled_with_bitmap<I: ScaledInt>(
    ints: &[I],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    let unit_d = dec_scale == 1.0;
    match (out, unit_d) {
        (OutputSlice::F32(dst), true) => apply_scaled_typed::<I, f32, true>(
            ints,
            bin_scale,
            ref_val,
            dec_scale,
            check_sentinel,
            bitmap,
            n_points,
            missing_value,
            dst,
        ),
        (OutputSlice::F32(dst), false) => apply_scaled_typed::<I, f32, false>(
            ints,
            bin_scale,
            ref_val,
            dec_scale,
            check_sentinel,
            bitmap,
            n_points,
            missing_value,
            dst,
        ),
        (OutputSlice::F64(dst), true) => apply_scaled_typed::<I, f64, true>(
            ints,
            bin_scale,
            ref_val,
            dec_scale,
            check_sentinel,
            bitmap,
            n_points,
            missing_value,
            dst,
        ),
        (OutputSlice::F64(dst), false) => apply_scaled_typed::<I, f64, false>(
            ints,
            bin_scale,
            ref_val,
            dec_scale,
            check_sentinel,
            bitmap,
            n_points,
            missing_value,
            dst,
        ),
    }
}

/// Scale signed integer values directly into `out[..n_points]`, applying optional bitmap in-place.
#[allow(clippy::too_many_arguments)]
pub fn apply_scaled_i64_with_bitmap(
    ints: &[i64],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    apply_scaled_with_bitmap(
        ints,
        bin_scale,
        ref_val,
        dec_scale,
        check_sentinel,
        bitmap,
        n_points,
        missing_value,
        out,
    )
}

/// Scale `i128` values (`33..=64`-bit wide paths using `i128::MIN` sentinel) into `out[..n_points]`.
#[allow(clippy::too_many_arguments)]
pub fn apply_scaled_i128_with_bitmap(
    ints: &[i128],
    bin_scale: f64,
    ref_val: f64,
    dec_scale: f64,
    check_sentinel: bool,
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    apply_scaled_with_bitmap(
        ints,
        bin_scale,
        ref_val,
        dec_scale,
        check_sentinel,
        bitmap,
        n_points,
        missing_value,
        out,
    )
}

/// Scatter `coded` values into `out[..n_points]` according to `bitmap` (setting `missing_value` where bit is 0).
pub fn apply_coded_with_bitmap(
    coded: &[f64],
    bitmap: Option<BitmapRef<'_>>,
    n_points: usize,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    match bitmap {
        None => {
            if coded.len() < n_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "coded value count {} smaller than numberOfPoints {}",
                        coded.len(),
                        n_points
                    ),
                });
            }
            for (i, &v) in coded[..n_points].iter().enumerate() {
                out.set(i, v);
            }
        }
        Some(bmp) => {
            let need_bytes = n_points.div_ceil(8);
            if bmp.bytes.len() < need_bytes {
                return Err(DecodeError::Truncated {
                    offset: bmp.bytes.len(),
                    msg: "bitmap shorter than numberOfPoints",
                });
            }
            let mut ci = 0usize;
            for i in 0..n_points {
                if bmp.is_valid(i) {
                    if ci >= coded.len() {
                        return Err(DecodeError::InvalidData {
                            msg: "coded values exhausted before bitmap finished".to_string(),
                        });
                    }
                    out.set(i, coded[ci]);
                    ci += 1;
                } else {
                    out.set(i, missing_value);
                }
            }
        }
    }
    Ok(())
}

/// Reverse odd-indexed rows (`1, 3, 5, ...`) in-place (`DataApplyBoustrophedonic.cc:100-128`).
pub fn apply_boustrophedonic_in_place(out: &mut OutputSlice<'_>, grid: &GridInfo) {
    let n_points = grid.number_of_points;
    if let Some(pl) = grid.pl.as_ref() {
        let mut offset = 0usize;
        for (j, &len_j) in pl.iter().enumerate() {
            let rlen = len_j as usize;
            if offset + rlen > n_points || offset + rlen > out.len() {
                break;
            }
            if j % 2 == 1 && rlen > 1 {
                out.reverse_range(offset, offset + rlen);
            }
            offset += rlen;
        }
    } else if let (Some(ni), Some(nj)) = (grid.ni, grid.nj) {
        let (rows, cols) = if grid.j_points_are_consecutive {
            (ni as usize, nj as usize)
        } else {
            (nj as usize, ni as usize)
        };
        if cols <= 1 {
            return;
        }
        for j in 0..rows {
            if j % 2 == 1 {
                let start = j * cols;
                let end = start + cols;
                if end <= out.len() {
                    out.reverse_range(start, end);
                }
            }
        }
    }
}

/// Expand a primary grid-point bitmap (and optional per-matrix secondary bitmap) into a dense
/// element-level MSB-first bitmap of `primary_len * datum_size` bits.
pub(crate) fn expand_matrix_bitmap(
    primary_bmp: BitmapRef<'_>,
    primary_len: usize,
    datum_size: usize,
    sec_bmp: Option<BitmapRef<'_>>,
) -> Vec<u8> {
    let total_bits = primary_len.saturating_mul(datum_size);
    let mut expanded = vec![0u8; total_bits.div_ceil(8)];
    let mut sec_idx = 0usize;
    for m_idx in 0..primary_len {
        if primary_bmp.is_valid(m_idx) {
            let base = m_idx * datum_size;
            for j in 0..datum_size {
                let valid = match sec_bmp {
                    Some(sb) => {
                        let v = sb.is_valid(sec_idx);
                        sec_idx += 1;
                        v
                    }
                    None => true,
                };
                if valid {
                    let out_idx = base + j;
                    expanded[out_idx >> 3] |= 1u8 << (7 - (out_idx & 7));
                }
            }
        }
    }
    expanded
}

/// Return `(rows, cols)` for `alternativeRowScanning` on a regular 2D grid when active and valid.
#[inline]
pub fn alt_row_scan_dims(grid: &GridInfo) -> Option<(usize, usize)> {
    if !grid.alternative_row_scanning || grid.pl.is_some() {
        return None;
    }
    let (ni, nj) = (grid.ni?, grid.nj?);
    let (eff_nx, eff_ny) = match grid.ext.as_deref() {
        Some(crate::grids_ext::ExtendedGridInfo::Ncep32769(n)) => {
            let (ny_eff, nx_odd, nx_even, _) =
                crate::grid::ncep_32769_effective_dims(ni, nj, n.scanning_mode)?;
            if nx_odd != nx_even {
                return None;
            }
            (nx_odd, ny_eff)
        }
        _ => (ni as usize, nj as usize),
    };
    let (rows, cols) = if grid.j_points_are_consecutive {
        (eff_nx, eff_ny)
    } else {
        (eff_ny, eff_nx)
    };
    if cols <= 1 || rows.checked_mul(cols)? > grid.number_of_points {
        return None;
    }
    Some((rows, cols))
}

/// Reverse odd-indexed rows when `cfgrib` `alternativeRowScanning` is active on a 2D regular grid.
pub fn apply_alternative_row_scanning_in_place(out: &mut OutputSlice<'_>, grid: &GridInfo) {
    let Some((rows, cols)) = alt_row_scan_dims(grid) else {
        return;
    };
    if rows * cols > out.len() {
        return;
    }
    for j in (1..rows).step_by(2) {
        let start = j * cols;
        out.reverse_range(start, start + cols);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::BitReader;

    #[test]
    fn simple_generic_widths_interior_and_tail_bit_exact() {
        let widths = [1u8, 3, 7, 9, 10, 11, 13, 15, 17, 20, 25, 31, 58, 63];
        let lens = [0usize, 1, 7, 15, 64, 137];
        for &bpv in &widths {
            for &n_points in &lens {
                let total_bytes = (n_points * bpv as usize).div_ceil(8) + 2;
                let packed: Vec<u8> = (0..total_bytes)
                    .map(|i| ((i * 131 + 17) & 0xff) as u8)
                    .collect();
                for &dec_scale in &[1.0_f64, 0.01] {
                    let ref_val = -12.5_f64;
                    let bin_scale = 0.25_f64;

                    let mut expected_f64 = vec![0.0_f64; n_points];
                    let mut expected_f32 = vec![0.0_f32; n_points];
                    let mut reader = BitReader::new(&packed);
                    for i in 0..n_points {
                        let raw = reader.read_u64(bpv as usize).unwrap() as f64;
                        let val = ((raw * bin_scale) + ref_val) * dec_scale;
                        expected_f64[i] = val;
                        expected_f32[i] = val as f32;
                    }

                    let mut got_f64 = vec![0.0_f64; n_points];
                    let mut out64 = OutputSlice::F64(&mut got_f64);
                    unpack_simple_into(
                        &packed,
                        bpv,
                        n_points,
                        ref_val,
                        bin_scale,
                        dec_scale,
                        None,
                        f64::NAN,
                        &mut out64,
                    )
                    .unwrap();
                    for i in 0..n_points {
                        assert_eq!(
                            got_f64[i].to_bits(),
                            expected_f64[i].to_bits(),
                            "f64 mismatch bpv={bpv} n={n_points} idx={i}"
                        );
                    }

                    let mut got_f32 = vec![0.0_f32; n_points];
                    let mut out32 = OutputSlice::F32(&mut got_f32);
                    unpack_simple_into(
                        &packed,
                        bpv,
                        n_points,
                        ref_val,
                        bin_scale,
                        dec_scale,
                        None,
                        f64::NAN,
                        &mut out32,
                    )
                    .unwrap();
                    for i in 0..n_points {
                        assert_eq!(
                            got_f32[i].to_bits(),
                            expected_f32[i].to_bits(),
                            "f32 mismatch bpv={bpv} n={n_points} idx={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn simple_bitmap_fast_paths_bit_exact_against_per_bit_reference() {
        // Cover 0xff dense bytes, 0x00 missing bytes, mixed bytes, and <8-bit tail.
        let bmp_bytes = [0xffu8, 0x00u8, 0b1010_0101u8, 0xffu8, 0b1101_0000u8];
        let packed: Vec<u8> = (0..128).map(|i| ((i * 97 + 41) & 0xff) as u8).collect();
        let ref_val = 273.15_f64;
        let bin_scale = 0.0625_f64;
        let missing = -9999.0_f64;

        for &n_points in &[0usize, 5, 8, 24, 35, 37] {
            let bmp = BitmapRef { bytes: &bmp_bytes };
            for &bpv in &[0u8, 5, 11, 16, 24] {
                for &dec_scale in &[1.0_f64, 0.1] {
                    let mut exp_f64 = vec![0.0_f64; n_points];
                    let mut exp_f32 = vec![0.0_f32; n_points];
                    let mut r = BitReader::new(&packed);
                    for i in 0..n_points {
                        let v = if bmp.is_valid(i) {
                            if bpv == 0 {
                                ref_val
                            } else {
                                let raw = r.read_u64(bpv as usize).unwrap() as f64;
                                ((raw * bin_scale) + ref_val) * dec_scale
                            }
                        } else {
                            missing
                        };
                        exp_f64[i] = v;
                        exp_f32[i] = v as f32;
                    }

                    let mut got_f64 = vec![0.0_f64; n_points];
                    let mut out64 = OutputSlice::F64(&mut got_f64);
                    unpack_simple_into(
                        &packed,
                        bpv,
                        n_points,
                        ref_val,
                        bin_scale,
                        dec_scale,
                        Some(bmp),
                        missing,
                        &mut out64,
                    )
                    .unwrap();
                    for i in 0..n_points {
                        assert_eq!(
                            got_f64[i].to_bits(),
                            exp_f64[i].to_bits(),
                            "bitmap f64 mismatch n={n_points} bpv={bpv} idx={i}"
                        );
                    }

                    let mut got_f32 = vec![0.0_f32; n_points];
                    let mut out32 = OutputSlice::F32(&mut got_f32);
                    unpack_simple_into(
                        &packed,
                        bpv,
                        n_points,
                        ref_val,
                        bin_scale,
                        dec_scale,
                        Some(bmp),
                        missing,
                        &mut out32,
                    )
                    .unwrap();
                    for i in 0..n_points {
                        assert_eq!(
                            got_f32[i].to_bits(),
                            exp_f32[i].to_bits(),
                            "bitmap f32 mismatch n={n_points} bpv={bpv} idx={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn alt_row_scan_dims_handles_ncep_32769_reduced_and_unequal_stagger() {
        let mut s3 = vec![0u8; 80];
        s3[0..4].copy_from_slice(&80u32.to_be_bytes());
        s3[4] = 3;
        s3[12..14].copy_from_slice(&32769u16.to_be_bytes());
        s3[14] = 6;
        s3[30..34].copy_from_slice(&4u32.to_be_bytes());
        s3[34..38].copy_from_slice(&3u32.to_be_bytes());
        s3[71] = 0x5F; // reduced B-grid (2x3) + alternativeRowScanning

        let g_red_b = crate::grid::parse_grib2_grid(&s3, 0);
        assert_eq!(alt_row_scan_dims(&g_red_b), Some((2, 3)));
        let mut vals = vec![10.0, 11.0, 12.0, 22.0, 21.0, 20.0];
        apply_alternative_row_scanning_in_place(&mut OutputSlice::F64(&mut vals), &g_red_b);
        assert_eq!(vals, vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0]);

        s3[71] = 0x59; // unequal-row Reduced1D + alternativeRowScanning -> None
        let g_uneq = crate::grid::parse_grib2_grid(&s3, 0);
        assert_eq!(alt_row_scan_dims(&g_uneq), None);
        let mut raw_uneq = (0..10).map(|i| i as f64).collect::<Vec<_>>();
        let expected = raw_uneq.clone();
        apply_alternative_row_scanning_in_place(&mut OutputSlice::F64(&mut raw_uneq), &g_uneq);
        assert_eq!(raw_uneq, expected);
    }

    #[test]
    fn apply_scaled_i64_unbitmapped_and_bitmapped_sentinels_and_scales() {
        let bin_scale = 0.25_f64;
        let ref_val = 10.5_f64;
        let missing = -9999.0_f64;
        let ints = [0_i64, -4, i64::MAX, 12, i64::MIN, 7];

        for &dec_scale in &[1.0_f64, 0.1] {
            for &check_sentinel in &[false, true] {
                let expected: Vec<f64> = ints
                    .iter()
                    .map(|&xv| {
                        if check_sentinel && xv == i64::MAX {
                            missing
                        } else {
                            ((xv as f64) * bin_scale + ref_val) * dec_scale
                        }
                    })
                    .collect();

                let mut got_f64 = vec![42.0_f64; ints.len() + 2];
                apply_scaled_i64_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    None,
                    ints.len(),
                    missing,
                    &mut OutputSlice::F64(&mut got_f64),
                )
                .unwrap();
                for (i, &exp) in expected.iter().enumerate() {
                    assert_eq!(got_f64[i].to_bits(), exp.to_bits());
                }
                assert_eq!(&got_f64[ints.len()..], &[42.0_f64, 42.0_f64]);

                let mut got_f32 = vec![42.0_f32; ints.len() + 1];
                apply_scaled_i64_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    None,
                    ints.len(),
                    missing,
                    &mut OutputSlice::F32(&mut got_f32),
                )
                .unwrap();
                for (i, &exp) in expected.iter().enumerate() {
                    assert_eq!(got_f32[i].to_bits(), (exp as f32).to_bits());
                }
                assert_eq!(got_f32[ints.len()], 42.0_f32);

                // Bitmapped: 10 points, 6 valid bits (bits 0, 2, 3, 5, 8, 9).
                let bmp_bytes = [0b1011_0100u8, 0b1100_0000u8];
                let bmp = BitmapRef { bytes: &bmp_bytes };
                let n_points = 10;
                let mut exp_bmp = Vec::with_capacity(n_points);
                let mut ci = 0;
                for i in 0..n_points {
                    if bmp.is_valid(i) {
                        exp_bmp.push(expected[ci]);
                        ci += 1;
                    } else {
                        exp_bmp.push(missing);
                    }
                }

                let mut got_bmp_f64 = vec![0.0_f64; n_points];
                apply_scaled_i64_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    Some(bmp),
                    n_points,
                    missing,
                    &mut OutputSlice::F64(&mut got_bmp_f64),
                )
                .unwrap();
                for (i, &exp) in exp_bmp.iter().enumerate() {
                    assert_eq!(got_bmp_f64[i].to_bits(), exp.to_bits());
                }

                let mut got_bmp_f32 = vec![0.0_f32; n_points];
                apply_scaled_i64_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    Some(bmp),
                    n_points,
                    missing,
                    &mut OutputSlice::F32(&mut got_bmp_f32),
                )
                .unwrap();
                for (i, &exp) in exp_bmp.iter().enumerate() {
                    assert_eq!(got_bmp_f32[i].to_bits(), (exp as f32).to_bits());
                }
            }
        }
    }

    #[test]
    fn apply_scaled_i128_unbitmapped_and_bitmapped_sentinels_and_scales() {
        let bin_scale = 0.5_f64;
        let ref_val = -20.0_f64;
        let missing = -9999.0_f64;
        // Include i128::MIN (sentinel), i64::MAX (must NOT be treated as i128 sentinel), and wide values.
        let ints = [0_i128, i128::MIN, i64::MAX as i128, (1_i128 << 50), -33];

        for &dec_scale in &[1.0_f64, 0.01] {
            for &check_sentinel in &[false, true] {
                let expected: Vec<f64> = ints
                    .iter()
                    .map(|&xv| {
                        if check_sentinel && xv == i128::MIN {
                            missing
                        } else {
                            ((xv as f64) * bin_scale + ref_val) * dec_scale
                        }
                    })
                    .collect();

                let mut got_f64 = vec![0.0_f64; ints.len()];
                apply_scaled_i128_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    None,
                    ints.len(),
                    missing,
                    &mut OutputSlice::F64(&mut got_f64),
                )
                .unwrap();
                for (i, &exp) in expected.iter().enumerate() {
                    assert_eq!(got_f64[i].to_bits(), exp.to_bits());
                }

                let mut got_f32 = vec![0.0_f32; ints.len()];
                apply_scaled_i128_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    None,
                    ints.len(),
                    missing,
                    &mut OutputSlice::F32(&mut got_f32),
                )
                .unwrap();
                for (i, &exp) in expected.iter().enumerate() {
                    assert_eq!(got_f32[i].to_bits(), (exp as f32).to_bits());
                }

                // Bitmapped: 9 points, 5 valid bits (bits 1, 2, 4, 7, 8).
                let bmp_bytes = [0b0110_1001u8, 0b1000_0000u8];
                let bmp = BitmapRef { bytes: &bmp_bytes };
                let n_points = 9;
                let mut exp_bmp = Vec::with_capacity(n_points);
                let mut ci = 0;
                for i in 0..n_points {
                    if bmp.is_valid(i) {
                        exp_bmp.push(expected[ci]);
                        ci += 1;
                    } else {
                        exp_bmp.push(missing);
                    }
                }

                let mut got_bmp_f64 = vec![0.0_f64; n_points];
                apply_scaled_i128_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    Some(bmp),
                    n_points,
                    missing,
                    &mut OutputSlice::F64(&mut got_bmp_f64),
                )
                .unwrap();
                for (i, &exp) in exp_bmp.iter().enumerate() {
                    assert_eq!(got_bmp_f64[i].to_bits(), exp.to_bits());
                }

                let mut got_bmp_f32 = vec![0.0_f32; n_points];
                apply_scaled_i128_with_bitmap(
                    &ints,
                    bin_scale,
                    ref_val,
                    dec_scale,
                    check_sentinel,
                    Some(bmp),
                    n_points,
                    missing,
                    &mut OutputSlice::F32(&mut got_bmp_f32),
                )
                .unwrap();
                for (i, &exp) in exp_bmp.iter().enumerate() {
                    assert_eq!(got_bmp_f32[i].to_bits(), (exp as f32).to_bits());
                }
            }
        }
    }

    #[test]
    fn apply_scaled_error_branches_and_validation_order() {
        // 1. BufferTooSmall takes precedence over short ints and truncated bitmap.
        let mut short_f32 = vec![0.0_f32; 3];
        let err = apply_scaled_i64_with_bitmap(
            &[],
            1.0,
            0.0,
            1.0,
            true,
            Some(BitmapRef { bytes: &[] }),
            5,
            f64::NAN,
            &mut OutputSlice::F32(&mut short_f32),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DecodeError::BufferTooSmall {
                expected: 5,
                actual: 3
            }
        ));

        let mut short_f64 = vec![0.0_f64; 2];
        let err = apply_scaled_i128_with_bitmap(
            &[],
            1.0,
            0.0,
            0.1,
            false,
            None,
            4,
            f64::NAN,
            &mut OutputSlice::F64(&mut short_f64),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DecodeError::BufferTooSmall {
                expected: 4,
                actual: 2
            }
        ));

        // 2. Unbitmapped short ints slice -> InvalidData.
        let mut out_f64 = vec![0.0_f64; 4];
        let err = apply_scaled_i64_with_bitmap(
            &[1, 2],
            1.0,
            0.0,
            1.0,
            false,
            None,
            4,
            f64::NAN,
            &mut OutputSlice::F64(&mut out_f64),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        let mut out_f32 = vec![0.0_f32; 4];
        let err = apply_scaled_i128_with_bitmap(
            &[1, 2, 3],
            1.0,
            0.0,
            0.1,
            true,
            None,
            4,
            f64::NAN,
            &mut OutputSlice::F32(&mut out_f32),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        // 3. Truncated bitmap -> Truncated.
        let mut out_bmp = vec![0.0_f64; 9];
        let err = apply_scaled_i64_with_bitmap(
            &[1; 9],
            1.0,
            0.0,
            1.0,
            false,
            Some(BitmapRef { bytes: &[0xff] }),
            9,
            f64::NAN,
            &mut OutputSlice::F64(&mut out_bmp),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::Truncated { offset: 1, .. }));

        let mut out_bmp_f32 = vec![0.0_f32; 9];
        let err = apply_scaled_i128_with_bitmap(
            &[1; 9],
            1.0,
            0.0,
            0.1,
            false,
            Some(BitmapRef { bytes: &[0xff] }),
            9,
            f64::NAN,
            &mut OutputSlice::F32(&mut out_bmp_f32),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::Truncated { offset: 1, .. }));

        // 4. Coded values exhausted before bitmap finished -> InvalidData.
        let mut out_exh_f64 = vec![0.0_f64; 4];
        let err = apply_scaled_i64_with_bitmap(
            &[10, 20],
            1.0,
            0.0,
            1.0,
            false,
            Some(BitmapRef {
                bytes: &[0b1110_0000],
            }),
            4,
            f64::NAN,
            &mut OutputSlice::F64(&mut out_exh_f64),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        let mut out_exh_f32 = vec![0.0_f32; 4];
        let err = apply_scaled_i128_with_bitmap(
            &[10],
            1.0,
            0.0,
            0.1,
            true,
            Some(BitmapRef {
                bytes: &[0b1010_0000],
            }),
            4,
            f64::NAN,
            &mut OutputSlice::F32(&mut out_exh_f32),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        // 5. n_points == 0 succeeds even with empty slices/bitmaps.
        let mut empty_f64: Vec<f64> = Vec::new();
        apply_scaled_i64_with_bitmap(
            &[],
            1.0,
            0.0,
            1.0,
            true,
            Some(BitmapRef { bytes: &[] }),
            0,
            f64::NAN,
            &mut OutputSlice::F64(&mut empty_f64),
        )
        .unwrap();
        let mut empty_f32: Vec<f32> = Vec::new();
        apply_scaled_i128_with_bitmap(
            &[],
            1.0,
            0.0,
            0.1,
            false,
            None,
            0,
            f64::NAN,
            &mut OutputSlice::F32(&mut empty_f32),
        )
        .unwrap();
    }
}
