//! Bitmap parsing, fused simple unpacking, boustrophedonic un-reordering,
//! and `cfgrib`-style `alternativeRowScanning` odd-row flip.

use crate::bitstream::{read_bits_unchecked, BitReader, OutputSlice};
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

trait FloatSlot: Copy {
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
fn scale_sample<T: FloatSlot, const UNIT_D: bool>(
    raw: f64,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
) -> T {
    let base = (raw * bin_scale) + ref_val;
    T::from_f64(if UNIT_D { base } else { base * dec_scale })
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

    if let Some(bmp) = bitmap {
        let need_bytes = n_points.div_ceil(8);
        if bmp.bytes.len() < need_bytes {
            return Err(DecodeError::Truncated {
                offset: bmp.bytes.len(),
                msg: "bitmap shorter than numberOfPoints",
            });
        }
        if bpv == 0 {
            let constant = ref_val;
            match out {
                OutputSlice::F32(dst) => {
                    let c = constant as f32;
                    let m = missing_value as f32;
                    for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                        *slot = if bmp.is_valid(i) { c } else { m };
                    }
                }
                OutputSlice::F64(dst) => {
                    for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                        *slot = if bmp.is_valid(i) {
                            constant
                        } else {
                            missing_value
                        };
                    }
                }
            }
            return Ok(());
        }
        let mut reader = BitReader::new(packed);
        let width = bpv as usize;
        if bpv > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("simple packing bitsPerValue={bpv} exceeds max 64"),
            });
        }
        match out {
            OutputSlice::F32(dst) => {
                let m = missing_value as f32;
                for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                    if bmp.is_valid(i) {
                        let raw = reader.read_u64(width)?;
                        *slot = ((((raw as f64) * bin_scale) + ref_val) * dec_scale) as f32;
                    } else {
                        *slot = m;
                    }
                }
            }
            OutputSlice::F64(dst) => {
                for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                    if bmp.is_valid(i) {
                        let raw = reader.read_u64(width)?;
                        *slot = (((raw as f64) * bin_scale) + ref_val) * dec_scale;
                    } else {
                        *slot = missing_value;
                    }
                }
            }
        }
        return Ok(());
    }

    if bpv > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("simple packing bitsPerValue={bpv} exceeds max 64"),
        });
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
            let mut bit_pos = 0usize;
            for slot in dst.iter_mut() {
                let raw = read_bits_unchecked(packed, bit_pos, width) as f64;
                *slot = scale_sample::<T, UNIT_D>(raw, ref_val, bin_scale, dec_scale);
                bit_pos += width;
            }
        }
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
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    let unit_d = dec_scale == 1.0;
    match (bitmap, out) {
        (None, OutputSlice::F32(dst)) => {
            if ints.len() < n_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "coded value count {} smaller than numberOfPoints {}",
                        ints.len(),
                        n_points
                    ),
                });
            }
            let m = missing_value as f32;
            if check_sentinel {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = if xv == i64::MAX {
                        m
                    } else if unit_d {
                        (((xv as f64) * bin_scale) + ref_val) as f32
                    } else {
                        ((((xv as f64) * bin_scale) + ref_val) * dec_scale) as f32
                    };
                }
            } else if unit_d {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = (((xv as f64) * bin_scale) + ref_val) as f32;
                }
            } else {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = ((((xv as f64) * bin_scale) + ref_val) * dec_scale) as f32;
                }
            }
        }
        (None, OutputSlice::F64(dst)) => {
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
                    *slot = if xv == i64::MAX {
                        missing_value
                    } else if unit_d {
                        ((xv as f64) * bin_scale) + ref_val
                    } else {
                        (((xv as f64) * bin_scale) + ref_val) * dec_scale
                    };
                }
            } else if unit_d {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = ((xv as f64) * bin_scale) + ref_val;
                }
            } else {
                for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                    *slot = (((xv as f64) * bin_scale) + ref_val) * dec_scale;
                }
            }
        }
        (Some(bmp), OutputSlice::F32(dst)) => {
            let need_bytes = n_points.div_ceil(8);
            if bmp.bytes.len() < need_bytes {
                return Err(DecodeError::Truncated {
                    offset: bmp.bytes.len(),
                    msg: "bitmap shorter than numberOfPoints",
                });
            }
            let m = missing_value as f32;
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
                    *slot = if check_sentinel && xv == i64::MAX {
                        m
                    } else {
                        scale_sample::<f32, false>(xv as f64, ref_val, bin_scale, dec_scale)
                    };
                } else {
                    *slot = m;
                }
            }
        }
        (Some(bmp), OutputSlice::F64(dst)) => {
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
                    *slot = if check_sentinel && xv == i64::MAX {
                        missing_value
                    } else {
                        scale_sample::<f64, false>(xv as f64, ref_val, bin_scale, dec_scale)
                    };
                } else {
                    *slot = missing_value;
                }
            }
        }
    }
    Ok(())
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
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    let unit_d = dec_scale == 1.0;
    match (bitmap, out) {
        (None, OutputSlice::F32(dst)) => {
            if ints.len() < n_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "coded value count {} smaller than numberOfPoints {}",
                        ints.len(),
                        n_points
                    ),
                });
            }
            let m = missing_value as f32;
            for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                *slot = if check_sentinel && xv == i128::MIN {
                    m
                } else if unit_d {
                    (((xv as f64) * bin_scale) + ref_val) as f32
                } else {
                    ((((xv as f64) * bin_scale) + ref_val) * dec_scale) as f32
                };
            }
        }
        (None, OutputSlice::F64(dst)) => {
            if ints.len() < n_points {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "coded value count {} smaller than numberOfPoints {}",
                        ints.len(),
                        n_points
                    ),
                });
            }
            for (slot, &xv) in dst[..n_points].iter_mut().zip(&ints[..n_points]) {
                *slot = if check_sentinel && xv == i128::MIN {
                    missing_value
                } else if unit_d {
                    ((xv as f64) * bin_scale) + ref_val
                } else {
                    (((xv as f64) * bin_scale) + ref_val) * dec_scale
                };
            }
        }
        (Some(bmp), OutputSlice::F32(dst)) => {
            let need_bytes = n_points.div_ceil(8);
            if bmp.bytes.len() < need_bytes {
                return Err(DecodeError::Truncated {
                    offset: bmp.bytes.len(),
                    msg: "bitmap shorter than numberOfPoints",
                });
            }
            let m = missing_value as f32;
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
                    *slot = if check_sentinel && xv == i128::MIN {
                        m
                    } else {
                        scale_sample::<f32, false>(xv as f64, ref_val, bin_scale, dec_scale)
                    };
                } else {
                    *slot = m;
                }
            }
        }
        (Some(bmp), OutputSlice::F64(dst)) => {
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
                    *slot = if check_sentinel && xv == i128::MIN {
                        missing_value
                    } else {
                        scale_sample::<f64, false>(xv as f64, ref_val, bin_scale, dec_scale)
                    };
                } else {
                    *slot = missing_value;
                }
            }
        }
    }
    Ok(())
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
pub(crate) fn alt_row_scan_dims(grid: &GridInfo) -> Option<(usize, usize)> {
    if !grid.alternative_row_scanning || grid.pl.is_some() {
        return None;
    }
    let (ni, nj) = (grid.ni?, grid.nj?);
    let (rows, cols) = if grid.j_points_are_consecutive {
        (ni as usize, nj as usize)
    } else {
        (nj as usize, ni as usize)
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
