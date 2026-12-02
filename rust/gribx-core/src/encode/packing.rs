//! WMO sign-magnitude integer encoders, fast MSB-first `BitWriter`,
//! Section 6 bitmap builder, and GRIB2 data packing (`5.0` Simple, `5.4` IEEE, `5.41` PNG).

use std::io::BufWriter;

use png::{BitDepth, ColorType, Encoder as PngEncoder};

use crate::error::EncodeError;

/// Supported pure-Rust GRIB2 data representation templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackingSpec {
    /// Template `5.0`: Grid point data - simple packing (`bits_per_value` in `0..=24`).
    Simple {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    /// Template `5.4`: Grid point data - IEEE floating point (`precision=1` f32, `precision=2` f64).
    Ieee { precision: u8 },
    /// Template `5.41`: Grid point data - PNG (`bits_per_value` in `8 | 16 | 24`, or `0` for constant).
    Png {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
}

impl Default for PackingSpec {
    fn default() -> Self {
        Self::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        }
    }
}

/// Encode a 1-byte WMO sign-magnitude signed integer (`-126..=127`; `0xff` is reserved for missing).
#[inline]
pub fn encode_signed1(val: i64) -> Result<u8, EncodeError> {
    if !(-126..=127).contains(&val) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 1-byte sign-magnitude range (-126..=127)"),
        });
    }
    let b = val.unsigned_abs() as u8;
    Ok(if val < 0 { 0x80 | b } else { b })
}

/// Encode a 2-byte big-endian WMO sign-magnitude signed integer (`-32767..=32767`).
#[inline]
pub fn encode_signed2(val: i64) -> Result<[u8; 2], EncodeError> {
    let mag = val.unsigned_abs();
    if mag > 0x7fff {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 2-byte sign-magnitude range (-32767..=32767)"),
        });
    }
    let raw = (mag as u16) | if val < 0 { 0x8000 } else { 0 };
    Ok(raw.to_be_bytes())
}

/// Encode a 4-byte big-endian WMO sign-magnitude signed integer (`-2147483647..=2147483647`).
#[inline]
pub fn encode_signed4(val: i64) -> Result<[u8; 4], EncodeError> {
    let mag = val.unsigned_abs();
    if mag > 0x7fff_ffff {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "value {val} out of WMO 4-byte sign-magnitude range (-2147483647..=2147483647)"
            ),
        });
    }
    let raw = (mag as u32) | if val < 0 { 0x8000_0000 } else { 0 };
    Ok(raw.to_be_bytes())
}

/// Fast MSB-first bit-stream writer for WMO binary packing.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits_in_acc: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity_bits(total_bits: usize) -> Self {
        Self {
            buf: Vec::with_capacity(total_bits.div_ceil(8)),
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    pub fn write_bits(&mut self, value: u64, nbits: u8) {
        if nbits == 0 {
            return;
        }
        if nbits > 56 {
            let hi = nbits - 32;
            self.write_bits(value >> 32, hi);
            self.write_bits(value, 32);
            return;
        }
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        let mask = (1u64 << nbits) - 1;
        self.acc = (self.acc << nbits) | (value & mask);
        self.bits_in_acc += nbits;
    }

    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        if self.bits_in_acc > 0 {
            let pad = 8 - self.bits_in_acc;
            self.buf.push(((self.acc << pad) & 0xff) as u8);
        }
        self.buf
    }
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

struct ScaleParams {
    ref_f32: f32,
    bin_scale: i16,
    dec_scale: i16,
    bpv: u8,
    is_constant: bool,
}

fn compute_scale_params(
    values: &[f64],
    has_nan: bool,
    requested_bpv: u8,
    requested_dec_scale: i16,
) -> Result<(ScaleParams, usize), EncodeError> {
    let mut n_coded = 0usize;
    let mut min_raw = f64::INFINITY;
    let mut max_raw = f64::NEG_INFINITY;

    for &v in values {
        if v.is_nan() {
            continue;
        }
        if !v.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("non-finite non-NaN value {v} cannot be packed in GRIB2"),
            });
        }
        n_coded += 1;
        if v < min_raw {
            min_raw = v;
        }
        if v > max_raw {
            max_raw = v;
        }
    }

    if n_coded == 0 {
        return Ok((
            ScaleParams {
                ref_f32: 0.0,
                bin_scale: 0,
                dec_scale: 0,
                bpv: 0,
                is_constant: true,
            },
            0,
        ));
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
        return Ok((
            ScaleParams {
                ref_f32,
                bin_scale: 0,
                dec_scale: 0,
                bpv: 0,
                is_constant: true,
            },
            n_coded,
        ));
    }

    let _ = has_nan;
    let d_factor = 10.0_f64.powi(requested_dec_scale as i32);
    let min_scaled = min_raw * d_factor;
    let max_scaled = max_raw * d_factor;
    if !min_scaled.is_finite() || !max_scaled.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled value range [{min_scaled}, {max_scaled}] overflows with decimal_scale_factor={requested_dec_scale}"
            ),
        });
    }

    let mut ref_f32 = min_scaled as f32;
    if !ref_f32.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("scaled minimum {min_scaled} overflows IEEE f32 referenceValue"),
        });
    }
    // Underflow guard: ensure `(ref_f32 as f64) <= min_scaled` so quantized integers are >= 0.
    if (ref_f32 as f64) > min_scaled {
        ref_f32 = f32_step_down(ref_f32);
    }
    if ref_f32 == 0.0 && min_scaled >= 0.0 {
        ref_f32 = 0.0;
    }

    let ref_f64 = ref_f32 as f64;
    let range = max_scaled - ref_f64;
    if range <= 0.0 {
        return Ok((
            ScaleParams {
                ref_f32: min_raw as f32,
                bin_scale: 0,
                dec_scale: 0,
                bpv: 0,
                is_constant: true,
            },
            n_coded,
        ));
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

    Ok((
        ScaleParams {
            ref_f32,
            bin_scale: e as i16,
            dec_scale: requested_dec_scale,
            bpv: requested_bpv,
            is_constant: false,
        },
        n_coded,
    ))
}

/// Build GRIB2 Section 6 (Bitmap Section).
/// Returns `(sec6_bytes, has_nan)`.
pub fn build_section6(values: &[f64]) -> (Vec<u8>, bool) {
    let has_nan = values.iter().any(|v| v.is_nan());
    if !has_nan {
        return (vec![0, 0, 0, 6, 6, 255], false);
    }
    let bmp_bytes = values.len().div_ceil(8);
    let sec_len = 6 + bmp_bytes;
    let mut sec6 = vec![0u8; sec_len];
    sec6[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec6[4] = 6;
    sec6[5] = 0; // bitMapIndicator = 0 (bitmap follows)
    for (i, &v) in values.iter().enumerate() {
        if !v.is_nan() {
            sec6[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
        }
    }
    (sec6, true)
}

fn build_section5_simple_like(
    drt: u16,
    n_coded: usize,
    sp: &ScaleParams,
) -> Result<Vec<u8>, EncodeError> {
    let mut sec5 = vec![0u8; 21];
    sec5[0..4].copy_from_slice(&21u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&drt.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20] = 0; // original field type = floating point
    Ok(sec5)
}

fn wrap_section7(payload: Vec<u8>) -> Vec<u8> {
    let sec_len = 5 + payload.len();
    let mut sec7 = Vec::with_capacity(sec_len);
    sec7.extend_from_slice(&(sec_len as u32).to_be_bytes());
    sec7.push(7);
    sec7.extend_from_slice(&payload);
    sec7
}

#[inline]
fn quantize_sample(v: f64, d_factor: f64, ref_f64: f64, inv_bin: f64, max_int: u64) -> u64 {
    let q = ((v * d_factor - ref_f64) * inv_bin).round();
    if q <= 0.0 {
        0
    } else if q >= max_int as f64 {
        max_int
    } else {
        q as u64
    }
}

/// Encode GRIB2 Sections 5, 6, and 7 for `values` according to `packing`.
pub fn pack_grib2_sections_5_6_7(
    values: &[f64],
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), EncodeError> {
    let (sec6, has_nan) = build_section6(values);

    match packing {
        PackingSpec::Simple {
            bits_per_value,
            decimal_scale_factor,
        } => {
            if bits_per_value > 24 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("simple packing bits_per_value={bits_per_value} exceeds max 24"),
                });
            }
            let (sp, n_coded) =
                compute_scale_params(values, has_nan, bits_per_value, decimal_scale_factor)?;
            let sec5 = build_section5_simple_like(0, n_coded, &sp)?;
            if sp.is_constant || sp.bpv == 0 || n_coded == 0 {
                return Ok((sec5, sec6, vec![0, 0, 0, 5, 7]));
            }

            let d_factor = 10.0_f64.powi(sp.dec_scale as i32);
            let ref_f64 = sp.ref_f32 as f64;
            let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
            let max_int = (1u64 << sp.bpv) - 1;

            let payload = match sp.bpv {
                8 => {
                    let mut out = Vec::with_capacity(n_coded);
                    for &v in values {
                        if !v.is_nan() {
                            out.push(quantize_sample(v, d_factor, ref_f64, inv_bin, max_int) as u8);
                        }
                    }
                    out
                }
                16 => {
                    let mut out = Vec::with_capacity(n_coded * 2);
                    for &v in values {
                        if !v.is_nan() {
                            let q = quantize_sample(v, d_factor, ref_f64, inv_bin, max_int) as u16;
                            out.extend_from_slice(&q.to_be_bytes());
                        }
                    }
                    out
                }
                bpv => {
                    let mut bw = BitWriter::with_capacity_bits(n_coded * bpv as usize);
                    for &v in values {
                        if !v.is_nan() {
                            let q = quantize_sample(v, d_factor, ref_f64, inv_bin, max_int);
                            bw.write_bits(q, bpv);
                        }
                    }
                    bw.finish()
                }
            };
            Ok((sec5, sec6, wrap_section7(payload)))
        }
        PackingSpec::Ieee { precision } => {
            if precision != 1 && precision != 2 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("IEEE packing precision={precision} must be 1 (f32) or 2 (f64)"),
                });
            }
            let n_coded = if has_nan {
                values.iter().filter(|v| !v.is_nan()).count()
            } else {
                values.len()
            };
            let mut sec5 = vec![0u8; 12];
            sec5[0..4].copy_from_slice(&12u32.to_be_bytes());
            sec5[4] = 5;
            sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
            sec5[9..11].copy_from_slice(&4u16.to_be_bytes());
            sec5[11] = precision;

            let elem_bytes = if precision == 1 { 4 } else { 8 };
            let mut payload = Vec::with_capacity(n_coded * elem_bytes);
            if precision == 1 {
                for &v in values {
                    if !v.is_nan() {
                        payload.extend_from_slice(&(v as f32).to_be_bytes());
                    }
                }
            } else {
                for &v in values {
                    if !v.is_nan() {
                        payload.extend_from_slice(&v.to_be_bytes());
                    }
                }
            }
            Ok((sec5, sec6, wrap_section7(payload)))
        }
        PackingSpec::Png {
            bits_per_value,
            decimal_scale_factor,
        } => {
            if !matches!(bits_per_value, 0 | 8 | 16 | 24) {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!(
                        "PNG packing bits_per_value={bits_per_value} must be 8, 16, or 24"
                    ),
                });
            }
            let (sp, n_coded) =
                compute_scale_params(values, has_nan, bits_per_value, decimal_scale_factor)?;
            let sec5 = build_section5_simple_like(41, n_coded, &sp)?;
            if sp.is_constant || sp.bpv == 0 || n_coded == 0 {
                return Ok((sec5, sec6, vec![0, 0, 0, 5, 7]));
            }

            let d_factor = 10.0_f64.powi(sp.dec_scale as i32);
            let ref_f64 = sp.ref_f32 as f64;
            let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
            let max_int = (1u64 << sp.bpv) - 1;

            let (width, height) = match (ni, nj) {
                (Some(w), Some(h)) if (w as usize).saturating_mul(h as usize) == n_coded => (w, h),
                _ => (
                    u32::try_from(n_coded).map_err(|_| EncodeError::InvalidParameter {
                        msg: format!("PNG coded point count {n_coded} exceeds u32::MAX"),
                    })?,
                    1,
                ),
            };

            let (color_type, bit_depth, bytes_per_pixel) = match sp.bpv {
                8 => (ColorType::Grayscale, BitDepth::Eight, 1usize),
                16 => (ColorType::Grayscale, BitDepth::Sixteen, 2usize),
                24 => (ColorType::Rgb, BitDepth::Eight, 3usize),
                other => {
                    return Err(EncodeError::UnsupportedPacking {
                        msg: format!("unexpected PNG bits_per_value={other}"),
                    });
                }
            };

            let mut raw_pixels = Vec::with_capacity(n_coded * bytes_per_pixel);
            match sp.bpv {
                8 => {
                    for &v in values {
                        if !v.is_nan() {
                            raw_pixels
                                .push(quantize_sample(v, d_factor, ref_f64, inv_bin, max_int) as u8);
                        }
                    }
                }
                16 => {
                    for &v in values {
                        if !v.is_nan() {
                            let q = quantize_sample(v, d_factor, ref_f64, inv_bin, max_int) as u16;
                            raw_pixels.extend_from_slice(&q.to_be_bytes());
                        }
                    }
                }
                24 => {
                    for &v in values {
                        if !v.is_nan() {
                            let q = quantize_sample(v, d_factor, ref_f64, inv_bin, max_int) as u32;
                            raw_pixels.push(((q >> 16) & 0xff) as u8);
                            raw_pixels.push(((q >> 8) & 0xff) as u8);
                            raw_pixels.push((q & 0xff) as u8);
                        }
                    }
                }
                _ => unreachable!(),
            }

            let mut png_bytes = Vec::new();
            {
                let mut encoder = PngEncoder::new(BufWriter::new(&mut png_bytes), width, height);
                encoder.set_color(color_type);
                encoder.set_depth(bit_depth);
                let mut writer =
                    encoder
                        .write_header()
                        .map_err(|e| EncodeError::EncodingFailed {
                            msg: format!("PNG header write failed: {e}"),
                        })?;
                writer
                    .write_image_data(&raw_pixels)
                    .map_err(|e| EncodeError::EncodingFailed {
                        msg: format!("PNG image write failed: {e}"),
                    })?;
            }

            Ok((sec5, sec6, wrap_section7(png_bytes)))
        }
    }
}
