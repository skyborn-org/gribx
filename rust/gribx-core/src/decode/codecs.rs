//! Pure-Rust GRIB2 data decoders for Templates `5.40` (JPEG2000), `5.41` (PNG),
//! and `5.42` (CCSDS/AEC).

use std::io::Cursor;

use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};
use png::{BitDepth, ColorType, Decoder as PngDecoder};

use crate::bitstream::{codes_pow10, codes_pow2, f32_be, signed2, u16_be, OutputSlice};
use crate::decode::jump::{decode_ccsds_aec_into, decode_ccsds_aec_to_output};
use crate::decode::scanning::BitmapRef;
use crate::error::DecodeError;
use crate::header::SubmessageRef;

#[inline]
fn fill_constant_or_missing(
    n_points: usize,
    val: f64,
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
        for i in 0..n_points {
            out.set(i, if bmp.is_valid(i) { val } else { missing_value });
        }
    } else {
        out.fill(val);
    }
    Ok(())
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "generic sample writer takes unpacked iterator, GRIB scaling factors, bitmap, and output slice"
)]
fn write_scaled_samples<I>(
    mut raw_samples: I,
    n_points: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError>
where
    I: Iterator<Item = f64>,
{
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    match (bitmap, out) {
        (None, OutputSlice::F32(dst)) => {
            for slot in dst[..n_points].iter_mut() {
                let x = raw_samples.next().ok_or_else(|| DecodeError::InvalidData {
                    msg: "decoded sample stream ended early".to_string(),
                })?;
                *slot = (((x * bin_scale) + ref_val) * dec_scale) as f32;
            }
        }
        (None, OutputSlice::F64(dst)) => {
            for slot in dst[..n_points].iter_mut() {
                let x = raw_samples.next().ok_or_else(|| DecodeError::InvalidData {
                    msg: "decoded sample stream ended early".to_string(),
                })?;
                *slot = ((x * bin_scale) + ref_val) * dec_scale;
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
            for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                if bmp.is_valid(i) {
                    let x = raw_samples.next().ok_or_else(|| DecodeError::InvalidData {
                        msg: "decoded sample stream ended before bitmap finished".to_string(),
                    })?;
                    *slot = (((x * bin_scale) + ref_val) * dec_scale) as f32;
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
            for (i, slot) in dst[..n_points].iter_mut().enumerate() {
                if bmp.is_valid(i) {
                    let x = raw_samples.next().ok_or_else(|| DecodeError::InvalidData {
                        msg: "decoded sample stream ended before bitmap finished".to_string(),
                    })?;
                    *slot = ((x * bin_scale) + ref_val) * dec_scale;
                } else {
                    *slot = missing_value;
                }
            }
        }
    }
    Ok(())
}

struct SubBytePngIter<'a> {
    buf: &'a [u8],
    line_size: usize,
    width: usize,
    bits: usize,
    mask: u8,
    row: usize,
    col: usize,
    remaining: usize,
}

impl<'a> Iterator for SubBytePngIter<'a> {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let bit_idx = self.col * self.bits;
        let byte = self.buf[self.row * self.line_size + (bit_idx >> 3)];
        let shift = 8 - self.bits - (bit_idx & 7);
        let val = ((byte >> shift) & self.mask) as f64;
        self.col += 1;
        if self.col == self.width {
            self.col = 0;
            self.row += 1;
        }
        self.remaining -= 1;
        Some(val)
    }
}

/// Build shared `hayro-jpeg2000` decode settings without palette resolution or cancellation.
#[inline]
fn hayro_decode_settings(strict: bool) -> DecodeSettings {
    DecodeSettings {
        resolve_palette_indices: false,
        strict,
        target_resolution: None,
        cancel: None,
    }
}

/// Decode GRIB2 Template `5.40` (JPEG2000 Code Stream Format) via `hayro-jpeg2000`
/// for `<= 19`-bit codestreams and pure-Rust `crate::j2k` for `20..=32`-bit precision.
pub fn decode_grib2_jpeg2000(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    decode_grib2_jpeg2000_inner(
        tpl,
        payload,
        sub,
        n_points,
        n_points,
        bitmap,
        missing_value,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "GRIB2 JPEG2000 inner decoder receives template, payload, submessage metadata, safety cap, bitmap, and output buffer"
)]
pub(crate) fn decode_grib2_jpeg2000_inner(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    max_image_samples: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 10 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.40 shorter than 10 bytes",
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];

    if bpv > 32 {
        return Err(DecodeError::PrecisionLimitExceeded {
            bits_per_value: bpv,
            max_supported: 32,
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
        });
    }

    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    if bpv == 0 || payload.is_empty() {
        return fill_constant_or_missing(n_points, ref_val, bitmap, missing_value, out);
    }

    let n_vals = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if n_vals == 0 {
        return fill_constant_or_missing(n_points, missing_value, None, missing_value, out);
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    if bpv < 20 {
        let settings = hayro_decode_settings(false);
        let image = Image::new(payload, &settings).map_err(|e| DecodeError::InvalidData {
            msg: format!("JPEG2000 header parse error: {e:?}"),
        })?;
        if image.has_alpha() || image.color_space().num_channels() != 1 {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB2 JPEG2000 expected 1 component without alpha, got {} channels (alpha={})",
                    image.color_space().num_channels(),
                    image.has_alpha()
                ),
            });
        }
        let img_w = usize::try_from(image.width()).map_err(|_| DecodeError::InvalidData {
            msg: "JPEG2000 image width overflows usize".to_string(),
        })?;
        let img_h = usize::try_from(image.height()).map_err(|_| DecodeError::InvalidData {
            msg: "JPEG2000 image height overflows usize".to_string(),
        })?;
        let total_samples = img_w
            .checked_mul(img_h)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "JPEG2000 image dimensions overflow".to_string(),
            })?;
        if total_samples < n_vals
            || total_samples > max_image_samples
            || total_samples > crate::j2k::MAX_J2K_SAMPLES
        {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "JPEG2000 dimensions {img_w}x{img_h}={total_samples} outside valid range {n_vals}..={max_image_samples} (cap {})",
                    crate::j2k::MAX_J2K_SAMPLES
                ),
            });
        }
        let orig_depth = image.original_bit_depth();
        if orig_depth > 32 {
            return Err(DecodeError::PrecisionLimitExceeded {
                bits_per_value: orig_depth,
                max_supported: 32,
                msg_offset: sub.msg_offset,
                msg_len: sub.msg_len,
                sub_index: sub.sub_index,
            });
        }
        if orig_depth < 20 {
            let mut ctx = DecoderContext::default();
            let decoded = image
                .decode(&mut ctx)
                .map_err(|e| DecodeError::InvalidData {
                    msg: format!("JPEG2000 codestream decode error: {e:?}"),
                })?;
            let components = decoded.components();
            if components.len() != 1 {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "GRIB2 JPEG2000 expected 1 component, got {}",
                        components.len()
                    ),
                });
            }
            let comp = &components[0];
            let comp_depth = comp.bit_depth();
            if comp_depth > 32 {
                return Err(DecodeError::PrecisionLimitExceeded {
                    bits_per_value: comp_depth,
                    max_supported: 32,
                    msg_offset: sub.msg_offset,
                    msg_len: sub.msg_len,
                    sub_index: sub.sub_index,
                });
            }
            if comp_depth < 20 {
                let samples = comp.samples();
                if samples.len() < n_vals {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "JPEG2000 decoded {} samples, expected at least {n_vals}",
                            samples.len()
                        ),
                    });
                }

                let max_val = if comp_depth == 0 {
                    0i64
                } else {
                    ((1u64 << comp_depth) - 1) as i64
                };

                let raw_iter = samples[..n_vals]
                    .iter()
                    .map(|&v| (v.round() as i64).clamp(0, max_val) as f64);

                return write_scaled_samples(
                    raw_iter,
                    n_points,
                    ref_val,
                    s,
                    d,
                    bitmap,
                    missing_value,
                    out,
                );
            }
        }
    }

    // High-precision pure-Rust J2K path (`20..=32`-bit, exact i64 5/3 and f64 9/7 DWT).
    let decoded =
        crate::j2k::decoder::decode_j2k_u32_with_bounds(payload, n_vals, max_image_samples)?;
    if decoded.bit_depth > 32 {
        return Err(DecodeError::PrecisionLimitExceeded {
            bits_per_value: decoded.bit_depth,
            max_supported: 32,
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
        });
    }
    if decoded.samples.len() < n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "JPEG2000 decoded {} samples, expected at least {n_vals}",
                decoded.samples.len()
            ),
        });
    }
    let raw_iter = decoded.samples[..n_vals].iter().map(|&v| v as f64);
    write_scaled_samples(
        raw_iter,
        n_points,
        ref_val,
        s,
        d,
        bitmap,
        missing_value,
        out,
    )
}

/// Decode GRIB2 Template `5.41` (Portable Network Graphics / PNG) via `png`.
pub fn decode_grib2_png(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    decode_grib2_png_inner(
        tpl,
        payload,
        sub,
        n_points,
        n_points,
        bitmap,
        missing_value,
        out,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "GRIB2 PNG inner decoder receives template, payload, submessage metadata, safety cap, bitmap, and output buffer"
)]
pub(crate) fn decode_grib2_png_inner(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    max_image_samples: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 10 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.41 shorter than 10 bytes",
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];

    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    if bpv == 0 || payload.is_empty() {
        return fill_constant_or_missing(n_points, ref_val, bitmap, missing_value, out);
    }

    let n_vals = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if n_vals == 0 {
        return fill_constant_or_missing(n_points, missing_value, None, missing_value, out);
    }

    let max_png_bytes = max_image_samples
        .saturating_mul(8)
        .saturating_add(1024 * 1024)
        .min(crate::j2k::MAX_J2K_SAMPLES.saturating_mul(2));
    let decoder = PngDecoder::new_with_limits(
        Cursor::new(payload),
        png::Limits {
            bytes: max_png_bytes,
        },
    );
    let mut reader = decoder.read_info().map_err(|e| DecodeError::InvalidData {
        msg: format!("PNG header parse error: {e}"),
    })?;
    let hdr_info = reader.info();
    let hdr_w = hdr_info.width as usize;
    let hdr_h = hdr_info.height as usize;
    let hdr_pixels = hdr_w
        .checked_mul(hdr_h)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "PNG dimensions overflow".to_string(),
        })?;
    if hdr_pixels < n_vals
        || hdr_pixels > max_image_samples
        || hdr_pixels > crate::j2k::MAX_J2K_SAMPLES
    {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "PNG dimensions {hdr_w}x{hdr_h}={hdr_pixels} outside valid range {n_vals}..={max_image_samples} (cap {})",
                crate::j2k::MAX_J2K_SAMPLES
            ),
        });
    }
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "PNG output buffer size overflow".to_string(),
        })?;
    if buf_size > max_png_bytes {
        return Err(DecodeError::InvalidData {
            msg: format!("PNG output buffer size {buf_size} exceeds cap {max_png_bytes}"),
        });
    }
    let mut buf = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| DecodeError::InvalidData {
            msg: format!("PNG frame decode error: {e}"),
        })?;

    let width = info.width as usize;
    let height = info.height as usize;
    let total_pixels = width
        .checked_mul(height)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "PNG dimensions overflow".to_string(),
        })?;
    if total_pixels < n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!("PNG decoded {total_pixels} pixels, expected at least {n_vals}"),
        });
    }

    let line_size = info.line_size;
    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    match (info.color_type, info.bit_depth) {
        (ColorType::Grayscale, BitDepth::One | BitDepth::Two | BitDepth::Four) => {
            let bits = info.bit_depth as usize;
            let iter = SubBytePngIter {
                buf: &buf,
                line_size,
                width,
                bits,
                mask: (1u8 << bits) - 1,
                row: 0,
                col: 0,
                remaining: n_vals,
            };
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        (ColorType::Grayscale, BitDepth::Eight) => {
            let iter = buf
                .chunks_exact(line_size)
                .take(height)
                .flat_map(|row| row[..width].iter().map(|&b| b as f64))
                .take(n_vals);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        (ColorType::Grayscale, BitDepth::Sixteen) => {
            let iter = buf
                .chunks_exact(line_size)
                .take(height)
                .flat_map(|row| {
                    row[..width * 2]
                        .chunks_exact(2)
                        .map(|c| u16::from_be_bytes([c[0], c[1]]) as f64)
                })
                .take(n_vals);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        (ColorType::Rgb, BitDepth::Eight) => {
            let iter = buf
                .chunks_exact(line_size)
                .take(height)
                .flat_map(|row| {
                    row[..width * 3].chunks_exact(3).map(|c| {
                        (((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32)) as f64
                    })
                })
                .take(n_vals);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        (ColorType::Rgba, BitDepth::Eight) => {
            let iter = buf
                .chunks_exact(line_size)
                .take(height)
                .flat_map(|row| {
                    row[..width * 4]
                        .chunks_exact(4)
                        .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64)
                })
                .take(n_vals);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        (ct, bd) => Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB2 PNG color/depth combination: {ct:?} {bd:?}"),
        }),
    }
}

/// Decode GRIB2 Template `5.42` (CCSDS Recommended Lossless Compression / AEC) via `rust-aec`.
pub fn decode_grib2_ccsds(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 14 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.42 shorter than 14 bytes",
        });
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];
    let ccsds_flags = tpl[10];
    let ccsds_block_size = tpl[11];
    let ccsds_rsi = u16_be(&tpl[12..14]);

    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    if bpv == 0 || payload.is_empty() {
        return fill_constant_or_missing(n_points, ref_val, bitmap, missing_value, out);
    }

    let n_vals = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if n_vals == 0 {
        return fill_constant_or_missing(n_points, missing_value, None, missing_value, out);
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    if bitmap.is_none() {
        return decode_ccsds_aec_to_output(
            payload,
            bpv,
            ccsds_block_size,
            ccsds_rsi,
            ccsds_flags,
            n_points,
            ref_val,
            s,
            d,
            out,
        );
    }

    let nbytes = match bpv {
        1..=8 => 1usize,
        9..=16 => 2usize,
        17..=32 => 4usize,
        other => {
            return Err(DecodeError::InvalidData {
                msg: format!("invalid CCSDS bitsPerValue {other}"),
            });
        }
    };

    let mut decoded = vec![0u8; n_vals * nbytes];
    decode_ccsds_aec_into(
        payload,
        bpv,
        ccsds_block_size,
        ccsds_rsi,
        ccsds_flags,
        n_vals,
        &mut decoded,
    )?;

    match nbytes {
        1 => {
            let iter = decoded[..n_vals].iter().map(|&b| b as f64);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        2 => {
            let iter = decoded[..n_vals * 2]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]) as f64);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        4 => {
            let iter = decoded[..n_vals * 4]
                .chunks_exact(4)
                .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64);
            write_scaled_samples(iter, n_points, ref_val, s, d, bitmap, missing_value, out)
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_sub() -> SubmessageRef {
        SubmessageRef {
            msg_offset: 0,
            msg_len: 100,
            sub_index: 0,
            edition: 2,
            discipline: 0,
            sections: [None; 8],
            md5_grid_section: [0; 16],
        }
    }

    #[test]
    fn jpeg2000_rejects_bpv_over_32() {
        let mut tpl = vec![0u8; 12];
        tpl[8] = 33;
        let mut out = vec![0.0_f64; 4];
        let mut os = OutputSlice::F64(&mut out);
        let err = decode_grib2_jpeg2000(
            &tpl,
            &[0xff, 0x4f],
            &dummy_sub(),
            4,
            None,
            f64::NAN,
            &mut os,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            DecodeError::PrecisionLimitExceeded {
                bits_per_value: 33,
                max_supported: 32,
                ..
            }
        ));
    }

    #[test]
    fn jpeg2000_lossless_and_hayro_cross_decode_all_depths() {
        for bpv in [1u8, 8, 12, 16, 24, 25, 28, 31, 32] {
            let w = 23usize;
            let h = 19usize;
            let max_val = if bpv == 32 {
                u32::MAX as u64
            } else {
                (1u64 << bpv) - 1
            };
            let samples: Vec<u32> = (0..(w * h))
                .map(|i| {
                    let frac = ((i * 131 + 17) % (w * h)) as u64;
                    ((frac * max_val) / ((w * h) as u64 - 1)) as u32
                })
                .collect();

            let j2k = crate::j2k::encode_j2k_u32(&samples, w, h, bpv, false, 255).unwrap();

            // Pure-Rust decoder round-trip must be bit-exact for all depths 1..=32.
            let dec = crate::j2k::decode_j2k_u32(&j2k).unwrap();
            assert_eq!(dec.width, w);
            assert_eq!(dec.height, h);
            assert_eq!(dec.bit_depth, bpv);
            assert_eq!(dec.samples, samples, "pure-Rust J2K mismatch at bpv={bpv}");

            // Cross-decode via hayro-jpeg2000 for bpv <= 24.
            if bpv < 20 {
                let settings = hayro_decode_settings(true);
                let image = Image::new(&j2k, &settings).unwrap();
                let mut ctx = DecoderContext::default();
                let hayro_dec = image.decode(&mut ctx).unwrap();
                let h_samples = hayro_dec.components()[0].samples();
                for (i, (&orig, &got)) in samples.iter().zip(h_samples.iter()).enumerate() {
                    assert_eq!(
                        got.round() as u32,
                        orig,
                        "hayro cross-decode mismatch at bpv={bpv} idx={i}"
                    );
                }
            }

            // Full GRIB2 5.40 template decode path (including >24-bit without f32 truncation).
            let mut tpl = vec![0u8; 12];
            tpl[8] = bpv;
            let mut out = vec![0.0_f64; w * h];
            let mut os = OutputSlice::F64(&mut out);
            decode_grib2_jpeg2000(&tpl, &j2k, &dummy_sub(), w * h, None, f64::NAN, &mut os)
                .unwrap();
            for (i, (&orig, &got)) in samples.iter().zip(out.iter()).enumerate() {
                assert_eq!(
                    got as u32, orig,
                    "decode_grib2_jpeg2000 mismatch at bpv={bpv} idx={i}"
                );
            }
        }
    }

    #[test]
    fn jpeg2000_1d_strip_lossy_and_multi_codeblock_200x200() {
        // 1D strip (bitmap packing layout N x 1)
        let strip: Vec<u32> = (0..137).map(|i| ((i * 73) % 4096) as u32).collect();
        let j2k_strip = crate::j2k::encode_j2k_u32(&strip, 137, 1, 12, false, 255).unwrap();
        let dec_strip = crate::j2k::decode_j2k_u32(&j2k_strip).unwrap();
        assert_eq!(dec_strip.samples, strip);
        let settings = DecodeSettings::default();
        let img_strip = Image::new(&j2k_strip, &settings).unwrap();
        let mut ctx = DecoderContext::default();
        let h_strip = img_strip.decode(&mut ctx).unwrap();
        for (i, (&a, &b)) in strip
            .iter()
            .zip(h_strip.components()[0].samples().iter())
            .enumerate()
        {
            assert_eq!(b.round() as u32, a, "1D strip hayro mismatch at {i}");
        }

        // Multi-codeblock 200x200 lossless + lossy (target_ratio = 8)
        let w = 200usize;
        let h = 200usize;
        let smooth: Vec<u32> = (0..w * h)
            .map(|idx| {
                let y = idx / w;
                let x = idx % w;
                let v = ((x as f64 / 20.0).sin() + (y as f64 / 25.0).cos() + 2.0) * 15000.0;
                v.round() as u32
            })
            .collect();

        // Lossless 200x200
        let j2k_ll = crate::j2k::encode_j2k_u32(&smooth, w, h, 16, false, 255).unwrap();
        let dec_ll = crate::j2k::decode_j2k_u32(&j2k_ll).unwrap();
        assert_eq!(dec_ll.samples, smooth);
        let img_ll = Image::new(&j2k_ll, &settings).unwrap();
        let h_ll = img_ll.decode(&mut ctx).unwrap();
        for (i, (&a, &b)) in smooth
            .iter()
            .zip(h_ll.components()[0].samples().iter())
            .enumerate()
        {
            assert_eq!(
                b.round() as u32,
                a,
                "200x200 lossless hayro mismatch at {i}"
            );
        }

        // Lossy 200x200 at ratio 8
        let j2k_lossy = crate::j2k::encode_j2k_u32(&smooth, w, h, 16, true, 8).unwrap();
        let raw_bytes = (w * h * 16) / 8;
        assert!(
            j2k_lossy.len() <= raw_bytes / 6,
            "lossy size {} not compressed enough vs raw {}",
            j2k_lossy.len(),
            raw_bytes
        );
        let dec_lossy = crate::j2k::decode_j2k_u32(&j2k_lossy).unwrap();
        let img_lossy = Image::new(&j2k_lossy, &settings).unwrap();
        let h_lossy = img_lossy.decode(&mut ctx).unwrap();
        let mut max_err = 0i64;
        for (i, (&a, &b)) in smooth.iter().zip(dec_lossy.samples.iter()).enumerate() {
            max_err = max_err.max((a as i64 - b as i64).abs());
            let hb = h_lossy.components()[0].samples()[i].round() as i64;
            assert!(
                (b as i64 - hb).abs() <= 4,
                "pure-Rust vs hayro lossy divergence at {i}: {b} vs {hb}"
            );
        }
        assert!(max_err < 1000, "lossy max_err too high: {max_err}");

        // Large 1D strips crossing multiple 2^15=32768 precincts (e.g. 181x360 bitmap = 61,960 pts)
        for &(len, bpv) in &[
            (40_000usize, 16u8),
            (61_960, 8),
            (61_960, 16),
            (61_960, 24),
            (61_960, 25),
            (61_960, 32),
            (65_536, 16),
            (65_536, 25),
        ] {
            let max_v = if bpv == 32 {
                u32::MAX as u64
            } else {
                (1u64 << bpv) - 1
            };
            let large_strip: Vec<u32> = (0..len)
                .map(|i| (((i as u64 * 2654435761) ^ (i as u64 >> 3)) & max_v) as u32)
                .collect();
            let j2k_large =
                crate::j2k::encode_j2k_u32(&large_strip, len, 1, bpv, false, 255).unwrap();
            let dec_large = crate::j2k::decode_j2k_u32(&j2k_large).unwrap();
            assert_eq!(
                dec_large.samples, large_strip,
                "large 1D strip pure-Rust mismatch len={len} bpv={bpv}"
            );
            if bpv < 20 {
                let mut h_ctx = DecoderContext::default();
                let img_large = Image::new(&j2k_large, &settings).unwrap();
                let h_large = img_large.decode(&mut h_ctx).unwrap();
                for (i, (&a, &b)) in large_strip
                    .iter()
                    .zip(h_large.components()[0].samples().iter())
                    .enumerate()
                {
                    assert_eq!(
                        b.round() as u32,
                        a,
                        "large 1D strip hayro mismatch len={len} bpv={bpv} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn png_subbyte_1_2_4_bit_grayscale() {
        for (bd, packed_row) in [
            (BitDepth::One, vec![0b1010_0000u8]),
            (BitDepth::Two, vec![0b01_10_11_00u8]),
            (BitDepth::Four, vec![0x3a, 0xf2]),
        ] {
            let mut png_bytes = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut png_bytes, 4, 1);
                enc.set_color(ColorType::Grayscale);
                enc.set_depth(bd);
                let mut writer = enc.write_header().unwrap();
                writer.write_image_data(&packed_row).unwrap();
            }
            let mut tpl = vec![0u8; 10];
            tpl[8] = bd as u8;
            let mut out = vec![0.0_f64; 4];
            let mut os = OutputSlice::F64(&mut out);
            decode_grib2_png(&tpl, &png_bytes, &dummy_sub(), 4, None, f64::NAN, &mut os).unwrap();
            match bd {
                BitDepth::One => assert_eq!(out, vec![1.0, 0.0, 1.0, 0.0]),
                BitDepth::Two => assert_eq!(out, vec![1.0, 2.0, 3.0, 0.0]),
                BitDepth::Four => assert_eq!(out, vec![3.0, 10.0, 15.0, 2.0]),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn lossy_97_mid_bitplane_truncated_matches_hayro_iso_exact() {
        let ny = 32usize;
        let nx = 48usize;
        let mut field = Vec::with_capacity(ny * nx);
        for y in 0..ny {
            let yy = y as f64 / (ny - 1) as f64;
            for x in 0..nx {
                let xx = x as f64 / (nx - 1) as f64;
                field.push(260.0 + 15.0 * (6.0 * yy).sin() * (8.0 * xx).cos() + 2.0 * yy);
            }
        }
        let min_v = field.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = field.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ref_val = (min_v as f32) as f64;
        let settings = hayro_decode_settings(false);
        for &ratio in &[10u8, 20] {
            for &bpv in &[20u8, 23, 24] {
                let span = max_v - ref_val;
                let bin_scale = ((span / ((1u64 << bpv) - 1) as f64).log2().ceil() as i32).max(-30);
                let s = 2.0_f64.powi(bin_scale);
                let max_sample = (1u64 << bpv) - 1;
                let samples: Vec<u32> = field
                    .iter()
                    .map(|&v| ((v - ref_val) / s).round().clamp(0.0, max_sample as f64) as u32)
                    .collect();
                let cs = crate::j2k::encode_j2k_u32(&samples, nx, ny, bpv, false, ratio).unwrap();
                let j2k_dec = crate::j2k::decode_j2k_u32(&cs).unwrap();
                let img = Image::new(&cs, &settings).unwrap();
                let mut ctx = DecoderContext::default();
                let hayro_dec = img.decode(&mut ctx).unwrap();
                let hs = hayro_dec.components()[0].samples();
                for (i, (&jr, &hf)) in j2k_dec.samples.iter().zip(hs.iter()).enumerate() {
                    let hr = (hf.round() as i64).clamp(0, max_sample as i64) as u32;
                    assert_eq!(
                        jr, hr,
                        "9/7 ISO parity mismatch at ratio={ratio} bpv={bpv} idx={i}"
                    );
                }
            }
        }
    }

    #[test]
    fn ccsds_decode_grib2_fused_and_bitmap_parity() {
        let n = 195usize;
        let vals: Vec<f64> = (0..n)
            .map(|i| 250.0 + ((i * 73) % 1024) as f64 * 0.125)
            .collect();
        for &(bpv, dec_scale) in &[(8u8, 0i16), (16, 1), (24, -1)] {
            let mut s567 = Vec::new();
            crate::encode::append_grib2_sections_5_6_7(
                &mut s567,
                crate::encode::InputValues::F64(&vals),
                crate::encode::PackingSpec::Ccsds {
                    bits_per_value: bpv,
                    decimal_scale_factor: dec_scale,
                    block_size: 16,
                    rsi: 4,
                    flags: crate::encode::DEFAULT_CCSDS_FLAGS,
                },
                None,
                None,
            )
            .unwrap();
            let s5_len = u32::from_be_bytes([s567[0], s567[1], s567[2], s567[3]]) as usize;
            let s6_len = u32::from_be_bytes([
                s567[s5_len],
                s567[s5_len + 1],
                s567[s5_len + 2],
                s567[s5_len + 3],
            ]) as usize;
            let tpl = &s567[11..s5_len];
            let payload = &s567[s5_len + s6_len + 5..];

            let mut fused_f64 = vec![0.0_f64; n];
            let mut out64 = OutputSlice::F64(&mut fused_f64);
            decode_grib2_ccsds(tpl, payload, &dummy_sub(), n, None, f64::NAN, &mut out64).unwrap();

            // Compare against all-ones bitmap path (which exercises buffered decode + write_scaled_samples).
            let bmp_all_valid = vec![0xffu8; n.div_ceil(8)];
            let mut bmp_f64 = vec![0.0_f64; n];
            let mut out_bmp64 = OutputSlice::F64(&mut bmp_f64);
            decode_grib2_ccsds(
                tpl,
                payload,
                &dummy_sub(),
                n,
                Some(BitmapRef {
                    bytes: &bmp_all_valid,
                }),
                f64::NAN,
                &mut out_bmp64,
            )
            .unwrap();

            for i in 0..n {
                assert_eq!(
                    fused_f64[i].to_bits(),
                    bmp_f64[i].to_bits(),
                    "fused vs bitmap decode_grib2_ccsds mismatch bpv={bpv} idx={i}"
                );
            }

            let mut fused_f32 = vec![0.0_f32; n];
            let mut out32 = OutputSlice::F32(&mut fused_f32);
            decode_grib2_ccsds(tpl, payload, &dummy_sub(), n, None, f64::NAN, &mut out32).unwrap();
            for i in 0..n {
                assert_eq!(
                    fused_f32[i].to_bits(),
                    (bmp_f64[i] as f32).to_bits(),
                    "fused f32 decode_grib2_ccsds mismatch bpv={bpv} idx={i}"
                );
            }
        }
    }

    #[test]
    fn jpeg2000_and_png_reject_oversized_header_dimensions_before_alloc() {
        // 1) J2K SIZ height mutated to 0x72000001 on a 24-point codestream.
        let samples: Vec<u32> = (0..24).collect();
        let mut j2k = crate::j2k::encode_j2k_u32(&samples, 24, 1, 16, false, 255).unwrap();
        // SOC (2) + SIZ marker (2) + Lsiz (2) + Rsiz (2) + Xsiz (4) = offset 12 for Ysiz.
        assert_eq!(&j2k[0..4], &[0xFF, 0x4F, 0xFF, 0x51]);
        j2k[12..16].copy_from_slice(&0x7200_0001u32.to_be_bytes());
        let mut tpl_j2k = vec![0u8; 12];
        tpl_j2k[8] = 16;
        let mut out = vec![0.0_f64; 24];
        let mut os = OutputSlice::F64(&mut out);
        let err = decode_grib2_jpeg2000(&tpl_j2k, &j2k, &dummy_sub(), 24, None, f64::NAN, &mut os)
            .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        // 2) Minimal valid-CRC PNG IHDR claiming 100_000 x 100_000 grayscale 8-bit.
        let mut png_bytes = vec![137, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::with_capacity(17);
        ihdr.extend_from_slice(b"IHDR");
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        let mut crc = 0xFFFF_FFFFu32;
        for &b in &ihdr {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
        }
        crc = !crc;
        png_bytes.extend_from_slice(&13u32.to_be_bytes());
        png_bytes.extend_from_slice(&ihdr);
        png_bytes.extend_from_slice(&crc.to_be_bytes());
        let mut tpl_png = vec![0u8; 12];
        tpl_png[8] = 8;
        let mut os_png = OutputSlice::F64(&mut out);
        let err_png = decode_grib2_png(
            &tpl_png,
            &png_bytes,
            &dummy_sub(),
            24,
            None,
            f64::NAN,
            &mut os_png,
        )
        .unwrap_err();
        assert!(matches!(err_png, DecodeError::InvalidData { .. }));
    }

    #[test]
    fn padded_bitmap_png_and_20bit_j2k_decode_in_full_and_compact_modes() {
        let bmp_bytes = [0b1110_0000u8];
        let bmp = BitmapRef { bytes: &bmp_bytes };

        // 1) Padded 2x2 PNG (4 pixels for 3 valid samples, 4 grid points)
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
            enc.set_color(ColorType::Grayscale);
            enc.set_depth(BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[10, 20, 30, 0]).unwrap();
        }
        let mut tpl_png = vec![0u8; 10];
        tpl_png[8] = 8;

        let mut dense_png = vec![0.0_f64; 4];
        decode_grib2_png_inner(
            &tpl_png,
            &png_bytes,
            &dummy_sub(),
            4,
            4,
            Some(bmp),
            f64::NAN,
            &mut OutputSlice::F64(&mut dense_png),
        )
        .unwrap();
        assert_eq!(&dense_png[..3], &[10.0, 20.0, 30.0]);
        assert!(dense_png[3].is_nan());

        let mut compact_png = vec![0.0_f64; 3];
        decode_grib2_png_inner(
            &tpl_png,
            &png_bytes,
            &dummy_sub(),
            3,
            4,
            None,
            f64::NAN,
            &mut OutputSlice::F64(&mut compact_png),
        )
        .unwrap();
        assert_eq!(compact_png, vec![10.0, 20.0, 30.0]);

        // 2) Padded 2x2 20-bit J2K (4 samples for 3 valid samples, 4 grid points)
        let j2k = crate::j2k::encode_j2k_u32(&[100, 200, 300, 0], 2, 2, 20, false, 255).unwrap();
        let mut tpl_j2k = vec![0u8; 12];
        tpl_j2k[8] = 20;

        let mut dense_j2k = vec![0.0_f64; 4];
        decode_grib2_jpeg2000_inner(
            &tpl_j2k,
            &j2k,
            &dummy_sub(),
            4,
            4,
            Some(bmp),
            f64::NAN,
            &mut OutputSlice::F64(&mut dense_j2k),
        )
        .unwrap();
        assert_eq!(&dense_j2k[..3], &[100.0, 200.0, 300.0]);
        assert!(dense_j2k[3].is_nan());

        let mut compact_j2k = vec![0.0_f64; 3];
        decode_grib2_jpeg2000_inner(
            &tpl_j2k,
            &j2k,
            &dummy_sub(),
            3,
            4,
            None,
            f64::NAN,
            &mut OutputSlice::F64(&mut compact_j2k),
        )
        .unwrap();
        assert_eq!(compact_j2k, vec![100.0, 200.0, 300.0]);
    }
}
