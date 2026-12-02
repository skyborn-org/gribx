//! Pure-Rust GRIB2 data decoders for Templates `5.40` (JPEG2000), `5.41` (PNG),
//! and `5.42` (CCSDS/AEC).

use std::io::Cursor;

use hayro_jpeg2000::{DecodeSettings, DecoderContext, Image};
use png::{BitDepth, ColorType, Decoder as PngDecoder};
use rust_aec::{decode as aec_decode, flags_from_grib2_ccsds_flags, AecFlags, AecParams};

use crate::bitstream::{codes_pow10, codes_pow2, f32_be, signed2, u16_be, OutputSlice};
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
#[allow(clippy::too_many_arguments)]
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

/// Decode GRIB2 Template `5.40` (JPEG2000 Code Stream Format) via `hayro-jpeg2000`.
pub fn decode_grib2_jpeg2000(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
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

    // CRITICAL Pitfall #6 guard: hayro-jpeg2000 exposes samples as f32 (24-bit integer precision).
    // Never truncate >24-bit fields; reject immediately so callers can opt into fallback.
    if bpv > 24 {
        return Err(DecodeError::PrecisionLimitExceeded {
            bits_per_value: bpv,
            max_supported: 24,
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

    let settings = DecodeSettings {
        resolve_palette_indices: false,
        strict: false,
        target_resolution: None,
    };
    let image = Image::new(payload, &settings).map_err(|e| DecodeError::InvalidData {
        msg: format!("JPEG2000 header parse error: {e:?}"),
    })?;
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
    if comp_depth > 24 {
        return Err(DecodeError::PrecisionLimitExceeded {
            bits_per_value: comp_depth,
            max_supported: 24,
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
        });
    }
    let samples = comp.samples();
    if samples.len() < n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "JPEG2000 decoded {} samples, expected at least {n_vals}",
                samples.len()
            ),
        });
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);
    let max_val = if comp_depth == 0 {
        0i64
    } else {
        ((1u64 << comp_depth) - 1) as i64
    };

    let raw_iter = samples[..n_vals]
        .iter()
        .map(|&v| (v.round() as i64).clamp(0, max_val) as f64);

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

    let decoder = PngDecoder::new(Cursor::new(payload));
    let mut reader = decoder.read_info().map_err(|e| DecodeError::InvalidData {
        msg: format!("PNG header parse error: {e}"),
    })?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "PNG output buffer size overflow".to_string(),
        })?;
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
    let ccsds_block_size = tpl[11] as u32;
    let ccsds_rsi = u16_be(&tpl[12..14]) as u32;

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

    // Match `DataCcsdsPacking.cc::modify_aec_flags`: disable 3-byte packing and fix MSB byte order.
    let mut flags = flags_from_grib2_ccsds_flags(ccsds_flags);
    flags.remove(AecFlags::DATA_3BYTE);
    flags.insert(AecFlags::MSB);

    let params = AecParams::new(bpv, ccsds_block_size, ccsds_rsi, flags);
    let decoded = aec_decode(payload, params, n_vals).map_err(|e| DecodeError::InvalidData {
        msg: format!("CCSDS/AEC decode error: {e}"),
    })?;

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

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

    if decoded.len() < n_vals * nbytes {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "CCSDS decoded {} bytes, expected {}",
                decoded.len(),
                n_vals * nbytes
            ),
        });
    }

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
    fn jpeg2000_rejects_bpv_over_24() {
        let mut tpl = vec![0u8; 12];
        tpl[8] = 25;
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
                bits_per_value: 25,
                max_supported: 24,
                ..
            }
        ));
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
}
