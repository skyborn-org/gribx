//! Pure-Rust decoders for remaining GRIB1/GRIB2 data templates:
//! - GRIB2 Template `5.200` (`grid_run_length`)
//! - GRIB2 Template `5.61` (`grid_simple_log_preprocessing`)
//! - GRIB1 flag bit 4 (`grid_simple_matrix`)

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, read_bits_unchecked, signed2, u16_be, BitReader, OutputSlice,
};
use crate::decode::scanning::{unpack_simple_into, BitmapRef};
use crate::error::DecodeError;
use crate::header::SubmessageRef;

/// Decode GRIB2 Template `5.200` (`grid_run_length`, Run-length packing with level values).
///
/// Section 5 template layout (`tpl = &sec5[11..]`):
/// - `tpl[0]`: `bitsPerValue` (`1..=32`)
/// - `tpl[1..3]`: `maxLevelValue` (`mvl`, `u16` BE)
/// - `tpl[3..5]`: `numberOfLevelValues` (`mv`, `u16` BE)
/// - `tpl[5]`: `decimalScaleFactor` (`u8`)
/// - `tpl[6..6 + 2 * mv]`: `levelValues` lookup table (`mv` entries of `u16` BE)
///
/// Coded level `0` maps to `missing_value`; coded levels `1..=mv` map to `levelValues[idx - 1] * 10^(-decimalScaleFactor)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_grib2_run_length(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 6 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.200 header shorter than 6 bytes",
        });
    }
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }

    let bpv = tpl[0] as usize;
    if bpv == 0 || bpv > 32 {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB2 Template 5.200 invalid bitsPerValue={bpv}"),
        });
    }

    let mvl = u16_be(&tpl[1..3]) as usize;
    let mv = u16_be(&tpl[3..5]) as usize;
    let dec_scale = tpl[5] as i64;
    let table_end = 6usize.saturating_add(mv.saturating_mul(2));
    if tpl.len() < table_end {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.200 levelValues table truncated",
        });
    }

    let max_code = (1u64 << bpv) - 1;
    if (mvl as u64) > max_code {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB2 Template 5.200 maxLevelValue={mvl} exceeds max code {max_code}"),
        });
    }
    if mvl > mv {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 Template 5.200 maxLevelValue={mvl} exceeds numberOfLevelValues={mv}"
            ),
        });
    }

    if n_points == 0 {
        return Ok(());
    }

    let n_coded = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };

    if n_coded == 0 {
        out.fill(missing_value);
        return Ok(());
    }

    let d = codes_pow10(-dec_scale);
    let mut levels = Vec::with_capacity(mv + 1);
    levels.push(missing_value);
    for i in 0..mv {
        let raw = u16_be(&tpl[6 + 2 * i..8 + 2 * i]) as f64;
        levels.push(raw * d);
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_rle_run(
        lvl: usize,
        count: usize,
        mv: usize,
        n_coded: usize,
        levels: &[f64],
        bitmap: Option<BitmapRef<'_>>,
        missing_value: f64,
        coded_written: &mut usize,
        out_idx: &mut usize,
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        if lvl > mv {
            return Err(DecodeError::InvalidData {
                msg: format!("GRIB2 Template 5.200 level code {lvl} exceeds mv={mv}"),
            });
        }
        if coded_written.saturating_add(count) > n_coded {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB2 Template 5.200 expanded value count {} exceeds expected {n_coded}",
                    coded_written.saturating_add(count)
                ),
            });
        }
        let val = levels[lvl];
        *coded_written += count;
        match (bitmap, out) {
            (None, OutputSlice::F32(dst)) => {
                dst[*out_idx..*out_idx + count].fill(val as f32);
                *out_idx += count;
            }
            (None, OutputSlice::F64(dst)) => {
                dst[*out_idx..*out_idx + count].fill(val);
                *out_idx += count;
            }
            (Some(bmp), OutputSlice::F32(dst)) => {
                let m = missing_value as f32;
                let vf = val as f32;
                let mut rem = count;
                while rem > 0 {
                    if bmp.is_valid(*out_idx) {
                        dst[*out_idx] = vf;
                        rem -= 1;
                    } else {
                        dst[*out_idx] = m;
                    }
                    *out_idx += 1;
                }
            }
            (Some(bmp), OutputSlice::F64(dst)) => {
                let mut rem = count;
                while rem > 0 {
                    if bmp.is_valid(*out_idx) {
                        dst[*out_idx] = val;
                        rem -= 1;
                    } else {
                        dst[*out_idx] = missing_value;
                    }
                    *out_idx += 1;
                }
            }
        }
        Ok(())
    }

    let range = max_code - (mvl as u64);
    let mut coded_written: usize = 0;
    let mut out_idx: usize = 0;
    let mut cur_lvl: Option<usize> = None;
    let mut run_len: usize = 0;
    let mut factor: u64 = 1;

    if bpv == 8 {
        for &b in payload {
            let tok = b as usize;
            if tok <= mvl {
                if let Some(prev) = cur_lvl {
                    flush_rle_run(
                        prev,
                        run_len,
                        mv,
                        n_coded,
                        &levels,
                        bitmap,
                        missing_value,
                        &mut coded_written,
                        &mut out_idx,
                        out,
                    )?;
                    if coded_written == n_coded {
                        cur_lvl = None;
                        break;
                    }
                }
                cur_lvl = Some(tok);
                run_len = 1;
                factor = 1;
            } else {
                if cur_lvl.is_none() {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "GRIB2 Template 5.200 run-length token {tok} appeared before any level token"
                        ),
                    });
                }
                if range == 0 {
                    return Err(DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run-length token encountered with zero range"
                            .to_string(),
                    });
                }
                let digit = (tok - mvl - 1) as u64;
                let add = digit
                    .checked_mul(factor)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run length overflow".to_string(),
                    })?;
                run_len = run_len
                    .checked_add(add)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run length overflow".to_string(),
                    })?;
                factor = factor.saturating_mul(range);
            }
        }
    } else {
        let mut reader = BitReader::new(payload);
        while reader.remaining_bits() >= bpv {
            let tok = reader.read_u64(bpv)? as usize;
            if tok <= mvl {
                if let Some(prev) = cur_lvl {
                    flush_rle_run(
                        prev,
                        run_len,
                        mv,
                        n_coded,
                        &levels,
                        bitmap,
                        missing_value,
                        &mut coded_written,
                        &mut out_idx,
                        out,
                    )?;
                    if coded_written == n_coded {
                        cur_lvl = None;
                        break;
                    }
                }
                cur_lvl = Some(tok);
                run_len = 1;
                factor = 1;
            } else {
                if cur_lvl.is_none() {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "GRIB2 Template 5.200 run-length token {tok} appeared before any level token"
                        ),
                    });
                }
                if range == 0 {
                    return Err(DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run-length token encountered with zero range"
                            .to_string(),
                    });
                }
                let digit = (tok - mvl - 1) as u64;
                let add = digit
                    .checked_mul(factor)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run length overflow".to_string(),
                    })?;
                run_len = run_len
                    .checked_add(add)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB2 Template 5.200 run length overflow".to_string(),
                    })?;
                factor = factor.saturating_mul(range);
            }
        }
    }

    if let Some(prev) = cur_lvl {
        if coded_written < n_coded {
            flush_rle_run(
                prev,
                run_len,
                mv,
                n_coded,
                &levels,
                bitmap,
                missing_value,
                &mut coded_written,
                &mut out_idx,
                out,
            )?;
        }
    }

    if coded_written != n_coded {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 Template 5.200 decoded {coded_written} coded values, expected {n_coded}",
            ),
        });
    }

    // Fill any trailing bitmap-masked points after the last coded value.
    if let Some(bmp) = bitmap {
        while out_idx < n_points {
            debug_assert!(!bmp.is_valid(out_idx));
            let _ = bmp;
            out.set(out_idx, missing_value);
            out_idx += 1;
        }
    }
    Ok(())
}

/// Decode GRIB2 Template `5.61` (`grid_simple_log_preprocessing`).
///
/// Section 5 template layout (`tpl = &sec5[11..]`):
/// - `tpl[0..4]`: `referenceValue` (`f32` BE)
/// - `tpl[4..6]`: `binaryScaleFactor` (`signed2`)
/// - `tpl[6..8]`: `decimalScaleFactor` (`signed2`)
/// - `tpl[8]`: `bitsPerValue` (`u8`)
/// - `tpl[9..13]`: `preProcessingParameter` `b` (`f32` BE)
///
/// Reconstructs `exp(((raw * 2^E) + R) * 10^(-D)) - b` for valid points.
#[allow(clippy::too_many_arguments)]
pub fn decode_grib2_log_simple(
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 13 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.61 shorter than 13 bytes",
        });
    }
    if out.len() < n_points {
        return Err(DecodeError::BufferTooSmall {
            expected: n_points,
            actual: out.len(),
        });
    }
    if n_points == 0 {
        return Ok(());
    }

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8];
    let b = f32_be(&tpl[9..13]) as f64;

    if bpv > 32 {
        return Err(DecodeError::PrecisionLimitExceeded {
            bits_per_value: bpv,
            max_supported: 32,
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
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
    }

    if bpv == 0 {
        let val = ref_val.exp() - b;
        if let Some(bmp) = bitmap {
            for i in 0..n_points {
                out.set(i, if bmp.is_valid(i) { val } else { missing_value });
            }
        } else {
            out.fill(val);
        }
        return Ok(());
    }

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);
    let width = bpv as usize;

    if let Some(bmp) = bitmap {
        let n_coded = bmp.count_valid(n_points)?;
        let total_bits = width
            .checked_mul(n_coded)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "Template 5.61 packed bit count overflow".to_string(),
            })?;
        if total_bits.div_ceil(8) > payload.len() {
            return Err(DecodeError::Truncated {
                offset: payload.len(),
                msg: "Template 5.61 packed payload truncated",
            });
        }
        let mut reader = BitReader::new(payload);
        for i in 0..n_points {
            if bmp.is_valid(i) {
                let raw = reader.read_u64(width)? as f64;
                let y = ((raw * s) + ref_val) * d;
                out.set(i, y.exp() - b);
            } else {
                out.set(i, missing_value);
            }
        }
        return Ok(());
    }

    let total_bits = width
        .checked_mul(n_points)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "Template 5.61 packed bit count overflow".to_string(),
        })?;
    if total_bits.div_ceil(8) > payload.len() {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "Template 5.61 packed payload truncated",
        });
    }

    let mut bit_pos = 0usize;
    match out {
        OutputSlice::F32(dst) => {
            for slot in dst[..n_points].iter_mut() {
                let raw = read_bits_unchecked(payload, bit_pos, width) as f64;
                bit_pos += width;
                let y = ((raw * s) + ref_val) * d;
                *slot = (y.exp() - b) as f32;
            }
        }
        OutputSlice::F64(dst) => {
            for slot in dst[..n_points].iter_mut() {
                let raw = read_bits_unchecked(payload, bit_pos, width) as f64;
                bit_pos += width;
                let y = ((raw * s) + ref_val) * d;
                *slot = y.exp() - b;
            }
        }
    }
    Ok(())
}

/// Decode GRIB Edition 1 `grid_simple_matrix` (Section 4 flag bit 4 `0x10`, non-SH, non-complex).
///
/// Section 4 header layout (`sec4`):
/// - `sec4[0..3]`: section length
/// - `sec4[3]`: data flag (`0x10` bit set)
/// - `sec4[4..6]`: binary scale factor (`signed2`)
/// - `sec4[6..10]`: reference value (IBM System/360 float)
/// - `sec4[10]`: `bitsPerValue`
/// - `sec4[11..13]`: `octetAtWichPackedDataBegins` (`N1`, 1-based octet offset in Section 4, or 0)
/// - `sec4[13]`: `extendedFlag` (Code Table 11)
/// - `sec4[14..16]`: `NR` (rows per grid point matrix; 0 if scalar)
/// - `sec4[16..18]`: `NC` (columns per grid point matrix; 0 if scalar)
/// - `sec4[18]`: `coordinateFlag1`, `sec4[19]`: `NC1`
/// - `sec4[20]`: `coordinateFlag2`, `sec4[21]`: `NC2`
/// - `sec4[22]`: `physicalFlag1`, `sec4[23]`: `physicalFlag2`
/// - `sec4[24 .. 24 + 4*(NC1+NC2)]`: optional coordinate coefficients (`NC1 + NC2` 4-byte floats)
/// - followed by simple-packed data values.
#[allow(clippy::too_many_arguments)]
pub fn decode_grib1_matrix(
    sec4: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
    bin_scale: i32,
    dec_scale: i32,
    ref_val: f64,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if sec4.len() < 24 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 grid_simple_matrix Section 4 shorter than 24 bytes",
        });
    }

    let bpv = sec4[10];
    let octet_data_begins = u16_be(&sec4[11..13]) as usize;
    let ext_flag = sec4[13];
    if (ext_flag & 0x0c) != 0 {
        return Err(DecodeError::UnsupportedTemplate {
            edition: 1,
            packing_type: "grid_simple_matrix_secondary_bitmap".to_string(),
            template: None,
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
        });
    }

    let nr = u16_be(&sec4[14..16]) as usize;
    let nc = u16_be(&sec4[16..18]) as usize;
    let nc1 = sec4[19] as usize;
    let nc2 = sec4[21] as usize;

    let coef_bytes = nc1
        .checked_add(nc2)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB1 grid_simple_matrix coefficient count overflow".to_string(),
        })?;
    let coef_end = 24usize
        .checked_add(coef_bytes)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB1 grid_simple_matrix header offset overflow".to_string(),
        })?;
    if sec4.len() < coef_end {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 grid_simple_matrix coordinate coefficients truncated",
        });
    }

    let data_off = if octet_data_begins > coef_end && octet_data_begins - 1 <= sec4.len() {
        octet_data_begins - 1
    } else {
        coef_end
    };

    let total_values = if nr > 0 && nc > 0 {
        n_points
            .checked_mul(nr)
            .and_then(|v| v.checked_mul(nc))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 grid_simple_matrix total value count overflow".to_string(),
            })?
    } else {
        n_points
    };

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    unpack_simple_into(
        &sec4[data_off..],
        bpv,
        total_values,
        ref_val,
        s,
        d,
        bitmap,
        missing_value,
        out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::scanning::BitmapRef;
    use crate::header::SubmessageRef;

    fn dummy_sub() -> SubmessageRef {
        SubmessageRef {
            edition: 2,
            discipline: 0,
            msg_offset: 0,
            msg_len: 128,
            sub_index: 0,
            sections: [None; 8],
            md5_grid_section: [0; 16],
        }
    }

    #[test]
    fn run_length_handles_constant_all_missing_f32_and_errors() {
        let sub = dummy_sub();
        // Truncated template
        let mut buf = vec![0.0_f64; 2];
        let mut os = OutputSlice::F64(&mut buf);
        assert!(matches!(
            decode_grib2_run_length(&[8, 0, 1], &[], &sub, 2, None, f64::NAN, &mut os),
            Err(DecodeError::Truncated { .. })
        ));

        // Valid 5.200 template: bpv=8, mvl=2, mv=2, dec_scale=1, levels=[15, 25] -> [1.5, 2.5]
        let tpl = [8, 0, 2, 0, 2, 1, 0, 15, 0, 25];
        // Tokens: 1 (1.5), 1 (1.5), 0 (missing), 2, 5 (mvl=2 -> 5-2-1=2 -> 1+2=3x 2.5)
        let payload = [1u8, 1, 0, 2, 5];
        let mut out_f32 = vec![0.0_f32; 6];
        let mut os32 = OutputSlice::F32(&mut out_f32);
        decode_grib2_run_length(&tpl, &payload, &sub, 6, None, -9999.0, &mut os32).unwrap();
        assert_eq!(out_f32, vec![1.5, 1.5, -9999.0, 2.5, 2.5, 2.5]);

        // All masked by bitmap -> fills missing_value cleanly
        let bmp_bytes = [0b0000_0000u8];
        let bmp = Some(BitmapRef { bytes: &bmp_bytes });
        let mut out_masked = vec![0.0_f64; 4];
        let mut os_masked = OutputSlice::F64(&mut out_masked);
        decode_grib2_run_length(&tpl, &[], &sub, 4, bmp, -123.0, &mut os_masked).unwrap();
        assert_eq!(out_masked, vec![-123.0; 4]);
    }

    #[test]
    fn log_simple_handles_bpv0_f32_and_truncation() {
        let sub = dummy_sub();
        // bpv=0 constant: ref_val = ln(5.0), b = 2.0 -> exp(ln(5.0)) - 2.0 = 3.0
        let ln5 = 5.0_f32.ln();
        let mut tpl = Vec::new();
        tpl.extend_from_slice(&ln5.to_be_bytes());
        tpl.extend_from_slice(&0i16.to_be_bytes()); // bin=0
        tpl.extend_from_slice(&0i16.to_be_bytes()); // dec=0
        tpl.push(0); // bpv=0
        tpl.extend_from_slice(&2.0_f32.to_be_bytes());

        let bmp_bytes = [0b1010_0000u8];
        let bmp = Some(BitmapRef { bytes: &bmp_bytes });
        let mut out = vec![0.0_f32; 4];
        let mut os = OutputSlice::F32(&mut out);
        decode_grib2_log_simple(&tpl, &[], &sub, 4, bmp, -1.0, &mut os).unwrap();
        assert!((out[0] - 3.0).abs() < 1e-5);
        assert_eq!(out[1], -1.0);
        assert!((out[2] - 3.0).abs() < 1e-5);
        assert_eq!(out[3], -1.0);

        // Truncated template
        let mut out2 = vec![0.0_f64; 2];
        let mut os2 = OutputSlice::F64(&mut out2);
        assert!(matches!(
            decode_grib2_log_simple(&tpl[..8], &[], &sub, 2, None, f64::NAN, &mut os2),
            Err(DecodeError::Truncated { .. })
        ));
    }

    #[test]
    fn grib1_matrix_handles_coefs_octet_offset_and_truncation() {
        let sub = dummy_sub();
        // Build minimal 24-byte GRIB1 Sec 4 with NC1=1, NC2=1, octetAtWichPackedDataBegins=33 (0-based 32)
        let mut sec4 = vec![0u8; 36];
        sec4[0..3].copy_from_slice(&[0, 0, 36]);
        sec4[3] = 0x10;
        sec4[10] = 8; // bpv
        sec4[11..13].copy_from_slice(&33u16.to_be_bytes()); // 1-based octet 33 -> byte 32
        sec4[19] = 1; // NC1 = 1
        sec4[21] = 1; // NC2 = 1
                      // 4 bytes of data at offset 32..36
        sec4[32..36].copy_from_slice(&[1, 2, 3, 4]);

        let mut out = vec![0.0_f32; 4];
        let mut os = OutputSlice::F32(&mut out);
        decode_grib1_matrix(&sec4, &sub, 4, 0, 0, 10.0, None, f64::NAN, &mut os).unwrap();
        assert_eq!(out, vec![11.0, 12.0, 13.0, 14.0]);

        // Truncated Sec 4 (< 24 bytes)
        let mut os2 = OutputSlice::F32(&mut out);
        assert!(matches!(
            decode_grib1_matrix(&sec4[..20], &sub, 4, 0, 0, 0.0, None, f64::NAN, &mut os2),
            Err(DecodeError::Truncated { .. })
        ));
    }
}
