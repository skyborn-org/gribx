//! GRIB Edition 1 binary data decoders:
//! `grid_simple`, `grid_ieee`, `grid_second_order*` (all 4 Pitfall #2 variants),
//! `spectral_simple`, and `spectral_complex` (Pitfall #3).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, f64_be, ibm_to_f64, signed2, u16_be, u32_be, OutputSlice,
};
use crate::decode::extra_codecs::decode_grib1_matrix;
use crate::decode::grib2::ComplexInts;
use crate::decode::scanning::{
    apply_boustrophedonic_in_place, grib1_bitmap, unpack_simple_into, BitmapRef,
};
use crate::decode::spectral::{decode_spectral_complex, UnpackedFloatFormat};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::SubmessageRef;

pub fn decode_grib1(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let sec1 = sub.sections[1]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB1 missing Section 1",
        })?
        .slice(data);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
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

    let bitmap = grib1_bitmap(sec3, sub.msg_offset, sub.msg_len, sub.sub_index)?;

    if !sh && !complex {
        if bin_scale == -32767 {
            // `data_dummy_field`
            out.fill(missing_value);
            return Ok(());
        }
        if int_pts && add_flag {
            // `grid_ieee`
            if sec4.len() < 12 {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 grid_ieee Section 4 shorter than 12 bytes",
                });
            }
            let precision = sec4[11];
            return decode_ieee_slice(&sec4[12..], precision, n_points, bitmap, missing_value, out);
        }
        if !add_flag {
            let bpv = sec4[10];
            let s = codes_pow2(bin_scale);
            let d = codes_pow10(-dec_scale as i64);
            return unpack_simple_into(
                &sec4[11..],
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
        return decode_grib1_matrix(
            sec4,
            sub,
            n_points,
            bin_scale,
            dec_scale,
            ref_val,
            bitmap,
            missing_value,
            out,
        );
    }

    if sh && !complex && !add_flag {
        // `spectral_simple`
        if sec4.len() < 15 {
            return Err(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB1 spectral_simple Section 4 shorter than 15 bytes",
            });
        }
        let bpv = sec4[10];
        let real_part = ibm_to_f64(u32_be(&sec4[11..15]));
        if n_points == 0 {
            return Ok(());
        }
        if out.len() < n_points {
            return Err(DecodeError::BufferTooSmall {
                expected: n_points,
                actual: out.len(),
            });
        }
        out.set(0, real_part);
        let s = codes_pow2(bin_scale);
        let d = codes_pow10(-dec_scale as i64);
        let mut tail_out = match out {
            OutputSlice::F32(sl) => OutputSlice::F32(&mut sl[1..n_points]),
            OutputSlice::F64(sl) => OutputSlice::F64(&mut sl[1..n_points]),
        };
        return unpack_simple_into(
            &sec4[15..],
            bpv,
            n_points - 1,
            ref_val,
            s,
            d,
            None,
            missing_value,
            &mut tail_out,
        );
    }

    if sh && complex && !add_flag {
        // `spectral_complex`
        if sec4.len() < 18 {
            return Err(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB1 spectral_complex Section 4 shorter than 18 bytes",
            });
        }
        let bpv = sec4[10];
        let p_scaled = signed2(&sec4[13..15]);
        let laplacian = (p_scaled as f64) / 1000.0;
        let sub_j = sec4[15] as usize;
        let sub_k = sec4[16] as usize;
        let sub_m = sec4[17] as usize;
        let pen_j = grid.j_param.unwrap_or_else(|| {
            sec2.and_then(|s| (s.len() >= 12).then(|| u16_be(&s[6..8]) as u32))
                .unwrap_or(0)
        }) as usize;
        let pen_k = grid.k_param.unwrap_or(pen_j as u32) as usize;
        let pen_m = grid.m_param.unwrap_or(pen_j as u32) as usize;
        let unpacked_format = if pen_j == sub_j {
            UnpackedFloatFormat::Ieee32
        } else {
            UnpackedFloatFormat::Ibm32
        };
        return decode_spectral_complex(
            &sec4[18..],
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            laplacian,
            sub_j,
            sub_k,
            sub_m,
            pen_j,
            pen_k,
            pen_m,
            unpacked_format,
            true,
            out,
        );
    }

    if !sh && complex {
        return decode_grib1_second_order(
            sec4,
            grid,
            bin_scale,
            dec_scale,
            ref_val,
            bitmap,
            missing_value,
            out,
        );
    }

    Err(DecodeError::UnsupportedTemplate {
        edition: 1,
        packing_type: "unknown_grib1".to_string(),
        template: None,
        msg_offset: sub.msg_offset,
        msg_len: sub.msg_len,
        sub_index: sub.sub_index,
    })
}

pub(crate) fn decode_ieee_slice(
    payload: &[u8],
    precision: u8,
    n_points: usize,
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
    let elem_bytes = match precision {
        1 => 4usize,
        2 => 8usize,
        _ => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported IEEE precision code {precision}"),
            });
        }
    };
    let n_coded = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    if payload.len() < n_coded * elem_bytes {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "IEEE float payload shorter than expected element count",
        });
    }

    let mut pos = 0usize;
    for i in 0..n_points {
        let valid = bitmap.is_none_or(|b| b.is_valid(i));
        if valid {
            let v = if elem_bytes == 4 {
                f32_be(&payload[pos..pos + 4]) as f64
            } else {
                f64_be(&payload[pos..pos + 8])
            };
            pos += elem_bytes;
            out.set(i, v);
        } else {
            out.set(i, missing_value);
        }
    }
    Ok(())
}

pub(crate) fn decode_grib1_second_order_to_ints(
    sec4: &[u8],
    grid: &GridInfo,
    bin_scale: i32,
    dec_scale: i32,
    ref_val: f64,
    bitmap: Option<BitmapRef<'_>>,
) -> Result<(ComplexInts, f64, f64, f64, bool), DecodeError> {
    let n_points = grid.number_of_points;
    let expected_coded = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };
    let idx = crate::decode::second_order::SecondOrderGroupIndex::from_grib1(
        sec4,
        grid,
        bin_scale,
        dec_scale,
        ref_val,
        bitmap,
        expected_coded,
    )?;
    let ints = idx.decode_all_grib1_to_ints(sec4)?;
    Ok((
        ints,
        idx.bin_scale,
        idx.ref_val,
        idx.dec_scale,
        idx.boustrophedonic,
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "GRIB1 second-order decoder takes section 4 bytes, grid info, scaling factors, bitmap, and output buffer"
)]
fn decode_grib1_second_order(
    sec4: &[u8],
    grid: &GridInfo,
    bin_scale: i32,
    dec_scale: i32,
    ref_val: f64,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let n_points = grid.number_of_points;
    let (ints, s, ref_val, d, boustrophedonic) =
        decode_grib1_second_order_to_ints(sec4, grid, bin_scale, dec_scale, ref_val, bitmap)?;
    ints.apply_scaled_with_bitmap(s, ref_val, d, false, bitmap, n_points, missing_value, out)?;
    if boustrophedonic {
        apply_boustrophedonic_in_place(out, grid);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grib1_second_order_rejects_malformed_sec_bmp_and_overflow_lengths() {
        let mut grid = GridInfo::default();
        grid.number_of_points = 8;

        // 1) general_grib1 with sec_bmp[0] == 0 and excess 1s -> InvalidData (no OOB panic)
        for sec_bmp_byte in [0x00u8, 0xFFu8] {
            let mut s4 = vec![0u8; 24];
            let s4_len = (s4.len() as u32).to_be_bytes();
            s4[0..3].copy_from_slice(&s4_len[1..4]);
            s4[3] = 0x50;
            s4[10] = 8;
            s4[11..13].copy_from_slice(&21u16.to_be_bytes());
            s4[13] = 0x30; // secondary_bitmap_present | diff_width
            s4[14..16].copy_from_slice(&23u16.to_be_bytes());
            s4[16..18].copy_from_slice(&1u16.to_be_bytes()); // num_groups = 1
            s4[18..20].copy_from_slice(&8u16.to_be_bytes()); // num_second_order = 8
            s4[22] = sec_bmp_byte;
            let err = decode_grib1_second_order_to_ints(&s4, &grid, 0, 0, 0.0, None).unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));
        }

        // 2) general_ext wrapping sum_lengths [10, u64::MAX - 9] and oversized [1 << 50, 0] -> InvalidData
        for lengths in [[10u64, u64::MAX - 9], [1u64 << 50, 0]] {
            let mut s4 = vec![0u8; 26 + 16];
            let s4_len = (s4.len() as u32).to_be_bytes();
            s4[0..3].copy_from_slice(&s4_len[1..4]);
            s4[3] = 0x50;
            s4[10] = 0;
            s4[11..13].copy_from_slice(&26u16.to_be_bytes());
            s4[13] = 0x08; // general_ext
            s4[14..16].copy_from_slice(&26u16.to_be_bytes());
            s4[16..18].copy_from_slice(&2u16.to_be_bytes()); // num_groups = 2
            s4[18..20].copy_from_slice(&8u16.to_be_bytes());
            s4[20] = 0; // width_of_first_order = 0
            s4[21] = 0; // width_of_widths = 0
            s4[22] = 64; // width_of_lengths = 64
            s4[23] = 0;
            s4[25..33].copy_from_slice(&lengths[0].to_be_bytes());
            s4[33..41].copy_from_slice(&lengths[1].to_be_bytes());
            let err = decode_grib1_second_order_to_ints(&s4, &grid, 0, 0, 0.0, None).unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));
        }
    }

    #[test]
    fn grib1_second_order_rejects_num_groups_exceeding_coded_count() {
        let mut grid = GridInfo::default();
        grid.number_of_points = 8;
        let mut s4 = vec![0u8; 25];
        let s4_len = (s4.len() as u32).to_be_bytes();
        s4[0..3].copy_from_slice(&s4_len[1..4]);
        s4[3] = 0x50;
        s4[10] = 0; // width_of_first_order = 0
        s4[13] = 0x08; // general_ext
        s4[16..18].copy_from_slice(&u16::MAX.to_be_bytes());
        s4[18..20].copy_from_slice(&8u16.to_be_bytes());
        s4[20] = 0xFF; // extra_values = 255 -> num_groups = 16_777_215
        s4[21] = 0; // width_of_widths = 0
        s4[22] = 0; // width_of_lengths = 0
        let err = decode_grib1_second_order_to_ints(&s4, &grid, 0, 0, 0.0, None).unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));
    }

    #[test]
    fn grib1_second_order_row_by_row_skips_empty_bitmap_masked_rows() {
        use crate::bitstream::OutputSlice;

        // Build a synthetic GRIB1 row-by-row second-order Section 4 from rows of integer values.
        fn build_row_by_row_sec4(
            first_order_vals: &[u64],
            group_widths: &[u8],
            row_deltas: &[&[u64]],
            width_fov: u8,
        ) -> Vec<u8> {
            let num_groups = group_widths.len();
            let mut s4 = vec![0u8; 21 + num_groups];
            s4[3] = 0x50; // grid_second_order (0x40) + extended/flag (0x10) -> wait: row_by_row uses sec4[13]
            s4[10] = width_fov;
            // sec4[13]: ext flags = 0x10 (diff_width) -> secondary_bitmap=0, diff_width=1, general_ext=0
            s4[13] = 0x10;
            s4[16..18].copy_from_slice(&(num_groups as u16).to_be_bytes());

            // Pack group widths
            s4[21..21 + num_groups].copy_from_slice(group_widths);

            // Pack first-order values (MSB-first, byte-aligned after all first_order_vals)
            let mut bit_buf = 0u64;
            let mut bit_len = 0usize;
            let push_bits =
                |dst: &mut Vec<u8>, buf: &mut u64, len: &mut usize, val: u64, nbits: usize| {
                    if nbits == 0 {
                        return;
                    }
                    *buf = (*buf << nbits) | (val & ((1u64 << nbits).wrapping_sub(1)));
                    *len += nbits;
                    while *len >= 8 {
                        let shift = *len - 8;
                        dst.push((*buf >> shift) as u8);
                        *len -= 8;
                        *buf &= (1u64 << *len) - 1;
                    }
                };
            let flush_bits = |dst: &mut Vec<u8>, buf: &mut u64, len: &mut usize| {
                if *len > 0 {
                    dst.push((*buf << (8 - *len)) as u8);
                    *buf = 0;
                    *len = 0;
                }
            };

            let mut payload = Vec::new();
            for &fov in first_order_vals {
                push_bits(
                    &mut payload,
                    &mut bit_buf,
                    &mut bit_len,
                    fov,
                    width_fov as usize,
                );
            }
            flush_bits(&mut payload, &mut bit_buf, &mut bit_len);

            for (gi, deltas) in row_deltas.iter().enumerate() {
                let gw = group_widths[gi] as usize;
                for &d in *deltas {
                    push_bits(&mut payload, &mut bit_buf, &mut bit_len, d, gw);
                }
            }
            flush_bits(&mut payload, &mut bit_buf, &mut bit_len);
            s4.extend_from_slice(&payload);
            let total_len = s4.len() as u32;
            s4[0..3].copy_from_slice(&total_len.to_be_bytes()[1..4]);
            s4
        }

        // Case 1: leading, middle, and trailing empty rows on a 5x3 grid (rows 0, 2, 4 all masked)
        // Row 1 valid mask: [1, 0, 1] -> 2 coded vals: 10 + [1, 3] = [11, 13]
        // Row 3 valid mask: [1, 1, 1] -> 3 coded vals: 20 + [0, 2, 1] = [20, 22, 21]
        let mut grid = GridInfo::default();
        grid.ni = Some(3);
        grid.nj = Some(5);
        grid.number_of_points = 15;

        // 15 bits MSB-first:
        // bits 0..3: 0,0,0
        // bits 3..6: 1,0,1
        // bits 6..9: 0,0,0
        // bits 9..12: 1,1,1
        // bits 12..15: 0,0,0
        // byte0 = 0b000_101_00 = 0x14, byte1 = 0b0_111_000_0 = 0x70
        let bmp_bytes = [0x14u8, 0x70u8];
        let bmp = BitmapRef { bytes: &bmp_bytes };
        let s4 = build_row_by_row_sec4(&[10, 20], &[2, 2], &[&[1, 3], &[0, 2, 1]], 6);

        let mut out_vals = vec![0.0_f64; 15];
        let mut out = OutputSlice::F64(&mut out_vals);
        decode_grib1_second_order(&s4, &grid, 0, 0, 0.0, Some(bmp), f64::NAN, &mut out).unwrap();
        let expected = [
            f64::NAN,
            f64::NAN,
            f64::NAN,
            11.0,
            f64::NAN,
            13.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            20.0,
            22.0,
            21.0,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ];
        for (idx, (got, exp)) in out_vals.iter().zip(&expected).enumerate() {
            if exp.is_nan() {
                assert!(got.is_nan(), "idx {idx}: expected NaN, got {got}");
            } else {
                assert_eq!(*got, *exp, "idx {idx}");
            }
        }

        // Case 2: leading-only [0, 2, 2], middle-only [2, 0, 2], trailing-only [2, 2, 0] on 3x2 grid
        let mut grid3x2 = GridInfo::default();
        grid3x2.ni = Some(2);
        grid3x2.nj = Some(3);
        grid3x2.number_of_points = 6;
        for (bmp_byte, exp) in [
            (0b00_11_11_00u8, [f64::NAN, f64::NAN, 5.0, 6.0, 9.0, 10.0]), // leading empty
            (0b11_00_11_00u8, [5.0, 6.0, f64::NAN, f64::NAN, 9.0, 10.0]), // middle empty
            (0b11_11_00_00u8, [5.0, 6.0, 9.0, 10.0, f64::NAN, f64::NAN]), // trailing empty
        ] {
            let bmp_sub = BitmapRef {
                bytes: std::slice::from_ref(&bmp_byte),
            };
            let s4_sub = build_row_by_row_sec4(&[5, 9], &[1, 1], &[&[0, 1], &[0, 1]], 5);
            let mut vals = vec![0.0_f64; 6];
            let mut out_sub = OutputSlice::F64(&mut vals);
            decode_grib1_second_order(
                &s4_sub,
                &grid3x2,
                0,
                0,
                0.0,
                Some(bmp_sub),
                f64::NAN,
                &mut out_sub,
            )
            .unwrap();
            for (idx, (got, e)) in vals.iter().zip(&exp).enumerate() {
                if e.is_nan() {
                    assert!(got.is_nan(), "idx {idx}: expected NaN, got {got}");
                } else {
                    assert_eq!(*got, *e, "idx {idx}");
                }
            }
        }

        // Case 3: all-masked grid (0 non-empty rows, num_groups = 0)
        let bmp_zero = [0x00u8];
        let s4_zero = build_row_by_row_sec4(&[], &[], &[], 0);
        let mut vals_zero = vec![0.0_f64; 6];
        let mut out_zero = OutputSlice::F64(&mut vals_zero);
        decode_grib1_second_order(
            &s4_zero,
            &grid3x2,
            0,
            0,
            0.0,
            Some(BitmapRef { bytes: &bmp_zero }),
            f64::NAN,
            &mut out_zero,
        )
        .unwrap();
        assert!(vals_zero.iter().all(|v| v.is_nan()));

        // Case 4: group count mismatch against non-empty rows -> InvalidData
        let bmp_two_rows = [0b11_11_00_00u8];
        let s4_one_group = build_row_by_row_sec4(&[5], &[1], &[&[0, 1]], 5);
        let err = decode_grib1_second_order_to_ints(
            &s4_one_group,
            &grid3x2,
            0,
            0,
            0.0,
            Some(BitmapRef {
                bytes: &bmp_two_rows,
            }),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));
    }
}
