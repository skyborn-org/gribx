//! GRIB Edition 1 binary data decoders:
//! `grid_simple`, `grid_ieee`, `grid_second_order*` (all 4 Pitfall #2 variants),
//! `spectral_simple`, and `spectral_complex` (Pitfall #3).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, f64_be, ibm_to_f64, signed2, u16_be, u32_be, BitReader,
    OutputSlice,
};
use crate::decode::extra_codecs::decode_grib1_matrix;
use crate::decode::scanning::{
    apply_boustrophedonic_in_place, apply_scaled_i64_with_bitmap, grib1_bitmap, unpack_simple_into,
    BitmapRef,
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
            UnpackedFloatFormat::Ibm32,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_grib1_second_order_to_ints(
    sec4: &[u8],
    grid: &GridInfo,
    bin_scale: i32,
    dec_scale: i32,
    ref_val: f64,
    bitmap: Option<BitmapRef<'_>>,
) -> Result<(Vec<i64>, f64, f64, f64, bool), DecodeError> {
    if sec4.len() < 21 {
        return Err(DecodeError::Truncated {
            offset: sec4.len(),
            msg: "GRIB1 second-order Section 4 shorter than 21 bytes",
        });
    }
    let width_of_first_order = sec4[10] as usize;
    let ext = sec4[13];
    let secondary_bitmap_present = (ext & 0x20) != 0;
    let diff_width = (ext & 0x10) != 0;
    let general_ext = (ext & 0x08) != 0;
    let boustrophedonic = (ext & 0x04) != 0;
    let order_of_spd = ((ext & 0x01) + 2 * ((ext >> 1) & 0x01)) as usize;

    let coded_num_groups = u16_be(&sec4[16..18]) as usize;
    let num_second_order = u16_be(&sec4[18..20]) as usize;
    let extra_values = sec4[20] as usize;
    let num_groups = coded_num_groups + 65536 * extra_values;

    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);

    let ints: Vec<i64> = if general_ext {
        if sec4.len() < 25 {
            return Err(DecodeError::Truncated {
                offset: sec4.len(),
                msg: "GRIB1 general extended second-order header truncated",
            });
        }
        let width_of_widths = sec4[21] as usize;
        let width_of_lengths = sec4[22] as usize;
        let mut cur = 25usize;

        let mut spd_vals = Vec::new();
        let mut bias = 0i64;
        if order_of_spd > 0 {
            if cur >= sec4.len() {
                return Err(DecodeError::Truncated {
                    offset: cur,
                    msg: "GRIB1 SPD width truncated",
                });
            }
            let width_of_spd = sec4[cur] as usize;
            cur += 1;
            let spd_bytes = (width_of_spd * (order_of_spd + 1)).div_ceil(8);
            if cur + spd_bytes > sec4.len() {
                return Err(DecodeError::Truncated {
                    offset: cur,
                    msg: "GRIB1 SPD values truncated",
                });
            }
            let mut spd_reader = BitReader::new(&sec4[cur..cur + spd_bytes]);
            for _ in 0..order_of_spd {
                spd_vals.push(spd_reader.read_u64(width_of_spd)? as i64);
            }
            bias = spd_reader.read_signed_sm(width_of_spd)?;
            cur += spd_bytes;
        }

        let gw_bytes = (width_of_widths * num_groups).div_ceil(8);
        let gl_bytes = (width_of_lengths * num_groups).div_ceil(8);
        let fov_bytes = (width_of_first_order * num_groups).div_ceil(8);
        if cur + gw_bytes + gl_bytes + fov_bytes > sec4.len() {
            return Err(DecodeError::Truncated {
                offset: cur,
                msg: "GRIB1 general extended second-order tables truncated",
            });
        }

        let mut gw_reader = BitReader::new(&sec4[cur..cur + gw_bytes]);
        let mut group_widths = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            group_widths.push(gw_reader.read_u64(width_of_widths)? as usize);
        }
        cur += gw_bytes;

        let mut gl_reader = BitReader::new(&sec4[cur..cur + gl_bytes]);
        let mut group_lengths = Vec::with_capacity(num_groups);
        let mut sum_lengths = 0usize;
        for _ in 0..num_groups {
            let l = gl_reader.read_u64(width_of_lengths)? as usize;
            sum_lengths += l;
            group_lengths.push(l);
        }
        cur += gl_bytes;

        let mut fov_reader = BitReader::new(&sec4[cur..cur + fov_bytes]);
        let mut first_order = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            first_order.push(fov_reader.read_u64(width_of_first_order)? as i64);
        }
        cur += fov_bytes;

        let n_coded = sum_lengths + order_of_spd;
        let mut ints = vec![0i64; n_coded];
        let mut n = order_of_spd;
        let mut val_reader = BitReader::new(&sec4[cur..]);
        for i in 0..num_groups {
            let gw = group_widths[i];
            let gl = group_lengths[i];
            let fov = first_order[i];
            if gw > 0 {
                for _ in 0..gl {
                    ints[n] = fov + val_reader.read_u64(gw)? as i64;
                    n += 1;
                }
            } else {
                for _ in 0..gl {
                    ints[n] = fov;
                    n += 1;
                }
            }
        }

        for (i, &sv) in spd_vals.iter().enumerate() {
            if i < ints.len() {
                ints[i] = sv;
            }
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

        ints
    } else if secondary_bitmap_present && diff_width {
        // `grid_second_order_general_grib1`
        let cur = 21usize;
        if cur + num_groups > sec4.len() {
            return Err(DecodeError::Truncated {
                offset: cur,
                msg: "GRIB1 general second-order groupWidths truncated",
            });
        }
        let group_widths = &sec4[cur..cur + num_groups];
        let mut reader = BitReader::new(&sec4[cur + num_groups..]);
        let mut sec_bmp = vec![0u8; num_second_order + 1];
        sec_bmp[num_second_order] = 1;
        for slot in sec_bmp[..num_second_order].iter_mut() {
            *slot = reader.read_u64(1)? as u8;
        }
        reader.align_to_byte();
        let mut first_order = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            first_order.push(reader.read_u64(width_of_first_order)? as i64);
        }
        reader.align_to_byte();

        let mut ints = vec![0i64; num_second_order];
        let mut n = 0usize;
        let mut grp: isize = -1;
        let mut grp_len = 0usize;
        while n < num_second_order {
            if sec_bmp[n] != 0 {
                let mut p = n + 1;
                grp_len = 1;
                while p < sec_bmp.len() && sec_bmp[p] == 0 {
                    grp_len += 1;
                    p += 1;
                }
                grp += 1;
            }
            let gi = grp as usize;
            let gw = group_widths[gi] as usize;
            let fov = first_order[gi];
            if gw > 0 {
                for _ in 0..grp_len {
                    ints[n] = fov + reader.read_u64(gw)? as i64;
                    n += 1;
                }
            } else {
                for _ in 0..grp_len {
                    ints[n] = fov;
                    n += 1;
                }
            }
        }
        ints
    } else if secondary_bitmap_present && !diff_width {
        // `grid_second_order_constant_width`
        if sec4.len() < 22 {
            return Err(DecodeError::Truncated {
                offset: sec4.len(),
                msg: "GRIB1 constant-width second-order header truncated",
            });
        }
        let gw = sec4[21] as usize;
        let mut reader = BitReader::new(&sec4[22..]);
        let mut sec_bmp = vec![0u8; num_second_order];
        for slot in sec_bmp.iter_mut() {
            *slot = reader.read_u64(1)? as u8;
        }
        reader.align_to_byte();
        let mut first_order = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            first_order.push(reader.read_u64(width_of_first_order)? as i64);
        }
        reader.align_to_byte();

        let mut ints = vec![0i64; num_second_order];
        let mut grp: isize = -1;
        for n in 0..num_second_order {
            grp += sec_bmp[n] as isize;
            let fovi = if grp >= 0 && (grp as usize) < num_groups {
                first_order[grp as usize]
            } else {
                0
            };
            let delta = if gw > 0 {
                reader.read_u64(gw)? as i64
            } else {
                0
            };
            ints[n] = fovi + delta;
        }
        ints
    } else {
        // `grid_second_order_row_by_row`
        let cur = 21usize;
        if cur + num_groups > sec4.len() {
            return Err(DecodeError::Truncated {
                offset: cur,
                msg: "GRIB1 row-by-row second-order groupWidths truncated",
            });
        }
        let group_widths = &sec4[cur..cur + num_groups];
        let num_rows = if grid.j_points_are_consecutive {
            grid.ni.unwrap_or(0) as usize
        } else {
            grid.nj.unwrap_or(0) as usize
        };
        let num_cols = if grid.j_points_are_consecutive {
            grid.nj.unwrap_or(0) as usize
        } else {
            grid.ni.unwrap_or(0) as usize
        };

        let mut numbers_per_row = vec![0usize; num_rows];
        if let Some(pl) = grid.pl.as_ref() {
            let mut pt = 0usize;
            for r in 0..num_rows {
                let row_pts = pl.get(r).copied().unwrap_or(0) as usize;
                if let Some(bmp) = bitmap {
                    let mut cnt = 0usize;
                    for _ in 0..row_pts {
                        if bmp.is_valid(pt) {
                            cnt += 1;
                        }
                        pt += 1;
                    }
                    numbers_per_row[r] = cnt;
                } else {
                    numbers_per_row[r] = row_pts;
                }
            }
        } else {
            let mut pt = 0usize;
            for slot in numbers_per_row.iter_mut() {
                if let Some(bmp) = bitmap {
                    let mut cnt = 0usize;
                    for _ in 0..num_cols {
                        if bmp.is_valid(pt) {
                            cnt += 1;
                        }
                        pt += 1;
                    }
                    *slot = cnt;
                } else {
                    *slot = num_cols;
                }
            }
        }

        let mut reader = BitReader::new(&sec4[cur + num_groups..]);
        let mut first_order = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            first_order.push(reader.read_u64(width_of_first_order)? as i64);
        }
        reader.align_to_byte();

        let total_coded: usize = group_widths
            .iter()
            .enumerate()
            .map(|(i, _)| numbers_per_row.get(i).copied().unwrap_or(0))
            .sum();
        let mut ints = vec![0i64; total_coded];
        let mut n = 0usize;
        let mut k = 0usize;
        for (i, &gw_u8) in group_widths.iter().enumerate() {
            let gw = gw_u8 as usize;
            let row_cnt = numbers_per_row.get(k).copied().unwrap_or(0);
            let fov = first_order[i];
            if gw > 0 {
                for _ in 0..row_cnt {
                    ints[n] = fov + reader.read_u64(gw)? as i64;
                    n += 1;
                }
            } else {
                for _ in 0..row_cnt {
                    ints[n] = fov;
                    n += 1;
                }
            }
            if row_cnt > 0 {
                k += 1;
            } else {
                // Skip empty bitmap-masked rows as in `DataG1SecondOrderRowByRowPacking.cc`
                k += 1;
            }
        }
        ints
    };

    Ok((ints, s, ref_val, d, boustrophedonic))
}

#[allow(clippy::too_many_arguments)]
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
    if boustrophedonic {
        apply_boustrophedonic_in_place(out, grid);
    }
    Ok(())
}
