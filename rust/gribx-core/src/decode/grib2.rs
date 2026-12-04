//! GRIB Edition 2 binary data decoders:
//! Templates `5.0` (Simple), `5.2` (Complex), `5.3` (Complex + Spatial Differencing),
//! `5.4` (IEEE Float), `5.40` (JPEG2000), `5.41` (PNG), `5.42` (CCSDS/AEC),
//! `5.50` (Spectral Simple), `5.51` (Spectral Complex), `5.61` (Simple Log),
//! and `5.200` (Run Length).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, signed2, signed4, u16_be, u32_be, BitReader, OutputSlice,
};
use crate::decode::bifourier::decode_grib2_bifourier_complex;
use crate::decode::codecs::{decode_grib2_ccsds, decode_grib2_jpeg2000, decode_grib2_png};
use crate::decode::extra_codecs::{decode_grib2_log_simple, decode_grib2_run_length};
use crate::decode::grib1::decode_ieee_slice;
use crate::decode::legacy_packing::{
    decode_grib2_matrix, decode_grib2_second_order, decode_grib2_spectral_ieee,
};
use crate::decode::scanning::{
    apply_scaled_i128_with_bitmap, apply_scaled_i64_with_bitmap, grib2_bitmap, unpack_simple_into,
    BitmapRef,
};
use crate::decode::spectral::{decode_spectral_complex, UnpackedFloatFormat};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::SubmessageRef;

pub fn decode_grib2(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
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

    let n_points = grid.number_of_points;
    let _num_coded = u32_be(&sec5[5..9]) as usize;
    let drt = u16_be(&sec5[9..11]);
    let tpl = &sec5[11..];
    let payload = &sec7[5..];

    let bitmap = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index)?;

    match drt {
        0 => {
            // Template 5.0: Grid point data - simple packing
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
                n_points,
                ref_val,
                s,
                d,
                bitmap,
                missing_value,
                out,
            )
        }
        1 => decode_grib2_matrix(tpl, payload, sub, n_points, bitmap, missing_value, out),
        2 | 3 => decode_grib2_complex(tpl, drt, payload, n_points, bitmap, missing_value, out),
        4 => {
            // Template 5.4: Grid point data - IEEE floating point
            if tpl.is_empty() {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 Template 5.4 missing precision byte",
                });
            }
            decode_ieee_slice(payload, tpl[0], n_points, bitmap, missing_value, out)
        }
        40 | 40000 => {
            decode_grib2_jpeg2000(tpl, payload, sub, n_points, bitmap, missing_value, out)
        }
        41 | 40010 => decode_grib2_png(tpl, payload, sub, n_points, bitmap, missing_value, out),
        42 => decode_grib2_ccsds(tpl, payload, sub, n_points, bitmap, missing_value, out),
        50 => {
            // Template 5.50: Spectral data - simple packing
            if tpl.len() < 13 {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 Template 5.50 shorter than 13 bytes",
                });
            }
            let ref_val = f32_be(&tpl[0..4]) as f64;
            let bin_scale = signed2(&tpl[4..6]) as i32;
            let dec_scale = signed2(&tpl[6..8]) as i32;
            let bpv = tpl[8];
            let real_part_00 = f32_be(&tpl[9..13]) as f64;
            if n_points == 0 {
                return Ok(());
            }
            if out.len() < n_points {
                return Err(DecodeError::BufferTooSmall {
                    expected: n_points,
                    actual: out.len(),
                });
            }
            out.set(0, real_part_00);
            let s = codes_pow2(bin_scale);
            let d = codes_pow10(-dec_scale as i64);
            let packed_vals = n_points - 1;
            let mut tail_out = match out {
                OutputSlice::F32(sl) => OutputSlice::F32(&mut sl[1..1 + packed_vals]),
                OutputSlice::F64(sl) => OutputSlice::F64(&mut sl[1..1 + packed_vals]),
            };
            unpack_simple_into(
                payload,
                bpv,
                packed_vals,
                ref_val,
                s,
                d,
                None,
                missing_value,
                &mut tail_out,
            )
        }
        51 => {
            // Template 5.51: Spherical harmonics - complex packing
            if tpl.len() < 24 {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 Template 5.51 shorter than 24 bytes",
                });
            }
            let ref_val = f32_be(&tpl[0..4]) as f64;
            let bin_scale = signed2(&tpl[4..6]) as i32;
            let dec_scale = signed2(&tpl[6..8]) as i32;
            let bpv = tpl[8];
            let laplacian = (signed4(&tpl[9..13]) as f64) / 1_000_000.0;
            let sub_j = u16_be(&tpl[13..15]) as usize;
            let sub_k = u16_be(&tpl[15..17]) as usize;
            let sub_m = u16_be(&tpl[17..19]) as usize;
            let unpacked_prec = tpl[23];
            let fmt = match unpacked_prec {
                1 => UnpackedFloatFormat::Ieee32,
                2 => UnpackedFloatFormat::Ieee64,
                other => {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported Template 5.51 unpackedSubsetPrecision {other}"),
                    });
                }
            };
            let pen_j = grid.j_param.unwrap_or(0) as usize;
            let pen_k = grid.k_param.unwrap_or(pen_j as u32) as usize;
            let pen_m = grid.m_param.unwrap_or(pen_j as u32) as usize;
            decode_spectral_complex(
                payload, bpv, ref_val, bin_scale, dec_scale, laplacian, sub_j, sub_k, sub_m, pen_j,
                pen_k, pen_m, fmt, false, out,
            )
        }
        53 => decode_grib2_bifourier_complex(data, tpl, payload, sub, grid, n_points, out),
        61 => decode_grib2_log_simple(tpl, payload, sub, n_points, bitmap, missing_value, out),
        200 => decode_grib2_run_length(tpl, payload, sub, n_points, bitmap, missing_value, out),
        50000 => decode_grib2_spectral_ieee(tpl, payload, sub, grid, out),
        50001 | 50002 => decode_grib2_second_order(
            tpl,
            drt,
            payload,
            sub,
            grid,
            n_points,
            bitmap,
            missing_value,
            out,
        ),
        other => Err(DecodeError::UnsupportedTemplate {
            edition: 2,
            packing_type: "unknown".to_string(),
            template: Some(other),
            msg_offset: sub.msg_offset,
            msg_len: sub.msg_len,
            sub_index: sub.sub_index,
        }),
    }
}

#[inline]
fn maxn_for_bits(bits: usize) -> u64 {
    if bits == 0 {
        0
    } else if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Port of `DataG22OrderPacking::unpack` (`DataG22OrderPacking.cc:1487-1750` & `298-357`).
fn decode_grib2_complex(
    tpl: &[u8],
    drt: u16,
    payload: &[u8],
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let min_tpl_len = if drt == 3 { 38 } else { 36 };
    if tpl.len() < min_tpl_len {
        return Err(DecodeError::Truncated {
            offset: tpl.len(),
            msg: "GRIB2 complex template header truncated",
        });
    }
    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8] as usize;
    let missing_mgmt = tpl[11];
    let ngroups = u32_be(&tpl[20..24]) as usize;
    let ref_group_widths = tpl[24] as usize;
    let nbits_group_widths = tpl[25] as usize;
    let ref_group_lengths = u32_be(&tpl[26..30]) as usize;
    let len_inc = tpl[30] as usize;
    let true_len_last = u32_be(&tpl[31..35]) as usize;
    let nbits_group_lengths = tpl[35] as usize;

    let (order_spd, octets_extra) = if drt == 3 {
        (tpl[36] as usize, tpl[37] as usize)
    } else {
        (0usize, 0usize)
    };

    if order_spd != 0 && order_spd != 1 && order_spd != 2 {
        return Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB2 spatial differencing order {order_spd}"),
        });
    }

    let n_vals = match bitmap {
        Some(bmp) => bmp.count_valid(n_points)?,
        None => n_points,
    };

    if ngroups == 0 {
        // ECC-2095: Constant field with 0 groups
        if let Some(bmp) = bitmap {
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
            if out.len() < n_points {
                return Err(DecodeError::BufferTooSmall {
                    expected: n_points,
                    actual: out.len(),
                });
            }
            out.fill(ref_val);
        }
        return Ok(());
    }

    let spd_bits = if order_spd > 0 {
        (1 + order_spd) * octets_extra * 8
    } else {
        0
    };
    let ref_byte_len = (ngroups * bpv + spd_bits).div_ceil(8);
    let width_byte_len = (ngroups * nbits_group_widths).div_ceil(8);
    let len_byte_len = (ngroups * nbits_group_lengths).div_ceil(8);
    let hdr_bytes = ref_byte_len + width_byte_len + len_byte_len;
    if payload.len() < hdr_bytes {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "GRIB2 complex group descriptor arrays truncated",
        });
    }

    let buf_ref = payload;
    let buf_width = &payload[ref_byte_len..];
    let buf_length = &payload[ref_byte_len + width_byte_len..];
    let buf_vals = &payload[hdr_bytes..];

    let mut r_ref = BitReader::new_at_bit(buf_ref, spd_bits);
    let mut r_width = BitReader::new(buf_width);
    let mut r_len = BitReader::new(buf_length);
    let mut r_vals = BitReader::new(buf_vals);

    if bpv > 64 || octets_extra > 8 {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 complex packing width exceeds 64 bits (bpv={bpv}, octets_extra={octets_extra})"
            ),
        });
    }
    let max_group_width_bound = if nbits_group_widths <= 6 {
        ref_group_widths + ((1usize << nbits_group_widths) - 1)
    } else {
        usize::MAX
    };
    if bpv > 32 || octets_extra > 4 || max_group_width_bound > 32 {
        return decode_grib2_complex_wide(
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            missing_mgmt,
            ngroups,
            ref_group_widths,
            nbits_group_widths,
            ref_group_lengths,
            len_inc,
            true_len_last,
            nbits_group_lengths,
            order_spd,
            octets_extra,
            buf_ref,
            &mut r_ref,
            &mut r_width,
            &mut r_len,
            &mut r_vals,
            n_vals,
            n_points,
            bitmap,
            missing_value,
            out,
        );
    }

    let mut sec_val = vec![0i64; n_vals];
    let mut vcount = 0usize;

    for i in 0..ngroups {
        let group_ref = r_ref.read_u64(bpv)? as i64;
        let scaled_len = r_len.read_u64(nbits_group_lengths)? as usize;
        let raw_width = r_width.read_u64(nbits_group_widths)? as usize;

        let nvals_per_group = if i + 1 == ngroups {
            true_len_last
        } else {
            scaled_len * len_inc + ref_group_lengths
        };
        let nbits_group_val = raw_width + ref_group_widths;

        if vcount + nvals_per_group > n_vals {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "complex group sum {} exceeds coded value count {n_vals}",
                    vcount + nvals_per_group
                ),
            });
        }

        match missing_mgmt {
            0 => {
                for j in 0..nvals_per_group {
                    let delta = r_vals.read_u64(nbits_group_val)? as i64;
                    sec_val[vcount + j] = group_ref + delta;
                }
            }
            1 => {
                let maxn_bpv = maxn_for_bits(bpv) as i64;
                let maxn_w = maxn_for_bits(nbits_group_val);
                for j in 0..nvals_per_group {
                    if nbits_group_val == 0 {
                        sec_val[vcount + j] = if group_ref == maxn_bpv {
                            i64::MAX
                        } else {
                            group_ref + r_vals.read_u64(0)? as i64
                        };
                    } else {
                        let tmp = r_vals.read_u64(nbits_group_val)?;
                        sec_val[vcount + j] = if tmp == maxn_w {
                            i64::MAX
                        } else {
                            group_ref + (tmp as i64)
                        };
                    }
                }
            }
            2 => {
                let maxn_bpv = maxn_for_bits(bpv) as i64;
                let maxn2_bpv = maxn_bpv - 1;
                let maxn_w = maxn_for_bits(nbits_group_val);
                let maxn2_w = maxn_w.saturating_sub(1);
                for j in 0..nvals_per_group {
                    if nbits_group_val == 0 {
                        sec_val[vcount + j] = if group_ref == maxn_bpv || group_ref == maxn2_bpv {
                            i64::MAX
                        } else {
                            group_ref + r_vals.read_u64(0)? as i64
                        };
                    } else {
                        let tmp = r_vals.read_u64(nbits_group_val)?;
                        sec_val[vcount + j] = if tmp == maxn_w || tmp == maxn2_w {
                            i64::MAX
                        } else {
                            group_ref + (tmp as i64)
                        };
                    }
                }
            }
            other => {
                return Err(DecodeError::InvalidData {
                    msg: format!("unsupported missingValueManagementUsed={other}"),
                });
            }
        }
        vcount += nvals_per_group;
    }

    if order_spd > 0 {
        let mut r_spd = BitReader::new(buf_ref);
        let extra_bits = octets_extra * 8;
        let mut extras = [0i64; 2];
        for slot in extras[..order_spd].iter_mut() {
            *slot = r_spd.read_u64(extra_bits)? as i64;
        }
        let bias = r_spd.read_signed_sm(extra_bits)?;
        post_process_spd(&mut sec_val, order_spd, bias, extras);
    }

    let binary_s = codes_pow2(bin_scale);
    let decimal_s = codes_pow10(-dec_scale as i64);

    apply_scaled_i64_with_bitmap(
        &sec_val,
        binary_s,
        ref_val,
        decimal_s,
        missing_mgmt != 0,
        bitmap,
        n_points,
        missing_value,
        out,
    )
}

/// Port of `DataG22OrderPacking.cc:298-357`.
fn post_process_spd(vals: &mut [i64], order: usize, bias: i64, extras: [i64; 2]) {
    let mut j = 0usize;
    let len = vals.len();
    if order == 1 {
        let mut last = extras[0];
        while j < len {
            if vals[j] == i64::MAX {
                j += 1;
            } else {
                vals[j] = extras[0];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] != i64::MAX {
                vals[j] = vals[j].wrapping_add(last).wrapping_add(bias);
                last = vals[j];
            }
            j += 1;
        }
    } else if order == 2 {
        let mut penultimate = extras[0];
        let mut last = extras[1];
        while j < len {
            if vals[j] == i64::MAX {
                j += 1;
            } else {
                vals[j] = extras[0];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] == i64::MAX {
                j += 1;
            } else {
                vals[j] = extras[1];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] != i64::MAX {
                vals[j] = vals[j]
                    .wrapping_add(bias)
                    .wrapping_add(last)
                    .wrapping_add(last)
                    .wrapping_sub(penultimate);
                penultimate = last;
                last = vals[j];
            }
            j += 1;
        }
    }
}

/// Wide (`33..=64`-bit) GRIB2 complex / spatial differencing decoder using `i128` arithmetic
/// (`i128::MIN` missing sentinel) so `<=32-bit` hot paths stay branch-free and zero-overhead.
#[allow(clippy::too_many_arguments)]
fn decode_grib2_complex_wide(
    bpv: usize,
    ref_val: f64,
    bin_scale: i32,
    dec_scale: i32,
    missing_mgmt: u8,
    ngroups: usize,
    ref_group_widths: usize,
    nbits_group_widths: usize,
    ref_group_lengths: usize,
    len_inc: usize,
    true_len_last: usize,
    nbits_group_lengths: usize,
    order_spd: usize,
    octets_extra: usize,
    buf_ref: &[u8],
    r_ref: &mut BitReader<'_>,
    r_width: &mut BitReader<'_>,
    r_len: &mut BitReader<'_>,
    r_vals: &mut BitReader<'_>,
    n_vals: usize,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let mut sec_val = vec![0i128; n_vals];
    let mut vcount = 0usize;

    for i in 0..ngroups {
        let group_ref = r_ref.read_u64(bpv)?;
        let scaled_len = r_len.read_u64(nbits_group_lengths)? as usize;
        let raw_width = r_width.read_u64(nbits_group_widths)? as usize;

        let nvals_per_group = if i + 1 == ngroups {
            true_len_last
        } else {
            scaled_len * len_inc + ref_group_lengths
        };
        let nbits_group_val = raw_width + ref_group_widths;
        if nbits_group_val > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("complex group bit width {nbits_group_val} exceeds 64"),
            });
        }
        if vcount + nvals_per_group > n_vals {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "complex group sum {} exceeds coded value count {n_vals}",
                    vcount + nvals_per_group
                ),
            });
        }

        let gref_i128 = group_ref as i128;
        match missing_mgmt {
            0 => {
                for j in 0..nvals_per_group {
                    let delta = r_vals.read_u64(nbits_group_val)? as i128;
                    sec_val[vcount + j] = gref_i128 + delta;
                }
            }
            1 => {
                let maxn_bpv = maxn_for_bits(bpv);
                let maxn_w = maxn_for_bits(nbits_group_val);
                for j in 0..nvals_per_group {
                    if nbits_group_val == 0 {
                        sec_val[vcount + j] = if group_ref == maxn_bpv {
                            i128::MIN
                        } else {
                            gref_i128 + r_vals.read_u64(0)? as i128
                        };
                    } else {
                        let tmp = r_vals.read_u64(nbits_group_val)?;
                        sec_val[vcount + j] = if tmp == maxn_w {
                            i128::MIN
                        } else {
                            gref_i128 + (tmp as i128)
                        };
                    }
                }
            }
            2 => {
                let maxn_bpv = maxn_for_bits(bpv);
                let maxn2_bpv = maxn_bpv.saturating_sub(1);
                let maxn_w = maxn_for_bits(nbits_group_val);
                let maxn2_w = maxn_w.saturating_sub(1);
                for j in 0..nvals_per_group {
                    if nbits_group_val == 0 {
                        sec_val[vcount + j] = if group_ref == maxn_bpv || group_ref == maxn2_bpv {
                            i128::MIN
                        } else {
                            gref_i128 + r_vals.read_u64(0)? as i128
                        };
                    } else {
                        let tmp = r_vals.read_u64(nbits_group_val)?;
                        sec_val[vcount + j] = if tmp == maxn_w || tmp == maxn2_w {
                            i128::MIN
                        } else {
                            gref_i128 + (tmp as i128)
                        };
                    }
                }
            }
            other => {
                return Err(DecodeError::InvalidData {
                    msg: format!("unsupported missingValueManagementUsed={other}"),
                });
            }
        }
        vcount += nvals_per_group;
    }

    if order_spd > 0 {
        let mut r_spd = BitReader::new(buf_ref);
        let extra_bits = octets_extra * 8;
        let mut extras = [0i128; 2];
        for slot in extras[..order_spd].iter_mut() {
            *slot = r_spd.read_u64(extra_bits)? as i128;
        }
        let bias = r_spd.read_signed_sm(extra_bits)? as i128;
        post_process_spd_i128(&mut sec_val, order_spd, bias, extras);
    }

    let binary_s = codes_pow2(bin_scale);
    let decimal_s = codes_pow10(-dec_scale as i64);

    apply_scaled_i128_with_bitmap(
        &sec_val,
        binary_s,
        ref_val,
        decimal_s,
        missing_mgmt != 0,
        bitmap,
        n_points,
        missing_value,
        out,
    )
}

fn post_process_spd_i128(vals: &mut [i128], order: usize, bias: i128, extras: [i128; 2]) {
    let mut j = 0usize;
    let len = vals.len();
    if order == 1 {
        let mut last = extras[0];
        while j < len {
            if vals[j] == i128::MIN {
                j += 1;
            } else {
                vals[j] = extras[0];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] != i128::MIN {
                vals[j] = vals[j].wrapping_add(last).wrapping_add(bias);
                last = vals[j];
            }
            j += 1;
        }
    } else if order == 2 {
        let mut penultimate = extras[0];
        let mut last = extras[1];
        while j < len {
            if vals[j] == i128::MIN {
                j += 1;
            } else {
                vals[j] = extras[0];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] == i128::MIN {
                j += 1;
            } else {
                vals[j] = extras[1];
                j += 1;
                break;
            }
        }
        while j < len {
            if vals[j] != i128::MIN {
                vals[j] = vals[j]
                    .wrapping_add(bias)
                    .wrapping_add(last)
                    .wrapping_add(last)
                    .wrapping_sub(penultimate);
                penultimate = last;
                last = vals[j];
            }
            j += 1;
        }
    }
}
