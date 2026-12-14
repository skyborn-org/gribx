//! GRIB Edition 2 binary data decoders:
//! Templates `5.0` (Simple), `5.2` (Complex), `5.3` (Complex + Spatial Differencing),
//! `5.4` (IEEE Float), `5.40` (JPEG2000), `5.41` (PNG), `5.42` (CCSDS/AEC),
//! `5.50` (Spectral Simple), `5.51` (Spectral Complex), `5.61` (Simple Log),
//! and `5.200` (Run Length).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, read_bits_unchecked, signed2, signed4, u16_be, u32_be,
    BitReader, OutputSlice,
};
use crate::decode::bifourier::decode_grib2_bifourier_complex;
use crate::decode::codecs::{decode_grib2_ccsds, decode_grib2_jpeg2000, decode_grib2_png};
use crate::decode::extra_codecs::{decode_grib2_log_simple, decode_grib2_run_length};
use crate::decode::grib1::decode_ieee_slice;
use crate::decode::legacy_packing::{
    decode_grib2_matrix, decode_grib2_second_order, decode_grib2_spectral_ieee,
};
use crate::decode::scanning::{
    apply_scaled_i128_with_bitmap, apply_scaled_i64_with_bitmap, grib2_bitmap, scale_sample,
    unpack_simple_into, BitmapRef, FloatSlot,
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

pub(crate) struct ComplexHeaderLayout {
    pub(crate) spd_bits: usize,
    pub(crate) ref_byte_len: usize,
    pub(crate) width_byte_len: usize,
    pub(crate) hdr_bytes: usize,
}

impl ComplexHeaderLayout {
    pub(crate) fn open_readers<'a>(
        &self,
        payload: &'a [u8],
    ) -> Result<(BitReader<'a>, BitReader<'a>, BitReader<'a>, BitReader<'a>), DecodeError> {
        if payload.len() < self.hdr_bytes {
            return Err(DecodeError::Truncated {
                offset: payload.len(),
                msg: "GRIB2 complex group descriptor arrays truncated",
            });
        }
        let buf_ref = payload;
        let buf_width = &payload[self.ref_byte_len..];
        let buf_length = &payload[self.ref_byte_len + self.width_byte_len..];
        let buf_vals = &payload[self.hdr_bytes..];
        Ok((
            BitReader::new_at_bit(buf_ref, self.spd_bits),
            BitReader::new(buf_width),
            BitReader::new(buf_length),
            BitReader::new(buf_vals),
        ))
    }
}

pub(crate) fn compute_complex_header_layout(
    ngroups: usize,
    bpv: usize,
    nbits_group_widths: usize,
    nbits_group_lengths: usize,
    order_spd: usize,
    octets_extra: usize,
) -> Result<ComplexHeaderLayout, DecodeError> {
    if bpv > 64 || octets_extra > 8 {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB2 complex packing width exceeds 64 bits (bpv={bpv}, octets_extra={octets_extra})"
            ),
        });
    }
    let spd_bits = if order_spd > 0 {
        (1 + order_spd)
            .checked_mul(octets_extra)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB2 complex SPD bit length overflow".to_string(),
            })?
    } else {
        0
    };
    let ref_byte_len = ngroups
        .checked_mul(bpv)
        .and_then(|v| v.checked_add(spd_bits))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 complex ref_byte_len overflow".to_string(),
        })?
        .div_ceil(8);
    let width_byte_len = ngroups
        .checked_mul(nbits_group_widths)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 complex width_byte_len overflow".to_string(),
        })?
        .div_ceil(8);
    let len_byte_len = ngroups
        .checked_mul(nbits_group_lengths)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 complex len_byte_len overflow".to_string(),
        })?
        .div_ceil(8);
    let hdr_bytes = ref_byte_len
        .checked_add(width_byte_len)
        .and_then(|v| v.checked_add(len_byte_len))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 complex descriptor header overflow".to_string(),
        })?;
    Ok(ComplexHeaderLayout {
        spd_bits,
        ref_byte_len,
        width_byte_len,
        hdr_bytes,
    })
}

#[inline]
pub(crate) fn compute_complex_group_len(
    group_idx: usize,
    ngroups: usize,
    scaled_len: u64,
    len_inc: usize,
    ref_group_lengths: usize,
    true_len_last: usize,
) -> Result<usize, DecodeError> {
    if group_idx + 1 == ngroups {
        Ok(true_len_last)
    } else {
        let sl = usize::try_from(scaled_len).map_err(|_| DecodeError::InvalidData {
            msg: "GRIB2 complex group length exceeds usize".to_string(),
        })?;
        sl.checked_mul(len_inc)
            .and_then(|v| v.checked_add(ref_group_lengths))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB2 complex group length overflow".to_string(),
            })
    }
}

#[inline]
pub(crate) fn advance_complex_vcount(
    vcount: usize,
    nvals_per_group: usize,
    n_vals: usize,
) -> Result<usize, DecodeError> {
    let next = vcount
        .checked_add(nvals_per_group)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 complex group sum overflow".to_string(),
        })?;
    if next > n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!("complex group sum {next} exceeds coded value count {n_vals}"),
        });
    }
    Ok(next)
}

/// Count missing data points in a GRIB2 message without heap allocation.
///
/// For Templates `5.2` / `5.3` with `missingValueManagementUsed` in `1 | 2` and `ngroups > 0`,
/// scans Section 7 group descriptors and bit-packed group values directly in O(1) auxiliary memory,
/// returning `bitmap_missing + embedded_missing`. For all other templates or `missing_mgmt == 0` /
/// `ngroups == 0`, returns `bitmap_missing` (which is `0` when no Section 6 bitmap is present).
pub fn count_grib2_complex_missing(
    data: &[u8],
    sub: &SubmessageRef,
    n_points: usize,
) -> Result<usize, DecodeError> {
    let sec5 = sub.sections[5]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 missing Section 5",
        })?
        .slice(data);
    if sec5.len() < 11 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Section 5 too short",
        });
    }
    let drt = u16_be(&sec5[9..11]);
    let sec6 = sub.sections[6].map(|s| s.slice(data));
    let bitmap = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index)?;
    let (n_vals, bmp_missing) = match bitmap {
        Some(bmp) => {
            let valid = bmp.count_valid(n_points)?;
            (valid, n_points.saturating_sub(valid))
        }
        None => (n_points, 0),
    };
    if drt != 2 && drt != 3 {
        return Ok(bmp_missing);
    }

    let tpl = &sec5[11..];
    let min_tpl_len = if drt == 3 { 38 } else { 36 };
    if tpl.len() < min_tpl_len {
        return Err(DecodeError::Truncated {
            offset: tpl.len(),
            msg: "GRIB2 complex template header truncated",
        });
    }

    let bpv = tpl[8] as usize;
    let missing_mgmt = tpl[11];
    let ngroups = u32_be(&tpl[20..24]) as usize;
    if missing_mgmt == 0 || ngroups == 0 {
        return Ok(bmp_missing);
    }
    if missing_mgmt != 1 && missing_mgmt != 2 {
        return Err(DecodeError::InvalidData {
            msg: format!("unsupported missingValueManagementUsed={missing_mgmt}"),
        });
    }

    let sec7 = sub.sections[7]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 missing Section 7",
        })?
        .slice(data);
    if sec7.len() < 5 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Section 7 too short",
        });
    }
    let payload = &sec7[5..];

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
    let layout = compute_complex_header_layout(
        ngroups,
        bpv,
        nbits_group_widths,
        nbits_group_lengths,
        order_spd,
        octets_extra,
    )?;
    let (mut r_ref, mut r_width, mut r_len, mut r_vals) = layout.open_readers(payload)?;

    let maxn_bpv = maxn_for_bits(bpv);
    let maxn2_bpv = maxn_bpv.saturating_sub(1);
    let mut vcount = 0usize;
    let mut embedded_missing = 0usize;

    for i in 0..ngroups {
        let group_ref = r_ref.read_u64(bpv)?;
        let scaled_len = r_len.read_u64(nbits_group_lengths)?;
        let raw_width = r_width.read_u64(nbits_group_widths)? as usize;

        let nvals_per_group = compute_complex_group_len(
            i,
            ngroups,
            scaled_len,
            len_inc,
            ref_group_lengths,
            true_len_last,
        )?;
        let nbits_group_val =
            raw_width
                .checked_add(ref_group_widths)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "complex group bit width overflow".to_string(),
                })?;
        if nbits_group_val > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("complex group bit width {nbits_group_val} exceeds 64"),
            });
        }
        let _ = advance_complex_vcount(vcount, nvals_per_group, n_vals)?;

        if nbits_group_val == 0 {
            let is_missing_group = if missing_mgmt == 1 {
                group_ref == maxn_bpv
            } else {
                group_ref == maxn_bpv || group_ref == maxn2_bpv
            };
            if is_missing_group {
                embedded_missing += nvals_per_group;
            }
        } else {
            let maxn_w = maxn_for_bits(nbits_group_val);
            if missing_mgmt == 1 {
                for _ in 0..nvals_per_group {
                    if r_vals.read_u64(nbits_group_val)? == maxn_w {
                        embedded_missing += 1;
                    }
                }
            } else {
                let maxn2_w = maxn_w.saturating_sub(1);
                for _ in 0..nvals_per_group {
                    let tmp = r_vals.read_u64(nbits_group_val)?;
                    if tmp == maxn_w || tmp == maxn2_w {
                        embedded_missing += 1;
                    }
                }
            }
        }
        vcount += nvals_per_group;
    }

    Ok(bmp_missing + embedded_missing)
}

pub(crate) enum ComplexInts {
    Const(f64),
    I64(Vec<i64>),
    I128(Vec<i128>),
}

pub(crate) struct ComplexUnpacked {
    pub ints: ComplexInts,
    pub bin_scale: f64,
    pub dec_scale: f64,
    pub ref_val: f64,
    pub missing_mgmt: u8,
}

struct ComplexHeader {
    ref_val: f64,
    binary_s: f64,
    decimal_s: f64,
    bpv: usize,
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
    n_vals: usize,
    max_group_width_bound: usize,
}

fn parse_complex_header(
    tpl: &[u8],
    drt: u16,
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
) -> Result<ComplexHeader, DecodeError> {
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

    let binary_s = codes_pow2(bin_scale);
    let decimal_s = codes_pow10(-dec_scale as i64);
    let max_group_width_bound = if nbits_group_widths <= 6 {
        ref_group_widths + ((1usize << nbits_group_widths) - 1)
    } else {
        usize::MAX
    };

    Ok(ComplexHeader {
        ref_val,
        binary_s,
        decimal_s,
        bpv,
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
        n_vals,
        max_group_width_bound,
    })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn read_next_group_meta(
    group_idx: usize,
    ngroups: usize,
    bpv: usize,
    nbits_group_widths: usize,
    ref_group_widths: usize,
    nbits_group_lengths: usize,
    len_inc: usize,
    ref_group_lengths: usize,
    true_len_last: usize,
    vcount: usize,
    n_vals: usize,
    r_ref: &mut BitReader<'_>,
    r_width: &mut BitReader<'_>,
    r_len: &mut BitReader<'_>,
) -> Result<(u64, usize, usize), DecodeError> {
    let group_ref = r_ref.read_u64(bpv)?;
    let scaled_len = r_len.read_u64(nbits_group_lengths)?;
    let raw_width = r_width.read_u64(nbits_group_widths)? as usize;

    let nvals_per_group = compute_complex_group_len(
        group_idx,
        ngroups,
        scaled_len,
        len_inc,
        ref_group_lengths,
        true_len_last,
    )?;
    let nbits_group_val =
        raw_width
            .checked_add(ref_group_widths)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "complex group bit width overflow".to_string(),
            })?;
    if nbits_group_val > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("complex group bit width {nbits_group_val} exceeds 64"),
        });
    }
    let _ = advance_complex_vcount(vcount, nvals_per_group, n_vals)?;
    Ok((group_ref, nvals_per_group, nbits_group_val))
}

#[inline(always)]
fn check_group_bits(
    buf_vals_bits: usize,
    val_bit_pos: usize,
    nbits: usize,
    count: usize,
) -> Result<usize, DecodeError> {
    let need_bits = nbits
        .checked_mul(count)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "complex group bit length overflow".to_string(),
        })?;
    let end_bit = val_bit_pos
        .checked_add(need_bits)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "complex group bit offset overflow".to_string(),
        })?;
    if end_bit > buf_vals_bits {
        return Err(DecodeError::Truncated {
            offset: val_bit_pos / 8,
            msg: "unexpected EOF in bit stream",
        });
    }
    Ok(end_bit)
}

trait ComplexI64Sink {
    fn fill_const(&mut self, start: usize, count: usize, val: i64);
    fn write_val(&mut self, idx: usize, val: i64);
}

struct I64SliceSink<'a>(&'a mut [i64]);

impl<'a> ComplexI64Sink for I64SliceSink<'a> {
    #[inline(always)]
    fn fill_const(&mut self, start: usize, count: usize, val: i64) {
        self.0[start..start + count].fill(val);
    }

    #[inline(always)]
    fn write_val(&mut self, idx: usize, val: i64) {
        self.0[idx] = val;
    }
}

struct ComplexScaledSink<'a, T: FloatSlot, const UNIT_D: bool> {
    dst: &'a mut [T],
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
}

impl<'a, T: FloatSlot, const UNIT_D: bool> ComplexI64Sink for ComplexScaledSink<'a, T, UNIT_D> {
    #[inline(always)]
    fn fill_const(&mut self, start: usize, count: usize, val: i64) {
        let scaled =
            scale_sample::<T, UNIT_D>(val as f64, self.ref_val, self.bin_scale, self.dec_scale);
        self.dst[start..start + count].fill(scaled);
    }

    #[inline(always)]
    fn write_val(&mut self, idx: usize, val: i64) {
        self.dst[idx] =
            scale_sample::<T, UNIT_D>(val as f64, self.ref_val, self.bin_scale, self.dec_scale);
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn unpack_group_no_missing<S: ComplexI64Sink>(
    sink: &mut S,
    start: usize,
    count: usize,
    group_ref: i64,
    nbits: usize,
    buf_vals: &[u8],
    buf_vals_bits: usize,
    val_bit_pos: &mut usize,
) -> Result<(), DecodeError> {
    if nbits == 0 {
        sink.fill_const(start, count, group_ref);
        return Ok(());
    }
    if count == 0 {
        return Ok(());
    }
    let end_bit = check_group_bits(buf_vals_bits, *val_bit_pos, nbits, count)?;
    let mut bp = *val_bit_pos;
    if nbits <= 57 && ((end_bit - nbits) >> 3) + 8 <= buf_vals.len() {
        let shift_r = 64 - nbits;
        for j in 0..count {
            let byte_idx = bp >> 3;
            let bit_off = bp & 7;
            let word = u64::from_be_bytes([
                buf_vals[byte_idx],
                buf_vals[byte_idx + 1],
                buf_vals[byte_idx + 2],
                buf_vals[byte_idx + 3],
                buf_vals[byte_idx + 4],
                buf_vals[byte_idx + 5],
                buf_vals[byte_idx + 6],
                buf_vals[byte_idx + 7],
            ]);
            let delta = ((word << bit_off) >> shift_r) as i64;
            sink.write_val(start + j, group_ref + delta);
            bp += nbits;
        }
    } else {
        for j in 0..count {
            let delta = read_bits_unchecked(buf_vals, bp, nbits) as i64;
            sink.write_val(start + j, group_ref + delta);
            bp += nbits;
        }
    }
    *val_bit_pos = end_bit;
    Ok(())
}

fn decode_complex_no_missing_groups<S: ComplexI64Sink>(
    hdr: &ComplexHeader,
    layout: &ComplexHeaderLayout,
    payload: &[u8],
    sink: &mut S,
) -> Result<(), DecodeError> {
    let (mut r_ref, mut r_width, mut r_len, _) = layout.open_readers(payload)?;
    let buf_vals = &payload[layout.hdr_bytes..];
    let buf_vals_bits = buf_vals.len() * 8;
    let mut val_bit_pos = 0usize;
    let mut vcount = 0usize;
    for i in 0..hdr.ngroups {
        let (group_ref, nvals_per_group, nbits_group_val) = read_next_group_meta(
            i,
            hdr.ngroups,
            hdr.bpv,
            hdr.nbits_group_widths,
            hdr.ref_group_widths,
            hdr.nbits_group_lengths,
            hdr.len_inc,
            hdr.ref_group_lengths,
            hdr.true_len_last,
            vcount,
            hdr.n_vals,
            &mut r_ref,
            &mut r_width,
            &mut r_len,
        )?;
        unpack_group_no_missing(
            sink,
            vcount,
            nvals_per_group,
            group_ref as i64,
            nbits_group_val,
            buf_vals,
            buf_vals_bits,
            &mut val_bit_pos,
        )?;
        vcount += nvals_per_group;
    }
    if vcount < hdr.n_vals {
        sink.fill_const(vcount, hdr.n_vals - vcount, 0);
    }
    Ok(())
}

/// Unpack GRIB2 Template `5.2` or `5.3` coded integers (with SPD post-processing) without
/// scattering into a dense grid buffer.
pub(crate) fn decode_grib2_complex_to_ints(
    tpl: &[u8],
    drt: u16,
    payload: &[u8],
    n_points: usize,
    bitmap: Option<BitmapRef<'_>>,
) -> Result<ComplexUnpacked, DecodeError> {
    let hdr = parse_complex_header(tpl, drt, n_points, bitmap)?;
    decode_grib2_complex_to_ints_from_hdr(&hdr, payload)
}

fn decode_grib2_complex_to_ints_from_hdr(
    hdr: &ComplexHeader,
    payload: &[u8],
) -> Result<ComplexUnpacked, DecodeError> {
    if hdr.ngroups == 0 {
        // ECC-2095: Constant field with 0 groups
        return Ok(ComplexUnpacked {
            ints: ComplexInts::Const(hdr.ref_val),
            bin_scale: hdr.binary_s,
            dec_scale: hdr.decimal_s,
            ref_val: hdr.ref_val,
            missing_mgmt: hdr.missing_mgmt,
        });
    }

    let layout = compute_complex_header_layout(
        hdr.ngroups,
        hdr.bpv,
        hdr.nbits_group_widths,
        hdr.nbits_group_lengths,
        hdr.order_spd,
        hdr.octets_extra,
    )?;

    if hdr.bpv > 32 || hdr.octets_extra > 4 || hdr.max_group_width_bound > 32 {
        let (mut r_ref, mut r_width, mut r_len, _) = layout.open_readers(payload)?;
        let buf_vals = &payload[layout.hdr_bytes..];
        let sec_val = decode_grib2_complex_wide_ints(
            hdr.bpv,
            hdr.missing_mgmt,
            hdr.ngroups,
            hdr.ref_group_widths,
            hdr.nbits_group_widths,
            hdr.ref_group_lengths,
            hdr.len_inc,
            hdr.true_len_last,
            hdr.nbits_group_lengths,
            hdr.order_spd,
            hdr.octets_extra,
            payload,
            &mut r_ref,
            &mut r_width,
            &mut r_len,
            buf_vals,
            hdr.n_vals,
        )?;
        return Ok(ComplexUnpacked {
            ints: ComplexInts::I128(sec_val),
            bin_scale: hdr.binary_s,
            dec_scale: hdr.decimal_s,
            ref_val: hdr.ref_val,
            missing_mgmt: hdr.missing_mgmt,
        });
    }

    let mut sec_val = vec![0i64; hdr.n_vals];
    if hdr.missing_mgmt == 0 {
        decode_complex_no_missing_groups(hdr, &layout, payload, &mut I64SliceSink(&mut sec_val))?;
    } else {
        if hdr.missing_mgmt != 1 && hdr.missing_mgmt != 2 {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "unsupported missingValueManagementUsed={}",
                    hdr.missing_mgmt
                ),
            });
        }
        let (mut r_ref, mut r_width, mut r_len, _) = layout.open_readers(payload)?;
        let buf_vals = &payload[layout.hdr_bytes..];
        let buf_vals_bits = buf_vals.len() * 8;
        let mut val_bit_pos = 0usize;
        let mut vcount = 0usize;
        let maxn_bpv = maxn_for_bits(hdr.bpv) as i64;
        let maxn2_bpv = maxn_bpv - 1;

        for i in 0..hdr.ngroups {
            let (group_ref_u, nvals_per_group, nbits_group_val) = read_next_group_meta(
                i,
                hdr.ngroups,
                hdr.bpv,
                hdr.nbits_group_widths,
                hdr.ref_group_widths,
                hdr.nbits_group_lengths,
                hdr.len_inc,
                hdr.ref_group_lengths,
                hdr.true_len_last,
                vcount,
                hdr.n_vals,
                &mut r_ref,
                &mut r_width,
                &mut r_len,
            )?;
            let group_ref = group_ref_u as i64;
            if nbits_group_val == 0 {
                let is_miss = if hdr.missing_mgmt == 1 {
                    group_ref == maxn_bpv
                } else {
                    group_ref == maxn_bpv || group_ref == maxn2_bpv
                };
                sec_val[vcount..vcount + nvals_per_group].fill(if is_miss {
                    i64::MAX
                } else {
                    group_ref
                });
            } else if nvals_per_group > 0 {
                let end_bit =
                    check_group_bits(buf_vals_bits, val_bit_pos, nbits_group_val, nvals_per_group)?;
                let maxn_w = maxn_for_bits(nbits_group_val);
                if hdr.missing_mgmt == 1 {
                    for j in 0..nvals_per_group {
                        let tmp = read_bits_unchecked(buf_vals, val_bit_pos, nbits_group_val);
                        val_bit_pos += nbits_group_val;
                        sec_val[vcount + j] = if tmp == maxn_w {
                            i64::MAX
                        } else {
                            group_ref + (tmp as i64)
                        };
                    }
                } else {
                    let maxn2_w = maxn_w.saturating_sub(1);
                    for j in 0..nvals_per_group {
                        let tmp = read_bits_unchecked(buf_vals, val_bit_pos, nbits_group_val);
                        val_bit_pos += nbits_group_val;
                        sec_val[vcount + j] = if tmp == maxn_w || tmp == maxn2_w {
                            i64::MAX
                        } else {
                            group_ref + (tmp as i64)
                        };
                    }
                }
                debug_assert_eq!(val_bit_pos, end_bit);
            }
            vcount += nvals_per_group;
        }
    }

    if hdr.order_spd > 0 {
        let mut r_spd = BitReader::new(payload);
        let extra_bits = hdr.octets_extra * 8;
        let mut extras = [0i64; 2];
        for slot in extras[..hdr.order_spd].iter_mut() {
            *slot = r_spd.read_u64(extra_bits)? as i64;
        }
        let bias = r_spd.read_signed_sm(extra_bits)?;
        post_process_spd(&mut sec_val, hdr.order_spd, bias, extras);
    }

    Ok(ComplexUnpacked {
        ints: ComplexInts::I64(sec_val),
        bin_scale: hdr.binary_s,
        dec_scale: hdr.decimal_s,
        ref_val: hdr.ref_val,
        missing_mgmt: hdr.missing_mgmt,
    })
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
    let hdr = parse_complex_header(tpl, drt, n_points, bitmap)?;
    if hdr.order_spd == 0
        && bitmap.is_none()
        && hdr.missing_mgmt == 0
        && hdr.bpv <= 32
        && hdr.max_group_width_bound <= 32
    {
        if out.len() < n_points {
            return Err(DecodeError::BufferTooSmall {
                expected: n_points,
                actual: out.len(),
            });
        }
        if hdr.ngroups == 0 {
            out.fill(hdr.ref_val);
            return Ok(());
        }
        let layout = compute_complex_header_layout(
            hdr.ngroups,
            hdr.bpv,
            hdr.nbits_group_widths,
            hdr.nbits_group_lengths,
            0,
            0,
        )?;
        let unit_d = hdr.decimal_s == 1.0;
        match (out, unit_d) {
            (OutputSlice::F32(dst), true) => decode_complex_no_missing_groups(
                &hdr,
                &layout,
                payload,
                &mut ComplexScaledSink::<f32, true> {
                    dst: &mut dst[..n_points],
                    ref_val: hdr.ref_val,
                    bin_scale: hdr.binary_s,
                    dec_scale: hdr.decimal_s,
                },
            )?,
            (OutputSlice::F32(dst), false) => decode_complex_no_missing_groups(
                &hdr,
                &layout,
                payload,
                &mut ComplexScaledSink::<f32, false> {
                    dst: &mut dst[..n_points],
                    ref_val: hdr.ref_val,
                    bin_scale: hdr.binary_s,
                    dec_scale: hdr.decimal_s,
                },
            )?,
            (OutputSlice::F64(dst), true) => decode_complex_no_missing_groups(
                &hdr,
                &layout,
                payload,
                &mut ComplexScaledSink::<f64, true> {
                    dst: &mut dst[..n_points],
                    ref_val: hdr.ref_val,
                    bin_scale: hdr.binary_s,
                    dec_scale: hdr.decimal_s,
                },
            )?,
            (OutputSlice::F64(dst), false) => decode_complex_no_missing_groups(
                &hdr,
                &layout,
                payload,
                &mut ComplexScaledSink::<f64, false> {
                    dst: &mut dst[..n_points],
                    ref_val: hdr.ref_val,
                    bin_scale: hdr.binary_s,
                    dec_scale: hdr.decimal_s,
                },
            )?,
        }
        return Ok(());
    }

    let unpacked = decode_grib2_complex_to_ints_from_hdr(&hdr, payload)?;
    match unpacked.ints {
        ComplexInts::Const(ref_val) => {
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
            Ok(())
        }
        ComplexInts::I64(sec_val) => apply_scaled_i64_with_bitmap(
            &sec_val,
            unpacked.bin_scale,
            unpacked.ref_val,
            unpacked.dec_scale,
            unpacked.missing_mgmt != 0,
            bitmap,
            n_points,
            missing_value,
            out,
        ),
        ComplexInts::I128(sec_val) => apply_scaled_i128_with_bitmap(
            &sec_val,
            unpacked.bin_scale,
            unpacked.ref_val,
            unpacked.dec_scale,
            unpacked.missing_mgmt != 0,
            bitmap,
            n_points,
            missing_value,
            out,
        ),
    }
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
fn decode_grib2_complex_wide_ints(
    bpv: usize,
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
    buf_vals: &[u8],
    n_vals: usize,
) -> Result<Vec<i128>, DecodeError> {
    let mut sec_val = vec![0i128; n_vals];
    let buf_vals_bits = buf_vals.len() * 8;
    let mut val_bit_pos = 0usize;
    let mut vcount = 0usize;
    let maxn_bpv = maxn_for_bits(bpv);
    let maxn2_bpv = maxn_bpv.saturating_sub(1);

    for i in 0..ngroups {
        let (group_ref, nvals_per_group, nbits_group_val) = read_next_group_meta(
            i,
            ngroups,
            bpv,
            nbits_group_widths,
            ref_group_widths,
            nbits_group_lengths,
            len_inc,
            ref_group_lengths,
            true_len_last,
            vcount,
            n_vals,
            r_ref,
            r_width,
            r_len,
        )?;

        let gref_i128 = group_ref as i128;
        if nbits_group_val == 0 {
            let fill_v = match missing_mgmt {
                0 => gref_i128,
                1 => {
                    if group_ref == maxn_bpv {
                        i128::MIN
                    } else {
                        gref_i128
                    }
                }
                2 => {
                    if group_ref == maxn_bpv || group_ref == maxn2_bpv {
                        i128::MIN
                    } else {
                        gref_i128
                    }
                }
                other => {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported missingValueManagementUsed={other}"),
                    });
                }
            };
            sec_val[vcount..vcount + nvals_per_group].fill(fill_v);
        } else {
            let end_bit =
                check_group_bits(buf_vals_bits, val_bit_pos, nbits_group_val, nvals_per_group)?;
            let maxn_w = maxn_for_bits(nbits_group_val);
            match missing_mgmt {
                0 => {
                    for j in 0..nvals_per_group {
                        let delta =
                            read_bits_unchecked(buf_vals, val_bit_pos, nbits_group_val) as i128;
                        val_bit_pos += nbits_group_val;
                        sec_val[vcount + j] = gref_i128 + delta;
                    }
                }
                1 => {
                    for j in 0..nvals_per_group {
                        let tmp = read_bits_unchecked(buf_vals, val_bit_pos, nbits_group_val);
                        val_bit_pos += nbits_group_val;
                        sec_val[vcount + j] = if tmp == maxn_w {
                            i128::MIN
                        } else {
                            gref_i128 + (tmp as i128)
                        };
                    }
                }
                2 => {
                    let maxn2_w = maxn_w.saturating_sub(1);
                    for j in 0..nvals_per_group {
                        let tmp = read_bits_unchecked(buf_vals, val_bit_pos, nbits_group_val);
                        val_bit_pos += nbits_group_val;
                        sec_val[vcount + j] = if tmp == maxn_w || tmp == maxn2_w {
                            i128::MIN
                        } else {
                            gref_i128 + (tmp as i128)
                        };
                    }
                }
                other => {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported missingValueManagementUsed={other}"),
                    });
                }
            }
            debug_assert_eq!(val_bit_pos, end_bit);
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

    Ok(sec_val)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::GridInfo;
    use crate::header::scan_bytes;

    struct BitWriterBe {
        bytes: Vec<u8>,
        cur: u8,
        bit_pos: u8,
    }

    impl BitWriterBe {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                bit_pos: 0,
            }
        }

        fn push_u64(&mut self, val: u64, nbits: usize) {
            for i in (0..nbits).rev() {
                let bit = ((val >> i) & 1) as u8;
                self.cur |= bit << (7 - self.bit_pos);
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bit_pos = 0;
                }
            }
        }

        fn pad_byte(&mut self) {
            if self.bit_pos > 0 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bit_pos = 0;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_complex_msg_raw(
        drt: u16,
        missing_mgmt: u8,
        type_orig: u8,
        prim_sub: u32,
        sec_sub: u32,
        bpv: usize,
        groups: &[(u64, usize, Vec<u64>)], // (group_ref, nbits_val, raw_vals)
        order_spd: usize,
        octets_extra: usize,
        bitmap_bits: Option<&[bool]>,
    ) -> (Vec<u8>, usize) {
        let n_points =
            bitmap_bits.map_or_else(|| groups.iter().map(|(_, _, v)| v.len()).sum(), |b| b.len());
        let n_coded: usize = groups.iter().map(|(_, _, v)| v.len()).sum();

        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 35;
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;

        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&(n_points as u32).to_be_bytes());
        s3[30..34].copy_from_slice(&(n_points as u32).to_be_bytes());
        s3[34..38].copy_from_slice(&1u32.to_be_bytes());

        let mut s4 = vec![0u8; 34];
        s4[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4[4] = 4;

        let ngroups = groups.len();
        let ref_group_widths = groups.iter().map(|(_, w, _)| *w).min().unwrap_or(0);
        let max_raw_w = groups
            .iter()
            .map(|(_, w, _)| w - ref_group_widths)
            .max()
            .unwrap_or(0);
        let nbits_group_widths = if max_raw_w == 0 {
            0usize
        } else {
            (usize::BITS - max_raw_w.leading_zeros()) as usize
        };
        let non_last_lens: Vec<usize> = groups
            .iter()
            .take(ngroups.saturating_sub(1))
            .map(|(_, _, v)| v.len())
            .collect();
        let ref_group_lengths = non_last_lens.iter().copied().min().unwrap_or(0);
        let max_len_delta = non_last_lens
            .iter()
            .map(|&l| l - ref_group_lengths)
            .max()
            .unwrap_or(0);
        let nbits_group_lengths = if max_len_delta == 0 {
            0usize
        } else {
            (usize::BITS - max_len_delta.leading_zeros()) as usize
        };
        let true_len_last = groups.last().map_or(0, |(_, _, v)| v.len());

        let s5_len = if drt == 3 { 49 } else { 47 };
        let mut s5 = vec![0u8; s5_len];
        s5[0..4].copy_from_slice(&(s5_len as u32).to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
        s5[9..11].copy_from_slice(&drt.to_be_bytes());
        s5[11..15].copy_from_slice(&100.0f32.to_be_bytes()); // ref_val
        s5[19] = bpv as u8;
        s5[20] = type_orig;
        s5[21] = 1;
        s5[22] = missing_mgmt;
        s5[23..27].copy_from_slice(&prim_sub.to_be_bytes());
        s5[27..31].copy_from_slice(&sec_sub.to_be_bytes());
        s5[31..35].copy_from_slice(&(ngroups as u32).to_be_bytes());
        s5[35] = ref_group_widths as u8;
        s5[36] = nbits_group_widths as u8;
        s5[37..41].copy_from_slice(&(ref_group_lengths as u32).to_be_bytes());
        s5[41] = 1; // len_inc
        s5[42..46].copy_from_slice(&(true_len_last as u32).to_be_bytes());
        s5[46] = nbits_group_lengths as u8;
        if drt == 3 {
            s5[47] = order_spd as u8;
            s5[48] = octets_extra as u8;
        }

        let s6 = match bitmap_bits {
            Some(bits) => {
                let bmp_bytes = bits.len().div_ceil(8);
                let sec6_len = 6 + bmp_bytes;
                let mut v = vec![0u8; sec6_len];
                v[0..4].copy_from_slice(&(sec6_len as u32).to_be_bytes());
                v[4] = 6;
                v[5] = 0;
                for (i, &valid) in bits.iter().enumerate() {
                    if valid {
                        v[6 + i / 8] |= 1 << (7 - (i % 8));
                    }
                }
                v
            }
            None => vec![0, 0, 0, 6, 6, 255],
        };

        let mut bw = BitWriterBe::new();
        if drt == 3 && order_spd > 0 {
            let extra_bits = octets_extra * 8;
            for _ in 0..order_spd {
                bw.push_u64(1, extra_bits);
            }
            bw.push_u64(0, extra_bits); // bias = 0
        }
        for (gref, _, _) in groups {
            bw.push_u64(*gref, bpv);
        }
        bw.pad_byte();
        for (_, w, _) in groups {
            bw.push_u64((w - ref_group_widths) as u64, nbits_group_widths);
        }
        bw.pad_byte();
        for (idx, (_, _, vals)) in groups.iter().enumerate() {
            let scaled = if idx + 1 == ngroups {
                0
            } else {
                vals.len() - ref_group_lengths
            };
            bw.push_u64(scaled as u64, nbits_group_lengths);
        }
        bw.pad_byte();
        for (_, w, vals) in groups {
            if *w > 0 {
                for &v in vals {
                    bw.push_u64(v, *w);
                }
            }
        }
        bw.pad_byte();

        let s7_len = 5 + bw.bytes.len();
        let mut s7 = Vec::with_capacity(s7_len);
        s7.extend_from_slice(&(s7_len as u32).to_be_bytes());
        s7.push(7);
        s7.extend_from_slice(&bw.bytes);

        let tot = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        let mut msg = Vec::with_capacity(tot);
        msg.extend_from_slice(b"GRIB\0\0\0\x02");
        msg.extend_from_slice(&(tot as u64).to_be_bytes());
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s3);
        msg.extend_from_slice(&s4);
        msg.extend_from_slice(&s5);
        msg.extend_from_slice(&s6);
        msg.extend_from_slice(&s7);
        msg.extend_from_slice(b"7777");
        (msg, n_points)
    }

    fn count_decoded_nans(msg: &[u8], n_points: usize) -> usize {
        let subs = scan_bytes(msg);
        assert_eq!(subs.len(), 1);
        let grid = GridInfo {
            number_of_points: n_points,
            ..Default::default()
        };
        let mut buf = vec![0.0_f64; n_points];
        let mut out = OutputSlice::F64(&mut buf);
        decode_grib2(msg, &subs[0], &grid, f64::NAN, &mut out).unwrap();
        buf.iter().filter(|v| v.is_nan()).count()
    }

    #[test]
    fn count_grib2_complex_missing_matches_decode_nan_count() {
        // Test DRT 5.2 and 5.3, missing_mgmt = 1 & 2, mixed width=0 and width>0 groups
        // Group 0: width=0, gref=maxn_bpv (all missing in mgmt 1 & 2) -> 3 vals
        // Group 1: width=0, gref=maxn_bpv-1 (missing ONLY in mgmt 2!) -> 2 vals
        // Group 2: width=0, gref=5 (0 missing) -> 2 vals
        // Group 3: width=4 (maxn=15, maxn2=14), [1, 15, 14, 2] -> 1 missing (mgmt 1) / 2 missing (mgmt 2)
        // Total points = 11
        let bpv = 8usize;
        let maxn_bpv = (1u64 << bpv) - 1;
        let groups = vec![
            (maxn_bpv, 0usize, vec![0, 0, 0]),
            (maxn_bpv - 1, 0usize, vec![0, 0]),
            (5u64, 0usize, vec![0, 0]),
            (10u64, 4usize, vec![1, 15, 14, 2]),
        ];

        for &(drt, order_spd, octets_extra) in &[(2u16, 0usize, 0usize), (3u16, 2usize, 2usize)] {
            for (mgmt, expected_missing) in [(0u8, 0usize), (1u8, 4usize), (2u8, 7usize)] {
                let (msg, n_points) = build_complex_msg_raw(
                    drt,
                    mgmt,
                    0,
                    (-999.0f32).to_bits(),
                    (-888.0f32).to_bits(),
                    bpv,
                    &groups,
                    order_spd,
                    octets_extra,
                    None,
                );
                let subs = scan_bytes(&msg);
                let counted = count_grib2_complex_missing(&msg, &subs[0], n_points).unwrap();
                let decoded_nans = count_decoded_nans(&msg, n_points);
                assert_eq!(
                    counted, expected_missing,
                    "drt={drt} mgmt={mgmt} counted={counted} expected={expected_missing}"
                );
                assert_eq!(
                    counted, decoded_nans,
                    "drt={drt} mgmt={mgmt} counted={counted} decoded_nans={decoded_nans}"
                );
            }
        }

        // Also test wide (>32-bit) width group (e.g., 40-bit group values) with mgmt=2
        let wide_groups = vec![
            (
                100u64,
                40usize,
                vec![7, (1u64 << 40) - 1, (1u64 << 40) - 2, 42],
            ),
            ((1u64 << 40) - 1, 0usize, vec![0, 0]),
        ];
        let (wide_msg, wide_n) = build_complex_msg_raw(
            2,
            2,
            0,
            (-999.0f32).to_bits(),
            (-888.0f32).to_bits(),
            40,
            &wide_groups,
            0,
            0,
            None,
        );
        let wide_subs = scan_bytes(&wide_msg);
        assert_eq!(
            count_grib2_complex_missing(&wide_msg, &wide_subs[0], wide_n).unwrap(),
            4
        );
        assert_eq!(count_decoded_nans(&wide_msg, wide_n), 4);

        // Also test combined Section 6 bitmap + embedded missing (2 bmp missing + 2 embedded = 4)
        let bmp_bits = [false, true, false, true, true, true];
        let bmp_groups = vec![(10u64, 4usize, vec![1, 15, 14, 2])];
        let (bmp_msg, bmp_n) = build_complex_msg_raw(
            3,
            2,
            0,
            (-999.0f32).to_bits(),
            (-888.0f32).to_bits(),
            8,
            &bmp_groups,
            1,
            2,
            Some(&bmp_bits),
        );
        let bmp_subs = scan_bytes(&bmp_msg);
        assert_eq!(
            count_grib2_complex_missing(&bmp_msg, &bmp_subs[0], bmp_n).unwrap(),
            4
        );
        assert_eq!(count_decoded_nans(&bmp_msg, bmp_n), 4);

        // Also test ngroups=0 constant complex field with non-zero grid points -> 0 missing
        let (const_msg, _) = build_complex_msg_raw(2, 1, 0, 0, 0, 0, &[], 0, 0, None);
        let const_subs = scan_bytes(&const_msg);
        assert_eq!(
            count_grib2_complex_missing(&const_msg, &const_subs[0], 4).unwrap(),
            0
        );
    }

    #[test]
    fn complex_52_fused_matches_to_ints_and_catches_truncation() {
        let groups = vec![
            (100u64, 0usize, vec![0u64; 17]),
            (42u64, 7usize, (0..23).map(|i| (i * 5) % 128).collect()),
            (511u64, 12usize, (0..19).map(|i| (i * 197) % 4096).collect()),
            (7u64, 0usize, vec![0u64; 5]),
            (88u64, 5usize, (0..9).map(|i| i % 32).collect()),
        ];
        for &dec_scale in &[0i16, 2, -1] {
            let (mut msg, n_points) = build_complex_msg_raw(2, 0, 0, 0, 0, 12, &groups, 0, 0, None);
            let subs = scan_bytes(&msg);
            let sub = &subs[0];
            let sec5 = sub.sections[5].unwrap().slice(&msg);
            let sec7 = sub.sections[7].unwrap().slice(&msg);
            let mut tpl = sec5[11..].to_vec();
            // Patch decimal scale factor (bytes 6..8 of template 5.2 in WMO sign-magnitude)
            let raw_dec: u16 = if dec_scale < 0 {
                0x8000 | ((-dec_scale) as u16)
            } else {
                dec_scale as u16
            };
            tpl[6..8].copy_from_slice(&raw_dec.to_be_bytes());
            let payload = &sec7[5..];

            let unpacked = decode_grib2_complex_to_ints(&tpl, 2, payload, n_points, None).unwrap();
            let ints = match unpacked.ints {
                ComplexInts::I64(v) => v,
                _ => unreachable!(),
            };

            let mut exp_f64 = vec![0.0_f64; n_points];
            let mut os_exp64 = OutputSlice::F64(&mut exp_f64);
            apply_scaled_i64_with_bitmap(
                &ints,
                unpacked.bin_scale,
                unpacked.ref_val,
                unpacked.dec_scale,
                false,
                None,
                n_points,
                f64::NAN,
                &mut os_exp64,
            )
            .unwrap();

            let mut fused_f64 = vec![0.0_f64; n_points];
            let mut os_fused64 = OutputSlice::F64(&mut fused_f64);
            decode_grib2_complex(&tpl, 2, payload, n_points, None, f64::NAN, &mut os_fused64)
                .unwrap();

            for i in 0..n_points {
                assert_eq!(
                    fused_f64[i].to_bits(),
                    exp_f64[i].to_bits(),
                    "5.2 fused f64 mismatch dec_scale={dec_scale} idx={i}"
                );
            }

            let mut fused_f32 = vec![0.0_f32; n_points];
            let mut os_fused32 = OutputSlice::F32(&mut fused_f32);
            decode_grib2_complex(&tpl, 2, payload, n_points, None, f64::NAN, &mut os_fused32)
                .unwrap();
            for i in 0..n_points {
                assert_eq!(
                    fused_f32[i].to_bits(),
                    (exp_f64[i] as f32).to_bits(),
                    "5.2 fused f32 mismatch dec_scale={dec_scale} idx={i}"
                );
            }

            // Truncated payload inside group values must return DecodeError::Truncated
            let trunc_payload = &payload[..payload.len() - 1];
            let mut trunc_out = vec![0.0_f64; n_points];
            let mut os_trunc = OutputSlice::F64(&mut trunc_out);
            let err = decode_grib2_complex(
                &tpl,
                2,
                trunc_payload,
                n_points,
                None,
                f64::NAN,
                &mut os_trunc,
            )
            .unwrap_err();
            assert!(matches!(err, DecodeError::Truncated { .. }));
            // Also verify non-empty msg mutation keeps compiler happy on `mut msg`
            msg.clear();
        }

        // Trailing zero-padded values beyond declared groups (sum(group_lens) < n_points)
        let short_groups = vec![(15u64, 4usize, vec![1u64, 2, 3])];
        let (msg_short, _) = build_complex_msg_raw(2, 0, 0, 0, 0, 8, &short_groups, 0, 0, None);
        let subs_short = scan_bytes(&msg_short);
        let sec5_short = subs_short[0].sections[5].unwrap().slice(&msg_short);
        let sec7_short = subs_short[0].sections[7].unwrap().slice(&msg_short);
        let mut tpl_short = sec5_short[11..].to_vec();
        tpl_short[0..4].copy_from_slice(&273.15f32.to_be_bytes());
        tpl_short[6..8].copy_from_slice(&1i16.to_be_bytes()); // dec_scale != 1.0 (10^-1)
        let payload_short = &sec7_short[5..];
        let total_pts = 8usize;

        let unpacked_short =
            decode_grib2_complex_to_ints(&tpl_short, 2, payload_short, total_pts, None).unwrap();
        let ints_short = match unpacked_short.ints {
            ComplexInts::I64(v) => v,
            _ => unreachable!(),
        };
        let mut exp_short64 = vec![f64::NAN; total_pts];
        let mut os_exp_short64 = OutputSlice::F64(&mut exp_short64);
        apply_scaled_i64_with_bitmap(
            &ints_short,
            unpacked_short.bin_scale,
            unpacked_short.ref_val,
            unpacked_short.dec_scale,
            false,
            None,
            total_pts,
            f64::NAN,
            &mut os_exp_short64,
        )
        .unwrap();

        let mut fused_short64 = vec![f64::NAN; total_pts];
        let mut os_fused_short64 = OutputSlice::F64(&mut fused_short64);
        decode_grib2_complex(
            &tpl_short,
            2,
            payload_short,
            total_pts,
            None,
            f64::NAN,
            &mut os_fused_short64,
        )
        .unwrap();
        for i in 0..total_pts {
            assert_eq!(
                fused_short64[i].to_bits(),
                exp_short64[i].to_bits(),
                "5.2 trailing-zero f64 mismatch idx={i}"
            );
        }

        let mut fused_short32 = vec![f32::NAN; total_pts];
        let mut os_fused_short32 = OutputSlice::F32(&mut fused_short32);
        decode_grib2_complex(
            &tpl_short,
            2,
            payload_short,
            total_pts,
            None,
            f64::NAN,
            &mut os_fused_short32,
        )
        .unwrap();
        for i in 0..total_pts {
            assert_eq!(
                fused_short32[i].to_bits(),
                (exp_short64[i] as f32).to_bits(),
                "5.2 trailing-zero f32 mismatch idx={i}"
            );
        }
    }
}
