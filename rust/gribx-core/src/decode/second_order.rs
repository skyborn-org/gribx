//! GribJump group-level partial decoding for ECMWF second-order packings:
//! - GRIB2 Template `5.50001` (`grid_second_order`, no boustrophedonic)
//! - GRIB2 Template `5.50002` (`grid_second_order`, optional `boustrophedonicOrdering`)
//! - GRIB1 `grid_second_order` (all 4 variants: `general_ext`, `general_grib1`,
//!   `constant_width`, `row_by_row`).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, ibm_to_f64, read_bits_unchecked, signed2, u16_be, u32_be,
    BitReader, OutputSlice,
};
use crate::decode::grib2::ComplexInts;
use crate::decode::jump::{
    decode_segs_with_bitmap, fill_prefix, scale_i128_sample, scale_i64_sample, validate_ranges,
    BitmapJumpIndex, PhysSegment, RangeSpec, SubmessageByteRange,
};
use crate::decode::jump_info::find_covering_sec7_bytes;
use crate::decode::legacy_packing::{fill_constant_with_bitmap, reconstruct_spd, SpdInt};
use crate::decode::scanning::{
    alt_row_scan_dims, apply_boustrophedonic_in_place, apply_scaled_i128_with_bitmap,
    apply_scaled_i64_with_bitmap, BitmapRef,
};
use crate::decode::DecodeOptions;
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::range_source::ByteRangeSource;
use crate::remote_index::{coalesce_byte_ranges, ByteSpan};

/// Pre-indexed group table for partial-range decoding of GRIB1/GRIB2 second-order fields.
#[derive(Debug, Clone)]
pub struct SecondOrderGroupIndex {
    pub(crate) ref_val: f64,
    pub(crate) bin_scale: f64,
    pub(crate) dec_scale: f64,
    pub(crate) boustrophedonic: bool,
    pub(crate) order_of_spd: usize,
    pub(crate) spd_vals: [i128; 3],
    pub(crate) bias: i128,
    pub(crate) wide: bool,
    pub(crate) n_vals: usize,
    /// Byte offset from the start of Section 7 (GRIB2) or Section 4 (GRIB1) to the
    /// packed delta bitstream.
    pub(crate) val_data_offset: usize,
    pub(crate) ngroups: usize,
    /// Sample start index of each group (`len == ngroups + 1`, `group_starts[0] == order_of_spd`).
    pub(crate) group_starts: Vec<usize>,
    /// Bit offset of each group's deltas relative to `val_data_offset`.
    pub(crate) group_bit_offsets: Vec<u64>,
    pub(crate) group_fovs: Vec<i128>,
    pub(crate) group_widths: Vec<u16>,
    pub(crate) bitmap: Option<BitmapJumpIndex>,
}

/// Return the descriptor-table byte length inside GRIB2 Section 7 payload (after the 5-byte
/// section header) for Templates `5.50001` / `5.50002`, validating `ngroups <= n_vals`.
pub(crate) fn grib2_second_order_header_bytes(
    tpl: &[u8],
    drt: u16,
    n_vals: usize,
) -> Result<usize, DecodeError> {
    let min_len = if drt == 50002 { 22 } else { 21 };
    if tpl.len() < min_len {
        return Err(DecodeError::Truncated {
            offset: tpl.len(),
            msg: "GRIB2 second-order template header truncated",
        });
    }
    let width_of_fov = tpl[9] as usize;
    let ngroups = u32_be(&tpl[10..14]) as usize;
    let width_of_widths = tpl[18] as usize;
    let width_of_lengths = tpl[19] as usize;
    if width_of_widths > 64 || width_of_lengths > 64 || width_of_fov > 64 {
        return Err(DecodeError::InvalidData {
            msg: "GRIB2 second-order descriptor bit width exceeds 64".to_string(),
        });
    }
    if ngroups == 0 {
        return Ok(0);
    }
    if ngroups > n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB2 second-order ngroups {ngroups} exceeds coded value count {n_vals}"),
        });
    }
    let gw_bytes = width_of_widths
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order group widths size overflow".to_string(),
        })?
        .div_ceil(8);
    let gl_bytes = width_of_lengths
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order group lengths size overflow".to_string(),
        })?
        .div_ceil(8);
    let fov_bytes = width_of_fov
        .checked_mul(ngroups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order first-order values size overflow".to_string(),
        })?
        .div_ceil(8);
    gw_bytes
        .checked_add(gl_bytes)
        .and_then(|v| v.checked_add(fov_bytes))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB2 second-order Section 7 table size overflow".to_string(),
        })
}

/// Return the Section 4 byte offset where the packed delta bitstream begins for GRIB1
/// `grid_second_order`, or `Ok(None)` if `sec4_prefix` is too short to read the SPD width.
pub(crate) fn grib1_second_order_header_bytes(
    sec4_prefix: &[u8],
    n_vals: usize,
) -> Result<Option<usize>, DecodeError> {
    if sec4_prefix.len() < 21 {
        return Ok(None);
    }
    let width_of_first_order = sec4_prefix[10] as usize;
    if width_of_first_order > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB1 second-order widthOfFirstOrder={width_of_first_order} exceeds 64"),
        });
    }
    let ext = sec4_prefix[13];
    let secondary_bitmap_present = (ext & 0x20) != 0;
    let diff_width = (ext & 0x10) != 0;
    let general_ext = (ext & 0x08) != 0;
    let order_of_spd = ((ext & 0x01) + 2 * ((ext >> 1) & 0x01)) as usize;

    let coded_num_groups = u16_be(&sec4_prefix[16..18]) as usize;
    let num_second_order = u16_be(&sec4_prefix[18..20]) as usize;
    let extra_values = sec4_prefix[20] as usize;
    let num_groups = coded_num_groups + 65536 * extra_values;
    if num_groups > n_vals {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "GRIB1 second-order num_groups {num_groups} exceeds coded value count {n_vals}"
            ),
        });
    }

    if general_ext {
        if sec4_prefix.len() < 25 {
            return Ok(None);
        }
        let width_of_widths = sec4_prefix[21] as usize;
        let width_of_lengths = sec4_prefix[22] as usize;
        if width_of_widths > 64 || width_of_lengths > 64 {
            return Err(DecodeError::InvalidData {
                msg: "GRIB1 second-order descriptor bit width exceeds 64".to_string(),
            });
        }
        let mut cur = 25usize;
        if order_of_spd > 0 {
            if sec4_prefix.len() <= cur {
                return Ok(None);
            }
            let width_of_spd = sec4_prefix[cur] as usize;
            if width_of_spd > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("GRIB1 second-order widthOfSPD={width_of_spd} exceeds 64"),
                });
            }
            cur += 1;
            let spd_bytes = width_of_spd
                .checked_mul(order_of_spd + 1)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "GRIB1 SPD byte count overflow".to_string(),
                })?
                .div_ceil(8);
            cur = cur
                .checked_add(spd_bytes)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "GRIB1 SPD offset overflow".to_string(),
                })?;
        }
        let gw_bytes = width_of_widths
            .checked_mul(num_groups)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 second-order group widths size overflow".to_string(),
            })?
            .div_ceil(8);
        let gl_bytes = width_of_lengths
            .checked_mul(num_groups)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 second-order group lengths size overflow".to_string(),
            })?
            .div_ceil(8);
        let fov_bytes = width_of_first_order
            .checked_mul(num_groups)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 second-order first-order values size overflow".to_string(),
            })?
            .div_ceil(8);
        let end = cur
            .checked_add(gw_bytes)
            .and_then(|v| v.checked_add(gl_bytes))
            .and_then(|v| v.checked_add(fov_bytes))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 second-order table offset overflow".to_string(),
            })?;
        return Ok(Some(end));
    }

    let fov_bytes = width_of_first_order
        .checked_mul(num_groups)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "GRIB1 second-order first-order values size overflow".to_string(),
        })?
        .div_ceil(8);
    if secondary_bitmap_present && diff_width {
        let sec_bmp_bytes = num_second_order.div_ceil(8);
        let end = 21usize
            .checked_add(num_groups)
            .and_then(|v| v.checked_add(sec_bmp_bytes))
            .and_then(|v| v.checked_add(fov_bytes))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 general second-order header size overflow".to_string(),
            })?;
        Ok(Some(end))
    } else if secondary_bitmap_present && !diff_width {
        let sec_bmp_bytes = num_second_order.div_ceil(8);
        let end = 22usize
            .checked_add(sec_bmp_bytes)
            .and_then(|v| v.checked_add(fov_bytes))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 constant-width second-order header size overflow".to_string(),
            })?;
        Ok(Some(end))
    } else {
        let end = 21usize
            .checked_add(num_groups)
            .and_then(|v| v.checked_add(fov_bytes))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "GRIB1 row-by-row second-order header size overflow".to_string(),
            })?;
        Ok(Some(end))
    }
}

fn build_group_tables_from_readers(
    ngroups: usize,
    order_of_spd: usize,
    width_of_widths: usize,
    width_of_lengths: usize,
    width_of_fov: usize,
    gw_bytes: usize,
    gl_bytes: usize,
    fov_bytes: usize,
    table_bytes: &[u8],
    expected_coded: usize,
) -> Result<(Vec<usize>, Vec<u64>, Vec<i128>, Vec<u16>, usize), DecodeError> {
    let mut gw_reader = BitReader::new(&table_bytes[..gw_bytes]);
    let mut group_widths = Vec::with_capacity(ngroups);
    let mut max_gw = 0usize;
    for _ in 0..ngroups {
        let gw = gw_reader.read_u64(width_of_widths)? as usize;
        if gw > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("second-order group width {gw} exceeds 64"),
            });
        }
        max_gw = max_gw.max(gw);
        group_widths.push(gw as u16);
    }

    let mut gl_reader = BitReader::new(&table_bytes[gw_bytes..gw_bytes + gl_bytes]);
    let mut group_starts = Vec::with_capacity(ngroups + 1);
    let mut group_bit_offsets = Vec::with_capacity(ngroups);
    group_starts.push(order_of_spd);
    let mut n_acc = order_of_spd;
    let mut bit_off = 0u64;
    for &gw_u16 in &group_widths {
        let gl = usize::try_from(gl_reader.read_u64(width_of_lengths)?).map_err(|_| {
            DecodeError::InvalidData {
                msg: "second-order group length exceeds usize".to_string(),
            }
        })?;
        group_bit_offsets.push(bit_off);
        n_acc = n_acc
            .checked_add(gl)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "second-order coded count overflow".to_string(),
            })?;
        let group_bits =
            (gl as u64)
                .checked_mul(gw_u16 as u64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "second-order group bit offset overflow".to_string(),
                })?;
        bit_off = bit_off
            .checked_add(group_bits)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "second-order group bit offset overflow".to_string(),
            })?;
        group_starts.push(n_acc);
    }

    if n_acc < expected_coded || n_acc > expected_coded.max(order_of_spd) {
        return Err(DecodeError::InvalidData {
            msg: format!("second-order coded count {n_acc} mismatches expected {expected_coded}"),
        });
    }

    let mut fov_reader =
        BitReader::new(&table_bytes[gw_bytes + gl_bytes..gw_bytes + gl_bytes + fov_bytes]);
    let mut group_fovs = Vec::with_capacity(ngroups);
    for _ in 0..ngroups {
        group_fovs.push(fov_reader.read_u64(width_of_fov)? as i128);
    }

    Ok((
        group_starts,
        group_bit_offsets,
        group_fovs,
        group_widths,
        max_gw,
    ))
}

impl SecondOrderGroupIndex {
    /// Build a [`SecondOrderGroupIndex`] from GRIB2 Template `5.50001` / `5.50002` and
    /// at least the descriptor header prefix of Section 7 payload (`&sec7[5..]`).
    pub fn from_grib2(
        tpl: &[u8],
        drt: u16,
        sec7_payload: &[u8],
        n_vals: usize,
    ) -> Result<Self, DecodeError> {
        let min_len = if drt == 50002 { 22 } else { 21 };
        if tpl.len() < min_len {
            return Err(DecodeError::Truncated {
                offset: tpl.len(),
                msg: "GRIB2 second-order template header truncated",
            });
        }
        let ref_val = f32_be(&tpl[0..4]) as f64;
        let bin_scale = codes_pow2(signed2(&tpl[4..6]) as i32);
        let dec_scale = codes_pow10(-(signed2(&tpl[6..8]) as i32) as i64);
        let bpv = tpl[8] as usize;
        let width_of_fov = tpl[9] as usize;
        let ngroups = u32_be(&tpl[10..14]) as usize;
        let width_of_widths = tpl[18] as usize;
        let width_of_lengths = tpl[19] as usize;
        let (boustrophedonic, order_of_spd, spd_off) = if drt == 50002 {
            ((tpl[20] & 0x80) != 0, tpl[21] as usize, 22usize)
        } else {
            (false, tpl[20] as usize, 21usize)
        };

        if order_of_spd > 3 {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported GRIB2 second-order orderOfSPD={order_of_spd}"),
            });
        }
        if width_of_widths > 64 || width_of_lengths > 64 || width_of_fov > 64 {
            return Err(DecodeError::InvalidData {
                msg: "GRIB2 second-order descriptor bit width exceeds 64".to_string(),
            });
        }

        if ngroups == 0 {
            return Ok(Self {
                ref_val,
                bin_scale,
                dec_scale,
                boustrophedonic,
                order_of_spd: 0,
                spd_vals: [0; 3],
                bias: 0,
                wide: false,
                n_vals,
                val_data_offset: 5,
                ngroups: 0,
                group_starts: Vec::new(),
                group_bit_offsets: Vec::new(),
                group_fovs: Vec::new(),
                group_widths: Vec::new(),
                bitmap: None,
            });
        }

        let mut spd_vals = [0i128; 3];
        let mut bias = 0i128;
        let mut width_of_spd = 0usize;
        if order_of_spd > 0 {
            if tpl.len() <= spd_off {
                return Err(DecodeError::Truncated {
                    offset: tpl.len(),
                    msg: "GRIB2 second-order template missing widthOfSPD",
                });
            }
            width_of_spd = tpl[spd_off] as usize;
            if width_of_spd > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("GRIB2 second-order widthOfSPD={width_of_spd} exceeds 64"),
                });
            }
            let spd_bytes = (width_of_spd * (order_of_spd + 1)).div_ceil(8);
            if tpl.len() < spd_off + 1 + spd_bytes {
                return Err(DecodeError::Truncated {
                    offset: tpl.len(),
                    msg: "GRIB2 second-order SPD descriptors truncated",
                });
            }
            let mut r_spd = BitReader::new(&tpl[spd_off + 1..spd_off + 1 + spd_bytes]);
            for slot in spd_vals[..order_of_spd].iter_mut() {
                *slot = r_spd.read_u64(width_of_spd)? as i128;
            }
            bias = r_spd.read_signed_sm(width_of_spd)? as i128;
        }

        let hdr_bytes = grib2_second_order_header_bytes(tpl, drt, n_vals)?;
        if sec7_payload.len() < hdr_bytes {
            return Err(DecodeError::Truncated {
                offset: sec7_payload.len(),
                msg: "GRIB2 second-order Section 7 descriptor tables truncated",
            });
        }
        let gw_bytes = (width_of_widths * ngroups).div_ceil(8);
        let gl_bytes = (width_of_lengths * ngroups).div_ceil(8);
        let fov_bytes = (width_of_fov * ngroups).div_ceil(8);

        let (group_starts, group_bit_offsets, group_fovs, group_widths, max_gw) =
            build_group_tables_from_readers(
                ngroups,
                order_of_spd,
                width_of_widths,
                width_of_lengths,
                width_of_fov,
                gw_bytes,
                gl_bytes,
                fov_bytes,
                &sec7_payload[..hdr_bytes],
                n_vals,
            )?;

        let wide = width_of_fov > 32 || max_gw > 32 || width_of_spd > 32 || bpv > 32;

        Ok(Self {
            ref_val,
            bin_scale,
            dec_scale,
            boustrophedonic,
            order_of_spd,
            spd_vals,
            bias,
            wide,
            n_vals,
            val_data_offset: 5 + hdr_bytes,
            ngroups,
            group_starts,
            group_bit_offsets,
            group_fovs,
            group_widths,
            bitmap: None,
        })
    }

    /// Build a [`SecondOrderGroupIndex`] from GRIB1 Section 4 header/descriptor bytes
    /// (covering all 4 variants: `general_ext`, `general_grib1`, `constant_width`, `row_by_row`).
    pub fn from_grib1(
        sec4_hdr: &[u8],
        grid: &GridInfo,
        bin_scale: i32,
        dec_scale: i32,
        ref_val: f64,
        bitmap: Option<BitmapRef<'_>>,
        n_vals: usize,
    ) -> Result<Self, DecodeError> {
        if sec4_hdr.len() < 21 {
            return Err(DecodeError::Truncated {
                offset: sec4_hdr.len(),
                msg: "GRIB1 second-order Section 4 shorter than 21 bytes",
            });
        }
        let width_of_first_order = sec4_hdr[10] as usize;
        if width_of_first_order > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB1 second-order widthOfFirstOrder={width_of_first_order} exceeds 64"
                ),
            });
        }
        let ext = sec4_hdr[13];
        let secondary_bitmap_present = (ext & 0x20) != 0;
        let diff_width = (ext & 0x10) != 0;
        let general_ext = (ext & 0x08) != 0;
        let boustrophedonic = (ext & 0x04) != 0;
        let order_of_spd = ((ext & 0x01) + 2 * ((ext >> 1) & 0x01)) as usize;

        let coded_num_groups = u16_be(&sec4_hdr[16..18]) as usize;
        let num_second_order = u16_be(&sec4_hdr[18..20]) as usize;
        let extra_values = sec4_hdr[20] as usize;
        let num_groups = coded_num_groups + 65536 * extra_values;
        if num_groups > n_vals {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB1 second-order num_groups {num_groups} exceeds coded value count {n_vals}"
                ),
            });
        }

        let s = codes_pow2(bin_scale);
        let d = codes_pow10(-dec_scale as i64);

        if general_ext {
            if sec4_hdr.len() < 25 {
                return Err(DecodeError::Truncated {
                    offset: sec4_hdr.len(),
                    msg: "GRIB1 general extended second-order header truncated",
                });
            }
            let width_of_widths = sec4_hdr[21] as usize;
            let width_of_lengths = sec4_hdr[22] as usize;
            if width_of_widths > 64 || width_of_lengths > 64 {
                return Err(DecodeError::InvalidData {
                    msg: "GRIB1 second-order descriptor bit width exceeds 64".to_string(),
                });
            }
            let mut cur = 25usize;
            let mut spd_vals = [0i128; 3];
            let mut bias = 0i128;
            let mut width_of_spd = 0usize;
            if order_of_spd > 0 {
                if cur >= sec4_hdr.len() {
                    return Err(DecodeError::Truncated {
                        offset: cur,
                        msg: "GRIB1 SPD width truncated",
                    });
                }
                width_of_spd = sec4_hdr[cur] as usize;
                if width_of_spd > 64 {
                    return Err(DecodeError::InvalidData {
                        msg: format!("GRIB1 second-order widthOfSPD={width_of_spd} exceeds 64"),
                    });
                }
                cur += 1;
                let spd_bytes = width_of_spd
                    .checked_mul(order_of_spd + 1)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB1 SPD byte count overflow".to_string(),
                    })?
                    .div_ceil(8);
                let spd_end =
                    cur.checked_add(spd_bytes)
                        .ok_or_else(|| DecodeError::InvalidData {
                            msg: "GRIB1 SPD offset overflow".to_string(),
                        })?;
                if spd_end > sec4_hdr.len() {
                    return Err(DecodeError::Truncated {
                        offset: cur,
                        msg: "GRIB1 SPD values truncated",
                    });
                }
                let mut spd_reader = BitReader::new(&sec4_hdr[cur..spd_end]);
                for slot in spd_vals[..order_of_spd].iter_mut() {
                    *slot = spd_reader.read_u64(width_of_spd)? as i128;
                }
                bias = spd_reader.read_signed_sm(width_of_spd)? as i128;
                cur = spd_end;
            }

            if num_groups == 0 {
                if order_of_spd < n_vals {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "GRIB1 second-order coded count {order_of_spd} mismatches expected {n_vals}"
                        ),
                    });
                }
                return Ok(Self {
                    ref_val,
                    bin_scale: s,
                    dec_scale: d,
                    boustrophedonic,
                    order_of_spd,
                    spd_vals,
                    bias,
                    wide: width_of_first_order > 32 || width_of_spd > 32,
                    n_vals: order_of_spd,
                    val_data_offset: cur,
                    ngroups: 0,
                    group_starts: vec![order_of_spd],
                    group_bit_offsets: Vec::new(),
                    group_fovs: Vec::new(),
                    group_widths: Vec::new(),
                    bitmap: None,
                });
            }

            let gw_bytes = (width_of_widths * num_groups).div_ceil(8);
            let gl_bytes = (width_of_lengths * num_groups).div_ceil(8);
            let fov_bytes = (width_of_first_order * num_groups).div_ceil(8);
            let hdr_end = cur
                .checked_add(gw_bytes)
                .and_then(|v| v.checked_add(gl_bytes))
                .and_then(|v| v.checked_add(fov_bytes))
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "GRIB1 second-order table offset overflow".to_string(),
                })?;
            if hdr_end > sec4_hdr.len() {
                return Err(DecodeError::Truncated {
                    offset: cur,
                    msg: "GRIB1 general extended second-order tables truncated",
                });
            }

            let (group_starts, group_bit_offsets, group_fovs, group_widths, max_gw) =
                build_group_tables_from_readers(
                    num_groups,
                    order_of_spd,
                    width_of_widths,
                    width_of_lengths,
                    width_of_first_order,
                    gw_bytes,
                    gl_bytes,
                    fov_bytes,
                    &sec4_hdr[cur..hdr_end],
                    n_vals,
                )?;

            let wide = width_of_first_order > 32 || max_gw > 32 || width_of_spd > 32;
            return Ok(Self {
                ref_val,
                bin_scale: s,
                dec_scale: d,
                boustrophedonic,
                order_of_spd,
                spd_vals,
                bias,
                wide,
                n_vals,
                val_data_offset: hdr_end,
                ngroups: num_groups,
                group_starts,
                group_bit_offsets,
                group_fovs,
                group_widths,
                bitmap: None,
            });
        }

        if secondary_bitmap_present && diff_width {
            // `grid_second_order_general_grib1`
            if num_second_order < n_vals {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "GRIB1 second-order num_second_order {num_second_order} < expected coded count {n_vals}"
                    ),
                });
            }
            let cur = 21usize;
            if cur + num_groups > sec4_hdr.len() {
                return Err(DecodeError::Truncated {
                    offset: cur,
                    msg: "GRIB1 general second-order groupWidths truncated",
                });
            }
            let raw_gws = &sec4_hdr[cur..cur + num_groups];
            for &gw_u8 in raw_gws {
                if gw_u8 > 64 {
                    return Err(DecodeError::InvalidData {
                        msg: format!("GRIB1 second-order group width {gw_u8} exceeds 64"),
                    });
                }
            }
            let mut reader = BitReader::new(&sec4_hdr[cur + num_groups..]);
            let mut sec_bmp = vec![0u8; num_second_order + 1];
            sec_bmp[num_second_order] = 1;
            for slot in sec_bmp[..num_second_order].iter_mut() {
                *slot = reader.read_u64(1)? as u8;
            }
            reader.align_to_byte();
            let mut first_order = Vec::with_capacity(num_groups);
            for _ in 0..num_groups {
                first_order.push(reader.read_u64(width_of_first_order)? as i128);
            }
            reader.align_to_byte();
            let val_data_offset = cur + num_groups + reader.bit_pos() / 8;

            let mut group_starts = Vec::with_capacity(num_groups + 1);
            let mut group_bit_offsets = Vec::with_capacity(num_groups);
            let mut group_fovs = Vec::with_capacity(num_groups);
            let mut group_widths = Vec::with_capacity(num_groups);
            group_starts.push(0);
            let mut n = 0usize;
            let mut grp: isize = -1;
            let mut bit_off = 0u64;
            while n < num_second_order {
                if sec_bmp[n] == 0 {
                    return Err(DecodeError::InvalidData {
                        msg: "GRIB1 second-order secondary bitmap must start group with 1"
                            .to_string(),
                    });
                }
                let mut p = n + 1;
                let mut grp_len = 1usize;
                while p < sec_bmp.len() && sec_bmp[p] == 0 {
                    grp_len += 1;
                    p += 1;
                }
                grp += 1;
                if grp < 0 || (grp as usize) >= num_groups {
                    return Err(DecodeError::InvalidData {
                        msg: format!(
                            "GRIB1 second-order secondary bitmap group index {grp} out of range (num_groups={num_groups})"
                        ),
                    });
                }
                let gi = grp as usize;
                let gw = raw_gws[gi] as u16;
                group_bit_offsets.push(bit_off);
                group_fovs.push(first_order[gi]);
                group_widths.push(gw);
                bit_off = bit_off
                    .checked_add((grp_len as u64).saturating_mul(gw as u64))
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB1 second-order bit offset overflow".to_string(),
                    })?;
                n += grp_len;
                group_starts.push(n);
            }
            let actual_groups = group_widths.len();
            let max_gw = group_widths.iter().copied().max().unwrap_or(0) as usize;
            return Ok(Self {
                ref_val,
                bin_scale: s,
                dec_scale: d,
                boustrophedonic,
                order_of_spd: 0,
                spd_vals: [0; 3],
                bias: 0,
                wide: width_of_first_order > 32 || max_gw > 32,
                n_vals: num_second_order,
                val_data_offset,
                ngroups: actual_groups,
                group_starts,
                group_bit_offsets,
                group_fovs,
                group_widths,
                bitmap: None,
            });
        }

        if secondary_bitmap_present && !diff_width {
            // `grid_second_order_constant_width`
            if num_second_order < n_vals {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "GRIB1 constant-width second-order num_second_order {num_second_order} < expected coded count {n_vals}"
                    ),
                });
            }
            if sec4_hdr.len() < 22 {
                return Err(DecodeError::Truncated {
                    offset: sec4_hdr.len(),
                    msg: "GRIB1 constant-width second-order header truncated",
                });
            }
            let gw = sec4_hdr[21] as usize;
            if gw > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("GRIB1 constant-width second-order width {gw} exceeds 64"),
                });
            }
            let sec_bmp_bytes = num_second_order.div_ceil(8);
            if 22 + sec_bmp_bytes > sec4_hdr.len() {
                return Err(DecodeError::Truncated {
                    offset: sec4_hdr.len(),
                    msg: "GRIB1 constant-width second-order secondary bitmap truncated",
                });
            }
            let mut reader = BitReader::new(&sec4_hdr[22..]);
            let mut sec_bmp = vec![0u8; num_second_order];
            for slot in sec_bmp.iter_mut() {
                *slot = reader.read_u64(1)? as u8;
            }
            reader.align_to_byte();
            let fov_bits = num_groups
                .checked_mul(width_of_first_order)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "GRIB1 constant-width first-order bit count overflow".to_string(),
                })?;
            if fov_bits.div_ceil(8) > sec4_hdr.len().saturating_sub(22 + reader.bit_pos() / 8) {
                return Err(DecodeError::Truncated {
                    offset: sec4_hdr.len(),
                    msg: "GRIB1 constant-width first-order values truncated",
                });
            }
            let mut first_order = Vec::with_capacity(num_groups);
            for _ in 0..num_groups {
                first_order.push(reader.read_u64(width_of_first_order)? as i128);
            }
            reader.align_to_byte();
            let val_data_offset = 22 + reader.bit_pos() / 8;

            let mut group_starts = Vec::new();
            let mut group_bit_offsets = Vec::new();
            let mut group_fovs = Vec::new();
            let mut group_widths = Vec::new();
            group_starts.push(0);
            let mut n = 0usize;
            let mut grp: isize = -1;
            let mut bit_off = 0u64;
            while n < num_second_order {
                grp += sec_bmp[n] as isize;
                let fovi = if grp >= 0 && (grp as usize) < num_groups {
                    first_order[grp as usize]
                } else {
                    0
                };
                let mut p = n + 1;
                while p < num_second_order && sec_bmp[p] == 0 {
                    p += 1;
                }
                let grp_len = p - n;
                group_bit_offsets.push(bit_off);
                group_fovs.push(fovi);
                group_widths.push(gw as u16);
                bit_off = bit_off
                    .checked_add((grp_len as u64).saturating_mul(gw as u64))
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "GRIB1 constant-width bit offset overflow".to_string(),
                    })?;
                n = p;
                group_starts.push(n);
            }
            let actual_groups = group_widths.len();
            return Ok(Self {
                ref_val,
                bin_scale: s,
                dec_scale: d,
                boustrophedonic,
                order_of_spd: 0,
                spd_vals: [0; 3],
                bias: 0,
                wide: width_of_first_order > 32 || gw > 32,
                n_vals: num_second_order,
                val_data_offset,
                ngroups: actual_groups,
                group_starts,
                group_bit_offsets,
                group_fovs,
                group_widths,
                bitmap: None,
            });
        }

        // `grid_second_order_row_by_row`
        let cur = 21usize;
        if cur + num_groups > sec4_hdr.len() {
            return Err(DecodeError::Truncated {
                offset: cur,
                msg: "GRIB1 row-by-row second-order groupWidths truncated",
            });
        }
        let raw_gws = &sec4_hdr[cur..cur + num_groups];
        for &gw_u8 in raw_gws {
            if gw_u8 > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("GRIB1 row-by-row second-order width {gw_u8} exceeds 64"),
                });
            }
        }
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
        let mut pt = 0usize;
        let numbers_per_row: Vec<usize> = (0..num_rows)
            .map(|r| {
                let row_pts = grid
                    .pl
                    .as_ref()
                    .map_or(num_cols, |pl| pl.get(r).copied().unwrap_or(0) as usize);
                if let Some(bmp) = bitmap {
                    let mut cnt = 0usize;
                    for _ in 0..row_pts {
                        if bmp.is_valid(pt) {
                            cnt += 1;
                        }
                        pt += 1;
                    }
                    cnt
                } else {
                    row_pts
                }
            })
            .collect();

        let mut reader = BitReader::new(&sec4_hdr[cur + num_groups..]);
        let mut first_order = Vec::with_capacity(num_groups);
        for _ in 0..num_groups {
            first_order.push(reader.read_u64(width_of_first_order)? as i128);
        }
        reader.align_to_byte();
        let val_data_offset = cur + num_groups + reader.bit_pos() / 8;

        let total_coded: usize = numbers_per_row.iter().copied().sum();
        if total_coded != n_vals {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB1 row-by-row second-order total_coded {total_coded} != expected coded count {n_vals}"
                ),
            });
        }

        let mut group_starts = Vec::with_capacity(num_groups + 1);
        let mut group_bit_offsets = Vec::with_capacity(num_groups);
        let mut group_fovs = Vec::with_capacity(num_groups);
        let mut group_widths = Vec::with_capacity(num_groups);
        group_starts.push(0);
        let mut n = 0usize;
        let mut k = 0usize;
        let mut bit_off = 0u64;
        for (i, &gw_u8) in raw_gws.iter().enumerate() {
            while k < numbers_per_row.len() && numbers_per_row[k] == 0 {
                k += 1;
            }
            if k >= numbers_per_row.len() {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "GRIB1 row-by-row second-order group {i} exceeds non-empty row count"
                    ),
                });
            }
            let row_cnt = numbers_per_row[k];
            if n + row_cnt > total_coded {
                return Err(DecodeError::InvalidData {
                    msg: format!(
                        "GRIB1 row-by-row second-order coded count {} exceeds total_coded {}",
                        n + row_cnt,
                        total_coded
                    ),
                });
            }
            let gw = gw_u8 as u16;
            group_bit_offsets.push(bit_off);
            group_fovs.push(first_order[i]);
            group_widths.push(gw);
            bit_off = bit_off
                .checked_add((row_cnt as u64).saturating_mul(gw as u64))
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "GRIB1 row-by-row bit offset overflow".to_string(),
                })?;
            n += row_cnt;
            group_starts.push(n);
            k += 1;
        }
        while k < numbers_per_row.len() && numbers_per_row[k] == 0 {
            k += 1;
        }
        if n != total_coded || k != numbers_per_row.len() {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "GRIB1 row-by-row second-order decoded {n}/{total_coded} coded values across {k}/{} rows",
                    numbers_per_row.len()
                ),
            });
        }

        let max_gw = raw_gws.iter().copied().max().unwrap_or(0) as usize;
        Ok(Self {
            ref_val,
            bin_scale: s,
            dec_scale: d,
            boustrophedonic,
            order_of_spd: 0,
            spd_vals: [0; 3],
            bias: 0,
            wide: width_of_first_order > 32 || max_gw > 32,
            n_vals,
            val_data_offset,
            ngroups: num_groups,
            group_starts,
            group_bit_offsets,
            group_fovs,
            group_widths,
            bitmap: None,
        })
    }

    #[inline]
    pub fn boustrophedonic(&self) -> bool {
        self.boustrophedonic
    }

    fn decode_grib1_groups<T: SecondOrderSpdInt + Default>(
        &self,
        delta_slice: &[u8],
        total_coded: usize,
    ) -> Result<Vec<T>, DecodeError> {
        let mut ints = vec![T::default(); total_coded];
        let mut n = self.order_of_spd;
        let mut val_reader = BitReader::new(delta_slice);
        for g in 0..self.ngroups {
            let gw = self.group_widths[g] as usize;
            let gl = self.group_starts[g + 1] - self.group_starts[g];
            let fov = T::from_i128(self.group_fovs[g]);
            if gw > 0 {
                for _ in 0..gl {
                    let delta = T::from_i128(val_reader.read_u64(gw)? as i128);
                    ints[n] = fov.wrapping_add(delta);
                    n += 1;
                }
            } else {
                ints[n..n + gl].fill(fov);
                n += gl;
            }
        }
        if self.order_of_spd > 0 {
            let spd = [
                T::from_i128(self.spd_vals[0]),
                T::from_i128(self.spd_vals[1]),
                T::from_i128(self.spd_vals[2]),
            ];
            reconstruct_spd(&mut ints, &spd, self.order_of_spd, T::from_i128(self.bias));
        }
        Ok(ints)
    }

    /// Decode all coded integer samples of a GRIB1 `grid_second_order` Section 4 into
    /// `ComplexInts` (`I64` for narrow widths, `I128` for `wide` >32-bit widths;
    /// shared with `grib1::decode_grib1_second_order_to_ints`).
    pub(crate) fn decode_all_grib1_to_ints(&self, sec4: &[u8]) -> Result<ComplexInts, DecodeError> {
        let total_coded = *self.group_starts.last().unwrap_or(&self.order_of_spd);
        let delta_slice = sec4.get(self.val_data_offset..).unwrap_or(&[]);
        if self.wide {
            Ok(ComplexInts::I128(
                self.decode_grib1_groups(delta_slice, total_coded)?,
            ))
        } else {
            Ok(ComplexInts::I64(
                self.decode_grib1_groups(delta_slice, total_coded)?,
            ))
        }
    }

    /// Decode all coded samples of a GRIB2 `5.50001`/`5.50002` Section 7 payload (`&sec7[5..]`)
    /// directly into `out` (shared with `legacy_packing::decode_grib2_second_order_inner`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_all_grib2_into(
        &self,
        sec7_payload: &[u8],
        n_points: usize,
        bitmap: Option<BitmapRef<'_>>,
        missing_value: f64,
        grid: &GridInfo,
        apply_boustro: bool,
        out: &mut OutputSlice<'_>,
    ) -> Result<bool, DecodeError> {
        if self.ngroups == 0 {
            fill_constant_with_bitmap(n_points, self.ref_val, bitmap, missing_value, out)?;
            if self.boustrophedonic && apply_boustro {
                apply_boustrophedonic_in_place(out, grid);
            }
            return Ok(self.boustrophedonic);
        }
        let payload_off = self.val_data_offset.saturating_sub(5);
        let delta_slice = sec7_payload.get(payload_off..).unwrap_or(&[]);
        let mut val_reader = BitReader::new(delta_slice);
        let n_coded = *self.group_starts.last().unwrap_or(&self.order_of_spd);
        if !self.wide {
            let mut ints = vec![0i64; n_coded];
            let mut n = self.order_of_spd;
            for g in 0..self.ngroups {
                let gw = self.group_widths[g] as usize;
                let gl = self.group_starts[g + 1] - self.group_starts[g];
                let fov = self.group_fovs[g] as i64;
                if gw > 0 {
                    for _ in 0..gl {
                        ints[n] = fov + val_reader.read_u64(gw)? as i64;
                        n += 1;
                    }
                } else {
                    ints[n..n + gl].fill(fov);
                    n += gl;
                }
            }
            let spd64 = [
                self.spd_vals[0] as i64,
                self.spd_vals[1] as i64,
                self.spd_vals[2] as i64,
            ];
            reconstruct_spd(&mut ints, &spd64, self.order_of_spd, self.bias as i64);
            apply_scaled_i64_with_bitmap(
                &ints,
                self.bin_scale,
                self.ref_val,
                self.dec_scale,
                false,
                bitmap,
                n_points,
                missing_value,
                out,
            )?;
        } else {
            let mut ints = vec![0i128; n_coded];
            let mut n = self.order_of_spd;
            for g in 0..self.ngroups {
                let gw = self.group_widths[g] as usize;
                let gl = self.group_starts[g + 1] - self.group_starts[g];
                let fov = self.group_fovs[g];
                if gw > 0 {
                    for _ in 0..gl {
                        ints[n] = fov + val_reader.read_u64(gw)? as i128;
                        n += 1;
                    }
                } else {
                    ints[n..n + gl].fill(fov);
                    n += gl;
                }
            }
            reconstruct_spd(&mut ints, &self.spd_vals, self.order_of_spd, self.bias);
            apply_scaled_i128_with_bitmap(
                &ints,
                self.bin_scale,
                self.ref_val,
                self.dec_scale,
                false,
                bitmap,
                n_points,
                missing_value,
                out,
            )?;
        }
        if self.boustrophedonic && apply_boustro {
            apply_boustrophedonic_in_place(out, grid);
        }
        Ok(self.boustrophedonic)
    }

    /// Compute the delta-bitstream byte count required to decode SPD prefix `0..coded_end`.
    fn spd_prefix_need_bytes(&self, coded_end: usize) -> Result<usize, DecodeError> {
        if coded_end <= self.order_of_spd || self.ngroups == 0 {
            return Ok(0);
        }
        let g_last = self
            .group_starts
            .partition_point(|&s| s < coded_end)
            .saturating_sub(1)
            .min(self.ngroups - 1);
        let take = coded_end - self.group_starts[g_last];
        let end_bit = (take as u64)
            .checked_mul(self.group_widths[g_last] as u64)
            .and_then(|b| self.group_bit_offsets[g_last].checked_add(b))
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "second-order bit offset overflow".to_string(),
            })?;
        usize::try_from(end_bit.div_ceil(8)).map_err(|_| DecodeError::InvalidData {
            msg: "second-order byte end exceeds usize".to_string(),
        })
    }

    /// Plan coalesced byte spans (relative to Section 7 for GRIB2 or Section 4 for GRIB1)
    /// required to decode `coded_ranges`.
    pub fn plan_byte_ranges(
        &self,
        coded_ranges: &[RangeSpec],
        max_gap_bytes: u64,
        max_chunk_bytes: u64,
    ) -> Result<Vec<SubmessageByteRange>, DecodeError> {
        if self.ngroups == 0 || coded_ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw_spans: Vec<(usize, usize, usize, usize)> = Vec::new();
        if self.order_of_spd > 0 {
            let max_end = coded_ranges
                .iter()
                .map(|r| r.start + r.len)
                .max()
                .unwrap_or(0)
                .min(self.n_vals);
            let total_coded = *self.group_starts.last().unwrap_or(&0);
            let coded_end = max_end.min(total_coded);
            let end_bytes = self.spd_prefix_need_bytes(coded_end)?;
            if end_bytes > 0 {
                raw_spans.push((self.val_data_offset, end_bytes, 0, coded_end));
            }
        } else {
            for &r in coded_ranges {
                if r.len == 0 {
                    continue;
                }
                let req_end = r.start + r.len;
                let mut g = self
                    .group_starts
                    .partition_point(|&s| s <= r.start)
                    .saturating_sub(1);
                while g < self.ngroups && self.group_starts[g] < req_end {
                    let gs = self.group_starts[g];
                    let ge = self.group_starts[g + 1];
                    let ov_start = gs.max(r.start);
                    let ov_end = ge.min(req_end);
                    if ov_start < ov_end {
                        let gw = self.group_widths[g] as u64;
                        if gw > 0 {
                            let bit_start = ((ov_start - gs) as u64)
                                .checked_mul(gw)
                                .and_then(|b| self.group_bit_offsets[g].checked_add(b))
                                .ok_or_else(|| DecodeError::InvalidData {
                                    msg: "second-order bit start overflow".to_string(),
                                })?;
                            let bit_end = ((ov_end - ov_start) as u64)
                                .checked_mul(gw)
                                .and_then(|b| bit_start.checked_add(b))
                                .ok_or_else(|| DecodeError::InvalidData {
                                    msg: "second-order bit end overflow".to_string(),
                                })?;
                            let start_bytes = usize::try_from(bit_start >> 3).map_err(|_| {
                                DecodeError::InvalidData {
                                    msg: "second-order byte start exceeds usize".to_string(),
                                }
                            })?;
                            let end_bytes = usize::try_from(bit_end.div_ceil(8)).map_err(|_| {
                                DecodeError::InvalidData {
                                    msg: "second-order byte end exceeds usize".to_string(),
                                }
                            })?;
                            let byte_start = self
                                .val_data_offset
                                .checked_add(start_bytes)
                                .ok_or_else(|| DecodeError::InvalidData {
                                    msg: "second-order byte start overflow".to_string(),
                                })?;
                            let byte_end =
                                self.val_data_offset.checked_add(end_bytes).ok_or_else(|| {
                                    DecodeError::InvalidData {
                                        msg: "second-order byte end overflow".to_string(),
                                    }
                                })?;
                            if byte_end > byte_start {
                                raw_spans.push((
                                    byte_start,
                                    byte_end - byte_start,
                                    ov_start,
                                    ov_end - ov_start,
                                ));
                            }
                        }
                    }
                    g += 1;
                }
            }
        }

        if raw_spans.is_empty() {
            return Ok(Vec::new());
        }
        let spans: Vec<ByteSpan> = raw_spans
            .iter()
            .enumerate()
            .map(|(id, &(sec_off, byte_len, _, _))| ByteSpan {
                id,
                offset: sec_off as u64,
                length: byte_len as u64,
            })
            .collect();
        let coalesced = coalesce_byte_ranges(&spans, max_gap_bytes, max_chunk_bytes);
        let mut out = Vec::with_capacity(coalesced.len());
        for cr in coalesced {
            let mut min_pt = usize::MAX;
            let mut max_pt = 0usize;
            for item in &cr.items {
                let (_, _, s, c) = raw_spans[item.id];
                min_pt = min_pt.min(s);
                max_pt = max_pt.max(s + c);
            }
            out.push(SubmessageByteRange {
                section7_rel_offset: cr.start as usize,
                byte_len: cr.byte_len() as usize,
                start_point: if min_pt == usize::MAX { 0 } else { min_pt },
                point_count: max_pt.saturating_sub(min_pt),
            });
        }
        Ok(out)
    }

    /// Decode coded sample `ranges` (`0..n_vals`) from an in-memory section buffer
    /// (GRIB2 full Section 7 or GRIB1 full Section 4).
    pub fn decode_coded_ranges(
        &self,
        section_bytes: &[u8],
        n_vals: usize,
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let full_br = SubmessageByteRange {
            section7_rel_offset: self.val_data_offset,
            byte_len: section_bytes.len().saturating_sub(self.val_data_offset),
            start_point: 0,
            point_count: n_vals,
        };
        let delta_slice = section_bytes.get(self.val_data_offset..).unwrap_or(&[]);
        self.decode_coded_slices(&[(full_br, delta_slice)], n_vals, ranges, out)
    }

    /// Decode coded sample `ranges` (`0..n_vals`) from fetched [`SubmessageByteRange`] slices.
    pub fn decode_coded_slices(
        &self,
        slices: &[(SubmessageByteRange, &[u8])],
        n_vals: usize,
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let total_req = validate_ranges(ranges, n_vals, out.len())?;
        if total_req == 0 {
            return Ok(());
        }
        if self.ngroups == 0 && self.order_of_spd == 0 {
            fill_prefix(out, total_req, self.ref_val);
            return Ok(());
        }

        if self.order_of_spd == 0 {
            return self.decode_independent_groups(slices, ranges, out);
        }

        if self.wide {
            self.decode_spd_stream::<i128>(slices, ranges, out)
        } else {
            self.decode_spd_stream::<i64>(slices, ranges, out)
        }
    }

    fn decode_independent_groups(
        &self,
        slices: &[(SubmessageByteRange, &[u8])],
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let mut out_off = 0usize;
        for &req in ranges {
            if req.len == 0 {
                continue;
            }
            let req_end = req.start + req.len;
            let mut g = self
                .group_starts
                .partition_point(|&s| s <= req.start)
                .saturating_sub(1);
            while g < self.ngroups && self.group_starts[g] < req_end {
                let gs = self.group_starts[g];
                let ge = self.group_starts[g + 1];
                let ov_start = gs.max(req.start);
                let ov_end = ge.min(req_end);
                if ov_start < ov_end {
                    let gw = self.group_widths[g] as usize;
                    let fov = self.group_fovs[g];
                    let cnt = ov_end - ov_start;
                    let base_out = out_off + (ov_start - req.start);
                    if gw == 0 {
                        let scaled = self.scale_int(fov);
                        for k in 0..cnt {
                            out.set(base_out + k, scaled);
                        }
                    } else {
                        let bit_start = ((ov_start - gs) as u64)
                            .checked_mul(gw as u64)
                            .and_then(|b| self.group_bit_offsets[g].checked_add(b))
                            .ok_or_else(|| DecodeError::InvalidData {
                                msg: "second-order bit start overflow".to_string(),
                            })?;
                        let need_bits = (cnt as u64).checked_mul(gw as u64).ok_or_else(|| {
                            DecodeError::InvalidData {
                                msg: "second-order bit span overflow".to_string(),
                            }
                        })?;
                        let bit_end = bit_start.checked_add(need_bits).ok_or_else(|| {
                            DecodeError::InvalidData {
                                msg: "second-order bit end overflow".to_string(),
                            }
                        })?;
                        let byte_start = self
                            .val_data_offset
                            .checked_add(usize::try_from(bit_start >> 3).map_err(|_| {
                                DecodeError::InvalidData {
                                    msg: "second-order byte start exceeds usize".to_string(),
                                }
                            })?)
                            .ok_or_else(|| DecodeError::InvalidData {
                                msg: "second-order byte start overflow".to_string(),
                            })?;
                        let byte_end = self
                            .val_data_offset
                            .checked_add(usize::try_from(bit_end.div_ceil(8)).map_err(|_| {
                                DecodeError::InvalidData {
                                    msg: "second-order byte end exceeds usize".to_string(),
                                }
                            })?)
                            .ok_or_else(|| DecodeError::InvalidData {
                                msg: "second-order byte end overflow".to_string(),
                            })?;
                        let raw_span =
                            find_covering_sec7_bytes(slices, byte_start, byte_end - byte_start)?;
                        let mut local_bit = (bit_start & 7) as usize;
                        if local_bit + cnt * gw > raw_span.len().saturating_mul(8) {
                            return Err(DecodeError::Truncated {
                                offset: raw_span.len(),
                                msg: "second-order delta bit stream truncated",
                            });
                        }
                        for k in 0..cnt {
                            let delta = read_bits_unchecked(raw_span, local_bit, gw) as i128;
                            local_bit += gw;
                            out.set(base_out + k, self.scale_int(fov + delta));
                        }
                    }
                }
                g += 1;
            }
            out_off += req.len;
        }
        Ok(())
    }

    fn decode_spd_stream<T: SecondOrderSpdInt>(
        &self,
        slices: &[(SubmessageByteRange, &[u8])],
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        #[derive(Clone, Copy)]
        struct TargetInterval {
            start: usize,
            end: usize,
            out_off: usize,
        }
        let mut intervals = Vec::with_capacity(ranges.len());
        let mut cur_out = 0usize;
        let mut max_end = 0usize;
        for &r in ranges {
            if r.len > 0 {
                let end = r.start + r.len;
                intervals.push(TargetInterval {
                    start: r.start,
                    end,
                    out_off: cur_out,
                });
                max_end = max_end.max(end);
            }
            cur_out += r.len;
        }
        if max_end == 0 {
            return Ok(());
        }
        intervals.sort_unstable_by_key(|t| t.start);

        let total_coded = *self.group_starts.last().unwrap_or(&0);
        let coded_end = max_end.min(total_coded);
        let need_bytes = self.spd_prefix_need_bytes(coded_end)?;
        let delta_buf = if need_bytes == 0 {
            &[][..]
        } else {
            find_covering_sec7_bytes(slices, self.val_data_offset, need_bytes)?
        };
        let delta_bits = delta_buf.len().saturating_mul(8);

        let bias_t = T::from_i128(self.bias);
        let s0 = T::from_i128(self.spd_vals[0]);
        let s1 = T::from_i128(self.spd_vals[1]);
        let s2 = T::from_i128(self.spd_vals[2]);

        let mut y = match self.order_of_spd {
            1 => s0,
            2 => s1.wrapping_sub(s0),
            3 => s2.wrapping_sub(s1),
            _ => T::from_i128(0),
        };
        let mut z = match self.order_of_spd {
            2 => s1,
            3 => y.wrapping_sub(s1.wrapping_sub(s0)),
            _ => T::from_i128(0),
        };
        let mut w = s2;

        let mut active_lo = 0usize;
        let mut next_req_start = intervals[0].start;
        let mut sample_idx = 0usize;

        let emit = |idx: usize,
                    val: T,
                    active_lo: &mut usize,
                    next_req_start: &mut usize,
                    out: &mut OutputSlice<'_>| {
            if idx >= *next_req_start {
                while *active_lo < intervals.len() && intervals[*active_lo].end <= idx {
                    *active_lo += 1;
                }
                if *active_lo < intervals.len() && intervals[*active_lo].start <= idx {
                    let scaled = val.scale(self.ref_val, self.bin_scale, self.dec_scale);
                    for iv in &intervals[*active_lo..] {
                        if iv.start > idx {
                            break;
                        }
                        if idx < iv.end {
                            out.set(iv.out_off + (idx - iv.start), scaled);
                        }
                    }
                    *next_req_start = intervals[*active_lo].start;
                } else {
                    *next_req_start = intervals.get(*active_lo).map_or(usize::MAX, |iv| iv.start);
                }
            }
        };

        while sample_idx < self.order_of_spd && sample_idx < max_end {
            let v = T::from_i128(self.spd_vals[sample_idx]);
            emit(sample_idx, v, &mut active_lo, &mut next_req_start, out);
            sample_idx += 1;
        }

        let mut bit_pos = 0usize;
        for g in 0..self.ngroups {
            if sample_idx >= max_end {
                break;
            }
            let gw = self.group_widths[g] as usize;
            let fov = self.group_fovs[g];
            let gl = self.group_starts[g + 1] - self.group_starts[g];
            let take = gl.min(max_end - sample_idx);
            if gw > 0 {
                let need_end = bit_pos
                    .checked_add(take.saturating_mul(gw))
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "second-order bit pos overflow".to_string(),
                    })?;
                if need_end > delta_bits {
                    return Err(DecodeError::Truncated {
                        offset: bit_pos / 8,
                        msg: "second-order delta bit stream truncated",
                    });
                }
            }
            for _ in 0..take {
                let raw_delta = if gw == 0 {
                    0
                } else {
                    let d = read_bits_unchecked(delta_buf, bit_pos, gw) as i128;
                    bit_pos += gw;
                    d
                };
                let raw_t = T::from_i128(fov + raw_delta);
                let out_v = match self.order_of_spd {
                    1 => {
                        y = y.wrapping_add(raw_t).wrapping_add(bias_t);
                        y
                    }
                    2 => {
                        y = y.wrapping_add(raw_t).wrapping_add(bias_t);
                        z = z.wrapping_add(y);
                        z
                    }
                    3 => {
                        z = z.wrapping_add(raw_t).wrapping_add(bias_t);
                        y = y.wrapping_add(z);
                        w = w.wrapping_add(y);
                        w
                    }
                    _ => raw_t,
                };
                emit(sample_idx, out_v, &mut active_lo, &mut next_req_start, out);
                sample_idx += 1;
            }
        }
        Ok(())
    }

    #[inline]
    fn scale_int(&self, v: i128) -> f64 {
        if self.wide {
            scale_i128_sample(
                v,
                false,
                self.ref_val,
                self.bin_scale,
                self.dec_scale,
                f64::NAN,
            )
        } else {
            scale_i64_sample(
                v as i64,
                false,
                self.ref_val,
                self.bin_scale,
                self.dec_scale,
                f64::NAN,
            )
        }
    }
}

trait SecondOrderSpdInt: SpdInt {
    fn from_i128(v: i128) -> Self;
    fn scale(self, ref_val: f64, bin_scale: f64, dec_scale: f64) -> f64;
}

impl SecondOrderSpdInt for i64 {
    #[inline(always)]
    fn from_i128(v: i128) -> Self {
        v as i64
    }

    #[inline(always)]
    fn scale(self, ref_val: f64, bin_scale: f64, dec_scale: f64) -> f64 {
        scale_i64_sample(self, false, ref_val, bin_scale, dec_scale, f64::NAN)
    }
}

impl SecondOrderSpdInt for i128 {
    #[inline(always)]
    fn from_i128(v: i128) -> Self {
        v
    }

    #[inline(always)]
    fn scale(self, ref_val: f64, bin_scale: f64, dec_scale: f64) -> f64 {
        scale_i128_sample(self, false, ref_val, bin_scale, dec_scale, f64::NAN)
    }
}

/// Expand logical grid-point `ranges` into physical segments, accounting for both
/// `alternativeRowScanning` and `boustrophedonic` odd-row reversal (on regular 2D grids
/// and `pl` reduced Gaussian grids).
pub(crate) fn expand_logical_ranges_with_boustro(
    ranges: &[RangeSpec],
    grid: &GridInfo,
    apply_alt_scan: bool,
    boustrophedonic: bool,
) -> Vec<PhysSegment> {
    if !boustrophedonic {
        return crate::decode::jump::expand_logical_ranges(ranges, grid, apply_alt_scan);
    }

    let mut segs = Vec::with_capacity(ranges.len());
    let mut out_off = 0usize;

    if let Some(pl) = grid.pl.as_ref() {
        let mut row_offsets = Vec::with_capacity(pl.len() + 1);
        let mut acc = 0usize;
        row_offsets.push(0);
        for &len_j in pl.iter() {
            let next = acc + (len_j as usize);
            if next > grid.number_of_points {
                break;
            }
            acc = next;
            row_offsets.push(acc);
        }
        let num_rows = row_offsets.len().saturating_sub(1);
        let limit = acc;

        for &r in ranges {
            if r.len == 0 {
                continue;
            }
            let mut cur = r.start;
            let end = r.start + r.len;
            let mut cur_out = out_off;
            while cur < end {
                if cur >= limit || num_rows == 0 {
                    let take = end - cur;
                    segs.push(PhysSegment {
                        phys_start: cur,
                        len: take,
                        out_offset: cur_out,
                        reverse: false,
                    });
                    cur += take;
                    cur_out += take;
                    continue;
                }
                let row = row_offsets[..num_rows]
                    .partition_point(|&off| off <= cur)
                    .saturating_sub(1);
                let row_start = row_offsets[row];
                let row_end_all = row_offsets[row + 1];
                let rlen = row_end_all - row_start;
                let row_end = row_end_all.min(end);
                let take = row_end - cur;
                if row % 2 == 1 && rlen > 1 {
                    let col = cur - row_start;
                    let col_end = col + take;
                    let phys_start = row_start + (rlen - col_end);
                    segs.push(PhysSegment {
                        phys_start,
                        len: take,
                        out_offset: cur_out,
                        reverse: true,
                    });
                } else {
                    segs.push(PhysSegment {
                        phys_start: cur,
                        len: take,
                        out_offset: cur_out,
                        reverse: false,
                    });
                }
                cur += take;
                cur_out += take;
            }
            out_off += r.len;
        }
        return segs;
    }

    let alt_active = apply_alt_scan && alt_row_scan_dims(grid).is_some();
    let rev_odd = boustrophedonic ^ alt_active;
    if !rev_odd {
        return crate::decode::jump::expand_logical_ranges(ranges, grid, false);
    }

    let dims = grid.ni.zip(grid.nj).and_then(|(ni, nj)| {
        let (rows, cols) = if grid.j_points_are_consecutive {
            (ni as usize, nj as usize)
        } else {
            (nj as usize, ni as usize)
        };
        if cols <= 1 || rows.checked_mul(cols)? > grid.number_of_points {
            None
        } else {
            Some((rows, cols))
        }
    });

    crate::decode::jump::expand_logical_ranges_for_dims(ranges, dims)
}

/// Decode logical `ranges` using a [`SecondOrderGroupIndex`] and optional bitmap + section/slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_second_order_with_bitmap<F>(
    idx: &SecondOrderGroupIndex,
    bmp_opt: Option<&BitmapRef<'_>>,
    bmp_idx_cached: Option<&BitmapJumpIndex>,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
    decode_coded: F,
) -> Result<(), DecodeError>
where
    F: FnOnce(&[RangeSpec], &mut OutputSlice<'_>) -> Result<(), DecodeError>,
{
    let n_points = grid.number_of_points;
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    if total_req == 0 {
        return Ok(());
    }

    let segs = expand_logical_ranges_with_boustro(
        ranges,
        grid,
        opts.apply_alternative_row_scan,
        idx.boustrophedonic,
    );
    decode_segs_or_phys(
        &segs,
        bmp_opt,
        bmp_idx_cached,
        n_points,
        opts,
        out,
        decode_coded,
    )
}

pub(crate) fn decode_segs_or_phys<F>(
    segs: &[PhysSegment],
    bmp_opt: Option<&BitmapRef<'_>>,
    bmp_idx_cached: Option<&BitmapJumpIndex>,
    n_points: usize,
    opts: DecodeOptions,
    out: &mut OutputSlice<'_>,
    decode_coded: F,
) -> Result<(), DecodeError>
where
    F: FnOnce(&[RangeSpec], &mut OutputSlice<'_>) -> Result<(), DecodeError>,
{
    if let Some(bmp) = bmp_opt {
        let owned_bmp;
        let bmp_idx = match bmp_idx_cached {
            Some(bi) => bi,
            None => {
                owned_bmp = BitmapJumpIndex::from_bitmap(bmp, n_points)?;
                &owned_bmp
            }
        };
        return decode_segs_with_bitmap(segs, bmp, bmp_idx, opts.missing_value, out, decode_coded);
    }

    let phys_ranges: Vec<RangeSpec> = segs
        .iter()
        .map(|s| RangeSpec {
            start: s.phys_start,
            len: s.len,
        })
        .collect();
    decode_coded(&phys_ranges, out)?;
    crate::decode::jump::apply_segment_reversals(segs, out);
    Ok(())
}

/// Non-generic GRIB1 `grid_second_order` `ByteRangeSource` dispatcher (avoids monomorphizing
/// setup per `ByteRangeSource` and bounds-checks header/delta spans before issuing reads).
#[allow(clippy::too_many_arguments)]
pub(crate) fn jump_decode_grib1_second_order_from_source(
    counter: &dyn ByteRangeSource,
    sec1: &[u8],
    sec4_off: u64,
    sec4_actual_len: usize,
    bmp: Option<BitmapRef<'_>>,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<Option<(usize, usize, &'static str)>, DecodeError> {
    let n_points = grid.number_of_points;
    let bmp_idx = match bmp.as_ref() {
        Some(b) => Some(BitmapJumpIndex::from_bitmap(b, n_points)?),
        None => None,
    };
    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
    let prefix_take = sec4_actual_len.min(26);
    let s4_prefix = counter.read_range(sec4_off, prefix_take)?;
    let Some(hdr_len) = grib1_second_order_header_bytes(&s4_prefix, n_vals)? else {
        return Ok(None);
    };
    if hdr_len > sec4_actual_len {
        return Err(DecodeError::Truncated {
            offset: sec4_actual_len,
            msg: "GRIB1 second-order descriptor header exceeds Section 4 length",
        });
    }
    let s4_hdr_full = if hdr_len <= s4_prefix.len() {
        s4_prefix
    } else {
        counter.read_range(sec4_off, hdr_len)?
    };
    let dec_scale = signed2(&sec1[26..28]) as i32;
    let bin_scale = signed2(&s4_hdr_full[4..6]) as i32;
    let ref_val = ibm_to_f64(u32_be(&s4_hdr_full[6..10]));
    let so_idx = SecondOrderGroupIndex::from_grib1(
        &s4_hdr_full,
        grid,
        bin_scale,
        dec_scale,
        ref_val,
        bmp,
        n_vals,
    )?;
    let res = decode_second_order_from_source(
        counter,
        sec4_off,
        sec4_actual_len,
        &so_idx,
        bmp.as_ref(),
        bmp_idx.as_ref(),
        grid,
        opts,
        ranges,
        out,
    )?;
    Ok(Some(res))
}

/// Non-generic GRIB2 Templates `5.50001` / `5.50002` `ByteRangeSource` dispatcher (bounds-checks
/// `ngroups <= n_vals` and `hdr_bytes <= sec7_len - 5` before issuing any payload read).
#[allow(clippy::too_many_arguments)]
pub(crate) fn jump_decode_grib2_second_order_from_source(
    counter: &dyn ByteRangeSource,
    tpl: &[u8],
    drt: u16,
    sec7_off: u64,
    sec7_len: usize,
    bmp: Option<&BitmapRef<'_>>,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(usize, usize, &'static str), DecodeError> {
    let n_points = grid.number_of_points;
    let bmp_idx = match bmp {
        Some(b) => Some(BitmapJumpIndex::from_bitmap(b, n_points)?),
        None => None,
    };
    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
    let hdr_bytes = grib2_second_order_header_bytes(tpl, drt, n_vals)?;
    let sec7_payload_len = sec7_len.saturating_sub(5);
    if hdr_bytes > sec7_payload_len {
        return Err(DecodeError::Truncated {
            offset: sec7_payload_len,
            msg: "GRIB2 second-order descriptor tables exceed Section 7 length",
        });
    }
    let sec7_hdr = if hdr_bytes == 0 {
        Vec::new()
    } else {
        counter.read_range(sec7_off + 5, hdr_bytes)?
    };
    let so_idx = SecondOrderGroupIndex::from_grib2(tpl, drt, &sec7_hdr, n_vals)?;
    decode_second_order_from_source(
        counter,
        sec7_off,
        sec7_len,
        &so_idx,
        bmp,
        bmp_idx.as_ref(),
        grid,
        opts,
        ranges,
        out,
    )
}

/// Shared [`ByteRangeSource`] partial-decode pipeline for GRIB1 `grid_second_order`
/// and GRIB2 Templates `5.50001` / `5.50002` (fetches ONLY overlapping group delta bytes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_second_order_from_source(
    counter: &dyn ByteRangeSource,
    section_base_off: u64,
    section_len: usize,
    so_idx: &SecondOrderGroupIndex,
    bmp: Option<&BitmapRef<'_>>,
    bmp_idx: Option<&BitmapJumpIndex>,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(usize, usize, &'static str), DecodeError> {
    let n_points = grid.number_of_points;
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    let so_segs = expand_logical_ranges_with_boustro(
        ranges,
        grid,
        opts.apply_alternative_row_scan,
        so_idx.boustrophedonic(),
    );
    let strategy = if bmp.is_some() {
        "bitmap_second_order_jump"
    } else {
        "second_order_jump"
    };
    if total_req == 0 {
        return Ok((so_segs.len(), 0, strategy));
    }

    let coded_ranges: Vec<RangeSpec> =
        crate::j2k::jump::map_segs_to_coded_ranges(&so_segs, bmp, bmp_idx)
            .into_iter()
            .filter(|r| r.len > 0)
            .collect();

    let planned = so_idx.plan_byte_ranges(
        &coded_ranges,
        0,
        crate::range_source::DEFAULT_SOURCE_MAX_CHUNK_BYTES,
    )?;
    let mut span_reqs = Vec::with_capacity(planned.len());
    for br in &planned {
        let end = br
            .section7_rel_offset
            .checked_add(br.byte_len)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "second-order planned byte range overflow".to_string(),
            })?;
        if end > section_len {
            return Err(DecodeError::Truncated {
                offset: section_len,
                msg: "second-order delta byte range exceeds section length",
            });
        }
        span_reqs.push((
            section_base_off + br.section7_rel_offset as u64,
            br.byte_len,
        ));
    }
    let fetched = if span_reqs.is_empty() {
        Vec::new()
    } else {
        counter.read_ranges(&span_reqs)?
    };
    let slices: Vec<(SubmessageByteRange, &[u8])> = planned
        .iter()
        .copied()
        .zip(fetched.iter().map(Vec::as_slice))
        .collect();
    let n_vals = so_idx.n_vals;
    decode_segs_or_phys(
        &so_segs,
        bmp,
        bmp_idx,
        n_points,
        opts,
        out,
        |cr, coded_out| so_idx.decode_coded_slices(&slices, n_vals, cr, coded_out),
    )?;
    Ok((so_segs.len(), planned.len(), strategy))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::compact::{decode_grib_ranges_compact, CompactDtype, CompactValues};
    use crate::decode::jump::{build_jump_plan, decode_grib_ranges, decode_ranges_batch, JumpPlan};
    use crate::decode::jump_info::jump_decode_from_source;
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::encode::{
        bundle_grib2_messages, encode_grib1_message_with_packing, encode_grib2_message,
        encode_ibm_f32, Grib1EncodeSpec, Grib1Packing, Grib2EncodeSpec, GridSpec, InputValues,
        PackingSpec,
    };
    use crate::header::GribFile;
    use gribx_registry::Registry;
    use std::sync::{Arc, OnceLock};

    struct NonContiguousSlice<'a>(&'a [u8]);

    impl ByteRangeSource for NonContiguousSlice<'_> {
        fn total_len(&self) -> Option<u64> {
            Some(self.0.len() as u64)
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
            let off = usize::try_from(offset).map_err(|_| DecodeError::Truncated {
                offset: usize::MAX,
                msg: "offset overflow",
            })?;
            let end = off.checked_add(buf.len()).ok_or(DecodeError::Truncated {
                offset: off,
                msg: "end overflow",
            })?;
            if end > self.0.len() {
                return Err(DecodeError::Truncated {
                    offset: self.0.len(),
                    msg: "truncated non-contiguous test slice",
                });
            }
            buf.copy_from_slice(&self.0[off..end]);
            Ok(())
        }
    }

    fn assert_f64_ranges_exact(sliced: &[f64], full: &[f64], ranges: &[RangeSpec]) {
        let mut cursor = 0usize;
        for r in ranges {
            for k in 0..r.len {
                let got = sliced[cursor];
                let exp = full[r.start + k];
                if exp.is_nan() {
                    assert!(got.is_nan(), "idx {}: expected NaN, got {got}", r.start + k);
                } else {
                    assert_eq!(got, exp, "mismatch at logical index {}", r.start + k);
                }
                cursor += 1;
            }
        }
        assert_eq!(cursor, sliced.len());
    }

    fn make_smooth_grid(nx: usize, ny: usize, with_nan: bool) -> Vec<f64> {
        let mut vals = Vec::with_capacity(nx * ny);
        for y in 0..ny {
            for x in 0..nx {
                let fx = x as f64 / nx as f64;
                let fy = y as f64 / ny as f64;
                let v = 250.0
                    + 35.0 * (fx * std::f64::consts::TAU).sin() * (fy * std::f64::consts::PI).cos()
                    + 8.0 * ((x as f64) * 0.17 + (y as f64) * 0.23).cos();
                if with_nan && ((x % 17 == 3 && y % 9 == 2) || (x == 0 && y == ny / 2)) {
                    vals.push(f64::NAN);
                } else {
                    vals.push((v * 100.0).round() / 100.0);
                }
            }
        }
        vals
    }

    #[test]
    fn grib2_second_order_jump_parity_and_telemetry() {
        let nx = 128usize;
        let ny = 64usize;
        let n_pts = nx * ny;
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 45.0,
                lat_last: -45.0,
                lon_first: 0.0,
                lon_last: 357.1875,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };

        let ranges = vec![
            RangeSpec { start: 0, len: 0 },
            RangeSpec { start: 0, len: 5 },
            RangeSpec {
                start: 17 * nx + 20,
                len: 75,
            },
            RangeSpec {
                start: 33 * nx + 90,
                len: 140,
            },
            RangeSpec {
                start: n_pts - 19,
                len: 19,
            },
        ];
        let total_req: usize = ranges.iter().map(|r| r.len).sum();

        for (drt, boustro, orders) in [
            (50001u16, false, [0u8, 1, 2].as_slice()),
            (50002u16, false, [0u8, 1, 2].as_slice()),
            (50002u16, true, [0u8, 1, 2].as_slice()),
        ] {
            for &order in orders {
                for with_nan in [false, true] {
                    let vals = make_smooth_grid(nx, ny, with_nan);
                    let msg = encode_grib2_message(
                        InputValues::F64(&vals),
                        &spec,
                        PackingSpec::SecondOrder {
                            bits_per_value: 14,
                            decimal_scale_factor: 2,
                            spatial_diff_order: order,
                            boustrophedonic: boustro,
                            drt,
                        },
                    )
                    .unwrap();
                    let gf = GribFile::from_bytes(msg);
                    let meta = gf.resolve_all_meta(Registry::global(), false, false);
                    let sub = &gf.submessages()[0];
                    let grid = &meta[0].grid;

                    for alt_scan in [false, true] {
                        let opts = DecodeOptions {
                            missing_value: f64::NAN,
                            apply_alternative_row_scan: alt_scan,
                        };
                        let mut full = vec![0.0_f64; n_pts];
                        decode_submessage(
                            gf.as_bytes(),
                            sub,
                            grid,
                            opts,
                            &mut OutputSlice::F64(&mut full),
                        )
                        .unwrap();

                        let plan = build_jump_plan(gf.as_bytes(), sub, grid).unwrap();
                        assert!(
                            matches!(plan, JumpPlan::SecondOrder(_)),
                            "expected JumpPlan::SecondOrder for drt={drt} order={order}"
                        );

                        let mut jumped = vec![0.0_f64; total_req];
                        decode_grib_ranges(
                            gf.as_bytes(),
                            sub,
                            grid,
                            Some(&plan),
                            opts,
                            &ranges,
                            &mut OutputSlice::F64(&mut jumped),
                        )
                        .unwrap();
                        assert_f64_ranges_exact(&jumped, &full, &ranges);

                        let compact_res = decode_grib_ranges_compact(
                            gf.as_bytes(),
                            sub,
                            grid,
                            Some(&plan),
                            opts,
                            &ranges,
                            CompactDtype::F32,
                        )
                        .unwrap();
                        let CompactValues::F32(compact_f32) = compact_res.values else {
                            panic!("expected CompactValues::F32");
                        };
                        let mut valid_idx = 0usize;
                        for exp64 in &jumped {
                            if !exp64.is_nan() {
                                assert_eq!(compact_f32[valid_idx], *exp64 as f32);
                                valid_idx += 1;
                            }
                        }
                        assert_eq!(valid_idx, compact_f32.len());

                        // ByteRangeSource partial read parity + telemetry
                        let mut src_out = vec![0.0_f64; total_req];
                        let src = NonContiguousSlice(gf.as_bytes());
                        let stats = jump_decode_from_source(
                            &src,
                            sub.msg_offset as u64,
                            sub.sub_index,
                            opts,
                            None,
                            &ranges,
                            &mut OutputSlice::F64(&mut src_out),
                        )
                        .unwrap();
                        assert_f64_ranges_exact(&src_out, &full, &ranges);
                        let exp_strategy = if with_nan {
                            "bitmap_second_order_jump"
                        } else {
                            "second_order_jump"
                        };
                        assert_eq!(stats.strategy, exp_strategy);

                        // Northern subset confirms prefix byte skip even for order > 0
                        let north_ranges = [RangeSpec {
                            start: 2 * nx,
                            len: 256,
                        }];
                        let mut north_out = vec![0.0_f64; 256];
                        let north_stats = jump_decode_from_source(
                            &src,
                            sub.msg_offset as u64,
                            sub.sub_index,
                            opts,
                            None,
                            &north_ranges,
                            &mut OutputSlice::F64(&mut north_out),
                        )
                        .unwrap();
                        assert_f64_ranges_exact(&north_out, &full, &north_ranges);
                        assert!(
                            north_stats.bytes_read < (gf.as_bytes().len() as u64) * 55 / 100,
                            "drt={drt} order={order} bitmap={with_nan}: read {} of {} bytes",
                            north_stats.bytes_read,
                            gf.as_bytes().len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn grib2_second_order_reduced_gg_and_batch_parity() {
        let pl = vec![16u16, 24, 32, 32, 24, 16];
        let n_pts: usize = pl.iter().map(|&p| p as usize).sum();
        let vals: Vec<f64> = (0..n_pts)
            .map(|i| {
                if i == 19 || i == 77 {
                    f64::NAN
                } else {
                    270.0 + 15.0 * ((i as f64) * 0.13).sin()
                }
            })
            .collect();
        let spec = Grib2EncodeSpec {
            grid: GridSpec::ReducedGg {
                n: 3,
                pl,
                lat_first: None,
                lat_last: None,
                lon_first: 0.0,
                lon_last: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let msg1 = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::SecondOrder {
                bits_per_value: 12,
                decimal_scale_factor: 1,
                spatial_diff_order: 2,
                boustrophedonic: true,
                drt: 50002,
            },
        )
        .unwrap();
        let vals2: Vec<f64> = vals
            .iter()
            .map(|&v| if v.is_nan() { v } else { v + 5.0 })
            .collect();
        let msg2 = encode_grib2_message(
            InputValues::F64(&vals2),
            &spec,
            PackingSpec::SecondOrder {
                bits_per_value: 12,
                decimal_scale_factor: 1,
                spatial_diff_order: 0,
                boustrophedonic: false,
                drt: 50001,
            },
        )
        .unwrap();

        let bundled = bundle_grib2_messages(&[msg1, msg2]).unwrap();
        let gf = GribFile::from_bytes(bundled);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let ranges = [
            RangeSpec { start: 14, len: 29 },
            RangeSpec { start: 85, len: 31 },
        ];
        let total_req = 60usize;
        let opts = DecodeOptions::default();

        let mut full1 = vec![0.0_f64; n_pts];
        let mut full2 = vec![0.0_f64; n_pts];
        decode_submessage(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            opts,
            &mut OutputSlice::F64(&mut full1),
        )
        .unwrap();
        decode_submessage(
            gf.as_bytes(),
            &gf.submessages()[1],
            &meta[1].grid,
            opts,
            &mut OutputSlice::F64(&mut full2),
        )
        .unwrap();

        let plans: Vec<OnceLock<Arc<JumpPlan>>> = vec![OnceLock::new(), OnceLock::new()];
        let mut batch_flat = vec![0.0_f64; 2 * total_req];
        decode_ranges_batch(
            &gf,
            &meta,
            None,
            &plans,
            &[0, 1],
            total_req,
            opts,
            &ranges,
            None,
            total_req,
            &mut OutputSlice::F64(&mut batch_flat),
        )
        .unwrap();
        assert_f64_ranges_exact(&batch_flat[..total_req], &full1, &ranges);
        assert_f64_ranges_exact(&batch_flat[total_req..], &full2, &ranges);
    }

    fn write_bits_msb(
        dst: &mut Vec<u8>,
        acc: &mut u64,
        nbits_in_acc: &mut u8,
        val: u64,
        nbits: usize,
    ) {
        for shift in (0..nbits).rev() {
            *acc = (*acc << 1) | ((val >> shift) & 1);
            *nbits_in_acc += 1;
            if *nbits_in_acc == 8 {
                dst.push(*acc as u8);
                *acc = 0;
                *nbits_in_acc = 0;
            }
        }
    }

    fn flush_bits_msb(dst: &mut Vec<u8>, acc: &mut u64, nbits_in_acc: &mut u8) {
        if *nbits_in_acc > 0 {
            dst.push((*acc << (8 - *nbits_in_acc)) as u8);
            *acc = 0;
            *nbits_in_acc = 0;
        }
    }

    fn build_synthetic_grib1_variant_sec4(
        base_grib1: &[u8],
        width_fov: u8,
        variant_flag_byte13: u8,
        num_groups: u16,
        num_second_order: u16,
        sec4_after_21: &[u8],
    ) -> Vec<u8> {
        let gf = GribFile::from_bytes(base_grib1.to_vec());
        let sub = &gf.submessages()[0];
        let s4 = sub.sections[4].unwrap();
        let mut out = Vec::new();
        out.extend_from_slice(&base_grib1[..s4.offset]);
        let mut new_s4 = Vec::with_capacity(21 + sec4_after_21.len() + 1);
        new_s4.extend_from_slice(&[0u8; 3]); // len placeholder
        new_s4.push(0x50); // grid-point (0x00) | complex/second-order (0x40) | extra flags (0x10)
        new_s4.extend_from_slice(&0i16.to_be_bytes()); // bin scale = 0
        new_s4.extend_from_slice(&encode_ibm_f32(0.0)); // ref = 0.0
        new_s4.push(width_fov); // octet 11 (sec4[10]) = widthOfFirstOrderValues
        new_s4.extend_from_slice(&21u16.to_be_bytes()); // N1 (octets 12..13)
        new_s4.push(variant_flag_byte13); // octet 14 (sec4[13]) = extendedFlags
        new_s4.extend_from_slice(&21u16.to_be_bytes()); // N2 (octets 15..16)
        new_s4.extend_from_slice(&num_groups.to_be_bytes()); // P1 (octets 17..18) = num_groups
        new_s4.extend_from_slice(&num_second_order.to_be_bytes()); // P2 (octets 19..20) = num_second_order
        new_s4.push(0); // octet 21 (sec4[20]) = extra_values
        new_s4.extend_from_slice(sec4_after_21);
        if new_s4.len() % 2 == 1 {
            new_s4.push(0);
        }
        let s4_len = new_s4.len();
        new_s4[0] = ((s4_len >> 16) & 0xff) as u8;
        new_s4[1] = ((s4_len >> 8) & 0xff) as u8;
        new_s4[2] = (s4_len & 0xff) as u8;
        out.extend_from_slice(&new_s4);
        out.extend_from_slice(b"7777");
        let total = out.len();
        out[4] = ((total >> 16) & 0xff) as u8;
        out[5] = ((total >> 8) & 0xff) as u8;
        out[6] = (total & 0xff) as u8;
        out
    }

    fn verify_grib1_second_order_msg(
        msg: Vec<u8>,
        n_pts: usize,
        ranges: &[RangeSpec],
        total_req: usize,
        opts: DecodeOptions,
        label: &str,
    ) {
        let gf = GribFile::from_bytes(msg);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let sub = &gf.submessages()[0];
        let grid = &meta[0].grid;
        let mut full = vec![0.0_f64; n_pts];
        decode_submessage(
            gf.as_bytes(),
            sub,
            grid,
            opts,
            &mut OutputSlice::F64(&mut full),
        )
        .unwrap();

        let plan = build_jump_plan(gf.as_bytes(), sub, grid).unwrap();
        assert!(
            matches!(plan, JumpPlan::SecondOrder(_)),
            "{label}: expected JumpPlan::SecondOrder"
        );
        let mut got = vec![0.0_f64; total_req];
        decode_grib_ranges(
            gf.as_bytes(),
            sub,
            grid,
            Some(&plan),
            opts,
            ranges,
            &mut OutputSlice::F64(&mut got),
        )
        .unwrap();
        assert_f64_ranges_exact(&got, &full, ranges);

        let src = NonContiguousSlice(gf.as_bytes());
        let mut src_out = vec![0.0_f64; total_req];
        let stats = jump_decode_from_source(
            &src,
            sub.msg_offset as u64,
            sub.sub_index,
            opts,
            None,
            ranges,
            &mut OutputSlice::F64(&mut src_out),
        )
        .unwrap();
        assert_f64_ranges_exact(&src_out, &full, ranges);
        assert_eq!(stats.strategy, "second_order_jump", "{label}");
    }

    #[test]
    fn grib1_second_order_variants_jump_parity() {
        let nx = 16usize;
        let ny = 12usize;
        let n_pts = nx * ny;
        let spec = Grib1EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 20.0,
                lat_last: -20.0,
                lon_first: 0.0,
                lon_last: 30.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib1EncodeSpec::default()
        };

        let ranges = [
            RangeSpec { start: 0, len: 7 },
            RangeSpec {
                start: 3 * nx + 5,
                len: 29,
            },
            RangeSpec {
                start: n_pts - 15,
                len: 15,
            },
        ];
        let total_req = 51usize;
        let opts = DecodeOptions::default();

        // 1. general_ext via encoder (both SPD orders & boustrophedonic)
        let vals = make_smooth_grid(nx, ny, false);
        for (order, boustro) in [(0u8, false), (1, false), (2, true)] {
            let msg = encode_grib1_message_with_packing(
                InputValues::F64(&vals),
                &spec,
                Grib1Packing::SecondOrder {
                    spatial_diff_order: order,
                    boustrophedonic: boustro,
                },
                12,
                1,
            )
            .unwrap();
            verify_grib1_second_order_msg(msg, n_pts, &ranges, total_req, opts, "general_ext");
        }

        // Baseline GRIB1 message for synthesizing the 3 legacy GRIB1 second-order variants
        let base = encode_grib1_message_with_packing(
            InputValues::F64(&vals),
            &spec,
            Grib1Packing::Simple,
            12,
            0,
        )
        .unwrap();

        let grp_lens = [16usize, 48, 32, 32, 16, 48];
        let fovs = [10u64, 50, 20, 100, 30, 80];
        let gws = [4u8, 6, 5, 3, 7, 4];

        // 2. general_grib1 (sec_bmp = 0x20, diff_width = 0x10 -> byte13 = 0x30)
        {
            let mut sec_bmp = vec![0u8; n_pts];
            let mut pos = 0usize;
            for &gl in &grp_lens {
                sec_bmp[pos] = 1;
                pos += gl;
            }
            let width_fov = 8u8;
            let mut body = Vec::new();
            body.extend_from_slice(&gws);
            let mut acc = 0u64;
            let mut nb = 0u8;
            for &b in &sec_bmp {
                write_bits_msb(&mut body, &mut acc, &mut nb, b as u64, 1);
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            for &f in &fovs {
                write_bits_msb(&mut body, &mut acc, &mut nb, f, width_fov as usize);
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            for (gi, &gl) in grp_lens.iter().enumerate() {
                for k in 0..gl {
                    let v = (k as u64) & ((1u64 << gws[gi]) - 1);
                    write_bits_msb(&mut body, &mut acc, &mut nb, v, gws[gi] as usize);
                }
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            let msg = build_synthetic_grib1_variant_sec4(
                &base,
                width_fov,
                0x30,
                grp_lens.len() as u16,
                n_pts as u16,
                &body,
            );
            verify_grib1_second_order_msg(msg, n_pts, &ranges, total_req, opts, "general_grib1");
        }

        // 3. constant_width (sec_bmp = 0x20, diff_width = 0x00 -> byte13 = 0x20)
        {
            let mut sec_bmp = vec![0u8; n_pts];
            let mut pos = 0usize;
            for &gl in &grp_lens {
                sec_bmp[pos] = 1;
                pos += gl;
            }
            let width_fov = 8u8;
            let const_gw = 5u8;
            let mut body = vec![const_gw];
            let mut acc = 0u64;
            let mut nb = 0u8;
            for &b in &sec_bmp {
                write_bits_msb(&mut body, &mut acc, &mut nb, b as u64, 1);
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            for &f in &fovs {
                write_bits_msb(&mut body, &mut acc, &mut nb, f, width_fov as usize);
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            for k in 0..n_pts {
                write_bits_msb(
                    &mut body,
                    &mut acc,
                    &mut nb,
                    (k as u64) & 31,
                    const_gw as usize,
                );
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            let msg = build_synthetic_grib1_variant_sec4(
                &base,
                width_fov,
                0x20,
                grp_lens.len() as u16,
                n_pts as u16,
                &body,
            );
            verify_grib1_second_order_msg(msg, n_pts, &ranges, total_req, opts, "constant_width");
        }

        // 4. row_by_row (sec_bmp = 0x00, diff_width = 0x10 -> byte13 = 0x10)
        {
            let row_gws: Vec<u8> = (0..ny).map(|r| 3 + ((r % 5) as u8)).collect();
            let row_fovs: Vec<u64> = (0..ny).map(|r| 10 + (r as u64) * 7).collect();
            let width_fov = 8u8;
            let mut body = Vec::new();
            body.extend_from_slice(&row_gws);
            let mut acc = 0u64;
            let mut nb = 0u8;
            for &f in &row_fovs {
                write_bits_msb(&mut body, &mut acc, &mut nb, f, width_fov as usize);
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            for (r, &gw) in row_gws.iter().enumerate() {
                for c in 0..nx {
                    let v = ((r * 3 + c) as u64) & ((1u64 << gw) - 1);
                    write_bits_msb(&mut body, &mut acc, &mut nb, v, gw as usize);
                }
            }
            flush_bits_msb(&mut body, &mut acc, &mut nb);
            let msg = build_synthetic_grib1_variant_sec4(
                &base,
                width_fov,
                0x10,
                ny as u16,
                n_pts as u16,
                &body,
            );
            verify_grib1_second_order_msg(msg, n_pts, &ranges, total_req, opts, "row_by_row");
        }
    }

    #[test]
    fn second_order_bounds_and_grib1_edge_parity() {
        let nx = 8usize;
        let ny = 4usize;
        let spec2 = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: nx as u32,
                nj: ny as u32,
                lat_first: 10.0,
                lat_last: -10.0,
                lon_first: 0.0,
                lon_last: 14.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let vals = make_smooth_grid(nx, ny, false);
        let good_msg = encode_grib2_message(
            InputValues::F64(&vals),
            &spec2,
            PackingSpec::SecondOrder {
                bits_per_value: 12,
                decimal_scale_factor: 1,
                spatial_diff_order: 0,
                boustrophedonic: false,
                drt: 50001,
            },
        )
        .unwrap();
        let gf0 = GribFile::from_bytes(good_msg.clone());
        let s5_off = gf0.submessages()[0].sections[5].unwrap().offset;
        let s7_off = gf0.submessages()[0].sections[7].unwrap().offset;

        // 1) Crafted GRIB2 5.50001 with ngroups > n_vals is rejected before allocating/reading.
        let mut bad_ng = good_msg.clone();
        bad_ng[s5_off + 21..s5_off + 25].copy_from_slice(&1_000_000u32.to_be_bytes());
        let mut out = vec![0.0_f64; 4];
        let err = jump_decode_from_source(
            &NonContiguousSlice(&bad_ng),
            0,
            0,
            DecodeOptions::default(),
            None,
            &[RangeSpec { start: 0, len: 4 }],
            &mut OutputSlice::F64(&mut out),
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));

        // 2) Truncated Section 7 payload followed by an adjacent message must return Truncated
        //    instead of reading past Section 7 into the trailing message.
        let mut trunc_s7 = Vec::new();
        trunc_s7.extend_from_slice(&good_msg[..s7_off]);
        trunc_s7.extend_from_slice(&6u32.to_be_bytes()); // Section 7 len = 6 (only 1 byte payload)
        trunc_s7.push(7);
        trunc_s7.push(0);
        trunc_s7.extend_from_slice(b"7777");
        let trunc_len = trunc_s7.len() as u64;
        trunc_s7[8..16].copy_from_slice(&trunc_len.to_be_bytes());
        let mut two_msgs = trunc_s7;
        two_msgs.extend_from_slice(&good_msg);
        let err2 = jump_decode_from_source(
            &NonContiguousSlice(&two_msgs),
            0,
            0,
            DecodeOptions::default(),
            None,
            &[RangeSpec { start: 0, len: 4 }],
            &mut OutputSlice::F64(&mut out),
        )
        .unwrap_err();
        assert!(matches!(err2, DecodeError::Truncated { .. }));

        // 3) GRIB1 general_ext num_groups==0 with order_of_spd==n_vals matches decode_submessage,
        //    and order_of_spd < n_vals returns Err(InvalidData).
        let spec1_small = Grib1EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 2,
                nj: 1,
                lat_first: 0.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 1.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib1EncodeSpec::default()
        };
        let base_small = encode_grib1_message_with_packing(
            InputValues::F64(&[10.0, 20.0]),
            &spec1_small,
            Grib1Packing::Simple,
            8,
            0,
        )
        .unwrap();
        // general_ext (0x08) | SPD2 (0x02) -> byte13 = 0x0A, num_groups=0, width_of_spd=8, spd=[10, 20], bias=0
        let mut ge_body = vec![0u8, 0, 0, 0, 8, 10, 20, 0];
        let msg_ge_spd2 = build_synthetic_grib1_variant_sec4(&base_small, 0, 0x0A, 0, 2, &ge_body);
        verify_grib1_second_order_msg(
            msg_ge_spd2,
            2,
            &[RangeSpec { start: 0, len: 2 }],
            2,
            DecodeOptions::default(),
            "general_ext_ng0_spd2",
        );

        // Same with SPD1 (order=1 < n_vals=2) must fail identically to decode_submessage.
        ge_body.clear();
        ge_body.extend_from_slice(&[0u8, 0, 0, 0, 8, 10, 0]);
        let msg_ge_spd1 = build_synthetic_grib1_variant_sec4(&base_small, 0, 0x09, 0, 2, &ge_body);
        let gf_bad = GribFile::from_bytes(msg_ge_spd1);
        let meta_bad = gf_bad.resolve_all_meta(Registry::global(), false, false);
        let mut full_bad = vec![0.0_f64; 2];
        assert!(decode_submessage(
            gf_bad.as_bytes(),
            &gf_bad.submessages()[0],
            &meta_bad[0].grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut full_bad),
        )
        .is_err());
        assert!(matches!(
            build_jump_plan(
                gf_bad.as_bytes(),
                &gf_bad.submessages()[0],
                &meta_bad[0].grid
            ),
            Err(DecodeError::InvalidData { .. })
        ));

        // 4) GRIB1 general_grib1 & constant_width with num_second_order < n_vals return Err(InvalidData).
        for flag in [0x30u8, 0x20u8] {
            let msg_short =
                build_synthetic_grib1_variant_sec4(&base_small, 8, flag, 1, 1, &[4, 0x80, 10, 0]);
            let gf_s = GribFile::from_bytes(msg_short);
            let meta_s = gf_s.resolve_all_meta(Registry::global(), false, false);
            assert!(matches!(
                build_jump_plan(gf_s.as_bytes(), &gf_s.submessages()[0], &meta_s[0].grid),
                Err(DecodeError::InvalidData { .. })
            ));
        }
    }

    #[test]
    fn grib1_second_order_wide_63bit_full_and_partial_parity() {
        let spec1 = Grib1EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 4,
                nj: 1,
                lat_first: 0.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 3.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib1EncodeSpec::default()
        };
        let base = encode_grib1_message_with_packing(
            InputValues::F64(&[0.0, 1.0, 2.0, 3.0]),
            &spec1,
            Grib1Packing::Simple,
            8,
            0,
        )
        .unwrap();

        // Craft GRIB1 general_ext (flag 0x08) with 63-bit first-order value and 63-bit group width:
        // fov = 1 << 62, deltas = [0, 1 << 62, (1 << 62) + 7, (1 << 63) - 1]
        // fov + delta exceeds i64::MAX on elements 1..4 -> requires i128 wide path.
        let fov_u64: u64 = 1u64 << 62;
        let deltas: [u64; 4] = [0, 1u64 << 62, (1u64 << 62) + 7, (1u64 << 63) - 1];
        let mut body = Vec::new();
        body.push(8); // width_of_widths = 8
        body.push(8); // width_of_lengths = 8
        body.push(0); // reserved
        body.push(0); // reserved
        body.push(63); // gw[0] = 63
        body.push(4); // gl[0] = 4

        let mut fov_bw = crate::encode::BitWriter::new();
        fov_bw.write_bits(fov_u64, 63);
        body.extend_from_slice(&fov_bw.finish());

        let mut val_bw = crate::encode::BitWriter::new();
        for &d in &deltas {
            val_bw.write_bits(d, 63);
        }
        body.extend_from_slice(&val_bw.finish());

        let msg = build_synthetic_grib1_variant_sec4(&base, 63, 0x08, 1, 4, &body);
        let gf = GribFile::from_bytes(msg.clone());
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let sub = &gf.submessages()[0];
        let grid = &meta[0].grid;

        let mut full = vec![0.0_f64; 4];
        decode_submessage(
            gf.as_bytes(),
            sub,
            grid,
            DecodeOptions::default(),
            &mut OutputSlice::F64(&mut full),
        )
        .unwrap();

        for (i, &d) in deltas.iter().enumerate() {
            let expected = (fov_u64 as i128 + d as i128) as f64;
            assert!(
                full[i] > 0.0 && (full[i] - expected).abs() <= 1.0,
                "idx={i}: got {} expected {expected}",
                full[i]
            );
        }

        verify_grib1_second_order_msg(
            msg,
            4,
            &[RangeSpec { start: 1, len: 3 }],
            3,
            DecodeOptions::default(),
            "grib1_wide_63bit",
        );
    }
}
