//! GribJump pure-Rust sub-message partial decoding and HTTP byte-range planning.
//!
//! Provides:
//! - [`BitmapJumpIndex`]: 64-bit word prefix-popcount index for O(1) `rank(idx)`.
//! - [`CcsdsRsiIndex`]: bit-accurate CCSDS 121.0-B-3 RSI jump table and partial
//!   `rust_aec` decoder for GRIB2 Template `5.42`.
//! - [`ComplexGroupIndex`] & [`decode_complex_ranges`]: prefix-sum group skipping
//!   for GRIB2 Template `5.2` and zero-full-grid-allocation streaming for `5.3`
//!   (spatial differencing order 1 & 2).
//! - [`JumpPlan`], [`build_jump_plan`], and [`decode_grib_ranges`]: unified
//!   `alternativeRowScanning`-aware partial decoder across GRIB1/GRIB2 packings.
//! - [`plan_submessage_byte_ranges`] & [`decode_submessage_sliced_payload`]:
//!   coalesced Section 7 / BDS byte-range planning and sliced decoding for
//!   fixed-width Simple (`5.0` / GRIB1) and IEEE (`5.4` / GRIB1) fields without bitmaps.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, f64_be, ibm_to_f64, read_bits_unchecked, signed2, u16_be,
    u32_be, BitReader, OutputSlice, OutputSliceElement,
};
use crate::decode::grib2::{
    advance_complex_vcount, compute_complex_group_len, compute_complex_header_layout,
};
use crate::decode::scanning::{
    alt_row_scan_dims, grib1_bitmap, grib2_bitmap, scale_sample, BitmapRef, FloatSlot,
};
use crate::decode::second_order::{decode_second_order_with_bitmap, SecondOrderGroupIndex};
use crate::decode::{decode_submessage, decoded_value_count, DecodeOptions};
use crate::encode::{
    CCSDS_FLAG_DATA_PREPROCESS, CCSDS_FLAG_DATA_SIGNED, CCSDS_FLAG_PAD_RSI, CCSDS_FLAG_RESTRICTED,
};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::{GribFile, SubmessageMeta, SubmessageRef};
use crate::j2k::J2kJumpIndex;
use crate::remote_index::{coalesce_byte_ranges, ByteSpan};

/// Requested contiguous logical grid-point range `[start .. start + len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeSpec {
    pub start: usize,
    pub len: usize,
}

/// Coalesced byte span within GRIB2 Section 7 (or GRIB1 Section 4 BDS) covering
/// `[start_point .. start_point + point_count)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubmessageByteRange {
    pub section7_rel_offset: usize,
    pub byte_len: usize,
    pub start_point: usize,
    pub point_count: usize,
}

/// Coalesce raw `(section_rel_offset, byte_len, start_point, point_count)` spans into
/// [`SubmessageByteRange`] chunks, tracking the enclosing point range for each chunk.
pub(crate) fn coalesce_submessage_byte_ranges(
    raw_spans: &[(usize, usize, usize, usize)],
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
) -> Vec<SubmessageByteRange> {
    if raw_spans.is_empty() {
        return Vec::new();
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
    out
}

/// Prefix-popcount index over 64-bit words of a GRIB1/GRIB2 bitmap for O(1) `rank(idx)`.
#[derive(Debug, Clone)]
pub struct BitmapJumpIndex {
    block_prefix: Vec<u32>,
    total_valid: usize,
}

impl BitmapJumpIndex {
    /// Build a 64-bit word prefix popcount index from `bmp` covering `n_points`.
    pub fn from_bitmap(bmp: &BitmapRef<'_>, n_points: usize) -> Result<Self, DecodeError> {
        let need_bytes = n_points.div_ceil(8);
        if bmp.bytes.len() < need_bytes {
            return Err(DecodeError::Truncated {
                offset: bmp.bytes.len(),
                msg: "bitmap section shorter than numberOfPoints",
            });
        }
        let num_words = n_points.div_ceil(64);
        let mut block_prefix = Vec::with_capacity(num_words + 1);
        block_prefix.push(0);
        let mut total = 0usize;

        for w in 0..num_words {
            let word = read_bitmap_word_msb(bmp.bytes, w);
            let valid_bits = (n_points - w * 64).min(64);
            let masked = if valid_bits == 64 {
                word
            } else {
                word & (!0u64 << (64 - valid_bits))
            };
            total += masked.count_ones() as usize;
            let total_u32 = u32::try_from(total).map_err(|_| DecodeError::InvalidData {
                msg: "bitmap valid point count exceeds u32::MAX".to_string(),
            })?;
            block_prefix.push(total_u32);
        }

        Ok(Self {
            block_prefix,
            total_valid: total,
        })
    }

    /// Total number of valid (non-masked) points in the indexed bitmap.
    #[inline]
    pub fn total_valid(&self) -> usize {
        self.total_valid
    }

    /// Number of valid points strictly before `idx` (`0..idx`) in O(1) time.
    #[inline]
    pub fn rank(&self, bmp: &BitmapRef<'_>, idx: usize) -> usize {
        let w = idx >> 6;
        if w + 1 >= self.block_prefix.len() {
            return self.total_valid;
        }
        let base = self.block_prefix[w] as usize;
        let rem = idx & 63;
        if rem == 0 {
            return base;
        }
        let word = read_bitmap_word_msb(bmp.bytes, w);
        let mask = !0u64 << (64 - rem);
        base + (word & mask).count_ones() as usize
    }
}

#[inline]
fn read_bitmap_word_msb(bytes: &[u8], word_idx: usize) -> u64 {
    let byte_start = word_idx * 8;
    if byte_start + 8 <= bytes.len() {
        return u64::from_be_bytes([
            bytes[byte_start],
            bytes[byte_start + 1],
            bytes[byte_start + 2],
            bytes[byte_start + 3],
            bytes[byte_start + 4],
            bytes[byte_start + 5],
            bytes[byte_start + 6],
            bytes[byte_start + 7],
        ]);
    }
    let mut buf = [0u8; 8];
    let avail = bytes.len().saturating_sub(byte_start);
    if avail > 0 {
        buf[..avail].copy_from_slice(&bytes[byte_start..byte_start + avail]);
    }
    u64::from_be_bytes(buf)
}

/// Fast MSB-first bit scanner for CCSDS 121.0-B-3 RSI boundary indexing.
struct ScanBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> ScanBits<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    #[inline]
    fn align_to_byte(&mut self) {
        self.bit_pos = (self.bit_pos + 7) & !7;
    }

    #[inline]
    fn skip(&mut self, nbits: usize) -> Result<(), DecodeError> {
        let end = self
            .bit_pos
            .checked_add(nbits)
            .ok_or(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "CCSDS bitstream offset overflow",
            })?;
        if end > self.total_bits {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF skipping CCSDS bits",
            });
        }
        self.bit_pos = end;
        Ok(())
    }

    #[inline]
    fn read_u32(&mut self, nbits: usize) -> Result<u32, DecodeError> {
        if nbits == 0 {
            return Ok(0);
        }
        let end = self.bit_pos + nbits;
        if end > self.total_bits {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF in CCSDS bit stream",
            });
        }
        let val = read_bits_unchecked(self.data, self.bit_pos, nbits) as u32;
        self.bit_pos = end;
        Ok(val)
    }

    #[inline]
    fn read_unary(&mut self) -> Result<u32, DecodeError> {
        let mut byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return Err(DecodeError::Truncated {
                offset: byte_idx,
                msg: "unexpected EOF reading CCSDS unary code",
            });
        }
        let bit_in_byte = self.bit_pos & 7;
        let rem_byte = self.data[byte_idx] << bit_in_byte;
        if rem_byte != 0 {
            let lz = rem_byte.leading_zeros() as usize;
            self.bit_pos += lz + 1;
            return Ok(lz as u32);
        }

        let mut count = 8 - bit_in_byte;
        byte_idx += 1;
        while byte_idx < self.data.len() {
            let b = self.data[byte_idx];
            if b != 0 {
                let lz = b.leading_zeros() as usize;
                count += lz;
                if count > 1_000_000 {
                    return Err(DecodeError::InvalidData {
                        msg: "CCSDS unary run too long".to_string(),
                    });
                }
                self.bit_pos = byte_idx * 8 + lz + 1;
                return Ok(count as u32);
            }
            count += 8;
            if count > 1_000_000 {
                return Err(DecodeError::InvalidData {
                    msg: "CCSDS unary run too long".to_string(),
                });
            }
            byte_idx += 1;
        }

        Err(DecodeError::Truncated {
            offset: self.data.len(),
            msg: "unexpected EOF reading CCSDS unary code",
        })
    }

    #[inline]
    fn skip_unary_n(&mut self, n: usize) -> Result<(), DecodeError> {
        if n == 0 {
            return Ok(());
        }
        let mut rem = n;
        let mut zero_run = 0usize;

        let bit_in_byte = self.bit_pos & 7;
        if bit_in_byte != 0 {
            let byte_idx = self.bit_pos >> 3;
            if byte_idx >= self.data.len() {
                return Err(DecodeError::Truncated {
                    offset: byte_idx,
                    msg: "unexpected EOF reading CCSDS unary code",
                });
            }
            let mut b = self.data[byte_idx] << bit_in_byte;
            let avail = 8 - bit_in_byte;
            let ones = b.count_ones() as usize;
            if ones >= rem {
                let mut last_lz = 0usize;
                for _ in 0..rem {
                    let lz = b.leading_zeros() as usize;
                    last_lz = lz;
                    b ^= 1u8 << (7 - lz);
                }
                self.bit_pos += last_lz + 1;
                return Ok(());
            }
            zero_run = if ones == 0 {
                avail
            } else {
                (b >> bit_in_byte).trailing_zeros() as usize
            };
            rem -= ones;
            self.bit_pos = (byte_idx + 1) * 8;
        }

        let mut byte_idx = self.bit_pos >> 3;
        while rem > 0 && byte_idx + 8 <= self.data.len() {
            let word = u64::from_be_bytes([
                self.data[byte_idx],
                self.data[byte_idx + 1],
                self.data[byte_idx + 2],
                self.data[byte_idx + 3],
                self.data[byte_idx + 4],
                self.data[byte_idx + 5],
                self.data[byte_idx + 6],
                self.data[byte_idx + 7],
            ]);
            if word == 0 {
                zero_run += 64;
                if zero_run > 1_000_000 {
                    return Err(DecodeError::InvalidData {
                        msg: "CCSDS unary run too long".to_string(),
                    });
                }
                byte_idx += 8;
                continue;
            }
            let first_lz = word.leading_zeros() as usize;
            if zero_run + first_lz > 1_000_000 {
                return Err(DecodeError::InvalidData {
                    msg: "CCSDS unary run too long".to_string(),
                });
            }
            let ones = word.count_ones() as usize;
            if ones >= rem {
                let mut w = word;
                let mut last_lz = first_lz;
                for _ in 0..rem {
                    let lz = w.leading_zeros() as usize;
                    last_lz = lz;
                    w ^= 1u64 << (63 - lz);
                }
                self.bit_pos = byte_idx * 8 + last_lz + 1;
                return Ok(());
            }
            rem -= ones;
            zero_run = word.trailing_zeros() as usize;
            byte_idx += 8;
        }

        self.bit_pos = byte_idx * 8;
        while rem > 0 {
            let q = self.read_unary()? as usize;
            if zero_run + q > 1_000_000 {
                return Err(DecodeError::InvalidData {
                    msg: "CCSDS unary run too long".to_string(),
                });
            }
            zero_run = 0;
            rem -= 1;
        }
        Ok(())
    }
}

/// Bit-accurate Reference Sample Interval (RSI) jump table for GRIB2 Template `5.42` (CCSDS/AEC).
#[derive(Debug, Clone)]
pub struct CcsdsRsiIndex {
    pub flags: u8,
    pub bpv: u8,
    pub block_size: u16,
    pub rsi: u16,
    pub block_samples: usize,
    pub rsi_samples: usize,
    pub rsi_bit_offsets: Vec<u64>,
    pub ref_val: f64,
    pub bin_scale: f64,
    pub dec_scale: f64,
    pub bitmap: Option<BitmapJumpIndex>,
}

impl CcsdsRsiIndex {
    /// Scan CCSDS 121.0-B-3 block boundaries bit-accurately and record exact RSI bit offsets.
    pub fn build(tpl: &[u8], payload: &[u8], n_vals: usize) -> Result<Self, DecodeError> {
        if tpl.len() < 14 {
            return Err(DecodeError::Truncated {
                offset: tpl.len(),
                msg: "GRIB2 Template 5.42 shorter than 14 bytes",
            });
        }
        let ref_val = f32_be(&tpl[0..4]) as f64;
        let bin_scale = codes_pow2(signed2(&tpl[4..6]) as i32);
        let dec_scale = codes_pow10(-(signed2(&tpl[6..8]) as i32) as i64);
        let bpv = tpl[8];
        let flags = tpl[10];
        let block_size = tpl[11] as u16;
        let rsi = u16_be(&tpl[12..14]);

        let block_samples = block_size as usize;
        let rsi_samples = block_samples.saturating_mul(rsi as usize);

        if bpv == 0 || n_vals == 0 || payload.is_empty() {
            return Ok(Self {
                flags,
                bpv,
                block_size,
                rsi,
                block_samples,
                rsi_samples,
                rsi_bit_offsets: Vec::new(),
                ref_val,
                bin_scale,
                dec_scale,
                bitmap: None,
            });
        }

        if !(1..=32).contains(&bpv) {
            return Err(DecodeError::InvalidData {
                msg: format!("invalid CCSDS bitsPerValue {bpv}"),
            });
        }
        if !matches!(block_size, 8 | 16 | 32 | 64) {
            return Err(DecodeError::InvalidData {
                msg: format!("invalid CCSDS block_size {block_size}"),
            });
        }
        if rsi == 0 {
            return Err(DecodeError::InvalidData {
                msg: "invalid CCSDS rsi 0".to_string(),
            });
        }

        let preprocess = (flags & CCSDS_FLAG_DATA_PREPROCESS) != 0;
        let restricted = (flags & CCSDS_FLAG_RESTRICTED) != 0;
        let pad_rsi = (flags & CCSDS_FLAG_PAD_RSI) != 0;

        let mut id_len = if bpv > 16 {
            5usize
        } else if bpv > 8 {
            4usize
        } else {
            3usize
        };
        if restricted && bpv <= 4 {
            id_len = if bpv <= 2 { 1 } else { 2 };
        }
        let max_id = (1u32 << id_len) - 1;

        let bs = block_samples;
        let rsi_u = rsi as usize;
        let num_rsis = n_vals.div_ceil(rsi_samples);
        let mut rsi_bit_offsets = Vec::with_capacity(num_rsis);
        rsi_bit_offsets.push(0u64);

        if num_rsis <= 1 {
            return Ok(Self {
                flags,
                bpv,
                block_size,
                rsi,
                block_samples,
                rsi_samples,
                rsi_bit_offsets,
                ref_val,
                bin_scale,
                dec_scale,
                bitmap: None,
            });
        }

        let mut r = ScanBits::new(payload);
        let mut samples_done = 0usize;
        let mut block_in_rsi = 0usize;

        while samples_done < n_vals && rsi_bit_offsets.len() < num_rsis {
            let at_rsi_start = preprocess && block_in_rsi == 0;
            let id = r.read_u32(id_len)?;

            if id == 0 {
                let selector = r.read_u32(1)? != 0;
                if at_rsi_start {
                    r.skip(bpv as usize)?;
                }

                if !selector {
                    let fs = r.read_unary()?;
                    let mut z_blocks = (fs + 1) as usize;
                    const ROS: usize = 5;
                    if z_blocks == ROS {
                        let fill1 = rsi_u.saturating_sub(block_in_rsi);
                        let fill2 = 64usize.saturating_sub(block_in_rsi % 64);
                        z_blocks = fill1.min(fill2);
                        if z_blocks == 0 {
                            return Err(DecodeError::InvalidData {
                                msg: "CCSDS zero-block ROS resolved to 0 blocks".to_string(),
                            });
                        }
                    } else if z_blocks > ROS {
                        z_blocks -= 1;
                    }
                    samples_done = samples_done.saturating_add(z_blocks.saturating_mul(bs));
                    block_in_rsi = block_in_rsi.saturating_add(z_blocks);
                    if block_in_rsi >= rsi_u {
                        block_in_rsi %= rsi_u;
                        if pad_rsi {
                            r.align_to_byte();
                        }
                    }
                    record_rsi_boundaries(
                        &mut rsi_bit_offsets,
                        samples_done,
                        rsi_samples,
                        num_rsis,
                        r.bit_pos as u64,
                        block_in_rsi == 0 || !pad_rsi,
                    );
                    continue;
                }

                // Second Extension
                let mut rem = if at_rsi_start { bs - 1 } else { bs };
                if at_rsi_start {
                    let m = r.read_unary()?;
                    if m > 90 {
                        return Err(DecodeError::InvalidData {
                            msg: "CCSDS Second Extension unary symbol > 90".to_string(),
                        });
                    }
                    rem = rem.saturating_sub(1);
                }
                while rem > 0 {
                    let m = r.read_unary()?;
                    if m > 90 {
                        return Err(DecodeError::InvalidData {
                            msg: "CCSDS Second Extension unary symbol > 90".to_string(),
                        });
                    }
                    rem = rem.saturating_sub(2);
                }
            } else if id == max_id {
                // Uncompressed block (1 ref + (bs - 1) raw == bs * bpv bits)
                r.skip(bs * (bpv as usize))?;
            } else {
                // Rice split block
                let k = (id - 1) as usize;
                if at_rsi_start {
                    r.skip(bpv as usize)?;
                }
                let n = if at_rsi_start { bs - 1 } else { bs };
                r.skip_unary_n(n)?;
                if k > 0 {
                    r.skip(n * k)?;
                }
            }

            samples_done = samples_done.saturating_add(bs);
            block_in_rsi = block_in_rsi.saturating_add(1);
            if block_in_rsi >= rsi_u {
                block_in_rsi = 0;
                if pad_rsi {
                    r.align_to_byte();
                }
            }
            record_rsi_boundaries(
                &mut rsi_bit_offsets,
                samples_done,
                rsi_samples,
                num_rsis,
                r.bit_pos as u64,
                block_in_rsi == 0 || !pad_rsi,
            );
        }

        Ok(Self {
            flags,
            bpv,
            block_size,
            rsi,
            block_samples,
            rsi_samples,
            rsi_bit_offsets,
            ref_val,
            bin_scale,
            dec_scale,
            bitmap: None,
        })
    }

    /// Decode ONLY the RSIs overlapping `ranges` (in coded sample space `0..n_vals`)
    /// directly into `out`, using `rust_aec` per overlapping RSI segment.
    pub fn decode_ranges(
        &self,
        payload: &[u8],
        n_vals: usize,
        ranges: &[RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<(), DecodeError> {
        let total_req = validate_ranges(ranges, n_vals, out.len())?;
        if total_req == 0 {
            return Ok(());
        }
        if self.bpv == 0 || n_vals == 0 || payload.is_empty() {
            fill_prefix(out, total_req, self.ref_val);
            return Ok(());
        }

        let nbytes = match self.bpv {
            1..=8 => 1usize,
            9..=16 => 2usize,
            17..=32 => 4usize,
            other => {
                return Err(DecodeError::InvalidData {
                    msg: format!("invalid CCSDS bitsPerValue {other}"),
                });
            }
        };

        let num_rsis = self.rsi_bit_offsets.len().max(1);
        let mut needed_rsis: Vec<usize> = Vec::with_capacity(ranges.len() * 2);
        let mut req_intervals: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
        let mut cur_out = 0usize;
        let mut is_disjoint_sorted = true;
        let mut prev_end = 0usize;

        for &r in ranges {
            if r.len > 0 {
                let end = r.start + r.len;
                if r.start < prev_end {
                    is_disjoint_sorted = false;
                }
                prev_end = end;
                req_intervals.push((r.start, end, cur_out));
                let r_first = r.start / self.rsi_samples;
                let r_last = (end - 1) / self.rsi_samples;
                for rsi_idx in r_first..=r_last {
                    let mut anchor = rsi_idx.min(num_rsis - 1);
                    while anchor > 0 && self.rsi_bit_offsets[anchor] == u64::MAX {
                        anchor -= 1;
                    }
                    if needed_rsis.last().copied() != Some(anchor) {
                        needed_rsis.push(anchor);
                    }
                }
            }
            cur_out += r.len;
        }
        if !is_disjoint_sorted {
            needed_rsis.sort_unstable();
            needed_rsis.dedup();
            req_intervals.sort_unstable_by_key(|x| x.0);
            // Check if sorted intervals are disjoint
            is_disjoint_sorted = req_intervals.windows(2).all(|w| w[0].1 <= w[1].0);
        }

        let mut shift_buf: Vec<u8> = Vec::new();
        let mut decoded_bytes: Vec<u8> = Vec::new();

        for &anchor_rsi in &needed_rsis {
            let start_bit = self.rsi_bit_offsets[anchor_rsi] as usize;
            let mut end_rsi = anchor_rsi + 1;
            while end_rsi < num_rsis && self.rsi_bit_offsets[end_rsi] == u64::MAX {
                end_rsi += 1;
            }
            let end_bit = if end_rsi < num_rsis {
                self.rsi_bit_offsets[end_rsi] as usize
            } else {
                payload.len() * 8
            };
            let rsi_start_sample = anchor_rsi * self.rsi_samples;
            let rsi_end_sample = (end_rsi * self.rsi_samples).min(n_vals);
            let count = rsi_end_sample - rsi_start_sample;

            let byte_start = start_bit >> 3;
            let bit_shift = (start_bit & 7) as u32;
            let rsi_slice: &[u8] = if bit_shift == 0 {
                let byte_end = end_bit.div_ceil(8).min(payload.len());
                &payload[byte_start..byte_end]
            } else {
                let shifted_len = end_bit.saturating_sub(start_bit).div_ceil(8);
                if shift_buf.len() < shifted_len {
                    shift_buf.resize(shifted_len, 0);
                }
                let sb = &mut shift_buf[..shifted_len];
                for (i, dst) in sb.iter_mut().enumerate() {
                    let b0 = payload.get(byte_start + i).copied().unwrap_or(0);
                    let b1 = payload.get(byte_start + i + 1).copied().unwrap_or(0);
                    *dst = (b0 << bit_shift) | (b1 >> (8 - bit_shift));
                }
                sb
            };

            let dec_len = count * nbytes;
            if decoded_bytes.len() < dec_len {
                decoded_bytes.resize(dec_len, 0);
            }
            let dec_buf = &mut decoded_bytes[..dec_len];
            decode_ccsds_aec_into(
                rsi_slice,
                self.bpv,
                self.block_size as u8,
                self.rsi,
                self.flags,
                count,
                dec_buf,
            )
            .map_err(|e| DecodeError::InvalidData {
                msg: format!("CCSDS/AEC RSI {anchor_rsi} decode error: {e}"),
            })?;

            let start_pos = if is_disjoint_sorted {
                req_intervals.partition_point(|&(_, re, _)| re <= rsi_start_sample)
            } else {
                0
            };
            for &(rs, re, out_off) in &req_intervals[start_pos..] {
                if rs >= rsi_end_sample {
                    break;
                }
                let ov_start = rs.max(rsi_start_sample);
                let ov_end = re.min(rsi_end_sample);
                if ov_start >= ov_end {
                    continue;
                }
                let local_start = ov_start - rsi_start_sample;
                let local_end = ov_end - rsi_start_sample;
                let dst_start = out_off + (ov_start - rs);
                write_scaled_ccsds_slice(
                    &dec_buf[local_start * nbytes..local_end * nbytes],
                    nbytes,
                    self.ref_val,
                    self.bin_scale,
                    self.dec_scale,
                    dst_start,
                    out,
                );
            }
        }

        Ok(())
    }
}

#[inline]
fn sign_extend_u32(raw: u32, bits: u8) -> i64 {
    if bits == 32 {
        return (raw as i32) as i64;
    }
    let shift = 32 - bits as u32;
    (((raw << shift) as i32) >> shift) as i64
}

#[inline(always)]
fn inverse_preprocess_signed_step(x_prev: i64, d: u32, signed_max: i64, signed_min: i64) -> i64 {
    let d_u64 = d as u64;
    let theta = if x_prev < 0 {
        (x_prev - signed_min) as u64
    } else {
        (signed_max - x_prev) as u64
    };
    if d_u64 <= (theta << 1) {
        if (d_u64 & 1) == 0 {
            x_prev + (d_u64 >> 1) as i64
        } else {
            x_prev - ((d_u64 + 1) >> 1) as i64
        }
    } else if x_prev < 0 {
        signed_min + d_u64 as i64
    } else {
        signed_max - d_u64 as i64
    }
}

#[inline(always)]
fn inverse_preprocess_unsigned_step(x_prev_u: u64, d: u32, unsigned_max: u64, med: u64) -> u64 {
    let d_u64 = d as u64;
    let mask: u64 = if (x_prev_u & med) != 0 {
        unsigned_max
    } else {
        0
    };
    let theta = mask ^ x_prev_u;
    if d_u64 <= (theta << 1) {
        if (d_u64 & 1) == 0 {
            x_prev_u + (d_u64 >> 1)
        } else {
            x_prev_u - ((d_u64 + 1) >> 1)
        }
    } else {
        mask ^ d_u64
    }
}

const SE_PAIR_LUT: [(u8, u8); 91] = build_se_pair_lut();

const fn build_se_pair_lut() -> [(u8, u8); 91] {
    let mut lut = [(0u8, 0u8); 91];
    let mut m = 0usize;
    let mut s = 0usize;
    while m < 91 {
        while (s + 1) * (s + 2) / 2 <= m {
            s += 1;
        }
        let b = m - s * (s + 1) / 2;
        let a = s - b;
        lut[m] = (a as u8, b as u8);
        m += 1;
    }
    lut
}

#[inline(always)]
fn decode_second_extension_pair(m: u32) -> (u32, u32) {
    let (a, b) = SE_PAIR_LUT[m as usize];
    (a as u32, b as u32)
}

/// 64-bit buffered MSB-first bit reader with bulk refill and `leading_zeros()` unary decode.
struct CcsdsBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    buf: u64,
    valid: u32,
}

impl<'a> CcsdsBitReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        let mut r = Self {
            data,
            byte_pos: 0,
            buf: 0,
            valid: 0,
        };
        r.refill();
        r
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.valid <= 56 && self.byte_pos + 8 <= self.data.len() {
            let word = u64::from_be_bytes([
                self.data[self.byte_pos],
                self.data[self.byte_pos + 1],
                self.data[self.byte_pos + 2],
                self.data[self.byte_pos + 3],
                self.data[self.byte_pos + 4],
                self.data[self.byte_pos + 5],
                self.data[self.byte_pos + 6],
                self.data[self.byte_pos + 7],
            ]);
            let take_bytes = ((64 - self.valid) >> 3) as usize;
            if take_bytes == 8 {
                self.buf = word;
                self.valid = 64;
            } else {
                let shift_out = 64 - take_bytes * 8;
                let bits = word >> shift_out;
                let new_valid = self.valid + (take_bytes as u32) * 8;
                self.buf |= bits << (64 - new_valid);
                self.valid = new_valid;
            }
            self.byte_pos += take_bytes;
            return;
        }
        self.refill_tail();
    }

    #[cold]
    fn refill_tail(&mut self) {
        while self.valid <= 56 && self.byte_pos < self.data.len() {
            let b = self.data[self.byte_pos] as u64;
            self.byte_pos += 1;
            self.valid += 8;
            self.buf |= b << (64 - self.valid);
        }
    }

    #[inline(always)]
    fn align_to_byte(&mut self) {
        let rem = self.valid & 7;
        if rem != 0 {
            self.buf <<= rem;
            self.valid -= rem;
        }
    }

    #[inline(always)]
    fn read_u32(&mut self, nbits: usize) -> Result<u32, DecodeError> {
        if nbits == 0 {
            return Ok(0);
        }
        let n = nbits as u32;
        if self.valid < n {
            self.refill();
            if self.valid < n {
                return Err(DecodeError::Truncated {
                    offset: (self.byte_pos * 8).saturating_sub(self.valid as usize) / 8,
                    msg: "unexpected EOF in CCSDS bit stream",
                });
            }
        }
        let val = (self.buf >> (64 - n)) as u32;
        self.buf <<= n;
        self.valid -= n;
        Ok(val)
    }

    #[inline(always)]
    fn consume_unary_hit(&mut self, lz: u32) {
        let consume = lz + 1;
        if consume == 64 {
            self.buf = 0;
            self.valid = 0;
        } else {
            self.buf <<= consume;
            self.valid -= consume;
        }
    }

    #[inline(always)]
    fn read_unary(&mut self) -> Result<u32, DecodeError> {
        if self.buf != 0 {
            let lz = self.buf.leading_zeros();
            self.consume_unary_hit(lz);
            return Ok(lz);
        }
        self.read_unary_slow()
    }

    #[cold]
    fn read_unary_slow(&mut self) -> Result<u32, DecodeError> {
        let mut count = self.valid;
        self.valid = 0;
        loop {
            if self.byte_pos >= self.data.len() {
                return Err(DecodeError::Truncated {
                    offset: self.data.len(),
                    msg: "unexpected EOF reading CCSDS unary code",
                });
            }
            self.refill();
            if self.buf != 0 {
                let lz = self.buf.leading_zeros();
                count = count.saturating_add(lz);
                if count > 1_000_000 {
                    return Err(DecodeError::InvalidData {
                        msg: "CCSDS unary run too long".to_string(),
                    });
                }
                self.consume_unary_hit(lz);
                return Ok(count);
            }
            count = count.saturating_add(self.valid);
            self.valid = 0;
            if count > 1_000_000 {
                return Err(DecodeError::InvalidData {
                    msg: "CCSDS unary run too long".to_string(),
                });
            }
        }
    }
}

#[derive(Clone, Copy)]
struct PreprocessParams {
    preprocess: bool,
    signed: bool,
    bpv: u8,
    bpv_mask: u32,
    signed_max: i64,
    signed_min: i64,
    unsigned_max: u64,
    med: u64,
}

impl PreprocessParams {
    #[inline(always)]
    fn new(bpv: u8, preprocess: bool, signed: bool) -> Self {
        let bpv_mask = if bpv == 32 {
            u32::MAX
        } else {
            (1u32 << bpv) - 1
        };
        let signed_max = (1i64 << (bpv - 1)) - 1;
        let signed_min = -signed_max - 1;
        let unsigned_max = u64::MAX >> (64 - bpv as u32);
        let med = (unsigned_max >> 1) + 1;
        Self {
            preprocess,
            signed,
            bpv,
            bpv_mask,
            signed_max,
            signed_min,
            unsigned_max,
            med,
        }
    }
}

trait CcsdsSampleSink {
    fn write_sample(&mut self, idx: usize, val: u32);
    fn fill_samples(&mut self, start: usize, count: usize, val: u32);
    fn write_raw_slice(&mut self, start: usize, vals: &[u32], bpv_mask: u32);
}

struct BeBytesSink<'a, const NBYTES: usize> {
    out: &'a mut [u8],
}

impl<'a, const NBYTES: usize> CcsdsSampleSink for BeBytesSink<'a, NBYTES> {
    #[inline(always)]
    fn write_sample(&mut self, idx: usize, val: u32) {
        let pos = idx * NBYTES;
        match NBYTES {
            1 => self.out[pos] = val as u8,
            2 => self.out[pos..pos + 2].copy_from_slice(&(val as u16).to_be_bytes()),
            4 => self.out[pos..pos + 4].copy_from_slice(&val.to_be_bytes()),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn fill_samples(&mut self, start: usize, count: usize, val: u32) {
        if NBYTES == 1 {
            self.out[start..start + count].fill(val as u8);
        } else if NBYTES == 2 {
            let be = (val as u16).to_be_bytes();
            for chunk in self.out[start * 2..(start + count) * 2].chunks_exact_mut(2) {
                chunk.copy_from_slice(&be);
            }
        } else {
            let be = val.to_be_bytes();
            for chunk in self.out[start * 4..(start + count) * 4].chunks_exact_mut(4) {
                chunk.copy_from_slice(&be);
            }
        }
    }

    #[inline(always)]
    fn write_raw_slice(&mut self, start: usize, vals: &[u32], bpv_mask: u32) {
        if NBYTES == 1 {
            for (dst, &v) in self.out[start..start + vals.len()].iter_mut().zip(vals) {
                *dst = (v & bpv_mask) as u8;
            }
        } else if NBYTES == 2 {
            for (chunk, &v) in self.out[start * 2..(start + vals.len()) * 2]
                .chunks_exact_mut(2)
                .zip(vals)
            {
                chunk.copy_from_slice(&((v & bpv_mask) as u16).to_be_bytes());
            }
        } else {
            for (chunk, &v) in self.out[start * 4..(start + vals.len()) * 4]
                .chunks_exact_mut(4)
                .zip(vals)
            {
                chunk.copy_from_slice(&(v & bpv_mask).to_be_bytes());
            }
        }
    }
}

struct ScaledFloatSink<'a, T: FloatSlot, const UNIT_D: bool> {
    dst: &'a mut [T],
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
}

impl<'a, T: FloatSlot, const UNIT_D: bool> CcsdsSampleSink for ScaledFloatSink<'a, T, UNIT_D> {
    #[inline(always)]
    fn write_sample(&mut self, idx: usize, val: u32) {
        self.dst[idx] =
            scale_sample::<T, UNIT_D>(val as f64, self.ref_val, self.bin_scale, self.dec_scale);
    }

    #[inline(always)]
    fn fill_samples(&mut self, start: usize, count: usize, val: u32) {
        let scaled =
            scale_sample::<T, UNIT_D>(val as f64, self.ref_val, self.bin_scale, self.dec_scale);
        self.dst[start..start + count].fill(scaled);
    }

    #[inline(always)]
    fn write_raw_slice(&mut self, start: usize, vals: &[u32], bpv_mask: u32) {
        for (slot, &v) in self.dst[start..start + vals.len()].iter_mut().zip(vals) {
            *slot = scale_sample::<T, UNIT_D>(
                (v & bpv_mask) as f64,
                self.ref_val,
                self.bin_scale,
                self.dec_scale,
            );
        }
    }
}

#[inline(always)]
fn write_decoded_ccsds_block<S: CcsdsSampleSink>(
    sink: &mut S,
    samples_written: usize,
    write_count: usize,
    pp: PreprocessParams,
    ref_raw: Option<u32>,
    coded_buf: &[u32],
    x_prev: &mut i64,
) {
    if pp.preprocess {
        let mut pos = 0usize;
        if let Some(rr) = ref_raw {
            *x_prev = if pp.signed {
                sign_extend_u32(rr, pp.bpv)
            } else {
                rr as i64
            };
            sink.write_sample(samples_written, rr);
            pos = 1;
        }
        let rem_write = write_count.saturating_sub(pos);
        let dst_start = samples_written + pos;
        if pp.signed {
            let mut xp = *x_prev;
            for (i, &coded) in coded_buf[..rem_write].iter().enumerate() {
                xp = inverse_preprocess_signed_step(xp, coded, pp.signed_max, pp.signed_min);
                sink.write_sample(dst_start + i, (xp as u32) & pp.bpv_mask);
            }
            *x_prev = xp;
        } else {
            let mut xp = *x_prev as u64;
            for (i, &coded) in coded_buf[..rem_write].iter().enumerate() {
                xp = inverse_preprocess_unsigned_step(xp, coded, pp.unsigned_max, pp.med);
                sink.write_sample(dst_start + i, (xp as u32) & pp.bpv_mask);
            }
            *x_prev = xp as i64;
        }
    } else {
        sink.write_raw_slice(samples_written, &coded_buf[..write_count], pp.bpv_mask);
    }
}

fn validate_ccsds_params(bpv: u8, block_size: u8, rsi: u16) -> Result<(), DecodeError> {
    if !(1..=32).contains(&bpv) {
        return Err(DecodeError::InvalidData {
            msg: format!("invalid CCSDS bitsPerValue {bpv}"),
        });
    }
    if !matches!(block_size, 8 | 16 | 32 | 64) {
        return Err(DecodeError::InvalidData {
            msg: format!("invalid CCSDS block_size {block_size}"),
        });
    }
    if rsi == 0 {
        return Err(DecodeError::InvalidData {
            msg: "invalid CCSDS rsi 0".to_string(),
        });
    }
    Ok(())
}

/// Pure-Rust CCSDS 121.0-B-3 Adaptive Entropy Coding (AEC) decoder writing big-endian
/// `1`/`2`/`4`-byte samples into `out`.
pub(crate) fn decode_ccsds_aec_into(
    payload: &[u8],
    bpv: u8,
    block_size: u8,
    rsi: u16,
    flags: u8,
    n_vals: usize,
    out: &mut [u8],
) -> Result<(), DecodeError> {
    validate_ccsds_params(bpv, block_size, rsi)?;
    let nbytes = match bpv {
        1..=8 => 1usize,
        9..=16 => 2usize,
        17..=32 => 4usize,
        _ => unreachable!(),
    };
    let req_bytes = n_vals.saturating_mul(nbytes);
    if out.len() < req_bytes {
        return Err(DecodeError::BufferTooSmall {
            expected: req_bytes,
            actual: out.len(),
        });
    }
    if n_vals == 0 {
        return Ok(());
    }
    match nbytes {
        1 => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut BeBytesSink::<1> { out },
        ),
        2 => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut BeBytesSink::<2> { out },
        ),
        4 => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut BeBytesSink::<4> { out },
        ),
        _ => unreachable!(),
    }
}

/// Zero-allocation fused CCSDS 121.0-B-3 decoder streaming directly into `OutputSlice`.
#[expect(
    clippy::too_many_arguments,
    reason = "CCSDS/AEC decoder takes template flags, block/RSI parameters, GRIB scaling factors, and output slice"
)]
pub(crate) fn decode_ccsds_aec_to_output(
    payload: &[u8],
    bpv: u8,
    block_size: u8,
    rsi: u16,
    flags: u8,
    n_vals: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    validate_ccsds_params(bpv, block_size, rsi)?;
    if out.len() < n_vals {
        return Err(DecodeError::BufferTooSmall {
            expected: n_vals,
            actual: out.len(),
        });
    }
    if n_vals == 0 {
        return Ok(());
    }
    let unit_d = dec_scale == 1.0;
    match (out, unit_d) {
        (OutputSlice::F32(dst), true) => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut ScaledFloatSink::<f32, true> {
                dst: &mut dst[..n_vals],
                ref_val,
                bin_scale,
                dec_scale,
            },
        ),
        (OutputSlice::F32(dst), false) => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut ScaledFloatSink::<f32, false> {
                dst: &mut dst[..n_vals],
                ref_val,
                bin_scale,
                dec_scale,
            },
        ),
        (OutputSlice::F64(dst), true) => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut ScaledFloatSink::<f64, true> {
                dst: &mut dst[..n_vals],
                ref_val,
                bin_scale,
                dec_scale,
            },
        ),
        (OutputSlice::F64(dst), false) => decode_ccsds_aec_with_sink(
            payload,
            bpv,
            block_size,
            rsi,
            flags,
            n_vals,
            &mut ScaledFloatSink::<f64, false> {
                dst: &mut dst[..n_vals],
                ref_val,
                bin_scale,
                dec_scale,
            },
        ),
    }
}

fn decode_ccsds_aec_with_sink<S: CcsdsSampleSink>(
    payload: &[u8],
    bpv: u8,
    block_size: u8,
    rsi: u16,
    flags: u8,
    n_vals: usize,
    sink: &mut S,
) -> Result<(), DecodeError> {
    let preprocess = (flags & CCSDS_FLAG_DATA_PREPROCESS) != 0;
    let signed = (flags & CCSDS_FLAG_DATA_SIGNED) != 0;
    let restricted = (flags & CCSDS_FLAG_RESTRICTED) != 0;
    let pad_rsi = (flags & CCSDS_FLAG_PAD_RSI) != 0;
    let pp = PreprocessParams::new(bpv, preprocess, signed);

    let mut id_len = if bpv > 16 {
        5usize
    } else if bpv > 8 {
        4usize
    } else {
        3usize
    };
    if restricted && bpv <= 4 {
        id_len = if bpv <= 2 { 1 } else { 2 };
    }
    let max_id = (1u32 << id_len) - 1;

    let bs = block_size as usize;
    let rsi_u = rsi as usize;
    let mut r = CcsdsBitReader::new(payload);
    let mut x_prev = 0i64;
    let mut block_in_rsi = 0usize;
    let mut samples_written = 0usize;
    let mut coded_buf = [0u32; 64];

    while samples_written < n_vals {
        let at_rsi_start = preprocess && block_in_rsi == 0;
        let id = r.read_u32(id_len)?;

        if id == 0 {
            let selector = r.read_u32(1)? != 0;
            let ref_raw = if at_rsi_start {
                Some(r.read_u32(bpv as usize)?)
            } else {
                None
            };

            if !selector {
                let fs = r.read_unary()?;
                let mut z_blocks = (fs + 1) as usize;
                const ROS: usize = 5;
                if z_blocks == ROS {
                    let fill1 = rsi_u.saturating_sub(block_in_rsi);
                    let fill2 = 64usize.saturating_sub(block_in_rsi % 64);
                    z_blocks = fill1.min(fill2);
                    if z_blocks == 0 {
                        return Err(DecodeError::InvalidData {
                            msg: "CCSDS zero-block ROS resolved to 0 blocks".to_string(),
                        });
                    }
                } else if z_blocks > ROS {
                    z_blocks -= 1;
                }

                let fill_val = if !preprocess {
                    0u32
                } else if let Some(rr) = ref_raw {
                    x_prev = if signed {
                        sign_extend_u32(rr, bpv)
                    } else {
                        rr as i64
                    };
                    rr
                } else {
                    (x_prev as u32) & pp.bpv_mask
                };

                let write_count = z_blocks.saturating_mul(bs).min(n_vals - samples_written);
                sink.fill_samples(samples_written, write_count, fill_val);
                samples_written += write_count;
                block_in_rsi = block_in_rsi.saturating_add(z_blocks);
                if block_in_rsi >= rsi_u {
                    block_in_rsi %= rsi_u;
                    if pad_rsi {
                        r.align_to_byte();
                    }
                }
                continue;
            }

            // Second Extension
            let n_coded = if at_rsi_start { bs - 1 } else { bs };
            let mut idx = 0usize;
            if at_rsi_start {
                let m = r.read_unary()?;
                if m > 90 {
                    return Err(DecodeError::InvalidData {
                        msg: "CCSDS Second Extension unary symbol > 90".to_string(),
                    });
                }
                let (_, b) = decode_second_extension_pair(m);
                coded_buf[0] = b;
                idx = 1;
            }
            while idx < n_coded {
                let m = r.read_unary()?;
                if m > 90 {
                    return Err(DecodeError::InvalidData {
                        msg: "CCSDS Second Extension unary symbol > 90".to_string(),
                    });
                }
                let (a, b) = decode_second_extension_pair(m);
                coded_buf[idx] = a;
                coded_buf[idx + 1] = b;
                idx += 2;
            }

            let write_count = bs.min(n_vals - samples_written);
            write_decoded_ccsds_block(
                sink,
                samples_written,
                write_count,
                pp,
                ref_raw,
                &coded_buf,
                &mut x_prev,
            );
        } else if id == max_id {
            // Uncompressed block
            let write_count = bs.min(n_vals - samples_written);
            if preprocess {
                let mut pos = 0usize;
                if at_rsi_start {
                    let rr = r.read_u32(bpv as usize)?;
                    x_prev = if signed {
                        sign_extend_u32(rr, bpv)
                    } else {
                        rr as i64
                    };
                    sink.write_sample(samples_written, rr);
                    pos = 1;
                }
                let n_coded = bs - pos;
                let rem_write = write_count.saturating_sub(pos);
                let dst_start = samples_written + pos;
                if signed {
                    let mut xp = x_prev;
                    for i in 0..n_coded {
                        let d = r.read_u32(bpv as usize)?;
                        if i < rem_write {
                            xp =
                                inverse_preprocess_signed_step(xp, d, pp.signed_max, pp.signed_min);
                            sink.write_sample(dst_start + i, (xp as u32) & pp.bpv_mask);
                        }
                    }
                    x_prev = xp;
                } else {
                    let mut xp = x_prev as u64;
                    for i in 0..n_coded {
                        let d = r.read_u32(bpv as usize)?;
                        if i < rem_write {
                            xp = inverse_preprocess_unsigned_step(xp, d, pp.unsigned_max, pp.med);
                            sink.write_sample(dst_start + i, (xp as u32) & pp.bpv_mask);
                        }
                    }
                    x_prev = xp as i64;
                }
            } else {
                for i in 0..bs {
                    let v = r.read_u32(bpv as usize)?;
                    if i < write_count {
                        sink.write_sample(samples_written + i, v);
                    }
                }
            }
        } else {
            // Rice split block
            let k = (id - 1) as usize;
            let ref_raw = if at_rsi_start {
                Some(r.read_u32(bpv as usize)?)
            } else {
                None
            };
            let n_coded = if at_rsi_start { bs - 1 } else { bs };
            for slot in &mut coded_buf[..n_coded] {
                *slot = r.read_unary()?;
            }
            if k > 0 {
                for slot in &mut coded_buf[..n_coded] {
                    let rem = r.read_u32(k)?;
                    *slot = (*slot << k) | rem;
                }
            }

            let write_count = bs.min(n_vals - samples_written);
            write_decoded_ccsds_block(
                sink,
                samples_written,
                write_count,
                pp,
                ref_raw,
                &coded_buf,
                &mut x_prev,
            );
        }

        samples_written += bs.min(n_vals - samples_written);
        block_in_rsi = block_in_rsi.saturating_add(1);
        if block_in_rsi >= rsi_u {
            block_in_rsi = 0;
            if pad_rsi {
                r.align_to_byte();
            }
        }
    }

    Ok(())
}

#[inline]
fn record_rsi_boundaries(
    offsets: &mut Vec<u64>,
    samples_done: usize,
    rsi_samples: usize,
    num_rsis: usize,
    bit_pos: u64,
    restartable: bool,
) {
    while offsets.len() < num_rsis && samples_done >= offsets.len() * rsi_samples {
        if samples_done == offsets.len() * rsi_samples && restartable {
            offsets.push(bit_pos);
        } else {
            offsets.push(u64::MAX);
        }
    }
}

#[inline]
pub(crate) fn write_scaled_ccsds_slice(
    raw: &[u8],
    nbytes: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    dst_start: usize,
    out: &mut OutputSlice<'_>,
) {
    match (nbytes, out) {
        (1, OutputSlice::F32(dst)) => {
            for (slot, &b) in dst[dst_start..dst_start + raw.len()].iter_mut().zip(raw) {
                *slot = ((((b as f64) * bin_scale) + ref_val) * dec_scale) as f32;
            }
        }
        (1, OutputSlice::F64(dst)) => {
            for (slot, &b) in dst[dst_start..dst_start + raw.len()].iter_mut().zip(raw) {
                *slot = (((b as f64) * bin_scale) + ref_val) * dec_scale;
            }
        }
        (2, OutputSlice::F32(dst)) => {
            let count = raw.len() / 2;
            for (slot, c) in dst[dst_start..dst_start + count]
                .iter_mut()
                .zip(raw.chunks_exact(2))
            {
                let x = u16::from_be_bytes([c[0], c[1]]) as f64;
                *slot = (((x * bin_scale) + ref_val) * dec_scale) as f32;
            }
        }
        (2, OutputSlice::F64(dst)) => {
            let count = raw.len() / 2;
            for (slot, c) in dst[dst_start..dst_start + count]
                .iter_mut()
                .zip(raw.chunks_exact(2))
            {
                let x = u16::from_be_bytes([c[0], c[1]]) as f64;
                *slot = ((x * bin_scale) + ref_val) * dec_scale;
            }
        }
        (4, OutputSlice::F32(dst)) => {
            let count = raw.len() / 4;
            for (slot, c) in dst[dst_start..dst_start + count]
                .iter_mut()
                .zip(raw.chunks_exact(4))
            {
                let x = u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64;
                *slot = (((x * bin_scale) + ref_val) * dec_scale) as f32;
            }
        }
        (4, OutputSlice::F64(dst)) => {
            let count = raw.len() / 4;
            for (slot, c) in dst[dst_start..dst_start + count]
                .iter_mut()
                .zip(raw.chunks_exact(4))
            {
                let x = u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64;
                *slot = ((x * bin_scale) + ref_val) * dec_scale;
            }
        }
        _ => unreachable!(),
    }
}

/// Group-level prefix-sum index for GRIB2 Template `5.2` (skipping non-overlapping groups)
/// and metadata header for Template `5.3` Complex Spatial (`order 1/2` zero-allocation streaming).
#[derive(Debug, Clone)]
pub struct ComplexGroupIndex {
    pub(crate) ref_val: f64,
    pub(crate) bin_scale: f64,
    pub(crate) dec_scale: f64,
    pub(crate) bpv: usize,
    pub(crate) missing_mgmt: u8,
    pub(crate) ngroups: usize,
    pub(crate) n_vals: usize,
    pub(crate) ref_group_widths: usize,
    pub(crate) nbits_group_widths: usize,
    pub(crate) ref_group_lengths: usize,
    pub(crate) len_inc: usize,
    pub(crate) true_len_last: usize,
    pub(crate) nbits_group_lengths: usize,
    pub(crate) order_spd: usize,
    pub(crate) octets_extra: usize,
    pub(crate) extras: [u64; 2],
    pub(crate) bias: i64,
    pub(crate) ref_byte_len: usize,
    pub(crate) width_byte_len: usize,
    pub(crate) hdr_bytes: usize,
    pub(crate) max_group_width: usize,
    // Populated for order_spd == 0 (Template 5.2) to skip non-overlapping groups in O(log ngroups).
    pub(crate) group_starts: Vec<usize>,
    pub(crate) group_bit_offsets: Vec<u64>,
    pub(crate) group_refs: Vec<u64>,
    pub(crate) group_widths: Vec<u16>,
    pub(crate) bitmap: Option<BitmapJumpIndex>,
}

impl ComplexGroupIndex {
    /// Build a [`ComplexGroupIndex`] from GRIB2 Template `5.2` or `5.3` and Section 7 `payload`.
    pub fn build(tpl: &[u8], drt: u16, payload: &[u8], n_vals: usize) -> Result<Self, DecodeError> {
        Self::build_internal(tpl, drt, payload, n_vals, false)
    }

    /// Build a [`ComplexGroupIndex`] and also collect group tables for `5.3` spatial differencing
    /// (used when building serializable [`crate::JumpInfo`] tables).
    pub(crate) fn build_with_groups(
        tpl: &[u8],
        drt: u16,
        payload: &[u8],
        n_vals: usize,
    ) -> Result<Self, DecodeError> {
        Self::build_internal(tpl, drt, payload, n_vals, true)
    }

    fn build_internal(
        tpl: &[u8],
        drt: u16,
        payload: &[u8],
        n_vals: usize,
        collect_for_spd: bool,
    ) -> Result<Self, DecodeError> {
        let min_tpl_len = if drt == 3 { 38 } else { 36 };
        if tpl.len() < min_tpl_len {
            return Err(DecodeError::Truncated {
                offset: tpl.len(),
                msg: "GRIB2 complex template header truncated",
            });
        }
        let ref_val = f32_be(&tpl[0..4]) as f64;
        let bin_scale = codes_pow2(signed2(&tpl[4..6]) as i32);
        let dec_scale = codes_pow10(-(signed2(&tpl[6..8]) as i32) as i64);
        let bpv = tpl[8] as usize;
        let missing_mgmt = tpl[11];
        if missing_mgmt > 2 {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported missingValueManagementUsed={missing_mgmt}"),
            });
        }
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
        if order_spd > 2 {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported GRIB2 spatial differencing order {order_spd}"),
            });
        }

        if ngroups == 0 {
            return Ok(Self {
                ref_val,
                bin_scale,
                dec_scale,
                bpv,
                missing_mgmt,
                ngroups: 0,
                n_vals,
                ref_group_widths,
                nbits_group_widths,
                ref_group_lengths,
                len_inc,
                true_len_last,
                nbits_group_lengths,
                order_spd,
                octets_extra,
                extras: [0; 2],
                bias: 0,
                ref_byte_len: 0,
                width_byte_len: 0,
                hdr_bytes: 0,
                max_group_width: 0,
                group_starts: Vec::new(),
                group_bit_offsets: Vec::new(),
                group_refs: Vec::new(),
                group_widths: Vec::new(),
                bitmap: None,
            });
        }

        if ngroups > n_vals {
            return Err(DecodeError::InvalidData {
                msg: format!("GRIB2 complex ngroups {ngroups} exceeds coded value count {n_vals}"),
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
        let spd_bits = layout.spd_bits;
        let ref_byte_len = layout.ref_byte_len;
        let width_byte_len = layout.width_byte_len;
        let hdr_bytes = layout.hdr_bytes;
        if payload.len() < hdr_bytes {
            return Err(DecodeError::Truncated {
                offset: payload.len(),
                msg: "GRIB2 complex group descriptor arrays truncated",
            });
        }

        let mut extras = [0u64; 2];
        let mut bias = 0i64;
        if order_spd > 0 {
            let mut r_spd = BitReader::new(payload);
            let extra_bits = octets_extra * 8;
            for slot in extras[..order_spd].iter_mut() {
                *slot = r_spd.read_u64(extra_bits)?;
            }
            bias = r_spd.read_signed_sm(extra_bits)?;
        }

        let max_group_width_bound = if nbits_group_widths <= 6 {
            ref_group_widths.saturating_add((1usize << nbits_group_widths) - 1)
        } else {
            usize::MAX
        };

        if order_spd > 0 && !collect_for_spd {
            return Ok(Self {
                ref_val,
                bin_scale,
                dec_scale,
                bpv,
                missing_mgmt,
                ngroups,
                n_vals,
                ref_group_widths,
                nbits_group_widths,
                ref_group_lengths,
                len_inc,
                true_len_last,
                nbits_group_lengths,
                order_spd,
                octets_extra,
                extras,
                bias,
                ref_byte_len,
                width_byte_len,
                hdr_bytes,
                max_group_width: max_group_width_bound,
                group_starts: Vec::new(),
                group_bit_offsets: Vec::new(),
                group_refs: Vec::new(),
                group_widths: Vec::new(),
                bitmap: None,
            });
        }

        let buf_ref = payload;
        let buf_width = &payload[ref_byte_len..];
        let buf_length = &payload[ref_byte_len + width_byte_len..];

        let mut r_ref = BitReader::new_at_bit(buf_ref, spd_bits);
        let mut r_width = BitReader::new(buf_width);
        let mut r_len = BitReader::new(buf_length);

        let mut group_starts = Vec::with_capacity(ngroups + 1);
        let mut group_bit_offsets = Vec::with_capacity(ngroups);
        let mut group_refs = Vec::with_capacity(ngroups);
        let mut group_widths = Vec::with_capacity(ngroups);

        let mut vcount = 0usize;
        let mut bit_off = 0u64;
        let mut max_gw = 0usize;
        group_starts.push(0);

        for i in 0..ngroups {
            let gref = r_ref.read_u64(bpv)?;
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
            let nbits_group_val = raw_width.checked_add(ref_group_widths).ok_or_else(|| {
                DecodeError::InvalidData {
                    msg: "complex group bit width overflow".to_string(),
                }
            })?;
            if nbits_group_val > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("complex group bit width {nbits_group_val} exceeds 64"),
                });
            }
            vcount = advance_complex_vcount(vcount, nvals_per_group, n_vals)?;
            let gw_u16 = u16::try_from(nbits_group_val).map_err(|_| DecodeError::InvalidData {
                msg: format!("complex group width {nbits_group_val} exceeds u16::MAX"),
            })?;
            let group_bits = (nvals_per_group as u64)
                .checked_mul(nbits_group_val as u64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "complex group bit offset overflow".to_string(),
                })?;
            let next_bit_off =
                bit_off
                    .checked_add(group_bits)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "complex group bit offset overflow".to_string(),
                    })?;

            max_gw = max_gw.max(nbits_group_val);
            group_refs.push(gref);
            group_widths.push(gw_u16);
            group_bit_offsets.push(bit_off);
            bit_off = next_bit_off;
            group_starts.push(vcount);
        }

        Ok(Self {
            ref_val,
            bin_scale,
            dec_scale,
            bpv,
            missing_mgmt,
            ngroups,
            n_vals,
            ref_group_widths,
            nbits_group_widths,
            ref_group_lengths,
            len_inc,
            true_len_last,
            nbits_group_lengths,
            order_spd,
            octets_extra,
            extras,
            bias,
            ref_byte_len,
            width_byte_len,
            hdr_bytes,
            max_group_width: max_gw,
            group_starts,
            group_bit_offsets,
            group_refs,
            group_widths,
            bitmap: None,
        })
    }

    #[inline]
    pub(crate) fn is_wide(&self) -> bool {
        self.bpv > 32 || self.octets_extra > 4 || self.max_group_width > 32
    }

    #[inline]
    pub fn ngroups(&self) -> usize {
        self.ngroups
    }

    #[inline]
    pub fn order_spd(&self) -> usize {
        self.order_spd
    }

    #[inline]
    pub fn n_vals(&self) -> usize {
        self.n_vals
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

#[inline]
pub(crate) fn decode_complex_raw_sample(
    raw: u64,
    group_ref: u64,
    bpv: usize,
    gw: usize,
    missing_mgmt: u8,
) -> i64 {
    let gref = group_ref as i64;
    match missing_mgmt {
        0 => gref + (raw as i64),
        1 => {
            if gw == 0 {
                if group_ref == maxn_for_bits(bpv) {
                    i64::MAX
                } else {
                    gref
                }
            } else if raw == maxn_for_bits(gw) {
                i64::MAX
            } else {
                gref + (raw as i64)
            }
        }
        2 => {
            if gw == 0 {
                let maxn_bpv = maxn_for_bits(bpv);
                if group_ref == maxn_bpv || group_ref == maxn_bpv.saturating_sub(1) {
                    i64::MAX
                } else {
                    gref
                }
            } else {
                let maxn_w = maxn_for_bits(gw);
                if raw == maxn_w || raw == maxn_w.saturating_sub(1) {
                    i64::MAX
                } else {
                    gref + (raw as i64)
                }
            }
        }
        _ => unreachable!(),
    }
}

#[inline]
pub(crate) fn decode_complex_raw_sample_i128(
    raw: u64,
    group_ref: u64,
    bpv: usize,
    gw: usize,
    missing_mgmt: u8,
) -> i128 {
    let gref = group_ref as i128;
    match missing_mgmt {
        0 => gref + (raw as i128),
        1 => {
            if gw == 0 {
                if group_ref == maxn_for_bits(bpv) {
                    i128::MIN
                } else {
                    gref
                }
            } else if raw == maxn_for_bits(gw) {
                i128::MIN
            } else {
                gref + (raw as i128)
            }
        }
        2 => {
            if gw == 0 {
                let maxn_bpv = maxn_for_bits(bpv);
                if group_ref == maxn_bpv || group_ref == maxn_bpv.saturating_sub(1) {
                    i128::MIN
                } else {
                    gref
                }
            } else {
                let maxn_w = maxn_for_bits(gw);
                if raw == maxn_w || raw == maxn_w.saturating_sub(1) {
                    i128::MIN
                } else {
                    gref + (raw as i128)
                }
            }
        }
        _ => unreachable!(),
    }
}

#[inline]
pub(crate) fn scale_i64_sample(
    xv: i64,
    check_sentinel: bool,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    missing_value: f64,
) -> f64 {
    if check_sentinel && xv == i64::MAX {
        missing_value
    } else if dec_scale == 1.0 {
        ((xv as f64) * bin_scale) + ref_val
    } else {
        (((xv as f64) * bin_scale) + ref_val) * dec_scale
    }
}

#[inline]
pub(crate) fn scale_i128_sample(
    xv: i128,
    check_sentinel: bool,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    missing_value: f64,
) -> f64 {
    if check_sentinel && xv == i128::MIN {
        missing_value
    } else if dec_scale == 1.0 {
        ((xv as f64) * bin_scale) + ref_val
    } else {
        (((xv as f64) * bin_scale) + ref_val) * dec_scale
    }
}

/// Shared spatial-differencing recurrence state for `5.3` streaming (`jump.rs` and `jump_info.rs`).
pub(crate) struct ComplexSpdStepper {
    order_spd: usize,
    bias: i128,
    extras: [i128; 2],
    seen_non_missing: usize,
    penultimate: i128,
    last: i128,
}

impl ComplexSpdStepper {
    #[inline]
    pub(crate) fn new(order_spd: usize, extras: [u64; 2], bias: i64) -> Self {
        let e0 = extras[0] as i128;
        let e1 = extras[1] as i128;
        Self {
            order_spd,
            bias: bias as i128,
            extras: [e0, e1],
            seen_non_missing: 0,
            penultimate: e0,
            last: if order_spd == 1 { e0 } else { e1 },
        }
    }

    #[inline]
    pub(crate) fn step_i64(&mut self, raw_val: i64, check_sentinel: bool) -> i64 {
        if check_sentinel && raw_val == i64::MAX {
            return i64::MAX;
        }
        self.step_i128(raw_val as i128, false) as i64
    }

    #[inline]
    pub(crate) fn step_i128(&mut self, raw_val: i128, check_sentinel: bool) -> i128 {
        if check_sentinel && raw_val == i128::MIN {
            return i128::MIN;
        }
        if self.order_spd == 1 {
            if self.seen_non_missing == 0 {
                self.seen_non_missing = 1;
                self.last = self.extras[0];
                self.extras[0]
            } else {
                self.last = raw_val.wrapping_add(self.last).wrapping_add(self.bias);
                self.last
            }
        } else if self.seen_non_missing == 0 {
            self.seen_non_missing = 1;
            self.penultimate = self.extras[0];
            self.extras[0]
        } else if self.seen_non_missing == 1 {
            self.seen_non_missing = 2;
            self.last = self.extras[1];
            self.extras[1]
        } else {
            let next_v = raw_val
                .wrapping_add(self.bias)
                .wrapping_add(self.last)
                .wrapping_add(self.last)
                .wrapping_sub(self.penultimate);
            self.penultimate = self.last;
            self.last = next_v;
            next_v
        }
    }
}

#[inline(always)]
fn for_each_complex_range_raw<F>(
    idx: &ComplexGroupIndex,
    buf_vals: &[u8],
    req: RangeSpec,
    mut on_raw: F,
) -> Result<usize, DecodeError>
where
    F: FnMut(usize, u64, u64, usize),
{
    let req_end = req.start + req.len;
    let mut g = idx
        .group_starts
        .partition_point(|&s| s <= req.start)
        .saturating_sub(1);
    let mut written = 0usize;
    let buf_bits =
        (buf_vals.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "complex bit stream length overflow".to_string(),
            })?;

    while g < idx.ngroups && idx.group_starts[g] < req_end {
        let gs = idx.group_starts[g];
        let ge = idx.group_starts[g + 1];
        let ov_start = gs.max(req.start);
        let ov_end = ge.min(req_end);
        if ov_start < ov_end {
            let gw = idx.group_widths[g] as usize;
            let gref = idx.group_refs[g];
            let cnt = ov_end - ov_start;
            if gw > 64 {
                return Err(DecodeError::InvalidData {
                    msg: format!("bit width {gw} exceeds 64"),
                });
            }
            let rel_bits = ((ov_start - gs) as u64)
                .checked_mul(gw as u64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "complex bit offset overflow".to_string(),
                })?;
            let bit_start = idx.group_bit_offsets[g]
                .checked_add(rel_bits)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "complex bit offset overflow".to_string(),
                })?;
            let need_bits =
                (cnt as u64)
                    .checked_mul(gw as u64)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "complex sample bit span overflow".to_string(),
                    })?;
            let bit_end =
                bit_start
                    .checked_add(need_bits)
                    .ok_or_else(|| DecodeError::InvalidData {
                        msg: "complex bit end overflow".to_string(),
                    })?;
            if gw > 0 && bit_end > buf_bits {
                return Err(DecodeError::Truncated {
                    offset: (bit_start / 8) as usize,
                    msg: "unexpected EOF in bit stream",
                });
            }
            let mut val_bit_pos =
                usize::try_from(bit_start).map_err(|_| DecodeError::InvalidData {
                    msg: "complex bit offset exceeds usize".to_string(),
                })?;
            let rel_base = ov_start - req.start;
            for k in 0..cnt {
                let raw = if gw == 0 {
                    0
                } else {
                    let v = read_bits_unchecked(buf_vals, val_bit_pos, gw);
                    val_bit_pos += gw;
                    v
                };
                on_raw(rel_base + k, raw, gref, gw);
            }
            written += cnt;
        }
        g += 1;
    }

    Ok(written)
}

#[inline(always)]
pub(crate) fn for_each_complex_range_sample<F>(
    idx: &ComplexGroupIndex,
    buf_vals: &[u8],
    req: RangeSpec,
    mut on_sample: F,
) -> Result<usize, DecodeError>
where
    F: FnMut(usize, i64),
{
    for_each_complex_range_raw(idx, buf_vals, req, |rel, raw, gref, gw| {
        let xv = decode_complex_raw_sample(raw, gref, idx.bpv, gw, idx.missing_mgmt);
        on_sample(rel, xv);
    })
}

#[inline(always)]
pub(crate) fn for_each_complex_range_sample_i128<F>(
    idx: &ComplexGroupIndex,
    buf_vals: &[u8],
    req: RangeSpec,
    mut on_sample: F,
) -> Result<usize, DecodeError>
where
    F: FnMut(usize, i128),
{
    for_each_complex_range_raw(idx, buf_vals, req, |rel, raw, gref, gw| {
        let xv = decode_complex_raw_sample_i128(raw, gref, idx.bpv, gw, idx.missing_mgmt);
        on_sample(rel, xv);
    })
}

/// Decode requested coded sample ranges (`0..n_vals`) from a GRIB2 `5.2` or `5.3` payload.
///
/// - For `5.2` (`order_spd == 0`), uses [`ComplexGroupIndex`] to binary-search and skip
///   non-overlapping groups completely.
/// - For `5.3` (`order_spd` 1 or 2), streams prefix-sum state up to `max_end` with zero
///   full-grid allocation and writes only requested points into `out`.
pub fn decode_complex_ranges(
    idx: &ComplexGroupIndex,
    payload: &[u8],
    n_vals: usize,
    missing_value: f64,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let total_req = validate_ranges(ranges, n_vals, out.len())?;
    if total_req == 0 {
        return Ok(());
    }
    if idx.ngroups == 0 {
        fill_prefix(out, total_req, idx.ref_val);
        return Ok(());
    }

    let check_sentinel = idx.missing_mgmt != 0;
    let wide = idx.is_wide();
    let buf_vals = &payload[idx.hdr_bytes..];

    if idx.order_spd == 0 {
        let total_coded = *idx.group_starts.last().unwrap_or(&0);
        let mut out_off = 0usize;

        for &req in ranges {
            if req.len == 0 {
                continue;
            }
            if req.start >= total_coded {
                let v = scale_i64_sample(
                    0,
                    check_sentinel,
                    idx.ref_val,
                    idx.bin_scale,
                    idx.dec_scale,
                    missing_value,
                );
                for slot_i in 0..req.len {
                    out.set(out_off + slot_i, v);
                }
                out_off += req.len;
                continue;
            }

            let mut written = if wide {
                match &mut *out {
                    OutputSlice::F64(dst) => {
                        for_each_complex_range_sample_i128(idx, buf_vals, req, |rel, xv| {
                            dst[out_off + rel] = scale_i128_sample(
                                xv,
                                check_sentinel,
                                idx.ref_val,
                                idx.bin_scale,
                                idx.dec_scale,
                                missing_value,
                            );
                        })?
                    }
                    OutputSlice::F32(dst) => {
                        for_each_complex_range_sample_i128(idx, buf_vals, req, |rel, xv| {
                            dst[out_off + rel] = scale_i128_sample(
                                xv,
                                check_sentinel,
                                idx.ref_val,
                                idx.bin_scale,
                                idx.dec_scale,
                                missing_value,
                            ) as f32;
                        })?
                    }
                }
            } else {
                match &mut *out {
                    OutputSlice::F64(dst) => {
                        for_each_complex_range_sample(idx, buf_vals, req, |rel, xv| {
                            dst[out_off + rel] = scale_i64_sample(
                                xv,
                                check_sentinel,
                                idx.ref_val,
                                idx.bin_scale,
                                idx.dec_scale,
                                missing_value,
                            );
                        })?
                    }
                    OutputSlice::F32(dst) => {
                        for_each_complex_range_sample(idx, buf_vals, req, |rel, xv| {
                            dst[out_off + rel] = scale_i64_sample(
                                xv,
                                check_sentinel,
                                idx.ref_val,
                                idx.bin_scale,
                                idx.dec_scale,
                                missing_value,
                            ) as f32;
                        })?
                    }
                }
            };

            while written < req.len {
                let v = scale_i64_sample(
                    0,
                    check_sentinel,
                    idx.ref_val,
                    idx.bin_scale,
                    idx.dec_scale,
                    missing_value,
                );
                out.set(out_off + written, v);
                written += 1;
            }
            out_off += req.len;
        }
        return Ok(());
    }

    // Template 5.3 Complex Spatial (order 1 or 2): stream up to max_end with zero full-grid alloc.
    #[derive(Clone, Copy)]
    struct TargetInterval {
        start: usize,
        end: usize,
        out_off: usize,
    }

    let mut intervals: Vec<TargetInterval> = Vec::with_capacity(ranges.len());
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

    let spd_bits = (1 + idx.order_spd) * idx.octets_extra * 8;
    let buf_ref = payload;
    let buf_width = &payload[idx.ref_byte_len..];
    let buf_length = &payload[idx.ref_byte_len + idx.width_byte_len..];

    let mut r_ref = BitReader::new_at_bit(buf_ref, spd_bits);
    let mut r_width = BitReader::new(buf_width);
    let mut r_len = BitReader::new(buf_length);
    let mut val_bit_pos = 0usize;
    let buf_vals_bits =
        (buf_vals.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "complex bit stream length overflow".to_string(),
            })?;

    let mut stepper = ComplexSpdStepper::new(idx.order_spd, idx.extras, idx.bias);
    let mut sample_idx = 0usize;
    let mut active_lo = 0usize;
    let mut next_req_start = intervals[0].start;
    let mut vcount = 0usize;

    for g in 0..idx.ngroups {
        if sample_idx >= max_end {
            break;
        }
        let gref = r_ref.read_u64(idx.bpv)?;
        let scaled_len = r_len.read_u64(idx.nbits_group_lengths)?;
        let raw_width = r_width.read_u64(idx.nbits_group_widths)? as usize;

        let nvals_per_group = compute_complex_group_len(
            g,
            idx.ngroups,
            scaled_len,
            idx.len_inc,
            idx.ref_group_lengths,
            idx.true_len_last,
        )?;
        let gw = raw_width.checked_add(idx.ref_group_widths).ok_or_else(|| {
            DecodeError::InvalidData {
                msg: "complex group bit width overflow".to_string(),
            }
        })?;
        vcount = advance_complex_vcount(vcount, nvals_per_group, n_vals)?;
        let group_take = nvals_per_group.min(max_end - sample_idx);
        if gw > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("bit width {gw} exceeds 64"),
            });
        }
        let need_bits =
            (group_take as u64)
                .checked_mul(gw as u64)
                .ok_or_else(|| DecodeError::InvalidData {
                    msg: "complex bit span overflow".to_string(),
                })?;
        let end_bit = (val_bit_pos as u64).checked_add(need_bits).ok_or_else(|| {
            DecodeError::InvalidData {
                msg: "complex bit offset overflow".to_string(),
            }
        })?;
        if gw > 0 && end_bit > buf_vals_bits {
            return Err(DecodeError::Truncated {
                offset: val_bit_pos / 8,
                msg: "unexpected EOF in bit stream",
            });
        }

        for _ in 0..group_take {
            let raw = if gw == 0 {
                0
            } else {
                let v = read_bits_unchecked(buf_vals, val_bit_pos, gw);
                val_bit_pos += gw;
                v
            };

            if sample_idx >= next_req_start {
                while active_lo < intervals.len() && intervals[active_lo].end <= sample_idx {
                    active_lo += 1;
                }
                if active_lo < intervals.len() && intervals[active_lo].start <= sample_idx {
                    let scaled = if wide {
                        let raw_val = decode_complex_raw_sample_i128(
                            raw,
                            gref,
                            idx.bpv,
                            gw,
                            idx.missing_mgmt,
                        );
                        let xv = stepper.step_i128(raw_val, check_sentinel);
                        scale_i128_sample(
                            xv,
                            check_sentinel,
                            idx.ref_val,
                            idx.bin_scale,
                            idx.dec_scale,
                            missing_value,
                        )
                    } else {
                        let raw_val =
                            decode_complex_raw_sample(raw, gref, idx.bpv, gw, idx.missing_mgmt);
                        let xv = stepper.step_i64(raw_val, check_sentinel);
                        scale_i64_sample(
                            xv,
                            check_sentinel,
                            idx.ref_val,
                            idx.bin_scale,
                            idx.dec_scale,
                            missing_value,
                        )
                    };
                    for iv in &intervals[active_lo..] {
                        if iv.start > sample_idx {
                            break;
                        }
                        if sample_idx < iv.end {
                            out.set(iv.out_off + (sample_idx - iv.start), scaled);
                        }
                    }
                    next_req_start = intervals[active_lo].start;
                } else {
                    if wide {
                        let raw_val = decode_complex_raw_sample_i128(
                            raw,
                            gref,
                            idx.bpv,
                            gw,
                            idx.missing_mgmt,
                        );
                        let _ = stepper.step_i128(raw_val, check_sentinel);
                    } else {
                        let raw_val =
                            decode_complex_raw_sample(raw, gref, idx.bpv, gw, idx.missing_mgmt);
                        let _ = stepper.step_i64(raw_val, check_sentinel);
                    }
                    next_req_start = intervals.get(active_lo).map_or(usize::MAX, |iv| iv.start);
                }
            } else if wide {
                let raw_val =
                    decode_complex_raw_sample_i128(raw, gref, idx.bpv, gw, idx.missing_mgmt);
                let _ = stepper.step_i128(raw_val, check_sentinel);
            } else {
                let raw_val = decode_complex_raw_sample(raw, gref, idx.bpv, gw, idx.missing_mgmt);
                let _ = stepper.step_i64(raw_val, check_sentinel);
            }
            sample_idx += 1;
        }
    }

    // Handle trailing zeros beyond declared groups if `vcount < max_end` (matching grib2.rs).
    while sample_idx < max_end {
        let scaled = if wide {
            let xv = stepper.step_i128(0, check_sentinel);
            scale_i128_sample(
                xv,
                check_sentinel,
                idx.ref_val,
                idx.bin_scale,
                idx.dec_scale,
                missing_value,
            )
        } else {
            let xv = stepper.step_i64(0, check_sentinel);
            scale_i64_sample(
                xv,
                check_sentinel,
                idx.ref_val,
                idx.bin_scale,
                idx.dec_scale,
                missing_value,
            )
        };
        while active_lo < intervals.len() && intervals[active_lo].end <= sample_idx {
            active_lo += 1;
        }
        for iv in &intervals[active_lo..] {
            if iv.start > sample_idx {
                break;
            }
            if sample_idx < iv.end {
                out.set(iv.out_off + (sample_idx - iv.start), scaled);
            }
        }
        sample_idx += 1;
    }

    Ok(())
}

/// Per-submessage partial decoding plan cached by `GribIndex`.
#[derive(Debug, Clone)]
pub enum JumpPlan {
    Simple {
        payload_offset: usize,
        payload_len: usize,
        bpv: u8,
        ref_val: f64,
        bin_scale: f64,
        dec_scale: f64,
        is_dummy: bool,
        n_vals: usize,
        bitmap: Option<BitmapJumpIndex>,
    },
    Ieee {
        payload_offset: usize,
        payload_len: usize,
        precision: u8,
        n_vals: usize,
        bitmap: Option<BitmapJumpIndex>,
    },
    Ccsds(CcsdsRsiIndex),
    Complex(ComplexGroupIndex),
    SecondOrder(SecondOrderGroupIndex),
    J2k(J2kJumpIndex),
    FullFallback,
}

/// Build a reusable [`JumpPlan`] for one GRIB1 or GRIB2 submessage.
pub fn build_jump_plan(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
) -> Result<JumpPlan, DecodeError> {
    let n_points = grid.number_of_points;
    match sub.edition {
        1 => {
            let sec1 = sub.sections[1]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 missing Section 1",
                })?
                .slice(data);
            let sec3 = sub.sections[3].map(|s| s.slice(data));
            let sec4_span = sub.sections[4].ok_or(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB1 missing Section 4",
            })?;
            let sec4 = sec4_span.slice(data);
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

            if sh {
                return Ok(JumpPlan::FullFallback);
            }

            let bmp = grib1_bitmap(sec3, sub.msg_offset, sub.msg_len, sub.sub_index)?;
            let bmp_idx = match bmp {
                Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                None => None,
            };
            let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());

            if complex {
                let mut so = SecondOrderGroupIndex::from_grib1(
                    sec4, grid, bin_scale, dec_scale, ref_val, bmp, n_vals,
                )?;
                so.bitmap = bmp_idx;
                return Ok(JumpPlan::SecondOrder(so));
            }

            if bin_scale == -32767 {
                return Ok(JumpPlan::Simple {
                    payload_offset: sec4_span.offset + 11,
                    payload_len: sec4.len().saturating_sub(11),
                    bpv: 0,
                    ref_val: 0.0,
                    bin_scale: 1.0,
                    dec_scale: 1.0,
                    is_dummy: true,
                    n_vals,
                    bitmap: bmp_idx,
                });
            }
            if int_pts && add_flag {
                if sec4.len() < 12 {
                    return Err(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB1 grid_ieee Section 4 shorter than 12 bytes",
                    });
                }
                return Ok(JumpPlan::Ieee {
                    payload_offset: sec4_span.offset + 12,
                    payload_len: sec4.len() - 12,
                    precision: sec4[11],
                    n_vals,
                    bitmap: bmp_idx,
                });
            }
            if !add_flag {
                let bpv = sec4[10];
                return Ok(JumpPlan::Simple {
                    payload_offset: sec4_span.offset + 11,
                    payload_len: sec4.len() - 11,
                    bpv,
                    ref_val,
                    bin_scale: codes_pow2(bin_scale),
                    dec_scale: codes_pow10(-dec_scale as i64),
                    is_dummy: false,
                    n_vals,
                    bitmap: bmp_idx,
                });
            }
            Ok(JumpPlan::FullFallback)
        }
        2 => {
            let sec5 = sub.sections[5]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 5",
                })?
                .slice(data);
            let sec6 = sub.sections[6].map(|s| s.slice(data));
            let sec7_span = sub.sections[7].ok_or(DecodeError::Truncated {
                offset: sub.msg_offset,
                msg: "GRIB2 missing Section 7",
            })?;
            let sec7 = sec7_span.slice(data);
            if sec5.len() < 11 || sec7.len() < 5 {
                return Err(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 Section 5 or Section 7 too short",
                });
            }

            let drt = u16_be(&sec5[9..11]);
            let tpl = &sec5[11..];
            let payload = &sec7[5..];
            let bmp = grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index)?;

            match drt {
                0 => {
                    if tpl.len() < 10 {
                        return Err(DecodeError::Truncated {
                            offset: sub.msg_offset,
                            msg: "GRIB2 Template 5.0 shorter than 10 bytes",
                        });
                    }
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    let ref_val = f32_be(&tpl[0..4]) as f64;
                    let bin_scale = signed2(&tpl[4..6]) as i32;
                    let dec_scale = signed2(&tpl[6..8]) as i32;
                    let bpv = tpl[8];
                    Ok(JumpPlan::Simple {
                        payload_offset: sec7_span.offset + 5,
                        payload_len: payload.len(),
                        bpv,
                        ref_val,
                        bin_scale: codes_pow2(bin_scale),
                        dec_scale: codes_pow10(-dec_scale as i64),
                        is_dummy: false,
                        n_vals,
                        bitmap: bmp_idx,
                    })
                }
                4 => {
                    if tpl.is_empty() {
                        return Err(DecodeError::Truncated {
                            offset: sub.msg_offset,
                            msg: "GRIB2 Template 5.4 missing precision byte",
                        });
                    }
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    Ok(JumpPlan::Ieee {
                        payload_offset: sec7_span.offset + 5,
                        payload_len: payload.len(),
                        precision: tpl[0],
                        n_vals,
                        bitmap: bmp_idx,
                    })
                }
                40 | 40000 => {
                    if tpl.len() < 10 {
                        return Err(DecodeError::Truncated {
                            offset: sub.msg_offset,
                            msg: "GRIB2 Template 5.40 shorter than 10 bytes",
                        });
                    }
                    let bpv = tpl[8];
                    if bpv > 32 {
                        return Ok(JumpPlan::FullFallback);
                    }
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    let ref_val = f32_be(&tpl[0..4]) as f64;
                    let bin_scale = signed2(&tpl[4..6]) as i32;
                    let dec_scale = signed2(&tpl[6..8]) as i32;
                    if bpv == 0 || payload.is_empty() || n_vals == 0 {
                        return Ok(JumpPlan::Simple {
                            payload_offset: sec7_span.offset + 5,
                            payload_len: payload.len(),
                            bpv: 0,
                            ref_val,
                            bin_scale: codes_pow2(bin_scale),
                            dec_scale: codes_pow10(-dec_scale as i64),
                            is_dummy: n_vals == 0,
                            n_vals,
                            bitmap: bmp_idx,
                        });
                    }
                    match J2kJumpIndex::build(
                        ref_val,
                        codes_pow2(bin_scale),
                        codes_pow10(-dec_scale as i64),
                        bpv,
                        payload,
                        n_vals,
                        n_points,
                        bmp_idx,
                    )? {
                        Some(j2k_idx) => Ok(JumpPlan::J2k(j2k_idx)),
                        None => Ok(JumpPlan::FullFallback),
                    }
                }
                42 => {
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    let mut ccsds = CcsdsRsiIndex::build(tpl, payload, n_vals)?;
                    ccsds.bitmap = bmp_idx;
                    Ok(JumpPlan::Ccsds(ccsds))
                }
                2 | 3 => {
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    let mut complex = ComplexGroupIndex::build(tpl, drt, payload, n_vals)?;
                    complex.bitmap = bmp_idx;
                    Ok(JumpPlan::Complex(complex))
                }
                50001 | 50002 => {
                    let bmp_idx = match bmp {
                        Some(b) => Some(BitmapJumpIndex::from_bitmap(&b, n_points)?),
                        None => None,
                    };
                    let n_vals = bmp_idx.as_ref().map_or(n_points, |bi| bi.total_valid());
                    let mut so = SecondOrderGroupIndex::from_grib2(tpl, drt, payload, n_vals)?;
                    so.bitmap = bmp_idx;
                    Ok(JumpPlan::SecondOrder(so))
                }
                _ => Ok(JumpPlan::FullFallback),
            }
        }
        other => Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB edition {other}"),
        }),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PhysSegment {
    pub(crate) phys_start: usize,
    pub(crate) len: usize,
    pub(crate) out_offset: usize,
    pub(crate) reverse: bool,
}

/// Map logical grid-point ranges to physical payload point ranges when `alternativeRowScanning` is active.
pub fn logical_to_physical_ranges(
    ranges: &[RangeSpec],
    grid: &GridInfo,
    apply_alt_scan: bool,
) -> Vec<RangeSpec> {
    let alt_dims = if apply_alt_scan {
        alt_row_scan_dims(grid)
    } else {
        None
    };

    let Some((rows, cols)) = alt_dims else {
        return ranges.to_vec();
    };

    let limit_2d = rows * cols;
    let mut out = Vec::with_capacity(ranges.len());
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        let mut cur = r.start;
        let end = r.start + r.len;
        while cur < end {
            if cur >= limit_2d {
                let take = end - cur;
                out.push(RangeSpec {
                    start: cur,
                    len: take,
                });
                cur += take;
                continue;
            }
            let row = cur / cols;
            let col = cur % cols;
            let row_end = ((row + 1) * cols).min(end);
            let take = row_end - cur;
            if row % 2 == 1 {
                let col_end = col + take;
                let phys_start = row * cols + (cols - col_end);
                out.push(RangeSpec {
                    start: phys_start,
                    len: take,
                });
            } else {
                out.push(RangeSpec {
                    start: cur,
                    len: take,
                });
            }
            cur += take;
        }
    }
    out
}

pub(crate) fn expand_logical_ranges(
    ranges: &[RangeSpec],
    grid: &GridInfo,
    apply_alt_scan: bool,
) -> Vec<PhysSegment> {
    let alt_dims = if apply_alt_scan {
        alt_row_scan_dims(grid)
    } else {
        None
    };
    expand_logical_ranges_for_dims(ranges, alt_dims)
}

pub(crate) fn expand_logical_ranges_for_dims(
    ranges: &[RangeSpec],
    alt_dims: Option<(usize, usize)>,
) -> Vec<PhysSegment> {
    let mut segs = Vec::with_capacity(ranges.len());
    let mut out_off = 0usize;

    let Some((rows, cols)) = alt_dims else {
        for &r in ranges {
            if r.len > 0 {
                segs.push(PhysSegment {
                    phys_start: r.start,
                    len: r.len,
                    out_offset: out_off,
                    reverse: false,
                });
            }
            out_off += r.len;
        }
        return segs;
    };

    let limit_2d = rows * cols;
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        let mut cur = r.start;
        let end = r.start + r.len;
        let mut cur_out = out_off;
        while cur < end {
            if cur >= limit_2d {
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
            let row = cur / cols;
            let col = cur % cols;
            let row_end = ((row + 1) * cols).min(end);
            let take = row_end - cur;
            if row % 2 == 1 {
                let col_end = col + take;
                let phys_start = row * cols + (cols - col_end);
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
    segs
}

/// Decode requested logical grid-point `ranges` of one submessage directly into `out`,
/// using a cached [`JumpPlan`] (or building one on demand) and accurately handling
/// `alternativeRowScanning`, bitmaps, CCSDS RSIs, and Complex/Complex-Spatial packing.
pub fn decode_grib_ranges(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    plan: Option<&JumpPlan>,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let n_points = decoded_value_count(data, sub, grid);
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    if total_req == 0 {
        return Ok(());
    }

    let owned_plan;
    let active_plan = match plan {
        Some(p) => p,
        None => {
            owned_plan = build_jump_plan(data, sub, grid)?;
            &owned_plan
        }
    };

    if matches!(active_plan, JumpPlan::FullFallback) {
        return decode_via_full_fallback(data, sub, grid, opts, ranges, out);
    }

    let bmp_opt = submessage_bitmap(data, sub)?;
    if let JumpPlan::SecondOrder(so_idx) = active_plan {
        let sec_slice = if sub.edition == 1 {
            sub.sections[4]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 missing Section 4",
                })?
                .slice(data)
        } else {
            sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data)
        };
        let n_vals = so_idx.n_vals;
        return decode_second_order_with_bitmap(
            so_idx,
            bmp_opt.as_ref(),
            so_idx.bitmap.as_ref(),
            grid,
            opts,
            ranges,
            out,
            |coded_ranges, coded_out| {
                so_idx.decode_coded_ranges(sec_slice, n_vals, coded_ranges, coded_out)
            },
        );
    }

    let needs_alt_scan = opts.apply_alternative_row_scan && alt_row_scan_dims(grid).is_some();

    if bmp_opt.is_none() && !needs_alt_scan {
        match active_plan {
            JumpPlan::Simple {
                payload_offset,
                payload_len,
                bpv,
                ref_val,
                bin_scale,
                dec_scale,
                is_dummy,
                ..
            } => {
                if *is_dummy {
                    fill_prefix(out, total_req, opts.missing_value);
                    return Ok(());
                }
                let payload = &data[*payload_offset..*payload_offset + *payload_len];
                return unpack_simple_ranges(
                    payload, *bpv, n_points, *ref_val, *bin_scale, *dec_scale, ranges, out,
                );
            }
            JumpPlan::Ieee {
                payload_offset,
                payload_len,
                precision,
                ..
            } => {
                let payload = &data[*payload_offset..*payload_offset + *payload_len];
                return unpack_ieee_ranges(payload, *precision, n_points, ranges, out);
            }
            JumpPlan::Ccsds(ccsds_idx) => {
                let sec7 = sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data);
                return ccsds_idx.decode_ranges(&sec7[5..], n_points, ranges, out);
            }
            JumpPlan::Complex(complex_idx) => {
                let sec7 = sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data);
                return decode_complex_ranges(
                    complex_idx,
                    &sec7[5..],
                    n_points,
                    opts.missing_value,
                    ranges,
                    out,
                );
            }
            JumpPlan::J2k(j2k_idx) => {
                let sec7 = sub.sections[7]
                    .ok_or(DecodeError::Truncated {
                        offset: sub.msg_offset,
                        msg: "GRIB2 missing Section 7",
                    })?
                    .slice(data);
                return j2k_idx.decode_coded_ranges(&sec7[5..], ranges, out);
            }
            JumpPlan::SecondOrder(_) | JumpPlan::FullFallback => unreachable!(),
        }
    }

    let segs = expand_logical_ranges(ranges, grid, opts.apply_alternative_row_scan);

    match active_plan {
        JumpPlan::Simple {
            payload_offset,
            payload_len,
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            is_dummy,
            n_vals,
            bitmap,
        } => {
            if *is_dummy {
                fill_prefix(out, total_req, opts.missing_value);
                return Ok(());
            }
            let payload = &data[*payload_offset..*payload_offset + *payload_len];
            if let (Some(bmp), Some(bmp_idx)) = (bmp_opt, bitmap.as_ref()) {
                decode_segs_with_bitmap(
                    &segs,
                    &bmp,
                    bmp_idx,
                    opts.missing_value,
                    out,
                    |coded_ranges, coded_out| {
                        unpack_simple_ranges(
                            payload,
                            *bpv,
                            *n_vals,
                            *ref_val,
                            *bin_scale,
                            *dec_scale,
                            coded_ranges,
                            coded_out,
                        )
                    },
                )?;
            } else {
                let phys_ranges: Vec<RangeSpec> = segs
                    .iter()
                    .map(|s| RangeSpec {
                        start: s.phys_start,
                        len: s.len,
                    })
                    .collect();
                unpack_simple_ranges(
                    payload,
                    *bpv,
                    n_points,
                    *ref_val,
                    *bin_scale,
                    *dec_scale,
                    &phys_ranges,
                    out,
                )?;
                apply_segment_reversals(&segs, out);
            }
            Ok(())
        }
        JumpPlan::Ieee {
            payload_offset,
            payload_len,
            precision,
            n_vals,
            bitmap,
        } => {
            let payload = &data[*payload_offset..*payload_offset + *payload_len];
            if let (Some(bmp), Some(bmp_idx)) = (bmp_opt, bitmap.as_ref()) {
                decode_segs_with_bitmap(
                    &segs,
                    &bmp,
                    bmp_idx,
                    opts.missing_value,
                    out,
                    |coded_ranges, coded_out| {
                        unpack_ieee_ranges(payload, *precision, *n_vals, coded_ranges, coded_out)
                    },
                )?;
            } else {
                let phys_ranges: Vec<RangeSpec> = segs
                    .iter()
                    .map(|s| RangeSpec {
                        start: s.phys_start,
                        len: s.len,
                    })
                    .collect();
                unpack_ieee_ranges(payload, *precision, n_points, &phys_ranges, out)?;
                apply_segment_reversals(&segs, out);
            }
            Ok(())
        }
        JumpPlan::Ccsds(ccsds_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let payload = &sec7[5..];
            if let Some(bmp) = bmp_opt {
                let owned_bmp;
                let bmp_idx = match ccsds_idx.bitmap.as_ref() {
                    Some(bi) => bi,
                    None => {
                        owned_bmp = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                        &owned_bmp
                    }
                };
                let n_vals = bmp_idx.total_valid();
                decode_segs_with_bitmap(
                    &segs,
                    &bmp,
                    bmp_idx,
                    opts.missing_value,
                    out,
                    |coded_ranges, coded_out| {
                        ccsds_idx.decode_ranges(payload, n_vals, coded_ranges, coded_out)
                    },
                )?;
            } else {
                let phys_ranges: Vec<RangeSpec> = segs
                    .iter()
                    .map(|s| RangeSpec {
                        start: s.phys_start,
                        len: s.len,
                    })
                    .collect();
                ccsds_idx.decode_ranges(payload, n_points, &phys_ranges, out)?;
                apply_segment_reversals(&segs, out);
            }
            Ok(())
        }
        JumpPlan::Complex(complex_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let payload = &sec7[5..];
            if let Some(bmp) = bmp_opt {
                let owned_bmp;
                let bmp_idx = match complex_idx.bitmap.as_ref() {
                    Some(bi) => bi,
                    None => {
                        owned_bmp = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
                        &owned_bmp
                    }
                };
                let n_vals = bmp_idx.total_valid();
                decode_segs_with_bitmap(
                    &segs,
                    &bmp,
                    bmp_idx,
                    opts.missing_value,
                    out,
                    |coded_ranges, coded_out| {
                        decode_complex_ranges(
                            complex_idx,
                            payload,
                            n_vals,
                            opts.missing_value,
                            coded_ranges,
                            coded_out,
                        )
                    },
                )?;
            } else {
                let phys_ranges: Vec<RangeSpec> = segs
                    .iter()
                    .map(|s| RangeSpec {
                        start: s.phys_start,
                        len: s.len,
                    })
                    .collect();
                decode_complex_ranges(
                    complex_idx,
                    payload,
                    n_points,
                    opts.missing_value,
                    &phys_ranges,
                    out,
                )?;
                apply_segment_reversals(&segs, out);
            }
            Ok(())
        }
        JumpPlan::J2k(j2k_idx) => {
            let sec7 = sub.sections[7]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 7",
                })?
                .slice(data);
            let payload = &sec7[5..];
            crate::decode::second_order::decode_segs_or_phys(
                &segs,
                bmp_opt.as_ref(),
                j2k_idx.bitmap.as_ref(),
                n_points,
                opts,
                out,
                |coded_ranges, coded_out| {
                    j2k_idx.decode_coded_ranges(payload, coded_ranges, coded_out)
                },
            )
        }
        JumpPlan::SecondOrder(_) | JumpPlan::FullFallback => unreachable!(),
    }
}

pub(crate) fn submessage_bitmap<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
) -> Result<Option<BitmapRef<'a>>, DecodeError> {
    if sub.edition == 1 {
        let sec3 = sub.sections[3].map(|s| s.slice(data));
        grib1_bitmap(sec3, sub.msg_offset, sub.msg_len, sub.sub_index)
    } else {
        let sec6 = sub.sections[6].map(|s| s.slice(data));
        grib2_bitmap(sec6, sub.msg_offset, sub.msg_len, sub.sub_index)
    }
}

pub(crate) fn decode_segs_with_bitmap<F>(
    segs: &[PhysSegment],
    bmp: &BitmapRef<'_>,
    bmp_idx: &BitmapJumpIndex,
    missing_value: f64,
    out: &mut OutputSlice<'_>,
    decode_coded: F,
) -> Result<(), DecodeError>
where
    F: FnOnce(&[RangeSpec], &mut OutputSlice<'_>) -> Result<(), DecodeError>,
{
    let mut coded_ranges = Vec::with_capacity(segs.len());
    let mut total_coded = 0usize;
    for s in segs {
        let c_start = bmp_idx.rank(bmp, s.phys_start);
        let c_end = bmp_idx.rank(bmp, s.phys_start + s.len);
        let c_len = c_end - c_start;
        coded_ranges.push(RangeSpec {
            start: c_start,
            len: c_len,
        });
        total_coded += c_len;
    }

    let mut coded_buf = vec![0.0_f64; total_coded];
    if total_coded > 0 {
        let mut coded_os = OutputSlice::F64(&mut coded_buf);
        decode_coded(&coded_ranges, &mut coded_os)?;
    }

    let mut c_cursor = 0usize;
    for s in segs {
        for k in 0..s.len {
            if bmp.is_valid(s.phys_start + k) {
                out.set(s.out_offset + k, coded_buf[c_cursor]);
                c_cursor += 1;
            } else {
                out.set(s.out_offset + k, missing_value);
            }
        }
        if s.reverse && s.len > 1 {
            out.reverse_range(s.out_offset, s.out_offset + s.len);
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn apply_segment_reversals(segs: &[PhysSegment], out: &mut OutputSlice<'_>) {
    for s in segs {
        if s.reverse && s.len > 1 {
            out.reverse_range(s.out_offset, s.out_offset + s.len);
        }
    }
}

pub(crate) fn decode_via_full_fallback(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    fn fallback_slice<T: OutputSliceElement>(
        data: &[u8],
        sub: &SubmessageRef,
        grid: &GridInfo,
        opts: DecodeOptions,
        ranges: &[RangeSpec],
        dst: &mut [T],
    ) -> Result<(), DecodeError> {
        let mut full = vec![T::default(); decoded_value_count(data, sub, grid)];
        let mut full_os = T::into_output_slice(&mut full);
        decode_submessage(data, sub, grid, opts, &mut full_os)?;
        let mut pos = 0usize;
        for &r in ranges {
            if r.len > 0 {
                dst[pos..pos + r.len].copy_from_slice(&full[r.start..r.start + r.len]);
                pos += r.len;
            }
        }
        Ok(())
    }

    match out {
        OutputSlice::F32(dst) => fallback_slice(data, sub, grid, opts, ranges, dst),
        OutputSlice::F64(dst) => fallback_slice(data, sub, grid, opts, ranges, dst),
    }
}

/// Lazily build and cache a [`JumpPlan`] in `plans[index]` for submessage `index`.
#[inline]
pub fn get_or_build_jump_plan<'a>(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &'a [OnceLock<Arc<JumpPlan>>],
    index: usize,
) -> Result<&'a JumpPlan, DecodeError> {
    let slot = plans.get(index).ok_or_else(|| DecodeError::InvalidData {
        msg: format!("jump plan index {index} out of range (len={})", plans.len()),
    })?;
    if let Some(existing) = slot.get() {
        return Ok(existing.as_ref());
    }
    let meta = metas.get(index).ok_or_else(|| DecodeError::InvalidData {
        msg: format!(
            "submessage index {index} out of range (len={})",
            metas.len()
        ),
    })?;
    let file_idx = match orig_indices {
        Some(map) => *map.get(index).ok_or_else(|| DecodeError::InvalidData {
            msg: format!(
                "orig_indices index {index} out of range (len={})",
                map.len()
            ),
        })?,
        None => index,
    };
    let sub = file
        .submessages()
        .get(file_idx)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: format!("file submessage index {file_idx} out of range"),
        })?;
    let built = Arc::new(build_jump_plan(
        file.submessage_bytes(file_idx),
        sub,
        &meta.grid,
    )?);
    let _ = slot.set(built);
    slot.get()
        .map(Arc::as_ref)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "failed to populate jump plan slot".to_string(),
        })
}

#[expect(
    clippy::too_many_arguments,
    reason = "generic batch range decoder takes file backing, metadata, cached jump plans, decode options, and output slice"
)]
fn decode_ranges_batch_slice<T: OutputSliceElement>(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    row_stride: usize,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    gather_map: Option<&[usize]>,
    total_pts: usize,
    out_slice: &mut [T],
) -> Result<(), DecodeError> {
    let rows = msg_indices.len();
    let is_identity = match gather_map {
        None => true,
        Some(map) => map.len() == total_pts && map.iter().enumerate().all(|(i, &g)| i == g),
    };
    let subs = file.submessages();
    let decode_row = |chunk: &mut [T], idx: usize| -> Result<(), DecodeError> {
        let file_idx = match orig_indices {
            Some(map) => map[idx],
            None => idx,
        };
        let data = file.submessage_bytes(file_idx);
        let plan = get_or_build_jump_plan(file, metas, orig_indices, plans, idx)?;
        if let Some(map) = gather_map.filter(|_| !is_identity) {
            let mut scratch = vec![T::default(); total_pts];
            let mut os = T::into_output_slice(&mut scratch);
            decode_grib_ranges(
                data,
                &subs[file_idx],
                &metas[idx].grid,
                Some(plan),
                opts,
                ranges,
                &mut os,
            )?;
            for (dst, &u_idx) in chunk[..map.len()].iter_mut().zip(map.iter()) {
                *dst = scratch[u_idx];
            }
            Ok(())
        } else {
            let mut os = T::into_output_slice(&mut chunk[..total_pts]);
            decode_grib_ranges(
                data,
                &subs[file_idx],
                &metas[idx].grid,
                Some(plan),
                opts,
                ranges,
                &mut os,
            )
        }
    };

    if rows <= 1 {
        decode_row(&mut out_slice[..row_stride], msg_indices[0])
    } else {
        crate::parallel::run_with_scoped_threads(|| {
            crate::parallel::par_chunks_mut_try(
                &mut out_slice[..rows * row_stride],
                row_stride,
                1,
                |row_i, chunk| decode_row(chunk, msg_indices[row_i]),
            )
        })
    }
}

/// Decode the same `ranges` across multiple messages in parallel using cached [`JumpPlan`]s,
/// optionally scattering deduplicated range points via `gather_map` into each `row_stride` row.
///
/// Honors `crate::planner::run_with_scoped_threads` and avoids spawning Rayon tasks when `msg_indices.len() <= 1`.
#[expect(
    clippy::too_many_arguments,
    reason = "public batch range decoder forwards file backing, metadata, cached jump plans, decode options, and output buffer"
)]
pub fn decode_ranges_batch(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &[OnceLock<Arc<JumpPlan>>],
    msg_indices: &[usize],
    row_stride: usize,
    opts: DecodeOptions,
    ranges: &[RangeSpec],
    gather_map: Option<&[usize]>,
    unique_len: usize,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if msg_indices.is_empty() {
        return Ok(());
    }
    let total_pts = ranges
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.len))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "total requested point count overflow".to_string(),
        })?;

    if let Some(map) = gather_map {
        if row_stride < map.len() {
            return Err(DecodeError::BufferTooSmall {
                expected: map.len(),
                actual: row_stride,
            });
        }
        if unique_len != total_pts {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "unique_len ({unique_len}) does not match total range points ({total_pts})"
                ),
            });
        }
        if let Some(&bad) = map.iter().find(|&&u| u >= total_pts) {
            return Err(DecodeError::InvalidData {
                msg: format!("gather_map index {bad} out of bounds for unique_len={total_pts}"),
            });
        }
    } else if row_stride < total_pts {
        return Err(DecodeError::BufferTooSmall {
            expected: total_pts,
            actual: row_stride,
        });
    }

    let needed =
        msg_indices
            .len()
            .checked_mul(row_stride)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "batch range decode buffer size overflow".to_string(),
            })?;
    if out.len() < needed {
        return Err(DecodeError::BufferTooSmall {
            expected: needed,
            actual: out.len(),
        });
    }

    let is_empty_row = match gather_map {
        None => total_pts == 0 || row_stride == 0,
        Some(map) => map.is_empty() || row_stride == 0,
    };
    if is_empty_row {
        return Ok(());
    }

    for &idx in msg_indices {
        if idx >= metas.len() {
            return Err(DecodeError::InvalidData {
                msg: format!("submessage index {idx} out of range (len={})", metas.len()),
            });
        }
    }

    match out {
        OutputSlice::F32(dst) => decode_ranges_batch_slice(
            file,
            metas,
            orig_indices,
            plans,
            msg_indices,
            row_stride,
            opts,
            ranges,
            gather_map,
            total_pts,
            dst,
        ),
        OutputSlice::F64(dst) => decode_ranges_batch_slice(
            file,
            metas,
            orig_indices,
            plans,
            msg_indices,
            row_stride,
            opts,
            ranges,
            gather_map,
            total_pts,
            dst,
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "simple-packing range unpacker takes bit width, value count, GRIB scaling factors, range specs, and output slice"
)]
pub(crate) fn unpack_simple_ranges(
    packed: &[u8],
    bpv: u8,
    n_vals: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let total_req = validate_ranges(ranges, n_vals, out.len())?;
    if total_req == 0 {
        return Ok(());
    }
    if bpv == 0 {
        fill_prefix(out, total_req, ref_val);
        return Ok(());
    }
    let width = bpv as usize;
    if width > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("simple packing bpv={bpv} exceeds 64"),
        });
    }
    let needed_bits = width
        .checked_mul(n_vals)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "packed bit count overflow".to_string(),
        })?;
    if needed_bits.div_ceil(8) > packed.len() {
        return Err(DecodeError::Truncated {
            offset: packed.len(),
            msg: "packed data shorter than bitsPerValue * numberOfPoints",
        });
    }

    let unit_d = dec_scale == 1.0;
    let mut out_off = 0usize;
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        unpack_simple_range_at(
            packed, 0, r.start, r.len, width, ref_val, bin_scale, dec_scale, unit_d, out_off, out,
        );
        out_off += r.len;
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot-path range unpacker takes pre-hoisted scaling terms, chunk offsets, and output cursor"
)]
#[inline]
fn unpack_simple_range_at(
    chunk: &[u8],
    chunk_start_point: usize,
    point_start: usize,
    count: usize,
    width: usize,
    ref_val: f64,
    bin_scale: f64,
    dec_scale: f64,
    unit_d: bool,
    out_off: usize,
    out: &mut OutputSlice<'_>,
) {
    let chunk_byte_start = (chunk_start_point * width) / 8;
    let mut bit_pos = point_start * width - chunk_byte_start * 8;
    let local_start = point_start - chunk_start_point;

    // Byte-aligned fast paths for 8/16/24/32 bpv
    if (chunk_start_point * width) % 8 == 0 {
        match (width, &mut *out) {
            (8, OutputSlice::F64(dst)) => {
                for (slot, &b) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(&chunk[local_start..local_start + count])
                {
                    let base = (b as f64) * bin_scale + ref_val;
                    *slot = if unit_d { base } else { base * dec_scale };
                }
                return;
            }
            (8, OutputSlice::F32(dst)) => {
                for (slot, &b) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(&chunk[local_start..local_start + count])
                {
                    let base = (b as f64) * bin_scale + ref_val;
                    *slot = (if unit_d { base } else { base * dec_scale }) as f32;
                }
                return;
            }
            (16, OutputSlice::F64(dst)) => {
                let s = local_start * 2;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 2].chunks_exact(2))
                {
                    let raw = u16::from_be_bytes([c[0], c[1]]) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = if unit_d { base } else { base * dec_scale };
                }
                return;
            }
            (16, OutputSlice::F32(dst)) => {
                let s = local_start * 2;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 2].chunks_exact(2))
                {
                    let raw = u16::from_be_bytes([c[0], c[1]]) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = (if unit_d { base } else { base * dec_scale }) as f32;
                }
                return;
            }
            (24, OutputSlice::F64(dst)) => {
                let s = local_start * 3;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 3].chunks_exact(3))
                {
                    let raw = (((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32)) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = if unit_d { base } else { base * dec_scale };
                }
                return;
            }
            (24, OutputSlice::F32(dst)) => {
                let s = local_start * 3;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 3].chunks_exact(3))
                {
                    let raw = (((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32)) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = (if unit_d { base } else { base * dec_scale }) as f32;
                }
                return;
            }
            (32, OutputSlice::F64(dst)) => {
                let s = local_start * 4;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 4].chunks_exact(4))
                {
                    let raw = u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = if unit_d { base } else { base * dec_scale };
                }
                return;
            }
            (32, OutputSlice::F32(dst)) => {
                let s = local_start * 4;
                for (slot, c) in dst[out_off..out_off + count]
                    .iter_mut()
                    .zip(chunk[s..s + count * 4].chunks_exact(4))
                {
                    let raw = u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f64;
                    let base = raw * bin_scale + ref_val;
                    *slot = (if unit_d { base } else { base * dec_scale }) as f32;
                }
                return;
            }
            _ => {}
        }
    }

    match out {
        OutputSlice::F64(dst) => {
            for slot in dst[out_off..out_off + count].iter_mut() {
                let raw = read_bits_unchecked(chunk, bit_pos, width) as f64;
                let base = raw * bin_scale + ref_val;
                *slot = if unit_d { base } else { base * dec_scale };
                bit_pos += width;
            }
        }
        OutputSlice::F32(dst) => {
            for slot in dst[out_off..out_off + count].iter_mut() {
                let raw = read_bits_unchecked(chunk, bit_pos, width) as f64;
                let base = raw * bin_scale + ref_val;
                *slot = (if unit_d { base } else { base * dec_scale }) as f32;
                bit_pos += width;
            }
        }
    }
}

pub(crate) fn unpack_ieee_ranges(
    payload: &[u8],
    precision: u8,
    n_vals: usize,
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let total_req = validate_ranges(ranges, n_vals, out.len())?;
    if total_req == 0 {
        return Ok(());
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
    if payload.len() < n_vals * elem_bytes {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "IEEE float payload shorter than expected element count",
        });
    }

    let mut out_off = 0usize;
    for &r in ranges {
        if r.len == 0 {
            continue;
        }
        let byte_start = r.start * elem_bytes;
        let byte_end = (r.start + r.len) * elem_bytes;
        unpack_ieee_chunk(
            &payload[byte_start..byte_end],
            elem_bytes,
            r.len,
            out_off,
            out,
        );
        out_off += r.len;
    }
    Ok(())
}

#[inline]
fn unpack_ieee_chunk(
    chunk: &[u8],
    elem_bytes: usize,
    count: usize,
    out_off: usize,
    out: &mut OutputSlice<'_>,
) {
    if elem_bytes == 4 {
        for (i, c) in chunk[..count * 4].chunks_exact(4).enumerate() {
            out.set(out_off + i, f32_be(c) as f64);
        }
    } else {
        for (i, c) in chunk[..count * 8].chunks_exact(8).enumerate() {
            out.set(out_off + i, f64_be(c));
        }
    }
}

pub(crate) enum FixedWidthKind {
    Simple {
        hdr_bytes: usize,
        bpv: u8,
        ref_val: f64,
        bin_scale: f64,
        dec_scale: f64,
    },
    Ieee {
        hdr_bytes: usize,
        precision: u8,
    },
}

#[inline]
fn validate_simple_bpv(bpv: u8) -> Result<(), DecodeError> {
    if bpv > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("simple packing bitsPerValue={bpv} exceeds max 64"),
        });
    }
    Ok(())
}

pub(crate) fn inspect_fixed_width_packing(
    edition: u8,
    sec1: Option<&[u8]>,
    data_header: &[u8],
) -> Result<Option<FixedWidthKind>, DecodeError> {
    match edition {
        1 => {
            let s1 = sec1.ok_or(DecodeError::Truncated {
                offset: 0,
                msg: "GRIB1 missing Section 1",
            })?;
            if s1.len() < 28 || data_header.len() < 11 {
                return Err(DecodeError::Truncated {
                    offset: 0,
                    msg: "GRIB1 Section 1 or Section 4 too short",
                });
            }
            let dec_scale = signed2(&s1[26..28]) as i32;
            let data_flag = data_header[3];
            let sh = (data_flag & 0x80) != 0;
            let complex = (data_flag & 0x40) != 0;
            let int_pts = (data_flag & 0x20) != 0;
            let add_flag = (data_flag & 0x10) != 0;
            if sh || complex {
                return Ok(None);
            }
            let bin_scale = signed2(&data_header[4..6]) as i32;
            if bin_scale == -32767 {
                return Ok(None);
            }
            if int_pts && add_flag {
                if data_header.len() < 12 {
                    return Err(DecodeError::Truncated {
                        offset: 0,
                        msg: "GRIB1 grid_ieee Section 4 shorter than 12 bytes",
                    });
                }
                let precision = data_header[11];
                if !matches!(precision, 1 | 2) {
                    return Err(DecodeError::InvalidData {
                        msg: format!("unsupported IEEE precision code {precision}"),
                    });
                }
                return Ok(Some(FixedWidthKind::Ieee {
                    hdr_bytes: 12,
                    precision,
                }));
            }
            if !add_flag {
                let ref_val = ibm_to_f64(u32_be(&data_header[6..10]));
                let bpv = data_header[10];
                validate_simple_bpv(bpv)?;
                return Ok(Some(FixedWidthKind::Simple {
                    hdr_bytes: 11,
                    bpv,
                    ref_val,
                    bin_scale: codes_pow2(bin_scale),
                    dec_scale: codes_pow10(-dec_scale as i64),
                }));
            }
            Ok(None)
        }
        2 => {
            if data_header.len() < 11 {
                return Err(DecodeError::Truncated {
                    offset: 0,
                    msg: "GRIB2 Section 5 shorter than 11 bytes",
                });
            }
            let drt = u16_be(&data_header[9..11]);
            let tpl = &data_header[11..];
            match drt {
                0 => {
                    if tpl.len() < 10 {
                        return Err(DecodeError::Truncated {
                            offset: 0,
                            msg: "GRIB2 Template 5.0 shorter than 10 bytes",
                        });
                    }
                    let ref_val = f32_be(&tpl[0..4]) as f64;
                    let bin_scale = signed2(&tpl[4..6]) as i32;
                    let dec_scale = signed2(&tpl[6..8]) as i32;
                    let bpv = tpl[8];
                    validate_simple_bpv(bpv)?;
                    Ok(Some(FixedWidthKind::Simple {
                        hdr_bytes: 5,
                        bpv,
                        ref_val,
                        bin_scale: codes_pow2(bin_scale),
                        dec_scale: codes_pow10(-dec_scale as i64),
                    }))
                }
                4 => {
                    if tpl.is_empty() {
                        return Err(DecodeError::Truncated {
                            offset: 0,
                            msg: "GRIB2 Template 5.4 missing precision byte",
                        });
                    }
                    let precision = tpl[0];
                    if !matches!(precision, 1 | 2) {
                        return Err(DecodeError::InvalidData {
                            msg: format!("unsupported IEEE precision code {precision}"),
                        });
                    }
                    Ok(Some(FixedWidthKind::Ieee {
                        hdr_bytes: 5,
                        precision,
                    }))
                }
                _ => Ok(None),
            }
        }
        other => Err(DecodeError::InvalidData {
            msg: format!("unsupported GRIB edition {other}"),
        }),
    }
}

/// Plan coalesced Section 7 (GRIB2) or Section 4 BDS (GRIB1) byte ranges for
/// fixed-width Simple (`5.0` / GRIB1) and IEEE (`5.4` / GRIB1) fields, both with and
/// without bitmaps, across grid-point geometries (such as `regular_ll` and `reduced_gg`).
///
/// When a Section 6 (or GRIB1 Section 3) bitmap is present, builds a [`BitmapJumpIndex`],
/// maps physical grid-point ranges through [`BitmapJumpIndex::rank`] into coded-value
/// ranges, and plans only the required coalesced Section 7 / BDS byte spans.
///
/// Returns `Ok(None)` when fixed-width byte slicing is not applicable (e.g., `5.42` CCSDS,
/// `5.2`/`5.3` complex, `5.40`/`5.41`, or spectral grids).
pub fn plan_submessage_byte_ranges(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    ranges: &[RangeSpec],
) -> Result<Option<Vec<SubmessageByteRange>>, DecodeError> {
    plan_submessage_byte_ranges_with_options(data, sub, grid, ranges, DecodeOptions::default())
}

/// Plan byte ranges using explicit [`DecodeOptions`] (e.g. `apply_alternative_row_scan`).
///
/// Maps logical `ranges` through [`logical_to_physical_ranges`] when
/// `opts.apply_alternative_row_scan` is enabled so planned byte slices match
/// [`decode_submessage_sliced_payload`] and [`decode_submessage_sliced_payload_with_bitmap`].
pub fn plan_submessage_byte_ranges_with_options(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    ranges: &[RangeSpec],
    opts: DecodeOptions,
) -> Result<Option<Vec<SubmessageByteRange>>, DecodeError> {
    if grid.grid_type.ends_with("sh") || grid.grid_type.contains("spectral") {
        return Ok(None);
    }

    let kind = match sub.edition {
        1 => {
            let sec1 = sub.sections[1]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 missing Section 1",
                })?
                .slice(data);
            let sec4 = sub.sections[4]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB1 missing Section 4",
                })?
                .slice(data);
            inspect_fixed_width_packing(1, Some(sec1), sec4)?
        }
        2 => {
            let sec5 = sub.sections[5]
                .ok_or(DecodeError::Truncated {
                    offset: sub.msg_offset,
                    msg: "GRIB2 missing Section 5",
                })?
                .slice(data);
            inspect_fixed_width_packing(2, None, sec5)?
        }
        other => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported GRIB edition {other}"),
            });
        }
    };

    let Some(kind) = kind else {
        return Ok(None);
    };

    for &r in ranges {
        if r.start
            .checked_add(r.len)
            .is_none_or(|end| end > grid.number_of_points)
        {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "range [{}..{}) exceeds grid numberOfPoints {}",
                    r.start,
                    r.start.saturating_add(r.len),
                    grid.number_of_points
                ),
            });
        }
    }

    let phys_ranges: Cow<'_, [RangeSpec]> =
        if opts.apply_alternative_row_scan && alt_row_scan_dims(grid).is_some() {
            Cow::Owned(logical_to_physical_ranges(
                ranges,
                grid,
                opts.apply_alternative_row_scan,
            ))
        } else {
            Cow::Borrowed(ranges)
        };
    let bmp_opt = submessage_bitmap(data, sub)?;
    plan_fixed_width_byte_ranges_from_kind(
        &kind,
        bmp_opt.as_ref(),
        grid.number_of_points,
        phys_ranges.as_ref(),
    )
    .map(Some)
}

pub(crate) fn plan_fixed_width_byte_ranges_from_kind(
    kind: &FixedWidthKind,
    bmp_opt: Option<&BitmapRef<'_>>,
    n_points: usize,
    ranges: &[RangeSpec],
) -> Result<Vec<SubmessageByteRange>, DecodeError> {
    let (hdr_bytes, elem_bits) = match *kind {
        FixedWidthKind::Simple { hdr_bytes, bpv, .. } => {
            validate_simple_bpv(bpv)?;
            (hdr_bytes, bpv as usize)
        }
        FixedWidthKind::Ieee {
            hdr_bytes,
            precision,
        } => (hdr_bytes, if precision == 1 { 32 } else { 64 }),
    };

    let mut has_non_empty = false;
    for &r in ranges {
        if r.start.saturating_add(r.len) > n_points {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "range [{}..{}) exceeds grid numberOfPoints {n_points}",
                    r.start,
                    r.start.saturating_add(r.len)
                ),
            });
        }
        if r.len > 0 {
            has_non_empty = true;
        }
    }
    if !has_non_empty {
        return Ok(Vec::new());
    }

    let mut non_empty: Vec<RangeSpec> = Vec::with_capacity(ranges.len());
    if let Some(bmp) = bmp_opt {
        let bmp_idx = BitmapJumpIndex::from_bitmap(bmp, n_points)?;
        for &r in ranges {
            if r.len == 0 {
                continue;
            }
            let c_start = bmp_idx.rank(bmp, r.start);
            let c_end = bmp_idx.rank(bmp, r.start + r.len);
            if c_end > c_start {
                non_empty.push(RangeSpec {
                    start: c_start,
                    len: c_end - c_start,
                });
            }
        }
    } else {
        for &r in ranges {
            if r.len > 0 {
                non_empty.push(r);
            }
        }
    }
    if non_empty.is_empty() {
        return Ok(Vec::new());
    }

    non_empty.sort_unstable_by_key(|r| r.start);

    let mut out = Vec::with_capacity(non_empty.len());
    let mut cur_start = non_empty[0].start;
    let mut cur_end = cur_start + non_empty[0].len;

    for &r in &non_empty[1..] {
        let next_start = r.start;
        let next_end = next_start + r.len;
        let touches = if elem_bits == 0 {
            next_start <= cur_end
        } else {
            let cur_byte_end = (cur_end * elem_bits).div_ceil(8);
            let next_byte_start = (next_start * elem_bits) / 8;
            next_start <= cur_end || next_byte_start <= cur_byte_end
        };
        if touches {
            cur_end = cur_end.max(next_end);
        } else {
            out.push(make_byte_range(hdr_bytes, elem_bits, cur_start, cur_end));
            cur_start = next_start;
            cur_end = next_end;
        }
    }
    out.push(make_byte_range(hdr_bytes, elem_bits, cur_start, cur_end));
    Ok(out)
}

#[inline]
fn make_byte_range(
    hdr_bytes: usize,
    elem_bits: usize,
    start_point: usize,
    end_point: usize,
) -> SubmessageByteRange {
    let point_count = end_point - start_point;
    if elem_bits == 0 {
        return SubmessageByteRange {
            section7_rel_offset: hdr_bytes,
            byte_len: 0,
            start_point,
            point_count,
        };
    }
    let byte_start = (start_point * elem_bits) / 8;
    let byte_end = (end_point * elem_bits).div_ceil(8);
    SubmessageByteRange {
        section7_rel_offset: hdr_bytes + byte_start,
        byte_len: byte_end - byte_start,
        start_point,
        point_count,
    }
}

/// Decode requested `ranges` using ONLY fetched [`SubmessageByteRange`] payload chunks
/// plus message headers (`sec1` for GRIB1, `sec4`/`sec5` in `data_header`), without
/// needing the full Section 7 / Section 4 payload.
#[expect(
    clippy::too_many_arguments,
    reason = "sliced-payload decoder takes edition, headers, grid info, decode options, byte slices, ranges, and output buffer"
)]
pub fn decode_submessage_sliced_payload(
    edition: u8,
    sec1: Option<&[u8]>,
    data_header: &[u8],
    grid: &GridInfo,
    opts: DecodeOptions,
    slices: &[(SubmessageByteRange, &[u8])],
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    decode_submessage_sliced_payload_with_bitmap(
        edition,
        sec1,
        data_header,
        None,
        grid,
        opts,
        slices,
        ranges,
        out,
    )
}

/// Decode requested `ranges` using ONLY fetched [`SubmessageByteRange`] payload chunks,
/// optional Section 6 (GRIB2) / Section 3 (GRIB1) bitmap, and message headers.
#[expect(
    clippy::too_many_arguments,
    reason = "bitmap-aware sliced-payload decoder extends decode_submessage_sliced_payload with an optional bitmap"
)]
pub fn decode_submessage_sliced_payload_with_bitmap(
    edition: u8,
    sec1: Option<&[u8]>,
    data_header: &[u8],
    bitmap: Option<BitmapRef<'_>>,
    grid: &GridInfo,
    opts: DecodeOptions,
    slices: &[(SubmessageByteRange, &[u8])],
    ranges: &[RangeSpec],
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let n_points = grid.number_of_points;
    let total_req = validate_ranges(ranges, n_points, out.len())?;
    if total_req == 0 {
        return Ok(());
    }

    let kind = inspect_fixed_width_packing(edition, sec1, data_header)?.ok_or_else(|| {
        DecodeError::InvalidData {
            msg: "sliced payload decoding only supports Simple (5.0/GRIB1) and IEEE (5.4/GRIB1)"
                .to_string(),
        }
    })?;

    let segs = expand_logical_ranges(ranges, grid, opts.apply_alternative_row_scan);

    if let Some(bmp) = bitmap {
        let bmp_idx = BitmapJumpIndex::from_bitmap(&bmp, n_points)?;
        return decode_segs_with_bitmap(
            &segs,
            &bmp,
            &bmp_idx,
            opts.missing_value,
            out,
            |coded_ranges, coded_out| {
                decode_fixed_width_coded_slices(&kind, slices, coded_ranges, coded_out)
            },
        );
    }

    match kind {
        FixedWidthKind::Simple {
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            ..
        } => {
            validate_simple_bpv(bpv)?;
            if bpv == 0 {
                fill_prefix(out, total_req, ref_val);
                return Ok(());
            }
            let width = bpv as usize;
            let unit_d = dec_scale == 1.0;
            for seg in &segs {
                let (br, chunk) = find_covering_slice(slices, seg.phys_start, seg.len)?;
                let need_end_bits =
                    (seg.phys_start + seg.len) * width - ((br.start_point * width) / 8) * 8;
                if chunk.len() * 8 < need_end_bits {
                    return Err(DecodeError::Truncated {
                        offset: chunk.len(),
                        msg: "sliced Section 7 chunk shorter than expected bit span",
                    });
                }
                unpack_simple_range_at(
                    chunk,
                    br.start_point,
                    seg.phys_start,
                    seg.len,
                    width,
                    ref_val,
                    bin_scale,
                    dec_scale,
                    unit_d,
                    seg.out_offset,
                    out,
                );
                if seg.reverse && seg.len > 1 {
                    out.reverse_range(seg.out_offset, seg.out_offset + seg.len);
                }
            }
        }
        FixedWidthKind::Ieee { precision, .. } => {
            let elem_bytes = if precision == 1 { 4 } else { 8 };
            for seg in &segs {
                let (br, chunk) = find_covering_slice(slices, seg.phys_start, seg.len)?;
                let local_start = (seg.phys_start - br.start_point) * elem_bytes;
                let local_end = local_start + seg.len * elem_bytes;
                if chunk.len() < local_end {
                    return Err(DecodeError::Truncated {
                        offset: chunk.len(),
                        msg: "sliced IEEE chunk shorter than expected byte span",
                    });
                }
                unpack_ieee_chunk(
                    &chunk[local_start..local_end],
                    elem_bytes,
                    seg.len,
                    seg.out_offset,
                    out,
                );
                if seg.reverse && seg.len > 1 {
                    out.reverse_range(seg.out_offset, seg.out_offset + seg.len);
                }
            }
        }
    }

    Ok(())
}

fn decode_fixed_width_coded_slices(
    kind: &FixedWidthKind,
    slices: &[(SubmessageByteRange, &[u8])],
    coded_ranges: &[RangeSpec],
    coded_out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let total_coded = coded_out.len();
    if total_coded == 0 {
        return Ok(());
    }
    match *kind {
        FixedWidthKind::Simple {
            bpv,
            ref_val,
            bin_scale,
            dec_scale,
            ..
        } => {
            validate_simple_bpv(bpv)?;
            if bpv == 0 {
                fill_prefix(coded_out, total_coded, ref_val);
                return Ok(());
            }
            let width = bpv as usize;
            let unit_d = dec_scale == 1.0;
            let mut coded_off = 0usize;
            for &cr in coded_ranges {
                if cr.len == 0 {
                    continue;
                }
                let (br, chunk) = find_covering_slice(slices, cr.start, cr.len)?;
                let need_end_bits =
                    (cr.start + cr.len) * width - ((br.start_point * width) / 8) * 8;
                if chunk.len() * 8 < need_end_bits {
                    return Err(DecodeError::Truncated {
                        offset: chunk.len(),
                        msg: "sliced Section 7 chunk shorter than expected bit span",
                    });
                }
                unpack_simple_range_at(
                    chunk,
                    br.start_point,
                    cr.start,
                    cr.len,
                    width,
                    ref_val,
                    bin_scale,
                    dec_scale,
                    unit_d,
                    coded_off,
                    coded_out,
                );
                coded_off += cr.len;
            }
        }
        FixedWidthKind::Ieee { precision, .. } => {
            let elem_bytes = if precision == 1 { 4 } else { 8 };
            let mut coded_off = 0usize;
            for &cr in coded_ranges {
                if cr.len == 0 {
                    continue;
                }
                let (br, chunk) = find_covering_slice(slices, cr.start, cr.len)?;
                let local_start = (cr.start - br.start_point) * elem_bytes;
                let local_end = local_start + cr.len * elem_bytes;
                if chunk.len() < local_end {
                    return Err(DecodeError::Truncated {
                        offset: chunk.len(),
                        msg: "sliced IEEE chunk shorter than expected byte span",
                    });
                }
                unpack_ieee_chunk(
                    &chunk[local_start..local_end],
                    elem_bytes,
                    cr.len,
                    coded_off,
                    coded_out,
                );
                coded_off += cr.len;
            }
        }
    }
    Ok(())
}

pub(crate) fn find_covering_slice<'a>(
    slices: &'a [(SubmessageByteRange, &'a [u8])],
    phys_start: usize,
    len: usize,
) -> Result<(SubmessageByteRange, &'a [u8]), DecodeError> {
    let phys_end = phys_start + len;
    for &(br, bytes) in slices {
        if br.start_point <= phys_start && phys_end <= br.start_point + br.point_count {
            if bytes.len() < br.byte_len {
                return Err(DecodeError::Truncated {
                    offset: bytes.len(),
                    msg: "fetched slice shorter than SubmessageByteRange.byte_len",
                });
            }
            return Ok((br, bytes));
        }
    }
    Err(DecodeError::InvalidData {
        msg: format!("no fetched byte slice covers point range [{phys_start}..{phys_end})"),
    })
}

#[inline]
pub(crate) fn validate_ranges(
    ranges: &[RangeSpec],
    n_limit: usize,
    out_len: usize,
) -> Result<usize, DecodeError> {
    let mut total = 0usize;
    for &r in ranges {
        let end = r
            .start
            .checked_add(r.len)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "range start + len overflow".to_string(),
            })?;
        if end > n_limit {
            return Err(DecodeError::InvalidData {
                msg: format!("range [{}..{end}) exceeds limit {n_limit}", r.start),
            });
        }
        total = total
            .checked_add(r.len)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "total requested point count overflow".to_string(),
            })?;
    }
    if out_len < total {
        return Err(DecodeError::BufferTooSmall {
            expected: total,
            actual: out_len,
        });
    }
    Ok(total)
}

#[inline]
pub(crate) fn fill_prefix(out: &mut OutputSlice<'_>, len: usize, val: f64) {
    match out {
        OutputSlice::F32(dst) => dst[..len].fill(val as f32),
        OutputSlice::F64(dst) => dst[..len].fill(val),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        append_ccsds_sections_5_6_7, append_complex_sections_5_6_7, encode_grib1_message,
        encode_grib2_message, Grib1EncodeSpec, Grib2EncodeSpec, GridSpec, InputValues, PackingSpec,
        CCSDS_FLAG_DATA_PREPROCESS, CCSDS_FLAG_DATA_SIGNED, CCSDS_FLAG_MSB, CCSDS_FLAG_PAD_RSI,
        CCSDS_FLAG_RESTRICTED, DEFAULT_CCSDS_FLAGS,
    };
    use crate::header::GribFile;
    use gribx_registry::Registry;

    fn assert_bit_exact_f64(actual: &[f64], expected_full: &[f64], ranges: &[RangeSpec]) {
        let mut pos = 0usize;
        let mut max_abs = 0.0_f64;
        for &r in ranges {
            for k in 0..r.len {
                let a = actual[pos + k];
                let e = expected_full[r.start + k];
                if a.is_nan() || e.is_nan() {
                    assert!(
                        a.is_nan() && e.is_nan(),
                        "NaN mismatch at point {}: actual={a}, expected={e}",
                        r.start + k
                    );
                } else {
                    let diff = (a - e).abs();
                    if diff > max_abs {
                        max_abs = diff;
                    }
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "bit mismatch at point {}: actual={a}, expected={e}",
                        r.start + k
                    );
                }
            }
            pos += r.len;
        }
        assert_eq!(pos, actual.len());
        assert_eq!(max_abs, 0.0);
    }

    fn verify_ranges_vs_full(
        data: &[u8],
        sub: &SubmessageRef,
        grid: &GridInfo,
        opts: DecodeOptions,
        ranges: &[RangeSpec],
    ) {
        let n_points = grid.number_of_points;
        let mut full = vec![0.0_f64; n_points];
        let mut full_os = OutputSlice::F64(&mut full);
        decode_submessage(data, sub, grid, opts, &mut full_os).unwrap();

        let plan = build_jump_plan(data, sub, grid).unwrap();
        let total: usize = ranges.iter().map(|r| r.len).sum();
        let mut part = vec![0.0_f64; total];
        let mut part_os = OutputSlice::F64(&mut part);
        decode_grib_ranges(data, sub, grid, Some(&plan), opts, ranges, &mut part_os).unwrap();
        assert_bit_exact_f64(&part, &full, ranges);

        // Also verify plan == None path and f32 output path
        let mut part_no_plan = vec![0.0_f64; total];
        let mut np_os = OutputSlice::F64(&mut part_no_plan);
        decode_grib_ranges(data, sub, grid, None, opts, ranges, &mut np_os).unwrap();
        assert_bit_exact_f64(&part_no_plan, &full, ranges);

        let mut full_f32 = vec![0.0_f32; n_points];
        let mut f32_full_os = OutputSlice::F32(&mut full_f32);
        decode_submessage(data, sub, grid, opts, &mut f32_full_os).unwrap();
        let mut part_f32 = vec![0.0_f32; total];
        let mut f32_part_os = OutputSlice::F32(&mut part_f32);
        decode_grib_ranges(data, sub, grid, Some(&plan), opts, ranges, &mut f32_part_os).unwrap();
        let mut pos = 0usize;
        for &r in ranges {
            for k in 0..r.len {
                let a = part_f32[pos + k];
                let e = full_f32[r.start + k];
                if a.is_nan() || e.is_nan() {
                    assert!(a.is_nan() && e.is_nan());
                } else {
                    assert_eq!(a.to_bits(), e.to_bits());
                }
            }
            pos += r.len;
        }
    }

    fn wrap_grib2_with_sec567(ni: u32, nj: u32, s567: &[u8], scan_mode: u8) -> Vec<u8> {
        let n_points = ni * nj;
        let mut msg = Vec::new();
        msg.extend_from_slice(b"GRIB\0\0\0\x02");
        let len_pos = msg.len();
        msg.extend_from_slice(&0u64.to_be_bytes());
        // Sec 1 (21 bytes)
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 35;
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;
        msg.extend_from_slice(&s1);
        // Sec 3 (72 bytes regular_ll)
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&n_points.to_be_bytes());
        s3[30..34].copy_from_slice(&ni.to_be_bytes());
        s3[34..38].copy_from_slice(&nj.to_be_bytes());
        s3[54] = 0x30;
        s3[71] = scan_mode;
        msg.extend_from_slice(&s3);
        // Sec 4 (34 bytes PDT 0)
        let mut s4 = vec![0u8; 34];
        s4[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4[4] = 4;
        s4[11] = 1;
        s4[18] = 1;
        s4[22] = 100;
        s4[28] = 255;
        msg.extend_from_slice(&s4);
        msg.extend_from_slice(s567);
        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());
        msg
    }

    fn make_grib2_ieee_msg(ni: u32, nj: u32, precision: u8, vals: &[f64]) -> Vec<u8> {
        let mut s567 = Vec::new();
        // Sec 5 (12 bytes Template 5.4)
        let mut s5 = vec![0u8; 12];
        s5[0..4].copy_from_slice(&12u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&(vals.len() as u32).to_be_bytes());
        s5[9..11].copy_from_slice(&4u16.to_be_bytes());
        s5[11] = precision;
        s567.extend_from_slice(&s5);
        // Sec 6 (no bitmap)
        s567.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        // Sec 7
        let elem = if precision == 1 { 4 } else { 8 };
        let s7_len = 5 + vals.len() * elem;
        s567.extend_from_slice(&(s7_len as u32).to_be_bytes());
        s567.push(7);
        for &v in vals {
            if precision == 1 {
                s567.extend_from_slice(&(v as f32).to_be_bytes());
            } else {
                s567.extend_from_slice(&v.to_be_bytes());
            }
        }
        wrap_grib2_with_sec567(ni, nj, &s567, 0)
    }

    fn make_grib2_reduced_gg_simple(pl: &[u32], bpv: u8, vals: &[f64]) -> Vec<u8> {
        let n_points: usize = pl.iter().map(|&v| v as usize).sum();
        assert_eq!(n_points, vals.len());
        let pl_u16: Vec<u16> = pl.iter().map(|&v| v as u16).collect();
        let spec = Grib2EncodeSpec {
            grid: GridSpec::ReducedGg {
                n: (pl.len() / 2) as u32,
                pl: pl_u16,
                lat_first: Some(80.0),
                lon_first: 0.0,
                lat_last: Some(-80.0),
                lon_last: Some(350.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let packing = PackingSpec::Simple {
            bits_per_value: bpv,
            decimal_scale_factor: 1,
        };
        encode_grib2_message(InputValues::F64(vals), &spec, packing).unwrap()
    }

    #[test]
    fn bitmap_jump_index_rank_matches_linear_scan() {
        for &n_points in &[0usize, 1, 7, 8, 63, 64, 65, 130, 500] {
            let need_bytes = n_points.div_ceil(8);
            let mut bytes = vec![0u8; need_bytes];
            let mut expected_valid = vec![false; n_points];
            for i in 0..n_points {
                let set = (i * 7 + 3) % 5 < 2;
                expected_valid[i] = set;
                if set {
                    bytes[i >> 3] |= 1u8 << (7 - (i & 7));
                }
            }
            if n_points > 0 && n_points % 8 != 0 {
                // Deliberately pollute trailing unused bits in final byte to verify masking
                let rem = n_points & 7;
                bytes[need_bytes - 1] |= (1u8 << (8 - rem)) - 1;
            }
            let bmp = BitmapRef { bytes: &bytes };
            let idx = BitmapJumpIndex::from_bitmap(&bmp, n_points).unwrap();
            let mut prefix = 0usize;
            for i in 0..=n_points {
                assert_eq!(idx.rank(&bmp, i), prefix, "n={n_points}, i={i}");
                if i < n_points && expected_valid[i] {
                    prefix += 1;
                }
            }
            assert_eq!(idx.total_valid(), prefix);
            assert_eq!(idx.rank(&bmp, n_points + 100), prefix);
        }
    }

    #[test]
    fn grib1_simple_and_bitmap_and_edge_indices() {
        let ni = 12usize;
        let nj = 10usize;
        let n = ni * nj;
        let mut vals: Vec<f64> = (0..n).map(|i| 240.0 + (i as f64) * 0.37).collect();
        vals[5] = f64::NAN;
        vals[23] = f64::NAN;
        vals[n - 2] = f64::NAN;

        let spec = Grib1EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: ni as u32,
                nj: nj as u32,
                lat_first: 45.0,
                lon_first: 0.0,
                lat_last: -45.0,
                lon_last: 330.0,
                di: Some(30.0),
                dj: Some(10.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib1EncodeSpec::default()
        };
        let msg = encode_grib1_message(InputValues::F64(&vals), &spec, 12, 1).unwrap();
        let gf = GribFile::from_bytes(msg);
        let reg = Registry::global();
        let meta = gf.resolve_all_meta(reg, false, false);
        let sub = &gf.submessages()[0];
        let grid = &meta[0].grid;

        let ranges = [
            RangeSpec { start: 0, len: 1 },
            RangeSpec {
                start: n - 1,
                len: 1,
            },
            RangeSpec { start: 3, len: 10 },
            RangeSpec { start: 7, len: 12 }, // overlapping with 3..13
            RangeSpec { start: 50, len: 0 }, // empty
            RangeSpec {
                start: n - 15,
                len: 15,
            },
        ];
        verify_ranges_vs_full(gf.as_bytes(), sub, grid, DecodeOptions::default(), &ranges);
    }

    #[test]
    fn grib2_simple_5_0_and_ieee_5_4_and_constant() {
        let ni = 16usize;
        let nj = 8usize;
        let n = ni * nj;
        let vals: Vec<f64> = (0..n)
            .map(|i| -50.0 + (i as f64) * 1.125 * if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect();

        // 5.0 non-byte-aligned bpv=11
        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: ni as u32,
                nj: nj as u32,
                lat_first: 70.0,
                lon_first: 0.0,
                lat_last: -70.0,
                lon_last: 337.5,
                di: Some(22.5),
                dj: Some(20.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let packing = PackingSpec::Simple {
            bits_per_value: 11,
            decimal_scale_factor: 1,
        };
        let msg_simple = encode_grib2_message(InputValues::F64(&vals), &spec, packing).unwrap();
        let gf = GribFile::from_bytes(msg_simple);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let ranges = [
            RangeSpec { start: 0, len: 1 },
            RangeSpec { start: 1, len: 7 },
            RangeSpec { start: 5, len: 13 },
            RangeSpec {
                start: n - 1,
                len: 1,
            },
        ];
        verify_ranges_vs_full(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        // 5.0 constant (bpv=0)
        let const_vals = vec![300.25_f64; n];
        let msg_const =
            encode_grib2_message(InputValues::F64(&const_vals), &spec, packing).unwrap();
        let gf_c = GribFile::from_bytes(msg_const);
        let meta_c = gf_c.resolve_all_meta(Registry::global(), false, false);
        verify_ranges_vs_full(
            gf_c.as_bytes(),
            &gf_c.submessages()[0],
            &meta_c[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        // 5.4 IEEE 32-bit and 64-bit
        for prec in [1u8, 2u8] {
            let msg_ieee = make_grib2_ieee_msg(ni as u32, nj as u32, prec, &vals);
            let gf_i = GribFile::from_bytes(msg_ieee);
            let meta_i = gf_i.resolve_all_meta(Registry::global(), false, false);
            verify_ranges_vs_full(
                gf_i.as_bytes(),
                &gf_i.submessages()[0],
                &meta_i[0].grid,
                DecodeOptions::default(),
                &ranges,
            );
        }
    }

    #[test]
    fn grib2_ccsds_5_42_all_modes_single_and_multi_rsi() {
        let ni = 20usize;
        let nj = 16usize;
        let n = ni * nj; // 320 points

        let make_msg = |vals: &[f64], bpv: u8, bs: u8, rsi: u16, flags: u8| {
            let mut s567 = Vec::new();
            append_ccsds_sections_5_6_7(&mut s567, InputValues::F64(vals), bpv, 0, bs, rsi, flags)
                .unwrap();
            wrap_grib2_with_sec567(ni as u32, nj as u32, &s567, 0)
        };

        let ramp_pos: Vec<f64> = (0..n)
            .map(|i| 250.0 + ((i * 7) % 113) as f64 * 0.25)
            .collect();
        let mixed_neg_pos: Vec<f64> = (0..n)
            .map(|i| -40.0 + ((i * 19) % 170) as f64 * 0.5)
            .collect();
        let mut with_bitmap = ramp_pos.clone();
        for i in (0..n).step_by(9) {
            with_bitmap[i] = f64::NAN;
        }
        let const_vals = vec![123.5_f64; n];

        let ranges = [
            RangeSpec { start: 0, len: 1 },
            RangeSpec { start: 17, len: 29 },
            RangeSpec { start: 63, len: 35 }, // crosses RSI boundary when bs=16, rsi=4 (64)
            RangeSpec {
                start: 200,
                len: 45,
            },
            RangeSpec {
                start: n - 1,
                len: 1,
            },
        ];

        // 1. Single-RSI (rsi=128 > total blocks)
        let msg_single = make_msg(&ramp_pos, 12, 16, 128, DEFAULT_CCSDS_FLAGS);
        let gf = GribFile::from_bytes(msg_single);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let plan = build_jump_plan(gf.as_bytes(), &gf.submessages()[0], &meta[0].grid).unwrap();
        assert!(matches!(
            &plan,
            JumpPlan::Ccsds(idx) if idx.rsi_bit_offsets.len() == 1
        ));
        verify_ranges_vs_full(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        // 2. Multi-RSI WITHOUT PAD_RSI (unaligned RSI boundaries!)
        let msg_no_pad = make_msg(&mixed_neg_pos, 12, 16, 3, DEFAULT_CCSDS_FLAGS);
        let gf = GribFile::from_bytes(msg_no_pad);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let plan = build_jump_plan(gf.as_bytes(), &gf.submessages()[0], &meta[0].grid).unwrap();
        if let JumpPlan::Ccsds(ref idx) = plan {
            assert_eq!(idx.rsi_bit_offsets.len(), n.div_ceil(48));
            assert!(idx.rsi_bit_offsets.iter().any(|&b| b % 8 != 0));
        } else {
            panic!("expected JumpPlan::Ccsds");
        }
        verify_ranges_vs_full(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        // 3. Multi-RSI WITH PAD_RSI + zero-run ROS across blocks
        let mut zero_run_vals = vec![50.0_f64; n];
        for i in 120..165 {
            zero_run_vals[i] = 50.0 + (i - 120) as f64;
        }
        let msg_pad = make_msg(
            &zero_run_vals,
            16,
            8,
            4,
            DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_PAD_RSI,
        );
        let gf = GribFile::from_bytes(msg_pad);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let plan = build_jump_plan(gf.as_bytes(), &gf.submessages()[0], &meta[0].grid).unwrap();
        if let JumpPlan::Ccsds(ref idx) = plan {
            assert!(idx.rsi_bit_offsets.iter().all(|&b| b % 8 == 0));
        } else {
            panic!("expected JumpPlan::Ccsds");
        }
        verify_ranges_vs_full(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        // 4. SIGNED + RESTRICTED (4-bit) + unpreprocessed (DATA_PREPROCESS off) + 20-bit DATA_3BYTE
        let modes = [
            (
                12u8,
                CCSDS_FLAG_DATA_SIGNED | CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB,
            ),
            (
                4u8,
                CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB | CCSDS_FLAG_RESTRICTED,
            ),
            (10u8, CCSDS_FLAG_MSB), // no DATA_PREPROCESS
            (20u8, DEFAULT_CCSDS_FLAGS),
        ];
        for (bpv, flags) in modes {
            let msg = make_msg(&mixed_neg_pos, bpv, 16, 4, flags);
            let gf = GribFile::from_bytes(msg);
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            verify_ranges_vs_full(
                gf.as_bytes(),
                &gf.submessages()[0],
                &meta[0].grid,
                DecodeOptions::default(),
                &ranges,
            );
        }

        // 5. Bitmapped CCSDS + Constant CCSDS
        let msg_bmp = make_msg(&with_bitmap, 14, 16, 3, DEFAULT_CCSDS_FLAGS);
        let gf_bmp = GribFile::from_bytes(msg_bmp);
        let meta_bmp = gf_bmp.resolve_all_meta(Registry::global(), false, false);
        verify_ranges_vs_full(
            gf_bmp.as_bytes(),
            &gf_bmp.submessages()[0],
            &meta_bmp[0].grid,
            DecodeOptions::default(),
            &ranges,
        );

        let msg_const = make_msg(&const_vals, 16, 16, 4, DEFAULT_CCSDS_FLAGS);
        let gf_c = GribFile::from_bytes(msg_const);
        let meta_c = gf_c.resolve_all_meta(Registry::global(), false, false);
        verify_ranges_vs_full(
            gf_c.as_bytes(),
            &gf_c.submessages()[0],
            &meta_c[0].grid,
            DecodeOptions::default(),
            &ranges,
        );
    }

    #[test]
    fn grib2_complex_5_2_and_5_3_order1_order2_with_bitmap() {
        let ni = 18usize;
        let nj = 12usize;
        let n = ni * nj;
        let vals: Vec<f64> = (0..n)
            .map(|i| {
                let x = (i as f64) * 0.2;
                260.0 + 30.0 * x.sin() + (i % 7) as f64 * 0.5
            })
            .collect();
        let mut vals_bmp = vals.clone();
        vals_bmp[0] = f64::NAN; // leading missing tests SPD order 1/2 sentinel skip!
        vals_bmp[1] = f64::NAN;
        vals_bmp[45] = f64::NAN;
        vals_bmp[n - 1] = f64::NAN;

        let ranges = [
            RangeSpec { start: 0, len: 1 },
            RangeSpec { start: 10, len: 25 },
            RangeSpec { start: 20, len: 30 }, // overlapping
            RangeSpec {
                start: 150,
                len: 40,
            },
            RangeSpec {
                start: n - 1,
                len: 1,
            },
        ];

        for (label, data_slice, spatial_order) in [
            ("5.2", &vals[..], 0u8),
            ("5.2_bmp", &vals_bmp[..], 0u8),
            ("5.3_o1", &vals[..], 1u8),
            ("5.3_o1_bmp", &vals_bmp[..], 1u8),
            ("5.3_o2", &vals[..], 2u8),
            ("5.3_o2_bmp", &vals_bmp[..], 2u8),
        ] {
            let mut s567 = Vec::new();
            append_complex_sections_5_6_7(
                &mut s567,
                InputValues::F64(data_slice),
                12,
                1,
                spatial_order,
            )
            .unwrap();
            let msg = wrap_grib2_with_sec567(ni as u32, nj as u32, &s567, 0);
            let gf = GribFile::from_bytes(msg);
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            let plan = build_jump_plan(gf.as_bytes(), &gf.submessages()[0], &meta[0].grid).unwrap();
            assert!(
                matches!(plan, JumpPlan::Complex(_)),
                "expected JumpPlan::Complex for {label}"
            );
            verify_ranges_vs_full(
                gf.as_bytes(),
                &gf.submessages()[0],
                &meta[0].grid,
                DecodeOptions::default(),
                &ranges,
            );
        }
    }

    #[test]
    fn alternative_row_scanning_partial_and_full_rows() {
        let ni = 10usize;
        let nj = 6usize;
        let n = ni * nj;
        let vals: Vec<f64> = (0..n).map(|i| 100.0 + i as f64).collect();
        let mut s567 = Vec::new();
        append_ccsds_sections_5_6_7(
            &mut s567,
            InputValues::F64(&vals),
            12,
            0,
            8,
            2,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();
        // scanning_mode = 0x10 -> alternativeRowScanning = true
        let msg = wrap_grib2_with_sec567(ni as u32, nj as u32, &s567, 0x10);
        let gf = GribFile::from_bytes(msg);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        assert!(meta[0].grid.alternative_row_scanning);

        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan: true,
        };
        let ranges = [
            RangeSpec { start: 0, len: 5 },   // partial even row 0
            RangeSpec { start: 10, len: 4 },  // partial odd row 1
            RangeSpec { start: 13, len: 12 }, // crosses odd row 1 -> even row 2
            RangeSpec { start: 30, len: 20 }, // full odd row 3 + full even row 4
            RangeSpec { start: 59, len: 1 },  // last point of odd row 5
        ];
        verify_ranges_vs_full(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            opts,
            &ranges,
        );
    }

    #[test]
    fn submessage_byte_range_plan_and_sliced_decode_regular_and_reduced_gg() {
        // 1. reduced_gg (GRIB2 5.0 with non-byte-aligned 12-bit packing)
        let pl = vec![8u32, 12, 16, 16, 12, 8]; // 72 points
        let n_gg: usize = pl.iter().map(|&v| v as usize).sum();
        let gg_vals: Vec<f64> = (0..n_gg).map(|i| 200.0 + (i as f64) * 0.7).collect();
        let msg_gg = make_grib2_reduced_gg_simple(&pl, 12, &gg_vals);
        let gf_gg = GribFile::from_bytes(msg_gg);
        let meta_gg = gf_gg.resolve_all_meta(Registry::global(), false, false);
        let sub_gg = &gf_gg.submessages()[0];
        let grid_gg = &meta_gg[0].grid;
        assert_eq!(grid_gg.grid_type, "reduced_gg");

        // Request row 1 (8..20), row 2 partial (21..25), adjacent (25..30), and final point (71..72)
        let ranges_gg = [
            RangeSpec { start: 8, len: 12 },
            RangeSpec { start: 21, len: 4 },
            RangeSpec { start: 25, len: 5 },
            RangeSpec {
                start: n_gg - 1,
                len: 1,
            },
        ];
        let planned = plan_submessage_byte_ranges(gf_gg.as_bytes(), sub_gg, grid_gg, &ranges_gg)
            .unwrap()
            .expect("reduced_gg 5.0 without bitmap must return byte ranges");
        // Adjacent 21..25 and 25..30 must coalesce into a single chunk!
        assert_eq!(planned.len(), 3);
        assert_eq!(planned[0].start_point, 8);
        assert_eq!(planned[1].start_point, 21);
        assert_eq!(planned[1].point_count, 9);
        assert_eq!(planned[2].start_point, n_gg - 1);

        let sec7_off = sub_gg.sections[7].unwrap().offset;
        let sec5 = sub_gg.sections[5].unwrap().slice(gf_gg.as_bytes());
        let slices: Vec<(SubmessageByteRange, &[u8])> = planned
            .iter()
            .map(|&br| {
                let s = sec7_off + br.section7_rel_offset;
                (br, &gf_gg.as_bytes()[s..s + br.byte_len])
            })
            .collect();

        let total_gg: usize = ranges_gg.iter().map(|r| r.len).sum();
        let mut sliced_out = vec![0.0_f64; total_gg];
        let mut sliced_os = OutputSlice::F64(&mut sliced_out);
        decode_submessage_sliced_payload(
            2,
            None,
            sec5,
            grid_gg,
            DecodeOptions::default(),
            &slices,
            &ranges_gg,
            &mut sliced_os,
        )
        .unwrap();

        let mut full_gg = vec![0.0_f64; n_gg];
        let mut full_os = OutputSlice::F64(&mut full_gg);
        decode_submessage(
            gf_gg.as_bytes(),
            sub_gg,
            grid_gg,
            DecodeOptions::default(),
            &mut full_os,
        )
        .unwrap();
        assert_bit_exact_f64(&sliced_out, &full_gg, &ranges_gg);

        // 2. GRIB1 Simple without bitmap (regular_ll)
        let n_ll = 48usize;
        let ll_vals: Vec<f64> = (0..n_ll).map(|i| 10.0 + (i as f64) * 0.5).collect();
        let spec_g1 = Grib1EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 8,
                nj: 6,
                lat_first: 25.0,
                lon_first: 0.0,
                lat_last: -25.0,
                lon_last: 315.0,
                di: Some(45.0),
                dj: Some(10.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib1EncodeSpec::default()
        };
        let msg_g1 = encode_grib1_message(InputValues::F64(&ll_vals), &spec_g1, 10, 1).unwrap();
        let gf_g1 = GribFile::from_bytes(msg_g1);
        let meta_g1 = gf_g1.resolve_all_meta(Registry::global(), false, false);
        let sub_g1 = &gf_g1.submessages()[0];
        let grid_g1 = &meta_g1[0].grid;
        let ranges_ll = [
            RangeSpec { start: 9, len: 7 },
            RangeSpec { start: 33, len: 9 },
        ];
        let planned_g1 = plan_submessage_byte_ranges(gf_g1.as_bytes(), sub_g1, grid_g1, &ranges_ll)
            .unwrap()
            .unwrap();
        let sec4_off = sub_g1.sections[4].unwrap().offset;
        let sec1 = sub_g1.sections[1].unwrap().slice(gf_g1.as_bytes());
        let sec4 = sub_g1.sections[4].unwrap().slice(gf_g1.as_bytes());
        let slices_g1: Vec<(SubmessageByteRange, &[u8])> = planned_g1
            .iter()
            .map(|&br| {
                let s = sec4_off + br.section7_rel_offset;
                (br, &gf_g1.as_bytes()[s..s + br.byte_len])
            })
            .collect();
        let mut out_g1 = vec![0.0_f64; 16];
        let mut os_g1 = OutputSlice::F64(&mut out_g1);
        decode_submessage_sliced_payload(
            1,
            Some(sec1),
            sec4,
            grid_g1,
            DecodeOptions::default(),
            &slices_g1,
            &ranges_ll,
            &mut os_g1,
        )
        .unwrap();
        let mut full_g1 = vec![0.0_f64; n_ll];
        let mut full_g1_os = OutputSlice::F64(&mut full_g1);
        decode_submessage(
            gf_g1.as_bytes(),
            sub_g1,
            grid_g1,
            DecodeOptions::default(),
            &mut full_g1_os,
        )
        .unwrap();
        assert_bit_exact_f64(&out_g1, &full_g1, &ranges_ll);

        // 3. GRIB2 5.4 IEEE sliced payload
        let msg_ieee = make_grib2_ieee_msg(8, 6, 2, &ll_vals);
        let gf_ieee = GribFile::from_bytes(msg_ieee);
        let meta_ieee = gf_ieee.resolve_all_meta(Registry::global(), false, false);
        let sub_ieee = &gf_ieee.submessages()[0];
        let grid_ieee = &meta_ieee[0].grid;
        let planned_ieee =
            plan_submessage_byte_ranges(gf_ieee.as_bytes(), sub_ieee, grid_ieee, &ranges_ll)
                .unwrap()
                .unwrap();
        let sec7_ieee_off = sub_ieee.sections[7].unwrap().offset;
        let sec5_ieee = sub_ieee.sections[5].unwrap().slice(gf_ieee.as_bytes());
        let slices_ieee: Vec<(SubmessageByteRange, &[u8])> = planned_ieee
            .iter()
            .map(|&br| {
                let s = sec7_ieee_off + br.section7_rel_offset;
                (br, &gf_ieee.as_bytes()[s..s + br.byte_len])
            })
            .collect();
        let mut out_ieee = vec![0.0_f64; 16];
        let mut os_ieee = OutputSlice::F64(&mut out_ieee);
        decode_submessage_sliced_payload(
            2,
            None,
            sec5_ieee,
            grid_ieee,
            DecodeOptions::default(),
            &slices_ieee,
            &ranges_ll,
            &mut os_ieee,
        )
        .unwrap();
        assert_bit_exact_f64(&out_ieee, &ll_vals, &ranges_ll);

        // 4. Non-fixed-width packings return Ok(None)
        let mut s567_ccsds = Vec::new();
        append_ccsds_sections_5_6_7(
            &mut s567_ccsds,
            InputValues::F64(&ll_vals),
            12,
            0,
            8,
            4,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();
        let msg_ccsds = wrap_grib2_with_sec567(8, 6, &s567_ccsds, 0);
        let gf_ccsds = GribFile::from_bytes(msg_ccsds);
        let meta_ccsds = gf_ccsds.resolve_all_meta(Registry::global(), false, false);
        assert!(plan_submessage_byte_ranges(
            gf_ccsds.as_bytes(),
            &gf_ccsds.submessages()[0],
            &meta_ccsds[0].grid,
            &ranges_ll,
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn full_fallback_and_complex_constant_and_byte_range_exclusions() {
        let ni = 8usize;
        let nj = 6usize;
        let n = ni * nj;
        let spec_ll = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: ni as u32,
                nj: nj as u32,
                lat_first: 25.0,
                lon_first: 0.0,
                lat_last: -25.0,
                lon_last: 315.0,
                di: Some(45.0),
                dj: Some(10.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Grib2EncodeSpec::default()
        };
        let vals: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 2.0).collect();
        let ranges = [
            RangeSpec { start: 30, len: 6 },
            RangeSpec { start: 4, len: 5 },
            RangeSpec { start: 6, len: 8 },
        ];

        // 1. RunLength (5.200) hits JumpPlan::FullFallback and matches decode_submessage bit-exactly
        let msg_rle = encode_grib2_message(
            InputValues::F64(&vals),
            &spec_ll,
            PackingSpec::RunLength {
                bits_per_value: 8,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let gf_rle = GribFile::from_bytes(msg_rle);
        let meta_rle = gf_rle.resolve_all_meta(Registry::global(), false, false);
        let plan_rle = build_jump_plan(
            gf_rle.as_bytes(),
            &gf_rle.submessages()[0],
            &meta_rle[0].grid,
        )
        .unwrap();
        assert!(matches!(plan_rle, JumpPlan::FullFallback));
        verify_ranges_vs_full(
            gf_rle.as_bytes(),
            &gf_rle.submessages()[0],
            &meta_rle[0].grid,
            DecodeOptions::default(),
            &ranges,
        );
        assert!(plan_submessage_byte_ranges(
            gf_rle.as_bytes(),
            &gf_rle.submessages()[0],
            &meta_rle[0].grid,
            &ranges,
        )
        .unwrap()
        .is_none());

        // 2. Constant Complex (5.2 and 5.3 with ngroups == 0) + returns Ok(None) for byte ranges
        let const_vals = vec![288.5_f64; n];
        for order in [0u8, 1, 2] {
            let msg_c = encode_grib2_message(
                InputValues::F64(&const_vals),
                &spec_ll,
                PackingSpec::Complex {
                    bits_per_value: 12,
                    decimal_scale_factor: 0,
                    spatial_diff_order: order,
                },
            )
            .unwrap();
            let gf_c = GribFile::from_bytes(msg_c);
            let meta_c = gf_c.resolve_all_meta(Registry::global(), false, false);
            verify_ranges_vs_full(
                gf_c.as_bytes(),
                &gf_c.submessages()[0],
                &meta_c[0].grid,
                DecodeOptions::default(),
                &ranges,
            );
            assert!(plan_submessage_byte_ranges(
                gf_c.as_bytes(),
                &gf_c.submessages()[0],
                &meta_c[0].grid,
                &ranges,
            )
            .unwrap()
            .is_none());
        }

        // 3. Bitmapped 5.0 and 5.4 must plan coded byte ranges via BitmapJumpIndex::rank() and decode bit-exactly
        let mut bmp_vals = vals.clone();
        bmp_vals[2] = f64::NAN;
        bmp_vals[5] = f64::NAN;
        bmp_vals[31] = f64::NAN;
        for (packing, elem_bits) in [
            (
                PackingSpec::Simple {
                    bits_per_value: 8,
                    decimal_scale_factor: 0,
                },
                8usize,
            ),
            (PackingSpec::Ieee { precision: 2 }, 64usize),
        ] {
            let msg_bmp =
                encode_grib2_message(InputValues::F64(&bmp_vals), &spec_ll, packing).unwrap();
            let gf_bmp = GribFile::from_bytes(msg_bmp);
            let meta_bmp = gf_bmp.resolve_all_meta(Registry::global(), false, false);
            let sub_bmp = &gf_bmp.submessages()[0];
            let planned_bmp =
                plan_submessage_byte_ranges(gf_bmp.as_bytes(), sub_bmp, &meta_bmp[0].grid, &ranges)
                    .unwrap()
                    .expect("bitmapped 5.0/5.4 must support byte range planning");
            let sec7_off = sub_bmp.sections[7].unwrap().offset;
            let sec5 = sub_bmp.sections[5].unwrap().slice(gf_bmp.as_bytes());
            let sec6 = sub_bmp.sections[6].unwrap().slice(gf_bmp.as_bytes());
            let bmp_ref = grib2_bitmap(Some(sec6), 0, gf_bmp.as_bytes().len(), 0)
                .unwrap()
                .unwrap();
            let slices_bmp: Vec<(SubmessageByteRange, &[u8])> = planned_bmp
                .iter()
                .map(|&br| {
                    let s = sec7_off + br.section7_rel_offset;
                    (br, &gf_bmp.as_bytes()[s..s + br.byte_len])
                })
                .collect();
            let total_req: usize = ranges.iter().map(|r| r.len).sum();
            let mut sliced_out = vec![0.0_f64; total_req];
            let mut sliced_os = OutputSlice::F64(&mut sliced_out);
            decode_submessage_sliced_payload_with_bitmap(
                2,
                None,
                sec5,
                Some(bmp_ref),
                &meta_bmp[0].grid,
                DecodeOptions::default(),
                &slices_bmp,
                &ranges,
                &mut sliced_os,
            )
            .unwrap();
            let mut full_out = vec![0.0_f64; n];
            let mut full_os = OutputSlice::F64(&mut full_out);
            decode_submessage(
                gf_bmp.as_bytes(),
                sub_bmp,
                &meta_bmp[0].grid,
                DecodeOptions::default(),
                &mut full_os,
            )
            .unwrap();
            assert_bit_exact_f64(&sliced_out, &full_out, &ranges);
            let fetched_bytes: usize = planned_bmp.iter().map(|br| br.byte_len).sum();
            assert!(fetched_bytes <= (total_req * elem_bits).div_ceil(8) + 8);
        }

        // 4. Spectral 5.50 must return Ok(None) from plan_submessage_byte_ranges
        let spec_sh = Grib2EncodeSpec {
            grid: GridSpec::SphericalHarmonics { j: 4, k: 4, m: 4 },
            ..Grib2EncodeSpec::default()
        };
        let sh_vals = vec![0.5_f64; 30];
        let msg_sh = encode_grib2_message(
            InputValues::F64(&sh_vals),
            &spec_sh,
            PackingSpec::SpectralSimple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let gf_sh = GribFile::from_bytes(msg_sh);
        let meta_sh = gf_sh.resolve_all_meta(Registry::global(), false, false);
        assert!(plan_submessage_byte_ranges(
            gf_sh.as_bytes(),
            &gf_sh.submessages()[0],
            &meta_sh[0].grid,
            &[RangeSpec { start: 0, len: 4 }],
        )
        .unwrap()
        .is_none());

        // 5. Constant bpv=0 regular_ll sliced payload round-trip
        let msg_zero = encode_grib2_message(
            InputValues::F64(&const_vals),
            &spec_ll,
            PackingSpec::Simple {
                bits_per_value: 12,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let gf_z = GribFile::from_bytes(msg_zero);
        let meta_z = gf_z.resolve_all_meta(Registry::global(), false, false);
        let sub_z = &gf_z.submessages()[0];
        let planned_z =
            plan_submessage_byte_ranges(gf_z.as_bytes(), sub_z, &meta_z[0].grid, &ranges)
                .unwrap()
                .unwrap();
        assert!(planned_z.iter().all(|br| br.byte_len == 0));
        let sec5_z = sub_z.sections[5].unwrap().slice(gf_z.as_bytes());
        let slices_z: Vec<(SubmessageByteRange, &[u8])> =
            planned_z.iter().map(|&br| (br, &[][..])).collect();
        let total_z: usize = ranges.iter().map(|r| r.len).sum();
        let mut out_z = vec![0.0_f64; total_z];
        let mut os_z = OutputSlice::F64(&mut out_z);
        decode_submessage_sliced_payload(
            2,
            None,
            sec5_z,
            &meta_z[0].grid,
            DecodeOptions::default(),
            &slices_z,
            &ranges,
            &mut os_z,
        )
        .unwrap();
        assert_bit_exact_f64(&out_z, &const_vals, &ranges);

        // 6. CCSDS RESTRICTED 1-bit & 2-bit + 32-bit + decimal_scale_factor != 0
        let tiny_vals: Vec<f64> = (0..64).map(|i| (i % 2) as f64 * 0.5).collect();
        for (bpv, dec_scale, flags) in [
            (
                1u8,
                1i16,
                CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB | CCSDS_FLAG_RESTRICTED,
            ),
            (
                2u8,
                -1i16,
                CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB | CCSDS_FLAG_RESTRICTED,
            ),
            (32u8, 2i16, CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB),
        ] {
            let mut s567 = Vec::new();
            append_ccsds_sections_5_6_7(
                &mut s567,
                InputValues::F64(&tiny_vals),
                bpv,
                dec_scale,
                8,
                2,
                flags,
            )
            .unwrap();
            let msg = wrap_grib2_with_sec567(8, 8, &s567, 0);
            let gf = GribFile::from_bytes(msg);
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            verify_ranges_vs_full(
                gf.as_bytes(),
                &gf.submessages()[0],
                &meta[0].grid,
                DecodeOptions::default(),
                &[RangeSpec { start: 3, len: 25 }],
            );
        }
    }

    fn run_eccodes_python(script: &str, stdin_bytes: &[u8]) -> Option<Vec<u8>> {
        crate::test_support::run_eccodes_python(script, stdin_bytes)
    }

    #[test]
    fn optional_eccodes_jump_crosscheck() {
        let ni = 16usize;
        let nj = 12usize;
        let n = ni * nj;
        let vals: Vec<f64> = (0..n).map(|i| 250.0 + (i as f64) * 0.31).collect();
        let mut s567 = Vec::new();
        append_ccsds_sections_5_6_7(
            &mut s567,
            InputValues::F64(&vals),
            12,
            0,
            16,
            3,
            DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_PAD_RSI,
        )
        .unwrap();
        let msg = wrap_grib2_with_sec567(ni as u32, nj as u32, &s567, 0);

        let py = "import sys, eccodes as ec
gid = ec.codes_new_from_message(sys.stdin.buffer.read())
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
for v in vals:
    print(repr(float(v)))";
        let Some(stdout) = run_eccodes_python(py, &msg) else {
            return;
        };
        let ec_vals: Vec<f64> = String::from_utf8(stdout)
            .unwrap()
            .lines()
            .map(|l| l.trim().parse::<f64>().unwrap())
            .collect();
        assert_eq!(ec_vals.len(), n);

        let gf = GribFile::from_bytes(msg);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let ranges = [
            RangeSpec { start: 0, len: 10 },
            RangeSpec { start: 45, len: 30 },
            RangeSpec {
                start: 150,
                len: 42,
            },
        ];
        let plan = build_jump_plan(gf.as_bytes(), &gf.submessages()[0], &meta[0].grid).unwrap();
        let mut part = vec![0.0_f64; 82];
        let mut os = OutputSlice::F64(&mut part);
        decode_grib_ranges(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            Some(&plan),
            DecodeOptions::default(),
            &ranges,
            &mut os,
        )
        .unwrap();
        assert_bit_exact_f64(&part, &ec_vals, &ranges);
    }

    #[test]
    fn decode_ranges_batch_and_gather_edge_cases() {
        let ni = 4usize;
        let nj = 3usize;
        let vals0: Vec<f64> = (0..12).map(|i| 100.0 + i as f64).collect();
        let vals1: Vec<f64> = (0..12).map(|i| 200.0 + i as f64).collect();
        let make_msg = |vals: &[f64]| -> Vec<u8> {
            let mut s = Vec::new();
            crate::encode::append_grib2_sections_5_6_7(
                &mut s,
                InputValues::F64(vals),
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
                Some(ni as u32),
                Some(nj as u32),
            )
            .unwrap();
            wrap_grib2_with_sec567(ni as u32, nj as u32, &s, 0)
        };
        let mut blob = make_msg(&vals0);
        blob.extend_from_slice(&make_msg(&vals1));
        let gf = GribFile::from_bytes(blob);
        let metas = gf.resolve_all_meta(Registry::global(), false, false);
        let plans = vec![OnceLock::new(), OnceLock::new()];
        let opts = DecodeOptions::default();

        // Empty msg_indices and zero total_pts edge cases
        let mut empty_buf = Vec::<f64>::new();
        decode_ranges_batch(
            &gf,
            &metas,
            None,
            &plans,
            &[],
            0,
            opts,
            &[],
            None,
            0,
            &mut OutputSlice::F64(&mut empty_buf),
        )
        .unwrap();
        decode_ranges_batch(
            &gf,
            &metas,
            None,
            &plans,
            &[0, 1],
            0,
            opts,
            &[],
            Some(&[]),
            0,
            &mut OutputSlice::F64(&mut empty_buf),
        )
        .unwrap();

        // Single-row identity decode (no Rayon spawn)
        let ranges = [
            RangeSpec { start: 2, len: 2 },
            RangeSpec { start: 7, len: 1 },
        ];
        let mut row1 = [0.0_f32; 3];
        decode_ranges_batch(
            &gf,
            &metas,
            None,
            &plans,
            &[1],
            3,
            opts,
            &ranges,
            None,
            0,
            &mut OutputSlice::F32(&mut row1),
        )
        .unwrap();
        assert_eq!(row1, [202.0_f32, 203.0, 207.0]);

        // Multi-row gather_map scatter with duplicate indices (f64)
        let gather = [2usize, 0, 2, 1];
        let mut out = [0.0_f64; 8];
        decode_ranges_batch(
            &gf,
            &metas,
            None,
            &plans,
            &[0, 1],
            4,
            opts,
            &ranges,
            Some(&gather),
            3,
            &mut OutputSlice::F64(&mut out),
        )
        .unwrap();
        assert_eq!(
            out,
            [107.0, 102.0, 107.0, 103.0, 207.0, 202.0, 207.0, 203.0]
        );
    }

    #[test]
    fn ccsds_se_pair_lut_matches_triangular_math() {
        for m in 0u32..=90 {
            let m64 = m as u64;
            let mut s = ((((8.0 * (m64 as f64) + 1.0).sqrt()) - 1.0) * 0.5) as u64;
            while (s + 1) * (s + 2) / 2 <= m64 {
                s += 1;
            }
            while s * (s + 1) / 2 > m64 {
                s -= 1;
            }
            let b = (m64 - s * (s + 1) / 2) as u32;
            let a = (s - b as u64) as u32;
            assert_eq!(
                decode_second_extension_pair(m),
                (a, b),
                "LUT mismatch m={m}"
            );
        }
    }

    #[test]
    fn ccsds_bit_reader_matches_scan_bits_and_eof() {
        let mut data = Vec::new();
        // Mix of unary zeros across 64-bit boundaries, non-zero patterns, and trailing zeros.
        data.extend_from_slice(&[0x00; 9]);
        data.push(0x80); // 72 zeros + 1 bit -> unary = 72
        data.extend_from_slice(&[
            0xaa, 0x55, 0x0f, 0xf0, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf1,
        ]);

        let mut fast = CcsdsBitReader::new(&data);
        let mut slow = ScanBits::new(&data);

        assert_eq!(fast.read_unary().unwrap(), slow.read_unary().unwrap());
        for w in [1usize, 3, 7, 13, 16, 29, 5] {
            assert_eq!(fast.read_u32(w).unwrap(), slow.read_u32(w).unwrap());
        }
        fast.align_to_byte();
        slow.align_to_byte();
        assert_eq!(fast.read_unary().unwrap(), slow.read_unary().unwrap());
        assert_eq!(fast.read_u32(12).unwrap(), slow.read_u32(12).unwrap());

        // Truncated unary & u32 checks
        let trunc = [0x00u8; 3];
        let mut fr = CcsdsBitReader::new(&trunc);
        assert!(matches!(
            fr.read_unary(),
            Err(DecodeError::Truncated { .. })
        ));
        let mut fr2 = CcsdsBitReader::new(&[0xffu8]);
        assert!(matches!(
            fr2.read_u32(9),
            Err(DecodeError::Truncated { .. })
        ));
    }

    #[test]
    fn ccsds_fused_to_output_matches_buffered_decode() {
        for &bpv in &[8u8, 12, 16, 24, 32] {
            let n = 257usize;
            let max_v = if bpv == 32 {
                u32::MAX as u64
            } else {
                (1u64 << bpv) - 1
            };
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    if i < 64 {
                        100.0 // constant zero-block region
                    } else {
                        let raw = ((i as u64 * 2654435761) ^ (i as u64 >> 2)) & max_v;
                        100.0 + (raw as f64) * 0.25
                    }
                })
                .collect();
            let mut s567 = Vec::new();
            crate::encode::append_grib2_sections_5_6_7(
                &mut s567,
                InputValues::F64(&vals),
                PackingSpec::Ccsds {
                    bits_per_value: bpv,
                    decimal_scale_factor: 1,
                    block_size: 16,
                    rsi: 4,
                    flags: crate::encode::DEFAULT_CCSDS_FLAGS,
                },
                None,
                None,
            )
            .unwrap();
            let msg = wrap_grib2_with_sec567(n as u32, 1, &s567, 0);
            let subs = crate::header::scan_bytes(&msg);
            let sec5 = subs[0].sections[5].unwrap().slice(&msg);
            let sec7 = subs[0].sections[7].unwrap().slice(&msg);
            let tpl = &sec5[11..];
            let payload = &sec7[5..];
            let ref_val = f32_be(&tpl[0..4]) as f64;
            let bin_scale = codes_pow2(signed2(&tpl[4..6]) as i32);
            let dec_scale = codes_pow10(-(signed2(&tpl[6..8]) as i32) as i64);
            let flags = tpl[10];
            let block_size = tpl[11];
            let rsi = u16_be(&tpl[12..14]);
            let nbytes = match bpv {
                1..=8 => 1usize,
                9..=16 => 2usize,
                _ => 4usize,
            };

            let mut raw = vec![0u8; n * nbytes];
            decode_ccsds_aec_into(payload, bpv, block_size, rsi, flags, n, &mut raw).unwrap();

            let mut exp_f64 = vec![0.0_f64; n];
            let mut out_exp = OutputSlice::F64(&mut exp_f64);
            write_scaled_ccsds_slice(&raw, nbytes, ref_val, bin_scale, dec_scale, 0, &mut out_exp);

            let mut fused_f64 = vec![0.0_f64; n];
            let mut out_fused = OutputSlice::F64(&mut fused_f64);
            decode_ccsds_aec_to_output(
                payload,
                bpv,
                block_size,
                rsi,
                flags,
                n,
                ref_val,
                bin_scale,
                dec_scale,
                &mut out_fused,
            )
            .unwrap();

            for i in 0..n {
                assert_eq!(
                    fused_f64[i].to_bits(),
                    exp_f64[i].to_bits(),
                    "CCSDS fused f64 mismatch bpv={bpv} idx={i}"
                );
            }

            let mut exp_f32 = vec![0.0_f32; n];
            let mut out_exp32 = OutputSlice::F32(&mut exp_f32);
            write_scaled_ccsds_slice(&raw, nbytes, ref_val, bin_scale, 1.0, 0, &mut out_exp32);
            let mut fused_f32 = vec![0.0_f32; n];
            let mut out_fused32 = OutputSlice::F32(&mut fused_f32);
            decode_ccsds_aec_to_output(
                payload,
                bpv,
                block_size,
                rsi,
                flags,
                n,
                ref_val,
                bin_scale,
                1.0,
                &mut out_fused32,
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(
                    fused_f32[i].to_bits(),
                    exp_f32[i].to_bits(),
                    "CCSDS fused f32 mismatch bpv={bpv} idx={i}"
                );
            }
        }
    }

    #[test]
    fn complex_group_index_rejects_ngroups_exceeding_n_vals() {
        let mut tpl = vec![0u8; 38];
        tpl[20..24].copy_from_slice(&u32::MAX.to_be_bytes());
        for drt in [2u16, 3u16] {
            let err = ComplexGroupIndex::build_with_groups(&tpl, drt, &[], 16).unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));
        }
    }

    #[test]
    fn plan_and_decode_sliced_payload_alternative_row_scanning_with_and_without_bitmap() {
        use crate::decode::{
            decode_submessage_sliced_payload, decode_submessage_sliced_payload_with_bitmap,
        };

        for with_bitmap in [false, true] {
            let ni = 6u32;
            let nj = 4u32;
            let n_pts = (ni * nj) as usize;
            let mut raw_vals: Vec<f64> = (0..n_pts).map(|i| (i as f64) * 1.5 + 2.0).collect();
            if with_bitmap {
                // Mask a couple points on odd row 1 (physical indices 6..12) and row 3 (18..24)
                raw_vals[7] = f64::NAN;
                raw_vals[20] = f64::NAN;
            }
            let spec = Grib2EncodeSpec {
                grid: GridSpec::RegularLl {
                    ni,
                    nj,
                    lat_first: 30.0,
                    lat_last: 0.0,
                    lon_first: 0.0,
                    lon_last: 50.0,
                    di: None,
                    dj: None,
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: true,
                    uv_relative_to_grid: false,
                },
                ..Grib2EncodeSpec::default()
            };
            let msg = encode_grib2_message(
                &raw_vals,
                &spec,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            )
            .unwrap();
            let gf = GribFile::from_bytes(msg);
            let meta = gf.resolve_all_meta(Registry::global(), false, false);
            let sub = &gf.submessages()[0];
            let grid = &meta[0].grid;
            let opts = DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: true,
            };

            // Full reference decode
            let mut full = vec![0.0_f64; n_pts];
            let mut out_full = OutputSlice::F64(&mut full);
            decode_submessage(gf.as_bytes(), sub, grid, opts, &mut out_full).unwrap();

            // Partial odd-row logical slices (row 1 cols 0..3 -> logical 6..9, row 3 cols 2..5 -> logical 20..23)
            let ranges = [
                RangeSpec { start: 6, len: 3 },
                RangeSpec { start: 20, len: 3 },
            ];
            let byte_ranges =
                plan_submessage_byte_ranges_with_options(gf.as_bytes(), sub, grid, &ranges, opts)
                    .unwrap()
                    .expect("simple packing supports byte range planning");

            let sec7 = sub.sections[7].unwrap().slice(gf.as_bytes());
            let sec5 = sub.sections[5].unwrap().slice(gf.as_bytes());
            let slices: Vec<(SubmessageByteRange, &[u8])> = byte_ranges
                .iter()
                .map(|&br| {
                    (
                        br,
                        &sec7[br.section7_rel_offset..br.section7_rel_offset + br.byte_len],
                    )
                })
                .collect();

            let mut sliced_out = vec![0.0_f64; 6];
            let mut out_sliced = OutputSlice::F64(&mut sliced_out);
            if with_bitmap {
                let bmp = submessage_bitmap(gf.as_bytes(), sub).unwrap();
                decode_submessage_sliced_payload_with_bitmap(
                    2,
                    None,
                    sec5,
                    bmp,
                    grid,
                    opts,
                    &slices,
                    &ranges,
                    &mut out_sliced,
                )
                .unwrap();
            } else {
                decode_submessage_sliced_payload(
                    2,
                    None,
                    sec5,
                    grid,
                    opts,
                    &slices,
                    &ranges,
                    &mut out_sliced,
                )
                .unwrap();
            }

            let expected = [&full[6..9], &full[20..23]].concat();
            for (i, (got, exp)) in sliced_out.iter().zip(&expected).enumerate() {
                if exp.is_nan() {
                    assert!(
                        got.is_nan(),
                        "with_bitmap={with_bitmap} idx {i}: expected NaN, got {got}"
                    );
                } else {
                    assert_eq!(*got, *exp, "with_bitmap={with_bitmap} idx {i}");
                }
            }
        }
    }

    #[test]
    fn fixed_width_sliced_decoders_reject_bpv_over_64() {
        use crate::decode::decode_submessage_sliced_payload;

        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 4,
                nj: 1,
                lat_first: 10.0,
                lat_last: 10.0,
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
            ..Grib2EncodeSpec::default()
        };
        let mut msg = encode_grib2_message(
            InputValues::F64(&[1.0, 2.0, 3.0, 4.0]),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let gf = GribFile::from_bytes(msg.clone());
        let sub = &gf.submessages()[0];
        let s5_off = sub.sections[5].unwrap().offset;
        let s7_off = sub.sections[7].unwrap().offset;
        // Patch Template 5.0 bitsPerValue to 65 and enlarge Section 7 payload to >= 33 bytes
        msg[s5_off + 19] = 65;
        let mut patched = Vec::new();
        patched.extend_from_slice(&msg[..s7_off]);
        let new_s7_len = 5 + 33;
        patched.extend_from_slice(&(new_s7_len as u32).to_be_bytes());
        patched.push(7);
        patched.extend_from_slice(&vec![0xAAu8; 33]);
        patched.extend_from_slice(b"7777");
        let total_len = patched.len() as u64;
        patched[8..16].copy_from_slice(&total_len.to_be_bytes());

        let gf_bad = GribFile::from_bytes(patched);
        let meta_bad = gf_bad.resolve_all_meta(Registry::global(), false, false);
        let sub_bad = &gf_bad.submessages()[0];
        let grid_bad = &meta_bad[0].grid;
        let ranges = [RangeSpec { start: 0, len: 4 }];
        let opts = DecodeOptions::default();

        assert!(matches!(
            plan_submessage_byte_ranges_with_options(
                gf_bad.as_bytes(),
                sub_bad,
                grid_bad,
                &ranges,
                opts,
            ),
            Err(DecodeError::InvalidData { .. })
        ));

        let sec5_bad = sub_bad.sections[5].unwrap().slice(gf_bad.as_bytes());
        let sec7_bad = sub_bad.sections[7].unwrap().slice(gf_bad.as_bytes());
        let fake_slices = [(
            SubmessageByteRange {
                section7_rel_offset: 0,
                byte_len: sec7_bad.len() - 5,
                start_point: 0,
                point_count: 4,
            },
            &sec7_bad[5..],
        )];
        let mut out = vec![0.0_f64; 4];
        let mut os = OutputSlice::F64(&mut out);
        assert!(matches!(
            decode_submessage_sliced_payload(
                2,
                None,
                sec5_bad,
                grid_bad,
                opts,
                &fake_slices,
                &ranges,
                &mut os,
            ),
            Err(DecodeError::InvalidData { .. })
        ));

        // GRIB1 simple header with bpv=65
        let g1_sec1 = vec![0u8; 28];
        let mut g1_hdr = vec![0u8; 11];
        g1_hdr[10] = 65;
        let mut os1 = OutputSlice::F64(&mut out);
        assert!(matches!(
            decode_submessage_sliced_payload(
                1,
                Some(&g1_sec1),
                &g1_hdr,
                grid_bad,
                opts,
                &fake_slices,
                &ranges,
                &mut os1,
            ),
            Err(DecodeError::InvalidData { .. })
        ));
    }
}
