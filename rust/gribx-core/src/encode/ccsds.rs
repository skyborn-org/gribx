//! Pure-Rust CCSDS 121.0-B-3 Adaptive Entropy Coding (AEC) and GRIB2 Template `5.42` encoder.

use crate::bitstream::{codes_pow10, codes_pow2};
use crate::decode::{build_ccsds_jump_info_from_capture, JumpInfo};
use crate::encode::common::{
    align_bits_acc, compute_scale_params, quantize_nonneg_u32, scan_slice, write_bits_acc,
    InputFloat, ScaleParams,
};
use crate::encode::packing::{encode_signed2, InputValues};
use crate::error::EncodeError;

/// `ccsdsFlags` bit 0: samples are signed (two's complement).
pub const CCSDS_FLAG_DATA_SIGNED: u8 = 1 << 0;
/// `ccsdsFlags` bit 1: 3-byte packing for 17..=24-bit samples.
pub const CCSDS_FLAG_DATA_3BYTE: u8 = 1 << 1;
/// `ccsdsFlags` bit 2: MSB-first byte order.
pub const CCSDS_FLAG_MSB: u8 = 1 << 2;
/// `ccsdsFlags` bit 3: enable first-order prediction + Rice mapping preprocessing.
pub const CCSDS_FLAG_DATA_PREPROCESS: u8 = 1 << 3;
/// `ccsdsFlags` bit 4: restricted ID table when `bits_per_sample <= 4`.
pub const CCSDS_FLAG_RESTRICTED: u8 = 1 << 4;
/// `ccsdsFlags` bit 5: pad each RSI interval to a byte boundary.
pub const CCSDS_FLAG_PAD_RSI: u8 = 1 << 5;

/// Default GRIB2 Template `5.42` `ccsdsFlags` (`DATA_PREPROCESS | MSB | DATA_3BYTE`).
pub const DEFAULT_CCSDS_FLAGS: u8 =
    CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB | CCSDS_FLAG_DATA_3BYTE;
/// Default CCSDS block size (32 samples per block).
pub const DEFAULT_CCSDS_BLOCK_SIZE: u8 = 32;
/// Default CCSDS reference sample interval (128 blocks per RSI).
pub const DEFAULT_CCSDS_RSI: u16 = 128;

const ROS_BLOCKS: u32 = 5;
const MAX_SECOND_EXT_SUM: u32 = 12;

/// MSB-first bit writer writing directly into a caller-supplied `Vec<u8>`.
struct AecBitWriter<'a> {
    buf: &'a mut Vec<u8>,
    acc: u64,
    bits_in_acc: u8,
}

impl<'a> AecBitWriter<'a> {
    #[inline]
    fn new(buf: &'a mut Vec<u8>) -> Self {
        Self {
            buf,
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, value: u64, nbits: u8) {
        write_bits_acc(self.buf, &mut self.acc, &mut self.bits_in_acc, value, nbits);
    }

    /// Write `zeros` zero bits followed by a single `1` terminating bit.
    #[inline]
    fn write_unary(&mut self, mut zeros: u32) {
        while zeros >= 32 {
            self.write_bits(0, 32);
            zeros -= 32;
        }
        self.write_bits(1, (zeros + 1) as u8);
    }

    #[inline]
    fn align_to_byte(&mut self) {
        align_bits_acc(self.buf, &mut self.acc, &mut self.bits_in_acc);
    }
}

#[inline]
fn sign_extend(raw: u32, bits: u8) -> i64 {
    if bits == 32 {
        return (raw as i32) as i64;
    }
    let shift = 32 - bits as u32;
    (((raw << shift) as i32) >> shift) as i64
}

/// Forward CCSDS 121.0-B-3 first-order prediction + Rice mapping (signed variant).
#[inline(always)]
fn preprocess_signed_step(x_prev: i64, x_curr: i64, signed_min: i64, signed_max: i64) -> u32 {
    let delta = x_curr - x_prev;
    let abs_delta = delta.unsigned_abs();
    let theta = if x_prev < 0 {
        (x_prev - signed_min) as u64
    } else {
        (signed_max - x_prev) as u64
    };
    if abs_delta <= theta {
        if delta >= 0 {
            (abs_delta << 1) as u32
        } else {
            ((abs_delta << 1) - 1) as u32
        }
    } else if x_prev < 0 {
        (x_curr - signed_min) as u32
    } else {
        (signed_max - x_curr) as u32
    }
}

/// Forward CCSDS 121.0-B-3 first-order prediction + Rice mapping (unsigned variant).
#[inline(always)]
fn preprocess_unsigned_step(x_prev: i64, x_curr: i64, unsigned_max: u64, med: u64) -> u32 {
    let delta = x_curr - x_prev;
    let abs_delta = delta.unsigned_abs();
    let x_prev_u = x_prev as u64;
    let x_curr_u = x_curr as u64;
    let mask: u64 = if (x_prev_u & med) != 0 {
        unsigned_max
    } else {
        0
    };
    let theta = mask ^ x_prev_u;
    if abs_delta <= theta {
        if delta >= 0 {
            (abs_delta << 1) as u32
        } else {
            ((abs_delta << 1) - 1) as u32
        }
    } else {
        (mask ^ x_curr_u) as u32
    }
}

#[inline]
fn aec_id_len(bits_per_sample: u8, flags: u8) -> u8 {
    let mut id_len = if bits_per_sample > 16 {
        5
    } else if bits_per_sample > 8 {
        4
    } else {
        3
    };
    if (flags & CCSDS_FLAG_RESTRICTED) != 0 && bits_per_sample <= 4 {
        id_len = if bits_per_sample <= 2 { 1 } else { 2 };
    }
    id_len
}

#[inline]
fn second_extension_symbol(a: u32, b: u32) -> Option<u32> {
    let s = a.checked_add(b)?;
    if s > MAX_SECOND_EXT_SUM {
        return None;
    }
    Some(s * (s + 1) / 2 + b)
}

fn second_extension_bit_cost(
    coded: &[u32],
    at_rsi_start: bool,
    prefix_bits: usize,
) -> Option<usize> {
    let mut bits = prefix_bits;
    let mut idx = 0usize;
    if at_rsi_start {
        let m = second_extension_symbol(0, coded[0])?;
        bits += (m as usize) + 1;
        idx = 1;
    }
    while idx < coded.len() {
        let m = second_extension_symbol(coded[idx], coded[idx + 1])?;
        bits += (m as usize) + 1;
        idx += 2;
    }
    Some(bits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockChoice {
    SecondExtension,
    RiceSplit { k: u8 },
    Uncompressed,
}

#[inline]
fn rice_cost(coded: &[u32], base_bits: u64, k: u8) -> u64 {
    let k_u32 = k as u32;
    let mut q_sum = 0u64;
    for &d in coded {
        q_sum += (d >> k_u32) as u64;
    }
    base_bits + (coded.len() as u64) * ((k as u64) + 1) + q_sum
}

#[inline]
fn rice_cost_pair(coded: &[u32], base_bits: u64, k: u8) -> (u64, u64) {
    let k0 = k as u32;
    let k1 = k0 + 1;
    let mut q0 = 0u64;
    let mut q1 = 0u64;
    for &d in coded {
        q0 += (d >> k0) as u64;
        q1 += (d >> k1) as u64;
    }
    let n = coded.len() as u64;
    (
        base_bits + n * ((k as u64) + 1) + q0,
        base_bits + n * ((k as u64) + 2) + q1,
    )
}

fn select_block_choice(
    coded: &[u32],
    at_rsi_start: bool,
    id_len: u8,
    max_id: u32,
    bps: u8,
) -> BlockChoice {
    let ref_bits = if at_rsi_start { bps as u64 } else { 0 };
    let n = coded.len();
    let base_bits = (id_len as u64) + ref_bits;

    let mut best_choice = BlockChoice::Uncompressed;
    let mut best_bits = base_bits + (n as u64) * (bps as u64);

    // Second Extension (id = 0, selector = 1)
    let se_prefix = (base_bits as usize) + 1;
    if let Some(se_bits) = second_extension_bit_cost(coded, at_rsi_start, se_prefix) {
        let se_bits_u64 = se_bits as u64;
        if se_bits_u64 < best_bits {
            best_bits = se_bits_u64;
            best_choice = BlockChoice::SecondExtension;
        }
    }

    // Rice split k in 0..min(max_id - 1, bps)
    let max_k = (max_id - 1).min(bps as u32) as u8;
    if max_k == 0 || coded.is_empty() {
        return best_choice;
    }

    let mut sum_d = 0u64;
    let mut or_d = 0u32;
    for &d in coded {
        sum_d += d as u64;
        or_d |= d;
    }

    let cost0 = base_bits + (n as u64) + sum_d;
    if or_d == 0 {
        if cost0 < best_bits {
            best_choice = BlockChoice::RiceSplit { k: 0 };
        }
        return best_choice;
    }

    let k_bound = (32 - or_d.leading_zeros()) as u8;
    let mut hi = max_k.min(k_bound.max(1)) - 1;
    if hi == 0 {
        if cost0 < best_bits {
            best_choice = BlockChoice::RiceSplit { k: 0 };
        }
        return best_choice;
    }

    // Discrete convexity search on [0..=hi], breaking ties in favor of the smallest k.
    let avg_scaled = ((sum_d as f64) * std::f64::consts::LN_2) / (n as f64);
    let k_est = if avg_scaled <= 1.0 {
        0u8
    } else {
        (avg_scaled.log2().round() as usize).min(hi as usize) as u8
    };

    let mut lo = 0u8;
    if k_est == 0 {
        let c1 = rice_cost(coded, base_bits, 1);
        if cost0 <= c1 {
            if cost0 < best_bits {
                best_choice = BlockChoice::RiceSplit { k: 0 };
            }
            return best_choice;
        }
        lo = 1;
    } else if k_est == hi {
        let (c_prev, c_hi) = rice_cost_pair(coded, base_bits, hi - 1);
        if c_hi < c_prev {
            if c_hi < best_bits {
                best_choice = BlockChoice::RiceSplit { k: hi };
            }
            return best_choice;
        }
        hi -= 1;
    } else {
        let (c_k, c_next) = rice_cost_pair(coded, base_bits, k_est);
        if c_k > c_next {
            lo = k_est + 1;
        } else {
            let c_prev = rice_cost(coded, base_bits, k_est - 1);
            if c_k < c_prev {
                if c_k < best_bits {
                    best_choice = BlockChoice::RiceSplit { k: k_est };
                }
                return best_choice;
            }
            hi = k_est - 1;
        }
    }

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let (cm, cm1) = rice_cost_pair(coded, base_bits, mid);
        if cm > cm1 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    let best_k_cost = if lo == 0 {
        cost0
    } else {
        rice_cost(coded, base_bits, lo)
    };
    if best_k_cost < best_bits {
        best_choice = BlockChoice::RiceSplit { k: lo };
    }
    best_choice
}

#[inline]
fn write_block_ref(writer: &mut AecBitWriter<'_>, ref_sample: Option<(u32, u8)>) {
    if let Some((sample, bps)) = ref_sample {
        writer.write_bits(sample as u64, bps);
    }
}

fn write_zero_run(
    writer: &mut AecBitWriter<'_>,
    id_len: u8,
    ref_sample: Option<(u32, u8)>,
    run: u32,
    ros_run_target: Option<u32>,
) {
    writer.write_bits(0, id_len);
    writer.write_bits(0, 1); // selector = 0 (zero-block)
    write_block_ref(writer, ref_sample);

    let fs = if run < ROS_BLOCKS {
        run - 1
    } else if ros_run_target == Some(run) {
        ROS_BLOCKS - 1
    } else {
        run
    };
    writer.write_unary(fs);
}

fn write_second_extension(
    writer: &mut AecBitWriter<'_>,
    id_len: u8,
    ref_sample: Option<(u32, u8)>,
    coded: &[u32],
    at_rsi_start: bool,
) {
    writer.write_bits(0, id_len);
    writer.write_bits(1, 1); // selector = 1 (second extension)
    write_block_ref(writer, ref_sample);

    let mut idx = 0usize;
    if at_rsi_start {
        #[expect(
            clippy::expect_used,
            reason = "choose_block_mode only selects SecondExtension when every pair maps to a valid symbol"
        )]
        let m = second_extension_symbol(0, coded[0]).expect("validated second extension symbol");
        writer.write_unary(m);
        idx = 1;
    }
    while idx < coded.len() {
        #[expect(
            clippy::expect_used,
            reason = "choose_block_mode only selects SecondExtension when every pair maps to a valid symbol"
        )]
        let m = second_extension_symbol(coded[idx], coded[idx + 1])
            .expect("validated second extension symbol");
        writer.write_unary(m);
        idx += 2;
    }
}

fn write_rice_split(
    writer: &mut AecBitWriter<'_>,
    id_len: u8,
    ref_sample: Option<(u32, u8)>,
    coded: &[u32],
    k: u8,
) {
    let id = (k as u64) + 1;
    writer.write_bits(id, id_len);
    write_block_ref(writer, ref_sample);

    let k_u32 = k as u32;
    for &d in coded {
        writer.write_unary(d >> k_u32);
    }
    if k > 0 {
        let mask = (1u64 << k) - 1;
        for &d in coded {
            writer.write_bits((d as u64) & mask, k);
        }
    }
}

fn write_uncompressed(
    writer: &mut AecBitWriter<'_>,
    id_len: u8,
    max_id: u32,
    ref_sample: Option<(u32, u8)>,
    coded: &[u32],
    bps: u8,
) {
    writer.write_bits(max_id as u64, id_len);
    write_block_ref(writer, ref_sample);
    for &d in coded {
        writer.write_bits(d as u64, bps);
    }
}

struct ZeroRunState {
    run: u32,
    ref_sample: Option<(u32, u8)>,
    ros_target: Option<u32>,
    max_seg: u32,
}

struct StreamingAecEncoder<'a> {
    writer: AecBitWriter<'a>,
    bps: u8,
    bs: usize,
    rsi_usize: usize,
    preprocess: bool,
    signed: bool,
    pad_rsi: bool,
    id_len: u8,
    max_id: u32,
    signed_max: i64,
    signed_min: i64,
    unsigned_max: u64,
    med: u64,
    x_prev: i64,
    block_in_rsi: usize,
    zero_run: Option<ZeroRunState>,
    coded_buf: [u32; 64],
    payload_start: usize,
    rsi_samples: usize,
    num_rsis: usize,
    blocks_emitted: usize,
    rsi_bit_offsets: Option<&'a mut Vec<u64>>,
}

impl<'a> StreamingAecEncoder<'a> {
    fn new(
        out: &'a mut Vec<u8>,
        bits_per_sample: u8,
        block_size: u8,
        rsi: u16,
        flags: u8,
        n_vals: usize,
        mut rsi_bit_offsets: Option<&'a mut Vec<u64>>,
    ) -> Self {
        let payload_start = out.len();
        let bs = block_size as usize;
        let rsi_usize = rsi as usize;
        let rsi_samples = bs.saturating_mul(rsi_usize);
        let num_rsis = if rsi_samples > 0 {
            n_vals.div_ceil(rsi_samples)
        } else {
            0
        };
        if let Some(ref mut offsets) = rsi_bit_offsets {
            offsets.clear();
            if num_rsis > 0 {
                offsets.reserve(num_rsis);
                offsets.push(0u64);
            }
        }
        let preprocess = (flags & CCSDS_FLAG_DATA_PREPROCESS) != 0;
        let signed = (flags & CCSDS_FLAG_DATA_SIGNED) != 0;
        let pad_rsi = (flags & CCSDS_FLAG_PAD_RSI) != 0;
        let id_len = aec_id_len(bits_per_sample, flags);
        let max_id = (1u32 << id_len) - 1;
        let signed_max: i64 = (1i64 << (bits_per_sample - 1)) - 1;
        let signed_min: i64 = -signed_max - 1;
        let unsigned_max: u64 = (1u64 << bits_per_sample) - 1;
        let med: u64 = (unsigned_max >> 1) + 1;
        Self {
            writer: AecBitWriter::new(out),
            bps: bits_per_sample,
            bs,
            rsi_usize,
            preprocess,
            signed,
            pad_rsi,
            id_len,
            max_id,
            signed_max,
            signed_min,
            unsigned_max,
            med,
            x_prev: 0,
            block_in_rsi: 0,
            zero_run: None,
            coded_buf: [0u32; 64],
            payload_start,
            rsi_samples,
            num_rsis,
            blocks_emitted: 0,
            rsi_bit_offsets,
        }
    }

    #[inline]
    fn record_captured_rsi(&mut self, restartable: bool) {
        if let Some(ref mut offsets) = self.rsi_bit_offsets {
            let samples_done = self.blocks_emitted.saturating_mul(self.bs);
            let bit_pos = ((self.writer.buf.len() - self.payload_start) * 8
                + self.writer.bits_in_acc as usize) as u64;
            while offsets.len() < self.num_rsis && samples_done >= offsets.len() * self.rsi_samples
            {
                if samples_done == offsets.len() * self.rsi_samples && restartable {
                    offsets.push(bit_pos);
                } else {
                    offsets.push(u64::MAX);
                }
            }
        }
    }

    #[inline]
    fn flush_zero_run(&mut self) {
        if let Some(zr) = self.zero_run.take() {
            write_zero_run(
                &mut self.writer,
                self.id_len,
                zr.ref_sample,
                zr.run,
                zr.ros_target,
            );
            self.blocks_emitted += zr.run as usize;
            self.block_in_rsi += zr.run as usize;
            if self.block_in_rsi >= self.rsi_usize {
                self.block_in_rsi %= self.rsi_usize;
                if self.pad_rsi {
                    self.writer.align_to_byte();
                }
            }
            let restartable = self.block_in_rsi == 0 || !self.pad_rsi;
            self.record_captured_rsi(restartable);
        }
    }

    #[inline(always)]
    fn preprocess_slice(&mut self, src: &[u32], mut xp: i64) -> (i64, bool) {
        let mut acc_or = 0u32;
        if self.signed {
            let signed_min = self.signed_min;
            let signed_max = self.signed_max;
            let bps = self.bps;
            for (dst, &s) in self.coded_buf[..src.len()].iter_mut().zip(src) {
                let xc = sign_extend(s, bps);
                let d = preprocess_signed_step(xp, xc, signed_min, signed_max);
                *dst = d;
                acc_or |= d;
                xp = xc;
            }
        } else {
            let unsigned_max = self.unsigned_max;
            let med = self.med;
            for (dst, &s) in self.coded_buf[..src.len()].iter_mut().zip(src) {
                let xc = s as i64;
                let d = preprocess_unsigned_step(xp, xc, unsigned_max, med);
                *dst = d;
                acc_or |= d;
                xp = xc;
            }
        }
        (xp, acc_or == 0)
    }

    /// Encode one block of `chunk.len()` (`1..=bs`) quantized samples on the stack.
    #[inline]
    fn push_block(&mut self, chunk: &[u32]) {
        debug_assert!(!chunk.is_empty() && chunk.len() <= self.bs);

        let cur_block_in_rsi = if let Some(ref zr) = self.zero_run {
            self.block_in_rsi + zr.run as usize
        } else {
            self.block_in_rsi
        };
        let at_rsi_start = self.preprocess && (cur_block_in_rsi % self.rsi_usize) == 0;
        let target_coded = if at_rsi_start { self.bs - 1 } else { self.bs };

        let (all_zero, ref_sample) = if at_rsi_start {
            let raw = chunk[0];
            let xp0 = if self.signed {
                sign_extend(raw, self.bps)
            } else {
                raw as i64
            };
            let n_tail = chunk.len() - 1;
            let (xp, zero_ok) = self.preprocess_slice(&chunk[1..], xp0);
            self.x_prev = xp;
            if n_tail < target_coded {
                self.coded_buf[n_tail..target_coded].fill(0);
            }
            (zero_ok, Some(raw))
        } else if self.preprocess {
            let n = chunk.len();
            let (xp, zero_ok) = self.preprocess_slice(chunk, self.x_prev);
            self.x_prev = xp;
            if n < target_coded {
                self.coded_buf[n..target_coded].fill(0);
            }
            (zero_ok, None)
        } else {
            let n = chunk.len();
            let mut acc_or = 0u32;
            for (dst, &s) in self.coded_buf[..n].iter_mut().zip(chunk) {
                *dst = s;
                acc_or |= s;
            }
            if n < target_coded {
                self.coded_buf[n..target_coded].fill(0);
            }
            (acc_or == 0, None)
        };

        if all_zero {
            if let Some(ref mut zr) = self.zero_run {
                zr.run += 1;
                if zr.run == zr.max_seg {
                    self.flush_zero_run();
                }
                return;
            }

            let (max_seg, ros_target) = if self.block_in_rsi < self.rsi_usize {
                let seg = (self.rsi_usize - self.block_in_rsi).min(64 - (self.block_in_rsi % 64));
                (seg as u32, Some(seg as u32))
            } else {
                (64u32, None)
            };
            let zr = ZeroRunState {
                run: 1,
                ref_sample: ref_sample.map(|r| (r, self.bps)),
                ros_target,
                max_seg,
            };
            let flush_now = zr.run == zr.max_seg;
            self.zero_run = Some(zr);
            if flush_now {
                self.flush_zero_run();
            }
            return;
        }

        self.flush_zero_run();

        let ref_pair = ref_sample.map(|r| (r, self.bps));
        let coded = &self.coded_buf[..target_coded];
        match select_block_choice(coded, at_rsi_start, self.id_len, self.max_id, self.bps) {
            BlockChoice::SecondExtension => {
                write_second_extension(
                    &mut self.writer,
                    self.id_len,
                    ref_pair,
                    coded,
                    at_rsi_start,
                );
            }
            BlockChoice::RiceSplit { k } => {
                write_rice_split(&mut self.writer, self.id_len, ref_pair, coded, k);
            }
            BlockChoice::Uncompressed => {
                write_uncompressed(
                    &mut self.writer,
                    self.id_len,
                    self.max_id,
                    ref_pair,
                    coded,
                    self.bps,
                );
            }
        }

        self.blocks_emitted += 1;
        self.block_in_rsi += 1;
        if self.block_in_rsi >= self.rsi_usize {
            self.block_in_rsi = 0;
            if self.pad_rsi {
                self.writer.align_to_byte();
            }
        }
        let restartable = self.block_in_rsi == 0 || !self.pad_rsi;
        self.record_captured_rsi(restartable);
    }

    #[inline]
    fn finish(mut self) {
        self.flush_zero_run();
        self.writer.align_to_byte();
    }
}

fn validate_aec_params(
    samples: &[u32],
    bits_per_sample: u8,
    block_size: u8,
    rsi: u16,
) -> Result<(), EncodeError> {
    if !(1..=32).contains(&bits_per_sample) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("CCSDS bits_per_sample={bits_per_sample} must be in 1..=32"),
        });
    }
    if !matches!(block_size, 8 | 16 | 32 | 64) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("CCSDS block_size={block_size} must be 8, 16, 32, or 64"),
        });
    }
    if rsi == 0 {
        return Err(EncodeError::InvalidParameter {
            msg: "CCSDS rsi must be >= 1".to_string(),
        });
    }
    if bits_per_sample < 32 {
        let max_sample = (1u32 << bits_per_sample) - 1;
        if let Some((idx, &val)) = samples.iter().enumerate().find(|&(_, &v)| v > max_sample) {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "sample[{idx}]={val} exceeds bits_per_sample={bits_per_sample} max ({max_sample})"
                ),
            });
        }
    }
    Ok(())
}

/// Encode integer samples into a CCSDS 121.0-B-3 Adaptive Entropy Coding (AEC) bitstream.
pub fn encode_ccsds_aec(
    samples: &[u32],
    bits_per_sample: u8,
    block_size: u8,
    rsi: u16,
    flags: u8,
) -> Result<Vec<u8>, EncodeError> {
    validate_aec_params(samples, bits_per_sample, block_size, rsi)?;
    if samples.is_empty() {
        return Ok(Vec::new());
    }

    let est_bytes = samples
        .len()
        .saturating_mul(bits_per_sample as usize)
        .div_ceil(8)
        + samples.len().div_ceil(block_size as usize);
    let mut out = Vec::with_capacity(est_bytes);
    let mut enc = StreamingAecEncoder::new(
        &mut out,
        bits_per_sample,
        block_size,
        rsi,
        flags,
        samples.len(),
        None,
    );
    for chunk in samples.chunks(block_size as usize) {
        enc.push_block(chunk);
    }
    enc.finish();
    Ok(out)
}

// ---------------------------------------------------------------------------
// GRIB2 Template 5.42 quantization & Section 5 / 6 / 7 assembly
// ---------------------------------------------------------------------------

fn stream_quantized_ccsds<T: InputFloat>(
    out: &mut Vec<u8>,
    slice: &[T],
    has_nan: bool,
    n_coded: usize,
    sp: &ScaleParams,
    block_size: u8,
    rsi: u16,
    ccsds_flags: u8,
    rsi_bit_offsets: Option<&mut Vec<u64>>,
) {
    let ref_f64 = sp.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int_u64 = (1u64 << sp.bpv) - 1;
    let max_int_f = max_int_u64 as f64;
    let max_int = max_int_u64 as u32;
    let bs = block_size as usize;

    let mut enc = StreamingAecEncoder::new(
        out,
        sp.bpv,
        block_size,
        rsi,
        ccsds_flags,
        n_coded,
        rsi_bit_offsets,
    );
    let mut block_buf = [0u32; 64];

    if !has_nan {
        if sp.dec_scale == 0 {
            for chunk in slice.chunks(bs) {
                let len = chunk.len();
                for (dst, &v) in block_buf[..len].iter_mut().zip(chunk) {
                    *dst =
                        quantize_nonneg_u32((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int);
                }
                enc.push_block(&block_buf[..len]);
            }
        } else {
            let d_factor = 10.0_f64.powi(sp.dec_scale as i32);
            for chunk in slice.chunks(bs) {
                let len = chunk.len();
                for (dst, &v) in block_buf[..len].iter_mut().zip(chunk) {
                    *dst = quantize_nonneg_u32(
                        (v.as_f64() * d_factor - ref_f64) * inv_bin,
                        max_int_f,
                        max_int,
                    );
                }
                enc.push_block(&block_buf[..len]);
            }
        }
    } else if sp.dec_scale == 0 {
        let mut fill = 0usize;
        for &v in slice {
            if v.is_nan_val() {
                continue;
            }
            block_buf[fill] =
                quantize_nonneg_u32((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int);
            fill += 1;
            if fill == bs {
                enc.push_block(&block_buf[..bs]);
                fill = 0;
            }
        }
        if fill > 0 {
            enc.push_block(&block_buf[..fill]);
        }
    } else {
        let d_factor = 10.0_f64.powi(sp.dec_scale as i32);
        let mut fill = 0usize;
        for &v in slice {
            if v.is_nan_val() {
                continue;
            }
            block_buf[fill] = quantize_nonneg_u32(
                (v.as_f64() * d_factor - ref_f64) * inv_bin,
                max_int_f,
                max_int,
            );
            fill += 1;
            if fill == bs {
                enc.push_block(&block_buf[..bs]);
                fill = 0;
            }
        }
        if fill > 0 {
            enc.push_block(&block_buf[..fill]);
        }
    }

    enc.finish();
}

fn append_section6_direct<T: InputFloat>(out: &mut Vec<u8>, slice: &[T], has_nan: bool) {
    if !has_nan {
        out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        return;
    }
    let bmp_bytes = slice.len().div_ceil(8);
    let sec_len = 6 + bmp_bytes;
    let start = out.len();
    out.resize(start + sec_len, 0);
    let sec6 = &mut out[start..start + sec_len];
    sec6[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec6[4] = 6;
    sec6[5] = 0;
    for (i, &v) in slice.iter().enumerate() {
        if !v.is_nan_val() {
            sec6[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
        }
    }
}

fn append_section5_template42(
    out: &mut Vec<u8>,
    n_coded: usize,
    sp: &ScaleParams,
    ccsds_flags: u8,
    block_size: u8,
    rsi: u16,
) -> Result<(), EncodeError> {
    let n_coded_u32 = u32::try_from(n_coded).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("coded point count {n_coded} exceeds u32::MAX"),
    })?;
    let start = out.len();
    out.resize(start + 25, 0);
    let sec5 = &mut out[start..start + 25];
    sec5[0..4].copy_from_slice(&25u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&n_coded_u32.to_be_bytes());
    sec5[9..11].copy_from_slice(&42u16.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20] = 0; // original field type = floating point
    sec5[21] = ccsds_flags;
    sec5[22] = block_size;
    sec5[23..25].copy_from_slice(&rsi.to_be_bytes());
    Ok(())
}

/// Encode GRIB2 Sections 5 (Template `5.42` CCSDS/AEC), 6 (NaN bitmap), and 7 directly into `out`.
pub fn append_ccsds_sections_5_6_7(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    block_size: u8,
    rsi: u16,
    ccsds_flags: u8,
) -> Result<(), EncodeError> {
    append_ccsds_sections_5_6_7_with_jump_info(
        out,
        values,
        bits_per_value,
        decimal_scale_factor,
        block_size,
        rsi,
        ccsds_flags,
        None,
    )
}

/// Encode GRIB2 Sections 5 (`5.42`), 6, and 7 directly into `out`, optionally capturing
/// [`JumpInfo`] (exact RSI bit offsets) in a single pass with zero bitstream re-scan.
#[expect(
    clippy::too_many_arguments,
    reason = "CCSDS encoder appends Sections 5-7 using explicit bit depth, decimal scale, AEC block/RSI/flags, and optional JumpInfo output"
)]
pub fn append_ccsds_sections_5_6_7_with_jump_info(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    block_size: u8,
    rsi: u16,
    ccsds_flags: u8,
    jump_out: Option<&mut Option<JumpInfo>>,
) -> Result<(), EncodeError> {
    if bits_per_value > 32 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("CCSDS packing bits_per_value={bits_per_value} exceeds max 32"),
        });
    }
    if !matches!(block_size, 8 | 16 | 32 | 64) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("CCSDS block_size={block_size} must be 8, 16, 32, or 64"),
        });
    }
    if !(1..=4095).contains(&rsi) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("CCSDS reference sample interval rsi={rsi} must be in 1..=4095"),
        });
    }

    let scan = match values {
        InputValues::F32(s) => scan_slice(s)?,
        InputValues::F64(s) => scan_slice(s)?,
    };
    let sp = compute_scale_params(&scan, bits_per_value, decimal_scale_factor, None)?;

    let sec6_len = if scan.has_nan {
        6 + values.len().div_ceil(8)
    } else {
        6
    };
    if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
        out.reserve(25 + sec6_len + 5);
        append_section5_template42(out, scan.n_coded, &sp, ccsds_flags, block_size, rsi)?;
        let sec6_start = out.len();
        match values {
            InputValues::F32(s) => append_section6_direct(out, s, scan.has_nan),
            InputValues::F64(s) => append_section6_direct(out, s, scan.has_nan),
        }
        let sec7_start = out.len();
        out.extend_from_slice(&[0, 0, 0, 5, 7]);
        if let Some(slot) = jump_out {
            *slot = Some(build_ccsds_jump_info_from_capture(
                0,
                0,
                0,
                scan.has_nan.then_some(sec6_start as u64),
                scan.has_nan.then_some(sec6_len as u64),
                (sec7_start + 5) as u64,
                0,
                ccsds_flags,
                sp.bpv,
                block_size as u16,
                rsi,
                scan.n_coded,
                sp.ref_f32 as f64,
                codes_pow2(sp.bin_scale as i32),
                codes_pow10(-(sp.dec_scale as i32) as i64),
                Vec::new(),
            ));
        }
        return Ok(());
    }

    let est_payload =
        (scan.n_coded * sp.bpv as usize).div_ceil(8) + scan.n_coded / (block_size as usize) + 16;
    out.reserve(25 + sec6_len + 5 + est_payload);

    append_section5_template42(out, scan.n_coded, &sp, ccsds_flags, block_size, rsi)?;
    let sec6_start = out.len();
    match values {
        InputValues::F32(s) => append_section6_direct(out, s, scan.has_nan),
        InputValues::F64(s) => append_section6_direct(out, s, scan.has_nan),
    }

    let sec7_start = out.len();
    out.extend_from_slice(&[0, 0, 0, 0, 7]);
    let mut captured_offsets = Vec::new();
    let offsets_opt = jump_out.as_ref().map(|_| &mut captured_offsets);
    match values {
        InputValues::F32(s) => {
            stream_quantized_ccsds(
                out,
                s,
                scan.has_nan,
                scan.n_coded,
                &sp,
                block_size,
                rsi,
                ccsds_flags,
                offsets_opt,
            );
        }
        InputValues::F64(s) => {
            stream_quantized_ccsds(
                out,
                s,
                scan.has_nan,
                scan.n_coded,
                &sp,
                block_size,
                rsi,
                ccsds_flags,
                offsets_opt,
            );
        }
    }
    let sec7_len_usize = out.len() - sec7_start;
    let sec7_len = u32::try_from(sec7_len_usize).map_err(|_| EncodeError::EncodingFailed {
        msg: "CCSDS Section 7 payload exceeds u32::MAX".to_string(),
    })?;
    out[sec7_start..sec7_start + 4].copy_from_slice(&sec7_len.to_be_bytes());
    if let Some(slot) = jump_out {
        *slot = Some(build_ccsds_jump_info_from_capture(
            0,
            0,
            0,
            scan.has_nan.then_some(sec6_start as u64),
            scan.has_nan.then_some(sec6_len as u64),
            (sec7_start + 5) as u64,
            sec7_len_usize.saturating_sub(5) as u64,
            ccsds_flags,
            sp.bpv,
            block_size as u16,
            rsi,
            scan.n_coded,
            sp.ref_f32 as f64,
            codes_pow2(sp.bin_scale as i32),
            codes_pow10(-(sp.dec_scale as i32) as i64),
            captured_offsets,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::codecs::decode_grib2_ccsds;
    use crate::decode::jump::decode_ccsds_aec_into;
    use crate::decode::scanning::BitmapRef;
    use crate::header::SubmessageRef;

    fn decode_aec_to_u32(
        payload: &[u8],
        n_samples: usize,
        bps: u8,
        block_size: u8,
        rsi: u16,
        flags: u8,
    ) -> Vec<u32> {
        let nbytes = match bps {
            1..=8 => 1usize,
            9..=16 => 2usize,
            17..=32 => 4usize,
            _ => unreachable!(),
        };
        let mut raw = vec![0u8; n_samples * nbytes];
        decode_ccsds_aec_into(payload, bps, block_size, rsi, flags, n_samples, &mut raw)
            .expect("decode_ccsds_aec_into failed");
        match nbytes {
            1 => raw.into_iter().map(|b| b as u32).collect(),
            2 => raw
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]) as u32)
                .collect(),
            4 => raw
                .chunks_exact(4)
                .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            _ => unreachable!(),
        }
    }

    fn split_sections_5_6_7(buf: &[u8]) -> (&[u8], &[u8], &[u8]) {
        let s5_len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let s6_off = s5_len;
        let s6_len = u32::from_be_bytes([
            buf[s6_off],
            buf[s6_off + 1],
            buf[s6_off + 2],
            buf[s6_off + 3],
        ]) as usize;
        let s7_off = s6_off + s6_len;
        (&buf[..s5_len], &buf[s6_off..s7_off], &buf[s7_off..])
    }

    fn dummy_sub() -> SubmessageRef {
        SubmessageRef {
            msg_offset: 0,
            msg_len: 0,
            sub_index: 0,
            edition: 2,
            discipline: 0,
            sections: [None; 8],
            md5_grid_section: [0; 16],
        }
    }

    fn decode_sections_f64(buf: &[u8], n_points: usize, missing: f64) -> Vec<f64> {
        let (sec5, sec6, sec7) = split_sections_5_6_7(buf);
        assert_eq!(sec5.len(), 25);
        assert_eq!(sec5[4], 5);
        assert_eq!(u16::from_be_bytes([sec5[9], sec5[10]]), 42);
        let tpl = &sec5[11..];
        let bitmap = if sec6[5] == 0 {
            Some(BitmapRef { bytes: &sec6[6..] })
        } else {
            None
        };
        let payload = &sec7[5..];
        let mut out = vec![0.0_f64; n_points];
        let mut os = OutputSlice::F64(&mut out);
        decode_grib2_ccsds(
            tpl,
            payload,
            &dummy_sub(),
            n_points,
            bitmap,
            missing,
            &mut os,
        )
        .expect("decode_grib2_ccsds failed");
        out
    }

    fn decode_sections_f32(buf: &[u8], n_points: usize, missing: f32) -> Vec<f32> {
        let (sec5, sec6, sec7) = split_sections_5_6_7(buf);
        let tpl = &sec5[11..];
        let bitmap = if sec6[5] == 0 {
            Some(BitmapRef { bytes: &sec6[6..] })
        } else {
            None
        };
        let payload = &sec7[5..];
        let mut out = vec![0.0_f32; n_points];
        let mut os = OutputSlice::F32(&mut out);
        decode_grib2_ccsds(
            tpl,
            payload,
            &dummy_sub(),
            n_points,
            bitmap,
            missing as f64,
            &mut os,
        )
        .expect("decode_grib2_ccsds failed");
        out
    }

    #[test]
    fn aec_roundtrip_all_bpv_ramps_and_noise() {
        for &bpv in &[1u8, 2, 4, 5, 8, 12, 16, 20, 24] {
            let mask = (1u64 << bpv) - 1;
            let n = 137usize; // partial final block + multiple blocks

            // 1. Constant / zero blocks
            let zeros = vec![0u32; n];
            let enc = encode_ccsds_aec(&zeros, bpv, 32, 128, DEFAULT_CCSDS_FLAGS).unwrap();
            assert_eq!(
                decode_aec_to_u32(&enc, n, bpv, 32, 128, DEFAULT_CCSDS_FLAGS),
                zeros,
                "zeros bpv={bpv}"
            );

            let const_val = ((0x1234_5678u64) & mask) as u32;
            let consts = vec![const_val; n];
            let enc = encode_ccsds_aec(&consts, bpv, 32, 128, DEFAULT_CCSDS_FLAGS).unwrap();
            assert_eq!(
                decode_aec_to_u32(&enc, n, bpv, 32, 128, DEFAULT_CCSDS_FLAGS),
                consts,
                "consts bpv={bpv}"
            );

            // 2. Smooth ramp
            let ramp: Vec<u32> = (0..n).map(|i| (((i as u64) * 3) & mask) as u32).collect();
            let enc = encode_ccsds_aec(&ramp, bpv, 32, 128, DEFAULT_CCSDS_FLAGS).unwrap();
            assert_eq!(
                decode_aec_to_u32(&enc, n, bpv, 32, 128, DEFAULT_CCSDS_FLAGS),
                ramp,
                "ramp bpv={bpv}"
            );

            // 3. High-entropy pseudo-random noise (forces uncompressed / large k)
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ (bpv as u64);
            let noise: Vec<u32> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state & mask) as u32
                })
                .collect();
            let enc = encode_ccsds_aec(&noise, bpv, 32, 128, DEFAULT_CCSDS_FLAGS).unwrap();
            assert_eq!(
                decode_aec_to_u32(&enc, n, bpv, 32, 128, DEFAULT_CCSDS_FLAGS),
                noise,
                "noise bpv={bpv}"
            );
        }
    }

    #[test]
    fn aec_restricted_mode_bpv_1_to_4() {
        let flags = DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_RESTRICTED;
        for bpv in [1u8, 2, 3, 4] {
            let mask = (1u32 << bpv) - 1;
            let mut state = 0x1234_abcd_u64 + bpv as u64;
            let samples: Vec<u32> = (0..99)
                .map(|i| {
                    if i < 40 {
                        (i as u32) & mask
                    } else {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        ((state >> 32) as u32) & mask
                    }
                })
                .collect();
            let enc = encode_ccsds_aec(&samples, bpv, 16, 4, flags).unwrap();
            let dec = decode_aec_to_u32(&enc, samples.len(), bpv, 16, 4, flags);
            assert_eq!(dec, samples, "restricted bpv={bpv}");
        }
    }

    #[test]
    fn aec_zero_run_ros_and_multi_rsi_boundaries() {
        // 70 blocks * 8 samples = 560 samples; rsi = 66 blocks so ROS=5 triggers at 64 and
        // crosses into a new RSI at block 66, plus partial final block (+3 samples).
        let mut samples = vec![7u32; 70 * 8 + 3];
        // Put non-zero ramp inside RSI 1 block 67..68 so we test mixed zero-run + non-zero + zero-run
        for i in 0..8 {
            samples[67 * 8 + i] = 7 + i as u32;
        }
        let flags = DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_PAD_RSI;
        let enc = encode_ccsds_aec(&samples, 12, 8, 66, flags).unwrap();
        let dec = decode_aec_to_u32(&enc, samples.len(), 12, 8, 66, flags);
        assert_eq!(dec, samples);
        // Zero-run compression should make this tiny (< 80 bytes for 563 12-bit samples).
        assert!(
            enc.len() < 80,
            "expected strong zero-run compression, got {} bytes",
            enc.len()
        );
    }

    #[test]
    fn aec_second_extension_rsi_start_and_interior() {
        // Small deltas (0, 1, 2) at RSI start and interior trigger Second Extension.
        let mut samples = vec![100u32; 96];
        samples[1] = 101;
        samples[5] = 102;
        samples[6] = 101;
        samples[33] = 101;
        samples[34] = 103;
        samples[35] = 103;
        let enc = encode_ccsds_aec(&samples, 16, 32, 2, DEFAULT_CCSDS_FLAGS).unwrap();
        let dec = decode_aec_to_u32(&enc, samples.len(), 16, 32, 2, DEFAULT_CCSDS_FLAGS);
        assert_eq!(dec, samples);
    }

    #[test]
    fn aec_signed_and_unpreprocessed_modes() {
        // DATA_SIGNED with negative/positive crossings
        let signed_flags = CCSDS_FLAG_DATA_SIGNED | CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_MSB;
        let raw_signed: Vec<u32> = (-64i32..64).map(|v| (v as u32) & 0xff).collect();
        let enc = encode_ccsds_aec(&raw_signed, 8, 16, 4, signed_flags).unwrap();
        let dec = decode_aec_to_u32(&enc, raw_signed.len(), 8, 16, 4, signed_flags);
        assert_eq!(dec, raw_signed);

        // Unpreprocessed mode (DATA_PREPROCESS off)
        let raw_flags = CCSDS_FLAG_MSB;
        let vals: Vec<u32> = (0..100)
            .map(|i| if i < 64 { 0 } else { (i * 7) % 256 })
            .collect();
        let enc = encode_ccsds_aec(&vals, 8, 16, 2, raw_flags).unwrap();
        let dec = decode_aec_to_u32(&enc, vals.len(), 8, 16, 2, raw_flags);
        assert_eq!(dec, vals);
    }

    #[test]
    fn aec_single_sample_and_validation_errors() {
        let single = vec![42u32];
        let enc = encode_ccsds_aec(&single, 8, 32, 128, DEFAULT_CCSDS_FLAGS).unwrap();
        assert_eq!(
            decode_aec_to_u32(&enc, 1, 8, 32, 128, DEFAULT_CCSDS_FLAGS),
            single
        );

        assert!(encode_ccsds_aec(&[0], 0, 32, 128, DEFAULT_CCSDS_FLAGS).is_err());
        assert!(encode_ccsds_aec(&[0], 33, 32, 128, DEFAULT_CCSDS_FLAGS).is_err());
        assert!(encode_ccsds_aec(&[0], 8, 12, 128, DEFAULT_CCSDS_FLAGS).is_err());
        assert!(encode_ccsds_aec(&[0], 8, 32, 0, DEFAULT_CCSDS_FLAGS).is_err());
        assert!(encode_ccsds_aec(&[256], 8, 32, 128, DEFAULT_CCSDS_FLAGS).is_err());
    }

    #[test]
    fn grib2_sections_roundtrip_f32_f64_constant_nan_bitmap() {
        // 1. Constant field -> bpv == 0, sec7 == [0, 0, 0, 5, 7]
        let const_vals = vec![273.15_f64; 100];
        let mut buf = Vec::new();
        append_ccsds_sections_5_6_7(
            &mut buf,
            InputValues::F64(&const_vals),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();
        let (sec5, _, sec7) = split_sections_5_6_7(&buf);
        assert_eq!(sec5[19], 0);
        assert_eq!(sec7, &[0, 0, 0, 5, 7]);
        let dec = decode_sections_f64(&buf, const_vals.len(), f64::NAN);
        for (&a, &b) in const_vals.iter().zip(dec.iter()) {
            assert!((a - b).abs() < 1e-4);
        }

        // 2. All-NaN field
        let all_nan = vec![f64::NAN; 50];
        buf.clear();
        append_ccsds_sections_5_6_7(
            &mut buf,
            InputValues::F64(&all_nan),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();
        let (sec5, _, sec7) = split_sections_5_6_7(&buf);
        assert_eq!(u32::from_be_bytes([sec5[5], sec5[6], sec5[7], sec5[8]]), 0);
        assert_eq!(sec7, &[0, 0, 0, 5, 7]);
        let dec = decode_sections_f64(&buf, all_nan.len(), f64::NAN);
        assert!(dec.iter().all(|v| v.is_nan()));

        // 3. Mixed NaN bitmap (f32)
        let mixed: Vec<f32> = (0..120)
            .map(|i| {
                if i % 7 == 0 {
                    f32::NAN
                } else {
                    250.0 + (i as f32) * 0.25
                }
            })
            .collect();
        buf.clear();
        append_ccsds_sections_5_6_7(
            &mut buf,
            InputValues::F32(&mixed),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();
        let dec32 = decode_sections_f32(&buf, mixed.len(), f32::NAN);
        for (&a, &b) in mixed.iter().zip(dec32.iter()) {
            if a.is_nan() {
                assert!(b.is_nan());
            } else {
                assert!((a - b).abs() < 1e-2, "expected {a}, got {b}");
            }
        }
    }

    #[test]
    fn grib2_sections_smooth_2d_weather_field_compression_ratio() {
        // 180 x 91 = 16,380 grid points (>10,000), smooth 2-degree synoptic 500 hPa height field.
        let ni = 180usize;
        let nj = 91usize;
        let n = ni * nj;
        let mut field = Vec::with_capacity(n);
        for j in 0..nj {
            let lat = (j as f64) / ((nj - 1) as f64) * std::f64::consts::PI;
            for i in 0..ni {
                let lon = (i as f64) / (ni as f64) * 2.0 * std::f64::consts::PI;
                let z500 = 5400.0
                    + 350.0 * lat.sin()
                    + 80.0 * (2.0 * lon).cos() * lat.sin().powi(2)
                    + 15.0 * (lat + lon).sin();
                field.push(z500);
            }
        }

        let mut buf = Vec::new();
        append_ccsds_sections_5_6_7(
            &mut buf,
            InputValues::F64(&field),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS,
        )
        .unwrap();

        let (_, _, sec7) = split_sections_5_6_7(&buf);
        let payload_len = sec7.len() - 5;
        let uncompressed_16bit_bytes = n * 2;
        let ratio = (payload_len as f64) / (uncompressed_16bit_bytes as f64);
        assert!(
            ratio < 0.65,
            "expected CCSDS payload <65% of 16-bit size, got {payload_len}/{uncompressed_16bit_bytes} ({:.1}%)",
            ratio * 100.0
        );

        let dec = decode_sections_f64(&buf, n, f64::NAN);
        let max_err = field
            .iter()
            .zip(dec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 0.02,
            "max quantization error too large: {max_err}"
        );
    }

    #[test]
    fn grib2_sections_parameter_validation() {
        let vals = vec![1.0_f64, 2.0, 3.0];
        let mut out = Vec::new();
        assert!(append_ccsds_sections_5_6_7(
            &mut out,
            InputValues::F64(&vals),
            33,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS
        )
        .is_err());
        assert!(append_ccsds_sections_5_6_7(
            &mut out,
            InputValues::F64(&vals),
            16,
            0,
            12,
            DEFAULT_CCSDS_RSI,
            DEFAULT_CCSDS_FLAGS
        )
        .is_err());
        assert!(append_ccsds_sections_5_6_7(
            &mut out,
            InputValues::F64(&vals),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            0,
            DEFAULT_CCSDS_FLAGS
        )
        .is_err());
        assert!(append_ccsds_sections_5_6_7(
            &mut out,
            InputValues::F64(&vals),
            16,
            0,
            DEFAULT_CCSDS_BLOCK_SIZE,
            4096,
            DEFAULT_CCSDS_FLAGS
        )
        .is_err());
    }

    #[test]
    fn ccsds_capture_matches_rsi_index_build_bit_for_bit() {
        use crate::decode::{CcsdsRsiIndex, JumpInfoKind};

        let n = 311usize;
        let mut vals: Vec<f64> = (0..n)
            .map(|i| {
                if i < 90 {
                    250.0 // long constant run -> triggers zero-run + ROS
                } else if i % 13 == 0 {
                    f64::NAN
                } else {
                    260.0 + ((i * 17) % 97) as f64 * 0.25
                }
            })
            .collect();
        vals[40] = f64::NAN;

        for flags in [
            DEFAULT_CCSDS_FLAGS,
            DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_PAD_RSI,
            CCSDS_FLAG_MSB | CCSDS_FLAG_PAD_RSI,
        ] {
            let mut buf = Vec::new();
            let mut captured = None;
            append_ccsds_sections_5_6_7_with_jump_info(
                &mut buf,
                InputValues::F64(&vals),
                16,
                0,
                16,
                3,
                flags,
                Some(&mut captured),
            )
            .unwrap();
            let ji = captured.expect("expected captured JumpInfo for non-constant CCSDS");
            let (sec5, sec6, sec7) = split_sections_5_6_7(&buf);
            let n_coded = u32::from_be_bytes([sec5[5], sec5[6], sec5[7], sec5[8]]) as usize;
            let rebuilt = CcsdsRsiIndex::build(&sec5[11..], &sec7[5..], n_coded).unwrap();

            assert_eq!(ji.sec6_len, Some(sec6.len() as u64));
            assert_eq!(ji.sec7_payload_len, (sec7.len() - 5) as u64);
            match ji.kind {
                JumpInfoKind::Ccsds {
                    rsi_bit_offsets,
                    n_vals,
                    ..
                } => {
                    assert_eq!(n_vals, n_coded);
                    assert_eq!(rsi_bit_offsets, rebuilt.rsi_bit_offsets);
                }
                _ => panic!("expected JumpInfoKind::Ccsds"),
            }
        }
    }

    #[test]
    fn aec_unpreprocessed_rsi_boundaries_pad_rsi_and_midstream_ros() {
        use crate::decode::jump::{CcsdsRsiIndex, RangeSpec};

        // 40 blocks * 8 = 320 samples, rsi = 10 -> 4 RSIs.
        // Non-zero blocks in RSI 0 and RSI 1 block 0, then 9 zero blocks in RSI 1 (ROS token),
        // then non-zero in RSI 2, trailing zero blocks in RSI 3.
        let mut vals = vec![0u32; 320];
        for (i, slot) in vals[..88].iter_mut().enumerate() {
            *slot = ((i * 17 + 3) % 251 + 1) as u32;
        }
        for (i, slot) in vals[160..240].iter_mut().enumerate() {
            *slot = ((i * 29 + 5) % 251 + 1) as u32;
        }

        for flags in [
            CCSDS_FLAG_MSB,
            CCSDS_FLAG_MSB | CCSDS_FLAG_PAD_RSI,
            CCSDS_FLAG_MSB | CCSDS_FLAG_DATA_SIGNED,
            CCSDS_FLAG_MSB | CCSDS_FLAG_DATA_SIGNED | CCSDS_FLAG_PAD_RSI,
            DEFAULT_CCSDS_FLAGS,
            DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_PAD_RSI,
        ] {
            for &rsi in &[1u16, 2, 10, 66] {
                let enc = encode_ccsds_aec(&vals, 12, 8, rsi, flags).unwrap();
                let dec = decode_aec_to_u32(&enc, vals.len(), 12, 8, rsi, flags);
                assert_eq!(dec, vals, "flags=0x{flags:02x} rsi={rsi}");
            }
        }

        // Verify CcsdsRsiIndex::build + decode_ranges for DATA_PREPROCESS=0 with PAD_RSI and midstream ROS
        for flags in [
            CCSDS_FLAG_MSB,
            CCSDS_FLAG_MSB | CCSDS_FLAG_PAD_RSI,
            CCSDS_FLAG_MSB | CCSDS_FLAG_DATA_PREPROCESS | CCSDS_FLAG_PAD_RSI,
        ] {
            let fvals: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
            let mut buf = Vec::new();
            append_ccsds_sections_5_6_7(&mut buf, InputValues::F64(&fvals), 12, 0, 8, 10, flags)
                .unwrap();
            let (sec5, _, sec7) = split_sections_5_6_7(&buf);
            let idx = CcsdsRsiIndex::build(&sec5[11..], &sec7[5..], fvals.len()).unwrap();
            let mut out = vec![0.0_f64; 120];
            let mut os = OutputSlice::F64(&mut out);
            idx.decode_ranges(
                &sec7[5..],
                fvals.len(),
                &[
                    RangeSpec { start: 80, len: 60 },
                    RangeSpec {
                        start: 180,
                        len: 60,
                    },
                ],
                &mut os,
            )
            .unwrap();
            assert_eq!(&out[..60], &fvals[80..140], "flags=0x{flags:02x}");
            assert_eq!(&out[60..120], &fvals[180..240], "flags=0x{flags:02x}");
        }
    }

    fn select_block_choice_bruteforce(
        coded: &[u32],
        at_rsi_start: bool,
        id_len: u8,
        max_id: u32,
        bps: u8,
    ) -> BlockChoice {
        let ref_bits = if at_rsi_start { bps as usize } else { 0 };
        let n = coded.len();

        let mut best_choice = BlockChoice::Uncompressed;
        let mut best_bits = (id_len as usize) + ref_bits + n * (bps as usize);

        let se_prefix = (id_len as usize) + 1 + ref_bits;
        if let Some(se_bits) = second_extension_bit_cost(coded, at_rsi_start, se_prefix) {
            if se_bits < best_bits {
                best_bits = se_bits;
                best_choice = BlockChoice::SecondExtension;
            }
        }

        let max_k = (max_id - 1).min(bps as u32) as u8;
        for k in 0..max_k {
            let mut q_sum: usize = 0;
            let k_u32 = k as u32;
            for &d in coded {
                q_sum = q_sum.saturating_add((d >> k_u32) as usize);
                if (id_len as usize) + ref_bits + n * (k as usize + 1) + q_sum >= best_bits {
                    break;
                }
            }
            let cost = (id_len as usize) + ref_bits + n * (k as usize + 1) + q_sum;
            if cost < best_bits {
                best_bits = cost;
                best_choice = BlockChoice::RiceSplit { k };
            }
        }
        best_choice
    }

    #[test]
    fn select_block_choice_matches_bruteforce_across_6000_blocks() {
        let mut state = 0xdead_beef_cafe_babe_u64;
        let mut next_u64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        let edge_cases: &[(u8, u8, bool, &[u32])] = &[
            (1, 8, false, &[0, 0, 0, 0, 0, 0, 0, 0]),
            (1, 8, false, &[1, 1, 1, 1, 1, 1, 1, 1]),
            (8, 8, false, &[1, 1, 1, 1, 1, 1, 1, 1]),
            (8, 8, false, &[3, 3, 3, 3, 3, 3, 3, 3]),
            (
                16,
                16,
                false,
                &[0, 0, 0, 0, 0, 0, 0, 65535, 0, 0, 0, 0, 0, 0, 0, 0],
            ),
            (24, 16, true, &[1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0]),
            (32, 8, false, &[u32::MAX; 8]),
            (32, 8, false, &[1 << 31, 0, 1 << 31, 0, 0, 0, 0, 0]),
        ];
        for &(bps, bs, at_rsi, vals) in edge_cases {
            for flags in [
                DEFAULT_CCSDS_FLAGS,
                DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_RESTRICTED,
            ] {
                let id_len = aec_id_len(bps, flags);
                let max_id = (1u32 << id_len) - 1;
                let expected = select_block_choice_bruteforce(vals, at_rsi, id_len, max_id, bps);
                let actual = select_block_choice(vals, at_rsi, id_len, max_id, bps);
                assert_eq!(actual, expected, "edge bps={bps} bs={bs} at_rsi={at_rsi}");
            }
        }

        let bps_list = [1u8, 2, 3, 4, 5, 8, 12, 16, 20, 24, 32];
        let bs_list = [8usize, 16, 32, 64];
        let mut buf = [0u32; 64];
        for case_idx in 0..6000usize {
            let bps = bps_list[case_idx % bps_list.len()];
            let bs = bs_list[(case_idx / bps_list.len()) % bs_list.len()];
            let at_rsi = (case_idx & 1) == 1;
            let len = if at_rsi { bs - 1 } else { bs };
            let flags = if case_idx % 5 == 0 {
                DEFAULT_CCSDS_FLAGS | CCSDS_FLAG_RESTRICTED
            } else {
                DEFAULT_CCSDS_FLAGS
            };
            let id_len = aec_id_len(bps, flags);
            let max_id = (1u32 << id_len) - 1;
            let max_mask = if bps == 32 {
                u32::MAX
            } else {
                (1u32 << bps) - 1
            };

            let mode = case_idx % 6;
            let shift = (next_u64() as u32) % (bps as u32 + 1);
            let sub_mask = if shift == 32 {
                u32::MAX
            } else {
                ((1u32 << shift) - 1) & max_mask
            };
            for slot in &mut buf[..len] {
                *slot = match mode {
                    0 => (next_u64() as u32) & sub_mask,
                    1 => ((next_u64() as u32) % 4) & max_mask, // triggers second extension & ties
                    2 => max_mask,                             // all max
                    3 => {
                        if (next_u64() & 7) == 0 {
                            max_mask
                        } else {
                            (next_u64() as u32) & 3 & max_mask
                        }
                    } // skewed outlier
                    4 => ((next_u64() as u32) & 1) << (bps.saturating_sub(1)), // powers of 2
                    _ => (next_u64() as u32) & max_mask,
                };
            }

            let coded = &buf[..len];
            let expected = select_block_choice_bruteforce(coded, at_rsi, id_len, max_id, bps);
            let actual = select_block_choice(coded, at_rsi, id_len, max_id, bps);
            assert_eq!(
                actual, expected,
                "case={case_idx} bps={bps} bs={bs} at_rsi={at_rsi} mode={mode}"
            );
        }
    }
}
