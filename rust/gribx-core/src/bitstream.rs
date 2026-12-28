//! Bitstream reader, big-endian integer helpers, WMO sign-magnitude decoding,
//! and bit-exact IBM System/360 floating-point conversion.

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]

use crate::error::DecodeError;

/// Exact lookup table for IBM System/360 base-16 exponents (`16^(c - 64 - 6)` = `2^(4*(c-70))`).
const IBM_EXP_TABLE: [f64; 128] = build_ibm_exp_table();

const fn build_ibm_exp_table() -> [f64; 128] {
    let mut table = [0.0_f64; 128];
    let mut i = 0usize;
    while i < 128 {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "loop bounds ensure i < 128"
        )]
        let i_i32 = i as i32;
        #[expect(
            clippy::arithmetic_side_effects,
            reason = "i_i32 in 0..128 so exp is in -280..=228 and biased is in 743..=1251"
        )]
        let exp = 4 * (i_i32 - 64) - 24;
        // Construct exact power of 2 in f64: 2^exp = from_bits(((exp + 1023) as u64) << 52)
        #[expect(
            clippy::arithmetic_side_effects,
            reason = "exp is in -280..=228 so biased is in 743..=1251"
        )]
        let biased = exp + 1023;
        if biased > 0 && biased < 2047 {
            #[expect(clippy::cast_sign_loss, reason = "guarded by biased > 0")]
            let bits = (biased as u64) << 52;
            #[expect(
                clippy::indexing_slicing,
                reason = "loop bounds ensure i < 128 == table.len()"
            )]
            {
                table[i] = f64::from_bits(bits);
            }
        } else if exp < 0 {
            #[expect(
                clippy::indexing_slicing,
                reason = "loop bounds ensure i < 128 == table.len()"
            )]
            {
                table[i] = 0.0;
            }
        } else {
            #[expect(
                clippy::indexing_slicing,
                reason = "loop bounds ensure i < 128 == table.len()"
            )]
            {
                table[i] = f64::INFINITY;
            }
        }
        i = i.saturating_add(1);
    }
    table
}

/// Convert a 32-bit big-endian IBM System/360 float into IEEE-754 `f64`
/// matching `ecCodes` `grib_long_to_ibm` (`grib_ibmfloat.cc:118-136`).
#[inline]
pub fn ibm_to_f64(raw: u32) -> f64 {
    let s = raw & 0x8000_0000;
    let c = ((raw >> 24) & 0x7f) as usize;
    let m = raw & 0x00ff_ffff;
    if c == 0 && m <= 1 {
        return 0.0;
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "c is masked with 0x7f so c < 128 == IBM_EXP_TABLE.len()"
    )]
    let scale = IBM_EXP_TABLE[c];
    let val = (m as f64) * scale;
    if s != 0 {
        -val
    } else {
        val
    }
}

/// Exact `2^exp` in `f64`.
#[inline]
pub fn codes_pow2(exp: i32) -> f64 {
    2.0_f64.powi(exp)
}

/// Compute `base^exp` matching `ecCodes` `codes_power<double>(exp, base)` bit-for-bit.
#[inline]
pub fn codes_power(mut exp: i64, base: f64) -> f64 {
    if exp == 0 {
        return 1.0;
    }
    if exp == 1 {
        return base;
    }
    let mut divisor = 1.0_f64;
    while exp < 0 {
        divisor /= base;
        exp = exp.saturating_add(1);
    }
    while exp > 0 {
        divisor *= base;
        exp = exp.saturating_sub(1);
    }
    divisor
}

/// Exact `10^exp` matching `ecCodes` `codes_power<double>(exp, 10)`.
#[inline]
pub fn codes_pow10(exp: i64) -> f64 {
    codes_power(exp, 10.0)
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 2"
)]
pub fn u16_be(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 3"
)]
pub fn u24_be(b: &[u8]) -> usize {
    ((b[0] as usize) << 16) | ((b[1] as usize) << 8) | (b[2] as usize)
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 4"
)]
pub fn u32_be(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 8"
)]
pub fn u64_be(b: &[u8]) -> u64 {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 4"
)]
pub fn f32_be(b: &[u8]) -> f32 {
    f32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
#[expect(
    clippy::indexing_slicing,
    reason = "caller-validated big-endian helper requiring b.len() >= 8"
)]
pub fn f64_be(b: &[u8]) -> f64 {
    f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

/// WMO sign-magnitude 1-byte signed integer (`Signed.cc`).
#[inline]
pub fn signed1(byte: u8) -> i8 {
    #[expect(
        clippy::cast_possible_wrap,
        reason = "masked with 0x7f so value is in 0..=127"
    )]
    let mag = (byte & 0x7f) as i8;
    if (byte & 0x80) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

/// WMO sign-magnitude 1-byte signed integer: `0xff` -> `None`.
#[inline]
pub fn signed1_opt(byte: u8) -> Option<i64> {
    if byte == 0xff {
        return None;
    }
    let mag = i64::from(byte & 0x7f);
    Some(if (byte & 0x80) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    })
}

/// WMO sign-magnitude 2-byte signed integer (`Signed.cc`).
#[inline]
pub fn signed2(b: &[u8]) -> i64 {
    let raw = u16_be(b);
    let mag = i64::from(raw & 0x7fff);
    if (raw & 0x8000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

/// WMO sign-magnitude 2-byte signed integer: `0xffff` -> `None`.
#[inline]
pub fn signed2_opt(b: &[u8]) -> Option<i64> {
    let raw = u16_be(b);
    if raw == 0xffff {
        return None;
    }
    let mag = i64::from(raw & 0x7fff);
    Some(if (raw & 0x8000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    })
}

/// WMO sign-magnitude 3-byte signed integer (GRIB1 lat/lon coordinates).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "u24_be always returns a value in 0..=0x00ff_ffff"
)]
pub fn signed3(b: &[u8]) -> i64 {
    let raw = u24_be(b) as u32;
    let mag = i64::from(raw & 0x7f_ffff);
    if (raw & 0x80_0000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

/// WMO sign-magnitude 3-byte signed integer: `0xff_ffff` -> `None`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "u24_be always returns a value in 0..=0x00ff_ffff"
)]
pub fn signed3_opt(b: &[u8]) -> Option<i64> {
    let raw = u24_be(b) as u32;
    if raw == 0xff_ffff {
        return None;
    }
    let mag = i64::from(raw & 0x7f_ffff);
    Some(if (raw & 0x80_0000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    })
}

/// WMO sign-magnitude 4-byte signed integer: `0xffff_ffff` -> `None`.
#[inline]
pub fn signed4_opt(b: &[u8]) -> Option<i64> {
    let raw = u32_be(b);
    if raw == 0xffff_ffff {
        return None;
    }
    let mag = i64::from(raw & 0x7fff_ffff);
    Some(if (raw & 0x8000_0000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    })
}

/// WMO sign-magnitude 4-byte signed integer (non-missing context).
#[inline]
pub fn signed4(b: &[u8]) -> i64 {
    let raw = u32_be(b);
    let mag = i64::from(raw & 0x7fff_ffff);
    if (raw & 0x8000_0000) != 0 {
        mag.wrapping_neg()
    } else {
        mag
    }
}

#[inline]
pub fn u32_opt(b: &[u8]) -> Option<i64> {
    let raw = u32_be(b);
    if raw == 0xffff_ffff {
        None
    } else {
        Some(i64::from(raw))
    }
}

/// Zero-allocation big-endian bit-stream reader over a byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    #[inline]
    pub fn new_at_bit(data: &'a [u8], bit_pos: usize) -> Self {
        Self { data, bit_pos }
    }

    #[inline]
    pub fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    #[inline]
    pub fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    #[inline]
    pub fn align_to_byte(&mut self) {
        self.bit_pos = self.bit_pos.saturating_add(7) & !7;
    }

    /// Read `nbits` (`0..=64`) big-endian bits as an unsigned `u64`.
    #[inline]
    pub fn read_u64(&mut self, nbits: usize) -> Result<u64, DecodeError> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("bit width {nbits} exceeds 64"),
            });
        }
        let total_bits = self.data.len().saturating_mul(8);
        let Some(end_bit) = self.bit_pos.checked_add(nbits) else {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF in bit stream",
            });
        };
        if end_bit > total_bits {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF in bit stream",
            });
        }

        let val = read_bits_unchecked(self.data, self.bit_pos, nbits);
        self.bit_pos = end_bit;
        Ok(val)
    }

    /// Read a WMO sign-magnitude integer of `nbits` (`0..=64`) bits.
    #[inline]
    pub fn read_signed_sm(&mut self, nbits: usize) -> Result<i64, DecodeError> {
        if nbits == 0 {
            return Ok(0);
        }
        if nbits == 1 {
            let b = self.read_u64(1)?;
            // 1-bit sign-magnitude has 0 magnitude bits -> 0
            let _ = b;
            return Ok(0);
        }
        let raw = self.read_u64(nbits)?;
        let sign_mask = 1u64 << nbits.saturating_sub(1);
        let mag_u64 = raw & sign_mask.saturating_sub(1);
        #[expect(
            clippy::cast_possible_wrap,
            reason = "nbits <= 64 so mag_u64 <= i64::MAX as u64"
        )]
        let mag = mag_u64 as i64;
        if (raw & sign_mask) != 0 {
            Ok(mag.wrapping_neg())
        } else {
            Ok(mag)
        }
    }

    /// Read `count` values of `nbits` bits into `dst`.
    pub fn read_u64_slice(&mut self, nbits: usize, dst: &mut [u64]) -> Result<(), DecodeError> {
        if nbits == 0 {
            dst.fill(0);
            return Ok(());
        }
        if nbits > 64 {
            return Err(DecodeError::InvalidData {
                msg: format!("bit width {nbits} exceeds 64"),
            });
        }
        let total_bits = self.data.len().saturating_mul(8);
        let Some(needed_bits) = nbits
            .checked_mul(dst.len())
            .and_then(|n| self.bit_pos.checked_add(n))
        else {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF reading packed integer slice",
            });
        };
        if needed_bits > total_bits {
            return Err(DecodeError::Truncated {
                offset: self.bit_pos / 8,
                msg: "unexpected EOF reading packed integer slice",
            });
        }
        for slot in dst.iter_mut() {
            *slot = read_bits_unchecked(self.data, self.bit_pos, nbits);
            self.bit_pos = self.bit_pos.saturating_add(nbits);
        }
        Ok(())
    }
}

/// Fast zero-`unsafe` 64-bit MSB register bit-stream reader over a byte slice.
///
/// Callers must ensure sufficient remaining bits before calling [`Self::read_u32_fast`]
/// or [`Self::read_u64_fast`].
#[derive(Debug, Clone)]
pub(crate) struct FastBitReader<'a> {
    rest: &'a [u8],
    acc: u64,
    avail: u32,
}

impl<'a> FastBitReader<'a> {
    #[inline(always)]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self {
            rest: data,
            acc: 0,
            avail: 0,
        }
    }

    #[inline]
    pub(crate) fn refill(&mut self) {
        while self.avail <= 32 {
            if let Some((chunk, tail)) = self.rest.split_first_chunk::<4>() {
                #[expect(
                    clippy::arithmetic_side_effects,
                    reason = "while guard guarantees self.avail <= 32"
                )]
                let shift = 32 - self.avail;
                self.acc |= u64::from(u32::from_be_bytes(*chunk)) << shift;
                #[expect(
                    clippy::arithmetic_side_effects,
                    reason = "while guard guarantees self.avail <= 32 so avail + 32 <= 64"
                )]
                {
                    self.avail += 32;
                }
                self.rest = tail;
            } else {
                while self.avail <= 56 {
                    if let Some((&byte, tail)) = self.rest.split_first() {
                        #[expect(
                            clippy::arithmetic_side_effects,
                            reason = "while guard guarantees self.avail <= 56"
                        )]
                        let shift = 56 - self.avail;
                        self.acc |= u64::from(byte) << shift;
                        #[expect(
                            clippy::arithmetic_side_effects,
                            reason = "while guard guarantees self.avail <= 56 so avail + 8 <= 64"
                        )]
                        {
                            self.avail += 8;
                        }
                        self.rest = tail;
                    } else {
                        break;
                    }
                }
                break;
            }
        }
    }

    /// Read `nbits` (`0..=32`) big-endian bits as an unsigned `u64`.
    #[inline(always)]
    pub(crate) fn read_u32_fast(&mut self, nbits: u32) -> u64 {
        debug_assert!(nbits <= 32);
        if nbits == 0 {
            return 0;
        }
        if self.avail < nbits {
            self.refill();
        }
        #[expect(
            clippy::arithmetic_side_effects,
            reason = "nbits in 1..=32 and caller guarantees remaining bits >= nbits after refill"
        )]
        let (val, next_avail) = (self.acc >> (64 - nbits), self.avail - nbits);
        self.acc <<= nbits;
        self.avail = next_avail;
        val
    }

    /// Read `nbits` (`0..=64`) big-endian bits as an unsigned `u64`.
    #[inline(always)]
    pub(crate) fn read_u64_fast(&mut self, nbits: u32) -> u64 {
        debug_assert!(nbits <= 64);
        if nbits <= 32 {
            self.read_u32_fast(nbits)
        } else {
            #[expect(
                clippy::arithmetic_side_effects,
                reason = "else branch guarantees nbits > 32"
            )]
            let hi_bits = nbits - 32;
            let hi = self.read_u32_fast(hi_bits);
            let lo = self.read_u32_fast(32);
            (hi << 32) | lo
        }
    }
}

/// Read `1..=64` bits from `data` starting at `bit_pos`. Caller must verify `bit_pos + nbits <= data.len() * 8`.
#[inline]
pub fn read_bits_unchecked(data: &[u8], bit_pos: usize, nbits: usize) -> u64 {
    if nbits == 0 || nbits > 64 {
        return 0;
    }
    let byte_idx = bit_pos >> 3;
    let bit_off = bit_pos & 7;
    if bit_off.saturating_add(nbits) <= 64 {
        if let Some(end_idx) = byte_idx.checked_add(8) {
            if let Some(chunk) = data.get(byte_idx..end_idx) {
                if let Ok(arr) = <[u8; 8]>::try_from(chunk) {
                    let word = u64::from_be_bytes(arr);
                    let shifted = word << bit_off;
                    return shifted >> 64usize.saturating_sub(nbits);
                }
            }
        }
    }
    // Tail fallback (near end of slice or bit_off + nbits > 64)
    let mut acc = 0u64;
    let mut rem = nbits;
    let mut b_idx = byte_idx;
    let mut b_off = bit_off;
    while rem > 0 {
        let take = 8usize.saturating_sub(b_off).min(rem);
        let Some(&byte) = data.get(b_idx) else {
            break;
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "take is bounded to 1..=8 so (1u16 << take) - 1 fits in u8"
        )]
        let mask = 1u16
            .wrapping_shl(u32::try_from(take).unwrap_or(8))
            .saturating_sub(1) as u8;
        let shift = 8usize.saturating_sub(b_off).saturating_sub(take);
        let bits = (byte >> shift) & mask;
        acc = (acc << take) | u64::from(bits);
        rem = rem.saturating_sub(take);
        b_idx = b_idx.saturating_add(1);
        b_off = 0;
    }
    acc
}

/// Destination slice for decoded values, avoiding intermediate full-grid `Vec` allocations.
pub enum OutputSlice<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl<'a> OutputSlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "caller-validated hot-path indexed store into destination slice"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "OutputSlice::F32 intentionally narrows f64 decoded values to f32"
    )]
    pub fn set(&mut self, idx: usize, val: f64) {
        match self {
            Self::F32(s) => s[idx] = val as f32,
            Self::F64(s) => s[idx] = val,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "OutputSlice::F32 intentionally narrows f64 fill values to f32"
    )]
    pub fn fill(&mut self, val: f64) {
        match self {
            Self::F32(s) => s.fill(val as f32),
            Self::F64(s) => s.fill(val),
        }
    }

    #[inline]
    pub fn swap(&mut self, a: usize, b: usize) {
        match self {
            Self::F32(s) => s.swap(a, b),
            Self::F64(s) => s.swap(a, b),
        }
    }

    #[inline]
    #[expect(
        clippy::indexing_slicing,
        reason = "caller-validated hot-path range reversal within destination slice"
    )]
    pub fn reverse_range(&mut self, start: usize, end: usize) {
        match self {
            Self::F32(s) => s[start..end].reverse(),
            Self::F64(s) => s[start..end].reverse(),
        }
    }
}

/// Sealed element trait for monomorphic `f32`/`f64` dispatch into [`OutputSlice`].
pub(crate) trait OutputSliceElement: Copy + Default + Send + Sync {
    fn into_output_slice(slice: &mut [Self]) -> OutputSlice<'_>;
}

impl OutputSliceElement for f32 {
    #[inline(always)]
    fn into_output_slice(slice: &mut [Self]) -> OutputSlice<'_> {
        OutputSlice::F32(slice)
    }
}

impl OutputSliceElement for f64 {
    #[inline(always)]
    fn into_output_slice(slice: &mut [Self]) -> OutputSlice<'_> {
        OutputSlice::F64(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ibm_float_known_vectors() {
        assert_eq!(ibm_to_f64(0x0000_0000), 0.0);
        assert_eq!(ibm_to_f64(0x0000_0001), 0.0);
        assert_eq!(ibm_to_f64(0x4110_0000), 1.0);
        assert_eq!(ibm_to_f64(0xc218_0000), -24.0);
        assert_eq!(ibm_to_f64(0x4264_0000), 100.0);
        assert_eq!(ibm_to_f64(0x4080_0000), 0.5);
    }

    #[test]
    fn sign_magnitude_integers() {
        assert_eq!(signed2(&[0x00, 0x05]), 5);
        assert_eq!(signed2(&[0x80, 0x05]), -5);
        assert_eq!(signed3(&[0x80, 0x00, 0x7b]), -123);
        assert_eq!(signed3_opt(&[0xff, 0xff, 0xff]), None);
        assert_eq!(signed4(&[0x80, 0x00, 0x00, 0x2a]), -42);
        assert_eq!(signed4_opt(&[0xff, 0xff, 0xff, 0xff]), None);
    }

    #[test]
    fn bit_reader_widths_and_alignment() {
        // 0b101_01100_11110000_00001111_11001100_10101010_01010101_11111111
        let data = [0b1010_1100, 0b1111_0000, 0x0f, 0xcc, 0xaa, 0x55, 0xff];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read_u64(3).unwrap(), 0b101);
        assert_eq!(r.read_u64(5).unwrap(), 0b01100);
        assert_eq!(r.read_u64(12).unwrap(), 0xf00);
        assert_eq!(r.read_u64(12).unwrap(), 0xfcc);
        r.align_to_byte();
        assert_eq!(r.bit_pos(), 32);
        assert_eq!(r.read_u64(16).unwrap(), 0xaa55);
        assert_eq!(r.read_signed_sm(8).unwrap(), -127);
    }

    #[test]
    fn codes_power_matches_ten() {
        assert_eq!(codes_pow10(0), 1.0);
        assert_eq!(codes_pow10(2), 100.0);
        assert_eq!(codes_pow10(-2), 0.01);
        assert_eq!(codes_pow2(-4), 0.0625);
    }

    #[test]
    fn fast_bit_reader_matches_bit_reader_all_widths_and_lengths() {
        for len in 0..=65usize {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(131) ^ (i >> 2)) + 17) as u8)
                .collect();
            let total_bits = len * 8;
            for width in 0..=64usize {
                let mut slow = BitReader::new(&data);
                let mut fast_u64 = FastBitReader::new(&data);
                let mut fast_u32 = FastBitReader::new(&data);
                if width == 0 {
                    for _ in 0..4 {
                        assert_eq!(fast_u64.read_u64_fast(0), slow.read_u64(0).unwrap());
                        assert_eq!(fast_u32.read_u32_fast(0), 0);
                    }
                    continue;
                }
                let count = total_bits / width;
                for idx in 0..count {
                    let expected = slow.read_u64(width).unwrap();
                    let actual_u64 = fast_u64.read_u64_fast(width as u32);
                    assert_eq!(
                        actual_u64, expected,
                        "u64 mismatch len={len} width={width} idx={idx}"
                    );
                    if width <= 32 {
                        let actual_u32 = fast_u32.read_u32_fast(width as u32);
                        assert_eq!(
                            actual_u32, expected,
                            "u32 mismatch len={len} width={width} idx={idx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn fast_bit_reader_mixed_widths_and_refill_boundaries() {
        let widths = [
            0usize, 1, 7, 8, 9, 12, 14, 16, 24, 31, 32, 33, 48, 57, 63, 64, 3, 5, 19, 32, 32, 1,
        ];
        for len in 0..=65usize {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(73) ^ 0xa5) + i) as u8)
                .collect();
            for start in 0..widths.len() {
                let mut slow = BitReader::new(&data);
                let mut fast = FastBitReader::new(&data);
                let mut rem = len * 8;
                for offset in 0..widths.len() * 2 {
                    let w = widths[(start + offset) % widths.len()];
                    if w > rem {
                        break;
                    }
                    let expected = slow.read_u64(w).unwrap();
                    let actual = if w <= 32 && (offset & 1) == 0 {
                        fast.read_u32_fast(w as u32)
                    } else {
                        fast.read_u64_fast(w as u32)
                    };
                    assert_eq!(
                        actual, expected,
                        "mixed mismatch len={len} start={start} offset={offset} w={w}"
                    );
                    rem -= w;
                }
            }
        }
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig {
            cases: std::env::var("PROPTEST_CASES")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(32),
            failure_persistence: None,
            ..proptest::prelude::ProptestConfig::default()
        })]

        #[test]
        fn prop_fast_bit_reader_matches_bit_reader_and_unchecked(
            data in proptest::collection::vec(proptest::prelude::any::<u8>(), 0..=256),
            widths in proptest::collection::vec(0u32..=64, 1..=64),
        ) {
            let mut slow = BitReader::new(&data);
            let mut fast = FastBitReader::new(&data);
            let mut rem = data.len().saturating_mul(8);
            let mut bit_pos = 0usize;
            for (i, w) in widths.into_iter().enumerate() {
                if (w as usize) > rem {
                    break;
                }
                let expected = slow.read_u64(w as usize).expect("bounded read");
                let actual = if w <= 32 && (i & 1) == 0 {
                    fast.read_u32_fast(w)
                } else {
                    fast.read_u64_fast(w)
                };
                proptest::prop_assert_eq!(actual, expected);
                if w > 0 {
                    proptest::prop_assert_eq!(
                        read_bits_unchecked(&data, bit_pos, w as usize),
                        expected
                    );
                }
                rem -= w as usize;
                bit_pos += w as usize;
            }
        }
    }
}
