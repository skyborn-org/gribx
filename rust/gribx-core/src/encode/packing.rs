//! WMO sign-magnitude integer encoders, fast MSB-first `BitWriter`,
//! Section 6 bitmap builder, and GRIB2 data packing (`5.0` Simple, `5.2`/`5.3` Complex/SPD, `5.4` IEEE, `5.40` JPEG2000, `5.41` PNG, `5.42` CCSDS).

use std::io::BufWriter;

use png::{BitDepth, ColorType, Encoder as PngEncoder};

use crate::error::EncodeError;

/// Zero-copy borrowed input sample slice (`f32` or `f64`).
#[derive(Debug, Clone, Copy)]
pub enum InputValues<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl InputValues<'_> {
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
}

impl<'a> From<&'a [f32]> for InputValues<'a> {
    #[inline]
    fn from(s: &'a [f32]) -> Self {
        Self::F32(s)
    }
}

impl<'a> From<&'a [f64]> for InputValues<'a> {
    #[inline]
    fn from(s: &'a [f64]) -> Self {
        Self::F64(s)
    }
}

impl<'a> From<&'a Vec<f32>> for InputValues<'a> {
    #[inline]
    fn from(v: &'a Vec<f32>) -> Self {
        Self::F32(v.as_slice())
    }
}

impl<'a> From<&'a Vec<f64>> for InputValues<'a> {
    #[inline]
    fn from(v: &'a Vec<f64>) -> Self {
        Self::F64(v.as_slice())
    }
}

/// Supported pure-Rust GRIB2 data representation templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackingSpec {
    /// Template `5.0`: Grid point data - simple packing (`bits_per_value` in `0..=32`).
    Simple {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    /// Template `5.2` / `5.3`: Complex packing (`spatial_diff_order=0`) and spatial differencing (`1 | 2`).
    Complex {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        spatial_diff_order: u8,
    },
    /// Template `5.4`: Grid point data - IEEE floating point (`precision=1` f32, `precision=2` f64).
    Ieee { precision: u8 },
    /// Template `5.40`: Grid point data - JPEG2000 Code Stream (`bits_per_value` in `0..=32`,
    /// `compression_type`: `0` lossless / `1` lossy, `compression_ratio`: `255` lossless / `1..=254` lossy).
    Jpeg2000 {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        compression_type: u8,
        compression_ratio: u8,
    },
    /// Template `5.41`: Grid point data - PNG (`bits_per_value` in `8 | 16 | 24`, or `0` for constant).
    Png {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    /// Template `5.42`: Grid point data - CCSDS 121.0-B-3 Adaptive Entropy Coding (`bits_per_value` in `0..=32`).
    Ccsds {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        block_size: u8,
        rsi: u16,
        flags: u8,
    },
    /// Template `5.50`: Spectral data - simple packing.
    SpectralSimple {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    /// Template `5.51`: Spectral data - complex packing (`sub_trunc = None` auto-selects `(j / 2).min(10)`).
    SpectralComplex {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        sub_trunc: Option<u16>,
        laplacian_bits: Option<u64>,
    },
    /// Template `5.61`: Grid point data - simple packing with logarithm pre-processing.
    LogSimple {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        pre_processing_param_bits: Option<u32>,
    },
    /// Template `5.200`: Grid point data - run length packing (`bits_per_value = 0` auto-selects 8/16).
    RunLength {
        bits_per_value: u8,
        decimal_scale_factor: u8,
    },
}

impl Default for PackingSpec {
    fn default() -> Self {
        Self::Simple {
            bits_per_value: 16,
            decimal_scale_factor: 0,
        }
    }
}

/// Encode a 1-byte WMO sign-magnitude signed integer (`-126..=127`; `0xff` is reserved for missing).
#[inline]
pub fn encode_signed1(val: i64) -> Result<u8, EncodeError> {
    if !(-126..=127).contains(&val) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 1-byte sign-magnitude range (-126..=127)"),
        });
    }
    let b = val.unsigned_abs() as u8;
    Ok(if val < 0 { 0x80 | b } else { b })
}

/// Encode a 2-byte big-endian WMO sign-magnitude signed integer (`-32767..=32767`).
#[inline]
pub fn encode_signed2(val: i64) -> Result<[u8; 2], EncodeError> {
    let mag = val.unsigned_abs();
    if mag > 0x7fff {
        return Err(EncodeError::InvalidParameter {
            msg: format!("value {val} out of WMO 2-byte sign-magnitude range (-32767..=32767)"),
        });
    }
    let raw = (mag as u16) | if val < 0 { 0x8000 } else { 0 };
    Ok(raw.to_be_bytes())
}

/// Encode a 4-byte big-endian WMO sign-magnitude signed integer (`-2147483647..=2147483647`).
#[inline]
pub fn encode_signed4(val: i64) -> Result<[u8; 4], EncodeError> {
    let mag = val.unsigned_abs();
    if mag > 0x7fff_ffff {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "value {val} out of WMO 4-byte sign-magnitude range (-2147483647..=2147483647)"
            ),
        });
    }
    let raw = (mag as u32) | if val < 0 { 0x8000_0000 } else { 0 };
    Ok(raw.to_be_bytes())
}

/// Fast MSB-first bit-stream writer for WMO binary packing.
#[derive(Debug, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits_in_acc: u8,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity_bits(total_bits: usize) -> Self {
        Self {
            buf: Vec::with_capacity(total_bits.div_ceil(8)),
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline]
    pub fn write_bits(&mut self, value: u64, nbits: u8) {
        if nbits == 0 {
            return;
        }
        if nbits > 56 {
            let hi = nbits - 32;
            self.write_bits(value >> 32, hi);
            self.write_bits(value, 32);
            return;
        }
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        let mask = (1u64 << nbits) - 1;
        self.acc = (self.acc << nbits) | (value & mask);
        self.bits_in_acc += nbits;
    }

    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        if self.bits_in_acc > 0 {
            let pad = 8 - self.bits_in_acc;
            self.buf.push(((self.acc << pad) & 0xff) as u8);
        }
        self.buf
    }
}

/// MSB-first bit writer writing directly into a caller-owned `Vec<u8>` without intermediate allocation.
pub(crate) struct DirectBitWriter<'a> {
    buf: &'a mut Vec<u8>,
    acc: u64,
    bits_in_acc: u8,
}

impl<'a> DirectBitWriter<'a> {
    #[inline]
    pub(crate) fn new(buf: &'a mut Vec<u8>) -> Self {
        Self {
            buf,
            acc: 0,
            bits_in_acc: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn write_bits(&mut self, value: u64, nbits: u8) {
        if nbits == 0 {
            return;
        }
        if nbits > 56 {
            let hi = nbits - 32;
            self.write_bits(value >> 32, hi);
            self.write_bits(value, 32);
            return;
        }
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        let mask = (1u64 << nbits) - 1;
        self.acc = (self.acc << nbits) | (value & mask);
        self.bits_in_acc += nbits;
    }

    #[inline]
    pub(crate) fn align_to_byte(&mut self) {
        while self.bits_in_acc >= 8 {
            self.bits_in_acc -= 8;
            self.buf.push((self.acc >> self.bits_in_acc) as u8);
        }
        if self.bits_in_acc > 0 {
            let pad = 8 - self.bits_in_acc;
            self.buf.push(((self.acc << pad) & 0xff) as u8);
            self.acc = 0;
            self.bits_in_acc = 0;
        }
    }
}

#[inline]
fn f32_step_down(x: f32) -> f32 {
    if x.is_nan() || x == f32::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f32::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f32::from_bits(bits - 1)
    } else {
        f32::from_bits(bits + 1)
    }
}

trait InputFloat: Copy + std::fmt::Display {
    fn is_nan_val(self) -> bool;
    fn is_finite_val(self) -> bool;
    fn as_f64(self) -> f64;
    fn as_f32(self) -> f32;
}

impl InputFloat for f32 {
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn as_f32(self) -> f32 {
        self
    }
}

impl InputFloat for f64 {
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn as_f32(self) -> f32 {
        self as f32
    }
}

struct ValueScan {
    n_coded: usize,
    has_nan: bool,
    min_raw: f64,
    max_raw: f64,
}

struct ScaleParams {
    ref_f32: f32,
    bin_scale: i16,
    dec_scale: i16,
    bpv: u8,
    is_constant: bool,
}

fn scan_slice<T: InputFloat>(slice: &[T]) -> Result<ValueScan, EncodeError> {
    let mut n_coded = 0usize;
    let mut has_nan = false;
    let mut min_raw = f64::INFINITY;
    let mut max_raw = f64::NEG_INFINITY;

    for &v in slice {
        if v.is_nan_val() {
            has_nan = true;
            continue;
        }
        if !v.is_finite_val() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("non-finite non-NaN value {v} cannot be packed in GRIB2"),
            });
        }
        let vf = v.as_f64();
        n_coded += 1;
        if vf < min_raw {
            min_raw = vf;
        }
        if vf > max_raw {
            max_raw = vf;
        }
    }

    Ok(ValueScan {
        n_coded,
        has_nan,
        min_raw,
        max_raw,
    })
}

fn scan_values(values: InputValues<'_>) -> Result<ValueScan, EncodeError> {
    match values {
        InputValues::F32(s) => scan_slice(s),
        InputValues::F64(s) => scan_slice(s),
    }
}

fn compute_scale_params_from_scan(
    scan: &ValueScan,
    requested_bpv: u8,
    requested_dec_scale: i16,
) -> Result<ScaleParams, EncodeError> {
    if scan.n_coded == 0 {
        return Ok(ScaleParams {
            ref_f32: 0.0,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    if requested_bpv == 0 || scan.min_raw == scan.max_raw {
        let mut ref_f32 = scan.min_raw as f32;
        if !ref_f32.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "constant value {} overflows IEEE f32 referenceValue",
                    scan.min_raw
                ),
            });
        }
        if ref_f32 == 0.0 && ref_f32.is_sign_negative() {
            ref_f32 = 0.0;
        }
        return Ok(ScaleParams {
            ref_f32,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let d_factor = 10.0_f64.powi(requested_dec_scale as i32);
    let min_scaled = scan.min_raw * d_factor;
    let max_scaled = scan.max_raw * d_factor;
    if !min_scaled.is_finite() || !max_scaled.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled value range [{min_scaled}, {max_scaled}] overflows with decimal_scale_factor={requested_dec_scale}"
            ),
        });
    }

    let mut ref_f32 = min_scaled as f32;
    if !ref_f32.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!("scaled minimum {min_scaled} overflows IEEE f32 referenceValue"),
        });
    }
    // Underflow guard: ensure `(ref_f32 as f64) <= min_scaled` so quantized integers are >= 0.
    if (ref_f32 as f64) > min_scaled {
        ref_f32 = f32_step_down(ref_f32);
    }
    if ref_f32 == 0.0 && min_scaled >= 0.0 {
        ref_f32 = 0.0;
    }

    let ref_f64 = ref_f32 as f64;
    let range = max_scaled - ref_f64;
    if range <= 0.0 {
        return Ok(ScaleParams {
            ref_f32: scan.min_raw as f32,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let max_int = ((1u64 << requested_bpv) - 1) as f64;
    let ratio = range / max_int;
    let mut e = ratio.log2().ceil() as i32;
    while e > -32767 && (range * 2.0_f64.powi(-(e - 1))).round() <= max_int {
        e -= 1;
    }
    while e < 32767 && (range * 2.0_f64.powi(-e)).round() > max_int {
        e += 1;
    }
    if !(-32767..=32767).contains(&e) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale factor {e} out of WMO signed2 range"),
        });
    }

    Ok(ScaleParams {
        ref_f32,
        bin_scale: e as i16,
        dec_scale: requested_dec_scale,
        bpv: requested_bpv,
        is_constant: false,
    })
}

fn append_section6_from_slice<T: InputFloat>(out: &mut Vec<u8>, values: &[T], has_nan: bool) {
    if !has_nan {
        out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        return;
    }
    let bmp_bytes = values.len().div_ceil(8);
    let sec_len = 6 + bmp_bytes;
    let start = out.len();
    out.resize(start + sec_len, 0);
    let sec6 = &mut out[start..start + sec_len];
    sec6[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
    sec6[4] = 6;
    sec6[5] = 0; // bitMapIndicator = 0 (bitmap follows)
    for (i, &v) in values.iter().enumerate() {
        if !v.is_nan_val() {
            sec6[6 + (i >> 3)] |= 1u8 << (7 - (i & 7));
        }
    }
}

#[inline]
fn section6_len(values_len: usize, has_nan: bool) -> usize {
    if has_nan {
        6 + values_len.div_ceil(8)
    } else {
        6
    }
}

fn append_section6(out: &mut Vec<u8>, values: InputValues<'_>, has_nan: bool) {
    match values {
        InputValues::F32(s) => append_section6_from_slice(out, s, has_nan),
        InputValues::F64(s) => append_section6_from_slice(out, s, has_nan),
    }
}

/// Build GRIB2 Section 6 (Bitmap Section).
/// Returns `(sec6_bytes, has_nan)`.
pub fn build_section6<'a>(values: impl Into<InputValues<'a>>) -> (Vec<u8>, bool) {
    let values = values.into();
    let has_nan = match values {
        InputValues::F32(s) => s.iter().any(|v| v.is_nan()),
        InputValues::F64(s) => s.iter().any(|v| v.is_nan()),
    };
    let mut sec6 = Vec::with_capacity(section6_len(values.len(), has_nan));
    append_section6(&mut sec6, values, has_nan);
    (sec6, has_nan)
}

fn append_section5_simple_like(
    out: &mut Vec<u8>,
    drt: u16,
    n_coded: usize,
    sp: &ScaleParams,
) -> Result<(), EncodeError> {
    let start = out.len();
    out.resize(start + 21, 0);
    let sec5 = &mut out[start..start + 21];
    sec5[0..4].copy_from_slice(&21u32.to_be_bytes());
    sec5[4] = 5;
    sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
    sec5[9..11].copy_from_slice(&drt.to_be_bytes());
    sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
    sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
    sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
    sec5[19] = sp.bpv;
    sec5[20] = 0; // original field type = floating point
    Ok(())
}

/// Non-negative fast quantization without calling `libm::round` on x86_64 SSE2.
#[inline(always)]
fn quantize_nonneg(c: f64, max_int_f: f64, max_int: u64) -> u64 {
    if c <= 0.0 {
        0
    } else if c >= max_int_f {
        max_int
    } else {
        (c + 0.5) as u64
    }
}

#[inline(always)]
fn quantize_sample_scaled(
    v: f64,
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
) -> u64 {
    let scaled = if d_factor == 1.0 { v } else { v * d_factor };
    quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int)
}

macro_rules! pack_byte_aligned_dense {
    ($values:expr, $dst:expr, $chunk:expr, $dec_scale:expr, $d_factor:expr, $ref_f64:expr, $inv_bin:expr, $max_int_f:expr, $max_int:expr, $encode_fn:expr) => {{
        if $dec_scale == 0 {
            for (&v, slot) in $values.iter().zip($dst.chunks_exact_mut($chunk)) {
                let q = quantize_nonneg((v.as_f64() - $ref_f64) * $inv_bin, $max_int_f, $max_int);
                $encode_fn(q, slot);
            }
        } else {
            for (&v, slot) in $values.iter().zip($dst.chunks_exact_mut($chunk)) {
                let q = quantize_nonneg(
                    (v.as_f64() * $d_factor - $ref_f64) * $inv_bin,
                    $max_int_f,
                    $max_int,
                );
                $encode_fn(q, slot);
            }
        }
    }};
}

fn append_simple_payload_slice<T: InputFloat>(
    out: &mut Vec<u8>,
    values: &[T],
    has_nan: bool,
    n_coded: usize,
    sp: &ScaleParams,
) {
    let payload_len = (n_coded * sp.bpv as usize).div_ceil(8);
    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    let d_factor = if sp.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(sp.dec_scale as i32)
    };
    let ref_f64 = sp.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int = (1u64 << sp.bpv) - 1;
    let max_int_f = max_int as f64;

    if !has_nan {
        match sp.bpv {
            8 => {
                let start = out.len();
                out.resize(start + n_coded, 0);
                let dst = &mut out[start..start + n_coded];
                pack_byte_aligned_dense!(
                    values,
                    dst,
                    1,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| slot[0] = q as u8
                );
                return;
            }
            16 => {
                let start = out.len();
                out.resize(start + payload_len, 0);
                let dst = &mut out[start..start + payload_len];
                pack_byte_aligned_dense!(
                    values,
                    dst,
                    2,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| slot.copy_from_slice(&(q as u16).to_be_bytes())
                );
                return;
            }
            24 => {
                let start = out.len();
                out.resize(start + payload_len, 0);
                let dst = &mut out[start..start + payload_len];
                pack_byte_aligned_dense!(
                    values,
                    dst,
                    3,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| {
                        let q32 = q as u32;
                        slot[0] = ((q32 >> 16) & 0xff) as u8;
                        slot[1] = ((q32 >> 8) & 0xff) as u8;
                        slot[2] = (q32 & 0xff) as u8;
                    }
                );
                return;
            }
            32 => {
                let start = out.len();
                out.resize(start + payload_len, 0);
                let dst = &mut out[start..start + payload_len];
                pack_byte_aligned_dense!(
                    values,
                    dst,
                    4,
                    sp.dec_scale,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                    |q: u64, slot: &mut [u8]| slot.copy_from_slice(&(q as u32).to_be_bytes())
                );
                return;
            }
            bpv => {
                let mut bw = BitWriter::with_capacity_bits(n_coded * bpv as usize);
                if sp.dec_scale == 0 {
                    for &v in values {
                        let q =
                            quantize_nonneg((v.as_f64() - ref_f64) * inv_bin, max_int_f, max_int);
                        bw.write_bits(q, bpv);
                    }
                } else {
                    for &v in values {
                        let q = quantize_nonneg(
                            (v.as_f64() * d_factor - ref_f64) * inv_bin,
                            max_int_f,
                            max_int,
                        );
                        bw.write_bits(q, bpv);
                    }
                }
                let payload = bw.finish();
                out.extend_from_slice(&payload);
                return;
            }
        }
    }

    match sp.bpv {
        8 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    );
                    out.push(q as u8);
                }
            }
        }
        16 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u16;
                    out.extend_from_slice(&q.to_be_bytes());
                }
            }
        }
        24 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u32;
                    out.push(((q >> 16) & 0xff) as u8);
                    out.push(((q >> 8) & 0xff) as u8);
                    out.push((q & 0xff) as u8);
                }
            }
        }
        32 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u32;
                    out.extend_from_slice(&q.to_be_bytes());
                }
            }
        }
        bpv => {
            let mut bw = BitWriter::with_capacity_bits(n_coded * bpv as usize);
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    );
                    bw.write_bits(q, bpv);
                }
            }
            out.extend_from_slice(&bw.finish());
        }
    }
}

fn append_ieee_payload_slice<T: InputFloat>(
    out: &mut Vec<u8>,
    values: &[T],
    has_nan: bool,
    n_coded: usize,
    precision: u8,
) {
    let elem_bytes = if precision == 1 { 4 } else { 8 };
    let payload_len = n_coded * elem_bytes;
    let sec7_len = 5 + payload_len;
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    if !has_nan {
        let start = out.len();
        out.resize(start + payload_len, 0);
        let dst = &mut out[start..start + payload_len];
        if precision == 1 {
            for (&v, slot) in values.iter().zip(dst.chunks_exact_mut(4)) {
                slot.copy_from_slice(&v.as_f32().to_be_bytes());
            }
        } else {
            for (&v, slot) in values.iter().zip(dst.chunks_exact_mut(8)) {
                slot.copy_from_slice(&v.as_f64().to_be_bytes());
            }
        }
    } else if precision == 1 {
        for &v in values {
            if !v.is_nan_val() {
                out.extend_from_slice(&v.as_f32().to_be_bytes());
            }
        }
    } else {
        for &v in values {
            if !v.is_nan_val() {
                out.extend_from_slice(&v.as_f64().to_be_bytes());
            }
        }
    }
}

fn fill_png_pixels_slice<T: InputFloat>(
    raw_pixels: &mut Vec<u8>,
    values: &[T],
    sp: &ScaleParams,
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
) {
    match sp.bpv {
        8 => {
            for &v in values {
                if !v.is_nan_val() {
                    raw_pixels.push(quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u8);
                }
            }
        }
        16 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u16;
                    raw_pixels.extend_from_slice(&q.to_be_bytes());
                }
            }
        }
        24 => {
            for &v in values {
                if !v.is_nan_val() {
                    let q = quantize_sample_scaled(
                        v.as_f64(),
                        d_factor,
                        ref_f64,
                        inv_bin,
                        max_int_f,
                        max_int,
                    ) as u32;
                    raw_pixels.push(((q >> 16) & 0xff) as u8);
                    raw_pixels.push(((q >> 8) & 0xff) as u8);
                    raw_pixels.push((q & 0xff) as u8);
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Estimate the encoded byte count of Sections 5, 6, and 7 for buffer preallocation
/// and wavefront scheduling.
#[inline]
pub fn estimate_sections_5_6_7_len(values_len: usize, packing: PackingSpec) -> usize {
    match packing {
        PackingSpec::Simple { bits_per_value, .. } | PackingSpec::Png { bits_per_value, .. } => {
            21 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
        }
        PackingSpec::Jpeg2000 { bits_per_value, .. } => {
            23 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8).max(128)
        }
        PackingSpec::Ieee { precision } => {
            12 + 6 + 5 + values_len * if precision == 1 { 4 } else { 8 }
        }
        PackingSpec::Ccsds { bits_per_value, .. } => {
            25 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
        }
        PackingSpec::Complex {
            bits_per_value,
            spatial_diff_order,
            ..
        } => {
            let sec5 = if spatial_diff_order > 0 { 49 } else { 47 };
            sec5 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
        }
        PackingSpec::SpectralSimple { bits_per_value, .. } => {
            24 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
        }
        PackingSpec::SpectralComplex { bits_per_value, .. } => {
            35 + 6
                + 5
                + (values_len * bits_per_value as usize)
                    .div_ceil(8)
                    .max(values_len * 4)
        }
        PackingSpec::LogSimple { bits_per_value, .. } => {
            25 + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
        }
        PackingSpec::RunLength { bits_per_value, .. } => {
            let bpv = if bits_per_value == 0 {
                8
            } else {
                bits_per_value as usize
            };
            23 + 6 + 5 + values_len * bpv.div_ceil(8)
        }
    }
}

#[inline]
fn infer_triangular_truncation(n_vals: usize) -> Result<(u32, u32, u32), EncodeError> {
    if n_vals < 2 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("spectral field requires at least 2 coefficients, got {n_vals}"),
        });
    }
    let j = (((1.0 + 4.0 * n_vals as f64).sqrt() - 3.0) / 2.0).round() as usize;
    if (j + 1) * (j + 2) != n_vals {
        return Err(EncodeError::InvalidParameter {
            msg: format!("cannot infer triangular spectral truncation J=K=M from {n_vals} values"),
        });
    }
    let ju = j as u32;
    Ok((ju, ju, ju))
}

/// Encode GRIB2 Sections 5, 6, and 7 directly into `out`.
pub fn append_grib2_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(), EncodeError> {
    append_grib2_sections_5_6_7_with_spectral(out, values, packing, ni, nj, None)
}

pub(crate) fn append_grib2_sections_5_6_7_with_spectral<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
    spectral_trunc: Option<(u32, u32, u32)>,
) -> Result<(), EncodeError> {
    let values = values.into();

    match packing {
        PackingSpec::Simple {
            bits_per_value,
            decimal_scale_factor,
        } => {
            if bits_per_value > 32 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("simple packing bits_per_value={bits_per_value} exceeds max 32"),
                });
            }
            let scan = scan_values(values)?;
            let sp = compute_scale_params_from_scan(&scan, bits_per_value, decimal_scale_factor)?;

            let payload_len = if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
                0
            } else {
                (scan.n_coded * sp.bpv as usize).div_ceil(8)
            };
            out.reserve(21 + section6_len(values.len(), scan.has_nan) + 5 + payload_len);

            append_section5_simple_like(out, 0, scan.n_coded, &sp)?;
            append_section6(out, values, scan.has_nan);

            if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
                out.extend_from_slice(&[0, 0, 0, 5, 7]);
                return Ok(());
            }

            match values {
                InputValues::F32(s) => {
                    append_simple_payload_slice(out, s, scan.has_nan, scan.n_coded, &sp);
                }
                InputValues::F64(s) => {
                    append_simple_payload_slice(out, s, scan.has_nan, scan.n_coded, &sp);
                }
            }
            Ok(())
        }
        PackingSpec::Ieee { precision } => {
            if precision != 1 && precision != 2 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("IEEE packing precision={precision} must be 1 (f32) or 2 (f64)"),
                });
            }
            let (n_nan, values_len) = match values {
                InputValues::F32(s) => (s.iter().filter(|v| v.is_nan()).count(), s.len()),
                InputValues::F64(s) => (s.iter().filter(|v| v.is_nan()).count(), s.len()),
            };
            let has_nan = n_nan > 0;
            let n_coded = values_len - n_nan;
            let elem_bytes = if precision == 1 { 4 } else { 8 };
            let payload_len = n_coded * elem_bytes;

            out.reserve(12 + section6_len(values_len, has_nan) + 5 + payload_len);

            let s5_start = out.len();
            out.resize(s5_start + 12, 0);
            let sec5 = &mut out[s5_start..s5_start + 12];
            sec5[0..4].copy_from_slice(&12u32.to_be_bytes());
            sec5[4] = 5;
            sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
            sec5[9..11].copy_from_slice(&4u16.to_be_bytes());
            sec5[11] = precision;

            append_section6(out, values, has_nan);

            match values {
                InputValues::F32(s) => {
                    append_ieee_payload_slice(out, s, has_nan, n_coded, precision);
                }
                InputValues::F64(s) => {
                    append_ieee_payload_slice(out, s, has_nan, n_coded, precision);
                }
            }
            Ok(())
        }
        PackingSpec::Jpeg2000 {
            bits_per_value,
            decimal_scale_factor,
            compression_type,
            compression_ratio,
        } => {
            if bits_per_value > 32 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("JPEG2000 packing bits_per_value={bits_per_value} exceeds max 32"),
                });
            }
            if compression_type > 1 {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "JPEG2000 compression_type={compression_type} must be 0 (lossless) or 1 (lossy)"
                    ),
                });
            }
            let scan = scan_values(values)?;
            let sp = compute_scale_params_from_scan(&scan, bits_per_value, decimal_scale_factor)?;

            out.reserve(23 + section6_len(values.len(), scan.has_nan) + 5);
            let s5_start = out.len();
            append_section5_simple_like(out, 40, scan.n_coded, &sp)?;
            out.push(compression_type);
            out.push(compression_ratio);
            out[s5_start..s5_start + 4].copy_from_slice(&23u32.to_be_bytes());

            append_section6(out, values, scan.has_nan);

            if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
                out.extend_from_slice(&[0, 0, 0, 5, 7]);
                return Ok(());
            }

            let d_factor = if sp.dec_scale == 0 {
                1.0
            } else {
                10.0_f64.powi(sp.dec_scale as i32)
            };
            let ref_f64 = sp.ref_f32 as f64;
            let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
            let max_int = (1u64 << sp.bpv) - 1;
            let max_int_f = max_int as f64;

            let (width, height) = match (ni, nj) {
                (Some(w), Some(h))
                    if !scan.has_nan
                        && w > 0
                        && h > 0
                        && (w as usize).saturating_mul(h as usize) == scan.n_coded =>
                {
                    (w as usize, h as usize)
                }
                _ => (scan.n_coded, 1usize),
            };

            let mut qvals = Vec::with_capacity(scan.n_coded);
            match values {
                InputValues::F32(s) => {
                    for &v in s {
                        if !v.is_nan_val() {
                            qvals.push(quantize_sample_scaled(
                                v.as_f64(),
                                d_factor,
                                ref_f64,
                                inv_bin,
                                max_int_f,
                                max_int,
                            ) as u32);
                        }
                    }
                }
                InputValues::F64(s) => {
                    for &v in s {
                        if !v.is_nan_val() {
                            qvals.push(quantize_sample_scaled(
                                v.as_f64(),
                                d_factor,
                                ref_f64,
                                inv_bin,
                                max_int_f,
                                max_int,
                            ) as u32);
                        }
                    }
                }
            }

            let j2k_bytes = crate::j2k::encode_j2k_u32(
                &qvals,
                width,
                height,
                sp.bpv,
                compression_type == 1,
                compression_ratio,
            )?;
            let sec7_len = (5 + j2k_bytes.len()) as u32;
            out.extend_from_slice(&sec7_len.to_be_bytes());
            out.push(7);
            out.extend_from_slice(&j2k_bytes);
            Ok(())
        }
        PackingSpec::Png {
            bits_per_value,
            decimal_scale_factor,
        } => {
            if !matches!(bits_per_value, 0 | 8 | 16 | 24) {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!(
                        "PNG packing bits_per_value={bits_per_value} must be 8, 16, or 24"
                    ),
                });
            }
            let scan = scan_values(values)?;
            let sp = compute_scale_params_from_scan(&scan, bits_per_value, decimal_scale_factor)?;

            out.reserve(21 + section6_len(values.len(), scan.has_nan) + 5);
            append_section5_simple_like(out, 41, scan.n_coded, &sp)?;
            append_section6(out, values, scan.has_nan);

            if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
                out.extend_from_slice(&[0, 0, 0, 5, 7]);
                return Ok(());
            }

            let d_factor = if sp.dec_scale == 0 {
                1.0
            } else {
                10.0_f64.powi(sp.dec_scale as i32)
            };
            let ref_f64 = sp.ref_f32 as f64;
            let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
            let max_int = (1u64 << sp.bpv) - 1;
            let max_int_f = max_int as f64;

            let (width, height) = match (ni, nj) {
                (Some(w), Some(h)) if (w as usize).saturating_mul(h as usize) == scan.n_coded => {
                    (w, h)
                }
                _ => (
                    u32::try_from(scan.n_coded).map_err(|_| EncodeError::InvalidParameter {
                        msg: format!("PNG coded point count {} exceeds u32::MAX", scan.n_coded),
                    })?,
                    1,
                ),
            };

            let (color_type, bit_depth, bytes_per_pixel) = match sp.bpv {
                8 => (ColorType::Grayscale, BitDepth::Eight, 1usize),
                16 => (ColorType::Grayscale, BitDepth::Sixteen, 2usize),
                24 => (ColorType::Rgb, BitDepth::Eight, 3usize),
                other => {
                    return Err(EncodeError::UnsupportedPacking {
                        msg: format!("unexpected PNG bits_per_value={other}"),
                    });
                }
            };

            let mut raw_pixels = Vec::with_capacity(scan.n_coded * bytes_per_pixel);
            match values {
                InputValues::F32(s) => fill_png_pixels_slice(
                    &mut raw_pixels,
                    s,
                    &sp,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                ),
                InputValues::F64(s) => fill_png_pixels_slice(
                    &mut raw_pixels,
                    s,
                    &sp,
                    d_factor,
                    ref_f64,
                    inv_bin,
                    max_int_f,
                    max_int,
                ),
            }

            let sec7_start = out.len();
            out.extend_from_slice(&[0, 0, 0, 0, 7]);
            {
                let mut encoder = PngEncoder::new(BufWriter::new(&mut *out), width, height);
                encoder.set_color(color_type);
                encoder.set_depth(bit_depth);
                let mut writer =
                    encoder
                        .write_header()
                        .map_err(|e| EncodeError::EncodingFailed {
                            msg: format!("PNG header write failed: {e}"),
                        })?;
                writer
                    .write_image_data(&raw_pixels)
                    .map_err(|e| EncodeError::EncodingFailed {
                        msg: format!("PNG image write failed: {e}"),
                    })?;
            }
            let sec7_len = (out.len() - sec7_start) as u32;
            out[sec7_start..sec7_start + 4].copy_from_slice(&sec7_len.to_be_bytes());
            Ok(())
        }
        PackingSpec::Ccsds {
            bits_per_value,
            decimal_scale_factor,
            block_size,
            rsi,
            flags,
        } => crate::encode::ccsds::append_ccsds_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            block_size,
            rsi,
            flags,
        ),
        PackingSpec::Complex {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order,
        } => crate::encode::complex::append_complex_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order,
        ),
        PackingSpec::SpectralSimple {
            bits_per_value,
            decimal_scale_factor,
        } => crate::encode::extra_codecs::append_spectral_simple_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
        ),
        PackingSpec::SpectralComplex {
            bits_per_value,
            decimal_scale_factor,
            sub_trunc,
            laplacian_bits,
        } => {
            let (j, k, m) = match spectral_trunc {
                Some(t) => t,
                None => infer_triangular_truncation(values.len())?,
            };
            let s = sub_trunc.unwrap_or_else(|| ((j / 2).min(10)) as u16);
            let lap = laplacian_bits.map(f64::from_bits);
            crate::encode::extra_codecs::append_spectral_complex_sections_5_6_7(
                out,
                values,
                j,
                k,
                m,
                s,
                s,
                s,
                bits_per_value,
                decimal_scale_factor,
                lap,
            )
        }
        PackingSpec::LogSimple {
            bits_per_value,
            decimal_scale_factor,
            pre_processing_param_bits,
        } => crate::encode::extra_codecs::append_log_simple_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            pre_processing_param_bits.map(f32::from_bits),
        ),
        PackingSpec::RunLength {
            bits_per_value,
            decimal_scale_factor,
        } => crate::encode::extra_codecs::append_run_length_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            None,
        ),
    }
}

/// Encode GRIB2 Sections 5, 6, and 7 for `values` according to `packing`.
pub fn pack_grib2_sections_5_6_7<'a>(
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), EncodeError> {
    let mut combined = Vec::new();
    append_grib2_sections_5_6_7(&mut combined, values, packing, ni, nj)?;
    let s5_len = u32::from_be_bytes([combined[0], combined[1], combined[2], combined[3]]) as usize;
    let s6_off = s5_len;
    let s6_len = u32::from_be_bytes([
        combined[s6_off],
        combined[s6_off + 1],
        combined[s6_off + 2],
        combined[s6_off + 3],
    ]) as usize;
    let s7_off = s6_off + s6_len;
    Ok((
        combined[..s5_len].to_vec(),
        combined[s6_off..s7_off].to_vec(),
        combined[s7_off..].to_vec(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::decode_submessage;
    use crate::decode::DecodeOptions;
    use crate::encode::{encode_grib2_message, Grib2EncodeSpec, GridSpec};
    use crate::header::{extract_submessage_grid, scan_bytes};

    #[test]
    fn simple_packing_25_to_32_bit_dense_and_bitmap_roundtrip() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
            lat_first: 30.0,
            lat_last: 10.0,
            lon_first: 100.0,
            lon_last: 130.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let dense: Vec<f64> = (0..12)
            .map(|i| 1000.0 + (i as f64) * 123_456.789_012)
            .collect();
        let mut bitmap_vals = dense.clone();
        bitmap_vals[2] = f64::NAN;
        bitmap_vals[7] = f64::NAN;

        for bpv in [25u8, 28, 31, 32] {
            for (vals, has_nan) in [(&dense, false), (&bitmap_vals, true)] {
                let msg = encode_grib2_message(
                    InputValues::F64(vals),
                    &spec,
                    PackingSpec::Simple {
                        bits_per_value: bpv,
                        decimal_scale_factor: 0,
                    },
                )
                .unwrap();

                let subs = scan_bytes(&msg);
                assert_eq!(subs.len(), 1);
                let grid = extract_submessage_grid(&msg, &subs[0]);
                let mut out = vec![0.0_f64; 12];
                let mut os = OutputSlice::F64(&mut out);
                decode_submessage(
                    &msg,
                    &subs[0],
                    &grid,
                    DecodeOptions {
                        missing_value: f64::NAN,
                        apply_alternative_row_scan: false,
                    },
                    &mut os,
                )
                .unwrap();

                let tol = (dense[11] - dense[0]) / (((1u64 << bpv) - 1) as f64) * 2.0;
                for i in 0..12 {
                    if has_nan && (i == 2 || i == 7) {
                        assert!(out[i].is_nan(), "bpv={bpv} idx={i} expected NaN");
                    } else {
                        let err = (out[i] - vals[i]).abs();
                        assert!(
                            err <= tol.max(1e-4),
                            "bpv={bpv} has_nan={has_nan} idx={i} got={} expected={} err={err} tol={tol}",
                            out[i],
                            vals[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn jpeg2000_5_40_encode_decode_roundtrip_dense_bitmap_and_constant() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 5,
            nj: 4,
            lat_first: 30.0,
            lat_last: 10.0,
            lon_first: 100.0,
            lon_last: 140.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        // Dense 16-bit & 32-bit lossless + lossy + bitmap + constant
        let dense: Vec<f64> = (0..20).map(|i| 250.0 + (i as f64) * 1.25).collect();
        let mut with_nan = dense.clone();
        with_nan[3] = f64::NAN;
        with_nan[14] = f64::NAN;
        let constant = vec![273.15_f64; 20];

        for (vals, packing) in [
            (
                &dense,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            ),
            (
                &dense,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 28,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            ),
            (
                &dense,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 32,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            ),
            (
                &with_nan,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 20,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            ),
            (
                &constant,
                PackingSpec::Jpeg2000 {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            ),
        ] {
            let msg = encode_grib2_message(InputValues::F64(vals), &spec, packing).unwrap();
            let subs = scan_bytes(&msg);
            let grid = extract_submessage_grid(&msg, &subs[0]);
            let mut out = vec![0.0_f64; 20];
            let mut os = OutputSlice::F64(&mut out);
            decode_submessage(
                &msg,
                &subs[0],
                &grid,
                DecodeOptions {
                    missing_value: f64::NAN,
                    apply_alternative_row_scan: false,
                },
                &mut os,
            )
            .unwrap();
            for i in 0..20 {
                if vals[i].is_nan() {
                    assert!(out[i].is_nan());
                } else {
                    assert!(
                        (out[i] - vals[i]).abs() < 1e-3,
                        "mismatch at {i}: {} vs {}",
                        out[i],
                        vals[i]
                    );
                }
            }
        }
    }

    #[test]
    fn jpeg2000_5_40_large_1d_bitmap_and_65536_eccodes_crosscheck() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let mut spec_2d = Grib2EncodeSpec::default();
        spec_2d.grid = GridSpec::RegularLl {
            ni: 360,
            nj: 181,
            lat_first: 90.0,
            lat_last: -90.0,
            lon_first: 0.0,
            lon_last: 359.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        // 181*360 = 65,160 points with 3,200 NaNs -> 61,960 coded points (1D strip > 32,768)
        let mut bitmap_181x360 = vec![0.0_f64; 181 * 360];
        let mut coded = 0usize;
        for (i, slot) in bitmap_181x360.iter_mut().enumerate() {
            if i % 20 == 0 && coded + (181 * 360 - i) > 61_960 {
                *slot = f64::NAN;
            } else {
                *slot = 200.0 + ((i as f64) * 0.0025);
                coded += 1;
            }
        }
        assert_eq!(coded, 61_960);

        let mut spec_1d = Grib2EncodeSpec::default();
        spec_1d.grid = GridSpec::RegularLl {
            ni: 65_536,
            nj: 1,
            lat_first: 0.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 100.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals_65536: Vec<f64> = (0..65_536).map(|i| (i % 16384) as f64).collect();

        for (spec, vals, bpv) in [
            (&spec_2d, &bitmap_181x360, 8u8),
            (&spec_2d, &bitmap_181x360, 16u8),
            (&spec_2d, &bitmap_181x360, 25u8),
            (&spec_1d, &vals_65536, 16u8),
            (&spec_1d, &vals_65536, 25u8),
        ] {
            let msg = encode_grib2_message(
                InputValues::F64(vals),
                spec,
                PackingSpec::Jpeg2000 {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                    compression_type: 0,
                    compression_ratio: 255,
                },
            )
            .unwrap();

            let subs = scan_bytes(&msg);
            let grid = extract_submessage_grid(&msg, &subs[0]);
            let mut out = vec![0.0_f64; vals.len()];
            let mut os = OutputSlice::F64(&mut out);
            decode_submessage(
                &msg,
                &subs[0],
                &grid,
                DecodeOptions {
                    missing_value: f64::NAN,
                    apply_alternative_row_scan: false,
                },
                &mut os,
            )
            .unwrap();

            // Verify against ecCodes 2.50.0 when installed in the environment.
            let py_script = "
import sys, eccodes, struct
raw = sys.stdin.buffer.read()
gid = eccodes.codes_new_from_message(raw)
eccodes.codes_set(gid, 'missingValue', -9999.0)
vals = eccodes.codes_get_values(gid)
eccodes.codes_release(gid)
sys.stdout.buffer.write(struct.pack(f'<{len(vals)}d', *vals))
";
            let mut child = match Command::new("python3")
                .args(["-B", "-c", py_script])
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
            {
                Ok(c) => c,
                Err(_) => continue,
            };
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&msg).unwrap();
            }
            let output = child.wait_with_output().unwrap();
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                if stderr.contains("No module named 'eccodes'")
                    || stderr.contains("Unable to load ecCodes")
                {
                    continue;
                }
                panic!("ecCodes failed for bpv={bpv}: {stderr}");
            }
            assert_eq!(output.stdout.len(), vals.len() * 8);
            for (i, chunk) in output.stdout.chunks_exact(8).enumerate() {
                let ec_val = f64::from_le_bytes(chunk.try_into().unwrap());
                if out[i].is_nan() {
                    assert_eq!(ec_val, -9999.0, "bitmap NaN mismatch at {i} bpv={bpv}");
                } else {
                    assert!(
                        (out[i] - ec_val).abs() < 1e-12,
                        "gribx vs ecCodes mismatch at {i} bpv={bpv}: {} vs {}",
                        out[i],
                        ec_val
                    );
                }
            }
        }
    }
}
