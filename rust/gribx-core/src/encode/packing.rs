//! WMO sign-magnitude integer encoders, fast MSB-first `BitWriter`,
//! Section 6 bitmap builder, and GRIB2 data packing (`5.0` Simple, `5.2`/`5.3` Complex/SPD, `5.4` IEEE, `5.40` JPEG2000, `5.41` PNG, `5.42` CCSDS, `5.50001`/`5.50002` SecondOrder).

use std::io::BufWriter;

use png::{BitDepth, ColorType, Encoder as PngEncoder};

use crate::bitstream::{codes_pow10, codes_pow2};
use crate::decode::{build_complex_jump_info_from_capture, JumpInfo};
use crate::encode::common::{
    align_bits_acc, append_nan_section6 as append_section6, compute_scale_params,
    compute_scale_params_from_minmax, maxn_u64, quantize_nonneg, scan_values, write_bits_acc,
    InputFloat, ScaleParams, ValueScan,
};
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
    /// Template `5.0`: Grid point data - simple packing (`bits_per_value` in `0..=64`).
    Simple {
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    /// Template `5.1`: Matrix values at grid point - simple packing (`bits_per_value` in `0..=64`).
    SimpleMatrix {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        nr: u16,
        nc: u16,
        matrix_bitmaps_present: bool,
    },
    /// Template `5.2` / `5.3`: Complex packing (`spatial_diff_order=0`) and spatial differencing (`1 | 2`).
    Complex {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        spatial_diff_order: u8,
    },
    /// Template `5.50001` / `5.50002`: ECMWF second-order grid packing (`drt`: `50001 | 50002`).
    SecondOrder {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        spatial_diff_order: u8,
        boustrophedonic: bool,
        drt: u16,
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
    /// Template `5.50000`: Spectral data - IEEE floating point (`precision=1` f32, `precision=2` f64).
    SpectralIeee { precision: u8 },
    /// Template `5.53`: Bi-Fourier spectral LAM data - complex packing.
    BifourierComplex {
        bits_per_value: u8,
        decimal_scale_factor: i16,
        sub_i: Option<u16>,
        sub_j: Option<u16>,
        sub_trunc_type: u8,
        packing_mode_for_axes: u8,
        unpacked_precision: u8,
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

/// Rounding rule applied to discarded IEEE-754 mantissa bits during pre-packing quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizeMode {
    /// Round-to-nearest, ties to even on the retained IEEE-754 mantissa bits.
    #[default]
    RoundNearestEven,
    /// Truncate (round toward zero) trailing IEEE-754 mantissa bits.
    Truncate,
}

/// Explicit, typed configuration for pre-packing IEEE-754 mantissa quantization.
///
/// Strictly opt-in (`quantize_bits: None` by default), guaranteeing an exact lossless
/// zero-copy bypass when disabled. All bit-depth bounds are exposed as typed fields
/// with no hidden tunable constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizeConfig {
    /// Number of explicit IEEE-754 mantissa bits to retain (`None` = exact lossless bypass).
    pub quantize_bits: Option<u8>,
    /// Rounding rule applied to discarded mantissa bits.
    pub mode: QuantizeMode,
    /// Minimum permitted retained mantissa bit count (default `1`).
    pub min_mantissa_bits: u8,
    /// Maximum permitted retained mantissa bit count for `f32` inputs (default `23`).
    pub max_f32_mantissa_bits: u8,
    /// Maximum permitted retained mantissa bit count for `f64` inputs (default `52`).
    pub max_f64_mantissa_bits: u8,
    /// Preserve constant (and constant+NaN) fields bit-for-bit without mantissa distortion.
    pub preserve_constant_fields: bool,
}

impl Default for QuantizeConfig {
    fn default() -> Self {
        Self {
            quantize_bits: None,
            mode: QuantizeMode::RoundNearestEven,
            min_mantissa_bits: 1,
            max_f32_mantissa_bits: 23,
            max_f64_mantissa_bits: 52,
            preserve_constant_fields: true,
        }
    }
}

impl QuantizeConfig {
    /// Construct a `QuantizeConfig` with `quantize_bits` and standard IEEE-754 bounds.
    #[inline]
    pub fn with_bits(quantize_bits: Option<u8>) -> Self {
        Self {
            quantize_bits,
            ..Self::default()
        }
    }

    /// Validate configuration bounds independently of input slice dtype.
    pub fn validate_bounds(&self) -> Result<(), EncodeError> {
        if self.min_mantissa_bits == 0 {
            return Err(EncodeError::InvalidParameter {
                msg: "min_mantissa_bits must be >= 1".to_string(),
            });
        }
        if self.max_f32_mantissa_bits > 23 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "max_f32_mantissa_bits={} exceeds IEEE-754 f32 mantissa width 23",
                    self.max_f32_mantissa_bits
                ),
            });
        }
        if self.max_f64_mantissa_bits > 52 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "max_f64_mantissa_bits={} exceeds IEEE-754 f64 mantissa width 52",
                    self.max_f64_mantissa_bits
                ),
            });
        }
        if self.min_mantissa_bits > self.max_f32_mantissa_bits
            || self.min_mantissa_bits > self.max_f64_mantissa_bits
        {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "min_mantissa_bits={} exceeds max_f32_mantissa_bits={} or max_f64_mantissa_bits={}",
                    self.min_mantissa_bits, self.max_f32_mantissa_bits, self.max_f64_mantissa_bits
                ),
            });
        }
        if let Some(bits) = self.quantize_bits {
            if bits < self.min_mantissa_bits || bits > self.max_f64_mantissa_bits {
                return Err(EncodeError::InvalidParameter {
                    msg: format!(
                        "quantize_bits={bits} out of valid range {}..={}; refusing to silently clamp",
                        self.min_mantissa_bits, self.max_f64_mantissa_bits
                    ),
                });
            }
        }
        Ok(())
    }

    /// Validate `quantize_bits` against the concrete `InputValues` dtype without silent clamping.
    pub fn validate_for_values(&self, values: InputValues<'_>) -> Result<Option<u8>, EncodeError> {
        self.validate_bounds()?;
        let Some(bits) = self.quantize_bits else {
            return Ok(None);
        };
        let (max_bits, dtype_name) = match values {
            InputValues::F32(_) => (self.max_f32_mantissa_bits, "f32"),
            InputValues::F64(_) => (self.max_f64_mantissa_bits, "f64"),
        };
        if bits < self.min_mantissa_bits || bits > max_bits {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "quantize_bits={bits} out of valid range {}..={max_bits} for {dtype_name} input; refusing to silently clamp",
                    self.min_mantissa_bits
                ),
            });
        }
        Ok(Some(bits))
    }
}

/// Result of optional pre-packing mantissa quantization (zero-copy borrow on bypass).
#[derive(Debug, Clone)]
pub enum QuantizedValues<'a> {
    Borrowed(InputValues<'a>),
    OwnedF32(Vec<f32>),
    OwnedF64(Vec<f64>),
}

impl<'a> QuantizedValues<'a> {
    /// Borrow as [`InputValues`] for Section 5/6/7 packing.
    #[inline]
    pub fn as_input_values(&self) -> InputValues<'_> {
        match self {
            Self::Borrowed(v) => *v,
            Self::OwnedF32(v) => InputValues::F32(v.as_slice()),
            Self::OwnedF64(v) => InputValues::F64(v.as_slice()),
        }
    }
}

#[inline(always)]
fn quantize_f32_sample(v: f32, keep_bits: u8, mode: QuantizeMode) -> f32 {
    if !v.is_finite() || v == 0.0 || keep_bits >= 23 {
        return v;
    }
    let shift = (23 - keep_bits) as u32;
    let bits = v.to_bits();
    let mask = !((1u32 << shift) - 1);
    match mode {
        QuantizeMode::Truncate => f32::from_bits(bits & mask),
        QuantizeMode::RoundNearestEven => {
            let half_bit = 1u32 << (shift - 1);
            let tie_bias = (half_bit - 1) + ((bits >> shift) & 1);
            let rounded = bits.wrapping_add(tie_bias) & mask;
            if (rounded & 0x7f80_0000) == 0x7f80_0000 {
                f32::from_bits(bits & mask)
            } else {
                f32::from_bits(rounded)
            }
        }
    }
}

#[inline(always)]
fn quantize_f64_sample(v: f64, keep_bits: u8, mode: QuantizeMode) -> f64 {
    if !v.is_finite() || v == 0.0 || keep_bits >= 52 {
        return v;
    }
    let shift = (52 - keep_bits) as u32;
    let bits = v.to_bits();
    let mask = !((1u64 << shift) - 1);
    match mode {
        QuantizeMode::Truncate => f64::from_bits(bits & mask),
        QuantizeMode::RoundNearestEven => {
            let half_bit = 1u64 << (shift - 1);
            let tie_bias = (half_bit - 1) + ((bits >> shift) & 1);
            let rounded = bits.wrapping_add(tie_bias) & mask;
            if (rounded & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000 {
                f64::from_bits(bits & mask)
            } else {
                f64::from_bits(rounded)
            }
        }
    }
}

fn slice_is_constant_or_all_nan<T: InputFloat + PartialEq>(slice: &[T]) -> bool {
    let mut first: Option<T> = None;
    for &v in slice {
        if v.is_nan_val() {
            continue;
        }
        if !v.is_finite_val() {
            return false;
        }
        match first {
            None => first = Some(v),
            Some(ref f) if v != *f => return false,
            Some(_) => {}
        }
    }
    true
}

/// Apply pre-packing IEEE-754 mantissa quantization according to `config`.
///
/// When `config.quantize_bits` is `None`, returns [`QuantizedValues::Borrowed`] with zero copy
/// and zero precision loss. NaNs, ±Inf, and (when `preserve_constant_fields` is enabled)
/// constant fields are preserved without distortion.
pub fn quantize_mantissa_values<'a>(
    values: InputValues<'a>,
    config: QuantizeConfig,
) -> Result<QuantizedValues<'a>, EncodeError> {
    let Some(keep_bits) = config.validate_for_values(values)? else {
        return Ok(QuantizedValues::Borrowed(values));
    };

    match values {
        InputValues::F32(s) => {
            if (config.preserve_constant_fields && slice_is_constant_or_all_nan(s))
                || keep_bits >= 23
            {
                return Ok(QuantizedValues::Borrowed(values));
            }
            let out = s
                .iter()
                .map(|&v| quantize_f32_sample(v, keep_bits, config.mode))
                .collect();
            Ok(QuantizedValues::OwnedF32(out))
        }
        InputValues::F64(s) => {
            if (config.preserve_constant_fields && slice_is_constant_or_all_nan(s))
                || keep_bits >= 52
            {
                return Ok(QuantizedValues::Borrowed(values));
            }
            let out = s
                .iter()
                .map(|&v| quantize_f64_sample(v, keep_bits, config.mode))
                .collect();
            Ok(QuantizedValues::OwnedF64(out))
        }
    }
}

/// Encoding pre-processing options for GRIB2 data sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EncodeOptions {
    /// Optional pre-packing IEEE-754 mantissa quantization filter.
    pub quantize: QuantizeConfig,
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
        write_bits_acc(
            &mut self.buf,
            &mut self.acc,
            &mut self.bits_in_acc,
            value,
            nbits,
        );
    }

    #[inline]
    pub fn finish(mut self) -> Vec<u8> {
        align_bits_acc(&mut self.buf, &mut self.acc, &mut self.bits_in_acc);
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
        write_bits_acc(self.buf, &mut self.acc, &mut self.bits_in_acc, value, nbits);
    }

    #[inline]
    pub(crate) fn align_to_byte(&mut self) {
        align_bits_acc(self.buf, &mut self.acc, &mut self.bits_in_acc);
    }
}

#[inline]
fn compute_scale_params_from_scan(
    scan: &ValueScan,
    requested_bpv: u8,
    requested_dec_scale: i16,
) -> Result<ScaleParams, EncodeError> {
    compute_scale_params(scan, requested_bpv, requested_dec_scale, None)
}

#[inline]
fn section6_len(values_len: usize, has_nan: bool) -> usize {
    if has_nan {
        6 + values_len.div_ceil(8)
    } else {
        6
    }
}

/// Build GRIB2 Section 6 (Bitmap Section).
/// Returns `(sec6_bytes, has_nan)`.
#[inline]
pub fn build_section6<'a>(values: impl Into<InputValues<'a>>) -> (Vec<u8>, bool) {
    build_section6_inner(values.into())
}

fn build_section6_inner(values: InputValues<'_>) -> (Vec<u8>, bool) {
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

#[inline(always)]
fn quantize_val<T: InputFloat, const HAS_DEC: bool>(
    v: T,
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
) -> u64 {
    let scaled = if HAS_DEC {
        v.as_f64() * d_factor
    } else {
        v.as_f64()
    };
    quantize_nonneg((scaled - ref_f64) * inv_bin, max_int_f, max_int)
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot-path dense simple packer takes precomputed scaling reciprocals and quantization bounds directly"
)]
fn append_simple_dense_impl<T: InputFloat, const HAS_DEC: bool>(
    out: &mut Vec<u8>,
    values: &[T],
    bpv: u8,
    d_factor: f64,
    ref_f64: f64,
    inv_bin: f64,
    max_int_f: f64,
    max_int: u64,
) {
    match bpv {
        8 => {
            let mut buf = [0u8; 512];
            for chunk in values.chunks(512) {
                for (dst, &v) in buf.iter_mut().zip(chunk) {
                    *dst = quantize_val::<T, HAS_DEC>(
                        v, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u8;
                }
                out.extend_from_slice(&buf[..chunk.len()]);
            }
        }
        12 => {
            let mut buf = [0u8; 510]; // 340 samples = 170 pairs = 510 bytes
            for chunk in values.chunks(340) {
                let mut pairs = chunk.chunks_exact(2);
                let mut pos = 0usize;
                for pair in &mut pairs {
                    let q0 = quantize_val::<T, HAS_DEC>(
                        pair[0], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u16;
                    let q1 = quantize_val::<T, HAS_DEC>(
                        pair[1], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u16;
                    buf[pos] = (q0 >> 4) as u8;
                    buf[pos + 1] = (((q0 & 0x0f) << 4) | (q1 >> 8)) as u8;
                    buf[pos + 2] = (q1 & 0xff) as u8;
                    pos += 3;
                }
                if let [last] = pairs.remainder() {
                    let q = quantize_val::<T, HAS_DEC>(
                        *last, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u16;
                    buf[pos] = (q >> 4) as u8;
                    buf[pos + 1] = ((q & 0x0f) << 4) as u8;
                    pos += 2;
                }
                out.extend_from_slice(&buf[..pos]);
            }
        }
        16 => {
            let mut buf = [0u8; 512]; // 256 samples = 64 quads = 512 bytes
            for chunk in values.chunks(256) {
                let mut quads = chunk.chunks_exact(4);
                let mut pos = 0usize;
                for quad in &mut quads {
                    let q0 = quantize_val::<T, HAS_DEC>(
                        quad[0], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    let q1 = quantize_val::<T, HAS_DEC>(
                        quad[1], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    let q2 = quantize_val::<T, HAS_DEC>(
                        quad[2], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    let q3 = quantize_val::<T, HAS_DEC>(
                        quad[3], d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    let packed = (q0 << 48) | (q1 << 32) | (q2 << 16) | q3;
                    buf[pos..pos + 8].copy_from_slice(&packed.to_be_bytes());
                    pos += 8;
                }
                for &v in quads.remainder() {
                    let q = quantize_val::<T, HAS_DEC>(
                        v, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u16;
                    buf[pos..pos + 2].copy_from_slice(&q.to_be_bytes());
                    pos += 2;
                }
                out.extend_from_slice(&buf[..pos]);
            }
        }
        24 => {
            let mut buf = [0u8; 510]; // 170 samples * 3 = 510 bytes
            for chunk in values.chunks(170) {
                let mut pos = 0usize;
                for &v in chunk {
                    let q = quantize_val::<T, HAS_DEC>(
                        v, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u32;
                    buf[pos] = ((q >> 16) & 0xff) as u8;
                    buf[pos + 1] = ((q >> 8) & 0xff) as u8;
                    buf[pos + 2] = (q & 0xff) as u8;
                    pos += 3;
                }
                out.extend_from_slice(&buf[..pos]);
            }
        }
        32 => {
            let mut buf = [0u8; 512]; // 128 samples * 4 = 512 bytes
            for chunk in values.chunks(128) {
                let mut pos = 0usize;
                for &v in chunk {
                    let q = quantize_val::<T, HAS_DEC>(
                        v, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    ) as u32;
                    buf[pos..pos + 4].copy_from_slice(&q.to_be_bytes());
                    pos += 4;
                }
                out.extend_from_slice(&buf[..pos]);
            }
        }
        64 => {
            let mut buf = [0u8; 512]; // 64 samples * 8 = 512 bytes
            for chunk in values.chunks(64) {
                let mut pos = 0usize;
                for &v in chunk {
                    let q = quantize_val::<T, HAS_DEC>(
                        v, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    buf[pos..pos + 8].copy_from_slice(&q.to_be_bytes());
                    pos += 8;
                }
                out.extend_from_slice(&buf[..pos]);
            }
        }
        other => {
            let mut bw = DirectBitWriter::new(out);
            for &v in values {
                let q =
                    quantize_val::<T, HAS_DEC>(v, d_factor, ref_f64, inv_bin, max_int_f, max_int);
                bw.write_bits(q, other);
            }
            bw.align_to_byte();
        }
    }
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
    out.reserve(sec7_len);
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);

    let d_factor = if sp.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(sp.dec_scale as i32)
    };
    let ref_f64 = sp.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int = maxn_u64(sp.bpv);
    let max_int_f = max_int as f64;

    if !has_nan {
        if sp.dec_scale == 0 {
            append_simple_dense_impl::<T, false>(
                out, values, sp.bpv, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        } else {
            append_simple_dense_impl::<T, true>(
                out, values, sp.bpv, d_factor, ref_f64, inv_bin, max_int_f, max_int,
            );
        }
        return;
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
        64 => {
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
                    out.extend_from_slice(&q.to_be_bytes());
                }
            }
        }
        bpv => {
            let mut bw = DirectBitWriter::new(out);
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
            bw.align_to_byte();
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
        PackingSpec::SimpleMatrix { bits_per_value, .. } => {
            35 + 6 + values_len.div_ceil(8) + 5 + (values_len * bits_per_value as usize).div_ceil(8)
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
        PackingSpec::SecondOrder {
            bits_per_value,
            spatial_diff_order,
            drt,
            ..
        } => {
            let base = if drt == 50002 { 33 } else { 32 };
            let spd = if spatial_diff_order > 0 {
                1 + (spatial_diff_order as usize + 1) * 4
            } else {
                0
            };
            base + spd + 6 + 5 + (values_len * bits_per_value as usize).div_ceil(8)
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
        PackingSpec::SpectralIeee { precision } => {
            29 + 6 + 5 + values_len * if precision == 1 { 4 } else { 8 }
        }
        PackingSpec::BifourierComplex { bits_per_value, .. } => {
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

/// Encode GRIB2 Sections 5, 6, and 7 directly into `out` with explicit [`EncodeOptions`].
///
/// When `options.quantize.quantize_bits` is `None`, delegates directly with zero allocation
/// and zero behavioral difference.
#[inline]
pub fn append_grib2_sections_5_6_7_with_options<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    options: EncodeOptions,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(), EncodeError> {
    append_grib2_sections_5_6_7_full_with_options(
        out,
        values.into(),
        packing,
        options,
        ni,
        nj,
        None,
        false,
        None,
        None,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "central GRIB2 Section 5-7 dispatcher receives packing spec, encode options, grid/spectral metadata, and optional JumpInfo capture"
)]
pub(crate) fn append_grib2_sections_5_6_7_full_with_options(
    out: &mut Vec<u8>,
    raw_values: InputValues<'_>,
    packing: PackingSpec,
    options: EncodeOptions,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
    spectral_trunc: Option<(u32, u32, u32)>,
    bifourier_trunc: Option<(u32, u32, u8)>,
    jump_out: Option<&mut Option<crate::decode::JumpInfo>>,
) -> Result<(), EncodeError> {
    let quantized = quantize_mantissa_values(raw_values, options.quantize)?;
    append_grib2_sections_5_6_7_full_with_jump_info(
        out,
        quantized.as_input_values(),
        packing,
        ni,
        nj,
        pl,
        j_points_are_consecutive,
        spectral_trunc,
        bifourier_trunc,
        jump_out,
    )
}

/// Encode GRIB2 Sections 5, 6, and 7 directly into `out`.
#[inline]
pub fn append_grib2_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(), EncodeError> {
    append_grib2_sections_5_6_7_full(out, values.into(), packing, ni, nj, None, false, None, None)
}

/// Encode GRIB2 Sections 5, 6, and 7 directly into `out` with full row-geometry
/// metadata (`pl` row lengths for reduced grids and `j_points_are_consecutive` scan order).
#[inline]
pub fn append_grib2_sections_5_6_7_with_grid<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
) -> Result<(), EncodeError> {
    append_grib2_sections_5_6_7_full(
        out,
        values.into(),
        packing,
        ni,
        nj,
        pl,
        j_points_are_consecutive,
        None,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards packing spec and grid/spectral metadata to append_grib2_sections_5_6_7_full_with_options"
)]
#[inline]
pub(crate) fn append_grib2_sections_5_6_7_full(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
    spectral_trunc: Option<(u32, u32, u32)>,
    bifourier_trunc: Option<(u32, u32, u8)>,
) -> Result<(), EncodeError> {
    append_grib2_sections_5_6_7_full_with_jump_info(
        out,
        values,
        packing,
        ni,
        nj,
        pl,
        j_points_are_consecutive,
        spectral_trunc,
        bifourier_trunc,
        None,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "forwards packing spec, grid/spectral metadata, and JumpInfo capture slot to append_grib2_sections_5_6_7_full_with_options"
)]
pub(crate) fn append_grib2_sections_5_6_7_full_with_jump_info(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
    pl: Option<&[u32]>,
    j_points_are_consecutive: bool,
    spectral_trunc: Option<(u32, u32, u32)>,
    bifourier_trunc: Option<(u32, u32, u8)>,
    jump_out: Option<&mut Option<crate::decode::JumpInfo>>,
) -> Result<(), EncodeError> {
    match packing {
        PackingSpec::Simple {
            bits_per_value,
            decimal_scale_factor,
        } => {
            if bits_per_value > 64 {
                return Err(EncodeError::UnsupportedPacking {
                    msg: format!("simple packing bits_per_value={bits_per_value} exceeds max 64"),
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
        PackingSpec::SimpleMatrix {
            bits_per_value,
            decimal_scale_factor,
            nr,
            nc,
            matrix_bitmaps_present,
        } => append_matrix_sections_5_6_7(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            nr,
            nc,
            matrix_bitmaps_present,
        ),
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
        } => crate::encode::ccsds::append_ccsds_sections_5_6_7_with_jump_info(
            out,
            values,
            bits_per_value,
            decimal_scale_factor,
            block_size,
            rsi,
            flags,
            jump_out,
        ),
        PackingSpec::Complex {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order,
        } => {
            if bits_per_value <= 24 {
                crate::encode::complex::append_complex_sections_5_6_7_with_jump_info(
                    out,
                    values,
                    bits_per_value,
                    decimal_scale_factor,
                    spatial_diff_order,
                    jump_out,
                )
            } else {
                append_complex_wide_sections_5_6_7(
                    out,
                    values,
                    bits_per_value,
                    decimal_scale_factor,
                    spatial_diff_order,
                    jump_out,
                )
            }
        }
        PackingSpec::SecondOrder {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order,
            boustrophedonic,
            drt,
        } => {
            let mut eff_ni = ni;
            let mut eff_nj = nj;
            let mut owned_pl: Option<std::sync::Arc<[u32]>> = None;
            let mut eff_j_consec = j_points_are_consecutive;
            if boustrophedonic && pl.is_none() {
                if let Some(s3) = extract_sec3_from_msg_prefix(out) {
                    let g = crate::grid::parse_grib2_grid(s3, 0);
                    eff_ni = g.ni.or(eff_ni);
                    eff_nj = g.nj.or(eff_nj);
                    owned_pl = g.pl;
                    eff_j_consec = g.j_points_are_consecutive;
                }
            }
            let eff_pl = pl.or(owned_pl.as_deref());
            crate::encode::second_order::append_second_order_sections_5_6_7(
                out,
                values,
                bits_per_value,
                decimal_scale_factor,
                spatial_diff_order,
                boustrophedonic,
                drt,
                eff_ni,
                eff_nj,
                eff_pl,
                eff_j_consec,
            )
        }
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
        PackingSpec::SpectralIeee { precision } => {
            let (j, k, m) = match spectral_trunc {
                Some(t) => t,
                None => infer_triangular_truncation(values.len())?,
            };
            crate::encode::extra_codecs::append_spectral_ieee_sections_5_6_7(
                out, values, j, k, m, precision,
            )
        }
        PackingSpec::BifourierComplex {
            bits_per_value,
            decimal_scale_factor,
            sub_i,
            sub_j,
            sub_trunc_type,
            packing_mode_for_axes,
            unpacked_precision,
            laplacian_bits,
        } => {
            let (bif_i, bif_j, bif_trunc_type) = match bifourier_trunc {
                Some(t) => t,
                None => extract_bifourier_from_msg_prefix(out).ok_or_else(|| {
                    EncodeError::InvalidParameter {
                        msg: "BifourierComplex packing requires Bi-Fourier Section 3 (3.61-3.63) or append_bifourier_complex_sections_5_6_7".to_string(),
                    }
                })?,
            };
            let si = sub_i.unwrap_or_else(|| ((bif_i / 2).min(10)) as u16);
            let sj = sub_j.unwrap_or_else(|| ((bif_j / 2).min(10)) as u16);
            let lap = laplacian_bits.map(f64::from_bits);
            append_bifourier_complex_sections_5_6_7(
                out,
                values,
                bif_i,
                bif_j,
                bif_trunc_type,
                si,
                sj,
                sub_trunc_type,
                packing_mode_for_axes,
                bits_per_value,
                decimal_scale_factor,
                unpacked_precision,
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
#[inline]
pub fn pack_grib2_sections_5_6_7<'a>(
    values: impl Into<InputValues<'a>>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), EncodeError> {
    pack_grib2_sections_5_6_7_inner(values.into(), packing, ni, nj)
}

fn pack_grib2_sections_5_6_7_inner(
    values: InputValues<'_>,
    packing: PackingSpec,
    ni: Option<u32>,
    nj: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), EncodeError> {
    let mut combined = Vec::new();
    append_grib2_sections_5_6_7_full(
        &mut combined,
        values,
        packing,
        ni,
        nj,
        None,
        false,
        None,
        None,
    )?;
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

fn extract_sec3_from_msg_prefix(buf: &[u8]) -> Option<&[u8]> {
    if buf.len() < 40 || &buf[0..16] != &[0u8; 16] {
        return None;
    }
    let mut cur = 16usize;
    while cur + 5 <= buf.len() {
        let slen =
            u32::from_be_bytes([buf[cur], buf[cur + 1], buf[cur + 2], buf[cur + 3]]) as usize;
        let snum = buf[cur + 4];
        if slen < 5 || cur + slen > buf.len() {
            return None;
        }
        if snum == 3 {
            return Some(&buf[cur..cur + slen]);
        }
        cur += slen;
    }
    None
}

fn extract_bifourier_from_msg_prefix(buf: &[u8]) -> Option<(u32, u32, u8)> {
    let s3 = extract_sec3_from_msg_prefix(buf)?;
    if s3.len() >= 24 {
        let gdt = u16::from_be_bytes([s3[12], s3[13]]);
        if matches!(gdt, 61..=63) {
            let bif_i = u32::from_be_bytes([s3[15], s3[16], s3[17], s3[18]]);
            let bif_j = u32::from_be_bytes([s3[19], s3[20], s3[21], s3[22]]);
            return Some((bif_i, bif_j, s3[23]));
        }
    }
    None
}

fn append_matrix_sections_5_6_7(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    nr: u16,
    nc: u16,
    matrix_bitmaps_present: bool,
) -> Result<(), EncodeError> {
    if bits_per_value > 64 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("Template 5.1 bits_per_value={bits_per_value} exceeds max 64"),
        });
    }
    let scan = scan_values(values)?;
    let sp = compute_scale_params_from_scan(&scan, bits_per_value, decimal_scale_factor)?;

    let mut primary_bmp = Vec::new();
    let mut sec_bmp = Vec::new();
    if matrix_bitmaps_present {
        let datum_size = if nr > 0 && nc > 0 {
            (nr as usize) * (nc as usize)
        } else {
            1
        };
        if values.len() % datum_size != 0 {
            return Err(EncodeError::InvalidParameter {
                msg: format!(
                    "Template 5.1 values length {} not divisible by datum_size {}",
                    values.len(),
                    datum_size
                ),
            });
        }
        let n_matrices = values.len() / datum_size;
        primary_bmp.resize(n_matrices.div_ceil(8), 0);
        let mut active_flags = vec![false; values.len()];
        let mut active_count = 0usize;
        for m_idx in 0..n_matrices {
            let base = m_idx * datum_size;
            let mut any_valid = false;
            for j in 0..datum_size {
                let is_valid = match values {
                    InputValues::F32(s) => !s[base + j].is_nan(),
                    InputValues::F64(s) => !s[base + j].is_nan(),
                };
                if is_valid {
                    any_valid = true;
                    active_flags[base + j] = true;
                }
            }
            if any_valid {
                primary_bmp[m_idx >> 3] |= 1u8 << (7 - (m_idx & 7));
                active_count += 1;
            }
        }
        sec_bmp.resize((active_count * datum_size).div_ceil(8), 0);
        let mut sec_bit = 0usize;
        for m_idx in 0..n_matrices {
            if (primary_bmp[m_idx >> 3] >> (7 - (m_idx & 7))) & 1 != 0 {
                let base = m_idx * datum_size;
                for j in 0..datum_size {
                    if active_flags[base + j] {
                        sec_bmp[sec_bit >> 3] |= 1u8 << (7 - (sec_bit & 7));
                    }
                    sec_bit += 1;
                }
            }
        }
    }

    let sec5_len = 35 + sec_bmp.len();
    let s5_start = out.len();
    out.resize(s5_start + sec5_len, 0);
    {
        let sec5 = &mut out[s5_start..s5_start + sec5_len];
        sec5[0..4].copy_from_slice(&(sec5_len as u32).to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&(scan.n_coded as u32).to_be_bytes());
        sec5[9..11].copy_from_slice(&1u16.to_be_bytes());
        sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
        sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
        sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
        sec5[19] = sp.bpv;
        sec5[20] = u8::from(matrix_bitmaps_present);
        sec5[21..25].copy_from_slice(&(scan.n_coded as u32).to_be_bytes());
        sec5[25..27].copy_from_slice(&nr.to_be_bytes());
        sec5[27..29].copy_from_slice(&nc.to_be_bytes());
        // 29..35: coord value defs, NC1=0, NC2=0, physical significances = 0
        if !sec_bmp.is_empty() {
            sec5[35..].copy_from_slice(&sec_bmp);
        }
    }

    if matrix_bitmaps_present {
        let sec6_len = 6 + primary_bmp.len();
        out.extend_from_slice(&(sec6_len as u32).to_be_bytes());
        out.push(6);
        out.push(0);
        out.extend_from_slice(&primary_bmp);
    } else {
        append_section6(out, values, scan.has_nan);
    }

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

#[inline]
fn bits_needed_u64(val: u64) -> u8 {
    if val == 0 {
        0
    } else {
        (64 - val.leading_zeros()) as u8
    }
}

#[inline]
fn bits_needed_u128(val: u128) -> u8 {
    if val == 0 {
        0
    } else {
        (128 - val.leading_zeros()) as u8
    }
}

fn append_complex_wide_sections_5_6_7(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    spatial_diff_order: u8,
    jump_out: Option<&mut Option<JumpInfo>>,
) -> Result<(), EncodeError> {
    if bits_per_value > 64 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("complex packing bits_per_value={bits_per_value} exceeds max 64"),
        });
    }
    if spatial_diff_order > 2 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "unsupported GRIB2 complex spatial_diff_order={spatial_diff_order}; expected 0, 1, or 2"
            ),
        });
    }

    let scan = scan_values(values)?;
    let effective_order = if spatial_diff_order == 0 || scan.n_coded <= spatial_diff_order as usize
    {
        0u8
    } else {
        spatial_diff_order
    };
    let drt: u16 = if effective_order == 0 { 2 } else { 3 };
    let sp = compute_scale_params_from_scan(&scan, bits_per_value, decimal_scale_factor)?;

    let write_sec5 = |out: &mut Vec<u8>,
                      n_coded: usize,
                      drt: u16,
                      sp: &ScaleParams,
                      bpv: u8,
                      ngroups: usize,
                      ref_gw: u8,
                      nbits_gw: u8,
                      ref_gl: u32,
                      true_last: u32,
                      nbits_gl: u8,
                      order_spd: u8,
                      octets_extra: u8|
     -> Result<(), EncodeError> {
        let sec_len: usize = if drt == 3 { 49 } else { 47 };
        let start = out.len();
        out.resize(start + sec_len, 0);
        let sec5 = &mut out[start..start + sec_len];
        sec5[0..4].copy_from_slice(&(sec_len as u32).to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&(n_coded as u32).to_be_bytes());
        sec5[9..11].copy_from_slice(&drt.to_be_bytes());
        sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
        sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
        sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
        sec5[19] = bpv;
        sec5[20] = 0;
        sec5[21] = 1;
        sec5[22] = 0;
        sec5[23..27].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
        sec5[27..31].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
        sec5[31..35].copy_from_slice(&(ngroups as u32).to_be_bytes());
        sec5[35] = ref_gw;
        sec5[36] = nbits_gw;
        sec5[37..41].copy_from_slice(&ref_gl.to_be_bytes());
        sec5[41] = 1;
        sec5[42..46].copy_from_slice(&true_last.to_be_bytes());
        sec5[46] = nbits_gl;
        if drt == 3 {
            sec5[47] = order_spd;
            sec5[48] = octets_extra;
        }
        Ok(())
    };

    if sp.is_constant || sp.bpv == 0 || scan.n_coded == 0 {
        write_sec5(
            out,
            scan.n_coded,
            drt,
            &sp,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            effective_order,
            0,
        )?;
        let sec6_start = out.len();
        append_section6(out, values, scan.has_nan);
        let sec6_len = out.len() - sec6_start;
        let sec7_start = out.len();
        out.extend_from_slice(&[0, 0, 0, 5, 7]);
        if let Some(slot) = jump_out {
            *slot = Some(build_complex_jump_info_from_capture(
                0,
                0,
                0,
                scan.has_nan.then_some(sec6_start as u64),
                scan.has_nan.then_some(sec6_len as u64),
                (sec7_start + 5) as u64,
                0,
                drt,
                0,
                0,
                0,
                scan.n_coded,
                sp.ref_f32 as f64,
                codes_pow2(i32::from(sp.bin_scale)),
                codes_pow10(-i64::from(sp.dec_scale)),
                effective_order,
                0,
                [0, 0],
                0,
                0,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ));
        }
        return Ok(());
    }

    let d_factor = if sp.dec_scale == 0 {
        1.0
    } else {
        10.0_f64.powi(sp.dec_scale as i32)
    };
    let ref_f64 = sp.ref_f32 as f64;
    let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
    let max_int = maxn_u64(sp.bpv);
    let max_int_f = max_int as f64;

    let mut sec_val: Vec<i128> = Vec::with_capacity(scan.n_coded);
    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if !v.is_nan() {
                    let q = quantize_sample_scaled(
                        v as f64, d_factor, ref_f64, inv_bin, max_int_f, max_int,
                    );
                    sec_val.push(q as i128);
                }
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if !v.is_nan() {
                    let q =
                        quantize_sample_scaled(v, d_factor, ref_f64, inv_bin, max_int_f, max_int);
                    sec_val.push(q as i128);
                }
            }
        }
    }

    let mut extras = [0i128; 2];
    let mut bias = 0i128;
    let mut octets_extra = 0u8;
    let mut effective_order = effective_order;
    let mut drt = drt;
    if effective_order == 1 {
        let ex0 = sec_val[0];
        let mut min_diff = i128::MAX;
        let mut max_diff = i128::MIN;
        let mut prev = ex0;
        for &cur in sec_val.iter().skip(1) {
            let d = cur - prev;
            if d < min_diff {
                min_diff = d;
            }
            if d > max_diff {
                max_diff = d;
            }
            prev = cur;
        }
        let max_extra = ex0.unsigned_abs();
        let extra_bits = bits_needed_u128(max_extra).max(1);
        let bias_bits = bits_needed_u128(min_diff.unsigned_abs()) + 1;
        let needed_octets = extra_bits.max(bias_bits).div_ceil(8).max(1);
        let max_shifted = max_diff - min_diff;
        if needed_octets <= 8
            && max_extra <= (u64::MAX as u128)
            && max_shifted <= (u64::MAX as i128)
        {
            extras[0] = ex0;
            bias = min_diff;
            let mut prev = sec_val[0];
            for v in sec_val.iter_mut().skip(1) {
                let cur = *v;
                *v = (cur - prev) - bias;
                prev = cur;
            }
            sec_val[0] = sec_val[1];
            octets_extra = needed_octets;
        } else {
            // Fall back to Template 5.2 when order-1 SPD bias or residuals exceed 64-bit GRIB2 bounds.
            effective_order = 0;
            drt = 2;
        }
    } else if effective_order == 2 {
        let ex0 = sec_val[0];
        let ex1 = sec_val[1];
        let mut min_diff = i128::MAX;
        let mut max_diff = i128::MIN;
        let mut pen = ex0;
        let mut last = ex1;
        for &cur in sec_val.iter().skip(2) {
            let d = cur - 2 * last + pen;
            if d < min_diff {
                min_diff = d;
            }
            if d > max_diff {
                max_diff = d;
            }
            pen = last;
            last = cur;
        }
        let max_extra = ex0.unsigned_abs().max(ex1.unsigned_abs());
        let extra_bits = bits_needed_u128(max_extra).max(1);
        let bias_bits = bits_needed_u128(min_diff.unsigned_abs()) + 1;
        let needed_octets = extra_bits.max(bias_bits).div_ceil(8).max(1);
        let max_shifted = max_diff - min_diff;
        if needed_octets <= 8
            && max_extra <= (u64::MAX as u128)
            && max_shifted <= (u64::MAX as i128)
        {
            extras[0] = ex0;
            extras[1] = ex1;
            bias = min_diff;
            let mut pen = sec_val[0];
            let mut last = sec_val[1];
            for v in sec_val.iter_mut().skip(2) {
                let cur = *v;
                *v = (cur - 2 * last + pen) - bias;
                pen = last;
                last = cur;
            }
            sec_val[0] = sec_val[2];
            sec_val[1] = sec_val[2];
            octets_extra = needed_octets;
        } else {
            // Fall back to Template 5.2 when order-2 SPD bias or residuals exceed 64-bit GRIB2 bounds.
            effective_order = 0;
            drt = 2;
        }
    }

    // Group splitting with 64-bit dynamic range
    #[derive(Clone, Copy)]
    struct WideGroup {
        len: usize,
        min_val: i128,
        max_val: i128,
    }
    impl WideGroup {
        #[inline]
        fn width(&self) -> u8 {
            bits_needed_u128((self.max_val - self.min_val) as u128)
        }
    }

    let mut groups: Vec<WideGroup> = Vec::with_capacity((sec_val.len() / 32).clamp(1, 4096));
    let mut start = 0usize;
    let mut g_min = sec_val[0];
    let mut g_max = sec_val[0];
    let mut g_w = 0u8;
    for (i, &v) in sec_val.iter().enumerate().skip(1) {
        let cmin = g_min.min(v);
        let cmax = g_max.max(v);
        let cw = bits_needed_u128((cmax - cmin) as u128);
        if cw > g_w && (i - start) * ((cw - g_w) as usize) >= 24 {
            groups.push(WideGroup {
                len: i - start,
                min_val: g_min,
                max_val: g_max,
            });
            start = i;
            g_min = v;
            g_max = v;
            g_w = 0;
        } else {
            g_min = cmin;
            g_max = cmax;
            g_w = cw;
        }
    }
    groups.push(WideGroup {
        len: sec_val.len() - start,
        min_val: g_min,
        max_val: g_max,
    });

    let ngroups = groups.len();
    let max_ref = groups
        .iter()
        .map(|g| g.min_val.max(0) as u64)
        .max()
        .unwrap_or(0);
    let bpv = bits_needed_u64(max_ref);
    let min_width = groups.iter().map(WideGroup::width).min().unwrap_or(0);
    let max_width = groups.iter().map(WideGroup::width).max().unwrap_or(0);
    let nbits_gw = bits_needed_u64((max_width - min_width) as u64);

    let (ref_gl, true_last, nbits_gl) = if ngroups <= 1 {
        let l0 = groups.first().map_or(0, |g| g.len) as u32;
        (l0, l0, 0u8)
    } else {
        let min_l = groups[..ngroups - 1]
            .iter()
            .map(|g| g.len)
            .min()
            .unwrap_or(0);
        let max_l = groups[..ngroups - 1]
            .iter()
            .map(|g| g.len)
            .max()
            .unwrap_or(0);
        (
            min_l as u32,
            groups[ngroups - 1].len as u32,
            bits_needed_u64((max_l - min_l) as u64),
        )
    };

    let total_val_bits: usize = groups.iter().map(|g| g.len * (g.width() as usize)).sum();
    let spd_bits = if effective_order > 0 {
        (1 + effective_order as usize) * (octets_extra as usize) * 8
    } else {
        0
    };
    let ref_bytes = (spd_bits + ngroups * (bpv as usize)).div_ceil(8);
    let width_bytes = (ngroups * (nbits_gw as usize)).div_ceil(8);
    let len_bytes = (ngroups * (nbits_gl as usize)).div_ceil(8);
    let val_bytes = total_val_bits.div_ceil(8);
    let hdr_bytes = ref_bytes + width_bytes + len_bytes;
    let sec7_len = 5 + hdr_bytes + val_bytes;

    write_sec5(
        out,
        scan.n_coded,
        drt,
        &sp,
        bpv,
        ngroups,
        min_width,
        nbits_gw,
        ref_gl,
        true_last,
        nbits_gl,
        effective_order,
        octets_extra,
    )?;
    let sec6_start = out.len();
    append_section6(out, values, scan.has_nan);
    let sec6_len = out.len() - sec6_start;

    let sec7_start = out.len();
    out.extend_from_slice(&(sec7_len as u32).to_be_bytes());
    out.push(7);
    if let Some(slot) = jump_out {
        let mut group_starts = Vec::with_capacity(ngroups + 1);
        let mut group_bit_offsets = Vec::with_capacity(ngroups);
        let mut group_refs = Vec::with_capacity(ngroups);
        let mut group_widths = Vec::with_capacity(ngroups);
        let mut vpos = 0usize;
        let mut bpos = 0u64;
        group_starts.push(0);
        for g in &groups {
            let gl = g.len;
            let gw = u16::from(g.width());
            group_refs.push(u64::try_from(g.min_val).unwrap_or(0));
            group_widths.push(gw);
            group_bit_offsets.push(bpos);
            vpos += gl;
            bpos += u64::try_from(gl).unwrap_or(0) * u64::from(gw);
            group_starts.push(vpos);
        }
        *slot = Some(build_complex_jump_info_from_capture(
            0,
            0,
            0,
            scan.has_nan.then_some(sec6_start as u64),
            scan.has_nan.then_some(sec6_len as u64),
            (sec7_start + 5) as u64,
            (sec7_len - 5) as u64,
            drt,
            bpv,
            0,
            ngroups,
            scan.n_coded,
            sp.ref_f32 as f64,
            codes_pow2(i32::from(sp.bin_scale)),
            codes_pow10(-i64::from(sp.dec_scale)),
            effective_order,
            octets_extra,
            [
                u64::try_from(extras[0]).unwrap_or(0),
                u64::try_from(extras[1]).unwrap_or(0),
            ],
            i64::try_from(bias).unwrap_or(0),
            hdr_bytes,
            group_starts,
            group_bit_offsets,
            group_refs,
            group_widths,
        ));
    }
    {
        let mut bw = DirectBitWriter::new(out);
        if effective_order > 0 {
            let extra_bits = octets_extra * 8;
            for &ex in extras[..effective_order as usize].iter() {
                bw.write_bits(ex as u64, extra_bits);
            }
            let sign_bit = if bias < 0 {
                1u64 << (extra_bits - 1)
            } else {
                0
            };
            bw.write_bits(sign_bit | (bias.unsigned_abs() as u64), extra_bits);
        }
        for g in &groups {
            bw.write_bits(g.min_val as u64, bpv);
        }
        bw.align_to_byte();

        for g in &groups {
            bw.write_bits((g.width() - min_width) as u64, nbits_gw);
        }
        bw.align_to_byte();

        for (idx, g) in groups.iter().enumerate() {
            let scaled = if idx + 1 == ngroups {
                0u64
            } else {
                (g.len - ref_gl as usize) as u64
            };
            bw.write_bits(scaled, nbits_gl);
        }
        bw.align_to_byte();

        let mut pos = 0usize;
        for g in &groups {
            let gl = g.len;
            let w = g.width();
            if w > 0 {
                let min_v = g.min_val;
                for &v in &sec_val[pos..pos + gl] {
                    bw.write_bits((v - min_v) as u64, w);
                }
            }
            pos += gl;
        }
        bw.align_to_byte();
    }

    Ok(())
}

/// Encode GRIB2 Sections 5, 6, and 7 using Template `5.53` (`bifourier_complex`).
#[expect(
    clippy::too_many_arguments,
    reason = "public bifourier complex encoder exposes WMO Template 5.61 truncation, sub-truncation, axis packing, and Laplacian parameters"
)]
#[inline]
pub fn append_bifourier_complex_sections_5_6_7<'a>(
    out: &mut Vec<u8>,
    values: impl Into<InputValues<'a>>,
    bif_i: u32,
    bif_j: u32,
    bif_trunc_type: u8,
    sub_i: u16,
    sub_j: u16,
    sub_trunc_type: u8,
    packing_mode_for_axes: u8,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    unpacked_precision: u8,
    laplacian: Option<f64>,
) -> Result<(), EncodeError> {
    append_bifourier_complex_sections_5_6_7_inner(
        out,
        values.into(),
        bif_i,
        bif_j,
        bif_trunc_type,
        sub_i,
        sub_j,
        sub_trunc_type,
        packing_mode_for_axes,
        bits_per_value,
        decimal_scale_factor,
        unpacked_precision,
        laplacian,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "monomorphic bifourier complex encoder mirrors append_bifourier_complex_sections_5_6_7 parameters"
)]
fn append_bifourier_complex_sections_5_6_7_inner(
    out: &mut Vec<u8>,
    values: InputValues<'_>,
    bif_i: u32,
    bif_j: u32,
    bif_trunc_type: u8,
    sub_i: u16,
    sub_j: u16,
    sub_trunc_type: u8,
    packing_mode_for_axes: u8,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    unpacked_precision: u8,
    laplacian: Option<f64>,
) -> Result<(), EncodeError> {
    use crate::decode::bifourier::{
        bifourier_coeff_bounds, bifourier_sub_count, checked_bifourier_coeff_count,
        compute_truncations_bounded, is_in_subtruncation, BiFourierTruncationType,
    };

    if bits_per_value > 64 {
        return Err(EncodeError::UnsupportedPacking {
            msg: format!("Template 5.53 bits_per_value={bits_per_value} exceeds max 64"),
        });
    }
    if !matches!(unpacked_precision, 1 | 2) {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "Template 5.53 unpacked_precision={unpacked_precision} must be 1 (f32) or 2 (f64)"
            ),
        });
    }
    let bif_trunc = BiFourierTruncationType::try_from(bif_trunc_type).map_err(|_| {
        EncodeError::InvalidParameter {
            msg: format!("unsupported Bi-Fourier truncation type {bif_trunc_type}"),
        }
    })?;
    let sub_trunc = BiFourierTruncationType::try_from(sub_trunc_type).map_err(|_| {
        EncodeError::InvalidParameter {
            msg: format!("unsupported Bi-Fourier sub-truncation type {sub_trunc_type}"),
        }
    })?;

    let bi = bif_i as usize;
    let bj = bif_j as usize;
    let si = sub_i as usize;
    let sj = sub_j as usize;
    let keep_axes = packing_mode_for_axes != 0 && packing_mode_for_axes != 255;

    let (min_vals, max_vals) = bifourier_coeff_bounds(bif_trunc, bi, bj)
        .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
    if values.len() < min_vals || values.len() > max_vals {
        return Err(EncodeError::GridSizeMismatch {
            expected: if values.len() < min_vals {
                min_vals
            } else {
                max_vals
            },
            actual: values.len(),
        });
    }
    let n_vals_bif = checked_bifourier_coeff_count(bif_trunc, bi, bj)
        .map_err(|e| EncodeError::InvalidParameter { msg: e.to_string() })?;
    if values.len() != n_vals_bif {
        return Err(EncodeError::GridSizeMismatch {
            expected: n_vals_bif,
            actual: values.len(),
        });
    }

    let (itrunc_bif, _) = compute_truncations_bounded(bif_trunc, bi, bj, 0, bj);
    let (itrunc_sub, jtrunc_sub) = compute_truncations_bounded(sub_trunc, si, sj, bi, bj);

    let mut vals = Vec::with_capacity(n_vals_bif);
    match values {
        InputValues::F32(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: "Template 5.53 does not allow NaN or non-finite coefficients"
                            .to_string(),
                    });
                }
                vals.push(v as f64);
            }
        }
        InputValues::F64(sl) => {
            for &v in sl {
                if !v.is_finite() {
                    return Err(EncodeError::InvalidParameter {
                        msg: "Template 5.53 does not allow NaN or non-finite coefficients"
                            .to_string(),
                    });
                }
                vals.push(v);
            }
        }
    }

    let n_vals_sub =
        bifourier_sub_count(&itrunc_bif, bj, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes);

    let lap_raw = if let Some(l) = laplacian {
        l
    } else {
        // Compute optimal Laplacian exponent matching DataG2BifourierPacking.cc::laplam
        let kmax_opt = bi
            .checked_mul(bi)
            .and_then(|b2| bj.checked_mul(bj).and_then(|j2| b2.checked_add(j2)))
            .and_then(|s| s.checked_add(1))
            .filter(|&kmax| kmax <= values.len());

        let (itab2, znorm) = if let Some(kmax) = kmax_opt {
            let mut itab1 = vec![0isize; kmax];
            let mut itab2 = Vec::new();
            for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
                if lim < 0 {
                    continue;
                }
                for i in 0..=(lim as usize) {
                    if !is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                        let kk = i * i + j * j;
                        if kk > 0 {
                            itab1[kk] = 1;
                        }
                    }
                }
            }
            for (k, slot) in itab1.iter_mut().enumerate() {
                if *slot != 0 {
                    *slot = itab2.len() as isize;
                    itab2.push(k);
                }
            }
            let lmax = itab2.len();
            let mut znorm = vec![0.0_f64; lmax];
            if lmax > 1 {
                let mut isp = 0usize;
                for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
                    if lim < 0 {
                        continue;
                    }
                    for i in 0..=(lim as usize) {
                        if !is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                            let kk = i * i + j * j;
                            if kk > 0 {
                                let ll = itab1[kk] as usize;
                                for m in 0..4 {
                                    znorm[ll] = znorm[ll].max(vals[isp + m].abs());
                                }
                            }
                        }
                        isp += 4;
                    }
                }
            }
            (itab2, znorm)
        } else {
            let mut kk_norm: std::collections::BTreeMap<usize, f64> =
                std::collections::BTreeMap::new();
            let mut isp = 0usize;
            for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
                if lim < 0 {
                    continue;
                }
                for i in 0..=(lim as usize) {
                    if !is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                        let kk = i * i + j * j;
                        if kk > 0 {
                            let entry = kk_norm.entry(kk).or_insert(0.0);
                            for m in 0..4 {
                                *entry = entry.max(vals[isp + m].abs());
                            }
                        }
                    }
                    isp += 4;
                }
            }
            let itab2: Vec<usize> = kk_norm.keys().copied().collect();
            let znorm: Vec<f64> = kk_norm.values().copied().collect();
            (itab2, znorm)
        };
        let lmax = itab2.len();
        if lmax <= 1 {
            0.0
        } else {
            let mut znorm = znorm;
            const ZEPS: f64 = 1.0e-15;
            let mut zw = vec![0.0_f64; lmax];
            for l in 0..lmax {
                zw[l] = (lmax as f64) / ((l + 1) as f64);
                if znorm[l] < ZEPS {
                    znorm[l] = ZEPS;
                    zw[l] = 100.0 * ZEPS;
                }
            }
            let mut zxmw = 0.0;
            let mut zymw = 0.0;
            let mut zwsum = 0.0;
            for l in 0..lmax {
                let zx = (itab2[l] as f64).ln();
                let zy = znorm[l].ln();
                zxmw += zx * zw[l];
                zymw += zy * zw[l];
                zwsum += zw[l];
            }
            zxmw /= zwsum;
            zymw /= zwsum;
            let mut zsum1 = 0.0;
            let mut zsum2 = 0.0;
            for l in 0..lmax {
                let zx = (itab2[l] as f64).ln();
                let zy = znorm[l].ln();
                zsum1 += zw[l] * (zy - zymw) * (zx - zxmw);
                zsum2 += zw[l] * (zx - zxmw) * (zx - zxmw);
            }
            let zp = if zsum2 != 0.0 { -(zsum1 / zsum2) } else { 0.0 };
            zp.clamp(-9.999, 9.999)
        }
    };

    let lap_scaled = (lap_raw * 1_000_000.0).trunc() as i64;
    let lap_eff = (lap_scaled as f64) / 1_000_000.0;

    let mut packed_count = 0usize;
    let mut min_p = f64::INFINITY;
    let mut max_p = f64::NEG_INFINITY;
    let mut isp = 0usize;
    for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
        if lim < 0 {
            continue;
        }
        for i in 0..=(lim as usize) {
            if !is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                let k2 = (i * i + j * j) as f64;
                let s_ij = if k2 == 0.0 && lap_eff != 0.0 {
                    1.0
                } else {
                    k2.powf(lap_eff)
                };
                for m in 0..4 {
                    let v = vals[isp + m] * s_ij;
                    if v < min_p {
                        min_p = v;
                    }
                    if v > max_p {
                        max_p = v;
                    }
                    packed_count += 1;
                }
            }
            isp += 4;
        }
    }

    let sp = if packed_count == 0 {
        ScaleParams {
            ref_f32: 0.0,
            bin_scale: 0,
            dec_scale: 0,
            bpv: bits_per_value,
            is_constant: true,
        }
    } else {
        compute_scale_params_from_minmax(
            packed_count,
            min_p,
            max_p,
            bits_per_value,
            decimal_scale_factor,
            None,
        )?
    };

    let elem_bytes = if unpacked_precision == 1 {
        4usize
    } else {
        8usize
    };
    let n_vals_bif_u32 = u32::try_from(n_vals_bif).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("Template 5.53 coefficient count {n_vals_bif} exceeds u32::MAX"),
    })?;
    let n_vals_sub_u32 = u32::try_from(n_vals_sub).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("Template 5.53 subset count {n_vals_sub} exceeds u32::MAX"),
    })?;
    let hsize =
        n_vals_sub
            .checked_mul(elem_bytes)
            .ok_or_else(|| EncodeError::InvalidParameter {
                msg: "Template 5.53 unpacked subset byte size overflow".to_string(),
            })?;
    let lsize = if sp.is_constant || sp.bpv == 0 || packed_count == 0 {
        0
    } else {
        packed_count
            .checked_mul(sp.bpv as usize)
            .ok_or_else(|| EncodeError::InvalidParameter {
                msg: "Template 5.53 packed bit count overflow".to_string(),
            })?
            .div_ceil(8)
    };
    let sec7_len = 5usize
        .checked_add(hsize)
        .and_then(|v| v.checked_add(lsize))
        .ok_or_else(|| EncodeError::InvalidParameter {
            msg: "Template 5.53 Section 7 byte size overflow".to_string(),
        })?;
    let sec7_len_u32 = u32::try_from(sec7_len).map_err(|_| EncodeError::InvalidParameter {
        msg: format!("Template 5.53 Section 7 byte size {sec7_len} exceeds u32::MAX"),
    })?;

    out.reserve(35 + 6 + sec7_len);

    let s5_start = out.len();
    out.resize(s5_start + 35, 0);
    {
        let sec5 = &mut out[s5_start..s5_start + 35];
        sec5[0..4].copy_from_slice(&35u32.to_be_bytes());
        sec5[4] = 5;
        sec5[5..9].copy_from_slice(&n_vals_bif_u32.to_be_bytes());
        sec5[9..11].copy_from_slice(&53u16.to_be_bytes());
        sec5[11..15].copy_from_slice(&sp.ref_f32.to_be_bytes());
        sec5[15..17].copy_from_slice(&encode_signed2(sp.bin_scale as i64)?);
        sec5[17..19].copy_from_slice(&encode_signed2(sp.dec_scale as i64)?);
        sec5[19] = sp.bpv;
        sec5[20] = sub_trunc_type;
        sec5[21] = packing_mode_for_axes;
        sec5[22..26].copy_from_slice(&encode_signed4(lap_scaled)?);
        sec5[26..28].copy_from_slice(&sub_i.to_be_bytes());
        sec5[28..30].copy_from_slice(&sub_j.to_be_bytes());
        sec5[30..34].copy_from_slice(&n_vals_sub_u32.to_be_bytes());
        sec5[34] = unpacked_precision;
    }

    // Section 6: no bitmap
    out.extend_from_slice(&[0, 0, 0, 6, 6, 255]);

    // Section 7
    out.extend_from_slice(&sec7_len_u32.to_be_bytes());
    out.push(7);

    // High-resolution unpacked IEEE subset first
    isp = 0;
    for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
        if lim < 0 {
            continue;
        }
        for i in 0..=(lim as usize) {
            if is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                for m in 0..4 {
                    let v = vals[isp + m];
                    if unpacked_precision == 1 {
                        out.extend_from_slice(&(v as f32).to_be_bytes());
                    } else {
                        out.extend_from_slice(&v.to_be_bytes());
                    }
                }
            }
            isp += 4;
        }
    }

    // Packed tail
    if lsize > 0 {
        let d_factor = if sp.dec_scale == 0 {
            1.0
        } else {
            10.0_f64.powi(sp.dec_scale as i32)
        };
        let ref_f64 = sp.ref_f32 as f64;
        let inv_bin = 2.0_f64.powi(-(sp.bin_scale as i32));
        let max_int = maxn_u64(sp.bpv);
        let max_int_f = max_int as f64;
        let mut bw = DirectBitWriter::new(out);
        isp = 0;
        for (j, &lim) in itrunc_bif.iter().enumerate().take(bj + 1) {
            if lim < 0 {
                continue;
            }
            for i in 0..=(lim as usize) {
                if !is_in_subtruncation(i, j, si, sj, &itrunc_sub, &jtrunc_sub, keep_axes) {
                    let k2 = (i * i + j * j) as f64;
                    let s_ij = if k2 == 0.0 && lap_eff != 0.0 {
                        1.0
                    } else {
                        k2.powf(lap_eff)
                    };
                    for m in 0..4 {
                        let c = (((vals[isp + m] * d_factor) * s_ij) - ref_f64) * inv_bin;
                        let q = quantize_nonneg(c, max_int_f, max_int);
                        bw.write_bits(q, sp.bpv);
                    }
                }
                isp += 4;
            }
        }
        bw.align_to_byte();
    }

    Ok(())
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

    #[test]
    fn simple_and_complex_33_to_64_bit_roundtrip() {
        use crate::decode::{decode_submessage, DecodeOptions};
        use crate::encode::{encode_grib2_message, Grib2EncodeSpec, GridSpec};
        use crate::header::{extract_submessage_grid, scan_bytes};

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 6,
            nj: 4,
            lat_first: 30.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 50.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let dense: Vec<f64> = (0..24)
            .map(|i| 100.0 + (i as f64) * 1.234567890123)
            .collect();
        let mut with_nan = dense.clone();
        with_nan[3] = f64::NAN;
        with_nan[17] = f64::NAN;

        for bpv in [33u8, 40, 48, 53, 64] {
            for packing in [
                PackingSpec::Simple {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                },
                PackingSpec::Complex {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                    spatial_diff_order: 0,
                },
                PackingSpec::Complex {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                    spatial_diff_order: 1,
                },
                PackingSpec::Complex {
                    bits_per_value: bpv,
                    decimal_scale_factor: 0,
                    spatial_diff_order: 2,
                },
            ] {
                for vals in [&dense, &with_nan] {
                    let msg = encode_grib2_message(InputValues::F64(vals), &spec, packing).unwrap();
                    let subs = scan_bytes(&msg);
                    assert_eq!(subs.len(), 1);
                    let grid = extract_submessage_grid(&msg, &subs[0]);
                    let mut out = vec![0.0_f64; 24];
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
                    let max_int = if bpv >= 64 {
                        u64::MAX as f64
                    } else {
                        ((1u64 << bpv) - 1) as f64
                    };
                    let tol = ((dense[23] - dense[0]) / max_int).max(1e-11) * 2.0;
                    for i in 0..24 {
                        if vals[i].is_nan() {
                            assert!(out[i].is_nan());
                        } else {
                            assert!(
                                (out[i] - vals[i]).abs() <= tol,
                                "bpv={bpv} packing={packing:?} idx={i} got={} expected={} tol={tol}",
                                out[i],
                                vals[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matrix_5_1_encode_decode_roundtrip() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 2,
            lat_first: 20.0,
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
        };
        let vals = vec![
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            1.25,
            f64::NAN,
            3.5,
            4.75,
        ];
        for mat_bmp in [false, true] {
            let msg = encode_grib2_message(
                InputValues::F64(&vals),
                &spec,
                PackingSpec::SimpleMatrix {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    nr: 2,
                    nc: 2,
                    matrix_bitmaps_present: mat_bmp,
                },
            )
            .unwrap();
            let subs = scan_bytes(&msg);
            let grid = extract_submessage_grid(&msg, &subs[0]);
            let mut out = vec![0.0_f64; 8];
            let mut os = OutputSlice::F64(&mut out);
            decode_submessage(&msg, &subs[0], &grid, DecodeOptions::default(), &mut os).unwrap();
            for i in 0..8 {
                if vals[i].is_nan() {
                    assert!(out[i].is_nan());
                } else {
                    assert!((out[i] - vals[i]).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn complex_61_to_64_bit_oscillating_extrema_roundtrip() {
        use crate::decode::{decode_submessage, DecodeOptions};
        use crate::encode::{encode_grib2_message, Grib2EncodeSpec, GridSpec};
        use crate::header::{extract_submessage_grid, scan_bytes};

        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 2,
            lat_first: 20.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 30.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let osc_100 = vec![0.0, 100.0, 0.0, 100.0, 0.0, 100.0, 0.0, 100.0];
        let osc_1 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];

        for vals in [&osc_100, &osc_1] {
            for bpv in [61u8, 62, 63, 64] {
                for order in [0u8, 1, 2] {
                    let msg = encode_grib2_message(
                        InputValues::F64(vals),
                        &spec,
                        PackingSpec::Complex {
                            bits_per_value: bpv,
                            decimal_scale_factor: 0,
                            spatial_diff_order: order,
                        },
                    )
                    .unwrap();
                    let subs = scan_bytes(&msg);
                    assert_eq!(subs.len(), 1);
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
                    for (i, (&orig, &got)) in vals.iter().zip(out.iter()).enumerate() {
                        assert!(
                            (got - orig).abs() <= 1e-12,
                            "bpv={bpv} order={order} idx={i}: got={got} expected={orig}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bitwriter_and_direct_bitwriter_32bit_batch_parity() {
        let mut state = 0x5555_aaaa_1234_5678u64;
        let mut pairs = Vec::with_capacity(400);
        for i in 0..400 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nbits = ((i % 64) + 1) as u8;
            let mask = if nbits == 64 {
                u64::MAX
            } else {
                (1u64 << nbits) - 1
            };
            pairs.push((state & mask, nbits));
        }

        let mut bw = BitWriter::with_capacity_bits(pairs.iter().map(|&(_, b)| b as usize).sum());
        let mut direct = Vec::new();
        {
            let mut dbw = DirectBitWriter::new(&mut direct);
            for &(v, nbits) in &pairs {
                bw.write_bits(v, nbits);
                dbw.write_bits(v, nbits);
            }
            dbw.align_to_byte();
        }
        let bw_bytes = bw.finish();
        assert_eq!(bw_bytes, direct);
    }

    #[test]
    fn simple_dense_12bit_16bit_unrolled_and_chunked_roundtrip() {
        let mut spec = Grib2EncodeSpec::default();
        // 701 samples (> 512 stack chunk size, and odd for 12-bit pair remainder).
        let n = 701usize;
        spec.grid = GridSpec::RegularLl {
            ni: n as u32,
            nj: 1,
            lat_first: 0.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 70.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let vals_f64: Vec<f64> = (0..n)
            .map(|i| -50.0 + (i as f64) * 0.375 + ((i % 13) as f64) * 0.125)
            .collect();
        let vals_f32: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();

        for bpv in [5u8, 8, 11, 12, 16, 20, 24, 32, 48, 64] {
            for dec_scale in [0i16, 2] {
                let msg64 = encode_grib2_message(
                    InputValues::F64(&vals_f64),
                    &spec,
                    PackingSpec::Simple {
                        bits_per_value: bpv,
                        decimal_scale_factor: dec_scale,
                    },
                )
                .unwrap();
                let msg32 = encode_grib2_message(
                    InputValues::F32(&vals_f32),
                    &spec,
                    PackingSpec::Simple {
                        bits_per_value: bpv,
                        decimal_scale_factor: dec_scale,
                    },
                )
                .unwrap();
                assert_eq!(msg64, msg32, "f64/f32 mismatch bpv={bpv} D={dec_scale}");

                let subs = scan_bytes(&msg64);
                let grid = extract_submessage_grid(&msg64, &subs[0]);
                let mut out = vec![0.0_f64; n];
                let mut os = OutputSlice::F64(&mut out);
                decode_submessage(
                    &msg64,
                    &subs[0],
                    &grid,
                    DecodeOptions {
                        missing_value: f64::NAN,
                        apply_alternative_row_scan: false,
                    },
                    &mut os,
                )
                .unwrap();
                let max_int = if bpv >= 64 {
                    u64::MAX as f64
                } else {
                    ((1u64 << bpv) - 1) as f64
                };
                let d = 10.0_f64.powi(dec_scale as i32);
                let tol = (300.0 * d / max_int / d).max(1e-5) * 2.0;
                for (i, (&a, &b)) in out.iter().zip(vals_f64.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= tol,
                        "bpv={bpv} D={dec_scale} idx={i} got={a} expected={b} tol={tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantize_mantissa_bypass_bounds_constant_and_error_contract() {
        let vals_f64: Vec<f64> = (0..64)
            .map(|i| {
                if i == 17 || i == 43 {
                    f64::NAN
                } else {
                    270.0 + 15.0 * ((i as f64) * 0.13).sin()
                }
            })
            .collect();
        let vals_f32: Vec<f32> = vals_f64.iter().map(|&v| v as f32).collect();

        // 1. None -> zero-copy borrow bypass
        let bypass =
            quantize_mantissa_values(InputValues::F64(&vals_f64), QuantizeConfig::with_bits(None))
                .unwrap();
        assert!(matches!(bypass, QuantizedValues::Borrowed(_)));

        // 2. Out-of-range bit depths must error (never silently clamp)
        assert!(quantize_mantissa_values(
            InputValues::F32(&vals_f32),
            QuantizeConfig::with_bits(Some(0)),
        )
        .is_err());
        assert!(quantize_mantissa_values(
            InputValues::F32(&vals_f32),
            QuantizeConfig::with_bits(Some(24)),
        )
        .is_err());
        assert!(quantize_mantissa_values(
            InputValues::F64(&vals_f64),
            QuantizeConfig::with_bits(Some(53)),
        )
        .is_err());

        // 3. Constant fields (with NaN) are preserved bit-for-bit
        let const_vals = vec![288.123456_f64, 288.123456_f64, f64::NAN, 288.123456_f64];
        let q_const = quantize_mantissa_values(
            InputValues::F64(&const_vals),
            QuantizeConfig::with_bits(Some(8)),
        )
        .unwrap();
        assert!(matches!(q_const, QuantizedValues::Borrowed(_)));

        // 4. Bounded error tolerance & NaN preservation
        for mode in [QuantizeMode::RoundNearestEven, QuantizeMode::Truncate] {
            let cfg = QuantizeConfig {
                quantize_bits: Some(10),
                mode,
                ..QuantizeConfig::default()
            };
            let qv = quantize_mantissa_values(InputValues::F64(&vals_f64), cfg).unwrap();
            let InputValues::F64(q_slice) = qv.as_input_values() else {
                panic!("expected f64 quantized slice");
            };
            let rel_bound = if mode == QuantizeMode::RoundNearestEven {
                2.0_f64.powi(-10)
            } else {
                2.0_f64.powi(-9)
            };
            for (&orig, &q) in vals_f64.iter().zip(q_slice.iter()) {
                if orig.is_nan() {
                    assert!(q.is_nan());
                } else {
                    assert!((q - orig).abs() <= orig.abs() * rel_bound + 1e-12);
                }
            }
        }
    }

    #[test]
    fn bifourier_encode_rejects_huge_truncation_without_allocation_and_handles_sparse_laplam() {
        let vals = vec![1.0_f64; 4];
        for trunc in [77u8, 88, 99] {
            let mut out = Vec::new();
            let err = append_bifourier_complex_sections_5_6_7(
                &mut out,
                InputValues::F64(&vals),
                2_000_000,
                2_000_000,
                trunc,
                1,
                1,
                77,
                1,
                16,
                0,
                1,
                None,
            )
            .unwrap_err();
            assert!(matches!(err, EncodeError::GridSizeMismatch { .. }));
        }

        // Elongated strip where 1 + bi^2 + bj^2 > values.len() triggers sparse BTreeMap laplam path
        let bi = 300u32;
        let strip_vals: Vec<f64> = (0..((bi as usize + 1) * 4))
            .map(|k| ((k + 1) as f64).recip())
            .collect();
        let mut out = Vec::new();
        append_bifourier_complex_sections_5_6_7(
            &mut out,
            InputValues::F64(&strip_vals),
            bi,
            0,
            77,
            1,
            0,
            77,
            1,
            16,
            0,
            2,
            None,
        )
        .unwrap();
        assert!(!out.is_empty());
    }

    #[test]
    fn complex_wide_bpv_over_24_captures_jump_info_and_roundtrips() {
        use crate::decode::{jump_decode_from_source, DecodeOptions, JumpInfo, RangeSpec};
        use crate::encode::{encode_grib2_message_with_jump_info, Grib2EncodeSpec, GridSpec};

        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 8,
                nj: 4,
                lat_first: 3.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 7.0,
                di: Some(1.0),
                dj: Some(1.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };
        let vals: Vec<f64> = (0..32)
            .map(|i| 250.0 + (i as f64) * 1.25 + ((i % 5) as f64) * 0.001)
            .collect();
        let const_vals = vec![275.5_f64; 32];

        for order in [0u8, 1, 2] {
            for case_vals in [&vals, &const_vals] {
                let (bytes, ji_opt) = encode_grib2_message_with_jump_info(
                    case_vals.as_slice(),
                    &spec,
                    PackingSpec::Complex {
                        bits_per_value: 32,
                        decimal_scale_factor: 0,
                        spatial_diff_order: order,
                    },
                    true,
                )
                .unwrap();
                let ji = ji_opt.expect("expected Some(JumpInfo) for Complex bpv=32");
                let subs = crate::header::scan_bytes(&bytes);
                let g =
                    crate::grid::parse_grib2_grid(subs[0].sections[3].unwrap().slice(&bytes), 0);
                let reparsed = JumpInfo::from_submessage(&bytes, &subs[0], &g, 0)
                    .unwrap()
                    .expect("expected reparsed JumpInfo");
                assert_eq!(ji.to_json(), reparsed.to_json());

                let mut out = vec![0.0_f64; 8];
                let mut os = OutputSlice::F64(&mut out);
                jump_decode_from_source(
                    &bytes.as_slice(),
                    0,
                    0,
                    DecodeOptions::default(),
                    Some(&ji),
                    &[RangeSpec { start: 8, len: 8 }],
                    &mut os,
                )
                .unwrap();
                for (&got, &exp) in out.iter().zip(&case_vals[8..16]) {
                    assert!((got - exp).abs() <= 1e-4, "got={got} exp={exp}");
                }
            }
        }
    }
}
