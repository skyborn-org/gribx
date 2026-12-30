//! Shared internal helpers for GRIB1/GRIB2 encoders (value scanning, scaling,
//! quantization, Section 6 NaN bitmaps, dynamic group splitting, and grid/spectral math).

use crate::encode::packing::InputValues;
use crate::error::EncodeError;

pub(crate) trait InputFloat: Copy + PartialOrd + std::fmt::Display {
    const POS_INF: Self;
    const NEG_INF: Self;
    fn is_nan_val(self) -> bool;
    fn is_finite_val(self) -> bool;
    fn all_finite_8(chunk: &[Self; 8]) -> bool;
    fn as_f64(self) -> f64;
    fn as_f32(self) -> f32;
}

impl InputFloat for f32 {
    const POS_INF: Self = f32::INFINITY;
    const NEG_INF: Self = f32::NEG_INFINITY;
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn all_finite_8(chunk: &[Self; 8]) -> bool {
        const EXP_MASK: u32 = 0x7f80_0000;
        const EXP_LSB: u32 = 0x0080_0000;
        const SIGN_BIT: u32 = 0x8000_0000;
        let mut bad = 0u32;
        for &x in chunk {
            bad |= (x.to_bits() & EXP_MASK).wrapping_add(EXP_LSB);
        }
        (bad & SIGN_BIT) == 0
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
    const POS_INF: Self = f64::INFINITY;
    const NEG_INF: Self = f64::NEG_INFINITY;
    #[inline(always)]
    fn is_nan_val(self) -> bool {
        self.is_nan()
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
    }
    #[inline(always)]
    fn all_finite_8(chunk: &[Self; 8]) -> bool {
        const EXP_MASK: u64 = 0x7ff0_0000_0000_0000;
        const EXP_LSB: u64 = 0x0010_0000_0000_0000;
        const SIGN_BIT: u64 = 0x8000_0000_0000_0000;
        let mut bad = 0u64;
        for &x in chunk {
            bad |= (x.to_bits() & EXP_MASK).wrapping_add(EXP_LSB);
        }
        (bad & SIGN_BIT) == 0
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

/// Shared 64-bit accumulator helper for MSB-first bit writers (`1 <= nbits <= 32`),
/// flushing 4 bytes at a time via `to_be_bytes`.
#[inline(always)]
pub(crate) fn write_bits_u32_acc(
    buf: &mut Vec<u8>,
    acc: &mut u64,
    bits_in_acc: &mut u8,
    value: u64,
    nbits: u8,
) {
    debug_assert!(nbits <= 32 && *bits_in_acc < 32);
    let mask = (1u64 << nbits) - 1;
    *acc = (*acc << nbits) | (value & mask);
    *bits_in_acc += nbits;
    if *bits_in_acc >= 32 {
        *bits_in_acc -= 32;
        buf.extend_from_slice(&((*acc >> *bits_in_acc) as u32).to_be_bytes());
    }
}

/// Shared MSB-first bit-packing helper supporting `0..=64` bits with 32-bit batch flushing.
#[inline(always)]
pub(crate) fn write_bits_acc(
    buf: &mut Vec<u8>,
    acc: &mut u64,
    bits_in_acc: &mut u8,
    value: u64,
    nbits: u8,
) {
    if nbits == 0 {
        return;
    }
    if nbits > 32 {
        let hi = nbits - 32;
        write_bits_u32_acc(buf, acc, bits_in_acc, value >> 32, hi);
        write_bits_u32_acc(buf, acc, bits_in_acc, value, 32);
        return;
    }
    write_bits_u32_acc(buf, acc, bits_in_acc, value, nbits);
}

/// Flush any buffered bits and zero-pad the final partial byte in `buf`.
#[inline]
pub(crate) fn align_bits_acc(buf: &mut Vec<u8>, acc: &mut u64, bits_in_acc: &mut u8) {
    if *bits_in_acc >= 32 {
        *bits_in_acc -= 32;
        buf.extend_from_slice(&((*acc >> *bits_in_acc) as u32).to_be_bytes());
    }
    while *bits_in_acc >= 8 {
        *bits_in_acc -= 8;
        buf.push((*acc >> *bits_in_acc) as u8);
    }
    if *bits_in_acc > 0 {
        let pad = 8 - *bits_in_acc;
        buf.push(((*acc << pad) & 0xff) as u8);
        *acc = 0;
        *bits_in_acc = 0;
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValueScan {
    pub(crate) n_coded: usize,
    pub(crate) has_nan: bool,
    pub(crate) min_raw: f64,
    pub(crate) max_raw: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScaleParams {
    pub(crate) ref_f32: f32,
    pub(crate) bin_scale: i16,
    pub(crate) dec_scale: i16,
    pub(crate) bpv: u8,
    pub(crate) is_constant: bool,
}

#[cold]
#[inline(never)]
fn non_finite_error(v: f64, edition: &str) -> EncodeError {
    EncodeError::InvalidParameter {
        msg: format!("non-finite non-NaN value {v} cannot be packed in {edition}"),
    }
}

#[inline(always)]
fn fast_min<T: PartialOrd>(a: T, b: T) -> T {
    if b < a {
        b
    } else {
        a
    }
}

#[inline(always)]
fn fast_max<T: PartialOrd>(a: T, b: T) -> T {
    if b > a {
        b
    } else {
        a
    }
}

#[inline]
fn scan_scalar_slice<T: InputFloat>(
    slice: &[T],
    edition: &'static str,
    n_coded: &mut usize,
    has_nan: &mut bool,
    min0: &mut T,
    max0: &mut T,
) -> Result<(), EncodeError> {
    for &v in slice {
        if v.is_nan_val() {
            *has_nan = true;
            continue;
        }
        if !v.is_finite_val() {
            return Err(non_finite_error(v.as_f64(), edition));
        }
        *n_coded += 1;
        *min0 = fast_min(*min0, v);
        *max0 = fast_max(*max0, v);
    }
    Ok(())
}

pub(crate) fn scan_slice_with_edition<T: InputFloat>(
    slice: &[T],
    edition: &'static str,
) -> Result<ValueScan, EncodeError> {
    let mut n_coded = 0usize;
    let mut has_nan = false;
    let mut min0 = T::POS_INF;
    let mut min1 = T::POS_INF;
    let mut min2 = T::POS_INF;
    let mut min3 = T::POS_INF;
    let mut max0 = T::NEG_INF;
    let mut max1 = T::NEG_INF;
    let mut max2 = T::NEG_INF;
    let mut max3 = T::NEG_INF;

    let mut chunks = slice.chunks_exact(8);
    for chunk in &mut chunks {
        if let Ok(arr) = <&[T; 8]>::try_from(chunk) {
            if T::all_finite_8(arr) {
                n_coded += 8;
                min0 = fast_min(min0, arr[0]);
                min1 = fast_min(min1, arr[1]);
                min2 = fast_min(min2, arr[2]);
                min3 = fast_min(min3, arr[3]);
                max0 = fast_max(max0, arr[0]);
                max1 = fast_max(max1, arr[1]);
                max2 = fast_max(max2, arr[2]);
                max3 = fast_max(max3, arr[3]);

                min0 = fast_min(min0, arr[4]);
                min1 = fast_min(min1, arr[5]);
                min2 = fast_min(min2, arr[6]);
                min3 = fast_min(min3, arr[7]);
                max0 = fast_max(max0, arr[4]);
                max1 = fast_max(max1, arr[5]);
                max2 = fast_max(max2, arr[6]);
                max3 = fast_max(max3, arr[7]);
            } else {
                scan_scalar_slice(
                    arr,
                    edition,
                    &mut n_coded,
                    &mut has_nan,
                    &mut min0,
                    &mut max0,
                )?;
            }
        }
    }
    scan_scalar_slice(
        chunks.remainder(),
        edition,
        &mut n_coded,
        &mut has_nan,
        &mut min0,
        &mut max0,
    )?;

    let min_raw = fast_min(fast_min(min0, min1), fast_min(min2, min3)).as_f64();
    let max_raw = fast_max(fast_max(max0, max1), fast_max(max2, max3)).as_f64();

    Ok(ValueScan {
        n_coded,
        has_nan,
        min_raw,
        max_raw,
    })
}

pub(crate) fn scan_slice<T: InputFloat>(slice: &[T]) -> Result<ValueScan, EncodeError> {
    scan_slice_with_edition(slice, "GRIB2")
}

pub(crate) fn scan_values(values: InputValues<'_>) -> Result<ValueScan, EncodeError> {
    match values {
        InputValues::F32(s) => scan_slice(s),
        InputValues::F64(s) => scan_slice(s),
    }
}

pub(crate) fn scan_values_grib1(values: InputValues<'_>) -> Result<ValueScan, EncodeError> {
    match values {
        InputValues::F32(s) => scan_slice_with_edition(s, "GRIB1"),
        InputValues::F64(s) => scan_slice_with_edition(s, "GRIB1"),
    }
}

#[inline]
pub(crate) fn f32_step_down(x: f32) -> f32 {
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

/// Non-negative fast quantization without calling `libm::round` on x86_64 SSE2.
#[inline(always)]
pub(crate) fn quantize_nonneg(c: f64, max_int_f: f64, max_int: u64) -> u64 {
    if c <= 0.0 {
        0
    } else if c >= max_int_f {
        max_int
    } else {
        (c + 0.5) as u64
    }
}

#[inline(always)]
pub(crate) fn quantize_nonneg_u32(c: f64, max_int_f: f64, max_int: u32) -> u32 {
    if c <= 0.0 {
        0
    } else if c >= max_int_f {
        max_int
    } else {
        (c + 0.5) as u32
    }
}

#[inline]
pub(crate) fn maxn_u64(bpv: u8) -> u64 {
    if bpv == 0 {
        0
    } else if bpv >= 64 {
        u64::MAX
    } else {
        (1u64 << bpv) - 1
    }
}

#[inline]
pub(crate) fn compute_binary_scale(range: f64, requested_bpv: u8) -> Result<i16, EncodeError> {
    if !range.is_finite() || range <= 0.0 || requested_bpv == 0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "invalid binary scale input range={range}, bits_per_value={requested_bpv}"
            ),
        });
    }
    let max_int = maxn_u64(requested_bpv) as f64;
    let ratio = range / max_int;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale ratio {ratio} out of representable f64 bounds"),
        });
    }
    let mut e = ratio.log2().ceil() as i32;
    if !(-1023..=1023).contains(&e) {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale factor {e} out of representable f64 2^±E bounds"),
        });
    }
    while e > -1023 && (range * 2.0_f64.powi(-(e - 1))).round() <= max_int {
        e -= 1;
    }
    while e < 1023 && (range * 2.0_f64.powi(-e)).round() > max_int {
        e += 1;
    }
    let inv_scale = 2.0_f64.powi(-e);
    let fwd_scale = 2.0_f64.powi(e);
    if !(-1023..=1023).contains(&e)
        || !inv_scale.is_finite()
        || inv_scale == 0.0
        || !fwd_scale.is_finite()
        || fwd_scale == 0.0
        || (range * inv_scale).round() > max_int
    {
        return Err(EncodeError::InvalidParameter {
            msg: format!("computed binary scale factor {e} out of representable f64 2^±E bounds"),
        });
    }
    Ok(e as i16)
}

pub(crate) fn compute_scale_params_from_minmax(
    n_coded: usize,
    min_raw: f64,
    max_raw: f64,
    requested_bpv: u8,
    requested_dec_scale: i16,
    max_bpv: Option<u8>,
) -> Result<ScaleParams, EncodeError> {
    if let Some(limit) = max_bpv {
        if requested_bpv > limit {
            return Err(EncodeError::UnsupportedPacking {
                msg: format!("bits_per_value={requested_bpv} exceeds max {limit}"),
            });
        }
    }
    if n_coded == 0 {
        return Ok(ScaleParams {
            ref_f32: 0.0,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    if requested_bpv == 0 || min_raw == max_raw {
        let mut ref_f32 = min_raw as f32;
        if !ref_f32.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("constant value {min_raw} overflows IEEE f32 referenceValue"),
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
    if d_factor == 0.0 || !d_factor.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "decimal_scale_factor={requested_dec_scale} underflows or overflows IEEE f64 scaling factor"
            ),
        });
    }
    let min_scaled = min_raw * d_factor;
    let max_scaled = max_raw * d_factor;
    if !min_scaled.is_finite() || !max_scaled.is_finite() {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled value range [{min_scaled}, {max_scaled}] overflows with decimal_scale_factor={requested_dec_scale}"
            ),
        });
    }
    if max_scaled - min_scaled == 0.0 {
        return Err(EncodeError::InvalidParameter {
            msg: format!(
                "scaled value range [{min_scaled}, {max_scaled}] underflows to zero with decimal_scale_factor={requested_dec_scale}"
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
        let mut const_ref = min_raw as f32;
        if !const_ref.is_finite() {
            return Err(EncodeError::InvalidParameter {
                msg: format!("constant value {min_raw} overflows IEEE f32 referenceValue"),
            });
        }
        if const_ref == 0.0 && const_ref.is_sign_negative() {
            const_ref = 0.0;
        }
        return Ok(ScaleParams {
            ref_f32: const_ref,
            bin_scale: 0,
            dec_scale: 0,
            bpv: 0,
            is_constant: true,
        });
    }

    let bin_scale = compute_binary_scale(range, requested_bpv)?;
    Ok(ScaleParams {
        ref_f32,
        bin_scale,
        dec_scale: requested_dec_scale,
        bpv: requested_bpv,
        is_constant: false,
    })
}

#[inline]
pub(crate) fn compute_scale_params(
    scan: &ValueScan,
    requested_bpv: u8,
    requested_dec_scale: i16,
    max_bpv: Option<u8>,
) -> Result<ScaleParams, EncodeError> {
    compute_scale_params_from_minmax(
        scan.n_coded,
        scan.min_raw,
        scan.max_raw,
        requested_bpv,
        requested_dec_scale,
        max_bpv,
    )
}

pub(crate) fn values_are_constant(values: InputValues<'_>) -> bool {
    fn slice_is_constant<T: InputFloat + PartialEq>(slice: &[T]) -> bool {
        let mut first: Option<T> = None;
        for &v in slice {
            if v.is_nan_val() {
                continue;
            }
            match first {
                None => first = Some(v),
                Some(f) if v != f => return false,
                _ => {}
            }
        }
        true
    }
    match values {
        InputValues::F32(s) => slice_is_constant(s),
        InputValues::F64(s) => slice_is_constant(s),
    }
}

pub(crate) fn append_nan_section6_from_slice<T: InputFloat>(
    out: &mut Vec<u8>,
    values: &[T],
    has_nan: bool,
) {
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

pub(crate) fn append_nan_section6(out: &mut Vec<u8>, values: InputValues<'_>, has_nan: bool) {
    match values {
        InputValues::F32(s) => append_nan_section6_from_slice(out, s, has_nan),
        InputValues::F64(s) => append_nan_section6_from_slice(out, s, has_nan),
    }
}

#[inline]
pub(crate) fn default_gaussian_lon_last(
    lon_first: f64,
    n_lon: u32,
    i_scans_negatively: bool,
) -> f64 {
    if n_lon == 0 {
        return lon_first;
    }
    let dlon = 360.0 / (n_lon as f64);
    let raw = if i_scans_negatively {
        lon_first - 360.0 + dlon
    } else {
        lon_first + 360.0 - dlon
    };
    raw.rem_euclid(360.0)
}

#[expect(
    clippy::too_many_arguments,
    reason = "computes lat/lon grid increments from explicit dimensions, corner coordinates, optional di/dj overrides, and scan direction"
)]
pub(crate) fn compute_latlon_increments(
    ni: u32,
    nj: u32,
    lat1: f64,
    lat2: f64,
    lon1: f64,
    lon2: f64,
    di: Option<f64>,
    dj: Option<f64>,
    i_neg: bool,
) -> (f64, f64) {
    let di_val = if let Some(v) = di {
        v.abs()
    } else if ni > 1 {
        let l1 = lon1.rem_euclid(360.0);
        let l2 = lon2.rem_euclid(360.0);
        let span = if i_neg {
            if l1 > l2 {
                l1 - l2
            } else {
                l1 + 360.0 - l2
            }
        } else if l2 > l1 {
            l2 - l1
        } else {
            l2 + 360.0 - l1
        };
        span / ((ni - 1) as f64)
    } else {
        0.0
    };
    let dj_val = if let Some(v) = dj {
        v.abs()
    } else if nj > 1 {
        (lat2 - lat1).abs() / ((nj - 1) as f64)
    } else {
        0.0
    };
    (di_val, dj_val)
}

pub(crate) fn estimate_laplacian_operator(vals: &[f64], pen_j: usize, sub_k: usize) -> f64 {
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let mut count = 0usize;

    let mut maxv = pen_j + 1;
    let mut mmax = 0usize;
    let mut sub_k_rem = sub_k as isize;
    let mut idx = 0usize;

    while maxv > 0 {
        let mut hcount = 0usize;
        if sub_k_rem >= 0 {
            let hc = (sub_k_rem as usize) + 1;
            idx += 2 * hc;
            hcount = hc;
            sub_k_rem -= 1;
        }
        for n in (mmax + hcount)..=pen_j {
            let re = vals[idx];
            let im = if mmax == 0 { 0.0 } else { vals[idx + 1] };
            idx += 2;
            let amp = re.abs().max(im.abs());
            if amp > 0.0 && n > 0 {
                let x = ((n * (n + 1)) as f64).ln();
                let y = amp.ln();
                sum_x += x;
                sum_y += y;
                sum_xx += x * x;
                sum_xy += x * y;
                count += 1;
            }
        }
        maxv -= 1;
        mmax += 1;
    }

    if count < 2 {
        return 0.0;
    }
    let nf = count as f64;
    let denom = nf * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        return 0.0;
    }
    let slope = (nf * sum_xy - sum_x * sum_y) / denom;
    (-slope).clamp(-5.0, 5.0)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Group {
    pub(crate) len: u32,
    pub(crate) min_val: i64,
    pub(crate) max_val: i64,
}

impl Group {
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub(crate) fn width(&self) -> u8 {
        bits_needed_u64((self.max_val - self.min_val) as u64)
    }
}

#[inline(always)]
pub(crate) fn bits_needed_u64(val: u64) -> u8 {
    if val == 0 {
        0
    } else {
        (64 - val.leading_zeros()) as u8
    }
}

#[inline(always)]
fn push_group(groups: &mut Vec<Group>, g: Group) {
    if groups.len() == groups.capacity() && groups.capacity() >= 65536 {
        groups.reserve_exact((groups.len() / 2).max(65536));
    }
    groups.push(g);
}

pub(crate) trait GroupSample: Copy {
    fn as_i64(self) -> i64;
}

impl GroupSample for i32 {
    #[inline(always)]
    fn as_i64(self) -> i64 {
        self as i64
    }
}

impl GroupSample for i64 {
    #[inline(always)]
    fn as_i64(self) -> i64 {
        self
    }
}

/// Single-pass O(N) greedy variance-aware group splitting with an in-place
/// cost-based adjacent merge pass (shared by `encode/complex.rs` and `encode/second_order.rs`).
pub(crate) fn split_groups_dynamic<T: GroupSample>(residuals: &[T]) -> Vec<Group> {
    let n = residuals.len();
    if n == 0 {
        return Vec::new();
    }

    let global_max = residuals
        .iter()
        .map(|v| v.as_i64())
        .max()
        .unwrap_or(0)
        .max(0) as u64;
    let global_bits = bits_needed_u64(global_max) as usize;
    let est_group_hdr = global_bits + 12;
    let split_threshold = (est_group_hdr / 2).max(8);

    // Stage 1: bidirectional variance-aware splitting (splits both on width jumps
    // and when entering a sustained calmer run after a wide region).
    let mut groups = Vec::with_capacity((n / 32).clamp(64, 65536));
    let mut start = 0usize;
    let first_v = residuals[0].as_i64();
    let mut g_min = first_v;
    let mut g_max = first_v;
    let mut g_width = 0u8;

    let mut calm_start = 0usize;
    let mut c_min = first_v;
    let mut c_max = first_v;

    for (i, &raw_v) in residuals.iter().enumerate().skip(1) {
        let v = raw_v.as_i64();
        let cand_min = g_min.min(v);
        let cand_max = g_max.max(v);
        let cand_width = bits_needed_u64((cand_max - cand_min) as u64);
        if cand_width > g_width {
            let delta_w = (cand_width - g_width) as usize;
            let cur_len = i - start;
            if cur_len * delta_w >= split_threshold || (cur_len <= 2 && delta_w >= 2) {
                push_group(
                    &mut groups,
                    Group {
                        len: cur_len as u32,
                        min_val: g_min,
                        max_val: g_max,
                    },
                );
                start = i;
                g_min = v;
                g_max = v;
                g_width = 0;
                calm_start = i;
                c_min = v;
                c_max = v;
                continue;
            }
        }

        g_min = cand_min;
        g_max = cand_max;
        g_width = cand_width;

        // Track whether [calm_start..=i] is significantly narrower than [start..=i].
        let next_c_min = c_min.min(v);
        let next_c_max = c_max.max(v);
        let next_c_width = bits_needed_u64((next_c_max - next_c_min) as u64);
        if next_c_width + 1 >= g_width {
            calm_start = i;
            c_min = v;
            c_max = v;
        } else {
            c_min = next_c_min;
            c_max = next_c_max;
            let calm_len = i + 1 - calm_start;
            let saved = calm_len * ((g_width - next_c_width) as usize);
            if calm_start > start && saved >= est_group_hdr {
                let mut p_min = residuals[start].as_i64();
                let mut p_max = p_min;
                for &pv in &residuals[start + 1..calm_start] {
                    let pvi = pv.as_i64();
                    p_min = p_min.min(pvi);
                    p_max = p_max.max(pvi);
                }
                push_group(
                    &mut groups,
                    Group {
                        len: (calm_start - start) as u32,
                        min_val: p_min,
                        max_val: p_max,
                    },
                );
                start = calm_start;
                g_min = c_min;
                g_max = c_max;
                g_width = next_c_width;
            }
        }
    }
    push_group(
        &mut groups,
        Group {
            len: (n - start) as u32,
            min_val: g_min,
            max_val: g_max,
        },
    );

    // Stage 2: cost-based adjacent merge passes in-place (zero heap allocations).
    for _ in 0..4 {
        if groups.len() <= 1 {
            break;
        }
        let max_ref = groups.iter().map(|g| g.min_val as u64).max().unwrap_or(0);
        let fov_est = bits_needed_u64(max_ref) as usize;
        let hdr_cost = fov_est + 10;

        let mut write_idx = 0usize;
        let mut cur = groups[0];
        let mut changed = false;

        for idx in 1..groups.len() {
            let next = groups[idx];
            let m_min = cur.min_val.min(next.min_val);
            let m_max = cur.max_val.max(next.max_val);
            let m_width = bits_needed_u64((m_max - m_min) as u64);
            let cur_w = cur.width();
            let next_w = next.width();
            let before_bits = cur.len() * (cur_w as usize) + next.len() * (next_w as usize);
            let after_bits = (cur.len() + next.len()) * (m_width as usize);
            if after_bits <= before_bits + hdr_cost {
                cur = Group {
                    len: cur.len + next.len,
                    min_val: m_min,
                    max_val: m_max,
                };
                changed = true;
            } else {
                groups[write_idx] = cur;
                write_idx += 1;
                cur = next;
            }
        }
        groups[write_idx] = cur;
        write_idx += 1;
        groups.truncate(write_idx);
        if !changed {
            break;
        }
    }

    groups
}

pub(crate) struct SecondOrderBitWidths {
    pub(crate) width_of_fov: u8,
    pub(crate) width_of_widths: u8,
    pub(crate) width_of_lengths: u8,
    pub(crate) gw_bytes: usize,
    pub(crate) gl_bytes: usize,
    pub(crate) fov_bytes: usize,
    pub(crate) val_bytes: usize,
}

pub(crate) fn compute_second_order_bit_widths(
    groups: &[Group],
    width_of_spd: u8,
    err_prefix: &str,
) -> Result<SecondOrderBitWidths, EncodeError> {
    let ngroups = groups.len();
    let max_fov = groups.iter().map(|g| g.min_val as u64).max().unwrap_or(0);
    let width_of_fov = bits_needed_u64(max_fov);

    let mut max_gw = 0u8;
    let mut max_gl = 0u32;
    let mut total_val_bits = 0usize;
    for g in groups {
        let w = g.width();
        if w > max_gw {
            max_gw = w;
        }
        if g.len > max_gl {
            max_gl = g.len;
        }
        total_val_bits += g.len() * (w as usize);
    }
    let width_of_widths = bits_needed_u64(max_gw as u64);
    let width_of_lengths = bits_needed_u64(max_gl as u64);

    if width_of_fov > 64
        || max_gw > 64
        || width_of_widths > 64
        || width_of_lengths > 64
        || width_of_spd > 64
    {
        return Err(EncodeError::InvalidParameter {
            msg: format!("{err_prefix} exceeds 64"),
        });
    }

    Ok(SecondOrderBitWidths {
        width_of_fov,
        width_of_widths,
        width_of_lengths,
        gw_bytes: (ngroups * (width_of_widths as usize)).div_ceil(8),
        gl_bytes: (ngroups * (width_of_lengths as usize)).div_ceil(8),
        fov_bytes: (ngroups * (width_of_fov as usize)).div_ceil(8),
        val_bytes: total_val_bits.div_ceil(8),
    })
}

#[cfg(test)]
pub(crate) fn decode_single_f64_for_test(msg: &[u8]) -> (crate::header::SubmessageMeta, Vec<f64>) {
    let subs = crate::header::scan_bytes(msg);
    assert_eq!(subs.len(), 1);
    let sub = &subs[0];
    let meta = crate::header::extract_submessage_meta(
        msg,
        sub,
        gribx_registry::Registry::global(),
        false,
        true,
    );
    let mut out = vec![0.0_f64; meta.grid.number_of_points];
    let mut os = crate::bitstream::OutputSlice::F64(&mut out);
    crate::decode::decode_submessage(
        msg,
        sub,
        &meta.grid,
        crate::decode::DecodeOptions::default(),
        &mut os,
    )
    .expect("decode_submessage failed");
    (meta, out)
}

#[cfg(test)]
pub(crate) fn assert_close_with_nans_for_test(
    actual: &[f64],
    expected: &[f64],
    tol: f64,
    ctx: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{ctx}: index {i} expected NaN, got {a}");
        } else {
            let err = (a - e).abs();
            assert!(
                err <= tol,
                "{ctx}: index {i} err {err} > tol {tol} (actual={a}, expected={e})"
            );
        }
    }
}

#[cfg(test)]
pub(crate) fn max_quant_tol_for_test(values: &[f64], bpv: u8, dec_scale: i16) -> f64 {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_nan() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    if !min_v.is_finite() || bpv == 0 || min_v == max_v {
        return 1e-4;
    }
    let d = 10.0_f64.powi(dec_scale as i32);
    let range = (max_v - min_v) * d;
    let step = range / (((1u64 << bpv) - 1) as f64);
    (step / d) * 2.0 + 1e-5 * max_v.abs().max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_rejects_dec_scale_underflow_and_inf_const_ref() {
        let err = compute_scale_params_from_minmax(4, 100.0, 200.0, 16, -400, None).unwrap_err();
        assert!(matches!(err, EncodeError::InvalidParameter { .. }));

        let err_inf = compute_scale_params_from_minmax(4, 1e40, 2e40, 16, -400, None).unwrap_err();
        assert!(matches!(err_inf, EncodeError::InvalidParameter { .. }));
    }

    #[test]
    fn compute_binary_scale_rejects_exponent_out_of_f64_bounds() {
        let err_tiny = compute_binary_scale(1e-310, 16).unwrap_err();
        assert!(matches!(err_tiny, EncodeError::InvalidParameter { .. }));

        let err_huge = compute_binary_scale(1.5e308, 1).unwrap_err();
        assert!(matches!(err_huge, EncodeError::InvalidParameter { .. }));
    }

    #[test]
    fn scan_slice_fast_path_matches_scalar_for_finite_nan_and_inf() {
        let mut f64_vals: Vec<f64> = (0..37).map(|i| -12.5 + (i as f64) * 1.75).collect();
        let scan = scan_slice(&f64_vals).unwrap();
        assert_eq!(scan.n_coded, 37);
        assert!(!scan.has_nan);
        assert_eq!(scan.min_raw, -12.5);
        assert_eq!(scan.max_raw, -12.5 + 36.0 * 1.75);

        f64_vals[9] = f64::NAN;
        f64_vals[35] = f64::NAN;
        let scan_nan = scan_slice(&f64_vals).unwrap();
        assert_eq!(scan_nan.n_coded, 35);
        assert!(scan_nan.has_nan);

        f64_vals[12] = f64::NEG_INFINITY;
        let err = scan_slice_with_edition(&f64_vals, "GRIB1").unwrap_err();
        assert!(format!("{err}").contains("GRIB1"));

        let f32_vals: Vec<f32> = (0..29).map(|i| (i as f32) * 0.5 - 5.0).collect();
        let scan32 = scan_slice(&f32_vals).unwrap();
        assert_eq!(scan32.n_coded, 29);
        assert!(!scan32.has_nan);
        assert_eq!(scan32.min_raw, -5.0);
        assert_eq!(scan32.max_raw, 9.0);

        let mut f32_inf = f32_vals.clone();
        f32_inf[17] = f32::INFINITY;
        assert!(scan_slice(&f32_inf).is_err());

        let all_nan = vec![f32::NAN; 19];
        let scan_all_nan = scan_slice(&all_nan).unwrap();
        assert_eq!(scan_all_nan.n_coded, 0);
        assert!(scan_all_nan.has_nan);
    }
}
