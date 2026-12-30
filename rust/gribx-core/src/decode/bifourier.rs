//! Pure-Rust GRIB2 Template `5.53` (`bifourier_complex`) Bi-Fourier spectral LAM decoder.
//!
//! References `eccodes/src/eccodes/accessor/DataG2BifourierPacking.cc`,
//! `definitions/grib2/templates/template.5.53.def`, and `template.3.bf.def`.

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, f64_be, ibm_to_f64, read_bits_unchecked, signed2, signed4,
    u16_be, u32_be, OutputSlice,
};
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::SubmessageRef;

/// Bi-Fourier spectral truncation shape (`Code Table 3.25` / `5.25`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BiFourierTruncationType {
    Rectangle = 77,
    Elliptic = 88,
    Diamond = 99,
}

impl TryFrom<u8> for BiFourierTruncationType {
    type Error = DecodeError;

    #[inline]
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            77 => Ok(Self::Rectangle),
            88 => Ok(Self::Elliptic),
            99 => Ok(Self::Diamond),
            other => Err(DecodeError::InvalidData {
                msg: format!("unsupported Bi-Fourier truncation type {other}"),
            }),
        }
    }
}

/// Unpacked subset floating-point format (`Code Table 5.7` / `DataG2BifourierPacking.cc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BifFloatFormat {
    Ibm32,
    Ieee32,
    Ieee64,
}

impl BifFloatFormat {
    #[inline]
    fn from_code(code: u8) -> Result<Self, DecodeError> {
        match code {
            0 => Ok(Self::Ibm32),
            1 => Ok(Self::Ieee32),
            2 => Ok(Self::Ieee64),
            other => Err(DecodeError::InvalidData {
                msg: format!("unsupported Template 5.53 unpackedSubsetPrecision {other}"),
            }),
        }
    }

    #[inline]
    fn byte_size(self) -> usize {
        match self {
            Self::Ibm32 | Self::Ieee32 => 4,
            Self::Ieee64 => 8,
        }
    }

    #[inline]
    fn decode_at(self, buf: &[u8]) -> f64 {
        match self {
            Self::Ibm32 => ibm_to_f64(u32_be(buf)),
            Self::Ieee32 => f32_be(buf) as f64,
            Self::Ieee64 => f64_be(buf),
        }
    }
}

/// Compute `(itrunc[0..=nj], jtrunc[0..=ni])` limit wavenumber tables matching
/// `ellipse`, `rectangle`, and `diamond` in `DataG2BifourierPacking.cc:51-127`.
pub fn compute_truncations(
    trunc_type: BiFourierTruncationType,
    ni: usize,
    nj: usize,
) -> (Vec<isize>, Vec<isize>) {
    compute_truncations_bounded(trunc_type, ni, nj, ni, nj)
}

/// Compute limit wavenumber tables truncated to `0..=min(nj, max_j)` and `0..=min(ni, max_i)`
/// using the full `(ni, nj)` truncation geometry.
pub(crate) fn compute_truncations_bounded(
    trunc_type: BiFourierTruncationType,
    ni: usize,
    nj: usize,
    max_i: usize,
    max_j: usize,
) -> (Vec<isize>, Vec<isize>) {
    let len_j = nj.min(max_j).saturating_add(1);
    let len_i = ni.min(max_i).saturating_add(1);
    let mut itrunc = vec![0isize; len_j];
    let mut jtrunc = vec![0isize; len_i];

    match trunc_type {
        BiFourierTruncationType::Elliptic => {
            const ZEPS: f64 = 1.0e-10;
            if nj == 0 {
                itrunc[0] = ni as isize;
            } else {
                itrunc[0] = ni as isize;
                if nj < len_j {
                    itrunc[nj] = 0;
                }
                let nj_f = nj as f64;
                let ni_f = ni as f64;
                let nj2 = nj_f * nj_f;
                for (j, slot) in itrunc.iter_mut().enumerate().take(nj.min(len_j)).skip(1) {
                    let jf = j as f64;
                    let zi = (ni_f / nj_f) * (nj2 - jf * jf).max(0.0).sqrt();
                    *slot = (zi + ZEPS) as isize;
                }
            }
            if ni == 0 {
                jtrunc[0] = nj as isize;
            } else {
                jtrunc[0] = nj as isize;
                if ni < len_i {
                    jtrunc[ni] = 0;
                }
                let ni_f = ni as f64;
                let nj_f = nj as f64;
                let ni2 = ni_f * ni_f;
                for (i, slot) in jtrunc.iter_mut().enumerate().take(ni.min(len_i)).skip(1) {
                    let if_ = i as f64;
                    let zj = (nj_f / ni_f) * (ni2 - if_ * if_).max(0.0).sqrt();
                    *slot = (zj + ZEPS) as isize;
                }
            }
        }
        BiFourierTruncationType::Rectangle => {
            itrunc.fill(ni as isize);
            jtrunc.fill(nj as isize);
        }
        BiFourierTruncationType::Diamond => {
            if nj == 0 {
                itrunc[0] = -1;
            } else {
                let ni_u = ni as u128;
                let nj_u = nj as u128;
                for (j, slot) in itrunc.iter_mut().enumerate() {
                    *slot = (ni as isize) - (((j as u128) * ni_u) / nj_u) as isize;
                }
            }
            if ni == 0 {
                jtrunc[0] = -1;
            } else {
                let ni_u = ni as u128;
                let nj_u = nj as u128;
                for (i, slot) in jtrunc.iter_mut().enumerate() {
                    *slot = (nj as isize) - (((i as u128) * nj_u) / ni_u) as isize;
                }
            }
        }
    }

    (itrunc, jtrunc)
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
fn rectangle_coeff_count_u128(ni: u128, nj: u128) -> Option<u128> {
    ni.checked_add(1)?
        .checked_mul(nj.checked_add(1)?)?
        .checked_mul(4)
}

#[inline]
fn diamond_coeff_count_u128(ni: u128, nj: u128) -> Option<u128> {
    if nj == 0 {
        return Some(0);
    }
    let g = gcd_u128(ni, nj);
    let inner = ni
        .checked_mul(nj)?
        .checked_add(ni)?
        .checked_add(nj.checked_mul(3)?)?
        .checked_add(2)?
        .checked_sub(g)?;
    inner.checked_mul(2)
}

/// O(1) allocation-free lower and upper bounds on Bi-Fourier spectral coefficient count.
pub(crate) fn bifourier_coeff_bounds(
    trunc_type: BiFourierTruncationType,
    bif_i: usize,
    bif_j: usize,
) -> Result<(usize, usize), DecodeError> {
    let ni = bif_i as u128;
    let nj = bif_j as u128;
    let overflow = || DecodeError::InvalidData {
        msg: "Bi-Fourier coefficient count overflow".to_string(),
    };
    let (min_u, max_u) = match trunc_type {
        BiFourierTruncationType::Rectangle => {
            let c = rectangle_coeff_count_u128(ni, nj).ok_or_else(overflow)?;
            (c, c)
        }
        BiFourierTruncationType::Diamond => {
            let c = diamond_coeff_count_u128(ni, nj).ok_or_else(overflow)?;
            (c, c)
        }
        BiFourierTruncationType::Elliptic => {
            if nj == 0 {
                let c = ni
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?;
                (c, c)
            } else if ni == 0 {
                let c = nj
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?;
                (c, c)
            } else {
                // Since sqrt(nj^2 - j^2) >= nj - j for all 0 <= j <= nj,
                // itrunc_elliptic[j] >= floor(ni * (nj - j) / nj), yielding a tight
                // closed-form lower bound >= 2 * (ni * nj + ni + nj + 2).
                let tri = ni
                    .checked_mul(nj)
                    .and_then(|v| v.checked_add(ni))
                    .and_then(|v| v.checked_add(nj))
                    .and_then(|v| v.checked_add(2))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or_else(overflow)?;
                let axes = ni
                    .max(nj)
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?;
                let min_u = tri.max(axes);
                let max_u = rectangle_coeff_count_u128(ni, nj).unwrap_or(u128::MAX);
                (min_u, max_u)
            }
        }
    };
    let min_vals = usize::try_from(min_u).map_err(|_| overflow())?;
    let max_vals = usize::try_from(max_u).unwrap_or(usize::MAX);
    Ok((min_vals, max_vals))
}

/// Allocation-free exact Bi-Fourier spectral coefficient count with overflow checking.
pub(crate) fn checked_bifourier_coeff_count(
    trunc_type: BiFourierTruncationType,
    bif_i: usize,
    bif_j: usize,
) -> Result<usize, DecodeError> {
    let ni = bif_i as u128;
    let nj = bif_j as u128;
    let overflow = || DecodeError::InvalidData {
        msg: "Bi-Fourier coefficient count overflow".to_string(),
    };
    let total = match trunc_type {
        BiFourierTruncationType::Rectangle => {
            rectangle_coeff_count_u128(ni, nj).ok_or_else(overflow)?
        }
        BiFourierTruncationType::Diamond => {
            diamond_coeff_count_u128(ni, nj).ok_or_else(overflow)?
        }
        BiFourierTruncationType::Elliptic => {
            if nj == 0 {
                ni.checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?
            } else if ni == 0 {
                nj.checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(overflow)?
            } else {
                const ZEPS: f64 = 1.0e-10;
                let mut sum = ni
                    .checked_add(1)
                    .and_then(|v| v.checked_mul(4))
                    .and_then(|v| v.checked_add(4))
                    .ok_or_else(overflow)?;
                let nj_f = bif_j as f64;
                let ni_f = bif_i as f64;
                let nj2 = nj_f * nj_f;
                for j in 1..bif_j {
                    let jf = j as f64;
                    let zi = (ni_f / nj_f) * (nj2 - jf * jf).max(0.0).sqrt();
                    let lim = (zi + ZEPS) as u128;
                    let row = lim
                        .checked_add(1)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or_else(overflow)?;
                    sum = sum.checked_add(row).ok_or_else(overflow)?;
                }
                sum
            }
        }
    };
    usize::try_from(total).map_err(|_| overflow())
}

#[inline]
pub fn is_in_subtruncation(
    i: usize,
    j: usize,
    sub_i: usize,
    sub_j: usize,
    itrunc_sub: &[isize],
    jtrunc_sub: &[isize],
    keep_axes: bool,
) -> bool {
    let mut insub = i <= sub_i && j <= sub_j;
    if insub {
        insub = (i as isize) <= itrunc_sub[j] && (j as isize) <= jtrunc_sub[i];
    }
    if keep_axes {
        insub = insub || i == 0 || j == 0;
    }
    insub
}

/// Total number of Bi-Fourier spectral coefficients for `(trunc_type, bif_i, bif_j)`.
pub fn bifourier_coeff_count(
    trunc_type: BiFourierTruncationType,
    bif_i: usize,
    bif_j: usize,
) -> usize {
    checked_bifourier_coeff_count(trunc_type, bif_i, bif_j).unwrap_or(usize::MAX)
}

/// Number of unpacked subset coefficients for the given Bi-Fourier truncation and sub-truncation.
pub fn bifourier_sub_count(
    itrunc_bif: &[isize],
    bif_j: usize,
    sub_i: usize,
    sub_j: usize,
    itrunc_sub: &[isize],
    jtrunc_sub: &[isize],
    keep_axes: bool,
) -> usize {
    let mut n_vals = 0usize;
    for (j, &lim) in itrunc_bif.iter().enumerate().take(bif_j + 1) {
        if lim < 0 {
            continue;
        }
        let max_i = lim as usize;
        for i in 0..=max_i {
            if is_in_subtruncation(i, j, sub_i, sub_j, itrunc_sub, jtrunc_sub, keep_axes) {
                n_vals += 4;
            }
        }
    }
    n_vals
}

/// Extract `(bif_i, bif_j, BiFourierTruncationType)` from [`GridInfo`] or raw GRIB2 Section 3 (`3.61`–`3.63`).
fn resolve_bifourier_grid_params(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
) -> Result<(usize, usize, BiFourierTruncationType), DecodeError> {
    if matches!(grid.grid_definition_template_number, 61..=63) || grid.grid_type.ends_with("_bf") {
        if let (Some(n), Some(m), Some(t)) = (grid.j_param, grid.k_param, grid.m_param) {
            let trunc = BiFourierTruncationType::try_from(u8::try_from(t).map_err(|_| {
                DecodeError::InvalidData {
                    msg: format!("invalid Bi-Fourier truncation type {t}"),
                }
            })?)?;
            return Ok((n as usize, m as usize, trunc));
        }
    }

    let sec3 = sub.sections[3]
        .ok_or(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Bi-Fourier message missing Section 3",
        })?
        .slice(data);
    if sec3.len() < 24 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Bi-Fourier Section 3 shorter than 24 bytes",
        });
    }
    let gdt = u16_be(&sec3[12..14]);
    if !matches!(gdt, 61..=63) {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "Template 5.53 requires Bi-Fourier Section 3 (GDT 3.61-3.63), got 3.{gdt}"
            ),
        });
    }
    let bif_i = u32_be(&sec3[15..19]) as usize;
    let bif_j = u32_be(&sec3[19..23]) as usize;
    let trunc = BiFourierTruncationType::try_from(sec3[23])?;
    Ok((bif_i, bif_j, trunc))
}

trait FloatSlot: Copy {
    fn from_f64(v: f64) -> Self;
}

impl FloatSlot for f32 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl FloatSlot for f64 {
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "hot-path bifourier spectral unpacker takes pre-validated scaling, truncation, and buffer slices"
)]
fn decode_bifourier_typed<T: FloatSlot, const UNIT_D: bool>(
    h_slice: &[u8],
    l_slice: &[u8],
    fmt: BifFloatFormat,
    elem_bytes: usize,
    width: usize,
    ref_val: f64,
    s: f64,
    d: f64,
    laplacian: f64,
    bif_j: usize,
    itrunc_bif: &[isize],
    sub_i: usize,
    sub_j: usize,
    itrunc_sub: &[isize],
    jtrunc_sub: &[isize],
    keep_axes: bool,
    dst: &mut [T],
) {
    let mut h_pos = 0usize;
    let mut bit_pos = 0usize;
    let mut out_idx = 0usize;

    for (j, &lim) in itrunc_bif.iter().enumerate().take(bif_j + 1) {
        if lim < 0 {
            continue;
        }
        let max_i = lim as usize;
        for i in 0..=max_i {
            let insub = is_in_subtruncation(i, j, sub_i, sub_j, itrunc_sub, jtrunc_sub, keep_axes);
            if insub {
                for k in 0..4 {
                    let v = fmt.decode_at(&h_slice[h_pos..h_pos + elem_bytes]);
                    h_pos += elem_bytes;
                    dst[out_idx + k] = T::from_f64(v);
                }
            } else {
                let k2 = (i * i + j * j) as f64;
                let s_ij = if k2 == 0.0 && laplacian != 0.0 {
                    1.0
                } else {
                    k2.powf(laplacian)
                };
                if width == 0 {
                    let scaled = if s_ij == 0.0 {
                        0.0
                    } else if UNIT_D {
                        ref_val / s_ij
                    } else {
                        (ref_val * d) / s_ij
                    };
                    let tv = T::from_f64(scaled);
                    dst[out_idx..out_idx + 4].fill(tv);
                } else {
                    for k in 0..4 {
                        let raw = read_bits_unchecked(l_slice, bit_pos, width) as f64;
                        bit_pos += width;
                        let base = (raw * s) + ref_val;
                        let scaled = if s_ij == 0.0 {
                            0.0
                        } else if UNIT_D {
                            base / s_ij
                        } else {
                            (base * d) / s_ij
                        };
                        dst[out_idx + k] = T::from_f64(scaled);
                    }
                }
            }
            out_idx += 4;
        }
    }
}

/// Decode GRIB2 Template `5.53` (`bifourier_complex`).
pub fn decode_grib2_bifourier_complex(
    data: &[u8],
    tpl: &[u8],
    payload: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    n_points: usize,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if tpl.len() < 24 {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.53 shorter than 24 bytes",
        });
    }

    let (bif_i, bif_j, bif_trunc_type) = resolve_bifourier_grid_params(data, sub, grid)?;

    let ref_val = f32_be(&tpl[0..4]) as f64;
    let bin_scale = signed2(&tpl[4..6]) as i32;
    let dec_scale = signed2(&tpl[6..8]) as i32;
    let bpv = tpl[8] as usize;
    if bpv > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("GRIB2 Template 5.53 bitsPerValue={bpv} exceeds 64"),
        });
    }

    let sub_trunc_type = BiFourierTruncationType::try_from(tpl[9])?;
    let keep_axes = tpl[10] != 0 && tpl[10] != 255;
    let lap_raw = signed4(&tpl[11..15]);
    let laplacian = if tpl[11..15] == [0xff, 0xff, 0xff, 0xff] {
        0.0
    } else {
        (lap_raw as f64) / 1_000_000.0
    };
    let sub_i = u16_be(&tpl[15..17]) as usize;
    let sub_j = u16_be(&tpl[17..19]) as usize;
    let fmt = BifFloatFormat::from_code(tpl[23])?;

    let (min_vals, max_vals) = bifourier_coeff_bounds(bif_trunc_type, bif_i, bif_j)?;
    if n_points != 0 && (n_points < min_vals || n_points > max_vals) {
        return Err(DecodeError::InvalidData {
            msg: if min_vals == max_vals {
                format!(
                    "Template 5.53 computed coefficient count {min_vals} != Section 3 numberOfDataPoints {n_points}"
                )
            } else {
                format!(
                    "Template 5.53 Section 3 numberOfDataPoints {n_points} outside coefficient bounds {min_vals}..={max_vals}"
                )
            },
        });
    }
    let required_out = if n_points != 0 {
        n_points.max(min_vals)
    } else {
        min_vals
    };
    if out.len() < required_out {
        return Err(DecodeError::BufferTooSmall {
            expected: required_out,
            actual: out.len(),
        });
    }

    let n_vals_bif = checked_bifourier_coeff_count(bif_trunc_type, bif_i, bif_j)?;
    if n_points != 0 && n_vals_bif != n_points {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "Template 5.53 computed coefficient count {n_vals_bif} != Section 3 numberOfDataPoints {n_points}"
            ),
        });
    }
    if out.len() < n_vals_bif {
        return Err(DecodeError::BufferTooSmall {
            expected: n_vals_bif,
            actual: out.len(),
        });
    }

    let (itrunc_bif, _) = compute_truncations_bounded(bif_trunc_type, bif_i, bif_j, 0, bif_j);
    let (itrunc_sub, jtrunc_sub) =
        compute_truncations_bounded(sub_trunc_type, sub_i, sub_j, bif_i, bif_j);

    let n_vals_sub = bifourier_sub_count(
        &itrunc_bif,
        bif_j,
        sub_i,
        sub_j,
        &itrunc_sub,
        &jtrunc_sub,
        keep_axes,
    );
    let elem_bytes = fmt.byte_size();
    let hsize = n_vals_sub
        .checked_mul(elem_bytes)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "Template 5.53 unpacked subset byte size overflow".to_string(),
        })?;
    if payload.len() < hsize {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.53 unpacked subset payload truncated",
        });
    }

    let packed_vals = n_vals_bif - n_vals_sub;
    let needed_bits = packed_vals
        .checked_mul(bpv)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "Template 5.53 packed bit count overflow".to_string(),
        })?;
    let l_slice = &payload[hsize..];
    if needed_bits.div_ceil(8) > l_slice.len() {
        return Err(DecodeError::Truncated {
            offset: sub.msg_offset,
            msg: "GRIB2 Template 5.53 packed payload truncated",
        });
    }

    let h_slice = &payload[..hsize];
    let s = codes_pow2(bin_scale);
    let d = codes_pow10(-dec_scale as i64);
    let unit_d = dec_scale == 0;

    match (out, unit_d) {
        (OutputSlice::F32(dst), true) => decode_bifourier_typed::<f32, true>(
            h_slice,
            l_slice,
            fmt,
            elem_bytes,
            bpv,
            ref_val,
            s,
            d,
            laplacian,
            bif_j,
            &itrunc_bif,
            sub_i,
            sub_j,
            &itrunc_sub,
            &jtrunc_sub,
            keep_axes,
            &mut dst[..n_vals_bif],
        ),
        (OutputSlice::F32(dst), false) => decode_bifourier_typed::<f32, false>(
            h_slice,
            l_slice,
            fmt,
            elem_bytes,
            bpv,
            ref_val,
            s,
            d,
            laplacian,
            bif_j,
            &itrunc_bif,
            sub_i,
            sub_j,
            &itrunc_sub,
            &jtrunc_sub,
            keep_axes,
            &mut dst[..n_vals_bif],
        ),
        (OutputSlice::F64(dst), true) => decode_bifourier_typed::<f64, true>(
            h_slice,
            l_slice,
            fmt,
            elem_bytes,
            bpv,
            ref_val,
            s,
            d,
            laplacian,
            bif_j,
            &itrunc_bif,
            sub_i,
            sub_j,
            &itrunc_sub,
            &jtrunc_sub,
            keep_axes,
            &mut dst[..n_vals_bif],
        ),
        (OutputSlice::F64(dst), false) => decode_bifourier_typed::<f64, false>(
            h_slice,
            l_slice,
            fmt,
            elem_bytes,
            bpv,
            ref_val,
            s,
            d,
            laplacian,
            bif_j,
            &itrunc_bif,
            sub_i,
            sub_j,
            &itrunc_sub,
            &jtrunc_sub,
            keep_axes,
            &mut dst[..n_vals_bif],
        ),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::grib2::decode_grib2;
    use crate::encode::packing::append_bifourier_complex_sections_5_6_7;
    use crate::encode::sections::build_section0;
    use crate::header::SubmessageRef;

    fn build_synthetic_bf_msg(
        gdt: u16,
        bif_i: u32,
        bif_j: u32,
        bif_trunc: u8,
        sub_i: u16,
        sub_j: u16,
        sub_trunc: u8,
        keep_axes: u8,
        bpv: u8,
        dec_scale: i16,
        unpacked_prec: u8,
        laplacian: Option<f64>,
        values: &[f64],
    ) -> Vec<u8> {
        let mut msg = vec![0u8; 16];
        // Minimal Section 1 (21 bytes)
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        msg.extend_from_slice(&s1);

        // Minimal Bi-Fourier Section 3 (24+ bytes)
        let mut s3 = vec![0u8; 40];
        s3[0..4].copy_from_slice(&40u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&(values.len() as u32).to_be_bytes());
        s3[12..14].copy_from_slice(&gdt.to_be_bytes());
        s3[14] = 2;
        s3[15..19].copy_from_slice(&bif_i.to_be_bytes());
        s3[19..23].copy_from_slice(&bif_j.to_be_bytes());
        s3[23] = bif_trunc;
        msg.extend_from_slice(&s3);

        // Minimal Section 4 (34 bytes)
        let mut s4 = vec![0u8; 34];
        s4[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4[4] = 4;
        msg.extend_from_slice(&s4);

        append_bifourier_complex_sections_5_6_7(
            &mut msg,
            values,
            bif_i,
            bif_j,
            bif_trunc,
            sub_i,
            sub_j,
            sub_trunc,
            keep_axes,
            bpv,
            dec_scale,
            unpacked_prec,
            laplacian,
        )
        .unwrap();
        msg.extend_from_slice(b"7777");
        let total_len = msg.len() as u64;
        msg[0..16].copy_from_slice(&build_section0(0, total_len));
        msg
    }

    #[test]
    fn bifourier_truncation_counts_match_eccodes() {
        // From grib_lam_bf.cc: NSMAX=31, NMSMAX=31, ELLIPSE -> ILCHAM=3128
        assert_eq!(
            bifourier_coeff_count(BiFourierTruncationType::Elliptic, 31, 31),
            3128
        );
        // Rectangle: 4 * (31+1) * (31+1) = 4096
        assert_eq!(
            bifourier_coeff_count(BiFourierTruncationType::Rectangle, 31, 31),
            4096
        );
        // From lambert_bf_grib2.tmpl: N=4, M=7, ELLIPSE -> 112
        assert_eq!(
            bifourier_coeff_count(BiFourierTruncationType::Elliptic, 4, 7),
            112
        );
    }

    #[test]
    fn bifourier_5_53_roundtrip_all_truncations_and_precisions() {
        for (gdt, bif_trunc, sub_trunc, bif_i, bif_j, sub_i, sub_j, keep_axes, prec, lap) in [
            (63u16, 88u8, 99u8, 11u32, 15u32, 5u16, 5u16, 1u8, 2u8, None),
            (61, 77, 77, 6, 8, 2, 3, 0, 1, None),
            (62, 88, 88, 4, 7, 10, 10, 1, 2, Some(0.0)),
            (63, 99, 77, 8, 8, 3, 3, 1, 2, Some(1.25)),
        ] {
            let trunc = BiFourierTruncationType::try_from(bif_trunc).unwrap();
            let n = bifourier_coeff_count(trunc, bif_i as usize, bif_j as usize);
            let vals: Vec<f64> = (0..n)
                .map(|i| {
                    let k = (i / 4) as f64 + 1.0;
                    ((i as f64) * 0.13).sin() / k + if i == 0 { 275.0 } else { 0.0 }
                })
                .collect();

            let msg = build_synthetic_bf_msg(
                gdt, bif_i, bif_j, bif_trunc, sub_i, sub_j, sub_trunc, keep_axes, 16, 0, prec, lap,
                &vals,
            );

            // Manually build SubmessageRef + GridInfo without relying on header.rs
            let s1_off = 16usize;
            let s3_off = s1_off + 21;
            let s4_off = s3_off + 40;
            let s5_off = s4_off + 34;
            let s5_len = u32_be(&msg[s5_off..s5_off + 4]) as usize;
            let s6_off = s5_off + s5_len;
            let s6_len = u32_be(&msg[s6_off..s6_off + 4]) as usize;
            let s7_off = s6_off + s6_len;
            let s7_len = u32_be(&msg[s7_off..s7_off + 4]) as usize;

            let mut sub = SubmessageRef {
                msg_offset: 0,
                msg_len: msg.len(),
                sub_index: 0,
                edition: 2,
                discipline: 0,
                sections: [None; 8],
                md5_grid_section: [0; 16],
            };
            sub.sections[3] = Some(crate::header::SectionSpan {
                offset: s3_off,
                len: 40,
            });
            sub.sections[5] = Some(crate::header::SectionSpan {
                offset: s5_off,
                len: s5_len,
            });
            sub.sections[6] = Some(crate::header::SectionSpan {
                offset: s6_off,
                len: s6_len,
            });
            sub.sections[7] = Some(crate::header::SectionSpan {
                offset: s7_off,
                len: s7_len,
            });

            let mut grid = GridInfo::default();
            grid.number_of_points = n;
            grid.grid_definition_template_number = gdt as i64;

            let mut out = vec![0.0_f64; n];
            let mut os = OutputSlice::F64(&mut out);
            decode_grib2(&msg, &sub, &grid, f64::NAN, &mut os).unwrap();

            let tol = if prec == 1 { 1e-4 } else { 1e-3 };
            for (idx, (&orig, &got)) in vals.iter().zip(out.iter()).enumerate() {
                assert!(
                    (orig - got).abs() <= tol,
                    "gdt={gdt} idx={idx} orig={orig} got={got} tol={tol}"
                );
            }
        }
    }

    #[test]
    fn bifourier_5_53_eccodes_live_crosscheck() {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let py_gen = r#"
import sys, struct
try:
    import eccodes as ec
except Exception:
    sys.exit(2)
import numpy as np
gid = ec.codes_grib_new_from_samples('lambert_bf_grib2')
ec.codes_set(gid, 'biFourierResolutionParameterN', 6)
ec.codes_set(gid, 'biFourierResolutionParameterM', 8)
ec.codes_set(gid, 'biFourierTruncationType', 88)
ec.codes_set(gid, 'LxInMetres', 2000)
ec.codes_set(gid, 'LyInMetres', 2000)
ec.codes_set(gid, 'LuxInMetres', 1800)
ec.codes_set(gid, 'LuyInMetres', 1800)
ec.codes_set(gid, 'LcxInMetres', 100)
ec.codes_set(gid, 'LcyInMetres', 100)
ec.codes_set(gid, 'packingType', 'bifourier_complex')
ec.codes_set(gid, 'biFourierSubTruncationType', 99)
ec.codes_set(gid, 'biFourierResolutionSubSetParameterN', 3)
ec.codes_set(gid, 'biFourierResolutionSubSetParameterM', 3)
ec.codes_set(gid, 'biFourierPackingModeForAxes', 1)
ec.codes_set(gid, 'unpackedSubsetPrecision', 2)
ec.codes_set(gid, 'bitsPerValue', 16)
n = int(ec.codes_get(gid, 'numberOfValues'))
k = np.arange(n, dtype=np.float64)
vals = np.sin(k * 0.17) / (1.0 + (k // 4) * 0.5)
vals[0] = 275.25
ec.codes_set_values(gid, vals)
raw = bytes(ec.codes_get_message(gid))
dec = ec.codes_get_values(gid)
ec.codes_release(gid)
sys.stdout.buffer.write(struct.pack('<II', len(raw), len(dec)))
sys.stdout.buffer.write(raw)
sys.stdout.buffer.write(struct.pack(f'<{len(dec)}d', *dec))
"#;
        let out = match Command::new("python3")
            .args(["-B", "-c", py_gen])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
        {
            Ok(o) => o,
            Err(_) => return,
        };
        if !out.status.success() {
            return;
        }
        let buf = &out.stdout;
        let raw_len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let dec_len = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        let msg = &buf[8..8 + raw_len];
        let ec_vals: Vec<f64> = buf[8 + raw_len..8 + raw_len + dec_len * 8]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let gf = crate::header::GribFile::from_bytes(msg.to_vec());
        let sub = &gf.submessages()[0];
        let meta = crate::header::extract_submessage_meta(
            gf.as_bytes(),
            sub,
            gribx_registry::Registry::global(),
            false,
            false,
        );
        assert_eq!(meta.packing_type, "bifourier_complex");
        let mut gx_vals = vec![0.0_f64; meta.grid.number_of_points];
        let mut os = OutputSlice::F64(&mut gx_vals);
        crate::decode::decode_submessage(
            gf.as_bytes(),
            sub,
            &meta.grid,
            crate::decode::DecodeOptions::default(),
            &mut os,
        )
        .unwrap();
        assert_eq!(gx_vals.len(), ec_vals.len());
        for (i, (&g, &e)) in gx_vals.iter().zip(ec_vals.iter()).enumerate() {
            assert_eq!(g, e, "ecCodes 5.53 mismatch at {i}: {g} vs {e}");
        }

        // Also test our encoder -> ecCodes decoder roundtrip!
        let our_msg = build_synthetic_bf_msg(63, 6, 8, 88, 3, 3, 99, 1, 16, 0, 2, None, &ec_vals);
        let py_dec = r#"
import sys, struct, eccodes as ec
raw = sys.stdin.buffer.read()
gid = ec.codes_new_from_message(raw)
vals = ec.codes_get_values(gid)
ec.codes_release(gid)
sys.stdout.buffer.write(struct.pack(f'<{len(vals)}d', *vals))
"#;
        let mut child = Command::new("python3")
            .args(["-B", "-c", py_dec])
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&our_msg).unwrap();
        let dec_out = child.wait_with_output().unwrap();
        assert!(dec_out.status.success());
        let ec_from_ours: Vec<f64> = dec_out
            .stdout
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut gx_from_ours = vec![0.0_f64; ec_vals.len()];
        let subs2 = crate::header::scan_bytes(&our_msg);
        let grid2 = crate::header::extract_submessage_grid(&our_msg, &subs2[0]);
        let mut os2 = OutputSlice::F64(&mut gx_from_ours);
        crate::decode::decode_submessage(
            &our_msg,
            &subs2[0],
            &grid2,
            crate::decode::DecodeOptions::default(),
            &mut os2,
        )
        .unwrap();
        for (i, (&g, &e)) in gx_from_ours.iter().zip(ec_from_ours.iter()).enumerate() {
            assert_eq!(g, e, "encoder->ecCodes 5.53 mismatch at {i}: {g} vs {e}");
        }
    }

    #[test]
    fn bifourier_coeff_count_and_bounds_match_compute_truncations() {
        fn brute_count(trunc_type: BiFourierTruncationType, ni: usize, nj: usize) -> usize {
            let (itrunc, _) = compute_truncations(trunc_type, ni, nj);
            itrunc
                .iter()
                .filter(|&&lim| lim >= 0)
                .map(|&lim| 4 * (lim as usize + 1))
                .sum()
        }

        for trunc in [
            BiFourierTruncationType::Rectangle,
            BiFourierTruncationType::Diamond,
            BiFourierTruncationType::Elliptic,
        ] {
            for ni in [0usize, 1, 2, 3, 4, 7, 15, 31] {
                for nj in [0usize, 1, 2, 3, 4, 7, 15, 31] {
                    let expected = brute_count(trunc, ni, nj);
                    let got = checked_bifourier_coeff_count(trunc, ni, nj).unwrap();
                    assert_eq!(got, expected, "count mismatch for {trunc:?} ({ni}, {nj})");
                    let (lo, hi) = bifourier_coeff_bounds(trunc, ni, nj).unwrap();
                    assert!(
                        lo <= expected && expected <= hi,
                        "bounds ({lo}, {hi}) failed to bracket {expected} for {trunc:?} ({ni}, {nj})"
                    );
                }
            }
        }
    }

    #[test]
    fn bifourier_decode_rejects_huge_truncation_without_allocation() {
        let mut tpl = vec![0u8; 24];
        tpl[8] = 16; // bpv
        tpl[9] = 77; // sub_trunc Rectangle
        tpl[15..17].copy_from_slice(&1u16.to_be_bytes());
        tpl[17..19].copy_from_slice(&1u16.to_be_bytes());
        tpl[23] = 1; // IEEE32

        let sub = SubmessageRef {
            msg_offset: 0,
            msg_len: 128,
            sub_index: 0,
            edition: 2,
            discipline: 0,
            sections: [None; 8],
            md5_grid_section: [0; 16],
        };

        for trunc_code in [77u32, 88, 99] {
            let mut grid = GridInfo::default();
            grid.grid_definition_template_number = 63;
            grid.grid_type = "lambert_bf".to_string();
            grid.j_param = Some(2_000_000);
            grid.k_param = Some(2_000_000);
            grid.m_param = Some(trunc_code);

            let mut out = vec![0.0_f64; 4];
            let mut os = OutputSlice::F64(&mut out);
            let err =
                decode_grib2_bifourier_complex(&[], &tpl, &[0u8; 32], &sub, &grid, 4, &mut os)
                    .unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));

            let mut os2 = OutputSlice::F64(&mut out);
            let err2 =
                decode_grib2_bifourier_complex(&[], &tpl, &[0u8; 32], &sub, &grid, 0, &mut os2)
                    .unwrap_err();
            assert!(matches!(err2, DecodeError::BufferTooSmall { .. }));

            // u32::MAX overflow guard
            grid.j_param = Some(u32::MAX);
            grid.k_param = Some(u32::MAX);
            let mut os3 = OutputSlice::F64(&mut out);
            let err3 =
                decode_grib2_bifourier_complex(&[], &tpl, &[0u8; 32], &sub, &grid, 4, &mut os3)
                    .unwrap_err();
            assert!(matches!(err3, DecodeError::InvalidData { .. }));
        }
    }
}
