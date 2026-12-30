//! Shared spectral harmonics complex unpacking (`GRIB1` `spectral_complex` & `GRIB2` `5.51`).

use crate::bitstream::{
    codes_pow10, codes_pow2, f32_be, f64_be, ibm_to_f64, read_bits_unchecked, u32_be, OutputSlice,
};
use crate::error::DecodeError;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnpackedFloatFormat {
    Ibm32,
    Ieee32,
    Ieee64,
}

impl UnpackedFloatFormat {
    #[inline]
    pub fn byte_size(self) -> usize {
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

/// Compute checked triangular spectral coefficient count `(j + 1) * (j + 2)`.
#[inline]
pub(crate) fn spectral_triangular_count(j: usize) -> Result<usize, DecodeError> {
    let j1 = j.checked_add(1).ok_or_else(|| DecodeError::InvalidData {
        msg: "spectral truncation parameter overflow".to_string(),
    })?;
    let j2 = j.checked_add(2).ok_or_else(|| DecodeError::InvalidData {
        msg: "spectral truncation parameter overflow".to_string(),
    })?;
    j1.checked_mul(j2).ok_or_else(|| DecodeError::InvalidData {
        msg: "spectral coefficient count overflow".to_string(),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "spectral complex decoder exposes WMO Template 5.51 scaling, Laplacian, pentagonal truncation, and sub-truncation parameters"
)]
pub fn decode_spectral_complex(
    payload: &[u8],
    bpv: u8,
    ref_val: f64,
    bin_scale_factor: i32,
    dec_scale_factor: i32,
    laplacian_operator: f64,
    sub_j: usize,
    sub_k: usize,
    sub_m: usize,
    pen_j: usize,
    pen_k: usize,
    pen_m: usize,
    unpacked_format: UnpackedFloatFormat,
    gribex_sh_bug_present: bool,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if sub_j != sub_k || sub_j != sub_m || pen_j != pen_k || pen_j != pen_m {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "invalid pentagonal resolution parameters sub=({sub_j},{sub_k},{sub_m}) pen=({pen_j},{pen_k},{pen_m})"
            ),
        });
    }
    if sub_k > pen_j {
        return Err(DecodeError::InvalidData {
            msg: format!("sub_k ({sub_k}) exceeds pen_j ({pen_j})"),
        });
    }

    let n_vals = spectral_triangular_count(pen_j)?;
    if out.len() < n_vals {
        return Err(DecodeError::BufferTooSmall {
            expected: n_vals,
            actual: out.len(),
        });
    }

    let bytes = unpacked_format.byte_size();
    let d = codes_pow10(-dec_scale_factor as i64);

    if pen_j == sub_j {
        let need = n_vals
            .checked_mul(bytes)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "spectral unpacked payload byte size overflow".to_string(),
            })?;
        if payload.len() < need {
            return Err(DecodeError::Truncated {
                offset: payload.len(),
                msg: "unpacked spectral payload truncated",
            });
        }
        match out {
            OutputSlice::F32(dst) => {
                for (idx, chunk) in payload[..need].chunks_exact(bytes).enumerate() {
                    dst[idx] = (unpacked_format.decode_at(chunk) * d) as f32;
                }
            }
            OutputSlice::F64(dst) => {
                for (idx, chunk) in payload[..need].chunks_exact(bytes).enumerate() {
                    dst[idx] = unpacked_format.decode_at(chunk) * d;
                }
            }
        }
        return Ok(());
    }

    let h_vals = spectral_triangular_count(sub_k)?;
    let hsize = h_vals
        .checked_mul(bytes)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "spectral unpacked subset byte size overflow".to_string(),
        })?;
    if payload.len() < hsize {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "spectral unpacked subset truncated",
        });
    }

    let width = bpv as usize;
    if width > 64 {
        return Err(DecodeError::InvalidData {
            msg: format!("spectral bit width {width} exceeds 64"),
        });
    }
    let packed_bytes = &payload[hsize..];
    let total_pairs = n_vals / 2;
    let h_pairs = h_vals / 2;
    let packed_pairs = total_pairs - h_pairs;
    let needed_bits = packed_pairs
        .checked_mul(2)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "spectral packed bit count overflow".to_string(),
        })?;
    if needed_bits.div_ceil(8) > packed_bytes.len() {
        return Err(DecodeError::Truncated {
            offset: payload.len(),
            msg: "spectral packed payload truncated",
        });
    }

    let s = codes_pow2(bin_scale_factor);
    let maxv_total = pen_j + 1;
    let mut scals = vec![0.0_f64; maxv_total];
    for (idx, slot) in scals.iter_mut().enumerate().skip(1) {
        let operat = ((idx * (idx + 1)) as f64).powf(laplacian_operator);
        *slot = if operat != 0.0 { 1.0 / operat } else { 0.0 };
    }

    let h_slice = &payload[..hsize];
    let params = SpectralComplexParams {
        h_slice,
        packed_bytes,
        width,
        ref_val,
        s,
        d,
        scals: &scals,
        sub_k,
        maxv_total,
        bytes,
        unpacked_format,
        gribex_sh_bug_present,
    };

    match (out, dec_scale_factor == 0) {
        (OutputSlice::F32(dst), true) => decode_spectral_complex_typed::<f32, true>(&params, dst),
        (OutputSlice::F32(dst), false) => decode_spectral_complex_typed::<f32, false>(&params, dst),
        (OutputSlice::F64(dst), true) => decode_spectral_complex_typed::<f64, true>(&params, dst),
        (OutputSlice::F64(dst), false) => decode_spectral_complex_typed::<f64, false>(&params, dst),
    }

    Ok(())
}

struct SpectralComplexParams<'a> {
    h_slice: &'a [u8],
    packed_bytes: &'a [u8],
    width: usize,
    ref_val: f64,
    s: f64,
    d: f64,
    scals: &'a [f64],
    sub_k: usize,
    maxv_total: usize,
    bytes: usize,
    unpacked_format: UnpackedFloatFormat,
    gribex_sh_bug_present: bool,
}

#[inline(always)]
fn scale_spectral<T: FloatSlot, const UNIT_D: bool>(
    raw: u64,
    s: f64,
    ref_val: f64,
    d: f64,
    scal: f64,
) -> T {
    let inner = ((raw as f64) * s) + ref_val;
    let scaled = if UNIT_D {
        inner * scal
    } else {
        d * inner * scal
    };
    T::from_f64(scaled)
}

fn decode_spectral_complex_typed<T: FloatSlot, const UNIT_D: bool>(
    p: &SpectralComplexParams<'_>,
    dst: &mut [T],
) {
    let mut h_pos = 0usize;
    let mut bit_pos = 0usize;
    let mut maxv = p.maxv_total;
    let mut mmax = 0usize;
    let mut sub_k_rem = p.sub_k as isize;
    let mut out_idx = 0usize;
    let zero = T::from_f64(0.0);

    while maxv > 0 {
        let mut lup = mmax;
        let mut hcount = 0usize;
        if sub_k_rem >= 0 {
            let count = (sub_k_rem as usize) + 1;
            for hc in 0..count {
                let mut re = p
                    .unpacked_format
                    .decode_at(&p.h_slice[h_pos..h_pos + p.bytes]);
                h_pos += p.bytes;
                let mut im = p
                    .unpacked_format
                    .decode_at(&p.h_slice[h_pos..h_pos + p.bytes]);
                h_pos += p.bytes;
                if p.gribex_sh_bug_present && hc == (sub_k_rem as usize) {
                    re *= p.scals[lup];
                    im *= p.scals[lup];
                }
                dst[out_idx] = T::from_f64(re);
                dst[out_idx + 1] = T::from_f64(im);
                out_idx += 2;
                lup += 1;
            }
            hcount = count;
            sub_k_rem -= 1;
        }

        let count = maxv - hcount;
        if count > 0 {
            let scal_slice = &p.scals[mmax + hcount..p.maxv_total];
            let out_slice = &mut dst[out_idx..out_idx + 2 * count];
            let imag_zero = mmax == 0;
            match p.width {
                0 => {
                    for (&scal, out_pair) in scal_slice.iter().zip(out_slice.chunks_exact_mut(2)) {
                        let c = scale_spectral::<T, UNIT_D>(0, p.s, p.ref_val, p.d, scal);
                        out_pair[0] = c;
                        out_pair[1] = if imag_zero { zero } else { c };
                    }
                }
                8 => {
                    let byte_pos = bit_pos >> 3;
                    let in_slice = &p.packed_bytes[byte_pos..byte_pos + 2 * count];
                    if imag_zero {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(2))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            out_pair[0] = scale_spectral::<T, UNIT_D>(
                                inp[0] as u64,
                                p.s,
                                p.ref_val,
                                p.d,
                                scal,
                            );
                            out_pair[1] = zero;
                        }
                    } else {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(2))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            out_pair[0] = scale_spectral::<T, UNIT_D>(
                                inp[0] as u64,
                                p.s,
                                p.ref_val,
                                p.d,
                                scal,
                            );
                            out_pair[1] = scale_spectral::<T, UNIT_D>(
                                inp[1] as u64,
                                p.s,
                                p.ref_val,
                                p.d,
                                scal,
                            );
                        }
                    }
                    bit_pos += 16 * count;
                }
                12 => {
                    let byte_pos = bit_pos >> 3;
                    let in_slice = &p.packed_bytes[byte_pos..byte_pos + 3 * count];
                    if imag_zero {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(3))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 = ((inp[0] as u64) << 4) | ((inp[1] as u64) >> 4);
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] = zero;
                        }
                    } else {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(3))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let b1 = inp[1] as u64;
                            let u0 = ((inp[0] as u64) << 4) | (b1 >> 4);
                            let u1 = ((b1 & 0x0f) << 8) | (inp[2] as u64);
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] =
                                scale_spectral::<T, UNIT_D>(u1, p.s, p.ref_val, p.d, scal);
                        }
                    }
                    bit_pos += 24 * count;
                }
                16 => {
                    let byte_pos = bit_pos >> 3;
                    let in_slice = &p.packed_bytes[byte_pos..byte_pos + 4 * count];
                    if imag_zero {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(4))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 = u16::from_be_bytes([inp[0], inp[1]]) as u64;
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] = zero;
                        }
                    } else {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(4))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 = u16::from_be_bytes([inp[0], inp[1]]) as u64;
                            let u1 = u16::from_be_bytes([inp[2], inp[3]]) as u64;
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] =
                                scale_spectral::<T, UNIT_D>(u1, p.s, p.ref_val, p.d, scal);
                        }
                    }
                    bit_pos += 32 * count;
                }
                24 => {
                    let byte_pos = bit_pos >> 3;
                    let in_slice = &p.packed_bytes[byte_pos..byte_pos + 6 * count];
                    if imag_zero {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(6))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 =
                                ((inp[0] as u64) << 16) | ((inp[1] as u64) << 8) | (inp[2] as u64);
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] = zero;
                        }
                    } else {
                        for ((&scal, inp), out_pair) in scal_slice
                            .iter()
                            .zip(in_slice.chunks_exact(6))
                            .zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 =
                                ((inp[0] as u64) << 16) | ((inp[1] as u64) << 8) | (inp[2] as u64);
                            let u1 =
                                ((inp[3] as u64) << 16) | ((inp[4] as u64) << 8) | (inp[5] as u64);
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] =
                                scale_spectral::<T, UNIT_D>(u1, p.s, p.ref_val, p.d, scal);
                        }
                    }
                    bit_pos += 48 * count;
                }
                w => {
                    if imag_zero {
                        for (&scal, out_pair) in
                            scal_slice.iter().zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 = read_bits_unchecked(p.packed_bytes, bit_pos, w);
                            bit_pos += 2 * w;
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] = zero;
                        }
                    } else {
                        for (&scal, out_pair) in
                            scal_slice.iter().zip(out_slice.chunks_exact_mut(2))
                        {
                            let u0 = read_bits_unchecked(p.packed_bytes, bit_pos, w);
                            let u1 = read_bits_unchecked(p.packed_bytes, bit_pos + w, w);
                            bit_pos += 2 * w;
                            out_pair[0] =
                                scale_spectral::<T, UNIT_D>(u0, p.s, p.ref_val, p.d, scal);
                            out_pair[1] =
                                scale_spectral::<T, UNIT_D>(u1, p.s, p.ref_val, p.d, scal);
                        }
                    }
                }
            }
            out_idx += 2 * count;
        }

        maxv -= 1;
        mmax += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_spectral_complex(
        payload: &[u8],
        bpv: u8,
        ref_val: f64,
        bin_scale_factor: i32,
        dec_scale_factor: i32,
        laplacian_operator: f64,
        sub_k: usize,
        pen_j: usize,
    ) -> Vec<f64> {
        let n_vals = (pen_j + 1) * (pen_j + 2);
        let d = codes_pow10(-dec_scale_factor as i64);
        let s = codes_pow2(bin_scale_factor);
        let hsize = 4 * (sub_k + 1) * (sub_k + 2);
        let mut scals = vec![0.0_f64; pen_j + 1];
        for (idx, slot) in scals.iter_mut().enumerate().skip(1) {
            let operat = ((idx * (idx + 1)) as f64).powf(laplacian_operator);
            *slot = if operat != 0.0 { 1.0 / operat } else { 0.0 };
        }
        let mut out = vec![0.0_f64; n_vals];
        let mut h_pos = 0usize;
        let mut reader = crate::bitstream::BitReader::new(&payload[hsize..]);
        let mut maxv = pen_j + 1;
        let mut mmax = 0usize;
        let mut sub_k_rem = sub_k as isize;
        let mut idx = 0usize;
        while maxv > 0 {
            let mut lup = mmax;
            let mut hcount = 0usize;
            if sub_k_rem >= 0 {
                let count = (sub_k_rem as usize) + 1;
                for _ in 0..count {
                    out[idx] = f32_be(&payload[h_pos..h_pos + 4]) as f64;
                    h_pos += 4;
                    out[idx + 1] = f32_be(&payload[h_pos..h_pos + 4]) as f64;
                    h_pos += 4;
                    idx += 2;
                    lup += 1;
                }
                hcount = count;
                sub_k_rem -= 1;
            }
            for _ in hcount..maxv {
                let u0 = reader.read_u64(bpv as usize).unwrap();
                let u1 = reader.read_u64(bpv as usize).unwrap();
                out[idx] = d * (((u0 as f64) * s) + ref_val) * scals[lup];
                out[idx + 1] = if mmax == 0 {
                    0.0
                } else {
                    d * (((u1 as f64) * s) + ref_val) * scals[lup]
                };
                idx += 2;
                lup += 1;
            }
            maxv -= 1;
            mmax += 1;
        }
        out
    }

    #[test]
    fn spectral_complex_sub_k_gt_pen_j_returns_error() {
        let mut out = vec![0.0_f64; 12];
        let mut os = OutputSlice::F64(&mut out);
        let err = decode_spectral_complex(
            &[0u8; 64],
            16,
            0.0,
            0,
            0,
            0.5,
            3,
            3,
            3,
            2,
            2,
            2,
            UnpackedFloatFormat::Ieee32,
            false,
            &mut os,
        )
        .unwrap_err();
        assert!(matches!(err, DecodeError::InvalidData { .. }));
    }

    #[test]
    fn spectral_complex_width_specializations_match_reference() {
        let sub_k = 1usize;
        let pen_j = 4usize;
        let h_pairs = (sub_k + 1) * (sub_k + 2) / 2;
        let n_vals = (pen_j + 1) * (pen_j + 2);
        let packed_pairs = (n_vals / 2) - h_pairs;

        for (bpv, dec_scale) in [(8u8, 0i32), (12, 1), (16, 0), (16, 2), (24, -1), (10, 0)] {
            let mut payload = Vec::new();
            for i in 0..(h_pairs * 2) {
                let val = (i as f32) * 0.25 - 1.5;
                payload.extend_from_slice(&val.to_be_bytes());
            }
            let packed_bytes = (packed_pairs * 2 * (bpv as usize)).div_ceil(8);
            for i in 0..packed_bytes {
                payload.push(((i * 37 + 13) & 0xff) as u8);
            }

            let expected =
                reference_spectral_complex(&payload, bpv, -10.25, -4, dec_scale, 0.5, sub_k, pen_j);
            let mut actual = vec![0.0_f64; n_vals];
            let mut os = OutputSlice::F64(&mut actual);
            decode_spectral_complex(
                &payload,
                bpv,
                -10.25,
                -4,
                dec_scale,
                0.5,
                sub_k,
                sub_k,
                sub_k,
                pen_j,
                pen_j,
                pen_j,
                UnpackedFloatFormat::Ieee32,
                false,
                &mut os,
            )
            .unwrap();
            assert_eq!(
                actual, expected,
                "mismatch for bpv={bpv} dec_scale={dec_scale}"
            );
        }
    }

    #[test]
    fn spectral_complex_huge_truncation_returns_error_without_overflow() {
        let mut out = vec![0.0_f64; 16];
        let mut os = OutputSlice::F64(&mut out);
        for huge in [u32::MAX as usize, usize::MAX] {
            let err = decode_spectral_complex(
                &[0u8; 64],
                16,
                0.0,
                0,
                0,
                0.5,
                0,
                0,
                0,
                huge,
                huge,
                huge,
                UnpackedFloatFormat::Ieee32,
                false,
                &mut os,
            )
            .unwrap_err();
            assert!(matches!(err, DecodeError::InvalidData { .. }));
        }
    }
}
