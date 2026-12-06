//! Pure-Rust GRIB1/GRIB2 data payload decoders and lock-free Rayon batch orchestration.

pub mod bifourier;
pub mod codecs;
pub mod compact;
pub mod extra_codecs;
pub mod grib1;
pub mod grib2;
pub mod jump;
pub mod jump_info;
pub mod legacy_packing;
pub mod scanning;
pub mod spectral;

pub use compact::{
    decode_grib_ranges_arrow, decode_grib_ranges_compact, decode_submessage_arrow,
    decode_submessage_compact, msb_bitmap_to_lsb, ArrowDecodeResult, CompactDecodeResult,
    CompactDtype, CompactValues,
};

pub use jump::{
    build_jump_plan, decode_complex_ranges, decode_grib_ranges, decode_submessage_sliced_payload,
    decode_submessage_sliced_payload_with_bitmap, logical_to_physical_ranges,
    plan_submessage_byte_ranges, BitmapJumpIndex, CcsdsRsiIndex, ComplexGroupIndex, JumpPlan,
    RangeSpec, SubmessageByteRange,
};
pub(crate) use jump_info::{
    build_ccsds_jump_info_from_capture, build_complex_jump_info_from_capture,
};
pub use jump_info::{index_jump_info_entries, jump_decode_from_source, JumpInfo, JumpInfoKind};

use rayon::prelude::*;

use crate::bitstream::OutputSlice;
use crate::decode::grib1::decode_grib1;
use crate::decode::grib2::decode_grib2;
use crate::decode::scanning::apply_alternative_row_scanning_in_place;
use crate::error::DecodeError;
use crate::grid::GridInfo;
use crate::header::SubmessageRef;

/// Runtime options controlling value decoding and post-processing.
#[derive(Debug, Clone, Copy)]
pub struct DecodeOptions {
    pub missing_value: f64,
    pub apply_alternative_row_scan: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            missing_value: f64::NAN,
            apply_alternative_row_scan: false,
        }
    }
}

/// Decode one [`SubmessageRef`] directly into `out`.
pub fn decode_submessage(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    if out.len() < grid.number_of_points {
        return Err(DecodeError::BufferTooSmall {
            expected: grid.number_of_points,
            actual: out.len(),
        });
    }
    match sub.edition {
        1 => decode_grib1(data, sub, grid, opts.missing_value, out)?,
        2 => decode_grib2(data, sub, grid, opts.missing_value, out)?,
        other => {
            return Err(DecodeError::InvalidData {
                msg: format!("unsupported GRIB edition {other}"),
            });
        }
    }
    if opts.apply_alternative_row_scan {
        apply_alternative_row_scanning_in_place(out, grid);
    }
    Ok(())
}

/// Decode a batch of uniform-grid submessages directly into a preallocated contiguous `f32` buffer.
///
/// Uses lock-free Rayon parallelism when `targets.len() > 1`.
pub fn decode_batch_f32(
    data: &[u8],
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f32],
) -> Result<(), DecodeError> {
    let expected = targets.len() * stride;
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out.len(),
        });
    }
    for &(_, g) in targets {
        if g.number_of_points != stride {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "batch decode requires uniform grid point count: expected {stride}, got {}",
                    g.number_of_points
                ),
            });
        }
    }

    let slice = &mut out[..expected];
    if targets.len() <= 1 {
        for (chunk, &(sub, grid)) in slice.chunks_exact_mut(stride).zip(targets.iter()) {
            let mut os = OutputSlice::F32(chunk);
            decode_submessage(data, sub, grid, opts, &mut os)?;
        }
        return Ok(());
    }

    slice
        .par_chunks_exact_mut(stride)
        .zip(targets.par_iter())
        .try_for_each(|(chunk, &(sub, grid))| {
            let mut os = OutputSlice::F32(chunk);
            decode_submessage(data, sub, grid, opts, &mut os)
        })
}

/// Decode a batch of uniform-grid submessages directly into a preallocated contiguous `f64` buffer.
///
/// Uses lock-free Rayon parallelism when `targets.len() > 1`.
pub fn decode_batch_f64(
    data: &[u8],
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    let expected = targets.len() * stride;
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out.len(),
        });
    }
    for &(_, g) in targets {
        if g.number_of_points != stride {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "batch decode requires uniform grid point count: expected {stride}, got {}",
                    g.number_of_points
                ),
            });
        }
    }

    let slice = &mut out[..expected];
    if targets.len() <= 1 {
        for (chunk, &(sub, grid)) in slice.chunks_exact_mut(stride).zip(targets.iter()) {
            let mut os = OutputSlice::F64(chunk);
            decode_submessage(data, sub, grid, opts, &mut os)?;
        }
        return Ok(());
    }

    slice
        .par_chunks_exact_mut(stride)
        .zip(targets.par_iter())
        .try_for_each(|(chunk, &(sub, grid))| {
            let mut os = OutputSlice::F64(chunk);
            decode_submessage(data, sub, grid, opts, &mut os)
        })
}

fn decode_batch_managed_inner<T, F>(
    file: &crate::header::GribFile,
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    out: &mut [T],
    decode_wave: F,
) -> Result<(), DecodeError>
where
    F: Fn(&[u8], &[(&SubmessageRef, &GridInfo)], &mut [T]) -> Result<(), DecodeError>,
{
    let expected = targets.len() * stride;
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out.len(),
        });
    }
    let slice = &mut out[..expected];
    if targets.len() <= 1 || stride == 0 {
        return decode_wave(file.as_bytes(), targets, slice);
    }

    let total_msg_bytes: usize = targets.iter().map(|&(sub, _)| sub.msg_len).sum();
    if total_msg_bytes > 32 * 1024 * 1024 {
        let avg_bytes = (total_msg_bytes / targets.len()).max(1);
        let min_wave = (rayon::current_num_threads() * 4).max(32);
        let wave_rows = ((48 * 1024 * 1024) / avg_bytes).max(min_wave);
        let mut wave_subs: Vec<&SubmessageRef> = Vec::with_capacity(wave_rows);

        for (out_chunk, target_chunk) in slice
            .chunks_mut(wave_rows * stride)
            .zip(targets.chunks(wave_rows))
        {
            decode_wave(file.as_bytes(), target_chunk, out_chunk)?;
            wave_subs.clear();
            wave_subs.extend(target_chunk.iter().map(|&(s, _)| s));
            file.release_submessage_pages(&wave_subs);
        }
    } else {
        decode_wave(file.as_bytes(), targets, slice)?;
        if total_msg_bytes > 8 * 1024 * 1024 {
            let subs: Vec<&SubmessageRef> = targets.iter().map(|&(s, _)| s).collect();
            file.release_submessage_pages(&subs);
        }
    }
    Ok(())
}

/// Decode a batch of uniform-grid submessages in wavefronts and release consumed mmap pages.
pub fn decode_batch_f32_managed(
    file: &crate::header::GribFile,
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f32],
) -> Result<(), DecodeError> {
    decode_batch_managed_inner(
        file,
        targets,
        stride,
        out,
        |data, wave_targets, wave_out| decode_batch_f32(data, wave_targets, stride, opts, wave_out),
    )
}

/// Decode a batch of uniform-grid submessages in wavefronts and release consumed mmap pages.
pub fn decode_batch_f64_managed(
    file: &crate::header::GribFile,
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    decode_batch_managed_inner(
        file,
        targets,
        stride,
        out,
        |data, wave_targets, wave_out| decode_batch_f64(data, wave_targets, stride, opts, wave_out),
    )
}

fn decode_batch_file_inner<T: Send, F>(
    file: &crate::header::GribFile,
    indices: &[usize],
    grids: &[&GridInfo],
    stride: usize,
    out: &mut [T],
    decode_wave: F,
) -> Result<(), DecodeError>
where
    F: Fn(&[usize], &[&GridInfo], &mut [T]) -> Result<(), DecodeError> + Sync,
{
    if indices.len() != grids.len() {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "batch decode requires matching indices and grids lengths ({} != {})",
                indices.len(),
                grids.len()
            ),
        });
    }
    let expected = indices
        .len()
        .checked_mul(stride)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "batch decode output size overflow".to_string(),
        })?;
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out.len(),
        });
    }

    let subs = file.submessages();
    for (&msg_idx, &g) in indices.iter().zip(grids.iter()) {
        if msg_idx >= subs.len() {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "submessage index {msg_idx} out of range (count={})",
                    subs.len()
                ),
            });
        }
        if g.number_of_points != stride {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "batch decode requires uniform grid point count: expected {stride}, got {}",
                    g.number_of_points
                ),
            });
        }
    }

    if indices.is_empty() || stride == 0 {
        return Ok(());
    }

    let slice = &mut out[..expected];
    if indices.len() == 1 {
        file.prefetch_submessage_indices(indices);
        return decode_wave(indices, grids, slice);
    }

    let total_msg_bytes: usize = indices.iter().map(|&idx| subs[idx].msg_len).sum();
    if total_msg_bytes > 32 * 1024 * 1024 {
        let avg_bytes = (total_msg_bytes / indices.len()).max(1);
        let min_wave = (rayon::current_num_threads() * 4).max(32);
        let wave_rows = ((48 * 1024 * 1024) / avg_bytes).max(min_wave);
        let mut wave_subs: Vec<&SubmessageRef> = Vec::with_capacity(wave_rows);

        for ((out_chunk, idx_chunk), grid_chunk) in slice
            .chunks_mut(wave_rows * stride)
            .zip(indices.chunks(wave_rows))
            .zip(grids.chunks(wave_rows))
        {
            file.prefetch_submessage_indices(idx_chunk);
            decode_wave(idx_chunk, grid_chunk, out_chunk)?;
            wave_subs.clear();
            wave_subs.extend(idx_chunk.iter().map(|&idx| &subs[idx]));
            file.release_submessage_pages(&wave_subs);
        }
    } else {
        file.prefetch_submessage_indices(indices);
        decode_wave(indices, grids, slice)?;
        if total_msg_bytes > 8 * 1024 * 1024 {
            let wave_subs: Vec<&SubmessageRef> = indices.iter().map(|&idx| &subs[idx]).collect();
            file.release_submessage_pages(&wave_subs);
        }
    }
    Ok(())
}

/// Decode a batch of uniform-grid submessages from a [`crate::header::GribFile`] (including
/// multi-chunk `Backing::Chunks`) in wavefronts using zero-copy per-submessage slices.
pub fn decode_batch_f32_file(
    file: &crate::header::GribFile,
    indices: &[usize],
    grids: &[&GridInfo],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f32],
) -> Result<(), DecodeError> {
    let subs = file.submessages();
    decode_batch_file_inner(
        file,
        indices,
        grids,
        stride,
        out,
        |w_idx, w_grids, w_out| {
            if w_idx.len() <= 1 {
                for (chunk, (&msg_idx, &grid)) in w_out
                    .chunks_exact_mut(stride)
                    .zip(w_idx.iter().zip(w_grids.iter()))
                {
                    let mut os = OutputSlice::F32(chunk);
                    decode_submessage(
                        file.submessage_bytes(msg_idx),
                        &subs[msg_idx],
                        grid,
                        opts,
                        &mut os,
                    )?;
                }
                return Ok(());
            }
            w_out
                .par_chunks_exact_mut(stride)
                .zip(w_idx.par_iter().zip(w_grids.par_iter()))
                .try_for_each(|(chunk, (&msg_idx, &grid))| {
                    let mut os = OutputSlice::F32(chunk);
                    decode_submessage(
                        file.submessage_bytes(msg_idx),
                        &subs[msg_idx],
                        grid,
                        opts,
                        &mut os,
                    )
                })
        },
    )
}

/// Decode a batch of uniform-grid submessages from a [`crate::header::GribFile`] (including
/// multi-chunk `Backing::Chunks`) in wavefronts using zero-copy per-submessage slices.
pub fn decode_batch_f64_file(
    file: &crate::header::GribFile,
    indices: &[usize],
    grids: &[&GridInfo],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    let subs = file.submessages();
    decode_batch_file_inner(
        file,
        indices,
        grids,
        stride,
        out,
        |w_idx, w_grids, w_out| {
            if w_idx.len() <= 1 {
                for (chunk, (&msg_idx, &grid)) in w_out
                    .chunks_exact_mut(stride)
                    .zip(w_idx.iter().zip(w_grids.iter()))
                {
                    let mut os = OutputSlice::F64(chunk);
                    decode_submessage(
                        file.submessage_bytes(msg_idx),
                        &subs[msg_idx],
                        grid,
                        opts,
                        &mut os,
                    )?;
                }
                return Ok(());
            }
            w_out
                .par_chunks_exact_mut(stride)
                .zip(w_idx.par_iter().zip(w_grids.par_iter()))
                .try_for_each(|(chunk, (&msg_idx, &grid))| {
                    let mut os = OutputSlice::F64(chunk);
                    decode_submessage(
                        file.submessage_bytes(msg_idx),
                        &subs[msg_idx],
                        grid,
                        opts,
                        &mut os,
                    )
                })
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::GribFile;
    use gribx_registry::Registry;

    fn make_grib1_sec1(has_sec2: bool, dec_scale: i16) -> Vec<u8> {
        let mut s1 = vec![0u8; 28];
        s1[0..3].copy_from_slice(&[0, 0, 28]);
        s1[3] = 128; // table2Version
        s1[4] = 98; // centre
        s1[5] = 1;
        s1[6] = 255;
        s1[7] = if has_sec2 { 0x80 } else { 0x00 };
        s1[8] = 130; // t
        s1[9] = 100; // isobaric
        s1[10..12].copy_from_slice(&500u16.to_be_bytes());
        s1[12] = 24;
        s1[13] = 1;
        s1[14] = 1;
        s1[24] = 21;
        let ds_u16 = if dec_scale < 0 {
            ((-dec_scale) as u16) | 0x8000
        } else {
            dec_scale as u16
        };
        s1[26..28].copy_from_slice(&ds_u16.to_be_bytes());
        s1
    }

    fn make_grib1_sec2_latlon(ni: u16, nj: u16) -> Vec<u8> {
        let mut s2 = vec![0u8; 32];
        s2[0..3].copy_from_slice(&[0, 0, 32]);
        s2[4] = 255;
        s2[5] = 0; // latlon
        s2[6..8].copy_from_slice(&ni.to_be_bytes());
        s2[8..10].copy_from_slice(&nj.to_be_bytes());
        s2[10..13].copy_from_slice(&[0x01, 0x5f, 0x90]); // 90.000
        s2[13..16].copy_from_slice(&[0, 0, 0]);
        s2[16] = 0x80;
        s2[17..20].copy_from_slice(&[0x81, 0x5f, 0x90]); // -90.000
        s2[20..23].copy_from_slice(&[0x05, 0x7e, 0x40]); // 359.000
        s2[23..25].copy_from_slice(&1000u16.to_be_bytes());
        s2[25..27].copy_from_slice(&1000u16.to_be_bytes());
        s2
    }

    #[test]
    fn grib1_over_16mib_gribex_length_hack_roundtrip() {
        // Construct a synthetic >16 MiB GRIB1 message encoded with the 0x800000 GRIBEX length trick.
        let n_points = 17_000_000usize;
        let payload_len = n_points; // 8 bpv -> 1 byte per point
        let raw_sec4_len = 11 + payload_len;
        // GRIBEX formula: total = (raw_tlen & 0x7fffff)*120 - coded_sec4_len + 4
        // where raw_tlen = (total_rounded_up / 120) | 0x800000 and coded_sec4_len = 120 - (rem) < 120.
        let s1 = make_grib1_sec1(true, 0);
        // Set grid to 4000 x 4250 = 17,000,000 points
        let s2 = make_grib1_sec2_latlon(4000, 4250);
        let unpadded_total = 8 + s1.len() + s2.len() + raw_sec4_len + 4;
        let rem = unpadded_total % 120;
        let coded_sec4_len = if rem == 0 { 0usize } else { 120 - rem };
        let k_blocks = (unpadded_total + coded_sec4_len).div_ceil(120);
        let exact_total = k_blocks * 120 - coded_sec4_len + 4;
        let extra_pad = exact_total - unpadded_total;

        let mut msg = Vec::with_capacity(exact_total);
        msg.extend_from_slice(b"GRIB");
        let coded_tlen = (k_blocks as u32) | 0x80_0000;
        msg.extend_from_slice(&coded_tlen.to_be_bytes()[1..4]);
        msg.push(1);
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s2);
        msg.extend_from_slice(&(coded_sec4_len as u32).to_be_bytes()[1..4]);
        msg.push(0x00); // grid_simple
        msg.extend_from_slice(&0i16.to_be_bytes());
        msg.extend_from_slice(&0u32.to_be_bytes()); // ref = 0.0
        msg.push(8); // 8 bpv
        msg.resize(msg.len() + n_points + extra_pad, 42u8);
        msg.extend_from_slice(b"7777");
        assert_eq!(msg.len(), exact_total);

        let gf = GribFile::from_bytes(msg);
        assert_eq!(gf.submessages().len(), 1);
        let sub = &gf.submessages()[0];
        assert_eq!(sub.msg_len, exact_total);

        let reg = Registry::global();
        let meta = gf.resolve_all_meta(reg, false, false);
        assert_eq!(meta[0].grid.number_of_points, n_points);

        let mut out = vec![0.0_f32; n_points];
        let mut os = OutputSlice::F32(&mut out);
        decode_submessage(
            gf.as_bytes(),
            sub,
            &meta[0].grid,
            DecodeOptions::default(),
            &mut os,
        )
        .unwrap();
        assert_eq!(out[0], 42.0);
        assert_eq!(out[n_points - 1], 42.0);
    }

    #[test]
    fn grib2_template_5_4_ieee_64_and_5_50_spectral_simple() {
        // Test GRIB2 5.4 IEEE 64-bit direct unpack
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
        // Sec 3 (72 bytes regular_ll 2x2)
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());
        s3[30..34].copy_from_slice(&2u32.to_be_bytes());
        s3[34..38].copy_from_slice(&2u32.to_be_bytes());
        s3[54] = 0x30;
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
        // Sec 5 (12 bytes Template 5.4 precision=2)
        let mut s5 = vec![0u8; 12];
        s5[0..4].copy_from_slice(&12u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&4u16.to_be_bytes());
        s5[11] = 2; // 64-bit IEEE
        msg.extend_from_slice(&s5);
        // Sec 6 (no bitmap)
        msg.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
        // Sec 7 (5 + 32 bytes)
        msg.extend_from_slice(&37u32.to_be_bytes());
        msg.push(7);
        for v in [1.25_f64, -3.5_f64, 1e12_f64, 0.0_f64] {
            msg.extend_from_slice(&v.to_be_bytes());
        }
        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());

        let gf = GribFile::from_bytes(msg);
        let reg = Registry::global();
        let meta = gf.resolve_all_meta(reg, false, false);
        assert_eq!(meta[0].packing_type, "grid_ieee");
        let mut out = vec![0.0_f64; 4];
        let mut os = OutputSlice::F64(&mut out);
        decode_submessage(
            gf.as_bytes(),
            &gf.submessages()[0],
            &meta[0].grid,
            DecodeOptions::default(),
            &mut os,
        )
        .unwrap();
        assert_eq!(out, vec![1.25, -3.5, 1e12, 0.0]);
    }

    #[test]
    fn decode_batch_file_validation_and_parallel_chunks() {
        use std::sync::Arc;

        struct VecShared(Vec<u8>);
        impl crate::header::SharedBytes for VecShared {
            fn as_slice(&self) -> &[u8] {
                &self.0
            }
        }

        let make_msg = |vals: [f64; 4]| {
            let mut msg = Vec::new();
            msg.extend_from_slice(b"GRIB\0\0\0\x02");
            let len_pos = msg.len();
            msg.extend_from_slice(&0u64.to_be_bytes());
            let mut s1 = vec![0u8; 21];
            s1[0..4].copy_from_slice(&21u32.to_be_bytes());
            s1[4] = 1;
            s1[5..7].copy_from_slice(&98u16.to_be_bytes());
            s1[9] = 35;
            s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
            s1[14] = 1;
            s1[15] = 1;
            msg.extend_from_slice(&s1);
            let mut s3 = vec![0u8; 72];
            s3[0..4].copy_from_slice(&72u32.to_be_bytes());
            s3[4] = 3;
            s3[6..10].copy_from_slice(&4u32.to_be_bytes());
            s3[30..34].copy_from_slice(&2u32.to_be_bytes());
            s3[34..38].copy_from_slice(&2u32.to_be_bytes());
            s3[54] = 0x30;
            msg.extend_from_slice(&s3);
            let mut s4 = vec![0u8; 34];
            s4[0..4].copy_from_slice(&34u32.to_be_bytes());
            s4[4] = 4;
            s4[11] = 1;
            s4[18] = 1;
            s4[22] = 100;
            s4[28] = 255;
            msg.extend_from_slice(&s4);
            let mut s5 = vec![0u8; 12];
            s5[0..4].copy_from_slice(&12u32.to_be_bytes());
            s5[4] = 5;
            s5[5..9].copy_from_slice(&4u32.to_be_bytes());
            s5[9..11].copy_from_slice(&4u16.to_be_bytes());
            s5[11] = 2;
            msg.extend_from_slice(&s5);
            msg.extend_from_slice(&[0, 0, 0, 6, 6, 255]);
            msg.extend_from_slice(&37u32.to_be_bytes());
            msg.push(7);
            for v in vals {
                msg.extend_from_slice(&v.to_be_bytes());
            }
            msg.extend_from_slice(b"7777");
            let total = msg.len() as u64;
            msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());
            msg
        };

        let m1 = make_msg([1.0, 2.0, 3.0, 4.0]);
        let m2 = make_msg([5.0, 6.0, 7.0, 8.0]);
        let gf = GribFile::from_chunks_with_options(
            vec![Arc::new(VecShared(m1)), Arc::new(VecShared(m2))],
            false,
        );
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let grids = [&meta[0].grid, &meta[1].grid];

        let mut out64 = vec![0.0_f64; 8];
        decode_batch_f64_file(
            &gf,
            &[0, 1],
            &grids,
            4,
            DecodeOptions::default(),
            &mut out64,
        )
        .unwrap();
        assert_eq!(out64, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let mut out32 = vec![0.0_f32; 8];
        decode_batch_f32_file(
            &gf,
            &[1, 0],
            &grids,
            4,
            DecodeOptions::default(),
            &mut out32,
        )
        .unwrap();
        assert_eq!(out32, vec![5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0]);

        // Empty batch
        decode_batch_f64_file(&gf, &[], &[], 4, DecodeOptions::default(), &mut []).unwrap();

        // Error checks: mismatched slice lengths, out-of-range index, small buffer
        assert!(
            decode_batch_f64_file(&gf, &[0], &grids, 4, DecodeOptions::default(), &mut out64)
                .is_err()
        );
        assert!(decode_batch_f64_file(
            &gf,
            &[0, 99],
            &grids,
            4,
            DecodeOptions::default(),
            &mut out64
        )
        .is_err());
        let mut small = vec![0.0_f64; 4];
        assert!(decode_batch_f64_file(
            &gf,
            &[0, 1],
            &grids,
            4,
            DecodeOptions::default(),
            &mut small
        )
        .is_err());
    }
}
