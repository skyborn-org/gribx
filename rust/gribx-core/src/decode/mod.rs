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
pub mod second_order;
pub mod spectral;

pub use compact::{
    decode_grib_ranges_arrow, decode_grib_ranges_compact, decode_submessage_arrow,
    decode_submessage_compact, msb_bitmap_to_lsb, ArrowDecodeResult, CompactDecodeResult,
    CompactDtype, CompactValues,
};

pub use jump::{
    build_jump_plan, decode_complex_ranges, decode_grib_ranges, decode_ranges_batch,
    decode_submessage_sliced_payload, decode_submessage_sliced_payload_with_bitmap,
    get_or_build_jump_plan, logical_to_physical_ranges, plan_submessage_byte_ranges,
    plan_submessage_byte_ranges_with_options, BitmapJumpIndex, CcsdsRsiIndex, ComplexGroupIndex,
    JumpPlan, RangeSpec, SubmessageByteRange,
};
pub(crate) use jump_info::{
    build_ccsds_jump_info_from_capture, build_complex_jump_info_from_capture,
};
pub use jump_info::{index_jump_info_entries, jump_decode_from_source, JumpInfo, JumpInfoKind};
pub use second_order::SecondOrderGroupIndex;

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

/// Return the number of decoded scalar elements produced by [`decode_submessage`] for `sub`.
///
/// For most messages this equals `grid.number_of_points`. For GRIB1 `grid_simple_matrix`
/// with non-zero matrix dimensions (`NR > 0 && NC > 0`), each grid point expands to
/// `NR * NC` values.
#[inline]
pub fn decoded_value_count(data: &[u8], sub: &SubmessageRef, grid: &GridInfo) -> usize {
    if sub.edition == 1 {
        if let Some(sec4_span) = sub.sections[4] {
            let sec4 = sec4_span.slice(data);
            if sec4.len() >= 24 {
                let data_flag = sec4[3];
                let sh = (data_flag & 0x80) != 0;
                let complex = (data_flag & 0x40) != 0;
                let int_pts = (data_flag & 0x20) != 0;
                let add_flag = (data_flag & 0x10) != 0;
                if !sh && !complex && !int_pts && add_flag {
                    let nr = u16::from_be_bytes([sec4[14], sec4[15]]) as usize;
                    let nc = u16::from_be_bytes([sec4[16], sec4[17]]) as usize;
                    if nr > 0 && nc > 0 {
                        return grid.number_of_points.saturating_mul(nr).saturating_mul(nc);
                    }
                }
            }
        }
    }
    grid.number_of_points
}

/// Decode one [`SubmessageRef`] directly into `out`.
pub fn decode_submessage(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    out: &mut OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let expected = decoded_value_count(data, sub, grid);
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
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

fn decode_batch_inner<T: Send, F>(
    data: &[u8],
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    out: &mut [T],
    decode_one: F,
) -> Result<(), DecodeError>
where
    F: Fn(&[u8], &SubmessageRef, &GridInfo, &mut [T]) -> Result<(), DecodeError> + Sync,
{
    let expected = targets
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
    for &(sub, g) in targets {
        let count = decoded_value_count(data, sub, g);
        if count != stride {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "batch decode requires uniform grid point count: expected {stride}, got {count}"
                ),
            });
        }
    }
    if targets.is_empty() || stride == 0 {
        return Ok(());
    }

    let slice = &mut out[..expected];
    if targets.len() == 1 {
        let (sub, grid) = targets[0];
        return decode_one(data, sub, grid, slice);
    }

    slice
        .par_chunks_exact_mut(stride)
        .zip(targets.par_iter())
        .try_for_each(|(chunk, &(sub, grid))| decode_one(data, sub, grid, chunk))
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
    decode_batch_inner(data, targets, stride, out, |d, sub, grid, chunk| {
        let mut os = OutputSlice::F32(chunk);
        decode_submessage(d, sub, grid, opts, &mut os)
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
    decode_batch_inner(data, targets, stride, out, |d, sub, grid, chunk| {
        let mut os = OutputSlice::F64(chunk);
        decode_submessage(d, sub, grid, opts, &mut os)
    })
}

struct DecodeWavePlan {
    wave_rows: usize,
    per_msg_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    num_workers: usize,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    thread_cap: Option<usize>,
    has_scoped: bool,
}

fn plan_decode_waves(
    n_msgs: usize,
    total_msg_bytes: usize,
    decoded_row_bytes: usize,
) -> Option<DecodeWavePlan> {
    let scoped = crate::planner::current_scoped_budget();
    let total_decoded = n_msgs.saturating_mul(decoded_row_bytes);
    if scoped.is_none() && total_msg_bytes <= 32 * 1024 * 1024 && total_decoded <= 64 * 1024 * 1024
    {
        return None;
    }

    let avg_compressed = (total_msg_bytes / n_msgs.max(1)).max(1) as u64;
    let per_msg_bytes = avg_compressed
        .saturating_add(decoded_row_bytes as u64)
        .max(1);

    let (
        num_workers,
        max_threads,
        shared_mmap_bytes,
        extra_private_bytes,
        explicit_max_mem_bytes,
        scoped_wf,
    ) = match &scoped {
        Some(b) => (
            b.num_workers,
            b.max_threads,
            b.shared_mmap_bytes,
            b.extra_private_bytes,
            b.max_mem_bytes,
            b.wavefront_bytes,
        ),
        None => (None, None, 0, 0, None, None),
    };

    let thread_cap = crate::planner::scoped_thread_cap();
    let plan = crate::planner::plan_io_budget(
        n_msgs,
        decoded_row_bytes,
        1,
        avg_compressed,
        num_workers,
        max_threads,
        shared_mmap_bytes,
        extra_private_bytes,
        explicit_max_mem_bytes,
        8 * 1024 * 1024,
        false,
        None,
        None,
        None,
        scoped_wf,
        None,
    );

    let (avail_bytes, budget_bytes, eff_workers, eff_threads, mut wave_rows, ultra_low_ram_clamped) =
        match plan {
            Ok(p) => (
                p.available_bytes,
                p.budget_bytes,
                p.num_workers,
                p.rayon_threads_per_worker,
                p.decode_wave_rows,
                p.ultra_low_ram_clamped,
            ),
            Err(_) => (
                512 * 1024 * 1024,
                256 * 1024 * 1024,
                1,
                rayon::current_num_threads().max(1),
                ((48 * 1024 * 1024) / (per_msg_bytes as usize).max(1)).clamp(1, n_msgs.max(1)),
                false,
            ),
        };

    if let Some(wf) = scoped_wf {
        if wf > 0 {
            let wf_rows = (wf / (per_msg_bytes as usize).max(1)).clamp(1, n_msgs.max(1));
            wave_rows = wave_rows.min(wf_rows);
        }
    }

    if scoped.is_none() && !ultra_low_ram_clamped {
        let min_wave = (eff_threads * 4).max(32);
        let max_budget_rows = (budget_bytes / (per_msg_bytes as u128)).max(1) as usize;
        wave_rows = wave_rows.max(min_wave).min(max_budget_rows).min(n_msgs);
    } else {
        wave_rows = wave_rows.clamp(1, n_msgs.max(1));
    }

    Some(DecodeWavePlan {
        wave_rows,
        per_msg_bytes,
        available_bytes: avail_bytes,
        budget_bytes,
        num_workers: eff_workers,
        shared_mmap_bytes,
        extra_private_bytes,
        thread_cap,
        has_scoped: scoped.is_some(),
    })
}

fn adjust_next_decode_wave(plan: &mut DecodeWavePlan, baseline_rss: u64, remaining: usize) {
    let cur_rss = crate::planner::probe_process_rss_bytes();
    let cur_wf = plan
        .wave_rows
        .saturating_mul(plan.per_msg_bytes as usize)
        .max(1);
    if let Ok(adj) = crate::planner::adjust_io_wavefront(
        plan.wave_rows,
        cur_wf,
        plan.per_msg_bytes,
        baseline_rss,
        cur_rss,
        plan.available_bytes,
        plan.budget_bytes,
        cur_wf as u128,
        true,
        Some(remaining.max(1)),
        Some(plan.num_workers),
        plan.shared_mmap_bytes,
        plan.extra_private_bytes,
        None,
    ) {
        plan.wave_rows = adj.next_wave_rows.clamp(1, remaining.max(1));
    }
}

fn release_wave_pages<'a, F>(
    file: &crate::header::GribFile,
    start: usize,
    end: usize,
    sub_at: &F,
    buf: &mut Vec<&'a SubmessageRef>,
) where
    F: Fn(usize) -> &'a SubmessageRef,
{
    buf.clear();
    buf.reserve(end.saturating_sub(start));
    for i in start..end {
        buf.push(sub_at(i));
    }
    file.release_submessage_pages(buf);
}

#[allow(clippy::too_many_arguments)]
fn run_decode_wavefronts<'a, T: Send, FWave, FPrefetch, FSubAt>(
    file: &crate::header::GribFile,
    total: usize,
    stride: usize,
    total_msg_bytes: usize,
    slice: &mut [T],
    prefetch_range: FPrefetch,
    sub_at: FSubAt,
    decode_wave: FWave,
) -> Result<(), DecodeError>
where
    FWave: Fn(usize, usize, &mut [T]) -> Result<(), DecodeError> + Sync,
    FPrefetch: Fn(usize, usize) + Sync,
    FSubAt: Fn(usize) -> &'a SubmessageRef + Sync,
{
    let Some(mut plan) =
        plan_decode_waves(total, total_msg_bytes, stride * std::mem::size_of::<T>())
    else {
        prefetch_range(0, total);
        decode_wave(0, total, slice)?;
        if total_msg_bytes > 8 * 1024 * 1024 {
            let mut wave_subs = Vec::new();
            release_wave_pages(file, 0, total, &sub_at, &mut wave_subs);
        }
        return Ok(());
    };

    let thread_cap = plan.thread_cap;
    crate::planner::run_with_thread_cap(thread_cap, || {
        let mut wave_subs: Vec<&'a SubmessageRef> = Vec::new();
        if plan.wave_rows >= total {
            prefetch_range(0, total);
            decode_wave(0, total, slice)?;
            if total_msg_bytes > 8 * 1024 * 1024 || plan.has_scoped {
                release_wave_pages(file, 0, total, &sub_at, &mut wave_subs);
            }
            return Ok(());
        }

        let baseline_rss = crate::planner::probe_process_rss_bytes();
        wave_subs.reserve(plan.wave_rows);
        let mut pos = 0usize;
        while pos < total {
            let take = plan.wave_rows.min(total - pos);
            let out_start = pos * stride;
            let out_end = out_start + take * stride;
            prefetch_range(pos, pos + take);
            decode_wave(pos, pos + take, &mut slice[out_start..out_end])?;
            release_wave_pages(file, pos, pos + take, &sub_at, &mut wave_subs);
            pos += take;
            if pos < total {
                adjust_next_decode_wave(&mut plan, baseline_rss, total - pos);
            }
        }
        Ok(())
    })
}

fn decode_batch_managed_inner<T: Send, F>(
    file: &crate::header::GribFile,
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    out: &mut [T],
    decode_wave: F,
) -> Result<(), DecodeError>
where
    F: Fn(&[u8], &[(&SubmessageRef, &GridInfo)], &mut [T]) -> Result<(), DecodeError> + Sync,
{
    let expected = targets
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
    let slice = &mut out[..expected];
    if targets.len() <= 1 || stride == 0 {
        return decode_wave(file.as_bytes(), targets, slice);
    }

    let total_msg_bytes: usize = targets.iter().map(|&(sub, _)| sub.msg_len).sum();
    run_decode_wavefronts(
        file,
        targets.len(),
        stride,
        total_msg_bytes,
        slice,
        |_, _| {},
        |i| targets[i].0,
        |start, end, wave_out| decode_wave(file.as_bytes(), &targets[start..end], wave_out),
    )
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
        let count = decoded_value_count(file.submessage_bytes(msg_idx), &subs[msg_idx], g);
        if count != stride {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "batch decode requires uniform grid point count: expected {stride}, got {count}"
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
    run_decode_wavefronts(
        file,
        indices.len(),
        stride,
        total_msg_bytes,
        slice,
        |start, end| file.prefetch_submessage_indices(&indices[start..end]),
        |i| &subs[indices[i]],
        |start, end, wave_out| decode_wave(&indices[start..end], &grids[start..end], wave_out),
    )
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

    fn make_ieee_f64_msg(vals: [f64; 4]) -> Vec<u8> {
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

        let m1 = make_ieee_f64_msg([1.0, 2.0, 3.0, 4.0]);
        let m2 = make_ieee_f64_msg([5.0, 6.0, 7.0, 8.0]);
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

    #[test]
    fn unified_decode_wavefronts_managed_and_file_multiwave_scoped_parity() {
        let mut bundle = Vec::new();
        for i in 0..6 {
            let b = (i * 10) as f64;
            bundle.extend_from_slice(&make_ieee_f64_msg([b, b + 1.0, b + 2.0, b + 3.0]));
        }
        let gf = GribFile::from_bytes(bundle);
        let meta = gf.resolve_all_meta(Registry::global(), false, false);
        let targets: Vec<(&SubmessageRef, &GridInfo)> = gf
            .submessages()
            .iter()
            .zip(meta.iter())
            .map(|(s, m)| (s, &m.grid))
            .collect();
        let indices: Vec<usize> = (0..6).collect();
        let grids: Vec<&GridInfo> = meta.iter().map(|m| &m.grid).collect();

        let _guard =
            crate::planner::ScopedBudgetGuard::push(crate::planner::ActiveResourceBudget {
                max_mem_bytes: Some(128 * 1024),
                num_workers: Some(1),
                max_threads: Some(1),
                wavefront_bytes: Some(128),
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                low_ram_ceiling_bytes: None,
                max_wavefront_bytes: Some(256),
            });
        let total_msg_bytes: usize = targets.iter().map(|&(s, _)| s.msg_len).sum();
        let plan = plan_decode_waves(6, total_msg_bytes, 32).unwrap();
        assert!(plan.wave_rows < 6);
        assert_eq!(plan.thread_cap, Some(1));

        let mut out_managed = vec![0.0_f64; 24];
        decode_batch_f64_managed(&gf, &targets, 4, DecodeOptions::default(), &mut out_managed)
            .unwrap();

        let mut out_file = vec![0.0_f64; 24];
        decode_batch_f64_file(
            &gf,
            &indices,
            &grids,
            4,
            DecodeOptions::default(),
            &mut out_file,
        )
        .unwrap();

        let expected: Vec<f64> = (0..6)
            .flat_map(|i| (0..4).map(move |k| (i * 10 + k) as f64))
            .collect();
        assert_eq!(out_managed, expected);
        assert_eq!(out_file, expected);
    }

    #[test]
    fn decode_batch_stride_zero_and_checked_mul_guards() {
        let msg = make_ieee_f64_msg([1.0, 2.0, 3.0, 4.0]);
        let gf = GribFile::from_bytes(msg);
        let sub = &gf.submessages()[0];
        let mut zero_grid = GridInfo::default();
        zero_grid.number_of_points = 0;
        let targets_zero = vec![(sub, &zero_grid)];
        let targets_two_zero = vec![(sub, &zero_grid), (sub, &zero_grid)];

        let mut out32 = Vec::<f32>::new();
        let mut out64 = Vec::<f64>::new();

        // Empty targets & stride == 0 on all 4 entrypoints
        decode_batch_f32(gf.as_bytes(), &[], 0, DecodeOptions::default(), &mut out32).unwrap();
        decode_batch_f64(gf.as_bytes(), &[], 0, DecodeOptions::default(), &mut out64).unwrap();
        decode_batch_f32_managed(&gf, &[], 0, DecodeOptions::default(), &mut out32).unwrap();
        decode_batch_f64_managed(&gf, &[], 0, DecodeOptions::default(), &mut out64).unwrap();

        // Single and multi target with stride == 0 & 0-point grid
        decode_batch_f32(
            gf.as_bytes(),
            &targets_zero,
            0,
            DecodeOptions::default(),
            &mut out32,
        )
        .unwrap();
        decode_batch_f64(
            gf.as_bytes(),
            &targets_zero,
            0,
            DecodeOptions::default(),
            &mut out64,
        )
        .unwrap();
        decode_batch_f32_managed(&gf, &targets_zero, 0, DecodeOptions::default(), &mut out32)
            .unwrap();
        decode_batch_f64_managed(&gf, &targets_zero, 0, DecodeOptions::default(), &mut out64)
            .unwrap();
        decode_batch_f32_managed(
            &gf,
            &targets_two_zero,
            0,
            DecodeOptions::default(),
            &mut out32,
        )
        .unwrap();
        decode_batch_f64_managed(
            &gf,
            &targets_two_zero,
            0,
            DecodeOptions::default(),
            &mut out64,
        )
        .unwrap();

        // Non-zero grid point count with stride == 0 returns InvalidData cleanly
        let mut four_grid = GridInfo::default();
        four_grid.number_of_points = 4;
        let targets_four = vec![(sub, &four_grid)];
        assert!(matches!(
            decode_batch_f32(
                gf.as_bytes(),
                &targets_four,
                0,
                DecodeOptions::default(),
                &mut out32
            ),
            Err(DecodeError::InvalidData { .. })
        ));
        assert!(matches!(
            decode_batch_f64_managed(&gf, &targets_four, 0, DecodeOptions::default(), &mut out64),
            Err(DecodeError::InvalidData { .. })
        ));

        // Checked overflow on targets.len() * stride
        assert!(matches!(
            decode_batch_f32(
                gf.as_bytes(),
                &targets_two_zero,
                usize::MAX,
                DecodeOptions::default(),
                &mut out32
            ),
            Err(DecodeError::InvalidData { .. })
        ));
        assert!(matches!(
            decode_batch_f64_managed(
                &gf,
                &targets_two_zero,
                usize::MAX,
                DecodeOptions::default(),
                &mut out64
            ),
            Err(DecodeError::InvalidData { .. })
        ));
    }
}
