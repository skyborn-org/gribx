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

use std::collections::HashMap;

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

fn release_wave_pages<'a>(
    file: &crate::header::GribFile,
    start: usize,
    end: usize,
    sub_at: &(dyn Fn(usize) -> &'a SubmessageRef + Sync),
    buf: &mut Vec<&'a SubmessageRef>,
) {
    buf.clear();
    buf.reserve(end.saturating_sub(start));
    for i in start..end {
        buf.push(sub_at(i));
    }
    file.release_submessage_pages(buf);
}

fn run_decode_wavefronts(
    total: usize,
    stride: usize,
    elem_bytes: usize,
    total_msg_bytes: usize,
    prefetch_range: &(dyn Fn(usize, usize) + Sync),
    release_range: &mut (dyn FnMut(usize, usize) + Send),
    decode_wave: &mut (dyn FnMut(usize, usize) -> Result<(), DecodeError> + Send),
) -> Result<(), DecodeError> {
    let Some(mut plan) = plan_decode_waves(total, total_msg_bytes, stride * elem_bytes) else {
        prefetch_range(0, total);
        decode_wave(0, total)?;
        if total_msg_bytes > 8 * 1024 * 1024 {
            release_range(0, total);
        }
        return Ok(());
    };

    let thread_cap = plan.thread_cap;
    crate::planner::run_with_thread_cap(thread_cap, || {
        if plan.wave_rows >= total {
            prefetch_range(0, total);
            decode_wave(0, total)?;
            if total_msg_bytes > 8 * 1024 * 1024 || plan.has_scoped {
                release_range(0, total);
            }
            return Ok(());
        }

        let baseline_rss = crate::planner::probe_process_rss_bytes();
        let mut pos = 0usize;
        while pos < total {
            let take = plan.wave_rows.min(total - pos);
            prefetch_range(pos, pos + take);
            decode_wave(pos, pos + take)?;
            release_range(pos, pos + take);
            pos += take;
            if pos < total {
                adjust_next_decode_wave(&mut plan, baseline_rss, total - pos);
            }
        }
        Ok(())
    })
}

fn validate_managed_batch_len(
    n_targets: usize,
    stride: usize,
    out_len: usize,
) -> Result<usize, DecodeError> {
    let expected = n_targets
        .checked_mul(stride)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "batch decode output size overflow".to_string(),
        })?;
    if out_len < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out_len,
        });
    }
    Ok(expected)
}

/// Decode a batch of uniform-grid submessages in wavefronts and release consumed mmap pages.
pub fn decode_batch_f32_managed(
    file: &crate::header::GribFile,
    targets: &[(&SubmessageRef, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f32],
) -> Result<(), DecodeError> {
    let expected = validate_managed_batch_len(targets.len(), stride, out.len())?;
    let slice = &mut out[..expected];
    if targets.len() <= 1 || stride == 0 {
        return decode_batch_f32(file.as_bytes(), targets, stride, opts, slice);
    }
    let total_msg_bytes: usize = targets.iter().map(|&(sub, _)| sub.msg_len).sum();
    let data = file.as_bytes();
    let mut wave_fn = |start: usize, end: usize| {
        decode_batch_f32(
            data,
            &targets[start..end],
            stride,
            opts,
            &mut slice[start * stride..end * stride],
        )
    };
    let mut wave_subs = Vec::new();
    let mut release_fn = |start: usize, end: usize| {
        release_wave_pages(file, start, end, &|i| targets[i].0, &mut wave_subs);
    };
    run_decode_wavefronts(
        targets.len(),
        stride,
        std::mem::size_of::<f32>(),
        total_msg_bytes,
        &|_, _| {},
        &mut release_fn,
        &mut wave_fn,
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
    let expected = validate_managed_batch_len(targets.len(), stride, out.len())?;
    let slice = &mut out[..expected];
    if targets.len() <= 1 || stride == 0 {
        return decode_batch_f64(file.as_bytes(), targets, stride, opts, slice);
    }
    let total_msg_bytes: usize = targets.iter().map(|&(sub, _)| sub.msg_len).sum();
    let data = file.as_bytes();
    let mut wave_fn = |start: usize, end: usize| {
        decode_batch_f64(
            data,
            &targets[start..end],
            stride,
            opts,
            &mut slice[start * stride..end * stride],
        )
    };
    let mut wave_subs = Vec::new();
    let mut release_fn = |start: usize, end: usize| {
        release_wave_pages(file, start, end, &|i| targets[i].0, &mut wave_subs);
    };
    run_decode_wavefronts(
        targets.len(),
        stride,
        std::mem::size_of::<f64>(),
        total_msg_bytes,
        &|_, _| {},
        &mut release_fn,
        &mut wave_fn,
    )
}

fn run_batch_file_wavefronts(
    file: &crate::header::GribFile,
    indices: &[usize],
    grids: &[&GridInfo],
    stride: usize,
    elem_bytes: usize,
    out_len: usize,
    decode_wave: &mut (dyn FnMut(usize, usize) -> Result<(), DecodeError> + Send),
) -> Result<(), DecodeError> {
    if indices.len() != grids.len() {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "batch decode requires matching indices and grids lengths ({} != {})",
                indices.len(),
                grids.len()
            ),
        });
    }
    let _expected = validate_managed_batch_len(indices.len(), stride, out_len)?;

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
    if indices.len() == 1 {
        file.prefetch_submessage_indices(indices);
        return decode_wave(0, 1);
    }

    let total_msg_bytes: usize = indices.iter().map(|&idx| subs[idx].msg_len).sum();
    let mut wave_subs = Vec::new();
    let mut release_fn = |start: usize, end: usize| {
        release_wave_pages(file, start, end, &|i| &subs[indices[i]], &mut wave_subs);
    };
    run_decode_wavefronts(
        indices.len(),
        stride,
        elem_bytes,
        total_msg_bytes,
        &|start, end| file.prefetch_submessage_indices(&indices[start..end]),
        &mut release_fn,
        decode_wave,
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
    let out_len = out.len();
    let mut wave_fn = |start: usize, end: usize| {
        let w_idx = &indices[start..end];
        let w_grids = &grids[start..end];
        let w_out = &mut out[start * stride..end * stride];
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
    };
    run_batch_file_wavefronts(
        file,
        indices,
        grids,
        stride,
        std::mem::size_of::<f32>(),
        out_len,
        &mut wave_fn,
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
    let out_len = out.len();
    let mut wave_fn = |start: usize, end: usize| {
        let w_idx = &indices[start..end];
        let w_grids = &grids[start..end];
        let w_out = &mut out[start * stride..end * stride];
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
    };
    run_batch_file_wavefronts(
        file,
        indices,
        grids,
        stride,
        std::mem::size_of::<f64>(),
        out_len,
        &mut wave_fn,
    )
}

fn prefetch_files_wave(targets: &[(&crate::header::GribFile, usize, &GridInfo)]) {
    let mut by_file: HashMap<usize, (&crate::header::GribFile, Vec<usize>)> = HashMap::new();
    for &(file, msg_idx, _) in targets {
        let key = std::ptr::from_ref(file) as usize;
        by_file
            .entry(key)
            .or_insert_with(|| (file, Vec::new()))
            .1
            .push(msg_idx);
    }
    for (file, idxs) in by_file.values() {
        file.prefetch_submessage_indices(idxs);
    }
}

fn release_files_wave(targets: &[(&crate::header::GribFile, usize, &GridInfo)]) {
    let mut by_file: HashMap<usize, (&crate::header::GribFile, Vec<&SubmessageRef>)> =
        HashMap::new();
    for &(file, msg_idx, _) in targets {
        let key = std::ptr::from_ref(file) as usize;
        by_file
            .entry(key)
            .or_insert_with(|| (file, Vec::new()))
            .1
            .push(&file.submessages()[msg_idx]);
    }
    for (file, subs) in by_file.values() {
        file.release_submessage_pages(subs);
    }
}

fn run_batch_files_wavefronts(
    targets: &[(&crate::header::GribFile, usize, &GridInfo)],
    stride: usize,
    elem_bytes: usize,
    out_len: usize,
    decode_wave: &mut (dyn FnMut(usize, usize) -> Result<(), DecodeError> + Send),
) -> Result<(), DecodeError> {
    let _expected = validate_managed_batch_len(targets.len(), stride, out_len)?;

    for &(file, msg_idx, grid) in targets {
        let subs = file.submessages();
        if msg_idx >= subs.len() {
            return Err(DecodeError::InvalidData {
                msg: format!(
                    "submessage index {msg_idx} out of range (count={})",
                    subs.len()
                ),
            });
        }
        let count = decoded_value_count(file.submessage_bytes(msg_idx), &subs[msg_idx], grid);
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
    if targets.len() == 1 {
        targets[0].0.prefetch_submessage_indices(&[targets[0].1]);
        return decode_wave(0, 1);
    }

    let total_msg_bytes: usize = targets
        .iter()
        .map(|&(file, idx, _)| file.submessages()[idx].msg_len)
        .fold(0usize, usize::saturating_add);
    let mut release_fn = |start: usize, end: usize| {
        release_files_wave(&targets[start..end]);
    };
    run_decode_wavefronts(
        targets.len(),
        stride,
        elem_bytes,
        total_msg_bytes,
        &|start, end| prefetch_files_wave(&targets[start..end]),
        &mut release_fn,
        decode_wave,
    )
}

fn decode_batch_files_impl<T: Send + Sync>(
    targets: &[(&crate::header::GribFile, usize, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [T],
    wrap_out: fn(&mut [T]) -> OutputSlice<'_>,
) -> Result<(), DecodeError> {
    let out_len = out.len();
    let mut wave_fn = |start: usize, end: usize| {
        let w_targets = &targets[start..end];
        let w_out = &mut out[start * stride..end * stride];
        if w_targets.len() <= 1 {
            for (chunk, &(file, msg_idx, grid)) in
                w_out.chunks_exact_mut(stride).zip(w_targets.iter())
            {
                let mut os = wrap_out(chunk);
                decode_submessage(
                    file.submessage_bytes(msg_idx),
                    &file.submessages()[msg_idx],
                    grid,
                    opts,
                    &mut os,
                )?;
            }
            return Ok(());
        }
        w_out
            .par_chunks_exact_mut(stride)
            .zip(w_targets.par_iter())
            .try_for_each(|(chunk, &(file, msg_idx, grid))| {
                let mut os = wrap_out(chunk);
                decode_submessage(
                    file.submessage_bytes(msg_idx),
                    &file.submessages()[msg_idx],
                    grid,
                    opts,
                    &mut os,
                )
            })
    };
    run_batch_files_wavefronts(
        targets,
        stride,
        std::mem::size_of::<T>(),
        out_len,
        &mut wave_fn,
    )
}

/// Decode a batch of uniform-grid submessages across multiple [`crate::header::GribFile`]
/// handles in parallel wavefronts directly into one `f32` output buffer.
pub fn decode_batch_f32_files(
    targets: &[(&crate::header::GribFile, usize, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f32],
) -> Result<(), DecodeError> {
    decode_batch_files_impl(targets, stride, opts, out, |s| OutputSlice::F32(s))
}

/// Decode a batch of uniform-grid submessages across multiple [`crate::header::GribFile`]
/// handles in parallel wavefronts directly into one `f64` output buffer.
pub fn decode_batch_f64_files(
    targets: &[(&crate::header::GribFile, usize, &GridInfo)],
    stride: usize,
    opts: DecodeOptions,
    out: &mut [f64],
) -> Result<(), DecodeError> {
    decode_batch_files_impl(targets, stride, opts, out, |s| OutputSlice::F64(s))
}

/// Narrow 16-bit floating-point target format for direct DLPack tensor export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NarrowFloatKind {
    /// IEEE-754 binary16 (`float16`).
    F16,
    /// Brain floating point 16 (`bfloat16`).
    Bf16,
}

/// Convert an IEEE-754 binary32 (`f32`) to IEEE-754 binary16 (`u16`) using
/// round-to-nearest-even (matching NumPy `float16` / PyTorch `torch.float16`),
/// including subnormals, overflow to signed infinity, underflow to signed zero,
/// and NaN quietening.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased >= -14 {
        let h_exp = (unbiased + 15) as u32;
        let half_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        let carry = u32::from(rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) != 0));
        let h_bits = ((h_exp << 10) | half_mant) + carry;
        return sign | (h_bits as u16);
    }
    if unbiased >= -25 {
        let sig = mant | 0x0080_0000;
        let shift = (126 - exp) as u32;
        let sub = sig >> shift;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let carry = u32::from(rem > half || (rem == half && (sub & 1) != 0));
        return sign | ((sub + carry) as u16);
    }
    sign
}

#[inline]
fn f64_to_narrow_ieee_bits(
    value: f64,
    mant_bits: u32,
    exp_bias: i32,
    inf_bits: u16,
    qnan_bits: u16,
) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFFu64;
    let mant_shift = 52 - mant_bits;

    if exp == 0x7FF {
        if mant == 0 {
            return sign | inf_bits;
        }
        return sign | qnan_bits | ((mant >> mant_shift) as u16);
    }

    let unbiased = exp - 1023;
    if unbiased > exp_bias {
        return sign | inf_bits;
    }
    let min_normal = 1 - exp_bias;
    if unbiased >= min_normal {
        let out_exp = (unbiased + exp_bias) as u64;
        let out_mant = mant >> mant_shift;
        let rem = mant & ((1u64 << mant_shift) - 1);
        let half = 1u64 << (mant_shift - 1);
        let carry = u64::from(rem > half || (rem == half && (out_mant & 1) != 0));
        return sign | ((((out_exp << mant_bits) | out_mant) + carry) as u16);
    }
    let min_round_exp = min_normal - (mant_bits as i32) - 1;
    if unbiased >= min_round_exp {
        let sig = mant | (1u64 << 52);
        let shift = (1023 + min_normal + (mant_shift as i32) - exp) as u32;
        let sub = sig >> shift;
        let half = 1u64 << (shift - 1);
        let rem = sig & ((1u64 << shift) - 1);
        let carry = u64::from(rem > half || (rem == half && (sub & 1) != 0));
        return sign | ((sub + carry) as u16);
    }
    sign
}

/// Convert an IEEE-754 binary64 (`f64`) directly to IEEE-754 binary16 (`u16`)
/// using round-to-nearest-even without intermediate `f32` double-rounding.
#[inline]
pub fn f64_to_f16_bits(value: f64) -> u16 {
    f64_to_narrow_ieee_bits(value, 10, 15, 0x7C00, 0x7E00)
}

/// Convert an IEEE-754 binary32 (`f32`) to Brain Floating Point 16 (`bfloat16`, `u16`)
/// using round-to-nearest-even with NaN quietening (matching PyTorch `torch.bfloat16`).
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = ((bits >> 16) & 1) + 0x7FFF;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Convert an IEEE-754 binary64 (`f64`) directly to Brain Floating Point 16 (`bfloat16`, `u16`)
/// using round-to-nearest-even with NaN quietening and zero intermediate double-rounding.
#[inline]
pub fn f64_to_bf16_bits(value: f64) -> u16 {
    f64_to_narrow_ieee_bits(value, 7, 127, 0x7F80, 0x7FC0)
}

fn convert_f32_slice_to_narrow(src: &[f32], dst: &mut [u16], kind: NarrowFloatKind) {
    match kind {
        NarrowFloatKind::F16 => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = f32_to_f16_bits(v);
            }
        }
        NarrowFloatKind::Bf16 => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = f32_to_bf16_bits(v);
            }
        }
    }
}

fn convert_f64_slice_to_narrow(src: &[f64], dst: &mut [u16], kind: NarrowFloatKind) {
    match kind {
        NarrowFloatKind::F16 => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = f64_to_f16_bits(v);
            }
        }
        NarrowFloatKind::Bf16 => {
            for (d, &v) in dst.iter_mut().zip(src.iter()) {
                *d = f64_to_bf16_bits(v);
            }
        }
    }
}

fn decode_one_narrow_bytes(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    is_f64: bool,
    n_elems: usize,
    opts: DecodeOptions,
    kind: NarrowFloatKind,
    scratch_f32: &mut Vec<f32>,
    scratch_f64: &mut Vec<f64>,
    dst: &mut [u16],
) -> Result<(), DecodeError> {
    if is_f64 {
        if scratch_f64.len() != n_elems {
            scratch_f64.resize(n_elems, 0.0);
        }
        let mut os = OutputSlice::F64(scratch_f64);
        decode_submessage(data, sub, grid, opts, &mut os)?;
        convert_f64_slice_to_narrow(scratch_f64, dst, kind);
    } else {
        if scratch_f32.len() != n_elems {
            scratch_f32.resize(n_elems, 0.0);
        }
        let mut os = OutputSlice::F32(scratch_f32);
        decode_submessage(data, sub, grid, opts, &mut os)?;
        convert_f32_slice_to_narrow(scratch_f32, dst, kind);
    }
    Ok(())
}

/// Decode one submessage directly into `out` as `float16` or `bfloat16` raw `u16` bits.
pub fn decode_submessage_narrow_u16(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    opts: DecodeOptions,
    kind: NarrowFloatKind,
    use_f64: bool,
    out: &mut [u16],
) -> Result<(), DecodeError> {
    let expected = decoded_value_count(data, sub, grid);
    if out.len() < expected {
        return Err(DecodeError::BufferTooSmall {
            expected,
            actual: out.len(),
        });
    }
    let mut scratch_f32 = Vec::new();
    let mut scratch_f64 = Vec::new();
    decode_one_narrow_bytes(
        data,
        sub,
        grid,
        use_f64,
        expected,
        opts,
        kind,
        &mut scratch_f32,
        &mut scratch_f64,
        &mut out[..expected],
    )
}

/// Decode a batch of uniform-grid submessages from a [`crate::header::GribFile`] into
/// narrow 16-bit (`float16` or `bfloat16`) raw `u16` bits using per-worker reusable scratch
/// buffers to avoid materializing a full-batch `f32`/`f64` array.
pub fn decode_batch_narrow_u16_file(
    file: &crate::header::GribFile,
    indices: &[usize],
    grids: &[&GridInfo],
    use_f64_flags: &[bool],
    stride: usize,
    opts: DecodeOptions,
    kind: NarrowFloatKind,
    out: &mut [u16],
) -> Result<(), DecodeError> {
    if use_f64_flags.len() != indices.len() {
        return Err(DecodeError::InvalidData {
            msg: format!(
                "batch decode use_f64_flags length ({}) must match indices length ({})",
                use_f64_flags.len(),
                indices.len()
            ),
        });
    }
    let subs = file.submessages();
    let out_len = out.len();
    let mut wave_fn = |start: usize, end: usize| {
        let w_idx = &indices[start..end];
        let w_grids = &grids[start..end];
        let w_f64 = &use_f64_flags[start..end];
        let w_out = &mut out[start * stride..end * stride];
        if w_idx.len() <= 1 {
            let mut scratch_f32 = Vec::new();
            let mut scratch_f64 = Vec::new();
            for ((chunk, (&msg_idx, &grid)), &is_f64) in w_out
                .chunks_exact_mut(stride)
                .zip(w_idx.iter().zip(w_grids.iter()))
                .zip(w_f64.iter())
            {
                decode_one_narrow_bytes(
                    file.submessage_bytes(msg_idx),
                    &subs[msg_idx],
                    grid,
                    is_f64,
                    stride,
                    opts,
                    kind,
                    &mut scratch_f32,
                    &mut scratch_f64,
                    chunk,
                )?;
            }
            return Ok(());
        }
        w_out
            .par_chunks_exact_mut(stride)
            .zip(w_idx.par_iter().zip(w_grids.par_iter()))
            .zip(w_f64.par_iter())
            .try_for_each_init(
                || (Vec::<f32>::new(), Vec::<f64>::new()),
                |(scratch_f32, scratch_f64), ((chunk, (&msg_idx, &grid)), &is_f64)| {
                    decode_one_narrow_bytes(
                        file.submessage_bytes(msg_idx),
                        &subs[msg_idx],
                        grid,
                        is_f64,
                        stride,
                        opts,
                        kind,
                        scratch_f32,
                        scratch_f64,
                        chunk,
                    )
                },
            )
    };
    run_batch_file_wavefronts(
        file,
        indices,
        grids,
        stride,
        std::mem::size_of::<u16>(),
        out_len,
        &mut wave_fn,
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

    #[test]
    fn narrow_f16_and_bf16_bit_exact_rounding_and_specials() {
        // Signed zeros, +/-Inf, +/-1.0, max finite f16 (65504.0), overflow (65520.0 -> Inf).
        assert_eq!(f32_to_f16_bits(0.0f32), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0f32), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0f32), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0f32), 0xC000);
        assert_eq!(f32_to_f16_bits(65504.0f32), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65519.996f32), 0x7BFF); // rounds down to 65504
        assert_eq!(f32_to_f16_bits(65520.0f32), 0x7C00); // tie-to-even -> +Inf
        assert_eq!(f32_to_f16_bits(-65520.0f32), 0xFC00); // tie-to-even -> -Inf
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x7E00);
        // Signaling NaN (0x7F80_0001) must quieten to a NaN, never Inf.
        assert_eq!(f32_to_f16_bits(f32::from_bits(0x7F80_0001)), 0x7E00);

        // Subnormals and underflow boundary: smallest subnormal is 2^-24 (0x0001).
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f32_to_f16_bits(-min_sub), 0x8001);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000); // tie to even 0
        assert_eq!(
            f32_to_f16_bits(f32::from_bits(2.0f32.powi(-25).to_bits() + 1)),
            0x0001
        );
        // Largest subnormal -> smallest normal carry (2^-14 - 2^-25 ties to even -> 0x0400).
        let max_sub_tie = (1023.5f32) * 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(max_sub_tie), 0x0400);
        // Normal tie-to-even: 1.0 + 2^-11 ties to even (0x3C00), 1.0 + 3*2^-11 ties to even (0x3C02).
        assert_eq!(f32_to_f16_bits(1.0f32 + 2.0f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_f16_bits(1.0f32 + 3.0 * 2.0f32.powi(-11)), 0x3C02);

        // f64 -> f16 agrees with f32 -> f16 on all f32-representable values and avoids double-rounding.
        for v in [
            0.0f32,
            -0.0,
            1.0,
            -1.5,
            65504.0,
            65520.0,
            min_sub,
            2.0f32.powi(-25),
            max_sub_tie,
            1.0 + 2.0f32.powi(-11),
            1.0 + 3.0 * 2.0f32.powi(-11),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert_eq!(f64_to_f16_bits(f64::from(v)), f32_to_f16_bits(v));
        }

        // bfloat16 round-to-nearest-even + NaN quietening.
        assert_eq!(f32_to_bf16_bits(0.0f32), 0x0000);
        assert_eq!(f32_to_bf16_bits(-0.0f32), 0x8000);
        assert_eq!(f32_to_bf16_bits(1.0f32), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-2.0f32), 0xC000);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xFF80);
        assert_eq!(f32_to_bf16_bits(f32::NAN), 0x7FC0);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F80_0001)), 0x7FC0);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8000)), 0x3F80); // tie to even
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F81_8000)), 0x3F82); // tie to even
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3F80_8001)), 0x3F81); // strictly above half
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x7F7F_FFFF)), 0x7F80); // overflow -> +Inf
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8000)), 0x0000); // subnormal tie -> 0
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x0000_8001)), 0x0001); // subnormal round up
        for v in [
            0.0f32,
            -0.0,
            1.0,
            -3.25,
            f32::from_bits(0x3F80_8000),
            f32::from_bits(0x3F81_8000),
            f32::from_bits(0x0000_8001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert_eq!(f64_to_bf16_bits(f64::from(v)), f32_to_bf16_bits(v));
        }
    }

    #[test]
    fn decode_batch_files_decodes_multiple_files_f32_f64_and_alt_scan() {
        let reg = Registry::global();
        let gf1 = GribFile::from_bytes(make_ieee_f64_msg([1.0, 2.0, 3.0, 4.0]));
        let gf2 = GribFile::from_bytes(make_ieee_f64_msg([10.0, 20.0, 30.0, 40.0]));
        let mut msg3 = make_ieee_f64_msg([100.0, 200.0, 300.0, 400.0]);
        // Enable alternativeRowScanning (scanning_mode bit 4 = 0x10) in section 3 byte 71
        let s3_off = 16 + 21;
        msg3[s3_off + 71] = 0x10;
        let gf3 = GribFile::from_bytes(msg3);

        let m1 = gf1.resolve_all_meta(reg, false, false);
        let m2 = gf2.resolve_all_meta(reg, false, false);
        let m3 = gf3.resolve_all_meta(reg, false, false);

        let targets = vec![
            (&gf1, 0usize, &m1[0].grid),
            (&gf2, 0usize, &m2[0].grid),
            (&gf3, 0usize, &m3[0].grid),
            (&gf1, 0usize, &m1[0].grid),
        ];

        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan: true,
        };

        let mut out64 = vec![0.0_f64; 16];
        decode_batch_f64_files(&targets, 4, opts, &mut out64).unwrap();
        assert_eq!(
            out64,
            vec![
                1.0, 2.0, 3.0, 4.0, // gf1 (no alt scan)
                10.0, 20.0, 30.0, 40.0, // gf2 (no alt scan)
                100.0, 200.0, 400.0, 300.0, // gf3 (2x2 alt scan swaps row 1)
                1.0, 2.0, 3.0, 4.0, // gf1 repeated
            ]
        );

        let mut out32 = vec![0.0_f32; 16];
        decode_batch_f32_files(&targets, 4, opts, &mut out32).unwrap();
        assert_eq!(
            out32,
            vec![
                1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0, 100.0, 200.0, 400.0, 300.0, 1.0, 2.0,
                3.0, 4.0,
            ]
        );

        // Single target and empty targets
        let mut single32 = vec![0.0_f32; 4];
        decode_batch_f32_files(&targets[..1], 4, opts, &mut single32).unwrap();
        assert_eq!(single32, vec![1.0, 2.0, 3.0, 4.0]);

        let mut empty64 = Vec::<f64>::new();
        decode_batch_f64_files(&[], 4, opts, &mut empty64).unwrap();

        // Error validation: out of range submessage index
        let bad_idx = vec![(&gf1, 5usize, &m1[0].grid)];
        assert!(matches!(
            decode_batch_f32_files(&bad_idx, 4, opts, &mut single32),
            Err(DecodeError::InvalidData { .. })
        ));

        // Error validation: non-uniform stride
        assert!(matches!(
            decode_batch_f64_files(&targets, 8, opts, &mut vec![0.0; 32]),
            Err(DecodeError::InvalidData { .. })
        ));

        // Error validation: buffer too small
        assert!(matches!(
            decode_batch_f32_files(&targets, 4, opts, &mut vec![0.0; 8]),
            Err(DecodeError::BufferTooSmall {
                expected: 16,
                actual: 8
            })
        ));
    }
}
