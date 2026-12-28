//! Pure-Rust GRIB Edition 1 & Edition 2 encoders (`5.0` Simple, `5.2`/`5.3` Complex/SPD,
//! `5.4` IEEE Float, `5.41` PNG, `5.42` CCSDS/AEC, `5.50`/`5.51` Spectral, `5.61` Log,
//! `5.200` RLE, `5.50001`/`5.50002` SecondOrder)
//! with WMO sign-magnitude integers, automatic Section 6 NaN bitmaps, template cloning,
//! and Rayon-parallel batch encoding.

pub mod ccsds;
mod common;
pub mod complex;
pub mod extra_codecs;
pub mod grib1;
pub mod packing;
pub mod second_order;
pub mod sections;
pub mod template;
pub mod writer;

use std::io::Write;
use std::ops::Range;
use std::sync::mpsc;

use rayon::prelude::*;

pub use ccsds::{
    append_ccsds_sections_5_6_7, append_ccsds_sections_5_6_7_with_jump_info, encode_ccsds_aec,
    CCSDS_FLAG_DATA_3BYTE, CCSDS_FLAG_DATA_PREPROCESS, CCSDS_FLAG_DATA_SIGNED, CCSDS_FLAG_MSB,
    CCSDS_FLAG_PAD_RSI, CCSDS_FLAG_RESTRICTED, DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS,
    DEFAULT_CCSDS_RSI,
};
pub use complex::{append_complex_sections_5_6_7, append_complex_sections_5_6_7_with_jump_info};
pub use extra_codecs::{
    append_log_simple_sections_5_6_7, append_run_length_sections_5_6_7,
    append_spectral_complex_sections_5_6_7, append_spectral_ieee_sections_5_6_7,
    append_spectral_simple_sections_5_6_7,
};
pub use grib1::{
    bundle_grib2_messages, bundle_grib2_messages_slices, bundle_grib2_messages_to_writer,
    encode_grib1_from_template, encode_grib1_message, encode_grib1_message_with_packing,
    encode_ibm_f32, Grib1EncodeSpec, Grib1Packing, Grib1TemplateOverrides, Grib1TemplatePacking,
};

use packing::append_grib2_sections_5_6_7_full_with_options;
pub use packing::{
    append_bifourier_complex_sections_5_6_7, append_grib2_sections_5_6_7,
    append_grib2_sections_5_6_7_with_grid, append_grib2_sections_5_6_7_with_options,
    build_section6, encode_signed1, encode_signed2, encode_signed4, estimate_sections_5_6_7_len,
    pack_grib2_sections_5_6_7, quantize_mantissa_values, BitWriter, EncodeOptions, InputValues,
    PackingSpec, QuantizeConfig, QuantizeMode, QuantizedValues,
};
pub use second_order::append_second_order_sections_5_6_7;
pub use sections::{
    build_cross_section_section3, build_hovmoller_section3, build_section0, build_section1,
    build_section3, build_section4, build_time_section_section3, build_wave_period_range_section4,
    build_wave_spectra_section4, classify_grib2_type_of_level, encode_surface_level,
    reject_reserved_pdt, step_type_to_stat_proc, validate_extended_grid_for_encode,
    CrossSectionGrid, EnsembleSpec, Grib2EncodeSpec, Grib2LevelSurfaceKind, GridSpec,
    HovmollerGrid, SectionGridValidationConfig, StatisticalSpec, TimeSectionGrid,
    WaveBinEncodingConfig, WavePeriodRangeSpec, WaveSpectraLimits, WaveSpectraMode,
    WaveSpectraSpec,
};
pub use template::{
    encode_from_template, encode_from_template_with_full_options,
    encode_from_template_with_options, encode_from_template_with_options_and_jump_info,
    inspect_template_hints, is_supported_template_override_key, TemplateHints, TemplateOverrides,
    TemplatePacking, SUPPORTED_TEMPLATE_OVERRIDE_KEYS,
};
pub use writer::{
    CompressedWriter, CountingWriter, Grib1StreamJob, GribStreamWriter, OutputCompression,
    TemplateFile, TemplateSubmessageInfo,
};

use crate::error::EncodeError;

/// Default bounded output wavefront size (48 MiB) for pipelined GRIB2 writing.
pub const DEFAULT_WRITE_WAVEFRONT_BYTES: usize = 48 * 1024 * 1024;

/// Encode a single GRIB2 message from `values`, `spec`, and `packing`.
pub fn encode_grib2_message<'a>(
    values: impl Into<InputValues<'a>>,
    spec: &Grib2EncodeSpec,
    packing: PackingSpec,
) -> Result<Vec<u8>, EncodeError> {
    let (bytes, _) = encode_grib2_message_with_jump_info(values, spec, packing, false)?;
    Ok(bytes)
}

/// Encode a single GRIB2 message and optionally capture [`crate::decode::JumpInfo`]
/// (CCSDS RSI / Complex group offsets) in one pass with zero extra bitstream scan.
#[inline]
pub fn encode_grib2_message_with_jump_info<'a>(
    values: impl Into<InputValues<'a>>,
    spec: &Grib2EncodeSpec,
    packing: PackingSpec,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    encode_grib2_message_with_info_and_options_inner(
        values.into(),
        spec,
        packing,
        EncodeOptions::default(),
        capture_jump_info,
    )
}

/// Encode a single GRIB2 message with explicit [`EncodeOptions`] (such as pre-packing
/// `quantize_bits`) and optional [`crate::decode::JumpInfo`] capture.
#[inline]
pub fn encode_grib2_message_with_options<'a>(
    values: impl Into<InputValues<'a>>,
    spec: &Grib2EncodeSpec,
    packing: PackingSpec,
    options: EncodeOptions,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    encode_grib2_message_with_info_and_options_inner(
        values.into(),
        spec,
        packing,
        options,
        capture_jump_info,
    )
}

fn encode_grib2_message_with_info_and_options_inner(
    values: InputValues<'_>,
    spec: &Grib2EncodeSpec,
    packing: PackingSpec,
    options: EncodeOptions,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    let (expected_points, ni, nj) = if let Some(ref ext) = spec.extended_grid {
        ext.expected_points()?
    } else {
        spec.grid.expected_points()?
    };
    if values.len() != expected_points {
        return Err(EncodeError::GridSizeMismatch {
            expected: expected_points,
            actual: values.len(),
        });
    }

    let s1 = build_section1(spec);
    let s3 = build_section3(spec)?;
    let s4 = build_section4(spec)?;

    let cap = 16
        + s1.len()
        + s3.len()
        + s4.len()
        + estimate_sections_5_6_7_len(values.len(), packing)
        + 4;
    let mut out = Vec::with_capacity(cap);
    out.resize(16, 0);
    out.extend_from_slice(&s1);
    out.extend_from_slice(&s3);
    out.extend_from_slice(&s4);
    let spectral_trunc = match spec.grid {
        GridSpec::SphericalHarmonics { j, k, m } => Some((j, k, m)),
        _ => None,
    };
    let bifourier_trunc = if s3.len() >= 24 {
        let gdt = u16::from_be_bytes([s3[12], s3[13]]);
        if matches!(gdt, 61..=63) {
            let bif_i = u32::from_be_bytes([s3[15], s3[16], s3[17], s3[18]]);
            let bif_j = u32::from_be_bytes([s3[19], s3[20], s3[21], s3[22]]);
            Some((bif_i, bif_j, s3[23]))
        } else {
            None
        }
    } else {
        None
    };
    let (pl, j_points_are_consecutive) = if matches!(
        packing,
        PackingSpec::SecondOrder {
            boustrophedonic: true,
            ..
        }
    ) {
        let g = crate::grid::parse_grib2_grid(&s3, 0);
        (g.pl, g.j_points_are_consecutive)
    } else {
        (None, false)
    };
    let mut jump_info = None;
    append_grib2_sections_5_6_7_full_with_options(
        &mut out,
        values,
        packing,
        options,
        ni,
        nj,
        pl.as_deref(),
        j_points_are_consecutive,
        spectral_trunc,
        bifourier_trunc,
        capture_jump_info.then_some(&mut jump_info),
    )?;
    out.extend_from_slice(b"7777");

    let total_len = out.len() as u64;
    out[0..16].copy_from_slice(&build_section0(spec.discipline, total_len));
    if let Some(ref mut ji) = jump_info {
        ji.msg_len = total_len;
    }
    Ok((out, jump_info))
}

/// One encoding job for [`encode_grib2_batch`] and [`encode_and_write_grib2_wavefront`].
pub enum EncodeJob<'a> {
    FromSpec {
        values: InputValues<'a>,
        spec: &'a Grib2EncodeSpec,
        packing: PackingSpec,
    },
    FromSpecWithOptions {
        values: InputValues<'a>,
        spec: &'a Grib2EncodeSpec,
        packing: PackingSpec,
        options: EncodeOptions,
    },
    FromTemplate {
        template: &'a [u8],
        values: InputValues<'a>,
        packing: PackingSpec,
    },
    FromTemplateWithOptions {
        template: &'a [u8],
        values: InputValues<'a>,
        overrides: &'a TemplateOverrides,
        packing: TemplatePacking,
        sub_index: usize,
    },
    FromTemplateWithEncodeOptions {
        template: &'a [u8],
        values: InputValues<'a>,
        overrides: &'a TemplateOverrides,
        packing: TemplatePacking,
        sub_index: usize,
        options: EncodeOptions,
    },
}

/// Explicit configuration for [`EncodePool`] multi-message parallel batch encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodePoolConfig {
    /// Optional explicit worker thread count (`None` uses scoped planner budget / global pool).
    pub num_threads: Option<usize>,
    /// Bounded wavefront byte budget for streaming writes (`0` = unbounded single wavefront).
    pub wavefront_bytes: usize,
    /// Pool-wide fallback [`EncodeOptions`] applied to jobs that do not specify explicit options.
    pub default_options: EncodeOptions,
}

impl Default for EncodePoolConfig {
    fn default() -> Self {
        Self {
            num_threads: None,
            wavefront_bytes: DEFAULT_WRITE_WAVEFRONT_BYTES,
            default_options: EncodeOptions::default(),
        }
    }
}

impl EncodePoolConfig {
    /// Validate pool configuration explicitly (rejects `num_threads == Some(0)` without silent clamping).
    pub fn validate(&self) -> Result<(), EncodeError> {
        if let Some(0) = self.num_threads {
            return Err(EncodeError::InvalidParameter {
                msg: "EncodePoolConfig num_threads must be >= 1 when specified; refusing to silently clamp 0".to_string(),
            });
        }
        self.default_options.quantize.validate_bounds()
    }

    /// Resolve effective thread cap combining explicit `num_threads` with any active planner budget.
    pub fn effective_thread_cap(&self) -> Option<usize> {
        match (self.num_threads, crate::planner::scoped_thread_cap()) {
            (Some(n), Some(cap)) => Some(n.min(cap).max(1)),
            (Some(n), None) => Some(n.max(1)),
            (None, Some(cap)) => Some(cap.max(1)),
            (None, None) => None,
        }
    }
}

/// Parallel multi-message GRIB2 batch encode pool backed by Rayon and bounded wavefront streaming.
#[derive(Debug, Clone, Copy)]
pub struct EncodePool {
    config: EncodePoolConfig,
}

impl EncodePool {
    /// Create a validated [`EncodePool`].
    pub fn new(config: EncodePoolConfig) -> Result<Self, EncodeError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Pool configuration.
    #[inline]
    pub fn config(&self) -> EncodePoolConfig {
        self.config
    }

    /// Encode `jobs` in parallel into in-memory GRIB2 messages using the pool thread cap and
    /// fallback quantization options.
    pub fn encode_batch(&self, jobs: &[EncodeJob<'_>]) -> Result<Vec<Vec<u8>>, EncodeError> {
        self.encode_batch_inner(jobs, false)
            .map(|v| v.into_iter().map(|(b, _)| b).collect())
    }

    /// Encode `jobs` in parallel and capture [`crate::decode::JumpInfo`] per message using the
    /// pool thread cap and fallback quantization options.
    pub fn encode_batch_with_jump_info(
        &self,
        jobs: &[EncodeJob<'_>],
    ) -> Result<Vec<(Vec<u8>, Option<crate::decode::JumpInfo>)>, EncodeError> {
        self.encode_batch_inner(jobs, true)
    }

    fn encode_batch_inner(
        &self,
        jobs: &[EncodeJob<'_>],
        capture_jump_info: bool,
    ) -> Result<Vec<(Vec<u8>, Option<crate::decode::JumpInfo>)>, EncodeError> {
        let fallback = self.config.default_options;
        let run_one =
            |job: &EncodeJob<'_>| -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
                run_encode_job(job, fallback, capture_jump_info)
            };
        if jobs.len() <= 1 {
            jobs.iter().map(run_one).collect()
        } else {
            crate::planner::run_with_thread_cap(self.config.effective_thread_cap(), || {
                jobs.par_iter().map(run_one).collect()
            })
        }
    }

    /// Encode `jobs` in bounded parallel wavefronts and stream directly into `writer`.
    pub fn write_wavefront<W: Write + Send>(
        &self,
        jobs: &[EncodeJob<'_>],
        writer: &mut W,
        path_for_err: &str,
    ) -> Result<usize, EncodeError> {
        let fallback = self.config.default_options;
        crate::planner::run_with_thread_cap(self.config.effective_thread_cap(), || {
            write_wavefronts(
                jobs,
                self.config.wavefront_bytes,
                estimate_job_output_bytes,
                writer,
                path_for_err,
                |slice| {
                    let run_one = |job: &EncodeJob<'_>| -> Result<Vec<u8>, EncodeError> {
                        run_encode_job(job, fallback, false).map(|(b, _)| b)
                    };
                    if slice.len() <= 1 {
                        slice.iter().map(run_one).collect()
                    } else {
                        slice.par_iter().map(run_one).collect()
                    }
                },
            )
        })
    }
}

#[inline]
fn run_encode_job(
    job: &EncodeJob<'_>,
    fallback_options: EncodeOptions,
    capture_jump_info: bool,
) -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
    match job {
        EncodeJob::FromSpec {
            values,
            spec,
            packing,
        } => encode_grib2_message_with_options(
            *values,
            spec,
            *packing,
            fallback_options,
            capture_jump_info,
        ),
        EncodeJob::FromSpecWithOptions {
            values,
            spec,
            packing,
            options,
        } => {
            encode_grib2_message_with_options(*values, spec, *packing, *options, capture_jump_info)
        }
        EncodeJob::FromTemplate {
            template,
            values,
            packing,
        } => {
            if fallback_options.quantize.quantize_bits.is_none() && !capture_jump_info {
                let b = encode_from_template(template, *values, *packing)?;
                Ok((b, None))
            } else {
                encode_from_template_with_full_options(
                    template,
                    *values,
                    &TemplateOverrides::default(),
                    TemplatePacking::Explicit(*packing),
                    0,
                    fallback_options,
                    capture_jump_info,
                )
            }
        }
        EncodeJob::FromTemplateWithOptions {
            template,
            values,
            overrides,
            packing,
            sub_index,
        } => encode_from_template_with_full_options(
            template,
            *values,
            overrides,
            *packing,
            *sub_index,
            fallback_options,
            capture_jump_info,
        ),
        EncodeJob::FromTemplateWithEncodeOptions {
            template,
            values,
            overrides,
            packing,
            sub_index,
            options,
        } => encode_from_template_with_full_options(
            template,
            *values,
            overrides,
            *packing,
            *sub_index,
            *options,
            capture_jump_info,
        ),
    }
}

#[inline]
fn estimate_job_output_bytes(job: &EncodeJob<'_>) -> usize {
    match job {
        EncodeJob::FromSpec {
            values,
            spec,
            packing,
        }
        | EncodeJob::FromSpecWithOptions {
            values,
            spec,
            packing,
            ..
        } => {
            256 + spec.vertical_tail_len_bytes()
                + estimate_sections_5_6_7_len(values.len(), *packing)
        }
        EncodeJob::FromTemplate {
            template,
            values,
            packing,
        } => template.len().min(4096) + 256 + estimate_sections_5_6_7_len(values.len(), *packing),
        EncodeJob::FromTemplateWithOptions {
            template,
            values,
            packing,
            ..
        }
        | EncodeJob::FromTemplateWithEncodeOptions {
            template,
            values,
            packing,
            ..
        } => {
            let pack_est = match packing {
                TemplatePacking::Explicit(spec) => estimate_sections_5_6_7_len(values.len(), *spec),
                TemplatePacking::Inherit { bits_per_value, .. } => {
                    64 + (values.len() * bits_per_value.unwrap_or(16) as usize).div_ceil(8)
                }
            };
            template.len().min(4096) + 256 + pack_est
        }
    }
}

/// Encode multiple GRIB2 messages in parallel using Rayon.
pub fn encode_grib2_batch(jobs: &[EncodeJob<'_>]) -> Result<Vec<Vec<u8>>, EncodeError> {
    let run_one = |job: &EncodeJob<'_>| -> Result<Vec<u8>, EncodeError> {
        run_encode_job(job, EncodeOptions::default(), false).map(|(b, _)| b)
    };

    if jobs.len() <= 1 {
        jobs.iter().map(run_one).collect()
    } else {
        crate::planner::run_with_scoped_threads(|| jobs.par_iter().map(run_one).collect())
    }
}

/// One encoding job for [`encode_and_write_grib1_wavefront`].
pub struct Grib1EncodeJob<'a> {
    pub values: InputValues<'a>,
    pub spec: &'a Grib1EncodeSpec,
    pub bits_per_value: u8,
    pub decimal_scale_factor: i16,
}

#[inline]
fn estimate_grib1_job_output_bytes(job: &Grib1EncodeJob<'_>) -> usize {
    256 + (job.values.len() * job.bits_per_value as usize).div_ceil(8)
}

#[inline]
fn map_io_err(path_for_err: &str, source: std::io::Error) -> EncodeError {
    EncodeError::Io {
        path: path_for_err.to_string(),
        source,
    }
}

#[inline]
fn flush_writer<W: Write + ?Sized>(writer: &mut W, path_for_err: &str) -> Result<(), EncodeError> {
    writer
        .flush()
        .map_err(|source| map_io_err(path_for_err, source))
}

fn write_encoded_messages_tracked<W: Write + ?Sized>(
    writer: &mut W,
    msgs: &[Vec<u8>],
    path_for_err: &str,
    written: &mut usize,
    msgs_done: &mut usize,
) -> Result<(), EncodeError> {
    for msg in msgs {
        writer
            .write_all(msg)
            .map_err(|source| map_io_err(path_for_err, source))?;
        *written += msg.len();
        *msgs_done += 1;
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct DynamicWriteBudget {
    baseline_rss: u64,
    available_bytes: u64,
    budget_bytes: u128,
    num_workers: usize,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    max_wavefront_bytes: Option<usize>,
    target_wave_rows: Option<usize>,
    ratio_num: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct WriteWaveCursor {
    cur_wavefront_bytes: usize,
    dynamic: Option<DynamicWriteBudget>,
}

impl WriteWaveCursor {
    pub(crate) fn new<T, F>(wavefront_bytes: usize, jobs: &[T], est_fn: F) -> Self
    where
        F: Fn(&T) -> usize,
    {
        if wavefront_bytes > 0 {
            return Self {
                cur_wavefront_bytes: wavefront_bytes,
                dynamic: None,
            };
        }
        let sample_n = jobs.len().min(8);
        let avg_est = if sample_n > 0 {
            jobs[..sample_n].iter().map(est_fn).sum::<usize>() / sample_n
        } else {
            1
        };
        let scoped = crate::planner::current_scoped_budget();
        let (
            num_workers,
            max_threads,
            shared_mmap_bytes,
            extra_private_bytes,
            explicit_max_mem_bytes,
            scoped_wf,
            scoped_max_wf,
        ) = match &scoped {
            Some(b) => (
                b.num_workers,
                b.max_threads,
                b.shared_mmap_bytes,
                b.extra_private_bytes,
                b.max_mem_bytes,
                b.wavefront_bytes,
                b.max_wavefront_bytes,
            ),
            None => (None, None, 0, 0, None, None, None),
        };
        let max_wf_opt = scoped_wf.filter(|&w| w > 0).or(scoped_max_wf);
        let (initial_wf, baseline_rss, available_bytes, budget_bytes, eff_workers) =
            match crate::planner::plan_io_budget(
                jobs.len().max(1),
                avg_est.max(1),
                1,
                0,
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
                max_wf_opt,
                None,
            ) {
                Ok(plan) => {
                    let wf = scoped_wf
                        .filter(|&w| w > 0)
                        .unwrap_or(plan.wavefront_bytes)
                        .max(1);
                    (
                        wf,
                        plan.process_rss_bytes,
                        plan.available_bytes,
                        plan.budget_bytes,
                        plan.num_workers,
                    )
                }
                Err(_) => (
                    DEFAULT_WRITE_WAVEFRONT_BYTES,
                    crate::planner::probe_process_rss_bytes(),
                    512 * 1024 * 1024,
                    256 * 1024 * 1024,
                    1,
                ),
            };

        Self {
            cur_wavefront_bytes: initial_wf,
            dynamic: Some(DynamicWriteBudget {
                baseline_rss,
                available_bytes,
                budget_bytes,
                num_workers: eff_workers,
                shared_mmap_bytes,
                extra_private_bytes,
                max_wavefront_bytes: max_wf_opt,
                target_wave_rows: None,
                ratio_num: 1024,
            }),
        }
    }

    pub(crate) fn new_for_encode_jobs(wavefront_bytes: usize, jobs: &[EncodeJob<'_>]) -> Self {
        Self::new(wavefront_bytes, jobs, estimate_job_output_bytes)
    }

    pub(crate) fn next_grib2_range(
        &self,
        jobs: &[EncodeJob<'_>],
        pos: usize,
    ) -> (Range<usize>, usize) {
        self.next_range_with_est(jobs, pos, estimate_job_output_bytes)
    }

    pub(crate) fn next_range_with_est<T, F>(
        &self,
        jobs: &[T],
        pos: usize,
        est_fn: F,
    ) -> (Range<usize>, usize)
    where
        F: Fn(&T) -> usize,
    {
        if pos >= jobs.len() {
            return (pos..pos, 0);
        }
        let (ratio_num, row_cap) = match &self.dynamic {
            Some(dyn_b) => (dyn_b.ratio_num, dyn_b.target_wave_rows),
            None => (1024, None),
        };
        let mut acc_scaled = 0usize;
        let mut acc_raw = 0usize;
        let mut end = pos;
        while end < jobs.len() {
            if let Some(max_rows) = row_cap {
                if end > pos && (end - pos) >= max_rows {
                    break;
                }
            }
            let raw_est = est_fn(&jobs[end]);
            let scaled_est = if ratio_num == 1024 {
                raw_est
            } else {
                ((raw_est as u128 * ratio_num as u128) / 1024)
                    .max(1)
                    .min(usize::MAX as u128) as usize
            };
            if end > pos && acc_scaled.saturating_add(scaled_est) > self.cur_wavefront_bytes {
                break;
            }
            acc_scaled = acc_scaled.saturating_add(scaled_est);
            acc_raw = acc_raw.saturating_add(raw_est);
            end += 1;
        }
        (pos..end, acc_raw)
    }

    fn advance_with_rss(
        &mut self,
        wave_msgs: usize,
        est_wave_bytes: usize,
        actual_wave_bytes: usize,
        cur_rss_bytes: u64,
        remaining: usize,
    ) -> Option<String> {
        let dyn_b = self.dynamic.as_mut()?;
        let msgs = wave_msgs.max(1);
        let actual = actual_wave_bytes.max(1);
        let per_msg_bytes = (actual / msgs).max(1) as u64;
        if est_wave_bytes > 0 {
            let observed_ratio =
                ((actual as u128) * 1024 / (est_wave_bytes as u128)).clamp(64, 2048) as u64;
            dyn_b.ratio_num = (dyn_b.ratio_num + observed_ratio) / 2;
        }
        let adj = crate::planner::adjust_io_wavefront(
            msgs,
            self.cur_wavefront_bytes.max(1),
            per_msg_bytes,
            dyn_b.baseline_rss,
            cur_rss_bytes,
            dyn_b.available_bytes,
            dyn_b.budget_bytes,
            actual as u128,
            true,
            Some(remaining.max(1)),
            Some(dyn_b.num_workers),
            dyn_b.shared_mmap_bytes,
            dyn_b.extra_private_bytes,
            dyn_b.max_wavefront_bytes,
        )
        .ok()?;
        self.cur_wavefront_bytes = adj.next_wavefront_bytes.max(1);
        dyn_b.target_wave_rows = Some(adj.next_wave_rows.clamp(1, remaining.max(1)));
        Some(adj.action)
    }

    #[inline]
    pub(crate) fn advance(
        &mut self,
        wave_msgs: usize,
        est_wave_bytes: usize,
        actual_wave_bytes: usize,
        remaining: usize,
    ) {
        if self.dynamic.is_some() {
            let cur_rss = crate::planner::probe_process_rss_bytes();
            let _ = self.advance_with_rss(
                wave_msgs,
                est_wave_bytes,
                actual_wave_bytes,
                cur_rss,
                remaining,
            );
        }
    }
}

fn write_wavefronts_tracked<T: Sync, W: Write + Send, F, FEst>(
    jobs: &[T],
    wavefront_bytes: usize,
    est_fn: FEst,
    writer: &mut W,
    path_for_err: &str,
    encode_batch: F,
) -> (usize, usize, Result<(), EncodeError>)
where
    F: Fn(&[T]) -> Result<Vec<Vec<u8>>, EncodeError> + Sync,
    FEst: Fn(&T) -> usize + Sync,
{
    if jobs.is_empty() {
        let res = flush_writer(writer, path_for_err);
        return (0, 0, res);
    }

    let mut cursor = WriteWaveCursor::new(wavefront_bytes, jobs, &est_fn);
    let (first_range, first_est) = cursor.next_range_with_est(jobs, 0, &est_fn);
    let thread_cap = crate::planner::scoped_thread_cap();

    if first_range.end == jobs.len() {
        let encoded = match crate::planner::run_with_thread_cap(thread_cap, || encode_batch(jobs)) {
            Ok(v) => v,
            Err(e) => return (0, 0, Err(e)),
        };
        let mut written = 0usize;
        let mut msgs_done = 0usize;
        if let Err(err) = write_encoded_messages_tracked(
            writer,
            &encoded,
            path_for_err,
            &mut written,
            &mut msgs_done,
        ) {
            return (written, msgs_done, Err(err));
        }
        let res = flush_writer(writer, path_for_err);
        return (written, msgs_done, res);
    }

    crate::planner::run_with_thread_cap(thread_cap, || {
        std::thread::scope(|scope| {
            let (tx, rx) = mpsc::sync_channel::<Vec<Vec<u8>>>(1);
            let writer_handle = scope.spawn(move || -> (usize, usize, Result<(), EncodeError>) {
                let mut written = 0usize;
                let mut msgs_done = 0usize;
                while let Ok(msgs) = rx.recv() {
                    if let Err(err) = write_encoded_messages_tracked(
                        writer,
                        &msgs,
                        path_for_err,
                        &mut written,
                        &mut msgs_done,
                    ) {
                        return (written, msgs_done, Err(err));
                    }
                }
                let res = flush_writer(writer, path_for_err);
                (written, msgs_done, res)
            });

            let mut encode_res: Result<(), EncodeError> = Ok(());
            let mut pos = 0usize;
            while pos < jobs.len() {
                let (range, est_wave_bytes) = if pos == 0 {
                    (first_range.clone(), first_est)
                } else {
                    cursor.next_range_with_est(jobs, pos, &est_fn)
                };
                let wave_len = range.len();
                let end = range.end;
                match encode_batch(&jobs[range]) {
                    Ok(msgs) => {
                        let actual_bytes: usize = msgs.iter().map(Vec::len).sum();
                        if tx.send(msgs).is_err() {
                            break;
                        }
                        pos = end;
                        if pos < jobs.len() {
                            cursor.advance(
                                wave_len,
                                est_wave_bytes,
                                actual_bytes,
                                jobs.len() - pos,
                            );
                        }
                    }
                    Err(e) => {
                        encode_res = Err(e);
                        break;
                    }
                }
            }
            drop(tx);

            match writer_handle.join() {
                Ok((written, msgs_done, write_res)) => {
                    let res = encode_res.and(write_res);
                    (written, msgs_done, res)
                }
                Err(_) => (
                    0,
                    0,
                    Err(EncodeError::EncodingFailed {
                        msg: "wavefront writer thread panicked".to_string(),
                    }),
                ),
            }
        })
    })
}

fn write_wavefronts<T: Sync, W: Write + Send, F, FEst>(
    jobs: &[T],
    wavefront_bytes: usize,
    est_fn: FEst,
    writer: &mut W,
    path_for_err: &str,
    encode_batch: F,
) -> Result<usize, EncodeError>
where
    F: Fn(&[T]) -> Result<Vec<Vec<u8>>, EncodeError> + Sync,
    FEst: Fn(&T) -> usize + Sync,
{
    let (written, _, res) = write_wavefronts_tracked(
        jobs,
        wavefront_bytes,
        est_fn,
        writer,
        path_for_err,
        encode_batch,
    );
    res?;
    Ok(written)
}

pub(crate) fn encode_and_write_grib2_wavefront_tracked<W: Write + Send>(
    jobs: &[EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
) -> (usize, usize, Result<(), EncodeError>) {
    write_wavefronts_tracked(
        jobs,
        wavefront_bytes,
        estimate_job_output_bytes,
        writer,
        path_for_err,
        encode_grib2_batch,
    )
}

/// Encode `jobs` in bounded parallel wavefronts and stream directly into `writer`.
/// At most two wavefronts (~2x `wavefront_bytes`) stay live in memory at any point.
pub fn encode_and_write_grib2_wavefront<W: Write + Send>(
    jobs: &[EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
) -> Result<usize, EncodeError> {
    let (written, _, res) =
        encode_and_write_grib2_wavefront_tracked(jobs, writer, wavefront_bytes, path_for_err);
    res?;
    Ok(written)
}

pub(crate) fn encode_grib2_wave_with_jump_info(
    slice: &[EncodeJob<'_>],
) -> Result<Vec<(Vec<u8>, Option<crate::decode::JumpInfo>)>, EncodeError> {
    let run_one =
        |job: &EncodeJob<'_>| -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
            run_encode_job(job, EncodeOptions::default(), true)
        };
    if slice.len() <= 1 {
        slice.iter().map(run_one).collect()
    } else {
        crate::planner::run_with_scoped_threads(|| slice.par_iter().map(run_one).collect())
    }
}

/// Encode `jobs` in bounded parallel wavefronts, stream directly into `writer`, and invoke
/// `on_wave(wave_msg_count, writer)` on the caller thread after each flushed wavefront.
pub fn encode_and_write_grib2_wavefront_with_progress<W: Write>(
    jobs: &[EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
    on_wave: &mut dyn FnMut(usize, &W) -> Result<(), EncodeError>,
) -> Result<usize, EncodeError> {
    let thread_cap = crate::planner::scoped_thread_cap();
    let mut cursor = WriteWaveCursor::new_for_encode_jobs(wavefront_bytes, jobs);
    let mut written = 0usize;
    let mut pos = 0usize;
    while pos < jobs.len() {
        let (range, est_wave_bytes) = cursor.next_grib2_range(jobs, pos);
        let wave_len = range.len();
        let end = range.end;
        let slice = &jobs[range];
        let encoded =
            crate::planner::run_with_thread_cap(thread_cap, || encode_grib2_batch(slice))?;
        let mut wave_written = 0usize;
        let mut _wave_msgs = 0usize;
        write_encoded_messages_tracked(
            writer,
            &encoded,
            path_for_err,
            &mut wave_written,
            &mut _wave_msgs,
        )?;
        written += wave_written;
        flush_writer(writer, path_for_err)?;
        on_wave(wave_len, writer)?;
        pos = end;
        if pos < jobs.len() {
            cursor.advance(wave_len, est_wave_bytes, wave_written, jobs.len() - pos);
        }
    }
    Ok(written)
}

/// Encode `jobs` in bounded parallel wavefronts, stream directly into `writer`, and capture
/// [`crate::decode::JumpInfo`] records with exact file byte offsets in a single pass.
pub fn encode_and_write_grib2_wavefront_with_jump_info<W: Write + Send>(
    jobs: &[EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    base_offset: u64,
    path_for_err: &str,
) -> Result<(usize, Vec<crate::decode::JumpInfo>), EncodeError> {
    crate::planner::run_with_thread_cap(crate::planner::scoped_thread_cap(), || {
        let mut cursor = WriteWaveCursor::new_for_encode_jobs(wavefront_bytes, jobs);
        let mut jump_infos = Vec::new();
        let mut msg_idx = 0usize;
        let mut cur_offset = base_offset;
        let mut total_written = 0usize;
        let mut pos = 0usize;

        while pos < jobs.len() {
            let (range, est_wave_bytes) = cursor.next_grib2_range(jobs, pos);
            let wave_len = range.len();
            let end = range.end;
            let encoded = encode_grib2_wave_with_jump_info(&jobs[range])?;
            let mut wave_written = 0usize;
            for (msg, ji_opt) in encoded {
                writer
                    .write_all(&msg)
                    .map_err(|source| map_io_err(path_for_err, source))?;
                if let Some(mut ji) = ji_opt {
                    ji.msg_index = msg_idx;
                    ji.msg_offset = cur_offset;
                    ji.msg_len = msg.len() as u64;
                    jump_infos.push(ji);
                }
                let len = msg.len();
                cur_offset += len as u64;
                wave_written += len;
                total_written += len;
                msg_idx += 1;
            }
            pos = end;
            if pos < jobs.len() {
                cursor.advance(wave_len, est_wave_bytes, wave_written, jobs.len() - pos);
            }
        }
        flush_writer(writer, path_for_err)?;
        Ok((total_written, jump_infos))
    })
}

/// Encode GRIB1 `jobs` in bounded parallel wavefronts and stream directly into `writer`.
pub fn encode_and_write_grib1_wavefront<W: Write + Send>(
    jobs: &[Grib1EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
) -> Result<usize, EncodeError> {
    write_wavefronts(
        jobs,
        wavefront_bytes,
        estimate_grib1_job_output_bytes,
        writer,
        path_for_err,
        |slice| {
            let run_one = |j: &Grib1EncodeJob<'_>| {
                encode_grib1_message(j.values, j.spec, j.bits_per_value, j.decimal_scale_factor)
            };
            if slice.len() <= 1 {
                slice.iter().map(run_one).collect()
            } else {
                crate::planner::run_with_scoped_threads(|| slice.par_iter().map(run_one).collect())
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::{signed1_opt, signed2, signed4, BitReader, OutputSlice};
    use crate::decode::{decode_submessage, DecodeOptions};
    use crate::grid::{build_grid_coordinates, GridCoordinates};
    use crate::header::{extract_submessage_meta, GribFile};
    use gribx_registry::Registry;

    fn decode_single_f64(
        bytes: Vec<u8>,
    ) -> (crate::header::SubmessageMeta, Vec<f64>, GridCoordinates) {
        let gf = GribFile::from_bytes(bytes);
        assert_eq!(gf.submessages().len(), 1);
        let sub = &gf.submessages()[0];
        let meta = extract_submessage_meta(gf.as_bytes(), sub, Registry::global(), false, true);
        let mut out = vec![0.0_f64; meta.grid.number_of_points];
        let mut os = OutputSlice::F64(&mut out);
        decode_submessage(
            gf.as_bytes(),
            sub,
            &meta.grid,
            DecodeOptions::default(),
            &mut os,
        )
        .expect("decode_submessage failed");
        let coords = build_grid_coordinates(&meta.grid).expect("grid coords failed");
        (meta, out, coords)
    }

    #[test]
    fn sign_magnitude_and_bitwriter_roundtrip() {
        assert_eq!(signed1_opt(encode_signed1(0).unwrap()), Some(0));
        assert_eq!(signed1_opt(encode_signed1(-126).unwrap()), Some(-126));
        assert_eq!(signed1_opt(encode_signed1(42).unwrap()), Some(42));
        assert!(encode_signed1(-127).is_err());
        assert!(encode_signed1(-128).is_err());

        assert_eq!(signed2(&encode_signed2(-5).unwrap()), -5);
        assert_eq!(signed2(&encode_signed2(32767).unwrap()), 32767);
        assert!(encode_signed2(32768).is_err());

        assert_eq!(signed4(&encode_signed4(-42).unwrap()), -42);
        assert_eq!(signed4(&encode_signed4(-1_000_000).unwrap()), -1_000_000);

        let mut bw = BitWriter::new();
        bw.write_bits(0b101, 3);
        bw.write_bits(0b01100, 5);
        bw.write_bits(0xf00, 12);
        bw.write_bits(0xfcc, 12);
        bw.write_bits(0xabcdef, 24);
        let bytes = bw.finish();
        let mut br = BitReader::new(&bytes);
        assert_eq!(br.read_u64(3).unwrap(), 0b101);
        assert_eq!(br.read_u64(5).unwrap(), 0b01100);
        assert_eq!(br.read_u64(12).unwrap(), 0xf00);
        assert_eq!(br.read_u64(12).unwrap(), 0xfcc);
        assert_eq!(br.read_u64(24).unwrap(), 0xabcdef);
    }

    fn test_packing_matrix(
        simple_specs: &[PackingSpec],
        include_complex_order1: bool,
    ) -> Vec<PackingSpec> {
        let mut out = simple_specs.to_vec();
        out.extend([
            PackingSpec::Ieee { precision: 1 },
            PackingSpec::Ieee { precision: 2 },
            PackingSpec::Png {
                bits_per_value: 8,
                decimal_scale_factor: 0,
            },
            PackingSpec::Png {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            PackingSpec::Png {
                bits_per_value: 24,
                decimal_scale_factor: 0,
            },
            PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                rsi: DEFAULT_CCSDS_RSI,
                flags: DEFAULT_CCSDS_FLAGS,
            },
            PackingSpec::Complex {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 0,
            },
        ]);
        if include_complex_order1 {
            out.push(PackingSpec::Complex {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                spatial_diff_order: 1,
            });
        }
        out.push(PackingSpec::Complex {
            bits_per_value: 16,
            decimal_scale_factor: 0,
            spatial_diff_order: 2,
        });
        out
    }

    #[test]
    fn simple_ieee_png_and_nan_constant_roundtrip() {
        let mut spec = Grib2EncodeSpec::default();
        spec.parameter_category = 0;
        spec.parameter_number = 0;
        spec.type_of_first_fixed_surface = 100;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some(50_000);
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
            lat_first: 60.0,
            lat_last: 0.0,
            lon_first: -10.0,
            lon_last: 20.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let vals = vec![
            250.125,
            260.5,
            f64::NAN,
            280.75,
            290.0,
            300.25,
            273.15,
            f64::NAN,
            245.5,
            255.0,
            265.25,
            275.5,
        ];

        let packings = test_packing_matrix(
            &[
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
                PackingSpec::Simple {
                    bits_per_value: 12,
                    decimal_scale_factor: 2,
                },
                PackingSpec::Simple {
                    bits_per_value: 24,
                    decimal_scale_factor: 0,
                },
            ],
            true,
        );
        for packing in packings {
            let msg = encode_grib2_message(&vals, &spec, packing).unwrap();
            let (meta, dec, coords) = decode_single_f64(msg);
            assert_eq!(meta.resolved.short_name, "t");
            assert_eq!(meta.resolved.type_of_level, "isobaricInhPa");
            assert_eq!(meta.resolved.level, 500.0);
            if let GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            } = coords
            {
                assert_eq!(latitudes, vec![60.0, 30.0, 0.0]);
                assert_eq!(longitudes, vec![-10.0, 0.0, 10.0, 20.0]);
            } else {
                panic!("expected Regular1D");
            }

            let tol = match packing {
                PackingSpec::Ieee { precision: 2 } => 0.0,
                PackingSpec::Ieee { precision: 1 } => 1e-5,
                PackingSpec::Simple {
                    bits_per_value: 24, ..
                }
                | PackingSpec::Png {
                    bits_per_value: 24, ..
                }
                | PackingSpec::Ccsds {
                    bits_per_value: 24, ..
                }
                | PackingSpec::Complex {
                    bits_per_value: 24, ..
                } => 1e-4,
                PackingSpec::Simple {
                    bits_per_value: 16, ..
                }
                | PackingSpec::Png {
                    bits_per_value: 16, ..
                }
                | PackingSpec::Ccsds {
                    bits_per_value: 16, ..
                }
                | PackingSpec::Complex {
                    bits_per_value: 16, ..
                } => 1e-2,
                _ => 0.3,
            };
            for (i, (&orig, &got)) in vals.iter().zip(dec.iter()).enumerate() {
                if orig.is_nan() {
                    assert!(got.is_nan(), "point {i} expected NaN, got {got}");
                } else {
                    assert!(
                        (orig - got).abs() <= tol,
                        "packing={packing:?} idx={i} orig={orig} got={got} tol={tol}"
                    );
                }
            }
        }

        // Constant and all-NaN
        let const_vals = vec![273.15_f64; 12];
        for p in [
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            PackingSpec::Png {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        ] {
            let msg = encode_grib2_message(&const_vals, &spec, p).unwrap();
            let (_, dec, _) = decode_single_f64(msg);
            assert!(dec.iter().all(|&v| (v - 273.15_f32 as f64).abs() < 1e-6));
        }

        let nan_vals = vec![f64::NAN; 12];
        for p in [
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            PackingSpec::Ieee { precision: 2 },
            PackingSpec::Png {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        ] {
            let msg = encode_grib2_message(&nan_vals, &spec, p).unwrap();
            let (_, dec, _) = decode_single_f64(msg);
            assert!(dec.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn grids_pdt_pv_template_and_batch_roundtrip() {
        // Regular Gaussian + PDT 4.1 ensemble + pv + S->N / E->W scan flags
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularGg {
            ni: 8,
            nj: 4,
            n: 2,
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            di: None,
            i_scans_negatively: false,
            j_scans_positively: true,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: 3,
            perturbation_number: 7,
            number_of_forecasts_in_ensemble: 50,
        });
        spec.pv = vec![0.0, 1000.0, 0.5, 0.25];
        spec.type_of_first_fixed_surface = 105;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some(10);

        let vals: Vec<f64> = (0..32).map(|i| 200.0 + i as f64 * 0.5).collect();
        let msg = encode_grib2_message(&vals, &spec, PackingSpec::Ieee { precision: 2 }).unwrap();
        let (meta, dec, coords) = decode_single_f64(msg.clone());
        assert_eq!(meta.grid.grid_type, "regular_gg");
        assert!(meta.grid.j_scans_positively);
        assert_eq!(meta.number, Some(7));
        assert_eq!(meta.total_number, Some(50));
        assert_eq!(meta.resolved.type_of_level, "hybrid");
        assert_eq!(meta.resolved.level, 10.0);
        assert_eq!(meta.pv.as_deref(), Some(&[0.0, 1000.0, 0.5, 0.25][..]));
        assert_eq!(dec, vals);
        if let GridCoordinates::Regular1D { latitudes, .. } = coords {
            assert!(latitudes[0] < latitudes[3], "expected S->N order");
        } else {
            panic!("expected Regular1D");
        }

        // Template cloning
        let vals2: Vec<f64> = (0..32).map(|i| 300.0 - i as f64).collect();
        let cloned = encode_from_template(
            &msg,
            &vals2,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let (meta2, dec2, _) = decode_single_f64(cloned);
        assert_eq!(meta2.number, Some(7));
        for (a, b) in vals2.iter().zip(dec2.iter()) {
            assert!((a - b).abs() < 1e-3);
        }

        // Reduced Gaussian + PDT 4.8 accum
        let mut rgg = Grib2EncodeSpec::default();
        rgg.discipline = 0;
        rgg.parameter_category = 1;
        rgg.parameter_number = 52;
        rgg.grid = GridSpec::ReducedGg {
            n: 2,
            pl: vec![4, 8, 8, 4],
            lat_first: None,
            lat_last: None,
            lon_first: 0.0,
            lon_last: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        rgg.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: 1,
            end_step: 6,
            type_of_time_increment: 2,
        });
        let rgg_vals: Vec<f64> = (0..24).map(|i| i as f64 * 0.001).collect();
        let rgg_msg =
            encode_grib2_message(&rgg_vals, &rgg, PackingSpec::Ieee { precision: 2 }).unwrap();
        let (rgg_meta, rgg_dec, rgg_coords) = decode_single_f64(rgg_msg);
        assert_eq!(rgg_meta.grid.grid_type, "reduced_gg");
        assert_eq!(rgg_meta.resolved.short_name, "tp");
        assert_eq!(rgg_meta.resolved.step_type, "accum");
        assert_eq!(
            rgg_meta.resolved.end_step,
            gribx_registry::StepValue::Int(6)
        );
        assert_eq!(rgg_dec, rgg_vals);
        assert!(matches!(rgg_coords, GridCoordinates::Reduced1D { .. }));

        // Projections: rotated_ll, mercator, polar_stereographic, lambert, sh
        let proj_specs = vec![
            (
                GridSpec::RotatedLl {
                    ni: 3,
                    nj: 2,
                    lat_first: 10.0,
                    lat_last: 0.0,
                    lon_first: 0.0,
                    lon_last: 10.0,
                    di: None,
                    dj: None,
                    lat_south_pole: -30.0,
                    lon_south_pole: 10.0,
                    angle_of_rotation: 0.0,
                    i_scans_negatively: false,
                    j_scans_positively: false,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                "rotated_ll",
            ),
            (
                GridSpec::Mercator {
                    ni: 3,
                    nj: 2,
                    lat_first: -10.0,
                    lon_first: 0.0,
                    lat_last: 10.0,
                    lon_last: 20.0,
                    lad: 0.0,
                    orientation_of_grid: 0.0,
                    dx_metres: 10000.0,
                    dy_metres: 10000.0,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                "mercator",
            ),
            (
                GridSpec::PolarStereographic {
                    nx: 3,
                    ny: 2,
                    lat_first: 60.0,
                    lon_first: 0.0,
                    lad: 60.0,
                    lov: 0.0,
                    dx_metres: 10000.0,
                    dy_metres: 10000.0,
                    south_pole_on_plane: false,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                "polar_stereographic",
            ),
            (
                GridSpec::Lambert {
                    nx: 3,
                    ny: 2,
                    lat_first: 30.0,
                    lon_first: 260.0,
                    lad: 45.0,
                    lov: 265.0,
                    dx_metres: 10000.0,
                    dy_metres: 10000.0,
                    latin1: 30.0,
                    latin2: 60.0,
                    lat_south_pole: -90.0,
                    lon_south_pole: 0.0,
                    south_pole_on_plane: false,
                    i_scans_negatively: false,
                    j_scans_positively: true,
                    j_points_are_consecutive: false,
                    alternative_row_scanning: false,
                    uv_relative_to_grid: false,
                },
                "lambert",
            ),
        ];
        let pvals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut batch_specs = Vec::new();
        for (grid, _) in &proj_specs {
            let mut ps = Grib2EncodeSpec::default();
            ps.grid = grid.clone();
            batch_specs.push(ps);
        }
        let jobs: Vec<EncodeJob<'_>> = batch_specs
            .iter()
            .map(|s| EncodeJob::FromSpec {
                values: (&pvals).into(),
                spec: s,
                packing: PackingSpec::Ieee { precision: 2 },
            })
            .collect();
        let encoded_batch = encode_grib2_batch(&jobs).unwrap();
        for (bytes, (_, expected_gt)) in encoded_batch.into_iter().zip(proj_specs.iter()) {
            let (m, d, _) = decode_single_f64(bytes);
            assert_eq!(&m.grid.grid_type, expected_gt);
            assert_eq!(d, pvals);
        }

        // Spherical harmonics (T2 -> 3*4 = 12 coeffs)
        let mut sh_spec = Grib2EncodeSpec::default();
        sh_spec.grid = GridSpec::SphericalHarmonics { j: 2, k: 2, m: 2 };
        let sh_vals: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let sh_msg =
            encode_grib2_message(&sh_vals, &sh_spec, PackingSpec::Ieee { precision: 1 }).unwrap();
        let (sh_meta, sh_dec, sh_coords) = decode_single_f64(sh_msg);
        assert_eq!(sh_meta.grid.grid_type, "sh");
        assert!(matches!(
            sh_coords,
            GridCoordinates::Spectral { j: 2, k: 2, m: 2 }
        ));
        assert_eq!(sh_dec, sh_vals);
    }

    #[test]
    fn f32_zero_copy_and_wavefront_parity() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 8,
            nj: 4,
            lat_first: 45.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 35.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let f32_dense: Vec<f32> = (0..32).map(|i| 250.25_f32 + i as f32 * 0.375).collect();
        let f64_dense: Vec<f64> = f32_dense.iter().map(|&v| v as f64).collect();
        let mut f32_nan = f32_dense.clone();
        f32_nan[5] = f32::NAN;
        f32_nan[19] = f32::NAN;
        let f64_nan: Vec<f64> = f32_nan.iter().map(|&v| v as f64).collect();

        let packings = test_packing_matrix(
            &[
                PackingSpec::Simple {
                    bits_per_value: 8,
                    decimal_scale_factor: 0,
                },
                PackingSpec::Simple {
                    bits_per_value: 12,
                    decimal_scale_factor: 1,
                },
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
                PackingSpec::Simple {
                    bits_per_value: 24,
                    decimal_scale_factor: 2,
                },
            ],
            false,
        );
        for packing in packings {
            let msg32 = encode_grib2_message(&f32_dense, &spec, packing).unwrap();
            let msg64 = encode_grib2_message(&f64_dense, &spec, packing).unwrap();
            assert_eq!(
                msg32, msg64,
                "dense f32 vs f64 encoding mismatch for {packing:?}"
            );

            let msg32_nan = encode_grib2_message(&f32_nan, &spec, packing).unwrap();
            let msg64_nan = encode_grib2_message(&f64_nan, &spec, packing).unwrap();
            assert_eq!(
                msg32_nan, msg64_nan,
                "NaN f32 vs f64 encoding mismatch for {packing:?}"
            );
        }

        // Verify wavefront streaming (tiny wavefront_bytes=128 forces multiple overlapped waves)
        let mut specs = Vec::new();
        for lvl in 0..9 {
            let mut s = spec.clone();
            s.scaled_value_of_first_fixed_surface = Some((lvl + 1) * 100);
            specs.push(s);
        }
        let jobs: Vec<EncodeJob<'_>> = specs
            .iter()
            .enumerate()
            .map(|(i, s)| EncodeJob::FromSpec {
                values: if i % 2 == 0 {
                    (&f32_dense).into()
                } else {
                    (&f64_nan).into()
                },
                spec: s,
                packing: PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            })
            .collect();

        let batch = encode_grib2_batch(&jobs).unwrap();
        let expected: Vec<u8> = batch.into_iter().flatten().collect();

        let mut streamed = Vec::new();
        let written = encode_and_write_grib2_wavefront(&jobs, &mut streamed, 128, "mem").unwrap();
        assert_eq!(written, expected.len());
        assert_eq!(streamed, expected);
    }

    #[test]
    fn dynamic_write_wave_cursor_coalesce_shrink_and_explicit_preservation() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 8,
            nj: 4,
            lat_first: 45.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 35.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals: Vec<f64> = (0..32).map(|i| 250.0 + i as f64 * 0.25).collect();
        let jobs: Vec<EncodeJob<'_>> = (0..8)
            .map(|_| EncodeJob::FromSpec {
                values: (&vals).into(),
                spec: &spec,
                packing: PackingSpec::Ccsds {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                    rsi: DEFAULT_CCSDS_RSI,
                    flags: DEFAULT_CCSDS_FLAGS,
                },
            })
            .collect();

        // Explicit wavefront_bytes > 0 preserves exact deterministic ranges (no dynamic adjustment)
        let mut explicit_cursor = WriteWaveCursor::new_for_encode_jobs(64, &jobs);
        let (r0, est0) = explicit_cursor.next_grib2_range(&jobs, 0);
        assert_eq!(r0, 0..1);
        assert!(explicit_cursor
            .advance_with_rss(r0.len(), est0, 16, 1024, 7)
            .is_none());
        let (r1, _) = explicit_cursor.next_grib2_range(&jobs, 1);
        assert_eq!(r1, 1..2);

        // Auto-planned cursor (wavefront_bytes == 0) dynamically coalesces under low RSS and shrinks under pressure
        let mut dyn_cursor = WriteWaveCursor {
            cur_wavefront_bytes: 512,
            dynamic: Some(DynamicWriteBudget {
                baseline_rss: 64 * 1024 * 1024,
                available_bytes: 512 * 1024 * 1024,
                budget_bytes: 16 * 1024 * 1024,
                num_workers: 1,
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                max_wavefront_bytes: Some(8 * 1024 * 1024),
                target_wave_rows: None,
                ratio_num: 1024,
            }),
        };
        let act_coalesce = dyn_cursor
            .advance_with_rss(2, 1024, 256, 64 * 1024 * 1024, 6)
            .unwrap();
        assert_eq!(act_coalesce, "coalesce");
        assert_eq!(dyn_cursor.cur_wavefront_bytes, 1024);
        assert_eq!(
            dyn_cursor.dynamic.as_ref().unwrap().target_wave_rows,
            Some(4)
        );

        let act_shrink = dyn_cursor
            .advance_with_rss(4, 1024, 1024, 64 * 1024 * 1024 + 16 * 1024 * 1024, 4)
            .unwrap();
        assert_eq!(act_shrink, "shrink");
        assert_eq!(dyn_cursor.cur_wavefront_bytes, 512);
        assert_eq!(
            dyn_cursor.dynamic.as_ref().unwrap().target_wave_rows,
            Some(2)
        );
    }

    #[test]
    fn write_wavefronts_auto_and_explicit_parity_with_scoped_thread_cap() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 8,
            nj: 4,
            lat_first: 45.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 35.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals: Vec<f64> = (0..32).map(|i| 250.0 + i as f64 * 0.25).collect();
        let jobs: Vec<EncodeJob<'_>> = (0..6)
            .map(|_| EncodeJob::FromSpec {
                values: (&vals).into(),
                spec: &spec,
                packing: PackingSpec::Ccsds {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                    block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                    rsi: DEFAULT_CCSDS_RSI,
                    flags: DEFAULT_CCSDS_FLAGS,
                },
            })
            .collect();

        let expected: Vec<u8> = encode_grib2_batch(&jobs)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();

        // Explicit wf=64 forces deterministic 6 waves under thread cap
        let _guard =
            crate::planner::ScopedBudgetGuard::push(crate::planner::ActiveResourceBudget {
                max_mem_bytes: Some(256 * 1024),
                num_workers: Some(1),
                max_threads: Some(1),
                wavefront_bytes: Some(128),
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                low_ram_ceiling_bytes: None,
                max_wavefront_bytes: Some(512),
            });

        let mut explicit_waves = 0usize;
        let mut buf_exp = Vec::new();
        let written_exp = encode_and_write_grib2_wavefront_with_progress(
            &jobs,
            &mut buf_exp,
            64,
            "mem",
            &mut |_, _| {
                explicit_waves += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(explicit_waves, 6);
        assert_eq!(written_exp, expected.len());
        assert_eq!(buf_exp, expected);

        // Auto-planned wf=0 uses dynamic cursor + scoped thread cap
        let mut buf_auto = Vec::new();
        let written_auto =
            encode_and_write_grib2_wavefront(&jobs, &mut buf_auto, 0, "mem").unwrap();
        assert_eq!(written_auto, expected.len());
        assert_eq!(buf_auto, expected);

        let mut buf_ji = Vec::new();
        let (written_ji, jis) =
            encode_and_write_grib2_wavefront_with_jump_info(&jobs, &mut buf_ji, 0, 0, "mem")
                .unwrap();
        assert_eq!(written_ji, expected.len());
        assert_eq!(buf_ji, expected);
        assert_eq!(jis.len(), 6);
        assert_eq!(jis[0].msg_offset, 0);
        assert_eq!(jis[1].msg_offset, jis[0].msg_len);

        // GRIB1 multi-wave parity under wf=0 and explicit wf=64
        let mut g1_spec = Grib1EncodeSpec::default();
        g1_spec.indicator_of_parameter = 11;
        g1_spec.grid = spec.grid.clone();
        let g1_jobs: Vec<Grib1EncodeJob<'_>> = (0..4)
            .map(|_| Grib1EncodeJob {
                values: (&vals).into(),
                spec: &g1_spec,
                bits_per_value: 16,
                decimal_scale_factor: 0,
            })
            .collect();
        let g1_single = encode_grib1_message((&vals).into(), &g1_spec, 16, 0).unwrap();
        let g1_expected: Vec<u8> = std::iter::repeat_n(g1_single, 4).flatten().collect();

        let mut g1_auto = Vec::new();
        let g1_w0 = encode_and_write_grib1_wavefront(&g1_jobs, &mut g1_auto, 0, "mem").unwrap();
        assert_eq!(g1_w0, g1_expected.len());
        assert_eq!(g1_auto, g1_expected);

        let mut g1_exp = Vec::new();
        let g1_w64 = encode_and_write_grib1_wavefront(&g1_jobs, &mut g1_exp, 64, "mem").unwrap();
        assert_eq!(g1_w64, g1_expected.len());
        assert_eq!(g1_exp, g1_expected);
    }

    #[test]
    fn quantize_and_encode_pool_roundtrip_and_lossless_bypass() {
        let spec = Grib2EncodeSpec {
            parameter_category: 10,
            parameter_number: 0,
            wave_spectra: Some(
                WaveSpectraSpec::from_float_bins(
                    1,
                    &[0.0, 90.0],
                    1,
                    &[0.05, 0.10],
                    None,
                    WaveBinEncodingConfig::default(),
                    &WaveSpectraLimits::default(),
                )
                .unwrap(),
            ),
            grid: GridSpec::RegularLl {
                ni: 4,
                nj: 4,
                lat_first: 0.0,
                lat_last: 3.0,
                lon_first: 0.0,
                lon_last: 3.0,
                di: Some(1.0),
                dj: Some(1.0),
                i_scans_negatively: false,
                j_scans_positively: true,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };
        let vals_f32: Vec<f32> = (0..16).map(|i| 1.25_f32 + (i as f32) * 0.137_f32).collect();
        let mut raw_bytes_with_nan = vals_f32.clone();
        raw_bytes_with_nan[5] = f32::NAN;

        // Lossless bypass (quantize_bits = None) matches legacy encoder byte-for-byte
        let (legacy, _) = encode_grib2_message_with_jump_info(
            InputValues::F32(&raw_bytes_with_nan),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 24,
                decimal_scale_factor: 0,
            },
            false,
        )
        .unwrap();
        let (bypass, _) = encode_grib2_message_with_options(
            InputValues::F32(&raw_bytes_with_nan),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 24,
                decimal_scale_factor: 0,
            },
            EncodeOptions::default(),
            false,
        )
        .unwrap();
        assert_eq!(legacy, bypass);

        // Quantize enabled preserves NaN, reference value, and bounded error
        let q_opts = EncodeOptions {
            quantize: QuantizeConfig {
                quantize_bits: Some(12),
                mode: QuantizeMode::RoundNearestEven,
                ..QuantizeConfig::default()
            },
        };
        let (q_bytes, _) = encode_grib2_message_with_options(
            InputValues::F32(&raw_bytes_with_nan),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 24,
                decimal_scale_factor: 0,
            },
            q_opts,
            false,
        )
        .unwrap();
        let (_, out, _) = decode_single_f64(q_bytes);
        assert!(
            out[5].is_nan(),
            "NaN bitmap must be preserved across quantization"
        );
        for (i, (&orig, &got)) in raw_bytes_with_nan.iter().zip(out.iter()).enumerate() {
            if i == 5 {
                continue;
            }
            assert!(
                (f64::from(orig) - got).abs() <= f64::from(orig.abs()) * (2.0_f64.powi(-12)) + 1e-4
            );
        }

        // EncodePool with num_threads=2 matches sequential encode byte-for-byte
        let pool_bad = EncodePool::new(EncodePoolConfig {
            num_threads: Some(0),
            wavefront_bytes: DEFAULT_WRITE_WAVEFRONT_BYTES,
            default_options: EncodeOptions::default(),
        });
        assert!(pool_bad.is_err());

        let specs: Vec<Grib2EncodeSpec> = (0..4)
            .map(|k| Grib2EncodeSpec {
                forecast_time: k * 6,
                ..spec.clone()
            })
            .collect();
        let jobs: Vec<EncodeJob<'_>> = specs
            .iter()
            .map(|s| EncodeJob::FromSpecWithOptions {
                values: InputValues::F32(&vals_f32),
                spec: s,
                packing: PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
                options: q_opts,
            })
            .collect();
        let pool = EncodePool::new(EncodePoolConfig {
            num_threads: Some(2),
            wavefront_bytes: 128,
            default_options: EncodeOptions::default(),
        })
        .unwrap();
        let par_msgs = pool.encode_batch(&jobs).unwrap();
        let pool_ser = EncodePool::new(EncodePoolConfig {
            num_threads: Some(1),
            wavefront_bytes: 128,
            default_options: EncodeOptions::default(),
        })
        .unwrap();
        let ser_msgs = pool_ser.encode_batch(&jobs).unwrap();
        assert_eq!(par_msgs.len(), 4);
        for (a, b) in par_msgs.iter().zip(ser_msgs.iter()) {
            assert_eq!(a, b);
        }
    }
}
