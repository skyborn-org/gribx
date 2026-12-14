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

use packing::append_grib2_sections_5_6_7_full_with_jump_info;
pub use packing::{
    append_bifourier_complex_sections_5_6_7, append_grib2_sections_5_6_7,
    append_grib2_sections_5_6_7_with_grid, build_section6, encode_signed1, encode_signed2,
    encode_signed4, estimate_sections_5_6_7_len, pack_grib2_sections_5_6_7, BitWriter, InputValues,
    PackingSpec,
};
pub use second_order::append_second_order_sections_5_6_7;
pub use sections::{
    build_section0, build_section1, build_section3, build_section4, encode_surface_level,
    step_type_to_stat_proc, EnsembleSpec, Grib2EncodeSpec, GridSpec, StatisticalSpec,
};
pub use template::{
    encode_from_template, encode_from_template_with_options,
    encode_from_template_with_options_and_jump_info, inspect_template_hints,
    is_supported_template_override_key, TemplateHints, TemplateOverrides, TemplatePacking,
    SUPPORTED_TEMPLATE_OVERRIDE_KEYS,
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
    encode_grib2_message_with_jump_info_inner(values.into(), spec, packing, capture_jump_info)
}

fn encode_grib2_message_with_jump_info_inner(
    values: InputValues<'_>,
    spec: &Grib2EncodeSpec,
    packing: PackingSpec,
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
    append_grib2_sections_5_6_7_full_with_jump_info(
        &mut out,
        values,
        packing,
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
}

#[inline]
fn estimate_job_output_bytes(job: &EncodeJob<'_>) -> usize {
    match job {
        EncodeJob::FromSpec {
            values,
            spec,
            packing,
        } => 256 + spec.pv.len() * 4 + estimate_sections_5_6_7_len(values.len(), *packing),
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
        match job {
            EncodeJob::FromSpec {
                values,
                spec,
                packing,
            } => encode_grib2_message(*values, spec, *packing),
            EncodeJob::FromTemplate {
                template,
                values,
                packing,
            } => encode_from_template(template, *values, *packing),
            EncodeJob::FromTemplateWithOptions {
                template,
                values,
                overrides,
                packing,
                sub_index,
            } => encode_from_template_with_options(
                template, *values, overrides, *packing, *sub_index,
            ),
        }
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

fn plan_wavefront_ranges_by<T, F>(
    jobs: &[T],
    wavefront_bytes: usize,
    est_fn: F,
) -> Vec<Range<usize>>
where
    F: Fn(&T) -> usize,
{
    if jobs.is_empty() {
        return Vec::new();
    }
    let limit = crate::planner::effective_write_wavefront_bytes(wavefront_bytes);
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, job) in jobs.iter().enumerate() {
        let est = est_fn(job);
        if i > start && acc.saturating_add(est) > limit {
            ranges.push(start..i);
            start = i;
            acc = est;
        } else {
            acc = acc.saturating_add(est);
        }
    }
    ranges.push(start..jobs.len());
    ranges
}

fn write_wavefronts_tracked<T: Sync, W: Write + Send, F>(
    jobs: &[T],
    waves: Vec<Range<usize>>,
    writer: &mut W,
    path_for_err: &str,
    encode_batch: F,
) -> (usize, usize, Result<(), EncodeError>)
where
    F: Fn(&[T]) -> Result<Vec<Vec<u8>>, EncodeError>,
{
    if waves.is_empty() {
        let res = writer.flush().map_err(|source| EncodeError::Io {
            path: path_for_err.to_string(),
            source,
        });
        return (0, 0, res);
    }

    if waves.len() == 1 {
        let encoded = match encode_batch(jobs) {
            Ok(v) => v,
            Err(e) => return (0, 0, Err(e)),
        };
        let mut written = 0usize;
        let mut msgs_done = 0usize;
        for msg in &encoded {
            if let Err(source) = writer.write_all(msg) {
                return (
                    written,
                    msgs_done,
                    Err(EncodeError::Io {
                        path: path_for_err.to_string(),
                        source,
                    }),
                );
            }
            written += msg.len();
            msgs_done += 1;
        }
        let res = writer.flush().map_err(|source| EncodeError::Io {
            path: path_for_err.to_string(),
            source,
        });
        return (written, msgs_done, res);
    }

    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel::<Vec<Vec<u8>>>(1);
        let writer_handle = scope.spawn(move || -> (usize, usize, Result<(), EncodeError>) {
            let mut written = 0usize;
            let mut msgs_done = 0usize;
            while let Ok(msgs) = rx.recv() {
                for msg in &msgs {
                    if let Err(source) = writer.write_all(msg) {
                        return (
                            written,
                            msgs_done,
                            Err(EncodeError::Io {
                                path: path_for_err.to_string(),
                                source,
                            }),
                        );
                    }
                    written += msg.len();
                    msgs_done += 1;
                }
            }
            let res = writer.flush().map_err(|source| EncodeError::Io {
                path: path_for_err.to_string(),
                source,
            });
            (written, msgs_done, res)
        });

        let mut encode_res: Result<(), EncodeError> = Ok(());
        for range in waves {
            match encode_batch(&jobs[range]) {
                Ok(msgs) => {
                    if tx.send(msgs).is_err() {
                        break;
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
}

fn write_wavefronts<T: Sync, W: Write + Send, F>(
    jobs: &[T],
    waves: Vec<Range<usize>>,
    writer: &mut W,
    path_for_err: &str,
    encode_batch: F,
) -> Result<usize, EncodeError>
where
    F: Fn(&[T]) -> Result<Vec<Vec<u8>>, EncodeError>,
{
    let (written, _, res) =
        write_wavefronts_tracked(jobs, waves, writer, path_for_err, encode_batch);
    res?;
    Ok(written)
}

pub(crate) fn encode_and_write_grib2_wavefront_tracked<W: Write + Send>(
    jobs: &[EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
) -> (usize, usize, Result<(), EncodeError>) {
    let waves = plan_wavefront_ranges_by(jobs, wavefront_bytes, estimate_job_output_bytes);
    write_wavefronts_tracked(jobs, waves, writer, path_for_err, encode_grib2_batch)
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

pub(crate) fn plan_grib2_wavefronts(
    jobs: &[EncodeJob<'_>],
    wavefront_bytes: usize,
) -> Vec<Range<usize>> {
    plan_wavefront_ranges_by(jobs, wavefront_bytes, estimate_job_output_bytes)
}

pub(crate) fn encode_grib2_wave_with_jump_info(
    slice: &[EncodeJob<'_>],
) -> Result<Vec<(Vec<u8>, Option<crate::decode::JumpInfo>)>, EncodeError> {
    let run_one =
        |job: &EncodeJob<'_>| -> Result<(Vec<u8>, Option<crate::decode::JumpInfo>), EncodeError> {
            match job {
                EncodeJob::FromSpec {
                    values,
                    spec,
                    packing,
                } => encode_grib2_message_with_jump_info(*values, spec, *packing, true),
                EncodeJob::FromTemplate {
                    template,
                    values,
                    packing,
                } => {
                    let b = encode_from_template(template, *values, *packing)?;
                    Ok((b, None))
                }
                EncodeJob::FromTemplateWithOptions {
                    template,
                    values,
                    overrides,
                    packing,
                    sub_index,
                } => encode_from_template_with_options_and_jump_info(
                    template, *values, overrides, *packing, *sub_index, true,
                ),
            }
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
    let waves = plan_wavefront_ranges_by(jobs, wavefront_bytes, estimate_job_output_bytes);
    let mut written = 0usize;
    for wave in waves {
        let slice = &jobs[wave];
        let encoded = encode_grib2_batch(slice)?;
        for msg in &encoded {
            writer.write_all(msg).map_err(|source| EncodeError::Io {
                path: path_for_err.to_string(),
                source,
            })?;
            written += msg.len();
        }
        writer.flush().map_err(|source| EncodeError::Io {
            path: path_for_err.to_string(),
            source,
        })?;
        on_wave(slice.len(), writer)?;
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
    let waves = plan_wavefront_ranges_by(jobs, wavefront_bytes, estimate_job_output_bytes);
    let mut jump_infos = Vec::new();
    let mut msg_idx = 0usize;
    let mut cur_offset = base_offset;
    let mut total_written = 0usize;

    for wave in waves {
        let encoded = encode_grib2_wave_with_jump_info(&jobs[wave])?;
        for (msg, ji_opt) in encoded {
            writer.write_all(&msg).map_err(|source| EncodeError::Io {
                path: path_for_err.to_string(),
                source,
            })?;
            if let Some(mut ji) = ji_opt {
                ji.msg_index = msg_idx;
                ji.msg_offset = cur_offset;
                ji.msg_len = msg.len() as u64;
                jump_infos.push(ji);
            }
            cur_offset += msg.len() as u64;
            total_written += msg.len();
            msg_idx += 1;
        }
    }
    writer.flush().map_err(|source| EncodeError::Io {
        path: path_for_err.to_string(),
        source,
    })?;
    Ok((total_written, jump_infos))
}

/// Encode GRIB1 `jobs` in bounded parallel wavefronts and stream directly into `writer`.
pub fn encode_and_write_grib1_wavefront<W: Write + Send>(
    jobs: &[Grib1EncodeJob<'_>],
    writer: &mut W,
    wavefront_bytes: usize,
    path_for_err: &str,
) -> Result<usize, EncodeError> {
    let waves = plan_wavefront_ranges_by(jobs, wavefront_bytes, estimate_grib1_job_output_bytes);
    write_wavefronts(jobs, waves, writer, path_for_err, |slice| {
        let run_one = |j: &Grib1EncodeJob<'_>| {
            encode_grib1_message(j.values, j.spec, j.bits_per_value, j.decimal_scale_factor)
        };
        if slice.len() <= 1 {
            slice.iter().map(run_one).collect()
        } else {
            crate::planner::run_with_scoped_threads(|| slice.par_iter().map(run_one).collect())
        }
    })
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
}
