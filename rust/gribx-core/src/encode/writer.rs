//! Streaming GRIB writer (`BufWriter<File>` + atomic temp replacement) and
//! zero-copy mmap multi-message template file matcher.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gribx_registry::Registry;
use rayon::prelude::*;

use crate::decode::JumpInfo;
use crate::encode::grib1::{
    bundle_grib2_messages_slices, bundle_grib2_messages_to_writer, encode_grib1_from_template,
    encode_grib1_message_with_packing, Grib1EncodeSpec, Grib1Packing, Grib1TemplateOverrides,
    Grib1TemplatePacking,
};
use crate::encode::packing::InputValues;
use crate::encode::{
    encode_and_write_grib2_wavefront, encode_and_write_grib2_wavefront_with_jump_info,
    encode_grib2_batch, EncodeJob, DEFAULT_WRITE_WAVEFRONT_BYTES,
};
use crate::error::{EncodeError, HeaderError};
use crate::grid::parse_grib2_grid;
use crate::header::{scan_bytes, GribFile};

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Metadata summary for one sub-message in a memory-mapped template GRIB file.
#[derive(Debug, Clone)]
pub struct TemplateSubmessageInfo {
    /// Flat sub-message index inside [`GribFile::submessages`].
    pub index: usize,
    /// Byte offset of the enclosing GRIB message inside the file.
    pub msg_offset: usize,
    /// Total byte length of the enclosing GRIB message.
    pub msg_len: usize,
    /// Sub-message index inside the enclosing GRIB2 message (`0` for unbundled or GRIB1).
    pub sub_index: usize,
    /// GRIB edition (`1` or `2`).
    pub edition: u8,
    /// Resolved ecCodes `shortName`.
    pub short_name: String,
    /// Resolved ecCodes `cfVarName`.
    pub cf_var_name: String,
    /// Resolved ecCodes `paramId`.
    pub param_id: i64,
}

/// Memory-mapped multi-message GRIB template file supporting zero-copy `&[u8]` borrowing
/// and ordered matching by `shortName` / `cfVarName` / `paramId`.
pub struct TemplateFile {
    file: GribFile,
    entries: Vec<TemplateSubmessageInfo>,
}

impl TemplateFile {
    /// Open and scan `path` using zero-copy `mmap`, resolving parameter identity for each sub-message.
    pub fn open(path: &Path, reg: &Registry) -> Result<Self, EncodeError> {
        let file = GribFile::open(path).map_err(|err| match err {
            HeaderError::Io { path, source } => EncodeError::Io { path, source },
            other => EncodeError::InvalidTemplate {
                msg: other.to_string(),
            },
        })?;
        if file.submessages().is_empty() {
            return Err(EncodeError::InvalidTemplate {
                msg: format!(
                    "template file '{}' contains no valid GRIB messages",
                    path.display()
                ),
            });
        }
        let metas = file.resolve_all_meta(reg, false, false);
        let mut entries = Vec::with_capacity(metas.len());
        for (idx, (sub, meta)) in file.submessages().iter().zip(metas.iter()).enumerate() {
            entries.push(TemplateSubmessageInfo {
                index: idx,
                msg_offset: sub.msg_offset,
                msg_len: sub.msg_len,
                sub_index: sub.sub_index as usize,
                edition: sub.edition,
                short_name: meta.resolved.short_name.clone(),
                cf_var_name: meta.resolved.cf_var_name.clone(),
                param_id: meta.resolved.param_id,
            });
        }
        Ok(Self { file, entries })
    }

    /// Number of indexed sub-messages in the template file.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if the template file has no sub-messages.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Metadata entries for all sub-messages in file order.
    #[inline]
    pub fn entries(&self) -> &[TemplateSubmessageInfo] {
        &self.entries
    }

    /// Borrow the zero-copy `&[u8]` slice of the enclosing GRIB message along with
    /// `(sub_index, edition)` for template entry `entry_idx`.
    #[inline]
    pub fn submessage_slice(&self, entry_idx: usize) -> Option<(&[u8], usize, u8)> {
        let info = self.entries.get(entry_idx)?;
        let data = self.file.submessage_bytes(info.index);
        Some((
            &data[info.msg_offset..info.msg_offset + info.msg_len],
            info.sub_index,
            info.edition,
        ))
    }

    /// Return ordered entry indices matching `short_name` / `cf_var_name` / `param_id`.
    ///
    /// When all three selectors are `None`, every sub-message index in file order is returned.
    pub fn match_entries(
        &self,
        short_name: Option<&str>,
        cf_var_name: Option<&str>,
        param_id: Option<i64>,
    ) -> Vec<usize> {
        let valid_pid = param_id.filter(|&pid| pid > 0);
        if short_name.is_none() && cf_var_name.is_none() && valid_pid.is_none() {
            return (0..self.entries.len()).collect();
        }
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                let pid_match = valid_pid.is_some_and(|pid| e.param_id == pid);
                let sn_match = short_name.is_some_and(|sn| {
                    e.short_name == sn || (!e.cf_var_name.is_empty() && e.cf_var_name == sn)
                });
                let cf_match =
                    cf_var_name.is_some_and(|cf| e.cf_var_name == cf || e.short_name == cf);
                (pid_match || sn_match || cf_match).then_some(i)
            })
            .collect()
    }
}

/// One GRIB1 encoding job for [`GribStreamWriter::write_jobs_grib1`].
pub enum Grib1StreamJob<'a> {
    FromSpec {
        values: InputValues<'a>,
        spec: &'a Grib1EncodeSpec,
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    FromTemplate {
        template: &'a [u8],
        values: InputValues<'a>,
        overrides: &'a Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
}

/// Persistent buffered GRIB file writer with optional atomic temp-file replacement
/// in the target directory and single-pass [`JumpInfo`] capture.
pub struct GribStreamWriter {
    target_path: PathBuf,
    temp_path: Option<PathBuf>,
    writer: Option<BufWriter<File>>,
    append: bool,
    atomic: bool,
    bytes_written: u64,
    current_offset: u64,
    msg_count: usize,
    collect_jump_info: bool,
    jump_infos: Vec<JumpInfo>,
    closed: bool,
}

impl GribStreamWriter {
    /// Open a streaming writer for `path`.
    ///
    /// When `append` is `false` and `atomic` is `true`, writes go to a hidden temporary file
    /// in the same directory and atomically replace `path` upon [`GribStreamWriter::close`].
    pub fn open(
        path: impl AsRef<Path>,
        append: bool,
        atomic: bool,
        collect_jump_info: bool,
    ) -> Result<Self, EncodeError> {
        let target_path = path.as_ref().to_path_buf();
        let path_display = target_path.display().to_string();

        let (file, temp_path, current_offset) = if !append && atomic {
            let parent = target_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let fname = target_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("gribx_out");
            let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let tp = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
            let f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tp)
                .map_err(|source| EncodeError::Io {
                    path: tp.display().to_string(),
                    source,
                })?;
            (f, Some(tp), 0u64)
        } else {
            let f = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(!append)
                .append(append)
                .open(&target_path)
                .map_err(|source| EncodeError::Io {
                    path: path_display.clone(),
                    source,
                })?;
            let off = if append {
                f.metadata().map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            (f, None, off)
        };

        let writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        Ok(Self {
            target_path,
            temp_path,
            writer: Some(writer),
            append,
            atomic,
            bytes_written: 0,
            current_offset,
            msg_count: 0,
            collect_jump_info,
            jump_infos: Vec::new(),
            closed: false,
        })
    }

    #[inline]
    pub fn target_path(&self) -> &Path {
        &self.target_path
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    #[inline]
    pub fn is_append(&self) -> bool {
        self.append
    }

    #[inline]
    pub fn is_atomic(&self) -> bool {
        self.atomic && !self.append
    }

    #[inline]
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    #[inline]
    pub fn message_count(&self) -> usize {
        self.msg_count
    }

    #[inline]
    pub fn jump_infos(&self) -> &[JumpInfo] {
        &self.jump_infos
    }

    #[inline]
    pub fn collects_jump_info(&self) -> bool {
        self.collect_jump_info
    }

    fn err_path(&self) -> String {
        self.temp_path
            .as_ref()
            .unwrap_or(&self.target_path)
            .display()
            .to_string()
    }

    fn ensure_open_parts(&mut self) -> Result<(&mut BufWriter<File>, String), EncodeError> {
        if self.closed || self.writer.is_none() {
            return Err(EncodeError::InvalidParameter {
                msg: "I/O operation on closed GribWriter".to_string(),
            });
        }
        let path_str = self.err_path();
        let w = self.writer.as_mut().expect("checked is_some");
        Ok((w, path_str))
    }

    /// Write a single encoded GRIB message and optionally record its [`JumpInfo`].
    pub fn write_encoded_message(
        &mut self,
        msg: &[u8],
        jump_info: Option<JumpInfo>,
    ) -> Result<usize, EncodeError> {
        let (w, path_str) = self.ensure_open_parts()?;
        w.write_all(msg).map_err(|source| EncodeError::Io {
            path: path_str,
            source,
        })?;
        let msg_offset = self.current_offset;
        let msg_len = msg.len() as u64;
        if self.collect_jump_info {
            if let Some(mut ji) = jump_info {
                ji.msg_index = self.msg_count;
                ji.msg_offset = msg_offset;
                ji.msg_len = msg_len;
                self.jump_infos.push(ji);
            }
        }
        self.current_offset += msg_len;
        self.bytes_written += msg_len;
        self.msg_count += 1;
        Ok(msg.len())
    }

    /// Write raw pre-encoded GRIB bytes directly to the buffered stream.
    ///
    /// When `collect_jump_info` is enabled, scans `raw` without copying to capture any
    /// CCSDS/Complex [`JumpInfo`] records with exact file byte offsets.
    pub fn write_raw_bytes(&mut self, raw: &[u8]) -> Result<usize, EncodeError> {
        let (w, path_str) = self.ensure_open_parts()?;
        w.write_all(raw).map_err(|source| EncodeError::Io {
            path: path_str,
            source,
        })?;
        let base_off = self.current_offset;
        let len_u64 = raw.len() as u64;
        if self.collect_jump_info {
            let subs = scan_bytes(raw);
            if subs.is_empty() {
                self.msg_count += 1;
            } else {
                for sub in &subs {
                    if sub.edition == 2 {
                        let sec3 = sub.sections[3].map(|s| s.slice(raw)).unwrap_or(&[]);
                        let grid = parse_grib2_grid(sec3, 0);
                        if let Ok(Some(mut ji)) =
                            JumpInfo::from_submessage(raw, sub, &grid, self.msg_count)
                        {
                            ji.msg_offset = base_off + sub.msg_offset as u64;
                            self.jump_infos.push(ji);
                        }
                    }
                    self.msg_count += 1;
                }
            }
        } else {
            self.msg_count += 1;
        }
        self.current_offset += len_u64;
        self.bytes_written += len_u64;
        Ok(raw.len())
    }

    /// Encode GRIB2 `jobs` in bounded parallel Rayon wavefronts and stream to the file.
    pub fn write_jobs_grib2(
        &mut self,
        jobs: &[EncodeJob<'_>],
        wavefront_bytes: usize,
        bundle_submessages: bool,
    ) -> Result<usize, EncodeError> {
        if jobs.is_empty() {
            let _ = self.ensure_open_parts()?;
            return Ok(0);
        }
        let wf = if wavefront_bytes == 0 {
            DEFAULT_WRITE_WAVEFRONT_BYTES
        } else {
            wavefront_bytes
        };
        let base_offset = self.current_offset;
        let base_msg_idx = self.msg_count;
        let collect_ji = self.collect_jump_info;
        let path_str = self.err_path();

        let (written, captured) = if bundle_submessages {
            let encoded = encode_grib2_batch(jobs)?;
            let w = {
                let (writer, _) = self.ensure_open_parts()?;
                bundle_grib2_messages_to_writer(&encoded, writer, &path_str)?
            };
            let mut jis = Vec::new();
            if collect_ji {
                let slices: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
                if let Ok(bundled) = bundle_grib2_messages_slices(&slices) {
                    let gf = GribFile::from_bytes(bundled);
                    let metas = gf.resolve_all_meta(Registry::global(), false, false);
                    for (si, (sub, meta)) in gf.submessages().iter().zip(metas.iter()).enumerate() {
                        if let Ok(Some(mut ji)) = JumpInfo::from_submessage(
                            gf.as_bytes(),
                            sub,
                            &meta.grid,
                            base_msg_idx + si,
                        ) {
                            ji.msg_offset = base_offset;
                            jis.push(ji);
                        }
                    }
                }
            }
            (w, jis)
        } else if collect_ji {
            let writer = self
                .writer
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            encode_and_write_grib2_wavefront_with_jump_info(
                jobs,
                writer,
                wf,
                base_offset,
                &path_str,
            )?
        } else {
            let writer = self
                .writer
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            let w = encode_and_write_grib2_wavefront(jobs, writer, wf, &path_str)?;
            (w, Vec::new())
        };

        for mut ji in captured {
            if !bundle_submessages {
                ji.msg_index += base_msg_idx;
            }
            self.jump_infos.push(ji);
        }
        self.current_offset += written as u64;
        self.bytes_written += written as u64;
        self.msg_count += if bundle_submessages { 1 } else { jobs.len() };
        Ok(written)
    }

    /// Encode GRIB1 `jobs` in parallel Rayon chunks and stream directly to the file.
    pub fn write_jobs_grib1(
        &mut self,
        jobs: &[Grib1StreamJob<'_>],
        chunk_size: usize,
    ) -> Result<usize, EncodeError> {
        if jobs.is_empty() {
            let _ = self.ensure_open_parts()?;
            return Ok(0);
        }
        let csize = chunk_size.max(1);
        let path_str = self.err_path();
        let (writer, _) = self.ensure_open_parts()?;

        let run_one = |job: &Grib1StreamJob<'_>| -> Result<Vec<u8>, EncodeError> {
            match job {
                Grib1StreamJob::FromSpec {
                    values,
                    spec,
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                } => encode_grib1_message_with_packing(
                    *values,
                    spec,
                    *packing,
                    *bits_per_value,
                    *decimal_scale_factor,
                ),
                Grib1StreamJob::FromTemplate {
                    template,
                    values,
                    overrides,
                    packing,
                } => encode_grib1_from_template(template, *values, overrides, *packing),
            }
        };

        let mut total = 0usize;
        for chunk in jobs.chunks(csize) {
            let encoded: Vec<Vec<u8>> = if chunk.len() <= 1 {
                chunk.iter().map(run_one).collect::<Result<Vec<_>, _>>()?
            } else {
                chunk
                    .par_iter()
                    .map(run_one)
                    .collect::<Result<Vec<_>, _>>()?
            };
            for msg in &encoded {
                writer.write_all(msg).map_err(|source| EncodeError::Io {
                    path: path_str.clone(),
                    source,
                })?;
                total += msg.len();
            }
        }
        self.current_offset += total as u64;
        self.bytes_written += total as u64;
        self.msg_count += jobs.len();
        Ok(total)
    }

    /// Flush buffered bytes to the underlying file handle.
    pub fn flush(&mut self) -> Result<(), EncodeError> {
        let (w, path_str) = self.ensure_open_parts()?;
        w.flush().map_err(|source| EncodeError::Io {
            path: path_str,
            source,
        })
    }

    /// Flush, close the underlying file handle, and perform atomic replacement if enabled.
    pub fn close(&mut self) -> Result<(), EncodeError> {
        if self.closed {
            return Ok(());
        }
        let path_str = self.err_path();
        if let Some(mut w) = self.writer.take() {
            if let Err(source) = w.flush() {
                drop(w);
                if let Some(tp) = self.temp_path.take() {
                    let _ = fs::remove_file(tp);
                }
                self.closed = true;
                return Err(EncodeError::Io {
                    path: path_str,
                    source,
                });
            }
            drop(w);
        }
        if let Some(tp) = self.temp_path.take() {
            if let Err(source) = fs::rename(&tp, &self.target_path) {
                let _ = fs::remove_file(&tp);
                self.closed = true;
                return Err(EncodeError::Io {
                    path: self.target_path.display().to_string(),
                    source,
                });
            }
        }
        self.closed = true;
        Ok(())
    }

    /// Abort writing, close the handle, and remove any staged temporary file without touching
    /// the destination path.
    pub fn abort(&mut self) {
        drop(self.writer.take());
        if let Some(tp) = self.temp_path.take() {
            let _ = fs::remove_file(tp);
        }
        self.closed = true;
    }
}

impl Drop for GribStreamWriter {
    fn drop(&mut self) {
        if !self.closed {
            self.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::sections::{Grib2EncodeSpec, GridSpec};
    use crate::encode::template::{TemplateOverrides, TemplatePacking};
    use crate::encode::{encode_grib2_message, PackingSpec};

    fn make_test_msg(short_name: &str, level: i32, vals: &[f64]) -> Vec<u8> {
        let reg = Registry::global();
        let looked = reg
            .lookup_grib2_param(Some(short_name), None, Some("isobaricInhPa"))
            .unwrap();
        let mut spec = Grib2EncodeSpec::default();
        spec.discipline = looked.discipline;
        spec.parameter_category = looked.parameter_category;
        spec.parameter_number = looked.parameter_number;
        spec.type_of_first_fixed_surface = 100;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some((level * 100) as u32);
        spec.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 20.0,
            lat_last: 10.0,
            lon_first: 0.0,
            lon_last: 20.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        encode_grib2_message(
            InputValues::F64(vals),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap()
    }

    #[test]
    fn template_file_matching_and_atomic_streaming_roundtrip() {
        let tmp_dir =
            std::env::temp_dir().join(format!("gribx_writer_test_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).unwrap();
        let tpl_path = tmp_dir.join("tpl.grib2");
        let out_path = tmp_dir.join("out.grib2");

        let v1 = vec![250.0, 255.0, 260.0, 265.0, 270.0, 275.0];
        let mut raw = Vec::new();
        raw.extend_from_slice(&make_test_msg("t", 850, &v1));
        raw.extend_from_slice(&make_test_msg("u", 850, &v1));
        raw.extend_from_slice(&make_test_msg("t", 500, &v1));
        fs::write(&tpl_path, &raw).unwrap();

        let tf = TemplateFile::open(&tpl_path, Registry::global()).unwrap();
        assert_eq!(tf.len(), 3);
        assert_eq!(tf.match_entries(Some("t"), None, None), vec![0, 2]);
        assert_eq!(tf.match_entries(Some("u"), None, None), vec![1]);
        assert_eq!(tf.match_entries(None, None, None), vec![0, 1, 2]);

        // Test atomic abort leaves no target file and cleans temp file
        {
            let mut sw = GribStreamWriter::open(&out_path, false, true, false).unwrap();
            let (slice0, sub0, _) = tf.submessage_slice(0).unwrap();
            let jobs = [EncodeJob::FromTemplateWithOptions {
                template: slice0,
                values: InputValues::F64(&v1),
                overrides: &TemplateOverrides::default(),
                packing: TemplatePacking::Inherit {
                    bits_per_value: None,
                    decimal_scale_factor: None,
                },
                sub_index: sub0,
            }];
            sw.write_jobs_grib2(&jobs, 0, false).unwrap();
            assert!(!out_path.exists());
            sw.abort();
        }
        assert!(!out_path.exists());

        // Test atomic commit + JumpInfo collection
        let ccsds_packing = TemplatePacking::Explicit(PackingSpec::Ccsds {
            bits_per_value: 16,
            decimal_scale_factor: 0,
            block_size: 32,
            rsi: 128,
            flags: crate::encode::DEFAULT_CCSDS_FLAGS,
        });
        {
            let mut sw = GribStreamWriter::open(&out_path, false, true, true).unwrap();
            let (slice0, sub0, _) = tf.submessage_slice(0).unwrap();
            let (slice2, sub2, _) = tf.submessage_slice(2).unwrap();
            let ov = TemplateOverrides::default();
            let jobs = [
                EncodeJob::FromTemplateWithOptions {
                    template: slice0,
                    values: InputValues::F64(&v1),
                    overrides: &ov,
                    packing: ccsds_packing,
                    sub_index: sub0,
                },
                EncodeJob::FromTemplateWithOptions {
                    template: slice2,
                    values: InputValues::F64(&v1),
                    overrides: &ov,
                    packing: ccsds_packing,
                    sub_index: sub2,
                },
            ];
            sw.write_jobs_grib2(&jobs, 0, false).unwrap();
            sw.close().unwrap();
            assert_eq!(sw.message_count(), 2);
            assert_eq!(sw.jump_infos().len(), 2);
            assert_eq!(sw.jump_infos()[0].msg_index, 0);
            assert_eq!(sw.jump_infos()[1].msg_index, 1);
            assert_eq!(sw.jump_infos()[1].msg_offset, sw.jump_infos()[0].msg_len);
        }
        assert!(out_path.exists());
        let gf = GribFile::open(&out_path).unwrap();
        assert_eq!(gf.submessages().len(), 2);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
