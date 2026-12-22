//! Streaming GRIB writer (`BufWriter<File>` + transparent gzip/zstd + atomic temp replacement)
//! and zero-copy mmap multi-message template file matcher.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gribx_registry::Registry;
use rayon::prelude::*;

use crate::decode::JumpInfo;
use crate::encode::grib1::{
    bundle_grib2_messages_slices, bundle_grib2_messages_to_writer_tracked,
    encode_grib1_from_template, encode_grib1_message_with_packing, Grib1EncodeSpec, Grib1Packing,
    Grib1TemplateOverrides, Grib1TemplatePacking,
};
use crate::encode::packing::InputValues;
use crate::encode::{
    encode_and_write_grib2_wavefront_tracked, EncodeJob, EncodePoolConfig, WriteWaveCursor,
};
use crate::error::{EncodeError, HeaderError};
use crate::grid::parse_grib2_grid;
use crate::header::{scan_bytes, GribFile};

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Output stream compression format for GRIB writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputCompression {
    #[default]
    None,
    Gzip(Option<u32>),
    Zstd(Option<i32>),
}

impl OutputCompression {
    /// Return `true` when output compression (`gzip` or `zstd`) is active.
    #[inline]
    pub fn is_compressed(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Canonical lowercase compression name (`"none"`, `"gzip"`, or `"zstd"`).
    #[inline]
    pub fn name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Gzip(_) => "gzip",
            Self::Zstd(_) => "zstd",
        }
    }

    #[inline]
    fn validate_gzip_level(level: Option<i32>) -> Result<Option<u32>, EncodeError> {
        match level {
            None => Ok(None),
            Some(l) if (0..=9).contains(&l) => Ok(Some(l as u32)),
            Some(l) => Err(EncodeError::InvalidParameter {
                msg: format!("invalid gzip compression_level {l}, expected 0..=9"),
            }),
        }
    }

    #[inline]
    fn validate_zstd_level(level: Option<i32>) -> Result<Option<i32>, EncodeError> {
        match level {
            None => Ok(None),
            Some(l) if (1..=22).contains(&l) => Ok(Some(l)),
            Some(l) => Err(EncodeError::InvalidParameter {
                msg: format!("invalid zstd compression_level {l}, expected 1..=22"),
            }),
        }
    }

    /// Validate `compression` mode and optional `compression_level` when statically determinable.
    pub fn validate_mode(
        compression: Option<&str>,
        compression_level: Option<i32>,
        hint_path: Option<&Path>,
    ) -> Result<(), EncodeError> {
        let mode = compression.unwrap_or("auto").trim().to_ascii_lowercase();
        match mode.as_str() {
            "auto" => {
                if let Some(p) = hint_path {
                    let _ = Self::resolve(Some("auto"), compression_level, p)?;
                }
                Ok(())
            }
            "none" => Ok(()),
            "gzip" => {
                Self::validate_gzip_level(compression_level)?;
                Ok(())
            }
            "zstd" => {
                Self::validate_zstd_level(compression_level)?;
                Ok(())
            }
            other => Err(EncodeError::InvalidParameter {
                msg: format!(
                    "unsupported compression '{other}', expected 'auto', 'none', 'gzip', or 'zstd'"
                ),
            }),
        }
    }

    /// Resolve output compression from explicit mode (`"auto"`, `"none"`, `"gzip"`, `"zstd"`)
    /// and target file extension (`.gz` -> Gzip, `.zst` -> Zstd).
    pub fn resolve(
        compression: Option<&str>,
        compression_level: Option<i32>,
        path: &Path,
    ) -> Result<Self, EncodeError> {
        let mode = compression.unwrap_or("auto").trim().to_ascii_lowercase();
        match mode.as_str() {
            "auto" => {
                match path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .as_deref()
                {
                    Some("gz") => Ok(Self::Gzip(Self::validate_gzip_level(compression_level)?)),
                    Some("zst") => Ok(Self::Zstd(Self::validate_zstd_level(compression_level)?)),
                    _ => Ok(Self::None),
                }
            }
            "none" => Ok(Self::None),
            "gzip" => Ok(Self::Gzip(Self::validate_gzip_level(compression_level)?)),
            "zstd" => Ok(Self::Zstd(Self::validate_zstd_level(compression_level)?)),
            other => Err(EncodeError::InvalidParameter {
                msg: format!(
                    "unsupported compression '{other}', expected 'auto', 'none', 'gzip', or 'zstd'"
                ),
            }),
        }
    }
}

/// Tiny O(1) byte-counting wrapper around an underlying writer (e.g. `BufWriter<File>`).
pub struct CountingWriter<W> {
    inner: W,
    bytes: u64,
}

impl<W> CountingWriter<W> {
    /// Wrap `inner` starting at 0 counted bytes.
    #[inline]
    pub fn new(inner: W) -> Self {
        Self { inner, bytes: 0 }
    }

    /// Total bytes written through this wrapper so far.
    #[inline]
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// Consume the wrapper and return `(inner, total_bytes)`.
    #[inline]
    pub fn into_inner(self) -> (W, u64) {
        (self.inner, self.bytes)
    }
}

impl<W: Write> Write for CountingWriter<W> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.bytes += n as u64;
        Ok(n)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        self.inner.write_all(buf)?;
        self.bytes += buf.len() as u64;
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

enum CompressedInner {
    Plain(CountingWriter<BufWriter<File>>),
    Gzip(flate2::write::GzEncoder<CountingWriter<BufWriter<File>>>),
    Zstd(zstd::stream::write::Encoder<'static, CountingWriter<BufWriter<File>>>),
}

/// Buffered file writer transparently wrapping plain, gzip, or zstd output streams
/// while tracking both uncompressed `raw_bytes_written` and post-compression `compressed_bytes_written`.
pub struct CompressedWriter {
    inner: CompressedInner,
    raw_bytes: u64,
}

impl CompressedWriter {
    /// Wrap `inner` with the requested [`OutputCompression`].
    #[inline(never)]
    pub fn new(inner: BufWriter<File>, compression: OutputCompression) -> std::io::Result<Self> {
        let counting = CountingWriter::new(inner);
        let inner = match compression {
            OutputCompression::None => CompressedInner::Plain(counting),
            OutputCompression::Gzip(level) => {
                let comp = level
                    .map(flate2::Compression::new)
                    .unwrap_or_else(flate2::Compression::default);
                CompressedInner::Gzip(flate2::write::GzEncoder::new(counting, comp))
            }
            OutputCompression::Zstd(level) => {
                let lvl = level.unwrap_or(zstd::DEFAULT_COMPRESSION_LEVEL);
                let enc = zstd::stream::write::Encoder::new(counting, lvl)?;
                CompressedInner::Zstd(enc)
            }
        };
        Ok(Self {
            inner,
            raw_bytes: 0,
        })
    }

    /// Uncompressed bytes passed into this writer.
    #[inline]
    pub fn raw_bytes_written(&self) -> u64 {
        self.raw_bytes
    }

    /// Compressed bytes emitted to the underlying `BufWriter<File>` so far.
    #[inline(never)]
    pub fn compressed_bytes_written(&self) -> u64 {
        match &self.inner {
            CompressedInner::Plain(cw) => cw.bytes_written(),
            CompressedInner::Gzip(enc) => enc.get_ref().bytes_written(),
            CompressedInner::Zstd(enc) => enc.get_ref().bytes_written(),
        }
    }

    /// Finish any active compression frame/member and flush the underlying `BufWriter<File>`,
    /// returning `(buf_writer, raw_bytes_written, compressed_bytes_written)`.
    #[inline(never)]
    pub fn finish(self) -> std::io::Result<(BufWriter<File>, u64, u64)> {
        let raw_bytes = self.raw_bytes;
        let (mut bw, comp_bytes) = match self.inner {
            CompressedInner::Plain(cw) => cw.into_inner(),
            CompressedInner::Gzip(enc) => enc.finish()?.into_inner(),
            CompressedInner::Zstd(enc) => enc.finish()?.into_inner(),
        };
        bw.flush()?;
        Ok((bw, raw_bytes, comp_bytes))
    }
}

impl Write for CompressedWriter {
    #[inline(never)]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = match &mut self.inner {
            CompressedInner::Plain(w) => w.write(buf)?,
            CompressedInner::Gzip(w) => w.write(buf)?,
            CompressedInner::Zstd(w) => w.write(buf)?,
        };
        self.raw_bytes += n as u64;
        Ok(n)
    }

    #[inline(never)]
    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match &mut self.inner {
            CompressedInner::Plain(w) => w.write_all(buf)?,
            CompressedInner::Gzip(w) => w.write_all(buf)?,
            CompressedInner::Zstd(w) => w.write_all(buf)?,
        }
        self.raw_bytes += buf.len() as u64;
        Ok(())
    }

    #[inline(never)]
    fn flush(&mut self) -> std::io::Result<()> {
        match &mut self.inner {
            CompressedInner::Plain(w) => w.flush(),
            CompressedInner::Gzip(w) => w.flush(),
            CompressedInner::Zstd(w) => w.flush(),
        }
    }
}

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

/// Persistent buffered GRIB file writer with optional transparent compression,
/// atomic temp-file replacement in the target directory, and single-pass [`JumpInfo`] capture.
pub struct GribStreamWriter {
    target_path: PathBuf,
    temp_path: Option<PathBuf>,
    writer: Option<CompressedWriter>,
    compression: OutputCompression,
    append: bool,
    atomic: bool,
    bytes_written: u64,
    compressed_bytes_written: u64,
    current_offset: u64,
    base_msg_index: usize,
    msg_count: usize,
    collect_jump_info: bool,
    jump_infos: Vec<JumpInfo>,
    closed: bool,
}

impl GribStreamWriter {
    /// Open a streaming writer for `path` with no compression.
    ///
    /// When `append` is `false` and `atomic` is `true`, writes go to a hidden temporary file
    /// in the same directory and atomically replace `path` upon [`GribStreamWriter::close`].
    pub fn open(
        path: impl AsRef<Path>,
        append: bool,
        atomic: bool,
        collect_jump_info: bool,
    ) -> Result<Self, EncodeError> {
        Self::open_with_compression(
            path,
            append,
            atomic,
            collect_jump_info,
            OutputCompression::None,
        )
    }

    /// Open a streaming writer for `path` with explicit [`OutputCompression`].
    ///
    /// Rejects `collect_jump_info=true` when `compression` is active because compressed stream
    /// byte offsets are not GRIB message offsets.
    pub fn open_with_compression(
        path: impl AsRef<Path>,
        append: bool,
        atomic: bool,
        collect_jump_info: bool,
        compression: OutputCompression,
    ) -> Result<Self, EncodeError> {
        Self::open_with_compression_impl(
            path.as_ref(),
            append,
            atomic,
            collect_jump_info,
            compression,
        )
    }

    fn open_with_compression_impl(
        path: &Path,
        append: bool,
        atomic: bool,
        collect_jump_info: bool,
        compression: OutputCompression,
    ) -> Result<Self, EncodeError> {
        if collect_jump_info && compression.is_compressed() {
            return Err(EncodeError::InvalidParameter {
                msg: "collect_jump_info=True is not supported when output compression is active (compressed stream byte offsets are not GRIB message offsets)".to_string(),
            });
        }

        let target_path = path.to_path_buf();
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

        let buf_writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let writer = match CompressedWriter::new(buf_writer, compression) {
            Ok(w) => w,
            Err(source) => {
                let err_path = temp_path
                    .as_ref()
                    .unwrap_or(&target_path)
                    .display()
                    .to_string();
                if let Some(tp) = temp_path {
                    let _ = fs::remove_file(tp);
                }
                return Err(EncodeError::Io {
                    path: err_path,
                    source,
                });
            }
        };
        let base_msg_index =
            if append && collect_jump_info && current_offset > 0 && !compression.is_compressed() {
                GribFile::open(&target_path)
                    .map(|gf| gf.submessages().len())
                    .unwrap_or(0)
            } else {
                0
            };

        Ok(Self {
            target_path,
            temp_path,
            writer: Some(writer),
            compression,
            append,
            atomic,
            bytes_written: 0,
            compressed_bytes_written: 0,
            current_offset,
            base_msg_index,
            msg_count: 0,
            collect_jump_info,
            jump_infos: Vec::new(),
            closed: false,
        })
    }

    #[inline]
    pub fn compression(&self) -> OutputCompression {
        self.compression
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
    pub fn raw_bytes_written(&self) -> u64 {
        self.bytes_written
    }

    #[inline]
    pub fn compressed_bytes_written(&self) -> u64 {
        self.writer
            .as_ref()
            .map_or(self.compressed_bytes_written, |w| {
                w.compressed_bytes_written()
            })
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

    fn ensure_open_parts(&mut self) -> Result<(&mut CompressedWriter, String), EncodeError> {
        let path_str = self.err_path();
        if self.closed {
            return Err(EncodeError::InvalidParameter {
                msg: "I/O operation on closed GribWriter".to_string(),
            });
        }
        let Some(w) = self.writer.as_mut() else {
            return Err(EncodeError::InvalidParameter {
                msg: "I/O operation on closed GribWriter".to_string(),
            });
        };
        Ok((w, path_str))
    }

    /// Write a single encoded GRIB message and optionally record its [`JumpInfo`].
    pub fn write_encoded_message(
        &mut self,
        msg: &[u8],
        jump_info: Option<JumpInfo>,
    ) -> Result<usize, EncodeError> {
        let comp_b = {
            let (w, path_str) = self.ensure_open_parts()?;
            w.write_all(msg).map_err(|source| EncodeError::Io {
                path: path_str,
                source,
            })?;
            w.compressed_bytes_written()
        };
        let msg_offset = self.current_offset;
        let msg_len = msg.len() as u64;
        if self.collect_jump_info {
            if let Some(mut ji) = jump_info {
                ji.msg_index = self.base_msg_index + self.msg_count;
                ji.msg_offset = msg_offset;
                ji.msg_len = msg_len;
                self.jump_infos.push(ji);
            }
        }
        self.current_offset += msg_len;
        self.bytes_written += msg_len;
        self.compressed_bytes_written = comp_b;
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
        let subs = scan_bytes(raw);
        if subs.is_empty() {
            if !raw.is_empty() {
                self.msg_count += 1;
            }
        } else {
            for sub in &subs {
                if self.collect_jump_info && sub.edition == 2 {
                    let sec3 = sub.sections[3].map(|s| s.slice(raw)).unwrap_or(&[]);
                    let grid = parse_grib2_grid(sec3, 0);
                    if let Ok(Some(mut ji)) = JumpInfo::from_submessage(
                        raw,
                        sub,
                        &grid,
                        self.base_msg_index + self.msg_count,
                    ) {
                        ji.msg_offset = base_off + sub.msg_offset as u64;
                        self.jump_infos.push(ji);
                    }
                }
                self.msg_count += 1;
            }
        }
        self.current_offset += len_u64;
        self.bytes_written += len_u64;
        if let Some(ref w) = self.writer {
            self.compressed_bytes_written = w.compressed_bytes_written();
        }
        Ok(raw.len())
    }

    /// Encode GRIB2 `jobs` in bounded parallel Rayon wavefronts and stream to the file.
    pub fn write_jobs_grib2(
        &mut self,
        jobs: &[EncodeJob<'_>],
        wavefront_bytes: usize,
        bundle_submessages: bool,
    ) -> Result<usize, EncodeError> {
        self.write_jobs_grib2_with_progress(jobs, wavefront_bytes, bundle_submessages, None)
    }

    /// Encode GRIB2 `jobs` in bounded parallel Rayon wavefronts, invoking optional `on_progress`
    /// `(messages_done, raw_bytes_written, compressed_bytes_written)` on the caller thread after each wavefront.
    pub fn write_jobs_grib2_with_progress(
        &mut self,
        jobs: &[EncodeJob<'_>],
        wavefront_bytes: usize,
        bundle_submessages: bool,
        on_progress: Option<&mut dyn FnMut(usize, u64, u64) -> Result<(), EncodeError>>,
    ) -> Result<usize, EncodeError> {
        let pool = EncodePoolConfig {
            num_threads: None,
            wavefront_bytes,
            default_options: Default::default(),
        };
        self.write_jobs_grib2_with_pool(jobs, &pool, bundle_submessages, on_progress)
    }

    /// Encode GRIB2 `jobs` using an explicit [`EncodePoolConfig`] (`num_threads`, `wavefront_bytes`,
    /// and fallback [`crate::encode::EncodeOptions`]) with optional progress callback.
    pub fn write_jobs_grib2_with_pool(
        &mut self,
        jobs: &[EncodeJob<'_>],
        pool: &EncodePoolConfig,
        bundle_submessages: bool,
        mut on_progress: Option<&mut dyn FnMut(usize, u64, u64) -> Result<(), EncodeError>>,
    ) -> Result<usize, EncodeError> {
        pool.validate()?;
        if jobs.is_empty() {
            let _ = self.ensure_open_parts()?;
            return Ok(0);
        }
        let wavefront_bytes = pool.wavefront_bytes;
        let collect_ji = self.collect_jump_info;
        let path_str = self.err_path();
        let _ = self.ensure_open_parts()?;
        let thread_cap = pool.effective_thread_cap();

        if bundle_submessages {
            let encoded = crate::planner::run_with_thread_cap(thread_cap, || {
                crate::encode::EncodePool::new(*pool)?.encode_batch(jobs)
            })?;
            let written = if collect_ji {
                let slices: Vec<&[u8]> = encoded.iter().map(Vec::as_slice).collect();
                let bundled = bundle_grib2_messages_slices(&slices)?;
                let base_offset = self.current_offset;
                let abs_base = self.base_msg_index + self.msg_count;
                let w = bundled.len();
                let comp_b = {
                    let (writer, _) = self.ensure_open_parts()?;
                    writer
                        .write_all(&bundled)
                        .map_err(|source| EncodeError::Io {
                            path: path_str.clone(),
                            source,
                        })?;
                    writer.compressed_bytes_written()
                };
                self.current_offset += w as u64;
                self.bytes_written += w as u64;
                self.compressed_bytes_written = comp_b;

                let gf = GribFile::from_bytes(bundled);
                let metas = gf.resolve_all_meta(Registry::global(), false, false);
                let emitted = gf.submessages().len();
                for (si, (sub, meta)) in gf.submessages().iter().zip(metas.iter()).enumerate() {
                    if let Ok(Some(mut ji)) =
                        JumpInfo::from_submessage(gf.as_bytes(), sub, &meta.grid, abs_base + si)
                    {
                        ji.msg_offset = base_offset + sub.msg_offset as u64;
                        self.jump_infos.push(ji);
                    }
                }
                self.msg_count += emitted;
                w
            } else {
                let mut w = 0usize;
                let mut emitted = 0usize;
                let (res, comp_b) = {
                    let writer =
                        self.writer
                            .as_mut()
                            .ok_or_else(|| EncodeError::InvalidParameter {
                                msg: "I/O operation on closed GribWriter".to_string(),
                            })?;
                    let r = bundle_grib2_messages_to_writer_tracked(
                        &encoded,
                        writer,
                        &path_str,
                        &mut w,
                        &mut emitted,
                    );
                    (r, writer.compressed_bytes_written())
                };
                self.compressed_bytes_written = comp_b;
                self.current_offset += w as u64;
                self.bytes_written += w as u64;
                self.msg_count += emitted;
                res?;
                w
            };
            if let Some(cb) = on_progress.as_mut() {
                let comp_b = {
                    let writer =
                        self.writer
                            .as_mut()
                            .ok_or_else(|| EncodeError::InvalidParameter {
                                msg: "I/O operation on closed GribWriter".to_string(),
                            })?;
                    writer.flush().map_err(|source| EncodeError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                    writer.compressed_bytes_written()
                };
                self.compressed_bytes_written = comp_b;
                cb(self.msg_count, self.bytes_written, comp_b)?;
            }
            return Ok(written);
        }

        if collect_ji
            || on_progress.is_some()
            || pool.num_threads.is_some()
            || pool.default_options.quantize.quantize_bits.is_some()
        {
            let mut cursor = WriteWaveCursor::new_for_encode_jobs(wavefront_bytes, jobs);
            let mut total_written = 0usize;
            let mut pos = 0usize;
            let pool_enc = crate::encode::EncodePool::new(*pool)?;
            while pos < jobs.len() {
                let (wave, est_wave_bytes) = cursor.next_grib2_range(jobs, pos);
                let wave_len = wave.len();
                let end = wave.end;
                let encoded: Vec<(Vec<u8>, Option<JumpInfo>)> =
                    crate::planner::run_with_thread_cap(thread_cap, || {
                        if collect_ji {
                            pool_enc.encode_batch_with_jump_info(&jobs[wave])
                        } else {
                            pool_enc
                                .encode_batch(&jobs[wave])
                                .map(|v| v.into_iter().map(|m| (m, None)).collect())
                        }
                    })?;
                let mut wave_written = 0usize;
                for (msg, ji_opt) in encoded {
                    let comp_b = {
                        let writer =
                            self.writer
                                .as_mut()
                                .ok_or_else(|| EncodeError::InvalidParameter {
                                    msg: "I/O operation on closed GribWriter".to_string(),
                                })?;
                        writer.write_all(&msg).map_err(|source| EncodeError::Io {
                            path: path_str.clone(),
                            source,
                        })?;
                        writer.compressed_bytes_written()
                    };
                    if let Some(mut ji) = ji_opt {
                        ji.msg_index = self.base_msg_index + self.msg_count;
                        ji.msg_offset = self.current_offset;
                        ji.msg_len = msg.len() as u64;
                        self.jump_infos.push(ji);
                    }
                    let msg_len = msg.len();
                    self.current_offset += msg_len as u64;
                    self.bytes_written += msg_len as u64;
                    self.compressed_bytes_written = comp_b;
                    self.msg_count += 1;
                    wave_written += msg_len;
                    total_written += msg_len;
                }
                let comp_b = {
                    let writer =
                        self.writer
                            .as_mut()
                            .ok_or_else(|| EncodeError::InvalidParameter {
                                msg: "I/O operation on closed GribWriter".to_string(),
                            })?;
                    writer.flush().map_err(|source| EncodeError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                    writer.compressed_bytes_written()
                };
                self.compressed_bytes_written = comp_b;
                if let Some(cb) = on_progress.as_mut() {
                    cb(self.msg_count, self.bytes_written, comp_b)?;
                }
                pos = end;
                if pos < jobs.len() {
                    cursor.advance(wave_len, est_wave_bytes, wave_written, jobs.len() - pos);
                }
            }
            return Ok(total_written);
        }

        let ((written, msgs_done, res), comp_b) = {
            let writer = self
                .writer
                .as_mut()
                .ok_or_else(|| EncodeError::InvalidParameter {
                    msg: "I/O operation on closed GribWriter".to_string(),
                })?;
            let r =
                encode_and_write_grib2_wavefront_tracked(jobs, writer, wavefront_bytes, &path_str);
            (r, writer.compressed_bytes_written())
        };
        self.compressed_bytes_written = comp_b;
        self.current_offset += written as u64;
        self.bytes_written += written as u64;
        self.msg_count += msgs_done;
        res?;
        Ok(written)
    }

    /// Encode GRIB1 `jobs` in parallel Rayon chunks and stream directly to the file.
    pub fn write_jobs_grib1(
        &mut self,
        jobs: &[Grib1StreamJob<'_>],
        chunk_size: usize,
    ) -> Result<usize, EncodeError> {
        self.write_jobs_grib1_with_progress(jobs, chunk_size, None)
    }

    /// Encode GRIB1 `jobs` in parallel Rayon chunks, invoking optional `on_progress` after each chunk.
    pub fn write_jobs_grib1_with_progress(
        &mut self,
        jobs: &[Grib1StreamJob<'_>],
        chunk_size: usize,
        mut on_progress: Option<&mut dyn FnMut(usize, u64, u64) -> Result<(), EncodeError>>,
    ) -> Result<usize, EncodeError> {
        if jobs.is_empty() {
            let _ = self.ensure_open_parts()?;
            return Ok(0);
        }
        let csize = chunk_size.max(1);
        let path_str = self.err_path();
        let _ = self.ensure_open_parts()?;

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

        let thread_cap = crate::planner::scoped_thread_cap();
        let mut total = 0usize;
        for chunk in jobs.chunks(csize) {
            let encoded: Vec<Vec<u8>> = if chunk.len() <= 1 {
                chunk.iter().map(run_one).collect::<Result<Vec<_>, _>>()?
            } else {
                crate::planner::run_with_thread_cap(thread_cap, || {
                    chunk.par_iter().map(run_one).collect::<Result<Vec<_>, _>>()
                })?
            };
            for msg in &encoded {
                let comp_b = {
                    let writer =
                        self.writer
                            .as_mut()
                            .ok_or_else(|| EncodeError::InvalidParameter {
                                msg: "I/O operation on closed GribWriter".to_string(),
                            })?;
                    writer.write_all(msg).map_err(|source| EncodeError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                    writer.compressed_bytes_written()
                };
                let msg_len = msg.len();
                self.current_offset += msg_len as u64;
                self.bytes_written += msg_len as u64;
                self.compressed_bytes_written = comp_b;
                self.msg_count += 1;
                total += msg_len;
            }
            if let Some(cb) = on_progress.as_mut() {
                let comp_b = {
                    let writer =
                        self.writer
                            .as_mut()
                            .ok_or_else(|| EncodeError::InvalidParameter {
                                msg: "I/O operation on closed GribWriter".to_string(),
                            })?;
                    writer.flush().map_err(|source| EncodeError::Io {
                        path: path_str.clone(),
                        source,
                    })?;
                    writer.compressed_bytes_written()
                };
                self.compressed_bytes_written = comp_b;
                cb(self.msg_count, self.bytes_written, comp_b)?;
            }
        }
        Ok(total)
    }

    /// Flush buffered bytes to the underlying file handle.
    pub fn flush(&mut self) -> Result<(), EncodeError> {
        let comp_b = {
            let (w, path_str) = self.ensure_open_parts()?;
            w.flush().map_err(|source| EncodeError::Io {
                path: path_str,
                source,
            })?;
            w.compressed_bytes_written()
        };
        self.compressed_bytes_written = comp_b;
        Ok(())
    }

    /// Finish any compression stream, flush and close the underlying file handle,
    /// and perform atomic replacement if enabled.
    pub fn close(&mut self) -> Result<(), EncodeError> {
        if self.closed {
            return Ok(());
        }
        let path_str = self.err_path();
        if let Some(w) = self.writer.take() {
            match w.finish() {
                Ok((_, raw_b, comp_b)) => {
                    self.bytes_written = raw_b;
                    self.compressed_bytes_written = comp_b;
                }
                Err(source) => {
                    if let Some(tp) = self.temp_path.take() {
                        let _ = fs::remove_file(tp);
                    }
                    self.closed = true;
                    return Err(EncodeError::Io {
                        path: path_str,
                        source,
                    });
                }
            }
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
        crate::test_support::remove_dir_recursive(&tmp_dir);
    }

    #[test]
    fn stream_writer_mid_batch_error_keeps_offsets_and_counts_synced() {
        let tmp_dir =
            std::env::temp_dir().join(format!("gribx_writer_miderr_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).unwrap();
        let out_path = tmp_dir.join("mid_err.grib2");
        let v1 = vec![250.0, 255.0, 260.0, 265.0, 270.0, 275.0];
        let v_inf = vec![250.0, f64::INFINITY, 260.0, 265.0, 270.0, 275.0];

        let make_spec = || {
            let mut s = Grib2EncodeSpec::default();
            s.parameter_category = 0;
            s.parameter_number = 0;
            s.type_of_first_fixed_surface = 100;
            s.scale_factor_of_first_fixed_surface = Some(0);
            s.scaled_value_of_first_fixed_surface = Some(50000);
            s.grid = GridSpec::RegularLl {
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
            s
        };

        let spec = make_spec();
        let pack = PackingSpec::Ccsds {
            bits_per_value: 16,
            decimal_scale_factor: 0,
            block_size: 32,
            rsi: 128,
            flags: crate::encode::DEFAULT_CCSDS_FLAGS,
        };
        let mut sw = GribStreamWriter::open(&out_path, false, true, true).unwrap();

        // Force two wavefronts (small wf=64 bytes): wave 1 writes job 0, wave 2 fails on job 1 (Inf)
        let jobs_fail = [
            EncodeJob::FromSpec {
                values: InputValues::F64(&v1),
                spec: &spec,
                packing: pack,
            },
            EncodeJob::FromSpec {
                values: InputValues::F64(&v_inf),
                spec: &spec,
                packing: pack,
            },
        ];
        let err = sw
            .write_jobs_grib2_with_progress(&jobs_fail, 64, false, None)
            .unwrap_err();
        assert!(matches!(err, EncodeError::InvalidParameter { .. }));
        assert_eq!(sw.message_count(), 1);
        assert_eq!(sw.jump_infos().len(), 1);
        assert_eq!(sw.jump_infos()[0].msg_index, 0);
        assert_eq!(sw.jump_infos()[0].msg_offset, 0);
        let first_len = sw.bytes_written();
        assert_eq!(sw.jump_infos()[0].msg_len, first_len);

        // Progress-callback failure on wave 1 after wave 1 is flushed must still leave state synced
        let jobs_ok = [
            EncodeJob::FromSpec {
                values: InputValues::F64(&v1),
                spec: &spec,
                packing: pack,
            },
            EncodeJob::FromSpec {
                values: InputValues::F64(&v1),
                spec: &spec,
                packing: pack,
            },
        ];
        let mut wave_calls = 0usize;
        let mut cb = |_done: usize, _raw: u64, _comp: u64| -> Result<(), EncodeError> {
            wave_calls += 1;
            if wave_calls == 1 {
                return Err(EncodeError::InvalidParameter {
                    msg: "synthetic progress failure".to_string(),
                });
            }
            Ok(())
        };
        let cb_err = sw
            .write_jobs_grib2_with_progress(&jobs_ok, 64, false, Some(&mut cb))
            .unwrap_err();
        assert!(matches!(cb_err, EncodeError::InvalidParameter { .. }));
        assert_eq!(sw.message_count(), 2);
        assert_eq!(sw.jump_infos().len(), 2);
        assert_eq!(sw.jump_infos()[1].msg_index, 1);
        assert_eq!(sw.jump_infos()[1].msg_offset, first_len);

        // GRIB1 chunk error after chunk 1 succeeds must also preserve state
        let mut g1_spec = Grib1EncodeSpec::default();
        g1_spec.indicator_of_parameter = 11;
        g1_spec.grid = spec.grid.clone();
        let g1_jobs = [
            Grib1StreamJob::FromSpec {
                values: InputValues::F64(&v1),
                spec: &g1_spec,
                packing: Grib1Packing::Simple,
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
            Grib1StreamJob::FromSpec {
                values: InputValues::F64(&v_inf),
                spec: &g1_spec,
                packing: Grib1Packing::Simple,
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        ];
        let g1_err = sw
            .write_jobs_grib1_with_progress(&g1_jobs, 1, None)
            .unwrap_err();
        assert!(matches!(g1_err, EncodeError::InvalidParameter { .. }));
        assert_eq!(sw.message_count(), 3);

        sw.close().unwrap();
        let gf = GribFile::open(&out_path).unwrap();
        assert_eq!(gf.submessages().len(), 3);
        assert_eq!(
            gf.submessages()[0].msg_offset as u64,
            sw.jump_infos()[0].msg_offset
        );
        assert_eq!(
            gf.submessages()[1].msg_offset as u64,
            sw.jump_infos()[1].msg_offset
        );
        crate::test_support::remove_dir_recursive(&tmp_dir);
    }

    #[test]
    fn stream_writer_collect_jump_info_preserves_pool_quantize() {
        use crate::encode::packing::{EncodeOptions, QuantizeConfig, QuantizeMode};
        use crate::encode::EncodePoolConfig;

        let tmp_dir =
            std::env::temp_dir().join(format!("gribx_sw_ji_quantize_{}", std::process::id()));
        fs::create_dir_all(&tmp_dir).unwrap();
        let path_no_ji = tmp_dir.join("no_ji.grib2");
        let path_with_ji = tmp_dir.join("with_ji.grib2");

        let mut spec = Grib2EncodeSpec::default();
        spec.discipline = 0;
        spec.parameter_category = 0;
        spec.parameter_number = 0;
        spec.year = 2024;
        spec.month = 6;
        spec.day = 1;
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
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
        let vals: Vec<f64> = (0..12)
            .map(|i| 273.123456 + (i as f64) * 1.111111)
            .collect();
        let pack = PackingSpec::Ccsds {
            bits_per_value: 24,
            decimal_scale_factor: 0,
            block_size: 32,
            rsi: 128,
            flags: crate::encode::DEFAULT_CCSDS_FLAGS,
        };
        let pool = EncodePoolConfig {
            num_threads: Some(1),
            wavefront_bytes: 1024 * 1024,
            default_options: EncodeOptions {
                quantize: QuantizeConfig {
                    quantize_bits: Some(8),
                    mode: QuantizeMode::RoundNearestEven,
                    ..QuantizeConfig::default()
                },
            },
        };

        let jobs = [
            EncodeJob::FromSpec {
                values: InputValues::F64(&vals),
                spec: &spec,
                packing: pack,
            },
            EncodeJob::FromSpec {
                values: InputValues::F64(&vals),
                spec: &spec,
                packing: pack,
            },
        ];

        let mut sw_no_ji = GribStreamWriter::open(&path_no_ji, false, false, true).unwrap();
        sw_no_ji
            .write_jobs_grib2_with_pool(&jobs, &pool, false, None)
            .unwrap();
        sw_no_ji.close().unwrap();

        let mut sw_with_ji = GribStreamWriter::open(&path_with_ji, false, true, true).unwrap();
        sw_with_ji
            .write_jobs_grib2_with_pool(&jobs, &pool, false, None)
            .unwrap();
        assert_eq!(sw_with_ji.jump_infos().len(), 2);
        assert_eq!(sw_with_ji.jump_infos()[0].msg_offset, 0);
        assert!(sw_with_ji.jump_infos()[1].msg_offset > 0);
        sw_with_ji.close().unwrap();

        assert_eq!(
            fs::read(&path_no_ji).unwrap(),
            fs::read(&path_with_ji).unwrap()
        );
        crate::test_support::remove_dir_recursive(&tmp_dir);
    }
}
