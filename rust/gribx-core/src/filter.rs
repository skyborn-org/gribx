//! O(1)-memory seek-based GRIB1/GRIB2 header scanner, `ecCodes grib_filter` rule
//! parser and O(1) `HashMap` equality-switch compiler, zero-decode parallel `pread`
//! pass-through writer, bounded-wavefront mutating/repack engine, and fast
//! `inspect_grib_headers` / `compare_grib_files` utilities.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};

use gribx_registry::time::{
    add_seconds_to_datetime, compute_validity_datetime, grib2_unit_to_seconds, step_unit_abbrev,
    step_unit_to_seconds,
};
use gribx_registry::{
    compute_g2_surface_level, resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields, Registry,
    StepValue,
};
use thiserror::Error;

use crate::bitstream::{
    signed1_opt, signed4, u16_be, u24_be, u32_be, u32_opt, u64_be, OutputSlice,
};
use crate::decode::{decode_submessage, decoded_value_count, DecodeOptions};
use crate::encode::sections::is_valueless_grib2_surface;
use crate::encode::template::{
    patch_sec4_fixed_surface_for_type_of_level, patch_sec4_vertical_tail,
    sec4_vertical_tail_needs_resize, TemplateOverrides,
};
use crate::encode::{
    append_spectral_complex_sections_5_6_7, append_spectral_ieee_sections_5_6_7,
    append_spectral_simple_sections_5_6_7, build_section0, classify_grib2_type_of_level,
    encode_from_template, encode_grib1_from_template, encode_grib1_message_with_packing,
    encode_signed1, encode_signed4, encode_surface_level, CompressedWriter, Grib1EncodeSpec,
    Grib1Packing, Grib1TemplateOverrides, Grib1TemplatePacking, Grib2LevelSurfaceKind, GridSpec,
    InputValues, OutputCompression, PackingSpec, DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS,
    DEFAULT_CCSDS_RSI,
};
use crate::error::{DecodeError, EncodeError, HeaderError};
use crate::grid::{read_grib1_pv_with_centre, GridInfo};
use crate::header::{
    extract_submessage_meta, matches_filter_scalar, scan_bytes, EvalVal as HeaderEvalVal,
    FilterMetaCache, FilterScalarValue, GribFile, SectionSpan, SubmessageRef,
};
use crate::pdt_ext::compute_grib2_pdt_layout;
use crate::progress::{ProgressMode, ProgressReporter, WriteProgress};

/// Default per-worker reusable I/O buffer size (1 MiB) for pass-through `pread` writing.
const PASSTHROUGH_BUF_BYTES: usize = 1024 * 1024;
/// BufWriter capacity per destination file (256 KiB).
const WRITER_BUF_BYTES: usize = 256 * 1024;
/// Prefetch window per message header scan (covers Section 0 + Sections 1..5 in 1 pread).
const SCAN_PREFETCH_BYTES: usize = 4096;
/// Sequential streaming BufReader capacity (4 MiB) to preserve OS/NFS sequential readahead.
const STREAM_READER_BUF_BYTES: usize = 4 * 1024 * 1024;
/// BufWriter capacity per destination file in single-pass streaming mode (128 KiB).
const STREAM_WRITER_BUF_BYTES: usize = 128 * 1024;
/// Maximum number of concurrently open destination writers in single-pass streaming LRU cache.
const MAX_OPEN_WRITERS: usize = 64;

/// Errors returned by filtering, repacking, inspecting, and comparing GRIB files.
#[derive(Debug, Error)]
pub enum FilterError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Header(#[from] HeaderError),
    #[error(transparent)]
    Decode(#[from] DecodeError),
    #[error(transparent)]
    Encode(#[from] EncodeError),
    #[error("filter rule parse error at line {line}, col {col}: {msg}")]
    RuleParse {
        line: usize,
        col: usize,
        msg: String,
    },
    #[error("invalid filter configuration: {msg}")]
    InvalidConfig { msg: String },
    #[error("unsupported filter operation: {msg}")]
    Unsupported { msg: String },
}

#[inline]
fn io_err(path: &Path, source: std::io::Error) -> FilterError {
    FilterError::Io {
        path: path.display().to_string(),
        source,
    }
}

/// Compact interned string symbol identifier.
pub type SymId = u32;

/// String interner for deduplicating repeated metadata values (`shortName`, `typeOfLevel`, etc.).
#[derive(Debug, Clone)]
pub struct KeyInterner {
    strings: Vec<String>,
    map: HashMap<String, SymId>,
}

impl Default for KeyInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyInterner {
    /// Create a new interner pre-populated with empty string (`0`) and `"unknown"` (`1`).
    pub fn new() -> Self {
        let mut out = Self {
            strings: Vec::with_capacity(64),
            map: HashMap::with_capacity(64),
        };
        out.intern("");
        out.intern("unknown");
        out
    }

    /// Intern `s` and return its compact [`SymId`].
    pub fn intern(&mut self, s: &str) -> SymId {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.strings.len() as SymId;
        let owned = s.to_string();
        self.strings.push(owned.clone());
        self.map.insert(owned, id);
        id
    }

    /// Resolve a [`SymId`] back to its string slice.
    #[inline]
    pub fn resolve(&self, id: SymId) -> &str {
        self.strings
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    /// Number of unique interned strings.
    #[inline]
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    /// Returns `true` if the interner holds no strings.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }
}

/// Compact representation of `startStep` / `endStep` without per-message heap strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StepKey {
    Int(i64),
    Text(SymId),
    Unavailable,
}

impl StepKey {
    #[inline]
    pub fn as_i64(self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(v),
            Self::Text(_) | Self::Unavailable => None,
        }
    }
}

/// Compact metadata record extracted during seek-based header scanning.
#[derive(Debug, Clone)]
pub struct FilterKeys {
    pub edition: u8,
    pub discipline: u8,
    pub parameter_category: u8,
    pub parameter_number: u8,
    pub bits_per_value: u8,
    pub drt_number: Option<u16>,
    pub sub_centre: i64,
    pub centre_code: i64,
    pub param_id: i64,
    pub data_date: i64,
    pub data_time: i64,
    pub validity_date: i64,
    pub validity_time: i64,
    pub level: f64,
    pub top_level: Option<i64>,
    pub bottom_level: Option<i64>,
    pub start_step: StepKey,
    pub end_step: StepKey,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub number_of_forecasts_in_ensemble: Option<i64>,
    pub is_cluster_pdt: bool,
    pub is_statistical: bool,
    pub number_of_points: usize,
    pub ni: Option<u32>,
    pub nj: Option<u32>,
    pub pv_present: i64,
    pub nlev: Option<i64>,
    pub number_of_grid_used: Option<i64>,
    pub number_of_grid_in_reference: Option<i64>,
    pub uuid_of_hgrid: Option<SymId>,
    pub uuid_of_vgrid: Option<SymId>,
    pub short_name: SymId,
    pub name: SymId,
    pub units: SymId,
    pub cf_var_name: SymId,
    pub type_of_level: SymId,
    pub grid_type: SymId,
    pub packing_type: SymId,
    pub centre: SymId,
    pub data_type: SymId,
    pub step_type: SymId,
    pub step_str: SymId,
    pub md5_grid_section: [u8; 16],
}

/// One indexed message/submessage produced by [`scan_file_filter_headers`].
#[derive(Debug, Clone)]
pub struct ScannedMessage {
    pub src_file_idx: u32,
    pub msg_index: usize,
    pub msg_offset: u64,
    pub msg_len: u64,
    pub sub_index: u32,
    pub is_multifield: bool,
    pub keys: FilterKeys,
}

/// Aggregated result of scanning one or more GRIB files.
#[derive(Debug, Clone)]
pub struct ScanResult {
    pub messages: Vec<ScannedMessage>,
    pub interner: KeyInterner,
    pub skipped_offsets: Vec<(u32, u64)>,
}

fn scan_grib_file_filter_headers(
    gf: &GribFile,
    src_file_idx: u32,
    reg: &Registry,
    prefer_local_concepts: bool,
    interner: &mut KeyInterner,
) -> (Vec<ScannedMessage>, Vec<u64>) {
    let subs = gf.submessages();
    let mut out = Vec::with_capacity(subs.len());
    let mut meta_cache = FilterMetaCache::new();
    for (i, sub) in subs.iter().enumerate() {
        let data = gf.submessage_bytes(i);
        let keys = if sub.edition == 1 {
            build_grib1_filter_keys(
                data,
                sub,
                reg,
                prefer_local_concepts,
                interner,
                &mut meta_cache,
            )
        } else {
            build_grib2_filter_keys(
                data,
                sub,
                reg,
                prefer_local_concepts,
                interner,
                &mut meta_cache,
            )
        };
        out.push(ScannedMessage {
            src_file_idx,
            msg_index: i,
            msg_offset: gf.logical_msg_offset(i) as u64,
            msg_len: sub.msg_len as u64,
            sub_index: sub.sub_index,
            is_multifield: false,
            keys,
        });
    }
    let mut start = 0usize;
    while start < out.len() {
        let off = out[start].msg_offset;
        let mut end = start + 1;
        while end < out.len() && out[end].msg_offset == off && out[end].sub_index > 0 {
            end += 1;
        }
        if end - start > 1 && subs[start].edition == 2 {
            for m in &mut out[start..end] {
                m.is_multifield = true;
            }
        }
        start = end;
    }
    let skipped = gf.skipped_offsets().iter().map(|&o| o as u64).collect();
    (out, skipped)
}

enum FilterSrc {
    File(File),
    Grib(GribFile),
}

impl FilterSrc {
    fn open(path: &Path) -> Result<Self, FilterError> {
        let file = File::open(path).map_err(|e| io_err(path, e))?;
        let mut head4 = [0u8; 4];
        let n4 = read_up_to_at(&file, &mut head4, 0).map_err(|e| io_err(path, e))?;
        if n4 >= 4 && &head4 == b"GRIB" {
            return Ok(Self::File(file));
        }
        let mut head512 = [0u8; 512];
        head512[..n4].copy_from_slice(&head4[..n4]);
        let n_rest = if n4 == 4 {
            read_up_to_at(&file, &mut head512[4..], 4).map_err(|e| io_err(path, e))?
        } else {
            0
        };
        let total = n4 + n_rest;
        if crate::archive::detect_container_kind_from_prefix(&head512[..total]).is_some() {
            drop(file);
            let gf = GribFile::open(path)?;
            return Ok(Self::Grib(gf));
        }
        Ok(Self::File(file))
    }

    fn read_exact_at(&self, dst: &mut [u8], offset: u64) -> std::io::Result<()> {
        match self {
            Self::File(f) => read_exact_at(f, dst, offset),
            Self::Grib(gf) => {
                let off = usize::try_from(offset).map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow")
                })?;
                if gf.read_logical_range(off, dst) {
                    Ok(())
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "unexpected EOF reading archive stream",
                    ))
                }
            }
        }
    }
}

/// Seek-based file scanner that reads only Section 0..=4 (plus the ~20-byte Section 5 header)
/// and seeks straight past Section 6/7 payloads to `msg_offset + msg_len`.
///
/// Never `mmap`s the file and keeps memory proportional only to message count (~128 B/msg).
pub fn scan_file_filter_headers(
    path: &Path,
    src_file_idx: u32,
    reg: &Registry,
    prefer_local_concepts: bool,
    skip_corrupted: bool,
    interner: &mut KeyInterner,
) -> Result<(Vec<ScannedMessage>, Vec<u64>), FilterError> {
    let mut file = File::open(path).map_err(|e| io_err(path, e))?;
    let file_len = file.metadata().map_err(|e| io_err(path, e))?.len();
    if file_len == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut head4 = [0u8; 4];
    let n4 = read_up_to_at(&file, &mut head4, 0).map_err(|e| io_err(path, e))?;
    if n4 < 4 || &head4 != b"GRIB" {
        let mut head512 = [0u8; 512];
        head512[..n4].copy_from_slice(&head4[..n4]);
        let n_rest = if n4 == 4 {
            read_up_to_at(&file, &mut head512[4..], 4).map_err(|e| io_err(path, e))?
        } else {
            0
        };
        let total = n4 + n_rest;
        if crate::archive::detect_container_kind_from_prefix(&head512[..total]).is_some() {
            drop(file);
            let gf = GribFile::open_with_options(path, skip_corrupted)?;
            return Ok(scan_grib_file_filter_headers(
                &gf,
                src_file_idx,
                reg,
                prefer_local_concepts,
                interner,
            ));
        }
    }

    if file_len < 8 {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut pos: u64 = 0;
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut search_buf: Vec<u8> = Vec::with_capacity(64 * 1024);
    let mut prefetch = [0u8; SCAN_PREFETCH_BYTES];
    let mut meta_cache = FilterMetaCache::new();

    while pos + 8 <= file_len {
        let want0 = ((file_len - pos) as usize).min(SCAN_PREFETCH_BYTES);
        let got0 =
            read_up_to_at(&file, &mut prefetch[..want0], pos).map_err(|e| io_err(path, e))?;
        let (msg_start, avail) = if got0 >= 8 && &prefetch[0..4] == b"GRIB" {
            (pos, got0)
        } else {
            let Some(found) = find_next_grib_magic(&mut file, pos, file_len, &mut search_buf)
                .map_err(|e| io_err(path, e))?
            else {
                break;
            };
            if found + 8 > file_len {
                break;
            }
            let want1 = ((file_len - found) as usize).min(SCAN_PREFETCH_BYTES);
            let got1 =
                read_up_to_at(&file, &mut prefetch[..want1], found).map_err(|e| io_err(path, e))?;
            if got1 < 8 || &prefetch[0..4] != b"GRIB" {
                pos = found + 4;
                continue;
            }
            (found, got1)
        };

        let pref = &prefetch[..avail];
        let edition = pref[7];
        match edition {
            1 => {
                let mut s0_head = [0u8; 8];
                s0_head.copy_from_slice(&pref[0..8]);
                match scan_one_grib1_seek(
                    &file,
                    msg_start,
                    file_len,
                    &s0_head,
                    pref,
                    src_file_idx,
                    out.len(),
                    reg,
                    prefer_local_concepts,
                    interner,
                    &mut meta_cache,
                    &mut scratch,
                )
                .map_err(|e| io_err(path, e))?
                {
                    Some((next_pos, scanned)) => {
                        out.push(scanned);
                        pos = next_pos;
                    }
                    None if skip_corrupted => {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    }
                    None => break,
                }
            }
            2 => {
                if avail < 16 || msg_start + 16 > file_len {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let total_len = u64_be(&pref[8..16]);
                if total_len < 20
                    || msg_start
                        .checked_add(total_len)
                        .is_none_or(|e| e > file_len)
                {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let saved_len = out.len();
                let ok = scan_one_grib2_seek(
                    &file,
                    msg_start,
                    total_len,
                    pref[6],
                    pref,
                    src_file_idx,
                    reg,
                    prefer_local_concepts,
                    interner,
                    &mut meta_cache,
                    &mut scratch,
                    &mut out,
                )
                .map_err(|e| io_err(path, e))?;
                if ok {
                    pos = msg_start + total_len;
                } else {
                    out.truncate(saved_len);
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                }
            }
            _ => {
                if skip_corrupted {
                    skipped.push(msg_start);
                }
                pos = msg_start + 4;
            }
        }
    }

    Ok((out, skipped))
}

/// Scan multiple GRIB files in parallel using Rayon, returning merged [`ScanResult`].
pub fn scan_files_filter_headers(
    paths: &[PathBuf],
    reg: &Registry,
    prefer_local_concepts: bool,
    skip_corrupted: bool,
    workers: Option<usize>,
) -> Result<ScanResult, FilterError> {
    if paths.is_empty() {
        return Ok(ScanResult {
            messages: Vec::new(),
            interner: KeyInterner::new(),
            skipped_offsets: Vec::new(),
        });
    }
    if paths.len() == 1 {
        let mut interner = KeyInterner::new();
        let (msgs, skips) = scan_file_filter_headers(
            &paths[0],
            0,
            reg,
            prefer_local_concepts,
            skip_corrupted,
            &mut interner,
        )?;
        let skipped_offsets = skips.into_iter().map(|off| (0u32, off)).collect();
        return Ok(ScanResult {
            messages: msgs,
            interner,
            skipped_offsets,
        });
    }

    let n_workers = effective_workers(workers).min(paths.len());
    let per_file = crate::parallel::run_in_thread_pool(
        n_workers,
        |msg| FilterError::InvalidConfig {
            msg: format!("failed to build Rayon scan pool: {msg}"),
        },
        || {
            crate::parallel::par_try_collect(paths.len(), 1, |idx| {
                let mut local_interner = KeyInterner::new();
                let (msgs, skips) = scan_file_filter_headers(
                    &paths[idx],
                    idx as u32,
                    reg,
                    prefer_local_concepts,
                    skip_corrupted,
                    &mut local_interner,
                )?;
                Ok((idx as u32, local_interner, msgs, skips))
            })
        },
    )?;

    let mut global_interner = KeyInterner::new();
    let total_msgs: usize = per_file.iter().map(|(_, _, m, _)| m.len()).sum();
    let mut all_msgs = Vec::with_capacity(total_msgs);
    let mut skipped_offsets = Vec::new();

    for (file_idx, local_interner, mut msgs, skips) in per_file {
        let remap: Vec<SymId> = local_interner
            .strings
            .iter()
            .map(|s| global_interner.intern(s))
            .collect();
        for mut m in msgs.drain(..) {
            m.msg_index = all_msgs.len();
            remap_filter_keys(&mut m.keys, &remap);
            all_msgs.push(m);
        }
        for off in skips {
            skipped_offsets.push((file_idx, off));
        }
    }

    Ok(ScanResult {
        messages: all_msgs,
        interner: global_interner,
        skipped_offsets,
    })
}

fn remap_filter_keys(k: &mut FilterKeys, remap: &[SymId]) {
    let r = |id: SymId| -> SymId { remap.get(id as usize).copied().unwrap_or(id) };
    k.uuid_of_hgrid = k.uuid_of_hgrid.map(r);
    k.uuid_of_vgrid = k.uuid_of_vgrid.map(r);
    k.short_name = r(k.short_name);
    k.name = r(k.name);
    k.units = r(k.units);
    k.cf_var_name = r(k.cf_var_name);
    k.type_of_level = r(k.type_of_level);
    k.grid_type = r(k.grid_type);
    k.packing_type = r(k.packing_type);
    k.centre = r(k.centre);
    k.data_type = r(k.data_type);
    k.step_type = r(k.step_type);
    k.step_str = r(k.step_str);
    if let StepKey::Text(id) = k.start_step {
        k.start_step = StepKey::Text(r(id));
    }
    if let StepKey::Text(id) = k.end_step {
        k.end_step = StepKey::Text(r(id));
    }
}

fn find_next_grib_magic(
    file: &mut File,
    start_pos: u64,
    file_len: u64,
    buf: &mut Vec<u8>,
) -> std::io::Result<Option<u64>> {
    if start_pos + 4 > file_len {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(start_pos))?;
    let mut head = [0u8; 4];
    file.read_exact(&mut head)?;
    if &head == b"GRIB" {
        return Ok(Some(start_pos));
    }

    // Fallback: scan forward in 64 KiB chunks with 3-byte overlap.
    const CHUNK: usize = 64 * 1024;
    buf.resize(CHUNK, 0);
    let mut cursor = start_pos;
    let mut carry = [0u8; 3];
    let mut carry_len = 0usize;

    file.seek(SeekFrom::Start(cursor))?;
    while cursor < file_len {
        let to_read = ((file_len - cursor) as usize).min(CHUNK - carry_len);
        if to_read == 0 {
            break;
        }
        buf[..carry_len].copy_from_slice(&carry[..carry_len]);
        let n = file.read(&mut buf[carry_len..carry_len + to_read])?;
        if n == 0 {
            break;
        }
        let total = carry_len + n;
        if let Some(rel) = buf[..total].windows(4).position(|w| w == b"GRIB") {
            let found = cursor - (carry_len as u64) + (rel as u64);
            return Ok(Some(found));
        }
        if total >= 3 {
            carry.copy_from_slice(&buf[total - 3..total]);
            carry_len = 3;
        } else {
            carry[..total].copy_from_slice(&buf[..total]);
            carry_len = total;
        }
        cursor += n as u64;
    }
    Ok(None)
}

#[expect(
    clippy::too_many_arguments,
    reason = "GRIB1 seek scanner passes file handle, byte offsets, registry, interner, and metadata cache without extra allocations"
)]
fn scan_one_grib1_seek(
    file: &File,
    msg_start: u64,
    file_len: u64,
    s0_head: &[u8; 8],
    pref: &[u8],
    src_file_idx: u32,
    msg_index: usize,
    reg: &Registry,
    prefer_local_concepts: bool,
    interner: &mut KeyInterner,
    meta_cache: &mut FilterMetaCache,
    scratch: &mut Vec<u8>,
) -> std::io::Result<Option<(u64, ScannedMessage)>> {
    let raw_tlen = u24_be(&s0_head[4..7]);
    let mut cursor = msg_start + 8;
    scratch.clear();

    // Section 1
    if cursor + 3 > file_len {
        return Ok(None);
    }
    let mut len_buf = [0u8; 3];
    read_window_at(file, msg_start, pref, cursor, &mut len_buf)?;
    let sec1_len = u24_be(&len_buf);
    if sec1_len < 28 || cursor + (sec1_len as u64) > file_len {
        return Ok(None);
    }
    let s1_off = scratch.len();
    scratch.resize(s1_off + sec1_len, 0);
    scratch[s1_off..s1_off + 3].copy_from_slice(&len_buf);
    read_window_at(
        file,
        msg_start,
        pref,
        cursor + 3,
        &mut scratch[s1_off + 3..s1_off + sec1_len],
    )?;
    let sec1_span = SectionSpan {
        offset: s1_off,
        len: sec1_len,
    };
    let flags = scratch[s1_off + 7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len as u64;

    // Section 2 (GDS)
    let mut sec2_span = None;
    let mut md5_gds = [0u8; 16];
    if has_sec2 {
        if cursor + 3 > file_len {
            return Ok(None);
        }
        read_window_at(file, msg_start, pref, cursor, &mut len_buf)?;
        let sec2_len = u24_be(&len_buf);
        if sec2_len < 6 || cursor + (sec2_len as u64) > file_len {
            return Ok(None);
        }
        let s2_off = scratch.len();
        scratch.resize(s2_off + sec2_len, 0);
        scratch[s2_off..s2_off + 3].copy_from_slice(&len_buf);
        read_window_at(
            file,
            msg_start,
            pref,
            cursor + 3,
            &mut scratch[s2_off + 3..s2_off + sec2_len],
        )?;
        md5_gds = crate::header::compute_grid_section_md5(&scratch[s2_off..s2_off + sec2_len]);
        sec2_span = Some(SectionSpan {
            offset: s2_off,
            len: sec2_len,
        });
        cursor += sec2_len as u64;
    }

    // Section 3 (BMS): read ONLY 3-byte length, then skip past bitmap payload.
    if has_sec3 {
        if cursor + 3 > file_len {
            return Ok(None);
        }
        read_window_at(file, msg_start, pref, cursor, &mut len_buf)?;
        let sec3_len = u24_be(&len_buf);
        if sec3_len < 6 || cursor + (sec3_len as u64) > file_len {
            return Ok(None);
        }
        cursor += sec3_len as u64;
    }

    // Section 4 (BDS): read ONLY first 14 bytes (for GRIBEX >16 MiB length + packing flags),
    // then jump straight to `7777` trailer!
    if cursor + 11 > file_len {
        return Ok(None);
    }
    let s4_read_len = 14usize.min((file_len - cursor) as usize);
    let s4_off = scratch.len();
    scratch.resize(s4_off + s4_read_len, 0);
    read_window_at(
        file,
        msg_start,
        pref,
        cursor,
        &mut scratch[s4_off..s4_off + s4_read_len],
    )?;

    let coded_sec4_len = u24_be(&scratch[s4_off..s4_off + 3]);
    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
        let Some(t) = (raw_tlen & 0x7f_ffff)
            .checked_mul(120)
            .and_then(|v| v.checked_sub(coded_sec4_len))
            .and_then(|v| v.checked_add(4))
        else {
            return Ok(None);
        };
        t
    } else {
        raw_tlen
    };
    let Some(msg_end) = (actual_total >= 40)
        .then(|| msg_start.checked_add(actual_total as u64))
        .flatten()
    else {
        return Ok(None);
    };
    if msg_end > file_len {
        return Ok(None);
    }
    let actual_sec4_len = (msg_end - 4).checked_sub(cursor);
    if actual_sec4_len.is_none_or(|l| l < 11) {
        return Ok(None);
    }

    // Read the 4-byte `7777` end marker directly via pread/window.
    let mut trailer = [0u8; 4];
    read_window_at(file, msg_start, pref, msg_end - 4, &mut trailer)?;
    if &trailer != b"7777" {
        return Ok(None);
    }

    let sec4_span = SectionSpan {
        offset: s4_off,
        len: s4_read_len,
    };
    let sub = SubmessageRef {
        msg_offset: msg_start as usize,
        msg_len: actual_total,
        sub_index: 0,
        edition: 1,
        discipline: 0,
        sections: [
            None,
            Some(sec1_span),
            sec2_span,
            None,
            Some(sec4_span),
            None,
            None,
            None,
        ],
        md5_grid_section: md5_gds,
    };

    let keys = build_grib1_filter_keys(
        scratch,
        &sub,
        reg,
        prefer_local_concepts,
        interner,
        meta_cache,
    );

    Ok(Some((
        msg_end,
        ScannedMessage {
            src_file_idx,
            msg_index,
            msg_offset: msg_start,
            msg_len: actual_total as u64,
            sub_index: 0,
            is_multifield: false,
            keys,
        },
    )))
}

#[expect(
    clippy::too_many_arguments,
    reason = "GRIB2 seek scanner passes file handle, byte offsets, discipline, registry, interner, and metadata cache"
)]
fn scan_one_grib2_seek(
    file: &File,
    msg_start: u64,
    total_len: u64,
    discipline: u8,
    pref: &[u8],
    src_file_idx: u32,
    reg: &Registry,
    prefer_local_concepts: bool,
    interner: &mut KeyInterner,
    meta_cache: &mut FilterMetaCache,
    scratch: &mut Vec<u8>,
    out: &mut Vec<ScannedMessage>,
) -> std::io::Result<bool> {
    let msg_end = msg_start + total_len;
    let body_end = msg_end - 4;
    let mut cursor = msg_start + 16;

    scratch.clear();
    let mut sec1_opt: Option<SectionSpan> = None;
    let mut sec2_opt: Option<SectionSpan> = None;
    let mut sec3_opt: Option<SectionSpan> = None;
    let mut sec4_opt: Option<SectionSpan> = None;
    let mut sec5_opt: Option<SectionSpan> = None;
    let mut md5_gds = [0u8; 16];
    let mut sub_index: u32 = 0;
    let first_out_idx = out.len();

    let mut hdr = [0u8; 5];
    while cursor < body_end {
        if cursor + 5 > body_end {
            return Ok(false);
        }
        read_window_at(file, msg_start, pref, cursor, &mut hdr)?;
        let sec_len = u32_be(&hdr[0..4]) as usize;
        let sec_num = hdr[4];
        if sec_len < 5 || cursor + (sec_len as u64) > body_end {
            return Ok(false);
        }

        match sec_num {
            1..=4 => {
                let off = scratch.len();
                scratch.resize(off + sec_len, 0);
                scratch[off..off + 5].copy_from_slice(&hdr);
                if sec_len > 5 {
                    read_window_at(
                        file,
                        msg_start,
                        pref,
                        cursor + 5,
                        &mut scratch[off + 5..off + sec_len],
                    )?;
                }
                let span = SectionSpan {
                    offset: off,
                    len: sec_len,
                };
                match sec_num {
                    1 => {
                        sec1_opt = Some(span);
                        sec2_opt = None;
                        sec3_opt = None;
                        sec4_opt = None;
                        sec5_opt = None;
                        md5_gds = [0u8; 16];
                    }
                    2 => {
                        sec2_opt = Some(span);
                        sec4_opt = None;
                        sec5_opt = None;
                    }
                    3 => {
                        sec3_opt = Some(span);
                        md5_gds =
                            crate::header::compute_grid_section_md5(&scratch[off..off + sec_len]);
                        sec4_opt = None;
                        sec5_opt = None;
                    }
                    4 => {
                        sec4_opt = Some(span);
                        sec5_opt = None;
                    }
                    _ => unreachable!(),
                }
                cursor += sec_len as u64;
            }
            5 => {
                // Only need up to 32 bytes of Section 5 (DRT + bitsPerValue) — skip any remainder.
                let read_len = sec_len.min(32);
                let off = scratch.len();
                scratch.resize(off + read_len, 0);
                scratch[off..off + 5].copy_from_slice(&hdr);
                if read_len > 5 {
                    read_window_at(
                        file,
                        msg_start,
                        pref,
                        cursor + 5,
                        &mut scratch[off + 5..off + read_len],
                    )?;
                }
                sec5_opt = Some(SectionSpan {
                    offset: off,
                    len: read_len,
                });
                cursor += sec_len as u64;
            }
            6 | 7 => {
                if sec_num == 7 && (sec1_opt.is_none() || sec3_opt.is_none() || sec4_opt.is_none())
                {
                    return Ok(false);
                }
                // Skip straight past Section 6/7 payload without reading a single byte!
                cursor += sec_len as u64;
                if sec_num == 6 {
                    continue;
                }

                let sub = SubmessageRef {
                    msg_offset: msg_start as usize,
                    msg_len: total_len as usize,
                    sub_index,
                    edition: 2,
                    discipline,
                    sections: [
                        None, sec1_opt, sec2_opt, sec3_opt, sec4_opt, sec5_opt, None, None,
                    ],
                    md5_grid_section: md5_gds,
                };
                let keys = build_grib2_filter_keys(
                    scratch,
                    &sub,
                    reg,
                    prefer_local_concepts,
                    interner,
                    meta_cache,
                );
                out.push(ScannedMessage {
                    src_file_idx,
                    msg_index: out.len(),
                    msg_offset: msg_start,
                    msg_len: total_len,
                    sub_index,
                    is_multifield: false,
                    keys,
                });
                sub_index += 1;
            }
            _ => return Ok(false),
        }
    }

    if cursor != body_end || sub_index == 0 {
        return Ok(false);
    }

    let mut trailer = [0u8; 4];
    read_window_at(file, msg_start, pref, msg_end - 4, &mut trailer)?;
    if &trailer != b"7777" {
        return Ok(false);
    }

    if sub_index > 1 {
        for m in &mut out[first_out_idx..] {
            m.is_multifield = true;
        }
    }
    Ok(true)
}

#[inline]
fn is_grib1_split_level(indicator_of_type_of_level: u8) -> bool {
    matches!(
        indicator_of_type_of_level,
        101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141
    )
}

#[inline]
fn compute_grib2_surface_level(
    surf_type: u8,
    scale_factor: Option<i64>,
    scaled_value: Option<i64>,
    production_status: i64,
) -> Option<f64> {
    if surf_type == 255 {
        return None;
    }
    Some(
        compute_g2_surface_level(
            Some(i64::from(surf_type)),
            scale_factor,
            scaled_value,
            production_status,
        )
        .0,
    )
}

fn build_grib1_filter_keys(
    data: &[u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    interner: &mut KeyInterner,
    meta_cache: &mut FilterMetaCache,
) -> FilterKeys {
    let meta = meta_cache.extract_meta(data, sub, reg, prefer_local_concepts);
    let s1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let (centre_code, param_cat, param_num, top_level, bottom_level) = if s1.len() >= 12 {
        let indicator_of_type_of_level = s1[9];
        let (top, bottom) = if is_grib1_split_level(indicator_of_type_of_level) {
            (
                (s1[10] != 0xff).then_some(s1[10] as i64),
                (s1[11] != 0xff).then_some(s1[11] as i64),
            )
        } else {
            let lvl = u16_be(&s1[10..12]);
            let l = (lvl != 0xffff).then_some(lvl as i64);
            (l, l)
        };
        (s1[4] as i64, s1[3], s1[8], top, bottom)
    } else {
        (0, 0, 0, None, None)
    };

    let is_statistical = s1.len() >= 21 && matches!(s1[20], 2..=5);

    build_filter_keys(
        &meta,
        0,
        param_cat,
        param_num,
        centre_code,
        top_level,
        bottom_level,
        is_statistical,
        sub.md5_grid_section,
        interner,
    )
}

#[inline]
fn build_grib2_filter_keys(
    data: &[u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    interner: &mut KeyInterner,
    meta_cache: &mut FilterMetaCache,
) -> FilterKeys {
    let meta = meta_cache.extract_meta(data, sub, reg, prefer_local_concepts);
    let s1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let s4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);
    let centre_code = if s1.len() >= 7 {
        u16_be(&s1[5..7]) as i64
    } else {
        0
    };
    let ps = if s1.len() >= 20 { s1[19] as i64 } else { 0 };
    let param_cat = if s4.len() >= 10 { s4[9] } else { 0 };
    let param_num = if s4.len() >= 11 { s4[10] } else { 0 };
    let pdt_layout = compute_grib2_pdt_layout(s4).ok();
    let is_statistical = pdt_layout.is_some_and(|layout| layout.stat_pos.is_some());
    let bottom_level = pdt_layout
        .and_then(|layout| layout.surf_pos)
        .filter(|&pos| pos + 12 <= s4.len())
        .and_then(|pos| {
            let t2 = s4[pos + 6];
            let sf2 = signed1_opt(s4[pos + 7]);
            let sv2 = u32_opt(&s4[pos + 8..pos + 12]);
            compute_grib2_surface_level(t2, sf2, sv2, ps).map(|v| v.round() as i64)
        });

    build_filter_keys(
        &meta,
        sub.discipline,
        param_cat,
        param_num,
        centre_code,
        Some(meta.top_level.round() as i64),
        bottom_level,
        is_statistical,
        sub.md5_grid_section,
        interner,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "populates interned filter key map directly from parsed GRIB metadata fields and optional level/MD5 attributes"
)]
fn build_filter_keys(
    meta: &crate::header::SubmessageMeta,
    discipline: u8,
    parameter_category: u8,
    parameter_number: u8,
    centre_code: i64,
    top_level: Option<i64>,
    bottom_level: Option<i64>,
    is_statistical: bool,
    md5_bytes: [u8; 16],
    interner: &mut KeyInterner,
) -> FilterKeys {
    let r = &meta.resolved;
    let start_step = match &r.start_step {
        StepValue::Int(v) => StepKey::Int(*v),
        StepValue::Text(s) => StepKey::Text(interner.intern(s)),
        StepValue::Unavailable => StepKey::Unavailable,
    };
    let end_step = match &r.end_step {
        StepValue::Int(v) => StepKey::Int(*v),
        StepValue::Text(s) => StepKey::Text(interner.intern(s)),
        StepValue::Unavailable => StepKey::Unavailable,
    };
    let step_str_id = interner.intern(&crate::header::format_step_range(
        &r.start_step,
        &r.end_step,
    ));

    let (uuid_of_hgrid, number_of_grid_used, number_of_grid_in_reference) =
        match meta.grid.projection.as_ref() {
            Some(crate::projections::ProjectionGrid::Unstructured(u)) => (
                Some(interner.intern(&u.uuid_hex())),
                Some(i64::from(u.number_of_grid_used)),
                Some(i64::from(u.number_of_grid_in_reference)),
            ),
            _ => (None, None, None),
        };
    let nlev = meta
        .gen_vert_height_coords
        .and_then(|gv| gv.nlev.is_finite().then_some(gv.nlev.round() as i64));
    let uuid_of_vgrid = meta
        .gen_vert_height_coords
        .as_ref()
        .map(|gv| interner.intern(&gv.uuid_hex()));

    FilterKeys {
        edition: r.edition,
        discipline,
        parameter_category,
        parameter_number,
        bits_per_value: meta.bits_per_value,
        drt_number: meta.drt_number,
        sub_centre: r.sub_centre,
        centre_code,
        param_id: r.param_id,
        data_date: r.data_date,
        data_time: r.data_time,
        validity_date: r.validity_date,
        validity_time: r.validity_time,
        level: r.level,
        top_level,
        bottom_level,
        start_step,
        end_step,
        number: meta.number,
        total_number: meta.total_number,
        number_of_forecasts_in_ensemble: match meta.specialized_pdt.as_ref() {
            Some(crate::pdt_ext::SpecializedPdtInfo::Cluster(cl)) => {
                Some(i64::from(cl.number_of_forecasts_in_ensemble))
            }
            _ => meta.total_number,
        },
        is_cluster_pdt: matches!(
            meta.specialized_pdt.as_ref(),
            Some(crate::pdt_ext::SpecializedPdtInfo::Cluster(_))
        ),
        is_statistical,
        number_of_points: meta.grid.number_of_points,
        ni: meta.grid.ni,
        nj: meta.grid.nj,
        pv_present: i64::from(meta.pv_present()),
        nlev,
        number_of_grid_used,
        number_of_grid_in_reference,
        uuid_of_hgrid,
        uuid_of_vgrid,
        short_name: interner.intern(&r.short_name),
        name: interner.intern(&r.name),
        units: interner.intern(&r.units),
        cf_var_name: interner.intern(&r.cf_var_name),
        type_of_level: interner.intern(&r.type_of_level),
        grid_type: interner.intern(&meta.grid.grid_type),
        packing_type: interner.intern(&meta.packing_type),
        centre: interner.intern(&r.centre),
        data_type: interner.intern(&r.data_type),
        step_type: interner.intern(&r.step_type),
        step_str: step_str_id,
        md5_grid_section: md5_bytes,
    }
}

// ---------------------------------------------------------------------------
// Rule AST, Lexer, Parser & O(1) Equality-Switch Compiler
// ---------------------------------------------------------------------------

/// Literal value in a filter expression or `set` statement.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
}

/// Programmatic filter value for [`WhereClause`] and [`FilterConfig`].
#[derive(Debug, Clone, PartialEq)]
pub enum FilterValue {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
}

impl From<i64> for FilterValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}
impl From<i32> for FilterValue {
    fn from(v: i32) -> Self {
        Self::Int(v as i64)
    }
}
impl From<f64> for FilterValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}
impl From<&str> for FilterValue {
    fn from(v: &str) -> Self {
        Self::Str(v.to_string())
    }
}
impl From<String> for FilterValue {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl From<bool> for FilterValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl FilterValue {
    fn to_literal(&self) -> Literal {
        match self {
            Self::Int(v) => Literal::Int(*v),
            Self::Float(v) => Literal::Float(*v),
            Self::Str(s) => Literal::Str(s.clone()),
            Self::Bool(b) => Literal::Bool(*b),
        }
    }
}

/// Comparison operator supported in `grib_filter` rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Parsed filter boolean expression AST.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Cmp {
        key: String,
        op: CmpOp,
        val: Literal,
    },
    CmpKey {
        lhs: String,
        op: CmpOp,
        rhs: String,
    },
    MarsIn {
        key: String,
        negate: bool,
        choices: Vec<FilterScalarValue>,
    },
    Truthy(String),
    Defined(String),
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Bool(bool),
}

/// Right-hand side of a `set key = <value>;` statement.
#[derive(Debug, Clone, PartialEq)]
pub enum SetValue {
    Literal(Literal),
    Key(String),
    Template(String),
}

/// Parsed `ecCodes grib_filter` statement AST.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    If {
        branches: Vec<(Expr, Vec<Stmt>)>,
        else_branch: Option<Vec<Stmt>>,
    },
    Set {
        key: String,
        value: SetValue,
    },
    Write {
        template: Option<String>,
        append: bool,
    },
    Print {
        template: String,
    },
    Skip,
}

/// Programmatic `where` filter clause for [`FilterConfig`].
#[derive(Debug, Clone, PartialEq)]
pub enum WhereClause {
    Cmp {
        key: String,
        op: CmpOp,
        value: FilterValue,
    },
    Expr(String),
}

impl WhereClause {
    pub fn eq(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Eq,
            value: value.into(),
        }
    }
    pub fn ne(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Ne,
            value: value.into(),
        }
    }
    pub fn lt(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Lt,
            value: value.into(),
        }
    }
    pub fn le(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Le,
            value: value.into(),
        }
    }
    pub fn gt(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Gt,
            value: value.into(),
        }
    }
    pub fn ge(key: impl Into<String>, value: impl Into<FilterValue>) -> Self {
        Self::Cmp {
            key: key.into(),
            op: CmpOp::Ge,
            value: value.into(),
        }
    }
    pub fn expr(raw: impl Into<String>) -> Self {
        Self::Expr(raw.into())
    }
}

/// Programmatic configuration for `grib_filter`-style filtering, splitting, and repacking.
#[derive(Debug, Clone)]
pub struct FilterConfig {
    pub where_clauses: Vec<WhereClause>,
    pub set_keys: Vec<(String, FilterValue)>,
    pub output_template: Option<String>,
    pub packing: Option<String>,
    pub bits_per_value: Option<u8>,
    pub decimal_scale_factor: Option<i16>,
    pub atomic: bool,
    pub workers: Option<usize>,
    pub append: bool,
    pub compression: Option<String>,
    pub compression_level: Option<i32>,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            where_clauses: Vec::new(),
            set_keys: Vec::new(),
            output_template: None,
            packing: None,
            bits_per_value: None,
            decimal_scale_factor: None,
            atomic: true,
            workers: None,
            append: false,
            compression: None,
            compression_level: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TokKind {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    LParen,
    RParen,
    LBrace,
    RBrace,
    Semi,
    EqEq,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Bang,
    Comma,
    Slash,
}

#[derive(Debug, Clone)]
struct Tok {
    kind: TokKind,
    line: usize,
    col: usize,
    start: usize,
    end: usize,
}

fn tokenize_filter(src: &str) -> Result<Vec<Tok>, FilterError> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut toks = Vec::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            col += 1;
            continue;
        }
        // `#` line comment
        if b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // `//` line comment
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        let start_col = col;
        match b {
            b'(' => {
                toks.push(Tok {
                    kind: TokKind::LParen,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b')' => {
                toks.push(Tok {
                    kind: TokKind::RParen,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b'{' => {
                toks.push(Tok {
                    kind: TokKind::LBrace,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b'}' => {
                toks.push(Tok {
                    kind: TokKind::RBrace,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b';' => {
                toks.push(Tok {
                    kind: TokKind::Semi,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b',' => {
                toks.push(Tok {
                    kind: TokKind::Comma,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b'/' => {
                toks.push(Tok {
                    kind: TokKind::Slash,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 1,
                });
                i += 1;
                col += 1;
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok {
                        kind: TokKind::EqEq,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 2,
                    });
                    i += 2;
                    col += 2;
                } else {
                    toks.push(Tok {
                        kind: TokKind::Eq,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 1,
                    });
                    i += 1;
                    col += 1;
                }
            }
            b'!' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok {
                        kind: TokKind::Ne,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 2,
                    });
                    i += 2;
                    col += 2;
                } else {
                    toks.push(Tok {
                        kind: TokKind::Bang,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 1,
                    });
                    i += 1;
                    col += 1;
                }
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok {
                        kind: TokKind::Le,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 2,
                    });
                    i += 2;
                    col += 2;
                } else {
                    toks.push(Tok {
                        kind: TokKind::Lt,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 1,
                    });
                    i += 1;
                    col += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    toks.push(Tok {
                        kind: TokKind::Ge,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 2,
                    });
                    i += 2;
                    col += 2;
                } else {
                    toks.push(Tok {
                        kind: TokKind::Gt,
                        line,
                        col: start_col,
                        start: i,
                        end: i + 1,
                    });
                    i += 1;
                    col += 1;
                }
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                toks.push(Tok {
                    kind: TokKind::AndAnd,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 2,
                });
                i += 2;
                col += 2;
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                toks.push(Tok {
                    kind: TokKind::OrOr,
                    line,
                    col: start_col,
                    start: i,
                    end: i + 2,
                });
                i += 2;
                col += 2;
            }
            b'"' | b'\'' => {
                let tok_start = i;
                let quote = b;
                i += 1;
                col += 1;
                let mut out = String::new();
                let mut closed = false;
                while i < bytes.len() {
                    let ch = bytes[i];
                    if ch == quote {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if ch == b'\\' && i + 1 < bytes.len() {
                        let Some(esc_char) = src[i + 1..].chars().next() else {
                            break;
                        };
                        i += 1 + esc_char.len_utf8();
                        match esc_char {
                            'n' => {
                                col += 2;
                                out.push('\n');
                            }
                            't' => {
                                col += 2;
                                out.push('\t');
                            }
                            'r' => {
                                col += 2;
                                out.push('\r');
                            }
                            '\\' => {
                                col += 2;
                                out.push('\\');
                            }
                            '"' => {
                                col += 2;
                                out.push('"');
                            }
                            '\'' => {
                                col += 2;
                                out.push('\'');
                            }
                            '\n' => {
                                line += 1;
                                col = 1;
                                out.push('\\');
                                out.push('\n');
                            }
                            other => {
                                col += 2;
                                out.push('\\');
                                out.push(other);
                            }
                        }
                        continue;
                    }
                    let s = &src[i..];
                    let Some(ch_char) = s.chars().next() else {
                        break;
                    };
                    if ch_char == '\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    out.push(ch_char);
                    i += ch_char.len_utf8();
                }
                if !closed {
                    return Err(FilterError::RuleParse {
                        line,
                        col: start_col,
                        msg: "unterminated string literal".to_string(),
                    });
                }
                toks.push(Tok {
                    kind: TokKind::Str(out),
                    line,
                    col: start_col,
                    start: tok_start,
                    end: i,
                });
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                        return Err(FilterError::RuleParse {
                            line,
                            col: start_col,
                            msg: "unexpected '-'".to_string(),
                        });
                    }
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let mut is_float = false;
                if i < bytes.len()
                    && bytes[i] == b'.'
                    && i + 1 < bytes.len()
                    && bytes[i + 1].is_ascii_digit()
                {
                    is_float = true;
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                    is_float = true;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let lex = &src[start..i];
                col += i - start;
                if is_float {
                    let v = lex.parse::<f64>().map_err(|_| FilterError::RuleParse {
                        line,
                        col: start_col,
                        msg: format!("invalid float literal '{lex}'"),
                    })?;
                    toks.push(Tok {
                        kind: TokKind::Float(v),
                        line,
                        col: start_col,
                        start,
                        end: i,
                    });
                } else {
                    // Always base-10 so `0600` parses as decimal `600`.
                    let v = lex.parse::<i64>().map_err(|_| FilterError::RuleParse {
                        line,
                        col: start_col,
                        msg: format!("invalid integer literal '{lex}'"),
                    })?;
                    toks.push(Tok {
                        kind: TokKind::Int(v),
                        line,
                        col: start_col,
                        start,
                        end: i,
                    });
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
                {
                    i += 1;
                }
                let ident = src[start..i].to_string();
                col += i - start;
                toks.push(Tok {
                    kind: TokKind::Ident(ident),
                    line,
                    col: start_col,
                    start,
                    end: i,
                });
            }
            other => {
                let bad_ch = src[i..].chars().next().unwrap_or(other as char);
                return Err(FilterError::RuleParse {
                    line,
                    col: start_col,
                    msg: format!("unexpected character '{bad_ch}'"),
                });
            }
        }
    }

    Ok(toks)
}

struct Parser<'a> {
    src: &'a str,
    toks: Vec<Tok>,
    pos: usize,
    allow_where_shorthand: bool,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn err_here(&self, msg: impl Into<String>) -> FilterError {
        if let Some(t) = self.peek() {
            FilterError::RuleParse {
                line: t.line,
                col: t.col,
                msg: msg.into(),
            }
        } else if let Some(last) = self.toks.last() {
            FilterError::RuleParse {
                line: last.line,
                col: last.col,
                msg: msg.into(),
            }
        } else {
            FilterError::RuleParse {
                line: 1,
                col: 1,
                msg: msg.into(),
            }
        }
    }

    fn expect_ident(&mut self, expected: &str) -> Result<(), FilterError> {
        match self.peek() {
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) if s == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(self.err_here(format!("expected '{expected}'"))),
        }
    }

    fn expect_kind(
        &mut self,
        check: impl Fn(&TokKind) -> bool,
        label: &str,
    ) -> Result<Tok, FilterError> {
        match self.peek() {
            Some(t) if check(&t.kind) => {
                let out = t.clone();
                self.pos += 1;
                Ok(out)
            }
            _ => Err(self.err_here(format!("expected {label}"))),
        }
    }

    fn eat_semi(&mut self) {
        while matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::Semi,
                ..
            })
        ) {
            self.pos += 1;
        }
    }

    fn parse_stmts(&mut self, stop_at_rbrace: bool) -> Result<Vec<Stmt>, FilterError> {
        let mut stmts = Vec::new();
        loop {
            self.eat_semi();
            match self.peek() {
                None => {
                    if stop_at_rbrace {
                        return Err(self.err_here("unexpected EOF, expected '}'"));
                    }
                    break;
                }
                Some(Tok {
                    kind: TokKind::RBrace,
                    ..
                }) => {
                    if stop_at_rbrace {
                        self.pos += 1;
                        break;
                    }
                    return Err(self.err_here("unexpected '}'"));
                }
                Some(Tok {
                    kind: TokKind::Ident(kw),
                    ..
                }) => match kw.as_str() {
                    "if" => stmts.push(self.parse_if()?),
                    "set" => stmts.push(self.parse_set()?),
                    "write" => stmts.push(self.parse_write(false)?),
                    "append" => stmts.push(self.parse_write(true)?),
                    "print" => stmts.push(self.parse_print()?),
                    "skip" => {
                        self.pos += 1;
                        self.eat_semi();
                        stmts.push(Stmt::Skip);
                    }
                    "transient" => {
                        self.pos += 1;
                        // Optional `transient key = val;` treated like `set`
                        stmts.push(self.parse_set_body()?);
                    }
                    other => {
                        return Err(
                            self.err_here(format!("unexpected keyword or identifier '{other}'"))
                        );
                    }
                },
                Some(_) => {
                    return Err(self.err_here("expected statement"));
                }
            }
        }
        Ok(stmts)
    }

    fn parse_if(&mut self) -> Result<Stmt, FilterError> {
        self.expect_ident("if")?;
        self.expect_kind(|k| matches!(k, TokKind::LParen), "'('")?;
        let cond = self.parse_or()?;
        self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
        self.expect_kind(|k| matches!(k, TokKind::LBrace), "'{'")?;
        let body = self.parse_stmts(true)?;

        let mut branches = vec![(cond, body)];
        let mut else_branch = None;

        while let Some(Tok {
            kind: TokKind::Ident(kw),
            ..
        }) = self.peek()
        {
            if kw == "else" {
                self.pos += 1;
                if matches!(
                    self.peek(),
                    Some(Tok {
                        kind: TokKind::Ident(ik),
                        ..
                    }) if ik == "if"
                ) {
                    self.pos += 1;
                    self.expect_kind(|k| matches!(k, TokKind::LParen), "'('")?;
                    let c = self.parse_or()?;
                    self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
                    self.expect_kind(|k| matches!(k, TokKind::LBrace), "'{'")?;
                    let b = self.parse_stmts(true)?;
                    branches.push((c, b));
                } else {
                    self.expect_kind(|k| matches!(k, TokKind::LBrace), "'{'")?;
                    else_branch = Some(self.parse_stmts(true)?);
                    break;
                }
            } else {
                break;
            }
        }

        Ok(Stmt::If {
            branches,
            else_branch,
        })
    }

    fn parse_set(&mut self) -> Result<Stmt, FilterError> {
        self.expect_ident("set")?;
        self.parse_set_body()
    }

    fn parse_set_body(&mut self) -> Result<Stmt, FilterError> {
        let key_tok = self.expect_kind(|k| matches!(k, TokKind::Ident(_)), "key name")?;
        let key = match key_tok.kind {
            TokKind::Ident(s) => s,
            _ => unreachable!(),
        };
        self.expect_kind(|k| matches!(k, TokKind::Eq), "'='")?;
        let val = match self.next() {
            Some(Tok {
                kind: TokKind::Int(v),
                ..
            }) => SetValue::Literal(Literal::Int(v)),
            Some(Tok {
                kind: TokKind::Float(v),
                ..
            }) => SetValue::Literal(Literal::Float(v)),
            Some(Tok {
                kind: TokKind::Str(s),
                ..
            }) => {
                if s.contains('[') && s.contains(']') {
                    SetValue::Template(s)
                } else {
                    SetValue::Literal(Literal::Str(s))
                }
            }
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) => match s.as_str() {
                "true" => SetValue::Literal(Literal::Bool(true)),
                "false" => SetValue::Literal(Literal::Bool(false)),
                _ => SetValue::Key(s),
            },
            _ => return Err(self.err_here("expected value after '=' in set statement")),
        };
        self.eat_semi();
        Ok(Stmt::Set { key, value: val })
    }

    fn parse_write(&mut self, append: bool) -> Result<Stmt, FilterError> {
        self.pos += 1; // consume write/append
        let has_paren = matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::LParen,
                ..
            })
        );
        if has_paren {
            self.pos += 1;
        }
        let template = match self.peek() {
            Some(Tok {
                kind: TokKind::Str(s),
                ..
            }) => {
                let out = s.clone();
                self.pos += 1;
                Some(out)
            }
            Some(Tok {
                kind: TokKind::Semi | TokKind::RBrace,
                ..
            })
            | None
                if !has_paren =>
            {
                None
            }
            _ => {
                return Err(self.err_here("expected quoted output path template in write/append"));
            }
        };
        if has_paren {
            self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
        }
        self.eat_semi();
        Ok(Stmt::Write { template, append })
    }

    fn parse_print(&mut self) -> Result<Stmt, FilterError> {
        self.pos += 1; // consume print
        let has_paren = matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::LParen,
                ..
            })
        );
        if has_paren {
            self.pos += 1;
        }
        let template = match self.next() {
            Some(Tok {
                kind: TokKind::Str(s),
                ..
            }) => s,
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) => format!("[{s}]"),
            _ => return Err(self.err_here("expected string or key in print statement")),
        };
        if has_paren {
            self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
        }
        self.eat_semi();
        Ok(Stmt::Print { template })
    }

    fn parse_where_comma_and(&mut self) -> Result<Expr, FilterError> {
        let mut lhs = self.parse_or()?;
        while matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::Comma,
                ..
            })
        ) {
            self.pos += 1;
            let rhs = self.parse_or()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<Expr, FilterError> {
        let mut lhs = self.parse_and()?;
        while let Some(t) = self.peek() {
            let is_or = matches!(&t.kind, TokKind::OrOr)
                || matches!(&t.kind, TokKind::Ident(s) if s == "or");
            if !is_or {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_and()?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, FilterError> {
        let mut lhs = self.parse_not()?;
        while let Some(t) = self.peek() {
            let is_and = match &t.kind {
                TokKind::AndAnd => true,
                TokKind::Ident(s) if s == "and" => true,
                _ => false,
            };
            if !is_and {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_not()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_not(&mut self) -> Result<Expr, FilterError> {
        if let Some(t) = self.peek() {
            let is_not = match &t.kind {
                TokKind::Bang => true,
                TokKind::Ident(s) if s == "not" => true,
                _ => false,
            };
            if is_not {
                self.pos += 1;
                let inner = self.parse_not()?;
                return Ok(Expr::Not(Box::new(inner)));
            }
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<Expr, FilterError> {
        if matches!(
            self.peek(),
            Some(Tok {
                kind: TokKind::LParen,
                ..
            })
        ) {
            self.pos += 1;
            let e = self.parse_or()?;
            self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
            return Ok(e);
        }

        let tok = self
            .next()
            .ok_or_else(|| self.err_here("unexpected end of expression"))?;
        let key = match tok.kind {
            TokKind::Ident(s) if s == "true" => return Ok(Expr::Bool(true)),
            TokKind::Ident(s) if s == "false" => return Ok(Expr::Bool(false)),
            TokKind::Ident(s) if s == "defined" => {
                self.expect_kind(|k| matches!(k, TokKind::LParen), "'('")?;
                let inner = self.expect_kind(|k| matches!(k, TokKind::Ident(_)), "key name")?;
                self.expect_kind(|k| matches!(k, TokKind::RParen), "')'")?;
                let name = match inner.kind {
                    TokKind::Ident(k) => k,
                    _ => unreachable!(),
                };
                return Ok(Expr::Defined(name));
            }
            TokKind::Ident(s) => s,
            _ => {
                return Err(FilterError::RuleParse {
                    line: tok.line,
                    col: tok.col,
                    msg: "expected key identifier or '(' in expression".to_string(),
                });
            }
        };

        // Optional comparison operator: ==, !=, <, <=, >, >=, is, is not (and `=` in where expressions)
        let mut op_was_single_eq = false;
        let op = match self.peek() {
            Some(Tok {
                kind: TokKind::EqEq,
                ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Eq)
            }
            Some(Tok {
                kind: TokKind::Eq, ..
            }) if self.allow_where_shorthand => {
                self.pos += 1;
                op_was_single_eq = true;
                Some(CmpOp::Eq)
            }
            Some(Tok {
                kind: TokKind::Ne, ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Ne)
            }
            Some(Tok {
                kind: TokKind::Lt, ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Lt)
            }
            Some(Tok {
                kind: TokKind::Le, ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Le)
            }
            Some(Tok {
                kind: TokKind::Gt, ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Gt)
            }
            Some(Tok {
                kind: TokKind::Ge, ..
            }) => {
                self.pos += 1;
                Some(CmpOp::Ge)
            }
            Some(Tok {
                kind: TokKind::Ident(s),
                ..
            }) if s == "is" => {
                self.pos += 1;
                if matches!(
                    self.peek(),
                    Some(Tok {
                        kind: TokKind::Ident(n),
                        ..
                    }) if n == "not"
                ) {
                    self.pos += 1;
                    Some(CmpOp::Ne)
                } else {
                    Some(CmpOp::Eq)
                }
            }
            _ => None,
        };

        let Some(op) = op else {
            return Ok(Expr::Truthy(key));
        };

        let rhs = self
            .next()
            .ok_or_else(|| self.err_here("expected right-hand operand in comparison"))?;

        if self.allow_where_shorthand
            && matches!(
                rhs.kind,
                TokKind::Int(_) | TokKind::Float(_) | TokKind::Ident(_)
            )
        {
            let has_adjacent_ident = matches!(
                self.peek(),
                Some(next)
                    if next.start == rhs.end
                        && matches!(
                            next.kind,
                            TokKind::Int(_) | TokKind::Float(_) | TokKind::Ident(_)
                        )
            );
            let has_slash = matches!(
                self.peek(),
                Some(Tok {
                    kind: TokKind::Slash,
                    ..
                })
            );
            if has_adjacent_ident || has_slash {
                let mut text = self.src[rhs.start..rhs.end].to_string();
                let mut cur_end = rhs.end;
                while let Some(next) = self.peek() {
                    if next.start == cur_end
                        && matches!(
                            next.kind,
                            TokKind::Int(_) | TokKind::Float(_) | TokKind::Ident(_)
                        )
                    {
                        text.push_str(&self.src[next.start..next.end]);
                        cur_end = next.end;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                while matches!(
                    self.peek(),
                    Some(Tok {
                        kind: TokKind::Slash,
                        ..
                    })
                ) {
                    self.pos += 1;
                    text.push('/');
                    let seg = self.next().ok_or_else(|| {
                        self.err_here("expected segment after '/' in MARS query expression")
                    })?;
                    if !matches!(
                        seg.kind,
                        TokKind::Int(_) | TokKind::Float(_) | TokKind::Ident(_)
                    ) {
                        return Err(FilterError::RuleParse {
                            line: seg.line,
                            col: seg.col,
                            msg: "expected value segment after '/' in MARS query expression"
                                .to_string(),
                        });
                    }
                    text.push_str(&self.src[seg.start..seg.end]);
                    cur_end = seg.end;
                    while let Some(next) = self.peek() {
                        if next.start == cur_end
                            && matches!(
                                next.kind,
                                TokKind::Int(_) | TokKind::Float(_) | TokKind::Ident(_)
                            )
                        {
                            text.push_str(&self.src[next.start..next.end]);
                            cur_end = next.end;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                }
                return lower_mars_cmp(key, op, Literal::Str(text), rhs.line, rhs.col);
            }
        }

        let rhs_line = rhs.line;
        let rhs_col = rhs.col;
        match rhs.kind {
            TokKind::Int(v) => lower_mars_cmp(key, op, Literal::Int(v), rhs_line, rhs_col),
            TokKind::Float(v) => lower_mars_cmp(key, op, Literal::Float(v), rhs_line, rhs_col),
            TokKind::Str(s) => lower_mars_cmp(key, op, Literal::Str(s), rhs_line, rhs_col),
            TokKind::Ident(s) if s == "true" => {
                lower_mars_cmp(key, op, Literal::Bool(true), rhs_line, rhs_col)
            }
            TokKind::Ident(s) if s == "false" => {
                lower_mars_cmp(key, op, Literal::Bool(false), rhs_line, rhs_col)
            }
            TokKind::Ident(rhs_key) => {
                if self.allow_where_shorthand
                    && (op_was_single_eq || ResolvedKeyId::from_name(&rhs_key).is_none())
                {
                    lower_mars_cmp(key, op, Literal::Str(rhs_key), rhs_line, rhs_col)
                } else {
                    Ok(Expr::CmpKey {
                        lhs: key,
                        op,
                        rhs: rhs_key,
                    })
                }
            }
            _ => Err(FilterError::RuleParse {
                line: rhs.line,
                col: rhs.col,
                msg: "expected literal or key on right-hand side of comparison".to_string(),
            }),
        }
    }
}

fn lower_mars_cmp(
    key: String,
    op: CmpOp,
    val: Literal,
    line: usize,
    col: usize,
) -> Result<Expr, FilterError> {
    if matches!(op, CmpOp::Eq | CmpOp::Ne) {
        if let Literal::Str(ref s) = val {
            let (base_key, _) = crate::mars::split_key_cast(&key);
            if (s.contains('/') && crate::mars::is_mars_list_key(base_key))
                || matches!(base_key, "levtype" | "param" | "date" | "levelist")
            {
                let choices = crate::mars::parse_mars_value(&key, s)
                    .map_err(|msg| FilterError::RuleParse { line, col, msg })?;
                return Ok(Expr::MarsIn {
                    key,
                    negate: op == CmpOp::Ne,
                    choices,
                });
            }
        }
    }
    Ok(Expr::Cmp { key, op, val })
}

fn lower_where_clause(clause: &WhereClause) -> Result<Expr, FilterError> {
    match clause {
        WhereClause::Cmp { key, op, value } => {
            lower_mars_cmp(key.clone(), *op, value.to_literal(), 1, 1)
        }
        WhereClause::Expr(raw) => parse_filter_expr(raw),
    }
}

/// Parse an `ecCodes grib_filter` rule script into an AST [`Vec<Stmt>`].
pub fn parse_filter_rules(source: &str) -> Result<Vec<Stmt>, FilterError> {
    let toks = tokenize_filter(source)?;
    let mut parser = Parser {
        src: source,
        toks,
        pos: 0,
        allow_where_shorthand: false,
    };
    parser.parse_stmts(false)
}

/// Parse a standalone boolean filter expression (e.g. `"shortName == \"t\" && level <= 500"`).
pub fn parse_filter_expr(expr: &str) -> Result<Expr, FilterError> {
    let toks = tokenize_filter(expr)?;
    let mut parser = Parser {
        src: expr,
        toks,
        pos: 0,
        allow_where_shorthand: true,
    };
    let e = parser.parse_where_comma_and()?;
    if parser.peek().is_some() {
        return Err(parser.err_here("unexpected trailing tokens in filter expression"));
    }
    Ok(e)
}

/// Resolved GRIB header key identifier for O(1) dispatch without runtime string hashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResolvedKeyId {
    Edition,
    Discipline,
    ParameterCategory,
    ParameterNumber,
    DataDate,
    DataTime,
    ValidityDate,
    ValidityTime,
    ShortName,
    Param,
    ParamId,
    TypeOfLevel,
    Level,
    TopLevel,
    BottomLevel,
    Step,
    StartStep,
    EndStep,
    GridType,
    PackingType,
    BitsPerValue,
    Centre,
    SubCentre,
    DataType,
    StepType,
    Number,
    TotalNumber,
    NumberOfForecastsInEnsemble,
    CfVarName,
    Name,
    Units,
    PvPresent,
    Nlev,
    NumberOfGridUsed,
    NumberOfGridInReference,
    UuidOfHGrid,
    UuidOfVGrid,
    Count,
}

impl ResolvedKeyId {
    /// Map an `ecCodes` key name (case-sensitive canonical + common aliases) to [`ResolvedKeyId`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "edition" | "editionNumber" => Some(Self::Edition),
            "discipline" => Some(Self::Discipline),
            "parameterCategory" => Some(Self::ParameterCategory),
            "parameterNumber" => Some(Self::ParameterNumber),
            "dataDate" | "date" => Some(Self::DataDate),
            "dataTime" | "time" => Some(Self::DataTime),
            "validityDate" => Some(Self::ValidityDate),
            "validityTime" => Some(Self::ValidityTime),
            "shortName" => Some(Self::ShortName),
            "param" => Some(Self::Param),
            "paramId" => Some(Self::ParamId),
            "typeOfLevel" | "levtype" => Some(Self::TypeOfLevel),
            "level" | "levelist" => Some(Self::Level),
            "topLevel" => Some(Self::TopLevel),
            "bottomLevel" => Some(Self::BottomLevel),
            "step" | "stepRange" => Some(Self::Step),
            "startStep" => Some(Self::StartStep),
            "endStep" => Some(Self::EndStep),
            "gridType" => Some(Self::GridType),
            "packingType" => Some(Self::PackingType),
            "bitsPerValue" => Some(Self::BitsPerValue),
            "centre" => Some(Self::Centre),
            "subCentre" => Some(Self::SubCentre),
            "dataType" | "type" => Some(Self::DataType),
            "stepType" => Some(Self::StepType),
            "number" | "perturbationNumber" => Some(Self::Number),
            "totalNumber" => Some(Self::TotalNumber),
            "numberOfForecastsInEnsemble" => Some(Self::NumberOfForecastsInEnsemble),
            "cfVarName" => Some(Self::CfVarName),
            "name" => Some(Self::Name),
            "units" => Some(Self::Units),
            "PVPresent" => Some(Self::PvPresent),
            "nlev" => Some(Self::Nlev),
            "numberOfGridUsed" => Some(Self::NumberOfGridUsed),
            "numberOfGridInReference" => Some(Self::NumberOfGridInReference),
            "uuidOfHGrid" => Some(Self::UuidOfHGrid),
            "uuidOfVGrid" => Some(Self::UuidOfVGrid),
            "count" => Some(Self::Count),
            _ => None,
        }
    }
}

/// Normalized O(1) hash-table lookup key element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwitchVal {
    Int(i64),
    Sym(SymId),
    FloatBits(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwitchColKind {
    Int,
    Sym,
    Float,
    CentreSym,
    CentreInt,
    StepSym,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SwitchKey {
    Inline { len: u8, vals: [SwitchVal; 4] },
    Heap(Vec<SwitchVal>),
}

impl SwitchKey {
    fn from_vec(v: Vec<SwitchVal>) -> Self {
        if v.len() <= 4 {
            let mut vals = [SwitchVal::Int(0); 4];
            for (i, val) in v.iter().enumerate() {
                vals[i] = *val;
            }
            Self::Inline {
                len: v.len() as u8,
                vals,
            }
        } else {
            Self::Heap(v)
        }
    }
}

#[derive(Debug, Clone)]
pub enum CompiledStmt {
    If {
        branches: Vec<(Expr, Vec<CompiledStmt>)>,
        else_branch: Option<Vec<CompiledStmt>>,
    },
    /// O(1) HashMap equality-switch fast path compiled from `if`/`else if` or consecutive `if` chains.
    Switch {
        keys: Vec<ResolvedKeyId>,
        col_kinds: Vec<SwitchColKind>,
        table: HashMap<SwitchKey, Vec<CompiledStmt>>,
        else_branch: Option<Vec<CompiledStmt>>,
    },
    Set {
        key: String,
        resolved_key: Option<ResolvedKeyId>,
        value: SetValue,
    },
    Write {
        template: Option<String>,
        append: bool,
    },
    Print {
        template: String,
    },
    Skip,
}

/// Compiled filter program with O(1) switch acceleration and mutation analysis.
#[derive(Debug, Clone)]
pub struct CompiledRules {
    pub stmts: Vec<CompiledStmt>,
    pub switch_count: usize,
    pub switch_arm_count: usize,
    pub has_mutations: bool,
}

/// Compile a slice of AST [`Stmt`]s into [`CompiledRules`], folding equality chains into
/// O(1) [`CompiledStmt::Switch`] tables.
pub fn compile_filter_rules(
    stmts: &[Stmt],
    interner: &mut KeyInterner,
    reg: &Registry,
) -> Result<CompiledRules, FilterError> {
    let mut stats = CompileStats::default();
    let compiled = compile_stmt_list(stmts, interner, reg, &mut stats)?;
    Ok(CompiledRules {
        stmts: compiled,
        switch_count: stats.switch_count,
        switch_arm_count: stats.switch_arm_count,
        has_mutations: stats.has_mutations,
    })
}

/// Compile [`FilterConfig`] (plus optional raw `rules_source`) into [`CompiledRules`].
pub fn compile_filter_config(
    config: &FilterConfig,
    rules_source: Option<&str>,
    interner: &mut KeyInterner,
    reg: &Registry,
) -> Result<CompiledRules, FilterError> {
    let mut base_stmts = if let Some(src) = rules_source {
        parse_filter_rules(src)?
    } else {
        Vec::new()
    };

    if !config.set_keys.is_empty() {
        let mut prepend: Vec<Stmt> = config
            .set_keys
            .iter()
            .map(|(k, v)| Stmt::Set {
                key: k.clone(),
                value: SetValue::Literal(v.to_literal()),
            })
            .collect();
        prepend.extend(base_stmts);
        base_stmts = prepend;
    }

    if rules_source.is_none() {
        let out_tpl = config
            .output_template
            .clone()
            .ok_or_else(|| FilterError::InvalidConfig {
                msg: "FilterConfig requires either rules_source or output_template".to_string(),
            })?;
        base_stmts.push(Stmt::Write {
            template: Some(out_tpl),
            append: config.append,
        });
    }

    if !config.where_clauses.is_empty() {
        let mut combined: Option<Expr> = None;
        for clause in &config.where_clauses {
            let e = lower_where_clause(clause)?;
            combined = Some(match combined {
                None => e,
                Some(prev) => Expr::And(Box::new(prev), Box::new(e)),
            });
        }
        if let Some(cond) = combined {
            base_stmts = vec![Stmt::If {
                branches: vec![(cond, base_stmts)],
                else_branch: None,
            }];
        }
    }

    compile_filter_rules(&base_stmts, interner, reg)
}

#[derive(Default)]
struct CompileStats {
    switch_count: usize,
    switch_arm_count: usize,
    has_mutations: bool,
}

fn compile_stmt_list(
    stmts: &[Stmt],
    interner: &mut KeyInterner,
    reg: &Registry,
    stats: &mut CompileStats,
) -> Result<Vec<CompiledStmt>, FilterError> {
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < stmts.len() {
        // Detect contiguous runs of >= 2 standalone `if (<eq-conjunction>) { ... }` without `else`
        if let Some((run_end, switch_stmt)) =
            try_compile_consecutive_ifs(&stmts[i..], interner, reg, stats)?
        {
            out.push(switch_stmt);
            i += run_end;
            continue;
        }

        match &stmts[i] {
            Stmt::If {
                branches,
                else_branch,
            } => {
                if branches.len() >= 2 {
                    if let Some(sw) = try_compile_if_chain(
                        branches,
                        else_branch.as_deref(),
                        interner,
                        reg,
                        stats,
                    )? {
                        out.push(sw);
                        i += 1;
                        continue;
                    }
                }
                let mut comp_branches = Vec::with_capacity(branches.len());
                for (cond, body) in branches {
                    comp_branches
                        .push((cond.clone(), compile_stmt_list(body, interner, reg, stats)?));
                }
                let comp_else = match else_branch {
                    Some(eb) => Some(compile_stmt_list(eb, interner, reg, stats)?),
                    None => None,
                };
                out.push(CompiledStmt::If {
                    branches: comp_branches,
                    else_branch: comp_else,
                });
            }
            Stmt::Set { key, value } => {
                stats.has_mutations = true;
                out.push(CompiledStmt::Set {
                    key: key.clone(),
                    resolved_key: ResolvedKeyId::from_name(key),
                    value: value.clone(),
                });
            }
            Stmt::Write { template, append } => {
                out.push(CompiledStmt::Write {
                    template: template.clone(),
                    append: *append,
                });
            }
            Stmt::Print { template } => {
                out.push(CompiledStmt::Print {
                    template: template.clone(),
                });
            }
            Stmt::Skip => {
                out.push(CompiledStmt::Skip);
            }
        }
        i += 1;
    }

    Ok(out)
}

fn extract_eq_conjunction<'a>(expr: &'a Expr, out: &mut Vec<(ResolvedKeyId, &'a Literal)>) -> bool {
    match expr {
        Expr::And(a, b) => extract_eq_conjunction(a, out) && extract_eq_conjunction(b, out),
        Expr::Cmp {
            key,
            op: CmpOp::Eq,
            val,
        } => {
            let Some(rk) = ResolvedKeyId::from_name(key) else {
                return false;
            };
            // `Count` is monotonically unique per message, not a categorical switch key.
            if rk == ResolvedKeyId::Count {
                return false;
            }
            out.push((rk, val));
            true
        }
        _ => false,
    }
}

fn normalize_branch_tuple(
    expr: &Expr,
) -> Option<(Vec<ResolvedKeyId>, Vec<(ResolvedKeyId, Literal)>)> {
    let mut pairs = Vec::new();
    if !extract_eq_conjunction(expr, &mut pairs) || pairs.is_empty() {
        return None;
    }
    pairs.sort_by_key(|(k, _)| *k);
    // Reject duplicate keys within the same conjunction (e.g. `dataTime == 0 && dataTime == 600`).
    for w in pairs.windows(2) {
        if w[0].0 == w[1].0 {
            return None;
        }
    }
    let keys: Vec<ResolvedKeyId> = pairs.iter().map(|(k, _)| *k).collect();
    let owned_pairs: Vec<(ResolvedKeyId, Literal)> =
        pairs.into_iter().map(|(k, v)| (k, v.clone())).collect();
    Some((keys, owned_pairs))
}

fn resolve_switch_col_kinds(
    keys: &[ResolvedKeyId],
    rows: &[Vec<(ResolvedKeyId, Literal)>],
) -> Option<Vec<SwitchColKind>> {
    let mut kinds = Vec::with_capacity(keys.len());
    for (col_idx, &rk) in keys.iter().enumerate() {
        let kind = match rk {
            ResolvedKeyId::Edition
            | ResolvedKeyId::Discipline
            | ResolvedKeyId::ParameterCategory
            | ResolvedKeyId::ParameterNumber
            | ResolvedKeyId::DataDate
            | ResolvedKeyId::DataTime
            | ResolvedKeyId::ValidityDate
            | ResolvedKeyId::ValidityTime
            | ResolvedKeyId::ParamId
            | ResolvedKeyId::StartStep
            | ResolvedKeyId::EndStep
            | ResolvedKeyId::BitsPerValue
            | ResolvedKeyId::SubCentre
            | ResolvedKeyId::Number
            | ResolvedKeyId::TotalNumber
            | ResolvedKeyId::NumberOfForecastsInEnsemble
            | ResolvedKeyId::TopLevel
            | ResolvedKeyId::BottomLevel
            | ResolvedKeyId::PvPresent
            | ResolvedKeyId::Nlev
            | ResolvedKeyId::NumberOfGridUsed
            | ResolvedKeyId::NumberOfGridInReference => SwitchColKind::Int,
            ResolvedKeyId::Level => SwitchColKind::Float,
            ResolvedKeyId::Step => SwitchColKind::StepSym,
            ResolvedKeyId::Centre => {
                let all_int = rows.iter().all(|r| matches!(r[col_idx].1, Literal::Int(_)));
                let all_str = rows.iter().all(|r| matches!(r[col_idx].1, Literal::Str(_)));
                if all_int {
                    SwitchColKind::CentreInt
                } else if all_str {
                    SwitchColKind::CentreSym
                } else {
                    SwitchColKind::CentreSym
                }
            }
            ResolvedKeyId::Param => {
                let is_numeric_lit = |l: &Literal| match l {
                    Literal::Int(_) => true,
                    Literal::Str(s) => {
                        let t = s.trim();
                        !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit())
                    }
                    _ => false,
                };
                if rows.iter().all(|r| is_numeric_lit(&r[col_idx].1)) {
                    SwitchColKind::Int
                } else if rows.iter().all(|r| {
                    matches!(&r[col_idx].1, Literal::Str(_)) && !is_numeric_lit(&r[col_idx].1)
                }) {
                    SwitchColKind::Sym
                } else {
                    return None;
                }
            }
            ResolvedKeyId::ShortName
            | ResolvedKeyId::TypeOfLevel
            | ResolvedKeyId::GridType
            | ResolvedKeyId::PackingType
            | ResolvedKeyId::DataType
            | ResolvedKeyId::StepType
            | ResolvedKeyId::CfVarName
            | ResolvedKeyId::Name
            | ResolvedKeyId::Units
            | ResolvedKeyId::UuidOfHGrid
            | ResolvedKeyId::UuidOfVGrid => SwitchColKind::Sym,
            ResolvedKeyId::Count => return None,
        };
        kinds.push(kind);
    }
    Some(kinds)
}

fn literal_to_switch_val(
    kind: SwitchColKind,
    lit: &Literal,
    interner: &mut KeyInterner,
    reg: &Registry,
) -> Option<SwitchVal> {
    match kind {
        SwitchColKind::Int => match lit {
            Literal::Int(v) => Some(SwitchVal::Int(*v)),
            Literal::Str(s) => s.trim().parse::<i64>().ok().map(SwitchVal::Int),
            Literal::Float(f) if f.fract() == 0.0 => Some(SwitchVal::Int(*f as i64)),
            _ => None,
        },
        SwitchColKind::Float => match lit {
            Literal::Int(v) => Some(SwitchVal::FloatBits((*v as f64).to_bits())),
            Literal::Float(f) => {
                let canon = if *f == 0.0 { 0.0 } else { *f };
                Some(SwitchVal::FloatBits(canon.to_bits()))
            }
            Literal::Str(s) => s.trim().parse::<f64>().ok().map(|f| {
                let canon = if f == 0.0 { 0.0 } else { f };
                SwitchVal::FloatBits(canon.to_bits())
            }),
            _ => None,
        },
        SwitchColKind::Sym | SwitchColKind::StepSym => match lit {
            Literal::Str(s) => Some(SwitchVal::Sym(interner.intern(s))),
            Literal::Int(v) => Some(SwitchVal::Sym(interner.intern(&v.to_string()))),
            Literal::Float(f) => Some(SwitchVal::Sym(interner.intern(&format_f64_clean(*f)))),
            Literal::Bool(b) => Some(SwitchVal::Sym(interner.intern(if *b { "1" } else { "0" }))),
        },
        SwitchColKind::CentreInt => match lit {
            Literal::Int(v) => Some(SwitchVal::Int(*v)),
            _ => None,
        },
        SwitchColKind::CentreSym => match lit {
            Literal::Str(s) => Some(SwitchVal::Sym(interner.intern(s))),
            Literal::Int(code) => {
                let (abbrev2, _) = reg.centre(2, *code);
                let (abbrev1, _) = reg.centre(1, *code);
                if abbrev2 == "unknown" || abbrev1 == "unknown" || abbrev2 != abbrev1 {
                    None
                } else {
                    Some(SwitchVal::Sym(interner.intern(abbrev2)))
                }
            }
            _ => None,
        },
    }
}

fn build_switch_keys(
    parsed_rows: &[Vec<(ResolvedKeyId, Literal)>],
    col_kinds: &[SwitchColKind],
    interner: &mut KeyInterner,
    reg: &Registry,
) -> Option<Vec<SwitchKey>> {
    let mut switch_keys = Vec::with_capacity(parsed_rows.len());
    for row in parsed_rows {
        let mut tuple_vals = Vec::with_capacity(col_kinds.len());
        for (col_idx, (_, lit)) in row.iter().enumerate() {
            let sv = literal_to_switch_val(col_kinds[col_idx], lit, interner, reg)?;
            tuple_vals.push(sv);
        }
        switch_keys.push(SwitchKey::from_vec(tuple_vals));
    }
    Some(switch_keys)
}

fn try_compile_if_chain(
    branches: &[(Expr, Vec<Stmt>)],
    else_branch: Option<&[Stmt]>,
    interner: &mut KeyInterner,
    reg: &Registry,
    stats: &mut CompileStats,
) -> Result<Option<CompiledStmt>, FilterError> {
    let mut parsed_rows = Vec::with_capacity(branches.len());
    let mut expected_keys: Option<Vec<ResolvedKeyId>> = None;

    for (cond, _) in branches {
        let Some((keys, pairs)) = normalize_branch_tuple(cond) else {
            return Ok(None);
        };
        if let Some(ref ek) = expected_keys {
            if ek != &keys {
                return Ok(None);
            }
        } else {
            expected_keys = Some(keys);
        }
        parsed_rows.push(pairs);
    }

    let Some(keys) = expected_keys else {
        return Ok(None);
    };
    let Some(col_kinds) = resolve_switch_col_kinds(&keys, &parsed_rows) else {
        return Ok(None);
    };
    let Some(switch_keys) = build_switch_keys(&parsed_rows, &col_kinds, interner, reg) else {
        return Ok(None);
    };

    let mut table: HashMap<SwitchKey, Vec<CompiledStmt>> = HashMap::with_capacity(branches.len());
    for (sk, (_, body)) in switch_keys.into_iter().zip(branches.iter()) {
        // In an `if / else if` chain, the first matching branch wins.
        if let std::collections::hash_map::Entry::Vacant(entry) = table.entry(sk) {
            let comp_body = compile_stmt_list(body, interner, reg, stats)?;
            entry.insert(comp_body);
        }
    }

    let comp_else = match else_branch {
        Some(eb) => Some(compile_stmt_list(eb, interner, reg, stats)?),
        None => None,
    };

    stats.switch_count += 1;
    stats.switch_arm_count += table.len();

    Ok(Some(CompiledStmt::Switch {
        keys,
        col_kinds,
        table,
        else_branch: comp_else,
    }))
}

fn stmt_mutates_any(stmts: &[Stmt], keys: &[ResolvedKeyId]) -> bool {
    for s in stmts {
        match s {
            Stmt::Set { key, .. } => {
                if let Some(rk) = ResolvedKeyId::from_name(key) {
                    if keys.contains(&rk) {
                        return true;
                    }
                    if (rk == ResolvedKeyId::Level && keys.contains(&ResolvedKeyId::TopLevel))
                        || (rk == ResolvedKeyId::TopLevel && keys.contains(&ResolvedKeyId::Level))
                    {
                        return true;
                    }
                    // Setting shortName/paramId/discipline/etc. or step can cascade.
                    if matches!(
                        rk,
                        ResolvedKeyId::ShortName
                            | ResolvedKeyId::Param
                            | ResolvedKeyId::ParamId
                            | ResolvedKeyId::Discipline
                            | ResolvedKeyId::ParameterCategory
                            | ResolvedKeyId::ParameterNumber
                            | ResolvedKeyId::StartStep
                            | ResolvedKeyId::EndStep
                            | ResolvedKeyId::Step
                            | ResolvedKeyId::DataDate
                            | ResolvedKeyId::DataTime
                    ) {
                        return true;
                    }
                }
            }
            Stmt::If {
                branches,
                else_branch,
            } => {
                for (_, b) in branches {
                    if stmt_mutates_any(b, keys) {
                        return true;
                    }
                }
                if let Some(eb) = else_branch {
                    if stmt_mutates_any(eb, keys) {
                        return true;
                    }
                }
            }
            Stmt::Write { .. } | Stmt::Print { .. } | Stmt::Skip => {}
        }
    }
    false
}

fn try_compile_consecutive_ifs(
    stmts: &[Stmt],
    interner: &mut KeyInterner,
    reg: &Registry,
    stats: &mut CompileStats,
) -> Result<Option<(usize, CompiledStmt)>, FilterError> {
    if stmts.len() < 2 {
        return Ok(None);
    }

    let mut expected_keys: Option<Vec<ResolvedKeyId>> = None;
    let mut parsed_rows = Vec::new();
    let mut bodies: Vec<&[Stmt]> = Vec::new();

    for s in stmts {
        let Stmt::If {
            branches,
            else_branch: None,
        } = s
        else {
            break;
        };
        if branches.len() != 1 {
            break;
        }
        let (cond, body) = &branches[0];
        let Some((keys, pairs)) = normalize_branch_tuple(cond) else {
            break;
        };
        let ek = match expected_keys {
            Some(ref ek) => {
                if ek != &keys {
                    break;
                }
                ek
            }
            None => expected_keys.insert(keys),
        };
        if stmt_mutates_any(body, ek) {
            break;
        }
        parsed_rows.push(pairs);
        bodies.push(body.as_slice());
    }

    if bodies.len() < 2 {
        return Ok(None);
    }

    let Some(keys) = expected_keys else {
        return Ok(None);
    };
    let Some(col_kinds) = resolve_switch_col_kinds(&keys, &parsed_rows) else {
        return Ok(None);
    };
    let Some(switch_keys) = build_switch_keys(&parsed_rows, &col_kinds, interner, reg) else {
        return Ok(None);
    };

    let mut table: HashMap<SwitchKey, Vec<CompiledStmt>> = HashMap::with_capacity(bodies.len());
    for (sk, body) in switch_keys.into_iter().zip(bodies.iter()) {
        let comp_body = compile_stmt_list(body, interner, reg, stats)?;
        table.entry(sk).or_default().extend(comp_body);
    }

    stats.switch_count += 1;
    stats.switch_arm_count += table.len();

    Ok(Some((
        bodies.len(),
        CompiledStmt::Switch {
            keys,
            col_kinds,
            table,
            else_branch: None,
        },
    )))
}

// ---------------------------------------------------------------------------
// Expression Evaluation, Key Formatting, and Rule Execution
// ---------------------------------------------------------------------------

#[inline]
fn format_f64_clean(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[inline]
fn extract_switch_val(
    keys: &FilterKeys,
    rk: ResolvedKeyId,
    kind: SwitchColKind,
) -> Option<SwitchVal> {
    match kind {
        SwitchColKind::Int => {
            let v = match rk {
                ResolvedKeyId::Edition => keys.edition as i64,
                ResolvedKeyId::Discipline => keys.discipline as i64,
                ResolvedKeyId::ParameterCategory => keys.parameter_category as i64,
                ResolvedKeyId::ParameterNumber => keys.parameter_number as i64,
                ResolvedKeyId::DataDate => keys.data_date,
                ResolvedKeyId::DataTime => keys.data_time,
                ResolvedKeyId::ValidityDate => keys.validity_date,
                ResolvedKeyId::ValidityTime => keys.validity_time,
                ResolvedKeyId::ParamId | ResolvedKeyId::Param => keys.param_id,
                ResolvedKeyId::StartStep => keys.start_step.as_i64()?,
                ResolvedKeyId::EndStep => keys.end_step.as_i64()?,
                ResolvedKeyId::BitsPerValue => keys.bits_per_value as i64,
                ResolvedKeyId::SubCentre => keys.sub_centre,
                ResolvedKeyId::Number => keys.number?,
                ResolvedKeyId::TotalNumber => keys.total_number?,
                ResolvedKeyId::NumberOfForecastsInEnsemble => {
                    keys.number_of_forecasts_in_ensemble?
                }
                ResolvedKeyId::TopLevel => keys.top_level?,
                ResolvedKeyId::BottomLevel => keys.bottom_level?,
                ResolvedKeyId::PvPresent => keys.pv_present,
                ResolvedKeyId::Nlev => keys.nlev?,
                ResolvedKeyId::NumberOfGridUsed => keys.number_of_grid_used?,
                ResolvedKeyId::NumberOfGridInReference => keys.number_of_grid_in_reference?,
                _ => return None,
            };
            Some(SwitchVal::Int(v))
        }
        SwitchColKind::Float => {
            if rk == ResolvedKeyId::Level {
                let canon = if keys.level == 0.0 { 0.0 } else { keys.level };
                Some(SwitchVal::FloatBits(canon.to_bits()))
            } else {
                None
            }
        }
        SwitchColKind::Sym => {
            let sym = match rk {
                ResolvedKeyId::ShortName | ResolvedKeyId::Param => keys.short_name,
                ResolvedKeyId::TypeOfLevel => keys.type_of_level,
                ResolvedKeyId::GridType => keys.grid_type,
                ResolvedKeyId::PackingType => keys.packing_type,
                ResolvedKeyId::DataType => keys.data_type,
                ResolvedKeyId::StepType => keys.step_type,
                ResolvedKeyId::CfVarName => keys.cf_var_name,
                ResolvedKeyId::Name => keys.name,
                ResolvedKeyId::Units => keys.units,
                ResolvedKeyId::UuidOfHGrid => keys.uuid_of_hgrid?,
                ResolvedKeyId::UuidOfVGrid => keys.uuid_of_vgrid?,
                _ => return None,
            };
            Some(SwitchVal::Sym(sym))
        }
        SwitchColKind::StepSym => Some(SwitchVal::Sym(keys.step_str)),
        SwitchColKind::CentreInt => Some(SwitchVal::Int(keys.centre_code)),
        SwitchColKind::CentreSym => Some(SwitchVal::Sym(keys.centre)),
    }
}

#[derive(Debug, Clone, Copy)]
enum EvalVal<'a> {
    Int(i64),
    Float(f64),
    Str(&'a str),
    Missing,
}

fn resolve_eval_val<'a>(
    keys: &'a FilterKeys,
    msg_index: usize,
    key_name: &str,
    interner: &'a KeyInterner,
    transient: &'a HashMap<String, Literal>,
) -> EvalVal<'a> {
    if let Some(lit) = transient.get(key_name) {
        return match lit {
            Literal::Int(v) => EvalVal::Int(*v),
            Literal::Float(f) => EvalVal::Float(*f),
            Literal::Str(s) => EvalVal::Str(s.as_str()),
            Literal::Bool(b) => EvalVal::Int(i64::from(*b)),
        };
    }
    let Some(rk) = ResolvedKeyId::from_name(key_name) else {
        return EvalVal::Missing;
    };
    match rk {
        ResolvedKeyId::Edition => EvalVal::Int(keys.edition as i64),
        ResolvedKeyId::Discipline => EvalVal::Int(keys.discipline as i64),
        ResolvedKeyId::ParameterCategory => EvalVal::Int(keys.parameter_category as i64),
        ResolvedKeyId::ParameterNumber => EvalVal::Int(keys.parameter_number as i64),
        ResolvedKeyId::DataDate => EvalVal::Int(keys.data_date),
        ResolvedKeyId::DataTime => EvalVal::Int(keys.data_time),
        ResolvedKeyId::ValidityDate => EvalVal::Int(keys.validity_date),
        ResolvedKeyId::ValidityTime => EvalVal::Int(keys.validity_time),
        ResolvedKeyId::ShortName | ResolvedKeyId::Param => {
            EvalVal::Str(interner.resolve(keys.short_name))
        }
        ResolvedKeyId::ParamId => EvalVal::Int(keys.param_id),
        ResolvedKeyId::TypeOfLevel => EvalVal::Str(interner.resolve(keys.type_of_level)),
        ResolvedKeyId::Level => EvalVal::Float(keys.level),
        ResolvedKeyId::TopLevel => keys.top_level.map(EvalVal::Int).unwrap_or(EvalVal::Missing),
        ResolvedKeyId::BottomLevel => keys
            .bottom_level
            .map(EvalVal::Int)
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::Step => {
            if let (StepKey::Int(s), StepKey::Int(e)) = (keys.start_step, keys.end_step) {
                if s == e {
                    return EvalVal::Int(s);
                }
            }
            EvalVal::Str(interner.resolve(keys.step_str))
        }
        ResolvedKeyId::StartStep => match keys.start_step {
            StepKey::Int(v) => EvalVal::Int(v),
            StepKey::Text(id) => EvalVal::Str(interner.resolve(id)),
            StepKey::Unavailable => EvalVal::Missing,
        },
        ResolvedKeyId::EndStep => match keys.end_step {
            StepKey::Int(v) => EvalVal::Int(v),
            StepKey::Text(id) => EvalVal::Str(interner.resolve(id)),
            StepKey::Unavailable => EvalVal::Missing,
        },
        ResolvedKeyId::GridType => EvalVal::Str(interner.resolve(keys.grid_type)),
        ResolvedKeyId::PackingType => EvalVal::Str(interner.resolve(keys.packing_type)),
        ResolvedKeyId::BitsPerValue => EvalVal::Int(keys.bits_per_value as i64),
        ResolvedKeyId::Centre => EvalVal::Str(interner.resolve(keys.centre)),
        ResolvedKeyId::SubCentre => EvalVal::Int(keys.sub_centre),
        ResolvedKeyId::DataType => EvalVal::Str(interner.resolve(keys.data_type)),
        ResolvedKeyId::StepType => EvalVal::Str(interner.resolve(keys.step_type)),
        ResolvedKeyId::Number => keys.number.map(EvalVal::Int).unwrap_or(EvalVal::Missing),
        ResolvedKeyId::TotalNumber => keys
            .total_number
            .map(EvalVal::Int)
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::NumberOfForecastsInEnsemble => keys
            .number_of_forecasts_in_ensemble
            .map(EvalVal::Int)
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::CfVarName => EvalVal::Str(interner.resolve(keys.cf_var_name)),
        ResolvedKeyId::Name => EvalVal::Str(interner.resolve(keys.name)),
        ResolvedKeyId::Units => EvalVal::Str(interner.resolve(keys.units)),
        ResolvedKeyId::PvPresent => EvalVal::Int(keys.pv_present),
        ResolvedKeyId::Nlev => keys.nlev.map(EvalVal::Int).unwrap_or(EvalVal::Missing),
        ResolvedKeyId::NumberOfGridUsed => keys
            .number_of_grid_used
            .map(EvalVal::Int)
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::NumberOfGridInReference => keys
            .number_of_grid_in_reference
            .map(EvalVal::Int)
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::UuidOfHGrid => keys
            .uuid_of_hgrid
            .map(|id| EvalVal::Str(interner.resolve(id)))
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::UuidOfVGrid => keys
            .uuid_of_vgrid
            .map(|id| EvalVal::Str(interner.resolve(id)))
            .unwrap_or(EvalVal::Missing),
        ResolvedKeyId::Count => EvalVal::Int((msg_index + 1) as i64),
    }
}

fn eval_cmp_lit(
    keys: &FilterKeys,
    msg_index: usize,
    key_name: &str,
    op: CmpOp,
    lit: &Literal,
    interner: &KeyInterner,
    transient: &HashMap<String, Literal>,
) -> bool {
    // Special case: `centre` can match both abbreviation ("ecmf") and integer code (98).
    if key_name == "centre" && !transient.contains_key("centre") {
        if let Literal::Int(code) = lit {
            return cmp_ord(keys.centre_code.cmp(code), op);
        }
    }
    // Special case: `param` can match both `shortName` ("t") and `paramId` (130 / "130").
    if key_name == "param" && !transient.contains_key("param") {
        match lit {
            Literal::Int(pid) => return cmp_ord(keys.param_id.cmp(pid), op),
            Literal::Str(s)
                if !s.trim().is_empty() && s.trim().bytes().all(|b| b.is_ascii_digit()) =>
            {
                if let Ok(pid) = s.trim().parse::<i64>() {
                    return cmp_ord(keys.param_id.cmp(&pid), op);
                }
            }
            _ => {}
        }
    }

    let lhs = resolve_eval_val(keys, msg_index, key_name, interner, transient);
    match (lhs, lit) {
        (EvalVal::Missing, _) => matches!(op, CmpOp::Ne),
        (EvalVal::Int(a), Literal::Int(b)) => cmp_ord(a.cmp(b), op),
        (EvalVal::Int(a), Literal::Float(b)) => {
            let af = a as f64;
            af.partial_cmp(b).is_some_and(|ord| cmp_ord(ord, op))
        }
        (EvalVal::Int(a), Literal::Str(s)) => {
            if let Ok(b) = s.trim().parse::<i64>() {
                cmp_ord(a.cmp(&b), op)
            } else {
                let a_str = a.to_string();
                cmp_ord(a_str.as_str().cmp(s.as_str()), op)
            }
        }
        (EvalVal::Int(a), Literal::Bool(b)) => cmp_ord(a.cmp(&i64::from(*b)), op),
        (EvalVal::Float(a), Literal::Float(b)) => {
            a.partial_cmp(b).is_some_and(|ord| cmp_ord(ord, op))
        }
        (EvalVal::Float(a), Literal::Int(b)) => {
            let bf = *b as f64;
            a.partial_cmp(&bf).is_some_and(|ord| cmp_ord(ord, op))
        }
        (EvalVal::Float(a), Literal::Str(s)) => {
            if let Ok(b) = s.trim().parse::<f64>() {
                a.partial_cmp(&b).is_some_and(|ord| cmp_ord(ord, op))
            } else {
                let a_str = format_f64_clean(a);
                cmp_ord(a_str.as_str().cmp(s.as_str()), op)
            }
        }
        (EvalVal::Str(a), Literal::Str(b)) => cmp_ord(a.cmp(b.as_str()), op),
        (EvalVal::Str(a), Literal::Int(b)) => {
            if let Ok(ai) = a.trim().parse::<i64>() {
                cmp_ord(ai.cmp(b), op)
            } else {
                let b_str = b.to_string();
                cmp_ord(a.cmp(b_str.as_str()), op)
            }
        }
        (EvalVal::Str(a), Literal::Float(b)) => {
            if let Ok(af) = a.trim().parse::<f64>() {
                af.partial_cmp(b).is_some_and(|ord| cmp_ord(ord, op))
            } else {
                let b_str = format_f64_clean(*b);
                cmp_ord(a.cmp(b_str.as_str()), op)
            }
        }
        _ => false,
    }
}

#[inline]
fn cmp_ord(ord: std::cmp::Ordering, op: CmpOp) -> bool {
    match op {
        CmpOp::Eq => ord == std::cmp::Ordering::Equal,
        CmpOp::Ne => ord != std::cmp::Ordering::Equal,
        CmpOp::Lt => ord == std::cmp::Ordering::Less,
        CmpOp::Le => ord != std::cmp::Ordering::Greater,
        CmpOp::Gt => ord == std::cmp::Ordering::Greater,
        CmpOp::Ge => ord != std::cmp::Ordering::Less,
    }
}

fn eval_mars_in(
    keys: &FilterKeys,
    msg_index: usize,
    key_name: &str,
    choices: &[FilterScalarValue],
    interner: &KeyInterner,
    transient: &HashMap<String, Literal>,
) -> bool {
    if key_name == "param" && !transient.contains_key("param") {
        let sn = HeaderEvalVal::Str(Cow::Borrowed(interner.resolve(keys.short_name)));
        let pid = HeaderEvalVal::Int(keys.param_id);
        return choices
            .iter()
            .any(|c| matches_filter_scalar(&sn, c) || matches_filter_scalar(&pid, c));
    }
    if key_name == "centre" && !transient.contains_key("centre") {
        let sym = HeaderEvalVal::Str(Cow::Borrowed(interner.resolve(keys.centre)));
        let code = HeaderEvalVal::Int(keys.centre_code);
        return choices
            .iter()
            .any(|c| matches_filter_scalar(&sym, c) || matches_filter_scalar(&code, c));
    }
    let lhs = resolve_eval_val(keys, msg_index, key_name, interner, transient);
    let hv = match lhs {
        EvalVal::Int(v) => HeaderEvalVal::Int(v),
        EvalVal::Float(v) => HeaderEvalVal::Float(v),
        EvalVal::Str(s) => HeaderEvalVal::Str(Cow::Borrowed(s)),
        EvalVal::Missing => return false,
    };
    choices.iter().any(|c| matches_filter_scalar(&hv, c))
}

fn eval_expr(
    expr: &Expr,
    keys: &FilterKeys,
    msg_index: usize,
    interner: &KeyInterner,
    transient: &HashMap<String, Literal>,
) -> bool {
    match expr {
        Expr::Bool(b) => *b,
        Expr::Not(e) => !eval_expr(e, keys, msg_index, interner, transient),
        Expr::And(a, b) => {
            eval_expr(a, keys, msg_index, interner, transient)
                && eval_expr(b, keys, msg_index, interner, transient)
        }
        Expr::Or(a, b) => {
            eval_expr(a, keys, msg_index, interner, transient)
                || eval_expr(b, keys, msg_index, interner, transient)
        }
        Expr::Defined(k) => !matches!(
            resolve_eval_val(keys, msg_index, k, interner, transient),
            EvalVal::Missing
        ),
        Expr::Truthy(k) => match resolve_eval_val(keys, msg_index, k, interner, transient) {
            EvalVal::Missing => false,
            EvalVal::Int(v) => v != 0,
            EvalVal::Float(v) => v != 0.0 && !v.is_nan(),
            EvalVal::Str(s) => !s.is_empty() && s != "0" && s != "unknown",
        },
        Expr::Cmp { key, op, val } => {
            eval_cmp_lit(keys, msg_index, key, *op, val, interner, transient)
        }
        Expr::MarsIn {
            key,
            negate,
            choices,
        } => {
            let matched = eval_mars_in(keys, msg_index, key, choices, interner, transient);
            if *negate {
                !matched
            } else {
                matched
            }
        }
        Expr::CmpKey { lhs, op, rhs } => {
            let lv = resolve_eval_val(keys, msg_index, lhs, interner, transient);
            let rv = resolve_eval_val(keys, msg_index, rhs, interner, transient);
            match (lv, rv) {
                (EvalVal::Int(a), EvalVal::Int(b)) => cmp_ord(a.cmp(&b), *op),
                (EvalVal::Float(a), EvalVal::Float(b)) => {
                    a.partial_cmp(&b).is_some_and(|ord| cmp_ord(ord, *op))
                }
                (EvalVal::Int(a), EvalVal::Float(b)) => (a as f64)
                    .partial_cmp(&b)
                    .is_some_and(|ord| cmp_ord(ord, *op)),
                (EvalVal::Float(a), EvalVal::Int(b)) => a
                    .partial_cmp(&(b as f64))
                    .is_some_and(|ord| cmp_ord(ord, *op)),
                (EvalVal::Str(a), EvalVal::Str(b)) => cmp_ord(a.cmp(b), *op),
                (EvalVal::Missing, EvalVal::Missing) => matches!(op, CmpOp::Eq),
                (EvalVal::Missing, _) | (_, EvalVal::Missing) => matches!(op, CmpOp::Ne),
                _ => false,
            }
        }
    }
}

fn format_key_for_template(
    keys: &FilterKeys,
    msg_index: usize,
    key_name: &str,
    fmt: Option<&str>,
    interner: &KeyInterner,
    transient: &HashMap<String, Literal>,
) -> String {
    if let Some(f) = fmt {
        // Handle integer zero-padding / width specifiers like `:04d`, `:02d`, `%04d`, `i4.4`.
        let val = resolve_eval_val(keys, msg_index, key_name, interner, transient);
        if let EvalVal::Int(v) = val {
            if let Some(width) = parse_zero_pad_width(f) {
                return format!("{v:0width$}");
            }
        }
    }

    if let Some(lit) = transient.get(key_name) {
        return match lit {
            Literal::Int(v) => {
                if matches!(key_name, "dataTime" | "validityTime" | "time") {
                    format!("{v:04}")
                } else {
                    v.to_string()
                }
            }
            Literal::Float(f) => format_f64_clean(*f),
            Literal::Str(s) => s.clone(),
            Literal::Bool(b) => if *b { "1" } else { "0" }.to_string(),
        };
    }

    match ResolvedKeyId::from_name(key_name) {
        Some(ResolvedKeyId::DataTime) => format!("{:04}", keys.data_time),
        Some(ResolvedKeyId::ValidityTime) => format!("{:04}", keys.validity_time),
        Some(ResolvedKeyId::Level) => format_f64_clean(keys.level),
        _ => match resolve_eval_val(keys, msg_index, key_name, interner, transient) {
            EvalVal::Int(v) => v.to_string(),
            EvalVal::Float(f) => format_f64_clean(f),
            EvalVal::Str(s) => s.to_string(),
            EvalVal::Missing => "missing".to_string(),
        },
    }
}

fn parse_zero_pad_width(fmt: &str) -> Option<usize> {
    let trimmed = fmt.trim().trim_start_matches('%').trim_end_matches('d');
    if let Some(rest) = trimmed.strip_prefix('0') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            return rest.parse::<usize>().ok();
        }
    }
    if let Some((_, frac)) = trimmed.split_once('.') {
        if !frac.is_empty() && frac.chars().all(|c| c.is_ascii_digit()) {
            return frac.parse::<usize>().ok();
        }
    }
    None
}

/// Render a `[key]` or `[key:fmt]` template string against message keys.
pub fn render_key_template(
    template: &str,
    keys: &FilterKeys,
    msg_index: usize,
    interner: &KeyInterner,
    transient: &HashMap<String, Literal>,
) -> String {
    if !template.contains('[') {
        return template.to_string();
    }
    let mut out = String::with_capacity(template.len() + 16);
    let mut rest = template;
    while let Some(open) = rest.find('[') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        if let Some(close) = after.find(']') {
            let inner = &after[..close];
            let (key_name, fmt) = if let Some((k, f)) = inner.split_once(':') {
                (k.trim(), Some(f.trim()))
            } else if let Some((k, f)) = inner.split_once('%') {
                (k.trim(), Some(f.trim()))
            } else {
                (inner.trim(), None)
            };
            if !key_name.is_empty()
                && key_name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
            {
                out.push_str(&format_key_for_template(
                    keys, msg_index, key_name, fmt, interner, transient,
                ));
                rest = &after[close + 1..];
                continue;
            }
        }
        out.push('[');
        rest = after;
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------------------
// Key Mutation & Repack Specifications
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum MutationOp {
    SetDataDate(i64),
    SetDataTime(u8, u8, u8),
    SetCentreInt(i64),
    SetCentreStr(String),
    SetSubCentre(i64),
    SetDiscipline(u8),
    SetParameterCategory(u8),
    SetParameterNumber(u8),
    SetShortName {
        short_name: String,
        type_of_level: Option<String>,
    },
    SetParamId {
        param_id: i64,
        type_of_level: Option<String>,
    },
    SetLevel(f64),
    SetTopLevel(f64),
    SetBottomLevel(f64),
    SetTypeOfLevel(String),
    SetStartStep(i64),
    SetEndStep(i64),
    SetNumber(u32),
    SetTotalNumber(u32),
    SetNumberOfForecastsInEnsemble(u32),
}

#[derive(Debug, Clone)]
struct MessageWriteJob {
    src_file_idx: u32,
    msg_offset: u64,
    msg_len: u64,
    sub_index: u32,
    is_multifield: bool,
    number_of_points: usize,
    mutations: Vec<MutationOp>,
    packing_override: Option<String>,
    bpv_override: Option<u8>,
    dec_scale_override: Option<i16>,
    append: bool,
}

impl MessageWriteJob {
    #[inline]
    fn is_pure_passthrough(&self) -> bool {
        self.mutations.is_empty()
            && self.packing_override.is_none()
            && self.bpv_override.is_none()
            && self.dec_scale_override.is_none()
            && !self.is_multifield
    }
}

struct EvalExecState<'a> {
    keys: Cow<'a, FilterKeys>,
    msg_index: usize,
    interner: &'a mut KeyInterner,
    reg: &'a Registry,
    transient: HashMap<String, Literal>,
    mutations: Vec<MutationOp>,
    packing_override: Option<String>,
    bpv_override: Option<u8>,
    dec_scale_override: Option<i16>,
    default_output_template: Option<&'a str>,
    default_append: bool,
    writes: Vec<(PathBuf, MessageWriteJob)>,
    printed: Vec<String>,
    skipped: bool,
    src_file_idx: u32,
    msg_offset: u64,
    msg_len: u64,
    sub_index: u32,
    is_multifield: bool,
}

fn parse_filter_data_time_hms(t: i64) -> Result<(u8, u8, u8), FilterError> {
    crate::encode::template::parse_data_time_hms_i64(t)
        .map_err(|e| FilterError::InvalidConfig { msg: e.to_string() })
}

fn parse_step_key_for_validity(step: &StepKey, interner: &KeyInterner) -> Option<(i64, i64)> {
    match step {
        StepKey::Int(v) => Some((*v, 1)),
        StepKey::Text(id) => {
            let s = interner.resolve(*id).trim();
            let split = s
                .find(|c: char| !c.is_ascii_digit() && c != '-')
                .unwrap_or(s.len());
            let num: i64 = s[..split].parse().ok()?;
            let unit_str = s[split..].strip_prefix('x').unwrap_or(&s[split..]);
            let unit = match unit_str {
                "" | "h" => 1,
                "m" => 0,
                "s" => 13,
                "D" => 2,
                "M" => 3,
                "Y" => 4,
                "10Y" => 5,
                "30Y" => 6,
                "C" => 7,
                "3h" => 10,
                "6h" => 11,
                "12h" => 12,
                "15m" => 14,
                "30m" => 15,
                _ => return None,
            };
            Some((num, unit))
        }
        StepKey::Unavailable => None,
    }
}

fn format_step_for_unit_str(val_in_unit: i64, unit: i64) -> String {
    if unit == 1 {
        return val_in_unit.to_string();
    }
    let abbr = step_unit_abbrev(unit);
    if abbr.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        format!("{val_in_unit}x{abbr}")
    } else {
        format!("{val_in_unit}{abbr}")
    }
}

fn apply_stat_step_in_state(
    k_mut: &mut FilterKeys,
    interner: &mut KeyInterner,
    val_hours: i64,
    is_start: bool,
) -> Result<(), FilterError> {
    let is_stat = k_mut.is_statistical
        || interner.resolve(k_mut.step_type) != "instant"
        || k_mut.start_step != k_mut.end_step;
    if !is_stat {
        k_mut.start_step = StepKey::Int(val_hours);
        k_mut.end_step = StepKey::Int(val_hours);
        k_mut.step_str = interner.intern(&val_hours.to_string());
        let (vd, vt) = compute_validity_datetime(k_mut.data_date, k_mut.data_time, val_hours, 1);
        k_mut.validity_date = vd;
        k_mut.validity_time = vt;
        return Ok(());
    }

    let new_sec = i128::from(val_hours) * 3600;
    let peer = if is_start {
        k_mut.end_step
    } else {
        k_mut.start_step
    };
    let peer_parsed = parse_step_key_for_validity(&peer, interner)
        .and_then(|(v, u)| step_unit_to_seconds(u).map(|u_sec| (v, u, i128::from(u_sec))));

    if let Some((peer_v, peer_u, peer_u_sec)) = peer_parsed {
        let peer_sec = i128::from(peer_v) * peer_u_sec;
        let (start_sec, end_sec) = if is_start {
            if new_sec > peer_sec {
                return Err(FilterError::InvalidConfig {
                    msg: format!("statistical time range startStep ({val_hours}h) exceeds endStep"),
                });
            }
            (new_sec, peer_sec)
        } else {
            if new_sec < peer_sec {
                return Err(FilterError::InvalidConfig {
                    msg: format!(
                        "statistical time range endStep ({val_hours}h) precedes startStep"
                    ),
                });
            }
            (peer_sec, new_sec)
        };

        if start_sec % 3600 == 0 && end_sec % 3600 == 0 {
            let s_h = (start_sec / 3600) as i64;
            let e_h = (end_sec / 3600) as i64;
            k_mut.start_step = StepKey::Int(s_h);
            k_mut.end_step = StepKey::Int(e_h);
            k_mut.step_str = if s_h == e_h {
                interner.intern(&s_h.to_string())
            } else {
                interner.intern(&format!("{s_h}-{e_h}"))
            };
        } else {
            let unit = if start_sec % peer_u_sec == 0 && end_sec % peer_u_sec == 0 {
                peer_u
            } else if start_sec % 60 == 0 && end_sec % 60 == 0 {
                0
            } else {
                13
            };
            let u_sec = i128::from(step_unit_to_seconds(unit).unwrap_or(1));
            let s_u = (start_sec / u_sec) as i64;
            let e_u = (end_sec / u_sec) as i64;
            let s_text = format_step_for_unit_str(s_u, unit);
            let e_text = format_step_for_unit_str(e_u, unit);
            let step_s = if s_text == e_text {
                interner.intern(&s_text)
            } else {
                interner.intern(&format!("{s_text}-{e_text}"))
            };
            k_mut.start_step = if unit == 1 {
                StepKey::Int(s_u)
            } else {
                StepKey::Text(interner.intern(&s_text))
            };
            k_mut.end_step = if unit == 1 {
                StepKey::Int(e_u)
            } else {
                StepKey::Text(interner.intern(&e_text))
            };
            k_mut.step_str = step_s;
        }

        let (end_v, end_u) = if end_sec % 3600 == 0 {
            ((end_sec / 3600) as i64, 1)
        } else if end_sec % 60 == 0 {
            ((end_sec / 60) as i64, 0)
        } else {
            (end_sec as i64, 13)
        };
        let (vd, vt) = compute_validity_datetime(k_mut.data_date, k_mut.data_time, end_v, end_u);
        k_mut.validity_date = vd;
        k_mut.validity_time = vt;
    } else if is_start {
        k_mut.start_step = StepKey::Int(val_hours);
        k_mut.step_str = interner.intern(&val_hours.to_string());
    } else {
        k_mut.end_step = StepKey::Int(val_hours);
        k_mut.step_str = interner.intern(&val_hours.to_string());
        let (vd, vt) = compute_validity_datetime(k_mut.data_date, k_mut.data_time, val_hours, 1);
        k_mut.validity_date = vd;
        k_mut.validity_time = vt;
    }
    Ok(())
}

fn lookup_grib1_type_of_level(
    reg: &Registry,
    centre: i64,
    sub_centre: i64,
    tol: &str,
) -> Option<u8> {
    const COMMON_CODES: [u8; 25] = [
        1, 100, 102, 105, 109, 111, 112, 200, 101, 103, 104, 106, 107, 108, 110, 113, 114, 115,
        116, 117, 119, 120, 121, 125, 128,
    ];
    let mut f = Grib1Fields {
        centre,
        sub_centre,
        table2_version: 128,
        indicator_of_parameter: 130,
        ..Default::default()
    };
    for &code in &COMMON_CODES {
        f.indicator_of_type_of_level = code as i64;
        if resolve_grib1(reg, &f).type_of_level == tol {
            return Some(code);
        }
    }
    for code in 0u8..=255 {
        if COMMON_CODES.contains(&code) {
            continue;
        }
        f.indicator_of_type_of_level = code as i64;
        if resolve_grib1(reg, &f).type_of_level == tol {
            return Some(code);
        }
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "resolves GRIB1 parameter identity from registry using centre, sub-centre, table version, level, and target key overrides"
)]
fn lookup_grib1_param(
    reg: &Registry,
    centre: i64,
    sub_centre: i64,
    cur_tv: u8,
    level_type: u8,
    level: Option<i64>,
    target_sn: Option<&str>,
    target_pid: Option<i64>,
) -> Option<(u8, u8, i64, String)> {
    let mut candidate_tvs: Vec<u8> = Vec::with_capacity(6);
    if cur_tv > 0 {
        candidate_tvs.push(cur_tv);
    }
    let defaults: &[u8] = if centre == 98 || sub_centre == 98 {
        &[128, 2, 3, 129, 140]
    } else {
        &[2, 3, 128]
    };
    for &tv in defaults {
        if !candidate_tvs.contains(&tv) {
            candidate_tvs.push(tv);
        }
    }
    let mut f = Grib1Fields {
        centre,
        sub_centre,
        indicator_of_type_of_level: level_type as i64,
        level,
        ..Default::default()
    };
    for tv in candidate_tvs {
        f.table2_version = tv as i64;
        for iop in 1u8..=254 {
            f.indicator_of_parameter = iop as i64;
            let r = resolve_grib1(reg, &f);
            let sn_match =
                target_sn.is_some_and(|s| r.short_name == s && r.short_name != "unknown");
            let pid_match = target_pid.is_some_and(|p| r.param_id == p && r.param_id != 0);
            if sn_match || pid_match {
                return Some((tv, iop, r.param_id, r.short_name));
            }
        }
    }
    None
}

#[expect(
    clippy::type_complexity,
    reason = "returns the 6-tuple of optional GRIB2 first/second fixed-surface (type, scale, value) fields"
)]
fn surface_fields_with_bottom_for_type_of_level(
    tol: Option<&str>,
    level: f64,
    bottom_level: Option<i64>,
) -> (
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
    Option<i64>,
) {
    match tol.and_then(classify_grib2_type_of_level) {
        Some(Grib2LevelSurfaceKind::DualValueless { first, second }) => (
            Some(i64::from(first)),
            None,
            None,
            Some(i64::from(second)),
            None,
            None,
        ),
        Some(Grib2LevelSurfaceKind::Single {
            surface,
            multiplier,
        }) => (
            Some(i64::from(surface)),
            Some(0),
            Some((level * multiplier).round() as i64),
            Some(255),
            None,
            None,
        ),
        Some(Grib2LevelSurfaceKind::Layer {
            surface,
            multiplier,
        }) => (
            Some(i64::from(surface)),
            Some(0),
            Some((level * multiplier).round() as i64),
            Some(i64::from(surface)),
            Some(0),
            bottom_level.map(|b| (b as f64 * multiplier).round() as i64),
        ),
        None => (None, Some(0), None, Some(255), None, None),
    }
}

fn lookup_grib2_param_or_err(
    reg: &Registry,
    sn: Option<&str>,
    pid: Option<i64>,
    tol: Option<&str>,
) -> Result<
    (
        gribx_registry::Grib2ParamSpec,
        gribx_registry::Grib2PinnedSurface,
    ),
    FilterError,
> {
    reg.lookup_grib2_param_with_surface(sn, pid, tol)
        .ok_or_else(|| FilterError::Unsupported {
            msg: match (sn, pid) {
                (Some(s), _) => format!(
                    "cannot map GRIB2 shortName '{s}' (typeOfLevel={:?})",
                    tol.unwrap_or("unknown")
                ),
                (_, Some(id)) => format!(
                    "cannot map GRIB2 paramId {id} (typeOfLevel={:?})",
                    tol.unwrap_or("unknown")
                ),
                _ => "cannot map empty GRIB2 parameter".to_string(),
            },
        })
}

impl<'a> EvalExecState<'a> {
    fn apply_grib2_param_in_state(
        &mut self,
        sn: Option<&str>,
        pid: Option<i64>,
        tol_opt: Option<&str>,
    ) -> Result<(), FilterError> {
        let (spec, pinned) = lookup_grib2_param_or_err(self.reg, sn, pid, tol_opt)?;

        let centre = self.keys.centre_code;
        let sub_centre = self.keys.sub_centre;
        let k_mut = self.keys.to_mut();
        k_mut.discipline = spec.discipline;
        k_mut.parameter_category = spec.parameter_category;
        k_mut.parameter_number = spec.parameter_number;

        let (cur_t1, cur_sf1, cur_sv1, cur_t2, cur_sf2, cur_sv2) =
            surface_fields_with_bottom_for_type_of_level(tol_opt, k_mut.level, k_mut.bottom_level);
        let first_valueless_reset = pinned
            .type_of_first_fixed_surface
            .is_some_and(|t| t == 255 || is_valueless_grib2_surface(t));
        let t1 = pinned.type_of_first_fixed_surface.map(i64::from).or(cur_t1);
        let sf1 = match pinned.scale_factor_of_first_fixed_surface {
            Some(v) => v.map(i64::from),
            None if first_valueless_reset => None,
            None => cur_sf1,
        };
        let sv1 = match pinned.scaled_value_of_first_fixed_surface {
            Some(v) => v.map(i64::from),
            None if first_valueless_reset => None,
            None => cur_sv1,
        };
        let reset_second_missing = pinned.type_of_first_fixed_surface.is_some()
            && matches!(pinned.type_of_second_fixed_surface, None | Some(255));
        let (t2, sf2, sv2) = if reset_second_missing {
            (Some(255), None, None)
        } else {
            let second_valueless_reset = pinned
                .type_of_second_fixed_surface
                .is_some_and(|t| t == 255 || is_valueless_grib2_surface(t));
            let t2 = pinned
                .type_of_second_fixed_surface
                .map(i64::from)
                .or(cur_t2);
            let sf2 = match pinned.scale_factor_of_second_fixed_surface {
                Some(v) => v.map(i64::from),
                None if second_valueless_reset => None,
                None => cur_sf2,
            };
            let sv2 = match pinned.scaled_value_of_second_fixed_surface {
                Some(v) => v.map(i64::from),
                None if second_valueless_reset => None,
                None => cur_sv2,
            };
            (t2, sf2, sv2)
        };

        let f = Grib2Fields {
            discipline: spec.discipline as i64,
            parameter_category: spec.parameter_category as i64,
            parameter_number: spec.parameter_number as i64,
            centre,
            sub_centre,
            type_of_first_fixed_surface: t1,
            scale_factor_of_first_fixed_surface: sf1,
            scaled_value_of_first_fixed_surface: sv1,
            type_of_second_fixed_surface: t2,
            scale_factor_of_second_fixed_surface: sf2,
            scaled_value_of_second_fixed_surface: sv2,
            tables_version: 35,
            ..Default::default()
        };
        let resolved = resolve_grib2(self.reg, &f);

        if !pinned.is_empty() {
            k_mut.level = resolved.level;
            k_mut.top_level = Some(compute_g2_surface_level(t1, sf1, sv1, 0).0.round() as i64);
            k_mut.bottom_level = t2
                .filter(|&t| t != 255)
                .map(|t| compute_g2_surface_level(Some(t), sf2, sv2, 0).0.round() as i64);
            if !resolved.type_of_level.is_empty() && resolved.type_of_level != "unknown" {
                k_mut.type_of_level = self.interner.intern(&resolved.type_of_level);
            }
        }

        if let Some(s) = sn {
            if resolved.param_id != 0 {
                k_mut.param_id = resolved.param_id;
            }
            k_mut.short_name = self.interner.intern(s);
            k_mut.cf_var_name = if resolved.cf_var_name != "unknown" {
                self.interner.intern(&resolved.cf_var_name)
            } else {
                k_mut.short_name
            };
        } else if let Some(id) = pid {
            k_mut.param_id = id;
            if resolved.short_name != "unknown" {
                k_mut.short_name = self.interner.intern(&resolved.short_name);
                k_mut.cf_var_name = if resolved.cf_var_name != "unknown" {
                    self.interner.intern(&resolved.cf_var_name)
                } else {
                    k_mut.short_name
                };
            }
        }
        if resolved.name != "unknown" {
            k_mut.name = self.interner.intern(&resolved.name);
        }
        if resolved.units != "unknown" {
            k_mut.units = self.interner.intern(&resolved.units);
        }
        Ok(())
    }

    fn set_param_by_short_name(&mut self, sn: String) -> Result<(), FilterError> {
        let edition = self.keys.edition;
        let centre = self.keys.centre_code;
        let sub_centre = self.keys.sub_centre;
        let cur_tv = self.keys.parameter_category;
        let level_round = self.keys.level.round() as i64;
        let tol = self.interner.resolve(self.keys.type_of_level).to_string();
        let tol_opt = (!tol.is_empty() && tol != "unknown").then_some(tol.clone());

        if edition == 1 {
            let level_type =
                lookup_grib1_type_of_level(self.reg, centre, sub_centre, &tol).unwrap_or(100);
            let (tv, iop, pid, _) = lookup_grib1_param(
                self.reg,
                centre,
                sub_centre,
                cur_tv,
                level_type,
                Some(level_round),
                Some(&sn),
                None,
            )
            .ok_or_else(|| FilterError::Unsupported {
                msg: format!(
                    "cannot map GRIB1 shortName '{sn}' for centre={centre} table2Version={cur_tv}"
                ),
            })?;
            let k_mut = self.keys.to_mut();
            k_mut.parameter_category = tv;
            k_mut.parameter_number = iop;
            if pid != 0 {
                k_mut.param_id = pid;
            }
            k_mut.short_name = self.interner.intern(&sn);
            k_mut.cf_var_name = k_mut.short_name;
            self.mutations.push(MutationOp::SetShortName {
                short_name: sn,
                type_of_level: tol_opt,
            });
            return Ok(());
        }

        self.apply_grib2_param_in_state(Some(&sn), None, tol_opt.as_deref())?;
        self.mutations.push(MutationOp::SetShortName {
            short_name: sn,
            type_of_level: tol_opt,
        });
        Ok(())
    }

    fn set_param_by_id(&mut self, pid: i64) -> Result<(), FilterError> {
        let edition = self.keys.edition;
        let centre = self.keys.centre_code;
        let sub_centre = self.keys.sub_centre;
        let cur_tv = self.keys.parameter_category;
        let level_round = self.keys.level.round() as i64;
        let tol = self.interner.resolve(self.keys.type_of_level).to_string();
        let tol_opt = (!tol.is_empty() && tol != "unknown").then_some(tol.clone());

        if edition == 1 {
            let level_type =
                lookup_grib1_type_of_level(self.reg, centre, sub_centre, &tol).unwrap_or(100);
            let (tv, iop, _, resolved_sn) = lookup_grib1_param(
                self.reg,
                centre,
                sub_centre,
                cur_tv,
                level_type,
                Some(level_round),
                None,
                Some(pid),
            )
            .ok_or_else(|| FilterError::Unsupported {
                msg: format!(
                    "cannot map GRIB1 paramId {pid} for centre={centre} table2Version={cur_tv}"
                ),
            })?;
            let k_mut = self.keys.to_mut();
            k_mut.parameter_category = tv;
            k_mut.parameter_number = iop;
            k_mut.param_id = pid;
            if resolved_sn != "unknown" {
                k_mut.short_name = self.interner.intern(&resolved_sn);
                k_mut.cf_var_name = k_mut.short_name;
            }
            self.mutations.push(MutationOp::SetParamId {
                param_id: pid,
                type_of_level: tol_opt,
            });
            return Ok(());
        }

        self.apply_grib2_param_in_state(None, Some(pid), tol_opt.as_deref())?;
        self.mutations.push(MutationOp::SetParamId {
            param_id: pid,
            type_of_level: tol_opt,
        });
        Ok(())
    }

    fn apply_set(&mut self, key: &str, value: &SetValue) -> Result<(), FilterError> {
        let lit = match value {
            SetValue::Literal(l) => l.clone(),
            SetValue::Template(tpl) => {
                let s = render_key_template(
                    tpl,
                    &self.keys,
                    self.msg_index,
                    self.interner,
                    &self.transient,
                );
                Literal::Str(s)
            }
            SetValue::Key(src_k) => {
                match resolve_eval_val(
                    &self.keys,
                    self.msg_index,
                    src_k,
                    self.interner,
                    &self.transient,
                ) {
                    EvalVal::Int(v) => Literal::Int(v),
                    EvalVal::Float(v) => Literal::Float(v),
                    EvalVal::Str(s) => Literal::Str(s.to_string()),
                    EvalVal::Missing => Literal::Str(String::new()),
                }
            }
        };

        let lit_to_i64 = |l: &Literal| -> Option<i64> {
            match l {
                Literal::Int(v) => Some(*v),
                Literal::Float(f) => Some(f.round() as i64),
                Literal::Str(s) => s.trim().parse::<i64>().ok(),
                Literal::Bool(b) => Some(i64::from(*b)),
            }
        };
        let lit_to_f64 = |l: &Literal| -> Option<f64> {
            match l {
                Literal::Int(v) => Some(*v as f64),
                Literal::Float(f) => Some(*f),
                Literal::Str(s) => s.trim().parse::<f64>().ok(),
                Literal::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            }
        };
        let lit_to_str = |l: &Literal| -> String {
            match l {
                Literal::Str(s) => s.clone(),
                Literal::Int(v) => v.to_string(),
                Literal::Float(f) => format_f64_clean(*f),
                Literal::Bool(b) => if *b { "1" } else { "0" }.to_string(),
            }
        };

        let k_mut = self.keys.to_mut();
        match ResolvedKeyId::from_name(key) {
            Some(ResolvedKeyId::DataDate) => {
                let d = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid dataDate value in set: {lit:?}"),
                })?;
                k_mut.data_date = d;
                if let Some((step_v, step_u)) =
                    parse_step_key_for_validity(&k_mut.end_step, self.interner)
                {
                    let (vd, vt) = compute_validity_datetime(d, k_mut.data_time, step_v, step_u);
                    k_mut.validity_date = vd;
                    k_mut.validity_time = vt;
                }
                self.mutations.push(MutationOp::SetDataDate(d));
            }
            Some(ResolvedKeyId::DataTime) => {
                let t = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid dataTime value in set: {lit:?}"),
                })?;
                let (hh, mm, ss) = parse_filter_data_time_hms(t)?;
                let hhmm = i64::from(hh) * 100 + i64::from(mm);
                k_mut.data_time = hhmm;
                if let Some((step_v, step_u)) =
                    parse_step_key_for_validity(&k_mut.end_step, self.interner)
                {
                    let (vd, vt) = compute_validity_datetime(k_mut.data_date, hhmm, step_v, step_u);
                    k_mut.validity_date = vd;
                    k_mut.validity_time = vt;
                }
                self.mutations.push(MutationOp::SetDataTime(hh, mm, ss));
            }
            Some(ResolvedKeyId::Centre) => match &lit {
                Literal::Int(code) => {
                    k_mut.centre_code = *code;
                    let (abbrev, _) = self.reg.centre(k_mut.edition, *code);
                    k_mut.centre = self.interner.intern(abbrev);
                    self.mutations.push(MutationOp::SetCentreInt(*code));
                }
                _ => {
                    let s = lit_to_str(&lit);
                    let code = self.reg.centre_code(k_mut.edition, &s).ok_or_else(|| {
                        FilterError::Unsupported {
                            msg: format!("unknown GRIB{} centre abbreviation '{s}'", k_mut.edition),
                        }
                    })?;
                    k_mut.centre_code = code;
                    let (abbrev, _) = self.reg.centre(k_mut.edition, code);
                    k_mut.centre = self.interner.intern(abbrev);
                    self.mutations.push(MutationOp::SetCentreStr(s));
                }
            },
            Some(ResolvedKeyId::SubCentre) => {
                let sc = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid subCentre value in set: {lit:?}"),
                })?;
                k_mut.sub_centre = sc;
                self.mutations.push(MutationOp::SetSubCentre(sc));
            }
            Some(ResolvedKeyId::Discipline) => {
                if k_mut.edition == 1 {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB1 does not support `set discipline`".to_string(),
                    });
                }
                let d = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid discipline value in set: {lit:?}"),
                })?;
                k_mut.discipline = d as u8;
                self.mutations.push(MutationOp::SetDiscipline(d as u8));
            }
            Some(ResolvedKeyId::ParameterCategory) => {
                if k_mut.edition == 1 {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB1 does not support `set parameterCategory`".to_string(),
                    });
                }
                let c = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid parameterCategory value in set: {lit:?}"),
                })?;
                k_mut.parameter_category = c as u8;
                self.mutations
                    .push(MutationOp::SetParameterCategory(c as u8));
            }
            Some(ResolvedKeyId::ParameterNumber) => {
                let n = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid parameterNumber value in set: {lit:?}"),
                })?;
                k_mut.parameter_number = n as u8;
                self.mutations.push(MutationOp::SetParameterNumber(n as u8));
            }
            Some(ResolvedKeyId::ShortName) => {
                let sn = lit_to_str(&lit);
                self.set_param_by_short_name(sn)?;
            }
            Some(ResolvedKeyId::Param) => {
                let numeric_pid = match &lit {
                    Literal::Int(pid) => Some(*pid),
                    Literal::Str(s)
                        if !s.trim().is_empty() && s.trim().bytes().all(|b| b.is_ascii_digit()) =>
                    {
                        s.trim().parse::<i64>().ok()
                    }
                    _ => None,
                };
                if let Some(pid) = numeric_pid {
                    self.set_param_by_id(pid)?;
                } else {
                    let sn = lit_to_str(&lit);
                    self.set_param_by_short_name(sn)?;
                }
            }
            Some(ResolvedKeyId::ParamId) => {
                let pid = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid paramId value in set: {lit:?}"),
                })?;
                self.set_param_by_id(pid)?;
            }
            Some(ResolvedKeyId::Level) => {
                let lvl = lit_to_f64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid level value in set: {lit:?}"),
                })?;
                if k_mut.edition == 1
                    && (!lvl.is_finite() || lvl.round() < 0.0 || lvl.round() > 65534.0)
                {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("GRIB1 level {lvl} out of range 0..=65534"),
                    });
                }
                k_mut.level = lvl;
                k_mut.top_level = Some(lvl.round() as i64);
                self.mutations.push(MutationOp::SetLevel(lvl));
            }
            Some(ResolvedKeyId::TopLevel) => {
                let lvl = lit_to_f64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid topLevel value in set: {lit:?}"),
                })?;
                if k_mut.edition == 1
                    && (!lvl.is_finite() || lvl.round() < 0.0 || lvl.round() > 65534.0)
                {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("GRIB1 topLevel {lvl} out of range 0..=65534"),
                    });
                }
                k_mut.level = lvl;
                k_mut.top_level = Some(lvl.round() as i64);
                self.mutations.push(MutationOp::SetTopLevel(lvl));
            }
            Some(ResolvedKeyId::BottomLevel) => {
                let lvl = lit_to_f64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid bottomLevel value in set: {lit:?}"),
                })?;
                if k_mut.edition == 2 && k_mut.bottom_level.is_none() {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB2 message has no second fixed surface (typeOfSecondFixedSurface == 255)".to_string(),
                    });
                }
                if k_mut.edition == 1
                    && (!lvl.is_finite() || lvl.round() < 0.0 || lvl.round() > 65534.0)
                {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("GRIB1 bottomLevel {lvl} out of range 0..=65534"),
                    });
                }
                k_mut.bottom_level = Some(lvl.round() as i64);
                self.mutations.push(MutationOp::SetBottomLevel(lvl));
            }
            Some(ResolvedKeyId::TypeOfLevel) => {
                let tol = lit_to_str(&lit);
                if k_mut.edition == 1 {
                    if lookup_grib1_type_of_level(
                        self.reg,
                        k_mut.centre_code,
                        k_mut.sub_centre,
                        &tol,
                    )
                    .is_none()
                    {
                        return Err(FilterError::Unsupported {
                            msg: format!("unsupported GRIB1 typeOfLevel '{tol}'"),
                        });
                    }
                } else {
                    let kind = classify_grib2_type_of_level(&tol).ok_or_else(|| {
                        FilterError::Unsupported {
                            msg: format!("unsupported GRIB2 typeOfLevel '{tol}'"),
                        }
                    })?;
                    match kind {
                        Grib2LevelSurfaceKind::DualValueless { .. } => {
                            k_mut.level = 0.0;
                            k_mut.top_level = Some(0);
                            k_mut.bottom_level = Some(0);
                        }
                        Grib2LevelSurfaceKind::Single { surface, .. } => {
                            let is_new_gv = surface == 150
                                && !matches!(
                                    self.interner.resolve(k_mut.type_of_level),
                                    "generalVertical" | "generalVerticalLayer"
                                );
                            if is_valueless_grib2_surface(surface) || is_new_gv {
                                k_mut.level = 0.0;
                                k_mut.top_level = Some(0);
                            }
                            k_mut.bottom_level = None;
                        }
                        Grib2LevelSurfaceKind::Layer { surface, .. } => {
                            let prev_tol = self.interner.resolve(k_mut.type_of_level);
                            if surface == 150
                                && !matches!(prev_tol, "generalVertical" | "generalVerticalLayer")
                            {
                                k_mut.level = 0.0;
                                k_mut.top_level = Some(0);
                            }
                            let prev_t2 =
                                classify_grib2_type_of_level(prev_tol).and_then(|pk| match pk {
                                    Grib2LevelSurfaceKind::Layer { surface: ps, .. } => Some(ps),
                                    Grib2LevelSurfaceKind::Single { .. } => None,
                                    Grib2LevelSurfaceKind::DualValueless { second, .. } => {
                                        Some(second)
                                    }
                                });
                            if k_mut.bottom_level.is_none() || prev_t2 != Some(surface) {
                                k_mut.bottom_level = Some(0);
                            }
                        }
                    }
                }
                k_mut.type_of_level = self.interner.intern(&tol);
                self.mutations.push(MutationOp::SetTypeOfLevel(tol));
            }
            Some(id @ (ResolvedKeyId::Step | ResolvedKeyId::EndStep)) => {
                let key_name = if matches!(id, ResolvedKeyId::Step) {
                    "step"
                } else {
                    "endStep"
                };
                let end = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid {key_name} value in set: {lit:?}"),
                })?;
                if k_mut.edition == 1 && !(0..=65535).contains(&end) {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("GRIB1 {key_name} {end} out of u16 range 0..=65535"),
                    });
                }
                apply_stat_step_in_state(k_mut, self.interner, end, false)?;
                self.mutations.push(MutationOp::SetEndStep(end));
            }
            Some(ResolvedKeyId::StartStep) => {
                let st = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid startStep value in set: {lit:?}"),
                })?;
                if k_mut.edition == 1 && !(0..=65535).contains(&st) {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("GRIB1 startStep {st} out of u16 range 0..=65535"),
                    });
                }
                apply_stat_step_in_state(k_mut, self.interner, st, true)?;
                self.mutations.push(MutationOp::SetStartStep(st));
            }
            Some(ResolvedKeyId::Number) => {
                if k_mut.edition == 1 && k_mut.number.is_none() {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB1 message has no ensemble perturbationNumber local definition field"
                            .to_string(),
                    });
                }
                let num = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid number value in set: {lit:?}"),
                })?;
                let num_u32 = if k_mut.edition == 1 {
                    u8::try_from(num)
                        .map(u32::from)
                        .map_err(|_| FilterError::InvalidConfig {
                            msg: format!("number value {num} out of u8 range 0..=255"),
                        })?
                } else {
                    u32::try_from(num).map_err(|_| FilterError::InvalidConfig {
                        msg: format!("number value {num} out of u32 range"),
                    })?
                };
                k_mut.number = Some(num);
                self.mutations.push(MutationOp::SetNumber(num_u32));
            }
            Some(
                id @ (ResolvedKeyId::TotalNumber | ResolvedKeyId::NumberOfForecastsInEnsemble),
            ) => {
                let is_ens = matches!(id, ResolvedKeyId::NumberOfForecastsInEnsemble);
                let label = if is_ens {
                    "numberOfForecastsInEnsemble"
                } else {
                    "totalNumber"
                };
                let cur_val = if is_ens {
                    k_mut.number_of_forecasts_in_ensemble
                } else {
                    k_mut.total_number
                };
                if k_mut.edition == 1 && cur_val.is_none() {
                    return Err(FilterError::Unsupported {
                        msg: format!(
                            "GRIB1 message has no ensemble {label} local definition field"
                        ),
                    });
                }
                let tot = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid {label} value in set: {lit:?}"),
                })?;
                let tot_u32 = if k_mut.edition == 1 {
                    u8::try_from(tot)
                        .map(u32::from)
                        .map_err(|_| FilterError::InvalidConfig {
                            msg: format!("{label} value {tot} out of u8 range 0..=255"),
                        })?
                } else {
                    u32::try_from(tot).map_err(|_| FilterError::InvalidConfig {
                        msg: format!("{label} value {tot} out of u32 range"),
                    })?
                };
                if is_ens {
                    k_mut.number_of_forecasts_in_ensemble = Some(tot);
                    if k_mut.edition == 2 && !k_mut.is_cluster_pdt {
                        k_mut.total_number = Some(tot);
                    }
                    self.mutations
                        .push(MutationOp::SetNumberOfForecastsInEnsemble(tot_u32));
                } else {
                    k_mut.total_number = Some(tot);
                    if k_mut.edition == 2 && !k_mut.is_cluster_pdt {
                        k_mut.number_of_forecasts_in_ensemble = Some(tot);
                    }
                    self.mutations.push(MutationOp::SetTotalNumber(tot_u32));
                }
            }
            Some(ResolvedKeyId::PackingType) => {
                let pt = lit_to_str(&lit);
                k_mut.packing_type = self.interner.intern(&pt);
                self.packing_override = Some(pt);
            }
            Some(ResolvedKeyId::BitsPerValue) => {
                let bpv = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                    msg: format!("invalid bitsPerValue in set: {lit:?}"),
                })?;
                if !(0..=64).contains(&bpv) {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("bitsPerValue {bpv} out of range 0..=64"),
                    });
                }
                k_mut.bits_per_value = bpv as u8;
                self.bpv_override = Some(bpv as u8);
            }
            _ => {
                if key == "decimalScaleFactor" {
                    let ds = lit_to_i64(&lit).ok_or_else(|| FilterError::InvalidConfig {
                        msg: format!("invalid decimalScaleFactor in set: {lit:?}"),
                    })?;
                    self.dec_scale_override = Some(ds as i16);
                } else {
                    self.transient.insert(key.to_string(), lit);
                }
            }
        }
        Ok(())
    }

    fn exec_stmts(&mut self, stmts: &[CompiledStmt]) -> Result<(), FilterError> {
        for stmt in stmts {
            if self.skipped {
                break;
            }
            match stmt {
                CompiledStmt::Skip => {
                    self.skipped = true;
                    break;
                }
                CompiledStmt::Set { key, value, .. } => {
                    self.apply_set(key, value)?;
                }
                CompiledStmt::Print { template } => {
                    let rendered = render_key_template(
                        template,
                        &self.keys,
                        self.msg_index,
                        self.interner,
                        &self.transient,
                    );
                    self.printed.push(rendered);
                }
                CompiledStmt::Write { template, append } => {
                    let tpl = template
                        .as_deref()
                        .or(self.default_output_template)
                        .ok_or_else(|| FilterError::InvalidConfig {
                            msg: "`write;` statement has no path and no default output_template"
                                .to_string(),
                        })?;
                    let path_str = render_key_template(
                        tpl,
                        &self.keys,
                        self.msg_index,
                        self.interner,
                        &self.transient,
                    );
                    let dest = PathBuf::from(path_str);
                    let job = MessageWriteJob {
                        src_file_idx: self.src_file_idx,
                        msg_offset: self.msg_offset,
                        msg_len: self.msg_len,
                        sub_index: self.sub_index,
                        is_multifield: self.is_multifield,
                        number_of_points: self.keys.number_of_points,
                        mutations: self.mutations.clone(),
                        packing_override: self.packing_override.clone(),
                        bpv_override: self.bpv_override,
                        dec_scale_override: self.dec_scale_override,
                        append: *append || self.default_append,
                    };
                    self.writes.push((dest, job));
                }
                CompiledStmt::If {
                    branches,
                    else_branch,
                } => {
                    let mut matched = false;
                    for (cond, body) in branches {
                        if eval_expr(
                            cond,
                            &self.keys,
                            self.msg_index,
                            self.interner,
                            &self.transient,
                        ) {
                            self.exec_stmts(body)?;
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        if let Some(eb) = else_branch {
                            self.exec_stmts(eb)?;
                        }
                    }
                }
                CompiledStmt::Switch {
                    keys: sw_keys,
                    col_kinds,
                    table,
                    else_branch,
                } => {
                    let body_opt = if sw_keys.len() <= 4 {
                        let mut vals = [SwitchVal::Int(0); 4];
                        let mut ok = true;
                        for (i, (&rk, &kind)) in sw_keys.iter().zip(col_kinds.iter()).enumerate() {
                            if let Some(sv) = extract_switch_val(&self.keys, rk, kind) {
                                vals[i] = sv;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            let sk = SwitchKey::Inline {
                                len: sw_keys.len() as u8,
                                vals,
                            };
                            table.get(&sk)
                        } else {
                            None
                        }
                    } else {
                        let mut tuple = Vec::with_capacity(sw_keys.len());
                        let mut ok = true;
                        for (&rk, &kind) in sw_keys.iter().zip(col_kinds.iter()) {
                            if let Some(sv) = extract_switch_val(&self.keys, rk, kind) {
                                tuple.push(sv);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            table.get(&SwitchKey::Heap(tuple))
                        } else {
                            None
                        }
                    };
                    if let Some(body) = body_opt {
                        self.exec_stmts(body)?;
                        continue;
                    }
                    if let Some(eb) = else_branch {
                        self.exec_stmts(eb)?;
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// High-Level Filter & Repack Execution (Pass-Through + Bounded-Wavefront)
// ---------------------------------------------------------------------------

/// Summary report returned by `filter_grib_*` and `repack_grib_*`.
#[derive(Debug, Clone)]
pub struct FilterReport {
    pub total_messages: usize,
    pub matched_messages: usize,
    pub written_messages: usize,
    pub skipped_messages: usize,
    pub bytes_written: u64,
    pub output_files: Vec<PathBuf>,
    pub printed: Vec<String>,
    pub used_passthrough: bool,
    pub used_switch_fast_path: bool,
}

/// Progress output target for [`filter_grib_files_with_progress`] and
/// [`repack_grib_files_with_progress`].
pub enum ProgressTarget<'a> {
    /// Pure-Rust, zero-GIL stderr progress bar (adapts cleanly to TTY/line/worker contexts).
    Stderr {
        label: &'static str,
        mode: ProgressMode,
        is_child_worker: bool,
        target_name: Option<String>,
    },
    /// Caller-thread callback invoked at wavefront/batch/streaming boundaries.
    Callback(&'a mut dyn FnMut(WriteProgress) -> Result<(), FilterError>),
}

enum ProgressDriver<'a> {
    None,
    Stderr(ProgressReporter),
    Callback {
        cb: &'a mut dyn FnMut(WriteProgress) -> Result<(), FilterError>,
        start: std::time::Instant,
        total_messages: Option<usize>,
    },
}

impl<'a> ProgressDriver<'a> {
    fn new(
        target: Option<ProgressTarget<'a>>,
        compression_name: &'static str,
        total_messages: Option<usize>,
    ) -> Self {
        match target {
            None => Self::None,
            Some(ProgressTarget::Stderr {
                label,
                mode,
                is_child_worker,
                target_name,
            }) => {
                let rep = ProgressReporter::for_stderr(
                    label,
                    compression_name,
                    total_messages,
                    target_name,
                    mode,
                    is_child_worker,
                );
                if rep.is_enabled() {
                    Self::Stderr(rep)
                } else {
                    Self::None
                }
            }
            Some(ProgressTarget::Callback(cb)) => Self::Callback {
                cb,
                start: std::time::Instant::now(),
                total_messages,
            },
        }
    }

    #[inline]
    fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    fn update(
        &mut self,
        messages_done: usize,
        raw_bytes: u64,
        compressed_bytes: u64,
    ) -> Result<(), FilterError> {
        match self {
            Self::None => Ok(()),
            Self::Stderr(rep) => {
                rep.update(messages_done, raw_bytes, compressed_bytes);
                Ok(())
            }
            Self::Callback {
                cb,
                start,
                total_messages,
            } => cb(WriteProgress {
                messages_done,
                messages_total: *total_messages,
                raw_bytes,
                compressed_bytes,
                elapsed_s: start.elapsed().as_secs_f64(),
                done: false,
            }),
        }
    }

    #[inline]
    fn finish(
        &mut self,
        messages_done: usize,
        raw_bytes: u64,
        compressed_bytes: u64,
    ) -> Result<(), FilterError> {
        match self {
            Self::None => Ok(()),
            Self::Stderr(rep) => {
                rep.finish(messages_done, raw_bytes, compressed_bytes);
                Ok(())
            }
            Self::Callback {
                cb,
                start,
                total_messages,
            } => cb(WriteProgress {
                messages_done,
                messages_total: Some(total_messages.unwrap_or(messages_done)),
                raw_bytes,
                compressed_bytes,
                elapsed_s: start.elapsed().as_secs_f64(),
                done: true,
            }),
        }
    }
}

/// Filter a single GRIB1/GRIB2 file using optional `ecCodes grib_filter` rules and/or [`FilterConfig`].
pub fn filter_grib_file(
    input: &Path,
    rules_source: Option<&str>,
    config: &FilterConfig,
    reg: &Registry,
) -> Result<FilterReport, FilterError> {
    filter_grib_files(&[input.to_path_buf()], rules_source, config, reg)
}

/// Filter one or more GRIB1/GRIB2 files using optional `ecCodes grib_filter` rules and/or [`FilterConfig`].
pub fn filter_grib_files(
    inputs: &[PathBuf],
    rules_source: Option<&str>,
    config: &FilterConfig,
    reg: &Registry,
) -> Result<FilterReport, FilterError> {
    filter_grib_files_with_progress(inputs, rules_source, config, reg, None)
}

/// Filter one or more GRIB1/GRIB2 files with optional [`ProgressTarget`].
pub fn filter_grib_files_with_progress(
    inputs: &[PathBuf],
    rules_source: Option<&str>,
    config: &FilterConfig,
    reg: &Registry,
    progress: Option<ProgressTarget<'_>>,
) -> Result<FilterReport, FilterError> {
    if inputs.is_empty() {
        return Err(FilterError::InvalidConfig {
            msg: "at least one input GRIB path is required".to_string(),
        });
    }
    OutputCompression::validate_mode(
        config.compression.as_deref(),
        config.compression_level,
        config.output_template.as_deref().map(Path::new),
    )?;

    let mut early_interner = KeyInterner::new();
    let early_compiled = compile_filter_config(config, rules_source, &mut early_interner, reg)?;
    if inputs.len() == 1
        && !early_compiled.has_mutations
        && config.packing.is_none()
        && config.bits_per_value.is_none()
        && config.decimal_scale_factor.is_none()
        && !crate::archive::is_container_path(&inputs[0])
    {
        return run_single_pass_streaming_passthrough(
            &inputs[0],
            &early_compiled,
            config,
            &mut early_interner,
            reg,
            progress,
        );
    }

    let mut scan = scan_files_filter_headers(inputs, reg, false, false, config.workers)?;
    let compiled = compile_filter_config(config, rules_source, &mut scan.interner, reg)?;
    let total_messages = scan.messages.len();

    let mut dest_order: Vec<PathBuf> = Vec::new();
    let mut dest_map: HashMap<PathBuf, usize> = HashMap::new();
    let mut dest_jobs: Vec<Vec<MessageWriteJob>> = Vec::new();
    let mut printed = Vec::new();
    let mut matched_messages = 0usize;
    let mut skipped_messages = 0usize;
    let mut written_messages = 0usize;

    for msg in &scan.messages {
        let mut st = EvalExecState {
            keys: Cow::Borrowed(&msg.keys),
            msg_index: msg.msg_index,
            interner: &mut scan.interner,
            reg,
            transient: HashMap::new(),
            mutations: Vec::new(),
            packing_override: config.packing.clone(),
            bpv_override: config.bits_per_value,
            dec_scale_override: config.decimal_scale_factor,
            default_output_template: config.output_template.as_deref(),
            default_append: config.append,
            writes: Vec::new(),
            printed: Vec::new(),
            skipped: false,
            src_file_idx: msg.src_file_idx,
            msg_offset: msg.msg_offset,
            msg_len: msg.msg_len,
            sub_index: msg.sub_index,
            is_multifield: msg.is_multifield,
        };
        st.exec_stmts(&compiled.stmts)?;
        printed.extend(st.printed);
        if st.skipped {
            skipped_messages += 1;
        }
        if !st.writes.is_empty() {
            matched_messages += 1;
            for (dest, job) in st.writes {
                written_messages += 1;
                let idx = if let Some(&existing) = dest_map.get(&dest) {
                    existing
                } else {
                    let idx = dest_order.len();
                    dest_order.push(dest.clone());
                    dest_map.insert(dest, idx);
                    dest_jobs.push(Vec::new());
                    idx
                };
                dest_jobs[idx].push(job);
            }
        }
    }

    let mut src_files = Vec::with_capacity(inputs.len());
    for p in inputs {
        src_files.push(FilterSrc::open(p)?);
    }

    let mut passthrough_groups: Vec<(PathBuf, Vec<MessageWriteJob>)> = Vec::new();
    let mut mutating_groups: Vec<(PathBuf, Vec<MessageWriteJob>)> = Vec::new();

    for (dest, jobs) in dest_order.iter().cloned().zip(dest_jobs) {
        let all_pt = jobs.iter().all(MessageWriteJob::is_pure_passthrough);
        if all_pt {
            passthrough_groups.push((dest, jobs));
        } else {
            mutating_groups.push((dest, jobs));
        }
    }

    let comp_name = if let Some(first_dest) = dest_order.first() {
        OutputCompression::resolve(
            config.compression.as_deref(),
            config.compression_level,
            first_dest,
        )?
        .name()
    } else {
        "none"
    };
    let mut driver = ProgressDriver::new(progress, comp_name, Some(written_messages));
    let used_passthrough = !passthrough_groups.is_empty();
    let mut done_msgs = 0usize;
    let mut done_raw = 0u64;
    let mut done_comp = 0u64;

    if !passthrough_groups.is_empty() {
        let (raw_b, comp_b, msgs_b) = run_passthrough_pread_writers(
            &src_files,
            &passthrough_groups,
            config.atomic,
            config.workers,
            config.compression.as_deref(),
            config.compression_level,
            &mut driver,
            done_msgs,
            done_raw,
            done_comp,
        )?;
        done_raw += raw_b;
        done_comp += comp_b;
        done_msgs += msgs_b;
    }

    if !mutating_groups.is_empty() {
        let (raw_b, comp_b, _msgs_b) = run_mutating_wavefront_writers(
            &src_files,
            &mutating_groups,
            reg,
            config.atomic,
            config.workers,
            0,
            config.compression.as_deref(),
            config.compression_level,
            &mut driver,
            done_msgs,
            done_raw,
            done_comp,
        )?;
        done_raw += raw_b;
        done_comp += comp_b;
    }

    driver.finish(written_messages, done_raw, done_comp)?;

    Ok(FilterReport {
        total_messages,
        matched_messages,
        written_messages,
        skipped_messages,
        bytes_written: done_raw,
        output_files: dest_order,
        printed,
        used_passthrough,
        used_switch_fast_path: compiled.switch_count > 0,
    })
}

/// Configuration for [`repack_grib_file`] / [`repack_grib_files`].
#[derive(Debug, Clone)]
pub struct RepackConfig {
    pub packing: String,
    pub bits_per_value: Option<u8>,
    pub decimal_scale_factor: Option<i16>,
    pub atomic: bool,
    pub workers: Option<usize>,
    pub wavefront_bytes: usize,
    pub compression: Option<String>,
    pub compression_level: Option<i32>,
}

impl Default for RepackConfig {
    fn default() -> Self {
        Self {
            packing: "grid_ccsds".to_string(),
            bits_per_value: None,
            decimal_scale_factor: None,
            atomic: true,
            workers: None,
            wavefront_bytes: 0,
            compression: None,
            compression_level: None,
        }
    }
}

/// Repack a single GRIB file to target packing / bit depth in bounded `<= 48 MiB` parallel wavefronts.
pub fn repack_grib_file(
    input: &Path,
    output: &Path,
    config: &RepackConfig,
    reg: &Registry,
) -> Result<FilterReport, FilterError> {
    repack_grib_files(&[input.to_path_buf()], output, config, reg)
}

/// Repack one or more GRIB files into `output` in bounded `<= 48 MiB` parallel wavefronts.
pub fn repack_grib_files(
    inputs: &[PathBuf],
    output: &Path,
    config: &RepackConfig,
    reg: &Registry,
) -> Result<FilterReport, FilterError> {
    repack_grib_files_with_progress(inputs, output, config, reg, None)
}

/// Repack one or more GRIB files into `output` with optional [`ProgressTarget`].
pub fn repack_grib_files_with_progress(
    inputs: &[PathBuf],
    output: &Path,
    config: &RepackConfig,
    reg: &Registry,
    progress: Option<ProgressTarget<'_>>,
) -> Result<FilterReport, FilterError> {
    repack_grib_files_with_sets_and_progress(inputs, output, config, &[], reg, progress)
}

/// Repack one or more GRIB files into literal `output` while applying `set_keys` mutations.
pub fn repack_grib_files_with_sets_and_progress(
    inputs: &[PathBuf],
    output: &Path,
    config: &RepackConfig,
    set_keys: &[(String, FilterValue)],
    reg: &Registry,
    progress: Option<ProgressTarget<'_>>,
) -> Result<FilterReport, FilterError> {
    if inputs.is_empty() {
        return Err(FilterError::InvalidConfig {
            msg: "at least one input GRIB path is required".to_string(),
        });
    }
    let out_comp = OutputCompression::resolve(
        config.compression.as_deref(),
        config.compression_level,
        output,
    )?;

    // Validate packing spec early (accept both GRIB2 and GRIB1 packing names).
    if parse_packing_spec(
        &config.packing,
        config.bits_per_value,
        config.decimal_scale_factor,
    )
    .is_err()
        && parse_grib1_repack_packing(&config.packing, config.bits_per_value).is_err()
    {
        return Err(FilterError::Unsupported {
            msg: format!("unsupported packingType '{}'", config.packing),
        });
    }

    let mut scan = scan_files_filter_headers(inputs, reg, false, false, config.workers)?;
    let total_messages = scan.messages.len();
    let jobs: Vec<MessageWriteJob> = if set_keys.is_empty() {
        scan.messages
            .iter()
            .map(|m| MessageWriteJob {
                src_file_idx: m.src_file_idx,
                msg_offset: m.msg_offset,
                msg_len: m.msg_len,
                sub_index: m.sub_index,
                is_multifield: m.is_multifield,
                number_of_points: m.keys.number_of_points,
                mutations: Vec::new(),
                packing_override: Some(config.packing.clone()),
                bpv_override: config.bits_per_value,
                dec_scale_override: config.decimal_scale_factor,
                append: false,
            })
            .collect()
    } else {
        let f_cfg = FilterConfig {
            where_clauses: Vec::new(),
            set_keys: set_keys.to_vec(),
            output_template: Some(String::new()),
            packing: Some(config.packing.clone()),
            bits_per_value: config.bits_per_value,
            decimal_scale_factor: config.decimal_scale_factor,
            atomic: config.atomic,
            workers: config.workers,
            append: false,
            compression: config.compression.clone(),
            compression_level: config.compression_level,
        };
        let compiled = compile_filter_config(&f_cfg, None, &mut scan.interner, reg)?;
        let mut out_jobs = Vec::with_capacity(total_messages);
        for msg in &scan.messages {
            let mut st = EvalExecState {
                keys: Cow::Borrowed(&msg.keys),
                msg_index: msg.msg_index,
                interner: &mut scan.interner,
                reg,
                transient: HashMap::new(),
                mutations: Vec::new(),
                packing_override: Some(config.packing.clone()),
                bpv_override: config.bits_per_value,
                dec_scale_override: config.decimal_scale_factor,
                default_output_template: None,
                default_append: false,
                writes: Vec::new(),
                printed: Vec::new(),
                skipped: false,
                src_file_idx: msg.src_file_idx,
                msg_offset: msg.msg_offset,
                msg_len: msg.msg_len,
                sub_index: msg.sub_index,
                is_multifield: msg.is_multifield,
            };
            st.exec_stmts(&compiled.stmts)?;
            out_jobs.push(MessageWriteJob {
                src_file_idx: msg.src_file_idx,
                msg_offset: msg.msg_offset,
                msg_len: msg.msg_len,
                sub_index: msg.sub_index,
                is_multifield: msg.is_multifield,
                number_of_points: msg.keys.number_of_points,
                mutations: st.mutations,
                packing_override: st.packing_override,
                bpv_override: st.bpv_override,
                dec_scale_override: st.dec_scale_override,
                append: false,
            });
        }
        out_jobs
    };

    let mut src_files = Vec::with_capacity(inputs.len());
    for p in inputs {
        src_files.push(FilterSrc::open(p)?);
    }

    let groups = vec![(output.to_path_buf(), jobs)];
    let wavefront = crate::planner::effective_write_wavefront_bytes(config.wavefront_bytes);
    let mut driver = ProgressDriver::new(progress, out_comp.name(), Some(total_messages));
    let (bytes_written, comp_written, _) = run_mutating_wavefront_writers(
        &src_files,
        &groups,
        reg,
        config.atomic,
        config.workers,
        wavefront,
        config.compression.as_deref(),
        config.compression_level,
        &mut driver,
        0,
        0,
        0,
    )?;
    driver.finish(total_messages, bytes_written, comp_written)?;

    Ok(FilterReport {
        total_messages,
        matched_messages: total_messages,
        written_messages: total_messages,
        skipped_messages: 0,
        bytes_written,
        output_files: vec![output.to_path_buf()],
        printed: Vec::new(),
        used_passthrough: false,
        used_switch_fast_path: false,
    })
}

#[inline]
fn effective_workers(workers: Option<usize>) -> usize {
    crate::planner::effective_workers(workers)
}

#[cfg(unix)]
#[inline]
fn read_up_to_at(file: &File, dst: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        let n = file.read_at(&mut dst[total..], offset)?;
        if n == 0 {
            break;
        }
        total += n;
        offset += n as u64;
    }
    Ok(total)
}

#[cfg(windows)]
#[inline]
fn read_up_to_at(file: &File, dst: &mut [u8], mut offset: u64) -> std::io::Result<usize> {
    let mut total = 0usize;
    while total < dst.len() {
        let n = file.seek_read(&mut dst[total..], offset)?;
        if n == 0 {
            break;
        }
        total += n;
        offset += n as u64;
    }
    Ok(total)
}

#[cfg(not(any(unix, windows)))]
fn read_up_to_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    let mut total = 0usize;
    while total < dst.len() {
        let n = cloned.read(&mut dst[total..])?;
        if n == 0 {
            break;
        }
        total += n;
    }
    Ok(total)
}

#[inline]
fn read_window_at(
    file: &File,
    msg_start: u64,
    pref: &[u8],
    offset: u64,
    dst: &mut [u8],
) -> std::io::Result<()> {
    let pref_end = msg_start + pref.len() as u64;
    if offset >= msg_start && offset + (dst.len() as u64) <= pref_end {
        let rel = (offset - msg_start) as usize;
        dst.copy_from_slice(&pref[rel..rel + dst.len()]);
        return Ok(());
    }
    read_exact_at(file, dst, offset)
}

#[cfg(unix)]
#[inline]
fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !dst.is_empty() {
        let n = file.read_at(dst, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during pread",
            ));
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(windows)]
#[inline]
fn read_exact_at(file: &File, mut dst: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !dst.is_empty() {
        let n = file.seek_read(dst, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during seek_read",
            ));
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(file: &File, dst: &mut [u8], offset: u64) -> std::io::Result<()> {
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(dst)
}

fn open_output_writer(
    dest: &Path,
    atomic: bool,
    append: bool,
    compression: OutputCompression,
) -> Result<(CompressedWriter, Option<PathBuf>), FilterError> {
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
        }
    }
    let (file, tmp_path) = if append {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dest)
            .map_err(|e| io_err(dest, e))?;
        (f, None)
    } else if atomic {
        let tmp_name = format!(
            "{}.tmp.{}",
            dest.file_name().and_then(|s| s.to_str()).unwrap_or("gribx"),
            std::process::id()
        );
        let tmp_path = dest.with_file_name(tmp_name);
        let f = File::create(&tmp_path).map_err(|e| io_err(&tmp_path, e))?;
        (f, Some(tmp_path))
    } else {
        let f = File::create(dest).map_err(|e| io_err(dest, e))?;
        (f, None)
    };
    let buf_writer = BufWriter::with_capacity(WRITER_BUF_BYTES, file);
    let writer = match CompressedWriter::new(buf_writer, compression) {
        Ok(w) => w,
        Err(e) => {
            let err_path = tmp_path.as_deref().unwrap_or(dest);
            if let Some(ref tmp) = tmp_path {
                let _ = fs::remove_file(tmp);
            }
            return Err(io_err(err_path, e));
        }
    };
    Ok((writer, tmp_path))
}

fn finish_output_writer(
    writer: CompressedWriter,
    tmp_path: Option<&Path>,
    dest: &Path,
) -> Result<(u64, u64), FilterError> {
    let path_for_err = tmp_path.unwrap_or(dest);
    let (raw_b, comp_b) = match writer.finish() {
        Ok((_, raw_b, comp_b)) => (raw_b, comp_b),
        Err(e) => {
            if let Some(tmp) = tmp_path {
                let _ = fs::remove_file(tmp);
            }
            return Err(io_err(path_for_err, e));
        }
    };
    if let Some(tmp) = tmp_path {
        if let Err(e) = fs::rename(tmp, dest) {
            let _ = fs::remove_file(tmp);
            return Err(io_err(dest, e));
        }
    }
    Ok((raw_b, comp_b))
}

/// Sequential 4 MiB buffered GRIB1/GRIB2 stream reader (zero `mmap`, zero `pread` seeks).
struct SeqGribReader {
    reader: BufReader<File>,
    file_len: u64,
    reader_pos: u64,
    carry: [u8; 8],
    carry_len: usize,
}

impl SeqGribReader {
    fn new(file: File, file_len: u64) -> Self {
        Self {
            reader: BufReader::with_capacity(STREAM_READER_BUF_BYTES, file),
            file_len,
            reader_pos: 0,
            carry: [0u8; 8],
            carry_len: 0,
        }
    }

    #[inline]
    fn remaining(&self) -> u64 {
        let logical_pos = self.reader_pos.saturating_sub(self.carry_len as u64);
        self.file_len.saturating_sub(logical_pos)
    }

    #[inline]
    fn push_back_carry(&mut self, bytes: &[u8]) {
        debug_assert!(self.carry_len == 0 && bytes.len() <= self.carry.len());
        self.carry[..bytes.len()].copy_from_slice(bytes);
        self.carry_len = bytes.len();
    }

    fn read_exact_or_eof(&mut self, mut dst: &mut [u8]) -> std::io::Result<bool> {
        if self.carry_len > 0 {
            let take = dst.len().min(self.carry_len);
            dst[..take].copy_from_slice(&self.carry[..take]);
            if take < self.carry_len {
                self.carry.copy_within(take..self.carry_len, 0);
            }
            self.carry_len -= take;
            dst = &mut dst[take..];
        }
        while !dst.is_empty() {
            let n = self.reader.read(dst)?;
            if n == 0 {
                return Ok(false);
            }
            self.reader_pos += n as u64;
            dst = &mut dst[n..];
        }
        Ok(true)
    }

    fn find_next_grib_s0(&mut self, hdr: &mut [u8; 8]) -> std::io::Result<bool> {
        if self.carry_len == 0 {
            let avail = self.reader.fill_buf()?;
            if avail.len() >= 8 && &avail[0..4] == b"GRIB" {
                hdr.copy_from_slice(&avail[0..8]);
                self.reader.consume(8);
                self.reader_pos += 8;
                return Ok(true);
            }
        }

        let mut tail = [0u8; 7];
        let mut tail_len = self.carry_len;
        if tail_len > 0 {
            tail[..tail_len].copy_from_slice(&self.carry[..tail_len]);
            self.carry_len = 0;
        }

        loop {
            let buf = self.reader.fill_buf()?;
            if buf.is_empty() {
                return Ok(false);
            }

            if tail_len > 0 {
                let extra = buf.len().min(3);
                let mut boundary = [0u8; 10];
                boundary[..tail_len].copy_from_slice(&tail[..tail_len]);
                boundary[tail_len..tail_len + extra].copy_from_slice(&buf[..extra]);
                if let Some(rel) = boundary[..tail_len + extra]
                    .windows(4)
                    .position(|w| w == b"GRIB")
                {
                    let end_pos = rel + 4;
                    if end_pos <= tail_len {
                        let rem = tail_len - end_pos;
                        self.carry[..rem].copy_from_slice(&tail[end_pos..tail_len]);
                        self.carry_len = rem;
                    } else {
                        let take = end_pos - tail_len;
                        self.reader.consume(take);
                        self.reader_pos += take as u64;
                    }
                    hdr[0..4].copy_from_slice(b"GRIB");
                    return self.read_exact_or_eof(&mut hdr[4..8]);
                }
            }

            if let Some(pos) = buf.windows(4).position(|w| w == b"GRIB") {
                self.reader.consume(pos);
                self.reader_pos += pos as u64;
                return self.read_exact_or_eof(hdr);
            }

            if buf.len() >= 3 {
                tail[..3].copy_from_slice(&buf[buf.len() - 3..]);
                tail_len = 3;
            } else {
                let keep = tail_len.min(3 - buf.len());
                let start = tail_len - keep;
                tail.copy_within(start..tail_len, 0);
                tail[keep..keep + buf.len()].copy_from_slice(buf);
                tail_len = keep + buf.len();
            }

            let n = buf.len();
            self.reader.consume(n);
            self.reader_pos += n as u64;
        }
    }

    fn read_grib1_section(
        &mut self,
        msg_buf: &mut Vec<u8>,
        min_len: usize,
    ) -> std::io::Result<bool> {
        if self.remaining() < 3 {
            return Ok(false);
        }
        let mut len_buf = [0u8; 3];
        if !self.read_exact_or_eof(&mut len_buf)? {
            return Ok(false);
        }
        let sec_len = u24_be(&len_buf);
        if sec_len < min_len || ((sec_len - 3) as u64) > self.remaining() {
            return Ok(false);
        }
        let off = msg_buf.len();
        msg_buf.resize(off + sec_len, 0);
        msg_buf[off..off + 3].copy_from_slice(&len_buf);
        self.read_exact_or_eof(&mut msg_buf[off + 3..off + sec_len])
    }

    fn read_next_message(&mut self, msg_buf: &mut Vec<u8>) -> std::io::Result<Option<usize>> {
        let mut hdr = [0u8; 8];
        loop {
            if !self.find_next_grib_s0(&mut hdr)? {
                return Ok(None);
            }
            let rem_from_start = 8 + self.remaining();
            match hdr[7] {
                2 => {
                    let mut tail_s0 = [0u8; 8];
                    if !self.read_exact_or_eof(&mut tail_s0)? {
                        return Ok(None);
                    }
                    let total_len = u64_be(&tail_s0);
                    if total_len < 20 || total_len > rem_from_start {
                        return Ok(None);
                    }
                    let total = total_len as usize;
                    msg_buf.resize(total, 0);
                    msg_buf[0..8].copy_from_slice(&hdr);
                    msg_buf[8..16].copy_from_slice(&tail_s0);
                    if !self.read_exact_or_eof(&mut msg_buf[16..total])? {
                        return Ok(None);
                    }
                    if &msg_buf[total - 4..total] != b"7777" {
                        return Ok(None);
                    }
                    return Ok(Some(total));
                }
                1 => {
                    let raw_tlen = u24_be(&hdr[4..7]);
                    msg_buf.clear();
                    msg_buf.extend_from_slice(&hdr);

                    if !self.read_grib1_section(msg_buf, 28)? {
                        return Ok(None);
                    }
                    let flags = msg_buf[8 + 7];
                    let has_sec2 = (flags & 0x80) != 0;
                    let has_sec3 = (flags & 0x40) != 0;

                    if has_sec2 && !self.read_grib1_section(msg_buf, 6)? {
                        return Ok(None);
                    }
                    if has_sec3 && !self.read_grib1_section(msg_buf, 6)? {
                        return Ok(None);
                    }

                    if self.remaining() < 3 {
                        return Ok(None);
                    }
                    let mut len_buf = [0u8; 3];
                    if !self.read_exact_or_eof(&mut len_buf)? {
                        return Ok(None);
                    }
                    let coded_sec4_len = u24_be(&len_buf);
                    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
                        ((raw_tlen & 0x7f_ffff) * 120 + 4).saturating_sub(coded_sec4_len)
                    } else {
                        raw_tlen
                    };
                    let s4_offset = msg_buf.len();
                    if actual_total < 40
                        || (actual_total as u64) > rem_from_start
                        || (actual_total - 4)
                            .checked_sub(s4_offset)
                            .is_none_or(|l| l < 11)
                    {
                        return Ok(None);
                    }
                    msg_buf.extend_from_slice(&len_buf);
                    let already_read = msg_buf.len();
                    msg_buf.resize(actual_total, 0);
                    if !self.read_exact_or_eof(&mut msg_buf[already_read..actual_total])? {
                        return Ok(None);
                    }
                    if &msg_buf[actual_total - 4..actual_total] != b"7777" {
                        return Ok(None);
                    }
                    return Ok(Some(actual_total));
                }
                _ => {
                    self.push_back_carry(&hdr[4..8]);
                }
            }
        }
    }
}

struct DestWriterState {
    dest: PathBuf,
    tmp_path: Option<PathBuf>,
    append: bool,
    compression: OutputCompression,
    created_tmp: bool,
    opened_once: bool,
}

impl DestWriterState {
    #[inline]
    fn active_path(&self) -> &Path {
        self.tmp_path.as_deref().unwrap_or(&self.dest)
    }
}

struct OpenWriterSlot {
    dest_idx: usize,
    writer: CompressedWriter,
    last_used: u64,
}

/// Bounded (`MAX_OPEN_WRITERS = 64`) LRU writer cache preserving `atomic` `.tmp.<pid>` and
/// `append` semantics across arbitrary numbers of output destinations.
struct StreamingWriterCache {
    atomic: bool,
    compression: Option<String>,
    compression_level: Option<i32>,
    dests: Vec<DestWriterState>,
    open: Vec<OpenWriterSlot>,
    tick: u64,
    closed_raw_bytes: u64,
    closed_compressed_bytes: u64,
    committed: bool,
}

impl StreamingWriterCache {
    fn new(atomic: bool, compression: Option<String>, compression_level: Option<i32>) -> Self {
        Self {
            atomic,
            compression,
            compression_level,
            dests: Vec::new(),
            open: Vec::with_capacity(MAX_OPEN_WRITERS),
            tick: 0,
            closed_raw_bytes: 0,
            closed_compressed_bytes: 0,
            committed: false,
        }
    }

    #[inline]
    fn totals(&self) -> (u64, u64) {
        let mut raw = self.closed_raw_bytes;
        let mut comp = self.closed_compressed_bytes;
        for slot in &self.open {
            raw += slot.writer.raw_bytes_written();
            comp += slot.writer.compressed_bytes_written();
        }
        (raw, comp)
    }

    fn register_dest(&mut self, dest: PathBuf, append: bool) -> Result<usize, FilterError> {
        let compression =
            OutputCompression::resolve(self.compression.as_deref(), self.compression_level, &dest)?;
        let idx = self.dests.len();
        let tmp_path = if self.atomic && !append {
            let tmp_name = format!(
                "{}.tmp.{}",
                dest.file_name().and_then(|s| s.to_str()).unwrap_or("gribx"),
                std::process::id()
            );
            Some(dest.with_file_name(tmp_name))
        } else {
            None
        };
        self.dests.push(DestWriterState {
            dest,
            tmp_path,
            append,
            compression,
            created_tmp: false,
            opened_once: false,
        });
        Ok(idx)
    }

    fn write_all(&mut self, dest_idx: usize, payload: &[u8]) -> Result<(), FilterError> {
        let slot_pos = self.ensure_open_slot(dest_idx)?;
        if let Err(e) = self.open[slot_pos].writer.write_all(payload) {
            return Err(io_err(self.dests[dest_idx].active_path(), e));
        }
        Ok(())
    }

    fn ensure_open_slot(&mut self, dest_idx: usize) -> Result<usize, FilterError> {
        if let Some(pos) = self.open.iter().position(|slot| slot.dest_idx == dest_idx) {
            self.tick += 1;
            self.open[pos].last_used = self.tick;
            return Ok(pos);
        }

        if self.open.len() >= MAX_OPEN_WRITERS {
            let Some((evict_pos, _)) = self
                .open
                .iter()
                .enumerate()
                .min_by_key(|(_, slot)| slot.last_used)
            else {
                return Err(FilterError::InvalidConfig {
                    msg: "open writer cache unexpectedly empty during eviction".to_string(),
                });
            };
            let victim = self.open.swap_remove(evict_pos);
            let err_path = self.dests[victim.dest_idx].active_path();
            let (_, raw_b, comp_b) = victim.writer.finish().map_err(|e| io_err(err_path, e))?;
            self.closed_raw_bytes += raw_b;
            self.closed_compressed_bytes += comp_b;
        }

        let state = &mut self.dests[dest_idx];
        if !state.opened_once {
            if let Some(parent) = state.dest.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| io_err(parent, e))?;
                }
            }
        }

        let file = if state.append {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&state.dest)
                .map_err(|e| io_err(&state.dest, e))?
        } else if let Some(ref tmp) = state.tmp_path {
            let f = if state.created_tmp {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(tmp)
                    .map_err(|e| io_err(tmp, e))?
            } else {
                File::create(tmp).map_err(|e| io_err(tmp, e))?
            };
            state.created_tmp = true;
            f
        } else if state.opened_once {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(&state.dest)
                .map_err(|e| io_err(&state.dest, e))?
        } else {
            File::create(&state.dest).map_err(|e| io_err(&state.dest, e))?
        };
        state.opened_once = true;

        let buf_w = BufWriter::with_capacity(STREAM_WRITER_BUF_BYTES, file);
        let writer = CompressedWriter::new(buf_w, state.compression)
            .map_err(|e| io_err(state.active_path(), e))?;

        self.tick += 1;
        self.open.push(OpenWriterSlot {
            dest_idx,
            writer,
            last_used: self.tick,
        });
        Ok(self.open.len() - 1)
    }

    fn finish_all(mut self) -> Result<(u64, u64), FilterError> {
        for slot in self.open.drain(..) {
            let err_path = self.dests[slot.dest_idx].active_path();
            let (_, raw_b, comp_b) = slot.writer.finish().map_err(|e| io_err(err_path, e))?;
            self.closed_raw_bytes += raw_b;
            self.closed_compressed_bytes += comp_b;
        }
        for state in &mut self.dests {
            if state.created_tmp {
                if let Some(ref tmp) = state.tmp_path {
                    fs::rename(tmp, &state.dest).map_err(|e| io_err(&state.dest, e))?;
                    state.created_tmp = false;
                }
            }
        }
        self.committed = true;
        Ok((self.closed_raw_bytes, self.closed_compressed_bytes))
    }
}

impl Drop for StreamingWriterCache {
    fn drop(&mut self) {
        self.open.clear();
        if !self.committed {
            for state in &self.dests {
                if state.created_tmp {
                    if let Some(ref tmp) = state.tmp_path {
                        let _ = fs::remove_file(tmp);
                    }
                }
            }
        }
    }
}

/// True single-pass sequential streaming pass-through for single-input non-mutating filters.
fn run_single_pass_streaming_passthrough(
    input: &Path,
    compiled: &CompiledRules,
    config: &FilterConfig,
    interner: &mut KeyInterner,
    reg: &Registry,
    progress: Option<ProgressTarget<'_>>,
) -> Result<FilterReport, FilterError> {
    let file = File::open(input).map_err(|e| io_err(input, e))?;
    let file_len = file.metadata().map_err(|e| io_err(input, e))?.len();

    let comp_hint = config
        .output_template
        .as_deref()
        .and_then(|t| {
            OutputCompression::resolve(
                config.compression.as_deref(),
                config.compression_level,
                Path::new(t),
            )
            .ok()
        })
        .or_else(|| {
            match config
                .compression
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("gzip") => Some(OutputCompression::Gzip(None)),
                Some("zstd") => Some(OutputCompression::Zstd(None)),
                _ => None,
            }
        })
        .unwrap_or(OutputCompression::None);
    let mut driver = ProgressDriver::new(progress, comp_hint.name(), None);

    let mut dest_order: Vec<PathBuf> = Vec::new();
    let mut dest_map: HashMap<PathBuf, usize> = HashMap::new();
    let mut printed: Vec<String> = Vec::new();
    let mut total_messages = 0usize;
    let mut matched_messages = 0usize;
    let mut written_messages = 0usize;
    let mut skipped_messages = 0usize;
    let mut bytes_written = 0u64;
    let mut final_raw = 0u64;
    let mut final_comp = 0u64;

    if file_len >= 8 {
        let mut reader = SeqGribReader::new(file, file_len);
        let mut meta_cache = FilterMetaCache::new();
        let mut msg_buf: Vec<u8> = Vec::with_capacity(64 * 1024);
        let mut writers = StreamingWriterCache::new(
            config.atomic,
            config.compression.clone(),
            config.compression_level,
        );

        while let Some(msg_len) = reader
            .read_next_message(&mut msg_buf)
            .map_err(|e| io_err(input, e))?
        {
            let msg_slice = &msg_buf[..msg_len];
            let subs = scan_bytes(msg_slice);
            if subs.is_empty() {
                break;
            }
            let is_multifield = subs.len() > 1 && subs[0].edition == 2;

            for sub in &subs {
                let keys = if sub.edition == 1 {
                    build_grib1_filter_keys(msg_slice, sub, reg, false, interner, &mut meta_cache)
                } else {
                    build_grib2_filter_keys(msg_slice, sub, reg, false, interner, &mut meta_cache)
                };

                let msg_index = total_messages;
                total_messages += 1;

                let mut st = EvalExecState {
                    keys: Cow::Borrowed(&keys),
                    msg_index,
                    interner,
                    reg,
                    transient: HashMap::new(),
                    mutations: Vec::new(),
                    packing_override: config.packing.clone(),
                    bpv_override: config.bits_per_value,
                    dec_scale_override: config.decimal_scale_factor,
                    default_output_template: config.output_template.as_deref(),
                    default_append: config.append,
                    writes: Vec::new(),
                    printed: Vec::new(),
                    skipped: false,
                    src_file_idx: 0,
                    msg_offset: 0,
                    msg_len: msg_len as u64,
                    sub_index: sub.sub_index,
                    is_multifield,
                };
                st.exec_stmts(&compiled.stmts)?;
                printed.extend(st.printed);
                if st.skipped {
                    skipped_messages += 1;
                }
                if !st.writes.is_empty() {
                    matched_messages += 1;
                    let extracted_sub: Option<Vec<u8>> = if is_multifield {
                        Some(extract_single_grib2_submessage(msg_slice, sub)?)
                    } else {
                        None
                    };
                    let payload: &[u8] = extracted_sub.as_deref().unwrap_or(msg_slice);

                    for (dest, job) in st.writes {
                        if !job.mutations.is_empty()
                            || job.packing_override.is_some()
                            || job.bpv_override.is_some()
                            || job.dec_scale_override.is_some()
                        {
                            return Err(FilterError::InvalidConfig {
                                msg: "unexpected mutation or override in streaming pass-through"
                                    .to_string(),
                            });
                        }
                        written_messages += 1;
                        let dest_idx = if let Some(&existing) = dest_map.get(&dest) {
                            existing
                        } else {
                            let idx = dest_order.len();
                            dest_order.push(dest.clone());
                            dest_map.insert(dest.clone(), idx);
                            writers.register_dest(dest, job.append)?
                        };
                        writers.write_all(dest_idx, payload)?;
                        bytes_written += payload.len() as u64;
                        if driver.is_active() {
                            let (raw_t, comp_t) = writers.totals();
                            driver.update(written_messages, raw_t, comp_t)?;
                        }
                    }
                }
            }
        }

        let (raw_b, comp_b) = writers.finish_all()?;
        final_raw = raw_b;
        final_comp = comp_b;
    }

    driver.finish(written_messages, final_raw, final_comp)?;

    Ok(FilterReport {
        total_messages,
        matched_messages,
        written_messages,
        skipped_messages,
        bytes_written,
        output_files: dest_order,
        printed,
        used_passthrough: written_messages > 0,
        used_switch_fast_path: compiled.switch_count > 0,
    })
}

/// Zero-decode parallel `pread` writer: each Rayon worker owns one reusable 2 MiB buffer.
#[expect(
    clippy::too_many_arguments,
    reason = "passthrough pread writer driver takes source files, output groups, concurrency, compression, and progress state"
)]
fn run_passthrough_pread_writers(
    src_files: &[FilterSrc],
    groups: &[(PathBuf, Vec<MessageWriteJob>)],
    atomic: bool,
    workers: Option<usize>,
    compression: Option<&str>,
    compression_level: Option<i32>,
    driver: &mut ProgressDriver<'_>,
    base_msgs: usize,
    base_raw: u64,
    base_comp: u64,
) -> Result<(u64, u64, usize), FilterError> {
    let n_workers = effective_workers(workers).min(groups.len().max(1));

    let write_one_group = |buf: &mut Vec<u8>,
                           dest: &Path,
                           jobs: &[MessageWriteJob]|
     -> Result<(u64, u64, usize), FilterError> {
        let append = jobs.first().is_some_and(|j| j.append);
        let comp = OutputCompression::resolve(compression, compression_level, dest)?;
        let (mut writer, tmp_path) = open_output_writer(dest, atomic, append, comp)?;
        let err_path = tmp_path.as_deref().unwrap_or(dest);

        let res: Result<(), FilterError> = (|| {
            let mut i = 0usize;
            while i < jobs.len() {
                let src_idx = jobs[i].src_file_idx;
                let start_off = jobs[i].msg_offset;
                let mut total_len = jobs[i].msg_len;
                let mut j = i + 1;
                while j < jobs.len()
                    && jobs[j].src_file_idx == src_idx
                    && jobs[j].msg_offset == start_off + total_len
                {
                    total_len += jobs[j].msg_len;
                    j += 1;
                }

                let src = &src_files[src_idx as usize];
                let mut rem = total_len;
                let mut cur_off = start_off;
                while rem > 0 {
                    let chunk = (rem.min(buf.len() as u64)) as usize;
                    src.read_exact_at(&mut buf[..chunk], cur_off)
                        .map_err(|e| io_err(err_path, e))?;
                    writer
                        .write_all(&buf[..chunk])
                        .map_err(|e| io_err(err_path, e))?;
                    cur_off += chunk as u64;
                    rem -= chunk as u64;
                }
                i = j;
            }
            Ok(())
        })();

        if let Err(e) = res {
            drop(writer);
            if let Some(ref tmp) = tmp_path {
                let _ = fs::remove_file(tmp);
            }
            return Err(e);
        }

        let (raw_b, comp_b) = finish_output_writer(writer, tmp_path.as_deref(), dest)?;
        Ok((raw_b, comp_b, jobs.len()))
    };

    if n_workers <= 1 || groups.len() <= 1 || driver.is_active() {
        let mut buf = vec![0u8; PASSTHROUGH_BUF_BYTES];
        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut total_msgs = 0usize;
        for (dest, jobs) in groups {
            let (r, c, m) = write_one_group(&mut buf, dest, jobs)?;
            total_raw += r;
            total_comp += c;
            total_msgs += m;
            if driver.is_active() {
                driver.update(
                    base_msgs + total_msgs,
                    base_raw + total_raw,
                    base_comp + total_comp,
                )?;
            }
        }
        return Ok((total_raw, total_comp, total_msgs));
    }

    let counts = crate::parallel::run_in_thread_pool(
        n_workers,
        |msg| FilterError::InvalidConfig {
            msg: format!("failed to build Rayon pass-through pool: {msg}"),
        },
        || {
            crate::parallel::par_try_collect_with_init(
                groups.len(),
                1,
                || vec![0u8; PASSTHROUGH_BUF_BYTES],
                |buf, idx| {
                    let (dest, jobs) = &groups[idx];
                    write_one_group(buf, dest, jobs)
                },
            )
        },
    )?;
    let (mut total_raw, mut total_comp, mut total_msgs) = (0u64, 0u64, 0usize);
    for (r, c, m) in counts {
        total_raw += r;
        total_comp += c;
        total_msgs += m;
    }
    Ok((total_raw, total_comp, total_msgs))
}

/// Bounded-wavefront (`<= 48 MiB`) parallel mutating filter & repack writer.
#[expect(
    clippy::too_many_arguments,
    reason = "mutating wavefront writer driver takes source files, output groups, registry, wavefront/compression options, and progress state"
)]
fn run_mutating_wavefront_writers(
    src_files: &[FilterSrc],
    groups: &[(PathBuf, Vec<MessageWriteJob>)],
    reg: &Registry,
    atomic: bool,
    workers: Option<usize>,
    wavefront_bytes: usize,
    compression: Option<&str>,
    compression_level: Option<i32>,
    driver: &mut ProgressDriver<'_>,
    base_msgs: usize,
    base_raw: u64,
    base_comp: u64,
) -> Result<(u64, u64, usize), FilterError> {
    let n_workers = effective_workers(workers);
    let pool = crate::parallel::ParallelPool::new(n_workers, |msg| FilterError::InvalidConfig {
        msg: format!("failed to build Rayon mutating pool: {msg}"),
    })?;
    let limit = crate::planner::effective_write_wavefront_bytes(wavefront_bytes);

    let mut total_raw = 0u64;
    let mut total_comp = 0u64;
    let mut total_msgs = 0usize;
    for (dest, jobs) in groups {
        let append = jobs.first().is_some_and(|j| j.append);
        let comp = OutputCompression::resolve(compression, compression_level, dest)?;
        let (mut writer, tmp_path) = open_output_writer(dest, atomic, append, comp)?;
        let err_path = tmp_path.as_deref().unwrap_or(dest);

        let res: Result<(), FilterError> = (|| {
            let mut start = 0usize;
            while start < jobs.len() {
                let mut end = start;
                let mut budget = 0usize;
                while end < jobs.len() {
                    let est = estimate_mutating_job_mem(&jobs[end]);
                    if end > start && budget.saturating_add(est) > limit {
                        break;
                    }
                    budget = budget.saturating_add(est);
                    end += 1;
                }

                let batch = &jobs[start..end];
                let encoded_batch: Vec<Vec<u8>> = if batch.len() <= 1 || n_workers <= 1 {
                    batch
                        .iter()
                        .map(|job| process_mutating_job(src_files, job, reg))
                        .collect::<Result<Vec<_>, _>>()?
                } else {
                    pool.install(|| {
                        crate::parallel::par_try_collect(batch.len(), 1, |idx| {
                            process_mutating_job(src_files, &batch[idx], reg)
                        })
                    })?
                };

                for msg_bytes in &encoded_batch {
                    writer
                        .write_all(msg_bytes)
                        .map_err(|e| io_err(err_path, e))?;
                }
                writer.flush().map_err(|e| io_err(err_path, e))?;
                if driver.is_active() {
                    driver.update(
                        base_msgs + total_msgs + end,
                        base_raw + total_raw + writer.raw_bytes_written(),
                        base_comp + total_comp + writer.compressed_bytes_written(),
                    )?;
                }
                drop(encoded_batch);
                start = end;
            }
            Ok(())
        })();

        match res {
            Ok(()) => {
                let (r, c) = finish_output_writer(writer, tmp_path.as_deref(), dest)?;
                total_raw += r;
                total_comp += c;
                total_msgs += jobs.len();
            }
            Err(e) => {
                drop(writer);
                if let Some(ref tmp) = tmp_path {
                    let _ = fs::remove_file(tmp);
                }
                return Err(e);
            }
        }
    }

    Ok((total_raw, total_comp, total_msgs))
}

#[inline]
fn estimate_mutating_job_mem(job: &MessageWriteJob) -> usize {
    let raw = job.msg_len as usize;
    let decoded = job.number_of_points.saturating_mul(8);
    raw.saturating_mul(2).saturating_add(decoded).max(4096)
}

fn process_mutating_job(
    src_files: &[FilterSrc],
    job: &MessageWriteJob,
    reg: &Registry,
) -> Result<Vec<u8>, FilterError> {
    let mut raw = vec![0u8; job.msg_len as usize];
    let src = &src_files[job.src_file_idx as usize];
    src.read_exact_at(&mut raw, job.msg_offset)
        .map_err(|e| FilterError::Io {
            path: format!("src_file_{}", job.src_file_idx),
            source: e,
        })?;

    let subs = scan_bytes(&raw);
    let sub = subs
        .get(job.sub_index as usize)
        .ok_or_else(|| FilterError::InvalidConfig {
            msg: format!(
                "missing submessage {} during mutating filter",
                job.sub_index
            ),
        })?;
    let sub_edition = sub.edition;
    let is_extracted = job.is_multifield && sub_edition == 2;

    // If multi-field GRIB2 message, normalize to a single self-contained GRIB2 message first.
    let mut msg_buf = if is_extracted {
        extract_single_grib2_submessage(&raw, sub)?
    } else {
        raw
    };

    let subs_single = if is_extracted {
        scan_bytes(&msg_buf)
    } else {
        subs
    };
    let single_sub = &subs_single[if is_extracted {
        0
    } else {
        job.sub_index as usize
    }];
    let meta = extract_submessage_meta(&msg_buf, single_sub, reg, false, true);

    let needs_repack = job.packing_override.is_some()
        || job.bpv_override.is_some()
        || job.dec_scale_override.is_some();

    if single_sub.edition == 2 {
        let len_before = msg_buf.len();
        apply_grib2_mutations(&mut msg_buf, single_sub, &job.mutations, reg)?;
        if !needs_repack {
            return Ok(msg_buf);
        }
        let subs_repack;
        let repack_sub = if msg_buf.len() != len_before {
            subs_repack = scan_bytes(&msg_buf);
            subs_repack
                .first()
                .ok_or_else(|| FilterError::InvalidConfig {
                    msg: "mutated GRIB2 message failed structural rescan".to_string(),
                })?
        } else {
            single_sub
        };
        let target_packing = job
            .packing_override
            .as_deref()
            .unwrap_or(meta.packing_type.as_str());
        let inherited_bpv = (meta.bits_per_value > 0).then_some(meta.bits_per_value);
        let target_bpv = job.bpv_override.or(inherited_bpv);
        let packing_spec = parse_packing_spec(target_packing, target_bpv, job.dec_scale_override)?;

        let mut values = vec![0.0_f64; decoded_value_count(&msg_buf, repack_sub, &meta.grid)];
        let mut os = OutputSlice::F64(&mut values);
        decode_submessage(
            &msg_buf,
            repack_sub,
            &meta.grid,
            DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: false,
            },
            &mut os,
        )?;

        if matches!(
            packing_spec,
            PackingSpec::SpectralSimple { .. }
                | PackingSpec::SpectralComplex { .. }
                | PackingSpec::SpectralIeee { .. }
        ) {
            return encode_grib2_spectral_from_template(
                &msg_buf,
                repack_sub,
                &meta.grid,
                &values,
                packing_spec,
            );
        }

        Ok(encode_from_template(&msg_buf, &values, packing_spec)?)
    } else {
        // GRIB1
        let sec1_span = single_sub.sections[1].ok_or_else(|| FilterError::InvalidConfig {
            msg: "GRIB1 message missing Section 1".to_string(),
        })?;
        apply_grib1_mutations(
            &mut msg_buf[sec1_span.offset..sec1_span.offset + sec1_span.len],
            &job.mutations,
            reg,
        )?;
        if !needs_repack {
            return Ok(msg_buf);
        }

        let target_packing = job
            .packing_override
            .as_deref()
            .unwrap_or(meta.packing_type.as_str());
        let g1_packing = parse_grib1_repack_packing(target_packing, job.bpv_override)?;
        let bpv = job.bpv_override.unwrap_or_else(|| {
            if matches!(g1_packing, Grib1Packing::SecondOrder { .. })
                && meta.packing_type.starts_with("grid_second_order")
            {
                meta.bits_per_value.clamp(16, 24)
            } else if meta.bits_per_value == 0 {
                16
            } else {
                meta.bits_per_value
            }
        });
        let dec = job.dec_scale_override.unwrap_or(0);

        let mut values = vec![0.0_f64; decoded_value_count(&msg_buf, single_sub, &meta.grid)];
        let mut os = OutputSlice::F64(&mut values);
        decode_submessage(
            &msg_buf,
            single_sub,
            &meta.grid,
            DecodeOptions {
                missing_value: f64::NAN,
                apply_alternative_row_scan: false,
            },
            &mut os,
        )?;

        if single_sub.sections[2].is_some() {
            Ok(encode_grib1_from_template(
                &msg_buf,
                InputValues::F64(&values),
                &Grib1TemplateOverrides::default(),
                Grib1TemplatePacking::Explicit {
                    packing: g1_packing,
                    bits_per_value: bpv,
                    decimal_scale_factor: dec,
                },
            )?)
        } else {
            let s1 = sec1_span.slice(&msg_buf);
            let g1_spec = build_grib1_encode_spec(s1, None, &meta.grid)?;
            Ok(encode_grib1_message_with_packing(
                InputValues::F64(&values),
                &g1_spec,
                g1_packing,
                bpv,
                dec,
            )?)
        }
    }
}

fn extract_single_grib2_submessage(
    raw: &[u8],
    sub: &SubmessageRef,
) -> Result<Vec<u8>, FilterError> {
    let s1 = sub.sections[1]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 1".to_string(),
        })?
        .slice(raw);
    let s2 = sub.sections[2].map(|s| s.slice(raw));
    let s3 = sub.sections[3]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 3".to_string(),
        })?
        .slice(raw);
    let s4 = sub.sections[4]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 4".to_string(),
        })?
        .slice(raw);
    let s5 = sub.sections[5]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 5".to_string(),
        })?
        .slice(raw);
    let s6 = sub.sections[6]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 6".to_string(),
        })?
        .slice(raw);
    let s7 = sub.sections[7]
        .ok_or_else(|| FilterError::Unsupported {
            msg: "GRIB2 submessage missing Section 7".to_string(),
        })?
        .slice(raw);

    let total_len = 16
        + s1.len()
        + s2.map_or(0, |x| x.len())
        + s3.len()
        + s4.len()
        + s5.len()
        + s6.len()
        + s7.len()
        + 4;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&build_section0(sub.discipline, total_len as u64));
    out.extend_from_slice(s1);
    if let Some(x) = s2 {
        out.extend_from_slice(x);
    }
    out.extend_from_slice(s3);
    out.extend_from_slice(s4);
    out.extend_from_slice(s5);
    out.extend_from_slice(s6);
    out.extend_from_slice(s7);
    out.extend_from_slice(b"7777");
    Ok(out)
}

fn encode_grib2_spectral_from_template(
    template: &[u8],
    sub: &SubmessageRef,
    grid: &GridInfo,
    values: &[f64],
    packing: PackingSpec,
) -> Result<Vec<u8>, FilterError> {
    let (Some(s1_span), Some(s3_span), Some(s4_span)) =
        (sub.sections[1], sub.sections[3], sub.sections[4])
    else {
        return Err(FilterError::InvalidConfig {
            msg: "GRIB2 spectral template missing required section 1/3/4".to_string(),
        });
    };
    let s1 = s1_span.slice(template);
    let s2 = sub.sections[2].map(|s| s.slice(template));
    let s3 = s3_span.slice(template);
    let s4 = s4_span.slice(template);
    let (Some(j), Some(k), Some(m)) = (grid.j_param, grid.k_param, grid.m_param) else {
        return Err(FilterError::InvalidConfig {
            msg: "spectral packing requires J/K/M parameters in Section 3".to_string(),
        });
    };

    let mut out = Vec::with_capacity(16 + s1.len() + s3.len() + s4.len() + values.len() * 4);
    out.resize(16, 0);
    out.extend_from_slice(s1);
    if let Some(x) = s2 {
        out.extend_from_slice(x);
    }
    out.extend_from_slice(s3);
    out.extend_from_slice(s4);

    match packing {
        PackingSpec::SpectralSimple {
            bits_per_value,
            decimal_scale_factor,
        } => {
            append_spectral_simple_sections_5_6_7(
                &mut out,
                InputValues::F64(values),
                bits_per_value,
                decimal_scale_factor,
            )?;
        }
        PackingSpec::SpectralComplex {
            bits_per_value,
            decimal_scale_factor,
            sub_trunc,
            laplacian_bits,
        } => {
            let st = sub_trunc.unwrap_or(((j / 2).min(10)) as u16);
            append_spectral_complex_sections_5_6_7(
                &mut out,
                InputValues::F64(values),
                j,
                k,
                m,
                st,
                st,
                st,
                bits_per_value,
                decimal_scale_factor,
                laplacian_bits.map(f64::from_bits),
            )?;
        }
        PackingSpec::SpectralIeee { precision } => {
            append_spectral_ieee_sections_5_6_7(
                &mut out,
                InputValues::F64(values),
                j,
                k,
                m,
                precision,
            )?;
        }
        _ => unreachable!(),
    }
    out.extend_from_slice(b"7777");
    let total_len = out.len() as u64;
    out[0..16].copy_from_slice(&build_section0(template[6], total_len));
    Ok(out)
}

fn parse_grib1_repack_packing(
    packing: &str,
    bits_per_value: Option<u8>,
) -> Result<Grib1Packing, FilterError> {
    match packing {
        "grid_simple" | "simple" => Ok(Grib1Packing::Simple),
        "grid_ieee" | "ieee" => Ok(Grib1Packing::Ieee {
            precision: match bits_per_value {
                Some(64) => 2,
                _ => 1,
            },
        }),
        "grid_second_order"
        | "second_order"
        | "grid_second_order_SPD2"
        | "second_order_SPD2"
        | "grid_second_order_no_boustrophedonic"
        | "second_order_no_boustrophedonic" => Ok(Grib1Packing::SecondOrder {
            spatial_diff_order: 2,
            boustrophedonic: false,
        }),
        "grid_second_order_no_SPD" | "second_order_no_SPD" => Ok(Grib1Packing::SecondOrder {
            spatial_diff_order: 0,
            boustrophedonic: false,
        }),
        "grid_second_order_SPD1" | "second_order_SPD1" => Ok(Grib1Packing::SecondOrder {
            spatial_diff_order: 1,
            boustrophedonic: false,
        }),
        "grid_second_order_SPD3" | "second_order_SPD3" => Ok(Grib1Packing::SecondOrder {
            spatial_diff_order: 3,
            boustrophedonic: false,
        }),
        "grid_second_order_boustrophedonic" | "second_order_boustrophedonic" => {
            Ok(Grib1Packing::SecondOrder {
                spatial_diff_order: 2,
                boustrophedonic: true,
            })
        }
        "spectral_simple" => Ok(Grib1Packing::SpectralSimple),
        "spectral_complex" => Ok(Grib1Packing::SpectralComplex {
            sub_trunc: None,
            laplacian: None,
        }),
        other => Err(FilterError::Unsupported {
            msg: format!("GRIB1 repack unsupported packingType '{other}'"),
        }),
    }
}

/// Convert a string packing name + optional `(bits_per_value, decimal_scale_factor)` into [`PackingSpec`].
pub fn parse_packing_spec(
    packing: &str,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
) -> Result<PackingSpec, FilterError> {
    let dec = decimal_scale_factor.unwrap_or(0);
    match packing {
        "grid_simple" | "simple" => Ok(PackingSpec::Simple {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
        }),
        "grid_ccsds" | "ccsds" | "aec" => Ok(PackingSpec::Ccsds {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            block_size: DEFAULT_CCSDS_BLOCK_SIZE,
            rsi: DEFAULT_CCSDS_RSI,
            flags: DEFAULT_CCSDS_FLAGS,
        }),
        "grid_complex" | "complex" => Ok(PackingSpec::Complex {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            spatial_diff_order: 0,
        }),
        "grid_complex_spatial_differencing"
        | "complex_spatial_differencing"
        | "grid_second_order"
        | "second_order" => Ok(PackingSpec::Complex {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            spatial_diff_order: 2,
        }),
        "grid_second_order_50001" | "second_order_50001" | "5.50001" => {
            Ok(PackingSpec::SecondOrder {
                bits_per_value: bits_per_value.unwrap_or(16),
                decimal_scale_factor: dec,
                spatial_diff_order: 2,
                boustrophedonic: false,
                drt: 50001,
            })
        }
        "grid_second_order_50002" | "second_order_50002" | "5.50002" => {
            Ok(PackingSpec::SecondOrder {
                bits_per_value: bits_per_value.unwrap_or(16),
                decimal_scale_factor: dec,
                spatial_diff_order: 2,
                boustrophedonic: false,
                drt: 50002,
            })
        }
        "grid_ieee" | "ieee" => Ok(PackingSpec::Ieee {
            precision: match bits_per_value {
                Some(64) => 2,
                _ => 1,
            },
        }),
        "grid_png" | "png" => Ok(PackingSpec::Png {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
        }),
        "grid_jpeg" | "jpeg" => Ok(PackingSpec::Jpeg2000 {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            compression_type: 0,
            compression_ratio: 255,
        }),
        "spectral_simple" => Ok(PackingSpec::SpectralSimple {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
        }),
        "spectral_complex" => Ok(PackingSpec::SpectralComplex {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            sub_trunc: None,
            laplacian_bits: None,
        }),
        "spectral_ieee" | "5.50000" => Ok(PackingSpec::SpectralIeee {
            precision: match bits_per_value {
                Some(64) => 2,
                _ => 1,
            },
        }),
        "grid_simple_log_preprocessing" | "log_simple" => Ok(PackingSpec::LogSimple {
            bits_per_value: bits_per_value.unwrap_or(16),
            decimal_scale_factor: dec,
            pre_processing_param_bits: None,
        }),
        "grid_run_length" | "run_length" => Ok(PackingSpec::RunLength {
            bits_per_value: bits_per_value.unwrap_or(0),
            decimal_scale_factor: dec.clamp(0, 255) as u8,
        }),
        other => Err(FilterError::Unsupported {
            msg: format!("unsupported packingType '{other}'"),
        }),
    }
}

fn active_stat_tr_offset(s4: &[u8], stat_pos: usize) -> Option<usize> {
    if stat_pos + 8 > s4.len() {
        return None;
    }
    let nr = s4[stat_pos + 7] as usize;
    if nr == 1 && stat_pos + 24 <= s4.len() {
        Some(stat_pos + 12)
    } else if nr >= 2 && stat_pos + 12 + nr * 12 <= s4.len() {
        let mut chosen = 0usize;
        for i in 0..nr {
            if s4[stat_pos + 12 + i * 12 + 1] == 2 {
                chosen = i;
                break;
            }
        }
        Some(stat_pos + 12 + chosen * 12)
    } else {
        None
    }
}

fn read_stat_tr_offset_sec(s4: &[u8], stat_pos: usize) -> i128 {
    let Some(tr_off) = active_stat_tr_offset(s4, stat_pos) else {
        return 0;
    };
    let tr_unit = s4[tr_off + 2] as i64;
    let tr_len = u32_be(&s4[tr_off + 3..tr_off + 7]);
    if tr_len == 0xffff_ffff {
        return 0;
    }
    grib2_unit_to_seconds(tr_unit).map_or(0, |tu| (tr_len as i128) * (tu as i128))
}

fn apply_grib2_forecast_time(
    msg: &mut [u8],
    s4_span: crate::header::SectionSpan,
    layout: crate::pdt_ext::Grib2PdtLayout,
    ft: i64,
) -> Result<(), FilterError> {
    let ft_pos = layout.ft_pos.ok_or_else(|| FilterError::Unsupported {
        msg: format!(
            "PDT 4.{} does not support forecastTime mutation",
            layout.pdt
        ),
    })?;
    if layout.ft_bytes <= 3 {
        return Err(FilterError::Unsupported {
            msg: format!("PDT 4.{} has no forecastTime field", layout.pdt),
        });
    }
    let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
    if ft_pos + layout.ft_bytes > s4.len() {
        return Err(FilterError::InvalidConfig {
            msg: format!("truncated Section 4 forecastTime in PDT 4.{}", layout.pdt),
        });
    }
    // `FilterKeys` evaluates `set step = ...` in hours (`step_unit = 1`).
    s4[ft_pos + 6] = 1;
    if layout.ft_bytes == 9 {
        let ft_u16 = u16::try_from(ft).map_err(|_| FilterError::InvalidConfig {
            msg: format!("PDT 4.44 2-byte forecastTime {ft} out of u16 range 0..=65535"),
        })?;
        s4[ft_pos + 7..ft_pos + 9].copy_from_slice(&ft_u16.to_be_bytes());
    } else {
        let enc = encode_signed4(ft)?;
        s4[ft_pos + 7..ft_pos + 11].copy_from_slice(&enc);
    }
    Ok(())
}

enum Grib2StatStepTarget {
    Start(i64),
    End(i64),
}

fn encode_grib2_stat_range_len(diff_sec: i128) -> Result<(u8, u32), FilterError> {
    let (stat_unit, range_len_i128) = if diff_sec % 3600 == 0 {
        (1u8, diff_sec / 3600)
    } else if diff_sec % 60 == 0 {
        (0u8, diff_sec / 60)
    } else {
        (13u8, diff_sec)
    };
    let range_len = u32::try_from(range_len_i128).map_err(|_| FilterError::InvalidConfig {
        msg: format!("lengthOfTimeRange {range_len_i128} overflows u32"),
    })?;
    Ok((stat_unit, range_len))
}

fn apply_grib2_stat_step_mutation(
    msg: &mut [u8],
    s4_span: SectionSpan,
    layout: crate::pdt_ext::Grib2PdtLayout,
    stat_pos: usize,
    target: Grib2StatStepTarget,
) -> Result<(), FilterError> {
    let key_name = match target {
        Grib2StatStepTarget::Start(_) => "startStep",
        Grib2StatStepTarget::End(_) => "endStep",
    };
    let ft_pos = layout.ft_pos.ok_or_else(|| FilterError::Unsupported {
        msg: format!(
            "PDT 4.{} does not support {key_name} mutation without forecastTime",
            layout.pdt
        ),
    })?;
    if layout.ft_bytes <= 3 {
        return Err(FilterError::Unsupported {
            msg: format!("PDT 4.{} has no forecastTime field", layout.pdt),
        });
    }
    let s4 = &msg[s4_span.offset..s4_span.offset + s4_span.len];
    if ft_pos + layout.ft_bytes > s4.len() {
        return Err(FilterError::InvalidConfig {
            msg: format!("truncated Section 4 forecastTime in PDT 4.{}", layout.pdt),
        });
    }
    let tr_off = active_stat_tr_offset(s4, stat_pos).ok_or_else(|| FilterError::InvalidConfig {
        msg: format!(
            "truncated or empty statistical time range in PDT 4.{}",
            layout.pdt
        ),
    })?;
    let ft_unit = s4[ft_pos + 6] as i64;
    let ft_val = if layout.ft_bytes == 9 {
        u16_be(&s4[ft_pos + 7..ft_pos + 9]) as i64
    } else {
        signed4(&s4[ft_pos + 7..ft_pos + 11])
    };
    let ft_u_sec = grib2_unit_to_seconds(ft_unit).ok_or_else(|| FilterError::Unsupported {
        msg: format!("unsupported forecastTime unit {ft_unit} for set {key_name}"),
    })?;
    let old_start_sec = i128::from(ft_val) * i128::from(ft_u_sec);

    match target {
        Grib2StatStepTarget::End(end) => {
            let end_sec = i128::from(end) * 3600;
            let diff_sec = end_sec - old_start_sec;
            if diff_sec < 0 {
                return Err(FilterError::InvalidConfig {
                    msg: format!("statistical time range endStep ({end}) precedes startStep"),
                });
            }
            let (stat_unit, range_len) = encode_grib2_stat_range_len(diff_sec)?;
            let s4_mut = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
            s4_mut[tr_off + 2] = stat_unit;
            s4_mut[tr_off + 3..tr_off + 7].copy_from_slice(&range_len.to_be_bytes());
        }
        Grib2StatStepTarget::Start(st) => {
            let tr_unit = s4[tr_off + 2] as i64;
            let tr_len = u32_be(&s4[tr_off + 3..tr_off + 7]);
            if tr_len == 0xffff_ffff {
                return Err(FilterError::InvalidConfig {
                    msg: format!(
                        "missing lengthOfTimeRange in PDT 4.{} for set startStep",
                        layout.pdt
                    ),
                });
            }
            let tr_u_sec =
                grib2_unit_to_seconds(tr_unit).ok_or_else(|| FilterError::Unsupported {
                    msg: format!("unsupported lengthOfTimeRange unit {tr_unit} for set startStep"),
                })?;
            let old_end_sec = old_start_sec + i128::from(tr_len) * i128::from(tr_u_sec);
            let new_start_sec = i128::from(st) * 3600;
            let diff_sec = old_end_sec - new_start_sec;
            if diff_sec < 0 {
                return Err(FilterError::InvalidConfig {
                    msg: format!("statistical time range startStep ({st}) exceeds endStep"),
                });
            }
            let (stat_unit, range_len) = encode_grib2_stat_range_len(diff_sec)?;
            apply_grib2_forecast_time(msg, s4_span, layout, st)?;
            let s4_mut = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
            s4_mut[tr_off + 2] = stat_unit;
            s4_mut[tr_off + 3..tr_off + 7].copy_from_slice(&range_len.to_be_bytes());
        }
    }
    Ok(())
}

fn get_grib2_pdt_layout(
    cached: &mut Option<crate::pdt_ext::Grib2PdtLayout>,
    msg_buf: &[u8],
    span: SectionSpan,
) -> Result<crate::pdt_ext::Grib2PdtLayout, FilterError> {
    if let Some(l) = *cached {
        return Ok(l);
    }
    let s4 = &msg_buf[span.offset..span.offset + span.len];
    let l = compute_grib2_pdt_layout(s4).map_err(|msg| FilterError::Unsupported { msg })?;
    if s4.len() < l.min_body_len {
        return Err(FilterError::InvalidConfig {
            msg: format!(
                "truncated Section 4 for PDT 4.{} ({} < {} bytes)",
                l.pdt,
                s4.len(),
                l.min_body_len
            ),
        });
    }
    *cached = Some(l);
    Ok(l)
}

fn patch_grib2_pinned_surface_slot(
    s4: &mut [u8],
    off: usize,
    surf_type: Option<u8>,
    sf: Option<Option<i8>>,
    sv: Option<Option<u32>>,
) -> Result<(), FilterError> {
    if let Some(t) = surf_type {
        s4[off] = t;
        if t == 255 || is_valueless_grib2_surface(t) {
            if sf.is_none() {
                s4[off + 1] = 0xff;
            }
            if sv.is_none() {
                s4[off + 2..off + 6].fill(0xff);
            }
        }
    }
    if let Some(sf_opt) = sf {
        s4[off + 1] = match sf_opt {
            Some(v) => encode_signed1(i64::from(v))?,
            None => 0xff,
        };
    }
    if let Some(sv_opt) = sv {
        s4[off + 2..off + 6].copy_from_slice(&sv_opt.unwrap_or(0xffff_ffff).to_be_bytes());
    }
    Ok(())
}

fn resize_sec4_vertical_tail_if_needed(
    msg: &mut Vec<u8>,
    s4_span: &mut SectionSpan,
    layout: crate::pdt_ext::Grib2PdtLayout,
    orig_t1: u8,
    new_t1: u8,
    old_nv: usize,
) -> Result<(), FilterError> {
    if !sec4_vertical_tail_needs_resize(orig_t1, new_t1, old_nv) {
        return Ok(());
    }
    let mut s4 = msg[s4_span.offset..s4_span.offset + s4_span.len].to_vec();
    let pdt_u16 = u16::try_from(layout.pdt).unwrap_or(u16::MAX);
    patch_sec4_vertical_tail(
        &mut s4,
        orig_t1,
        new_t1,
        old_nv,
        layout.min_body_len,
        pdt_u16,
        &TemplateOverrides::default(),
    )?;
    let new_s4_len = s4.len();
    if new_s4_len != s4_span.len {
        msg.splice(s4_span.offset..s4_span.offset + s4_span.len, s4);
        s4_span.len = new_s4_len;
        if msg.len() >= 16 {
            let total_len = msg.len() as u64;
            msg[8..16].copy_from_slice(&total_len.to_be_bytes());
        }
    } else {
        msg[s4_span.offset..s4_span.offset + s4_span.len].copy_from_slice(&s4);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "applies GRIB2 parameter mutation in place using mutable message buffer, section span, cached PDT layout, and registry"
)]
fn apply_grib2_param_mutation(
    msg: &mut Vec<u8>,
    s4_span: &mut SectionSpan,
    cached_layout: &mut Option<crate::pdt_ext::Grib2PdtLayout>,
    active_isobaric_pa: &mut Option<bool>,
    reg: &Registry,
    sn: Option<&str>,
    pid: Option<i64>,
    tol: Option<&str>,
) -> Result<(), FilterError> {
    let (spec, pinned) = lookup_grib2_param_or_err(reg, sn, pid, tol)?;
    msg[6] = spec.discipline;
    {
        let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
        if s4.len() < 11 {
            return Err(FilterError::InvalidConfig {
                msg: "truncated GRIB2 Section 4 parameter octets".to_string(),
            });
        }
        s4[9] = spec.parameter_category;
        s4[10] = spec.parameter_number;
    }
    if !pinned.is_empty() {
        let layout = get_grib2_pdt_layout(cached_layout, msg, *s4_span)?;
        let surf_pos = layout.surf_pos.ok_or_else(|| FilterError::Unsupported {
            msg: format!(
                "PDT 4.{} has no fixed-surface field for cross-surface parameter",
                layout.pdt
            ),
        })?;
        if s4_span.offset + s4_span.len > msg.len() || surf_pos + 12 > s4_span.len {
            return Err(FilterError::InvalidConfig {
                msg: format!("truncated Section 4 fixed surface in PDT 4.{}", layout.pdt),
            });
        }
        let (orig_t1, new_t1, old_nv) = {
            let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
            let orig_t1 = s4[surf_pos];
            let old_nv = u16_be(&s4[5..7]) as usize;
            patch_grib2_pinned_surface_slot(
                s4,
                surf_pos,
                pinned.type_of_first_fixed_surface,
                pinned.scale_factor_of_first_fixed_surface,
                pinned.scaled_value_of_first_fixed_surface,
            )?;
            if pinned.type_of_first_fixed_surface.is_some()
                && pinned.type_of_second_fixed_surface.is_none()
            {
                s4[surf_pos + 6..surf_pos + 12].fill(0xff);
            } else {
                patch_grib2_pinned_surface_slot(
                    s4,
                    surf_pos + 6,
                    pinned.type_of_second_fixed_surface,
                    pinned.scale_factor_of_second_fixed_surface,
                    pinned.scaled_value_of_second_fixed_surface,
                )?;
            }
            (orig_t1, s4[surf_pos], old_nv)
        };
        *active_isobaric_pa = None;
        if orig_t1 != new_t1 {
            resize_sec4_vertical_tail_if_needed(msg, s4_span, layout, orig_t1, new_t1, old_nv)?;
        }
    }
    Ok(())
}

fn encode_grib2_fixed_surface_slot(
    ps: u8,
    s4: &mut [u8],
    surf_pos: usize,
    surf_offset: usize,
    lvl: f64,
    active_isobaric_pa: &mut Option<bool>,
    pdt: i64,
) -> Result<(), FilterError> {
    let off = surf_pos + surf_offset;
    if off + 6 > s4.len() {
        return Err(FilterError::InvalidConfig {
            msg: format!("truncated Section 4 fixed surface in PDT 4.{pdt}"),
        });
    }
    let is_pa = *active_isobaric_pa.get_or_insert_with(|| {
        s4[surf_pos] == 100
            && s4[surf_pos + 1] == 0
            && u32_be(&s4[surf_pos + 2..surf_pos + 6]) < 100
    });
    let surf_type = s4[off];
    let mult = if surf_type == 100 && !is_pa {
        100.0
    } else {
        1.0
    };
    let (sf, sv) = encode_surface_level(lvl * mult, surf_type, ps)?;
    patch_grib2_pinned_surface_slot(s4, off, None, Some(sf), Some(sv))
}

fn patch_grib2_ensemble_total_byte(
    msg: &mut [u8],
    s4_span: SectionSpan,
    layout: &crate::pdt_ext::Grib2PdtLayout,
    tot: u32,
    is_ensemble_forecasts: bool,
) -> Result<(), FilterError> {
    let (pos, width) = if is_ensemble_forecasts {
        match (layout.ensemble_total_pos, layout.total_number_pos) {
            (Some(ep), Some(tp)) if ep != tp => (Some(ep), 1usize),
            (Some(ep), _) => (Some(ep), usize::from(layout.total_number_bytes.max(1))),
            (None, tp) => (tp, usize::from(layout.total_number_bytes.max(1))),
        }
    } else {
        (
            layout.total_number_pos,
            usize::from(layout.total_number_bytes.max(1)),
        )
    };
    let pos = pos.ok_or_else(|| FilterError::Unsupported {
        msg: format!(
            "PDT 4.{} has no {} field",
            layout.pdt,
            if is_ensemble_forecasts {
                "numberOfForecastsInEnsemble"
            } else {
                "totalNumber"
            }
        ),
    })?;
    let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
    if pos + width > s4.len() {
        return Err(FilterError::InvalidConfig {
            msg: format!(
                "truncated Section 4 {} in PDT 4.{}",
                if is_ensemble_forecasts {
                    "numberOfForecastsInEnsemble"
                } else {
                    "totalNumber"
                },
                layout.pdt
            ),
        });
    }
    if width == 4 {
        s4[pos..pos + 4].copy_from_slice(&tot.to_be_bytes());
    } else {
        let tot_u8 = u8::try_from(tot).map_err(|_| FilterError::InvalidConfig {
            msg: format!("ensemble total value {tot} out of u8 range 0..=255"),
        })?;
        s4[pos] = tot_u8;
    }
    Ok(())
}

fn apply_grib2_mutations(
    msg: &mut Vec<u8>,
    sub: &SubmessageRef,
    mutations: &[MutationOp],
    reg: &Registry,
) -> Result<(), FilterError> {
    if mutations.is_empty() {
        return Ok(());
    }
    let s1_span = sub.sections[1].ok_or_else(|| FilterError::InvalidConfig {
        msg: "GRIB2 message missing Section 1".to_string(),
    })?;
    let mut s4_span = sub.sections[4].ok_or_else(|| FilterError::InvalidConfig {
        msg: "GRIB2 message missing Section 4".to_string(),
    })?;

    let mut cached_layout: Option<crate::pdt_ext::Grib2PdtLayout> = None;
    let mut active_isobaric_pa: Option<bool> = None;
    let mut recompute_stat_end = false;

    for op in mutations {
        match op {
            MutationOp::SetDiscipline(d) => {
                msg[6] = *d;
            }
            MutationOp::SetDataDate(date) => {
                let s1 = &mut msg[s1_span.offset..s1_span.offset + s1_span.len];
                if s1.len() >= 16 {
                    let y = (date / 10000) as u16;
                    let m = ((date / 100) % 100) as u8;
                    let d = (date % 100) as u8;
                    s1[12..14].copy_from_slice(&y.to_be_bytes());
                    s1[14] = m;
                    s1[15] = d;
                }
                recompute_stat_end = true;
            }
            MutationOp::SetDataTime(hh, mm, ss) => {
                let s1 = &mut msg[s1_span.offset..s1_span.offset + s1_span.len];
                if s1.len() >= 19 {
                    s1[16] = *hh;
                    s1[17] = *mm;
                    s1[18] = *ss;
                } else if s1.len() >= 18 {
                    s1[16] = *hh;
                    s1[17] = *mm;
                }
                recompute_stat_end = true;
            }
            MutationOp::SetCentreInt(code) => {
                let s1 = &mut msg[s1_span.offset..s1_span.offset + s1_span.len];
                if s1.len() >= 7 {
                    s1[5..7].copy_from_slice(&(*code as u16).to_be_bytes());
                }
            }
            MutationOp::SetCentreStr(abbrev) => {
                let code = reg
                    .centre_code(2, abbrev)
                    .ok_or_else(|| FilterError::Unsupported {
                        msg: format!("unknown GRIB2 centre abbreviation '{abbrev}'"),
                    })?;
                let s1 = &mut msg[s1_span.offset..s1_span.offset + s1_span.len];
                if s1.len() >= 7 {
                    s1[5..7].copy_from_slice(&(code as u16).to_be_bytes());
                }
            }
            MutationOp::SetSubCentre(sc) => {
                let s1 = &mut msg[s1_span.offset..s1_span.offset + s1_span.len];
                if s1.len() >= 9 {
                    s1[7..9].copy_from_slice(&(*sc as u16).to_be_bytes());
                }
            }
            MutationOp::SetParameterCategory(cat) => {
                let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                if s4.len() >= 10 {
                    s4[9] = *cat;
                }
            }
            MutationOp::SetParameterNumber(num) => {
                let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                if s4.len() >= 11 {
                    s4[10] = *num;
                }
            }
            MutationOp::SetShortName {
                short_name: sn,
                type_of_level: tol,
            } => {
                apply_grib2_param_mutation(
                    msg,
                    &mut s4_span,
                    &mut cached_layout,
                    &mut active_isobaric_pa,
                    reg,
                    Some(sn),
                    None,
                    tol.as_deref(),
                )?;
            }
            MutationOp::SetParamId {
                param_id: pid,
                type_of_level: tol,
            } => {
                apply_grib2_param_mutation(
                    msg,
                    &mut s4_span,
                    &mut cached_layout,
                    &mut active_isobaric_pa,
                    reg,
                    None,
                    Some(*pid),
                    tol.as_deref(),
                )?;
            }
            MutationOp::SetStartStep(st) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                if let Some(stat_pos) = layout.stat_pos {
                    apply_grib2_stat_step_mutation(
                        msg,
                        s4_span,
                        layout,
                        stat_pos,
                        Grib2StatStepTarget::Start(*st),
                    )?;
                } else {
                    apply_grib2_forecast_time(msg, s4_span, layout, *st)?;
                }
                recompute_stat_end = true;
            }
            MutationOp::SetEndStep(end) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                if let Some(stat_pos) = layout.stat_pos {
                    apply_grib2_stat_step_mutation(
                        msg,
                        s4_span,
                        layout,
                        stat_pos,
                        Grib2StatStepTarget::End(*end),
                    )?;
                } else {
                    apply_grib2_forecast_time(msg, s4_span, layout, *end)?;
                }
                recompute_stat_end = true;
            }
            MutationOp::SetLevel(lvl) | MutationOp::SetTopLevel(lvl) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                let surf_pos = layout.surf_pos.ok_or_else(|| FilterError::Unsupported {
                    msg: format!("PDT 4.{} has no fixed-surface level field", layout.pdt),
                })?;
                let ps = if s1_span.len >= 20 {
                    msg[s1_span.offset + 19]
                } else {
                    0
                };
                let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                encode_grib2_fixed_surface_slot(
                    ps,
                    s4,
                    surf_pos,
                    0,
                    *lvl,
                    &mut active_isobaric_pa,
                    layout.pdt,
                )?;
            }
            MutationOp::SetBottomLevel(lvl) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                let surf_pos = layout.surf_pos.ok_or_else(|| FilterError::Unsupported {
                    msg: format!("PDT 4.{} has no fixed-surface level field", layout.pdt),
                })?;
                let ps = if s1_span.len >= 20 {
                    msg[s1_span.offset + 19]
                } else {
                    0
                };
                let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                if surf_pos + 12 > s4.len() {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("truncated Section 4 fixed surface in PDT 4.{}", layout.pdt),
                    });
                }
                if s4[surf_pos + 6] == 255 {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB2 message has no second fixed surface (typeOfSecondFixedSurface == 255)".to_string(),
                    });
                }
                encode_grib2_fixed_surface_slot(
                    ps,
                    s4,
                    surf_pos,
                    6,
                    *lvl,
                    &mut active_isobaric_pa,
                    layout.pdt,
                )?;
            }
            MutationOp::SetTypeOfLevel(tol) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                let surf_pos = layout.surf_pos.ok_or_else(|| FilterError::Unsupported {
                    msg: format!(
                        "PDT 4.{} has no fixed-surface typeOfLevel field",
                        layout.pdt
                    ),
                })?;
                let kind =
                    classify_grib2_type_of_level(tol).ok_or_else(|| FilterError::Unsupported {
                        msg: format!("unsupported GRIB2 typeOfLevel '{tol}'"),
                    })?;
                if s4_span.offset + s4_span.len > msg.len() || surf_pos + 12 > s4_span.len {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("truncated Section 4 fixed surface in PDT 4.{}", layout.pdt),
                    });
                }
                let (orig_t1, new_t1, old_nv) = patch_sec4_fixed_surface_for_type_of_level(
                    &mut msg[s4_span.offset..s4_span.offset + s4_span.len],
                    surf_pos,
                    kind,
                );
                active_isobaric_pa = match kind {
                    Grib2LevelSurfaceKind::Single { .. } => Some(tol == "isobaricInPa"),
                    Grib2LevelSurfaceKind::DualValueless { .. }
                    | Grib2LevelSurfaceKind::Layer { .. } => Some(false),
                };
                resize_sec4_vertical_tail_if_needed(
                    msg,
                    &mut s4_span,
                    layout,
                    orig_t1,
                    new_t1,
                    old_nv,
                )?;
            }
            MutationOp::SetNumber(num) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                let pos = layout.number_pos.ok_or_else(|| FilterError::Unsupported {
                    msg: format!("PDT 4.{} has no perturbationNumber field", layout.pdt),
                })?;
                let width = usize::from(layout.number_bytes.max(1));
                let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                if pos + width > s4.len() {
                    return Err(FilterError::InvalidConfig {
                        msg: format!(
                            "truncated Section 4 perturbationNumber in PDT 4.{}",
                            layout.pdt
                        ),
                    });
                }
                if width == 4 {
                    s4[pos..pos + 4].copy_from_slice(&num.to_be_bytes());
                } else {
                    let num_u8 = u8::try_from(*num).map_err(|_| FilterError::InvalidConfig {
                        msg: format!("number value {num} out of u8 range 0..=255"),
                    })?;
                    s4[pos] = num_u8;
                }
            }
            MutationOp::SetTotalNumber(tot) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                patch_grib2_ensemble_total_byte(msg, s4_span, &layout, *tot, false)?;
            }
            MutationOp::SetNumberOfForecastsInEnsemble(tot) => {
                let layout = get_grib2_pdt_layout(&mut cached_layout, msg, s4_span)?;
                patch_grib2_ensemble_total_byte(msg, s4_span, &layout, *tot, true)?;
            }
        }
    }

    if recompute_stat_end {
        let s4_ro = &msg[s4_span.offset..s4_span.offset + s4_span.len];
        let pdt_ro = if s4_ro.len() >= 9 {
            u16_be(&s4_ro[7..9]) as i64
        } else {
            -1
        };
        let layout_opt = match get_grib2_pdt_layout(&mut cached_layout, msg, s4_span) {
            Ok(l) => Some(l),
            Err(e) => {
                if gribx_registry::dispatch::is_statistical_pdt(pdt_ro) {
                    return Err(e);
                }
                None
            }
        };
        if let Some(layout) = layout_opt {
            if let (Some(stat_pos), Some(ft_pos)) = (layout.stat_pos, layout.ft_pos) {
                if layout.ft_bytes > 3 && s1_span.len >= 18 {
                    let (year, month, day, hour, minute, second) = {
                        let s1 = &msg[s1_span.offset..s1_span.offset + s1_span.len];
                        (
                            u16_be(&s1[12..14]) as i64,
                            s1[14] as i64,
                            s1[15] as i64,
                            s1[16] as i64,
                            s1[17] as i64,
                            if s1.len() >= 19 { s1[18] as i64 } else { 0 },
                        )
                    };
                    let s4 = &mut msg[s4_span.offset..s4_span.offset + s4_span.len];
                    if ft_pos + layout.ft_bytes <= s4.len() && stat_pos + 12 <= s4.len() {
                        let ft_unit = s4[ft_pos + 6] as i64;
                        let ft_val = if layout.ft_bytes == 9 {
                            u16_be(&s4[ft_pos + 7..ft_pos + 9]) as i64
                        } else {
                            signed4(&s4[ft_pos + 7..ft_pos + 11])
                        };
                        if let Some(ft_u_sec) = grib2_unit_to_seconds(ft_unit) {
                            let tr_offset_sec = read_stat_tr_offset_sec(s4, stat_pos);
                            let total_sec = (ft_val as i128) * (ft_u_sec as i128) + tr_offset_sec;
                            let (ey_i64, em, ed, eh, emin, esec) = add_seconds_to_datetime(
                                year, month, day, hour, minute, second, total_sec,
                            );
                            let eyear =
                                u16::try_from(ey_i64).map_err(|_| FilterError::InvalidConfig {
                                    msg: format!(
                                        "endOfOverallTimeInterval year {ey_i64} out of u16 range"
                                    ),
                                })?;
                            s4[stat_pos..stat_pos + 2].copy_from_slice(&eyear.to_be_bytes());
                            s4[stat_pos + 2] = em;
                            s4[stat_pos + 3] = ed;
                            s4[stat_pos + 4] = eh;
                            s4[stat_pos + 5] = emin;
                            s4[stat_pos + 6] = esec;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn apply_grib1_forecast_time(s1: &mut [u8], ft: i64) -> Result<(), FilterError> {
    let ft_u16 = u16::try_from(ft).map_err(|_| FilterError::InvalidConfig {
        msg: format!("GRIB1 step {ft} out of u16 range 0..=65535"),
    })?;
    if s1[20] == 10 {
        s1[17] = 1;
        s1[18..20].copy_from_slice(&ft_u16.to_be_bytes());
    } else if ft > 255 {
        if matches!(s1[20], 0 | 1) {
            s1[17] = 1;
            s1[20] = 10;
            s1[18..20].copy_from_slice(&ft_u16.to_be_bytes());
        } else {
            return Err(FilterError::Unsupported {
                msg: format!(
                    "GRIB1 timeRangeIndicator={} cannot encode step {ft} > 255",
                    s1[20]
                ),
            });
        }
    } else if matches!(s1[20], 0 | 1) {
        s1[17] = 1;
        s1[18] = ft as u8;
        s1[19] = 0;
    } else {
        return Err(FilterError::Unsupported {
            msg: format!(
                "cannot set step on GRIB1 timeRangeIndicator={} unitOfTimeRange={}",
                s1[20], s1[17]
            ),
        });
    }
    Ok(())
}

fn apply_grib1_step_mutation(s1: &mut [u8], val: i64, is_start: bool) -> Result<(), FilterError> {
    let key_name = if is_start { "startStep" } else { "endStep" };
    if matches!(s1[20], 0 | 1 | 10) {
        apply_grib1_forecast_time(s1, val)
    } else if matches!(s1[20], 2..=5) && s1[17] == 1 {
        let val_u8 = u8::try_from(val).map_err(|_| FilterError::InvalidConfig {
            msg: format!("GRIB1 {key_name} {val} out of u8 range 0..=255"),
        })?;
        if is_start {
            if val_u8 > s1[19] {
                return Err(FilterError::InvalidConfig {
                    msg: format!("GRIB1 startStep ({val_u8}) exceeds endStep ({})", s1[19]),
                });
            }
            s1[18] = val_u8;
        } else {
            if val_u8 < s1[18] {
                return Err(FilterError::InvalidConfig {
                    msg: format!("GRIB1 endStep ({val_u8}) precedes startStep ({})", s1[18]),
                });
            }
            s1[19] = val_u8;
        }
        Ok(())
    } else {
        Err(FilterError::Unsupported {
            msg: format!(
                "cannot set {key_name} on GRIB1 timeRangeIndicator={} unitOfTimeRange={}",
                s1[20], s1[17]
            ),
        })
    }
}

fn apply_grib1_mutations(
    s1: &mut [u8],
    mutations: &[MutationOp],
    reg: &Registry,
) -> Result<(), FilterError> {
    if s1.len() < 28 {
        return Ok(());
    }
    for op in mutations {
        match op {
            MutationOp::SetDataDate(date) => {
                let year = (date / 10000) as u16;
                let month = ((date / 100) % 100) as u8;
                let day = (date % 100) as u8;
                if year >= 1 {
                    s1[24] = ((year - 1) / 100 + 1) as u8;
                    s1[12] = ((year - 1) % 100 + 1) as u8;
                }
                s1[13] = month;
                s1[14] = day;
            }
            MutationOp::SetDataTime(hh, mm, _) => {
                s1[15] = *hh;
                s1[16] = *mm;
            }
            MutationOp::SetCentreInt(code) => {
                s1[4] = *code as u8;
            }
            MutationOp::SetCentreStr(abbrev) => {
                let code = reg
                    .centre_code(1, abbrev)
                    .ok_or_else(|| FilterError::Unsupported {
                        msg: format!("unknown GRIB1 centre abbreviation '{abbrev}'"),
                    })?;
                s1[4] = code as u8;
            }
            MutationOp::SetSubCentre(sc) => {
                s1[25] = *sc as u8;
            }
            MutationOp::SetParameterNumber(n) => {
                s1[8] = *n;
            }
            MutationOp::SetDiscipline(_) | MutationOp::SetParameterCategory(_) => {
                return Err(FilterError::Unsupported {
                    msg: "GRIB1 does not support discipline or parameterCategory mutations"
                        .to_string(),
                });
            }
            MutationOp::SetShortName { short_name, .. } => {
                let cur_lvl = if is_grib1_split_level(s1[9]) {
                    (s1[10] != 0xff).then_some(s1[10] as i64)
                } else {
                    let raw = u16_be(&s1[10..12]);
                    (raw != 0xffff).then_some(raw as i64)
                };
                let (tv, iop, _, _) = lookup_grib1_param(
                    reg,
                    s1[4] as i64,
                    s1[25] as i64,
                    s1[3],
                    s1[9],
                    cur_lvl,
                    Some(short_name),
                    None,
                )
                .ok_or_else(|| FilterError::Unsupported {
                    msg: format!(
                        "cannot map GRIB1 shortName '{short_name}' for centre={} table2Version={}",
                        s1[4], s1[3]
                    ),
                })?;
                s1[3] = tv;
                s1[8] = iop;
            }
            MutationOp::SetParamId { param_id, .. } => {
                let cur_lvl = if is_grib1_split_level(s1[9]) {
                    (s1[10] != 0xff).then_some(s1[10] as i64)
                } else {
                    let raw = u16_be(&s1[10..12]);
                    (raw != 0xffff).then_some(raw as i64)
                };
                let (tv, iop, _, _) = lookup_grib1_param(
                    reg,
                    s1[4] as i64,
                    s1[25] as i64,
                    s1[3],
                    s1[9],
                    cur_lvl,
                    None,
                    Some(*param_id),
                )
                .ok_or_else(|| FilterError::Unsupported {
                    msg: format!(
                        "cannot map GRIB1 paramId {param_id} for centre={} table2Version={}",
                        s1[4], s1[3]
                    ),
                })?;
                s1[3] = tv;
                s1[8] = iop;
            }
            MutationOp::SetTypeOfLevel(tol) => {
                let code = lookup_grib1_type_of_level(reg, s1[4] as i64, s1[25] as i64, tol)
                    .ok_or_else(|| FilterError::Unsupported {
                        msg: format!("unsupported GRIB1 typeOfLevel '{tol}'"),
                    })?;
                s1[9] = code;
            }
            MutationOp::SetLevel(lvl) | MutationOp::SetTopLevel(lvl) => {
                if !lvl.is_finite() {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("non-finite GRIB1 level {lvl}"),
                    });
                }
                let v = lvl.round() as i64;
                if is_grib1_split_level(s1[9]) {
                    if !(0..=254).contains(&v) {
                        return Err(FilterError::InvalidConfig {
                            msg: format!("GRIB1 split-level topLevel {v} out of range 0..=254"),
                        });
                    }
                    s1[10] = v as u8;
                } else {
                    if !(0..=65534).contains(&v) {
                        return Err(FilterError::InvalidConfig {
                            msg: format!("GRIB1 level {v} out of range 0..=65534"),
                        });
                    }
                    s1[10..12].copy_from_slice(&(v as u16).to_be_bytes());
                }
            }
            MutationOp::SetBottomLevel(lvl) => {
                if !lvl.is_finite() {
                    return Err(FilterError::InvalidConfig {
                        msg: format!("non-finite GRIB1 bottomLevel {lvl}"),
                    });
                }
                let v = lvl.round() as i64;
                if is_grib1_split_level(s1[9]) {
                    if !(0..=254).contains(&v) {
                        return Err(FilterError::InvalidConfig {
                            msg: format!("GRIB1 split-level bottomLevel {v} out of range 0..=254"),
                        });
                    }
                    s1[11] = v as u8;
                } else {
                    if !(0..=65534).contains(&v) {
                        return Err(FilterError::InvalidConfig {
                            msg: format!("GRIB1 level {v} out of range 0..=65534"),
                        });
                    }
                    s1[10..12].copy_from_slice(&(v as u16).to_be_bytes());
                }
            }
            MutationOp::SetStartStep(st) => {
                apply_grib1_step_mutation(s1, *st, true)?;
            }
            MutationOp::SetEndStep(end) => {
                apply_grib1_step_mutation(s1, *end, false)?;
            }
            MutationOp::SetNumber(num) => {
                if s1.len() <= 40 || (s1[4] != 98 && s1[25] != 98) {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB1 message has no ECMWF local ensemble perturbationNumber"
                            .to_string(),
                    });
                }
                match s1[40] {
                    1 | 2 | 14 | 17 | 18 | 26 | 30 | 32 | 36 if s1.len() >= 50 => {
                        s1[49] = u8::try_from(*num).map_err(|_| FilterError::InvalidConfig {
                            msg: format!("number value {num} out of u8 range 0..=255"),
                        })?;
                    }
                    12 | 15 | 16 | 23 if s1.len() >= 51 => {
                        let num_u16 =
                            u16::try_from(*num).map_err(|_| FilterError::InvalidConfig {
                                msg: format!("number value {num} out of u16 range"),
                            })?;
                        s1[49..51].copy_from_slice(&num_u16.to_be_bytes());
                    }
                    ldn => {
                        return Err(FilterError::Unsupported {
                            msg: format!(
                                "GRIB1 localDefinitionNumber={ldn} does not support set number"
                            ),
                        });
                    }
                }
            }
            MutationOp::SetTotalNumber(tot) | MutationOp::SetNumberOfForecastsInEnsemble(tot) => {
                if s1.len() <= 40 || (s1[4] != 98 && s1[25] != 98) {
                    return Err(FilterError::Unsupported {
                        msg: "GRIB1 message has no ECMWF local ensemble totalNumber".to_string(),
                    });
                }
                let tot_u16 = u16::try_from(*tot).map_err(|_| FilterError::InvalidConfig {
                    msg: format!("totalNumber value {tot} out of u16 range"),
                })?;
                match s1[40] {
                    1 | 2 | 14 | 18 | 26 | 30 | 32 | 36 if s1.len() >= 51 => {
                        s1[50] = u8::try_from(*tot).map_err(|_| FilterError::InvalidConfig {
                            msg: format!("totalNumber value {tot} out of u8 range 0..=255"),
                        })?;
                    }
                    12 | 16 if s1.len() >= 64 => {
                        s1[62..64].copy_from_slice(&tot_u16.to_be_bytes());
                    }
                    15 if s1.len() >= 57 => {
                        s1[55..57].copy_from_slice(&tot_u16.to_be_bytes());
                    }
                    23 if s1.len() >= 82 => {
                        s1[80..82].copy_from_slice(&tot_u16.to_be_bytes());
                    }
                    ldn => {
                        return Err(FilterError::Unsupported {
                            msg: format!(
                                "GRIB1 localDefinitionNumber={ldn} does not support set totalNumber"
                            ),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn build_grib1_encode_spec(
    s1: &[u8],
    s2: Option<&[u8]>,
    grid: &GridInfo,
) -> Result<Grib1EncodeSpec, FilterError> {
    if s1.len() < 28 {
        return Err(FilterError::InvalidConfig {
            msg: "GRIB1 Section 1 too short for re-encode".to_string(),
        });
    }
    let century = s1[24] as u16;
    let yoc = s1[12] as u16;
    let year = century.saturating_sub(1) * 100 + yoc;

    let level_type = s1[9];
    let is_split = matches!(
        level_type,
        101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141
    );
    let (level, level2) = if is_split {
        (s1[10] as u16, Some(s1[11]))
    } else {
        (u16_be(&s1[10..12]), None)
    };

    let grid_spec = match grid.grid_type.as_str() {
        "regular_ll" => GridSpec::RegularLl {
            ni: grid.ni.unwrap_or(1),
            nj: grid.nj.unwrap_or(1),
            lat_first: grid.lat_first.unwrap_or(0.0),
            lat_last: grid.lat_last.unwrap_or(0.0),
            lon_first: grid.lon_first.unwrap_or(0.0),
            lon_last: grid.lon_last.unwrap_or(0.0),
            di: grid.di,
            dj: grid.dj,
            i_scans_negatively: grid.i_scans_negatively,
            j_scans_positively: grid.j_scans_positively,
            j_points_are_consecutive: grid.j_points_are_consecutive,
            alternative_row_scanning: grid.alternative_row_scanning,
            uv_relative_to_grid: grid.uv_relative_to_grid != 0,
        },
        "regular_gg" => GridSpec::RegularGg {
            ni: grid.ni.unwrap_or(1),
            nj: grid.nj.unwrap_or(1),
            n: grid.n.unwrap_or(1),
            lat_first: grid.lat_first,
            lat_last: grid.lat_last,
            lon_first: grid.lon_first.unwrap_or(0.0),
            lon_last: grid.lon_last,
            di: grid.di,
            i_scans_negatively: grid.i_scans_negatively,
            j_scans_positively: grid.j_scans_positively,
            j_points_are_consecutive: grid.j_points_are_consecutive,
            alternative_row_scanning: grid.alternative_row_scanning,
            uv_relative_to_grid: grid.uv_relative_to_grid != 0,
        },
        "rotated_ll" => GridSpec::RotatedLl {
            ni: grid.ni.unwrap_or(1),
            nj: grid.nj.unwrap_or(1),
            lat_first: grid.lat_first.unwrap_or(0.0),
            lat_last: grid.lat_last.unwrap_or(0.0),
            lon_first: grid.lon_first.unwrap_or(0.0),
            lon_last: grid.lon_last.unwrap_or(0.0),
            di: grid.di,
            dj: grid.dj,
            lat_south_pole: grid.lat_south_pole.unwrap_or(-90.0),
            lon_south_pole: grid.lon_south_pole.unwrap_or(0.0),
            angle_of_rotation: grid.angle_of_rotation.unwrap_or(0.0),
            i_scans_negatively: grid.i_scans_negatively,
            j_scans_positively: grid.j_scans_positively,
            j_points_are_consecutive: grid.j_points_are_consecutive,
            alternative_row_scanning: grid.alternative_row_scanning,
            uv_relative_to_grid: grid.uv_relative_to_grid != 0,
        },
        other => {
            return Err(FilterError::Unsupported {
                msg: format!("GRIB1 repack unsupported gridType '{other}'"),
            });
        }
    };

    let pv = if let Some(s2_bytes) = s2 {
        read_grib1_pv_with_centre(s2_bytes, Some(s1[4] as u16))
    } else {
        Vec::new()
    };

    Ok(Grib1EncodeSpec {
        table2_version: s1[3],
        centre: s1[4],
        generating_process_identifier: s1[5],
        grid_definition: s1[6],
        indicator_of_parameter: s1[8],
        indicator_of_type_of_level: level_type,
        level,
        level2,
        year,
        month: s1[13],
        day: s1[14],
        hour: s1[15],
        minute: s1[16],
        unit_of_time_range: s1[17],
        p1: s1[18],
        p2: s1[19],
        time_range_indicator: s1[20],
        number_included_in_average: u16_be(&s1[21..23]),
        number_missing_from_averages: s1[23],
        sub_centre: s1[25],
        grid: grid_spec,
        pv,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust Header Inspector (`inspect_grib_headers`, for CLI `ls` / `dump`)
// ---------------------------------------------------------------------------

/// One flattened metadata record returned by [`inspect_grib_headers`].
#[derive(Debug, Clone)]
pub struct InspectRecord {
    pub msg_index: usize,
    pub sub_index: u32,
    pub msg_offset: u64,
    pub msg_len: u64,
    pub edition: u8,
    pub centre: String,
    pub data_date: i64,
    pub data_time: i64,
    pub validity_date: i64,
    pub validity_time: i64,
    pub param_id: i64,
    pub short_name: String,
    pub name: String,
    pub units: String,
    pub type_of_level: String,
    pub level: f64,
    pub step_type: String,
    pub step: String,
    pub start_step: Option<i64>,
    pub end_step: Option<i64>,
    pub data_type: String,
    pub grid_type: String,
    pub packing_type: String,
    pub bits_per_value: u8,
    pub number_of_points: usize,
    pub ni: Option<u32>,
    pub nj: Option<u32>,
    pub number: Option<i64>,
}

/// Options controlling [`inspect_grib_headers`].
#[derive(Debug, Clone, Default)]
pub struct InspectOptions {
    pub where_clauses: Vec<WhereClause>,
    pub limit: Option<usize>,
    pub prefer_local_concepts: bool,
    pub skip_corrupted: bool,
}

/// Output of [`inspect_grib_headers`].
#[derive(Debug, Clone)]
pub struct InspectReport {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub total_messages: usize,
    pub records: Vec<InspectRecord>,
    pub skipped_offsets: Vec<u64>,
}

/// Fast seek-based GRIB header inspector (zero mmap, zero Section 7 reads).
pub fn inspect_grib_headers(
    path: &Path,
    opts: &InspectOptions,
    reg: &Registry,
) -> Result<InspectReport, FilterError> {
    let file_bytes = fs::metadata(path).map_err(|e| io_err(path, e))?.len();
    let mut interner = KeyInterner::new();
    let (messages, skipped_offsets) = scan_file_filter_headers(
        path,
        0,
        reg,
        opts.prefer_local_concepts,
        opts.skip_corrupted,
        &mut interner,
    )?;

    let mut filter_expr: Option<Expr> = None;
    for clause in &opts.where_clauses {
        let e = lower_where_clause(clause)?;
        filter_expr = Some(match filter_expr {
            None => e,
            Some(prev) => Expr::And(Box::new(prev), Box::new(e)),
        });
    }

    let empty_transient = HashMap::new();
    let mut records = Vec::new();
    for m in &messages {
        if let Some(ref expr) = filter_expr {
            if !eval_expr(expr, &m.keys, m.msg_index, &interner, &empty_transient) {
                continue;
            }
        }
        let k = &m.keys;
        records.push(InspectRecord {
            msg_index: m.msg_index,
            sub_index: m.sub_index,
            msg_offset: m.msg_offset,
            msg_len: m.msg_len,
            edition: k.edition,
            centre: interner.resolve(k.centre).to_string(),
            data_date: k.data_date,
            data_time: k.data_time,
            validity_date: k.validity_date,
            validity_time: k.validity_time,
            param_id: k.param_id,
            short_name: interner.resolve(k.short_name).to_string(),
            name: interner.resolve(k.name).to_string(),
            units: interner.resolve(k.units).to_string(),
            type_of_level: interner.resolve(k.type_of_level).to_string(),
            level: k.level,
            step_type: interner.resolve(k.step_type).to_string(),
            step: interner.resolve(k.step_str).to_string(),
            start_step: k.start_step.as_i64(),
            end_step: k.end_step.as_i64(),
            data_type: interner.resolve(k.data_type).to_string(),
            grid_type: interner.resolve(k.grid_type).to_string(),
            packing_type: interner.resolve(k.packing_type).to_string(),
            bits_per_value: k.bits_per_value,
            number_of_points: k.number_of_points,
            ni: k.ni,
            nj: k.nj,
            number: k.number,
        });
        if opts.limit.is_some_and(|lim| records.len() >= lim) {
            break;
        }
    }

    Ok(InspectReport {
        path: path.to_path_buf(),
        file_bytes,
        total_messages: messages.len(),
        records,
        skipped_offsets,
    })
}

// ---------------------------------------------------------------------------
// Bounded-Memory Parallel Metadata & Value Comparator (`compare_grib_files`)
// ---------------------------------------------------------------------------

/// Options controlling [`compare_grib_files`].
#[derive(Debug, Clone)]
pub struct CompareConfig {
    pub atol: f64,
    pub rtol: f64,
    pub check_metadata: bool,
    pub check_values: bool,
    pub check_packing: bool,
    pub max_diff_messages: usize,
    pub workers: Option<usize>,
    pub prefer_local_concepts: bool,
}

impl Default for CompareConfig {
    fn default() -> Self {
        Self {
            atol: 1e-6,
            rtol: 1e-5,
            check_metadata: true,
            check_values: true,
            check_packing: false,
            max_diff_messages: 100,
            workers: None,
            prefer_local_concepts: false,
        }
    }
}

/// Per-message difference details reported by [`compare_grib_files`].
#[derive(Debug, Clone)]
pub struct MessageDiff {
    pub msg_index: usize,
    pub short_name: String,
    pub level: f64,
    pub data_date: i64,
    pub data_time: i64,
    pub metadata_diffs: Vec<String>,
    pub nan_mask_mismatches: usize,
    pub value_mismatches: usize,
    pub max_abs: f64,
    pub max_rel: f64,
    pub rmse: f64,
}

/// Aggregate comparison summary produced by [`compare_grib_files`].
#[derive(Debug, Clone)]
pub struct CompareReport {
    pub is_equal: bool,
    pub left_count: usize,
    pub right_count: usize,
    pub compared_count: usize,
    pub matched_count: usize,
    pub differing_count: usize,
    pub global_max_abs: f64,
    pub global_max_rel: f64,
    pub global_rmse: f64,
    pub nan_mask_mismatches: usize,
    pub differing_messages: Vec<MessageDiff>,
}

struct SingleMsgCmp {
    diff: Option<MessageDiff>,
    max_abs: f64,
    max_rel: f64,
    sum_sq_err: f64,
    finite_count: usize,
    nan_mismatches: usize,
}

/// Parallel, bounded-memory metadata and data-value comparator for two GRIB1/GRIB2 files.
pub fn compare_grib_files(
    left: &Path,
    right: &Path,
    config: &CompareConfig,
    reg: &Registry,
) -> Result<CompareReport, FilterError> {
    compare_grib_files_with_progress(left, right, config, reg, None)
}

/// Parallel, bounded-memory metadata and data-value comparator with optional per-message progress reporting.
pub fn compare_grib_files_with_progress(
    left: &Path,
    right: &Path,
    config: &CompareConfig,
    reg: &Registry,
    progress: Option<ProgressTarget<'_>>,
) -> Result<CompareReport, FilterError> {
    let n_workers = effective_workers(config.workers);
    let pool = crate::parallel::ParallelPool::new(n_workers, |msg| FilterError::InvalidConfig {
        msg: format!("failed to build Rayon compare pool: {msg}"),
    })?;

    let (l_res, r_res) = pool.install(|| {
        crate::parallel::par_join(
            || {
                let mut int = KeyInterner::new();
                let (m, _) = scan_file_filter_headers(
                    left,
                    0,
                    reg,
                    config.prefer_local_concepts,
                    false,
                    &mut int,
                )?;
                Ok::<_, FilterError>((m, int))
            },
            || {
                let mut int = KeyInterner::new();
                let (m, _) = scan_file_filter_headers(
                    right,
                    1,
                    reg,
                    config.prefer_local_concepts,
                    false,
                    &mut int,
                )?;
                Ok::<_, FilterError>((m, int))
            },
        )
    });
    let (l_msgs, l_interner) = l_res?;
    let (r_msgs, r_interner) = r_res?;

    let left_count = l_msgs.len();
    let right_count = r_msgs.len();
    let compared_count = left_count.min(right_count);

    let mut progress_drv = ProgressDriver::new(progress, "none", Some(compared_count));
    let mut done_msgs = 0usize;
    let mut done_bytes = 0u64;

    let l_file = FilterSrc::open(left)?;
    let r_file = FilterSrc::open(right)?;

    let mut global_max_abs = 0.0_f64;
    let mut global_max_rel = 0.0_f64;
    let mut total_sum_sq_err = 0.0_f64;
    let mut total_finite = 0usize;
    let mut total_nan_mismatches = 0usize;
    let mut differing_count = 0usize;
    let mut matched_count = 0usize;
    let mut differing_messages = Vec::new();

    let cmp_wavefront = crate::planner::effective_write_wavefront_bytes(0);
    let mut start = 0usize;
    while start < compared_count {
        let mut end = start;
        let mut budget = 0usize;
        while end < compared_count {
            let lm = &l_msgs[end];
            let rm = &r_msgs[end];
            let est = (lm.msg_len as usize)
                .saturating_add(rm.msg_len as usize)
                .saturating_add(lm.keys.number_of_points.saturating_mul(16))
                .max(4096);
            if end > start && budget.saturating_add(est) > cmp_wavefront {
                break;
            }
            budget = budget.saturating_add(est);
            end += 1;
        }

        let results: Vec<SingleMsgCmp> = pool.install(|| {
            crate::parallel::par_try_collect(end - start, 1, |offset| {
                let idx = start + offset;
                compare_single_message(
                    idx,
                    &l_file,
                    &r_file,
                    left,
                    right,
                    &l_msgs[idx],
                    &r_msgs[idx],
                    &l_interner,
                    &r_interner,
                    config,
                    reg,
                )
            })
        })?;

        for (offset, item) in results.into_iter().enumerate() {
            let idx = start + offset;
            global_max_abs = global_max_abs.max(item.max_abs);
            global_max_rel = global_max_rel.max(item.max_rel);
            total_sum_sq_err += item.sum_sq_err;
            total_finite += item.finite_count;
            total_nan_mismatches += item.nan_mismatches;
            if let Some(diff) = item.diff {
                differing_count += 1;
                if config.max_diff_messages == 0
                    || differing_messages.len() < config.max_diff_messages
                {
                    differing_messages.push(diff);
                }
            } else {
                matched_count += 1;
            }
            done_msgs += 1;
            done_bytes = done_bytes
                .saturating_add(l_msgs[idx].msg_len)
                .saturating_add(r_msgs[idx].msg_len);
            if progress_drv.is_active() {
                progress_drv.update(done_msgs, done_bytes, done_bytes)?;
            }
        }
        start = end;
    }

    progress_drv.finish(done_msgs, done_bytes, done_bytes)?;

    let global_rmse = if total_finite > 0 {
        (total_sum_sq_err / total_finite as f64).sqrt()
    } else {
        0.0
    };
    let is_equal = left_count == right_count && differing_count == 0;

    Ok(CompareReport {
        is_equal,
        left_count,
        right_count,
        compared_count,
        matched_count,
        differing_count,
        global_max_abs,
        global_max_rel,
        global_rmse,
        nan_mask_mismatches: total_nan_mismatches,
        differing_messages,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "compares one paired message using both source files, paths, scanned metadata, key interners, and comparison config"
)]
fn compare_single_message(
    msg_index: usize,
    l_file: &FilterSrc,
    r_file: &FilterSrc,
    left_path: &Path,
    right_path: &Path,
    lm: &ScannedMessage,
    rm: &ScannedMessage,
    l_int: &KeyInterner,
    r_int: &KeyInterner,
    config: &CompareConfig,
    reg: &Registry,
) -> Result<SingleMsgCmp, FilterError> {
    let lk = &lm.keys;
    let rk = &rm.keys;
    let mut meta_diffs = Vec::new();

    if config.check_metadata {
        if lk.edition != rk.edition {
            meta_diffs.push(format!("edition: {} != {}", lk.edition, rk.edition));
        }
        let l_sn = l_int.resolve(lk.short_name);
        let r_sn = r_int.resolve(rk.short_name);
        if l_sn != r_sn {
            meta_diffs.push(format!("shortName: {l_sn} != {r_sn}"));
        }
        if lk.param_id != rk.param_id {
            meta_diffs.push(format!("paramId: {} != {}", lk.param_id, rk.param_id));
        }
        let l_tol = l_int.resolve(lk.type_of_level);
        let r_tol = r_int.resolve(rk.type_of_level);
        if l_tol != r_tol {
            meta_diffs.push(format!("typeOfLevel: {l_tol} != {r_tol}"));
        }
        if (lk.level - rk.level).abs() > 1e-9 {
            meta_diffs.push(format!("level: {} != {}", lk.level, rk.level));
        }
        if lk.data_date != rk.data_date {
            meta_diffs.push(format!("dataDate: {} != {}", lk.data_date, rk.data_date));
        }
        if lk.data_time != rk.data_time {
            meta_diffs.push(format!("dataTime: {} != {}", lk.data_time, rk.data_time));
        }
        if lk.validity_date != rk.validity_date {
            meta_diffs.push(format!(
                "validityDate: {} != {}",
                lk.validity_date, rk.validity_date
            ));
        }
        if lk.validity_time != rk.validity_time {
            meta_diffs.push(format!(
                "validityTime: {} != {}",
                lk.validity_time, rk.validity_time
            ));
        }
        let l_gt = l_int.resolve(lk.grid_type);
        let r_gt = r_int.resolve(rk.grid_type);
        if l_gt != r_gt {
            meta_diffs.push(format!("gridType: {l_gt} != {r_gt}"));
        }
        if lk.number_of_points != rk.number_of_points {
            meta_diffs.push(format!(
                "numberOfPoints: {} != {}",
                lk.number_of_points, rk.number_of_points
            ));
        }
        if lk.number != rk.number {
            meta_diffs.push(format!("number: {:?} != {:?}", lk.number, rk.number));
        }
    }

    if config.check_packing {
        let l_pt = l_int.resolve(lk.packing_type);
        let r_pt = r_int.resolve(rk.packing_type);
        if l_pt != r_pt {
            meta_diffs.push(format!("packingType: {l_pt} != {r_pt}"));
        }
        if lk.bits_per_value != rk.bits_per_value {
            meta_diffs.push(format!(
                "bitsPerValue: {} != {}",
                lk.bits_per_value, rk.bits_per_value
            ));
        }
    }

    let mut nan_mask_mismatches = 0usize;
    let mut value_mismatches = 0usize;
    let mut max_abs = 0.0_f64;
    let mut max_rel = 0.0_f64;
    let mut sum_sq_err = 0.0_f64;
    let mut finite_count = 0usize;

    if config.check_values && lk.number_of_points == rk.number_of_points {
        let mut l_raw = vec![0u8; lm.msg_len as usize];
        l_file
            .read_exact_at(&mut l_raw, lm.msg_offset)
            .map_err(|e| io_err(left_path, e))?;
        let mut r_raw = vec![0u8; rm.msg_len as usize];
        r_file
            .read_exact_at(&mut r_raw, rm.msg_offset)
            .map_err(|e| io_err(right_path, e))?;

        let l_subs = scan_bytes(&l_raw);
        let r_subs = scan_bytes(&r_raw);
        let l_sub = &l_subs[lm.sub_index as usize];
        let r_sub = &r_subs[rm.sub_index as usize];

        let l_meta =
            extract_submessage_meta(&l_raw, l_sub, reg, config.prefer_local_concepts, false);
        let r_meta =
            extract_submessage_meta(&r_raw, r_sub, reg, config.prefer_local_concepts, false);

        let l_npts = decoded_value_count(&l_raw, l_sub, &l_meta.grid);
        let r_npts = decoded_value_count(&r_raw, r_sub, &r_meta.grid);
        let mut l_vals = vec![0.0_f64; l_npts];
        let mut r_vals = vec![0.0_f64; r_npts];
        let mut l_os = OutputSlice::F64(&mut l_vals);
        let mut r_os = OutputSlice::F64(&mut r_vals);
        decode_submessage(
            &l_raw,
            l_sub,
            &l_meta.grid,
            DecodeOptions::default(),
            &mut l_os,
        )?;
        decode_submessage(
            &r_raw,
            r_sub,
            &r_meta.grid,
            DecodeOptions::default(),
            &mut r_os,
        )?;

        if l_npts != r_npts {
            value_mismatches = l_npts.max(r_npts);
        } else {
            for (&a, &b) in l_vals.iter().zip(r_vals.iter()) {
                match (a.is_nan(), b.is_nan()) {
                    (true, true) => {}
                    (true, false) | (false, true) => {
                        nan_mask_mismatches += 1;
                    }
                    (false, false) => {
                        if a.is_infinite() || b.is_infinite() {
                            if a != b {
                                value_mismatches += 1;
                                max_abs = f64::INFINITY;
                                max_rel = f64::INFINITY;
                            }
                        } else {
                            let diff = (a - b).abs();
                            let scale = a.abs().max(b.abs());
                            let rel = if scale > 0.0 { diff / scale } else { 0.0 };
                            if diff > max_abs {
                                max_abs = diff;
                            }
                            if rel > max_rel {
                                max_rel = rel;
                            }
                            sum_sq_err += diff * diff;
                            finite_count += 1;
                            if diff > config.atol + config.rtol * scale {
                                value_mismatches += 1;
                            }
                        }
                    }
                }
            }
        }
    } else if config.check_values && lk.number_of_points != rk.number_of_points {
        value_mismatches = lk.number_of_points.max(rk.number_of_points);
    }

    let rmse = if finite_count > 0 {
        (sum_sq_err / finite_count as f64).sqrt()
    } else {
        0.0
    };

    let has_diff = !meta_diffs.is_empty() || nan_mask_mismatches > 0 || value_mismatches > 0;
    let diff = if has_diff {
        Some(MessageDiff {
            msg_index,
            short_name: l_int.resolve(lk.short_name).to_string(),
            level: lk.level,
            data_date: lk.data_date,
            data_time: lk.data_time,
            metadata_diffs: meta_diffs,
            nan_mask_mismatches,
            value_mismatches,
            max_abs,
            max_rel,
            rmse,
        })
    } else {
        None
    };

    Ok(SingleMsgCmp {
        diff,
        max_abs,
        max_rel,
        sum_sq_err,
        finite_count,
        nan_mismatches: nan_mask_mismatches,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{encode_grib1_message, encode_grib2_message, Grib2EncodeSpec};
    use crate::header::GribFile;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "gribx_filter_test_{}_{}_{}",
                tag,
                std::process::id(),
                seq
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            crate::test_support::remove_dir_recursive(&self.path);
        }
    }

    fn rule_path_str(p: &Path) -> String {
        p.to_string_lossy().replace('\\', "/")
    }

    fn make_test_grib2_msg(
        cat: u8,
        num: u8,
        date: i64,
        hour: u8,
        level_hpa: u32,
        step_h: i64,
        vals: &[f64],
        packing: PackingSpec,
    ) -> Vec<u8> {
        let mut spec = Grib2EncodeSpec::default();
        spec.discipline = 0;
        spec.centre = 98;
        spec.year = (date / 10000) as u16;
        spec.month = ((date / 100) % 100) as u8;
        spec.day = (date % 100) as u8;
        spec.hour = hour;
        spec.minute = 0;
        spec.second = 0;
        spec.parameter_category = cat;
        spec.parameter_number = num;
        spec.forecast_time = step_h;
        spec.type_of_first_fixed_surface = 100;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some(level_hpa * 100);
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
            lat_first: 30.0,
            lat_last: 10.0,
            lon_first: 100.0,
            lon_last: 130.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        assert_eq!(vals.len(), 12);
        encode_grib2_message(vals, &spec, packing).expect("encode_grib2_message")
    }

    fn make_test_grib1_msg(
        param: u8,
        date: i64,
        hour: u8,
        level_hpa: u16,
        vals: &[f64],
        bpv: u8,
    ) -> Vec<u8> {
        let mut spec = Grib1EncodeSpec::default();
        spec.table2_version = 128;
        spec.centre = 98;
        spec.indicator_of_parameter = param;
        spec.indicator_of_type_of_level = 100;
        spec.level = level_hpa;
        spec.year = (date / 10000) as u16;
        spec.month = ((date / 100) % 100) as u8;
        spec.day = (date % 100) as u8;
        spec.hour = hour;
        spec.minute = 0;
        spec.grid = GridSpec::RegularLl {
            ni: 4,
            nj: 3,
            lat_first: 30.0,
            lat_last: 10.0,
            lon_first: 100.0,
            lon_last: 130.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        encode_grib1_message(InputValues::F64(vals), &spec, bpv, 0).expect("encode_grib1_message")
    }

    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64) * 8;
        let mut padded = data.to_vec();
        padded.push(0x80);
        while (padded.len() % 64) != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in padded.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, slot) in w[..16].iter_mut().enumerate() {
                *slot = u32::from_be_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let temp1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let temp2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(temp1);
                d = c;
                c = b;
                b = a;
                a = temp1.wrapping_add(temp2);
            }
            let add = [a, b, c, d, e, f, g, hh];
            for (dst, src) in h.iter_mut().zip(add.iter()) {
                *dst = dst.wrapping_add(*src);
            }
        }
        let mut hex = String::with_capacity(64);
        for word in h {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{word:08x}");
        }
        hex
    }

    fn optional_eccodes_grib_filter(
        input: &Path,
        rules: &str,
        work_dir: &Path,
    ) -> Option<Vec<(String, String)>> {
        let rules_path = work_dir.join("eccodes_rules.filt");
        fs::write(&rules_path, rules).ok()?;
        let out = Command::new("grib_filter")
            .arg(&rules_path)
            .arg(input)
            .current_dir(work_dir)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let mut hashes = Vec::new();
        for entry in fs::read_dir(work_dir).ok()? {
            let p = entry.ok()?.path();
            let name = p.file_name()?.to_str()?.to_string();
            if name.ends_with(".grib2") && p != input {
                let bytes = fs::read(&p).ok()?;
                hashes.push((name, sha256_hex(&bytes)));
            }
        }
        hashes.sort();
        Some(hashes)
    }

    #[test]
    fn rule_parser_ast_and_expressions() {
        let rules = r#"
            # Split temperature at 500 hPa
            if (shortName is "t" && (level <= 500 || level == 850) && !(centre != "ecmf")) {
                print "[shortName] [level] [dataDate] [dataTime]";
                set dataDate = 20250101;
                write "out_[shortName]_[dataDate]_[dataTime:04d].grib2";
            } else if (paramId >= 130 && step != "0-6") {
                append "extra.grib2";
            } else {
                skip;
            }
        "#;
        let ast = parse_filter_rules(rules).expect("parse_filter_rules");
        assert_eq!(ast.len(), 1);
        match &ast[0] {
            Stmt::If {
                branches,
                else_branch,
            } => {
                assert_eq!(branches.len(), 2);
                assert_eq!(branches[0].1.len(), 3);
                assert_eq!(branches[1].1.len(), 1);
                assert_eq!(else_branch.as_ref().unwrap().len(), 1);
                assert!(matches!(else_branch.as_ref().unwrap()[0], Stmt::Skip));
            }
            _ => panic!("expected Stmt::If"),
        }
    }

    #[test]
    fn o1_switch_compiler_24h_and_365d() {
        let reg = Registry::global();
        let mut interner = KeyInterner::new();

        // 24-hour consecutive `if` chain (no `else`)
        let mut rules_24h = String::new();
        for h in 0..24 {
            rules_24h.push_str(&format!(
                "if (dataTime == {:04}) {{ write \"h_{:02}.grib2\"; }}\n",
                h * 100,
                h
            ));
        }
        let ast_24h = parse_filter_rules(&rules_24h).unwrap();
        let comp_24h = compile_filter_rules(&ast_24h, &mut interner, reg).unwrap();
        assert_eq!(comp_24h.switch_count, 1);
        assert_eq!(comp_24h.switch_arm_count, 24);
        assert_eq!(comp_24h.stmts.len(), 1);
        assert!(matches!(comp_24h.stmts[0], CompiledStmt::Switch { .. }));
        assert!(!comp_24h.has_mutations);

        // 365-day `if / else if / else` multi-key chain
        let mut rules_365d = String::new();
        for d in 0..365 {
            let kw = if d == 0 { "if" } else { "else if" };
            let date = 20240001 + d;
            rules_365d.push_str(&format!(
                "{kw} (dataDate == {date} && shortName == \"t\") {{ write \"day_{d}.grib2\"; }}\n"
            ));
        }
        rules_365d.push_str("else { skip; }\n");
        let ast_365d = parse_filter_rules(&rules_365d).unwrap();
        let comp_365d = compile_filter_rules(&ast_365d, &mut interner, reg).unwrap();
        assert_eq!(comp_365d.switch_count, 1);
        assert_eq!(comp_365d.switch_arm_count, 365);
        assert_eq!(comp_365d.stmts.len(), 1);
        match &comp_365d.stmts[0] {
            CompiledStmt::Switch {
                keys,
                table,
                else_branch,
                ..
            } => {
                assert_eq!(keys.len(), 2);
                assert_eq!(table.len(), 365);
                assert!(else_branch.is_some());
            }
            _ => panic!("expected Switch"),
        }
    }

    #[test]
    fn seek_scanner_reads_headers_only_grib1_and_grib2() {
        let dir = TempDir::new("seek_scan");
        let path = dir.path.join("mixed.grib");
        let reg = Registry::global();

        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let m1 = make_test_grib2_msg(
            0,
            0,
            20240315,
            6,
            500,
            3,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m2 = make_test_grib1_msg(130, 20240315, 12, 850, &vals, 12);

        let mut raw = Vec::new();
        raw.extend_from_slice(&m1);
        raw.extend_from_slice(&[0xaa; 17]); // inter-message padding to test magic seek
        raw.extend_from_slice(&m2);
        fs::write(&path, &raw).unwrap();

        let mut interner = KeyInterner::new();
        let (scanned, skipped) =
            scan_file_filter_headers(&path, 0, reg, false, false, &mut interner).unwrap();
        assert!(skipped.is_empty());
        assert_eq!(scanned.len(), 2);

        assert_eq!(scanned[0].keys.edition, 2);
        assert_eq!(scanned[0].msg_offset, 0);
        assert_eq!(scanned[0].msg_len, m1.len() as u64);
        assert_eq!(interner.resolve(scanned[0].keys.short_name), "t");
        assert_eq!(scanned[0].keys.data_date, 20240315);
        assert_eq!(scanned[0].keys.data_time, 600);
        assert_eq!(scanned[0].keys.level, 500.0);
        assert_eq!(scanned[0].keys.end_step, StepKey::Int(3));

        assert_eq!(scanned[1].keys.edition, 1);
        assert_eq!(scanned[1].msg_offset, (m1.len() + 17) as u64);
        assert_eq!(scanned[1].msg_len, m2.len() as u64);
        assert_eq!(interner.resolve(scanned[1].keys.short_name), "t");
        assert_eq!(scanned[1].keys.data_time, 1200);
        assert_eq!(scanned[1].keys.level, 850.0);
        assert_eq!(scanned[1].keys.bits_per_value, 12);
    }

    #[test]
    fn passthrough_split_and_optional_eccodes_sha256() {
        let dir = TempDir::new("passthrough");
        let reg = Registry::global();
        let input_path = dir.path.join("input.grib2");

        let mut messages = Vec::new();
        let mut all_bytes = Vec::new();
        for &(hour, cat, num, lvl) in &[
            (0u8, 0u8, 0u8, 500u32),
            (6u8, 0u8, 0u8, 500u32),
            (12u8, 0u8, 0u8, 850u32),
            (6u8, 2u8, 2u8, 500u32),
        ] {
            let vals: Vec<f64> = (0..12)
                .map(|i| 240.0 + (hour as f64) + (i as f64) * 0.5)
                .collect();
            let msg = make_test_grib2_msg(
                cat,
                num,
                20240601,
                hour,
                lvl,
                0,
                &vals,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            );
            all_bytes.extend_from_slice(&msg);
            messages.push((hour, msg));
        }
        fs::write(&input_path, &all_bytes).unwrap();

        let out_dir = dir.path.join("split_rust");
        fs::create_dir_all(&out_dir).unwrap();
        let rules = format!(
            "if (dataTime == 0000) {{ write \"{}/h00.grib2\"; }}\n\
             if (dataTime == 0600) {{ write \"{}/h06.grib2\"; }}\n\
             if (dataTime == 1200) {{ write \"{}/h12.grib2\"; }}\n",
            rule_path_str(&out_dir),
            rule_path_str(&out_dir),
            rule_path_str(&out_dir)
        );
        let cfg = FilterConfig {
            atomic: true,
            workers: Some(2),
            ..Default::default()
        };
        let report = filter_grib_file(&input_path, Some(&rules), &cfg, reg).unwrap();
        assert_eq!(report.total_messages, 4);
        assert_eq!(report.matched_messages, 4);
        assert_eq!(report.written_messages, 4);
        assert!(report.used_passthrough);
        assert!(report.used_switch_fast_path);

        // Verify byte-for-byte SHA256 against constructed source spans
        let h00_bytes = fs::read(out_dir.join("h00.grib2")).unwrap();
        let h06_bytes = fs::read(out_dir.join("h06.grib2")).unwrap();
        let h12_bytes = fs::read(out_dir.join("h12.grib2")).unwrap();
        assert_eq!(sha256_hex(&h00_bytes), sha256_hex(&messages[0].1));
        let mut expected_06 = Vec::new();
        expected_06.extend_from_slice(&messages[1].1);
        expected_06.extend_from_slice(&messages[3].1);
        assert_eq!(sha256_hex(&h06_bytes), sha256_hex(&expected_06));
        assert_eq!(sha256_hex(&h12_bytes), sha256_hex(&messages[2].1));

        // Verify no `.tmp.` files left behind after atomic rename
        for entry in fs::read_dir(&out_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "unexpected temp file {name}");
        }

        // Optional ecCodes `grib_filter` SHA256 cross-check (cleanly skipped if absent)
        let ec_dir = dir.path.join("split_eccodes");
        fs::create_dir_all(&ec_dir).unwrap();
        let ec_rules = "if (dataTime == 0) { write \"h00.grib2\"; }\n\
                        if (dataTime == 600) { write \"h06.grib2\"; }\n\
                        if (dataTime == 1200) { write \"h12.grib2\"; }\n";
        if let Some(ec_hashes) = optional_eccodes_grib_filter(&input_path, ec_rules, &ec_dir) {
            let rust_hashes = vec![
                ("h00.grib2".to_string(), sha256_hex(&h00_bytes)),
                ("h06.grib2".to_string(), sha256_hex(&h06_bytes)),
                ("h12.grib2".to_string(), sha256_hex(&h12_bytes)),
            ];
            assert_eq!(rust_hashes, ec_hashes);
        }

        // Also test template write + append mode
        let tpl_path = dir.path.join("by_var_[shortName].grib2");
        let tpl_cfg = FilterConfig {
            where_clauses: vec![WhereClause::eq("level", 500)],
            output_template: Some(tpl_path.display().to_string()),
            atomic: true,
            ..Default::default()
        };
        let r2 = filter_grib_file(&input_path, None, &tpl_cfg, reg).unwrap();
        assert_eq!(r2.matched_messages, 3);
        let t_file = dir.path.join("by_var_t.grib2");
        assert_eq!(GribFile::open(&t_file).unwrap().submessages().len(), 2);

        // Append once more
        let app_cfg = FilterConfig {
            where_clauses: vec![
                WhereClause::eq("level", 500),
                WhereClause::eq("shortName", "t"),
            ],
            output_template: Some(tpl_path.display().to_string()),
            append: true,
            ..Default::default()
        };
        filter_grib_file(&input_path, None, &app_cfg, reg).unwrap();
        assert_eq!(GribFile::open(&t_file).unwrap().submessages().len(), 4);
    }

    #[test]
    fn mutating_filter_set_and_ccsds_repack() {
        let dir = TempDir::new("repack_ccsds");
        let reg = Registry::global();
        let src_path = dir.path.join("simple.grib2");
        let repacked_path = dir.path.join("ccsds.grib2");
        let filtered_path = dir.path.join("mutated.grib2");

        let vals1: Vec<f64> = (0..12).map(|i| 260.0 + i as f64 * 0.25).collect();
        let vals2: Vec<f64> = (0..12).map(|i| 280.0 + i as f64 * 0.125).collect();
        let mut raw = Vec::new();
        raw.extend_from_slice(&make_test_grib2_msg(
            0,
            0,
            20240101,
            0,
            500,
            0,
            &vals1,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        ));
        raw.extend_from_slice(&make_test_grib2_msg(
            0,
            0,
            20240101,
            6,
            500,
            0,
            &vals2,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        ));
        fs::write(&src_path, &raw).unwrap();

        // 1. Repack via `repack_grib_file`
        let r_cfg = RepackConfig {
            packing: "grid_ccsds".to_string(),
            bits_per_value: Some(16),
            decimal_scale_factor: Some(0),
            atomic: true,
            workers: Some(2),
            wavefront_bytes: 1024, // force multiple bounded wavefronts
            ..Default::default()
        };
        let r_rep = repack_grib_file(&src_path, &repacked_path, &r_cfg, reg).unwrap();
        assert_eq!(r_rep.written_messages, 2);

        let cmp = compare_grib_files(
            &src_path,
            &repacked_path,
            &CompareConfig {
                atol: 1e-2,
                rtol: 1e-4,
                check_packing: false,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert!(cmp.is_equal, "repack diff: {:?}", cmp.differing_messages);

        let insp = inspect_grib_headers(&repacked_path, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records.len(), 2);
        assert_eq!(insp.records[0].packing_type, "grid_ccsds");
        assert_eq!(insp.records[1].packing_type, "grid_ccsds");

        // 2. Mutating `grib_filter` rule (`set` + `packingType = "grid_ccsds"`)
        let rules = format!(
            "set dataDate = 20250202;\n\
             set packingType = \"grid_ccsds\";\n\
             set bitsPerValue = 16;\n\
             write \"{}\";\n",
            rule_path_str(&filtered_path)
        );
        let f_rep =
            filter_grib_file(&src_path, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert!(!f_rep.used_passthrough);
        assert_eq!(f_rep.written_messages, 2);

        let insp2 = inspect_grib_headers(&filtered_path, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp2.records[0].data_date, 20250202);
        assert_eq!(insp2.records[0].packing_type, "grid_ccsds");
        assert_eq!(insp2.records[1].data_date, 20250202);
    }

    #[test]
    fn compare_grib_files_exact_and_mismatch() {
        let dir = TempDir::new("compare");
        let reg = Registry::global();
        let a_path = dir.path.join("a.grib2");
        let b_path = dir.path.join("b.grib2");
        let c_path = dir.path.join("c.grib2");

        let mut vals_a = vec![
            250.0,
            251.0,
            252.0,
            f64::NAN,
            254.0,
            255.0,
            256.0,
            257.0,
            258.0,
            259.0,
            260.0,
            261.0,
        ];
        let mut vals_b = vals_a.clone();
        vals_b[0] = 250.5; // value mismatch
        vals_b[3] = 253.0; // NaN mask mismatch
        vals_b[4] = f64::NAN; // NaN mask mismatch

        let msg_a = make_test_grib2_msg(
            0,
            0,
            20240101,
            0,
            500,
            0,
            &vals_a,
            PackingSpec::Ieee { precision: 2 },
        );
        let msg_b = make_test_grib2_msg(
            0,
            0,
            20240101,
            0,
            850, // metadata mismatch too
            0,
            &vals_b,
            PackingSpec::Ieee { precision: 2 },
        );
        fs::write(&a_path, &msg_a).unwrap();
        fs::write(&b_path, &msg_a).unwrap();
        fs::write(&c_path, &msg_b).unwrap();
        vals_a[0] = 250.0;

        let exact = compare_grib_files(&a_path, &b_path, &CompareConfig::default(), reg).unwrap();
        assert!(exact.is_equal);
        assert_eq!(exact.matched_count, 1);
        assert_eq!(exact.differing_count, 0);
        assert_eq!(exact.global_max_abs, 0.0);
        assert_eq!(exact.global_rmse, 0.0);
        assert_eq!(exact.nan_mask_mismatches, 0);

        let mismatch =
            compare_grib_files(&a_path, &c_path, &CompareConfig::default(), reg).unwrap();
        assert!(!mismatch.is_equal);
        assert_eq!(mismatch.differing_count, 1);
        assert_eq!(mismatch.nan_mask_mismatches, 2);
        assert!((mismatch.global_max_abs - 0.5).abs() < 1e-12);
        assert!(mismatch.global_rmse > 0.0);
        assert_eq!(mismatch.differing_messages.len(), 1);
        assert!(!mismatch.differing_messages[0].metadata_diffs.is_empty());
    }

    #[test]
    fn inspect_ls_where_and_limit() {
        let dir = TempDir::new("inspect");
        let reg = Registry::global();
        let path = dir.path.join("multi.grib2");
        let vals: Vec<f64> = (0..12).map(|i| 270.0 + i as f64).collect();
        let mut raw = Vec::new();
        for lvl in [1000, 850, 500, 200] {
            raw.extend_from_slice(&make_test_grib2_msg(
                0,
                0,
                20240701,
                12,
                lvl,
                6,
                &vals,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            ));
        }
        fs::write(&path, &raw).unwrap();

        let opts = InspectOptions {
            where_clauses: vec![WhereClause::le("level", 850)],
            limit: Some(2),
            ..Default::default()
        };
        let rep = inspect_grib_headers(&path, &opts, reg).unwrap();
        assert_eq!(rep.total_messages, 4);
        assert_eq!(rep.records.len(), 2);
        assert_eq!(rep.records[0].level, 850.0);
        assert_eq!(rep.records[1].level, 500.0);
        assert_eq!(rep.records[0].short_name, "t");
        assert_eq!(rep.records[0].end_step, Some(6));
    }

    #[test]
    fn grib1_repack_and_set_date() {
        let dir = TempDir::new("grib1_repack");
        let reg = Registry::global();
        let src = dir.path.join("in.grib1");
        let dst = dir.path.join("out.grib1");

        let vals: Vec<f64> = (0..12).map(|i| 280.0 + i as f64 * 0.5).collect();
        let raw = make_test_grib1_msg(130, 20240501, 0, 500, &vals, 16);
        fs::write(&src, &raw).unwrap();

        let rules = format!(
            "set dataDate = 20240502;\n\
             set bitsPerValue = 12;\n\
             write \"{}\";\n",
            rule_path_str(&dst)
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.written_messages, 1);

        let insp = inspect_grib_headers(&dst, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records.len(), 1);
        assert_eq!(insp.records[0].edition, 1);
        assert_eq!(insp.records[0].data_date, 20240502);
        assert_eq!(insp.records[0].bits_per_value, 12);

        let cmp = compare_grib_files(
            &src,
            &dst,
            &CompareConfig {
                atol: 1e-2,
                rtol: 1e-3,
                check_metadata: false,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert!(cmp.is_equal);
    }

    #[test]
    fn skip_print_and_multi_file_filter() {
        let dir = TempDir::new("multi_file");
        let reg = Registry::global();
        let f1 = dir.path.join("in1.grib2");
        let f2 = dir.path.join("in2.grib2");
        let out = dir.path.join("merged.grib2");

        let vals: Vec<f64> = (0..12).map(|i| 250.0 + i as f64).collect();
        let m1 = make_test_grib2_msg(
            0,
            0,
            20240101,
            0,
            500,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m2 = make_test_grib2_msg(
            0,
            0,
            20240101,
            6,
            850,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m3 = make_test_grib2_msg(
            2,
            2,
            20240102,
            12,
            500,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let mut raw1 = Vec::new();
        raw1.extend_from_slice(&m1);
        raw1.extend_from_slice(&m2);
        fs::write(&f1, &raw1).unwrap();
        fs::write(&f2, &m3).unwrap();

        let rules = format!(
            "if (level == 850) {{ skip; }}\n\
             print \"[shortName]@[level]\";\n\
             write \"{}\";\n",
            rule_path_str(&out)
        );
        let rep =
            filter_grib_files(&[f1, f2], Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.total_messages, 3);
        assert_eq!(rep.skipped_messages, 1);
        assert_eq!(rep.written_messages, 2);
        assert_eq!(rep.printed, vec!["t@500", "u@500"]);
        assert!(rep.used_passthrough);

        let mut expected = Vec::new();
        expected.extend_from_slice(&m1);
        expected.extend_from_slice(&m3);
        assert_eq!(sha256_hex(&fs::read(&out).unwrap()), sha256_hex(&expected));
    }

    #[test]
    fn multifield_grib2_filter_and_repack() {
        let dir = TempDir::new("multifield");
        let reg = Registry::global();
        let src = dir.path.join("bundled.grib2");
        let extracted = dir.path.join("only_850.grib2");
        let repacked = dir.path.join("repacked_ccsds.grib2");

        let bundled = make_bundled_500_850_grib2();
        fs::write(&src, &bundled).unwrap();

        let insp = inspect_grib_headers(&src, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records.len(), 2);
        assert_eq!(insp.records[0].sub_index, 0);
        assert_eq!(insp.records[1].sub_index, 1);

        let cfg = FilterConfig {
            where_clauses: vec![WhereClause::eq("level", 850)],
            output_template: Some(extracted.display().to_string()),
            ..Default::default()
        };
        let f_rep = filter_grib_file(&src, None, &cfg, reg).unwrap();
        assert_eq!(f_rep.written_messages, 1);

        let r_cfg = RepackConfig {
            packing: "grid_ccsds".to_string(),
            bits_per_value: Some(16),
            ..Default::default()
        };
        let r_rep = repack_grib_file(&src, &repacked, &r_cfg, reg).unwrap();
        assert_eq!(r_rep.written_messages, 2);

        let cmp = compare_grib_files(
            &src,
            &repacked,
            &CompareConfig {
                atol: 1e-2,
                rtol: 1e-4,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert!(cmp.is_equal);
    }

    #[test]
    fn o1_switch_runtime_execution_24h() {
        let dir = TempDir::new("switch_24h");
        let reg = Registry::global();
        let src = dir.path.join("day_24h.grib2");
        let out_dir = dir.path.join("hours");
        fs::create_dir_all(&out_dir).unwrap();

        let mut msgs = Vec::new();
        let mut raw = Vec::new();
        let mut rules = String::new();
        for h in 0..24u8 {
            let vals: Vec<f64> = (0..12).map(|i| 260.0 + h as f64 + i as f64 * 0.1).collect();
            let msg = make_test_grib2_msg(
                0,
                0,
                20240901,
                h,
                500,
                0,
                &vals,
                PackingSpec::Simple {
                    bits_per_value: 16,
                    decimal_scale_factor: 0,
                },
            );
            raw.extend_from_slice(&msg);
            msgs.push(msg);
            let kw = if h == 0 { "if" } else { "else if" };
            rules.push_str(&format!(
                "{kw} (dataTime == {:04}) {{ write \"{}/hour_{:02}.grib2\"; }}\n",
                (h as u16) * 100,
                rule_path_str(&out_dir),
                h
            ));
        }
        fs::write(&src, &raw).unwrap();

        let rep = filter_grib_file(
            &src,
            Some(&rules),
            &FilterConfig {
                workers: Some(4),
                atomic: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep.total_messages, 24);
        assert_eq!(rep.written_messages, 24);
        assert!(rep.used_passthrough);
        assert!(rep.used_switch_fast_path);

        for h in 0..24usize {
            let p = out_dir.join(format!("hour_{:02}.grib2", h));
            assert_eq!(sha256_hex(&fs::read(&p).unwrap()), sha256_hex(&msgs[h]));
        }
    }

    #[test]
    fn single_pass_streaming_24_bucket_switch_and_eccodes_parity() {
        let dir = TempDir::new("stream_24_bucket");
        let reg = Registry::global();
        let src = dir.path.join("multi_24h.grib2");
        let out_dir = dir.path.join("split_rust");
        fs::create_dir_all(&out_dir).unwrap();

        let mut expected_by_hour: Vec<Vec<u8>> = vec![Vec::new(); 24];
        let mut raw = Vec::new();
        for round in 0..3u8 {
            for h in 0..24u8 {
                let vals: Vec<f64> = (0..12)
                    .map(|i| 250.0 + (h as f64) + (round as f64) * 0.25 + (i as f64) * 0.1)
                    .collect();
                let msg = make_test_grib2_msg(
                    0,
                    0,
                    20241001,
                    h,
                    500 + (round as u32) * 100,
                    0,
                    &vals,
                    PackingSpec::Simple {
                        bits_per_value: 16,
                        decimal_scale_factor: 0,
                    },
                );
                raw.extend_from_slice(&msg);
                expected_by_hour[h as usize].extend_from_slice(&msg);
            }
        }
        fs::write(&src, &raw).unwrap();

        let mut rules = String::new();
        let mut ec_rules = String::new();
        for h in 0..24u8 {
            let kw = if h == 0 { "if" } else { "else if" };
            rules.push_str(&format!(
                "{kw} (dataTime == {:04}) {{ write \"{}/hour_{:02}.grib2\"; }}\n",
                (h as u16) * 100,
                rule_path_str(&out_dir),
                h
            ));
            ec_rules.push_str(&format!(
                "{kw} (dataTime == {}) {{ write \"hour_{:02}.grib2\"; }}\n",
                (h as u16) * 100,
                h
            ));
        }

        let rep = filter_grib_file(
            &src,
            Some(&rules),
            &FilterConfig {
                atomic: true,
                workers: Some(4),
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep.total_messages, 72);
        assert_eq!(rep.matched_messages, 72);
        assert_eq!(rep.written_messages, 72);
        assert_eq!(rep.skipped_messages, 0);
        assert_eq!(rep.bytes_written, raw.len() as u64);
        assert!(rep.used_passthrough);
        assert!(rep.used_switch_fast_path);
        assert_eq!(rep.output_files.len(), 24);
        for (h, p) in rep.output_files.iter().enumerate() {
            assert_eq!(p, &out_dir.join(format!("hour_{h:02}.grib2")));
        }

        let mut rust_hashes = Vec::with_capacity(24);
        for (h, expected) in expected_by_hour.iter().enumerate() {
            let fname = format!("hour_{h:02}.grib2");
            let actual = fs::read(out_dir.join(&fname)).unwrap();
            assert_eq!(sha256_hex(&actual), sha256_hex(expected));
            rust_hashes.push((fname, sha256_hex(&actual)));
        }
        rust_hashes.sort();

        for entry in fs::read_dir(&out_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "unexpected temp file {name}");
        }

        let ec_dir = dir.path.join("split_eccodes");
        fs::create_dir_all(&ec_dir).unwrap();
        if let Some(ec_hashes) = optional_eccodes_grib_filter(&src, &ec_rules, &ec_dir) {
            assert_eq!(rust_hashes, ec_hashes);
        }
    }

    #[test]
    fn single_pass_streaming_atomic_append_empty_and_error_cleanup() {
        let dir = TempDir::new("stream_modes");
        let reg = Registry::global();
        let src = dir.path.join("in.grib2");
        let out = dir.path.join("out.grib2");

        let vals: Vec<f64> = (0..12).map(|i| 270.0 + i as f64).collect();
        let m1 = make_test_grib2_msg(
            0,
            0,
            20241101,
            0,
            500,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m2 = make_test_grib2_msg(
            0,
            0,
            20241101,
            6,
            850,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let mut raw = Vec::new();
        raw.extend_from_slice(&m1);
        raw.extend_from_slice(&m2);
        fs::write(&src, &raw).unwrap();

        // 1. Atomic write replaces stale contents and leaves zero .tmp.* files.
        fs::write(&out, b"STALE_BYTES").unwrap();
        let r1 = filter_grib_file(
            &src,
            None,
            &FilterConfig {
                where_clauses: vec![WhereClause::eq("level", 500)],
                output_template: Some(out.display().to_string()),
                atomic: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(r1.total_messages, 2);
        assert_eq!(r1.matched_messages, 1);
        assert_eq!(r1.written_messages, 1);
        assert!(r1.used_passthrough);
        assert_eq!(sha256_hex(&fs::read(&out).unwrap()), sha256_hex(&m1));

        // 2. Append mode adds m2 onto existing m1.
        let r2 = filter_grib_file(
            &src,
            None,
            &FilterConfig {
                where_clauses: vec![WhereClause::eq("level", 850)],
                output_template: Some(out.display().to_string()),
                atomic: true,
                append: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(r2.written_messages, 1);
        assert_eq!(sha256_hex(&fs::read(&out).unwrap()), sha256_hex(&raw));

        // 3. Zero-match / empty output behaves identically to two-pass implementation.
        let never_out = dir.path.join("should_not_exist.grib2");
        let r_empty_match = filter_grib_file(
            &src,
            Some(&format!(
                "print \"[shortName]@[level]\";\n\
                 if (level == 999) {{ write \"{}\"; }} else {{ skip; }}\n",
                rule_path_str(&never_out)
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(r_empty_match.total_messages, 2);
        assert_eq!(r_empty_match.matched_messages, 0);
        assert_eq!(r_empty_match.written_messages, 0);
        assert_eq!(r_empty_match.skipped_messages, 2);
        assert_eq!(r_empty_match.bytes_written, 0);
        assert!(r_empty_match.output_files.is_empty());
        assert_eq!(r_empty_match.printed, vec!["t@500", "t@850"]);
        assert!(!r_empty_match.used_passthrough);
        assert!(!never_out.exists());

        let empty_src = dir.path.join("empty.grib2");
        fs::write(&empty_src, b"").unwrap();
        let r_empty_file = filter_grib_file(
            &empty_src,
            None,
            &FilterConfig {
                output_template: Some(never_out.display().to_string()),
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(r_empty_file.total_messages, 0);
        assert_eq!(r_empty_file.written_messages, 0);
        assert_eq!(r_empty_file.bytes_written, 0);
        assert!(!r_empty_file.used_passthrough);
        assert!(!never_out.exists());

        // 4. Error mid-stream drops writers and cleans up .tmp.<pid>, leaving `out` intact.
        let err_rules = format!(
            "if (level == 500) {{ write \"{}\"; }}\n\
             if (level == 850) {{ write; }}\n",
            rule_path_str(&out)
        );
        let err = filter_grib_file(
            &src,
            Some(&err_rules),
            &FilterConfig {
                atomic: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::InvalidConfig { .. }));
        assert_eq!(sha256_hex(&fs::read(&out).unwrap()), sha256_hex(&raw));
        for entry in fs::read_dir(&dir.path).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "temp file leaked on error: {name}");
        }
    }

    #[test]
    fn single_pass_streaming_grib1_grib2_padding_and_gribex_len() {
        let dir = TempDir::new("stream_mixed_pad");
        let reg = Registry::global();
        let src = dir.path.join("mixed_padded.grib");
        let out_g1 = dir.path.join("ed1.grib");
        let out_g2 = dir.path.join("ed2.grib");

        let vals: Vec<f64> = (0..12).map(|i| 255.0 + i as f64).collect();
        let m1 = make_test_grib1_msg(130, 20240501, 0, 500, &vals, 16);
        let m2 = make_test_grib2_msg(
            0,
            0,
            20240501,
            6,
            850,
            0,
            &vals,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m3 = make_test_grib1_msg(131, 20240501, 12, 700, &vals, 12);

        // Interleave arbitrary garbage padding, false "GRIB" with unknown edition (9),
        // and >4 MiB padding containing split "GRI" | "B" across the 4 MiB BufReader boundary.
        let mut big_pad = vec![0x5a; STREAM_READER_BUF_BYTES + 128];
        big_pad[STREAM_READER_BUF_BYTES - 3..STREAM_READER_BUF_BYTES].copy_from_slice(b"GRI");
        // Verify non-GRIB bytes do not match before m3; put a false magic earlier.
        let mut raw = Vec::new();
        raw.extend_from_slice(b"LEAD_GARBAGE_GRIB\x00\x00\x00\x09");
        raw.extend_from_slice(&m1);
        raw.extend_from_slice(b"MID_GRIBGRIB\x00\x00\x00\x09PAD");
        raw.extend_from_slice(&m2);
        raw.extend_from_slice(&big_pad);
        raw.extend_from_slice(&m3);
        raw.extend_from_slice(b"TAIL_JUNK");
        fs::write(&src, &raw).unwrap();

        let rules = format!(
            "if (edition == 1) {{ write \"{}\"; }}\n\
             if (edition == 2) {{ write \"{}\"; }}\n",
            rule_path_str(&out_g1),
            rule_path_str(&out_g2)
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.total_messages, 3);
        assert_eq!(rep.matched_messages, 3);
        assert_eq!(rep.written_messages, 3);
        assert!(rep.used_passthrough);
        assert!(rep.used_switch_fast_path);

        let mut expected_g1 = Vec::new();
        expected_g1.extend_from_slice(&m1);
        expected_g1.extend_from_slice(&m3);
        assert_eq!(
            sha256_hex(&fs::read(&out_g1).unwrap()),
            sha256_hex(&expected_g1)
        );
        assert_eq!(sha256_hex(&fs::read(&out_g2).unwrap()), sha256_hex(&m2));

        // Verify SeqGribReader decodes GRIB1 GRIBEX >16 MiB `(raw_tlen & 0x80_0000) != 0` length formula.
        let gribex_path = dir.path.join("gribex_17mib.grib1");
        let coded_sec4_len: usize = 60;
        let units: usize = 140_000; // 140_000 * 120 - 60 + 4 = 16,799,944 (> 16 MiB)
        let actual_total = units * 120 - coded_sec4_len + 4;
        let raw_tlen = 0x80_0000 | units;
        let mut gribex_msg = vec![0u8; actual_total];
        gribex_msg[0..4].copy_from_slice(b"GRIB");
        gribex_msg[4] = ((raw_tlen >> 16) & 0xff) as u8;
        gribex_msg[5] = ((raw_tlen >> 8) & 0xff) as u8;
        gribex_msg[6] = (raw_tlen & 0xff) as u8;
        gribex_msg[7] = 1;
        // Section 1: 28 bytes, flags=0 (no Sec 2 / Sec 3)
        gribex_msg[8..11].copy_from_slice(&28u32.to_be_bytes()[1..4]);
        let s4_off = 8 + 28;
        gribex_msg[s4_off..s4_off + 3]
            .copy_from_slice(&(coded_sec4_len as u32).to_be_bytes()[1..4]);
        gribex_msg[actual_total - 4..actual_total].copy_from_slice(b"7777");
        fs::write(&gribex_path, &gribex_msg).unwrap();

        let f = File::open(&gribex_path).unwrap();
        let flen = f.metadata().unwrap().len();
        let mut seq = SeqGribReader::new(f, flen);
        let mut buf = Vec::new();
        let read_len = seq.read_next_message(&mut buf).unwrap().unwrap();
        assert_eq!(read_len, actual_total);
        assert_eq!(&buf[read_len - 4..read_len], b"7777");
        assert!(seq.read_next_message(&mut buf).unwrap().is_none());
    }

    fn make_bundled_500_850_grib2() -> Vec<u8> {
        use crate::encode::bundle_grib2_messages_slices;
        let v500: Vec<f64> = (0..12).map(|i| 255.0 + i as f64).collect();
        let v850: Vec<f64> = (0..12).map(|i| 285.0 + i as f64).collect();
        let m1 = make_test_grib2_msg(
            0,
            0,
            20240801,
            0,
            500,
            0,
            &v500,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let m2 = make_test_grib2_msg(
            0,
            0,
            20240801,
            0,
            850,
            0,
            &v850,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        bundle_grib2_messages_slices(&[&m1, &m2]).unwrap()
    }

    #[test]
    fn single_pass_streaming_multifield_grib2_submessages() {
        let dir = TempDir::new("stream_multifield");
        let reg = Registry::global();
        let src = dir.path.join("bundled.grib2");
        let out_500 = dir.path.join("lvl_500.grib2");
        let out_850 = dir.path.join("lvl_850.grib2");

        let bundled = make_bundled_500_850_grib2();
        fs::write(&src, &bundled).unwrap();

        let rules = format!(
            "if (level == 500) {{ write \"{}\"; }}\n\
             if (level == 850) {{ write \"{}\"; }}\n",
            rule_path_str(&out_500),
            rule_path_str(&out_850)
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.total_messages, 2);
        assert_eq!(rep.matched_messages, 2);
        assert_eq!(rep.written_messages, 2);
        assert!(rep.used_passthrough);
        assert!(rep.used_switch_fast_path);

        // Must extract individual self-contained submessages, not copy the bundled envelope.
        let b500 = fs::read(&out_500).unwrap();
        let b850 = fs::read(&out_850).unwrap();
        assert!(b500.len() < bundled.len());
        assert!(b850.len() < bundled.len());
        assert_eq!(GribFile::open(&out_500).unwrap().submessages().len(), 1);
        assert_eq!(GribFile::open(&out_850).unwrap().submessages().len(), 1);

        let insp500 = inspect_grib_headers(&out_500, &InspectOptions::default(), reg).unwrap();
        let insp850 = inspect_grib_headers(&out_850, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp500.records[0].level, 500.0);
        assert_eq!(insp850.records[0].level, 850.0);

        let ec_dir = dir.path.join("ec_multi");
        fs::create_dir_all(&ec_dir).unwrap();
        let ec_rules = "if (level == 500) { write \"lvl_500.grib2\"; }\n\
                        if (level == 850) { write \"lvl_850.grib2\"; }\n";
        if let Some(ec_hashes) = optional_eccodes_grib_filter(&src, ec_rules, &ec_dir) {
            let mut rust_hashes = vec![
                ("lvl_500.grib2".to_string(), sha256_hex(&b500)),
                ("lvl_850.grib2".to_string(), sha256_hex(&b850)),
            ];
            rust_hashes.sort();
            assert_eq!(rust_hashes, ec_hashes);
        }
    }

    #[test]
    fn single_pass_streaming_gt64_destinations_lru_eviction() {
        let dir = TempDir::new("stream_gt64");
        let reg = Registry::global();
        let src = dir.path.join("many_dests.grib2");
        const N_DESTS: usize = 80; // > MAX_OPEN_WRITERS (64)

        let mut expected: Vec<Vec<u8>> = vec![Vec::new(); N_DESTS];
        let mut raw = Vec::new();
        for round in 0..2u32 {
            for idx in 0..N_DESTS {
                let lvl = (idx as u32) + 1;
                let vals: Vec<f64> = (0..12)
                    .map(|i| 200.0 + (idx as f64) + (round as f64) * 0.5 + (i as f64) * 0.1)
                    .collect();
                let msg = make_test_grib2_msg(
                    0,
                    0,
                    20241201,
                    (round as u8) * 6,
                    lvl,
                    0,
                    &vals,
                    PackingSpec::Simple {
                        bits_per_value: 16,
                        decimal_scale_factor: 0,
                    },
                );
                raw.extend_from_slice(&msg);
                expected[idx].extend_from_slice(&msg);
            }
        }
        fs::write(&src, &raw).unwrap();

        // Test 1: atomic = true with LRU eviction & .tmp.<pid> reopen in append mode.
        let out_atomic = dir.path.join("out_atomic");
        fs::create_dir_all(&out_atomic).unwrap();
        let rules_atomic = format!(
            "write \"{}/lvl_[level].grib2\";\n",
            rule_path_str(&out_atomic)
        );
        let rep_atomic = filter_grib_file(
            &src,
            Some(&rules_atomic),
            &FilterConfig {
                atomic: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep_atomic.total_messages, N_DESTS * 2);
        assert_eq!(rep_atomic.written_messages, N_DESTS * 2);
        assert_eq!(rep_atomic.bytes_written, raw.len() as u64);
        assert_eq!(rep_atomic.output_files.len(), N_DESTS);
        assert!(rep_atomic.used_passthrough);

        for (idx, exp) in expected.iter().enumerate() {
            let p = out_atomic.join(format!("lvl_{}.grib2", idx + 1));
            assert_eq!(rep_atomic.output_files[idx], p);
            assert_eq!(sha256_hex(&fs::read(&p).unwrap()), sha256_hex(exp));
        }
        for entry in fs::read_dir(&out_atomic).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "leftover temp file {name}");
        }

        // Test 2: atomic = false, append = false with LRU eviction (reopen must not truncate).
        let out_direct = dir.path.join("out_direct");
        fs::create_dir_all(&out_direct).unwrap();
        let rules_direct = format!(
            "write \"{}/lvl_[level].grib2\";\n",
            rule_path_str(&out_direct)
        );
        let rep_direct = filter_grib_file(
            &src,
            Some(&rules_direct),
            &FilterConfig {
                atomic: false,
                append: false,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep_direct.bytes_written, raw.len() as u64);
        for (idx, exp) in expected.iter().enumerate() {
            let p = out_direct.join(format!("lvl_{}.grib2", idx + 1));
            assert_eq!(sha256_hex(&fs::read(&p).unwrap()), sha256_hex(exp));
        }

        // Test 3: append = true on top of existing out_direct files.
        let rep_append = filter_grib_file(
            &src,
            Some(&rules_direct),
            &FilterConfig {
                atomic: true,
                append: true,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep_append.bytes_written, raw.len() as u64);
        for (idx, exp) in expected.iter().enumerate() {
            let p = out_direct.join(format!("lvl_{}.grib2", idx + 1));
            let mut doubled = Vec::with_capacity(exp.len() * 2);
            doubled.extend_from_slice(exp);
            doubled.extend_from_slice(exp);
            assert_eq!(sha256_hex(&fs::read(&p).unwrap()), sha256_hex(&doubled));
        }
    }

    #[test]
    fn repack_spectral_ieee_and_grib1_niche_packings() {
        let dir = TempDir::new("repack_niche");
        let reg = Registry::global();

        // 1. GRIB2 spectral_simple -> spectral_ieee (64-bit)
        let j = 4u32;
        let n_sh = ((j + 1) * (j + 2)) as usize;
        let sh_vals: Vec<f64> = (0..n_sh).map(|i| 10.0 + (i as f64) * 0.25).collect();
        let mut sh_spec = Grib2EncodeSpec::default();
        sh_spec.grid = GridSpec::SphericalHarmonics { j, k: j, m: j };
        let sh_msg = encode_grib2_message(
            InputValues::F64(&sh_vals),
            &sh_spec,
            PackingSpec::SpectralSimple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let sh_src = dir.path.join("sh_simple.grib2");
        let sh_dst = dir.path.join("sh_ieee.grib2");
        fs::write(&sh_src, &sh_msg).unwrap();
        let rep_sh = repack_grib_file(
            &sh_src,
            &sh_dst,
            &RepackConfig {
                packing: "spectral_ieee".to_string(),
                bits_per_value: Some(64),
                decimal_scale_factor: None,
                atomic: true,
                workers: Some(1),
                wavefront_bytes: 0,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep_sh.written_messages, 1);
        let insp_sh = inspect_grib_headers(&sh_dst, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_sh.records[0].packing_type, "spectral_ieee");

        // 2. GRIB1 grid_simple -> grid_second_order_boustrophedonic -> grid_ieee (64-bit)
        let g1_vals: Vec<f64> = (0..12).map(|i| 280.0 + (i as f64) * 0.5).collect();
        let g1_msg = make_test_grib1_msg(130, 20240501, 0, 500, &g1_vals, 16);
        let g1_src = dir.path.join("g1_simple.grib1");
        let g1_so = dir.path.join("g1_so.grib1");
        let g1_ieee = dir.path.join("g1_ieee.grib1");
        fs::write(&g1_src, &g1_msg).unwrap();

        repack_grib_file(
            &g1_src,
            &g1_so,
            &RepackConfig {
                packing: "grid_second_order_boustrophedonic".to_string(),
                bits_per_value: Some(16),
                decimal_scale_factor: None,
                atomic: true,
                workers: Some(1),
                wavefront_bytes: 0,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        let insp_so = inspect_grib_headers(&g1_so, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_so.records[0].packing_type, "grid_second_order");

        repack_grib_file(
            &g1_so,
            &g1_ieee,
            &RepackConfig {
                packing: "grid_ieee".to_string(),
                bits_per_value: Some(64),
                decimal_scale_factor: None,
                atomic: true,
                workers: Some(1),
                wavefront_bytes: 0,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        let insp_ieee = inspect_grib_headers(&g1_ieee, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_ieee.records[0].packing_type, "grid_ieee");
        let cmp = compare_grib_files(
            &g1_so,
            &g1_ieee,
            &CompareConfig {
                atol: 0.0,
                rtol: 0.0,
                check_metadata: false,
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert!(cmp.is_equal);
    }

    #[test]
    fn switch_compiler_param_int_and_level_toplevel_cascade() {
        let dir = TempDir::new("switch_param_level");
        let reg = Registry::global();

        let vals = vec![280.0_f64; 6];
        let mut s_t = Grib2EncodeSpec::default();
        s_t.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        s_t.discipline = 0;
        s_t.parameter_category = 0;
        s_t.parameter_number = 0; // paramId 130 (t)
        s_t.type_of_first_fixed_surface = 100;
        s_t.scale_factor_of_first_fixed_surface = Some(0);
        s_t.scaled_value_of_first_fixed_surface = Some(50000);
        let m_t = encode_grib2_message(
            InputValues::F64(&vals),
            &s_t,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();

        let mut s_u = s_t.clone();
        s_u.parameter_category = 2;
        s_u.parameter_number = 2; // paramId 131 (u)
        let m_u = encode_grib2_message(
            InputValues::F64(&vals),
            &s_u,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();

        let src = dir.path.join("in.grib2");
        let mut combined = m_t;
        combined.extend_from_slice(&m_u);
        fs::write(&src, &combined).unwrap();

        let out_t = dir.path.join("out_t.grib2");
        let out_u = dir.path.join("out_u.grib2");
        let out_850 = dir.path.join("out_850.grib2");

        // 1. Multi-branch `param == <int>` must compile to O(1) switch and match paramId
        let rules_param = format!(
            "if (param == 130) {{ write \"{}\"; }}\nelse if (param == 131) {{ write \"{}\"; }}",
            out_t.display(),
            out_u.display()
        );
        let parsed = parse_filter_rules(&rules_param).unwrap();
        let mut interner = KeyInterner::default();
        let compiled = compile_filter_rules(&parsed, &mut interner, reg).unwrap();
        assert_eq!(compiled.switch_count, 1);

        let rep =
            filter_grib_file(&src, Some(&rules_param), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.matched_messages, 2);
        assert!(out_t.exists() && out_u.exists());

        // 2. `set level = 850` followed by `if (topLevel == 850)` must not fuse into disjoint switch
        let rules_cascade = format!(
            "if (topLevel == 500) {{ set level = 850; }}\nif (topLevel == 850) {{ write \"{}\"; }}",
            out_850.display()
        );
        let rep2 =
            filter_grib_file(&src, Some(&rules_cascade), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep2.matched_messages, 2);
        let insp = inspect_grib_headers(&out_850, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records.len(), 2);
        assert!(insp.records.iter().all(|r| r.level == 850.0));
    }

    #[test]
    fn grib2_mutation_rejects_unsupported_pdt_and_preserves_isobaric_pa() {
        let dir = TempDir::new("mut_pdt_pa");
        let reg = Registry::global();
        let vals = vec![280.0_f64; 6];
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        spec.type_of_first_fixed_surface = 100;
        spec.scale_factor_of_first_fixed_surface = Some(0);
        spec.scaled_value_of_first_fixed_surface = Some(50000);
        let msg = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();

        let src = dir.path.join("pl.grib2");
        let dst = dir.path.join("pa.grib2");
        fs::write(&src, &msg).unwrap();

        let rules = format!(
            "set typeOfLevel = \"isobaricInPa\";\nset level = 50;\nwrite \"{}\";",
            dst.display()
        );
        filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        let insp = inspect_grib_headers(&dst, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records[0].type_of_level, "isobaricInPa");
        assert_eq!(insp.records[0].level, 50.0);

        // Unsupported PDT (e.g. 4.999) must fail cleanly instead of corrupting Section 4
        let mut bad = msg.clone();
        let subs = scan_bytes(&bad);
        let s4 = subs[0].sections[4].unwrap();
        bad[s4.offset + 7..s4.offset + 9].copy_from_slice(&999u16.to_be_bytes());
        let bad_src = dir.path.join("bad_pdt.grib2");
        let bad_dst = dir.path.join("bad_out.grib2");
        fs::write(&bad_src, &bad).unwrap();
        let err = filter_grib_file(
            &bad_src,
            Some(&format!(
                "set level = 100; write \"{}\";",
                bad_dst.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(format!("{err}").contains("4.999"));
    }

    #[test]
    fn compare_single_message_handles_infinities_without_false_match_or_nan_rmse() {
        let dir = TempDir::new("cmp_inf");
        let reg = Registry::global();
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let m_pos_inf = encode_grib2_message(
            InputValues::F64(&[f64::INFINITY, 1.0, 2.0, 3.0]),
            &spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let m_zero = encode_grib2_message(
            InputValues::F64(&[0.0, 1.0, 2.0, 3.0]),
            &spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let m_neg_inf = encode_grib2_message(
            InputValues::F64(&[f64::NEG_INFINITY, 1.0, 2.0, 3.0]),
            &spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();

        let p_pos = dir.path.join("pos.grib2");
        let p_zero = dir.path.join("zero.grib2");
        let p_neg = dir.path.join("neg.grib2");
        fs::write(&p_pos, &m_pos_inf).unwrap();
        fs::write(&p_zero, &m_zero).unwrap();
        fs::write(&p_neg, &m_neg_inf).unwrap();

        for rtol in [0.0, 1e-5] {
            let cfg = CompareConfig {
                rtol,
                ..Default::default()
            };
            let rep_zero = compare_grib_files(&p_pos, &p_zero, &cfg, reg).unwrap();
            assert!(!rep_zero.is_equal);
            assert_eq!(rep_zero.differing_messages[0].value_mismatches, 1);
            assert!(!rep_zero.global_rmse.is_nan());

            let rep_neg = compare_grib_files(&p_pos, &p_neg, &cfg, reg).unwrap();
            assert!(!rep_neg.is_equal);
            assert_eq!(rep_neg.differing_messages[0].value_mismatches, 1);
            assert!(!rep_neg.global_rmse.is_nan());

            let rep_self = compare_grib_files(&p_pos, &p_pos, &cfg, reg).unwrap();
            assert!(rep_self.is_equal);
            assert_eq!(rep_self.matched_count, 1);
            assert_eq!(rep_self.global_rmse, 0.0);
        }
    }

    #[test]
    fn grib1_mutations_handle_step_tri10_split_levels_params_and_errors() {
        let dir = TempDir::new("grib1_mut");
        let reg = Registry::global();
        let vals = vec![280.0_f64; 6];
        let mut g1 = Grib1EncodeSpec::default();
        g1.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        g1.centre = 98;
        g1.table2_version = 128;
        g1.indicator_of_parameter = 130; // t
        g1.indicator_of_type_of_level = 112; // depthBelowLandLayer
        g1.level = 0; // topLevel = 0
        g1.level2 = Some(7);
        g1.p1 = 6;
        g1.time_range_indicator = 0;

        let raw = encode_grib1_message(InputValues::F64(&vals), &g1, 16, 0).unwrap();
        let src = dir.path.join("g1_in.grib1");
        fs::write(&src, &raw).unwrap();

        // 1. step > 255 promotes to TRI=10, then setting step = 12 updates both bytes
        let out_264 = dir.path.join("g1_264.grib1");
        filter_grib_file(
            &src,
            Some(&format!("set step = 264; write \"{}\";", out_264.display())),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        let insp_264 = inspect_grib_headers(&out_264, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_264.records[0].step, "264");

        let out_12 = dir.path.join("g1_12.grib1");
        filter_grib_file(
            &out_264,
            Some(&format!("set step = 12; write \"{}\";", out_12.display())),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        let insp_12 = inspect_grib_headers(&out_12, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_12.records[0].step, "12");

        // 2. split-level preservation + topLevel/bottomLevel + shortName + typeOfLevel
        let out_mut = dir.path.join("g1_mut_[shortName].grib1");
        filter_grib_file(
            &src,
            Some(&format!(
                "set level = 2;\nset bottomLevel = 28;\nset shortName = \"u\";\nwrite \"{}\";",
                out_mut.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        let expected_u = dir.path.join("g1_mut_u.grib1");
        assert!(expected_u.exists());
        let u_bytes = fs::read(&expected_u).unwrap();
        let u_subs = scan_bytes(&u_bytes);
        let u_s1 = u_subs[0].sections[1].unwrap().slice(&u_bytes);
        assert_eq!(u_s1[8], 131);
        assert_eq!(u_s1[10], 2);
        assert_eq!(u_s1[11], 28);
        let insp_u = inspect_grib_headers(&expected_u, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_u.records[0].short_name, "u");
        assert_eq!(insp_u.records[0].param_id, 131);

        // 3. Unsupported GRIB1 mutation fails before writing template file
        let bad_tpl = dir.path.join("never_[shortName].grib1");
        let err = filter_grib_file(
            &src,
            Some(&format!(
                "set shortName = \"nonexistent_var\";\nwrite \"{}\";",
                bad_tpl.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::Unsupported { .. }));
        assert!(!dir.path.join("never_nonexistent_var.grib1").exists());
    }

    #[test]
    fn filter_edge_cases_centre_switch_bottom_level_step_range_param_sync_and_slashes() {
        let dir = TempDir::new("edge_cases");
        let reg = Registry::global();
        let vals = vec![280.0_f64; 6];
        let mut s251 = Grib2EncodeSpec::default();
        s251.grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        s251.centre = 251;
        s251.type_of_first_fixed_surface = 100;
        s251.scale_factor_of_first_fixed_surface = Some(0);
        s251.scaled_value_of_first_fixed_surface = Some(50000);
        s251.type_of_second_fixed_surface = 100;
        s251.scale_factor_of_second_fixed_surface = Some(0);
        s251.scaled_value_of_second_fixed_surface = Some(100000);
        s251.indicator_of_unit_of_time_range = 0; // minutes
        s251.forecast_time = 30;
        let m251 = encode_grib2_message(
            InputValues::F64(&vals),
            &s251,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();

        let src = dir.path.join("m251.grib2");
        fs::write(&src, &m251).unwrap();

        // 1. Mixed centre switch with unknown centre 250 must NOT false-match centre 251
        let out_250 = dir.path.join("out_250.grib2");
        let out_other = dir.path.join("out_other.grib2");
        let rules_centre = format!(
            "if (centre == \"ecmf\") {{ write \"{}\"; }}\nelse if (centre == 250) {{ write \"{}\"; }}\nelse {{ write \"{}\"; }}",
            dir.path.join("out_ecmf.grib2").display(),
            out_250.display(),
            out_other.display(),
        );
        filter_grib_file(&src, Some(&rules_centre), &FilterConfig::default(), reg).unwrap();
        assert!(!out_250.exists());
        assert!(out_other.exists());

        // 2. GRIB2 bottomLevel extraction & stepRange formatting ("30m")
        let scan =
            scan_files_filter_headers(std::slice::from_ref(&src), reg, false, false, None).unwrap();
        assert_eq!(scan.messages[0].keys.bottom_level, Some(1000));
        assert_eq!(scan.interner.resolve(scan.messages[0].keys.step_str), "30m");

        // 3. set shortName -> paramId sync and set paramId -> shortName sync
        let out_sync = dir.path.join("sync.grib2");
        let rules_sync = format!(
            "set shortName = \"u\";\nif (paramId == 131) {{ set paramId = 132; }}\nif (shortName == \"v\") {{ write \"{}\"; }}",
            out_sync.display()
        );
        let rep_sync =
            filter_grib_file(&src, Some(&rules_sync), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep_sync.written_messages, 1);
        let insp_sync = inspect_grib_headers(&out_sync, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_sync.records[0].short_name, "v");

        // 4. Literal '/' on non-MARS key units != "m/s" must not invert into !(units in ["m", "s"])
        let out_units = dir.path.join("units.grib2");
        let rules_units = format!(
            "if (units != \"m/s\") {{ write \"{}\"; }}",
            out_units.display()
        );
        let rep_units =
            filter_grib_file(&src, Some(&rules_units), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep_units.written_messages, 1);

        // 5. Literal bracket path in repack_grib_files_with_sets_and_progress
        let bracket_dir = dir.path.join("run_[01]");
        fs::create_dir_all(&bracket_dir).unwrap();
        let literal_out = bracket_dir.join("out.grib2");
        let r_cfg = RepackConfig::default();
        let sets = vec![("centre".to_string(), FilterValue::Int(98))];
        repack_grib_files_with_sets_and_progress(
            std::slice::from_ref(&src),
            &literal_out,
            &r_cfg,
            &sets,
            reg,
            None,
        )
        .unwrap();
        assert!(literal_out.exists());
        let insp_rep = inspect_grib_headers(&literal_out, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_rep.records[0].centre, "ecmf");
        assert_eq!(insp_rep.records[0].packing_type, "grid_ccsds");
    }

    #[test]
    fn filter_cluster_pdt_total_number_vs_ensemble_forecasts_split() {
        let dir = TempDir::new("filter_cluster_ens");
        let reg = Registry::global();
        let vals = [280.0_f64, 281.0, 282.0, 283.0];
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let base = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let gf0 = GribFile::from_bytes(base.clone());
        let s4_span = gf0.submessages()[0].sections[4].unwrap();
        let mut s4_cluster = vec![0u8; 70];
        s4_cluster[..s4_span.len]
            .copy_from_slice(&base[s4_span.offset..s4_span.offset + s4_span.len]);
        let s4_len_be = (s4_cluster.len() as u32).to_be_bytes();
        s4_cluster[0..4].copy_from_slice(&s4_len_be);
        s4_cluster[4] = 4;
        s4_cluster[7..9].copy_from_slice(&3u16.to_be_bytes()); // PDT 4.3
        s4_cluster[34] = 2; // derivedForecast
        s4_cluster[35] = 50; // numberOfForecastsInEnsemble
        s4_cluster[36] = 1; // clusterIdentifier
        s4_cluster[37] = 1; // clusterHighResolution
        s4_cluster[38] = 2; // clusterLowResolution
        s4_cluster[39] = 5; // totalNumberOfClusters (== totalNumber)
        s4_cluster[40] = 1; // clusteringMethod
        s4_cluster[57] = 2; // numberOfForecastsInCluster
        s4_cluster[68] = 1;
        s4_cluster[69] = 2;

        let mut msg = Vec::new();
        msg.extend_from_slice(&base[..s4_span.offset]);
        msg.extend_from_slice(&s4_cluster);
        msg.extend_from_slice(&base[s4_span.offset + s4_span.len..]);
        let total_len = msg.len() as u64;
        msg[8..16].copy_from_slice(&total_len.to_be_bytes());

        let src = dir.path.join("cluster_pdt3.grib2");
        fs::write(&src, &msg).unwrap();

        let out_match = dir.path.join("match.grib2");
        let out_bad_tot = dir.path.join("bad_tot.grib2");
        let out_bad_ens = dir.path.join("bad_ens.grib2");
        let rules = format!(
            "if (totalNumber == 50) {{ write \"{}\"; }}\n\
             if (numberOfForecastsInEnsemble == 5) {{ write \"{}\"; }}\n\
             if (totalNumber == 5 && numberOfForecastsInEnsemble == 50) {{\n\
                 set numberOfForecastsInEnsemble = 42;\n\
                 set totalNumber = 7;\n\
                 write \"{}\";\n\
             }}",
            out_bad_tot.display(),
            out_bad_ens.display(),
            out_match.display(),
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.written_messages, 1);
        assert!(!out_bad_tot.exists());
        assert!(!out_bad_ens.exists());
        assert!(out_match.exists());

        let out_bytes = fs::read(&out_match).unwrap();
        let gf_out = GribFile::from_bytes(out_bytes);
        let metas = gf_out.resolve_all_meta(reg, false, false);
        assert_eq!(metas[0].total_number, Some(7));
        let Some(crate::pdt_ext::SpecializedPdtInfo::Cluster(ref cl)) = metas[0].specialized_pdt
        else {
            panic!("expected Cluster specialized_pdt");
        };
        assert_eq!(cl.total_number_of_clusters, 7);
        assert_eq!(cl.number_of_forecasts_in_ensemble, 42);
    }

    #[test]
    fn tokenize_escaped_multibyte_utf8_and_trailing_backslash_never_panic() {
        for raw in ["\"\\é\"", "\"\\中\"", "\"\\\u{FFFD}\"", "\"\\", "'\\é'"] {
            let _ = parse_filter_rules(raw);
            let _ = parse_filter_expr(raw);
        }

        let expr = parse_filter_expr("shortName == \"\\é\\中\\\u{FFFD}\"").unwrap();
        let Expr::Cmp {
            val: Literal::Str(s),
            ..
        } = expr
        else {
            panic!("expected string comparison expression");
        };
        assert_eq!(s, "\\é\\中\\\u{FFFD}");

        // Escaped newline advances line counter without panicking.
        let nl = parse_filter_expr("shortName == \"\\\n\"").unwrap();
        let Expr::Cmp {
            val: Literal::Str(nl_s),
            ..
        } = nl
        else {
            panic!("expected string comparison expression");
        };
        assert_eq!(nl_s, "\\\n");

        // Unexpected multi-byte character reports the full Unicode scalar.
        let err = parse_filter_expr("é").unwrap_err();
        assert!(err.to_string().contains("unexpected character 'é'"));
    }

    fn make_stat_test_grid_spec() -> GridSpec {
        GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: Some(10.0),
            dj: Some(10.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        }
    }

    fn make_stat_test_grib2_spec(
        year: u16,
        month: u8,
        day: u8,
        end_step: Option<i64>,
        forecast_time: i64,
    ) -> Grib2EncodeSpec {
        use crate::encode::sections::StatisticalSpec;
        Grib2EncodeSpec {
            year,
            month,
            day,
            hour: 0,
            minute: 0,
            second: 0,
            parameter_category: 1,
            parameter_number: 8,
            forecast_time,
            statistical: end_step.map(|end| StatisticalSpec {
                type_of_statistical_processing: 1,
                end_step: end,
                type_of_time_increment: 2,
            }),
            grid: make_stat_test_grid_spec(),
            ..Default::default()
        }
    }

    #[test]
    fn filter_data_time_hhmmss_and_statistical_end_step_mutations() {
        let dir = TempDir::new("filter_time_endstep");
        let reg = Registry::global();

        let spec = make_stat_test_grib2_spec(2026, 3, 1, Some(6), 0);
        let vals = [1.0_f64, 2.0, 3.0, 4.0];
        let raw = encode_grib2_message(
            &vals[..],
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let src = dir.path.join("stat_in.grib2");
        fs::write(&src, &raw).unwrap();

        let out = dir.path.join("stat_out.grib2");
        let rules = format!(
            "set dataTime = 123045;\nset endStep = 12;\nwrite \"{}\";",
            out.display()
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.written_messages, 1);

        let out_bytes = fs::read(&out).unwrap();
        let gf = GribFile::from_bytes(out_bytes.clone());
        let sub = &gf.submessages()[0];
        let s1 = sub.sections[1].unwrap().slice(&out_bytes);
        assert_eq!(&s1[16..19], &[12, 30, 45]);
        let insp = inspect_grib_headers(&out, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp.records[0].data_time, 1230);
        assert_eq!(insp.records[0].start_step, Some(0));
        assert_eq!(insp.records[0].end_step, Some(12));
        assert_eq!(insp.records[0].step, "0-12");
        assert_eq!(insp.records[0].validity_date, 20260302);
        assert_eq!(insp.records[0].validity_time, 30);

        // Invalid dataTime (e.g., 2599 or 126000) must fail cleanly instead of wrapping u8.
        for bad in [2599, 126000, -1] {
            let bad_out = dir.path.join(format!("bad_{bad}.grib2"));
            let bad_rules = format!("set dataTime = {bad};\nwrite \"{}\";", bad_out.display());
            assert!(
                filter_grib_file(&src, Some(&bad_rules), &FilterConfig::default(), reg).is_err()
            );
        }
    }

    #[test]
    fn filter_by_grid_uuid_pvpresent_nlev_and_mutate_leps_4byte() {
        let reg = Registry::global();
        let dir = TempDir::new("gribx_filter_leps_grid");

        // Build a PDT 4.117 (LEPS 4-byte number/totalNumber) message + GDT 3.101
        let mut s0 = [0u8; 16];
        s0[0..4].copy_from_slice(b"GRIB");
        s0[7] = 2;
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[5..7].copy_from_slice(&98u16.to_be_bytes());
        s1[9] = 33;
        s1[12..14].copy_from_slice(&2025u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 2;

        let mut s3 = vec![0u8; 35];
        s3[0..4].copy_from_slice(&35u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());
        s3[12..14].copy_from_slice(&101u16.to_be_bytes());
        s3[15..18].copy_from_slice(&[0x00, 0x00, 0x05]); // numberOfGridUsed = 5
        s3[18] = 1; // numberOfGridInReference = 1
        let h_uuid = [0xabu8; 16];
        s3[19..35].copy_from_slice(&h_uuid);

        let mut s4 = vec![0u8; 9 + 34];
        let s4_len = s4.len() as u32;
        s4[0..4].copy_from_slice(&s4_len.to_be_bytes());
        s4[4] = 4;
        s4[7..9].copy_from_slice(&117u16.to_be_bytes());
        s4[11] = 1;
        s4[15] = 1;
        s4[21] = 100;
        s4[26] = 100;
        s4[34] = 3;
        s4[35..39].copy_from_slice(&10u32.to_be_bytes());
        s4[39..43].copy_from_slice(&20u32.to_be_bytes());

        let mut s5 = vec![0u8; 21];
        s5[0..4].copy_from_slice(&21u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[19] = 0;

        let s6 = vec![0u8, 0, 0, 6, 6, 255];
        let mut s7 = vec![0u8; 5];
        s7[0..4].copy_from_slice(&5u32.to_be_bytes());
        s7[4] = 7;

        let total = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        s0[8..16].copy_from_slice(&(total as u64).to_be_bytes());
        let mut msg = Vec::with_capacity(total);
        msg.extend_from_slice(&s0);
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s3);
        msg.extend_from_slice(&s4);
        msg.extend_from_slice(&s5);
        msg.extend_from_slice(&s6);
        msg.extend_from_slice(&s7);
        msg.extend_from_slice(b"7777");

        let src = dir.path.join("leps.grib2");
        let out = dir.path.join("leps_mut.grib2");
        fs::write(&src, &msg).unwrap();

        let uuid_hex = "abababababababababababababababab";
        let rules = format!(
            "if (uuidOfHGrid is \"{uuid_hex}\" && numberOfGridUsed == 5 && numberOfGridInReference == 1 && PVPresent == 0) {{\n\
               set number = 350;\n\
               set totalNumber = 750;\n\
               write \"{}\";\n\
             }}",
            out.display()
        );
        let rep = filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
        assert_eq!(rep.written_messages, 1);

        let out_bytes = fs::read(&out).unwrap();
        let gf = GribFile::from_bytes(out_bytes);
        let metas = gf.resolve_all_meta(reg, false, false);
        assert_eq!(metas[0].number, Some(350));
        assert_eq!(metas[0].total_number, Some(750));
        assert_eq!(metas[0].resolved.grid_name.as_deref(), Some("eORCA1_T"));
    }

    #[test]
    fn multifile_filter_and_repack_remap_uuid_of_hgrid_and_vgrid() {
        use crate::grid::GenVertHeightCoords;
        use crate::projections::{format_uuid_hex, ProjectionGrid, UnstructuredGrid};

        let dir = TempDir::new("multifile_uuid_remap");
        let reg = Registry::global();
        let vals_ll = [280.0_f64; 12];

        // File A interns multiple distinct parameter/level/centre strings before File B is merged.
        let mut a_bytes = Vec::new();
        for (cat, num, lvl, centre) in [
            (0u8, 0u8, 500u32, 98u16),
            (2, 2, 700, 7),
            (2, 3, 850, 78),
            (3, 5, 1000, 74),
        ] {
            let mut spec = Grib2EncodeSpec::default();
            spec.centre = centre;
            spec.parameter_category = cat;
            spec.parameter_number = num;
            spec.type_of_first_fixed_surface = 100;
            spec.scaled_value_of_first_fixed_surface = Some(lvl * 100);
            spec.grid = GridSpec::RegularLl {
                ni: 4,
                nj: 3,
                lat_first: 30.0,
                lat_last: 10.0,
                lon_first: 100.0,
                lon_last: 130.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            };
            a_bytes.extend_from_slice(
                &encode_grib2_message(
                    InputValues::F64(&vals_ll),
                    &spec,
                    PackingSpec::Simple {
                        bits_per_value: 16,
                        decimal_scale_factor: 0,
                    },
                )
                .unwrap(),
            );
        }

        // File B contains a GDT 3.101 unstructured + generalVertical (150) message plus a control message.
        let h_uuid: [u8; 16] = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
            0xff, 0x01,
        ];
        let v_uuid: [u8; 16] = [
            0xa1, 0xb2, 0xc3, 0xd4, 0xe5, 0xf6, 0x07, 0x18, 0x29, 0x3a, 0x4b, 0x5c, 0x6d, 0x7e,
            0x8f, 0x90,
        ];
        let h_hex = format_uuid_hex(&h_uuid);
        let v_hex = format_uuid_hex(&v_uuid);

        let mut gv_spec = Grib2EncodeSpec::default();
        gv_spec.centre = 78;
        gv_spec.parameter_category = 0;
        gv_spec.parameter_number = 0;
        gv_spec.type_of_first_fixed_surface = 150;
        gv_spec.scale_factor_of_first_fixed_surface = Some(0);
        gv_spec.scaled_value_of_first_fixed_surface = Some(12);
        gv_spec.type_of_second_fixed_surface = 255;
        gv_spec.grid =
            GridSpec::Projection(Box::new(ProjectionGrid::Unstructured(UnstructuredGrid {
                number_of_points: 12,
                shape_of_the_earth: 6,
                number_of_grid_used: 26,
                number_of_grid_in_reference: 1,
                uuid: h_uuid,
            })));
        gv_spec.gen_vert_height_coords = Some(GenVertHeightCoords {
            nlev: 90.0,
            number_of_vgrid_used: 3.0,
            uuid_of_vgrid: v_uuid,
        });
        let gv_msg = encode_grib2_message(
            InputValues::F64(&vals_ll),
            &gv_spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let ctrl_msg = make_test_grib2_msg(
            0,
            0,
            20240101,
            0,
            200,
            0,
            &vals_ll,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        );
        let mut b_bytes = Vec::with_capacity(gv_msg.len() + ctrl_msg.len());
        b_bytes.extend_from_slice(&gv_msg);
        b_bytes.extend_from_slice(&ctrl_msg);

        let file_a = dir.path.join("a_interner_seed.grib2");
        let file_b = dir.path.join("b_unstructured_gv.grib2");
        fs::write(&file_a, &a_bytes).unwrap();
        fs::write(&file_b, &b_bytes).unwrap();

        let scan = scan_files_filter_headers(
            &[file_a.clone(), file_b.clone()],
            reg,
            false,
            false,
            Some(2),
        )
        .unwrap();
        let gv_scanned = scan
            .messages
            .iter()
            .find(|m| m.keys.uuid_of_hgrid.is_some())
            .expect("scanned unstructured message");
        assert_eq!(
            scan.interner
                .resolve(gv_scanned.keys.uuid_of_hgrid.unwrap()),
            h_hex
        );
        assert_eq!(
            scan.interner
                .resolve(gv_scanned.keys.uuid_of_vgrid.unwrap()),
            v_hex
        );

        let tpl_path = dir.path.join("matched_[uuidOfHGrid]_[uuidOfVGrid].grib2");
        let rules = format!(
            "if (uuidOfHGrid == \"{h_hex}\" && uuidOfVGrid == \"{v_hex}\") {{\n\
               write \"{}\";\n\
             }}",
            rule_path_str(&tpl_path)
        );
        let rep = filter_grib_files(
            &[file_a.clone(), file_b.clone()],
            Some(&rules),
            &FilterConfig {
                workers: Some(2),
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep.total_messages, 6);
        assert_eq!(rep.matched_messages, 1);
        assert_eq!(rep.written_messages, 1);

        let expected_tpl = dir.path.join(format!("matched_{h_hex}_{v_hex}.grib2"));
        assert!(expected_tpl.exists());
        assert_eq!(rep.output_files, vec![expected_tpl.clone()]);

        let gf_tpl = GribFile::from_bytes(fs::read(&expected_tpl).unwrap());
        let metas_tpl = gf_tpl.resolve_all_meta(reg, false, false);
        assert_eq!(metas_tpl.len(), 1);
        assert_eq!(
            metas_tpl[0]
                .gen_vert_height_coords
                .as_ref()
                .map(|gv| gv.uuid_hex())
                .as_deref(),
            Some(v_hex.as_str())
        );

        let where_out = dir.path.join("where_ccsds.grib2");
        let rep_where = filter_grib_files(
            &[file_a.clone(), file_b.clone()],
            None,
            &FilterConfig {
                where_clauses: vec![
                    WhereClause::eq("uuidOfHGrid", h_hex.as_str()),
                    WhereClause::eq("uuidOfVGrid", v_hex.as_str()),
                ],
                output_template: Some(where_out.display().to_string()),
                packing: Some("grid_ccsds".to_string()),
                workers: Some(2),
                ..Default::default()
            },
            reg,
        )
        .unwrap();
        assert_eq!(rep_where.written_messages, 1);
        let insp_where = inspect_grib_headers(&where_out, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_where.records[0].packing_type, "grid_ccsds");

        let repack_out = dir.path.join("repacked_multi.grib2");
        let rep_repack = repack_grib_files_with_sets_and_progress(
            &[file_a, file_b],
            &repack_out,
            &RepackConfig {
                workers: Some(2),
                ..Default::default()
            },
            &[("centre".to_string(), FilterValue::Int(98))],
            reg,
            None,
        )
        .unwrap();
        assert_eq!(rep_repack.written_messages, 6);
        let gf_rep = GribFile::from_bytes(fs::read(&repack_out).unwrap());
        let metas_rep = gf_rep.resolve_all_meta(reg, false, false);
        assert_eq!(metas_rep.len(), 6);
        assert!(metas_rep.iter().any(|m| m
            .gen_vert_height_coords
            .as_ref()
            .map(|gv| gv.uuid_hex())
            == Some(v_hex.clone())));
    }

    #[test]
    fn filter_typeoflevel_surface_layer_and_general_vertical_transitions() {
        let reg = Registry::global();
        let dir = TempDir::new("gribx_filter_tol_surfaces");

        let spec = Grib2EncodeSpec {
            grid: GridSpec::RegularLl {
                ni: 2,
                nj: 2,
                lat_first: 1.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 1.0,
                di: None,
                dj: None,
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            type_of_first_fixed_surface: 100,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(50000),
            type_of_second_fixed_surface: 255,
            ..Default::default()
        };
        let vals = [250.0_f64, 251.0, 252.0, 253.0];
        let raw = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let src = dir.path.join("in_500hpa.grib2");
        fs::write(&src, &raw).unwrap();

        // 1. Valueless single surfaces clear sf1/sv1 and reset t2..sv2 to missing.
        for (tol, expected_t1) in [
            ("surface", 1u8),
            ("cloudBase", 2u8),
            ("meanSea", 101u8),
            ("atmosphere", 10u8),
        ] {
            let out = dir.path.join(format!("{tol}.grib2"));
            let rules = format!("set typeOfLevel = \"{tol}\";\nwrite \"{}\";", out.display());
            filter_grib_file(&src, Some(&rules), &FilterConfig::default(), reg).unwrap();
            let bytes = fs::read(&out).unwrap();
            let gf = GribFile::from_bytes(bytes.clone());
            let s4 = gf.submessages()[0].sections[4].unwrap().slice(&bytes);
            assert_eq!(s4[22], expected_t1, "{tol} t1");
            assert_eq!(s4[23], 0xff, "{tol} sf1");
            assert_eq!(&s4[24..28], &[0xff; 4], "{tol} sv1");
            assert_eq!(s4[28], 255, "{tol} t2");
            assert_eq!(s4[29], 0xff, "{tol} sf2");
            assert_eq!(&s4[30..34], &[0xff; 4], "{tol} sv2");
            let meta = gf.resolve_all_meta(reg, false, false).remove(0);
            assert_eq!(meta.resolved.type_of_level, tol);
            assert_eq!(meta.resolved.level, 0.0);
        }

        // 2. Dual valueless surface ("entireAtmosphere") sets t1=1, t2=8 and clears both sf/sv.
        let out_ea = dir.path.join("entire_atmo.grib2");
        let rules_ea = format!(
            "set typeOfLevel = \"entireAtmosphere\";\nwrite \"{}\";",
            out_ea.display()
        );
        filter_grib_file(&src, Some(&rules_ea), &FilterConfig::default(), reg).unwrap();
        let bytes_ea = fs::read(&out_ea).unwrap();
        let gf_ea = GribFile::from_bytes(bytes_ea.clone());
        let s4_ea = gf_ea.submessages()[0].sections[4].unwrap().slice(&bytes_ea);
        assert_eq!(s4_ea[22], 1);
        assert_eq!(s4_ea[23], 0xff);
        assert_eq!(&s4_ea[24..28], &[0xff; 4]);
        assert_eq!(s4_ea[28], 8);
        assert_eq!(s4_ea[29], 0xff);
        assert_eq!(&s4_ea[30..34], &[0xff; 4]);
        assert_eq!(
            gf_ea.resolve_all_meta(reg, false, false)[0]
                .resolved
                .type_of_level,
            "entireAtmosphere"
        );

        // 3. Layer surfaces set both t1 and t2 and allow set bottomLevel in one or two passes.
        for (tol, expected_code) in [
            ("depthBelowLandLayer", 106u8),
            ("isobaricLayer", 100u8),
            ("hybridLayer", 105u8),
            ("oceanModelLayer", 168u8),
            ("snowLayer", 114u8),
            ("soilLayer", 151u8),
            ("seaIceLayer", 152u8),
        ] {
            let out_bare = dir.path.join(format!("{tol}_bare.grib2"));
            let rules_bare = format!(
                "set typeOfLevel = \"{tol}\";\nwrite \"{}\";",
                out_bare.display()
            );
            filter_grib_file(&src, Some(&rules_bare), &FilterConfig::default(), reg).unwrap();
            let b_bare = fs::read(&out_bare).unwrap();
            let gf_bare = GribFile::from_bytes(b_bare.clone());
            let s4_bare = gf_bare.submessages()[0].sections[4].unwrap().slice(&b_bare);
            assert_eq!(s4_bare[22], expected_code, "{tol} t1");
            assert_eq!(s4_bare[28], expected_code, "{tol} t2");
            assert_eq!(s4_bare[29], 0xff, "{tol} sf2 cleared");
            assert_eq!(&s4_bare[30..34], &[0xff; 4], "{tol} sv2 cleared");
            assert_eq!(
                gf_bare.resolve_all_meta(reg, false, false)[0]
                    .resolved
                    .type_of_level,
                tol
            );

            // Second pass: set bottomLevel on a layer whose sf2/sv2 were missing must succeed.
            let out_bot2 = dir.path.join(format!("{tol}_bot2.grib2"));
            let rules_bot2 = format!(
                "set topLevel = 1;\nset bottomLevel = 7;\nwrite \"{}\";",
                out_bot2.display()
            );
            filter_grib_file(&out_bare, Some(&rules_bot2), &FilterConfig::default(), reg).unwrap();
            let meta_bot2 = GribFile::from_bytes(fs::read(&out_bot2).unwrap())
                .resolve_all_meta(reg, false, false)
                .remove(0);
            assert_eq!(meta_bot2.top_level, 1.0, "{tol} two-pass topLevel");
            assert_eq!(meta_bot2.bottom_level, 7.0, "{tol} two-pass bottomLevel");

            // Single pass: set typeOfLevel + topLevel + bottomLevel together.
            let out_one = dir.path.join(format!("{tol}_one.grib2"));
            let rules_one = format!(
                "set typeOfLevel = \"{tol}\";\nset topLevel = 2;\nset bottomLevel = 9;\nwrite \"{}\";",
                out_one.display()
            );
            filter_grib_file(&src, Some(&rules_one), &FilterConfig::default(), reg).unwrap();
            let meta_one = GribFile::from_bytes(fs::read(&out_one).unwrap())
                .resolve_all_meta(reg, false, false)
                .remove(0);
            assert_eq!(meta_one.resolved.type_of_level, tol);
            assert_eq!(meta_one.top_level, 2.0, "{tol} one-pass topLevel");
            assert_eq!(meta_one.bottom_level, 9.0, "{tol} one-pass bottomLevel");
        }

        // 4. generalVertical / generalVerticalLayer resize Section 4 (+/-24B) & Section 0 total length.
        let out_gv = dir.path.join("gv.grib2");
        let rules_gv = format!(
            "set typeOfLevel = \"generalVertical\";\nset level = 12;\nwrite \"{}\";",
            out_gv.display()
        );
        filter_grib_file(&src, Some(&rules_gv), &FilterConfig::default(), reg).unwrap();
        let bytes_gv = fs::read(&out_gv).unwrap();
        assert_eq!(bytes_gv.len(), raw.len() + 24);
        assert!(crate::validate::validate_grib_bytes(&bytes_gv, "<gv>", true).valid);
        let gf_gv = GribFile::from_bytes(bytes_gv.clone());
        let s4_gv = gf_gv.submessages()[0].sections[4].unwrap().slice(&bytes_gv);
        assert_eq!(s4_gv.len(), 58);
        assert_eq!(u16_be(&s4_gv[5..7]), 6);
        assert_eq!(s4_gv[22], 150);
        let meta_gv = gf_gv.resolve_all_meta(reg, false, false).remove(0);
        assert_eq!(meta_gv.resolved.type_of_level, "generalVertical");
        assert_eq!(meta_gv.resolved.level, 12.0);

        // Transitioning back out of generalVertical to surface strips the 24-byte tail & works with repack.
        let out_sfc_repack = dir.path.join("sfc_from_gv.grib2");
        let rules_back = format!(
            "set typeOfLevel = \"surface\";\nset packingType = \"grid_ieee\";\nwrite \"{}\";",
            out_sfc_repack.display()
        );
        filter_grib_file(&out_gv, Some(&rules_back), &FilterConfig::default(), reg).unwrap();
        let bytes_back = fs::read(&out_sfc_repack).unwrap();
        assert!(crate::validate::validate_grib_bytes(&bytes_back, "<back>", true).valid);
        let gf_back = GribFile::from_bytes(bytes_back.clone());
        let s4_back = gf_back.submessages()[0].sections[4]
            .unwrap()
            .slice(&bytes_back);
        assert_eq!(s4_back.len(), 34);
        assert_eq!(u16_be(&s4_back[5..7]), 0);
        assert_eq!(s4_back[22], 1);
        assert_eq!(s4_back[23], 0xff);
        assert_eq!(s4_back[28], 255);

        // generalVerticalLayer sets both surfaces to 150 and appends NV=6 tail.
        let out_gvl = dir.path.join("gvl.grib2");
        let rules_gvl = format!(
            "set typeOfLevel = \"generalVerticalLayer\";\nset topLevel = 5;\nset bottomLevel = 6;\nwrite \"{}\";",
            out_gvl.display()
        );
        filter_grib_file(&src, Some(&rules_gvl), &FilterConfig::default(), reg).unwrap();
        let bytes_gvl = fs::read(&out_gvl).unwrap();
        assert_eq!(bytes_gvl.len(), raw.len() + 24);
        assert!(crate::validate::validate_grib_bytes(&bytes_gvl, "<gvl>", true).valid);
        let meta_gvl = GribFile::from_bytes(bytes_gvl)
            .resolve_all_meta(reg, false, false)
            .remove(0);
        assert_eq!(meta_gvl.resolved.type_of_level, "generalVerticalLayer");
        assert_eq!(meta_gvl.top_level, 5.0);
        assert_eq!(meta_gvl.bottom_level, 6.0);

        // 5. Unknown typeOfLevel fails explicitly instead of silently no-oping.
        let out_bad = dir.path.join("bad_tol.grib2");
        let rules_bad = format!(
            "set typeOfLevel = \"nonExistentSurface\";\nwrite \"{}\";",
            out_bad.display()
        );
        let err = filter_grib_file(&src, Some(&rules_bad), &FilterConfig::default(), reg)
            .expect_err("unknown typeOfLevel must error");
        assert!(matches!(err, FilterError::Unsupported { .. }));
    }

    #[test]
    fn filter_statistical_step_start_step_end_step_mutations() {
        let dir = TempDir::new("filter_stat_step_decoupled");
        let reg = Registry::global();
        let vals = [1.0_f64, 2.0, 3.0, 4.0];

        // 1. GRIB2 PDT 4.8 [0..6]
        let spec_stat = make_stat_test_grib2_spec(2026, 3, 1, Some(6), 0);
        let raw_g2_stat = encode_grib2_message(
            &vals[..],
            &spec_stat,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let src_g2_stat = dir.path.join("g2_stat.grib2");
        fs::write(&src_g2_stat, &raw_g2_stat).unwrap();

        // set step = 9 -> forecastTime=0, lengthOfTimeRange=9, startStep=0, endStep=9
        let out_g2_step = dir.path.join("g2_stat_step.grib2");
        let rep_step = filter_grib_file(
            &src_g2_stat,
            Some(&format!(
                "set step = 9;\nprint \"[step]|[startStep]|[endStep]|[validityDate]|[validityTime]\";\nwrite \"{}\";",
                out_g2_step.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_step.printed, vec!["0-9|0|9|20260301|0900"]);
        let b_g2_step = fs::read(&out_g2_step).unwrap();
        let s4_g2_step = GribFile::from_bytes(b_g2_step.clone()).submessages()[0].sections[4]
            .unwrap()
            .slice(&b_g2_step);
        assert_eq!(signed4(&s4_g2_step[18..22]), 0);
        assert_eq!(u32_be(&s4_g2_step[49..53]), 9);
        let insp_g2_step =
            inspect_grib_headers(&out_g2_step, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_g2_step.records[0].start_step, Some(0));
        assert_eq!(insp_g2_step.records[0].end_step, Some(9));
        assert_eq!(insp_g2_step.records[0].step, "0-9");

        // set startStep = 3 -> forecastTime=3, lengthOfTimeRange=3, startStep=3, endStep=6
        let out_g2_start = dir.path.join("g2_stat_start.grib2");
        let rep_start = filter_grib_file(
            &src_g2_stat,
            Some(&format!(
                "set startStep = 3;\nprint \"[step]|[startStep]|[endStep]|[validityDate]|[validityTime]\";\nwrite \"{}\";",
                out_g2_start.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_start.printed, vec!["3-6|3|6|20260301|0600"]);
        let b_g2_start = fs::read(&out_g2_start).unwrap();
        let s4_g2_start = GribFile::from_bytes(b_g2_start.clone()).submessages()[0].sections[4]
            .unwrap()
            .slice(&b_g2_start);
        assert_eq!(signed4(&s4_g2_start[18..22]), 3);
        assert_eq!(u32_be(&s4_g2_start[49..53]), 3);
        let insp_g2_start =
            inspect_grib_headers(&out_g2_start, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_g2_start.records[0].start_step, Some(3));
        assert_eq!(insp_g2_start.records[0].end_step, Some(6));
        assert_eq!(insp_g2_start.records[0].step, "3-6");

        // startStep > endStep must fail cleanly
        let err_g2_bad = filter_grib_file(
            &src_g2_stat,
            Some(&format!(
                "set startStep = 9;\nwrite \"{}\";",
                dir.path.join("g2_bad.grib2").display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(matches!(err_g2_bad, FilterError::InvalidConfig { .. }));

        // 2. GRIB2 PDT 4.0 instantaneous: set startStep = 3 sets forecastTime=3, startStep=3, endStep=3
        let spec_inst = Grib2EncodeSpec {
            forecast_time: 6,
            statistical: None,
            ..spec_stat.clone()
        };
        let raw_g2_inst = encode_grib2_message(
            &vals[..],
            &spec_inst,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let src_g2_inst = dir.path.join("g2_inst.grib2");
        let out_g2_inst = dir.path.join("g2_inst_out.grib2");
        fs::write(&src_g2_inst, &raw_g2_inst).unwrap();
        filter_grib_file(
            &src_g2_inst,
            Some(&format!(
                "set startStep = 3;\nwrite \"{}\";",
                out_g2_inst.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        let insp_g2_inst =
            inspect_grib_headers(&out_g2_inst, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_g2_inst.records[0].start_step, Some(3));
        assert_eq!(insp_g2_inst.records[0].end_step, Some(3));
        assert_eq!(insp_g2_inst.records[0].step, "3");

        // 3. GRIB1 TRI=4 [0..6]
        let g1_stat = Grib1EncodeSpec {
            grid: spec_stat.grid.clone(),
            centre: 98,
            table2_version: 128,
            indicator_of_parameter: 228,
            indicator_of_type_of_level: 1,
            p1: 0,
            p2: 6,
            time_range_indicator: 4,
            ..Default::default()
        };
        let raw_g1_stat = encode_grib1_message(InputValues::F64(&vals), &g1_stat, 16, 0).unwrap();
        let src_g1_stat = dir.path.join("g1_stat.grib1");
        fs::write(&src_g1_stat, &raw_g1_stat).unwrap();

        let out_g1_step = dir.path.join("g1_stat_step.grib1");
        let rep_g1_step = filter_grib_file(
            &src_g1_stat,
            Some(&format!(
                "set step = 9;\nprint \"[step]|[startStep]|[endStep]\";\nwrite \"{}\";",
                out_g1_step.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_g1_step.printed, vec!["0-9|0|9"]);
        let b_g1_step = fs::read(&out_g1_step).unwrap();
        let s1_g1_step = GribFile::from_bytes(b_g1_step.clone()).submessages()[0].sections[1]
            .unwrap()
            .slice(&b_g1_step);
        assert_eq!(s1_g1_step[18], 0);
        assert_eq!(s1_g1_step[19], 9);

        let out_g1_start = dir.path.join("g1_stat_start.grib1");
        let rep_g1_start = filter_grib_file(
            &src_g1_stat,
            Some(&format!(
                "set startStep = 3;\nprint \"[step]|[startStep]|[endStep]\";\nwrite \"{}\";",
                out_g1_start.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_g1_start.printed, vec!["3-6|3|6"]);
        let b_g1_start = fs::read(&out_g1_start).unwrap();
        let s1_g1_start = GribFile::from_bytes(b_g1_start.clone()).submessages()[0].sections[1]
            .unwrap()
            .slice(&b_g1_start);
        assert_eq!(s1_g1_start[18], 3);
        assert_eq!(s1_g1_start[19], 6);

        let err_g1_bad = filter_grib_file(
            &src_g1_stat,
            Some(&format!(
                "set startStep = 9;\nwrite \"{}\";",
                dir.path.join("g1_bad.grib1").display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(matches!(err_g1_bad, FilterError::InvalidConfig { .. }));

        // 4. GRIB1 TRI=0 instantaneous: set startStep = 3 sets P1=3, P2=0
        let mut g1_inst = g1_stat.clone();
        g1_inst.p1 = 6;
        g1_inst.p2 = 0;
        g1_inst.time_range_indicator = 0;
        let raw_g1_inst = encode_grib1_message(InputValues::F64(&vals), &g1_inst, 16, 0).unwrap();
        let src_g1_inst = dir.path.join("g1_inst.grib1");
        let out_g1_inst = dir.path.join("g1_inst_out.grib1");
        fs::write(&src_g1_inst, &raw_g1_inst).unwrap();
        filter_grib_file(
            &src_g1_inst,
            Some(&format!(
                "set startStep = 3;\nwrite \"{}\";",
                out_g1_inst.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        let b_g1_inst = fs::read(&out_g1_inst).unwrap();
        let s1_g1_inst = GribFile::from_bytes(b_g1_inst.clone()).submessages()[0].sections[1]
            .unwrap()
            .slice(&b_g1_inst);
        assert_eq!(s1_g1_inst[18], 3);
        assert_eq!(s1_g1_inst[19], 0);
    }

    #[test]
    fn filter_statistical_step_type_instant_chains_and_subhourly_ranges() {
        use crate::encode::sections::StatisticalSpec;

        let dir = TempDir::new("filter_stat_instant_subhourly");
        let reg = Registry::global();
        let vals = [1.0_f64, 2.0, 3.0, 4.0];

        // 1. PDT 4.8 with typeOfStatisticalProcessing = 255 (stepType == "instant")
        let mut spec_255 = make_stat_test_grib2_spec(2026, 3, 1, Some(6), 0);
        spec_255.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: 255,
            end_step: 6,
            type_of_time_increment: 2,
        });
        let raw_255 = encode_grib2_message(
            &vals[..],
            &spec_255,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let src_255 = dir.path.join("pdt8_255.grib2");
        fs::write(&src_255, &raw_255).unwrap();

        // Chained set startStep = 6; set endStep = 9; must stay statistical [6..9]
        let out_chain_end = dir.path.join("pdt8_255_chain_end.grib2");
        let rep_chain_end = filter_grib_file(
            &src_255,
            Some(&format!(
                "set startStep = 6;\nset endStep = 9;\nprint \"[step]|[startStep]|[endStep]\";\nwrite \"{}\";",
                out_chain_end.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_chain_end.printed, vec!["6-9|6|9"]);
        let insp_chain_end =
            inspect_grib_headers(&out_chain_end, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_chain_end.records[0].start_step, Some(6));
        assert_eq!(insp_chain_end.records[0].end_step, Some(9));
        assert_eq!(insp_chain_end.records[0].step, "6-9");

        // Chained set startStep = 6; set startStep = 3; must preserve endStep = 6 -> [3..6]
        let out_chain_start = dir.path.join("pdt8_255_chain_start.grib2");
        let rep_chain_start = filter_grib_file(
            &src_255,
            Some(&format!(
                "set startStep = 6;\nset startStep = 3;\nprint \"[step]|[startStep]|[endStep]\";\nwrite \"{}\";",
                out_chain_start.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_chain_start.printed, vec!["3-6|3|6"]);
        let insp_chain_start =
            inspect_grib_headers(&out_chain_start, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_chain_start.records[0].start_step, Some(3));
        assert_eq!(insp_chain_start.records[0].end_step, Some(6));
        assert_eq!(insp_chain_start.records[0].step, "3-6");

        // 2. Sub-hourly statistical range 30m-120m (PDT 4.8 with minute units)
        let base_stat = encode_grib2_message(
            &vals[..],
            &make_stat_test_grib2_spec(2026, 3, 1, Some(2), 0),
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let sub_30_120 = {
            let mut buf = base_stat;
            let s4_span = GribFile::from_bytes(buf.clone()).submessages()[0].sections[4].unwrap();
            let s4 = &mut buf[s4_span.offset..s4_span.offset + s4_span.len];
            s4[17] = 0; // forecastTime unit = minutes
            s4[18..22].copy_from_slice(&30i32.to_be_bytes());
            s4[48] = 0; // lengthOfTimeRange unit = minutes
            s4[49..53].copy_from_slice(&90u32.to_be_bytes());
            buf
        };
        let src_sub = dir.path.join("pdt8_30m_120m.grib2");
        fs::write(&src_sub, &sub_30_120).unwrap();

        // Inverted sub-hourly bounds must fail in EvalExecState before write
        let err_end0 = filter_grib_file(
            &src_sub,
            Some(&format!(
                "set endStep = 0;\nwrite \"{}\";",
                dir.path.join("sub_bad_end0.grib2").display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(matches!(err_end0, FilterError::InvalidConfig { .. }));

        let err_start3 = filter_grib_file(
            &src_sub,
            Some(&format!(
                "set startStep = 3;\nwrite \"{}\";",
                dir.path.join("sub_bad_start3.grib2").display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap_err();
        assert!(matches!(err_start3, FilterError::InvalidConfig { .. }));

        // set step = 9 on 30m-120m -> 30m-540m
        let out_sub_step = dir.path.join("pdt8_sub_step9.grib2");
        let rep_sub_step = filter_grib_file(
            &src_sub,
            Some(&format!(
                "set step = 9;\nprint \"[step]|[startStep]|[endStep]|[validityDate]|[validityTime]\";\nwrite \"{}\";",
                out_sub_step.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(
            rep_sub_step.printed,
            vec!["30m-540m|30m|540m|20260301|0900"]
        );
        let insp_sub_step =
            inspect_grib_headers(&out_sub_step, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_sub_step.records[0].step, "30m-540m");

        // set startStep = 1 on 30m-120m -> 1-2
        let out_sub_start = dir.path.join("pdt8_sub_start1.grib2");
        let rep_sub_start = filter_grib_file(
            &src_sub,
            Some(&format!(
                "set startStep = 1;\nprint \"[step]|[startStep]|[endStep]|[validityDate]|[validityTime]\";\nwrite \"{}\";",
                out_sub_start.display()
            )),
            &FilterConfig::default(),
            reg,
        )
        .unwrap();
        assert_eq!(rep_sub_start.printed, vec!["1-2|1|2|20260301|0200"]);
        let insp_sub_start =
            inspect_grib_headers(&out_sub_start, &InspectOptions::default(), reg).unwrap();
        assert_eq!(insp_sub_start.records[0].start_step, Some(1));
        assert_eq!(insp_sub_start.records[0].end_step, Some(2));
        assert_eq!(insp_sub_start.records[0].step, "1-2");
    }

    #[test]
    fn filter_cross_surface_param_mutations_and_unknown_param_centre_errors() {
        let dir = TempDir::new("cross_surface_and_errors");
        let reg = Registry::global();
        let vals = vec![280.0_f64; 6];
        let grid = GridSpec::RegularLl {
            ni: 3,
            nj: 2,
            lat_first: 10.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 10.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };

        let mut pl_spec = Grib2EncodeSpec::default();
        pl_spec.grid = grid.clone();
        pl_spec.centre = 98;
        pl_spec.type_of_first_fixed_surface = 100;
        pl_spec.scale_factor_of_first_fixed_surface = Some(0);
        pl_spec.scaled_value_of_first_fixed_surface = Some(50000);
        let pl_raw = encode_grib2_message(
            InputValues::F64(&vals),
            &pl_spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let pl_src = dir.path.join("pl.grib2");
        fs::write(&pl_src, &pl_raw).unwrap();

        let mut sfc_spec = Grib2EncodeSpec::default();
        sfc_spec.grid = grid.clone();
        sfc_spec.centre = 98;
        sfc_spec.type_of_first_fixed_surface = 1;
        sfc_spec.scale_factor_of_first_fixed_surface = None;
        sfc_spec.scaled_value_of_first_fixed_surface = None;
        let sfc_raw = encode_grib2_message(
            InputValues::F64(&vals),
            &sfc_spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let sfc_src = dir.path.join("sfc.grib2");
        fs::write(&sfc_src, &sfc_raw).unwrap();

        // 1. Cross-surface 2t / paramId=167 / 10u / paramId=165 / msl / paramId=151
        for (src_path, tag) in [(&pl_src, "pl"), (&sfc_src, "sfc")] {
            for (label, rule_stmt, exp_sn, exp_pid, exp_tol, exp_lvl) in [
                (
                    "sn_2t",
                    "set shortName = \"2t\";",
                    "2t",
                    167,
                    "heightAboveGround",
                    2.0,
                ),
                (
                    "pid_167",
                    "set paramId = 167;",
                    "2t",
                    167,
                    "heightAboveGround",
                    2.0,
                ),
                (
                    "sn_10u",
                    "set shortName = \"10u\";",
                    "10u",
                    165,
                    "heightAboveGround",
                    10.0,
                ),
                (
                    "pid_165",
                    "set paramId = 165;",
                    "10u",
                    165,
                    "heightAboveGround",
                    10.0,
                ),
                (
                    "sn_msl",
                    "set shortName = \"msl\";",
                    "msl",
                    151,
                    "meanSea",
                    0.0,
                ),
                ("pid_151", "set paramId = 151;", "msl", 151, "meanSea", 0.0),
                (
                    "sn_t",
                    "set shortName = \"t\";",
                    "t",
                    130,
                    if tag == "pl" {
                        "isobaricInhPa"
                    } else {
                        "surface"
                    },
                    if tag == "pl" { 500.0 } else { 0.0 },
                ),
            ] {
                let out = dir.path.join(format!("{tag}_{label}.grib2"));
                let rules = format!(
                    "{rule_stmt}\nprint \"[shortName]|[paramId]|[typeOfLevel]|[level]\";\nwrite \"{}\";",
                    out.display()
                );
                let rep = filter_grib_file(src_path, Some(&rules), &FilterConfig::default(), reg)
                    .unwrap();
                assert_eq!(
                    rep.printed,
                    vec![format!("{exp_sn}|{exp_pid}|{exp_tol}|{exp_lvl}")],
                    "{tag}/{label}"
                );
                let insp = inspect_grib_headers(&out, &InspectOptions::default(), reg).unwrap();
                assert_eq!(insp.records[0].short_name, exp_sn, "{tag}/{label}");
                assert_eq!(insp.records[0].param_id, exp_pid, "{tag}/{label}");
                assert_eq!(insp.records[0].type_of_level, exp_tol, "{tag}/{label}");
                assert_eq!(insp.records[0].level, exp_lvl, "{tag}/{label}");
            }

            let rep_out = dir.path.join(format!("{tag}_repack_2t.grib2"));
            repack_grib_files_with_sets_and_progress(
                std::slice::from_ref(src_path),
                &rep_out,
                &RepackConfig::default(),
                &[("shortName".to_string(), FilterValue::Str("2t".to_string()))],
                reg,
                None,
            )
            .unwrap();
            let insp_rep = inspect_grib_headers(&rep_out, &InspectOptions::default(), reg).unwrap();
            assert_eq!(insp_rep.records[0].short_name, "2t");
            assert_eq!(insp_rep.records[0].param_id, 167);
            assert_eq!(insp_rep.records[0].type_of_level, "heightAboveGround");
            assert_eq!(insp_rep.records[0].level, 2.0);
        }

        // 2. Layer (depthBelowLandLayer 0..28) -> single-surface 2t and msl clears t2/sf2/sv2
        let mut layer_spec = Grib2EncodeSpec::default();
        layer_spec.grid = grid.clone();
        layer_spec.centre = 98;
        layer_spec.type_of_first_fixed_surface = 106;
        layer_spec.scale_factor_of_first_fixed_surface = Some(0);
        layer_spec.scaled_value_of_first_fixed_surface = Some(0);
        layer_spec.type_of_second_fixed_surface = 106;
        layer_spec.scale_factor_of_second_fixed_surface = Some(0);
        layer_spec.scaled_value_of_second_fixed_surface = Some(28);
        let layer_raw = encode_grib2_message(
            InputValues::F64(&vals),
            &layer_spec,
            PackingSpec::Ieee { precision: 1 },
        )
        .unwrap();
        let layer_src = dir.path.join("layer.grib2");
        fs::write(&layer_src, &layer_raw).unwrap();

        for (sn_target, exp_pid, exp_tol, exp_lvl, exp_t1, exp_sf1, exp_sv1) in [
            ("2t", 167, "heightAboveGround", 2.0, 103u8, 0u8, 2u32),
            ("msl", 151, "meanSea", 0.0, 101u8, 0xffu8, 0xffff_ffffu32),
        ] {
            let out_layer = dir.path.join(format!("layer_to_{sn_target}.grib2"));
            let rules_layer = format!(
                "set shortName = \"{sn_target}\";\nprint \"[shortName]|[paramId]|[typeOfLevel]|[level]|[bottomLevel]\";\nwrite \"{}\";",
                out_layer.display()
            );
            let rep_layer = filter_grib_file(
                &layer_src,
                Some(&rules_layer),
                &FilterConfig::default(),
                reg,
            )
            .unwrap();
            assert_eq!(
                rep_layer.printed,
                vec![format!("{sn_target}|{exp_pid}|{exp_tol}|{exp_lvl}|missing")],
            );
            let out_bytes = fs::read(&out_layer).unwrap();
            let subs = scan_bytes(&out_bytes);
            let s4 = subs[0].sections[4].unwrap().slice(&out_bytes);
            assert_eq!(s4[22], exp_t1);
            assert_eq!(s4[23], exp_sf1);
            assert_eq!(u32_be(&s4[24..28]), exp_sv1);
            assert_eq!(s4[28], 255);
            assert_eq!(s4[29], 0xff);
            assert_eq!(u32_be(&s4[30..34]), 0xffff_ffff);
            let insp = inspect_grib_headers(&out_layer, &InspectOptions::default(), reg).unwrap();
            assert_eq!(insp.records[0].short_name, sn_target);
            assert_eq!(insp.records[0].param_id, exp_pid);
            assert_eq!(insp.records[0].type_of_level, exp_tol);
            assert_eq!(insp.records[0].level, exp_lvl);
        }

        // 3. Unknown shortName / paramId / centre must fail in BOTH GRIB2 and GRIB1
        let mut g1 = Grib1EncodeSpec::default();
        g1.grid = grid;
        g1.centre = 98;
        g1.table2_version = 128;
        g1.indicator_of_parameter = 130;
        g1.indicator_of_type_of_level = 100;
        g1.level = 500;
        let g1_raw = encode_grib1_message(InputValues::F64(&vals), &g1, 16, 0).unwrap();
        let g1_src = dir.path.join("g1.grib1");
        fs::write(&g1_src, &g1_raw).unwrap();

        for (src_path, ed_tag) in [(&pl_src, "grib2"), (&g1_src, "grib1")] {
            for (k, v, tag) in [
                ("shortName", FilterValue::Str("bogus_xyz".to_string()), "sn"),
                ("paramId", FilterValue::Int(999_999_999), "pid"),
                ("centre", FilterValue::Str("bogus_ctr".to_string()), "ctr"),
            ] {
                let never = dir.path.join(format!("never_{ed_tag}_{tag}.grib"));
                let cfg = FilterConfig {
                    set_keys: vec![(k.to_string(), v.clone())],
                    output_template: Some(never.display().to_string()),
                    ..Default::default()
                };
                let err = filter_grib_file(src_path, None, &cfg, reg).unwrap_err();
                assert!(
                    matches!(err, FilterError::Unsupported { .. }),
                    "expected Unsupported for {ed_tag} {k}={v:?}, got {err:?}"
                );
                assert!(!never.exists());

                let rep_never = dir.path.join(format!("rep_never_{ed_tag}_{tag}.grib"));
                let rep_err = repack_grib_files_with_sets_and_progress(
                    std::slice::from_ref(src_path),
                    &rep_never,
                    &RepackConfig::default(),
                    &[(k.to_string(), v)],
                    reg,
                    None,
                )
                .unwrap_err();
                assert!(
                    matches!(rep_err, FilterError::Unsupported { .. }),
                    "expected Unsupported on repack for {ed_tag} {k}, got {rep_err:?}"
                );
                assert!(!rep_never.exists());
            }
        }
    }

    #[test]
    fn compare_files_with_progress_emits_per_message_and_final_events() {
        let dir = TempDir::new("cmp_progress");
        let reg = gribx_registry::Registry::global();
        let grid = GridSpec::RegularLl {
            ni: 2,
            nj: 2,
            lat_first: 1.0,
            lat_last: 0.0,
            lon_first: 0.0,
            lon_last: 1.0,
            di: Some(1.0),
            dj: Some(1.0),
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let meta = Grib2EncodeSpec {
            grid,
            discipline: 0,
            parameter_category: 0,
            parameter_number: 0,
            type_of_first_fixed_surface: 100,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(50_000),
            ..Default::default()
        };
        let vals = [270.0_f64, 271.0, 272.0, 273.0];
        let msg = encode_grib2_message(
            vals.as_slice(),
            &meta,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let mut two = msg.clone();
        two.extend_from_slice(&msg);
        let p1 = dir.path.join("a.grib2");
        let p2 = dir.path.join("b.grib2");
        fs::write(&p1, &two).unwrap();
        fs::write(&p2, &two).unwrap();

        let mut events = Vec::new();
        let mut cb = |ev: crate::progress::WriteProgress| {
            events.push(ev);
            Ok(())
        };
        let rep = compare_grib_files_with_progress(
            &p1,
            &p2,
            &CompareConfig::default(),
            reg,
            Some(ProgressTarget::Callback(&mut cb)),
        )
        .unwrap();
        assert!(rep.is_equal);
        assert_eq!(rep.compared_count, 2);
        assert!(events.len() >= 2);
        let last = events.last().unwrap();
        assert!(last.done);
        assert_eq!(last.messages_done, 2);
        assert_eq!(last.messages_total, Some(2));
    }

    #[test]
    fn grib1_matrix_compare_and_repack_decode_full_matrix() {
        let reg = Registry::global();
        let dir = TempDir::new("matrix_compare_repack");
        let raw_a: Vec<u8> = (1u8..=16u8).collect();
        let mut raw_b = raw_a.clone();
        raw_b[12] = 99;
        let msg_a = crate::test_support::build_grib1_matrix_message(&raw_a, 2, 2);
        let msg_b = crate::test_support::build_grib1_matrix_message(&raw_b, 2, 2);

        let pa = dir.path.join("a.grib1");
        let pa2 = dir.path.join("a2.grib1");
        let pb = dir.path.join("b.grib1");
        let p_out = dir.path.join("repack.grib1");
        fs::write(&pa, &msg_a).unwrap();
        fs::write(&pa2, &msg_a).unwrap();
        fs::write(&pb, &msg_b).unwrap();

        let cmp_cfg = CompareConfig {
            check_values: true,
            ..CompareConfig::default()
        };
        let eq_rep = compare_grib_files(&pa, &pa2, &cmp_cfg, reg).unwrap();
        assert!(eq_rep.is_equal);
        assert_eq!(eq_rep.compared_count, 1);

        let diff_rep = compare_grib_files(&pa, &pb, &cmp_cfg, reg).unwrap();
        assert!(!diff_rep.is_equal);
        assert_eq!(diff_rep.differing_messages.len(), 1);
        assert_eq!(diff_rep.differing_messages[0].value_mismatches, 1);

        // Repack decodes all 16 matrix values cleanly before template grid-point check.
        let repack_err = repack_grib_file(
            &pa,
            &p_out,
            &RepackConfig {
                packing: "grid_simple".to_string(),
                ..RepackConfig::default()
            },
            reg,
        )
        .unwrap_err();
        assert!(
            matches!(
                repack_err,
                FilterError::Encode(EncodeError::GridSizeMismatch {
                    expected: 4,
                    actual: 16
                })
            ),
            "expected GridSizeMismatch after 16-value decode, got: {repack_err:?}"
        );
    }
}
