//! Zero-copy `Mmap` GRIB1 & GRIB2 scanner, stateful multi-field submessage indexer,
//! and full `cfgrib 0.9.15.1` 73-key metadata extractor.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use md5::{Digest, Md5};
use memmap2::Mmap;
#[cfg(unix)]
use memmap2::{Advice, UncheckedAdvice};
use rayon::prelude::*;

use gribx_registry::{
    resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields, Grib2TimeRangeSpec, Registry,
    ResolvedMetadata,
};

use crate::bitstream::{
    signed1_opt, signed4, signed4_opt, u16_be, u24_be, u32_be, u32_opt, u64_be,
};
use crate::error::HeaderError;
use crate::grid::{parse_grib1_grid, parse_grib2_grid, read_grib1_pv, read_grib2_pv, GridInfo};
use crate::pdt_ext::{parse_grib2_satellite_pdt, SatellitePdtInfo};

/// Byte span of one GRIB section inside [`GribFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionSpan {
    pub offset: usize,
    pub len: usize,
}

impl SectionSpan {
    #[inline]
    pub fn slice<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.offset..self.offset + self.len]
    }
}

/// Self-contained byte index for one GRIB1 message or one GRIB2 submessage.
#[derive(Debug, Clone)]
pub struct SubmessageRef {
    pub msg_offset: usize,
    pub msg_len: usize,
    pub sub_index: u32,
    pub edition: u8,
    pub discipline: u8,
    /// `sections[1..=4]` populated for GRIB1; `sections[1..=7]` populated for GRIB2.
    pub sections: [Option<SectionSpan>; 8],
    pub md5_grid_section: [u8; 16],
}

/// Full 73-key `cfgrib`-compatible metadata record for one submessage.
#[derive(Debug, Clone)]
pub struct SubmessageMeta {
    pub resolved: ResolvedMetadata,
    pub grid: GridInfo,
    pub packing_type: String,
    pub bits_per_value: u8,
    pub drt_number: Option<u16>,
    pub missing_value: f64,
    pub md5_grid_section: String,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub direction_number: Option<i64>,
    pub frequency_number: Option<i64>,
    pub number_of_directions: Option<i64>,
    pub number_of_frequencies: Option<i64>,
    pub pv: Option<Arc<[f64]>>,
    pub satellite: Option<SatellitePdtInfo>,
    pub msg_offset: usize,
    pub msg_len: usize,
    pub sub_index: u32,
}

/// Thread-safe borrowed byte buffer backing for zero-copy in-memory `GribFile` instances.
pub trait SharedBytes: Send + Sync {
    fn as_slice(&self) -> &[u8];
}

struct OwnedSharedBytes(Vec<u8>);

impl SharedBytes for OwnedSharedBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

enum Backing {
    Empty,
    Mmap(Mmap),
    Owned(Vec<u8>),
    Shared(Arc<dyn SharedBytes>),
    Chunks(Vec<Arc<dyn SharedBytes>>),
}

/// Memory-mapped or owned GRIB file paired with its scanned submessage table.
pub struct GribFile {
    backing: Backing,
    submessages: Vec<SubmessageRef>,
    skipped_offsets: Vec<usize>,
    submessage_chunks: Vec<u32>,
    submessage_logical_offsets: Vec<usize>,
}

impl GribFile {
    /// Open a GRIB file using zero-copy `mmap` (or `Empty` for 0-byte files) and index all submessages.
    pub fn open(path: &Path) -> Result<Self, HeaderError> {
        Self::open_with_options(path, false)
    }

    /// Open a GRIB file with explicit `skip_corrupted` recovery mode.
    pub fn open_with_options(path: &Path, skip_corrupted: bool) -> Result<Self, HeaderError> {
        let file = File::open(path).map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let meta = file.metadata().map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let backing = if meta.len() == 0 {
            Backing::Empty
        } else {
            // SAFETY: Read-only mapping of an immutable scientific data file.
            let mmap = unsafe { Mmap::map(&file) }.map_err(|source| HeaderError::Io {
                path: path.display().to_string(),
                source,
            })?;
            #[cfg(unix)]
            {
                let _ = mmap.advise(Advice::Random);
            }
            Backing::Mmap(mmap)
        };
        let (submessages, skipped_offsets) =
            scan_bytes_with_mode(backing_bytes(&backing), skip_corrupted);
        Ok(Self {
            backing,
            submessages,
            skipped_offsets,
            submessage_chunks: Vec::new(),
            submessage_logical_offsets: Vec::new(),
        })
    }

    /// Wrap an owned byte vector and index all submessages (used for in-memory tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self::from_bytes_with_options(bytes, false)
    }

    /// Wrap an owned byte vector with explicit `skip_corrupted` recovery mode.
    pub fn from_bytes_with_options(bytes: Vec<u8>, skip_corrupted: bool) -> Self {
        let (submessages, skipped_offsets) = scan_bytes_with_mode(&bytes, skip_corrupted);
        Self {
            backing: Backing::Owned(bytes),
            submessages,
            skipped_offsets,
            submessage_chunks: Vec::new(),
            submessage_logical_offsets: Vec::new(),
        }
    }

    /// Wrap a thread-safe shared byte buffer with zero copies.
    pub fn from_shared_with_options(shared: Arc<dyn SharedBytes>, skip_corrupted: bool) -> Self {
        let (submessages, skipped_offsets) =
            scan_bytes_with_mode(shared.as_slice(), skip_corrupted);
        Self {
            backing: Backing::Shared(shared),
            submessages,
            skipped_offsets,
            submessage_chunks: Vec::new(),
            submessage_logical_offsets: Vec::new(),
        }
    }

    /// Index a logical GRIB byte stream split across multiple shared chunks without
    /// concatenating whole chunks, copying only rare messages that straddle chunk boundaries.
    pub fn from_chunks_with_options(
        chunks: Vec<Arc<dyn SharedBytes>>,
        skip_corrupted: bool,
    ) -> Self {
        let mut chunks_storage = chunks;
        let input_count = chunks_storage.len();
        let (submessages, skipped_offsets, submessage_chunks, submessage_logical_offsets, stitched) = {
            let stream = ChunkStream::new(&chunks_storage[..input_count]);
            scan_chunks_with_mode(&stream, skip_corrupted)
        };
        for buf in stitched {
            chunks_storage.push(Arc::new(OwnedSharedBytes(buf)));
        }
        Self {
            backing: Backing::Chunks(chunks_storage),
            submessages,
            skipped_offsets,
            submessage_chunks,
            submessage_logical_offsets,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        backing_bytes(&self.backing)
    }

    /// Return the backing byte slice containing submessage `index`.
    #[inline]
    pub fn submessage_bytes(&self, index: usize) -> &[u8] {
        match &self.backing {
            Backing::Chunks(chunks) => {
                let chunk_idx = self.submessage_chunks[index] as usize;
                chunks[chunk_idx].as_slice()
            }
            _ => self.as_bytes(),
        }
    }

    /// Return the cumulative logical byte offset of submessage `index` across the full stream.
    #[inline]
    pub fn logical_msg_offset(&self, index: usize) -> usize {
        if let Some(&off) = self.submessage_logical_offsets.get(index) {
            off
        } else {
            self.submessages[index].msg_offset
        }
    }

    /// Lazily read vertical coordinate coefficients (`PV`) for submessage `index` without
    /// requiring `read_pv = true` when resolving full metadata.
    pub fn read_submessage_pv(&self, index: usize) -> Option<Vec<f64>> {
        let sub = self.submessages.get(index)?;
        let data = self.submessage_bytes(index);
        let pv = if sub.edition == 1 {
            sub.sections[2].map(|s| read_grib1_pv(s.slice(data)))?
        } else {
            sub.sections[4].map(|s| read_grib2_pv(s.slice(data)))?
        };
        if pv.is_empty() {
            None
        } else {
            Some(pv)
        }
    }

    #[inline]
    pub fn submessages(&self) -> &[SubmessageRef] {
        &self.submessages
    }

    #[inline]
    pub fn skipped_offsets(&self) -> &[usize] {
        &self.skipped_offsets
    }

    /// Resolve full metadata for all indexed submessages, reusing cached grids, `pv`,
    /// and MD5 hex strings across Rayon workers for large files.
    pub fn resolve_all_meta(
        &self,
        reg: &Registry,
        prefer_local_concepts: bool,
        read_pv: bool,
    ) -> Vec<SubmessageMeta> {
        let mut grid_cache: HashMap<(u8, [u8; 16], usize), GridInfo> = HashMap::new();
        let mut md5_hex_cache: HashMap<[u8; 16], String> = HashMap::new();
        let mut pv_cache: HashMap<&[u8], Arc<[f64]>> = HashMap::new();

        for (i, sub) in self.submessages.iter().enumerate() {
            let data = self.submessage_bytes(i);
            let nv = submessage_nv(data, sub);
            grid_cache
                .entry((sub.edition, sub.md5_grid_section, nv))
                .or_insert_with(|| {
                    if sub.edition == 1 {
                        sub.sections[2]
                            .map(|s| parse_grib1_grid(s.slice(data)))
                            .unwrap_or_default()
                    } else {
                        let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                        parse_grib2_grid(sec3, nv)
                    }
                });
            md5_hex_cache
                .entry(sub.md5_grid_section)
                .or_insert_with(|| hex_lower_16(&sub.md5_grid_section));
            if read_pv {
                if let Some(raw_pv) = raw_pv_slice(data, sub) {
                    pv_cache.entry(raw_pv).or_insert_with(|| {
                        let vec = if sub.edition == 1 {
                            sub.sections[2]
                                .map(|s| read_grib1_pv(s.slice(data)))
                                .unwrap_or_default()
                        } else {
                            let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);
                            read_grib2_pv(sec4)
                        };
                        Arc::from(vec)
                    });
                }
            }
        }

        let caches = MetaResolveCaches {
            grids: &grid_cache,
            md5_hex: &md5_hex_cache,
            pvs: &pv_cache,
        };

        if self.submessages.len() >= 64 {
            self.submessages
                .par_iter()
                .enumerate()
                .map(|(i, sub)| {
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    meta
                })
                .collect()
        } else {
            self.submessages
                .iter()
                .enumerate()
                .map(|(i, sub)| {
                    let mut meta = extract_submessage_meta_cached(
                        self.submessage_bytes(i),
                        sub,
                        reg,
                        prefer_local_concepts,
                        read_pv,
                        Some(&caches),
                    );
                    meta.msg_offset = self.logical_msg_offset(i);
                    meta
                })
                .collect()
        }
    }

    /// Release OS page-cache backing from process RSS for consumed `mmap` submessages.
    ///
    /// Only advises strictly interior page-aligned intervals so adjacent un-decoded
    /// submessages never lose their boundary pages.
    pub fn release_submessage_pages(&self, subs: &[&SubmessageRef]) {
        #[cfg(unix)]
        {
            let Backing::Mmap(ref mmap) = self.backing else {
                return;
            };
            const ALIGN: usize = if cfg!(target_arch = "aarch64") {
                65536
            } else {
                4096
            };
            let max_len = mmap.len();
            let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(subs.len());
            for sub in subs {
                let raw_start = sub.msg_offset;
                let raw_end = sub.msg_offset.saturating_add(sub.msg_len).min(max_len);
                let aligned_start = raw_start.saturating_add(ALIGN - 1) & !(ALIGN - 1);
                let aligned_end = raw_end & !(ALIGN - 1);
                if aligned_end > aligned_start {
                    ranges.push((aligned_start, aligned_end));
                }
            }
            if ranges.is_empty() {
                return;
            }
            ranges.sort_unstable_by_key(|&(s, _)| s);
            let mut cur_s = ranges[0].0;
            let mut cur_e = ranges[0].1;
            for &(s, e) in &ranges[1..] {
                if s <= cur_e {
                    cur_e = cur_e.max(e);
                } else {
                    // SAFETY: Consumed immutable file-backed pages have no active wave borrows
                    // and any subsequent access re-faults identical immutable bytes from disk.
                    unsafe {
                        let _ = mmap.unchecked_advise_range(
                            UncheckedAdvice::DontNeed,
                            cur_s,
                            cur_e - cur_s,
                        );
                    }
                    cur_s = s;
                    cur_e = e;
                }
            }
            unsafe {
                let _ =
                    mmap.unchecked_advise_range(UncheckedAdvice::DontNeed, cur_s, cur_e - cur_s);
            }
        }
        #[cfg(not(unix))]
        {
            let _ = subs;
        }
    }
}

#[inline]
fn backing_bytes(backing: &Backing) -> &[u8] {
    match backing {
        Backing::Empty => &[],
        Backing::Mmap(m) => &m[..],
        Backing::Owned(v) => v.as_slice(),
        Backing::Shared(s) => s.as_slice(),
        Backing::Chunks(chunks) => {
            if chunks.is_empty() {
                &[]
            } else if chunks.len() == 1 {
                chunks[0].as_slice()
            } else {
                panic!(
                    "GribFile::as_bytes() is unsupported on multi-chunk Backing::Chunks ({} chunks); use submessage_bytes(index)",
                    chunks.len()
                )
            }
        }
    }
}

/// Phase-1 compatibility API: probe all GRIB messages/submessages in a file on disk using `mmap`.
pub fn probe_file(
    path: &Path,
    reg: &Registry,
    prefer_local_concepts: bool,
) -> Result<Vec<ResolvedMetadata>, HeaderError> {
    let gf = GribFile::open(path)?;
    let data = gf.as_bytes();
    Ok(gf
        .submessages()
        .iter()
        .map(|sub| extract_submessage_meta(data, sub, reg, prefer_local_concepts, false).resolved)
        .collect())
}

/// Phase-1 compatibility API: probe all GRIB1/GRIB2 messages from an in-memory slice.
pub fn probe_bytes(
    data: &[u8],
    reg: &Registry,
    prefer_local_concepts: bool,
) -> Result<Vec<ResolvedMetadata>, HeaderError> {
    let subs = scan_bytes(data);
    Ok(subs
        .iter()
        .map(|sub| extract_submessage_meta(data, sub, reg, prefer_local_concepts, false).resolved)
        .collect())
}

/// Scan `data` for all valid GRIB1 messages and GRIB2 submessages without decoding data payloads.
///
/// Handles Pitfall #1 (`>16 MiB` GRIB1 GRIBEX length hack) and Pitfall #4 (GRIB2 stateful Sec 1–6).
pub fn scan_bytes(data: &[u8]) -> Vec<SubmessageRef> {
    scan_bytes_with_mode(data, false).0
}

/// Scan `data` with configurable recovery when encountering corrupted GRIB messages.
///
/// When `skip_corrupted` is `true` and validation fails at `msg_start`, `msg_start` is
/// recorded in the returned `skipped_offsets` vector and scanning resumes at `msg_start + 4`.
pub fn scan_bytes_with_mode(data: &[u8], skip_corrupted: bool) -> (Vec<SubmessageRef>, Vec<usize>) {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut gds_cache = GdsMd5Cache::new();
    let mut pos = 0usize;

    while pos + 8 <= data.len() {
        let Some(rel) = find_grib_magic(&data[pos..]) else {
            break;
        };
        let msg_start = pos + rel;
        if msg_start + 8 > data.len() {
            break;
        }
        let edition = data[msg_start + 7];
        match edition {
            1 => {
                if let Some((msg_end, sub)) = scan_grib1_message(data, msg_start, &mut gds_cache) {
                    out.push(sub);
                    pos = msg_end;
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            2 => {
                if msg_start + 16 > data.len() {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let total_len = u64_be(&data[msg_start + 8..msg_start + 16]) as usize;
                let saved_len = out.len();
                let valid = total_len >= 20
                    && msg_start
                        .checked_add(total_len)
                        .is_some_and(|e| e <= data.len())
                    && scan_grib2_message(data, msg_start, total_len, &mut gds_cache, &mut out);
                if valid {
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
                pos = msg_start + 4;
            }
        }
    }
    (out, skipped)
}

type ChunkScanResult = (
    Vec<SubmessageRef>,
    Vec<usize>,
    Vec<u32>,
    Vec<usize>,
    Vec<Vec<u8>>,
);

struct ChunkStream<'a> {
    chunks: &'a [Arc<dyn SharedBytes>],
    chunk_starts: Vec<usize>,
    total_len: usize,
}

impl<'a> ChunkStream<'a> {
    fn new(chunks: &'a [Arc<dyn SharedBytes>]) -> Self {
        let mut chunk_starts = Vec::with_capacity(chunks.len() + 1);
        let mut acc = 0usize;
        for c in chunks {
            chunk_starts.push(acc);
            acc += c.as_slice().len();
        }
        chunk_starts.push(acc);
        Self {
            chunks,
            chunk_starts,
            total_len: acc,
        }
    }

    #[inline]
    fn locate(&self, logical_pos: usize) -> Option<(usize, usize)> {
        if logical_pos >= self.total_len {
            return None;
        }
        let pp = self.chunk_starts.partition_point(|&s| s <= logical_pos);
        let idx = pp - 1;
        Some((idx, logical_pos - self.chunk_starts[idx]))
    }

    #[inline]
    fn read_byte(&self, logical_pos: usize) -> Option<u8> {
        let (idx, off) = self.locate(logical_pos)?;
        Some(self.chunks[idx].as_slice()[off])
    }

    fn read_exact_into(&self, logical_pos: usize, dst: &mut [u8]) -> bool {
        if logical_pos
            .checked_add(dst.len())
            .is_none_or(|end| end > self.total_len)
        {
            return false;
        }
        if dst.is_empty() {
            return true;
        }
        let Some((mut idx, mut off)) = self.locate(logical_pos) else {
            return false;
        };
        let mut written = 0usize;
        while written < dst.len() {
            let slice = self.chunks[idx].as_slice();
            if off < slice.len() {
                let take = (dst.len() - written).min(slice.len() - off);
                dst[written..written + take].copy_from_slice(&slice[off..off + take]);
                written += take;
            }
            idx += 1;
            off = 0;
        }
        true
    }

    fn copy_range(&self, logical_pos: usize, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        let ok = self.read_exact_into(logical_pos, &mut buf);
        debug_assert!(ok);
        buf
    }

    #[inline]
    fn eq_4bytes(&self, logical_pos: usize, expected: &[u8; 4]) -> bool {
        let mut tmp = [0u8; 4];
        self.read_exact_into(logical_pos, &mut tmp) && &tmp == expected
    }
}

fn find_grib_magic_in_chunks(stream: &ChunkStream<'_>, pos: usize) -> Option<usize> {
    let (mut idx, mut off) = stream.locate(pos)?;
    while idx < stream.chunks.len() {
        let slice = stream.chunks[idx].as_slice();
        if off < slice.len() {
            if slice.len() - off >= 4 {
                if let Some(rel) = find_grib_magic(&slice[off..]) {
                    return Some(stream.chunk_starts[idx] + off + rel);
                }
            }
            let tail_start = slice.len().saturating_sub(3).max(off);
            for local_i in tail_start..slice.len() {
                if slice[local_i] == b'G' {
                    let cand = stream.chunk_starts[idx] + local_i;
                    if stream.eq_4bytes(cand, b"GRIB") {
                        return Some(cand);
                    }
                }
            }
        }
        idx += 1;
        off = 0;
    }
    None
}

fn peek_grib1_total_len(stream: &ChunkStream<'_>, msg_start: usize) -> Option<usize> {
    let mut hdr = [0u8; 3];
    if !stream.read_exact_into(msg_start + 4, &mut hdr) {
        return None;
    }
    let raw_tlen = u24_be(&hdr);
    if (raw_tlen & 0x80_0000) == 0 {
        return (raw_tlen >= 40
            && msg_start
                .checked_add(raw_tlen)
                .is_some_and(|e| e <= stream.total_len))
        .then_some(raw_tlen);
    }

    let mut cursor = msg_start + 8;
    let mut sec1_hdr = [0u8; 8];
    if !stream.read_exact_into(cursor, &mut sec1_hdr) {
        return None;
    }
    let sec1_len = u24_be(&sec1_hdr[0..3]);
    if sec1_len < 28
        || cursor
            .checked_add(sec1_len)
            .is_none_or(|e| e > stream.total_len)
    {
        return None;
    }
    let flags = sec1_hdr[7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len;

    if has_sec2 {
        let mut sec2_hdr = [0u8; 3];
        if !stream.read_exact_into(cursor, &mut sec2_hdr) {
            return None;
        }
        let sec2_len = u24_be(&sec2_hdr);
        if sec2_len < 6
            || cursor
                .checked_add(sec2_len)
                .is_none_or(|e| e > stream.total_len)
        {
            return None;
        }
        cursor += sec2_len;
    }

    if has_sec3 {
        let mut sec3_hdr = [0u8; 3];
        if !stream.read_exact_into(cursor, &mut sec3_hdr) {
            return None;
        }
        let sec3_len = u24_be(&sec3_hdr);
        if sec3_len < 6
            || cursor
                .checked_add(sec3_len)
                .is_none_or(|e| e > stream.total_len)
        {
            return None;
        }
        cursor += sec3_len;
    }

    let mut sec4_hdr = [0u8; 3];
    if !stream.read_exact_into(cursor, &mut sec4_hdr) {
        return None;
    }
    let coded_sec4_len = u24_be(&sec4_hdr);
    let actual_total = if coded_sec4_len < 120 {
        ((raw_tlen & 0x7f_ffff) * 120)
            .checked_sub(coded_sec4_len)?
            .checked_add(4)?
    } else {
        raw_tlen
    };
    (actual_total >= 40
        && msg_start
            .checked_add(actual_total)
            .is_some_and(|e| e <= stream.total_len))
    .then_some(actual_total)
}

fn scan_chunks_with_mode(stream: &ChunkStream<'_>, skip_corrupted: bool) -> ChunkScanResult {
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut submessage_chunks = Vec::new();
    let mut submessage_logical_offsets = Vec::new();
    let mut stitched: Vec<Vec<u8>> = Vec::new();
    let mut gds_cache = GdsMd5Cache::new();
    let mut last_chunk_idx: Option<usize> = None;
    let mut pos = 0usize;

    while pos + 8 <= stream.total_len {
        let Some(msg_start) = find_grib_magic_in_chunks(stream, pos) else {
            break;
        };
        if msg_start + 8 > stream.total_len {
            break;
        }
        let Some(edition) = stream.read_byte(msg_start + 7) else {
            break;
        };
        match edition {
            1 => {
                let Some(total_len) = peek_grib1_total_len(stream, msg_start) else {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                };
                let (start_chunk, local_start) = stream.locate(msg_start).unwrap();
                let chunk_slice = stream.chunks[start_chunk].as_slice();
                if local_start + total_len <= chunk_slice.len() {
                    if last_chunk_idx != Some(start_chunk) {
                        gds_cache = GdsMd5Cache::new();
                        last_chunk_idx = Some(start_chunk);
                    }
                    if let Some((_end, sub)) =
                        scan_grib1_message(chunk_slice, local_start, &mut gds_cache)
                    {
                        pos = msg_start + sub.msg_len;
                        out.push(sub);
                        submessage_chunks.push(start_chunk as u32);
                        submessage_logical_offsets.push(msg_start);
                    } else if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                } else if stream.eq_4bytes(msg_start + total_len - 4, b"7777") {
                    let buf = stream.copy_range(msg_start, total_len);
                    let mut tmp_cache = GdsMd5Cache::new();
                    if let Some((_end, sub)) = scan_grib1_message(&buf, 0, &mut tmp_cache) {
                        let extra_slot = (stream.chunks.len() + stitched.len()) as u32;
                        pos = msg_start + sub.msg_len;
                        stitched.push(buf);
                        out.push(sub);
                        submessage_chunks.push(extra_slot);
                        submessage_logical_offsets.push(msg_start);
                    } else if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                    } else {
                        break;
                    }
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            2 => {
                let mut len_bytes = [0u8; 8];
                if !stream.read_exact_into(msg_start + 8, &mut len_bytes) {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let total_len_opt = usize::try_from(u64_be(&len_bytes)).ok().filter(|&len| {
                    len >= 20
                        && msg_start
                            .checked_add(len)
                            .is_some_and(|e| e <= stream.total_len)
                });
                let Some(total_len) = total_len_opt else {
                    if skip_corrupted {
                        skipped.push(msg_start);
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                };
                let (start_chunk, local_start) = stream.locate(msg_start).unwrap();
                let chunk_slice = stream.chunks[start_chunk].as_slice();
                let saved_len = out.len();
                if local_start + total_len <= chunk_slice.len() {
                    if last_chunk_idx != Some(start_chunk) {
                        gds_cache = GdsMd5Cache::new();
                        last_chunk_idx = Some(start_chunk);
                    }
                    if scan_grib2_message(
                        chunk_slice,
                        local_start,
                        total_len,
                        &mut gds_cache,
                        &mut out,
                    ) {
                        for _ in saved_len..out.len() {
                            submessage_chunks.push(start_chunk as u32);
                            submessage_logical_offsets.push(msg_start);
                        }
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
                } else if stream.eq_4bytes(msg_start + total_len - 4, b"7777") {
                    let buf = stream.copy_range(msg_start, total_len);
                    let mut tmp_cache = GdsMd5Cache::new();
                    if scan_grib2_message(&buf, 0, total_len, &mut tmp_cache, &mut out) {
                        let extra_slot = (stream.chunks.len() + stitched.len()) as u32;
                        stitched.push(buf);
                        for _ in saved_len..out.len() {
                            submessage_chunks.push(extra_slot);
                            submessage_logical_offsets.push(msg_start);
                        }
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
                } else if skip_corrupted {
                    skipped.push(msg_start);
                    pos = msg_start + 4;
                } else {
                    break;
                }
            }
            _ => {
                pos = msg_start + 4;
            }
        }
    }

    (
        out,
        skipped,
        submessage_chunks,
        submessage_logical_offsets,
        stitched,
    )
}

#[inline]
fn find_grib_magic(haystack: &[u8]) -> Option<usize> {
    if haystack.len() >= 4 && &haystack[..4] == b"GRIB" {
        return Some(0);
    }
    haystack.windows(4).position(|w| w == b"GRIB")
}

struct GdsMd5Cache {
    entries: [(SectionSpan, [u8; 16]); 4],
    len: usize,
    next: usize,
}

impl GdsMd5Cache {
    #[inline]
    fn new() -> Self {
        Self {
            entries: [(SectionSpan { offset: 0, len: 0 }, [0u8; 16]); 4],
            len: 0,
            next: 0,
        }
    }

    #[inline]
    fn get_or_hash(&mut self, data: &[u8], span: SectionSpan) -> [u8; 16] {
        let target = span.slice(data);
        for &(cached_span, digest) in &self.entries[..self.len] {
            if cached_span.len == span.len && cached_span.slice(data) == target {
                return digest;
            }
        }
        let digest = md5_16(target);
        self.entries[self.next] = (span, digest);
        if self.len < self.entries.len() {
            self.len += 1;
        }
        self.next = (self.next + 1) & 3;
        digest
    }
}

#[inline]
fn md5_16(slice: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(slice);
    hasher.finalize().into()
}

#[inline]
fn hex_lower_16(bytes: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(32);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn scan_grib1_message(
    data: &[u8],
    msg_start: usize,
    gds_cache: &mut GdsMd5Cache,
) -> Option<(usize, SubmessageRef)> {
    let raw_tlen = u24_be(&data[msg_start + 4..msg_start + 7]);
    let mut cursor = msg_start + 8;

    // Section 1
    if cursor + 3 > data.len() {
        return None;
    }
    let sec1_len = u24_be(&data[cursor..cursor + 3]);
    if sec1_len < 28 || cursor + sec1_len > data.len() {
        return None;
    }
    let sec1_span = SectionSpan {
        offset: cursor,
        len: sec1_len,
    };
    let flags = data[cursor + 7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    cursor += sec1_len;

    // Section 2 (GDS)
    let mut sec2_span = None;
    let mut md5_gds = [0u8; 16];
    if has_sec2 {
        if cursor + 3 > data.len() {
            return None;
        }
        let sec2_len = u24_be(&data[cursor..cursor + 3]);
        if sec2_len < 6 || cursor + sec2_len > data.len() {
            return None;
        }
        let span = SectionSpan {
            offset: cursor,
            len: sec2_len,
        };
        sec2_span = Some(span);
        md5_gds = gds_cache.get_or_hash(data, span);
        cursor += sec2_len;
    }

    // Section 3 (BMS)
    let mut sec3_span = None;
    if has_sec3 {
        if cursor + 3 > data.len() {
            return None;
        }
        let sec3_len = u24_be(&data[cursor..cursor + 3]);
        if sec3_len < 6 || cursor + sec3_len > data.len() {
            return None;
        }
        sec3_span = Some(SectionSpan {
            offset: cursor,
            len: sec3_len,
        });
        cursor += sec3_len;
    }

    // Section 4 (BDS) — Pitfall #1 >16 MiB GRIBEX message length calculation
    if cursor + 3 > data.len() {
        return None;
    }
    let coded_sec4_len = u24_be(&data[cursor..cursor + 3]);
    let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
        (raw_tlen & 0x7f_ffff) * 120 - coded_sec4_len + 4
    } else {
        raw_tlen
    };
    if actual_total < 40 || msg_start + actual_total > data.len() {
        return None;
    }
    let msg_end = msg_start + actual_total;
    if &data[msg_end - 4..msg_end] != b"7777" {
        return None;
    }
    // Actual Sec 4 spans up to the 4-byte `7777` Section 5 marker!
    let actual_sec4_len = (msg_end - 4).checked_sub(cursor)?;
    if actual_sec4_len < 11 {
        return None;
    }
    let sec4_span = SectionSpan {
        offset: cursor,
        len: actual_sec4_len,
    };

    let sub = SubmessageRef {
        msg_offset: msg_start,
        msg_len: actual_total,
        sub_index: 0,
        edition: 1,
        discipline: 0,
        sections: [
            None,
            Some(sec1_span),
            sec2_span,
            sec3_span,
            Some(sec4_span),
            None,
            None,
            None,
        ],
        md5_grid_section: md5_gds,
    };
    Some((msg_end, sub))
}

fn scan_grib2_message(
    data: &[u8],
    msg_start: usize,
    total_len: usize,
    gds_cache: &mut GdsMd5Cache,
    out: &mut Vec<SubmessageRef>,
) -> bool {
    let msg_end = msg_start + total_len;
    if total_len < 20 || &data[msg_end - 4..msg_end] != b"7777" {
        return false;
    }
    let discipline = data[msg_start + 6];
    let body_end = msg_end - 4;
    let mut cursor = msg_start + 16;

    let mut sec1_opt: Option<SectionSpan> = None;
    let mut sec2_opt: Option<SectionSpan> = None;
    let mut sec3_opt: Option<SectionSpan> = None;
    let mut md5_gds = [0u8; 16];
    let mut sec4_opt: Option<SectionSpan> = None;
    let mut sec5_opt: Option<SectionSpan> = None;
    let mut sec6_opt: Option<SectionSpan> = None;
    let mut prev_sec6_opt: Option<SectionSpan> = None;
    let mut sub_index: u32 = 0;

    while cursor < body_end {
        if cursor + 5 > body_end {
            return false;
        }
        let sec_len = u32_be(&data[cursor..cursor + 4]) as usize;
        let sec_num = data[cursor + 4];
        if sec_len < 5 || cursor + sec_len > body_end {
            return false;
        }
        let span = SectionSpan {
            offset: cursor,
            len: sec_len,
        };
        cursor += sec_len;

        match sec_num {
            1 => {
                sec1_opt = Some(span);
                sec2_opt = None;
                sec3_opt = None;
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                md5_gds = [0u8; 16];
            }
            2 => {
                sec2_opt = Some(span);
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
            }
            3 => {
                sec3_opt = Some(span);
                md5_gds = gds_cache.get_or_hash(data, span);
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
            }
            4 => {
                sec4_opt = Some(span);
                sec5_opt = None;
                sec6_opt = None;
            }
            5 => {
                sec5_opt = Some(span);
            }
            6 => {
                if sec_len >= 6 && data[span.offset + 5] == 254 {
                    // Indicator 254: reuse bitmap previously defined in this GRIB2 message
                    sec6_opt = prev_sec6_opt;
                } else {
                    sec6_opt = Some(span);
                    if sec_len >= 6 && data[span.offset + 5] == 0 {
                        prev_sec6_opt = Some(span);
                    }
                }
            }
            7 => {
                if sec1_opt.is_none() || sec3_opt.is_none() || sec4_opt.is_none() {
                    return false;
                }
                out.push(SubmessageRef {
                    msg_offset: msg_start,
                    msg_len: total_len,
                    sub_index,
                    edition: 2,
                    discipline,
                    sections: [
                        None,
                        sec1_opt,
                        sec2_opt,
                        sec3_opt,
                        sec4_opt,
                        sec5_opt,
                        sec6_opt,
                        Some(span),
                    ],
                    md5_grid_section: md5_gds,
                });
                sub_index += 1;
            }
            _ => return false,
        }
    }
    true
}

struct MetaResolveCaches<'a> {
    grids: &'a HashMap<(u8, [u8; 16], usize), GridInfo>,
    md5_hex: &'a HashMap<[u8; 16], String>,
    pvs: &'a HashMap<&'a [u8], Arc<[f64]>>,
}

/// Reusable per-file cache for seek-only header scanners (`filter.rs`).
#[derive(Default)]
pub(crate) struct FilterMetaCache {
    grids: HashMap<(u8, [u8; 16], usize), GridInfo>,
    md5_hex: HashMap<[u8; 16], String>,
}

impl FilterMetaCache {
    pub(crate) fn new() -> Self {
        Self {
            grids: HashMap::with_capacity(8),
            md5_hex: HashMap::with_capacity(8),
        }
    }

    pub(crate) fn extract_meta(
        &mut self,
        data: &[u8],
        sub: &SubmessageRef,
        reg: &Registry,
        prefer_local_concepts: bool,
    ) -> SubmessageMeta {
        let nv = submessage_nv(data, sub);
        let key = (sub.edition, sub.md5_grid_section, nv);
        self.grids.entry(key).or_insert_with(|| {
            if sub.edition == 1 {
                sub.sections[2]
                    .map(|s| parse_grib1_grid(s.slice(data)))
                    .unwrap_or_default()
            } else {
                let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
                parse_grib2_grid(sec3, nv)
            }
        });
        self.md5_hex
            .entry(sub.md5_grid_section)
            .or_insert_with(|| hex_lower_16(&sub.md5_grid_section));
        let empty_pvs = HashMap::new();
        let caches = MetaResolveCaches {
            grids: &self.grids,
            md5_hex: &self.md5_hex,
            pvs: &empty_pvs,
        };
        extract_submessage_meta_cached(data, sub, reg, prefer_local_concepts, false, Some(&caches))
    }
}

#[inline]
fn submessage_nv(data: &[u8], sub: &SubmessageRef) -> usize {
    if sub.edition == 1 {
        sub.sections[2]
            .map(|s| s.slice(data))
            .filter(|s| s.len() >= 6)
            .map(|s| s[3] as usize)
            .unwrap_or(0)
    } else {
        sub.sections[4]
            .map(|s| s.slice(data))
            .filter(|s| s.len() >= 9)
            .map(|s| u16_be(&s[5..7]) as usize)
            .unwrap_or(0)
    }
}

#[inline]
fn raw_pv_slice<'a>(data: &'a [u8], sub: &SubmessageRef) -> Option<&'a [u8]> {
    if sub.edition == 1 {
        let sec2 = sub.sections[2]?.slice(data);
        if sec2.len() < 6 {
            return None;
        }
        let nv = sec2[3] as usize;
        if nv == 0 {
            return None;
        }
        let pv_loc = sec2[4] as usize;
        let pv_off = if pv_loc != 255 && pv_loc >= 1 {
            pv_loc - 1
        } else {
            32
        };
        if pv_off + 4 * nv > sec2.len() {
            return None;
        }
        Some(&sec2[pv_off..pv_off + 4 * nv])
    } else {
        let sec4 = sub.sections[4]?.slice(data);
        if sec4.len() < 9 {
            return None;
        }
        let nv = u16_be(&sec4[5..7]) as usize;
        if nv == 0 || sec4.len() < 9 + 4 * nv {
            return None;
        }
        Some(&sec4[sec4.len() - 4 * nv..])
    }
}

/// Extract only [`GridInfo`] from a [`SubmessageRef`] without registry resolution or string allocations.
pub fn extract_submessage_grid(data: &[u8], sub: &SubmessageRef) -> GridInfo {
    if sub.edition == 1 {
        sub.sections[2]
            .map(|s| parse_grib1_grid(s.slice(data)))
            .unwrap_or_default()
    } else {
        let nv = submessage_nv(data, sub);
        let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
        parse_grib2_grid(sec3, nv)
    }
}

/// Extract the full 73-key metadata record for one [`SubmessageRef`].
pub fn extract_submessage_meta(
    data: &[u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
) -> SubmessageMeta {
    extract_submessage_meta_cached(data, sub, reg, prefer_local_concepts, read_pv, None)
}

fn extract_submessage_meta_cached<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
) -> SubmessageMeta {
    if sub.edition == 1 {
        extract_grib1_meta(data, sub, reg, prefer_local_concepts, read_pv, caches)
    } else {
        extract_grib2_meta(data, sub, reg, prefer_local_concepts, read_pv, caches)
    }
}

fn extract_grib1_meta<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
) -> SubmessageMeta {
    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);

    let table2_version = sec1[3] as i64;
    let centre = sec1[4] as i64;
    let generating_process_identifier = sec1[5] as i64;
    let grid_definition = sec2.map(|s| s[5] as i64).unwrap_or(sec1[6] as i64);
    let indicator_of_parameter = sec1[8] as i64;
    let indicator_of_type_of_level = sec1[9] as i64;

    let is_split_level = matches!(
        indicator_of_type_of_level,
        101 | 104 | 106 | 108 | 110 | 112 | 114 | 116 | 120 | 121 | 128 | 141
    );
    let (level, top_level, bottom_level) = if is_split_level {
        let tl = if sec1[10] == 0xff {
            None
        } else {
            Some(sec1[10] as i64)
        };
        let bl = if sec1[11] == 0xff {
            None
        } else {
            Some(sec1[11] as i64)
        };
        (tl, tl, bl)
    } else {
        let raw_lvl = u16_be(&sec1[10..12]);
        let lvl = if raw_lvl == 0xffff {
            None
        } else {
            Some(raw_lvl as i64)
        };
        (lvl, None, None)
    };

    let sub_centre = sec1[25] as i64;
    let mut local_definition_number = None;
    let mut mars_class = None;
    let mut mars_type = None;
    let mut mars_stream = None;
    let mut number = None;
    let mut total_number = None;

    if sec1.len() > 40 && (centre == 98 || sub_centre == 98) {
        let ldn = sec1[40] as i64;
        local_definition_number = Some(ldn);
        if sec1.len() >= 45 && ldn != 192 {
            mars_class = Some(sec1[41] as i64);
            mars_type = Some(sec1[42] as i64);
            mars_stream = Some(u16_be(&sec1[43..45]) as i64);
        } else if ldn == 192 && sec1.len() >= 52 {
            mars_class = Some(sec1[46] as i64);
            mars_type = Some(sec1[47] as i64);
            mars_stream = Some(u16_be(&sec1[48..50]) as i64);
        }

        // Ensemble perturbation number & totalNumber in ECMWF local definitions
        // `mars_labeling` occupies bytes 41..49 (8 bytes), so local fields start at byte 49!
        if sec1.len() >= 51 && matches!(ldn, 1 | 2 | 14 | 17 | 18 | 26 | 30 | 32 | 36) {
            // `local.98.26.def` has wrongPadding=1 -> same offset 49/50 for number/totalNumber
            number = Some(sec1[49] as i64);
            total_number = Some(sec1[50] as i64);
        } else if sec1.len() >= 64 && matches!(ldn, 12 | 16) {
            number = Some(u16_be(&sec1[49..51]) as i64);
            total_number = Some(u16_be(&sec1[62..64]) as i64);
        } else if sec1.len() >= 57 && matches!(ldn, 15 | 23) {
            number = Some(u16_be(&sec1[49..51]) as i64);
            if ldn == 15 {
                total_number = Some(u16_be(&sec1[55..57]) as i64);
            }
        }
    }

    let fields = Grib1Fields {
        table2_version,
        centre,
        generating_process_identifier,
        grid_definition,
        indicator_of_parameter,
        indicator_of_type_of_level,
        level,
        top_level,
        bottom_level,
        year_of_century: sec1[12] as i64,
        month: sec1[13] as i64,
        day: sec1[14] as i64,
        hour: sec1[15] as i64,
        minute: sec1[16] as i64,
        unit_of_time_range: sec1[17] as i64,
        p1: sec1[18] as i64,
        p2: sec1[19] as i64,
        time_range_indicator: sec1[20] as i64,
        century: sec1[24] as i64,
        sub_centre,
        local_definition_number,
        mars_class,
        mars_type,
        mars_stream,
        step_units: 1,
        prefer_local_concepts,
        extra_ints: Vec::new(),
    };

    let resolved = resolve_grib1(reg, &fields);
    let nv = sec2
        .filter(|s| s.len() >= 6)
        .map(|s| s[3] as usize)
        .unwrap_or(0);
    let grid = caches
        .and_then(|c| c.grids.get(&(1, sub.md5_grid_section, nv)).cloned())
        .unwrap_or_else(|| sec2.map(parse_grib1_grid).unwrap_or_default());
    let pv = if read_pv && grid.nv > 0 {
        caches
            .and_then(|c| raw_pv_slice(data, sub).and_then(|s| c.pvs.get(s).cloned()))
            .or_else(|| sec2.map(|s| Arc::from(read_grib1_pv(s))))
    } else {
        None
    };
    let md5_grid_section = caches
        .and_then(|c| c.md5_hex.get(&sub.md5_grid_section).cloned())
        .unwrap_or_else(|| hex_lower_16(&sub.md5_grid_section));

    let (packing_type, bits_per_value) = parse_grib1_packing(sec4);

    SubmessageMeta {
        resolved,
        grid,
        packing_type,
        bits_per_value,
        drt_number: None,
        missing_value: 9999.0,
        md5_grid_section,
        number,
        total_number,
        direction_number: None,
        frequency_number: None,
        number_of_directions: None,
        number_of_frequencies: None,
        pv,
        satellite: None,
        msg_offset: sub.msg_offset,
        msg_len: sub.msg_len,
        sub_index: sub.sub_index,
    }
}

fn parse_grib1_packing(sec4: &[u8]) -> (String, u8) {
    if sec4.len() < 11 {
        return ("unknown".to_string(), 0);
    }
    let data_flag = sec4[3];
    let sh = (data_flag & 0x80) != 0;
    let complex = (data_flag & 0x40) != 0;
    let int_pts = (data_flag & 0x20) != 0;
    let add_flag = (data_flag & 0x10) != 0;
    let bpv = sec4[10];

    let packing = if !sh && !complex {
        if int_pts && add_flag {
            "grid_ieee"
        } else if add_flag {
            "grid_simple_matrix"
        } else {
            "grid_simple"
        }
    } else if sh && complex && !add_flag {
        "spectral_complex"
    } else if sh && !complex && !add_flag {
        "spectral_simple"
    } else if !sh && complex && sec4.len() >= 14 {
        let ext = sec4[13];
        let secondary = (ext & 0x20) != 0;
        let diff_width = (ext & 0x10) != 0;
        let general_ext = (ext & 0x08) != 0;
        let spd_order = (ext & 0x01) + 2 * ((ext >> 1) & 0x01);
        if diff_width && !secondary && !general_ext {
            "grid_second_order_row_by_row"
        } else if !diff_width && secondary && !general_ext {
            "grid_second_order_constant_width"
        } else if diff_width && secondary && !general_ext {
            "grid_second_order_general_grib1"
        } else if diff_width && !secondary && general_ext {
            if spd_order == 0 {
                "grid_second_order_no_SPD"
            } else {
                "grid_second_order"
            }
        } else {
            "grid_second_order"
        }
    } else {
        "unknown"
    };

    (packing.to_string(), bpv)
}

fn extract_grib2_meta<'a>(
    data: &'a [u8],
    sub: &SubmessageRef,
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    caches: Option<&MetaResolveCaches<'a>>,
) -> SubmessageMeta {
    let sec1 = sub.sections[1].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec2 = sub.sections[2].map(|s| s.slice(data));
    let sec3 = sub.sections[3].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec4 = sub.sections[4].map(|s| s.slice(data)).unwrap_or(&[]);
    let sec5 = sub.sections[5].map(|s| s.slice(data)).unwrap_or(&[]);

    let mut f = Grib2Fields::default();
    f.discipline = sub.discipline as i64;
    f.prefer_local_concepts = prefer_local_concepts;

    if sec1.len() >= 21 {
        f.centre = u16_be(&sec1[5..7]) as i64;
        f.sub_centre = u16_be(&sec1[7..9]) as i64;
        f.tables_version = sec1[9] as i64;
        f.local_tables_version = sec1[10] as i64;
        f.year = u16_be(&sec1[12..14]) as i64;
        f.month = sec1[14] as i64;
        f.day = sec1[15] as i64;
        f.hour = sec1[16] as i64;
        f.minute = sec1[17] as i64;
        f.second = sec1[18] as i64;
        f.production_status = sec1[19] as i64;
        f.type_of_processed_data = sec1[20] as i64;
    }

    if let Some(s2) = sec2 {
        parse_grib2_sec2(s2, &mut f);
    }
    if sec3.len() >= 14 {
        f.grid_definition_template_number = u16_be(&sec3[12..14]) as i64;
    }

    let mut number = None;
    let mut total_number = None;
    let mut satellite = None;
    if sec4.len() >= 9 {
        f.nv = u16_be(&sec4[5..7]) as i64;
        let pdt = u16_be(&sec4[7..9]) as i64;
        f.product_definition_template_number = pdt;
        parse_grib2_pdt(pdt, &sec4[9..], &mut f, &mut number, &mut total_number);
        if matches!(pdt, 32..=34) {
            satellite = parse_grib2_satellite_pdt(pdt, &sec4[9..]);
            if let Some(ref sat) = satellite {
                if let Some(p) = sat.perturbation_number {
                    number = Some(p as i64);
                }
                if let Some(tot) = sat.number_of_forecasts_in_ensemble {
                    total_number = Some(tot as i64);
                }
            }
        }
    }

    let resolved = resolve_grib2(reg, &f);
    let nv = f.nv.max(0) as usize;
    let grid = caches
        .and_then(|c| c.grids.get(&(2, sub.md5_grid_section, nv)).cloned())
        .unwrap_or_else(|| parse_grib2_grid(sec3, nv));
    let pv = if read_pv && grid.nv > 0 {
        caches
            .and_then(|c| raw_pv_slice(data, sub).and_then(|s| c.pvs.get(s).cloned()))
            .or_else(|| Some(Arc::from(read_grib2_pv(sec4))))
    } else {
        None
    };
    let md5_grid_section = caches
        .and_then(|c| c.md5_hex.get(&sub.md5_grid_section).cloned())
        .unwrap_or_else(|| hex_lower_16(&sub.md5_grid_section));

    let (packing_type, bits_per_value, drt_number) = parse_grib2_packing(sec5);

    SubmessageMeta {
        resolved,
        grid,
        packing_type,
        bits_per_value,
        drt_number,
        missing_value: 9999.0,
        md5_grid_section,
        number,
        total_number,
        direction_number: None,
        frequency_number: None,
        number_of_directions: None,
        number_of_frequencies: None,
        pv,
        satellite,
        msg_offset: sub.msg_offset,
        msg_len: sub.msg_len,
        sub_index: sub.sub_index,
    }
}

fn parse_grib2_packing(sec5: &[u8]) -> (String, u8, Option<u16>) {
    if sec5.len() < 11 {
        return ("unknown".to_string(), 0, None);
    }
    let drt = u16_be(&sec5[9..11]);
    let bpv = if drt == 4 {
        0
    } else if sec5.len() > 19 {
        sec5[19]
    } else {
        0
    };
    let name = match drt {
        0 => "grid_simple",
        2 => "grid_complex",
        3 => "grid_complex_spatial_differencing",
        4 => "grid_ieee",
        40 => "grid_jpeg",
        41 => "grid_png",
        42 => "grid_ccsds",
        50 => "spectral_simple",
        51 => "spectral_complex",
        53 | 50002 => "bifourier_complex",
        61 => "grid_simple_log_preprocessing",
        200 => "grid_run_length",
        _ => "unknown",
    };
    (name.to_string(), bpv, Some(drt))
}

fn parse_grib2_sec2(sec2: &[u8], f: &mut Grib2Fields) {
    if sec2.len() <= 5 {
        return;
    }
    let mut pos = 5usize;
    let ps = f.production_status;
    if ps == 12 || ps == 13 {
        if pos + 4 > sec2.len() {
            return;
        }
        let ver = u16_be(&sec2[pos..pos + 2]);
        let dataset = u16_be(&sec2[pos + 2..pos + 4]);
        f.destine_dataset = Some(dataset as i64);
        pos += 4;
        if dataset == 1 || dataset == 3 {
            if pos + 10 <= sec2.len() {
                f.generation = Some(sec2[pos + 4] as i64);
                pos += 10;
            }
        } else if (dataset == 2 || dataset == 4) && ver == 2 && pos + 2 <= sec2.len() {
            pos += 2;
        }
        if ver == 2 && pos + 2 <= sec2.len() {
            pos += 2;
        }
    } else if matches!(ps, 4..=11 | 14..=17) {
        if pos + 2 > sec2.len() {
            return;
        }
        pos += 2;
    }

    if pos + 2 > sec2.len() {
        return;
    }
    let local_sec_num = u16_be(&sec2[pos..pos + 2]);
    pos += 2;
    if local_sec_num == 0 {
        return;
    }
    let centre_for_local = if f.sub_centre == 98 { 98 } else { f.centre };
    if centre_for_local == 98 && pos + 6 <= sec2.len() {
        f.mars_class = Some(u16_be(&sec2[pos..pos + 2]) as i64);
        f.mars_type = Some(u16_be(&sec2[pos + 2..pos + 4]) as i64);
        f.mars_stream = Some(u16_be(&sec2[pos + 4..pos + 6]) as i64);
    }
}

fn parse_grib2_pdt(
    pdt: i64,
    b: &[u8],
    f: &mut Grib2Fields,
    number: &mut Option<i64>,
    total_number: &mut Option<i64>,
) {
    if b.len() < 2 {
        return;
    }
    f.parameter_category = b[0] as i64;
    f.parameter_number = b[1] as i64;
    let mut pos = 2usize;

    match pdt {
        40..=43 => {
            if pos + 2 > b.len() {
                return;
            }
            f.constituent_type = Some(u16_be(&b[pos..pos + 2]) as i64);
            pos += 2;
        }
        57 | 58 | 67 | 68 => {
            if pos + 4 > b.len() {
                return;
            }
            f.constituent_type = Some(u16_be(&b[pos..pos + 2]) as i64);
            pos += 4;
        }
        76..=79 => {
            if pos + 3 > b.len() {
                return;
            }
            f.constituent_type = Some(u16_be(&b[pos..pos + 2]) as i64);
            pos += 3;
        }
        44..=47 | 50 | 85 => {
            if pos + 13 > b.len() {
                return;
            }
            f.aerosol_type = Some(u16_be(&b[pos..pos + 2]) as i64);
            pos += 13;
        }
        48 | 49 => {
            if pos + 24 > b.len() {
                return;
            }
            f.aerosol_type = Some(u16_be(&b[pos..pos + 2]) as i64);
            pos += 24;
        }
        70..=73 => {
            if pos + 4 > b.len() {
                return;
            }
            pos += 4;
        }
        _ => {}
    }

    let ft_bytes = if pdt == 44 { 9usize } else { 11usize };
    if pos + ft_bytes > b.len() {
        return;
    }
    f.type_of_generating_process = b[pos] as i64;
    f.background_process = b[pos + 1] as i64;
    f.generating_process_identifier = b[pos + 2] as i64;
    f.indicator_of_unit_of_time_range = b[pos + 6] as i64;
    f.forecast_time = if pdt == 44 {
        u16_be(&b[pos + 7..pos + 9]) as i64
    } else {
        signed4(&b[pos + 7..pos + 11])
    };
    pos += ft_bytes;

    if matches!(pdt, 32..=34) {
        return;
    }

    if pos + 12 > b.len() {
        return;
    }
    let t1 = b[pos] as i64;
    f.type_of_first_fixed_surface = if t1 == 255 { None } else { Some(t1) };
    f.scale_factor_of_first_fixed_surface = signed1_opt(b[pos + 1]);
    f.scaled_value_of_first_fixed_surface = u32_opt(&b[pos + 2..pos + 6]);

    let t2 = b[pos + 6] as i64;
    f.type_of_second_fixed_surface = Some(t2);
    f.scale_factor_of_second_fixed_surface = signed1_opt(b[pos + 7]);
    f.scaled_value_of_second_fixed_surface = u32_opt(&b[pos + 8..pos + 12]);
    pos += 12;

    match pdt {
        1 | 11 | 41 | 43 | 45 | 47 | 54 | 58 | 59 | 63 | 68 | 71 | 73 | 77 | 79 | 85 => {
            if pos + 3 <= b.len() {
                *number = Some(b[pos + 1] as i64);
                *total_number = Some(b[pos + 2] as i64);
                pos += 3;
            }
        }
        2 | 12 => {
            if pos + 2 <= b.len() {
                f.derived_forecast = Some(b[pos] as i64);
                *total_number = Some(b[pos + 1] as i64);
                pos += 2;
            }
        }
        5 | 9 => {
            if pos + 13 <= b.len() {
                f.probability_type = Some(b[pos + 2] as i64);
                f.scale_factor_of_lower_limit = signed1_opt(b[pos + 3]);
                f.scaled_value_of_lower_limit = signed4_opt(&b[pos + 4..pos + 8]);
                f.scale_factor_of_upper_limit = signed1_opt(b[pos + 8]);
                f.scaled_value_of_upper_limit = signed4_opt(&b[pos + 9..pos + 13]);
                pos += 13;
            }
        }
        6 | 10 => {
            if pos < b.len() {
                f.percentile_value = Some(b[pos] as i64);
                pos += 1;
            }
        }
        _ => {}
    }

    if gribx_registry::dispatch::is_statistical_pdt(pdt) && pos + 12 <= b.len() {
        let ey = u16_be(&b[pos..pos + 2]) as i64;
        let em = b[pos + 2] as i64;
        let ed = b[pos + 3] as i64;
        let eh = b[pos + 4] as i64;
        let emin = b[pos + 5] as i64;
        let esec = b[pos + 6] as i64;
        f.end_of_overall_time_interval = Some((ey, em, ed, eh, emin, esec));
        let nr = b[pos + 7] as usize;
        pos += 12;
        for _ in 0..nr {
            if pos + 12 > b.len() {
                break;
            }
            f.time_ranges.push(Grib2TimeRangeSpec {
                type_of_statistical_processing: b[pos] as i64,
                type_of_time_increment: b[pos + 1] as i64,
                indicator_of_unit_for_time_range: b[pos + 2] as i64,
                length_of_time_range: u32_be(&b[pos + 3..pos + 7]) as i64,
                indicator_of_unit_for_time_increment: b[pos + 7] as i64,
                time_increment: u32_be(&b[pos + 8..pos + 12]) as i64,
            });
            pos += 12;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::OutputSlice;
    use crate::decode::{
        decode_batch_f32_file, decode_batch_f64_file, decode_grib_ranges, DecodeOptions, RangeSpec,
    };

    struct VecShared(Vec<u8>);

    impl SharedBytes for VecShared {
        fn as_slice(&self) -> &[u8] {
            &self.0
        }
    }

    fn wrap_chunk(bytes: &[u8]) -> Arc<dyn SharedBytes> {
        Arc::new(VecShared(bytes.to_vec()))
    }

    fn make_grib1_msg(param: u8, level: u16, vals: [u8; 4], pv_ibm: Option<&[u32]>) -> Vec<u8> {
        let mut s1 = vec![0u8; 28];
        s1[0..3].copy_from_slice(&28u32.to_be_bytes()[1..4]);
        s1[3] = 128;
        s1[4] = 98;
        s1[5] = 1;
        s1[6] = 255;
        s1[7] = 0x80; // has sec2
        s1[8] = param;
        s1[9] = 100; // isobaricInhPa
        s1[10..12].copy_from_slice(&level.to_be_bytes());
        s1[12] = 24;
        s1[13] = 1;
        s1[14] = 1;
        s1[24] = 21;

        let pv_count = pv_ibm.map_or(0, |p| p.len());
        let sec2_len = 32 + 4 * pv_count;
        let mut s2 = vec![0u8; sec2_len];
        s2[0..3].copy_from_slice(&(sec2_len as u32).to_be_bytes()[1..4]);
        s2[3] = pv_count as u8;
        s2[4] = if pv_count > 0 { 33 } else { 255 };
        s2[5] = 0; // regular_ll
        s2[6..8].copy_from_slice(&2u16.to_be_bytes());
        s2[8..10].copy_from_slice(&2u16.to_be_bytes());
        s2[10..13].copy_from_slice(&[0x01, 0x5f, 0x90]); // 90.0
        s2[16] = 0x80;
        s2[17..20].copy_from_slice(&[0x81, 0x5f, 0x90]); // -90.0
        s2[20..23].copy_from_slice(&[0x05, 0x7e, 0x40]); // 359.0
        s2[23..25].copy_from_slice(&1000u16.to_be_bytes());
        s2[25..27].copy_from_slice(&1000u16.to_be_bytes());
        if let Some(pv) = pv_ibm {
            for (i, &w) in pv.iter().enumerate() {
                s2[32 + 4 * i..36 + 4 * i].copy_from_slice(&w.to_be_bytes());
            }
        }

        let sec4_len = 11 + 4;
        let mut s4 = vec![0u8; sec4_len];
        s4[0..3].copy_from_slice(&(sec4_len as u32).to_be_bytes()[1..4]);
        s4[10] = 8; // 8 bpv
        s4[11..15].copy_from_slice(&vals);

        let total_len = 8 + s1.len() + s2.len() + s4.len() + 4;
        let mut msg = Vec::with_capacity(total_len);
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&(total_len as u32).to_be_bytes()[1..4]);
        msg.push(1);
        msg.extend_from_slice(&s1);
        msg.extend_from_slice(&s2);
        msg.extend_from_slice(&s4);
        msg.extend_from_slice(b"7777");
        msg
    }

    fn make_grib2_sec3_ll() -> Vec<u8> {
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&4u32.to_be_bytes());
        s3[30..34].copy_from_slice(&2u32.to_be_bytes());
        s3[34..38].copy_from_slice(&2u32.to_be_bytes());
        s3[54] = 0x30;
        s3
    }

    fn make_grib2_sec4_to_7(level: u32, vals: [f64; 4], pv: Option<&[f32]>) -> Vec<u8> {
        let nv = pv.map_or(0, |p| p.len());
        let s4_len = 34 + 4 * nv;
        let mut s4 = vec![0u8; s4_len];
        s4[0..4].copy_from_slice(&(s4_len as u32).to_be_bytes());
        s4[4] = 4;
        s4[5..7].copy_from_slice(&(nv as u16).to_be_bytes());
        s4[11] = 1;
        s4[18] = 1;
        s4[22] = 100; // isobaricInPa
        s4[24..28].copy_from_slice(&level.to_be_bytes());
        s4[28] = 255;
        if let Some(p) = pv {
            for (i, &v) in p.iter().enumerate() {
                s4[34 + 4 * i..38 + 4 * i].copy_from_slice(&v.to_be_bytes());
            }
        }

        let mut s5 = vec![0u8; 12];
        s5[0..4].copy_from_slice(&12u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&4u32.to_be_bytes());
        s5[9..11].copy_from_slice(&4u16.to_be_bytes()); // Template 5.4 IEEE
        s5[11] = 2; // 64-bit IEEE

        let s6 = [0, 0, 0, 6, 6, 255];

        let mut s7 = Vec::with_capacity(37);
        s7.extend_from_slice(&37u32.to_be_bytes());
        s7.push(7);
        for v in vals {
            s7.extend_from_slice(&v.to_be_bytes());
        }

        let mut out = Vec::with_capacity(s4.len() + s5.len() + s6.len() + s7.len());
        out.extend_from_slice(&s4);
        out.extend_from_slice(&s5);
        out.extend_from_slice(&s6);
        out.extend_from_slice(&s7);
        out
    }

    fn make_grib2_msg(fields: &[(u32, [f64; 4], Option<&[f32]>)]) -> Vec<u8> {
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
        msg.extend_from_slice(&make_grib2_sec3_ll());

        for &(level, vals, pv) in fields {
            msg.extend_from_slice(&make_grib2_sec4_to_7(level, vals, pv));
        }

        msg.extend_from_slice(b"7777");
        let total = msg.len() as u64;
        msg[len_pos..len_pos + 8].copy_from_slice(&total.to_be_bytes());
        msg
    }

    fn assert_chunks_parity(
        concat: &[u8],
        chunks: Vec<Arc<dyn SharedBytes>>,
        skip_corrupted: bool,
    ) {
        let ref_gf = GribFile::from_bytes_with_options(concat.to_vec(), skip_corrupted);
        let chunk_gf = GribFile::from_chunks_with_options(chunks, skip_corrupted);

        assert_eq!(chunk_gf.skipped_offsets(), ref_gf.skipped_offsets());
        assert_eq!(chunk_gf.submessages().len(), ref_gf.submessages().len());

        let reg = Registry::global();
        let ref_meta = ref_gf.resolve_all_meta(reg, false, false);
        let chunk_meta = chunk_gf.resolve_all_meta(reg, false, false);
        assert_eq!(chunk_meta.len(), ref_meta.len());

        for i in 0..ref_meta.len() {
            assert_eq!(
                chunk_gf.logical_msg_offset(i),
                ref_gf.submessages()[i].msg_offset
            );
            assert_eq!(chunk_meta[i].msg_offset, ref_meta[i].msg_offset);
            assert_eq!(chunk_meta[i].msg_len, ref_meta[i].msg_len);
            assert_eq!(chunk_meta[i].sub_index, ref_meta[i].sub_index);
            assert_eq!(
                chunk_meta[i].resolved.short_name,
                ref_meta[i].resolved.short_name
            );
            assert_eq!(chunk_meta[i].resolved.level, ref_meta[i].resolved.level);
            assert_eq!(chunk_meta[i].md5_grid_section, ref_meta[i].md5_grid_section);
            assert_eq!(
                chunk_meta[i].grid.number_of_points,
                ref_meta[i].grid.number_of_points
            );

            // Verify lazy read_submessage_pv parity even when resolve_all_meta had read_pv=false
            assert_eq!(chunk_gf.read_submessage_pv(i), ref_gf.read_submessage_pv(i));

            // Verify GribJump partial decode parity
            let ranges = [RangeSpec { start: 1, len: 2 }];
            let mut ref_jump = vec![0.0_f64; 2];
            let mut chunk_jump = vec![0.0_f64; 2];
            let mut ref_os = OutputSlice::F64(&mut ref_jump);
            let mut chunk_os = OutputSlice::F64(&mut chunk_jump);
            decode_grib_ranges(
                ref_gf.as_bytes(),
                &ref_gf.submessages()[i],
                &ref_meta[i].grid,
                None,
                DecodeOptions::default(),
                &ranges,
                &mut ref_os,
            )
            .unwrap();
            decode_grib_ranges(
                chunk_gf.submessage_bytes(i),
                &chunk_gf.submessages()[i],
                &chunk_meta[i].grid,
                None,
                DecodeOptions::default(),
                &ranges,
                &mut chunk_os,
            )
            .unwrap();
            assert_eq!(chunk_jump, ref_jump);
        }

        // Verify full metadata with read_pv=true
        let ref_meta_pv = ref_gf.resolve_all_meta(reg, false, true);
        let chunk_meta_pv = chunk_gf.resolve_all_meta(reg, false, true);
        for i in 0..ref_meta_pv.len() {
            assert_eq!(chunk_meta_pv[i].pv, ref_meta_pv[i].pv);
        }

        // Verify decode_batch_f64_file & decode_batch_f32_file bit-exact parity
        if !ref_meta.is_empty() {
            let indices: Vec<usize> = (0..ref_meta.len()).collect();
            let ref_grids: Vec<&GridInfo> = ref_meta.iter().map(|m| &m.grid).collect();
            let chunk_grids: Vec<&GridInfo> = chunk_meta.iter().map(|m| &m.grid).collect();
            let stride = ref_grids[0].number_of_points;

            let mut ref_f64 = vec![0.0_f64; indices.len() * stride];
            let mut chunk_f64 = vec![0.0_f64; indices.len() * stride];
            decode_batch_f64_file(
                &ref_gf,
                &indices,
                &ref_grids,
                stride,
                DecodeOptions::default(),
                &mut ref_f64,
            )
            .unwrap();
            decode_batch_f64_file(
                &chunk_gf,
                &indices,
                &chunk_grids,
                stride,
                DecodeOptions::default(),
                &mut chunk_f64,
            )
            .unwrap();
            assert_eq!(chunk_f64, ref_f64);

            let mut ref_f32 = vec![0.0_f32; indices.len() * stride];
            let mut chunk_f32 = vec![0.0_f32; indices.len() * stride];
            decode_batch_f32_file(
                &ref_gf,
                &indices,
                &ref_grids,
                stride,
                DecodeOptions::default(),
                &mut ref_f32,
            )
            .unwrap();
            decode_batch_f32_file(
                &chunk_gf,
                &indices,
                &chunk_grids,
                stride,
                DecodeOptions::default(),
                &mut chunk_f32,
            )
            .unwrap();
            assert_eq!(chunk_f32, ref_f32);
        }
    }

    #[test]
    fn chunks_whole_and_multi_message_zero_copy() {
        let m1 = make_grib1_msg(130, 500, [1, 2, 3, 4], Some(&[0x4110_0000, 0x4120_0000]));
        let m2 = make_grib2_msg(&[
            (50_000, [10.0, 20.0, 30.0, 40.0], Some(&[1.5_f32, 2.5_f32])),
            (85_000, [5.0, 6.0, 7.0, 8.0], None),
        ]);
        let m3 = make_grib1_msg(130, 850, [9, 8, 7, 6], None);

        let mut concat = Vec::new();
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(&m3);

        // Whole-message chunk + multi-message chunk
        let mut c2 = Vec::new();
        c2.extend_from_slice(&m2);
        c2.extend_from_slice(&m3);
        let chunks = vec![wrap_chunk(&m1), wrap_chunk(&c2)];
        let chunk_gf = GribFile::from_chunks_with_options(chunks.clone(), false);
        assert_eq!(chunk_gf.submessages().len(), 4);
        assert_eq!(chunk_gf.submessage_chunks, vec![0, 1, 1, 1]);
        assert_chunks_parity(&concat, chunks, false);

        // Verify lazy PV values specifically
        assert_eq!(chunk_gf.read_submessage_pv(0), Some(vec![1.0, 2.0]));
        assert_eq!(chunk_gf.read_submessage_pv(1), Some(vec![1.5, 2.5]));
        assert_eq!(chunk_gf.read_submessage_pv(2), None);
        assert_eq!(chunk_gf.read_submessage_pv(3), None);
    }

    #[test]
    fn chunks_mid_magic_mid_header_three_chunks_empty_and_1byte_splits() {
        let m1 = make_grib1_msg(130, 500, [11, 12, 13, 14], Some(&[0x4110_0000]));
        let m2 = make_grib2_msg(&[
            (10_000, [1.25, -3.5, 4.5, 0.0], Some(&[0.5_f32, 1.5_f32])),
            (20_000, [2.25, 3.5, -4.5, 8.0], None),
        ]);
        let m3 = make_grib2_msg(&[(30_000, [9.0, 8.0, 7.0, 6.0], None)]);

        let mut concat = Vec::new();
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(b"junk_pad");
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(&m3);

        // Split right inside m2's "GRIB" magic ("G" | "RI" | "B" + header) and span across 3 chunks + empty chunks!
        let m2_start = m1.len() + 8;
        let split1 = m2_start + 1; // ends with 'G'
        let split2 = m2_start + 3; // ends with "RI"
        let split3 = m2_start + 12; // mid-8-byte GRIB2 length
        let split4 = m2_start + m2.len() + 10; // spans m2 end and into m3

        let chunks = vec![
            wrap_chunk(&[]),
            wrap_chunk(&concat[..split1]),
            wrap_chunk(&[]),
            wrap_chunk(&concat[split1..split2]),
            wrap_chunk(&concat[split2..split3]),
            wrap_chunk(&concat[split3..split4]),
            wrap_chunk(&[]),
            wrap_chunk(&concat[split4..]),
            wrap_chunk(&[]),
        ];
        assert_chunks_parity(&concat, chunks, false);

        // Arbitrary 2-chunk splits at multiple offsets
        for split in [1, 2, 3, 7, 16, m1.len() - 2, m2_start + 2, concat.len() - 1] {
            let chunks_2 = vec![wrap_chunk(&concat[..split]), wrap_chunk(&concat[split..])];
            assert_chunks_parity(&concat, chunks_2, false);
        }

        // Extreme 1-byte chunk splits across the entire stream
        let one_byte_chunks: Vec<Arc<dyn SharedBytes>> =
            concat.iter().map(|&b| wrap_chunk(&[b])).collect();
        assert_chunks_parity(&concat, one_byte_chunks, false);
    }

    #[test]
    fn chunks_skip_corrupted_and_as_bytes_behavior() {
        let m1 = make_grib1_msg(130, 500, [1, 2, 3, 4], None);
        let m2 = make_grib2_msg(&[(50_000, [1.0, 2.0, 3.0, 4.0], None)]);

        let mut concat = Vec::new();
        // Corrupted GRIB2 with wrong trailer, plus truncated GRIB2 header at end
        concat.extend_from_slice(b"GRIB\0\0\0\x02");
        concat.extend_from_slice(&32u64.to_be_bytes());
        concat.extend_from_slice(&[0u8; 16]); // no "7777"
        concat.extend_from_slice(&m1);
        concat.extend_from_slice(b"GRIB\0\0\0\x01");
        concat.extend_from_slice(&[0u8; 40]); // corrupted GRIB1
        concat.extend_from_slice(&m2);
        concat.extend_from_slice(b"GRIB\0\0\0\x02\0\0"); // truncated GRIB2 (<16 bytes)

        let split1 = 10; // mid-corrupted header
        let split2 = 32 + m1.len() / 2; // mid-m1
        let split3 = concat.len() - 5; // mid-truncated tail
        let chunks = vec![
            wrap_chunk(&concat[..split1]),
            wrap_chunk(&concat[split1..split2]),
            wrap_chunk(&concat[split2..split3]),
            wrap_chunk(&concat[split3..]),
        ];
        assert_chunks_parity(&concat, chunks, true);

        // Empty and single-chunk as_bytes() work; multi-chunk as_bytes() panics
        let empty_gf = GribFile::from_chunks_with_options(Vec::new(), false);
        assert_eq!(empty_gf.as_bytes(), &[]);

        let single_gf = GribFile::from_chunks_with_options(vec![wrap_chunk(&m1)], false);
        assert_eq!(single_gf.as_bytes(), m1.as_slice());

        let multi_gf =
            GribFile::from_chunks_with_options(vec![wrap_chunk(&m1), wrap_chunk(&m2)], false);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = multi_gf.as_bytes();
        }));
        assert!(panicked.is_err());
    }
}
