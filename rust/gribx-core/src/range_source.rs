//! Positioned byte-range I/O abstractions (`ByteRangeSource`), zero-mmap file/remote/chunked
//! adapters, header-only scanner, and lightweight [`JumpStats`] telemetry.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::bitstream::{u16_be, u24_be, u32_be, u64_be};
use crate::error::{DecodeError, HeaderError};
use crate::header::{SectionSpan, SharedBytes, SubmessageRef};
use crate::remote_index::{try_coalesce_byte_ranges, ByteSpan};

/// Default gap threshold (64 KiB) for coalescing remote/chunked byte-range reads.
pub const DEFAULT_SOURCE_MAX_GAP_BYTES: u64 = 64 * 1024;
/// Default maximum single coalesced read size (8 MiB).
pub const DEFAULT_SOURCE_MAX_CHUNK_BYTES: u64 = 8 * 1024 * 1024;

/// Positioned byte-range reader abstraction for in-memory slices, unmapped OS files
/// (`pread` / `read_exact_at` / `seek_read`), multi-chunk buffers, and remote Range fetchers.
pub trait ByteRangeSource: Send + Sync {
    /// Total known byte length of the underlying stream, if available.
    fn total_len(&self) -> Option<u64>;

    /// Read exactly `buf.len()` bytes starting at byte `offset`.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError>;

    /// Read `len` bytes starting at `offset` into an owned buffer.
    fn read_range(&self, offset: u64, len: usize) -> Result<Vec<u8>, DecodeError> {
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.read_exact_at(offset, &mut buf)?;
        }
        Ok(buf)
    }

    /// Read a batch of `(offset, len)` byte spans.
    ///
    /// Adapters such as [`RemoteRangeSource`] override this to coalesce adjacent spans
    /// before issuing remote requests.
    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>, DecodeError> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            out.push(self.read_range(offset, len)?);
        }
        Ok(out)
    }

    /// Borrow a zero-copy slice when the source is backed by one contiguous memory buffer.
    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        None
    }
}

#[inline]
fn read_slice_exact_at(slice: &[u8], offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
    if buf.is_empty() {
        return Ok(());
    }
    let off = usize::try_from(offset).map_err(|_| DecodeError::Truncated {
        offset: usize::MAX,
        msg: "byte range offset exceeds addressable memory",
    })?;
    let end = off.checked_add(buf.len()).ok_or(DecodeError::Truncated {
        offset: off,
        msg: "byte range end overflow",
    })?;
    if end > slice.len() {
        return Err(DecodeError::Truncated {
            offset: slice.len(),
            msg: "byte range extends past end of slice",
        });
    }
    buf.copy_from_slice(&slice[off..end]);
    Ok(())
}

impl ByteRangeSource for [u8] {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        read_slice_exact_at(self, offset, buf)
    }

    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl ByteRangeSource for &[u8] {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        read_slice_exact_at(self, offset, buf)
    }

    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        Some(self)
    }
}

impl ByteRangeSource for Vec<u8> {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        read_slice_exact_at(self.as_slice(), offset, buf)
    }

    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        Some(self.as_slice())
    }
}

impl ByteRangeSource for Arc<[u8]> {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.len() as u64)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        read_slice_exact_at(self.as_ref(), offset, buf)
    }

    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        Some(self.as_ref())
    }
}

#[inline]
fn file_read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        let _ = &mut offset;
        let _ = &mut buf;
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            match file.seek_read(buf, offset) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "failed to fill whole buffer via seek_read",
                    ));
                }
                Ok(n) => {
                    offset += n as u64;
                    let tmp = buf;
                    buf = &mut tmp[n..];
                }
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, &mut offset, &mut buf);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positioned file read is unsupported on this platform",
        ))
    }
}

impl ByteRangeSource for File {
    fn total_len(&self) -> Option<u64> {
        self.metadata().ok().map(|m| m.len())
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        if buf.is_empty() {
            return Ok(());
        }
        file_read_exact_at(self, offset, buf).map_err(|source| DecodeError::Io { offset, source })
    }
}

/// Positioned OS file reader (`pread` / `read_exact_at` on Unix, `seek_read` on Windows)
/// that reads only requested byte ranges without `mmap`-ing multi-GiB files.
#[derive(Debug)]
pub struct PositionedFileSource {
    file: File,
    len: u64,
}

impl PositionedFileSource {
    /// Open `path` read-only and cache its file length.
    pub fn open(path: &Path) -> Result<Self, HeaderError> {
        let file = File::open(path).map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let meta = file.metadata().map_err(|source| HeaderError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Ok(Self {
            file,
            len: meta.len(),
        })
    }

    /// Wrap an already-open [`File`] and cache its byte length.
    pub fn from_file(file: File) -> io::Result<Self> {
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }

    /// Return the underlying [`File`] reference.
    #[inline]
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Return total file byte length.
    #[inline]
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Return `true` if the file has 0 bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl ByteRangeSource for PositionedFileSource {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.len)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(DecodeError::Truncated {
                offset: usize::MAX,
                msg: "positioned file read offset overflow",
            })?;
        if end > self.len {
            return Err(DecodeError::Truncated {
                offset: usize::try_from(self.len).unwrap_or(usize::MAX),
                msg: "positioned file read extends past EOF",
            });
        }
        file_read_exact_at(&self.file, offset, buf)
            .map_err(|source| DecodeError::Io { offset, source })
    }
}

/// Multi-chunk in-memory [`ByteRangeSource`] supporting reads across chunk boundaries.
pub struct ChunkedRangeSource {
    chunks: Vec<Arc<dyn SharedBytes>>,
    chunk_starts: Vec<u64>,
    total_len: u64,
}

impl ChunkedRangeSource {
    /// Wrap a sequence of [`SharedBytes`] chunks into a contiguous virtual byte-range source.
    pub fn from_shared(chunks: Vec<Arc<dyn SharedBytes>>) -> Self {
        let mut chunk_starts = Vec::with_capacity(chunks.len());
        let mut total = 0u64;
        for c in &chunks {
            chunk_starts.push(total);
            total = total.saturating_add(c.as_slice().len() as u64);
        }
        Self {
            chunks,
            chunk_starts,
            total_len: total,
        }
    }

    /// Wrap owned byte vectors into a [`ChunkedRangeSource`].
    pub fn from_vecs(chunks: Vec<Vec<u8>>) -> Self {
        struct VecShared(Vec<u8>);
        impl SharedBytes for VecShared {
            #[inline]
            fn as_slice(&self) -> &[u8] {
                &self.0
            }
        }
        let shared = chunks
            .into_iter()
            .map(|v| Arc::new(VecShared(v)) as Arc<dyn SharedBytes>)
            .collect();
        Self::from_shared(shared)
    }
}

impl ByteRangeSource for ChunkedRangeSource {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        Some(self.total_len)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        if buf.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(DecodeError::Truncated {
                offset: usize::MAX,
                msg: "chunked range end overflow",
            })?;
        if end > self.total_len {
            return Err(DecodeError::Truncated {
                offset: usize::try_from(self.total_len).unwrap_or(usize::MAX),
                msg: "chunked range extends past total length",
            });
        }

        let mut chunk_idx = self
            .chunk_starts
            .partition_point(|&s| s <= offset)
            .saturating_sub(1);
        let mut cur_off = offset;
        let mut dst_pos = 0usize;
        while dst_pos < buf.len() {
            let chunk = self.chunks[chunk_idx].as_slice();
            let local_start = (cur_off - self.chunk_starts[chunk_idx]) as usize;
            let avail = chunk.len().saturating_sub(local_start);
            let take = avail.min(buf.len() - dst_pos);
            if take > 0 {
                buf[dst_pos..dst_pos + take]
                    .copy_from_slice(&chunk[local_start..local_start + take]);
                cur_off += take as u64;
                dst_pos += take;
            }
            chunk_idx += 1;
        }
        Ok(())
    }

    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        if self.chunks.len() == 1 {
            Some(self.chunks[0].as_slice())
        } else {
            None
        }
    }
}

/// Callback-backed remote byte-range adapter with automatic [`try_coalesce_byte_ranges`] merging.
pub struct RemoteRangeSource<F> {
    fetcher: F,
    total_len: Option<u64>,
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
}

impl<F> RemoteRangeSource<F>
where
    F: Fn(u64, usize) -> Result<Vec<u8>, DecodeError> + Send + Sync,
{
    /// Create a remote adapter over a single-range `fetcher(offset, len)` callback.
    pub fn new(fetcher: F, total_len: Option<u64>) -> Self {
        Self {
            fetcher,
            total_len,
            max_gap_bytes: DEFAULT_SOURCE_MAX_GAP_BYTES,
            max_chunk_bytes: DEFAULT_SOURCE_MAX_CHUNK_BYTES,
        }
    }

    /// Override coalescing thresholds (`max_gap_bytes`, `max_chunk_bytes`).
    pub fn with_coalesce_limits(mut self, max_gap_bytes: u64, max_chunk_bytes: u64) -> Self {
        self.max_gap_bytes = max_gap_bytes;
        self.max_chunk_bytes = max_chunk_bytes;
        self
    }
}

impl<F> ByteRangeSource for RemoteRangeSource<F>
where
    F: Fn(u64, usize) -> Result<Vec<u8>, DecodeError> + Send + Sync,
{
    #[inline]
    fn total_len(&self) -> Option<u64> {
        self.total_len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        if buf.is_empty() {
            return Ok(());
        }
        let fetched = (self.fetcher)(offset, buf.len())?;
        if fetched.len() < buf.len() {
            return Err(DecodeError::Truncated {
                offset: fetched.len(),
                msg: "remote fetcher returned fewer bytes than requested",
            });
        }
        buf.copy_from_slice(&fetched[..buf.len()]);
        Ok(())
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>, DecodeError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let spans: Vec<ByteSpan> = ranges
            .iter()
            .enumerate()
            .map(|(id, &(offset, len))| ByteSpan {
                id,
                offset,
                length: len as u64,
            })
            .collect();
        let coalesced = try_coalesce_byte_ranges(&spans, self.max_gap_bytes, self.max_chunk_bytes)
            .map_err(|e| DecodeError::InvalidData { msg: e.to_string() })?;
        let mut out = vec![Vec::new(); ranges.len()];
        for cr in coalesced {
            let need = usize::try_from(cr.byte_len()).map_err(|_| DecodeError::InvalidData {
                msg: "coalesced remote range exceeds usize::MAX".to_string(),
            })?;
            let chunk = (self.fetcher)(cr.start, need)?;
            if chunk.len() < need {
                return Err(DecodeError::Truncated {
                    offset: chunk.len(),
                    msg: "remote fetcher returned fewer bytes than coalesced range",
                });
            }
            for item in cr.items {
                let end = item.rel_offset.checked_add(item.length).ok_or_else(|| {
                    DecodeError::InvalidData {
                        msg: "coalesced slice bounds overflow".to_string(),
                    }
                })?;
                let slice =
                    chunk
                        .get(item.rel_offset..end)
                        .ok_or_else(|| DecodeError::Truncated {
                            offset: chunk.len(),
                            msg: "coalesced slice exceeds fetched range buffer",
                        })?;
                out[item.id] = slice.to_vec();
            }
        }
        Ok(out)
    }
}

/// Thread-safe byte-counting wrapper around any [`ByteRangeSource`] for [`JumpStats`] telemetry.
pub struct CountingRangeSource<'a, S: ?Sized> {
    inner: &'a S,
    bytes_read: AtomicU64,
    read_calls: AtomicUsize,
}

impl<'a, S: ByteRangeSource + ?Sized> CountingRangeSource<'a, S> {
    /// Wrap `inner` with zero initial byte counts.
    #[inline]
    pub fn new(inner: &'a S) -> Self {
        Self {
            inner,
            bytes_read: AtomicU64::new(0),
            read_calls: AtomicUsize::new(0),
        }
    }

    /// Record logical bytes read externally (e.g. from an already-buffered contiguous slice).
    #[inline]
    pub fn record_bytes(&self, bytes: u64, calls: usize) {
        self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
        self.read_calls.fetch_add(calls, Ordering::Relaxed);
    }

    /// Total bytes read through this wrapper so far.
    #[inline]
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }

    /// Total `read_exact_at` / `read_ranges` calls issued so far.
    #[inline]
    pub fn read_calls(&self) -> usize {
        self.read_calls.load(Ordering::Relaxed)
    }
}

impl<S: ByteRangeSource + ?Sized> ByteRangeSource for CountingRangeSource<'_, S> {
    #[inline]
    fn total_len(&self) -> Option<u64> {
        self.inner.total_len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        self.inner.read_exact_at(offset, buf)?;
        self.bytes_read
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn read_ranges(&self, ranges: &[(u64, usize)]) -> Result<Vec<Vec<u8>>, DecodeError> {
        let res = self.inner.read_ranges(ranges)?;
        let bytes: u64 = res.iter().map(|b| b.len() as u64).sum();
        if !ranges.is_empty() {
            self.bytes_read.fetch_add(bytes, Ordering::Relaxed);
            self.read_calls.fetch_add(ranges.len(), Ordering::Relaxed);
        }
        Ok(res)
    }

    #[inline]
    fn as_slice_if_contiguous(&self) -> Option<&[u8]> {
        self.inner.as_slice_if_contiguous()
    }
}

/// Lightweight telemetry reported by positioned/remote partial jump decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JumpStats {
    pub bytes_read: u64,
    pub message_bytes: u64,
    pub ranges_before: usize,
    pub ranges_after: usize,
    pub strategy: &'static str,
}

impl JumpStats {
    /// Bytes saved relative to reading the entire target message (`message_bytes - bytes_read`).
    #[inline]
    pub fn bytes_saved(&self) -> u64 {
        self.message_bytes.saturating_sub(self.bytes_read)
    }

    /// Fraction of message bytes avoided (`1.0 - bytes_read / message_bytes`).
    #[inline]
    pub fn savings_ratio(&self) -> f64 {
        if self.message_bytes == 0 {
            0.0
        } else {
            1.0 - (self.bytes_read as f64 / self.message_bytes as f64)
        }
    }
}

fn find_magic_in_source<S: ByteRangeSource + ?Sized>(
    source: &S,
    start: u64,
    total_len: u64,
) -> Result<Option<u64>, DecodeError> {
    if start + 8 <= total_len {
        let mut head = [0u8; 4];
        source.read_exact_at(start, &mut head)?;
        if &head == b"GRIB" {
            return Ok(Some(start));
        }
    }
    let mut pos = start;
    let mut buf = [0u8; 4096];
    while pos + 8 <= total_len {
        let take = ((total_len - pos) as usize).min(buf.len());
        source.read_exact_at(pos, &mut buf[..take])?;
        if let Some(rel) = buf[..take].windows(4).position(|w| w == b"GRIB") {
            return Ok(Some(pos + rel as u64));
        }
        if pos + take as u64 >= total_len {
            break;
        }
        pos += (take - 3) as u64;
    }
    Ok(None)
}

/// Scan GRIB1/GRIB2 message boundaries and section spans from any [`ByteRangeSource`]
/// WITHOUT reading Section 7 payloads or `mmap`-ing the file.
pub fn scan_headers_from_source<S: ByteRangeSource + ?Sized>(
    source: &S,
    skip_corrupted: bool,
) -> Result<Vec<SubmessageRef>, HeaderError> {
    let total_len = source.total_len().ok_or_else(|| HeaderError::Io {
        path: "<range-source>".to_string(),
        source: io::Error::new(
            io::ErrorKind::InvalidInput,
            "ByteRangeSource::total_len() must be known for header scanning",
        ),
    })?;

    let mut out = Vec::new();
    let mut pos = 0u64;

    while pos + 8 <= total_len {
        let Some(msg_start) =
            find_magic_in_source(source, pos, total_len).map_err(|e| HeaderError::Io {
                path: "<range-source>".to_string(),
                source: io::Error::other(e.to_string()),
            })?
        else {
            break;
        };
        if msg_start + 8 > total_len {
            break;
        }
        let mut s0_head = [0u8; 8];
        if source.read_exact_at(msg_start, &mut s0_head).is_err() {
            break;
        }
        let edition = s0_head[7];
        match edition {
            1 => {
                let raw_tlen = u24_be(&s0_head[4..7]) as u64;
                let mut cursor = msg_start + 8;
                let mut sec1_hdr = [0u8; 8];
                if cursor + 8 > total_len || source.read_exact_at(cursor, &mut sec1_hdr).is_err() {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let sec1_len = u24_be(&sec1_hdr[0..3]);
                if sec1_len < 28 || cursor + sec1_len as u64 > total_len {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let sec1 = Some(SectionSpan {
                    offset: cursor as usize,
                    len: sec1_len,
                });
                let flags = sec1_hdr[7];
                let has_sec2 = (flags & 0x80) != 0;
                let has_sec3 = (flags & 0x40) != 0;
                cursor += sec1_len as u64;

                let mut sec2 = None;
                if has_sec2 {
                    let mut h = [0u8; 3];
                    if cursor + 3 > total_len || source.read_exact_at(cursor, &mut h).is_err() {
                        if skip_corrupted {
                            pos = msg_start + 4;
                            continue;
                        }
                        break;
                    }
                    let slen = u24_be(&h);
                    if slen < 6 || cursor + slen as u64 > total_len {
                        if skip_corrupted {
                            pos = msg_start + 4;
                            continue;
                        }
                        break;
                    }
                    sec2 = Some(SectionSpan {
                        offset: cursor as usize,
                        len: slen,
                    });
                    cursor += slen as u64;
                }

                let mut sec3 = None;
                if has_sec3 {
                    let mut h = [0u8; 3];
                    if cursor + 3 > total_len || source.read_exact_at(cursor, &mut h).is_err() {
                        if skip_corrupted {
                            pos = msg_start + 4;
                            continue;
                        }
                        break;
                    }
                    let slen = u24_be(&h);
                    if slen < 6 || cursor + slen as u64 > total_len {
                        if skip_corrupted {
                            pos = msg_start + 4;
                            continue;
                        }
                        break;
                    }
                    sec3 = Some(SectionSpan {
                        offset: cursor as usize,
                        len: slen,
                    });
                    cursor += slen as u64;
                }

                let mut sec4_hdr = [0u8; 3];
                if cursor + 3 > total_len || source.read_exact_at(cursor, &mut sec4_hdr).is_err() {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let coded_sec4_len = u24_be(&sec4_hdr);
                let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
                    ((raw_tlen & 0x7f_ffff) * 120)
                        .saturating_sub(coded_sec4_len as u64)
                        .saturating_add(4)
                } else {
                    raw_tlen
                };
                if actual_total < 40
                    || msg_start
                        .checked_add(actual_total)
                        .is_none_or(|end| end > total_len)
                {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let msg_body_end = msg_start + actual_total - 4;
                let Some(sec4_len) = msg_body_end
                    .checked_sub(cursor)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v >= 4)
                else {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                };
                let mut trail = [0u8; 4];
                if source
                    .read_exact_at(msg_start + actual_total - 4, &mut trail)
                    .is_err()
                    || &trail != b"7777"
                {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                out.push(SubmessageRef {
                    msg_offset: msg_start as usize,
                    msg_len: actual_total as usize,
                    sub_index: 0,
                    edition: 1,
                    discipline: 0,
                    sections: [
                        None,
                        sec1,
                        sec2,
                        sec3,
                        Some(SectionSpan {
                            offset: cursor as usize,
                            len: sec4_len,
                        }),
                        None,
                        None,
                        None,
                    ],
                    md5_grid_section: [0u8; 16],
                });
                pos = msg_start + actual_total;
            }
            2 => {
                let mut s0_tail = [0u8; 8];
                if msg_start + 16 > total_len
                    || source.read_exact_at(msg_start + 8, &mut s0_tail).is_err()
                {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let discipline = s0_head[6];
                let msg_len = u64_be(&s0_tail);
                if msg_len < 20
                    || msg_start
                        .checked_add(msg_len)
                        .is_none_or(|end| end > total_len)
                {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                let mut trail = [0u8; 4];
                if source
                    .read_exact_at(msg_start + msg_len - 4, &mut trail)
                    .is_err()
                    || &trail != b"7777"
                {
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }

                let msg_end = msg_start + msg_len - 4;
                let mut cursor = msg_start + 16;
                let mut sec1 = None;
                let mut sec2 = None;
                let mut sec3 = None;
                let mut sec4 = None;
                let mut sec5 = None;
                let mut sec6 = None;
                let mut prev_sec6 = None;
                let mut sub_index = 0u32;
                let saved_len = out.len();
                let mut valid = true;

                while cursor + 5 <= msg_end {
                    let mut sh = [0u8; 6];
                    let take = ((msg_end - cursor) as usize).min(6);
                    if source.read_exact_at(cursor, &mut sh[..take]).is_err() {
                        valid = false;
                        break;
                    }
                    if &sh[..4] == b"7777" {
                        break;
                    }
                    let sec_len = u32_be(&sh[..4]) as u64;
                    let sec_num = sh[4];
                    if sec_len < 5 || cursor.checked_add(sec_len).is_none_or(|end| end > msg_end) {
                        valid = false;
                        break;
                    }
                    let span = SectionSpan {
                        offset: cursor as usize,
                        len: sec_len as usize,
                    };
                    match sec_num {
                        1 => {
                            sec1 = Some(span);
                            sec2 = None;
                            sec3 = None;
                            sec4 = None;
                            sec5 = None;
                            sec6 = None;
                        }
                        2 => {
                            sec2 = Some(span);
                            sec4 = None;
                            sec5 = None;
                            sec6 = None;
                        }
                        3 => {
                            sec3 = Some(span);
                            sec4 = None;
                            sec5 = None;
                            sec6 = None;
                        }
                        4 => {
                            sec4 = Some(span);
                            sec5 = None;
                            sec6 = None;
                        }
                        5 => {
                            sec5 = Some(span);
                        }
                        6 => {
                            if sec_len >= 6 && sh[5] == 254 {
                                sec6 = prev_sec6;
                            } else {
                                sec6 = Some(span);
                                if sec_len >= 6 && sh[5] == 0 {
                                    prev_sec6 = Some(span);
                                }
                            }
                        }
                        7 => {
                            if sec1.is_some() && sec3.is_some() && sec4.is_some() && sec5.is_some()
                            {
                                out.push(SubmessageRef {
                                    msg_offset: msg_start as usize,
                                    msg_len: msg_len as usize,
                                    sub_index,
                                    edition: 2,
                                    discipline,
                                    sections: [
                                        None,
                                        sec1,
                                        sec2,
                                        sec3,
                                        sec4,
                                        sec5,
                                        sec6,
                                        Some(span),
                                    ],
                                    md5_grid_section: [0u8; 16],
                                });
                                sub_index += 1;
                            } else {
                                valid = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                    cursor += sec_len;
                }

                if !valid || out.len() == saved_len {
                    out.truncate(saved_len);
                    if skip_corrupted {
                        pos = msg_start + 4;
                        continue;
                    }
                    break;
                }
                pos = msg_start + msg_len;
            }
            _ => {
                pos = msg_start + 4;
            }
        }
    }

    // Also compute GRIB2 Section 3 / GRIB1 Section 2 length sanity if needed; md5 left 0 until resolved.
    let _ = u16_be;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        encode_grib2_message, Grib2EncodeSpec, GridSpec, InputValues, PackingSpec,
    };
    use std::io::Write;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn byte_range_sources_read_exact_and_coalesce() {
        let payload: Vec<u8> = (0u8..=255).cycle().take(1024).collect();

        // 1. Slice source
        let slice_src: &[u8] = &payload;
        assert_eq!(slice_src.total_len(), Some(1024));
        assert!(slice_src.as_slice_if_contiguous().is_some());
        let mut buf = [0u8; 16];
        slice_src.read_exact_at(100, &mut buf).unwrap();
        assert_eq!(&buf, &payload[100..116]);

        // 2. PositionedFileSource without mmap
        let tmp_dir = std::env::temp_dir();
        let tmp_path = tmp_dir.join(format!("gribx_range_src_{}.bin", std::process::id()));
        {
            let mut f = File::create(&tmp_path).unwrap();
            f.write_all(&payload).unwrap();
        }
        let file_src = PositionedFileSource::open(&tmp_path).unwrap();
        assert_eq!(file_src.total_len(), Some(1024));
        assert!(file_src.as_slice_if_contiguous().is_none());
        let mut file_buf = [0u8; 32];
        file_src.read_exact_at(500, &mut file_buf).unwrap();
        assert_eq!(&file_buf, &payload[500..532]);
        assert!(file_src.read_exact_at(1020, &mut buf).is_err());
        let _ = std::fs::remove_file(&tmp_path);

        // 3. ChunkedRangeSource spanning chunk boundaries
        let chunk_src = ChunkedRangeSource::from_vecs(vec![
            payload[0..300].to_vec(),
            payload[300..700].to_vec(),
            payload[700..1024].to_vec(),
        ]);
        assert_eq!(chunk_src.total_len(), Some(1024));
        let cross = chunk_src.read_range(290, 30).unwrap();
        assert_eq!(cross, payload[290..320]);

        // 4. RemoteRangeSource coalescing nearby ranges
        let calls = AtomicUsize::new(0);
        let remote_src = RemoteRangeSource::new(
            |off, len| {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(payload[off as usize..off as usize + len].to_vec())
            },
            Some(1024),
        )
        .with_coalesce_limits(64, 512);
        let got = remote_src
            .read_ranges(&[(10, 10), (30, 10), (400, 12)])
            .unwrap();
        assert_eq!(got[0], payload[10..20]);
        assert_eq!(got[1], payload[30..40]);
        assert_eq!(got[2], payload[400..412]);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn scan_headers_from_positioned_file_skips_sec7() {
        let mut spec = Grib2EncodeSpec::default();
        spec.grid = GridSpec::RegularLl {
            ni: 20,
            nj: 10,
            lat_first: 45.0,
            lat_last: -45.0,
            lon_first: 0.0,
            lon_last: 342.0,
            di: None,
            dj: None,
            i_scans_negatively: false,
            j_scans_positively: false,
            j_points_are_consecutive: false,
            alternative_row_scanning: false,
            uv_relative_to_grid: false,
        };
        let vals: Vec<f64> = (0..200).map(|i| 250.0 + i as f64 * 0.1).collect();
        let m1 = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        let m2 = encode_grib2_message(
            InputValues::F64(&vals),
            &spec,
            PackingSpec::Ieee { precision: 2 },
        )
        .unwrap();
        let mut combined = Vec::with_capacity(m1.len() + m2.len());
        combined.extend_from_slice(&m1);
        combined.extend_from_slice(&m2);

        let counting = CountingRangeSource::new(&combined);
        let subs = scan_headers_from_source(&counting, false).unwrap();
        assert_eq!(subs.len(), 2);
        assert_eq!(subs[0].msg_offset, 0);
        assert_eq!(subs[0].msg_len, m1.len());
        assert_eq!(subs[1].msg_offset, m1.len());
        assert_eq!(subs[1].msg_len, m2.len());
        // Header-only scan reads far less than total message bytes
        assert!(counting.bytes_read() < (combined.len() / 3) as u64);
    }

    #[test]
    fn untrusted_remote_ranges_and_overflow_headers_rejected_cleanly() {
        let remote_src = RemoteRangeSource::new(|_, _| Ok(Vec::new()), Some(64));
        assert!(remote_src.read_ranges(&[(u64::MAX, 10)]).is_err());

        // GRIB2 with msg_start = 4 and msg_len = u64::MAX - 2 (wraps u64::MAX + 2 if unchecked).
        let mut bad_g2 = vec![0u8; 64];
        bad_g2[4..8].copy_from_slice(b"GRIB");
        bad_g2[11] = 2;
        bad_g2[12..20].copy_from_slice(&(u64::MAX - 2).to_be_bytes());
        assert!(scan_headers_from_source(&bad_g2, false).unwrap().is_empty());

        // GRIB1 where sec1_len reaches past actual_total - 4 so cursor > msg_body_end.
        let mut bad_g1 = vec![0u8; 50];
        bad_g1[0..4].copy_from_slice(b"GRIB");
        bad_g1[4..7].copy_from_slice(&[0, 0, 44]); // total_len = 44
        bad_g1[7] = 1;
        bad_g1[8..11].copy_from_slice(&[0, 0, 34]); // sec1_len = 34 -> cursor = 42 > 44 - 4 = 40
        bad_g1[15] = 0; // no sec2/sec3
        bad_g1[40..44].copy_from_slice(b"7777");
        assert!(scan_headers_from_source(&bad_g1, false).unwrap().is_empty());
    }
}
