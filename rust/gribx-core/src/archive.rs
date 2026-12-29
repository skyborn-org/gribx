//! Pure-Rust transparent reader for compressed and archived GRIB containers
//! (`.zip`, `.tar`, `.grib.gz`, `.grib.zst`, `.tar.gz`, `.tar.zst`).

#![cfg_attr(
    not(test),
    deny(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_possible_wrap,
    )
)]
//!
//! Design invariants:
//! - Callers perform an O(1) `b"GRIB"` check before calling into this module so
//!   plain uncompressed GRIB files incur zero container-inspection overhead.
//! - Uncompressed `STORE` (method=0) ZIP members and TAR members preserve zero-copy
//!   access directly on `Arc<Mmap>` sub-slices (zero heap copies, zero temp files).
//! - `DEFLATE` ZIP members, `.grib.gz`, and `.grib.zst` streams decompress purely
//!   in Rust with bounded memory/member guards and CRC32 verification.
//! - Non-GRIB sidecar members inside multi-member `.zip`/`.tar` archives are
//!   skipped gracefully while preserving member/submessage order.

use std::fs::File;
use std::io::{self, BufReader, Cursor, Read};
use std::path::Path;
use std::sync::Arc;

use flate2::read::{DeflateDecoder, MultiGzDecoder};
use memmap2::Mmap;

use crate::error::{DecodeError, HeaderError};
use crate::header::SharedBytes;
use crate::range_source::ByteRangeSource;

/// Maximum number of archive entries permitted in a single `.zip` or `.tar` container.
pub const DEFAULT_MAX_ARCHIVE_MEMBERS: usize = 4096;

/// Default maximum total decompressed bytes (`2 GiB`) across an archive or compressed stream.
pub const DEFAULT_MAX_ARCHIVE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Default maximum Central Directory byte size (`64 MiB`) permitted when probing a remote ZIP.
pub const DEFAULT_MAX_ZIP_CD_BYTES: usize = 64 * 1024 * 1024;

/// Default initial tail probe window (`4 KiB`) when probing a remote ZIP EOCD over Range requests.
pub const DEFAULT_ZIP_INITIAL_TAIL_BYTES: usize = 4096;

/// Environment variable overriding [`DEFAULT_MAX_ARCHIVE_BYTES`].
pub const MAX_ARCHIVE_BYTES_ENV: &str = "GRIBX_MAX_ARCHIVE_BYTES";

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const ZSTD_SKIPPABLE_MASK: u32 = 0xFFFF_FFF0;
const ZSTD_SKIPPABLE_BASE: u32 = 0x184D_2A50;
/// Zstd Seekable Format skippable frame magic (`0x184D2A5E`).
pub const ZSTD_SEEKABLE_MAGIC: u32 = 0x184D_2A5E;

const ZIP_LFH_SIG: [u8; 4] = [0x50, 0x4B, 0x03, 0x04];
const ZIP_CD_SIG: [u8; 4] = [0x50, 0x4B, 0x01, 0x02];
const ZIP_EOCD_SIG: [u8; 4] = [0x50, 0x4B, 0x05, 0x06];
const ZIP64_EOCD_SIG: [u8; 4] = [0x50, 0x4B, 0x06, 0x06];
const ZIP64_LOCATOR_SIG: [u8; 4] = [0x50, 0x4B, 0x06, 0x07];
const ZIP_EOCD_MIN_BYTES: usize = 22;
const ZIP_MAX_COMMENT_BYTES: usize = 65535;
const ZIP64_LOCATOR_BYTES: usize = 20;
const ZIP64_EOCD_MIN_BYTES: usize = 56;
const ZIP_LFH_FIXED_BYTES: usize = 30;
const ZIP_CD_FIXED_BYTES: usize = 46;

/// Metadata for one entry parsed from a ZIP Central Directory without reading entry payloads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZipCentralDirEntry {
    pub name: String,
    pub method: u16,
    pub flags: u16,
    pub crc32: u32,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
}

/// Configurable bounds for probing a ZIP Central Directory over a [`ByteRangeSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZipProbeOptions {
    pub max_members: usize,
    pub max_cd_bytes: usize,
    pub initial_tail_bytes: usize,
}

impl Default for ZipProbeOptions {
    fn default() -> Self {
        Self {
            max_members: DEFAULT_MAX_ARCHIVE_MEMBERS,
            max_cd_bytes: DEFAULT_MAX_ZIP_CD_BYTES,
            initial_tail_bytes: DEFAULT_ZIP_INITIAL_TAIL_BYTES,
        }
    }
}

const TAR_BLOCK_SIZE: usize = 512;
const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Supported archive and compression container kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerKind {
    Zip,
    Tar,
    Gzip,
    Zstd,
}

struct MmapSlice {
    mmap: Arc<Mmap>,
    offset: usize,
    len: usize,
}

impl SharedBytes for MmapSlice {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.mmap
            .get(self.offset..self.offset.saturating_add(self.len))
            .unwrap_or(&[])
    }
}

struct SharedSlice {
    owner: Arc<dyn SharedBytes>,
    offset: usize,
    len: usize,
}

impl SharedBytes for SharedSlice {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.owner
            .as_slice()
            .get(self.offset..self.offset.saturating_add(self.len))
            .unwrap_or(&[])
    }
}

struct OwnedVecBytes(Vec<u8>);

impl SharedBytes for OwnedVecBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

#[inline]
fn archive_err(path: &Path, kind: io::ErrorKind, msg: impl Into<String>) -> HeaderError {
    HeaderError::Io {
        path: path.display().to_string(),
        source: io::Error::new(kind, msg.into()),
    }
}

#[inline]
fn is_zstd_magic(head: &[u8]) -> bool {
    let Some(magic) = head.get(..4) else {
        return false;
    };
    if magic == ZSTD_MAGIC {
        return true;
    }
    let Ok(arr) = <[u8; 4]>::try_from(magic) else {
        return false;
    };
    let le = u32::from_le_bytes(arr);
    (le & ZSTD_SKIPPABLE_MASK) == ZSTD_SKIPPABLE_BASE
}

#[inline]
fn contains_grib_magic(data: &[u8]) -> bool {
    if data.len() < 8 {
        return false;
    }
    if data.get(..4) == Some(b"GRIB".as_slice()) {
        return true;
    }
    data.windows(4).any(|w| w == b"GRIB")
}

/// Detect whether a file header prefix (`<= 512` bytes) identifies a supported container.
///
/// Returns `None` immediately when the slice begins with `b"GRIB"` or does not match
/// ZIP, GZIP, ZSTD (standard or skippable/seekable frame), or POSIX USTAR/PAX TAR.
#[inline]
pub fn detect_container_kind_from_prefix(head: &[u8]) -> Option<ContainerKind> {
    if head.get(..4) == Some(b"GRIB".as_slice()) {
        return None;
    }
    if let Some(p) = head.get(..4) {
        if p == ZIP_LFH_SIG || p == ZIP_EOCD_SIG {
            return Some(ContainerKind::Zip);
        }
    }
    if head.first() == Some(&0x1F) && head.get(1) == Some(&0x8B) {
        return Some(ContainerKind::Gzip);
    }
    if head.len() >= 4 && is_zstd_magic(head) {
        return Some(ContainerKind::Zstd);
    }
    if let Some(block) = head.get(..TAR_BLOCK_SIZE) {
        if is_tar_header_block(block) {
            return Some(ContainerKind::Tar);
        }
    }
    None
}

/// Lightweight O(1) check on `path` reading at most 512 bytes to detect whether it is a container.
pub fn is_container_path(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut head = [0u8; TAR_BLOCK_SIZE];
    let mut total = 0usize;
    while total < head.len() {
        let Some(dst) = head.get_mut(total..) else {
            break;
        };
        match f.read(dst) {
            Ok(0) => break,
            Ok(n) => {
                total = total.saturating_add(n);
                if total >= 4 && head.get(..4) == Some(b"GRIB".as_slice()) {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    head.get(..total)
        .and_then(detect_container_kind_from_prefix)
        .is_some()
}

/// Resolve the decompressed-byte limit from `GRIBX_MAX_ARCHIVE_BYTES` or [`DEFAULT_MAX_ARCHIVE_BYTES`].
pub fn resolve_max_archive_bytes() -> Result<usize, HeaderError> {
    match std::env::var(MAX_ARCHIVE_BYTES_ENV) {
        Ok(val) => {
            let trimmed = val.trim();
            let parsed = trimmed.parse::<u64>().map_err(|_| HeaderError::Io {
                path: MAX_ARCHIVE_BYTES_ENV.to_string(),
                source: io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid {MAX_ARCHIVE_BYTES_ENV} value {trimmed:?}"),
                ),
            })?;
            usize::try_from(parsed).map_err(|_| HeaderError::Io {
                path: MAX_ARCHIVE_BYTES_ENV.to_string(),
                source: io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{MAX_ARCHIVE_BYTES_ENV} value {trimmed:?} overflows usize"),
                ),
            })
        }
        Err(_) => Ok(DEFAULT_MAX_ARCHIVE_BYTES),
    }
}

/// Open `path`, memory-map it, and extract GRIB member byte chunks from `kind`.
pub fn open_container_from_path(
    path: &Path,
    kind: ContainerKind,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let file = File::open(path).map_err(|source| HeaderError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let meta = file.metadata().map_err(|source| HeaderError::Io {
        path: path.display().to_string(),
        source,
    })?;
    if meta.len() == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: Read-only mapping of an immutable scientific data container.
    let mmap = unsafe { Mmap::map(&file) }.map_err(|source| HeaderError::Io {
        path: path.display().to_string(),
        source,
    })?;
    open_container_chunks(Arc::new(mmap), path, kind)
}

/// Extract ordered GRIB byte chunks from a memory-mapped archive or compressed container.
pub fn open_container_chunks(
    mmap: Arc<Mmap>,
    path: &Path,
    kind: ContainerKind,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let max_bytes = resolve_max_archive_bytes()?;
    open_container_chunks_with_limits(mmap, path, kind, DEFAULT_MAX_ARCHIVE_MEMBERS, max_bytes)
}

/// Extract ordered GRIB byte chunks from an in-memory archive or compressed buffer with explicit limits.
pub fn open_container_bytes_with_limits(
    bytes: Vec<u8>,
    path: &Path,
    kind: ContainerKind,
    max_members: usize,
    max_bytes: usize,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let owner: Arc<dyn SharedBytes> = Arc::new(OwnedVecBytes(bytes));
    open_container_shared_with_limits(owner, path, kind, max_members, max_bytes)
}

fn open_container_shared_with_limits(
    owner: Arc<dyn SharedBytes>,
    path: &Path,
    kind: ContainerKind,
    max_members: usize,
    max_bytes: usize,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let data = owner.as_slice();
    match kind {
        ContainerKind::Zip => parse_zip_chunks(owner.clone(), path, max_members, max_bytes),
        ContainerKind::Tar => {
            let data_len = data.len();
            parse_tar_slice(data, data_len, path, max_members, &|offset, len| {
                Arc::new(SharedSlice {
                    owner: Arc::clone(&owner),
                    offset,
                    len,
                })
            })
        }
        ContainerKind::Gzip => {
            let decompressed = read_bounded(
                MultiGzDecoder::new(Cursor::new(data)),
                max_bytes,
                path,
                "gzip",
            )?;
            finalize_decompressed_stream(decompressed, path, max_members)
        }
        ContainerKind::Zstd => {
            let decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(data))
                .map_err(|e| archive_err(path, e.kind(), format!("invalid zstd stream: {e}")))?;
            let decompressed = read_bounded(decoder, max_bytes, path, "zstd")?;
            finalize_decompressed_stream(decompressed, path, max_members)
        }
    }
}

pub(crate) fn open_container_chunks_with_limits(
    mmap: Arc<Mmap>,
    path: &Path,
    kind: ContainerKind,
    max_members: usize,
    max_bytes: usize,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let data_len = mmap.len();
    match kind {
        ContainerKind::Zip => {
            let owner: Arc<dyn SharedBytes> = Arc::new(MmapSlice {
                mmap,
                offset: 0,
                len: data_len,
            });
            parse_zip_chunks(owner, path, max_members, max_bytes)
        }
        ContainerKind::Tar => {
            let data_ref: &[u8] = &mmap[..];
            parse_tar_slice(data_ref, data_len, path, max_members, &|offset, len| {
                Arc::new(MmapSlice {
                    mmap: Arc::clone(&mmap),
                    offset,
                    len,
                })
            })
        }
        ContainerKind::Gzip => {
            let decompressed = read_bounded(
                MultiGzDecoder::new(Cursor::new(&mmap[..])),
                max_bytes,
                path,
                "gzip",
            )?;
            finalize_decompressed_stream(decompressed, path, max_members)
        }
        ContainerKind::Zstd => {
            let decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(&mmap[..]))
                .map_err(|e| archive_err(path, e.kind(), format!("invalid zstd stream: {e}")))?;
            let decompressed = read_bounded(decoder, max_bytes, path, "zstd")?;
            finalize_decompressed_stream(decompressed, path, max_members)
        }
    }
}

fn finalize_decompressed_stream(
    decompressed: Vec<u8>,
    path: &Path,
    max_members: usize,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    if decompressed.is_empty() {
        return Ok(Vec::new());
    }
    if decompressed
        .get(..TAR_BLOCK_SIZE)
        .is_some_and(is_tar_header_block)
    {
        let total_len = decompressed.len();
        let owner: Arc<dyn SharedBytes> = Arc::new(OwnedVecBytes(decompressed));
        let owner_for_slices = Arc::clone(&owner);
        return parse_tar_slice(
            owner.as_slice(),
            total_len,
            path,
            max_members,
            &|offset, len| {
                Arc::new(SharedSlice {
                    owner: Arc::clone(&owner_for_slices),
                    offset,
                    len,
                })
            },
        );
    }
    if contains_grib_magic(&decompressed) {
        Ok(vec![Arc::new(OwnedVecBytes(decompressed))])
    } else {
        Ok(Vec::new())
    }
}

fn read_bounded<R: Read>(
    mut reader: R,
    max_bytes: usize,
    path: &Path,
    label: &str,
) -> Result<Vec<u8>, HeaderError> {
    let mut out = Vec::new();
    let mut buf = [0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = reader.read(&mut buf).map_err(|e| {
            archive_err(
                path,
                e.kind(),
                format!("failed to decompress {label} stream: {e}"),
            )
        })?;
        if n == 0 {
            break;
        }
        let next_len = out.len().checked_add(n).ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!("{label} decompressed size overflow"),
            )
        })?;
        if next_len > max_bytes {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!(
                    "{label} decompressed output exceeds limit of {max_bytes} bytes (override with {MAX_ARCHIVE_BYTES_ENV})"
                ),
            ));
        }
        if let Some(slice) = buf.get(..n) {
            out.extend_from_slice(slice);
        }
    }
    Ok(out)
}

const ZSTD_PREFIX_CHUNK_BYTES: usize = 8192;

fn is_truncated_zstd_err(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::UnexpectedEof {
        return true;
    }
    let msg = err.to_string();
    msg.contains("unexpected end of file")
        || msg.contains("Src size is incorrect")
        || msg.contains("truncated")
}

fn read_zstd_prefix_impl<R: Read>(
    mut reader: R,
    max_bytes: usize,
    allow_truncated: bool,
    path: &Path,
) -> Result<Vec<u8>, HeaderError> {
    let mut out = Vec::with_capacity(max_bytes.min(STREAM_CHUNK_BYTES));
    let mut buf = [0u8; ZSTD_PREFIX_CHUNK_BYTES];
    while out.len() < max_bytes {
        let want = max_bytes.saturating_sub(out.len()).min(buf.len());
        let Some(dst) = buf.get_mut(..want) else {
            break;
        };
        match reader.read(dst) {
            Ok(0) => break,
            Ok(n) => {
                if let Some(slice) = buf.get(..n) {
                    out.extend_from_slice(slice);
                }
            }
            Err(e) if allow_truncated && !out.is_empty() && is_truncated_zstd_err(&e) => break,
            Err(e) => {
                return Err(archive_err(
                    path,
                    e.kind(),
                    format!("failed to decompress zstd stream: {e}"),
                ));
            }
        }
    }
    Ok(out)
}

/// Decompress at most `max_bytes` from an in-memory ZSTD stream, stopping once
/// `max_bytes` have been produced (strict O(1) prefix probe for `.zst`/`.tar.zst`).
pub fn decompress_zstd_prefix(
    data: &[u8],
    max_bytes: usize,
    allow_truncated: bool,
) -> Result<Vec<u8>, HeaderError> {
    if max_bytes == 0 || data.is_empty() {
        return Ok(Vec::new());
    }
    let path = Path::new("<zstd-prefix>");
    let decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(data))
        .map_err(|e| archive_err(path, e.kind(), format!("invalid zstd stream: {e}")))?;
    read_zstd_prefix_impl(decoder, max_bytes, allow_truncated, path)
}

/// Decompress at most `max_bytes` from a ZSTD file on disk without reading the rest
/// of the file (strict O(1) prefix probe for `.zst`/`.tar.zst` paths).
pub fn decompress_zstd_file_prefix(path: &Path, max_bytes: usize) -> Result<Vec<u8>, HeaderError> {
    if max_bytes == 0 {
        return Ok(Vec::new());
    }
    let file = File::open(path)
        .map_err(|e| archive_err(path, e.kind(), format!("failed to open zstd file: {e}")))?;
    let decoder = zstd::stream::read::Decoder::new(BufReader::new(file))
        .map_err(|e| archive_err(path, e.kind(), format!("invalid zstd stream: {e}")))?;
    read_zstd_prefix_impl(decoder, max_bytes, false, path)
}

// ---------------------------------------------------------------------------
// ZIP Parser (EOCD / Zip64 / Central Directory / Local File Header)
// ---------------------------------------------------------------------------

#[inline]
fn slice_at(b: &[u8], off: usize, len: usize) -> Option<&[u8]> {
    let end = off.checked_add(len)?;
    b.get(off..end)
}

#[inline]
fn u16_le_at(b: &[u8], off: usize) -> Option<u16> {
    let arr: [u8; 2] = slice_at(b, off, 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

#[inline]
fn u32_le_at(b: &[u8], off: usize) -> Option<u32> {
    let arr: [u8; 4] = slice_at(b, off, 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[inline]
fn u64_le_at(b: &[u8], off: usize) -> Option<u64> {
    let arr: [u8; 8] = slice_at(b, off, 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn find_zip_eocd(data: &[u8], path: &Path) -> Result<usize, HeaderError> {
    let Some(max_off) = data.len().checked_sub(22) else {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            "truncated ZIP archive (shorter than 22-byte EOCD)",
        ));
    };
    let min_off = data.len().saturating_sub(22usize.saturating_add(65535));
    for pos in (min_off..=max_off).rev() {
        if slice_at(data, pos, 4) == Some(ZIP_EOCD_SIG.as_slice()) {
            let Some(comment_len) = u16_le_at(data, pos.saturating_add(20)).map(usize::from) else {
                continue;
            };
            if pos.checked_add(22).and_then(|v| v.checked_add(comment_len)) == Some(data.len()) {
                return Ok(pos);
            }
        }
    }
    Err(archive_err(
        path,
        io::ErrorKind::InvalidData,
        "invalid ZIP archive: End of Central Directory record not found",
    ))
}

struct Zip64Fields {
    uncomp: Option<u64>,
    comp: Option<u64>,
    offset: Option<u64>,
}

fn parse_zip64_extra(
    extra: &[u8],
    need_uncomp: bool,
    need_comp: bool,
    need_offset: bool,
    path: &Path,
) -> Result<Zip64Fields, HeaderError> {
    let mut pos = 0usize;
    while let (Some(header_id), Some(data_size)) = (
        u16_le_at(extra, pos),
        u16_le_at(extra, pos.saturating_add(2)).map(usize::from),
    ) {
        pos = pos.saturating_add(4);
        let Some(block) = slice_at(extra, pos, data_size) else {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                "truncated ZIP extra field",
            ));
        };
        if header_id == 0x0001 {
            let mut cur = 0usize;
            let uncomp = if need_uncomp {
                let Some(v) = u64_le_at(block, cur) else {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "truncated Zip64 uncompressed size in extra field",
                    ));
                };
                cur = cur.saturating_add(8);
                Some(v)
            } else {
                None
            };
            let comp = if need_comp {
                let Some(v) = u64_le_at(block, cur) else {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "truncated Zip64 compressed size in extra field",
                    ));
                };
                cur = cur.saturating_add(8);
                Some(v)
            } else {
                None
            };
            let offset = if need_offset {
                let Some(v) = u64_le_at(block, cur) else {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "truncated Zip64 local header offset in extra field",
                    ));
                };
                Some(v)
            } else {
                None
            };
            return Ok(Zip64Fields {
                uncomp,
                comp,
                offset,
            });
        }
        pos = pos.saturating_add(data_size);
    }
    Err(archive_err(
        path,
        io::ErrorKind::InvalidData,
        "missing Zip64 extended information extra field",
    ))
}

struct ParsedCdRecord {
    entry: ZipCentralDirEntry,
    next_pos: usize,
}

fn parse_zip_cd_record_at(
    cd_data: &[u8],
    cd_pos: usize,
    cd_end: usize,
    entry_idx: usize,
    path: &Path,
) -> Result<ParsedCdRecord, HeaderError> {
    if cd_pos
        .checked_add(ZIP_CD_FIXED_BYTES)
        .is_none_or(|e| e > cd_end)
        || slice_at(cd_data, cd_pos, 4) != Some(ZIP_CD_SIG.as_slice())
    {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!("corrupted ZIP central directory entry #{entry_idx}"),
        ));
    }
    let corrupt_cd = || {
        archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!("truncated ZIP central directory entry #{entry_idx}"),
        )
    };

    let flags = u16_le_at(cd_data, cd_pos.saturating_add(8)).ok_or_else(corrupt_cd)?;
    let method = u16_le_at(cd_data, cd_pos.saturating_add(10)).ok_or_else(corrupt_cd)?;
    let crc32 = u32_le_at(cd_data, cd_pos.saturating_add(16)).ok_or_else(corrupt_cd)?;
    let comp_size_32 = u32_le_at(cd_data, cd_pos.saturating_add(20)).ok_or_else(corrupt_cd)?;
    let uncomp_size_32 = u32_le_at(cd_data, cd_pos.saturating_add(24)).ok_or_else(corrupt_cd)?;
    let name_len = u16_le_at(cd_data, cd_pos.saturating_add(28))
        .map(usize::from)
        .ok_or_else(corrupt_cd)?;
    let extra_len = u16_le_at(cd_data, cd_pos.saturating_add(30))
        .map(usize::from)
        .ok_or_else(corrupt_cd)?;
    let comment_len = u16_le_at(cd_data, cd_pos.saturating_add(32))
        .map(usize::from)
        .ok_or_else(corrupt_cd)?;
    let lfh_offset_32 = u32_le_at(cd_data, cd_pos.saturating_add(42)).ok_or_else(corrupt_cd)?;

    let name_start = cd_pos.saturating_add(ZIP_CD_FIXED_BYTES);
    let extra_start = name_start.checked_add(name_len).ok_or_else(|| {
        archive_err(
            path,
            io::ErrorKind::InvalidData,
            "ZIP CD record size overflow",
        )
    })?;
    let next_pos = extra_start
        .checked_add(extra_len)
        .and_then(|v| v.checked_add(comment_len))
        .ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP CD record size overflow",
            )
        })?;
    if next_pos > cd_end {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            "truncated ZIP central directory record",
        ));
    }

    let name_bytes = slice_at(cd_data, name_start, name_len).ok_or_else(corrupt_cd)?;
    let extra_bytes = slice_at(cd_data, extra_start, extra_len).ok_or_else(corrupt_cd)?;

    let need_uncomp = uncomp_size_32 == 0xFFFF_FFFF;
    let need_comp = comp_size_32 == 0xFFFF_FFFF;
    let need_off = lfh_offset_32 == 0xFFFF_FFFF;
    let z64 = if need_uncomp || need_comp || need_off {
        parse_zip64_extra(extra_bytes, need_uncomp, need_comp, need_off, path)?
    } else {
        Zip64Fields {
            uncomp: None,
            comp: None,
            offset: None,
        }
    };

    Ok(ParsedCdRecord {
        entry: ZipCentralDirEntry {
            name: String::from_utf8_lossy(name_bytes).into_owned(),
            method,
            flags,
            crc32,
            compressed_size: z64.comp.unwrap_or(u64::from(comp_size_32)),
            uncompressed_size: z64.uncomp.unwrap_or(u64::from(uncomp_size_32)),
            local_header_offset: z64.offset.unwrap_or(u64::from(lfh_offset_32)),
        },
        next_pos,
    })
}

#[inline]
fn decode_err_to_archive_err(path: &Path, err: DecodeError) -> HeaderError {
    match err {
        DecodeError::Io { source, .. } => HeaderError::Io {
            path: path.display().to_string(),
            source,
        },
        other => archive_err(path, io::ErrorKind::InvalidData, other.to_string()),
    }
}

fn read_source_slice(
    source: &dyn ByteRangeSource,
    tail_start: u64,
    tail: &[u8],
    offset: u64,
    len: usize,
    path: &Path,
) -> Result<Vec<u8>, HeaderError> {
    let tail_end = tail_start.saturating_add(u64::try_from(tail.len()).unwrap_or(u64::MAX));
    let req_end = offset
        .checked_add(u64::try_from(len).unwrap_or(u64::MAX))
        .ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP range offset overflow",
            )
        })?;
    if offset >= tail_start && req_end <= tail_end {
        let rel = usize::try_from(offset.saturating_sub(tail_start)).map_err(|_| {
            archive_err(path, io::ErrorKind::InvalidData, "ZIP tail offset overflow")
        })?;
        if let Some(sub) = slice_at(tail, rel, len) {
            return Ok(sub.to_vec());
        }
    }
    source
        .read_range(offset, len)
        .map_err(|e| decode_err_to_archive_err(path, e))
}

/// Probe the Central Directory of a ZIP archive over any [`ByteRangeSource`] (HTTP Range,
/// cloud object store, or positioned file) without downloading member payloads.
pub fn probe_zip_central_directory_from_source(
    source: &dyn ByteRangeSource,
    label: &str,
) -> Result<Vec<ZipCentralDirEntry>, HeaderError> {
    probe_zip_central_directory_from_source_with_options(source, label, ZipProbeOptions::default())
}

/// Probe the Central Directory of a ZIP archive over any [`ByteRangeSource`] with explicit limits.
pub fn probe_zip_central_directory_from_source_with_options(
    source: &dyn ByteRangeSource,
    label: &str,
    opts: ZipProbeOptions,
) -> Result<Vec<ZipCentralDirEntry>, HeaderError> {
    let (_, entries) = parse_zip_eocd_and_cd_from_source(source, Path::new(label), opts)?;
    Ok(entries)
}

fn parse_zip_eocd_and_cd_from_source(
    source: &dyn ByteRangeSource,
    path: &Path,
    opts: ZipProbeOptions,
) -> Result<(u64, Vec<ZipCentralDirEntry>), HeaderError> {
    let total_len = source.total_len().ok_or_else(|| {
        archive_err(
            path,
            io::ErrorKind::InvalidInput,
            "ByteRangeSource::total_len() must be known for ZIP central-directory probing",
        )
    })?;
    let min_eocd_u64 = u64::try_from(ZIP_EOCD_MIN_BYTES).unwrap_or(22);
    if total_len < min_eocd_u64 {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            "truncated ZIP archive (shorter than 22-byte EOCD)",
        ));
    }

    let max_tail = ZIP_EOCD_MIN_BYTES.saturating_add(ZIP_MAX_COMMENT_BYTES);
    let first_window_cap = opts.initial_tail_bytes.clamp(ZIP_EOCD_MIN_BYTES, max_tail);
    let first_len =
        usize::try_from(total_len.min(u64::try_from(first_window_cap).unwrap_or(u64::MAX)))
            .unwrap_or(first_window_cap);
    let mut tail_start = total_len.saturating_sub(u64::try_from(first_len).unwrap_or(0));
    let mut tail = source
        .read_range(tail_start, first_len)
        .map_err(|e| decode_err_to_archive_err(path, e))?;

    let eocd_rel = match find_zip_eocd(&tail, path) {
        Ok(rel) => rel,
        Err(first_err) => {
            let full_len =
                usize::try_from(total_len.min(u64::try_from(max_tail).unwrap_or(u64::MAX)))
                    .unwrap_or(max_tail);
            if full_len <= first_len {
                return Err(first_err);
            }
            tail_start = total_len.saturating_sub(u64::try_from(full_len).unwrap_or(0));
            tail = source
                .read_range(tail_start, full_len)
                .map_err(|e| decode_err_to_archive_err(path, e))?;
            find_zip_eocd(&tail, path)?
        }
    };

    let eocd_abs = tail_start
        .checked_add(u64::try_from(eocd_rel).unwrap_or(u64::MAX))
        .ok_or_else(|| archive_err(path, io::ErrorKind::InvalidData, "ZIP EOCD offset overflow"))?;
    let corrupt_eocd = || archive_err(path, io::ErrorKind::InvalidData, "truncated ZIP EOCD");

    let disk_num = u16_le_at(&tail, eocd_rel.saturating_add(4)).ok_or_else(corrupt_eocd)?;
    let cd_disk = u16_le_at(&tail, eocd_rel.saturating_add(6)).ok_or_else(corrupt_eocd)?;
    let disk_entries = u16_le_at(&tail, eocd_rel.saturating_add(8)).ok_or_else(corrupt_eocd)?;
    let total_entries_16 =
        u16_le_at(&tail, eocd_rel.saturating_add(10)).ok_or_else(corrupt_eocd)?;
    let cd_size_32 = u32_le_at(&tail, eocd_rel.saturating_add(12)).ok_or_else(corrupt_eocd)?;
    let cd_offset_32 = u32_le_at(&tail, eocd_rel.saturating_add(16)).ok_or_else(corrupt_eocd)?;

    let (total_entries, cd_size, cd_offset, cd_end_limit): (usize, usize, u64, u64) =
        if total_entries_16 == 0xFFFF || cd_size_32 == 0xFFFF_FFFF || cd_offset_32 == 0xFFFF_FFFF {
            let loc_abs = eocd_abs
                .checked_sub(u64::try_from(ZIP64_LOCATOR_BYTES).unwrap_or(20))
                .ok_or_else(|| {
                    archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "invalid Zip64 archive: Zip64 EOCD locator not found",
                    )
                })?;
            let loc = read_source_slice(
                source,
                tail_start,
                &tail,
                loc_abs,
                ZIP64_LOCATOR_BYTES,
                path,
            )?;
            if slice_at(&loc, 0, 4) != Some(ZIP64_LOCATOR_SIG.as_slice()) {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    "invalid Zip64 archive: Zip64 EOCD locator not found",
                ));
            }
            let z64_disk = u32_le_at(&loc, 4).ok_or_else(corrupt_eocd)?;
            let z64_total_disks = u32_le_at(&loc, 16).ok_or_else(corrupt_eocd)?;
            if z64_disk != 0 || z64_total_disks != 1 {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    "multi-disk Zip64 archives are not supported",
                ));
            }
            let z64_eocd_off = u64_le_at(&loc, 8).ok_or_else(corrupt_eocd)?;
            if z64_eocd_off
                .checked_add(u64::try_from(ZIP64_EOCD_MIN_BYTES).unwrap_or(56))
                .is_none_or(|end| end > loc_abs)
            {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    "invalid Zip64 End of Central Directory record",
                ));
            }
            let z64 = read_source_slice(
                source,
                tail_start,
                &tail,
                z64_eocd_off,
                ZIP64_EOCD_MIN_BYTES,
                path,
            )?;
            if slice_at(&z64, 0, 4) != Some(ZIP64_EOCD_SIG.as_slice()) {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    "invalid Zip64 End of Central Directory record",
                ));
            }
            let entries_64 = u64_le_at(&z64, 32).ok_or_else(corrupt_eocd)?;
            let cd_size_64 = u64_le_at(&z64, 40).ok_or_else(corrupt_eocd)?;
            let cd_off_64 = u64_le_at(&z64, 48).ok_or_else(corrupt_eocd)?;
            (
                usize::try_from(entries_64).map_err(|_| {
                    archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "Zip64 entry count overflow",
                    )
                })?,
                usize::try_from(cd_size_64).map_err(|_| {
                    archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "Zip64 central dir size overflow",
                    )
                })?,
                cd_off_64,
                z64_eocd_off,
            )
        } else {
            if disk_num != 0 || cd_disk != 0 || disk_entries != total_entries_16 {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    "multi-disk ZIP archives are not supported",
                ));
            }
            (
                usize::from(total_entries_16),
                usize::try_from(cd_size_32).map_err(|_| {
                    archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "ZIP central dir size overflow",
                    )
                })?,
                u64::from(cd_offset_32),
                eocd_abs,
            )
        };

    if total_entries > opts.max_members {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP archive has {total_entries} entries, exceeding limit of {}",
                opts.max_members
            ),
        ));
    }
    if cd_size > opts.max_cd_bytes {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP central directory size {cd_size} exceeds limit of {} bytes",
                opts.max_cd_bytes
            ),
        ));
    }
    let cd_end_abs = cd_offset
        .checked_add(u64::try_from(cd_size).unwrap_or(u64::MAX))
        .ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP central directory bounds overflow",
            )
        })?;
    if cd_end_abs > cd_end_limit {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            "ZIP central directory extends past End of Central Directory",
        ));
    }

    let cd_bytes = read_source_slice(source, tail_start, &tail, cd_offset, cd_size, path)?;
    let mut entries = Vec::with_capacity(total_entries);
    let mut cd_pos = 0usize;
    for entry_idx in 0..total_entries {
        let rec = parse_zip_cd_record_at(&cd_bytes, cd_pos, cd_bytes.len(), entry_idx, path)?;
        cd_pos = rec.next_pos;
        entries.push(rec.entry);
    }
    Ok((cd_offset, entries))
}

fn parse_zip_lfh_data_offset(lfh: &[u8], lfh_offset: u64, path: &Path) -> Result<u64, HeaderError> {
    if slice_at(lfh, 0, 4) != Some(ZIP_LFH_SIG.as_slice()) {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!("corrupted ZIP local file header at offset {lfh_offset}"),
        ));
    }
    let lfh_name_len = u16_le_at(lfh, 26).map(u64::from).ok_or_else(|| {
        archive_err(
            path,
            io::ErrorKind::InvalidData,
            "truncated ZIP local file header",
        )
    })?;
    let lfh_extra_len = u16_le_at(lfh, 28).map(u64::from).ok_or_else(|| {
        archive_err(
            path,
            io::ErrorKind::InvalidData,
            "truncated ZIP local file header",
        )
    })?;
    lfh_offset
        .checked_add(u64::try_from(ZIP_LFH_FIXED_BYTES).unwrap_or(30))
        .and_then(|v| v.checked_add(lfh_name_len))
        .and_then(|v| v.checked_add(lfh_extra_len))
        .ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP payload offset overflow",
            )
        })
}

fn verify_zip_entry_crc(
    payload: &[u8],
    entry: &ZipCentralDirEntry,
    path: &Path,
) -> Result<(), HeaderError> {
    let actual_crc = crc32fast::hash(payload);
    if actual_crc != entry.crc32 {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP entry '{}' CRC32 mismatch: expected {:#010x}, got {actual_crc:#010x}",
                entry.name, entry.crc32
            ),
        ));
    }
    Ok(())
}

fn decompress_and_verify_zip_deflate(
    compressed: &[u8],
    entry: &ZipCentralDirEntry,
    uncomp_size: usize,
    max_bytes: usize,
    path: &Path,
) -> Result<Vec<u8>, HeaderError> {
    let decompressed = read_bounded(
        DeflateDecoder::new(Cursor::new(compressed)),
        max_bytes,
        path,
        "ZIP deflate",
    )?;
    if decompressed.len() != uncomp_size {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP entry '{}' size mismatch: expected {uncomp_size}, got {}",
                entry.name,
                decompressed.len()
            ),
        ));
    }
    verify_zip_entry_crc(&decompressed, entry, path)?;
    Ok(decompressed)
}

/// Resolve the exact byte offset where a ZIP entry's payload begins by reading its 30-byte
/// Local File Header over `source`, validating bounds against `source.total_len()`.
pub fn resolve_zip_entry_data_offset(
    source: &dyn ByteRangeSource,
    label: &str,
    entry: &ZipCentralDirEntry,
) -> Result<u64, HeaderError> {
    let path = Path::new(label);
    let lfh = source
        .read_range(entry.local_header_offset, ZIP_LFH_FIXED_BYTES)
        .map_err(|e| decode_err_to_archive_err(path, e))?;
    let data_start = parse_zip_lfh_data_offset(&lfh, entry.local_header_offset, path)?;
    if let Some(total_len) = source.total_len() {
        let data_end = data_start
            .checked_add(entry.compressed_size)
            .ok_or_else(|| {
                archive_err(path, io::ErrorKind::InvalidData, "ZIP payload end overflow")
            })?;
        if data_start > total_len || data_end > total_len {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP member payload extends past end of archive",
            ));
        }
    }
    Ok(data_start)
}

/// Read and (if DEFLATE-compressed) decompress a single ZIP entry from `source` using
/// bounded byte-range reads, verifying uncompressed length and CRC32 without fetching
/// any other archive members.
pub fn read_zip_entry_from_source(
    source: &dyn ByteRangeSource,
    label: &str,
    entry: &ZipCentralDirEntry,
    max_bytes: usize,
) -> Result<Vec<u8>, HeaderError> {
    let path = Path::new(label);
    if (entry.flags & 0x0001) != 0 {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!("encrypted ZIP entry '{}' is not supported", entry.name),
        ));
    }
    let comp_size = usize::try_from(entry.compressed_size)
        .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP comp size overflow"))?;
    let uncomp_size = usize::try_from(entry.uncompressed_size)
        .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP size overflow"))?;
    if uncomp_size > max_bytes {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP entry '{}' size {uncomp_size} exceeds limit of {max_bytes} bytes (override with {MAX_ARCHIVE_BYTES_ENV})",
                entry.name
            ),
        ));
    }
    // Bound compressed fetch size before allocating/reading to prevent crafted DEFLATE bloat.
    let max_comp = max_bytes
        .saturating_add(max_bytes.checked_div(16384).unwrap_or(0).saturating_mul(5))
        .saturating_add(64);
    if comp_size > max_comp {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            format!(
                "ZIP entry '{}' compressed size {comp_size} exceeds limit {max_comp} bytes",
                entry.name
            ),
        ));
    }
    let data_start = resolve_zip_entry_data_offset(source, label, entry)?;

    match entry.method {
        0 => {
            if comp_size != uncomp_size {
                return Err(archive_err(
                    path,
                    io::ErrorKind::InvalidData,
                    format!(
                        "corrupted STORE ZIP entry '{}': compressed size {comp_size} != uncompressed size {uncomp_size}",
                        entry.name
                    ),
                ));
            }
            let payload = source
                .read_range(data_start, comp_size)
                .map_err(|e| decode_err_to_archive_err(path, e))?;
            verify_zip_entry_crc(&payload, entry, path)?;
            Ok(payload)
        }
        8 => {
            let compressed = source
                .read_range(data_start, comp_size)
                .map_err(|e| decode_err_to_archive_err(path, e))?;
            decompress_and_verify_zip_deflate(&compressed, entry, uncomp_size, max_bytes, path)
        }
        other => Err(archive_err(
            path,
            io::ErrorKind::Unsupported,
            format!(
                "unsupported ZIP compression method {other} for entry '{}'",
                entry.name
            ),
        )),
    }
}

fn parse_zip_chunks(
    owner: Arc<dyn SharedBytes>,
    path: &Path,
    max_members: usize,
    max_bytes: usize,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError> {
    let data = owner.as_slice();
    let opts = ZipProbeOptions {
        max_members,
        max_cd_bytes: usize::MAX,
        initial_tail_bytes: data.len(),
    };
    let (cd_offset_u64, entries) = parse_zip_eocd_and_cd_from_source(&data, path, opts)?;
    let cd_offset = usize::try_from(cd_offset_u64)
        .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP CD offset overflow"))?;

    let mut chunks: Vec<Arc<dyn SharedBytes>> = Vec::new();
    let mut total_decompressed = 0usize;

    for entry in &entries {
        let uncomp_size = usize::try_from(entry.uncompressed_size)
            .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP size overflow"))?;
        let comp_size = usize::try_from(entry.compressed_size)
            .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP comp size overflow"))?;
        let lfh_offset = usize::try_from(entry.local_header_offset)
            .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "ZIP offset overflow"))?;

        if entry.name.ends_with('/') || (comp_size == 0 && uncomp_size == 0) {
            continue;
        }
        if (entry.flags & 0x0001) != 0 {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!("encrypted ZIP entry '{}' is not supported", entry.name),
            ));
        }

        if lfh_offset
            .checked_add(ZIP_LFH_FIXED_BYTES)
            .is_none_or(|end| end > cd_offset)
        {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!("corrupted ZIP local file header at offset {lfh_offset}"),
            ));
        }
        let Some(lfh) = slice_at(data, lfh_offset, ZIP_LFH_FIXED_BYTES) else {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!("corrupted ZIP local file header at offset {lfh_offset}"),
            ));
        };
        let data_start_u64 = parse_zip_lfh_data_offset(lfh, entry.local_header_offset, path)?;
        let data_start = usize::try_from(data_start_u64).map_err(|_| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP payload offset overflow",
            )
        })?;
        let data_end = data_start.checked_add(comp_size).ok_or_else(|| {
            archive_err(path, io::ErrorKind::InvalidData, "ZIP payload end overflow")
        })?;
        if data_end > cd_offset {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP member payload extends into central directory",
            ));
        }

        let Some(payload) = slice_at(data, data_start, comp_size) else {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                "ZIP member payload out of bounds",
            ));
        };
        match entry.method {
            0 => {
                if comp_size != uncomp_size {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        format!(
                            "corrupted STORE ZIP entry '{}': compressed size {comp_size} != uncompressed size {uncomp_size}",
                            entry.name
                        ),
                    ));
                }
                if contains_grib_magic(payload) {
                    chunks.push(Arc::new(SharedSlice {
                        owner: Arc::clone(&owner),
                        offset: data_start,
                        len: comp_size,
                    }));
                }
            }
            8 => {
                let remaining = max_bytes.saturating_sub(total_decompressed);
                if uncomp_size > remaining {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        format!(
                            "ZIP decompressed output exceeds limit of {max_bytes} bytes (override with {MAX_ARCHIVE_BYTES_ENV})"
                        ),
                    ));
                }
                let decompressed = decompress_and_verify_zip_deflate(
                    payload,
                    entry,
                    uncomp_size,
                    remaining,
                    path,
                )?;
                total_decompressed = total_decompressed.saturating_add(decompressed.len());
                if contains_grib_magic(&decompressed) {
                    chunks.push(Arc::new(OwnedVecBytes(decompressed)));
                }
            }
            other => {
                return Err(archive_err(
                    path,
                    io::ErrorKind::Unsupported,
                    format!(
                        "unsupported ZIP compression method {other} for entry '{}'",
                        entry.name
                    ),
                ));
            }
        }
    }

    Ok(chunks)
}

// ---------------------------------------------------------------------------
// TAR Parser (POSIX USTAR / PAX / GNU)
// ---------------------------------------------------------------------------

#[inline]
fn is_tar_header_block(block: &[u8]) -> bool {
    // POSIX USTAR (`ustar\0`) or GNU/PAX (`ustar `).
    if block.len() < TAR_BLOCK_SIZE || block.get(257..262) != Some(b"ustar".as_slice()) {
        return false;
    }
    verify_tar_checksum(block)
}

fn verify_tar_checksum(block: &[u8]) -> bool {
    let Some(stored) = block.get(148..156).and_then(parse_tar_octal) else {
        return false;
    };
    let Some(hdr) = block.get(..TAR_BLOCK_SIZE) else {
        return false;
    };
    let mut sum: u64 = 0;
    for (idx, &b) in hdr.iter().enumerate() {
        let term = if (148..156).contains(&idx) {
            u64::from(b' ')
        } else {
            u64::from(b)
        };
        sum = sum.saturating_add(term);
    }
    sum == stored
}

fn parse_tar_octal(field: &[u8]) -> Option<u64> {
    let mut val: u64 = 0;
    let mut saw_digit = false;
    for &b in field {
        if b == 0 || b == b' ' {
            if saw_digit {
                break;
            }
            continue;
        }
        if !(b'0'..=b'7').contains(&b) {
            return None;
        }
        saw_digit = true;
        val = val
            .checked_mul(8)?
            .checked_add(u64::from(b.saturating_sub(b'0')))?;
    }
    saw_digit.then_some(val)
}

fn parse_tar_size(field: &[u8], path: &Path) -> Result<usize, HeaderError> {
    let Some((&first, rest)) = field.split_first() else {
        return Err(archive_err(
            path,
            io::ErrorKind::InvalidData,
            "empty TAR size field",
        ));
    };
    let val_u64 = if (first & 0x80) != 0 {
        // GNU base-256 unsigned big-endian encoding.
        let mut acc: u64 = u64::from(first & 0x7F);
        for &b in rest {
            acc = acc
                .checked_shl(8)
                .and_then(|v| v.checked_add(u64::from(b)))
                .ok_or_else(|| {
                    archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        "TAR base-256 size overflow",
                    )
                })?;
        }
        acc
    } else if field.iter().all(|&b| b == 0 || b == b' ') {
        0
    } else {
        parse_tar_octal(field).ok_or_else(|| {
            archive_err(path, io::ErrorKind::InvalidData, "invalid TAR octal size")
        })?
    };
    usize::try_from(val_u64)
        .map_err(|_| archive_err(path, io::ErrorKind::InvalidData, "TAR entry size overflow"))
}

fn parse_pax_size_override(payload: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    while let Some(tail) = payload.get(pos..) {
        if tail.is_empty() {
            break;
        }
        let rel_space = tail.iter().position(|&b| b == b' ')?;
        let len_str = std::str::from_utf8(tail.get(..rel_space)?).ok()?;
        let rec_len: usize = len_str.parse().ok()?;
        let rec_end = pos.checked_add(rec_len)?;
        let val_start = pos.checked_add(rel_space)?.checked_add(1)?;
        if rec_len == 0 || rec_end > payload.len() || val_start > rec_end {
            break;
        }
        let rec = payload.get(val_start..rec_end)?;
        let trimmed = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(val_bytes) = trimmed.strip_prefix(b"size=") {
            if let Ok(s) = std::str::from_utf8(val_bytes) {
                if let Ok(parsed) = s.parse::<usize>() {
                    return Some(parsed);
                }
            }
        }
        pos = rec_end;
    }
    None
}

fn parse_tar_slice<F>(
    data: &[u8],
    total_len: usize,
    path: &Path,
    max_members: usize,
    make_slice: &F,
) -> Result<Vec<Arc<dyn SharedBytes>>, HeaderError>
where
    F: Fn(usize, usize) -> Arc<dyn SharedBytes>,
{
    let mut chunks: Vec<Arc<dyn SharedBytes>> = Vec::new();
    let mut pos = 0usize;
    let mut member_count = 0usize;
    let mut pax_size_override: Option<usize> = None;

    while pos
        .checked_add(TAR_BLOCK_SIZE)
        .is_some_and(|e| e <= total_len)
    {
        let Some(hdr) = slice_at(data, pos, TAR_BLOCK_SIZE) else {
            break;
        };
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        if !verify_tar_checksum(hdr) {
            return Err(archive_err(
                path,
                io::ErrorKind::InvalidData,
                format!("invalid TAR header checksum at byte offset {pos}"),
            ));
        }

        let size_field = hdr.get(124..136).unwrap_or(&[]);
        let raw_size = parse_tar_size(size_field, path)?;
        let size = pax_size_override.take().unwrap_or(raw_size);
        let typeflag = hdr.get(156).copied().unwrap_or(0);

        let payload_start = pos.saturating_add(TAR_BLOCK_SIZE);
        let payload_end = payload_start.checked_add(size).ok_or_else(|| {
            archive_err(
                path,
                io::ErrorKind::InvalidData,
                "TAR payload offset overflow",
            )
        })?;
        if payload_end > total_len {
            return Err(archive_err(
                path,
                io::ErrorKind::UnexpectedEof,
                format!("truncated TAR entry at byte offset {pos}"),
            ));
        }
        let Some(payload_slice) = data.get(payload_start..payload_end) else {
            return Err(archive_err(
                path,
                io::ErrorKind::UnexpectedEof,
                format!("truncated TAR entry at byte offset {pos}"),
            ));
        };
        let padded_size = size
            .checked_add(TAR_BLOCK_SIZE.saturating_sub(1))
            .map(|v| v & !TAR_BLOCK_SIZE.saturating_sub(1))
            .ok_or_else(|| {
                archive_err(path, io::ErrorKind::InvalidData, "TAR padded size overflow")
            })?;
        let next_pos = payload_start.checked_add(padded_size).ok_or_else(|| {
            archive_err(path, io::ErrorKind::InvalidData, "TAR next offset overflow")
        })?;

        match typeflag {
            b'x' => {
                // PAX per-file extended header: extract `size=` override for the next file.
                pax_size_override = parse_pax_size_override(payload_slice);
            }
            b'g' | b'L' | b'K' => {
                // Global PAX header or GNU longname/longlink metadata: skip payload.
            }
            b'0' | 0 => {
                member_count = member_count.saturating_add(1);
                if member_count > max_members {
                    return Err(archive_err(
                        path,
                        io::ErrorKind::InvalidData,
                        format!("TAR archive exceeds maximum member limit of {max_members}"),
                    ));
                }
                if contains_grib_magic(payload_slice) {
                    chunks.push(make_slice(payload_start, size));
                }
            }
            _ => {
                // Directories ('5'), symlinks ('2'), hardlinks ('1'), FIFOs ('6'), etc.
            }
        }

        pos = next_pos;
    }

    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::{DeflateEncoder, GzEncoder};
    use flate2::Compression;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_file(name: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gribx_archive_test_{}_{}_{}",
            std::process::id(),
            nanos,
            name
        ))
    }

    fn mmap_test_file(path: &Path) -> Arc<Mmap> {
        let f = File::open(path).unwrap();
        // SAFETY: Read-only mapping of an immutable test fixture file created in this test.
        Arc::new(unsafe { Mmap::map(&f).unwrap() })
    }

    fn minimal_grib2_message(byte_marker: u8) -> Vec<u8> {
        let mut msg = Vec::new();
        msg.extend_from_slice(b"GRIB");
        msg.extend_from_slice(&[0, 0, 0, 2]);
        let total_len: u64 = 16 + 21 + 4;
        msg.extend_from_slice(&total_len.to_be_bytes());
        let mut sec1 = [0u8; 21];
        sec1[0..4].copy_from_slice(&21u32.to_be_bytes());
        sec1[4] = 1;
        sec1[5] = byte_marker;
        msg.extend_from_slice(&sec1);
        msg.extend_from_slice(b"7777");
        msg
    }

    fn build_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, payload, deflate) in entries {
            let lfh_off = out.len() as u32;
            let crc = crc32fast::hash(payload);
            let (method, comp) = if deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(payload).unwrap();
                (8u16, enc.finish().unwrap())
            } else {
                (0u16, payload.to_vec())
            };
            let name_b = name.as_bytes();
            // LFH
            out.extend_from_slice(&ZIP_LFH_SIG);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_b);
            out.extend_from_slice(&comp);

            // CD
            cd.extend_from_slice(&ZIP_CD_SIG);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&crc.to_le_bytes());
            cd.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&lfh_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = out.len() as u32;
        let cd_len = cd.len() as u32;
        out.extend_from_slice(&cd);

        // EOCD
        out.extend_from_slice(&ZIP_EOCD_SIG);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    fn write_tar_header(name: &str, size: usize, typeflag: u8) -> [u8; 512] {
        let mut hdr = [0u8; 512];
        let nb = name.as_bytes();
        let copy_len = nb.len().min(100);
        hdr[..copy_len].copy_from_slice(&nb[..copy_len]);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz_str = format!("{size:011o}\0");
        hdr[124..136].copy_from_slice(sz_str.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = typeflag;
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let sum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
        let cksum = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(cksum.as_bytes());
        hdr
    }

    fn build_tar(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(name, payload) in entries {
            out.extend_from_slice(&write_tar_header(name, payload.len(), b'0'));
            out.extend_from_slice(payload);
            let rem = payload.len() % 512;
            if rem != 0 {
                out.resize(out.len() + (512 - rem), 0);
            }
        }
        out.resize(out.len() + 1024, 0);
        out
    }

    #[test]
    fn fast_prefix_detection() {
        assert_eq!(detect_container_kind_from_prefix(b"GRIB\x00\x00"), None);
        assert_eq!(
            detect_container_kind_from_prefix(&[0x50, 0x4B, 0x03, 0x04]),
            Some(ContainerKind::Zip)
        );
        assert_eq!(
            detect_container_kind_from_prefix(&[0x1F, 0x8B, 0x08, 0x00]),
            Some(ContainerKind::Gzip)
        );
        assert_eq!(
            detect_container_kind_from_prefix(&[0x28, 0xB5, 0x2F, 0xFD]),
            Some(ContainerKind::Zstd)
        );
        assert_eq!(
            detect_container_kind_from_prefix(&ZSTD_SEEKABLE_MAGIC.to_le_bytes()),
            Some(ContainerKind::Zstd)
        );
        let tar = build_tar(&[("a.grib", b"GRIB12345")]);
        assert_eq!(
            detect_container_kind_from_prefix(&tar[..512]),
            Some(ContainerKind::Tar)
        );
    }

    #[test]
    fn zip_store_preserves_zero_copy_mmap_slices_and_skips_sidecars() {
        let g1 = minimal_grib2_message(11);
        let g2 = minimal_grib2_message(22);
        let zip_bytes = build_zip(&[
            ("README.txt", b"sidecar metadata", false),
            ("a.grib2", &g1, false),
            ("b.grib2", &g2, true),
        ]);
        let path = tmp_file("mixed.zip");
        std::fs::write(&path, &zip_bytes).unwrap();
        let mmap = mmap_test_file(&path);
        let base_ptr = mmap.as_ptr() as usize;
        let end_ptr = base_ptr + mmap.len();

        let chunks = open_container_chunks(Arc::clone(&mmap), &path, ContainerKind::Zip).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].as_slice(), g1.as_slice());
        assert_eq!(chunks[1].as_slice(), g2.as_slice());

        // Verify STORE chunk 0 points directly into the Arc<Mmap> range (zero copy).
        let c0_ptr = chunks[0].as_slice().as_ptr() as usize;
        assert!(c0_ptr >= base_ptr && c0_ptr + chunks[0].as_slice().len() <= end_ptr);
    }

    #[test]
    fn tar_preserves_zero_copy_mmap_and_pax_size() {
        let g1 = minimal_grib2_message(31);
        let g2 = minimal_grib2_message(42);
        let mut tar = Vec::new();
        // Sidecar
        let sidecar = b"ignore me";
        tar.extend_from_slice(&write_tar_header("manifest.json", sidecar.len(), b'0'));
        tar.extend_from_slice(sidecar);
        tar.resize(tar.len() + (512 - sidecar.len() % 512) % 512, 0);
        // PAX extended header for g1
        let pax_body = format!("size={}\n", g1.len());
        let pax_rec = format!("{} {pax_body}", pax_body.len() + 3);
        tar.extend_from_slice(&write_tar_header("PaxHeader/a.grib", pax_rec.len(), b'x'));
        tar.extend_from_slice(pax_rec.as_bytes());
        tar.resize(tar.len() + (512 - pax_rec.len() % 512) % 512, 0);
        tar.extend_from_slice(&write_tar_header("a.grib", g1.len(), b'0'));
        tar.extend_from_slice(&g1);
        tar.resize(tar.len() + (512 - g1.len() % 512) % 512, 0);
        // Second GRIB member
        tar.extend_from_slice(&write_tar_header("b.grib", g2.len(), b'0'));
        tar.extend_from_slice(&g2);
        tar.resize(tar.len() + (512 - g2.len() % 512) % 512, 0);
        tar.resize(tar.len() + 1024, 0);

        let path = tmp_file("pax.tar");
        std::fs::write(&path, &tar).unwrap();
        let mmap = mmap_test_file(&path);
        let base_ptr = mmap.as_ptr() as usize;
        let end_ptr = base_ptr + mmap.len();

        let chunks = open_container_chunks(Arc::clone(&mmap), &path, ContainerKind::Tar).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].as_slice(), g1.as_slice());
        assert_eq!(chunks[1].as_slice(), g2.as_slice());
        let c0_ptr = chunks[0].as_slice().as_ptr() as usize;
        let c1_ptr = chunks[1].as_slice().as_ptr() as usize;
        assert!(c0_ptr >= base_ptr && c0_ptr + chunks[0].as_slice().len() <= end_ptr);
        assert!(c1_ptr >= base_ptr && c1_ptr + chunks[1].as_slice().len() <= end_ptr);
    }

    #[test]
    fn gzip_multi_member_and_zstd_seekable_skippable_frame() {
        let g1 = minimal_grib2_message(51);
        let g2 = minimal_grib2_message(62);

        // Multi-member gzip
        let mut gz_bytes = Vec::new();
        for msg in [&g1, &g2] {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(msg).unwrap();
            gz_bytes.extend_from_slice(&enc.finish().unwrap());
        }
        let gz_path = tmp_file("multi.grib.gz");
        std::fs::write(&gz_path, &gz_bytes).unwrap();
        let mmap = mmap_test_file(&gz_path);
        let gz_chunks = open_container_chunks(mmap, &gz_path, ContainerKind::Gzip).unwrap();
        let _ = std::fs::remove_file(&gz_path);
        assert_eq!(gz_chunks.len(), 1);
        let mut expected = Vec::new();
        expected.extend_from_slice(&g1);
        expected.extend_from_slice(&g2);
        assert_eq!(gz_chunks[0].as_slice(), expected.as_slice());

        // Zstd with leading and trailing seekable skippable frames (0x184D2A5E)
        let mut zst_bytes = Vec::new();
        zst_bytes.extend_from_slice(&ZSTD_SEEKABLE_MAGIC.to_le_bytes());
        zst_bytes.extend_from_slice(&4u32.to_le_bytes());
        zst_bytes.extend_from_slice(b"meta");
        zst_bytes.extend_from_slice(&zstd::stream::encode_all(Cursor::new(&expected), 3).unwrap());
        zst_bytes.extend_from_slice(&ZSTD_SEEKABLE_MAGIC.to_le_bytes());
        zst_bytes.extend_from_slice(&4u32.to_le_bytes());
        zst_bytes.extend_from_slice(b"seek");

        let zst_path = tmp_file("seekable.grib.zst");
        std::fs::write(&zst_path, &zst_bytes).unwrap();
        let mmap_z = mmap_test_file(&zst_path);
        let zst_chunks = open_container_chunks(mmap_z, &zst_path, ContainerKind::Zstd).unwrap();
        let _ = std::fs::remove_file(&zst_path);
        assert_eq!(zst_chunks.len(), 1);
        assert_eq!(zst_chunks[0].as_slice(), expected.as_slice());
    }

    #[test]
    fn zip_crc_mismatch_and_size_limit_guards() {
        let g1 = minimal_grib2_message(77);
        let mut zip_bytes = build_zip(&[("a.grib2", &g1, true)]);
        // Corrupt CRC in Central Directory (last entry CD starts after LFH).
        // Find PK\x01\x02 and flip a byte in CRC (+16).
        let cd_pos = zip_bytes.windows(4).position(|w| w == ZIP_CD_SIG).unwrap();
        zip_bytes[cd_pos + 16] ^= 0xFF;

        let bad_crc_path = tmp_file("bad_crc.zip");
        std::fs::write(&bad_crc_path, &zip_bytes).unwrap();
        let mmap = mmap_test_file(&bad_crc_path);
        let err = open_container_chunks_with_limits(
            mmap,
            &bad_crc_path,
            ContainerKind::Zip,
            DEFAULT_MAX_ARCHIVE_MEMBERS,
            DEFAULT_MAX_ARCHIVE_BYTES,
        )
        .err()
        .expect("expected CRC32 mismatch error");
        let _ = std::fs::remove_file(&bad_crc_path);
        assert!(err.to_string().contains("CRC32"));

        // Max bytes guard
        let valid_zip = build_zip(&[("a.grib2", &g1, true)]);
        let lim_path = tmp_file("limit.zip");
        std::fs::write(&lim_path, &valid_zip).unwrap();
        let mmap2 = mmap_test_file(&lim_path);
        let err2 = open_container_chunks_with_limits(
            mmap2,
            &lim_path,
            ContainerKind::Zip,
            DEFAULT_MAX_ARCHIVE_MEMBERS,
            8,
        )
        .err()
        .expect("expected size limit error");
        let _ = std::fs::remove_file(&lim_path);
        assert!(err2.to_string().contains("exceeds limit"));
    }

    #[test]
    fn zip64_eocd_and_extra_field_roundtrip() {
        let g1 = minimal_grib2_message(91);
        let name = b"big.grib2";
        let crc = crc32fast::hash(&g1);
        let mut out = Vec::new();
        // LFH
        out.extend_from_slice(&ZIP_LFH_SIG);
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(g1.len() as u32).to_le_bytes());
        out.extend_from_slice(&(g1.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&g1);

        // CD with 0xFFFF_FFFF sentinels + Zip64 extra field (0x0001)
        let cd_off = out.len() as u64;
        let mut z64_extra = Vec::new();
        z64_extra.extend_from_slice(&0x0001u16.to_le_bytes());
        z64_extra.extend_from_slice(&24u16.to_le_bytes());
        z64_extra.extend_from_slice(&(g1.len() as u64).to_le_bytes());
        z64_extra.extend_from_slice(&(g1.len() as u64).to_le_bytes());
        z64_extra.extend_from_slice(&0u64.to_le_bytes());

        let mut cd = Vec::new();
        cd.extend_from_slice(&ZIP_CD_SIG);
        cd.extend_from_slice(&45u16.to_le_bytes());
        cd.extend_from_slice(&45u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&(z64_extra.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(name);
        cd.extend_from_slice(&z64_extra);
        let cd_len = cd.len() as u64;
        out.extend_from_slice(&cd);

        // Zip64 EOCD
        let z64_eocd_off = out.len() as u64;
        out.extend_from_slice(&ZIP64_EOCD_SIG);
        out.extend_from_slice(&44u64.to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&cd_len.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());

        // Zip64 EOCD Locator
        out.extend_from_slice(&ZIP64_LOCATOR_SIG);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&z64_eocd_off.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());

        // Standard EOCD with 0xFFFF / 0xFFFF_FFFF sentinels
        out.extend_from_slice(&ZIP_EOCD_SIG);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());

        let path = tmp_file("zip64.zip");
        std::fs::write(&path, &out).unwrap();
        let mmap = mmap_test_file(&path);
        let chunks = open_container_chunks(mmap, &path, ContainerKind::Zip).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].as_slice(), g1.as_slice());
    }

    #[test]
    fn test_untrusted_pax_and_zip64_offset_overflow_rejected() {
        assert_eq!(parse_pax_size_override(b"1 a\n"), None);
        assert_eq!(parse_pax_size_override(b"12 size=128\n"), Some(128));

        // Zip64 EOCD locator pointing to usize::MAX - 10 must return Err without wrapping.
        let mut z64_bad_eocd = Vec::new();
        z64_bad_eocd.extend_from_slice(&ZIP64_LOCATOR_SIG);
        z64_bad_eocd.extend_from_slice(&0u32.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&((usize::MAX - 10) as u64).to_le_bytes());
        z64_bad_eocd.extend_from_slice(&1u32.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&ZIP_EOCD_SIG);
        z64_bad_eocd.extend_from_slice(&0u16.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0u16.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0xFFFFu16.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0xFFFFu16.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        z64_bad_eocd.extend_from_slice(&0u16.to_le_bytes());
        let p_eocd = tmp_file("zip64_bad_eocd.zip");
        std::fs::write(&p_eocd, &z64_bad_eocd).unwrap();
        let m_eocd = mmap_test_file(&p_eocd);
        assert!(open_container_chunks(m_eocd, &p_eocd, ContainerKind::Zip).is_err());
        let _ = std::fs::remove_file(&p_eocd);

        // Zip64 CD entry with LFH offset = usize::MAX - 5 must return Err without wrapping.
        let mut z64_extra = Vec::new();
        z64_extra.extend_from_slice(&0x0001u16.to_le_bytes());
        z64_extra.extend_from_slice(&8u16.to_le_bytes());
        z64_extra.extend_from_slice(&((usize::MAX - 5) as u64).to_le_bytes());
        let name = b"a.grib2";
        let mut bad_lfh = Vec::new();
        bad_lfh.extend_from_slice(&ZIP_CD_SIG);
        bad_lfh.extend_from_slice(&45u16.to_le_bytes());
        bad_lfh.extend_from_slice(&45u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u32.to_le_bytes());
        bad_lfh.extend_from_slice(&10u32.to_le_bytes());
        bad_lfh.extend_from_slice(&10u32.to_le_bytes());
        bad_lfh.extend_from_slice(&(name.len() as u16).to_le_bytes());
        bad_lfh.extend_from_slice(&(z64_extra.len() as u16).to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u32.to_le_bytes());
        bad_lfh.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        bad_lfh.extend_from_slice(name);
        bad_lfh.extend_from_slice(&z64_extra);
        let cd_len = bad_lfh.len() as u32;
        bad_lfh.extend_from_slice(&ZIP_EOCD_SIG);
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        bad_lfh.extend_from_slice(&1u16.to_le_bytes());
        bad_lfh.extend_from_slice(&1u16.to_le_bytes());
        bad_lfh.extend_from_slice(&cd_len.to_le_bytes());
        bad_lfh.extend_from_slice(&0u32.to_le_bytes());
        bad_lfh.extend_from_slice(&0u16.to_le_bytes());
        let p_lfh = tmp_file("zip64_bad_lfh.zip");
        std::fs::write(&p_lfh, &bad_lfh).unwrap();
        let m_lfh = mmap_test_file(&p_lfh);
        assert!(open_container_chunks(m_lfh, &p_lfh, ContainerKind::Zip).is_err());
        let _ = std::fs::remove_file(&p_lfh);
    }

    #[test]
    fn zip_central_directory_range_probe_skips_unrelated_members() {
        use crate::range_source::CountingRangeSource;

        let g1 = minimal_grib2_message(15);
        let big_pad = vec![b'X'; 64 * 1024];
        let g2 = minimal_grib2_message(29);
        let zip_bytes = build_zip(&[
            ("large_unused.bin", &big_pad, false),
            ("first.grib2", &g1, false),
            ("second.grib2", &g2, true),
        ]);

        let counting = CountingRangeSource::new(zip_bytes.as_slice());
        let entries =
            probe_zip_central_directory_from_source(&counting, "remote://bucket/bundle.zip")
                .unwrap();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].name, "large_unused.bin");
        assert_eq!(entries[1].name, "first.grib2");
        assert_eq!(entries[1].method, 0);
        assert_eq!(entries[2].name, "second.grib2");
        assert_eq!(entries[2].method, 8);
        // Probing CD must read far less than the 64 KiB archive body.
        assert!(counting.bytes_read() <= 4096);

        let before = counting.bytes_read();
        let data_off =
            resolve_zip_entry_data_offset(&counting, "remote://bucket/bundle.zip", &entries[1])
                .unwrap();
        assert_eq!(
            &zip_bytes[data_off as usize..data_off as usize + g1.len()],
            g1.as_slice()
        );
        let out1 = read_zip_entry_from_source(
            &counting,
            "remote://bucket/bundle.zip",
            &entries[1],
            1024 * 1024,
        )
        .unwrap();
        assert_eq!(out1, g1);

        let out2 = read_zip_entry_from_source(
            &counting,
            "remote://bucket/bundle.zip",
            &entries[2],
            1024 * 1024,
        )
        .unwrap();
        assert_eq!(out2, g2);
        // Total bytes read across probe + both small GRIB entries must stay far below the 64 KiB padding.
        assert!(counting.bytes_read() - before < 2048);
        assert!(counting.bytes_read() < 8192);
    }

    #[test]
    fn zip_range_source_rejects_oversized_deflate_and_oob_lfh_and_z64_overlap() {
        use crate::range_source::CountingRangeSource;

        let g1 = minimal_grib2_message(19);
        let zip_bytes = build_zip(&[("a.grib2", &g1, true)]);

        // 1. Out-of-bounds LFH extra_len must fail in resolve_zip_entry_data_offset.
        let mut oob_lfh = zip_bytes.clone();
        oob_lfh[28..30].copy_from_slice(&u16::MAX.to_le_bytes());
        let entries =
            probe_zip_central_directory_from_source(&oob_lfh.as_slice(), "remote://oob.zip")
                .unwrap();
        assert!(resolve_zip_entry_data_offset(
            &oob_lfh.as_slice(),
            "remote://oob.zip",
            &entries[0]
        )
        .is_err());

        // 2. Crafted DEFLATE entry with compressed_size far exceeding max_bytes must fail before
        // reading payload bytes from the range source.
        let counting = CountingRangeSource::new(zip_bytes.as_slice());
        let mut crafted = probe_zip_central_directory_from_source(&counting, "remote://cap.zip")
            .unwrap()
            .remove(0);
        let bytes_after_probe = counting.bytes_read();
        crafted.compressed_size = 10_000_000;
        crafted.uncompressed_size = 32;
        assert!(read_zip_entry_from_source(&counting, "remote://cap.zip", &crafted, 256).is_err());
        assert_eq!(counting.bytes_read(), bytes_after_probe);

        // 3. Zip64 central directory extending past z64_eocd_off (overlapping Zip64 EOCD) fails.
        let mut z64_overlap = Vec::new();
        z64_overlap.extend_from_slice(&[0u8; 32]);
        let z64_eocd_off = z64_overlap.len() as u64;
        z64_overlap.extend_from_slice(&ZIP64_EOCD_SIG);
        z64_overlap.extend_from_slice(&44u64.to_le_bytes());
        z64_overlap.extend_from_slice(&45u16.to_le_bytes());
        z64_overlap.extend_from_slice(&45u16.to_le_bytes());
        z64_overlap.extend_from_slice(&0u32.to_le_bytes());
        z64_overlap.extend_from_slice(&0u32.to_le_bytes());
        z64_overlap.extend_from_slice(&1u64.to_le_bytes());
        z64_overlap.extend_from_slice(&1u64.to_le_bytes());
        // cd_offset=0, cd_size=z64_eocd_off + 16 -> extends past z64_eocd_off into Zip64 EOCD!
        z64_overlap.extend_from_slice(&(z64_eocd_off + 16).to_le_bytes());
        z64_overlap.extend_from_slice(&0u64.to_le_bytes());
        z64_overlap.extend_from_slice(&ZIP64_LOCATOR_SIG);
        z64_overlap.extend_from_slice(&0u32.to_le_bytes());
        z64_overlap.extend_from_slice(&z64_eocd_off.to_le_bytes());
        z64_overlap.extend_from_slice(&1u32.to_le_bytes());
        z64_overlap.extend_from_slice(&ZIP_EOCD_SIG);
        z64_overlap.extend_from_slice(&0u16.to_le_bytes());
        z64_overlap.extend_from_slice(&0u16.to_le_bytes());
        z64_overlap.extend_from_slice(&0xFFFFu16.to_le_bytes());
        z64_overlap.extend_from_slice(&0xFFFFu16.to_le_bytes());
        z64_overlap.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        z64_overlap.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        z64_overlap.extend_from_slice(&0u16.to_le_bytes());
        assert!(probe_zip_central_directory_from_source(
            &z64_overlap.as_slice(),
            "remote://z64_overlap.zip"
        )
        .is_err());
    }
}
