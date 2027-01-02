//! Pure-Rust structural GRIB1/GRIB2 validator with zero-decode default pass
//! and optional `strict` Section 7 payload decode verification.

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

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;

use crate::bitstream::{u16_be, u24_be, u32_be, u64_be, OutputSlice};
use crate::decode::{decode_submessage, DecodeOptions};
use crate::filter::{FilterError, ProgressTarget};
use crate::grid::{parse_grib1_grid_with_centre, parse_grib2_grid};
use crate::header::{SectionSpan, SubmessageRef};
use crate::progress::{ProgressReporter, WriteProgress};

/// Single structural or decode diagnostic detected during GRIB validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationIssue {
    pub message_index: Option<usize>,
    pub offset: u64,
    pub section: Option<u8>,
    pub code: String,
    pub detail: String,
}

/// Validation summary for a single GRIB file or byte stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidateFileReport {
    pub valid: bool,
    pub file: String,
    pub message_count: usize,
    pub issues: Vec<ValidationIssue>,
}

trait ByteSource {
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize>;
}

struct FileByteSource {
    file: File,
    len: u64,
}

impl FileByteSource {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self { file, len })
    }
}

impl ByteSource for FileByteSource {
    #[inline]
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        let mut total = 0usize;
        while total < dst.len() {
            let Some(dst_tail) = dst.get_mut(total..) else {
                break;
            };
            let pos = offset.saturating_add(total as u64);
            #[cfg(unix)]
            let n = self.file.read_at(dst_tail, pos)?;
            #[cfg(windows)]
            let n = self.file.seek_read(dst_tail, pos)?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n);
        }
        Ok(total)
    }
}

struct SliceByteSource<'a>(&'a [u8]);

impl<'a> ByteSource for SliceByteSource<'a> {
    #[inline]
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        let Ok(off) = usize::try_from(offset) else {
            return Ok(0);
        };
        if off >= self.0.len() {
            return Ok(0);
        }
        let avail = self.0.len().saturating_sub(off);
        let take = avail.min(dst.len());
        if let (Some(dst_s), Some(src_s)) = (
            dst.get_mut(..take),
            self.0.get(off..off.saturating_add(take)),
        ) {
            dst_s.copy_from_slice(src_s);
            Ok(take)
        } else {
            Ok(0)
        }
    }
}

fn read_exact_at(src: &dyn ByteSource, offset: u64, dst: &mut [u8]) -> io::Result<bool> {
    let n = src.read_at(offset, dst)?;
    Ok(n == dst.len())
}

fn find_next_grib_magic_source(
    src: &dyn ByteSource,
    start: u64,
    buf: &mut Vec<u8>,
) -> io::Result<Option<u64>> {
    let total = src.len();
    if start.saturating_add(4) > total {
        return Ok(None);
    }
    const CHUNK: usize = 64 * 1024;
    if buf.len() < CHUNK.saturating_add(3) {
        buf.resize(CHUNK.saturating_add(3), 0);
    }
    let mut pos = start;
    while pos.saturating_add(4) <= total {
        let rem = total.saturating_sub(pos);
        let want = usize::try_from(rem)
            .unwrap_or(CHUNK.saturating_add(3))
            .min(CHUNK.saturating_add(3));
        let Some(slice) = buf.get_mut(..want) else {
            return Ok(None);
        };
        let got = src.read_at(pos, slice)?;
        if got < 4 {
            return Ok(None);
        }
        if let Some(rel) = buf
            .get(..got)
            .and_then(|s| s.windows(4).position(|w| w == b"GRIB"))
        {
            return Ok(Some(pos.saturating_add(rel as u64)));
        }
        if pos.saturating_add(got as u64) >= total {
            return Ok(None);
        }
        pos = pos.saturating_add(got.saturating_sub(3) as u64);
    }
    Ok(None)
}

fn push_issue(
    issues: &mut Vec<ValidationIssue>,
    message_index: Option<usize>,
    offset: u64,
    section: Option<u8>,
    code: &str,
    detail: impl Into<String>,
) {
    issues.push(ValidationIssue {
        message_index,
        offset,
        section,
        code: code.to_string(),
        detail: detail.into(),
    });
}

#[derive(Default)]
struct Grib1StructMeta {
    sec1: Option<SectionSpan>,
    sec2: Option<SectionSpan>,
    sec3: Option<SectionSpan>,
    sec4: Option<SectionSpan>,
    n_points: usize,
    struct_ok: bool,
}

#[derive(Default)]
struct Grib2StructSub {
    discipline: u8,
    msg_offset: usize,
    msg_len: usize,
    sub_index: u32,
    sections: [Option<SectionSpan>; 8],
    nv: usize,
    n_points: usize,
    can_decode: bool,
}

fn validate_grib1_message(
    src: &dyn ByteSource,
    msg_start: u64,
    msg_index: usize,
    raw_tlen: u64,
    issues: &mut Vec<ValidationIssue>,
    scratch: &mut Vec<u8>,
) -> io::Result<(Option<u64>, Grib1StructMeta)> {
    let file_len = src.len();
    let mut cursor = msg_start.saturating_add(8);
    let mut meta = Grib1StructMeta::default();

    // Section 1 (PDS)
    let mut hdr3 = [0u8; 3];
    if cursor.saturating_add(3) > file_len || !read_exact_at(src, cursor, &mut hdr3)? {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(1),
            "TRUNCATED_SECTION",
            "truncated GRIB1 Section 1 header",
        );
        return Ok((None, meta));
    }
    let sec1_len = u24_be(&hdr3) as u64;
    if sec1_len < 28 {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(1),
            "INVALID_SECTION_LENGTH",
            format!("GRIB1 Section 1 length {sec1_len} is less than minimum 28 bytes"),
        );
        return Ok((None, meta));
    }
    if cursor.saturating_add(sec1_len) > file_len {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(1),
            "TRUNCATED_SECTION",
            format!("GRIB1 Section 1 length {sec1_len} exceeds file length {file_len}"),
        );
        return Ok((None, meta));
    }
    let mut sec1_head = [0u8; 8];
    read_exact_at(src, cursor, &mut sec1_head)?;
    let centre = u16::from(sec1_head[4]);
    let flags = sec1_head[7];
    let has_sec2 = (flags & 0x80) != 0;
    let has_sec3 = (flags & 0x40) != 0;
    if let (Ok(off), Ok(ln)) = (usize::try_from(cursor), usize::try_from(sec1_len)) {
        meta.sec1 = Some(SectionSpan {
            offset: off,
            len: ln,
        });
    }
    cursor = cursor.saturating_add(sec1_len);

    // Section 2 (GDS)
    let mut gds_n_points: Option<usize> = None;
    if has_sec2 {
        if cursor.saturating_add(3) > file_len || !read_exact_at(src, cursor, &mut hdr3)? {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(2),
                "TRUNCATED_SECTION",
                "truncated GRIB1 Section 2 header",
            );
            return Ok((None, meta));
        }
        let sec2_len = u24_be(&hdr3) as u64;
        if sec2_len < 6 {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(2),
                "INVALID_SECTION_LENGTH",
                format!("GRIB1 Section 2 length {sec2_len} is less than minimum 6 bytes"),
            );
            return Ok((None, meta));
        }
        if cursor.saturating_add(sec2_len) > file_len {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(2),
                "TRUNCATED_SECTION",
                format!("GRIB1 Section 2 length {sec2_len} exceeds file length {file_len}"),
            );
            return Ok((None, meta));
        }
        if let Ok(sec2_sz) = usize::try_from(sec2_len) {
            scratch.resize(sec2_sz, 0);
            read_exact_at(src, cursor, scratch)?;
            let grid = parse_grib1_grid_with_centre(scratch, Some(centre));
            gds_n_points = Some(grid.number_of_points);
            meta.n_points = grid.number_of_points;
            if let Ok(off) = usize::try_from(cursor) {
                meta.sec2 = Some(SectionSpan {
                    offset: off,
                    len: sec2_sz,
                });
            }
        }
        cursor = cursor.saturating_add(sec2_len);
    }

    // Section 3 (BMS)
    if has_sec3 {
        if cursor.saturating_add(3) > file_len || !read_exact_at(src, cursor, &mut hdr3)? {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(3),
                "TRUNCATED_SECTION",
                "truncated GRIB1 Section 3 header",
            );
            return Ok((None, meta));
        }
        let sec3_len = u24_be(&hdr3) as u64;
        if sec3_len < 6 {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(3),
                "INVALID_SECTION_LENGTH",
                format!("GRIB1 Section 3 length {sec3_len} is less than minimum 6 bytes"),
            );
            return Ok((None, meta));
        }
        if cursor.saturating_add(sec3_len) > file_len {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(3),
                "TRUNCATED_SECTION",
                format!("GRIB1 Section 3 length {sec3_len} exceeds file length {file_len}"),
            );
            return Ok((None, meta));
        }
        let mut sec3_hdr = [0u8; 6];
        read_exact_at(src, cursor, &mut sec3_hdr)?;
        let unused_bits = usize::from(sec3_hdr[3]);
        let table_ref = u16_be(&sec3_hdr[4..6]);
        if table_ref == 0 {
            if let Some(np) = gds_n_points {
                let need_bytes = np.div_ceil(8);
                let avail_bytes = usize::try_from(sec3_len).unwrap_or(0).saturating_sub(6);
                let avail_bits = avail_bytes.saturating_mul(8).saturating_sub(unused_bits);
                if avail_bytes < need_bytes
                    || avail_bytes > need_bytes.saturating_add(1)
                    || avail_bits < np
                {
                    push_issue(
                        issues,
                        Some(msg_index),
                        cursor,
                        Some(3),
                        "BITMAP_LENGTH_MISMATCH",
                        format!(
                            "GRIB1 Section 3 bitmap ({avail_bytes} bytes, {unused_bits} unused bits) does not match grid point count {np} (expected {need_bytes} bytes)"
                        ),
                    );
                }
            }
        }
        if let (Ok(off), Ok(ln)) = (usize::try_from(cursor), usize::try_from(sec3_len)) {
            meta.sec3 = Some(SectionSpan {
                offset: off,
                len: ln,
            });
        }
        cursor = cursor.saturating_add(sec3_len);
    }

    // Section 4 (BDS)
    if cursor.saturating_add(3) > file_len || !read_exact_at(src, cursor, &mut hdr3)? {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(4),
            "TRUNCATED_SECTION",
            "truncated GRIB1 Section 4 header",
        );
        return Ok((None, meta));
    }
    let coded_sec4_len = u24_be(&hdr3) as u64;
    let is_gribex_large = (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120;
    let actual_total = if is_gribex_large {
        let base = (raw_tlen & 0x7f_ffff).saturating_mul(120);
        let Some(sub) = base.checked_sub(coded_sec4_len) else {
            push_issue(
                issues,
                Some(msg_index),
                msg_start,
                Some(0),
                "INVALID_MESSAGE_LENGTH",
                "invalid GRIB1 GRIBEX large-message length calculation",
            );
            return Ok((None, meta));
        };
        sub.saturating_add(4)
    } else {
        raw_tlen
    };

    if actual_total < 40 {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "INVALID_MESSAGE_LENGTH",
            format!("GRIB1 total length {actual_total} is less than minimum 40 bytes"),
        );
        return Ok((None, meta));
    }
    let Some(msg_end) = msg_start.checked_add(actual_total) else {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "INVALID_MESSAGE_LENGTH",
            "GRIB1 message length overflow",
        );
        return Ok((None, meta));
    };
    if msg_end > file_len {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "TRUNCATED_MESSAGE",
            format!(
                "GRIB1 message expects {actual_total} bytes (end {msg_end}) but file ends at {file_len}"
            ),
        );
        return Ok((None, meta));
    }

    let body_end_g1 = msg_end.saturating_sub(4);
    let mut tail = [0u8; 4];
    read_exact_at(src, body_end_g1, &mut tail)?;
    let has_7777 = &tail == b"7777";
    if !has_7777 {
        push_issue(
            issues,
            Some(msg_index),
            body_end_g1,
            Some(5),
            "MISSING_END_MARKER",
            "missing trailing '7777' end-of-message marker",
        );
    }

    let Some(actual_sec4_len) = body_end_g1.checked_sub(cursor) else {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(4),
            "INCONSISTENT_SECTION_LENGTH",
            "GRIB1 sections 1-3 extend past message end marker",
        );
        return Ok((Some(msg_end), meta));
    };
    if actual_sec4_len < 11 {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(4),
            "INVALID_SECTION_LENGTH",
            format!("GRIB1 Section 4 length {actual_sec4_len} is less than minimum 11 bytes"),
        );
        return Ok((Some(msg_end), meta));
    }
    if !is_gribex_large && coded_sec4_len > actual_sec4_len {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            Some(4),
            "INCONSISTENT_SECTION_LENGTH",
            format!(
                "GRIB1 Section 4 header length {coded_sec4_len} exceeds remaining payload length {actual_sec4_len}"
            ),
        );
        return Ok((Some(msg_end), meta));
    }

    if let (Ok(off), Ok(ln)) = (usize::try_from(cursor), usize::try_from(actual_sec4_len)) {
        meta.sec4 = Some(SectionSpan {
            offset: off,
            len: ln,
        });
    }
    meta.struct_ok = has_7777 && has_sec2;
    Ok((Some(msg_end), meta))
}

fn validate_grib2_message(
    src: &dyn ByteSource,
    msg_start: u64,
    msg_index: usize,
    discipline: u8,
    total_len: u64,
    issues: &mut Vec<ValidationIssue>,
    scratch: &mut Vec<u8>,
) -> io::Result<(Option<u64>, Vec<Grib2StructSub>)> {
    let file_len = src.len();
    let mut subs = Vec::new();

    if total_len < 20 {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "INVALID_MESSAGE_LENGTH",
            format!("GRIB2 total length {total_len} is less than minimum 20 bytes"),
        );
        return Ok((None, subs));
    }
    let Some(msg_end) = msg_start.checked_add(total_len) else {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "INVALID_MESSAGE_LENGTH",
            "GRIB2 total length overflow",
        );
        return Ok((None, subs));
    };
    if msg_end > file_len {
        push_issue(
            issues,
            Some(msg_index),
            msg_start,
            Some(0),
            "TRUNCATED_MESSAGE",
            format!(
                "GRIB2 message expects {total_len} bytes (end {msg_end}) but file ends at {file_len}"
            ),
        );
        return Ok((None, subs));
    }

    let body_end = msg_end.saturating_sub(4);
    let mut tail = [0u8; 4];
    read_exact_at(src, body_end, &mut tail)?;
    if &tail != b"7777" {
        push_issue(
            issues,
            Some(msg_index),
            body_end,
            Some(8),
            "MISSING_END_MARKER",
            "missing trailing '7777' end-of-message marker",
        );
    }

    let mut cursor = msg_start.saturating_add(16);
    if cursor >= body_end {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            None,
            "MISSING_SECTIONS",
            "GRIB2 message contains no body sections between Section 0 and end marker",
        );
        return Ok((Some(msg_end), subs));
    }

    let mut last_sec_num: Option<u8> = None;
    let mut sec1_opt: Option<SectionSpan> = None;
    let mut sec2_opt: Option<SectionSpan> = None;
    let mut sec3_opt: Option<SectionSpan> = None;
    let mut sec4_opt: Option<SectionSpan> = None;
    let mut sec5_opt: Option<SectionSpan> = None;
    let mut sec6_opt: Option<SectionSpan> = None;
    let mut prev_sec6_opt: Option<SectionSpan> = None;
    let mut prev_bitmap_bytes: Option<usize> = None;
    let mut nv: usize = 0;
    let mut n_points: Option<usize> = None;
    let mut has_any_sec7 = false;
    let mut unclosed_sections = false;
    let mut sub_index: u32 = 0;
    let mut sec_len_ok_map = [true; 8];

    while cursor < body_end {
        if cursor.saturating_add(5) > body_end {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                None,
                "INCONSISTENT_SECTION_LENGTH",
                format!(
                    "truncated section header at offset {cursor} before message body end {body_end}"
                ),
            );
            unclosed_sections = false;
            break;
        }
        let mut hdr5 = [0u8; 5];
        read_exact_at(src, cursor, &mut hdr5)?;
        let sec_len = u32_be(&hdr5[0..4]) as u64;
        let sec_num = hdr5[4];

        if sec_len < 5 {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(sec_num),
                "INVALID_SECTION_LENGTH",
                format!("GRIB2 Section {sec_num} length {sec_len} is less than minimum 5 bytes"),
            );
            unclosed_sections = false;
            break;
        }
        let Some(sec_end) = cursor.checked_add(sec_len) else {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(sec_num),
                "INVALID_SECTION_LENGTH",
                "GRIB2 section length overflow",
            );
            unclosed_sections = false;
            break;
        };
        if sec_end > body_end {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(sec_num),
                "INCONSISTENT_SECTION_LENGTH",
                format!(
                    "GRIB2 Section {sec_num} length {sec_len} extends past message body end {body_end}"
                ),
            );
            unclosed_sections = false;
            break;
        }

        if !(1..=7).contains(&sec_num) {
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(sec_num),
                "INVALID_SECTION_NUMBER",
                format!("invalid GRIB2 section number {sec_num} (expected 1..=7)"),
            );
            cursor = sec_end;
            continue;
        }

        let min_len = match sec_num {
            1 => 21,
            2 => 5,
            3 => 14,
            4 => 9,
            5 => 11,
            6 => 6,
            7 => 5,
            _ => 5,
        };
        let mut sec_len_ok = true;
        if sec_len < min_len {
            sec_len_ok = false;
            push_issue(
                issues,
                Some(msg_index),
                cursor,
                Some(sec_num),
                "INVALID_SECTION_LENGTH",
                format!(
                    "GRIB2 Section {sec_num} length {sec_len} is less than minimum {min_len} bytes"
                ),
            );
        }

        match last_sec_num {
            None => {
                if sec_num != 1 {
                    push_issue(
                        issues,
                        Some(msg_index),
                        cursor,
                        Some(sec_num),
                        "INVALID_SECTION_SEQUENCE",
                        format!("GRIB2 message must begin with Section 1, found Section {sec_num}"),
                    );
                }
            }
            Some(7) => {
                if !matches!(sec_num, 2 | 3 | 4) {
                    push_issue(
                        issues,
                        Some(msg_index),
                        cursor,
                        Some(sec_num),
                        "INVALID_SECTION_SEQUENCE",
                        format!("unexpected GRIB2 Section {sec_num} immediately after Section 7"),
                    );
                }
            }
            Some(prev) => {
                if sec_num <= prev {
                    push_issue(
                        issues,
                        Some(msg_index),
                        cursor,
                        Some(sec_num),
                        "INVALID_SECTION_SEQUENCE",
                        format!("out-of-order GRIB2 Section {sec_num} following Section {prev}"),
                    );
                }
            }
        }
        last_sec_num = Some(sec_num);

        let span = SectionSpan {
            offset: usize::try_from(cursor).unwrap_or(usize::MAX),
            len: usize::try_from(sec_len).unwrap_or(0),
        };
        match sec_num {
            1 => {
                sec1_opt = Some(span);
                sec2_opt = None;
                sec3_opt = None;
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                n_points = None;
                nv = 0;
                sec_len_ok_map[1] = sec_len_ok;
                sec_len_ok_map[2..=7].fill(true);
                unclosed_sections = true;
            }
            2 => {
                sec2_opt = Some(span);
                sec3_opt = None;
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                n_points = None;
                nv = 0;
                sec_len_ok_map[2] = sec_len_ok;
                sec_len_ok_map[3..=7].fill(true);
                unclosed_sections = true;
            }
            3 => {
                sec3_opt = Some(span);
                sec4_opt = None;
                sec5_opt = None;
                sec6_opt = None;
                sec_len_ok_map[3] = sec_len_ok;
                sec_len_ok_map[4..=7].fill(true);
                unclosed_sections = true;
                if sec_len_ok {
                    if let Ok(sec_sz) = usize::try_from(sec_len) {
                        scratch.resize(sec_sz, 0);
                        read_exact_at(src, cursor, scratch)?;
                        let raw_np = scratch.get(6..10).map(|b| u32_be(b) as usize).unwrap_or(0);
                        let parsed_np = parse_grib2_grid(scratch, 0).number_of_points;
                        n_points = Some(if parsed_np > 0 { parsed_np } else { raw_np });
                    }
                }
            }
            4 => {
                sec4_opt = Some(span);
                sec5_opt = None;
                sec6_opt = None;
                sec_len_ok_map[4] = sec_len_ok;
                sec_len_ok_map[5..=7].fill(true);
                unclosed_sections = true;
                if sec_len_ok {
                    if let Ok(sec_sz) = usize::try_from(sec_len) {
                        let mut sec4_prefix = [0u8; 256];
                        let prefix_len = sec_sz.min(sec4_prefix.len());
                        if let Some(prefix_dst) = sec4_prefix.get_mut(..prefix_len) {
                            read_exact_at(src, cursor, prefix_dst)?;
                        }
                        let hdr = sec4_prefix.get(..prefix_len).unwrap_or(&[]);
                        nv = hdr.get(5..7).map(|b| usize::from(u16_be(b))).unwrap_or(0);
                        if let Ok(layout) = crate::pdt_ext::compute_grib2_pdt_layout(hdr) {
                            let body_known = sec_sz <= hdr.len()
                                || (layout.min_body_len <= hdr.len() && layout.pdt != 44);
                            let need_len = layout.min_body_len.saturating_add(nv.saturating_mul(4));
                            let is_gen_vert =
                                layout.surf_pos.and_then(|pos| hdr.get(pos).copied()) == Some(150);
                            if is_gen_vert && (nv < 6 || (body_known && sec_sz < need_len)) {
                                sec_len_ok_map[4] = false;
                                push_issue(
                                    issues,
                                    Some(msg_index),
                                    cursor,
                                    Some(4),
                                    "INVALID_SECTION_LENGTH",
                                    format!(
                                        "GRIB2 Section 4 with typeOfFirstFixedSurface=150 requires NV >= 6 and at least {} bytes (got NV={nv}, length {sec_sz})",
                                        layout.min_body_len.saturating_add(24)
                                    ),
                                );
                            } else if nv > 0 && body_known && sec_sz < need_len {
                                sec_len_ok_map[4] = false;
                                push_issue(
                                    issues,
                                    Some(msg_index),
                                    cursor,
                                    Some(4),
                                    "INVALID_SECTION_LENGTH",
                                    format!(
                                        "GRIB2 Section 4 length {sec_sz} is shorter than minimum {need_len} bytes for NV={nv} vertical coordinates"
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            5 => {
                sec5_opt = Some(span);
                sec6_opt = None;
                sec_len_ok_map[5] = sec_len_ok;
                sec_len_ok_map[6..=7].fill(true);
                unclosed_sections = true;
            }
            6 => {
                sec_len_ok_map[6] = sec_len_ok;
                sec_len_ok_map[7] = true;
                unclosed_sections = true;
                if sec_len_ok {
                    let mut hdr6 = [0u8; 6];
                    read_exact_at(src, cursor, &mut hdr6)?;
                    let ind = hdr6[5];
                    match ind {
                        0 => {
                            sec6_opt = Some(span);
                            prev_sec6_opt = Some(span);
                            let bmp_bytes = usize::try_from(sec_len).unwrap_or(0).saturating_sub(6);
                            prev_bitmap_bytes = Some(bmp_bytes);
                            if let Some(np) = n_points {
                                let expected = np.div_ceil(8);
                                if bmp_bytes != expected {
                                    push_issue(
                                        issues,
                                        Some(msg_index),
                                        cursor,
                                        Some(6),
                                        "BITMAP_LENGTH_MISMATCH",
                                        format!(
                                            "Section 6 bitmap length {bmp_bytes} bytes does not match grid point count {np} (expected {expected} bytes)"
                                        ),
                                    );
                                }
                            }
                        }
                        254 => {
                            sec6_opt = prev_sec6_opt;
                            if sec_len != 6 {
                                push_issue(
                                    issues,
                                    Some(msg_index),
                                    cursor,
                                    Some(6),
                                    "INVALID_SECTION_LENGTH",
                                    format!(
                                        "Section 6 with bitmap indicator 254 must be 6 bytes, got {sec_len}"
                                    ),
                                );
                            }
                            match prev_bitmap_bytes {
                                None => {
                                    push_issue(
                                        issues,
                                        Some(msg_index),
                                        cursor,
                                        Some(6),
                                        "BITMAP_LENGTH_MISMATCH",
                                        "Section 6 uses indicator 254 (reuse previous bitmap) but no prior bitmap exists in message",
                                    );
                                }
                                Some(bmp_bytes) => {
                                    if let Some(np) = n_points {
                                        let expected = np.div_ceil(8);
                                        if bmp_bytes != expected {
                                            push_issue(
                                                issues,
                                                Some(msg_index),
                                                cursor,
                                                Some(6),
                                                "BITMAP_LENGTH_MISMATCH",
                                                format!(
                                                    "reused Section 6 bitmap length {bmp_bytes} bytes does not match grid point count {np} (expected {expected} bytes)"
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        255 => {
                            sec6_opt = Some(span);
                            if sec_len != 6 {
                                push_issue(
                                    issues,
                                    Some(msg_index),
                                    cursor,
                                    Some(6),
                                    "INVALID_SECTION_LENGTH",
                                    format!(
                                        "Section 6 with bitmap indicator 255 (no bitmap) must be 6 bytes, got {sec_len}"
                                    ),
                                );
                            }
                        }
                        _ => {
                            sec6_opt = Some(span);
                        }
                    }
                } else {
                    sec6_opt = Some(span);
                }
            }
            7 => {
                sec_len_ok_map[7] = sec_len_ok;
                let all_sections_len_ok = sec_len_ok_map[1..=7].iter().all(|&ok| ok);
                has_any_sec7 = true;
                unclosed_sections = false;
                if sec1_opt.is_none()
                    || sec3_opt.is_none()
                    || sec4_opt.is_none()
                    || sec5_opt.is_none()
                    || sec6_opt.is_none()
                {
                    let mut missing = Vec::new();
                    if sec1_opt.is_none() {
                        missing.push("1");
                    }
                    if sec3_opt.is_none() {
                        missing.push("3");
                    }
                    if sec4_opt.is_none() {
                        missing.push("4");
                    }
                    if sec5_opt.is_none() {
                        missing.push("5");
                    }
                    if sec6_opt.is_none() {
                        missing.push("6");
                    }
                    push_issue(
                        issues,
                        Some(msg_index),
                        cursor,
                        Some(7),
                        "INVALID_SECTION_SEQUENCE",
                        format!(
                            "Section 7 reached without preceding Section(s) {}",
                            missing.join(", ")
                        ),
                    );
                } else if let (Ok(m_off), Ok(m_len)) =
                    (usize::try_from(msg_start), usize::try_from(total_len))
                {
                    subs.push(Grib2StructSub {
                        discipline,
                        msg_offset: m_off,
                        msg_len: m_len,
                        sub_index,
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
                        nv,
                        n_points: n_points.unwrap_or(0),
                        can_decode: all_sections_len_ok,
                    });
                }
                sub_index = sub_index.saturating_add(1);
            }
            _ => {}
        }

        cursor = sec_end;
    }

    if unclosed_sections || !has_any_sec7 {
        push_issue(
            issues,
            Some(msg_index),
            cursor,
            None,
            "INVALID_SECTION_SEQUENCE",
            "GRIB2 message ended without closing Section 7",
        );
    }

    Ok((Some(msg_end), subs))
}

enum StrictDecodeItem {
    Grib1 {
        msg_index: usize,
        msg_offset: usize,
        msg_len: usize,
        sections: [Option<SectionSpan>; 8],
    },
    Grib2 {
        msg_index: usize,
        sub: Grib2StructSub,
    },
}

struct SyncStderrProgress {
    reporter: Mutex<ProgressReporter>,
    done_messages: AtomicUsize,
    raw_bytes: AtomicU64,
}

impl SyncStderrProgress {
    fn new(reporter: ProgressReporter) -> Self {
        Self {
            reporter: Mutex::new(reporter),
            done_messages: AtomicUsize::new(0),
            raw_bytes: AtomicU64::new(0),
        }
    }

    fn advance(&self, msgs: usize, bytes: u64) {
        let done = self
            .done_messages
            .fetch_add(msgs, Ordering::Relaxed)
            .saturating_add(msgs);
        let raw = self
            .raw_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        if let Ok(mut rep) = self.reporter.lock() {
            rep.update(done, raw, raw);
        }
    }

    fn finish(&self) {
        let done = self.done_messages.load(Ordering::Relaxed);
        let raw = self.raw_bytes.load(Ordering::Relaxed);
        if let Ok(mut rep) = self.reporter.lock() {
            rep.finish(done, raw, raw);
        }
    }
}

struct CallbackProgress<'a> {
    cb: &'a mut dyn FnMut(WriteProgress) -> Result<(), FilterError>,
    start: Instant,
    done_messages: usize,
    raw_bytes: u64,
}

impl<'a> CallbackProgress<'a> {
    fn new(cb: &'a mut dyn FnMut(WriteProgress) -> Result<(), FilterError>) -> Self {
        Self {
            cb,
            start: Instant::now(),
            done_messages: 0,
            raw_bytes: 0,
        }
    }

    fn advance(&mut self, msgs: usize, bytes: u64) -> Result<(), FilterError> {
        self.done_messages = self.done_messages.saturating_add(msgs);
        self.raw_bytes = self.raw_bytes.saturating_add(bytes);
        (self.cb)(WriteProgress {
            messages_done: self.done_messages,
            messages_total: None,
            raw_bytes: self.raw_bytes,
            compressed_bytes: self.raw_bytes,
            elapsed_s: self.start.elapsed().as_secs_f64(),
            done: false,
        })
    }

    fn finish(&mut self) -> Result<(), FilterError> {
        (self.cb)(WriteProgress {
            messages_done: self.done_messages,
            messages_total: Some(self.done_messages),
            raw_bytes: self.raw_bytes,
            compressed_bytes: self.raw_bytes,
            elapsed_s: self.start.elapsed().as_secs_f64(),
            done: true,
        })
    }
}

enum ValidateProgress<'a, 'b> {
    None,
    Stderr(&'a SyncStderrProgress),
    Callback(&'a mut CallbackProgress<'b>),
}

impl ValidateProgress<'_, '_> {
    fn advance(&mut self, msgs: usize, bytes: u64) -> Result<(), FilterError> {
        match self {
            Self::None => Ok(()),
            Self::Stderr(p) => {
                p.advance(msgs, bytes);
                Ok(())
            }
            Self::Callback(cb) => cb.advance(msgs, bytes),
        }
    }
}

fn validate_source(
    src: &dyn ByteSource,
    label: &str,
    strict: bool,
    raw_bytes_for_strict: Option<&[u8]>,
    file_path_for_strict: Option<&Path>,
    mut progress: ValidateProgress<'_, '_>,
) -> Result<ValidateFileReport, FilterError> {
    let io_err = |e: io::Error| FilterError::Io {
        path: label.to_string(),
        source: e,
    };
    let file_len = src.len();
    let mut issues = Vec::new();
    let mut message_count = 0usize;

    if file_len == 0 {
        push_issue(
            &mut issues,
            None,
            0,
            None,
            "EMPTY_FILE",
            "file is empty (0 bytes)",
        );
        return Ok(ValidateFileReport {
            valid: false,
            file: label.to_string(),
            message_count: 0,
            issues,
        });
    }

    let mut pos: u64 = 0;
    let mut search_buf = Vec::new();
    let mut scratch = Vec::new();
    let mut strict_items: Vec<StrictDecodeItem> = Vec::new();

    while pos < file_len {
        let mut hdr4 = [0u8; 4];
        let got4 = src.read_at(pos, &mut hdr4).map_err(&io_err)?;
        if got4 < 4 || &hdr4 != b"GRIB" {
            let is_partial_grib = hdr4
                .get(..got4)
                .is_some_and(|h| !h.is_empty() && b"GRIB".starts_with(h));
            let next = find_next_grib_magic_source(src, pos.saturating_add(1), &mut search_buf)
                .map_err(&io_err)?;
            if pos == 0 && next.is_none() {
                let code = if is_partial_grib {
                    "TRUNCATED_HEADER"
                } else {
                    "NO_GRIB_MAGIC"
                };
                push_issue(
                    &mut issues,
                    None,
                    0,
                    Some(0),
                    code,
                    "no valid 'GRIB' message header found in file",
                );
                break;
            }
            let code = if is_partial_grib {
                "TRUNCATED_HEADER"
            } else if message_count == 0 {
                "INVALID_MAGIC"
            } else {
                "UNEXPECTED_TRAILING_BYTES"
            };
            push_issue(
                &mut issues,
                None,
                pos,
                Some(0),
                code,
                format!("expected 'GRIB' header at byte offset {pos}"),
            );
            if let Some(found) = next {
                pos = found;
                continue;
            }
            break;
        }

        let msg_start = pos;
        let msg_idx = message_count;
        message_count = message_count.saturating_add(1);

        let mut s0_min = [0u8; 8];
        if !read_exact_at(src, msg_start, &mut s0_min).map_err(&io_err)? {
            push_issue(
                &mut issues,
                Some(msg_idx),
                msg_start,
                Some(0),
                "TRUNCATED_SECTION0",
                "truncated GRIB Section 0 header (fewer than 8 bytes)",
            );
            progress.advance(1, file_len.saturating_sub(msg_start))?;
            break;
        }
        let edition = s0_min[7];
        match edition {
            1 => {
                let raw_tlen = u24_be(&s0_min[4..7]) as u64;
                let (next_pos, meta) = validate_grib1_message(
                    src,
                    msg_start,
                    msg_idx,
                    raw_tlen,
                    &mut issues,
                    &mut scratch,
                )
                .map_err(&io_err)?;
                let msg_bytes = next_pos.unwrap_or(file_len).saturating_sub(msg_start);
                let mut queued_strict = false;
                if strict && meta.struct_ok {
                    if let (Some(s1), Some(s4)) = (meta.sec1, meta.sec4) {
                        if let (Ok(mo), Ok(ml)) =
                            (usize::try_from(msg_start), usize::try_from(msg_bytes))
                        {
                            strict_items.push(StrictDecodeItem::Grib1 {
                                msg_index: msg_idx,
                                msg_offset: mo,
                                msg_len: ml,
                                sections: [
                                    None,
                                    Some(s1),
                                    meta.sec2,
                                    meta.sec3,
                                    Some(s4),
                                    None,
                                    None,
                                    None,
                                ],
                            });
                            queued_strict = true;
                        }
                    }
                }
                if !queued_strict {
                    progress.advance(1, msg_bytes)?;
                }
                if let Some(np) = next_pos {
                    pos = np;
                } else {
                    if let Some(found) = find_next_grib_magic_source(
                        src,
                        msg_start.saturating_add(4),
                        &mut search_buf,
                    )
                    .map_err(&io_err)?
                    {
                        pos = found;
                        continue;
                    }
                    break;
                }
            }
            2 => {
                let mut s0_g2 = [0u8; 16];
                if !read_exact_at(src, msg_start, &mut s0_g2).map_err(&io_err)? {
                    push_issue(
                        &mut issues,
                        Some(msg_idx),
                        msg_start,
                        Some(0),
                        "TRUNCATED_SECTION0",
                        "truncated GRIB2 Section 0 header (fewer than 16 bytes)",
                    );
                    progress.advance(1, file_len.saturating_sub(msg_start))?;
                    break;
                }
                let discipline = s0_g2[6];
                let total_len = u64_be(&s0_g2[8..16]);
                let (next_pos, subs) = validate_grib2_message(
                    src,
                    msg_start,
                    msg_idx,
                    discipline,
                    total_len,
                    &mut issues,
                    &mut scratch,
                )
                .map_err(&io_err)?;
                let msg_bytes = next_pos.unwrap_or(file_len).saturating_sub(msg_start);
                let mut queued_strict = false;
                if strict {
                    for sub in subs {
                        if sub.can_decode {
                            strict_items.push(StrictDecodeItem::Grib2 {
                                msg_index: msg_idx,
                                sub,
                            });
                            queued_strict = true;
                        }
                    }
                }
                if !queued_strict {
                    progress.advance(1, msg_bytes)?;
                }
                if let Some(np) = next_pos {
                    pos = np;
                } else {
                    if let Some(found) = find_next_grib_magic_source(
                        src,
                        msg_start.saturating_add(4),
                        &mut search_buf,
                    )
                    .map_err(&io_err)?
                    {
                        pos = found;
                        continue;
                    }
                    break;
                }
            }
            other => {
                push_issue(
                    &mut issues,
                    Some(msg_idx),
                    msg_start,
                    Some(0),
                    "UNSUPPORTED_EDITION",
                    format!("unsupported GRIB edition {other} at offset {msg_start}"),
                );
                progress.advance(1, 8)?;
                if let Some(found) =
                    find_next_grib_magic_source(src, msg_start.saturating_add(4), &mut search_buf)
                        .map_err(&io_err)?
                {
                    pos = found;
                    continue;
                }
                break;
            }
        }
    }

    if strict && !strict_items.is_empty() {
        let mmap_guard: Option<Mmap> = match raw_bytes_for_strict {
            Some(_) => None,
            None => {
                if let Some(path) = file_path_for_strict {
                    let f = File::open(path).map_err(&io_err)?;
                    // SAFETY: Read-only mapping for strict payload verification.
                    let m = unsafe { Mmap::map(&f).map_err(&io_err)? };
                    #[cfg(target_os = "linux")]
                    let _ = m.advise(Advice::Sequential);
                    #[cfg(all(unix, not(target_os = "linux")))]
                    let _ = m.advise(Advice::Random);
                    Some(m)
                } else {
                    None
                }
            }
        };
        let data_slice: &[u8] = if let Some(b) = raw_bytes_for_strict {
            b
        } else if let Some(ref m) = mmap_guard {
            &m[..]
        } else {
            &[]
        };

        let mut grid_cache: HashMap<(u8, &[u8], usize), usize> = HashMap::with_capacity(8);
        let mut grids: Vec<crate::grid::GridInfo> = Vec::with_capacity(8);
        let mut item_grid_idx: Vec<usize> = Vec::with_capacity(strict_items.len());
        for item in &strict_items {
            let idx = match item {
                StrictDecodeItem::Grib1 { sections, .. } => {
                    let key_bytes = sections[2].map(|s| s.slice(data_slice)).unwrap_or(&[]);
                    let centre = sections[1]
                        .map(|s| s.slice(data_slice))
                        .filter(|s| s.len() >= 5)
                        .and_then(|s| s.get(4).copied())
                        .map(u16::from);
                    let nv = usize::from(centre.unwrap_or(0));
                    if let Some(&existing) = grid_cache.get(&(1u8, key_bytes, nv)) {
                        existing
                    } else {
                        let g = sections[2]
                            .map(|s| parse_grib1_grid_with_centre(s.slice(data_slice), centre))
                            .unwrap_or_default();
                        let new_idx = grids.len();
                        grids.push(g);
                        grid_cache.insert((1u8, key_bytes, nv), new_idx);
                        new_idx
                    }
                }
                StrictDecodeItem::Grib2 { sub: gs, .. } => {
                    let sec3 = gs.sections[3].map(|s| s.slice(data_slice)).unwrap_or(&[]);
                    if let Some(&existing) = grid_cache.get(&(2u8, sec3, gs.nv)) {
                        existing
                    } else {
                        let mut g = parse_grib2_grid(sec3, gs.nv);
                        if g.number_of_points == 0 && gs.n_points > 0 {
                            g.number_of_points = gs.n_points;
                        }
                        let new_idx = grids.len();
                        grids.push(g);
                        grid_cache.insert((2u8, sec3, gs.nv), new_idx);
                        new_idx
                    }
                }
            };
            item_grid_idx.push(idx);
        }

        let decode_one_item = |decode_buf: &mut Vec<f32>,
                               (item, &g_idx): (&StrictDecodeItem, &usize)|
         -> Option<ValidationIssue> {
            let Some(grid) = grids.get(g_idx) else {
                return None;
            };
            match item {
                StrictDecodeItem::Grib1 {
                    msg_index,
                    msg_offset,
                    msg_len,
                    sections,
                } => {
                    let sub = SubmessageRef {
                        msg_offset: *msg_offset,
                        msg_len: *msg_len,
                        sub_index: 0,
                        edition: 1,
                        discipline: 0,
                        sections: *sections,
                        md5_grid_section: [0u8; 16],
                    };
                    run_strict_decode(data_slice, &sub, grid, decode_buf)
                        .err()
                        .map(|err| ValidationIssue {
                            message_index: Some(*msg_index),
                            offset: *msg_offset as u64,
                            section: Some(4),
                            code: "PAYLOAD_DECODE_ERROR".to_string(),
                            detail: err,
                        })
                }
                StrictDecodeItem::Grib2 { msg_index, sub: gs } => {
                    let sub = SubmessageRef {
                        msg_offset: gs.msg_offset,
                        msg_len: gs.msg_len,
                        sub_index: gs.sub_index,
                        edition: 2,
                        discipline: gs.discipline,
                        sections: gs.sections,
                        md5_grid_section: [0u8; 16],
                    };
                    run_strict_decode(data_slice, &sub, grid, decode_buf)
                        .err()
                        .map(|err| ValidationIssue {
                            message_index: Some(*msg_index),
                            offset: gs.sections[7]
                                .map(|s| s.offset as u64)
                                .unwrap_or(gs.msg_offset as u64),
                            section: Some(7),
                            code: "PAYLOAD_DECODE_ERROR".to_string(),
                            detail: if gs.sub_index > 0 {
                                format!("submessage {}: {err}", gs.sub_index)
                            } else {
                                err
                            },
                        })
                }
            }
        };

        let item_bytes = |item: &StrictDecodeItem| -> u64 {
            match item {
                StrictDecodeItem::Grib1 { msg_len, .. } => *msg_len as u64,
                StrictDecodeItem::Grib2 { sub, .. } => sub.msg_len as u64,
            }
        };

        if strict_items.len() <= 1 {
            let mut decode_buf = Vec::new();
            for pair in strict_items.iter().zip(item_grid_idx.iter()) {
                if let Some(iss) = decode_one_item(&mut decode_buf, pair) {
                    issues.push(iss);
                }
                progress.advance(1, item_bytes(pair.0))?;
            }
        } else {
            let decode_slice = |items_slice: &[StrictDecodeItem],
                                grids_slice: &[usize],
                                sync_prog: Option<&SyncStderrProgress>|
             -> Vec<Option<ValidationIssue>> {
                crate::parallel::par_collect_with_init(
                    items_slice.len(),
                    1,
                    Vec::<f32>::new,
                    |decode_buf, idx| {
                        let (Some(item), Some(grid)) = (items_slice.get(idx), grids_slice.get(idx))
                        else {
                            return None;
                        };
                        let res = decode_one_item(decode_buf, (item, grid));
                        if let Some(prog) = sync_prog {
                            prog.advance(1, item_bytes(item));
                        }
                        res
                    },
                )
            };
            match progress {
                ValidateProgress::None => {
                    for iss in decode_slice(&strict_items, &item_grid_idx, None)
                        .into_iter()
                        .flatten()
                    {
                        issues.push(iss);
                    }
                }
                ValidateProgress::Stderr(sync_prog) => {
                    for iss in decode_slice(&strict_items, &item_grid_idx, Some(sync_prog))
                        .into_iter()
                        .flatten()
                    {
                        issues.push(iss);
                    }
                }
                ValidateProgress::Callback(cb_prog) => {
                    const CHUNK: usize = 64;
                    let mut start = 0usize;
                    while start < strict_items.len() {
                        let end = start.saturating_add(CHUNK).min(strict_items.len());
                        let (Some(items_chunk), Some(grids_chunk)) =
                            (strict_items.get(start..end), item_grid_idx.get(start..end))
                        else {
                            break;
                        };
                        let decode_issues = decode_slice(items_chunk, grids_chunk, None);
                        for (iss_opt, item) in decode_issues.into_iter().zip(items_chunk.iter()) {
                            if let Some(iss) = iss_opt {
                                issues.push(iss);
                            }
                            cb_prog.advance(1, item_bytes(item))?;
                        }
                        start = end;
                    }
                }
            }
        }
    }

    Ok(ValidateFileReport {
        valid: issues.is_empty(),
        file: label.to_string(),
        message_count,
        issues,
    })
}

fn run_strict_decode(
    data: &[u8],
    sub: &SubmessageRef,
    grid: &crate::grid::GridInfo,
    buf: &mut Vec<f32>,
) -> Result<(), String> {
    let n_pts = crate::decode::decoded_value_count(data, sub, grid);
    if buf.len() < n_pts {
        let extra = n_pts.saturating_sub(buf.len());
        buf.try_reserve_exact(extra).map_err(|_| {
            format!("grid point count {n_pts} exceeds available memory for payload decode")
        })?;
        buf.resize(n_pts, 0.0);
    }
    let Some(dst) = buf.get_mut(..n_pts) else {
        return Err(format!(
            "grid point count {n_pts} out of decode buffer bounds"
        ));
    };
    let mut os = OutputSlice::F32(dst);
    decode_submessage(data, sub, grid, DecodeOptions::default(), &mut os).map_err(|e| e.to_string())
}

/// Validate a single GRIB1/GRIB2 file on disk.
///
/// By default (`strict = false`), validates headers, section lengths, section numbers/ordering,
/// Section 6/3 bitmap lengths vs grid point counts, and trailing `7777` markers without reading
/// or decompressing Section 7 payloads. When `strict = true`, also verifies Section 7/4 decode.
pub fn validate_grib_file(path: &Path, strict: bool) -> Result<ValidateFileReport, FilterError> {
    validate_grib_file_with_progress(path, strict, ValidateProgress::None)
}

fn validate_grib_file_with_progress(
    path: &Path,
    strict: bool,
    progress: ValidateProgress<'_, '_>,
) -> Result<ValidateFileReport, FilterError> {
    let label = path.to_string_lossy().into_owned();
    let mut head = [0u8; 512];
    let head_len = {
        let mut f = File::open(path).map_err(|e| FilterError::Io {
            path: label.clone(),
            source: e,
        })?;
        let mut total = 0usize;
        while total < head.len() {
            let Some(dst) = head.get_mut(total..) else {
                break;
            };
            let n = f.read(dst).map_err(|e| FilterError::Io {
                path: label.clone(),
                source: e,
            })?;
            if n == 0 {
                break;
            }
            total = total.saturating_add(n);
            if total >= 4 && head.get(..4) == Some(b"GRIB".as_slice()) {
                break;
            }
        }
        total
    };

    if let Some(kind) = head
        .get(..head_len)
        .and_then(crate::archive::detect_container_kind_from_prefix)
    {
        return validate_archive_file(path, &label, kind, strict, progress);
    }

    let src = FileByteSource::open(path).map_err(|e| FilterError::Io {
        path: label.clone(),
        source: e,
    })?;
    validate_source(&src, &label, strict, None, Some(path), progress)
}

fn validate_archive_file(
    path: &Path,
    label: &str,
    kind: crate::archive::ContainerKind,
    strict: bool,
    mut progress: ValidateProgress<'_, '_>,
) -> Result<ValidateFileReport, FilterError> {
    let chunks = match crate::archive::open_container_from_path(path, kind) {
        Ok(c) => c,
        Err(e) => {
            return Ok(ValidateFileReport {
                valid: false,
                file: label.to_string(),
                message_count: 0,
                issues: vec![ValidationIssue {
                    message_index: None,
                    offset: 0,
                    section: None,
                    code: "ARCHIVE_ERROR".to_string(),
                    detail: e.to_string(),
                }],
            });
        }
    };

    if chunks.is_empty() {
        return Ok(ValidateFileReport {
            valid: false,
            file: label.to_string(),
            message_count: 0,
            issues: vec![ValidationIssue {
                message_index: None,
                offset: 0,
                section: None,
                code: "NO_GRIB_MAGIC".to_string(),
                detail: "no valid 'GRIB' message header found in archive".to_string(),
            }],
        });
    }

    let mut total_messages = 0usize;
    let mut byte_base = 0u64;
    let mut all_issues = Vec::new();
    for chunk in &chunks {
        let data = chunk.as_slice();
        let src = SliceByteSource(data);
        let chunk_prog = match &mut progress {
            ValidateProgress::None => ValidateProgress::None,
            ValidateProgress::Stderr(s) => ValidateProgress::Stderr(s),
            ValidateProgress::Callback(cb) => ValidateProgress::Callback(cb),
        };
        let rep = validate_source(&src, label, strict, Some(data), None, chunk_prog)?;
        for mut issue in rep.issues {
            if let Some(ref mut idx) = issue.message_index {
                *idx = idx.saturating_add(total_messages);
            }
            issue.offset = byte_base.saturating_add(issue.offset);
            all_issues.push(issue);
        }
        total_messages = total_messages.saturating_add(rep.message_count);
        byte_base = byte_base.saturating_add(data.len() as u64);
    }

    Ok(ValidateFileReport {
        valid: all_issues.is_empty(),
        file: label.to_string(),
        message_count: total_messages,
        issues: all_issues,
    })
}

/// Validate an in-memory GRIB1/GRIB2 byte slice.
pub fn validate_grib_bytes(data: &[u8], label: &str, strict: bool) -> ValidateFileReport {
    let src = SliceByteSource(data);
    validate_source(
        &src,
        label,
        strict,
        Some(data),
        None,
        ValidateProgress::None,
    )
    .unwrap_or_else(|e| ValidateFileReport {
        valid: false,
        file: label.to_string(),
        message_count: 0,
        issues: vec![ValidationIssue {
            message_index: None,
            offset: 0,
            section: None,
            code: "IO_ERROR".to_string(),
            detail: e.to_string(),
        }],
    })
}

/// Validate multiple GRIB1/GRIB2 files in parallel using Rayon.
pub fn validate_grib_files(
    paths: &[PathBuf],
    strict: bool,
    workers: Option<usize>,
) -> Result<Vec<ValidateFileReport>, FilterError> {
    validate_grib_files_with_progress(paths, strict, workers, None)
}

/// Validate multiple GRIB1/GRIB2 files with optional per-message progress reporting.
pub fn validate_grib_files_with_progress(
    paths: &[PathBuf],
    strict: bool,
    workers: Option<usize>,
    progress: Option<ProgressTarget<'_>>,
) -> Result<Vec<ValidateFileReport>, FilterError> {
    match progress {
        None => validate_grib_files_inner(paths, strict, workers, None),
        Some(ProgressTarget::Stderr {
            label,
            mode,
            is_child_worker,
            target_name,
        }) => {
            let rep = ProgressReporter::for_stderr(
                label,
                "none",
                None,
                target_name,
                mode,
                is_child_worker,
            );
            if !rep.is_enabled() {
                return validate_grib_files_inner(paths, strict, workers, None);
            }
            let sync_prog = SyncStderrProgress::new(rep);
            let res = validate_grib_files_inner(paths, strict, workers, Some(&sync_prog));
            sync_prog.finish();
            res
        }
        Some(ProgressTarget::Callback(cb)) => {
            let mut cb_prog = CallbackProgress::new(cb);
            let mut reports = Vec::with_capacity(paths.len());
            for p in paths {
                reports.push(validate_grib_file_with_progress(
                    p,
                    strict,
                    ValidateProgress::Callback(&mut cb_prog),
                )?);
            }
            cb_prog.finish()?;
            Ok(reports)
        }
    }
}

fn validate_grib_files_inner(
    paths: &[PathBuf],
    strict: bool,
    workers: Option<usize>,
    sync_prog: Option<&SyncStderrProgress>,
) -> Result<Vec<ValidateFileReport>, FilterError> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let make_prog = || match sync_prog {
        Some(p) => ValidateProgress::Stderr(p),
        None => ValidateProgress::None,
    };
    if let [single] = paths {
        return Ok(vec![validate_grib_file_with_progress(
            single,
            strict,
            make_prog(),
        )?]);
    }
    if let Some(w) = workers {
        return crate::parallel::run_in_thread_pool(
            w.max(1).min(paths.len()),
            |msg| FilterError::InvalidConfig {
                msg: format!("failed to build validation thread pool: {msg}"),
            },
            || {
                crate::parallel::par_try_collect(paths.len(), 1, |idx| {
                    let Some(p) = paths.get(idx) else {
                        return Err(FilterError::InvalidConfig {
                            msg: "validation path index out of bounds".to_string(),
                        });
                    };
                    validate_grib_file_with_progress(p, strict, make_prog())
                })
            },
        );
    }
    let cap = crate::planner::scoped_thread_cap().map(|c| c.min(paths.len()));
    crate::parallel::run_with_thread_cap(cap, || {
        crate::parallel::par_try_collect(paths.len(), 1, |idx| {
            let Some(p) = paths.get(idx) else {
                return Err(FilterError::InvalidConfig {
                    msg: "validation path index out of bounds".to_string(),
                });
            };
            validate_grib_file_with_progress(p, strict, make_prog())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_valid_grib2(ni: u32, nj: u32, sec7_payload: &[u8]) -> Vec<u8> {
        let mut s1 = vec![0u8; 21];
        s1[0..4].copy_from_slice(&21u32.to_be_bytes());
        s1[4] = 1;
        s1[12..14].copy_from_slice(&2024u16.to_be_bytes());
        s1[14] = 1;
        s1[15] = 1;

        let n_pts = ni * nj;
        let mut s3 = vec![0u8; 72];
        s3[0..4].copy_from_slice(&72u32.to_be_bytes());
        s3[4] = 3;
        s3[6..10].copy_from_slice(&n_pts.to_be_bytes());
        s3[30..34].copy_from_slice(&ni.to_be_bytes());
        s3[34..38].copy_from_slice(&nj.to_be_bytes());

        let mut s4 = vec![0u8; 34];
        s4[0..4].copy_from_slice(&34u32.to_be_bytes());
        s4[4] = 4;

        let mut s5 = vec![0u8; 21];
        s5[0..4].copy_from_slice(&21u32.to_be_bytes());
        s5[4] = 5;
        s5[5..9].copy_from_slice(&n_pts.to_be_bytes());
        s5[19] = 8;

        let s6 = vec![0, 0, 0, 6, 6, 255];
        let mut s7 = vec![0, 0, 0, 0, 7];
        s7.extend_from_slice(sec7_payload);
        let s7_len = s7.len() as u32;
        s7[0..4].copy_from_slice(&s7_len.to_be_bytes());

        let tot = 16 + s1.len() + s3.len() + s4.len() + s5.len() + s6.len() + s7.len() + 4;
        let mut out = Vec::with_capacity(tot);
        out.extend_from_slice(b"GRIB\0\0\0\x02");
        out.extend_from_slice(&(tot as u64).to_be_bytes());
        out.extend_from_slice(&s1);
        out.extend_from_slice(&s3);
        out.extend_from_slice(&s4);
        out.extend_from_slice(&s5);
        out.extend_from_slice(&s6);
        out.extend_from_slice(&s7);
        out.extend_from_slice(b"7777");
        out
    }

    #[test]
    fn validate_bytes_catches_structural_and_strict_errors() {
        let ok = make_valid_grib2(2, 2, &[1, 2, 3, 4]);
        let rep = validate_grib_bytes(&ok, "<mem>", true);
        assert!(rep.valid, "expected valid: {:?}", rep.issues);
        assert_eq!(rep.message_count, 1);

        // Missing 7777
        let mut no7777 = ok.clone();
        let n = no7777.len();
        no7777[n - 4..n].copy_from_slice(b"XXXX");
        let rep_7777 = validate_grib_bytes(&no7777, "<mem>", false);
        assert!(!rep_7777.valid);
        assert!(rep_7777
            .issues
            .iter()
            .any(|i| i.code == "MISSING_END_MARKER"));

        // Truncated Section 7 payload: valid structure (strict=false), fails decode (strict=true)
        let short_p = make_valid_grib2(2, 2, &[1]);
        assert!(validate_grib_bytes(&short_p, "<mem>", false).valid);
        let rep_strict = validate_grib_bytes(&short_p, "<mem>", true);
        assert!(!rep_strict.valid);
        assert!(rep_strict
            .issues
            .iter()
            .any(|i| i.code == "PAYLOAD_DECODE_ERROR" && i.section == Some(7)));

        // Multi-message strict parallel decode preserves deterministic message_index ordering
        let mut multi = Vec::new();
        multi.extend_from_slice(&ok);
        multi.extend_from_slice(&short_p);
        multi.extend_from_slice(&ok);
        multi.extend_from_slice(&short_p);
        let rep_multi = validate_grib_bytes(&multi, "<multi>", true);
        assert!(!rep_multi.valid);
        assert_eq!(rep_multi.message_count, 4);
        let err_msgs: Vec<Option<usize>> =
            rep_multi.issues.iter().map(|i| i.message_index).collect();
        assert_eq!(err_msgs, vec![Some(1), Some(3)]);
    }

    #[test]
    fn reg_92_1_3_invalid_repetition_can_decode_and_grib1_padding() {
        // 1. Sec7 -> Sec5 -> Sec7 and Sec7 -> Sec6 -> Sec7 must fail Reg 92.1.3
        let ok = make_valid_grib2(2, 2, &[1, 2, 3, 4]);
        let mut spans = [None::<&[u8]>; 8];
        let mut pos = 16usize;
        while pos < ok.len() - 4 {
            let slen = u32_be(&ok[pos..pos + 4]) as usize;
            let snum = ok[pos + 4] as usize;
            spans[snum] = Some(&ok[pos..pos + slen]);
            pos += slen;
        }
        for mid in [5usize, 6usize] {
            let mut bad = Vec::new();
            bad.extend_from_slice(&ok[..ok.len() - 4]);
            bad.extend_from_slice(spans[mid].unwrap());
            bad.extend_from_slice(spans[7].unwrap());
            bad.extend_from_slice(b"7777");
            let tot = bad.len() as u64;
            bad[8..16].copy_from_slice(&tot.to_be_bytes());
            let rep = validate_grib_bytes(&bad, "<mem>", false);
            assert!(!rep.valid, "Sec7->Sec{mid}->Sec7 must be invalid");
            assert!(
                rep.issues
                    .iter()
                    .any(|i| i.code == "INVALID_SECTION_SEQUENCE"),
                "expected INVALID_SECTION_SEQUENCE for Sec{mid}, got {:?}",
                rep.issues
            );
        }

        // 2. Truncated Section 4 in strict mode must not set can_decode=true (no panic / dispatch)
        let mut bad_s4 = vec![0u8; 7];
        bad_s4[0..4].copy_from_slice(&7u32.to_be_bytes());
        bad_s4[4] = 4;
        let mut msg_bad_s4 = Vec::new();
        msg_bad_s4.extend_from_slice(b"GRIB\0\0\0\x02");
        let tot_bad = (16
            + spans[1].unwrap().len()
            + spans[3].unwrap().len()
            + bad_s4.len()
            + spans[5].unwrap().len()
            + spans[6].unwrap().len()
            + spans[7].unwrap().len()
            + 4) as u64;
        msg_bad_s4.extend_from_slice(&tot_bad.to_be_bytes());
        msg_bad_s4.extend_from_slice(spans[1].unwrap());
        msg_bad_s4.extend_from_slice(spans[3].unwrap());
        msg_bad_s4.extend_from_slice(&bad_s4);
        msg_bad_s4.extend_from_slice(spans[5].unwrap());
        msg_bad_s4.extend_from_slice(spans[6].unwrap());
        msg_bad_s4.extend_from_slice(spans[7].unwrap());
        msg_bad_s4.extend_from_slice(b"7777");
        let rep_s4 = validate_grib_bytes(&msg_bad_s4, "<mem>", true);
        assert!(!rep_s4.valid);
        assert!(rep_s4
            .issues
            .iter()
            .any(|i| i.code == "INVALID_SECTION_LENGTH" && i.section == Some(4)));
        assert!(!rep_s4
            .issues
            .iter()
            .any(|i| i.code == "PAYLOAD_DECODE_ERROR"));

        // 3. Valid GRIB1 with trailing padding before 7777 passes, while coded > actual fails
        let mut sec1 = vec![0u8; 28];
        sec1[0..3].copy_from_slice(&28u32.to_be_bytes()[1..4]);
        sec1[3] = 128;
        sec1[4] = 98;
        sec1[7] = 0x80; // GDS present, no BMS
        sec1[8] = 130;
        sec1[9] = 100;
        sec1[12] = 24;
        sec1[13] = 1;
        sec1[14] = 1;
        sec1[17] = 1;
        sec1[24] = 21;
        let mut sec2 = vec![0u8; 32];
        sec2[0..3].copy_from_slice(&32u32.to_be_bytes()[1..4]);
        sec2[4] = 255;
        sec2[6..10].copy_from_slice(&[0, 2, 0, 2]);
        let mut sec4 = vec![0u8; 15];
        sec4[0..3].copy_from_slice(&15u32.to_be_bytes()[1..4]);
        sec4[10] = 8;

        let mut g1_padded = Vec::new();
        let tot_p = (8 + sec1.len() + sec2.len() + sec4.len() + 4 + 4) as u32;
        g1_padded.extend_from_slice(b"GRIB");
        g1_padded.extend_from_slice(&tot_p.to_be_bytes()[1..4]);
        g1_padded.push(1);
        g1_padded.extend_from_slice(&sec1);
        g1_padded.extend_from_slice(&sec2);
        g1_padded.extend_from_slice(&sec4);
        g1_padded.extend_from_slice(&[0u8; 4]);
        g1_padded.extend_from_slice(b"7777");
        let rep_g1_ok = validate_grib_bytes(&g1_padded, "<mem>", false);
        assert!(
            rep_g1_ok.valid,
            "padded GRIB1 should validate: {:?}",
            rep_g1_ok.issues
        );

        let sec4_off = 8 + sec1.len() + sec2.len();
        g1_padded[sec4_off..sec4_off + 3].copy_from_slice(&999u32.to_be_bytes()[1..4]);
        let rep_g1_bad = validate_grib_bytes(&g1_padded, "<mem>", false);
        assert!(!rep_g1_bad.valid);
        assert!(rep_g1_bad
            .issues
            .iter()
            .any(|i| i.code == "INCONSISTENT_SECTION_LENGTH" && i.section == Some(4)));
    }

    #[test]
    fn validate_bytes_rejects_truncated_general_vertical_tail() {
        let ok = make_valid_grib2(2, 2, &[1, 2, 3, 4]);
        let mut s4_off = None;
        let mut pos = 16usize;
        while pos < ok.len() - 4 {
            let slen = u32_be(&ok[pos..pos + 4]) as usize;
            if ok[pos + 4] == 4 {
                s4_off = Some(pos);
                break;
            }
            pos += slen;
        }
        let s4_pos = s4_off.expect("Section 4 present");

        // 1. t1=150 with NV=0 (missing 24-byte vertical coordinate tail)
        let mut bad_nv0 = ok.clone();
        bad_nv0[s4_pos + 22] = 150;
        let rep_nv0 = validate_grib_bytes(&bad_nv0, "<mem>", false);
        assert!(!rep_nv0.valid);
        assert!(rep_nv0
            .issues
            .iter()
            .any(|i| i.code == "INVALID_SECTION_LENGTH" && i.section == Some(4)));

        // 2. t1=150 with NV=6 declared, but Section 4 still 34 bytes (truncated tail)
        let mut bad_short = ok.clone();
        bad_short[s4_pos + 22] = 150;
        bad_short[s4_pos + 5..s4_pos + 7].copy_from_slice(&6u16.to_be_bytes());
        let rep_short = validate_grib_bytes(&bad_short, "<mem>", false);
        assert!(!rep_short.valid);
        assert!(rep_short
            .issues
            .iter()
            .any(|i| i.code == "INVALID_SECTION_LENGTH" && i.section == Some(4)));

        // 3. t1=150 with NV=6 and full 24-byte tail validates cleanly
        let mut good_gv = Vec::with_capacity(ok.len() + 24);
        good_gv.extend_from_slice(&ok[..s4_pos + 34]);
        good_gv[s4_pos + 22] = 150;
        good_gv[s4_pos + 28] = 255;
        good_gv[s4_pos + 5..s4_pos + 7].copy_from_slice(&6u16.to_be_bytes());
        good_gv[s4_pos..s4_pos + 4].copy_from_slice(&58u32.to_be_bytes());
        good_gv.extend_from_slice(&[0u8; 24]);
        good_gv.extend_from_slice(&ok[s4_pos + 34..]);
        let tot = good_gv.len() as u64;
        good_gv[8..16].copy_from_slice(&tot.to_be_bytes());
        let rep_good = validate_grib_bytes(&good_gv, "<mem>", true);
        assert!(rep_good.valid, "unexpected issues: {:?}", rep_good.issues);
    }

    #[test]
    fn validate_files_with_progress_emits_per_message_and_final_events() {
        let dir = std::env::temp_dir().join(format!(
            "gribx_validate_progress_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("time")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let p = dir.join("multi.grib2");
        let mut bytes = make_valid_grib2(2, 2, &[1, 2, 3, 4]);
        bytes.extend_from_slice(&make_valid_grib2(2, 2, &[5, 6, 7, 8]));
        std::fs::write(&p, &bytes).expect("write test grib");

        for strict in [false, true] {
            let mut events = Vec::new();
            let mut cb = |ev: crate::progress::WriteProgress| {
                events.push(ev);
                Ok(())
            };
            let reports = validate_grib_files_with_progress(
                std::slice::from_ref(&p),
                strict,
                None,
                Some(crate::filter::ProgressTarget::Callback(&mut cb)),
            )
            .expect("validate with progress");
            assert_eq!(reports.len(), 1);
            assert!(reports[0].valid);
            assert_eq!(reports[0].message_count, 2);
            assert!(
                events.len() >= 2,
                "expected progress events, got {events:?}"
            );
            let last = events.last().expect("final event");
            assert!(last.done);
            assert_eq!(last.messages_done, 2);
            assert!(last.raw_bytes > 0);
        }

        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn validate_strict_accepts_grib1_matrix_message() {
        let raw_vals: Vec<u8> = (1u8..=16u8).collect();
        let msg = crate::test_support::build_grib1_matrix_message(&raw_vals, 2, 2);
        let rep = validate_grib_bytes(&msg, "<matrix>", true);
        assert!(rep.valid, "unexpected validation issues: {:?}", rep.issues);
        assert_eq!(rep.message_count, 1);
    }
}
