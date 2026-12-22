//! Remote GRIB index parsers (`.index` / `.idx`), HTTP byte-range coalescing,
//! Kerchunk v1 / VirtualiZarr reference JSON emission, and Rayon parallel
//! multi-file header scanning.

use std::borrow::Cow;
use std::fmt::Write as _;
use std::path::PathBuf;

use gribx_registry::Registry;
use rayon::prelude::*;

use crate::error::HeaderError;
use crate::header::{GribFile, SubmessageMeta};

/// Unified metadata record parsed from a remote ECMWF `.index` or NOAA `.idx` file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RemoteIndexEntry {
    pub msg_index: usize,
    pub offset: u64,
    pub length: Option<u64>,
    pub short_name: Option<String>,
    pub param_id: Option<i64>,
    pub type_of_level: Option<String>,
    pub level: Option<f64>,
    pub date: Option<String>,
    pub time: Option<String>,
    pub step: Option<String>,
    pub number: Option<i64>,
    pub attrs: Vec<(String, String)>,
}

/// Requested byte span for HTTP Range coalescing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteSpan {
    pub id: usize,
    pub offset: u64,
    pub length: u64,
}

/// One original requested span mapped into a coalesced HTTP Range buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedSlice {
    pub id: usize,
    pub rel_offset: usize,
    pub length: usize,
}

/// Coalesced HTTP Range request `(start..=end_inclusive)` containing one or more slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoalescedRange {
    pub start: u64,
    pub end_inclusive: u64,
    pub items: Vec<CoalescedSlice>,
}

impl CoalescedRange {
    /// Total byte length of this inclusive HTTP Range (`end_inclusive - start + 1`).
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.end_inclusive
            .checked_sub(self.start)
            .map_or(0, |d| d.saturating_add(1))
    }

    /// Format standard HTTP `Range` header value (`bytes=start-end_inclusive`).
    #[inline]
    pub fn http_range_header(&self) -> String {
        format!("bytes={}-{}", self.start, self.end_inclusive)
    }
}

/// Variable schema specification for VirtualiZarr / Kerchunk v1 `.zarray` & `.zattrs` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualVarSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub chunks: Vec<usize>,
    pub dtype: String,
    pub dims: Vec<String>,
    pub attrs: Vec<(String, String)>,
    pub codec_id: Option<String>,
}

impl VirtualVarSpec {
    /// Serialize the Zarr v2 `.zarray` JSON payload for this variable.
    pub fn to_zarray_json(&self) -> String {
        let mut out = String::with_capacity(192);
        out.push_str("{\"chunks\":");
        push_usize_array(&mut out, &self.chunks);
        out.push_str(",\"compressor\":null,\"dtype\":");
        push_json_string(&mut out, &self.dtype);
        out.push_str(",\"fill_value\":null,\"filters\":");
        if let Some(ref codec) = self.codec_id {
            out.push_str("[{\"id\":");
            push_json_string(&mut out, codec);
            out.push_str("}]");
        } else {
            out.push_str("null");
        }
        out.push_str(",\"order\":\"C\",\"shape\":");
        push_usize_array(&mut out, &self.shape);
        out.push_str(",\"zarr_format\":2}");
        out
    }

    /// Serialize the Zarr v2 `.zattrs` JSON payload for this variable.
    pub fn to_zattrs_json(&self) -> String {
        let mut out = String::with_capacity(128);
        out.push_str("{\"_ARRAY_DIMENSIONS\":[");
        for (i, dim) in self.dims.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(&mut out, dim);
        }
        out.push(']');
        for (k, v) in &self.attrs {
            out.push(',');
            push_json_string(&mut out, k);
            out.push(':');
            push_json_string(&mut out, v);
        }
        out.push('}');
        out
    }
}

/// Single chunk byte-range reference for Kerchunk v1 / VirtualiZarr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualChunkRef {
    pub var_name: String,
    pub chunk_key: String,
    pub url: String,
    pub offset: u64,
    pub length: u64,
}

impl VirtualChunkRef {
    /// Return the normalized Zarr reference key (`"<var_name>/<chunk_key>"`).
    pub fn full_key(&self) -> Cow<'_, str> {
        if self.var_name.is_empty() {
            Cow::Borrowed(&self.chunk_key)
        } else if self.chunk_key.is_empty() {
            Cow::Borrowed(&self.var_name)
        } else if self.chunk_key.starts_with(&self.var_name)
            && self.chunk_key[self.var_name.len()..].starts_with('/')
        {
            Cow::Borrowed(&self.chunk_key)
        } else {
            Cow::Owned(format!(
                "{}/{}",
                self.var_name.trim_end_matches('/'),
                self.chunk_key.trim_start_matches('/')
            ))
        }
    }
}

/// Auto-detect ECMWF NDJSON `.index` vs NOAA/NCEP wgrib2 `.idx` and parse entries.
pub fn parse_remote_index(
    text: &str,
    total_file_bytes: Option<u64>,
) -> Result<Vec<RemoteIndexEntry>, HeaderError> {
    let trimmed_bom = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    for line in trimmed_bom.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') {
            return parse_ecmwf_index(text);
        }
        return parse_noaa_idx(text, total_file_bytes);
    }
    Ok(Vec::new())
}

/// Parse ECMWF Open Data / MARS NDJSON (`.index`) entries without external JSON dependencies.
pub fn parse_ecmwf_index(text: &str) -> Result<Vec<RemoteIndexEntry>, HeaderError> {
    let base_ptr = text.as_ptr() as usize;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut entries = Vec::new();

    for raw_line in body.lines() {
        let line_offset = (raw_line.as_ptr() as usize).saturating_sub(base_ptr);
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        let pairs = parse_json_object_line(line, line_offset)?;
        let mut entry = RemoteIndexEntry {
            msg_index: entries.len(),
            ..Default::default()
        };

        let mut has_offset = false;
        let mut has_explicit_offset = false;
        let mut has_explicit_length = false;
        let mut has_short_name = false;
        let mut has_param_id = false;
        let mut has_type_of_level = false;
        let mut has_level = false;
        let mut has_date = false;
        let mut has_time = false;

        for (key, val) in pairs {
            let k = key.as_ref();
            match k {
                "_offset" => {
                    entry.offset = val.as_u64().ok_or(HeaderError::Truncated {
                        offset: line_offset,
                        msg: "invalid _offset in ECMWF .index entry",
                    })?;
                    has_offset = true;
                    has_explicit_offset = true;
                }
                "offset" if !has_explicit_offset => {
                    entry.offset = val.as_u64().ok_or(HeaderError::Truncated {
                        offset: line_offset,
                        msg: "invalid offset in ECMWF .index entry",
                    })?;
                    has_offset = true;
                }
                "_length" => {
                    if !matches!(val, JsonVal::Null) {
                        entry.length = Some(val.as_u64().ok_or(HeaderError::Truncated {
                            offset: line_offset,
                            msg: "invalid _length in ECMWF .index entry",
                        })?);
                    } else {
                        entry.length = None;
                    }
                    has_explicit_length = true;
                }
                "length" if !has_explicit_length => {
                    if !matches!(val, JsonVal::Null) {
                        entry.length = Some(val.as_u64().ok_or(HeaderError::Truncated {
                            offset: line_offset,
                            msg: "invalid length in ECMWF .index entry",
                        })?);
                    }
                }
                "shortName" | "short_name" => {
                    if let Some(s) = val.as_scalar_string() {
                        entry.short_name = Some(s.into_owned());
                        has_short_name = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "paramId" | "param_id" => {
                    if let Some(id) = val.as_i64() {
                        entry.param_id = Some(id);
                        has_param_id = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "param" => {
                    match &val {
                        JsonVal::Str(s) => {
                            if !has_short_name {
                                entry.short_name = Some(s.as_ref().to_string());
                            }
                            if !has_param_id {
                                if let Ok(id) = s.trim().parse::<i64>() {
                                    entry.param_id = Some(id);
                                }
                            }
                        }
                        JsonVal::Num(s) => {
                            if !has_param_id {
                                if let Ok(id) = s.parse::<i64>() {
                                    entry.param_id = Some(id);
                                }
                            }
                        }
                        JsonVal::Array(items) if !has_short_name && items.len() == 1 => {
                            if let Some(s) = items[0].as_scalar_string() {
                                entry.short_name = Some(s.into_owned());
                            }
                        }
                        _ => {}
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "typeOfLevel" | "type_of_level" => {
                    if let Some(s) = val.as_scalar_string() {
                        entry.type_of_level = Some(s.into_owned());
                        has_type_of_level = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "levtype" => {
                    if !has_type_of_level {
                        if let Some(s) = val.as_scalar_string() {
                            entry.type_of_level = Some(s.into_owned());
                        }
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "level" => {
                    if let Some(lv) = val.as_f64() {
                        entry.level = Some(lv);
                        has_level = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "levelist" => {
                    if !has_level {
                        if let Some(lv) = val.as_f64() {
                            entry.level = Some(lv);
                        }
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "date" => {
                    if let Some(s) = val.as_scalar_string() {
                        entry.date = Some(s.into_owned());
                        has_date = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "dataDate" => {
                    if !has_date {
                        if let Some(s) = val.as_scalar_string() {
                            entry.date = Some(s.into_owned());
                        }
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "time" => {
                    if let Some(s) = val.as_scalar_string() {
                        entry.time = Some(s.into_owned());
                        has_time = true;
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "dataTime" => {
                    if !has_time {
                        if let Some(s) = val.as_scalar_string() {
                            entry.time = Some(s.into_owned());
                        }
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "step" => {
                    if let Some(s) = val.as_scalar_string() {
                        entry.step = Some(s.into_owned());
                    } else if matches!(val, JsonVal::Array(_)) {
                        entry.step = Some(val.to_attr_string());
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                "number" => {
                    if let Some(num) = val.as_i64() {
                        entry.number = Some(num);
                    }
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
                _ => {
                    push_non_null_attr(&mut entry.attrs, key, &val);
                }
            }
        }

        if !has_offset {
            return Err(HeaderError::Truncated {
                offset: line_offset,
                msg: "missing _offset in ECMWF .index entry",
            });
        }

        entries.push(entry);
    }

    Ok(entries)
}

/// Parse NOAA/NCEP `wgrib2`-style `.idx` lines (`msg_num:byte_offset:d=YYYYMMDDHH:VAR:level:fcst:...`).
///
/// For `d=YYYYMMDDHH`, `date` is set to `YYYYMMDD` and `time` is normalized to `HH00`
/// (or `HHMM` when 12+ digits are present). Byte `length` is computed from the next
/// strictly larger message offset, or `total_file_bytes - offset` for the final message.
pub fn parse_noaa_idx(
    text: &str,
    total_file_bytes: Option<u64>,
) -> Result<Vec<RemoteIndexEntry>, HeaderError> {
    let base_ptr = text.as_ptr() as usize;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut entries: Vec<RemoteIndexEntry> = Vec::new();

    for raw_line in body.lines() {
        let line_offset = (raw_line.as_ptr() as usize).saturating_sub(base_ptr);
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        let mut parts = line.split(':');
        let msg_num_str = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(HeaderError::Truncated {
                offset: line_offset,
                msg: "missing message number in NOAA .idx entry",
            })?;
        let offset_str = parts
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(HeaderError::Truncated {
                offset: line_offset,
                msg: "missing byte offset in NOAA .idx entry",
            })?;
        let date_str = parts.next().map(str::trim).ok_or(HeaderError::Truncated {
            offset: line_offset,
            msg: "missing date field in NOAA .idx entry",
        })?;

        let offset = offset_str
            .parse::<u64>()
            .map_err(|_| HeaderError::Truncated {
                offset: line_offset,
                msg: "invalid byte offset in NOAA .idx entry",
            })?;

        if !is_valid_idx_msg_num(msg_num_str) {
            return Err(HeaderError::Truncated {
                offset: line_offset,
                msg: "invalid message number in NOAA .idx entry",
            });
        }

        let mut entry = RemoteIndexEntry {
            msg_index: entries.len(),
            offset,
            ..Default::default()
        };

        if let Some(sub_index) = parse_idx_sub_index(msg_num_str) {
            entry
                .attrs
                .push(("wgrib_msg".to_string(), msg_num_str.to_string()));
            entry
                .attrs
                .push(("sub_index".to_string(), sub_index.to_string()));
        }

        if let Some(raw_dt) = date_str.strip_prefix("d=") {
            if !raw_dt.is_empty() {
                entry.attrs.push(("d".to_string(), raw_dt.to_string()));
            }
            if raw_dt.len() >= 8 && raw_dt.as_bytes()[..8].iter().all(u8::is_ascii_digit) {
                entry.date = Some(raw_dt[..8].to_string());
                if raw_dt.len() >= 12 && raw_dt.as_bytes()[8..12].iter().all(u8::is_ascii_digit) {
                    entry.time = Some(raw_dt[8..12].to_string());
                } else if raw_dt.len() == 10
                    && raw_dt.as_bytes()[8..10].iter().all(u8::is_ascii_digit)
                {
                    entry.time = Some(format!("{}00", &raw_dt[8..10]));
                }
            }
        } else if !date_str.is_empty() {
            entry
                .attrs
                .push(("date_field".to_string(), date_str.to_string()));
        }

        if let Some(var) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            entry.short_name = Some(var.to_string());
        }

        if let Some(level_desc) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            entry
                .attrs
                .push(("level_desc".to_string(), level_desc.to_string()));
            let (lvl, tol) = parse_noaa_level(level_desc);
            entry.level = lvl;
            entry.type_of_level = tol;
        }

        if let Some(fcst) = parts.next().map(str::trim).filter(|s| !s.is_empty()) {
            entry.step = Some(fcst.to_string());
        }

        for extra in parts {
            let extra = extra.trim();
            if extra.is_empty() {
                continue;
            }
            if let Some((k, v)) = extra.split_once('=') {
                let k = k.trim();
                let v = v.trim();
                if k == "ENS" && entry.number.is_none() {
                    if let Ok(n) = v.parse::<i64>() {
                        entry.number = Some(n);
                    }
                }
                entry.attrs.push((k.to_string(), v.to_string()));
            } else {
                entry.attrs.push(("attr".to_string(), extra.to_string()));
            }
        }

        entries.push(entry);
    }

    for i in 0..entries.len() {
        let cur_off = entries[i].offset;
        let mut next_off = None;
        let mut saw_smaller = false;
        for later in &entries[i + 1..] {
            if later.offset > cur_off {
                next_off = Some(later.offset);
                break;
            } else if later.offset < cur_off {
                saw_smaller = true;
                break;
            }
        }

        if let Some(next) = next_off {
            entries[i].length = Some(next - cur_off);
        } else if !saw_smaller {
            if let Some(total) = total_file_bytes {
                if total >= cur_off {
                    entries[i].length = Some(total - cur_off);
                }
            }
        }
    }

    Ok(entries)
}

/// Coalesce potentially unsorted or overlapping byte spans into bounded HTTP Range requests.
///
/// Spans with `length == 0` are ignored because HTTP Range headers are inclusive.
/// Adjacent or gapped spans within `max_gap_bytes` are merged as long as the merged
/// range length does not exceed `max_chunk_bytes` (an individual span larger than
/// `max_chunk_bytes` is still emitted intact as its own `CoalescedRange`).
///
/// Returns `Err` if any non-empty span overflows `u64` (`offset + length > u64::MAX`)
/// or exceeds `usize::MAX` bytes.
pub fn try_coalesce_byte_ranges(
    spans: &[ByteSpan],
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
) -> Result<Vec<CoalescedRange>, HeaderError> {
    let mut sorted: Vec<(ByteSpan, u64, usize)> = Vec::with_capacity(spans.len());
    for &span in spans {
        if span.length == 0 {
            continue;
        }
        let end_excl = span
            .offset
            .checked_add(span.length)
            .ok_or(HeaderError::Truncated {
                offset: 0,
                msg: "byte span offset + length overflows u64",
            })?;
        let len_usize = usize::try_from(span.length).map_err(|_| HeaderError::Truncated {
            offset: 0,
            msg: "byte span length exceeds platform usize",
        })?;
        sorted.push((span, end_excl, len_usize));
    }
    if sorted.is_empty() {
        return Ok(Vec::new());
    }

    sorted.sort_unstable_by_key(|&(s, _, _)| (s.offset, s.length, s.id));

    let mut out = Vec::new();
    let (first, mut cur_end_excl, first_len) = sorted[0];
    let mut cur_start = first.offset;
    let mut cur_items = vec![CoalescedSlice {
        id: first.id,
        rel_offset: 0,
        length: first_len,
    }];

    for (span, span_end_excl, span_len) in sorted.into_iter().skip(1) {
        let new_end_excl = cur_end_excl.max(span_end_excl);
        let new_chunk_len = new_end_excl - cur_start;
        let rel_u64 = span.offset - cur_start;
        let rel_usize = usize::try_from(rel_u64).ok();

        let can_merge = rel_usize.is_some()
            && usize::try_from(new_chunk_len).is_ok()
            && if span.offset <= cur_end_excl {
                // Overlapping or directly contiguous: always merge if it adds 0 extra bytes,
                // or if the expanded range remains within max_chunk_bytes.
                new_end_excl == cur_end_excl || new_chunk_len <= max_chunk_bytes
            } else {
                let gap = span.offset - cur_end_excl;
                gap <= max_gap_bytes && new_chunk_len <= max_chunk_bytes
            };

        if can_merge {
            cur_end_excl = new_end_excl;
            cur_items.push(CoalescedSlice {
                id: span.id,
                rel_offset: rel_usize.unwrap_or(0),
                length: span_len,
            });
        } else {
            out.push(CoalescedRange {
                start: cur_start,
                end_inclusive: cur_end_excl - 1,
                items: cur_items,
            });
            cur_start = span.offset;
            cur_end_excl = span_end_excl;
            cur_items = vec![CoalescedSlice {
                id: span.id,
                rel_offset: 0,
                length: span_len,
            }];
        }
    }

    out.push(CoalescedRange {
        start: cur_start,
        end_inclusive: cur_end_excl - 1,
        items: cur_items,
    });

    Ok(out)
}

/// Coalesce sorted/unsorted byte spans into merged HTTP Range requests (see [`try_coalesce_byte_ranges`]).
pub fn coalesce_byte_ranges(
    spans: &[ByteSpan],
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
) -> Vec<CoalescedRange> {
    if let Ok(v) = try_coalesce_byte_ranges(spans, max_gap_bytes, max_chunk_bytes) {
        return v;
    }
    let safe_spans: Vec<ByteSpan> = spans
        .iter()
        .copied()
        .filter(|s| {
            s.length > 0
                && s.offset.checked_add(s.length).is_some()
                && usize::try_from(s.length).is_ok()
        })
        .collect();
    try_coalesce_byte_ranges(&safe_spans, max_gap_bytes, max_chunk_bytes).unwrap_or_default()
}

/// Emit a Kerchunk v1 / VirtualiZarr reference JSON document from chunk references.
pub fn build_virtual_references_json(entries: &[VirtualChunkRef]) -> String {
    build_virtual_dataset_references_json(&[], entries)
}

/// Emit a Kerchunk v1 / VirtualiZarr reference JSON document with optional variable metadata.
pub fn build_virtual_dataset_references_json(
    vars: &[VirtualVarSpec],
    entries: &[VirtualChunkRef],
) -> String {
    build_virtual_dataset_references_json_with_jump_info(vars, entries, &[])
}

/// Emit a Kerchunk v1 / VirtualiZarr reference JSON document with optional variable metadata
/// and optional precomputed `(chunk_key, jump_info_json)` entries embedded under top-level `"jump_info"`.
pub fn build_virtual_dataset_references_json_with_jump_info(
    vars: &[VirtualVarSpec],
    entries: &[VirtualChunkRef],
    jump_info_json: &[(String, String)],
) -> String {
    let extra_ji: usize = jump_info_json
        .iter()
        .map(|(k, v)| k.len() + v.len() + 8)
        .sum();
    let est = 64 + vars.len() * 256 + entries.len() * 96 + extra_ji;
    let mut out = String::with_capacity(est);
    out.push_str("{\"version\":1,\"refs\":{\".zgroup\":");
    push_json_string(&mut out, "{\"zarr_format\":2}");

    for var in vars {
        let zarray_key = format!("{}/.zarray", var.name.trim_end_matches('/'));
        let zarray_val = var.to_zarray_json();
        out.push(',');
        push_json_string(&mut out, &zarray_key);
        out.push(':');
        push_json_string(&mut out, &zarray_val);

        let zattrs_key = format!("{}/.zattrs", var.name.trim_end_matches('/'));
        let zattrs_val = var.to_zattrs_json();
        out.push(',');
        push_json_string(&mut out, &zattrs_key);
        out.push(':');
        push_json_string(&mut out, &zattrs_val);
    }

    for entry in entries {
        let key = entry.full_key();
        out.push(',');
        push_json_string(&mut out, key.as_ref());
        out.push_str(":[");
        push_json_string(&mut out, &entry.url);
        let _ = write!(out, ",{},{}]", entry.offset, entry.length);
    }

    out.push('}');
    if !jump_info_json.is_empty() {
        out.push_str(",\"jump_info\":{");
        for (i, (key, raw_json)) in jump_info_json.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_json_string(&mut out, key);
            out.push(':');
            out.push_str(raw_json);
        }
        out.push('}');
    }
    out.push('}');
    out
}

/// Scan and resolve full submessage metadata across multiple GRIB files in parallel using Rayon.
pub fn scan_files_metadata_parallel(
    paths: &[PathBuf],
    reg: &Registry,
) -> Vec<Result<(PathBuf, Vec<SubmessageMeta>), HeaderError>> {
    scan_files_metadata_parallel_with_options(paths, reg, false, false, false)
}

/// Scan and resolve submessage metadata across multiple GRIB files in parallel with explicit options.
pub fn scan_files_metadata_parallel_with_options(
    paths: &[PathBuf],
    reg: &Registry,
    prefer_local_concepts: bool,
    read_pv: bool,
    skip_corrupted: bool,
) -> Vec<Result<(PathBuf, Vec<SubmessageMeta>), HeaderError>> {
    paths
        .par_iter()
        .map(|path| {
            let gf = GribFile::open_with_options(path, skip_corrupted)?;
            let metas = gf.resolve_all_meta(reg, prefer_local_concepts, read_pv);
            Ok((path.clone(), metas))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Internal helpers: zero-copy JSON parser, NOAA helpers, JSON escaping
// ---------------------------------------------------------------------------

pub(crate) enum JsonVal<'a> {
    Str(Cow<'a, str>),
    Num(&'a str),
    Bool(bool),
    Null,
    Array(Vec<JsonVal<'a>>),
    Object(Vec<(Cow<'a, str>, JsonVal<'a>)>),
}

impl<'a> JsonVal<'a> {
    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(s) => s.parse::<u64>().ok(),
            JsonVal::Str(s) => s.trim().parse::<u64>().ok(),
            _ => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            JsonVal::Num(s) => s.parse::<i64>().ok(),
            JsonVal::Str(s) => s.trim().parse::<i64>().ok(),
            JsonVal::Array(items) if items.len() == 1 => items[0].as_i64(),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(s) => s.parse::<f64>().ok(),
            JsonVal::Str(s) => s.trim().parse::<f64>().ok(),
            JsonVal::Array(items) if items.len() == 1 => items[0].as_f64(),
            _ => None,
        }
    }

    pub(crate) fn as_scalar_string(&self) -> Option<Cow<'a, str>> {
        match self {
            JsonVal::Str(Cow::Borrowed(s)) => Some(Cow::Borrowed(s)),
            JsonVal::Str(Cow::Owned(s)) => Some(Cow::Owned(s.clone())),
            JsonVal::Num(s) => Some(Cow::Borrowed(s)),
            JsonVal::Bool(true) => Some(Cow::Borrowed("true")),
            JsonVal::Bool(false) => Some(Cow::Borrowed("false")),
            JsonVal::Array(items) if items.len() == 1 => items[0].as_scalar_string(),
            _ => None,
        }
    }

    fn to_attr_string(&self) -> String {
        match self {
            JsonVal::Str(s) => s.as_ref().to_string(),
            JsonVal::Num(s) => (*s).to_string(),
            JsonVal::Bool(true) => "true".to_string(),
            JsonVal::Bool(false) => "false".to_string(),
            JsonVal::Null => "null".to_string(),
            JsonVal::Array(_) | JsonVal::Object(_) => {
                let mut out = String::new();
                self.write_json(&mut out);
                out
            }
        }
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonVal::Str(s) => push_json_string(out, s.as_ref()),
            JsonVal::Num(s) => out.push_str(s),
            JsonVal::Bool(true) => out.push_str("true"),
            JsonVal::Bool(false) => out.push_str("false"),
            JsonVal::Null => out.push_str("null"),
            JsonVal::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonVal::Object(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    push_json_string(out, k.as_ref());
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn push_non_null_attr<'a>(attrs: &mut Vec<(String, String)>, key: Cow<'a, str>, val: &JsonVal<'a>) {
    if !matches!(val, JsonVal::Null) {
        attrs.push((key.into_owned(), val.to_attr_string()));
    }
}

struct JsonScanner<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    base_offset: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(src: &'a str, base_offset: usize) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            base_offset,
        }
    }

    fn err(&self, msg: &'static str) -> HeaderError {
        HeaderError::Truncated {
            offset: self.base_offset + self.pos,
            msg,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_object(&mut self) -> Result<Vec<(Cow<'a, str>, JsonVal<'a>)>, HeaderError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.err("expected '{' at start of JSON object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(pairs);
        }

        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after JSON object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            pairs.push((key, val));

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(pairs);
                }
                _ => return Err(self.err("expected ',' or '}' in JSON object")),
            }
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal<'a>, HeaderError> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
            Some(b'{') => Ok(JsonVal::Object(self.parse_object()?)),
            Some(b'[') => Ok(JsonVal::Array(self.parse_array()?)),
            Some(b't') => {
                if self.src[self.pos..].starts_with("true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err(self.err("invalid JSON boolean literal"))
                }
            }
            Some(b'f') => {
                if self.src[self.pos..].starts_with("false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err(self.err("invalid JSON boolean literal"))
                }
            }
            Some(b'n') => {
                if self.src[self.pos..].starts_with("null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err(self.err("invalid JSON null literal"))
                }
            }
            Some(b'-' | b'0'..=b'9') => Ok(JsonVal::Num(self.parse_number()?)),
            _ => Err(self.err("unexpected token in JSON value")),
        }
    }

    fn parse_array(&mut self) -> Result<Vec<JsonVal<'a>>, HeaderError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => return Err(self.err("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<Cow<'a, str>, HeaderError> {
        if self.peek() != Some(b'"') {
            return Err(self.err("expected '\"' to start JSON string"));
        }
        self.pos += 1;
        let start = self.pos;

        // Zero-copy fast path for strings without escapes.
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = &self.src[start..self.pos];
                self.pos += 1;
                return Ok(Cow::Borrowed(s));
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            }
            self.pos += 1;
        }

        if self.pos >= self.bytes.len() {
            return Err(self.err("unterminated JSON string"));
        }

        let mut out = String::from(&self.src[start..self.pos]);
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(Cow::Owned(out));
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .peek()
                    .ok_or_else(|| self.err("unterminated JSON escape"))?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self.err("invalid UTF-16 low surrogate in JSON"));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| self.err("invalid unicode scalar in JSON"))?;
                                out.push(ch);
                            } else {
                                return Err(self.err("unpaired UTF-16 high surrogate in JSON"));
                            }
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(self.err("unexpected UTF-16 low surrogate in JSON"));
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| self.err("invalid unicode scalar in JSON"))?;
                            out.push(ch);
                        }
                    }
                    _ => return Err(self.err("invalid JSON escape sequence")),
                }
            } else if b < 0x20 {
                return Err(self.err("unescaped control character in JSON string"));
            } else {
                let ch = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("invalid UTF-8 in JSON string"))?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }

        Err(self.err("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16, HeaderError> {
        if self.bytes.len().saturating_sub(self.pos) < 4 {
            return Err(self.err("truncated \\uXXXX escape in JSON string"));
        }
        let raw = &self.bytes[self.pos..self.pos + 4];
        if !raw.iter().all(u8::is_ascii_hexdigit) {
            return Err(self.err("invalid hex digit in \\uXXXX escape"));
        }
        let hex = std::str::from_utf8(raw)
            .map_err(|_| self.err("invalid hex digit in \\uXXXX escape"))?;
        let val = u16::from_str_radix(hex, 16)
            .map_err(|_| self.err("invalid hex digit in \\uXXXX escape"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<&'a str, HeaderError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("invalid JSON number")),
        }

        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid fractional part in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("invalid exponent in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        Ok(&self.src[start..self.pos])
    }
}

pub(crate) fn parse_json_value<'a>(src: &'a str) -> Result<JsonVal<'a>, HeaderError> {
    let mut scanner = JsonScanner::new(src, 0);
    let val = scanner.parse_value()?;
    scanner.skip_ws();
    if scanner.pos != src.len() {
        return Err(scanner.err("trailing characters after JSON value"));
    }
    Ok(val)
}

fn parse_json_object_line<'a>(
    line: &'a str,
    line_offset: usize,
) -> Result<Vec<(Cow<'a, str>, JsonVal<'a>)>, HeaderError> {
    let mut scanner = JsonScanner::new(line, line_offset);
    let pairs = scanner.parse_object()?;
    scanner.skip_ws();
    if scanner.pos != line.len() {
        return Err(scanner.err("trailing characters after JSON object"));
    }
    Ok(pairs)
}

fn is_valid_idx_msg_num(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    if first.is_empty() || !first.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if let Some(second) = parts.next() {
        if second.is_empty() || !second.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
    }
    parts.next().is_none()
}

fn parse_idx_sub_index(msg_num: &str) -> Option<usize> {
    let (_, sub_str) = msg_num.split_once('.')?;
    sub_str.parse::<usize>().ok().map(|n| n.saturating_sub(1))
}

fn parse_noaa_level(level_desc: &str) -> (Option<f64>, Option<String>) {
    let trimmed = level_desc.trim();
    if trimmed.is_empty() {
        return (None, None);
    }
    let mut iter = trimmed.splitn(2, char::is_whitespace);
    let first = iter.next().unwrap_or("");
    let rest = iter.next().map(str::trim).filter(|s| !s.is_empty());

    if let Ok(val) = first.parse::<f64>() {
        if val.is_finite() {
            return (Some(val), rest.map(str::to_string));
        }
    }
    (None, Some(trimmed.to_string()))
}

fn push_usize_array(out: &mut String, vals: &[usize]) {
    out.push('[');
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

pub(crate) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        encode_grib2_message, Grib2EncodeSpec, GridSpec, InputValues, PackingSpec,
    };

    fn make_temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gribx_remote_index_{}_{}",
            name,
            std::process::id()
        ));
        crate::test_support::remove_dir_recursive(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn test_parse_ecmwf_index_types_and_escapes() {
        let ndjson = concat!(
            "\u{FEFF}",
            "{\"domain\":\"g\",\"date\":\"20240101\",\"time\":\"0000\",\"step\":\"6\",",
            "\"levtype\":\"pl\",\"levelist\":500,\"param\":\"t\",\"stream\":\"oper\",",
            "\"number\":1,\"_offset\":0,\"_length\":12345}\n",
            "\n",
            "{\"domain\":\"g\",\"dataDate\":20240102,\"dataTime\":1200,\"step\":[0,6],",
            "\"typeOfLevel\":\"isobaricInhPa\",\"level\":\"850.5\",\"shortName\":\"2t\",",
            "\"paramId\":167,\"note\":\"line1\\n\\u4e2d\\u6587\",\"_offset\":\"12345\",",
            "\"_length\":67890}\n"
        );

        let entries = parse_remote_index(ndjson, None).expect("parse ECMWF index");
        assert_eq!(entries.len(), 2);

        assert_eq!(entries[0].msg_index, 0);
        assert_eq!(entries[0].offset, 0);
        assert_eq!(entries[0].length, Some(12345));
        assert_eq!(entries[0].short_name.as_deref(), Some("t"));
        assert_eq!(entries[0].param_id, None);
        assert_eq!(entries[0].type_of_level.as_deref(), Some("pl"));
        assert_eq!(entries[0].level, Some(500.0));
        assert_eq!(entries[0].date.as_deref(), Some("20240101"));
        assert_eq!(entries[0].time.as_deref(), Some("0000"));
        assert_eq!(entries[0].step.as_deref(), Some("6"));
        assert_eq!(entries[0].number, Some(1));
        assert!(entries[0]
            .attrs
            .iter()
            .any(|(k, v)| k == "stream" && v == "oper"));
        assert!(entries[0]
            .attrs
            .iter()
            .any(|(k, v)| k == "domain" && v == "g"));

        assert_eq!(entries[1].msg_index, 1);
        assert_eq!(entries[1].offset, 12345);
        assert_eq!(entries[1].length, Some(67890));
        assert_eq!(entries[1].short_name.as_deref(), Some("2t"));
        assert_eq!(entries[1].param_id, Some(167));
        assert_eq!(entries[1].type_of_level.as_deref(), Some("isobaricInhPa"));
        assert_eq!(entries[1].level, Some(850.5));
        assert_eq!(entries[1].date.as_deref(), Some("20240102"));
        assert_eq!(entries[1].time.as_deref(), Some("1200"));
        assert_eq!(entries[1].step.as_deref(), Some("[0,6]"));
        assert!(entries[1]
            .attrs
            .iter()
            .any(|(k, v)| k == "note" && v == "line1\n中文"));
    }

    #[test]
    fn test_parse_ecmwf_index_rejects_missing_offset() {
        let bad = "{\"param\":\"t\",\"_length\":100}\n";
        let err = parse_ecmwf_index(bad).expect_err("missing _offset must error");
        assert!(matches!(err, HeaderError::Truncated { .. }));
    }

    #[test]
    fn test_parse_noaa_idx_with_and_without_total_bytes() {
        let idx = "\
1:0:d=2024010100:PRMSL:mean sea level:anl:
2:1024:d=2024010100:TMP:500 mb:6 hour fcst:
3:3500:d=2024010100:UGRD:10 m above ground:6 hour fcst:ENS=+3
";
        let without_total = parse_remote_index(idx, None).expect("parse idx without total");
        assert_eq!(without_total.len(), 3);
        assert_eq!(without_total[0].msg_index, 0);
        assert_eq!(without_total[0].offset, 0);
        assert_eq!(without_total[0].length, Some(1024));
        assert_eq!(without_total[0].short_name.as_deref(), Some("PRMSL"));
        assert_eq!(
            without_total[0].type_of_level.as_deref(),
            Some("mean sea level")
        );
        assert_eq!(without_total[0].level, None);
        assert_eq!(without_total[0].date.as_deref(), Some("20240101"));
        assert_eq!(without_total[0].time.as_deref(), Some("0000"));
        assert_eq!(without_total[0].step.as_deref(), Some("anl"));

        assert_eq!(without_total[1].offset, 1024);
        assert_eq!(without_total[1].length, Some(2476));
        assert_eq!(without_total[1].level, Some(500.0));
        assert_eq!(without_total[1].type_of_level.as_deref(), Some("mb"));
        assert_eq!(without_total[1].step.as_deref(), Some("6 hour fcst"));

        assert_eq!(without_total[2].offset, 3500);
        assert_eq!(without_total[2].length, None);
        assert_eq!(without_total[2].level, Some(10.0));
        assert_eq!(
            without_total[2].type_of_level.as_deref(),
            Some("m above ground")
        );
        assert_eq!(without_total[2].number, Some(3));

        let with_total = parse_noaa_idx(idx, Some(5000)).expect("parse idx with total");
        assert_eq!(with_total[2].length, Some(1500));
    }

    #[test]
    fn test_parse_noaa_idx_submessages_share_message_length() {
        let idx = "\
1.1:100:d=2024050112:UGRD:10 m above ground:anl:
1.2:100:d=2024050112:VGRD:10 m above ground:anl:
2:900:d=2024050112:TMP:2 m above ground:anl:
";
        let entries = parse_noaa_idx(idx, Some(1500)).expect("parse submessage idx");
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].msg_index, 0);
        assert_eq!(entries[1].msg_index, 1);
        assert_eq!(entries[2].msg_index, 2);
        assert!(entries[0]
            .attrs
            .iter()
            .any(|(k, v)| k == "sub_index" && v == "0"));
        assert!(entries[1]
            .attrs
            .iter()
            .any(|(k, v)| k == "sub_index" && v == "1"));
        assert_eq!(entries[0].length, Some(800));
        assert_eq!(entries[1].length, Some(800));
        assert_eq!(entries[2].length, Some(600));
    }

    #[test]
    fn test_coalesce_byte_ranges_gap_cap_overlap_unsorted() {
        // Unsorted, overlapping, gap-mergeable, and exceeding max_chunk_bytes
        let spans = vec![
            ByteSpan {
                id: 3,
                offset: 1000,
                length: 100, // [1000, 1100) -> separated by gap 750 (> 200) -> new chunk
            },
            ByteSpan {
                id: 1,
                offset: 150,
                length: 100, // [150, 250) -> overlaps [100, 200)
            },
            ByteSpan {
                id: 0,
                offset: 100,
                length: 100, // [100, 200)
            },
            ByteSpan {
                id: 2,
                offset: 300,
                length: 50, // [300, 350) -> gap 50 <= 100, total 250 <= 300 -> merges!
            },
            ByteSpan {
                id: 4,
                offset: 1120,
                length: 250, // [1120, 1370) -> gap 20 <= 100, BUT total 370 > 300 -> splits!
            },
            ByteSpan {
                id: 5,
                offset: 5000,
                length: 0, // ignored zero-length span
            },
        ];

        let coalesced = coalesce_byte_ranges(&spans, 100, 300);
        assert_eq!(coalesced.len(), 3);

        // Chunk 0: [100, 349] (250 bytes) containing ids 0, 1, 2
        assert_eq!(coalesced[0].start, 100);
        assert_eq!(coalesced[0].end_inclusive, 349);
        assert_eq!(coalesced[0].byte_len(), 250);
        assert_eq!(coalesced[0].http_range_header(), "bytes=100-349");
        assert_eq!(
            coalesced[0].items,
            vec![
                CoalescedSlice {
                    id: 0,
                    rel_offset: 0,
                    length: 100
                },
                CoalescedSlice {
                    id: 1,
                    rel_offset: 50,
                    length: 100
                },
                CoalescedSlice {
                    id: 2,
                    rel_offset: 200,
                    length: 50
                },
            ]
        );

        // Chunk 1: [1000, 1099]
        assert_eq!(coalesced[1].start, 1000);
        assert_eq!(coalesced[1].end_inclusive, 1099);
        assert_eq!(
            coalesced[1].items,
            vec![CoalescedSlice {
                id: 3,
                rel_offset: 0,
                length: 100
            }]
        );

        // Chunk 2: [1120, 1369]
        assert_eq!(coalesced[2].start, 1120);
        assert_eq!(coalesced[2].end_inclusive, 1369);
        assert_eq!(
            coalesced[2].items,
            vec![CoalescedSlice {
                id: 4,
                rel_offset: 0,
                length: 250
            }]
        );
    }

    #[test]
    fn test_build_virtual_references_json_escaping_and_structure() {
        let vars = vec![VirtualVarSpec {
            name: "t2m".to_string(),
            shape: vec![2, 10, 20],
            chunks: vec![1, 10, 20],
            dtype: "<f4".to_string(),
            dims: vec![
                "time".to_string(),
                "latitude".to_string(),
                "longitude".to_string(),
            ],
            attrs: vec![
                ("units".to_string(), "K".to_string()),
                ("note".to_string(), "a\"b\\c\n\t\x01".to_string()),
            ],
            codec_id: Some("grib".to_string()),
        }];

        let refs = vec![
            VirtualChunkRef {
                var_name: "t2m".to_string(),
                chunk_key: "0.0.0".to_string(),
                url: "https://example.org/file?q=\"test\"&p=a\\b\n".to_string(),
                offset: 0,
                length: 4096,
            },
            VirtualChunkRef {
                var_name: "t2m".to_string(),
                chunk_key: "t2m/1.0.0".to_string(),
                url: "s3://bucket/path/file.grib2".to_string(),
                offset: 4096,
                length: 8192,
            },
        ];

        let json_only_refs = build_virtual_references_json(&refs);
        // Parse back with our JSON scanner to verify strict RFC 8259 validity!
        let parsed_min = parse_json_object_line(&json_only_refs, 0).expect("valid Kerchunk JSON");
        assert_eq!(parsed_min[0].0.as_ref(), "version");
        assert_eq!(parsed_min[0].1.as_i64(), Some(1));
        assert_eq!(parsed_min[1].0.as_ref(), "refs");
        if let JsonVal::Object(ref map) = parsed_min[1].1 {
            assert_eq!(map[0].0.as_ref(), ".zgroup");
            assert_eq!(
                map[0].1.as_scalar_string().as_deref(),
                Some("{\"zarr_format\":2}")
            );
            assert_eq!(map[1].0.as_ref(), "t2m/0.0.0");
            assert_eq!(map[2].0.as_ref(), "t2m/1.0.0");
            if let JsonVal::Array(ref tuple) = map[1].1 {
                assert_eq!(tuple.len(), 3);
                assert_eq!(
                    tuple[0].as_scalar_string().as_deref(),
                    Some("https://example.org/file?q=\"test\"&p=a\\b\n")
                );
                assert_eq!(tuple[1].as_u64(), Some(0));
                assert_eq!(tuple[2].as_u64(), Some(4096));
            } else {
                panic!("expected array tuple");
            }
        } else {
            panic!("expected refs object");
        }

        let json_full = build_virtual_dataset_references_json(&vars, &refs);
        let parsed_full =
            parse_json_object_line(&json_full, 0).expect("valid Kerchunk dataset JSON");
        if let JsonVal::Object(ref map) = parsed_full[1].1 {
            let zarray_str = map
                .iter()
                .find(|(k, _)| k.as_ref() == "t2m/.zarray")
                .and_then(|(_, v)| v.as_scalar_string())
                .expect("t2m/.zarray present");
            parse_json_object_line(zarray_str.as_ref(), 0).expect("valid embedded .zarray JSON");

            let zattrs_str = map
                .iter()
                .find(|(k, _)| k.as_ref() == "t2m/.zattrs")
                .and_then(|(_, v)| v.as_scalar_string())
                .expect("t2m/.zattrs present");
            let zattrs_pairs = parse_json_object_line(zattrs_str.as_ref(), 0)
                .expect("valid embedded .zattrs JSON");
            assert!(zattrs_pairs.iter().any(|(k, v)| k.as_ref() == "note"
                && v.as_scalar_string().as_deref() == Some("a\"b\\c\n\t\x01")));
        } else {
            panic!("expected refs object");
        }
    }

    #[test]
    fn test_scan_files_metadata_parallel() {
        let dir = make_temp_dir("parallel_scan");
        let f1 = dir.join("f1.grib2");
        let f2 = dir.join("f2.grib2");
        let missing = dir.join("does_not_exist.grib2");

        let spec1 = Grib2EncodeSpec {
            parameter_category: 0,
            parameter_number: 0,
            hour: 0,
            forecast_time: 6,
            grid: GridSpec::RegularLl {
                ni: 4,
                nj: 3,
                lat_first: 10.0,
                lat_last: 0.0,
                lon_first: 0.0,
                lon_last: 15.0,
                di: Some(5.0),
                dj: Some(5.0),
                i_scans_negatively: false,
                j_scans_positively: false,
                j_points_are_consecutive: false,
                alternative_row_scanning: false,
                uv_relative_to_grid: false,
            },
            ..Default::default()
        };
        let mut spec2 = spec1.clone();
        spec2.forecast_time = 12;

        let vals = vec![280.0_f64; 12];
        let b1 = encode_grib2_message(
            InputValues::F64(&vals),
            &spec1,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .expect("encode grib2 #1");
        let b2 = encode_grib2_message(
            InputValues::F64(&vals),
            &spec2,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .expect("encode grib2 #2");

        std::fs::write(&f1, &b1).expect("write f1");
        std::fs::write(&f2, &b2).expect("write f2");

        let paths = vec![f1.clone(), f2.clone(), missing.clone()];
        let results = scan_files_metadata_parallel(&paths, Registry::global());
        assert_eq!(results.len(), 3);

        let (p1, m1) = results[0].as_ref().expect("f1 ok");
        assert_eq!(p1, &f1);
        assert_eq!(m1.len(), 1);
        assert_eq!(m1[0].resolved.short_name, "t");
        assert_eq!(m1[0].resolved.end_step, gribx_registry::StepValue::Int(6));

        let (p2, m2) = results[1].as_ref().expect("f2 ok");
        assert_eq!(p2, &f2);
        assert_eq!(m2.len(), 1);
        assert_eq!(m2[0].resolved.short_name, "t");
        assert_eq!(m2[0].resolved.end_step, gribx_registry::StepValue::Int(12));

        assert!(matches!(results[2], Err(HeaderError::Io { .. })));

        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn test_edge_cases_empty_surrogate_and_oversize_span() {
        assert!(parse_remote_index("  \n\t ", None).unwrap().is_empty());
        assert!(parse_noaa_idx("bad_line_no_colon", None).is_err());

        let surrogate = "{\"_offset\":10,\"param\":\"\\uD83D\\uDE00\"}\n";
        let entries = parse_ecmwf_index(surrogate).expect("parse UTF-16 surrogate pair");
        assert_eq!(entries[0].short_name.as_deref(), Some("😀"));

        let spans = vec![
            ByteSpan {
                id: 0,
                offset: 0,
                length: 1000,
            },
            ByteSpan {
                id: 1,
                offset: 200,
                length: 100,
            },
            ByteSpan {
                id: 2,
                offset: 1050,
                length: 10,
            },
        ];
        let coalesced = coalesce_byte_ranges(&spans, 100, 300);
        assert_eq!(coalesced.len(), 2);
        assert_eq!(coalesced[0].start, 0);
        assert_eq!(coalesced[0].end_inclusive, 999);
        assert_eq!(coalesced[0].items.len(), 2);
        assert_eq!(coalesced[1].start, 1050);
        assert_eq!(coalesced[1].end_inclusive, 1059);
    }

    #[test]
    fn test_untrusted_hex_escape_and_span_overflow_rejected() {
        let non_ascii_escape = "{\"_offset\":0,\"a\":\"\\u00中\"}";
        assert!(parse_remote_index(non_ascii_escape, None).is_err());

        let overflow_spans = [ByteSpan {
            id: 0,
            offset: u64::MAX,
            length: 10,
        }];
        assert!(try_coalesce_byte_ranges(&overflow_spans, 65536, 8 * 1024 * 1024).is_err());

        let inverted = CoalescedRange {
            start: 100,
            end_inclusive: 50,
            items: Vec::new(),
        };
        assert_eq!(inverted.byte_len(), 0);
    }
}
