//! Rayon parallel multi-file GRIB1/GRIB2 metadata + optional [`JumpInfo`] scanner
//! for opt-in persistent directory catalogs.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use gribx_registry::{Registry, StepValue};

use crate::decode::JumpInfo;
use crate::error::{DecodeError, HeaderError};
use crate::filter::{FilterError, ProgressTarget};
use crate::header::{GribFile, SharedBytes, SubmessageMeta};
use crate::progress::{ProgressReporter, WriteProgress};
use crate::range_source::ByteRangeSource;

/// Options controlling [`scan_catalog_files_parallel`].
#[derive(Debug, Clone, Copy, Default)]
pub struct CatalogScanOptions {
    /// Extract serialized [`JumpInfo`] JSON for CCSDS (`5.42`) and Complex (`5.2`/`5.3`) submessages.
    pub include_jump_info: bool,
    /// Prefer local ecCodes concepts when resolving parameter metadata.
    pub prefer_local_concepts: bool,
    /// Skip corrupted frames instead of stopping at the first malformed message.
    pub skip_corrupted: bool,
}

/// Compact per-submessage metadata row produced by [`scan_catalog_files_parallel`].
#[derive(Debug, Clone)]
pub struct CatalogEntryRow {
    pub msg_index: usize,
    pub sub_index: u32,
    pub msg_offset: u64,
    pub msg_len: u64,
    pub edition: u8,
    pub centre: String,
    pub param_id: i64,
    pub short_name: String,
    pub name: String,
    pub units: String,
    pub cf_var_name: String,
    pub data_date: i64,
    pub data_time: i64,
    pub validity_date: i64,
    pub validity_time: i64,
    pub step_type: String,
    pub step_units: i64,
    pub start_step: String,
    pub end_step: String,
    pub step_num: Option<f64>,
    pub type_of_level: String,
    pub level: f64,
    pub bottom_level: f64,
    pub data_type: String,
    pub grid_type: String,
    pub md5_grid_section: String,
    pub packing_type: String,
    pub bits_per_value: u8,
    pub number_of_points: usize,
    pub ni: Option<u32>,
    pub nj: Option<u32>,
    pub number: Option<i64>,
    pub total_number: Option<i64>,
    pub uuid_of_hgrid: Option<String>,
    pub number_of_grid_used: Option<i64>,
    pub number_of_grid_in_reference: Option<i64>,
    pub pv_present: bool,
    pub nlev: Option<i64>,
    pub uuid_of_vgrid: Option<String>,
    pub jump_info_json: Option<String>,
}

/// Scanned catalog summary and message rows for a single GRIB file.
#[derive(Debug, Clone)]
pub struct CatalogFileScan {
    pub path: PathBuf,
    pub mtime_ns: i64,
    pub file_size: u64,
    pub skipped_offsets: Vec<usize>,
    pub entries: Vec<CatalogEntryRow>,
}

#[inline]
fn system_time_to_ns(ts: SystemTime) -> i64 {
    match ts.duration_since(UNIX_EPOCH) {
        Ok(d) => i64::try_from(d.as_nanos()).unwrap_or(i64::MAX),
        Err(err) => {
            let d = err.duration();
            -i64::try_from(d.as_nanos()).unwrap_or(i64::MAX)
        }
    }
}

#[inline]
fn format_step_value(step: &StepValue) -> (String, Option<f64>) {
    match step {
        StepValue::Int(v) => (v.to_string(), Some(*v as f64)),
        StepValue::Text(s) => {
            let num = s.trim().parse::<f64>().ok().filter(|v| v.is_finite());
            (s.clone(), num)
        }
        StepValue::Unavailable => ("unavailable".to_string(), None),
    }
}

/// Scan a single GRIB file into compact [`CatalogEntryRow`] records.
pub fn scan_catalog_file(
    path: &Path,
    reg: &Registry,
    opts: CatalogScanOptions,
) -> Result<CatalogFileScan, HeaderError> {
    scan_catalog_file_with_hook(path, reg, opts, &mut |_msg_len| Ok(())).map_err(|err| match err {
        CatalogScanError::Header(h) => h,
        CatalogScanError::Progress(e) => HeaderError::Io {
            path: path.display().to_string(),
            source: std::io::Error::other(e.to_string()),
        },
    })
}

enum CatalogScanError {
    Header(HeaderError),
    Progress(FilterError),
}

fn scan_catalog_file_with_hook(
    path: &Path,
    reg: &Registry,
    opts: CatalogScanOptions,
    on_msg: &mut dyn FnMut(u64) -> Result<(), FilterError>,
) -> Result<CatalogFileScan, CatalogScanError> {
    let fs_meta = fs::metadata(path).map_err(|source| {
        CatalogScanError::Header(HeaderError::Io {
            path: path.display().to_string(),
            source,
        })
    })?;
    let file_size = fs_meta.len();
    let mtime_ns = fs_meta.modified().map(system_time_to_ns).unwrap_or(0);

    let gf =
        GribFile::open_with_options(path, opts.skip_corrupted).map_err(CatalogScanError::Header)?;
    let skipped_offsets = gf.skipped_offsets().to_vec();
    let metas = gf.resolve_all_meta(reg, opts.prefer_local_concepts, false);
    let subs = gf.submessages();

    let mut entries = Vec::with_capacity(metas.len());
    for (msg_index, (sub, meta)) in subs.iter().zip(metas.iter()).enumerate() {
        let msg_offset = gf.logical_msg_offset(msg_index) as u64;
        let msg_len = meta.msg_len as u64;
        let jump_info_json = if opts.include_jump_info {
            match JumpInfo::from_submessage(
                gf.submessage_bytes(msg_index),
                sub,
                &meta.grid,
                msg_index,
            ) {
                Ok(Some(mut ji)) => {
                    ji.msg_offset = msg_offset;
                    Some(ji.to_json())
                }
                Ok(None) => None,
                Err(_) if opts.skip_corrupted => None,
                Err(err) => {
                    return Err(CatalogScanError::Header(HeaderError::Io {
                        path: path.display().to_string(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            err.to_string(),
                        ),
                    }));
                }
            }
        } else {
            None
        };

        let (start_step, _) = format_step_value(&meta.resolved.start_step);
        let (end_step, step_num) = format_step_value(&meta.resolved.end_step);
        let level = if meta.resolved.level.is_finite() {
            meta.resolved.level
        } else {
            0.0
        };
        let bottom_level = if meta.bottom_level.is_finite() {
            meta.bottom_level
        } else {
            level
        };
        let (uuid_of_hgrid, number_of_grid_used, number_of_grid_in_reference) =
            match meta.grid.projection.as_ref() {
                Some(crate::projections::ProjectionGrid::Unstructured(u)) => (
                    Some(u.uuid_hex()),
                    Some(i64::from(u.number_of_grid_used)),
                    Some(i64::from(u.number_of_grid_in_reference)),
                ),
                _ => (None, None, None),
            };
        let nlev = meta
            .gen_vert_height_coords
            .and_then(|gv| gv.nlev.is_finite().then_some(gv.nlev.round() as i64));
        let uuid_of_vgrid = meta.gen_vert_height_coords.as_ref().map(|gv| gv.uuid_hex());

        entries.push(CatalogEntryRow {
            msg_index,
            sub_index: meta.sub_index,
            msg_offset,
            msg_len,
            edition: meta.resolved.edition,
            centre: meta.resolved.centre.clone(),
            param_id: meta.resolved.param_id,
            short_name: meta.resolved.short_name.clone(),
            name: meta.resolved.name.clone(),
            units: meta.resolved.units.clone(),
            cf_var_name: meta.resolved.cf_var_name.clone(),
            data_date: meta.resolved.data_date,
            data_time: meta.resolved.data_time,
            validity_date: meta.resolved.validity_date,
            validity_time: meta.resolved.validity_time,
            step_type: meta.resolved.step_type.clone(),
            step_units: meta.resolved.step_units,
            start_step,
            end_step,
            step_num,
            type_of_level: meta.resolved.type_of_level.clone(),
            level,
            bottom_level,
            data_type: meta.resolved.data_type.clone(),
            grid_type: meta.grid.grid_type.clone(),
            md5_grid_section: meta.md5_grid_section.clone(),
            packing_type: meta.packing_type.clone(),
            bits_per_value: meta.bits_per_value,
            number_of_points: meta.grid.number_of_points,
            ni: meta.grid.ni,
            nj: meta.grid.nj,
            number: meta.number,
            total_number: meta.total_number,
            uuid_of_hgrid,
            number_of_grid_used,
            number_of_grid_in_reference,
            pv_present: meta.pv_present(),
            nlev,
            uuid_of_vgrid,
            jump_info_json,
        });
        on_msg(msg_len).map_err(CatalogScanError::Progress)?;
    }

    Ok(CatalogFileScan {
        path: path.to_path_buf(),
        mtime_ns,
        file_size,
        skipped_offsets,
        entries,
    })
}

/// Scan multiple GRIB files in parallel using Rayon.
pub fn scan_catalog_files_parallel(
    paths: &[PathBuf],
    reg: &Registry,
    opts: CatalogScanOptions,
) -> Vec<Result<CatalogFileScan, HeaderError>> {
    if paths.len() <= 1 {
        return paths
            .iter()
            .map(|path| scan_catalog_file(path, reg, opts))
            .collect();
    }
    let cap = crate::planner::scoped_thread_cap().map(|c| c.min(paths.len()));
    crate::parallel::run_with_thread_cap(cap, || {
        crate::parallel::par_collect(paths.len(), 1, |idx| {
            scan_catalog_file(&paths[idx], reg, opts)
        })
    })
}

/// Scan multiple GRIB files with optional per-message progress reporting.
pub fn scan_catalog_files_parallel_with_progress(
    paths: &[PathBuf],
    reg: &Registry,
    opts: CatalogScanOptions,
    progress: Option<ProgressTarget<'_>>,
) -> Result<Vec<Result<CatalogFileScan, HeaderError>>, FilterError> {
    match progress {
        None => Ok(scan_catalog_files_parallel(paths, reg, opts)),
        Some(ProgressTarget::Stderr {
            label,
            mode,
            is_child_worker,
            target_name,
        }) => {
            let mut rep = ProgressReporter::for_stderr(
                label,
                "none",
                None,
                target_name,
                mode,
                is_child_worker,
            );
            if !rep.is_enabled() {
                return Ok(scan_catalog_files_parallel(paths, reg, opts));
            }
            if paths.is_empty() {
                rep.finish(0, 0, 0);
                return Ok(Vec::new());
            }
            let rep_mutex = Mutex::new(rep);
            let done_msgs = AtomicUsize::new(0);
            let raw_bytes = AtomicU64::new(0);
            let scan_one = |path: &PathBuf| -> Result<CatalogFileScan, HeaderError> {
                let mut hook = |msg_len: u64| -> Result<(), FilterError> {
                    let done = done_msgs.fetch_add(1, Ordering::Relaxed) + 1;
                    let bytes = raw_bytes
                        .fetch_add(msg_len, Ordering::Relaxed)
                        .saturating_add(msg_len);
                    if let Ok(mut guard) = rep_mutex.lock() {
                        guard.update(done, bytes, bytes);
                    }
                    Ok(())
                };
                scan_catalog_file_with_hook(path, reg, opts, &mut hook).map_err(|err| match err {
                    CatalogScanError::Header(h) => h,
                    CatalogScanError::Progress(e) => HeaderError::Io {
                        path: path.display().to_string(),
                        source: std::io::Error::other(e.to_string()),
                    },
                })
            };
            let out = if paths.len() <= 1 {
                paths.iter().map(scan_one).collect()
            } else {
                let cap = crate::planner::scoped_thread_cap().map(|c| c.min(paths.len()));
                crate::parallel::run_with_thread_cap(cap, || {
                    crate::parallel::par_collect(paths.len(), 1, |idx| scan_one(&paths[idx]))
                })
            };
            let final_done = done_msgs.load(Ordering::Relaxed);
            let final_bytes = raw_bytes.load(Ordering::Relaxed);
            if let Ok(mut guard) = rep_mutex.lock() {
                guard.finish(final_done, final_bytes, final_bytes);
            }
            Ok(out)
        }
        Some(ProgressTarget::Callback(cb)) => {
            let start = Instant::now();
            let mut done_msgs = 0usize;
            let mut raw_bytes = 0u64;
            let mut out = Vec::with_capacity(paths.len());
            for path in paths {
                let mut hook = |msg_len: u64| -> Result<(), FilterError> {
                    done_msgs += 1;
                    raw_bytes = raw_bytes.saturating_add(msg_len);
                    cb(WriteProgress {
                        messages_done: done_msgs,
                        messages_total: None,
                        raw_bytes,
                        compressed_bytes: raw_bytes,
                        elapsed_s: start.elapsed().as_secs_f64(),
                        done: false,
                    })
                };
                match scan_catalog_file_with_hook(path, reg, opts, &mut hook) {
                    Ok(scan) => out.push(Ok(scan)),
                    Err(CatalogScanError::Header(h)) => out.push(Err(h)),
                    Err(CatalogScanError::Progress(e)) => return Err(e),
                }
            }
            cb(WriteProgress {
                messages_done: done_msgs,
                messages_total: Some(done_msgs),
                raw_bytes,
                compressed_bytes: raw_bytes,
                elapsed_s: start.elapsed().as_secs_f64(),
                done: true,
            })?;
            Ok(out)
        }
    }
}

/// Read only the requested `(offset, len)` byte spans from `path` via positioned `pread`/`seek_read`.
pub fn read_file_byte_spans(
    path: &Path,
    spans: &[(u64, usize)],
) -> Result<Vec<Vec<u8>>, DecodeError> {
    let file = fs::File::open(path).map_err(|source| DecodeError::Io { offset: 0, source })?;
    file.read_ranges(spans)
}

/// Request entry `(path, [(msg_offset, msg_len, sub_index), ...])` for [`open_catalog_sources_parallel`].
pub type FileSliceRequest = (PathBuf, Vec<(u64, u64, u32)>);

/// Sliced GRIB source opened from byte spans or container entries for catalog-backed queries.
pub struct CatalogSlicedSource {
    pub file: GribFile,
    pub metas: Vec<SubmessageMeta>,
    pub orig_indices: Vec<usize>,
    pub mapped_indices: Vec<usize>,
}

struct OwnedChunkBytes(Vec<u8>);

impl SharedBytes for OwnedChunkBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

fn open_one_sliced_source(
    path: &Path,
    requests: &[(u64, u64, u32)],
    reg: &Registry,
    prefer_local: bool,
    read_pv: bool,
    skip_corrupted: bool,
) -> Result<CatalogSlicedSource, HeaderError> {
    let (gf, loc_to_file_idx) = if crate::archive::is_container_path(path) {
        let gf = GribFile::open_with_options(path, skip_corrupted)?;
        let mut map: HashMap<(u64, u32), usize> = HashMap::with_capacity(gf.submessages().len());
        for (file_idx, sub) in gf.submessages().iter().enumerate() {
            let logical = gf.logical_msg_offset(file_idx) as u64;
            map.insert((logical, sub.sub_index), file_idx);
        }
        (gf, map)
    } else {
        let mut unique_spans: Vec<(u64, usize)> = Vec::new();
        let mut span_seen: HashMap<(u64, usize), usize> = HashMap::new();
        for &(off, len, _) in requests {
            let len_usize = usize::try_from(len).map_err(|_| HeaderError::Io {
                path: path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "message length exceeds addressable memory",
                ),
            })?;
            let key = (off, len_usize);
            if let std::collections::hash_map::Entry::Vacant(entry) = span_seen.entry(key) {
                entry.insert(unique_spans.len());
                unique_spans.push(key);
            }
        }

        let raw_chunks =
            read_file_byte_spans(path, &unique_spans).map_err(|e| HeaderError::Io {
                path: path.display().to_string(),
                source: std::io::Error::other(e.to_string()),
            })?;

        let mut chunk_starts: Vec<u64> = Vec::with_capacity(unique_spans.len());
        let mut cur_start: u64 = 0;
        let mut shared_chunks: Vec<Arc<dyn SharedBytes>> = Vec::with_capacity(raw_chunks.len());
        for chunk in raw_chunks {
            chunk_starts.push(cur_start);
            cur_start = cur_start.saturating_add(chunk.len() as u64);
            shared_chunks.push(Arc::new(OwnedChunkBytes(chunk)));
        }

        let gf = GribFile::from_chunks_with_options(shared_chunks, skip_corrupted);
        let mut map: HashMap<(u64, u32), usize> = HashMap::with_capacity(gf.submessages().len());
        for (file_idx, sub) in gf.submessages().iter().enumerate() {
            let logical = gf.logical_msg_offset(file_idx) as u64;
            let chunk_idx = chunk_starts
                .partition_point(|&start| start <= logical)
                .saturating_sub(1);
            let orig_offset = unique_spans[chunk_idx].0;
            map.insert((orig_offset, sub.sub_index), file_idx);
        }
        (gf, map)
    };

    let mut all_metas = gf.resolve_all_meta(reg, prefer_local, read_pv);

    let mut kept_file_indices: Vec<usize> = Vec::with_capacity(requests.len());
    let mut kept_metas: Vec<SubmessageMeta> = Vec::with_capacity(requests.len());
    let mut file_idx_to_local: HashMap<usize, usize> = HashMap::with_capacity(requests.len());
    let mut mapped_indices: Vec<usize> = Vec::with_capacity(requests.len());

    for &(off, _len, sub_idx) in requests {
        let Some(&file_idx) = loc_to_file_idx.get(&(off, sub_idx)) else {
            return Err(HeaderError::Io {
                path: path.display().to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "catalog entry (offset={off}, sub_index={sub_idx}) not found in file; catalog may be stale"
                    ),
                ),
            });
        };
        let local_idx = if let Some(&existing) = file_idx_to_local.get(&file_idx) {
            existing
        } else {
            let next = kept_file_indices.len();
            file_idx_to_local.insert(file_idx, next);
            kept_file_indices.push(file_idx);
            kept_metas.push(all_metas[file_idx].clone());
            next
        };
        mapped_indices.push(local_idx);
    }
    all_metas.clear();

    Ok(CatalogSlicedSource {
        file: gf,
        metas: kept_metas,
        orig_indices: kept_file_indices,
        mapped_indices,
    })
}

/// Open only matched `(msg_offset, msg_len, sub_index)` byte spans across matched files in
/// parallel using positioned `pread` (never touching unrelated files or unrelated messages),
/// honoring the active scoped Rayon thread cap.
pub fn open_catalog_sources_parallel(
    file_requests: &[FileSliceRequest],
    reg: &Registry,
    prefer_local: bool,
    read_pv: bool,
    skip_corrupted: bool,
) -> Result<Vec<CatalogSlicedSource>, HeaderError> {
    if file_requests.is_empty() {
        return Ok(Vec::new());
    }
    if file_requests.len() == 1 {
        let (path, reqs) = &file_requests[0];
        return Ok(vec![open_one_sliced_source(
            path,
            reqs,
            reg,
            prefer_local,
            read_pv,
            skip_corrupted,
        )?]);
    }
    let thread_cap = crate::planner::scoped_thread_cap().map(|c| c.min(file_requests.len().max(1)));
    crate::parallel::run_with_thread_cap(thread_cap, || {
        crate::parallel::par_try_collect(file_requests.len(), 1, |idx| {
            let (path, reqs) = &file_requests[idx];
            open_one_sliced_source(path, reqs, reg, prefer_local, read_pv, skip_corrupted)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{
        encode_grib2_message, Grib2EncodeSpec, GridSpec, PackingSpec, DEFAULT_CCSDS_BLOCK_SIZE,
        DEFAULT_CCSDS_FLAGS, DEFAULT_CCSDS_RSI,
    };
    use gribx_registry::Registry;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_scan_catalog_files_parallel_basic_and_jump_info() {
        let dir = std::env::temp_dir().join(format!(
            "gribx_catalog_core_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let file_a = dir.join("a.grib2");
        let file_b = dir.join("b.grib2");

        let grid = GridSpec::RegularLl {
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
        };
        let vals: Vec<f64> = (0..12).map(|i| 270.0 + i as f64).collect();
        let spec_a = Grib2EncodeSpec {
            year: 2024,
            month: 7,
            day: 1,
            hour: 12,
            forecast_time: 6,
            parameter_category: 0,
            parameter_number: 0,
            type_of_first_fixed_surface: 100,
            scale_factor_of_first_fixed_surface: Some(0),
            scaled_value_of_first_fixed_surface: Some(50_000),
            grid: grid.clone(),
            ..Default::default()
        };
        let spec_b = Grib2EncodeSpec {
            year: 2024,
            month: 7,
            day: 2,
            hour: 0,
            forecast_time: 12,
            parameter_category: 2,
            parameter_number: 2,
            type_of_first_fixed_surface: 1,
            grid,
            ..Default::default()
        };

        let msg_a = encode_grib2_message(
            &vals,
            &spec_a,
            PackingSpec::Ccsds {
                bits_per_value: 16,
                decimal_scale_factor: 0,
                block_size: DEFAULT_CCSDS_BLOCK_SIZE,
                rsi: DEFAULT_CCSDS_RSI,
                flags: DEFAULT_CCSDS_FLAGS,
            },
        )
        .unwrap();
        let msg_b = encode_grib2_message(
            &vals,
            &spec_b,
            PackingSpec::Simple {
                bits_per_value: 16,
                decimal_scale_factor: 0,
            },
        )
        .unwrap();
        fs::write(&file_a, &msg_a).unwrap();
        fs::write(&file_b, &msg_b).unwrap();

        let reg = Registry::global();
        let scans = scan_catalog_files_parallel(
            &[file_a.clone(), file_b.clone()],
            reg,
            CatalogScanOptions {
                include_jump_info: true,
                prefer_local_concepts: false,
                skip_corrupted: false,
            },
        );
        assert_eq!(scans.len(), 2);

        let sa = scans[0].as_ref().unwrap();
        assert_eq!(sa.entries.len(), 1);
        assert_eq!(sa.entries[0].short_name, "t");
        assert_eq!(sa.entries[0].level, 500.0);
        assert_eq!(sa.entries[0].bottom_level, 500.0);
        assert!(!sa.entries[0].pv_present);
        assert_eq!(sa.entries[0].data_date, 20240701);
        assert_eq!(sa.entries[0].step_num, Some(6.0));
        assert!(sa.entries[0].jump_info_json.is_some());

        let sb = scans[1].as_ref().unwrap();
        assert_eq!(sb.entries.len(), 1);
        assert_eq!(sb.entries[0].short_name, "u");
        assert_eq!(sb.entries[0].type_of_level, "surface");
        assert_eq!(sb.entries[0].data_date, 20240702);
        assert!(sb.entries[0].jump_info_json.is_none());

        let spans = read_file_byte_spans(&file_a, &[(0, msg_a.len())]).unwrap();
        assert_eq!(spans[0], msg_a);

        // Exercise open_catalog_sources_parallel on the same files
        let reqs: Vec<FileSliceRequest> = vec![
            (
                file_a.clone(),
                vec![(sa.entries[0].msg_offset, sa.entries[0].msg_len, 0)],
            ),
            (
                file_b.clone(),
                vec![(sb.entries[0].msg_offset, sb.entries[0].msg_len, 0)],
            ),
        ];
        let opened = open_catalog_sources_parallel(&reqs, reg, false, false, false).unwrap();
        assert_eq!(opened.len(), 2);
        assert_eq!(opened[0].metas.len(), 1);
        assert_eq!(opened[0].metas[0].resolved.short_name, "t");
        assert_eq!(opened[0].mapped_indices, vec![0]);
        assert_eq!(opened[1].metas[0].resolved.short_name, "u");

        let resolved_files = crate::header::open_and_resolve_files_parallel(
            &[file_a, file_b],
            reg,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(resolved_files.len(), 2);
        assert_eq!(resolved_files[0].1[0].resolved.short_name, "t");
        assert_eq!(resolved_files[1].1[0].resolved.short_name, "u");

        let mut events = Vec::new();
        let mut cb = |ev: crate::progress::WriteProgress| {
            events.push(ev);
            Ok(())
        };
        let scans_prog = scan_catalog_files_parallel_with_progress(
            &[dir.join("a.grib2"), dir.join("b.grib2")],
            reg,
            CatalogScanOptions::default(),
            Some(crate::filter::ProgressTarget::Callback(&mut cb)),
        )
        .unwrap();
        assert_eq!(scans_prog.len(), 2);
        assert!(events.len() >= 2);
        let last = events.last().unwrap();
        assert!(last.done);
        assert_eq!(last.messages_done, 2);

        crate::test_support::remove_dir_recursive(&dir);
    }
}
