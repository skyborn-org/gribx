//! Rayon parallel multi-file GRIB1/GRIB2 metadata + optional [`JumpInfo`] scanner
//! for opt-in persistent directory catalogs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rayon::prelude::*;

use gribx_registry::{Registry, StepValue};

use crate::decode::JumpInfo;
use crate::error::{DecodeError, HeaderError};
use crate::header::GribFile;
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
    let fs_meta = fs::metadata(path).map_err(|source| HeaderError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let file_size = fs_meta.len();
    let mtime_ns = fs_meta.modified().map(system_time_to_ns).unwrap_or(0);

    let gf = GribFile::open_with_options(path, opts.skip_corrupted)?;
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
                    return Err(HeaderError::Io {
                        path: path.display().to_string(),
                        source: std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            err.to_string(),
                        ),
                    });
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
            jump_info_json,
        });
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
    crate::planner::run_with_thread_cap(cap, || {
        paths
            .par_iter()
            .map(|path| scan_catalog_file(path, reg, opts))
            .collect()
    })
}

/// Read only the requested `(offset, len)` byte spans from `path` via positioned `pread`/`seek_read`.
pub fn read_file_byte_spans(
    path: &Path,
    spans: &[(u64, usize)],
) -> Result<Vec<Vec<u8>>, DecodeError> {
    let file = fs::File::open(path).map_err(|source| DecodeError::Io { offset: 0, source })?;
    file.read_ranges(spans)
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

        let _ = fs::remove_dir_all(&dir);
    }
}
