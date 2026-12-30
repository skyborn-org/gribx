//! PyO3 bindings for opt-in persistent directory catalogs (`scan_catalog_files`,
//! `open_catalog_sources`, `decode_catalog_ranges`).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;

use gribx_core::catalog::{
    open_catalog_sources_parallel, scan_catalog_files_parallel_with_progress, CatalogFileScan,
    CatalogScanOptions, FileSliceRequest,
};
use gribx_core::{jump_decode_from_source, DecodeOptions, GribFile, JumpInfo, OutputSlice};
use gribx_registry::Registry;

use super::{
    decode_err_to_py, extract_ranges, load_registry_with_opt_overlay, parse_progress_arg,
    path_target_name, run_detached_with_progress, GribIndex, PyJumpStats,
};
use crate::ffi::{alloc_empty_array1, detach_scoped, fill_array1_serial, parse_compact_dtype};

struct StrInterner<'py> {
    py: Python<'py>,
    map: HashMap<String, Bound<'py, PyString>>,
}

impl<'py> StrInterner<'py> {
    fn new(py: Python<'py>) -> Self {
        Self {
            py,
            map: HashMap::with_capacity(256),
        }
    }

    #[inline]
    fn intern(&mut self, s: &str) -> Bound<'py, PyAny> {
        if let Some(cached) = self.map.get(s) {
            return cached.clone().into_any();
        }
        let py_str = PyString::new(self.py, s);
        if self.map.len() < 4096 {
            self.map.insert(s.to_string(), py_str.clone());
        }
        py_str.into_any()
    }
}

#[inline]
fn opt_to_py<'py, T>(py: Python<'py>, val: Option<T>) -> PyResult<Bound<'py, PyAny>>
where
    T: IntoPyObject<'py>,
{
    match val {
        Some(v) => v.into_bound_py_any(py),
        None => Ok(py.None().into_bound(py)),
    }
}

fn scan_to_py_batch<'py>(
    py: Python<'py>,
    scan: CatalogFileScan,
    interner: &mut StrInterner<'py>,
) -> PyResult<Bound<'py, PyTuple>> {
    let rows = PyList::empty(py);
    let none_obj = py.None().into_bound(py);

    for row in scan.entries {
        let ni_py = opt_to_py(py, row.ni)?;
        let nj_py = opt_to_py(py, row.nj)?;
        let number_py = opt_to_py(py, row.number)?;
        let total_number_py = opt_to_py(py, row.total_number)?;
        let step_num_py = opt_to_py(py, row.step_num)?;
        let uuid_hgrid_py = opt_to_py(py, row.uuid_of_hgrid.as_deref())?;
        let grid_used_py = opt_to_py(py, row.number_of_grid_used)?;
        let grid_ref_py = opt_to_py(py, row.number_of_grid_in_reference)?;
        let nlev_py = opt_to_py(py, row.nlev)?;
        let uuid_vgrid_py = opt_to_py(py, row.uuid_of_vgrid.as_deref())?;
        let ji_py = match row.jump_info_json {
            Some(ref s) => PyString::new(py, s).into_any(),
            None => none_obj.clone(),
        };

        let items: [Bound<'py, PyAny>; 40] = [
            row.msg_index.into_pyobject(py)?.into_any(),
            row.sub_index.into_pyobject(py)?.into_any(),
            row.msg_offset.into_pyobject(py)?.into_any(),
            row.msg_len.into_pyobject(py)?.into_any(),
            row.edition.into_pyobject(py)?.into_any(),
            interner.intern(&row.centre),
            row.param_id.into_pyobject(py)?.into_any(),
            interner.intern(&row.short_name),
            interner.intern(&row.name),
            interner.intern(&row.units),
            interner.intern(&row.cf_var_name),
            row.data_date.into_pyobject(py)?.into_any(),
            row.data_time.into_pyobject(py)?.into_any(),
            row.validity_date.into_pyobject(py)?.into_any(),
            row.validity_time.into_pyobject(py)?.into_any(),
            interner.intern(&row.step_type),
            row.step_units.into_pyobject(py)?.into_any(),
            interner.intern(&row.start_step),
            interner.intern(&row.end_step),
            step_num_py,
            interner.intern(&row.type_of_level),
            row.level.into_pyobject(py)?.into_any(),
            row.bottom_level.into_pyobject(py)?.into_any(),
            interner.intern(&row.data_type),
            interner.intern(&row.grid_type),
            interner.intern(&row.md5_grid_section),
            interner.intern(&row.packing_type),
            row.bits_per_value.into_pyobject(py)?.into_any(),
            row.number_of_points.into_pyobject(py)?.into_any(),
            ni_py,
            nj_py,
            number_py,
            total_number_py,
            uuid_hgrid_py,
            grid_used_py,
            grid_ref_py,
            i64::from(row.pv_present).into_pyobject(py)?.into_any(),
            nlev_py,
            uuid_vgrid_py,
            ji_py,
        ];
        rows.append(PyTuple::new(py, items)?)?;
    }

    let skipped_py = PyTuple::new(py, scan.skipped_offsets.iter().copied())?;
    PyTuple::new(
        py,
        [
            PyString::new(py, &scan.path.to_string_lossy()).into_any(),
            scan.mtime_ns.into_pyobject(py)?.into_any(),
            scan.file_size.into_pyobject(py)?.into_any(),
            skipped_py.into_any(),
            rows.into_any(),
        ],
    )
}

/// Scan multiple GRIB files in parallel via Rayon and return compact row tuples
/// directly consumable by ``sqlite3.executemany`` (zero per-message dicts).
#[pyfunction]
#[pyo3(signature = (paths, include_jump_info=false, prefer_local=false, skip_corrupted=false, definitions_path=None, progress=None))]
fn scan_catalog_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    include_jump_info: bool,
    prefer_local: bool,
    skip_corrupted: bool,
    definitions_path: Option<Vec<String>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let progress_arg = parse_progress_arg(progress)?;
    if paths.is_empty() && matches!(progress_arg, super::PyProgressArg::None) {
        return Ok(PyList::empty(py));
    }
    let target_name = if paths.len() == 1 {
        paths.first().and_then(|p| path_target_name(p))
    } else {
        None
    };
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let opts = CatalogScanOptions {
        include_jump_info,
        prefer_local_concepts: prefer_local,
        skip_corrupted,
    };

    let scans =
        run_detached_with_progress(py, &progress_arg, "INDEX", target_name, move |target| {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            scan_catalog_files_parallel_with_progress(&paths, reg, opts, target)
        })?;

    let out = PyList::empty(py);
    let mut interner = StrInterner::new(py);
    for res in scans {
        let scan = res.map_err(|e| PyIOError::new_err(e.to_string()))?;
        out.append(scan_to_py_batch(py, scan, &mut interner)?)?;
    }
    Ok(out)
}

/// Open only matched `(msg_offset, msg_len, sub_index)` byte spans across matched files in
/// parallel using positioned `pread` (never touching unrelated files or unrelated messages).
#[pyfunction]
#[pyo3(signature = (file_requests, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false))]
fn open_catalog_sources(
    py: Python<'_>,
    file_requests: Vec<FileSliceRequest>,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
    read_pv: bool,
    skip_corrupted: bool,
) -> PyResult<Vec<(GribIndex, Vec<usize>)>> {
    if file_requests.is_empty() {
        return Ok(Vec::new());
    }
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg_for_index = overlay_reg.clone();
    let sources = detach_scoped(py, move || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        open_catalog_sources_parallel(&file_requests, reg, prefer_local, read_pv, skip_corrupted)
    })
    .map_err(|e| PyIOError::new_err(e.to_string()))?;

    let results = sources
        .into_iter()
        .map(|src| {
            let idx = GribIndex::new(
                Arc::new(src.file),
                Arc::new(src.metas),
                Some(Arc::from(src.orig_indices)),
                prefer_local,
                reg_for_index.clone(),
            );
            (idx, src.mapped_indices)
        })
        .collect();
    Ok(results)
}

enum CatalogRangeSource {
    File(File),
    Container {
        gf: GribFile,
        target_idx: usize,
        local_offset: u64,
    },
}

impl CatalogRangeSource {
    fn open(path: &Path, msg_offset: u64, sub_index: u32) -> PyResult<Self> {
        if gribx_core::archive::is_container_path(path) {
            let gf = GribFile::open_with_options(path, false)
                .map_err(|e| PyIOError::new_err(e.to_string()))?;
            let target_idx = gf
                .submessages()
                .iter()
                .enumerate()
                .find(|(i, sub)| {
                    gf.logical_msg_offset(*i) as u64 == msg_offset && sub.sub_index == sub_index
                })
                .map(|(i, _)| i)
                .ok_or_else(|| {
                    PyIOError::new_err(format!(
                        "catalog entry (offset={msg_offset}, sub_index={sub_index}) not found in '{}'; catalog may be stale",
                        path.display()
                    ))
                })?;
            let local_offset = gf.submessages()[target_idx].msg_offset as u64;
            return Ok(Self::Container {
                gf,
                target_idx,
                local_offset,
            });
        }
        let file = File::open(path)
            .map_err(|e| PyIOError::new_err(format!("failed to open '{}': {e}", path.display())))?;
        Ok(Self::File(file))
    }

    fn decode(
        &self,
        msg_offset: u64,
        sub_index: u32,
        opts: DecodeOptions,
        parsed_ji: Option<&JumpInfo>,
        range_specs: &[gribx_core::RangeSpec],
        out: &mut OutputSlice<'_>,
    ) -> Result<gribx_core::JumpStats, gribx_core::DecodeError> {
        match self {
            Self::File(file) => jump_decode_from_source(
                file,
                msg_offset,
                sub_index,
                opts,
                parsed_ji,
                range_specs,
                out,
            ),
            Self::Container {
                gf,
                target_idx,
                local_offset,
            } => jump_decode_from_source(
                gf.submessage_bytes(*target_idx),
                *local_offset,
                sub_index,
                opts,
                parsed_ji,
                range_specs,
                out,
            ),
        }
    }
}

fn empty_jump_stats() -> PyJumpStats {
    PyJumpStats {
        bytes_read: 0,
        message_bytes: 0,
        ranges_before: 0,
        ranges_after: 0,
        strategy: "empty".to_string(),
    }
}

/// Directly partial-decode flat grid ranges from `path` at `(msg_offset, sub_index)` using
/// positioned `File` reads (or transparent archive container extraction) and an optional
/// persisted [`JumpInfo`] JSON string.
#[pyfunction]
#[pyo3(signature = (path, msg_offset, sub_index, ranges, jump_info_json=None, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python decode_catalog_ranges keyword signature"
)]
fn decode_catalog_ranges<'py>(
    py: Python<'py>,
    path: PathBuf,
    msg_offset: u64,
    sub_index: u32,
    ranges: &Bound<'py, PyAny>,
    jump_info_json: Option<&str>,
    dtype: &str,
    missing_value: f64,
    apply_alternative_row_scan: bool,
) -> PyResult<(Bound<'py, PyAny>, PyJumpStats)> {
    let c_dtype = parse_compact_dtype(dtype)?;
    let range_specs = extract_ranges(ranges)?;
    let total_pts = range_specs
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.len))
        .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
    let parsed_ji = jump_info_json
        .map(JumpInfo::from_json)
        .transpose()
        .map_err(|e| decode_err_to_py(py, e))?;
    let opts = DecodeOptions {
        missing_value,
        apply_alternative_row_scan,
    };
    let source = CatalogRangeSource::open(&path, msg_offset, sub_index)?;

    if total_pts == 0 {
        return Ok((alloc_empty_array1(py, c_dtype), empty_jump_stats()));
    }
    let (arr, stats) = fill_array1_serial(
        py,
        total_pts,
        c_dtype,
        move |os| {
            source.decode(
                msg_offset,
                sub_index,
                opts,
                parsed_ji.as_ref(),
                &range_specs,
                os,
            )
        },
        decode_err_to_py,
    )?;
    Ok((arr, PyJumpStats::from(stats)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_catalog_files, m)?)?;
    m.add_function(wrap_pyfunction!(open_catalog_sources, m)?)?;
    m.add_function(wrap_pyfunction!(decode_catalog_ranges, m)?)?;
    Ok(())
}
