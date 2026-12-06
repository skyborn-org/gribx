//! PyO3 bindings for opt-in persistent directory catalogs (`scan_catalog_files`,
//! `open_catalog_sources`, `decode_catalog_ranges`).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use rayon::prelude::*;

use gribx_core::catalog::{
    read_file_byte_spans, scan_catalog_files_parallel, CatalogFileScan, CatalogScanOptions,
};
use gribx_core::{
    jump_decode_from_source, DecodeOptions, GribFile, HeaderError, JumpInfo, OutputSlice,
    SharedBytes, SubmessageMeta,
};
use gribx_registry::Registry;

use super::{
    decode_err_to_py, extract_ranges, load_registry_with_opt_overlay, make_jump_plan_slots,
    GribIndex, PyJumpStats, SendMutPtr,
};

struct OwnedChunkBytes(Vec<u8>);

impl SharedBytes for OwnedChunkBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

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
        let ji_py = match row.jump_info_json {
            Some(ref s) => PyString::new(py, s).into_any(),
            None => none_obj.clone(),
        };

        let items: [Bound<'py, PyAny>; 33] = [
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
#[pyo3(signature = (paths, include_jump_info=false, prefer_local=false, skip_corrupted=false, definitions_path=None))]
fn scan_catalog_files<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    include_jump_info: bool,
    prefer_local: bool,
    skip_corrupted: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    if paths.is_empty() {
        return Ok(PyList::empty(py));
    }
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let opts = CatalogScanOptions {
        include_jump_info,
        prefer_local_concepts: prefer_local,
        skip_corrupted,
    };

    let scans = py.detach(move || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        scan_catalog_files_parallel(&paths, reg, opts)
    });

    let out = PyList::empty(py);
    let mut interner = StrInterner::new(py);
    for res in scans {
        let scan = res.map_err(|e| PyIOError::new_err(e.to_string()))?;
        out.append(scan_to_py_batch(py, scan, &mut interner)?)?;
    }
    Ok(out)
}

type FileSliceRequest = (PathBuf, Vec<(u64, u64, u32)>);

fn open_one_sliced_source(
    path: &Path,
    requests: &[(u64, u64, u32)],
    reg: &Registry,
    prefer_local: bool,
    read_pv: bool,
    skip_corrupted: bool,
) -> Result<(GribIndex, Vec<usize>), HeaderError> {
    let (gf, loc_to_file_idx) = if gribx_core::archive::is_container_path(path) {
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
            if !span_seen.contains_key(&key) {
                span_seen.insert(key, unique_spans.len());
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
            // Swap-remove not safe for index shifts; clone the matched SubmessageMeta.
            kept_metas.push(all_metas[file_idx].clone());
            next
        };
        mapped_indices.push(local_idx);
    }
    all_metas.clear();

    let jump_plans = make_jump_plan_slots(kept_metas.len());
    let idx = GribIndex {
        file: Arc::new(gf),
        metas: Arc::new(kept_metas),
        orig_indices: Some(Arc::from(kept_file_indices)),
        jump_plans,
    };
    Ok((idx, mapped_indices))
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
    let results = py
        .detach(move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            file_requests
                .par_iter()
                .map(|(path, reqs)| {
                    open_one_sliced_source(path, reqs, reg, prefer_local, read_pv, skip_corrupted)
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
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

trait OutputElement: numpy::Element {
    fn wrap_slice(slice: &mut [Self]) -> OutputSlice<'_>;
}

impl OutputElement for f32 {
    #[inline]
    fn wrap_slice(slice: &mut [Self]) -> OutputSlice<'_> {
        OutputSlice::F32(slice)
    }
}

impl OutputElement for f64 {
    #[inline]
    fn wrap_slice(slice: &mut [Self]) -> OutputSlice<'_> {
        OutputSlice::F64(slice)
    }
}

fn decode_typed_ranges<'py, T: OutputElement>(
    py: Python<'py>,
    total_pts: usize,
    source: CatalogRangeSource,
    msg_offset: u64,
    sub_index: u32,
    opts: DecodeOptions,
    parsed_ji: Option<JumpInfo>,
    range_specs: Vec<gribx_core::RangeSpec>,
) -> PyResult<(Bound<'py, PyAny>, PyJumpStats)> {
    if total_pts == 0 {
        let arr = PyArray1::<T>::zeros(py, 0, false).into_any();
        return Ok((arr, empty_jump_stats()));
    }
    let arr = unsafe { PyArray1::<T>::new(py, total_pts, false) };
    let ptr = SendMutPtr(arr.data());
    let stats = py
        .detach(move || {
            let _ = &ptr;
            let out_slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, total_pts) };
            let mut os = T::wrap_slice(out_slice);
            source.decode(
                msg_offset,
                sub_index,
                opts,
                parsed_ji.as_ref(),
                &range_specs,
                &mut os,
            )
        })
        .map_err(|e| decode_err_to_py(py, e))?;
    Ok((arr.into_any(), PyJumpStats::from(stats)))
}

/// Directly partial-decode flat grid ranges from `path` at `(msg_offset, sub_index)` using
/// positioned `File` reads (or transparent archive container extraction) and an optional
/// persisted [`JumpInfo`] JSON string.
#[pyfunction]
#[pyo3(signature = (path, msg_offset, sub_index, ranges, jump_info_json=None, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
#[allow(clippy::too_many_arguments)]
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

    match dtype {
        "float32" | "f32" => decode_typed_ranges::<f32>(
            py,
            total_pts,
            source,
            msg_offset,
            sub_index,
            opts,
            parsed_ji,
            range_specs,
        ),
        "float64" | "f64" => decode_typed_ranges::<f64>(
            py,
            total_pts,
            source,
            msg_offset,
            sub_index,
            opts,
            parsed_ji,
            range_specs,
        ),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype '{other}', expected 'float32' or 'float64'"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scan_catalog_files, m)?)?;
    m.add_function(wrap_pyfunction!(open_catalog_sources, m)?)?;
    m.add_function(wrap_pyfunction!(decode_catalog_ranges, m)?)?;
    Ok(())
}
