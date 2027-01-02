//! PyO3 extension module (`gribx._gribx_rs`) exposing single-source versioning,
//! compiled `ecCodes 2.51.0` registry info, lock-free `Mmap` `GribIndex`, and
//! zero-copy direct-into-NumPy Rayon decoders.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use numpy::{
    PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{PyIOError, PyIndexError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyBytesMethods, PyDict, PyInt, PyList, PyMapping, PyMemoryView, PyString,
    PyTuple,
};

mod arrow_ffi;
mod catalog;
mod dlpack;
mod ffi;
mod planner;
mod writer;

use arrow_ffi::{GribArrowArray, GribArrowStream, MetaColumnKind, StreamPlan};
use ffi::{
    alloc_empty_array1, alloc_empty_array2, detach_scoped, detach_serial, fill_array1_scoped,
    fill_array1_serial, fill_array2_scoped, fill_array2_with_scope, parse_compact_dtype,
};
use gribx_core::archive::{
    resolve_max_archive_bytes, DEFAULT_MAX_ARCHIVE_MEMBERS, DEFAULT_MAX_ZIP_CD_BYTES,
    DEFAULT_ZIP_INITIAL_TAIL_BYTES,
};
use gribx_core::decode::scanning::{grib1_bitmap, grib2_bitmap};
use gribx_core::encode::template::{
    encode_from_template_with_options_and_jump_info, inspect_template_hints,
    is_supported_template_override_key, TemplateOverrides, TemplatePacking,
};
use gribx_core::encode::{
    encode_grib1_from_template, encode_grib1_message_with_packing, Grib1Packing, Grib1StreamJob,
    Grib1TemplateOverrides, Grib1TemplatePacking, OutputCompression,
};
use gribx_core::filter::{
    compare_grib_files_with_progress, filter_grib_files_with_progress,
    repack_grib_files_with_progress, ProgressTarget,
};
use gribx_core::grids_ext::{
    grid_spec_enrichment, AzimuthRangeGrid, BiFourierGridInfo, CrossSectionGrid,
    EquatorialAzimuthalEquidistantGrid, ExtendedGridInfo, ExtendedGridSpec, GridSpecField,
    HovmollerGrid, IrregularLatLonGrid, RadarRadial, TimeSectionGrid, TriangularGrid,
    VarResLatLonGrid,
};
use gribx_core::header::{
    compute_grid_section_md5, exact_number_of_missing, format_step_range,
    grib2_type_of_processed_data_abbrev, is_usable_grid_md5_str,
};
use gribx_core::pdt_ext::SpecializedPdtInfo;
use gribx_core::progress::{ProgressMode, ProgressReporter, WriteProgress};
use gribx_core::remote_index::try_coalesce_byte_ranges;
use gribx_core::{
    build_grid_coordinates, build_jump_plan, build_virtual_dataset_references_json,
    build_virtual_dataset_references_json_with_jump_info, build_virtual_references_json,
    bundle_grib2_messages_slices, classify_grib2_type_of_level, coalesce_point_indices,
    decode_batch_f32_file, decode_batch_f32_files, decode_batch_f64_file, decode_batch_f64_files,
    decode_grib_ranges, decode_grib_ranges_arrow, decode_grib_ranges_compact,
    decode_grouped_ranges_f32, decode_grouped_ranges_f64, decode_ranges_batch, decode_submessage,
    decode_submessage_arrow, decode_submessage_compact,
    decode_submessage_sliced_payload_with_bitmap, encode_dual_surface_layer,
    encode_grib2_message_with_jump_info, encode_surface_level, eq_int_float,
    extract_submessage_grid, extract_submessage_meta, format_uuid_hex, gaussian_latitudes,
    grid_family_and_name, inspect_grib_headers, jump_decode_from_source,
    logical_to_physical_ranges, match_scalar_parts, nearest_point_index, nearest_points_with_stats,
    open_and_resolve_files_parallel, parse_mars_value, parse_remote_index, parse_uuid_hex,
    plan_bbox_ranges, plan_polygon_ranges, plan_submessage_byte_ranges,
    plan_submessage_byte_ranges_with_options, probe_file,
    probe_zip_central_directory_from_source_with_options, read_zip_entry_from_source,
    resolve_zip_entry_data_offset, scan_files_metadata_parallel_with_options,
    scan_headers_from_source, step_type_to_stat_proc, uuid_hex_eq, validate_grib_bytes,
    validate_grib_files_with_progress, validate_grid_hash, vertical_coordinate_system_and_units,
    AlbersGrid, ByteRangeSource, ByteSpan, CmpOp, CompactDecodeResult, CompactDtype, CompactValues,
    CompareConfig, DecodeError, DecodeOptions, EarthShape, EncodeError, EncodeJob, EnsembleSpec,
    ExtendedPdtSpec, FilterClause, FilterConfig, FilterError, FilterPredicate, FilterReport,
    FilterScalarValue, FilterValue, GenVertHeightCoords, GeoPolygon, Grib1EncodeSpec,
    Grib2EncodeSpec, Grib2LevelSurfaceKind, GribFile, GridCoordinates, GridInfo, GridSpec,
    InputValues, InspectOptions, JumpInfo, JumpInfoKind, JumpPlan, JumpStats,
    LambertAzimuthalEqualAreaGrid, LsmConstraint, NearestDecodeStats, NearestPoint, OutputSlice,
    PackingSpec, PolygonPlan, PositionedFileSource, ProjectionGrid, RangeSpec, RepackConfig,
    ScanningMode, SectionSpan, SharedBytes, SpaceViewGrid, StatisticalSpec, StretchedRotatedGrid,
    StretchedRotatedKind, SubmessageByteRange, SubmessageMeta, SubmessageRef,
    TransverseMercatorGrid, UnstructuredGrid, ValidateFileReport, VirtualChunkRef, VirtualVarSpec,
    WavelengthIntervalSpec, WhereClause, ZipCentralDirEntry, ZipProbeOptions,
    DEFAULT_CCSDS_BLOCK_SIZE, DEFAULT_CCSDS_FLAGS, DEFAULT_CCSDS_RSI,
};
use gribx_registry::time::{days_from_civil, step_unit_to_seconds};
use gribx_registry::{
    grib2_surfaces_to_type_of_level, resolve_grib1, resolve_grib2, Grib1Fields, Grib2Fields,
    Registry, ResolvedMetadata, StepValue,
};

create_exception!(
    gribx._gribx_rs,
    UnsupportedPackingError,
    PyNotImplementedError
);
create_exception!(gribx._gribx_rs, PrecisionLimitError, PyValueError);

fn compact_result_to_py<'py>(
    py: Python<'py>,
    res: CompactDecodeResult,
) -> (Bound<'py, PyAny>, Option<Bound<'py, PyArray1<u8>>>) {
    let vals = match res.values {
        CompactValues::F32(v) => PyArray1::from_vec(py, v).into_any(),
        CompactValues::F64(v) => PyArray1::from_vec(py, v).into_any(),
    };
    let bmp = res.validity_bitmap.map(|b| PyArray1::from_vec(py, b));
    (vals, bmp)
}

fn decode_err_to_py(py: Python<'_>, err: DecodeError) -> PyErr {
    let msg = err.to_string();
    match err {
        DecodeError::UnsupportedTemplate {
            edition,
            packing_type,
            template,
            msg_offset,
            msg_len,
            sub_index,
        } => {
            let enriched = format!(
                "Cannot decode this GRIB{edition} message with the built-in pure-Rust decoder because packing '{packing_type}' is not supported. \
                 Retry with fallback=\"eccodes\" (install optional support with `pip install gribx[eccodes]`). \
                 Details: {msg}"
            );
            let py_err = UnsupportedPackingError::new_err(enriched);
            let val = py_err.value(py);
            let _ = val.setattr("edition", edition);
            let _ = val.setattr("packing_type", packing_type);
            let _ = val.setattr("template", template);
            let _ = val.setattr("msg_offset", msg_offset);
            let _ = val.setattr("msg_len", msg_len);
            let _ = val.setattr("sub_index", sub_index);
            py_err
        }
        DecodeError::PrecisionLimitExceeded {
            bits_per_value,
            max_supported,
            msg_offset,
            msg_len,
            sub_index,
        } => {
            let enriched = format!(
                "Cannot decode this GRIB message with the built-in pure-Rust decoder because its bit depth (bitsPerValue={bits_per_value}) exceeds the supported precision limit ({max_supported}). \
                 Retry with fallback=\"eccodes\" (install optional support with `pip install gribx[eccodes]`). \
                 Details: {msg}"
            );
            let py_err = PrecisionLimitError::new_err(enriched);
            let val = py_err.value(py);
            let _ = val.setattr("bits_per_value", bits_per_value);
            let _ = val.setattr("max_supported", max_supported);
            let _ = val.setattr("msg_offset", msg_offset);
            let _ = val.setattr("msg_len", msg_len);
            let _ = val.setattr("sub_index", sub_index);
            py_err
        }
        DecodeError::Io { .. } => PyIOError::new_err(msg),
        _ => PyValueError::new_err(msg),
    }
}

#[pyclass(name = "JumpStats", from_py_object)]
#[derive(Debug, Clone)]
struct PyJumpStats {
    #[pyo3(get)]
    bytes_read: u64,
    #[pyo3(get)]
    message_bytes: u64,
    #[pyo3(get)]
    ranges_before: usize,
    #[pyo3(get)]
    ranges_after: usize,
    #[pyo3(get)]
    strategy: String,
}

impl From<JumpStats> for PyJumpStats {
    #[inline]
    fn from(s: JumpStats) -> Self {
        Self {
            bytes_read: s.bytes_read,
            message_bytes: s.message_bytes,
            ranges_before: s.ranges_before,
            ranges_after: s.ranges_after,
            strategy: s.strategy.to_string(),
        }
    }
}

#[pymethods]
impl PyJumpStats {
    #[new]
    #[pyo3(signature = (bytes_read, message_bytes, ranges_before, ranges_after, strategy))]
    fn new(
        bytes_read: u64,
        message_bytes: u64,
        ranges_before: usize,
        ranges_after: usize,
        strategy: String,
    ) -> Self {
        Self {
            bytes_read,
            message_bytes,
            ranges_before,
            ranges_after,
            strategy,
        }
    }

    #[getter]
    fn bytes_saved(&self) -> u64 {
        self.message_bytes.saturating_sub(self.bytes_read)
    }

    #[getter]
    fn savings_ratio(&self) -> f64 {
        if self.message_bytes == 0 {
            0.0
        } else {
            1.0 - (self.bytes_read as f64 / self.message_bytes as f64)
        }
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("bytes_read", self.bytes_read)?;
        d.set_item("message_bytes", self.message_bytes)?;
        d.set_item("ranges_before", self.ranges_before)?;
        d.set_item("ranges_after", self.ranges_after)?;
        d.set_item("strategy", &self.strategy)?;
        d.set_item("bytes_saved", self.bytes_saved())?;
        d.set_item("savings_ratio", self.savings_ratio())?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "JumpStats(bytes_read={}, message_bytes={}, ranges_before={}, ranges_after={}, strategy={:?})",
            self.bytes_read, self.message_bytes, self.ranges_before, self.ranges_after, self.strategy
        )
    }
}

#[pyclass(name = "JumpInfo", from_py_object)]
#[derive(Debug, Clone)]
struct PyJumpInfo {
    inner: JumpInfo,
}

#[pymethods]
impl PyJumpInfo {
    #[getter]
    fn msg_index(&self) -> usize {
        self.inner.msg_index
    }

    #[getter]
    fn msg_offset(&self) -> u64 {
        self.inner.msg_offset
    }

    #[getter]
    fn msg_len(&self) -> u64 {
        self.inner.msg_len
    }

    #[getter]
    fn packing(&self) -> &str {
        &self.inner.packing
    }

    #[getter]
    fn sec6_offset(&self) -> Option<u64> {
        self.inner.sec6_offset
    }

    #[getter]
    fn sec6_len(&self) -> Option<u64> {
        self.inner.sec6_len
    }

    #[getter]
    fn sec7_payload_offset(&self) -> u64 {
        self.inner.sec7_payload_offset
    }

    #[getter]
    fn sec7_payload_len(&self) -> u64 {
        self.inner.sec7_payload_len
    }

    #[getter]
    fn n_vals(&self) -> usize {
        self.inner.n_vals()
    }

    #[getter]
    fn rsi_bit_offsets(&self) -> Option<Vec<Option<u64>>> {
        match &self.inner.kind {
            JumpInfoKind::Ccsds {
                rsi_bit_offsets, ..
            } => Some(
                rsi_bit_offsets
                    .iter()
                    .map(|&v| (v != u64::MAX).then_some(v))
                    .collect(),
            ),
            JumpInfoKind::Complex { .. } => None,
        }
    }

    #[getter]
    fn group_starts(&self) -> Option<Vec<usize>> {
        match &self.inner.kind {
            JumpInfoKind::Complex { group_starts, .. } => Some(group_starts.clone()),
            JumpInfoKind::Ccsds { .. } => None,
        }
    }

    #[getter]
    fn group_bit_offsets(&self) -> Option<Vec<u64>> {
        match &self.inner.kind {
            JumpInfoKind::Complex {
                group_bit_offsets, ..
            } => Some(group_bit_offsets.clone()),
            JumpInfoKind::Ccsds { .. } => None,
        }
    }

    fn to_json(&self) -> String {
        self.inner.to_json()
    }

    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        let inner = JumpInfo::from_json(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn sidecar_to_json(entries: &Bound<'_, PyAny>) -> PyResult<String> {
        let mut items = Vec::new();
        for item_res in entries.try_iter()? {
            let item = item_res?;
            items.push(extract_jump_info(&item)?);
        }
        Ok(JumpInfo::sidecar_to_json(&items))
    }

    #[staticmethod]
    fn sidecar_from_json(text: &str) -> PyResult<Vec<(Option<String>, Self)>> {
        let parsed =
            JumpInfo::sidecar_from_json(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(parsed
            .into_iter()
            .map(|(k, inner)| (k, Self { inner }))
            .collect())
    }

    fn save(&self, path: PathBuf) -> PyResult<()> {
        let json = self.inner.to_json();
        atomic_write_string(&path, &json)
    }

    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Vec<Self>> {
        let text = fs::read_to_string(&path).map_err(|e| PyIOError::new_err(e.to_string()))?;
        let parsed =
            JumpInfo::sidecar_from_json(&text).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(parsed
            .into_iter()
            .map(|(_, inner)| Self { inner })
            .collect())
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let json_mod = py.import("json")?;
        let loads = json_mod.getattr("loads")?;
        let obj = loads.call1((self.inner.to_json(),))?;
        Ok(obj.cast_into::<PyDict>()?)
    }

    fn __repr__(&self) -> String {
        format!(
            "JumpInfo(msg_index={}, packing={:?}, n_vals={}, sec7_payload_len={})",
            self.inner.msg_index,
            self.inner.packing,
            self.inner.n_vals(),
            self.inner.sec7_payload_len
        )
    }
}

fn atomic_write_string(path: &Path, content: &str) -> PyResult<()> {
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| PyIOError::new_err(e.to_string()))?;
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("jump_info");
    let pid = std::process::id();
    let (tmp_path, mut file) = loop {
        let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{fname}.tmp.{pid}.{seq}"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => break (candidate, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(PyIOError::new_err(e.to_string())),
        }
    };

    let write_res = (|| -> std::io::Result<()> {
        file.write_all(content.as_bytes())?;
        file.flush()?;
        drop(file);
        fs::rename(&tmp_path, path)
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(PyIOError::new_err(e.to_string()));
    }
    Ok(())
}

fn extract_jump_info(obj: &Bound<'_, PyAny>) -> PyResult<JumpInfo> {
    if let Ok(py_ji) = obj.extract::<PyRef<'_, PyJumpInfo>>() {
        return Ok(py_ji.inner.clone());
    }
    if let Ok(s) = obj.extract::<String>() {
        return JumpInfo::from_json(&s).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let json_mod = obj.py().import("json")?;
        let dumps = json_mod.getattr("dumps")?;
        let s: String = dumps.call1((d,))?.extract()?;
        return JumpInfo::from_json(&s).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    Err(PyValueError::new_err(
        "jump_info must be a JumpInfo instance, JSON string, or dict",
    ))
}

struct PyMetaCache<'a, 'py> {
    pl_cache: HashMap<&'a str, Bound<'py, PyList>>,
    pv_cache: HashMap<usize, Bound<'py, PyList>>,
    str_cache: HashMap<&'a str, Bound<'py, PyString>>,
    step_range_cache: HashMap<(i64, i64), Bound<'py, PyString>>,
    prev: Option<(&'a SubmessageMeta, Bound<'py, PyDict>)>,
}

impl<'a, 'py> PyMetaCache<'a, 'py> {
    fn new() -> Self {
        Self {
            pl_cache: HashMap::new(),
            pv_cache: HashMap::new(),
            str_cache: HashMap::new(),
            step_range_cache: HashMap::new(),
            prev: None,
        }
    }

    #[inline]
    fn cached_str(&mut self, py: Python<'py>, s: &'a str) -> &Bound<'py, PyString> {
        self.str_cache
            .entry(s)
            .or_insert_with(|| PyString::new(py, s))
    }

    #[inline]
    fn cached_int_step_range(
        &mut self,
        py: Python<'py>,
        start: i64,
        end: i64,
    ) -> &Bound<'py, PyString> {
        self.step_range_cache
            .entry((start, end))
            .or_insert_with(|| {
                use std::io::Write;
                let mut buf = [0u8; 48];
                let mut cur = std::io::Cursor::new(&mut buf[..]);
                if start == end {
                    let _ = write!(cur, "{start}");
                } else {
                    let _ = write!(cur, "{start}-{end}");
                }
                let len = cur.position() as usize;
                let s = std::str::from_utf8(&buf[..len]).unwrap_or("");
                PyString::new(py, s)
            })
    }

    fn cached_pl(
        &mut self,
        py: Python<'py>,
        md5_key: &'a str,
        pl: &[u32],
    ) -> PyResult<Bound<'py, PyList>> {
        if !is_usable_grid_md5_str(md5_key) {
            return PyList::new(py, pl.iter().copied());
        }
        if let Some(existing) = self.pl_cache.get(md5_key) {
            return Ok(existing.clone());
        }
        let created = PyList::new(py, pl.iter().copied())?;
        self.pl_cache.insert(md5_key, created.clone());
        Ok(created)
    }

    fn cached_pv(&mut self, py: Python<'py>, pv: &Arc<[f64]>) -> PyResult<Bound<'py, PyList>> {
        let ptr_key = Arc::as_ptr(pv) as *const f64 as usize;
        if let Some(existing) = self.pv_cache.get(&ptr_key) {
            return Ok(existing.clone());
        }
        let created = PyList::new(py, pv.iter().copied())?;
        self.pv_cache.insert(ptr_key, created.clone());
        Ok(created)
    }
}

#[inline]
fn set_str_item<'a, 'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    key: &Bound<'py, PyString>,
    val: &'a str,
    cache: &mut Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<()> {
    match cache {
        Some(c) => d.set_item(key, c.cached_str(py, val)),
        None => d.set_item(key, val),
    }
}

fn populate_resolved_dict<'a, 'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    m: &'a ResolvedMetadata,
    mut cache: Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<()> {
    d.set_item(intern!(py, "edition"), m.edition)?;
    set_str_item(d, py, intern!(py, "centre"), &m.centre, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "centreDescription"),
        &m.centre_description,
        &mut cache,
    )?;
    d.set_item(intern!(py, "subCentre"), m.sub_centre)?;
    d.set_item(intern!(py, "paramId"), m.param_id)?;
    set_str_item(d, py, intern!(py, "shortName"), &m.short_name, &mut cache)?;
    set_str_item(d, py, intern!(py, "name"), &m.name, &mut cache)?;
    set_str_item(d, py, intern!(py, "units"), &m.units, &mut cache)?;
    set_str_item(d, py, intern!(py, "cfName"), &m.cf_name, &mut cache)?;
    set_str_item(d, py, intern!(py, "cfVarName"), &m.cf_var_name, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "typeOfLevel"),
        &m.type_of_level,
        &mut cache,
    )?;
    d.set_item(intern!(py, "level"), m.level)?;
    d.set_item(intern!(py, "stepUnits"), m.step_units)?;
    set_str_item(d, py, intern!(py, "stepType"), &m.step_type, &mut cache)?;
    d.set_item(intern!(py, "dataDate"), m.data_date)?;
    d.set_item(intern!(py, "dataTime"), m.data_time)?;
    match &m.start_step {
        StepValue::Int(v) => d.set_item(intern!(py, "startStep"), *v)?,
        StepValue::Text(s) => d.set_item(intern!(py, "startStep"), s)?,
        StepValue::Unavailable => {
            d.set_item(intern!(py, "startStep"), intern!(py, "unavailable"))?
        }
    }
    match &m.end_step {
        StepValue::Int(v) => d.set_item(intern!(py, "endStep"), *v)?,
        StepValue::Text(s) => d.set_item(intern!(py, "endStep"), s)?,
        StepValue::Unavailable => d.set_item(intern!(py, "endStep"), intern!(py, "unavailable"))?,
    }
    d.set_item(intern!(py, "validityDate"), m.validity_date)?;
    d.set_item(intern!(py, "validityTime"), m.validity_time)?;
    set_str_item(d, py, intern!(py, "dataType"), &m.data_type, &mut cache)?;
    set_str_item(
        d,
        py,
        intern!(py, "gridDefinitionDescription"),
        &m.grid_definition_description,
        &mut cache,
    )?;
    d.set_item(intern!(py, "MTG2Switch"), m.mtg2_switch)?;
    set_str_item(
        d,
        py,
        intern!(py, "datasetForLocal"),
        &m.dataset_for_local,
        &mut cache,
    )?;
    if let Some(v) = m.discipline {
        d.set_item(intern!(py, "discipline"), v)?;
    }
    if let Some(v) = m.parameter_category {
        d.set_item(intern!(py, "parameterCategory"), v)?;
    }
    if let Some(v) = m.parameter_number {
        d.set_item(intern!(py, "parameterNumber"), v)?;
    }
    if let Some(v) = m.indicator_of_parameter {
        d.set_item(intern!(py, "indicatorOfParameter"), v)?;
    }
    if let Some(ref v) = m.unstructured_grid_type {
        set_str_item(d, py, intern!(py, "unstructuredGridType"), v, &mut cache)?;
    }
    if let Some(ref v) = m.unstructured_grid_subtype {
        set_str_item(d, py, intern!(py, "unstructuredGridSubtype"), v, &mut cache)?;
    }
    if let Some(ref v) = m.grid_name {
        set_str_item(d, py, intern!(py, "gridName"), v, &mut cache)?;
    }
    Ok(())
}

fn resolved_to_pydict<'py>(py: Python<'py>, m: &ResolvedMetadata) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    populate_resolved_dict(py, &d, m, None)?;
    Ok(d)
}

#[inline]
fn opt_arc_eq<T: PartialEq>(a: &Option<Arc<[T]>>, b: &Option<Arc<[T]>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y) || x.as_ref() == y.as_ref(),
        _ => false,
    }
}

#[inline]
fn opt_f64_bits_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => false,
    }
}

#[inline]
fn grid_eq_simple(a: &GridInfo, b: &GridInfo) -> bool {
    a.projection.is_none()
        && b.projection.is_none()
        && a.ext.is_none()
        && b.ext.is_none()
        && a.grid_type == b.grid_type
        && a.number_of_points == b.number_of_points
        && a.nv == b.nv
        && a.uv_relative_to_grid == b.uv_relative_to_grid
        && a.i_scans_negatively == b.i_scans_negatively
        && a.j_scans_positively == b.j_scans_positively
        && a.j_points_are_consecutive == b.j_points_are_consecutive
        && a.alternative_row_scanning == b.alternative_row_scanning
        && a.ni == b.ni
        && a.nj == b.nj
        && a.n == b.n
        && a.ordering_convention == b.ordering_convention
        && a.grid_point_position == b.grid_point_position
        && opt_arc_eq(&a.pl, &b.pl)
        && a.j_param == b.j_param
        && a.k_param == b.k_param
        && a.m_param == b.m_param
        && opt_f64_bits_eq(a.lat_first, b.lat_first)
        && opt_f64_bits_eq(a.lat_last, b.lat_last)
        && opt_f64_bits_eq(a.lon_first, b.lon_first)
        && opt_f64_bits_eq(a.lon_last, b.lon_last)
        && opt_f64_bits_eq(a.di, b.di)
        && opt_f64_bits_eq(a.dj, b.dj)
        && opt_f64_bits_eq(a.angle_of_rotation, b.angle_of_rotation)
        && opt_f64_bits_eq(a.lat_south_pole, b.lat_south_pole)
        && opt_f64_bits_eq(a.lon_south_pole, b.lon_south_pole)
        && opt_f64_bits_eq(a.lad, b.lad)
        && opt_f64_bits_eq(a.lov, b.lov)
        && opt_f64_bits_eq(a.latin1, b.latin1)
        && opt_f64_bits_eq(a.latin2, b.latin2)
        && opt_f64_bits_eq(a.dx_metres, b.dx_metres)
        && opt_f64_bits_eq(a.dy_metres, b.dy_metres)
        && opt_f64_bits_eq(a.orientation_of_grid, b.orientation_of_grid)
        && a.projection_centre_flag == b.projection_centre_flag
}

#[inline]
fn set_step_value_item<'a, 'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    key: &Bound<'py, PyString>,
    val: &'a StepValue,
) -> PyResult<()> {
    match val {
        StepValue::Int(v) => d.set_item(key, *v),
        StepValue::Text(s) => d.set_item(key, s),
        StepValue::Unavailable => d.set_item(key, intern!(py, "unavailable")),
    }
}

#[inline]
fn set_step_range_item<'a, 'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    start: &'a StepValue,
    end: &'a StepValue,
    cache: &mut Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<()> {
    let key = intern!(py, "stepRange");
    match (start, end) {
        (StepValue::Int(0), StepValue::Int(0)) => d.set_item(key, intern!(py, "0")),
        (StepValue::Int(s), StepValue::Int(e)) => match cache.as_deref_mut() {
            Some(c) => {
                let sr = c.cached_int_step_range(py, *s, *e);
                d.set_item(key, sr)
            }
            None => {
                let mut buf = [0u8; 48];
                let mut cur = std::io::Cursor::new(&mut buf[..]);
                if s == e {
                    let _ = write!(cur, "{s}");
                } else {
                    let _ = write!(cur, "{s}-{e}");
                }
                let len = cur.position() as usize;
                let text = std::str::from_utf8(&buf[..len]).unwrap_or("");
                d.set_item(key, text)
            }
        },
        (StepValue::Text(s), StepValue::Text(e)) if s == e => set_str_item(d, py, key, s, cache),
        (StepValue::Unavailable, StepValue::Unavailable) => {
            d.set_item(key, intern!(py, "unavailable"))
        }
        (s, e) => {
            let sr = format_step_range(s, e);
            d.set_item(key, sr)
        }
    }
}

#[inline]
fn sync_opt_val<T>(
    d: &Bound<'_, PyDict>,
    key: &Bound<'_, PyString>,
    cur: Option<T>,
    prev: Option<T>,
) -> PyResult<()>
where
    T: PartialEq + for<'py> IntoPyObject<'py>,
{
    if cur != prev {
        match cur {
            Some(v) => d.set_item(key, v)?,
            None => {
                let _ = d.del_item(key);
            }
        }
    }
    Ok(())
}

#[inline]
fn sync_opt_f64(
    d: &Bound<'_, PyDict>,
    key: &Bound<'_, PyString>,
    cur: Option<f64>,
    prev: Option<f64>,
) -> PyResult<()> {
    if !opt_f64_bits_eq(cur, prev) {
        match cur {
            Some(v) => d.set_item(key, v)?,
            None => {
                let _ = d.del_item(key);
            }
        }
    }
    Ok(())
}

fn diff_submessage_meta_dict<'a, 'py>(
    py: Python<'py>,
    meta: &'a SubmessageMeta,
    prev: &'a SubmessageMeta,
    prev_dict: &Bound<'py, PyDict>,
    mut cache: Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = prev_dict.copy()?;
    let m = &meta.resolved;
    let pm = &prev.resolved;

    if m.edition != pm.edition {
        let ed = m.edition;
        d.set_item(intern!(py, "edition"), ed)?;
        d.set_item(intern!(py, "editionNumber"), ed)?;
    }
    if m.centre != pm.centre {
        set_str_item(&d, py, intern!(py, "centre"), &m.centre, &mut cache)?;
    }
    if m.centre_description != pm.centre_description {
        set_str_item(
            &d,
            py,
            intern!(py, "centreDescription"),
            &m.centre_description,
            &mut cache,
        )?;
    }
    if m.sub_centre != pm.sub_centre {
        d.set_item(intern!(py, "subCentre"), m.sub_centre)?;
    }
    if m.param_id != pm.param_id {
        d.set_item(intern!(py, "paramId"), m.param_id)?;
    }
    if m.short_name != pm.short_name {
        set_str_item(&d, py, intern!(py, "shortName"), &m.short_name, &mut cache)?;
    }
    if m.name != pm.name {
        set_str_item(&d, py, intern!(py, "name"), &m.name, &mut cache)?;
    }
    if m.units != pm.units {
        set_str_item(&d, py, intern!(py, "units"), &m.units, &mut cache)?;
    }
    if m.cf_name != pm.cf_name {
        set_str_item(&d, py, intern!(py, "cfName"), &m.cf_name, &mut cache)?;
    }
    if m.cf_var_name != pm.cf_var_name {
        set_str_item(&d, py, intern!(py, "cfVarName"), &m.cf_var_name, &mut cache)?;
    }
    if m.type_of_level != pm.type_of_level {
        set_str_item(
            &d,
            py,
            intern!(py, "typeOfLevel"),
            &m.type_of_level,
            &mut cache,
        )?;
    }
    if m.level.to_bits() != pm.level.to_bits() {
        d.set_item(intern!(py, "level"), m.level)?;
    }
    if meta.top_level.to_bits() != prev.top_level.to_bits() {
        d.set_item(intern!(py, "topLevel"), meta.top_level)?;
    }
    if meta.bottom_level.to_bits() != prev.bottom_level.to_bits() {
        d.set_item(intern!(py, "bottomLevel"), meta.bottom_level)?;
    }
    if m.step_units != pm.step_units {
        d.set_item(intern!(py, "stepUnits"), m.step_units)?;
    }
    if m.step_type != pm.step_type {
        set_str_item(&d, py, intern!(py, "stepType"), &m.step_type, &mut cache)?;
    }
    if m.data_date != pm.data_date {
        d.set_item(intern!(py, "dataDate"), m.data_date)?;
    }
    if m.data_time != pm.data_time {
        d.set_item(intern!(py, "dataTime"), m.data_time)?;
    }
    let start_changed = m.start_step != pm.start_step;
    let end_changed = m.end_step != pm.end_step;
    if start_changed {
        set_step_value_item(&d, py, intern!(py, "startStep"), &m.start_step)?;
    }
    if end_changed {
        set_step_value_item(&d, py, intern!(py, "endStep"), &m.end_step)?;
    }
    if start_changed || end_changed {
        set_step_range_item(&d, py, &m.start_step, &m.end_step, &mut cache)?;
    }
    if m.validity_date != pm.validity_date {
        d.set_item(intern!(py, "validityDate"), m.validity_date)?;
    }
    if m.validity_time != pm.validity_time {
        d.set_item(intern!(py, "validityTime"), m.validity_time)?;
    }
    if m.data_type != pm.data_type {
        set_str_item(&d, py, intern!(py, "dataType"), &m.data_type, &mut cache)?;
    }
    if m.grid_definition_description != pm.grid_definition_description {
        set_str_item(
            &d,
            py,
            intern!(py, "gridDefinitionDescription"),
            &m.grid_definition_description,
            &mut cache,
        )?;
    }
    if m.mtg2_switch != pm.mtg2_switch {
        d.set_item(intern!(py, "MTG2Switch"), m.mtg2_switch)?;
    }
    if m.dataset_for_local != pm.dataset_for_local {
        set_str_item(
            &d,
            py,
            intern!(py, "datasetForLocal"),
            &m.dataset_for_local,
            &mut cache,
        )?;
    }
    sync_opt_val(&d, intern!(py, "discipline"), m.discipline, pm.discipline)?;
    sync_opt_val(
        &d,
        intern!(py, "parameterCategory"),
        m.parameter_category,
        pm.parameter_category,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "parameterNumber"),
        m.parameter_number,
        pm.parameter_number,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "indicatorOfParameter"),
        m.indicator_of_parameter,
        pm.indicator_of_parameter,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "unstructuredGridType"),
        m.unstructured_grid_type.as_deref(),
        pm.unstructured_grid_type.as_deref(),
    )?;
    sync_opt_val(
        &d,
        intern!(py, "unstructuredGridSubtype"),
        m.unstructured_grid_subtype.as_deref(),
        pm.unstructured_grid_subtype.as_deref(),
    )?;
    sync_opt_val(
        &d,
        intern!(py, "gridName"),
        m.grid_name.as_deref(),
        pm.grid_name.as_deref(),
    )?;

    sync_opt_val(
        &d,
        intern!(py, "tablesVersion"),
        meta.tables_version,
        prev.tables_version,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "table2Version"),
        meta.table2_version,
        prev.table2_version,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "localTablesVersion"),
        meta.local_tables_version,
        prev.local_tables_version,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "significanceOfReferenceTime"),
        meta.significance_of_reference_time,
        prev.significance_of_reference_time,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "productionStatusOfProcessedData"),
        meta.production_status,
        prev.production_status,
    )?;
    if meta.type_of_processed_data != prev.type_of_processed_data {
        let k = intern!(py, "typeOfProcessedData");
        match meta.type_of_processed_data {
            Some(c) => match grib2_type_of_processed_data_abbrev(c) {
                Some(s) => set_str_item(&d, py, k, s, &mut cache)?,
                None => d.set_item(k, c.to_string())?,
            },
            None => {
                let _ = d.del_item(k);
            }
        }
    }
    sync_opt_val(
        &d,
        intern!(py, "generatingProcessIdentifier"),
        meta.generating_process_identifier,
        prev.generating_process_identifier,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "backgroundProcess"),
        meta.background_process,
        prev.background_process,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "typeOfGeneratingProcess"),
        meta.type_of_generating_process,
        prev.type_of_generating_process,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "missingValueManagementUsed"),
        meta.missing_value_management_used,
        prev.missing_value_management_used,
    )?;
    sync_opt_f64(
        &d,
        intern!(py, "primaryMissingValueSubstitute"),
        meta.primary_missing_value_substitute,
        prev.primary_missing_value_substitute,
    )?;
    sync_opt_f64(
        &d,
        intern!(py, "secondaryMissingValueSubstitute"),
        meta.secondary_missing_value_substitute,
        prev.secondary_missing_value_substitute,
    )?;

    if meta.number_of_coded_values != prev.number_of_coded_values {
        d.set_item(
            intern!(py, "numberOfCodedValues"),
            meta.number_of_coded_values,
        )?;
    }
    if meta.packing_type != prev.packing_type {
        set_str_item(
            &d,
            py,
            intern!(py, "packingType"),
            &meta.packing_type,
            &mut cache,
        )?;
    }
    if meta.bits_per_value != prev.bits_per_value {
        d.set_item(intern!(py, "bitsPerValue"), meta.bits_per_value)?;
    }
    sync_opt_val(
        &d,
        intern!(py, "dataRepresentationTemplateNumber"),
        meta.drt_number,
        prev.drt_number,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "precision"),
        meta.ieee_precision,
        prev.ieee_precision,
    )?;
    if meta.missing_value.to_bits() != prev.missing_value.to_bits() {
        d.set_item(intern!(py, "missingValue"), meta.missing_value)?;
    }
    if meta.bitmap_present != prev.bitmap_present {
        d.set_item(intern!(py, "bitmapPresent"), i64::from(meta.bitmap_present))?;
    }
    if meta.number_of_missing != prev.number_of_missing {
        d.set_item(intern!(py, "numberOfMissing"), meta.number_of_missing)?;
    }
    if meta.msg_offset != prev.msg_offset {
        d.set_item(intern!(py, "msgOffset"), meta.msg_offset)?;
    }
    if meta.msg_len != prev.msg_len {
        d.set_item(intern!(py, "msgLen"), meta.msg_len)?;
    }
    if meta.sub_index != prev.sub_index {
        d.set_item(intern!(py, "subIndex"), meta.sub_index)?;
    }

    sync_opt_val(&d, intern!(py, "number"), meta.number, prev.number)?;
    sync_opt_val(
        &d,
        intern!(py, "totalNumber"),
        meta.total_number,
        prev.total_number,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "directionNumber"),
        meta.direction_number,
        prev.direction_number,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "frequencyNumber"),
        meta.frequency_number,
        prev.frequency_number,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "numberOfDirections"),
        meta.number_of_directions,
        prev.number_of_directions,
    )?;
    sync_opt_val(
        &d,
        intern!(py, "numberOfFrequencies"),
        meta.number_of_frequencies,
        prev.number_of_frequencies,
    )?;

    Ok(d)
}

#[inline]
fn laea_res_flags(g: &gribx_core::GridInfo) -> Option<u8> {
    match g.projection.as_ref() {
        Some(ProjectionGrid::Laea(l)) => Some(l.res_flags),
        _ => None,
    }
}

#[inline]
fn set_spectra_axis_items<'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    sf_key: &Bound<'py, PyString>,
    sv_key: &Bound<'py, PyString>,
    phys_key: &Bound<'py, PyString>,
    sf: i8,
    scaled: &[u32],
    phys: &[f64],
) -> PyResult<()> {
    d.set_item(sf_key, sf)?;
    d.set_item(sv_key, PyList::new(py, scaled.iter().copied())?)?;
    d.set_item(phys_key, PyList::new(py, phys.iter().copied())?)
}

fn set_spectra_seq_items<'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    type_key: &Bound<'py, PyString>,
    count_key: &Bound<'py, PyString>,
    sf_key: &Bound<'py, PyString>,
    sv_key: &Bound<'py, PyString>,
    pairs_key: &Bound<'py, PyString>,
    seq_type: u8,
    params: &[(i8, i32)],
) -> PyResult<()> {
    d.set_item(type_key, seq_type)?;
    d.set_item(count_key, params.len())?;
    d.set_item(sf_key, PyList::new(py, params.iter().map(|(sf, _)| *sf))?)?;
    d.set_item(sv_key, PyList::new(py, params.iter().map(|(_, sv)| *sv))?)?;
    d.set_item(pairs_key, PyList::new(py, params.iter().copied())?)
}

fn as_reforecast_info(sp: &SpecializedPdtInfo) -> Option<&gribx_core::pdt_ext::ReforecastPdtInfo> {
    match sp {
        SpecializedPdtInfo::Reforecast(rf) => Some(rf),
        SpecializedPdtInfo::PostProcessed(pp) => pp.reforecast.as_ref(),
        _ => None,
    }
}

fn set_postproc_dict_items<'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    input_process_identifier: u16,
    input_originating_centre: u16,
    type_of_post_processing: u8,
) -> PyResult<()> {
    d.set_item(
        intern!(py, "inputProcessIdentifier"),
        input_process_identifier,
    )?;
    d.set_item(
        intern!(py, "inputOriginatingCentre"),
        input_originating_centre,
    )?;
    d.set_item(intern!(py, "typeOfPostProcessing"), type_of_post_processing)?;
    Ok(())
}

fn set_reforecast_dict_items<'py>(
    d: &Bound<'py, PyDict>,
    py: Python<'py>,
    rf: &gribx_core::pdt_ext::ReforecastPdtInfo,
) -> PyResult<()> {
    d.set_item(intern!(py, "YearOfModelVersion"), rf.year_of_model_version)?;
    d.set_item(
        intern!(py, "MonthOfModelVersion"),
        rf.month_of_model_version,
    )?;
    d.set_item(intern!(py, "DayOfModelVersion"), rf.day_of_model_version)?;
    d.set_item(intern!(py, "HourOfModelVersion"), rf.hour_of_model_version)?;
    d.set_item(
        intern!(py, "MinuteOfModelVersion"),
        rf.minute_of_model_version,
    )?;
    d.set_item(
        intern!(py, "SecondOfModelVersion"),
        rf.second_of_model_version,
    )?;
    d.set_item(intern!(py, "modelVersionDate"), rf.model_version_date)?;
    d.set_item(intern!(py, "modelVersionTime"), rf.model_version_time)?;
    Ok(())
}

fn submessage_meta_to_pydict<'a, 'py>(
    py: Python<'py>,
    meta: &'a SubmessageMeta,
    mut cache: Option<&mut PyMetaCache<'a, 'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(c) = cache.as_deref_mut() {
        if let Some((prev_meta, prev_dict)) = c.prev.take() {
            if meta.satellite.is_none()
                && prev_meta.satellite.is_none()
                && meta.specialized_pdt.is_none()
                && prev_meta.specialized_pdt.is_none()
                && meta.md5_grid_section == prev_meta.md5_grid_section
                && grid_eq_simple(&meta.grid, &prev_meta.grid)
                && opt_arc_eq(&meta.pv, &prev_meta.pv)
                && meta.gen_vert_height_coords == prev_meta.gen_vert_height_coords
                && meta.pv_present() == prev_meta.pv_present()
                && meta.local == prev_meta.local
                && meta.pdt_supported == prev_meta.pdt_supported
                && meta.calendar_id_present == prev_meta.calendar_id_present
                && meta.calendar_identification_template_number
                    == prev_meta.calendar_identification_template_number
                && meta.type_of_calendar == prev_meta.type_of_calendar
                && meta.paleontological_offset == prev_meta.paleontological_offset
            {
                let d = diff_submessage_meta_dict(py, meta, prev_meta, &prev_dict, Some(c))?;
                c.prev = Some((meta, d.clone()));
                return Ok(d);
            }
        }
    }

    let d = PyDict::new(py);
    populate_resolved_dict(py, &d, &meta.resolved, cache.as_deref_mut())?;
    d.set_item(intern!(py, "topLevel"), meta.top_level)?;
    d.set_item(intern!(py, "bottomLevel"), meta.bottom_level)?;
    let g = &meta.grid;
    d.set_item(intern!(py, "editionNumber"), meta.resolved.edition)?;
    set_step_range_item(
        &d,
        py,
        &meta.resolved.start_step,
        &meta.resolved.end_step,
        &mut cache,
    )?;
    if let Some(v) = meta.tables_version {
        d.set_item(intern!(py, "tablesVersion"), v)?;
    }
    if let Some(v) = meta.table2_version {
        d.set_item(intern!(py, "table2Version"), v)?;
    }
    if let Some(v) = meta.local_tables_version {
        d.set_item(intern!(py, "localTablesVersion"), v)?;
    }
    if let Some(v) = meta.significance_of_reference_time {
        d.set_item(intern!(py, "significanceOfReferenceTime"), v)?;
    }
    if let Some(v) = meta.production_status {
        d.set_item(intern!(py, "productionStatusOfProcessedData"), v)?;
    }
    if let Some(c) = meta.type_of_processed_data {
        match grib2_type_of_processed_data_abbrev(c) {
            Some(s) => set_str_item(&d, py, intern!(py, "typeOfProcessedData"), s, &mut cache)?,
            None => d.set_item(intern!(py, "typeOfProcessedData"), c.to_string())?,
        }
    }
    if let Some(v) = meta.generating_process_identifier {
        d.set_item(intern!(py, "generatingProcessIdentifier"), v)?;
    }
    if let Some(v) = meta.background_process {
        d.set_item(intern!(py, "backgroundProcess"), v)?;
    }
    if let Some(v) = meta.type_of_generating_process {
        d.set_item(intern!(py, "typeOfGeneratingProcess"), v)?;
    }
    if let Some(v) = meta.missing_value_management_used {
        d.set_item(intern!(py, "missingValueManagementUsed"), v)?;
    }
    if let Some(v) = meta.primary_missing_value_substitute {
        d.set_item(intern!(py, "primaryMissingValueSubstitute"), v)?;
    }
    if let Some(v) = meta.secondary_missing_value_substitute {
        d.set_item(intern!(py, "secondaryMissingValueSubstitute"), v)?;
    }
    d.set_item(
        intern!(py, "numberOfCodedValues"),
        meta.number_of_coded_values,
    )?;
    d.set_item(intern!(py, "PLPresent"), i64::from(g.pl.is_some()))?;
    d.set_item(intern!(py, "PVPresent"), i64::from(meta.pv_present()))?;
    d.set_item(intern!(py, "pdtSupported"), meta.pdt_supported)?;
    d.set_item(
        intern!(py, "calendarIdPresent"),
        i64::from(meta.calendar_id_present),
    )?;
    if let Some(v) = meta.calendar_identification_template_number {
        d.set_item(intern!(py, "calendarIdentificationTemplateNumber"), v)?;
    }
    if let Some(v) = meta.type_of_calendar {
        d.set_item(intern!(py, "typeOfCalendar"), v)?;
    }
    if let Some(v) = meta.paleontological_offset {
        d.set_item(intern!(py, "paleontologicalOffset"), v)?;
    }
    set_str_item(&d, py, intern!(py, "gridType"), &g.grid_type, &mut cache)?;
    set_str_item(
        &d,
        py,
        intern!(py, "packingType"),
        &meta.packing_type,
        &mut cache,
    )?;
    d.set_item(intern!(py, "bitsPerValue"), meta.bits_per_value)?;
    if let Some(drt) = meta.drt_number {
        d.set_item(intern!(py, "dataRepresentationTemplateNumber"), drt)?;
    }
    if let Some(p) = meta.ieee_precision {
        d.set_item(intern!(py, "precision"), p)?;
    }
    d.set_item(intern!(py, "numberOfPoints"), g.number_of_points)?;
    d.set_item(intern!(py, "missingValue"), meta.missing_value)?;
    d.set_item(intern!(py, "bitmapPresent"), i64::from(meta.bitmap_present))?;
    d.set_item(intern!(py, "numberOfMissing"), meta.number_of_missing)?;
    d.set_item(intern!(py, "NV"), g.nv)?;
    set_str_item(
        &d,
        py,
        intern!(py, "md5GridSection"),
        &meta.md5_grid_section,
        &mut cache,
    )?;
    if let Some(ProjectionGrid::Laea(l)) = g.projection.as_ref() {
        d.set_item(
            intern!(py, "resolutionAndComponentFlags"),
            i64::from(l.res_flags),
        )?;
        d.set_item(
            intern!(py, "iDirectionIncrementGiven"),
            i64::from((l.res_flags & 0x20) != 0),
        )?;
        d.set_item(
            intern!(py, "jDirectionIncrementGiven"),
            i64::from((l.res_flags & 0x10) != 0),
        )?;
    }
    d.set_item(intern!(py, "uvRelativeToGrid"), g.uv_relative_to_grid)?;
    d.set_item(
        intern!(py, "iScansNegatively"),
        i32::from(g.i_scans_negatively),
    )?;
    d.set_item(
        intern!(py, "jScansPositively"),
        i32::from(g.j_scans_positively),
    )?;
    d.set_item(
        intern!(py, "jPointsAreConsecutive"),
        i32::from(g.j_points_are_consecutive),
    )?;
    d.set_item(
        intern!(py, "alternativeRowScanning"),
        i32::from(g.alternative_row_scanning),
    )?;
    d.set_item(intern!(py, "msgOffset"), meta.msg_offset)?;
    d.set_item(intern!(py, "msgLen"), meta.msg_len)?;
    d.set_item(intern!(py, "subIndex"), meta.sub_index)?;

    if let Some(ni) = g.ni {
        d.set_item(intern!(py, "Ni"), ni)?;
        d.set_item(intern!(py, "Nx"), ni)?;
    }
    if let Some(nj) = g.nj {
        d.set_item(intern!(py, "Nj"), nj)?;
        d.set_item(intern!(py, "Ny"), nj)?;
    }
    if let Some(n) = g.n {
        d.set_item(intern!(py, "N"), n)?;
        if g.grid_type == "healpix" {
            d.set_item(intern!(py, "Nside"), n)?;
        }
    }
    if let Some(ref ord) = g.ordering_convention {
        set_str_item(&d, py, intern!(py, "orderingConvention"), ord, &mut cache)?;
    }
    if let Some(pos) = g.grid_point_position {
        d.set_item(intern!(py, "gridPointPosition"), pos)?;
    }
    if let Some(pl) = &g.pl {
        let py_pl = match cache.as_deref_mut() {
            Some(c) => c.cached_pl(py, &meta.md5_grid_section, pl)?,
            None => PyList::new(py, pl.iter().copied())?,
        };
        d.set_item(intern!(py, "pl"), py_pl)?;
    }
    if let Some(pv) = &meta.pv {
        let py_pv = match cache.as_deref_mut() {
            Some(c) => c.cached_pv(py, pv)?,
            None => PyList::new(py, pv.iter().copied())?,
        };
        d.set_item(intern!(py, "pv"), py_pv)?;
    }
    if let Some(gv) = meta.gen_vert_height_coords.as_ref() {
        d.set_item(intern!(py, "nlev"), gv.nlev)?;
        d.set_item(intern!(py, "numberOfVGridUsed"), gv.number_of_vgrid_used)?;
        d.set_item(intern!(py, "uuidOfVGrid"), gv.uuid_hex())?;
    }
    if let Some(j) = g.j_param {
        d.set_item(intern!(py, "J"), j)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterJ"), j)?;
    }
    if let Some(k) = g.k_param {
        d.set_item(intern!(py, "K"), k)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterK"), k)?;
    }
    if let Some(m) = g.m_param {
        d.set_item(intern!(py, "M"), m)?;
        d.set_item(intern!(py, "pentagonalResolutionParameterM"), m)?;
    }
    if let Some(v) = g.lat_first {
        d.set_item(intern!(py, "latitudeOfFirstGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lat_last {
        d.set_item(intern!(py, "latitudeOfLastGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lon_first {
        d.set_item(intern!(py, "longitudeOfFirstGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.lon_last {
        d.set_item(intern!(py, "longitudeOfLastGridPointInDegrees"), v)?;
    }
    if let Some(v) = g.di {
        d.set_item(intern!(py, "iDirectionIncrementInDegrees"), v)?;
    }
    if let Some(v) = g.dj {
        d.set_item(intern!(py, "jDirectionIncrementInDegrees"), v)?;
    }
    if let Some(v) = g.angle_of_rotation {
        d.set_item(intern!(py, "angleOfRotationInDegrees"), v)?;
    }
    if let Some(v) = g.lat_south_pole {
        d.set_item(intern!(py, "latitudeOfSouthernPoleInDegrees"), v)?;
    }
    if let Some(v) = g.lon_south_pole {
        d.set_item(intern!(py, "longitudeOfSouthernPoleInDegrees"), v)?;
    }
    if let Some(v) = g.lad {
        d.set_item(intern!(py, "LaDInDegrees"), v)?;
    }
    if let Some(v) = g.lov {
        d.set_item(intern!(py, "LoVInDegrees"), v)?;
    }
    if let Some(v) = g.latin1 {
        d.set_item(intern!(py, "Latin1InDegrees"), v)?;
    }
    if let Some(v) = g.latin2 {
        d.set_item(intern!(py, "Latin2InDegrees"), v)?;
    }
    if let Some(v) = g.dx_metres {
        d.set_item(intern!(py, "DxInMetres"), v)?;
        if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") {
            d.set_item(intern!(py, "DiInMetres"), v)?;
        }
    }
    if let Some(v) = g.dy_metres {
        d.set_item(intern!(py, "DyInMetres"), v)?;
        if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") {
            d.set_item(intern!(py, "DjInMetres"), v)?;
        }
    }
    let orientation = if matches!(
        g.grid_type.as_str(),
        "polar_stereographic" | "polar_stereographic_lam"
    ) {
        g.orientation_of_grid.or(g.lov)
    } else {
        g.orientation_of_grid
    };
    if let Some(v) = orientation {
        d.set_item(intern!(py, "orientationOfTheGridInDegrees"), v)?;
    }
    if let Some(flag) = g.projection_centre_flag {
        d.set_item(intern!(py, "projectionCentreFlag"), i64::from(flag))?;
    }
    if let Some(ref proj) = g.projection {
        match proj {
            ProjectionGrid::Laea(l) => {
                d.set_item(
                    intern!(py, "standardParallelInDegrees"),
                    l.standard_parallel,
                )?;
                d.set_item(
                    intern!(py, "centralLongitudeInDegrees"),
                    l.central_longitude,
                )?;
            }
            ProjectionGrid::SpaceView(sv) => {
                d.set_item(intern!(py, "LapInDegrees"), sv.lap)?;
                d.set_item(intern!(py, "LopInDegrees"), sv.lop)?;
                d.set_item(intern!(py, "latitudeOfSubSatellitePointInDegrees"), sv.lap)?;
                d.set_item(intern!(py, "longitudeOfSubSatellitePointInDegrees"), sv.lop)?;
                d.set_item(intern!(py, "XpInGridLengths"), sv.xp)?;
                d.set_item(intern!(py, "YpInGridLengths"), sv.yp)?;
                d.set_item(intern!(py, "NrInRadiusOfEarth"), sv.nr)?;
                d.set_item(intern!(py, "Xo"), sv.xo)?;
                d.set_item(intern!(py, "Yo"), sv.yo)?;
                d.set_item(intern!(py, "dx"), sv.dx)?;
                d.set_item(intern!(py, "dy"), sv.dy)?;
            }
            ProjectionGrid::TransverseMercator(tm) => {
                d.set_item(intern!(py, "latitudeOfReferencePointInDegrees"), tm.lat0)?;
                d.set_item(intern!(py, "longitudeOfReferencePointInDegrees"), tm.lon0)?;
                d.set_item(intern!(py, "scaleFactorAtReferencePoint"), tm.scale_factor)?;
                d.set_item(intern!(py, "XRInMetres"), tm.false_easting)?;
                d.set_item(intern!(py, "YRInMetres"), tm.false_northing)?;
                d.set_item(intern!(py, "DiInMetres"), tm.di_metres)?;
                d.set_item(intern!(py, "DjInMetres"), tm.dj_metres)?;
                d.set_item(intern!(py, "X1InGridLengths"), tm.x1)?;
                d.set_item(intern!(py, "Y1InGridLengths"), tm.y1)?;
                d.set_item(intern!(py, "X2InGridLengths"), tm.x2)?;
                d.set_item(intern!(py, "Y2InGridLengths"), tm.y2)?;
            }
            ProjectionGrid::Unstructured(u) => {
                d.set_item(intern!(py, "uuidOfHGrid"), u.uuid_hex())?;
                d.set_item(intern!(py, "numberOfGridUsed"), u.number_of_grid_used)?;
                d.set_item(
                    intern!(py, "numberOfGridInReference"),
                    u.number_of_grid_in_reference,
                )?;
            }
            ProjectionGrid::StretchedRotated(sr) => {
                if sr.kind.has_stretching() {
                    d.set_item(intern!(py, "stretchingFactor"), sr.stretching_factor)?;
                    d.set_item(
                        intern!(py, "latitudeOfStretchingPoleInDegrees"),
                        sr.lat_stretching_pole,
                    )?;
                    d.set_item(
                        intern!(py, "longitudeOfStretchingPoleInDegrees"),
                        sr.lon_stretching_pole,
                    )?;
                }
            }
            ProjectionGrid::Albers(_) => {}
        }
    }
    if let Some(ext) = g.ext.as_deref() {
        match ext {
            ExtendedGridInfo::AzimuthRange(r) => {
                d.set_item(intern!(py, "Nb"), r.nb)?;
                d.set_item(intern!(py, "numberOfDataBinsAlongRadials"), r.nb)?;
                d.set_item(intern!(py, "Nr"), r.nr)?;
                d.set_item(intern!(py, "numberOfRadials"), r.nr)?;
                d.set_item(intern!(py, "latitudeOfCentrePointInDegrees"), r.lat_centre)?;
                d.set_item(intern!(py, "longitudeOfCentrePointInDegrees"), r.lon_centre)?;
                d.set_item(intern!(py, "Dx"), r.dx_metres)?;
                d.set_item(intern!(py, "spacingOfBinsAlongRadials"), r.dx_metres)?;
                d.set_item(intern!(py, "Dstart"), r.dstart_metres)?;
                d.set_item(intern!(py, "offsetFromOriginToInnerBound"), r.dstart_metres)?;
                d.set_item(intern!(py, "azimuths"), PyList::new(py, r.azimuths_deg())?)?;
                d.set_item(intern!(py, "ranges"), PyList::new(py, r.range_bins_m())?)?;
            }
            ExtendedGridInfo::Triangular(t) => {
                d.set_item(intern!(py, "n2"), t.n2)?;
                d.set_item(intern!(py, "n3"), t.n3)?;
                d.set_item(intern!(py, "nd"), t.nd)?;
                d.set_item(intern!(py, "latitudeOfThePolePointInDegrees"), t.lat_pole)?;
                d.set_item(intern!(py, "longitudeOfThePolePointInDegrees"), t.lon_pole)?;
                d.set_item(
                    intern!(py, "longitudeOfFirstDiamondCentreLineInDegrees"),
                    t.lon_first_diamond,
                )?;
                d.set_item(
                    intern!(py, "numberingOrderOfDiamonds"),
                    t.numbering_order_of_diamonds,
                )?;
                d.set_item(
                    intern!(py, "scanningModeForOneDiamond"),
                    t.scanning_mode_for_one_diamond,
                )?;
                d.set_item(intern!(py, "totalNumberOfGridPoints"), t.nt)?;
            }
            ExtendedGridInfo::CrossSection(cs) => {
                d.set_item(intern!(py, "numberOfHorizontalPoints"), cs.nh)?;
                d.set_item(intern!(py, "numberOfVerticalPoints"), cs.nv)?;
                d.set_item(
                    intern!(py, "typeOfHorizontalLine"),
                    cs.type_of_horizontal_line,
                )?;
                d.set_item(
                    intern!(py, "meaningOfVerticalCoordinate"),
                    cs.meaning_of_vertical_coordinate,
                )?;
                d.set_item(
                    intern!(py, "verticalCoordinate"),
                    cs.vertical_coordinate_mode,
                )?;
                d.set_item(intern!(py, "NC"), cs.nv)?;
            }
            ExtendedGridInfo::Hovmoller(h) => {
                d.set_item(intern!(py, "numberOfHorizontalPoints"), h.nh)?;
                d.set_item(intern!(py, "numberOfTimeSteps"), h.nt)?;
                d.set_item(
                    intern!(py, "typeOfHorizontalLine"),
                    h.type_of_horizontal_line,
                )?;
                d.set_item(
                    intern!(py, "unitOfOffsetFromReferenceTime"),
                    h.unit_of_offset_from_ref_time,
                )?;
                d.set_item(
                    intern!(py, "offsetFromReferenceOfFirstTime"),
                    h.offset_from_ref_first_time,
                )?;
                d.set_item(intern!(py, "typeOfTimeIncrement"), h.type_of_time_increment)?;
                d.set_item(intern!(py, "unitOfTimeIncrement"), h.unit_of_time_increment)?;
                d.set_item(intern!(py, "timeIncrement"), h.time_increment)?;
            }
            ExtendedGridInfo::TimeSection(ts) => {
                d.set_item(intern!(py, "numberOfTimeSteps"), ts.nt)?;
                d.set_item(intern!(py, "numberOfVerticalPoints"), ts.nv)?;
                d.set_item(intern!(py, "NC"), ts.nv)?;
            }
            ExtendedGridInfo::LamSubdomain(lam) => {
                d.set_item(intern!(py, "Nux"), lam.nux)?;
                d.set_item(intern!(py, "Ncx"), lam.ncx)?;
                d.set_item(intern!(py, "Nuy"), lam.nuy)?;
                d.set_item(intern!(py, "Ncy"), lam.ncy)?;
            }
            ExtendedGridInfo::BiFourier(bf) => {
                d.set_item(intern!(py, "biFourierResolutionParameterN"), bf.n)?;
                d.set_item(intern!(py, "biFourierResolutionParameterM"), bf.m)?;
                d.set_item(intern!(py, "biFourierTruncationType"), bf.truncation_type)?;
                d.set_item(intern!(py, "LxInMetres"), bf.lx_m)?;
                d.set_item(intern!(py, "LuxInMetres"), bf.lux_m)?;
                d.set_item(intern!(py, "LcxInMetres"), bf.lcx_m)?;
                d.set_item(intern!(py, "LyInMetres"), bf.ly_m)?;
                d.set_item(intern!(py, "LuyInMetres"), bf.luy_m)?;
                d.set_item(intern!(py, "LcyInMetres"), bf.lcy_m)?;
            }
            ExtendedGridInfo::StretchedRotatedSh(sh) => {
                if let Some(v) = sh.stretching_factor {
                    d.set_item(intern!(py, "stretchingFactor"), v)?;
                }
                if let Some(v) = sh.lat_stretching_pole {
                    d.set_item(intern!(py, "latitudeOfStretchingPoleInDegrees"), v)?;
                }
                if let Some(v) = sh.lon_stretching_pole {
                    d.set_item(intern!(py, "longitudeOfStretchingPoleInDegrees"), v)?;
                }
            }
            ExtendedGridInfo::Ncep32769(n) => {
                d.set_item(
                    intern!(py, "centreLatitudeInDegrees"),
                    n.centre_latitude_deg,
                )?;
                d.set_item(
                    intern!(py, "centreLongitudeInDegrees"),
                    n.centre_longitude_deg,
                )?;
                if let Some(v) = n.di {
                    d.set_item(intern!(py, "Di"), v)?;
                }
                if let Some(v) = n.dj {
                    d.set_item(intern!(py, "Dj"), v)?;
                }
                d.set_item(
                    intern!(py, "latitudeOfGridPoints"),
                    n.latitude_of_grid_points,
                )?;
                d.set_item(
                    intern!(py, "longitudeOfGridPoints"),
                    n.longitude_of_grid_points,
                )?;
            }
            ExtendedGridInfo::EquatorialAzimuthalEquidistant(_)
            | ExtendedGridInfo::VarResLatLon(_)
            | ExtendedGridInfo::IrregularLatLon(_)
            | ExtendedGridInfo::Grib1Local(_) => {}
        }
    }
    if let Some(ref sat) = meta.satellite {
        d.set_item(intern!(py, "NB"), sat.nb)?;
        d.set_item(intern!(py, "numberOfSpectralBands"), sat.nb)?;
        if let Some(v) = sat.satellite_series {
            d.set_item(intern!(py, "satelliteSeries"), v)?;
        }
        if let Some(v) = sat.satellite_number {
            d.set_item(intern!(py, "satelliteNumber"), v)?;
        }
        if let Some(v) = sat.instrument_type {
            d.set_item(intern!(py, "instrumentType"), v)?;
        }
        if let Some(v) = sat.quality_value_associated_with_parameter {
            d.set_item(intern!(py, "qualityValueAssociatedWithParameter"), v)?;
        }
        if let Some(v) = sat.scale_factor_of_central_wave_number {
            d.set_item(intern!(py, "scaleFactorOfCentralWaveNumber"), v)?;
        }
        if let Some(v) = sat.scaled_value_of_central_wave_number {
            d.set_item(intern!(py, "scaledValueOfCentralWaveNumber"), v)?;
        }
        if let Some(v) = sat.central_wavenumber_per_m {
            d.set_item(intern!(py, "centralWavenumberPerMetre"), v)?;
        }
        if let Some(v) = sat.central_wavelength_um {
            d.set_item(intern!(py, "centralWavelengthInMicrometres"), v)?;
        }
    }
    if let Some(ref loc) = meta.local {
        if let Some(ldn) = loc.local_definition_number {
            d.set_item(intern!(py, "localDefinitionNumber"), ldn)?;
        }
        if let Some(ref mc) = loc.mars_class {
            set_str_item(&d, py, intern!(py, "marsClass"), mc, &mut cache)?;
        } else if let Some(code) = loc.mars_class_code {
            d.set_item(intern!(py, "marsClass"), code)?;
        }
        if let Some(ref mt) = loc.mars_type {
            set_str_item(&d, py, intern!(py, "marsType"), mt, &mut cache)?;
        } else if let Some(code) = loc.mars_type_code {
            d.set_item(intern!(py, "marsType"), code)?;
        }
        if let Some(ref ms) = loc.mars_stream {
            set_str_item(&d, py, intern!(py, "marsStream"), ms, &mut cache)?;
        } else if let Some(code) = loc.mars_stream_code {
            d.set_item(intern!(py, "marsStream"), code)?;
        }
        if let Some(ref ev) = loc.experiment_version_number {
            set_str_item(
                &d,
                py,
                intern!(py, "experimentVersionNumber"),
                ev,
                &mut cache,
            )?;
        }
        if let Some(suite) = loc.suite_name {
            d.set_item(intern!(py, "suiteName"), suite)?;
        }
        if let Some(gen) = loc.generation {
            d.set_item(intern!(py, "generation"), gen)?;
        }
        if let Some(act) = loc.destine_activity {
            d.set_item(intern!(py, "activity"), act)?;
        }
        if let Some(exp) = loc.destine_experiment {
            d.set_item(intern!(py, "experiment"), exp)?;
        }
        if let Some(mdl) = loc.destine_model {
            d.set_item(intern!(py, "model"), mdl)?;
        }
        if let Some(rel) = loc.destine_realization {
            d.set_item(intern!(py, "realization"), rel)?;
        }
        if let Some(res) = loc.destine_resolution {
            d.set_item(intern!(py, "resolution"), res)?;
        }
        if let Some(ref geo) = loc.georef {
            d.set_item(intern!(py, "georef"), geo)?;
        }
        for (k, v) in &loc.extensions {
            d.set_item(k, *v)?;
        }
        for (k, v) in &loc.string_extensions {
            d.set_item(k, v)?;
        }
        if !loc.raw_bytes.is_empty() {
            d.set_item(
                intern!(py, "localSectionBytes"),
                PyBytes::new(py, &loc.raw_bytes),
            )?;
        }
    }
    if let Some(ref sp) = meta.specialized_pdt {
        match sp {
            SpecializedPdtInfo::Categorical(c) => {
                d.set_item(intern!(py, "numberOfCategories"), c.number_of_categories)?;
                if let Some(first) = c.categories.first() {
                    d.set_item(intern!(py, "category"), first.code_figure)?;
                    d.set_item(intern!(py, "categoryType"), first.category_type)?;
                    if let Some(lo) = first.lower_limit {
                        d.set_item(intern!(py, "lowerLimit"), lo)?;
                    }
                    if let Some(hi) = first.upper_limit {
                        d.set_item(intern!(py, "upperLimit"), hi)?;
                    }
                }
            }
            SpecializedPdtInfo::Partitioned(p) => {
                d.set_item(intern!(py, "partitionTable"), p.partition_table)?;
                d.set_item(intern!(py, "numberOfPartitions"), p.number_of_partitions)?;
                d.set_item(intern!(py, "partitionNumber"), p.partition_number)?;
                d.set_item(
                    intern!(py, "partitionItems"),
                    PyList::new(py, p.partition_items.iter().copied())?,
                )?;
            }
            SpecializedPdtInfo::Tile(t) => {
                d.set_item(intern!(py, "tileClassification"), t.tile_classification)?;
                d.set_item(
                    intern!(py, "totalNumberOfTileAttributePairs"),
                    t.total_number_of_tile_attribute_pairs,
                )?;
                d.set_item(
                    intern!(py, "numberOfUsedSpatialTiles"),
                    t.number_of_used_spatial_tiles,
                )?;
                d.set_item(intern!(py, "tileIndex"), t.tile_index)?;
                d.set_item(
                    intern!(py, "numberOfUsedTileAttributes"),
                    t.number_of_used_tile_attributes,
                )?;
                d.set_item(intern!(py, "attributeOfTile"), t.attribute_of_tile)?;
            }
            SpecializedPdtInfo::GeneralisedTile(gt) => {
                d.set_item(intern!(py, "tileClassification"), gt.tile_classification)?;
                d.set_item(intern!(py, "typeOfTile"), gt.type_of_tile)?;
                d.set_item(
                    intern!(py, "numberOfUsedSpatialTiles"),
                    gt.number_of_used_spatial_tiles,
                )?;
                d.set_item(
                    intern!(py, "numberOfUsedTileAttributeCombinationsForTypeOfTile"),
                    gt.number_of_used_tile_attribute_combinations_for_type_of_tile,
                )?;
                d.set_item(
                    intern!(py, "numberOfUsedTileAttributesForTileAttributeCombination"),
                    gt.number_of_used_tile_attributes,
                )?;
                d.set_item(
                    intern!(py, "attributeOfTile"),
                    PyList::new(py, gt.attributes_of_tile.iter().copied())?,
                )?;
                d.set_item(
                    intern!(py, "totalNumberOfTileAttributeCombinations"),
                    gt.total_number_of_tile_attribute_combinations,
                )?;
                d.set_item(intern!(py, "tileIndex"), gt.tile_index)?;
                d.set_item(
                    intern!(py, "combinationOfAttributesOfTile"),
                    gt.combination_of_attributes_of_tile.as_str(),
                )?;
                d.set_item(
                    intern!(py, "uuidOfDataGroup"),
                    gt.uuid_of_data_group.as_str(),
                )?;
            }
            SpecializedPdtInfo::ChemicalDistribution(cd) => {
                d.set_item(intern!(py, "constituentType"), cd.constituent_type)?;
                d.set_item(
                    intern!(py, "numberOfModeOfDistribution"),
                    cd.number_of_mode_of_distribution,
                )?;
                d.set_item(intern!(py, "modeNumber"), cd.mode_number)?;
                d.set_item(
                    intern!(py, "typeOfDistributionFunction"),
                    cd.type_of_distribution_function,
                )?;
                d.set_item(
                    intern!(py, "numberOfDistributionFunctionParameters"),
                    cd.number_of_distribution_function_parameters,
                )?;
            }
            SpecializedPdtInfo::Reforecast(rf) => {
                set_reforecast_dict_items(&d, py, rf)?;
            }
            SpecializedPdtInfo::PostProcessed(pp) => {
                set_postproc_dict_items(
                    &d,
                    py,
                    pp.input_process_identifier,
                    pp.input_originating_centre,
                    pp.type_of_post_processing,
                )?;
                if let Some(tot) = pp.total_number_of_quantiles {
                    d.set_item(intern!(py, "totalNumberOfQuantiles"), tot)?;
                }
                if let Some(qv) = pp.quantile_value {
                    d.set_item(intern!(py, "quantileValue"), qv)?;
                }
                if let Some(ct) = pp.constituent_type {
                    d.set_item(intern!(py, "constituentType"), ct)?;
                }
                if let Some(ref rf) = pp.reforecast {
                    set_reforecast_dict_items(&d, py, rf)?;
                }
            }
            SpecializedPdtInfo::ChemicalSourceSink(cs) => {
                d.set_item(intern!(py, "constituentType"), cs.constituent_type)?;
                d.set_item(
                    intern!(py, "sourceSinkChemicalPhysicalProcess"),
                    cs.source_sink_chemical_physical_process,
                )?;
            }
            SpecializedPdtInfo::AerosolOptical(ao) => {
                d.set_item(intern!(py, "aerosolType"), ao.aerosol_type)?;
                if let Some(ss) = ao.source_sink_chemical_physical_process {
                    d.set_item(intern!(py, "sourceSinkChemicalPhysicalProcess"), ss)?;
                }
                d.set_item(intern!(py, "typeOfSizeInterval"), ao.type_of_size_interval)?;
                if let Some(v) = ao.first_size {
                    d.set_item(intern!(py, "firstSize"), v)?;
                }
                if let Some(v) = ao.second_size {
                    d.set_item(intern!(py, "secondSize"), v)?;
                }
                if let Some(v) = ao.type_of_wavelength_interval {
                    d.set_item(intern!(py, "typeOfWavelengthInterval"), v)?;
                }
                if let Some(v) = ao.first_wavelength {
                    d.set_item(intern!(py, "firstWavelength"), v)?;
                }
                if let Some(v) = ao.second_wavelength {
                    d.set_item(intern!(py, "secondWavelength"), v)?;
                }
            }
            SpecializedPdtInfo::Quantile(q) => {
                d.set_item(
                    intern!(py, "totalNumberOfQuantiles"),
                    q.total_number_of_quantiles,
                )?;
                d.set_item(intern!(py, "quantileValue"), q.quantile_value)?;
            }
            SpecializedPdtInfo::LocalTime(lt) => {
                d.set_item(intern!(py, "localTimeMethod"), lt.local_time_method)?;
                d.set_item(
                    intern!(py, "numberOfForecastsUsedInLocalTime"),
                    lt.number_of_forecasts_used_in_local_time,
                )?;
                if let (Some(iproc), Some(icentre), Some(topp)) = (
                    lt.input_process_identifier,
                    lt.input_originating_centre,
                    lt.type_of_post_processing,
                ) {
                    set_postproc_dict_items(&d, py, iproc, icentre, topp)?;
                }
                if let Some(tsp) = lt.type_of_statistical_processing {
                    d.set_item(intern!(py, "typeOfStatisticalProcessing"), tsp)?;
                }
                if let Some(unit) = lt.indicator_of_unit_for_time_range {
                    d.set_item(intern!(py, "indicatorOfUnitForTimeRange"), unit)?;
                }
                if let Some(len_tr) = lt.length_of_time_range {
                    d.set_item(intern!(py, "lengthOfTimeRange"), len_tr)?;
                }
                if let Some(n_stat) = lt.number_of_statistically_processed_fields_for_local_time {
                    d.set_item(
                        intern!(py, "numberOfStatisticallyProcessedFieldsForLocalTime"),
                        n_stat,
                    )?;
                }
            }
            SpecializedPdtInfo::Cluster(cl) => {
                d.set_item(intern!(py, "derivedForecast"), cl.derived_forecast)?;
                d.set_item(
                    intern!(py, "numberOfForecastsInEnsemble"),
                    cl.number_of_forecasts_in_ensemble,
                )?;
                d.set_item(intern!(py, "clusterIdentifier"), cl.cluster_identifier)?;
                d.set_item(
                    intern!(py, "clusterHighResolution"),
                    cl.cluster_high_resolution,
                )?;
                d.set_item(
                    intern!(py, "clusterLowResolution"),
                    cl.cluster_low_resolution,
                )?;
                d.set_item(
                    intern!(py, "totalNumberOfClusters"),
                    cl.total_number_of_clusters,
                )?;
                d.set_item(intern!(py, "clusteringMethod"), cl.clustering_method)?;
                d.set_item(
                    intern!(py, "numberOfForecastsInCluster"),
                    cl.number_of_forecasts_in_cluster,
                )?;
                if let Some(v) = cl.scale_factor_of_standard_deviation {
                    d.set_item(intern!(py, "scaleFactorOfStandardDeviation"), v)?;
                }
                if let Some(v) = cl.scaled_value_of_standard_deviation {
                    d.set_item(intern!(py, "scaledValueOfStandardDeviation"), v)?;
                }
                if let Some(v) = cl.scale_factor_of_distance_from_ensemble_mean {
                    d.set_item(intern!(py, "scaleFactorOfDistanceFromEnsembleMean"), v)?;
                }
                if let Some(v) = cl.scaled_value_of_distance_from_ensemble_mean {
                    d.set_item(intern!(py, "scaledValueOfDistanceFromEnsembleMean"), v)?;
                }
            }
            SpecializedPdtInfo::WaveSpectra(ws) => {
                d.set_item(intern!(py, "directionNumber"), ws.direction_number)?;
                d.set_item(intern!(py, "numberOfDirections"), ws.number_of_directions)?;
                d.set_item(intern!(py, "frequencyNumber"), ws.frequency_number)?;
                d.set_item(intern!(py, "numberOfFrequencies"), ws.number_of_frequencies)?;
                if let Some(sf) = ws.scale_factor_of_directions {
                    set_spectra_axis_items(
                        &d,
                        py,
                        intern!(py, "scaleFactorOfWaveDirections"),
                        intern!(py, "scaledValuesOfWaveDirections"),
                        intern!(py, "waveDirections"),
                        sf,
                        &ws.scaled_directions,
                        &ws.directions,
                    )?;
                }
                if let Some(sf) = ws.scale_factor_of_frequencies {
                    set_spectra_axis_items(
                        &d,
                        py,
                        intern!(py, "scaleFactorOfWaveFrequencies"),
                        intern!(py, "scaledValuesOfWaveFrequencies"),
                        intern!(py, "waveFrequencies"),
                        sf,
                        &ws.scaled_frequencies,
                        &ws.frequencies,
                    )?;
                }
                if let Some(td) = ws.type_of_direction_sequence {
                    set_spectra_seq_items(
                        &d,
                        py,
                        intern!(py, "typeOfWaveDirectionSequence"),
                        intern!(py, "numberOfWaveDirectionSequenceParameters"),
                        intern!(py, "scaleFactorOfWaveDirectionSequenceParameter"),
                        intern!(py, "scaledValueOfWaveDirectionSequenceParameter"),
                        intern!(py, "directionSequenceParameters"),
                        td,
                        &ws.direction_sequence_params,
                    )?;
                }
                if let Some(tf) = ws.type_of_frequency_sequence {
                    set_spectra_seq_items(
                        &d,
                        py,
                        intern!(py, "typeOfWaveFrequencySequence"),
                        intern!(py, "numberOfWaveFrequencySequenceParameters"),
                        intern!(py, "scaleFactorOfWaveFrequencySequenceParameter"),
                        intern!(py, "scaledValueOfWaveFrequencySequenceParameter"),
                        intern!(py, "frequencySequenceParameters"),
                        tf,
                        &ws.frequency_sequence_params,
                    )?;
                }
            }
            SpecializedPdtInfo::WavePeriodRange(wp) => {
                d.set_item(
                    intern!(py, "typeOfWavePeriodInterval"),
                    wp.type_of_wave_period_interval,
                )?;
                if let Some(v) = wp.lower_wave_period_limit {
                    d.set_item(intern!(py, "lowerWavePeriodLimit"), v)?;
                }
                if let Some(v) = wp.upper_wave_period_limit {
                    d.set_item(intern!(py, "upperWavePeriodLimit"), v)?;
                }
            }
            SpecializedPdtInfo::ReferencePeriod(rp) => {
                d.set_item(
                    intern!(py, "typeOfReferenceDataset"),
                    rp.type_of_reference_dataset,
                )?;
                d.set_item(
                    intern!(py, "typeOfRelationToReferenceDataset"),
                    rp.type_of_relation_to_reference_dataset,
                )?;
                d.set_item(
                    intern!(py, "numberOfAdditionalParametersForReferencePeriod"),
                    rp.number_of_additional_parameters,
                )?;
                if let Some(v) = rp.year_of_start {
                    d.set_item(intern!(py, "yearOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.month_of_start {
                    d.set_item(intern!(py, "monthOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.day_of_start {
                    d.set_item(intern!(py, "dayOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.hour_of_start {
                    d.set_item(intern!(py, "hourOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.minute_of_start {
                    d.set_item(intern!(py, "minuteOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.second_of_start {
                    d.set_item(intern!(py, "secondOfStartOfReferencePeriod"), v)?;
                }
                if let Some(v) = rp.start_date {
                    d.set_item(intern!(py, "startDateOfReferencePeriod"), v)?;
                }
                d.set_item(
                    intern!(py, "sampleSizeOfReferencePeriod"),
                    rp.sample_size_of_reference_period,
                )?;
                d.set_item(
                    intern!(py, "numberOfReferencePeriodTimeRanges"),
                    rp.number_of_reference_period_time_ranges,
                )?;
                if rp.time_ranges.len() == 1 {
                    let tr = rp.time_ranges[0];
                    d.set_item(
                        intern!(
                            py,
                            "typeOfStatisticalProcessingForTimeRangeForReferencePeriod"
                        ),
                        tr.type_of_statistical_processing,
                    )?;
                    d.set_item(
                        intern!(py, "indicatorOfUnitForTimeRangeForReferencePeriod"),
                        tr.indicator_of_unit_for_time_range,
                    )?;
                    d.set_item(
                        intern!(py, "lengthOfTimeRangeForReferencePeriod"),
                        tr.length_of_time_range,
                    )?;
                } else if !rp.time_ranges.is_empty() {
                    d.set_item(
                        intern!(
                            py,
                            "typeOfStatisticalProcessingForTimeRangeForReferencePeriod"
                        ),
                        PyList::new(
                            py,
                            rp.time_ranges
                                .iter()
                                .map(|tr| tr.type_of_statistical_processing),
                        )?,
                    )?;
                    d.set_item(
                        intern!(py, "indicatorOfUnitForTimeRangeForReferencePeriod"),
                        PyList::new(
                            py,
                            rp.time_ranges
                                .iter()
                                .map(|tr| tr.indicator_of_unit_for_time_range),
                        )?,
                    )?;
                    d.set_item(
                        intern!(py, "lengthOfTimeRangeForReferencePeriod"),
                        PyList::new(py, rp.time_ranges.iter().map(|tr| tr.length_of_time_range))?,
                    )?;
                }
            }
        }
    }
    if let Some(v) = meta.number {
        d.set_item(intern!(py, "number"), v)?;
    }
    if let Some(v) = meta.total_number {
        d.set_item(intern!(py, "totalNumber"), v)?;
    }
    if let Some(v) = meta.direction_number {
        d.set_item(intern!(py, "directionNumber"), v)?;
    }
    if let Some(v) = meta.frequency_number {
        d.set_item(intern!(py, "frequencyNumber"), v)?;
    }
    if let Some(v) = meta.number_of_directions {
        d.set_item(intern!(py, "numberOfDirections"), v)?;
    }
    if let Some(v) = meta.number_of_frequencies {
        d.set_item(intern!(py, "numberOfFrequencies"), v)?;
    }
    if let Some(c) = cache {
        c.prev = Some((meta, d.clone()));
    }
    Ok(d)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeyCast {
    None,
    Float,
    Int,
    Str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeKey {
    ComputedTime,
    ComputedStep,
    ComputedStepUnits,
    ComputedValidTime,
    Edition,
    TablesVersion,
    Table2Version,
    LocalTablesVersion,
    SignificanceOfReferenceTime,
    ProductionStatusOfProcessedData,
    TypeOfProcessedData,
    GeneratingProcessIdentifier,
    BackgroundProcess,
    TypeOfGeneratingProcess,
    MissingValueManagementUsed,
    PrimaryMissingValueSubstitute,
    SecondaryMissingValueSubstitute,
    NumberOfCodedValues,
    PlPresent,
    PvPresent,
    StepRange,
    Centre,
    CentreDescription,
    SubCentre,
    ParamId,
    Discipline,
    ParameterCategory,
    ParameterNumber,
    IndicatorOfParameter,
    ShortName,
    Param,
    Name,
    Units,
    CfName,
    CfVarName,
    TypeOfLevel,
    Level,
    TopLevel,
    BottomLevel,
    StepUnits,
    StepType,
    DataDate,
    DataTime,
    StartStep,
    EndStep,
    ValidityDate,
    ValidityTime,
    DataType,
    GridDefinitionDescription,
    Mtg2Switch,
    DatasetForLocal,
    GridType,
    PackingType,
    BitsPerValue,
    DataRepresentationTemplateNumber,
    Precision,
    NumberOfPoints,
    MissingValue,
    BitmapPresent,
    NumberOfMissing,
    Nv,
    Md5GridSection,
    ResolutionAndComponentFlags,
    IDirectionIncrementGiven,
    JDirectionIncrementGiven,
    UvRelativeToGrid,
    IScansNegatively,
    JScansPositively,
    JPointsAreConsecutive,
    AlternativeRowScanning,
    MsgOffset,
    MsgLen,
    SubIndex,
    Ni,
    Nj,
    N,
    Nside,
    OrderingConvention,
    GridPointPosition,
    Pl,
    Pv,
    J,
    K,
    M,
    LatFirst,
    LatLast,
    LonFirst,
    LonLast,
    Di,
    Dj,
    AngleOfRotation,
    LatSouthPole,
    LonSouthPole,
    Lad,
    Lov,
    Latin1,
    Latin2,
    DxMetres,
    DyMetres,
    DiMetres,
    DjMetres,
    ProjectionCentreFlag,
    Number,
    TotalNumber,
    DirectionNumber,
    FrequencyNumber,
    NumberOfDirections,
    NumberOfFrequencies,
    Nlev,
    NumberOfVGridUsed,
    UuidOfVGrid,
    UuidOfHGrid,
    NumberOfGridUsed,
    NumberOfGridInReference,
    StretchingFactor,
    LatStretchingPole,
    LonStretchingPole,
    StandardParallel,
    CentralLongitude,
    Lap,
    Lop,
    Xp,
    Yp,
    OrientationOfGrid,
    Nr,
    Xo,
    Yo,
    SpaceViewDx,
    SpaceViewDy,
    LaR,
    LoR,
    LatReferencePoint,
    LonReferencePoint,
    ScaleFactorAtReferencePoint,
    FalseEasting,
    FalseNorthing,
    X1InGridLengths,
    Y1InGridLengths,
    X2InGridLengths,
    Y2InGridLengths,
    SatelliteSeries,
    SatelliteNumber,
    InstrumentType,
    NumberOfSpectralBands,
    CentralWavelengthUm,
    LocalDefinitionNumber,
    MarsClass,
    MarsType,
    MarsStream,
    ExperimentVersionNumber,
    SuiteName,
    Generation,
    SystemNumber,
    MethodNumber,
    ChannelNumber,
    VerifyingMonth,
    ForecastMonth,
    PartitionTable,
    PartitionNumber,
    NumberOfPartitions,
    TileClassification,
    TileIndex,
    AttributeOfTile,
    ConstituentType,
    AerosolType,
    YearOfModelVersion,
    MonthOfModelVersion,
    DayOfModelVersion,
    InputProcessIdentifier,
    InputOriginatingCentre,
    TypeOfPostProcessing,
    TotalNumberOfQuantiles,
    QuantileValue,
    NumberOfCategories,
    ClusterIdentifier,
    DerivedForecast,
    LocalTimeMethod,
    Nb,
    RadarNr,
    LatCentre,
    LonCentre,
    DxRadar,
    DstartRadar,
    Nux,
    Ncx,
    Nuy,
    Ncy,
    BiFourierN,
    BiFourierM,
    BiFourierTruncType,
    N2,
    N3,
    Nd,
    NumberOfHorizontalPoints,
    NumberOfVerticalPoints,
    NumberOfTimeSteps,
    GridName,
    UnstructuredGridType,
    UnstructuredGridSubtype,
    PdtSupported,
    CalendarIdPresent,
    CalendarIdentificationTemplateNumber,
    TypeOfCalendar,
    PaleontologicalOffset,
    CentreLatitude,
    CentreLongitude,
    NcepDi,
    NcepDj,
    LatitudeOfGridPoints,
    LongitudeOfGridPoints,
}

#[derive(Clone, Copy, Debug)]
struct KeySpec {
    key: NativeKey,
    cast: KeyCast,
}

fn compile_key_spec(item: &str) -> Option<KeySpec> {
    let (key_name, key_type_text) = match item.split_once(':') {
        Some((k, t)) => (k, t),
        None => (item, ""),
    };
    let cast = match key_type_text {
        "" => KeyCast::None,
        "float" => KeyCast::Float,
        "int" => KeyCast::Int,
        "str" => KeyCast::Str,
        _ => return None,
    };

    if cast == KeyCast::None {
        match key_name {
            "time" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedTime,
                    cast,
                });
            }
            "step" | "endStep" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedStep,
                    cast,
                });
            }
            "stepUnits" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedStepUnits,
                    cast,
                });
            }
            "valid_time" => {
                return Some(KeySpec {
                    key: NativeKey::ComputedValidTime,
                    cast,
                });
            }
            _ => {}
        }
    }

    let (key, is_float_field, is_list_field) = match key_name {
        "edition" | "editionNumber" => (NativeKey::Edition, false, false),
        "stepRange" => (NativeKey::StepRange, false, false),
        "tablesVersion" => (NativeKey::TablesVersion, false, false),
        "table2Version" | "gribTablesVersionNo" => (NativeKey::Table2Version, false, false),
        "localTablesVersion" => (NativeKey::LocalTablesVersion, false, false),
        "significanceOfReferenceTime" => (NativeKey::SignificanceOfReferenceTime, false, false),
        "productionStatusOfProcessedData" => {
            (NativeKey::ProductionStatusOfProcessedData, false, false)
        }
        "typeOfProcessedData" => (NativeKey::TypeOfProcessedData, false, false),
        "generatingProcessIdentifier" => (NativeKey::GeneratingProcessIdentifier, false, false),
        "backgroundProcess" => (NativeKey::BackgroundProcess, false, false),
        "typeOfGeneratingProcess" => (NativeKey::TypeOfGeneratingProcess, false, false),
        "missingValueManagementUsed" => (NativeKey::MissingValueManagementUsed, false, false),
        "primaryMissingValueSubstitute" => (NativeKey::PrimaryMissingValueSubstitute, true, false),
        "secondaryMissingValueSubstitute" => {
            (NativeKey::SecondaryMissingValueSubstitute, true, false)
        }
        "numberOfCodedValues" => (NativeKey::NumberOfCodedValues, false, false),
        "PLPresent" => (NativeKey::PlPresent, false, false),
        "PVPresent" => (NativeKey::PvPresent, false, false),
        "centre" => (NativeKey::Centre, false, false),
        "centreDescription" => (NativeKey::CentreDescription, false, false),
        "subCentre" => (NativeKey::SubCentre, false, false),
        "paramId" => (NativeKey::ParamId, false, false),
        "discipline" => (NativeKey::Discipline, false, false),
        "parameterCategory" => (NativeKey::ParameterCategory, false, false),
        "parameterNumber" => (NativeKey::ParameterNumber, false, false),
        "indicatorOfParameter" => (NativeKey::IndicatorOfParameter, false, false),
        "shortName" => (NativeKey::ShortName, false, false),
        "param" => (NativeKey::Param, false, false),
        "name" => (NativeKey::Name, false, false),
        "units" => (NativeKey::Units, false, false),
        "cfName" => (NativeKey::CfName, false, false),
        "cfVarName" => (NativeKey::CfVarName, false, false),
        "typeOfLevel" | "levtype" => (NativeKey::TypeOfLevel, false, false),
        "level" | "levelist" => (NativeKey::Level, true, false),
        "topLevel" => (NativeKey::TopLevel, true, false),
        "bottomLevel" => (NativeKey::BottomLevel, true, false),
        "stepUnits" => (NativeKey::StepUnits, false, false),
        "stepType" => (NativeKey::StepType, false, false),
        "dataDate" | "date" => (NativeKey::DataDate, false, false),
        "dataTime" => (NativeKey::DataTime, false, false),
        "startStep" => (NativeKey::StartStep, false, false),
        "endStep" => (NativeKey::EndStep, false, false),
        "validityDate" => (NativeKey::ValidityDate, false, false),
        "validityTime" => (NativeKey::ValidityTime, false, false),
        "dataType" => (NativeKey::DataType, false, false),
        "gridDefinitionDescription" => (NativeKey::GridDefinitionDescription, false, false),
        "MTG2Switch" => (NativeKey::Mtg2Switch, false, false),
        "datasetForLocal" => (NativeKey::DatasetForLocal, false, false),
        "gridType" => (NativeKey::GridType, false, false),
        "packingType" => (NativeKey::PackingType, false, false),
        "bitsPerValue" => (NativeKey::BitsPerValue, false, false),
        "dataRepresentationTemplateNumber" => {
            (NativeKey::DataRepresentationTemplateNumber, false, false)
        }
        "precision" => (NativeKey::Precision, false, false),
        "numberOfPoints" => (NativeKey::NumberOfPoints, false, false),
        "missingValue" => (NativeKey::MissingValue, true, false),
        "bitmapPresent" => (NativeKey::BitmapPresent, false, false),
        "numberOfMissing" => (NativeKey::NumberOfMissing, false, false),
        "NV" => (NativeKey::Nv, false, false),
        "md5GridSection" => (NativeKey::Md5GridSection, false, false),
        "resolutionAndComponentFlags" => (NativeKey::ResolutionAndComponentFlags, false, false),
        "iDirectionIncrementGiven" => (NativeKey::IDirectionIncrementGiven, false, false),
        "jDirectionIncrementGiven" => (NativeKey::JDirectionIncrementGiven, false, false),
        "uvRelativeToGrid" => (NativeKey::UvRelativeToGrid, false, false),
        "iScansNegatively" => (NativeKey::IScansNegatively, false, false),
        "jScansPositively" => (NativeKey::JScansPositively, false, false),
        "jPointsAreConsecutive" => (NativeKey::JPointsAreConsecutive, false, false),
        "alternativeRowScanning" => (NativeKey::AlternativeRowScanning, false, false),
        "msgOffset" => (NativeKey::MsgOffset, false, false),
        "msgLen" => (NativeKey::MsgLen, false, false),
        "subIndex" => (NativeKey::SubIndex, false, false),
        "Ni" | "Nx" => (NativeKey::Ni, false, false),
        "Nj" | "Ny" => (NativeKey::Nj, false, false),
        "N" => (NativeKey::N, false, false),
        "Nside" => (NativeKey::Nside, false, false),
        "orderingConvention" => (NativeKey::OrderingConvention, false, false),
        "gridPointPosition" => (NativeKey::GridPointPosition, false, false),
        "pl" => (NativeKey::Pl, false, true),
        "pv" => (NativeKey::Pv, false, true),
        "J" | "pentagonalResolutionParameterJ" => (NativeKey::J, false, false),
        "K" | "pentagonalResolutionParameterK" => (NativeKey::K, false, false),
        "M" | "pentagonalResolutionParameterM" => (NativeKey::M, false, false),
        "latitudeOfFirstGridPointInDegrees" => (NativeKey::LatFirst, true, false),
        "latitudeOfLastGridPointInDegrees" => (NativeKey::LatLast, true, false),
        "longitudeOfFirstGridPointInDegrees" => (NativeKey::LonFirst, true, false),
        "longitudeOfLastGridPointInDegrees" => (NativeKey::LonLast, true, false),
        "iDirectionIncrementInDegrees" => (NativeKey::Di, true, false),
        "jDirectionIncrementInDegrees" => (NativeKey::Dj, true, false),
        "angleOfRotationInDegrees" => (NativeKey::AngleOfRotation, true, false),
        "latitudeOfSouthernPoleInDegrees" => (NativeKey::LatSouthPole, true, false),
        "longitudeOfSouthernPoleInDegrees" => (NativeKey::LonSouthPole, true, false),
        "LaDInDegrees" => (NativeKey::Lad, true, false),
        "LoVInDegrees" => (NativeKey::Lov, true, false),
        "Latin1InDegrees" => (NativeKey::Latin1, true, false),
        "Latin2InDegrees" => (NativeKey::Latin2, true, false),
        "DxInMetres" => (NativeKey::DxMetres, true, false),
        "DyInMetres" => (NativeKey::DyMetres, true, false),
        "DiInMetres" => (NativeKey::DiMetres, true, false),
        "DjInMetres" => (NativeKey::DjMetres, true, false),
        "projectionCentreFlag" => (NativeKey::ProjectionCentreFlag, false, false),
        "number" => (NativeKey::Number, false, false),
        "totalNumber" => (NativeKey::TotalNumber, false, false),
        "directionNumber" => (NativeKey::DirectionNumber, false, false),
        "frequencyNumber" => (NativeKey::FrequencyNumber, false, false),
        "numberOfDirections" => (NativeKey::NumberOfDirections, false, false),
        "numberOfFrequencies" => (NativeKey::NumberOfFrequencies, false, false),
        "nlev" => (NativeKey::Nlev, true, false),
        "numberOfVGridUsed" => (NativeKey::NumberOfVGridUsed, true, false),
        "uuidOfVGrid" => (NativeKey::UuidOfVGrid, false, false),
        "uuidOfHGrid" => (NativeKey::UuidOfHGrid, false, false),
        "numberOfGridUsed" => (NativeKey::NumberOfGridUsed, false, false),
        "numberOfGridInReference" => (NativeKey::NumberOfGridInReference, false, false),
        "stretchingFactor" => (NativeKey::StretchingFactor, true, false),
        "latitudeOfStretchingPoleInDegrees" => (NativeKey::LatStretchingPole, true, false),
        "longitudeOfStretchingPoleInDegrees" => (NativeKey::LonStretchingPole, true, false),
        "standardParallelInDegrees" => (NativeKey::StandardParallel, true, false),
        "centralLongitudeInDegrees" => (NativeKey::CentralLongitude, true, false),
        "LapInDegrees" | "latitudeOfSubSatellitePointInDegrees" => (NativeKey::Lap, true, false),
        "LopInDegrees" | "longitudeOfSubSatellitePointInDegrees" => (NativeKey::Lop, true, false),
        "XpInGridLengths" => (NativeKey::Xp, true, false),
        "YpInGridLengths" => (NativeKey::Yp, true, false),
        "orientationOfTheGridInDegrees" => (NativeKey::OrientationOfGrid, true, false),
        "NrInRadiusOfEarth" => (NativeKey::Nr, true, false),
        "Xo" => (NativeKey::Xo, false, false),
        "Yo" => (NativeKey::Yo, false, false),
        "dx" => (NativeKey::SpaceViewDx, false, false),
        "dy" => (NativeKey::SpaceViewDy, false, false),
        "LaR" => (NativeKey::LaR, false, false),
        "LoR" => (NativeKey::LoR, false, false),
        "latitudeOfReferencePointInDegrees" => (NativeKey::LatReferencePoint, true, false),
        "longitudeOfReferencePointInDegrees" => (NativeKey::LonReferencePoint, true, false),
        "scaleFactorAtReferencePoint" => (NativeKey::ScaleFactorAtReferencePoint, true, false),
        "XRInMetres" => (NativeKey::FalseEasting, true, false),
        "YRInMetres" => (NativeKey::FalseNorthing, true, false),
        "X1InGridLengths" => (NativeKey::X1InGridLengths, true, false),
        "Y1InGridLengths" => (NativeKey::Y1InGridLengths, true, false),
        "X2InGridLengths" => (NativeKey::X2InGridLengths, true, false),
        "Y2InGridLengths" => (NativeKey::Y2InGridLengths, true, false),
        "satelliteSeries" => (NativeKey::SatelliteSeries, false, false),
        "satelliteNumber" => (NativeKey::SatelliteNumber, false, false),
        "instrumentType" => (NativeKey::InstrumentType, false, false),
        "NB" | "numberOfSpectralBands" => (NativeKey::NumberOfSpectralBands, false, false),
        "centralWavelengthInMicrometres" => (NativeKey::CentralWavelengthUm, true, false),
        "localDefinitionNumber" => (NativeKey::LocalDefinitionNumber, false, false),
        "marsClass" => (NativeKey::MarsClass, false, false),
        "marsType" => (NativeKey::MarsType, false, false),
        "marsStream" => (NativeKey::MarsStream, false, false),
        "experimentVersionNumber" => (NativeKey::ExperimentVersionNumber, false, false),
        "suiteName" => (NativeKey::SuiteName, false, false),
        "generation" => (NativeKey::Generation, false, false),
        "systemNumber" => (NativeKey::SystemNumber, false, false),
        "methodNumber" => (NativeKey::MethodNumber, false, false),
        "channelNumber" => (NativeKey::ChannelNumber, false, false),
        "verifyingMonth" => (NativeKey::VerifyingMonth, false, false),
        "forecastMonth" => (NativeKey::ForecastMonth, false, false),
        "partitionTable" => (NativeKey::PartitionTable, false, false),
        "partitionNumber" => (NativeKey::PartitionNumber, false, false),
        "numberOfPartitions" => (NativeKey::NumberOfPartitions, false, false),
        "tileClassification" => (NativeKey::TileClassification, false, false),
        "tileIndex" => (NativeKey::TileIndex, false, false),
        "attributeOfTile" => (NativeKey::AttributeOfTile, false, false),
        "constituentType" => (NativeKey::ConstituentType, false, false),
        "aerosolType" => (NativeKey::AerosolType, false, false),
        "YearOfModelVersion" => (NativeKey::YearOfModelVersion, false, false),
        "MonthOfModelVersion" => (NativeKey::MonthOfModelVersion, false, false),
        "DayOfModelVersion" => (NativeKey::DayOfModelVersion, false, false),
        "inputProcessIdentifier" => (NativeKey::InputProcessIdentifier, false, false),
        "inputOriginatingCentre" => (NativeKey::InputOriginatingCentre, false, false),
        "typeOfPostProcessing" => (NativeKey::TypeOfPostProcessing, false, false),
        "totalNumberOfQuantiles" => (NativeKey::TotalNumberOfQuantiles, false, false),
        "quantileValue" => (NativeKey::QuantileValue, false, false),
        "numberOfCategories" => (NativeKey::NumberOfCategories, false, false),
        "clusterIdentifier" => (NativeKey::ClusterIdentifier, false, false),
        "derivedForecast" => (NativeKey::DerivedForecast, false, false),
        "localTimeMethod" => (NativeKey::LocalTimeMethod, false, false),
        "Nb" | "numberOfDataBinsAlongRadials" => (NativeKey::Nb, false, false),
        "Nr" | "numberOfRadials" => (NativeKey::RadarNr, false, false),
        "latitudeOfCentrePointInDegrees" => (NativeKey::LatCentre, true, false),
        "longitudeOfCentrePointInDegrees" => (NativeKey::LonCentre, true, false),
        "Dx" | "spacingOfBinsAlongRadials" => (NativeKey::DxRadar, true, false),
        "Dstart" | "offsetFromOriginToInnerBound" => (NativeKey::DstartRadar, true, false),
        "Nux" => (NativeKey::Nux, false, false),
        "Ncx" => (NativeKey::Ncx, false, false),
        "Nuy" => (NativeKey::Nuy, false, false),
        "Ncy" => (NativeKey::Ncy, false, false),
        "biFourierResolutionParameterN" => (NativeKey::BiFourierN, false, false),
        "biFourierResolutionParameterM" => (NativeKey::BiFourierM, false, false),
        "biFourierTruncationType" => (NativeKey::BiFourierTruncType, false, false),
        "n2" => (NativeKey::N2, false, false),
        "n3" => (NativeKey::N3, false, false),
        "nd" => (NativeKey::Nd, false, false),
        "numberOfHorizontalPoints" => (NativeKey::NumberOfHorizontalPoints, false, false),
        "numberOfVerticalPoints" => (NativeKey::NumberOfVerticalPoints, false, false),
        "numberOfTimeSteps" => (NativeKey::NumberOfTimeSteps, false, false),
        "gridName" => (NativeKey::GridName, false, false),
        "unstructuredGridType" => (NativeKey::UnstructuredGridType, false, false),
        "unstructuredGridSubtype" => (NativeKey::UnstructuredGridSubtype, false, false),
        "pdtSupported" => (NativeKey::PdtSupported, false, false),
        "calendarIdPresent" => (NativeKey::CalendarIdPresent, false, false),
        "calendarIdentificationTemplateNumber" => (
            NativeKey::CalendarIdentificationTemplateNumber,
            false,
            false,
        ),
        "typeOfCalendar" => (NativeKey::TypeOfCalendar, false, false),
        "paleontologicalOffset" => (NativeKey::PaleontologicalOffset, false, false),
        "centreLatitudeInDegrees" => (NativeKey::CentreLatitude, true, false),
        "centreLongitudeInDegrees" => (NativeKey::CentreLongitude, true, false),
        "Di" => (NativeKey::NcepDi, false, false),
        "Dj" => (NativeKey::NcepDj, false, false),
        "latitudeOfGridPoints" => (NativeKey::LatitudeOfGridPoints, false, false),
        "longitudeOfGridPoints" => (NativeKey::LongitudeOfGridPoints, false, false),
        _ => return None,
    };

    if is_list_field && cast != KeyCast::None {
        return None;
    }
    if is_float_field && cast == KeyCast::Str {
        return None;
    }
    Some(KeySpec { key, cast })
}

#[inline]
fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

fn from_grib_date_time(date: i64, time: i64) -> Option<i64> {
    if date <= 0 || time < 0 {
        return None;
    }
    let hour = time / 100;
    let minute = time % 100;
    let year = date / 10000;
    let month = (date / 100) % 100;
    let day = date % 100;
    if !(1..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || !(1..=days_in_month(year, month)).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
    {
        return None;
    }
    Some(days_from_civil(year, month, day) * 86400 + hour * 3600 + minute * 60)
}

fn from_grib_step(step: &StepValue, step_unit: i64) -> Option<f64> {
    match step {
        StepValue::Int(raw) => {
            let to_sec = step_unit_to_seconds(step_unit)?;
            Some((*raw as i128 * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Text(s) => {
            let mut text = s.trim();
            if text.is_empty() || text == "unavailable" {
                return None;
            }
            if let Some(first_ch) = text.chars().next() {
                let rest = &text[first_ch.len_utf8()..];
                if let Some(pos) = rest.rfind('-') {
                    text = &rest[pos + 1..];
                }
            }
            let last = text.chars().last()?;
            let suffix_sec = match last {
                's' => Some(1.0_f64),
                'm' => Some(60.0_f64),
                'h' => Some(3600.0_f64),
                'D' | 'd' => Some(86400.0_f64),
                _ => None,
            };
            if let Some(unit_sec) = suffix_sec {
                let num: f64 = text[..text.len() - last.len_utf8()].trim().parse().ok()?;
                if !num.is_finite() {
                    return None;
                }
                return Some(num * unit_sec / 3600.0);
            }
            let to_sec = step_unit_to_seconds(step_unit)?;
            let num: i128 = text.trim().parse().ok()?;
            Some((num * i128::from(to_sec)) as f64 / 3600.0)
        }
        StepValue::Unavailable => None,
    }
}

enum RawVal<'a> {
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    U8List(&'a [u8]),
    U32List(&'a Arc<[u32]>),
    F64List(&'a Arc<[f64]>),
}

impl<'a> RawVal<'a> {
    fn undef() -> Self {
        Self::Str(Cow::Borrowed("undef"))
    }
}

fn eval_step_value<'a>(step: &'a StepValue, cast: KeyCast) -> RawVal<'a> {
    match step {
        StepValue::Int(v) => match cast {
            KeyCast::None | KeyCast::Int => RawVal::Int(*v),
            KeyCast::Float => RawVal::Float(*v as f64),
            KeyCast::Str => RawVal::Str(Cow::Owned(v.to_string())),
        },
        StepValue::Text(s) => match cast {
            KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed(s)),
            KeyCast::Int => match s.trim().parse::<i64>() {
                Ok(v) => RawVal::Int(v),
                Err(_) => RawVal::undef(),
            },
            KeyCast::Float => match s.trim().parse::<f64>() {
                Ok(v) if v.is_finite() => RawVal::Float(v),
                _ => RawVal::undef(),
            },
        },
        StepValue::Unavailable => match cast {
            KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed("unavailable")),
            KeyCast::Int | KeyCast::Float => RawVal::undef(),
        },
    }
}

#[inline]
fn apply_cast_int<'a>(v: i64, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Int => RawVal::Int(v),
        KeyCast::Float => RawVal::Float(v as f64),
        KeyCast::Str => RawVal::Str(Cow::Owned(v.to_string())),
    }
}

#[inline]
fn apply_cast_opt_int<'a>(opt: Option<i64>, cast: KeyCast) -> RawVal<'a> {
    match opt {
        Some(v) => apply_cast_int(v, cast),
        None => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_f64<'a>(v: f64, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Float => RawVal::Float(v),
        KeyCast::Int => {
            if !v.is_finite() || v < -9223372036854775808.0_f64 || v >= 9223372036854775808.0_f64 {
                RawVal::undef()
            } else {
                RawVal::Int(v.trunc() as i64)
            }
        }
        KeyCast::Str => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_opt_f64<'a>(opt: Option<f64>, cast: KeyCast) -> RawVal<'a> {
    match opt {
        Some(v) => apply_cast_f64(v, cast),
        None => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_opt_str<'a>(opt: Option<&'a str>, cast: KeyCast) -> RawVal<'a> {
    match opt {
        Some(s) => apply_cast_str(s, cast),
        None => RawVal::undef(),
    }
}

#[inline]
fn apply_cast_str<'a>(s: &'a str, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Borrowed(s)),
        KeyCast::Int => match s.trim().parse::<i64>() {
            Ok(v) => RawVal::Int(v),
            Err(_) => RawVal::undef(),
        },
        KeyCast::Float => match s.trim().parse::<f64>() {
            Ok(v) => RawVal::Float(v),
            Err(_) => RawVal::undef(),
        },
    }
}

#[inline]
fn apply_cast_str_owned<'a>(s: String, cast: KeyCast) -> RawVal<'a> {
    match cast {
        KeyCast::None | KeyCast::Str => RawVal::Str(Cow::Owned(s)),
        KeyCast::Int => match s.trim().parse::<i64>() {
            Ok(v) => RawVal::Int(v),
            Err(_) => RawVal::undef(),
        },
        KeyCast::Float => match s.trim().parse::<f64>() {
            Ok(v) => RawVal::Float(v),
            Err(_) => RawVal::undef(),
        },
    }
}

fn eval_key<'a>(
    meta: &'a SubmessageMeta,
    spec: KeySpec,
    lazy_ctx: Option<(&GribFile, usize)>,
) -> RawVal<'a> {
    let m = &meta.resolved;
    let g = &meta.grid;
    match spec.key {
        NativeKey::ComputedTime => match from_grib_date_time(m.data_date, m.data_time) {
            Some(v) => RawVal::Int(v),
            None => RawVal::undef(),
        },
        NativeKey::ComputedStep => match from_grib_step(&m.end_step, m.step_units) {
            Some(v) => RawVal::Float(v),
            None => RawVal::undef(),
        },
        NativeKey::ComputedStepUnits => RawVal::Int(1),
        NativeKey::ComputedValidTime => {
            match from_grib_date_time(m.validity_date, m.validity_time) {
                Some(v) => RawVal::Int(v),
                None => RawVal::undef(),
            }
        }
        NativeKey::Edition => apply_cast_int(i64::from(m.edition), spec.cast),
        NativeKey::StepRange => {
            apply_cast_str_owned(format_step_range(&m.start_step, &m.end_step), spec.cast)
        }
        NativeKey::TablesVersion => {
            apply_cast_opt_int(meta.tables_version.map(i64::from), spec.cast)
        }
        NativeKey::Table2Version => {
            apply_cast_opt_int(meta.table2_version.map(i64::from), spec.cast)
        }
        NativeKey::LocalTablesVersion => {
            apply_cast_opt_int(meta.local_tables_version.map(i64::from), spec.cast)
        }
        NativeKey::SignificanceOfReferenceTime => apply_cast_opt_int(
            meta.significance_of_reference_time.map(i64::from),
            spec.cast,
        ),
        NativeKey::ProductionStatusOfProcessedData => {
            apply_cast_opt_int(meta.production_status.map(i64::from), spec.cast)
        }
        NativeKey::TypeOfProcessedData => match meta.type_of_processed_data {
            None => RawVal::undef(),
            Some(c) => match spec.cast {
                KeyCast::Int => RawVal::Int(i64::from(c)),
                KeyCast::Float => RawVal::Float(f64::from(c)),
                KeyCast::None | KeyCast::Str => match grib2_type_of_processed_data_abbrev(c) {
                    Some(s) => RawVal::Str(Cow::Borrowed(s)),
                    None => RawVal::Str(Cow::Owned(c.to_string())),
                },
            },
        },
        NativeKey::GeneratingProcessIdentifier => {
            apply_cast_opt_int(meta.generating_process_identifier.map(i64::from), spec.cast)
        }
        NativeKey::BackgroundProcess => {
            apply_cast_opt_int(meta.background_process.map(i64::from), spec.cast)
        }
        NativeKey::TypeOfGeneratingProcess => {
            apply_cast_opt_int(meta.type_of_generating_process.map(i64::from), spec.cast)
        }
        NativeKey::MissingValueManagementUsed => {
            apply_cast_opt_int(meta.missing_value_management_used.map(i64::from), spec.cast)
        }
        NativeKey::PrimaryMissingValueSubstitute => {
            apply_cast_opt_f64(meta.primary_missing_value_substitute, spec.cast)
        }
        NativeKey::SecondaryMissingValueSubstitute => {
            apply_cast_opt_f64(meta.secondary_missing_value_substitute, spec.cast)
        }
        NativeKey::NumberOfCodedValues => apply_cast_int(
            i64::try_from(meta.number_of_coded_values).unwrap_or(0),
            spec.cast,
        ),
        NativeKey::PlPresent => apply_cast_int(i64::from(g.pl.is_some()), spec.cast),
        NativeKey::PvPresent => apply_cast_int(i64::from(meta.pv_present()), spec.cast),
        NativeKey::Centre => apply_cast_str(&m.centre, spec.cast),
        NativeKey::CentreDescription => apply_cast_str(&m.centre_description, spec.cast),
        NativeKey::SubCentre => apply_cast_int(m.sub_centre, spec.cast),
        NativeKey::ParamId => apply_cast_int(m.param_id, spec.cast),
        NativeKey::Discipline => apply_cast_opt_int(m.discipline, spec.cast),
        NativeKey::ParameterCategory => apply_cast_opt_int(m.parameter_category, spec.cast),
        NativeKey::ParameterNumber => apply_cast_opt_int(m.parameter_number, spec.cast),
        NativeKey::IndicatorOfParameter => apply_cast_opt_int(m.indicator_of_parameter, spec.cast),
        NativeKey::ShortName | NativeKey::Param => apply_cast_str(&m.short_name, spec.cast),
        NativeKey::Name => apply_cast_str(&m.name, spec.cast),
        NativeKey::Units => apply_cast_str(&m.units, spec.cast),
        NativeKey::CfName => apply_cast_str(&m.cf_name, spec.cast),
        NativeKey::CfVarName => apply_cast_str(&m.cf_var_name, spec.cast),
        NativeKey::TypeOfLevel => apply_cast_str(&m.type_of_level, spec.cast),
        NativeKey::Level => apply_cast_f64(m.level, spec.cast),
        NativeKey::TopLevel => apply_cast_f64(meta.top_level, spec.cast),
        NativeKey::BottomLevel => apply_cast_f64(meta.bottom_level, spec.cast),
        NativeKey::StepUnits => apply_cast_int(m.step_units, spec.cast),
        NativeKey::StepType => apply_cast_str(&m.step_type, spec.cast),
        NativeKey::DataDate => apply_cast_int(m.data_date, spec.cast),
        NativeKey::DataTime => apply_cast_int(m.data_time, spec.cast),
        NativeKey::StartStep => eval_step_value(&m.start_step, spec.cast),
        NativeKey::EndStep => eval_step_value(&m.end_step, spec.cast),
        NativeKey::ValidityDate => apply_cast_int(m.validity_date, spec.cast),
        NativeKey::ValidityTime => apply_cast_int(m.validity_time, spec.cast),
        NativeKey::DataType => apply_cast_str(&m.data_type, spec.cast),
        NativeKey::GridDefinitionDescription => {
            apply_cast_str(&m.grid_definition_description, spec.cast)
        }
        NativeKey::Mtg2Switch => apply_cast_int(m.mtg2_switch, spec.cast),
        NativeKey::DatasetForLocal => apply_cast_str(&m.dataset_for_local, spec.cast),
        NativeKey::GridType => apply_cast_str(&g.grid_type, spec.cast),
        NativeKey::PackingType => apply_cast_str(&meta.packing_type, spec.cast),
        NativeKey::BitsPerValue => apply_cast_int(i64::from(meta.bits_per_value), spec.cast),
        NativeKey::DataRepresentationTemplateNumber => {
            apply_cast_opt_int(meta.drt_number.map(i64::from), spec.cast)
        }
        NativeKey::Precision => apply_cast_opt_int(meta.ieee_precision.map(i64::from), spec.cast),
        NativeKey::NumberOfPoints => {
            apply_cast_int(i64::try_from(g.number_of_points).unwrap_or(0), spec.cast)
        }
        NativeKey::MissingValue => apply_cast_f64(meta.missing_value, spec.cast),
        NativeKey::BitmapPresent => apply_cast_int(i64::from(meta.bitmap_present), spec.cast),
        NativeKey::NumberOfMissing => {
            let n_missing = if matches!(meta.drt_number, Some(2 | 3))
                && matches!(meta.missing_value_management_used, Some(1 | 2))
            {
                if let Some((gf, file_idx)) = lazy_ctx {
                    let sub = &gf.submessages()[file_idx];
                    exact_number_of_missing(gf.submessage_bytes(file_idx), sub, meta)
                } else {
                    meta.number_of_missing
                }
            } else {
                meta.number_of_missing
            };
            apply_cast_int(i64::try_from(n_missing).unwrap_or(0), spec.cast)
        }
        NativeKey::Nv => apply_cast_int(i64::try_from(g.nv).unwrap_or(0), spec.cast),
        NativeKey::Md5GridSection => apply_cast_str(&meta.md5_grid_section, spec.cast),
        NativeKey::ResolutionAndComponentFlags => {
            apply_cast_opt_int(laea_res_flags(&meta.grid).map(i64::from), spec.cast)
        }
        NativeKey::IDirectionIncrementGiven => apply_cast_opt_int(
            laea_res_flags(&meta.grid).map(|f| i64::from((f & 0x20) != 0)),
            spec.cast,
        ),
        NativeKey::JDirectionIncrementGiven => apply_cast_opt_int(
            laea_res_flags(&meta.grid).map(|f| i64::from((f & 0x10) != 0)),
            spec.cast,
        ),
        NativeKey::UvRelativeToGrid => apply_cast_int(g.uv_relative_to_grid, spec.cast),
        NativeKey::IScansNegatively => apply_cast_int(i64::from(g.i_scans_negatively), spec.cast),
        NativeKey::JScansPositively => apply_cast_int(i64::from(g.j_scans_positively), spec.cast),
        NativeKey::JPointsAreConsecutive => {
            apply_cast_int(i64::from(g.j_points_are_consecutive), spec.cast)
        }
        NativeKey::AlternativeRowScanning => {
            apply_cast_int(i64::from(g.alternative_row_scanning), spec.cast)
        }
        NativeKey::MsgOffset => {
            apply_cast_int(i64::try_from(meta.msg_offset).unwrap_or(0), spec.cast)
        }
        NativeKey::MsgLen => apply_cast_int(i64::try_from(meta.msg_len).unwrap_or(0), spec.cast),
        NativeKey::SubIndex => apply_cast_int(i64::from(meta.sub_index), spec.cast),
        NativeKey::Ni => apply_cast_opt_int(g.ni.map(i64::from), spec.cast),
        NativeKey::Nj => apply_cast_opt_int(g.nj.map(i64::from), spec.cast),
        NativeKey::N => apply_cast_opt_int(g.n.map(i64::from), spec.cast),
        NativeKey::Nside => {
            let nside = if g.grid_type == "healpix" {
                g.n.map(i64::from)
            } else {
                None
            };
            apply_cast_opt_int(nside, spec.cast)
        }
        NativeKey::OrderingConvention => match (&g.ordering_convention, spec.cast) {
            (Some(s), KeyCast::None | KeyCast::Str) => RawVal::Str(Cow::Borrowed(s.as_str())),
            (Some(s), KeyCast::Int) => match s.parse::<i64>() {
                Ok(v) => RawVal::Int(v),
                Err(_) => RawVal::undef(),
            },
            (Some(s), KeyCast::Float) => match s.parse::<f64>() {
                Ok(v) => RawVal::Float(v),
                Err(_) => RawVal::undef(),
            },
            (None, _) => RawVal::undef(),
        },
        NativeKey::GridPointPosition => {
            apply_cast_opt_int(g.grid_point_position.map(i64::from), spec.cast)
        }
        NativeKey::Pl => match &g.pl {
            Some(pl) => RawVal::U32List(pl),
            None => RawVal::undef(),
        },
        NativeKey::Pv => match &meta.pv {
            Some(pv) if meta.pv_present() => RawVal::F64List(pv),
            _ => RawVal::undef(),
        },
        NativeKey::J => apply_cast_opt_int(g.j_param.map(i64::from), spec.cast),
        NativeKey::K => apply_cast_opt_int(g.k_param.map(i64::from), spec.cast),
        NativeKey::M => apply_cast_opt_int(g.m_param.map(i64::from), spec.cast),
        NativeKey::LatFirst => apply_cast_opt_f64(g.lat_first, spec.cast),
        NativeKey::LatLast => apply_cast_opt_f64(g.lat_last, spec.cast),
        NativeKey::LonFirst => apply_cast_opt_f64(g.lon_first, spec.cast),
        NativeKey::LonLast => apply_cast_opt_f64(g.lon_last, spec.cast),
        NativeKey::Di => apply_cast_opt_f64(g.di, spec.cast),
        NativeKey::Dj => apply_cast_opt_f64(g.dj, spec.cast),
        NativeKey::AngleOfRotation => apply_cast_opt_f64(g.angle_of_rotation, spec.cast),
        NativeKey::LatSouthPole => apply_cast_opt_f64(g.lat_south_pole, spec.cast),
        NativeKey::LonSouthPole => apply_cast_opt_f64(g.lon_south_pole, spec.cast),
        NativeKey::Lad => apply_cast_opt_f64(g.lad, spec.cast),
        NativeKey::Lov => apply_cast_opt_f64(g.lov, spec.cast),
        NativeKey::Latin1 => apply_cast_opt_f64(g.latin1, spec.cast),
        NativeKey::Latin2 => apply_cast_opt_f64(g.latin2, spec.cast),
        NativeKey::DxMetres => apply_cast_opt_f64(g.dx_metres, spec.cast),
        NativeKey::DyMetres => apply_cast_opt_f64(g.dy_metres, spec.cast),
        NativeKey::DiMetres => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.di_metres),
                _ if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") => g.dx_metres,
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::DjMetres => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.dj_metres),
                _ if matches!(g.grid_type.as_str(), "mercator" | "mercator_lam") => g.dy_metres,
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::ProjectionCentreFlag => {
            apply_cast_opt_int(g.projection_centre_flag.map(i64::from), spec.cast)
        }
        NativeKey::Number => apply_cast_opt_int(meta.number, spec.cast),
        NativeKey::TotalNumber => apply_cast_opt_int(meta.total_number, spec.cast),
        NativeKey::DirectionNumber => apply_cast_opt_int(meta.direction_number, spec.cast),
        NativeKey::FrequencyNumber => apply_cast_opt_int(meta.frequency_number, spec.cast),
        NativeKey::NumberOfDirections => apply_cast_opt_int(meta.number_of_directions, spec.cast),
        NativeKey::NumberOfFrequencies => apply_cast_opt_int(meta.number_of_frequencies, spec.cast),
        NativeKey::Nlev => {
            apply_cast_opt_f64(meta.gen_vert_height_coords.map(|gv| gv.nlev), spec.cast)
        }
        NativeKey::NumberOfVGridUsed => apply_cast_opt_f64(
            meta.gen_vert_height_coords
                .map(|gv| gv.number_of_vgrid_used),
            spec.cast,
        ),
        NativeKey::UuidOfVGrid => match meta.gen_vert_height_coords.as_ref() {
            Some(gv) => apply_cast_str_owned(gv.uuid_hex(), spec.cast),
            None => RawVal::undef(),
        },
        NativeKey::UuidOfHGrid => match g.projection.as_ref() {
            Some(ProjectionGrid::Unstructured(u)) => apply_cast_str_owned(u.uuid_hex(), spec.cast),
            _ => RawVal::undef(),
        },
        NativeKey::NumberOfGridUsed => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::Unstructured(u)) => Some(i64::from(u.number_of_grid_used)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfGridInReference => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::Unstructured(u)) => {
                    Some(i64::from(u.number_of_grid_in_reference))
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::StretchingFactor => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::StretchedRotated(sr)) if sr.kind.has_stretching() => {
                    Some(sr.stretching_factor)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LatStretchingPole => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::StretchedRotated(sr)) if sr.kind.has_stretching() => {
                    Some(sr.lat_stretching_pole)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LonStretchingPole => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::StretchedRotated(sr)) if sr.kind.has_stretching() => {
                    Some(sr.lon_stretching_pole)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::StandardParallel => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::Laea(l)) => Some(l.standard_parallel),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::CentralLongitude => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::Laea(l)) => Some(l.central_longitude),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Lap => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.lap),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Lop => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.lop),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Xp => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.xp),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Yp => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.yp),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::OrientationOfGrid => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.orientation),
                _ if matches!(
                    g.grid_type.as_str(),
                    "polar_stereographic" | "polar_stereographic_lam"
                ) =>
                {
                    g.orientation_of_grid.or(g.lov)
                }
                _ => g.orientation_of_grid,
            },
            spec.cast,
        ),
        NativeKey::Nr => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(sv.nr),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Xo => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.xo)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Yo => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.yo)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::SpaceViewDx => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.dx)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::SpaceViewDy => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::SpaceView(sv)) => Some(i64::from(sv.dy)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LaR => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => {
                    Some((tm.lat0 * 1_000_000.0).round() as i64)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LoR => apply_cast_opt_int(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => {
                    Some((tm.lon0 * 1_000_000.0).round() as i64)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LatReferencePoint => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.lat0),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LonReferencePoint => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.lon0),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::ScaleFactorAtReferencePoint => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.scale_factor),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::FalseEasting => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.false_easting),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::FalseNorthing => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.false_northing),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::X1InGridLengths => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.x1),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Y1InGridLengths => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.y1),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::X2InGridLengths => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.x2),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Y2InGridLengths => apply_cast_opt_f64(
            match g.projection.as_ref() {
                Some(ProjectionGrid::TransverseMercator(tm)) => Some(tm.y2),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::SatelliteSeries => apply_cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.satellite_series)
                .map(i64::from),
            spec.cast,
        ),
        NativeKey::SatelliteNumber => apply_cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.satellite_number)
                .map(i64::from),
            spec.cast,
        ),
        NativeKey::InstrumentType => apply_cast_opt_int(
            meta.satellite
                .as_ref()
                .and_then(|s| s.instrument_type)
                .map(i64::from),
            spec.cast,
        ),
        NativeKey::NumberOfSpectralBands => {
            apply_cast_opt_int(meta.satellite.as_ref().map(|s| i64::from(s.nb)), spec.cast)
        }
        NativeKey::CentralWavelengthUm => apply_cast_opt_f64(
            meta.satellite
                .as_ref()
                .and_then(|s| s.central_wavelength_um),
            spec.cast,
        ),
        NativeKey::LocalDefinitionNumber => apply_cast_opt_int(
            meta.local.as_ref().and_then(|l| l.local_definition_number),
            spec.cast,
        ),
        NativeKey::MarsClass => match meta.local.as_ref() {
            Some(l) => match l.mars_class.as_deref() {
                Some(s) => apply_cast_str(s, spec.cast),
                None => apply_cast_opt_int(l.mars_class_code, spec.cast),
            },
            None => RawVal::undef(),
        },
        NativeKey::MarsType => match meta.local.as_ref() {
            Some(l) => match l.mars_type.as_deref() {
                Some(s) => apply_cast_str(s, spec.cast),
                None => apply_cast_opt_int(l.mars_type_code, spec.cast),
            },
            None => RawVal::undef(),
        },
        NativeKey::MarsStream => match meta.local.as_ref() {
            Some(l) => match l.mars_stream.as_deref() {
                Some(s) => apply_cast_str(s, spec.cast),
                None => apply_cast_opt_int(l.mars_stream_code, spec.cast),
            },
            None => RawVal::undef(),
        },
        NativeKey::ExperimentVersionNumber => match meta
            .local
            .as_ref()
            .and_then(|l| l.experiment_version_number.as_deref())
        {
            Some(s) => apply_cast_str(s, spec.cast),
            None => RawVal::undef(),
        },
        NativeKey::SuiteName => {
            apply_cast_opt_int(meta.local.as_ref().and_then(|l| l.suite_name), spec.cast)
        }
        NativeKey::Generation => {
            apply_cast_opt_int(meta.local.as_ref().and_then(|l| l.generation), spec.cast)
        }
        NativeKey::SystemNumber => apply_cast_opt_int(
            meta.local
                .as_ref()
                .and_then(|l| l.extension_int("systemNumber")),
            spec.cast,
        ),
        NativeKey::MethodNumber => apply_cast_opt_int(
            meta.local
                .as_ref()
                .and_then(|l| l.extension_int("methodNumber")),
            spec.cast,
        ),
        NativeKey::ChannelNumber => apply_cast_opt_int(
            meta.local
                .as_ref()
                .and_then(|l| l.extension_int("channelNumber")),
            spec.cast,
        ),
        NativeKey::VerifyingMonth => apply_cast_opt_int(
            meta.local
                .as_ref()
                .and_then(|l| l.extension_int("verifyingMonth")),
            spec.cast,
        ),
        NativeKey::ForecastMonth => apply_cast_opt_int(
            meta.local
                .as_ref()
                .and_then(|l| l.extension_int("forecastMonth")),
            spec.cast,
        ),
        NativeKey::PartitionTable => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Partitioned(p)) => Some(i64::from(p.partition_table)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::PartitionNumber => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Partitioned(p)) => Some(i64::from(p.partition_number)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfPartitions => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Partitioned(p)) => Some(i64::from(p.number_of_partitions)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::TileClassification => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Tile(t)) => Some(i64::from(t.tile_classification)),
                Some(SpecializedPdtInfo::GeneralisedTile(gt)) => {
                    Some(i64::from(gt.tile_classification))
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::TileIndex => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Tile(t)) => Some(i64::from(t.tile_index)),
                Some(SpecializedPdtInfo::GeneralisedTile(gt)) => Some(i64::from(gt.tile_index)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::AttributeOfTile => match meta.specialized_pdt.as_ref() {
            Some(SpecializedPdtInfo::Tile(t)) => {
                apply_cast_opt_int(Some(i64::from(t.attribute_of_tile)), spec.cast)
            }
            Some(SpecializedPdtInfo::GeneralisedTile(gt)) => {
                match gt.attributes_of_tile.as_slice() {
                    [single] => apply_cast_opt_int(Some(i64::from(*single)), spec.cast),
                    [] => RawVal::undef(),
                    attrs => RawVal::U8List(attrs),
                }
            }
            _ => RawVal::undef(),
        },
        NativeKey::ConstituentType => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::ChemicalDistribution(cd)) => {
                    Some(i64::from(cd.constituent_type))
                }
                Some(SpecializedPdtInfo::ChemicalSourceSink(cs)) => {
                    Some(i64::from(cs.constituent_type))
                }
                Some(SpecializedPdtInfo::PostProcessed(pp)) => pp
                    .constituent_type
                    .map(i64::from)
                    .or(meta.resolved.constituent_type),
                _ => meta.resolved.constituent_type,
            },
            spec.cast,
        ),
        NativeKey::AerosolType => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::AerosolOptical(ao)) => Some(i64::from(ao.aerosol_type)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::YearOfModelVersion => apply_cast_opt_int(
            meta.specialized_pdt
                .as_ref()
                .and_then(as_reforecast_info)
                .map(|rf| i64::from(rf.year_of_model_version)),
            spec.cast,
        ),
        NativeKey::MonthOfModelVersion => apply_cast_opt_int(
            meta.specialized_pdt
                .as_ref()
                .and_then(as_reforecast_info)
                .map(|rf| i64::from(rf.month_of_model_version)),
            spec.cast,
        ),
        NativeKey::DayOfModelVersion => apply_cast_opt_int(
            meta.specialized_pdt
                .as_ref()
                .and_then(as_reforecast_info)
                .map(|rf| i64::from(rf.day_of_model_version)),
            spec.cast,
        ),
        NativeKey::InputProcessIdentifier => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::PostProcessed(pp)) => {
                    Some(i64::from(pp.input_process_identifier))
                }
                Some(SpecializedPdtInfo::LocalTime(lt)) => {
                    lt.input_process_identifier.map(i64::from)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::InputOriginatingCentre => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::PostProcessed(pp)) => {
                    Some(i64::from(pp.input_originating_centre))
                }
                Some(SpecializedPdtInfo::LocalTime(lt)) => {
                    lt.input_originating_centre.map(i64::from)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::TypeOfPostProcessing => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::PostProcessed(pp)) => {
                    Some(i64::from(pp.type_of_post_processing))
                }
                Some(SpecializedPdtInfo::LocalTime(lt)) => {
                    lt.type_of_post_processing.map(i64::from)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::TotalNumberOfQuantiles => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Quantile(q)) => {
                    Some(i64::from(q.total_number_of_quantiles))
                }
                Some(SpecializedPdtInfo::PostProcessed(pp)) => {
                    pp.total_number_of_quantiles.map(i64::from)
                }
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::QuantileValue => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Quantile(q)) => Some(i64::from(q.quantile_value)),
                Some(SpecializedPdtInfo::PostProcessed(pp)) => pp.quantile_value.map(i64::from),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfCategories => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Categorical(c)) => Some(i64::from(c.number_of_categories)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::ClusterIdentifier => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Cluster(cl)) => Some(i64::from(cl.cluster_identifier)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::DerivedForecast => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::Cluster(cl)) => Some(i64::from(cl.derived_forecast)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LocalTimeMethod => apply_cast_opt_int(
            match meta.specialized_pdt.as_ref() {
                Some(SpecializedPdtInfo::LocalTime(lt)) => Some(i64::from(lt.local_time_method)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Nb => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(i64::from(r.nb)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::RadarNr => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(i64::from(r.nr)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LatCentre => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(r.lat_centre),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LonCentre => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(r.lon_centre),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::DxRadar => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(r.dx_metres),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::DstartRadar => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::AzimuthRange(r)) => Some(r.dstart_metres),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Nux => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::LamSubdomain(lam)) => Some(i64::from(lam.nux)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Ncx => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::LamSubdomain(lam)) => Some(i64::from(lam.ncx)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Nuy => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::LamSubdomain(lam)) => Some(i64::from(lam.nuy)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Ncy => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::LamSubdomain(lam)) => Some(i64::from(lam.ncy)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::BiFourierN => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::BiFourier(bf)) => Some(i64::from(bf.n)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::BiFourierM => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::BiFourier(bf)) => Some(i64::from(bf.m)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::BiFourierTruncType => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::BiFourier(bf)) => Some(i64::from(bf.truncation_type)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::N2 => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Triangular(t)) => Some(i64::from(t.n2)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::N3 => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Triangular(t)) => Some(i64::from(t.n3)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::Nd => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Triangular(t)) => Some(i64::from(t.nd)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfHorizontalPoints => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::CrossSection(cs)) => Some(i64::from(cs.nh)),
                Some(ExtendedGridInfo::Hovmoller(h)) => i64::try_from(h.nh).ok(),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfVerticalPoints => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::CrossSection(cs)) => Some(i64::from(cs.nv)),
                Some(ExtendedGridInfo::TimeSection(ts)) => Some(i64::from(ts.nv)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NumberOfTimeSteps => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Hovmoller(h)) => Some(i64::from(h.nt)),
                Some(ExtendedGridInfo::TimeSection(ts)) => Some(i64::from(ts.nt)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::GridName => apply_cast_opt_str(m.grid_name.as_deref(), spec.cast),
        NativeKey::UnstructuredGridType => {
            apply_cast_opt_str(m.unstructured_grid_type.as_deref(), spec.cast)
        }
        NativeKey::UnstructuredGridSubtype => {
            apply_cast_opt_str(m.unstructured_grid_subtype.as_deref(), spec.cast)
        }
        NativeKey::PdtSupported => apply_cast_int(i64::from(meta.pdt_supported), spec.cast),
        NativeKey::CalendarIdPresent => {
            apply_cast_int(i64::from(meta.calendar_id_present), spec.cast)
        }
        NativeKey::CalendarIdentificationTemplateNumber => apply_cast_opt_int(
            meta.calendar_identification_template_number.map(i64::from),
            spec.cast,
        ),
        NativeKey::TypeOfCalendar => {
            apply_cast_opt_int(meta.type_of_calendar.map(i64::from), spec.cast)
        }
        NativeKey::PaleontologicalOffset => {
            apply_cast_opt_int(meta.paleontological_offset.map(i64::from), spec.cast)
        }
        NativeKey::CentreLatitude => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => Some(n.centre_latitude_deg),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::CentreLongitude => apply_cast_opt_f64(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => Some(n.centre_longitude_deg),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NcepDi => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => n.di.map(i64::from),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::NcepDj => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => n.dj.map(i64::from),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LatitudeOfGridPoints => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => Some(i64::from(n.latitude_of_grid_points)),
                _ => None,
            },
            spec.cast,
        ),
        NativeKey::LongitudeOfGridPoints => apply_cast_opt_int(
            match g.ext.as_deref() {
                Some(ExtendedGridInfo::Ncep32769(n)) => Some(i64::from(n.longitude_of_grid_points)),
                _ => None,
            },
            spec.cast,
        ),
    }
}

fn extract_filter_scalar(obj: &Bound<'_, PyAny>) -> Option<FilterScalarValue> {
    if let Ok(s) = obj.extract::<String>() {
        return Some(FilterScalarValue::Str(s));
    }
    if obj.is_instance_of::<PyBool>() {
        let b = obj.extract::<bool>().ok()?;
        return Some(FilterScalarValue::Int(i64::from(b)));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Some(FilterScalarValue::Int(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Some(FilterScalarValue::Float(f));
    }
    None
}

#[inline]
fn is_mars_slash_key(raw_key: &str) -> bool {
    let base = raw_key.split_once(':').map_or(raw_key, |(k, _)| k);
    matches!(
        base,
        "date"
            | "dataDate"
            | "validityDate"
            | "indexingDate"
            | "monthlyVerificationDate"
            | "level"
            | "levelist"
            | "topLevel"
            | "bottomLevel"
            | "step"
            | "startStep"
            | "endStep"
            | "stepRange"
            | "time"
            | "dataTime"
            | "validityTime"
            | "valid_time"
            | "param"
            | "paramId"
            | "shortName"
            | "levtype"
            | "typeOfLevel"
            | "number"
            | "totalNumber"
            | "edition"
            | "editionNumber"
            | "subCentre"
            | "centre"
            | "marsClass"
            | "marsType"
            | "marsStream"
            | "class"
            | "type"
            | "stream"
            | "expver"
            | "experimentVersionNumber"
            | "dataType"
            | "stepType"
            | "gridType"
            | "packingType"
            | "discipline"
            | "parameterCategory"
            | "parameterNumber"
            | "table2Version"
            | "gribTablesVersionNo"
            | "tablesVersion"
            | "localTablesVersion"
            | "significanceOfReferenceTime"
            | "productionStatusOfProcessedData"
            | "productDefinitionTemplateNumber"
            | "typeOfFirstFixedSurface"
            | "typeOfSecondFixedSurface"
            | "bitsPerValue"
            | "stepUnits"
            | "numberOfPoints"
            | "numberOfMissing"
            | "numberOfCodedValues"
            | "localDefinitionNumber"
            | "msg_index"
            | "count"
    )
}

fn parse_filter_string_for_key(key: &str, s: &str) -> PyResult<Vec<FilterScalarValue>> {
    if s.contains('/') && !is_mars_slash_key(key) {
        return Ok(vec![FilterScalarValue::Str(s.to_string())]);
    }
    parse_mars_value(key, s).map_err(PyValueError::new_err)
}

fn is_python_only_filter_value(val: &Bound<'_, PyAny>) -> PyResult<bool> {
    if val.is_instance_of::<PyList>() || val.is_instance_of::<PyTuple>() {
        for item in val.try_iter()? {
            let elem = item?;
            if elem.extract::<String>().is_err() && extract_filter_scalar(&elem).is_none() {
                return Ok(true);
            }
        }
        return Ok(false);
    }
    if val.extract::<String>().is_ok() || extract_filter_scalar(val).is_some() {
        return Ok(false);
    }
    Ok(true)
}

fn parse_filter_choices_for_key(
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<Vec<FilterScalarValue>> {
    if val.is_instance_of::<PyList>() || val.is_instance_of::<PyTuple>() {
        let mut out = Vec::with_capacity(val.len()?);
        for item in val.try_iter()? {
            let elem = item?;
            if let Ok(s) = elem.extract::<String>() {
                out.extend(parse_filter_string_for_key(key, &s)?);
            } else {
                let scalar = extract_filter_scalar(&elem).ok_or_else(|| {
                    PyValueError::new_err(format!("unsupported filter value for key '{key}'"))
                })?;
                out.push(scalar);
            }
        }
        return Ok(out);
    }
    if let Ok(s) = val.extract::<String>() {
        return parse_filter_string_for_key(key, &s);
    }
    let scalar = extract_filter_scalar(val).ok_or_else(|| {
        PyValueError::new_err(format!("unsupported filter value for key '{key}'"))
    })?;
    Ok(vec![scalar])
}

#[inline]
fn matches_filter(val: &RawVal<'_>, choice: &FilterScalarValue) -> bool {
    match val {
        RawVal::Int(a) => match_scalar_parts(Some(*a), None, None, choice),
        RawVal::Float(a) => match_scalar_parts(None, Some(*a), None, choice),
        RawVal::Str(a) => match_scalar_parts(None, None, Some(a.as_ref()), choice),
        RawVal::U8List(attrs) => attrs
            .iter()
            .any(|&a| match_scalar_parts(Some(i64::from(a)), None, None, choice)),
        RawVal::U32List(_) | RawVal::F64List(_) => false,
    }
}

#[inline]
fn matches_uuid_raw_filter(val: &RawVal<'_>, choice: &FilterScalarValue) -> bool {
    if let (RawVal::Str(a), FilterScalarValue::Str(b)) = (val, choice) {
        if let Some(matched) = uuid_hex_eq(a.as_ref(), b) {
            return matched;
        }
    }
    matches_filter(val, choice)
}

#[inline]
fn matches_key_spec_choices(
    meta: &SubmessageMeta,
    spec: KeySpec,
    lazy_ctx: Option<(&GribFile, usize)>,
    choices: &[FilterScalarValue],
) -> bool {
    if spec.key == NativeKey::Param {
        let sn = apply_cast_str(&meta.resolved.short_name, spec.cast);
        let pid = apply_cast_int(meta.resolved.param_id, spec.cast);
        return choices
            .iter()
            .any(|c| matches_filter(&sn, c) || matches_filter(&pid, c));
    }
    let val = eval_key(meta, spec, lazy_ctx);
    if matches!(spec.key, NativeKey::UuidOfHGrid | NativeKey::UuidOfVGrid) {
        return choices.iter().any(|c| matches_uuid_raw_filter(&val, c));
    }
    choices.iter().any(|c| matches_filter(&val, c))
}

#[derive(Clone, Copy, Debug)]
enum GroupAtom {
    Int(i64),
    FloatBits(u64),
    Str(usize),
    U8List(usize),
    U32List(usize),
    F64List(usize),
}

impl GroupAtom {
    #[inline]
    fn from_f64(v: f64) -> Self {
        let canon = if v == 0.0 { 0.0_f64 } else { v };
        Self::FloatBits(canon.to_bits())
    }

    #[inline]
    fn as_exact_i64_for_hash(v: f64) -> Option<i64> {
        if !v.is_finite() || v.fract() != 0.0 {
            return None;
        }
        if v < -9223372036854775808.0_f64 || v >= 9223372036854775808.0_f64 {
            return None;
        }
        Some(v as i64)
    }
}

impl PartialEq for GroupAtom {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::FloatBits(a), Self::FloatBits(b)) => a == b,
            (Self::Int(i), Self::FloatBits(b)) | (Self::FloatBits(b), Self::Int(i)) => {
                eq_int_float(*i, f64::from_bits(*b))
            }
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::U8List(a), Self::U8List(b)) => a == b,
            (Self::U32List(a), Self::U32List(b)) => a == b,
            (Self::F64List(a), Self::F64List(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for GroupAtom {}

impl Hash for GroupAtom {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match *self {
            Self::Int(i) => {
                0u8.hash(state);
                i.hash(state);
            }
            Self::FloatBits(b) => {
                let f = f64::from_bits(b);
                if let Some(i) = Self::as_exact_i64_for_hash(f) {
                    0u8.hash(state);
                    i.hash(state);
                } else {
                    1u8.hash(state);
                    b.hash(state);
                }
            }
            Self::Str(id) => {
                2u8.hash(state);
                id.hash(state);
            }
            Self::U32List(id) => {
                3u8.hash(state);
                id.hash(state);
            }
            Self::F64List(id) => {
                4u8.hash(state);
                id.hash(state);
            }
            Self::U8List(id) => {
                5u8.hash(state);
                id.hash(state);
            }
        }
    }
}

struct F64SliceKey(Arc<[f64]>);

impl PartialEq for F64SliceKey {
    fn eq(&self, other: &Self) -> bool {
        if self.0.len() != other.0.len() {
            return false;
        }
        self.0
            .iter()
            .zip(other.0.iter())
            .all(|(&a, &b)| GroupAtom::from_f64(a) == GroupAtom::from_f64(b))
    }
}

impl Eq for F64SliceKey {}

impl Hash for F64SliceKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for &v in self.0.iter() {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else {
                v.to_bits()
            };
            bits.hash(state);
        }
    }
}

struct FieldIndexPools<'a> {
    str_pool: Vec<Cow<'a, str>>,
    str_map: HashMap<Cow<'a, str>, usize>,
    u8_pool: Vec<&'a [u8]>,
    u8_map: HashMap<&'a [u8], usize>,
    u32_pool: Vec<Arc<[u32]>>,
    u32_map: HashMap<Arc<[u32]>, usize>,
    u32_ptr_map: HashMap<usize, usize>,
    f64_pool: Vec<Arc<[f64]>>,
    f64_map: HashMap<F64SliceKey, usize>,
    f64_ptr_map: HashMap<usize, usize>,
}

impl<'a> FieldIndexPools<'a> {
    fn new() -> Self {
        Self {
            str_pool: Vec::new(),
            str_map: HashMap::new(),
            u8_pool: Vec::new(),
            u8_map: HashMap::new(),
            u32_pool: Vec::new(),
            u32_map: HashMap::new(),
            u32_ptr_map: HashMap::new(),
            f64_pool: Vec::new(),
            f64_map: HashMap::new(),
            f64_ptr_map: HashMap::new(),
        }
    }

    #[inline]
    fn intern_u8_list(&mut self, slice: &'a [u8]) -> usize {
        if let Some(&id) = self.u8_map.get(slice) {
            return id;
        }
        let new_id = self.u8_pool.len();
        self.u8_pool.push(slice);
        self.u8_map.insert(slice, new_id);
        new_id
    }

    #[inline]
    fn intern_str(&mut self, s: Cow<'a, str>) -> usize {
        if let Some(&id) = self.str_map.get(s.as_ref()) {
            return id;
        }
        let id = self.str_pool.len();
        self.str_pool.push(s.clone());
        self.str_map.insert(s, id);
        id
    }

    fn intern_u32_list(&mut self, arc: &Arc<[u32]>) -> usize {
        let ptr = Arc::as_ptr(arc) as *const u32 as usize;
        if let Some(&id) = self.u32_ptr_map.get(&ptr) {
            return id;
        }
        let id = if let Some(&existing) = self.u32_map.get(arc) {
            existing
        } else {
            let new_id = self.u32_pool.len();
            self.u32_pool.push(Arc::clone(arc));
            self.u32_map.insert(Arc::clone(arc), new_id);
            new_id
        };
        self.u32_ptr_map.insert(ptr, id);
        id
    }

    fn intern_f64_list(&mut self, arc: &Arc<[f64]>) -> usize {
        let ptr = Arc::as_ptr(arc) as *const f64 as usize;
        if let Some(&id) = self.f64_ptr_map.get(&ptr) {
            return id;
        }
        let key = F64SliceKey(Arc::clone(arc));
        let id = if let Some(&existing) = self.f64_map.get(&key) {
            existing
        } else {
            let new_id = self.f64_pool.len();
            self.f64_pool.push(Arc::clone(arc));
            self.f64_map.insert(key, new_id);
            new_id
        };
        self.f64_ptr_map.insert(ptr, id);
        id
    }
}

struct PyBytesBacking {
    ptr: *const u8,
    len: usize,
    owner: Option<Py<PyBytes>>,
}

// SAFETY: `PyBytes` backing buffer is immutable and kept alive via `owner` until `Drop`.
unsafe impl Send for PyBytesBacking {}
// SAFETY: Concurrent read-only slice access across threads.
unsafe impl Sync for PyBytesBacking {}

impl SharedBytes for PyBytesBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Caller ensures `self.ptr` stays valid and immutable for `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for PyBytesBacking {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.take() {
            Python::attach(|_| drop(owner));
        }
    }
}

struct PyBufBacking {
    ptr: *const u8,
    len: usize,
    buf: Option<PyBuffer<u8>>,
}

/// Returns `true` only when `obj` is backed by an immutable `PyBytes` buffer
/// (e.g. `memoryview(bytes_obj)`), guaranteeing no Python mutation or resize can occur.
fn is_immutable_pybytes_backed(py: Python<'_>, obj: &Bound<'_, PyAny>) -> bool {
    let mut cur = obj.clone();
    for _ in 0..8 {
        if cur.is_instance_of::<PyBytes>() {
            return true;
        }
        if !cur.is_instance_of::<PyMemoryView>() {
            return false;
        }
        let Ok(inner) = cur.getattr(intern!(py, "obj")) else {
            return false;
        };
        cur = inner;
    }
    false
}

// SAFETY: Exported `PyBuffer<u8>` pins the Python buffer until `release` is called in `Drop`.
unsafe impl Send for PyBufBacking {}
// SAFETY: Read-only slice access across threads while buffer export is pinned.
unsafe impl Sync for PyBufBacking {}

impl SharedBytes for PyBufBacking {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Caller ensures `self.ptr` stays valid and immutable for `self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

impl Drop for PyBufBacking {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            Python::attach(|_| drop(buf));
        }
    }
}

struct VecSharedBytes(Vec<u8>);

impl SharedBytes for VecSharedBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        self.0.as_slice()
    }
}

fn py_any_to_shared_bytes(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
) -> PyResult<Arc<dyn SharedBytes>> {
    if let Ok(py_bytes) = data.cast::<PyBytes>() {
        let sl = py_bytes.as_bytes();
        return Ok(Arc::new(PyBytesBacking {
            ptr: sl.as_ptr(),
            len: sl.len(),
            owner: Some(py_bytes.clone().unbind()),
        }));
    }
    if let Ok(buf) = PyBuffer::<u8>::get(data) {
        if buf.readonly() && buf.is_c_contiguous() && is_immutable_pybytes_backed(py, data) {
            return Ok(Arc::new(PyBufBacking {
                ptr: buf.buf_ptr() as *const u8,
                len: buf.len_bytes(),
                buf: Some(buf),
            }));
        }
        let slice_vec = buf.to_vec(py)?;
        drop(buf);
        return Ok(Arc::new(VecSharedBytes(slice_vec)));
    }
    Ok(Arc::new(VecSharedBytes(data.extract::<Vec<u8>>()?)))
}

fn eval_dynamic_meta_key<'a>(
    meta: &'a SubmessageMeta,
    base_key: &str,
    cast: KeyCast,
) -> Option<RawVal<'a>> {
    let g = &meta.grid;
    if let Some(ext) = g.ext.as_deref() {
        match ext {
            ExtendedGridInfo::Triangular(t) => match base_key {
                "latitudeOfThePolePointInDegrees" => return Some(apply_cast_f64(t.lat_pole, cast)),
                "longitudeOfThePolePointInDegrees" => {
                    return Some(apply_cast_f64(t.lon_pole, cast));
                }
                "longitudeOfFirstDiamondCentreLineInDegrees" => {
                    return Some(apply_cast_f64(t.lon_first_diamond, cast));
                }
                "numberingOrderOfDiamonds" => {
                    return Some(apply_cast_int(
                        i64::from(t.numbering_order_of_diamonds),
                        cast,
                    ));
                }
                "scanningModeForOneDiamond" => {
                    return Some(apply_cast_int(
                        i64::from(t.scanning_mode_for_one_diamond),
                        cast,
                    ));
                }
                "totalNumberOfGridPoints" => {
                    return Some(apply_cast_int(i64::try_from(t.nt).unwrap_or(0), cast));
                }
                _ => {}
            },
            ExtendedGridInfo::CrossSection(cs) => match base_key {
                "typeOfHorizontalLine" => {
                    return Some(apply_cast_int(i64::from(cs.type_of_horizontal_line), cast));
                }
                "meaningOfVerticalCoordinate" => {
                    return Some(apply_cast_int(
                        i64::from(cs.meaning_of_vertical_coordinate),
                        cast,
                    ));
                }
                "verticalCoordinate" => {
                    return Some(apply_cast_int(i64::from(cs.vertical_coordinate_mode), cast));
                }
                "NC" => return Some(apply_cast_int(i64::from(cs.nv), cast)),
                _ => {}
            },
            ExtendedGridInfo::Hovmoller(h) => match base_key {
                "typeOfHorizontalLine" => {
                    return Some(apply_cast_int(i64::from(h.type_of_horizontal_line), cast));
                }
                "unitOfOffsetFromReferenceTime" => {
                    return Some(apply_cast_int(
                        i64::from(h.unit_of_offset_from_ref_time),
                        cast,
                    ));
                }
                "offsetFromReferenceOfFirstTime" => {
                    return Some(apply_cast_int(
                        i64::from(h.offset_from_ref_first_time),
                        cast,
                    ));
                }
                "typeOfTimeIncrement" => {
                    return Some(apply_cast_int(i64::from(h.type_of_time_increment), cast));
                }
                "unitOfTimeIncrement" => {
                    return Some(apply_cast_int(i64::from(h.unit_of_time_increment), cast));
                }
                "timeIncrement" => return Some(apply_cast_int(i64::from(h.time_increment), cast)),
                _ => {}
            },
            ExtendedGridInfo::TimeSection(ts) => {
                if base_key == "NC" {
                    return Some(apply_cast_int(i64::from(ts.nv), cast));
                }
            }
            ExtendedGridInfo::BiFourier(bf) => match base_key {
                "LxInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.lx_m).unwrap_or(0), cast));
                }
                "LuxInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.lux_m).unwrap_or(0), cast));
                }
                "LcxInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.lcx_m).unwrap_or(0), cast));
                }
                "LyInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.ly_m).unwrap_or(0), cast));
                }
                "LuyInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.luy_m).unwrap_or(0), cast));
                }
                "LcyInMetres" => {
                    return Some(apply_cast_int(i64::try_from(bf.lcy_m).unwrap_or(0), cast));
                }
                _ => {}
            },
            _ => {}
        }
    }
    if let Some(ref sat) = meta.satellite {
        match base_key {
            "qualityValueAssociatedWithParameter" => {
                return sat
                    .quality_value_associated_with_parameter
                    .map(|v| apply_cast_int(i64::from(v), cast));
            }
            "scaleFactorOfCentralWaveNumber" => {
                return sat
                    .scale_factor_of_central_wave_number
                    .map(|v| apply_cast_int(i64::from(v), cast));
            }
            "scaledValueOfCentralWaveNumber" => {
                return sat
                    .scaled_value_of_central_wave_number
                    .map(|v| apply_cast_int(i64::from(v), cast));
            }
            "centralWavenumberPerMetre" => {
                return sat
                    .central_wavenumber_per_m
                    .map(|v| apply_cast_f64(v, cast));
            }
            _ => {}
        }
    }
    if let Some(ref loc) = meta.local {
        match base_key {
            "activity" => return loc.destine_activity.map(|v| apply_cast_int(v, cast)),
            "experiment" => return loc.destine_experiment.map(|v| apply_cast_int(v, cast)),
            "model" => return loc.destine_model.map(|v| apply_cast_int(v, cast)),
            "realization" => return loc.destine_realization.map(|v| apply_cast_int(v, cast)),
            "resolution" => return loc.destine_resolution.map(|v| apply_cast_int(v, cast)),
            "georef" => return loc.georef.as_deref().map(|s| apply_cast_str(s, cast)),
            _ => {
                for (k, v) in &loc.extensions {
                    if k == base_key {
                        return Some(apply_cast_int(*v, cast));
                    }
                }
                for (k, v) in &loc.string_extensions {
                    if k == base_key {
                        return Some(apply_cast_str(v, cast));
                    }
                }
            }
        }
    }
    if let Some(ref sp) = meta.specialized_pdt {
        if let Some(rf) = as_reforecast_info(sp) {
            match base_key {
                "HourOfModelVersion" => {
                    return Some(apply_cast_int(i64::from(rf.hour_of_model_version), cast));
                }
                "MinuteOfModelVersion" => {
                    return Some(apply_cast_int(i64::from(rf.minute_of_model_version), cast));
                }
                "SecondOfModelVersion" => {
                    return Some(apply_cast_int(i64::from(rf.second_of_model_version), cast));
                }
                "modelVersionDate" => {
                    return Some(apply_cast_int(rf.model_version_date, cast));
                }
                "modelVersionTime" => {
                    return Some(apply_cast_int(rf.model_version_time, cast));
                }
                _ => {}
            }
        }
        match sp {
            SpecializedPdtInfo::Categorical(c) => {
                if let Some(first) = c.categories.first() {
                    match base_key {
                        "category" => {
                            return Some(apply_cast_int(i64::from(first.code_figure), cast));
                        }
                        "categoryType" => {
                            return Some(apply_cast_int(i64::from(first.category_type), cast));
                        }
                        "lowerLimit" => return first.lower_limit.map(|v| apply_cast_f64(v, cast)),
                        "upperLimit" => return first.upper_limit.map(|v| apply_cast_f64(v, cast)),
                        _ => {}
                    }
                }
            }
            SpecializedPdtInfo::Tile(t) => match base_key {
                "totalNumberOfTileAttributePairs" => {
                    return Some(apply_cast_int(
                        i64::from(t.total_number_of_tile_attribute_pairs),
                        cast,
                    ));
                }
                "numberOfUsedSpatialTiles" => {
                    return Some(apply_cast_int(
                        i64::from(t.number_of_used_spatial_tiles),
                        cast,
                    ));
                }
                "numberOfUsedTileAttributes" => {
                    return Some(apply_cast_int(
                        i64::from(t.number_of_used_tile_attributes),
                        cast,
                    ));
                }
                _ => {}
            },
            SpecializedPdtInfo::ChemicalDistribution(cd) => match base_key {
                "numberOfModeOfDistribution" => {
                    return Some(apply_cast_int(
                        i64::from(cd.number_of_mode_of_distribution),
                        cast,
                    ));
                }
                "modeNumber" => return Some(apply_cast_int(i64::from(cd.mode_number), cast)),
                "typeOfDistributionFunction" => {
                    return Some(apply_cast_int(
                        i64::from(cd.type_of_distribution_function),
                        cast,
                    ));
                }
                "numberOfDistributionFunctionParameters" => {
                    return Some(apply_cast_int(
                        i64::from(cd.number_of_distribution_function_parameters),
                        cast,
                    ));
                }
                _ => {}
            },
            SpecializedPdtInfo::ChemicalSourceSink(cs) => {
                if base_key == "sourceSinkChemicalPhysicalProcess" {
                    return Some(apply_cast_int(
                        i64::from(cs.source_sink_chemical_physical_process),
                        cast,
                    ));
                }
            }
            SpecializedPdtInfo::AerosolOptical(ao) => match base_key {
                "sourceSinkChemicalPhysicalProcess" => {
                    return ao
                        .source_sink_chemical_physical_process
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "typeOfSizeInterval" => {
                    return Some(apply_cast_int(i64::from(ao.type_of_size_interval), cast));
                }
                "firstSize" => return ao.first_size.map(|v| apply_cast_f64(v, cast)),
                "secondSize" => return ao.second_size.map(|v| apply_cast_f64(v, cast)),
                "typeOfWavelengthInterval" => {
                    return ao
                        .type_of_wavelength_interval
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "firstWavelength" => return ao.first_wavelength.map(|v| apply_cast_f64(v, cast)),
                "secondWavelength" => return ao.second_wavelength.map(|v| apply_cast_f64(v, cast)),
                _ => {}
            },
            SpecializedPdtInfo::LocalTime(lt) => match base_key {
                "numberOfForecastsUsedInLocalTime" => {
                    return Some(apply_cast_int(
                        i64::from(lt.number_of_forecasts_used_in_local_time),
                        cast,
                    ));
                }
                "typeOfStatisticalProcessing" => {
                    return lt
                        .type_of_statistical_processing
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "indicatorOfUnitForTimeRange" => {
                    return lt
                        .indicator_of_unit_for_time_range
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "lengthOfTimeRange" => {
                    return lt
                        .length_of_time_range
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "numberOfStatisticallyProcessedFieldsForLocalTime" => {
                    return lt
                        .number_of_statistically_processed_fields_for_local_time
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                _ => {}
            },
            SpecializedPdtInfo::GeneralisedTile(gt) => match base_key {
                "typeOfTile" => return Some(apply_cast_int(i64::from(gt.type_of_tile), cast)),
                "numberOfUsedSpatialTiles" => {
                    return Some(apply_cast_int(
                        i64::from(gt.number_of_used_spatial_tiles),
                        cast,
                    ));
                }
                "numberOfUsedTileAttributeCombinationsForTypeOfTile" => {
                    return Some(apply_cast_int(
                        i64::from(gt.number_of_used_tile_attribute_combinations_for_type_of_tile),
                        cast,
                    ));
                }
                "numberOfUsedTileAttributesForTileAttributeCombination" => {
                    return Some(apply_cast_int(
                        i64::from(gt.number_of_used_tile_attributes),
                        cast,
                    ));
                }
                "totalNumberOfTileAttributeCombinations" => {
                    return Some(apply_cast_int(
                        i64::from(gt.total_number_of_tile_attribute_combinations),
                        cast,
                    ));
                }
                "combinationOfAttributesOfTile" => {
                    return Some(apply_cast_str(&gt.combination_of_attributes_of_tile, cast));
                }
                "uuidOfDataGroup" => {
                    return Some(apply_cast_str(&gt.uuid_of_data_group, cast));
                }
                _ => {}
            },
            SpecializedPdtInfo::Cluster(cl) => match base_key {
                "numberOfForecastsInEnsemble" => {
                    return Some(apply_cast_int(
                        i64::from(cl.number_of_forecasts_in_ensemble),
                        cast,
                    ));
                }
                "clusterHighResolution" => {
                    return Some(apply_cast_int(i64::from(cl.cluster_high_resolution), cast));
                }
                "clusterLowResolution" => {
                    return Some(apply_cast_int(i64::from(cl.cluster_low_resolution), cast));
                }
                "totalNumberOfClusters" => {
                    return Some(apply_cast_int(i64::from(cl.total_number_of_clusters), cast));
                }
                "clusteringMethod" => {
                    return Some(apply_cast_int(i64::from(cl.clustering_method), cast));
                }
                "numberOfForecastsInCluster" => {
                    return Some(apply_cast_int(
                        i64::from(cl.number_of_forecasts_in_cluster),
                        cast,
                    ));
                }
                "scaleFactorOfStandardDeviation" | "scaleFactorOfStandardDeviationInTheCluster" => {
                    return cl
                        .scale_factor_of_standard_deviation
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "scaledValueOfStandardDeviation" | "scaledValueOfStandardDeviationInTheCluster" => {
                    return cl
                        .scaled_value_of_standard_deviation
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "scaleFactorOfDistanceFromEnsembleMean" => {
                    return cl
                        .scale_factor_of_distance_from_ensemble_mean
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "scaledValueOfDistanceFromEnsembleMean" => {
                    return cl
                        .scaled_value_of_distance_from_ensemble_mean
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                _ => {}
            },
            SpecializedPdtInfo::WaveSpectra(ws) => match base_key {
                "scaleFactorOfWaveDirections" => {
                    return ws
                        .scale_factor_of_directions
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "scaleFactorOfWaveFrequencies" => {
                    return ws
                        .scale_factor_of_frequencies
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "typeOfWaveDirectionSequence" => {
                    return ws
                        .type_of_direction_sequence
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "numberOfWaveDirectionSequenceParameters" => {
                    if ws.type_of_direction_sequence.is_some() {
                        return Some(apply_cast_int(
                            i64::try_from(ws.direction_sequence_params.len()).unwrap_or(0),
                            cast,
                        ));
                    }
                }
                "typeOfWaveFrequencySequence" => {
                    return ws
                        .type_of_frequency_sequence
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "numberOfWaveFrequencySequenceParameters" => {
                    if ws.type_of_frequency_sequence.is_some() {
                        return Some(apply_cast_int(
                            i64::try_from(ws.frequency_sequence_params.len()).unwrap_or(0),
                            cast,
                        ));
                    }
                }
                _ => {}
            },
            SpecializedPdtInfo::WavePeriodRange(wp) => match base_key {
                "typeOfWavePeriodInterval" => {
                    return Some(apply_cast_int(
                        i64::from(wp.type_of_wave_period_interval),
                        cast,
                    ));
                }
                "lowerWavePeriodLimit" => {
                    return wp.lower_wave_period_limit.map(|v| apply_cast_f64(v, cast));
                }
                "upperWavePeriodLimit" => {
                    return wp.upper_wave_period_limit.map(|v| apply_cast_f64(v, cast));
                }
                _ => {}
            },
            SpecializedPdtInfo::ReferencePeriod(rp) => match base_key {
                "typeOfReferenceDataset" => {
                    return Some(apply_cast_int(
                        i64::from(rp.type_of_reference_dataset),
                        cast,
                    ));
                }
                "typeOfRelationToReferenceDataset" => {
                    return Some(apply_cast_int(
                        i64::from(rp.type_of_relation_to_reference_dataset),
                        cast,
                    ));
                }
                "numberOfAdditionalParametersForReferencePeriod" => {
                    return Some(apply_cast_int(
                        i64::from(rp.number_of_additional_parameters),
                        cast,
                    ));
                }
                "yearOfStartOfReferencePeriod" => {
                    return rp.year_of_start.map(|v| apply_cast_int(i64::from(v), cast));
                }
                "monthOfStartOfReferencePeriod" => {
                    return rp
                        .month_of_start
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "dayOfStartOfReferencePeriod" => {
                    return rp.day_of_start.map(|v| apply_cast_int(i64::from(v), cast));
                }
                "hourOfStartOfReferencePeriod" => {
                    return rp.hour_of_start.map(|v| apply_cast_int(i64::from(v), cast));
                }
                "minuteOfStartOfReferencePeriod" => {
                    return rp
                        .minute_of_start
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "secondOfStartOfReferencePeriod" => {
                    return rp
                        .second_of_start
                        .map(|v| apply_cast_int(i64::from(v), cast));
                }
                "startDateOfReferencePeriod" => {
                    return rp.start_date.map(|v| apply_cast_int(v, cast));
                }
                "sampleSizeOfReferencePeriod" => {
                    return Some(apply_cast_int(
                        i64::from(rp.sample_size_of_reference_period),
                        cast,
                    ));
                }
                "numberOfReferencePeriodTimeRanges" => {
                    return Some(apply_cast_int(
                        i64::from(rp.number_of_reference_period_time_ranges),
                        cast,
                    ));
                }
                _ => {}
            },
            _ => {}
        }
    }
    if base_key == "numberOfForecastsInEnsemble" {
        return meta.total_number.map(|v| apply_cast_int(v, cast));
    }
    None
}

struct ParsedFilterByKeys {
    predicate: FilterPredicate,
    extra_specs: Vec<(KeySpec, Vec<FilterScalarValue>)>,
    extra_dynamic: Vec<(String, KeyCast, Vec<FilterScalarValue>)>,
}

fn parse_filter_by_keys_dict(
    fbk: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<ParsedFilterByKeys>> {
    let Some(dict) = fbk else {
        return Ok(None);
    };
    if dict.is_empty() {
        return Ok(None);
    }
    let mut clauses = Vec::with_capacity(dict.len());
    let mut extra_specs = Vec::new();
    let mut extra_dynamic = Vec::new();
    for (k_obj, v_obj) in dict.iter() {
        let key = k_obj.extract::<String>()?;
        let core_choices = parse_filter_choices_for_key(&key, &v_obj)?;
        let clause = FilterClause::new(&key, core_choices.clone()).ok_or_else(|| {
            PyValueError::new_err(format!("unsupported filter key cast in '{key}'"))
        })?;
        clauses.push(clause);
        if let Some(spec) = compile_key_spec(&key) {
            extra_specs.push((spec, core_choices));
        } else {
            let (base_key, cast_str) = key.split_once(':').unwrap_or((&key, ""));
            let cast = match cast_str {
                "" => KeyCast::None,
                "int" => KeyCast::Int,
                "float" => KeyCast::Float,
                "str" => KeyCast::Str,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported filter key cast in '{key}'"
                    )))
                }
            };
            extra_dynamic.push((base_key.to_string(), cast, core_choices));
        }
    }
    let predicate = FilterPredicate::new(clauses);
    if !predicate.has_unknown_keys && extra_dynamic.is_empty() {
        extra_specs.clear();
    }
    Ok(Some(ParsedFilterByKeys {
        predicate,
        extra_specs,
        extra_dynamic,
    }))
}

fn resolve_grib_index_meta(
    gf: &GribFile,
    reg: &Registry,
    prefer_local: bool,
    read_pv: bool,
    filter: Option<&ParsedFilterByKeys>,
) -> (Arc<Vec<SubmessageMeta>>, Option<Arc<[usize]>>) {
    if let Some(parsed) = filter {
        let mut items = gf.resolve_metadata_filtered(reg, prefer_local, read_pv, &parsed.predicate);
        if !parsed.extra_specs.is_empty() || !parsed.extra_dynamic.is_empty() {
            items.retain(|item| {
                for (spec, choices) in &parsed.extra_specs {
                    if !matches_key_spec_choices(&item.meta, *spec, Some((gf, item.index)), choices)
                    {
                        return false;
                    }
                }
                for (base_key, cast, choices) in &parsed.extra_dynamic {
                    let Some(val) = eval_dynamic_meta_key(&item.meta, base_key, *cast) else {
                        return false;
                    };
                    if !choices.iter().any(|c| matches_filter(&val, c)) {
                        return false;
                    }
                }
                true
            });
        }
        let mut metas = Vec::with_capacity(items.len());
        let mut orig = Vec::with_capacity(items.len());
        for item in items {
            orig.push(item.index);
            metas.push(item.meta);
        }
        (Arc::new(metas), Some(Arc::from(orig)))
    } else {
        let metas = gf.resolve_all_meta(reg, prefer_local, read_pv);
        (Arc::new(metas), None)
    }
}

#[inline]
fn map_orig_idx(orig_indices: Option<&[usize]>, index: usize) -> usize {
    match orig_indices {
        Some(map) => map[index],
        None => index,
    }
}

#[derive(Default)]
struct UnstructuredCoordsStore {
    by_hash: HashMap<String, (Arc<[f64]>, Arc<[f64]>)>,
    by_uuid: HashMap<(String, Option<u8>), (Arc<[f64]>, Arc<[f64]>)>,
    default: Option<(Arc<[f64]>, Arc<[f64]>)>,
}

/// Thread-safe, lock-free handle to a memory-mapped or in-memory GRIB file and its submessages.
#[pyclass(frozen)]
struct GribIndex {
    file: Arc<GribFile>,
    metas: Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<Arc<[usize]>>,
    jump_plans: Arc<Vec<OnceLock<Arc<JumpPlan>>>>,
    unstructured_coords: Arc<std::sync::RwLock<UnstructuredCoordsStore>>,
    prefer_local: bool,
    overlay_reg: Option<Registry>,
}

static MMAP_FILE_PTRS: OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> =
    OnceLock::new();

fn register_mmap_file(file: &Arc<GribFile>) {
    if !file.submessages().is_empty() {
        let set = MMAP_FILE_PTRS.get_or_init(|| std::sync::Mutex::new(Default::default()));
        if let Ok(mut guard) = set.lock() {
            guard.insert(Arc::as_ptr(file) as usize);
        }
    }
}

fn is_registered_mmap_file(file: &Arc<GribFile>) -> bool {
    MMAP_FILE_PTRS
        .get()
        .and_then(|set| set.lock().ok())
        .is_some_and(|guard| guard.contains(&(Arc::as_ptr(file) as usize)))
}

impl Drop for GribIndex {
    fn drop(&mut self) {
        if Arc::strong_count(&self.file) == 1 {
            if let Some(set) = MMAP_FILE_PTRS.get() {
                if let Ok(mut guard) = set.lock() {
                    guard.remove(&(Arc::as_ptr(&self.file) as usize));
                }
            }
        }
    }
}

const GRIB_INDEX_MAX_PREVIEW: usize = 12;
const GRIB_INDEX_MAX_SUMMARY: usize = 10;

const GRIB_INDEX_HTML_STYLE: &str = "<style>\
.gx-card{color-scheme:light dark;--gx-muted:#525252;--gx-closed-bg:#fde8e8;--gx-closed-fg:#9b1c1c;font-family:var(--jp-ui-font-family,system-ui,-apple-system,sans-serif);font-size:13px;line-height:1.45;color:var(--jp-ui-font-color1,inherit);background:var(--jp-layout-color1,transparent);border:1px solid var(--jp-border-color2,rgba(128,128,128,0.32));border-left:3px solid var(--jp-brand-color1,#2b6cb0);border-radius:6px;margin:6px 0;max-width:880px;overflow:hidden;}\
@media (prefers-color-scheme: dark){.gx-card{--gx-muted:#b8b8b8;--gx-closed-bg:#5c1212;--gx-closed-fg:#fecaca;}}\
@supports (color: light-dark(#000, #fff)){.gx-card{--gx-muted:light-dark(#525252,#b8b8b8);--gx-closed-bg:light-dark(#fde8e8,#5c1212);--gx-closed-fg:light-dark(#9b1c1c,#fecaca);}}\
.gx-header{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;padding:8px 12px;background:var(--jp-layout-color2,rgba(128,128,128,0.08));border-bottom:1px solid var(--jp-border-color2,rgba(128,128,128,0.24));}\
.gx-title{font-weight:600;font-family:var(--jp-code-font-family,ui-monospace,SFMono-Regular,monospace);}\
.gx-badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-family:var(--jp-code-font-family,ui-monospace,SFMono-Regular,monospace);background:var(--jp-layout-color3,rgba(128,128,128,0.16));color:var(--jp-ui-font-color1,inherit);}\
.gx-badge-closed{background:var(--gx-closed-bg);color:var(--gx-closed-fg);}\
.gx-body{padding:8px 12px;}\
.gx-kv{display:grid;grid-template-columns:max-content 1fr;gap:3px 14px;margin:0 0 6px 0;}\
.gx-kv dt{font-weight:600;color:var(--jp-ui-font-color2,var(--gx-muted));}\
.gx-kv dd{margin:0;font-family:var(--jp-code-font-family,ui-monospace,SFMono-Regular,monospace);word-break:break-word;}\
.gx-section{margin-top:6px;}\
.gx-section summary{cursor:pointer;font-weight:600;color:var(--jp-ui-font-color2,var(--gx-muted));user-select:none;}\
.gx-table-wrap{overflow-x:auto;max-width:100%;margin-top:4px;}\
.gx-table-wrap:focus-visible{outline:2px solid var(--jp-brand-color1,#2b6cb0);outline-offset:2px;border-radius:4px;}\
.gx-table{width:100%;border-collapse:collapse;margin-top:0;font-size:12px;}\
.gx-table th,.gx-table td{text-align:left;padding:3px 8px;border-bottom:1px solid var(--jp-border-color3,rgba(128,128,128,0.18));font-family:var(--jp-code-font-family,ui-monospace,SFMono-Regular,monospace);word-break:break-word;}\
.gx-table th{font-weight:600;color:var(--jp-ui-font-color2,var(--gx-muted));}\
.gx-muted{color:var(--jp-ui-font-color2,var(--gx-muted));font-style:italic;}\
</style>";

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

fn format_step_value(step: &gribx_registry::StepValue) -> String {
    match step {
        gribx_registry::StepValue::Int(v) => v.to_string(),
        gribx_registry::StepValue::Text(s) => s.clone(),
        gribx_registry::StepValue::Unavailable => "?".to_string(),
    }
}

fn format_bounded_set(items: &std::collections::BTreeSet<String>, max_items: usize) -> String {
    if items.is_empty() {
        return "(none)".to_string();
    }
    let mut parts: Vec<&str> = items.iter().take(max_items).map(String::as_str).collect();
    let rem = items.len().saturating_sub(max_items);
    let mut out = parts.join(", ");
    if rem > 0 {
        let _ = std::fmt::Write::write_fmt(&mut out, format_args!(", ... (+{rem} more)"));
    }
    parts.clear();
    out
}

fn collect_grib_index_summary(
    metas: &[SubmessageMeta],
) -> (
    std::collections::BTreeSet<u8>,
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<String>,
    std::collections::BTreeSet<i64>,
) {
    let mut editions = std::collections::BTreeSet::new();
    let mut short_names = std::collections::BTreeSet::new();
    let mut level_types = std::collections::BTreeSet::new();
    let mut grid_types = std::collections::BTreeSet::new();
    let mut dates = std::collections::BTreeSet::new();
    for meta in metas {
        editions.insert(meta.resolved.edition);
        if !meta.resolved.short_name.is_empty() {
            short_names.insert(meta.resolved.short_name.clone());
        }
        if !meta.resolved.type_of_level.is_empty() {
            level_types.insert(meta.resolved.type_of_level.clone());
        }
        if !meta.grid.grid_type.is_empty() {
            grid_types.insert(meta.grid.grid_type.clone());
        }
        if meta.resolved.data_date > 0 {
            dates.insert(meta.resolved.data_date);
        }
    }
    (editions, short_names, level_types, grid_types, dates)
}

fn format_date_set(dates: &std::collections::BTreeSet<i64>) -> String {
    if dates.is_empty() {
        return "(none)".to_string();
    }
    if dates.len() <= 6 {
        return dates
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
    }
    let first = dates.iter().next().copied().unwrap_or(0);
    let last = dates.iter().next_back().copied().unwrap_or(0);
    format!("{first} .. {last} ({} unique)", dates.len())
}

fn format_edition_badge(editions: &std::collections::BTreeSet<u8>) -> Option<String> {
    if editions.is_empty() {
        return None;
    }
    let joined = editions
        .iter()
        .map(u8::to_string)
        .collect::<Vec<_>>()
        .join("/");
    Some(format!("GRIB{joined}"))
}

fn render_grib_index_text(metas: &[SubmessageMeta]) -> String {
    use std::fmt::Write as _;

    let total = metas.len();
    if total == 0 {
        return "<gribx.GribIndex (0 messages)>\n  (empty GribIndex)".to_string();
    }
    let (editions, short_names, level_types, grid_types, dates) = collect_grib_index_summary(metas);
    let mut out = String::new();
    if let Some(ed) = format_edition_badge(&editions) {
        let _ = writeln!(out, "<gribx.GribIndex ({total} messages, {ed})>");
    } else {
        let _ = writeln!(out, "<gribx.GribIndex ({total} messages)>");
    }
    let _ = writeln!(
        out,
        "  shortName   : {}",
        format_bounded_set(&short_names, GRIB_INDEX_MAX_SUMMARY)
    );
    let _ = writeln!(
        out,
        "  typeOfLevel : {}",
        format_bounded_set(&level_types, GRIB_INDEX_MAX_SUMMARY)
    );
    let _ = writeln!(out, "  dataDate    : {}", format_date_set(&dates));
    let _ = writeln!(
        out,
        "  gridType    : {}",
        format_bounded_set(&grid_types, GRIB_INDEX_MAX_SUMMARY)
    );
    let show_n = total.min(GRIB_INDEX_MAX_PREVIEW);
    let _ = writeln!(out, "  Messages (showing {show_n} of {total}):");
    for (idx, meta) in metas.iter().take(show_n).enumerate() {
        let step_s = format_step_value(&meta.resolved.end_step);
        let _ = writeln!(
            out,
            "    {idx}  {}  {}  {}  {}  step={step_s}  {} ({} pts)",
            meta.resolved.short_name,
            meta.resolved.type_of_level,
            meta.resolved.level,
            meta.resolved.data_date,
            meta.grid.grid_type,
            meta.grid.number_of_points,
        );
    }
    if total > show_n {
        let _ = writeln!(out, "    ... ({} more)", total.saturating_sub(show_n));
    }
    if out.ends_with('\n') {
        out.pop();
    }
    out
}

fn render_grib_index_html(metas: &[SubmessageMeta]) -> String {
    use std::fmt::Write as _;

    let total = metas.len();
    let mut out = String::from(GRIB_INDEX_HTML_STYLE);
    out.push_str(
        "<div class='gx-card'><div class='gx-header'><span class='gx-title'>gribx.GribIndex</span>",
    );
    let _ = write!(out, "<span class='gx-badge'>{total} messages</span>");
    if total == 0 {
        out.push_str(
            "</div><div class='gx-body'><div class='gx-muted'>(empty GribIndex)</div></div></div>",
        );
        return out;
    }
    let (editions, short_names, level_types, grid_types, dates) = collect_grib_index_summary(metas);
    if let Some(ed) = format_edition_badge(&editions) {
        let _ = write!(out, "<span class='gx-badge'>{}</span>", escape_html(&ed));
    }
    out.push_str("</div><div class='gx-body'><dl class='gx-kv'>");
    let kv_rows = [
        (
            "shortName",
            format_bounded_set(&short_names, GRIB_INDEX_MAX_SUMMARY),
        ),
        (
            "typeOfLevel",
            format_bounded_set(&level_types, GRIB_INDEX_MAX_SUMMARY),
        ),
        ("dataDate", format_date_set(&dates)),
        (
            "gridType",
            format_bounded_set(&grid_types, GRIB_INDEX_MAX_SUMMARY),
        ),
    ];
    for (k, v) in kv_rows {
        let _ = write!(
            out,
            "<dt>{}</dt><dd>{}</dd>",
            escape_html(k),
            escape_html(&v)
        );
    }
    out.push_str("</dl>");
    let show_n = total.min(GRIB_INDEX_MAX_PREVIEW);
    let heading = format!("Messages (showing {show_n} of {total})");
    let heading_esc = escape_html(&heading);
    let _ = write!(
        out,
        "<details class='gx-section' open><summary>{heading_esc}</summary>\
         <div class='gx-table-wrap' tabindex='0' role='region' aria-label='{heading_esc}'>"
    );
    out.push_str(
        "<table class='gx-table'><thead><tr>\
         <th scope='col'>#</th><th scope='col'>shortName</th><th scope='col'>typeOfLevel</th><th scope='col'>level</th>\
         <th scope='col'>dataDate</th><th scope='col'>endStep</th><th scope='col'>gridType</th><th scope='col'>points</th>\
         </tr></thead><tbody>",
    );
    for (idx, meta) in metas.iter().take(show_n).enumerate() {
        let step_s = format_step_value(&meta.resolved.end_step);
        let _ = write!(
            out,
            "<tr><td>{idx}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            escape_html(&meta.resolved.short_name),
            escape_html(&meta.resolved.type_of_level),
            meta.resolved.level,
            meta.resolved.data_date,
            escape_html(&step_s),
            escape_html(&meta.grid.grid_type),
            meta.grid.number_of_points,
        );
    }
    if total > show_n {
        let _ = write!(
            out,
            "<tr><td colspan='8' class='gx-muted'>... ({} more)</td></tr>",
            total.saturating_sub(show_n)
        );
    }
    out.push_str("</tbody></table></div></details></div></div>");
    out
}

fn normalize_uuid_hex(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(bytes) = parse_uuid_hex(trimmed) {
        return format_uuid_hex(&bytes);
    }
    trimmed
        .chars()
        .filter(|&c| c != '-')
        .collect::<String>()
        .to_ascii_lowercase()
}

fn unstructured_uuid_opt(grid: &GridInfo) -> Option<String> {
    if let Some(ProjectionGrid::Unstructured(u)) = grid.projection.as_ref() {
        if u.uuid != [0u8; 16] {
            return Some(u.uuid_hex());
        }
    }
    None
}

fn unstructured_ref_opt(grid: &GridInfo) -> Option<u8> {
    if let Some(ProjectionGrid::Unstructured(u)) = grid.projection.as_ref() {
        if u.number_of_grid_in_reference != 0 {
            return Some(u.number_of_grid_in_reference);
        }
    }
    None
}

struct UnstructuredCoordCandidate {
    file_idx: usize,
    grid: GridInfo,
    units: String,
    uuid: Option<String>,
    grid_ref: Option<u8>,
}

impl UnstructuredCoordCandidate {
    fn from_meta(file_idx: usize, meta: &SubmessageMeta) -> Self {
        Self {
            file_idx,
            grid: meta.grid.clone(),
            units: meta.resolved.units.clone(),
            uuid: unstructured_uuid_opt(&meta.grid),
            grid_ref: unstructured_ref_opt(&meta.grid),
        }
    }
}

fn matches_target_unstructured(
    grid: &GridInfo,
    target_npts: Option<usize>,
    target_uuid: Option<&str>,
    target_ref: Option<u8>,
) -> bool {
    if let Some(n_points) = target_npts {
        if grid.number_of_points != n_points {
            return false;
        }
    } else if grid.number_of_points == 0 {
        return false;
    }
    if let (Some(t_u), Some(m_u)) = (target_uuid, unstructured_uuid_opt(grid)) {
        if t_u != m_u {
            return false;
        }
    }
    if let (Some(t_r), Some(m_r)) = (target_ref, unstructured_ref_opt(grid)) {
        if t_r != m_r {
            return false;
        }
    }
    true
}

fn pair_match_specificity(
    lat: &UnstructuredCoordCandidate,
    lon: &UnstructuredCoordCandidate,
    target_uuid: Option<&str>,
    target_ref: Option<u8>,
) -> u8 {
    let mut score = 0u8;
    if let Some(tu) = target_uuid {
        if lat.uuid.as_deref() == Some(tu) {
            score += 2;
        }
        if lon.uuid.as_deref() == Some(tu) {
            score += 2;
        }
    } else {
        if lat.uuid.is_some() {
            score += 1;
        }
        if lon.uuid.is_some() {
            score += 1;
        }
    }
    if let Some(tr) = target_ref {
        if lat.grid_ref == Some(tr) {
            score += 2;
        }
        if lon.grid_ref == Some(tr) {
            score += 2;
        }
    } else {
        if lat.grid_ref.is_some() {
            score += 1;
        }
        if lon.grid_ref.is_some() {
            score += 1;
        }
    }
    score
}

fn is_exact_coord_match(
    lat: &UnstructuredCoordCandidate,
    lon: &UnstructuredCoordCandidate,
    target_uuid: Option<&str>,
    target_ref: Option<u8>,
) -> bool {
    let uuid_ok = match target_uuid {
        Some(tu) => lat.uuid.as_deref() == Some(tu) && lon.uuid.as_deref() == Some(tu),
        None => true,
    };
    let ref_ok = match target_ref {
        Some(tr) => lat.grid_ref == Some(tr) && lon.grid_ref == Some(tr),
        None => true,
    };
    uuid_ok && ref_ok
}

fn first_compatible_coord_pair<'a>(
    lats: &'a [UnstructuredCoordCandidate],
    lons: &'a [UnstructuredCoordCandidate],
    target_uuid: Option<&str>,
    target_ref: Option<u8>,
) -> Option<(
    &'a UnstructuredCoordCandidate,
    &'a UnstructuredCoordCandidate,
)> {
    let mut best: Option<(
        u8,
        &'a UnstructuredCoordCandidate,
        &'a UnstructuredCoordCandidate,
    )> = None;
    for lat in lats {
        for lon in lons {
            if lat.grid.number_of_points != lon.grid.number_of_points
                || lat.grid.number_of_points == 0
            {
                continue;
            }
            if let (Some(lu), Some(ru)) = (lat.uuid.as_deref(), lon.uuid.as_deref()) {
                if lu != ru {
                    continue;
                }
            }
            if let (Some(lr), Some(rr)) = (lat.grid_ref, lon.grid_ref) {
                if lr != rr {
                    continue;
                }
            }
            let score = pair_match_specificity(lat, lon, target_uuid, target_ref);
            if best.is_none_or(|(best_score, _, _)| score > best_score) {
                best = Some((score, lat, lon));
                if is_exact_coord_match(lat, lon, target_uuid, target_ref) {
                    return Some((lat, lon));
                }
            }
        }
    }
    best.map(|(_, lat, lon)| (lat, lon))
}

const UNSTRUCTURED_SHORT_NAME_PAIRS: [(&str, &str); 7] = [
    ("clat", "clon"),
    ("tlat", "tlon"),
    ("ulat", "ulon"),
    ("vlat", "vlon"),
    ("wlat", "wlon"),
    ("flat", "flon"),
    ("elat", "elon"),
];

fn short_name_pair_search_order(target_ref: Option<u8>, prefer_local: bool) -> [usize; 7] {
    // Indices into UNSTRUCTURED_SHORT_NAME_PAIRS:
    // 0: clat/clon, 1: tlat/tlon, 2: ulat/ulon, 3: vlat/vlon,
    // 4: wlat/wlon, 5: flat/flon, 6: elat/elon
    match (target_ref, prefer_local) {
        (Some(1), true) => [0, 1, 2, 3, 4, 5, 6],
        (Some(1), false) => [1, 0, 2, 3, 4, 5, 6],
        (Some(2), true) => [3, 2, 0, 1, 4, 5, 6],
        (Some(2), false) => [2, 3, 0, 1, 4, 5, 6],
        (Some(3), true) => [6, 3, 0, 1, 2, 4, 5],
        (Some(3), false) => [3, 6, 0, 1, 2, 4, 5],
        (Some(4), _) => [4, 0, 1, 2, 3, 5, 6],
        (Some(5), _) => [5, 0, 1, 2, 3, 4, 6],
        _ => [0, 1, 2, 3, 4, 5, 6],
    }
}

#[derive(Default)]
struct UnstructuredCoordScan {
    wmo_lats: Vec<UnstructuredCoordCandidate>,
    wmo_lons: Vec<UnstructuredCoordCandidate>,
    sn_lats: [Vec<UnstructuredCoordCandidate>; 7],
    sn_lons: [Vec<UnstructuredCoordCandidate>; 7],
}

impl UnstructuredCoordScan {
    fn clear(&mut self) {
        self.wmo_lats.clear();
        self.wmo_lons.clear();
        for v in &mut self.sn_lats {
            v.clear();
        }
        for v in &mut self.sn_lons {
            v.clear();
        }
    }

    fn record(
        &mut self,
        file_idx: usize,
        meta: &SubmessageMeta,
        target_npts: Option<usize>,
        target_uuid: Option<&str>,
        target_ref: Option<u8>,
    ) {
        if !matches_target_unstructured(&meta.grid, target_npts, target_uuid, target_ref) {
            return;
        }
        if meta.resolved.discipline == Some(0) && meta.resolved.parameter_category == Some(191) {
            if meta.resolved.parameter_number == Some(1) {
                self.wmo_lats
                    .push(UnstructuredCoordCandidate::from_meta(file_idx, meta));
            } else if meta.resolved.parameter_number == Some(2) {
                self.wmo_lons
                    .push(UnstructuredCoordCandidate::from_meta(file_idx, meta));
            }
        }
        let sn = meta.resolved.short_name.trim().to_ascii_lowercase();
        for (pair_idx, &(lat_name, lon_name)) in UNSTRUCTURED_SHORT_NAME_PAIRS.iter().enumerate() {
            if sn == lat_name {
                self.sn_lats[pair_idx].push(UnstructuredCoordCandidate::from_meta(file_idx, meta));
            } else if sn == lon_name {
                self.sn_lons[pair_idx].push(UnstructuredCoordCandidate::from_meta(file_idx, meta));
            }
        }
    }

    fn has_wmo_pair(&self, target_uuid: Option<&str>, target_ref: Option<u8>) -> bool {
        first_compatible_coord_pair(&self.wmo_lats, &self.wmo_lons, target_uuid, target_ref)
            .is_some()
    }

    fn has_exact_wmo_pair(&self, target_uuid: Option<&str>, target_ref: Option<u8>) -> bool {
        first_compatible_coord_pair(&self.wmo_lats, &self.wmo_lons, target_uuid, target_ref)
            .is_some_and(|(lat, lon)| is_exact_coord_match(lat, lon, target_uuid, target_ref))
    }

    fn first_pair(
        &self,
        wmo_only: bool,
        target_uuid: Option<&str>,
        target_ref: Option<u8>,
        prefer_local: bool,
    ) -> Option<(&UnstructuredCoordCandidate, &UnstructuredCoordCandidate)> {
        if wmo_only {
            return first_compatible_coord_pair(
                &self.wmo_lats,
                &self.wmo_lons,
                target_uuid,
                target_ref,
            );
        }
        first_compatible_coord_pair(&self.wmo_lats, &self.wmo_lons, target_uuid, target_ref)
            .or_else(|| {
                let mut best: Option<(
                    u8,
                    &UnstructuredCoordCandidate,
                    &UnstructuredCoordCandidate,
                )> = None;
                for i in short_name_pair_search_order(target_ref, prefer_local) {
                    if let Some((lat, lon)) = first_compatible_coord_pair(
                        &self.sn_lats[i],
                        &self.sn_lons[i],
                        target_uuid,
                        target_ref,
                    ) {
                        let score = pair_match_specificity(lat, lon, target_uuid, target_ref);
                        if best.is_none_or(|(best_score, _, _)| score > best_score) {
                            best = Some((score, lat, lon));
                            if is_exact_coord_match(lat, lon, target_uuid, target_ref) {
                                return Some((lat, lon));
                            }
                        }
                    }
                }
                best.map(|(_, lat, lon)| (lat, lon))
            })
    }
}

fn insert_unstructured_pair(
    guard: &mut UnstructuredCoordsStore,
    metas: &[SubmessageMeta],
    pair: (Arc<[f64]>, Arc<[f64]>),
    uuid: Option<&str>,
    grid_hash: Option<&str>,
    grid_ref: Option<u8>,
) {
    let ref_key = grid_ref.filter(|&r| r != 0);
    if grid_hash.is_none() && uuid.is_none() {
        let pair_len = pair.0.len();
        if let Some(rk) = ref_key {
            for m in metas {
                if m.grid.number_of_points == pair_len && unstructured_ref_opt(&m.grid) == Some(rk)
                {
                    if is_usable_grid_md5_str(&m.md5_grid_section) {
                        guard.by_hash.insert(
                            m.md5_grid_section.clone(),
                            (Arc::clone(&pair.0), Arc::clone(&pair.1)),
                        );
                        if let Some(u) = unstructured_uuid_opt(&m.grid) {
                            guard.by_uuid.remove(&(u, Some(rk)));
                        }
                    } else if let Some(u) = unstructured_uuid_opt(&m.grid) {
                        guard
                            .by_uuid
                            .insert((u, Some(rk)), (Arc::clone(&pair.0), Arc::clone(&pair.1)));
                    }
                }
            }
        } else {
            guard.by_hash.retain(|_, (lats, _)| lats.len() != pair_len);
            guard.by_uuid.retain(|_, (lats, _)| lats.len() != pair_len);
            guard.default = Some(pair);
        }
        return;
    }
    if let Some(gh) = grid_hash {
        let gh_norm = gh.trim().to_ascii_lowercase();
        if is_usable_grid_md5_str(&gh_norm) {
            guard
                .by_hash
                .insert(gh_norm, (Arc::clone(&pair.0), Arc::clone(&pair.1)));
        }
    }
    if let Some(u) = uuid {
        let norm = normalize_uuid_hex(u);
        if !norm.is_empty() && norm.bytes().any(|b| b != b'0') {
            if grid_hash.is_none_or(|gh| !is_usable_grid_md5_str(gh)) {
                for m in metas {
                    if unstructured_uuid_opt(&m.grid).as_deref() == Some(norm.as_str())
                        && (ref_key.is_none() || unstructured_ref_opt(&m.grid) == ref_key)
                        && is_usable_grid_md5_str(&m.md5_grid_section)
                    {
                        guard.by_hash.remove(&m.md5_grid_section);
                    }
                }
            }
            guard.by_uuid.insert((norm, ref_key), pair);
        }
    }
}

fn units_to_deg_scale(units: &str) -> f64 {
    let trimmed = units.trim().to_ascii_lowercase();
    if matches!(trimmed.as_str(), "rad" | "radian" | "radians") {
        180.0 / std::f64::consts::PI
    } else {
        1.0
    }
}

fn decode_coord_pair_f64(
    file: &GribFile,
    lat_file_idx: usize,
    lat_grid: &GridInfo,
    lat_units: &str,
    lon_file_idx: usize,
    lon_grid: &GridInfo,
    lon_units: &str,
    n_points: usize,
) -> Result<(Arc<[f64]>, Arc<[f64]>), DecodeError> {
    let mut lats = vec![0.0_f64; n_points];
    let mut lons = vec![0.0_f64; n_points];
    let opts = DecodeOptions::default();
    let subs = file.submessages();
    let mut lat_slice = OutputSlice::F64(&mut lats);
    decode_submessage(
        file.submessage_bytes(lat_file_idx),
        &subs[lat_file_idx],
        lat_grid,
        opts,
        &mut lat_slice,
    )?;
    let mut lon_slice = OutputSlice::F64(&mut lons);
    decode_submessage(
        file.submessage_bytes(lon_file_idx),
        &subs[lon_file_idx],
        lon_grid,
        opts,
        &mut lon_slice,
    )?;
    let lat_scale = units_to_deg_scale(lat_units);
    if (lat_scale - 1.0).abs() > 1e-12 {
        for v in &mut lats {
            *v *= lat_scale;
        }
    }
    let lon_scale = units_to_deg_scale(lon_units);
    if (lon_scale - 1.0).abs() > 1e-12 {
        for v in &mut lons {
            *v *= lon_scale;
        }
    }
    Ok((Arc::from(lats), Arc::from(lons)))
}

impl GribIndex {
    pub(crate) fn new(
        file: Arc<GribFile>,
        metas: Arc<Vec<SubmessageMeta>>,
        orig_indices: Option<Arc<[usize]>>,
        prefer_local: bool,
        overlay_reg: Option<Registry>,
    ) -> Self {
        let jump_plans = make_jump_plan_slots(metas.len());
        Self {
            file,
            metas,
            orig_indices,
            jump_plans,
            unstructured_coords: Arc::new(std::sync::RwLock::new(
                UnstructuredCoordsStore::default(),
            )),
            prefer_local,
            overlay_reg,
        }
    }

    #[inline]
    fn resolve_file_idx(&self, index: usize) -> usize {
        map_orig_idx(self.orig_indices.as_deref(), index)
    }

    fn find_paired_unstructured_coords_for(
        &self,
        py: Python<'_>,
        target_npts: Option<usize>,
        target_uuid: Option<&str>,
        target_ref: Option<u8>,
    ) -> PyResult<Option<(Arc<[f64]>, Arc<[f64]>)>> {
        if target_npts == Some(0) {
            return Ok(None);
        }
        let mut scan = UnstructuredCoordScan::default();
        for (idx, m) in self.metas.iter().enumerate() {
            scan.record(
                self.resolve_file_idx(idx),
                m,
                target_npts,
                target_uuid,
                target_ref,
            );
            if scan.has_exact_wmo_pair(target_uuid, target_ref) {
                break;
            }
        }
        let mut matched_wmo = scan.has_wmo_pair(target_uuid, target_ref);
        if (!matched_wmo || !scan.has_exact_wmo_pair(target_uuid, target_ref))
            && self.orig_indices.is_some()
        {
            scan.clear();
            let reg = self
                .overlay_reg
                .as_ref()
                .unwrap_or_else(|| Registry::global());
            for (fi, sub) in self.file.submessages().iter().enumerate() {
                let meta = extract_submessage_meta(
                    self.file.submessage_bytes(fi),
                    sub,
                    reg,
                    self.prefer_local,
                    false,
                );
                scan.record(fi, &meta, target_npts, target_uuid, target_ref);
                if scan.has_exact_wmo_pair(target_uuid, target_ref) {
                    break;
                }
            }
            matched_wmo = scan.has_wmo_pair(target_uuid, target_ref);
        }
        let Some((lat_c, lon_c)) =
            scan.first_pair(matched_wmo, target_uuid, target_ref, self.prefer_local)
        else {
            return Ok(None);
        };
        let lat_fi = lat_c.file_idx;
        let lat_grid = lat_c.grid.clone();
        let lat_units = lat_c.units.clone();
        let lon_fi = lon_c.file_idx;
        let lon_grid = lon_c.grid.clone();
        let lon_units = lon_c.units.clone();
        let n_points = lat_grid.number_of_points;
        let file = Arc::clone(&self.file);
        let pair = detach_serial(py, move || {
            decode_coord_pair_f64(
                &file, lat_fi, &lat_grid, &lat_units, lon_fi, &lon_grid, &lon_units, n_points,
            )
        })
        .map_err(|e| decode_err_to_py(py, e))?;
        Ok(Some(pair))
    }

    fn find_paired_unstructured_coords(
        &self,
        py: Python<'_>,
        target_meta: &SubmessageMeta,
    ) -> PyResult<Option<(Arc<[f64]>, Arc<[f64]>)>> {
        let n_points = target_meta.grid.number_of_points;
        if n_points == 0 {
            return Ok(None);
        }
        let target_uuid = unstructured_uuid_opt(&target_meta.grid);
        let target_ref = unstructured_ref_opt(&target_meta.grid);
        self.find_paired_unstructured_coords_for(
            py,
            Some(n_points),
            target_uuid.as_deref(),
            target_ref,
        )
    }

    fn effective_grid_for_msg(
        &self,
        py: Python<'_>,
        msg_idx: usize,
        clat: Option<&Bound<'_, PyAny>>,
        clon: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<GridInfo> {
        let meta = &self.metas[msg_idx];
        let base_grid = &meta.grid;
        if clat.is_some() != clon.is_some() {
            return Err(PyValueError::new_err(
                "both clat and clon must be provided together",
            ));
        }
        if let (Some(lat_obj), Some(lon_obj)) = (clat, clon) {
            let lats: Arc<[f64]> = Arc::from(extract_f64_values(lat_obj)?);
            let lons: Arc<[f64]> = Arc::from(extract_f64_values(lon_obj)?);
            return base_grid
                .with_injected_latlons(lats, lons)
                .map_err(|e| decode_err_to_py(py, e));
        }
        if !matches!(
            base_grid.grid_type.as_str(),
            "unstructured_grid" | "triangular_grid"
        ) {
            return Ok(base_grid.clone());
        }

        let uuid_opt = unstructured_uuid_opt(base_grid);
        let ref_opt = unstructured_ref_opt(base_grid);
        let usable_md5 = is_usable_grid_md5_str(&meta.md5_grid_section);
        if let Ok(guard) = self.unstructured_coords.read() {
            let hit = usable_md5
                .then(|| guard.by_hash.get(&meta.md5_grid_section))
                .flatten()
                .or_else(|| {
                    uuid_opt.as_deref().and_then(|u| {
                        ref_opt
                            .and_then(|r| guard.by_uuid.get(&(u.to_string(), Some(r))))
                            .or_else(|| guard.by_uuid.get(&(u.to_string(), None)))
                    })
                })
                .or(guard.default.as_ref());
            if let Some((lats, lons)) = hit {
                return base_grid
                    .with_injected_latlons(Arc::clone(lats), Arc::clone(lons))
                    .map_err(|e| decode_err_to_py(py, e));
            }
        }

        if let Some((lats, lons)) = self.find_paired_unstructured_coords(py, meta)? {
            if usable_md5 {
                if let Ok(mut guard) = self.unstructured_coords.write() {
                    guard.by_hash.insert(
                        meta.md5_grid_section.clone(),
                        (Arc::clone(&lats), Arc::clone(&lons)),
                    );
                }
            }
            return base_grid
                .with_injected_latlons(lats, lons)
                .map_err(|e| decode_err_to_py(py, e));
        }
        Ok(base_grid.clone())
    }
}

fn make_jump_plan_slots(n: usize) -> Arc<Vec<OnceLock<Arc<JumpPlan>>>> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        v.push(OnceLock::new());
    }
    Arc::new(v)
}

fn get_or_build_jump_plan<'a>(
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    plans: &'a [OnceLock<Arc<JumpPlan>>],
    index: usize,
) -> Result<&'a JumpPlan, DecodeError> {
    if let Some(existing) = plans[index].get() {
        return Ok(existing.as_ref());
    }
    let file_idx = map_orig_idx(orig_indices, index);
    let built = Arc::new(build_jump_plan(
        file.submessage_bytes(file_idx),
        &file.submessages()[file_idx],
        &metas[index].grid,
    )?);
    let _ = plans[index].set(built);
    plans[index]
        .get()
        .map(Arc::as_ref)
        .ok_or_else(|| DecodeError::InvalidData {
            msg: "failed to populate jump plan slot".to_string(),
        })
}

fn extract_nonneg_usize(obj: &Bound<'_, PyAny>, label: &str) -> PyResult<usize> {
    let v: i64 = obj.extract()?;
    if v < 0 {
        return Err(PyValueError::new_err(format!(
            "{label} must be non-negative, got {v}"
        )));
    }
    usize::try_from(v).map_err(|_| PyValueError::new_err(format!("{label} out of usize range")))
}

fn extract_ranges(ranges: &Bound<'_, PyAny>) -> PyResult<Vec<RangeSpec>> {
    if let Ok(arr2) = ranges.extract::<numpy::PyReadonlyArray2<'_, i64>>() {
        let view = arr2.as_array();
        if view.ndim() != 2 || view.shape()[1] != 2 {
            return Err(PyValueError::new_err(format!(
                "2D ranges array must have shape (N, 2), got {:?}",
                view.shape()
            )));
        }
        let mut out = Vec::with_capacity(view.shape()[0]);
        for row in view.rows() {
            let s = row[0];
            let l = row[1];
            if s < 0 || l < 0 {
                return Err(PyValueError::new_err(
                    "range start and len must be non-negative",
                ));
            }
            out.push(RangeSpec {
                start: s as usize,
                len: l as usize,
            });
        }
        return Ok(out);
    }

    if let Ok(arr1) = ranges.extract::<PyReadonlyArray1<'_, i64>>() {
        let sl = arr1.as_slice()?;
        if sl.len() % 2 != 0 {
            return Err(PyValueError::new_err(
                "flat 1D ranges array must have even length (start, len pairs)",
            ));
        }
        let mut out = Vec::with_capacity(sl.len() / 2);
        for chunk in sl.chunks_exact(2) {
            if chunk[0] < 0 || chunk[1] < 0 {
                return Err(PyValueError::new_err(
                    "range start and len must be non-negative",
                ));
            }
            out.push(RangeSpec {
                start: chunk[0] as usize,
                len: chunk[1] as usize,
            });
        }
        return Ok(out);
    }

    if let Ok(list) = ranges.cast::<PyList>() {
        let len = list.len();
        if len == 0 {
            return Ok(Vec::new());
        }
        let first = list.get_item(0)?;
        if first.cast::<PyTuple>().is_ok() {
            let mut out = Vec::with_capacity(len);
            for item in list.iter() {
                let tup = item.cast::<PyTuple>().map_err(|_| {
                    PyValueError::new_err("each range item must be a 2-tuple (start, len)")
                })?;
                if tup.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "each range item must have 2 elements (start, len), got {}",
                        tup.len()
                    )));
                }
                let start = extract_nonneg_usize(&tup.get_item(0)?, "range start")?;
                let rlen = extract_nonneg_usize(&tup.get_item(1)?, "range len")?;
                out.push(RangeSpec { start, len: rlen });
            }
            return Ok(out);
        }
    }

    let items: Vec<Bound<'_, PyAny>> = ranges.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if items[0].extract::<i64>().is_ok() && !items[0].is_instance_of::<PyBool>() {
        if items.len() % 2 != 0 {
            return Err(PyValueError::new_err(
                "flat ranges sequence must have even length (start, len pairs)",
            ));
        }
        let mut out = Vec::with_capacity(items.len() / 2);
        for pair in items.chunks_exact(2) {
            let start = extract_nonneg_usize(&pair[0], "range start")?;
            let len = extract_nonneg_usize(&pair[1], "range len")?;
            out.push(RangeSpec { start, len });
        }
        return Ok(out);
    }

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if let Ok(tup) = item.cast::<PyTuple>() {
            if tup.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "each range item must have 2 elements (start, len), got {}",
                    tup.len()
                )));
            }
            let start = extract_nonneg_usize(&tup.get_item(0)?, "range start")?;
            let len = extract_nonneg_usize(&tup.get_item(1)?, "range len")?;
            out.push(RangeSpec { start, len });
        } else {
            let parts: Vec<Bound<'_, PyAny>> = item.try_iter()?.collect::<PyResult<Vec<_>>>()?;
            if parts.len() != 2 {
                return Err(PyValueError::new_err(format!(
                    "each range item must have 2 elements (start, len), got {}",
                    parts.len()
                )));
            }
            let start = extract_nonneg_usize(&parts[0], "range start")?;
            let len = extract_nonneg_usize(&parts[1], "range len")?;
            out.push(RangeSpec { start, len });
        }
    }
    Ok(out)
}

fn extract_flat_indices(flat_indices: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(arr1) = flat_indices.extract::<PyReadonlyArray1<'_, i64>>() {
        let sl = arr1.as_slice()?;
        let mut out = Vec::with_capacity(sl.len());
        for &v in sl {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "flat_indices entries must be non-negative, got {v}"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in flat_indices.try_iter()? {
        let obj = item?;
        out.push(extract_nonneg_usize(&obj, "flat index")?);
    }
    Ok(out)
}

enum ExtractedLsm {
    None,
    SelfValues,
    Mask(Vec<bool>),
}

fn extract_lsm_constraint(lsm_obj: Option<&Bound<'_, PyAny>>) -> PyResult<ExtractedLsm> {
    let Some(obj) = lsm_obj else {
        return Ok(ExtractedLsm::None);
    };
    if obj.is_none() {
        return Ok(ExtractedLsm::None);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(if obj.extract::<bool>()? {
            ExtractedLsm::SelfValues
        } else {
            ExtractedLsm::None
        });
    }
    if let Ok(arr_b) = obj.extract::<PyReadonlyArray1<'_, bool>>() {
        return Ok(ExtractedLsm::Mask(arr_b.as_slice()?.to_vec()));
    }
    if let Ok(arr_f64) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let mask = arr_f64
            .as_slice()?
            .iter()
            .map(|&v| v.is_finite() && v >= 0.5)
            .collect();
        return Ok(ExtractedLsm::Mask(mask));
    }
    if let Ok(arr_f32) = obj.extract::<PyReadonlyArray1<'_, f32>>() {
        let mask = arr_f32
            .as_slice()?
            .iter()
            .map(|&v| v.is_finite() && v >= 0.5)
            .collect();
        return Ok(ExtractedLsm::Mask(mask));
    }
    if let Ok(arr_i64) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let mask = arr_i64.as_slice()?.iter().map(|&v| v >= 1).collect();
        return Ok(ExtractedLsm::Mask(mask));
    }
    let mut mask = Vec::new();
    for item_res in obj.try_iter()? {
        let item = item_res?;
        if item.is_instance_of::<PyBool>() {
            mask.push(item.extract::<bool>()?);
        } else {
            let v: f64 = item.extract()?;
            mask.push(v.is_finite() && v >= 0.5);
        }
    }
    Ok(ExtractedLsm::Mask(mask))
}

fn nearest_points_to_pylist<'py>(
    py: Python<'py>,
    pts: &[NearestPoint],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for pt in pts {
        let d = PyDict::new(py);
        d.set_item("index", pt.index)?;
        d.set_item("lat", pt.lat)?;
        d.set_item("lon", pt.lon)?;
        d.set_item("value", pt.value)?;
        d.set_item("distance_km", pt.distance_km)?;
        d.set_item("bearing_deg", pt.bearing_deg)?;
        out.append(d)?;
    }
    Ok(out)
}

fn nearest_stats_to_pydict<'py>(
    py: Python<'py>,
    stats: NearestDecodeStats,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("decoded_points", stats.decoded_points)?;
    d.set_item("total_points", stats.total_points)?;
    d.set_item("used_sliced_payload", stats.used_sliced_payload)?;
    d.set_item("sliced_bytes", stats.sliced_bytes)?;
    Ok(d)
}

fn polygon_plan_to_pydict<'py>(
    py: Python<'py>,
    meta: &SubmessageMeta,
    plan: PolygonPlan,
    include_coords: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let ranges_list = PyList::new(py, plan.ranges.iter().map(|r| (r.start, r.len)))?;
    d.set_item("ranges", ranges_list)?;
    d.set_item("total_points", plan.total_points)?;
    d.set_item("md5GridSection", &meta.md5_grid_section)?;
    d.set_item("gridType", &meta.grid.grid_type)?;
    d.set_item("numberOfPoints", meta.grid.number_of_points)?;
    let alt_scan = meta.grid.pl.is_none()
        && meta.grid.ni.is_some()
        && meta.grid.nj.is_some()
        && meta.grid.alternative_row_scanning;
    d.set_item("apply_alternative_row_scan", alt_scan)?;
    if include_coords {
        d.set_item("latitudes", PyArray1::from_vec(py, plan.latitudes))?;
        d.set_item("longitudes", PyArray1::from_vec(py, plan.longitudes))?;
    }
    Ok(d)
}

fn grid_coords_to_pydict<'py>(
    py: Python<'py>,
    coords: GridCoordinates,
    j_points_are_consecutive: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match coords {
        GridCoordinates::Regular1D {
            latitudes,
            longitudes,
        } => {
            d.set_item("kind", "regular_1d")?;
            d.set_item("latitudes", PyArray1::from_vec(py, latitudes))?;
            d.set_item("longitudes", PyArray1::from_vec(py, longitudes))?;
        }
        GridCoordinates::Regular2D {
            ny,
            nx,
            latitudes,
            longitudes,
        } => {
            d.set_item("kind", "regular_2d")?;
            let (rows, cols) = if j_points_are_consecutive {
                (nx, ny)
            } else {
                (ny, nx)
            };
            let lat_arr = PyArray1::from_vec(py, latitudes).reshape([rows, cols])?;
            let lon_arr = PyArray1::from_vec(py, longitudes).reshape([rows, cols])?;
            d.set_item("latitudes", lat_arr)?;
            d.set_item("longitudes", lon_arr)?;
        }
        GridCoordinates::Reduced1D {
            latitudes,
            longitudes,
        } => {
            d.set_item("kind", "reduced_1d")?;
            d.set_item("latitudes", PyArray1::from_vec(py, latitudes))?;
            d.set_item("longitudes", PyArray1::from_vec(py, longitudes))?;
        }
        GridCoordinates::Spectral { j, k, m } => {
            d.set_item("kind", "spectral")?;
            d.set_item("J", j)?;
            d.set_item("K", k)?;
            d.set_item("M", m)?;
        }
        GridCoordinates::UnsupportedProjection { grid_type } => {
            d.set_item("kind", "unsupported")?;
            d.set_item("gridType", grid_type)?;
        }
    }
    Ok(d)
}

fn enrich_grid_coords_pydict<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    grid: &GridInfo,
) -> PyResult<()> {
    let Some(ext) = grid.ext.as_deref() else {
        return Ok(());
    };
    match ext {
        ExtendedGridInfo::AzimuthRange(r) => {
            d.set_item("nr", r.nr)?;
            d.set_item("nb", r.nb)?;
            d.set_item("azimuth", PyArray1::from_vec(py, r.azimuths_deg()))?;
            d.set_item("range", PyArray1::from_vec(py, r.range_bins_m()))?;
        }
        ExtendedGridInfo::CrossSection(cs) => {
            d.set_item("nh", cs.nh)?;
            d.set_item("nv", cs.nv)?;
            d.set_item("vertical", PyArray1::from_vec(py, cs.vertical_coords()))?;
        }
        ExtendedGridInfo::Hovmoller(h) => {
            d.set_item("nh", h.nh)?;
            d.set_item("nt", h.nt)?;
        }
        _ => {}
    }
    Ok(())
}

#[pymethods]
impl GribIndex {
    #[staticmethod]
    #[pyo3(signature = (path, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false, filter_by_keys=None))]
    fn open(
        py: Python<'_>,
        path: &str,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
        filter_by_keys: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let path_owned = path.to_string();
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let reg_for_index = overlay_reg.clone();
        let parsed_filter = parse_filter_by_keys_dict(filter_by_keys.as_ref())?;
        let (file, metas, orig_indices) =
            detach_scoped(py, move || -> Result<_, gribx_core::HeaderError> {
                let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
                let gf = GribFile::open_with_options(Path::new(&path_owned), skip_corrupted)?;
                let (metas, orig_indices) = resolve_grib_index_meta(
                    &gf,
                    reg,
                    prefer_local,
                    read_pv,
                    parsed_filter.as_ref(),
                );
                Ok((Arc::new(gf), metas, orig_indices))
            })
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        register_mmap_file(&file);
        Ok(Self::new(
            file,
            metas,
            orig_indices,
            prefer_local,
            reg_for_index,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (paths, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false))]
    fn open_parallel(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
    ) -> PyResult<Vec<Self>> {
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let reg_for_index = overlay_reg.clone();
        let opened = detach_scoped(py, move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            open_and_resolve_files_parallel(&paths, reg, prefer_local, read_pv, skip_corrupted)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
        let out = opened
            .into_iter()
            .map(|(file, metas)| {
                register_mmap_file(&file);
                Self::new(
                    file,
                    Arc::new(metas),
                    None,
                    prefer_local,
                    reg_for_index.clone(),
                )
            })
            .collect();
        Ok(out)
    }

    #[staticmethod]
    #[pyo3(signature = (data, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false, filter_by_keys=None))]
    fn from_bytes<'py>(
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
        filter_by_keys: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        enum InputBacking {
            Shared(Arc<dyn SharedBytes>),
            Owned(Vec<u8>),
        }

        let backing = if let Ok(py_bytes) = data.cast::<PyBytes>() {
            let sl = py_bytes.as_bytes();
            InputBacking::Shared(Arc::new(PyBytesBacking {
                ptr: sl.as_ptr(),
                len: sl.len(),
                owner: Some(py_bytes.clone().unbind()),
            }))
        } else if let Ok(buf) = PyBuffer::<u8>::get(data) {
            if buf.readonly() && buf.is_c_contiguous() && is_immutable_pybytes_backed(py, data) {
                InputBacking::Shared(Arc::new(PyBufBacking {
                    ptr: buf.buf_ptr() as *const u8,
                    len: buf.len_bytes(),
                    buf: Some(buf),
                }))
            } else {
                let slice_vec = buf.to_vec(py)?;
                drop(buf);
                InputBacking::Owned(slice_vec)
            }
        } else {
            InputBacking::Owned(data.extract::<Vec<u8>>()?)
        };

        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let reg_for_index = overlay_reg.clone();
        let parsed_filter = parse_filter_by_keys_dict(filter_by_keys.as_ref())?;
        let (file, metas, orig_indices) = detach_scoped(py, move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            let gf = match backing {
                InputBacking::Shared(shared) => {
                    GribFile::from_shared_with_options(shared, skip_corrupted)
                }
                InputBacking::Owned(owned) => {
                    GribFile::from_bytes_with_options(owned, skip_corrupted)
                }
            };
            let (metas, orig_indices) =
                resolve_grib_index_meta(&gf, reg, prefer_local, read_pv, parsed_filter.as_ref());
            (Arc::new(gf), metas, orig_indices)
        });
        Ok(Self::new(
            file,
            metas,
            orig_indices,
            prefer_local,
            reg_for_index,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (chunks, prefer_local=false, definitions_path=None, read_pv=false, skip_corrupted=false, filter_by_keys=None))]
    fn from_chunks<'py>(
        py: Python<'py>,
        chunks: &Bound<'py, PyAny>,
        prefer_local: bool,
        definitions_path: Option<Vec<String>>,
        read_pv: bool,
        skip_corrupted: bool,
        filter_by_keys: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Self> {
        let mut shared_chunks = Vec::new();
        for item in chunks.try_iter()? {
            let item = item?;
            shared_chunks.push(py_any_to_shared_bytes(py, &item)?);
        }
        let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
        let reg_for_index = overlay_reg.clone();
        let parsed_filter = parse_filter_by_keys_dict(filter_by_keys.as_ref())?;
        let (file, metas, orig_indices) = detach_scoped(py, move || {
            let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
            let gf = GribFile::from_chunks_with_options(shared_chunks, skip_corrupted);
            let (metas, orig_indices) =
                resolve_grib_index_meta(&gf, reg, prefer_local, read_pv, parsed_filter.as_ref());
            (Arc::new(gf), metas, orig_indices)
        });
        Ok(Self::new(
            file,
            metas,
            orig_indices,
            prefer_local,
            reg_for_index,
        ))
    }

    fn has_unstructured_grids(&self) -> bool {
        self.metas.iter().any(|m| {
            matches!(
                m.grid.grid_type.as_str(),
                "unstructured_grid" | "triangular_grid"
            )
        })
    }

    fn inject_unstructured_coords_from(
        &self,
        py: Python<'_>,
        coord_idx: &Self,
    ) -> PyResult<(bool, bool)> {
        let mut has_unstructured = false;
        let mut injected_any = false;
        let mut seen: std::collections::HashSet<(String, Option<String>, usize, Option<u8>)> =
            std::collections::HashSet::new();

        for m in self.metas.iter() {
            if !matches!(
                m.grid.grid_type.as_str(),
                "unstructured_grid" | "triangular_grid"
            ) {
                continue;
            }
            has_unstructured = true;
            let target_uuid = unstructured_uuid_opt(&m.grid);
            let target_ref = unstructured_ref_opt(&m.grid);
            let target_npts = m.grid.number_of_points;
            let dedup_key = (
                m.md5_grid_section.clone(),
                target_uuid.clone(),
                target_npts,
                target_ref,
            );
            if !seen.insert(dedup_key) {
                continue;
            }
            if let Some(pair) = coord_idx.find_paired_unstructured_coords_for(
                py,
                Some(target_npts),
                target_uuid.as_deref(),
                target_ref,
            )? {
                let mut guard = self
                    .unstructured_coords
                    .write()
                    .map_err(|_| PyValueError::new_err("unstructured_coords lock poisoned"))?;
                let usable_hash = is_usable_grid_md5_str(&m.md5_grid_section)
                    .then_some(m.md5_grid_section.as_str());
                insert_unstructured_pair(
                    &mut guard,
                    &self.metas,
                    pair,
                    target_uuid.as_deref(),
                    usable_hash,
                    target_ref,
                );
                injected_any = true;
            }
        }
        Ok((has_unstructured, injected_any))
    }

    fn extract_unstructured_coords<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)>> {
        let Some((lats, lons)) = self.find_paired_unstructured_coords_for(py, None, None, None)?
        else {
            return Ok(None);
        };
        Ok(Some((
            PyArray1::from_slice(py, &lats),
            PyArray1::from_slice(py, &lons),
        )))
    }

    #[getter]
    fn skipped_offsets(&self) -> Vec<usize> {
        self.file.skipped_offsets().to_vec()
    }

    fn __len__(&self) -> usize {
        self.metas.len()
    }

    fn __repr__(&self) -> String {
        render_grib_index_text(&self.metas)
    }

    fn _repr_html_(&self) -> String {
        render_grib_index_html(&self.metas)
    }

    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        let mut cache = PyMetaCache::new();
        for meta in self.metas.iter() {
            list.append(submessage_meta_to_pydict(py, meta, Some(&mut cache))?)?;
        }
        Ok(list)
    }

    fn meta_one<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let meta = &self.metas[index];
        let d = submessage_meta_to_pydict(py, meta, None)?;
        if matches!(meta.drt_number, Some(2 | 3))
            && matches!(meta.missing_value_management_used, Some(1 | 2))
        {
            let file_idx = self.resolve_file_idx(index);
            let sub = &self.file.submessages()[file_idx];
            let exact = exact_number_of_missing(self.file.submessage_bytes(file_idx), sub, meta);
            d.set_item(intern!(py, "numberOfMissing"), exact)?;
        }
        Ok(d)
    }

    fn sub_index(&self, index: usize) -> PyResult<u32> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        Ok(self.metas[index].sub_index)
    }

    fn needs_float64(&self, indices: Vec<usize>) -> PyResult<bool> {
        for idx in indices {
            let meta = self.metas.get(idx).ok_or_else(|| {
                PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                ))
            })?;
            if meta.needs_float64() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[pyo3(signature = (index_keys, filter_by_keys=None))]
    fn build_field_index<'py>(
        &self,
        py: Python<'py>,
        index_keys: Vec<String>,
        filter_by_keys: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let mut key_specs = Vec::with_capacity(index_keys.len());
        for k in &index_keys {
            let Some(spec) = compile_key_spec(k) else {
                return Ok(None);
            };
            key_specs.push(spec);
        }

        let mut filter_specs: Vec<(KeySpec, Vec<FilterScalarValue>)> = Vec::new();
        if let Some(fbk) = filter_by_keys.as_ref() {
            for (k_obj, v_obj) in fbk.iter() {
                let Ok(k_str) = k_obj.extract::<String>() else {
                    return Ok(None);
                };
                let Some(spec) = compile_key_spec(&k_str) else {
                    return Ok(None);
                };
                if is_python_only_filter_value(&v_obj)? {
                    return Ok(None);
                }
                let choices = parse_filter_choices_for_key(&k_str, &v_obj)?;
                filter_specs.push((spec, choices));
            }
        }

        let mut pools = FieldIndexPools::new();
        let mut groups: Vec<(Vec<GroupAtom>, Vec<usize>)> = Vec::new();
        let mut group_map: HashMap<Vec<GroupAtom>, usize> = HashMap::new();
        let mut row: Vec<GroupAtom> = Vec::with_capacity(key_specs.len());

        for (msg_idx, meta) in self.metas.iter().enumerate() {
            let file_idx = self.resolve_file_idx(msg_idx);
            let mut matched = true;
            for (spec, choices) in &filter_specs {
                if !matches_key_spec_choices(meta, *spec, Some((&self.file, file_idx)), choices) {
                    matched = false;
                    break;
                }
            }
            if !matched {
                continue;
            }

            row.clear();
            for &spec in &key_specs {
                let atom = match eval_key(meta, spec, Some((&self.file, file_idx))) {
                    RawVal::Int(i) => GroupAtom::Int(i),
                    RawVal::Float(f) => GroupAtom::from_f64(f),
                    RawVal::Str(s) => GroupAtom::Str(pools.intern_str(s)),
                    RawVal::U8List(attrs) => GroupAtom::U8List(pools.intern_u8_list(attrs)),
                    RawVal::U32List(pl) => GroupAtom::U32List(pools.intern_u32_list(pl)),
                    RawVal::F64List(pv) => GroupAtom::F64List(pools.intern_f64_list(pv)),
                };
                row.push(atom);
            }

            if let Some(&gid) = group_map.get(row.as_slice()) {
                groups[gid].1.push(msg_idx);
            } else {
                let gid = groups.len();
                let owned_row = row.clone();
                group_map.insert(owned_row.clone(), gid);
                groups.push((owned_row, vec![msg_idx]));
            }
        }

        let mut py_strs: Vec<Option<Bound<'py, PyString>>> = vec![None; pools.str_pool.len()];
        let mut py_u8s: Vec<Option<Bound<'py, PyTuple>>> = vec![None; pools.u8_pool.len()];
        let mut py_u32s: Vec<Option<Bound<'py, PyTuple>>> = vec![None; pools.u32_pool.len()];
        let mut py_f64s: Vec<Option<Bound<'py, PyTuple>>> = vec![None; pools.f64_pool.len()];

        let out_list = PyList::empty(py);
        let mut py_atoms: Vec<Bound<'py, PyAny>> = Vec::with_capacity(key_specs.len());
        for (atoms, msg_ids) in groups {
            py_atoms.clear();
            for atom in atoms {
                let obj =
                    match atom {
                        GroupAtom::Int(i) => i.into_pyobject(py)?.into_any(),
                        GroupAtom::FloatBits(b) => f64::from_bits(b).into_pyobject(py)?.into_any(),
                        GroupAtom::Str(id) => {
                            let s = py_strs[id]
                                .get_or_insert_with(|| PyString::new(py, &pools.str_pool[id]));
                            s.clone().into_any()
                        }
                        GroupAtom::U8List(id) => {
                            let slot = &mut py_u8s[id];
                            let tup = match slot {
                                Some(t) => t,
                                None => slot
                                    .insert(PyTuple::new(py, pools.u8_pool[id].iter().copied())?),
                            };
                            tup.clone().into_any()
                        }
                        GroupAtom::U32List(id) => {
                            let slot = &mut py_u32s[id];
                            let tup = match slot {
                                Some(t) => t,
                                None => slot
                                    .insert(PyTuple::new(py, pools.u32_pool[id].iter().copied())?),
                            };
                            tup.clone().into_any()
                        }
                        GroupAtom::F64List(id) => {
                            let slot = &mut py_f64s[id];
                            let tup = match slot {
                                Some(t) => t,
                                None => slot
                                    .insert(PyTuple::new(py, pools.f64_pool[id].iter().copied())?),
                            };
                            tup.clone().into_any()
                        }
                    };
                py_atoms.push(obj);
            }
            let header_tuple = PyTuple::new(py, &py_atoms)?;
            let ids_list = PyList::new(py, msg_ids.iter().copied())?;
            let entry = PyTuple::new(py, [header_tuple.into_any(), ids_list.into_any()])?;
            out_list.append(entry)?;
        }

        Ok(Some(out_list))
    }

    #[pyo3(signature = (index, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_one<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let file_idx = self.resolve_file_idx(index);
        let n_points = gribx_core::decode::decoded_value_count(
            self.file.submessage_bytes(file_idx),
            &self.file.submessages()[file_idx],
            &self.metas[index].grid,
        );
        if n_points == 0 {
            return Ok(alloc_empty_array1(py, c_dtype));
        }
        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let (arr, ()) = fill_array1_serial(
            py,
            n_points,
            c_dtype,
            move |os| {
                file.prefetch_submessage_index(file_idx);
                let sub = &file.submessages()[file_idx];
                let grid = &metas[index].grid;
                decode_submessage(file.submessage_bytes(file_idx), sub, grid, opts, os)
            },
            decode_err_to_py,
        )?;
        Ok(arr)
    }

    #[pyo3(signature = (indices, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_batch<'py>(
        &self,
        py: Python<'py>,
        indices: Vec<usize>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c_dtype = parse_compact_dtype(dtype)?;
        if indices.is_empty() {
            return Ok(alloc_empty_array2(py, 0, 0, c_dtype));
        }
        for &idx in &indices {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
        }
        let subs = self.file.submessages();
        let val_count = |idx: usize| -> usize {
            let fi = self.resolve_file_idx(idx);
            gribx_core::decode::decoded_value_count(
                self.file.submessage_bytes(fi),
                &subs[fi],
                &self.metas[idx].grid,
            )
        };
        let stride = val_count(indices[0]);
        for &idx in &indices[1..] {
            let cnt = val_count(idx);
            if cnt != stride {
                return Err(PyValueError::new_err(format!(
                    "decode_batch requires uniform numberOfPoints across indices (expected {stride}, got {cnt} at index {idx})",
                )));
            }
        }

        let rows = indices.len();
        if stride == 0 {
            return Ok(alloc_empty_array2(py, rows, 0, c_dtype));
        }
        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let (arr, ()) = fill_array2_scoped(
            py,
            rows,
            stride,
            c_dtype,
            move |os| {
                let grids: Vec<&GridInfo> = indices.iter().map(|&idx| &metas[idx].grid).collect();
                let file_indices: Cow<'_, [usize]> = match orig_indices.as_deref() {
                    Some(map) => Cow::Owned(indices.iter().map(|&idx| map[idx]).collect()),
                    None => Cow::Borrowed(&indices),
                };
                match os {
                    OutputSlice::F32(out_slice) => {
                        decode_batch_f32_file(&file, &file_indices, &grids, stride, opts, out_slice)
                    }
                    OutputSlice::F64(out_slice) => {
                        decode_batch_f64_file(&file, &file_indices, &grids, stride, opts, out_slice)
                    }
                }
            },
            decode_err_to_py,
        )?;
        Ok(arr)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors decode_dlpack and Python Array API __dlpack__ options"
    )]
    #[pyo3(signature = (
        msg_or_indices=None,
        *,
        dtype=None,
        missing_value=f64::NAN,
        apply_alternative_row_scan=false,
        reshape=true,
        read_only=false,
        max_version=None,
        stream=None,
        dl_device=None,
        copy=None,
        as_capsule=false
    ))]
    fn decode_dlpack<'py>(
        &self,
        py: Python<'py>,
        msg_or_indices: Option<&Bound<'py, PyAny>>,
        dtype: Option<&str>,
        missing_value: f64,
        apply_alternative_row_scan: bool,
        reshape: bool,
        read_only: bool,
        max_version: Option<(i32, i32)>,
        stream: Option<Bound<'py, PyAny>>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
        as_capsule: bool,
    ) -> PyResult<Py<PyAny>> {
        dlpack::decode_index_dlpack(
            py,
            &self.file,
            &self.metas,
            self.orig_indices.as_ref(),
            msg_or_indices,
            dtype,
            missing_value,
            apply_alternative_row_scan,
            reshape,
            read_only,
            max_version,
            stream,
            dl_device,
            copy,
            as_capsule,
        )
    }

    #[pyo3(signature = (msg_idx, ranges, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_ranges<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        ranges: &Bound<'py, PyAny>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let range_specs = extract_ranges(ranges)?;
        let total_pts = range_specs
            .iter()
            .try_fold(0usize, |acc, r| acc.checked_add(r.len))
            .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
        let file_idx = self.resolve_file_idx(msg_idx);
        let n_points = gribx_core::decode::decoded_value_count(
            self.file.submessage_bytes(file_idx),
            &self.file.submessages()[file_idx],
            &self.metas[msg_idx].grid,
        );
        for r in &range_specs {
            let end = r
                .start
                .checked_add(r.len)
                .ok_or_else(|| PyValueError::new_err("range start + len overflow"))?;
            if end > n_points {
                return Err(PyValueError::new_err(format!(
                    "range [{}..{end}) exceeds grid numberOfPoints {n_points}",
                    r.start
                )));
            }
        }
        if total_pts == 0 {
            return Ok(alloc_empty_array1(py, c_dtype));
        }

        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let jump_plans = Arc::clone(&self.jump_plans);
        let (arr, ()) = fill_array1_serial(
            py,
            total_pts,
            c_dtype,
            move |os| {
                let plan = get_or_build_jump_plan(
                    &file,
                    &metas,
                    orig_indices.as_deref(),
                    &jump_plans,
                    msg_idx,
                )?;
                let sub = &file.submessages()[file_idx];
                let grid = &metas[msg_idx].grid;
                decode_grib_ranges(
                    file.submessage_bytes(file_idx),
                    sub,
                    grid,
                    Some(plan),
                    opts,
                    &range_specs,
                    os,
                )
            },
            decode_err_to_py,
        )?;
        Ok(arr)
    }

    #[pyo3(signature = (index, dtype="float32", apply_alternative_row_scan=false))]
    fn decode_one_compact<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        dtype: &str,
        apply_alternative_row_scan: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyArray1<u8>>>)> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let file_idx = self.resolve_file_idx(index);
        let res = detach_serial(py, move || {
            file.prefetch_submessage_index(file_idx);
            let sub = &file.submessages()[file_idx];
            let grid = &metas[index].grid;
            decode_submessage_compact(file.submessage_bytes(file_idx), sub, grid, opts, c_dtype)
        })
        .map_err(|e| decode_err_to_py(py, e))?;
        Ok(compact_result_to_py(py, res))
    }

    #[pyo3(signature = (index, dtype="float32", apply_alternative_row_scan=false))]
    fn decode_arrow(
        &self,
        py: Python<'_>,
        index: usize,
        dtype: &str,
        apply_alternative_row_scan: bool,
    ) -> PyResult<GribArrowArray> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let file_idx = self.resolve_file_idx(index);
        let res = detach_serial(py, move || {
            file.prefetch_submessage_index(file_idx);
            let sub = &file.submessages()[file_idx];
            let grid = &metas[index].grid;
            decode_submessage_arrow(file.submessage_bytes(file_idx), sub, grid, opts, c_dtype)
        })
        .map_err(|e| decode_err_to_py(py, e))?;
        Ok(GribArrowArray::from_arrow_result(res))
    }

    #[pyo3(signature = (msg_idx, ranges, dtype="float64", apply_alternative_row_scan=false))]
    fn decode_ranges_compact<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        ranges: &Bound<'py, PyAny>,
        dtype: &str,
        apply_alternative_row_scan: bool,
    ) -> PyResult<(Bound<'py, PyAny>, Option<Bound<'py, PyArray1<u8>>>)> {
        let res = self.run_decode_ranges_with(
            py,
            msg_idx,
            ranges,
            dtype,
            apply_alternative_row_scan,
            decode_grib_ranges_compact,
        )?;
        Ok(compact_result_to_py(py, res))
    }

    #[pyo3(signature = (msg_idx, ranges, dtype="float64", apply_alternative_row_scan=false))]
    fn decode_ranges_arrow(
        &self,
        py: Python<'_>,
        msg_idx: usize,
        ranges: &Bound<'_, PyAny>,
        dtype: &str,
        apply_alternative_row_scan: bool,
    ) -> PyResult<GribArrowArray> {
        let res = self.run_decode_ranges_with(
            py,
            msg_idx,
            ranges,
            dtype,
            apply_alternative_row_scan,
            decode_grib_ranges_arrow,
        )?;
        Ok(GribArrowArray::from_arrow_result(res))
    }

    #[pyo3(signature = (
        indices=None,
        *,
        dtype="float32",
        apply_alternative_row_scan=false,
        include_coords=false,
        metadata_keys=None,
        batch_size=1
    ))]
    fn decode_arrow_stream(
        &self,
        indices: Option<Vec<usize>>,
        dtype: &str,
        apply_alternative_row_scan: bool,
        include_coords: bool,
        metadata_keys: Option<Vec<String>>,
        batch_size: usize,
    ) -> PyResult<GribArrowStream> {
        let c_dtype = parse_compact_dtype(dtype)?;
        let msg_indices = match indices {
            Some(v) => {
                self.validate_msg_point_bounds(&v, None)?;
                v
            }
            None => (0..self.metas.len()).collect(),
        };
        let meta_cols = parse_metadata_keys(metadata_keys)?;
        GribArrowStream::new(
            Arc::clone(&self.file),
            Arc::clone(&self.metas),
            self.orig_indices.as_ref().map(Arc::clone),
            Arc::clone(&self.jump_plans),
            msg_indices,
            meta_cols,
            c_dtype,
            apply_alternative_row_scan,
            batch_size,
            StreamPlan::MultiMessage { include_coords },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "exports point-extraction Arrow RecordBatch C Stream with optional coordinates and metadata columns"
    )]
    #[pyo3(signature = (
        msg_indices,
        flat_indices,
        *,
        dtype="float64",
        apply_alternative_row_scan=false,
        latitudes=None,
        longitudes=None,
        metadata_keys=None,
        batch_size=64
    ))]
    fn extract_points_arrow_stream(
        &self,
        msg_indices: Option<Vec<usize>>,
        flat_indices: &Bound<'_, PyAny>,
        dtype: &str,
        apply_alternative_row_scan: bool,
        latitudes: Option<&Bound<'_, PyAny>>,
        longitudes: Option<&Bound<'_, PyAny>>,
        metadata_keys: Option<Vec<String>>,
        batch_size: usize,
    ) -> PyResult<GribArrowStream> {
        let c_dtype = parse_compact_dtype(dtype)?;
        let mut pts = extract_flat_indices(flat_indices)?;
        let selected_msgs = match msg_indices {
            Some(v) => v,
            None => (0..self.metas.len()).collect(),
        };
        self.validate_msg_point_bounds(&selected_msgs, pts.iter().copied().max())?;
        if !apply_alternative_row_scan {
            if let Some(&ref_msg) = selected_msgs.first() {
                if let Some((rows, cols)) =
                    gribx_core::decode::scanning::alt_row_scan_dims(&self.metas[ref_msg].grid)
                {
                    for p in &mut pts {
                        let r_idx = *p / cols;
                        let c_idx = *p % cols;
                        if r_idx < rows && (r_idx & 1) == 1 {
                            *p = r_idx * cols + (cols - 1 - c_idx);
                        }
                    }
                }
            }
        }

        let (lats_opt, lons_opt) = match (latitudes, longitudes) {
            (Some(la), Some(lo)) => {
                let la_v = extract_f64_values(la)?;
                let lo_v = extract_f64_values(lo)?;
                if la_v.len() != pts.len() || lo_v.len() != pts.len() {
                    return Err(PyValueError::new_err(format!(
                        "latitudes ({}) and longitudes ({}) must match flat_indices length ({})",
                        la_v.len(),
                        lo_v.len(),
                        pts.len()
                    )));
                }
                (Some(Arc::new(la_v)), Some(Arc::new(lo_v)))
            }
            (None, None) => (None, None),
            _ => {
                return Err(PyValueError::new_err(
                    "latitudes and longitudes must either both be provided or both be None",
                ));
            }
        };

        let meta_cols = parse_metadata_keys(metadata_keys)?;
        let (ranges, gather_map, _) = coalesce_point_indices(pts.iter().copied());

        GribArrowStream::new(
            Arc::clone(&self.file),
            Arc::clone(&self.metas),
            self.orig_indices.as_ref().map(Arc::clone),
            Arc::clone(&self.jump_plans),
            selected_msgs,
            meta_cols,
            c_dtype,
            apply_alternative_row_scan,
            batch_size,
            StreamPlan::PointExtraction {
                flat_indices: Arc::new(pts),
                ranges: Arc::new(ranges),
                gather_map: Arc::new(gather_map),
                latitudes: lats_opt,
                longitudes: lons_opt,
            },
        )
    }

    #[pyo3(signature = (msg_indices, ranges, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn decode_ranges_batch<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        ranges: &Bound<'py, PyAny>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c_dtype = parse_compact_dtype(dtype)?;
        let range_specs = extract_ranges(ranges)?;
        let total_pts = range_specs
            .iter()
            .try_fold(0usize, |acc, r| acc.checked_add(r.len))
            .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
        for &idx in &msg_indices {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
            let fi = self.resolve_file_idx(idx);
            let n_points = gribx_core::decode::decoded_value_count(
                self.file.submessage_bytes(fi),
                &self.file.submessages()[fi],
                &self.metas[idx].grid,
            );
            for r in &range_specs {
                let end = r
                    .start
                    .checked_add(r.len)
                    .ok_or_else(|| PyValueError::new_err("range start + len overflow"))?;
                if end > n_points {
                    return Err(PyValueError::new_err(format!(
                        "range [{}..{end}) exceeds grid numberOfPoints {n_points} at index {idx}",
                        r.start
                    )));
                }
            }
        }
        self.decode_ranges_batch_to_py(
            py,
            msg_indices,
            range_specs,
            total_pts,
            None,
            total_pts,
            c_dtype,
            missing_value,
            apply_alternative_row_scan,
        )
    }

    #[pyo3(signature = (msg_indices, flat_indices, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false))]
    fn extract_points<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        flat_indices: &Bound<'py, PyAny>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let c_dtype = parse_compact_dtype(dtype)?;
        let pts = extract_flat_indices(flat_indices)?;
        let n_out_pts = pts.len();
        self.validate_msg_point_bounds(&msg_indices, pts.iter().copied().max())?;

        if msg_indices.is_empty() || n_out_pts == 0 {
            return Ok(alloc_empty_array2(
                py,
                msg_indices.len(),
                n_out_pts,
                c_dtype,
            ));
        }

        let (ranges, gather_map, n_unique) = coalesce_point_indices(pts.iter().copied());
        self.decode_ranges_batch_to_py(
            py,
            msg_indices,
            ranges,
            n_out_pts,
            Some(gather_map),
            n_unique,
            c_dtype,
            missing_value,
            apply_alternative_row_scan,
        )
    }

    #[pyo3(signature = (msg_idx, ranges, apply_alternative_row_scan=false))]
    fn plan_submessage_byte_ranges<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        ranges: &Bound<'py, PyAny>,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let range_specs = extract_ranges(ranges)?;
        let file_idx = self.resolve_file_idx(msg_idx);
        let sub = &self.file.submessages()[file_idx];
        let grid = &self.metas[msg_idx].grid;
        let opts = DecodeOptions {
            apply_alternative_row_scan,
            ..DecodeOptions::default()
        };
        let planned = plan_submessage_byte_ranges_with_options(
            self.file.submessage_bytes(file_idx),
            sub,
            grid,
            &range_specs,
            opts,
        )
        .map_err(|e| decode_err_to_py(py, e))?;
        let Some(byte_ranges) = planned else {
            return Ok(None);
        };

        let data_sec_offset = if sub.edition == 1 {
            sub.sections[4].map(|s| s.offset).unwrap_or(sub.msg_offset)
        } else {
            sub.sections[7].map(|s| s.offset).unwrap_or(sub.msg_offset)
        };
        let logical_msg_off = self.file.logical_msg_offset(file_idx);
        let list = PyList::empty(py);
        for br in byte_ranges {
            let msg_rel_offset =
                data_sec_offset.saturating_sub(sub.msg_offset) + br.section7_rel_offset;
            let d = PyDict::new(py);
            d.set_item("section7_rel_offset", br.section7_rel_offset)?;
            d.set_item("byte_len", br.byte_len)?;
            d.set_item("start_point", br.start_point)?;
            d.set_item("point_count", br.point_count)?;
            d.set_item("msg_rel_offset", msg_rel_offset)?;
            d.set_item("file_offset", logical_msg_off + msg_rel_offset)?;
            list.append(d)?;
        }
        Ok(Some(list))
    }

    fn grid_hash(&self, index: usize) -> PyResult<String> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        Ok(self.metas[index].md5_grid_section.clone())
    }

    fn msg_offset(&self, index: usize) -> PyResult<usize> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        Ok(self.metas[index].msg_offset)
    }

    #[pyo3(signature = (clat, clon, uuid=None, grid_hash=None, number_of_grid_in_reference=None))]
    fn set_unstructured_coords(
        &self,
        clat: &Bound<'_, PyAny>,
        clon: &Bound<'_, PyAny>,
        uuid: Option<&str>,
        grid_hash: Option<&str>,
        number_of_grid_in_reference: Option<u8>,
    ) -> PyResult<()> {
        let lats: Arc<[f64]> = Arc::from(extract_f64_values(clat)?);
        let lons: Arc<[f64]> = Arc::from(extract_f64_values(clon)?);
        if lats.len() != lons.len() {
            return Err(PyValueError::new_err(format!(
                "clat length {} does not match clon length {}",
                lats.len(),
                lons.len()
            )));
        }
        let mut guard = self
            .unstructured_coords
            .write()
            .map_err(|_| PyValueError::new_err("unstructured_coords lock poisoned"))?;
        insert_unstructured_pair(
            &mut guard,
            &self.metas,
            (lats, lons),
            uuid,
            grid_hash,
            number_of_grid_in_reference,
        );
        Ok(())
    }

    #[pyo3(signature = (msg_idx, polygon, include_coords=true, clat=None, clon=None))]
    fn plan_polygon_ranges<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        polygon: Vec<(f64, f64)>,
        include_coords: bool,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let meta = &self.metas[msg_idx];
        let grid = self.effective_grid_for_msg(py, msg_idx, clat, clon)?;
        let plan = detach_scoped(py, move || {
            let poly = GeoPolygon::new(&polygon)?;
            plan_polygon_ranges(&grid, &poly, include_coords)
        })
        .map_err(|e| decode_err_to_py(py, e))?;
        polygon_plan_to_pydict(py, meta, plan, include_coords)
    }

    #[pyo3(signature = (msg_idx, lat_min, lat_max, lon_min, lon_max, include_coords=true, clat=None, clon=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "accepts optional unstructured clat/clon coordinates alongside bbox bounds"
    )]
    fn plan_bbox_ranges<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        lat_min: f64,
        lat_max: f64,
        lon_min: f64,
        lon_max: f64,
        include_coords: bool,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let meta = &self.metas[msg_idx];
        let grid = self.effective_grid_for_msg(py, msg_idx, clat, clon)?;
        let plan = detach_scoped(py, move || {
            plan_bbox_ranges(&grid, lat_min, lat_max, lon_min, lon_max, include_coords)
        })
        .map_err(|e| decode_err_to_py(py, e))?;
        polygon_plan_to_pydict(py, meta, plan, include_coords)
    }

    #[pyo3(signature = (msg_idx, lat, lon, clat=None, clon=None))]
    fn nearest_point<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        lat: f64,
        lon: f64,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(usize, f64, f64)> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let grid = self.effective_grid_for_msg(py, msg_idx, clat, clon)?;
        detach_serial(py, move || nearest_point_index(&grid, lat, lon))
            .map_err(|e| decode_err_to_py(py, e))
    }

    #[pyo3(signature = (msg_indices, per_msg_ranges, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false, expected_grid_hash=None))]
    fn decode_moving_windows<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        per_msg_ranges: Vec<Bound<'py, PyAny>>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
        expected_grid_hash: Option<&str>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let c_dtype = parse_compact_dtype(dtype)?;
        if msg_indices.len() != per_msg_ranges.len() {
            return Err(PyValueError::new_err(format!(
                "msg_indices len ({}) must match per_msg_ranges len ({})",
                msg_indices.len(),
                per_msg_ranges.len()
            )));
        }
        let mut parsed_ranges: Vec<Vec<RangeSpec>> = Vec::with_capacity(per_msg_ranges.len());
        let mut row_offsets: Vec<usize> = Vec::with_capacity(msg_indices.len() + 1);
        let mut lengths: Vec<i64> = Vec::with_capacity(msg_indices.len());
        row_offsets.push(0);
        let mut total_pts = 0usize;

        for (pos, (&idx, r_obj)) in msg_indices.iter().zip(per_msg_ranges.iter()).enumerate() {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
            let raw_rvec = extract_ranges(&r_obj)?;
            let n_points = self.metas[idx].grid.number_of_points;
            let mut row_pts = 0usize;
            let mut rvec: Vec<RangeSpec> = Vec::with_capacity(raw_rvec.len());
            for r in raw_rvec {
                let end = r
                    .start
                    .checked_add(r.len)
                    .ok_or_else(|| PyValueError::new_err("range start + len overflow"))?;
                if end > n_points {
                    return Err(PyValueError::new_err(format!(
                        "range [{}..{end}) exceeds grid numberOfPoints {n_points} at request {pos} (submessage {idx})",
                        r.start
                    )));
                }
                if r.len == 0 {
                    continue;
                }
                row_pts = row_pts
                    .checked_add(r.len)
                    .ok_or_else(|| PyValueError::new_err("window point count overflow"))?;
                // Preserve exact caller order and multiplicity; coalesce only directly adjacent in-order spans.
                if let Some(prev) = rvec.last_mut() {
                    if prev.start + prev.len == r.start {
                        prev.len += r.len;
                        continue;
                    }
                }
                rvec.push(r);
            }
            total_pts = total_pts.checked_add(row_pts).ok_or_else(|| {
                PyValueError::new_err("total grouped decode point count overflow")
            })?;
            lengths
                .push(i64::try_from(row_pts).map_err(|_| PyValueError::new_err("len overflow"))?);
            row_offsets.push(total_pts);
            parsed_ranges.push(rvec);
        }

        if let Some(expected) = expected_grid_hash {
            validate_grid_hash(&self.metas, &msg_indices, expected)
                .map_err(|e| decode_err_to_py(py, e))?;
        }

        let len_arr = PyArray1::from_vec(py, lengths).into_any();
        if total_pts == 0 {
            return Ok((alloc_empty_array1(py, c_dtype), len_arr));
        }

        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let expected_owned = expected_grid_hash.map(str::to_string);
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let jump_plans = Arc::clone(&self.jump_plans);
        let (arr, ()) = fill_array1_scoped(
            py,
            total_pts,
            c_dtype,
            move |os| match os {
                OutputSlice::F32(out_slice) => decode_grouped_ranges_f32(
                    &file,
                    &metas,
                    orig_indices.as_deref(),
                    &jump_plans,
                    &msg_indices,
                    &parsed_ranges,
                    opts,
                    expected_owned.as_deref(),
                    out_slice,
                    &row_offsets,
                ),
                OutputSlice::F64(out_slice) => decode_grouped_ranges_f64(
                    &file,
                    &metas,
                    orig_indices.as_deref(),
                    &jump_plans,
                    &msg_indices,
                    &parsed_ranges,
                    opts,
                    expected_owned.as_deref(),
                    out_slice,
                    &row_offsets,
                ),
            },
            decode_err_to_py,
        )?;
        Ok((arr, len_arr))
    }

    #[pyo3(signature = (msg_indices, polygon, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=None, expected_grid_hash=None, clat=None, clon=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "accepts optional unstructured clat/clon coordinates alongside polygon extraction options"
    )]
    fn extract_polygon_values<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        polygon: Vec<(f64, f64)>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: Option<bool>,
        expected_grid_hash: Option<&str>,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let c_dtype = parse_compact_dtype(dtype)?;
        if msg_indices.is_empty() {
            return Err(PyValueError::new_err(
                "extract_polygon_values requires at least one message index",
            ));
        }
        for &idx in &msg_indices {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
        }
        let first_hash = self.metas[msg_indices[0]].md5_grid_section.clone();
        let guard_hash = expected_grid_hash.unwrap_or(&first_hash);
        validate_grid_hash(&self.metas, &msg_indices, guard_hash)
            .map_err(|e| decode_err_to_py(py, e))?;

        let first_grid = self.effective_grid_for_msg(py, msg_indices[0], clat, clon)?;
        let alt_scan = apply_alternative_row_scan.unwrap_or_else(|| {
            first_grid.pl.is_none()
                && first_grid.ni.is_some()
                && first_grid.nj.is_some()
                && first_grid.alternative_row_scanning
        });

        let plan = detach_scoped(py, move || {
            let poly = GeoPolygon::new(&polygon)?;
            plan_polygon_ranges(&first_grid, &poly, true)
        })
        .map_err(|e| decode_err_to_py(py, e))?;

        let total_pts = plan.total_points;
        let values_any = self.decode_ranges_batch_to_py(
            py,
            msg_indices,
            plan.ranges.clone(),
            total_pts,
            None,
            total_pts,
            c_dtype,
            missing_value,
            alt_scan,
        )?;

        let out = PyDict::new(py);
        out.set_item("values", values_any)?;
        out.set_item("latitudes", PyArray1::from_vec(py, plan.latitudes))?;
        out.set_item("longitudes", PyArray1::from_vec(py, plan.longitudes))?;
        let ranges_list = PyList::new(py, plan.ranges.iter().map(|r| (r.start, r.len)))?;
        out.set_item("ranges", ranges_list)?;
        out.set_item("total_points", total_pts)?;
        out.set_item("md5GridSection", first_hash)?;
        Ok(out)
    }

    fn raw_message_bytes<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.raw_message(py, index)
    }

    fn raw_message<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyBytes>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let file_idx = self.resolve_file_idx(index);
        let sub = &self.file.submessages()[file_idx];
        let raw =
            &self.file.submessage_bytes(file_idx)[sub.msg_offset..sub.msg_offset + sub.msg_len];
        Ok(PyBytes::new(py, raw))
    }

    #[pyo3(signature = (index, clat=None, clon=None))]
    fn grid_coordinates<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let grid = self.effective_grid_for_msg(py, index, clat, clon)?;
        let coords = build_grid_coordinates(&grid).map_err(|e| decode_err_to_py(py, e))?;
        let d = grid_coords_to_pydict(py, coords, grid.j_points_are_consecutive)?;
        enrich_grid_coords_pydict(py, &d, &grid)?;
        Ok(d)
    }

    #[pyo3(signature = (lat, lon, k=1, index=0, lsm=None, clat=None, clon=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "accepts optional unstructured clat/clon coordinates alongside nearest_points args"
    )]
    fn nearest_points<'py>(
        &self,
        py: Python<'py>,
        lat: f64,
        lon: f64,
        k: usize,
        index: usize,
        lsm: Option<&Bound<'py, PyAny>>,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (pts, _) = self.nearest_points_inner(py, lat, lon, k, index, lsm, clat, clon)?;
        nearest_points_to_pylist(py, &pts)
    }

    #[pyo3(signature = (lat, lon, k=1, index=0, lsm=None, clat=None, clon=None))]
    #[expect(
        clippy::too_many_arguments,
        reason = "accepts optional unstructured clat/clon coordinates alongside nearest_points_with_stats args"
    )]
    fn nearest_points_with_stats<'py>(
        &self,
        py: Python<'py>,
        lat: f64,
        lon: f64,
        k: usize,
        index: usize,
        lsm: Option<&Bound<'py, PyAny>>,
        clat: Option<&Bound<'py, PyAny>>,
        clon: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
        let (pts, stats) = self.nearest_points_inner(py, lat, lon, k, index, lsm, clat, clon)?;
        Ok((
            nearest_points_to_pylist(py, &pts)?,
            nearest_stats_to_pydict(py, stats)?,
        ))
    }

    #[pyo3(signature = (index=0, include_coords=false))]
    fn grid_spec<'py>(
        &self,
        py: Python<'py>,
        index: usize,
        include_coords: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let meta = &self.metas[index];
        let d = grid_spec_to_pydict(py, meta)?;
        if include_coords
            && matches!(
                meta.grid.grid_type.as_str(),
                "unstructured_grid" | "triangular_grid"
            )
        {
            let grid = self.effective_grid_for_msg(py, index, None, None)?;
            if let (Some(lats), Some(lons)) = (
                grid.injected_latitudes.as_deref(),
                grid.injected_longitudes.as_deref(),
            ) {
                d.set_item("latitudes", PyArray1::from_slice(py, lats))?;
                d.set_item("longitudes", PyArray1::from_slice(py, lons))?;
            } else if grid.grid_type == "triangular_grid" {
                if let Some(ExtendedGridInfo::Triangular(t)) = grid.ext.as_deref() {
                    if let Ok((lats, lons)) = t.latlons() {
                        d.set_item("latitudes", PyArray1::from_vec(py, lats))?;
                        d.set_item("longitudes", PyArray1::from_vec(py, lons))?;
                    }
                }
            }
        }
        Ok(d)
    }

    #[pyo3(signature = (index=None, filter_by_keys=None))]
    fn vertical_coords<'py>(
        &self,
        py: Python<'py>,
        index: Option<usize>,
        filter_by_keys: Option<Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        vertical_coords_to_pydict(
            py,
            &self.file,
            &self.metas,
            self.orig_indices.as_deref(),
            index,
            filter_by_keys,
        )
    }

    fn jump_info(&self, py: Python<'_>, msg_idx: usize) -> PyResult<Option<PyJumpInfo>> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let file_idx = self.resolve_file_idx(msg_idx);
        let sub = &self.file.submessages()[file_idx];
        let grid = &self.metas[msg_idx].grid;
        let mut ji =
            JumpInfo::from_submessage(self.file.submessage_bytes(file_idx), sub, grid, msg_idx)
                .map_err(|e| decode_err_to_py(py, e))?;
        if let Some(ref mut info) = ji {
            info.msg_offset = self.file.logical_msg_offset(file_idx) as u64;
        }
        Ok(ji.map(|inner| PyJumpInfo { inner }))
    }

    fn build_jump_infos(&self, py: Python<'_>) -> PyResult<Vec<PyJumpInfo>> {
        let mut out = Vec::new();
        for msg_idx in 0..self.metas.len() {
            if let Some(ji) = self.jump_info(py, msg_idx)? {
                out.push(ji);
            }
        }
        Ok(out)
    }

    #[pyo3(signature = (msg_idx, ranges, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false, jump_info=None))]
    fn decode_ranges_with_stats<'py>(
        &self,
        py: Python<'py>,
        msg_idx: usize,
        ranges: &Bound<'py, PyAny>,
        dtype: &str,
        missing_value: f64,
        apply_alternative_row_scan: bool,
        jump_info: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyAny>, PyJumpStats)> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let range_specs = extract_ranges(ranges)?;
        let total_pts = range_specs
            .iter()
            .try_fold(0usize, |acc, r| acc.checked_add(r.len))
            .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
        let file_idx = self.resolve_file_idx(msg_idx);
        let n_points = gribx_core::decode::decoded_value_count(
            self.file.submessage_bytes(file_idx),
            &self.file.submessages()[file_idx],
            &self.metas[msg_idx].grid,
        );
        for r in &range_specs {
            let end = r
                .start
                .checked_add(r.len)
                .ok_or_else(|| PyValueError::new_err("range start + len overflow"))?;
            if end > n_points {
                return Err(PyValueError::new_err(format!(
                    "range [{}..{end}) exceeds grid numberOfPoints {n_points}",
                    r.start
                )));
            }
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let parsed_ji = jump_info.map(extract_jump_info).transpose()?;
        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let sub = &file.submessages()[file_idx];
        let msg_offset = sub.msg_offset as u64;
        let sub_idx = sub.sub_index;
        let msg_bytes = sub.msg_len as u64;

        if total_pts == 0 {
            return Ok((alloc_empty_array1(py, c_dtype), empty_jump_stats(msg_bytes)));
        }
        let (arr, stats) = fill_array1_serial(
            py,
            total_pts,
            c_dtype,
            move |os| {
                let data = file.submessage_bytes(file_idx);
                jump_decode_from_source(
                    data,
                    msg_offset,
                    sub_idx,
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

    #[pyo3(signature = (indices=None, dtype="float32"))]
    fn estimate_working_set_bytes<'py>(
        &self,
        py: Python<'py>,
        indices: Option<Vec<usize>>,
        dtype: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let itemsize: u128 = match dtype {
            "float32" | "f32" => 4,
            "float64" | "f64" => 8,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unsupported dtype '{other}', expected 'float32' or 'float64'"
                )));
            }
        };
        let subs = self.file.submessages();
        let mut message_count: usize = 0;
        let mut compressed_bytes: u128 = 0;
        let mut decoded_bytes: u128 = 0;

        match indices {
            Some(idxs) => {
                for idx in idxs {
                    if idx >= self.metas.len() {
                        return Err(PyIndexError::new_err(format!(
                            "submessage index {idx} out of range (len={})",
                            self.metas.len()
                        )));
                    }
                    let file_idx = self.resolve_file_idx(idx);
                    message_count += 1;
                    compressed_bytes =
                        compressed_bytes.saturating_add(subs[file_idx].msg_len as u128);
                    decoded_bytes = decoded_bytes.saturating_add(
                        (gribx_core::decode::decoded_value_count(
                            self.file.submessage_bytes(file_idx),
                            &subs[file_idx],
                            &self.metas[idx].grid,
                        ) as u128)
                            .saturating_mul(itemsize),
                    );
                }
            }
            None => {
                message_count = self.metas.len();
                for idx in 0..self.metas.len() {
                    let file_idx = self.resolve_file_idx(idx);
                    compressed_bytes =
                        compressed_bytes.saturating_add(subs[file_idx].msg_len as u128);
                    decoded_bytes = decoded_bytes.saturating_add(
                        (gribx_core::decode::decoded_value_count(
                            self.file.submessage_bytes(file_idx),
                            &subs[file_idx],
                            &self.metas[idx].grid,
                        ) as u128)
                            .saturating_mul(itemsize),
                    );
                }
            }
        }

        let (shared_mmap_bytes, extra_private_bytes) = if is_registered_mmap_file(&self.file) {
            (compressed_bytes, 0u128)
        } else {
            (0u128, compressed_bytes)
        };

        let d = PyDict::new(py);
        d.set_item("message_count", message_count)?;
        d.set_item("compressed_bytes", compressed_bytes)?;
        d.set_item("decoded_bytes", decoded_bytes)?;
        d.set_item("shared_mmap_bytes", shared_mmap_bytes)?;
        d.set_item("extra_private_bytes", extra_private_bytes)?;
        Ok(d)
    }
}

fn empty_jump_stats(message_bytes: u64) -> PyJumpStats {
    PyJumpStats {
        bytes_read: 0,
        message_bytes,
        ranges_before: 0,
        ranges_after: 0,
        strategy: "empty".to_string(),
    }
}

impl GribIndex {
    fn run_decode_ranges_with<T: Send>(
        &self,
        py: Python<'_>,
        msg_idx: usize,
        ranges: &Bound<'_, PyAny>,
        dtype: &str,
        apply_alternative_row_scan: bool,
        decode_fn: impl FnOnce(
                &[u8],
                &SubmessageRef,
                &GridInfo,
                Option<&JumpPlan>,
                DecodeOptions,
                &[RangeSpec],
                CompactDtype,
            ) -> Result<T, DecodeError>
            + Send,
    ) -> PyResult<T> {
        if msg_idx >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={})",
                self.metas.len()
            )));
        }
        let c_dtype = parse_compact_dtype(dtype)?;
        let range_specs = extract_ranges(ranges)?;
        let file_idx = self.resolve_file_idx(msg_idx);
        let n_points = gribx_core::decode::decoded_value_count(
            self.file.submessage_bytes(file_idx),
            &self.file.submessages()[file_idx],
            &self.metas[msg_idx].grid,
        );
        for r in &range_specs {
            let end = r
                .start
                .checked_add(r.len)
                .ok_or_else(|| PyValueError::new_err("range start + len overflow"))?;
            if end > n_points {
                return Err(PyValueError::new_err(format!(
                    "range [{}..{end}) exceeds grid numberOfPoints {n_points}",
                    r.start
                )));
            }
        }
        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let jump_plans = Arc::clone(&self.jump_plans);
        detach_serial(py, move || {
            let plan = get_or_build_jump_plan(
                &file,
                &metas,
                orig_indices.as_deref(),
                &jump_plans,
                msg_idx,
            )?;
            let sub = &file.submessages()[file_idx];
            let grid = &metas[msg_idx].grid;
            decode_fn(
                file.submessage_bytes(file_idx),
                sub,
                grid,
                Some(plan),
                opts,
                &range_specs,
                c_dtype,
            )
        })
        .map_err(|e| decode_err_to_py(py, e))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared PyO3 helper decodes batched ranges with optional gather map, dtype, and row-scan options into a NumPy array"
    )]
    fn decode_ranges_batch_to_py<'py>(
        &self,
        py: Python<'py>,
        msg_indices: Vec<usize>,
        ranges: Vec<RangeSpec>,
        row_stride: usize,
        gather_map: Option<Vec<usize>>,
        unique_len: usize,
        dtype: CompactDtype,
        missing_value: f64,
        apply_alternative_row_scan: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = msg_indices.len();
        if rows == 0 || row_stride == 0 {
            return Ok(alloc_empty_array2(py, rows, row_stride, dtype));
        }
        let opts = DecodeOptions {
            missing_value,
            apply_alternative_row_scan,
        };
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let jump_plans = Arc::clone(&self.jump_plans);
        let (arr, ()) = fill_array2_with_scope(
            py,
            rows,
            row_stride,
            dtype,
            rows > 1,
            move |os| {
                decode_ranges_batch(
                    &file,
                    &metas,
                    orig_indices.as_deref(),
                    &jump_plans,
                    &msg_indices,
                    row_stride,
                    opts,
                    &ranges,
                    gather_map.as_deref(),
                    unique_len,
                    os,
                )
            },
            decode_err_to_py,
        )?;
        Ok(arr)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards optional unstructured clat/clon coordinates to nearest_points_with_stats"
    )]
    fn nearest_points_inner(
        &self,
        py: Python<'_>,
        lat: f64,
        lon: f64,
        k: usize,
        index: usize,
        lsm: Option<&Bound<'_, PyAny>>,
        clat: Option<&Bound<'_, PyAny>>,
        clon: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Vec<NearestPoint>, NearestDecodeStats)> {
        if index >= self.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {index} out of range (len={})",
                self.metas.len()
            )));
        }
        let grid = self.effective_grid_for_msg(py, index, clat, clon)?;
        let extracted_lsm = extract_lsm_constraint(lsm)?;
        let file = Arc::clone(&self.file);
        let metas = Arc::clone(&self.metas);
        let orig_indices = self.orig_indices.as_ref().map(Arc::clone);
        let jump_plans = Arc::clone(&self.jump_plans);
        detach_serial(py, move || {
            let file_idx = map_orig_idx(orig_indices.as_deref(), index);
            let data = file.submessage_bytes(file_idx);
            let sub = &file.submessages()[file_idx];
            let plan =
                get_or_build_jump_plan(&file, &metas, orig_indices.as_deref(), &jump_plans, index)?;
            let lsm_c = match &extracted_lsm {
                ExtractedLsm::None => LsmConstraint::None,
                ExtractedLsm::SelfValues => LsmConstraint::SelfValues { threshold: 0.5 },
                ExtractedLsm::Mask(mask) => LsmConstraint::Mask(mask.as_slice()),
            };
            nearest_points_with_stats(data, sub, &grid, Some(plan), lat, lon, k, lsm_c)
        })
        .map_err(|e| decode_err_to_py(py, e))
    }
}

fn grid_spec_to_pydict<'py>(
    py: Python<'py>,
    meta: &SubmessageMeta,
) -> PyResult<Bound<'py, PyDict>> {
    let g = &meta.grid;
    let (family, grid_name, gaussian_kind) = grid_family_and_name(g);
    let d = PyDict::new(py);
    d.set_item("family", family)?;
    d.set_item("grid_type", &g.grid_type)?;
    d.set_item("template_number", g.grid_definition_template_number)?;
    d.set_item("number_of_points", g.number_of_points)?;
    d.set_item("md5_grid_section", &meta.md5_grid_section)?;

    let scanning = PyDict::new(py);
    scanning.set_item("i_scans_negatively", g.i_scans_negatively)?;
    scanning.set_item("j_scans_positively", g.j_scans_positively)?;
    scanning.set_item("j_points_are_consecutive", g.j_points_are_consecutive)?;
    scanning.set_item("alternative_row_scanning", g.alternative_row_scanning)?;
    d.set_item("scanning", scanning)?;

    d.set_item("uv_relative_to_grid", g.uv_relative_to_grid != 0)?;

    let earth = PyDict::new(py);
    earth.set_item("is_oblate", g.earth_is_oblate)?;
    earth.set_item("radius_m", g.earth_radius_metres)?;
    earth.set_item("major_axis_m", g.earth_major_axis_metres)?;
    earth.set_item("minor_axis_m", g.earth_minor_axis_metres)?;
    d.set_item("earth", earth)?;

    match family {
        "regular_gg" | "reduced_gg" => {
            d.set_item("N", g.n)?;
            match g.pl.as_ref() {
                Some(pl) => d.set_item("pl", PyList::new(py, pl.iter().copied())?)?,
                None => d.set_item("pl", py.None())?,
            }
            d.set_item("is_octahedral", gaussian_kind == Some("octahedral"))?;
            d.set_item("gaussian_kind", gaussian_kind)?;
            d.set_item("grid_name", grid_name)?;
            d.set_item("ni", g.ni)?;
            d.set_item("nj", g.nj)?;
            d.set_item("lat_first", g.lat_first)?;
            d.set_item("lat_last", g.lat_last)?;
            d.set_item("lon_first", g.lon_first)?;
            d.set_item("lon_last", g.lon_last)?;
            d.set_item("di", g.di)?;
        }
        "regular_ll" => {
            d.set_item("ni", g.ni)?;
            d.set_item("nj", g.nj)?;
            d.set_item("lat_first", g.lat_first)?;
            d.set_item("lat_last", g.lat_last)?;
            d.set_item("lon_first", g.lon_first)?;
            d.set_item("lon_last", g.lon_last)?;
            d.set_item("di", g.di)?;
            d.set_item("dj", g.dj)?;
        }
        "reduced_ll" => {
            match g.pl.as_ref() {
                Some(pl) => d.set_item("pl", PyList::new(py, pl.iter().copied())?)?,
                None => d.set_item("pl", py.None())?,
            }
            d.set_item("ni", g.ni)?;
            d.set_item("nj", g.nj)?;
            d.set_item("lat_first", g.lat_first)?;
            d.set_item("lat_last", g.lat_last)?;
            d.set_item("lon_first", g.lon_first)?;
            d.set_item("lon_last", g.lon_last)?;
            d.set_item("di", g.di)?;
            d.set_item("dj", g.dj)?;
        }
        "healpix" => {
            d.set_item("nside", g.n)?;
            d.set_item("ordering", g.ordering_convention.as_deref())?;
            d.set_item("grid_point_position", g.grid_point_position)?;
            d.set_item("grid_name", grid_name)?;
            d.set_item("lon_first", g.lon_first)?;
        }
        "projection" | "bifourier" => {
            d.set_item("projection", &g.grid_type)?;
            d.set_item("ni", g.ni)?;
            d.set_item("nj", g.nj)?;
            d.set_item("lat_first", g.lat_first)?;
            d.set_item("lon_first", g.lon_first)?;
            d.set_item("lat_last", g.lat_last)?;
            d.set_item("lon_last", g.lon_last)?;
            d.set_item("di", g.di)?;
            d.set_item("dj", g.dj)?;
            d.set_item("dx_m", g.dx_metres)?;
            d.set_item("dy_m", g.dy_metres)?;
            d.set_item("lad", g.lad)?;
            d.set_item("lov", g.lov)?;
            d.set_item("latin1", g.latin1)?;
            d.set_item("latin2", g.latin2)?;
            d.set_item("orientation_of_grid", g.orientation_of_grid)?;
            d.set_item("south_pole_on_plane", g.south_pole_on_plane)?;
            d.set_item("lat_south_pole", g.lat_south_pole)?;
            d.set_item("lon_south_pole", g.lon_south_pole)?;
            d.set_item("angle_of_rotation", g.angle_of_rotation)?;
            if let Some(ref proj) = g.projection {
                match proj {
                    ProjectionGrid::Laea(l) => {
                        d.set_item("standard_parallel", l.standard_parallel)?;
                        d.set_item("central_longitude", l.central_longitude)?;
                    }
                    ProjectionGrid::SpaceView(sv) => {
                        d.set_item("lap", sv.lap)?;
                        d.set_item("lop", sv.lop)?;
                        d.set_item("xp", sv.xp)?;
                        d.set_item("yp", sv.yp)?;
                        d.set_item("orientation", sv.orientation)?;
                        d.set_item("nr", sv.nr)?;
                        d.set_item("xo", sv.xo)?;
                        d.set_item("yo", sv.yo)?;
                        d.set_item("dx", sv.dx)?;
                        d.set_item("dy", sv.dy)?;
                    }
                    ProjectionGrid::TransverseMercator(tm) => {
                        d.set_item("lat0", tm.lat0)?;
                        d.set_item("lon0", tm.lon0)?;
                        d.set_item("scale_factor", tm.scale_factor)?;
                        d.set_item("false_easting", tm.false_easting)?;
                        d.set_item("false_northing", tm.false_northing)?;
                        d.set_item("di_m", tm.di_metres)?;
                        d.set_item("dj_m", tm.dj_metres)?;
                        d.set_item("x1", tm.x1)?;
                        d.set_item("y1", tm.y1)?;
                        d.set_item("x2", tm.x2)?;
                        d.set_item("y2", tm.y2)?;
                    }
                    ProjectionGrid::StretchedRotated(sr) => {
                        if sr.kind.has_stretching() {
                            d.set_item("stretching_factor", sr.stretching_factor)?;
                            d.set_item("lat_stretching_pole", sr.lat_stretching_pole)?;
                            d.set_item("lon_stretching_pole", sr.lon_stretching_pole)?;
                        }
                    }
                    ProjectionGrid::Albers(_) | ProjectionGrid::Unstructured(_) => {}
                }
            }
        }
        "spherical_harmonics" => {
            d.set_item("J", g.j_param)?;
            d.set_item("K", g.k_param)?;
            d.set_item("M", g.m_param)?;
            let trunc = PyDict::new(py);
            trunc.set_item("J", g.j_param)?;
            trunc.set_item("K", g.k_param)?;
            trunc.set_item("M", g.m_param)?;
            d.set_item("truncation", trunc)?;
            d.set_item("grid_name", grid_name)?;
        }
        "unstructured" => {
            if let Some(ProjectionGrid::Unstructured(u)) = g.projection.as_ref() {
                d.set_item("uuid", u.uuid_hyphenated())?;
                d.set_item("number_of_grid_used", u.number_of_grid_used)?;
                d.set_item("number_of_grid_in_reference", u.number_of_grid_in_reference)?;
            } else {
                d.set_item("uuid", py.None())?;
                d.set_item("number_of_grid_used", py.None())?;
                d.set_item("number_of_grid_in_reference", py.None())?;
            }
        }
        _ => {}
    }

    for (k, v) in grid_spec_enrichment(g) {
        match v {
            GridSpecField::Bool(b) => d.set_item(k, b)?,
            GridSpecField::Int(i) => d.set_item(k, i)?,
            GridSpecField::Float(f) => d.set_item(k, f)?,
            GridSpecField::Str(s) => d.set_item(k, s)?,
            GridSpecField::FloatList(vs) => d.set_item(k, PyList::new(py, vs)?)?,
            GridSpecField::IntList(vs) => d.set_item(k, PyList::new(py, vs)?)?,
        }
    }

    Ok(d)
}

fn populate_vertical_entry<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    tol: &str,
    levels: &[f64],
    nv: usize,
    pv: Option<&[f64]>,
    gen_vert: Option<GenVertHeightCoords>,
) -> PyResult<()> {
    let (coord_system, units) = vertical_coordinate_system_and_units(tol);
    let is_hybrid = tol == "hybrid";
    let n_model_levels = if is_hybrid && nv >= 2 && nv % 2 == 0 {
        Some(nv / 2 - 1)
    } else {
        None
    };
    let (ak, bk) = if is_hybrid {
        match pv {
            Some(pv_slice) if nv >= 2 && nv % 2 == 0 && pv_slice.len() >= nv => {
                let half = nv / 2;
                (Some(&pv_slice[..half]), Some(&pv_slice[half..nv]))
            }
            Some(pv_slice) if pv_slice.len() >= 2 && pv_slice.len() % 2 == 0 => {
                let half = pv_slice.len() / 2;
                (Some(&pv_slice[..half]), Some(&pv_slice[half..]))
            }
            _ => (None, None),
        }
    } else {
        (None, None)
    };

    d.set_item("type_of_level", tol)?;
    d.set_item("coordinate_system", coord_system)?;
    d.set_item("units", units)?;
    d.set_item("levels", PyList::new(py, levels.iter().copied())?)?;
    d.set_item("nv", nv)?;
    d.set_item("n_model_levels", n_model_levels)?;
    match pv {
        Some(s) => d.set_item("pv", PyList::new(py, s.iter().copied())?)?,
        None => d.set_item("pv", py.None())?,
    }
    match ak {
        Some(s) => d.set_item("ak", PyList::new(py, s.iter().copied())?)?,
        None => d.set_item("ak", py.None())?,
    }
    match bk {
        Some(s) => d.set_item("bk", PyList::new(py, s.iter().copied())?)?,
        None => d.set_item("bk", py.None())?,
    }
    if let Some(gv) = gen_vert {
        d.set_item("nlev", gv.nlev)?;
        d.set_item("numberOfVGridUsed", gv.number_of_vgrid_used)?;
        d.set_item("uuidOfVGrid", gv.uuid_hex())?;
    } else {
        d.set_item("nlev", py.None())?;
        d.set_item("numberOfVGridUsed", py.None())?;
        d.set_item("uuidOfVGrid", py.None())?;
    }
    Ok(())
}

fn vertical_coords_to_pydict<'py>(
    py: Python<'py>,
    file: &GribFile,
    metas: &[SubmessageMeta],
    orig_indices: Option<&[usize]>,
    index: Option<usize>,
    filter_by_keys: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let matched_indices: Vec<usize> = if let Some(idx) = index {
        if idx >= metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {idx} out of range (len={})",
                metas.len()
            )));
        }
        vec![idx]
    } else {
        if metas.is_empty() {
            return Err(PyValueError::new_err("GribIndex contains no submessages"));
        }
        let mut filter_specs: Vec<(KeySpec, Vec<FilterScalarValue>)> = Vec::new();
        if let Some(fbk) = filter_by_keys.as_ref() {
            for (k_obj, v_obj) in fbk.iter() {
                let k_str = k_obj.extract::<String>()?;
                let spec = compile_key_spec(&k_str).ok_or_else(|| {
                    PyValueError::new_err(format!("unsupported filter key '{k_str}'"))
                })?;
                let choices = parse_filter_choices_for_key(&k_str, &v_obj)?;
                filter_specs.push((spec, choices));
            }
        }
        let mut out = Vec::new();
        for (i, meta) in metas.iter().enumerate() {
            let file_idx = map_orig_idx(orig_indices, i);
            let mut ok = true;
            for (spec, choices) in &filter_specs {
                if !matches_key_spec_choices(meta, *spec, Some((file, file_idx)), choices) {
                    ok = false;
                    break;
                }
            }
            if ok {
                out.push(i);
            }
        }
        if out.is_empty() {
            return Err(PyValueError::new_err(
                "no submessages matched filter_by_keys",
            ));
        }
        out
    };

    struct VerticalGroup<'a> {
        tol: &'a str,
        seen_levels: std::collections::HashSet<u64>,
        levels: Vec<f64>,
        nv: usize,
        pv: Option<Vec<f64>>,
        gen_vert: Option<GenVertHeightCoords>,
    }

    let mut groups: HashMap<&str, VerticalGroup<'_>> = HashMap::new();
    let mut primary_tol: Option<&str> = None;

    for &i in &matched_indices {
        let meta = &metas[i];
        let tol = meta.resolved.type_of_level.as_str();
        if primary_tol.is_none() {
            primary_tol = Some(tol);
        }
        let group = groups.entry(tol).or_insert_with(|| VerticalGroup {
            tol,
            seen_levels: std::collections::HashSet::new(),
            levels: Vec::new(),
            nv: meta.grid.nv,
            pv: None,
            gen_vert: None,
        });
        let lvl = meta.resolved.level;
        let bits = if lvl == 0.0 { 0.0_f64 } else { lvl }.to_bits();
        if group.seen_levels.insert(bits) {
            group.levels.push(lvl);
        }
        if group.nv == 0 && meta.grid.nv > 0 {
            group.nv = meta.grid.nv;
        }
        if group.gen_vert.is_none() && meta.gen_vert_height_coords.is_some() {
            group.gen_vert = meta.gen_vert_height_coords;
        }
        if group.pv.is_none() && meta.pv_present() {
            if let Some(ref pv) = meta.pv {
                group.pv = Some(pv.to_vec());
            } else {
                group.pv = file.read_submessage_pv(map_orig_idx(orig_indices, i));
            }
        }
    }

    for group in groups.values_mut() {
        group.levels.sort_by(f64::total_cmp);
    }

    let Some(primary_key) = primary_tol else {
        return Err(PyValueError::new_err(
            "no matched messages for vertical coords",
        ));
    };
    let primary = &groups[primary_key];
    let out = PyDict::new(py);
    populate_vertical_entry(
        py,
        &out,
        primary.tol,
        &primary.levels,
        primary.nv,
        primary.pv.as_deref(),
        primary.gen_vert,
    )?;

    if index.is_none() && groups.len() > 1 {
        let mut sorted_types: Vec<&str> = groups.keys().copied().collect();
        sorted_types.sort_unstable();
        out.set_item(
            "types_of_level",
            PyList::new(py, sorted_types.iter().copied())?,
        )?;
        let by_type = PyDict::new(py);
        for tol in sorted_types {
            let grp = &groups[tol];
            let entry = PyDict::new(py);
            populate_vertical_entry(
                py,
                &entry,
                grp.tol,
                &grp.levels,
                grp.nv,
                grp.pv.as_deref(),
                grp.gen_vert,
            )?;
            by_type.set_item(tol, entry)?;
        }
        out.set_item("by_type", by_type)?;
    }

    Ok(out)
}

fn load_registry_with_opt_overlay(
    definitions_path: Option<Vec<String>>,
) -> PyResult<Option<Registry>> {
    let Some(paths) = definitions_path else {
        return Ok(None);
    };
    if paths.is_empty() {
        return Ok(None);
    }
    let pbufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let reg = Registry::global()
        .with_overlay_paths(&pbufs)
        .map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(Some(reg))
}

#[pyfunction]
fn registry_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let info = Registry::global().info();
    let d = PyDict::new(py);
    d.set_item("eccodes_version", info.eccodes_version)?;
    d.set_item("inflate_ms", info.inflate_ms)?;
    d.set_item("compressed_bytes", info.compressed_bytes)?;
    d.set_item("estimated_heap_bytes", info.estimated_heap_bytes)?;
    d.set_item("string_count", info.string_count)?;
    d.set_item("key_count", info.key_count)?;
    d.set_item("unique_predicates", info.unique_predicates)?;
    d.set_item("total_rule_entries", info.total_rule_entries)?;
    d.set_item("scope_count", info.scope_count)?;
    d.set_item("code_table_count", info.code_table_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (path, prefer_local=false, definitions_path=None))]
fn probe_file_metadata<'py>(
    py: Python<'py>,
    path: &str,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let path_owned = path.to_string();
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;

    let results = detach_serial(py, move || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        probe_file(Path::new(&path_owned), reg, prefer_local)
    })
    .map_err(|e| PyIOError::new_err(e.to_string()))?;

    let list = PyList::empty(py);
    for meta in &results {
        list.append(resolved_to_pydict(py, meta)?)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(signature = (edition, fields, prefer_local=false, definitions_path=None))]
fn resolve_metadata<'py>(
    py: Python<'py>,
    edition: u8,
    fields: HashMap<String, i64>,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());

    let meta = match edition {
        1 => {
            let mut g1 = Grib1Fields::default();
            g1.prefer_local_concepts = prefer_local;
            g1.step_units = fields.get("stepUnits").copied().unwrap_or(1);
            g1.table2_version = fields.get("table2Version").copied().unwrap_or(128);
            g1.centre = fields.get("centre").copied().unwrap_or(98);
            g1.sub_centre = fields.get("subCentre").copied().unwrap_or(0);
            g1.indicator_of_parameter = fields.get("indicatorOfParameter").copied().unwrap_or(0);
            g1.indicator_of_type_of_level =
                fields.get("indicatorOfTypeOfLevel").copied().unwrap_or(1);
            g1.level = fields.get("level").copied();
            g1.time_range_indicator = fields.get("timeRangeIndicator").copied().unwrap_or(0);
            g1.unit_of_time_range = fields.get("unitOfTimeRange").copied().unwrap_or(1);
            g1.p1 = fields.get("P1").copied().unwrap_or(0);
            g1.p2 = fields.get("P2").copied().unwrap_or(0);
            g1.century = fields
                .get("centuryOfReferenceTimeOfData")
                .copied()
                .unwrap_or(21);
            g1.year_of_century = fields.get("yearOfCentury").copied().unwrap_or(1);
            g1.month = fields.get("month").copied().unwrap_or(1);
            g1.day = fields.get("day").copied().unwrap_or(1);
            g1.hour = fields.get("hour").copied().unwrap_or(0);
            g1.minute = fields.get("minute").copied().unwrap_or(0);
            g1.grid_definition = fields.get("gridDefinition").copied().unwrap_or(0);
            g1.mars_class = fields.get("marsClass").copied();
            g1.mars_type = fields.get("marsType").copied();
            g1.mars_stream = fields.get("marsStream").copied();
            resolve_grib1(reg, &g1)
        }
        2 => {
            let mut g2 = Grib2Fields::default();
            g2.prefer_local_concepts = prefer_local;
            g2.discipline = fields.get("discipline").copied().unwrap_or(0);
            g2.centre = fields.get("centre").copied().unwrap_or(98);
            g2.sub_centre = fields.get("subCentre").copied().unwrap_or(0);
            g2.tables_version = fields.get("tablesVersion").copied().unwrap_or(35);
            g2.parameter_category = fields.get("parameterCategory").copied().unwrap_or(0);
            g2.parameter_number = fields.get("parameterNumber").copied().unwrap_or(0);
            g2.product_definition_template_number = fields
                .get("productDefinitionTemplateNumber")
                .copied()
                .unwrap_or(0);
            g2.type_of_first_fixed_surface = fields.get("typeOfFirstFixedSurface").copied();
            g2.scale_factor_of_first_fixed_surface =
                fields.get("scaleFactorOfFirstFixedSurface").copied();
            g2.scaled_value_of_first_fixed_surface =
                fields.get("scaledValueOfFirstFixedSurface").copied();
            g2.type_of_second_fixed_surface = fields.get("typeOfSecondFixedSurface").copied();
            g2.scale_factor_of_second_fixed_surface =
                fields.get("scaleFactorOfSecondFixedSurface").copied();
            g2.scaled_value_of_second_fixed_surface =
                fields.get("scaledValueOfSecondFixedSurface").copied();
            g2.mars_class = fields.get("marsClass").copied();
            g2.mars_type = fields.get("marsType").copied();
            g2.mars_stream = fields.get("marsStream").copied();
            g2.production_status = fields
                .get("productionStatusOfProcessedData")
                .copied()
                .unwrap_or(0);
            g2.type_of_processed_data = fields.get("typeOfProcessedData").copied().unwrap_or(255);
            g2.background_process = fields.get("backgroundProcess").copied().unwrap_or(255);
            g2.generating_process_identifier = fields
                .get("generatingProcessIdentifier")
                .copied()
                .unwrap_or(0);
            g2.forecast_time = fields.get("forecastTime").copied().unwrap_or(0);
            g2.year = fields.get("year").copied().unwrap_or(2024);
            g2.month = fields.get("month").copied().unwrap_or(1);
            g2.day = fields.get("day").copied().unwrap_or(1);
            g2.hour = fields.get("hour").copied().unwrap_or(0);
            g2.minute = fields.get("minute").copied().unwrap_or(0);
            g2.step_units = fields.get("stepUnits").copied();
            resolve_grib2(reg, &g2)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {other}"
            )));
        }
    };
    resolved_to_pydict(py, &meta)
}

pub(crate) enum PyProgressArg {
    None,
    Mode(ProgressMode),
    Callback(Py<PyAny>),
}

pub(crate) fn parse_progress_arg(progress: Option<&Bound<'_, PyAny>>) -> PyResult<PyProgressArg> {
    let Some(obj) = progress else {
        return Ok(PyProgressArg::None);
    };
    if obj.is_none() {
        return Ok(PyProgressArg::None);
    }
    if obj.is_instance_of::<PyBool>() {
        let enabled: bool = obj.extract()?;
        return Ok(if enabled {
            PyProgressArg::Mode(ProgressMode::Auto)
        } else {
            PyProgressArg::None
        });
    }
    if obj.is_instance_of::<PyString>() {
        let s: &str = obj.extract()?;
        let mode = ProgressMode::parse(s).map_err(PyValueError::new_err)?;
        return Ok(match mode {
            ProgressMode::Off => PyProgressArg::None,
            other => PyProgressArg::Mode(other),
        });
    }
    if obj.is_callable() {
        return Ok(PyProgressArg::Callback(obj.clone().unbind()));
    }
    Err(PyTypeError::new_err(format!(
        "progress must be bool, 'auto'/'tty'/'line'/'off', or callable, got {}",
        obj.get_type().name()?
    )))
}

pub(crate) fn detect_py_child_worker(py: Python<'_>) -> bool {
    let Ok(sys) = py.import("sys") else {
        return false;
    };
    let Ok(modules) = sys.getattr("modules") else {
        return false;
    };
    let Ok(mp) = modules.call_method1("get", ("multiprocessing",)) else {
        return false;
    };
    if mp.is_none() {
        return false;
    }
    let Ok(proc) = mp.call_method0("current_process") else {
        return false;
    };
    let Ok(name_obj) = proc.getattr("name") else {
        return false;
    };
    let Ok(name) = name_obj.extract::<String>() else {
        return false;
    };
    name != "MainProcess"
}

pub(crate) fn path_target_name(path: &Path) -> Option<String> {
    path.file_name().and_then(|s| s.to_str()).map(str::to_owned)
}

pub(crate) fn make_stderr_reporter(
    arg: &PyProgressArg,
    compression_name: &'static str,
    total_messages: Option<usize>,
    target_name: Option<String>,
    is_child_worker: bool,
) -> Option<ProgressReporter> {
    match arg {
        PyProgressArg::Mode(mode) => {
            let rep = ProgressReporter::for_stderr(
                "WRITE",
                compression_name,
                total_messages,
                target_name,
                *mode,
                is_child_worker,
            );
            rep.is_enabled().then_some(rep)
        }
        _ => None,
    }
}

pub(crate) fn write_progress_to_pydict<'py>(
    py: Python<'py>,
    p: WriteProgress,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("messages_done", p.messages_done)?;
    d.set_item("messages_total", p.messages_total)?;
    d.set_item("raw_bytes", p.raw_bytes)?;
    d.set_item("compressed_bytes", p.compressed_bytes)?;
    d.set_item("elapsed_s", p.elapsed_s)?;
    d.set_item("done", p.done)?;
    Ok(d)
}

pub(crate) fn call_py_progress_detached(
    cb: &Py<PyAny>,
    p: WriteProgress,
    err_slot: &mut Option<PyErr>,
) -> Result<(), String> {
    Python::attach(|py| {
        let res = write_progress_to_pydict(py, p).and_then(|d| cb.call1(py, (d,)).map(|_| ()));
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                let msg = e.to_string();
                *err_slot = Some(e);
                Err(msg)
            }
        }
    })
}

pub(crate) fn run_detached_with_progress<T, F>(
    py: Python<'_>,
    progress_arg: &PyProgressArg,
    label: &'static str,
    target_name: Option<String>,
    op: F,
) -> PyResult<T>
where
    T: Send,
    F: FnOnce(Option<ProgressTarget<'_>>) -> Result<T, FilterError> + Send,
{
    let is_child_worker = detect_py_child_worker(py);
    let mut cb_py_err: Option<PyErr> = None;
    let res = detach_scoped(py, || {
        let mut cb_fn = |p: WriteProgress| -> Result<(), FilterError> {
            match progress_arg {
                PyProgressArg::Callback(cb) => call_py_progress_detached(cb, p, &mut cb_py_err)
                    .map_err(|msg| FilterError::InvalidConfig { msg }),
                _ => Ok(()),
            }
        };
        let target = match progress_arg {
            PyProgressArg::None => None,
            PyProgressArg::Mode(mode) => Some(ProgressTarget::Stderr {
                label,
                mode: *mode,
                is_child_worker,
                target_name,
            }),
            PyProgressArg::Callback(_) => Some(ProgressTarget::Callback(&mut cb_fn)),
        };
        op(target)
    });
    if let Some(py_err) = cb_py_err {
        return Err(py_err);
    }
    res.map_err(|e| filter_err_to_py(py, e))
}

fn encode_err_to_py(err: EncodeError) -> PyErr {
    match err {
        EncodeError::Io { .. } => PyIOError::new_err(err.to_string()),
        _ => PyValueError::new_err(err.to_string()),
    }
}

fn extract_f64_values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        if let Ok(sl) = arr1.as_slice() {
            return Ok(sl.to_vec());
        }
        return Ok(arr1.as_array().iter().copied().collect());
    }
    if let Ok(arrd) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        if let Ok(sl) = arrd.as_slice() {
            return Ok(sl.to_vec());
        }
        return Ok(arrd.as_array().iter().copied().collect());
    }
    if let Ok(arr32) = obj.extract::<PyReadonlyArrayDyn<'_, f32>>() {
        return Ok(arr32.as_array().iter().map(|&x| x as f64).collect());
    }
    obj.extract::<Vec<f64>>()
}

fn parse_packing_spec(
    packing: &str,
    bits_per_value: u8,
    decimal_scale_factor: i16,
    precision: u8,
    meta: Option<&Bound<'_, PyDict>>,
) -> PyResult<PackingSpec> {
    match packing {
        "simple" | "grid_simple" => {
            if bits_per_value > 64 {
                return Err(PyValueError::new_err(format!(
                    "simple packing bits_per_value={bits_per_value} exceeds max 64"
                )));
            }
            Ok(PackingSpec::Simple {
                bits_per_value,
                decimal_scale_factor,
            })
        }
        "simple_matrix" | "grid_simple_matrix" => {
            if bits_per_value > 64 {
                return Err(PyValueError::new_err(format!(
                    "grid_simple_matrix packing bits_per_value={bits_per_value} exceeds max 64"
                )));
            }
            let nr = match meta {
                Some(d) => dict_opt_u16(d, &["NR", "nr", "numberOfValuesInMatrixRow"])?,
                None => None,
            }
            .unwrap_or(1);
            let nc = match meta {
                Some(d) => dict_opt_u16(d, &["NC", "nc", "numberOfValuesInMatrixColumn"])?,
                None => None,
            }
            .unwrap_or(1);
            let matrix_bitmaps_present = match meta {
                Some(d) => dict_opt_bool(d, &["matrixBitmapsPresent", "matrix_bitmaps_present"])?,
                None => None,
            }
            .unwrap_or(false);
            Ok(PackingSpec::SimpleMatrix {
                bits_per_value,
                decimal_scale_factor,
                nr,
                nc,
                matrix_bitmaps_present,
            })
        }
        "complex" | "grid_complex" => Ok(PackingSpec::Complex {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order: 0,
        }),
        "complex_spatial"
        | "complex_spd"
        | "grid_complex_spatial_differencing"
        | "grid_second_order" => Ok(PackingSpec::Complex {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order: 2,
        }),
        "complex_spatial_1" | "complex_spd_1" => Ok(PackingSpec::Complex {
            bits_per_value,
            decimal_scale_factor,
            spatial_diff_order: 1,
        }),
        "grid_second_order_50001" | "second_order_50001" | "5.50001" => {
            if bits_per_value > 32 {
                return Err(PyValueError::new_err(format!(
                    "second-order packing bits_per_value={bits_per_value} exceeds max 32"
                )));
            }
            let spatial_diff_order = match meta {
                Some(d) => dict_opt_u8(d, &["orderOfSpatialDifferencing", "spatialDiffOrder"])?,
                None => None,
            }
            .unwrap_or(2);
            Ok(PackingSpec::SecondOrder {
                bits_per_value,
                decimal_scale_factor,
                spatial_diff_order,
                boustrophedonic: false,
                drt: 50001,
            })
        }
        "grid_second_order_50002" | "second_order_50002" | "5.50002" => {
            if bits_per_value > 32 {
                return Err(PyValueError::new_err(format!(
                    "second-order packing bits_per_value={bits_per_value} exceeds max 32"
                )));
            }
            let spatial_diff_order = match meta {
                Some(d) => dict_opt_u8(d, &["orderOfSpatialDifferencing", "spatialDiffOrder"])?,
                None => None,
            }
            .unwrap_or(2);
            let boustrophedonic = match meta {
                Some(d) => dict_opt_bool(d, &["boustrophedonicOrdering", "boustrophedonic"])?,
                None => None,
            }
            .unwrap_or(false);
            Ok(PackingSpec::SecondOrder {
                bits_per_value,
                decimal_scale_factor,
                spatial_diff_order,
                boustrophedonic,
                drt: 50002,
            })
        }
        "ieee" | "grid_ieee" => Ok(PackingSpec::Ieee { precision }),
        "jpeg" | "grid_jpeg" => {
            if bits_per_value > 32 {
                return Err(PyValueError::new_err(format!(
                    "JPEG2000 packing bits_per_value={bits_per_value} exceeds max 32"
                )));
            }
            let compression_type = match meta {
                Some(d) => dict_opt_u8(d, &["typeOfCompressionUsed", "compression_type"])?,
                None => None,
            }
            .unwrap_or(0);
            if compression_type > 1 {
                return Err(PyValueError::new_err(format!(
                    "JPEG2000 typeOfCompressionUsed={compression_type} must be 0 (lossless) or 1 (lossy)"
                )));
            }
            let ratio_opt = match meta {
                Some(d) => dict_opt_u8(d, &["targetCompressionRatio", "compression_ratio"])?,
                None => None,
            };
            let compression_ratio = if compression_type == 1 {
                let ratio = ratio_opt.ok_or_else(|| {
                    PyValueError::new_err(
                        "JPEG2000 lossy compression (typeOfCompressionUsed=1) requires targetCompressionRatio in 1..=254",
                    )
                })?;
                if ratio == 0 || ratio == 255 {
                    return Err(PyValueError::new_err(format!(
                        "JPEG2000 lossy targetCompressionRatio={ratio} must be in 1..=254"
                    )));
                }
                ratio
            } else {
                ratio_opt.unwrap_or(255)
            };
            Ok(PackingSpec::Jpeg2000 {
                bits_per_value,
                decimal_scale_factor,
                compression_type,
                compression_ratio,
            })
        }
        "png" | "grid_png" => Ok(PackingSpec::Png {
            bits_per_value,
            decimal_scale_factor,
        }),
        "ccsds" | "grid_ccsds" => Ok(PackingSpec::Ccsds {
            bits_per_value,
            decimal_scale_factor,
            block_size: DEFAULT_CCSDS_BLOCK_SIZE,
            rsi: DEFAULT_CCSDS_RSI,
            flags: DEFAULT_CCSDS_FLAGS,
        }),
        "spectral_simple" => Ok(PackingSpec::SpectralSimple {
            bits_per_value,
            decimal_scale_factor,
        }),
        "spectral_complex" => {
            let sub_trunc = match meta {
                Some(d) => dict_opt_u16(d, &["subTruncation", "subJ"])?,
                None => None,
            };
            let laplacian_bits = match meta {
                Some(d) => dict_opt_f64(d, &["laplacianOperator"])?.map(f64::to_bits),
                None => None,
            };
            Ok(PackingSpec::SpectralComplex {
                bits_per_value,
                decimal_scale_factor,
                sub_trunc,
                laplacian_bits,
            })
        }
        "spectral_ieee" | "5.50000" => {
            let unpacked_prec = match meta {
                Some(d) => dict_opt_u8(d, &["unpackedSubsetPrecision", "unpackedPrecision"])?,
                None => None,
            }
            .unwrap_or_else(|| {
                if precision == 2 || (precision == 1 && bits_per_value == 64) {
                    2
                } else {
                    precision
                }
            });
            if !matches!(unpacked_prec, 1 | 2) {
                return Err(PyValueError::new_err(format!(
                    "spectral_ieee unpackedSubsetPrecision={unpacked_prec} must be 1 (32-bit) or 2 (64-bit)"
                )));
            }
            Ok(PackingSpec::SpectralIeee {
                precision: unpacked_prec,
            })
        }
        "bifourier_complex" => {
            if bits_per_value > 64 {
                return Err(PyValueError::new_err(format!(
                    "bifourier_complex packing bits_per_value={bits_per_value} exceeds max 64"
                )));
            }
            let sub_i = match meta {
                Some(d) => dict_opt_u16(d, &["biFourierResolutionSubSetParameterN", "subI", "subN"])?,
                None => None,
            };
            let sub_j = match meta {
                Some(d) => dict_opt_u16(d, &["biFourierResolutionSubSetParameterM", "subJ", "subM"])?,
                None => None,
            };
            let default_trunc = match meta {
                Some(d) => dict_opt_u8(d, &["biFourierTruncationType"])?,
                None => None,
            }
            .unwrap_or(88);
            let sub_trunc_type = match meta {
                Some(d) => dict_opt_u8(d, &["biFourierSubTruncationType", "subTruncationType"])?,
                None => None,
            }
            .unwrap_or(default_trunc);
            let packing_mode_for_axes = match meta {
                Some(d) => dict_opt_u8(d, &["biFourierPackingModeForAxes", "packingModeForAxes"])?,
                None => None,
            }
            .unwrap_or(1);
            let unpacked_precision = match meta {
                Some(d) => dict_opt_u8(d, &["unpackedSubsetPrecision", "unpackedPrecision"])?,
                None => None,
            }
            .unwrap_or_else(|| if matches!(precision, 1 | 2) { precision } else { 2 });
            let laplacian_bits = match meta {
                Some(d) => dict_opt_f64(d, &["laplacianOperator"])?.map(f64::to_bits),
                None => None,
            };
            Ok(PackingSpec::BifourierComplex {
                bits_per_value,
                decimal_scale_factor,
                sub_i,
                sub_j,
                sub_trunc_type,
                packing_mode_for_axes,
                unpacked_precision,
                laplacian_bits,
            })
        }
        "log_simple" | "grid_simple_log_preprocessing" => {
            let pre_processing_param_bits = match meta {
                Some(d) => {
                    dict_opt_f64(d, &["preProcessingParameter"])?.map(|v| (v as f32).to_bits())
                }
                None => None,
            };
            Ok(PackingSpec::LogSimple {
                bits_per_value,
                decimal_scale_factor,
                pre_processing_param_bits,
            })
        }
        "run_length" | "grid_run_length" => {
            let dec = u8::try_from(decimal_scale_factor).map_err(|_| {
                PyValueError::new_err(format!(
                    "run_length decimal_scale_factor={decimal_scale_factor} must be in 0..=255"
                ))
            })?;
            Ok(PackingSpec::RunLength {
                bits_per_value,
                decimal_scale_factor: dec,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported GRIB2 packing '{other}', expected 'simple', 'grid_simple_matrix', 'complex', 'complex_spatial', 'complex_spatial_1', 'grid_second_order_50001', 'grid_second_order_50002', 'ieee', 'jpeg', 'png', 'ccsds', 'spectral_simple', 'spectral_complex', 'bifourier_complex', 'log_simple', or 'run_length'"
        ))),
    }
}

fn dict_opt_item<'py>(
    d: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for &k in keys {
        if let Some(v) = d.get_item(k)? {
            if !v.is_none() {
                return Ok(Some(v));
            }
        }
    }
    Ok(None)
}

fn dict_opt_i64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<i64>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    if v.is_instance_of::<PyBool>() {
        return Ok(Some(i64::from(v.extract::<bool>()?)));
    }
    v.extract::<i64>().map(Some)
}

fn dict_opt_intlike_i64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<i64>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    if v.is_instance_of::<PyBool>() {
        return Ok(Some(i64::from(v.extract::<bool>()?)));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(Some(i));
    }
    if let Ok(f) = v.extract::<f64>() {
        if !f.is_finite() || f.fract() != 0.0 || f < (i64::MIN as f64) || f >= (i64::MAX as f64) {
            return Err(PyValueError::new_err(format!(
                "metadata key '{}'={f} must be a finite whole integer",
                keys[0]
            )));
        }
        return Ok(Some(f as i64));
    }
    v.extract::<i64>().map(Some)
}

fn dict_opt_u8(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u8>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u8::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!(
            "metadata key '{}'={val} out of u8 range (0..=255)",
            keys[0]
        ))
    })
}

fn dict_opt_u16(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u16>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u16::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u16 range", keys[0]))
    })
}

fn dict_opt_u32(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u32>> {
    let Some(val) = dict_opt_i64(d, keys)? else {
        return Ok(None);
    };
    u32::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u32 range", keys[0]))
    })
}

fn dict_opt_intlike_u32(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<u32>> {
    let Some(val) = dict_opt_intlike_i64(d, keys)? else {
        return Ok(None);
    };
    u32::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u32 range", keys[0]))
    })
}

fn dict_opt_f64(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<f64>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    v.extract::<f64>().map(Some)
}

fn dict_opt_str(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<String>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    v.extract::<String>().map(Some)
}

fn dict_opt_bool(d: &Bound<'_, PyDict>, keys: &[&str]) -> PyResult<Option<bool>> {
    let Some(v) = dict_opt_item(d, keys)? else {
        return Ok(None);
    };
    if let Ok(b) = v.extract::<bool>() {
        return Ok(Some(b));
    }
    Ok(Some(v.extract::<i64>()? != 0))
}

fn parse_step_unit_obj(v: &Bound<'_, PyAny>) -> PyResult<u8> {
    if let Ok(code) = v.extract::<i64>() {
        return u8::try_from(code)
            .map_err(|_| PyValueError::new_err(format!("stepUnits {code} out of u8 range")));
    }
    let text = v.extract::<String>()?;
    match text.as_str() {
        "m" => Ok(0),
        "h" => Ok(1),
        "D" | "d" => Ok(2),
        "M" => Ok(3),
        "Y" | "y" => Ok(4),
        "3h" => Ok(10),
        "6h" => Ok(11),
        "12h" => Ok(12),
        "s" => Ok(13),
        "15m" => Ok(14),
        "30m" => Ok(15),
        other => Err(PyValueError::new_err(format!(
            "unsupported stepUnits string '{other}'"
        ))),
    }
}

fn parse_step_unit_code(d: &Bound<'_, PyDict>) -> PyResult<u8> {
    let Some(v) = dict_opt_item(d, &["stepUnits", "indicatorOfUnitOfTimeRange"])? else {
        return Ok(1);
    };
    parse_step_unit_obj(&v)
}

fn parse_step_range(v: &Bound<'_, PyAny>) -> PyResult<(i64, i64)> {
    if !v.is_instance_of::<PyBool>() {
        if let Ok(step) = v.extract::<i64>() {
            return Ok((step, step));
        }
    }
    if let Ok(raw) = v.extract::<String>() {
        let s = raw.trim();
        if s.is_empty() {
            return Err(PyValueError::new_err("stepRange string cannot be empty"));
        }
        if let Some(rel_idx) = s.as_bytes()[1..].iter().position(|&b| b == b'-') {
            let split = 1 + rel_idx;
            let start_str = s[..split].trim();
            let end_str = s[split + 1..].trim();
            let start = start_str.parse::<i64>().map_err(|_| {
                PyValueError::new_err(format!("invalid start in stepRange '{raw}'"))
            })?;
            let end = end_str
                .parse::<i64>()
                .map_err(|_| PyValueError::new_err(format!("invalid end in stepRange '{raw}'")))?;
            return Ok((start, end));
        }
        let step = s
            .parse::<i64>()
            .map_err(|_| PyValueError::new_err(format!("invalid stepRange '{raw}'")))?;
        return Ok((step, step));
    }
    Err(PyValueError::new_err(
        "stepRange must be an integer or string (e.g. '6' or '0-6')",
    ))
}

#[inline]
fn is_handled_grib2_override_key(key: &str) -> bool {
    is_supported_template_override_key(key)
        || matches!(key, "grib2LocalSectionNumber" | "class" | "type" | "stream")
}

fn validate_grib2_key_overrides(ko: &Bound<'_, PyDict>) -> PyResult<()> {
    for (k_obj, _) in ko.iter() {
        let k_str = k_obj
            .extract::<String>()
            .map_err(|_| PyValueError::new_err("key_overrides keys must be strings"))?;
        if !is_handled_grib2_override_key(&k_str) {
            return Err(PyValueError::new_err(format!(
                "unsupported or read-only GRIB2 template override key '{k_str}'"
            )));
        }
    }
    Ok(())
}

fn merge_pydicts<'py>(
    py: Python<'py>,
    base: Option<&Bound<'py, PyDict>>,
    overlay: Option<&Bound<'py, PyDict>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(ov) = overlay else {
        return Ok(base.cloned());
    };
    if ov.is_empty() {
        return Ok(base.cloned());
    }
    let merged = match base {
        Some(b) => b.copy()?,
        None => PyDict::new(py),
    };
    for (k, v) in ov.iter() {
        merged.set_item(k, v)?;
    }
    Ok(Some(merged))
}

fn ko_then_meta_item<'py>(
    ko: Option<&Bound<'py, PyDict>>,
    meta: Option<&Bound<'py, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Some(d) = ko {
        if let Some(v) = dict_opt_item(d, keys)? {
            return Ok(Some(v));
        }
    }
    if let Some(d) = meta {
        if let Some(v) = dict_opt_item(d, keys)? {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

fn ko_then_meta_u8(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<u8>> {
    let Some(v) = ko_then_meta_item(ko, meta, keys)? else {
        return Ok(None);
    };
    let val = if v.is_instance_of::<PyBool>() {
        i64::from(v.extract::<bool>()?)
    } else {
        v.extract::<i64>()?
    };
    u8::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!(
            "metadata key '{}'={val} out of u8 range (0..=255)",
            keys[0]
        ))
    })
}

fn ko_then_meta_u16(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<u16>> {
    let Some(v) = ko_then_meta_item(ko, meta, keys)? else {
        return Ok(None);
    };
    let val = if v.is_instance_of::<PyBool>() {
        i64::from(v.extract::<bool>()?)
    } else {
        v.extract::<i64>()?
    };
    u16::try_from(val).map(Some).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u16 range", keys[0]))
    })
}

fn ko_then_meta_i64(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<i64>> {
    let Some(v) = ko_then_meta_item(ko, meta, keys)? else {
        return Ok(None);
    };
    if v.is_instance_of::<PyBool>() {
        return Ok(Some(i64::from(v.extract::<bool>()?)));
    }
    v.extract::<i64>().map(Some)
}

fn ko_then_meta_f64(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<f64>> {
    let Some(v) = ko_then_meta_item(ko, meta, keys)? else {
        return Ok(None);
    };
    v.extract::<f64>().map(Some)
}

fn ko_then_meta_str(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<String>> {
    let Some(v) = ko_then_meta_item(ko, meta, keys)? else {
        return Ok(None);
    };
    v.extract::<String>().map(Some)
}

fn dict_has_raw_item<'py>(
    d: Option<&Bound<'py, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(dict) = d else {
        return Ok(None);
    };
    for &k in keys {
        if let Some(v) = dict.get_item(k)? {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

fn parse_nullable_i8(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<Option<i8>>> {
    let raw = match dict_has_raw_item(ko, keys)? {
        Some(v) => Some(v),
        None => dict_has_raw_item(meta, keys)?,
    };
    let Some(v) = raw else {
        return Ok(None);
    };
    if v.is_none() {
        return Ok(Some(None));
    }
    if v.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{} cannot be a bool",
            keys[0]
        )));
    }
    let val = v.extract::<i64>()?;
    if val == 255 {
        return Ok(Some(None));
    }
    let iv = i8::try_from(val).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of i8 range", keys[0]))
    })?;
    Ok(Some(Some(iv)))
}

fn parse_nullable_u32(
    ko: Option<&Bound<'_, PyDict>>,
    meta: Option<&Bound<'_, PyDict>>,
    keys: &[&str],
) -> PyResult<Option<Option<u32>>> {
    let raw = match dict_has_raw_item(ko, keys)? {
        Some(v) => Some(v),
        None => dict_has_raw_item(meta, keys)?,
    };
    let Some(v) = raw else {
        return Ok(None);
    };
    if v.is_none() {
        return Ok(Some(None));
    }
    if v.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{} cannot be a bool",
            keys[0]
        )));
    }
    let val = v.extract::<i64>()?;
    let uv = u32::try_from(val).map_err(|_| {
        PyValueError::new_err(format!("metadata key '{}'={val} out of u32 range", keys[0]))
    })?;
    if uv == u32::MAX {
        return Ok(Some(None));
    }
    Ok(Some(Some(uv)))
}

fn parse_grib2_processed_data_type(v: &Bound<'_, PyAny>, reg: &Registry) -> PyResult<u8> {
    if v.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(
            "typeOfProcessedData/dataType cannot be a bool",
        ));
    }
    if let Ok(code) = v.extract::<i64>() {
        return u8::try_from(code).map_err(|_| {
            PyValueError::new_err(format!(
                "typeOfProcessedData {code} out of u8 range (0..=255)"
            ))
        });
    }
    let dt = v.extract::<String>()?;
    match dt.as_str() {
        "an" => Ok(0),
        "fc" => Ok(1),
        "af" => Ok(2),
        "cf" => Ok(3),
        "pf" => Ok(4),
        "cp" | "em" => Ok(5),
        "sa" | "es" => Ok(6),
        "ra" => Ok(7),
        "ep" => Ok(8),
        other => reg
            .grib2_data_type_code(other)
            .and_then(|c| u8::try_from(c).ok())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown GRIB2 typeOfProcessedData/dataType '{other}'"
                ))
            }),
    }
}

fn parse_template_overrides(
    meta: Option<&Bound<'_, PyDict>>,
    key_overrides: Option<&Bound<'_, PyDict>>,
    template: &[u8],
    sub_index: usize,
    reg: &Registry,
) -> PyResult<TemplateOverrides> {
    if let Some(ko) = key_overrides {
        validate_grib2_key_overrides(ko)?;
    }
    let meta_empty = meta.map_or(true, |d| d.is_empty());
    let ko_empty = key_overrides.map_or(true, |d| d.is_empty());
    if meta_empty && ko_empty {
        return Ok(TemplateOverrides::default());
    }

    let ko = key_overrides;
    let mut ov = TemplateOverrides::default();

    // Section 1
    if let Some(v) = ko_then_meta_item(ko, meta, &["centre"])? {
        if !v.is_instance_of::<PyBool>() {
            if let Ok(code) = v.extract::<i64>() {
                ov.centre = Some(u16::try_from(code).map_err(|_| {
                    PyValueError::new_err(format!("centre code {code} out of u16 range"))
                })?);
            } else {
                let abbrev = v.extract::<String>()?;
                let code = reg.centre_code(2, &abbrev).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown GRIB2 centre abbreviation '{abbrev}'"))
                })?;
                ov.centre = Some(code as u16);
            }
        } else {
            return Err(PyValueError::new_err("centre cannot be a bool"));
        }
    }

    ov.sub_centre = ko_then_meta_u16(ko, meta, &["subCentre"])?;
    ov.tables_version = ko_then_meta_u8(ko, meta, &["tablesVersion"])?;
    ov.local_tables_version = ko_then_meta_u8(ko, meta, &["localTablesVersion"])?;
    ov.significance_of_reference_time =
        ko_then_meta_u8(ko, meta, &["significanceOfReferenceTime"])?;

    if let Some(dd) = ko_then_meta_i64(ko, meta, &["dataDate"])? {
        ov.data_date = Some(
            u32::try_from(dd)
                .map_err(|_| PyValueError::new_err(format!("invalid dataDate {dd}")))?,
        );
    }

    if let Some(dt) = ko_then_meta_i64(ko, meta, &["dataTime"])? {
        ov.data_time = Some(
            u32::try_from(dt)
                .map_err(|_| PyValueError::new_err(format!("invalid dataTime {dt}")))?,
        );
    }

    ov.production_status = ko_then_meta_u8(ko, meta, &["productionStatusOfProcessedData"])?;
    if let Some(v) = ko_then_meta_item(ko, meta, &["typeOfProcessedData", "dataType"])? {
        ov.type_of_processed_data = Some(parse_grib2_processed_data_type(&v, reg)?);
    }

    // Section 2 (local-use / MARS)
    ov.local_definition_number = ko_then_meta_u16(
        ko,
        meta,
        &["localDefinitionNumber", "grib2LocalSectionNumber"],
    )?;

    if let Some(v) = ko_then_meta_item(ko, meta, &["marsClass", "class"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("marsClass cannot be a bool"));
        }
        if let Ok(code) = v.extract::<i64>() {
            ov.mars_class = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsClass code {code} out of u16 range"))
            })?);
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg
                .mars_class_code(&abbrev)
                .ok_or_else(|| PyValueError::new_err(format!("unknown MARS class '{abbrev}'")))?;
            ov.mars_class = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsClass code {code} out of u16 range"))
            })?);
        }
    }

    if let Some(v) = ko_then_meta_item(ko, meta, &["marsType", "type"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("marsType cannot be a bool"));
        }
        if let Ok(code) = v.extract::<i64>() {
            ov.mars_type = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsType code {code} out of u16 range"))
            })?);
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg
                .mars_type_code(&abbrev)
                .ok_or_else(|| PyValueError::new_err(format!("unknown MARS type '{abbrev}'")))?;
            ov.mars_type = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsType code {code} out of u16 range"))
            })?);
        }
    }

    if let Some(v) = ko_then_meta_item(ko, meta, &["marsStream", "stream"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("marsStream cannot be a bool"));
        }
        if let Ok(code) = v.extract::<i64>() {
            ov.mars_stream = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsStream code {code} out of u16 range"))
            })?);
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg
                .mars_stream_code(&abbrev)
                .ok_or_else(|| PyValueError::new_err(format!("unknown MARS stream '{abbrev}'")))?;
            ov.mars_stream = Some(u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("marsStream code {code} out of u16 range"))
            })?);
        }
    }

    if let Some(v) = ko_then_meta_item(ko, meta, &["experimentVersionNumber", "expver"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(
                "experimentVersionNumber cannot be a bool",
            ));
        }
        let s = if let Ok(code) = v.extract::<i64>() {
            if !(0..=9999).contains(&code) {
                return Err(PyValueError::new_err(format!(
                    "integer experimentVersionNumber {code} must be in 0..=9999"
                )));
            }
            format!("{code:04}")
        } else {
            v.extract::<String>()?
        };
        let bytes = s.as_bytes();
        if bytes.is_empty()
            || bytes.len() > 4
            || !bytes.iter().all(|&b| b.is_ascii() && !b.is_ascii_control())
        {
            return Err(PyValueError::new_err(format!(
                "experimentVersionNumber '{s}' must be 1..=4 printable ASCII characters"
            )));
        }
        let mut buf = [b' '; 4];
        buf[..bytes.len()].copy_from_slice(bytes);
        ov.experiment_version_number = Some(buf);
    }

    // Section 4 (process, cutoff, fixed surfaces)
    ov.type_of_generating_process = ko_then_meta_u8(ko, meta, &["typeOfGeneratingProcess"])?;
    ov.background_process = ko_then_meta_u8(ko, meta, &["backgroundProcess"])?;
    ov.generating_process_identifier = ko_then_meta_u8(ko, meta, &["generatingProcessIdentifier"])?;
    ov.hours_after_data_cutoff = ko_then_meta_u16(ko, meta, &["hoursAfterDataCutoff"])?;
    ov.minutes_after_data_cutoff = ko_then_meta_u8(ko, meta, &["minutesAfterDataCutoff"])?;

    ov.type_of_level = ko_then_meta_str(ko, meta, &["typeOfLevel"])?;
    ov.level = ko_then_meta_f64(ko, meta, &["level", "topLevel"])?;
    ov.type_of_second_fixed_surface = ko_then_meta_u8(ko, meta, &["typeOfSecondFixedSurface"])?;
    ov.scale_factor_of_second_fixed_surface =
        parse_nullable_i8(ko, meta, &["scaleFactorOfSecondFixedSurface"])?;
    ov.scaled_value_of_second_fixed_surface =
        parse_nullable_u32(ko, meta, &["scaledValueOfSecondFixedSurface"])?;
    ov.second_level = ko_then_meta_f64(ko, meta, &["secondLevel", "bottomLevel", "level2"])?;
    let ko_switched_away_from_gv = ko
        .and_then(|d| dict_opt_str(d, &["typeOfLevel"]).ok().flatten())
        .is_some_and(|tol| !matches!(tol.as_str(), "generalVertical" | "generalVerticalLayer"));
    let gv_meta = if ko_switched_away_from_gv { None } else { meta };
    ov.nlev = ko_then_meta_f64(ko, gv_meta, &["nlev"])?;
    ov.number_of_vgrid_used = ko_then_meta_f64(ko, gv_meta, &["numberOfVGridUsed"])?;
    ov.uuid_of_vgrid = ko_then_meta_str(ko, gv_meta, &["uuidOfVGrid"])?
        .map(|s| parse_uuid_hex(&s).map_err(encode_err_to_py))
        .transpose()?;

    // Section 4 (time / step / statistical)
    if let Some(su_obj) = ko_then_meta_item(ko, meta, &["stepUnits", "indicatorOfUnitOfTimeRange"])?
    {
        ov.step_units = Some(parse_step_unit_obj(&su_obj)?);
    }

    let ko_step_range = ko
        .map(|d| dict_opt_item(d, &["stepRange"]))
        .transpose()?
        .flatten()
        .map(|v| parse_step_range(&v))
        .transpose()?;
    let ko_start = ko
        .map(|d| dict_opt_i64(d, &["startStep", "forecastTime"]))
        .transpose()?
        .flatten()
        .or_else(|| ko_step_range.map(|p| p.0));
    let ko_end = ko
        .map(|d| dict_opt_i64(d, &["endStep"]))
        .transpose()?
        .flatten()
        .or_else(|| ko_step_range.map(|p| p.1));

    let meta_step_range = if ko_step_range.is_none() {
        meta.map(|d| dict_opt_item(d, &["stepRange"]))
            .transpose()?
            .flatten()
            .map(|v| parse_step_range(&v))
            .transpose()?
    } else {
        None
    };
    let start_i64 = ko_start.or_else(|| {
        if ko_step_range.is_some() {
            None
        } else {
            meta.and_then(|d| {
                dict_opt_i64(d, &["startStep", "forecastTime"])
                    .ok()
                    .flatten()
            })
            .or_else(|| meta_step_range.map(|p| p.0))
        }
    });
    let end_i64 = ko_end.or_else(|| {
        if ko_step_range.is_some() {
            None
        } else {
            meta.and_then(|d| dict_opt_i64(d, &["endStep"]).ok().flatten())
                .or_else(|| meta_step_range.map(|p| p.1))
        }
    });

    ov.start_step = start_i64
        .map(|v| {
            i32::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("startStep {v} out of i32 range")))
        })
        .transpose()?;
    ov.end_step = end_i64
        .map(|v| {
            i32::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("endStep {v} out of i32 range")))
        })
        .transpose()?;
    ov.step_type = ko_then_meta_str(ko, meta, &["stepType"])?;

    // Section 4 (ensemble)
    ov.type_of_ensemble_forecast = ko_then_meta_u8(ko, meta, &["typeOfEnsembleForecast"])?;
    ov.perturbation_number = ko_then_meta_u8(ko, meta, &["perturbationNumber", "number"])?;
    ov.number_of_forecasts_in_ensemble =
        ko_then_meta_u8(ko, meta, &["numberOfForecastsInEnsemble", "totalNumber"])?;

    // Section 0 & Section 4 parameter resolution
    let disc_opt = ko_then_meta_u8(ko, meta, &["discipline"])?;
    let cat_opt = ko_then_meta_u8(ko, meta, &["parameterCategory"])?;
    let num_opt = ko_then_meta_u8(ko, meta, &["parameterNumber"])?;
    let ko_has_param = ko
        .map(|d| Ok::<bool, PyErr>(dict_opt_item(d, &["shortName", "paramId"])?.is_some()))
        .transpose()?
        .unwrap_or(false);
    let (short_name, param_id) = if let Some(d) = ko.filter(|_| ko_has_param) {
        (
            dict_opt_str(d, &["shortName"])?,
            dict_opt_i64(d, &["paramId"])?,
        )
    } else {
        let ko_has_raw = ko
            .map(|d| {
                Ok::<bool, PyErr>(
                    dict_opt_item(d, &["discipline", "parameterCategory", "parameterNumber"])?
                        .is_some(),
                )
            })
            .transpose()?
            .unwrap_or(false);
        if ko_has_raw {
            (None, None)
        } else {
            (
                meta.map(|d| dict_opt_str(d, &["shortName"]))
                    .transpose()?
                    .flatten(),
                meta.map(|d| dict_opt_i64(d, &["paramId"]))
                    .transpose()?
                    .flatten(),
            )
        }
    };

    if (short_name.is_some() || param_id.is_some())
        && (disc_opt.is_none() || cat_opt.is_none() || num_opt.is_none())
    {
        let hints = inspect_template_hints(template, sub_index).map_err(encode_err_to_py)?;
        let eff_tol = ov.type_of_level.as_deref().or_else(|| {
            hints.type_of_first_fixed_surface.and_then(|t1| {
                grib2_surfaces_to_type_of_level(t1, hints.type_of_second_fixed_surface)
            })
        });
        let looked = reg
            .lookup_grib2_param(short_name.as_deref(), param_id, eff_tol)
            .or_else(|| reg.lookup_grib2_param(short_name.as_deref(), param_id, None))
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "failed to resolve GRIB2 parameter triplet from shortName={short_name:?}, paramId={param_id:?}, typeOfLevel={eff_tol:?}"
                ))
            })?;
        ov.discipline = Some(disc_opt.unwrap_or(looked.discipline));
        ov.parameter_category = Some(cat_opt.unwrap_or(looked.parameter_category));
        ov.parameter_number = Some(num_opt.unwrap_or(looked.parameter_number));
    } else {
        ov.discipline = disc_opt;
        ov.parameter_category = cat_opt;
        ov.parameter_number = num_opt;
    }

    Ok(ov)
}

fn parse_grib2_encode_spec(
    meta: Option<&Bound<'_, PyDict>>,
    n_values: usize,
    reg: &Registry,
) -> PyResult<Grib2EncodeSpec> {
    let Some(d) = meta else {
        return Err(PyValueError::new_err(
            "meta dict is required when template is not provided",
        ));
    };
    let mut spec = Grib2EncodeSpec::default();

    // Section 1: centre / tables / date / time / processed data type
    if let Some(v) = dict_opt_item(d, &["centre"])? {
        if let Ok(code) = v.extract::<i64>() {
            spec.centre = u16::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("centre code {code} out of u16 range"))
            })?;
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg.centre_code(2, &abbrev).ok_or_else(|| {
                PyValueError::new_err(format!("unknown GRIB2 centre abbreviation '{abbrev}'"))
            })?;
            spec.centre = code as u16;
        }
    }
    if let Some(sc) = dict_opt_u16(d, &["subCentre"])? {
        spec.sub_centre = sc;
    }
    if let Some(tv) = dict_opt_u8(d, &["tablesVersion"])? {
        spec.tables_version = tv;
    }
    if let Some(ltv) = dict_opt_u8(d, &["localTablesVersion"])? {
        spec.local_tables_version = ltv;
    }
    if let Some(srt) = dict_opt_u8(d, &["significanceOfReferenceTime"])? {
        spec.significance_of_reference_time = srt;
    }
    if let Some(ps) = dict_opt_u8(d, &["productionStatusOfProcessedData"])? {
        spec.production_status = ps;
    }
    if let Some(v) = dict_opt_item(d, &["typeOfProcessedData"])? {
        spec.type_of_processed_data = parse_grib2_processed_data_type(&v, reg)?;
    } else if let Some(v) = dict_opt_item(d, &["dataType"])? {
        spec.type_of_processed_data = parse_grib2_processed_data_type(&v, reg)?;
    }

    if let Some(dd) = dict_opt_i64(d, &["dataDate"])? {
        spec.year = u16::try_from(dd / 10_000)
            .map_err(|_| PyValueError::new_err(format!("invalid dataDate {dd}")))?;
        spec.month = u8::try_from((dd / 100) % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid month in dataDate {dd}")))?;
        spec.day = u8::try_from(dd % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid day in dataDate {dd}")))?;
    } else {
        if let Some(y) = dict_opt_u16(d, &["year"])? {
            spec.year = y;
        }
        if let Some(m) = dict_opt_u8(d, &["month"])? {
            spec.month = m;
        }
        if let Some(day) = dict_opt_u8(d, &["day"])? {
            spec.day = day;
        }
    }
    if !(1..=12).contains(&spec.month) || !(1..=31).contains(&spec.day) {
        return Err(PyValueError::new_err(format!(
            "invalid calendar date {}-{:02}-{:02}",
            spec.year, spec.month, spec.day
        )));
    }

    if let Some(dt) = dict_opt_i64(d, &["dataTime"])? {
        let h = dt / 100;
        let m = dt % 100;
        if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
            return Err(PyValueError::new_err(format!("invalid dataTime {dt}")));
        }
        spec.hour = h as u8;
        spec.minute = m as u8;
    } else {
        if let Some(h) = dict_opt_u8(d, &["hour"])? {
            spec.hour = h;
        }
        if let Some(m) = dict_opt_u8(d, &["minute"])? {
            spec.minute = m;
        }
    }
    if let Some(s) = dict_opt_u8(d, &["second"])? {
        spec.second = s;
    }

    // Parameter & level defaults
    let short_name = dict_opt_str(d, &["shortName"])?;
    let param_id = dict_opt_i64(d, &["paramId"])?;
    let mut type_of_level = dict_opt_str(d, &["typeOfLevel"])?;
    let mut level_val = dict_opt_f64(d, &["level"])?;

    let explicit_t1 = dict_opt_u8(d, &["typeOfFirstFixedSurface"])?;
    if explicit_t1.is_none() && type_of_level.is_none() {
        if let Some(sn) = short_name.as_deref() {
            match sn {
                "2t" | "2d" | "2r" | "2sh" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(2.0);
                    }
                }
                "10u" | "10v" | "10si" | "10fg" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(10.0);
                    }
                }
                "100u" | "100v" => {
                    type_of_level = Some("heightAboveGround".to_string());
                    if level_val.is_none() {
                        level_val = Some(100.0);
                    }
                }
                "msl" => {
                    type_of_level = Some("meanSea".to_string());
                }
                _ => {}
            }
        }
    }

    let disc_opt = dict_opt_u8(d, &["discipline"])?;
    let cat_opt = dict_opt_u8(d, &["parameterCategory"])?;
    let num_opt = dict_opt_u8(d, &["parameterNumber"])?;
    if let (Some(disc), Some(cat), Some(num)) = (disc_opt, cat_opt, num_opt) {
        spec.discipline = disc;
        spec.parameter_category = cat;
        spec.parameter_number = num;
    } else if short_name.is_some() || param_id.is_some() {
        let looked = reg
            .lookup_grib2_param(short_name.as_deref(), param_id, type_of_level.as_deref())
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "failed to resolve GRIB2 parameter triplet from shortName={short_name:?}, paramId={param_id:?}, typeOfLevel={type_of_level:?}"
                ))
            })?;
        spec.discipline = disc_opt.unwrap_or(looked.discipline);
        spec.parameter_category = cat_opt.unwrap_or(looked.parameter_category);
        spec.parameter_number = num_opt.unwrap_or(looked.parameter_number);
    } else {
        spec.discipline = disc_opt.unwrap_or(0);
        spec.parameter_category = cat_opt.unwrap_or(0);
        spec.parameter_number = num_opt.unwrap_or(0);
    }

    // Section 4: generating process, time, surfaces, ensemble, statistical, pv
    if let Some(tgp) = dict_opt_u8(d, &["typeOfGeneratingProcess"])? {
        spec.type_of_generating_process = tgp;
    }
    if let Some(bp) = dict_opt_u8(d, &["backgroundProcess"])? {
        spec.background_process = bp;
    }
    if let Some(gpi) = dict_opt_u8(d, &["generatingProcessIdentifier"])? {
        spec.generating_process_identifier = gpi;
    }

    spec.indicator_of_unit_of_time_range = parse_step_unit_code(d)?;
    let step_range = dict_opt_item(d, &["stepRange"])?
        .map(|v| parse_step_range(&v))
        .transpose()?;
    let start_step = dict_opt_i64(d, &["startStep", "forecastTime"])?
        .or_else(|| step_range.map(|p| p.0))
        .unwrap_or(0);
    let end_step = dict_opt_i64(d, &["endStep"])?.or_else(|| step_range.map(|p| p.1));
    spec.forecast_time = start_step;

    let step_type = dict_opt_str(d, &["stepType"])?;
    let explicit_stat = dict_opt_u8(d, &["typeOfStatisticalProcessing"])?;
    let stat_proc = explicit_stat.or_else(|| step_type.as_deref().and_then(step_type_to_stat_proc));
    if let Some(proc_code) = stat_proc {
        spec.statistical = Some(StatisticalSpec {
            type_of_statistical_processing: proc_code,
            end_step: end_step.unwrap_or(start_step),
            type_of_time_increment: dict_opt_u8(d, &["typeOfTimeIncrement"])?.unwrap_or(2),
        });
    }

    if let Some(num) = dict_opt_u8(d, &["number"])? {
        let total = dict_opt_u8(d, &["totalNumber"])?.unwrap_or(0);
        let ens_type =
            dict_opt_u8(d, &["typeOfEnsembleForecast"])?.unwrap_or(if num == 0 { 0 } else { 3 });
        spec.ensemble = Some(EnsembleSpec {
            type_of_ensemble_forecast: ens_type,
            perturbation_number: num,
            number_of_forecasts_in_ensemble: total,
        });
    }

    if let Some(t1) = explicit_t1 {
        spec.type_of_first_fixed_surface = t1;
        let explicit_sf1 = dict_opt_i64(d, &["scaleFactorOfFirstFixedSurface"])?
            .map(|v| i8::try_from(v).map_err(|_| PyValueError::new_err("scaleFactor1 out of i8")))
            .transpose()?;
        let explicit_sv1 = dict_opt_u32(d, &["scaledValueOfFirstFixedSurface"])?;
        if explicit_sf1.is_some() || explicit_sv1.is_some() {
            spec.scale_factor_of_first_fixed_surface = explicit_sf1;
            spec.scaled_value_of_first_fixed_surface = explicit_sv1;
        } else if let Some(lvl) = level_val {
            let mult = if t1 == 100 && type_of_level.as_deref() != Some("isobaricInPa") {
                100.0
            } else {
                1.0
            };
            let (sf, sv) = encode_surface_level(lvl * mult, t1, spec.production_status)
                .map_err(encode_err_to_py)?;
            spec.scale_factor_of_first_fixed_surface = sf;
            spec.scaled_value_of_first_fixed_surface = sv;
        }
    } else {
        let tol = type_of_level.as_deref().unwrap_or("surface");
        match classify_grib2_type_of_level(tol) {
            Some(Grib2LevelSurfaceKind::DualValueless { first, second }) => {
                spec.type_of_first_fixed_surface = first;
                spec.scale_factor_of_first_fixed_surface = None;
                spec.scaled_value_of_first_fixed_surface = None;
                spec.type_of_second_fixed_surface = second;
                spec.scale_factor_of_second_fixed_surface = None;
                spec.scaled_value_of_second_fixed_surface = None;
            }
            Some(Grib2LevelSurfaceKind::Layer { .. }) => {
                let top = dict_opt_f64(d, &["topLevel"])?.or(level_val).unwrap_or(0.0);
                let bottom = dict_opt_f64(d, &["bottomLevel"])?.unwrap_or(top);
                let (t1, sf1, sv1, t2, sf2, sv2) = encode_dual_surface_layer(tol, top, bottom)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "failed to encode dual-surface layer '{tol}'"
                        ))
                    })?;
                spec.type_of_first_fixed_surface = t1;
                spec.scale_factor_of_first_fixed_surface = sf1;
                spec.scaled_value_of_first_fixed_surface = sv1;
                spec.type_of_second_fixed_surface = t2;
                spec.scale_factor_of_second_fixed_surface = sf2;
                spec.scaled_value_of_second_fixed_surface = sv2;
            }
            Some(Grib2LevelSurfaceKind::Single {
                surface,
                multiplier,
            }) => {
                spec.type_of_first_fixed_surface = surface;
                let lvl = level_val.unwrap_or(0.0);
                let (sf, sv) =
                    encode_surface_level(lvl * multiplier, surface, spec.production_status)
                        .map_err(encode_err_to_py)?;
                spec.scale_factor_of_first_fixed_surface =
                    dict_opt_i64(d, &["scaleFactorOfFirstFixedSurface"])?
                        .map(|v| {
                            i8::try_from(v)
                                .map_err(|_| PyValueError::new_err("scaleFactor1 out of i8"))
                        })
                        .transpose()?
                        .or(sf);
                spec.scaled_value_of_first_fixed_surface =
                    dict_opt_u32(d, &["scaledValueOfFirstFixedSurface"])?.or(sv);
            }
            None => {
                return Err(PyValueError::new_err(format!(
                    "unsupported GRIB2 typeOfLevel '{tol}'"
                )));
            }
        }
    }

    if let Some(t2) = dict_opt_u8(d, &["typeOfSecondFixedSurface"])? {
        spec.type_of_second_fixed_surface = t2;
    }
    if let Some(sf2) = dict_opt_i64(d, &["scaleFactorOfSecondFixedSurface"])? {
        spec.scale_factor_of_second_fixed_surface =
            Some(i8::try_from(sf2).map_err(|_| PyValueError::new_err("scaleFactor2 out of i8"))?);
    }
    if let Some(sv2) = dict_opt_u32(d, &["scaledValueOfSecondFixedSurface"])? {
        spec.scaled_value_of_second_fixed_surface = Some(sv2);
    }

    if let Some(pv_obj) = dict_opt_item(d, &["pv"])? {
        let pv_f64 = extract_f64_values(&pv_obj)?;
        spec.pv = pv_f64.into_iter().map(|v| v as f32).collect();
    }

    let nlev_opt = dict_opt_f64(d, &["nlev"])?;
    let vgrid_used_opt = dict_opt_f64(d, &["numberOfVGridUsed"])?;
    let uuid_vgrid_opt = dict_opt_str(d, &["uuidOfVGrid"])?
        .map(|s| parse_uuid_hex(&s).map_err(encode_err_to_py))
        .transpose()?;
    if nlev_opt.is_some() || vgrid_used_opt.is_some() || uuid_vgrid_opt.is_some() {
        if spec.type_of_first_fixed_surface != 150 {
            return Err(PyValueError::new_err(
                "nlev/numberOfVGridUsed/uuidOfVGrid require typeOfFirstFixedSurface == 150",
            ));
        }
        spec.gen_vert_height_coords = Some(GenVertHeightCoords {
            nlev: nlev_opt.unwrap_or(0.0),
            number_of_vgrid_used: vgrid_used_opt.unwrap_or(0.0),
            uuid_of_vgrid: uuid_vgrid_opt.unwrap_or([0u8; 16]),
        });
    } else if spec.type_of_first_fixed_surface == 150 {
        spec.gen_vert_height_coords = Some(GenVertHeightCoords {
            nlev: 0.0,
            number_of_vgrid_used: 0.0,
            uuid_of_vgrid: [0u8; 16],
        });
    }
    if spec.type_of_first_fixed_surface == 150 && !spec.pv.is_empty() {
        return Err(PyValueError::new_err(
            "pv cannot be combined with typeOfFirstFixedSurface == 150 (PVPresent=0)",
        ));
    }

    spec.extended_pdt = parse_extended_pdt_spec(d, &spec)?;

    // Section 3: earth shape & grid
    if let Some(shape) = dict_opt_u8(d, &["shapeOfTheEarth"])? {
        spec.shape_of_the_earth = shape;
    }
    spec.earth_radius_metres = dict_opt_f64(d, &["earthRadiusInMetres"])?;
    let (major_axis_m, minor_axis_m) = if matches!(spec.shape_of_the_earth, 3 | 7) {
        (
            parse_earth_axis_metres(d, spec.shape_of_the_earth, EarthAxisKind::Major)?,
            parse_earth_axis_metres(d, spec.shape_of_the_earth, EarthAxisKind::Minor)?,
        )
    } else {
        (None, None)
    };
    spec.earth_major_axis_metres = major_axis_m;
    spec.earth_minor_axis_metres = minor_axis_m;

    let grid_type = dict_opt_str(d, &["gridType"])?.unwrap_or_else(|| "regular_ll".to_string());
    let ext_grid_opt = if grid_type == "unstructured_grid" {
        None
    } else {
        parse_extended_grid_spec(
            d,
            &grid_type,
            spec.shape_of_the_earth,
            spec.earth_radius_metres,
            major_axis_m,
            minor_axis_m,
            n_values,
        )?
    };
    if let Some(ext_grid) = ext_grid_opt {
        let (expected, _, _) = ext_grid.expected_points().map_err(encode_err_to_py)?;
        if expected != n_values {
            return Err(PyValueError::new_err(format!(
                "grid point count mismatch: expected {expected} values for gridType='{grid_type}', got {n_values}"
            )));
        }
        spec.extended_grid = Some(ext_grid);
        sync_extended_grid_time(&mut spec, d)?;
    } else {
        spec.grid = parse_grid_spec(
            d,
            &grid_type,
            spec.shape_of_the_earth,
            spec.earth_radius_metres,
            major_axis_m,
            minor_axis_m,
            n_values,
        )?;

        let (expected, _, _) = spec.grid.expected_points().map_err(encode_err_to_py)?;
        if expected != n_values {
            return Err(PyValueError::new_err(format!(
                "grid point count mismatch: expected {expected} values for gridType='{grid_type}', got {n_values}"
            )));
        }
    }
    Ok(spec)
}

fn sync_extended_grid_time(spec: &mut Grib2EncodeSpec, d: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(ref mut ext_grid) = spec.extended_grid {
        let (y, m, day, h, min, s) = match ext_grid {
            ExtendedGridSpec::Hovmoller(ref mut g) => (
                &mut g.year,
                &mut g.month,
                &mut g.day,
                &mut g.hour,
                &mut g.minute,
                &mut g.second,
            ),
            ExtendedGridSpec::TimeSection(ref mut g) => (
                &mut g.year,
                &mut g.month,
                &mut g.day,
                &mut g.hour,
                &mut g.minute,
                &mut g.second,
            ),
            _ => return Ok(()),
        };
        if dict_opt_item(d, &["year"])?.is_none() {
            *y = spec.year;
        }
        if dict_opt_item(d, &["month"])?.is_none() {
            *m = spec.month;
        }
        if dict_opt_item(d, &["day"])?.is_none() {
            *day = spec.day;
        }
        if dict_opt_item(d, &["hour"])?.is_none() {
            *h = spec.hour;
        }
        if dict_opt_item(d, &["minute"])?.is_none() {
            *min = spec.minute;
        }
        if dict_opt_item(d, &["second"])?.is_none() {
            *s = spec.second;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum EarthAxisKind {
    Major,
    Minor,
}

fn parse_earth_axis_metres(
    d: &Bound<'_, PyDict>,
    shape_of_earth: u8,
    axis: EarthAxisKind,
) -> PyResult<Option<f64>> {
    let (m_keys, km_keys, sf_keys, sv_keys) = match axis {
        EarthAxisKind::Major => (
            &[
                "earthMajorAxisInMetres",
                "majorAxisInMetres",
                "major_axis_m",
            ][..],
            &["earthMajorAxisInKm", "majorAxisInKm"][..],
            &["scaleFactorOfEarthMajorAxis"][..],
            &["scaledValueOfEarthMajorAxis"][..],
        ),
        EarthAxisKind::Minor => (
            &[
                "earthMinorAxisInMetres",
                "minorAxisInMetres",
                "minor_axis_m",
            ][..],
            &["earthMinorAxisInKm", "minorAxisInKm"][..],
            &["scaleFactorOfEarthMinorAxis"][..],
            &["scaledValueOfEarthMinorAxis"][..],
        ),
    };
    if let Some(v) = dict_opt_f64(d, m_keys)? {
        return Ok(Some(v));
    }
    if let Some(v_km) = dict_opt_f64(d, km_keys)? {
        return Ok(Some(v_km * 1000.0));
    }
    let scaled = dict_opt_scaled_f64(d, &[], sf_keys, sv_keys)?;
    Ok(scaled.map(|v| if shape_of_earth == 3 { v * 1000.0 } else { v }))
}

fn build_earth_shape(
    shape_of_earth: u8,
    earth_radius_metres: Option<f64>,
    major_axis_m: Option<f64>,
    minor_axis_m: Option<f64>,
) -> PyResult<EarthShape> {
    EarthShape::from_parts(
        shape_of_earth,
        earth_radius_metres,
        major_axis_m,
        minor_axis_m,
    )
    .map_err(encode_err_to_py)
}

fn dict_opt_scaled_f64(
    d: &Bound<'_, PyDict>,
    float_keys: &[&str],
    sf_keys: &[&str],
    sv_keys: &[&str],
) -> PyResult<Option<f64>> {
    if let Some(v) = dict_opt_f64(d, float_keys)? {
        return Ok(Some(v));
    }
    let Some(sv) = dict_opt_i64(d, sv_keys)? else {
        return Ok(None);
    };
    let sf = dict_opt_i64(d, sf_keys)?.unwrap_or(0);
    Ok(Some((sv as f64) * 10.0_f64.powi(-(sf as i32))))
}

fn parse_extended_pdt_spec(
    d: &Bound<'_, PyDict>,
    spec: &Grib2EncodeSpec,
) -> PyResult<Option<ExtendedPdtSpec>> {
    let explicit_pdt = dict_opt_u16(d, &["productDefinitionTemplateNumber"])?;
    let derived_fc = dict_opt_u8(d, &["derivedForecast"])?;
    let prob_type = dict_opt_u8(d, &["probabilityType"])?;
    let prob_num = dict_opt_u8(d, &["forecastProbabilityNumber"])?;
    let pct_val = dict_opt_u8(d, &["percentileValue"])?;
    let const_type = dict_opt_u16(d, &["constituentType"])?;
    let aerosol_type = dict_opt_u16(d, &["aerosolType"])?;

    let pdt = if let Some(p) = explicit_pdt {
        p
    } else if derived_fc.is_some() {
        if spec.statistical.is_some() {
            12
        } else {
            2
        }
    } else if prob_type.is_some() || prob_num.is_some() {
        if spec.statistical.is_some() {
            9
        } else {
            5
        }
    } else if pct_val.is_some() {
        if spec.statistical.is_some() {
            10
        } else {
            6
        }
    } else if const_type.is_some() {
        match (spec.ensemble.is_some(), spec.statistical.is_some()) {
            (false, false) => 40,
            (true, false) => 41,
            (false, true) => 42,
            (true, true) => 43,
        }
    } else if aerosol_type.is_some() {
        if dict_opt_u8(d, &["typeOfWavelengthInterval"])?.is_some()
            || dict_opt_f64(d, &["firstWavelength"])?.is_some()
        {
            48
        } else {
            44
        }
    } else {
        return Ok(None);
    };

    let ext = match pdt {
        0 | 1 | 8 | 11 => return Ok(None),
        2 | 12 => ExtendedPdtSpec::DerivedEnsemble {
            derived_forecast: derived_fc.unwrap_or(0),
            number_of_forecasts_in_ensemble: dict_opt_u8(
                d,
                &["totalNumber", "numberOfForecastsInEnsemble"],
            )?
            .unwrap_or(0),
            statistical: spec.statistical,
        },
        5 | 9 => ExtendedPdtSpec::Probability {
            forecast_probability_number: prob_num.unwrap_or(1),
            total_number_of_forecast_probabilities: dict_opt_u8(
                d,
                &["totalNumberOfForecastProbabilities"],
            )?
            .unwrap_or(1),
            probability_type: prob_type.unwrap_or(1),
            lower_limit: dict_opt_scaled_f64(
                d,
                &["lowerLimit"],
                &["scaleFactorOfLowerLimit"],
                &["scaledValueOfLowerLimit"],
            )?,
            upper_limit: dict_opt_scaled_f64(
                d,
                &["upperLimit"],
                &["scaleFactorOfUpperLimit"],
                &["scaledValueOfUpperLimit"],
            )?,
            statistical: spec.statistical,
        },
        6 | 10 => ExtendedPdtSpec::Percentile {
            percentile_value: pct_val.unwrap_or(50),
            statistical: spec.statistical,
        },
        40..=43 => ExtendedPdtSpec::Chemical {
            constituent_type: const_type.unwrap_or(0),
            ensemble: spec.ensemble,
            statistical: spec.statistical,
        },
        44 | 48 => {
            let wavelength_interval = if pdt == 48
                || dict_opt_u8(d, &["typeOfWavelengthInterval"])?.is_some()
                || dict_opt_f64(d, &["firstWavelength"])?.is_some()
            {
                Some(WavelengthIntervalSpec {
                    type_of_wavelength_interval: dict_opt_u8(d, &["typeOfWavelengthInterval"])?
                        .unwrap_or(2),
                    first_wavelength: dict_opt_scaled_f64(
                        d,
                        &["firstWavelength"],
                        &["scaleFactorOfFirstWavelength"],
                        &["scaledValueOfFirstWavelength"],
                    )?,
                    second_wavelength: dict_opt_scaled_f64(
                        d,
                        &["secondWavelength"],
                        &["scaleFactorOfSecondWavelength"],
                        &["scaledValueOfSecondWavelength"],
                    )?,
                })
            } else {
                None
            };
            ExtendedPdtSpec::Aerosol {
                aerosol_type: aerosol_type.unwrap_or(62000),
                type_of_size_interval: dict_opt_u8(d, &["typeOfSizeInterval"])?.unwrap_or(255),
                first_size: dict_opt_scaled_f64(
                    d,
                    &["firstSize"],
                    &["scaleFactorOfFirstSize"],
                    &["scaledValueOfFirstSize"],
                )?,
                second_size: dict_opt_scaled_f64(
                    d,
                    &["secondSize"],
                    &["scaleFactorOfSecondSize"],
                    &["scaledValueOfSecondSize"],
                )?,
                wavelength_interval,
            }
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB2 productDefinitionTemplateNumber {other}"
            )));
        }
    };
    Ok(Some(ext))
}

fn parse_scanning_mode(d: &Bound<'_, PyDict>) -> PyResult<ScanningMode> {
    Ok(ScanningMode {
        i_scans_negatively: dict_opt_bool(d, &["iScansNegatively"])?.unwrap_or(false),
        j_scans_positively: dict_opt_bool(d, &["jScansPositively"])?.unwrap_or(false),
        j_points_are_consecutive: dict_opt_bool(d, &["jPointsAreConsecutive"])?.unwrap_or(false),
        alternative_row_scanning: dict_opt_bool(d, &["alternativeRowScanning"])?.unwrap_or(false),
        uv_relative_to_grid: dict_opt_bool(d, &["uvRelativeToGrid"])?.unwrap_or(false),
    })
}

fn parse_extended_grid_spec(
    d: &Bound<'_, PyDict>,
    grid_type: &str,
    shape_of_the_earth: u8,
    earth_radius_metres: Option<f64>,
    major_axis_m: Option<f64>,
    minor_axis_m: Option<f64>,
    n_values: usize,
) -> PyResult<Option<ExtendedGridSpec>> {
    let scanning = parse_scanning_mode(d)?;
    let earth = build_earth_shape(
        shape_of_the_earth,
        earth_radius_metres,
        major_axis_m,
        minor_axis_m,
    )?;

    let ext = match grid_type {
        "azimuth_range" => {
            let nb = dict_opt_u32(d, &["Nb", "numberOfDataBinsAlongRadials", "Ni", "Nx"])?
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "azimuth_range requires 'Nb' or 'numberOfDataBinsAlongRadials'",
                    )
                })?;
            let nr = dict_opt_u32(d, &["Nr", "numberOfRadials", "Nj", "Ny"])?.ok_or_else(|| {
                PyValueError::new_err("azimuth_range requires 'Nr' or 'numberOfRadials'")
            })?;
            let lat_centre = dict_opt_f64(
                d,
                &[
                    "latitudeOfCentrePointInDegrees",
                    "latitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let lon_centre = dict_opt_f64(
                d,
                &[
                    "longitudeOfCentrePointInDegrees",
                    "longitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["Dx", "spacingOfBinsAlongRadials", "DxInMetres"])?
                .unwrap_or(500.0);
            let dstart_metres =
                dict_opt_f64(d, &["Dstart", "offsetFromOriginToInnerBound"])?.unwrap_or(0.0);

            let radials = if let Some(az_obj) = dict_opt_item(d, &["azimuths"])? {
                let azs = extract_f64_values(&az_obj)?;
                if azs.len() != nr as usize {
                    return Err(PyValueError::new_err(format!(
                        "azimuth_range azimuths length {} != Nr ({nr})",
                        azs.len()
                    )));
                }
                let width = if nr > 1 { 360.0 / (nr as f64) } else { 1.0 };
                azs.into_iter()
                    .map(|az| RadarRadial::from_degrees(az - 0.5 * width, width))
                    .collect()
            } else if let (Some(st_obj), Some(wd_obj)) = (
                dict_opt_item(d, &["startingAzimuth"])?,
                dict_opt_item(d, &["azimuthalWidth"])?,
            ) {
                let starts: Vec<i64> = st_obj.extract()?;
                let widths: Vec<i64> = wd_obj.extract()?;
                if starts.len() != nr as usize || widths.len() != nr as usize {
                    return Err(PyValueError::new_err(
                        "azimuth_range startingAzimuth/azimuthalWidth length must equal Nr",
                    ));
                }
                starts
                    .into_iter()
                    .zip(widths)
                    .map(|(s, w)| RadarRadial::from_degrees((s as f64) * 0.1, (w as f64) * 0.01))
                    .collect()
            } else {
                let width = if nr > 0 { 360.0 / (nr as f64) } else { 1.0 };
                (0..nr)
                    .map(|i| RadarRadial::from_degrees((i as f64) * width, width))
                    .collect()
            };

            ExtendedGridSpec::AzimuthRange(AzimuthRangeGrid {
                nb,
                nr,
                lat_centre,
                lon_centre,
                dx_metres,
                dstart_metres,
                scanning,
                radials,
            })
        }
        "triangular_grid" => {
            let n2 = dict_opt_u16(d, &["n2"])?.unwrap_or(2);
            let n3 = dict_opt_u16(d, &["n3"])?.unwrap_or(1);
            let nd = dict_opt_u32(d, &["nd"])?.unwrap_or(10);
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("triangular_grid requires 'Ni' or 'Nx'"))?;
            let lat_pole = dict_opt_f64(
                d,
                &[
                    "latitudeOfThePolePointInDegrees",
                    "latitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(90.0);
            let lon_pole = dict_opt_f64(
                d,
                &[
                    "longitudeOfThePolePointInDegrees",
                    "longitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let lon_first_diamond =
                dict_opt_f64(d, &["longitudeOfFirstDiamondCentreLineInDegrees"])?.unwrap_or(36.0);
            let grid_point_position = dict_opt_u8(d, &["gridPointPosition"])?.unwrap_or(0);
            let numbering_order_of_diamonds =
                dict_opt_u8(d, &["numberingOrderOfDiamonds"])?.unwrap_or(0);
            let scanning_mode_for_one_diamond =
                dict_opt_u8(d, &["scanningModeForOneDiamond"])?.unwrap_or(0);
            let nt = dict_opt_u32(d, &["totalNumberOfGridPoints", "numberOfPoints"])?
                .unwrap_or(n_values as u32);
            ExtendedGridSpec::Triangular(TriangularGrid {
                n2,
                n3,
                ni,
                nd,
                lat_pole,
                lon_pole,
                lon_first_diamond,
                grid_point_position,
                numbering_order_of_diamonds,
                scanning_mode_for_one_diamond,
                nt,
            })
        }
        "cross_section" => {
            let nh =
                dict_opt_u32(d, &["numberOfHorizontalPoints", "Ni", "Nx"])?.ok_or_else(|| {
                    PyValueError::new_err("cross_section requires 'numberOfHorizontalPoints'")
                })?;
            let nv = dict_opt_u16(d, &["numberOfVerticalPoints", "Nj", "Ny", "NC"])?.ok_or_else(
                || PyValueError::new_err("cross_section requires 'numberOfVerticalPoints'"),
            )?;
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.unwrap_or(lat_first);
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.unwrap_or(lon_first);
            let type_of_horizontal_line = dict_opt_u8(d, &["typeOfHorizontalLine"])?.unwrap_or(1);
            let meaning_of_vertical_coordinate =
                dict_opt_u8(d, &["meaningOfVerticalCoordinate"])?.unwrap_or(0);
            let vertical_coordinate_mode = dict_opt_u8(d, &["verticalCoordinate"])?.unwrap_or(0);
            let coefficients = match dict_opt_item(d, &["verticalCoords", "coefficients"])? {
                Some(obj) => extract_f64_values(&obj)?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect(),
                None => Vec::new(),
            };
            ExtendedGridSpec::CrossSection(CrossSectionGrid {
                nh,
                nv,
                lat_first,
                lon_first,
                lat_last,
                lon_last,
                type_of_horizontal_line,
                meaning_of_vertical_coordinate,
                vertical_coordinate_mode,
                coefficients,
                earth,
                scanning,
            })
        }
        "Hovmoller" | "hovmoller" => {
            let nh_i =
                dict_opt_i64(d, &["numberOfHorizontalPoints", "Ni", "Nx"])?.ok_or_else(|| {
                    PyValueError::new_err("Hovmoller requires 'numberOfHorizontalPoints'")
                })?;
            if nh_i < 0 {
                return Err(PyValueError::new_err(
                    "Hovmoller numberOfHorizontalPoints must be non-negative",
                ));
            }
            let nt = dict_opt_u32(d, &["numberOfTimeSteps", "NT", "Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("Hovmoller requires 'numberOfTimeSteps'"))?;
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.unwrap_or(lat_first);
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.unwrap_or(lon_first);
            let type_of_horizontal_line = dict_opt_u8(d, &["typeOfHorizontalLine"])?.unwrap_or(1);
            let unit_of_offset_from_ref_time =
                dict_opt_u8(d, &["unitOfOffsetFromReferenceTime"])?.unwrap_or(1);
            let offset_from_ref_first_time =
                dict_opt_i64(d, &["offsetFromReferenceOfFirstTime"])?.unwrap_or(0) as i32;
            let type_of_time_increment = dict_opt_u8(d, &["typeOfTimeIncrement"])?.unwrap_or(2);
            let unit_of_time_increment = dict_opt_u8(d, &["unitOfTimeIncrement"])?.unwrap_or(1);
            let time_increment = dict_opt_i64(d, &["timeIncrement"])?.unwrap_or(1) as i32;
            let year = dict_opt_u16(d, &["year"])?.unwrap_or(2024);
            let month = dict_opt_u8(d, &["month"])?.unwrap_or(1);
            let day = dict_opt_u8(d, &["day"])?.unwrap_or(1);
            let hour = dict_opt_u8(d, &["hour"])?.unwrap_or(0);
            let minute = dict_opt_u8(d, &["minute"])?.unwrap_or(0);
            let second = dict_opt_u8(d, &["second"])?.unwrap_or(0);
            ExtendedGridSpec::Hovmoller(HovmollerGrid {
                nh: nh_i as u64,
                lat_first,
                lon_first,
                lat_last,
                lon_last,
                type_of_horizontal_line,
                nt,
                unit_of_offset_from_ref_time,
                offset_from_ref_first_time,
                type_of_time_increment,
                unit_of_time_increment,
                time_increment,
                year,
                month,
                day,
                hour,
                minute,
                second,
                earth,
                scanning,
            })
        }
        "time_section" => {
            let nt =
                dict_opt_u32(d, &["numberOfTimeSteps", "NT", "Ni", "Nx"])?.ok_or_else(|| {
                    PyValueError::new_err("time_section requires 'numberOfTimeSteps'")
                })?;
            let nv = dict_opt_u16(d, &["numberOfVerticalPoints", "Nj", "Ny", "NC"])?.ok_or_else(
                || PyValueError::new_err("time_section requires 'numberOfVerticalPoints'"),
            )?;
            let unit_of_offset_from_ref_time =
                dict_opt_u8(d, &["unitOfOffsetFromReferenceTime"])?.unwrap_or(1);
            let offset_from_ref_first_time =
                dict_opt_i64(d, &["offsetFromReferenceOfFirstTime"])?.unwrap_or(0) as i32;
            let type_of_time_increment = dict_opt_u8(d, &["typeOfTimeIncrement"])?.unwrap_or(2);
            let unit_of_time_increment = dict_opt_u8(d, &["unitOfTimeIncrement"])?.unwrap_or(1);
            let time_increment = dict_opt_i64(d, &["timeIncrement"])?.unwrap_or(1) as i32;
            let year = dict_opt_u16(d, &["year"])?.unwrap_or(2024);
            let month = dict_opt_u8(d, &["month"])?.unwrap_or(1);
            let day = dict_opt_u8(d, &["day"])?.unwrap_or(1);
            let hour = dict_opt_u8(d, &["hour"])?.unwrap_or(0);
            let minute = dict_opt_u8(d, &["minute"])?.unwrap_or(0);
            let second = dict_opt_u8(d, &["second"])?.unwrap_or(0);
            let physical_meaning_of_vertical_coordinate = dict_opt_u8(
                d,
                &[
                    "physicalMeaningOfVerticalCoordinate",
                    "meaningOfVerticalCoordinate",
                ],
            )?
            .unwrap_or(0);
            let vertical_coordinate_mode = dict_opt_u8(d, &["verticalCoordinate"])?.unwrap_or(0);
            let coefficients = match dict_opt_item(d, &["verticalCoords", "coefficients"])? {
                Some(obj) => extract_f64_values(&obj)?
                    .into_iter()
                    .map(|v| v as f32)
                    .collect(),
                None => Vec::new(),
            };
            ExtendedGridSpec::TimeSection(TimeSectionGrid {
                nt,
                unit_of_offset_from_ref_time,
                offset_from_ref_first_time,
                type_of_time_increment,
                unit_of_time_increment,
                time_increment,
                year,
                month,
                day,
                hour,
                minute,
                second,
                nv,
                physical_meaning_of_vertical_coordinate,
                vertical_coordinate_mode,
                coefficients,
            })
        }
        "varres_ll" | "varres_rotated_ll" => {
            let is_rotated = grid_type == "varres_rotated_ll";
            let lons_obj = dict_opt_item(d, &["longitudes", "longitude"])?.ok_or_else(|| {
                PyValueError::new_err(format!("{grid_type} requires 'longitudes'"))
            })?;
            let lats_obj = dict_opt_item(d, &["latitudes", "latitude"])?.ok_or_else(|| {
                PyValueError::new_err(format!("{grid_type} requires 'latitudes'"))
            })?;
            let longitudes = extract_f64_values(&lons_obj)?;
            let latitudes = extract_f64_values(&lats_obj)?;
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?.unwrap_or(longitudes.len() as u32);
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?.unwrap_or(latitudes.len() as u32);
            let lat_south_pole = if is_rotated {
                Some(dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0))
            } else {
                None
            };
            let lon_south_pole = if is_rotated {
                Some(dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0))
            } else {
                None
            };
            let angle_of_rotation = if is_rotated {
                Some(dict_opt_f64(d, &["angleOfRotationInDegrees"])?.unwrap_or(0.0))
            } else {
                None
            };
            ExtendedGridSpec::VarResLatLon(VarResLatLonGrid {
                ni,
                nj,
                is_rotated,
                longitudes,
                latitudes,
                lat_south_pole,
                lon_south_pole,
                angle_of_rotation,
                res_flags: scanning.to_res_byte(0x00),
                scanning,
                earth,
            })
        }
        "irregular_latlon" => {
            let lats_obj = dict_opt_item(d, &["latitudes", "latitude"])?
                .ok_or_else(|| PyValueError::new_err("irregular_latlon requires 'latitudes'"))?;
            let lons_obj = dict_opt_item(d, &["longitudes", "longitude"])?
                .ok_or_else(|| PyValueError::new_err("irregular_latlon requires 'longitudes'"))?;
            let latitudes = extract_f64_values(&lats_obj)?;
            let longitudes = extract_f64_values(&lons_obj)?;
            ExtendedGridSpec::IrregularLatLon(IrregularLatLonGrid {
                latitudes,
                longitudes,
                earth,
            })
        }
        "equatorial_azimuthal_equidistant" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?.ok_or_else(|| {
                PyValueError::new_err("equatorial_azimuthal_equidistant requires 'Nx' or 'Ni'")
            })?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?.ok_or_else(|| {
                PyValueError::new_err("equatorial_azimuthal_equidistant requires 'Ny' or 'Nj'")
            })?;
            let lat_tangency =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_tangency =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("equatorial_azimuthal_equidistant requires 'DxInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("equatorial_azimuthal_equidistant requires 'DyInMetres'")
            })?;
            let projection_centre_flag = dict_opt_u8(d, &["projectionCentreFlag"])?.unwrap_or(0);
            ExtendedGridSpec::EquatorialAzimuthalEquidistant(EquatorialAzimuthalEquidistantGrid {
                nx,
                ny,
                lat_tangency,
                lon_tangency,
                res_flags: scanning.to_res_byte(0x30),
                dx_metres,
                dy_metres,
                projection_centre_flag,
                scanning,
                earth,
            })
        }
        "mercator_lam" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("mercator_lam requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("mercator_lam requires 'Nj' or 'Ny'"))?;
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.unwrap_or(lat_first);
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.unwrap_or(lon_first);
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(0.0);
            let orientation_of_grid = dict_opt_f64(
                d,
                &[
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.unwrap_or(10_000.0);
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.unwrap_or(10_000.0);
            let nux = dict_opt_u32(d, &["Nux", "nux"])?.unwrap_or(ni);
            let ncx = dict_opt_u32(d, &["Ncx", "ncx"])?.unwrap_or(1);
            let nuy = dict_opt_u32(d, &["Nuy", "nuy"])?.unwrap_or(nj);
            let ncy = dict_opt_u32(d, &["Ncy", "ncy"])?.unwrap_or(1);
            ExtendedGridSpec::MercatorLam {
                ni,
                nj,
                lat_first,
                lon_first,
                lat_last,
                lon_last,
                lad,
                orientation_of_grid,
                dx_metres,
                dy_metres,
                scanning,
                nux,
                ncx,
                nuy,
                ncy,
            }
        }
        "polar_stereographic_lam" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic_lam requires 'Nx' or 'Ni'")
            })?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic_lam requires 'Ny' or 'Nj'")
            })?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(60.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(60.0);
            let lov = dict_opt_f64(
                d,
                &[
                    "LoVInDegrees",
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.unwrap_or(10_000.0);
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.unwrap_or(10_000.0);
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            let nux = dict_opt_u32(d, &["Nux", "nux"])?.unwrap_or(nx);
            let ncx = dict_opt_u32(d, &["Ncx", "ncx"])?.unwrap_or(1);
            let nuy = dict_opt_u32(d, &["Nuy", "nuy"])?.unwrap_or(ny);
            let ncy = dict_opt_u32(d, &["Ncy", "ncy"])?.unwrap_or(1);
            ExtendedGridSpec::PolarStereographicLam {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                south_pole_on_plane,
                scanning,
                nux,
                ncx,
                nuy,
                ncy,
            }
        }
        "lambert_lam" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?
                .ok_or_else(|| PyValueError::new_err("lambert_lam requires 'Nx' or 'Ni'"))?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?
                .ok_or_else(|| PyValueError::new_err("lambert_lam requires 'Ny' or 'Nj'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(45.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(45.0);
            let lov = dict_opt_f64(d, &["LoVInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.unwrap_or(10_000.0);
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.unwrap_or(10_000.0);
            let latin1 = dict_opt_f64(d, &["Latin1InDegrees"])?.unwrap_or(lad);
            let latin2 = dict_opt_f64(d, &["Latin2InDegrees"])?.unwrap_or(latin1);
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            let nux = dict_opt_u32(d, &["Nux", "nux"])?.unwrap_or(nx);
            let ncx = dict_opt_u32(d, &["Ncx", "ncx"])?.unwrap_or(1);
            let nuy = dict_opt_u32(d, &["Nuy", "nuy"])?.unwrap_or(ny);
            let ncy = dict_opt_u32(d, &["Ncy", "ncy"])?.unwrap_or(1);
            ExtendedGridSpec::LambertLam {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                latin1,
                latin2,
                lat_south_pole,
                lon_south_pole,
                south_pole_on_plane,
                scanning,
                nux,
                ncx,
                nuy,
                ncy,
            }
        }
        "stretched_rotated_sh" => {
            let j = dict_opt_u32(d, &["J", "pentagonalResolutionParameterJ"])?
                .ok_or_else(|| PyValueError::new_err("stretched_rotated_sh requires 'J'"))?;
            let k = dict_opt_u32(d, &["K", "pentagonalResolutionParameterK"])?.unwrap_or(j);
            let m = dict_opt_u32(d, &["M", "pentagonalResolutionParameterM"])?.unwrap_or(j);
            let spectral_type = dict_opt_u8(d, &["spectralType"])?.unwrap_or(1);
            let spectral_mode = dict_opt_u8(d, &["spectralMode"])?.unwrap_or(1);
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let angle_of_rotation = dict_opt_f64(d, &["angleOfRotationInDegrees"])?.unwrap_or(0.0);
            let lat_stretching_pole =
                dict_opt_f64(d, &["latitudeOfStretchingPoleInDegrees"])?.unwrap_or(90.0);
            let lon_stretching_pole =
                dict_opt_f64(d, &["longitudeOfStretchingPoleInDegrees"])?.unwrap_or(0.0);
            let stretching_factor = dict_opt_f64(d, &["stretchingFactor"])?.unwrap_or(1.0);
            ExtendedGridSpec::StretchedRotatedSh {
                j,
                k,
                m,
                spectral_type,
                spectral_mode,
                lat_south_pole,
                lon_south_pole,
                angle_of_rotation,
                lat_stretching_pole,
                lon_stretching_pole,
                stretching_factor,
            }
        }
        "mercator_bf" | "polar_stereographic_bf" | "lambert_bf" => {
            let base_gdt = match grid_type {
                "mercator_bf" => 61,
                "polar_stereographic_bf" => 62,
                _ => 63,
            };
            let n = dict_opt_u32(d, &["biFourierResolutionParameterN", "bifourierN", "N"])?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{grid_type} requires 'biFourierResolutionParameterN'"
                    ))
                })?;
            let m = dict_opt_u32(d, &["biFourierResolutionParameterM", "bifourierM", "M"])?
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "{grid_type} requires 'biFourierResolutionParameterM'"
                    ))
                })?;
            let truncation_type = dict_opt_u8(d, &["biFourierTruncationType"])?.unwrap_or(88);
            let spectral_type = dict_opt_u8(d, &["spectralType"])?.unwrap_or(2);
            let lx_m = dict_opt_i64(d, &["LxInMetres"])?.unwrap_or(2000).max(0) as u64;
            let lux_m = dict_opt_i64(d, &["LuxInMetres"])?.unwrap_or(1800).max(0) as u64;
            let lcx_m = dict_opt_i64(d, &["LcxInMetres"])?.unwrap_or(100).max(0) as u64;
            let ly_m = dict_opt_i64(d, &["LyInMetres"])?.unwrap_or(2000).max(0) as u64;
            let luy_m = dict_opt_i64(d, &["LuyInMetres"])?.unwrap_or(1800).max(0) as u64;
            let lcy_m = dict_opt_i64(d, &["LcyInMetres"])?.unwrap_or(100).max(0) as u64;
            let bf = BiFourierGridInfo {
                base_gdt,
                spectral_type,
                n,
                m,
                truncation_type,
                lx_m,
                lux_m,
                lcx_m,
                ly_m,
                luy_m,
                lcy_m,
                earth,
            };
            let number_of_points = dict_opt_u32(d, &["numberOfPoints"])?.unwrap_or(n_values as u32);
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(45.0);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(45.0);
            match grid_type {
                "mercator_bf" => ExtendedGridSpec::MercatorBiFourier {
                    bf,
                    number_of_points,
                    lat_first,
                    lon_first,
                    lad,
                    lat_last: dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?
                        .unwrap_or(lat_first),
                    lon_last: dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?
                        .unwrap_or(lon_first),
                    orientation_of_grid: dict_opt_f64(
                        d,
                        &[
                            "orientationOfTheGridInDegrees",
                            "orientationOfGridInDegrees",
                        ],
                    )?
                    .unwrap_or(0.0),
                },
                "polar_stereographic_bf" => ExtendedGridSpec::PolarStereographicBiFourier {
                    bf,
                    number_of_points,
                    lat_first,
                    lon_first,
                    res_flags: scanning.to_res_byte(0x30),
                    lad,
                    lov: dict_opt_f64(d, &["LoVInDegrees", "orientationOfTheGridInDegrees"])?
                        .unwrap_or(0.0),
                    projection_centre_flag: dict_opt_u8(d, &["projectionCentreFlag"])?.unwrap_or(0),
                },
                _ => ExtendedGridSpec::LambertBiFourier {
                    bf,
                    number_of_points,
                    lat_first,
                    lon_first,
                    lad,
                    lov: dict_opt_f64(d, &["LoVInDegrees"])?.unwrap_or(0.0),
                    projection_centre_flag: dict_opt_u8(d, &["projectionCentreFlag"])?.unwrap_or(0),
                    latin1: dict_opt_f64(d, &["Latin1InDegrees"])?.unwrap_or(lad),
                    latin2: dict_opt_f64(d, &["Latin2InDegrees"])?.unwrap_or(lad),
                    lat_south_pole: dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?
                        .unwrap_or(-90.0),
                    lon_south_pole: dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?
                        .unwrap_or(0.0),
                },
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(ext))
}

fn parse_grid_spec(
    d: &Bound<'_, PyDict>,
    grid_type: &str,
    shape_of_the_earth: u8,
    earth_radius_metres: Option<f64>,
    major_axis_m: Option<f64>,
    minor_axis_m: Option<f64>,
    n_values: usize,
) -> PyResult<GridSpec> {
    if grid_type == "unstructured_grid" {
        let number_of_points = dict_opt_u32(d, &["numberOfPoints"])?
            .unwrap_or_else(|| u32::try_from(n_values).unwrap_or(u32::MAX));
        let number_of_grid_used = match dict_opt_u32(d, &["numberOfGridUsed"])? {
            Some(v) if v > 0x00FF_FFFF => {
                return Err(PyValueError::new_err(format!(
                    "metadata key 'numberOfGridUsed'={v} out of 24-bit unsigned range (0..=16777215)"
                )));
            }
            Some(v) => v,
            None => 0,
        };
        let number_of_grid_in_reference =
            dict_opt_u8(d, &["numberOfGridInReference"])?.unwrap_or(0);
        let uuid = match dict_opt_str(d, &["uuidOfHGrid"])? {
            Some(u) => parse_uuid_hex(&u).map_err(encode_err_to_py)?,
            None => [0u8; 16],
        };
        return Ok(GridSpec::Projection(Box::new(
            ProjectionGrid::Unstructured(UnstructuredGrid {
                number_of_points,
                shape_of_the_earth,
                number_of_grid_used,
                number_of_grid_in_reference,
                uuid,
            }),
        )));
    }

    let scanning = parse_scanning_mode(d)?;
    let (i_neg, j_pos, j_consec, alt_row, uv_rel) = (
        scanning.i_scans_negatively,
        scanning.j_scans_positively,
        scanning.j_points_are_consecutive,
        scanning.alternative_row_scanning,
        scanning.uv_relative_to_grid,
    );
    let earth = build_earth_shape(
        shape_of_the_earth,
        earth_radius_metres,
        major_axis_m,
        minor_axis_m,
    )?;

    let grid = match grid_type {
        "regular_ll" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx", "ni", "nx"])?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny", "nj", "ny"])?
                .ok_or_else(|| PyValueError::new_err("regular_ll grid requires 'Nj' or 'Ny'"))?;
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees", "latFirst"])?
                .ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last = dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees", "latLast"])?
                .ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_first = dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees", "lonFirst"])?
                .ok_or_else(|| {
                PyValueError::new_err("regular_ll requires 'longitudeOfFirstGridPointInDegrees'")
            })?;
            let lon_last = dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees", "lonLast"])?
                .ok_or_else(|| {
                    PyValueError::new_err("regular_ll requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            let dj = dict_opt_f64(d, &["jDirectionIncrementInDegrees"])?;
            GridSpec::RegularLl {
                ni,
                nj,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                dj,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "rotated_ll" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("rotated_ll grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("rotated_ll grid requires 'Nj' or 'Ny'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "rotated_ll requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("rotated_ll requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            let dj = dict_opt_f64(d, &["jDirectionIncrementInDegrees"])?;
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let angle_of_rotation = dict_opt_f64(d, &["angleOfRotationInDegrees"])?.unwrap_or(0.0);
            GridSpec::RotatedLl {
                ni,
                nj,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                dj,
                lat_south_pole,
                lon_south_pole,
                angle_of_rotation,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "regular_gg" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("regular_gg grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("regular_gg grid requires 'Nj' or 'Ny'"))?;
            let n = dict_opt_u32(d, &["N"])?.unwrap_or(nj / 2);
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?;
            let lat_last = dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_last = dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?;
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"])?;
            GridSpec::RegularGg {
                ni,
                nj,
                n,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                di,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "reduced_gg" => {
            let pl_obj = dict_opt_item(d, &["pl"])?
                .ok_or_else(|| PyValueError::new_err("reduced_gg grid requires 'pl' list"))?;
            let pl_i64: Vec<i64> = pl_obj.extract()?;
            let mut pl = Vec::with_capacity(pl_i64.len());
            for v in pl_i64 {
                pl.push(u16::try_from(v).map_err(|_| {
                    PyValueError::new_err(format!("reduced_gg pl entry {v} out of u16 range"))
                })?);
            }
            let n = dict_opt_u32(d, &["N"])?.unwrap_or((pl.len() / 2) as u32);
            let lat_first = dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?;
            let lat_last = dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let lon_last = dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?;
            GridSpec::ReducedGg {
                n,
                pl,
                lat_first,
                lat_last,
                lon_first,
                lon_last,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "mercator" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?
                .ok_or_else(|| PyValueError::new_err("mercator grid requires 'Ni' or 'Nx'"))?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?
                .ok_or_else(|| PyValueError::new_err("mercator grid requires 'Nj' or 'Ny'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'longitudeOfFirstGridPointInDegrees'")
                })?;
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'latitudeOfLastGridPointInDegrees'")
                })?;
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("mercator requires 'longitudeOfLastGridPointInDegrees'")
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(0.0);
            let orientation_of_grid = dict_opt_f64(
                d,
                &[
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("mercator requires 'DxInMetres' or 'DiInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("mercator requires 'DyInMetres' or 'DjInMetres'")
            })?;
            GridSpec::Mercator {
                ni,
                nj,
                lat_first,
                lon_first,
                lat_last,
                lon_last,
                lad,
                orientation_of_grid,
                dx_metres,
                dy_metres,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "polar_stereographic" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic grid requires 'Nx' or 'Ni'")
            })?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic grid requires 'Ny' or 'Nj'")
            })?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "polar_stereographic requires 'latitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "polar_stereographic requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(60.0);
            let lov = dict_opt_f64(
                d,
                &[
                    "LoVInDegrees",
                    "orientationOfTheGridInDegrees",
                    "orientationOfGridInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic requires 'DxInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("polar_stereographic requires 'DyInMetres'")
            })?;
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            GridSpec::PolarStereographic {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                south_pole_on_plane,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "lambert" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?
                .ok_or_else(|| PyValueError::new_err("lambert grid requires 'Nx' or 'Ni'"))?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?
                .ok_or_else(|| PyValueError::new_err("lambert grid requires 'Ny' or 'Nj'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("lambert requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("lambert requires 'longitudeOfFirstGridPointInDegrees'")
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(45.0);
            let lov = dict_opt_f64(d, &["LoVInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?
                .ok_or_else(|| PyValueError::new_err("lambert requires 'DxInMetres'"))?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?
                .ok_or_else(|| PyValueError::new_err("lambert requires 'DyInMetres'"))?;
            let latin1 = dict_opt_f64(d, &["Latin1InDegrees"])?.unwrap_or(lad);
            let latin2 = dict_opt_f64(d, &["Latin2InDegrees"])?.unwrap_or(latin1);
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            GridSpec::Lambert {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                latin1,
                latin2,
                lat_south_pole,
                lon_south_pole,
                south_pole_on_plane,
                i_scans_negatively: i_neg,
                j_scans_positively: j_pos,
                j_points_are_consecutive: j_consec,
                alternative_row_scanning: alt_row,
                uv_relative_to_grid: uv_rel,
            }
        }
        "sh" => {
            let j = dict_opt_u32(d, &["J", "pentagonalResolutionParameterJ"])?
                .ok_or_else(|| PyValueError::new_err("sh grid requires 'J'"))?;
            let k = dict_opt_u32(d, &["K", "pentagonalResolutionParameterK"])?.unwrap_or(j);
            let m = dict_opt_u32(d, &["M", "pentagonalResolutionParameterM"])?.unwrap_or(j);
            GridSpec::SphericalHarmonics { j, k, m }
        }
        "healpix" => {
            let nside = match dict_opt_u32(d, &["Nside", "N"])? {
                Some(n) => n,
                None => {
                    if n_values >= 12 && n_values % 12 == 0 {
                        let q = n_values / 12;
                        let r = (q as f64).sqrt().round() as usize;
                        if r > 0 && r.saturating_mul(r) == q {
                            u32::try_from(r).map_err(|_| {
                                PyValueError::new_err("healpix inferred Nside overflows u32")
                            })?
                        } else {
                            return Err(PyValueError::new_err(
                                "healpix grid requires 'Nside' or 'N' (or 12 * Nside^2 values)",
                            ));
                        }
                    } else {
                        return Err(PyValueError::new_err(
                            "healpix grid requires 'Nside' or 'N'",
                        ));
                    }
                }
            };
            let ordering_convention = match dict_opt_item(d, &["orderingConvention"])? {
                Some(v) => {
                    if let Ok(s) = v.extract::<String>() {
                        match s.as_str() {
                            "ring" | "0" => 0u8,
                            "nested" | "1" => 1u8,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "unsupported healpix orderingConvention '{other}', expected 'ring' or 'nested'"
                                )));
                            }
                        }
                    } else if let Ok(code) = v.extract::<i64>() {
                        match code {
                            0 => 0u8,
                            1 => 1u8,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "unsupported healpix orderingConvention {other}, expected 0 ('ring') or 1 ('nested')"
                                )));
                            }
                        }
                    } else {
                        return Err(PyValueError::new_err(
                            "healpix orderingConvention must be 'ring'|'nested' or 0|1",
                        ));
                    }
                }
                None => 0u8,
            };
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(45.0);
            let grid_point_position = dict_opt_u8(d, &["gridPointPosition"])?.unwrap_or(4);
            let scanning_mode = dict_opt_u8(d, &["scanningMode"])?.unwrap_or_else(|| {
                (u8::from(i_neg) << 7)
                    | (u8::from(j_pos) << 6)
                    | (u8::from(j_consec) << 5)
                    | (u8::from(alt_row) << 4)
            });
            GridSpec::Healpix {
                nside,
                ordering_convention,
                lon_first,
                grid_point_position,
                scanning_mode,
                uv_relative_to_grid: uv_rel,
            }
        }
        "lambert_azimuthal_equal_area" | "laea" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?.ok_or_else(|| {
                PyValueError::new_err("lambert_azimuthal_equal_area requires 'Nx' or 'Ni'")
            })?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?.ok_or_else(|| {
                PyValueError::new_err("lambert_azimuthal_equal_area requires 'Ny' or 'Nj'")
            })?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err(
                        "lambert_azimuthal_equal_area requires 'latitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let lon_first = dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?
                .ok_or_else(|| {
                    PyValueError::new_err(
                        "lambert_azimuthal_equal_area requires 'longitudeOfFirstGridPointInDegrees'",
                    )
                })?;
            let standard_parallel =
                dict_opt_f64(d, &["standardParallelInDegrees", "LaDInDegrees"])?.unwrap_or(0.0);
            let central_longitude =
                dict_opt_f64(d, &["centralLongitudeInDegrees", "LoVInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("lambert_azimuthal_equal_area requires 'DxInMetres'")
            })?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("lambert_azimuthal_equal_area requires 'DyInMetres'")
            })?;
            GridSpec::Projection(Box::new(ProjectionGrid::Laea(
                LambertAzimuthalEqualAreaGrid {
                    nx,
                    ny,
                    lat_first,
                    lon_first,
                    standard_parallel,
                    central_longitude,
                    dx_metres,
                    dy_metres,
                    earth,
                    scanning,
                    res_flags: scanning.to_res_byte(0x30),
                },
            )))
        }
        "albers" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?
                .ok_or_else(|| PyValueError::new_err("albers grid requires 'Nx' or 'Ni'"))?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?
                .ok_or_else(|| PyValueError::new_err("albers grid requires 'Ny' or 'Nj'"))?;
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("albers requires 'latitudeOfFirstGridPointInDegrees'")
                })?;
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.ok_or_else(|| {
                    PyValueError::new_err("albers requires 'longitudeOfFirstGridPointInDegrees'")
                })?;
            let lad = dict_opt_f64(d, &["LaDInDegrees"])?.unwrap_or(0.0);
            let lov = dict_opt_f64(d, &["LoVInDegrees"])?.unwrap_or(0.0);
            let dx_metres = dict_opt_f64(d, &["DxInMetres", "DiInMetres"])?
                .ok_or_else(|| PyValueError::new_err("albers requires 'DxInMetres'"))?;
            let dy_metres = dict_opt_f64(d, &["DyInMetres", "DjInMetres"])?
                .ok_or_else(|| PyValueError::new_err("albers requires 'DyInMetres'"))?;
            let latin1 = dict_opt_f64(d, &["Latin1InDegrees"])?.unwrap_or(lad);
            let latin2 = dict_opt_f64(d, &["Latin2InDegrees"])?.unwrap_or(latin1);
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let south_pole_on_plane =
                dict_opt_bool(d, &["southPoleOnPlane", "projectionCentreFlag"])?.unwrap_or(false);
            let projection_centre_flag = dict_opt_u8(d, &["projectionCentreFlag"])?
                .unwrap_or(if south_pole_on_plane { 0x80 } else { 0 });
            GridSpec::Projection(Box::new(ProjectionGrid::Albers(AlbersGrid {
                nx,
                ny,
                lat_first,
                lon_first,
                lad,
                lov,
                dx_metres,
                dy_metres,
                projection_centre_flag,
                latin1,
                latin2,
                lat_south_pole,
                lon_south_pole,
                earth,
                scanning,
                res_flags: scanning.to_res_byte(0x30),
            })))
        }
        "space_view" => {
            let nx = dict_opt_u32(d, &["Nx", "Ni"])?
                .ok_or_else(|| PyValueError::new_err("space_view grid requires 'Nx' or 'Ni'"))?;
            let ny = dict_opt_u32(d, &["Ny", "Nj"])?
                .ok_or_else(|| PyValueError::new_err("space_view grid requires 'Ny' or 'Nj'"))?;
            let lap = dict_opt_f64(d, &["LapInDegrees", "latitudeOfSubSatellitePointInDegrees"])?
                .unwrap_or(0.0);
            let lop = dict_opt_f64(
                d,
                &["LopInDegrees", "longitudeOfSubSatellitePointInDegrees"],
            )?
            .unwrap_or(0.0);
            let dx = dict_opt_intlike_u32(d, &["dx", "DxInGridLengths", "DxInMetres"])?
                .ok_or_else(|| PyValueError::new_err("space_view requires 'dx'"))?;
            let dy = dict_opt_intlike_u32(d, &["dy", "DyInGridLengths", "DyInMetres"])?
                .ok_or_else(|| PyValueError::new_err("space_view requires 'dy'"))?;
            let xp = dict_opt_f64(d, &["XpInGridLengths"])?.unwrap_or((nx as f64) * 0.5);
            let yp = dict_opt_f64(d, &["YpInGridLengths"])?.unwrap_or((ny as f64) * 0.5);
            let orientation = dict_opt_f64(d, &["orientationOfTheGridInDegrees"])?.unwrap_or(0.0);
            let nr = dict_opt_f64(d, &["NrInRadiusOfEarth"])?.unwrap_or(6.610839);
            let xo = dict_opt_intlike_u32(d, &["Xo"])?.unwrap_or(0);
            let yo = dict_opt_intlike_u32(d, &["Yo"])?.unwrap_or(0);
            GridSpec::Projection(Box::new(ProjectionGrid::SpaceView(SpaceViewGrid {
                nx,
                ny,
                lap,
                lop,
                dx,
                dy,
                xp,
                yp,
                orientation,
                nr,
                xo,
                yo,
                earth,
                scanning,
                res_flags: scanning.to_res_byte(0x30),
            })))
        }
        "transverse_mercator" => {
            let ni = dict_opt_u32(d, &["Ni", "Nx"])?.ok_or_else(|| {
                PyValueError::new_err("transverse_mercator grid requires 'Ni' or 'Nx'")
            })?;
            let nj = dict_opt_u32(d, &["Nj", "Ny"])?.ok_or_else(|| {
                PyValueError::new_err("transverse_mercator grid requires 'Nj' or 'Ny'")
            })?;
            let lat0 = dict_opt_f64(
                d,
                &[
                    "latitudeOfReferencePointInDegrees",
                    "latitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let lon0 = dict_opt_f64(
                d,
                &[
                    "longitudeOfReferencePointInDegrees",
                    "longitudeOfFirstGridPointInDegrees",
                ],
            )?
            .unwrap_or(0.0);
            let scale_factor = dict_opt_f64(d, &["scaleFactorAtReferencePoint"])?.unwrap_or(0.9996);
            let false_easting = dict_opt_f64(d, &["XRInMetres", "falseEasting"])?.unwrap_or(0.0);
            let false_northing = dict_opt_f64(d, &["YRInMetres", "falseNorthing"])?.unwrap_or(0.0);
            let di_metres = dict_opt_f64(d, &["DiInMetres", "DxInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("transverse_mercator requires 'DiInMetres'")
            })?;
            let dj_metres = dict_opt_f64(d, &["DjInMetres", "DyInMetres"])?.ok_or_else(|| {
                PyValueError::new_err("transverse_mercator requires 'DjInMetres'")
            })?;
            let x1 = dict_opt_f64(d, &["X1InGridLengths", "X1InMetres"])?.unwrap_or(false_easting);
            let y1 = dict_opt_f64(d, &["Y1InGridLengths", "Y1InMetres"])?.unwrap_or(false_northing);
            let x2 = dict_opt_f64(d, &["X2InGridLengths", "X2InMetres"])?
                .unwrap_or_else(|| x1 + ((ni.saturating_sub(1)) as f64) * di_metres);
            let y2 = dict_opt_f64(d, &["Y2InGridLengths", "Y2InMetres"])?
                .unwrap_or_else(|| y1 + ((nj.saturating_sub(1)) as f64) * dj_metres);
            GridSpec::Projection(Box::new(ProjectionGrid::TransverseMercator(
                TransverseMercatorGrid {
                    ni,
                    nj,
                    lat0,
                    lon0,
                    scale_factor,
                    false_easting,
                    false_northing,
                    di_metres,
                    dj_metres,
                    x1,
                    y1,
                    x2,
                    y2,
                    earth,
                    scanning,
                    res_flags: scanning.to_res_byte(0x30),
                },
            )))
        }
        "stretched_ll"
        | "stretched_rotated_ll"
        | "rotated_gg"
        | "stretched_gg"
        | "stretched_rotated_gg"
        | "reduced_rotated_gg"
        | "reduced_stretched_gg"
        | "reduced_stretched_rotated_gg" => {
            let (kind, is_reduced) = match grid_type {
                "stretched_ll" => (StretchedRotatedKind::StretchedLl, false),
                "stretched_rotated_ll" => (StretchedRotatedKind::StretchedRotatedLl, false),
                "rotated_gg" => (StretchedRotatedKind::RotatedGg, false),
                "stretched_gg" => (StretchedRotatedKind::StretchedGg, false),
                "stretched_rotated_gg" => (StretchedRotatedKind::StretchedRotatedGg, false),
                "reduced_rotated_gg" => (StretchedRotatedKind::RotatedGg, true),
                "reduced_stretched_gg" => (StretchedRotatedKind::StretchedGg, true),
                "reduced_stretched_rotated_gg" => (StretchedRotatedKind::StretchedRotatedGg, true),
                _ => unreachable!(),
            };
            let pl = if is_reduced || dict_opt_item(d, &["pl"])?.is_some() {
                let pl_obj = dict_opt_item(d, &["pl"])?.ok_or_else(|| {
                    PyValueError::new_err(format!("{grid_type} requires 'pl' list"))
                })?;
                let pl_i64: Vec<i64> = pl_obj.extract()?;
                let mut counts = Vec::with_capacity(pl_i64.len());
                for v in pl_i64 {
                    counts.push(u32::try_from(v).map_err(|_| {
                        PyValueError::new_err(format!("{grid_type} pl entry {v} out of u32 range"))
                    })?);
                }
                Some(counts)
            } else {
                None
            };
            let ni = if pl.is_some() {
                None
            } else {
                Some(dict_opt_u32(d, &["Ni", "Nx"])?.ok_or_else(|| {
                    PyValueError::new_err(format!("{grid_type} requires 'Ni' or 'Nx'"))
                })?)
            };
            let nj = match dict_opt_u32(d, &["Nj", "Ny"])? {
                Some(v) => v,
                None => match pl.as_ref() {
                    Some(p) => p.len() as u32,
                    None => {
                        return Err(PyValueError::new_err(format!(
                            "{grid_type} requires 'Nj' or 'Ny'"
                        )));
                    }
                },
            };
            let n = if kind.is_gaussian() {
                Some(dict_opt_u32(d, &["N"])?.unwrap_or(nj / 2))
            } else {
                None
            };
            let (def_lat1, def_lat2) = if kind.is_gaussian() {
                let glats = gaussian_latitudes(n.unwrap_or(1) as usize)
                    .map_err(|e| PyValueError::new_err(format!("invalid Gaussian N: {e}")))?;
                if j_pos {
                    (glats[glats.len() - 1], glats[0])
                } else {
                    (glats[0], glats[glats.len() - 1])
                }
            } else {
                (90.0, -90.0)
            };
            let lat_first =
                dict_opt_f64(d, &["latitudeOfFirstGridPointInDegrees"])?.unwrap_or(def_lat1);
            let lat_last =
                dict_opt_f64(d, &["latitudeOfLastGridPointInDegrees"])?.unwrap_or(def_lat2);
            let lon_first =
                dict_opt_f64(d, &["longitudeOfFirstGridPointInDegrees"])?.unwrap_or(0.0);
            let def_lon_last = match pl.as_ref() {
                Some(p) => {
                    let max_pl = p.iter().copied().max().unwrap_or(1).max(1) as f64;
                    360.0 - 360.0 / max_pl
                }
                None => {
                    let nx = ni.unwrap_or(1).max(1) as f64;
                    lon_first + 360.0 - 360.0 / nx
                }
            };
            let lon_last =
                dict_opt_f64(d, &["longitudeOfLastGridPointInDegrees"])?.unwrap_or(def_lon_last);
            let di = dict_opt_f64(d, &["iDirectionIncrementInDegrees"]);
            let di = di?;
            let dj = if kind.is_gaussian() {
                None
            } else {
                dict_opt_f64(d, &["jDirectionIncrementInDegrees"])?
            };
            let lat_south_pole =
                dict_opt_f64(d, &["latitudeOfSouthernPoleInDegrees"])?.unwrap_or(-90.0);
            let lon_south_pole =
                dict_opt_f64(d, &["longitudeOfSouthernPoleInDegrees"])?.unwrap_or(0.0);
            let angle_of_rotation = dict_opt_f64(d, &["angleOfRotationInDegrees"])?.unwrap_or(0.0);
            let lat_stretching_pole =
                dict_opt_f64(d, &["latitudeOfStretchingPoleInDegrees"])?.unwrap_or(90.0);
            let lon_stretching_pole =
                dict_opt_f64(d, &["longitudeOfStretchingPoleInDegrees"])?.unwrap_or(0.0);
            let stretching_factor = dict_opt_f64(d, &["stretchingFactor"])?.unwrap_or(1.0);
            let res_flags =
                scanning.to_res_byte(u8::from(di.is_some()) << 5 | u8::from(dj.is_some()) << 4);
            GridSpec::Projection(Box::new(ProjectionGrid::StretchedRotated(
                StretchedRotatedGrid {
                    kind,
                    ni,
                    nj,
                    n,
                    pl,
                    lat_first,
                    lon_first,
                    lat_last,
                    lon_last,
                    di,
                    dj,
                    lat_south_pole,
                    lon_south_pole,
                    angle_of_rotation,
                    lat_stretching_pole,
                    lon_stretching_pole,
                    stretching_factor,
                    earth,
                    scanning,
                    res_flags,
                },
            )))
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB2 gridType '{other}'"
            )));
        }
    };
    Ok(grid)
}

fn grib1_short_name_to_param(sn: &str) -> Option<u8> {
    match sn {
        "z" => Some(129),
        "t" => Some(130),
        "u" => Some(131),
        "v" => Some(132),
        "q" => Some(133),
        "sp" => Some(134),
        "w" => Some(135),
        "msl" => Some(151),
        "gh" => Some(156),
        "r" => Some(157),
        "tcc" => Some(164),
        "10u" => Some(165),
        "10v" => Some(166),
        "2t" => Some(167),
        "2d" => Some(168),
        "tp" => Some(228),
        _ => None,
    }
}

fn grib1_type_of_level_to_code(tol: &str) -> Option<u8> {
    match tol {
        "surface" => Some(1),
        "meanSea" => Some(102),
        "isobaricInhPa" => Some(100),
        "heightAboveGround" => Some(105),
        "hybrid" => Some(109),
        "depthBelowLand" => Some(111),
        "depthBelowLandLayer" => Some(112),
        "entireAtmosphere" => Some(200),
        _ => None,
    }
}

fn parse_grib1_packing(
    packing: &str,
    precision: u8,
    bits_per_value: Option<u8>,
    meta: Option<&Bound<'_, PyDict>>,
) -> PyResult<Grib1Packing> {
    match packing {
        "simple" | "grid_simple" => Ok(Grib1Packing::Simple),
        "ieee" | "grid_ieee" => {
            let eff_prec = match meta {
                Some(d) => dict_opt_u8(d, &["precision"])?,
                None => None,
            }
            .unwrap_or_else(|| {
                if precision == 2 || (precision == 1 && bits_per_value == Some(64)) {
                    2
                } else {
                    precision
                }
            });
            if !matches!(eff_prec, 1 | 2) {
                return Err(PyValueError::new_err(format!(
                    "GRIB1 grid_ieee precision={eff_prec} must be 1 (32-bit) or 2 (64-bit)"
                )));
            }
            Ok(Grib1Packing::Ieee {
                precision: eff_prec,
            })
        }
        "second_order"
        | "grid_second_order"
        | "grid_second_order_no_SPD"
        | "second_order_no_SPD"
        | "grid_second_order_SPD1"
        | "second_order_SPD1"
        | "grid_second_order_SPD2"
        | "second_order_SPD2"
        | "grid_second_order_SPD3"
        | "second_order_SPD3"
        | "grid_second_order_boustrophedonic"
        | "second_order_boustrophedonic"
        | "grid_second_order_no_boustrophedonic"
        | "second_order_no_boustrophedonic" => {
            let default_spd = match packing {
                "grid_second_order_no_SPD" | "second_order_no_SPD" => 0,
                "grid_second_order_SPD1" | "second_order_SPD1" => 1,
                "grid_second_order_SPD3" | "second_order_SPD3" => 3,
                _ => 2,
            };
            let spatial_diff_order = match meta {
                Some(d) => dict_opt_u8(
                    d,
                    &[
                        "orderOfSpatialDifferencing",
                        "orderOfSPD",
                        "spatialDiffOrder",
                    ],
                )?,
                None => None,
            }
            .unwrap_or(default_spd);
            if spatial_diff_order > 3 {
                return Err(PyValueError::new_err(format!(
                    "GRIB1 second-order spatial_diff_order={spatial_diff_order} must be in 0..=3"
                )));
            }
            let default_boustro = matches!(
                packing,
                "grid_second_order_boustrophedonic" | "second_order_boustrophedonic"
            );
            let boustrophedonic = match meta {
                Some(d) => dict_opt_bool(d, &["boustrophedonicOrdering", "boustrophedonic"])?,
                None => None,
            }
            .unwrap_or(default_boustro);
            Ok(Grib1Packing::SecondOrder {
                spatial_diff_order,
                boustrophedonic,
            })
        }
        "spectral_simple" => Ok(Grib1Packing::SpectralSimple),
        "spectral_complex" => {
            let sub_trunc = match meta {
                Some(d) => dict_opt_u8(d, &["subTruncation", "subJ", "subK", "subM"])?,
                None => None,
            };
            let laplacian = match meta {
                Some(d) => dict_opt_f64(d, &["laplacianOperator"])?,
                None => None,
            };
            Ok(Grib1Packing::SpectralComplex {
                sub_trunc,
                laplacian,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported GRIB1 packing '{other}', expected 'simple', 'grid_simple', 'grid_ieee', 'grid_second_order', 'spectral_simple', or 'spectral_complex'"
        ))),
    }
}

#[inline]
fn is_supported_grib1_override_key(key: &str) -> bool {
    matches!(
        key,
        "centre"
            | "subCentre"
            | "table2Version"
            | "gribTablesVersionNo"
            | "generatingProcessIdentifier"
            | "indicatorOfParameter"
            | "paramId"
            | "shortName"
            | "indicatorOfTypeOfLevel"
            | "typeOfLevel"
            | "level"
            | "topLevel"
            | "level2"
            | "bottomLevel"
            | "dataDate"
            | "dataTime"
            | "stepUnits"
            | "indicatorOfUnitOfTimeRange"
            | "P1"
            | "startStep"
            | "P2"
            | "endStep"
            | "stepRange"
            | "timeRangeIndicator"
            | "stepType"
    )
}

fn parse_grib1_template_overrides(
    meta: Option<&Bound<'_, PyDict>>,
    key_overrides: Option<&Bound<'_, PyDict>>,
    reg: &Registry,
) -> PyResult<Grib1TemplateOverrides> {
    if let Some(ko) = key_overrides {
        for (k_obj, _) in ko.iter() {
            let k_str = k_obj
                .extract::<String>()
                .map_err(|_| PyValueError::new_err("key_overrides keys must be strings"))?;
            if !is_supported_grib1_override_key(&k_str) {
                return Err(PyValueError::new_err(format!(
                    "unsupported or read-only GRIB1 template override key '{k_str}'"
                )));
            }
        }
    }
    let meta_empty = meta.map_or(true, |d| d.is_empty());
    let ko_empty = key_overrides.map_or(true, |d| d.is_empty());
    if meta_empty && ko_empty {
        return Ok(Grib1TemplateOverrides::default());
    }

    let ko = key_overrides;
    let mut ov = Grib1TemplateOverrides::default();

    if let Some(v) = ko_then_meta_item(ko, meta, &["centre"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("centre cannot be a bool"));
        }
        if let Ok(code) = v.extract::<i64>() {
            ov.centre = Some(u8::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("GRIB1 centre {code} out of u8 range"))
            })?);
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg.centre_code(1, &abbrev).ok_or_else(|| {
                PyValueError::new_err(format!("unknown GRIB1 centre abbreviation '{abbrev}'"))
            })?;
            ov.centre = Some(u8::try_from(code).map_err(|_| {
                PyValueError::new_err(format!("GRIB1 centre {code} out of u8 range"))
            })?);
        }
    }

    ov.sub_centre = ko_then_meta_u8(ko, meta, &["subCentre"])?;
    ov.table2_version = ko_then_meta_u8(ko, meta, &["table2Version", "gribTablesVersionNo"])?;
    ov.generating_process_identifier = ko_then_meta_u8(ko, meta, &["generatingProcessIdentifier"])?;

    if let Some(param) = ko_then_meta_u8(ko, meta, &["indicatorOfParameter"])? {
        ov.indicator_of_parameter = Some(param);
    } else if let Some(pid) = ko_then_meta_i64(ko, meta, &["paramId"])? {
        if pid >= 1000 {
            if ov.table2_version.is_none() {
                ov.table2_version = Some(u8::try_from(pid / 1000).unwrap_or(128));
            }
            ov.indicator_of_parameter = Some((pid % 1000) as u8);
        } else {
            ov.indicator_of_parameter = Some(u8::try_from(pid).map_err(|_| {
                PyValueError::new_err(format!("GRIB1 paramId {pid} out of u8 range"))
            })?);
        }
    } else if let Some(sn) = ko_then_meta_str(ko, meta, &["shortName"])? {
        ov.indicator_of_parameter = Some(grib1_short_name_to_param(&sn).ok_or_else(|| {
            PyValueError::new_err(format!(
                "cannot map shortName '{sn}' to GRIB1 indicatorOfParameter; pass indicatorOfParameter or paramId explicitly"
            ))
        })?);
    }

    if let Some(itol) = ko_then_meta_u8(ko, meta, &["indicatorOfTypeOfLevel"])? {
        ov.indicator_of_type_of_level = Some(itol);
    } else if let Some(tol) = ko_then_meta_str(ko, meta, &["typeOfLevel"])? {
        ov.indicator_of_type_of_level =
            Some(grib1_type_of_level_to_code(&tol).ok_or_else(|| {
                PyValueError::new_err(format!("unsupported GRIB1 typeOfLevel '{tol}'"))
            })?);
    }

    if let Some(v) = ko_then_meta_item(ko, meta, &["level", "topLevel"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("level cannot be a bool"));
        }
        let lvl_i64 = if let Ok(i) = v.extract::<i64>() {
            i
        } else if let Ok(f) = v.extract::<f64>() {
            if !f.is_finite() || f.fract() != 0.0 || f < 0.0 || f > 65535.0 {
                return Err(PyValueError::new_err(format!(
                    "GRIB1 level {f} must be a finite integer in 0..=65535"
                )));
            }
            f as i64
        } else {
            v.extract::<i64>()?
        };
        ov.level = Some(u16::try_from(lvl_i64).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 level {lvl_i64} out of u16 range (0..=65535)"
            ))
        })?);
    }
    if let Some(v) = ko_then_meta_item(ko, meta, &["level2", "bottomLevel"])? {
        if v.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err("level2 cannot be a bool"));
        }
        let l2_i64 = if let Ok(i) = v.extract::<i64>() {
            i
        } else if let Ok(f) = v.extract::<f64>() {
            if !f.is_finite() || f.fract() != 0.0 || f < 0.0 || f > 255.0 {
                return Err(PyValueError::new_err(format!(
                    "GRIB1 level2 {f} must be a finite integer in 0..=255"
                )));
            }
            f as i64
        } else {
            v.extract::<i64>()?
        };
        ov.level2 = Some(u8::try_from(l2_i64).map_err(|_| {
            PyValueError::new_err(format!("GRIB1 level2 {l2_i64} out of u8 range (0..=255)"))
        })?);
    }

    if let Some(dd) = ko_then_meta_i64(ko, meta, &["dataDate"])? {
        ov.data_date = Some(
            u32::try_from(dd)
                .map_err(|_| PyValueError::new_err(format!("invalid GRIB1 dataDate {dd}")))?,
        );
    }
    if let Some(dt) = ko_then_meta_i64(ko, meta, &["dataTime"])? {
        ov.data_time = Some(
            u32::try_from(dt)
                .map_err(|_| PyValueError::new_err(format!("invalid GRIB1 dataTime {dt}")))?,
        );
    }

    if let Some(su_obj) = ko_then_meta_item(ko, meta, &["stepUnits", "indicatorOfUnitOfTimeRange"])?
    {
        ov.unit_of_time_range = Some(parse_step_unit_obj(&su_obj)?);
    }

    let ko_sr = ko
        .map(|d| dict_opt_item(d, &["stepRange"]))
        .transpose()?
        .flatten()
        .map(|v| parse_step_range(&v))
        .transpose()?;
    let meta_sr = if ko_sr.is_none() {
        meta.map(|d| dict_opt_item(d, &["stepRange"]))
            .transpose()?
            .flatten()
            .map(|v| parse_step_range(&v))
            .transpose()?
    } else {
        None
    };
    let p1_opt = ko_then_meta_i64(ko, meta, &["P1", "startStep"])?
        .or_else(|| ko_sr.map(|p| p.0))
        .or_else(|| meta_sr.map(|p| p.0));
    let p2_opt = ko_then_meta_i64(ko, meta, &["P2", "endStep"])?
        .or_else(|| ko_sr.map(|p| p.1))
        .or_else(|| meta_sr.map(|p| p.1));

    if let Some(p1_val) = p1_opt {
        ov.p1 = Some(u8::try_from(p1_val).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 P1/startStep {p1_val} out of u8 range (0..=255)"
            ))
        })?);
    }
    if let Some(p2_val) = p2_opt {
        ov.p2 = Some(u8::try_from(p2_val).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 P2/endStep {p2_val} out of u8 range (0..=255)"
            ))
        })?);
    }

    if let Some(tri) = ko_then_meta_u8(ko, meta, &["timeRangeIndicator"])? {
        ov.time_range_indicator = Some(tri);
    } else if let Some(st) = ko_then_meta_str(ko, meta, &["stepType"])? {
        ov.time_range_indicator = match st.as_str() {
            "instant" => Some(0),
            "avg" => Some(3),
            "accum" => Some(4),
            _ => None,
        };
    } else if (ko_sr.is_some() || meta_sr.is_some())
        && p2_opt.is_some()
        && p1_opt.is_some()
        && p2_opt > p1_opt
    {
        ov.time_range_indicator = Some(4);
    }

    Ok(ov)
}

fn parse_grib1_encode_spec(
    meta: Option<&Bound<'_, PyDict>>,
    n_values: usize,
    reg: &Registry,
) -> PyResult<Grib1EncodeSpec> {
    let Some(d) = meta else {
        return Err(PyValueError::new_err(
            "meta dict is required for GRIB1 encoding",
        ));
    };
    let mut spec = Grib1EncodeSpec::default();

    if let Some(v) = dict_opt_item(d, &["centre"])? {
        if let Ok(code) = v.extract::<i64>() {
            spec.centre = u8::try_from(code)
                .map_err(|_| PyValueError::new_err(format!("GRIB1 centre {code} out of u8")))?;
        } else {
            let abbrev = v.extract::<String>()?;
            let code = reg.centre_code(1, &abbrev).ok_or_else(|| {
                PyValueError::new_err(format!("unknown GRIB1 centre abbreviation '{abbrev}'"))
            })?;
            spec.centre = u8::try_from(code)
                .map_err(|_| PyValueError::new_err(format!("GRIB1 centre {code} out of u8")))?;
        }
    }
    if let Some(sc) = dict_opt_u8(d, &["subCentre"])? {
        spec.sub_centre = sc;
    }
    if let Some(t2) = dict_opt_u8(d, &["table2Version", "gribTablesVersionNo"])? {
        spec.table2_version = t2;
    }
    if let Some(gpi) = dict_opt_u8(d, &["generatingProcessIdentifier"])? {
        spec.generating_process_identifier = gpi;
    }
    if let Some(gd) = dict_opt_u8(d, &["gridDefinition"])? {
        spec.grid_definition = gd;
    }

    if let Some(dd) = dict_opt_i64(d, &["dataDate"])? {
        spec.year = u16::try_from(dd / 10_000)
            .map_err(|_| PyValueError::new_err(format!("invalid dataDate {dd}")))?;
        spec.month = u8::try_from((dd / 100) % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid month in dataDate {dd}")))?;
        spec.day = u8::try_from(dd % 100)
            .map_err(|_| PyValueError::new_err(format!("invalid day in dataDate {dd}")))?;
    } else {
        if let Some(y) = dict_opt_u16(d, &["year"])? {
            spec.year = y;
        }
        if let Some(m) = dict_opt_u8(d, &["month"])? {
            spec.month = m;
        }
        if let Some(day) = dict_opt_u8(d, &["day"])? {
            spec.day = day;
        }
    }
    if let Some(dt) = dict_opt_i64(d, &["dataTime"])? {
        let h = dt / 100;
        let m = dt % 100;
        if !(0..=23).contains(&h) || !(0..=59).contains(&m) {
            return Err(PyValueError::new_err(format!("invalid dataTime {dt}")));
        }
        spec.hour = h as u8;
        spec.minute = m as u8;
    } else {
        if let Some(h) = dict_opt_u8(d, &["hour"])? {
            spec.hour = h;
        }
        if let Some(m) = dict_opt_u8(d, &["minute"])? {
            spec.minute = m;
        }
    }

    if let Some(param) = dict_opt_u8(d, &["indicatorOfParameter"])? {
        spec.indicator_of_parameter = param;
    } else if let Some(pid) = dict_opt_i64(d, &["paramId"])? {
        if pid >= 1000 {
            spec.table2_version = u8::try_from(pid / 1000).unwrap_or(128);
            spec.indicator_of_parameter = (pid % 1000) as u8;
        } else {
            spec.indicator_of_parameter = u8::try_from(pid).map_err(|_| {
                PyValueError::new_err(format!("GRIB1 paramId {pid} out of u8 range"))
            })?;
        }
    } else if let Some(sn) = dict_opt_str(d, &["shortName"])? {
        spec.indicator_of_parameter = grib1_short_name_to_param(&sn).ok_or_else(|| {
            PyValueError::new_err(format!(
                "cannot map shortName '{sn}' to GRIB1 indicatorOfParameter; pass indicatorOfParameter or paramId explicitly"
            ))
        })?;
    }

    if let Some(itol) = dict_opt_u8(d, &["indicatorOfTypeOfLevel"])? {
        spec.indicator_of_type_of_level = itol;
    } else if let Some(tol) = dict_opt_str(d, &["typeOfLevel"])? {
        spec.indicator_of_type_of_level = grib1_type_of_level_to_code(&tol).ok_or_else(|| {
            PyValueError::new_err(format!("unsupported GRIB1 typeOfLevel '{tol}'"))
        })?;
    }

    if let Some(lvl_i64) = dict_opt_intlike_i64(d, &["level", "topLevel"])? {
        spec.level = u16::try_from(lvl_i64).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 level {lvl_i64} out of u16 range (0..=65535)"
            ))
        })?;
    } else if matches!(spec.indicator_of_type_of_level, 1 | 102 | 200) {
        spec.level = 0;
    }
    if let Some(l2_i64) = dict_opt_intlike_i64(d, &["level2", "bottomLevel"])? {
        spec.level2 = Some(u8::try_from(l2_i64).map_err(|_| {
            PyValueError::new_err(format!("GRIB1 level2 {l2_i64} out of u8 range (0..=255)"))
        })?);
    }

    spec.unit_of_time_range = parse_step_unit_code(d)?;
    let step_range = dict_opt_item(d, &["stepRange"])?
        .map(|v| parse_step_range(&v))
        .transpose()?;
    if let Some(p1_val) = dict_opt_i64(d, &["P1", "startStep"])?.or_else(|| step_range.map(|p| p.0))
    {
        spec.p1 = u8::try_from(p1_val).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 P1/startStep {p1_val} out of u8 range (0..=255)"
            ))
        })?;
    }
    if let Some(p2_val) = dict_opt_i64(d, &["P2", "endStep"])?.or_else(|| step_range.map(|p| p.1)) {
        spec.p2 = u8::try_from(p2_val).map_err(|_| {
            PyValueError::new_err(format!(
                "GRIB1 P2/endStep {p2_val} out of u8 range (0..=255)"
            ))
        })?;
    }
    if let Some(tri) = dict_opt_u8(d, &["timeRangeIndicator"])? {
        spec.time_range_indicator = tri;
    } else if let Some(st) = dict_opt_str(d, &["stepType"])? {
        spec.time_range_indicator = match st.as_str() {
            "instant" => 0,
            "avg" => 3,
            "accum" => 4,
            _ => spec.time_range_indicator,
        };
    } else if step_range.is_some() && spec.p2 > spec.p1 {
        spec.time_range_indicator = 4;
    }
    if let Some(pv_obj) = dict_opt_item(d, &["pv"])? {
        spec.pv = extract_f64_values(&pv_obj)?;
    }

    let grid_type = match dict_opt_str(d, &["gridType"])? {
        Some(gt) => gt,
        None if dict_opt_item(d, &["pl"])?.is_some() => "reduced_gg".to_string(),
        None if dict_opt_item(d, &["J", "pentagonalResolutionParameterJ"])?.is_some() => {
            "sh".to_string()
        }
        None => "regular_ll".to_string(),
    };
    spec.grid = parse_grid_spec(d, &grid_type, 6, None, None, None, n_values)?;
    let (expected, _, _) = spec.grid.expected_points().map_err(encode_err_to_py)?;
    if expected != n_values {
        return Err(PyValueError::new_err(format!(
            "grid point count mismatch: expected {expected} values for gridType='{grid_type}', got {n_values}"
        )));
    }
    Ok(spec)
}

#[pyfunction]
#[pyo3(signature = (short_name=None, param_id=None, type_of_level=None, definitions_path=None))]
fn lookup_grib2_param<'py>(
    py: Python<'py>,
    short_name: Option<&str>,
    param_id: Option<i64>,
    type_of_level: Option<&str>,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
    let Some(spec) = reg.lookup_grib2_param(short_name, param_id, type_of_level) else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("discipline", spec.discipline)?;
    d.set_item("parameterCategory", spec.parameter_category)?;
    d.set_item("parameterNumber", spec.parameter_number)?;
    Ok(Some(d))
}

enum SendValues {
    BorrowedF32 { ptr: *const f32, len: usize },
    BorrowedF64 { ptr: *const f64, len: usize },
    OwnedF32(Vec<f32>),
    OwnedF64(Vec<f64>),
}

// SAFETY: Borrowed pointers point to immutable Python buffers pinned by a PEP 3118
// `Py_buffer` in `InputPins` outside `detach_scoped` / `detach_serial` for the entire
// duration of the Rust encode call.
unsafe impl Send for SendValues {}
// SAFETY: Read-only slice access across Rayon worker threads while `InputPins` stays pinned.
unsafe impl Sync for SendValues {}

#[repr(transparent)]
struct RawPyBuffer(pyo3::ffi::Py_buffer, std::marker::PhantomPinned);

pub(crate) struct InputPins<'py> {
    py: Python<'py>,
    pub(crate) objs: Vec<Py<PyAny>>,
    buffers: Vec<std::pin::Pin<Box<RawPyBuffer>>>,
}

impl<'py> InputPins<'py> {
    pub(crate) fn new(py: Python<'py>) -> Self {
        Self {
            py,
            objs: Vec::new(),
            buffers: Vec::new(),
        }
    }

    pub(crate) fn with_capacity(py: Python<'py>, obj_cap: usize) -> Self {
        Self {
            py,
            objs: Vec::with_capacity(obj_cap),
            buffers: Vec::new(),
        }
    }

    fn try_pin_readonly_simple_buffer(
        &mut self,
        obj: &Bound<'py, PyAny>,
    ) -> Option<(*const u8, usize)> {
        let mut buf = Box::new(RawPyBuffer(
            pyo3::ffi::Py_buffer::new(),
            std::marker::PhantomPinned,
        ));
        // SAFETY: `buf` is heap-allocated at a stable address and `obj` is valid under the GIL.
        let rc = unsafe {
            pyo3::ffi::PyObject_GetBuffer(
                obj.as_ptr(),
                std::ptr::addr_of_mut!(buf.0),
                pyo3::ffi::PyBUF_SIMPLE,
            )
        };
        if rc != 0 {
            // Clear any Python exception raised by PyObject_GetBuffer before falling back to an owned copy.
            drop(PyErr::fetch(self.py));
            return None;
        }
        let mut pinned = Box::into_pin(buf);
        let ptr = pinned.0.buf.cast::<u8>().cast_const();
        let len_bytes = usize::try_from(pinned.0.len).ok();
        let is_readonly = pinned.0.readonly != 0;
        let valid = is_readonly && matches!(len_bytes, Some(0))
            || (is_readonly && len_bytes.is_some() && !ptr.is_null());
        if !valid {
            // SAFETY: `pinned` was initialized by `PyObject_GetBuffer` and `self.py` guarantees GIL ownership.
            unsafe {
                let raw = std::pin::Pin::get_unchecked_mut(pinned.as_mut());
                pyo3::ffi::PyBuffer_Release(std::ptr::addr_of_mut!(raw.0));
            }
            return None;
        }
        let len = len_bytes.unwrap_or(0);
        self.buffers.push(pinned);
        Some((ptr, len))
    }
}

impl Drop for InputPins<'_> {
    fn drop(&mut self) {
        for pinned in &mut self.buffers {
            // SAFETY: `InputPins<'py>` holds `Python<'py>` (`!Send + !Sync`), so `Drop` always runs
            // while holding the GIL; each buffer was initialized once by `PyObject_GetBuffer`.
            unsafe {
                let raw = std::pin::Pin::get_unchecked_mut(pinned.as_mut());
                pyo3::ffi::PyBuffer_Release(std::ptr::addr_of_mut!(raw.0));
            }
        }
        self.buffers.clear();
        self.objs.clear();
    }
}

fn is_immutable_numpy_array(
    py: Python<'_>,
    mut arr_ptr: *mut numpy::npyffi::PyArrayObject,
) -> bool {
    for _ in 0..8 {
        if arr_ptr.is_null() {
            return false;
        }
        // SAFETY: `arr_ptr` is a valid non-null `PyArrayObject` pointer checked by `PyArray_Check` or `PyReadonlyArrayDyn`.
        let fields = unsafe { &*numpy::npyffi::_PyArray_GET_ITEM_DATA(arr_ptr.cast_const()) };
        if (fields.flags & numpy::npyffi::NPY_ARRAY_WRITEABLE) != 0 {
            return false;
        }
        if fields.base.is_null() {
            return true;
        }
        // SAFETY: `fields.base` is a non-null `PyObject` pointer under the GIL.
        if unsafe { numpy::npyffi::PyArray_Check(py, fields.base) } != 0 {
            arr_ptr = fields.base.cast::<numpy::npyffi::PyArrayObject>();
            continue;
        }
        // SAFETY: `fields.base` is a borrowed valid `PyObject*` while `arr_ptr` is alive under the GIL.
        let base_bound = unsafe { Bound::from_borrowed_ptr(py, fields.base) };
        return is_immutable_pybytes_backed(py, &base_bound);
    }
    false
}

impl SendValues {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::BorrowedF32 { len, .. } | Self::BorrowedF64 { len, .. } => *len,
            Self::OwnedF32(v) => v.len(),
            Self::OwnedF64(v) => v.len(),
        }
    }

    #[inline]
    unsafe fn as_input_values(&self) -> InputValues<'_> {
        match self {
            Self::BorrowedF32 { ptr, len } => {
                if *len == 0 {
                    InputValues::F32(&[])
                } else {
                    // SAFETY: Caller keeps the backing Python f32 buffer alive and immutable for this slice lifetime.
                    InputValues::F32(unsafe { std::slice::from_raw_parts(*ptr, *len) })
                }
            }
            Self::BorrowedF64 { ptr, len } => {
                if *len == 0 {
                    InputValues::F64(&[])
                } else {
                    // SAFETY: Caller keeps the backing Python f64 buffer alive and immutable for this slice lifetime.
                    InputValues::F64(unsafe { std::slice::from_raw_parts(*ptr, *len) })
                }
            }
            Self::OwnedF32(v) => InputValues::F32(v.as_slice()),
            Self::OwnedF64(v) => InputValues::F64(v.as_slice()),
        }
    }
}

enum SendBytes {
    Borrowed { ptr: *const u8, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: Borrowed pointers stay pinned in `_owners` outside `py.detach(...)`.
unsafe impl Send for SendBytes {}
// SAFETY: Read-only slice access across Rayon worker threads.
unsafe impl Sync for SendBytes {}

impl SendBytes {
    #[inline]
    unsafe fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: Caller keeps the backing Python bytes buffer alive and immutable for this slice lifetime.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_numpy_values<'py, T: numpy::Element + Copy>(
    obj: &Bound<'py, PyAny>,
    pins: &mut InputPins<'py>,
    mk_borrowed: fn(*const T, usize) -> SendValues,
    mk_owned: fn(Vec<T>) -> SendValues,
) -> Option<SendValues> {
    let arr = obj.extract::<PyReadonlyArrayDyn<'py, T>>().ok()?;
    if arr.is_c_contiguous() {
        if let Ok(sl) = arr.as_slice() {
            if sl.is_empty() {
                return Some(mk_owned(Vec::new()));
            }
            if is_immutable_numpy_array(pins.py, arr.as_array_ptr()) {
                if let Some((raw_ptr, len_bytes)) = pins.try_pin_readonly_simple_buffer(obj) {
                    if raw_ptr == sl.as_ptr().cast::<u8>() && len_bytes == std::mem::size_of_val(sl)
                    {
                        return Some(mk_borrowed(sl.as_ptr(), sl.len()));
                    }
                }
            }
            // Snapshot-copy writable or non-pinnable C-contiguous arrays under the GIL.
            return Some(mk_owned(sl.to_vec()));
        }
    }
    Some(mk_owned(arr.as_array().iter().copied().collect()))
}

fn extract_input_values<'py>(
    obj: &Bound<'py, PyAny>,
    pins: &mut InputPins<'py>,
) -> PyResult<SendValues> {
    if let Some(vals) = extract_numpy_values::<f32>(
        obj,
        pins,
        |ptr, len| SendValues::BorrowedF32 { ptr, len },
        SendValues::OwnedF32,
    ) {
        return Ok(vals);
    }
    if let Some(vals) = extract_numpy_values::<f64>(
        obj,
        pins,
        |ptr, len| SendValues::BorrowedF64 { ptr, len },
        SendValues::OwnedF64,
    ) {
        return Ok(vals);
    }
    Ok(SendValues::OwnedF64(obj.extract::<Vec<f64>>()?))
}

fn extract_bytes_slice<'py>(
    obj: &Bound<'py, PyAny>,
    owners: &mut Vec<Py<PyAny>>,
) -> PyResult<SendBytes> {
    if let Ok(py_bytes) = obj.cast::<PyBytes>() {
        let sl = py_bytes.as_bytes();
        let ptr = sl.as_ptr();
        let len = sl.len();
        owners.push(obj.clone().unbind());
        return Ok(SendBytes::Borrowed { ptr, len });
    }
    Ok(SendBytes::Owned(obj.extract::<Vec<u8>>()?))
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared GRIB1 encoding helper forwards pinned values, metadata overrides, packing options, and template parameters"
)]
fn encode_grib1_bytes_helper<'py>(
    py: Python<'py>,
    send_vals: &SendValues,
    owners: &mut Vec<Py<PyAny>>,
    meta: Option<&Bound<'py, PyDict>>,
    key_overrides: Option<&Bound<'py, PyDict>>,
    packing: Option<&str>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    precision: u8,
    template: Option<&Bound<'py, PyAny>>,
    reg: &Registry,
) -> PyResult<Vec<u8>> {
    if let Some(tmpl_obj) = template {
        let send_tmpl = extract_bytes_slice(tmpl_obj, owners)?;
        let eff_meta = merge_pydicts(py, meta, key_overrides)?;
        let tpl_packing = match packing {
            None | Some("template") => Grib1TemplatePacking::Inherit {
                bits_per_value,
                decimal_scale_factor,
            },
            Some(pack_name) => Grib1TemplatePacking::Explicit {
                packing: parse_grib1_packing(
                    pack_name,
                    precision,
                    bits_per_value,
                    eff_meta.as_ref(),
                )?,
                bits_per_value: bits_per_value.unwrap_or(16),
                decimal_scale_factor: decimal_scale_factor.unwrap_or(0),
            },
        };
        let overrides = parse_grib1_template_overrides(meta, key_overrides, reg)?;
        detach_scoped(py, move || {
            // SAFETY: Pinned Python input/template owners outlive this detached closure and are read-only.
            let (tmpl_slice, vals) = unsafe { (send_tmpl.as_slice(), send_vals.as_input_values()) };
            encode_grib1_from_template(tmpl_slice, vals, &overrides, tpl_packing)
        })
        .map_err(encode_err_to_py)
    } else {
        let eff_meta = merge_pydicts(py, meta, key_overrides)?;
        let spec = parse_grib1_encode_spec(eff_meta.as_ref(), send_vals.len(), reg)?;
        let g1_packing = match packing {
            Some(pack_name) => {
                parse_grib1_packing(pack_name, precision, bits_per_value, eff_meta.as_ref())?
            }
            None => match &spec.grid {
                GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                _ => Grib1Packing::Simple,
            },
        };
        let bpv = bits_per_value.unwrap_or(16);
        let dec = decimal_scale_factor.unwrap_or(0);
        detach_scoped(py, move || {
            // SAFETY: Pinned Python input owner outlives this detached closure and is read-only.
            let vals = unsafe { send_vals.as_input_values() };
            encode_grib1_message_with_packing(vals, &spec, g1_packing, bpv, dec)
        })
        .map_err(encode_err_to_py)
    }
}

#[pyfunction]
#[pyo3(
    name = "encode_grib2_message",
    signature = (values, meta=None, packing=None, bits_per_value=None, decimal_scale_factor=None, precision=1, template=None, definitions_path=None, edition=2, sub_index=0, key_overrides=None, capture_jump_info=false)
)]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python encode_grib2_message keyword signature"
)]
fn encode_grib2_message_py<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    meta: Option<Bound<'py, PyDict>>,
    packing: Option<&str>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    precision: u8,
    template: Option<&Bound<'py, PyAny>>,
    definitions_path: Option<Vec<String>>,
    edition: u8,
    sub_index: usize,
    key_overrides: Option<Bound<'py, PyDict>>,
    capture_jump_info: bool,
) -> PyResult<Py<PyAny>> {
    if !matches!(edition, 1 | 2) {
        return Err(PyValueError::new_err(format!(
            "unsupported GRIB edition {edition}, expected 1 or 2"
        )));
    }
    let mut pins = InputPins::with_capacity(py, 2);
    let send_vals = extract_input_values(values, &mut pins)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());

    if edition == 1 {
        let bytes = encode_grib1_bytes_helper(
            py,
            &send_vals,
            &mut pins.objs,
            meta.as_ref(),
            key_overrides.as_ref(),
            packing,
            bits_per_value,
            decimal_scale_factor,
            precision,
            template,
            reg,
        )?;
        drop(pins);
        let py_bytes = PyBytes::new(py, &bytes);
        if capture_jump_info {
            return Ok(PyTuple::new(py, [py_bytes.into_any(), py.None().into_bound(py)])?.into());
        }
        return Ok(py_bytes.into_any().unbind());
    }

    let (bytes, jump_info) = if let Some(tmpl_obj) = template {
        let send_tmpl = extract_bytes_slice(tmpl_obj, &mut pins.objs)?;
        let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
        let tpl_packing = match packing {
            None | Some("template") => TemplatePacking::Inherit {
                bits_per_value,
                decimal_scale_factor,
            },
            Some(pack_name) => TemplatePacking::Explicit(parse_packing_spec(
                pack_name,
                bits_per_value.unwrap_or(16),
                decimal_scale_factor.unwrap_or(0),
                precision,
                eff_meta.as_ref(),
            )?),
        };
        let overrides = parse_template_overrides(
            meta.as_ref(),
            key_overrides.as_ref(),
            // SAFETY: `send_tmpl` is backed by a pinned read-only Python buffer alive on the caller frame.
            unsafe { send_tmpl.as_slice() },
            sub_index,
            reg,
        )?;
        detach_scoped(py, move || {
            // SAFETY: Pinned Python input/template owners outlive this detached closure and are read-only.
            let (tmpl_slice, vals) = unsafe { (send_tmpl.as_slice(), send_vals.as_input_values()) };
            encode_from_template_with_options_and_jump_info(
                tmpl_slice,
                vals,
                &overrides,
                tpl_packing,
                sub_index,
                capture_jump_info,
            )
        })
        .map_err(encode_err_to_py)?
    } else {
        let eff_meta = merge_pydicts(py, meta.as_ref(), key_overrides.as_ref())?;
        let pack_name = packing.unwrap_or("simple");
        let pack_spec = parse_packing_spec(
            pack_name,
            bits_per_value.unwrap_or(16),
            decimal_scale_factor.unwrap_or(0),
            precision,
            eff_meta.as_ref(),
        )?;
        let spec = parse_grib2_encode_spec(eff_meta.as_ref(), send_vals.len(), reg)?;
        detach_scoped(py, move || {
            // SAFETY: Pinned Python input owner outlives this detached closure and is read-only.
            let vals = unsafe { send_vals.as_input_values() };
            encode_grib2_message_with_jump_info(vals, &spec, pack_spec, capture_jump_info)
        })
        .map_err(encode_err_to_py)?
    };
    drop(pins);
    let py_bytes = PyBytes::new(py, &bytes);
    if capture_jump_info {
        let ji_obj = match jump_info {
            Some(inner) => Py::new(py, PyJumpInfo { inner })?.into_any(),
            None => py.None(),
        };
        Ok(PyTuple::new(py, [py_bytes.into_any().unbind(), ji_obj])?.into())
    } else {
        Ok(py_bytes.into_any().unbind())
    }
}

#[pyfunction]
#[pyo3(
    name = "encode_grib1_message",
    signature = (values, meta=None, bits_per_value=None, decimal_scale_factor=None, definitions_path=None, *, packing=None, template=None, key_overrides=None, precision=1)
)]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python encode_grib1_message keyword signature"
)]
fn encode_grib1_message_py<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    meta: Option<Bound<'py, PyDict>>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    definitions_path: Option<Vec<String>>,
    packing: Option<&str>,
    template: Option<&Bound<'py, PyAny>>,
    key_overrides: Option<Bound<'py, PyDict>>,
    precision: u8,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut pins = InputPins::with_capacity(py, 2);
    let send_vals = extract_input_values(values, &mut pins)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
    let bytes = encode_grib1_bytes_helper(
        py,
        &send_vals,
        &mut pins.objs,
        meta.as_ref(),
        key_overrides.as_ref(),
        packing,
        bits_per_value,
        decimal_scale_factor,
        precision,
        template,
        reg,
    )?;
    drop(pins);
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
#[pyo3(name = "bundle_grib2_messages", signature = (messages,))]
fn bundle_grib2_messages_py<'py>(
    py: Python<'py>,
    messages: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut owners: Vec<Py<PyAny>> = Vec::new();
    let mut raw_msgs: Vec<SendBytes> = Vec::new();
    for item_res in messages.try_iter()? {
        let item = item_res?;
        raw_msgs.push(extract_bytes_slice(&item, &mut owners)?);
    }
    let bundled = detach_serial(py, move || {
        // SAFETY: All `raw_msgs` buffers are pinned read-only Python owners alive for this detached closure.
        let slices: Vec<&[u8]> = raw_msgs.iter().map(|m| unsafe { m.as_slice() }).collect();
        bundle_grib2_messages_slices(&slices)
    })
    .map_err(encode_err_to_py)?;
    drop(owners);
    Ok(PyBytes::new(py, &bundled))
}

enum OwnedEncodeJob {
    FromSpec {
        values: SendValues,
        spec: Box<Grib2EncodeSpec>,
        packing: PackingSpec,
    },
    FromTemplate {
        template: SendBytes,
        values: SendValues,
        overrides: Box<TemplateOverrides>,
        packing: TemplatePacking,
        sub_index: usize,
    },
}

enum OwnedGrib1Job {
    FromSpec {
        values: SendValues,
        spec: Grib1EncodeSpec,
        packing: Grib1Packing,
        bits_per_value: u8,
        decimal_scale_factor: i16,
    },
    FromTemplate {
        template: SendBytes,
        values: SendValues,
        overrides: Grib1TemplateOverrides,
        packing: Grib1TemplatePacking,
    },
}

#[pyfunction]
#[pyo3(signature = (
    path,
    messages,
    mode="wb",
    definitions_path=None,
    bundle_submessages=false,
    edition=2,
    key_overrides=None,
    return_jump_info=false,
    compression="auto",
    compression_level=None,
    progress=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python write_grib2_messages keyword signature"
)]
fn write_grib2_messages<'py>(
    py: Python<'py>,
    path: PathBuf,
    messages: &Bound<'py, PyAny>,
    mode: &str,
    definitions_path: Option<Vec<String>>,
    bundle_submessages: bool,
    edition: u8,
    key_overrides: Option<Bound<'py, PyDict>>,
    return_jump_info: bool,
    compression: Option<&str>,
    compression_level: Option<i32>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    if !matches!(edition, 1 | 2) {
        return Err(PyValueError::new_err(format!(
            "unsupported GRIB edition {edition}, expected 1 or 2"
        )));
    }
    let out_comp = OutputCompression::resolve(compression, compression_level, &path)
        .map_err(encode_err_to_py)?;
    if return_jump_info && out_comp.is_compressed() {
        return Err(PyValueError::new_err(
            "return_jump_info=True is not supported when output compression is active (compressed stream byte offsets are not GRIB message offsets)",
        ));
    }
    let progress_arg = parse_progress_arg(progress)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
    let append = match mode {
        "wb" | "w" => false,
        "ab" | "a" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported file mode '{other}', expected 'wb' or 'ab'"
            )));
        }
    };

    let mut pins = InputPins::new(py);
    let mut owned_jobs = Vec::new();
    let mut grib1_jobs = Vec::new();
    for item_res in messages.try_iter()? {
        let item = item_res?;
        let tup = item.cast::<PyTuple>().map_err(|_| {
            PyValueError::new_err("each message entry must be a 7-tuple, 8-tuple, or 9-tuple")
        })?;
        let tup_len = tup.len();
        if !(7..=9).contains(&tup_len) {
            return Err(PyValueError::new_err(format!(
                "each message entry must have 7, 8, or 9 items, got {tup_len}"
            )));
        }
        let values = extract_input_values(&tup.get_item(0)?, &mut pins)?;
        let meta_obj = tup.get_item(1)?;
        let meta_dict: Option<Bound<'_, PyDict>> = if meta_obj.is_none() {
            None
        } else {
            Some(meta_obj.extract()?)
        };
        let packing_opt: Option<String> = tup.get_item(2)?.extract()?;
        let bpv_opt: Option<u8> = tup.get_item(3)?.extract()?;
        let dec_opt: Option<i16> = tup.get_item(4)?.extract()?;

        let (precision, template, row_edition, sub_index, row_ko): (
            u8,
            Option<SendBytes>,
            Option<u8>,
            usize,
            Option<Bound<'_, PyDict>>,
        ) = if tup_len == 7 {
            let precision: u8 = tup.get_item(5)?.extract()?;
            let tmpl_obj = tup.get_item(6)?;
            let template = if tmpl_obj.is_none() {
                None
            } else {
                Some(extract_bytes_slice(&tmpl_obj, &mut pins.objs)?)
            };
            (precision, template, None, 0, None)
        } else {
            let item5 = tup.get_item(5)?;
            let ko_item: Option<Bound<'_, PyDict>> = if tup_len == 9 {
                let obj8 = tup.get_item(8)?;
                if obj8.is_none() {
                    None
                } else {
                    Some(obj8.extract()?)
                }
            } else {
                None
            };
            if item5.is_instance_of::<PyInt>() && !item5.is_instance_of::<PyBool>() {
                // (values, meta, packing, bpv, dec_scale, precision, template, sub_index[, key_overrides])
                let precision: u8 = item5.extract()?;
                let tmpl_obj = tup.get_item(6)?;
                let template = if tmpl_obj.is_none() {
                    None
                } else {
                    Some(extract_bytes_slice(&tmpl_obj, &mut pins.objs)?)
                };
                let sub_idx: usize = tup.get_item(7)?.extract()?;
                (precision, template, None, sub_idx, ko_item)
            } else {
                // (values, meta, packing, bpv, dec_scale, template, edition, sub_index[, key_overrides])
                let template = if item5.is_none() {
                    None
                } else {
                    Some(extract_bytes_slice(&item5, &mut pins.objs)?)
                };
                let row_ed: Option<u8> = tup.get_item(6)?.extract()?;
                let sub_idx: usize = tup.get_item(7)?.extract()?;
                (1, template, row_ed, sub_idx, ko_item)
            }
        };

        let merged_ko = merge_pydicts(py, key_overrides.as_ref(), row_ko.as_ref())?;

        if let Some(re) = row_edition {
            if re != edition {
                return Err(PyValueError::new_err(format!(
                    "message entry edition {re} does not match write_grib2_messages edition={edition}"
                )));
            }
        }

        if edition == 1 {
            if let Some(tmpl) = template {
                let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;
                let tpl_packing = match packing_opt.as_deref() {
                    None | Some("template") => Grib1TemplatePacking::Inherit {
                        bits_per_value: bpv_opt,
                        decimal_scale_factor: dec_opt,
                    },
                    Some(pack_name) => Grib1TemplatePacking::Explicit {
                        packing: parse_grib1_packing(
                            pack_name,
                            precision,
                            bpv_opt,
                            eff_meta.as_ref(),
                        )?,
                        bits_per_value: bpv_opt.unwrap_or(16),
                        decimal_scale_factor: dec_opt.unwrap_or(0),
                    },
                };
                let overrides =
                    parse_grib1_template_overrides(meta_dict.as_ref(), merged_ko.as_ref(), reg)?;
                grib1_jobs.push(OwnedGrib1Job::FromTemplate {
                    template: tmpl,
                    values,
                    overrides,
                    packing: tpl_packing,
                });
            } else {
                let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;
                let spec = parse_grib1_encode_spec(eff_meta.as_ref(), values.len(), reg)?;
                let g1_packing = match packing_opt.as_deref() {
                    Some(pack_name) => {
                        parse_grib1_packing(pack_name, precision, bpv_opt, eff_meta.as_ref())?
                    }
                    None => match &spec.grid {
                        GridSpec::SphericalHarmonics { .. } => Grib1Packing::SpectralSimple,
                        _ => Grib1Packing::Simple,
                    },
                };
                grib1_jobs.push(OwnedGrib1Job::FromSpec {
                    values,
                    spec,
                    packing: g1_packing,
                    bits_per_value: bpv_opt.unwrap_or(16),
                    decimal_scale_factor: dec_opt.unwrap_or(0),
                });
            }
            continue;
        }

        if let Some(tmpl) = template {
            let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;
            let tpl_packing = match packing_opt.as_deref() {
                None | Some("template") => TemplatePacking::Inherit {
                    bits_per_value: bpv_opt,
                    decimal_scale_factor: dec_opt,
                },
                Some(pack_name) => TemplatePacking::Explicit(parse_packing_spec(
                    pack_name,
                    bpv_opt.unwrap_or(16),
                    dec_opt.unwrap_or(0),
                    precision,
                    eff_meta.as_ref(),
                )?),
            };
            let overrides = parse_template_overrides(
                meta_dict.as_ref(),
                merged_ko.as_ref(),
                // SAFETY: `tmpl` is backed by a pinned read-only Python buffer alive on the caller frame.
                unsafe { tmpl.as_slice() },
                sub_index,
                reg,
            )?;
            owned_jobs.push(OwnedEncodeJob::FromTemplate {
                template: tmpl,
                values,
                overrides: Box::new(overrides),
                packing: tpl_packing,
                sub_index,
            });
        } else {
            let eff_meta = merge_pydicts(py, meta_dict.as_ref(), merged_ko.as_ref())?;
            let pack_name = packing_opt.as_deref().unwrap_or("simple");
            let pack_spec = parse_packing_spec(
                pack_name,
                bpv_opt.unwrap_or(16),
                dec_opt.unwrap_or(0),
                precision,
                eff_meta.as_ref(),
            )?;
            let spec = writer::parse_grib2_spec_with_wave_extensions(
                eff_meta.as_ref(),
                values.len(),
                reg,
            )?;
            owned_jobs.push(OwnedEncodeJob::FromSpec {
                values,
                spec: Box::new(spec),
                packing: pack_spec,
            });
        }
    }

    let total_expected_msgs = if edition == 1 {
        grib1_jobs.len()
    } else if bundle_submessages {
        usize::from(!owned_jobs.is_empty())
    } else {
        owned_jobs.len()
    };
    let batches = if edition == 1 {
        let g1_stream: Vec<Grib1StreamJob<'_>> = grib1_jobs
            .iter()
            .map(|job| match job {
                OwnedGrib1Job::FromSpec {
                    values,
                    spec,
                    packing,
                    bits_per_value,
                    decimal_scale_factor,
                } => Grib1StreamJob::FromSpec {
                    // SAFETY: `values` is backed by a pinned read-only Python buffer alive across the detached closure.
                    values: unsafe { values.as_input_values() },
                    spec,
                    packing: *packing,
                    bits_per_value: *bits_per_value,
                    decimal_scale_factor: *decimal_scale_factor,
                },
                OwnedGrib1Job::FromTemplate {
                    template,
                    values,
                    overrides,
                    packing,
                } => Grib1StreamJob::FromTemplate {
                    // SAFETY: `template` is backed by a pinned read-only Python buffer alive across the detached closure.
                    template: unsafe { template.as_slice() },
                    // SAFETY: `values` is backed by a pinned read-only Python buffer alive across the detached closure.
                    values: unsafe { values.as_input_values() },
                    overrides,
                    packing: *packing,
                },
            })
            .collect();
        vec![writer::DetachedBatch::Grib1(g1_stream)]
    } else {
        let jobs: Vec<EncodeJob<'_>> = owned_jobs
            .iter()
            .map(|j| match j {
                OwnedEncodeJob::FromSpec {
                    values,
                    spec,
                    packing,
                } => EncodeJob::FromSpec {
                    // SAFETY: `values` is backed by a pinned read-only Python buffer alive across the detached closure.
                    values: unsafe { values.as_input_values() },
                    spec: spec.as_ref(),
                    packing: *packing,
                },
                OwnedEncodeJob::FromTemplate {
                    template,
                    values,
                    overrides,
                    packing,
                    sub_index,
                } => EncodeJob::FromTemplateWithOptions {
                    // SAFETY: `template` is backed by a pinned read-only Python buffer alive across the detached closure.
                    template: unsafe { template.as_slice() },
                    // SAFETY: `values` is backed by a pinned read-only Python buffer alive across the detached closure.
                    values: unsafe { values.as_input_values() },
                    overrides: overrides.as_ref(),
                    packing: *packing,
                    sub_index: *sub_index,
                },
            })
            .collect();
        vec![writer::DetachedBatch::Grib2(jobs)]
    };

    let out = writer::stream_batches_to_file_py(
        py,
        &path,
        append,
        return_jump_info,
        out_comp,
        &progress_arg,
        total_expected_msgs,
        bundle_submessages,
        batches,
    )?;
    drop(pins);
    Ok(out)
}

#[inline]
fn be_u24(b: &[u8]) -> usize {
    ((b[0] as usize) << 16) | ((b[1] as usize) << 8) | (b[2] as usize)
}

#[inline]
fn be_u32(b: &[u8]) -> usize {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize
}

#[inline]
fn be_u64(b: &[u8]) -> usize {
    u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize
}

fn scan_prefix_submessage(
    prefix: &[u8],
    target_sub_index: usize,
) -> PyResult<(SubmessageRef, usize, usize)> {
    if prefix.len() < 8 || &prefix[0..4] != b"GRIB" {
        return Err(PyValueError::new_err(
            "prefix_bytes must start with 'GRIB' magic and be >= 8 bytes",
        ));
    }
    let edition = prefix[7];
    match edition {
        1 => {
            if target_sub_index != 0 {
                return Err(PyValueError::new_err(format!(
                    "GRIB1 message has only sub_index=0, got sub_index={target_sub_index}"
                )));
            }
            let raw_tlen = be_u24(&prefix[4..7]);
            let mut cursor = 8usize;
            if cursor + 3 > prefix.len() {
                return Err(PyValueError::new_err(
                    "GRIB1 prefix truncated before Section 1",
                ));
            }
            let sec1_len = be_u24(&prefix[cursor..cursor + 3]);
            if sec1_len < 28 || cursor + sec1_len > prefix.len() {
                return Err(PyValueError::new_err("GRIB1 prefix Section 1 truncated"));
            }
            let sec1_span = SectionSpan {
                offset: cursor,
                len: sec1_len,
            };
            let flags = prefix[cursor + 7];
            let has_sec2 = (flags & 0x80) != 0;
            let has_sec3 = (flags & 0x40) != 0;
            cursor += sec1_len;

            let mut sec2_span = None;
            if has_sec2 {
                if cursor + 3 > prefix.len() {
                    return Err(PyValueError::new_err(
                        "GRIB1 prefix truncated before Section 2",
                    ));
                }
                let sec2_len = be_u24(&prefix[cursor..cursor + 3]);
                if sec2_len < 6 || cursor + sec2_len > prefix.len() {
                    return Err(PyValueError::new_err("GRIB1 prefix Section 2 truncated"));
                }
                sec2_span = Some(SectionSpan {
                    offset: cursor,
                    len: sec2_len,
                });
                cursor += sec2_len;
            }

            let mut sec3_span = None;
            if has_sec3 {
                if cursor + 3 > prefix.len() {
                    return Err(PyValueError::new_err(
                        "GRIB1 prefix truncated before Section 3",
                    ));
                }
                let sec3_len = be_u24(&prefix[cursor..cursor + 3]);
                if sec3_len < 6 || cursor + sec3_len > prefix.len() {
                    return Err(PyValueError::new_err("GRIB1 prefix Section 3 truncated"));
                }
                sec3_span = Some(SectionSpan {
                    offset: cursor,
                    len: sec3_len,
                });
                cursor += sec3_len;
            }

            if cursor + 12 > prefix.len() {
                return Err(PyValueError::new_err(
                    "GRIB1 prefix truncated before Section 4 BDS header",
                ));
            }
            let coded_sec4_len = be_u24(&prefix[cursor..cursor + 3]);
            let actual_total = if (raw_tlen & 0x80_0000) != 0 && coded_sec4_len < 120 {
                (raw_tlen & 0x7f_ffff)
                    .saturating_mul(120)
                    .saturating_sub(coded_sec4_len)
                    .saturating_add(4)
            } else {
                raw_tlen
            };
            let sec4_span = SectionSpan {
                offset: cursor,
                len: (prefix.len() - cursor).min(coded_sec4_len.max(14)),
            };
            let md5_grid_section =
                sec2_span.map_or([0u8; 16], |s| compute_grid_section_md5(s.slice(prefix)));
            let sub = SubmessageRef {
                msg_offset: 0,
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
                md5_grid_section,
            };
            Ok((sub, cursor, actual_total))
        }
        2 => {
            if prefix.len() < 16 {
                return Err(PyValueError::new_err("GRIB2 prefix shorter than 16 bytes"));
            }
            let total_len = be_u64(&prefix[8..16]);
            let discipline = prefix[6];
            let mut cursor = 16usize;
            let mut sec1: Option<SectionSpan> = None;
            let mut sec2: Option<SectionSpan> = None;
            let mut sec3: Option<SectionSpan> = None;
            let mut sec4: Option<SectionSpan> = None;
            let mut sec5: Option<SectionSpan> = None;
            let mut sec6: Option<SectionSpan> = None;
            let mut prev_sec6: Option<SectionSpan> = None;
            let mut current_sub_index = 0usize;

            while cursor + 5 <= prefix.len() {
                if &prefix[cursor..cursor + 4] == b"7777" {
                    break;
                }
                let sec_len = be_u32(&prefix[cursor..cursor + 4]);
                let sec_num = prefix[cursor + 4];
                if sec_num == 7 {
                    if sec1.is_none() || sec3.is_none() || sec4.is_none() || sec5.is_none() {
                        return Err(PyValueError::new_err(
                            "GRIB2 prefix missing required Section 1/3/4/5 before Section 7",
                        ));
                    }
                    if current_sub_index == target_sub_index {
                        let avail = (prefix.len() - cursor).min(sec_len.max(5));
                        let sec7 = Some(SectionSpan {
                            offset: cursor,
                            len: avail,
                        });
                        let md5_grid_section =
                            sec3.map_or([0u8; 16], |s| compute_grid_section_md5(s.slice(prefix)));
                        let sub = SubmessageRef {
                            msg_offset: 0,
                            msg_len: total_len,
                            sub_index: target_sub_index as u32,
                            edition: 2,
                            discipline,
                            sections: [None, sec1, sec2, sec3, sec4, sec5, sec6, sec7],
                            md5_grid_section,
                        };
                        return Ok((sub, cursor, total_len));
                    }
                    if sec_len < 5 || cursor + sec_len > prefix.len() {
                        return Err(PyValueError::new_err(format!(
                            "GRIB2 prefix Section 7 (sub_index {current_sub_index}) truncated before sub_index {target_sub_index}"
                        )));
                    }
                    cursor += sec_len;
                    current_sub_index += 1;
                    continue;
                }
                if sec_len < 5 || cursor + sec_len > prefix.len() {
                    return Err(PyValueError::new_err(format!(
                        "GRIB2 prefix Section {sec_num} truncated before Section 7"
                    )));
                }
                let span = SectionSpan {
                    offset: cursor,
                    len: sec_len,
                };
                cursor += sec_len;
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
                        sec3 = None;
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
                        if sec_len >= 6 && prefix[span.offset + 5] == 254 {
                            sec6 = prev_sec6;
                        } else {
                            sec6 = Some(span);
                            if sec_len >= 6 && prefix[span.offset + 5] == 0 {
                                prev_sec6 = Some(span);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Err(PyValueError::new_err(
                "GRIB2 prefix did not reach Section 7 header",
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported GRIB edition {other}"
        ))),
    }
}

const MAX_ZSTD_PREFIX_PROBE_BYTES: usize = 8 * 1024 * 1024;

#[pyfunction]
#[pyo3(signature = (source, max_bytes=65536, allow_truncated=false))]
fn decompress_zstd_prefix<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
    max_bytes: usize,
    allow_truncated: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let cap = max_bytes.min(MAX_ZSTD_PREFIX_PROBE_BYTES);
    let out = if let Ok(path_str) = source.extract::<String>() {
        detach_serial(py, move || {
            gribx_core::archive::decompress_zstd_file_prefix(Path::new(&path_str), cap)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?
    } else {
        let mut owners = Vec::with_capacity(1);
        let send_buf = extract_bytes_slice(source, &mut owners)?;
        detach_serial(py, move || {
            // SAFETY: `send_buf` is backed by a pinned read-only Python buffer kept alive by `owners`.
            let slice = unsafe { send_buf.as_slice() };
            gribx_core::archive::decompress_zstd_prefix(slice, cap, allow_truncated)
        })
        .map_err(|e| PyIOError::new_err(e.to_string()))?
    };
    Ok(PyBytes::new(py, &out))
}

#[pyfunction]
#[pyo3(signature = (prefix_bytes, sub_index=0))]
fn probe_prefix_needed_bytes(
    prefix_bytes: &Bound<'_, PyAny>,
    sub_index: usize,
) -> PyResult<Option<usize>> {
    let mut owners = Vec::with_capacity(1);
    let send_prefix = extract_bytes_slice(prefix_bytes, &mut owners)?;
    // SAFETY: `send_prefix` is backed by a pinned read-only Python buffer alive on the caller frame.
    let prefix = unsafe { send_prefix.as_slice() };
    if prefix.len() < 8 || &prefix[0..4] != b"GRIB" {
        return Ok(None);
    }
    let edition = prefix[7];
    let needed = match edition {
        1 => {
            if sub_index != 0 {
                return Ok(None);
            }
            let raw_tlen = be_u24(&prefix[4..7]);
            let mut cursor = 8usize;
            if cursor + 8 > prefix.len() {
                return Ok(Some(cursor + 8));
            }
            let sec1_len = be_u24(&prefix[cursor..cursor + 3]);
            if sec1_len < 28 {
                return Ok(None);
            }
            if cursor + sec1_len > prefix.len() {
                return Ok(Some(cursor + sec1_len + 12));
            }
            let flags = prefix[cursor + 7];
            let has_sec2 = (flags & 0x80) != 0;
            let has_sec3 = (flags & 0x40) != 0;
            cursor += sec1_len;
            if has_sec2 {
                if cursor + 3 > prefix.len() {
                    return Ok(Some(cursor + 3));
                }
                let sec2_len = be_u24(&prefix[cursor..cursor + 3]);
                if sec2_len < 6 {
                    return Ok(None);
                }
                if cursor + sec2_len > prefix.len() {
                    return Ok(Some(
                        (cursor + sec2_len + 12).min(raw_tlen.max(cursor + sec2_len)),
                    ));
                }
                cursor += sec2_len;
            }
            if has_sec3 {
                if cursor + 3 > prefix.len() {
                    return Ok(Some(cursor + 3));
                }
                let sec3_len = be_u24(&prefix[cursor..cursor + 3]);
                if sec3_len < 6 {
                    return Ok(None);
                }
                if cursor + sec3_len > prefix.len() {
                    return Ok(Some(cursor + sec3_len + 12));
                }
                cursor += sec3_len;
            }
            if cursor + 12 > prefix.len() {
                return Ok(Some(cursor + 12));
            }
            None
        }
        2 => {
            if prefix.len() < 16 {
                return Ok(None);
            }
            let total_len = be_u64(&prefix[8..16]);
            let mut cursor = 16usize;
            let mut current_sub_index = 0usize;
            let mut result = None;
            while cursor + 5 <= prefix.len() {
                if &prefix[cursor..cursor + 4] == b"7777" {
                    return Ok(None);
                }
                let sec_len = be_u32(&prefix[cursor..cursor + 4]);
                let sec_num = prefix[cursor + 4];
                if sec_num == 7 {
                    if current_sub_index == sub_index {
                        return Ok(None);
                    }
                    if sec_len < 5 {
                        return Ok(None);
                    }
                    if cursor + sec_len > prefix.len() {
                        result = Some((cursor + sec_len + 5).min(total_len));
                        break;
                    }
                    cursor += sec_len;
                    current_sub_index += 1;
                    continue;
                }
                if sec_len < 5 {
                    return Ok(None);
                }
                if cursor + sec_len > prefix.len() {
                    result = Some((cursor + sec_len + 5).min(total_len));
                    break;
                }
                cursor += sec_len;
            }
            if result.is_none()
                && !(cursor + 4 <= prefix.len() && &prefix[cursor..cursor + 4] == b"7777")
                && total_len > prefix.len()
                && cursor < total_len
            {
                let want = (cursor + 5).min(total_len);
                if want > prefix.len() {
                    result = Some(want);
                }
            }
            result
        }
        _ => None,
    };
    drop(owners);
    Ok(needed)
}

#[pyfunction]
#[pyo3(signature = (prefix_bytes, prefer_local=false, definitions_path=None, include_coords=true, has_jump_info=false, sub_index=0, include_grid_spec=false))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python inspect_grib_prefix keyword signature"
)]
fn inspect_grib_prefix<'py>(
    py: Python<'py>,
    prefix_bytes: &Bound<'py, PyAny>,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
    include_coords: bool,
    has_jump_info: bool,
    sub_index: usize,
    include_grid_spec: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut owners = Vec::with_capacity(1);
    let send_prefix = extract_bytes_slice(prefix_bytes, &mut owners)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    // SAFETY: `send_prefix` is backed by a pinned read-only Python buffer alive on the caller frame.
    let prefix_slice = unsafe { send_prefix.as_slice() };
    let (sub, data_sec_offset, msg_len) = scan_prefix_submessage(prefix_slice, sub_index)?;
    let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
    let meta = extract_submessage_meta(prefix_slice, &sub, reg, prefer_local, false);
    let can_slice_fixed = plan_submessage_byte_ranges(prefix_slice, &sub, &meta.grid, &[])
        .map(|opt| opt.is_some())
        .unwrap_or(false);
    let can_slice_jump_info = has_jump_info
        && sub.edition == 2
        && !meta.grid.grid_type.ends_with("sh")
        && !meta.grid.grid_type.contains("spectral")
        && sub.sections[5]
            .map(|s| s.slice(prefix_slice))
            .is_some_and(|s5| {
                s5.len() >= 11 && matches!(u16::from_be_bytes([s5[9], s5[10]]), 2 | 3 | 42)
            });
    let can_slice_bytes = can_slice_fixed || can_slice_jump_info;

    let out = PyDict::new(py);
    out.set_item("meta", submessage_meta_to_pydict(py, &meta, None)?)?;
    if include_coords {
        let coords = build_grid_coordinates(&meta.grid).map_err(|e| decode_err_to_py(py, e))?;
        let coords_dict = grid_coords_to_pydict(py, coords, meta.grid.j_points_are_consecutive)?;
        enrich_grid_coords_pydict(py, &coords_dict, &meta.grid)?;
        out.set_item("grid_coords", coords_dict)?;
    } else {
        out.set_item("grid_coords", py.None())?;
    }
    if include_grid_spec {
        let spec = grid_spec_to_pydict(py, &meta)?;
        if include_coords && meta.grid.grid_type == "triangular_grid" {
            if let Some(ExtendedGridInfo::Triangular(t)) = meta.grid.ext.as_deref() {
                if let Ok((lats, lons)) = t.latlons() {
                    spec.set_item("latitudes", PyArray1::from_vec(py, lats))?;
                    spec.set_item("longitudes", PyArray1::from_vec(py, lons))?;
                }
            }
        }
        out.set_item("grid_spec", spec)?;
    }
    out.set_item("data_sec_offset", data_sec_offset)?;
    out.set_item("msg_len", msg_len)?;
    out.set_item("edition", sub.edition)?;
    out.set_item("can_slice_bytes", can_slice_bytes)?;
    drop(owners);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (prefix_bytes, ranges, apply_alternative_row_scan=false, jump_info=None, max_gap_bytes=65536, max_chunk_bytes=8_388_608, sub_index=0))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python plan_prefix_byte_ranges keyword signature"
)]
fn plan_prefix_byte_ranges<'py>(
    py: Python<'py>,
    prefix_bytes: &Bound<'py, PyAny>,
    ranges: &Bound<'py, PyAny>,
    apply_alternative_row_scan: bool,
    jump_info: Option<&Bound<'py, PyAny>>,
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
    sub_index: usize,
) -> PyResult<Option<Bound<'py, PyList>>> {
    let mut owners = Vec::with_capacity(1);
    let send_prefix = extract_bytes_slice(prefix_bytes, &mut owners)?;
    let range_specs = extract_ranges(ranges)?;
    let parsed_ji = jump_info.map(extract_jump_info).transpose()?;
    // SAFETY: `send_prefix` is backed by a pinned read-only Python buffer alive on the caller frame.
    let prefix_slice = unsafe { send_prefix.as_slice() };
    let (sub, data_sec_offset, _) = scan_prefix_submessage(prefix_slice, sub_index)?;
    let grid = extract_submessage_grid(prefix_slice, &sub);
    let phys_ranges = logical_to_physical_ranges(&range_specs, &grid, apply_alternative_row_scan);
    let planned = if let Some(ref ji) = parsed_ji {
        let fixed = plan_submessage_byte_ranges(prefix_slice, &sub, &grid, &phys_ranges)
            .map_err(|e| decode_err_to_py(py, e))?;
        if fixed.is_some() {
            fixed
        } else {
            let bmp = if sub.edition == 1 {
                grib1_bitmap(
                    sub.sections[3].map(|s| s.slice(prefix_slice)),
                    sub.msg_offset,
                    sub.msg_len,
                    sub.sub_index,
                )
            } else {
                grib2_bitmap(
                    sub.sections[6].map(|s| s.slice(prefix_slice)),
                    sub.msg_offset,
                    sub.msg_len,
                    sub.sub_index,
                )
            }
            .map_err(|e| decode_err_to_py(py, e))?;
            Some(
                ji.plan_byte_ranges(
                    bmp.as_ref(),
                    grid.number_of_points,
                    &phys_ranges,
                    max_gap_bytes,
                    max_chunk_bytes,
                )
                .map_err(|e| decode_err_to_py(py, e))?,
            )
        }
    } else {
        plan_submessage_byte_ranges(prefix_slice, &sub, &grid, &phys_ranges)
            .map_err(|e| decode_err_to_py(py, e))?
    };
    let Some(byte_ranges) = planned else {
        drop(owners);
        return Ok(None);
    };

    let list = PyList::empty(py);
    for br in byte_ranges {
        let d = PyDict::new(py);
        d.set_item("section7_rel_offset", br.section7_rel_offset)?;
        d.set_item("byte_len", br.byte_len)?;
        d.set_item("start_point", br.start_point)?;
        d.set_item("point_count", br.point_count)?;
        d.set_item("data_sec_offset", data_sec_offset)?;
        d.set_item("msg_rel_offset", data_sec_offset + br.section7_rel_offset)?;
        list.append(d)?;
    }
    drop(owners);
    Ok(Some(list))
}

fn extract_byte_range_item(obj: &Bound<'_, PyAny>) -> PyResult<SubmessageByteRange> {
    if let Ok(d) = obj.cast::<PyDict>() {
        let section7_rel_offset: usize = d
            .get_item("section7_rel_offset")?
            .ok_or_else(|| PyValueError::new_err("slice meta missing 'section7_rel_offset'"))?
            .extract()?;
        let byte_len: usize = d
            .get_item("byte_len")?
            .ok_or_else(|| PyValueError::new_err("slice meta missing 'byte_len'"))?
            .extract()?;
        let start_point: usize = d
            .get_item("start_point")?
            .ok_or_else(|| PyValueError::new_err("slice meta missing 'start_point'"))?
            .extract()?;
        let point_count: usize = d
            .get_item("point_count")?
            .ok_or_else(|| PyValueError::new_err("slice meta missing 'point_count'"))?
            .extract()?;
        return Ok(SubmessageByteRange {
            section7_rel_offset,
            byte_len,
            start_point,
            point_count,
        });
    }
    let (section7_rel_offset, byte_len, start_point, point_count): (usize, usize, usize, usize) =
        obj.extract()?;
    Ok(SubmessageByteRange {
        section7_rel_offset,
        byte_len,
        start_point,
        point_count,
    })
}

#[pyfunction]
#[pyo3(signature = (prefix_bytes, slices, ranges, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false, jump_info=None, sub_index=0))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python decode_sliced_payload keyword signature"
)]
fn decode_sliced_payload<'py>(
    py: Python<'py>,
    prefix_bytes: &Bound<'py, PyAny>,
    slices: &Bound<'py, PyAny>,
    ranges: &Bound<'py, PyAny>,
    dtype: &str,
    missing_value: f64,
    apply_alternative_row_scan: bool,
    jump_info: Option<&Bound<'py, PyAny>>,
    sub_index: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let mut owners = Vec::new();
    let send_prefix = extract_bytes_slice(prefix_bytes, &mut owners)?;
    let range_specs = extract_ranges(ranges)?;
    let parsed_ji = jump_info.map(extract_jump_info).transpose()?;

    let mut owned_slices: Vec<(SubmessageByteRange, SendBytes)> = Vec::new();
    for item_res in slices.try_iter()? {
        let item = item_res?;
        let tup = item.cast::<PyTuple>().map_err(|_| {
            PyValueError::new_err("each slice entry must be a (range_info, payload_bytes) 2-tuple")
        })?;
        if tup.len() != 2 {
            return Err(PyValueError::new_err(
                "each slice entry must have 2 elements (range_info, payload_bytes)",
            ));
        }
        let br = extract_byte_range_item(&tup.get_item(0)?)?;
        let payload = extract_bytes_slice(&tup.get_item(1)?, &mut owners)?;
        owned_slices.push((br, payload));
    }

    // SAFETY: `send_prefix` is backed by a pinned read-only Python buffer alive on the caller frame.
    let prefix_slice = unsafe { send_prefix.as_slice() };
    let (sub, _, _) = scan_prefix_submessage(prefix_slice, sub_index)?;
    let grid = extract_submessage_grid(prefix_slice, &sub);
    let total_pts = range_specs
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.len))
        .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
    let opts = DecodeOptions {
        missing_value,
        apply_alternative_row_scan,
    };

    let c_dtype = parse_compact_dtype(dtype)?;
    if total_pts == 0 {
        drop(owners);
        return Ok(alloc_empty_array1(py, c_dtype));
    }

    let edition = sub.edition;
    let sec1_span = sub.sections[1];
    let sec3_span = sub.sections[3];
    let sec6_span = sub.sections[6];
    let data_span = if edition == 1 {
        sub.sections[4]
    } else {
        sub.sections[5]
    };
    let msg_offset = sub.msg_offset;
    let msg_len = sub.msg_len;
    let sub_index = sub.sub_index;
    let (arr, ()) = fill_array1_serial(
        py,
        total_pts,
        c_dtype,
        move |os| {
            // SAFETY: `send_prefix` is backed by a pinned read-only Python buffer alive across the detached closure.
            let p_bytes = unsafe { send_prefix.as_slice() };
            let sec1 = sec1_span.map(|s| s.slice(p_bytes));
            let data_hdr = data_span.map(|s| s.slice(p_bytes)).unwrap_or(&[]);
            let bmp = if edition == 1 {
                grib1_bitmap(
                    sec3_span.map(|s| s.slice(p_bytes)),
                    msg_offset,
                    msg_len,
                    sub_index,
                )?
            } else {
                grib2_bitmap(
                    sec6_span.map(|s| s.slice(p_bytes)),
                    msg_offset,
                    msg_len,
                    sub_index,
                )?
            };
            let slice_refs: Vec<(SubmessageByteRange, &[u8])> = owned_slices
                .iter()
                // SAFETY: `owned_slices` owners stay alive and read-only across the detached closure.
                .map(|(br, sb)| (*br, unsafe { sb.as_slice() }))
                .collect();
            if let Some(ref ji) = parsed_ji {
                let is_fixed = edition == 2
                    && data_hdr.len() >= 11
                    && matches!(u16::from_be_bytes([data_hdr[9], data_hdr[10]]), 0 | 4);
                if !is_fixed {
                    return ji.decode_sliced(
                        bmp.as_ref(),
                        &grid,
                        opts,
                        &slice_refs,
                        &range_specs,
                        os,
                    );
                }
            }
            decode_submessage_sliced_payload_with_bitmap(
                edition,
                if edition == 1 { sec1 } else { None },
                data_hdr,
                bmp,
                &grid,
                opts,
                &slice_refs,
                &range_specs,
                os,
            )
        },
        decode_err_to_py,
    )?;
    drop(owners);
    Ok(arr)
}

fn resolve_sub_index_from_jump_info(source: &PositionedFileSource, ji: &JumpInfo) -> Option<u32> {
    let mut head16 = [0u8; 16];
    if source.read_exact_at(ji.msg_offset, &mut head16).is_err() {
        return None;
    }
    if &head16[..4] != b"GRIB" || head16[7] != 2 {
        return Some(0);
    }
    let msg_len = u64::from_be_bytes(head16[8..16].try_into().ok()?);
    let msg_end = ji.msg_offset.checked_add(msg_len)?.checked_sub(4)?;
    let mut cursor = ji.msg_offset.checked_add(16)?;
    let mut cur_sub = 0u32;
    while cursor.saturating_add(5) <= msg_end {
        let mut sh = [0u8; 5];
        if source.read_exact_at(cursor, &mut sh).is_err() {
            break;
        }
        if &sh[..4] == b"7777" {
            break;
        }
        let sec_len = u32::from_be_bytes([sh[0], sh[1], sh[2], sh[3]]) as u64;
        let sec_num = sh[4];
        if sec_len < 5 || cursor.saturating_add(sec_len) > msg_end {
            break;
        }
        if sec_num == 7 {
            if (cursor + 5).saturating_sub(ji.msg_offset) == ji.sec7_payload_offset
                && sec_len.saturating_sub(5) == ji.sec7_payload_len
            {
                return Some(cur_sub);
            }
            cur_sub = cur_sub.saturating_add(1);
        }
        cursor = cursor.saturating_add(sec_len);
    }
    None
}

#[pyfunction]
#[pyo3(signature = (path, ranges, msg_index=0, msg_offset=None, sub_index=0, dtype="float64", missing_value=f64::NAN, apply_alternative_row_scan=false, jump_info=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python jump_decode_file keyword signature"
)]
fn jump_decode_file<'py>(
    py: Python<'py>,
    path: PathBuf,
    ranges: &Bound<'py, PyAny>,
    msg_index: usize,
    msg_offset: Option<u64>,
    sub_index: u32,
    dtype: &str,
    missing_value: f64,
    apply_alternative_row_scan: bool,
    jump_info: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, PyJumpStats)> {
    let range_specs = extract_ranges(ranges)?;
    let parsed_ji = jump_info.map(extract_jump_info).transpose()?;
    let total_pts = range_specs
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.len))
        .ok_or_else(|| PyValueError::new_err("total requested point count overflow"))?;
    let opts = DecodeOptions {
        missing_value,
        apply_alternative_row_scan,
    };

    let source =
        PositionedFileSource::open(&path).map_err(|e| PyIOError::new_err(e.to_string()))?;
    let (resolved_offset, resolved_sub_index) = if let Some(off) = msg_offset {
        (off, sub_index)
    } else if let Some(ji) = parsed_ji
        .as_ref()
        .filter(|ji| msg_index == 0 || ji.msg_index == msg_index)
    {
        let resolved_sub = if sub_index != 0 {
            sub_index
        } else {
            resolve_sub_index_from_jump_info(&source, ji).unwrap_or(0)
        };
        (ji.msg_offset, resolved_sub)
    } else if msg_index == 0 && {
        let mut magic = [0u8; 4];
        source.len() >= 4 && source.read_exact_at(0, &mut magic).is_ok() && &magic == b"GRIB"
    } {
        (0u64, sub_index)
    } else {
        let subs = scan_headers_from_source(&source, false)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        let sub = subs.get(msg_index).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "submessage index {msg_index} out of range (len={})",
                subs.len()
            ))
        })?;
        (
            sub.msg_offset as u64,
            if msg_index == 0 && sub_index != 0 {
                sub_index
            } else {
                sub.sub_index
            },
        )
    };

    let c_dtype = parse_compact_dtype(dtype)?;
    if total_pts == 0 {
        return Ok((
            alloc_empty_array1(py, c_dtype),
            empty_jump_stats(source.len()),
        ));
    }
    let (arr, stats) = fill_array1_serial(
        py,
        total_pts,
        c_dtype,
        move |os| {
            jump_decode_from_source(
                &source,
                resolved_offset,
                resolved_sub_index,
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

#[pyfunction]
#[pyo3(name = "parse_remote_index", signature = (text, total_file_bytes=None))]
fn parse_remote_index_py<'py>(
    py: Python<'py>,
    text: &str,
    total_file_bytes: Option<u64>,
) -> PyResult<Bound<'py, PyList>> {
    let entries = parse_remote_index(text, total_file_bytes)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let list = PyList::empty(py);
    for e in entries {
        let d = PyDict::new(py);
        d.set_item("msg_index", e.msg_index)?;
        d.set_item("offset", e.offset)?;
        d.set_item("length", e.length)?;
        d.set_item("short_name", e.short_name.as_deref())?;
        d.set_item("param_id", e.param_id)?;
        d.set_item("type_of_level", e.type_of_level.as_deref())?;
        d.set_item("level", e.level)?;
        d.set_item("date", e.date.as_deref())?;
        d.set_item("time", e.time.as_deref())?;
        d.set_item("step", e.step.as_deref())?;
        d.set_item("number", e.number)?;
        let attrs = PyDict::new(py);
        for (k, v) in e.attrs {
            attrs.set_item(k, v)?;
        }
        d.set_item("attrs", attrs)?;
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(name = "coalesce_byte_ranges", signature = (spans, max_gap_bytes=65536, max_chunk_bytes=8_388_608))]
fn coalesce_byte_ranges_py<'py>(
    py: Python<'py>,
    spans: &Bound<'py, PyAny>,
    max_gap_bytes: u64,
    max_chunk_bytes: u64,
) -> PyResult<Bound<'py, PyList>> {
    let mut rust_spans = Vec::new();
    for (idx, item_res) in spans.try_iter()?.enumerate() {
        let item = item_res?;
        if let Ok(d) = item.cast::<PyDict>() {
            let id: usize = match d.get_item("id")? {
                Some(v) => v.extract()?,
                None => idx,
            };
            let offset: u64 = d
                .get_item("offset")?
                .ok_or_else(|| PyValueError::new_err("span dict missing 'offset'"))?
                .extract()?;
            let length: u64 = d
                .get_item("length")?
                .ok_or_else(|| PyValueError::new_err("span dict missing 'length'"))?
                .extract()?;
            rust_spans.push(ByteSpan { id, offset, length });
        } else if let Ok((id, offset, length)) = item.extract::<(usize, u64, u64)>() {
            rust_spans.push(ByteSpan { id, offset, length });
        } else if let Ok((offset, length)) = item.extract::<(u64, u64)>() {
            rust_spans.push(ByteSpan {
                id: idx,
                offset,
                length,
            });
        } else {
            return Err(PyValueError::new_err(
                "each span must be (id, offset, length), (offset, length), or dict",
            ));
        }
    }

    let coalesced = try_coalesce_byte_ranges(&rust_spans, max_gap_bytes, max_chunk_bytes)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let list = PyList::empty(py);
    for c in coalesced {
        let d = PyDict::new(py);
        d.set_item("start", c.start)?;
        d.set_item("end_inclusive", c.end_inclusive)?;
        d.set_item("byte_len", c.byte_len())?;
        d.set_item("range_header", c.http_range_header())?;
        let items = PyList::empty(py);
        for it in c.items {
            let id_dict = PyDict::new(py);
            id_dict.set_item("id", it.id)?;
            id_dict.set_item("rel_offset", it.rel_offset)?;
            id_dict.set_item("length", it.length)?;
            items.append(id_dict)?;
        }
        d.set_item("items", items)?;
        list.append(d)?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(name = "build_virtual_references_json", signature = (entries, specs=None, default_url=None, jump_info=None))]
fn build_virtual_references_json_py(
    entries: &Bound<'_, PyAny>,
    specs: Option<&Bound<'_, PyAny>>,
    default_url: Option<String>,
    jump_info: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    let mut rust_entries = Vec::new();
    for (idx, item_res) in entries.try_iter()?.enumerate() {
        let item = item_res?;
        if let Ok(d) = item.cast::<PyDict>() {
            let offset: u64 = d
                .get_item("offset")?
                .ok_or_else(|| PyValueError::new_err("virtual ref entry missing 'offset'"))?
                .extract()?;
            let length_obj = d
                .get_item("length")?
                .ok_or_else(|| PyValueError::new_err("virtual ref entry missing 'length'"))?;
            if length_obj.is_none() {
                return Err(PyValueError::new_err(format!(
                    "remote index entry {idx} has length=None; provide total_file_bytes"
                )));
            }
            let length: u64 = length_obj.extract()?;
            let url: String = match d.get_item("url")? {
                Some(v) if !v.is_none() => {
                    let s: String = v.extract()?;
                    if s.is_empty() {
                        default_url.clone().unwrap_or_default()
                    } else {
                        s
                    }
                }
                _ => default_url.clone().unwrap_or_default(),
            };
            if let Some(ck_obj) = d.get_item("chunk_key")? {
                let var_name: String = d
                    .get_item("var_name")?
                    .filter(|v| !v.is_none())
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_default();
                let chunk_key: String = ck_obj.extract()?;
                rust_entries.push(VirtualChunkRef {
                    var_name,
                    chunk_key,
                    url,
                    offset,
                    length,
                });
            } else {
                let var_name: String = d
                    .get_item("short_name")?
                    .filter(|v| !v.is_none())
                    .or(d.get_item("shortName")?.filter(|v| !v.is_none()))
                    .map(|v| v.str()?.extract())
                    .transpose()?
                    .unwrap_or_else(|| "var".to_string());
                let msg_idx: usize = d
                    .get_item("msg_index")?
                    .filter(|v| !v.is_none())
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or(idx);
                rust_entries.push(VirtualChunkRef {
                    var_name,
                    chunk_key: format!("{msg_idx}.0.0"),
                    url,
                    offset,
                    length,
                });
            }
        } else {
            let (var_name, chunk_key, url, offset, length): (String, String, String, u64, u64) =
                item.extract()?;
            rust_entries.push(VirtualChunkRef {
                var_name,
                chunk_key,
                url,
                offset,
                length,
            });
        }
    }

    let mut rust_specs = Vec::new();
    if let Some(specs_obj) = specs {
        for item_res in specs_obj.try_iter()? {
            let item = item_res?;
            let d = item
                .cast::<PyDict>()
                .map_err(|_| PyValueError::new_err("each VirtualVarSpec must be a dict"))?;
            let name: String = d
                .get_item("name")?
                .ok_or_else(|| PyValueError::new_err("spec missing 'name'"))?
                .extract()?;
            let shape: Vec<usize> = d
                .get_item("shape")?
                .ok_or_else(|| PyValueError::new_err("spec missing 'shape'"))?
                .extract()?;
            let chunks: Vec<usize> = d
                .get_item("chunks")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| shape.clone());
            let dtype: String = d
                .get_item("dtype")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or_else(|| "<f4".to_string());
            let dims: Vec<String> = d
                .get_item("dims")?
                .ok_or_else(|| PyValueError::new_err("spec missing 'dims'"))?
                .extract()?;
            let mut attrs = Vec::new();
            if let Some(attrs_obj) = d.get_item("attrs")? {
                if let Ok(ad) = attrs_obj.cast::<PyDict>() {
                    for (k, v) in ad.iter() {
                        let ks: String = k.extract()?;
                        let vs: String = v.str()?.extract()?;
                        attrs.push((ks, vs));
                    }
                } else {
                    for pair_res in attrs_obj.try_iter()? {
                        let (ks, vs): (String, String) = pair_res?.extract()?;
                        attrs.push((ks, vs));
                    }
                }
            }
            let codec_id: Option<String> = d
                .get_item("codec_id")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            rust_specs.push(VirtualVarSpec {
                name,
                shape,
                chunks,
                dtype,
                dims,
                attrs,
                codec_id,
            });
        }
    }

    let mut jump_pairs: Vec<(String, String)> = Vec::new();
    if let Some(ji_obj) = jump_info {
        if let Ok(d) = ji_obj.cast::<PyDict>() {
            for (k, v) in d.iter() {
                let key_str: String = k.str()?.extract()?;
                let ji = extract_jump_info(&v)?;
                jump_pairs.push((key_str, ji.to_json()));
            }
        } else {
            for (i, item_res) in ji_obj.try_iter()?.enumerate() {
                let item = item_res?;
                let ji = extract_jump_info(&item)?;
                let key = rust_entries
                    .get(ji.msg_index)
                    .or_else(|| rust_entries.get(i))
                    .map(|e| e.full_key().into_owned())
                    .unwrap_or_else(|| format!("msg_{}", ji.msg_index));
                jump_pairs.push((key, ji.to_json()));
            }
        }
    }

    if rust_specs.is_empty() && jump_pairs.is_empty() {
        Ok(build_virtual_references_json(&rust_entries))
    } else if jump_pairs.is_empty() {
        Ok(build_virtual_dataset_references_json(
            &rust_specs,
            &rust_entries,
        ))
    } else {
        Ok(build_virtual_dataset_references_json_with_jump_info(
            &rust_specs,
            &rust_entries,
            &jump_pairs,
        ))
    }
}

#[pyfunction]
#[pyo3(signature = (paths, skip_corrupted=false, strict_meta=false, definitions_path=None))]
fn scan_files_parallel<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    skip_corrupted: bool,
    strict_meta: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let results = detach_scoped(py, move || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        scan_files_metadata_parallel_with_options(&paths, reg, false, strict_meta, skip_corrupted)
    });

    let out = PyList::empty(py);
    for res in results {
        let (path, metas) = res.map_err(|e| PyIOError::new_err(e.to_string()))?;
        if strict_meta && metas.is_empty() {
            return Err(PyValueError::new_err(format!(
                "no valid GRIB messages found in '{}'",
                path.display()
            )));
        }
        let meta_list = PyList::empty(py);
        let mut cache = PyMetaCache::new();
        for m in &metas {
            meta_list.append(submessage_meta_to_pydict(py, m, Some(&mut cache))?)?;
        }
        let pair = PyTuple::new(
            py,
            [
                PyString::new(py, &path.to_string_lossy()).into_any(),
                meta_list.into_any(),
            ],
        )?;
        out.append(pair)?;
    }
    Ok(out)
}

fn filter_err_to_py(py: Python<'_>, err: FilterError) -> PyErr {
    match err {
        FilterError::Io { .. } => PyIOError::new_err(err.to_string()),
        FilterError::Unsupported { .. } => PyNotImplementedError::new_err(err.to_string()),
        FilterError::Decode(d) => decode_err_to_py(py, d),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn py_to_filter_value(obj: &Bound<'_, PyAny>) -> PyResult<FilterValue> {
    if obj.is_instance_of::<PyBool>() {
        return Ok(FilterValue::Bool(obj.extract::<bool>()?));
    }
    if let Ok(v) = obj.extract::<i64>() {
        return Ok(FilterValue::Int(v));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(FilterValue::Float(v));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(FilterValue::Str(s));
    }
    Err(PyValueError::new_err(format!(
        "unsupported filter value type: {}",
        obj.get_type().name()?
    )))
}

fn format_filter_literal_expr(val: &FilterValue) -> String {
    match val {
        FilterValue::Int(i) => i.to_string(),
        FilterValue::Float(f) => format!("{f}"),
        FilterValue::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        FilterValue::Str(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
    }
}

fn parse_cmp_op(op: &str) -> PyResult<CmpOp> {
    match op.trim() {
        "==" | "=" | "eq" => Ok(CmpOp::Eq),
        "!=" | "<>" | "ne" => Ok(CmpOp::Ne),
        "<" | "lt" => Ok(CmpOp::Lt),
        "<=" | "le" => Ok(CmpOp::Le),
        ">" | "gt" => Ok(CmpOp::Gt),
        ">=" | "ge" => Ok(CmpOp::Ge),
        other => Err(PyValueError::new_err(format!(
            "unsupported comparison operator '{other}'"
        ))),
    }
}

fn extract_where_clauses(where_obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<WhereClause>> {
    let Some(obj) = where_obj else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(expr_str) = obj.extract::<String>() {
        return Ok(vec![WhereClause::expr(expr_str)]);
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k_obj, v_obj) in d.iter() {
            let key: String = k_obj.extract()?;
            if (v_obj.is_instance_of::<PyList>() || v_obj.is_instance_of::<PyTuple>())
                && !v_obj.is_instance_of::<PyString>()
            {
                let mut parts = Vec::new();
                for item_res in v_obj.try_iter()? {
                    let fv = py_to_filter_value(&item_res?)?;
                    parts.push(format!("{key} == {}", format_filter_literal_expr(&fv)));
                }
                if parts.is_empty() {
                    out.push(WhereClause::expr("false"));
                } else {
                    out.push(WhereClause::expr(format!("({})", parts.join(" || "))));
                }
            } else {
                out.push(WhereClause::eq(key, py_to_filter_value(&v_obj)?));
            }
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for item_res in obj.try_iter()? {
        let item = item_res?;
        if let Ok(s) = item.extract::<String>() {
            out.push(WhereClause::expr(s));
        } else if let Ok(tup) = item.cast::<PyTuple>() {
            if tup.len() != 3 {
                return Err(PyValueError::new_err(
                    "where tuple must have 3 elements (key, op, value)",
                ));
            }
            let key: String = tup.get_item(0)?.extract()?;
            let op_str: String = tup.get_item(1)?.extract()?;
            let val = py_to_filter_value(&tup.get_item(2)?)?;
            out.push(WhereClause::Cmp {
                key,
                op: parse_cmp_op(&op_str)?,
                value: val,
            });
        } else {
            return Err(PyValueError::new_err(
                "where_clauses entries must be expression strings, (key, op, value) tuples, or dict",
            ));
        }
    }
    Ok(out)
}

fn extract_set_keys(set_obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<(String, FilterValue)>> {
    let Some(obj) = set_obj else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k_obj, v_obj) in d.iter() {
            let key: String = k_obj.extract()?;
            let val = py_to_filter_value(&v_obj)?;
            out.push((key, val));
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item_res in obj.try_iter()? {
        let item = item_res?;
        if let Ok(s) = item.extract::<String>() {
            let (k, v) = s.split_once('=').ok_or_else(|| {
                PyValueError::new_err(format!("set_keys string must be 'key=value', got '{s}'"))
            })?;
            let k = k.trim().to_string();
            let v_str = v.trim();
            let fv = if let Ok(i) = v_str.parse::<i64>() {
                FilterValue::Int(i)
            } else if let Ok(f) = v_str.parse::<f64>() {
                FilterValue::Float(f)
            } else {
                FilterValue::Str(v_str.trim_matches(|c| c == '"' || c == '\'').to_string())
            };
            out.push((k, fv));
        } else {
            let (k, v_obj): (String, Bound<'_, PyAny>) = item.extract()?;
            out.push((k, py_to_filter_value(&v_obj)?));
        }
    }
    Ok(out)
}

fn extract_input_paths(inputs: &Bound<'_, PyAny>) -> PyResult<Vec<PathBuf>> {
    if let Ok(s) = inputs.extract::<PathBuf>() {
        return Ok(vec![s]);
    }
    let mut out = Vec::new();
    for item_res in inputs.try_iter()? {
        out.push(item_res?.extract::<PathBuf>()?);
    }
    if out.is_empty() {
        return Err(PyValueError::new_err(
            "at least one input GRIB path is required",
        ));
    }
    Ok(out)
}

fn filter_report_to_pydict<'py>(
    py: Python<'py>,
    rep: FilterReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_messages", rep.total_messages)?;
    d.set_item("matched_messages", rep.matched_messages)?;
    d.set_item("written_messages", rep.written_messages)?;
    d.set_item("skipped_messages", rep.skipped_messages)?;
    d.set_item("bytes_written", rep.bytes_written)?;
    let out_files: Vec<String> = rep
        .output_files
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    d.set_item("output_files", out_files)?;
    d.set_item("printed", rep.printed)?;
    d.set_item("used_passthrough", rep.used_passthrough)?;
    d.set_item("used_switch_fast_path", rep.used_switch_fast_path)?;
    Ok(d)
}

fn validate_edition_filter(
    edition: Option<u8>,
    where_clauses: &mut Vec<WhereClause>,
) -> PyResult<()> {
    if let Some(ed) = edition {
        if !matches!(ed, 1 | 2) {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {ed}, expected 1 or 2"
            )));
        }
        where_clauses.push(WhereClause::eq("edition", i64::from(ed)));
    }
    Ok(())
}

#[pyfunction]
#[pyo3(
    name = "filter_grib_files",
    signature = (
    inputs,
    rule_text=None,
    rule_path=None,
    where_clauses=None,
    set_keys=None,
    output_template=None,
    packing=None,
    bits_per_value=None,
    decimal_scale_factor=None,
    edition=None,
    append=false,
    atomic=true,
    workers=None,
    definitions_path=None,
    compression="auto",
    compression_level=None,
    progress=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python filter_grib_files keyword signature"
)]
fn filter_grib_files_py<'py>(
    py: Python<'py>,
    inputs: &Bound<'py, PyAny>,
    rule_text: Option<String>,
    rule_path: Option<PathBuf>,
    where_clauses: Option<&Bound<'py, PyAny>>,
    set_keys: Option<&Bound<'py, PyAny>>,
    output_template: Option<String>,
    packing: Option<String>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    edition: Option<u8>,
    append: bool,
    atomic: bool,
    workers: Option<usize>,
    definitions_path: Option<Vec<String>>,
    compression: Option<&str>,
    compression_level: Option<i32>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if rule_text.is_some() && rule_path.is_some() {
        return Err(PyValueError::new_err(
            "specify either rule_text or rule_path, not both",
        ));
    }
    let progress_arg = parse_progress_arg(progress)?;
    let is_child_worker = detect_py_child_worker(py);
    let target_name = output_template
        .as_deref()
        .map(Path::new)
        .and_then(path_target_name);
    let input_paths = extract_input_paths(inputs)?;
    let rules_src = match (rule_text, rule_path) {
        (Some(txt), None) => Some(txt),
        (None, Some(path)) => Some(fs::read_to_string(&path).map_err(|e| {
            PyIOError::new_err(format!(
                "failed to read rule file '{}': {e}",
                path.display()
            ))
        })?),
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!(),
    };
    let mut wheres = extract_where_clauses(where_clauses)?;
    validate_edition_filter(edition, &mut wheres)?;
    let sets = extract_set_keys(set_keys)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;

    let config = FilterConfig {
        where_clauses: wheres,
        set_keys: sets,
        output_template,
        packing,
        bits_per_value,
        decimal_scale_factor,
        atomic,
        workers,
        append,
        compression: compression.map(str::to_owned),
        compression_level,
    };

    let mut cb_py_err: Option<PyErr> = None;
    let report = detach_scoped(py, || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        let mut cb_fn = |p: WriteProgress| -> Result<(), FilterError> {
            match &progress_arg {
                PyProgressArg::Callback(cb) => call_py_progress_detached(cb, p, &mut cb_py_err)
                    .map_err(|msg| FilterError::InvalidConfig { msg }),
                _ => Ok(()),
            }
        };
        let target = match &progress_arg {
            PyProgressArg::None => None,
            PyProgressArg::Mode(mode) => Some(ProgressTarget::Stderr {
                label: "WRITE",
                mode: *mode,
                is_child_worker,
                target_name: target_name.clone(),
            }),
            PyProgressArg::Callback(_) => Some(ProgressTarget::Callback(&mut cb_fn)),
        };
        filter_grib_files_with_progress(&input_paths, rules_src.as_deref(), &config, reg, target)
    });
    if let Some(py_err) = cb_py_err {
        return Err(py_err);
    }
    let report = report.map_err(|e| filter_err_to_py(py, e))?;

    filter_report_to_pydict(py, report)
}

#[pyfunction]
#[pyo3(
    name = "repack_grib_file",
    signature = (
    input_path,
    output_path,
    packing=None,
    bits_per_value=None,
    decimal_scale_factor=None,
    edition=None,
    set_keys=None,
    atomic=true,
    workers=None,
    definitions_path=None,
    compression="auto",
    compression_level=None,
    progress=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python repack_grib_file keyword signature"
)]
fn repack_grib_file_py<'py>(
    py: Python<'py>,
    input_path: PathBuf,
    output_path: PathBuf,
    packing: Option<String>,
    bits_per_value: Option<u8>,
    decimal_scale_factor: Option<i16>,
    edition: Option<u8>,
    set_keys: Option<&Bound<'py, PyAny>>,
    atomic: bool,
    workers: Option<usize>,
    definitions_path: Option<Vec<String>>,
    compression: Option<&str>,
    compression_level: Option<i32>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Some(ed) = edition {
        if !matches!(ed, 1 | 2) {
            return Err(PyValueError::new_err(format!(
                "unsupported GRIB edition {ed}, expected 1 or 2"
            )));
        }
    }
    let progress_arg = parse_progress_arg(progress)?;
    let is_child_worker = detect_py_child_worker(py);
    let target_name = path_target_name(&output_path);
    let sets = extract_set_keys(set_keys)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let compression_owned = compression.map(str::to_owned);

    let mut cb_py_err: Option<PyErr> = None;
    let report = detach_scoped(py, || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        if let Some(ed) = edition {
            let insp = inspect_grib_headers(&input_path, &InspectOptions::default(), reg)?;
            if let Some(mismatch) = insp.records.iter().find(|r| r.edition != ed) {
                return Err(FilterError::Unsupported {
                    msg: format!(
                        "repack_grib_file cannot convert edition {} message to edition {} (use gribx.to_grib)",
                        mismatch.edition, ed
                    ),
                });
            }
        }
        let mut cb_fn = |p: WriteProgress| -> Result<(), FilterError> {
            match &progress_arg {
                PyProgressArg::Callback(cb) => call_py_progress_detached(cb, p, &mut cb_py_err)
                    .map_err(|msg| FilterError::InvalidConfig { msg }),
                _ => Ok(()),
            }
        };
        let target = match &progress_arg {
            PyProgressArg::None => None,
            PyProgressArg::Mode(mode) => Some(ProgressTarget::Stderr {
                label: "WRITE",
                mode: *mode,
                is_child_worker,
                target_name: target_name.clone(),
            }),
            PyProgressArg::Callback(_) => Some(ProgressTarget::Callback(&mut cb_fn)),
        };
        let cfg = RepackConfig {
            packing: packing.unwrap_or_else(|| "grid_ccsds".to_string()),
            bits_per_value,
            decimal_scale_factor,
            atomic,
            workers,
            wavefront_bytes: 0,
            compression: compression_owned,
            compression_level,
        };
        if sets.is_empty() {
            repack_grib_files_with_progress(
                std::slice::from_ref(&input_path),
                &output_path,
                &cfg,
                reg,
                target,
            )
        } else {
            gribx_core::filter::repack_grib_files_with_sets_and_progress(
                std::slice::from_ref(&input_path),
                &output_path,
                &cfg,
                &sets,
                reg,
                target,
            )
        }
    });
    if let Some(py_err) = cb_py_err {
        return Err(py_err);
    }
    let report = report.map_err(|e| filter_err_to_py(py, e))?;

    filter_report_to_pydict(py, report)
}

#[pyfunction]
#[pyo3(
    name = "compare_grib_files",
    signature = (
    path_a,
    path_b,
    atol=0.0,
    rtol=0.0,
    header_only=false,
    limit=None,
    check_metadata=true,
    check_packing=false,
    workers=None,
    prefer_local=false,
    definitions_path=None,
    progress=None
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python compare_grib_files keyword signature"
)]
fn compare_grib_files_py<'py>(
    py: Python<'py>,
    path_a: PathBuf,
    path_b: PathBuf,
    atol: f64,
    rtol: f64,
    header_only: bool,
    limit: Option<usize>,
    check_metadata: bool,
    check_packing: bool,
    workers: Option<usize>,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let progress_arg = parse_progress_arg(progress)?;
    let target_name = path_target_name(&path_a);
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let cfg = CompareConfig {
        atol,
        rtol,
        check_metadata,
        check_values: !header_only,
        check_packing,
        max_diff_messages: limit.unwrap_or(100),
        workers,
        prefer_local_concepts: prefer_local,
    };

    let rep = run_detached_with_progress(py, &progress_arg, "CMP", target_name, move |target| {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        compare_grib_files_with_progress(&path_a, &path_b, &cfg, reg, target)
    })?;

    let d = PyDict::new(py);
    d.set_item("is_equal", rep.is_equal)?;
    d.set_item("left_count", rep.left_count)?;
    d.set_item("right_count", rep.right_count)?;
    d.set_item("compared_count", rep.compared_count)?;
    d.set_item("matched_count", rep.matched_count)?;
    d.set_item("differing_count", rep.differing_count)?;
    d.set_item("global_max_abs", rep.global_max_abs)?;
    d.set_item("global_max_rel", rep.global_max_rel)?;
    d.set_item("global_rmse", rep.global_rmse)?;
    d.set_item("nan_mask_mismatches", rep.nan_mask_mismatches)?;

    let diffs = PyList::empty(py);
    for dm in rep.differing_messages {
        let item = PyDict::new(py);
        item.set_item("msg_index", dm.msg_index)?;
        item.set_item("shortName", dm.short_name)?;
        item.set_item("level", dm.level)?;
        item.set_item("dataDate", dm.data_date)?;
        item.set_item("dataTime", dm.data_time)?;
        item.set_item("metadata_diffs", dm.metadata_diffs)?;
        item.set_item("nan_mask_mismatches", dm.nan_mask_mismatches)?;
        item.set_item("value_mismatches", dm.value_mismatches)?;
        item.set_item("max_abs", dm.max_abs)?;
        item.set_item("max_rel", dm.max_rel)?;
        item.set_item("rmse", dm.rmse)?;
        diffs.append(item)?;
    }
    d.set_item("differing_messages", diffs)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(
    name = "inspect_grib_headers",
    signature = (path, where_clauses=None, limit=None, include_keys=None, skip_corrupted=false, prefer_local=false, definitions_path=None)
)]
fn inspect_grib_headers_py<'py>(
    py: Python<'py>,
    path: PathBuf,
    where_clauses: Option<&Bound<'py, PyAny>>,
    limit: Option<usize>,
    include_keys: Option<Vec<String>>,
    skip_corrupted: bool,
    prefer_local: bool,
    definitions_path: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyList>> {
    let wheres = extract_where_clauses(where_clauses)?;
    let overlay_reg = load_registry_with_opt_overlay(definitions_path)?;
    let opts = InspectOptions {
        where_clauses: wheres,
        limit,
        prefer_local_concepts: prefer_local,
        skip_corrupted,
    };

    let rep = detach_serial(py, move || {
        let reg = overlay_reg.as_ref().unwrap_or_else(|| Registry::global());
        inspect_grib_headers(&path, &opts, reg)
    })
    .map_err(|e| filter_err_to_py(py, e))?;

    let include_set: Option<std::collections::HashSet<String>> =
        include_keys.map(|ks| ks.into_iter().collect());
    let out = PyList::empty(py);
    for rec in rep.records {
        let d = PyDict::new(py);
        macro_rules! insert_key {
            ($k:expr, $v:expr) => {
                if include_set.as_ref().is_none_or(|s| s.contains($k)) {
                    d.set_item($k, $v)?;
                }
            };
        }
        insert_key!("msg_index", rec.msg_index);
        insert_key!("subIndex", rec.sub_index);
        insert_key!("msgOffset", rec.msg_offset);
        insert_key!("msgLen", rec.msg_len);
        insert_key!("edition", rec.edition);
        insert_key!("centre", rec.centre);
        insert_key!("dataDate", rec.data_date);
        insert_key!("dataTime", rec.data_time);
        insert_key!("validityDate", rec.validity_date);
        insert_key!("validityTime", rec.validity_time);
        insert_key!("paramId", rec.param_id);
        insert_key!("shortName", rec.short_name);
        insert_key!("name", rec.name);
        insert_key!("units", rec.units);
        insert_key!("typeOfLevel", rec.type_of_level);
        insert_key!("level", rec.level);
        insert_key!("stepType", rec.step_type);
        insert_key!("step", rec.step);
        insert_key!("startStep", rec.start_step);
        insert_key!("endStep", rec.end_step);
        insert_key!("dataType", rec.data_type);
        insert_key!("gridType", rec.grid_type);
        insert_key!("packingType", rec.packing_type);
        insert_key!("bitsPerValue", rec.bits_per_value);
        insert_key!("numberOfPoints", rec.number_of_points);
        insert_key!("Ni", rec.ni);
        insert_key!("Nj", rec.nj);
        insert_key!("number", rec.number);
        out.append(d)?;
    }
    Ok(out)
}

fn validate_report_to_pydict<'py>(
    py: Python<'py>,
    rep: ValidateFileReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("valid", rep.valid)?;
    d.set_item("file", rep.file)?;
    d.set_item("message_count", rep.message_count)?;
    let issues = PyList::empty(py);
    for iss in rep.issues {
        let item = PyDict::new(py);
        item.set_item("message_index", iss.message_index)?;
        item.set_item("offset", iss.offset)?;
        item.set_item("section", iss.section)?;
        item.set_item("code", iss.code)?;
        item.set_item("detail", iss.detail)?;
        issues.append(item)?;
    }
    d.set_item("issues", issues)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(
    name = "validate_grib_files",
    signature = (inputs, strict=false, workers=None, progress=None)
)]
fn validate_grib_files_py<'py>(
    py: Python<'py>,
    inputs: &Bound<'py, PyAny>,
    strict: bool,
    workers: Option<usize>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let progress_arg = parse_progress_arg(progress)?;
    let paths = extract_input_paths(inputs)?;
    let target_name = if paths.len() == 1 {
        paths.first().and_then(|p| path_target_name(p))
    } else {
        None
    };
    let reports =
        run_detached_with_progress(py, &progress_arg, "CHECK", target_name, move |target| {
            validate_grib_files_with_progress(&paths, strict, workers, target)
        })?;
    let out = PyList::empty(py);
    for rep in reports {
        out.append(validate_report_to_pydict(py, rep)?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(
    name = "validate_grib_bytes",
    signature = (data, label="<bytes>", strict=false)
)]
fn validate_grib_bytes_py<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    label: &str,
    strict: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let shared = py_any_to_shared_bytes(py, data)?;
    let label_owned = label.to_string();
    let rep = detach_serial(py, move || {
        validate_grib_bytes(shared.as_slice(), &label_owned, strict)
    });
    validate_report_to_pydict(py, rep)
}

impl GribIndex {
    fn validate_msg_point_bounds(
        &self,
        msg_indices: &[usize],
        max_pt: Option<usize>,
    ) -> PyResult<()> {
        for &idx in msg_indices {
            if idx >= self.metas.len() {
                return Err(PyIndexError::new_err(format!(
                    "submessage index {idx} out of range (len={})",
                    self.metas.len()
                )));
            }
            if let Some(m) = max_pt {
                let fi = self.resolve_file_idx(idx);
                let n_points = gribx_core::decode::decoded_value_count(
                    self.file.submessage_bytes(fi),
                    &self.file.submessages()[fi],
                    &self.metas[idx].grid,
                );
                if m >= n_points {
                    return Err(PyIndexError::new_err(format!(
                        "flat point index {m} out of range for numberOfPoints={n_points} at submessage {idx}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn parse_metadata_keys(metadata_keys: Option<Vec<String>>) -> PyResult<Vec<MetaColumnKind>> {
    match metadata_keys {
        Some(keys) => keys
            .iter()
            .map(|k| MetaColumnKind::parse(k))
            .collect::<PyResult<Vec<_>>>(),
        None => Ok(MetaColumnKind::default_columns()),
    }
}

struct PyCallbackRangeSource {
    total_len: Option<u64>,
    read_range_cb: Py<PyAny>,
    py_err: std::sync::Mutex<Option<PyErr>>,
}

impl PyCallbackRangeSource {
    fn new(total_len: Option<u64>, read_range_cb: Py<PyAny>) -> Self {
        Self {
            total_len,
            read_range_cb,
            py_err: std::sync::Mutex::new(None),
        }
    }

    fn finish_header<T>(&self, res: Result<T, gribx_core::HeaderError>) -> PyResult<T> {
        match res {
            Ok(v) => Ok(v),
            Err(e) => {
                if let Some(py_err) = self.py_err.lock().ok().and_then(|mut g| g.take()) {
                    return Err(py_err);
                }
                Err(PyValueError::new_err(e.to_string()))
            }
        }
    }

    fn record_err(&self, err: PyErr) -> DecodeError {
        let msg = err.to_string();
        if let Ok(mut g) = self.py_err.lock() {
            if g.is_none() {
                *g = Some(err);
            }
        }
        DecodeError::Io {
            offset: 0,
            source: std::io::Error::other(msg),
        }
    }
}

impl ByteRangeSource for PyCallbackRangeSource {
    fn total_len(&self) -> Option<u64> {
        self.total_len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), DecodeError> {
        if buf.is_empty() {
            return Ok(());
        }
        Python::attach(|py| {
            let res = match self.read_range_cb.bind(py).call1((offset, buf.len())) {
                Ok(v) => v,
                Err(e) => return Err(self.record_err(e)),
            };
            if let Ok(b) = res.cast::<PyBytes>() {
                let slice = b.as_bytes();
                if slice.len() < buf.len() {
                    return Err(DecodeError::Truncated {
                        offset: slice.len(),
                        msg: "remote read_range callback returned fewer bytes than requested",
                    });
                }
                buf.copy_from_slice(&slice[..buf.len()]);
                return Ok(());
            }
            let py_buf = match PyBuffer::<u8>::get(&res) {
                Ok(b) => b,
                Err(e) => return Err(self.record_err(e)),
            };
            let copied = match py_buf.to_vec(py) {
                Ok(v) => v,
                Err(e) => return Err(self.record_err(e)),
            };
            if copied.len() < buf.len() {
                return Err(DecodeError::Truncated {
                    offset: copied.len(),
                    msg: "remote read_range callback returned fewer bytes than requested",
                });
            }
            buf.copy_from_slice(&copied[..buf.len()]);
            Ok(())
        })
    }
}

fn zip_entry_to_pydict<'py>(
    py: Python<'py>,
    e: &ZipCentralDirEntry,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &e.name)?;
    d.set_item("method", e.method)?;
    d.set_item("flags", e.flags)?;
    d.set_item("crc32", e.crc32)?;
    d.set_item("compressed_size", e.compressed_size)?;
    d.set_item("uncompressed_size", e.uncompressed_size)?;
    d.set_item("local_header_offset", e.local_header_offset)?;
    Ok(d)
}

fn zip_entry_from_py_mapping(entry: &Bound<'_, PyAny>) -> PyResult<ZipCentralDirEntry> {
    let m = entry
        .cast::<PyMapping>()
        .map_err(|_| PyTypeError::new_err("ZIP entry must be a mapping"))?;
    let req = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        m.get_item(k)
            .map_err(|_| PyValueError::new_err(format!("ZIP entry mapping missing key '{k}'")))
    };
    let flags = match m.get_item("flags") {
        Ok(v) => v.extract::<u16>()?,
        Err(_) => 0,
    };
    Ok(ZipCentralDirEntry {
        name: req("name")?.extract()?,
        method: req("method")?.extract()?,
        flags,
        crc32: req("crc32")?.extract()?,
        compressed_size: req("compressed_size")?.extract()?,
        uncompressed_size: req("uncompressed_size")?.extract()?,
        local_header_offset: req("local_header_offset")?.extract()?,
    })
}

#[pyfunction]
#[pyo3(signature = (
    total_len,
    read_range,
    label="<remote.zip>",
    max_members=DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_cd_bytes=DEFAULT_MAX_ZIP_CD_BYTES,
    initial_tail_bytes=DEFAULT_ZIP_INITIAL_TAIL_BYTES
))]
fn probe_zip_entries_from_source<'py>(
    py: Python<'py>,
    total_len: u64,
    read_range: Py<PyAny>,
    label: &str,
    max_members: usize,
    max_cd_bytes: usize,
    initial_tail_bytes: usize,
) -> PyResult<Bound<'py, PyList>> {
    let src = PyCallbackRangeSource::new(Some(total_len), read_range);
    let opts = ZipProbeOptions {
        max_members,
        max_cd_bytes,
        initial_tail_bytes,
    };
    let entries = src.finish_header(probe_zip_central_directory_from_source_with_options(
        &src, label, opts,
    ))?;
    let out = PyList::empty(py);
    for entry in &entries {
        out.append(zip_entry_to_pydict(py, entry)?)?;
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (total_len, read_range, entry, label="<remote.zip>"))]
fn resolve_zip_entry_offset_from_source(
    total_len: u64,
    read_range: Py<PyAny>,
    entry: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<u64> {
    let parsed = zip_entry_from_py_mapping(entry)?;
    let src = PyCallbackRangeSource::new(Some(total_len), read_range);
    src.finish_header(resolve_zip_entry_data_offset(&src, label, &parsed))
}

#[pyfunction]
#[pyo3(
    name = "read_zip_entry_from_source",
    signature = (total_len, read_range, entry, label="<remote.zip>", max_bytes=None)
)]
fn read_zip_entry_from_source_py<'py>(
    py: Python<'py>,
    total_len: u64,
    read_range: Py<PyAny>,
    entry: &Bound<'py, PyAny>,
    label: &str,
    max_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let parsed = zip_entry_from_py_mapping(entry)?;
    let limit = match max_bytes {
        Some(v) => v,
        None => resolve_max_archive_bytes().map_err(|e| PyValueError::new_err(e.to_string()))?,
    };
    let src = PyCallbackRangeSource::new(Some(total_len), read_range);
    let data = src.finish_header(read_zip_entry_from_source(&src, label, &parsed, limit))?;
    Ok(PyBytes::new(py, &data))
}

#[pyfunction]
#[pyo3(signature = (targets, dtype="float32", missing_value=f64::NAN, apply_alternative_row_scan=false))]
fn decode_batch_multi<'py>(
    py: Python<'py>,
    targets: Vec<(PyRef<'py, GribIndex>, usize)>,
    dtype: &str,
    missing_value: f64,
    apply_alternative_row_scan: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let c_dtype = parse_compact_dtype(dtype)?;
    if targets.is_empty() {
        return Ok(alloc_empty_array2(py, 0, 0, c_dtype));
    }

    let mut handles: Vec<(Arc<GribFile>, Arc<Vec<SubmessageMeta>>)> = Vec::new();
    let mut handle_map: HashMap<(usize, usize), usize> = HashMap::new();
    let mut resolved: Vec<(usize, usize, usize)> = Vec::with_capacity(targets.len());
    let mut expected_stride: Option<usize> = None;

    for (pos, (grib_idx, msg_idx)) in targets.iter().enumerate() {
        if *msg_idx >= grib_idx.metas.len() {
            return Err(PyIndexError::new_err(format!(
                "submessage index {msg_idx} out of range (len={}) at target {pos}",
                grib_idx.metas.len()
            )));
        }
        let file_idx = grib_idx.resolve_file_idx(*msg_idx);
        let subs = grib_idx.file.submessages();
        if file_idx >= subs.len() {
            return Err(PyIndexError::new_err(format!(
                "resolved submessage index {file_idx} out of range (len={}) at target {pos}",
                subs.len()
            )));
        }
        let cnt = gribx_core::decode::decoded_value_count(
            grib_idx.file.submessage_bytes(file_idx),
            &subs[file_idx],
            &grib_idx.metas[*msg_idx].grid,
        );
        match expected_stride {
            None => expected_stride = Some(cnt),
            Some(stride) if cnt != stride => {
                return Err(PyValueError::new_err(format!(
                    "decode_batch_multi requires uniform numberOfPoints across targets (expected {stride}, got {cnt} at target {pos})",
                )));
            }
            Some(_) => {}
        }
        let key = (
            Arc::as_ptr(&grib_idx.file) as usize,
            Arc::as_ptr(&grib_idx.metas) as usize,
        );
        let handle_id = *handle_map.entry(key).or_insert_with(|| {
            let id = handles.len();
            handles.push((Arc::clone(&grib_idx.file), Arc::clone(&grib_idx.metas)));
            id
        });
        resolved.push((handle_id, file_idx, *msg_idx));
    }

    let rows = resolved.len();
    let stride = expected_stride.unwrap_or(0);
    drop(targets);

    if stride == 0 {
        return Ok(alloc_empty_array2(py, rows, 0, c_dtype));
    }

    let opts = DecodeOptions {
        missing_value,
        apply_alternative_row_scan,
    };
    let (arr, ()) = fill_array2_scoped(
        py,
        rows,
        stride,
        c_dtype,
        move |os| {
            let core_targets: Vec<(&GribFile, usize, &GridInfo)> = resolved
                .iter()
                .map(|&(h_id, file_idx, meta_idx)| {
                    let (ref file, ref metas) = handles[h_id];
                    (file.as_ref(), file_idx, &metas[meta_idx].grid)
                })
                .collect();
            match os {
                OutputSlice::F32(out_slice) => {
                    decode_batch_f32_files(&core_targets, stride, opts, out_slice)
                }
                OutputSlice::F64(out_slice) => {
                    decode_batch_f64_files(&core_targets, stride, opts, out_slice)
                }
            }
        },
        decode_err_to_py,
    )?;
    Ok(arr)
}

#[pymodule]
fn _gribx_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<GribIndex>()?;
    m.add_class::<PyJumpInfo>()?;
    m.add_class::<PyJumpStats>()?;
    m.add(
        "UnsupportedPackingError",
        m.py().get_type::<UnsupportedPackingError>(),
    )?;
    m.add(
        "PrecisionLimitError",
        m.py().get_type::<PrecisionLimitError>(),
    )?;
    m.add_function(wrap_pyfunction!(registry_info, m)?)?;
    m.add_function(wrap_pyfunction!(probe_file_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(lookup_grib2_param, m)?)?;
    m.add_function(wrap_pyfunction!(encode_grib2_message_py, m)?)?;
    m.add_function(wrap_pyfunction!(encode_grib1_message_py, m)?)?;
    m.add_function(wrap_pyfunction!(bundle_grib2_messages_py, m)?)?;
    m.add_function(wrap_pyfunction!(write_grib2_messages, m)?)?;
    m.add_function(wrap_pyfunction!(decompress_zstd_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(probe_prefix_needed_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_grib_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(plan_prefix_byte_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(decode_batch_multi, m)?)?;
    m.add_function(wrap_pyfunction!(decode_sliced_payload, m)?)?;
    m.add_function(wrap_pyfunction!(jump_decode_file, m)?)?;
    m.add_function(wrap_pyfunction!(parse_remote_index_py, m)?)?;
    m.add_function(wrap_pyfunction!(coalesce_byte_ranges_py, m)?)?;
    m.add_function(wrap_pyfunction!(build_virtual_references_json_py, m)?)?;
    m.add_function(wrap_pyfunction!(scan_files_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(filter_grib_files_py, m)?)?;
    m.add_function(wrap_pyfunction!(repack_grib_file_py, m)?)?;
    m.add_function(wrap_pyfunction!(compare_grib_files_py, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_grib_headers_py, m)?)?;
    m.add_function(wrap_pyfunction!(validate_grib_files_py, m)?)?;
    m.add_function(wrap_pyfunction!(validate_grib_bytes_py, m)?)?;
    m.add_function(wrap_pyfunction!(probe_zip_entries_from_source, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_zip_entry_offset_from_source, m)?)?;
    m.add_function(wrap_pyfunction!(read_zip_entry_from_source_py, m)?)?;
    arrow_ffi::register(m)?;
    catalog::register(m)?;
    dlpack::register(m)?;
    planner::register(m)?;
    writer::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_grib_step_handles_wmo_step_unit_codes_3_through_7() {
        assert_eq!(from_grib_step(&StepValue::Int(1), 3), Some(720.0));
        assert_eq!(from_grib_step(&StepValue::Int(1), 4), Some(8_760.0));
        assert_eq!(from_grib_step(&StepValue::Int(1), 5), Some(87_600.0));
        assert_eq!(from_grib_step(&StepValue::Int(1), 6), Some(262_800.0));
        assert_eq!(from_grib_step(&StepValue::Int(1), 7), Some(876_000.0));

        assert_eq!(
            from_grib_step(&StepValue::Text("2".into()), 3),
            Some(1_440.0)
        );
        assert_eq!(
            from_grib_step(&StepValue::Text("1".into()), 4),
            Some(8_760.0)
        );
        assert_eq!(
            from_grib_step(&StepValue::Text("1".into()), 7),
            Some(876_000.0)
        );
    }

    #[test]
    fn coalesce_point_indices_shared_export_matches_expected_layout() {
        let pts = [10usize, 5, 11, 5, 2, 12, 3, 10];
        let (ranges, gather_map, n_unique) = coalesce_point_indices(pts.iter().copied());
        assert_eq!(
            ranges,
            vec![
                RangeSpec { start: 2, len: 2 },
                RangeSpec { start: 5, len: 1 },
                RangeSpec { start: 10, len: 3 },
            ]
        );
        assert_eq!(gather_map, vec![3, 2, 4, 2, 0, 5, 1, 3]);
        assert_eq!(n_unique, 6);
    }
}
