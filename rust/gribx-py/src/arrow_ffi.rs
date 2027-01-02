//! Pure-Rust Arrow C Data Interface (`__arrow_c_schema__` / `__arrow_c_array__`)
//! and Arrow C Stream Interface (`__arrow_c_stream__`) implementation using
//! `#[repr(C)]` FFI structs, `unsafe extern "C" fn` release callbacks, and
//! `pyo3::types::PyCapsule` with zero external Arrow/C dependencies.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

use gribx_core::decode::scanning::alt_row_scan_dims;
use gribx_core::header::format_step_range;
use gribx_core::{
    build_grid_coordinates, build_jump_plan, decode_grib_ranges_arrow,
    decode_grib_ranges_arrow_batch, decode_submessage_arrow, decode_submessage_arrow_batch,
    ArrowDecodeResult, CompactDtype, CompactValues, DecodeError, DecodeOptions, GribFile,
    GridCoordinates, JumpPlan, RangeSpec, SubmessageMeta,
};
use gribx_registry::StepValue;

const ARROW_FLAG_NULLABLE: i64 = 2;
const ARROW_SCHEMA_CAPSULE_NAME: &CStr = c"arrow_schema";
const ARROW_ARRAY_CAPSULE_NAME: &CStr = c"arrow_array";
const ARROW_ARRAY_STREAM_CAPSULE_NAME: &CStr = c"arrow_array_stream";
const FORMAT_F32: &CStr = c"f";
const FORMAT_F64: &CStr = c"g";
const FORMAT_I64: &CStr = c"l";
const FORMAT_UTF8: &CStr = c"u";
const FORMAT_STRUCT: &CStr = c"+s";
const EMPTY_NAME: &CStr = c"";
const ERRNO_EINVAL: c_int = 22;
const ERRNO_EIO: c_int = 5;

static LIVE_ARROW_STREAM_CONTEXTS: AtomicUsize = AtomicUsize::new(0);

#[repr(C, align(64))]
struct AlignedEmptySentinel([u8; 64]);

static EMPTY_BUFFER_SENTINEL: AlignedEmptySentinel = AlignedEmptySentinel([0u8; 64]);

#[inline]
fn empty_sentinel_ptr() -> *const c_void {
    EMPTY_BUFFER_SENTINEL.0.as_ptr().cast::<c_void>()
}

/// Arrow C Data Interface `ArrowSchema` ABI struct.
#[repr(C)]
pub struct FfiArrowSchema {
    format: *const c_char,
    name: *const c_char,
    metadata: *const c_char,
    flags: i64,
    n_children: i64,
    children: *mut *mut FfiArrowSchema,
    dictionary: *mut FfiArrowSchema,
    release: Option<unsafe extern "C" fn(*mut FfiArrowSchema)>,
    private_data: *mut c_void,
}

// SAFETY: `format` points to static `'static CStr` literals and all other pointers are null.
unsafe impl Send for FfiArrowSchema {}

impl Drop for FfiArrowSchema {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-None only when the capsule was not consumed by a reader.
            unsafe { release(self) };
        }
    }
}

unsafe extern "C" fn release_arrow_schema(schema: *mut FfiArrowSchema) {
    if schema.is_null() {
        return;
    }
    // SAFETY: `schema` is a valid pointer to `FfiArrowSchema`; static `format` needs no free.
    unsafe {
        (*schema).release = None;
        (*schema).private_data = ptr::null_mut();
    }
}

/// Arrow C Data Interface `ArrowArray` ABI struct.
#[repr(C)]
pub struct FfiArrowArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *mut *const c_void,
    children: *mut *mut FfiArrowArray,
    dictionary: *mut FfiArrowArray,
    release: Option<unsafe extern "C" fn(*mut FfiArrowArray)>,
    private_data: *mut c_void,
}

// SAFETY: Ownership of `private_data` (`Box<ArrowArrayPrivateData>`) is thread-safe (`Send`).
unsafe impl Send for FfiArrowArray {}

impl Drop for FfiArrowArray {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-None only when the capsule was not consumed by a reader.
            unsafe { release(self) };
        }
    }
}

#[derive(Clone)]
enum ArrowDataOwner {
    F32(Arc<Vec<f32>>),
    F64(Arc<Vec<f64>>),
}

impl ArrowDataOwner {
    #[inline]
    fn as_c_void_ptr(&self) -> *const c_void {
        match self {
            Self::F32(v) => v.as_ptr().cast::<c_void>(),
            Self::F64(v) => v.as_ptr().cast::<c_void>(),
        }
    }

    #[inline]
    fn format_cstr(&self) -> &'static CStr {
        match self {
            Self::F32(_) => FORMAT_F32,
            Self::F64(_) => FORMAT_F64,
        }
    }

    #[inline]
    fn dtype_str(&self) -> &'static str {
        match self {
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
        }
    }

    #[inline]
    fn format_str(&self) -> &'static str {
        match self {
            Self::F32(_) => "f",
            Self::F64(_) => "g",
        }
    }
}

struct ArrowArrayPrivateData {
    _data: ArrowDataOwner,
    _validity: Option<Arc<Vec<u8>>>,
    buffers: [*const c_void; 2],
}

unsafe extern "C" fn release_arrow_array(array: *mut FfiArrowArray) {
    if array.is_null() {
        return;
    }
    // SAFETY: `array` is valid; `private_data` was created with `Box::into_raw` and is freed once.
    unsafe {
        let priv_ptr = (*array).private_data as *mut ArrowArrayPrivateData;
        if !priv_ptr.is_null() {
            drop(Box::from_raw(priv_ptr));
            (*array).private_data = ptr::null_mut();
        }
        (*array).buffers = ptr::null_mut();
        (*array).release = None;
    }
}

fn build_schema_capsule<'py>(
    py: Python<'py>,
    format: &'static CStr,
) -> PyResult<Bound<'py, PyCapsule>> {
    let schema = FfiArrowSchema {
        format: format.as_ptr(),
        name: ptr::null(),
        metadata: ptr::null(),
        flags: ARROW_FLAG_NULLABLE,
        n_children: 0,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: Some(release_arrow_schema),
        private_data: ptr::null_mut(),
    };
    PyCapsule::new_with_value(py, schema, ARROW_SCHEMA_CAPSULE_NAME)
}

fn build_array_capsule<'py>(
    py: Python<'py>,
    data: ArrowDataOwner,
    validity: Option<Arc<Vec<u8>>>,
    n_total: usize,
    null_count: usize,
) -> PyResult<Bound<'py, PyCapsule>> {
    let len_i64 = i64::try_from(n_total)
        .map_err(|_| PyValueError::new_err("array length exceeds i64::MAX"))?;
    let null_i64 = i64::try_from(null_count)
        .map_err(|_| PyValueError::new_err("null_count exceeds i64::MAX"))?;

    let valid_ptr = match validity.as_ref() {
        Some(bmp) if null_count > 0 => bmp.as_ptr().cast::<c_void>(),
        _ => ptr::null(),
    };
    let data_ptr = data.as_c_void_ptr();

    let priv_box = Box::new(ArrowArrayPrivateData {
        _data: data,
        _validity: if null_count > 0 { validity } else { None },
        buffers: [valid_ptr, data_ptr],
    });
    let priv_ptr = Box::into_raw(priv_box);
    // SAFETY: `priv_ptr` was just allocated by `Box::into_raw` and remains fixed until release.
    let buffers_ptr = unsafe { (*priv_ptr).buffers.as_mut_ptr() };

    let ffi_array = FfiArrowArray {
        length: len_i64,
        null_count: null_i64,
        offset: 0,
        n_buffers: 2,
        n_children: 0,
        buffers: buffers_ptr,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: Some(release_arrow_array),
        private_data: priv_ptr.cast::<c_void>(),
    };

    match PyCapsule::new_with_value(py, ffi_array, ARROW_ARRAY_CAPSULE_NAME) {
        Ok(cap) => Ok(cap),
        Err(err) => {
            // PyCapsule creation failed before `FfiArrowArray` was moved into Python;
            // `Drop` on `ffi_array` will call `release_arrow_array` cleanly.
            Err(err)
        }
    }
}

/// Zero-copy pure-Rust Arrow C Data Interface array wrapper for decoded GRIB fields.
#[pyclass(name = "GribArrowArray", module = "gribx._gribx_rs", frozen)]
pub struct GribArrowArray {
    data: ArrowDataOwner,
    validity: Option<Arc<Vec<u8>>>,
    n_total: usize,
    null_count: usize,
}

impl GribArrowArray {
    pub fn from_arrow_result(res: ArrowDecodeResult) -> Self {
        let data = match res.values {
            CompactValues::F32(v) => ArrowDataOwner::F32(Arc::new(v)),
            CompactValues::F64(v) => ArrowDataOwner::F64(Arc::new(v)),
        };
        let validity = if res.null_count > 0 {
            res.validity_bitmap.map(Arc::new)
        } else {
            None
        };
        Self {
            data,
            validity,
            n_total: res.n_total,
            null_count: res.null_count,
        }
    }
}

#[pymethods]
impl GribArrowArray {
    /// Construct a `GribArrowArray` from compact `(values, validity_bitmap, n_total)`.
    #[staticmethod]
    #[pyo3(signature = (values, validity_bitmap=None, n_total=None, fill_value=f64::NAN))]
    fn from_compact<'py>(
        values: &Bound<'py, PyAny>,
        validity_bitmap: Option<PyReadonlyArray1<'py, u8>>,
        n_total: Option<usize>,
        fill_value: f64,
    ) -> PyResult<Self> {
        let bmp_vec: Option<Vec<u8>> = match validity_bitmap {
            Some(arr) => Some(arr.as_slice()?.to_vec()),
            None => None,
        };

        if let Ok(vals_f32) = values.extract::<PyReadonlyArray1<'py, f32>>() {
            let slice = vals_f32.as_slice()?;
            let (dense, validity, n, null_count) =
                scatter_compact_typed(slice, bmp_vec, n_total, fill_value as f32)?;
            return Ok(Self {
                data: ArrowDataOwner::F32(Arc::new(dense)),
                validity,
                n_total: n,
                null_count,
            });
        }
        if let Ok(vals_f64) = values.extract::<PyReadonlyArray1<'py, f64>>() {
            let slice = vals_f64.as_slice()?;
            let (dense, validity, n, null_count) =
                scatter_compact_typed(slice, bmp_vec, n_total, fill_value)?;
            return Ok(Self {
                data: ArrowDataOwner::F64(Arc::new(dense)),
                validity,
                n_total: n,
                null_count,
            });
        }
        Err(PyValueError::new_err(
            "values must be a 1D float32 or float64 NumPy array",
        ))
    }

    fn __len__(&self) -> usize {
        self.n_total
    }

    #[getter]
    fn null_count(&self) -> usize {
        self.null_count
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.data.dtype_str()
    }

    #[getter]
    fn arrow_format(&self) -> &'static str {
        self.data.format_str()
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.data.as_c_void_ptr() as usize
    }

    #[getter]
    fn validity_ptr(&self) -> Option<usize> {
        if self.null_count > 0 {
            self.validity.as_ref().map(|v| v.as_ptr() as usize)
        } else {
            None
        }
    }

    /// Export an ArrowSchema PyCapsule (`"arrow_schema"`) for the Arrow PyCapsule Interface.
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        build_schema_capsule(py, self.data.format_cstr())
    }

    /// Export an `(ArrowSchema, ArrowArray)` PyCapsule pair (`"arrow_schema"`, `"arrow_array"`).
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        let Some(req) = requested_schema else {
            let schema_cap = build_schema_capsule(py, self.data.format_cstr())?;
            let array_cap = build_array_capsule(
                py,
                self.data.clone(),
                self.validity.clone(),
                self.n_total,
                self.null_count,
            )?;
            return Ok((schema_cap, array_cap));
        };

        let (req_schema, req_fmt) = inspect_requested_schema(req)?;
        let _ = req_schema;

        match (self.data.format_str(), req_fmt) {
            ("f", "f") | ("g", "g") => {
                let schema_cap = build_schema_capsule(py, self.data.format_cstr())?;
                let array_cap = build_array_capsule(
                    py,
                    self.data.clone(),
                    self.validity.clone(),
                    self.n_total,
                    self.null_count,
                )?;
                Ok((schema_cap, array_cap))
            }
            ("f", "g") => {
                let ArrowDataOwner::F32(src) = &self.data else {
                    unreachable!();
                };
                let cast_vec: Vec<f64> = src.iter().map(|&v| v as f64).collect();
                let schema_cap = build_schema_capsule(py, FORMAT_F64)?;
                let array_cap = build_array_capsule(
                    py,
                    ArrowDataOwner::F64(Arc::new(cast_vec)),
                    self.validity.clone(),
                    self.n_total,
                    self.null_count,
                )?;
                Ok((schema_cap, array_cap))
            }
            ("g", "f") => {
                let ArrowDataOwner::F64(src) = &self.data else {
                    unreachable!();
                };
                let cast_vec: Vec<f32> = src.iter().map(|&v| v as f32).collect();
                let schema_cap = build_schema_capsule(py, FORMAT_F32)?;
                let array_cap = build_array_capsule(
                    py,
                    ArrowDataOwner::F32(Arc::new(cast_vec)),
                    self.validity.clone(),
                    self.n_total,
                    self.null_count,
                )?;
                Ok((schema_cap, array_cap))
            }
            _ => Err(PyNotImplementedError::new_err(format!(
                "cannot cast gribx Arrow array '{}' to requested schema '{}'",
                self.data.format_str(),
                req_fmt
            ))),
        }
    }

    /// Return a copy of the packed LSB-first validity bitmap (`uint8`), or `None` when `null_count == 0`.
    fn validity_bitmap<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u8>>> {
        if self.null_count == 0 {
            return None;
        }
        self.validity
            .as_ref()
            .map(|v| PyArray1::from_slice(py, v.as_slice()))
    }

    /// Materialize a dense 1D NumPy array with `missing_value` at null positions.
    #[pyo3(signature = (missing_value=f64::NAN))]
    fn to_numpy<'py>(&self, py: Python<'py>, missing_value: f64) -> PyResult<Bound<'py, PyAny>> {
        match (&self.data, self.validity.as_deref()) {
            (ArrowDataOwner::F32(src), None) => Ok(PyArray1::from_slice(py, src).into_any()),
            (ArrowDataOwner::F64(src), None) => Ok(PyArray1::from_slice(py, src).into_any()),
            (ArrowDataOwner::F32(src), Some(bmp)) => {
                let m = missing_value as f32;
                let mut out = src.as_ref().clone();
                for (i, slot) in out.iter_mut().enumerate() {
                    if ((bmp[i >> 3] >> (i & 7)) & 1) == 0 {
                        *slot = m;
                    }
                }
                Ok(PyArray1::from_vec(py, out).into_any())
            }
            (ArrowDataOwner::F64(src), Some(bmp)) => {
                let mut out = src.as_ref().clone();
                for (i, slot) in out.iter_mut().enumerate() {
                    if ((bmp[i >> 3] >> (i & 7)) & 1) == 0 {
                        *slot = missing_value;
                    }
                }
                Ok(PyArray1::from_vec(py, out).into_any())
            }
        }
    }

    /// Materialize a `numpy.ma.MaskedArray` (imports `numpy.ma` lazily only when called).
    #[pyo3(signature = (fill_value=f64::NAN))]
    fn to_masked<'py>(&self, py: Python<'py>, fill_value: f64) -> PyResult<Bound<'py, PyAny>> {
        let data_arr = self.to_numpy(py, fill_value)?;
        let ma_mod = py.import("numpy.ma")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("fill_value", fill_value)?;
        match self.validity.as_deref() {
            None => {
                let nomask = ma_mod.getattr("nomask")?;
                kwargs.set_item("mask", nomask)?;
                ma_mod.call_method("MaskedArray", (data_arr,), Some(&kwargs))
            }
            Some(bmp) => {
                let mask_vec: Vec<bool> = (0..self.n_total)
                    .map(|i| ((bmp[i >> 3] >> (i & 7)) & 1) == 0)
                    .collect();
                let mask_arr = PyArray1::from_vec(py, mask_vec);
                kwargs.set_item("mask", mask_arr)?;
                ma_mod.call_method("MaskedArray", (data_arr,), Some(&kwargs))
            }
        }
    }
}

type ScatteredCompact<T> = (Vec<T>, Option<Arc<Vec<u8>>>, usize, usize);

fn scatter_compact_typed<T: Copy>(
    compact: &[T],
    bmp_opt: Option<Vec<u8>>,
    n_total: Option<usize>,
    fill_value: T,
) -> PyResult<ScatteredCompact<T>> {
    let Some(bmp) = bmp_opt else {
        let n = n_total.unwrap_or(compact.len());
        if n != compact.len() {
            return Err(PyValueError::new_err(format!(
                "n_total ({n}) must equal len(values) ({}) when validity_bitmap is None",
                compact.len()
            )));
        }
        return Ok((compact.to_vec(), None, n, 0));
    };
    let n = n_total.ok_or_else(|| {
        PyValueError::new_err("n_total is required when validity_bitmap is provided")
    })?;
    let need_bytes = n.div_ceil(8);
    if bmp.len() < need_bytes {
        return Err(PyValueError::new_err(format!(
            "validity_bitmap length {} too small for n_total={n} (need {need_bytes} bytes)",
            bmp.len()
        )));
    }
    let mut dense = vec![fill_value; n];
    let mut ci = 0usize;
    for (i, slot) in dense.iter_mut().enumerate() {
        if ((bmp[i >> 3] >> (i & 7)) & 1) != 0 {
            if ci >= compact.len() {
                return Err(PyValueError::new_err(
                    "validity_bitmap has more valid bits than elements in values",
                ));
            }
            *slot = compact[ci];
            ci += 1;
        }
    }
    if ci != compact.len() {
        return Err(PyValueError::new_err(format!(
            "values length ({}) does not match valid bit count ({ci}) in validity_bitmap",
            compact.len()
        )));
    }
    let null_count = n - ci;
    let trimmed_bmp = if null_count > 0 {
        Some(Arc::new(bmp[..need_bytes].to_vec()))
    } else {
        None
    };
    Ok((dense, trimmed_bmp, n, null_count))
}

// ---------------------------------------------------------------------------
// Arrow C Stream Interface (`ArrowArrayStream` + RecordBatch Struct Export)
// ---------------------------------------------------------------------------

/// Arrow C Stream Interface `ArrowArrayStream` ABI struct.
#[repr(C)]
pub struct FfiArrowArrayStream {
    get_schema:
        Option<unsafe extern "C" fn(*mut FfiArrowArrayStream, *mut FfiArrowSchema) -> c_int>,
    get_next: Option<unsafe extern "C" fn(*mut FfiArrowArrayStream, *mut FfiArrowArray) -> c_int>,
    get_last_error: Option<unsafe extern "C" fn(*mut FfiArrowArrayStream) -> *const c_char>,
    release: Option<unsafe extern "C" fn(*mut FfiArrowArrayStream)>,
    private_data: *mut c_void,
}

// SAFETY: `private_data` owns a `Box<ArrowStreamPrivateData>` whose fields are all `Send`.
unsafe impl Send for FfiArrowArrayStream {}

impl Drop for FfiArrowArrayStream {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: `release` is non-None only when the stream capsule was not consumed.
            unsafe { release(self) };
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<FfiArrowSchema>() == 72);
    assert!(std::mem::size_of::<FfiArrowArray>() == 80);
    assert!(std::mem::size_of::<FfiArrowArrayStream>() == 40);
};

fn inspect_requested_schema<'py>(
    req: &'py Bound<'py, PyAny>,
) -> PyResult<(&'py FfiArrowSchema, &'py str)> {
    let cap = req
        .cast::<PyCapsule>()
        .map_err(|_| PyValueError::new_err("requested_schema must be an arrow_schema PyCapsule"))?;
    let ptr = cap
        .pointer_checked(Some(ARROW_SCHEMA_CAPSULE_NAME))?
        .cast::<FfiArrowSchema>();
    // SAFETY: `pointer_checked` verified the capsule name `"arrow_schema"` and non-null ptr;
    // the capsule keeps the `FfiArrowSchema` alive for at least `'py`.
    let req_schema = unsafe { ptr.as_ref() };
    if req_schema.release.is_none() || req_schema.format.is_null() {
        return Err(PyValueError::new_err(
            "requested_schema capsule is released or missing format",
        ));
    }
    // SAFETY: `ArrowSchema.format` is a NUL-terminated C string while the schema is live.
    let req_fmt = unsafe { CStr::from_ptr(req_schema.format) }
        .to_str()
        .map_err(|_| PyValueError::new_err("invalid UTF-8 in requested ArrowSchema.format"))?;
    Ok((req_schema, req_fmt))
}

struct StructSchemaPrivateData {
    children: Box<[*mut FfiArrowSchema]>,
}

impl StructSchemaPrivateData {
    fn new(children: Box<[*mut FfiArrowSchema]>) -> Box<Self> {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        Box::new(Self { children })
    }
}

impl Drop for StructSchemaPrivateData {
    fn drop(&mut self) {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn release_struct_schema(schema: *mut FfiArrowSchema) {
    if schema.is_null() {
        return;
    }
    // SAFETY: `schema` is a valid struct `FfiArrowSchema`; each child was allocated via
    // `Box::into_raw` and its `release` callback is invoked if not already moved out.
    unsafe {
        let priv_ptr = (*schema).private_data.cast::<StructSchemaPrivateData>();
        if !priv_ptr.is_null() {
            let priv_data = Box::from_raw(priv_ptr);
            for &child in priv_data.children.iter() {
                if !child.is_null() {
                    if let Some(child_release) = (*child).release {
                        child_release(child);
                    }
                    drop(Box::from_raw(child));
                }
            }
            (*schema).private_data = ptr::null_mut();
        }
        (*schema).children = ptr::null_mut();
        (*schema).n_children = 0;
        (*schema).release = None;
    }
}

fn build_named_leaf_schema(
    name: &'static CStr,
    format: &'static CStr,
    nullable: bool,
) -> FfiArrowSchema {
    FfiArrowSchema {
        format: format.as_ptr(),
        name: name.as_ptr(),
        metadata: ptr::null(),
        flags: if nullable { ARROW_FLAG_NULLABLE } else { 0 },
        n_children: 0,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: Some(release_arrow_schema),
        private_data: ptr::null_mut(),
    }
}

fn build_struct_schema(
    columns: &[(&'static CStr, &'static CStr, bool)],
) -> Result<FfiArrowSchema, String> {
    let child_ptrs: Vec<*mut FfiArrowSchema> = columns
        .iter()
        .map(|&(name, fmt, nullable)| {
            Box::into_raw(Box::new(build_named_leaf_schema(name, fmt, nullable)))
        })
        .collect();
    let n_children = i64::try_from(child_ptrs.len())
        .map_err(|_| "struct schema column count exceeds i64".to_string())?;
    let priv_box = StructSchemaPrivateData::new(child_ptrs.into_boxed_slice());
    let priv_ptr = Box::into_raw(priv_box);
    // SAFETY: `priv_ptr` is heap-pinned and its boxed slice pointer stays stable until release.
    let children_ptr = unsafe { (*priv_ptr).children.as_mut_ptr() };
    Ok(FfiArrowSchema {
        format: FORMAT_STRUCT.as_ptr(),
        name: EMPTY_NAME.as_ptr(),
        metadata: ptr::null(),
        flags: 0,
        n_children,
        children: children_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_struct_schema),
        private_data: priv_ptr.cast::<c_void>(),
    })
}

enum PrimitiveBuf {
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl PrimitiveBuf {
    fn len(&self) -> usize {
        match self {
            Self::I64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    fn data_ptr(&self) -> *const c_void {
        match self {
            Self::I64(v) => non_null_data_ptr(v),
            Self::F32(v) => non_null_data_ptr(v),
            Self::F64(v) => non_null_data_ptr(v),
        }
    }
}

enum LeafBufferOwner {
    Primitive {
        _data: PrimitiveBuf,
        _validity: Option<Vec<u8>>,
        buffers: [*const c_void; 2],
    },
    Utf8 {
        _offsets: Vec<i32>,
        _data: Vec<u8>,
        _validity: Option<Vec<u8>>,
        buffers: [*const c_void; 3],
    },
}

struct LeafArrayPrivateData {
    owner: LeafBufferOwner,
}

impl LeafArrayPrivateData {
    fn new(owner: LeafBufferOwner) -> Box<Self> {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        Box::new(Self { owner })
    }

    fn buffers_mut_ptr(&mut self) -> (*mut *const c_void, i64) {
        match &mut self.owner {
            LeafBufferOwner::Primitive { buffers, .. } => (buffers.as_mut_ptr(), 2),
            LeafBufferOwner::Utf8 { buffers, .. } => (buffers.as_mut_ptr(), 3),
        }
    }
}

impl Drop for LeafArrayPrivateData {
    fn drop(&mut self) {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn release_leaf_array(array: *mut FfiArrowArray) {
    if array.is_null() {
        return;
    }
    // SAFETY: `array` is valid; `private_data` was allocated via `Box::into_raw` and freed once.
    unsafe {
        let priv_ptr = (*array).private_data.cast::<LeafArrayPrivateData>();
        if !priv_ptr.is_null() {
            drop(Box::from_raw(priv_ptr));
            (*array).private_data = ptr::null_mut();
        }
        (*array).buffers = ptr::null_mut();
        (*array).release = None;
    }
}

#[inline]
fn non_null_data_ptr<T>(v: &[T]) -> *const c_void {
    if v.is_empty() {
        empty_sentinel_ptr()
    } else {
        v.as_ptr().cast::<c_void>()
    }
}

fn finish_leaf_array(
    length: usize,
    null_count: usize,
    owner: LeafBufferOwner,
) -> Result<FfiArrowArray, String> {
    let len_i64 =
        i64::try_from(length).map_err(|_| "Arrow array length exceeds i64".to_string())?;
    let null_i64 =
        i64::try_from(null_count).map_err(|_| "Arrow null_count exceeds i64".to_string())?;
    let priv_ptr = Box::into_raw(LeafArrayPrivateData::new(owner));
    // SAFETY: `priv_ptr` is heap-pinned; `buffers_mut_ptr` yields a pointer into the pinned box.
    let (buffers_ptr, n_buffers) = unsafe { (*priv_ptr).buffers_mut_ptr() };
    Ok(FfiArrowArray {
        length: len_i64,
        null_count: null_i64,
        offset: 0,
        n_buffers,
        n_children: 0,
        buffers: buffers_ptr,
        children: ptr::null_mut(),
        dictionary: ptr::null_mut(),
        release: Some(release_leaf_array),
        private_data: priv_ptr.cast::<c_void>(),
    })
}

fn build_primitive_array(
    data: PrimitiveBuf,
    validity: Option<Vec<u8>>,
    null_count: usize,
) -> Result<FfiArrowArray, String> {
    let len = data.len();
    let valid_ptr = match validity.as_ref() {
        Some(bmp) if null_count > 0 => non_null_data_ptr(bmp),
        _ => ptr::null(),
    };
    let data_ptr = data.data_ptr();
    let kept_valid = if null_count > 0 { validity } else { None };
    finish_leaf_array(
        len,
        null_count,
        LeafBufferOwner::Primitive {
            _data: data,
            _validity: kept_valid,
            buffers: [valid_ptr, data_ptr],
        },
    )
}

fn build_utf8_array(
    offsets: Vec<i32>,
    data: Vec<u8>,
    validity: Option<Vec<u8>>,
    null_count: usize,
) -> Result<FfiArrowArray, String> {
    let len = offsets.len().saturating_sub(1);
    let valid_ptr = match validity.as_ref() {
        Some(bmp) if null_count > 0 => non_null_data_ptr(bmp),
        _ => ptr::null(),
    };
    let offsets_ptr = non_null_data_ptr(&offsets);
    let data_ptr = non_null_data_ptr(&data);
    let kept_valid = if null_count > 0 { validity } else { None };
    finish_leaf_array(
        len,
        null_count,
        LeafBufferOwner::Utf8 {
            _offsets: offsets,
            _data: data,
            _validity: kept_valid,
            buffers: [valid_ptr, offsets_ptr, data_ptr],
        },
    )
}

struct ValidityBuilder {
    total_rows: usize,
    cursor: usize,
    null_count: usize,
    bitmap: Option<Vec<u8>>,
}

impl ValidityBuilder {
    fn new(total_rows: usize) -> Self {
        Self {
            total_rows,
            cursor: 0,
            null_count: 0,
            bitmap: None,
        }
    }

    fn ensure_bitmap(&mut self) -> &mut [u8] {
        let cursor = self.cursor;
        let total_rows = self.total_rows;
        self.bitmap.get_or_insert_with(|| {
            let mut bmp = vec![0u8; total_rows.div_ceil(8)];
            for r in 0..cursor {
                bmp[r >> 3] |= 1u8 << (r & 7);
            }
            bmp
        })
    }

    fn push_valid_run(&mut self, count: usize) {
        if let Some(bmp) = self.bitmap.as_mut() {
            for r in self.cursor..(self.cursor + count) {
                bmp[r >> 3] |= 1u8 << (r & 7);
            }
        }
        self.cursor += count;
    }

    fn push_null_run(&mut self, count: usize) {
        if count > 0 {
            let _ = self.ensure_bitmap();
            self.null_count += count;
            self.cursor += count;
        }
    }

    fn push_source_bitmap(&mut self, src_bmp: Option<&[u8]>, count: usize, src_null_count: usize) {
        if src_null_count == 0 {
            self.push_valid_run(count);
            return;
        }
        let cursor = self.cursor;
        let dst_bmp = self.ensure_bitmap();
        if let Some(src) = src_bmp {
            for i in 0..count {
                if ((src[i >> 3] >> (i & 7)) & 1) != 0 {
                    let r = cursor + i;
                    dst_bmp[r >> 3] |= 1u8 << (r & 7);
                }
            }
        }
        self.null_count += src_null_count;
        self.cursor += count;
    }

    fn push_gathered_bitmap(&mut self, src_bmp: Option<&[u8]>, gather_map: &[usize]) {
        let Some(src) = src_bmp else {
            self.push_valid_run(gather_map.len());
            return;
        };
        for &g in gather_map {
            let is_valid = ((src[g >> 3] >> (g & 7)) & 1) != 0;
            if is_valid {
                if let Some(dst) = self.bitmap.as_mut() {
                    let r = self.cursor;
                    dst[r >> 3] |= 1u8 << (r & 7);
                }
            } else {
                let _ = self.ensure_bitmap();
                self.null_count += 1;
            }
            self.cursor += 1;
        }
    }

    fn finish(self) -> (Option<Vec<u8>>, usize) {
        (self.bitmap, self.null_count)
    }
}

enum ValuesBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl ValuesBuf {
    fn with_capacity(dtype: CompactDtype, cap: usize) -> Self {
        match dtype {
            CompactDtype::F32 => Self::F32(Vec::with_capacity(cap)),
            CompactDtype::F64 => Self::F64(Vec::with_capacity(cap)),
        }
    }

    fn extend_from_compact(&mut self, values: &CompactValues) {
        match (self, values) {
            (Self::F32(dst), CompactValues::F32(src)) => dst.extend_from_slice(src),
            (Self::F64(dst), CompactValues::F64(src)) => dst.extend_from_slice(src),
            _ => {}
        }
    }

    fn gather_from_compact(&mut self, values: &CompactValues, gather_map: &[usize]) {
        match (self, values) {
            (Self::F32(dst), CompactValues::F32(src)) => {
                dst.extend(gather_map.iter().map(|&g| src[g]));
            }
            (Self::F64(dst), CompactValues::F64(src)) => {
                dst.extend(gather_map.iter().map(|&g| src[g]));
            }
            _ => {}
        }
    }

    fn into_primitive(self) -> PrimitiveBuf {
        match self {
            Self::F32(v) => PrimitiveBuf::F32(v),
            Self::F64(v) => PrimitiveBuf::F64(v),
        }
    }
}

fn compact_into_primitive(values: CompactValues) -> PrimitiveBuf {
    match values {
        CompactValues::F32(v) => PrimitiveBuf::F32(v),
        CompactValues::F64(v) => PrimitiveBuf::F64(v),
    }
}

struct StructArrayPrivateData {
    buffers: [*const c_void; 1],
    children: Box<[*mut FfiArrowArray]>,
}

impl StructArrayPrivateData {
    fn new(children: Box<[*mut FfiArrowArray]>) -> Box<Self> {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        Box::new(Self {
            buffers: [ptr::null()],
            children,
        })
    }
}

impl Drop for StructArrayPrivateData {
    fn drop(&mut self) {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn release_struct_array(array: *mut FfiArrowArray) {
    if array.is_null() {
        return;
    }
    // SAFETY: `array` is a valid struct `FfiArrowArray`; each child was created via
    // `Box::into_raw` and its `release` callback is invoked only if still non-None
    // (i.e., not moved out by the Arrow consumer).
    unsafe {
        let priv_ptr = (*array).private_data.cast::<StructArrayPrivateData>();
        if !priv_ptr.is_null() {
            let priv_data = Box::from_raw(priv_ptr);
            for &child in priv_data.children.iter() {
                if !child.is_null() {
                    if let Some(child_release) = (*child).release {
                        child_release(child);
                    }
                    drop(Box::from_raw(child));
                }
            }
            (*array).private_data = ptr::null_mut();
        }
        (*array).buffers = ptr::null_mut();
        (*array).children = ptr::null_mut();
        (*array).n_children = 0;
        (*array).release = None;
    }
}

fn build_struct_array(
    n_rows: usize,
    children: Vec<FfiArrowArray>,
) -> Result<FfiArrowArray, String> {
    let len_i64 =
        i64::try_from(n_rows).map_err(|_| "RecordBatch row count exceeds i64".to_string())?;
    let n_children = i64::try_from(children.len())
        .map_err(|_| "RecordBatch column count exceeds i64".to_string())?;
    let child_ptrs: Vec<*mut FfiArrowArray> = children
        .into_iter()
        .map(|c| Box::into_raw(Box::new(c)))
        .collect();
    let priv_box = StructArrayPrivateData::new(child_ptrs.into_boxed_slice());
    let priv_ptr = Box::into_raw(priv_box);
    // SAFETY: `priv_ptr` is heap-pinned; `buffers` and `children` pointers stay valid until release.
    let (buffers_ptr, children_ptr) = unsafe {
        (
            (*priv_ptr).buffers.as_mut_ptr(),
            (*priv_ptr).children.as_mut_ptr(),
        )
    };
    Ok(FfiArrowArray {
        length: len_i64,
        null_count: 0,
        offset: 0,
        n_buffers: 1,
        n_children,
        buffers: buffers_ptr,
        children: children_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_struct_array),
        private_data: priv_ptr.cast::<c_void>(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetaColumnKind {
    ShortName,
    Name,
    Units,
    CfName,
    CfVarName,
    TypeOfLevel,
    Level,
    DataDate,
    DataTime,
    Step,
    StepRange,
    StepType,
    DataType,
    GridType,
    Centre,
    ParamId,
    Edition,
    ValidityDate,
    ValidityTime,
    Number,
}

struct MetaColSpec {
    kind: MetaColumnKind,
    name: &'static str,
    cname: &'static CStr,
    format: &'static CStr,
}

const META_COL_SPECS: &[MetaColSpec] = &[
    MetaColSpec {
        kind: MetaColumnKind::ShortName,
        name: "shortName",
        cname: c"shortName",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::Name,
        name: "name",
        cname: c"name",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::Units,
        name: "units",
        cname: c"units",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::CfName,
        name: "cfName",
        cname: c"cfName",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::CfVarName,
        name: "cfVarName",
        cname: c"cfVarName",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::TypeOfLevel,
        name: "typeOfLevel",
        cname: c"typeOfLevel",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::Level,
        name: "level",
        cname: c"level",
        format: FORMAT_F64,
    },
    MetaColSpec {
        kind: MetaColumnKind::DataDate,
        name: "dataDate",
        cname: c"dataDate",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::DataTime,
        name: "dataTime",
        cname: c"dataTime",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::Step,
        name: "step",
        cname: c"step",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::StepRange,
        name: "stepRange",
        cname: c"stepRange",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::StepType,
        name: "stepType",
        cname: c"stepType",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::DataType,
        name: "dataType",
        cname: c"dataType",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::GridType,
        name: "gridType",
        cname: c"gridType",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::Centre,
        name: "centre",
        cname: c"centre",
        format: FORMAT_UTF8,
    },
    MetaColSpec {
        kind: MetaColumnKind::ParamId,
        name: "paramId",
        cname: c"paramId",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::Edition,
        name: "edition",
        cname: c"edition",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::ValidityDate,
        name: "validityDate",
        cname: c"validityDate",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::ValidityTime,
        name: "validityTime",
        cname: c"validityTime",
        format: FORMAT_I64,
    },
    MetaColSpec {
        kind: MetaColumnKind::Number,
        name: "number",
        cname: c"number",
        format: FORMAT_I64,
    },
];

impl MetaColumnKind {
    pub(crate) fn parse(name: &str) -> PyResult<Self> {
        META_COL_SPECS
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.kind)
            .ok_or_else(|| {
                PyValueError::new_err(format!("unsupported Arrow metadata column '{name}'"))
            })
    }

    pub(crate) fn default_columns() -> Vec<Self> {
        vec![
            Self::ShortName,
            Self::TypeOfLevel,
            Self::Level,
            Self::DataDate,
            Self::DataTime,
            Self::Step,
        ]
    }

    fn spec(self) -> &'static MetaColSpec {
        for spec in META_COL_SPECS {
            if spec.kind == self {
                return spec;
            }
        }
        &META_COL_SPECS[0]
    }

    fn col_name_cstr(self) -> &'static CStr {
        self.spec().cname
    }

    fn arrow_format(self) -> &'static CStr {
        self.spec().format
    }

    fn extract_str<'a>(self, meta: &'a SubmessageMeta) -> std::borrow::Cow<'a, str> {
        use std::borrow::Cow;
        let r = &meta.resolved;
        match self {
            Self::ShortName => Cow::Borrowed(&r.short_name),
            Self::Name => Cow::Borrowed(&r.name),
            Self::Units => Cow::Borrowed(&r.units),
            Self::CfName => Cow::Borrowed(&r.cf_name),
            Self::CfVarName => Cow::Borrowed(&r.cf_var_name),
            Self::TypeOfLevel => Cow::Borrowed(&r.type_of_level),
            Self::StepRange => Cow::Owned(format_step_range(&r.start_step, &r.end_step)),
            Self::StepType => Cow::Borrowed(&r.step_type),
            Self::DataType => Cow::Borrowed(&r.data_type),
            Self::GridType => Cow::Borrowed(&meta.grid.grid_type),
            Self::Centre => Cow::Borrowed(&r.centre),
            _ => Cow::Borrowed(""),
        }
    }

    fn extract_i64(self, meta: &SubmessageMeta) -> Option<i64> {
        let r = &meta.resolved;
        match self {
            Self::DataDate => Some(i64::from(r.data_date)),
            Self::DataTime => Some(i64::from(r.data_time)),
            Self::Step => match &r.end_step {
                StepValue::Int(v) => Some(*v),
                StepValue::Text(s) => s.parse::<i64>().ok(),
                StepValue::Unavailable => None,
            },
            Self::ParamId => Some(i64::from(r.param_id)),
            Self::Edition => Some(i64::from(r.edition)),
            Self::ValidityDate => Some(i64::from(r.validity_date)),
            Self::ValidityTime => Some(i64::from(r.validity_time)),
            Self::Number => meta.number,
            _ => None,
        }
    }

    fn extract_f64(self, meta: &SubmessageMeta) -> f64 {
        match self {
            Self::Level => meta.resolved.level,
            _ => f64::NAN,
        }
    }
}

#[derive(Clone)]
pub(crate) enum StreamPlan {
    MultiMessage {
        include_coords: bool,
    },
    PointExtraction {
        flat_indices: Arc<Vec<usize>>,
        ranges: Arc<Vec<RangeSpec>>,
        gather_map: Arc<Vec<usize>>,
        latitudes: Option<Arc<Vec<f64>>>,
        longitudes: Option<Arc<Vec<f64>>>,
    },
}

struct ArrowStreamPrivateData {
    file: Arc<GribFile>,
    metas: Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<Arc<[usize]>>,
    jump_plans: Arc<Vec<OnceLock<Arc<JumpPlan>>>>,
    msg_indices: Arc<Vec<usize>>,
    meta_cols: Arc<Vec<MetaColumnKind>>,
    dtype: CompactDtype,
    apply_alternative_row_scan: bool,
    batch_size: usize,
    plan: Arc<StreamPlan>,
    schema_cols: Vec<(&'static CStr, &'static CStr, bool)>,
    cursor: usize,
    coord_cache: Option<(String, Vec<f64>, Vec<f64>)>,
    last_error: Option<CString>,
}

fn expand_grid_coords<'a>(
    coord_cache: &'a mut Option<(String, Vec<f64>, Vec<f64>)>,
    meta: &SubmessageMeta,
    apply_alternative_row_scan: bool,
) -> Result<(&'a [f64], &'a [f64]), String> {
    let key = meta.md5_grid_section.as_str();
    let usable = gribx_core::header::is_usable_grid_md5_str(key);
    let needs_build = !usable
        || match coord_cache.as_ref() {
            Some((cached_key, _, _)) => cached_key != key,
            None => true,
        };
    if needs_build {
        let coords = build_grid_coordinates(&meta.grid).map_err(|e| e.to_string())?;
        let (mut lats, mut lons) = match coords {
            GridCoordinates::Regular1D {
                latitudes,
                longitudes,
            } => {
                let ny = latitudes.len();
                let nx = longitudes.len();
                let n = ny
                    .checked_mul(nx)
                    .ok_or_else(|| "grid coordinate count overflow".to_string())?;
                let mut lat_out = Vec::with_capacity(n);
                let mut lon_out = Vec::with_capacity(n);
                if meta.grid.j_points_are_consecutive {
                    for &lon in &longitudes {
                        for &lat in &latitudes {
                            lat_out.push(lat);
                            lon_out.push(lon);
                        }
                    }
                } else {
                    for &lat in &latitudes {
                        for &lon in &longitudes {
                            lat_out.push(lat);
                            lon_out.push(lon);
                        }
                    }
                }
                (lat_out, lon_out)
            }
            GridCoordinates::Regular2D {
                latitudes,
                longitudes,
                ..
            }
            | GridCoordinates::Reduced1D {
                latitudes,
                longitudes,
            } => (latitudes, longitudes),
            GridCoordinates::Spectral { .. } => {
                return Err("include_coords=True is not supported for spectral grids".to_string());
            }
            GridCoordinates::UnsupportedProjection { grid_type } => {
                return Err(format!(
                    "include_coords=True is not supported for gridType '{grid_type}'"
                ));
            }
        };
        if !apply_alternative_row_scan {
            if let Some((rows, cols)) = alt_row_scan_dims(&meta.grid) {
                if rows * cols <= lats.len() && rows * cols <= lons.len() {
                    for j in (1..rows).step_by(2) {
                        let start = j * cols;
                        lats[start..start + cols].reverse();
                        lons[start..start + cols].reverse();
                    }
                }
            }
        }
        let cache_key = if usable {
            key.to_string()
        } else {
            String::new()
        };
        *coord_cache = Some((cache_key, lats, lons));
    }
    let (_, lats, lons) = coord_cache
        .as_ref()
        .ok_or_else(|| "coordinate cache uninitialized".to_string())?;
    Ok((lats.as_slice(), lons.as_slice()))
}

impl ArrowStreamPrivateData {
    fn set_error(&mut self, msg: impl Into<String>) -> c_int {
        let sanitized = msg.into().replace('\0', " ");
        self.last_error = CString::new(sanitized).ok();
        ERRNO_EIO
    }

    fn resolve_file_idx(&self, idx: usize) -> usize {
        self.orig_indices.as_deref().map_or(idx, |m| m[idx])
    }

    fn get_or_build_plan(&self, msg_idx: usize) -> Result<&JumpPlan, DecodeError> {
        if let Some(existing) = self.jump_plans[msg_idx].get() {
            return Ok(existing.as_ref());
        }
        let file_idx = self.resolve_file_idx(msg_idx);
        let built = Arc::new(build_jump_plan(
            self.file.submessage_bytes(file_idx),
            &self.file.submessages()[file_idx],
            &self.metas[msg_idx].grid,
        )?);
        let _ = self.jump_plans[msg_idx].set(built);
        self.jump_plans[msg_idx]
            .get()
            .map(Arc::as_ref)
            .ok_or_else(|| DecodeError::InvalidData {
                msg: "jump plan initialization failed".to_string(),
            })
    }

    fn build_meta_columns(
        &self,
        batch_msgs: &[(usize, usize)],
        total_rows: usize,
    ) -> Result<Vec<FfiArrowArray>, String> {
        let mut cols = Vec::with_capacity(self.meta_cols.len());
        for &kind in self.meta_cols.iter() {
            if kind.arrow_format() == FORMAT_UTF8 {
                let mut total_bytes: usize = 0;
                for &(msg_idx, rep) in batch_msgs {
                    let s = kind.extract_str(&self.metas[msg_idx]);
                    let run_bytes = s.len().checked_mul(rep).ok_or_else(|| {
                        "Arrow UTF-8 batch exceeds 2 GiB offset limit".to_string()
                    })?;
                    total_bytes = total_bytes.checked_add(run_bytes).ok_or_else(|| {
                        "Arrow UTF-8 batch exceeds 2 GiB offset limit".to_string()
                    })?;
                    if total_bytes > i32::MAX as usize {
                        return Err("Arrow UTF-8 batch exceeds 2 GiB offset limit".to_string());
                    }
                }
                let mut offsets = Vec::with_capacity(total_rows + 1);
                offsets.push(0i32);
                let mut data = Vec::with_capacity(total_bytes);
                let mut cur_off: i32 = 0;
                for &(msg_idx, rep) in batch_msgs {
                    let s = kind.extract_str(&self.metas[msg_idx]);
                    let bytes = s.as_bytes();
                    let b_len = i32::try_from(bytes.len())
                        .map_err(|_| "Arrow UTF-8 string exceeds i32 length".to_string())?;
                    for _ in 0..rep {
                        data.extend_from_slice(bytes);
                        cur_off = cur_off.checked_add(b_len).ok_or_else(|| {
                            "Arrow UTF-8 batch exceeds 2 GiB offset limit".to_string()
                        })?;
                        offsets.push(cur_off);
                    }
                }
                cols.push(build_utf8_array(offsets, data, None, 0)?);
            } else if kind.arrow_format() == FORMAT_F64 {
                let mut vals = Vec::with_capacity(total_rows);
                for &(msg_idx, rep) in batch_msgs {
                    vals.resize(vals.len() + rep, kind.extract_f64(&self.metas[msg_idx]));
                }
                cols.push(build_primitive_array(PrimitiveBuf::F64(vals), None, 0)?);
            } else {
                let mut vals = Vec::with_capacity(total_rows);
                let mut validity = ValidityBuilder::new(total_rows);
                for &(msg_idx, rep) in batch_msgs {
                    match kind.extract_i64(&self.metas[msg_idx]) {
                        Some(v) => {
                            validity.push_valid_run(rep);
                            vals.resize(vals.len() + rep, v);
                        }
                        None => {
                            validity.push_null_run(rep);
                            vals.resize(vals.len() + rep, 0i64);
                        }
                    }
                }
                let (bmp, null_count) = validity.finish();
                cols.push(build_primitive_array(
                    PrimitiveBuf::I64(vals),
                    bmp,
                    null_count,
                )?);
            }
        }
        Ok(cols)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared RecordBatch column assembly across single, multi-message, and point-extraction paths"
    )]
    fn assemble_batch(
        &self,
        total_rows: usize,
        msg_col: Vec<i64>,
        pt_col: Vec<i64>,
        coords: Option<(Vec<f64>, Vec<f64>)>,
        meta_runs: &[(usize, usize)],
        values: PrimitiveBuf,
        validity: Option<Vec<u8>>,
        null_count: usize,
    ) -> Result<FfiArrowArray, String> {
        let mut children = Vec::with_capacity(self.schema_cols.len());
        children.push(build_primitive_array(PrimitiveBuf::I64(msg_col), None, 0)?);
        children.push(build_primitive_array(PrimitiveBuf::I64(pt_col), None, 0)?);
        if let Some((lat_col, lon_col)) = coords {
            children.push(build_primitive_array(PrimitiveBuf::F64(lat_col), None, 0)?);
            children.push(build_primitive_array(PrimitiveBuf::F64(lon_col), None, 0)?);
        }
        children.extend(self.build_meta_columns(meta_runs, total_rows)?);
        children.push(build_primitive_array(values, validity, null_count)?);
        build_struct_array(total_rows, children)
    }

    fn next_batch(&mut self) -> Result<Option<FfiArrowArray>, String> {
        if self.cursor >= self.msg_indices.len() {
            return Ok(None);
        }
        let start = self.cursor;
        let end = (start + self.batch_size).min(self.msg_indices.len());
        self.cursor = end;

        let opts = DecodeOptions {
            missing_value: f64::NAN,
            apply_alternative_row_scan: self.apply_alternative_row_scan,
        };

        match self.plan.as_ref() {
            StreamPlan::MultiMessage { include_coords } => {
                let include_coords = *include_coords;
                let batch_len = end - start;
                if batch_len == 1 {
                    let msg_idx = self.msg_indices[start];
                    let file_idx = self.resolve_file_idx(msg_idx);
                    self.file.prefetch_submessage_index(file_idx);
                    let sub = &self.file.submessages()[file_idx];
                    let res = decode_submessage_arrow(
                        self.file.submessage_bytes(file_idx),
                        sub,
                        &self.metas[msg_idx].grid,
                        opts,
                        self.dtype,
                    )
                    .map_err(|e| e.to_string())?;
                    let n_rows = res.n_total;
                    let coords = if include_coords {
                        let (lats, lons) = expand_grid_coords(
                            &mut self.coord_cache,
                            &self.metas[msg_idx],
                            self.apply_alternative_row_scan,
                        )?;
                        if lats.len() != n_rows || lons.len() != n_rows {
                            return Err(format!(
                                "coordinate length ({}) does not match decoded value count ({n_rows})",
                                lats.len()
                            ));
                        }
                        Some((lats.to_vec(), lons.to_vec()))
                    } else {
                        None
                    };
                    let pt_ids: Vec<i64> = (0..n_rows).map(|i| i as i64).collect();
                    return Ok(Some(self.assemble_batch(
                        n_rows,
                        vec![msg_idx as i64; n_rows],
                        pt_ids,
                        coords,
                        &[(msg_idx, n_rows)],
                        compact_into_primitive(res.values),
                        res.validity_bitmap,
                        res.null_count,
                    )?));
                }

                // Multi-message concatenated batch (batch_size > 1)
                let batch_msgs = &self.msg_indices[start..end];
                let decoded_results = decode_submessage_arrow_batch(
                    &self.file,
                    &self.metas,
                    self.orig_indices.as_deref(),
                    batch_msgs,
                    opts,
                    self.dtype,
                )
                .map_err(|e| e.to_string())?;
                let mut total_rows = 0usize;
                for res in &decoded_results {
                    total_rows = total_rows
                        .checked_add(res.n_total)
                        .ok_or_else(|| "RecordBatch row count overflow".to_string())?;
                }

                let mut msg_col = Vec::with_capacity(total_rows);
                let mut pt_col = Vec::with_capacity(total_rows);
                let mut coords = if include_coords {
                    Some((
                        Vec::with_capacity(total_rows),
                        Vec::with_capacity(total_rows),
                    ))
                } else {
                    None
                };
                let mut meta_runs: Vec<(usize, usize)> = Vec::with_capacity(batch_msgs.len());
                let mut validity = ValidityBuilder::new(total_rows);
                let mut values = ValuesBuf::with_capacity(self.dtype, total_rows);

                for (&msg_idx, res) in batch_msgs.iter().zip(decoded_results) {
                    let n = res.n_total;
                    msg_col.resize(msg_col.len() + n, msg_idx as i64);
                    pt_col.extend((0..n).map(|i| i as i64));
                    meta_runs.push((msg_idx, n));
                    if let Some((lat_col, lon_col)) = coords.as_mut() {
                        let (lats, lons) = expand_grid_coords(
                            &mut self.coord_cache,
                            &self.metas[msg_idx],
                            self.apply_alternative_row_scan,
                        )?;
                        if lats.len() != n || lons.len() != n {
                            return Err(format!(
                                "coordinate length ({}) does not match decoded value count ({n})",
                                lats.len()
                            ));
                        }
                        lat_col.extend_from_slice(lats);
                        lon_col.extend_from_slice(lons);
                    }
                    validity.push_source_bitmap(res.validity_bitmap.as_deref(), n, res.null_count);
                    values.extend_from_compact(&res.values);
                }

                let (bmp, total_nulls) = validity.finish();
                Ok(Some(self.assemble_batch(
                    total_rows,
                    msg_col,
                    pt_col,
                    coords,
                    &meta_runs,
                    values.into_primitive(),
                    bmp,
                    total_nulls,
                )?))
            }
            StreamPlan::PointExtraction {
                flat_indices,
                ranges,
                gather_map,
                latitudes,
                longitudes,
            } => {
                let batch_len = end - start;
                let n_pts = flat_indices.len();
                let total_rows = batch_len
                    .checked_mul(n_pts)
                    .ok_or_else(|| "point extraction batch row count overflow".to_string())?;
                let mut msg_col = Vec::with_capacity(total_rows);
                let mut pt_col = Vec::with_capacity(total_rows);
                let has_coords = latitudes.is_some() && longitudes.is_some();
                let mut coords = if has_coords {
                    Some((
                        Vec::with_capacity(total_rows),
                        Vec::with_capacity(total_rows),
                    ))
                } else {
                    None
                };
                let mut meta_runs: Vec<(usize, usize)> = Vec::with_capacity(batch_len);
                let mut values = ValuesBuf::with_capacity(self.dtype, total_rows);
                let mut validity = ValidityBuilder::new(total_rows);

                let mut append_decoded = |msg_idx: usize, res: ArrowDecodeResult| {
                    msg_col.resize(msg_col.len() + n_pts, msg_idx as i64);
                    pt_col.extend(flat_indices.iter().map(|&p| p as i64));
                    if let (Some((lat_col, lon_col)), Some(lats), Some(lons)) =
                        (coords.as_mut(), latitudes.as_ref(), longitudes.as_ref())
                    {
                        lat_col.extend_from_slice(lats);
                        lon_col.extend_from_slice(lons);
                    }
                    meta_runs.push((msg_idx, n_pts));
                    values.gather_from_compact(&res.values, gather_map);
                    validity.push_gathered_bitmap(res.validity_bitmap.as_deref(), gather_map);
                };

                if batch_len == 1 {
                    let msg_idx = self.msg_indices[start];
                    let file_idx = self.resolve_file_idx(msg_idx);
                    let jump_plan = self.get_or_build_plan(msg_idx).map_err(|e| e.to_string())?;
                    let sub = &self.file.submessages()[file_idx];
                    let res = decode_grib_ranges_arrow(
                        self.file.submessage_bytes(file_idx),
                        sub,
                        &self.metas[msg_idx].grid,
                        Some(jump_plan),
                        opts,
                        ranges,
                        self.dtype,
                    )
                    .map_err(|e| e.to_string())?;
                    append_decoded(msg_idx, res);
                } else {
                    let batch_msgs = &self.msg_indices[start..end];
                    let decoded_results = decode_grib_ranges_arrow_batch(
                        &self.file,
                        &self.metas,
                        self.orig_indices.as_deref(),
                        &self.jump_plans,
                        batch_msgs,
                        opts,
                        ranges,
                        self.dtype,
                    )
                    .map_err(|e| e.to_string())?;
                    for (&msg_idx, res) in batch_msgs.iter().zip(decoded_results) {
                        append_decoded(msg_idx, res);
                    }
                }

                let (bmp, total_nulls) = validity.finish();
                Ok(Some(self.assemble_batch(
                    total_rows,
                    msg_col,
                    pt_col,
                    coords,
                    &meta_runs,
                    values.into_primitive(),
                    bmp,
                    total_nulls,
                )?))
            }
        }
    }
}

impl Drop for ArrowStreamPrivateData {
    fn drop(&mut self) {
        LIVE_ARROW_STREAM_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn stream_get_schema(
    stream: *mut FfiArrowArrayStream,
    out: *mut FfiArrowSchema,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return ERRNO_EINVAL;
    }
    // SAFETY: `stream` and `out` are valid pointers supplied by the Arrow C Stream consumer.
    unsafe {
        let priv_ptr = (*stream).private_data.cast::<ArrowStreamPrivateData>();
        if priv_ptr.is_null() {
            return ERRNO_EINVAL;
        }
        let state = &mut *priv_ptr;
        match build_struct_schema(&state.schema_cols) {
            Ok(schema) => {
                ptr::write(out, schema);
                0
            }
            Err(err) => {
                (*out).release = None;
                state.set_error(err)
            }
        }
    }
}

unsafe extern "C" fn stream_get_next(
    stream: *mut FfiArrowArrayStream,
    out: *mut FfiArrowArray,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return ERRNO_EINVAL;
    }
    // SAFETY: `stream` and `out` are valid pointers supplied by the Arrow C Stream consumer.
    unsafe {
        let priv_ptr = (*stream).private_data.cast::<ArrowStreamPrivateData>();
        if priv_ptr.is_null() {
            return ERRNO_EINVAL;
        }
        let state = &mut *priv_ptr;
        match state.next_batch() {
            Ok(Some(batch)) => {
                ptr::write(out, batch);
                0
            }
            Ok(None) => {
                ptr::write(
                    out,
                    FfiArrowArray {
                        length: 0,
                        null_count: 0,
                        offset: 0,
                        n_buffers: 0,
                        n_children: 0,
                        buffers: ptr::null_mut(),
                        children: ptr::null_mut(),
                        dictionary: ptr::null_mut(),
                        release: None,
                        private_data: ptr::null_mut(),
                    },
                );
                0
            }
            Err(err) => {
                (*out).release = None;
                state.set_error(err)
            }
        }
    }
}

unsafe extern "C" fn stream_get_last_error(stream: *mut FfiArrowArrayStream) -> *const c_char {
    if stream.is_null() {
        return ptr::null();
    }
    // SAFETY: `stream` is valid; `last_error` CString remains alive until next call or release.
    unsafe {
        let priv_ptr = (*stream).private_data.cast::<ArrowStreamPrivateData>();
        if priv_ptr.is_null() {
            return ptr::null();
        }
        match (*priv_ptr).last_error.as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        }
    }
}

unsafe extern "C" fn release_arrow_stream(stream: *mut FfiArrowArrayStream) {
    if stream.is_null() {
        return;
    }
    // SAFETY: `stream` is valid; `private_data` was allocated via `Box::into_raw` and freed once.
    unsafe {
        let priv_ptr = (*stream).private_data.cast::<ArrowStreamPrivateData>();
        if !priv_ptr.is_null() {
            drop(Box::from_raw(priv_ptr));
            (*stream).private_data = ptr::null_mut();
        }
        (*stream).get_schema = None;
        (*stream).get_next = None;
        (*stream).get_last_error = None;
        (*stream).release = None;
    }
}

fn build_schema_columns(
    plan: &StreamPlan,
    meta_cols: &[MetaColumnKind],
    dtype: CompactDtype,
) -> Vec<(&'static CStr, &'static CStr, bool)> {
    let has_coords = match plan {
        StreamPlan::MultiMessage { include_coords } => *include_coords,
        StreamPlan::PointExtraction {
            latitudes,
            longitudes,
            ..
        } => latitudes.is_some() && longitudes.is_some(),
    };
    let mut cols = Vec::with_capacity(3 + usize::from(has_coords) * 2 + meta_cols.len());
    cols.push((c"msg_index", FORMAT_I64, false));
    cols.push((c"point_index", FORMAT_I64, false));
    if has_coords {
        cols.push((c"latitude", FORMAT_F64, false));
        cols.push((c"longitude", FORMAT_F64, false));
    }
    for &kind in meta_cols {
        let nullable = matches!(kind, MetaColumnKind::Step | MetaColumnKind::Number);
        cols.push((kind.col_name_cstr(), kind.arrow_format(), nullable));
    }
    let val_fmt = match dtype {
        CompactDtype::F32 => FORMAT_F32,
        CompactDtype::F64 => FORMAT_F64,
    };
    cols.push((c"value", val_fmt, true));
    cols
}

/// Pure-Rust streaming Arrow RecordBatch exporter implementing `__arrow_c_stream__`
/// and `__arrow_c_schema__` with zero `arrow-rs` dependency.
#[pyclass(name = "GribArrowStream", module = "gribx._gribx_rs", frozen)]
pub struct GribArrowStream {
    file: Arc<GribFile>,
    metas: Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<Arc<[usize]>>,
    jump_plans: Arc<Vec<OnceLock<Arc<JumpPlan>>>>,
    msg_indices: Arc<Vec<usize>>,
    meta_cols: Arc<Vec<MetaColumnKind>>,
    dtype: CompactDtype,
    apply_alternative_row_scan: bool,
    batch_size: usize,
    plan: Arc<StreamPlan>,
    schema_cols: Vec<(&'static CStr, &'static CStr, bool)>,
}

impl GribArrowStream {
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs immutable Arrow C Stream descriptor over shared GribIndex state"
    )]
    pub(crate) fn new(
        file: Arc<GribFile>,
        metas: Arc<Vec<SubmessageMeta>>,
        orig_indices: Option<Arc<[usize]>>,
        jump_plans: Arc<Vec<OnceLock<Arc<JumpPlan>>>>,
        msg_indices: Vec<usize>,
        meta_cols: Vec<MetaColumnKind>,
        dtype: CompactDtype,
        apply_alternative_row_scan: bool,
        batch_size: usize,
        plan: StreamPlan,
    ) -> PyResult<Self> {
        if batch_size == 0 {
            return Err(PyValueError::new_err("batch_size must be >= 1"));
        }
        let schema_cols = build_schema_columns(&plan, &meta_cols, dtype);
        Ok(Self {
            file,
            metas,
            orig_indices,
            jump_plans,
            msg_indices: Arc::new(msg_indices),
            meta_cols: Arc::new(meta_cols),
            dtype,
            apply_alternative_row_scan,
            batch_size,
            plan: Arc::new(plan),
            schema_cols,
        })
    }
}

#[pymethods]
impl GribArrowStream {
    #[getter]
    fn schema_names(&self) -> Vec<&'static str> {
        self.schema_cols
            .iter()
            .map(|(n, _, _)| n.to_str().unwrap_or(""))
            .collect()
    }

    #[getter]
    fn column_formats(&self) -> Vec<&'static str> {
        self.schema_cols
            .iter()
            .map(|(_, f, _)| f.to_str().unwrap_or(""))
            .collect()
    }

    #[getter]
    fn num_batches(&self) -> usize {
        match self.plan.as_ref() {
            StreamPlan::PointExtraction { flat_indices, .. } if flat_indices.is_empty() => 0,
            _ => self.msg_indices.len().div_ceil(self.batch_size),
        }
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        match self.dtype {
            CompactDtype::F32 => "float32",
            CompactDtype::F64 => "float64",
        }
    }

    /// Export the top-level RecordBatch struct `ArrowSchema` PyCapsule (`"arrow_schema"`).
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        let schema = build_struct_schema(&self.schema_cols).map_err(PyValueError::new_err)?;
        PyCapsule::new_with_value(py, schema, ARROW_SCHEMA_CAPSULE_NAME)
    }

    /// Export a lazy `ArrowArrayStream` PyCapsule (`"arrow_array_stream"`) consumable by
    /// `pyarrow.RecordBatchReader.from_stream`, `polars.from_arrow`, and DuckDB.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        if let Some(req) = requested_schema {
            let (req_schema, req_fmt) = inspect_requested_schema(req)?;
            if req_fmt != "+s"
                || !req_schema.dictionary.is_null()
                || usize::try_from(req_schema.n_children).ok() != Some(self.schema_cols.len())
            {
                return Err(PyNotImplementedError::new_err(
                    "GribArrowStream does not support casting to an incompatible requested_schema",
                ));
            }
            if !self.schema_cols.is_empty() {
                if req_schema.children.is_null() {
                    return Err(PyValueError::new_err(
                        "requested_schema struct has null children array",
                    ));
                }
                for (idx, &(exp_name, exp_fmt, _)) in self.schema_cols.iter().enumerate() {
                    // SAFETY: `idx < req_schema.n_children` and `req_schema.children` is non-null.
                    let child_ptr = unsafe { *req_schema.children.add(idx) };
                    if child_ptr.is_null() {
                        return Err(PyValueError::new_err(
                            "requested_schema child pointer is null",
                        ));
                    }
                    // SAFETY: `child_ptr` is a valid non-null child `FfiArrowSchema`.
                    let child = unsafe { &*child_ptr };
                    if child.release.is_none() || child.format.is_null() {
                        return Err(PyValueError::new_err(
                            "requested_schema child is released or missing format",
                        ));
                    }
                    if child.n_children != 0 || !child.dictionary.is_null() {
                        return Err(PyNotImplementedError::new_err(
                            "GribArrowStream does not support casting to an incompatible requested_schema",
                        ));
                    }
                    // SAFETY: `child.format` is a NUL-terminated C string.
                    let child_fmt = unsafe { CStr::from_ptr(child.format) };
                    let child_name = if child.name.is_null() {
                        ""
                    } else {
                        // SAFETY: `child.name` is a NUL-terminated C string when non-null.
                        unsafe { CStr::from_ptr(child.name) }
                            .to_str()
                            .map_err(|_| {
                                PyValueError::new_err(
                                    "invalid UTF-8 in requested ArrowSchema child name",
                                )
                            })?
                    };
                    let exp_name_str = exp_name.to_str().unwrap_or("");
                    if child_fmt != exp_fmt
                        || (!child_name.is_empty() && child_name != exp_name_str)
                    {
                        return Err(PyNotImplementedError::new_err(
                            "GribArrowStream does not support casting to an incompatible requested_schema",
                        ));
                    }
                }
            }
        }

        let effective_msgs = match self.plan.as_ref() {
            StreamPlan::PointExtraction { flat_indices, .. } if flat_indices.is_empty() => {
                Arc::new(Vec::new())
            }
            _ => Arc::clone(&self.msg_indices),
        };
        LIVE_ARROW_STREAM_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        let priv_data = Box::new(ArrowStreamPrivateData {
            file: Arc::clone(&self.file),
            metas: Arc::clone(&self.metas),
            orig_indices: self.orig_indices.as_ref().map(Arc::clone),
            jump_plans: Arc::clone(&self.jump_plans),
            msg_indices: effective_msgs,
            meta_cols: Arc::clone(&self.meta_cols),
            dtype: self.dtype,
            apply_alternative_row_scan: self.apply_alternative_row_scan,
            batch_size: self.batch_size,
            plan: Arc::clone(&self.plan),
            schema_cols: self.schema_cols.clone(),
            cursor: 0,
            coord_cache: None,
            last_error: None,
        });
        let ffi_stream = FfiArrowArrayStream {
            get_schema: Some(stream_get_schema),
            get_next: Some(stream_get_next),
            get_last_error: Some(stream_get_last_error),
            release: Some(release_arrow_stream),
            private_data: Box::into_raw(priv_data).cast::<c_void>(),
        };
        PyCapsule::new_with_value(py, ffi_stream, ARROW_ARRAY_STREAM_CAPSULE_NAME)
    }

    fn __repr__(&self) -> String {
        format!(
            "GribArrowStream(columns={:?}, num_batches={}, dtype={:?})",
            self.schema_names(),
            self.num_batches(),
            self.dtype()
        )
    }
}

/// Return the number of live Arrow C Stream / struct schema / batch contexts (for leak verification).
#[pyfunction]
fn arrow_live_stream_count() -> usize {
    LIVE_ARROW_STREAM_CONTEXTS.load(Ordering::Relaxed)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GribArrowArray>()?;
    m.add_class::<GribArrowStream>()?;
    m.add_function(wrap_pyfunction!(arrow_live_stream_count, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_aligned_empty_primitive<T>(buf: PrimitiveBuf) {
        let ptr = buf.data_ptr();
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % std::mem::align_of::<T>(), 0);

        let Ok(mut arr) = build_primitive_array(buf, None, 0) else {
            assert!(false, "build_primitive_array failed for empty buffer");
            return;
        };
        assert_eq!(arr.length, 0);
        assert_eq!(arr.n_buffers, 2);
        // SAFETY: `arr.buffers` points to `[validity_ptr, data_ptr]` owned by `arr.private_data`.
        let data_ptr = unsafe { *arr.buffers.add(1) };
        assert!(!data_ptr.is_null());
        assert_eq!((data_ptr as usize) % std::mem::align_of::<T>(), 0);
        if let Some(release) = arr.release {
            // SAFETY: `arr` was produced by `build_primitive_array` and has not been released yet.
            unsafe { release(&mut arr) };
        }
    }

    #[test]
    fn empty_sentinel_and_buffers_respect_type_alignment() {
        let sentinel = empty_sentinel_ptr() as usize;
        assert_ne!(sentinel, 0);
        assert_eq!(sentinel % 64, 0);

        assert_eq!(
            (non_null_data_ptr::<u8>(&[]) as usize) % std::mem::align_of::<u8>(),
            0
        );
        assert_eq!(
            (non_null_data_ptr::<i32>(&[]) as usize) % std::mem::align_of::<i32>(),
            0
        );
        assert_eq!(
            (non_null_data_ptr::<i64>(&[]) as usize) % std::mem::align_of::<i64>(),
            0
        );
        assert_eq!(
            (non_null_data_ptr::<f32>(&[]) as usize) % std::mem::align_of::<f32>(),
            0
        );
        assert_eq!(
            (non_null_data_ptr::<f64>(&[]) as usize) % std::mem::align_of::<f64>(),
            0
        );

        assert_aligned_empty_primitive::<i64>(PrimitiveBuf::I64(Vec::new()));
        assert_aligned_empty_primitive::<f32>(PrimitiveBuf::F32(Vec::new()));
        assert_aligned_empty_primitive::<f64>(PrimitiveBuf::F64(Vec::new()));

        let Ok(mut utf8_empty) = build_utf8_array(Vec::new(), Vec::new(), None, 0) else {
            assert!(false, "build_utf8_array failed for empty offsets");
            return;
        };
        assert_eq!(utf8_empty.length, 0);
        assert_eq!(utf8_empty.n_buffers, 3);
        // SAFETY: `utf8_empty.buffers` points to `[validity_ptr, offsets_ptr, data_ptr]`.
        let (offsets_ptr, data_ptr) =
            unsafe { (*utf8_empty.buffers.add(1), *utf8_empty.buffers.add(2)) };
        assert!(!offsets_ptr.is_null());
        assert!(!data_ptr.is_null());
        assert_eq!((offsets_ptr as usize) % std::mem::align_of::<i32>(), 0);
        assert_eq!((data_ptr as usize) % std::mem::align_of::<u8>(), 0);
        if let Some(release) = utf8_empty.release {
            // SAFETY: `utf8_empty` was produced by `build_utf8_array` and has not been released yet.
            unsafe { release(&mut utf8_empty) };
        }
    }
}
