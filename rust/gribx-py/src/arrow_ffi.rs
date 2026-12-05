//! Pure-Rust Arrow C Data Interface (`__arrow_c_schema__` / `__arrow_c_array__`)
//! implementation using `#[repr(C)]` FFI structs, `unsafe extern "C" fn` release
//! callbacks, and `pyo3::types::PyCapsule` with zero external Arrow/C dependencies.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyDict};

use gribx_core::{ArrowDecodeResult, CompactValues};

const ARROW_FLAG_NULLABLE: i64 = 2;
const ARROW_SCHEMA_CAPSULE_NAME: &CStr = c"arrow_schema";
const ARROW_ARRAY_CAPSULE_NAME: &CStr = c"arrow_array";
const FORMAT_F32: &CStr = c"f";
const FORMAT_F64: &CStr = c"g";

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

        let cap = req.cast::<PyCapsule>().map_err(|_| {
            PyValueError::new_err("requested_schema must be an arrow_schema PyCapsule")
        })?;
        let ptr = cap
            .pointer_checked(Some(ARROW_SCHEMA_CAPSULE_NAME))?
            .cast::<FfiArrowSchema>();
        // SAFETY: `pointer_checked` verified the capsule name `"arrow_schema"` and non-null ptr.
        let req_schema = unsafe { ptr.as_ref() };
        if req_schema.release.is_none() || req_schema.format.is_null() {
            return Err(PyValueError::new_err(
                "requested_schema capsule is released or missing format",
            ));
        }
        // SAFETY: ArrowSchema.format is a NUL-terminated C string.
        let req_fmt = unsafe { CStr::from_ptr(req_schema.format) }
            .to_str()
            .map_err(|_| PyValueError::new_err("invalid UTF-8 in requested ArrowSchema.format"))?;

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
