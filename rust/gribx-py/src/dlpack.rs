//! Pure-Rust DLPack v1.0 (`DLManagedTensorVersioned`) and legacy (`DLManagedTensor`)
//! zero-copy tensor exporter with PEP 3118 buffer protocol support.
//!
//! Zero external C dependencies and zero mandatory ML framework dependencies.

use std::borrow::Cow;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use gribx_core::grids_ext::ExtendedGridInfo;
use gribx_core::{
    decode_batch_f32_file, decode_batch_f64_file, decode_batch_narrow_u16_file, decode_submessage,
    decode_submessage_narrow_u16, DecodeOptions, GribFile, GridInfo, NarrowFloatKind, OutputSlice,
    SubmessageMeta,
};
use pyo3::exceptions::{PyBufferError, PyIndexError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyString};

use crate::decode_err_to_py;
use crate::ffi::{detach_scoped, detach_serial};

/// DLPack ABI major version emitted for versioned capsules.
pub(crate) const DLPACK_MAJOR_VERSION: i32 = 1;
/// DLPack ABI minor version emitted for versioned capsules.
pub(crate) const DLPACK_MINOR_VERSION: i32 = 0;

/// DLPack device code for host CPU memory (`kDLCPU`).
const K_DL_CPU: i32 = 1;
/// DLPack dtype code for IEEE floating-point (`kDLFloat`).
const K_DL_FLOAT: u8 = 2;
/// DLPack dtype code for Brain Floating Point (`kDLBfloat`).
const K_DL_BFLOAT: u8 = 4;

/// DLPack v1.0 tensor flag indicating read-only backing storage.
const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
/// DLPack v1.0 tensor flag indicating a fresh copy was made on export.
const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

const DLPACK_CAPSULE_NAME: &CStr = c"dltensor";
const DLPACK_VERSIONED_CAPSULE_NAME: &CStr = c"dltensor_versioned";

static LIVE_MANAGED_CONTEXTS: AtomicUsize = AtomicUsize::new(0);

/// DLPack ABI version pair.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLPackVersion {
    major: i32,
    minor: i32,
}

/// DLPack device descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLDevice {
    device_type: i32,
    device_id: i32,
}

/// DLPack element dtype descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DLDataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

/// DLPack tensor descriptor (strides are in elements, not bytes).
#[repr(C)]
struct DLTensor {
    data: *mut c_void,
    device: DLDevice,
    ndim: i32,
    dtype: DLDataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

/// Legacy unversioned DLPack managed tensor (`"dltensor"` capsule).
#[repr(C)]
struct DLManagedTensor {
    dl_tensor: DLTensor,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
}

/// DLPack v1.0 versioned managed tensor (`"dltensor_versioned"` capsule).
#[repr(C)]
struct DLManagedTensorVersioned {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    flags: u64,
    dl_tensor: DLTensor,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<DLPackVersion>() == 8);
    assert!(std::mem::size_of::<DLDevice>() == 8);
    assert!(std::mem::size_of::<DLDataType>() == 4);
    assert!(std::mem::size_of::<DLTensor>() == 48);
    assert!(std::mem::size_of::<DLManagedTensor>() == 64);
    assert!(std::mem::size_of::<DLManagedTensorVersioned>() == 80);
};

/// Supported DLPack element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DlpackDtype {
    F16,
    Bf16,
    F32,
    F64,
}

fn parse_dlpack_dtype(raw: &str) -> PyResult<DlpackDtype> {
    match raw.to_ascii_lowercase().as_str() {
        "float16" | "f16" | "half" => Ok(DlpackDtype::F16),
        "bfloat16" | "bf16" => Ok(DlpackDtype::Bf16),
        "float32" | "f32" => Ok(DlpackDtype::F32),
        "float64" | "f64" => Ok(DlpackDtype::F64),
        _ => Err(PyValueError::new_err(format!(
            "unsupported dtype '{raw}', expected 'float16', 'bfloat16', 'float32', or 'float64'"
        ))),
    }
}

/// Typed contiguous backing storage for decoded GRIB float tensors.
enum TensorStorage {
    F16(Box<[u16]>),
    Bf16(Box<[u16]>),
    F32(Box<[f32]>),
    F64(Box<[f64]>),
}

impl TensorStorage {
    #[inline]
    fn empty(dtype: DlpackDtype) -> Self {
        match dtype {
            DlpackDtype::F16 => Self::F16(Box::new([])),
            DlpackDtype::Bf16 => Self::Bf16(Box::new([])),
            DlpackDtype::F32 => Self::F32(Box::new([])),
            DlpackDtype::F64 => Self::F64(Box::new([])),
        }
    }

    #[inline]
    fn clone_box(&self) -> Self {
        match self {
            Self::F16(s) => Self::F16(s.to_vec().into_boxed_slice()),
            Self::Bf16(s) => Self::Bf16(s.to_vec().into_boxed_slice()),
            Self::F32(s) => Self::F32(s.to_vec().into_boxed_slice()),
            Self::F64(s) => Self::F64(s.to_vec().into_boxed_slice()),
        }
    }

    #[inline]
    fn dl_dtype(&self) -> DLDataType {
        match self {
            Self::F16(_) => DLDataType {
                code: K_DL_FLOAT,
                bits: 16,
                lanes: 1,
            },
            Self::Bf16(_) => DLDataType {
                code: K_DL_BFLOAT,
                bits: 16,
                lanes: 1,
            },
            Self::F32(_) => DLDataType {
                code: K_DL_FLOAT,
                bits: 32,
                lanes: 1,
            },
            Self::F64(_) => DLDataType {
                code: K_DL_FLOAT,
                bits: 64,
                lanes: 1,
            },
        }
    }

    #[inline]
    fn dtype_name(&self) -> &'static str {
        match self {
            Self::F16(_) => "float16",
            Self::Bf16(_) => "bfloat16",
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
        }
    }

    #[inline]
    fn pep3118_format(&self) -> Option<&'static CStr> {
        match self {
            Self::F16(_) => Some(c"e"),
            Self::Bf16(_) => None,
            Self::F32(_) => Some(c"f"),
            Self::F64(_) => Some(c"d"),
        }
    }

    #[inline]
    fn itemsize(&self) -> usize {
        match self {
            Self::F16(_) | Self::Bf16(_) => 2,
            Self::F32(_) => 4,
            Self::F64(_) => 8,
        }
    }

    #[inline]
    fn base_ptr(&self) -> *const c_void {
        match self {
            Self::F16(s) | Self::Bf16(s) => s.as_ptr().cast::<c_void>(),
            Self::F32(s) => s.as_ptr().cast::<c_void>(),
            Self::F64(s) => s.as_ptr().cast::<c_void>(),
        }
    }
}

enum BufferOwner {
    Unique(TensorStorage),
    Shared(Arc<TensorStorage>),
}

impl BufferOwner {
    #[inline]
    fn base_ptr(&self) -> *mut c_void {
        match self {
            Self::Unique(s) => s.base_ptr().cast_mut(),
            Self::Shared(s) => s.base_ptr().cast_mut(),
        }
    }

    #[inline]
    fn dl_dtype(&self) -> DLDataType {
        match self {
            Self::Unique(s) => s.dl_dtype(),
            Self::Shared(s) => s.dl_dtype(),
        }
    }
}

struct ManagerCtx {
    _owner: BufferOwner,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
}

impl ManagerCtx {
    fn new(owner: BufferOwner, shape: Box<[i64]>, strides: Box<[i64]>) -> Box<Self> {
        LIVE_MANAGED_CONTEXTS.fetch_add(1, Ordering::Relaxed);
        Box::new(Self {
            _owner: owner,
            shape,
            strides,
        })
    }
}

impl Drop for ManagerCtx {
    fn drop(&mut self) {
        LIVE_MANAGED_CONTEXTS.fetch_sub(1, Ordering::Relaxed);
    }
}

unsafe extern "C" fn delete_managed_versioned(self_ptr: *mut DLManagedTensorVersioned) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created via `Box::into_raw` in `build_dlpack_capsule` and is
    // freed exactly once either by the consuming framework or by the unconsumed capsule destructor.
    let managed = unsafe { Box::from_raw(self_ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw` from `ManagerCtx::new` and is
        // uniquely owned by `managed`.
        let _ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<ManagerCtx>()) };
    }
}

unsafe extern "C" fn delete_managed_legacy(self_ptr: *mut DLManagedTensor) {
    if self_ptr.is_null() {
        return;
    }
    // SAFETY: `self_ptr` was created via `Box::into_raw` in `build_dlpack_capsule` and is
    // freed exactly once either by the consuming framework or by the unconsumed capsule destructor.
    let managed = unsafe { Box::from_raw(self_ptr) };
    if !managed.manager_ctx.is_null() {
        // SAFETY: `manager_ctx` was created via `Box::into_raw` from `ManagerCtx::new` and is
        // uniquely owned by `managed`.
        let _ctx = unsafe { Box::from_raw(managed.manager_ctx.cast::<ManagerCtx>()) };
    }
}

unsafe fn capsule_matches_name(capsule: *mut ffi::PyObject, expected: &CStr) -> bool {
    if capsule.is_null() {
        return false;
    }
    // SAFETY: `capsule` is a live `PyCapsule` passed by CPython during capsule finalization.
    let name_ptr = unsafe { ffi::PyCapsule_GetName(capsule) };
    if name_ptr.is_null() {
        // SAFETY: Clear any Python error set by `PyCapsule_GetName` when name lookup fails.
        unsafe { ffi::PyErr_Clear() };
        return false;
    }
    // SAFETY: `PyCapsule_GetName` returns a NUL-terminated C string owned by the capsule.
    unsafe { CStr::from_ptr(name_ptr) == expected }
}

unsafe extern "C" fn versioned_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: `capsule` is a valid `PyCapsule` finalized by CPython; we only invoke `deleter`
    // if the capsule name is still `"dltensor_versioned"` (unconsumed).
    if unsafe { capsule_matches_name(capsule, DLPACK_VERSIONED_CAPSULE_NAME) } {
        // SAFETY: name was verified to match `DLPACK_VERSIONED_CAPSULE_NAME`, so the pointer
        // belongs to a `Box<DLManagedTensorVersioned>` allocated by `build_dlpack_capsule`.
        let ptr =
            unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_VERSIONED_CAPSULE_NAME.as_ptr()) }
                .cast::<DLManagedTensorVersioned>();
        if ptr.is_null() {
            // SAFETY: Clear any error set when pointer lookup fails on an invalid/consumed capsule.
            unsafe { ffi::PyErr_Clear() };
            return;
        }
        // SAFETY: `ptr` is non-null and points to a valid unconsumed `DLManagedTensorVersioned`.
        if let Some(deleter) = unsafe { (*ptr).deleter } {
            // SAFETY: transferring final ownership of unconsumed managed tensor to `deleter`.
            unsafe { deleter(ptr) };
        }
    }
}

unsafe extern "C" fn legacy_capsule_destructor(capsule: *mut ffi::PyObject) {
    // SAFETY: `capsule` is a valid `PyCapsule` finalized by CPython; we only invoke `deleter`
    // if the capsule name is still `"dltensor"` (unconsumed).
    if unsafe { capsule_matches_name(capsule, DLPACK_CAPSULE_NAME) } {
        // SAFETY: name was verified to match `DLPACK_CAPSULE_NAME`, so the pointer belongs to
        // a `Box<DLManagedTensor>` allocated by `build_dlpack_capsule`.
        let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, DLPACK_CAPSULE_NAME.as_ptr()) }
            .cast::<DLManagedTensor>();
        if ptr.is_null() {
            // SAFETY: Clear any error set when pointer lookup fails on an invalid/consumed capsule.
            unsafe { ffi::PyErr_Clear() };
            return;
        }
        // SAFETY: `ptr` is non-null and points to a valid unconsumed `DLManagedTensor`.
        if let Some(deleter) = unsafe { (*ptr).deleter } {
            // SAFETY: transferring final ownership of unconsumed managed tensor to `deleter`.
            unsafe { deleter(ptr) };
        }
    }
}

unsafe extern "C" fn free_versioned_on_err(ptr: *mut c_void) {
    // SAFETY: called only on `PyCapsule_New` failure with the raw `DLManagedTensorVersioned`.
    unsafe { delete_managed_versioned(ptr.cast::<DLManagedTensorVersioned>()) };
}

unsafe extern "C" fn free_legacy_on_err(ptr: *mut c_void) {
    // SAFETY: called only on `PyCapsule_New` failure with the raw `DLManagedTensor`.
    unsafe { delete_managed_legacy(ptr.cast::<DLManagedTensor>()) };
}

fn contiguous_strides(shape: &[i64]) -> Vec<i64> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![0i64; shape.len()];
    let mut running = 1i64;
    for idx in (0..shape.len()).rev() {
        strides[idx] = running;
        running = running.saturating_mul(shape[idx]);
    }
    strides
}

fn build_dl_tensor(ctx: &mut ManagerCtx) -> PyResult<DLTensor> {
    let ndim = i32::try_from(ctx.shape.len())
        .map_err(|_| PyValueError::new_err("tensor rank exceeds i32"))?;
    let (shape_ptr, strides_ptr) = if ctx.shape.is_empty() {
        (ptr::null_mut(), ptr::null_mut())
    } else {
        (ctx.shape.as_mut_ptr(), ctx.strides.as_mut_ptr())
    };
    Ok(DLTensor {
        data: ctx._owner.base_ptr(),
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: ctx._owner.dl_dtype(),
        shape: shape_ptr,
        strides: strides_ptr,
        byte_offset: 0,
    })
}

fn wrap_capsule(
    py: Python<'_>,
    ptr: *mut c_void,
    name: &'static CStr,
    destructor: ffi::PyCapsule_Destructor,
    on_failure: unsafe extern "C" fn(*mut c_void),
) -> PyResult<Py<PyAny>> {
    // SAFETY: `name` is a `'static` NUL-terminated C string, `ptr` is a valid heap allocation
    // owned by the capsule, and `destructor` safely releases it if unconsumed.
    let cap_ptr = unsafe { ffi::PyCapsule_New(ptr, name.as_ptr(), Some(destructor)) };
    if cap_ptr.is_null() {
        // SAFETY: capsule creation failed, so ownership of `ptr` remains here and must be freed.
        unsafe { on_failure(ptr) };
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `cap_ptr` is a newly owned Python reference returned by `PyCapsule_New`.
    Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) }.unbind())
}

fn build_dlpack_capsule(
    py: Python<'_>,
    owner: BufferOwner,
    shape: Box<[i64]>,
    strides: Box<[i64]>,
    use_versioned: bool,
    flags: u64,
) -> PyResult<Py<PyAny>> {
    let mut ctx = ManagerCtx::new(owner, shape, strides);
    let dl_tensor = build_dl_tensor(&mut ctx)?;
    let ctx_raw = Box::into_raw(ctx).cast::<c_void>();
    if use_versioned {
        let managed = Box::new(DLManagedTensorVersioned {
            version: DLPackVersion {
                major: DLPACK_MAJOR_VERSION,
                minor: DLPACK_MINOR_VERSION,
            },
            manager_ctx: ctx_raw,
            deleter: Some(delete_managed_versioned),
            flags,
            dl_tensor,
        });
        wrap_capsule(
            py,
            Box::into_raw(managed).cast::<c_void>(),
            DLPACK_VERSIONED_CAPSULE_NAME,
            versioned_capsule_destructor,
            free_versioned_on_err,
        )
    } else {
        let managed = Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: ctx_raw,
            deleter: Some(delete_managed_legacy),
        });
        wrap_capsule(
            py,
            Box::into_raw(managed).cast::<c_void>(),
            DLPACK_CAPSULE_NAME,
            legacy_capsule_destructor,
            free_legacy_on_err,
        )
    }
}

type BufMeta = (Box<[ffi::Py_ssize_t]>, Box<[ffi::Py_ssize_t]>);

fn build_buf_meta(shape: &[i64], elem_strides: &[i64], itemsize: usize) -> PyResult<BufMeta> {
    let b_shape: Vec<ffi::Py_ssize_t> = shape
        .iter()
        .map(|&d| ffi::Py_ssize_t::try_from(d))
        .collect::<Result<_, _>>()
        .map_err(|_| PyValueError::new_err("shape exceeds Py_ssize_t"))?;
    let item = ffi::Py_ssize_t::try_from(itemsize)
        .map_err(|_| PyValueError::new_err("itemsize exceeds Py_ssize_t"))?;
    let b_strides: Vec<ffi::Py_ssize_t> = elem_strides
        .iter()
        .map(|&s| {
            ffi::Py_ssize_t::try_from(s)
                .ok()
                .and_then(|v| v.checked_mul(item))
                .ok_or_else(|| PyValueError::new_err("byte stride overflows Py_ssize_t"))
        })
        .collect::<PyResult<_>>()?;
    Ok((b_shape.into_boxed_slice(), b_strides.into_boxed_slice()))
}

fn is_f_contiguous_c_shape(shape: &[i64]) -> bool {
    let mut non_unit_dims = 0usize;
    for &d in shape {
        if d == 0 {
            return true;
        }
        if d > 1 {
            non_unit_dims += 1;
            if non_unit_dims >= 2 {
                return false;
            }
        }
    }
    true
}

fn compute_elem_count(shape: &[i64]) -> usize {
    shape.iter().fold(1usize, |acc, &d| {
        acc.saturating_mul(usize::try_from(d).unwrap_or(0))
    })
}

fn validate_dlpack_args(
    stream: Option<&Bound<'_, PyAny>>,
    max_version: Option<(i32, i32)>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<bool> {
    if let Some(s) = stream {
        if !s.is_none() {
            return Err(PyValueError::new_err(
                "CPU DLPack export requires stream=None",
            ));
        }
    }
    if let Some((major, minor)) = max_version {
        if major < 0 || minor < 0 {
            return Err(PyValueError::new_err(
                "max_version components must be non-negative",
            ));
        }
    }
    if let Some(dev) = dl_device {
        if dev != (K_DL_CPU, 0) {
            let msg = format!(
                "cannot export CPU tensor to requested DLPack device ({}, {})",
                dev.0, dev.1
            );
            if copy == Some(false) {
                return Err(PyBufferError::new_err(msg));
            }
            return Err(PyValueError::new_err(msg));
        }
    }
    Ok(max_version.is_some_and(|(major, _)| major >= DLPACK_MAJOR_VERSION))
}

/// Zero-copy CPU tensor view implementing DLPack v1.0 (`__dlpack__` / `__dlpack_device__`)
/// and the PEP 3118 buffer protocol.
#[pyclass(frozen, module = "gribx._gribx_rs")]
pub struct GribDlpackBuffer {
    storage: Arc<TensorStorage>,
    shape: Box<[i64]>,
    elem_strides: Box<[i64]>,
    buf_shape: Box<[ffi::Py_ssize_t]>,
    buf_strides: Box<[ffi::Py_ssize_t]>,
    read_only: bool,
}

impl GribDlpackBuffer {
    fn from_storage(storage: TensorStorage, shape: Vec<i64>, read_only: bool) -> PyResult<Self> {
        let elem_strides = contiguous_strides(&shape);
        let (buf_shape, buf_strides) = build_buf_meta(&shape, &elem_strides, storage.itemsize())?;
        Ok(Self {
            storage: Arc::new(storage),
            shape: shape.into_boxed_slice(),
            elem_strides: elem_strides.into_boxed_slice(),
            buf_shape,
            buf_strides,
            read_only,
        })
    }
}

#[pymethods]
impl GribDlpackBuffer {
    #[getter]
    fn shape(&self) -> Vec<i64> {
        self.shape.to_vec()
    }

    #[getter]
    fn strides(&self) -> Vec<i64> {
        self.elem_strides.to_vec()
    }

    #[getter]
    fn byte_strides(&self) -> Vec<isize> {
        self.buf_strides.to_vec()
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.shape.len()
    }

    #[getter]
    fn size(&self) -> usize {
        compute_elem_count(&self.shape)
    }

    #[getter]
    fn itemsize(&self) -> usize {
        self.storage.itemsize()
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        self.storage.dtype_name()
    }

    #[getter]
    fn read_only(&self) -> bool {
        self.read_only
    }

    #[getter]
    fn data_ptr(&self) -> usize {
        self.storage.base_ptr() as usize
    }

    fn __dlpack_device__(&self) -> (i32, i32) {
        (K_DL_CPU, 0)
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(i32, i32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let use_versioned = validate_dlpack_args(stream.as_ref(), max_version, dl_device, copy)?;
        if copy == Some(true) {
            let copied = self.storage.clone_box();
            let mut flags = DLPACK_FLAG_BITMASK_IS_COPIED;
            if self.read_only {
                flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
            }
            return build_dlpack_capsule(
                py,
                BufferOwner::Unique(copied),
                self.shape.clone(),
                self.elem_strides.clone(),
                use_versioned,
                flags,
            );
        }
        // Shared zero-copy exports from `GribDlpackBuffer` always advertise READ_ONLY because
        // multiple Python/framework views may alias the same `Arc` buffer.
        let flags = DLPACK_FLAG_BITMASK_READ_ONLY;
        build_dlpack_capsule(
            py,
            BufferOwner::Shared(Arc::clone(&self.storage)),
            self.shape.clone(),
            self.elem_strides.clone(),
            use_versioned,
            flags,
        )
    }

    #[pyo3(signature = (*, stream=None, max_version=None, dl_device=None, copy=None))]
    fn to_capsule<'py>(
        &self,
        py: Python<'py>,
        stream: Option<Bound<'py, PyAny>>,
        max_version: Option<(i32, i32)>,
        dl_device: Option<(i32, i32)>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        self.__dlpack__(py, stream, max_version, dl_device, copy)
    }

    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err(
                "null Py_buffer passed to __getbuffer__",
            ));
        }
        if (flags & ffi::PyBUF_WRITABLE) != 0 {
            return Err(PyBufferError::new_err("GribDlpackBuffer view is read-only"));
        }
        if (flags & ffi::PyBUF_F_CONTIGUOUS) == ffi::PyBUF_F_CONTIGUOUS
            && !is_f_contiguous_c_shape(&slf.shape)
        {
            return Err(PyBufferError::new_err(
                "GribDlpackBuffer view is C-contiguous and not Fortran-contiguous",
            ));
        }
        let Some(pep3118_fmt) = slf.storage.pep3118_format() else {
            return Err(PyBufferError::new_err(
                "bfloat16 has no standard PEP 3118 buffer format; consume via __dlpack__",
            ));
        };
        let itemsize = slf.storage.itemsize();
        let total_bytes = slf
            .size()
            .checked_mul(itemsize)
            .and_then(|n| ffi::Py_ssize_t::try_from(n).ok())
            .ok_or_else(|| PyBufferError::new_err("buffer byte length overflows Py_ssize_t"))?;
        let ndim = c_int::try_from(slf.shape.len())
            .map_err(|_| PyBufferError::new_err("tensor rank exceeds c_int"))?;
        let obj_ptr = slf.as_ptr();
        // SAFETY: `obj_ptr` is the live Python wrapper keeping `slf.storage`, `buf_shape`, and
        // `buf_strides` alive for the entire lifetime of this `Py_buffer`; `Py_INCREF` matches the
        // `Py_DECREF` performed by CPython's `PyBuffer_Release`.
        unsafe {
            ffi::Py_INCREF(obj_ptr);
            (*view).obj = obj_ptr;
            (*view).buf = slf.storage.base_ptr().cast_mut();
            (*view).len = total_bytes;
            (*view).readonly = 1;
            (*view).itemsize = ffi::Py_ssize_t::try_from(itemsize).unwrap_or(1);
            (*view).format = if (flags & ffi::PyBUF_FORMAT) != 0 {
                pep3118_fmt.as_ptr().cast_mut() as *mut c_char
            } else {
                ptr::null_mut()
            };
            (*view).ndim = if (flags & ffi::PyBUF_ND) != 0 {
                ndim
            } else {
                0
            };
            (*view).shape = if ndim > 0 && (flags & ffi::PyBUF_ND) != 0 {
                slf.buf_shape.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).strides = if ndim > 0 && (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES {
                slf.buf_strides.as_ptr().cast_mut()
            } else {
                ptr::null_mut()
            };
            (*view).suboffsets = ptr::null_mut();
            (*view).internal = ptr::null_mut();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(_slf: PyRef<'_, Self>, _view: *mut ffi::Py_buffer) {
        // Backing storage, `buf_shape`, and `buf_strides` live on the frozen `GribDlpackBuffer`
        // kept alive by `(*view).obj`, which CPython decrefs automatically after this call.
    }

    fn __repr__(&self) -> String {
        format!(
            "GribDlpackBuffer(shape={:?}, dtype={:?}, read_only={})",
            &*self.shape,
            self.dtype(),
            self.read_only
        )
    }
}

fn infer_2d_dims(grid: &GridInfo, n_values: usize) -> Option<(usize, usize)> {
    if grid.pl.is_some()
        || matches!(
            grid.grid_type.as_str(),
            "reduced_gg"
                | "reduced_ll"
                | "sh"
                | "healpix"
                | "unstructured_grid"
                | "triangular_grid"
        )
    {
        return None;
    }
    if let Some(ext) = grid.ext.as_deref() {
        match ext {
            ExtendedGridInfo::AzimuthRange(r) => {
                let nr = r.nr as usize;
                let nb = r.nb as usize;
                if nr.checked_mul(nb) == Some(n_values) {
                    return Some(if grid.j_points_are_consecutive {
                        (nb, nr)
                    } else {
                        (nr, nb)
                    });
                }
                return None;
            }
            ExtendedGridInfo::CrossSection(cs) => {
                let nh = cs.nh as usize;
                let nv = cs.nv as usize;
                if nh.checked_mul(nv) == Some(n_values) {
                    return Some(if grid.j_points_are_consecutive {
                        (nh, nv)
                    } else {
                        (nv, nh)
                    });
                }
                return None;
            }
            ExtendedGridInfo::Hovmoller(h) => {
                let nh = h.nh as usize;
                let nt = h.nt as usize;
                if nh.checked_mul(nt) == Some(n_values) {
                    return Some(if grid.j_points_are_consecutive {
                        (nh, nt)
                    } else {
                        (nt, nh)
                    });
                }
                return None;
            }
            _ => {}
        }
    }
    if let (Some(ni), Some(nj)) = (grid.ni, grid.nj) {
        let ni_u = ni as usize;
        let nj_u = nj as usize;
        if nj_u.checked_mul(ni_u) == Some(n_values) {
            return Some(if grid.j_points_are_consecutive {
                (ni_u, nj_u)
            } else {
                (nj_u, ni_u)
            });
        }
    }
    None
}

fn resolve_dlpack_dtype(
    dtype: Option<&str>,
    metas: &[SubmessageMeta],
    indices: &[usize],
) -> PyResult<DlpackDtype> {
    match dtype {
        Some(raw) if !raw.eq_ignore_ascii_case("auto") => parse_dlpack_dtype(raw),
        _ => {
            let needs_f64 = indices.iter().any(|&idx| metas[idx].needs_float64());
            Ok(if needs_f64 {
                DlpackDtype::F64
            } else {
                DlpackDtype::F32
            })
        }
    }
}

enum MsgSelection {
    One(usize),
    Batch(Vec<usize>),
}

fn extract_index_item(item: &Bound<'_, PyAny>, n_msgs: usize) -> PyResult<usize> {
    if item.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "message index must be an integer, not bool",
        ));
    }
    let raw: isize = item.extract()?;
    if raw < 0 {
        return Err(PyIndexError::new_err(format!(
            "submessage index {raw} out of range (len={n_msgs})"
        )));
    }
    let idx = usize::try_from(raw)
        .map_err(|_| PyIndexError::new_err(format!("submessage index {raw} out of range")))?;
    if idx >= n_msgs {
        return Err(PyIndexError::new_err(format!(
            "submessage index {idx} out of range (len={n_msgs})"
        )));
    }
    Ok(idx)
}

fn parse_msg_selection(
    msg_or_indices: Option<&Bound<'_, PyAny>>,
    n_msgs: usize,
) -> PyResult<MsgSelection> {
    let Some(obj) = msg_or_indices else {
        return Ok(MsgSelection::Batch((0..n_msgs).collect()));
    };
    if obj.is_none() {
        return Ok(MsgSelection::Batch((0..n_msgs).collect()));
    }
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "msg_or_indices must be an int, sequence of ints, or None, not bool",
        ));
    }
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "msg_or_indices must be an int, sequence of ints, or None",
        ));
    }
    if let Ok(raw) = obj.extract::<isize>() {
        let idx = extract_index_item(obj, n_msgs)?;
        let _ = raw;
        return Ok(MsgSelection::One(idx));
    }
    let iter = obj.try_iter().map_err(|_| {
        PyTypeError::new_err("msg_or_indices must be an int, sequence of ints, or None")
    })?;
    let mut indices = Vec::new();
    for item_res in iter {
        let item = item_res?;
        indices.push(extract_index_item(&item, n_msgs)?);
    }
    Ok(MsgSelection::Batch(indices))
}

fn finalize_dlpack_export(
    py: Python<'_>,
    storage: TensorStorage,
    shape: Vec<i64>,
    read_only: bool,
    use_versioned: bool,
    copied: bool,
    as_capsule: bool,
) -> PyResult<Py<PyAny>> {
    if as_capsule {
        let strides = contiguous_strides(&shape).into_boxed_slice();
        let mut flags = 0u64;
        if read_only {
            flags |= DLPACK_FLAG_BITMASK_READ_ONLY;
        }
        if copied {
            flags |= DLPACK_FLAG_BITMASK_IS_COPIED;
        }
        return build_dlpack_capsule(
            py,
            BufferOwner::Unique(storage),
            shape.into_boxed_slice(),
            strides,
            use_versioned,
            flags,
        );
    }
    let buf = GribDlpackBuffer::from_storage(storage, shape, read_only)?;
    Ok(Py::new(py, buf)?.into_any())
}

fn decode_single_storage(
    py: Python<'_>,
    file: &Arc<GribFile>,
    metas: &Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<&[usize]>,
    index: usize,
    dl_dtype: DlpackDtype,
    opts: DecodeOptions,
    reshape: bool,
) -> PyResult<(TensorStorage, Vec<i64>)> {
    let file_idx = orig_indices.map_or(index, |m| m[index]);
    let n_points = gribx_core::decode::decoded_value_count(
        file.submessage_bytes(file_idx),
        &file.submessages()[file_idx],
        &metas[index].grid,
    );
    let shape: Vec<i64> = if reshape {
        match infer_2d_dims(&metas[index].grid, n_points) {
            Some((d0, d1)) => vec![
                i64::try_from(d0).map_err(|_| PyValueError::new_err("dim0 exceeds i64"))?,
                i64::try_from(d1).map_err(|_| PyValueError::new_err("dim1 exceeds i64"))?,
            ],
            None => vec![i64::try_from(n_points)
                .map_err(|_| PyValueError::new_err("n_points exceeds i64"))?],
        }
    } else {
        vec![i64::try_from(n_points).map_err(|_| PyValueError::new_err("n_points exceeds i64"))?]
    };
    if n_points == 0 {
        return Ok((TensorStorage::empty(dl_dtype), shape));
    }

    let file_c = Arc::clone(file);
    let metas_c = Arc::clone(metas);
    let use_f64 = metas[index].needs_float64();
    let storage = detach_serial(py, move || {
        file_c.prefetch_submessage_index(file_idx);
        let bytes = file_c.submessage_bytes(file_idx);
        let sub = &file_c.submessages()[file_idx];
        let grid = &metas_c[index].grid;
        match dl_dtype {
            DlpackDtype::F16 | DlpackDtype::Bf16 => {
                let kind = if dl_dtype == DlpackDtype::F16 {
                    NarrowFloatKind::F16
                } else {
                    NarrowFloatKind::Bf16
                };
                let mut buf = vec![0u16; n_points];
                decode_submessage_narrow_u16(bytes, sub, grid, opts, kind, use_f64, &mut buf)?;
                let boxed = buf.into_boxed_slice();
                Ok(if dl_dtype == DlpackDtype::F16 {
                    TensorStorage::F16(boxed)
                } else {
                    TensorStorage::Bf16(boxed)
                })
            }
            DlpackDtype::F32 => {
                let mut buf = vec![0.0f32; n_points];
                let mut os = OutputSlice::F32(&mut buf);
                decode_submessage(bytes, sub, grid, opts, &mut os)?;
                Ok(TensorStorage::F32(buf.into_boxed_slice()))
            }
            DlpackDtype::F64 => {
                let mut buf = vec![0.0f64; n_points];
                let mut os = OutputSlice::F64(&mut buf);
                decode_submessage(bytes, sub, grid, opts, &mut os)?;
                Ok(TensorStorage::F64(buf.into_boxed_slice()))
            }
        }
    })
    .map_err(|e| decode_err_to_py(py, e))?;
    Ok((storage, shape))
}

fn decode_batch_storage(
    py: Python<'_>,
    file: &Arc<GribFile>,
    metas: &Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<&Arc<[usize]>>,
    indices: Vec<usize>,
    dl_dtype: DlpackDtype,
    opts: DecodeOptions,
    reshape: bool,
) -> PyResult<(TensorStorage, Vec<i64>)> {
    if indices.is_empty() {
        return Ok((TensorStorage::empty(dl_dtype), vec![0, 0]));
    }
    let subs = file.submessages();
    let val_count = |idx: usize| -> usize {
        let fi = orig_indices.as_deref().map_or(idx, |m| m[idx]);
        gribx_core::decode::decoded_value_count(
            file.submessage_bytes(fi),
            &subs[fi],
            &metas[idx].grid,
        )
    };
    let stride = val_count(indices[0]);
    for &idx in &indices[1..] {
        let cnt = val_count(idx);
        if cnt != stride {
            return Err(PyValueError::new_err(format!(
                "decode_dlpack batch requires uniform numberOfPoints across indices (expected {stride}, got {cnt} at index {idx})"
            )));
        }
    }
    let rows = indices.len();
    let rows_i64 =
        i64::try_from(rows).map_err(|_| PyValueError::new_err("batch len exceeds i64"))?;
    let stride_i64 =
        i64::try_from(stride).map_err(|_| PyValueError::new_err("stride exceeds i64"))?;
    let shape = if reshape && stride > 0 {
        match infer_2d_dims(&metas[indices[0]].grid, stride) {
            Some((d0, d1))
                if indices[1..]
                    .iter()
                    .all(|&idx| infer_2d_dims(&metas[idx].grid, stride) == Some((d0, d1))) =>
            {
                vec![
                    rows_i64,
                    i64::try_from(d0).map_err(|_| PyValueError::new_err("dim0 exceeds i64"))?,
                    i64::try_from(d1).map_err(|_| PyValueError::new_err("dim1 exceeds i64"))?,
                ]
            }
            _ => vec![rows_i64, stride_i64],
        }
    } else {
        vec![rows_i64, stride_i64]
    };

    if stride == 0 {
        return Ok((TensorStorage::empty(dl_dtype), shape));
    }

    let total_elems = rows
        .checked_mul(stride)
        .ok_or_else(|| PyValueError::new_err("batch tensor buffer size overflow"))?;
    let file_c = Arc::clone(file);
    let metas_c = Arc::clone(metas);
    let orig_c = orig_indices.map(Arc::clone);

    let storage = detach_scoped(py, move || {
        let grids: Vec<&GridInfo> = indices.iter().map(|&idx| &metas_c[idx].grid).collect();
        let file_indices: Cow<'_, [usize]> = match orig_c.as_deref() {
            Some(map) => Cow::Owned(indices.iter().map(|&idx| map[idx]).collect()),
            None => Cow::Borrowed(&indices),
        };
        match dl_dtype {
            DlpackDtype::F16 | DlpackDtype::Bf16 => {
                let kind = if dl_dtype == DlpackDtype::F16 {
                    NarrowFloatKind::F16
                } else {
                    NarrowFloatKind::Bf16
                };
                let use_f64: Vec<bool> = indices
                    .iter()
                    .map(|&idx| metas_c[idx].needs_float64())
                    .collect();
                let mut buf = vec![0u16; total_elems];
                decode_batch_narrow_u16_file(
                    &file_c,
                    &file_indices,
                    &grids,
                    &use_f64,
                    stride,
                    opts,
                    kind,
                    &mut buf,
                )?;
                let boxed = buf.into_boxed_slice();
                Ok(if dl_dtype == DlpackDtype::F16 {
                    TensorStorage::F16(boxed)
                } else {
                    TensorStorage::Bf16(boxed)
                })
            }
            DlpackDtype::F32 => {
                let mut buf = vec![0.0f32; total_elems];
                decode_batch_f32_file(&file_c, &file_indices, &grids, stride, opts, &mut buf)?;
                Ok(TensorStorage::F32(buf.into_boxed_slice()))
            }
            DlpackDtype::F64 => {
                let mut buf = vec![0.0f64; total_elems];
                decode_batch_f64_file(&file_c, &file_indices, &grids, stride, opts, &mut buf)?;
                Ok(TensorStorage::F64(buf.into_boxed_slice()))
            }
        }
    })
    .map_err(|e| decode_err_to_py(py, e))?;
    Ok((storage, shape))
}

#[expect(
    clippy::too_many_arguments,
    reason = "exports zero-copy DLPack buffer or capsule matching Array API options"
)]
pub(crate) fn decode_index_dlpack<'py>(
    py: Python<'py>,
    file: &Arc<GribFile>,
    metas: &Arc<Vec<SubmessageMeta>>,
    orig_indices: Option<&Arc<[usize]>>,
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
    let use_versioned = validate_dlpack_args(stream.as_ref(), max_version, dl_device, copy)?;
    let sel = parse_msg_selection(msg_or_indices, metas.len())?;
    let opts = DecodeOptions {
        missing_value,
        apply_alternative_row_scan,
    };
    let (storage, shape) = match sel {
        MsgSelection::One(idx) => {
            let c_dtype = resolve_dlpack_dtype(dtype, metas, &[idx])?;
            decode_single_storage(
                py,
                file,
                metas,
                orig_indices.map(|a| a.as_ref()),
                idx,
                c_dtype,
                opts,
                reshape,
            )?
        }
        MsgSelection::Batch(indices) => {
            let c_dtype = resolve_dlpack_dtype(dtype, metas, &indices)?;
            decode_batch_storage(
                py,
                file,
                metas,
                orig_indices,
                indices,
                c_dtype,
                opts,
                reshape,
            )?
        }
    };
    finalize_dlpack_export(
        py,
        storage,
        shape,
        read_only,
        use_versioned,
        copy == Some(true),
        as_capsule,
    )
}

/// Return the DLPack ABI version implemented by this build (`(major, minor)`).
#[pyfunction]
fn dlpack_abi_version() -> (i32, i32) {
    (DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION)
}

/// Return the number of currently live DLPack managed tensor contexts (for leak verification).
#[pyfunction]
fn dlpack_live_buffer_count() -> usize {
    LIVE_MANAGED_CONTEXTS.load(Ordering::Relaxed)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<GribDlpackBuffer>()?;
    m.add_function(wrap_pyfunction!(dlpack_abi_version, m)?)?;
    m.add_function(wrap_pyfunction!(dlpack_live_buffer_count, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_element_strides_match_dlpack_spec() {
        assert_eq!(contiguous_strides(&[3, 4]), vec![4, 1]);
        assert_eq!(contiguous_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(contiguous_strides(&[10]), vec![1]);
        assert_eq!(contiguous_strides(&[0, 4]), vec![4, 1]);
        assert!(contiguous_strides(&[]).is_empty());
    }

    #[test]
    fn infer_2d_dims_respects_scanning_and_non_2d_grids() {
        let mut g = GridInfo {
            grid_type: "regular_ll".to_string(),
            number_of_points: 12,
            ni: Some(4),
            nj: Some(3),
            ..Default::default()
        };
        assert_eq!(infer_2d_dims(&g, 12), Some((3, 4)));
        g.j_points_are_consecutive = true;
        assert_eq!(infer_2d_dims(&g, 12), Some((4, 3)));
        g.grid_type = "reduced_gg".to_string();
        assert_eq!(infer_2d_dims(&g, 12), None);
        g.grid_type = "regular_ll".to_string();
        g.pl = Some(Arc::from([4u32, 4, 4]));
        assert_eq!(infer_2d_dims(&g, 12), None);
    }
}
