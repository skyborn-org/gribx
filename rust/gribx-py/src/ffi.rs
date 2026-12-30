//! Shared PyO3 FFI helpers: GIL detachment with scoped Rayon thread caps,
//! dtype parsing, and zero-copy NumPy output array allocation.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use gribx_core::planner::{current_scoped_budget, ActiveResourceBudget, ScopedBudgetGuard};
use gribx_core::{CompactDtype, OutputSlice};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

static PY_CONTEXT_BUDGET_DEPTH: AtomicUsize = AtomicUsize::new(0);
static PY_BUDGET_VAR_CACHE: Mutex<Option<Py<PyAny>>> = Mutex::new(None);

pub(crate) fn inc_py_budget_depth() {
    PY_CONTEXT_BUDGET_DEPTH.fetch_add(1, Ordering::Release);
}

pub(crate) fn dec_py_budget_depth() {
    let mut cur = PY_CONTEXT_BUDGET_DEPTH.load(Ordering::Acquire);
    while cur > 0 {
        match PY_CONTEXT_BUDGET_DEPTH.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(next) => cur = next,
        }
    }
}

fn dict_opt_extract<'py, T>(d: &Bound<'py, PyDict>, key: &str) -> Option<T>
where
    for<'a> T: FromPyObject<'a, 'py>,
{
    let val = d.get_item(key).ok()??;
    if val.is_none() {
        return None;
    }
    val.extract::<T>().ok()
}

/// Read the active Python `contextvars` resource budget if any Python budget scope is live.
///
/// Zero-overhead (`1` atomic load) when no `resource_budget` context is active.
#[inline]
pub(crate) fn read_py_context_budget(py: Python<'_>) -> Option<ActiveResourceBudget> {
    if PY_CONTEXT_BUDGET_DEPTH.load(Ordering::Acquire) == 0 {
        return None;
    }
    read_py_context_budget_slow(py)
}

#[cold]
#[inline(never)]
fn read_py_context_budget_slow(py: Python<'_>) -> Option<ActiveResourceBudget> {
    let var_obj = {
        let guard = PY_BUDGET_VAR_CACHE.lock().ok()?;
        guard.as_ref().map(|obj| obj.clone_ref(py))
    };
    let var_obj = match var_obj {
        Some(obj) => obj,
        None => {
            let fetched = PyModule::import(py, "gribx.planner")
                .ok()?
                .getattr("_PY_BUDGET_VAR")
                .ok()?
                .unbind();
            if let Ok(mut guard) = PY_BUDGET_VAR_CACHE.lock() {
                if guard.is_none() {
                    *guard = Some(fetched.clone_ref(py));
                }
            }
            fetched
        }
    };
    let val = var_obj.bind(py).call_method0(intern!(py, "get")).ok()?;
    if val.is_none() {
        return None;
    }
    let d = val.cast::<PyDict>().ok()?;
    Some(ActiveResourceBudget {
        max_mem_bytes: dict_opt_extract(d, "max_mem_bytes"),
        num_workers: dict_opt_extract(d, "num_workers"),
        max_threads: dict_opt_extract(d, "max_threads"),
        wavefront_bytes: dict_opt_extract(d, "wavefront_bytes"),
        shared_mmap_bytes: dict_opt_extract(d, "shared_mmap_bytes").unwrap_or(0),
        extra_private_bytes: dict_opt_extract(d, "extra_private_bytes").unwrap_or(0),
        low_ram_ceiling_bytes: dict_opt_extract(d, "low_ram_ceiling_bytes"),
        max_wavefront_bytes: dict_opt_extract(d, "max_wavefront_bytes"),
    })
}

pub(crate) struct SendMutPtr<T>(pub(crate) *mut T);

// SAFETY: Used strictly to transfer exclusive ownership of a freshly-allocated
// NumPy array backing buffer across GIL detachment while no Python thread can access it.
unsafe impl<T> Send for SendMutPtr<T> {}

#[inline(never)]
#[expect(
    clippy::disallowed_methods,
    reason = "centralized GIL detachment wrapper backing crate::ffi::detach_scoped and crate::ffi::detach_serial per clippy.toml"
)]
fn detach_dyn(py: Python<'_>, scoped: bool, f: &mut (dyn FnMut() + Send)) {
    py.detach(|| {
        if scoped {
            gribx_core::run_with_scoped_threads(f);
        } else {
            f();
        }
    });
}

#[inline]
fn detach_impl<R: Send>(py: Python<'_>, scoped: bool, f: impl FnOnce() -> R + Send) -> R {
    let _py_budget_guard = read_py_context_budget(py).and_then(|b| {
        if current_scoped_budget().as_ref() == Some(&b) {
            None
        } else {
            Some(ScopedBudgetGuard::push(b))
        }
    });
    let mut f = Some(f);
    let mut out: Option<R> = None;
    let mut run = || {
        if let Some(cb) = f.take() {
            out = Some(cb());
        }
    };
    detach_dyn(py, scoped, &mut run);
    #[expect(
        clippy::expect_used,
        reason = "detach_dyn always invokes run synchronously"
    )]
    out.expect("detach closure output populated")
}

/// Detach the GIL and execute `f` inside `gribx_core::run_with_scoped_threads`
/// so any Rayon work inside `gribx-core` honors `gribx.resource_budget(...)`.
#[inline]
pub(crate) fn detach_scoped<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
    detach_impl(py, true, f)
}

/// Detach the GIL for genuinely serial OS/syscall work (probes, file locks, single-file open/seek).
#[inline]
pub(crate) fn detach_serial<R: Send>(py: Python<'_>, f: impl FnOnce() -> R + Send) -> R {
    detach_impl(py, false, f)
}

pub(crate) fn parse_compact_dtype(dtype: &str) -> PyResult<CompactDtype> {
    match dtype {
        "float32" | "f32" => Ok(CompactDtype::F32),
        "float64" | "f64" => Ok(CompactDtype::F64),
        other => Err(PyValueError::new_err(format!(
            "unsupported dtype '{other}', expected 'float32' or 'float64'"
        ))),
    }
}

enum OutputBuf {
    F32(SendMutPtr<f32>, usize),
    F64(SendMutPtr<f64>, usize),
}

impl OutputBuf {
    #[inline(always)]
    unsafe fn as_output_slice(&mut self) -> OutputSlice<'_> {
        match *self {
            Self::F32(ref ptr, len) => {
                // SAFETY: Caller guarantees exclusive access to the live unaliased NumPy buffer of `len` f32 elements.
                OutputSlice::F32(unsafe { std::slice::from_raw_parts_mut(ptr.0, len) })
            }
            Self::F64(ref ptr, len) => {
                // SAFETY: Caller guarantees exclusive access to the live unaliased NumPy buffer of `len` f64 elements.
                OutputSlice::F64(unsafe { std::slice::from_raw_parts_mut(ptr.0, len) })
            }
        }
    }
}

pub(crate) fn alloc_empty_array1<'py>(py: Python<'py>, dtype: CompactDtype) -> Bound<'py, PyAny> {
    match dtype {
        CompactDtype::F32 => PyArray1::<f32>::zeros(py, 0, false).into_any(),
        CompactDtype::F64 => PyArray1::<f64>::zeros(py, 0, false).into_any(),
    }
}

pub(crate) fn alloc_empty_array2<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    dtype: CompactDtype,
) -> Bound<'py, PyAny> {
    match dtype {
        CompactDtype::F32 => PyArray2::<f32>::zeros(py, [rows, cols], false).into_any(),
        CompactDtype::F64 => PyArray2::<f64>::zeros(py, [rows, cols], false).into_any(),
    }
}

fn alloc_uninit_array1<'py>(
    py: Python<'py>,
    len: usize,
    dtype: CompactDtype,
) -> (Bound<'py, PyAny>, OutputBuf) {
    match dtype {
        CompactDtype::F32 => {
            // SAFETY: Every element is overwritten by the decoder closure before returning to Python.
            let arr = unsafe { PyArray1::<f32>::new(py, len, false) };
            let ptr = SendMutPtr(arr.data());
            (arr.into_any(), OutputBuf::F32(ptr, len))
        }
        CompactDtype::F64 => {
            // SAFETY: Every element is overwritten by the decoder closure before returning to Python.
            let arr = unsafe { PyArray1::<f64>::new(py, len, false) };
            let ptr = SendMutPtr(arr.data());
            (arr.into_any(), OutputBuf::F64(ptr, len))
        }
    }
}

fn alloc_uninit_array2<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    dtype: CompactDtype,
) -> PyResult<(Bound<'py, PyAny>, OutputBuf)> {
    let len = rows
        .checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("array buffer size overflow"))?;
    let pair = match dtype {
        CompactDtype::F32 => {
            // SAFETY: `rows * cols` is overflow-checked above and every element is written before returning to Python.
            let arr = unsafe { PyArray2::<f32>::new(py, [rows, cols], false) };
            let ptr = SendMutPtr(arr.data());
            (arr.into_any(), OutputBuf::F32(ptr, len))
        }
        CompactDtype::F64 => {
            // SAFETY: `rows * cols` is overflow-checked above and every element is written before returning to Python.
            let arr = unsafe { PyArray2::<f64>::new(py, [rows, cols], false) };
            let ptr = SendMutPtr(arr.data());
            (arr.into_any(), OutputBuf::F64(ptr, len))
        }
    };
    Ok(pair)
}

fn run_fill_output_buf<'py, R: Send, E: Send>(
    py: Python<'py>,
    mut buf: OutputBuf,
    use_scoped: bool,
    f: impl FnOnce(&mut OutputSlice<'_>) -> Result<R, E> + Send,
    map_err: impl FnOnce(Python<'py>, E) -> PyErr,
) -> PyResult<R> {
    let run = move || {
        // SAFETY: The Python array object stays alive on this thread while the GIL is released and no other reference mutates it.
        let mut os = unsafe { buf.as_output_slice() };
        f(&mut os)
    };
    let res = detach_impl(py, use_scoped, run).map_err(|e| map_err(py, e))?;
    Ok(res)
}

pub(crate) fn fill_array1_scoped<'py, R: Send, E: Send>(
    py: Python<'py>,
    len: usize,
    dtype: CompactDtype,
    f: impl FnOnce(&mut OutputSlice<'_>) -> Result<R, E> + Send,
    map_err: impl FnOnce(Python<'py>, E) -> PyErr,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let (arr, buf) = alloc_uninit_array1(py, len, dtype);
    let res = run_fill_output_buf(py, buf, true, f, map_err)?;
    Ok((arr, res))
}

pub(crate) fn fill_array1_serial<'py, R: Send, E: Send>(
    py: Python<'py>,
    len: usize,
    dtype: CompactDtype,
    f: impl FnOnce(&mut OutputSlice<'_>) -> Result<R, E> + Send,
    map_err: impl FnOnce(Python<'py>, E) -> PyErr,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let (arr, buf) = alloc_uninit_array1(py, len, dtype);
    let res = run_fill_output_buf(py, buf, false, f, map_err)?;
    Ok((arr, res))
}

pub(crate) fn fill_array2_scoped<'py, R: Send, E: Send>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    dtype: CompactDtype,
    f: impl FnOnce(&mut OutputSlice<'_>) -> Result<R, E> + Send,
    map_err: impl FnOnce(Python<'py>, E) -> PyErr,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let (arr, buf) = alloc_uninit_array2(py, rows, cols, dtype)?;
    let res = run_fill_output_buf(py, buf, true, f, map_err)?;
    Ok((arr, res))
}

pub(crate) fn fill_array2_with_scope<'py, R: Send, E: Send>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    dtype: CompactDtype,
    use_scoped: bool,
    f: impl FnOnce(&mut OutputSlice<'_>) -> Result<R, E> + Send,
    map_err: impl FnOnce(Python<'py>, E) -> PyErr,
) -> PyResult<(Bound<'py, PyAny>, R)> {
    let (arr, buf) = alloc_uninit_array2(py, rows, cols, dtype)?;
    let res = run_fill_output_buf(py, buf, use_scoped, f, map_err)?;
    Ok((arr, res))
}
