//! PyO3 bindings for [`gribx_core::planner`]: cross-platform memory probe,
//! overflow-safe `u128` I/O and worker-pool planners, closed-loop wavefront governor,
//! scoped budget stack, and cooperative host memory leases.

use std::path::PathBuf;
use std::sync::Mutex;

use gribx_core::planner::{
    acquire_host_lease as rs_acquire_host_lease,
    active_host_leased_bytes as rs_active_host_leased_bytes,
    adjust_io_wavefront as rs_adjust_io_wavefront,
    current_scoped_budget as rs_current_scoped_budget,
    plan_io_budget_with_path as rs_plan_io_budget_with_path,
    plan_worker_pool as rs_plan_worker_pool, pop_scoped_budget as rs_pop_scoped_budget,
    probe_system_memory as rs_probe_system_memory, push_scoped_budget as rs_push_scoped_budget,
    ActiveResourceBudget, HostLease as CoreHostLease, PlannerError, SystemMemoryInfo,
};
use gribx_core::storage_medium::{
    probe_storage_medium_with_config as rs_probe_storage_medium_with_config, StorageIoPolicy,
    StorageMediumConfig, StorageProbeResult,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn planner_err_to_py(err: PlannerError) -> PyErr {
    match err {
        PlannerError::InvalidArgument(msg) => PyValueError::new_err(msg),
        PlannerError::Io(e) => PyIOError::new_err(e.to_string()),
    }
}

fn mem_info_to_dict<'py>(py: Python<'py>, info: &SystemMemoryInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_bytes", info.total_bytes)?;
    d.set_item("available_bytes", info.available_bytes)?;
    d.set_item("process_rss_bytes", info.process_rss_bytes)?;
    d.set_item("cgroup_limit_bytes", info.cgroup_limit_bytes)?;
    d.set_item("cgroup_usage_bytes", info.cgroup_usage_bytes)?;
    d.set_item("scheduler_limit_bytes", info.scheduler_limit_bytes)?;
    d.set_item("logical_cpus", info.logical_cpus)?;
    d.set_item("allocation_cpus", info.allocation_cpus)?;
    d.set_item("physical_cpus", info.physical_cpus)?;
    d.set_item("numa_nodes", info.numa_nodes)?;
    d.set_item("compressed_bytes", info.compressed_bytes)?;
    d.set_item("probe_source", &info.probe_source)?;
    Ok(d)
}

fn mem_info_from_dict(d: &Bound<'_, PyDict>) -> PyResult<SystemMemoryInfo> {
    let total_bytes: u64 = d
        .get_item("total_bytes")?
        .ok_or_else(|| PyValueError::new_err("mem_info_override missing total_bytes"))?
        .extract()?;
    let available_bytes: u64 = d
        .get_item("available_bytes")?
        .ok_or_else(|| PyValueError::new_err("mem_info_override missing available_bytes"))?
        .extract()?;
    let process_rss_bytes: u64 = d
        .get_item("process_rss_bytes")?
        .map_or(Ok(0), |v| v.extract())?;
    let cgroup_limit_bytes: Option<u64> = d
        .get_item("cgroup_limit_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let cgroup_usage_bytes: Option<u64> = d
        .get_item("cgroup_usage_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let scheduler_limit_bytes: Option<u64> = d
        .get_item("scheduler_limit_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let logical_cpus: usize = d
        .get_item("logical_cpus")?
        .map_or(Ok(1), |v| v.extract())?
        .max(1);
    let allocation_cpus: usize = d
        .get_item("allocation_cpus")?
        .map_or(Ok(logical_cpus), |v| v.extract())?
        .max(1);
    let physical_cpus: usize = d
        .get_item("physical_cpus")?
        .map_or(Ok(allocation_cpus), |v| v.extract())?
        .max(1);
    let numa_nodes: usize = d
        .get_item("numa_nodes")?
        .map_or(Ok(1), |v| v.extract())?
        .max(1);
    let compressed_bytes: Option<u64> = d
        .get_item("compressed_bytes")?
        .map_or(Ok(None), |v| v.extract())?;
    let probe_source: String = d
        .get_item("probe_source")?
        .map_or(Ok("override".to_string()), |v| v.extract())?;

    Ok(SystemMemoryInfo {
        total_bytes,
        available_bytes,
        process_rss_bytes,
        cgroup_limit_bytes,
        cgroup_usage_bytes,
        scheduler_limit_bytes,
        logical_cpus,
        allocation_cpus,
        physical_cpus,
        numa_nodes,
        compressed_bytes,
        probe_source,
    })
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, CPU/NUMA topology, and live RSS.
#[pyfunction]
fn probe_system_memory(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = crate::ffi::detach_serial(py, rs_probe_system_memory);
    mem_info_to_dict(py, &info)
}

/// Plan safe per-worker I/O budget, decode/write wavefront sizing, and concurrency bounds.
#[pyfunction]
#[pyo3(signature = (
    message_count=1,
    points_per_message=0,
    itemsize=4,
    compressed_bytes_per_message=0,
    *,
    num_workers=None,
    max_threads=None,
    shared_mmap_bytes=0,
    extra_private_bytes=0,
    explicit_max_mem_bytes=None,
    max_chunk_bytes=8388608,
    prefer_physical_cores=false,
    use_cooperative_leases=None,
    low_ram_ceiling_bytes=None,
    ultra_low_ram_ceiling_bytes=None,
    max_wavefront_bytes=None,
    mem_info_override=None,
    path=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python plan_io_budget keyword signature"
)]
fn plan_io_budget<'py>(
    py: Python<'py>,
    message_count: usize,
    points_per_message: usize,
    itemsize: u64,
    compressed_bytes_per_message: u64,
    num_workers: Option<usize>,
    max_threads: Option<usize>,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    explicit_max_mem_bytes: Option<u128>,
    max_chunk_bytes: u64,
    prefer_physical_cores: bool,
    use_cooperative_leases: Option<bool>,
    low_ram_ceiling_bytes: Option<u64>,
    ultra_low_ram_ceiling_bytes: Option<u64>,
    max_wavefront_bytes: Option<usize>,
    mem_info_override: Option<&Bound<'py, PyDict>>,
    path: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_override = mem_info_override.map(mem_info_from_dict).transpose()?;
    let plan = crate::ffi::detach_serial(py, || {
        rs_plan_io_budget_with_path(
            message_count,
            points_per_message,
            itemsize,
            compressed_bytes_per_message,
            num_workers,
            max_threads,
            shared_mmap_bytes,
            extra_private_bytes,
            explicit_max_mem_bytes,
            max_chunk_bytes,
            prefer_physical_cores,
            use_cooperative_leases,
            low_ram_ceiling_bytes,
            ultra_low_ram_ceiling_bytes,
            max_wavefront_bytes,
            parsed_override.as_ref(),
            path.as_deref(),
        )
    })
    .map_err(planner_err_to_py)?;

    let env_dict = PyDict::new(py);
    for (k, v) in &plan.env_recommendations {
        env_dict.set_item(k, v)?;
    }

    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("process_rss_bytes", plan.process_rss_bytes)?;
    d.set_item("logical_cpus", plan.logical_cpus)?;
    d.set_item("physical_cpus", plan.physical_cpus)?;
    d.set_item("numa_nodes", plan.numa_nodes)?;
    d.set_item("numa_aligned", plan.numa_aligned)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item("per_worker_budget_bytes", plan.per_worker_budget_bytes)?;
    d.set_item("budget_bytes", plan.budget_bytes)?;
    d.set_item("wavefront_bytes", plan.wavefront_bytes)?;
    d.set_item("decode_wave_rows", plan.decode_wave_rows)?;
    d.set_item("remote_window", plan.remote_window)?;
    d.set_item("extraction_batch_size", plan.extraction_batch_size)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("extra_private_bytes", plan.extra_private_bytes)?;
    d.set_item("leased_host_bytes", plan.leased_host_bytes)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("low_ram_clamped", plan.low_ram_clamped)?;
    d.set_item("ultra_low_ram_clamped", plan.ultra_low_ram_clamped)?;
    d.set_item("storage_filesystem_kind", &plan.storage_filesystem_kind)?;
    d.set_item("storage_medium", &plan.storage_medium)?;
    d.set_item("storage_read_strategy", &plan.storage_read_strategy)?;
    d.set_item("storage_io_cap", plan.storage_io_cap)?;
    d.set_item("storage_probe_source", &plan.storage_probe_source)?;
    d.set_item("env_recommendations", env_dict)?;
    d.set_item("warnings", plan.warnings)?;
    Ok(d)
}

/// Plan a safe multi-worker process and Rayon thread pool configuration.
#[pyfunction]
#[pyo3(signature = (
    task_count=None,
    per_worker_base_bytes=0,
    extra_private_bytes=0,
    per_task_bytes=0,
    min_worker_budget_bytes=None,
    max_workers=None,
    threads_per_worker=None,
    shared_mmap_bytes=0,
    explicit_max_mem_bytes=None,
    prefer_physical_cores=false,
    use_cooperative_leases=None,
    mem_info_override=None,
    low_ram_ceiling_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python plan_worker_pool keyword signature"
)]
fn plan_worker_pool<'py>(
    py: Python<'py>,
    task_count: Option<usize>,
    per_worker_base_bytes: u64,
    extra_private_bytes: u64,
    per_task_bytes: u64,
    min_worker_budget_bytes: Option<u64>,
    max_workers: Option<usize>,
    threads_per_worker: Option<usize>,
    shared_mmap_bytes: u64,
    explicit_max_mem_bytes: Option<u128>,
    prefer_physical_cores: bool,
    use_cooperative_leases: Option<bool>,
    mem_info_override: Option<&Bound<'py, PyDict>>,
    low_ram_ceiling_bytes: Option<u64>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_override = mem_info_override.map(mem_info_from_dict).transpose()?;
    let plan = crate::ffi::detach_serial(py, || {
        rs_plan_worker_pool(
            task_count,
            per_worker_base_bytes,
            extra_private_bytes,
            per_task_bytes,
            min_worker_budget_bytes,
            max_workers,
            threads_per_worker,
            shared_mmap_bytes,
            explicit_max_mem_bytes,
            prefer_physical_cores,
            use_cooperative_leases,
            low_ram_ceiling_bytes,
            parsed_override.as_ref(),
        )
    })
    .map_err(planner_err_to_py)?;

    let env_dict = PyDict::new(py);
    for (k, v) in &plan.env_recommendations {
        env_dict.set_item(k, v)?;
    }

    let d = PyDict::new(py);
    d.set_item("probe_source", &plan.probe_source)?;
    d.set_item("total_bytes", plan.total_bytes)?;
    d.set_item("available_bytes", plan.available_bytes)?;
    d.set_item("logical_cpus", plan.logical_cpus)?;
    d.set_item("physical_cpus", plan.physical_cpus)?;
    d.set_item("numa_nodes", plan.numa_nodes)?;
    d.set_item("numa_aligned", plan.numa_aligned)?;
    d.set_item("num_workers", plan.num_workers)?;
    d.set_item("rayon_threads_per_worker", plan.rayon_threads_per_worker)?;
    d.set_item("per_worker_budget_bytes", plan.per_worker_budget_bytes)?;
    d.set_item("estimated_total_rss_bytes", plan.estimated_total_rss_bytes)?;
    d.set_item("shared_mmap_bytes", plan.shared_mmap_bytes)?;
    d.set_item("extra_private_bytes", plan.extra_private_bytes)?;
    d.set_item("leased_host_bytes", plan.leased_host_bytes)?;
    d.set_item("task_count", plan.task_count)?;
    d.set_item("waves", plan.waves)?;
    d.set_item("oversubscribed", plan.oversubscribed)?;
    d.set_item("low_ram_clamped", plan.low_ram_clamped)?;
    d.set_item("env_recommendations", env_dict)?;
    d.set_item("warnings", plan.warnings)?;
    Ok(d)
}

/// Closed-loop runtime RSS governor adjusting the next I/O wavefront window.
#[pyfunction]
#[pyo3(signature = (
    current_wave_rows,
    current_wavefront_bytes,
    per_message_bytes,
    baseline_rss_bytes,
    current_rss_bytes,
    available_bytes,
    budget_bytes,
    estimated_working_set_bytes,
    *,
    allow_coalesce=true,
    max_wave_rows=None,
    num_workers=None,
    shared_mmap_bytes=0,
    extra_private_bytes=0,
    max_wavefront_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python adjust_io_wavefront keyword signature"
)]
fn adjust_io_wavefront(
    py: Python<'_>,
    current_wave_rows: usize,
    current_wavefront_bytes: usize,
    per_message_bytes: u64,
    baseline_rss_bytes: u64,
    current_rss_bytes: u64,
    available_bytes: u64,
    budget_bytes: u128,
    estimated_working_set_bytes: u128,
    allow_coalesce: bool,
    max_wave_rows: Option<usize>,
    num_workers: Option<usize>,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    max_wavefront_bytes: Option<usize>,
) -> PyResult<Bound<'_, PyDict>> {
    let adj = rs_adjust_io_wavefront(
        current_wave_rows,
        current_wavefront_bytes,
        per_message_bytes,
        baseline_rss_bytes,
        current_rss_bytes,
        available_bytes,
        budget_bytes,
        estimated_working_set_bytes,
        allow_coalesce,
        max_wave_rows,
        num_workers,
        shared_mmap_bytes,
        extra_private_bytes,
        max_wavefront_bytes,
    )
    .map_err(planner_err_to_py)?;

    let d = PyDict::new(py);
    d.set_item("next_wave_rows", adj.next_wave_rows)?;
    d.set_item("next_wavefront_bytes", adj.next_wavefront_bytes)?;
    d.set_item("action", &adj.action)?;
    d.set_item("rss_delta_bytes", adj.rss_delta_bytes)?;
    d.set_item("effective_budget_bytes", adj.effective_budget_bytes)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    max_mem_bytes=None,
    num_workers=None,
    max_threads=None,
    wavefront_bytes=None,
    shared_mmap_bytes=0,
    extra_private_bytes=0,
    low_ram_ceiling_bytes=None,
    max_wavefront_bytes=None,
))]
#[expect(
    clippy::too_many_arguments,
    reason = "PyO3 entry point mirrors Python _push_resource_budget keyword signature"
)]
fn _push_resource_budget(
    max_mem_bytes: Option<u128>,
    num_workers: Option<usize>,
    max_threads: Option<usize>,
    wavefront_bytes: Option<usize>,
    shared_mmap_bytes: u64,
    extra_private_bytes: u64,
    low_ram_ceiling_bytes: Option<u64>,
    max_wavefront_bytes: Option<usize>,
) -> PyResult<u64> {
    if num_workers == Some(0) {
        return Err(PyValueError::new_err("num_workers must be positive"));
    }
    if max_threads == Some(0) {
        return Err(PyValueError::new_err("max_threads must be positive"));
    }
    Ok(rs_push_scoped_budget(ActiveResourceBudget {
        max_mem_bytes,
        num_workers,
        max_threads,
        wavefront_bytes,
        shared_mmap_bytes,
        extra_private_bytes,
        low_ram_ceiling_bytes,
        max_wavefront_bytes,
    }))
}

#[pyfunction]
#[pyo3(signature = (token=None))]
fn _pop_resource_budget(token: Option<u64>) {
    rs_pop_scoped_budget(token);
}

#[pyfunction]
fn _inc_py_budget_depth() {
    crate::ffi::inc_py_budget_depth();
}

#[pyfunction]
fn _dec_py_budget_depth() {
    crate::ffi::dec_py_budget_depth();
}

#[pyfunction]
fn _current_resource_budget(py: Python<'_>) -> PyResult<Option<Bound<'_, PyDict>>> {
    let budget = crate::ffi::read_py_context_budget(py).or_else(rs_current_scoped_budget);
    let Some(b) = budget else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("max_mem_bytes", b.max_mem_bytes)?;
    d.set_item("num_workers", b.num_workers)?;
    d.set_item("max_threads", b.max_threads)?;
    d.set_item("wavefront_bytes", b.wavefront_bytes)?;
    d.set_item("shared_mmap_bytes", b.shared_mmap_bytes)?;
    d.set_item("extra_private_bytes", b.extra_private_bytes)?;
    d.set_item("low_ram_ceiling_bytes", b.low_ram_ceiling_bytes)?;
    d.set_item("max_wavefront_bytes", b.max_wavefront_bytes)?;
    Ok(Some(d))
}

/// Cooperative single-host memory lease handle backed by an OS file lock.
#[pyclass(module = "gribx._gribx_rs")]
struct HostLease {
    inner: Mutex<Option<CoreHostLease>>,
    bytes_val: u64,
    path_str: String,
}

#[pymethods]
impl HostLease {
    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.release()?;
        Ok(false)
    }

    fn release(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("HostLease mutex poisoned"))?;
        if let Some(mut lease) = guard.take() {
            lease.release();
        }
        Ok(())
    }

    #[getter]
    fn bytes(&self) -> u64 {
        self.bytes_val
    }

    #[getter]
    fn path(&self) -> &str {
        &self.path_str
    }

    #[getter]
    fn released(&self) -> PyResult<bool> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyIOError::new_err("HostLease mutex poisoned"))?;
        Ok(guard.as_ref().is_none_or(|l| l.is_released()))
    }

    fn __repr__(&self) -> String {
        let released = self.inner.lock().map(|g| g.is_none()).unwrap_or(true);
        format!(
            "HostLease(bytes={}, path={:?}, released={})",
            self.bytes_val, self.path_str, released
        )
    }
}

/// Acquire a cooperative single-host memory lease backed by an OS file lock.
#[pyfunction]
#[pyo3(signature = (bytes_reserved, label="gribx", lease_dir=None))]
fn acquire_host_lease(
    py: Python<'_>,
    bytes_reserved: u64,
    label: &str,
    lease_dir: Option<PathBuf>,
) -> PyResult<HostLease> {
    let label_owned = label.to_string();
    let lease = crate::ffi::detach_serial(py, move || {
        rs_acquire_host_lease(bytes_reserved, &label_owned, lease_dir.as_deref())
    })
    .map_err(planner_err_to_py)?;
    let bytes_val = lease.bytes();
    let path_str = lease.path().to_string_lossy().into_owned();
    Ok(HostLease {
        inner: Mutex::new(Some(lease)),
        bytes_val,
        path_str,
    })
}

/// Sum currently active cooperative host lease bytes, reaping stale crashed-process locks.
#[pyfunction]
#[pyo3(signature = (lease_dir=None))]
fn active_host_leased_bytes(py: Python<'_>, lease_dir: Option<PathBuf>) -> PyResult<u64> {
    crate::ffi::detach_serial(py, move || {
        rs_active_host_leased_bytes(lease_dir.as_deref())
    })
    .map_err(planner_err_to_py)
}

fn storage_probe_to_dict<'py>(
    py: Python<'py>,
    res: &StorageProbeResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("path", &res.path)?;
    d.set_item("filesystem_kind", res.filesystem_kind.as_str())?;
    d.set_item("medium", res.medium.as_str())?;
    d.set_item("policy", res.policy.as_str())?;
    d.set_item("read_strategy", res.read_strategy.as_str())?;
    d.set_item("mmap_allowed", res.mmap_allowed)?;
    d.set_item(
        "sequential_read_buffer_bytes",
        res.sequential_read_buffer_bytes,
    )?;
    d.set_item("probe_source", &res.probe_source)?;
    Ok(d)
}

/// Probe OS storage medium (SSD vs HDD vs network/FUSE/tape) and resolved read strategy.
#[pyfunction]
#[pyo3(signature = (path=None, policy=None))]
fn probe_storage_medium<'py>(
    py: Python<'py>,
    path: Option<PathBuf>,
    policy: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_policy = policy
        .map(StorageIoPolicy::parse)
        .transpose()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let res = crate::ffi::detach_serial(py, move || {
        let cfg = StorageMediumConfig::from_env();
        rs_probe_storage_medium_with_config(path.as_deref(), parsed_policy, &cfg)
    });
    storage_probe_to_dict(py, &res)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<HostLease>()?;
    m.add_function(wrap_pyfunction!(probe_system_memory, m)?)?;
    m.add_function(wrap_pyfunction!(probe_storage_medium, m)?)?;
    m.add_function(wrap_pyfunction!(plan_io_budget, m)?)?;
    m.add_function(wrap_pyfunction!(plan_worker_pool, m)?)?;
    m.add_function(wrap_pyfunction!(adjust_io_wavefront, m)?)?;
    m.add_function(wrap_pyfunction!(_push_resource_budget, m)?)?;
    m.add_function(wrap_pyfunction!(_pop_resource_budget, m)?)?;
    m.add_function(wrap_pyfunction!(_inc_py_budget_depth, m)?)?;
    m.add_function(wrap_pyfunction!(_dec_py_budget_depth, m)?)?;
    m.add_function(wrap_pyfunction!(_current_resource_budget, m)?)?;
    m.add_function(wrap_pyfunction!(acquire_host_lease, m)?)?;
    m.add_function(wrap_pyfunction!(active_host_leased_bytes, m)?)?;
    Ok(())
}
