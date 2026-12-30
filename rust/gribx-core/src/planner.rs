//! Cross-platform OS, cgroup, and HPC scheduler memory probe, overflow-safe
//! `u128` I/O & worker pool planners, thread-local scoped budget stack, and
//! opt-in single-host cooperative lease ledger.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use thiserror::Error;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;
const MIB_128: u128 = 1024 * 1024;
const LOW_RAM_SINGLE_WORKER_CEILING: u64 = 32 * GIB;
const DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES: u64 = 4 * GIB;
const DEFAULT_ULTRA_LOW_WAVEFRONT_CAP: usize = 16 * 1024 * 1024;
const DEFAULT_WORKER_MIN_BUDGET: u128 = 64 * MIB_128;
const DEFAULT_WAVEFRONT_CAP_BYTES: usize = 48 * 1024 * 1024;
const DEFAULT_MAX_DEFAULT_WORKERS: usize = 16;

/// Conservative fallback memory values used when OS introspection is unavailable.
const FALLBACK_TOTAL_BYTES: u64 = 2 * GIB;
const FALLBACK_AVAILABLE_BYTES: u64 = 512 * MIB;
const FALLBACK_RSS_BYTES: u64 = 64 * MIB;

/// Errors returned by the resource planner and cooperative lease ledger.
#[derive(Debug, Error)]
pub enum PlannerError {
    #[error("invalid planner argument: {0}")]
    InvalidArgument(String),
    #[error("planner I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, PlannerError>;

/// Snapshot of host, container, and scheduler memory availability, CPU topology, and process RSS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemMemoryInfo {
    /// Total physical (or cgroup/scheduler-capped) memory in bytes.
    pub total_bytes: u64,
    /// Swap-safe available memory in bytes.
    pub available_bytes: u64,
    /// Current process resident set size (`VmRSS` / `resident_size` / `WorkingSetSize`) in bytes.
    pub process_rss_bytes: u64,
    /// Effective cgroup memory limit in bytes, if constrained by cgroup v1/v2.
    pub cgroup_limit_bytes: Option<u64>,
    /// Current cgroup memory usage in bytes, if available.
    pub cgroup_usage_bytes: Option<u64>,
    /// Effective HPC scheduler memory ceiling (`SLURM_*`, `PBS_*`, `LSB_*`, `SGE_*`) in bytes.
    pub scheduler_limit_bytes: Option<u64>,
    /// Effective logical CPU concurrency (`RAYON_NUM_THREADS`, scheduler allocation, or hardware).
    pub logical_cpus: usize,
    /// Host/scheduler CPU allocation excluding `RAYON_NUM_THREADS`.
    pub allocation_cpus: usize,
    /// Hardware physical CPU cores (or `logical_cpus` fallback).
    pub physical_cpus: usize,
    /// Number of online NUMA nodes (`>= 1`).
    pub numa_nodes: usize,
    /// Compressed memory footprint in bytes (macOS VM compressor when available).
    pub compressed_bytes: Option<u64>,
    /// Identifier of the primary binding memory probe source.
    pub probe_source: String,
}

/// Single cgroup hierarchy level sample (used for deterministic nested cgroup testing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CgroupLevelSample {
    pub limit_bytes: Option<u64>,
    pub high_bytes: Option<u64>,
    pub usage_bytes: Option<u64>,
}

/// Planned I/O budget, decode/write wavefront sizing, and concurrency bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoBudgetPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub process_rss_bytes: u64,
    pub logical_cpus: usize,
    pub physical_cpus: usize,
    pub numa_nodes: usize,
    pub numa_aligned: bool,
    pub num_workers: usize,
    pub rayon_threads_per_worker: usize,
    pub per_worker_budget_bytes: u128,
    pub budget_bytes: u128,
    pub wavefront_bytes: usize,
    pub decode_wave_rows: usize,
    pub remote_window: usize,
    pub extraction_batch_size: usize,
    pub shared_mmap_bytes: u64,
    pub extra_private_bytes: u64,
    pub leased_host_bytes: u64,
    pub oversubscribed: bool,
    pub low_ram_clamped: bool,
    pub ultra_low_ram_clamped: bool,
    pub storage_filesystem_kind: String,
    pub storage_medium: String,
    pub storage_read_strategy: String,
    pub storage_io_cap: Option<usize>,
    pub storage_probe_source: String,
    pub env_recommendations: BTreeMap<String, String>,
    pub warnings: Vec<String>,
}

/// Multi-worker process and Rayon thread pool sizing plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerPoolPlan {
    pub probe_source: String,
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub logical_cpus: usize,
    pub physical_cpus: usize,
    pub numa_nodes: usize,
    pub numa_aligned: bool,
    pub num_workers: usize,
    pub rayon_threads_per_worker: usize,
    pub per_worker_budget_bytes: u128,
    pub estimated_total_rss_bytes: u128,
    pub shared_mmap_bytes: u64,
    pub extra_private_bytes: u64,
    pub leased_host_bytes: u64,
    pub task_count: Option<usize>,
    pub waves: Option<usize>,
    pub oversubscribed: bool,
    pub low_ram_clamped: bool,
    pub env_recommendations: BTreeMap<String, String>,
    pub warnings: Vec<String>,
}

/// Result of closed-loop runtime RSS governor adjustment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustedWavefront {
    pub next_wave_rows: usize,
    pub next_wavefront_bytes: usize,
    pub action: String,
    pub rss_delta_bytes: u64,
    pub effective_budget_bytes: u128,
}

/// Thread-local active resource budget installed by `resource_budget(...)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveResourceBudget {
    pub max_mem_bytes: Option<u128>,
    pub num_workers: Option<usize>,
    pub max_threads: Option<usize>,
    pub wavefront_bytes: Option<usize>,
    pub shared_mmap_bytes: u64,
    pub extra_private_bytes: u64,
    pub low_ram_ceiling_bytes: Option<u64>,
    pub max_wavefront_bytes: Option<usize>,
}

static ACTIVE_SCOPED_BUDGET_DEPTH: AtomicUsize = AtomicUsize::new(0);
static NEXT_BUDGET_TOKEN: AtomicU64 = AtomicU64::new(1);
static NEXT_LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static SCOPED_BUDGET_STACK: RefCell<Vec<(u64, ActiveResourceBudget)>> = const { RefCell::new(Vec::new()) };
}

/// Push a scoped resource budget onto the current thread's stack, returning its token.
pub fn push_scoped_budget(budget: ActiveResourceBudget) -> u64 {
    let token = NEXT_BUDGET_TOKEN.fetch_add(1, Ordering::Relaxed);
    push_scoped_budget_with_token(token, budget);
    token
}

#[inline]
fn push_scoped_budget_with_token(token: u64, budget: ActiveResourceBudget) {
    SCOPED_BUDGET_STACK.with(|cell| {
        cell.borrow_mut().push((token, budget));
    });
    ACTIVE_SCOPED_BUDGET_DEPTH.fetch_add(1, Ordering::Release);
}

/// Pop a scoped resource budget from the current thread's stack (matching `token` if provided).
pub fn pop_scoped_budget(token: Option<u64>) {
    let removed = SCOPED_BUDGET_STACK.with(|cell| {
        let mut stack = cell.borrow_mut();
        match token {
            None => stack.pop().is_some(),
            Some(tok) => {
                if stack.last().is_some_and(|(t, _)| *t == tok) {
                    stack.pop();
                    true
                } else if let Some(pos) = stack.iter().rposition(|(t, _)| *t == tok) {
                    stack.remove(pos);
                    true
                } else {
                    false
                }
            }
        }
    });
    if removed {
        ACTIVE_SCOPED_BUDGET_DEPTH.fetch_sub(1, Ordering::Release);
    }
}

/// Fast-path check whether the current thread has an active scoped resource budget.
#[inline]
pub fn has_active_scoped_budget() -> bool {
    ACTIVE_SCOPED_BUDGET_DEPTH.load(Ordering::Acquire) > 0
        && SCOPED_BUDGET_STACK.with(|cell| !cell.borrow().is_empty())
}

/// Return the top-of-stack scoped resource budget on the current thread, if any.
#[inline]
pub fn current_scoped_budget() -> Option<ActiveResourceBudget> {
    if !has_active_scoped_budget() {
        return None;
    }
    SCOPED_BUDGET_STACK.with(|cell| cell.borrow().last().map(|(_, b)| b.clone()))
}

/// Run a closure with a borrowed reference to the active scoped resource budget, avoiding clones.
#[inline]
pub fn with_current_scoped_budget<R>(f: impl FnOnce(Option<&ActiveResourceBudget>) -> R) -> R {
    if !has_active_scoped_budget() {
        return f(None);
    }
    SCOPED_BUDGET_STACK.with(|cell| {
        let borrow = cell.borrow();
        f(borrow.last().map(|(_, b)| b))
    })
}

/// RAII guard for Rust-side scoped resource budgets.
pub struct ScopedBudgetGuard {
    token: u64,
}

impl ScopedBudgetGuard {
    pub fn push(budget: ActiveResourceBudget) -> Self {
        Self {
            token: push_scoped_budget(budget),
        }
    }
}

impl Drop for ScopedBudgetGuard {
    fn drop(&mut self) {
        pop_scoped_budget(Some(self.token));
    }
}

fn first_nonempty_env(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(val) = std::env::var(name) {
            if !val.trim().is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn parse_bool_env(raw: Option<&str>) -> Option<bool> {
    let val = raw?.trim().to_ascii_lowercase();
    match val.as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Resolve whether cooperative host leases should be consulted.
pub fn resolve_cooperative_leases(explicit: Option<bool>) -> bool {
    if let Some(v) = explicit {
        return v;
    }
    let env_val = first_nonempty_env(&["GRIBX_COOPERATIVE_LEASES", "SKYBORN_COOPERATIVE_LEASES"]);
    parse_bool_env(env_val.as_deref()).unwrap_or(false)
}

/// Parse Slurm CPU allocation string (e.g. `"16"`, `"16(x2)"`, `"16(x2),8"`, `"4,4"`)
/// for a given `node_id` (from `SLURM_NODEID`, defaulting to `0`).
pub fn parse_slurm_cpu_count(raw: &str, node_id: usize) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut expanded: Vec<usize> = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(open_idx) = t.find("(x") {
            let count_str = t[..open_idx].trim();
            let rest = t[open_idx + 2..].trim();
            let repeat_str = rest.strip_suffix(')')?;
            let count = count_str.parse::<usize>().ok()?;
            let repeat = repeat_str.trim().parse::<usize>().ok()?;
            if count == 0 || repeat == 0 {
                return None;
            }
            for _ in 0..repeat.min(1024) {
                expanded.push(count);
            }
        } else {
            let count = t.parse::<usize>().ok()?;
            if count == 0 {
                return None;
            }
            expanded.push(count);
        }
    }
    if expanded.is_empty() {
        None
    } else {
        expanded
            .get(node_id)
            .copied()
            .or_else(|| expanded.first().copied())
    }
}

/// Parse Slurm/HPC CPU count strings including `"16"`, `"16(x2)"`, and `"4,4"`.
pub fn parse_hpc_cpu_count(raw: Option<&str>) -> Option<usize> {
    let s = raw?.trim();
    parse_slurm_cpu_count(s, 0)
}

/// Parse LSF `LSB_MCPU_HOSTS` (`"hostA 8 hostB 8"`), preferring `local_host` if provided.
pub fn parse_lsf_mcpu_hosts(raw: Option<&str>, local_host: Option<&str>) -> Option<usize> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    let tokens: Vec<&str> = s.split_whitespace().collect();
    let mut first_count: Option<usize> = None;
    let short_local = local_host.map(|h| h.split('.').next().unwrap_or(h));
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        let host = tokens[i];
        if let Ok(cnt) = tokens[i + 1].parse::<usize>() {
            if cnt > 0 {
                if first_count.is_none() {
                    first_count = Some(cnt);
                }
                if let Some(lh) = short_local {
                    let short_h = host.split('.').next().unwrap_or(host);
                    if short_h.eq_ignore_ascii_case(lh) {
                        return Some(cnt);
                    }
                }
            }
        }
        i += 2;
    }
    first_count
}

/// Parse effective CPU concurrency from environment strings and hardware count.
pub fn parse_parallelism(
    rayon_threads: Option<&str>,
    slurm_cpus: Option<&str>,
    pbs_ncpus: Option<&str>,
    hw_cpus: usize,
) -> usize {
    for raw in [rayon_threads, slurm_cpus, pbs_ncpus].into_iter().flatten() {
        if let Some(n) = parse_hpc_cpu_count(Some(raw)) {
            return n;
        }
    }
    hw_cpus.max(1)
}

/// Determine host/scheduler CPU allocation excluding per-process `RAYON_NUM_THREADS`.
#[expect(
    clippy::too_many_arguments,
    reason = "accepts explicit SLURM/PBS/LSF/SGE scheduler environment variables for deterministic unit testing"
)]
pub fn allocation_parallelism_with_node(
    slurm_cpus_per_task: Option<&str>,
    slurm_cpus_on_node: Option<&str>,
    slurm_nodeid: Option<&str>,
    pbs_ncpus: Option<&str>,
    lsf_nproc: Option<&str>,
    lsf_mcpu_hosts: Option<&str>,
    sge_nslots: Option<&str>,
    hw_cpus: usize,
) -> usize {
    let node_id = slurm_nodeid
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);
    for raw in [slurm_cpus_per_task, slurm_cpus_on_node]
        .into_iter()
        .flatten()
    {
        if let Some(n) = parse_slurm_cpu_count(raw, node_id) {
            return n;
        }
    }
    if let Some(n) = parse_hpc_cpu_count(pbs_ncpus) {
        return n;
    }
    let local_host = std::env::var("HOSTNAME").ok();
    if let Some(n) = parse_lsf_mcpu_hosts(lsf_mcpu_hosts, local_host.as_deref()) {
        return n;
    }
    for raw in [lsf_nproc, sge_nslots].into_iter().flatten() {
        if let Some(n) = parse_hpc_cpu_count(Some(raw)) {
            return n;
        }
    }
    hw_cpus.max(1)
}

/// Determine host/scheduler CPU allocation excluding per-process `RAYON_NUM_THREADS`.
pub fn allocation_parallelism(
    slurm_cpus_per_task: Option<&str>,
    slurm_cpus_on_node: Option<&str>,
    pbs_ncpus: Option<&str>,
    lsf_nproc: Option<&str>,
    lsf_mcpu_hosts: Option<&str>,
    sge_nslots: Option<&str>,
    hw_cpus: usize,
) -> usize {
    allocation_parallelism_with_node(
        slurm_cpus_per_task,
        slurm_cpus_on_node,
        None,
        pbs_ncpus,
        lsf_nproc,
        lsf_mcpu_hosts,
        sge_nslots,
        hw_cpus,
    )
}

/// Probe host or batch-scheduler CPU allocation excluding `RAYON_NUM_THREADS`.
pub fn probe_allocation_parallelism() -> usize {
    static HW_PARALLELISM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let hw = *HW_PARALLELISM.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let slurm_task = std::env::var("SLURM_CPUS_PER_TASK").ok();
    let slurm_node = std::env::var("SLURM_CPUS_ON_NODE").ok();
    let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
    let pbs_env = std::env::var("PBS_NCPUS").ok();
    let lsf_nproc = std::env::var("LSB_DJOB_NUMPROC").ok();
    let lsf_mcpu = std::env::var("LSB_MCPU_HOSTS").ok();
    let sge_nslots = std::env::var("NSLOTS").ok();
    allocation_parallelism_with_node(
        slurm_task.as_deref(),
        slurm_node.as_deref(),
        slurm_nodeid.as_deref(),
        pbs_env.as_deref(),
        lsf_nproc.as_deref(),
        lsf_mcpu.as_deref(),
        sge_nslots.as_deref(),
        hw,
    )
}

#[inline]
fn effective_parallelism_with_alloc(allocation_cpus: usize) -> usize {
    if let Ok(raw) = std::env::var("RAYON_NUM_THREADS") {
        if let Some(n) = parse_hpc_cpu_count(Some(&raw)) {
            return n;
        }
    }
    allocation_cpus.max(1)
}

/// Determine effective CPU concurrency from `RAYON_NUM_THREADS`, scheduler env vars, and hardware.
pub fn effective_parallelism() -> usize {
    effective_parallelism_with_alloc(probe_allocation_parallelism())
}

/// Resolve effective worker count from explicit `num_workers` or env precedence
/// (`GRIBX_NUM_WORKERS` -> `SKYBORN_NUM_WORKERS` -> `FULLPOS_NUM_WORKERS`).
pub fn resolve_num_workers_from_env(
    explicit: Option<usize>,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
    fullpos_env: Option<&str>,
) -> Result<usize> {
    if let Some(w) = explicit {
        if w == 0 {
            return Err(PlannerError::InvalidArgument(
                "num_workers must be positive".to_string(),
            ));
        }
        return Ok(w);
    }
    for (name, val) in [
        ("GRIBX_NUM_WORKERS", gribx_env),
        ("SKYBORN_NUM_WORKERS", skyborn_env),
        ("FULLPOS_NUM_WORKERS", fullpos_env),
    ] {
        if let Some(raw) = val {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(w) = trimmed.parse::<usize>() {
                    if w > 0 {
                        return Ok(w);
                    }
                }
                return Err(PlannerError::InvalidArgument(format!(
                    "{name} must be a positive integer, got {trimmed:?}"
                )));
            }
        }
    }
    Ok(1)
}

/// Resolve effective worker count from environment variables.
pub fn resolve_num_workers(explicit: Option<usize>) -> Result<usize> {
    let gribx_env = std::env::var("GRIBX_NUM_WORKERS").ok();
    let skyborn_env = std::env::var("SKYBORN_NUM_WORKERS").ok();
    let fullpos_env = std::env::var("FULLPOS_NUM_WORKERS").ok();
    resolve_num_workers_from_env(
        explicit,
        gribx_env.as_deref(),
        skyborn_env.as_deref(),
        fullpos_env.as_deref(),
    )
}

fn resolve_optional_env_workers(
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
    fullpos_env: Option<&str>,
) -> Result<Option<usize>> {
    for (name, val) in [
        ("GRIBX_NUM_WORKERS", gribx_env),
        ("SKYBORN_NUM_WORKERS", skyborn_env),
        ("FULLPOS_NUM_WORKERS", fullpos_env),
    ] {
        if let Some(raw) = val {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(w) = trimmed.parse::<usize>() {
                    if w > 0 {
                        return Ok(Some(w));
                    }
                }
                return Err(PlannerError::InvalidArgument(format!(
                    "{name} must be a positive integer, got {trimmed:?}"
                )));
            }
        }
    }
    Ok(None)
}

fn parse_positive_usize_opt(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

/// Return scoped thread cap if an active `resource_budget` constrains `max_threads` or `num_workers > 1`.
///
/// Zero-cost (`None` via single relaxed/acquire atomic load) when no scoped budget is active.
#[inline]
pub fn scoped_thread_cap() -> Option<usize> {
    if !has_active_scoped_budget() {
        return None;
    }
    with_current_scoped_budget(|opt| {
        let b = opt?;
        if let Some(t) = b.max_threads {
            return Some(t.max(1));
        }
        if let Some(w) = b.num_workers {
            if w > 1 {
                let alloc = probe_allocation_parallelism();
                return Some((alloc / w).max(1));
            }
        }
        None
    })
}

struct PoolBudgetGuard<'a> {
    pool: &'a rayon::ThreadPool,
    token: Option<u64>,
}

impl Drop for PoolBudgetGuard<'_> {
    fn drop(&mut self) {
        if let Some(tok) = self.token.take() {
            self.pool.broadcast(|_| {
                pop_scoped_budget(Some(tok));
            });
        }
    }
}

#[cold]
#[inline(never)]
fn install_in_capped_pool(limit: usize, f: &mut (dyn FnMut() + Send)) {
    let inherited = current_scoped_budget();
    if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(limit).build() {
        let _guard = inherited.map(|budget| {
            let tok = NEXT_BUDGET_TOKEN.fetch_add(1, Ordering::Relaxed);
            pool.broadcast(|_| {
                push_scoped_budget_with_token(tok, budget.clone());
            });
            PoolBudgetGuard {
                pool: &pool,
                token: Some(tok),
            }
        });
        pool.install(f);
    } else {
        f();
    }
}

/// Execute `f` inside a thread-capped Rayon pool when `cap` constrains threads
/// below the global Rayon pool; otherwise run `f` directly with zero overhead.
#[inline]
pub fn run_with_thread_cap<R: Send>(cap: Option<usize>, f: impl FnOnce() -> R + Send) -> R {
    let mut f = Some(f);
    let mut out: Option<R> = None;
    let mut run = || {
        if let Some(cb) = f.take() {
            out = Some(cb());
        }
    };
    if let Some(limit) = cap {
        let limit = limit.max(1);
        if limit < rayon::current_num_threads() {
            install_in_capped_pool(limit, &mut run);
            #[expect(
                clippy::expect_used,
                reason = "install_in_capped_pool always invokes run synchronously"
            )]
            return out.expect("run_with_thread_cap output populated");
        }
    }
    run();
    #[expect(
        clippy::expect_used,
        reason = "run() always populates out on the current thread"
    )]
    out.expect("run_with_thread_cap output populated")
}

/// Execute `f` inside a thread-capped Rayon pool when an active scoped `resource_budget`
/// constrains threads below the global Rayon pool; otherwise run `f` directly with zero overhead.
#[inline]
pub fn run_with_scoped_threads<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    run_with_thread_cap(scoped_thread_cap(), f)
}

/// Resolve auto default worker thread cap (`GRIBX_MAX_DEFAULT_WORKERS` -> `SKYBORN_MAX_DEFAULT_WORKERS` -> 16; `0` = uncapped).
pub fn resolve_max_default_workers_from_env(
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Option<usize> {
    for raw in [gribx_env, skyborn_env].into_iter().flatten() {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(n) = trimmed.parse::<usize>() {
                return if n == 0 { None } else { Some(n) };
            }
        }
    }
    Some(DEFAULT_MAX_DEFAULT_WORKERS)
}

fn resolve_max_wavefront_bytes_and_configured_from_env(
    explicit: Option<usize>,
    scoped_max_wf: Option<usize>,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> (Option<usize>, bool) {
    if let Some(v) = explicit {
        return (if v == 0 { None } else { Some(v) }, true);
    }
    if let Some(v) = scoped_max_wf {
        return (if v == 0 { None } else { Some(v) }, true);
    }
    for raw in [gribx_env, skyborn_env].into_iter().flatten() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "0" {
            return (None, true);
        }
        if let Some(bytes) = parse_memory_size_string(trimmed, 1) {
            return (Some(bytes.min(usize::MAX as u64).max(1) as usize), true);
        }
    }
    (Some(DEFAULT_WAVEFRONT_CAP_BYTES), false)
}

/// Resolve max wavefront cap (`None` means uncapped up to effective budget).
pub fn resolve_max_wavefront_bytes_from_env(
    explicit: Option<usize>,
    scoped_max_wf: Option<usize>,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Option<usize> {
    resolve_max_wavefront_bytes_and_configured_from_env(
        explicit,
        scoped_max_wf,
        gribx_env,
        skyborn_env,
    )
    .0
}

fn resolve_ceiling_bytes(
    explicit: Option<u64>,
    scoped: Option<u64>,
    envs: &[Option<&str>],
    default_bytes: u64,
) -> Option<u64> {
    if let Some(v) = explicit {
        return if v == 0 { None } else { Some(v) };
    }
    if let Some(v) = scoped {
        return if v == 0 { None } else { Some(v) };
    }
    for raw in envs.iter().flatten() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "0" {
            return None;
        }
        if let Some(bytes) = parse_memory_size_string(trimmed, 1) {
            return Some(bytes);
        }
    }
    Some(default_bytes)
}

/// Resolve low-RAM single-worker ceiling (`None` disables clamping when `0` is configured).
pub fn resolve_low_ram_ceiling_from_env(
    explicit: Option<u64>,
    scoped: Option<u64>,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
    fullpos_env: Option<&str>,
) -> Option<u64> {
    resolve_ceiling_bytes(
        explicit,
        scoped,
        &[gribx_env, skyborn_env, fullpos_env],
        LOW_RAM_SINGLE_WORKER_CEILING,
    )
}

/// Resolve ultra-low-RAM single-message downshift ceiling (`None` disables when `0` is configured).
pub fn resolve_ultra_low_ram_ceiling_from_env(
    explicit: Option<u64>,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
    fullpos_env: Option<&str>,
) -> Option<u64> {
    resolve_ceiling_bytes(
        explicit,
        None,
        &[gribx_env, skyborn_env, fullpos_env],
        DEFAULT_ULTRA_LOW_RAM_CEILING_BYTES,
    )
}

fn resolve_worker_min_budget_from_env(
    explicit: Option<u64>,
    per_task_bytes: u64,
    safe_pool: u128,
    gribx_env: Option<&str>,
    skyborn_env: Option<&str>,
) -> Result<u128> {
    if let Some(v) = explicit {
        if v == 0 {
            return Err(PlannerError::InvalidArgument(
                "min_worker_budget_bytes must be positive".to_string(),
            ));
        }
        return Ok(v as u128);
    }
    for raw in [gribx_env, skyborn_env].into_iter().flatten() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(bytes) = parse_memory_size_string(trimmed, 1) {
            return Ok((bytes as u128).max(per_task_bytes as u128).max(1));
        }
    }
    if per_task_bytes > 0 {
        Ok(per_task_bytes as u128)
    } else {
        Ok(DEFAULT_WORKER_MIN_BUDGET.min(safe_pool))
    }
}

/// Deterministic helper for `effective_workers` supporting injected env overrides.
pub fn effective_workers_with_env(
    explicit: Option<usize>,
    scoped_cap: Option<usize>,
    rayon_threads_env: Option<&str>,
    gribx_max_default_env: Option<&str>,
    skyborn_max_default_env: Option<&str>,
    alloc_cpus: usize,
    num_workers: usize,
) -> usize {
    if let Some(w) = explicit {
        return w.max(1);
    }
    if let Some(cap) = scoped_cap {
        return cap.max(1);
    }
    if let Some(n) = parse_positive_usize_opt(rayon_threads_env) {
        return n.max(1);
    }
    let raw = (alloc_cpus.max(1) / num_workers.max(1)).max(1);
    match resolve_max_default_workers_from_env(gribx_max_default_env, skyborn_max_default_env) {
        Some(cap) => raw.min(cap).max(1),
        None => raw,
    }
}

/// Resolve effective Rayon worker thread count honoring explicit `workers`, active scoped budget,
/// `RAYON_NUM_THREADS`, scheduler allocation, and `num_workers` partitioning.
pub fn effective_workers(explicit: Option<usize>) -> usize {
    if let Some(w) = explicit {
        return w.max(1);
    }
    let scoped_cap = scoped_thread_cap();
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    let gribx_max_def = std::env::var("GRIBX_MAX_DEFAULT_WORKERS").ok();
    let skyborn_max_def = std::env::var("SKYBORN_MAX_DEFAULT_WORKERS").ok();
    let alloc = probe_allocation_parallelism();
    let workers = resolve_num_workers(None).unwrap_or(1);
    effective_workers_with_env(
        None,
        scoped_cap,
        rayon_env.as_deref(),
        gribx_max_def.as_deref(),
        skyborn_max_def.as_deref(),
        alloc,
        workers,
    )
}

/// Resolve effective write wavefront byte cap honoring explicit `> 0`, active scoped budget,
/// `GRIBX_MAX_WAVEFRONT_BYTES` / `SKYBORN_MAX_WAVEFRONT_BYTES`, and live host/cgroup pressure.
pub fn effective_write_wavefront_bytes(explicit: usize) -> usize {
    if explicit > 0 {
        return explicit;
    }
    let gribx_wf_env = std::env::var("GRIBX_MAX_WAVEFRONT_BYTES").ok();
    let skyborn_wf_env = std::env::var("SKYBORN_MAX_WAVEFRONT_BYTES").ok();
    enum ScopedWfChoice {
        Explicit(usize),
        Derived(usize),
        None,
    }
    let scoped_choice = with_current_scoped_budget(|opt| {
        let Some(b) = opt else {
            return ScopedWfChoice::None;
        };
        if let Some(explicit_wf) = b.wavefront_bytes {
            if explicit_wf > 0 {
                return ScopedWfChoice::Explicit(explicit_wf);
            }
        }
        if let Some(max_mem) = b.max_mem_bytes {
            let w = b.num_workers.unwrap_or(1).max(1) as u128;
            let per_worker = max_mem.saturating_sub(b.shared_mmap_bytes as u128) / w;
            let eff = per_worker
                .saturating_sub(b.extra_private_bytes as u128)
                .max(64 * 1024);
            let raw = (eff / 2).clamp(64 * 1024, usize::MAX as u128) as usize;
            let cap_opt = resolve_max_wavefront_bytes_from_env(
                None,
                b.max_wavefront_bytes,
                gribx_wf_env.as_deref(),
                skyborn_wf_env.as_deref(),
            );
            return ScopedWfChoice::Derived(match cap_opt {
                Some(cap) => raw.min(cap).max(64 * 1024),
                None => raw,
            });
        }
        ScopedWfChoice::None
    });

    match scoped_choice {
        ScopedWfChoice::Explicit(wf) | ScopedWfChoice::Derived(wf) => return wf,
        ScopedWfChoice::None => {}
    }

    let scoped_max_wf = with_current_scoped_budget(|opt| opt.and_then(|b| b.max_wavefront_bytes));
    let cap_opt = resolve_max_wavefront_bytes_from_env(
        None,
        scoped_max_wf,
        gribx_wf_env.as_deref(),
        skyborn_wf_env.as_deref(),
    );
    let mem = probe_system_memory();
    let safe = (mem.available_bytes as u128 / 4).max(1024 * 1024);
    let capped = match cap_opt {
        Some(cap) => safe.min(cap as u128),
        None => safe.min(mem.available_bytes.max(1024 * 1024) as u128),
    };
    capped.min(usize::MAX as u128) as usize
}

/// Parse `/proc/meminfo` text into `(total_bytes, available_bytes)`.
pub fn parse_proc_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut mem_total: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut mem_free: Option<u64> = None;
    let mut buffers: Option<u64> = None;
    let mut cached: Option<u64> = None;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let slot = match key {
            "MemTotal:" => &mut mem_total,
            "MemAvailable:" => &mut mem_available,
            "MemFree:" => &mut mem_free,
            "Buffers:" => &mut buffers,
            "Cached:" => &mut cached,
            _ => continue,
        };
        let Some(val_str) = parts.next() else {
            continue;
        };
        if let Ok(kb) = val_str.parse::<u64>() {
            *slot = Some(kb.saturating_mul(1024));
        }
        if mem_total.is_some() && mem_available.is_some() {
            break;
        }
    }

    let total = mem_total.filter(|&v| v > 0)?;
    let avail = match mem_available {
        Some(ma) => ma,
        None => {
            if mem_free.is_none() && buffers.is_none() && cached.is_none() {
                return None;
            }
            mem_free
                .unwrap_or(0)
                .saturating_add(buffers.unwrap_or(0))
                .saturating_add(cached.unwrap_or(0))
        }
    };
    Some((total, avail.min(total)))
}

/// Parse `/proc/self/status` for `VmRSS` in bytes.
pub fn parse_proc_self_status_rss(content: &str) -> Option<u64> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let mut parts = rest.split_whitespace();
            if let Some(val_str) = parts.next() {
                if let Ok(kb) = val_str.parse::<u64>() {
                    return Some(kb.saturating_mul(1024));
                }
            }
        }
    }
    None
}

/// Parse `/proc/self/cgroup` into `(cgroup_v2_rel_path, cgroup_v1_memory_rel_path)`.
pub fn parse_proc_self_cgroup(content: &str) -> (Option<String>, Option<String>) {
    let mut v2_path: Option<String> = None;
    let mut v1_mem_path: Option<String> = None;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut fields = trimmed.splitn(3, ':');
        let (Some(id), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if id == "0" && controllers.is_empty() && v2_path.is_none() {
            v2_path = Some(path.trim().to_string());
        } else if controllers.split(',').any(|c| c == "memory") && v1_mem_path.is_none() {
            v1_mem_path = Some(path.trim().to_string());
        }
    }
    (v2_path, v1_mem_path)
}

/// Parse a cgroup v2 memory control file (`memory.max`, `memory.high`, or `memory.current`).
pub fn parse_cgroup_v2_value(content: &str) -> Option<u64> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("max") {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parse a cgroup v1 `memory.limit_in_bytes` value, filtering kernel unlimited sentinels.
pub fn parse_cgroup_v1_limit(content: &str, host_total: u64) -> Option<u64> {
    let val = content.trim().parse::<u64>().ok()?;
    if val == 0 || val >= (1u64 << 58) {
        return None;
    }
    if host_total > 0 && val > host_total.saturating_mul(2) {
        return None;
    }
    Some(val)
}

/// Aggregate nested cgroup ancestor samples into `(limit_bytes, usage_bytes, avail_bytes)`.
pub fn resolve_nested_cgroup_limits(
    levels: &[CgroupLevelSample],
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut tightest_limit: Option<u64> = None;
    let mut tightest_avail: Option<u64> = None;
    let mut corresponding_usage: Option<u64> = None;
    let mut fallback_leaf_usage: Option<u64> = None;

    for sample in levels {
        if sample.usage_bytes.is_some() {
            fallback_leaf_usage = sample.usage_bytes;
        }
        let eff_limit = match (sample.limit_bytes, sample.high_bytes) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let Some(lim) = eff_limit.filter(|&v| v > 0) else {
            continue;
        };
        tightest_limit = Some(match tightest_limit {
            Some(prev) => prev.min(lim),
            None => lim,
        });
        if let Some(usage) = sample.usage_bytes {
            let headroom = lim.saturating_sub(usage);
            let replace = match tightest_avail {
                Some(prev) => headroom < prev,
                None => true,
            };
            if replace {
                tightest_avail = Some(headroom);
                corresponding_usage = Some(usage);
            }
        }
    }

    (
        tightest_limit,
        corresponding_usage.or(fallback_leaf_usage),
        tightest_avail,
    )
}

/// Parse a memory limit string such as `"4096"`, `"16GB"`, `"512MiB"`, or `"1048576K"`.
pub fn parse_memory_size_string(raw: &str, default_unit_bytes: u128) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let split_idx = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let (num_str, unit_raw) = s.split_at(split_idx);
    if num_str.is_empty() {
        return None;
    }
    let unit = unit_raw.trim().to_ascii_lowercase();
    let mult: u128 = match unit.as_str() {
        "" => default_unit_bytes.max(1),
        "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => MIB as u128,
        "g" | "gb" | "gib" => GIB as u128,
        "t" | "tb" | "tib" => (GIB as u128) * 1024,
        _ => return None,
    };

    if let Ok(int_val) = num_str.parse::<u128>() {
        if int_val == 0 {
            return None;
        }
        let bytes = int_val.saturating_mul(mult).min(u64::MAX as u128) as u64;
        return Some(bytes);
    }

    let float_val = num_str.parse::<f64>().ok()?;
    if !float_val.is_finite() || float_val <= 0.0 {
        return None;
    }
    let bytes_f = (float_val * (mult as f64)).floor();
    if !bytes_f.is_finite() || bytes_f < 1.0 {
        return None;
    }
    Some(bytes_f.min(u64::MAX as f64) as u64)
}

/// Parse LSF memory limit (`LSB_MAX_MEM_RUSAGE`) honoring `LSF_UNIT_FOR_LIMITS`
/// (`B`/`KB`/`MB`/`GB`/`TB`; LSF defaults to KiB when a bare integer is given).
pub fn parse_lsf_memory_limit(raw: &str, unit_for_limits: Option<&str>) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.chars().any(|c| c.is_ascii_alphabetic()) {
        return parse_memory_size_string(s, 1);
    }
    let default_mult: u128 = match unit_for_limits
        .map(|u| u.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("b") => 1,
        Some("m") | Some("mb") | Some("mib") => MIB as u128,
        Some("g") | Some("gb") | Some("gib") => GIB as u128,
        Some("t") | Some("tb") | Some("tib") => (GIB as u128) * 1024,
        _ => 1024,
    };
    parse_memory_size_string(s, default_mult)
}

/// Resolve HPC batch scheduler memory limits across Slurm, PBS, LSF, and SGE.
#[expect(
    clippy::too_many_arguments,
    reason = "accepts explicit SLURM/PBS/LSF/SGE memory environment variables for deterministic unit testing"
)]
pub fn parse_hpc_memory_limit_full(
    slurm_mem_per_node: Option<&str>,
    slurm_mem_per_cpu: Option<&str>,
    slurm_cpus: Option<&str>,
    slurm_nodeid: Option<&str>,
    pbs_vmem: Option<&str>,
    lsf_max_mem_rusage: Option<&str>,
    lsf_unit_for_limits: Option<&str>,
    sge_h_vmem: Option<&str>,
    logical_cpus: usize,
) -> Option<(u64, &'static str)> {
    let mut best: Option<(u64, &'static str)> = None;
    let update_best = |best: &mut Option<(u64, &'static str)>, val: u64, src: &'static str| {
        *best = Some(match *best {
            Some((prev, prev_src)) if prev <= val => (prev, prev_src),
            _ => (val, src),
        });
    };
    let node_id = slurm_nodeid
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0);

    if let Some(raw) = slurm_mem_per_node {
        if let Some(bytes) = parse_memory_size_string(raw, MIB as u128) {
            update_best(&mut best, bytes, "linux_slurm");
        }
    }

    if let Some(raw) = slurm_mem_per_cpu {
        if let Some(per_cpu) = parse_memory_size_string(raw, MIB as u128) {
            let cpus = slurm_cpus
                .and_then(|s| parse_slurm_cpu_count(s, node_id))
                .map(|c| c as u64)
                .unwrap_or(logical_cpus.max(1) as u64);
            update_best(&mut best, per_cpu.saturating_mul(cpus), "linux_slurm");
        }
    }

    if let Some(raw) = pbs_vmem {
        if let Some(bytes) = parse_memory_size_string(raw, 1) {
            update_best(&mut best, bytes, "linux_pbs");
        }
    }

    if let Some(raw) = lsf_max_mem_rusage {
        if let Some(bytes) = parse_lsf_memory_limit(raw, lsf_unit_for_limits) {
            update_best(&mut best, bytes, "linux_lsf");
        }
    }

    if let Some(raw) = sge_h_vmem {
        if let Some(bytes) = parse_memory_size_string(raw, 1) {
            update_best(&mut best, bytes, "linux_sge");
        }
    }

    best
}

/// Parse Linux sysfs CPU/NUMA range lists like `"0-1"`, `"0,2-3"`, or `"0"`.
pub fn parse_sysfs_id_list(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut ids = BTreeSet::new();
    for part in s.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a_str, b_str)) = p.split_once('-') {
            let a: usize = a_str.trim().parse().ok()?;
            let b: usize = b_str.trim().parse().ok()?;
            if a <= b && (b - a) <= 65536 {
                for id in a..=b {
                    ids.insert(id);
                }
            }
        } else {
            let id: usize = p.parse().ok()?;
            ids.insert(id);
        }
    }
    if ids.is_empty() {
        None
    } else {
        Some(ids.len())
    }
}

#[cfg(target_os = "linux")]
fn scan_linux_topology() -> (Option<usize>, usize) {
    let mut cores = BTreeSet::<(usize, usize)>::new();
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else {
                continue;
            };
            let Some(suffix) = name.strip_prefix("cpu") else {
                continue;
            };
            if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let cpu_dir = entry.path();
            if let Ok(online) = fs::read_to_string(cpu_dir.join("online")) {
                if online.trim() == "0" {
                    continue;
                }
            }
            let topo = cpu_dir.join("topology");
            let Ok(core_raw) = fs::read_to_string(topo.join("core_id")) else {
                continue;
            };
            let Ok(core_id) = core_raw.trim().parse::<usize>() else {
                continue;
            };
            let pkg_id = fs::read_to_string(topo.join("physical_package_id"))
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(0);
            cores.insert((pkg_id, core_id));
        }
    }
    let detected_physical_cores = (!cores.is_empty()).then_some(cores.len());

    let numa_nodes = fs::read_to_string("/sys/devices/system/node/online")
        .ok()
        .and_then(|s| parse_sysfs_id_list(&s))
        .or_else(|| {
            fs::read_dir("/sys/devices/system/node").ok().map(|rd| {
                rd.flatten()
                    .filter(|e| {
                        e.file_name()
                            .to_str()
                            .and_then(|n| n.strip_prefix("node"))
                            .is_some_and(|rest| {
                                !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
                            })
                    })
                    .count()
            })
        })
        .unwrap_or(1)
        .max(1);

    (detected_physical_cores, numa_nodes)
}

#[cfg(any(target_os = "linux", test))]
#[inline]
fn resolve_linux_topology(
    detected_physical_cores: Option<usize>,
    numa_nodes: usize,
    fallback_cpus: usize,
) -> (usize, usize) {
    let physical_cpus = match detected_physical_cores {
        Some(c) if c > 0 => c,
        _ => fallback_cpus.max(1),
    };
    (physical_cpus, numa_nodes.max(1))
}

#[cfg(target_os = "linux")]
fn probe_linux_topology(fallback_cpus: usize) -> (usize, usize) {
    static LINUX_TOPOLOGY_CACHE: std::sync::OnceLock<(Option<usize>, usize)> =
        std::sync::OnceLock::new();
    let &(detected_physical_cores, numa_nodes) =
        LINUX_TOPOLOGY_CACHE.get_or_init(scan_linux_topology);
    resolve_linux_topology(detected_physical_cores, numa_nodes, fallback_cpus)
}

#[cfg(target_os = "linux")]
fn probe_linux_cgroup_fs(
    root: &Path,
    rel_path: &str,
    is_v2: bool,
    host_total: u64,
) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut dirs = vec![root.to_path_buf()];
    let mut cur = root.to_path_buf();
    for seg in rel_path.trim_start_matches('/').split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        cur.push(seg);
        dirs.push(cur.clone());
    }

    let mut samples = Vec::with_capacity(dirs.len());
    for dir in dirs {
        if is_v2 {
            let max_v = fs::read_to_string(dir.join("memory.max"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s))
                .filter(|&v| v > 0);
            let high_v = fs::read_to_string(dir.join("memory.high"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s))
                .filter(|&v| v > 0);
            let cur_v = fs::read_to_string(dir.join("memory.current"))
                .ok()
                .and_then(|s| parse_cgroup_v2_value(&s));
            samples.push(CgroupLevelSample {
                limit_bytes: max_v,
                high_bytes: high_v,
                usage_bytes: cur_v,
            });
        } else {
            let lim_v = fs::read_to_string(dir.join("memory.limit_in_bytes"))
                .ok()
                .and_then(|s| parse_cgroup_v1_limit(&s, host_total));
            let cur_v = fs::read_to_string(dir.join("memory.usage_in_bytes"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            samples.push(CgroupLevelSample {
                limit_bytes: lim_v,
                high_bytes: None,
                usage_bytes: cur_v,
            });
        }
    }

    resolve_nested_cgroup_limits(&samples)
}

#[cfg(target_os = "linux")]
fn probe_system_memory_impl() -> SystemMemoryInfo {
    let allocation_cpus = probe_allocation_parallelism();
    let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
    let (physical_cpus, numa_nodes) = probe_linux_topology(allocation_cpus);

    let meminfo = fs::read_to_string("/proc/meminfo").ok();
    let Some((host_total, host_avail)) = meminfo.as_deref().and_then(parse_proc_meminfo) else {
        return fallback_memory_info(logical_cpus, allocation_cpus);
    };

    let process_rss_bytes = fs::read_to_string("/proc/self/status")
        .ok()
        .as_deref()
        .and_then(parse_proc_self_status_rss)
        .unwrap_or(0);

    let cgroup_text = fs::read_to_string("/proc/self/cgroup").ok();
    let (v2_rel, v1_rel) = cgroup_text
        .as_deref()
        .map(parse_proc_self_cgroup)
        .unwrap_or((None, None));

    let mut cgroup_limit_bytes: Option<u64> = None;
    let mut cgroup_usage_bytes: Option<u64> = None;
    let mut cgroup_avail: Option<u64> = None;
    let mut cgroup_source = "linux_proc_meminfo";

    if let Some(rel) = v2_rel {
        let v2_root = Path::new("/sys/fs/cgroup");
        if v2_root.join("cgroup.controllers").exists() || v2_root.join("memory.current").exists() {
            let (lim, use_b, avail_b) = probe_linux_cgroup_fs(v2_root, &rel, true, host_total);
            if lim.is_some() {
                cgroup_limit_bytes = lim;
                cgroup_usage_bytes = use_b;
                cgroup_avail = avail_b;
                cgroup_source = "linux_cgroup_v2";
            }
        }
    }
    if cgroup_limit_bytes.is_none() {
        if let Some(rel) = v1_rel {
            let v1_root = Path::new("/sys/fs/cgroup/memory");
            if v1_root.exists() {
                let (lim, use_b, avail_b) = probe_linux_cgroup_fs(v1_root, &rel, false, host_total);
                if lim.is_some() {
                    cgroup_limit_bytes = lim;
                    cgroup_usage_bytes = use_b;
                    cgroup_avail = avail_b;
                    cgroup_source = "linux_cgroup_v1";
                }
            }
        }
    }

    let slurm_node = std::env::var("SLURM_MEM_PER_NODE").ok();
    let slurm_cpu = std::env::var("SLURM_MEM_PER_CPU").ok();
    let slurm_cpus = std::env::var("SLURM_CPUS_PER_TASK")
        .ok()
        .or_else(|| std::env::var("SLURM_CPUS_ON_NODE").ok());
    let slurm_nodeid = std::env::var("SLURM_NODEID").ok();
    let pbs_vmem = std::env::var("PBS_VMEM")
        .ok()
        .or_else(|| std::env::var("PBS_RESC_MEM").ok());
    let lsf_mem = std::env::var("LSB_MAX_MEM_RUSAGE").ok();
    let lsf_unit = std::env::var("LSF_UNIT_FOR_LIMITS").ok();
    let sge_vmem = std::env::var("SGE_HGR_h_vmem").ok();
    let sched = parse_hpc_memory_limit_full(
        slurm_node.as_deref(),
        slurm_cpu.as_deref(),
        slurm_cpus.as_deref(),
        slurm_nodeid.as_deref(),
        pbs_vmem.as_deref(),
        lsf_mem.as_deref(),
        lsf_unit.as_deref(),
        sge_vmem.as_deref(),
        logical_cpus,
    );

    let mut total_bytes = host_total;
    let mut available_bytes = host_avail;
    let mut probe_source = "linux_proc_meminfo".to_string();

    if let Some(cg_lim) = cgroup_limit_bytes {
        total_bytes = total_bytes.min(cg_lim);
        if let Some(cg_av) = cgroup_avail {
            if cg_av < available_bytes {
                available_bytes = cg_av;
                probe_source = cgroup_source.to_string();
            }
        } else {
            let est_av = cg_lim.saturating_sub(process_rss_bytes);
            if est_av < available_bytes {
                available_bytes = est_av;
                probe_source = cgroup_source.to_string();
            }
        }
    }

    let scheduler_limit_bytes = sched.map(|(lim, _)| lim);
    if let Some((sched_lim, sched_src)) = sched {
        total_bytes = total_bytes.min(sched_lim);
        let sched_avail = sched_lim.saturating_sub(process_rss_bytes);
        if sched_avail < available_bytes {
            available_bytes = sched_avail;
            probe_source = sched_src.to_string();
        }
    }

    available_bytes = available_bytes.min(total_bytes);

    SystemMemoryInfo {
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
        compressed_bytes: None,
        probe_source,
    }
}

#[cfg(target_os = "macos")]
mod macos_probe {
    use super::{
        effective_parallelism_with_alloc, fallback_memory_info, probe_allocation_parallelism,
        SystemMemoryInfo,
    };
    use core::ffi::{c_char, c_void};

    const HOST_VM_INFO64: i32 = 4;
    const MACH_TASK_BASIC_INFO: i32 = 20;

    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64Rev1 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTimeValue {
        seconds: i32,
        microseconds: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: MachTimeValue,
        system_time: MachTimeValue,
        policy: i32,
        suspend_count: i32,
    }

    const _: () = assert!(core::mem::size_of::<VmStatistics64Rev1>() == 152);
    const _: () = assert!(core::mem::size_of::<MachTaskBasicInfo>() == 48);

    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: i32,
            task_info_out: *mut i32,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }

    fn sysctl_u32(name: &[u8]) -> Option<u32> {
        let mut val: u32 = 0;
        let mut size = core::mem::size_of::<u32>();
        // SAFETY: `name` is a NUL-terminated static sysctl key and `val`/`size` are valid stack pointers.
        let ok = unsafe {
            sysctlbyname(
                name.as_ptr().cast::<c_char>(),
                (&mut val as *mut u32).cast::<c_void>(),
                &mut size,
                core::ptr::null(),
                0,
            ) == 0
        };
        if ok && val > 0 {
            Some(val)
        } else {
            None
        }
    }

    pub fn probe_rss() -> u64 {
        let mut tinfo = MachTaskBasicInfo::default();
        let mut tcount =
            (core::mem::size_of::<MachTaskBasicInfo>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `tinfo` is a valid repr(C) buffer and `tcount` matches its size in i32 units.
        let task_ok = unsafe {
            task_info(
                mach_task_self(),
                MACH_TASK_BASIC_INFO,
                (&mut tinfo as *mut MachTaskBasicInfo).cast::<i32>(),
                &mut tcount,
            ) == 0
        };
        if task_ok {
            tinfo.resident_size
        } else {
            0
        }
    }

    pub fn probe() -> SystemMemoryInfo {
        let hw_physical = sysctl_u32(b"hw.physicalcpu\0").map(|v| v as usize);
        let allocation_cpus = probe_allocation_parallelism().max(1);
        let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
        let physical_cpus = hw_physical.unwrap_or(allocation_cpus).max(1);

        let mut total_bytes: u64 = 0;
        let mut size = core::mem::size_of::<u64>();
        // SAFETY: `hw.memsize` is a NUL-terminated literal and `total_bytes`/`size` are valid stack pointers.
        let sysctl_ok = unsafe {
            sysctlbyname(
                b"hw.memsize\0".as_ptr().cast::<c_char>(),
                (&mut total_bytes as *mut u64).cast::<c_void>(),
                &mut size,
                core::ptr::null(),
                0,
            ) == 0
        };
        if !sysctl_ok || total_bytes == 0 {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        }

        // SAFETY: `mach_host_self()` returns a send right for the host port and `page_size` is a valid stack pointer.
        let host = unsafe { mach_host_self() };
        let mut page_size: usize = 0;
        // SAFETY: `host` is a valid host port and `page_size` is initialized writable memory.
        let page_ok = unsafe { host_page_size(host, &mut page_size) == 0 };
        if !page_ok || page_size == 0 {
            page_size = 4096;
        }

        let mut vm_stat = VmStatistics64Rev1::default();
        let mut vm_count =
            (core::mem::size_of::<VmStatistics64Rev1>() / core::mem::size_of::<i32>()) as u32;
        // SAFETY: `vm_stat` is a valid repr(C) buffer and `vm_count` matches its size in i32 units.
        let vm_ok = unsafe {
            host_statistics64(
                host,
                HOST_VM_INFO64,
                (&mut vm_stat as *mut VmStatistics64Rev1).cast::<i32>(),
                &mut vm_count,
            ) == 0
        };

        let (available_bytes, compressed_bytes) = if vm_ok {
            let ps = page_size as u64;
            let free_inactive_purgeable = (vm_stat.free_count as u64)
                .saturating_add(vm_stat.inactive_count as u64)
                .saturating_add(vm_stat.purgeable_count as u64);
            let comp_bytes = (vm_stat.compressor_page_count as u64).saturating_mul(ps);
            let wired_and_compressed = (vm_stat.wire_count as u64)
                .saturating_mul(ps)
                .saturating_add(comp_bytes);
            let swap_safe_ceiling = total_bytes.saturating_sub(wired_and_compressed);
            let raw_avail = free_inactive_purgeable
                .saturating_mul(ps)
                .min(swap_safe_ceiling)
                .min(total_bytes);
            let effective = if comp_bytes == 0 || raw_avail == 0 {
                raw_avail
            } else {
                let discount = if comp_bytes >= total_bytes / 4 {
                    comp_bytes
                } else {
                    comp_bytes / 2
                };
                raw_avail.saturating_sub(discount)
            };
            (effective.min(total_bytes), comp_bytes)
        } else {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        };

        let process_rss_bytes = probe_rss();

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus,
            allocation_cpus,
            physical_cpus,
            numa_nodes: 1,
            compressed_bytes: Some(compressed_bytes),
            probe_source: "macos_mach_vm".to_string(),
        }
    }
}

#[cfg(target_os = "windows")]
mod windows_probe {
    use super::{
        effective_parallelism_with_alloc, fallback_memory_info, probe_allocation_parallelism,
        SystemMemoryInfo,
    };
    use core::ffi::c_void;

    const JOB_OBJECT_EXTENDED_LIMIT_INFO: u32 = 9;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    const _: () = assert!(core::mem::size_of::<MemoryStatusEx>() == 64);
    const _: () = assert!(
        core::mem::size_of::<ProcessMemoryCounters>() == 8 + 8 * core::mem::size_of::<usize>()
    );
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(core::mem::size_of::<JobObjectExtendedLimitInformation>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            ppsmem_counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn QueryInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *mut c_void,
            cb_job_object_information_length: u32,
            lp_return_length: *mut u32,
        ) -> i32;
        fn GetNumaHighestNodeNumber(highest_node_number: *mut u32) -> i32;
    }

    pub fn probe_rss() -> u64 {
        let mut pmc = ProcessMemoryCounters {
            cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
            ..Default::default()
        };
        // SAFETY: `pmc` is initialized with `cb = size_of::<ProcessMemoryCounters>()` for the current process handle.
        let proc_ok =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 };
        if proc_ok {
            pmc.working_set_size as u64
        } else {
            0
        }
    }

    pub fn probe() -> SystemMemoryInfo {
        let allocation_cpus = probe_allocation_parallelism();
        let logical_cpus = effective_parallelism_with_alloc(allocation_cpus);
        let mut status = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        // SAFETY: `status` is initialized with `dw_length = size_of::<MemoryStatusEx>()`.
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) != 0 };
        if !ok || status.ull_total_phys == 0 {
            return fallback_memory_info(logical_cpus, allocation_cpus);
        }

        let mut total_bytes = status.ull_total_phys;
        let mut available_bytes = status.ull_avail_phys.min(total_bytes);
        let process_rss_bytes = probe_rss();
        let mut probe_source = "windows_global_memory_status".to_string();

        let mut job_info = JobObjectExtendedLimitInformation::default();
        let mut ret_len: u32 = 0;
        // SAFETY: `job_info` and `ret_len` are valid writable stack buffers matching the declared byte size.
        let job_ok = unsafe {
            QueryInformationJobObject(
                core::ptr::null_mut(),
                JOB_OBJECT_EXTENDED_LIMIT_INFO,
                (&mut job_info as *mut JobObjectExtendedLimitInformation).cast::<c_void>(),
                core::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                &mut ret_len,
            ) != 0
        };
        if job_ok {
            let flags = job_info.basic_limit_information.limit_flags;
            let mut tight_job: Option<u64> = None;
            if (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) != 0 && job_info.process_memory_limit > 0 {
                let v = job_info.process_memory_limit as u64;
                tight_job = Some(tight_job.map_or(v, |p| p.min(v)));
            }
            if (flags & JOB_OBJECT_LIMIT_JOB_MEMORY) != 0 && job_info.job_memory_limit > 0 {
                let v = job_info.job_memory_limit as u64;
                tight_job = Some(tight_job.map_or(v, |p| p.min(v)));
            }
            if let Some(jlim) = tight_job {
                total_bytes = total_bytes.min(jlim);
                let job_avail = jlim.saturating_sub(process_rss_bytes);
                if job_avail < available_bytes {
                    available_bytes = job_avail;
                    probe_source = "windows_job_object".to_string();
                }
            }
        }
        available_bytes = available_bytes.min(total_bytes);

        let mut highest_node: u32 = 0;
        // SAFETY: `highest_node` is a valid writable `u32` stack variable.
        let numa_nodes = if unsafe { GetNumaHighestNodeNumber(&mut highest_node) != 0 } {
            (highest_node as usize).saturating_add(1).max(1)
        } else {
            1
        };

        SystemMemoryInfo {
            total_bytes,
            available_bytes,
            process_rss_bytes,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus,
            allocation_cpus,
            physical_cpus: allocation_cpus.max(1),
            numa_nodes,
            compressed_bytes: None,
            probe_source,
        }
    }
}

fn fallback_memory_info(logical_cpus: usize, allocation_cpus: usize) -> SystemMemoryInfo {
    let eff = logical_cpus.max(1);
    let alloc = allocation_cpus.max(1);
    SystemMemoryInfo {
        total_bytes: FALLBACK_TOTAL_BYTES,
        available_bytes: FALLBACK_AVAILABLE_BYTES,
        process_rss_bytes: FALLBACK_RSS_BYTES,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: eff,
        allocation_cpus: alloc,
        physical_cpus: alloc,
        numa_nodes: 1,
        compressed_bytes: None,
        probe_source: "fallback_conservative".to_string(),
    }
}

/// Lightweight current-process RSS probe without re-probing host/cgroup memory tables.
#[inline]
pub fn probe_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/self/status")
            .ok()
            .as_deref()
            .and_then(parse_proc_self_status_rss)
            .unwrap_or(0)
    }
    #[cfg(target_os = "macos")]
    {
        macos_probe::probe_rss()
    }
    #[cfg(target_os = "windows")]
    {
        windows_probe::probe_rss()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        0
    }
}

/// Probe OS, cgroup v1/v2, HPC scheduler memory limits, CPU/NUMA topology, and live process RSS.
pub fn probe_system_memory() -> SystemMemoryInfo {
    #[cfg(target_os = "linux")]
    {
        probe_system_memory_impl()
    }
    #[cfg(target_os = "macos")]
    {
        macos_probe::probe()
    }
    #[cfg(target_os = "windows")]
    {
        windows_probe::probe()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let allocation_cpus = probe_allocation_parallelism();
        fallback_memory_info(
            effective_parallelism_with_alloc(allocation_cpus),
            allocation_cpus,
        )
    }
}

/// Resolve the default cooperative lease directory without touching disk.
pub fn default_lease_dir() -> PathBuf {
    #[cfg(target_os = "linux")]
    {
        let shm = Path::new("/dev/shm");
        if fs::metadata(shm).is_ok_and(|m| m.is_dir() && !m.permissions().readonly()) {
            return shm.join("skyborn_resource_leases_v1");
        }
    }
    std::env::temp_dir().join("skyborn_resource_leases_v1")
}

#[cfg(unix)]
mod lock_impl {
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    const LOCK_UN: i32 = 8;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        // SAFETY: `file` is live for the duration of the call, so `as_raw_fd()` is a valid open descriptor.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::WouldBlock || err.raw_os_error() == Some(11) {
            return Ok(false);
        }
        Err(err)
    }

    pub fn unlock(file: &File) {
        // SAFETY: `file` is live for the duration of the call, so `as_raw_fd()` is a valid open descriptor.
        unsafe {
            let _ = flock(file.as_raw_fd(), LOCK_UN);
        }
    }
}

#[cfg(windows)]
mod lock_impl {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    const ERROR_LOCK_VIOLATION: i32 = 33;
    const WIN_LOCK_OFFSET: u32 = 0x7FFF_FFFE;

    #[repr(C)]
    #[derive(Default)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LockFileEx(
            h_file: *mut c_void,
            dw_flags: u32,
            dw_reserved: u32,
            n_number_of_bytes_to_lock_low: u32,
            n_number_of_bytes_to_lock_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
        fn UnlockFileEx(
            h_file: *mut c_void,
            dw_reserved: u32,
            n_number_of_bytes_to_unlock_low: u32,
            n_number_of_bytes_to_unlock_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        let mut ov = Overlapped {
            offset: WIN_LOCK_OFFSET,
            ..Default::default()
        };
        // SAFETY: `file.as_raw_handle()` is live for the call and `ov` is a valid zeroed `OVERLAPPED` struct.
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle(),
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut ov,
            ) != 0
        };
        if ok {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ERROR_LOCK_VIOLATION) {
            return Ok(false);
        }
        Err(err)
    }

    pub fn unlock(file: &File) {
        let mut ov = Overlapped {
            offset: WIN_LOCK_OFFSET,
            ..Default::default()
        };
        // SAFETY: `file.as_raw_handle()` is live for the call and `ov` is a valid zeroed `OVERLAPPED` struct.
        unsafe {
            let _ = UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut ov);
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod lock_impl {
    use std::fs::File;
    use std::io;

    pub fn try_lock_exclusive(_file: &File) -> io::Result<bool> {
        Ok(true)
    }

    pub fn unlock(_file: &File) {}
}

/// Cooperative single-host memory lease backed by an OS advisory/mandatory lock file.
///
/// Releasing or dropping removes the lease file cleanly; if the owning process is
/// terminated abruptly (e.g. `SIGKILL`), the kernel reclaims the lock and the next
/// ledger scan purges the stale lease file automatically.
#[derive(Debug)]
pub struct HostLease {
    path: PathBuf,
    bytes: u64,
    file: Option<File>,
    released: bool,
}

impl HostLease {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_released(&self) -> bool {
        self.released
    }

    pub fn release(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        #[cfg(windows)]
        {
            if let Some(f) = self.file.take() {
                lock_impl::unlock(&f);
                drop(f);
            }
            let _ = fs::remove_file(&self.path);
        }
        #[cfg(not(windows))]
        {
            let _ = fs::remove_file(&self.path);
            if let Some(f) = self.file.take() {
                lock_impl::unlock(&f);
            }
        }
    }
}

impl Drop for HostLease {
    fn drop(&mut self) {
        self.release();
    }
}

fn sanitize_lease_label(label: &str) -> String {
    let clean: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(32)
        .collect();
    if clean.is_empty() {
        "gribx".to_string()
    } else {
        clean
    }
}

/// Acquire a cooperative single-host memory lease in `lease_dir` (or [`default_lease_dir`]).
pub fn acquire_host_lease(
    bytes_reserved: u64,
    label: &str,
    lease_dir: Option<&Path>,
) -> Result<HostLease> {
    let dir = lease_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_lease_dir);
    fs::create_dir_all(&dir)?;

    let pid = std::process::id();
    let clean_label = sanitize_lease_label(label);
    let mut attempts = 0usize;
    let (staging_path, final_path, mut file) = loop {
        let seq = NEXT_LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
        let stem = format!("lease_{pid}_{seq}_{clean_label}");
        let candidate_tmp = dir.join(format!("{stem}.lease.tmp"));
        let candidate_final = dir.join(format!("{stem}.lease"));
        if candidate_final.exists() {
            attempts += 1;
            if attempts < 64 {
                continue;
            }
            return Err(PlannerError::Io(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "lease file path collision",
            )));
        }
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&candidate_tmp)
        {
            Ok(f) => break (candidate_tmp, candidate_final, f),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 64 => {
                attempts += 1;
            }
            Err(e) => return Err(PlannerError::Io(e)),
        }
    };

    if let Err(e) =
        writeln!(file, "{bytes_reserved}\n{pid}\n{clean_label}").and_then(|_| file.flush())
    {
        drop(file);
        let _ = fs::remove_file(&staging_path);
        return Err(PlannerError::Io(e));
    }

    match lock_impl::try_lock_exclusive(&file) {
        Ok(true) => {
            if let Err(e) = fs::rename(&staging_path, &final_path) {
                lock_impl::unlock(&file);
                drop(file);
                let _ = fs::remove_file(&staging_path);
                return Err(PlannerError::Io(e));
            }
            Ok(HostLease {
                path: final_path,
                bytes: bytes_reserved,
                file: Some(file),
                released: false,
            })
        }
        Ok(false) => {
            drop(file);
            let _ = fs::remove_file(&staging_path);
            Err(PlannerError::InvalidArgument(
                "newly created lease file unexpectedly contended".to_string(),
            ))
        }
        Err(e) => {
            drop(file);
            let _ = fs::remove_file(&staging_path);
            Err(PlannerError::Io(e))
        }
    }
}

/// Sum bytes reserved by currently live [`HostLease`] locks in `lease_dir` (or [`default_lease_dir`]),
/// automatically reaping any stale unlocked lease files left behind by killed processes.
pub fn active_host_leased_bytes(lease_dir: Option<&Path>) -> Result<u64> {
    let dir = lease_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_lease_dir);
    if !dir.exists() {
        return Ok(0);
    }

    let mut total: u64 = 0;
    let entries = match fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(PlannerError::Io(e)),
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("lease") {
            continue;
        }
        let Ok(mut file) = OpenOptions::new().read(true).write(true).open(&path) else {
            continue;
        };
        match lock_impl::try_lock_exclusive(&file) {
            Ok(true) => {
                // Lock succeeded: original process exited/crashed. Reap stale file.
                #[cfg(windows)]
                {
                    lock_impl::unlock(&file);
                    drop(file);
                    let _ = fs::remove_file(&path);
                }
                #[cfg(not(windows))]
                {
                    let _ = fs::remove_file(&path);
                    lock_impl::unlock(&file);
                }
            }
            Ok(false) => {
                // Active lock held by a live process: read reserved byte count from line 1.
                let mut buf = String::new();
                if file.seek(SeekFrom::Start(0)).is_ok() && file.read_to_string(&mut buf).is_ok() {
                    if let Some(first_line) = buf.lines().next() {
                        if let Ok(b) = first_line.trim().parse::<u64>() {
                            total = total.saturating_add(b);
                        }
                    }
                }
            }
            Err(_) => {}
        }
    }

    Ok(total)
}

#[inline]
fn ceil_div_u128(a: u128, b: u128) -> u128 {
    if b == 0 || a == 0 {
        return 0;
    }
    (a - 1) / b + 1
}

fn resolve_explicit_max_mem_env(explicit: Option<u128>, env_val: Option<&str>) -> Option<u128> {
    if explicit.is_some() {
        return explicit;
    }
    let raw = env_val?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(v) = raw.parse::<u128>() {
        return (v > 0).then_some(v);
    }
    parse_memory_size_string(raw, 1).map(|v| v as u128)
}

fn build_env_recommendations(
    num_workers: usize,
    rayon_threads_per_worker: usize,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert("GRIBX_NUM_WORKERS".to_string(), num_workers.to_string());
    env.insert("SKYBORN_NUM_WORKERS".to_string(), num_workers.to_string());
    env.insert(
        "RAYON_NUM_THREADS".to_string(),
        rayon_threads_per_worker.to_string(),
    );
    env.insert("OMP_NUM_THREADS".to_string(), "1".to_string());
    env.insert("OPENBLAS_NUM_THREADS".to_string(), "1".to_string());
    env
}

/// Plan safe per-worker I/O budget, decode/write wavefront sizing, and concurrency limits.
#[expect(
    clippy::too_many_arguments,
    reason = "public I/O budget planner mirrors Python plan_io_budget keyword arguments"
)]
pub fn plan_io_budget(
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
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<IoBudgetPlan> {
    plan_io_budget_with_path(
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
        mem_info_override,
        None,
    )
}

/// Plan safe per-worker I/O budget with an explicit filesystem `target_path` for storage probing.
#[expect(
    clippy::too_many_arguments,
    reason = "extends plan_io_budget with an explicit filesystem path for storage-tier probing"
)]
pub fn plan_io_budget_with_path(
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
    mem_info_override: Option<&SystemMemoryInfo>,
    target_path: Option<&Path>,
) -> Result<IoBudgetPlan> {
    let gribx_w = std::env::var("GRIBX_NUM_WORKERS").ok();
    let skyborn_w = std::env::var("SKYBORN_NUM_WORKERS").ok();
    let fullpos_w = std::env::var("FULLPOS_NUM_WORKERS").ok();
    let max_mem_env = std::env::var("GRIBX_MAX_MEM_BYTES").ok();
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    let coop_env = first_nonempty_env(&["GRIBX_COOPERATIVE_LEASES", "SKYBORN_COOPERATIVE_LEASES"]);
    let gribx_ceil_env = std::env::var("GRIBX_LOW_RAM_CEILING_BYTES").ok();
    let skyborn_ceil_env = std::env::var("SKYBORN_LOW_RAM_CEILING_BYTES").ok();
    let fullpos_ceil_env = std::env::var("FULLPOS_LOW_RAM_CEILING_BYTES").ok();
    let gribx_ultra_env = std::env::var("GRIBX_ULTRA_LOW_RAM_CEILING_BYTES").ok();
    let skyborn_ultra_env = std::env::var("SKYBORN_ULTRA_LOW_RAM_CEILING_BYTES").ok();
    let fullpos_ultra_env = std::env::var("FULLPOS_ULTRA_LOW_RAM_CEILING_BYTES").ok();
    let gribx_wf_env = std::env::var("GRIBX_MAX_WAVEFRONT_BYTES").ok();
    let skyborn_wf_env = std::env::var("SKYBORN_MAX_WAVEFRONT_BYTES").ok();

    let (scoped_ceil, scoped_max_wf) = with_current_scoped_budget(|opt| match opt {
        Some(b) => (b.low_ram_ceiling_bytes, b.max_wavefront_bytes),
        None => (None, None),
    });

    let leased_host_bytes = if use_cooperative_leases
        .or_else(|| parse_bool_env(coop_env.as_deref()))
        .unwrap_or(false)
    {
        active_host_leased_bytes(None).unwrap_or(0)
    } else {
        0
    };

    plan_io_budget_with_env(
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
        leased_host_bytes,
        low_ram_ceiling_bytes.or(scoped_ceil),
        ultra_low_ram_ceiling_bytes,
        max_wavefront_bytes.or(scoped_max_wf),
        mem_info_override,
        gribx_w.as_deref(),
        skyborn_w.as_deref(),
        fullpos_w.as_deref(),
        max_mem_env.as_deref(),
        rayon_env.as_deref(),
        gribx_ceil_env.as_deref(),
        skyborn_ceil_env.as_deref(),
        fullpos_ceil_env.as_deref(),
        gribx_ultra_env.as_deref(),
        skyborn_ultra_env.as_deref(),
        fullpos_ultra_env.as_deref(),
        gribx_wf_env.as_deref(),
        skyborn_wf_env.as_deref(),
        target_path,
    )
}

/// Deterministic environment-injected I/O budget planner.
#[expect(
    clippy::too_many_arguments,
    reason = "deterministic core planner accepts explicit memory, topology, storage, and environment overrides for testing"
)]
pub fn plan_io_budget_with_env(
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
    leased_host_bytes: u64,
    low_ram_ceiling_bytes: Option<u64>,
    ultra_low_ram_ceiling_bytes: Option<u64>,
    max_wavefront_bytes: Option<usize>,
    mem_info_override: Option<&SystemMemoryInfo>,
    gribx_workers_env: Option<&str>,
    skyborn_workers_env: Option<&str>,
    fullpos_workers_env: Option<&str>,
    gribx_max_mem_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    gribx_ceil_env: Option<&str>,
    skyborn_ceil_env: Option<&str>,
    fullpos_ceil_env: Option<&str>,
    gribx_ultra_env: Option<&str>,
    skyborn_ultra_env: Option<&str>,
    fullpos_ultra_env: Option<&str>,
    gribx_wf_env: Option<&str>,
    skyborn_wf_env: Option<&str>,
    target_path: Option<&Path>,
) -> Result<IoBudgetPlan> {
    if itemsize == 0 {
        return Err(PlannerError::InvalidArgument(
            "itemsize must be positive".to_string(),
        ));
    }
    if max_threads == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "max_threads must be positive".to_string(),
        ));
    }

    let eff_workers = resolve_num_workers_from_env(
        num_workers,
        gribx_workers_env,
        skyborn_workers_env,
        fullpos_workers_env,
    )?;

    let owned_probe;
    let mem = match mem_info_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };

    let eff_explicit_max = resolve_explicit_max_mem_env(explicit_max_mem_bytes, gribx_max_mem_env);
    let avail = mem.available_bytes as u128;
    let host_after_leases_and_mmap = avail
        .saturating_sub(leased_host_bytes as u128)
        .saturating_sub(shared_mmap_bytes as u128);
    let w_128 = eff_workers as u128;
    let extra_128 = extra_private_bytes as u128;

    let mut warnings = Vec::new();
    let per_worker_budget_bytes: u128 = match eff_explicit_max {
        Some(b) => {
            let b1 = b.max(1);
            if b1 > avail {
                warnings.push(format!(
                    "Requested max_mem ({:.1} MiB) exceeds current available memory ({:.1} MiB).",
                    (b1 as f64) / (MIB_128 as f64),
                    (avail as f64) / (MIB_128 as f64),
                ));
            }
            let after_shared = b1
                .saturating_sub(leased_host_bytes as u128)
                .saturating_sub(shared_mmap_bytes as u128);
            (after_shared / w_128).saturating_sub(extra_128).max(1)
        }
        None => {
            let safe_host = (avail.saturating_mul(50) / 100).max(avail.min(16 * MIB_128));
            let after_shared = safe_host
                .saturating_sub(leased_host_bytes as u128)
                .saturating_sub(shared_mmap_bytes as u128)
                .min(host_after_leases_and_mmap);
            (after_shared / w_128).saturating_sub(extra_128).max(1)
        }
    };
    let budget_bytes = per_worker_budget_bytes;

    let raw_alloc_cpus = mem.allocation_cpus.max(1);
    let alloc_cpus = if prefer_physical_cores {
        mem.physical_cpus.min(raw_alloc_cpus).max(1)
    } else {
        raw_alloc_cpus
    };

    let rayon_env_threads = parse_positive_usize_opt(rayon_threads_env);
    let requested_threads = max_threads.or(rayon_env_threads).unwrap_or(alloc_cpus);
    let recommended_threads = (alloc_cpus / eff_workers).max(1);
    let total_threads = eff_workers.saturating_mul(requested_threads);
    let oversubscribed = total_threads > alloc_cpus;

    if oversubscribed {
        if let Some(mt) = max_threads {
            warnings.push(format!(
                "Oversubscription detected: num_workers={eff_workers} x max_threads={mt} ({total_threads} threads) exceeds {alloc_cpus} CPUs; clamping rayon_threads_per_worker={recommended_threads}."
            ));
        } else if let Some(r_env) = rayon_env_threads {
            warnings.push(format!(
                "Oversubscription detected: num_workers={eff_workers} x RAYON_NUM_THREADS={r_env} ({total_threads} threads) exceeds {alloc_cpus} CPUs; set RAYON_NUM_THREADS={recommended_threads} per worker."
            ));
        } else {
            warnings.push(format!(
                "Oversubscription risk: num_workers={eff_workers} without RAYON_NUM_THREADS would spawn up to {total_threads} threads across {alloc_cpus} CPUs; set RAYON_NUM_THREADS={recommended_threads} per worker."
            ));
        }
    }
    let numa_nodes = mem.numa_nodes.max(1);
    let cpus_per_numa = (alloc_cpus / numa_nodes).max(1);
    let rayon_threads_per_worker = if oversubscribed {
        recommended_threads
    } else {
        requested_threads.max(1)
    };
    let numa_aligned = if numa_nodes <= 1 {
        true
    } else {
        (eff_workers >= numa_nodes
            && eff_workers % numa_nodes == 0
            && rayon_threads_per_worker <= cpus_per_numa)
            || (eff_workers == 1 && rayon_threads_per_worker <= cpus_per_numa)
    };

    let eff_total = mem.total_bytes as u128;
    let eff_ceiling = resolve_low_ram_ceiling_from_env(
        low_ram_ceiling_bytes,
        None,
        gribx_ceil_env,
        skyborn_ceil_env,
        fullpos_ceil_env,
    );
    let low_ram_clamped = eff_ceiling.is_some_and(|c| eff_total <= c as u128);
    if low_ram_clamped && eff_workers > 1 {
        let ceil_gib = eff_ceiling.unwrap_or(LOW_RAM_SINGLE_WORKER_CEILING) as f64 / (GIB as f64);
        warnings.push(format!(
            "Low-RAM environment ({:.1} GiB <= {:.1} GiB): multi-worker pool ({eff_workers} workers) risks RSS duplication and swap; prefer num_workers=1 with Rayon intra-process parallelism.",
            (eff_total as f64) / (GIB as f64),
            ceil_gib
        ));
    }

    let per_msg_decoded = (points_per_message as u128).saturating_mul(itemsize as u128);
    let per_msg_compressed = compressed_bytes_per_message as u128;
    let per_msg_total = per_msg_decoded.saturating_add(per_msg_compressed).max(1);

    let (wf_cap_opt, wf_override_configured) = resolve_max_wavefront_bytes_and_configured_from_env(
        max_wavefront_bytes,
        None,
        gribx_wf_env,
        skyborn_wf_env,
    );
    let eff_wf_cap_128 = wf_cap_opt
        .map(|c| c as u128)
        .unwrap_or_else(|| budget_bytes.max(1))
        .min(usize::MAX as u128)
        .max(1);
    let pareto_cap = (rayon_threads_per_worker.max(1) as u128)
        .saturating_mul(8 * MIB_128)
        .clamp((16 * MIB_128).min(eff_wf_cap_128), eff_wf_cap_128);
    let ultra_ceiling_opt = resolve_ultra_low_ram_ceiling_from_env(
        ultra_low_ram_ceiling_bytes,
        gribx_ultra_env,
        skyborn_ultra_env,
        fullpos_ultra_env,
    );
    let ultra_low_ram_clamped = ultra_ceiling_opt.is_some_and(|c| {
        let c128 = c as u128;
        eff_total <= c128 || (mem.available_bytes as u128) <= (c128 / 2)
    });

    let wavefront_cap = (budget_bytes / 2)
        .max(1)
        .min(eff_wf_cap_128)
        .min(budget_bytes.max(1));
    let mut wavefront_bytes = wavefront_cap.clamp(1, usize::MAX as u128) as usize;

    let decode_cap = pareto_cap.min(budget_bytes.max(1));
    let mut decode_wave_rows = if message_count == 0 {
        0
    } else if points_per_message == 0 && compressed_bytes_per_message == 0 {
        ((decode_cap / (256 * 1024)).clamp(1, message_count as u128)) as usize
    } else {
        ((decode_cap / per_msg_total).clamp(1, message_count as u128)) as usize
    };

    let chunk_b = (max_chunk_bytes.max(1)) as u128;
    let remote_window = ((budget_bytes / 4) / chunk_b).clamp(1, 32) as usize;

    let extraction_cap = (budget_bytes / 4).min(pareto_cap).max(1);
    let extraction_max = if message_count > 1 {
        (message_count as u128).min(256)
    } else {
        256
    };
    let mut extraction_batch_size =
        ((extraction_cap / per_msg_total).clamp(1, extraction_max)) as usize;

    if ultra_low_ram_clamped {
        if message_count > 0 {
            decode_wave_rows = 1;
            extraction_batch_size = 1;
        }
        if !wf_override_configured {
            wavefront_bytes = wavefront_bytes.min(DEFAULT_ULTRA_LOW_WAVEFRONT_CAP);
        }
    }

    let storage_cfg = crate::storage_medium::StorageMediumConfig::from_env();
    let storage_probe = match target_path.filter(|p| !p.as_os_str().is_empty()) {
        Some(path) => crate::storage_medium::probe_storage_medium_with_config(
            Some(path),
            Some(storage_cfg.default_policy),
            &storage_cfg,
        ),
        None => {
            let read_strategy = crate::storage_medium::resolve_read_strategy(
                crate::storage_medium::FilesystemKind::Unknown,
                crate::storage_medium::StorageMedium::Unknown,
                storage_cfg.default_policy,
                &storage_cfg,
            );
            crate::storage_medium::StorageProbeResult {
                path: String::new(),
                filesystem_kind: crate::storage_medium::FilesystemKind::Unknown,
                medium: crate::storage_medium::StorageMedium::Unknown,
                policy: storage_cfg.default_policy,
                read_strategy,
                mmap_allowed: read_strategy.uses_mmap(),
                sequential_read_buffer_bytes: storage_cfg.sequential_read_buffer_bytes,
                probe_source: "no_target_path".to_string(),
            }
        }
    };
    let storage_io_cap = crate::storage_medium::recommend_io_concurrency_for_medium(
        storage_probe.filesystem_kind,
        storage_probe.medium,
        rayon_threads_per_worker,
        &storage_cfg,
    );
    if let Some(cap) = storage_io_cap {
        warnings.push(format!(
            "Storage medium '{}' (fs='{}') routes reads via '{}'; cap concurrent file opens at <= {} to prevent seek thrashing or remote stalls.",
            storage_probe.medium.as_str(),
            storage_probe.filesystem_kind.as_str(),
            storage_probe.read_strategy.as_str(),
            cap,
        ));
    }

    let env_recommendations = build_env_recommendations(eff_workers, rayon_threads_per_worker);

    Ok(IoBudgetPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        process_rss_bytes: mem.process_rss_bytes,
        logical_cpus: mem.logical_cpus,
        physical_cpus: mem.physical_cpus,
        numa_nodes,
        numa_aligned,
        num_workers: eff_workers,
        rayon_threads_per_worker,
        per_worker_budget_bytes,
        budget_bytes,
        wavefront_bytes,
        decode_wave_rows,
        remote_window,
        extraction_batch_size,
        shared_mmap_bytes,
        extra_private_bytes,
        leased_host_bytes,
        oversubscribed,
        low_ram_clamped,
        ultra_low_ram_clamped,
        storage_filesystem_kind: storage_probe.filesystem_kind.as_str().to_string(),
        storage_medium: storage_probe.medium.as_str().to_string(),
        storage_read_strategy: storage_probe.read_strategy.as_str().to_string(),
        storage_io_cap,
        storage_probe_source: storage_probe.probe_source,
        env_recommendations,
        warnings,
    })
}

/// Plan a safe multi-worker process and Rayon thread pool configuration from live
/// OS/cgroup/scheduler memory, cooperative leases, and CPU limits.
#[expect(
    clippy::too_many_arguments,
    reason = "public worker-pool planner mirrors Python plan_worker_pool keyword arguments"
)]
pub fn plan_worker_pool(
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
    low_ram_ceiling_bytes: Option<u64>,
    mem_info_override: Option<&SystemMemoryInfo>,
) -> Result<WorkerPoolPlan> {
    let gribx_w = std::env::var("GRIBX_NUM_WORKERS").ok();
    let skyborn_w = std::env::var("SKYBORN_NUM_WORKERS").ok();
    let fullpos_w = std::env::var("FULLPOS_NUM_WORKERS").ok();
    let max_mem_env = std::env::var("GRIBX_MAX_MEM_BYTES").ok();
    let rayon_env = std::env::var("RAYON_NUM_THREADS").ok();
    let coop_env = first_nonempty_env(&["GRIBX_COOPERATIVE_LEASES", "SKYBORN_COOPERATIVE_LEASES"]);
    let gribx_ceil_env = std::env::var("GRIBX_LOW_RAM_CEILING_BYTES").ok();
    let skyborn_ceil_env = std::env::var("SKYBORN_LOW_RAM_CEILING_BYTES").ok();
    let fullpos_ceil_env = std::env::var("FULLPOS_LOW_RAM_CEILING_BYTES").ok();
    let gribx_min_b_env = std::env::var("GRIBX_WORKER_MIN_BUDGET_BYTES").ok();
    let skyborn_min_b_env = std::env::var("SKYBORN_WORKER_MIN_BUDGET_BYTES").ok();

    let scoped_ceil = with_current_scoped_budget(|opt| opt.and_then(|b| b.low_ram_ceiling_bytes));

    let leased_host_bytes = if use_cooperative_leases
        .or_else(|| parse_bool_env(coop_env.as_deref()))
        .unwrap_or(false)
    {
        active_host_leased_bytes(None).unwrap_or(0)
    } else {
        0
    };

    plan_worker_pool_with_env(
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
        leased_host_bytes,
        low_ram_ceiling_bytes.or(scoped_ceil),
        mem_info_override,
        gribx_w.as_deref(),
        skyborn_w.as_deref(),
        fullpos_w.as_deref(),
        max_mem_env.as_deref(),
        rayon_env.as_deref(),
        gribx_ceil_env.as_deref(),
        skyborn_ceil_env.as_deref(),
        fullpos_ceil_env.as_deref(),
        gribx_min_b_env.as_deref(),
        skyborn_min_b_env.as_deref(),
    )
}

/// Deterministic environment-injected worker-pool sizing helper.
#[expect(
    clippy::too_many_arguments,
    reason = "deterministic worker-pool planner accepts explicit host memory, CPU, and environment overrides for testing"
)]
pub fn plan_worker_pool_with_env(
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
    leased_host_bytes: u64,
    low_ram_ceiling_bytes: Option<u64>,
    mem_info_override: Option<&SystemMemoryInfo>,
    gribx_workers_env: Option<&str>,
    skyborn_workers_env: Option<&str>,
    fullpos_workers_env: Option<&str>,
    gribx_max_mem_env: Option<&str>,
    rayon_threads_env: Option<&str>,
    gribx_ceil_env: Option<&str>,
    skyborn_ceil_env: Option<&str>,
    fullpos_ceil_env: Option<&str>,
    gribx_min_budget_env: Option<&str>,
    skyborn_min_budget_env: Option<&str>,
) -> Result<WorkerPoolPlan> {
    if task_count == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "task_count must be positive".to_string(),
        ));
    }
    if max_workers == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "max_workers must be positive".to_string(),
        ));
    }
    if threads_per_worker == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "threads_per_worker must be positive".to_string(),
        ));
    }
    if min_worker_budget_bytes == Some(0) {
        return Err(PlannerError::InvalidArgument(
            "min_worker_budget_bytes must be positive".to_string(),
        ));
    }

    let env_workers =
        resolve_optional_env_workers(gribx_workers_env, skyborn_workers_env, fullpos_workers_env)?;

    let owned_probe;
    let mem = match mem_info_override {
        Some(m) => m,
        None => {
            owned_probe = probe_system_memory();
            &owned_probe
        }
    };

    let raw_alloc_cpus = mem.allocation_cpus.max(1);
    let alloc_cpus = if prefer_physical_cores {
        mem.physical_cpus.min(raw_alloc_cpus).max(1)
    } else {
        raw_alloc_cpus
    };

    let eff_explicit_max = resolve_explicit_max_mem_env(explicit_max_mem_bytes, gribx_max_mem_env);
    let avail = mem.available_bytes as u128;
    let mut warnings = Vec::new();
    let safe_pool: u128 = match eff_explicit_max {
        Some(b) => {
            let b1 = b.max(1);
            if b1 > avail {
                warnings.push(format!(
                    "Requested max_mem ({:.1} MiB) exceeds current available memory ({:.1} MiB).",
                    (b1 as f64) / (MIB_128 as f64),
                    (avail as f64) / (MIB_128 as f64),
                ));
            }
            b1.saturating_sub(leased_host_bytes as u128)
                .saturating_sub(shared_mmap_bytes as u128)
                .max(1)
        }
        None => {
            let safe = (avail.saturating_mul(50)) / 100;
            let floor = avail.min(16 * MIB_128);
            safe.max(floor)
                .saturating_sub(leased_host_bytes as u128)
                .saturating_sub(shared_mmap_bytes as u128)
                .max(1)
        }
    };

    let eff_base: u128 = if per_worker_base_bytes > 0 {
        per_worker_base_bytes as u128
    } else {
        mem.process_rss_bytes as u128
    };
    let extra_128 = extra_private_bytes as u128;
    let min_budget_128 = resolve_worker_min_budget_from_env(
        min_worker_budget_bytes,
        per_task_bytes,
        safe_pool,
        gribx_min_budget_env,
        skyborn_min_budget_env,
    )?;

    let footprint_per_worker = eff_base
        .saturating_add(extra_128)
        .saturating_add(min_budget_128)
        .max(1);
    let mem_max_workers: usize = if per_worker_base_bytes > 0 {
        (safe_pool / footprint_per_worker).max(1) as usize
    } else {
        (safe_pool.saturating_add(eff_base) / footprint_per_worker).max(1) as usize
    };

    let effective_total = mem.total_bytes as u128;
    let eff_ceiling = resolve_low_ram_ceiling_from_env(
        low_ram_ceiling_bytes,
        None,
        gribx_ceil_env,
        skyborn_ceil_env,
        fullpos_ceil_env,
    );
    let is_low_ram = eff_ceiling.is_some_and(|c| effective_total <= c as u128);
    let mut low_ram_clamped = false;

    let numa_nodes = mem.numa_nodes.max(1);
    let cpu_cap = match threads_per_worker {
        Some(t) => (alloc_cpus / t.max(1)).max(1),
        None => alloc_cpus.max(1),
    };
    let mut cap = cpu_cap.min(mem_max_workers);
    if let Some(mw) = max_workers {
        cap = cap.min(mw);
    } else if let Some(ew) = env_workers {
        cap = cap.min(ew);
    }
    if let Some(tc) = task_count {
        cap = cap.min(tc.max(1));
    }
    cap = cap.max(1);

    let mut num_workers = if is_low_ram {
        low_ram_clamped = true;
        if max_workers.is_some_and(|mw| mw > 1)
            || env_workers.is_some_and(|ew| ew > 1)
            || task_count.is_some_and(|tc| tc > 1)
        {
            let ceil_gib =
                eff_ceiling.unwrap_or(LOW_RAM_SINGLE_WORKER_CEILING) as f64 / (GIB as f64);
            warnings.push(format!(
                "Low-RAM environment ({:.1} GiB <= {:.1} GiB): clamping num_workers=1 to avoid multi-process RSS duplication and swap; using Rayon intra-process parallelism.",
                (effective_total as f64) / (GIB as f64),
                ceil_gib
            ));
        }
        1usize
    } else if threads_per_worker.is_some() || max_workers.is_some() || env_workers.is_some() {
        if numa_nodes > 1
            && env_workers.is_none()
            && threads_per_worker.is_none()
            && task_count.is_none()
            && cap > numa_nodes
            && !cap.is_multiple_of(numa_nodes)
        {
            ((cap / numa_nodes) * numa_nodes).max(numa_nodes)
        } else {
            cap
        }
    } else {
        let target_threads = if alloc_cpus >= 16 {
            4
        } else if alloc_cpus >= 8 {
            2
        } else {
            1
        };
        let raw_auto = (alloc_cpus / target_threads).max(1).min(cap);
        if numa_nodes > 1 && cap >= numa_nodes {
            let aligned = ((raw_auto / numa_nodes) * numa_nodes).max(numa_nodes);
            if aligned <= cap {
                aligned
            } else {
                ((cap / numa_nodes) * numa_nodes).max(1)
            }
        } else {
            raw_auto
        }
    };

    let mut waves = if let Some(tc) = task_count {
        if num_workers > 1 {
            let target_waves = ceil_div_u128(tc as u128, num_workers as u128) as usize;
            let balanced = ceil_div_u128(tc as u128, target_waves.max(1) as u128) as usize;
            if balanced < num_workers {
                warnings.push(format!(
                    "Tail-balance adjustment: reduced num_workers from {num_workers} to {balanced} for task_count={tc} ({target_waves} wave(s)) to eliminate idle tail workers and increase per-worker headroom."
                ));
                num_workers = balanced.max(1);
            }
            Some(ceil_div_u128(tc as u128, num_workers as u128) as usize)
        } else {
            Some(tc)
        }
    } else {
        None
    };

    if numa_nodes > 1
        && !is_low_ram
        && env_workers.is_none()
        && threads_per_worker.is_none()
        && max_workers.is_none()
        && num_workers > numa_nodes
        && !num_workers.is_multiple_of(numa_nodes)
    {
        let snapped = ((num_workers / numa_nodes) * numa_nodes).max(numa_nodes);
        if snapped < num_workers {
            num_workers = snapped;
            if let Some(tc) = task_count {
                waves = Some(ceil_div_u128(tc as u128, num_workers as u128) as usize);
            }
        }
    }

    let cpus_per_numa = (alloc_cpus / numa_nodes).max(1);
    let max_threads_per_worker =
        if numa_nodes > 1 && num_workers >= numa_nodes && num_workers.is_multiple_of(numa_nodes) {
            (alloc_cpus / num_workers).min(cpus_per_numa).max(1)
        } else {
            (alloc_cpus / num_workers).max(1)
        };
    let mut oversubscribed = false;
    let rayon_threads_per_worker = match threads_per_worker {
        Some(req) => {
            if num_workers.saturating_mul(req) > alloc_cpus {
                oversubscribed = true;
                warnings.push(format!(
                    "Oversubscription detected: {num_workers} workers x {req} threads ({}) exceeds {alloc_cpus} CPUs; clamping rayon_threads_per_worker={max_threads_per_worker}.",
                    num_workers.saturating_mul(req)
                ));
                max_threads_per_worker
            } else {
                req.max(1)
            }
        }
        None => max_threads_per_worker,
    };

    let numa_aligned = if numa_nodes <= 1 {
        true
    } else {
        (num_workers >= numa_nodes
            && num_workers.is_multiple_of(numa_nodes)
            && rayon_threads_per_worker <= cpus_per_numa)
            || (num_workers == 1 && rayon_threads_per_worker <= cpus_per_numa)
    };

    if let Some(env_r) = parse_positive_usize_opt(rayon_threads_env) {
        let env_total = num_workers.saturating_mul(env_r);
        if env_total > alloc_cpus {
            oversubscribed = true;
            warnings.push(format!(
                "Active RAYON_NUM_THREADS={env_r} across {num_workers} workers ({env_total} threads) exceeds {alloc_cpus} CPUs; apply env_recommendations['RAYON_NUM_THREADS']='{rayon_threads_per_worker}' before spawning."
            ));
        }
    }

    let w_128 = num_workers as u128;
    let base_deduct: u128 = if per_worker_base_bytes > 0 {
        per_worker_base_bytes as u128
    } else if num_workers > 1 {
        eff_base.saturating_mul((num_workers - 1) as u128) / w_128
    } else {
        0
    };
    let per_worker_budget_bytes = (safe_pool / w_128)
        .saturating_sub(base_deduct.saturating_add(extra_128))
        .max(1);
    let per_worker_total_rss = eff_base
        .saturating_add(extra_128)
        .saturating_add(per_worker_budget_bytes);
    let estimated_total_rss_bytes = w_128
        .saturating_mul(per_worker_total_rss)
        .saturating_add(shared_mmap_bytes as u128);

    let env_recommendations = build_env_recommendations(num_workers, rayon_threads_per_worker);

    Ok(WorkerPoolPlan {
        probe_source: mem.probe_source.clone(),
        total_bytes: mem.total_bytes,
        available_bytes: mem.available_bytes,
        logical_cpus: alloc_cpus,
        physical_cpus: mem.physical_cpus,
        numa_nodes,
        numa_aligned,
        num_workers,
        rayon_threads_per_worker,
        per_worker_budget_bytes,
        estimated_total_rss_bytes,
        shared_mmap_bytes,
        extra_private_bytes,
        leased_host_bytes,
        task_count,
        waves,
        oversubscribed,
        low_ram_clamped,
        env_recommendations,
        warnings,
    })
}

/// Closed-loop runtime RSS governor adjusting the next I/O wave rows and wavefront byte cap.
#[expect(
    clippy::too_many_arguments,
    reason = "public closed-loop wavefront governor mirrors Python adjust_io_wavefront keyword arguments"
)]
pub fn adjust_io_wavefront(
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
) -> Result<AdjustedWavefront> {
    let gribx_w = std::env::var("GRIBX_NUM_WORKERS").ok();
    let skyborn_w = std::env::var("SKYBORN_NUM_WORKERS").ok();
    let fullpos_w = std::env::var("FULLPOS_NUM_WORKERS").ok();
    let gribx_wf_env = std::env::var("GRIBX_MAX_WAVEFRONT_BYTES").ok();
    let skyborn_wf_env = std::env::var("SKYBORN_MAX_WAVEFRONT_BYTES").ok();
    let scoped_max_wf = with_current_scoped_budget(|opt| opt.and_then(|b| b.max_wavefront_bytes));
    adjust_io_wavefront_with_env(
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
        max_wavefront_bytes.or(scoped_max_wf),
        gribx_w.as_deref(),
        skyborn_w.as_deref(),
        fullpos_w.as_deref(),
        gribx_wf_env.as_deref(),
        skyborn_wf_env.as_deref(),
    )
}

/// Deterministic environment-injected closed-loop runtime RSS governor.
#[expect(
    clippy::too_many_arguments,
    reason = "deterministic wavefront governor accepts explicit RSS, ceiling, and environment overrides for testing"
)]
pub fn adjust_io_wavefront_with_env(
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
    gribx_workers_env: Option<&str>,
    skyborn_workers_env: Option<&str>,
    fullpos_workers_env: Option<&str>,
    gribx_wf_env: Option<&str>,
    skyborn_wf_env: Option<&str>,
) -> Result<AdjustedWavefront> {
    let eff_workers = resolve_num_workers_from_env(
        num_workers,
        gribx_workers_env,
        skyborn_workers_env,
        fullpos_workers_env,
    )?;

    let rss_delta = current_rss_bytes.saturating_sub(baseline_rss_bytes);
    let rss_delta_128 = rss_delta as u128;
    let raw_headroom = (available_bytes as u128).saturating_mul(70) / 100;
    let headroom_after_mmap = raw_headroom.saturating_sub(shared_mmap_bytes as u128);
    let headroom =
        (headroom_after_mmap / (eff_workers as u128)).saturating_sub(extra_private_bytes as u128);
    let effective_budget = budget_bytes.max(1).min(headroom.max(1));

    let high_watermark = (budget_bytes.saturating_mul(80)) / 100;
    let unexpected_growth = rss_delta_128 > estimated_working_set_bytes.saturating_mul(2)
        && rss_delta_128 > (budget_bytes.saturating_mul(45)) / 100;
    let node_pressure = headroom < estimated_working_set_bytes
        && available_bytes > 0
        && estimated_working_set_bytes > 0;

    if rss_delta_128 > high_watermark || unexpected_growth || node_pressure {
        let next_rows = (current_wave_rows / 2).max(1);
        let next_wf = if current_wavefront_bytes > 1 {
            (current_wavefront_bytes / 2).max(1)
        } else {
            current_wavefront_bytes
        };
        let shrunk = next_rows < current_wave_rows || next_wf < current_wavefront_bytes;
        return Ok(AdjustedWavefront {
            next_wave_rows: next_rows,
            next_wavefront_bytes: next_wf,
            action: if shrunk { "shrink" } else { "hold" }.to_string(),
            rss_delta_bytes: rss_delta,
            effective_budget_bytes: effective_budget,
        });
    }

    if allow_coalesce
        && rss_delta_128 <= (effective_budget / 4)
        && estimated_working_set_bytes < effective_budget
    {
        let max_rows = max_wave_rows.unwrap_or(usize::MAX).max(1);
        let cand_rows = current_wave_rows.max(1).saturating_mul(2).min(max_rows);
        let wf_cap_opt = resolve_max_wavefront_bytes_from_env(
            max_wavefront_bytes,
            None,
            gribx_wf_env,
            skyborn_wf_env,
        );
        let wf_cap = match wf_cap_opt {
            Some(c) => effective_budget.min(c as u128) as usize,
            None => effective_budget.min(usize::MAX as u128) as usize,
        };
        let cand_wf = current_wavefront_bytes
            .max(1)
            .saturating_mul(2)
            .min(wf_cap.max(current_wavefront_bytes.max(1)));

        let msg_ws = per_message_bytes.max(1) as u128;
        let cand_ws = (cand_rows as u128).saturating_mul(msg_ws);
        let added_ws = cand_ws.saturating_sub(estimated_working_set_bytes);
        if (cand_rows > current_wave_rows || cand_wf > current_wavefront_bytes)
            && cand_ws <= effective_budget
            && rss_delta_128.saturating_add(added_ws) <= effective_budget
        {
            return Ok(AdjustedWavefront {
                next_wave_rows: cand_rows,
                next_wavefront_bytes: cand_wf,
                action: "coalesce".to_string(),
                rss_delta_bytes: rss_delta,
                effective_budget_bytes: effective_budget,
            });
        }
    }

    Ok(AdjustedWavefront {
        next_wave_rows: current_wave_rows,
        next_wavefront_bytes: current_wavefront_bytes,
        action: "hold".to_string(),
        rss_delta_bytes: rss_delta,
        effective_budget_bytes: effective_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gribx_planner_test_{tag}_{}_{}",
            std::process::id(),
            NEXT_LEASE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        crate::test_support::remove_dir_recursive(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn proc_meminfo_status_and_cgroup_parsers() {
        let modern = "\
MemTotal:       65536000 kB
MemFree:         4000000 kB
MemAvailable:   32768000 kB
Buffers:         1000000 kB
Cached:         20000000 kB
";
        assert_eq!(
            parse_proc_meminfo(modern),
            Some((65_536_000 * 1024, 32_768_000 * 1024))
        );

        let legacy = "\
MemTotal:       16384000 kB
MemFree:         2000000 kB
Buffers:          500000 kB
Cached:          4500000 kB
";
        assert_eq!(
            parse_proc_meminfo(legacy),
            Some((16_384_000 * 1024, 7_000_000 * 1024))
        );
        assert_eq!(parse_proc_meminfo("invalid"), None);

        let status = "\
Name:\tpython3
VmPeak:\t  512000 kB
VmRSS:\t  262144 kB
";
        assert_eq!(parse_proc_self_status_rss(status), Some(262_144 * 1024));

        let cgroup_hybrid = "\
12:memory:/slurm/uid_1000/job_42
5:cpuacct,cpu:/slurm/uid_1000/job_42
0::/user.slice/user-1000.slice/session-1.scope
";
        assert_eq!(
            parse_proc_self_cgroup(cgroup_hybrid),
            (
                Some("/user.slice/user-1000.slice/session-1.scope".to_string()),
                Some("/slurm/uid_1000/job_42".to_string())
            )
        );
    }

    #[test]
    fn nested_cgroup_v2_and_v1_choose_tightest_ancestor() {
        let v2_levels = vec![
            CgroupLevelSample {
                limit_bytes: None,
                high_bytes: None,
                usage_bytes: Some(12 * GIB),
            },
            CgroupLevelSample {
                limit_bytes: Some(8 * GIB),
                high_bytes: Some(6 * GIB),
                usage_bytes: Some(4 * GIB),
            },
            CgroupLevelSample {
                limit_bytes: None,
                high_bytes: None,
                usage_bytes: Some(GIB),
            },
        ];
        assert_eq!(
            resolve_nested_cgroup_limits(&v2_levels),
            (Some(6 * GIB), Some(4 * GIB), Some(2 * GIB))
        );

        assert_eq!(parse_cgroup_v2_value("max\n"), None);
        assert_eq!(parse_cgroup_v2_value("4294967296\n"), Some(4 * GIB));
        assert_eq!(
            parse_cgroup_v1_limit("9223372036854771712\n", 64 * GIB),
            None
        );
        assert_eq!(
            parse_cgroup_v1_limit("8589934592\n", 64 * GIB),
            Some(8 * GIB)
        );
    }

    #[test]
    fn hpc_schedulers_slurm_pbs_lsf_sge_and_sysfs_parsers() {
        assert_eq!(parse_hpc_cpu_count(Some("16(x2)")), Some(16));
        assert_eq!(parse_slurm_cpu_count("8(x2),16", 2), Some(16));
        assert_eq!(parse_hpc_cpu_count(Some("32")), Some(32));
        assert_eq!(
            parse_lsf_mcpu_hosts(Some("nodeA 8 nodeB 16"), Some("nodeB.cluster")),
            Some(16)
        );
        assert_eq!(
            parse_lsf_mcpu_hosts(Some("nodeA 12 nodeB 16"), None),
            Some(12)
        );
        assert_eq!(
            allocation_parallelism_with_node(
                None,
                Some("8(x2),12"),
                Some("2"),
                None,
                None,
                None,
                None,
                64
            ),
            12
        );
        assert_eq!(
            allocation_parallelism(None, None, Some("24"), None, None, None, 64),
            24
        );
        assert_eq!(
            allocation_parallelism(None, None, None, Some("10"), Some("h1 8 h2 8"), None, 64),
            8
        );
        assert_eq!(
            allocation_parallelism(None, None, None, None, None, Some("6"), 64),
            6
        );

        assert_eq!(
            parse_hpc_memory_limit_full(Some("16384"), None, None, None, None, None, None, None, 8),
            Some((16_384 * MIB, "linux_slurm"))
        );
        assert_eq!(
            parse_hpc_memory_limit_full(
                None,
                Some("2048"),
                Some("4(x2),8"),
                Some("2"),
                None,
                None,
                None,
                None,
                8
            ),
            Some((16_384 * MIB, "linux_slurm"))
        );
        assert_eq!(
            parse_hpc_memory_limit_full(None, None, None, None, Some("32gb"), None, None, None, 8),
            Some((32 * GIB, "linux_pbs"))
        );
        assert_eq!(
            parse_hpc_memory_limit_full(
                None,
                None,
                None,
                None,
                None,
                Some("4194304"),
                None,
                None,
                8
            ),
            Some((4 * GIB, "linux_lsf"))
        );
        assert_eq!(
            parse_hpc_memory_limit_full(
                None,
                None,
                None,
                None,
                None,
                Some("4096"),
                Some("MB"),
                None,
                8
            ),
            Some((4 * GIB, "linux_lsf"))
        );
        assert_eq!(
            parse_hpc_memory_limit_full(None, None, None, None, None, None, None, Some("6G"), 8),
            Some((6 * GIB, "linux_sge"))
        );
        assert_eq!(parse_sysfs_id_list("0-1,4,6-7"), Some(5));
    }

    #[test]
    fn env_precedence_and_live_probe() {
        assert_eq!(
            resolve_num_workers_from_env(None, Some("2"), Some("4"), Some("8")).unwrap(),
            2
        );
        assert_eq!(
            resolve_num_workers_from_env(None, None, Some("4"), Some("8")).unwrap(),
            4
        );
        assert_eq!(
            resolve_num_workers_from_env(None, None, None, Some("8")).unwrap(),
            8
        );
        assert_eq!(
            resolve_num_workers_from_env(Some(3), Some("2"), Some("4"), Some("8")).unwrap(),
            3
        );
        assert!(resolve_num_workers_from_env(Some(0), None, None, None).is_err());
        assert!(resolve_num_workers_from_env(None, Some("bad"), None, None).is_err());

        let info = probe_system_memory();
        assert!(info.total_bytes > 0);
        assert!(info.available_bytes > 0);
        assert!(info.total_bytes >= info.available_bytes);
        assert!(info.logical_cpus >= 1);
        assert!(info.allocation_cpus >= 1);
        assert!(info.physical_cpus >= 1);
        assert!(info.numa_nodes >= 1);
        #[cfg(any(target_os = "linux", target_os = "macos", target_os = "windows"))]
        {
            assert_ne!(info.probe_source, "fallback_conservative");
            assert!(info.process_rss_bytes > 0);
        }
    }

    #[test]
    fn shared_mmap_vs_extra_private_and_oversubscription() {
        let hpc_mem = SystemMemoryInfo {
            total_bytes: 256 * GIB,
            available_bytes: 16 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: Some(16 * GIB),
            logical_cpus: 32,
            allocation_cpus: 32,
            physical_cpus: 16,
            numa_nodes: 2,
            compressed_bytes: None,
            probe_source: "linux_slurm".to_string(),
        };

        // 50% of 16 GiB = 8 GiB host pool.
        // shared_mmap_bytes = 2 GiB deducted ONCE -> 6 GiB remaining.
        // 4 workers -> 1.5 GiB per worker, minus 256 MiB extra_private -> 1.25 GiB (1280 MiB).
        let plan = plan_io_budget_with_env(
            128,
            1_000_000,
            4,
            512 * 1024,
            Some(4),
            None,
            2 * GIB,
            256 * MIB,
            None,
            8 * MIB,
            true, // physical_cpus = 16 -> max threads per worker = 4
            0,
            None,
            None,
            None,
            Some(&hpc_mem),
            None,
            None,
            None,
            None,
            Some("8"), // 4 * 8 = 32 > 16 physical cores -> oversubscribed!
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(plan.num_workers, 4);
        assert_eq!(plan.per_worker_budget_bytes, 1280 * MIB_128);
        assert_eq!(plan.budget_bytes, 1280 * MIB_128);
        assert_eq!(plan.rayon_threads_per_worker, 4);
        assert!(plan.oversubscribed);
        assert!(!plan.low_ram_clamped);
        assert!(plan.numa_aligned);
        assert!(!plan.warnings.is_empty());

        // Low-RAM <= 32 GiB clamp in worker pool planner
        let laptop = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 8 * GIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 12,
            allocation_cpus: 12,
            physical_cpus: 8,
            numa_nodes: 1,
            compressed_bytes: Some(256 * MIB),
            probe_source: "macos_mach_vm".to_string(),
        };
        let wp = plan_worker_pool_with_env(
            Some(16),
            0,
            128 * MIB,
            64 * MIB,
            None,
            Some(8),
            None,
            GIB,
            None,
            true,
            0,
            None,
            Some(&laptop),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(wp.num_workers, 1);
        assert!(wp.low_ram_clamped);
        assert!(wp.numa_aligned);
        assert_eq!(wp.rayon_threads_per_worker, 8);
        assert_eq!(
            wp.env_recommendations
                .get("GRIBX_NUM_WORKERS")
                .map(String::as_str),
            Some("1")
        );
    }

    #[test]
    fn configurable_caps_and_numa_alignment() {
        // 1. effective_workers does NOT clamp explicit max_threads or RAYON_NUM_THREADS to 16
        assert_eq!(
            effective_workers_with_env(None, Some(32), None, None, None, 64, 1),
            32
        );
        assert_eq!(
            effective_workers_with_env(None, None, Some("32"), None, None, 64, 1),
            32
        );
        // Auto mode uses default 16 cap, or env override (0 = uncapped)
        assert_eq!(
            effective_workers_with_env(None, None, None, None, None, 64, 1),
            16
        );
        assert_eq!(
            effective_workers_with_env(None, None, None, Some("0"), None, 64, 1),
            64
        );

        // 2. low_ram_ceiling_bytes=0 disables low-RAM single-worker clamp while honoring memory & CPUs
        let small_node = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 12 * GIB,
            process_rss_bytes: 64 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 16,
            allocation_cpus: 16,
            physical_cpus: 8,
            numa_nodes: 2,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let unclamped = plan_worker_pool_with_env(
            Some(8),
            0,
            0,
            64 * MIB,
            None,
            Some(4),
            None,
            0,
            None,
            false,
            0,
            Some(0),
            Some(&small_node),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!unclamped.low_ram_clamped);
        assert_eq!(unclamped.num_workers, 4);
        assert!(unclamped.numa_aligned);

        // 3. GRIBX_WORKER_MIN_BUDGET_BYTES raises min budget per worker
        let min_b = plan_worker_pool_with_env(
            Some(16),
            0,
            0,
            0,
            None,
            Some(8),
            None,
            0,
            Some(3 * GIB as u128),
            false,
            0,
            Some(0),
            Some(&small_node),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("1G"),
            None,
        )
        .unwrap();
        assert_eq!(min_b.num_workers, 2);
        assert!(min_b.numa_aligned);

        // 4. Configurable max_wavefront_bytes and uncapped explicit scoped wavefront_bytes
        let big_wf = plan_io_budget_with_env(
            32,
            1_000_000,
            4,
            1_000_000,
            Some(1),
            None,
            0,
            0,
            Some(GIB as u128),
            8 * MIB,
            false,
            0,
            None,
            None,
            Some(128 * 1024 * 1024),
            Some(&small_node),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(big_wf.wavefront_bytes, 128 * 1024 * 1024);

        {
            let _guard = ScopedBudgetGuard::push(ActiveResourceBudget {
                max_mem_bytes: Some(GIB as u128),
                num_workers: Some(1),
                max_threads: Some(24),
                wavefront_bytes: Some(128 * 1024 * 1024),
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                low_ram_ceiling_bytes: Some(0),
                max_wavefront_bytes: None,
            });
            assert_eq!(effective_workers(None), 24);
            assert_eq!(effective_write_wavefront_bytes(0), 128 * 1024 * 1024);
        }

        // 5. NUMA snapping on 2-socket 64-core server with 7 max_workers -> snaps to 6 (multiple of 2)
        let numa_node = SystemMemoryInfo {
            total_bytes: 256 * GIB,
            available_bytes: 192 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 64,
            allocation_cpus: 64,
            physical_cpus: 64,
            numa_nodes: 2,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let numa_plan = plan_worker_pool_with_env(
            None,
            0,
            0,
            0,
            None,
            Some(7),
            None,
            0,
            None,
            false,
            0,
            None,
            Some(&numa_node),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(numa_plan.num_workers, 6);
        assert!(numa_plan.numa_aligned);
    }

    #[test]
    fn closed_loop_governor_shrinks_holds_and_coalesces() {
        let shrink = adjust_io_wavefront_with_env(
            32,
            16 * 1024 * 1024,
            1024 * 1024,
            100 * MIB,
            118 * MIB,
            512 * MIB,
            20 * MIB_128,
            8 * MIB_128,
            true,
            Some(64),
            Some(1),
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(shrink.action, "shrink");
        assert_eq!(shrink.next_wave_rows, 16);
        assert_eq!(shrink.next_wavefront_bytes, 8 * 1024 * 1024);

        let coalesce = adjust_io_wavefront_with_env(
            8,
            4 * 1024 * 1024,
            512 * 1024,
            100 * MIB,
            102 * MIB,
            1024 * MIB,
            64 * MIB_128,
            4 * MIB_128,
            true,
            Some(32),
            Some(1),
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(coalesce.action, "coalesce");
        assert_eq!(coalesce.next_wave_rows, 16);

        let big_coalesce = adjust_io_wavefront_with_env(
            8,
            64 * 1024 * 1024,
            512 * 1024,
            100 * MIB,
            102 * MIB,
            2048 * MIB,
            512 * MIB_128,
            4 * MIB_128,
            true,
            Some(32),
            Some(1),
            0,
            0,
            Some(128 * 1024 * 1024),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(big_coalesce.action, "coalesce");
        assert_eq!(big_coalesce.next_wavefront_bytes, 128 * 1024 * 1024);

        let hold = adjust_io_wavefront_with_env(
            8,
            4 * 1024 * 1024,
            512 * 1024,
            100 * MIB,
            102 * MIB,
            1024 * MIB,
            64 * MIB_128,
            4 * MIB_128,
            false,
            Some(32),
            Some(1),
            0,
            0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(hold.action, "hold");
        assert_eq!(hold.next_wave_rows, 8);
    }

    #[test]
    fn scoped_budget_stack_and_cooperative_lease_roundtrip() {
        assert!(!has_active_scoped_budget());
        assert!(current_scoped_budget().is_none());

        let _g1 = ScopedBudgetGuard::push(ActiveResourceBudget {
            max_mem_bytes: Some(256 * MIB_128),
            num_workers: Some(1),
            max_threads: Some(2),
            wavefront_bytes: Some(4 * 1024 * 1024),
            shared_mmap_bytes: 0,
            extra_private_bytes: 0,
            low_ram_ceiling_bytes: None,
            max_wavefront_bytes: None,
        });
        assert!(has_active_scoped_budget());
        assert_eq!(scoped_thread_cap(), Some(2));
        assert_eq!(effective_write_wavefront_bytes(0), 4 * 1024 * 1024);

        {
            let _g2 = ScopedBudgetGuard::push(ActiveResourceBudget {
                max_mem_bytes: Some(64 * MIB_128),
                num_workers: Some(1),
                max_threads: Some(1),
                wavefront_bytes: None,
                shared_mmap_bytes: 0,
                extra_private_bytes: 0,
                low_ram_ceiling_bytes: None,
                max_wavefront_bytes: None,
            });
            assert_eq!(scoped_thread_cap(), Some(1));
        }
        assert_eq!(scoped_thread_cap(), Some(2));
        drop(_g1);
        assert!(!has_active_scoped_budget());

        // Pushing a scoped budget on a sibling thread must never leak to this thread.
        std::thread::scope(|s| {
            let (tx_ready, rx_ready) = std::sync::mpsc::channel();
            let (tx_done, rx_done) = std::sync::mpsc::channel();
            s.spawn(move || {
                let _bg = ScopedBudgetGuard::push(ActiveResourceBudget {
                    max_mem_bytes: Some(32 * MIB_128),
                    num_workers: Some(1),
                    max_threads: Some(1),
                    wavefront_bytes: None,
                    shared_mmap_bytes: 0,
                    extra_private_bytes: 0,
                    low_ram_ceiling_bytes: None,
                    max_wavefront_bytes: None,
                });
                tx_ready.send(()).unwrap();
                rx_done.recv().unwrap();
            });
            rx_ready.recv().unwrap();
            assert!(!has_active_scoped_budget());
            assert!(current_scoped_budget().is_none());
            tx_done.send(()).unwrap();
        });
        assert!(!has_active_scoped_budget());

        let dir = test_temp_dir("leases");
        assert_eq!(active_host_leased_bytes(Some(&dir)).unwrap(), 0);

        let mut l1 = acquire_host_lease(128 * MIB, "test1", Some(&dir)).unwrap();
        let l2 = acquire_host_lease(64 * MIB, "test2", Some(&dir)).unwrap();
        assert_eq!(active_host_leased_bytes(Some(&dir)).unwrap(), 192 * MIB);

        let l1_path = l1.path().to_path_buf();
        l1.release();
        assert!(l1.is_released());
        assert!(!l1_path.exists());
        assert_eq!(active_host_leased_bytes(Some(&dir)).unwrap(), 64 * MIB);

        // Simulate a stale crashed-process lease file (unlocked): must be reaped automatically.
        let stale = dir.join("lease_999999_stale.lease");
        fs::write(&stale, "999999\n999999\nstale\n").unwrap();
        assert_eq!(active_host_leased_bytes(Some(&dir)).unwrap(), 64 * MIB);
        assert!(!stale.exists());

        drop(l2);
        assert_eq!(active_host_leased_bytes(Some(&dir)).unwrap(), 0);
        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn ultra_low_ram_downshift_to_one_and_disable_override() {
        let laptop_4g = SystemMemoryInfo {
            total_bytes: 4 * GIB,
            available_bytes: 2560 * MIB,
            process_rss_bytes: 128 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 8,
            allocation_cpus: 8,
            physical_cpus: 4,
            numa_nodes: 1,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let clamped_4g = plan_io_budget_with_env(
            64,
            1_000_000,
            4,
            512 * 1024,
            None,
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&laptop_4g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(clamped_4g.ultra_low_ram_clamped);
        assert!(clamped_4g.low_ram_clamped);
        assert_eq!(clamped_4g.num_workers, 1);
        assert_eq!(clamped_4g.decode_wave_rows, 1);
        assert_eq!(clamped_4g.extraction_batch_size, 1);
        assert!(clamped_4g.wavefront_bytes <= DEFAULT_ULTRA_LOW_WAVEFRONT_CAP);

        // Low available memory (<= ceiling / 2 = 2 GiB) also triggers ultra-low-RAM clamp.
        let low_avail = SystemMemoryInfo {
            total_bytes: 16 * GIB,
            available_bytes: 2 * GIB,
            ..laptop_4g.clone()
        };
        let clamped_avail = plan_io_budget_with_env(
            64,
            1_000_000,
            4,
            512 * 1024,
            None,
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&low_avail),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(clamped_avail.ultra_low_ram_clamped);
        assert_eq!(clamped_avail.decode_wave_rows, 1);
        assert_eq!(clamped_avail.extraction_batch_size, 1);

        // Disabling via explicit ultra_low_ram_ceiling_bytes = Some(0) keeps multi-message waves.
        let disabled_explicit = plan_io_budget_with_env(
            64,
            1_000_000,
            4,
            512 * 1024,
            None,
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            Some(0),
            None,
            Some(&laptop_4g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!disabled_explicit.ultra_low_ram_clamped);
        assert!(disabled_explicit.decode_wave_rows > 1);

        // Disabling via GRIBX_ULTRA_LOW_RAM_CEILING_BYTES = "0" also disables the clamp.
        let disabled_env = plan_io_budget_with_env(
            64,
            1_000_000,
            4,
            512 * 1024,
            None,
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&laptop_4g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("0"),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!disabled_env.ultra_low_ram_clamped);
        assert!(disabled_env.decode_wave_rows > 1);

        // Normal >= 8 GiB host stays unclamped.
        let normal_8g = SystemMemoryInfo {
            total_bytes: 8 * GIB,
            available_bytes: 6 * GIB,
            ..laptop_4g
        };
        let unclamped = plan_io_budget_with_env(
            64,
            1_000_000,
            4,
            512 * 1024,
            None,
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&normal_8g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!unclamped.ultra_low_ram_clamped);
        assert!(unclamped.decode_wave_rows > 1);
    }

    #[test]
    fn scoped_explicit_max_mem_on_large_host_does_not_falsely_clamp_low_ram() {
        let server_64g = SystemMemoryInfo {
            total_bytes: 64 * GIB,
            available_bytes: 48 * GIB,
            process_rss_bytes: 256 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 32,
            allocation_cpus: 32,
            physical_cpus: 16,
            numa_nodes: 2,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        // A 560 MiB scoped working-set cap on a 64 GiB server must bound budget_bytes
        // without triggering low_ram_clamped or ultra_low_ram_clamped.
        let scoped_plan = plan_io_budget_with_env(
            100,
            10_000,
            4,
            0,
            Some(4),
            Some(2),
            16 * MIB,
            8 * MIB,
            Some(560 * MIB_128),
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&server_64g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!scoped_plan.low_ram_clamped);
        assert!(!scoped_plan.ultra_low_ram_clamped);
        assert!(scoped_plan.decode_wave_rows > 1);
        assert!(scoped_plan.extraction_batch_size > 1);
        assert_eq!(scoped_plan.per_worker_budget_bytes, 128 * MIB_128);

        let scoped_pool = plan_worker_pool_with_env(
            Some(8),
            0,
            8 * MIB,
            0,
            None,
            Some(4),
            Some(2),
            16 * MIB,
            Some(560 * MIB_128),
            false,
            0,
            None,
            Some(&server_64g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!scoped_pool.low_ram_clamped);
        assert_eq!(scoped_pool.num_workers, 2);

        let scoped_pool_2g = plan_worker_pool_with_env(
            Some(8),
            0,
            8 * MIB,
            0,
            None,
            Some(4),
            Some(2),
            16 * MIB,
            Some(2 * GIB as u128),
            false,
            0,
            None,
            Some(&server_64g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!scoped_pool_2g.low_ram_clamped);
        assert_eq!(scoped_pool_2g.num_workers, 4);
    }

    #[test]
    fn scoped_budget_propagates_across_capped_rayon_pool() {
        use rayon::prelude::*;

        let _g = ScopedBudgetGuard::push(ActiveResourceBudget {
            max_mem_bytes: Some(64 * MIB_128),
            num_workers: Some(1),
            max_threads: Some(1),
            wavefront_bytes: Some(4 * 1024 * 1024),
            shared_mmap_bytes: 0,
            extra_private_bytes: 0,
            low_ram_ceiling_bytes: None,
            max_wavefront_bytes: None,
        });

        let (inner_budget, inner_cap, inner_wf, worker_caps) = run_with_scoped_threads(|| {
            let caps: Vec<Option<usize>> = (0..4)
                .into_par_iter()
                .map(|_| scoped_thread_cap())
                .collect();
            (
                current_scoped_budget(),
                scoped_thread_cap(),
                effective_write_wavefront_bytes(0),
                caps,
            )
        });

        assert!(inner_budget.is_some());
        assert_eq!(inner_cap, Some(1));
        assert_eq!(inner_wf, 4 * 1024 * 1024);
        assert!(worker_caps.into_iter().all(|c| c == Some(1)));
        drop(_g);
        assert!(!has_active_scoped_budget());
    }

    #[test]
    fn allocation_cpus_enforced_over_oversubscribed_rayon_and_ultra_low_wf_env() {
        let sched_4 = SystemMemoryInfo {
            total_bytes: 64 * GIB,
            available_bytes: 48 * GIB,
            process_rss_bytes: 64 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 16,
            allocation_cpus: 4,
            physical_cpus: 16,
            numa_nodes: 1,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };
        let io_plan = plan_io_budget_with_env(
            32,
            10_000,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&sched_4),
            None,
            None,
            None,
            None,
            Some("16"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(io_plan.oversubscribed);
        assert_eq!(io_plan.rayon_threads_per_worker, 4);

        let pool_plan = plan_worker_pool_with_env(
            Some(4),
            0,
            0,
            0,
            None,
            Some(4),
            None,
            0,
            None,
            false,
            0,
            Some(0),
            Some(&sched_4),
            None,
            None,
            None,
            None,
            Some("16"),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(pool_plan.num_workers, 4);
        assert_eq!(pool_plan.rayon_threads_per_worker, 1);

        let ultra_4g = SystemMemoryInfo {
            total_bytes: 4 * GIB,
            available_bytes: 2 * GIB,
            ..sched_4
        };
        let wf_env_plan = plan_io_budget_with_env(
            32,
            10_000,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&ultra_4g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("64M"),
            None,
            None,
        )
        .unwrap();
        assert!(wf_env_plan.ultra_low_ram_clamped);
        assert_eq!(wf_env_plan.wavefront_bytes, 64 * 1024 * 1024);

        let wf_uncapped_plan = plan_io_budget_with_env(
            32,
            10_000,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            8 * MIB,
            false,
            0,
            None,
            None,
            None,
            Some(&ultra_4g),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("0"),
            None,
            None,
        )
        .unwrap();
        assert!(wf_uncapped_plan.ultra_low_ram_clamped);
        assert_eq!(
            wf_uncapped_plan.wavefront_bytes as u128,
            wf_uncapped_plan.budget_bytes / 2
        );
    }

    #[test]
    fn concurrent_acquire_host_lease_and_reap_has_no_toctou_race() {
        let dir = test_temp_dir("lease_race");
        let dir_ref = &dir;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for t in 0..4 {
                handles.push(s.spawn(move || {
                    for iter in 0..40 {
                        let lease = acquire_host_lease(MIB, &format!("t{t}_{iter}"), Some(dir_ref))
                            .expect("acquire_host_lease must not fail under concurrent scan");
                        assert!(lease.path().exists());
                        let active = active_host_leased_bytes(Some(dir_ref))
                            .expect("active_host_leased_bytes ok");
                        assert!(active >= MIB, "held lease missing from active bytes");
                        assert!(lease.path().exists(), "live lease file unlinked while held");
                        drop(lease);
                    }
                }));
            }
            for _ in 0..4 {
                handles.push(s.spawn(move || {
                    for _ in 0..80 {
                        let _ = active_host_leased_bytes(Some(dir_ref))
                            .expect("concurrent active_host_leased_bytes ok");
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
        });
        assert_eq!(active_host_leased_bytes(Some(dir_ref)).unwrap(), 0);
        crate::test_support::remove_dir_recursive(&dir);
    }

    #[test]
    fn topology_resolution_and_effective_parallelism_with_alloc_stability() {
        assert_eq!(resolve_linux_topology(Some(32), 2, 8), (32, 2));
        assert_eq!(resolve_linux_topology(Some(0), 0, 8), (8, 1));
        assert_eq!(resolve_linux_topology(None, 2, 12), (12, 2));
        assert_eq!(resolve_linux_topology(None, 0, 0), (1, 1));

        let alloc = probe_allocation_parallelism();
        let eff_from_alloc = effective_parallelism_with_alloc(alloc);
        assert!(eff_from_alloc >= 1);
        assert_eq!(eff_from_alloc, effective_parallelism());

        #[cfg(target_os = "linux")]
        {
            let first = probe_linux_topology(4);
            let second = probe_linux_topology(99);
            assert!(first.0 >= 1 && first.1 >= 1);
            assert_eq!(first, second);
        }
    }

    #[test]
    fn pathless_io_budget_skips_cwd_storage_probe() {
        let high_mem = SystemMemoryInfo {
            total_bytes: 64 * GIB,
            available_bytes: 48 * GIB,
            process_rss_bytes: 64 * MIB,
            cgroup_limit_bytes: None,
            cgroup_usage_bytes: None,
            scheduler_limit_bytes: None,
            logical_cpus: 16,
            allocation_cpus: 16,
            physical_cpus: 8,
            numa_nodes: 1,
            compressed_bytes: None,
            probe_source: "linux_proc_meminfo".to_string(),
        };

        let pathless = plan_io_budget_with_env(
            1,
            0,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            4096,
            false,
            0,
            None,
            None,
            None,
            Some(&high_mem),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(pathless.storage_probe_source, "no_target_path");
        assert_eq!(pathless.storage_filesystem_kind, "unknown");
        assert_eq!(pathless.storage_medium, "unknown");
        assert_eq!(pathless.storage_io_cap, None);
        assert!(
            !pathless
                .warnings
                .iter()
                .any(|w| w.contains("Storage medium")),
            "unexpected storage warning in pathless plan: {:?}",
            pathless.warnings
        );
        assert!(pathless.warnings.is_empty());

        let empty_path = plan_io_budget_with_env(
            1,
            0,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            4096,
            false,
            0,
            None,
            None,
            None,
            Some(&high_mem),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(Path::new("")),
        )
        .unwrap();
        assert_eq!(empty_path.storage_probe_source, "no_target_path");
        assert_eq!(empty_path.storage_filesystem_kind, "unknown");
        assert_eq!(empty_path.storage_medium, "unknown");
        assert_eq!(empty_path.storage_io_cap, None);

        let public_pathless = plan_io_budget(
            1,
            0,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            4096,
            false,
            Some(false),
            None,
            None,
            None,
            Some(&high_mem),
        )
        .unwrap();
        assert_eq!(public_pathless.storage_probe_source, "no_target_path");
        assert_eq!(public_pathless.storage_filesystem_kind, "unknown");
        assert_eq!(public_pathless.storage_medium, "unknown");
        assert_eq!(public_pathless.storage_io_cap, None);

        let real_path = std::env::temp_dir();
        let expected_probe = crate::storage_medium::probe_storage_medium(Some(&real_path));
        let with_path = plan_io_budget_with_env(
            1,
            0,
            4,
            0,
            Some(1),
            None,
            0,
            0,
            None,
            4096,
            false,
            0,
            None,
            None,
            None,
            Some(&high_mem),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&real_path),
        )
        .unwrap();
        assert_eq!(with_path.storage_probe_source, expected_probe.probe_source);
        assert_ne!(with_path.storage_probe_source, "no_target_path");
        assert_eq!(
            with_path.storage_filesystem_kind,
            expected_probe.filesystem_kind.as_str()
        );
        assert_eq!(with_path.storage_medium, expected_probe.medium.as_str());
        assert_eq!(
            with_path.storage_read_strategy,
            expected_probe.read_strategy.as_str()
        );

        let direct_cwd = crate::storage_medium::probe_storage_medium(None);
        assert!(!direct_cwd.path.is_empty());
        assert_ne!(direct_cwd.probe_source, "no_target_path");
    }
}
