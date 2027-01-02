//! Centralized type-erased Rayon parallel dispatchers and thread-budget scopes.
//!
//! All non-test Rayon usage across `gribx-core` is funneled through this module
//! behind `#[inline(never)]` type-erased boundaries so generic wrappers introduce
//! minimal monomorphization overhead while keeping all callers free of `unsafe`.

use std::cell::UnsafeCell;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use rayon::prelude::*;

use crate::planner::{
    current_scoped_budget, next_budget_token, pop_scoped_budget, push_scoped_budget_with_token,
    scoped_thread_cap, ActiveResourceBudget,
};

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

/// Return the number of Rayon worker threads active in the current pool.
#[inline(never)]
pub(crate) fn current_num_threads() -> usize {
    rayon::current_num_threads()
}

/// Return the effective worker count for `n_items` within the current Rayon pool.
#[inline(never)]
pub(crate) fn active_worker_count(n_items: usize) -> usize {
    rayon::current_num_threads().max(1).min(n_items.max(1))
}

#[cold]
#[inline(never)]
fn install_in_existing_pool(pool: &rayon::ThreadPool, f: &mut (dyn FnMut() + Send)) {
    let inherited: Option<ActiveResourceBudget> = current_scoped_budget();
    let _guard = inherited.map(|budget| {
        let tok = next_budget_token();
        pool.broadcast(|_| {
            push_scoped_budget_with_token(tok, budget.clone());
        });
        PoolBudgetGuard {
            pool,
            token: Some(tok),
        }
    });
    pool.install(f);
}

#[cold]
#[inline(never)]
fn install_in_pool(threads: usize, f: &mut (dyn FnMut() + Send)) -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    install_in_existing_pool(&pool, f);
    Ok(())
}

/// Reusable Rayon worker pool built behind `parallel` so callers avoid `rayon::ThreadPoolBuilder`.
pub(crate) struct ParallelPool(rayon::ThreadPool);

impl ParallelPool {
    #[cold]
    #[inline(never)]
    fn build_raw(threads: usize) -> Result<Self, String> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map(Self)
            .map_err(|e| e.to_string())
    }

    pub(crate) fn new<E>(threads: usize, build_err: fn(String) -> E) -> Result<Self, E> {
        Self::build_raw(threads).map_err(build_err)
    }

    pub(crate) fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        let mut f = Some(f);
        let mut out: Option<R> = None;
        let mut run = || {
            if let Some(cb) = f.take() {
                out = Some(cb());
            }
        };
        install_in_existing_pool(&self.0, &mut run);
        #[expect(
            clippy::expect_used,
            reason = "install_in_existing_pool always invokes run synchronously"
        )]
        out.expect("ParallelPool::install output populated")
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
        if limit < current_num_threads() && install_in_pool(limit, &mut run).is_ok() {
            #[expect(
                clippy::expect_used,
                reason = "install_in_pool always invokes run synchronously"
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

/// Execute `f` inside an explicit Rayon pool sized to `threads`, propagating any
/// active scoped `resource_budget` across pool workers.
pub(crate) fn run_in_thread_pool<R: Send, E: Send>(
    threads: usize,
    build_err: fn(String) -> E,
    f: impl FnOnce() -> Result<R, E> + Send,
) -> Result<R, E> {
    let mut f = Some(f);
    let mut out: Option<Result<R, E>> = None;
    let mut run = || {
        if let Some(cb) = f.take() {
            out = Some(cb());
        }
    };
    install_in_pool(threads.max(1), &mut run).map_err(build_err)?;
    #[expect(
        clippy::expect_used,
        reason = "install_in_pool always invokes run synchronously"
    )]
    out.expect("run_in_thread_pool output populated")
}

#[inline(never)]
fn join_dyn(left: &mut (dyn FnMut() + Send), right: &mut (dyn FnMut() + Send)) {
    rayon::join(left, right);
}

/// Run two closures potentially in parallel within the active Rayon pool.
pub(crate) fn par_join<A: Send, B: Send>(
    fa: impl FnOnce() -> A + Send,
    fb: impl FnOnce() -> B + Send,
) -> (A, B) {
    let mut fa = Some(fa);
    let mut fb = Some(fb);
    let mut out_a: Option<A> = None;
    let mut out_b: Option<B> = None;
    let mut run_a = || {
        if let Some(cb) = fa.take() {
            out_a = Some(cb());
        }
    };
    let mut run_b = || {
        if let Some(cb) = fb.take() {
            out_b = Some(cb());
        }
    };
    join_dyn(&mut run_a, &mut run_b);
    #[expect(
        clippy::expect_used,
        reason = "join_dyn always executes both closures synchronously before returning"
    )]
    (
        out_a.expect("par_join left output populated"),
        out_b.expect("par_join right output populated"),
    )
}

#[repr(align(128))]
struct WorkerRange {
    cur: AtomicUsize,
    end: usize,
}

fn build_worker_ranges(n_items: usize, n_workers: usize) -> Vec<WorkerRange> {
    let n_workers = n_workers.max(1);
    let base = n_items / n_workers;
    let rem = n_items % n_workers;
    let mut ranges = Vec::with_capacity(n_workers);
    let mut offset = 0usize;
    for w in 0..n_workers {
        let len = base + usize::from(w < rem);
        let end = offset + len;
        ranges.push(WorkerRange {
            cur: AtomicUsize::new(offset),
            end,
        });
        offset = end;
    }
    ranges
}

#[inline(never)]
fn drain_worker_slot(
    slot: &WorkerRange,
    first_err_idx: Option<&AtomicUsize>,
    local_chunk: usize,
    steal_only: bool,
    work: &mut dyn FnMut(usize, usize) -> bool,
) -> bool {
    let mut cur = slot.cur.load(Ordering::Relaxed);
    while cur < slot.end {
        if let Some(limit) = first_err_idx {
            if cur >= limit.load(Ordering::Relaxed) {
                return false;
            }
        }
        let rem = slot.end - cur;
        let take = if steal_only {
            if local_chunk > 1 {
                local_chunk.min(rem)
            } else if local_chunk == 0 {
                (rem / 8).clamp(1, 4)
            } else {
                1
            }
        } else if local_chunk == 0 {
            (rem / 4).clamp(1, 4)
        } else {
            local_chunk.min(rem)
        };
        let next = cur + take;
        match slot
            .cur
            .compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => {
                if !work(cur, next) {
                    return false;
                }
                cur = slot.cur.load(Ordering::Relaxed);
            }
            Err(actual) => cur = actual,
        }
    }
    true
}

#[inline(never)]
fn claim_stealing_loop(
    ranges: &[WorkerRange],
    wid: usize,
    first_err_idx: Option<&AtomicUsize>,
    local_chunk: usize,
    work: &mut dyn FnMut(usize, usize) -> bool,
) {
    let n_workers = ranges.len();
    if n_workers == 0 {
        return;
    }
    if wid < n_workers {
        let _ = drain_worker_slot(&ranges[wid], first_err_idx, local_chunk, false, work);
    }
    let start_victim = wid.wrapping_mul(7) % n_workers;
    for offset in 0..n_workers {
        let victim = (start_victim + offset) % n_workers;
        if victim == wid {
            continue;
        }
        let _ = drain_worker_slot(&ranges[victim], first_err_idx, local_chunk, true, work);
    }
}

/// Execute `worker(worker_id)` across `n_workers` logical workers in the active Rayon pool.
#[inline(never)]
pub(crate) fn par_run_workers(n_workers: usize, worker: &(dyn Fn(usize) + Sync)) {
    if n_workers <= 1 {
        worker(0);
        return;
    }
    (0..n_workers).into_par_iter().for_each(worker);
}

fn resolve_chunk_and_workers(n_items: usize, chunk: usize) -> (usize, usize) {
    let avail = active_worker_count(n_items);
    if chunk == 0 {
        (0, avail)
    } else {
        let step = chunk.clamp(1, n_items.max(1));
        let n_workers = avail.min(n_items.div_ceil(step).max(1));
        (step, n_workers)
    }
}

#[inline(never)]
fn par_split_range_dyn(
    start: usize,
    end: usize,
    leaf: usize,
    first_err_idx: Option<&AtomicUsize>,
    worker_range: &(dyn Fn(usize, usize) -> Option<usize> + Sync),
) {
    if let Some(limit) = first_err_idx {
        if start >= limit.load(Ordering::Relaxed) {
            return;
        }
    }
    let len = end - start;
    if len <= leaf {
        if let Some(err_idx) = worker_range(start, end) {
            if let Some(limit) = first_err_idx {
                limit.fetch_min(err_idx, Ordering::Relaxed);
            }
        }
        return;
    }
    let mid = start + len / 2;
    let mut left = || par_split_range_dyn(start, mid, leaf, first_err_idx, worker_range);
    let mut right = || par_split_range_dyn(mid, end, leaf, first_err_idx, worker_range);
    join_dyn(&mut left, &mut right);
}

/// Execute `worker_range(start, end)` across recursive Rayon work-stealing ranges of `0..n_items`,
/// short-circuiting indices above the lowest observed error index while guaranteeing all lower
/// indices are still checked for deterministic first-error reporting.
#[inline(never)]
pub(crate) fn par_try_run_workers(
    n_items: usize,
    chunk: usize,
    worker_range: &(dyn Fn(usize, usize) -> Option<usize> + Sync),
) {
    if n_items == 0 {
        return;
    }
    let leaf = chunk.clamp(1, n_items);
    let first_err_idx = AtomicUsize::new(usize::MAX);
    par_split_range_dyn(0, n_items, leaf, Some(&first_err_idx), worker_range);
}

struct SlotBuffer<T> {
    slots: Vec<UnsafeCell<MaybeUninit<T>>>,
    init: Vec<AtomicBool>,
}

// SAFETY: Every index `0..slots.len()` is written at most once by the unique
// worker that claims that index via `claim_stealing_loop`, before `init[idx]` is
// published with `Ordering::Release` when `T` needs drop. Final ownership
// transfer and `Drop` run only with `&mut self` after all workers have joined.
unsafe impl<T: Send> Sync for SlotBuffer<T> {}

impl<T> SlotBuffer<T> {
    fn new(len: usize) -> Self {
        let mut slots: Vec<UnsafeCell<MaybeUninit<T>>> = Vec::with_capacity(len);
        // SAFETY: `UnsafeCell<MaybeUninit<T>>` allows uninitialized bytes and
        // `with_capacity(len)` guarantees at least `len` allocated slots.
        unsafe {
            slots.set_len(len);
        }
        let init = if std::mem::needs_drop::<T>() {
            std::iter::repeat_with(|| AtomicBool::new(false))
                .take(len)
                .collect()
        } else {
            Vec::new()
        };
        Self { slots, init }
    }

    /// Write `val` into uninitialized slot `idx`.
    ///
    /// # Safety
    /// Caller must hold exclusive logical ownership of `idx` (`idx < self.slots.len()`)
    /// and must not have previously initialized `idx`.
    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        if let Some(slot) = self.slots.get(idx) {
            // SAFETY: Caller guarantees exclusive ownership of uninitialized `slot`.
            unsafe {
                (*slot.get()).write(val);
            }
            if let Some(flag) = self.init.get(idx) {
                flag.store(true, Ordering::Release);
            }
        }
    }

    /// Transfer ownership of the fully initialized backing buffer into `Vec<T>` in place.
    ///
    /// # Safety
    /// Caller must ensure every slot in `0..self.slots.len()` has been initialized.
    unsafe fn into_vec(mut self) -> Vec<T> {
        self.init.clear();
        let mut slots = std::mem::ManuallyDrop::new(std::mem::take(&mut self.slots));
        let ptr = slots.as_mut_ptr().cast::<T>();
        let len = slots.len();
        let cap = slots.capacity();
        // SAFETY: Both `UnsafeCell` and `MaybeUninit` are `#[repr(transparent)]`,
        // so `[UnsafeCell<MaybeUninit<T>>]` shares identical size, alignment, and
        // allocator layout with `[T]`, and every element in `0..len` is initialized.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T> Drop for SlotBuffer<T> {
    fn drop(&mut self) {
        if self.init.is_empty() {
            return;
        }
        for (slot, flag) in self.slots.iter_mut().zip(self.init.iter_mut()) {
            let is_init = flag.get_mut();
            if *is_init {
                *is_init = false;
                // SAFETY: `*is_init` was true, so `slot` holds a live `T` not yet dropped.
                unsafe { slot.get_mut().assume_init_drop() };
            }
        }
    }
}

struct SendSlicePtr<'a, T> {
    ptr: NonNull<T>,
    len: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: `SendSlicePtr` wraps an exclusive `&'a mut [T]` whose lifetime is
// strictly bounded by the calling parallel scope; `T: Send` allows disjoint
// element sub-slices to be written across worker threads.
unsafe impl<T: Send> Send for SendSlicePtr<'_, T> {}
// SAFETY: Callers partition `0..len` into pairwise-disjoint sub-ranges before
// materializing `&mut [T]` slices.
unsafe impl<T: Send> Sync for SendSlicePtr<'_, T> {}

impl<'a, T> SendSlicePtr<'a, T> {
    fn new(slice: &'a mut [T]) -> Self {
        Self {
            ptr: NonNull::new(slice.as_mut_ptr()).unwrap_or_else(NonNull::dangling),
            len: slice.len(),
            _marker: PhantomData,
        }
    }

    /// Materialize a disjoint mutable sub-slice `[offset .. offset + len)`.
    ///
    /// # Safety
    /// Callers must guarantee `[offset .. offset + len)` is within `0..self.len`
    /// and is pairwise disjoint from all concurrently accessed sub-slices.
    #[expect(
        clippy::mut_from_ref,
        reason = "parallel partitioner yields strictly disjoint sub-slices backed by exclusive &'a mut [T]"
    )]
    unsafe fn subslice_mut(&self, offset: usize, len: usize) -> &mut [T] {
        if len == 0 || offset >= self.len || offset.saturating_add(len) > self.len {
            return &mut [];
        }
        // SAFETY: `offset + len <= self.len` and caller guarantees disjointness.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(offset), len) }
    }
}

fn record_first_error<E>(err_slot: &Mutex<Option<(usize, E)>>, idx: usize, err: E) {
    if let Ok(mut guard) = err_slot.lock() {
        match guard.as_ref() {
            Some((prev_idx, _)) if *prev_idx <= idx => {}
            _ => *guard = Some((idx, err)),
        }
    }
}

fn take_first_error<E>(err_slot: Mutex<Option<(usize, E)>>) -> Option<E> {
    match err_slot.into_inner() {
        Ok(opt) => opt.map(|(_, err)| err),
        Err(poisoned) => poisoned.into_inner().map(|(_, err)| err),
    }
}

fn par_run_workers_with_init<S, I, F>(n_items: usize, chunk: usize, init: I, f: F)
where
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) + Sync,
{
    if n_items == 0 {
        return;
    }
    if n_items == 1 {
        let mut scratch = init();
        f(&mut scratch, 0);
        return;
    }
    if std::mem::size_of::<S>() == 0 {
        let leaf = chunk.clamp(1, n_items);
        let worker_range = |start: usize, end: usize| -> Option<usize> {
            let mut scratch = init();
            for idx in start..end {
                f(&mut scratch, idx);
            }
            None
        };
        par_split_range_dyn(0, n_items, leaf, None, &worker_range);
        return;
    }
    let (local_chunk, n_workers) = resolve_chunk_and_workers(n_items, chunk);
    let ranges = build_worker_ranges(n_items, n_workers);
    let run_worker = |wid: usize| {
        let mut scratch = init();
        let mut step_fn = |start: usize, end: usize| -> bool {
            for idx in start..end {
                f(&mut scratch, idx);
            }
            true
        };
        claim_stealing_loop(&ranges, wid, None, local_chunk, &mut step_fn);
    };
    par_run_workers(n_workers, &run_worker);
}

fn par_try_run_workers_with_init<S, E, I, F>(
    n_items: usize,
    chunk: usize,
    init: I,
    f: F,
) -> Result<(), E>
where
    E: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> Result<(), E> + Sync,
{
    if n_items == 0 {
        return Ok(());
    }
    if n_items == 1 {
        let mut scratch = init();
        return f(&mut scratch, 0);
    }
    if std::mem::size_of::<S>() == 0 {
        let err_slot: Mutex<Option<(usize, E)>> = Mutex::new(None);
        let worker_range = |start: usize, end: usize| -> Option<usize> {
            let mut scratch = init();
            for idx in start..end {
                if let Err(err) = f(&mut scratch, idx) {
                    record_first_error(&err_slot, idx, err);
                    return Some(idx);
                }
            }
            None
        };
        par_try_run_workers(n_items, chunk, &worker_range);
        return match take_first_error(err_slot) {
            Some(err) => Err(err),
            None => Ok(()),
        };
    }
    let (local_chunk, n_workers) = resolve_chunk_and_workers(n_items, chunk);
    let ranges = build_worker_ranges(n_items, n_workers);
    let first_err_idx = AtomicUsize::new(usize::MAX);
    let err_slot: Mutex<Option<(usize, E)>> = Mutex::new(None);
    let run_worker = |wid: usize| {
        let mut scratch = init();
        let mut step_fn = |start: usize, end: usize| -> bool {
            for idx in start..end {
                if idx >= first_err_idx.load(Ordering::Relaxed) {
                    return false;
                }
                if let Err(err) = f(&mut scratch, idx) {
                    record_first_error(&err_slot, idx, err);
                    first_err_idx.fetch_min(idx, Ordering::Relaxed);
                    return false;
                }
            }
            true
        };
        claim_stealing_loop(
            &ranges,
            wid,
            Some(&first_err_idx),
            local_chunk,
            &mut step_fn,
        );
    };
    par_run_workers(n_workers, &run_worker);
    match take_first_error(err_slot) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Process fixed-`stride` mutable chunks of `slice` in parallel with per-worker scratch `S`.
pub(crate) fn par_chunks_mut_try_with_init<T, S, E, I, F>(
    slice: &mut [T],
    stride: usize,
    chunk: usize,
    init: I,
    f: F,
) -> Result<(), E>
where
    T: Send,
    E: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [T]) -> Result<(), E> + Sync,
{
    if slice.is_empty() || stride == 0 {
        return Ok(());
    }
    let n_items = slice.len() / stride;
    if n_items == 0 {
        return Ok(());
    }
    if n_items == 1 {
        let mut scratch = init();
        return f(&mut scratch, 0, &mut slice[..stride]);
    }
    let ptr = SendSlicePtr::new(slice);
    par_try_run_workers_with_init(n_items, chunk, init, |scratch, idx| {
        let offset = idx * stride;
        // SAFETY: Each `idx` is claimed uniquely via `claim_stealing_loop`, so
        // `[idx * stride .. (idx + 1) * stride)` is pairwise disjoint.
        let chunk_slice = unsafe { ptr.subslice_mut(offset, stride) };
        f(scratch, idx, chunk_slice)
    })
}

/// Process fixed-`stride` mutable chunks of `slice` in parallel.
pub(crate) fn par_chunks_mut_try<T, E, F>(
    slice: &mut [T],
    stride: usize,
    chunk: usize,
    f: F,
) -> Result<(), E>
where
    T: Send,
    E: Send,
    F: Fn(usize, &mut [T]) -> Result<(), E> + Sync,
{
    par_chunks_mut_try_with_init(slice, stride, chunk, || (), |(), idx, c| f(idx, c))
}

fn validate_var_chunk_offsets(offsets: &[usize], slice_len: usize) {
    assert!(
        offsets[0] <= slice_len,
        "par_var_chunks_mut_try offset {} out of bounds for slice length {}",
        offsets[0],
        slice_len
    );
    for pair in offsets.windows(2) {
        assert!(
            pair[0] <= pair[1] && pair[1] <= slice_len,
            "par_var_chunks_mut_try requires monotonic offsets within slice length {} (got {}..{})",
            slice_len,
            pair[0],
            pair[1]
        );
    }
}

/// Process variable-length mutable sub-slices partitioned by monotonic `offsets` (`len = n_items + 1`).
///
/// # Panics
/// Panics if `offsets` is non-monotonic (`offsets[i] > offsets[i + 1]`) or exceeds `slice.len()`.
pub(crate) fn par_var_chunks_mut_try<T, E, F>(
    slice: &mut [T],
    offsets: &[usize],
    chunk: usize,
    f: F,
) -> Result<(), E>
where
    T: Send,
    E: Send,
    F: Fn(usize, &mut [T]) -> Result<(), E> + Sync,
{
    let n_items = offsets.len().saturating_sub(1);
    if n_items == 0 {
        return Ok(());
    }
    validate_var_chunk_offsets(offsets, slice.len());
    if n_items == 1 {
        let start = offsets[0];
        let end = offsets[1];
        return f(0, &mut slice[start..end]);
    }
    let ptr = SendSlicePtr::new(slice);
    let err_slot: Mutex<Option<(usize, E)>> = Mutex::new(None);
    let worker_range = |start: usize, end: usize| -> Option<usize> {
        for idx in start..end {
            let s = offsets[idx];
            let e = offsets[idx + 1];
            let len = e - s;
            // SAFETY: Monotonicity and bounds were validated above, and each `idx` is
            // uniquely claimed via `claim_stealing_loop`, yielding pairwise-disjoint slices.
            let sub = unsafe { ptr.subslice_mut(s, len) };
            if let Err(err) = f(idx, sub) {
                record_first_error(&err_slot, idx, err);
                return Some(idx);
            }
        }
        None
    };
    par_try_run_workers(n_items, chunk, &worker_range);
    match take_first_error(err_slot) {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Map `0..n_items` in parallel with per-worker scratch `S` and collect in index order.
pub(crate) fn par_collect_with_init<S, R, I, F>(
    n_items: usize,
    chunk: usize,
    init: I,
    f: F,
) -> Vec<R>
where
    R: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> R + Sync,
{
    if n_items == 0 {
        return Vec::new();
    }
    if n_items == 1 {
        let mut scratch = init();
        return vec![f(&mut scratch, 0)];
    }
    let buf = SlotBuffer::new(n_items);
    par_run_workers_with_init(n_items, chunk, init, |scratch, idx| {
        let val = f(scratch, idx);
        // SAFETY: `idx` was uniquely claimed and is uninitialized.
        unsafe { buf.write(idx, val) };
    });
    // SAFETY: `par_run_workers_with_init` visited every index in `0..n_items`.
    unsafe { buf.into_vec() }
}

/// Map `0..n_items` in parallel and collect in index order.
pub(crate) fn par_collect<R, F>(n_items: usize, chunk: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    par_collect_with_init(n_items, chunk, || (), |(), idx| f(idx))
}

/// Fallibly map `0..n_items` in parallel with per-worker scratch `S` and collect in index order.
pub(crate) fn par_try_collect_with_init<S, R, E, I, F>(
    n_items: usize,
    chunk: usize,
    init: I,
    f: F,
) -> Result<Vec<R>, E>
where
    R: Send,
    E: Send,
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> Result<R, E> + Sync,
{
    if n_items == 0 {
        return Ok(Vec::new());
    }
    if n_items == 1 {
        let mut scratch = init();
        return Ok(vec![f(&mut scratch, 0)?]);
    }
    let buf = SlotBuffer::new(n_items);
    par_try_run_workers_with_init(n_items, chunk, init, |scratch, idx| {
        let val = f(scratch, idx)?;
        // SAFETY: `idx` was uniquely claimed and is uninitialized.
        unsafe { buf.write(idx, val) };
        Ok(())
    })?;
    // SAFETY: `par_try_run_workers_with_init` returned `Ok(())`, so every slot in `0..n_items` was written.
    Ok(unsafe { buf.into_vec() })
}

/// Fallibly map `0..n_items` in parallel and collect in index order.
pub(crate) fn par_try_collect<R, E, F>(n_items: usize, chunk: usize, f: F) -> Result<Vec<R>, E>
where
    R: Send,
    E: Send,
    F: Fn(usize) -> Result<R, E> + Sync,
{
    par_try_collect_with_init(n_items, chunk, || (), |(), idx| f(idx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn slot_buffer_drops_partial_on_error_without_leaks() {
        struct Tracked(std::sync::Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let drops = std::sync::Arc::new(AtomicUsize::new(0));
        let res: Result<Vec<Tracked>, usize> = par_try_collect(32, 1, |idx| {
            if idx == 13 {
                Err(idx)
            } else {
                Ok(Tracked(drops.clone()))
            }
        });
        assert_eq!(res.err(), Some(13));
        assert!(drops.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn slot_buffer_drops_partial_on_panic_without_leaks() {
        struct Tracked(std::sync::Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let drops = std::sync::Arc::new(AtomicUsize::new(0));
        let drops_ref = drops.clone();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _ = par_collect(16, 1, move |idx| {
                if idx == 7 {
                    panic!("intentional test panic");
                }
                Tracked(drops_ref.clone())
            });
        }));
        assert!(panicked.is_err());
        assert!(drops.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    fn par_collect_preserves_index_order() {
        let out = par_collect(128, 4, |i| i * 3 + 1);
        let expected: Vec<usize> = (0..128).map(|i| i * 3 + 1).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn par_chunks_mut_try_writes_disjoint_rows() {
        let mut buf = vec![0usize; 64];
        par_chunks_mut_try(&mut buf, 8, 1, |row_i, chunk| {
            for (j, slot) in chunk.iter_mut().enumerate() {
                *slot = row_i * 100 + j;
            }
            Ok::<(), ()>(())
        })
        .unwrap();
        for r in 0..8 {
            for c in 0..8 {
                assert_eq!(buf[r * 8 + c], r * 100 + c);
            }
        }
    }

    #[test]
    #[should_panic(expected = "monotonic offsets")]
    fn par_var_chunks_mut_try_rejects_non_monotonic_offsets() {
        let mut buf = vec![0usize; 12];
        let _ = par_var_chunks_mut_try(&mut buf, &[0, 8, 2, 10], 1, |_idx, chunk| {
            chunk.fill(1);
            Ok::<(), ()>(())
        });
    }
}
