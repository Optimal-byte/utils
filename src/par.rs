//! Utility methods to run parallel tasks in a threadpool.

use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::panic::AssertUnwindSafe;
use std::sync::atomic::Ordering::*;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16};
use std::sync::{Condvar, LazyLock, Mutex, atomic};
use std::thread::{self, Thread};

pub static THREADS: LazyLock<usize> =
    LazyLock::new(|| thread::available_parallelism().unwrap().get().min(0xFFFF));

cfg_select! {
    target_has_atomic = "128" => {
        type MaxAtomic = atomic::AtomicU128;
        type BaseUInt = u128;
    }
    target_has_atomic = "64" => {
        type MaxAtomic = atomic::AtomicU64;
        type BaseUInt = u64;
    }
    target_has_atomic = "32" => {
        type MaxAtomic = atomic::AtomicU32;
        type BaseUInt = u32;
    }
    target_has_atomic = "16" => {
        type MaxAtomic = atomic::AtomicU16;
        type BaseUInt = u16;
    }
    _ => {
        compile_error! {"target does not support at least a 2 byte wide atomic"}
    }
}

const BASE_SZ: usize = size_of::<BaseUInt>() * 8;

/// Executes f in `n` seperate threads, where `n` is the available parallelism.
#[inline]
pub fn spawn<F, R>(f: F) -> Vec<R>
where
    F: Fn(usize) -> R + Copy + Send,
    R: Send,
{
    let mut results = Box::new_uninit_slice(*THREADS);

    scope(|scope| {
        let mut r_iter = results.iter_mut();
        for (id, res) in r_iter.by_ref().take(*THREADS - 1).enumerate() {
            let f = move || {
                res.write(f(id));
            };
            scope.scope_submit(f, id);
        }
        r_iter.next().unwrap().write(f(*THREADS - 1));
    });

    // scope() would have panicked if any of the worker threads panicked,
    // so we are certain that every task succeeded and every
    // element has been initialised.
    unsafe { results.assume_init().into_vec() }
}

/// Spawns `n` scoped threads that each receive a
/// [work stealing](https://en.wikipedia.org/wiki/Work_stealing) iterator.
/// Work stealing is an efficient strategy that keeps each CPU core busy when some items take longer
/// than others to process, used by popular libraries such as [rayon](https://github.com/rayon-rs/rayon).
/// Processing at different rates also happens on many modern CPUs with
/// [heterogeneous performance and efficiency cores](https://en.wikipedia.org/wiki/ARM_big.LITTLE).
pub fn spawn_parallel_iterator<F, R, T>(items: &[T], f: F) -> Vec<R>
where
    F: Fn(Par<ParIter<'_, T>>) -> R + Copy + Send,
    R: Send,
    T: Sync,
{
    let workers = even_split_helper(items.len());

    worker_spawn((workers.as_slice(), items), f)
}

pub fn par_chunks<F, R, T>(items: &[T], f: F) -> Vec<R>
where
    F: Fn(&[T]) -> R + Copy + Send,
    R: Send,
    T: Sync,
{
    let len = items.len();
    spawn(move |id| {
        let start = id * len / *THREADS;
        let end = (id + 1) * len / *THREADS;
        f(&items[start..end])
    })
}

pub fn spawn_parallel_indexed_iterator<F, R>(len: usize, f: F) -> Vec<R>
where
    F: Fn(ParIterIndex<'_>) -> R + Copy + Send,
    R: Send,
{
    let workers = &even_split_helper(len);

    spawn(move |id| f(ParIterIndex { id, workers }))
}

fn even_split_helper<'a>(len: usize) -> Vec<WorkBounds> {
    // Initially divide work as evenly as possible among each worker thread.
    (0..*THREADS)
        .map(|id| {
            let start = id * len / *THREADS;
            let end = (id + 1) * len / *THREADS;
            assert!(start <= end, "s = {start}, e = {end}");
            WorkBounds::new(start, end)
        })
        .collect()
}

/// Iterates in parallel through every possible pair of elements in the slice.
/// A pair cannot consist of the same two elements.
/// The same two elements in a different order do not count as unique.
/// Does n(n-1)/2 iterations.
/// This changes the initial distribution of work to account for unbalanced nature of this task.
pub fn spawn_parallel_pair_iterator<F, R, T>(items: &[T], f: F) -> Vec<R>
where
    F: Fn(Par<ParPairIter<'_, T>>) -> R + Copy + Send,
    R: Send,
    T: Sync,
{
    let workers = pair_helper(items.len());
    let base = (workers.as_slice(), items);
    worker_spawn(base, f)
}

/// This is simply `spawn_parallel_pair_iterator()` but returns indexes rather than the values to the threads.
pub fn spawn_parallel_indexed_pair_iterator<F, R>(len: usize, f: F) -> Vec<R>
where
    F: Fn(Par<ParIndexPairIter<'_>>) -> R + Copy + Send,
    R: Send,
{
    let workers = pair_helper(len);
    let base = (workers.as_slice(), len);
    worker_spawn(base, f)
}

fn pair_helper<'a>(len: usize) -> Vec<WorkBounds> {
    #[inline]
    fn pair_eq(n: usize, inner_idx: usize) -> usize {
        let t1 = 2 * n - 1;
        (t1 - (t1 * t1 - 8 * inner_idx).isqrt()).div_ceil(2)
    }

    let tot_sz = len * (len - 1) / 2;

    // Initially divide work as evenly as possible among each worker thread accounting for pairwise distribution.
    (0..*THREADS)
        .map(|id| {
            let start = pair_eq(len, id * tot_sz / *THREADS);
            let end = pair_eq(len, (id + 1) * tot_sz / *THREADS);

            assert!(start <= end, "{start}, {end}");
            WorkBounds::new(start, end)
        })
        .collect()
}

#[inline]
fn worker_spawn<F, I, R, T>(base: T, f: F) -> Vec<R>
where
    F: Fn(Par<I>) -> R + Copy + Send,
    I: ParallelIterator<ParBase = T>,
    R: Send,
    T: Copy + Send,
{
    spawn(move |id| f(Par(I::from_base(base, id))))
}

pub trait ParallelIterator: Sized {
    type ParBase;
    type ParItem: Send;

    fn from_base(b: Self::ParBase, id: usize) -> Self;
    fn id(&self) -> usize;
    fn par_next(&mut self) -> Option<Self::ParItem>;
}

pub struct Par<P>(P);

impl<P> Iterator for Par<P>
where
    P: ParallelIterator,
{
    type Item = <P as ParallelIterator>::ParItem;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.par_next()
    }
}

impl<P> Deref for Par<P> {
    type Target = P;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a, T: Sync> ParallelIterator for ParIter<'a, T> {
    type ParBase = (&'a [WorkBounds], &'a [T]);
    type ParItem = &'a T;

    #[inline]
    fn id(&self) -> usize {
        self.0.id
    }

    #[inline]
    fn from_base(b: Self::ParBase, id: usize) -> Self {
        ParIter(ParIterIndex { id, workers: b.0 }, b.1)
    }

    #[inline]
    fn par_next(&mut self) -> Option<Self::ParItem> {
        self.0.next().map(|index| &self.1[index])
    }
}

impl<'a, T: Sync> ParallelIterator for ParPairIter<'a, T> {
    type ParBase = (&'a [WorkBounds], &'a [T]);
    type ParItem = (&'a T, &'a [T]);

    #[inline]
    fn id(&self) -> usize {
        self.0.id
    }

    #[inline]
    fn from_base(b: Self::ParBase, id: usize) -> Self {
        ParPairIter(ParIterIndex { id, workers: b.0 }, b.1)
    }

    #[inline]
    fn par_next(&mut self) -> Option<Self::ParItem> {
        self.0
            .next()
            .map(|index| (&self.1[index], &self.1[index + 1..]))
    }
}

impl<'a> ParallelIterator for ParIndexPairIter<'a> {
    type ParBase = (&'a [WorkBounds], usize);
    type ParItem = (usize, std::ops::Range<usize>);

    #[inline]
    fn id(&self) -> usize {
        self.0.id
    }

    #[inline]
    fn from_base(b: Self::ParBase, id: usize) -> Self {
        ParIndexPairIter(ParIterIndex { id, workers: b.0 }, b.1)
    }

    #[inline]
    fn par_next(&mut self) -> Option<Self::ParItem> {
        self.0.next().map(|index| (index, index + 1..self.1))
    }
}

pub struct ParIter<'a, T>(ParIterIndex<'a>, &'a [T]);
pub struct ParIndexPairIter<'a>(ParIterIndex<'a>, usize);
pub struct ParPairIter<'a, T>(ParIterIndex<'a>, &'a [T]);

#[derive(Clone, Copy)]
pub struct ParIterIndex<'a> {
    id: usize,
    workers: &'a [WorkBounds],
}

impl<'a> Iterator for ParIterIndex<'a> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        let worker = &self.workers[self.id];

        // First try taking from our own queue.
        if let Some(start) = worker.take_one() {
            // There's still items to process.
            return Some(start);
        }

        // Trying to steal from another worker
        loop {
            let (other, current, size) = self
                .workers
                .iter()
                .filter_map(|other| {
                    let current = other.0.load(Relaxed);
                    let [start, end] = unpack(current);
                    let size = end - start;

                    (size > 1).then_some((other, current, size))
                })
                .max_by_key(|&(_, _, size)| size)?;

            let [start, end] = unpack(current);
            let middle = start + size / 2;

            let next = pack(start, middle);
            let stolen = pack(middle + 1, end);

            // We could be preempted by another thread stealing or by the owning worker
            // thread finishing an item, so check indices are still unmodified.
            if other
                .0
                .compare_exchange(current, next, Relaxed, Relaxed)
                .is_ok()
            {
                worker.0.store(stolen, Relaxed);
                break Some(middle);
            }
        }
    }
}

/// Intentionally force alignment to 128 bytes to make a best effort attempt to place an atomic
/// on its own cache line. This reduces contention and improves performance for common
/// CPU caching protocols such as [MESI](https://en.wikipedia.org/wiki/MESI_protocol).
#[repr(align(128))]
#[derive(Clone, Copy)]
pub struct CachePadding<T>(pub T);

impl<T> Deref for CachePadding<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadding<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

pub struct WorkBounds(CachePadding<MaxAtomic>);

#[inline]
fn pack(start: usize, end: usize) -> BaseUInt {
    start as BaseUInt | (end as BaseUInt) << BASE_SZ / 2
}

#[inline]
fn unpack(n: BaseUInt) -> [usize; 2] {
    [
        (n & (1 << BASE_SZ / 2) - 1) as usize,
        (n >> BASE_SZ / 2) as usize,
    ]
}

impl WorkBounds {
    #[inline]
    fn new(start: usize, end: usize) -> Self {
        assert!(end.unbounded_shr(BASE_SZ as u32 / 2) == 0 && start.unbounded_shr(BASE_SZ as u32 / 2) == 0);
        WorkBounds(CachePadding(MaxAtomic::new(pack(start, end))))
    }

    /// Try to take one item from this worker
    #[inline]
    fn take_one(&self) -> Option<usize> {
        let [start, end] = unpack(self.0.load(Relaxed));
        if start == end {
            return None;
        }

        // Only this thread can modify start and stealing always leaves at least one item behind.
        self.0.fetch_add(1, Relaxed);
        Some(start)
    }
}

type Job = dyn FnOnce() + Send + 'static;

struct Pool {
    functions: Box<[CachePadding<(Mutex<Option<Box<Job>>>, Condvar)>]>,
    num_running: CachePadding<AtomicU16>,
    panicked: AtomicBool,
    main_thread: CachePadding<AtomicPtr<()>>,
    in_use: CachePadding<Mutex<()>>,
}

static GLOBAL: LazyLock<Pool> = LazyLock::new(|| {
    for idx in 0..*THREADS - 1 {
        let _ = thread::spawn(move || {
            let (work, cvar) = &*GLOBAL.functions[idx];
            let mut guard = work.lock().unwrap();

            loop {
                guard = cvar.wait_while(guard, |o| o.is_none()).unwrap();
                let work_fn = guard.take().unwrap();
                let _droptrig = DropTrigger;
                work_fn();
            }
        });
    }

    Pool {
        functions: std::iter::repeat_with(|| CachePadding((Mutex::new(None), Condvar::new())))
            .take(*THREADS - 1)
            .collect(),
        num_running: CachePadding(AtomicU16::new(0)),
        panicked: AtomicBool::new(false),
        main_thread: CachePadding(AtomicPtr::new(std::ptr::null_mut())),
        in_use: CachePadding(Mutex::new(())),
    }
});

pub fn init_global_threadpool() {
    LazyLock::force(&GLOBAL);
}

/// borrowed from the standard library
pub struct Scope<'scope, 'env: 'scope> {
    scope: PhantomData<&'scope mut &'scope ()>,
    env: PhantomData<&'env mut &'env ()>,
}

pub fn scope<'env, F, T>(f: F) -> T
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> T,
{
    if GLOBAL.panicked.load(Relaxed) {
        panic!("A thread panicked before");
    }

    let _lock = GLOBAL.in_use.lock();

    GLOBAL
        .main_thread
        .store(thread::current().into_raw().cast_mut(), Relaxed);

    let scope = Scope {
        env: PhantomData,
        scope: PhantomData,
    };

    // Run `f`, but catch panics so we can make sure to wait for all the threads to join.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| f(&scope)));

    while GLOBAL.num_running.load(Acquire) != 0 {
        thread::park();
    }

    // the ptr was created from a Thread::into_raw and this is the only time the Thread is dropped
    unsafe { Thread::from_raw(GLOBAL.main_thread.load(Relaxed).cast_const()) };
    let thread_panicked = GLOBAL.panicked.load(Relaxed);

    // Throw any panic from `f`, or the return value of `f` if no thread panicked.
    match result {
        Err(e) => std::panic::resume_unwind(e),
        Ok(_) if thread_panicked => panic!("A scoped thread panicked"),
        Ok(output) => output,
    }
}

impl<'scope, 'env> Scope<'scope, 'env> {
    pub fn scope_submit<F>(&'scope self, f: F, idx: usize)
    where
        F: FnOnce() + Send + 'scope,
    {
        assert!(
            idx < GLOBAL.functions.len(),
            "Attempted to submit a job to a nonexistent thread"
        );

        // The scope() function calls wait() which ensures the tasks are completed before the function returns,
        // ensuring the lifetimes of the tasks are stricly less than the lifetime of the outer scope they borrow from.
        let job = unsafe {
            let ptr = Box::into_raw(Box::new(f));
            let ptr = std::mem::transmute::<*mut (dyn FnOnce() + Send + '_), *mut Job>(ptr);
            Box::from_raw(ptr)
        };

        let (work, cvar) = &*GLOBAL.functions[idx];

        let mut guard = work
            .lock()
            .expect("Target thread panicked before submitting task");
        GLOBAL.increment_num_running_threads();
        *guard = Some(job);
        drop(guard);
        cvar.notify_one();
    }
}

impl Pool {
    #[inline]
    fn increment_num_running_threads(&self) {
        // The maximum value of THREADS is U16::MAX so the maximum number of threads in the global pool is u16::MAX - 1
        // Calling the scope submit function to submit a job will increase num_running to at most u16::MAX - 1
        self.num_running.fetch_add(1, Relaxed);
    }

    #[inline]
    fn decrement_num_running_threads(&self, panic: bool) {
        if panic {
            self.panicked.store(true, Relaxed);
        }
        if self.num_running.fetch_sub(1, Release) == 1 {
            // the ptr was created from a Thread::into_raw and we use a ManuallyDrop here to prevent a double free.
            let ptr = self.main_thread.load(Relaxed).cast_const();
            let main_thread = unsafe { ManuallyDrop::new(Thread::from_raw(ptr)) };
            main_thread.unpark();
        }
    }
}

struct DropTrigger;

impl Drop for DropTrigger {
    fn drop(&mut self) {
        // check if this drop was triggered by a panic
        let panic = thread::panicking();

        // Book-keeping so the scope knows when it's done.
        GLOBAL.decrement_num_running_threads(panic);
    }
}
