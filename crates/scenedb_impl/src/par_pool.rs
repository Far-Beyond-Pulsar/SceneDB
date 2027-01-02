//! The parked worker threads behind `World::par_for_each`.
//!
//! They live here, not in `scenedb_api`, because the API crate holds no state: the API reaches this through
//! `Runtime::par_run`. Created on the first parallel pass and kept: starting eight threads costs about as much
//! as a pass over a million rows.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = *const (dyn Fn(usize) + Sync);

struct State {
    generation: u64,
    job: Option<Job>,
    /// Workers with an id up to this may join the current job (ids start at 1; the caller is 0).
    extra: usize,
}
struct Inner {
    state: Mutex<State>,
    wake: Condvar,
    /// Workers inside the current job.
    running: AtomicUsize,
    /// Mirror of `State::generation`, so idle workers spin on a plain load instead of the mutex.
    gen_hint: std::sync::atomic::AtomicU64,
    panicked: std::sync::atomic::AtomicBool,
    /// One job at a time; a second caller runs on scoped threads instead of waiting.
    busy: Mutex<()>,
}
// SAFETY: `Job` is only dereferenced between `run`'s publish and its wait for `running == 0`.
unsafe impl Send for Inner {}
// SAFETY: as above; the closure behind `Job` is also `Sync`.
unsafe impl Sync for Inner {}

struct Pool {
    inner: Arc<Inner>,
    workers: usize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

fn get() -> &'static Pool {
    POOL.get_or_init(|| {
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(1).max(1);
        let inner = Arc::new(Inner {
            state: Mutex::new(State { generation: 0, job: None, extra: 0 }),
            wake: Condvar::new(),
            running: AtomicUsize::new(0),
            gen_hint: std::sync::atomic::AtomicU64::new(0),
            panicked: std::sync::atomic::AtomicBool::new(false),
            busy: Mutex::new(()),
        });
        for i in 0..workers {
            let inner = Arc::clone(&inner);
            std::thread::Builder::new()
                .name(format!("scenedb-par-{i}"))
                .spawn(move || worker(&inner, i + 1))
                .expect("scenedb: cannot start a parallel-query worker");
        }
        Pool { inner, workers }
    })
}

fn worker(inner: &Inner, id: usize) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = inner.state.lock().unwrap();
            // Short spin first: the next pass of a frame usually follows within microseconds.
            loop {
                if st.generation != seen {
                    break;
                }
                drop(st);
                let mut woke = false;
                for _ in 0..4000 {
                    std::hint::spin_loop();
                    if inner.gen_hint.load(Ordering::Acquire) != seen {
                        woke = true;
                        break;
                    }
                }
                st = inner.state.lock().unwrap();
                if !woke && st.generation == seen {
                    st = inner.wake.wait(st).unwrap();
                }
            }
            seen = st.generation;
            if id > st.extra {
                continue;
            }
            inner.running.fetch_add(1, Ordering::AcqRel);
            st.job
        };
        if let Some(job) = job {
            // SAFETY: `run` keeps the closure alive until `running` returns to zero.
            let f = unsafe { &*job };
            if catch_unwind(AssertUnwindSafe(|| f(id))).is_err() {
                inner.panicked.store(true, Ordering::Release);
            }
        }
        inner.running.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pool {
    /// Run `f` on the calling thread and on up to `extra` pool workers; returns when all have finished.
    /// `false` if the pool is already running another job (the caller should use its own threads).
    fn run(&self, extra: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
        let Ok(_busy) = self.inner.busy.try_lock() else { return false };
        let extra = extra.min(self.workers);
        {
            let mut st = self.inner.state.lock().unwrap();
            st.generation += 1;
            self.inner.gen_hint.store(st.generation, Ordering::Release);
            // SAFETY: lifetime erased; see `Inner`'s Send impl. The wait below outlives every use.
            st.job = Some(unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f) });
            st.extra = extra;
        }
        self.inner.wake.notify_all();
        let own = catch_unwind(AssertUnwindSafe(|| f(0)));
        // Stop late joiners, then wait for those inside.
        self.inner.state.lock().unwrap().extra = 0;
        while self.inner.running.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        self.inner.state.lock().unwrap().job = None;
        if self.inner.panicked.swap(false, Ordering::AcqRel) || own.is_err() {
            panic!("a parallel query closure panicked");
        }
        true
    }
}

/// Run `f` on the calling thread and on up to `extra` pool workers; returns when all have finished.
/// `false` if the pool is already running another job (the caller should use its own threads).
pub(crate) fn par_run(extra: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
    get().run(extra, f)
}
