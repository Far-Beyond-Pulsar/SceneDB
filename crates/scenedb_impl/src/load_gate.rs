//! The memory of the loads that are in flight, held to one budget for the whole
//! process.
//!
//! A load costs more than what stays of it: the file's bytes, the decoded form,
//! what is written to a cache, the copy waiting for the GPU. A level names all
//! its assets at once, and without a limit as many of them are in that state
//! together as there are loader threads and loads in flight, whatever their
//! size. A kind that registered [`pulsar_scenedb::register_load_cost`] says what
//! a load of it takes; the load runs once the budget holds that, in the order
//! the world started the loads (nearest and largest first), and gives it back
//! when what it made is bound and a frame has sent it to the GPU. So a level's
//! peak is what it keeps plus the budget.
//!
//! A load larger than the budget runs alone. A waiting load holds no thread.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use pulsar_scenedb::assets::{LoadBudgetUse, LoadLease};

/// A load that costs less neither waits nor counts.
const SMALL: u64 = 1 << 20;
/// A finished load whose world does not take it in (a preview nobody draws)
/// stops counting after this long, so that it cannot stop the others.
const UNCLAIMED: Duration = Duration::from_secs(10);

/// A load, given what it holds of the budget while it runs.
type Job = Box<dyn FnOnce(Lease) + Send>;

struct Held {
    bytes: u64,
    finished: Option<Instant>,
}

struct Gate {
    limit: u64,
    held: HashMap<u64, Held>,
    in_flight: u64,
    next: u64,
    waiting: VecDeque<(u64, Job)>,
    /// The most there was in flight.
    peak: u64,
    /// The largest single load under this limit.
    largest: u64,
}

/// [`Gate::waiting`]'s length, read without its lock.
static WAITING: AtomicUsize = AtomicUsize::new(0);

fn gate() -> MutexGuard<'static, Gate> {
    static GATE: OnceLock<Mutex<Gate>> = OnceLock::new();
    GATE.get_or_init(|| {
        Mutex::new(Gate {
            limit: default_budget(pulsar_scenedb::shared_slice::machine_memory()),
            held: HashMap::new(),
            in_flight: 0,
            next: 0,
            waiting: VecDeque::new(),
            peak: 0,
            largest: 0,
        })
    })
    .lock()
    .unwrap_or_else(PoisonError::into_inner)
}

/// A sixteenth of the machine's `memory`, from 256 MiB to 4 GiB; 1 GiB where it
/// is not known.
fn default_budget(memory: Option<u64>) -> u64 {
    memory.map_or(1 << 30, |bytes| (bytes / 16).clamp(256 << 20, 4 << 30))
}

impl Gate {
    fn holds(&self, bytes: u64) -> bool {
        self.in_flight == 0 || self.in_flight.saturating_add(bytes) <= self.limit
    }

    fn take(&mut self, bytes: u64) -> Lease {
        self.next += 1;
        self.in_flight += bytes;
        self.peak = self.peak.max(self.in_flight);
        self.largest = self.largest.max(bytes);
        self.held.insert(
            self.next,
            Held {
                bytes,
                finished: None,
            },
        );
        Lease(self.next)
    }

    fn give_back(&mut self, id: u64) {
        if let Some(held) = self.held.remove(&id) {
            self.in_flight -= held.bytes;
        }
    }

    /// The waiting loads the budget holds now, in their order: a large one at the
    /// front is not passed by small ones.
    fn ready(&mut self) -> Vec<(Lease, Job)> {
        let mut ready = Vec::new();
        while self
            .waiting
            .front()
            .is_some_and(|(bytes, _)| self.holds(*bytes))
        {
            if let Some((bytes, job)) = self.waiting.pop_front() {
                ready.push((self.take(bytes), job));
            }
        }
        WAITING.store(self.waiting.len(), Ordering::Release);
        ready
    }
}

/// Queues loads on the loader threads. Not under the gate's lock.
fn run(ready: Vec<(Lease, Job)>) {
    for (lease, job) in ready {
        crate::assets::run_load(Box::new(move || job(lease)));
    }
}

/// What a load holds of the budget; given back when dropped.
struct Lease(u64);

impl Drop for Lease {
    fn drop(&mut self) {
        let ready = {
            let mut gate = gate();
            gate.give_back(self.0);
            gate.ready()
        };
        run(ready);
    }
}

/// Runs `job`, which takes `bytes`, on this loader thread, or leaves it to one
/// when the budget holds it. `job` gives the lease on with what it made
/// (`None`: a small load).
pub(crate) fn admit(bytes: u64, job: impl FnOnce(Option<LoadLease>) + Send + 'static) {
    if bytes < SMALL {
        return job(None);
    }
    let job = move |lease: Lease| job(Some(Box::new(lease)));
    let lease = {
        let mut gate = gate();
        if !gate.waiting.is_empty() || !gate.holds(bytes) {
            gate.waiting.push_back((bytes, Box::new(job)));
            WAITING.store(gate.waiting.len(), Ordering::Release);
            return;
        }
        gate.take(bytes)
    };
    job(lease)
}

/// The load that holds `lease` finished; its world takes it in next.
pub(crate) fn finished(lease: &Option<LoadLease>) {
    let Some(lease) = lease.as_ref().and_then(|lease| lease.downcast_ref::<Lease>()) else {
        return;
    };
    if let Some(held) = gate().held.get_mut(&lease.0) {
        held.finished = Some(Instant::now());
    }
}

/// Stops counting finished loads nobody took in, when others wait for them.
/// Costs an atomic load when none does.
pub(crate) fn pass_unclaimed() {
    if WAITING.load(Ordering::Acquire) == 0 {
        return;
    }
    let ready = {
        let mut gate = gate();
        let unclaimed: Vec<u64> = gate
            .held
            .iter()
            .filter(|(_, held)| held.finished.is_some_and(|at| at.elapsed() > UNCLAIMED))
            .map(|(id, _)| *id)
            .collect();
        if unclaimed.is_empty() {
            return;
        }
        for id in unclaimed {
            gate.give_back(id);
        }
        gate.ready()
    };
    run(ready);
}

/// The most bytes loads in flight may take together; `None`: from the machine's
/// memory (a sixteenth of it, from 256 MiB to 4 GiB).
pub fn set_load_budget(bytes: Option<u64>) {
    let limit =
        bytes.unwrap_or_else(|| default_budget(pulsar_scenedb::shared_slice::machine_memory()));
    let ready = {
        let mut gate = gate();
        if gate.limit != limit {
            gate.limit = limit;
            gate.largest = 0;
        }
        gate.ready()
    };
    run(ready);
}

/// What the loads in flight take now.
pub fn load_budget_use() -> LoadBudgetUse {
    let gate = gate();
    LoadBudgetUse {
        limit: gate.limit,
        in_flight: gate.in_flight,
        peak: gate.peak,
        largest: gate.largest,
        waiting: gate.waiting.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore = "asks the machine for its memory")]
    fn the_default_budget_follows_the_machine() {
        const GIB: u64 = 1 << 30;
        assert_eq!(default_budget(Some(64 * GIB)), 4 * GIB);
        assert_eq!(default_budget(Some(16 * GIB)), GIB);
        assert_eq!(default_budget(Some(256 * GIB)), 4 * GIB);
        assert_eq!(default_budget(Some(2 * GIB)), 256 << 20);
        assert_eq!(default_budget(None), GIB);
        if cfg!(any(windows, unix)) {
            let memory = pulsar_scenedb::shared_slice::machine_memory();
            assert!(memory.is_some_and(|bytes| bytes > GIB / 4), "{memory:?}");
        }
    }
}
