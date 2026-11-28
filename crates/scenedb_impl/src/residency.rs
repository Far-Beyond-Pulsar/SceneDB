//! Budgeted residency for data that can be rebuilt (the RAM tier of an asset).
//!
//! A decoded image, a parsed mesh or a cooked chunk is *derived* from a source
//! that stays on disk. Holding every such payload for as long as a component
//! references it makes memory grow with the number of assets, not with what is
//! in use. [`Residency<T>`] holds the value in a process-wide, byte-budgeted,
//! least-recently-used cache instead:
//!
//! - [`Residency::get`] returns the value, rebuilding it from the source the
//!   owner supplied if it was dropped to make room. Concurrent callers share
//!   one rebuild (single flight): the first builds, the rest wait for it;
//! - [`Residency::prefetch`] starts that rebuild on the asset loader threads
//!   and returns a handle, so a caller that knows it will need the value soon
//!   can ask early and collect later, and several rebuilds run in parallel;
//! - the cache never drops a value a caller is using (they hold an `Arc`); it
//!   only drops *its own* reference, so a value in use outlives eviction and is
//!   counted against the budget again if it is touched;
//! - the budget ([`set_residency_budget`]) bounds what the cache itself keeps.
//!   One value larger than the whole budget is still kept while it is the
//!   most recently used, so a single huge asset never thrashes.
//!
//! Nothing here knows what `T` is. A kind decides how to rebuild its data and
//! how big it is (`size`); the world's asset layer and the tier engine decide
//! what to ask for.
//!
//! # Recency
//!
//! Recency is a monotonic counter. Entries are also indexed by it in an
//! ordered map, so the least recently used value is the first key: choosing a
//! victim, touching a value and inserting one are all `O(log n)`, whatever the
//! number of resident values.
//!
//! # Locking
//!
//! Three kinds of lock exist: the cache's, a value's slot (the `Arc<T>`), and a
//! value's flight (the rebuild in progress). The cache's is only ever taken
//! *before* a slot's, never while holding one; a flight's lock is never held
//! while taking the cache's or a slot's except for the brief
//! flight-then-slot check in `join`. Values are always dropped after every
//! lock is released, so neither a drop that re-enters the cache nor two
//! threads taking locks in opposite orders can deadlock.
//!
//! A prefetch queued on the loader threads can be *claimed* by a `get` that
//! reaches the value first, which then runs the rebuild itself. A loader
//! thread that calls `get` therefore never waits on a queue it is blocking.

#[allow(unused_imports)]
pub use pulsar_scenedb::residency::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Condvar, Mutex, Weak};









pub(crate) trait StateDefaultImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_default_default() -> Self;
}
impl StateDefaultImpl for State {
    fn imp_fwd_default_default() -> Self {
        Self {
            budget: DEFAULT_RESIDENCY_BUDGET,
            resident_bytes: 0,
            tick: 0,
            next_id: 1,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            evictions: 0,
            rebuilds: 0,
            prefetches: 0,
            joined: 0,
        }
    }
}

pub(crate) const API_RESIDENCY_STATE_DEFAULT: pulsar_scenedb::residency::StateDefaultFns = pulsar_scenedb::residency::StateDefaultFns {
    fwd_default_default: <State as StateDefaultImpl>::imp_fwd_default_default,
};

pub(crate) trait StateResidencyImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn next_tick(&mut self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_touch(&mut self, id: u64);
    #[allow(dead_code, clippy::all)]
    fn imp_insert_or_touch(&mut self, id: u64, bytes: usize, slot: Weak<dyn Slot>);
    #[allow(dead_code, clippy::all)]
    fn imp_remove(&mut self, id: u64) -> Option<Resident>;
    #[allow(dead_code, clippy::all)]
    fn imp_victim(&self, except: u64) -> Option<u64>;
}

impl StateResidencyImpl for State {
    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Mark `id` as just used. A value the cache no longer lists is left alone.
    fn imp_touch(&mut self, id: u64) {
        let tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&id) {
            self.order.remove(&entry.last_use);
            entry.last_use = tick;
            self.order.insert(tick, id);
        }
    }

    /// List `id` as resident, or refresh it if it already is.
    fn imp_insert_or_touch(&mut self, id: u64, bytes: usize, slot: Weak<dyn Slot>) {
        if self.entries.contains_key(&id) {
            self.imp_touch(id);
            return;
        }
        let tick = self.next_tick();
        self.entries.insert(id, Resident { last_use: tick, bytes, slot });
        self.order.insert(tick, id);
        self.resident_bytes += bytes;
    }

    /// Stop listing `id`, returning what the cache knew of it.
    fn imp_remove(&mut self, id: u64) -> Option<Resident> {
        let entry = self.entries.remove(&id)?;
        self.order.remove(&entry.last_use);
        self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    /// The least recently used value other than `except`.
    fn imp_victim(&self, except: u64) -> Option<u64> {
        // At most one key is skipped, so this reads one or two map entries.
        self.order.values().copied().find(|id| *id != except)
    }

}

pub(crate) const API_RESIDENCY_STATE: pulsar_scenedb::residency::StateResidencyFns = pulsar_scenedb::residency::StateResidencyFns {
    touch: <State as StateResidencyImpl>::imp_touch,
    insert_or_touch: <State as StateResidencyImpl>::imp_insert_or_touch,
    remove: <State as StateResidencyImpl>::imp_remove,
    victim: <State as StateResidencyImpl>::imp_victim,
};


fn cache() -> &'static Mutex<State> {
    &crate::assets::registries().residency
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    cache().lock().unwrap_or_else(|poison| poison.into_inner())
}



pub fn residency_stats() -> ResidencyStats {
    let state = lock();
    ResidencyStats {
        budget: state.budget,
        resident_bytes: state.resident_bytes,
        resident_values: state.entries.len(),
        evictions: state.evictions,
        rebuilds: state.rebuilds,
        prefetches: state.prefetches,
        joined: state.joined,
    }
}

pub fn residency_budget() -> usize {
    lock().budget
}

/// Set the budget. Takes effect at the next insertion or touch; lowering it
/// does not drop anything by itself.
pub fn set_residency_budget(bytes: usize) {
    lock().budget = bytes;
}




































pub(crate) const API_RESIDENCY_FREE: pulsar_scenedb::residency::ResidencyFreeFns = pulsar_scenedb::residency::ResidencyFreeFns {
    lock,
    residency_stats,
    residency_budget,
    set_residency_budget,
};
