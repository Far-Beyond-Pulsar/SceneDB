//! Device-shared var-len pools: one copy of content-addressed geometry for
//! every [`super::SceneGpuStore`] on one `wgpu::Device`.
//!
//! A column declared `#[gpu(content_id = "...", shared)]` asks its store for
//! the device's pool of that key and element type instead of a pool of its
//! own ([`super::SceneGpuStore::register_shared_interned_var_len_gpu_pool`]).
//!
//! - **What is shared** ([`SharedPool`]): the buffer, its free list, and one
//!   range per distinct content, counted by the stores holding it.
//! - **What stays per store**: which rows name which content (the store's own
//!   [`super::InternedVarLenPool`], with its own reference counts and audit),
//!   and private allocations (rows with no content id, plain `Vec<T>` columns
//!   on the same key). A store that drops returns all of them.
//! - **Identity**: content id, plus a hash and the length of the bytes. Two
//!   stores that name one id with different bytes (one loaded an asset before
//!   it changed, the other after) get a range each. Within one store the
//!   first writer still wins, as in an unshared pool.
//! - **Growth** replaces the buffer and keeps every offset. The new buffer and
//!   epoch are published to one [`BufferTarget`] that every store's registry
//!   reads, so each of them rebinds at its next resolve and none keeps the
//!   old buffer alive.
//! - **Locks** are held only inside one write, release or resolve.
//! - **Device loss**: a new device finds no pool and builds its own; the old
//!   one goes with the last store that holds it.
//!
//! Shared pools take no part in tiering: a tier engine belongs to one store.
//! The table lives in the process's [`crate::assets::AssetRegistries`] and
//! holds pools weakly.

use crate::gpu::buffer_registry::{BufferKey, BufferTarget};
use crate::gpu::var_len_pool::Inner;
use crate::gpu::VarLenHandle;
use crate::handle_ledger::HandleId;
use crate::page::Pod;
use std::any::{Any, TypeId};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, PoisonError, RwLock, Weak};

/// One content's shared range and how many stores hold it.
#[doc(hidden)]
pub struct SharedRange {
    pub range: VarLenHandle,
    pub holders: u64,
    /// Where the bytes last read for it lie (address, length): a store handed
    /// the same slice under the same id needs no hash of it. Zero once a
    /// holder let go: the slice may have been its.
    pub source: (usize, usize),
}

/// Content id, hash of the bytes, element count.
#[doc(hidden)]
pub type SharedContent = (HandleId, u64, u32);

/// What the views of one device-shared pool have in common.
#[doc(hidden)]
pub struct SharedPool<T: Pod> {
    pub device: Arc<wgpu::Device>,
    pub inner: Arc<RwLock<Inner<T>>>,
    pub target: Arc<RwLock<BufferTarget>>,
    pub interns: Mutex<BTreeMap<SharedContent, SharedRange>>,
}

impl<T: Pod> SharedPool<T> {
    /// The hash of the slice at `source`, when a store already read it for
    /// `id`. Hashing it again reads the whole mesh, from the disk where the
    /// slice is mapped ([`crate::SharedSlice`]), on the thread that draws.
    #[doc(hidden)]
    pub fn known_fingerprint(&self, id: HandleId, source: (usize, usize)) -> Option<u64> {
        let interns = self.interns.lock().unwrap_or_else(PoisonError::into_inner);
        known_fingerprint(&interns, id, source)
    }
}

/// [`SharedPool::known_fingerprint`] over the pool's table.
#[doc(hidden)]
pub fn known_fingerprint(
    interns: &BTreeMap<SharedContent, SharedRange>,
    id: HandleId,
    source: (usize, usize),
) -> Option<u64> {
    interns
        .range((id, 0, 0)..=(id, u64::MAX, u32::MAX))
        .find(|(_, range)| range.source == source)
        .map(|((_, fingerprint, _), _)| *fingerprint)
}

type AnyPool = Weak<dyn Any + Send + Sync>;

/// Every live shared pool, by key and element type (one per device).
#[doc(hidden)]
#[derive(Default)]
pub struct Table {
    pools: HashMap<(BufferKey, TypeId), Vec<AnyPool>>,
}

/// The pool of `key` on `device`, made by `create` if no store holds one.
pub(crate) fn adopt_or_create<T: Pod + Send + Sync + 'static>(
    device: &wgpu::Device,
    key: BufferKey,
    create: impl FnOnce() -> SharedPool<T>,
) -> Arc<SharedPool<T>> {
    let registries = (crate::runtime::runtime().asset_registries)();
    let mut table = registries
        .shared_pools
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let pools = table.pools.entry((key, TypeId::of::<T>())).or_default();
    pools.retain(|pool| pool.strong_count() > 0);
    let existing = pools
        .iter()
        .filter_map(Weak::upgrade)
        .filter_map(|pool| pool.downcast::<SharedPool<T>>().ok())
        .find(|pool| *pool.device == *device);
    if let Some(pool) = existing {
        return pool;
    }
    let pool = Arc::new(create());
    let any: Arc<dyn Any + Send + Sync> = pool.clone();
    pools.push(Arc::downgrade(&any));
    pool
}
