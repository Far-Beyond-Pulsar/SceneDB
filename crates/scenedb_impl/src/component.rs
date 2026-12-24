#[allow(unused_imports)]
pub use pulsar_scenedb::component::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::{Any, TypeId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::runtime::runtime;



// ID 0 is reserved: columns are stored with id >= 1. Ids are allocated by
// the process's SceneDB runtime (`crate::runtime`), keyed by type name and
// layout, so every statically linked copy of this crate agrees on them.

thread_local! {
    /// Per-thread cache of the ids, filled on the first access to a type from
    /// the thread. Every typed read and write asks it, in a process with
    /// hundreds of component types.
    static CID_CACHE: RefCell<HashMap<TypeId, ComponentId, BuildHasherDefault<TypeIdHasher>>> =
        RefCell::default();
}

/// A [`TypeId`] is a hash already: its own bits are the key.
#[derive(Default)]
struct TypeIdHasher(u64);

impl Hasher for TypeIdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(byte);
        }
    }

    fn write_u64(&mut self, bits: u64) {
        self.0 = bits;
    }
}



/// The API's [`component_id`], for callers inside the implementation: no table crossing.
pub fn component_id<T: 'static>() -> ComponentId {
    component_id_of(
        TypeId::of::<T>(),
        std::any::type_name::<T>(),
        std::mem::size_of::<T>(),
        std::mem::align_of::<T>(),
    )
}

fn component_id_of(tid: TypeId, name: &'static str, size: usize, align: usize) -> ComponentId {
    // Fast path: thread-local, no synchronization.
    if let Some(cid) = CID_CACHE.with(|cache| cache.borrow().get(&tid).copied()) {
        return cid;
    }
    // Slow path: register with the process's runtime, then cache locally.
    let cid = (runtime().component_id)(tid, name, size, align);
    CID_CACHE.with(|cache| cache.borrow_mut().insert(tid, cid));
    cid
}

/// Resolve a [`TypeId`] to its [`ComponentId`].
///
/// # Panics
///
/// Panics if `type_id` has not been registered via [`component_id::<T>()`].
pub fn resolve_id(type_id: TypeId) -> ComponentId {
    try_resolve_id(type_id)
        .unwrap_or_else(|| panic!("TypeId {:?} is not registered as a component", type_id))
}

/// Resolve a [`TypeId`] to its [`ComponentId`], or `None` if no
/// `component_id::<T>()` call has registered it yet. The non-panicking
/// counterpart of [`resolve_id`].
pub fn try_resolve_id(type_id: TypeId) -> Option<ComponentId> {
    (runtime().resolve_type)(type_id)
}

// ─────────────────────────────────────────────────────────────────────────────
//  Erased component registration
// ─────────────────────────────────────────────────────────────────────────────







/// Whether `type_id` has been registered with [`register_component`].
pub fn is_registered_for_erased_insert(type_id: TypeId) -> bool {
    erased_info(type_id).is_some()
}

pub(crate) fn erased_info(type_id: TypeId) -> Option<ErasedComponentInfo> {
    (runtime().erased_info)(type_id)
}

/// Returns the total number of component types registered so far.
///
/// This is the number of distinct `T` for which `component_id::<T>()` has
/// been called across all threads.
pub fn component_count() -> u32 {
    (runtime().component_count)()
}

/// Returns the [`TypeId`] corresponding to a [`ComponentId`].
///
/// Used internally for downcast validation in column access.
///
/// # Panics
///
/// Panics if `id` has not been registered.
pub fn type_of(id: ComponentId) -> TypeId {
    (runtime().type_of)(id).unwrap_or_else(|| panic!("{id:?} is not a registered component"))
}

/// Returns the `std::any::type_name::<T>()` recorded for `id` when its type
/// was first registered via [`component_id::<T>()`]. Display only -- not
/// guaranteed stable across Rust versions or crate rebuilds; used by
/// telemetry/tooling to label a `ComponentId` without compile-time knowledge
/// of the concrete component type.
///
/// # Panics
///
/// Panics if `id` has not been registered.
pub fn type_name(id: ComponentId) -> &'static str {
    (runtime().type_name)(id).unwrap_or_else(|| panic!("{id:?} is not a registered component"))
}

//  Component trait




// Column storage









pub(crate) const API_COMPONENT_FREE: pulsar_scenedb::component::ComponentFreeFns = pulsar_scenedb::component::ComponentFreeFns {
    component_id_of,
    resolve_id,
    try_resolve_id,
    is_registered_for_erased_insert,
    component_count,
    type_of,
    type_name,
};
