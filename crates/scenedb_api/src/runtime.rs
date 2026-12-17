//! Process-wide state shared by every statically linked copy of this crate
//! (Pulsar-Native#1083).
//!
//! The editor links this crate statically, and so does every plugin library
//! it loads, so each `static` here exists once per binary. A plugin's copy
//! would allocate its own component ids, count its own journals and look up
//! GPU dispatch in tables the editor never reads. Instead, one copy (the
//! editor's) owns that state, and every other copy is [`attach`]ed to the
//! owner's [`Runtime`] when its library loads: from then on it reaches the
//! owner's state through the owner's own functions, which run with the
//! owner's statics and allocator. Attaching also hands the owner the
//! registrations this copy's `inventory` collected, so the owner's dispatch
//! tables cover the plugin's component types.
//!
//! This is the model WGPUI uses for gpui (`shared_runtime`). Every copy is
//! built by the same compiler from the same sources, which [`Runtime::abi`]
//! checks; types still cross between copies only where their layouts agree.
//! `TypeId`s do not agree between copies built by different cargo
//! invocations, so component identity is keyed by type name and layout, and
//! each copy maps its own `TypeId`s onto the shared ids.

#![allow(unused_imports)]
use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::AtomicPtr;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use crate::component::ComponentId;
use crate::component::ErasedComponentInfo;
use crate::handle_ledger::CollectHandlesFn;
use crate::handle_ledger::HandleLedgerRegistration;

/// Version of [`Runtime`]'s ABI. Bump it on any change to `Runtime`'s fields
/// or to a type passed through them.
pub const ABI_VERSION: u64 = 12;

/// The process-wide state of this crate, as the functions of the copy that
/// owns it. See the module doc.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Runtime {
    /// [`ABI_VERSION`] and the layout fingerprint of the copy that built
    /// this runtime; [`attach`] refuses a runtime whose `abi` differs.
    pub abi: u64,
    #[doc(hidden)] pub component_id: fn(TypeId, &'static str, usize, usize) -> ComponentId,
    #[doc(hidden)] pub resolve_type: fn(TypeId) -> Option<ComponentId>,
    #[doc(hidden)] pub type_of: fn(ComponentId) -> Option<TypeId>,
    #[doc(hidden)] pub type_name: fn(ComponentId) -> Option<&'static str>,
    #[doc(hidden)] pub component_count: fn() -> u32,
    #[doc(hidden)] pub register_erased: fn(TypeId, ErasedComponentInfo),
    #[doc(hidden)] pub erased_info: fn(TypeId) -> Option<ErasedComponentInfo>,
    #[doc(hidden)] pub next_journals_id: fn() -> u64,
    #[doc(hidden)] pub next_subscription_id: fn() -> u64,
    /// Run a closure on the caller and on parked workers (`World::par_for_each`); `false` if the pool is busy.
    #[doc(hidden)] pub par_run: fn(usize, &(dyn Fn(usize) + Sync)) -> bool,
    #[doc(hidden)] pub collect_handles: fn(ComponentId) -> Option<CollectHandlesFn>,
    #[cfg(feature = "reflection")]
    #[doc(hidden)] pub component_methods:
        fn(TypeId) -> &'static [crate::component_methods::ComponentMethod],
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub gpu: crate::gpu::world_mirror::GpuDispatchRuntime,
    #[doc(hidden)] pub add_registrations: fn(&Registrations),
    /// Declared asset sources, loaders and bindings (SceneDB#84).
    #[doc(hidden)] pub asset_registries: fn() -> &'static crate::assets::AssetRegistries,
}

/// The registrations one copy's `inventory` collected, handed to the owner
/// by [`attach`].
pub struct Registrations {
    #[doc(hidden)] pub handle_ledger: Vec<&'static HandleLedgerRegistration>,
    #[cfg(feature = "reflection")]
    #[doc(hidden)] pub world_methods: Vec<&'static crate::component_methods::WorldMethodRegistration>,
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub gpu: crate::gpu::world_mirror::GpuRegistrations,
}

/// Why [`attach`] (this crate's, or another world crate's runtime attach
/// built on the same rules) refused a runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachError {
    /// The pointer was null.
    Null,
    /// The runtime was built by a copy of another ABI: another version of
    /// the crate, other features, or another compiler.
    Abi { expected: u64, found: u64 },
    /// This copy already used state of its own (here, allocated component
    /// ids), which the owner's would contradict.
    AlreadyInUse,
    /// This copy is already attached to another runtime.
    AlreadyAttached,
}

impl fmt::Display for AttachError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct AttachErrorDisplayFns via (crate::boundary::api().runtime_attacherror_display);
    impl AttachError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

impl std::error::Error for AttachError {}

/// A list of `'static` registrations: one copy's `inventory` collection,
/// extended by attached copies' (see the module doc). For the world crates
/// above SceneDB, whose runtimes keep their registries this way. Readers
/// load one pointer; extending replaces the list and leaks the old one
/// (once per plugin load, so bounded).
pub struct AppendList<T: 'static> {
    #[doc(hidden)] pub list: AtomicPtr<Vec<&'static T>>,
    #[doc(hidden)] pub write: Mutex<()>,
    #[doc(hidden)] pub build: fn() -> Vec<&'static T>,
}

impl<T: 'static> AppendList<T> {
    /// A list that starts as `build()` (typically `inventory::iter` of this
    /// copy) on first use.
    pub const fn new(build: fn() -> Vec<&'static T>) -> Self {
        Self {
            list: AtomicPtr::new(std::ptr::null_mut()),
            write: Mutex::new(()),
            build,
        }
    }

    #[doc(hidden)] pub fn get_locked(&'static self) -> &'static [&'static T] {
        let list = self.list.load(Ordering::Acquire);
        if !list.is_null() {
            // SAFETY: lists are leaked, never freed.
            return unsafe { &*list };
        }
        let built = Box::leak(Box::new((self.build)()));
        self.list.store(built, Ordering::Release);
        built
    }

    /// Every registration, in link order, then in the order copies attached.
    pub fn get(&'static self) -> &'static [&'static T] {
        let list = self.list.load(Ordering::Acquire);
        if !list.is_null() {
            // SAFETY: lists are leaked, never freed.
            return unsafe { &*list };
        }
        let _write = self.write.lock().unwrap_or_else(|e| e.into_inner());
        self.get_locked()
    }

    /// The entries of `live` this list lacks, one per key (`key`) it does not
    /// hold: a copy of a registration it has is not a second one. Nothing for
    /// a list not built yet.
    #[doc(hidden)] pub fn gained<K: Eq + std::hash::Hash>(
        &'static self,
        live: impl Iterator<Item = &'static T>,
        key: impl Fn(&T) -> K,
    ) -> Vec<&'static T> {
        let built = {
            // Waits for a build under way.
            let _write = self.write.lock().unwrap_or_else(|e| e.into_inner());
            !self.list.load(Ordering::Acquire).is_null()
        };
        if !built {
            return Vec::new();
        }
        let known = self.get();
        let held: std::collections::HashSet<*const T> =
            known.iter().map(|r| std::ptr::from_ref(*r)).collect();
        let mut keys: Option<std::collections::HashSet<K>> = None;
        live.filter(|r| !held.contains(&std::ptr::from_ref(*r)))
            .filter(|r| {
                keys.get_or_insert_with(|| known.iter().map(|r| key(r)).collect())
                    .insert(key(r))
            })
            .collect()
    }

    /// Append `entries` after the existing ones.
    pub fn extend(&'static self, entries: &[&'static T]) {
        let _write = self.write.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = self.get_locked().to_vec();
        next.extend_from_slice(entries);
        self.list
            .store(Box::leak(Box::new(next)), Ordering::Release);
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RuntimeUnsafeFns via (crate::boundary::api().runtime_unsafe);
    unsafe free {
        /// Attach this copy to `owner`, the runtime of the copy that owns the
        /// process's SceneDB state (see [`shared`]), and hand it the registrations
        /// this copy collected. Call it before this copy does anything else.
        /// Attaching a copy to its own runtime, or again to the same one, does
        /// nothing.
        ///
        /// # Safety
        ///
        /// `owner` is null or points to a [`Runtime`] that lives for the rest of
        /// the process, and whose functions stay loaded that long.
        pub unsafe fn attach(owner: *const Runtime) -> Result<(), AttachError>;
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RuntimeFreeFns via (crate::boundary::api().runtime_free);
    free {
        /// The runtime this copy uses: the one it is attached to, or its own.
        #[doc(hidden)]
        pub fn runtime() -> &'static Runtime;
        /// The runtime to hand a plugin library's copy of this crate: the one this
        /// copy uses.
        pub fn shared() -> &'static Runtime;
        /// Take what libraries that link this copy (a shared library, so [`attach`] has
        /// nothing to hand over) added to the `inventory` lists when the OS loaded
        /// them: everything reflection keeps (`pulsar_reflection::runtime::refresh`)
        /// and the component method table. The host calls it after it loads a
        /// library; with nothing new it changes nothing.
        ///
        /// The GPU dispatch, clear and release tables and the handle ledger are not
        /// refreshed: one that was built before a library loaded does not have the
        /// library's entries. Their registrations name only a component, which may
        /// have several, so a library's copy of one the host has cannot be told from
        /// another one, and taking copies would run a component's dispatch once for
        /// each.
        pub fn refresh();
    }
}
