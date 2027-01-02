//! Write guards for component access: [`Mut`] (typed, from
//! [`crate::World::get_mut`]) and [`MutDyn`] (type-erased, from
//! [`crate::World::get_dyn_mut`]).
//!
//! Both guards own the same [`MutHooks`]: the GPU-mirror dispatch, the
//! replication change record, change-journal entries, object-subscription
//! deliveries and handle-ledger accounting that a component write must
//! trigger. The hooks
//! are resolved once when the guard is created and fired when it drops (or
//! immediately, from `into_inner`), so erased and typed writes are observed
//! identically.

#![allow(unused_imports)]
use std::any::Any;
use std::ops::Deref;
use std::ops::DerefMut;
use crate::component::ComponentId;
use crate::entity::Entity;

/// A mutable borrow of component `T` on some entity, returned by
/// [`crate::World::get_mut`]. `Deref`/`DerefMut` to `T`, so every existing
/// call site (`*guard = value`, `guard.field += 1`, method calls) keeps
/// working unchanged; the only observable difference from a plain `&mut T`
/// is that dropping this guard, not the mutation itself, is when the write
/// reaches the GPU mirror, change tracker, change journals
/// and handle ledger (see [`MutHooks`]).
pub struct Mut<'a, T> {
    #[doc(hidden)] pub __guard_value: &'a mut T,
    /// Set by `DerefMut`: whether the caller actually wrote through the
    /// guard. Every hook (GPU mirror, change tracker, journal, subscriptions,
    /// handles) fires only when set; a borrow-only `get_mut` is not a
    /// mutation.
    #[doc(hidden)] pub __guard_mutated: bool,
    #[doc(hidden)] pub __guard_hooks: MutHooks,
}

/// Type-erased counterpart to [`Mut`], returned by
/// [`crate::World::get_dyn_mut`]: a mutable borrow of whichever component a
/// `ComponentId` names, as `dyn Any` of the component's own type. Mutable
/// access fires its write hooks on drop; read-only access through
/// [`Self::downcast_ref`] does not.
pub struct MutDyn<'a> {
    #[doc(hidden)] pub __guard_value: &'a mut dyn Any,
    #[doc(hidden)] pub __guard_mutated: bool,
    #[doc(hidden)] pub __guard_hooks: MutHooks,
}

/// Everything a component write must notify, resolved when a guard is
/// created. Each hook is `None` when its subsystem is absent (no mirror, no
/// tracker, no journals, no handle fields), so an
/// unobserved write costs a few `Option` checks.
#[doc(hidden)] pub struct MutHooks {
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub gpu: Option<GpuHook>,
    #[doc(hidden)] pub change: Option<ChangeHook>,
    #[doc(hidden)] pub journal: Option<JournalHook>,
    #[doc(hidden)] pub subscription: Option<SubscriptionHook>,
    /// Captures the OLD handle values at guard creation (afterwards they are
    /// unrecoverable) so a write can be reported as a release/acquire swap.
    #[doc(hidden)] pub handle: Option<HandleHook>,
}

/// The `World` fields hooks are built from, borrowed individually so a guard
/// can be built while the component column itself is mutably borrowed.
#[doc(hidden)] pub struct HookSources<'w> {
    #[cfg(feature = "gpu")]
    pub gpu_mirror: Option<&'w crate::gpu::GpuMirrorHandle>,
    pub change_tracker: Option<&'w crate::replication::SharedChangeTracker>,
    pub change_journals: &'w std::sync::OnceLock<crate::change_journal::ChangeJournalHandle>,
    pub handle_counts: &'w std::sync::Arc<std::sync::Mutex<crate::handle_ledger::HandleCounts>>,
    /// The object the written entity belongs to and its subscribers,
    /// resolved by the `World` (`None` when nobody watches it).
    pub subscribers: Option<(Entity, Vec<crate::object_subscriptions::ObjectCallback>)>,
}

#[cfg(feature = "gpu")]
#[doc(hidden)] pub struct GpuHook {
    #[doc(hidden)] pub mirror: crate::gpu::GpuMirrorHandle,
    #[doc(hidden)] pub row: u32,
    #[doc(hidden)] pub dispatch: &'static [crate::gpu::world_mirror::DispatchFn],
}

#[doc(hidden)] pub struct ChangeHook {
    #[doc(hidden)] pub tracker: crate::replication::SharedChangeTracker,
    #[doc(hidden)] pub entity: Entity,
    #[doc(hidden)] pub component_id: ComponentId,
}

#[doc(hidden)] pub struct SubscriptionHook {
    #[doc(hidden)] pub object: Entity,
    #[doc(hidden)] pub callbacks: Vec<crate::object_subscriptions::ObjectCallback>,
    #[doc(hidden)] pub entity: Entity,
    #[doc(hidden)] pub component_id: ComponentId,
    #[doc(hidden)] pub value: ValuePtr,
}

/// The guarded value, for subscribers. Points at the value the guard
/// borrows exclusively, so it stays valid, and unaliased by writers, for
/// the guard's whole life.
#[doc(hidden)] pub struct ValuePtr(#[doc(hidden)] pub *const dyn Any);

// SAFETY: a guard owns this pointer beside the `&mut` it was made from, so it changes threads only when that
// borrow may.
unsafe impl Send for ValuePtr {}

// SAFETY: the pointer is only read through while the guard is being dropped or consumed, which takes the
// guard itself.
unsafe impl Sync for ValuePtr {}

#[doc(hidden)] pub struct JournalHook {
    #[doc(hidden)] pub journals: crate::change_journal::ChangeJournalHandle,
    #[doc(hidden)] pub entity: Entity,
    #[doc(hidden)] pub component_id: ComponentId,
}

#[doc(hidden)] pub struct HandleHook {
    #[doc(hidden)] pub counts: std::sync::Arc<std::sync::Mutex<crate::handle_ledger::HandleCounts>>,
    /// Old values, field-declaration order (the collector's contract).
    #[doc(hidden)] pub captured: Vec<crate::handle_ledger::HandleId>,
    #[doc(hidden)] pub collect: crate::handle_ledger::CollectHandlesFn,
    #[doc(hidden)] pub holder: crate::handle_ledger::Holder,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct MutHooksMutGuardFns via (crate::boundary::api().mut_guard_muthooks);
    impl MutHooks {
        /// Resolve every hook for a write to component `component_id` of
        /// `entity`, whose current value is at `value` (a pointer to the
        /// component's own type, used to capture old handle values; `value_any`
        /// is the same pointer as `dyn Any`, for subscribers).
        #[doc(hidden)]
        pub fn new(sources: HookSources<'_>, entity: Entity, component_id: ComponentId, value: *const (), value_any: *const dyn Any) -> MutHooks;
        /// Guard drop. Every hook runs only on a real write (`DerefMut`, or a
        /// successful `MutDyn::downcast_mut`): a borrow-only guard uploads
        /// nothing, records no change and notifies no one. A write re-uploads
        /// every `#[gpu]` field of the row, including `Once` fields (an explicit
        /// `get_mut` write is a deliberate change).
        #[doc(hidden)]
        pub fn fire_on_drop(&self, value: *const (), mutated: bool);
        /// `into_inner`: handing the unique reference out ends automatic
        /// observation, so every hook fires now, unconditionally, and is taken
        /// so the forgotten guard owns nothing.
        #[doc(hidden)]
        pub fn fire_now(&mut self, value: *const ());
    }
}

impl<'a, T> Mut<'a, T> {
    #[doc(hidden)] pub fn new(value: &'a mut T, hooks: MutHooks) -> Self {
        Self { __guard_value: value, __guard_mutated: false, __guard_hooks: hooks }
    }

    /// Escape hatch back to a bare `&'a mut T`, for callers that must hand
    /// the reference across an API boundary with no room for the guard.
    /// Fires every hook immediately for the value as it is now; **further
    /// mutation through the returned reference is not observed**.
    pub fn into_inner(mut self) -> &'a mut T {
        self.__guard_hooks.fire_now(self.__guard_value as *const T as *const ());
        let ptr: *mut T = self.__guard_value as *mut T;
        std::mem::forget(self);
        // SAFETY: `ptr` is `self.__guard_value`, a `&'a mut T` this guard uniquely
        // owned. `fire_now` took every hook, and `mem::forget` means the
        // guard's `Drop` never runs, so handing the same unique borrow back
        // under its original lifetime aliases nothing.
        unsafe { &mut *ptr }
    }
}

impl<'a, T> Deref for Mut<'a, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        self.__guard_value
    }
}

impl<'a, T> DerefMut for Mut<'a, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        self.__guard_mutated = true;
        self.__guard_value
    }
}

impl<'a, T> Drop for Mut<'a, T> {
    fn drop(&mut self) {
        self.__guard_hooks
            .fire_on_drop(self.__guard_value as *const T as *const (), self.__guard_mutated);
    }
}

impl<'a> MutDyn<'a> {
    /// Read-only typed view of the guarded component, if it is a `T`.
    /// Unlike [`Self::downcast_mut`], this does not mark the guard as mutated.
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.__guard_value.downcast_ref::<T>()
    }

    /// Typed mutable view of the guarded component, if it is a `T`. The guard
    /// is marked as mutated when the downcast succeeds, and its write hooks
    /// run on drop. Use [`Self::downcast_ref`] for reads.
    pub fn downcast_mut<T: Any>(&mut self) -> Option<&mut T> {
        if !self.__guard_value.is::<T>() {
            return None;
        }
        self.__guard_mutated = true;
        self.__guard_value.downcast_mut::<T>()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct MutDynMutGuardFns via (crate::boundary::api().mut_guard_mutdyn);
    impl<'a> MutDyn<'a> {
        /// Erased counterpart to [`Mut::into_inner`]; the same caveat applies.
        pub fn into_inner(self) -> &'a mut dyn Any;
    }
}

impl<'a> Deref for MutDyn<'a> {
    type Target = dyn Any;
    #[inline]
    fn deref(&self) -> &dyn Any {
        self.__guard_value
    }
}

impl<'a> DerefMut for MutDyn<'a> {
    #[inline]
    fn deref_mut(&mut self) -> &mut dyn Any {
        self.__guard_mutated = true;
        self.__guard_value
    }
}

impl<'a> Drop for MutDyn<'a> {
    fn drop(&mut self) {
        if self.__guard_mutated {
            let value: *const dyn Any = self.__guard_value;
            self.__guard_hooks.fire_on_drop(value as *const (), true);
        }
    }
}
