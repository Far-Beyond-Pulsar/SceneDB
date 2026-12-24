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

#[allow(unused_imports)]
pub use pulsar_scenedb::mut_guard::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::Any;
use std::ops::{Deref, DerefMut};

use crate::component::ComponentId;
use crate::entity::Entity;
























pub(crate) trait MutHooksMutGuardImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(sources: HookSources<'_>, entity: Entity, component_id: ComponentId, value: *const (), value_any: *const dyn Any) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_fire_on_drop(&self, value: *const (), mutated: bool);
    #[allow(dead_code, clippy::all)]
    fn imp_fire_now(&mut self, value: *const ());
}

impl MutHooksMutGuardImpl for MutHooks {
    /// Resolve every hook for a write to component `component_id` of
    /// `entity`, whose current value is at `value` (a pointer to the
    /// component's own type, used to capture old handle values; `value_any`
    /// is the same pointer as `dyn Any`, for subscribers).
     fn imp_new(
        sources: HookSources<'_>,
        entity: Entity,
        component_id: ComponentId,
        value: *const (),
        value_any: *const dyn Any,
    ) -> Self {
        let handle = crate::handle_ledger::collect_fn_for(component_id).map(|collect| {
            let mut captured = Vec::new();
            collect(value, &mut captured);
            HandleHook {
                counts: std::sync::Arc::clone(sources.handle_counts),
                captured,
                collect,
                holder: (entity, component_id),
            }
        });
        Self {
            #[cfg(feature = "gpu")]
            gpu: sources.gpu_mirror.and_then(|mirror| {
                crate::gpu::world_mirror::dispatch_for(component_id).map(|dispatch| GpuHook {
                    mirror: mirror.clone(),
                    row: entity.index(),
                    dispatch,
                })
            }),
            change: sources.change_tracker.map(|tracker| ChangeHook {
                tracker: tracker.clone(),
                entity,
                component_id,
            }),
            journal: sources.change_journals.get().map(|journals| JournalHook {
                journals: std::sync::Arc::clone(journals),
                entity,
                component_id,
            }),
            subscription: sources.subscribers.map(|(object, callbacks)| SubscriptionHook {
                object,
                callbacks,
                entity,
                component_id,
                value: ValuePtr(value_any),
            }),
            handle,
        }
    }

    /// Guard drop. Every hook runs only on a real write (`DerefMut`, or a
    /// successful `MutDyn::downcast_mut`): a borrow-only guard uploads
    /// nothing, records no change and notifies no one. A write re-uploads
    /// every `#[gpu]` field of the row, including `Once` fields (an explicit
    /// `get_mut` write is a deliberate change).
    fn imp_fire_on_drop(&self, value: *const (), mutated: bool) {
        if !mutated {
            return;
        }
        if let Some(hook) = &self.handle {
            hook.fire(value);
        }
        #[cfg(feature = "gpu")]
        if let Some(hook) = &self.gpu {
            for dispatch in hook.dispatch {
                dispatch(&hook.mirror, hook.row, value, true);
            }
        }
        if let Some(hook) = &self.change {
            hook.tracker
                .record_component_change(hook.entity, hook.component_id, 0, Vec::new());
        }
        if let Some(hook) = &self.journal {
            hook.fire();
        }
        if let Some(hook) = &self.subscription {
            hook.fire();
        }
    }

    /// `into_inner`: handing the unique reference out ends automatic
    /// observation, so every hook fires now, unconditionally, and is taken
    /// so the forgotten guard owns nothing.
    fn imp_fire_now(&mut self, value: *const ()) {
        #[cfg(feature = "gpu")]
        if let Some(hook) = self.gpu.take() {
            for dispatch in hook.dispatch {
                dispatch(&hook.mirror, hook.row, value, true);
            }
        }
        if let Some(hook) = self.handle.take() {
            hook.fire(value);
        }
        if let Some(hook) = self.change.take() {
            hook.tracker
                .record_component_change(hook.entity, hook.component_id, 0, Vec::new());
        }
        if let Some(hook) = self.journal.take() {
            hook.fire();
        }
        if let Some(hook) = self.subscription.take() {
            hook.fire();
        }
    }

}

pub(crate) const API_MUT_GUARD_MUTHOOKS: pulsar_scenedb::mut_guard::MutHooksMutGuardFns = pulsar_scenedb::mut_guard::MutHooksMutGuardFns {
    new: <MutHooks as MutHooksMutGuardImpl>::imp_new,
    fire_on_drop: <MutHooks as MutHooksMutGuardImpl>::imp_fire_on_drop,
    fire_now: <MutHooks as MutHooksMutGuardImpl>::imp_fire_now,
};


pub(crate) trait HandleHookMutGuardImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn fire(&self, current_value: *const ());
}

impl HandleHookMutGuardImpl for HandleHook {
    fn fire(&self, current_value: *const ()) {
        let mut counts = self.counts.lock().expect("World handle_counts: mutex poisoned");
        crate::handle_ledger::report_captured_swap(
            &mut counts,
            self.collect,
            &self.captured,
            current_value,
            self.holder,
        );
    }

}


pub(crate) trait SubscriptionHookMutGuardImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn fire(&self);
}

impl SubscriptionHookMutGuardImpl for SubscriptionHook {
    fn fire(&self) {
        // SAFETY: see `ValuePtr`; the guard firing this hook is alive.
        let value = unsafe { &*self.value.0 };
        crate::object_subscriptions::deliver(
            &self.callbacks,
            self.object,
            crate::object_subscriptions::ObjectChange {
                entity: self.entity,
                component: self.component_id,
                kind: crate::change_journal::ComponentChangeKind::Mutated,
                value: Some(value),
            },
        );
    }

}


pub(crate) trait JournalHookMutGuardImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn fire(&self);
}

impl JournalHookMutGuardImpl for JournalHook {
    fn fire(&self) {
        crate::change_journal::lock(&self.journals).record(
            self.entity,
            self.component_id,
            crate::change_journal::ComponentChangeKind::Mutated,
        );
    }

}










pub(crate) trait MutDynMutGuardImpl<'a>: Sized {
    #[allow(dead_code, clippy::all)]
    fn new(value: &'a mut dyn Any, hooks: MutHooks) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_into_inner(self) -> &'a mut dyn Any;
}

impl<'a> MutDynMutGuardImpl<'a> for MutDyn<'a> {
     fn new(value: &'a mut dyn Any, hooks: MutHooks) -> Self {
        Self { __guard_value: value, __guard_mutated: false, __guard_hooks: hooks }
    }

    /// Erased counterpart to [`Mut::into_inner`]; the same caveat applies.
     fn imp_into_inner(mut self) -> &'a mut dyn Any {
        let value: *mut dyn Any = self.__guard_value;
        self.__guard_hooks.imp_fire_now(value as *const ());
        // SAFETY: same argument as `Mut::into_inner`.
        std::mem::forget(self);
        unsafe { &mut *value }
    }

}

pub(crate) const API_MUT_GUARD_MUTDYN: pulsar_scenedb::mut_guard::MutDynMutGuardFns = pulsar_scenedb::mut_guard::MutDynMutGuardFns {
    into_inner: mutdyn_into_inner,
};








fn mutdyn_into_inner<'a>(this: MutDyn<'a>) -> &'a mut dyn Any {
    <MutDyn<'a> as MutDynMutGuardImpl<'a>>::imp_into_inner(this)
}
