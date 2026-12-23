//! External subsystem registration, hooked into SceneDB's real phase
//! machine (`phase`, continued by `gpu::phase`) instead of an invented one.
//!
//! This module intentionally does NOT introduce a parallel reflection
//! layer. Dynamic (script/event) dispatch is meant to reuse
//! `pulsar_reflection`'s existing link-time method registry
//! (`MethodMetadata`/`MethodCaller`/`inventory`, see
//! `pulsar_reflection::registry::ComponentMethodRegistration`) — see the
//! module-level doc for why that needs one small upstream change
//! (`MethodCaller`'s receiver generalized from `&mut dyn EngineClass` to
//! `&mut dyn Any`) before a `SubsystemMethodRegistration` can plug into it
//! verbatim. That change is out of scope here; this module ships the half
//! that only needs SceneDB's own crate: the phase-gated hook trait and the
//! typed registry.
//!
//! ## Corrections versus the speculative "SceneDB Subsystem Registry" plan
//!
//! - There is no unified `SceneDB` type to hang `subsystem_mut::<T>(witness)`
//!   off of. CPU state is [`crate::World`]; GPU residency is
//!   [`crate::gpu::SceneGpuStore`] (+ `CellSlot`). A subsystem that needs
//!   both takes both, explicitly.
//! - `SimulateWitness` is **sealed** (`phase::private::Sealed`): only
//!   `SimulateA`/`SimulateB` implement it, and no downstream crate — this
//!   one included — can add a third. That's fine for *taking* `&SimulateA`/
//!   `&SimulateB` params (sealing blocks new impls, not consumption), but it
//!   is fatal to a `dyn Subsystem` with a **generic** `simulate<W:
//!   SimulateWitness>(&mut self, ...)` method: a trait with a non-`Sized`-
//!   exempt generic method cannot be called through a trait object at all,
//!   which breaks the entire point of a registry that dispatches to boxed
//!   subsystems uniformly. This module uses two concrete, object-safe hooks
//!   (`simulate_a`/`simulate_b`) instead — which also matches the crate's
//!   own documented A=gameplay / B=physics-writeback split.
//! - There is no single boundary witness spanning retire → compact → sync;
//!   each stage consumes the previous witness and produces the next
//!   (`BoundaryPhase::retire` → [`RetiredPhase`] → `compact` →
//!   `CompactedPhase` → `sync`). [`RetiredPhase`] is the one pause point
//!   already exposed publicly (for exactly this reason — see its doc), so
//!   the `boundary` hook is gated on that, not on a fictional `RetiredPhase`
//!   that means "the whole boundary".

#[allow(unused_imports)]
pub use pulsar_scenedb::subsystem::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::any::{Any, TypeId};
use std::collections::HashMap;

#[cfg(feature = "gpu")]
use crate::gpu::{HarvestPhase, RetiredPhase, SceneGpuStore};
use crate::phase::{SimulateA, SimulateB};
use crate::World;





pub(crate) trait SubsystemRegistrySubsystemImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_get_by_name_mut(&mut self, name: &str) -> Option<&mut dyn Subsystem>;
    #[allow(dead_code, clippy::all)]
    fn imp_dispatch(&mut self, subsystem_name: &str, method_name: &str, args: pulsar_reflection::DynMethodArgs) -> Result<pulsar_reflection::DynMethodReturnValue, SubsystemDispatchError>;
    #[allow(dead_code, clippy::all)]
    fn imp_simulate_a(&mut self, world: &mut World, witness: &SimulateA);
    #[allow(dead_code, clippy::all)]
    fn imp_simulate_b(&mut self, world: &mut World, witness: &SimulateB);
    #[cfg(feature = "gpu")]
    #[allow(dead_code, clippy::all)]
    fn imp_harvest(&mut self, store: &SceneGpuStore, phase: &HarvestPhase);
    #[cfg(feature = "gpu")]
    #[allow(dead_code, clippy::all)]
    fn imp_boundary(&mut self, phase: &RetiredPhase);
}

impl SubsystemRegistrySubsystemImpl for SubsystemRegistry {
     fn imp_new() -> Self {
        Self::default()
    }

    /// Dynamic path (scripts/events): borrow by registered name.
     fn imp_get_by_name_mut(&mut self, name: &str) -> Option<&mut dyn Subsystem> {
        let type_id = *self.name_to_type.get(name)?;
        self.instances.get_mut(&type_id).map(|b| b.as_mut())
    }

    /// Dynamic path (scripts/events): look up `subsystem_name` and invoke
    /// `method_name` on it by string, routed through Pulsar's central
    /// reflection database (`pulsar_reflection::DYN_METHOD_REGISTRY`).
    ///
    /// This is genuinely Pulsar's reflection DB, not a parallel one: the
    /// method table itself lives in `pulsar_reflection` (populated at link
    /// time via `inventory::submit!`, same mechanism `EngineClassRegistry`
    /// uses for components), keyed by the subsystem's registered name —
    /// SceneDB's only job here is producing the `&mut dyn Any` receiver.
     fn imp_dispatch(
        &mut self,
        subsystem_name: &str,
        method_name: &str,
        args: pulsar_reflection::DynMethodArgs,
    ) -> Result<pulsar_reflection::DynMethodReturnValue, SubsystemDispatchError> {
        let subsystem = self
            .imp_get_by_name_mut(subsystem_name)
            .ok_or_else(|| SubsystemDispatchError::UnknownSubsystem(subsystem_name.to_string()))?;
        pulsar_reflection::DYN_METHOD_REGISTRY
            .invoke(subsystem_name, method_name, subsystem.as_any_mut(), args)
            .map_err(SubsystemDispatchError::Reflection)
    }

    /// Runs every registered subsystem's `simulate_a` hook, in registration
    /// order is NOT guaranteed (`HashMap` iteration) — subsystems that need
    /// ordering against each other should say so explicitly; SceneDB's own
    /// `Schedule` (see `schedule.rs`) documents the same non-goal for its
    /// closure-based systems.
     fn imp_simulate_a(&mut self, world: &mut World, witness: &SimulateA) {
        for subsystem in self.instances.values_mut() {
            subsystem.simulate_a(world, witness);
        }
    }

     fn imp_simulate_b(&mut self, world: &mut World, witness: &SimulateB) {
        for subsystem in self.instances.values_mut() {
            subsystem.simulate_b(world, witness);
        }
    }

    #[cfg(feature = "gpu")]
     fn imp_harvest(&mut self, store: &SceneGpuStore, phase: &HarvestPhase) {
        for subsystem in self.instances.values_mut() {
            subsystem.harvest(store, phase);
        }
    }

    #[cfg(feature = "gpu")]
     fn imp_boundary(&mut self, phase: &RetiredPhase) {
        for subsystem in self.instances.values_mut() {
            subsystem.boundary(phase);
        }
    }

}

pub(crate) const API_SUBSYSTEM_SUBSYSTEMREGISTRY: pulsar_scenedb::subsystem::SubsystemRegistrySubsystemFns = pulsar_scenedb::subsystem::SubsystemRegistrySubsystemFns {
    new: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_new,
    get_by_name_mut: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_get_by_name_mut,
    dispatch: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_dispatch,
    simulate_a: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_simulate_a,
    simulate_b: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_simulate_b,
    #[cfg(feature = "gpu")]
    harvest: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_harvest,
    #[cfg(feature = "gpu")]
    boundary: <SubsystemRegistry as SubsystemRegistrySubsystemImpl>::imp_boundary,
};




pub(crate) trait SubsystemDispatchErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl SubsystemDispatchErrorDisplayImpl for SubsystemDispatchError {
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSubsystem(name) => write!(f, "no subsystem registered as '{name}'"),
            Self::Reflection(err) => write!(f, "{err}"),
        }
    }
}

pub(crate) const API_SUBSYSTEM_SUBSYSTEMDISPATCHERROR_DISPLAY: pulsar_scenedb::subsystem::SubsystemDispatchErrorDisplayFns = pulsar_scenedb::subsystem::SubsystemDispatchErrorDisplayFns {
    fwd_display_fmt: <SubsystemDispatchError as SubsystemDispatchErrorDisplayImpl>::imp_fwd_display_fmt,
};



#[cfg(test)]
mod tests {
    use super::*;
    use crate::phase::FrameDriver;

    struct Counter {
        simulate_a_calls: u32,
        boundary_calls: u32,
    }

    impl Subsystem for Counter {
        fn name(&self) -> &'static str {
            "counter"
        }

        fn simulate_a(&mut self, _world: &mut World, _witness: &SimulateA) {
            self.simulate_a_calls += 1;
        }

        #[cfg(feature = "gpu")]
        fn boundary(&mut self, _phase: &RetiredPhase) {
            self.boundary_calls += 1;
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    #[test]
    fn static_and_dynamic_paths_reach_the_same_instance() {
        let mut registry = SubsystemRegistry::new();
        registry.register(Counter {
            simulate_a_calls: 0,
            boundary_calls: 0,
        });

        let mut world = World::new();
        let mut driver = FrameDriver::new();
        let sim_a = driver.begin();
        registry.simulate_a(&mut world, &sim_a);

        assert_eq!(registry.get::<Counter>().unwrap().simulate_a_calls, 1);
        assert!(registry.get_by_name_mut("counter").is_some());
        assert!(registry.get_by_name_mut("missing").is_none());
    }

    // Real end-to-end dispatch through `pulsar_reflection::DYN_METHOD_REGISTRY`
    // (link-time `inventory::submit!`, the same mechanism `#[subsystem_method]`
    // will generate — see `pulsar_scenedb_derive`).
    struct Adder {
        total: i64,
    }

    impl Subsystem for Adder {
        fn name(&self) -> &'static str {
            "adder"
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    fn adder_methods() -> Vec<pulsar_reflection::DynMethodMetadata> {
        vec![pulsar_reflection::DynMethodMetadata {
            name: "add",
            display_name: "Add".to_string(),
            category: None,
            params: Vec::new(),
            return_type: None,
            flags: pulsar_reflection::MethodFlags::NONE,
            caller: Box::new(|target: &mut dyn Any, args: pulsar_reflection::DynMethodArgs| {
                let adder = target.downcast_mut::<Adder>().expect("downcast");
                let delta = *args[0].downcast_ref::<i64>().expect("i64 arg");
                adder.total += delta;
                None
            }),
        }]
    }

    pulsar_reflection::inventory::submit! {
        pulsar_reflection::DynMethodRegistration {
            receiver_name: "adder",
            methods: adder_methods,
        }
    }

    #[test]
    fn dispatch_reaches_the_real_subsystem_instance_by_name() {
        let mut registry = SubsystemRegistry::new();
        registry.register(Adder { total: 0 });

        registry
            .dispatch("adder", "add", vec![Box::new(5i64)])
            .expect("dispatch succeeds");
        registry
            .dispatch("adder", "add", vec![Box::new(3i64)])
            .expect("dispatch succeeds");

        assert_eq!(registry.get::<Adder>().unwrap().total, 8);

        assert!(matches!(
            registry.dispatch("missing", "add", vec![]),
            Err(SubsystemDispatchError::UnknownSubsystem(_))
        ));
        assert!(matches!(
            registry.dispatch("adder", "missing_method", vec![]),
            Err(SubsystemDispatchError::Reflection(_))
        ));
    }
}
