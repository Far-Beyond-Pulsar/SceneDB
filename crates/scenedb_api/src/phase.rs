//! The simulate half of the frame-phase machine: the driver that opens a
//! frame and the two sub-phases gameplay and physics write in. It needs no
//! GPU, so a [`crate::SceneDb`] without a mirror (a dedicated server) steps its
//! subsystems through it. With the `gpu` feature, [`crate::gpu::phase`]
//! continues the chain into harvest and boundary; its module doc says what the
//! witness types close and what they do not.

/// Owns one frame's progression through the phase machine. `begin` is the
/// only entry point into a fresh Simulate phase; everything downstream is a
/// chain of consuming transitions on the witness values themselves.
pub struct FrameDriver(#[doc(hidden)] pub ());

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct FrameDriverPhaseFns via (crate::boundary::api().phase_framedriver);
    impl FrameDriver {
        pub fn new() -> FrameDriver;
        /// Open a new frame: gameplay mutation is now permitted.
        pub fn begin(&mut self) -> SimulateA;
    }
}

impl Default for FrameDriver {
    fn default() -> Self {
        Self::new()
    }
}

/// Gameplay simulate sub-phase (C3 A). Mutation-permitting.
pub struct SimulateA(#[doc(hidden)] pub ());

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SimulateAPhaseFns via (crate::boundary::api().phase_simulatea);
    impl SimulateA {
        /// Gameplay simulation is done for this frame; hand off to physics
        /// writeback.
        pub fn end(self) -> SimulateB;
    }
}

/// Physics-writeback simulate sub-phase (C3 B). Mutation-permitting.
pub struct SimulateB(#[doc(hidden)] pub ());

/// Sealed: mutation APIs (`write_transform`, `free_deferred`) accept either
/// simulate sub-phase (C3 A = gameplay, B = physics writeback — the
/// distinction gains teeth when physics lands, M4) and nothing else. Sealed
/// so downstream crates cannot manufacture a witness for a phase that was
/// never granted mutation permission.
pub trait SimulateWitness: private::Sealed {
    /// Run a simulate phase with change tracking, gated on holding this
    /// witness. Returns the [`crate::replication::Delta`] captured at the
    /// Simulate→Harvest boundary via
    /// [`crate::replication::ChangeTracker::drain_with_world`].
    ///
    /// The phase-machine counterpart to
    /// [`crate::replication::CpuSimulateWitness::run_tracked`] — same
    /// contract, gated on `SimulateA`/`SimulateB`. Sealed like the rest of
    /// this trait: only this crate's two simulate sub-phases can call it, so
    /// replication draining is tied to the same compile-time-ordered mutation
    /// window as `write_transform`/`free_deferred`.
    fn run_tracked<F>(
        &self,
        world: &mut crate::World,
        tracker: &mut crate::replication::ChangeTracker,
        systems: F,
    ) -> crate::replication::Delta
    where
        F: FnOnce(&mut crate::World, &mut crate::replication::ChangeTracker),
    {
        systems(world, tracker);
        let delta = tracker.drain_with_world(world);
        tracker.end_frame();
        delta
    }
}

impl SimulateWitness for SimulateA {}

impl SimulateWitness for SimulateB {}

mod private {
    pub trait Sealed {}
    impl Sealed for super::SimulateA {}
    impl Sealed for super::SimulateB {}
}
