//! The simulate half of the frame-phase machine: see [`pulsar_scenedb::phase`].

pub use pulsar_scenedb::phase::*;
#[allow(unused_imports)]
use crate::imps::*;

pub(crate) trait FrameDriverPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_begin(&mut self) -> SimulateA;
}

impl FrameDriverPhaseImpl for FrameDriver {
     fn imp_new() -> Self {
        Self(())
    }

    /// Open a new frame: gameplay mutation is now permitted.
     fn imp_begin(&mut self) -> SimulateA {
        SimulateA(())
    }

}

pub(crate) const API_PHASE_FRAMEDRIVER: pulsar_scenedb::phase::FrameDriverPhaseFns = pulsar_scenedb::phase::FrameDriverPhaseFns {
    new: <FrameDriver as FrameDriverPhaseImpl>::imp_new,
    begin: <FrameDriver as FrameDriverPhaseImpl>::imp_begin,
};

pub(crate) trait SimulateAPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_end(self) -> SimulateB;
}

impl SimulateAPhaseImpl for SimulateA {
    /// Gameplay simulation is done for this frame; hand off to physics
    /// writeback.
     fn imp_end(self) -> SimulateB {
        SimulateB(())
    }

}

pub(crate) const API_PHASE_SIMULATEA: pulsar_scenedb::phase::SimulateAPhaseFns = pulsar_scenedb::phase::SimulateAPhaseFns {
    end: <SimulateA as SimulateAPhaseImpl>::imp_end,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_witness_run_tracked_drains_at_boundary() {
        crate::link_profiler();
        let mut driver = FrameDriver::new();
        let sim_a = driver.begin();
        let mut world = crate::World::new();
        let mut tracker = crate::replication::ChangeTracker::new();

        let delta = sim_a.run_tracked(&mut world, &mut tracker, |w, t| {
            w.spawn_tracked(t);
        });
        assert_eq!(delta.spawned.len(), 1);
        assert_eq!(delta.frame, 0);
    }
}
