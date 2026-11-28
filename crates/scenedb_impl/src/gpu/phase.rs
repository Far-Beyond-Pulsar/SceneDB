//! Compile-time frame-phase machine (design Rev 2 §6, C3): zero-size witness
//! types that make the frame's phase a type, not a runtime value. Holding a
//! phase value IS the permission to call the APIs gated on it.
//!
//! Honest coverage map — what the types close vs. what they do not:
//!
//! - CLOSED by the types: witness forgery (all witnesses are ZSTs with
//!   private fields, `SimulateWitness` is sealed — no external construction
//!   or impl), boundary-stage reordering, skipping, and double-running
//!   (each transition consumes `self`; `retire_all`/`compact_all`/`sync_all`
//!   are `pub(crate)`, reachable only through this chain). That closure is
//!   an EXTERNAL-CRATE guarantee only: `pub(crate)` still lets any function
//!   inside this crate call `retire_all`/`compact_all`/`sync_all` directly
//!   (bypassing the witness chain and its phase ordering entirely) — the
//!   types close the door on downstream callers, not on a same-crate bug
//!   that reaches around this module.
//! - STILL on the runtime `Phase` debug-asserts (debug builds only): a
//!   STALE or duplicated Simulate witness. `FrameDriver::begin` does not
//!   lifetime-tie the witness to the frame, and `write_transform`/
//!   `free_deferred` take `&impl SimulateWitness` without consuming it — a
//!   caller who hoards a `SimulateA` across a boundary can mutate during
//!   what is dynamically the wrong window; only the enum catches that, and
//!   only in debug.
//! - Enforced by NOTHING: boundary liveness — no type obliges a caller to
//!   ever end the frame and run the boundary at all.
//! - MEMORY ORDERING (§9.2.1): this module OWNS the Release/Acquire
//!   phase-boundary edge that `LivenessMask`/`LivenessSnapshot` (both
//!   `Relaxed`-only) depend on for cross-thread visibility.
//!   `SimulateB::end` emits the `Release` fence that publishes every
//!   simulate-phase write; `HarvestPhase::end` and `BoundaryPhase::retire`
//!   each emit a paired `Acquire` fence before boundary/harvest code reads
//!   that state. Previously undocumented as anyone's job (see prior audit);
//!   now owned here. Callers that read/write `LivenessMask` outside this
//!   phase machine (there are none in-crate today) must provide their own
//!   equivalent barrier. **Precision:** a bare `fence(Release)`/`fence(Acquire)`
//!   pair does not by itself synchronize two threads — the edge exists only
//!   through an atomic handoff (a store after the Release fence that a load
//!   before the Acquire fence actually reads), and that handoff still needs a
//!   real cross-thread witness (spawn/join, a channel, a mutex) linking writer
//!   and reader so the load is guaranteed to run after the store; two threads
//!   each calling their own fence with no atomic and no such witness between
//!   them do not gain any ordering guarantee from the fences alone.
//!
//! A lifetime-carrying witness (`SimulateA<'frame>` borrowed from the
//! driver/store) is the candidate hardening for the stale-witness hole —
//! M2b-β/M4 scope.
//!
//! One frame: `FrameDriver::begin` → `SimulateA` → `SimulateB` → `HarvestPhase`
//! → `BoundaryPhase` → (retire → compact → sync) → back to the next
//! `FrameDriver::begin`. `SimulateA`/`SimulateB` are the two mutation
//! sub-phases (C3: A = gameplay, B = physics writeback — the distinction
//! gains teeth once physics lands in M4; both are accepted anywhere a
//! `SimulateWitness` is required today).

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::phase::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::atomic::{fence, Ordering};

use super::{CellId, CellSlot, SceneGpuStore, SyncStats};



pub(crate) trait FrameDriverGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_begin(&mut self) -> SimulateA;
}

impl FrameDriverGpuPhaseImpl for FrameDriver {
     fn imp_new() -> Self {
        Self(())
    }

    /// Open a new frame: gameplay mutation is now permitted.
     fn imp_begin(&mut self) -> SimulateA {
        SimulateA(())
    }

}

pub(crate) const API_GPU_PHASE_FRAMEDRIVER: pulsar_scenedb::gpu::phase::FrameDriverGpuPhaseFns = pulsar_scenedb::gpu::phase::FrameDriverGpuPhaseFns {
    new: <FrameDriver as FrameDriverGpuPhaseImpl>::imp_new,
    begin: <FrameDriver as FrameDriverGpuPhaseImpl>::imp_begin,
};






pub(crate) trait SimulateAGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_end(self) -> SimulateB;
}

impl SimulateAGpuPhaseImpl for SimulateA {
    /// Gameplay simulation is done for this frame; hand off to physics
    /// writeback.
     fn imp_end(self) -> SimulateB {
        SimulateB(())
    }

}

pub(crate) const API_GPU_PHASE_SIMULATEA: pulsar_scenedb::gpu::phase::SimulateAGpuPhaseFns = pulsar_scenedb::gpu::phase::SimulateAGpuPhaseFns {
    end: <SimulateA as SimulateAGpuPhaseImpl>::imp_end,
};




pub(crate) trait SimulateBGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_end(self) -> HarvestPhase;
}

impl SimulateBGpuPhaseImpl for SimulateB {
    /// Physics writeback is done; no further mutation this frame.
    ///
    /// §9.2.1: this is THE phase-boundary happens-before edge that
    /// `LivenessMask`/`LivenessSnapshot`'s `Relaxed` loads rely on
    /// (`liveness.rs`'s "Memory ordering contract" doc, `snapshot.rs::capture`'s
    /// doc). All simulate-phase writes (both `SimulateA` and `SimulateB`
    /// sub-phases — `write_transform`, `free_deferred`, `LivenessMask::set_live`/
    /// `set_dead`) are published here with a `Release` fence before any
    /// harvest/boundary reader can observe them; paired with the `Acquire`
    /// fences in `HarvestPhase::end` and `BoundaryPhase::retire`. On a
    /// single-threaded caller (today's only caller shape) this fence costs
    /// effectively nothing — it only orders this thread's own prior stores,
    /// which the compiler already cannot reorder past a fence, and emits no
    /// instruction on strongly-ordered hardware (x86/x86-64); it exists for
    /// the multi-threaded simulate-writer / harvest-reader shape the phase
    /// machine is designed to support.
     fn imp_end(self) -> HarvestPhase {
        fence(Ordering::Release);
        HarvestPhase(())
    }

}

pub(crate) const API_GPU_PHASE_SIMULATEB: pulsar_scenedb::gpu::phase::SimulateBGpuPhaseFns = pulsar_scenedb::gpu::phase::SimulateBGpuPhaseFns {
    end: <SimulateB as SimulateBGpuPhaseImpl>::imp_end,
};




pub(crate) trait HarvestPhaseGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_end(self) -> BoundaryPhase;
}

impl HarvestPhaseGpuPhaseImpl for HarvestPhase {
    /// Harvest is done; open the frame boundary.
    ///
    /// §9.2.1: paired `Acquire` fence for the `Release` published in
    /// `SimulateB::end` — establishes happens-before for every
    /// `LivenessMask`/`LivenessSnapshot` `Relaxed` load a harvest-phase reader
    /// performed (or will perform via data captured here) against this
    /// frame's simulate-phase writes. Single-threaded callers pay ~nothing.
     fn imp_end(self) -> BoundaryPhase {
        fence(Ordering::Acquire);
        BoundaryPhase(())
    }

}

pub(crate) const API_GPU_PHASE_HARVESTPHASE: pulsar_scenedb::gpu::phase::HarvestPhaseGpuPhaseFns = pulsar_scenedb::gpu::phase::HarvestPhaseGpuPhaseFns {
    end: <HarvestPhase as HarvestPhaseGpuPhaseImpl>::imp_end,
};




pub(crate) trait BoundaryPhaseGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_run(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> SyncStats;
    #[allow(dead_code, clippy::all)]
    fn imp_retire(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> (RetiredPhase, u32);
}

impl BoundaryPhaseGpuPhaseImpl for BoundaryPhase {
    /// Run the full boundary in one call: retire → compact → sync.
     fn imp_run(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> SyncStats {
        let (retired, _drained) = self.imp_retire(store, cells);
        retired.imp_compact(store, cells).imp_sync(store, cells)
    }

    /// §5 flow step 3: drain every cell's deferred-retire queue against the
    /// completed-serial watermark. Returns the total number of slots retired
    /// across every cell — the gate must not lose direct observability of
    /// what it gates.
    ///
    /// §9.2.1: a second `Acquire` fence at boundary entry, belt-and-suspenders
    /// with `HarvestPhase::end`'s — this is the first line of code the
    /// frame-boundary machinery runs, so it is the natural place to
    /// (re-)establish happens-before against every simulate-phase write for
    /// any reader that reaches this point without having gone through
    /// `HarvestPhase::end` directly (e.g. the all-in-one `BoundaryPhase::run`
    /// path). Single-threaded callers pay ~nothing.
     fn imp_retire(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> (RetiredPhase, u32) {
        fence(Ordering::Acquire);
        let drained = store.retire_all(cells);
        (RetiredPhase(()), drained)
    }

}

pub(crate) const API_GPU_PHASE_BOUNDARYPHASE: pulsar_scenedb::gpu::phase::BoundaryPhaseGpuPhaseFns = pulsar_scenedb::gpu::phase::BoundaryPhaseGpuPhaseFns {
    run: <BoundaryPhase as BoundaryPhaseGpuPhaseImpl>::imp_run,
    retire: <BoundaryPhase as BoundaryPhaseGpuPhaseImpl>::imp_retire,
};




pub(crate) trait RetiredPhaseGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_compact(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> CompactedPhase;
}

impl RetiredPhaseGpuPhaseImpl for RetiredPhase {
     fn imp_compact(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> CompactedPhase {
        store.compact_all(cells);
        CompactedPhase(())
    }

}

pub(crate) const API_GPU_PHASE_RETIREDPHASE: pulsar_scenedb::gpu::phase::RetiredPhaseGpuPhaseFns = pulsar_scenedb::gpu::phase::RetiredPhaseGpuPhaseFns {
    compact: <RetiredPhase as RetiredPhaseGpuPhaseImpl>::imp_compact,
};




pub(crate) trait CompactedPhaseGpuPhaseImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_sync(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> SyncStats;
}

impl CompactedPhaseGpuPhaseImpl for CompactedPhase {
     fn imp_sync(self, store: &mut SceneGpuStore, cells: &mut [CellSlot<'_>]) -> SyncStats {
        store.sync_all(cells)
    }

}

pub(crate) const API_GPU_PHASE_COMPACTEDPHASE: pulsar_scenedb::gpu::phase::CompactedPhaseGpuPhaseFns = pulsar_scenedb::gpu::phase::CompactedPhaseGpuPhaseFns {
    sync: <CompactedPhase as CompactedPhaseGpuPhaseImpl>::imp_sync,
};








#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simulate_witness_run_tracked_drains_at_boundary() {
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
