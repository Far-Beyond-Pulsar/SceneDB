#![allow(unused_imports)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

/// Atomic liveness bitmask — 1 bit per page element (spec §4.4, C2).
///
/// Mid-frame deletion flips a bit here; physical row removal is deferred to
/// frame-boundary compaction. Bits are set/cleared with relaxed RMW atomics:
/// cross-thread visibility of the *aggregate* mask is guaranteed by the
/// phase-boundary synchronization in Layer 2, not by per-bit ordering.
///
/// # Memory ordering contract
///
/// `set_live` / `set_dead` use `Relaxed` atomics intentionally. Correct
/// visibility to harvest-phase readers is NOT self-contained here; it depends
/// on a Layer 2 phase-boundary barrier emitting a **Release** fence after all
/// simulation-phase writes complete, and every harvest-phase reader acquiring
/// through an **Acquire** fence before calling `is_live`, `live_count`, or
/// `dead_rows`.
///
/// **§9.2.1: the fence is owned.** `pulsar_scenedb::gpu::phase` is the fence
/// owner — `SimulateB::end` emits the `Release` fence that publishes every
/// simulate-phase write to this mask; `HarvestPhase::end` and
/// `BoundaryPhase::retire` each emit the paired `Acquire` fence before any
/// boundary/harvest code observes it. Any caller that drives a frame through
/// that phase machine gets this ordering for free. The residual warning is
/// for callers who read or write `LivenessMask` OUTSIDE the phase machine
/// (there are none in-crate today): without going through
/// `SimulateB::end`/`HarvestPhase::end`/`BoundaryPhase::retire`, a harvest
/// reader on another core may still observe a stale word — a `Relaxed` load
/// may return any previously stored value. That remains a silent correctness
/// bug, not a compile error, for anyone who bypasses the phase machine.
///
/// The Release/Acquire fence pair itself only closes this gap through an
/// atomic handoff plus a real cross-thread witness (spawn/join, a channel, a
/// mutex) between writer and reader — see `gpu::phase`'s module doc for the
/// precise statement; a bare fence pair with neither is not sufficient.
pub struct LivenessMask {
    #[doc(hidden)] pub words: Vec<AtomicU64>,
}

impl LivenessMask {
    /// Iterate dead row indices in `[0, len)` — the compaction work list.
    ///
    /// Harvest-phase only (no concurrent writers). `len` must not exceed the
    /// mask capacity rounded up to a multiple of 64.
    pub fn dead_rows(&self, len: u32) -> impl Iterator<Item = u32> + '_ {
        debug_assert!(len as usize <= self.words.len() * 64, "len {len} exceeds mask capacity");
        (0..len).filter(move |&row| !self.is_live(row))
    }

    /// Raw word access (uploaded alongside columns for GPU-side liveness).
    pub fn words(&self) -> &[AtomicU64] {
        &self.words
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct LivenessMaskLivenessFns via (crate::boundary::api().liveness_livenessmask);
    impl LivenessMask {
        pub fn new(capacity: u32) -> LivenessMask;
        /// Marks `row` live. `row` must be `< capacity` (caller contract).
        pub fn set_live(&self, row: u32);
        /// Marks `row` dead (deferred — physical removal happens at compaction).
        /// `row` must be `< capacity` (caller contract).
        pub fn set_dead(&self, row: u32);
        pub fn is_live(&self, row: u32) -> bool;
        /// Number of live elements. Must only be called in the harvest phase
        /// (no concurrent `set_live`/`set_dead`); the result is not a consistent
        /// snapshot if writers run concurrently.
        pub fn live_count(&self) -> u32;
    }
}
