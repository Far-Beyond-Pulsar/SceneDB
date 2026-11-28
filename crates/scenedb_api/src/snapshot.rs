#![allow(unused_imports)]
use crate::liveness::LivenessMask;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;

/// A pinned, immutable copy of a cell's liveness words at capture time
/// (spec §9.2.1 double-buffered state mask). A revoked lease holder reads its
/// pinned snapshot while compaction proceeds against the live mask.
pub struct LivenessSnapshot {
    #[doc(hidden)] pub words: Vec<u64>,
    #[doc(hidden)] pub len: u32,
}

impl LivenessSnapshot {
    /// Raw snapshot words (for SIMD scans against the pinned topology).
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct LivenessSnapshotSnapshotFns via (crate::boundary::api().snapshot_livenesssnapshot);
    impl LivenessSnapshot {
        /// Capture `len` rows of `mask` into an owned snapshot. Copies exactly the
        /// `ceil(len/64)` words covering rows `0..len`, so `words()` satisfies the
        /// SIMD kernel contract (`liveness_words.len() == len.div_ceil(64)`).
        ///
        /// The caller must have already acquired through the Layer 2 phase-boundary
        /// Acquire fence; the Relaxed loads here are correct only because that
        /// fence establishes happens-before for all prior `set_live`/`set_dead`
        /// writes. **§9.2.1: the fence is owned** — `pulsar_scenedb::gpu::phase`'s
        /// `HarvestPhase::end`/`BoundaryPhase::retire` (paired with
        /// `SimulateB::end`'s `Release`) are that Acquire fence for any caller
        /// driving frames through the phase machine (see `liveness.rs`'s "Memory
        /// ordering contract" doc for the full pairing). Calling `capture` from
        /// outside that phase machine without an equivalent barrier is a silent
        /// correctness bug. Note that the fence pair alone is not the mechanism:
        /// it synchronizes only via an atomic handoff witnessed by a real
        /// cross-thread link (spawn/join, a channel, a mutex) — see `gpu::phase`'s
        /// module doc.
        #[must_use]
        pub fn capture(mask: &LivenessMask, len: u32) -> LivenessSnapshot;
        /// Fill the `ceil(len/64)` words covering rows `0..len` of `mask` into
        /// caller-provided scratch — the no-allocation counterpart to `capture`
        /// (spec §8.1: harvest threads a `Scratchpad` word buffer through here
        /// instead of paying a per-call `Vec<u64>` allocation). Returns the word
        /// count written, satisfying the same `liveness_words.len() ==
        /// len.div_ceil(64)` SIMD kernel contract as `words()`. `out.len()` must
        /// be at least that many words.
        ///
        /// The caller must have already acquired through the Layer 2 phase-boundary
        /// Acquire fence; the Relaxed loads here are correct only because that
        /// fence establishes happens-before for all prior `set_live`/`set_dead`
        /// writes. **§9.2.1: the fence is owned** — `pulsar_scenedb::gpu::phase`'s
        /// `HarvestPhase::end`/`BoundaryPhase::retire` (paired with
        /// `SimulateB::end`'s `Release`) are that Acquire fence for any caller
        /// driving frames through the phase machine (see `liveness.rs`'s "Memory
        /// ordering contract" doc for the full pairing). Calling `capture_words`
        /// from outside that phase machine without an equivalent barrier is a
        /// silent correctness bug. Note that the fence pair alone is not the
        /// mechanism: it synchronizes only via an atomic handoff witnessed by a
        /// real cross-thread link (spawn/join, a channel, a mutex) — see
        /// `gpu::phase`'s module doc.
        #[must_use]
        pub fn capture_words(mask: &LivenessMask, len: u32, out: &mut [u64]) -> usize;
        #[must_use]
        pub fn is_live(&self, row: u32) -> bool;
        /// Number of live rows in `[0, len)`. Exact regardless of any stray bits
        /// beyond `len` in the final partial word.
        #[must_use]
        pub fn live_count(&self) -> u32;
    }
}

/// A one-shot revocation flag for a lease (spec §9.2.1). Set by Layer 2 when a
/// lease exceeds its timeout; the holder re-validates against live generations
/// on use after seeing it set.
pub struct RevocationFlag {
    #[doc(hidden)] pub revoked: AtomicBool,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RevocationFlagSnapshotFns via (crate::boundary::api().snapshot_revocationflag);
    impl RevocationFlag {
        #[must_use]
        pub fn new() -> RevocationFlag;
        pub fn revoke(&self);
        #[must_use]
        pub fn is_revoked(&self) -> bool;
    }
}

impl Default for RevocationFlag {
    fn default() -> Self {
        Self::new()
    }
}
