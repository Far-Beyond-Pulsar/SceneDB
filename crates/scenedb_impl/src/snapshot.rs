#[allow(unused_imports)]
pub use pulsar_scenedb::snapshot::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::liveness::LivenessMask;
use std::sync::atomic::{AtomicBool, Ordering};



pub(crate) trait LivenessSnapshotSnapshotImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_capture(mask: &LivenessMask, len: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_capture_words(mask: &LivenessMask, len: u32, out: &mut [u64]) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_is_live(&self, row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_live_count(&self) -> u32;
}

impl LivenessSnapshotSnapshotImpl for LivenessSnapshot {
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
     fn imp_capture(mask: &LivenessMask, len: u32) -> Self {
        let n_words = (len as usize).div_ceil(64);
        debug_assert!(n_words <= mask.words().len(), "len exceeds mask capacity");
        let words = mask.words()[..n_words]
            .iter()
            .map(|w| w.load(Ordering::Relaxed))
            .collect();
        Self { words, len }
    }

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
     fn imp_capture_words(mask: &LivenessMask, len: u32, out: &mut [u64]) -> usize {
        let n_words = (len as usize).div_ceil(64);
        debug_assert!(n_words <= mask.words().len(), "len exceeds mask capacity");
        assert!(out.len() >= n_words, "scratch buffer too small");
        for (dst, w) in out[..n_words].iter_mut().zip(mask.words()[..n_words].iter()) {
            *dst = w.load(Ordering::Relaxed);
        }
        n_words
    }

    #[inline]
    #[must_use]
     fn imp_is_live(&self, row: u32) -> bool {
        row < self.len && self.words[(row / 64) as usize] & (1u64 << (row % 64)) != 0
    }

    /// Number of live rows in `[0, len)`. Exact regardless of any stray bits
    /// beyond `len` in the final partial word.
    #[must_use]
     fn imp_live_count(&self) -> u32 {
        let full_words = (self.len / 64) as usize;
        let remainder = self.len % 64;
        let mut count: u32 = self.words[..full_words].iter().map(|w| w.count_ones()).sum();
        if remainder > 0 {
            let mask = (1u64 << remainder) - 1;
            count += (self.words[full_words] & mask).count_ones();
        }
        count
    }

}

pub(crate) const API_SNAPSHOT_LIVENESSSNAPSHOT: pulsar_scenedb::snapshot::LivenessSnapshotSnapshotFns = pulsar_scenedb::snapshot::LivenessSnapshotSnapshotFns {
    capture: <LivenessSnapshot as LivenessSnapshotSnapshotImpl>::imp_capture,
    capture_words: <LivenessSnapshot as LivenessSnapshotSnapshotImpl>::imp_capture_words,
    is_live: <LivenessSnapshot as LivenessSnapshotSnapshotImpl>::imp_is_live,
    live_count: <LivenessSnapshot as LivenessSnapshotSnapshotImpl>::imp_live_count,
};




pub(crate) trait RevocationFlagSnapshotImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_revoke(&self);
    #[allow(dead_code, clippy::all)]
    fn imp_is_revoked(&self) -> bool;
}

impl RevocationFlagSnapshotImpl for RevocationFlag {
    #[must_use]
     fn imp_new() -> Self {
        Self { revoked: AtomicBool::new(false) }
    }

     fn imp_revoke(&self) {
        self.revoked.store(true, Ordering::Release);
    }

    #[must_use]
     fn imp_is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

}

pub(crate) const API_SNAPSHOT_REVOCATIONFLAG: pulsar_scenedb::snapshot::RevocationFlagSnapshotFns = pulsar_scenedb::snapshot::RevocationFlagSnapshotFns {
    new: <RevocationFlag as RevocationFlagSnapshotImpl>::imp_new,
    revoke: <RevocationFlag as RevocationFlagSnapshotImpl>::imp_revoke,
    is_revoked: <RevocationFlag as RevocationFlagSnapshotImpl>::imp_is_revoked,
};




#[cfg(test)]
mod tests {
    use super::*;
    use crate::liveness::LivenessMask;

    #[test]
    fn snapshot_pins_liveness_at_capture_time() {
        let mask = LivenessMask::new(128);
        for i in 0..10 { mask.set_live(i); }
        let snap = LivenessSnapshot::capture(&mask, 10);
        // Mutate the live mask after the snapshot.
        mask.set_dead(3);
        // Snapshot still reflects capture-time state.
        assert!(snap.is_live(3), "snapshot is pinned");
        assert!(!mask.is_live(3), "live mask moved on");
        assert_eq!(snap.live_count(), 10);
    }

    #[test]
    fn live_count_ignores_stray_bits_beyond_len() {
        let mask = LivenessMask::new(128);
        for i in 0..5 { mask.set_live(i); }
        // Stray bits within the captured word but beyond len → must not count.
        mask.set_live(60);
        mask.set_live(61);
        let snap = LivenessSnapshot::capture(&mask, 10);
        assert_eq!(snap.live_count(), 5, "only rows [0,10) count");
    }

    #[test]
    fn capture_words_matches_owned_capture() {
        let mask = LivenessMask::new(128);
        for i in 0..70 { mask.set_live(i); }
        mask.set_dead(3);
        let owned = LivenessSnapshot::capture(&mask, 70);
        let mut scratch = [0u64; 2];
        let n = LivenessSnapshot::capture_words(&mask, 70, &mut scratch);
        assert_eq!(n, 2);
        assert_eq!(&scratch[..n], owned.words());
    }

    #[test]
    fn revocation_flag_round_trips() {
        let rev = RevocationFlag::new();
        assert!(!rev.is_revoked());
        rev.revoke();
        assert!(rev.is_revoked());
    }
}
