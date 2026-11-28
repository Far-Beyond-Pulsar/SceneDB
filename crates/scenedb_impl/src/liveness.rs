#[allow(unused_imports)]
pub use pulsar_scenedb::liveness::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::atomic::{AtomicU64, Ordering};



pub(crate) trait LivenessMaskLivenessImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(capacity: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_set_live(&self, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_set_dead(&self, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_is_live(&self, row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_live_count(&self) -> u32;
}

impl LivenessMaskLivenessImpl for LivenessMask {
     fn imp_new(capacity: u32) -> Self {
        let n_words = capacity.div_ceil(64) as usize;
        Self {
            words: (0..n_words).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Marks `row` live. `row` must be `< capacity` (caller contract).
    #[inline]
     fn imp_set_live(&self, row: u32) {
        debug_assert!((row / 64) < self.words.len() as u32, "row {row} out of range");
        self.words[(row / 64) as usize].fetch_or(1u64 << (row % 64), Ordering::Relaxed);
    }

    /// Marks `row` dead (deferred — physical removal happens at compaction).
    /// `row` must be `< capacity` (caller contract).
    #[inline]
     fn imp_set_dead(&self, row: u32) {
        debug_assert!((row / 64) < self.words.len() as u32, "row {row} out of range");
        self.words[(row / 64) as usize].fetch_and(!(1u64 << (row % 64)), Ordering::Relaxed);
    }

    #[inline]
     fn imp_is_live(&self, row: u32) -> bool {
        self.words[(row / 64) as usize].load(Ordering::Relaxed) & (1u64 << (row % 64)) != 0
    }

    /// Number of live elements. Must only be called in the harvest phase
    /// (no concurrent `set_live`/`set_dead`); the result is not a consistent
    /// snapshot if writers run concurrently.
     fn imp_live_count(&self) -> u32 {
        self.words
            .iter()
            .map(|w| w.load(Ordering::Relaxed).count_ones())
            .sum()
    }

}

pub(crate) const API_LIVENESS_LIVENESSMASK: pulsar_scenedb::liveness::LivenessMaskLivenessFns = pulsar_scenedb::liveness::LivenessMaskLivenessFns {
    new: <LivenessMask as LivenessMaskLivenessImpl>::imp_new,
    set_live: <LivenessMask as LivenessMaskLivenessImpl>::imp_set_live,
    set_dead: <LivenessMask as LivenessMaskLivenessImpl>::imp_set_dead,
    is_live: <LivenessMask as LivenessMaskLivenessImpl>::imp_is_live,
    live_count: <LivenessMask as LivenessMaskLivenessImpl>::imp_live_count,
};


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_mask_is_all_dead() {
        let m = LivenessMask::new(256);
        assert_eq!(m.live_count(), 0);
        assert!(!m.is_live(0));
    }

    #[test]
    fn mark_live_and_dead() {
        let m = LivenessMask::new(256);
        m.set_live(3);
        m.set_live(64); // second word
        m.set_live(255);
        assert!(m.is_live(3) && m.is_live(64) && m.is_live(255));
        assert_eq!(m.live_count(), 3);
        m.set_dead(64);
        assert!(!m.is_live(64));
        assert_eq!(m.live_count(), 2);
    }

    #[test]
    fn dead_rows_iterates_marked_only() {
        let m = LivenessMask::new(128);
        for i in 0..10 {
            m.set_live(i);
        }
        m.set_dead(2);
        m.set_dead(7);
        let dead: Vec<u32> = m.dead_rows(10).collect();
        assert_eq!(dead, vec![2, 7]);
    }

    #[test]
    fn concurrent_marking_is_safe() {
        use std::sync::Arc;
        let m = Arc::new(LivenessMask::new(1024));
        for i in 0..1024 {
            m.set_live(i);
        }
        let handles: Vec<_> = (0..8)
            .map(|t| {
                let m = Arc::clone(&m);
                std::thread::spawn(move || {
                    for i in (t..1024).step_by(8) {
                        m.set_dead(i as u32);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        // join() above provides the happens-before that makes this live_count()
        // well-defined; in production the Layer 2 phase barrier plays that role.
        assert_eq!(m.live_count(), 0);
    }
}
