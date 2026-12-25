//! Per-cell row dirty bitmask (design Rev 2 §2): dirty state lives beside the
//! CELL, not inside the global buffer — the same atomic-word shape as M1's
//! LivenessMask. Relaxed ordering per the M2a contract: the frame-boundary
//! join provides the happens-before edge between column writes and sync.

#![allow(unused_imports)]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

pub struct DirtyMask {
    #[doc(hidden)] pub words: Vec<AtomicU64>,
    #[doc(hidden)] pub capacity: u32,
}

impl DirtyMask {
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Takes `row`'s mark away.
    #[inline]
    #[doc(hidden)] pub fn unmark(&self, row: u32) {
        self.words[row as usize / 64].fetch_and(!(1 << (row % 64)), Ordering::Relaxed);
    }

    /// A mask of `capacity` rows with this one's marks (those that fit).
    #[doc(hidden)] pub fn resized(&self, capacity: u32) -> Self {
        let resized = Self::new(capacity);
        self.for_each_marked(|row| {
            if row < capacity {
                resized.mark(row);
            }
        });
        resized
    }

    /// Calls `f(row)` for every marked row, in ascending order, skipping
    /// all-zero 64-bit words entirely (one atomic load + comparison per
    /// *empty* word, instead of 64 individual bit checks) — `O(capacity/64
    /// + marked_count)` instead of `O(capacity)`.
    ///
    /// Added for [`crate::gpu::DirtyTrackedSceneBuffer::flush`] (Helio#214):
    /// a real-device benchmark found its previous row-by-row scan cost
    /// nearly the same whether 0% or 10% of rows were dirty at 100,000
    /// capacity (~38.5 µs either way) — the scan itself, not the actual
    /// writes, dominated. Exposed here rather than kept private to that one
    /// caller because [`super::SceneBuffer::sync_region`]'s own row-by-row
    /// scan has the identical shape and could benefit the same way; not
    /// switched over in this change (see `dirty_tracked_scene_buffer.rs`'s
    /// module doc on why sharing `sync_region`'s implementation wasn't
    /// taken on without its own benchmarking pass) — but the primitive is
    /// here, ready, rather than duplicated privately.
    #[inline]
    pub fn for_each_marked(&self, mut f: impl FnMut(u32)) {
        for (word_idx, word) in self.words.iter().enumerate() {
            let bits = word.load(Ordering::Relaxed);
            if bits == 0 {
                continue;
            }
            let base = (word_idx as u32) * 64;
            let mut remaining = bits;
            while remaining != 0 {
                let bit = remaining.trailing_zeros();
                f(base + bit);
                remaining &= remaining - 1; // clear the lowest set bit
            }
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct DirtyMaskGpuDirtyFns via (crate::boundary::api().gpu_dirty_dirtymask);
    impl DirtyMask {
        pub fn new(capacity: u32) -> DirtyMask;
        pub fn mark(&self, row: u32);
        pub fn is_marked(&self, row: u32) -> bool;
        /// Mark rows `0..rows` (promotion warm-up: full-region resync, §4.1).
        pub fn mark_range(&self, rows: u32);
        pub fn clear_all(&self);
    }
}
