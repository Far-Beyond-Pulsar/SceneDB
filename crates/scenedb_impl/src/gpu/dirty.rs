//! Per-cell row dirty bitmask (design Rev 2 §2): dirty state lives beside the
//! CELL, not inside the global buffer — the same atomic-word shape as M1's
//! LivenessMask. Relaxed ordering per the M2a contract: the frame-boundary
//! join provides the happens-before edge between column writes and sync.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::dirty::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::atomic::{AtomicU64, Ordering};



pub(crate) trait DirtyMaskGpuDirtyImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(capacity: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_mark(&self, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_is_marked(&self, row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_mark_range(&self, rows: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_clear_all(&self);
}

impl DirtyMaskGpuDirtyImpl for DirtyMask {
     fn imp_new(capacity: u32) -> Self {
        let words = (0..capacity.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Self { words, capacity }
    }

    #[inline]
     fn imp_mark(&self, row: u32) {
        debug_assert!(row < self.capacity, "row {row} beyond mask capacity {}", self.capacity);
        self.words[(row / 64) as usize].fetch_or(1u64 << (row % 64), Ordering::Relaxed);
    }

    #[inline]
     fn imp_is_marked(&self, row: u32) -> bool {
        self.words[(row / 64) as usize].load(Ordering::Relaxed) & (1u64 << (row % 64)) != 0
    }

    /// Mark rows `0..rows` (promotion warm-up: full-region resync, §4.1).
     fn imp_mark_range(&self, rows: u32) {
        for row in 0..rows {
            self.imp_mark(row);
        }
    }

     fn imp_clear_all(&self) {
        for w in &self.words {
            w.store(0, Ordering::Relaxed);
        }
    }

}

pub(crate) const API_GPU_DIRTY_DIRTYMASK: pulsar_scenedb::gpu::dirty::DirtyMaskGpuDirtyFns = pulsar_scenedb::gpu::dirty::DirtyMaskGpuDirtyFns {
    new: <DirtyMask as DirtyMaskGpuDirtyImpl>::imp_new,
    mark: <DirtyMask as DirtyMaskGpuDirtyImpl>::imp_mark,
    is_marked: <DirtyMask as DirtyMaskGpuDirtyImpl>::imp_is_marked,
    mark_range: <DirtyMask as DirtyMaskGpuDirtyImpl>::imp_mark_range,
    clear_all: <DirtyMask as DirtyMaskGpuDirtyImpl>::imp_clear_all,
};


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_marks_and_clears() {
        let m = DirtyMask::new(130);
        m.mark(0);
        m.mark(129);
        assert!(m.is_marked(0) && m.is_marked(129) && !m.is_marked(64));
        m.clear_all();
        assert!(!m.is_marked(0) && !m.is_marked(129));
        m.mark_range(65);
        assert!(m.is_marked(64) && !m.is_marked(65));
    }

    #[test]
    fn for_each_marked_visits_exactly_the_marked_rows_in_ascending_order() {
        let m = DirtyMask::new(200);
        m.mark(0);
        m.mark(63);
        m.mark(64); // adjacent word boundary -- must not be skipped or double-counted
        m.mark(150);

        let mut seen = Vec::new();
        m.for_each_marked(|row| seen.push(row));
        assert_eq!(seen, vec![0, 63, 64, 150]);

        m.clear_all();
        let mut seen_after_clear = Vec::new();
        m.for_each_marked(|row| seen_after_clear.push(row));
        assert!(seen_after_clear.is_empty(), "an all-zero mask must visit nothing, not even word 0");
    }
}
