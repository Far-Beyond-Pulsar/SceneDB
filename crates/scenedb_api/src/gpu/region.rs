//! Size-class region pools (design Rev 2 §2/§7): fixed-size regions of the
//! global row/slot spaces, O(1) alloc/free, with serial-pinned free — the
//! ONLY serial pinning in M2b (§6.1; row-granularity harvest pins are
//! forbidden by design).

#![allow(unused_imports)]
use std::collections::VecDeque;

/// Hard region-exhaustion errors (§8): surfaced to the caller, never a realloc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionError {
    RowsExhausted,
    SlotsExhausted,
}

pub struct RegionPool {
    #[doc(hidden)] pub base_offset: u32,
    #[doc(hidden)] pub region_size: u32,
    #[doc(hidden)] pub count: u32,
    #[doc(hidden)] pub free: Vec<u32>,
    /// (region_base, submission serial) — reusable once the serial completes.
    #[doc(hidden)] pub pinned: VecDeque<(u32, u64)>,
}

impl RegionPool {
    pub fn region_size(&self) -> u32 {
        self.region_size
    }

    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    /// Total number of regions this pool manages (allocated + free + pinned).
    pub fn total_regions(&self) -> u32 {
        self.count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RegionPoolGpuRegionFns via (crate::boundary::api().gpu_region_regionpool);
    impl RegionPool {
        pub fn new(base_offset: u32, region_size: u32, count: u32) -> RegionPool;
        pub fn alloc(&mut self) -> Option<u32>;
        /// Queue a region for reuse once `serial` completes (§4.1 eviction).
        pub fn free_pinned(&mut self, base: u32, serial: u64);
        /// Recycle every pinned region whose serial is complete. Returns count.
        pub fn drain_completed(&mut self, completed: u64) -> u32;
    }
}
