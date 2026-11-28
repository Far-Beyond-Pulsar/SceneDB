#![allow(unused_imports)]
use crate::handle::Handle;

/// Sentinel row meaning "slot has no live row" (also the null token, C4).
pub const NULL_ROW: u32 = 0xFFFF_FFFF;

/// Slot allocator + generation validator + slot→row indirection (spec §3,
/// CONTRACTS.md C1). One instance per cell.
///
/// Invariants:
/// - `generations[slot]` is the live generation if the slot is allocated,
///   or the generation a recycled allocation *will get* if free.
/// - `slot_to_row[slot] == NULL_ROW` iff the slot is unallocated.
/// - A slot whose generation reaches `u32::MAX` on free is permanently
///   retired (never pushed back to the free pool) — see spec §3.2. Its
///   `generations[slot]` entry stays at `u32::MAX` as a tombstone.
pub struct HandleRegistry {
    #[doc(hidden)] pub generations: Vec<u32>,
    #[doc(hidden)] pub slot_to_row: Vec<u32>,
    #[doc(hidden)] pub free: Vec<u32>,
    #[doc(hidden)] pub retired_count: u32,
}

impl HandleRegistry {
    /// Read-only view of the generation array (uploaded to the VRAM
    /// validation buffer in Layer 2/3). Retired slots hold `u32::MAX`;
    /// `is_live` still rejects them via the slot→row `NULL_ROW` check.
    pub fn generations(&self) -> &[u32] {
        &self.generations
    }

    pub fn retired_count(&self) -> u32 {
        self.retired_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct HandleRegistryRegistryFns via (crate::boundary::api().registry_handleregistry);
    impl HandleRegistry {
        pub fn new() -> HandleRegistry;
        /// Allocate a slot pointing at `row`. Returns the new live handle.
        pub fn allocate(&mut self, row: u32) -> Handle;
        /// Free a live handle. Returns false for stale/invalid/double-free.
        /// The slot's generation is bumped immediately; if it would reach
        /// u32::MAX the slot is permanently retired instead of pooled.
        pub fn free(&mut self, handle: Handle) -> bool;
        /// Current row for a handle, validating the generation. None if stale,
        /// invalid, or freed.
        pub fn row_of(&self, handle: Handle) -> Option<u32>;
        pub fn is_live(&self, handle: Handle) -> bool;
        /// Redirect a slot to a new row. Called by frame-boundary compaction
        /// when swap-and-pop moves an element (spec §4.4).
        ///
        /// Callers must guarantee `slot` was allocated and is currently live.
        pub fn set_row(&mut self, slot: u32, row: u32);
    }
}

impl Default for HandleRegistry {
    fn default() -> Self {
        Self::new()
    }
}
