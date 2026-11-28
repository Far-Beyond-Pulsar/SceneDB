#[allow(unused_imports)]
pub use pulsar_scenedb::registry::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::handle::Handle;





pub(crate) trait HandleRegistryRegistryImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_allocate(&mut self, row: u32) -> Handle;
    #[allow(dead_code, clippy::all)]
    fn imp_free(&mut self, handle: Handle) -> bool;
    #[allow(dead_code, clippy::all)]
    fn commit_retire(&mut self, slot: u32) -> u32;
    #[allow(dead_code, clippy::all)]
    fn imp_row_of(&self, handle: Handle) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn imp_is_live(&self, handle: Handle) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_set_row(&mut self, slot: u32, row: u32);
    #[cfg(test)]
#[allow(dead_code, clippy::all)]
    fn force_generation(&mut self, slot: u32, gen: u32);
}

impl HandleRegistryRegistryImpl for HandleRegistry {
     fn imp_new() -> Self {
        Self {
            generations: Vec::new(),
            slot_to_row: Vec::new(),
            free: Vec::new(),
            retired_count: 0,
        }
    }

    /// Allocate a slot pointing at `row`. Returns the new live handle.
     fn imp_allocate(&mut self, row: u32) -> Handle {
        if let Some(slot) = self.free.pop() {
            let gen = self.generations[slot as usize];
            self.slot_to_row[slot as usize] = row;
            return Handle::new(slot, gen);
        }
        let slot = self.generations.len() as u32;
        self.generations.push(1);
        self.slot_to_row.push(row);
        Handle::new(slot, 1)
    }

    /// Free a live handle. Returns false for stale/invalid/double-free.
    /// The slot's generation is bumped immediately; if it would reach
    /// u32::MAX the slot is permanently retired instead of pooled.
     fn imp_free(&mut self, handle: Handle) -> bool {
        if !self.imp_is_live(handle) {
            return false;
        }
        let slot = handle.index() as usize;
        self.slot_to_row[slot] = NULL_ROW;
        debug_assert!(
            handle.generation() < u32::MAX,
            "generation overflow on slot {}: a slot reaching u32::MAX must already be retired",
            handle.index()
        );
        let next = handle.generation() + 1;
        self.generations[slot] = next;
        if next == u32::MAX {
            self.retired_count += 1;
        } else {
            self.free.push(handle.index());
        }
        true
    }

    /// Deferred tail of [`free`](Self::free) for the pin-by-serial retirement
    /// path (M2a §5): nulls the row mapping, bumps the generation (permanent
    /// retirement at u32::MAX), pools the slot. Returns the new generation.
    /// Caller (CellStorage) guarantees the slot is live-pending — the handle
    /// was validated at mark time and the slot cannot be freed twice because
    /// the row stays pinned until this call.
     fn commit_retire(&mut self, slot: u32) -> u32 {
        let s = slot as usize;
        debug_assert!(
            self.slot_to_row[s] != NULL_ROW,
            "commit_retire: slot {slot} is not allocated"
        );
        self.slot_to_row[s] = NULL_ROW;
        debug_assert!(self.generations[s] < u32::MAX);
        let next = self.generations[s] + 1;
        self.generations[s] = next;
        if next == u32::MAX {
            self.retired_count += 1;
        } else {
            self.free.push(slot);
        }
        next
    }

    /// Current row for a handle, validating the generation. None if stale,
    /// invalid, or freed.
    #[inline]
     fn imp_row_of(&self, handle: Handle) -> Option<u32> {
        if !self.imp_is_live(handle) {
            return None;
        }
        Some(self.slot_to_row[handle.index() as usize])
    }

    #[inline]
     fn imp_is_live(&self, handle: Handle) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let slot = handle.index() as usize;
        slot < self.generations.len()
            && self.generations[slot] == handle.generation()
            && self.slot_to_row[slot] != NULL_ROW
    }

    /// Redirect a slot to a new row. Called by frame-boundary compaction
    /// when swap-and-pop moves an element (spec §4.4).
    ///
    /// Callers must guarantee `slot` was allocated and is currently live.
    #[inline]
     fn imp_set_row(&mut self, slot: u32, row: u32) {
        debug_assert!(
            (slot as usize) < self.slot_to_row.len(),
            "set_row: slot {} out of range (len={})",
            slot,
            self.slot_to_row.len()
        );
        debug_assert!(
            self.slot_to_row[slot as usize] != NULL_ROW,
            "set_row: slot {} is not live (freed or never allocated)",
            slot
        );
        self.slot_to_row[slot as usize] = row;
    }

    /// Test hook: force a slot's stored generation (used to exercise the
    /// u32::MAX retirement path without 4.3 B iterations).
    #[cfg(test)]
     fn force_generation(&mut self, slot: u32, gen: u32) {
        self.generations[slot as usize] = gen;
    }

}

pub(crate) const API_REGISTRY_HANDLEREGISTRY: pulsar_scenedb::registry::HandleRegistryRegistryFns = pulsar_scenedb::registry::HandleRegistryRegistryFns {
    new: <HandleRegistry as HandleRegistryRegistryImpl>::imp_new,
    allocate: <HandleRegistry as HandleRegistryRegistryImpl>::imp_allocate,
    free: <HandleRegistry as HandleRegistryRegistryImpl>::imp_free,
    row_of: <HandleRegistry as HandleRegistryRegistryImpl>::imp_row_of,
    is_live: <HandleRegistry as HandleRegistryRegistryImpl>::imp_is_live,
    set_row: <HandleRegistry as HandleRegistryRegistryImpl>::imp_set_row,
};




#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_starts_at_generation_one() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(7);
        assert_eq!(h.generation(), 1);
        assert_eq!(reg.row_of(h), Some(7));
    }

    #[test]
    fn stale_handle_rejected_after_free() {
        let mut reg = HandleRegistry::new();
        let h1 = reg.allocate(0);
        assert!(reg.free(h1));
        assert_eq!(reg.row_of(h1), None, "stale handle must not resolve");
        let h2 = reg.allocate(0);
        assert_eq!(h2.index(), h1.index(), "slot is recycled");
        assert_eq!(h2.generation(), h1.generation() + 1);
        assert_eq!(reg.row_of(h2), Some(0));
    }

    #[test]
    fn double_free_rejected() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(0);
        assert!(reg.free(h));
        assert!(!reg.free(h), "second free of the same handle must fail");
    }

    #[test]
    fn invalid_handle_never_resolves() {
        let reg = HandleRegistry::new();
        assert_eq!(reg.row_of(Handle::INVALID), None);
    }

    #[test]
    fn slot_retired_at_generation_max() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(0);
        let slot = h.index();
        reg.force_generation(slot, u32::MAX - 1); // test hook
        let h = Handle::new(slot, u32::MAX - 1);
        assert!(reg.free(h));
        // Recycling this slot would need gen u32::MAX → permanently retired.
        let h2 = reg.allocate(0);
        assert_ne!(h2.index(), slot, "retired slot must never be reissued");
        assert_eq!(h2.generation(), 1, "a fresh slot starts at generation 1");
    }

    #[test]
    fn set_row_redirects_lookup() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(5);
        reg.set_row(h.index(), 2);
        assert_eq!(reg.row_of(h), Some(2));
    }

    #[test]
    fn commit_retire_is_the_deferred_tail_of_free() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(3);
        let new_gen = reg.commit_retire(h.index());
        assert_eq!(new_gen, h.generation() + 1);
        assert_eq!(reg.row_of(h), None);
        let h2 = reg.allocate(0);
        assert_eq!(h2.index(), h.index());
        assert_eq!(h2.generation(), new_gen);
    }

    #[test]
    fn commit_retire_permanently_retires_at_gen_max() {
        let mut reg = HandleRegistry::new();
        let h = reg.allocate(0);
        reg.force_generation(h.index(), u32::MAX - 1);
        assert_eq!(reg.commit_retire(h.index()), u32::MAX);
        assert_eq!(reg.retired_count(), 1);
        let h2 = reg.allocate(0);
        assert_ne!(h2.index(), h.index(), "retired slot never reissued");
    }
}
