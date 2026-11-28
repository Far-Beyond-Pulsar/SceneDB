#[allow(unused_imports)]
pub use pulsar_scenedb::cell::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::cell_type::RegisteredCellType;
use crate::component::ComponentId;
use crate::handle::Handle;
use crate::liveness::LivenessMask;
use crate::page::{ColumnDesc, GenericColumn, LayoutError, Page, PageLayout};
use crate::registry::HandleRegistry;
use crate::token::TypeToken;
use std::any::TypeId;





pub(crate) trait CellStorageCellImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(user_columns: &[ColumnDesc], capacity: u32) -> Result<Self, LayoutError>;
    #[allow(dead_code, clippy::all)]
    fn imp_from_cell_type(cell_type: &RegisteredCellType, capacity: u32) -> Result<Self, crate::page::LayoutError>;
    #[allow(dead_code, clippy::all)]
    fn imp_column_raw_bytes(&self, id: ComponentId) -> Option<&[u8]>;
    #[allow(dead_code, clippy::all)]
    fn imp_column_raw_bytes_mut(&mut self, id: ComponentId) -> Option<&mut [u8]>;
    #[allow(dead_code, clippy::all)]
    fn slot_column(&self) -> &[u32];
    #[allow(dead_code, clippy::all)]
    fn imp_alloc(&mut self) -> Option<Handle>;
    #[allow(dead_code, clippy::all)]
    fn imp_free(&mut self, handle: Handle) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_is_row_pinned(&self, row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn pin_row(&mut self, row: u32);
    #[allow(dead_code, clippy::all)]
    fn unpin_row(&mut self, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_mark_pending_retire(&mut self, handle: Handle) -> Option<PendingRetire>;
    #[allow(dead_code, clippy::all)]
    fn commit_retire(&mut self, pending: PendingRetire);
    #[allow(dead_code, clippy::all)]
    fn imp_compact(&mut self);
    #[allow(dead_code, clippy::all)]
    fn imp_swap_rows(&mut self, a: u32, b: u32);
    #[allow(dead_code, clippy::all)]
    fn column_size(&self, col: usize) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_row_of(&self, handle: Handle) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn token_index_slice(&self) -> &[(ComponentId, usize)];
    #[allow(dead_code, clippy::all)]
    fn generic_token_index_slice(&self) -> &[(ComponentId, TypeId, usize)];
    #[allow(dead_code, clippy::all)]
    fn user_column_count(&self) -> usize;
    #[allow(dead_code, clippy::all)]
    fn capacity(&self) -> u32;
    #[allow(dead_code, clippy::all)]
    fn column_size_pub(&self, col: usize) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_live_count(&self) -> u32;
}

impl CellStorageCellImpl for CellStorage {
     fn imp_new(user_columns: &[ColumnDesc], capacity: u32) -> Result<Self, LayoutError> {
        let mut columns = Vec::with_capacity(user_columns.len() + 1);
        columns.push(ColumnDesc::of::<u32>()); // slot-ID column
        columns.extend_from_slice(user_columns);
        let layout = PageLayout::imp_new(&columns, capacity)?;
        Ok(Self {
            page: Page::imp_new(&layout),
            liveness: LivenessMask::imp_new(capacity),
            registry: HandleRegistry::imp_new(),
            user_column_count: user_columns.len(),
            token_index: Vec::new(),
            generic_token_index: Vec::new(),
            pins: vec![0u64; capacity.div_ceil(64) as usize],
        })
    }

    /// Build a cell from a registered cell type (token-keyed). Preferred over
    /// `new` for typed call sites.  Creates both Pod and generic columns.
     fn imp_from_cell_type(
        cell_type: &RegisteredCellType,
        capacity: u32,
    ) -> Result<Self, crate::page::LayoutError> {
        let descs = cell_type.imp_user_descs();
        let mut storage = Self::imp_new(&descs, capacity)?;
        storage.token_index = cell_type
            .imp_token_ids()
            .into_iter()
            .enumerate()
            .map(|(idx, id)| (id, idx))
            .collect();
        // Build generic columns from the registered cell type.
        for (gen_idx, entry) in cell_type.generic_entries.iter().enumerate() {
            let col = (entry.construct)(capacity);
            storage.page.push_generic_column(col);
            storage.generic_token_index.push((entry.component_id, entry.type_id, gen_idx));
        }
        Ok(storage)
    }

    /// Return the raw backing bytes of a Pod column identified by
    /// `ComponentId`.  Only Pod columns support raw-byte access (for GPU
    /// sync); returns `None` for generic columns or unknown IDs.
     fn imp_column_raw_bytes(&self, id: ComponentId) -> Option<&[u8]> {
        let idx = self
            .token_index
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, i)| *i)?;
        let rows = self.page.len();
        Some(self.page.imp_column_raw_bytes(idx + 1, rows))
    }

    /// Mutable counterpart to [`Self::column_raw_bytes`] — raw byte access to
    /// a Pod column identified by `ComponentId`, for restoring replicated
    /// state directly into column memory
    /// (`crate::replication::Snapshot::restore_to_cells`). Only Pod columns
    /// support raw-byte access; returns `None` for generic columns or
    /// unknown ids.
     fn imp_column_raw_bytes_mut(&mut self, id: ComponentId) -> Option<&mut [u8]> {
        let idx = self
            .token_index
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, i)| *i)?;
        let rows = self.page.len();
        Some(self.page.column_raw_bytes_mut(idx + 1, rows))
    }

    /// Physical column 0 — the slot-ID column (one owning slot per row).
    /// Read by the GPU layer to maintain the row-indexed global-slot mirror
    /// (design Rev 2 §2; C6 GPU handle validation).
     fn slot_column(&self) -> &[u32] {
        self.page.column_slice::<u32>(0)
    }

    /// Allocate an element: claims a row, marks it live, issues a handle.
     fn imp_alloc(&mut self) -> Option<Handle> {
        let row = self.page.imp_push_row()?;
        let handle = self.registry.imp_allocate(row);
        self.page.column_slice_mut::<u32>(0)[row as usize] = handle.index();
        self.liveness.imp_set_live(row);
        Some(handle)
    }

    /// Mark an element dead. Physical removal is deferred to `compact()`.
    /// Returns false for stale/invalid handles.
     fn imp_free(&mut self, handle: Handle) -> bool {
        let Some(row) = self.registry.imp_row_of(handle) else {
            return false;
        };
        debug_assert!(
            !self.imp_is_row_pinned(row),
            "free() on a pending-retire row — use the deferred path end-to-end"
        );
        self.liveness.imp_set_dead(row);
        self.registry.imp_free(handle)
    }

    #[inline]
     fn imp_is_row_pinned(&self, row: u32) -> bool {
        self.pins[(row / 64) as usize] & (1u64 << (row % 64)) != 0
    }

    fn pin_row(&mut self, row: u32) {
        self.pins[(row / 64) as usize] |= 1u64 << (row % 64);
    }

    fn unpin_row(&mut self, row: u32) {
        self.pins[(row / 64) as usize] &= !(1u64 << (row % 64));
    }

    /// Begin deferred retirement (M2a §5): liveness-dead (excluded from new
    /// harvests) and pinned (excluded from compaction), but the registry is
    /// untouched — the handle intentionally still resolves by row during the
    /// in-flight window. None for stale handles or already-pending rows.
     fn imp_mark_pending_retire(&mut self, handle: Handle) -> Option<PendingRetire> {
        let row = self.registry.imp_row_of(handle)?;
        if self.imp_is_row_pinned(row) {
            return None;
        }
        self.liveness.imp_set_dead(row);
        self.pin_row(row);
        Some(PendingRetire {
            slot: handle.index(),
            row,
            next_gen: handle.generation() + 1,
        })
    }

    /// Complete deferred retirement: unpin the row (compactable) and run the
    /// registry tail (generation bump + slot pooling). The caller must have
    /// written `pending.next_gen` to the VRAM generation buffer FIRST (C6).
     fn commit_retire(&mut self, pending: PendingRetire) {
        self.unpin_row(pending.row);
        let new_gen = self.registry.commit_retire(pending.slot);
        debug_assert_eq!(
            new_gen, pending.next_gen,
            "generation drift between mark and commit"
        );
    }

    /// Frame-boundary swap-and-pop compaction (spec §4.4). Public form of
    /// [`compact_report`] without move observation.
    ///
    /// For cells mirrored by a `gpu::SceneGpuStore`, call `SceneGpuStore::compact_all`
    /// instead — direct compaction skips dirty-marking of moved rows.
     fn imp_compact(&mut self) {
        self.compact_report(|_, _| {});
    }

    /// Byte-wise swap of two rows across every physical column and every
    /// generic column.
    fn imp_swap_rows(&mut self, a: u32, b: u32) {
        for col in 0..self.user_column_count + 1 {
            let desc_size = self.column_size(col);
            let base = self.page.imp_column_ptr_mut(col);
            // SAFETY: rows a, b < capacity; regions are disjoint (a != b)
            // and within the column span.
            unsafe {
                std::ptr::swap_nonoverlapping(
                    base.add(a as usize * desc_size),
                    base.add(b as usize * desc_size),
                    desc_size,
                );
            }
        }
        // Swap generic column entries.
        for gc in self.page.generic_columns_mut() {
            gc.swap(a, b);
        }
    }

    fn column_size(&self, col: usize) -> usize {
        self.page.layout().column_descs()[col].size as usize
    }

    #[inline]
     fn imp_row_of(&self, handle: Handle) -> Option<u32> {
        self.registry.imp_row_of(handle)
    }

    /// Access the token→user-column index (telemetry).
     fn token_index_slice(&self) -> &[(ComponentId, usize)] {
        &self.token_index
    }

    /// Access the generic-column index (telemetry).
     fn generic_token_index_slice(&self) -> &[(ComponentId, TypeId, usize)] {
        &self.generic_token_index
    }

    /// Number of user columns (telemetry).
     fn user_column_count(&self) -> usize {
        self.user_column_count
    }

    /// Column capacity (telemetry).
     fn capacity(&self) -> u32 {
        self.page.layout().capacity()
    }

    /// Element size of a physical column (telemetry).
     fn column_size_pub(&self, col: usize) -> usize {
        self.column_size(col)
    }

     fn imp_live_count(&self) -> u32 {
        self.liveness.imp_live_count()
    }

}

pub(crate) const API_CELL_CELLSTORAGE: pulsar_scenedb::cell::CellStorageCellFns = pulsar_scenedb::cell::CellStorageCellFns {
    new: <CellStorage as CellStorageCellImpl>::imp_new,
    from_cell_type: <CellStorage as CellStorageCellImpl>::imp_from_cell_type,
    column_raw_bytes: <CellStorage as CellStorageCellImpl>::imp_column_raw_bytes,
    column_raw_bytes_mut: <CellStorage as CellStorageCellImpl>::imp_column_raw_bytes_mut,
    alloc: <CellStorage as CellStorageCellImpl>::imp_alloc,
    free: <CellStorage as CellStorageCellImpl>::imp_free,
    is_row_pinned: <CellStorage as CellStorageCellImpl>::imp_is_row_pinned,
    mark_pending_retire: <CellStorage as CellStorageCellImpl>::imp_mark_pending_retire,
    compact: <CellStorage as CellStorageCellImpl>::imp_compact,
    swap_rows: <CellStorage as CellStorageCellImpl>::imp_swap_rows,
    row_of: <CellStorage as CellStorageCellImpl>::imp_row_of,
    live_count: <CellStorage as CellStorageCellImpl>::imp_live_count,
};


#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::ColumnDesc;

    /// One user column: f32 "x position" (column index 1; column 0 is the
    /// implicit slot-ID column).
    fn cell() -> CellStorage {
        CellStorage::new(&[ColumnDesc::of::<f32>()], 256).unwrap()
    }

    #[test]
    fn alloc_writes_and_reads_through_handle() {
        let mut c = cell();
        let h = c.alloc().unwrap();
        let row = c.row_of(h).unwrap();
        c.user_column_mut::<f32>(0)[row as usize] = 7.5;
        assert_eq!(c.user_column::<f32>(0)[row as usize], 7.5);
    }

    #[test]
    fn free_is_deferred_until_compact() {
        let mut c = cell();
        let h = c.alloc().unwrap();
        assert_eq!(c.live_count(), 1);
        assert!(c.free(h));
        // Row still physically present (deferred), but handle is dead and
        // the element no longer counts as live.
        assert_eq!(c.live_count(), 0);
        assert_eq!(c.row_of(h), None);
        assert_eq!(c.rows_in_use(), 1, "physical removal deferred");
        c.compact();
        assert_eq!(c.rows_in_use(), 0);
    }

    #[test]
    fn handles_survive_compaction_rows_do_not() {
        let mut c = cell();
        let ha = c.alloc().unwrap();
        let hb = c.alloc().unwrap();
        let hc = c.alloc().unwrap();
        // Write distinct values keyed by handle.
        for (h, v) in [(ha, 1.0f32), (hb, 2.0), (hc, 3.0)] {
            let row = c.row_of(h).unwrap() as usize;
            c.user_column_mut::<f32>(0)[row] = v;
        }
        let hb_row_before = c.row_of(hb).unwrap();
        c.free(hb);
        c.compact(); // swap-and-pop: hc moves into hb's old row
        // hc's handle still resolves to hc's data:
        let hc_row = c.row_of(hc).unwrap();
        assert_eq!(c.user_column::<f32>(0)[hc_row as usize], 3.0);
        // and it moved into the vacated row:
        assert_eq!(hc_row, hb_row_before, "swap-and-pop fills the hole");
        // ha untouched:
        let ha_row = c.row_of(ha).unwrap();
        assert_eq!(c.user_column::<f32>(0)[ha_row as usize], 1.0);
        assert_eq!(c.rows_in_use(), 2);
    }

    #[test]
    fn alloc_after_compact_reuses_rows_and_slots() {
        let mut c = cell();
        let h1 = c.alloc().unwrap();
        c.free(h1);
        c.compact();
        let h2 = c.alloc().unwrap();
        assert_eq!(h2.index(), h1.index(), "slot recycled");
        assert!(h2.generation() > h1.generation());
        assert_eq!(c.row_of(h2), Some(0), "row 0 reused");
        assert_eq!(c.row_of(h1), None, "old handle stays dead");
    }

    #[test]
    fn full_cell_returns_none() {
        let mut c = CellStorage::new(&[ColumnDesc::of::<f32>()], 1).unwrap();
        assert!(c.alloc().is_some());
        assert!(c.alloc().is_none());
    }

    #[test]
    fn compact_handles_multiple_holes_including_tail() {
        let mut c = cell();
        let hs: Vec<_> = (0..6).map(|_| c.alloc().unwrap()).collect();
        for (i, &h) in hs.iter().enumerate() {
            let row = c.row_of(h).unwrap() as usize;
            c.user_column_mut::<f32>(0)[row] = i as f32;
        }
        // Kill rows 1, 3, and the tail row 5.
        c.free(hs[1]);
        c.free(hs[3]);
        c.free(hs[5]);
        c.compact();
        assert_eq!(c.rows_in_use(), 3);
        for &(i, h) in &[(0usize, hs[0]), (2, hs[2]), (4, hs[4])] {
            let row = c.row_of(h).unwrap() as usize;
            assert_eq!(c.user_column::<f32>(0)[row], i as f32, "survivor {i} intact");
        }
        for &h in &[hs[1], hs[3], hs[5]] {
            assert_eq!(c.row_of(h), None);
        }
    }

    #[test]
    fn pending_retire_keeps_handle_resolvable_but_not_live() {
        let mut c = cell();
        let h = c.alloc().unwrap();
        let p = c.mark_pending_retire(h).unwrap();
        assert_eq!(p.slot, h.index());
        assert_eq!(p.next_gen, h.generation() + 1);
        // In-flight window: row still resolvable (GPU's last harvest is valid)…
        assert_eq!(c.row_of(h), Some(p.row));
        assert!(c.is_row_pinned(p.row));
        // …but excluded from liveness (won't appear in new harvests).
        assert_eq!(c.live_count(), 0);
        // Double-mark is rejected.
        assert!(c.mark_pending_retire(h).is_none());
    }

    #[test]
    fn commit_retire_rejects_stale_handle_and_recycles_slot() {
        let mut c = cell();
        let h = c.alloc().unwrap();
        let p = c.mark_pending_retire(h).unwrap();
        let row = p.row;
        c.commit_retire(p);
        assert!(!c.is_row_pinned(row));
        assert_eq!(c.row_of(h), None, "stale after commit");
        let h2 = c.alloc().unwrap();
        assert_eq!(h2.index(), h.index(), "slot recycled only after commit");
        assert_eq!(h2.generation(), h.generation() + 1);
    }

    #[test]
    fn compact_reports_moves() {
        let mut c = cell();
        let hs: Vec<_> = (0..4).map(|_| c.alloc().unwrap()).collect();
        c.free(hs[1]);
        let mut moves = Vec::new();
        c.compact_report(|from, to| moves.push((from, to)));
        assert_eq!(moves, vec![(3, 1)], "last live row fills the hole");
        assert_eq!(c.rows_in_use(), 3);
    }

    #[test]
    fn pinned_row_survives_compaction_in_place() {
        let mut c = cell();
        let ha = c.alloc().unwrap();
        let hb = c.alloc().unwrap();
        let hc = c.alloc().unwrap();
        let row_b = c.row_of(hb).unwrap();
        let p = c.mark_pending_retire(hb).unwrap(); // dead but pinned
        c.free(ha); // dead, unpinned → compactable hole at row 0
        c.compact();
        // Physical survival: hc (moved into row 0) + pinned hb = 2 rows. A
        // pin-ignoring compaction would tail-pop hb's row without touching
        // the registry mapping, so row_of alone cannot catch that.
        assert_eq!(c.rows_in_use(), 2, "pinned row physically survives compaction");
        // Pinned row untouched at its original index; its bytes are preserved.
        assert!(c.is_row_pinned(row_b));
        assert_eq!(c.row_of(hb), Some(row_b), "pinned row not moved");
        // hc filled ha's hole:
        assert_eq!(c.row_of(hc), Some(0));
        // After commit, a second compact reclaims the row.
        c.commit_retire(p);
        c.compact();
        assert_eq!(c.rows_in_use(), 1);
    }

    #[test]
    fn pinned_tail_blocks_pop_leaving_hole() {
        let mut c = cell();
        let ha = c.alloc().unwrap();
        let hb = c.alloc().unwrap(); // tail row 1
        let _p = c.mark_pending_retire(hb).unwrap(); // pinned tail
        c.free(ha); // hole at row 0
        c.compact();
        // Neither the pinned tail nor the hole can move this frame.
        assert_eq!(c.rows_in_use(), 2, "hole persists behind a pinned tail");
    }

    #[test]
    fn token_keyed_column_access() {
        use crate::cell_type::CellType;
        use crate::token::TypeToken;
        let ct = CellType::new("xy")
            .with(TypeToken::of::<f32>())
            .build()
            .unwrap();
        let mut c = CellStorage::from_cell_type(&ct, 16).unwrap();
        let h = c.alloc().unwrap();
        let row = c.row_of(h).unwrap() as usize;
        c.column_for_mut::<f32>().unwrap()[row] = 9.0;
        assert_eq!(c.column_for::<f32>().unwrap()[row], 9.0);
        // u64 is not a user column of this cell type → None.
        assert!(c.column_for::<u64>().is_none());
    }
}
