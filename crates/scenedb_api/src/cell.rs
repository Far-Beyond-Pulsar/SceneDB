#![allow(unused_imports)]
use crate::cell_type::RegisteredCellType;
use crate::component::ComponentId;
use crate::handle::Handle;
use crate::liveness::LivenessMask;
use crate::page::ColumnDesc;
use crate::page::GenericColumn;
use crate::page::LayoutError;
use crate::page::Page;
use crate::page::PageLayout;
use crate::registry::HandleRegistry;
use crate::token::TypeToken;
use std::any::TypeId;

/// Layer 1 storage for one cell: page + liveness + handle registry, wired
/// per spec §4.4 / CONTRACTS.md C1–C3.
///
/// Column 0 is always the implicit **slot-ID column** (`u32` owning slot per
/// row) — compaction reads it to fix the slot→row table after a swap. User
/// columns are addressed by their own index space (user column i = physical
/// column i + 1).
///
/// Mutation contract (enforced by Layer 2's phase machine in M2; by
/// discipline here): `alloc`/`free` during Simulate, `compact` only at the
/// frame boundary, reads during Harvest.
pub struct CellStorage {
    #[doc(hidden)] pub page: Page,
    #[doc(hidden)] pub liveness: LivenessMask,
    #[doc(hidden)] pub registry: HandleRegistry,
    #[doc(hidden)] pub user_column_count: usize,
    /// Token id → user-column index for Pod columns, populated only via
    /// `from_cell_type`.
    #[doc(hidden)] pub token_index: Vec<(ComponentId, usize)>,
    /// Generic-column (ComponentId, TypeId) → generic-column-index mapping,
    /// also populated via `from_cell_type`.
    #[doc(hidden)] pub generic_token_index: Vec<(ComponentId, TypeId, usize)>,
    /// Row pin bitmask (M2a §5): a set bit means the row is in the
    /// pin-by-serial deferred-retirement window — excluded from compaction
    /// even though liveness already marked it dead. One bit per row, packed
    /// 64 rows per word.
    #[doc(hidden)] pub pins: Vec<u64>,
}

/// In-flight retirement record (M2a §5). Produced by `mark_pending_retire`,
/// consumed by `commit_retire` once the submission serial completes.
#[doc(hidden)] pub struct PendingRetire {
    pub slot: u32,
    pub row: u32,
    pub next_gen: u32,
}

impl CellStorage {
    /// Register a token→user-column mapping on a positionally-constructed
    /// cell so `column_for::<T>()` resolves (M2b-β: `SpatialCell` carries six
    /// same-type bounds columns that CellType's type-keyed tokens cannot
    /// express, plus one token-keyed transform column for the GPU mirror).
    /// # Aliasing hazard (audit B, GAP-2; β Task 1 review note)
    ///
    /// Both guards below are `debug_assert!`, not real checks — in a release
    /// build, `register_token_column::<T>(wrong_col)` registers a token to
    /// whatever column `wrong_col` happens to be, with NO error at
    /// registration time. `Page::assert_column`'s real `assert_eq!` on size
    /// still catches a *size* mismatch on first read, but if two distinct
    /// `Pod` types happen to share the same byte size (plausible: many
    /// 64/128-byte structs), a wrong-column registration silently
    /// reinterprets one type's bytes as another's — no panic anywhere, ever.
    ///
    /// The caller must guarantee `user_col` genuinely addresses a column of
    /// element type `T` and is not ALSO addressed positionally elsewhere
    /// (e.g. via `user_column::<U>(user_col)` for some other `U`) — this
    /// method does not and cannot verify that on its own. Today's only call
    /// site (`SpatialCell::with_transform`, `spatial.rs`) is self-consistent
    /// and safe by construction; this is a real weakening of the
    /// token-keyed-column type-safety story for any FUTURE in-crate caller,
    /// since this method is `pub(crate)` and the hole is silent. Documented,
    /// deferred, narrow blast radius today (progress.md, β Task 1 review:
    /// "register_token_column has no misuse guard against aliasing a
    /// positional column (safe at today's only call site;
    /// discipline-guarded)").
    pub fn register_token_column<T: crate::page::Pod + 'static>(&mut self, user_col: usize) {
        let id = TypeToken::of::<T>().id();
        debug_assert!(
            !self.token_index.iter().any(|(tid, _)| *tid == id),
            "token already registered on this cell"
        );
        debug_assert_eq!(
            self.page.layout().column_descs()[user_col + 1].size as usize,
            std::mem::size_of::<T>(),
            "token type size does not match the column stride"
        );
        self.token_index.push((id, user_col));
    }

    /// Typed column access by token (resolves token → user-column index).
    /// Returns None if the token isn't a column of this cell.
    pub fn column_for<T: crate::page::Pod + 'static>(&self) -> Option<&[T]> {
        let id = TypeToken::of::<T>().id();
        let idx = self
            .token_index
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, i)| *i)?;
        Some(self.user_column::<T>(idx))
    }

    /// For GPU-mirrored columns, write through `gpu::SceneGpuStore::write_transform`
    /// instead — raw writes here bypass dirty tracking and leave VRAM stale
    /// (enforced by the M2b phase machine; convention until then).
    pub fn column_for_mut<T: crate::page::Pod + 'static>(&mut self) -> Option<&mut [T]> {
        let id = TypeToken::of::<T>().id();
        let idx = self
            .token_index
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, i)| *i)?;
        Some(self.user_column_mut::<T>(idx))
    }

    /// Typed read access to a generic (non-Pod) column by type.  Returns
    /// `None` if this cell doesn't carry a column of type `T` (or if `T`
    /// is Pod — use [`column_for`] for those).
    pub fn column_for_generic<T: 'static>(&self) -> Option<&GenericColumn<T>> {
        let type_id = TypeId::of::<T>();
        let idx = self
            .generic_token_index
            .iter()
            .find(|(_, tid, _)| *tid == type_id)
            .map(|(_, _, i)| *i)?;
        self.page.generic_column::<T>(idx)
    }

    /// Typed write access to a generic (non-Pod) column by type.
    pub fn column_for_generic_mut<T: 'static>(&mut self) -> Option<&mut GenericColumn<T>> {
        let type_id = TypeId::of::<T>();
        let idx = self
            .generic_token_index
            .iter()
            .find(|(_, tid, _)| *tid == type_id)
            .map(|(_, _, i)| *i)?;
        self.page.generic_column_mut::<T>(idx)
    }

    /// Compaction that reports every `(from_row, to_row)` move so the GPU
    /// layer can mark destination rows dirty (M2a §4). Pinned rows (in-flight
    /// retirement, M2a §5) are neither swapped away nor filled into, and a
    /// pinned tail stops the pop frontier: holes behind it persist until the
    /// pin clears — `retire()` runs before `compact()` at the boundary, so
    /// steady-state pins are already drained.
    #[doc(hidden)] pub fn compact_report(&mut self, mut on_move: impl FnMut(u32, u32)) {
        let mut len = self.page.len();
        let mut row = 0u32;
        while row < len {
            if self.liveness.is_live(row) || self.is_row_pinned(row) {
                row += 1;
                continue;
            }
            // Shrink trailing dead rows first (stop at pinned rows — they
            // cannot pop). set_dead keeps the ≥len-all-dead invariant that
            // M1b's GPU liveness upload relies on.
            while len > row + 1 && !self.liveness.is_live(len - 1) && !self.is_row_pinned(len - 1) {
                len -= 1;
                self.liveness.set_dead(len);
                self.page.pop_row();
            }
            if len == row + 1 {
                // The dead row is the tail. pop_row drops it; page.len() is now
                // `row`, which equals the surviving live count (rows 0..row are all
                // live). The local `len` is dead after `break`, so we don't decrement it.
                self.page.pop_row();
                break;
            }
            let last = len - 1;
            if !self.liveness.is_live(last) {
                // `last` is pinned (the shrink loop above consumed every
                // unpinned-dead tail row). Nothing past it can move or pop
                // this frame; the hole at `row` persists until unpin.
                break;
            }
            // Swap last (live) row into the hole, column by column.
            self.swap_rows(row, last);
            // Fix the moved element's slot→row mapping.
            let moved_slot = self.page.column_slice::<u32>(0)[row as usize];
            self.registry.set_row(moved_slot, row);
            self.liveness.set_live(row);
            self.liveness.set_dead(last);
            on_move(last, row);
            len -= 1;
            self.page.pop_row();
            row += 1;
        }
    }

    pub fn user_column<T: crate::page::Pod>(&self, user_col: usize) -> &[T] {
        self.page.column_slice::<T>(user_col + 1)
    }

    /// For GPU-mirrored columns, write through `gpu::SceneGpuStore::write_transform`
    /// instead — raw writes here bypass dirty tracking and leave VRAM stale
    /// (enforced by the M2b phase machine; convention until then).
    pub fn user_column_mut<T: crate::page::Pod>(&mut self, user_col: usize) -> &mut [T] {
        self.page.column_slice_mut::<T>(user_col + 1)
    }

    pub fn rows_in_use(&self) -> u32 {
        self.page.len()
    }

    pub fn liveness(&self) -> &LivenessMask {
        &self.liveness
    }

    pub fn registry(&self) -> &HandleRegistry {
        &self.registry
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct CellStorageCellFns via (crate::boundary::api().cell_cellstorage);
    impl CellStorage {
        pub fn new(user_columns: &[ColumnDesc], capacity: u32) -> Result<CellStorage, LayoutError>;
        /// Build a cell from a registered cell type (token-keyed). Preferred over
        /// `new` for typed call sites.  Creates both Pod and generic columns.
        pub fn from_cell_type(cell_type: &RegisteredCellType, capacity: u32) -> Result<CellStorage, crate::page::LayoutError>;
        /// Return the raw backing bytes of a Pod column identified by
        /// `ComponentId`.  Only Pod columns support raw-byte access (for GPU
        /// sync); returns `None` for generic columns or unknown IDs.
        pub fn column_raw_bytes(&self, id: ComponentId) -> Option<&[u8]>;
        /// Mutable counterpart to [`Self::column_raw_bytes`] — raw byte access to
        /// a Pod column identified by `ComponentId`, for restoring replicated
        /// state directly into column memory
        /// (`crate::replication::Snapshot::restore_to_cells`). Only Pod columns
        /// support raw-byte access; returns `None` for generic columns or
        /// unknown ids.
        pub fn column_raw_bytes_mut(&mut self, id: ComponentId) -> Option<&mut [u8]>;
        /// Allocate an element: claims a row, marks it live, issues a handle.
        pub fn alloc(&mut self) -> Option<Handle>;
        /// Mark an element dead. Physical removal is deferred to `compact()`.
        /// Returns false for stale/invalid handles.
        pub fn free(&mut self, handle: Handle) -> bool;
        #[doc(hidden)]
        pub fn is_row_pinned(&self, row: u32) -> bool;
        /// Begin deferred retirement (M2a §5): liveness-dead (excluded from new
        /// harvests) and pinned (excluded from compaction), but the registry is
        /// untouched — the handle intentionally still resolves by row during the
        /// in-flight window. None for stale handles or already-pending rows.
        #[doc(hidden)]
        pub fn mark_pending_retire(&mut self, handle: Handle) -> Option<PendingRetire>;
        /// Frame-boundary swap-and-pop compaction (spec §4.4). Public form of
        /// [`compact_report`] without move observation.
        ///
        /// For cells mirrored by a `gpu::SceneGpuStore`, call `SceneGpuStore::compact_all`
        /// instead — direct compaction skips dirty-marking of moved rows.
        pub fn compact(&mut self);
        /// Byte-wise swap of two rows across every physical column and every
        /// generic column.
        #[doc(hidden)]
        pub fn swap_rows(&mut self, a: u32, b: u32);
        pub fn row_of(&self, handle: Handle) -> Option<u32>;
        pub fn live_count(&self) -> u32;
    }
}
