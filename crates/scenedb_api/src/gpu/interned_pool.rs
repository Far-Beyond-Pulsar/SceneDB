//! Content-addressed, reference-counted sharing for `Vec<T>`-typed `#[gpu]`
//! fields (design goal: "Arc-semantics asset sharing inside SceneDB" —
//! Pulsar-Native#632). This is the actual dedup mechanism: ten components
//! all naming the same mesh asset must upload and retain that geometry
//! ONCE, not once per component, and free it the instant the last one stops
//! referencing it.
//!
//! # Why this wraps [`VarLenGpuPool`] instead of replacing it
//!
//! [`VarLenGpuPool<T>`] already solves "a growable, suballocated GPU buffer
//! shared across many rows, freeing and reusing space as rows come and go"
//! — the byte-range allocator ([`super::freelist::RangeList`]) and the
//! grow-and-copy backing buffer ([`super::dynamic_buffer::DynamicGpuBuffer`])
//! are exactly the mechanics an interning layer needs too. The ONLY thing
//! missing is keying allocations by CONTENT IDENTITY instead of by row, so
//! this module adds that as a thin layer on top: [`InternedVarLenPool<T>`]
//! owns a `VarLenGpuPool<T>` unchanged and adds an id → allocation intern
//! table plus a per-row "what id is resident here" shadow. Every actual
//! byte of storage still flows through the pool's own proven
//! alloc/write/free path — this module never touches a `wgpu::Buffer`
//! directly.
//!
//! # Contract
//!
//! - **Identity source**: a value's [`crate::handle_ledger::ContentAddressed::
//!   content_id`]. Semantic identity is owned by downstream implementors
//!   (asset wrapper types like Pulsar-Native's `MeshAssetPath`) -- this
//!   module still never PARSES any domain format. One mechanical exception
//!   now lives beside it (`gpu::placement::structural_content_id`): a
//!   byte-fold over a row's own reference list, used when a Heavy-placement
//!   field has no explicit content_id sibling to source identity from -- see
//!   that fn's doc for why it is STRUCTURAL equality, not semantic identity.
//!   [`HandleId::ZERO`] opts a row out of interning entirely (falls back to
//!   a private, unshared allocation for that write -- the zero-value
//!   convention, extended to this feature).
//! - **First writer wins**: the FIRST `upsert_row` call for a given id
//!   allocates and uploads; every subsequent call for the SAME id, from any
//!   row, is a refcount bump and a byte-for-byte no-op upload. This crate
//!   never re-uploads to "fix" a later writer's differing bytes.
//! - **Collision policy**: a later `upsert_row` for an id ALREADY interned,
//!   whose bytes hash to a different [`fingerprint`] than what's on file,
//!   is a same-id-different-bytes collision — first-writer-wins holds (the
//!   ORIGINAL resident bytes are never touched), and a `tracing::warn!`
//!   fires exactly once per id (never once per occurrence — a caller stuck
//!   in a bug loop must not flood logs). This is a defensive backstop, not
//!   a normal-path feature: legitimate content-addressed ids are expected
//!   to change whenever bytes do (see `ContentAddressed`'s own doc), so a
//!   collision here means an upstream id-computation bug, not a supported
//!   "update in place" workflow — there is no update-in-place API, on
//!   purpose (never silently alias old readers onto new bytes).
//! - **Patching** ([`InternedVarLenPool::set_patchable`], `#[gpu(patch)]`):
//!   when a row moves to a new id and was the only holder of its old one, the
//!   new content is written over the old range, [`PATCH_BLOCK_BYTES`] blocks
//!   that differ only. Nothing else named the old id, so no reader is aliased
//!   onto new bytes; the old id stops resolving. A content that does not fit
//!   gets a new range with room to grow. The writer says nothing about what
//!   changed: a hash per block is kept, not the bytes.
//! - **Deterministic drop**: refcount 1→0 frees the range to the underlying
//!   pool inside whichever `upsert_row`/`release_row` call caused it, and the
//!   id stops resolving at once. When the range can be written again is the
//!   pool's rule (`var_len_pool`, "When a freed range can be written again"):
//!   at once, or after the store's next flush when the uploaded handle tables
//!   may still name it.
//! - **Generation guard, presence-based**: [`InternedVarLenPool::resolve`]
//!   returns `None` once an id's refcount reaches zero. `HandleId`s are
//!   never reassigned to different content in this design (see the
//!   collision policy above), so "is this id still resident" is a complete
//!   staleness check on its own — no wrapping generation counter needed on
//!   top of it (contrast `gpu::generation`'s slot-reuse guard, which exists
//!   specifically because ITS keys — GPU slot indices — legitimately DO get
//!   reassigned to different content over a `World`'s lifetime; content ids
//!   structurally never do).
//!
//! # What is NOT covered (deliberately)
//!
//! No knowledge of what `T` represents (a vertex, an index, anything else)
//! — this module compares opaque [`HandleId`]s and moves opaque `T` bytes,
//! nothing more. No cross-pool coordination: `StaticMeshComponent`'s
//! `vertices`/`indices` fields intern into TWO separate
//! `InternedVarLenPool`s (one per buffer key, same as the plain var-len
//! path already splits vertex/index storage) that happen to be keyed by the
//! same content id — this module has no notion that they're "the same
//! asset", and doesn't need one; each pool's own refcount is independently
//! correct.

#![allow(unused_imports)]
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::gpu::tier::TierAuditKey;
use crate::gpu::tier::TierAuditRecord;
use crate::gpu::tier::TierEngine;
use crate::gpu::tier::TieredInternedHooks;
use crate::gpu::tier::StaticSnapshot;
use crate::gpu::dynamic_buffer::elem_align;
use crate::gpu::dynamic_buffer::CapacityError;
use crate::gpu::var_len_pool::VarLenGpuPool;
use crate::gpu::VarLenHandle;
use crate::handle_ledger::HandleId;
use crate::page::Pod;

/// One interned id's bookkeeping: where its bytes live in the underlying
/// pool, how many rows currently reference it, and a cheap fingerprint of
/// what was actually uploaded (for the collision diagnostic — see the
/// module doc's "Collision policy"; NOT a retained copy of the payload
/// itself, matching `GeometryArena`'s "no CPU copy" precedent).
///
/// The `residency` field is #61 §1's per-id tier metadata — the STATIC
/// class record. It is deliberately metadata-ONLY (`StaticResidency`): a
/// static entry never moves at runtime, so the tier engine owns no data
/// plane for it, and this pool's ordinary upload/free behavior is
/// byte-for-byte what it was before tiering existed (the hard regression
/// gate of #61 §2). See that type's doc for the exact semantics.
#[doc(hidden)] pub struct InternEntry {
    #[doc(hidden)] pub range: VarLenHandle,
    #[doc(hidden)] pub refcount: u64,
    #[doc(hidden)] pub fingerprint: u64,
    /// Address and length of the slice whose bytes `fingerprint` describes.
    /// Writers of one content id share one allocation (an `Arc`'d asset
    /// payload), so a hit whose slice is this very slice is the same bytes
    /// and needs no hash: hashing a whole mesh once per instance cost
    /// milliseconds an instance when a level's instances were replayed into
    /// a mirror.
    #[doc(hidden)] pub source: (usize, usize),
    #[doc(hidden)] pub residency: StaticResidency,
    /// Kept for a patchable pool's entries only: see [`PatchState`].
    #[doc(hidden)]
    pub patch: Option<PatchState>,
}

/// What a later content may be written over an entry with.
#[doc(hidden)]
pub struct PatchState {
    /// Elements the range holds, its `count` included: the pool gets all of
    /// them back when the entry goes.
    #[doc(hidden)]
    pub reserved: u32,
    /// A hash of each block of the resident bytes.
    #[doc(hidden)]
    pub blocks: Vec<u64>,
}

/// The size of the blocks a patch compares and writes.
pub const PATCH_BLOCK_BYTES: usize = 1024;

/// Elements in one patch block: about [`PATCH_BLOCK_BYTES`], and a multiple of
/// what keeps a write at its start 4-byte aligned.
fn patch_block<T>() -> usize {
    (PATCH_BLOCK_BYTES / std::mem::size_of::<T>().max(1))
        .max(1)
        .next_multiple_of(elem_align::<T>() as usize)
}

fn block_hashes<T: Pod>(data: &[T]) -> Vec<u64> {
    data.chunks(patch_block::<T>()).map(fingerprint).collect()
}

/// Where `data` lives, as [`InternEntry::source`] keeps it.
pub(crate) fn source_of<T: Pod>(data: &[T]) -> (usize, usize) {
    (data.as_ptr() as usize, data.len())
}

/// STATIC-class residency record (#61 §2): promote-once-at-intern, pinned
/// while referenced, demote only at drop-to-zero. Concretely:
///
/// - `tier` freezes at [`super::tier::Tier::Ram`] — the approved write
///   landing zone. The ordinary mirror upload that accompanies the intern
///   is today's pre-existing behavior, not a tier-engine placement; the
///   record answers "what does the tier system consider authoritative",
///   which for a never-moving asset is its write-time state.
/// - `pinned` is implicit in EXISTENCE: an entry exists exactly while its
///   refcount is above zero, so every live record is pinned by
///   construction and LRU eviction can never select it (it isn't in any
///   dynamic candidate set to begin with). Demotion requests error loudly
///   ([`super::tier::TierError::Pinned`]).
/// - At drop-to-zero the whole entry (record included) is removed by the
///   same deterministic free #632 shipped — nothing extra to do, nothing
///   to leak.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)] pub struct StaticResidency {
    pub tier: super::tier::Tier,
    pub last_use: u64,
}

#[derive(Default)]
#[doc(hidden)] pub struct InternState {
    #[doc(hidden)] pub entries: HashMap<HandleId, InternEntry>,
    /// `entity.index()` -> the content id currently resident at that row
    /// (`HandleId::ZERO` = "not interned" -- see `private_by_row` below for
    /// what that row actually holds instead). Grown lazily, exactly like
    /// every other row-indexed CPU shadow in this crate (`GenerationMirror`'s
    /// `gpu_mirrored_rows`, `DirtyTrackedSceneBuffer`'s shadow column).
    #[doc(hidden)] pub id_by_row: Vec<HandleId>,
    /// A row whose content id is `HandleId::ZERO` (no identity available --
    /// e.g. no project path to resolve against, or a genuinely-empty
    /// `mesh_asset`) still needs its data written SOMEWHERE if `data` is
    /// non-empty: zero means "not shareable", not "discard this write".
    /// Such a row gets an ordinary PRIVATE allocation from the same
    /// underlying pool, tracked here by row instead of by id (zero is not a
    /// usable map key -- every private row would collide on it). Meaningful
    /// only where the corresponding `id_by_row` entry is zero; a row that
    /// currently holds an interned id has `VarLenHandle::default()` here.
    #[doc(hidden)] pub private_by_row: Vec<VarLenHandle>,
    /// Ids that have already fired the collision diagnostic — see the
    /// module doc. Never shrinks; see `HandleCounts::warned_underflow`'s
    /// doc for the identical "not worth the complexity" reasoning.
    #[doc(hidden)] pub warned_collision: HashSet<HandleId>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct InternStateGpuInternedPoolFns via (crate::boundary::api().gpu_interned_pool_internstate);
    impl InternState {
        #[doc(hidden)]
        pub fn id_at_row(&self, row: usize) -> HandleId;
        #[doc(hidden)]
        pub fn private_at_row(&self, row: usize) -> VarLenHandle;
        /// Sets both shadows for `row` together — always called as a pair (see
        /// `upsert_row`/`release_row`), so the two Vecs never drift out of
        /// length-sync with each other.
        #[doc(hidden)]
        pub fn set_row(&mut self, row: usize, id: HandleId, private: VarLenHandle);
    }
}

/// Content-addressed wrapper over a [`VarLenGpuPool<T>`] — see the module
/// doc. One instance per (struct, field) buffer key, exactly like the plain
/// pool it wraps; registered via
/// [`super::SceneGpuStore::register_interned_var_len_gpu_pool`].
pub struct InternedVarLenPool<T: Pod> {
    #[doc(hidden)] pub pool: Arc<VarLenGpuPool<T>>,
    #[doc(hidden)] pub state: RwLock<InternState>,
    /// Tier engine hookup — `None` for standalone constructions (unit
    /// tests, non-store callers); the store's registration path attaches
    /// it. `None` only means tier verbs route nowhere and residency stamps
    /// use the epoch default; intern/dedup/free behavior is IDENTICAL.
    #[doc(hidden)] pub engine: RwLock<Option<(Arc<TierEngine>, super::BufferKey)>>,
    #[doc(hidden)] pub patchable: AtomicBool,
    /// Bytes this pool has written for row and lease content.
    #[doc(hidden)]
    pub uploaded: AtomicU64,
}

/// Cheap, non-cryptographic fingerprint of a `Pod` slice's bytes — good
/// enough to catch "these two uploads under the same id clearly aren't the
/// same content" (the collision diagnostic), not a security property. Reuses
/// `ahash` (already a workspace dependency, see `AHashMap`'s use elsewhere
/// in this crate) rather than adding a new hashing dependency for a
/// diagnostic-only check.
#[doc(hidden)] pub fn fingerprint<T: Pod>(data: &[T]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = ahash::AHasher::default();
    super::as_bytes(data).hash(&mut hasher);
    hasher.finish()
}

impl<T: Pod + Send + Sync + 'static> InternedVarLenPool<T> {
    pub fn new(pool: Arc<VarLenGpuPool<T>>) -> Self {
        Self {
            pool,
            state: RwLock::new(InternState::default()),
            engine: RwLock::new(None),
            patchable: AtomicBool::new(false),
            uploaded: AtomicU64::new(0),
        }
    }

    /// Lets a row's new content be written over its old one, changed blocks
    /// only (see the module doc's "Patching"). Costs a hash per block of each
    /// content. No effect on a device-shared pool.
    pub fn set_patchable(&self) {
        self.patchable.store(true, Ordering::Relaxed);
    }

    fn patches(&self) -> bool {
        self.pool.shared.is_none() && self.patchable.load(Ordering::Relaxed)
    }

    /// Bytes written so far for this pool's content (padding not counted).
    pub fn uploaded_bytes(&self) -> u64 {
        self.uploaded.load(Ordering::Relaxed)
    }

    fn note_upload(&self, elements: usize) {
        self.uploaded.fetch_add(
            (elements * std::mem::size_of::<T>()) as u64,
            Ordering::Relaxed,
        );
    }

    /// Writes `data`, named `new_id`, over the content `old_id` that only the
    /// calling row holds. `None`, with nothing changed, when that is not so or
    /// it does not fit.
    fn patch_locked(
        &self,
        state: &mut InternState,
        queue: &wgpu::Queue,
        old_id: HandleId,
        new_id: HandleId,
        data: &[T],
    ) -> Option<VarLenHandle> {
        if !self.patches() || data.is_empty() || state.entries.contains_key(&new_id) {
            return None;
        }
        let fits = state.entries.get(&old_id).is_some_and(|entry| {
            entry.refcount == 1
                && entry
                    .patch
                    .as_ref()
                    .is_some_and(|p| data.len() <= p.reserved as usize)
        });
        if !fits {
            return None;
        }
        let mut entry = state.entries.remove(&old_id)?;
        let patch = entry.patch.as_mut()?;
        let block = patch_block::<T>();
        let blocks = block_hashes(data);
        let changed = |i: usize| patch.blocks.get(i) != Some(&blocks[i]);
        let mut i = 0;
        while i < blocks.len() {
            if !changed(i) {
                i += 1;
                continue;
            }
            // Neighbouring changed blocks go in one write.
            let first = i;
            while i < blocks.len() && changed(i) {
                i += 1;
            }
            let (start, end) = (first * block, (i * block).min(data.len()));
            self.pool
                .write_at_offset(queue, entry.range.offset + start as u32, &data[start..end]);
            self.note_upload(end - start);
        }
        patch.blocks = blocks;
        entry.range.count = data.len() as u32;
        entry.fingerprint = fingerprint(data);
        entry.source = source_of(data);
        let range = entry.range;
        state.entries.insert(new_id, entry);
        Some(range)
    }

    /// Attaches the tier engine (the store's registration path calls this;
    /// see the field doc). Registration-time only.
    #[doc(hidden)] pub fn set_tier_participation(&self, engine: Arc<TierEngine>, key: super::BufferKey) {
        *self.engine.write().expect("InternedVarLenPool engine lock poisoned") = Some((engine, key));
    }

    /// The underlying plain pool — for buffer-binding call sites that only
    /// need the `wgpu::Buffer` (e.g. Helio binding shared geometry directly
    /// as a vertex/index buffer), unaware of and unaffected by interning.
    pub fn underlying(&self) -> &Arc<VarLenGpuPool<T>> {
        &self.pool
    }

    /// Whether `row` references `id` already, so [`Self::upsert_row`] with it
    /// changes neither the pool nor the row's range.
    #[doc(hidden)] pub fn row_shows(&self, row: u32, id: HandleId) -> bool {
        let state = self.state.read().expect("InternedVarLenPool lock poisoned");
        !id.is_zero() && state.id_at_row(row as usize) == id
    }

    /// Write `row`'s content: `new_id` is the value's current
    /// `ContentAddressed::content_id()`. Returns the [`VarLenHandle`] to
    /// store in the row-indexed handle-table column — the SAME shared
    /// `{offset, count}` for every row currently referencing `new_id`, so
    /// existing row-indexed readers (e.g. the derive's `..._gpu_handle`
    /// accessors) see the dedup transparently, with no API change on their
    /// side.
    ///
    /// - `new_id == HandleId::ZERO`: NOT shareable, but `data` still gets
    ///   written if non-empty — zero means "no identity available" (an
    ///   unresolvable `mesh_asset`, no project path to resolve against,
    ///   etc.), not "discard this write". Falls back to an ordinary
    ///   PRIVATE, per-row allocation via the underlying pool's own
    ///   free-then-write cycle — exactly what a plain (non-interned)
    ///   `Vec<T>` `#[gpu]` field already does, so a row that can't supply
    ///   an id never silently loses its data. If the row previously held
    ///   an INTERNED id, that gets released first (switching from shared to
    ///   private).
    /// - `new_id` unchanged and nonzero: true no-op, not even a pool call —
    ///   matches the swap-equality rule `handle_ledger::report_value_swap`
    ///   already established for plain `HandleId` fields, extended here.
    ///   (Two ZERO writes are deliberately NOT treated as equal — zero is a
    ///   shared "no identity" sentinel, not a real repeated identity, so
    ///   each zero-id write goes through the private path independently;
    ///   see the private-write branch above.)
    /// - Otherwise (a genuine id change, old possibly zero or a different
    ///   nonzero id): releases whatever the row held before, then either
    ///   bumps an existing entry's refcount (byte-for-byte no-op upload; a
    ///   fingerprint mismatch fires the once-per-id collision diagnostic
    ///   and leaves the ORIGINAL resident bytes alone) or allocates+writes
    ///   fresh via the underlying pool.
    pub fn upsert_row(&self, queue: &wgpu::Queue, row: u32, new_id: HandleId, data: &[T]) -> VarLenHandle {
        let row = row as usize;
        let mut state = self.state.write().expect("InternedVarLenPool lock poisoned");
        let old_id = state.id_at_row(row);

        if new_id.is_zero() {
            if !old_id.is_zero() {
                Self::decref_locked(&mut state, &self.pool, old_id);
            }
            let old_private = state.private_at_row(row);
            let range = self
                .pool
                .write_var_row(queue, old_private, data)
                .expect("interned var-len pool's underlying VarLenGpuPool never has a capacity ceiling");
            state.set_row(row, HandleId::ZERO, range);
            return range;
        }

        if old_id == new_id {
            return state.entries.get(&new_id).map(|e| e.range).unwrap_or_default();
        }

        if !old_id.is_zero() {
            if let Some(range) = self.patch_locked(&mut state, queue, old_id, new_id, data) {
                state.set_row(row, new_id, VarLenHandle::default());
                return range;
            }
        }

        // A content that replaces another is likely to be replaced again: a
        // patchable pool gives it room to grow.
        let spare = if old_id.is_zero() || !self.patches() {
            0
        } else {
            data.len() / 8 + patch_block::<T>()
        };

        if old_id.is_zero() {
            // Row is switching from a private allocation to an interned
            // one -- free the private range (a no-op if it was never
            // written, `VarLenHandle::default()`'s `count == 0`).
            let old_private = state.private_at_row(row);
            self.pool.free_handle(old_private);
        } else {
            Self::decref_locked(&mut state, &self.pool, old_id);
        }

        let new_range = self
            .intern_locked(&mut state, queue, new_id, data, spare)
            .expect("interned var-len pool grows transparently, same no-capacity-ceiling contract as VarLenGpuPool itself");

        state.set_row(row, new_id, VarLenHandle::default());
        new_range
    }

    /// Takes one reference on `id`'s interned range: an existing entry's
    /// refcount goes up (first writer wins: a different payload fires the
    /// once-per-id collision diagnostic and keeps the resident bytes), a new
    /// one is allocated and written. `id` is nonzero.
    #[doc(hidden)] pub fn intern_locked(
        &self,
        state: &mut InternState,
        queue: &wgpu::Queue,
        id: HandleId,
        data: &[T],
        spare: usize,
    ) -> Result<VarLenHandle, CapacityError> {
        let patches = self.patches() && !data.is_empty();
        // Named-field destructure: `entries`/`warned_collision` as disjoint
        // `&mut` bindings, without a second lock round-trip.
        let InternState { entries, warned_collision, .. } = state;
        if let Some(entry) = entries.get_mut(&id) {
            entry.refcount += 1;
            let source = source_of(data);
            if source != entry.source {
                // A different allocation under the same id: check it once,
                // then remember it, so its next writers skip the hash too.
                if fingerprint(data) != entry.fingerprint {
                    if warned_collision.insert(id) {
                        warn_content_collision(id);
                    }
                } else {
                    entry.source = source;
                }
            }
            return Ok(entry.range);
        }
        let source = source_of(data);
        let known = self.pool.shared.as_ref().and_then(|shared| shared.known_fingerprint(id, source));
        let fingerprint = known.unwrap_or_else(|| fingerprint(data));
        let reserved = (data.len() + spare).next_multiple_of(elem_align::<T>() as usize);
        let range = match &self.pool.shared {
            None if patches => self.pool.write_var_row_reserved(queue, reserved as u32, data)?,
            None => self.pool.write_var_row(queue, VarLenHandle::default(), data)?,
            Some(shared) => self.pool.acquire_interned(shared, queue, id, fingerprint, data)?,
        };
        self.note_upload(data.len());
        let patch = patches.then(|| PatchState {
            reserved: reserved as u32,
            blocks: block_hashes(data),
        });
        let last_use = self
            .engine
            .read()
            .expect("InternedVarLenPool engine lock poisoned")
            .as_ref()
            .map_or(0, |(engine, _)| engine.stamp());
        entries.insert(
            id,
            InternEntry {
                range,
                refcount: 1,
                fingerprint,
                source,
                residency: StaticResidency { tier: super::tier::Tier::Ram, last_use },
                patch,
            },
        );
        Ok(range)
    }

    /// A reference on `id`'s content held by its owner rather than an entity
    /// row: the same shared range every row and lease naming `id` gets
    /// (allocated and written by the first of them), released when the
    /// lease drops. For GPU consumers that share an asset's buffers without a
    /// row of their own (another renderer's view of a mesh, a cache).
    /// [`HandleId::ZERO`] has no identity to share: the lease owns a private
    /// range instead.
    pub fn acquire_shared(
        self: &Arc<Self>,
        queue: &wgpu::Queue,
        id: HandleId,
        data: &[T],
    ) -> Result<InternedGpuLease<T>, CapacityError> {
        let range = if id.is_zero() {
            self.pool.write_var_row(queue, VarLenHandle::default(), data)?
        } else {
            let mut state = self.state.write().expect("InternedVarLenPool lock poisoned");
            self.intern_locked(&mut state, queue, id, data, 0)?
        };
        Ok(InternedGpuLease { pool: Arc::clone(self), id, range })
    }

    /// Despawn/removal path: release whatever id `row` currently holds (if
    /// any), decref/free-at-zero, and clear the row's shadow entry. Safe to
    /// call on a row that was never written (no-op) — mirrors
    /// `VarLenGpuPool::free_handle`'s own `count == 0` tolerance.
    pub fn release_row(&self, row: u32) {
        let row = row as usize;
        let mut state = self.state.write().expect("InternedVarLenPool lock poisoned");
        let old_id = state.id_at_row(row);
        if old_id.is_zero() {
            // A private (non-interned) allocation, if any -- free it the
            // same way a plain `VarLenGpuPool` consumer's despawn path
            // would (`VarLenHandle::default()`'s `count == 0` makes this a
            // harmless no-op for a row that was never written).
            let old_private = state.private_at_row(row);
            self.pool.free_handle(old_private);
        } else {
            Self::decref_locked(&mut state, &self.pool, old_id);
        }
        if row < state.id_by_row.len() {
            state.set_row(row, HandleId::ZERO, VarLenHandle::default());
        }
    }

    #[doc(hidden)] pub fn decref_locked(state: &mut InternState, pool: &VarLenGpuPool<T>, id: HandleId) {
        let Some(entry) = state.entries.get_mut(&id) else {
            // Already gone (or never interned) -- tolerated, same
            // saturate-at-floor philosophy as `HandleCounts::release`.
            return;
        };
        entry.refcount = entry.refcount.saturating_sub(1);
        if entry.refcount == 0 {
            let range = entry.range;
            let fingerprint = entry.fingerprint;
            let reserved = entry.patch.as_ref().map_or(range.count, |p| p.reserved);
            state.entries.remove(&id);
            if pool.shared.is_some() {
                pool.release_interned(id, fingerprint, range.count);
            } else {
                pool.free_handle(VarLenHandle {
                    offset: range.offset,
                    count: reserved,
                });
            }
        }
    }

    /// Generation-guarded lookup by raw id — for a consumer that holds a
    /// [`HandleId`] directly rather than an entity row (see the module
    /// doc's "Generation guard, presence-based"). `None` once the id's
    /// refcount has reached zero and its range was freed.
    pub fn resolve(&self, id: HandleId) -> Option<(u32, u32)> {
        let state = self.state.read().expect("InternedVarLenPool lock poisoned");
        state.entries.get(&id).map(|e| (e.range.offset, e.range.count))
    }

    /// Every currently-interned id, its live refcount, and its resident
    /// byte size — the audit surface the mission's "leak loop" adversarial
    /// test and the resident-bytes-invariant benchmark both read directly.
    /// O(unique interned ids); not on any hot path.
    pub fn audit(&self) -> Vec<(HandleId, u64, u64)> {
        let state = self.state.read().expect("InternedVarLenPool lock poisoned");
        let elem_size = std::mem::size_of::<T>() as u64;
        state
            .entries
            .iter()
            .map(|(&id, e)| (id, e.refcount, e.range.count as u64 * elem_size))
            .collect()
    }
}

/// A dropped view of a device-shared pool gives up its reference on every
/// content it held; its private ranges go with the pool view under it.
impl<T: Pod> Drop for InternedVarLenPool<T> {
    fn drop(&mut self) {
        if self.pool.shared.is_none() {
            return;
        }
        let state = self.state.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        for (id, entry) in state.entries.drain() {
            self.pool.release_interned(id, entry.fingerprint, entry.range.count);
        }
    }
}

/// The flush executor's read-mostly view over this pool's STATIC records —
/// see [`TieredInternedHooks`] in `tier.rs`. Statics never transition;
/// they get stamped on demand and audited exactly.
impl<T: Pod + Send + Sync + 'static> TieredInternedHooks for InternedVarLenPool<T> {
    fn static_snapshot(&self, id: HandleId) -> Option<StaticSnapshot> {
        let state = self.state.read().expect("InternedVarLenPool lock poisoned");
        let elem_size = std::mem::size_of::<T>() as u64;
        state.entries.get(&id).map(|e| StaticSnapshot {
            last_use: e.residency.last_use,
            byte_len: e.range.count as u64 * elem_size,
        })
    }

    fn stamp_static(&self, id: HandleId) {
        let stamp = self
            .engine
            .read()
            .expect("InternedVarLenPool engine lock poisoned")
            .as_ref()
            .map_or(0, |(engine, _)| engine.stamp());
        let mut state = self.state.write().expect("InternedVarLenPool lock poisoned");
        if let Some(entry) = state.entries.get_mut(&id) {
            entry.residency.last_use = stamp;
        }
    }

    fn audit_records(&self, key: super::BufferKey) -> Vec<TierAuditRecord> {
        let state = self.state.read().expect("InternedVarLenPool lock poisoned");
        let mut out: Vec<TierAuditRecord> = state
            .entries
            .iter()
            .map(|(&id, e)| TierAuditRecord {
                key: TierAuditKey::Interned(key, id),
                tier: e.residency.tier,
                generation: 0,
                last_use: e.residency.last_use,
                pinned: true,
                vram_bytes: 0, // statics' VRAM footprint is the mirror's own upload, not engine accounting
                staging_bytes: 0, // metadata-only residency (see StaticResidency's doc)
            })
            .collect();
        out.sort_by_key(|rec| match rec.key {
            TierAuditKey::Interned(_, id) => id.0,
            _ => 0,
        });
        out
    }
}

/// One reference on an [`InternedVarLenPool`] range held outside the row
/// tables ([`InternedVarLenPool::acquire_shared`]): the range stays resident
/// while any row or lease names its id, and this lease's reference goes when
/// it drops.
pub struct InternedGpuLease<T: Pod + Send + Sync + 'static> {
    #[doc(hidden)] pub pool: Arc<InternedVarLenPool<T>>,
    #[doc(hidden)] pub id: HandleId,
    #[doc(hidden)] pub range: VarLenHandle,
}

impl<T: Pod + Send + Sync + 'static> InternedGpuLease<T> {
    /// The shared `{offset, count}` in the pool's buffer.
    pub fn range(&self) -> VarLenHandle {
        self.range
    }

    /// The content id held ([`HandleId::ZERO`]: a private range).
    pub fn id(&self) -> HandleId {
        self.id
    }
}

impl<T: Pod + Send + Sync + 'static> Drop for InternedGpuLease<T> {
    fn drop(&mut self) {
        if self.id.is_zero() {
            self.pool.pool.free_handle(self.range);
            return;
        }
        let mut state = self.pool.state.write().expect("InternedVarLenPool lock poisoned");
        InternedVarLenPool::decref_locked(&mut state, &self.pool.pool, self.id);
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuInternedPoolFreeFns via (crate::boundary::api().gpu_interned_pool_free);
    free {
        #[doc(hidden)]
        pub fn warn_content_collision(id: HandleId);
    }
}
