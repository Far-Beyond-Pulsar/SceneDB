//! The global dense slot allocator — issue #41's "Shared buffers use a
//! global dense slot allocator" section:
//!
//! > A named shared buffer... does not map 1:1 to local archetype row
//! > indices... Tier 1 attaches a global dense slot allocator (free-list +
//! > generational handles) to each named `GpuBuffer<T>`... The allocator's
//! > generational handles keep compaction and swap-remove sound: freed
//! > slots are reused via the free-list, and stale handles are caught by
//! > generation mismatch.
//!
//! [`SlotAllocator`] is exactly that primitive: a thread-safe, dense,
//! LIFO-reusing index allocator whose handles ([`SlotHandle`]) carry a
//! generation that is bumped on every free, so a caller holding a handle
//! from before a slot was freed-and-reused can detect the staleness with
//! [`SlotAllocator::is_valid`] instead of silently reading (or writing) a
//! different logical owner's data at the same physical index.
//!
//! # Scope: available Tier 1 infrastructure, not wired into `World`'s own
//! shared-buffer row scheme
//!
//! [`crate::world::World`]'s automatic GPU mirroring
//! ([`super::world_mirror::write_gpu_columns_at_row`]) already writes every
//! `#[gpu]` field — INCLUDING fields declaring a shared
//! `#[gpu(buffer = "key")]` — at `row = Entity::index()`, unconditionally,
//! and this is a deliberate, DOCUMENTED, and extensively tested contract
//! (`tests/world_gpu_mirror.rs`'s module doc: "registered GPU buffer at row
//! = `entity.index()`, automatically... is really `entity.index()`, not
//! just 'row 0 always works'"; every `tests/world_gpu_mirror_*.rs` file
//! asserts it directly). That is not an oversight this type needs to paper
//! over: [`crate::registry::HandleRegistry`] backing `Entity` allocation
//! ALREADY IS a free-list + generational-handle dense allocator (see
//! `registry.rs`'s own `allocate_starts_at_generation_one`/
//! `stale_handle_rejected_after_free` tests) — reusing `Entity::index()`
//! as the World-mirror's "global slot" gets the exact free-list-reuse +
//! generation-staleness properties this module provides, for free, backed
//! by machinery `World` already maintains for every entity regardless of
//! whether it carries any `#[gpu]` field at all
//! ([`super::world_mirror::GenerationMirror`] mirrors that same generation
//! to the GPU for staleness checks). Introducing a SECOND, independent
//! slot allocator into that write path would duplicate this bookkeeping,
//! not fix a gap, and — because `row = entity.index()` is a hard,
//! test-asserted contract — silently changing what row a World-mirrored
//! field lands at would be a breaking, not additive, change.
//!
//! Where this type earns its place is anything ELSE that needs a shared,
//! dense, reusable row space that is NOT naturally keyed by an existing
//! generational allocator — e.g. a future non-`Entity`-indexed consumer of
//! a named `GpuBuffer<T>` (an asset-side pool, a renderer-owned instance
//! table). It is exported as ordinary, directly-usable, fully-tested Tier 1
//! infrastructure for exactly that case, matching the issue's specified
//! shape (free-list + generational handles, dense, LIFO reuse) precisely.

#![allow(unused_imports)]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::sync::RwLock;

/// A handle into a [`SlotAllocator`]: a dense `index` plus the `generation`
/// it was valid for at allocation time. Two handles with the same `index`
/// but different `generation`s refer to two different logical claims on
/// that physical slot — the earlier one is stale the instant the later one
/// exists (see [`SlotAllocator::is_valid`]).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SlotHandle {
    pub index: u32,
    pub generation: u32,
}

/// Thread-safe global dense slot allocator: LIFO free-list reuse over a
/// monotonically-extending index space, with a per-index generation counter
/// that invalidates any handle issued before the most recent free of that
/// index. See the module doc for the full rationale and scope.
///
/// Cost, matching the issue's stated bound: one `u32` generation per
/// ever-issued index (4 bytes), plus the free list's `Vec<u32>` (bounded by
/// the live-freed count, never larger than the index space itself).
pub struct SlotAllocator {
    #[doc(hidden)] pub free: Mutex<Vec<u32>>,
    #[doc(hidden)] pub generations: RwLock<Vec<AtomicU32>>,
    #[doc(hidden)] pub next: AtomicU32,
    #[doc(hidden)] pub live: AtomicU32,
}

impl Default for SlotAllocator {
    fn default() -> Self {
        Self::new()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SlotAllocatorGpuSlotAllocatorFns via (crate::boundary::api().gpu_slot_allocator_slotallocator);
    impl SlotAllocator {
        /// A fresh, empty allocator — no slots issued, nothing on the free list.
        pub fn new() -> SlotAllocator;
        /// Claim a slot: reuses the most-recently-freed index if the free list
        /// is non-empty (LIFO — same reuse discipline
        /// [`crate::gpu::TextureStore`]'s slot table already uses), otherwise
        /// extends the index space by one. The returned handle's `generation`
        /// is this index's CURRENT generation (0 the first time an index is
        /// ever issued; bumped by exactly one on every [`Self::free`] of that
        /// index since).
        pub fn alloc(&self) -> SlotHandle;
        /// Release `handle`'s slot back to the free list, bumping its
        /// generation so any OTHER copy of this same handle (a stale clone held
        /// elsewhere) is immediately caught by [`Self::is_valid`]. Returns
        /// `false` — a no-op, not a panic — if `handle`'s generation no longer
        /// matches the index's current generation (already freed, or `handle`
        /// is simply invalid): a double-free is therefore always safe to call,
        /// unlike a bare `Vec`-backed free list would be.
        pub fn free(&self, handle: SlotHandle) -> bool;
        /// Whether `handle` still refers to a live, unfreed claim — i.e. its
        /// `generation` matches the index's current generation. `false` for an
        /// index past [`Self::capacity`] (never issued) as well as a freed one.
        pub fn is_valid(&self, handle: SlotHandle) -> bool;
        /// Number of currently-live (allocated, not yet freed) slots.
        pub fn live_count(&self) -> u32;
        /// One past the highest index ever issued — the dense extent a
        /// consumer's own backing storage (e.g. a `GpuBuffer<T>` row count)
        /// must cover, NOT the live count (freed-but-not-yet-reused indices
        /// still count toward this).
        pub fn capacity(&self) -> u32;
    }
}
