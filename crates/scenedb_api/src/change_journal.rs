//! Per-component-type change journals with independent read cursors.
//!
//! # The problem
//!
//! A system that derives state from a component (a renderer's acceleration
//! structure, a spatial index, a physics proxy) needs to know which entities
//! changed since it last looked. Rescanning every row each frame makes that
//! system O(scene) even when nothing moved, and a queue drained by one owner
//! cannot be shared by two consumers.
//!
//! # The model
//!
//! A journal records every change to one component type in order: insert
//! (including an in-place overwrite), a `get_mut` written through
//! `DerefMut`, remove, the removal implied by despawn, and a replicated
//! write applied by `Delta::apply`. Any number of readers each hold their own
//! [`ChangeCursor`] and read forward from it with
//! [`crate::World::read_changes`]; reading never consumes anything another
//! reader will see.
//!
//! A journal exists only after the first [`crate::World::open_change_cursor`]
//! for its type. Until then that type's writes cost one atomic load. Opening
//! a cursor only sees changes made after it was opened, so a reader does one
//! full scan when it opens (or after an overflow) and applies journal
//! entries from then on.
//!
//! # Bounded memory
//!
//! Each journal is a ring of at most [`DEFAULT_JOURNAL_CAPACITY`] entries.
//! When a reader falls further behind than that, its next read returns
//! [`ChangeRead::Overflowed`] instead of a partial list and its cursor jumps
//! to the newest entry; the reader must rescan. Correctness never depends on
//! a reader keeping up, only its cost does.
//!
//! # Belonging to one world
//!
//! Each `World`'s journals carry a process-unique id, and a cursor records
//! the id it was opened against. Reading with a cursor from another world
//! (a scene that was replaced while the reader held its cursor), or for a
//! type whose journal does not exist yet, rebinds the cursor to this
//! world's newest entry and returns [`ChangeRead::Overflowed`] once: the
//! reader rescans and continues from there. It never reads another world's
//! positions as if they were its own.

#![allow(unused_imports)]
use crate::component::ComponentId;
use crate::entity::Entity;
use ahash::AHashMap;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;

/// Source of journal-set ids; 0 is never handed out.

/// Ring capacity per component type. At 64k entries a reader may skip over
/// a thousand frames of a thousand changes each before it must rescan.
pub const DEFAULT_JOURNAL_CAPACITY: usize = 1 << 16;

/// What kind of write produced a [`ComponentChange`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ComponentChangeKind {
    /// `T` was added to the entity (first insert, re-insert after a remove,
    /// or an in-place overwrite by `insert`).
    Inserted,
    /// `T`'s value was written through `Mut`'s `DerefMut` (or handed out
    /// mutable via `into_inner`), or replaced by a replicated write. A
    /// borrow-only `get_mut` records nothing.
    Mutated,
    /// `T` was taken off the entity (explicit remove, or the entity
    /// despawned while holding `T`).
    Removed,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ComponentChangeKindChangeJournalFns via (crate::boundary::api().change_journal_componentchangekind);
    impl ComponentChangeKind {
        /// Stable lowercase name (`"inserted"` / `"mutated"` / `"removed"`),
        /// for logs and diagnostics.
        pub fn as_str(self) -> &'static str;
    }
}

/// One recorded change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentChange {
    pub entity: Entity,
    pub kind: ComponentChangeKind,
}

/// A reader's position in one component type's journal. Plain data: holding
/// one keeps nothing alive, and dropping one needs no cleanup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChangeCursor {
    /// The id of the journal set (one per `World`) this cursor reads.
    #[doc(hidden)] pub journals: u64,
    #[doc(hidden)] pub component: ComponentId,
    #[doc(hidden)] pub next: u64,
}

impl ChangeCursor {
    /// The component type this cursor reads.
    pub fn component(&self) -> ComponentId {
        self.component
    }
}

/// Outcome of [`crate::World::read_changes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use = "an overflowed read delivered nothing; the reader must rescan"]
pub enum ChangeRead {
    /// Every change since the cursor's previous position was appended.
    Complete,
    /// The journal evicted entries this cursor had not read yet, or the
    /// cursor belonged to another world. Nothing was appended; the cursor
    /// now points at this world's newest entry, so the reader must rebuild
    /// from a full scan and continue from there.
    Overflowed,
}

#[doc(hidden)] pub struct Journal {
    /// Sequence number of `entries[0]`.
    #[doc(hidden)] pub first: u64,
    #[doc(hidden)] pub entries: VecDeque<ComponentChange>,
    #[doc(hidden)] pub capacity: usize,
}

#[doc(hidden)] pub struct ChangeJournals {
    /// Process-unique id of this journal set (one per `World`).
    #[doc(hidden)] pub id: u64,
    #[doc(hidden)] pub journals: AHashMap<ComponentId, Journal>,
    /// Shared writers' lock-free staging queue; drained by every access that holds this lock.
    #[doc(hidden)] pub staged: Arc<StagedChanges>,
}

impl Default for ChangeJournals {
    fn default() -> Self { <ChangeJournals>::fwd_default_default() }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ChangeJournalsDefaultFns via (crate::boundary::api().change_journal_changejournals_default);
    impl ChangeJournals {
        #[doc(hidden)]
        pub fn fwd_default_default() -> ChangeJournals;
    }
}

#[doc(hidden)] pub type ChangeJournalHandle = Arc<Mutex<ChangeJournals>>;

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ChangeJournalFreeFns via (crate::boundary::api().change_journal_free);
    free {
        #[doc(hidden)]
        pub fn lock(handle: &ChangeJournalHandle) -> std::sync::MutexGuard<'_, ChangeJournals>;
    }
}

// ---------------------------------------------------------------------------
// Staging queue for shared writes
// ---------------------------------------------------------------------------

/// Lock-free staging for journal records written by [`crate::SharedView`].
///
/// Shared writers push here instead of taking the journals' mutex (the serial
/// point that capped shared writes at the speed of one lock); whoever next
/// holds that mutex (`record`, `read`, `open`) drains it into the real
/// journals first. Records are spread over [`Self::LANES`] bounded
/// multi-producer queues by the pushing thread, so concurrent writers do
/// not share a counter. A producer
/// that finds its lane full waits a bounded moment and then drops the record
/// and flags an overflow: every cursor's next read returns `Overflowed`. Across lanes only the order of `Mutated` records among themselves
/// is unspecified (they are all the same kind); every shared record is drained before
/// any other kind of record is appended, so insert/mutate/remove order of an
/// entity is exact.
#[doc(hidden)]
pub struct StagedChanges {
    /// Built by the first push: a world that never writes shared pays only the empty cell.
    lanes: std::sync::OnceLock<Box<[StagedLane]>>,
    /// Set by the first push; until then other journal writes skip the lane check.
    active: std::sync::atomic::AtomicBool,
    /// One bit per component id below [`Self::WATCHED_IDS`]: a cursor was opened on it.
    /// Larger ids are treated as watched.
    watched: Box<[std::sync::atomic::AtomicU64]>,
    /// A lane stayed full: records were dropped. The next drain turns that into an overflow for every
    /// cursor (they rescan), exactly as a reader that lagged behind the journal ring is told.
    overflow: std::sync::atomic::AtomicBool,
    /// Components opened with a coalesced cursor: one bit each, like `watched`.
    coalesced: Box<[std::sync::atomic::AtomicU64]>,
    /// Per coalesced component, the entities written since the last drain (see [`DirtySet`]).
    dirty: Box<[std::sync::OnceLock<Box<DirtySet>>]>,
    /// Some entity was marked since the last drain.
    dirty_pending: std::sync::atomic::AtomicBool,
}

/// Entities with a pending `Mutated` record, one bit each, in segments of 65 536 entity indices allocated on
/// first use. The bit says "changed since the last drain"; the entity (with its generation) is stored beside it
/// by the writer that sets the bit.
pub struct DirtySet {
    segments: Box<[std::sync::OnceLock<Box<DirtySegment>>]>,
}
struct DirtySegment {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    entities: Box<[std::sync::atomic::AtomicU64]>,
}
impl DirtySegment {
    const ENTITIES: usize = 1 << 16;
    fn new() -> Box<Self> {
        use std::sync::atomic::AtomicU64;
        Box::new(Self {
            bits: (0..Self::ENTITIES / 64).map(|_| AtomicU64::new(0)).collect(),
            entities: (0..Self::ENTITIES).map(|_| AtomicU64::new(0)).collect(),
        })
    }
}
impl DirtySet {
    /// Entity indices below this are tracked (64 M); a larger index falls back to the queue.
    const SEGMENTS: usize = 1024;
    fn new() -> Box<Self> {
        Box::new(Self { segments: (0..Self::SEGMENTS).map(|_| std::sync::OnceLock::new()).collect() })
    }
}

struct StagedLane {
    slots: Box<[StagedSlot]>,
    enqueue: PaddedUsize,
    dequeue: PaddedUsize,
}

#[repr(align(64))]
struct PaddedUsize(std::sync::atomic::AtomicUsize);

struct StagedSlot {
    stamp: std::sync::atomic::AtomicUsize,
    entity: std::sync::atomic::AtomicU64,
    tag: std::sync::atomic::AtomicU32,
}

impl StagedChanges {
    pub const LANES: usize = 16;
    pub const LANE_CAPACITY: usize = 4096;
    pub const WATCHED_IDS: usize = 1024;

    pub fn new() -> Self {
        Self {
            lanes: std::sync::OnceLock::new(),
            active: std::sync::atomic::AtomicBool::new(false),
            overflow: std::sync::atomic::AtomicBool::new(false),
            coalesced: (0..Self::WATCHED_IDS / 64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            dirty: (0..Self::WATCHED_IDS).map(|_| std::sync::OnceLock::new()).collect(),
            dirty_pending: std::sync::atomic::AtomicBool::new(false),
            watched: (0..Self::WATCHED_IDS / 64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
        }
    }

    fn build_lanes() -> Box<[StagedLane]> {
        use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};
        (0..Self::LANES)
            .map(|_| StagedLane {
                slots: (0..Self::LANE_CAPACITY)
                    .map(|i| StagedSlot { stamp: AtomicUsize::new(i), entity: AtomicU64::new(0), tag: AtomicU32::new(0) })
                    .collect(),
                enqueue: PaddedUsize(AtomicUsize::new(0)),
                dequeue: PaddedUsize(AtomicUsize::new(0)),
            })
            .collect()
    }

    /// Record that a cursor was opened on `component` (called with the journals' lock held).
    pub fn watch(&self, component: ComponentId) {
        let i = component.0 as usize;
        if i < Self::WATCHED_IDS {
            self.watched[i / 64].fetch_or(1 << (i % 64), std::sync::atomic::Ordering::SeqCst);
        }
        // Against the writer's fence: a writer that does not see the watch stored a value the scan that follows does.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// Make cursors on `component` coalesced: a shared write marks the entity dirty (a load when it already is)
    /// instead of queueing a record, and each drain turns every dirty entity into one `Mutated` record. Many
    /// writes to an entity between two drains become one record; the order of `Mutated` records among entities
    /// is by index, not by write. Insert and remove records keep their exact order against it.
    pub fn watch_coalesced(&self, component: ComponentId) {
        let i = component.0 as usize;
        if i < Self::WATCHED_IDS {
            self.dirty[i].get_or_init(DirtySet::new);
            self.coalesced[i / 64].fetch_or(1 << (i % 64), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether `component` is coalesced.
    #[inline]
    pub fn is_coalesced(&self, component: ComponentId) -> bool {
        let i = component.0 as usize;
        i < Self::WATCHED_IDS
            && self.coalesced[i / 64].load(std::sync::atomic::Ordering::Acquire) & (1 << (i % 64)) != 0
    }

    /// Mark `entity` changed. `false` when it cannot be tracked (the caller queues a record instead).
    ///
    /// The caller has stored the value and then issued a `SeqCst` fence, which pairs with the fence
    /// [`drain_dirty`](Self::drain_dirty) issues after taking a mark: either this sees the mark gone and sets
    /// it again, or the consumer of that drain sees the value.
    #[inline]
    pub fn mark_dirty(&self, component: ComponentId, entity: Entity) -> bool {
        use std::sync::atomic::Ordering::*;
        let Some(set) = self.dirty.get(component.0 as usize).and_then(|c| c.get()) else { return false };
        let idx = entity.index() as usize;
        let Some(cell) = set.segments.get(idx >> 16) else { return false };
        let seg = cell.get_or_init(DirtySegment::new);
        let local = idx & (DirtySegment::ENTITIES - 1);
        let word = &seg.bits[local >> 6];
        let mask = 1u64 << (local & 63);
        // Already dirty for this very entity: nothing to do but two loads. An index reused since the mark
        // (despawn and spawn) must replace the stale handle, or the drain would report the dead one only.
        if word.load(Acquire) & mask == 0 || seg.entities[local].load(Relaxed) != entity.0 {
            seg.entities[local].store(entity.0, Relaxed);
            word.fetch_or(mask, SeqCst);
            if !self.dirty_pending.load(SeqCst) {
                self.dirty_pending.store(true, SeqCst);
            }
        }
        true
    }

    /// Hand every dirty entity to `sink` as `Mutated` and clear the marks. Journals lock holder only.
    pub fn drain_dirty(&self, mut sink: impl FnMut(ComponentId, Entity)) {
        use std::sync::atomic::Ordering::*;
        if !self.dirty_pending.swap(false, SeqCst) {
            return;
        }
        for (i, cell) in self.dirty.iter().enumerate() {
            let Some(set) = cell.get() else { continue };
            for cell in set.segments.iter() {
                let Some(seg) = cell.get() else { continue };
                for (w, word) in seg.bits.iter().enumerate() {
                    if word.load(Relaxed) == 0 {
                        continue;
                    }
                    let mut bits = word.swap(0, SeqCst);
                    // Before the consumer reads any value: see `mark_dirty`.
                    std::sync::atomic::fence(SeqCst);
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let local = w * 64 + b;
                        sink(ComponentId(i as u32), Entity(seg.entities[local].load(Relaxed)));
                    }
                }
            }
        }
    }

    /// Whether shared writes of `component` need a journal record.
    #[inline]
    pub fn is_watched(&self, component: ComponentId) -> bool {
        let i = component.0 as usize;
        i >= Self::WATCHED_IDS
            || self.watched[i / 64].load(std::sync::atomic::Ordering::Acquire) & (1 << (i % 64)) != 0
    }

    /// `false` when the lane is full (the caller takes the slow path).
    #[inline]
    pub fn push(&self, lane_hint: usize, component: ComponentId, entity: Entity, kind: ComponentChangeKind) -> bool {
        use std::sync::atomic::Ordering::*;
        let lanes = self.lanes.get_or_init(Self::build_lanes);
        if !self.active.load(Relaxed) {
            self.active.store(true, Release);
        }
        let lane = &lanes[lane_hint & (Self::LANES - 1)];
        let mask = Self::LANE_CAPACITY - 1;
        let mut pos = lane.enqueue.0.load(Relaxed);
        loop {
            let slot = &lane.slots[pos & mask];
            let diff = slot.stamp.load(Acquire) as isize - pos as isize;
            if diff == 0 {
                match lane.enqueue.0.compare_exchange_weak(pos, pos + 1, Relaxed, Relaxed) {
                    Ok(_) => {
                        slot.entity.store(entity.0, Relaxed);
                        slot.tag.store((component.0 << 2) | kind as u32, Relaxed);
                        slot.stamp.store(pos + 1, Release);
                        return true;
                    }
                    Err(p) => pos = p,
                }
            } else if diff < 0 {
                return false;
            } else {
                pos = lane.enqueue.0.load(Relaxed);
            }
        }
    }

    /// [`push`](Self::push), but when the lane is full wait a bounded time (tens of microseconds) for a
    /// consumer to make room. `false` means the backlog really exceeds what the journal ring would hold.
    pub fn push_waiting(&self, lane_hint: usize, component: ComponentId, entity: Entity, kind: ComponentChangeKind) -> bool {
        for _ in 0..64u32 {
            if self.push(lane_hint, component, entity, kind) {
                return true;
            }
            std::hint::spin_loop();
        }
        false
    }

    /// Record that staged records were dropped because a lane stayed full.
    #[inline]
    pub fn mark_overflow(&self) {
        use std::sync::atomic::Ordering::*;
        self.active.store(true, Release);
        if !self.overflow.load(Relaxed) {
            self.overflow.store(true, Release);
        }
    }

    /// Whether records were dropped since the last call; clears the flag. Journals lock holder only.
    pub fn take_overflow(&self) -> bool {
        let dropped = self.overflow.swap(false, std::sync::atomic::Ordering::SeqCst);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        dropped
    }

    /// Whether anything may be waiting. For a journal no shared writer ever
    /// touched this is one relaxed load of a flag: all every other journal
    /// write pays for this feature.
    #[inline]
    pub fn pending(&self) -> bool {
        use std::sync::atomic::Ordering::*;
        self.dirty_pending.load(Relaxed)
            || self.active.load(Relaxed)
            && (self.overflow.load(Relaxed)
                || self
                    .lanes
                    .get()
                    .is_some_and(|lanes| lanes.iter().any(|l| l.enqueue.0.load(Relaxed) != l.dequeue.0.load(Relaxed))))
    }

    /// Hand every record claimed before this call to `sink`, lane by lane, in claim
    /// order within a lane. A record whose producer has claimed its slot but not yet
    /// published it is waited for (the producer is between two stores), so a read
    /// that follows never misses a write that began before it. Records claimed during
    /// the drain are left for the next one, which bounds it to one lane's capacity.
    /// Single consumer (the journals' lock holder).
    pub fn drain(&self, mut sink: impl FnMut(ComponentId, Entity, ComponentChangeKind)) {
        use std::sync::atomic::Ordering::*;
        let Some(lanes) = self.lanes.get() else { return };
        let mask = Self::LANE_CAPACITY - 1;
        for lane in lanes.iter() {
            let target = lane.enqueue.0.load(Acquire);
            let mut pos = lane.dequeue.0.load(Relaxed);
            while pos != target {
                let slot = &lane.slots[pos & mask];
                let mut spins = 0u32;
                while slot.stamp.load(Acquire) != pos + 1 {
                    spins += 1;
                    if spins < 128 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
                let entity = Entity(slot.entity.load(Relaxed));
                let tag = slot.tag.load(Relaxed);
                slot.stamp.store(pos + mask + 1, Release);
                pos += 1;
                lane.dequeue.0.store(pos, Relaxed);
                let kind = match tag & 3 {
                    0 => ComponentChangeKind::Inserted,
                    1 => ComponentChangeKind::Mutated,
                    _ => ComponentChangeKind::Removed,
                };
                sink(ComponentId(tag >> 2), entity, kind);
            }
        }
    }
}

impl Default for StagedChanges {
    fn default() -> Self {
        Self::new()
    }
}
