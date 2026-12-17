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
/// multi-producer queues by entity index, so writers of different entities do
/// not share a counter, and one entity's records stay in order. A producer
/// that finds its lane full falls back to the mutex, which drains before it
/// appends. Across lanes only the order of *different* entities' `Mutated`
/// records is unspecified; every record of a shared write is drained before
/// any other kind of record is appended, so insert/mutate/remove order of an
/// entity is exact.
#[doc(hidden)]
pub struct StagedChanges {
    lanes: Box<[StagedLane]>,
    /// Set by the first push; until then other journal writes skip the lane check.
    active: std::sync::atomic::AtomicBool,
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
    pub const LANES: usize = 8;
    pub const LANE_CAPACITY: usize = 1024;

    pub fn new() -> Self {
        use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};
        Self {
            lanes: (0..Self::LANES)
                .map(|_| StagedLane {
                    slots: (0..Self::LANE_CAPACITY)
                        .map(|i| StagedSlot { stamp: AtomicUsize::new(i), entity: AtomicU64::new(0), tag: AtomicU32::new(0) })
                        .collect(),
                    enqueue: PaddedUsize(AtomicUsize::new(0)),
                    dequeue: PaddedUsize(AtomicUsize::new(0)),
                })
                .collect(),
            active: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// `false` when the entity's lane is full (the caller takes the slow path).
    #[inline]
    pub fn push(&self, component: ComponentId, entity: Entity, kind: ComponentChangeKind) -> bool {
        use std::sync::atomic::Ordering::*;
        if !self.active.load(Relaxed) {
            self.active.store(true, Relaxed);
        }
        let lane = &self.lanes[entity.index() as usize & (Self::LANES - 1)];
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

    /// Whether anything may be waiting. For a journal no shared writer ever
    /// touched this is one relaxed load of a flag: all every other journal
    /// write pays for this feature.
    #[inline]
    pub fn pending(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        self.active.load(Relaxed)
            && self.lanes.iter().any(|l| l.enqueue.0.load(Relaxed) != l.dequeue.0.load(Relaxed))
    }

    /// Next published record. Single consumer (the journals' lock holder).
    #[inline]
    pub fn pop(&self) -> Option<(ComponentId, Entity, ComponentChangeKind)> {
        use std::sync::atomic::Ordering::*;
        let mask = Self::LANE_CAPACITY - 1;
        for lane in self.lanes.iter() {
            let pos = lane.dequeue.0.load(Relaxed);
            let slot = &lane.slots[pos & mask];
            if slot.stamp.load(Acquire) != pos + 1 {
                continue;
            }
            let entity = Entity(slot.entity.load(Relaxed));
            let tag = slot.tag.load(Relaxed);
            slot.stamp.store(pos + mask + 1, Release);
            lane.dequeue.0.store(pos + 1, Relaxed);
            let kind = match tag & 3 {
                0 => ComponentChangeKind::Inserted,
                1 => ComponentChangeKind::Mutated,
                _ => ComponentChangeKind::Removed,
            };
            return Some((ComponentId(tag >> 2), entity, kind));
        }
        None
    }
}
