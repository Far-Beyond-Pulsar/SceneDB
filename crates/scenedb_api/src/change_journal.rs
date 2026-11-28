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
