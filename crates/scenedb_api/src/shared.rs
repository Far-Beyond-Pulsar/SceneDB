//! Shared-reference component access: write and read a fixed-size plain-data
//! component through `&World`, from several threads at once, without the
//! world write lock.
//!
//! # Why
//!
//! Every other write path takes `&mut World`, so a second thread that moves an
//! object (a collaborator's drag, a network replica) has to take the whole
//! world's write lock, and a thread that holds that lock every frame (a
//! renderer flushing its mirror) and the writer stall each other. This module
//! is the narrow opt-in alternative: a component value is overwritten in
//! place under a *shared* borrow, and readers never see a half-written value.
//! Structural changes (spawn, despawn, adding or removing components, column
//! growth) are unchanged and still need `&mut World`; because that is
//! exclusive with every `&World` holder, a shared write can never race one.
//!
//! # Cost
//!
//! * Code that does not call [`World::write_shared`], [`World::update_shared`]
//!   or [`World::read_shared`] pays nothing: no field on a column, row or
//!   entity slot changes, `get`/`get_mut` read the same memory and run the
//!   same instructions. The one addition to `World` is a lazily created
//!   stripe table (a `OnceLock`, one pointer), touched only here.
//! * A shared write: one hash of the value's address, one compare-exchange on
//!   its stripe (uncontended: one cache line, usually the writer's own), the
//!   value stored as relaxed `u32` words, one release store; then the hooks a
//!   write owes (below), each only if its subsystem is present.
//! * A shared read: two acquire loads on the stripe and the value as relaxed
//!   `u32` loads; no stores, so readers never make writers' cache lines
//!   bounce except when a row is actually being written.
//!
//! # The protocol (a striped seqlock)
//!
//! A stripe is a `u32` sequence number on its own cache line. A row maps to a
//! stripe by hashing the address of its value (stable while any `&World`
//! exists, since moving it needs `&mut World`). A writer takes the stripe by
//! compare-exchanging an even sequence to the next odd one, stores the value
//! as relaxed atomic words, and publishes by storing the following even
//! number with release ordering. A reader loads the sequence (acquire), copies
//! the words (relaxed atomic loads), fences (acquire) and loads the sequence
//! again; it keeps the copy only if both loads were equal and even. This is
//! the formulation in Boehm, "Can Seqlocks Get Along With Programming
//! Language Memory Models?" (MSPC 2012): all value accesses are atomic, so
//! there is no data race in the language's sense, and no `unsafe` reasoning
//! about torn plain reads. Writers to different stripes never wait for each
//! other; two rows that hash to one stripe share it, which costs a retry or a
//! short wait, never correctness.
//!
//! # Write hooks
//!
//! A shared write owes what [`World::get_mut`] owes, through the same
//! machinery, each made safe for concurrent callers by the lock it already
//! has or a small one of its own:
//!
//! | hook | how it is made safe |
//! |---|---|
//! | GPU mirror upload | inside the stripe, so two writers of one row leave the mirror holding the value the row holds (the mirror's own buffers are internally locked) |
//! | change tracker | its existing `Mutex` |
//! | change journal | its existing `Mutex`; recorded after the value is published, so a reader that sees an entry reads that write or a later one |
//! | object subscriptions | callbacks get the value just written (a local copy), never the shared slot |
//! | handle ledger | not supported: a [`SharedPlain`] type must hold no handles (debug-asserted) |
//!
//! # The contract that cannot be a type
//!
//! `World::get` and queries hand out `&T`. If one of them reads a component
//! while a shared write to it runs, that is a data race. So, for a component
//! type that is ever written shared, **every read made while a shared writer
//! may run must be a [`World::read_shared`]**; plain `get`/queries are for
//! code that holds `&mut World` (the write lock), which excludes shared
//! writers. This is why the raw calls are `pub(crate) unsafe` and the public API is
//! [`SharedView`] / [`SharedWorld`], on which a plain read does not exist (compile-time enforced).

use crate::component::{component_id, Component, ComponentId};
use crate::entity::Entity;
use crate::world::World;
use std::any::Any;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{fence, AtomicU32, Ordering};

/// Marks a component type as plain data: copyable by words, with no `Drop`,
/// no pointers, no handles. See the module docs for what that buys.
///
/// # Safety
///
/// The implementor guarantees that `Self` is `Copy` with no `Drop` glue, has
/// no handle fields (the handle ledger is not consulted by shared writes), and
/// that its size is a multiple of 4 bytes and its alignment at least 4 (the
/// value is stored and loaded as `u32` words; checked at compile time at the
/// first use).
pub unsafe trait SharedPlain: Component + Copy {}

/// Why a shared access did nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedMiss {
    /// The entity is dead (or its handle is stale).
    Dead,
    /// The entity has no such component.
    Missing,
}

const STRIPES: usize = 1024;

#[repr(align(64))]
struct Stripe(AtomicU32);

/// A world's seqlock stripes. Created on the first shared access.
#[doc(hidden)]
pub struct SharedStripes(Box<[Stripe]>);

impl SharedStripes {
    fn new() -> Self {
        Self((0..STRIPES).map(|_| Stripe(AtomicU32::new(0))).collect())
    }

    #[inline]
    fn of(&self, address: usize) -> &AtomicU32 {
        // Fibonacci hash of the 16-byte granule: neighbouring rows land on
        // different stripes.
        let h = ((address >> 4) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.0[(h >> 54) as usize % STRIPES].0
    }
}

#[inline]
fn lock_stripe(seq: &AtomicU32) -> u32 {
    let mut spins = 0u32;
    loop {
        let s = seq.load(Ordering::Relaxed);
        if s & 1 == 0
            && seq
                .compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            return s;
        }
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

#[inline]
const fn assert_shareable<T>() {
    assert!(size_of::<T>() % 4 == 0 && size_of::<T>() > 0, "SharedPlain: size must be a non-zero multiple of 4");
    assert!(std::mem::align_of::<T>() >= 4, "SharedPlain: alignment must be at least 4");
}

#[inline]
unsafe fn load_words<T>(src: *const T) -> MaybeUninit<T> {
    let mut out = MaybeUninit::<T>::uninit();
    let words = size_of::<T>() / 4;
    let s = src as *const u32;
    let d = out.as_mut_ptr() as *mut u32;
    for i in 0..words {
        // SAFETY: in bounds; every access to this memory while shared access
        // is possible is an atomic word access (module contract).
        d.add(i).write(AtomicU32::from_ptr(s.add(i) as *mut u32).load(Ordering::Relaxed));
    }
    out
}

#[inline]
unsafe fn store_words<T>(dst: *mut T, value: &T) {
    let words = size_of::<T>() / 4;
    let s = value as *const T as *const u32;
    let d = dst as *mut u32;
    for i in 0..words {
        AtomicU32::from_ptr(d.add(i)).store(s.add(i).read(), Ordering::Relaxed);
    }
}

impl World {
    #[inline]
    fn stripes(&self) -> &SharedStripes {
        self.shared_stripes.get_or_init(SharedStripes::new)
    }

    /// Address of `entity`'s `T`, or why there is none. Valid while `&self`.
    #[inline]
    fn shared_slot<T: SharedPlain>(&self, entity: Entity) -> Result<*mut T, SharedMiss> {
        const { assert_shareable::<T>() };
        let slot = self.entity_slots.get(entity.index() as usize).ok_or(SharedMiss::Dead)?;
        if slot.generation != entity.generation() {
            return Err(SharedMiss::Dead);
        }
        let cid = component_id::<T>();
        let arch = &self.archetypes[slot.archetype.0 as usize];
        let col = arch.columns.get(cid.0 as usize).and_then(|c| c.as_ref()).ok_or(SharedMiss::Missing)?;
        let col = col
            .as_any()
            .downcast_ref::<crate::component::Column<T>>()
            .ok_or(SharedMiss::Missing)?;
        // `Vec::as_ptr` keeps the allocation's write provenance.
        Ok(unsafe { col.data.as_ptr().add(slot.row as usize) as *mut T })
    }

    /// Read-modify-write `entity`'s `T` in place under a shared borrow and
    /// return the value written. `f` runs inside the row's stripe: keep it
    /// short and do not touch the world from it.
    ///
    /// # Safety
    ///
    /// For the lifetime of any shared write to `T`, every concurrent read of
    /// `T` from this world must be [`World::read_shared`] (module docs, "The
    /// contract that cannot be a type"). Holding `&World` already excludes
    /// structural changes.
    pub(crate) unsafe fn update_shared<T: SharedPlain>(
        &self,
        entity: Entity,
        f: impl FnOnce(&mut T),
    ) -> Result<T, SharedMiss> {
        let slot = self.shared_slot::<T>(entity)?;
        let cid = component_id::<T>();
        debug_assert!(
            crate::handle_ledger::collect_fn_for(cid).is_none(),
            "a SharedPlain component must hold no handles"
        );
        let seq = self.stripes().of(slot as usize);
        let s = lock_stripe(seq);
        fence(Ordering::Release);
        // SAFETY: stripe held: no other shared writer of this row; readers
        // validate against the sequence.
        let mut value = unsafe { load_words::<T>(slot).assume_init() };
        f(&mut value);
        unsafe { store_words(slot, &value) };
        // GPU mirror inside the stripe so mirror and row agree on the last writer.
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            for dispatch in crate::gpu::world_mirror::dispatch_for(cid).unwrap_or_default() {
                dispatch(mirror, entity.index(), &value as *const T as *const (), true);
            }
        }
        seq.store(s.wrapping_add(2), Ordering::Release);

        if let Some(shared) = &self.change_tracker {
            shared.lock().record_component_change(entity, cid, 0, Vec::new());
        }
        self.record_journal(entity, cid, crate::change_journal::ComponentChangeKind::Mutated);
        if let Some((object, callbacks)) = self.object_subscribers(entity) {
            crate::object_subscriptions::deliver(
                &callbacks,
                object,
                crate::object_subscriptions::ObjectChange {
                    entity,
                    component: cid,
                    kind: crate::change_journal::ComponentChangeKind::Mutated,
                    value: Some(&value as &dyn Any),
                },
            );
        }
        Ok(value)
    }

    /// Overwrite `entity`'s `T` in place under a shared borrow. See
    /// [`World::update_shared`] for the contract.
    ///
    /// # Safety
    ///
    /// As [`World::update_shared`].
    #[inline]
    pub(crate) unsafe fn write_shared<T: SharedPlain>(&self, entity: Entity, value: T) -> Result<(), SharedMiss> {
        unsafe { self.update_shared::<T>(entity, |v| *v = value) }.map(|_| ())
    }

    /// Copy out `entity`'s `T`, consistent even while shared writes to it run.
    /// Retries while a writer holds the row; never blocks a writer.
    pub(crate) fn read_shared<T: SharedPlain>(&self, entity: Entity) -> Result<T, SharedMiss> {
        let slot = self.shared_slot::<T>(entity)?;
        let seq = self.stripes().of(slot as usize);
        let mut spins = 0u32;
        loop {
            let s1 = seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                // SAFETY: atomic word loads of a live row; kept only if the
                // sequence did not move.
                let copy = unsafe { load_words::<T>(slot) };
                fence(Ordering::Acquire);
                if seq.load(Ordering::Relaxed) == s1 {
                    // SAFETY: an unmoved even sequence means `copy` is one
                    // whole value some writer (or the initial insert) stored.
                    return Ok(unsafe { copy.assume_init() });
                }
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// The world's stripes type, for the `World` field.
#[doc(hidden)]
pub type SharedStripesCell = std::sync::OnceLock<SharedStripes>;

#[allow(dead_code)]
fn _id_is_used(_: ComponentId) {}

// ---------------------------------------------------------------------------
// Compile-time enforcement of the contract
// ---------------------------------------------------------------------------

/// A world seen only through shared access: the three shared calls, change
/// journals, and nothing else. There is **no** `get`, query or `Deref` to
/// [`World`], so code holding a `&SharedView` cannot take a plain `&T` of a
/// component that a shared writer may be storing to; that is the contract of
/// the `unsafe` methods above, turned into "the call does not exist".
///
/// Obtained two ways, both of which make a plain `&World` unobtainable for as
/// long as the view lives: [`World::shared_view`] (borrows the world
/// exclusively for the view's lifetime, for a phase of a frame) and
/// [`SharedWorld::shared`] (a read lock; the plain world is reachable only
/// through [`SharedWorld::exclusive`], the write lock, which excludes every
/// view).
#[repr(transparent)]
pub struct SharedView(World);

impl SharedView {
    #[inline]
    fn of(world: &World) -> &SharedView {
        // SAFETY: `repr(transparent)` over `World`.
        unsafe { &*(world as *const World as *const SharedView) }
    }

    /// Overwrite `entity`'s `T` in place. See the module docs.
    #[inline]
    pub fn write<T: SharedPlain>(&self, entity: Entity, value: T) -> Result<(), SharedMiss> {
        // SAFETY: a `SharedView` offers no plain read of any component.
        unsafe { self.0.write_shared(entity, value) }
    }

    /// Read-modify-write `entity`'s `T` in place; `f` runs inside the row's
    /// stripe (keep it short) and the value written is returned.
    #[inline]
    pub fn update<T: SharedPlain>(&self, entity: Entity, f: impl FnOnce(&mut T)) -> Result<T, SharedMiss> {
        // SAFETY: as `write`.
        unsafe { self.0.update_shared(entity, f) }
    }

    /// A consistent copy of `entity`'s `T`.
    #[inline]
    pub fn read<T: SharedPlain>(&self, entity: Entity) -> Result<T, SharedMiss> {
        self.0.read_shared(entity)
    }

    /// Whether `entity` is alive. (Liveness changes only under `&mut World`.)
    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.0.is_alive(entity)
    }

    /// Start journaling `T` and return a cursor; see [`crate::change_journal`].
    pub fn open_change_cursor<T: Component>(&self) -> crate::change_journal::ChangeCursor {
        self.0.open_change_cursor::<T>()
    }

    /// Changes to a journaled component since `cursor` last read.
    pub fn read_changes(
        &self,
        cursor: &mut crate::change_journal::ChangeCursor,
        out: &mut Vec<crate::change_journal::ComponentChange>,
    ) -> crate::change_journal::ChangeRead {
        self.0.read_changes(cursor, out)
    }
}

impl World {
    /// Borrow the world exclusively and view it through shared access only,
    /// for a phase in which several threads read and write plain-data
    /// components together. The `&mut` borrow lasts as long as the returned
    /// view, so plain reads, queries and structural changes are compile errors
    /// until it ends:
    ///
    /// ```compile_fail
    /// # extern crate scenedb_api as pulsar_scenedb;
    /// # use pulsar_scenedb::*;
    /// # #[derive(Clone, Copy)] #[repr(C)] struct P([f32; 4]);
    /// # unsafe impl SharedPlain for P {}
    /// let mut world = World::new();
    /// let e = world.spawn();
    /// let view = world.shared_view();
    /// let _ = world.get::<P>(e); // error: the world is borrowed by `view`
    /// view.is_alive(e);
    /// ```
    pub fn shared_view(&mut self) -> &SharedView {
        SharedView::of(self)
    }
}

/// A [`World`] behind a lock whose only shared mode is a [`SharedView`]:
/// many threads write and read plain-data components concurrently
/// ([`SharedWorld::shared`], a read lock), while anything else (queries,
/// plain `get`, spawn, despawn, GPU flush) takes [`SharedWorld::exclusive`],
/// the write lock, which excludes every view. There is no way to hold a plain
/// `&World` beside a view, so the shared calls are safe to offer.
///
/// ```compile_fail
/// # extern crate scenedb_api as pulsar_scenedb;
/// # use pulsar_scenedb::*;
/// let w = SharedWorld::new(World::new());
/// let view = w.shared();
/// let _ = view.get::<u32>(Entity::DANGLING); // no such method on a view
/// ```
pub struct SharedWorld(std::sync::RwLock<World>);

/// The read lock of a [`SharedWorld`]; derefs to [`SharedView`].
pub struct SharedGuard<'a>(std::sync::RwLockReadGuard<'a, World>);

impl std::ops::Deref for SharedGuard<'_> {
    type Target = SharedView;
    #[inline]
    fn deref(&self) -> &SharedView {
        SharedView::of(&self.0)
    }
}

impl SharedWorld {
    pub fn new(world: World) -> Self {
        Self(std::sync::RwLock::new(world))
    }

    /// Shared access: concurrent with every other `shared()`, exclusive with `exclusive()`.
    #[inline]
    pub fn shared(&self) -> SharedGuard<'_> {
        SharedGuard(self.0.read().unwrap_or_else(|p| p.into_inner()))
    }

    /// Full access (`&mut World`), exclusive with every `shared()`.
    #[inline]
    pub fn exclusive(&self) -> std::sync::RwLockWriteGuard<'_, World> {
        self.0.write().unwrap_or_else(|p| p.into_inner())
    }

    pub fn into_inner(self) -> World {
        self.0.into_inner().unwrap_or_else(|p| p.into_inner())
    }
}
