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
//! A stripe is a `u64` sequence number on its own cache line (64 bits: a
//! 32-bit one would repeat after 2^31 writes, which a hot row reaches in under a
//! minute, and a reader paused across that many writes would accept a torn copy).
//! A row maps to a stripe by hashing its entity index, so every component of one
//! entity shares a stripe: writers of the same GPU-mirror row (components can share
//! one buffer row) are serialised, not only writers of the same value. A writer takes the stripe by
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
//! | change journal | lock-free staging lanes (only for a component someone opened a cursor on), drained in claim order by the next journal access; recorded after the value is published, so a reader that sees an entry reads that write or a later one |
//! | object subscriptions | callbacks get the value just written (a local copy), never the shared slot; delivered in per-row commit order (a second per-stripe flag is held from before the store until after the callbacks, which run outside the sequence, so a callback may read but must not write a row of its own stripe). The world's `ObjectResolver` receives `&World`: it must not read a component that is written shared |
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

use crate::change_journal::{ComponentChangeKind, StagedChanges};
use crate::component::{component_id, Component, ComponentId};
use crate::entity::Entity;
use crate::world::World;
use std::any::Any;
use std::cell::UnsafeCell;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Marks a component type as plain data: copyable bytewise, with no `Drop`,
/// no pointers, no handles.
///
/// Values whose size is a multiple of 4 and alignment at least 4 move as
/// 32-bit words (the fast case: `Transform`, vectors, matrices); anything else
/// moves byte by byte, which is correct but slower. Zero-sized types are
/// refused at compile time.
///
/// # Safety
///
/// The implementor guarantees that `Self` is `Copy` with no `Drop` glue, no
/// handle fields (the handle ledger is not consulted by shared writes; this
/// is debug-asserted), and **no padding bytes**: every byte of the value is an
/// initialized part of a field (a `#[repr(C)]` struct of `f32`s, an array of
/// integers). Values move as raw integers, and reading a padding byte as one is
/// undefined behavior.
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
struct Stripe {
    seq: AtomicU64,
    /// Held from before a write's store until its subscriptions have been
    /// told, so notifications of one row arrive in commit order. Taken only
    /// when the world has object subscriptions.
    order: AtomicBool,
}

/// A world's shared-access state: seqlock stripes and the journal staging
/// queue's handle. Created by the first shared call.
#[doc(hidden)]
pub struct SharedStripes {
    stripes: Box<[Stripe]>,
    staged: OnceLock<Arc<StagedChanges>>,
}

impl SharedStripes {
    fn new() -> Self {
        Self {
            stripes: (0..STRIPES).map(|_| Stripe { seq: AtomicU64::new(0), order: AtomicBool::new(false) }).collect(),
            staged: OnceLock::new(),
        }
    }

    /// The stripe of an entity's row: Fibonacci hash of its index, so
    /// neighbouring entities land on different stripes.
    #[inline]
    fn of(&self, entity: Entity) -> &Stripe {
        let h = (entity.index() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.stripes[(h >> 54) as usize]
    }
}

/// A held stripe: released (sequence advanced to the next even number) on
/// drop, also when the update closure or a GPU dispatch unwinds, so a panic
/// can never leave a stripe locked.
struct Held<'a> {
    seq: &'a AtomicU64,
    s: u64,
}

impl Drop for Held<'_> {
    #[inline]
    fn drop(&mut self) {
        self.seq.store(self.s.wrapping_add(2), Ordering::Release);
    }
}

/// Holds a stripe's ordering flag; see [`Stripe::order`].
struct Ordered<'a>(Option<&'a AtomicBool>);

impl Drop for Ordered<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(flag) = self.0 {
            flag.store(false, Ordering::Release);
        }
    }
}

#[inline]
fn lock_order(flag: &AtomicBool) {
    let mut spins = 0u32;
    while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        spins += 1;
        if spins < 512 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

#[inline]
fn lock_stripe(seq: &AtomicU64) -> u64 {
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
        if spins < 512 {
            // Short exponential backoff (capped at 16 pauses): contenders on one hot row stop hammering its
            // cache line, without holding the shared gate long enough to show in the frame thread's wait.
            for _ in 0..(1u32 << spins.min(4)) {
                std::hint::spin_loop();
            }
        } else {
            std::thread::yield_now();
        }
    }
}

/// Whether `T` moves as 32-bit words.
#[inline(always)]
const fn words<T>() -> bool {
    assert!(size_of::<T>() > 0, "SharedPlain: zero-sized types have nothing to share");
    size_of::<T>() % 4 == 0 && std::mem::align_of::<T>() >= 4
}

/// Copy `*src` out with atomic relaxed loads.
///
/// # Safety
/// `src` points at a live `T` whose every concurrent access is atomic.
#[inline]
unsafe fn load_atomic<T>(src: *const T) -> MaybeUninit<T> {
    let mut out = MaybeUninit::<T>::uninit();
    if words::<T>() {
        let (s, d) = (src as *const u32, out.as_mut_ptr() as *mut u32);
        for i in 0..size_of::<T>() / 4 {
            d.add(i).write(AtomicU32::from_ptr(s.add(i) as *mut u32).load(Ordering::Relaxed));
        }
    } else {
        let (s, d) = (src as *const u8, out.as_mut_ptr() as *mut u8);
        for i in 0..size_of::<T>() {
            d.add(i).write(AtomicU8::from_ptr(s.add(i) as *mut u8).load(Ordering::Relaxed));
        }
    }
    out
}

/// Store `*value` with atomic relaxed stores.
///
/// # Safety
/// As [`load_atomic`].
#[inline]
unsafe fn store_atomic<T>(dst: *mut T, value: &T) {
    if words::<T>() {
        let (s, d) = (value as *const T as *const u32, dst as *mut u32);
        for i in 0..size_of::<T>() / 4 {
            AtomicU32::from_ptr(d.add(i)).store(s.add(i).read(), Ordering::Relaxed);
        }
    } else {
        let (s, d) = (value as *const T as *const u8, dst as *mut u8);
        for i in 0..size_of::<T>() {
            AtomicU8::from_ptr(d.add(i)).store(s.add(i).read(), Ordering::Relaxed);
        }
    }
}

impl World {
    #[inline]
    fn stripes(&self) -> &SharedStripes {
        self.shared_stripes.get_or_init(SharedStripes::new)
    }

    /// Address of `entity`'s `T`, or why there is none. Valid while `&self`.
    #[inline]
    fn shared_slot<T: SharedPlain>(&self, cid: ComponentId, entity: Entity) -> Result<*mut T, SharedMiss> {
        const { let _ = words::<T>(); }
        let slot = self.entity_slots.get(entity.index() as usize).ok_or(SharedMiss::Dead)?;
        if slot.generation != entity.generation() {
            return Err(SharedMiss::Dead);
        }
        let arch = &self.archetypes[slot.archetype.0 as usize];
        // A despawned slot keeps its old archetype and row until reused: the generation
        // matching is not enough, the row must still belong to this very entity.
        if arch.entities.get(slot.row as usize) != Some(&entity) {
            return Err(SharedMiss::Dead);
        }
        let col = arch.columns.get(cid.0 as usize).and_then(|c| c.as_ref()).ok_or(SharedMiss::Missing)?;
        let col = col
            .as_any()
            .downcast_ref::<crate::component::Column<T>>()
            .ok_or(SharedMiss::Missing)?;
        // `Vec::as_ptr` returns the allocation's own pointer (no intermediate slice
        // reference is formed), which keeps write provenance. Not checked under
        // Miri: the implementation is a dynamically loaded library.
        Ok(unsafe { col.data.as_ptr().add(slot.row as usize) as *mut T })
    }

    /// Read-modify-write `entity`'s `T` in place under a shared borrow and
    /// return the value written. `f` runs inside the row's stripe.
    ///
    /// # Safety
    ///
    /// For the lifetime of any shared write to `T`, every concurrent read of
    /// `T` from this world must be [`World::read_shared`]. Holding `&World`
    /// already excludes structural changes. [`SharedView`] makes this a type.
    pub(crate) unsafe fn update_shared<T: SharedPlain>(
        &self,
        entity: Entity,
        f: impl FnOnce(&mut T),
    ) -> Result<T, SharedMiss> {
        let cid = component_id::<T>();
        let slot = self.shared_slot::<T>(cid, entity)?;
        debug_assert!(
            crate::handle_ledger::collect_fn_for(cid).is_none(),
            "a SharedPlain component must hold no handles"
        );
        Ok(unsafe { self.commit_shared::<T>(cid, slot, entity, f) })
    }

    /// The write itself, once the row is resolved: stripe, store, hooks.
    ///
    /// # Safety
    /// As [`World::update_shared`]; `slot` is `entity`'s `T` as `shared_slot` returned it for this world,
    /// with no structural change since.
    #[inline]
    pub(crate) unsafe fn commit_shared<T: SharedPlain>(
        &self,
        cid: ComponentId,
        slot: *mut T,
        entity: Entity,
        f: impl FnOnce(&mut T),
    ) -> T {
        let stripes = self.stripes();
        let stripe = stripes.of(entity);
        // Subscriptions are told in commit order: the ordering flag is taken before the
        // stripe and dropped after the callbacks (declared first, so dropped last).
        let subscribed = self.object_subscriptions.is_some();
        let _order = Ordered(subscribed.then(|| &stripe.order));
        if subscribed {
            lock_order(&stripe.order);
        }
        let s = lock_stripe(&stripe.seq);
        // Released on drop, also if `f` or a dispatch panics.
        let held = Held { seq: &stripe.seq, s };
        fence(Ordering::Release);
        // SAFETY: stripe held: no other shared writer of this row; readers
        // validate against the sequence.
        let mut value = unsafe { load_atomic::<T>(slot).assume_init() };
        f(&mut value);
        unsafe { store_atomic(slot, &value) };
        // GPU mirror inside the stripe so mirror and row agree on the last writer; the
        // stripe is per entity, so components sharing a buffer row are serialised too.
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            for dispatch in crate::gpu::world_mirror::dispatch_for(cid).unwrap_or_default() {
                dispatch(mirror, entity.index(), &value as *const T as *const (), true);
            }
        }
        drop(held);

        if let Some(shared) = &self.change_tracker {
            shared.lock().record_component_change(entity, cid, 0, Vec::new());
        }
        if let Some(journals) = self.change_journals.get() {
            // Lock-free: staged, drained in order by the next journal access. Only for a
            // component somebody opened a cursor on; the rest costs one bit test.
            let staged = stripes
                .staged
                .get_or_init(|| Arc::clone(&crate::change_journal::lock(journals).staged));
            if staged.is_watched(cid) && !(staged.is_coalesced(cid) && staged.mark_dirty(cid, entity)) {
                let lane = thread_hint();
                // Never take the journals' lock here: this runs inside the shared gate, and a drain of a
                // full lane under it is what made the frame wait 150 us. A lane that stays full means the
                // backlog exceeds the ring; the cursors are told to rescan, as for any lagging reader.
                if !staged.push(lane, cid, entity, ComponentChangeKind::Mutated)
                    && !staged.push_waiting(lane, cid, entity, ComponentChangeKind::Mutated)
                {
                    staged.mark_overflow();
                }
            }
        }
        if !subscribed {
            return value;
        }
        if let Some((object, callbacks)) = self.object_subscribers(entity) {
            crate::object_subscriptions::deliver(
                &callbacks,
                object,
                crate::object_subscriptions::ObjectChange {
                    entity,
                    component: cid,
                    kind: ComponentChangeKind::Mutated,
                    value: Some(&value as &dyn Any),
                },
            );
        }
        value
    }

    /// Overwrite `entity`'s `T` in place under a shared borrow.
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
    #[inline]
    pub(crate) fn read_shared<T: SharedPlain>(&self, entity: Entity) -> Result<T, SharedMiss> {
        let slot = self.shared_slot::<T>(component_id::<T>(), entity)?;
        let seq = &self.stripes().of(entity).seq;
        let mut spins = 0u32;
        loop {
            let s1 = seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                // SAFETY: atomic loads of a live row; kept only if the
                // sequence did not move.
                let copy = unsafe { load_atomic::<T>(slot) };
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
pub type SharedStripesCell = OnceLock<SharedStripes>;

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
/// [`SharedWorld::shared`].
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

    /// [`open_change_cursor`](Self::open_change_cursor) for a consumer that wants "what changed since I last
    /// looked": shared writes to `T` are coalesced, so any number of writes to one entity between two reads give
    /// one `Mutated` record, and a write costs a load once the entity is already marked. Applies to every cursor
    /// on `T`; the order of `Mutated` records among entities is by index. Inserts and removes keep their order.
    pub fn open_change_cursor_coalesced<T: Component>(&self) -> crate::change_journal::ChangeCursor {
        self.0.open_change_cursor_coalesced::<T>()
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
    /// See [`SharedView::open_change_cursor_coalesced`].
    pub fn open_change_cursor_coalesced<T: Component>(&self) -> crate::change_journal::ChangeCursor {
        let cursor = self.open_change_cursor::<T>();
        if let Some(journals) = self.change_journals.get() {
            let staged = Arc::clone(&crate::change_journal::lock(journals).staged);
            staged.watch_coalesced(component_id::<T>());
        }
        cursor
    }

    /// Borrow the world exclusively and view it through shared access only,
    /// for a phase in which several threads read and write plain-data
    /// components together. The `&mut` borrow lasts as long as the returned
    /// view, so plain reads, queries and structural changes are compile errors
    /// until it ends (`world.get::<T>(e)` while `view` is alive does not
    /// compile: the world is borrowed by `view`).
    pub fn shared_view(&mut self) -> &SharedView {
        SharedView::of(self)
    }
}

// ---------------------------------------------------------------------------
// SharedWorld: a writer-preferring, reader-sharded gate
// ---------------------------------------------------------------------------

const SHARDS: usize = 32;

#[repr(align(64))]
struct Shard(AtomicU32);

/// Readers announce themselves on one of 32 cache-line shards chosen by
/// thread (no shared counter to bounce); a writer sets `writer`, which new
/// readers see and wait on, then waits for the shards to drain. Dekker-style
/// with sequentially consistent accesses on both sides.
struct Gate {
    shards: [Shard; SHARDS],
    writer: AtomicBool,
    writers: Mutex<()>,
}


impl Gate {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Shard(AtomicU32::new(0))),
            writer: AtomicBool::new(false),
            writers: Mutex::new(()),
        }
    }

    #[inline]
    fn enter_shared(&self) -> usize {
        // No state: the stack address tells threads apart (stacks are megabytes apart).
        let i = thread_hint() & (SHARDS - 1);
        loop {
            let before = self.shards[i].0.fetch_add(1, Ordering::SeqCst);
            if before >= u32::MAX / 2 {
                // Guards leaked with `mem::forget`: refuse, rather than let the count wrap to
                // zero while a view is still usable.
                self.shards[i].0.fetch_sub(1, Ordering::SeqCst);
                panic!("SharedWorld: too many shared guards held or leaked on one shard");
            }
            if !self.writer.load(Ordering::SeqCst) {
                return i;
            }
            self.shards[i].0.fetch_sub(1, Ordering::SeqCst);
            let mut spins = 0u32;
            while self.writer.load(Ordering::Acquire) {
                spins += 1;
                if spins < 100 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
    }

    #[inline]
    fn leave_shared(&self, shard: usize) {
        self.shards[shard].0.fetch_sub(1, Ordering::Release);
    }

    fn enter_exclusive(&self) -> std::sync::MutexGuard<'_, ()> {
        let guard = self.writers.lock().unwrap_or_else(|p| p.into_inner());
        self.writer.store(true, Ordering::SeqCst);
        let mut spins = 0u32;
        while self.shards.iter().any(|s| s.0.load(Ordering::SeqCst) != 0) {
            spins += 1;
            if spins < 200 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        guard
    }
}

/// A [`World`] behind a gate whose only shared mode is a [`SharedView`]:
/// many threads write and read plain-data components concurrently
/// ([`SharedWorld::shared`]), while anything else (queries, plain `get`,
/// spawn, despawn, GPU flush) takes [`SharedWorld::exclusive`], which excludes
/// every view. There is no way to hold a plain `&World` beside a view, so the
/// shared calls are safe to offer.
///
/// The gate prefers the exclusive side: once `exclusive()` is waiting, new
/// `shared()` callers wait, so a renderer that takes the world every frame is
/// never starved by writers (it waits for the views already inside, which are
/// each a few nanoseconds). As with any lock, a thread holding a `shared()`
/// guard must not call `shared()` or `exclusive()` again.
pub struct SharedWorld {
    world: UnsafeCell<World>,
    gate: Gate,
}

// SAFETY: access to `world` is mediated by `gate`: shared guards give only a
// `SharedView` (atomic-protocol access), exclusive guards exclude them.
unsafe impl Sync for SharedWorld where World: Send + Sync {}
unsafe impl Send for SharedWorld where World: Send {}

/// A shared hold on a [`SharedWorld`]; derefs to [`SharedView`].
pub struct SharedGuard<'a> {
    world: &'a SharedWorld,
    shard: usize,
}

impl std::ops::Deref for SharedGuard<'_> {
    type Target = SharedView;
    #[inline]
    fn deref(&self) -> &SharedView {
        // SAFETY: the gate excludes `&mut World` while this guard lives.
        SharedView::of(unsafe { &*self.world.world.get() })
    }
}

impl Drop for SharedGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.world.gate.leave_shared(self.shard);
    }
}

/// Exclusive hold on a [`SharedWorld`]; derefs to [`World`].
pub struct ExclusiveGuard<'a> {
    world: &'a SharedWorld,
    _writers: std::sync::MutexGuard<'a, ()>,
}

impl std::ops::Deref for ExclusiveGuard<'_> {
    type Target = World;
    fn deref(&self) -> &World {
        // SAFETY: exclusive by the gate.
        unsafe { &*self.world.world.get() }
    }
}

impl std::ops::DerefMut for ExclusiveGuard<'_> {
    fn deref_mut(&mut self) -> &mut World {
        // SAFETY: exclusive by the gate.
        unsafe { &mut *self.world.world.get() }
    }
}

impl Drop for ExclusiveGuard<'_> {
    fn drop(&mut self) {
        self.world.gate.writer.store(false, Ordering::SeqCst);
    }
}

impl SharedWorld {
    pub fn new(world: World) -> Self {
        Self { world: UnsafeCell::new(world), gate: Gate::new() }
    }

    /// Shared access: concurrent with every other `shared()`, exclusive with `exclusive()`.
    #[inline]
    pub fn shared(&self) -> SharedGuard<'_> {
        SharedGuard { world: self, shard: self.gate.enter_shared() }
    }

    /// Full access (`&mut World`), exclusive with every `shared()`.
    pub fn exclusive(&self) -> ExclusiveGuard<'_> {
        ExclusiveGuard { world: self, _writers: self.gate.enter_exclusive() }
    }

    pub fn into_inner(self) -> World {
        self.world.into_inner()
    }
}

/// A per-thread hash with no state: the address of a stack local (stacks are
/// megabytes apart), mixed. Used to pick a gate shard and a staging lane.
#[inline(always)]
fn thread_hint() -> usize {
    let marker = 0u8;
    ((&marker as *const u8 as usize >> 12).wrapping_mul(0x9E37_79B9)) >> 7
}

// ---------------------------------------------------------------------------
// Resolved slots
// ---------------------------------------------------------------------------

/// One entity's `T`, looked up once and written many times.
///
/// [`SharedView::write`] resolves the row (entity table, archetype, column, a type check) on every call. A
/// slot does that once; each write after it is the stripe, the store and the hooks. It borrows the view it was
/// made from, and structural changes need `&mut World`, so the row cannot move while a slot is alive: no
/// revalidation is needed and none is done.
///
/// ```ignore
/// let g = world.shared();
/// let slot = g.slot::<Transform>(entity)?;
/// for t in updates { slot.write(t); }
/// ```
pub struct SharedSlot<'v, T: SharedPlain> {
    world: &'v World,
    cid: ComponentId,
    ptr: *mut T,
    entity: Entity,
}

// SAFETY: a slot only performs the striped shared write/read, which is what makes them thread-safe.
unsafe impl<T: SharedPlain + Send> Send for SharedSlot<'_, T> {}
unsafe impl<T: SharedPlain + Send> Sync for SharedSlot<'_, T> {}

impl<'v, T: SharedPlain> SharedSlot<'v, T> {
    /// Overwrite the value.
    #[inline]
    pub fn write(&self, value: T) {
        // SAFETY: the view offers no plain read; `ptr` was resolved against this world and the borrow
        // excludes structural change.
        unsafe { self.world.commit_shared::<T>(self.cid, self.ptr, self.entity, |v| *v = value) };
    }

    /// Read-modify-write; `f` runs inside the row's stripe. Returns the value written.
    #[inline]
    pub fn update(&self, f: impl FnOnce(&mut T)) -> T {
        unsafe { self.world.commit_shared::<T>(self.cid, self.ptr, self.entity, f) }
    }

    /// A consistent copy of the value.
    #[inline]
    pub fn read(&self) -> T {
        self.world.read_resolved::<T>(self.ptr, self.entity)
    }

    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }
}

impl World {
    #[inline]
    fn read_resolved<T: SharedPlain>(&self, slot: *mut T, entity: Entity) -> T {
        let seq = &self.stripes().of(entity).seq;
        let mut spins = 0u32;
        loop {
            let s1 = seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                let copy = unsafe { load_atomic::<T>(slot) };
                fence(Ordering::Acquire);
                if seq.load(Ordering::Relaxed) == s1 {
                    return unsafe { copy.assume_init() };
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

impl SharedView {
    /// Look up `entity`'s `T` once, for repeated writes and reads; see [`SharedSlot`].
    #[inline]
    pub fn slot<T: SharedPlain>(&self, entity: Entity) -> Result<SharedSlot<'_, T>, SharedMiss> {
        let cid = component_id::<T>();
        let ptr = self.0.shared_slot::<T>(cid, entity)?;
        Ok(SharedSlot { world: &self.0, cid, ptr, entity })
    }
}

impl SharedWorld {
    /// Overwrite many entities' `T` with one gate entry per chunk of 64, instead of one per write.
    ///
    /// Entering and leaving the shared gate costs two atomic read-modify-writes, which on a fast write is
    /// most of its price. A chunk is short enough that an exclusive taker (the frame) waits for at most 64
    /// writes. Returns how many entities were skipped because they were dead or lacked a `T`.
    pub fn write_many<T: SharedPlain>(&self, items: &[(Entity, T)]) -> usize {
        let mut missed = 0;
        for chunk in items.chunks(64) {
            let g = self.shared();
            for &(e, v) in chunk {
                if g.write(e, v).is_err() {
                    missed += 1;
                }
            }
        }
        missed
    }
}
