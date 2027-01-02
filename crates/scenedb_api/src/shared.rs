//! Shared-reference component access: write a fixed-size plain-data component
//! through `&World`, from several threads at once, while other threads read it
//! through the same `&World`.
//!
//! # The rule is a type
//!
//! A component that is written shared is stored as a [`SharedCell<V>`] (or a
//! newtype over one, [`shared_component!`](crate::shared_component)). The
//! value sits in an `UnsafeCell` beside its own sequence number, and the only
//! read through `&SharedCell<V>` is [`SharedCell::load`], an atomic seqlock
//! copy. So `get`, queries and reflected reads keep working under `&World`
//! and hand out `&SharedCell<V>`, but **no `&V` can be obtained from a shared
//! borrow**: code that used to read fields of the component no longer
//! compiles. A plain `&mut V` exists only through `&mut World`, which excludes
//! every shared writer.
//!
//! Structural changes (spawn, despawn, adding or removing components, column
//! growth) still need `&mut World`.
//!
//! # Cost
//!
//! * A read: two loads of the row's sequence and the value as relaxed words.
//!   No store.
//! * A write: one compare-exchange on the row's own sequence (no other row is
//!   touched), the words, one release store, one `SeqCst` fence, then a load
//!   or two per attached hook once the entity is already marked (below).
//! * Memory: 8 bytes per row (the sequence).
//!
//! # The protocol (a per-row seqlock)
//!
//! A writer takes the row by compare-exchanging an even sequence to the next
//! odd one, stores the value as relaxed atomic words, and publishes by storing
//! the following even number with release ordering. A reader loads the
//! sequence (acquire), copies the words (relaxed atomic loads), fences
//! (acquire) and loads the sequence again; it keeps the copy only if both
//! loads were equal and even (Boehm, "Can Seqlocks Get Along With Programming
//! Language Memory Models?", MSPC 2012).
//!
//! # Write hooks
//!
//! | hook | what a shared write does |
//! |---|---|
//! | GPU mirror | marks the entity dirty. `World::flush_gpu_mirror` reads each marked row once (a whole committed value) and uploads it, so writers never touch the mirror's locks |
//! | change tracker | marks the entity dirty; folded into the tracker by its next lock |
//! | change journal | coalesced cursor: marks the entity dirty; plain cursor: stages one record lock-free |
//! | object subscriptions | callbacks get a copy of the value written, in per-row commit order (a callback may read but must not write a row of its own stripe) |
//! | handle ledger | not supported (the [`SharedPlain`] contract: no handles) |
//!
//! A mark is one bit per entity. The writer's `SeqCst` fence between storing
//! the value and testing the bit, against the fence after a consumer clears
//! it, means a consumer that does not see the new value will see the mark.
//!
//! # Batches
//!
//! [`SharedView::write_batch`] commits up to [`MAX_BATCH`] rows that a GPU
//! flush uploads either all or none of, and that (being under one borrow of
//! the world) no `&mut World` holder can see half of. A concurrent `&World`
//! reader can.

use crate::change_journal::{ComponentChangeKind, StagedChanges};
use crate::component::{component_id, Component, ComponentId};
use crate::entity::Entity;
use crate::world::World;
use std::any::Any;
use std::cell::UnsafeCell;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{fence, AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Marks a value type as plain data: copyable bytewise, with no `Drop`, no
/// pointers, no handles.
///
/// Values whose size is a multiple of 4 and alignment at least 4 move as
/// 32-bit words (the fast case: transforms, vectors, matrices); anything else
/// moves byte by byte, which is correct but slower. Zero-sized types are
/// refused at compile time.
///
/// # Safety
///
/// The implementor guarantees that `Self` is `Copy` with no `Drop` glue, no
/// handle fields (the handle ledger is not consulted by shared writes; this
/// is debug-asserted), and **no padding bytes**: every byte of the value is an
/// initialized part of a field. Values move as raw integers, and reading a
/// padding byte as one is undefined behavior.
pub unsafe trait SharedPlain: Component + Copy {}

/// A component value that may be written through `&World`. See the module docs.
///
/// Store it as a component (`world.insert(e, SharedCell::new(v))`), or wrap it
/// in a named component with [`shared_component!`](crate::shared_component).
#[repr(C)]
pub struct SharedCell<V: SharedPlain> {
    /// First, so a pointer to the cell is a pointer to the value (GPU mirror
    /// dispatch functions read it as one).
    value: UnsafeCell<V>,
    /// Odd while a writer holds the row. 64 bits: a 32-bit one would repeat
    /// after 2^31 writes, which a hot row reaches in minutes.
    seq: AtomicU64,
}

// SAFETY: every access to `value` through `&Self` is atomic under the seqlock
// protocol; plain access needs `&mut Self`.
unsafe impl<V: SharedPlain> Sync for SharedCell<V> {}

impl<V: SharedPlain> SharedCell<V> {
    #[inline]
    pub fn new(value: V) -> Self {
        const { let _ = words::<V>(); }
        Self { value: UnsafeCell::new(value), seq: AtomicU64::new(0) }
    }

    /// A consistent copy of the value, also while shared writes to it run.
    /// Retries while a writer holds the row; never blocks a writer.
    ///
    /// Do not call it from inside an `update` closure of the same row.
    #[inline]
    pub fn load(&self) -> V {
        let mut spins = 0u32;
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                // SAFETY: atomic loads of a live value; kept only if the
                // sequence did not move.
                let copy = unsafe { load_atomic::<V>(self.value.get()) };
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Relaxed) == s1 {
                    // SAFETY: an unmoved even sequence means `copy` is one
                    // whole value some writer (or the constructor) stored.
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

    /// The value, for a holder of `&mut` (no shared writer can exist): no
    /// atomics, the cost of a plain field.
    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        self.value.get_mut()
    }

    /// Overwrite through `&mut`.
    #[inline]
    pub fn set(&mut self, value: V) {
        *self.value.get_mut() = value;
    }

    #[inline]
    pub fn into_inner(self) -> V {
        self.value.into_inner()
    }

    /// Read-modify-write under the row's sequence. Private: a write that
    /// skipped the world's hooks would be invisible to journals and the GPU.
    #[inline]
    fn commit(&self, f: impl FnOnce(&mut V)) -> V {
        let s = lock_seq(&self.seq);
        // Released on drop, also if `f` panics (the old value stays).
        let held = Held { seq: &self.seq, s };
        fence(Ordering::Release);
        // SAFETY: the sequence is held: no other writer of this row; readers
        // validate against it.
        let mut value = unsafe { load_atomic::<V>(self.value.get()).assume_init() };
        f(&mut value);
        // SAFETY: as above; the pointer comes from the `UnsafeCell`.
        unsafe { store_atomic(self.value.get(), &value) };
        drop(held);
        value
    }
}

impl<V: SharedPlain> Clone for SharedCell<V> {
    fn clone(&self) -> Self {
        Self::new(self.load())
    }
}

impl<V: SharedPlain + Default> Default for SharedCell<V> {
    fn default() -> Self {
        Self::new(V::default())
    }
}

impl<V: SharedPlain + PartialEq> PartialEq for SharedCell<V> {
    fn eq(&self, other: &Self) -> bool {
        self.load() == other.load()
    }
}

impl<V: SharedPlain + std::fmt::Debug> std::fmt::Debug for SharedCell<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.load().fmt(f)
    }
}

/// A component that is written shared: a [`SharedCell`], or a newtype over one.
/// Implement it with [`shared_component!`](crate::shared_component).
///
/// # Safety
///
/// `Self` is `SharedCell<Self::Value>` or a `repr(transparent)` wrapper of it,
/// and `cell` returns that cell.
pub unsafe trait SharedComponent: Component {
    type Value: SharedPlain;
    fn cell(&self) -> &SharedCell<Self::Value>;
    fn from_value(value: Self::Value) -> Self;
}

// SAFETY: it is the cell.
unsafe impl<V: SharedPlain> SharedComponent for SharedCell<V> {
    type Value = V;
    #[inline]
    fn cell(&self) -> &SharedCell<V> {
        self
    }
    #[inline]
    fn from_value(value: V) -> Self {
        Self::new(value)
    }
}

/// Declare a named shared-writable component over a [`SharedPlain`] value.
///
/// ```ignore
/// pulsar_scenedb::shared_component! {
///     #[derive(Clone, Debug, Default, PartialEq)]
///     pub struct Transform(TransformValue);
/// }
/// ```
///
/// The type derefs to [`SharedCell`] (`load`, `get_mut`, `set`) and has
/// `new(value)`; write it from threads with
/// `world.shared_view().write::<Transform>(entity, value)`.
#[macro_export]
macro_rules! shared_component {
    ($(#[$meta:meta])* $vis:vis struct $name:ident($value:ty);) => {
        $(#[$meta])*
        #[repr(transparent)]
        $vis struct $name($crate::SharedCell<$value>);

        impl $name {
            #[inline]
            $vis fn new(value: $value) -> Self {
                Self($crate::SharedCell::new(value))
            }
        }

        impl ::core::ops::Deref for $name {
            type Target = $crate::SharedCell<$value>;
            #[inline]
            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl ::core::ops::DerefMut for $name {
            #[inline]
            fn deref_mut(&mut self) -> &mut Self::Target {
                &mut self.0
            }
        }

        // SAFETY: a transparent wrapper of the cell.
        unsafe impl $crate::SharedComponent for $name {
            type Value = $value;
            #[inline]
            fn cell(&self) -> &$crate::SharedCell<$value> {
                &self.0
            }
            #[inline]
            fn from_value(value: $value) -> Self {
                Self::new(value)
            }
        }
    };
}

/// Give a shared component the GPU columns its value type declares with
/// `#[derive(SceneStore)]`. (A dispatch function registered by hand for the
/// component's own id needs no forwarding: its data pointer is the component,
/// and it reads through [`SharedCell::load`].)
#[cfg(feature = "gpu")]
#[macro_export]
macro_rules! shared_gpu_forward {
    ($component:ty) => {
        const _: () = {
            fn dispatch(mirror: &$crate::gpu::GpuMirrorHandle, row: u32, data: *const (), first: bool) {
                let id = $crate::component::component_id::<<$component as $crate::SharedComponent>::Value>();
                for f in $crate::gpu::world_mirror::dispatch_for(id).unwrap_or_default() {
                    // The component starts with its value, so `data` points at one.
                    f(mirror, row, data, first);
                }
            }
            fn clear(mirror: &$crate::gpu::GpuMirrorHandle, row: u32) {
                let id = $crate::component::component_id::<<$component as $crate::SharedComponent>::Value>();
                for f in $crate::gpu::world_mirror::clear_dispatch_for(id).unwrap_or_default() {
                    f(mirror, row);
                }
            }
            $crate::pulsar_reflection::inventory::submit! {
                $crate::gpu::GpuMirrorRegistration {
                    component_id: $crate::component::component_id::<$component>,
                    dispatch,
                }
            }
            $crate::pulsar_reflection::inventory::submit! {
                $crate::gpu::GpuClearRegistration {
                    component_id: $crate::component::component_id::<$component>,
                    clear,
                }
            }
        };
    };
}

/// Why a shared access did nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedMiss {
    /// The entity is dead (or its handle is stale).
    Dead,
    /// The entity has no such component.
    Missing,
}

/// The most rows one [`SharedView::write_batch`] commits, which bounds how long
/// a GPU flush can wait for it.
pub const MAX_BATCH: usize = 16_384;

/// A batch over [`MAX_BATCH`] rows; nothing was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchTooLarge;

const STRIPES: usize = 1024;

/// Per-row locks that are not the value's own sequence.
#[repr(align(64))]
struct Stripe {
    /// Held from before a write until its subscriptions have been told, so
    /// notifications of one row arrive in commit order.
    order: AtomicBool,
    /// Held while one row is read and uploaded to the GPU mirror: components
    /// of one entity can share a buffer row.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    mirror: AtomicBool,
}

/// Rows written shared since the last GPU flush, and how to upload each
/// component type.
#[cfg(feature = "gpu")]
#[expect(clippy::type_complexity, reason = "one lazily set hook for each component")]
struct MirrorPending {
    dirty: StagedChanges,
    flush: Box<[OnceLock<fn(&World, Entity)>]>,
}

#[cfg(feature = "gpu")]
impl MirrorPending {
    fn new() -> Self {
        Self {
            dirty: StagedChanges::new(),
            flush: (0..StagedChanges::WATCHED_IDS).map(|_| OnceLock::new()).collect(),
        }
    }
}

/// A world's shared-access state. Created by the first shared write.
#[doc(hidden)]
pub struct SharedStripes {
    stripes: Box<[Stripe]>,
    staged: OnceLock<Arc<StagedChanges>>,
    /// Batches hold it shared, the mirror drain exclusive.
    commit: Gate,
    #[cfg(feature = "gpu")]
    mirror: OnceLock<MirrorPending>,
}

impl SharedStripes {
    fn new() -> Self {
        Self {
            stripes: (0..STRIPES)
                .map(|_| Stripe { order: AtomicBool::new(false), mirror: AtomicBool::new(false) })
                .collect(),
            staged: OnceLock::new(),
            commit: Gate::new(),
            #[cfg(feature = "gpu")]
            mirror: OnceLock::new(),
        }
    }

    /// The stripe of an entity: Fibonacci hash of its index, so neighbouring
    /// entities land on different stripes.
    #[inline]
    fn of(&self, entity: Entity) -> &Stripe {
        let h = (entity.index() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.stripes[(h >> 54) as usize]
    }
}

/// A held sequence: advanced to the next even number on drop, also when the
/// update closure unwinds.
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

/// A held stripe flag.
struct Flag<'a>(&'a AtomicBool);

impl<'a> Flag<'a> {
    #[inline]
    fn lock(flag: &'a AtomicBool) -> Self {
        let mut spins = 0u32;
        while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
            spins += 1;
            if spins < 512 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        Flag(flag)
    }
}

impl Drop for Flag<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[inline]
fn lock_seq(seq: &AtomicU64) -> u64 {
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
    size_of::<T>().is_multiple_of(4) && std::mem::align_of::<T>() >= 4
}

/// Copy `*src` out with atomic relaxed loads.
///
/// # Safety
/// `src` points at a live `T` whose every concurrent access is atomic.
#[inline]
unsafe fn load_atomic<T>(src: *const T) -> MaybeUninit<T> {
    let mut out = MaybeUninit::<T>::uninit();
    // SAFETY: by the caller's contract `src` is live and only accessed atomically. `words` guarantees the
    // size and alignment of the `u32` path, and `SharedPlain` has no padding.
    unsafe {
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
    }
    out
}

/// Store `*value` with atomic relaxed stores.
///
/// # Safety
/// As [`load_atomic`], and `dst` comes from an `UnsafeCell`.
#[inline]
unsafe fn store_atomic<T>(dst: *mut T, value: &T) {
    // SAFETY: by the caller's contract `dst` is writable and only accessed atomically. `words` guarantees the
    // size and alignment of the `u32` path, and `value` has no padding to read.
    unsafe {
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
}

/// Upload one shared-written row: the value as committed now.
#[cfg(feature = "gpu")]
fn flush_row<C: SharedComponent>(world: &World, entity: Entity) {
    let Some(mirror) = &world.gpu_mirror else { return };
    let cid = component_id::<C>();
    // Despawned or removed since it was written: the removal cleared the row.
    let Ok(component) = world.shared_lookup::<C>(cid, entity) else { return };
    let Some(dispatches) = crate::gpu::world_mirror::dispatch_for(cid) else { return };
    // Read inside the row lock, so the later of two uploads carries the newer value.
    let _row = Flag::lock(&world.stripes().of(entity).mirror);
    let copy = C::from_value(component.cell().load());
    for dispatch in dispatches {
        dispatch(mirror, entity.index(), &copy as *const C as *const (), false);
    }
}

impl World {
    #[inline]
    fn stripes(&self) -> &SharedStripes {
        self.shared_stripes.get_or_init(SharedStripes::new)
    }

    /// `entity`'s `C`, or why there is none.
    #[inline]
    fn shared_lookup<C: SharedComponent>(&self, cid: ComponentId, entity: Entity) -> Result<&C, SharedMiss> {
        let slot = self.entity_slots.get(entity.index() as usize).ok_or(SharedMiss::Dead)?;
        if slot.generation != entity.generation() {
            return Err(SharedMiss::Dead);
        }
        let arch = &self.archetypes[slot.archetype.0 as usize];
        // A free slot can carry the generation a handle names: the generation matching is
        // not enough, the row must still belong to this very entity.
        if arch.entities.get(slot.row as usize) != Some(&entity) {
            return Err(SharedMiss::Dead);
        }
        arch.columns
            .get(cid.0 as usize)
            .and_then(|c| c.as_ref())
            .and_then(|c| c.as_any().downcast_ref::<crate::component::Column<C>>())
            .map(|col| &col.data[slot.row as usize])
            .ok_or(SharedMiss::Missing)
    }

    /// The write itself, once the row is resolved: commit, then hooks.
    #[inline]
    fn commit_shared<C: SharedComponent>(
        &self,
        cid: ComponentId,
        component: &C,
        entity: Entity,
        f: impl FnOnce(&mut C::Value),
    ) -> C::Value {
        debug_assert!(
            crate::handle_ledger::collect_fn_for(cid).is_none(),
            "a SharedPlain component must hold no handles"
        );
        // Subscriptions are told in commit order: taken before the write, dropped after the callbacks.
        let subscribed = self.object_subscriptions.is_some();
        let _order = subscribed.then(|| Flag::lock(&self.stripes().of(entity).order));
        let value = component.cell().commit(f);
        // Store-load: the value is visible before any hook looks at whether a consumer still has to be told.
        fence(Ordering::SeqCst);
        #[cfg(feature = "gpu")]
        if self.gpu_mirror.is_some() {
            self.stage_mirror::<C>(cid, entity);
        }
        if let Some(tracker) = &self.change_tracker {
            tracker.record_shared(entity, cid);
        }
        if let Some(journals) = self.change_journals.get() {
            // Lock-free: staged, drained in order by the next journal access. Only for a
            // component somebody opened a cursor on; the rest costs one bit test.
            let staged = self
                .stripes()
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
        if subscribed {
            if let Some((object, callbacks)) = self.object_subscribers(entity) {
                let copy = C::from_value(value);
                crate::object_subscriptions::deliver(
                    &callbacks,
                    object,
                    crate::object_subscriptions::ObjectChange {
                        entity,
                        component: cid,
                        kind: ComponentChangeKind::Mutated,
                        value: Some(&copy as &dyn Any),
                    },
                );
            }
        }
        value
    }

    #[cfg(feature = "gpu")]
    #[inline]
    fn stage_mirror<C: SharedComponent>(&self, cid: ComponentId, entity: Entity) {
        let pending = self.stripes().mirror.get_or_init(MirrorPending::new);
        if let Some(flush) = pending.flush.get(cid.0 as usize) {
            flush.get_or_init(|| flush_row::<C> as fn(&World, Entity));
            if pending.dirty.mark_dirty(cid, entity) {
                return;
            }
            pending.dirty.watch_coalesced(cid);
            fence(Ordering::SeqCst);
            if pending.dirty.mark_dirty(cid, entity) {
                return;
            }
        }
        // Beyond what the dirty set tracks (component id 1024, entity index 64 M): upload now.
        flush_row::<C>(self, entity);
    }

    /// Bring the GPU mirror's shadow up to date with every row written shared
    /// since the last call. `flush_gpu_mirror` does this first.
    #[doc(hidden)]
    pub fn drain_shared_mirror(&self) {
        #[cfg(feature = "gpu")]
        {
            let Some(state) = self.shared_stripes.get() else { return };
            let Some(pending) = state.mirror.get() else { return };
            // Waits for batches in flight and holds new ones back: a batch is uploaded whole or not at all.
            let _whole = state.commit.enter_exclusive();
            pending.dirty.drain_dirty(|cid, entity| {
                if let Some(flush) = pending.flush.get(cid.0 as usize).and_then(|f| f.get()) {
                    flush(self, entity);
                }
            });
        }
    }
}

/// The world's stripes type, for the `World` field.
#[doc(hidden)]
pub type SharedStripesCell = OnceLock<SharedStripes>;

// ---------------------------------------------------------------------------
// The writer handle
// ---------------------------------------------------------------------------

/// The writer handle: a world seen as its shared calls. Obtained from
/// [`World::shared_view`] (any `&World`, such as a scene read guard) or
/// [`SharedWorld::shared`].
#[repr(transparent)]
pub struct SharedView(World);

impl SharedView {
    #[inline]
    fn of(world: &World) -> &SharedView {
        // SAFETY: `repr(transparent)` over `World`.
        unsafe { &*(world as *const World as *const SharedView) }
    }

    /// The world, for reads.
    #[inline]
    pub fn world(&self) -> &World {
        &self.0
    }

    /// Overwrite `entity`'s `C`.
    #[inline]
    pub fn write<C: SharedComponent>(&self, entity: Entity, value: C::Value) -> Result<(), SharedMiss> {
        self.update::<C>(entity, |v| *v = value).map(|_| ())
    }

    /// Read-modify-write `entity`'s `C`; `f` runs while the row is held (keep
    /// it short, and do not read the same row from it) and the value written
    /// is returned.
    #[inline]
    pub fn update<C: SharedComponent>(
        &self,
        entity: Entity,
        f: impl FnOnce(&mut C::Value),
    ) -> Result<C::Value, SharedMiss> {
        let cid = component_id::<C>();
        let component = self.0.shared_lookup::<C>(cid, entity)?;
        Ok(self.0.commit_shared(cid, component, entity, f))
    }

    /// A consistent copy of `entity`'s `C`.
    #[inline]
    pub fn read<C: SharedComponent>(&self, entity: Entity) -> Result<C::Value, SharedMiss> {
        Ok(self.0.shared_lookup::<C>(component_id::<C>(), entity)?.cell().load())
    }

    /// Write `items` as one commit: a GPU flush uploads all of them or none,
    /// and no `&mut World` holder sees half. Use it for a group move. Returns
    /// how many entities were skipped (dead, or without a `C`).
    pub fn write_batch<C: SharedComponent>(&self, items: &[(Entity, C::Value)]) -> Result<usize, BatchTooLarge> {
        if items.len() > MAX_BATCH {
            return Err(BatchTooLarge);
        }
        let _whole = self.0.stripes().commit.enter();
        Ok(items.iter().filter(|&&(e, v)| self.write::<C>(e, v).is_err()).count())
    }

    /// Look up `entity`'s `C` once, for repeated writes and reads; see [`SharedSlot`].
    #[inline]
    pub fn slot<C: SharedComponent>(&self, entity: Entity) -> Result<SharedSlot<'_, C>, SharedMiss> {
        let cid = component_id::<C>();
        let component = self.0.shared_lookup::<C>(cid, entity)?;
        Ok(SharedSlot { world: &self.0, cid, component, entity })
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

    /// See [`World::open_change_cursor_coalesced`].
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
    /// [`open_change_cursor`](Self::open_change_cursor) for a consumer that wants "what changed since I last
    /// looked": shared writes to `T` are coalesced, so any number of writes to one entity between two reads give
    /// one `Mutated` record, and a write costs a load once the entity is already marked. Applies to every cursor
    /// on `T`; the order of `Mutated` records among entities is by index. Inserts and removes keep their order.
    pub fn open_change_cursor_coalesced<T: Component>(&self) -> crate::change_journal::ChangeCursor {
        let cursor = self.open_change_cursor::<T>();
        if let Some(journals) = self.change_journals.get() {
            let staged = Arc::clone(&crate::change_journal::lock(journals).staged);
            staged.watch_coalesced(component_id::<T>());
        }
        cursor
    }

    /// The writer handle for this world: shared writes of [`SharedComponent`]s
    /// from any number of threads holding `&World`.
    #[inline]
    pub fn shared_view(&self) -> &SharedView {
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

/// A shared hold on a [`Gate`].
struct Entered<'a>(&'a Gate, usize);

impl Drop for Entered<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.shards[self.1].0.fetch_sub(1, Ordering::Release);
    }
}

/// The exclusive hold on a [`Gate`]; new shared callers wait until it drops.
struct Excluded<'a> {
    gate: &'a Gate,
    _writers: std::sync::MutexGuard<'a, ()>,
}

impl Drop for Excluded<'_> {
    fn drop(&mut self) {
        self.gate.writer.store(false, Ordering::SeqCst);
    }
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
    fn enter(&self) -> Entered<'_> {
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
                return Entered(self, i);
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

    fn enter_exclusive(&self) -> Excluded<'_> {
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
        Excluded { gate: self, _writers: guard }
    }
}

/// A [`World`] behind a gate: many threads write shared components and read
/// concurrently ([`SharedWorld::shared`]), while structural changes, `get_mut`
/// and the GPU flush take [`SharedWorld::exclusive`], which excludes every
/// shared guard. A host that already has an `RwLock` around its world does not
/// need this: its read guard gives [`World::shared_view`].
///
/// The gate prefers the exclusive side: once `exclusive()` is waiting, new
/// `shared()` callers wait, so a renderer that takes the world every frame is
/// never starved by writers. As with any lock, a thread holding a `shared()`
/// guard must not call `shared()` or `exclusive()` again.
pub struct SharedWorld {
    world: UnsafeCell<World>,
    gate: Gate,
}

// SAFETY: access to `world` is mediated by `gate`: shared guards give only
// `&World`, exclusive guards exclude them.
unsafe impl Sync for SharedWorld where World: Send + Sync {}
// SAFETY: the `UnsafeCell<World>` is owned, so it may move when `World` may.
unsafe impl Send for SharedWorld where World: Send {}

/// A shared hold on a [`SharedWorld`]; derefs to [`SharedView`].
pub struct SharedGuard<'a> {
    world: &'a SharedWorld,
    _entered: Entered<'a>,
}

impl std::ops::Deref for SharedGuard<'_> {
    type Target = SharedView;
    #[inline]
    fn deref(&self) -> &SharedView {
        // SAFETY: the gate excludes `&mut World` while this guard lives.
        SharedView::of(unsafe { &*self.world.world.get() })
    }
}

/// Exclusive hold on a [`SharedWorld`]; derefs to [`World`].
pub struct ExclusiveGuard<'a> {
    world: &'a SharedWorld,
    _excluded: Excluded<'a>,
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

impl SharedWorld {
    pub fn new(world: World) -> Self {
        Self { world: UnsafeCell::new(world), gate: Gate::new() }
    }

    /// Shared access: concurrent with every other `shared()`, exclusive with `exclusive()`.
    #[inline]
    pub fn shared(&self) -> SharedGuard<'_> {
        SharedGuard { world: self, _entered: self.gate.enter() }
    }

    /// Full access (`&mut World`), exclusive with every `shared()`.
    pub fn exclusive(&self) -> ExclusiveGuard<'_> {
        ExclusiveGuard { world: self, _excluded: self.gate.enter_exclusive() }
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

/// One entity's `C`, looked up once and written many times.
///
/// [`SharedView::write`] resolves the row (entity table, archetype, column, a type check) on every call. A
/// slot does that once. It borrows the view it was made from, and structural changes need `&mut World`, so
/// the row cannot move while a slot is alive.
///
/// ```ignore
/// let g = world.shared();
/// let slot = g.slot::<Transform>(entity)?;
/// for t in updates { slot.write(t); }
/// ```
pub struct SharedSlot<'v, C: SharedComponent> {
    world: &'v World,
    cid: ComponentId,
    component: &'v C,
    entity: Entity,
}

impl<C: SharedComponent> SharedSlot<'_, C> {
    /// Overwrite the value.
    #[inline]
    pub fn write(&self, value: C::Value) {
        self.world.commit_shared(self.cid, self.component, self.entity, |v| *v = value);
    }

    /// Read-modify-write; `f` runs while the row is held. Returns the value written.
    #[inline]
    pub fn update(&self, f: impl FnOnce(&mut C::Value)) -> C::Value {
        self.world.commit_shared(self.cid, self.component, self.entity, f)
    }

    /// A consistent copy of the value.
    #[inline]
    pub fn read(&self) -> C::Value {
        self.component.cell().load()
    }

    #[inline]
    pub fn entity(&self) -> Entity {
        self.entity
    }
}

impl SharedWorld {
    /// Overwrite many entities' `C` with one gate entry per chunk of 64, instead of one per write.
    ///
    /// Entering and leaving the shared gate costs two atomic read-modify-writes, which on a fast write is
    /// most of its price. A chunk is short enough that an exclusive taker (the frame) waits for at most 64
    /// writes; it may therefore run between two chunks. Use [`write_batch`](Self::write_batch) when the items
    /// must appear together. Returns how many entities were skipped because they were dead or lacked a `C`.
    pub fn write_many<C: SharedComponent>(&self, items: &[(Entity, C::Value)]) -> usize {
        let mut missed = 0;
        for chunk in items.chunks(64) {
            let g = self.shared();
            for &(e, v) in chunk {
                if g.write::<C>(e, v).is_err() {
                    missed += 1;
                }
            }
        }
        missed
    }

    /// [`SharedView::write_batch`] under one gate entry.
    pub fn write_batch<C: SharedComponent>(&self, items: &[(Entity, C::Value)]) -> Result<usize, BatchTooLarge> {
        self.shared().write_batch::<C>(items)
    }
}
