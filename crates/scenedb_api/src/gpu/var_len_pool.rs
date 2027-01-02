//! Growable, variable-length-per-row GPU pool for `#[gpu]` fields whose
//! Rust type is `Vec<T>` (`T: Pod`) — e.g. a component storing its own
//! vertex array directly, instead of an index into a separate asset
//! registry. Two pieces work together, both reusing already-proven
//! mechanics rather than adding a new one:
//!
//! - A per-entity, row-indexed (`entity.index()`-keyed) handle table
//!   (`{offset, count}` — [`VarLenHandle`], itself a plain fixed-size `Pod`
//!   value). This is nothing new: it's the exact same
//!   `GrowableSceneBuffer<T>` mechanism every scalar `#[gpu]` field already
//!   uses, with `T = VarLenHandle`.
//! - ONE shared, growable pool (this module's [`VarLenGpuPool<T>`], built on
//!   [`super::DynamicGpuBuffer`]'s existing grow-and-copy mechanics) that
//!   every entity's variable-length payload is suballocated from, tracked by
//!   [`super::freelist::RangeList`] — the same allocator
//!   [`super::assets::GeometryArena`] already proved, shared rather than
//!   reimplemented (see that module for the extraction).
//!
//! Each write frees the entity's PREVIOUS allocation (if any — the vec's
//! length may differ from last time) before allocating fresh space, so the
//! pool never accumulates orphaned space from a shrinking/growing field.
//! Despawn (or overwriting with an empty `Vec`) frees the same way — see
//! `world_mirror.rs`'s despawn hook, the only other caller of
//! [`VarLenGpuPool::free_handle`] besides this module's own re-write path.
//!
//! # When a freed range can be written again
//!
//! A pool of a [`super::SceneGpuStore`] is named by handle tables that reach
//! the GPU only at the store's flush, while its payload is written at once. So
//! a range the uploaded tables may still name is not given back when it is
//! freed but after the next flush, which writes tables that no longer name it
//! (Pulsar-Native#2853: otherwise a frame under way reads another row's
//! content). A range taken since the last flush is in no uploaded table and is
//! given back at once, so no more waits than was live at that flush. A pool on
//! its own, outside a store, gives everything back at once.
//!
//! No new `#[gpu(...)]` attribute syntax: a `Vec<T>`-typed `#[gpu]` field is
//! detected by its Rust type alone (`pulsar_scenedb_derive`'s codegen) and
//! routed through this pool automatically. Every OTHER `#[gpu]` field
//! (scalars, fixed-size arrays, structs) is completely unaffected — same
//! generated code, same performance, as before this module existed.
//!
//! `T` is allowed to be any `Pod` element, including ones smaller than
//! `wgpu::COPY_BUFFER_ALIGNMENT` (4 bytes) or whose size doesn't evenly
//! divide it — e.g. `pulsar_world_registry::GpuRepr<bool>`, 1 byte. Every
//! allocation this pool hands out is therefore reserved in units of
//! [`super::dynamic_buffer::elem_align::<T>()`] elements rather than raw
//! element count, and written through [`DynamicGpuBuffer::write_padded`] —
//! together these guarantee every `wgpu::Queue::write_buffer` call this
//! pool issues has a 4-byte-aligned offset AND a 4-byte-aligned length, no
//! matter how small or oddly-sized `T` is. [`VarLenHandle::count`] always
//! stays the true, unpadded element count regardless — the padding is
//! purely a GPU-buffer-layout implementation detail, invisible to callers.

#![allow(unused_imports)]
use crate::gpu::dynamic_buffer::elem_align;
use crate::gpu::dynamic_buffer::CapacityError;
use crate::gpu::dynamic_buffer::DynamicGpuBuffer;
use crate::gpu::freelist::RangeList;
use crate::gpu::shared_pool::SharedPool;
use crate::gpu::shared_pool::SharedRange;
use crate::gpu::interned_pool::source_of;
use crate::handle_ledger::HandleId;
use crate::gpu::tier::ByteRange;
use crate::gpu::tier::TierAuditKey;
use crate::gpu::tier::TierAuditRecord;
use crate::gpu::tier::TierEngine;
use crate::gpu::tier::TieredPoolHooks;
use crate::gpu::tier::NO_SLOT;
use crate::page::Pod;
use std::any::Any;
use std::any::TypeId;
use std::collections::HashMap;
use std::collections::HashSet;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::RwLock;

/// A `Pod`, per-entity-row handle into a [`VarLenGpuPool`] — what actually
/// lands in the row-indexed growable column for a `Vec<T>`-typed `#[gpu]`
/// field. `count == 0` means "no allocation" (an empty or never-written
/// `Vec`) — `offset` is meaningless in that case, never dereferenced.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, pulsar_reflection::Reflectable)]
pub struct VarLenHandle {
    pub offset: u32,
    pub count: u32,
}

// SAFETY: two `u32`s, so all-zero bytes are a value; `Copy`, no `Drop`.
unsafe impl Pod for VarLenHandle {}

/// What a free gave up that an uploaded handle table may still name.
#[derive(Clone, Copy)]
enum Retired {
    /// A range of this pool's free list.
    Range(VarLenHandle),
    /// This view's hold on a device-shared content.
    Content { id: HandleId, fingerprint: u64, count: u32 },
}

/// The frees a pool holds back until its store's flush (the module doc's
/// "When a freed range can be written again").
#[derive(Default)]
struct Deferral {
    /// A store flushes this pool.
    on: bool,
    /// Offsets taken since the last flush: in no uploaded table.
    fresh: HashSet<u32>,
    retired: VecDeque<Retired>,
    /// How many of `retired` the flush under way gives back.
    marked: usize,
}

/// A store's view of one of its var-len pools around a flush.
#[doc(hidden)]
pub trait RetiringPool: Send + Sync {
    /// Before the flush uploads the handle tables: what was freed up to here
    /// is in none of the tables it writes.
    fn mark_retired(&self);
    /// After the upload is queued: gives back what was marked.
    fn release_marked(&self);
}

impl<T: Pod + Send + Sync + 'static> RetiringPool for VarLenGpuPool<T> {
    fn mark_retired(&self) {
        let mut deferral = self.deferral();
        deferral.marked = deferral.retired.len();
        deferral.fresh.clear();
    }

    fn release_marked(&self) {
        loop {
            // One at a time, the lock released before the pool's are taken.
            let retired = {
                let mut deferral = self.deferral();
                if deferral.marked == 0 {
                    return;
                }
                deferral.marked -= 1;
                deferral.retired.pop_front()
            };
            if let Some(retired) = retired {
                self.give_back(retired);
            }
        }
    }
}

#[doc(hidden)] pub struct Inner<T: Pod> {
    #[doc(hidden)] pub buf: DynamicGpuBuffer<T>,
    #[doc(hidden)] pub free: RangeList,
    /// Elements announced and not written yet ([`VarLenGpuPool::expect`]).
    #[doc(hidden)] pub expected: u64,
    /// Tier sidecar (#61 §1): one residency record per LIVE allocation,
    /// keyed by the allocation's pool offset — parallel to the freelist
    /// bookkeeping exactly as the issue specifies. `Off` until
    /// [`VarLenGpuPool::set_tier_participation`] flips it on (the store's
    /// plain-pool registration path does; interned underlays and standalone
    /// pools stay Off, costing nothing beyond one enum discriminant).
    #[doc(hidden)] pub tier: PoolTierState<T>,
}

/// One live allocation's residency record — the extended entry from #61 §1:
/// `{offset(=key), count, tier, resident_ranges, generation, last_use}`.
#[doc(hidden)] pub struct PoolTierRecord {
    /// True element count of the live allocation (identity half: a recycled
    /// offset whose new tenant declares a different count is detectably NOT
    /// the same resource).
    pub count: u32,
    /// Monotonic identity generation from a pool-level counter that never
    /// resets — strictly increases across offset reuse, which is what makes
    /// the flush liveness guard sound (a queued intent captured before a
    /// free can NEVER validate against the recycled tenant).
    pub generation: u64,
    /// Last-demand stamp (engine clock).
    pub last_use: u64,
    /// Newest executed intent-sequence stamp for this slot (freshness
    /// filter for cross-batch stale intents).
    pub last_seq: u64,
    /// Current authoritative residency of the payload bytes.
    pub tier: super::tier::Tier,
    /// RAM-arena staging slot (`NO_SLOT` = unstaged), or disk-arena export
    /// slot once spilled (`spilled == true`).
    pub staging: u32,
    pub spilled: bool,
    /// Resident VRAM rank-prefix watermark (index into the flight plan,
    /// not a rank value — plans are rebuilt deterministically).
    pub resident_units: Vec<(u32, ByteRange)>,
}

#[doc(hidden)] pub enum PoolTierState<T: Pod> {
    Off,
    On {
        engine: Arc<TierEngine>,
        /// This pool's own registration key — audit labels + texture
        /// materialization lookup.
        key: crate::gpu::BufferKey,
        /// Identity-generation counter (monotonic, never reset).
        next_generation: u64,
        recs: HashMap<u64 /*offset*/, PoolTierRecord>,
        _elem: std::marker::PhantomData<T>,
    },
}

/// Shared growable pool backing every entity's `Vec<T>`-typed `#[gpu]`
/// field for one (struct, field) column (or one shared `#[gpu(buffer =
/// "key")]` group, same sharing rule scalar `#[gpu]` fields already have).
///
/// `RwLock`-guarded for the same reason [`super::GrowableSceneBuffer`] is —
/// growth needs `&mut`, but the derive-generated dispatch only ever has
/// `&self` to call through (see that type's doc for the full rationale;
/// identical here).
pub struct VarLenGpuPool<T: Pod> {
    #[doc(hidden)] pub device: Arc<wgpu::Device>,
    #[doc(hidden)] pub inner: Arc<RwLock<Inner<T>>>,
    /// `Some` when this is one store's view of a device-shared pool
    /// ([`super::shared_pool`]); `inner` is then every such view's.
    #[doc(hidden)] pub shared: Option<Arc<SharedPool<T>>>,
    /// A view's own allocations (offset to element count), returned when it
    /// drops. Empty for an unshared pool, whose buffer goes with it.
    #[doc(hidden)] pub owned: Mutex<HashMap<u32, u32>>,
    deferral: Mutex<Deferral>,
}

// On the buffer's owner, not on a pool: a device-shared pool is reported once,
// however many stores view it.
impl<T: Pod + Send + Sync + 'static> super::vram::VramUser for RwLock<Inner<T>> {
    fn vram_use(&self) -> super::vram::VramUse {
        let guard = self.read().expect("VarLenGpuPool lock poisoned");
        let element = std::mem::size_of::<T>() as u64;
        let capacity = u64::from(guard.buf.capacity());
        let free = guard.free.free_total().min(capacity);
        super::vram::VramUse {
            label: guard.buf.label().to_owned(),
            capacity_bytes: capacity * element,
            used_bytes: (capacity - free) * element,
        }
    }
}

impl<T: Pod + Send + Sync + 'static> VarLenGpuPool<T> {
    pub fn new(device: Arc<wgpu::Device>, label: &str, initial_capacity: u32) -> Self {
        Self::new_with_usage(device, label, initial_capacity, wgpu::BufferUsages::STORAGE)
    }

    /// Same as [`Self::new`], but with an explicit base buffer usage instead
    /// of the default `STORAGE` — for pools bound a different way than a
    /// `#[gpu] Vec<T>` field's usual shader-storage-buffer read (e.g. a
    /// fixed-function `VERTEX`/`INDEX` buffer). Every derive-generated
    /// `#[gpu] Vec<T>` field still goes through [`Self::new`] (`STORAGE`,
    /// unchanged) — this is for direct, non-derive callers like Helio's mesh
    /// pool that want the SAME pool/freelist mechanics with a different
    /// underlying buffer usage.
    pub fn new_with_usage(
        device: Arc<wgpu::Device>,
        label: &str,
        initial_capacity: u32,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let buf = DynamicGpuBuffer::new_with_usage(&device, label, initial_capacity, usage);
        let free = RangeList::new(initial_capacity as u64);
        Self {
            device,
            inner: Arc::new(RwLock::new(Inner { buf, free, expected: 0, tier: PoolTierState::Off })),
            shared: None,
            owned: Mutex::new(HashMap::new()),
            deferral: Default::default(),
        }
    }

    /// One store's view of a device-shared pool.
    #[doc(hidden)] pub fn view(shared: Arc<SharedPool<T>>) -> Self {
        Self {
            device: Arc::clone(&shared.device),
            inner: Arc::clone(&shared.inner),
            shared: Some(shared),
            owned: Mutex::new(HashMap::new()),
            deferral: Default::default(),
        }
    }

    /// `handle`, if it is this view's to free: a shared view frees only what
    /// it allocated, never another store's range.
    fn disown(&self, handle: VarLenHandle) -> VarLenHandle {
        if self.shared.is_none() || handle.count == 0 {
            return handle;
        }
        let mut owned = self.owned.lock().expect("VarLenGpuPool owned lock poisoned");
        match owned.remove(&handle.offset) {
            Some(_) => handle,
            None => VarLenHandle::default(),
        }
    }

    /// Takes a shared reference on `data` under `id`: the range another store
    /// already wrote, or a new one.
    #[doc(hidden)] pub fn acquire_interned(
        &self,
        shared: &SharedPool<T>,
        queue: &wgpu::Queue,
        id: HandleId,
        fingerprint: u64,
        data: &[T],
    ) -> Result<VarLenHandle, CapacityError> {
        let mut interns = shared.interns.lock().expect("shared var-len pool lock poisoned");
        let content = (id, fingerprint, data.len() as u32);
        if let Some(entry) = interns.get_mut(&content) {
            entry.holders += 1;
            entry.source = source_of(data);
            self.note_taken(entry.range.offset);
            return Ok(entry.range);
        }
        let range = self.write_range(queue, VarLenHandle::default(), data, 0)?;
        interns.insert(content, SharedRange { range, holders: 1, source: source_of(data) });
        Ok(range)
    }

    /// Frees `prev` and writes `data` into a new range, without regard to
    /// which view owns either.

    /// Attaches the tier engine to this pool (the store's plain-pool
    /// registration path calls this; interned underlays deliberately do not
    /// — statics have no tier data plane). Idempotent; the LAST call wins.
    /// Registration-time only — never reachable on a per-frame path.
    #[doc(hidden)] pub fn set_tier_participation(&self, engine: Arc<TierEngine>, key: crate::gpu::BufferKey) {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        if matches!(&guard.tier, PoolTierState::On { key: existing, .. } if *existing == key) {
            return;
        }
        guard.tier = PoolTierState::On {
            engine,
            key,
            next_generation: 0,
            recs: HashMap::new(),
            _elem: std::marker::PhantomData,
        };
    }

    /// Removes and drops the record at `offset` together with its staging
    /// bytes — the fate of an emptied-out or freed allocation.
    #[doc(hidden)] pub fn tier_drop_record(tier: &mut PoolTierState<T>, offset: u64) {
        let PoolTierState::On { engine, recs, .. } = tier else { return };
        if let Some(prev) = recs.remove(&offset) {
            if prev.staging != NO_SLOT {
                if prev.spilled {
                    engine.discard_disk_export(prev.staging);
                } else {
                    engine.discard_ram(prev.staging);
                }
            }
        }
    }

    /// Detaches the record at `offset` WITHOUT dropping its staging,
    /// returning the RAM slot for in-place reuse by the next staging of a
    /// same-or-smaller payload — the mechanism that keeps steady-state
    /// rewrites allocation-free. Spilled exports are dropped (their owner
    /// is being rewritten; the frozen snapshot is obsolete).
    #[doc(hidden)] pub fn tier_detach_for_reuse(tier: &mut PoolTierState<T>, offset: u64) -> Option<u32> {
        let PoolTierState::On { engine, recs, .. } = tier else { return None };
        match recs.remove(&offset) {
            Some(prev) => {
                if prev.spilled {
                    engine.discard_disk_export(prev.staging);
                    None
                } else {
                    Some(prev.staging).filter(|&s| s != NO_SLOT)
                }
            }
            None => None,
        }
    }

    /// Stages `data`'s bytes and inserts the sidecar record for the live
    /// allocation at `offset` — the write-path half of #61 §1's "default
    /// tier on write is RAM". `reuse` is a detached staging slot eligible
    /// for in-place overwrite (`Self::tier_detach_for_reuse`).
    #[doc(hidden)] pub fn tier_insert_record(
        tier: &mut PoolTierState<T>,
        offset: u64,
        count: u32,
        data: &[T],
        reuse: Option<u32>,
    ) {
        let PoolTierState::On { engine, recs, next_generation, .. } = tier else { return; };
        debug_assert!(
            !recs.contains_key(&offset),
            "stale tier record at a freshly allocated pool offset -- prior tenant was never freed"
        );
        let byte_len = std::mem::size_of::<T>() as u64 * data.len() as u64;
        let generation = *next_generation;
        *next_generation += 1;
        let last_use = engine.stamp();
        let staging = engine.restage_ram(reuse.filter(|_| byte_len > 0), super::as_bytes(data));
        recs.insert(
            offset,
            PoolTierRecord {
                count,
                generation,
                last_use,
                tier: super::tier::Tier::Ram,
                staging: if byte_len == 0 { NO_SLOT } else { staging },
                spilled: false,
                resident_units: Vec::new(),
                last_seq: 0,
            },
        );
    }

    /// Drops the sidecar record for a freed allocation (if any), returning
    /// its staging bytes to the arena's free pool with them.
    #[doc(hidden)] pub fn tier_record_free(tier: &mut PoolTierState<T>, offset: u64) {
        Self::tier_drop_record(tier, offset)
    }

    /// Frees `prev`'s allocation (if any — `count == 0` is a no-op, so this
    /// is safe to call with a fresh entity's default handle) and, if `data`
    /// is non-empty, allocates fresh space and writes it, growing the
    /// backing buffer first if the freelist can't satisfy the request.
    /// Returns the new handle to store in the row-indexed handle table —
    /// `VarLenHandle::default()` (count 0) if `data` was empty.
    pub fn write_var_row(
        &self,
        queue: &wgpu::Queue,
        prev: VarLenHandle,
        data: &[T],
    ) -> Result<VarLenHandle, CapacityError> {
        let prev = self.disown(prev);
        let handle = self.write_range(queue, prev, data, 0)?;
        if self.shared.is_some() && handle.count > 0 {
            let mut owned = self.owned.lock().expect("VarLenGpuPool owned lock poisoned");
            owned.insert(handle.offset, handle.count);
        }
        Ok(handle)
    }

    /// Whether `handle`'s allocation holds exactly `data`, as far as the pool
    /// knows: it compares with the bytes staged for the tiers, so a pool that
    /// stages none, or spilled them to disk, answers no.
    #[doc(hidden)] pub fn holds(&self, handle: VarLenHandle, data: &[T]) -> bool {
        if handle.count as usize != data.len() {
            return false;
        }
        if data.is_empty() {
            return true;
        }
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { engine, recs, .. } = &guard.tier else { return false };
        let Some(rec) = recs.get(&u64::from(handle.offset)) else { return false };
        if rec.count != handle.count || rec.spilled || rec.staging == NO_SLOT {
            return false;
        }
        const WINDOW: usize = 1024;
        let mut staged = [0u8; WINDOW];
        super::as_bytes(data).chunks(WINDOW).enumerate().all(|(i, bytes)| {
            let window = &mut staged[..bytes.len()];
            engine.copy_ram_window(rec.staging, (i * WINDOW) as u64, window) && window == bytes
        })
    }

    /// [`Self::write_var_row`] into a new range of `reserved` elements, at
    /// least `data.len()`: the handle counts the data, and the range is given
    /// back by freeing a handle counting `reserved`. For an unshared pool.
    pub(crate) fn write_var_row_reserved(
        &self,
        queue: &wgpu::Queue,
        reserved: u32,
        data: &[T],
    ) -> Result<VarLenHandle, CapacityError> {
        debug_assert!(
            self.shared.is_none(),
            "a shared view's ranges are tracked by their count"
        );
        self.write_range(queue, VarLenHandle::default(), data, reserved)
    }

    fn write_range(
        &self,
        queue: &wgpu::Queue,
        prev: VarLenHandle,
        data: &[T],
        reserved: u32,
    ) -> Result<VarLenHandle, CapacityError> {
        let align = elem_align::<T>();
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        if prev.count > 0 && !self.retire(Retired::Range(prev), prev.offset) {
            guard.free.free(prev.offset as u64, padded_alloc_len(prev.count, align));
        }
        if data.is_empty() {
            Self::tier_record_free(&mut guard.tier, prev.offset as u64);
            return Ok(VarLenHandle::default());
        }

        // Reserve `align`-rounded-up space, not just `data.len()` — the
        // extra tail (if any) is what `DynamicGpuBuffer::write_padded`
        // pads the actual write into so its byte length stays a multiple
        // of `wgpu::COPY_BUFFER_ALIGNMENT`; reserving it here (rather than
        // at write time) is what guarantees that padding never overlaps a
        // neighboring row's live allocation. `VarLenHandle::count` below
        // stays the true, unpadded element count — callers/shaders never
        // see the padding as real data.
        let len = data.len() as u64;
        let alloc_len = padded_alloc_len((data.len() as u32).max(reserved), align);
        let offset = match guard.free.alloc(alloc_len, align) {
            Some(offset) => offset,
            None => {
                // Exhausted -- grow the backing buffer (existing
                // DynamicGpuBuffer grow-and-copy mechanics, not
                // reimplemented) then extend the freelist's tracked total
                // to match the ACTUAL new capacity (which may be larger
                // than the bare minimum requested -- `ensure_capacity`
                // grows in steps), and retry. Must succeed: the new capacity is
                // guaranteed >= old_total + alloc_len by construction.
                let old_total = guard.buf.capacity() as u64;
                let min_capacity = old_total.saturating_add(alloc_len).min(u32::MAX as u64) as u32;
                let used = old_total.saturating_sub(guard.free.free_total());
                let expected = used.saturating_add(guard.expected).min(u32::MAX as u64) as u32;
                guard.buf.ensure_capacity_expecting(&self.device, queue, min_capacity, expected)?;
                self.publish(&guard);
                let new_total = guard.buf.capacity() as u64;
                guard.free.extend_total(old_total, new_total);
                guard
                    .free
                    .alloc(alloc_len, align)
                    .expect("freelist must satisfy an allocation immediately after extending past it")
            }
        };

        // Detach the previous tenant's staging for in-place reuse BEFORE
        // the new allocation — wherever it lived (same offset first-fit
        // reuse, or a relocated one), its box can serve the new payload.
        // ONLY for an actual previous allocation (`prev.count > 0`): a
        // never-written row's default handle names offset 0, and detaching
        // THAT would steal whoever legitimately owns offset 0 today.
        let reuse = if prev.count > 0 {
            Self::tier_detach_for_reuse(&mut guard.tier, prev.offset as u64)
        } else {
            None
        };

        self.note_taken(offset as u32);
        guard.buf.write_padded(queue, offset as u32, data);
        Self::tier_insert_record(&mut guard.tier, offset, len as u32, data, reuse);
        Ok(VarLenHandle { offset: offset as u32, count: len as u32 })
    }

    /// Frees `handle`'s allocation without writing a replacement — the
    /// despawn/removal path (an entity going away, or its `Vec` field being
    /// removed outright, has nothing new to write, only old space to give
    /// back). No-op if `handle.count == 0`. Also drops the allocation's
    /// tier sidecar record together with its staging bytes, so a freed
    /// range never leaves orphaned residency behind (#61 test-4 contract).
    pub fn free_handle(&self, handle: VarLenHandle) {
        let handle = self.disown(handle);
        if handle.count == 0 {
            return;
        }
        let align = elem_align::<T>();
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        if !self.retire(Retired::Range(handle), handle.offset) {
            guard.free.free(handle.offset as u64, padded_alloc_len(handle.count, align));
        }
        Self::tier_record_free(&mut guard.tier, handle.offset as u64);
    }

    /// Overwrites `data` at `offset` in place — no allocation, no freelist
    /// interaction, offset never changes. For a caller that already holds a
    /// valid, still-allocated `VarLenHandle` and wants to replace its
    /// contents WITHOUT the free-then-reallocate cycle [`Self::write_var_row`]
    /// does (which offers no guarantee the same offset comes back — a caller
    /// that baked the old offset into other GPU-side state, e.g. a draw
    /// command's `vertex_offset`, would silently start reading garbage).
    /// Panics (same contract as the underlying `DynamicGpuBuffer::write`) if
    /// `offset + data.len()` exceeds the pool's current capacity, or if
    /// `data.len()` doesn't match `offset`'s original allocation size —
    /// neither of which this call can check on its own (it has no notion of
    /// "whose" allocation `offset` belongs to), so callers must pass an
    /// `offset`/length pair known to fit inside an allocation they already
    /// hold the matching `VarLenHandle` for.
    pub fn write_at_offset(&self, queue: &wgpu::Queue, offset: u32, data: &[T]) {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        guard.buf.write_padded(queue, offset, data);
        let reuse = Self::tier_detach_for_reuse(&mut guard.tier, u64::from(offset));
        Self::tier_insert_record(&mut guard.tier, u64::from(offset), data.len() as u32, data, reuse);
    }

    /// Says that about `elements` more are about to be written (a level's
    /// meshes, counted from their files): the next growth makes room for all of
    /// them at once. Nothing is allocated here. The announcement stands until the
    /// next one; `0` withdraws it.
    pub fn expect(&self, elements: u64) {
        self.inner.write().expect("VarLenGpuPool lock poisoned").expected = elements;
    }

    pub fn epoch(&self) -> u64 {
        self.inner.read().expect("VarLenGpuPool lock poisoned").buf.epoch()
    }

    pub fn capacity(&self) -> u32 {
        self.inner.read().expect("VarLenGpuPool lock poisoned").buf.capacity()
    }

    /// Runs `f` against the pool's current `wgpu::Buffer` — the lock-safe
    /// way to reach it for bind-group construction. Do not stash the
    /// `&wgpu::Buffer` past this call (same contract as
    /// [`super::GrowableGpuBufferDispatch::with_buffer`]).
    pub fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        f(guard.buf.buffer());
    }

    /// Same buffer access as [`Self::with_buffer`], but as a held guard
    /// instead of a closure — for callers that need a real `&wgpu::Buffer`-
    /// shaped struct field (e.g. a per-frame bind-group descriptor threaded
    /// through several passes) rather than a callback. Holds the SAME read
    /// lock `with_buffer` takes for the guard's lifetime; a concurrent
    /// `write_var_row`/`free_handle` blocks until it's dropped, exactly like
    /// any other `RwLock` reader — callers should drop it once the frame's
    /// draw calls are recorded, not hold it indefinitely.
    pub fn read_buffer(&self) -> VarLenBufferRef<'_, T> {
        VarLenBufferRef(self.inner.read().expect("VarLenGpuPool lock poisoned"))
    }

    pub fn as_any(&self) -> &dyn Any
    where
        Self: 'static,
    {
        self
    }
}

impl<T: Pod> VarLenGpuPool<T> {
    /// Gives the registries of every store sharing this pool its current
    /// buffer. Called with the pool locked, right after it grew.
    fn publish(&self, inner: &Inner<T>) {
        let Some(shared) = &self.shared else { return };
        let mut target = shared.target.write().expect("shared var-len pool lock poisoned");
        target.buffer = inner.buf.buffer().clone();
        target.epoch = inner.buf.epoch();
    }

    /// Holds frees back until [`RetiringPool::release_marked`]: for a pool a
    /// store flushes.
    #[doc(hidden)] pub fn defer_frees(&self) {
        self.deferral().on = true;
    }

    fn deferral(&self) -> std::sync::MutexGuard<'_, Deferral> {
        self.deferral.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn note_taken(&self, offset: u32) {
        let mut deferral = self.deferral();
        if deferral.on {
            deferral.fresh.insert(offset);
        }
    }

    /// Keeps `retired`, whose range starts at `offset`, for the next flush.
    /// `false`: nothing uploaded names it, the caller gives it back now.
    fn retire(&self, retired: Retired, offset: u32) -> bool {
        let mut deferral = self.deferral();
        if !deferral.on || deferral.fresh.remove(&offset) {
            return false;
        }
        deferral.retired.push_back(retired);
        true
    }

    fn give_back(&self, retired: Retired) {
        match retired {
            Retired::Range(range) => {
                let align = elem_align::<T>();
                let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
                guard.free.free(range.offset as u64, padded_alloc_len(range.count, align));
            }
            Retired::Content { id, fingerprint, count } => {
                self.drop_holder((id, fingerprint, count));
            }
        }
    }

    /// Drops one store's reference on shared content, freeing the range with
    /// the last (after this store's next flush, when it has uploaded the
    /// range). A shared pool has no tier records to drop with it.
    #[doc(hidden)] pub fn release_interned(&self, id: HandleId, fingerprint: u64, count: u32) {
        let Some(shared) = &self.shared else { return };
        let content = (id, fingerprint, count);
        let offset = shared
            .interns
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&content)
            .map(|entry| entry.range.offset);
        let Some(offset) = offset else { return };
        if count == 0 || !self.retire(Retired::Content { id, fingerprint, count }, offset) {
            self.drop_holder(content);
        }
    }

    fn drop_holder(&self, content: (HandleId, u64, u32)) {
        let Some(shared) = &self.shared else { return };
        let mut interns = shared.interns.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(entry) = interns.get_mut(&content) else { return };
        entry.holders = entry.holders.saturating_sub(1);
        entry.source = (0, 0);
        if entry.holders > 0 {
            return;
        }
        let range = entry.range;
        interns.remove(&content);
        if range.count > 0 {
            let align = elem_align::<T>();
            let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
            guard.free.free(range.offset as u64, padded_alloc_len(range.count, align));
        }
    }
}

/// A dropped view (its scene closed) returns what it allocated to the shared
/// pool.
impl<T: Pod> Drop for VarLenGpuPool<T> {
    fn drop(&mut self) {
        if self.shared.is_none() {
            return;
        }
        // No frame of this store is left to read them.
        let retired = std::mem::take(&mut self.deferral.get_mut().unwrap_or_else(PoisonError::into_inner).retired);
        for retired in retired {
            self.give_back(retired);
        }
        let owned = self.owned.get_mut().unwrap_or_else(PoisonError::into_inner);
        if owned.is_empty() {
            return;
        }
        let align = elem_align::<T>();
        let mut guard = self.inner.write().unwrap_or_else(PoisonError::into_inner);
        for (offset, count) in owned.drain() {
            guard.free.free(offset as u64, padded_alloc_len(count, align));
        }
    }
}

/// A read-locked handle to a [`VarLenGpuPool`]'s current `wgpu::Buffer`.
/// `Deref`s straight to it, so `pool.read_buffer().slice(..)` etc. work the
/// same as if a bare `&wgpu::Buffer` had been borrowed.
pub struct VarLenBufferRef<'a, T: Pod>(#[doc(hidden)] pub std::sync::RwLockReadGuard<'a, Inner<T>>);

impl<'a, T: Pod> std::ops::Deref for VarLenBufferRef<'a, T> {
    type Target = wgpu::Buffer;
    fn deref(&self) -> &wgpu::Buffer {
        self.0.buf.buffer()
    }
}

/// The flush executor's type-erased view over one participating pool — see
/// [`TieredPoolHooks`] (in `tier.rs`) for the seam contract. Granularity
/// note: rank-unit slices against a POOL payload must be 4-byte aligned in
/// payload-relative terms (the strictest `wgpu::Queue::write_buffer`
/// demands, matched exactly); misaligned layouts are a registration-author
/// error and panic loudly at first flight rather than silently rounding.
impl<T: Pod + Send + Sync + 'static> TieredPoolHooks for VarLenGpuPool<T> {
    fn payload_type(&self) -> TypeId {
        TypeId::of::<T>()
    }

    fn slot_state(&self, offset: u64) -> Option<super::tier::SlotState> {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        match &guard.tier {
            PoolTierState::On { recs, .. } => {
                let rec = recs.get(&offset)?;
                Some(super::tier::SlotState {
                    generation: rec.generation,
                    count: rec.count,
                    tier: rec.tier,
                    staged_len: rec.count as u64 * std::mem::size_of::<T>() as u64,
                    spilled: rec.spilled,
                    vram_bytes: rec.resident_units.iter().map(|(_, rng)| rng.len).sum(),
                    last_use: rec.last_use,
                })
            }
            PoolTierState::Off => None,
        }
    }

    fn stamp_slot(&self, offset: u64) -> u64 {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { engine, recs, .. } = &mut guard.tier else { return 0 };
        let stamp = engine.stamp();
        if let Some(rec) = recs.get_mut(&offset) {
            rec.last_use = stamp;
        }
        stamp
    }

    fn claim_seq(&self, offset: u64, seq: u64) -> bool {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &mut guard.tier else { return false };
        match recs.get_mut(&offset) {
            Some(rec) if seq > rec.last_seq => {
                rec.last_seq = seq;
                true
            }
            _ => false,
        }
    }

    fn copy_staged_window(&self, offset: u64, rel: u64, out: &mut [u8]) -> bool {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { engine, recs, .. } = &guard.tier else { return false };
        let Some(rec) = recs.get(&offset) else { return false };
        if rec.staging == NO_SLOT {
            return false;
        }
        if rec.spilled {
            engine.copy_disk_window(rec.staging, rel, out)
        } else {
            engine.copy_ram_window(rec.staging, rel, out)
        }
    }

    fn admit_rank_unit(
        &self,
        queue: &wgpu::Queue,
        offset: u64,
        rank: u32,
        packed: &[u8],
        slices: &[(u64, u64)],
    ) -> ByteRange {
        let elem_size = std::mem::size_of::<T>().max(1) as u64;
        let align = elem_align::<T>();
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        // Reserve element units exactly like any payload of the same size,
        // so the freelist never mixes unit systems with ordinary writes.
        let elems = (packed.len() as u64).div_ceil(elem_size);
        let alloc_len = padded_alloc_len(elems as u32, align);
        let alloc_off = match guard.free.alloc(alloc_len, align) {
            Some(off) => off,
            None => {
                let old_total = guard.buf.capacity() as u64;
                let min_capacity = old_total.saturating_add(alloc_len).min(u32::MAX as u64) as u32;
                guard
                    .buf
                    .ensure_capacity(&self.device, queue, min_capacity)
                    .expect("tier promotion growth cannot fail (pools have no capacity ceiling)");
                self.publish(&guard);
                let new_total = guard.buf.capacity() as u64;
                guard.free.extend_total(old_total, new_total);
                guard
                    .free
                    .alloc(alloc_len, align)
                    .expect("freelist must satisfy an allocation immediately after extending past it")
            }
        };
        // Upload the unit's bytes at their payload-relative positions.
        let base_bytes = alloc_off * elem_size;
        let buf = guard.buf.buffer();
        for &(rel, len) in slices {
            assert!(
                rel % 4 == 0 && len % 4 == 0 && (rel + len) as usize <= packed.len(),
                "rank-unit slice [{rel},+{len}) violates the 4-byte granularity contract for \
                 pool-payload segment layouts (see tier.rs module doc) -- fix the registered layout"
            );
            queue.write_buffer(buf, base_bytes + rel, &packed[rel as usize..(rel + len) as usize]);
        }
        let range = ByteRange { offset: base_bytes, len: alloc_len * elem_size };
        let rec = match &mut guard.tier {
            PoolTierState::On { recs, .. } => recs.get_mut(&offset).expect("live record validated before flight"),
            PoolTierState::Off => unreachable!("admit_rank_unit on a non-participating pool"),
        };
        rec.resident_units.push((rank, range));
        rec.tier = super::tier::Tier::Vram;
        range
    }

    fn withdraw_top_unit(&self, offset: u64) -> Option<(u32, ByteRange)> {
        let elem_size = std::mem::size_of::<T>().max(1) as u64;
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &mut guard.tier else { return None };
        let rec = recs.get_mut(&offset)?;
        let idx = rec
            .resident_units
            .iter()
            .enumerate()
            .max_by_key(|(_, (r, _))| *r)
            .map(|(i, _)| i)?;
        let (rank, range) = rec.resident_units.remove(idx);
        rec.generation += 1;
        if rec.resident_units.is_empty() {
            rec.tier = super::tier::Tier::Ram;
        }
        // `range.len` was reserved in padded element units — free the exact
        // same span so the freelist never drifts from its own bookkeeping.
        guard.free.free(range.offset / elem_size, range.len / elem_size);
        Some((rank, range))
    }

    fn spill_staging(&self, offset: u64) {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { engine, recs, .. } = &mut guard.tier else { return };
        if let Some(rec) = recs.get_mut(&offset) {
            if !rec.spilled {
                let (disk_slot, _) = engine.spill_ram_to_disk(rec.staging);
                rec.staging = disk_slot;
                rec.spilled = true;
                rec.tier = super::tier::Tier::Disk;
                rec.generation += 1; // demotion Ram->Disk re-signs identity
            }
        }
    }

    fn unspill_staging(&self, offset: u64) {
        let mut guard = self.inner.write().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { engine, recs, .. } = &mut guard.tier else { return };
        if let Some(rec) = recs.get_mut(&offset) {
            if rec.spilled {
                let (ram_slot, _) = engine.unspill_disk_to_ram(rec.staging);
                rec.staging = ram_slot;
                rec.spilled = false;
                rec.tier = super::tier::Tier::Ram; // promotion Disk->Ram: no gen bump
            }
        }
    }

    fn harvest_vram_candidates(&self) -> Vec<(u64, u64, u64)> {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &guard.tier else { return Vec::new() };
        recs.iter()
            .filter(|(_, r)| !r.resident_units.is_empty())
            .map(|(&off, r)| (off, r.last_use, r.resident_units.iter().map(|(_, rng)| rng.len).sum()))
            .collect()
    }

    fn resident_ranks(&self, offset: u64) -> Vec<(u32, ByteRange)> {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &guard.tier else { return Vec::new() };
        let mut units = recs.get(&offset).map(|r| r.resident_units.clone()).unwrap_or_default();
        units.sort_by_key(|(rank, _)| *rank);
        units
    }

    fn harvest_staging_candidates(&self) -> Vec<(u64, u64)> {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &guard.tier else { return Vec::new() };
        // VRAM-resident slots are EXCLUDED: spilling a resident slot's
        // staging would leave its tier byte (Vram) inconsistent with its
        // backing location, and the resident copy doesn't need its staging
        // to stay alive — only future re-promotions do. Pressure spills
        // target Ram-resident slots, whose residency IS their staging.
        recs.iter()
            .filter(|(_, r)| !r.spilled && r.staging != NO_SLOT && r.resident_units.is_empty())
            .map(|(&off, r)| (off, r.last_use))
            .collect()
    }

    fn audit_records(&self, key: crate::gpu::BufferKey) -> Vec<TierAuditRecord> {
        let guard = self.inner.read().expect("VarLenGpuPool lock poisoned");
        let PoolTierState::On { recs, .. } = &guard.tier else { return Vec::new() };
        let mut out: Vec<TierAuditRecord> = recs
            .iter()
            .map(|(&off, r)| TierAuditRecord {
                key: TierAuditKey::PoolSlot(key, off),
                tier: r.tier,
                generation: r.generation,
                last_use: r.last_use,
                pinned: false,
                vram_bytes: r.resident_units.iter().map(|(_, rng)| rng.len).sum(),
                staging_bytes: if r.staging == NO_SLOT {
                    0
                } else {
                    r.count as u64 * std::mem::size_of::<T>() as u64
                },
            })
            .collect();
        out.sort_by_key(|rec| match rec.key {
            TierAuditKey::PoolSlot(_, off) => off,
            _ => 0,
        });
        out
    }

}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuVarLenPoolFreeFns via (crate::boundary::api().gpu_var_len_pool_free);
    free {
        /// Rounds `count` up to the nearest multiple of `align` — the element count
        /// actually reserved/freed in the freelist for a `count`-element logical
        /// row, once `T` is small enough that individual elements don't line up on
        /// `wgpu::COPY_BUFFER_ALIGNMENT` (4-byte) boundaries on their own. See
        /// [`elem_align`] for where `align` itself comes from. A no-op multiplier
        /// (`align == 1`) for every `T` that existed before `#[gpu]` fields allowed
        /// arbitrary `Copy` types — zero behavior change for the common case.
        #[doc(hidden)]
        pub fn padded_alloc_len(count: u32, align: u64) -> u64;
    }
}
