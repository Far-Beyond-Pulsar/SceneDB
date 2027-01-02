//! Growable, dirty-tracked GPU column for World-mirrored
//! `#[gpu(mirror = DirtyTracked)]` fields (the default `#[gpu]` mode) —
//! writes are recorded (marked dirty, CPU-side) rather than uploaded
//! immediately; [`World::flush_gpu_mirror`](crate::world::World::flush_gpu_mirror)
//! performs the actual, coalesced upload once per call.
//!
//! # Why a CPU-side shadow, not a re-read from `World`'s own storage
//!
//! The cell-mirrored path's `SceneBuffer::sync_region` coalesces dirty rows
//! by reading straight from `CellStorage`'s own per-field SoA columns — those
//! columns are already indexed by the exact row the GPU buffer uses.
//! `World`'s archetype storage has no equivalent: a component's data lives
//! in `Column<T>` at an ARCHETYPE ROW, which moves on migration/compaction
//! and has no relationship to `Entity::index()` (the row every World-mirrored
//! GPU buffer is keyed by). There is no existing "read component `T` for
//! every entity, in `Entity::index()` order" primitive to read from.
//!
//! So this type keeps its own CPU-side shadow — `Vec<T>`, indexed by
//! `Entity::index()` directly, by construction — as the coalescing scan's
//! source of truth. This costs real CPU memory (one shadow row per mirrored
//! row, same size as the GPU element), which is the honest price of
//! deferring/coalescing writes for data that isn't naturally row-indexed on
//! the CPU side the way `CellStorage` already is.
//!
//! # Scope decision: a second coalescing-scan implementation, not a shared one
//!
//! [`Self::flush`]'s run-detection loop mirrors `SceneBuffer::sync_region`'s
//! algorithm (strict adjacency — no `GAP_MERGE_THRESHOLD`-style gap bridging;
//! see that constant's own extensively-benchmarked doc for why strict
//! adjacency is the right default) rather than sharing an implementation
//! with it. Refactoring `SceneBuffer::sync_region` — already shipped,
//! already perf-validated — to serve both this type and the cell-mirrored
//! path wasn't judged worth the risk to land alongside this feature without
//! its own benchmarking pass; a reasonable follow-up, not done here.
//!
//! # Concurrency (Helio#213)
//!
//! [`Self::mark_dirty`] used to take the outer `RwLock`'s **write** lock
//! unconditionally, even when no growth was needed — serializing every
//! concurrent mark against every other one regardless of which (disjoint)
//! rows they targeted. Fixed via [`ShadowRow`]: the shadow is
//! `Vec<ShadowRow<T>>` instead of `Vec<T>`, where each element supports
//! `&self`-based get/set (an `UnsafeCell` under a hand-written `Sync`, not a
//! `Mutex`/`Cell` — `Cell<T>` itself is never `Sync`, which is exactly why a
//! plain `Vec<Cell<T>>` doesn't work here despite every `T` being `Copy`).
//! `mark_dirty`'s common case (row already fits) now only needs the outer
//! lock's **read** side — multiple threads marking *disjoint* rows proceed
//! concurrently, matching [`super::GrowableSceneBuffer::write_row_growing`]'s
//! already-correct read-lock-first shape. Growth still needs the write lock
//! (reallocating `Vec<ShadowRow<T>>` requires exclusive access, same as any
//! `Vec` resize).
//!
//! **Soundness contract** (see [`ShadowRow`]'s own doc for the full
//! argument): two threads must never call `mark_dirty`/`reserve` for the
//! *same* row concurrently — trivially satisfied by every real caller,
//! since a row corresponds to exactly one `Entity`, and `World::insert`'s
//! own `&mut self` signature already prevents two threads from inserting
//! onto the same entity concurrently one layer up. [`Self::flush`] is
//! unaffected by any of this — it holds the outer lock's **write** side for
//! its whole duration, so it never runs concurrently with any `mark_dirty`
//! call (read-path or write-path), and reads every `ShadowRow` through that
//! exclusive access.
//!
//! **What this does NOT fix.** Helio#211's benchmark measured contention
//! through `GrowableSceneBuffer::write_row_growing` (the growable map, not
//! this dirty-tracked one) — a path that *already* used the same
//! read-lock-first shape this fix brings to `mark_dirty`, and it *still*
//! showed per-write cost increasing with thread count. That strongly
//! suggests a meaningful share of the observed contention is `wgpu::Queue`'s
//! own internal synchronization (a `Queue` is `Send + Sync` precisely
//! because `wgpu` serializes submissions to it internally), not solely
//! locking on SceneDB's own side — no amount of restructuring *this*
//! crate's locks removes synchronization that lives inside `wgpu` itself.
//! A genuinely lock-free (not just read-lock-first) redesign, or a
//! batch-writes-per-thread-then-one-call scheme, remain open follow-ups if
//! a future benchmark pass shows this fix + reservation (Helio#212,
//! removing *growth* from the concurrent path entirely) aren't sufficient —
//! deliberately not committed to speculatively here.
#![allow(unused_imports)]
use crate::gpu::dynamic_buffer::CapacityError;
use crate::gpu::scatter_write::ScatterBatch;
use crate::gpu::DirtyMask;
use crate::gpu::DynamicGpuBuffer;
use crate::gpu::SyncStats;
use crate::page::Pod;
use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::RwLock;

/// A single shadow row, readable/writable through `&self` — see this
/// module's "Concurrency" doc section for the full soundness argument.
/// Deliberately not `Cell<T>`: `Cell<T>` is never `Sync` for any `T`, which
/// would make `DirtyTrackedState<T>` (and therefore `DirtyTrackedSceneBuffer<T>`)
/// non-`Sync`, breaking the `Send + Sync` bound `DirtyTrackedGpuBufferDispatch`
/// already requires (needed to store this behind `Box<dyn ...>` in
/// `SceneGpuStore`, itself shared across threads via `Arc`).
#[doc(hidden)] pub struct ShadowRow<T>(#[doc(hidden)] pub UnsafeCell<T>);

#[expect(clippy::undocumented_unsafe_blocks, reason = "unsound: safe `&self` methods let two threads write and read one row")]
unsafe impl<T: Send> Sync for ShadowRow<T> {}

impl<T: Copy> ShadowRow<T> {
    #[doc(hidden)] pub fn new(value: T) -> Self {
        Self(UnsafeCell::new(value))
    }

    #[inline]
    #[doc(hidden)] pub fn get(&self) -> T {
        // SAFETY: single-writer-per-row contract (module doc) + `T: Copy`
        // means this read never races a concurrent write to the same row,
        // and never observes a partially-written value.
        unsafe { *self.0.get() }
    }

    #[inline]
    #[doc(hidden)] pub fn set(&self, value: T) {
        // SAFETY: same contract as `get`.
        unsafe {
            *self.0.get() = value;
        }
    }
}

#[doc(hidden)] pub struct DirtyTrackedState<T: Pod> {
    #[doc(hidden)] pub buf: DynamicGpuBuffer<T>,
    #[doc(hidden)] pub shadow: Vec<ShadowRow<T>>,
    #[doc(hidden)] pub dirty: DirtyMask,
    /// The rows whose value a component wrote ([`DirtyTrackedSceneBuffer::write`])
    /// and that were not cleared since: only there is an equal value no change.
    #[doc(hidden)] pub held: DirtyMask,
    /// The rows the last non-empty flush wrote, as `[count, row0, row1, ..]`
    /// (see [`FlushedRows`]); kept so GPU consumers can visit only those rows.
    #[doc(hidden)] pub flushed: DynamicGpuBuffer<u32>,
    /// The same rows on the CPU.
    #[doc(hidden)] pub flushed_rows: Arc<[u32]>,
    #[doc(hidden)] pub flush_sequence: u64,
    /// Set by every mark, cleared by the flush that uploads them: what lets
    /// an idle column's flush return without the write lock or a mask scan.
    #[doc(hidden)] pub pending: std::sync::atomic::AtomicBool,
}

impl<T: Pod> DirtyTrackedState<T> {
    /// Records `row`'s value; `held` says whether a component holds the row
    /// with it, or it is a row given up (or a value nobody compares).
    #[inline]
    fn put(&self, row: u32, value: T, held: bool) {
        self.shadow[row as usize].set(value);
        if held != self.held.is_marked(row) {
            if held {
                self.held.mark(row);
            } else {
                self.held.unmark(row);
            }
        }
        self.mark(row);
    }

    #[inline]
    fn mark(&self, row: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        self.dirty.mark(row);
        // Loaded first: concurrent markers then share the line instead of
        // each taking it. The flush's lock orders this against its reads.
        if !self.pending.load(Relaxed) {
            self.pending.store(true, Relaxed);
        }
    }
}

/// The rows the most recent non-empty [`DirtyTrackedSceneBuffer::flush`]
/// wrote, for GPU consumers that only need to revisit what changed.
///
/// `buffer` holds `[count, row0, row1, ..]` as `u32` words, rows ascending;
/// `count` is also known on the CPU so dispatches can be sized without a
/// readback. The list describes exactly one flush: `sequence` counts
/// non-empty flushes, so a consumer that last saw `sequence - 1` has seen
/// every write since, and any other gap (or a reallocation of the data
/// buffer, see [`DirtyTrackedSceneBuffer::epoch`]) means it must treat every
/// row as changed. The buffer is overwritten by the next non-empty flush.
///
/// `rows` is the same list for a consumer on the CPU, ascending: whether
/// anything it depends on is among them decides if there is GPU work at all.
/// `None` for a list built on the GPU.
#[derive(Clone, Debug)]
pub struct FlushedRows {
    pub buffer: wgpu::Buffer,
    pub count: u32,
    pub sequence: u64,
    pub rows: Option<Arc<[u32]>>,
}

/// Grows `state.shadow`/`state.dirty` (pure CPU, no GPU work) to cover
/// `new_len`, if it doesn't already — shared by [`DirtyTrackedSceneBuffer::mark_dirty`]
/// (grows lazily, one row at a time as marks arrive) and
/// [`DirtyTrackedSceneBuffer::reserve`] (grows eagerly, ahead of a known
/// batch). `DirtyMask` has no resize primitive of its own, so growing it
/// means rebuilding at the new capacity and re-marking whatever was already
/// dirty — only runs when `new_len` actually exceeds the current shadow
/// length, not on every call.
#[doc(hidden)] pub fn grow_shadow_to<T: Pod>(state: &mut DirtyTrackedState<T>, new_len: usize) {
    if new_len <= state.shadow.len() {
        return;
    }
    // SAFETY: `T: Pod`'s own safety contract (`page.rs`) guarantees
    // all-zero bytes are a valid `T`.
    state.shadow.resize_with(new_len, || ShadowRow::new(unsafe { std::mem::zeroed::<T>() }));
    state.dirty = state.dirty.resized(new_len as u32);
    state.held = state.held.resized(new_len as u32);
}

/// Uploads `dirty_rows` (already sorted ascending, already coalesced by the
/// caller into however many contiguous runs it forms) via one
/// `queue.write_buffer` call per run. The cheaper strategy when there are
/// few runs — see [`DirtyTrackedSceneBuffer::SCATTER_RUN_THRESHOLD`]'s doc.
#[doc(hidden)] pub fn flush_via_direct_writes<T: Pod>(
    buf: &mut DynamicGpuBuffer<T>,
    shadow: &[ShadowRow<T>],
    dirty_rows: &[u32],
    queue: &wgpu::Queue,
) -> SyncStats {
    let mut stats = SyncStats { ranges: 0, bytes: 0 };
    let mut run_buf: Vec<T> = Vec::new();
    let mut upload_run = |start: u32, end: u32, stats: &mut SyncStats| {
        run_buf.clear();
        run_buf.extend(shadow[start as usize..end as usize].iter().map(ShadowRow::get));
        buf.write(queue, start, &run_buf);
        stats.ranges += 1;
        stats.bytes += ((end - start) as usize * std::mem::size_of::<T>()) as u64;
    };
    let mut run_start = dirty_rows[0];
    let mut run_end = run_start + 1;
    for &row in &dirty_rows[1..] {
        if row == run_end {
            run_end = row + 1;
            continue;
        }
        upload_run(run_start, run_end, &mut stats);
        run_start = row;
        run_end = row + 1;
    }
    upload_run(run_start, run_end, &mut stats);
    stats
}

/// Type-erased counterpart, mirroring [`super::GrowableGpuBufferDispatch`]'s
/// own reasoning (the buffer lives behind a lock, so `&wgpu::Buffer` can't be
/// returned directly — [`Self::with_buffer`] is the lock-safe replacement).
pub trait DirtyTrackedGpuBufferDispatch: Send + Sync {
    /// Records `data` as row `row`'s new value and marks it dirty — no GPU
    /// work at all (not even a device/queue borrow) unless growth is needed,
    /// in which case only the CPU-side shadow/mask grow; the GPU buffer
    /// itself grows lazily, at the next [`Self::flush`].
    fn mark_dirty_bytes(&self, row: u32, data: &[u8]);

    /// See [`DirtyTrackedSceneBuffer::write`].
    fn write_bytes(&self, row: u32, data: &[u8]);

    /// See [`DirtyTrackedSceneBuffer::release`].
    fn release_row(&self, row: u32);

    /// Uploads every row marked dirty since the last flush, coalesced into
    /// as few `queue.write_buffer` calls as adjacency allows. Grows the GPU
    /// buffer to match the shadow's capacity first, if needed — this is the
    /// only point this type's growth can (in principle) fail, and it can't
    /// in practice, since these buffers are never registered with a
    /// `max_capacity` ceiling (see `SceneGpuStore::register_dirty_tracked_gpu_buffer`).
    ///
    /// Rows in many separate runs go to `batch` instead, and are on the GPU
    /// once the caller has submitted it.
    fn flush(&self, queue: &wgpu::Queue, batch: &mut ScatterBatch) -> SyncStats;

    /// Grows the shadow and GPU buffer to `capacity` right now. See
    /// [`DirtyTrackedSceneBuffer::reserve`].
    fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError>;

    /// Shrinks the shadow and GPU buffer to fit `highest_live_row`. See
    /// [`DirtyTrackedSceneBuffer::shrink_to_fit`].
    fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool;

    fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer));

    /// See [`DirtyTrackedSceneBuffer::epoch`].
    fn epoch(&self) -> u64;

    /// See [`DirtyTrackedSceneBuffer::flushed_rows`].
    fn flushed_rows(&self) -> Option<FlushedRows>;

    /// Type-erased counterpart to [`DirtyTrackedSceneBuffer::get`] — `None`
    /// if `row` has never been written. Lets a caller that only has a
    /// `ComponentId` in hand (e.g. [`super::SceneGpuStore::read_dirty_tracked_row_bytes`])
    /// read a row's current value without needing the concrete `T` to
    /// downcast to.
    fn read_row_bytes(&self, row: u32) -> Option<Vec<u8>>;

    /// Gives `visit` the CPU-side shadow's `rows`, in order, up to its end.
    fn visit_rows(&self, rows: std::ops::Range<u32>, visit: &mut dyn FnMut(u32, &[u8]));

    fn as_any(&self) -> &dyn std::any::Any;
}

pub struct DirtyTrackedSceneBuffer<T: Pod> {
    #[doc(hidden)] pub device: Arc<wgpu::Device>,
    #[doc(hidden)] pub state: RwLock<DirtyTrackedState<T>>,
}

impl<T: Pod + Send + Sync + 'static> DirtyTrackedSceneBuffer<T> {
    pub fn new(device: Arc<wgpu::Device>, label: &str, initial_capacity: u32) -> Self {
        // gpu::scatter_write's shader treats every element as whole `u32`
        // words -- see its module doc for why this is the one requirement
        // on `T` that isn't already implied by `Pod`.
        assert_eq!(
            std::mem::size_of::<T>() % 4,
            0,
            "DirtyTrackedSceneBuffer requires size_of::<T>() to be a multiple of 4 bytes \
             (scatter-write operates on whole u32 words); got {} bytes",
            std::mem::size_of::<T>(),
        );
        let buf = DynamicGpuBuffer::new(&device, label, initial_capacity);
        // SAFETY: `T: Pod`'s own safety contract (`page.rs`) guarantees
        // all-zero bytes are a valid `T` -- the same invariant `CellStorage`
        // itself relies on for freshly-allocated, not-yet-written rows.
        let shadow = (0..initial_capacity).map(|_| ShadowRow::new(unsafe { std::mem::zeroed::<T>() })).collect();
        Self {
            state: RwLock::new(DirtyTrackedState {
                buf,
                shadow,
                dirty: DirtyMask::new(initial_capacity),
                held: DirtyMask::new(initial_capacity),
                // Capacity 1, not 0 -- a zero-sized wgpu buffer is invalid (`size`
                // must be > 0). Grows to whatever a flush actually needs, same as
                // every other lazily-grown buffer in this crate.
                flushed: DynamicGpuBuffer::new(&device, &format!("{label}-flushed-rows"), 1),
                flushed_rows: Arc::new([]),
                flush_sequence: 0,
                pending: Default::default(),
            }),
            device,
        }
    }

    /// Records `value` as row `row`'s new value and marks it dirty.
    ///
    /// Fast path (row already within the current shadow length — the
    /// overwhelming common case once a buffer has warmed up): only the
    /// outer lock's **read** side is needed, via [`ShadowRow`]'s `&self`
    /// get/set — multiple threads marking *disjoint* rows proceed
    /// concurrently. See this module's "Concurrency" doc section for the
    /// full soundness argument and its one real precondition (never call
    /// this for the same row from two threads at once).
    ///
    /// Slow path (growth needed): escalates to the write lock, same as
    /// [`super::GrowableSceneBuffer::write_row_growing`]'s own
    /// double-checked shape — re-checks under the write lock in case
    /// another thread already grew far enough while this one was waiting
    /// for it.
    pub fn mark_dirty(&self, row: u32, value: T) {
        self.put(row, value, false);
    }

    /// [`Self::mark_dirty`] for a component's own write: the value the row
    /// already holds from the last such write is not a change. Nothing is
    /// marked then, so neither the flush, its row list nor the column's
    /// content generation says that the row moved. The first write after
    /// the row was cleared ([`Self::mark_dirty`]) or left ([`Self::release`])
    /// always marks, also when the bytes are the ones the row was left with:
    /// a component that arrives is a change.
    pub fn write(&self, row: u32, value: T) {
        self.put(row, value, true);
    }

    /// The component that wrote `row` left it; its bytes stay.
    pub fn release(&self, row: u32) {
        let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
        if row < state.held.capacity() {
            state.held.unmark(row);
        }
    }

    #[inline]
    fn put(&self, row: u32, value: T, held: bool) {
        {
            let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
            if let Some(shadow) = state.shadow.get(row as usize) {
                let unchanged = held
                    && state.held.is_marked(row)
                    && super::as_bytes(&[shadow.get()]) == super::as_bytes(&[value]);
                if !unchanged {
                    state.put(row, value, held);
                }
                return;
            }
        }
        let mut state = self.state.write().expect("DirtyTrackedSceneBuffer lock poisoned");
        if row as usize >= state.shadow.len() {
            let mut new_len = state.shadow.len().max(1);
            while new_len <= row as usize {
                new_len = new_len.saturating_mul(2);
            }
            grow_shadow_to(&mut state, new_len);
        }
        state.put(row, value, held);
    }

    /// Grows the CPU-side shadow (and `DirtyMask`) to cover `capacity` right
    /// now, and the underlying GPU buffer to match, ahead of any
    /// `mark_dirty`/`flush` call that would otherwise trigger either
    /// lazily. See [`crate::gpu::DynamicGpuBuffer::reserve`]'s doc for the
    /// intent — moving a known-size batch's reallocation cost off the
    /// per-insert/per-flush critical path. Growing the GPU buffer here too
    /// (not just the shadow) means a `flush()` right after a reserved batch
    /// doesn't ALSO need to grow it at that point.
    pub fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError> {
        let mut state = self.state.write().expect("DirtyTrackedSceneBuffer lock poisoned");
        // The GPU buffer first: it checks the device's ceiling, so a
        // reservation past it fails before the shadow allocates its rows.
        if state.buf.capacity() < capacity {
            state.buf.reserve(&self.device, queue, capacity)?;
        }
        grow_shadow_to(&mut state, capacity as usize);
        Ok(())
    }

    /// Shrinks both the CPU-side shadow and the underlying GPU buffer to
    /// the smallest size that still covers `highest_live_row` (plus
    /// `slack_factor` headroom). See
    /// [`crate::gpu::DynamicGpuBuffer::shrink_to_fit`]'s doc — same
    /// semantics, applied to both halves of this type's storage together
    /// (shrinking only the GPU buffer while leaving a larger shadow around
    /// would just waste CPU memory for no benefit).
    pub fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool {
        let mut state = self.state.write().expect("DirtyTrackedSceneBuffer lock poisoned");
        let target = (((highest_live_row as u64 + 1) as f64 * slack_factor.max(1.0) as f64).ceil() as u64)
            .min(u32::MAX as u64) as usize;
        if target >= state.shadow.len() {
            return false;
        }
        state.shadow.truncate(target);
        state.shadow.shrink_to_fit();
        state.dirty = state.dirty.resized(target as u32);
        state.held = state.held.resized(target as u32);
        state.buf.shrink_to_fit(&self.device, queue, highest_live_row, slack_factor)
    }

    /// Above this many contiguous runs, [`Self::flush`] switches from direct
    /// `queue.write_buffer`-per-run uploads to [`super::scatter_write`]'s
    /// GPU-side scatter pass. Below it, direct writes win (scatter's fixed
    /// cost -- a bind group and a compute dispatch -- isn't paid back
    /// by avoiding just a couple of `write_buffer` calls). Above it, scatter
    /// wins decisively, because its cost is constant in run count while
    /// direct writes' is linear -- see `gpu::scatter_write`'s module doc for
    /// the real measurement this threshold is picked from (roughly uniform
    /// scattered churn at realistic entity counts produces dirty sets that
    /// are ~all runs of length 1, i.e. thousands of runs).
    #[doc(hidden)] pub const SCATTER_RUN_THRESHOLD: u32 = 4;

    /// See [`DirtyTrackedGpuBufferDispatch::flush`].
    pub fn flush(&self, queue: &wgpu::Queue, batch: &mut ScatterBatch) -> SyncStats {
        {
            let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
            // A mark racing this is picked up by the next flush.
            if !state.pending.load(std::sync::atomic::Ordering::Relaxed)
                && state.buf.capacity() as usize >= state.shadow.len()
            {
                return SyncStats { ranges: 0, bytes: 0 };
            }
        }
        let mut state = self.state.write().expect("DirtyTrackedSceneBuffer lock poisoned");
        let shadow_len = state.shadow.len() as u32;
        if state.buf.capacity() < shadow_len {
            state
                .buf
                .ensure_capacity(&self.device, queue, shadow_len)
                .expect("DirtyTrackedSceneBuffer never sets a max_capacity -- growth cannot fail");
        }

        // Gather every dirty row once -- O(capacity/64 + dirty_count), the
        // same cost the old row-by-row coalescing scan already paid
        // (Helio#214) -- and count how many contiguous runs they'd form.
        // That count decides the strategy below; the gathered list itself
        // is what BOTH strategies actually upload from.
        let mut dirty_rows: Vec<u32> = Vec::new();
        let mut run_count: u32 = 0;
        let mut run_end: u32 = 0;
        state.dirty.for_each_marked(|row| {
            if dirty_rows.is_empty() || row != run_end {
                run_count += 1;
            }
            run_end = row + 1;
            dirty_rows.push(row);
        });
        if dirty_rows.is_empty() {
            *state.pending.get_mut() = false;
            return SyncStats { ranges: 0, bytes: 0 };
        }

        // Which rows this flush wrote is exposed too: `[count, rows..]`.
        let count = dirty_rows.len() as u32;
        state
            .flushed
            .ensure_capacity(&self.device, queue, count + 1)
            .expect("flushed-row list has no max_capacity -- growth cannot fail");
        let DirtyTrackedState { buf, shadow, flushed, .. } = &mut *state;
        let stats = if run_count <= Self::SCATTER_RUN_THRESHOLD {
            let mut list = Vec::with_capacity(dirty_rows.len() + 1);
            list.push(count);
            list.extend_from_slice(&dirty_rows);
            flushed.write(queue, 0, &list);
            flush_via_direct_writes(buf, shadow, &dirty_rows, queue)
        } else {
            batch.push(&dirty_rows, |row| shadow[row as usize].get(), buf.buffer(), flushed.buffer());
            SyncStats { ranges: 1, bytes: u64::from(count) * std::mem::size_of::<T>() as u64 }
        };
        state.flushed_rows = dirty_rows.into();
        state.flush_sequence += 1;
        state.dirty.clear_all();
        *state.pending.get_mut() = false;
        stats
    }

    /// The rows the last non-empty flush wrote; `None` before the first.
    pub fn flushed_rows(&self) -> Option<FlushedRows> {
        let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
        (state.flush_sequence > 0).then(|| FlushedRows {
            buffer: state.flushed.buffer().clone(),
            count: state.flushed_rows.len() as u32,
            sequence: state.flush_sequence,
            rows: Some(state.flushed_rows.clone()),
        })
    }

    pub fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
        f(state.buf.buffer());
    }

    /// Reads `row`'s current CPU-side shadow value — `None` if `row` has
    /// never been written (past the shadow's current length). Cheap (a read
    /// lock + one `ShadowRow::get`), no GPU access — the shadow IS the
    /// source of truth regardless of whether it's been flushed yet.
    ///
    /// Exists for [`super::var_len_pool`]'s benefit: freeing a `Vec<T>`
    /// field's previous pool allocation before writing a new one needs to
    /// know what that previous allocation *was* (the `VarLenHandle` this
    /// buffer holds when `T = VarLenHandle`), and a GPU readback for that on
    /// every write would defeat the entire point of deferred/coalesced
    /// writes — the CPU shadow already has the answer for free.
    pub fn get(&self, row: u32) -> Option<T> {
        let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
        ((row as usize) < state.shadow.len()).then(|| state.shadow[row as usize].get())
    }

    /// Bump count of the underlying GPU buffer since construction — grows
    /// only at [`Self::flush`] (or [`Self::reserve`]), never at
    /// [`Self::mark_dirty`] itself, so this is a direct measure of how many
    /// times the actual `wgpu::Buffer` has been reallocated. Compare against
    /// a previously observed value to know whether a bind group built
    /// against this column needs rebuilding, same as
    /// [`super::GrowableSceneBuffer::epoch`].
    pub fn epoch(&self) -> u64 {
        self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned").buf.epoch()
    }
}

/// One element from its bytes.
fn element<T: Pod>(data: &[u8]) -> T {
    assert_eq!(data.len(), std::mem::size_of::<T>(), "byte slice length must equal one element");
    // SAFETY: `T: Pod`, and `data` is exactly one element's worth of bytes
    // (asserted above) -- a valid, unaligned read of `T` by value.
    unsafe { std::ptr::read_unaligned(data.as_ptr() as *const T) }
}

impl<T: Pod + Send + Sync + 'static> DirtyTrackedGpuBufferDispatch for DirtyTrackedSceneBuffer<T> {
    fn mark_dirty_bytes(&self, row: u32, data: &[u8]) {
        self.mark_dirty(row, element(data));
    }

    fn write_bytes(&self, row: u32, data: &[u8]) {
        self.write(row, element(data));
    }

    fn release_row(&self, row: u32) {
        self.release(row);
    }

    fn flush(&self, queue: &wgpu::Queue, batch: &mut ScatterBatch) -> SyncStats {
        DirtyTrackedSceneBuffer::flush(self, queue, batch)
    }

    fn flushed_rows(&self) -> Option<FlushedRows> {
        DirtyTrackedSceneBuffer::flushed_rows(self)
    }

    fn reserve(&self, queue: &wgpu::Queue, capacity: u32) -> Result<(), CapacityError> {
        DirtyTrackedSceneBuffer::reserve(self, queue, capacity)
    }

    fn shrink_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) -> bool {
        DirtyTrackedSceneBuffer::shrink_to_fit(self, queue, highest_live_row, slack_factor)
    }

    fn with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        DirtyTrackedSceneBuffer::with_buffer(self, f)
    }

    fn epoch(&self) -> u64 {
        DirtyTrackedSceneBuffer::epoch(self)
    }

    fn read_row_bytes(&self, row: u32) -> Option<Vec<u8>> {
        let value = DirtyTrackedSceneBuffer::get(self, row)?;
        // SAFETY: `T: Pod` guarantees every byte of `value` is a valid,
        // fully-initialized byte -- reinterpreting it as its own byte
        // representation is exactly what `Pod` exists to make sound.
        let bytes = unsafe {
            std::slice::from_raw_parts(&value as *const T as *const u8, std::mem::size_of::<T>())
        };
        Some(bytes.to_vec())
    }

    fn visit_rows(&self, rows: std::ops::Range<u32>, visit: &mut dyn FnMut(u32, &[u8])) {
        let state = self.state.read().expect("DirtyTrackedSceneBuffer lock poisoned");
        let end = rows.end.min(state.shadow.len() as u32);
        for row in rows.start..end {
            visit(row, super::as_bytes(&[state.shadow[row as usize].get()]));
        }
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}
