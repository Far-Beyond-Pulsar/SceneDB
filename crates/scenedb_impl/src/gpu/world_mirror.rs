//! Bridges [`crate::world::World`]'s entity-indexed archetype storage to
//! [`SceneGpuStore`]'s GPU-mirrored columns.
//!
//! `World` is `CellStorage`/`Handle`-free by design (it's the crate's
//! archetype ECS, not the paged storage layer `#[gpu]` mirroring was
//! originally built against — see `GpuColumnSet::write_gpu`'s
//! `Handle`-taking signature). This module lets a component's `#[gpu]`
//! fields be mirrored to their registered GPU buffer anyway, keyed by
//! `Entity::index()` instead of `Handle::index()` — the two are the same
//! *kind* of stable per-slot key, just from two different storage layers.
//!
//! The mechanism is entirely additive and opt-in:
//!
//! - Nothing here runs unless a [`GpuMirrorHandle`] has been attached to a
//!   `World` via [`crate::world::World::attach_gpu_mirror`]. Until then,
//!   `World::insert` behaves exactly as it always has.
//! - Once attached, every `World::insert`/`insert_tracked` call looks up
//!   `T`'s `ComponentId` in a link-time-populated dispatch registry (see
//!   "Dispatch mechanism" below) and, if `T` has `#[gpu]` fields, writes
//!   them to their buffer at row = `entity.index()`.
//!
//! This keeps [`crate::world`] itself free of any *public* GPU-specific
//! API surface — the new state lives behind a `#[cfg(feature = "gpu")]`
//! field and one `#[cfg(feature = "gpu")]` block in `insert_inner`, so a
//! `--no-default-features` build of this crate is byte-for-byte the
//! `World` that existed before this module — C0's actual guarantee (zero
//! GPU deps without the feature) holds exactly as before.
//!
//! # Dispatch mechanism (and why it isn't compile-time specialization)
//!
//! An earlier version of this module tried to resolve "does `T` have
//! `#[gpu]` fields" at compile time via the "autoref specialization" trick
//! (an inherent method competing with a blanket trait method, exploiting
//! Rust's inherent-beats-trait method-resolution priority). **That does not
//! work here, and the reason is worth recording precisely** so it doesn't
//! get re-attempted: `World::insert_inner<T: Component>` is itself an
//! unconstrained generic function. Rust resolves method calls inside a
//! generic function body once, using only `T`'s *declared* bounds
//! (`Component`) — never per-monomorphization — so a specialization
//! decision written inside that body can't observe whether the *substituted*
//! `T` additionally implements `GpuColumnSet`; only code written where `T`
//! is *already concrete* (e.g. inside a macro-generated, non-generic
//! function) can. Confirmed empirically two ways before landing this
//! version: (1) a minimal standalone repro of the autoref trick called from
//! inside a generic wrapper function always picked the fallback arm,
//! regardless of the concrete type substituted, while the exact same trait
//! setup called directly on concrete types (no generic wrapper) picked the
//! right arm every time; (2) `tests/world_gpu_mirror.rs`'s real-device
//! readback caught the resulting silent no-op directly (an all-zero buffer)
//! before this fix landed.
//!
//! The working mechanism is a link-time registry instead: `#[derive(SceneStore)]`
//! emits, for any type with at least one `#[gpu]` field, a **non-generic**
//! dispatch function (concrete `T` baked in at macro-expansion time) plus a
//! [`GpuMirrorRegistration`] submitted via `inventory` (the same link-time
//! registration mechanism `SubsystemRegistry`/`DynMethodRegistry` already
//! use elsewhere in this crate/`pulsar_reflection`). [`World::insert_inner`]
//! looks the registration up by the `ComponentId` it already computes for
//! archetype indexing (no extra `TypeId` resolution) — a single `HashMap`
//! lookup, paid only when a mirror is attached, same as `component_id::<T>()`
//! itself already costs a thread-local scan on every insert regardless.
//! Not literally free, but the closest achievable without nightly
//! `#[feature(specialization)]`, and correct — which the compile-time
//! attempt, despite compiling cleanly with no errors or warnings pointing
//! at the problem, was not.
#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::world_mirror::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::component::ComponentId;
use crate::runtime::AppendTable;
use crate::gpu::scatter_write::ScatterBatch;
use crate::gpu::{DirtyTrackedSceneBuffer, GpuColumnSet, SceneGpuStore, SyncStats, TextureStore};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};







pub(crate) trait GenerationMirrorGpuWorldMirrorImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new(device: Arc<wgpu::Device>) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_note_gpu_bearing_insert(&self, row: u32, generation: u32);
    #[allow(dead_code, clippy::all)]
    fn note_despawn(&self, row: u32, new_generation: u32);
    #[allow(dead_code, clippy::all)]
    fn flush(&self, queue: &wgpu::Queue, batch: &mut ScatterBatch) -> SyncStats;
    #[allow(dead_code, clippy::all)]
    fn imp_buffer_handle(&self) -> super::BufferHandle;
    #[allow(dead_code, clippy::all)]
    fn imp_with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer));
    #[allow(dead_code, clippy::all)]
    fn imp_epoch(&self) -> u64;
}

impl GenerationMirrorGpuWorldMirrorImpl for GenerationMirror {
    fn new(device: Arc<wgpu::Device>) -> Self {
        // Small initial capacity, unbounded growth -- matches every other
        // World-mirrored buffer's recommended (register_gpu_columns_growable)
        // configuration; see that method's doc for why World-mirrored
        // buffers specifically should never set a max_capacity ceiling.
        Self {
            buf: DirtyTrackedSceneBuffer::new(device, "scenedb-world-mirror-generations", 64),
            gpu_mirrored_rows: GpuMirroredRows::new(),
            content_generation: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Called from `World::insert_inner` the first time `row` receives a
    /// component with `#[gpu]` fields (i.e. exactly once per entity, not
    /// once per `#[gpu]`-bearing component it happens to carry, and never
    /// for an entity that never gets one at all). Marks `generation` (the
    /// value already assigned at spawn, just not yet communicated to the
    /// GPU) dirty for the next [`Self::flush`]. A no-op if this row was
    /// already marked — a later insert of a second `#[gpu]`-bearing
    /// component type onto the same entity doesn't change its generation,
    /// so there is nothing new to mark.
     fn imp_note_gpu_bearing_insert(&self, row: u32, generation: u32) {
        if self.gpu_mirrored_rows.mark_first_time(row) {
            self.buf.mark_dirty(row, generation);
        }
    }

    /// Called from `World::despawn_inner`. Marks the freshly-bumped
    /// `new_generation` dirty for the next [`Self::flush`] — but only if
    /// this row ever actually received a `#[gpu]`-bearing insert
    /// ([`Self::note_gpu_bearing_insert`]); otherwise there is nothing on
    /// the GPU at this row that needs invalidating, and this is a complete
    /// no-op (one `GpuMirroredRows` read-lock check, nothing else). Clears
    /// the row's flag either way, so a future entity that reuses this slot
    /// starts fresh and must earn its own GPU-mirror cost by actually
    /// carrying a `#[gpu]` field, exactly like a brand-new entity would.
     fn note_despawn(&self, row: u32, new_generation: u32) {
        if self.gpu_mirrored_rows.clear(row) {
            self.buf.mark_dirty(row, new_generation);
        }
    }

    /// Uploads every row marked dirty since the last flush, coalesced into
    /// contiguous runs. Called from `World::flush_gpu_mirror`, alongside
    /// (not instead of) the store's columns, once per frame; `batch` takes the
    /// scattered rows with theirs.
     fn flush(&self, queue: &wgpu::Queue, batch: &mut ScatterBatch) -> SyncStats {
        profiling::profile_scope_loc!("World::gpu::GenerationMirror::flush");
        let stats = self.buf.flush(queue, batch);
        if stats.ranges > 0 {
            self.content_generation.fetch_add(1, Ordering::Relaxed);
        }
        stats
    }

    /// The generation buffer as a consumer-facing handle: one `u32` per
    /// entity index, the entity's current generation for every row that has
    /// ever carried a `#[gpu]` component (other rows read as zero). A shader
    /// joining a row that records another entity's `(index, generation)`
    /// compares the recorded generation against this one before trusting
    /// that entity's rows. `content_generation` moves whenever a flush
    /// uploaded generations, `epoch` when the buffer was reallocated.
     fn imp_buffer_handle(&self) -> super::BufferHandle {
        let mut buffer = None;
        self.buf.with_buffer(&mut |b| buffer = Some(b.clone()));
        super::BufferHandle {
            buffer: buffer.expect("with_buffer always yields the buffer"),
            epoch: self.buf.epoch(),
            row_bytes: std::mem::size_of::<u32>() as u64,
            content_generation: self.content_generation.load(Ordering::Relaxed),
        }
    }

     fn imp_with_buffer(&self, f: &mut dyn FnMut(&wgpu::Buffer)) {
        self.buf.with_buffer(f);
    }

     fn imp_epoch(&self) -> u64 {
        self.buf.epoch()
    }

}

pub(crate) const API_GPU_WORLD_MIRROR_GENERATIONMIRROR: pulsar_scenedb::gpu::world_mirror::GenerationMirrorGpuWorldMirrorFns = pulsar_scenedb::gpu::world_mirror::GenerationMirrorGpuWorldMirrorFns {
    note_gpu_bearing_insert: <GenerationMirror as GenerationMirrorGpuWorldMirrorImpl>::imp_note_gpu_bearing_insert,
    buffer_handle: <GenerationMirror as GenerationMirrorGpuWorldMirrorImpl>::imp_buffer_handle,
    with_buffer: <GenerationMirror as GenerationMirrorGpuWorldMirrorImpl>::imp_with_buffer,
    epoch: <GenerationMirror as GenerationMirrorGpuWorldMirrorImpl>::imp_epoch,
};




pub(crate) trait GpuMirroredRowsGpuWorldMirrorImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn mark_first_time(&self, row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn clear(&self, row: u32) -> bool;
}

impl GpuMirroredRowsGpuWorldMirrorImpl for GpuMirroredRows {
    fn new() -> Self {
        Self { rows: RwLock::new(Vec::new()) }
    }

    /// Returns `true` the first time `row` is marked; returns `false` on
    /// every call after that for the same row, until [`Self::clear`] resets
    /// it.
    fn mark_first_time(&self, row: u32) -> bool {
        let idx = row as usize;
        {
            let rows = self.rows.read().expect("GpuMirroredRows lock poisoned");
            if idx < rows.len() {
                return !rows[idx].swap(true, Ordering::Relaxed);
            }
        }
        let mut rows = self.rows.write().expect("GpuMirroredRows lock poisoned");
        if idx >= rows.len() {
            rows.resize_with(idx + 1, || AtomicBool::new(false));
        }
        !rows[idx].swap(true, Ordering::Relaxed)
    }

    /// Clears `row`'s flag and returns what it was before clearing (i.e.
    /// whether the caller should treat this as "there was GPU-mirrored data
    /// here that needs invalidating"). A row past the end of the backing
    /// `Vec` (never marked) returns `false` without growing anything --
    /// read-lock only, never escalates.
    fn clear(&self, row: u32) -> bool {
        let idx = row as usize;
        let rows = self.rows.read().expect("GpuMirroredRows lock poisoned");
        if idx >= rows.len() {
            return false;
        }
        rows[idx].swap(false, Ordering::Relaxed)
    }

}




pub(crate) trait GpuMirrorHandleGpuWorldMirrorImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(store: Arc<SceneGpuStore>, queue: Arc<wgpu::Queue>) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_with_texture_store(self, texture_store: Arc<RwLock<TextureStore>>) -> Result<Self, crate::gpu::BufferRegistrationError>;
    #[allow(dead_code, clippy::all)]
    fn imp_texture_store(&self) -> Option<Arc<RwLock<TextureStore>>>;
    #[allow(dead_code, clippy::all)]
    fn imp_shares_state_with(&self, other: &GpuMirrorHandle) -> bool;
}

impl GpuMirrorHandleGpuWorldMirrorImpl for GpuMirrorHandle {
     fn imp_new(store: Arc<SceneGpuStore>, queue: Arc<wgpu::Queue>) -> Self {
        let generations = Arc::new(GenerationMirror::new(store.imp_device_arc()));
        Self { store, queue, generations, texture_store: None }
    }

     fn imp_with_texture_store(
        mut self,
        texture_store: Arc<RwLock<TextureStore>>,
    ) -> Result<Self, crate::gpu::BufferRegistrationError> {
        texture_store
            .read()
            .expect("SceneDB texture store lock poisoned")
            .imp_register_key(self.store.buffer_registry())?;
        self.texture_store = Some(texture_store);
        Ok(self)
    }

     fn imp_texture_store(&self) -> Option<Arc<RwLock<TextureStore>>> {
        self.texture_store.clone()
    }

    /// Whether `other` is a clone of this handle (same store, queue and
    /// liveness mirror), as opposed to an independently constructed one.
     fn imp_shares_state_with(&self, other: &GpuMirrorHandle) -> bool {
        Arc::ptr_eq(&self.store, &other.store)
            && Arc::ptr_eq(&self.queue, &other.queue)
            && Arc::ptr_eq(&self.generations, &other.generations)
    }

}

pub(crate) const API_GPU_WORLD_MIRROR_GPUMIRRORHANDLE: pulsar_scenedb::gpu::world_mirror::GpuMirrorHandleGpuWorldMirrorFns = pulsar_scenedb::gpu::world_mirror::GpuMirrorHandleGpuWorldMirrorFns {
    new: <GpuMirrorHandle as GpuMirrorHandleGpuWorldMirrorImpl>::imp_new,
    with_texture_store: <GpuMirrorHandle as GpuMirrorHandleGpuWorldMirrorImpl>::imp_with_texture_store,
    texture_store: <GpuMirrorHandle as GpuMirrorHandleGpuWorldMirrorImpl>::imp_texture_store,
    shares_state_with: <GpuMirrorHandle as GpuMirrorHandleGpuWorldMirrorImpl>::imp_shares_state_with,
};













// ── Link-time dispatch registry ─────────────────────────────────────────







/// Every registration submitted for one component, in link order. A
/// component may carry several: its own `#[gpu]` columns and any derived
/// rows registered for it elsewhere (see [`write_derived_row`]). Each one
/// runs on every write; none replaces another.
fn group_by_component<R, F: Copy>(
    registrations: impl Iterator<Item = R>,
    entry: impl Fn(R) -> (ComponentId, F),
) -> HashMap<ComponentId, Vec<F>> {
    let mut map: HashMap<ComponentId, Vec<F>> = HashMap::new();
    for registration in registrations {
        let (id, f) = entry(registration);
        map.entry(id).or_default().push(f);
    }
    map
}

/// This copy's dispatch, clear and release functions by component, each
/// extended by attached copies' registrations (see `crate::runtime`).
static DISPATCH: AppendTable<DispatchFn> = AppendTable::new(|| {
    group_by_component(pulsar_reflection::inventory::iter::<GpuMirrorRegistration>(), |r| {
        ((r.component_id)(), r.dispatch)
    })
});
static CLEAR: AppendTable<ClearFn> = AppendTable::new(|| {
    group_by_component(pulsar_reflection::inventory::iter::<GpuClearRegistration>(), |r| {
        ((r.component_id)(), r.clear)
    })
});
static RELEASE: AppendTable<ReleaseFn> = AppendTable::new(|| {
    group_by_component(pulsar_reflection::inventory::iter::<VarLenReleaseRegistration>(), |r| {
        ((r.component_id)(), r.release)
    })
});



pub(crate) const GPU_DISPATCH_OWN: GpuDispatchRuntime = GpuDispatchRuntime {
        dispatch: |id| DISPATCH.get(id),
        clear: |id| CLEAR.get(id),
        release: |id| RELEASE.get(id),
};



pub(crate) trait GpuRegistrationsGpuWorldMirrorImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn collected() -> Self;
}

impl GpuRegistrationsGpuWorldMirrorImpl for GpuRegistrations {
     fn collected() -> Self {
        Self {
            dispatch: pulsar_reflection::inventory::iter::<GpuMirrorRegistration>().collect(),
            clear: pulsar_reflection::inventory::iter::<GpuClearRegistration>().collect(),
            release: pulsar_reflection::inventory::iter::<VarLenReleaseRegistration>().collect(),
        }
    }

}


/// Add an attached copy's registrations to this copy's tables.
pub(crate) fn extend(registrations: &GpuRegistrations) {
    DISPATCH.extend(registrations.dispatch.iter().map(|r| ((r.component_id)(), r.dispatch)));
    CLEAR.extend(registrations.clear.iter().map(|r| ((r.component_id)(), r.clear)));
    RELEASE.extend(registrations.release.iter().map(|r| ((r.component_id)(), r.release)));
}

/// Looks up `id`'s dispatch functions, if any were registered for it
/// (`#[derive(SceneStore)]` registers one for a type with at least one
/// `#[gpu]` field; a derived row registers another). `id` is expected to
/// already be in hand — [`crate::world::World::insert_inner`] computes it
/// via `component_id::<T>()` for archetype indexing regardless of GPU
/// mirroring, so this adds exactly one `HashMap` lookup on top, not a
/// second `TypeId` resolution. Callers run every function in the slice.
#[inline]
pub(crate) fn dispatch_for(id: ComponentId) -> Option<&'static [DispatchFn]> {
    (crate::runtime::runtime().gpu.dispatch)(id)
}













/// Looks up `id`'s GPU-row clear functions (the derive's own and any
/// derived row's).
#[inline]
pub(crate) fn clear_dispatch_for(id: ComponentId) -> Option<&'static [ClearFn]> {
    (crate::runtime::runtime().gpu.clear)(id)
}







/// Looks up `id`'s var-len release function, if the derive generated one
/// (i.e. the type has at least one `Vec<T>`-typed `#[gpu]` field, interned
/// or not). Called from `World::despawn_inner`/`remove_inner` — see those
/// call sites' docs for why a dedicated registry, rather than folding this
/// into [`dispatch_for`]'s existing one, is the right shape (a type with
/// ONLY scalar `#[gpu]` fields has a dispatch entry but no release entry,
/// and the two dispatch signatures take different arguments).
#[inline]
pub(crate) fn release_dispatch_for(id: ComponentId) -> Option<&'static [ReleaseFn]> {
    (crate::runtime::runtime().gpu.release)(id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{GpuColumnDesc, MirrorMode};
    use crate::token::TypeToken;

    /// A minimal hand-rolled `GpuColumnSet` type (mirrors the shape
    /// `#[derive(SceneStore)]` would generate for one `#[gpu]` field),
    /// registered exactly the way the derive's generated code would.
    #[repr(transparent)]
    #[derive(Clone, Copy)]
    struct TestField(u32);
    unsafe impl crate::page::Pod for TestField {}

    #[derive(Clone, Copy)]
    struct TestComponent {
        value: TestField,
    }
    unsafe impl crate::page::Pod for TestComponent {}
    impl GpuColumnSet for TestComponent {
        fn gpu_columns() -> Vec<GpuColumnDesc> {
            vec![GpuColumnDesc {
                field_token: TypeToken::of::<TestField>(),
                field_offset: std::mem::offset_of!(TestComponent, value),
                mode: MirrorMode::DirtyTracked,
                buffer_name: "value",
                upload: None,
            }]
        }
        fn write_gpu(
            _store: &SceneGpuStore,
            _id: crate::gpu::CellId,
            _cell: &mut crate::cell::CellStorage,
            _handle: crate::handle::Handle,
            _data: &Self,
            _phase: &impl crate::gpu::SimulateWitness,
        ) {
        }
    }

    fn test_dispatch(mirror: &GpuMirrorHandle, row: u32, data: *const (), is_new_insert: bool) {
        let data = unsafe { &*(data as *const TestComponent) };
        write_gpu_columns_at_row(mirror.store(), mirror.queue(), row, data, is_new_insert);
    }

    pulsar_reflection::inventory::submit! {
        GpuMirrorRegistration {
            component_id: crate::component::component_id::<TestComponent>,
            dispatch: test_dispatch,
        }
    }

    #[test]
    fn a_type_with_a_submitted_registration_is_found_by_its_component_id() {
        let id = crate::component::component_id::<TestComponent>();
        assert!(
            dispatch_for(id).is_some(),
            "TestComponent submitted a GpuMirrorRegistration in this same module — must be found"
        );
    }

    #[test]
    fn a_type_with_no_registration_is_not_found() {
        struct NeverRegistered;
        let id = crate::component::component_id::<NeverRegistered>();
        assert!(dispatch_for(id).is_none());
    }
}

pub(crate) const API_GPU_WORLD_MIRROR_FREE: pulsar_scenedb::gpu::world_mirror::GpuWorldMirrorFreeFns = pulsar_scenedb::gpu::world_mirror::GpuWorldMirrorFreeFns {
    dispatch_for,
    clear_dispatch_for,
    release_dispatch_for,
};
