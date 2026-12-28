//! The SceneDB-owned multi-cell device-side store (M2b-α §2, design Rev 2):
//! region-partitioned scene SSBOs shared across every registered CELL. Each
//! cell owns a disjoint `[row_base, row_base+capacity)` slice of the
//! transform and slot-mirror buffers and a disjoint
//! `[slot_base, slot_base+capacity+headroom)` slice of the generation buffer
//! (`RegionPool`, §7). Constructed on the engine-level device context (C0).
//!
//! Mirrored columns must be written via `SceneGpuStore::write_transform` and
//! compacted via `SceneGpuStore::compact_all`; raw column access bypasses
//! dirty tracking.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::scene_store::*;
#[allow(unused_imports)]
use crate::imps::*;
use super::{
    BufferAccess, BufferHandle, BufferKey, CapacityError, DirtyMask, DirtyTrackedGpuBufferDispatch,
    DirtyTrackedSceneBuffer, EngineGpuContext, FlushedRows, GenerationBuffer, GpuBufferDispatch,
    GpuBufferRegistry, GrowableGpuBufferDispatch, GrowableSceneBuffer, RegionError, RegionPool,
    SceneBuffer, SimulateWitness, SubmissionTracker, SyncStats,
};
use crate::page::Pod;
use crate::cell::{CellStorage, PendingRetire};
use crate::component::{component_id, ComponentId};
use crate::handle::Handle;
use crate::spatial::InstanceInfo;
use crate::token::HasTypeToken;
use super::tier::{Tier, TierAuditKey, TierSpan};
use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};














// SAFETY: a bare marker impl (`HasTypeToken` derives its `TypeToken` purely
// from `Self`'s `TypeId`/layout via the blanket impl this crate provides for
// every `Pod` type elsewhere) — see `token.rs`. `CellMetadataRow` needs no
// bespoke reflection metadata beyond what registering it as a row-buffer
// element requires (`Pod + HasTypeToken + 'static`).



















pub(crate) trait CellGpuStateGpuSceneStoreImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_dirty_column(&self, id: ComponentId) -> Option<&DirtyMask>;
    #[allow(dead_code, clippy::all)]
    fn dirty_columns_iter(&self) -> impl Iterator<Item = (ComponentId, &DirtyMask)>;
}

impl CellGpuStateGpuSceneStoreImpl for CellGpuState {
    /// The dirty mask for one mirrored column, or `None` if this cell has no
    /// such column registered. One bounds-checked index — no hashing (see
    /// [`CellGpuState::dirty_columns`]).
    #[inline]
    fn imp_dirty_column(&self, id: ComponentId) -> Option<&DirtyMask> {
        self.dirty_columns.get(id.0 as usize).and_then(Option::as_ref)
    }

    /// Every registered column's `(id, mask)` pair, skipping the dense
    /// table's holes. Frame-boundary use (compact/sync), not the write path.
    #[inline]
    fn dirty_columns_iter(&self) -> impl Iterator<Item = (ComponentId, &DirtyMask)> {
        self.dirty_columns
            .iter()
            .enumerate()
            .filter_map(|(i, m)| m.as_ref().map(|mask| (ComponentId(i as u32), mask)))
    }

}

pub(crate) const API_GPU_SCENE_STORE_CELLGPUSTATE: pulsar_scenedb::gpu::scene_store::CellGpuStateGpuSceneStoreFns = pulsar_scenedb::gpu::scene_store::CellGpuStateGpuSceneStoreFns {
    dirty_column: <CellGpuState as CellGpuStateGpuSceneStoreImpl>::imp_dirty_column,
};












pub(crate) trait SceneGpuStoreGpuSceneStoreImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_device_arc(&self) -> Arc<wgpu::Device>;
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, cfg: SceneGpuConfig) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_assert_share_compatible(existing: &SharedOwner, key: BufferKey, elem_tid: TypeId, elem_size: usize, access: BufferAccess, mode: MirrorMode, incoming_tag: SharedKindTag);
    #[allow(dead_code, clippy::all)]
    fn imp_resolve_buffer(&self, key: BufferKey) -> Option<(wgpu::Buffer, u64)>;
    #[allow(dead_code, clippy::all)]
    fn imp_resolve_buffer_handle(&self, key: BufferKey) -> Option<BufferHandle>;
    #[allow(dead_code, clippy::all)]
    fn imp_flushed_rows(&self, key: BufferKey) -> Option<FlushedRows>;
    #[allow(dead_code, clippy::all)]
    fn imp_visit_rows(&self, key: BufferKey, rows: std::ops::Range<u32>, visit: &mut dyn FnMut(u32, &[u8])) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_buffer_key_for(&self, id: ComponentId) -> Option<BufferKey>;
    #[allow(dead_code, clippy::all)]
    fn imp_mark_column_dirty(&self, id: CellId, component_id: ComponentId, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_generation_write_count(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_write_generation(&self, state: &CellGpuState, local_slot: u32, generation: u32);
    #[allow(dead_code, clippy::all)]
    fn ensure_dirty_column(state: &mut CellGpuState, id: ComponentId, row_capacity: u32) -> &mut DirtyMask;
    #[allow(dead_code, clippy::all)]
    fn imp_register_cell(&mut self, cell: &CellStorage, class: usize) -> Result<CellId, RegionError>;
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(ctx: &EngineGpuContext, cfg: SceneGpuConfig, cells: &[(usize, &CellStorage)]) -> (Self, Vec<CellId>);
    #[allow(dead_code, clippy::all)]
    fn imp_unregister_cell(&mut self, id: CellId, cell: &mut CellStorage, last_serial: u64);
    #[allow(dead_code, clippy::all)]
    fn retire_all(&mut self, cells: &mut [CellSlot<'_>]) -> u32;
    #[allow(dead_code, clippy::all)]
    fn compact_all(&mut self, cells: &mut [CellSlot<'_>]);
    #[allow(dead_code, clippy::all)]
    fn sync_all(&mut self, cells: &mut [CellSlot<'_>]) -> SyncStats;
    #[allow(dead_code, clippy::all)]
    fn imp_row_region_base(&self, id: CellId) -> u32;
    #[allow(dead_code, clippy::all)]
    fn imp_transform_buffer(&self) -> wgpu::Buffer;
    #[allow(dead_code, clippy::all)]
    fn imp_buffer_for_id(&self, id: ComponentId) -> Option<wgpu::Buffer>;
    #[allow(dead_code, clippy::all)]
    fn imp_write_row_bytes(&self, id: ComponentId, queue: &wgpu::Queue, data: &[u8], row: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn note_content_write_for_id(&self, id: ComponentId);
    #[allow(dead_code, clippy::all)]
    fn imp_write_row_bytes_growing(&self, id: ComponentId, queue: &wgpu::Queue, data: &[u8], row: u32) -> Option<Result<(), CapacityError>>;
    #[allow(dead_code, clippy::all)]
    fn imp_with_growable_buffer_for_id(&self, id: ComponentId, f: &mut dyn FnMut(&wgpu::Buffer));
    #[allow(dead_code, clippy::all)]
    fn imp_growable_epoch_for_id(&self, id: ComponentId) -> Option<u64>;
    #[allow(dead_code, clippy::all)]
    fn imp_growable_capacity_for_id(&self, id: ComponentId) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn imp_mark_gpu_row_dirty(&self, id: ComponentId, row: u32, data: &[u8]) -> bool;
    fn imp_write_gpu_row(&self, id: ComponentId, row: u32, data: &[u8]) -> bool;
    fn imp_release_gpu_row(&self, id: ComponentId, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_read_dirty_tracked_row_bytes(&self, id: ComponentId, row: u32) -> Option<Vec<u8>>;
    #[allow(dead_code, clippy::all)]
    fn imp_configure_tiers(&self, cfg: super::tier::TierConfig, materializations: &[super::tier::MaterializationSpec]) -> Result<(), super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_touch_tier(&self, sel: super::tier::TierSelector, span: super::tier::TierSpan, target: super::tier::Tier) -> Result<(), super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_release_tier(&self, sel: super::tier::TierSelector, span: super::tier::TierSpan) -> Result<(), super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_tier_peek(&self, sel: super::tier::TierSelector) -> Result<super::tier::TierPeek, super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_tier_read(&self, sel: super::tier::TierSelector, expected_generation: u64, out: &mut [u8]) -> Result<(), super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_complete_tier_fetch(&self, fetch: &super::tier::TierFetch, out: &mut [u8]) -> Result<u64, super::tier::TierError>;
    #[allow(dead_code, clippy::all)]
    fn imp_flush_tier_transitions(&self, queue: &wgpu::Queue) -> super::tier::TierStats;
    #[allow(dead_code, clippy::all)]
    fn imp_tier_vram_used(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_tier_texture(&self, source_pool: &BufferKey) -> Option<wgpu::Texture>;
    #[allow(dead_code, clippy::all)]
    fn imp_tier_audit(&self) -> Vec<super::tier::TierAuditRecord>;
    #[allow(dead_code, clippy::all)]
    fn row_stride_for(&self, id: ComponentId) -> Option<u64>;
    #[allow(dead_code, clippy::all)]
    fn row_payload_type_for(&self, id: ComponentId) -> Option<std::any::TypeId>;
    #[allow(dead_code, clippy::all)]
    fn execute_pool_transition(&self, hooks: &dyn super::tier::TieredPoolHooks, pool_key: BufferKey, target: &super::tier::TierSelector, kind: super::tier::TransitionKind, offset: u64, st: super::tier::SlotState, queue: &wgpu::Queue, stats: &mut super::tier::TierStats);
    #[allow(dead_code, clippy::all)]
    fn execute_row_transition_claimed(&self, column: ComponentId, row: u32, target: &super::tier::TierSelector, kind: super::tier::TransitionKind, seq: u64, stride: u64, queue: &wgpu::Queue, stats: &mut super::tier::TierStats);
    #[allow(dead_code, clippy::all)]
    fn row_transition_inner(&self, column: ComponentId, row: u32, target: &super::tier::TierSelector, kind: super::tier::TransitionKind, stride: u64, queue: &wgpu::Queue, stats: &mut super::tier::TierStats);
    #[allow(dead_code, clippy::all)]
    fn pool_vram_bytes_of(&self, hooks: &dyn super::tier::TieredPoolHooks, offset: u64) -> u64;
    #[allow(dead_code, clippy::all)]
    fn flight_pool_promote(&self, hooks: &dyn super::tier::TieredPoolHooks, pool_key: BufferKey, offset: u64, st: super::tier::SlotState, through_rank: u32, queue: &wgpu::Queue, stats: &mut super::tier::TierStats);
    #[allow(dead_code, clippy::all)]
    fn evacuate_lru_vram_excluding(&self, needed: u64, exclude: &[super::tier::TierSelector], stats: &mut super::tier::TierStats) -> bool;
    #[allow(dead_code, clippy::all)]
    fn reconcile_ram_pressure(&self, stats: &mut super::tier::TierStats);
    #[allow(dead_code, clippy::all)]
    fn imp_flush_gpu_mirror(&self, queue: &wgpu::Queue) -> SyncStats;
    #[allow(dead_code, clippy::all)]
    fn flush_batch(&self, queue: &wgpu::Queue, batch: super::scatter_write::ScatterBatch) -> SyncStats;
    #[allow(dead_code, clippy::all)]
    fn imp_with_dirty_tracked_buffer_for_id(&self, id: ComponentId, f: &mut dyn FnMut(&wgpu::Buffer));
    #[allow(dead_code, clippy::all)]
    fn imp_dirty_tracked_epoch_for_id(&self, id: ComponentId) -> Option<u64>;
    #[allow(dead_code, clippy::all)]
    fn imp_reserve_world_mirror_capacity(&self, queue: &wgpu::Queue, n: u32) -> Result<(), CapacityError>;
    #[allow(dead_code, clippy::all)]
    fn imp_shrink_world_mirror_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32);
    #[allow(dead_code, clippy::all)]
    fn imp_instance_info_buffer(&self) -> wgpu::Buffer;
    #[allow(dead_code, clippy::all)]
    fn imp_slot_mirror_buffer(&self) -> &wgpu::Buffer;
    #[allow(dead_code, clippy::all)]
    fn imp_gpu_column_descs_for(&self, _cell_id: CellId) -> Vec<GpuColumnDesc>;
    #[allow(dead_code, clippy::all)]
    fn imp_generation_buffer(&self) -> &wgpu::Buffer;
    #[allow(dead_code, clippy::all)]
    fn telemetry_gpu_buffers(&self) -> std::sync::RwLockReadGuard<'_, HashMap<ComponentId, Arc<dyn GpuBufferDispatch>>>;
    #[allow(dead_code, clippy::all)]
    fn telemetry_row_pools(&self) -> &[RegionPool];
    #[allow(dead_code, clippy::all)]
    fn telemetry_slot_pools(&self) -> &[RegionPool];
    #[allow(dead_code, clippy::all)]
    fn telemetry_cells(&self) -> &[Option<CellGpuState>];
}

impl SceneGpuStoreGpuSceneStoreImpl for SceneGpuStore {
    /// Cheap `Arc` clone of the device this store was constructed with.
    /// Needed by anything that must allocate a NEW buffer alongside this
    /// store's own (e.g. [`crate::gpu::world_mirror::GenerationMirror`],
    /// which owns a device-independent growable buffer rather than one
    /// registered in this store's own `gpu_buffers`/`growable_gpu_buffers`
    /// maps) without threading a separate `Arc<wgpu::Device>` through every
    /// call site that already has a `&SceneGpuStore` in hand.
     fn imp_device_arc(&self) -> Arc<wgpu::Device> {
        Arc::clone(&self.device)
    }

     fn imp_new(ctx: &EngineGpuContext, cfg: SceneGpuConfig) -> Self {
        let mut row_pools = Vec::with_capacity(cfg.classes.len());
        let mut slot_pools = Vec::with_capacity(cfg.classes.len());
        let mut row_offset = 0u32;
        let mut slot_offset = 0u32;
        for class in &cfg.classes {
            let slot_region_size = class.capacity + cfg.tombstone_headroom;
            row_pools.push(RegionPool::imp_new(row_offset, class.capacity, class.max_resident_cells));
            slot_pools.push(RegionPool::imp_new(slot_offset, slot_region_size, class.max_resident_cells));
            // Checked accumulation: a pathological config must fail loudly at
            // construction, not wrap into silently-undersized SSBOs.
            row_offset = row_offset
                .checked_add(
                    class
                        .capacity
                        .checked_mul(class.max_resident_cells)
                        .expect("row capacity overflow"),
                )
                .expect("row capacity overflow");
            slot_offset = slot_offset
                .checked_add(
                    slot_region_size
                        .checked_mul(class.max_resident_cells)
                        .expect("slot capacity overflow"),
                )
                .expect("slot capacity overflow");
        }
        // Every buffer this constructor allocates is SceneDB's (`vram::owner`).
        let _vram_owner = super::vram::owner();
        let store = Self {
            device: Arc::clone(ctx.device()),
            queue: Arc::clone(ctx.queue()),
            registry: GpuBufferRegistry::imp_new(),
            owners: RwLock::new(HashMap::new()),
            column_keys: RwLock::new(HashMap::new()),
            gpu_buffers: RwLock::new(HashMap::new()),
            growable_gpu_buffers: RwLock::new(HashMap::new()),
            dirty_tracked_gpu_buffers: RwLock::new(HashMap::new()),
            scatter: super::scatter_write::ScatterWritePipeline::imp_new(ctx.device()),
            var_len_pools: RwLock::new(HashMap::new()),
            interned_var_len_pools: RwLock::new(HashMap::new()),
            tier_engine: Arc::new(super::tier::TierEngine::new()),
            tier_pools: RwLock::new(HashMap::new()),
            tier_interned: RwLock::new(HashMap::new()),
            retiring_pools: RwLock::new(Vec::new()),
            slot_mirror: SceneBuffer::new(ctx.device(), "scenedb-slot-mirror", row_offset),
            generations: GenerationBuffer::imp_new(ctx.device(), slot_offset),
            // Per-cell metadata stride is 8 bytes (design §4.1: f32 alpha +
            // u32 domain). Allocated at final stride now (§10); α has no
            // writer.
            cell_metadata: ctx.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("scenedb-cell-metadata"),
                size: cfg.max_cells_metadata as u64 * 8,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            tracker: SubmissionTracker::imp_new(),
            phase: Phase::Write,
            row_pools,
            slot_pools,
            cells: Vec::new(),
            gen_writes: AtomicU64::new(0),
        };
        // Register built-in GPU buffers under stable, documented keys — these
        // are the store's two always-present shared buffers (every cell's
        // transform / instance-info region lives in one physical buffer).
        store.register_gpu_buffer::<[f32; 16], [f32; 16]>(
            row_offset,
            ctx.device(),
            BufferKey::of("scenedb-instances"),
            MirrorMode::DirtyTracked,
        );
        store.register_gpu_buffer::<InstanceInfo, InstanceInfo>(
            row_offset,
            ctx.device(),
            BufferKey::of("scenedb-instance-info"),
            MirrorMode::DirtyTracked,
        );
        // Remaining store builtins (issue #41 collapse map): reachable by
        // key through the SAME registry the shared/`#[gpu(buffer=...)]`
        // fields resolve through, alongside their existing dedicated
        // accessors (`generation_buffer()`/`slot_mirror_buffer()`/
        // `cell_metadata_buffer()`, unchanged). All three are fixed-capacity
        // and allocated exactly once, right here — never reallocated, so
        // one `register_row` call each is the complete registration; no
        // `sync` call site is needed anywhere else in this store for them.
        store
            .registry
            .register_row::<u32>(GENERATION_BUFFER_KEY, store.generations.buffer().clone(), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .expect("GENERATION_BUFFER_KEY is a fresh key on every new store");
        store
            .registry
            .register_row::<u32>(SLOT_MIRROR_BUFFER_KEY, store.slot_mirror.buffer().clone(), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .expect("SLOT_MIRROR_BUFFER_KEY is a fresh key on every new store");
        store
            .registry
            .register_row::<CellMetadataRow>(CELL_METADATA_BUFFER_KEY, store.cell_metadata.clone(), BufferAccess::ReadOnly, MirrorMode::DirtyTracked)
            .expect("CELL_METADATA_BUFFER_KEY is a fresh key on every new store");
        store
    }

    /// Panics unless `existing` (the already-registered owner of `key`) is
    /// compatible with a new declaration of element type `elem_tid`, size
    /// `elem_size`, access, mode, and registration path `incoming_tag`. A
    /// shared `BufferKey` may never span the fixed/growable/dirty-tracked
    /// paths, and any metadata disagreement is a config error, loudly
    /// panicked at store-construction time (never a silent alias).
    fn imp_assert_share_compatible(
        existing: &SharedOwner,
        key: BufferKey,
        elem_tid: TypeId,
        elem_size: usize,
        access: BufferAccess,
        mode: MirrorMode,
        incoming_tag: SharedKindTag,
    ) {
        let existing_tag = match &existing.kind {
            SharedKind::Fixed(_) => SharedKindTag::Fixed,
            SharedKind::Growable(_) => SharedKindTag::Growable,
            SharedKind::DirtyTracked(_) => SharedKindTag::DirtyTracked,
        };
        assert_eq!(
            existing_tag, incoming_tag,
            "buffer key {key:?}: already registered through the {existing_tag:?} path, \
             incoming declaration is {incoming_tag:?} — the same key may never span the \
             fixed / growable / dirty-tracked registration paths",
        );
        assert_eq!(
            existing.element_type_id, elem_tid,
            "buffer key {key:?}: shared-key element type mismatch — first declarer used type id {:?}, \
             this declarer is {:?}. Two components may share a buffer key only when their fields agree \
             on the raw element type",
            existing.element_type_id, elem_tid,
        );
        assert_eq!(
            existing.element_size, elem_size,
            "buffer key {key:?}: shared-key element size mismatch ({} vs {elem_size} bytes)",
            existing.element_size,
        );
        assert_eq!(
            existing.access, access,
            "buffer key {key:?}: shared-key access mismatch ({:?} vs {access:?})",
            existing.access,
        );
        assert_eq!(
            existing.mode, mode,
            "buffer key {key:?}: shared-key mirror-mode mismatch ({:?} vs {mode:?}) — Once fields share \
             only with Once, DirtyTracked only with DirtyTracked",
            existing.mode,
        );
    }

    /// Resolve a shared `BufferKey` to the physical `wgpu::Buffer` backing it
    /// (the renderer handoff: build bind groups against the buffer a set of
    /// shared-key columns actually live in) plus its current element count.
    /// `None` if `key` was never registered. The handle reflects the LIVE
    /// buffer even after growth — it is cloned fresh from the dispatch object
    /// on every call, not cached at registration.
    ///
    /// The second value is an ELEMENT COUNT, not an allocation epoch — for a
    /// rebind-detecting handoff (owned buffer + epoch), use
    /// [`Self::resolve_buffer_handle`] instead.
     fn imp_resolve_buffer(&self, key: BufferKey) -> Option<(wgpu::Buffer, u64)> {
        let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
        let owner = owners.get(&key)?;
        let handle = match &owner.kind {
            SharedKind::Fixed(b) => b.buffer().clone(),
            SharedKind::Growable(b) => Self::current_handle(&mut |f| b.with_buffer(f)),
            SharedKind::DirtyTracked(b) => Self::current_handle(&mut |f| b.with_buffer(f)),
        };
        let element_count = handle.size() / owner.element_size as u64;
        Some((handle, element_count))
    }

    /// The Tier 1 renderer handoff: resolve `key` to its current
    /// [`BufferHandle`] (an owned `wgpu::Buffer` clone plus an allocation
    /// `epoch` that bumps exactly once per reallocation). `None` if `key` was
    /// never registered.
    ///
    /// A `Fixed` (cell-mirrored) buffer never reallocates after
    /// registration, so its epoch is always `0`. A `Growable`/`DirtyTracked`
    /// (World-mirrored) buffer's epoch is read live from its owning dispatch
    /// object — [`GrowableGpuBufferDispatch::epoch`] /
    /// [`DirtyTrackedGpuBufferDispatch::epoch`], which already increment
    /// correctly on every grow-triggered reallocation — so this is always
    /// current, never a stale snapshot frozen at first registration.
    ///
    /// This also syncs the live buffer/epoch into the keyed
    /// [`GpuBufferRegistry`] (`self.registry`) and returns its
    /// [`GpuBufferRegistry::resolve`] result, so the registry — the single
    /// namespace resource entries (`GeometryArena`, `TextureStore`) will
    /// eventually share — is the actual terminal source of truth for this
    /// handoff, not a write-only snapshot nobody reads.
     fn imp_resolve_buffer_handle(&self, key: BufferKey) -> Option<BufferHandle> {
        let (buffer, epoch) = {
            let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
            // Variable-length payload pools are registry-owned resources,
            // not fixed/growable column owners. Their writes keep the
            // registry current through `sync_var_len_pool`, so let that
            // registry be the resolution path when no column owner exists.
            let Some(owner) = owners.get(&key) else {
                return self.registry.imp_resolve(key);
            };
            match &owner.kind {
                SharedKind::Fixed(b) => (b.buffer().clone(), 0u64),
                SharedKind::Growable(b) => (Self::current_handle(&mut |f| b.with_buffer(f)), b.epoch()),
                SharedKind::DirtyTracked(b) => {
                    (Self::current_handle(&mut |f| b.with_buffer(f)), b.epoch())
                }
            }
        };
        self.registry.imp_sync(key, buffer, epoch);
        self.registry.imp_resolve(key)
    }

    /// The rows `key`'s buffer received in its last non-empty mirror flush
    /// (see [`FlushedRows`]). `None` unless `key` is a dirty-tracked column
    /// that has flushed.
     fn imp_flushed_rows(&self, key: BufferKey) -> Option<FlushedRows> {
        let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
        match &owners.get(&key)?.kind {
            SharedKind::DirtyTracked(b) => b.flushed_rows(),
            _ => None,
        }
    }

    /// Gives `visit` the current values of `rows` of `key`'s column (see
    /// `SceneGpuStore::visit_rows`).
     fn imp_visit_rows(&self, key: BufferKey, rows: std::ops::Range<u32>, visit: &mut dyn FnMut(u32, &[u8])) -> bool {
        let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
        match owners.get(&key).map(|owner| &owner.kind) {
            Some(SharedKind::DirtyTracked(b)) => {
                b.visit_rows(rows, visit);
                true
            }
            _ => false,
        }
    }

    /// The `BufferKey` a `ComponentId` was registered under, if any — lets
    /// callers learn which shared (or auto-generated) buffer a column aliases,
    /// and lets [`Self::register_cell`] deduplicate warm-up across aliases.
     fn imp_buffer_key_for(&self, id: ComponentId) -> Option<BufferKey> {
        self.column_keys.read().expect("SceneGpuStore column_keys lock poisoned").get(&id).copied()
    }

    /// Mark a column's row as dirty for the next GPU sync.
    /// Called by the derive macro's generated `write_gpu()`.
    ///
    /// # Panics
    ///
    /// Panics if `id` has not been registered.  Silently ignores unknown
    /// component ids (the column was registered via `register_gpu_buffer`,
    /// and every `#[gpu]` field's type gets one).
     fn imp_mark_column_dirty(&self, id: CellId, component_id: ComponentId, row: u32) {
        let state = self.cells[id.0 as usize]
            .as_ref()
            .expect("cell unregistered");
        if let Some(mask) = state.imp_dirty_column(component_id) {
            mask.imp_mark(row);
        }
    }

    /// Test instrument: how many generation-buffer writes this store has
    /// issued across every cell (asserting upload minimality, §4).
    ///
    /// Counts only `write_generation` calls (per-slot, shadow-gated). The
    /// recycled-region tail scrub in `register_cell` (§11 D2-tail
    /// carry-forward) bypasses this counter deliberately: it is a
    /// region-lifecycle bulk write (once per promotion, not per slot), not
    /// the per-slot stamp this instrument exists to bound.
    #[doc(hidden)]
     fn imp_generation_write_count(&self) -> u64 {
        self.gen_writes.load(Ordering::Relaxed)
    }

    /// Shadow-gated generation upload: writes VRAM (and the shadow) only when
    /// `generation` differs from the last value uploaded for `local_slot`,
    /// translated to the cell's global slot via `state.slot_base`.
    ///
    /// Deliberately NOT the slot-mirror dirty trigger: this gate is
    /// SLOT-scoped, but mirror staleness is ROW-scoped — a retired slot
    /// recycled into a different row arrives with its generation already
    /// shadowed (the retire stamped it), so the gate stays silent while the
    /// new row's mirror entry is stale (fail-open C6, Task 4 review). The
    /// mirror trigger is `sync_all`'s self-healing boundary scan.
    fn imp_write_generation(&self, state: &CellGpuState, local_slot: u32, generation: u32) {
        assert!(
            local_slot < state.slot_capacity,
            "slot {local_slot} beyond region capacity {} — write must never land in a neighbor's region",
            state.slot_capacity
        );
        if state.gen_shadow[local_slot as usize].load(Ordering::Relaxed) == generation {
            return;
        }
        self.generations.imp_write(&self.queue, state.slot_base + local_slot, generation);
        state.gen_shadow[local_slot as usize].store(generation, Ordering::Relaxed);
        self.gen_writes.fetch_add(1, Ordering::Relaxed);
    }

    /// Ensure a dirty mask exists for the given component id in this cell.
    /// Used by write paths to lazily create the mask when a column is first
    /// written (instead of requiring it to exist at registration time).
    fn ensure_dirty_column(state: &mut CellGpuState, id: ComponentId, row_capacity: u32) -> &mut DirtyMask {
        let idx = id.0 as usize;
        if state.dirty_columns.len() <= idx {
            state.dirty_columns.resize_with(idx + 1, || None);
        }
        state.dirty_columns[idx].get_or_insert_with(|| DirtyMask::imp_new(row_capacity))
    }

    /// §4.1 promotion primitive (α: registration; β reuses it for promotion):
    /// allocates row+slot regions, bulk-rebuilds the generation region from
    /// the registry, seeds the gen-shadow, marks all occupied rows dirty in
    /// the transform mask. The slot mirror needs no warm-up — the first
    /// `sync_all` boundary scan uploads every occupied row's slot entry.
    ///
    /// **Panic vs. decline:** the two failure modes below are deliberately
    /// different in kind. Pool exhaustion (`RowsExhausted`/`SlotsExhausted`)
    /// is an ordinary runtime condition — a graceful `Err` the executor
    /// declines on (the cell stays in its current domain, §8) — because a
    /// full grid is expected, not a bug. The `assert!`s below it (cell rows/
    /// slots exceeding the class's region capacity) are invariant violations:
    /// a cell that does not fit the size class it was registered under is a
    /// caller/config bug, not a transient condition, so those panic by
    /// design rather than returning `Err`.
     fn imp_register_cell(&mut self, cell: &CellStorage, class: usize) -> Result<CellId, RegionError> {
        if self.row_pools[class].free_count() == 0 {
            return Err(RegionError::RowsExhausted);
        }
        if self.slot_pools[class].free_count() == 0 {
            return Err(RegionError::SlotsExhausted);
        }
        let row_base = self.row_pools[class].imp_alloc().expect("checked free_count above");
        let slot_base = self.slot_pools[class].imp_alloc().expect("checked free_count above");
        let row_capacity = self.row_pools[class].region_size();
        let slot_capacity = self.slot_pools[class].region_size();

        assert!(
            cell.rows_in_use() <= row_capacity,
            "cell occupies {} rows but class capacity is {row_capacity}",
            cell.rows_in_use()
        );
        let gens = cell.registry().generations();
        assert!(gens.len() as u32 <= slot_capacity, "cell has more slots ({}) than its region capacity {slot_capacity}", gens.len());
        self.generations.imp_rebuild_region(&self.queue, slot_base, gens);

        // Tail scrub (§11 D2-tail carry-forward, binding for β): `gens`
        // covers only the registry's allocated-slot prefix, never the full
        // region. On a FRESH region the tail is already zero (never
        // written), but on a RECYCLED region (post-eviction, `unregister_cell`)
        // the tail still holds the prior tenant's VRAM generations — an
        // allocated-but-never-written slot in the new tenant would fail
        // fail-open, validating against a stranger's stale generation. Zero
        // the tail unconditionally; the write is a no-op in cost terms only
        // when `occupied == slot_capacity` (headroom-free region). Cold
        // path: once per promotion, not per slot — deliberately NOT counted
        // by `gen_writes` (see that counter's doc).
        let occupied = gens.len() as u32;
        if occupied < slot_capacity {
            let tail_zeros = vec![0u32; (slot_capacity - occupied) as usize];
            self.queue.write_buffer(
                self.generations.buffer(),
                (slot_base + occupied) as u64 * 4,
                super::as_bytes(&tail_zeros),
            );
        }

        // gen_shadow: 0 by construction for every slot (including the tail
        // computed above — a recycled region's shadow must forget the prior
        // tenant's shadow state too, not just its VRAM bytes), then seeded
        // for the occupied prefix from the registry.
        let gen_shadow: Vec<AtomicU32> = (0..slot_capacity).map(|_| AtomicU32::new(0)).collect();
        for (slot, &generation) in gens.iter().enumerate() {
            gen_shadow[slot].store(generation, Ordering::Relaxed);
        }

        // Warm up dirty masks for every GPU buffer column THIS CELL HAS.
        // For built-in buffers ([f32; 16] and InstanceInfo), this ensures
        // the first sync_all uploads every occupied row.  Any additional
        // GPU-mirrored columns registered via register_gpu_buffer are also
        // warmed up here when the cell actually carries them.
        // Dense table sized to the highest registered GPU-column id; holes
        // (unregistered ids, and index 0 which `ComponentId` reserves) stay
        // `None`. Built once here so every subsequent write is a Vec index.
        //
        // Shared-key aliasing (`#[gpu(buffer = "key")]`, cell-mirrored
        // path): two `ComponentId`s that declared the same `BufferKey` alias
        // ONE physical buffer whose rows are a shared pool. Per CELL, each
        // key's pool slice is consumed by AT MOST ONE column — so a cell
        // that carries two same-key columns would have both claiming the
        // identical row region of the same buffer (a contradiction: either
        // column's first sync would overwrite the other's rows). That is a
        // config error, and it panics LOUDLY here at registration rather
        // than corrupting the pool on the first sync. Otherwise, exactly the
        // one column this cell carries for a key is warmed (an alias the
        // cell doesn't carry gets no mask — its sync_all contribution is
        // nothing).
        let gpu_buffers = self.gpu_buffers.read().expect("SceneGpuStore gpu_buffers lock poisoned");
        let widest = gpu_buffers.keys().map(|id| id.0 as usize).max().unwrap_or(0);
        let mut dirty_columns: Vec<Option<DirtyMask>> = Vec::new();
        dirty_columns.resize_with(widest + 1, || None);
        let mut warmed: HashSet<BufferKey> = HashSet::new();
        for id in gpu_buffers.keys() {
            if cell.imp_column_raw_bytes(*id).is_none() {
                continue;
            }
            let key = self
                .imp_buffer_key_for(*id)
                .expect("registered GPU buffer always has a column key");
            assert!(
                !warmed.contains(&key),
                "cell carries two columns sharing buffer key {key:?} ({:?} and a prior column) — \
                 a shared pool's rows are one column's per cell; two same-key columns in one cell \
                 would overwrite each other's rows on the first sync. Split them across cells, or \
                 use distinct keys",
                id,
            );
            warmed.insert(key);
            let mask = DirtyMask::imp_new(row_capacity);
            mask.imp_mark_range(cell.rows_in_use());
            dirty_columns[id.0 as usize] = Some(mask);
        }
        // No slot-mirror warm-up: `sync_all`'s self-healing boundary scan is
        // the SOLE dirty_slots marker and scratch/shadow writer. The shadow
        // starts all-MAX (= never uploaded; real local slots are always
        // < slot_capacity < u32::MAX), so the first boundary marks and
        // uploads every occupied row on its own. Keeping mark/fill paired in
        // exactly one place removes the "mark without a scratch fill uploads
        // stale bytes" footgun.
        let dirty_slots = DirtyMask::imp_new(row_capacity);

        self.cells.push(Some(CellGpuState {
            class,
            row_base,
            slot_base,
            slot_capacity,
            dirty_columns,
            dirty_slots,
            slot_scratch: vec![0u32; row_capacity as usize],
            slot_shadow: vec![u32::MAX; row_capacity as usize],
            pending: VecDeque::new(),
            gen_shadow,
        }));
        Ok(CellId(self.cells.len() as u32 - 1))
    }

    /// Test 14 (C0 companion gate): build a fresh multi-cell store on a fresh
    /// device purely from every cell's CPU-authoritative columns (no GPU-only
    /// state exists to lose, design §3 "derived data is not stored"). Returns
    /// the rebuilt store paired with each input cell's freshly assigned
    /// `CellId`, in the same order as `cells`.
    ///
    /// Precondition per cell: no rows may be pinned (all pending retires
    /// drained via `retire_all`) — recovery of in-flight retirement across a
    /// device loss is M4 scope; rebuilding while a pin is outstanding would
    /// strand it permanently (the pin bit lives only in `CellStorage`, and
    /// this fresh store has no queued `PendingRetire` to eventually unpin
    /// it). Verbatim message carried over from M2a's `GpuStore::rebuild_from`.
    ///
    /// For each cell: `register_cell` already rebuilds that cell's generation
    /// region, seeds the gen shadow, and marks every occupied row dirty in
    /// the transform mask (§4.1 warm-up) — but `write_rows` below is an
    /// UNCONDITIONAL bulk write, so those warm-up marks are cleared right
    /// after to avoid double-uploading the same bytes at the first boundary.
    /// The slot mirror has no warm-up marker of its own (its sole dirty
    /// trigger is `sync_all`'s self-healing boundary scan, which hasn't run
    /// yet for a freshly rebuilt store), so it is bulk-filled here too —
    /// scratch and shadow alike — matching exactly what that boundary scan
    /// would otherwise produce on its first pass.
     fn imp_rebuild(
        ctx: &EngineGpuContext,
        cfg: SceneGpuConfig,
        cells: &[(usize, &CellStorage)],
    ) -> (Self, Vec<CellId>) {
        let mut store = Self::imp_new(ctx, cfg);
        let mut ids = Vec::with_capacity(cells.len());
        for &(class, cell) in cells {
            debug_assert!(
                (0..cell.rows_in_use()).all(|r| !cell.imp_is_row_pinned(r)),
                "rebuild_from with in-flight retirement: drain retire() before device-loss rebuild — pins would be permanently stranded"
            );
            let id = store.imp_register_cell(cell, class).expect("rebuild: cell must fit its class region");
            let rows = cell.rows_in_use();
            let row_base = store.cells[id.0 as usize].as_ref().expect("cell unregistered").row_base;
            let slot_base = store.cells[id.0 as usize].as_ref().expect("cell unregistered").slot_base;

            // Bulk-write every registered GPU buffer via the generic
            // type-erased path.  Replaces the old hardcoded downcasts to
            // `SceneBuffer<[f32; 16]>` / `SceneBuffer<InstanceInfo>`.
            for (id, buffer) in store.gpu_buffers.read().expect("SceneGpuStore gpu_buffers lock poisoned").iter() {
                if let Some(col_bytes) = cell.imp_column_raw_bytes(*id) {
                    let row_bytes = buffer.element_size() * rows as usize;
                    if row_bytes > 0 && col_bytes.len() >= row_bytes {
                        buffer.write_rows_raw(&store.queue, &col_bytes[..row_bytes], row_base);
                    }
                }
            }

            // Clear warm-up marks that were just satisfied by the bulk writes.
            let state = store.cells[id.0 as usize].as_mut().expect("cell unregistered");
            for mask in state.dirty_columns.iter_mut().flatten() {
                mask.imp_clear_all();
            }

            let col0 = cell.slot_column();
            {
                let state = store.cells[id.0 as usize].as_mut().expect("cell unregistered");
                for row in 0..rows {
                    let local_slot = col0[row as usize];
                    state.slot_scratch[row as usize] = slot_base + local_slot;
                    state.slot_shadow[row as usize] = local_slot;
                }
            }
            store.slot_mirror.write_rows(
                &store.queue,
                &store.cells[id.0 as usize].as_ref().expect("cell unregistered").slot_scratch[..rows as usize],
                row_base,
            );

            ids.push(id);
        }
        (store, ids)
    }

    /// §4.1 eviction (M2b-β, closes the D2 pending-retire disposition and the
    /// region-recycle side of the two §11 carry-forwards): demote a resident
    /// cell out of its region.
    ///
    /// 1. Every retire still queued in `cell`'s pending-retire queue is
    ///    committed **CPU-side immediately** (`cell.commit_retire`: unpin the
    ///    row, bump the registry generation, pool the slot) — **zero VRAM
    ///    writes**. The design originally deferred this commit until the
    ///    region's pin serial completed, to keep a late write from landing in
    ///    a freed (possibly reallocated) region; since this commit never
    ///    touches VRAM there is nothing for a late write to corrupt, so the
    ///    audit remediation (see the M2b-β holistic-audit doc) moves the
    ///    commit earlier, to immediately at eviction. `last_serial` still
    ///    gates the region's byte-range reuse (step 2) — only the retire
    ///    *commit* moved earlier.
    /// 2. Both the row and slot regions are returned to their class's pools
    ///    via `free_pinned(last_serial)` — reusable only once `last_serial`
    ///    completes (`retire_all` drains both pool families every boundary).
    /// 3. The `CellGpuState` (gen-shadow slice, dirty words, slot
    ///    scratch/shadow) is dropped outright — re-created at the region's
    ///    next promotion via `register_cell`'s rebuild + tail scrub.
    ///    CPU-side cell data persists (host memory is authoritative); the
    ///    `cells` slot for `id` becomes `None` and stays `None` for the life
    ///    of the store — `CellId`s are NOT recycled, unlike the row/slot
    ///    regions they used to index.
    ///
    /// Panics if `id` was already unregistered (double-eviction is a caller
    /// bug, not a runtime condition to tolerate).
     fn imp_unregister_cell(&mut self, id: CellId, cell: &mut CellStorage, last_serial: u64) {
        let idx = id.0 as usize;
        let state = self.cells[idx].take().expect("cell already unregistered");
        debug_assert!(
            state.pending.back().map_or(true, |q| q.serial <= last_serial),
            "unregister_cell: last_serial must dominate every queued pending serial — the region pin IS the C6 protection for in-flight reads"
        );
        for QueuedRetire { pending, .. } in state.pending {
            cell.commit_retire(pending);
        }
        self.row_pools[state.class].imp_free_pinned(state.row_base, last_serial);
        self.slot_pools[state.class].imp_free_pinned(state.slot_base, last_serial);
        // `state` (gen-shadow, dirty masks, slot scratch/shadow) drops here.
    }

    /// §5 flow step 3, frame boundary, runs FIRST: for every cell, drain that
    /// cell's queue (FIFO, early-break on the first incomplete serial)
    /// against `tracker.completed()`; for every drained entry write the new
    /// generation to VRAM, then commit in the registry — the gen bump
    /// reaches the GPU before the slot can be re-allocated (C6). Returns the
    /// total number of slots retired across every cell.
    ///
    /// Also drains both pool families (M2b-β §4.1 eviction): every class's
    /// `row_pools`/`slot_pools` recycles any region pinned by
    /// `unregister_cell` whose serial has now completed, at exactly this
    /// frame boundary — the same watermark this cell-level drain uses.
     fn retire_all(&mut self, cells: &mut [CellSlot<'_>]) -> u32 {
        debug_assert_eq!(self.phase, Phase::Write, "retire_all must open the frame boundary");
        self.phase = Phase::Retired;
        let done = self.tracker.imp_completed();
        let mut drained = 0u32;
        for slot in cells.iter_mut() {
            let idx = slot.id.0 as usize;
            loop {
                let state = self.cells[idx].as_ref().expect("cell unregistered");
                let ready = matches!(state.pending.front(), Some(front) if front.serial <= done);
                if !ready {
                    break; // FIFO serials: everything behind is also incomplete
                }
                let QueuedRetire { pending, .. } =
                    self.cells[idx].as_mut().expect("cell unregistered").pending.pop_front().unwrap();
                // Retirement always bumps the generation, so the shadow-gated
                // write always lands in VRAM (and updates the shadow) before
                // the registry commit can recycle the slot (C6).
                self.imp_write_generation(self.cells[idx].as_ref().expect("cell unregistered"), pending.slot, pending.next_gen);
                slot.cell.commit_retire(pending);
                drained += 1;
            }
        }
        for pool in self.row_pools.iter_mut().chain(self.slot_pools.iter_mut()) {
            pool.imp_drain_completed(done);
        }
        drained
    }

    /// Frame-boundary compaction (§4): every moved row's destination is
    /// marked dirty in the transform mask (AND the instance-info mask,
    /// M3-α T4 — a moved row carries both mirrored columns to their new
    /// position) so the next sync re-uploads it. The slot mirror is NOT
    /// marked here — `sync_all`'s boundary scan detects moved slots on its
    /// own.
     fn compact_all(&mut self, cells: &mut [CellSlot<'_>]) {
        self.compact_all_gated(cells, |_| true);
    }

    /// Frame-boundary upload (§4): coalesced dirty-row write of each cell's
    /// GPU-mirrored columns into their disjoint slices of the shared SSBOs,
    /// then the slot mirror via the self-healing boundary scan — every
    /// occupied row whose shadow disagrees with the slot column is marked,
    /// staged, and uploaded, regardless of HOW the slot got there. Closes
    /// the boundary (next phase is the write window). Post-condition: mirror
    /// entries `[row_base, row_base + rows_in_use)` equal
    /// `slot_base + slot_column()[row]` exactly.
     fn sync_all(&mut self, cells: &mut [CellSlot<'_>]) -> SyncStats {
        debug_assert_eq!(self.phase, Phase::Compacted, "sync_all must follow compact_all");
        self.phase = Phase::Write;
        let mut total = SyncStats { ranges: 0, bytes: 0 };
        for slot in cells.iter_mut() {
            let rows = slot.cell.rows_in_use() as usize;
            let cell_ref = &*slot.cell; // reborrow as shared for column reads

            // Sync every dirty GPU-mirrored column. One read-lock acquire
            // per cell (not per column) -- the map itself only ever changes
            // at registration time, well outside this per-frame hot path.
            let state = self.cells[slot.id.0 as usize].as_ref().expect("cell unregistered");
            let gpu_buffers = self.gpu_buffers.read().expect("SceneGpuStore gpu_buffers lock poisoned");
            for (id, dirty_mask) in state.dirty_columns_iter() {
                if let Some(buffer) = gpu_buffers.get(&id) {
                    if let Some(col_bytes) = cell_ref.imp_column_raw_bytes(id) {
                        let row_count = rows.min(col_bytes.len() / buffer.element_size());
                        if row_count > 0 {
                            let stats = buffer.sync_region(
                                &self.queue,
                                &col_bytes[..row_count * buffer.element_size()],
                                state.row_base,
                                dirty_mask,
                            );
                            total.ranges += stats.ranges;
                            total.bytes += stats.bytes;
                        }
                    }
                }
            }

            // Self-healing boundary scan — the ONLY slot-mirror dirty
            // trigger (Task 4 re-review): compare every occupied row's
            // shadow against the authoritative slot column and mark exactly
            // the mismatches, whatever moved the slot there (write after
            // alloc, compaction swap, or an alloc re-occupying a vacated row
            // that is never written — the ghost-duplicate case no per-event
            // trigger caught). O(rows) u32 compares per cell per boundary;
            // uploads only actual mismatches.
            let col0 = slot.cell.slot_column();
            let state = self.cells[slot.id.0 as usize].as_mut().expect("cell unregistered");
            for row in 0..rows as u32 {
                let expect = col0[row as usize];
                if state.slot_shadow[row as usize] != expect {
                    // Audit A, G3: mirror `write_generation`'s release-assert
                    // (scene_store.rs, `write_generation`) so a slot value
                    // that is allocated but never written (tombstone-headroom
                    // exhaustion after extreme generation churn — `expect`
                    // beyond `slot_capacity`) fails loud here instead of
                    // silently mirroring this row onto a NEIGHBOR cell's
                    // generation region (fail-open C6). Release, not
                    // debug-only: this is a corruption guard, not a debug
                    // convenience.
                    assert!(
                        expect < state.slot_capacity,
                        "slot {expect} beyond region capacity {} — mirror must never point into a neighbor's region",
                        state.slot_capacity
                    );
                    state.dirty_slots.imp_mark(row);
                    state.slot_scratch[row as usize] = state.slot_base + expect;
                    state.slot_shadow[row as usize] = expect;
                }
            }
            let state = self.cells[slot.id.0 as usize].as_ref().expect("cell unregistered");
            let stats =
                self.slot_mirror.sync_region(&self.queue, &state.slot_scratch[..rows], state.row_base, &state.dirty_slots);
            total.ranges += stats.ranges;
            total.bytes += stats.bytes;
        }
        total
    }

     fn imp_row_region_base(&self, id: CellId) -> u32 {
        self.cells[id.0 as usize].as_ref().expect("cell unregistered").row_base
    }

    /// Returns an OWNED clone (`wgpu::Buffer` is a cheap, refcounted handle
    /// — see `BufferHandle`'s doc for the same convention) rather than a
    /// borrow: `gpu_buffers` lives behind a `RwLock` now (see the field's
    /// doc for why), so a `&wgpu::Buffer` tied to a temporary read-guard
    /// can't outlive this call.
     fn imp_transform_buffer(&self) -> wgpu::Buffer {
        let id = component_id::<[f32; 16]>();
        self.gpu_buffers
            .read()
            .expect("SceneGpuStore gpu_buffers lock poisoned")
            .get(&id)
            .expect("transform buffer not registered")
            .buffer()
            .clone()
    }

    /// `ComponentId`-keyed counterpart to [`Self::buffer_for`], for callers
    /// that only have the id (e.g. from `GpuColumnDesc::field_token.id()`)
    /// and not the concrete registered type — notably, `#[derive(SceneStore)]`
    /// `#[gpu]` fields, whose per-field wrapper type is deliberately
    /// unnameable from outside the macro's own generated code (see
    /// `pulsar_scenedb_derive`'s `FieldInfo::gpu_wrapper` doc). Reading a
    /// derive-mirrored field's buffer back — in a test, in editor tooling,
    /// or in `Self::write_row_bytes`'s own caller, [`crate::gpu::world_mirror`]
    /// — goes through this, not `buffer_for::<Wrapper>()`.
     fn imp_buffer_for_id(&self, id: ComponentId) -> Option<wgpu::Buffer> {
        self.gpu_buffers
            .read()
            .expect("SceneGpuStore gpu_buffers lock poisoned")
            .get(&id)
            .map(|b| b.buffer().clone())
    }

    /// Raw, `ComponentId`-keyed counterpart to [`Self::register_gpu_buffer`]
    /// + [`GpuBufferDispatch::write_rows_raw`], for callers that only have a
    /// `ComponentId` at hand (not the concrete `T`) — e.g. a generic helper
    /// walking `GpuColumnSet::gpu_columns()`'s per-field metadata, which
    /// carries each field's `TypeToken`/`ComponentId` but not its Rust type.
    ///
    /// Bypasses dirty tracking, `CellStorage`, and `Handle` entirely, same as
    /// `write_rows_raw` itself — an unconditional `queue.write_buffer` at
    /// `row`. This is the primitive [`crate::gpu::world_mirror`] builds on to
    /// mirror `World`-owned (`Entity`-indexed, cell-free) component fields:
    /// `row` there is `Entity::index()`, which needs no `CellId`/region
    /// concept at all.
    ///
    /// Returns `false` (a no-op, not a panic) if `id` was never registered
    /// via `register_gpu_buffer` — a caller inserting a component before its
    /// GPU buffer is wired up is expected during bring-up, not a bug.
     fn imp_write_row_bytes(&self, id: ComponentId, queue: &wgpu::Queue, data: &[u8], row: u32) -> bool {
        let written = match self.gpu_buffers.read().expect("SceneGpuStore gpu_buffers lock poisoned").get(&id) {
            Some(buf) => {
                buf.write_rows_raw(queue, data, row);
                true
            }
            None => false,
        };
        if written {
            self.note_content_write_for_id(id);
        }
        written
    }

    /// Bumps the registry's content generation for the buffer `id` lives in.
    fn note_content_write_for_id(&self, id: ComponentId) {
        if let Some(key) = self.imp_buffer_key_for(id) {
            self.registry.imp_note_content_write(key);
        }
    }

    /// Growable counterpart to [`Self::write_row_bytes`], for `id`s
    /// registered via [`Self::register_growable_gpu_buffer`] — grows the
    /// buffer first if `row` doesn't fit the current capacity.
    ///
    /// Returns `None` if `id` was never registered as growable (mirrors
    /// `write_row_bytes`'s "unregistered = no-op" contract exactly — the
    /// caller can't tell "not registered" from "registered fixed instead"
    /// from this alone, which is fine: [`crate::gpu::world_mirror`]'s
    /// dispatch tries `write_row_bytes` first and only falls back to this
    /// method when that returns `false`, so by the time this is called,
    /// "not found here" really does mean "not registered at all").
    ///
    /// Returns `Some(Err(CapacityError))` only if the buffer was registered
    /// with a `max_capacity` ceiling (via `register_growable_gpu_buffer`)
    /// and `row` exceeds it — registrations made with `max_capacity: None`
    /// (the recommendation for World-mirrored columns) can never reach this
    /// case, since unbounded growth cannot fail.
     fn imp_write_row_bytes_growing(
        &self,
        id: ComponentId,
        queue: &wgpu::Queue,
        data: &[u8],
        row: u32,
    ) -> Option<Result<(), CapacityError>> {
        let result = self
            .growable_gpu_buffers
            .read()
            .expect("SceneGpuStore growable_gpu_buffers lock poisoned")
            .get(&id)
            .map(|buf| buf.write_row_growing(queue, row, data));
        if matches!(result, Some(Ok(()))) {
            self.note_content_write_for_id(id);
        }
        result
    }

    /// Lock-safe access to a growable column's current buffer, by
    /// `ComponentId` — the growable-buffer counterpart to
    /// [`Self::buffer_for_id`]. See [`GrowableGpuBufferDispatch::with_buffer`]
    /// for why this is callback-shaped rather than returning `&wgpu::Buffer`
    /// directly. Silently does nothing if `id` isn't registered as growable.
     fn imp_with_growable_buffer_for_id(&self, id: ComponentId, f: &mut dyn FnMut(&wgpu::Buffer)) {
        if let Some(buf) = self.growable_gpu_buffers.read().expect("SceneGpuStore growable_gpu_buffers lock poisoned").get(&id) {
            buf.with_buffer(f);
        }
    }

    /// `epoch()` of a growable column's buffer, by `ComponentId` — bump
    /// count since registration; compare against a previously-observed value
    /// to know whether a bind group built against this column needs
    /// rebuilding. `None` if `id` isn't registered as growable.
     fn imp_growable_epoch_for_id(&self, id: ComponentId) -> Option<u64> {
        self.growable_gpu_buffers
            .read()
            .expect("SceneGpuStore growable_gpu_buffers lock poisoned")
            .get(&id)
            .map(|buf| buf.epoch())
    }

    /// Current capacity of a growable column's buffer, by `ComponentId`.
    /// `None` if `id` isn't registered as growable.
     fn imp_growable_capacity_for_id(&self, id: ComponentId) -> Option<u32> {
        self.growable_gpu_buffers
            .read()
            .expect("SceneGpuStore growable_gpu_buffers lock poisoned")
            .get(&id)
            .map(|buf| buf.capacity())
    }

    /// Marks `row` dirty with `data`'s bytes, for a column registered via
    /// [`Self::register_dirty_tracked_gpu_buffer`] — no GPU work happens
    /// here at all; [`Self::flush_gpu_mirror`] does the actual upload.
    /// Returns `false` if `id` isn't registered dirty-tracked (mirrors
    /// [`Self::write_row_bytes`]'s "unregistered = no-op" contract).
     fn imp_mark_gpu_row_dirty(&self, id: ComponentId, row: u32, data: &[u8]) -> bool {
        match self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").get(&id) {
            Some(buf) => {
                buf.mark_dirty_bytes(row, data);
                true
            }
            None => false,
        }
    }

     fn imp_write_gpu_row(&self, id: ComponentId, row: u32, data: &[u8]) -> bool {
        match self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").get(&id) {
            Some(buf) => {
                buf.write_bytes(row, data);
                true
            }
            None => false,
        }
    }

     fn imp_release_gpu_row(&self, id: ComponentId, row: u32) {
        if let Some(buf) = self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").get(&id) {
            buf.release_row(row);
        }
    }

    /// Reads `row`'s current CPU-side shadow value for a column registered
    /// via [`Self::register_dirty_tracked_gpu_buffer`] — `None` if `id`
    /// isn't registered dirty-tracked, or if `row` has never been written.
    /// No GPU access (see [`DirtyTrackedSceneBuffer::get`]'s doc).
    ///
    /// Exists for [`crate::gpu::var_len_pool`]'s benefit: the derive-
    /// generated dispatch for a `Vec<T>`-typed `#[gpu]` field reads the
    /// entity's PREVIOUS [`crate::gpu::VarLenHandle`] this way before
    /// writing a new one, so the old pool allocation can be freed rather
    /// than orphaned.
     fn imp_read_dirty_tracked_row_bytes(&self, id: ComponentId, row: u32) -> Option<Vec<u8>> {
        self.dirty_tracked_gpu_buffers
            .read()
            .expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned")
            .get(&id)?
            .read_row_bytes(row)
    }

    /// The ONE consumer configuration call (#61 §4): installs byte budgets
    /// and any texture materialization bindings in a single stroke.
    /// Consumers map their own engine settings into these two numbers;
    /// SceneDB learns nothing about where they came from. Idempotent;
    /// reconfiguration replaces budgets and never touches live entries.
     fn imp_configure_tiers(&self, cfg: super::tier::TierConfig, materializations: &[super::tier::MaterializationSpec]) -> Result<(), super::tier::TierError> {
        self.tier_engine.configure(cfg, 256);
        for spec in materializations {
            self.tier_engine.bind_texture(&self.device, spec, None)?;
        }
        Ok(())
    }

    /// Demand residency (`touch(id | row, range | whole, target_tier)`).
    /// Queues intents only — movement happens at the next flush. Touching
    /// a target at or below the current tier is a satisfied no-op (demand
    /// UP only; use [`Self::release_tier`] to go down). Stamps `last_use`
    /// either way — that part is demand, not movement.
     fn imp_touch_tier(
        &self,
        sel: super::tier::TierSelector,
        span: super::tier::TierSpan,
        target: super::tier::Tier,
    ) -> Result<(), super::tier::TierError> {
        if self.tier_engine.configured().is_none() {
            return Err(super::tier::TierError::NotConfigured);
        }
        let through_rank = match span {
            super::tier::TierSpan::Whole => u32::MAX,
            super::tier::TierSpan::ThroughRank(r) => r,
        };
        match sel {
            super::tier::TierSelector::Interned { pool, id } => {
                // STATIC class: pinned at its write-time residency while
                // referenced; touch = a demand stamp, never a move.
                let hooks = self.tier_interned.read().expect("SceneGpuStore tier_interned lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                if hooks.static_snapshot(id).is_some() {
                    hooks.stamp_static(id);
                    Ok(())
                } else {
                    Err(super::tier::TierError::UnknownResource)
                }
            }
            super::tier::TierSelector::PoolSlot { pool, handle } => {
                let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                let st = hooks.slot_state(handle.offset as u64).ok_or(super::tier::TierError::UnknownResource)?;
                if st.count != handle.count {
                    return Err(super::tier::TierError::StaleHandle);
                }
                hooks.stamp_slot(handle.offset as u64);
                // ABSOLUTE demand: the executor clamps to max(live, target)
                // so a touch never demotes, and last-wins folding makes
                // racing verb pairs converge on the freshest demand.
                let effective = target.max(st.tier);
                let seq = self.tier_engine.tick();
                self.tier_engine.queue_transition(super::tier::PendingTransition {
                    target: sel,
                    kind: super::tier::TransitionKind::SetTo { tier: effective, through_rank },
                    seq,
                });
                Ok(())
            }
            super::tier::TierSelector::Row { column, row } => {
                if self.row_stride_for(column).is_none() {
                    return Err(super::tier::TierError::UnknownResource);
                }
                let table = self.tier_engine.row_table(column);
                let mut t = table.lock().expect("row tier table poisoned");
                t.grow_to(row as usize);
                let current = Tier::imp_from_u8(t.tier[row as usize]).unwrap_or(Tier::Ram);
                t.last_use[row as usize] = self.tier_engine.imp_stamp();
                t.present[row as usize] = true;
                // ABSOLUTE demand (see the pool twin of this block): executor
                // clamps to max(live, target); last-wins folding converges.
                let effective = target.max(current);
                drop(t);
                let seq = self.tier_engine.tick();
                self.tier_engine.queue_transition(super::tier::PendingTransition {
                    target: sel,
                    kind: super::tier::TransitionKind::SetTo { tier: effective, through_rank },
                    seq,
                });
                Ok(())
            }
        }
    }

    /// Withdraw demand one or more rungs down the ladder
    /// (`release_tier(...)`): `Vram` residents demote (reverse-rank order),
    /// `Ram` residents spill to disk, `Disk` stays put. STATIC entries are
    /// pinned while referenced ([`TierError::Pinned`](super::tier::TierError));
    /// they demote only by dropping to zero references (#632 semantics).
     fn imp_release_tier(
        &self,
        sel: super::tier::TierSelector,
        span: super::tier::TierSpan,
    ) -> Result<(), super::tier::TierError> {
        if self.tier_engine.configured().is_none() {
            return Err(super::tier::TierError::NotConfigured);
        }
        // One rung below the committed tier, read under the slot's shard
        // lock so a flush executing its earlier intents cannot interleave.
        // Where that is nothing (already at the bottom, or nothing resident
        // above the rank) while a touch is still queued, the release
        // withdraws that touch instead: otherwise the queued promotion would
        // run after it and leave the slot resident with no demand.
        let release_kind = |committed: Tier, pending: Option<Tier>| -> Option<super::tier::TransitionKind> {
            let relative = match (committed, span) {
                // Rank-scoped partial demotes stay relative (they do not
                // commute under folding; see fold_kinds).
                (Tier::Vram, TierSpan::ThroughRank(r)) => Some(
                    super::tier::TransitionKind::Demote(super::tier::DemoteExtent::AboveRank(r)),
                ),
                // Nothing resident above that rank.
                (_, TierSpan::ThroughRank(_)) => None,
                (_, _) => committed
                    .imp_lower()
                    .map(|lower| super::tier::TransitionKind::SetTo { tier: lower, through_rank: u32::MAX }),
            };
            relative.or(match (pending, span) {
                // Runs after the queued promotion (mixed kinds keep FIFO).
                (Some(Tier::Vram), TierSpan::ThroughRank(r)) => Some(
                    super::tier::TransitionKind::Demote(super::tier::DemoteExtent::AboveRank(r)),
                ),
                (Some(target), TierSpan::Whole) if target > committed => Some(
                    super::tier::TransitionKind::SetTo { tier: committed, through_rank: u32::MAX },
                ),
                _ => None,
            })
        };
        match sel {
            super::tier::TierSelector::Interned { .. } => Err(super::tier::TierError::Pinned),
            super::tier::TierSelector::PoolSlot { pool, handle } => {
                let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                let mut result = Ok(());
                self.tier_engine.queue_after_pending(sel, |pending| {
                    let Some(st) = hooks.slot_state(handle.offset as u64) else {
                        result = Err(super::tier::TierError::UnknownResource);
                        return None;
                    };
                    if st.count != handle.count {
                        result = Err(super::tier::TierError::StaleHandle);
                        return None;
                    }
                    let kind = release_kind(st.tier, pending)?;
                    Some(super::tier::PendingTransition { target: sel, kind, seq: self.tier_engine.tick() })
                });
                result
            }
            super::tier::TierSelector::Row { column, row } => {
                if self.row_stride_for(column).is_none() {
                    return Err(super::tier::TierError::UnknownResource);
                }
                let table = self.tier_engine.row_table(column);
                let mut result = Ok(());
                self.tier_engine.queue_after_pending(sel, |pending| {
                    let t = table.lock().expect("row tier table poisoned");
                    if row as usize >= t.present.len() || !t.present[row as usize] {
                        result = Err(super::tier::TierError::UnknownResource);
                        return None;
                    }
                    let current = Tier::imp_from_u8(t.tier[row as usize]).unwrap_or(Tier::Ram);
                    drop(t);
                    let kind = release_kind(current, pending)?;
                    Some(super::tier::PendingTransition { target: sel, kind, seq: self.tier_engine.tick() })
                });
                result
            }
        }
    }

    /// The tier-transparent read-side probe: `Resident { generation }` when
    /// bytes are CPU-readable now, `Pending(fetch)` when they sit on disk
    /// (the un-spill is queued; complete the fetch after the next flush).
    /// Generation guards every later read — see [`Self::tier_read`].
     fn imp_tier_peek(
        &self,
        sel: super::tier::TierSelector,
    ) -> Result<super::tier::TierPeek, super::tier::TierError> {
        if self.tier_engine.configured().is_none() {
            return Err(super::tier::TierError::NotConfigured);
        }
        match sel {
            super::tier::TierSelector::Interned { pool, id } => {
                let hooks = self.tier_interned.read().expect("SceneGpuStore tier_interned lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                match hooks.static_snapshot(id) {
                    // Statics are metadata-resident at their frozen tier; generation is
                    // structurally constant (never moves ⇒ never re-signed).
                    Some(_) => Ok(super::tier::TierPeek::Resident { generation: 0 }),
                    None => Err(super::tier::TierError::UnknownResource),
                }
            }
            super::tier::TierSelector::PoolSlot { pool, handle } => {
                let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                let st = hooks.slot_state(handle.offset as u64).ok_or(super::tier::TierError::UnknownResource)?;
                if st.count != handle.count {
                    return Err(super::tier::TierError::StaleHandle);
                }
                match st.tier {
                    Tier::Vram | Tier::Ram => Ok(super::tier::TierPeek::Resident { generation: st.generation }),
                    Tier::Disk => {
                        let fetch = self.tier_engine.open_fetch(sel);
                        self.tier_engine.queue_transition(super::tier::PendingTransition {
                            target: sel,
                            kind: super::tier::TransitionKind::Unspill,                                                seq: self.tier_engine.tick(),
                        });
                        Ok(super::tier::TierPeek::Pending(fetch))
                    }
                }
            }
            super::tier::TierSelector::Row { column, row } => {
                if self.row_stride_for(column).is_none() {
                    return Err(super::tier::TierError::UnknownResource);
                }
                let table = self.tier_engine.row_table(column);
                let t = table.lock().expect("row tier table poisoned");
                if row as usize >= t.present.len() || !t.present[row as usize] {
                    return Err(super::tier::TierError::UnknownResource);
                }
                match Tier::imp_from_u8(t.tier[row as usize]).unwrap_or(Tier::Ram) {
                    Tier::Vram | Tier::Ram => Ok(super::tier::TierPeek::Resident { generation: t.generation[row as usize] }),
                    Tier::Disk => {
                        drop(t);
                        let fetch = self.tier_engine.open_fetch(sel);
                        self.tier_engine.queue_transition(super::tier::PendingTransition {
                            target: sel,
                            kind: super::tier::TransitionKind::Unspill,                                                seq: self.tier_engine.tick(),
                        });
                        Ok(super::tier::TierPeek::Pending(fetch))
                    }
                }
            }
        }
    }

    /// Copies the payload's CURRENT bytes into `out` (caller-provided
    /// window — the crate's established no-alloc read seam shape), guarded
    /// by the generation the caller validated via [`Self::tier_peek`]. A
    /// demotion since then errors loudly
    /// ([`StaleGeneration`](super::tier::TierError)) rather than aliasing
    /// moved bytes. Disk-resident resources read from their spilled export
    /// (the demotion-time snapshot); RAM/VRAM residents read live staging /
    /// the mirror shadow.
     fn imp_tier_read(
        &self,
        sel: super::tier::TierSelector,
        expected_generation: u64,
        out: &mut [u8],
    ) -> Result<(), super::tier::TierError> {
        if self.tier_engine.configured().is_none() {
            return Err(super::tier::TierError::NotConfigured);
        }
        match sel {
            super::tier::TierSelector::Interned { pool, id } => {
                // Statics' bytes are VRAM-only (no staging data plane); CPU
                // reads ride the pre-existing row-indexed mirrors instead.
                // Peek validates presence; reads are deliberately refused.
                let hooks = self.tier_interned.read().expect("SceneGpuStore tier_interned lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                match hooks.static_snapshot(id) {
                    Some(_) => Err(super::tier::TierError::ReadUnsupported),
                    None => Err(super::tier::TierError::UnknownResource),
                }
            }
            super::tier::TierSelector::PoolSlot { pool, handle } => {
                let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned().ok_or(super::tier::TierError::UnknownResource)?;
                let st = hooks.slot_state(handle.offset as u64).ok_or(super::tier::TierError::UnknownResource)?;
                if st.count != handle.count {
                    return Err(super::tier::TierError::StaleHandle);
                }
                if st.generation != expected_generation {
                    return Err(super::tier::TierError::StaleGeneration { expected: expected_generation, current: st.generation });
                }
                if out.len() as u64 != st.staged_len {
                    return Err(super::tier::TierError::LengthMismatch { expected: st.staged_len, provided: out.len() as u64 });
                }
                if hooks.copy_staged_window(handle.offset as u64, 0, out) {
                    Ok(())
                } else {
                    Err(super::tier::TierError::NotYetReady)
                }
            }
            super::tier::TierSelector::Row { column, row } => {
                let Some(stride) = self.row_stride_for(column) else {
                    return Err(super::tier::TierError::UnknownResource);
                };
                let table = self.tier_engine.row_table(column);
                let t = table.lock().expect("row tier table poisoned");
                if row as usize >= t.present.len() || !t.present[row as usize] {
                    return Err(super::tier::TierError::UnknownResource);
                }
                let gen = t.generation[row as usize];
                let spilled = t.spilled[row as usize];
                let disk_slot = t.disk_slot[row as usize];
                drop(t);
                if gen != expected_generation {
                    return Err(super::tier::TierError::StaleGeneration { expected: expected_generation, current: gen });
                }
                if out.len() != stride as usize {
                    return Err(super::tier::TierError::LengthMismatch { expected: stride, provided: out.len() as u64 });
                }
                if spilled {
                    if self.tier_engine.imp_copy_disk_window(disk_slot, 0, out) {
                        Ok(())
                    } else {
                        Err(super::tier::TierError::NotYetReady)
                    }
                } else {
                    // RAM home for rows is the dirty-tracked shadow itself.
                    let Some(bytes) = self.imp_read_dirty_tracked_row_bytes(column, row) else {
                        return Err(super::tier::TierError::NotYetReady);
                    };
                    if bytes.len() != out.len() {
                        return Err(super::tier::TierError::LengthMismatch { expected: bytes.len() as u64, provided: out.len() as u64 });
                    }
                    out.copy_from_slice(&bytes);
                    Ok(())
                }
            }
        }
    }

    /// Completes a [`Pending`](super::tier::TierPeek::Pending) fetch after
    /// its flush executed the un-spill: copies the restored bytes into
    /// `out` and returns the resource's fresh generation. Completion is
    /// EXACTLY-ONCE — the ready slot is consumed by construction, so a
    /// second call lands on [`AlreadyCompleted`](super::tier::TierError)
    /// forever (#61 test 8).
     fn imp_complete_tier_fetch(
        &self,
        fetch: &super::tier::TierFetch,
        out: &mut [u8],
    ) -> Result<u64, super::tier::TierError> {
        let sel = self.tier_engine.claim_fetch(fetch)?;
        let generation = match sel {
            super::tier::TierSelector::Interned { .. } => 0,
            super::tier::TierSelector::PoolSlot { pool, handle } => {
                self.tier_pools
                    .read()
                    .expect("SceneGpuStore tier_pools lock poisoned")
                    .get(&pool)
                    .and_then(|h| h.slot_state(handle.offset as u64))
                    .map(|st| st.generation)
                    .ok_or(super::tier::TierError::UnknownResource)?
            }
            super::tier::TierSelector::Row { column, row } => {
                let table = self.tier_engine.row_table(column);
                let t = table.lock().expect("row tier table poisoned");
                if row as usize >= t.generation.len() {
                    return Err(super::tier::TierError::UnknownResource);
                }
                t.generation[row as usize]
            }
        };
        self.imp_tier_read(sel, generation, out)?;
        Ok(generation)
    }

    /// Executes every queued transition — promotions (per-rank budget
    /// admission, ascending rank order, buffer→texture materialization for
    /// bound pools), demotions (reverse rank order, ranges returned to the
    /// freelist), spills/un-spills, liveness-guard cancellations — then
    /// reconciles RAM-budget pressure by spilling least-recently-used
    /// staging. Called automatically at the END of
    /// [`Self::flush_gpu_mirror`] (after dirty-column uploads, per the
    /// documented ordering promise); callable directly for consumers that
    /// want the stats without a full mirror flush.
     fn imp_flush_tier_transitions(&self, queue: &wgpu::Queue) -> super::tier::TierStats {
        let mut stats = super::tier::TierStats::default();
        if self.tier_engine.configured().is_none() {
            return stats;
        }
        // Per-shard drain-and-execute under the shard lock: preserves
        // per-id FIFO across overlapping flushes (see
        // TierEngine::for_each_shard_batch). Fold per target within each
        // batch; stats accumulate across shards.
        self.tier_engine.for_each_shard_batch(|batch| {
            let mut order: Vec<super::tier::TierSelector> = Vec::new();
            let mut grouped: HashMap<super::tier::TierSelector, Vec<(super::tier::TransitionKind, u64)>> = HashMap::new();
            for t in batch {
                let kinds = grouped.entry(t.target).or_insert_with(|| {
                    order.push(t.target);
                    Vec::new()
                });
                kinds.push((t.kind, t.seq));
            }
            for target in order {
                let pairs = grouped.remove(&target).unwrap_or_default();
                let kinds: Vec<super::tier::TransitionKind> = pairs.iter().map(|(k, _)| *k).collect();
                let last_seq = pairs.last().map(|(_, s)| *s).unwrap_or(0);
                for kind in super::tier::fold_kinds(&kinds) {
                    match target {
                        super::tier::TierSelector::Interned { .. } => {
                            stats.cancelled += 1;
                        }
                        super::tier::TierSelector::PoolSlot { pool, handle } => {
                            let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned();
                            let Some(hooks) = hooks else { stats.cancelled += 1; continue };
                            let Some(st) = hooks.slot_state(handle.offset as u64) else { stats.cancelled += 1; continue };
                            if st.count != handle.count {
                                stats.cancelled += 1;
                                continue;
                            }
                            if !hooks.claim_seq(handle.offset as u64, last_seq) {
                                stats.cancelled += 1;
                                continue;
                            }
                            self.execute_pool_transition(hooks.as_ref(), pool, &target, kind, handle.offset as u64, st, queue, &mut stats);
                        }
                        super::tier::TierSelector::Row { column, row } => {
                            let Some(stride) = self.row_stride_for(column) else { stats.cancelled += 1; continue };
                            self.execute_row_transition_claimed(column, row, &target, kind, last_seq, stride, queue, &mut stats);
                        }
                    }
                }
            }
        });        self.reconcile_ram_pressure(&mut stats);
        stats
    }

    /// Bytes the tier engine currently accounts as placed in VRAM — the
    /// live side of `TierConfig::vram_budget_bytes`, for budget assertions
    /// in audits/benchmarks.
     fn imp_tier_vram_used(&self) -> u64 {
        self.tier_engine.vram_used()
    }

    /// The SceneDB-owned texture bound as `source_pool`'s materialization
    /// target, if one was configured. Ownership stays here (C0/§10-G4);
    /// consumers build VIEWS, never manage lifetime.
     fn imp_tier_texture(&self, source_pool: &BufferKey) -> Option<wgpu::Texture> {
        self.tier_engine.texture_binding(source_pool).map(|b| b.texture.clone())
    }

    /// Exact residency state of every entry the engine tracks, sorted
    /// deterministically for exact-state assertions.
     fn imp_tier_audit(&self) -> Vec<super::tier::TierAuditRecord> {
        let mut out: Vec<super::tier::TierAuditRecord> = Vec::new();
        for (&key, hooks) in self.tier_interned.read().expect("SceneGpuStore tier_interned lock poisoned").iter() {
            out.extend(hooks.audit_records(key));
        }
        for (&key, hooks) in self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").iter() {
            out.extend(hooks.audit_records(key));
        }
        for (column, table) in self.tier_engine.row_tables() {
            let t = table.lock().expect("row tier table poisoned");
            for row in 0..t.present.len() {
                if !t.present[row] {
                    continue;
                }
                let vram: u64 = t.seg_ranges[row].iter().map(|(_, rng)| rng.len).sum();
                out.push(super::tier::TierAuditRecord {
                    key: super::tier::TierAuditKey::Row(column, row as u32),
                    tier: Tier::imp_from_u8(t.tier[row]).unwrap_or(Tier::Ram),
                    generation: t.generation[row],
                    last_use: t.last_use[row],
                    pinned: false,
                    vram_bytes: vram,
                    staging_bytes: 0,
                });
            }
        }
        out.sort_by(|a, b| audit_key_order(a.key, b.key));
        out
    }

    fn row_stride_for(&self, id: ComponentId) -> Option<u64> {
        let key = self.column_keys.read().expect("SceneGpuStore column_keys lock poisoned").get(&id).cloned()?;
        let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
        let owner = owners.get(&key)?;
        Some(owner.element_size as u64)
    }

    /// Column ELEMENT TYPE for flight-plan layout lookup (same metadata).
    fn row_payload_type_for(&self, id: ComponentId) -> Option<std::any::TypeId> {
        let key = self.column_keys.read().expect("SceneGpuStore column_keys lock poisoned").get(&id).cloned()?;
        let owners = self.owners.read().expect("SceneGpuStore owners lock poisoned");
        let owner = owners.get(&key)?;
        Some(owner.element_type_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_pool_transition(
        &self,
        hooks: &dyn super::tier::TieredPoolHooks,
        pool_key: BufferKey,
        target: &super::tier::TierSelector,
        kind: super::tier::TransitionKind,
        offset: u64,
        st: super::tier::SlotState,
        queue: &wgpu::Queue,
        stats: &mut super::tier::TierStats,
    ) {
        match kind {
            super::tier::TransitionKind::SetTo { tier: target_tier, through_rank } => {
                // Stepwise absolute move: every intermediate rung uses the
                // exact bookkeeping its single-intent arm produces.
                let mut st = hooks.slot_state(offset).unwrap_or(st);
                while st.tier < target_tier {
                    if st.spilled {
                        hooks.unspill_staging(offset);
                        stats.unspilled += 1;
                    }
                    let before = st.tier;
                    let fresh = hooks.slot_state(offset).unwrap_or(st);
                    self.flight_pool_promote(hooks, pool_key, offset, fresh, through_rank, queue, stats);
                    st = hooks.slot_state(offset).unwrap_or(fresh);
                    if st.tier <= before {
                        break; // declined/cancelled — stop climbing
                    }
                }
                while st.tier > target_tier {
                    if st.tier == Tier::Vram {
                        match hooks.withdraw_top_unit(offset) {
                            Some((_, range)) => {
                                self.tier_engine.release_vram(range.len);
                                stats.demoted += 1;
                                st = hooks.slot_state(offset).unwrap_or(st);
                                continue;
                            }
                            None => break,
                        }
                    }
                    if st.tier == Tier::Ram && target_tier == Tier::Disk {
                        hooks.spill_staging(offset);
                        stats.spilled += 1;
                    }
                    break;
                }
            }
            super::tier::TransitionKind::Promote { through_rank } => {
                self.flight_pool_promote(hooks, pool_key, offset, st, through_rank, queue, stats);
            }
            super::tier::TransitionKind::Demote(extent) => {
                // Reverse-rank eviction: pop the highest resident unit until
                // the extent is satisfied. `resident_ranks` gives the
                // read-only view that decides when to stop.
                loop {
                    let ranks = hooks.resident_ranks(offset);
                    let Some(&(top_rank, _)) = ranks.last() else { break };
                    match extent {
                        super::tier::DemoteExtent::AboveRank(r) if top_rank <= r => break,
                        _ => {}
                    }
                    let Some((_, range)) = hooks.withdraw_top_unit(offset) else { break };
                    self.tier_engine.release_vram(range.len);
                    stats.demoted += 1;
                }
            }
            super::tier::TransitionKind::Spill => {
                // Stale-kind normalization: intents within one id execute in
                // FIFO order, so a release captured when the resource READ
                // AS Ram may run AFTER its own sibling promotion committed.
                // A spill arriving at a Vram-resident slot therefore means
                // "withdraw demand" — demote everything instead of moving
                // the backing of something that still owns VRAM ranges
                // (spilling under residency would strand those ranges).
                if hooks.slot_state(offset).is_some_and(|st| st.tier == Tier::Vram) {
                    while let Some((_, range)) = hooks.withdraw_top_unit(offset) {
                        self.tier_engine.release_vram(range.len);
                        stats.demoted += 1;
                    }
                } else {
                    hooks.spill_staging(offset);
                    stats.spilled += 1;
                }
            }
            super::tier::TransitionKind::Unspill => {
                hooks.unspill_staging(offset);
                stats.unspilled += 1;
                self.tier_engine.mark_fetches_ready(target);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_row_transition_claimed(
        &self,
        column: ComponentId,
        row: u32,
        target: &super::tier::TierSelector,
        kind: super::tier::TransitionKind,
        seq: u64,
        stride: u64,
        queue: &wgpu::Queue,
        stats: &mut super::tier::TierStats,
    ) {
        assert!(
            stride & 3 == 0,
            "tiered fixed-size columns require a 4-byte-aligned row stride \
             (wgpu write alignment); column {column:?} has stride {stride}"
        );
        let table_arc = self.tier_engine.row_table(column);
        // Liveness + freshness guard BEFORE anything commits: the row must
        // still be present, and this intent must be newer than anything
        // already executed for it. Sub-steps below bypass this wrapper
        // (calling `row_transition_inner` directly) — a SetTo's own steps
        // share its seq and must not re-claim against themselves.
        {
            let mut t = table_arc.lock().expect("row tier table poisoned");
            t.grow_to(row as usize);
            let idx = row as usize;
            if !t.present[idx] {
                stats.cancelled += 1;
                return;
            }
            if seq <= t.last_seq[idx] {
                stats.cancelled += 1;
                return;
            }
            t.last_seq[idx] = seq;
        }
        self.row_transition_inner(column, row, target, kind, stride, queue, stats);
    }

    #[allow(clippy::too_many_arguments)]
    fn row_transition_inner(
        &self,
        column: ComponentId,
        row: u32,
        target: &super::tier::TierSelector,
        kind: super::tier::TransitionKind,
        stride: u64,
        queue: &wgpu::Queue,
        stats: &mut super::tier::TierStats,
    ) {
        let table_arc = self.tier_engine.row_table(column);
        match kind {
            super::tier::TransitionKind::SetTo { tier: target_tier, .. } => {
                // Stepwise absolute move for rows (shadow-backed RAM home).
                loop {
                    let live = Tier::imp_from_u8({
                        let t = table_arc.lock().expect("row tier table poisoned");
                        t.tier[row as usize]
                    })
                    .unwrap_or(Tier::Ram);
                    match live.cmp(&target_tier) {
                        std::cmp::Ordering::Equal => break,
                        std::cmp::Ordering::Less => {
                            if live == Tier::Disk {
                                self.row_transition_inner(column, row, target, super::tier::TransitionKind::Unspill, stride, queue, stats);
                            }
                            self.row_transition_inner(column, row, target, super::tier::TransitionKind::Promote { through_rank: u32::MAX }, stride, queue, stats);
                            let now = Tier::imp_from_u8({
                                let t = table_arc.lock().expect("row tier table poisoned");
                                t.tier[row as usize]
                            })
                            .unwrap_or(Tier::Ram);
                            if now <= live {
                                break; // declined/cancelled — stop climbing
                            }
                        }
                        std::cmp::Ordering::Greater => {
                            self.row_transition_inner(column, row, target, super::tier::TransitionKind::Demote(super::tier::DemoteExtent::All), stride, queue, stats);
                            let now = Tier::imp_from_u8({
                                let t = table_arc.lock().expect("row tier table poisoned");
                                t.tier[row as usize]
                            })
                            .unwrap_or(Tier::Ram);
                            if now > target_tier {
                                self.row_transition_inner(column, row, target, super::tier::TransitionKind::Spill, stride, queue, stats);
                            }
                            break;
                        }
                    }
                }
            }
            super::tier::TransitionKind::Promote { through_rank } => {
                // Rows' RAM home IS the shadow — source directly from it.
                let Some(shadow) = self.imp_read_dirty_tracked_row_bytes(column, row) else {
                    stats.cancelled += 1;
                    return;
                };
                if shadow.len() != stride as usize {
                    stats.cancelled += 1;
                    return;
                }
                let payload_type = self.row_payload_type_for(column);
                let plan = payload_type.map_or_else(
                    // No owner metadata (unregistered column reaching here is
                    // impossible — liveness checked) — the () type id yields
                    // the atomic default plan, which is correct for rows.
                    || super::tier::flight_plan(TypeId::of::<()>(), shadow.len() as u64),
                    |ty| super::tier::flight_plan(ty, shadow.len() as u64),
                );
                let target_units = if through_rank == u32::MAX {
                    plan.len()
                } else {
                    plan.iter().take_while(|u| u.rank <= through_rank).count()
                };
                let mut t = table_arc.lock().expect("row tier table poisoned");
                let idx = row as usize;
                let existing = t.seg_ranges[idx].len().min(target_units);
                for unit in plan.iter().skip(existing).take(target_units - existing) {
                    if self.tier_engine.try_reserve_vram(unit.bytes).is_err() {
                        if !self.evacuate_lru_vram_excluding(unit.bytes, std::slice::from_ref(target), stats) {
                            stats.declined_budget += 1;
                            break;
                        }
                        if self.tier_engine.try_reserve_vram(unit.bytes).is_err() {
                            stats.declined_budget += 1;
                            break;
                        }
                    }
                    let mut committed: Vec<(u32, super::tier::ByteRange)> = Vec::new();
                    self.imp_with_dirty_tracked_buffer_for_id(column, &mut |buf| {
                        for &(off, len) in &unit.slices {
                            queue.write_buffer(buf, row as u64 * stride + off, &shadow[off as usize..(off + len) as usize]);
                        }
                        let range = super::tier::ByteRange {
                            offset: row as u64 * stride,
                            len: unit.slices.iter().map(|&(_, l)| l).sum::<u64>(),
                        };
                        committed.push((unit.rank, range));
                    });
                    for (rank, range) in committed {
                        t.seg_ranges[idx].push((rank, range));
                        stats.promoted += 1;
                    }
                }
                t.seg_ranges[idx].sort_by_key(|(rank, _)| *rank);
                if !t.seg_ranges[idx].is_empty() {
                    t.tier[idx] = Tier::Vram.as_u8();
                    t.resident_through[idx] = *t.seg_ranges[idx].last().map(|(r, _)| r).unwrap_or(&0);
                }
            }
            super::tier::TransitionKind::Demote(extent) => {
                let mut t = table_arc.lock().expect("row tier table poisoned");
                let idx = row as usize;
                // A plain loop, not `while let`: extents may terminate without popping.
                #[allow(clippy::while_let_loop)]
                loop {
                    let Some(top_i) = t.seg_ranges[idx].iter().enumerate().max_by_key(|(_, (r, _))| *r).map(|(i, _)| i) else { break };
                    let (rank, range) = t.seg_ranges[idx][top_i];
                    match extent {
                        super::tier::DemoteExtent::AboveRank(r) if rank <= r => break,
                        _ => {}
                    }
                    t.seg_ranges[idx].remove(top_i);
                    self.tier_engine.release_vram(range.len);
                    t.generation[idx] += 1;
                    stats.demoted += 1;
                }
                if t.seg_ranges[idx].is_empty() {
                    t.tier[idx] = Tier::Ram.as_u8();
                    t.resident_through[idx] = 0;
                } else {
                    t.resident_through[idx] = *t.seg_ranges[idx].last().map(|(r, _)| r).unwrap_or(&0);
                }
            }
            super::tier::TransitionKind::Spill => {
                // Stale-kind normalization (see the pool twin of this arm):
                // a release captured pre-promotion but executing post-
                // promotion withdraws the VRAM residency instead of
                // spilling under it.
                let resident = {
                    let t = table_arc.lock().expect("row tier table poisoned");
                    !t.seg_ranges[row as usize].is_empty()
                };
                if resident {
                    let mut t = table_arc.lock().expect("row tier table poisoned");
                    let idx = row as usize;
                    for (_, range) in std::mem::take(&mut t.seg_ranges[idx]) {
                        self.tier_engine.release_vram(range.len);
                        t.generation[idx] += 1;
                        stats.demoted += 1;
                    }
                    t.tier[idx] = Tier::Ram.as_u8();
                    t.resident_through[idx] = 0;
                } else {
                    // Export the shadow's CURRENT bytes as the demotion-time
                    // snapshot (module doc: mutations after spill diverge;
                    // reads of a spilled row serve the snapshot).
                    let Some(bytes) = self.imp_read_dirty_tracked_row_bytes(column, row) else {
                        stats.cancelled += 1;
                        return;
                    };
                    let (slot, _) = self.tier_engine.export_row_snapshot(bytes);
                    let mut t = table_arc.lock().expect("row tier table poisoned");
                    let idx = row as usize;
                    t.spilled[idx] = true;
                    t.disk_slot[idx] = slot;
                    t.tier[idx] = Tier::Disk.as_u8();
                    t.generation[idx] += 1;
                    stats.spilled += 1;
                }
            }
            super::tier::TransitionKind::Unspill => {
                let mut t = table_arc.lock().expect("row tier table poisoned");
                let idx = row as usize;
                if t.spilled[idx] {
                    self.tier_engine.drop_row_export(t.disk_slot[idx]);
                    t.spilled[idx] = false;
                    t.disk_slot[idx] = super::tier::NO_SLOT;
                    t.tier[idx] = Tier::Ram.as_u8(); // promotion Disk->Ram: no gen bump
                    stats.unspilled += 1;
                }
                drop(t);
                self.tier_engine.mark_fetches_ready(target);
            }
        }
    }

    /// VRAM bytes currently placed for one pool slot (single-lock probe).
    fn pool_vram_bytes_of(&self, hooks: &dyn super::tier::TieredPoolHooks, offset: u64) -> u64 {
        hooks.slot_state(offset).map(|st| st.vram_bytes).unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    /// One whole-payload promotion flight (used by both the Promote arm and
    /// `SettleBy` upward legs): inline un-spill sourcing, per-rank budget
    /// admission with LRU evacuation, staged-byte upload, and whole-payload
    /// texture materialization when the full prefix lands.
    fn flight_pool_promote(
        &self,
        hooks: &dyn super::tier::TieredPoolHooks,
        pool_key: BufferKey,
        offset: u64,
        st: super::tier::SlotState,
        through_rank: u32,
        queue: &wgpu::Queue,
        stats: &mut super::tier::TierStats,
    ) {
        if st.spilled {
            hooks.unspill_staging(offset);
        }
        let payload_bytes = st.staged_len;
        let plan = super::tier::flight_plan(hooks.payload_type(), payload_bytes);
        let target_units = if through_rank == u32::MAX {
            plan.len()
        } else {
            plan.iter().take_while(|u| u.rank <= through_rank).count()
        };
        let already = hooks.resident_ranks(offset).len().min(target_units);
        for unit in plan.iter().skip(already).take(target_units - already) {
            let exclude = [super::tier::TierSelector::PoolSlot {
                pool: pool_key,
                handle: crate::gpu::VarLenHandle { offset: offset as u32, count: 0 },
            }];
            if self.tier_engine.try_reserve_vram(unit.bytes).is_err() {
                if !self.evacuate_lru_vram_excluding(unit.bytes, &exclude, stats) {
                    stats.declined_budget += 1;
                    break;
                }
                if self.tier_engine.try_reserve_vram(unit.bytes).is_err() {
                    stats.declined_budget += 1;
                    break;
                }
            }
            let base = unit.slices.first().map(|&(off, _)| off).unwrap_or(0);
            let mut packed = vec![0u8; unit.bytes as usize];
            let mut filled = 0usize;
            let mut rel_slices = Vec::with_capacity(unit.slices.len());
            for &(off, len) in &unit.slices {
                let dst = &mut packed[filled..filled + len as usize];
                if !hooks.copy_staged_window(offset, off, dst) {
                    self.tier_engine.release_vram(unit.bytes);
                    stats.cancelled += 1;
                    return;
                }
                rel_slices.push((off - base, len));
                filled += len as usize;
            }
            hooks.admit_rank_unit(queue, offset, unit.rank, &packed, &rel_slices);
            stats.promoted += 1;
        }
        // Whole-payload materialization into a SceneDB-owned texture once
        // the FULL prefix is resident (#61 §4 buffer-to-texture).
        if let Some(binding) = self.tier_engine.texture_binding(&pool_key) {
            let fully_resident = {
                let total: u64 = plan.iter().map(|u| u.bytes).sum();
                total > 0 && self.pool_vram_bytes_of(hooks, offset) >= total
            };
            if fully_resident {
                let mut bytes = vec![0u8; payload_bytes as usize];
                if hooks.copy_staged_window(offset, 0, &mut bytes) {
                    queue.write_texture(
                        binding.texture.as_image_copy(),
                        &bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: if binding.height > 1 { Some(binding.bytes_per_texel_row as u32) } else { None },
                            rows_per_image: Some(binding.height),
                        },
                        wgpu::Extent3d { width: binding.width, height: binding.height, depth_or_array_layers: 1 },
                    );
                }
            }
        }
    }

    /// Global LRU evacuation for one admission retry: harvests VRAM-resident
    /// dynamic candidates across pools AND row tables (statics are not in
    /// any candidate set — pinned floors by construction), evicts oldest-
    /// touched until `needed` bytes are free or candidates run out.
    fn evacuate_lru_vram_excluding(
        &self,
        needed: u64,
        exclude: &[super::tier::TierSelector],
        stats: &mut super::tier::TierStats,
    ) -> bool {
        use super::tier::{VictimCandidate, VictimClass};
        let mut cands: Vec<VictimCandidate> = Vec::new();
        for (&key, hooks) in self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").iter() {
            for (offset, last_use, bytes) in hooks.harvest_vram_candidates() {
                cands.push(VictimCandidate {
                    last_use,
                    vram_bytes: bytes,
                    class: VictimClass::PoolSlot { pool: key, offset },
                });
            }
        }
        for (column, table) in self.tier_engine.row_tables() {
            let t = table.lock().expect("row tier table poisoned");
            for row in 0..t.present.len() {
                if !t.present[row] || t.seg_ranges[row].is_empty() {
                    continue;
                }
                let bytes: u64 = t.seg_ranges[row].iter().map(|(_, rng)| rng.len).sum();
                cands.push(VictimCandidate {
                    last_use: t.last_use[row],
                    vram_bytes: bytes,
                    class: VictimClass::Row { column, row: row as u32 },
                });
            }
        }
        cands.retain(|c| {
            let sel = match c.class {
                VictimClass::PoolSlot { pool, offset } => {
                    super::tier::TierSelector::PoolSlot { pool, handle: crate::gpu::VarLenHandle { offset: offset as u32, count: 0 } }
                }
                VictimClass::Row { column, row } => super::tier::TierSelector::Row { column, row },
            };
            !exclude.contains(&sel)
        });
        cands.sort_by_key(|c| c.last_use);
        let mut freed = 0u64;
        for cand in cands {
            if freed >= needed {
                break;
            }
            freed += match cand.class {
                VictimClass::PoolSlot { pool, offset } => {
                    let hooks = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned();
                    let Some(hooks) = hooks else { continue };
                    let mut evicted = 0u64;
                    while let Some((_, range)) = hooks.withdraw_top_unit(offset) {
                        self.tier_engine.release_vram(range.len);
                        evicted += range.len;
                        stats.demoted += 1;
                    }
                    evicted
                }
                VictimClass::Row { column, row } => {
                    let table = self.tier_engine.row_table(column);
                    let mut t = table.lock().expect("row tier table poisoned");
                    let idx = row as usize;
                    let mut evicted = 0u64;
                    for (_, range) in std::mem::take(&mut t.seg_ranges[idx]) {
                        self.tier_engine.release_vram(range.len);
                        evicted += range.len;
                        t.generation[idx] += 1;
                    }
                    if evicted > 0 {
                        t.tier[idx] = Tier::Ram.as_u8();
                        t.resident_through[idx] = 0;
                    }
                    evicted
                }
            };
        }
        freed >= needed
    }

    /// Post-flush RAM-budget reconciliation: spill least-recently-used
    /// staging until the arena account fits the configured budget.
    fn reconcile_ram_pressure(&self, stats: &mut super::tier::TierStats) {
        let Some(cfg) = self.tier_engine.configured() else { return };
        while self.tier_engine.ram_used() > cfg.ram_budget_bytes {
            // Oldest-stamped staging across participating pools.
            let mut best: Option<(BufferKey, u64, u64)> = None; // (pool, offset, last_use)
            for (&key, hooks) in self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").iter() {
                for (offset, last_use) in hooks.harvest_staging_candidates() {
                    // is_none_or stabilized after this crate MSRV; same documented allow as is_registered above.
                    #[allow(clippy::unnecessary_map_or)]
                    if best.map_or(true, |(_, _, lu)| last_use < lu) {
                        best = Some((key, offset, last_use));
                    }
                }
            }
            let Some((pool, offset, _)) = best else { break };
            let Some(hooks) = self.tier_pools.read().expect("SceneGpuStore tier_pools lock poisoned").get(&pool).cloned() else { break };
            hooks.spill_staging(offset);
            stats.spilled += 1;
            stats.pressure_spilled += 1;
        }
    }

    /// Uploads every row marked dirty (via [`Self::mark_gpu_row_dirty`])
    /// across every dirty-tracked World-mirrored column, coalesced. Call
    /// once per frame — the World-mirror analogue of the cell-mirrored
    /// path's own boundary-phase `sync_all`. A no-op, zero-cost beyond one
    /// empty-map iteration, if nothing was registered dirty-tracked (e.g. no
    /// `#[gpu]` field anywhere used the default `DirtyTracked` mode through
    /// this registration path). As of SceneDB#39, `#[gpu(mirror = Once)]`
    /// fields are ALSO registered here (see the `dirty_tracked_gpu_buffers`
    /// field doc for why), so this same loop covers both modes — nothing
    /// extra needed here to make `Once` deferred/batched too.
    ///
    /// As of SceneDB#61 this ALSO executes queued tier transitions AFTER the
    /// dirty uploads — the flush-ordering promise downstream consumers rely
    /// on (`gpu::tier`'s module doc): anything touched before this call has
    /// its final residency committed before it returns, with every GPU-side
    /// effect ordered behind it in the same in-order queue. The tier stats
    /// are folded into nothing here; consumers that want them call
    /// [`Self::flush_tier_transitions`] directly (a second drain is a
    /// harmless no-op).
     fn imp_flush_gpu_mirror(&self, queue: &wgpu::Queue) -> SyncStats {
        self.flush_batch(queue, Default::default())
    }

    /// [`Self::flush_gpu_mirror`], with the scattered rows of what was flushed
    /// before it in `batch`: they go to the GPU with this store's.
     fn flush_batch(&self, queue: &wgpu::Queue, mut batch: super::scatter_write::ScatterBatch) -> SyncStats {
        profiling::profile_scope_loc!("SceneGpuStore::flush_gpu_mirror");
        let mut total = SyncStats { ranges: 0, bytes: 0 };
        // Ranges freed before the handle tables go up may be written again once
        // they are queued, and not before (`var_len_pool`).
        let retiring = self.retiring_pools.read().expect("SceneGpuStore retiring_pools lock poisoned");
        for pool in retiring.iter() {
            pool.mark_retired();
        }
        for (&id, buf) in self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").iter() {
            let stats = buf.flush(queue, &mut batch);
            if stats.ranges > 0 {
                self.note_content_write_for_id(id);
            }
            total.ranges += stats.ranges;
            total.bytes += stats.bytes;
        }
        self.scatter.imp_submit(&self.device, queue, &batch);
        for pool in retiring.iter() {
            pool.release_marked();
        }
        drop(retiring);
        let _tier = self.imp_flush_tier_transitions(queue);
        total
    }

    /// Lock-safe access to a dirty-tracked column's current buffer, by
    /// `ComponentId` — the dirty-tracked counterpart to
    /// [`Self::with_growable_buffer_for_id`]/[`Self::buffer_for_id`].
     fn imp_with_dirty_tracked_buffer_for_id(&self, id: ComponentId, f: &mut dyn FnMut(&wgpu::Buffer)) {
        if let Some(buf) = self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").get(&id) {
            buf.with_buffer(f);
        }
    }

    /// `epoch()` of a dirty-tracked column's buffer, by `ComponentId` — the
    /// dirty-tracked counterpart to [`Self::growable_epoch_for_id`]. `None`
    /// if `id` isn't registered dirty-tracked.
     fn imp_dirty_tracked_epoch_for_id(&self, id: ComponentId) -> Option<u64> {
        self.dirty_tracked_gpu_buffers
            .read()
            .expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned")
            .get(&id)
            .map(|buf| buf.epoch())
    }

    /// Reserves capacity `n` on every World-mirrored buffer registered so
    /// far (both the growable and dirty-tracked maps) — call before a
    /// known-size batch spawn (streaming in a sublevel with M known
    /// objects, spawning a wave of enemies from a design-time-known count)
    /// to move every affected buffer's reallocation cost off the per-insert
    /// critical path, in one call. See
    /// [`crate::world::World::reserve_gpu_mirror_capacity`] for the
    /// `World`-level convenience this backs.
    ///
    /// Stops at the first error and returns it — a caller reserving ahead
    /// of a batch wants to know immediately if some column can't grow that
    /// far (e.g. it hit `wgpu::Limits::max_buffer_size`, see
    /// `DynamicGpuBuffer::ensure_capacity`'s doc), not partway through
    /// spawning the batch itself. Buffers already visited before the
    /// failing one keep whatever capacity they were successfully grown to
    /// — this is a best-effort batch operation, not transactional.
     fn imp_reserve_world_mirror_capacity(&self, queue: &wgpu::Queue, n: u32) -> Result<(), CapacityError> {
        profiling::profile_scope_loc!("SceneGpuStore::reserve_world_mirror_capacity");
        for buf in self.growable_gpu_buffers.read().expect("SceneGpuStore growable_gpu_buffers lock poisoned").values() {
            buf.reserve(queue, n)?;
        }
        for buf in self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").values() {
            buf.reserve(queue, n)?;
        }
        Ok(())
    }

    /// Shrinks every World-mirrored buffer registered so far (both maps) to
    /// the smallest capacity that still covers `highest_live_row`, with
    /// `slack_factor` headroom. See
    /// [`crate::gpu::DynamicGpuBuffer::shrink_to_fit`]'s doc — same
    /// semantics, applied across every registered column at once. Call at a
    /// natural boundary (a level unload, a large despawn batch settling),
    /// not every frame; this is a real GPU-to-GPU copy per buffer that
    /// actually shrinks, same cost profile as growth.
     fn imp_shrink_world_mirror_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32) {
        for buf in self.growable_gpu_buffers.read().expect("SceneGpuStore growable_gpu_buffers lock poisoned").values() {
            buf.shrink_to_fit(queue, highest_live_row, slack_factor);
        }
        for buf in self.dirty_tracked_gpu_buffers.read().expect("SceneGpuStore dirty_tracked_gpu_buffers lock poisoned").values() {
            buf.shrink_to_fit(queue, highest_live_row, slack_factor);
        }
    }

    /// Cull's token→mesh link (M3-α T4, C5 amendment): row-indexed beside
    /// `transform_buffer()`, mirrored via [`Self::write_instance_info`].
    ///
    /// Content contract (same as transforms): a row's bytes are defined only
    /// once it has been written via [`Self::write_instance_info`]. Rows in a
    /// recycled region that were never written may hold a prior tenant's
    /// bytes — readers must not treat `mesh_index` as trusted without the
    /// row having passed a harvest/liveness gate; the M3-β cull shader
    /// additionally bounds-checks `mesh_index` against the mesh table.
    /// Owned clone (see [`Self::transform_buffer`]'s doc for why) rather
    /// than a borrow.
     fn imp_instance_info_buffer(&self) -> wgpu::Buffer {
        let id = component_id::<InstanceInfo>();
        self.gpu_buffers
            .read()
            .expect("SceneGpuStore gpu_buffers lock poisoned")
            .get(&id)
            .expect("InstanceInfo buffer not registered")
            .buffer()
            .clone()
    }

    /// Row-indexed global-slot mirror (T4; C6 GPU handle validation).
    ///
    /// Guarantee: after every `sync_all`, entries
    /// `[row_base, row_base + rows_in_use)` of each registered cell mirror
    /// `slot_base + slot_column()[row]` EXACTLY — the boundary scan
    /// self-heals any row whose slot changed by any mechanism (write after
    /// alloc, compaction swap, or an alloc into a previously vacated row
    /// that is never written).
    ///
    /// Mirror entries beyond a cell's `rows_in_use` are stale-but-inert:
    /// compaction shrinks the row count without erasing the mirror tail, so
    /// those entries may hold old slot IDs. Nothing may index the mirror
    /// past the harvested row count (M3 contract) — consumers dispatch over
    /// `rows_in_use`, never region capacity.
     fn imp_slot_mirror_buffer(&self) -> &wgpu::Buffer {
        self.slot_mirror.buffer()
    }

    /// Return the registered GpuColumnDesc entries for the given cell.
    /// Stub for future use — the derive macro will wire this up for editor
    /// property inspection and debug tooling. Currently returns empty.
     fn imp_gpu_column_descs_for(&self, _cell_id: CellId) -> Vec<GpuColumnDesc> {
        Vec::new()
    }

     fn imp_generation_buffer(&self) -> &wgpu::Buffer {
        self.generations.buffer()
    }

    /// GPU buffers map for telemetry snapshot. Returns the read-lock guard
    /// itself (not a `&HashMap` — `gpu_buffers` lives behind a `RwLock`, see
    /// its field doc) so callers `Deref` through it exactly like a plain
    /// reference.
     fn telemetry_gpu_buffers(&self) -> std::sync::RwLockReadGuard<'_, HashMap<ComponentId, Arc<dyn GpuBufferDispatch>>> {
        self.gpu_buffers.read().expect("SceneGpuStore gpu_buffers lock poisoned")
    }

    /// Row region pools for telemetry snapshot.
     fn telemetry_row_pools(&self) -> &[RegionPool] {
        &self.row_pools
    }

    /// Slot region pools for telemetry snapshot.
     fn telemetry_slot_pools(&self) -> &[RegionPool] {
        &self.slot_pools
    }

    /// Per-cell GPU state for telemetry snapshot.
     fn telemetry_cells(&self) -> &[Option<CellGpuState>] {
        &self.cells
    }

}

pub(crate) const API_GPU_SCENE_STORE_SCENEGPUSTORE: pulsar_scenedb::gpu::scene_store::SceneGpuStoreGpuSceneStoreFns = pulsar_scenedb::gpu::scene_store::SceneGpuStoreGpuSceneStoreFns {
    device_arc: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_device_arc,
    new: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_new,
    assert_share_compatible: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_assert_share_compatible,
    resolve_buffer: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_resolve_buffer,
    resolve_buffer_handle: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_resolve_buffer_handle,
    flushed_rows: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_flushed_rows,
    visit_rows: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_visit_rows,
    buffer_key_for: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_buffer_key_for,
    mark_column_dirty: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_mark_column_dirty,
    generation_write_count: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_generation_write_count,
    write_generation: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_write_generation,
    register_cell: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_register_cell,
    rebuild: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_rebuild,
    unregister_cell: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_unregister_cell,
    row_region_base: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_row_region_base,
    transform_buffer: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_transform_buffer,
    buffer_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_buffer_for_id,
    write_row_bytes: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_write_row_bytes,
    write_row_bytes_growing: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_write_row_bytes_growing,
    with_growable_buffer_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_with_growable_buffer_for_id,
    growable_epoch_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_growable_epoch_for_id,
    growable_capacity_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_growable_capacity_for_id,
    mark_gpu_row_dirty: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_mark_gpu_row_dirty,
    write_gpu_row: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_write_gpu_row,
    release_gpu_row: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_release_gpu_row,
    read_dirty_tracked_row_bytes: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_read_dirty_tracked_row_bytes,
    configure_tiers: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_configure_tiers,
    touch_tier: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_touch_tier,
    release_tier: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_release_tier,
    tier_peek: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_tier_peek,
    tier_read: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_tier_read,
    complete_tier_fetch: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_complete_tier_fetch,
    flush_tier_transitions: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_flush_tier_transitions,
    tier_vram_used: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_tier_vram_used,
    tier_texture: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_tier_texture,
    tier_audit: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_tier_audit,
    flush_gpu_mirror: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_flush_gpu_mirror,
    with_dirty_tracked_buffer_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_with_dirty_tracked_buffer_for_id,
    dirty_tracked_epoch_for_id: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_dirty_tracked_epoch_for_id,
    reserve_world_mirror_capacity: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_reserve_world_mirror_capacity,
    shrink_world_mirror_to_fit: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_shrink_world_mirror_to_fit,
    instance_info_buffer: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_instance_info_buffer,
    slot_mirror_buffer: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_slot_mirror_buffer,
    gpu_column_descs_for: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_gpu_column_descs_for,
    generation_buffer: <SceneGpuStore as SceneGpuStoreGpuSceneStoreImpl>::imp_generation_buffer,
};


/// Deterministic audit ordering: class discriminant (Interned < PoolSlot <
/// Row), then each class's natural key. Pure presentation for
/// `tier_audit`'s exact-state assertions.
fn audit_key_order(a: TierAuditKey, b: TierAuditKey) -> std::cmp::Ordering {
    use TierAuditKey::*;
    fn class_rank(k: &TierAuditKey) -> u8 {
        match k {
            Interned(..) => 0,
            PoolSlot(..) => 1,
            Row(..) => 2,
        }
    }
    match (class_rank(&a), class_rank(&b)) {
        (ra, rb) if ra != rb => ra.cmp(&rb),
        _ => match (a, b) {
            (Interned(ka, ia), Interned(kb, ib)) => ka.as_str().cmp(kb.as_str()).then(ia.0.cmp(&ib.0)),
            (PoolSlot(ka, oa), PoolSlot(kb, ob)) => ka.as_str().cmp(kb.as_str()).then(oa.cmp(&ob)),
            (Row(ca, ra_), Row(cb, rb_)) => ca.0.cmp(&cb.0).then(ra_.cmp(&rb_)),
            _ => std::cmp::Ordering::Equal,
        },
    }
}
