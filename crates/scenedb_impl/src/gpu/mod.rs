//! SceneDB GPU layer (M2b-α, design Rev 2): persistent region-partitioned
//! scene SSBOs, CPU→GPU delta-sync, and pin-by-serial retirement across N
//! registered cells. Feature-gated (`gpu`); the core crate stays
//! graphics-free (CONTRACTS C0).
//!
//! Mirrored columns must be written via `SceneGpuStore::write_transform` and
//! compacted via the frame-boundary drivers in [`phase`]; raw column access
//! bypasses dirty tracking. The frame phase itself is enforced at compile
//! time (design Rev 2 §6, C3): mutation requires a [`SimulateWitness`], and
//! the boundary stages (retire → compact → sync) are reachable only through
//! [`FrameDriver`] and [`BoundaryPhase`]'s consuming transitions — see
//! `phase.rs` for the witness chain and its compile_fail doc-tests.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::*;
#[allow(unused_imports)]
use crate::imps::*;
pub mod assets;
pub mod buffer;
pub mod buffer_registry;
pub mod context;
pub mod dirty;
pub mod dirty_tracked_scene_buffer;
pub mod dynamic_buffer;
pub mod freelist;
pub mod growable_scene_buffer;
pub mod generation;
pub mod grid;
pub mod harvest;
pub mod interned_pool;
pub mod phase;
pub mod placement;
pub mod readback;
pub mod region;
pub mod scatter_write;
pub mod scene_store;
pub mod shared_textures;
pub mod slot_allocator;
pub mod system_binding;
pub mod tier;
pub mod tier_layout;
pub mod tracker;
pub mod var_len_pool;
pub mod view_upload;
pub mod vram;
pub mod world_mirror;

/// The one device every GPU unit test in this crate shares (SceneDB#59).
/// Each module creating its own made `cargo test`'s parallel threads
/// request dozens of adapters and devices at once, which stalls some
/// drivers until the run looks hung.
#[cfg(test)]
pub(crate) fn test_device() -> (wgpu::Device, wgpu::Queue) {
    static SHARED: std::sync::OnceLock<(wgpu::Device, wgpu::Queue)> = std::sync::OnceLock::new();
    SHARED
        .get_or_init(|| {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .expect("no adapter — GPU tests need a local GPU");
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("scenedb-unit-tests"),
                ..Default::default()
            }))
            .expect("device")
        })
        .clone()
}

pub use assets::{
    ArenaError, ClusterBuffer, ClusterError, ClusterNode, CompletedUpload, GeometryArena, MaterialError,
    MaterialRegistry, MaterialRow, MeshError, MeshMetadata, MeshRegistry, MeshletBuffer,
    MeshletEntry, MeshletError, MipSource, TextureError, TextureStore, UploadBudget,
    UploadPriorityFn, UploadReport, CLUSTER_BUFFER_KEY,
    GEOMETRY_INDEX_BUFFER_KEY, GEOMETRY_VERTEX_BUFFER_KEY, MATERIAL_BUFFER_KEY,
    MAX_TEXTURE_SLOTS, MAX_TEXTURE_IDS, DEFAULT_ID_QUARANTINE_TICKS, JOURNAL_CAPACITY, TextureChange, TextureCursor, MESHLET_BUFFER_KEY, MESH_METADATA_BUFFER_KEY, TEXTURE_STORE_KEY,
};
pub use buffer::{GpuBufferDispatch, SceneBuffer, SyncStats, GAP_MERGE_THRESHOLD};
pub use buffer_registry::{
    BufferAccess, BufferHandle, BufferKey, BufferRegistrationError, GpuBufferRegistry,
};
pub use context::EngineGpuContext;
pub use dirty::DirtyMask;
pub use dirty_tracked_scene_buffer::{DirtyTrackedGpuBufferDispatch, DirtyTrackedSceneBuffer, FlushedRows};
pub use dynamic_buffer::{CapacityError, DynamicGpuBuffer};
pub use growable_scene_buffer::{GrowableGpuBufferDispatch, GrowableSceneBuffer};
pub use generation::GenerationBuffer;
pub use grid::{
    execute_transitions, execute_transitions_with_ram, BudgetError, CellCoord, Domain, GridConfig,
    RamHooks, StreamingBudget, StreamingGrid, Transition, TransitionStats, WarmTierConfig,
};
pub use harvest::{
    revalidate_run, HarvestLease, HarvestPipeline, HarvestStaging, HarvestStats, MeshClass, View,
};
pub use interned_pool::{InternedGpuLease, InternedVarLenPool};
pub use placement::{GpuHeavy, GpuRef, structural_content_id};
pub use phase::{BoundaryPhase, CompactedPhase, FrameDriver, HarvestPhase, RetiredPhase, SimulateA, SimulateB, SimulateWitness};
pub use readback::{readback_bytes, readback_row};
pub use region::{RegionPool, RegionError};
pub use scene_store::{
    CellId, CellMetadataRow, CellSlot, GpuColumnDesc, GpuColumnSet, GpuUploadSource, MirrorMode,
    RegionClassConfig, SceneGpuConfig, SceneGpuStore, UploadMapperFn, CELL_METADATA_BUFFER_KEY,
    GENERATION_BUFFER_KEY, SLOT_MIRROR_BUFFER_KEY,
};
pub use slot_allocator::{SlotAllocator, SlotHandle};
pub use system_binding::{BufferBinding, BufferResolveError, GpuSystemContext};
pub use tier::{
    MaterializationSpec, Tier, TierAuditKey, TierAuditRecord, TierConfig, TierError, TierFetch,
    TierPeek, TierSelector, TierSpan, TierStats,
};
pub use tier_layout::{register_segment_layout, register_segment_layout_for_type, LayoutError, Segment};
pub use tracker::SubmissionTracker;
pub use var_len_pool::{VarLenBufferRef, VarLenGpuPool, VarLenHandle};
pub use vram::{set_owner_hook, vram_use, OwnerHook, VramUse};
pub use view_upload::ViewTokenBuffers;
pub use world_mirror::{
    clear_derived_row, free_interned_var_len_field_at_row, free_var_len_field_at_row, write_gpu_columns_at_row,
    write_interned_var_len_field_at_row, write_interned_var_len_field_with_id_at_row, write_var_len_field_at_row, write_derived_row, GenerationMirror,
    GpuClearRegistration, GpuMirrorHandle, GpuMirrorRegistration, VarLenReleaseRegistration,
    WORLD_GENERATION_BUFFER_KEY,
};
// `InstanceInfo` is defined graphics-free in `crate::spatial` (CONTRACTS C0)
// and already re-exported at the crate root; re-exported here too so GPU-
// adjacent consumers (e.g. Helio's `helio-scenedb` seam reflection harness,
// M3-a T10) can reach every C5 struct type through one `gpu::` path.
pub use crate::spatial::InstanceInfo;


