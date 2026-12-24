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

#![allow(unused_imports)]
pub use assets::ArenaError;
pub use assets::ClusterBuffer;
pub use assets::ClusterError;
pub use assets::ClusterNode;
pub use assets::CompletedUpload;
pub use assets::GeometryArena;
pub use assets::MaterialError;
pub use assets::MaterialRegistry;
pub use assets::MaterialRow;
pub use assets::MeshError;
pub use assets::MeshMetadata;
pub use assets::MeshRegistry;
pub use assets::MeshletBuffer;
pub use assets::MeshletEntry;
pub use assets::MeshletError;
pub use assets::MipSource;
pub use assets::TextureError;
pub use assets::TextureChange;
pub use assets::TextureCursor;
pub use assets::TextureStore;
pub use assets::UploadBudget;
pub use assets::UploadPriorityFn;
pub use assets::UploadReport;
pub use assets::CLUSTER_BUFFER_KEY;
pub use assets::GEOMETRY_INDEX_BUFFER_KEY;
pub use assets::GEOMETRY_VERTEX_BUFFER_KEY;
pub use assets::MATERIAL_BUFFER_KEY;
pub use assets::MAX_TEXTURE_SLOTS;
pub use assets::MAX_TEXTURE_IDS;
pub use assets::DEFAULT_ID_QUARANTINE_TICKS;
pub use assets::JOURNAL_CAPACITY;
pub use assets::MESHLET_BUFFER_KEY;
pub use assets::MESH_METADATA_BUFFER_KEY;
pub use assets::TEXTURE_STORE_KEY;
pub use buffer::GpuBufferDispatch;
pub use buffer::SceneBuffer;
pub use buffer::SyncStats;
pub use buffer::GAP_MERGE_THRESHOLD;
pub use buffer_registry::BufferAccess;
pub use buffer_registry::BufferHandle;
pub use buffer_registry::BufferKey;
pub use buffer_registry::BufferRegistrationError;
pub use buffer_registry::GpuBufferRegistry;
pub use context::EngineGpuContext;
pub use dirty::DirtyMask;
pub use dirty_tracked_scene_buffer::DirtyTrackedGpuBufferDispatch;
pub use dirty_tracked_scene_buffer::DirtyTrackedSceneBuffer;
pub use dirty_tracked_scene_buffer::FlushedRows;
pub use dynamic_buffer::CapacityError;
pub use dynamic_buffer::DynamicGpuBuffer;
pub use growable_scene_buffer::GrowableGpuBufferDispatch;
pub use growable_scene_buffer::GrowableSceneBuffer;
pub use generation::GenerationBuffer;
pub use grid::execute_transitions;
pub use grid::execute_transitions_with_ram;
pub use grid::BudgetError;
pub use grid::CellCoord;
pub use grid::Domain;
pub use grid::GridConfig;
pub use grid::RamHooks;
pub use grid::StreamingBudget;
pub use grid::StreamingGrid;
pub use grid::Transition;
pub use grid::TransitionStats;
pub use grid::WarmTierConfig;
pub use harvest::revalidate_run;
pub use harvest::HarvestLease;
pub use harvest::HarvestPipeline;
pub use harvest::HarvestStaging;
pub use harvest::HarvestStats;
pub use harvest::MeshClass;
pub use harvest::View;
pub use interned_pool::InternedGpuLease;
pub use interned_pool::InternedVarLenPool;
pub use placement::GpuHeavy;
pub use placement::GpuRef;
pub use placement::structural_content_id;
pub use phase::BoundaryPhase;
pub use phase::CompactedPhase;
pub use phase::FrameDriver;
pub use phase::HarvestPhase;
pub use phase::RetiredPhase;
pub use phase::SimulateA;
pub use phase::SimulateB;
pub use phase::SimulateWitness;
pub use readback::readback_bytes;
pub use readback::readback_row;
pub use region::RegionPool;
pub use region::RegionError;
pub use scene_store::CellId;
pub use scene_store::CellMetadataRow;
pub use scene_store::CellSlot;
pub use scene_store::GpuColumnDesc;
pub use scene_store::GpuColumnSet;
pub use scene_store::GpuUploadSource;
pub use scene_store::MirrorMode;
pub use scene_store::RegionClassConfig;
pub use scene_store::SceneGpuConfig;
pub use scene_store::SceneGpuStore;
pub use scene_store::UploadMapperFn;
pub use scene_store::CELL_METADATA_BUFFER_KEY;
pub use scene_store::GENERATION_BUFFER_KEY;
pub use scene_store::SLOT_MIRROR_BUFFER_KEY;
pub use slot_allocator::SlotAllocator;
pub use slot_allocator::SlotHandle;
pub use system_binding::BufferBinding;
pub use system_binding::BufferResolveError;
pub use system_binding::GpuSystemContext;
pub use tier::MaterializationSpec;
pub use tier::Tier;
pub use tier::TierAuditKey;
pub use tier::TierAuditRecord;
pub use tier::TierConfig;
pub use tier::TierError;
pub use tier::TierFetch;
pub use tier::TierPeek;
pub use tier::TierSelector;
pub use tier::TierSpan;
pub use tier::TierStats;
pub use tier_layout::register_segment_layout;
pub use tier_layout::register_segment_layout_for_type;
pub use tier_layout::LayoutError;
pub use tier_layout::Segment;
pub use tracker::SubmissionTracker;
pub use var_len_pool::VarLenBufferRef;
pub use var_len_pool::VarLenGpuPool;
pub use var_len_pool::VarLenHandle;
pub use vram::set_owner_hook;
pub use vram::vram_use;
pub use vram::OwnerHook;
pub use vram::VramUse;
pub use view_upload::ViewTokenBuffers;
pub use world_mirror::clear_derived_row;
pub use world_mirror::free_interned_var_len_field_at_row;
pub use world_mirror::free_var_len_field_at_row;
pub use world_mirror::write_gpu_columns_at_row;
pub use world_mirror::write_interned_var_len_field_at_row;
pub use world_mirror::write_interned_var_len_field_with_id_at_row;
pub use world_mirror::write_var_len_field_at_row;
pub use world_mirror::write_derived_row;
pub use world_mirror::GenerationMirror;
pub use world_mirror::GpuClearRegistration;
pub use world_mirror::GpuMirrorHandle;
pub use world_mirror::GpuMirrorRegistration;
pub use world_mirror::VarLenReleaseRegistration;
pub use world_mirror::WORLD_GENERATION_BUFFER_KEY;
pub use crate::spatial::InstanceInfo;

#[doc(hidden)] pub mod assets;

#[doc(hidden)] pub mod buffer;

#[doc(hidden)] pub mod buffer_registry;

#[doc(hidden)] pub mod context;

#[doc(hidden)] pub mod dirty;

#[doc(hidden)] pub mod dirty_tracked_scene_buffer;

#[doc(hidden)] pub mod dynamic_buffer;

#[doc(hidden)] pub mod freelist;

#[doc(hidden)] pub mod growable_scene_buffer;

#[doc(hidden)] pub mod generation;

#[doc(hidden)] pub mod grid;

#[doc(hidden)] pub mod harvest;

#[doc(hidden)] pub mod interned_pool;

#[doc(hidden)] pub mod phase;

#[doc(hidden)] pub mod placement;

#[doc(hidden)] pub mod readback;

#[doc(hidden)] pub mod region;

#[doc(hidden)] pub mod scatter_write;

#[doc(hidden)] pub mod scene_store;

mod replaced_buffers;
pub use replaced_buffers::{on_buffer_replaced, ReplacedHook};

#[doc(hidden)] pub mod shared_pool;

pub mod shared_textures;

#[doc(hidden)] pub mod slot_allocator;

#[doc(hidden)] pub mod system_binding;

pub mod texture_entry;

pub mod tile_pool;

#[doc(hidden)] pub mod tier;

#[doc(hidden)] pub mod tier_layout;

#[doc(hidden)] pub mod tracker;

#[doc(hidden)] pub mod var_len_pool;

#[doc(hidden)] pub mod view_upload;

#[doc(hidden)] pub mod vram;

pub mod world_mirror;

/// Reinterpret a Pod slice as bytes for `queue.write_buffer`.
#[doc(hidden)] pub fn as_bytes<T: crate::page::Pod>(s: &[T]) -> &[u8] {
    // SAFETY: T: Pod guarantees no padding-UB and no invalid bit patterns.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}
