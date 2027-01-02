//! SceneDB's implementation: every non-generic body and all state of the API crate (`scenedb_api`,
//! `BOUNDARY.md`). Built as a cdylib that links `scenedb_dylib`; the API loads it on first use.
//! Nothing depends on it.

#![allow(
    hidden_glob_reexports,
    reason = "a module re-exports the API's items and then defines the private ones behind them, under the same names"
)]

mod imps;
mod table;

// A feature on one side only would give the two sides different tables or type layouts.
const _: () = assert!(
    pulsar_scenedb::FEATURES
        == (cfg!(feature = "gpu") as u32)
            | ((cfg!(feature = "telemetry") as u32) << 1)
            | ((cfg!(feature = "reflection") as u32) << 2),
    "scenedb_impl and scenedb_api were built with different features"
);

pulsar_boundary::export!(scenedb_impl_api, pulsar_scenedb::boundary, table::API);

/// A unit test binary is a second copy of this crate, with its own statics. It gives the API its own
/// table before any test runs, so the API never loads the library beside it and the process has
/// exactly one copy of the state.
#[cfg(test)]
mod test_table {
    extern "C" fn install() {
        pulsar_scenedb::boundary::install(&crate::table::API);
    }

    #[used]
    #[cfg_attr(windows, link_section = ".CRT$XCU")]
    #[cfg_attr(target_vendor = "apple", link_section = "__DATA,__mod_init_func")]
    #[cfg_attr(all(unix, not(target_vendor = "apple")), link_section = ".init_array")]
    static INSTALL: extern "C" fn() = install;
}

pub mod archetype;
pub mod assets;
pub mod derived;
mod load_gate;
pub mod residency;
pub mod bundle;
pub mod cell;
pub mod cell_type;
pub mod cells;
pub mod change_journal;
pub mod object_subscriptions;
#[cfg(feature = "reflection")]
pub mod component_methods;
pub mod component_ref;
pub mod mut_guard;
pub mod component;
mod par_pool;
pub mod runtime;
pub mod entity;
pub mod handle;
pub mod handle_ledger;
pub mod lease;
pub mod liveness;
pub mod page;
pub mod phase;
pub mod query;
pub mod registry;
pub mod relation;
pub mod replication;

pub mod schedule;
pub mod simd;
pub mod snapshot;
pub mod spatial;
pub mod stream;
pub mod time;
pub mod token;
pub mod world;

#[cfg(feature = "gpu")]
pub mod gpu;

#[cfg(feature = "reflection")]
pub mod subsystem;

#[cfg(feature = "reflection")]
pub mod scene_db;

#[cfg(feature = "telemetry")]
pub mod telemetry;

#[cfg(feature = "telemetry")]
pub mod world_telemetry;

pub use archetype::{Archetype, ArchetypeId, ArchetypeKey};
pub use assets::{
    asset_load_workers, compose_asset_now, register_binding, register_composer, register_loader,
    register_payload_size, register_tiered_loader, AssetDependency, AssetBudget, AssetViewer, AssetId, AssetPriorityFn, TierLoad, TieredLoadFn,
    AssetPayload, AssetPumpReport, AssetState, AssetView, SizeFn, DEFAULT_ASSET_CACHE_BUDGET,
    DEFAULT_ASSET_RELEASE_DELAY,
};
pub use bundle::Bundle;
pub use derived::{
    derive_cached, derived_cache_dir, forget_derived, derived_stats, prune_derived_cache, set_derived_cache_dir,
    DerivedRequest, DerivedStats, PruneReport,
};
pub use residency::{
    residency_budget, residency_stats, set_residency_budget, Prefetch, Residency, ResidencyStats,
    DEFAULT_RESIDENCY_BUDGET,
};
pub use cell::CellStorage;
pub use cell_type::{CellType, CellTypeError, RegisteredCellType, SceneColumnSet};
pub use change_journal::{ChangeCursor, ChangeRead, ComponentChange, ComponentChangeKind};
pub use object_subscriptions::{ObjectChange, ObjectEvent, SubscriptionId};
pub use component::{component_id, register_component, Component, ComponentId};
pub use entity::Entity;
#[cfg(feature = "gpu")]
pub use gpu::{
    BufferAccess, BufferHandle, BufferKey, BufferRegistrationError, CapacityError,
    DirtyTrackedGpuBufferDispatch, DirtyTrackedSceneBuffer, DynamicGpuBuffer, GenerationMirror,
    GpuBufferDispatch, GpuBufferRegistry, GpuColumnDesc, GpuColumnSet, GpuMirrorHandle,
    GpuMirrorRegistration, GpuUploadSource, GrowableGpuBufferDispatch, GrowableSceneBuffer,
    MaterializationSpec, MirrorMode, Segment, Tier, TierConfig, TierError, TierFetch,
    TierPeek, TierSelector, TierSpan, TierStats, UploadMapperFn, VarLenGpuPool, VarLenHandle,
    register_segment_layout,
};
// Re-exported so `#[derive(SceneStore)]`'s generated code (which lands in
// whatever crate uses the derive, not here) can reach `inventory::submit!`
// via `::pulsar_scenedb::pulsar_reflection::inventory` without that crate
// needing its own direct `pulsar_reflection` dependency — same reasoning
// `wgpu` re-exports work by for `#[gpu]` field types.
#[cfg(feature = "reflection")]
pub use pulsar_reflection;
// The registration lists (the handle ledger's works without reflection).
pub use inventory;
// Facade re-export: any crate that already depends on `pulsar_scenedb` gets
// `#[derive(::pulsar_scenedb::SceneStore)]` for free, without also needing a
// direct `pulsar_scenedb_derive` dependency of its own — the same pattern
// `serde` uses for `serde_derive`. This is what lets other proc-macros
// (e.g. Pulsar-Native's `engine_class_derive`) *delegate* to this derive by
// emitting `::pulsar_scenedb::SceneStore` as one more `#[derive(...)]` entry
// in their own generated token stream, instead of hand-rolling equivalent
// `Pod`/`HasTypeToken`/`SceneColumnSet`/`GpuColumnSet` codegen themselves.
pub use pulsar_scenedb_derive::SceneStore;
#[cfg(feature = "reflection")]
pub use pulsar_scenedb_derive::component_methods;
#[cfg(feature = "reflection")]
pub use component_methods::{
    component_methods as methods_of_component, find_component_method, ComponentCallError,
    ComponentMethod, WorldMethod,
};
#[cfg(feature = "reflection")]
pub use subsystem::{Subsystem, SubsystemRegistry};
#[cfg(feature = "reflection")]
pub use scene_db::SceneDb;
pub use handle::Handle;
pub use handle_ledger::{ContentAddressed, HandleId, HandleLedgerRegistration};
pub use replication::{
    AuthorityTable, CellRowSnapshot, ChangeTracker, ClientId, ClientInput, ComponentDelta,
    condition_passes, CpuSimulateWitness, Delta, DeltaView, decode_archetype_key,
    encode_archetype_key, encode_field_value, encode_pod_raw, EntityCellMap, EntitySnapshot,
    ErrorCode, EventBatch, EventChannel, FieldDescriptor, Ownership, Reconciler, RelevanceSet,
    ReplicatedEvent, Replicable, ReplicationCondition, ReplicationEncoding, ReplicationSchema,
    ReplicationRegistry, SchemaBuilder, SharedChangeTracker, Snapshot,
};
pub use lease::{Lease, LeaseMask, Scratchpad, DECAY_FRAMES, LEASE_SLOTS};
pub use liveness::LivenessMask;
pub use page::{
    Column, ColumnDesc, GenericColumn, LayoutError, Page, PageLayout, Pod, PodColumn,
    DEFAULT_PAGE_CAPACITY, MAX_PAGE_CAPACITY, MAX_STRIDE_BYTES,
};
pub use query::{QueryItemsIter, QueryIter, WorldQuery};
pub use registry::{HandleRegistry, NULL_ROW};
pub use relation::{ConflictEntry, ConflictReason, RelationIndex, RelationView};
pub use schedule::Schedule;
pub use snapshot::{LivenessSnapshot, RevocationFlag};
pub use spatial::{
    Aabb, Frustum, InstanceInfo, SpatialCell, INSTANCE_INFO_COLUMN, SPATIAL_COLUMNS,
    TRANSFORM_COLUMN,
};
pub use time::GameTime;
pub use token::{HasTypeToken, TypeToken};
pub use component_ref::{ComponentHandle, ComponentRef};
pub use mut_guard::{Mut, MutDyn};
pub use world::{InsertDynError, World};

#[cfg(feature = "telemetry")]
pub use telemetry::{TelemetryServer, TelemetrySnapshot};
#[cfg(feature = "telemetry")]
pub use world_telemetry::{ArchetypeColumnSnapshot, ArchetypeSnapshot, InspectorCpuRequest, InspectorCpuResponse, InspectorGpuRequest, InspectorGpuResponse, InspectorRequest, InspectorResponse, WorldSnapshot};

/// Miri cannot load a library while running: a test whose code profiles calls this, which links the
/// profiler in for that run. The nightly Miri job names `profiling_impl` as a dev-dependency.
#[cfg(test)]
pub(crate) fn link_profiler() {
    #[cfg(miri)]
    {
        static LINK: std::sync::Once = std::sync::Once::new();
        LINK.call_once(|| profiling::boundary::install(profiling_impl::profiling_impl_api()));
    }
}

/// For a program that links this crate in instead of letting the API load the library (a fuzz target):
/// gives the API this copy's table. Call it before any other SceneDB call.
pub fn install_static() {
    pulsar_scenedb::boundary::install(&crate::table::API);
}
