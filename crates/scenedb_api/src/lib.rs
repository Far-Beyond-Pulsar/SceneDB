//! SceneDB 2.0 — Layer 1 storage core (spec Rev 2.3, CONTRACTS.md C0–C6;
//! C5 material layout pending M3-β (R8-gated), Test 13 pending M3-β).
//!
//! - [`Handle`] — packed u64, stable slot index + generation, gen 0 invalid
//! - [`HandleRegistry`] — slot allocator, generation validation, slot→row
//!   indirection, permanent retirement at gen `u32::MAX`
//! - [`Page`]/[`PageLayout`] — single-allocation 64-byte-aligned SoA pages,
//!   128-byte stride guardrail, 1024-element ceiling
//! - [`LivenessMask`] — atomic per-element liveness, deferred deletion
//! - [`CellStorage`] — alloc/free/deref + frame-boundary swap-and-pop
//!   compaction that preserves handle validity
//! - [`SpatialCell`] — six SoA bounds columns + the §8 AABB query writing
//!   sentinel-aligned row tokens into caller scratch (scalar reference;
//!   SIMD paths land in M1b and must match bit-for-bit)
//! - [`TypeToken`]/[`CellType`] — dense column-type tokens bridged to
//!   `pulsar_reflection`; holistic-stride-checked cell composition
//! - SIMD query dispatch (internal `simd` kernels) — AVX2 arms verified
//!   bit-for-bit against the scalar reference; frustum + AABB
//! - [`LeaseMask`]/[`Scratchpad`]/[`LivenessSnapshot`] — read-lease pool,
//!   decaying scratchpads, double-buffered revocation (§9; phase machine is M2)
//! - `gpu` (feature `gpu`) — M2a/M2b GPU-resident store: `EngineGpuContext`,
//!   `SceneBuffer<T>` row-indexed SSBOs with coalescing delta-sync (M2a);
//!   M2b-α adds region-partitioned global buffers, size-class pools (C2
//!   default 256 / max 1024 per class), per-cell `CellGpuState` (dirty masks,
//!   pending retires, gen shadow, slot shadow), self-healing slot-mirror
//!   boundary scan, `register_cell` promotion primitive, `rebuild` for device
//!   loss. Asset store (M2b-α): `GeometryArena` RangeList suballocation,
//!   `MeshRegistry` (C5: 72 B, XOR-validated), `ClusterBuffer` (C5: 48 B,
//!   NaN-rejecting error-monotonicity validation), both with corrupted-VRAM
//!   rebuild gates. Phase machine (M2b-α):
//!   `FrameDriver` → SimulateA→SimulateB→Harvest→Boundary witnesses;
//!   `BoundaryPhase::retire` returns drain count; compile_fail + positive
//!   doc-tests enforce correctness. The core stays graphics-free (C0); CI
//!   guards `--no-default-features`.
//!
//! The inherited archetype ECS modules (`world`, `archetype`, `query`, …)
//! are retained and will be migrated onto paged storage in later milestones
//! (the SceneDB-replaces-ECS path, design doc §7).
//!
//! Milestone status: M1 (Layer 1) complete; M2a (GPU store, delta-sync,
//! pin-by-serial retirement) complete — verified headless by Tests 3, 6 (host),
//! and 14. M2b-α (region-partitioned `SceneGpuStore`, asset store, phase
//! machine, compile-time correctness gates) complete — verified by Tests 3, 6,
//! 14 extended suites and compile_fail doc-tests. M2b-β (streaming grid
//! domains/hysteresis/cross-fade/budget, region-recycle promotion/eviction
//! with serial-pinned eviction and recycled-region tail scrub, no-alloc
//! `query_*_in` harvest seams, `HarvestPipeline`/DEI dense compaction, lease
//! timeout/revocation) **complete** — verified by Test 10 (lease
//! timeout/revocation), Test 11 (`StreamingGrid` domains/hysteresis/budget —
//! carried as inline `#[cfg(test)]` modules under the `gpu` feature, not a
//! `tests/` integration binary; its command is `cargo test -p pulsar_scenedb
//! --features gpu --lib`, README's test-command matrix), Test 12 (DEI scalar
//! + AVX2 bit-identity), the D2-tail carry-forward (recycled-region
//! generation scrub), and eviction serial-pinning, on top of the α suites
//! above. M3-α (wgpu-30 alignment, `SceneDbBinding` seam) **complete** —
//! `gpu` feature migrated onto upstream crates.io `wgpu = "30"` (own dep;
//! the workspace fork stays for legacy consumers until M4), instance-info
//! mirrored column, `TextureStore`, `MeshletBuffer` (C5 32 B), asset-store
//! upload counters (Test 13 instrumentation), expected-generation harvest
//! column (Test 2 data path), and the `helio-scenedb` binding seam vendored
//! as a standalone submodule (`crates/renderer/helio`, no `[patch]`) with
//! its own Test 3 reflection harness — Tasks 1-10 and 12. Material buffer
//! (Task 11) is **gated on Rev 2.4 R8** (unapproved as of M3-α) and carries
//! to M3-β. M3-β (cull/indirect passes, Tests 13/2/4/5) is next.

// Linked, not just depended on: a crate this library shares with another shared library must
// come from that library, or it would be in both (rustc: "only shows up once"). Reflection comes
// from `reflection_dylib`, the profiler from `profiling_api` (this crate's `profiling`). `wgpu` comes
// from the UI framework's library when reflection brings it in (the editor); a game links it here.
use profiling as _;
#[cfg(feature = "reflection")]
use reflection_dylib as _;

// Derive output names `::pulsar_scenedb`, in this crate too.
extern crate self as pulsar_scenedb;

/// Items for a SceneDB that has its GPU mirror and, after `else`, the ones for
/// a SceneDB that has none (a server's).
///
/// Whoever writes a GPU row or registers one says so with this, not with a
/// `cfg`: that reads the features of the crate it stands in, and SceneDB's are
/// what counts. `#[derive(SceneStore)]` expands to it too.
///
/// ```
/// pulsar_scenedb::if_gpu! {
///     {
///         fn mirrored() -> bool { true }
///     } else {
///         fn mirrored() -> bool { false }
///     }
/// }
/// assert_eq!(mirrored(), pulsar_scenedb::FEATURES & 1 != 0);
/// ```
#[cfg(feature = "gpu")]
#[macro_export]
macro_rules! if_gpu {
    ({ $($gpu:tt)* } $(else { $($cpu:tt)* })?) => { $($gpu)* };
}

/// Items for a SceneDB that has its GPU mirror and, after `else`, the ones for
/// a SceneDB that has none, like this one.
#[cfg(not(feature = "gpu"))]
#[macro_export]
macro_rules! if_gpu {
    ({ $($gpu:tt)* } $(else { $($cpu:tt)* })?) => { $($($cpu)*)? };
}

/// The function tables and the loading of `scenedb_impl`.
#[doc(hidden)]
pub mod boundary;

/// The features this build of the API has. The implementation asserts that it has the same.
#[doc(hidden)]
pub const FEATURES: u32 = (cfg!(feature = "gpu") as u32)
    | ((cfg!(feature = "telemetry") as u32) << 1)
    | ((cfg!(feature = "reflection") as u32) << 2);

pub mod archetype;
pub mod assets;
pub mod derived;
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
pub mod shared;
pub mod shared_slice;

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
    load_budget_use, register_asset_extent, register_load_cost, set_load_budget, ExtentFn, LoadBudgetUse, LoadCostFn,
    register_payload_size, register_tiered_loader, AssetDependency, AssetBudget, AssetViewer, AssetId, AssetPriorityFn, TierLoad, TieredLoadFn,
    AssetPayload, AssetPumpReport, AssetState, AssetView, SizeFn, DEFAULT_ASSET_CACHE_BUDGET,
    DEFAULT_ASSET_RELEASE_DELAY,
};
pub use bundle::Bundle;
pub use derived::{
    derive_cached, derive_mapped, derived_ranges, derived_cache_dir, set_derived_cache_limit, forget_derived, derived_stats, prune_derived_cache, set_derived_cache_dir,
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
// needing its own direct `pulsar_reflection` dependency. `wgpu` likewise, for
// the code of `#[gpu]` fields: a crate deriving them needs no `wgpu` of its own,
// which it could not know to ask for (`if_gpu!`).
#[cfg(feature = "reflection")]
pub use pulsar_reflection;
#[cfg(feature = "gpu")]
pub use wgpu;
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
pub use query::{QueryItemsIter, QueryIter, ReadOnlyQuery, WorldQuery};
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
pub use shared_slice::{MappedFile, SharedSlice};
pub use shared::{
    BatchTooLarge, ExclusiveGuard, SharedCell, SharedComponent, SharedGuard, SharedMiss, SharedPlain, SharedSlot,
    SharedView, SharedWorld, MAX_BATCH,
};

#[cfg(feature = "telemetry")]
pub use telemetry::{TelemetryServer, TelemetrySnapshot};
#[cfg(feature = "telemetry")]
pub use world_telemetry::{ArchetypeColumnSnapshot, ArchetypeSnapshot, InspectorCpuRequest, InspectorCpuResponse, InspectorGpuRequest, InspectorGpuResponse, InspectorRequest, InspectorResponse, WorldSnapshot};
