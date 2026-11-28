//! World-level telemetry: a serializable snapshot of an archetype-based
//! [`crate::World`]'s live CPU-side state, for external inspector/debug
//! tooling.
//!
//! This complements, rather than replaces, [`crate::telemetry`]'s
//! `TelemetrySnapshot`: that type was built for the spatial-cell/GPU-store
//! layer (`CellStorage` + `SceneGpuStore`, fed by hand in
//! `examples/telemetry_demo.rs`), a separate storage layer from `World`'s
//! archetype-based ECS. `World` has no public API to enumerate its
//! archetypes/columns generically -- `ErasedColumn` is `pub(crate)`, by
//! design -- so this snapshot has to be built from inside the crate; that is
//! the entire reason this module exists as a small, deliberate addition here
//! rather than something downstream tooling can bolt on externally.
//!
//! Every column is always dumped as raw hex bytes per row via
//! `ErasedColumn`'s type-erased accessors -- a universal fallback that is
//! meaningful for the `#[gpu(layout = packed)]` POD components this crate's
//! GPU mirror requires, but **not** guaranteed meaningful for arbitrary
//! non-POD component types (a `String` field, for instance, dumps its `Vec`
//! internals, not its text).
//!
//! When a column's type is additionally registered with
//! `pulsar_reflection` (`#[derive(Reflectable)]`/`#[pulsar_type]` --
//! `pulsar_scenedb::token::TypeToken` already threads every `#[gpu]`
//! component type through that same registry, so this is the common case
//! for real engine components), each row is *also* decoded into a
//! structured `serde_json::Value` via `RUNTIME_TYPE_REGISTRY`, recursively
//! -- nested structs, enums, and wrapper types (`Vec`/`Option`/etc.) all
//! come through as real nested JSON, not just their top-level bytes. This
//! goes through `ErasedColumn::get_any`, which erases each row to `&dyn
//! Any` typed as the element type itself (unlike `as_any`, which erases to
//! the owning `Column<T>`), so the registry's `TypeId`-keyed dispatch finds
//! the right (monomorphized, macro-generated) serializer without this
//! module ever needing to know `T` at compile time.

#![allow(unused_imports)]
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use crate::component;
use crate::component::ComponentId;
use crate::component::ErasedColumn;
use crate::world::World;
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;

/// Full snapshot of a [`World`]'s live entities and components, in
/// archetype-major order.
#[derive(Clone, Serialize)]
pub struct WorldSnapshot {
    /// Total live entity count across all archetypes.
    pub entity_count: usize,
    pub archetypes: Vec<ArchetypeSnapshot>,
    /// SceneDB-owned GPU storage snapshot, when this world has a mirror.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<crate::telemetry::GpuSnapshot>,
    /// Optional SceneDB-owned projections, including the GPU mirror and upload state.
    #[serde(flatten)]
    pub extensions: std::collections::BTreeMap<String, Value>,
}

/// Request sent by the standalone inspector. Ranges are deliberately
/// explicit: a target never has to serialize rows that are outside the
/// inspector viewport or a GPU buffer that is not selected.
#[derive(Clone, Debug, Deserialize)]
pub struct InspectorRequest {
    pub request_id: u64,
    pub cpu: Option<InspectorCpuRequest>,
    /// Multiple CPU column windows, serviced in a single round-trip. The
    /// shared-memory bridge only ever delivers the *latest* request (an
    /// older one is overwritten in place), so a client that needs several
    /// ranges at once -- e.g. the 4-pane inspector fetching the entity
    /// viewport plus the selected entity's row across every column --
    /// batches them here rather than sending N requests that would clobber
    /// one another before the host drains its queue.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_ranges: Option<Vec<InspectorCpuRequest>>,
    pub gpu: Option<InspectorGpuRequest>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct InspectorCpuRequest {
    pub archetype_id: u32,
    pub component_id: u32,
    pub row_start: usize,
    pub row_count: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct InspectorGpuRequest {
    pub buffer: String,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub cell: Option<u32>,
}

#[derive(Clone, Serialize)]
pub struct InspectorResponse {
    pub kind: &'static str,
    pub request_id: u64,
    pub cpu: Option<InspectorCpuResponse>,
    /// One [`InspectorCpuResponse`] per range in
    /// [`InspectorRequest::cpu_ranges`], in the same order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_ranges: Option<Vec<InspectorCpuResponse>>,
    pub gpu: Option<InspectorGpuResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Serialize)]
pub struct InspectorCpuResponse {
    pub archetype_id: u32,
    pub component_id: u32,
    pub row_start: usize,
    pub entities: Vec<u64>,
    pub rows_hex: Vec<String>,
    pub rows_reflected: Option<Vec<Value>>,
}

#[derive(Clone, Serialize)]
pub struct InspectorGpuResponse {
    pub buffer: String,
    pub byte_offset: u64,
    pub bytes_hex: String,
    pub cell: Option<u32>,
}

impl WorldSnapshot {
    /// Attach a serializable projection owned by SceneDB, such as GPU mirror or upload diagnostics.
    pub fn insert_snapshot_extension(&mut self, key: impl Into<String>, value: Value) {
        self.extensions.insert(key.into(), value);
    }
}

#[derive(Clone, Serialize)]
pub struct ArchetypeSnapshot {
    pub id: u32,
    pub entity_count: usize,
    /// Packed [`crate::Entity::bits`] for every live row, same order as
    /// each column's `rows_hex`.
    pub entities: Vec<u64>,
    pub columns: Vec<ArchetypeColumnSnapshot>,
}

#[derive(Clone, Serialize)]
pub struct ArchetypeColumnSnapshot {
    pub component_id: u32,
    /// `std::any::type_name::<T>()` recorded when this component type was
    /// first registered. Display only -- see [`component::type_name`].
    pub type_name: &'static str,
    pub element_size: usize,
    /// Structured, reflection-decoded value per row -- `Some` (one entry
    /// per row, same order as [`ArchetypeSnapshot::entities`]) iff this
    /// column's type is registered with `pulsar_reflection`; `None` for a
    /// type with no reflection registration, in which case `rows_hex` is
    /// the only available view of this column's contents.
    /// Total rows in this column. Metadata snapshots fill this without
    /// copying any row bytes or invoking reflection.
    pub row_count: usize,
    pub rows_reflected: Option<Vec<serde_json::Value>>,
    /// Hex-encoded raw bytes, row-major: `[row0_bytes, row1_bytes, ...]`,
    /// same order as the owning [`ArchetypeSnapshot::entities`]. Only
    /// populated when `rows_reflected` is `None` -- computing both for
    /// every row of every reflectable component (the common case for real
    /// engine components) would silently double the cost of every
    /// snapshot for no reader-visible benefit; nothing consumes raw hex
    /// once a structured decode is available. Empty (not omitted) when
    /// `rows_reflected` is `Some`, so the field always round-trips through
    /// JSON as an array rather than becoming type-dependent on the wire.
    pub rows_hex: Vec<String>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct WorldWorldTelemetryFns via (crate::boundary::api().world_telemetry_world);
    impl World {
        /// Collect a [`WorldSnapshot`] of this world's current archetypes.
        ///
        /// `O(total component bytes across all live entities)` -- copies every
        /// live column's raw bytes as hex. Intended for periodic polling by
        /// external inspector/debug tooling (e.g. once every few frames), not
        /// the hot render/simulation path.
        pub fn telemetry_snapshot(&self) -> WorldSnapshot;
        /// Metadata-only counterpart to [Self::telemetry_snapshot]. It walks
        /// archetype/column headers but never visits an ECS row, calls reflection,
        /// or performs GPU readback.
        pub fn telemetry_snapshot_metadata(&self) -> WorldSnapshot;
        /// Capture one CPU column window. The requested bounds are clamped before
        /// any row access, so this method is genuinely range-limited rather than
        /// a full snapshot followed by pruning.
        pub fn inspector_cpu_range(&self, request: &InspectorCpuRequest) -> Option<InspectorCpuResponse>;
    }
}
