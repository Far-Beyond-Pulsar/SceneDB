//! Asset GPU store (design Rev 2 §3): write-once-at-load geometry residency.
//! Unlike the per-frame scene SSBOs (`SceneGpuStore`), assets are uploaded
//! once at load and freed only on unload — no per-frame churn — so a simple
//! first-fit byte-range suballocator with free-span coalescing is sufficient.
//! The arena retains no CPU copy of geometry; it is residency-only (the asset
//! system owns the source blobs for any future re-upload).

#![allow(unused_imports)]
use crate::gpu::freelist::RangeList;
use std::sync::Arc;
use crate::gpu::BufferAccess;
use crate::gpu::BufferKey;
use crate::gpu::BufferRegistrationError;
use crate::gpu::EngineGpuContext;
use crate::gpu::GpuBufferRegistry;
use crate::gpu::MirrorMode;

/// Issue #41's "Collapse map": the documented `BufferKey`s each asset store
/// below registers under via its `register_key` method. `GeometryArena`
/// registers TWO keys (vertex + index); every other store registers one.
/// These are the ONLY well-known keys this module claims — a caller wiring
/// an asset store to a [`GpuBufferRegistry`] (typically
/// `SceneGpuStore::buffer_registry()`) uses these constants rather than
/// re-typing the string literals.
pub const GEOMETRY_VERTEX_BUFFER_KEY: BufferKey = BufferKey::of("builtin_mesh_vertex");

pub const GEOMETRY_INDEX_BUFFER_KEY: BufferKey = BufferKey::of("builtin_mesh_index");

pub const MESH_METADATA_BUFFER_KEY: BufferKey = BufferKey::of("builtin_mesh_metadata");

pub const CLUSTER_BUFFER_KEY: BufferKey = BufferKey::of("builtin_cluster");

pub const MESHLET_BUFFER_KEY: BufferKey = BufferKey::of("builtin_meshlet");

pub const MATERIAL_BUFFER_KEY: BufferKey = BufferKey::of("builtin_material");

pub const TEXTURE_STORE_KEY: BufferKey = BufferKey::of("builtin_texture");

/// Hard arena-exhaustion error (§8): surfaced to the caller, never a realloc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaError {
    Exhausted,
}

/// Global vertex + index buffers for all resident geometry (design Rev 2 §3):
/// write-once-at-load uploads, byte-range suballocated. No CPU copy is
/// retained here — residency only; the asset system owns source blobs for
/// any future re-upload (e.g. Test 14's asset half, a later task).
pub struct GeometryArena {
    #[doc(hidden)] pub vertex: wgpu::Buffer,
    #[doc(hidden)] pub vfree: RangeList,
    #[doc(hidden)] pub index: wgpu::Buffer,
    #[doc(hidden)] pub ifree: RangeList,
    /// Test 13 instrumentation (§ see `upload_count` below): one shared
    /// counter across BOTH buffers — the teardown gate only needs to know
    /// "did anything get uploaded", not which of the two buffers.
    #[doc(hidden)] pub upload_count: u64,
}

impl GeometryArena {
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex
    }

    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window. Counts BOTH `upload_vertices`
    /// and `upload_indices` calls in one shared counter (see field doc).
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GeometryArenaGpuAssetsFns via (crate::boundary::api().gpu_assets_geometryarena);
    impl GeometryArena {
        pub fn new(ctx: &EngineGpuContext, vertex_bytes: u64, index_bytes: u64) -> GeometryArena;
        /// 4-byte-aligned first-fit alloc + `write_buffer`. Returns the byte
        /// offset (the design §6.1 `vertex_offset` value). No CPU copy retained.
        pub fn upload_vertices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError>;
        /// 4-byte-aligned first-fit alloc + `write_buffer`. Returns the byte
        /// offset (the design §6.1 `index_offset` value). No CPU copy retained.
        pub fn upload_indices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError>;
        /// Asset-unload path: return a previous `upload_vertices` range to the
        /// free list (coalesced with adjacent free spans).
        pub fn free_vertices(&mut self, offset: u32, len: u32);
        /// Asset-unload path: return a previous `upload_indices` range to the
        /// free list (coalesced with adjacent free spans).
        pub fn free_indices(&mut self, offset: u32, len: u32);
        /// Issue #41 Tier-2 collapse: register both arenas as *resource* entries
        /// (not row buffers — a byte-range suballocator has no fixed-stride `T`)
        /// under [`GEOMETRY_VERTEX_BUFFER_KEY`]/[`GEOMETRY_INDEX_BUFFER_KEY`] in
        /// `registry`, so a renderer can resolve them the same way it resolves
        /// any other keyed buffer — `upload_vertices`/`upload_indices`/`free_*`
        /// stay this type's own API (module doc: "no CPU copy retained,
        /// residency-only"; the collapse doesn't change the suballocator, only
        /// makes its buffers reachable by key too).
        ///
        /// Both arenas are fixed-size (allocated once in [`Self::new`], never
        /// reallocated — only their byte RANGES are suballocated/freed, the
        /// underlying `wgpu::Buffer` identity never changes), so one call here
        /// right after construction is a complete, permanent registration; no
        /// further `sync` is ever needed for these two keys.
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}

/// C5 (§6.1): 72-byte mesh metadata record, mirrored 1:1 into the
/// mesh-configurator SSBO. Field order/offsets are load-bearing (see comment
/// column below and the const size assert) — if the size assert ever fails,
/// fix the field order/types, never insert manual padding fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, pulsar_reflection::Reflectable)]
pub struct MeshMetadata {
    pub vertex_offset: u32,          // 0
    pub index_offset: u32,           // 4
    pub index_count: u32,            // 8
    pub base_vertex: i32,            // 12
    pub material_index: u32,         // 16
    pub lod_count: u32,              // 20
    pub lod_distances: [f32; 4],     // 24
    pub local_aabb_center: [f32; 3], // 40
    pub cluster_table_offset: u32,   // 52
    pub local_aabb_extents: [f32; 3], // 56
    pub meshlet_count: u32,          // 68
}

#[doc(hidden)] pub const _: () = assert!(std::mem::size_of::<MeshMetadata>() == 72);

unsafe impl crate::page::Pod for MeshMetadata {}

/// Hard mesh-registry errors (§8): surfaced to the caller, never silently
/// coerced or retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshError {
    /// C5 XOR rule: exactly one of `{lod_count, cluster_table_offset}` must
    /// be non-zero — a traditional mesh carries an LOD distance chain, a
    /// virtualized-geometry (VG) mesh carries a cluster table, and a mesh
    /// can't be both or neither.
    XorRule,
    RegistryFull,
}

/// Flat host registry mirrored 1:1 into the mesh-configurator SSBO (design
/// Rev 2 §6.1): registry index `i` is always uploaded at byte offset `i *
/// 72` in `buf`. Append-only for M2b-α — no CPU free list (unregister is out
/// of scope here).
pub struct MeshRegistry {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub entries: Vec<MeshMetadata>,
    #[doc(hidden)] pub max_meshes: u32,
    /// Test 13 instrumentation (see `upload_count` below).
    #[doc(hidden)] pub upload_count: u64,
}

impl MeshRegistry {
    pub fn len(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Test 14 rebuild source: the CPU-authoritative copy of every entry, in
    /// registry-index order (matches the SSBO's byte layout 1:1).
    pub fn entries(&self) -> &[MeshMetadata] {
        &self.entries
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window.
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct MeshRegistryGpuAssetsFns via (crate::boundary::api().gpu_assets_meshregistry);
    impl MeshRegistry {
        pub fn new(ctx: &EngineGpuContext, max_meshes: u32) -> MeshRegistry;
        /// C5 XOR rule: exactly one of `{lod_count, cluster_table_offset}` must
        /// be non-zero (both zero and both non-zero are equally an error). On
        /// success, uploads ONLY the new 72-byte entry — never a bulk re-upload.
        pub fn register(&mut self, queue: &wgpu::Queue, m: MeshMetadata) -> Result<u32, MeshError>;
        pub fn get(&self, mesh_index: u32) -> &MeshMetadata;
        /// Test 14 (C0 companion gate): bulk re-upload every entry from the
        /// CPU-authoritative `entries` copy — device-loss re-materialization,
        /// same shape as `SceneGpuStore::rebuild`. No-op on an empty registry
        /// (`write_buffer` with a zero-length slice is fine, but skip the call).
        /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
        /// can be incremented — the CPU-authoritative `entries` are read-only
        /// here, same as before.
        pub fn rebuild(&mut self, queue: &wgpu::Queue);
        /// Issue #41 Tier-2 collapse: register this registry's buffer as a row
        /// buffer of [`MeshMetadata`] under [`MESH_METADATA_BUFFER_KEY`] in
        /// `registry`, reachable by key alongside the store's own `#[gpu]`
        /// columns — `register`/`get`/`entries`/`rebuild` stay this type's own
        /// CPU-side API (issue #41: "Their CPU-side APIs... stay, but they go
        /// through the same transport"). `MirrorMode::Once` reflects this
        /// registry's real write pattern: entries are appended at load and never
        /// mutated in place. Fixed-capacity, allocated once in [`Self::new`] and
        /// never reallocated — one call here is a complete, permanent
        /// registration.
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}

/// C5 (§6.1): 48-byte cluster DAG node record for virtual-geometry meshes,
/// mirrored 1:1 into the cluster-table SSBO. Field order/offsets are
/// load-bearing — if the size assert ever fails, fix the field order/types,
/// never insert manual padding fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, pulsar_reflection::Reflectable)]
pub struct ClusterNode {
    pub meshlet_offset: u32,      // 0
    pub meshlet_count: u32,       // 4
    pub parent_error: f32,        // 8
    pub self_error: f32,          // 12  invariant: self_error < parent_error
    pub group_id: u32,            // 16
    pub child_offset: u32,        // 20
    pub child_count: u32,         // 24
    pub padding: u32,             // 28  must be 0
    pub bounding_sphere: [f32; 4],// 32  xyz center, w radius
}

#[doc(hidden)] pub const _: () = assert!(std::mem::size_of::<ClusterNode>() == 48);

unsafe impl crate::page::Pod for ClusterNode {}

/// Hard cluster-buffer errors (§8): surfaced to the caller, never silently
/// coerced or retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterError {
    /// Cluster DAG invariant: self_error must be strictly less than parent_error.
    ErrorMonotonicity,
    /// Cluster node's padding field must be exactly 0.
    PaddingNonZero,
    /// Buffer capacity exhausted (no more nodes can fit).
    BufferFull,
}

/// Flat host buffer mirrored 1:1 into the cluster-table SSBO (design Rev 2
/// §6.1): cluster offset `i` is always uploaded at byte offset `i * 48` in
/// `buf`. Append-only for M2b-α — no CPU free list (unregister is out of
/// scope here). Node 0 is reserved (see `new`): `cluster_table_offset == 0`
/// means "no table" under the C5 XOR rule, so real tables start at 1.
pub struct ClusterBuffer {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub nodes: Vec<ClusterNode>,
    #[doc(hidden)] pub max_nodes: u32,
    /// Test 13 instrumentation (see `upload_count` below). Starts at 1, not
    /// 0: `new` itself performs one `write_buffer` (the reserved sentinel
    /// node), which is a real upload and must be counted like any other.
    #[doc(hidden)] pub upload_count: u64,
}

impl ClusterBuffer {
    pub fn len(&self) -> u32 {
        self.nodes.len() as u32
    }

    /// Test 14 rebuild source: the CPU-authoritative copy of every node, in
    /// cluster-offset order (matches the SSBO's byte layout 1:1).
    pub fn nodes(&self) -> &[ClusterNode] {
        &self.nodes
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window.
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ClusterBufferGpuAssetsFns via (crate::boundary::api().gpu_assets_clusterbuffer);
    impl ClusterBuffer {
        /// `max_nodes` includes the reserved sentinel node at index 0 (see
        /// below) — a buffer meant to hold N real appended nodes must be sized
        /// `max_nodes = N + 1`.
        pub fn new(ctx: &EngineGpuContext, max_nodes: u32) -> ClusterBuffer;
        /// Appends a mesh's DAG nodes; returns the starting node offset (the C5
        /// cluster_table_offset unit). Validates self_error < parent_error and
        /// padding == 0 for EVERY node BEFORE reserving space (a rejected batch
        /// must not consume offsets). Checks capacity (BufferFull), then writes
        /// the batch at `node_offset as u64 * 48` and returns the starting offset.
        pub fn append(&mut self, queue: &wgpu::Queue, nodes: &[ClusterNode]) -> Result<u32, ClusterError>;
        pub fn get(&self, node_index: u32) -> &ClusterNode;
        /// Test 14 (C0 companion gate): bulk re-upload every node from the
        /// CPU-authoritative `nodes` copy — device-loss re-materialization,
        /// same shape as `SceneGpuStore::rebuild`. No-op on an empty buffer
        /// (`write_buffer` with a zero-length slice is fine, but skip the call).
        /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
        /// can be incremented — the CPU-authoritative `nodes` are read-only
        /// here, same as before. (`nodes` is never actually empty in practice —
        /// the reserved sentinel from `new` always occupies index 0 — but the
        /// guard is kept for symmetry with the other stores' `rebuild`.)
        pub fn rebuild(&mut self, queue: &wgpu::Queue);
        /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
        /// [`ClusterNode`] under [`CLUSTER_BUFFER_KEY`] in `registry` — see
        /// [`MeshRegistry::register_key`]'s doc for the shared rationale
        /// (`append`/`get`/`nodes`/`rebuild` stay this type's own API;
        /// `MirrorMode::Once` matches the append-only write pattern; fixed
        /// capacity, one call here is a complete, permanent registration).
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}

/// C5 amendment (M3-α, design Rev 2 §2 + Rev 2.4 punch-list R12): 32-byte
/// meshlet record, mirrored 1:1 into the meshlet SSBO. Spec §19 fixes the
/// size and contents only ("32 B/meshlet beside ClusterBuffer") — this
/// layout (field order/offsets) is the R12 amendment itself. Field
/// order/offsets are load-bearing (see the comment column below and the
/// const size assert) — if the size assert ever fails, fix the field
/// order/types, never insert manual padding fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, pulsar_reflection::Reflectable)]
pub struct MeshletEntry {
    pub sphere_x: f32,      // 0   bounding sphere center
    pub sphere_y: f32,      // 4
    pub sphere_z: f32,      // 8
    pub sphere_radius: f32, // 12
    /// 16 — packed normal-cone (§17.2 backface test): bits 0..8 axis.x
    /// (i8 snorm), bits 8..16 axis.y (i8 snorm), bits 16..24 axis.z (i8
    /// snorm), bits 24..32 sin(cutoff-angle φ) (i8 snorm). The backface test
    /// unpacks all four snorm lanes and rejects a meshlet whose cone faces
    /// away from the viewer beyond the cutoff — see §17.2.
    pub cone_packed: u32,
    /// 20 — element offset into the geometry index buffer (the meshlet-local
    /// triangle indices' base; NOT a byte offset).
    pub data_offset: u32,
    /// 24 — packed triangle/vertex counts: bits 0..8 vertex_count (u8),
    /// bits 8..16 triangle_count (u8), bits 16..32 reserved (u16, must be 0).
    pub counts_packed: u32,
    pub reserved: u32, // 28 — must be 0
}

#[doc(hidden)] pub const _: () = assert!(std::mem::size_of::<MeshletEntry>() == 32);

unsafe impl crate::page::Pod for MeshletEntry {}

/// Hard meshlet-buffer errors (§8): surfaced to the caller, never silently
/// coerced or retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshletError {
    /// `sphere_radius` must be strictly greater than 0.0 (NaN-rejecting
    /// `!(r > 0.0)` form — mirrors the M2b-α T8/ClusterBuffer lesson: IEEE-754
    /// makes every comparison with NaN false, so a naive `r > 0.0` check
    /// would silently ACCEPT `r == NaN` if written as `!(r <= 0.0)`; the
    /// `!(r > 0.0)` form used here routes NaN to the rejecting branch too).
    InvalidRadius,
    /// `MeshletEntry::reserved` must be exactly 0.
    ReservedNonZero,
    /// `counts_packed`'s reserved u16 (bits 16..32) must be exactly 0.
    CountsReservedNonZero,
    /// `counts_packed`'s vertex_count or triangle_count (bits 0..8, 8..16)
    /// is zero — every meshlet must carry at least one vertex and triangle.
    /// (No explicit ≤255 check: both fields are packed `u8` lanes, so any
    /// value already fits in `0..=255` by construction — validating an
    /// already-packed integer's upper bound would be vacuous.)
    EmptyCounts,
    /// Buffer capacity exhausted (no more entries can fit).
    BufferFull,
}

/// Flat host buffer mirrored 1:1 into the meshlet SSBO (design Rev 2 §2,
/// C5/R12): meshlet offset `i` is always uploaded at byte offset `i * 32` in
/// `buf`. Append-only for M3-α — no CPU free list (unregister is out of
/// scope here). Mirrors `ClusterBuffer` exactly (see its doc for the shared
/// shape rationale) — EXCEPT the reserved entry 0: clusters reserve node 0
/// because `MeshMetadata.cluster_table_offset == 0` doubles as the no-table
/// sentinel (C5), but "no meshlets" is signaled by a COUNT of zero
/// (`ClusterNode.meshlet_count` / `MeshMetadata.meshlet_count`), never by
/// offset overload, so meshlet entry 0 is an ordinary, allocatable record.
pub struct MeshletBuffer {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub entries: Vec<MeshletEntry>,
    #[doc(hidden)] pub max_entries: u32,
    /// Test 13 instrumentation (see `upload_count` below). Unlike
    /// `ClusterBuffer`, `new` performs no sentinel write here (module doc:
    /// meshlet entry 0 is an ordinary allocatable record), so this starts
    /// at 0.
    #[doc(hidden)] pub upload_count: u64,
}

impl MeshletBuffer {
    pub fn len(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Test 14 rebuild source: the CPU-authoritative copy of every entry, in
    /// meshlet-offset order (matches the SSBO's byte layout 1:1).
    pub fn entries(&self) -> &[MeshletEntry] {
        &self.entries
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window.
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct MeshletBufferGpuAssetsFns via (crate::boundary::api().gpu_assets_meshletbuffer);
    impl MeshletBuffer {
        pub fn new(ctx: &EngineGpuContext, max_entries: u32) -> MeshletBuffer;
        /// Appends a batch of meshlet entries; returns the starting entry offset
        /// (the C5 meshlet-offset unit, `ClusterNode::meshlet_offset`'s index
        /// space). Validates EVERY entry (radius, reserved fields, nonzero
        /// counts) BEFORE reserving space (a rejected batch must not consume
        /// offsets). Checks capacity (`BufferFull`), then writes the batch at
        /// `entry_offset as u64 * 32` and returns the starting offset.
        pub fn append(&mut self, queue: &wgpu::Queue, entries: &[MeshletEntry]) -> Result<u32, MeshletError>;
        pub fn get(&self, entry_index: u32) -> &MeshletEntry;
        /// Test 14 (C0 companion gate): bulk re-upload every entry from the
        /// CPU-authoritative `entries` copy — device-loss re-materialization,
        /// same shape as `ClusterBuffer::rebuild`. No-op on an empty buffer
        /// (`write_buffer` with a zero-length slice is fine, but skip the call).
        /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
        /// can be incremented — the CPU-authoritative `entries` are read-only
        /// here, same as before.
        pub fn rebuild(&mut self, queue: &wgpu::Queue);
        /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
        /// [`MeshletEntry`] under [`MESHLET_BUFFER_KEY`] in `registry` — see
        /// [`MeshRegistry::register_key`]'s doc for the shared rationale.
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}

/// C5 (§10.1, Rev 2.4 R8 — approved 2026-07-16): 64-byte material registry
/// row, mirrored 1:1 into the global material-registry SSBO. Field
/// order/offsets are load-bearing (see the comment column below and the
/// const size assert) — if the size assert ever fails, fix the field
/// order/types, never insert manual padding fields. Supersedes the 32-byte
/// placeholder stride `SceneGpuStore` carried through M2b-α/M3-α T1-T10
/// (design Rev 2 §11 R8: PBR params + bindless texture indices + a
/// Radiant-graph reference do not fit in 32 B — the row had to be
/// renegotiated at spec level before this writer could be coded).
///
/// **Sentinels.** `tex_albedo`/`tex_normal`/`tex_metallic_roughness`/
/// `tex_emissive` use `0xFFFF_FFFF` for "no texture bound" (the project-wide
/// null sentinel) — shaders binding an unbound slot receive the bind-array
/// default texture, a failure that is visible, never undefined.
/// `radiant_graph_index == 0xFFFF_FFFF` selects the default PBR template (no
/// custom graph).
///
/// **Flags** (bits 4-31 reserved, must be zero): bit 0 double-sided, bit 1
/// alpha blend, bit 2 alpha test (against `alpha_cutoff`), bit 3 has normal
/// map.
///
/// `emissive_intensity` is a nits-scale HDR multiplier over the linear
/// `emissive_r`/`emissive_g`/`emissive_b` triple — the whole emissive block
/// stays full-precision `f32` (packing it, like `base_color`, would clamp
/// emissive to LDR).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, pulsar_reflection::Reflectable)]
pub struct MaterialRow {
    pub base_color: u32,             // 0  RGBA8-unorm packed base color factor (linear)
    pub metallic: f32,               // 4  metallic factor ∈ [0, 1]
    pub roughness: f32,              // 8  perceptual roughness factor ∈ [0, 1]
    pub normal_scale: f32,           // 12 normal-map strength multiplier (1.0 = authored)
    pub emissive_r: f32,             // 16 emissive color, red (linear)
    pub emissive_g: f32,             // 20 emissive color, green (linear)
    pub emissive_b: f32,             // 24 emissive color, blue (linear)
    pub emissive_intensity: f32,     // 28 HDR emissive multiplier (nits-scale scalar)
    pub tex_albedo: u32,             // 32 bindless slot: albedo/base-color map
    pub tex_normal: u32,             // 36 bindless slot: tangent-space normal map
    pub tex_metallic_roughness: u32, // 40 bindless slot: metallic-roughness (ORM) map
    pub tex_emissive: u32,           // 44 bindless slot: emissive map
    pub radiant_graph_index: u32,    // 48 index into the engine's Radiant shader-graph registry
    pub flags: u32,                  // 52 feature bits 0-3 (see above), 4-31 reserved (must be 0)
    pub alpha_cutoff: f32,           // 56 alpha-test threshold ∈ [0, 1] (meaningful when flags bit 2 set)
    pub reserved: u32,               // 60 must be zero
}

#[doc(hidden)] pub const _: () = assert!(std::mem::size_of::<MaterialRow>() == 64);

unsafe impl crate::page::Pod for MaterialRow {}

/// Hard material-registry errors (§8): surfaced to the caller, never
/// silently coerced or retried. Mirrors `MeshError`'s naming (T7 pattern).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialError {
    /// `metallic` is outside [0, 1] — NaN-rejecting `!(x >= 0.0 && x <= 1.0)`
    /// form (R8's validation rule): IEEE-754 makes every comparison with NaN
    /// false, so a naive range check written the other way round could
    /// silently accept a NaN metallic factor.
    InvalidMetallic,
    /// `roughness` is outside [0, 1] (same NaN-rejecting form as `metallic`).
    InvalidRoughness,
    /// `alpha_cutoff` is outside [0, 1] (same NaN-rejecting form).
    InvalidAlphaCutoff,
    /// `MaterialRow::reserved` must be exactly 0 (R8's must-be-zero anchor
    /// for registration-time validation, mirroring the `ClusterNode`/
    /// `MeshletEntry` padding discipline).
    ReservedNonZero,
    /// `MaterialRow::flags` bits 4-31 (reserved) must be exactly 0.
    FlagsReservedNonZero,
    RegistryFull,
}

/// Flat host registry mirrored 1:1 into the material-registry SSBO (Rev 2.4
/// R8, §10.1): registry index `i` is always uploaded at byte offset `i * 64`
/// in `buf`. Append-only for M3-α — no CPU free list (unregister is out of
/// scope here). Mirrors `MeshRegistry` exactly (T7 pattern: `new`/
/// `register`/`get`/`len`/`entries`/`rebuild`/`buffer`/`upload_count`).
///
/// This registry OWNS its buffer, standalone — same shape as
/// `MeshRegistry`/`ClusterBuffer`/`MeshletBuffer`/`TextureStore`, none of
/// which live inside `SceneGpuStore` either: material rows are write-once-
/// ish load-time content, not per-frame scene state. This retires
/// `SceneGpuStore`'s 32-byte material placeholder (the `material` buffer
/// field, its `max_materials` config knob, and the `material_buffer()`
/// accessor — all removed in this same commit): that placeholder predated
/// R8's 64-byte row and was never written to by anything, so keeping it
/// alongside this registry would leave two unrelated, inconsistently-sized
/// "material buffer" concepts in the crate. One clear owner per buffer
/// (Ownership Law, CONTRACTS C0).
pub struct MaterialRegistry {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub entries: Vec<MaterialRow>,
    #[doc(hidden)] pub max_materials: u32,
    /// Test 13 instrumentation (see `upload_count` below).
    #[doc(hidden)] pub upload_count: u64,
}

impl MaterialRegistry {
    pub fn len(&self) -> u32 {
        self.entries.len() as u32
    }

    /// Test 14 rebuild source: the CPU-authoritative copy of every entry, in
    /// registry-index order (matches the SSBO's byte layout 1:1).
    pub fn entries(&self) -> &[MaterialRow] {
        &self.entries
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window.
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct MaterialRegistryGpuAssetsFns via (crate::boundary::api().gpu_assets_materialregistry);
    impl MaterialRegistry {
        pub fn new(ctx: &EngineGpuContext, max_materials: u32) -> MaterialRegistry;
        /// R8 validation: `metallic`, `roughness`, `alpha_cutoff` ∈ [0, 1]
        /// (NaN-rejecting form) and `reserved == 0` and `flags` bits 4-31 zero.
        /// On success, uploads ONLY the new 64-byte entry — never a bulk
        /// re-upload.
        pub fn register(&mut self, queue: &wgpu::Queue, m: MaterialRow) -> Result<u32, MaterialError>;
        pub fn get(&self, material_index: u32) -> &MaterialRow;
        /// Test 14 (C0 companion gate): bulk re-upload every entry from the
        /// CPU-authoritative `entries` copy — device-loss re-materialization,
        /// same shape as `MeshRegistry::rebuild`. No-op on an empty registry
        /// (`write_buffer` with a zero-length slice is fine, but skip the call).
        /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
        /// can be incremented — the CPU-authoritative `entries` are read-only
        /// here, same as before.
        pub fn rebuild(&mut self, queue: &wgpu::Queue);
        /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
        /// [`MaterialRow`] under [`MATERIAL_BUFFER_KEY`] in `registry` — see
        /// [`MeshRegistry::register_key`]'s doc for the shared rationale. A
        /// `#[gpu(buffer = "builtin_material", mirror = Once)]` component field
        /// declaring the SAME key lands in this exact physical buffer (issue
        /// #41's worked `MaterialComponent` example) — `GpuBufferRegistry`'s
        /// element/stride/access/mode validation at registration is what makes
        /// that safe rather than a silent alias.
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}

/// Bindless texture slot ceiling (spec §10 G4 / recon ceiling). `TextureStore`
/// asserts `max_slots <= MAX_TEXTURE_SLOTS` in `new`.
pub const MAX_TEXTURE_SLOTS: u32 = 16384;

/// Hard texture-store errors (§8): surfaced to the caller, never silently
/// coerced or retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureError {
    /// The slot table is at `max_slots` capacity and the free list (recycled
    /// via `unregister`) is empty — no slot available (spec §10 G4 bindless
    /// ceiling).
    SlotsExhausted,
    /// `slot` is within the allocated range but currently holds no texture
    /// (already unregistered).
    SlotVacant,
    /// `slot` was never allocated (`>= slot_count()`).
    SlotOutOfRange,
    /// [`TextureStore::register_mips`] was given a different number of mip
    /// levels than the descriptor declares.
    MipCountMismatch,
    /// [`TextureStore::register_mips`] was given a level whose byte length is
    /// not `blocks wide x blocks high x block size` for its extent and format.
    MipSizeMismatch,
}

/// Where a staged upload reads its texels from: the levels of a texture, in
/// the layout [`TextureStore::register_mips`] takes (tightly packed rows of
/// blocks). Held by the upload until it is whole, so it must outlive the call
/// that staged it.
pub trait MipSource: Send + Sync {
    /// How many levels there are; the descriptor's `mip_level_count`.
    fn level_count(&self) -> u32;
    /// Level `level`'s bytes.
    fn level(&self, level: u32) -> &[u8];
}

/// What one [`TextureStore::advance_uploads`] call may write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadBudget {
    /// Bytes handed to the queue. The call always writes one band, so 0 still
    /// makes progress.
    pub bytes: usize,
    /// Wall time after which no further band starts.
    pub time: Option<std::time::Duration>,
}

/// What an [`TextureStore::advance_uploads`] call did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadReport {
    /// Bytes written.
    pub bytes: usize,
    /// Textures that became whole.
    pub finished: usize,
    /// Staged uploads still waiting.
    pub waiting: usize,
}

/// Ranks a staged upload by the key it was staged with: lower is written first.
pub type UploadPriorityFn<'a> = dyn Fn(u128) -> f32 + 'a;

/// A texture being written in bands.
#[doc(hidden)] pub struct StagedUpload {
    #[doc(hidden)] pub slot: u32,
    #[doc(hidden)] pub key: u128,
    #[doc(hidden)] pub texture: wgpu::Texture,
    #[doc(hidden)] pub source: Arc<dyn MipSource>,
    /// Per level: the physical extent, bytes per row of blocks, rows of blocks.
    #[doc(hidden)] pub layouts: Vec<(wgpu::Extent3d, u32, u32)>,
    #[doc(hidden)] pub level: u32,
    #[doc(hidden)] pub row: u32,
    #[doc(hidden)] pub total: u64,
    #[doc(hidden)] pub written: u64,
    /// Levels below this are written band by band; the levels from it on are
    /// copied from the base texture (`copy`), on the GPU.
    #[doc(hidden)] pub end_level: u32,
    /// The copy from the base texture, encoded when the upload was staged and
    /// submitted once, before the first band.
    #[doc(hidden)] pub copy: Option<wgpu::CommandBuffer>,
    #[doc(hidden)] pub on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>,
}

/// A staged upload that became whole. It already is in its slot; what is left
/// is its completion callback, which must not run under the store's lock
/// (the callback takes the shared-texture table's lock, which is taken
/// before the store's everywhere else). [`TextureStore::take_completed`]
/// hands these out; [`CompletedUpload::run`] runs the callback.
pub struct CompletedUpload {
    #[doc(hidden)] pub slot: u32,
    #[doc(hidden)] pub texture: wgpu::Texture,
    #[doc(hidden)] pub on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>,
}

impl CompletedUpload {
    /// The slot the texture is in.
    pub fn slot(&self) -> u32 {
        self.slot
    }

    /// Runs the completion callback. Call it with no store lock held.
    pub fn run(mut self) {
        if let Some(on_complete) = self.on_complete.take() {
            on_complete(&self.texture);
        }
    }

    /// Gives the completion up without running it.
    #[doc(hidden)]
    pub fn cancel(mut self) {
        self.on_complete = None;
    }
}

impl Drop for CompletedUpload {
    /// A completion nobody ran means a texture that is in its slot but never
    /// became shareable on its device: say so, loudly.
    fn drop(&mut self) {
        if self.on_complete.is_some() {
            eprintln!(
                "scenedb: the finished upload of texture slot {} was dropped without running \
                 its completion; after TextureStore::advance_uploads call take_completed and \
                 run every CompletedUpload (World::advance_texture_uploads and \
                 shared_textures::advance do)",
                self.slot
            );
        }
    }
}

/// SceneDB-owned bindless texture residency (Ownership Law, CONTRACTS C0,
/// spec §10 G4): SceneDB owns ALL scene data GPU-side. This store holds the
/// `wgpu::Texture` objects themselves — not views — so they survive renderer
/// teardown (Test 13); Helio only ever builds VIEWS from `texture(slot)`.
/// Slot ids recycle LIFO on `unregister`, same shape as the crate's other
/// slot-recycling stores.
pub struct TextureStore {
    #[doc(hidden)] pub textures: Vec<Option<wgpu::Texture>>,
    #[doc(hidden)] pub free: Vec<u32>,
    #[doc(hidden)] pub next: u32,
    #[doc(hidden)] pub max_slots: u32,
    /// Slots from 0 that are never allocated ([`Self::with_reserved_slots`]).
    #[doc(hidden)] pub reserved: u32,
    #[doc(hidden)] pub upload_count: u64,
    /// Uploads written a band at a time ([`Self::register_mips_staged`]).
    #[doc(hidden)] pub staged: Vec<StagedUpload>,
    /// Bytes per nanosecond a band has been written at (a moving average; 0 =
    /// not measured yet): what turns a time budget into a size for the next band.
    #[doc(hidden)] pub upload_rate: f64,
    /// Uploads that became whole and whose callbacks have not run
    /// ([`Self::take_completed`]).
    #[doc(hidden)] pub completed: Vec<CompletedUpload>,
}

impl Drop for TextureStore {
    fn drop(&mut self) {
        // A store going away has nothing to publish its finished uploads to.
        for done in &mut self.completed {
            done.on_complete = None;
        }
    }
}

impl TextureStore {
    /// Whether staged uploads are waiting.
    pub fn has_staged_uploads(&self) -> bool {
        !self.staged.is_empty()
    }

    /// Whether finished uploads wait for their completion to be taken
    /// ([`Self::take_completed`]).
    pub fn has_completed_uploads(&self) -> bool {
        !self.completed.is_empty()
    }

    /// The bindless slot table's current extent (one past the highest slot
    /// id ever allocated) — the size Helio's bindless array must cover, not
    /// the count of currently-occupied slots (recycled/vacant slots leave
    /// holes within this range).
    pub fn slot_count(&self) -> u32 {
        self.next
    }

    /// Test 13 instrumentation: the teardown gate asserts these do not move
    /// across the renderer drop/rebind window. Total `register` uploads
    /// performed, ever (not decremented by `unregister`).
    #[doc(hidden)]
    pub fn upload_count(&self) -> u64 {
        self.upload_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TextureStoreGpuAssetsFns via (crate::boundary::api().gpu_assets_texturestore);
    impl TextureStore {
        /// `max_slots` must not exceed [`MAX_TEXTURE_SLOTS`] (spec §10 G4
        /// bindless ceiling) — asserted here, not softly clamped.
        pub fn new(max_slots: u32) -> TextureStore;
        /// A store whose first `reserved` slots are never handed out: they hold no
        /// texture (`texture(slot)` is `None`, `unregister` refuses them) but count
        /// in [`Self::slot_count`], so a bindless table covering the store covers
        /// them. A reader binds its own fallback view at a reserved slot and maps
        /// "no texture" to it (Helio: `helio_core::TEXTURE_TABLE_RESERVED_SLOTS`).
        /// `reserved` must not exceed `max_slots`.
        pub fn with_reserved_slots(max_slots: u32, reserved: u32) -> TextureStore;
        /// Allocates a slot (LIFO free-list reuse, else the next fresh index;
        /// `SlotsExhausted` once `max_slots` is reached with nothing to recycle),
        /// creates the `wgpu::Texture` from `desc`, and uploads `data` at mip 0
        /// via `queue.write_texture` with a tightly-packed layout derived from
        /// `desc` (`bytes_per_row = format.block_copy_size(None) * size.width`;
        /// single-mip M3-α scope — mip chains ride to the asset pipeline; only
        /// uncompressed (1×1 block) formats are supported here — see the
        /// `block_dimensions() == (1, 1)` guard below. Block-compressed formats
        /// (BC/ETC2/ASTC) need `ceil(width / block_width)` row arithmetic, not
        /// the plain `width` multiply used here, so they are out of scope until
        /// a later task adds it.
        ///
        /// Owns the resulting `wgpu::Texture` (C0/§10 G4 — Test 13: textures
        /// survive renderer teardown). Caller retains source data for
        /// device-loss re-registration (Test 14; this store is residency only).
        pub fn register(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, data: &[u8]) -> Result<u32, TextureError>;
        /// Like [`Self::register`], for a texture with a mip chain and/or a
        /// block-compressed format (BC, ETC2, ASTC).
        ///
        /// `mips[i]` is the bytes of level `i`, tightly packed rows of blocks (a
        /// texel for an uncompressed format): `ceil(width_i / block_width)` blocks
        /// per row, `ceil(height_i / block_height)` rows, each block
        /// `format.block_copy_size` bytes. Its length is checked against that, and
        /// the count of levels against `desc.mip_level_count`, before a slot is
        /// taken, so a bad call costs nothing.
        ///
        /// For a compressed format the device must have been created with the
        /// matching feature (`TEXTURE_COMPRESSION_BC` and so on), and the level 0
        /// extent must be a multiple of the block size: both are wgpu rules, and
        /// wgpu reports them when the texture is created. Smaller levels round up
        /// to whole blocks.
        pub fn register_mips(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, mips: &[&[u8]]) -> Result<u32, TextureError>;
        /// Start uploading `source` as a texture described by `desc` without
        /// copying it now. With `replace: Some(slot)` the texture swaps into that
        /// slot once complete (the slot keeps its current texture until then);
        /// otherwise a slot is taken, vacant (`texture(slot)` is `None`) until the
        /// upload completes. A staged upload already waiting for the slot is
        /// replaced. `priority` orders waiting uploads (lowest first; see
        /// [`UploadPriorityFn`]); `on_complete` runs when the texture is whole, from
        /// [`CompletedUpload::run`] after [`Self::take_completed`].
        ///
        /// The same checks as [`Self::register_mips`] run before any slot is taken.
        ///
        /// `base` is a whole texture of the same image over a different range of
        /// levels, and its offset: level `n` of the new texture is level `n - offset`
        /// of the base (a positive offset grows the range finer, a negative one
        /// trims it). The levels both cover are copied GPU to GPU, in one command
        /// buffer encoded now and submitted before the first band; only the levels
        /// the base lacks are written from `source` (levels the base covers are not
        /// read from it). A base that cannot be copied (no `COPY_SRC`, another
        /// format, extents that disagree, levels at the small end it lacks) is
        /// ignored and everything is written. Textures made here carry `COPY_SRC`
        /// and `COPY_DST` in addition to the descriptor's usage, so they can be a
        /// base. `on_complete` runs from [`CompletedUpload::run`], not under the lock.
        pub fn register_mips_staged(&mut self, device: &wgpu::Device, desc: &wgpu::TextureDescriptor<'_>, source: Arc<dyn MipSource>, replace: Option<u32>, key: u128, on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>, base: Option<(wgpu::Texture, i32)>) -> Result<u32, TextureError>;
        /// A whole texture over `desc`'s levels, made and written before the call
        /// returns, touching no store: the CPU-heavy half of an in-place change of
        /// a slot's texture, so no lock need be held while it runs. `base` is as
        /// for [`Self::register_mips_staged`]. Install the result with
        /// [`Self::replace`] or [`Self::register_shared`].
        pub fn make_mips(device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, source: &dyn MipSource, base: Option<(wgpu::Texture, i32)>) -> Result<wgpu::Texture, TextureError>;
        /// Puts `texture` into the already allocated `slot`, which stays the same
        /// slot: rows holding its id keep reading the slot, now the new texture.
        /// The slot's old texture is dropped by the store (a reader holding a
        /// clone keeps it alive), and an upload staged for the slot, or finished
        /// but not yet taken, is cancelled. `SlotOutOfRange` if `slot` was never
        /// allocated, `SlotVacant` for a reserved slot. This is the contract
        /// in-place changes build on; it does not depend on the free list's order.
        pub fn replace(&mut self, slot: u32, texture: wgpu::Texture) -> Result<(), TextureError>;
        /// Drops `slot`'s texture and any upload staged for it, and keeps the
        /// slot allocated: [`Self::texture`] is `None`, so rows holding its id read
        /// the reader's fallback, and no other texture can be given the id. Unlike
        /// [`Self::unregister`], which returns the id for reuse. Vacating a vacant
        /// slot is fine. `SlotOutOfRange` if never allocated, `SlotVacant` for a
        /// reserved slot.
        pub fn vacate(&mut self, slot: u32) -> Result<(), TextureError>;
        /// Bytes of the staged upload for `slot` already written; `None` if none
        /// is staged. Zero means no band has been written yet.
        pub fn staged_written(&self, slot: u32) -> Option<u64>;
        /// Uploads that became whole since the last call, to be run with no lock
        /// held ([`CompletedUpload::run`]). [`Self::advance_uploads`] only collects
        /// them. `World::advance_texture_uploads` and
        /// `shared_textures::advance` do both.
        pub fn take_completed(&mut self) -> Vec<CompletedUpload>;
        /// What `texture` takes in video memory: its levels' blocks, tightly packed.
        pub fn bytes_of(texture: &wgpu::Texture) -> u64;
        /// The keys the waiting uploads were staged with.
        pub fn staged_keys(&self) -> Vec<u128>;
        /// How many staged uploads wait, and the bytes they still have to write.
        pub fn staged_backlog(&self) -> (usize, u64);
        /// Write staged uploads, most urgent first, until `budget` is spent; each
        /// finished texture takes its slot. Always writes at least one band, so a
        /// zero budget still makes progress. `priority` ranks a waiting upload by
        /// the key it was staged with (lower is more urgent); `None` keeps the
        /// order they were staged in. A finished texture is in its slot when this
        /// returns, but its `on_complete` has not run: [`Self::take_completed`].
        pub fn advance_uploads(&mut self, queue: &wgpu::Queue, budget: UploadBudget, priority: Option<&UploadPriorityFn<'_>>) -> UploadReport;
        /// Gives an *existing* texture a slot in this store, with no upload.
        ///
        /// A texture is a device resource, not a scene resource: scenes on the
        /// same device (two viewports of one level) can show the same image from
        /// one GPU allocation. `wgpu::Texture` is reference-counted, so the store
        /// holds a clone and the memory is freed when the last store (and the
        /// caller's cache) lets go. The caller is responsible for `texture` being
        /// from this store's device and suitable for the bindless array
        /// (`TEXTURE_BINDING`); nothing here checks either.
        pub fn register_shared(&mut self, texture: wgpu::Texture) -> Result<u32, TextureError>;
        /// Drops `slot`'s texture and returns the slot id to the LIFO free list
        /// (the next `register` call recycles it first). `SlotOutOfRange` if
        /// `slot` was never allocated; `SlotVacant` if it was already freed.
        pub fn unregister(&mut self, slot: u32) -> Result<(), TextureError>;
        /// Helio builds VIEWS from these — the store never hands out a view
        /// itself (C0/§10 G4: SceneDB owns the texture, not the render-side use
        /// of it).
        pub fn texture(&self, slot: u32) -> Option<&wgpu::Texture>;
        /// Issue #41 Tier-2 collapse: reserve [`TEXTURE_STORE_KEY`] in
        /// `registry` as a *texture array* ([`GpuBufferRegistry::register_texture_array`])
        /// — a bind-group array of `wgpu::Texture`s has no single `wgpu::Buffer`
        /// to hand back, so this only reserves the key's namespace (blocking a
        /// row buffer or byte-range resource from ever claiming
        /// `"builtin_texture"`) and records the current slot extent. Texture
        /// access itself stays entirely through this store's own API
        /// ([`Self::texture`]) — see issue #41's "What legitimately stays
        /// bespoke" section and [`GpuBufferRegistry::register_texture_array`]'s
        /// doc.
        ///
        /// Unlike the fixed-capacity asset stores above, [`Self::slot_count`]
        /// can grow after this call (each [`Self::register`] past the current
        /// high-water mark advances it) — call this again whenever the recorded
        /// capacity should reflect a new high-water mark; it is a cheap,
        /// idempotent-on-no-growth re-registration
        /// ([`GpuBufferRegistry::register_texture_array`] handles the update).
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}
