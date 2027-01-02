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

#[doc(hidden)] const _: () = assert!(std::mem::size_of::<MeshMetadata>() == 72);

// SAFETY: only integers, floats and float arrays, so all-zero bytes are a value; `Copy`, no `Drop`.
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
    #[expect(clippy::len_without_is_empty, reason = "len counts the slots given out; nothing asks whether there are none")]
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

#[doc(hidden)] const _: () = assert!(std::mem::size_of::<ClusterNode>() == 48);

// SAFETY: only integers, floats and float arrays, so all-zero bytes are a value; `Copy`, no `Drop`.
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
    #[expect(clippy::len_without_is_empty, reason = "len counts the slots given out; nothing asks whether there are none")]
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

#[doc(hidden)] const _: () = assert!(std::mem::size_of::<MeshletEntry>() == 32);

// SAFETY: only integers and floats, so all-zero bytes are a value; `Copy`, no `Drop`.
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
    #[expect(clippy::len_without_is_empty, reason = "len counts the slots given out; nothing asks whether there are none")]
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

#[doc(hidden)] const _: () = assert!(std::mem::size_of::<MaterialRow>() == 64);

// SAFETY: only integers and floats, so all-zero bytes are a value; `Copy`, no `Drop`.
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
    #[expect(clippy::len_without_is_empty, reason = "len counts the slots given out; nothing asks whether there are none")]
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

/// The physical table's ceiling (spec §10 G4 / recon ceiling). `TextureStore`
/// asserts `max_slots <= MAX_TEXTURE_SLOTS` in `new`. It bounds the *bound*
/// textures only; the ids rows hold are bounded by [`MAX_TEXTURE_IDS`].
pub const MAX_TEXTURE_SLOTS: u32 = 16384;

pub use crate::gpu::texture_entry::MAX_TEXTURE_IDS;

/// How many [`TextureStore::advance_uploads`] calls an id waits after its release
/// before it can be handed out again, unless the owner says otherwise
/// ([`TextureStore::set_id_quarantine`]). The owner sets it above the depth of
/// its feedback readback ring, so a word written for the old texture is read
/// before the id names another.
pub const DEFAULT_ID_QUARANTINE_TICKS: u32 = 8;

/// How many changes the store's journal keeps. A reader that falls further
/// behind is told to resync ([`TextureChange::Resync`]) and reads everything.
pub const JOURNAL_CAPACITY: usize = 1 << 16;

/// Hard texture-store errors (§8): surfaced to the caller, never silently
/// coerced or retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureError {
    /// Every id is in use or in quarantine ([`MAX_TEXTURE_IDS`]): in practice
    /// never.
    SlotsExhausted,
    /// The handle names an id that is reserved (the fallback, id 0) or, for an
    /// operation that needs a texture, holds none.
    SlotVacant,
    /// The handle names an id that was never allocated.
    SlotOutOfRange,
    /// [`TextureStore::register_mips`] was given a different number of mip
    /// levels than the descriptor declares.
    MipCountMismatch,
    /// [`TextureStore::register_mips`] was given a level whose byte length is
    /// not `blocks wide x blocks high x block size` for its extent and format.
    MipSizeMismatch,
    /// Every physical slot of the bound table is taken. The texture was not
    /// made (or, for a texture handed in, is dropped) and no id was allocated:
    /// evict something and ask again.
    PhysicalSlotsExhausted,
    /// The handle's generation is not the id's current one: the id was
    /// released (and possibly reused) since the handle was made.
    StaleHandle,
    /// A value does not fit the entry field it was meant for (sampler class,
    /// mode, payload, first level).
    InvalidEntry,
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
    /// The id the texture is for (the handle's low 24 bits).
    #[doc(hidden)] pub id: u32,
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
    /// The finest level of the image's chain the texture holds: what the entry
    /// says once the texture is bound.
    #[doc(hidden)] pub first_level: u32,
    /// The copy from the base texture, encoded when the upload was staged and
    /// submitted once, before the first band.
    #[doc(hidden)] pub copy: Option<wgpu::CommandBuffer>,
    #[allow(clippy::type_complexity, reason = "a boxed callback, named by its field")]
    #[doc(hidden)] pub on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>,
}

/// A staged upload that became whole. It already is bound; what is left is its
/// completion callback, which must not run under the store's lock (the callback
/// takes the shared-texture table's lock, which is taken before the store's
/// everywhere else). [`TextureStore::take_completed`] hands these out;
/// [`CompletedUpload::run`] runs the callback.
pub struct CompletedUpload {
    /// The texture's handle.
    #[doc(hidden)] pub slot: u32,
    #[doc(hidden)] pub texture: wgpu::Texture,
    #[allow(clippy::type_complexity, reason = "a boxed callback, named by its field")]
    #[doc(hidden)] pub on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>,
}

impl CompletedUpload {
    /// The handle of the texture that became whole.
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
    /// A completion nobody ran means a texture that is bound but never
    /// became shareable on its device: say so, loudly.
    fn drop(&mut self) {
        if self.on_complete.is_some() {
            eprintln!(
                "scenedb: the finished upload of texture handle {} was dropped without running \
                 its completion; after TextureStore::advance_uploads call take_completed and \
                 run every CompletedUpload (World::advance_texture_uploads and \
                 shared_textures::advance do)",
                self.slot
            );
        }
    }
}

/// One virtual id of a [`TextureStore`]. Hidden: read through the store.
#[doc(hidden)] pub struct IdRecord {
    /// The texture, bound or not (a bound one is in the table at `physical`).
    #[doc(hidden)] pub texture: Option<wgpu::Texture>,
    /// The physical slot this id holds: 0 for none. An id with an upload in
    /// flight holds its slot already, so the upload cannot find the table full
    /// when it finishes; the entry shows it only once the texture is bound.
    #[doc(hidden)] pub physical: u32,
    /// Allocated and not released.
    #[doc(hidden)] pub live: bool,
}

/// One change in the store's journal: what changed, not its value (the value is
/// read when the journal is).
#[doc(hidden)] #[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JournalOp {
    #[doc(hidden)] Entry(u32),
    #[doc(hidden)] Physical(u32),
}

/// Where a reader is in a store's change journal ([`TextureStore::changes_since`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureCursor(pub u64);

impl TextureCursor {
    /// A reader that has read nothing: its first read is a [`TextureChange::Resync`].
    pub const NEW: TextureCursor = TextureCursor(u64::MAX);
}

/// A change a renderer applies to its copy of a store's tables
/// ([`TextureStore::changes_since`]).
#[derive(Clone, Debug)]
pub enum TextureChange {
    /// The reader is new, or fell behind the journal: read every entry
    /// ([`TextureStore::entries`]) and every physical slot
    /// ([`TextureStore::texture_at`], `0..physical_extent()`), then carry on.
    Resync,
    /// Id `id`'s entry is now `words` (the two words the GPU reads).
    Entry { id: u32, words: [u32; 2] },
    /// What the physical slot holds changed: the texture now there, `None` when
    /// it is empty.
    Physical { slot: u32, texture: Option<wgpu::Texture> },
}

/// SceneDB-owned bindless texture residency (Ownership Law, CONTRACTS C0,
/// spec §10 G4): SceneDB owns ALL scene data GPU-side. This store holds the
/// `wgpu::Texture` objects themselves — not views — so they survive renderer
/// teardown (Test 13); Helio only ever builds VIEWS from `texture_at(physical)`.
///
/// # Ids, handles, the physical table
///
/// What a row holds is a **handle** ([`texture_entry`](crate::gpu::texture_entry)):
/// a virtual id of 24 bits and a generation of 8. The id is allocated here, is
/// stable while the texture is held, and is never tied to video memory. A
/// separate **physical table** (`physical_capacity()` slots, slot 0 never
/// handed out) is what a renderer binds; a texture is in it only while it has a
/// `wgpu::Texture`. Per id the store keeps an **entry** (two words) a renderer
/// copies to the GPU: physical slot, generation, sampler class, mode, first
/// level, payload. Every change to an entry or a physical slot goes in a
/// bounded journal, so a renderer's per-frame work is what changed
/// ([`Self::changes_since`]), never the size of either table.
///
/// An id is reused only after a quarantine ([`Self::set_id_quarantine`]) and
/// every reuse bumps its generation, so a row that outlived its texture reads
/// the fallback instead of another texture.
pub struct TextureStore {
    /// By id; `ids[0]` is the fallback and never allocated.
    #[doc(hidden)] pub ids: Vec<IdRecord>,
    /// By id: the entry the GPU reads (also holds the id's current generation).
    #[doc(hidden)] pub entries: Vec<[u32; 2]>,
    /// By physical slot: the id holding it, 0 for none (reserved slots too).
    #[doc(hidden)] pub physical_owner: Vec<u32>,
    /// Physical slots given back, LIFO.
    #[doc(hidden)] pub free_physical: Vec<u32>,
    /// One past the highest physical slot ever handed out (reserved included).
    #[doc(hidden)] pub physical_next: u32,
    #[doc(hidden)] pub max_slots: u32,
    /// Physical slots from 0 that are never allocated (at least slot 0).
    #[doc(hidden)] pub reserved: u32,
    /// Ids ready to be handed out, LIFO.
    #[doc(hidden)] pub free_ids: Vec<u32>,
    /// Released ids and the tick they may be reused from.
    #[doc(hidden)] pub quarantine: std::collections::VecDeque<(u32, u64)>,
    #[doc(hidden)] pub quarantine_ticks: u32,
    /// Counts [`Self::advance_uploads`] calls.
    #[doc(hidden)] pub tick: u64,
    #[doc(hidden)] pub journal: std::collections::VecDeque<JournalOp>,
    /// Sequence number one past the newest journal op.
    #[doc(hidden)] pub journal_head: u64,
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

    /// One past the highest id ever allocated (id 0, the fallback, included):
    /// how many entries a renderer's copy of the entry table must hold, and
    /// what a per-id buffer is sized to. Never shrinks.
    pub fn id_count(&self) -> u32 {
        self.entries.len() as u32
    }

    /// The physical table's size: how many slots a renderer binds at most
    /// (reserved ones included).
    pub fn physical_capacity(&self) -> u32 {
        self.max_slots
    }

    /// One past the highest physical slot ever handed out (reserved included):
    /// the extent of the physical table a renderer has to cover so far. Never
    /// shrinks.
    pub fn physical_extent(&self) -> u32 {
        self.physical_next
    }

    /// Physical slots that can still be given to a texture.
    pub fn physical_free(&self) -> u32 {
        (self.max_slots - self.physical_next) + self.free_physical.len() as u32
    }

    /// Changes whenever the journal gets an entry: a reader that saw this value
    /// and sees it again has nothing to apply.
    pub fn version(&self) -> u64 {
        self.journal_head
    }

    /// Every entry, by id: the table a reader copies to the GPU on a resync.
    pub fn entries(&self) -> &[[u32; 2]] {
        &self.entries
    }

    /// Id `id`'s entry, unpacked; `None` past [`Self::id_count`].
    pub fn entry(&self, id: u32) -> Option<crate::gpu::texture_entry::TextureEntry> {
        self.entries
            .get(id as usize)
            .map(|words| crate::gpu::texture_entry::TextureEntry::unpack(*words))
    }

    /// The texture bound at physical slot `slot`, `None` when it is empty (or
    /// reserved, or never handed out).
    pub fn texture_at(&self, slot: u32) -> Option<&wgpu::Texture> {
        let id = *self.physical_owner.get(slot as usize)?;
        let record = self.ids.get(id as usize)?;
        if id == 0 || record.physical != slot || self.entries[id as usize][0] & crate::gpu::texture_entry::PHYSICAL_SLOT_MAX != slot {
            return None;
        }
        record.texture.as_ref()
    }

    /// Physical slots in use: handed to a texture (bound, or held for an upload in
    /// flight), the reserved ones excluded. A texture that gave its memory back
    /// ([`TextureStore::vacate`]) holds none.
    pub fn slots_in_use(&self) -> u32 {
        (self.physical_next - self.reserved).saturating_sub(self.free_physical.len() as u32)
    }

    /// Physical slots a texture can ever hold: the table's size less the reserved
    /// ones.
    pub fn slot_capacity(&self) -> u32 {
        self.max_slots.saturating_sub(self.reserved)
    }

    /// How many released ids wait before they can be handed out again.
    pub fn quarantined_ids(&self) -> usize {
        self.quarantine.len()
    }

    /// Ids held by a texture right now (a texture that gave its video memory back
    /// still holds its id): allocated, not released. Ids are not scarce
    /// ([`MAX_TEXTURE_IDS`]); this is what a report says next to the physical
    /// slots ([`Self::slots_in_use`]).
    pub fn ids_in_use(&self) -> u32 {
        let spoken_for = 1 + self.free_ids.len() + self.quarantine.len();
        (self.entries.len()).saturating_sub(spoken_for) as u32
    }

    /// How many [`Self::advance_uploads`] calls a released id waits before it can be
    /// handed out again ([`Self::set_id_quarantine`]).
    pub fn id_quarantine(&self) -> u32 {
        self.quarantine_ticks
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
        /// `max_slots` is the physical table's size and must not exceed
        /// [`MAX_TEXTURE_SLOTS`] (spec §10 G4 bindless ceiling) — asserted
        /// here, not softly clamped. Physical slot 0 is never handed out (an
        /// entry's physical 0 means "no texture"), so `max_slots - 1` textures
        /// can be bound; ids have their own, far larger limit.
        pub fn new(max_slots: u32) -> TextureStore;
        /// A store whose first `reserved` physical slots (at least 1) are never
        /// handed out: they hold no texture (`texture_at(slot)` is `None`) but
        /// count in [`Self::physical_extent`], so a table covering the store
        /// covers them. A reader binds its own fallback view at a reserved slot
        /// and maps "no texture" to it (Helio:
        /// `helio_core::TEXTURE_TABLE_RESERVED_SLOTS`). `reserved` must not
        /// exceed `max_slots`.
        pub fn with_reserved_slots(max_slots: u32, reserved: u32) -> TextureStore;
        /// Sets how many [`Self::advance_uploads`] calls a released id waits
        /// before it can be handed out again (default
        /// [`DEFAULT_ID_QUARANTINE_TICKS`]). It applies to ids released from now
        /// on. The owner keeps it above its feedback ring's depth and never
        /// lowers it under the ring.
        pub fn set_id_quarantine(&mut self, ticks: u32);
        /// Allocates an id and a physical slot (LIFO reuse of both),
        /// creates the `wgpu::Texture` from `desc`, and uploads `data` at mip 0
        /// via `queue.write_texture` with a tightly-packed layout derived from
        /// `desc` (`bytes_per_row = format.block_copy_size(None) * size.width`;
        /// single-mip M3-α scope — mip chains ride to the asset pipeline; only
        /// uncompressed (1×1 block) formats are supported here — see the
        /// `block_dimensions() == (1, 1)` guard below). The physical table being
        /// full is `PhysicalSlotsExhausted`, checked before anything is made.
        /// Returns the texture's handle; its first level is 0.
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
        /// the count of levels against `desc.mip_level_count`, before an id is
        /// taken, so a bad call costs nothing.
        ///
        /// For a compressed format the device must have been created with the
        /// matching feature (`TEXTURE_COMPRESSION_BC` and so on), and the level 0
        /// extent must be a multiple of the block size: both are wgpu rules, and
        /// wgpu reports them when the texture is created. Smaller levels round up
        /// to whole blocks.
        pub fn register_mips(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, mips: &[&[u8]]) -> Result<u32, TextureError>;
        /// Start uploading `source` as a texture described by `desc` without
        /// copying it now. With `replace: Some(handle)` the texture swaps into
        /// that id once complete (it keeps its current texture, and its physical
        /// slot, until then); otherwise an id is allocated, with no texture
        /// (`texture(handle)` is `None`, the entry shows no physical slot) until
        /// the upload completes. A physical slot is taken now if the id holds
        /// none (a new id, or a vacated one: a revive), so a finished texture
        /// always has a place; the table being full is `PhysicalSlotsExhausted`
        /// and nothing is made. A staged upload already waiting for the id is
        /// replaced. `priority` orders waiting uploads (lowest first; see
        /// [`UploadPriorityFn`]); `on_complete` runs when the texture is whole,
        /// from [`CompletedUpload::run`] after [`Self::take_completed`].
        /// `first_level` is the finest level of the image's chain the texture
        /// holds: the entry says so when it is bound.
        ///
        /// The same checks as [`Self::register_mips`] run before any id is taken.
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
        #[allow(clippy::too_many_arguments, clippy::type_complexity, reason = "the signature of the boundary entry")]
        pub fn register_mips_staged(&mut self, device: &wgpu::Device, desc: &wgpu::TextureDescriptor<'_>, source: Arc<dyn MipSource>, replace: Option<u32>, key: u128, on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>, base: Option<(wgpu::Texture, i32)>, first_level: u32) -> Result<u32, TextureError>;
        /// A whole texture over `desc`'s levels, made and written before the call
        /// returns, touching no store: the CPU-heavy half of an in-place change of
        /// an id's texture, so no lock need be held while it runs. `base` is as
        /// for [`Self::register_mips_staged`]. Install the result with
        /// [`Self::replace`] or [`Self::register_shared`].
        pub fn make_mips(device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, source: &dyn MipSource, base: Option<(wgpu::Texture, i32)>) -> Result<wgpu::Texture, TextureError>;
        /// Puts `texture` (whose first level of the image's chain is
        /// `first_level`) into the id `handle` names, which stays the same id: rows
        /// holding the handle keep reading it, now the new texture. A bound
        /// texture is swapped in its physical slot (the entry changes only if
        /// `first_level` did); a vacated id takes a physical slot, the table being
        /// full is `PhysicalSlotsExhausted` and `texture` is dropped. The old
        /// texture is dropped by the store (a reader holding a clone keeps it
        /// alive), and an upload staged for the id, or finished but not yet
        /// taken, is cancelled. `SlotOutOfRange` if the id was never allocated,
        /// `SlotVacant` for the fallback id, `StaleHandle` for a released one. This
        /// is the contract in-place changes build on; it does not depend on the
        /// free lists' order.
        pub fn replace(&mut self, handle: u32, texture: wgpu::Texture, first_level: u32) -> Result<(), TextureError>;
        /// Drops the id's texture and any upload staged for it, frees its physical
        /// slot at once (the entry shows none; a revive may get another), and keeps
        /// the id: [`Self::texture`] is `None`, so rows holding the handle read the
        /// reader's fallback, and no other texture can be given the id. Unlike
        /// [`Self::unregister`], which releases the id. Vacating a vacant id is
        /// fine. Errors as [`Self::replace`].
        pub fn vacate(&mut self, handle: u32) -> Result<(), TextureError>;
        /// Bytes of the staged upload for `handle` already written; `None` if none
        /// is staged. Zero means no band has been written yet.
        pub fn staged_written(&self, handle: u32) -> Option<u64>;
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
        /// finished texture is bound in its physical slot. Always writes at least
        /// one band, so a zero budget still makes progress. `priority` ranks a
        /// waiting upload by the key it was staged with (lower is more urgent);
        /// `None` keeps the order they were staged in. A finished texture is bound
        /// when this returns, but its `on_complete` has not run:
        /// [`Self::take_completed`]. Every call is one tick of the id quarantine.
        pub fn advance_uploads(&mut self, queue: &wgpu::Queue, budget: UploadBudget, priority: Option<&UploadPriorityFn<'_>>) -> UploadReport;
        /// Gives an *existing* texture an id and a physical slot in this store,
        /// with no upload; its first level of the image's chain is `first_level`.
        ///
        /// A texture is a device resource, not a scene resource: scenes on the
        /// same device (two viewports of one level) can show the same image from
        /// one GPU allocation. `wgpu::Texture` is reference-counted, so the store
        /// holds a clone and the memory is freed when the last store (and the
        /// caller's cache) lets go. The caller is responsible for `texture` being
        /// from this store's device and suitable for the bindless array
        /// (`TEXTURE_BINDING`); nothing here checks either. The table being full
        /// is `PhysicalSlotsExhausted` (nothing allocated).
        pub fn register_shared(&mut self, texture: wgpu::Texture, first_level: u32) -> Result<u32, TextureError>;
        /// Releases the id: drops its texture and staged work, frees its physical
        /// slot, bumps its generation (every handle made before now is stale and
        /// reads the fallback) and puts the id in quarantine; it can be handed
        /// out again after [`Self::set_id_quarantine`] ticks. `SlotOutOfRange` if
        /// the id was never allocated; `StaleHandle` if it was already released;
        /// a vacated id releases fine.
        pub fn unregister(&mut self, handle: u32) -> Result<(), TextureError>;
        /// Helio builds VIEWS from these — the store never hands out a view
        /// itself (C0/§10 G4: SceneDB owns the texture, not the render-side use
        /// of it). `None` for a stale or foreign handle and for a vacated id.
        pub fn texture(&self, handle: u32) -> Option<&wgpu::Texture>;
        /// The handle the id currently has, `None` if it is not allocated: how a
        /// tool lists the live textures by id.
        pub fn handle_of(&self, id: u32) -> Option<u32>;
        /// Whether `handle` names a live id (not released since the handle was made).
        pub fn is_live(&self, handle: u32) -> bool;
        /// Whether the id holds a physical slot (a texture is bound or an
        /// upload in flight will be): one that does not needs a free slot to be
        /// given a texture.
        pub fn has_physical(&self, handle: u32) -> bool;
        /// Sets the sampler class the entry names (0 the project's own, 1..=5 an
        /// anisotropy; `InvalidEntry` above). No texture work.
        pub fn set_sampler(&mut self, handle: u32, class: u32) -> Result<(), TextureError>;
        /// Sets how a read turns texels into a value
        /// ([`texture_entry::MODE_PLAIN`](crate::gpu::texture_entry::MODE_PLAIN),
        /// `MODE_NORMAL_RG`, `MODE_TILED`). No texture work.
        pub fn set_mode(&mut self, handle: u32, mode: u32) -> Result<(), TextureError>;
        /// Sets the entry's payload (27 bits; mode 2: the base of the texture's
        /// page-table block). No texture work.
        pub fn set_payload(&mut self, handle: u32, payload: u32) -> Result<(), TextureError>;
        /// A tiled texture's id: no texture and no physical slot of its own. Its entry reads the
        /// physical slot of `pool` (the page pool, a texture registered here: one slot shared by
        /// every tiled texture), [`texture_entry::MODE_TILED`], and a payload naming `table`'s
        /// physical slot (the page-table texture, registered here too) and the block `base_units`
        /// ([`texture_entry::TILED_BASE_UNIT`] words each) of the texture's page table in it
        /// ([`texture_entry::pack_tiled_payload`]). `SlotVacant` where `pool` or `table` holds no
        /// texture, `InvalidEntry` where a number does not fit, `StaleHandle` for a released one.
        /// Release it with [`Self::unregister`]; it never takes or gives a physical slot, and
        /// `vacate`, `replace` and the staged uploads are not for it.
        pub fn register_tiled(&mut self, pool: u32, table: u32, base_units: u32) -> Result<u32, TextureError>;
        /// What changed since `cursor`, appended to `out`, and the cursor to pass
        /// next time. Each id's entry and each physical slot appears once, with
        /// its value now. A reader that is new ([`TextureCursor::NEW`]) or that
        /// fell more than [`JOURNAL_CAPACITY`] changes behind gets
        /// [`TextureChange::Resync`] and nothing else. Nothing is appended, and
        /// nothing allocated, when nothing changed.
        pub fn changes_since(&self, cursor: TextureCursor, out: &mut Vec<TextureChange>) -> TextureCursor;
        /// Issue #41 Tier-2 collapse: reserve [`TEXTURE_STORE_KEY`] in
        /// `registry` as a *texture array* ([`GpuBufferRegistry::register_texture_array`])
        /// — a bind-group array of `wgpu::Texture`s has no single `wgpu::Buffer`
        /// to hand back, so this only reserves the key's namespace (blocking a
        /// row buffer or byte-range resource from ever claiming
        /// `"builtin_texture"`) and records the current physical extent. Texture
        /// access itself stays entirely through this store's own API
        /// ([`Self::texture_at`]) — see issue #41's "What legitimately stays
        /// bespoke" section and [`GpuBufferRegistry::register_texture_array`]'s
        /// doc.
        ///
        /// [`Self::physical_extent`] can grow after this call — call this again
        /// whenever the recorded capacity should reflect a new high-water mark; it
        /// is a cheap, idempotent-on-no-growth re-registration
        /// ([`GpuBufferRegistry::register_texture_array`] handles the update).
        pub fn register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
    }
}
