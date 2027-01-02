//! Asset GPU store (design Rev 2 §3): write-once-at-load geometry residency.
//! Unlike the per-frame scene SSBOs (`SceneGpuStore`), assets are uploaded
//! once at load and freed only on unload — no per-frame churn — so a simple
//! first-fit byte-range suballocator with free-span coalescing is sufficient.
//! The arena retains no CPU copy of geometry; it is residency-only (the asset
//! system owns the source blobs for any future re-upload).

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::assets::*;
#[allow(unused_imports)]
use crate::imps::*;
use super::freelist::RangeList;
use std::sync::Arc;
use pulsar_scenedb::gpu::texture_entry::{self, TextureEntry};
use super::{BufferAccess, BufferRegistrationError, EngineGpuContext, GpuBufferRegistry, MirrorMode};











// `RangeList` (first-fit byte-range suballocator, design Rev 2 §3) now
// lives in `super::freelist` -- shared with `super::var_len_pool`'s
// growable variable-length `#[gpu]` field pool, which reuses this exact,
// already-proven algorithm instead of a second implementation. This
// arena's own usage is unchanged: whole-mesh allocations at load, frees
// only on asset unload, hard ceiling (`ArenaError::Exhausted`, never grown)
// -- `RangeList::extend_total` exists for the growable consumer and is
// never called here.



pub(crate) trait GeometryArenaGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, vertex_bytes: u64, index_bytes: u64) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_upload_vertices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError>;
    #[allow(dead_code, clippy::all)]
    fn imp_upload_indices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError>;
    #[allow(dead_code, clippy::all)]
    fn imp_free_vertices(&mut self, offset: u32, len: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_free_indices(&mut self, offset: u32, len: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl GeometryArenaGpuAssetsImpl for GeometryArena {
     fn imp_new(ctx: &EngineGpuContext, vertex_bytes: u64, index_bytes: u64) -> Self {
        let _vram_owner = super::vram::owner();
        let vertex = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("geometry-arena-vertex"),
            size: vertex_bytes,
            // `VERTEX` (alongside `STORAGE`): the classic vertex-fetch draw
            // path is still the M3-α default (design Rev 2 §2) — VG/meshlet
            // raster reads vertices via `STORAGE` instead, but non-VG meshes
            // bind this buffer as a vertex buffer directly.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let _vram_owner = super::vram::owner();
        let index = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("geometry-arena-index"),
            size: index_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::INDEX,
            mapped_at_creation: false,
        });
        Self {
            vertex,
            vfree: RangeList::imp_new(vertex_bytes),
            index,
            ifree: RangeList::imp_new(index_bytes),
            upload_count: 0,
        }
    }

    /// 4-byte-aligned first-fit alloc + `write_buffer`. Returns the byte
    /// offset (the design §6.1 `vertex_offset` value). No CPU copy retained.
     fn imp_upload_vertices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError> {
        let offset = self.vfree.imp_alloc(bytes.len() as u64, 4).ok_or(ArenaError::Exhausted)?;
        debug_assert!(offset <= u32::MAX as u64, "arena offset exceeds the u32 C5 contract");
        queue.write_buffer(&self.vertex, offset, bytes);
        self.upload_count += 1;
        Ok(offset as u32)
    }

    /// 4-byte-aligned first-fit alloc + `write_buffer`. Returns the byte
    /// offset (the design §6.1 `index_offset` value). No CPU copy retained.
     fn imp_upload_indices(&mut self, queue: &wgpu::Queue, bytes: &[u8]) -> Result<u32, ArenaError> {
        let offset = self.ifree.imp_alloc(bytes.len() as u64, 4).ok_or(ArenaError::Exhausted)?;
        debug_assert!(offset <= u32::MAX as u64, "arena offset exceeds the u32 C5 contract");
        queue.write_buffer(&self.index, offset, bytes);
        self.upload_count += 1;
        Ok(offset as u32)
    }

    /// Asset-unload path: return a previous `upload_vertices` range to the
    /// free list (coalesced with adjacent free spans).
     fn imp_free_vertices(&mut self, offset: u32, len: u32) {
        self.vfree.imp_free(offset as u64, len as u64);
    }

    /// Asset-unload path: return a previous `upload_indices` range to the
    /// free list (coalesced with adjacent free spans).
     fn imp_free_indices(&mut self, offset: u32, len: u32) {
        self.ifree.imp_free(offset as u64, len as u64);
    }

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
     fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.imp_register_resource(
            GEOMETRY_VERTEX_BUFFER_KEY,
            self.vertex.size() as usize,
            self.vertex.clone(),
            BufferAccess::ReadOnly,
        )?;
        registry.imp_register_resource(
            GEOMETRY_INDEX_BUFFER_KEY,
            self.index.size() as usize,
            self.index.clone(),
            BufferAccess::ReadOnly,
        )?;
        Ok(())
    }

}

pub(crate) const API_GPU_ASSETS_GEOMETRYARENA: pulsar_scenedb::gpu::assets::GeometryArenaGpuAssetsFns = pulsar_scenedb::gpu::assets::GeometryArenaGpuAssetsFns {
    new: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_new,
    upload_vertices: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_upload_vertices,
    upload_indices: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_upload_indices,
    free_vertices: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_free_vertices,
    free_indices: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_free_indices,
    register_key: <GeometryArena as GeometryArenaGpuAssetsImpl>::imp_register_key,
};


 // = 72 bytes (C5/§6.1)







pub(crate) trait MeshRegistryGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, max_meshes: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_register(&mut self, queue: &wgpu::Queue, m: MeshMetadata) -> Result<u32, MeshError>;
    #[allow(dead_code, clippy::all)]
    fn imp_get(&self, mesh_index: u32) -> &MeshMetadata;
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(&mut self, queue: &wgpu::Queue);
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl MeshRegistryGpuAssetsImpl for MeshRegistry {
     fn imp_new(ctx: &EngineGpuContext, max_meshes: u32) -> Self {
        let _vram_owner = super::vram::owner();
        let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-registry"),
            size: max_meshes as u64 * 72,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { buf, entries: Vec::new(), max_meshes, upload_count: 0 }
    }

    /// C5 XOR rule: exactly one of `{lod_count, cluster_table_offset}` must
    /// be non-zero (both zero and both non-zero are equally an error). On
    /// success, uploads ONLY the new 72-byte entry — never a bulk re-upload.
     fn imp_register(&mut self, queue: &wgpu::Queue, m: MeshMetadata) -> Result<u32, MeshError> {
        if (m.lod_count != 0) == (m.cluster_table_offset != 0) {
            return Err(MeshError::XorRule);
        }
        if self.entries.len() as u32 >= self.max_meshes {
            return Err(MeshError::RegistryFull);
        }
        let index = self.entries.len() as u32;
        queue.write_buffer(&self.buf, index as u64 * 72, super::as_bytes(std::slice::from_ref(&m)));
        self.upload_count += 1;
        self.entries.push(m);
        Ok(index)
    }

     fn imp_get(&self, mesh_index: u32) -> &MeshMetadata {
        &self.entries[mesh_index as usize]
    }

    /// Test 14 (C0 companion gate): bulk re-upload every entry from the
    /// CPU-authoritative `entries` copy — device-loss re-materialization,
    /// same shape as `SceneGpuStore::rebuild`. No-op on an empty registry
    /// (`write_buffer` with a zero-length slice is fine, but skip the call).
    /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
    /// can be incremented — the CPU-authoritative `entries` are read-only
    /// here, same as before.
     fn imp_rebuild(&mut self, queue: &wgpu::Queue) {
        if self.entries.is_empty() {
            return;
        }
        queue.write_buffer(&self.buf, 0, super::as_bytes(&self.entries));
        self.upload_count += 1;
    }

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
     fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.register_row::<MeshMetadata>(
            MESH_METADATA_BUFFER_KEY,
            self.buf.clone(),
            BufferAccess::ReadOnly,
            MirrorMode::Once,
        )
    }

}

pub(crate) const API_GPU_ASSETS_MESHREGISTRY: pulsar_scenedb::gpu::assets::MeshRegistryGpuAssetsFns = pulsar_scenedb::gpu::assets::MeshRegistryGpuAssetsFns {
    new: <MeshRegistry as MeshRegistryGpuAssetsImpl>::imp_new,
    register: <MeshRegistry as MeshRegistryGpuAssetsImpl>::imp_register,
    get: <MeshRegistry as MeshRegistryGpuAssetsImpl>::imp_get,
    rebuild: <MeshRegistry as MeshRegistryGpuAssetsImpl>::imp_rebuild,
    register_key: <MeshRegistry as MeshRegistryGpuAssetsImpl>::imp_register_key,
};


 // = 48 bytes (C5)







pub(crate) trait ClusterBufferGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, max_nodes: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_append(&mut self, queue: &wgpu::Queue, nodes: &[ClusterNode]) -> Result<u32, ClusterError>;
    #[allow(dead_code, clippy::all)]
    fn imp_get(&self, node_index: u32) -> &ClusterNode;
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(&mut self, queue: &wgpu::Queue);
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl ClusterBufferGpuAssetsImpl for ClusterBuffer {
    /// `max_nodes` includes the reserved sentinel node at index 0 (see
    /// below) — a buffer meant to hold N real appended nodes must be sized
    /// `max_nodes = N + 1`.
     fn imp_new(ctx: &EngineGpuContext, max_nodes: u32) -> Self {
        let _vram_owner = super::vram::owner();
        let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("cluster-buffer"),
            size: max_nodes as u64 * 48,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        // Node 0 is reserved: `cluster_table_offset == 0` means "no table"
        // under the C5 XOR rule (enforced in `MeshRegistry::register`), so a
        // real virtualized-geometry mesh's cluster table can never validly
        // start at offset 0 — without this sentinel the FIRST VG mesh ever
        // registered would produce an unrepresentable (and thus rejected)
        // table. Seed an all-zero sentinel node directly into `nodes`/`buf`
        // (bypassing `append`'s validation — it is never validated because
        // it never goes through `append`), so real tables always start at
        // offset 1 or later.
        let sentinel = ClusterNode {
            meshlet_offset: 0,
            meshlet_count: 0,
            parent_error: 0.0,
            self_error: 0.0,
            group_id: 0,
            child_offset: 0,
            child_count: 0,
            padding: 0,
            bounding_sphere: [0.0, 0.0, 0.0, 0.0],
        };
        ctx.queue().write_buffer(&buf, 0, super::as_bytes(std::slice::from_ref(&sentinel)));
        Self { buf, nodes: vec![sentinel], max_nodes, upload_count: 1 }
    }

    /// Appends a mesh's DAG nodes; returns the starting node offset (the C5
    /// cluster_table_offset unit). Validates self_error < parent_error and
    /// padding == 0 for EVERY node BEFORE reserving space (a rejected batch
    /// must not consume offsets). Checks capacity (BufferFull), then writes
    /// the batch at `node_offset as u64 * 48` and returns the starting offset.
    #[expect(clippy::neg_cmp_op_on_partial_ord, reason = "NaN must take the rejecting branch")]
     fn imp_append(&mut self, queue: &wgpu::Queue, nodes: &[ClusterNode]) -> Result<u32, ClusterError> {
        // Validate EVERY node before allocating offsets.
        for node in nodes {
            // Deliberate `!(a < b)` form (not `a >= b`): IEEE-754 makes every
            // comparison with NaN false, so `>=` would silently ACCEPT a NaN
            // in either field. `!(a < b)` routes NaN to the rejecting branch
            // — matches the crate's conservative-NaN convention
            // (spatial.rs/simd.rs).
            if !(node.self_error < node.parent_error) {
                return Err(ClusterError::ErrorMonotonicity);
            }
            if node.padding != 0 {
                return Err(ClusterError::PaddingNonZero);
            }
        }

        // Check capacity BEFORE modifying state.
        let current_len = self.nodes.len() as u32;
        if current_len + nodes.len() as u32 > self.max_nodes {
            return Err(ClusterError::BufferFull);
        }

        // Record the starting offset, then upload the whole contiguous batch
        // in one write (destinations are contiguous — matches rebuild's bulk
        // style).
        let start_offset = current_len;
        queue.write_buffer(&self.buf, start_offset as u64 * 48, super::as_bytes(nodes));
        self.upload_count += 1;
        self.nodes.extend_from_slice(nodes);

        Ok(start_offset)
    }

     fn imp_get(&self, node_index: u32) -> &ClusterNode {
        &self.nodes[node_index as usize]
    }

    /// Test 14 (C0 companion gate): bulk re-upload every node from the
    /// CPU-authoritative `nodes` copy — device-loss re-materialization,
    /// same shape as `SceneGpuStore::rebuild`. No-op on an empty buffer
    /// (`write_buffer` with a zero-length slice is fine, but skip the call).
    /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
    /// can be incremented — the CPU-authoritative `nodes` are read-only
    /// here, same as before. (`nodes` is never actually empty in practice —
    /// the reserved sentinel from `new` always occupies index 0 — but the
    /// guard is kept for symmetry with the other stores' `rebuild`.)
     fn imp_rebuild(&mut self, queue: &wgpu::Queue) {
        if self.nodes.is_empty() {
            return;
        }
        queue.write_buffer(&self.buf, 0, super::as_bytes(&self.nodes));
        self.upload_count += 1;
    }

    /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
    /// [`ClusterNode`] under [`CLUSTER_BUFFER_KEY`] in `registry` — see
    /// [`MeshRegistry::register_key`]'s doc for the shared rationale
    /// (`append`/`get`/`nodes`/`rebuild` stay this type's own API;
    /// `MirrorMode::Once` matches the append-only write pattern; fixed
    /// capacity, one call here is a complete, permanent registration).
     fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.register_row::<ClusterNode>(
            CLUSTER_BUFFER_KEY,
            self.buf.clone(),
            BufferAccess::ReadOnly,
            MirrorMode::Once,
        )
    }

}

pub(crate) const API_GPU_ASSETS_CLUSTERBUFFER: pulsar_scenedb::gpu::assets::ClusterBufferGpuAssetsFns = pulsar_scenedb::gpu::assets::ClusterBufferGpuAssetsFns {
    new: <ClusterBuffer as ClusterBufferGpuAssetsImpl>::imp_new,
    append: <ClusterBuffer as ClusterBufferGpuAssetsImpl>::imp_append,
    get: <ClusterBuffer as ClusterBufferGpuAssetsImpl>::imp_get,
    rebuild: <ClusterBuffer as ClusterBufferGpuAssetsImpl>::imp_rebuild,
    register_key: <ClusterBuffer as ClusterBufferGpuAssetsImpl>::imp_register_key,
};


 // = 32 bytes (spec §19 / R12)







pub(crate) trait MeshletBufferGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, max_entries: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_append(&mut self, queue: &wgpu::Queue, entries: &[MeshletEntry]) -> Result<u32, MeshletError>;
    #[allow(dead_code, clippy::all)]
    fn imp_get(&self, entry_index: u32) -> &MeshletEntry;
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(&mut self, queue: &wgpu::Queue);
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl MeshletBufferGpuAssetsImpl for MeshletBuffer {
     fn imp_new(ctx: &EngineGpuContext, max_entries: u32) -> Self {
        let _vram_owner = super::vram::owner();
        let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("meshlet-buffer"),
            size: max_entries as u64 * 32,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { buf, entries: Vec::new(), max_entries, upload_count: 0 }
    }

    /// Appends a batch of meshlet entries; returns the starting entry offset
    /// (the C5 meshlet-offset unit, `ClusterNode::meshlet_offset`'s index
    /// space). Validates EVERY entry (radius, reserved fields, nonzero
    /// counts) BEFORE reserving space (a rejected batch must not consume
    /// offsets). Checks capacity (`BufferFull`), then writes the batch at
    /// `entry_offset as u64 * 32` and returns the starting offset.
     #[expect(clippy::neg_cmp_op_on_partial_ord, reason = "NaN must take the rejecting branch")]
     fn imp_append(&mut self, queue: &wgpu::Queue, entries: &[MeshletEntry]) -> Result<u32, MeshletError> {
        // Validate EVERY entry before allocating offsets.
        for entry in entries {
            // Deliberate `!(r > 0.0)` form (not `r <= 0.0`): IEEE-754 makes
            // every comparison with NaN false, so `r <= 0.0` would silently
            // ACCEPT a NaN radius. `!(r > 0.0)` routes NaN to the rejecting
            // branch — matches the crate's conservative-NaN convention
            // (spatial.rs/simd.rs, ClusterBuffer::append).
            if !(entry.sphere_radius > 0.0) {
                return Err(MeshletError::InvalidRadius);
            }
            if entry.reserved != 0 {
                return Err(MeshletError::ReservedNonZero);
            }
            if (entry.counts_packed >> 16) & 0xFFFF != 0 {
                return Err(MeshletError::CountsReservedNonZero);
            }
            let vertex_count = entry.counts_packed & 0xFF;
            let triangle_count = (entry.counts_packed >> 8) & 0xFF;
            if vertex_count == 0 || triangle_count == 0 {
                return Err(MeshletError::EmptyCounts);
            }
        }

        // Check capacity BEFORE modifying state.
        let current_len = self.entries.len() as u32;
        if current_len + entries.len() as u32 > self.max_entries {
            return Err(MeshletError::BufferFull);
        }

        // Record the starting offset, then upload the whole contiguous batch
        // in one write (destinations are contiguous — matches rebuild's bulk
        // style).
        let start_offset = current_len;
        queue.write_buffer(&self.buf, start_offset as u64 * 32, super::as_bytes(entries));
        self.upload_count += 1;
        self.entries.extend_from_slice(entries);

        Ok(start_offset)
    }

     fn imp_get(&self, entry_index: u32) -> &MeshletEntry {
        &self.entries[entry_index as usize]
    }

    /// Test 14 (C0 companion gate): bulk re-upload every entry from the
    /// CPU-authoritative `entries` copy — device-loss re-materialization,
    /// same shape as `ClusterBuffer::rebuild`. No-op on an empty buffer
    /// (`write_buffer` with a zero-length slice is fine, but skip the call).
    /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
    /// can be incremented — the CPU-authoritative `entries` are read-only
    /// here, same as before.
     fn imp_rebuild(&mut self, queue: &wgpu::Queue) {
        if self.entries.is_empty() {
            return;
        }
        queue.write_buffer(&self.buf, 0, super::as_bytes(&self.entries));
        self.upload_count += 1;
    }

    /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
    /// [`MeshletEntry`] under [`MESHLET_BUFFER_KEY`] in `registry` — see
    /// [`MeshRegistry::register_key`]'s doc for the shared rationale.
     fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.register_row::<MeshletEntry>(
            MESHLET_BUFFER_KEY,
            self.buf.clone(),
            BufferAccess::ReadOnly,
            MirrorMode::Once,
        )
    }

}

pub(crate) const API_GPU_ASSETS_MESHLETBUFFER: pulsar_scenedb::gpu::assets::MeshletBufferGpuAssetsFns = pulsar_scenedb::gpu::assets::MeshletBufferGpuAssetsFns {
    new: <MeshletBuffer as MeshletBufferGpuAssetsImpl>::imp_new,
    append: <MeshletBuffer as MeshletBufferGpuAssetsImpl>::imp_append,
    get: <MeshletBuffer as MeshletBufferGpuAssetsImpl>::imp_get,
    rebuild: <MeshletBuffer as MeshletBufferGpuAssetsImpl>::imp_rebuild,
    register_key: <MeshletBuffer as MeshletBufferGpuAssetsImpl>::imp_register_key,
};


 // = 64 bytes (C5/§10.1, Rev 2.4 R8)







pub(crate) trait MaterialRegistryGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(ctx: &EngineGpuContext, max_materials: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_register(&mut self, queue: &wgpu::Queue, m: MaterialRow) -> Result<u32, MaterialError>;
    #[allow(dead_code, clippy::all)]
    fn imp_get(&self, material_index: u32) -> &MaterialRow;
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(&mut self, queue: &wgpu::Queue);
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl MaterialRegistryGpuAssetsImpl for MaterialRegistry {
     fn imp_new(ctx: &EngineGpuContext, max_materials: u32) -> Self {
        let _vram_owner = super::vram::owner();
        let buf = ctx.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("material-registry"),
            size: max_materials as u64 * 64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { buf, entries: Vec::new(), max_materials, upload_count: 0 }
    }

    /// R8 validation: `metallic`, `roughness`, `alpha_cutoff` ∈ [0, 1]
    /// (NaN-rejecting form) and `reserved == 0` and `flags` bits 4-31 zero.
    /// On success, uploads ONLY the new 64-byte entry — never a bulk
    /// re-upload.
     fn imp_register(&mut self, queue: &wgpu::Queue, m: MaterialRow) -> Result<u32, MaterialError> {
        // Deliberate `!(x >= 0.0 && x <= 1.0)` form (not `x < 0.0 || x >
        // 1.0`): IEEE-754 makes every comparison with NaN false, so the
        // negated form would silently ACCEPT a NaN scalar (`NaN < 0.0` and
        // `NaN > 1.0` are both false). The `!(a && b)` form used here routes
        // NaN to the rejecting branch — matches the crate's conservative-NaN
        // convention (spatial.rs/simd.rs, ClusterBuffer::append,
        // MeshletBuffer::append) and R8's own stated validation rule.
        if !(m.metallic >= 0.0 && m.metallic <= 1.0) {
            return Err(MaterialError::InvalidMetallic);
        }
        if !(m.roughness >= 0.0 && m.roughness <= 1.0) {
            return Err(MaterialError::InvalidRoughness);
        }
        if !(m.alpha_cutoff >= 0.0 && m.alpha_cutoff <= 1.0) {
            return Err(MaterialError::InvalidAlphaCutoff);
        }
        if m.reserved != 0 {
            return Err(MaterialError::ReservedNonZero);
        }
        if m.flags & !0xFu32 != 0 {
            return Err(MaterialError::FlagsReservedNonZero);
        }
        if self.entries.len() as u32 >= self.max_materials {
            return Err(MaterialError::RegistryFull);
        }
        let index = self.entries.len() as u32;
        queue.write_buffer(&self.buf, index as u64 * 64, super::as_bytes(std::slice::from_ref(&m)));
        self.upload_count += 1;
        self.entries.push(m);
        Ok(index)
    }

     fn imp_get(&self, material_index: u32) -> &MaterialRow {
        &self.entries[material_index as usize]
    }

    /// Test 14 (C0 companion gate): bulk re-upload every entry from the
    /// CPU-authoritative `entries` copy — device-loss re-materialization,
    /// same shape as `MeshRegistry::rebuild`. No-op on an empty registry
    /// (`write_buffer` with a zero-length slice is fine, but skip the call).
    /// Takes `&mut self` (not `&self`) solely so the Test 13 upload counter
    /// can be incremented — the CPU-authoritative `entries` are read-only
    /// here, same as before.
     fn imp_rebuild(&mut self, queue: &wgpu::Queue) {
        if self.entries.is_empty() {
            return;
        }
        queue.write_buffer(&self.buf, 0, super::as_bytes(&self.entries));
        self.upload_count += 1;
    }

    /// Issue #41 Tier-2 collapse: register this buffer as a row buffer of
    /// [`MaterialRow`] under [`MATERIAL_BUFFER_KEY`] in `registry` — see
    /// [`MeshRegistry::register_key`]'s doc for the shared rationale. A
    /// `#[gpu(buffer = "builtin_material", mirror = Once)]` component field
    /// declaring the SAME key lands in this exact physical buffer (issue
    /// #41's worked `MaterialComponent` example) — `GpuBufferRegistry`'s
    /// element/stride/access/mode validation at registration is what makes
    /// that safe rather than a silent alias.
     fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.register_row::<MaterialRow>(
            MATERIAL_BUFFER_KEY,
            self.buf.clone(),
            BufferAccess::ReadOnly,
            MirrorMode::Once,
        )
    }

}

pub(crate) const API_GPU_ASSETS_MATERIALREGISTRY: pulsar_scenedb::gpu::assets::MaterialRegistryGpuAssetsFns = pulsar_scenedb::gpu::assets::MaterialRegistryGpuAssetsFns {
    new: <MaterialRegistry as MaterialRegistryGpuAssetsImpl>::imp_new,
    register: <MaterialRegistry as MaterialRegistryGpuAssetsImpl>::imp_register,
    get: <MaterialRegistry as MaterialRegistryGpuAssetsImpl>::imp_get,
    rebuild: <MaterialRegistry as MaterialRegistryGpuAssetsImpl>::imp_rebuild,
    register_key: <MaterialRegistry as MaterialRegistryGpuAssetsImpl>::imp_register_key,
};














/// The smallest band a time budget shrinks to, bytes.
const MIN_BAND: usize = 64 * 1024;
/// Bytes a nanosecond until a band has been timed (1 GB/s: slow on purpose).
const FIRST_BAND_RATE: f64 = 1.0;



pub(crate) trait StagedUploadGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn write_band(&mut self, queue: &wgpu::Queue, max_bytes: usize) -> Option<usize>;
}

impl StagedUploadGpuAssetsImpl for StagedUpload {
    /// Write the next band: whole rows of blocks of the current level, about
    /// `max_bytes` of them and at least one row. The bytes written, or `None`
    /// when every level is in.
    fn write_band(&mut self, queue: &wgpu::Queue, max_bytes: usize) -> Option<usize> {
        if self.level >= self.end_level {
            return None;
        }
        let (physical, bytes_per_row, rows) = *self.layouts.get(self.level as usize)?;
        let rows_that_fit = (max_bytes as u64 / u64::from(bytes_per_row)).max(1);
        let band_rows = rows_that_fit.min(u64::from(rows - self.row)) as u32;
        let (_, block_height) = self.texture.format().block_dimensions();
        let start = self.row as usize * bytes_per_row as usize;
        let end = start + band_rows as usize * bytes_per_row as usize;
        let data = &self.source.level(self.level)[start..end];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: self.level,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: self.row * block_height,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(band_rows),
            },
            wgpu::Extent3d {
                width: physical.width,
                height: band_rows * block_height,
                depth_or_array_layers: 1,
            },
        );
        self.row += band_rows;
        if self.row == rows {
            self.level += 1;
            self.row = 0;
        }
        self.written += data.len() as u64;
        Some(data.len())
    }

}


/// Per level of `desc`: the physical extent, bytes per row of blocks and rows
/// of blocks of tightly packed data.
pub(crate) fn mip_layouts(desc: &wgpu::TextureDescriptor<'_>) -> Vec<(wgpu::Extent3d, u32, u32)> {
    let (block_width, block_height) = desc.format.block_dimensions();
    let block_size = desc
        .format
        .block_copy_size(None)
        .expect("depth-stencil and multi-planar formats have no single block_copy_size");
    (0..desc.mip_level_count)
        .map(|level| {
            let logical = desc
                .mip_level_size(level)
                .expect("level is within the descriptor's mip count");
            let physical = logical.physical_size(desc.format);
            (
                physical,
                (physical.width / block_width) * block_size,
                physical.height / block_height,
            )
        })
        .collect()
}

/// `desc` with the usages a texture needs to be copied from (a base of a later
/// range change) and written to.
fn copyable<'a>(desc: &wgpu::TextureDescriptor<'a>) -> wgpu::TextureDescriptor<'a> {
    let mut desc = desc.clone();
    desc.usage |= wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
    desc
}

/// The physical extent of level `level` of a texture whose level 0 is `size`.
fn physical_level(size: wgpu::Extent3d, format: wgpu::TextureFormat, level: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: (size.width >> level).max(1),
        height: (size.height >> level).max(1),
        depth_or_array_layers: 1,
    }
    .physical_size(format)
}

/// What copying a base texture into a new one does: the new levels `copy_from..
/// copy_to` come from the base's levels `n - offset`, the levels below
/// `copy_from` are written from the texels.
struct BasePlan {
    copy_from: u32,
    copy_to: u32,
}

/// Which levels of a texture over `desc` a `base` can supply, or `None` when it
/// cannot supply the levels up to the last one (a block-aligned, whole-level GPU
/// copy needs the same format and the same extent at each level, and the base
/// must allow `COPY_SRC`).
fn plan_base(desc: &wgpu::TextureDescriptor<'_>, base: &(wgpu::Texture, i32)) -> Option<BasePlan> {
    let (texture, offset) = base;
    let new_count = i64::from(desc.mip_level_count);
    let offset = i64::from(*offset);
    if texture.format() != desc.format
        || texture.dimension() != wgpu::TextureDimension::D2
        || texture.sample_count() != 1
        || !texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
    {
        return None;
    }
    let from = offset.max(0);
    let to = new_count.min(i64::from(texture.mip_level_count()) + offset);
    // The small end must be covered: only the large levels are written.
    if to != new_count || from >= to {
        return None;
    }
    let mut copy_from = from as u32;
    for level in from as u32..to as u32 {
        let base_level = (i64::from(level) - offset) as u32;
        if physical_level(desc.size, desc.format, level)
            != physical_level(texture.size(), texture.format(), base_level)
        {
            copy_from = level + 1;
        }
    }
    (i64::from(copy_from) < to).then_some(BasePlan { copy_from, copy_to: to as u32 })
}

/// The command buffer copying `plan`'s levels of `base` into `texture`.
fn encode_base_copy(
    device: &wgpu::Device,
    texture: &wgpu::Texture,
    desc: &wgpu::TextureDescriptor<'_>,
    base: &(wgpu::Texture, i32),
    plan: &BasePlan,
) -> wgpu::CommandBuffer {
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scenedb texture range change"),
    });
    for level in plan.copy_from..plan.copy_to {
        let base_level = (i64::from(level) - i64::from(base.1)) as u32;
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &base.0,
                mip_level: base_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            physical_level(desc.size, desc.format, level),
        );
    }
    encoder.finish()
}

/// Checks `source` against `desc` the way [`TextureStore::register_mips`] checks
/// its levels, and returns the layouts.
fn check_source(
    desc: &wgpu::TextureDescriptor<'_>,
    source: &dyn MipSource,
) -> Result<Vec<(wgpu::Extent3d, u32, u32)>, TextureError> {
    assert_eq!(
        (desc.dimension, desc.size.depth_or_array_layers, desc.sample_count),
        (wgpu::TextureDimension::D2, 1, 1),
        "TextureStore takes a single-layer, single-sample 2D texture"
    );
    if source.level_count() != desc.mip_level_count {
        return Err(TextureError::MipCountMismatch);
    }
    let layouts = mip_layouts(desc);
    for (level, (_, bytes_per_row, rows)) in layouts.iter().enumerate() {
        if source.level(level as u32).len() != (*bytes_per_row as usize) * (*rows as usize) {
            return Err(TextureError::MipSizeMismatch);
        }
    }
    Ok(layouts)
}

/// Drops the finished uploads waiting for id `id`, their callbacks unrun (the
/// id was replaced or given up, so there is nothing to publish).
fn cancel_completed(completed: &mut Vec<CompletedUpload>, id: u32) {
    let mut index = 0;
    while index < completed.len() {
        if texture_entry::handle_id(completed[index].slot) == id {
            completed.remove(index).cancel();
        } else {
            index += 1;
        }
    }
}

/// What a texture over `desc` takes in video memory: its levels' blocks.
pub(crate) fn descriptor_bytes(desc: &wgpu::TextureDescriptor<'_>) -> u64 {
    mip_layouts(desc)
        .iter()
        .map(|(_, bytes_per_row, rows)| u64::from(*bytes_per_row) * u64::from(*rows))
        .sum()
}

// ---- the id and physical tables --------------------------------------------------------------

fn push_op(store: &mut TextureStore, op: JournalOp) {
    if store.journal.len() >= JOURNAL_CAPACITY {
        store.journal.pop_front();
    }
    store.journal.push_back(op);
    store.journal_head += 1;
}

/// Writes id `id`'s entry, journalling it only when it changed.
fn set_entry(store: &mut TextureStore, id: u32, words: [u32; 2]) {
    if store.entries[id as usize] != words {
        store.entries[id as usize] = words;
        push_op(store, JournalOp::Entry(id));
    }
}

fn entry_of(store: &TextureStore, id: u32) -> TextureEntry {
    TextureEntry::unpack(store.entries[id as usize])
}

fn handle_for(store: &TextureStore, id: u32) -> u32 {
    texture_entry::pack_handle(id, entry_of(store, id).generation)
}

/// The id a handle names, if the handle is current.
fn validate(store: &TextureStore, handle: u32) -> Result<u32, TextureError> {
    let id = texture_entry::handle_id(handle);
    if id == 0 {
        return Err(TextureError::SlotVacant);
    }
    if id as usize >= store.ids.len() {
        return Err(TextureError::SlotOutOfRange);
    }
    if !store.ids[id as usize].live || entry_of(store, id).generation != texture_entry::handle_generation(handle) {
        return Err(TextureError::StaleHandle);
    }
    Ok(id)
}

/// Gives a physical slot to `id`, or `PhysicalSlotsExhausted`.
fn take_physical(store: &mut TextureStore, id: u32) -> Result<u32, TextureError> {
    let slot = match store.free_physical.pop() {
        Some(slot) => slot,
        None => {
            if store.physical_next >= store.max_slots {
                return Err(TextureError::PhysicalSlotsExhausted);
            }
            let slot = store.physical_next;
            store.physical_next += 1;
            store.physical_owner.push(0);
            slot
        }
    };
    store.physical_owner[slot as usize] = id;
    store.ids[id as usize].physical = slot;
    Ok(slot)
}

/// Takes `id`'s physical slot back, if it holds one; the slot's contents changed.
fn give_physical(store: &mut TextureStore, id: u32) {
    let slot = std::mem::take(&mut store.ids[id as usize].physical);
    if slot != 0 {
        store.physical_owner[slot as usize] = 0;
        store.free_physical.push(slot);
        push_op(store, JournalOp::Physical(slot));
    }
}

/// Hands an id that finished its quarantine back to the free list.
fn promote_quarantine(store: &mut TextureStore) {
    while let Some(&(id, until)) = store.quarantine.front() {
        if until > store.tick {
            break;
        }
        store.quarantine.pop_front();
        store.free_ids.push(id);
    }
}

fn allocate_id(store: &mut TextureStore) -> Result<u32, TextureError> {
    promote_quarantine(store);
    let id = match store.free_ids.pop() {
        Some(id) => id,
        None => {
            let next = store.ids.len() as u32;
            if next > texture_entry::MAX_TEXTURE_IDS {
                return Err(TextureError::SlotsExhausted);
            }
            store.ids.push(IdRecord { texture: None, physical: 0, live: false });
            store.entries.push([0, 0]);
            next
        }
    };
    store.ids[id as usize].live = true;
    // A reader sizing its copy of the entry table learns of the id here.
    push_op(store, JournalOp::Entry(id));
    Ok(id)
}

/// Whether a texture can be given an id and a physical slot now.
fn can_register(store: &TextureStore) -> Result<(), TextureError> {
    if store.physical_free() == 0 {
        return Err(TextureError::PhysicalSlotsExhausted);
    }
    Ok(())
}

/// Binds `texture` to `id`: it takes the id's physical slot (a slot is taken
/// when the id holds none) and the entry says so.
fn bind(store: &mut TextureStore, id: u32, texture: wgpu::Texture, first_level: u32) -> Result<(), TextureError> {
    if first_level > texture_entry::FIRST_LEVEL_MAX {
        return Err(TextureError::InvalidEntry);
    }
    if store.ids[id as usize].physical == 0 {
        take_physical(store, id)?;
    }
    let physical = store.ids[id as usize].physical;
    store.ids[id as usize].texture = Some(texture);
    let mut entry = entry_of(store, id);
    entry.physical = physical;
    entry.first_level = first_level;
    set_entry(store, id, entry.pack());
    push_op(store, JournalOp::Physical(physical));
    Ok(())
}

/// Drops `id`'s texture and frees its physical slot; the entry shows none.
fn unbind(store: &mut TextureStore, id: u32) {
    store.ids[id as usize].texture = None;
    give_physical(store, id);
    let mut entry = entry_of(store, id);
    entry.physical = 0;
    set_entry(store, id, entry.pack());
}

/// Drops the work waiting for `id`.
fn cancel_work(store: &mut TextureStore, id: u32) {
    store.staged.retain(|job| job.id != id);
    cancel_completed(&mut store.completed, id);
}

/// A new id with `texture` bound, or nothing allocated.
fn install_new(store: &mut TextureStore, texture: wgpu::Texture, first_level: u32) -> Result<u32, TextureError> {
    if first_level > texture_entry::FIRST_LEVEL_MAX {
        return Err(TextureError::InvalidEntry);
    }
    can_register(store)?;
    let id = allocate_id(store)?;
    bind(store, id, texture, first_level)?;
    Ok(handle_for(store, id))
}

fn update_entry(
    store: &mut TextureStore,
    handle: u32,
    change: impl FnOnce(&mut TextureEntry) -> Result<(), TextureError>,
) -> Result<(), TextureError> {
    let id = validate(store, handle)?;
    let mut entry = entry_of(store, id);
    change(&mut entry)?;
    set_entry(store, id, entry.pack());
    Ok(())
}

fn new_store(max_slots: u32, reserved: u32) -> TextureStore {
    assert!(
        max_slots <= MAX_TEXTURE_SLOTS,
        "max_slots ({max_slots}) exceeds the MAX_TEXTURE_SLOTS bindless ceiling ({MAX_TEXTURE_SLOTS})"
    );
    assert!(
        reserved <= max_slots,
        "reserved slots ({reserved}) exceed max_slots ({max_slots})"
    );
    // Physical slot 0 names "no texture" in an entry, so it is never handed out.
    let reserved = reserved.max(1).min(max_slots);
    TextureStore {
        // Id 0 is the fallback: always valid, never allocated.
        ids: vec![IdRecord { texture: None, physical: 0, live: false }],
        entries: vec![[0, 0]],
        physical_owner: vec![0; reserved as usize],
        free_physical: Vec::new(),
        physical_next: reserved,
        max_slots,
        reserved,
        free_ids: Vec::new(),
        quarantine: std::collections::VecDeque::new(),
        quarantine_ticks: DEFAULT_ID_QUARANTINE_TICKS,
        tick: 0,
        journal: std::collections::VecDeque::new(),
        journal_head: 0,
        upload_count: 0,
        staged: Vec::new(),
        upload_rate: 0.0,
        completed: Vec::new(),
    }
}

pub(crate) trait TextureStoreGpuAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(max_slots: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_with_reserved_slots(max_slots: u32, reserved: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_set_id_quarantine(&mut self, ticks: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_register(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, data: &[u8]) -> Result<u32, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_register_mips(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, mips: &[&[u8]]) -> Result<u32, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_register_mips_staged(&mut self, device: &wgpu::Device, desc: &wgpu::TextureDescriptor<'_>, source: Arc<dyn MipSource>, replace: Option<u32>, key: u128, on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>, base: Option<(wgpu::Texture, i32)>, first_level: u32) -> Result<u32, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_make_mips(device: &wgpu::Device, queue: &wgpu::Queue, desc: &wgpu::TextureDescriptor<'_>, source: &dyn MipSource, base: Option<(wgpu::Texture, i32)>) -> Result<wgpu::Texture, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_replace(&mut self, handle: u32, texture: wgpu::Texture, first_level: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_vacate(&mut self, handle: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_staged_written(&self, handle: u32) -> Option<u64>;
    #[allow(dead_code, clippy::all)]
    fn imp_take_completed(&mut self) -> Vec<CompletedUpload>;
    #[allow(dead_code, clippy::all)]
    fn imp_bytes_of(texture: &wgpu::Texture) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_staged_keys(&self) -> Vec<u128>;
    #[allow(dead_code, clippy::all)]
    fn imp_staged_backlog(&self) -> (usize, u64);
    #[allow(dead_code, clippy::all)]
    fn imp_advance_uploads(&mut self, queue: &wgpu::Queue, budget: UploadBudget, priority: Option<&UploadPriorityFn<'_>>) -> UploadReport;
    #[allow(dead_code, clippy::all)]
    fn imp_register_shared(&mut self, texture: wgpu::Texture, first_level: u32) -> Result<u32, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_unregister(&mut self, handle: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_texture(&self, handle: u32) -> Option<&wgpu::Texture>;
    #[allow(dead_code, clippy::all)]
    fn imp_handle_of(&self, id: u32) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn imp_is_live(&self, handle: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_has_physical(&self, handle: u32) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_set_sampler(&mut self, handle: u32, class: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_set_mode(&mut self, handle: u32, mode: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_set_payload(&mut self, handle: u32, payload: u32) -> Result<(), TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_register_tiled(&mut self, pool: u32, table: u32, base_units: u32) -> Result<u32, TextureError>;
    #[allow(dead_code, clippy::all)]
    fn imp_changes_since(&self, cursor: TextureCursor, out: &mut Vec<TextureChange>) -> TextureCursor;
    #[allow(dead_code, clippy::all)]
    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError>;
}

impl TextureStoreGpuAssetsImpl for TextureStore {
    fn imp_new(max_slots: u32) -> Self {
        new_store(max_slots, 0)
    }

    fn imp_with_reserved_slots(max_slots: u32, reserved: u32) -> Self {
        new_store(max_slots, reserved)
    }

    fn imp_set_id_quarantine(&mut self, ticks: u32) {
        self.quarantine_ticks = ticks;
    }

    fn imp_register(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &wgpu::TextureDescriptor<'_>,
        data: &[u8],
    ) -> Result<u32, TextureError> {
        can_register(self)?;

        let _vram_owner = super::vram::owner();
        let texture = device.create_texture(desc);

        // `block_copy_size(None)` returns `Some(_)` for essentially every
        // format (BC/ETC2/ASTC included — only depth/multi-planar formats
        // return `None`), so it cannot itself distinguish "uncompressed" —
        // guard on the block dimensions instead: uncompressed formats are
        // exactly the ones with a 1x1 texel block (see `block_dimensions`'s
        // own doc). A compressed format here would otherwise silently get
        // the wrong `bytes_per_row` (this arithmetic assumes one block per
        // texel) and panic deep inside `write_texture` instead of at this
        // well-documented boundary.
        assert_eq!(
            desc.format.block_dimensions(),
            (1, 1),
            "TextureStore::register (M3-α scope): only uncompressed (1x1 block) formats are \
             supported — block-compressed formats (BC/ETC2/ASTC) need block-aware row \
             arithmetic, not yet implemented"
        );
        let block_size = desc
            .format
            .block_copy_size(None)
            // Reachable only by 1x1-block formats WITHOUT a defined copy
            // size: aspect-ambiguous depth-stencil (Depth24Plus[Stencil8],
            // Depth32FloatStencil8) and multi-planar (NV12/P010) formats —
            // out of M3-α scope, and loud here rather than a garbage
            // bytes_per_row downstream.
            .expect(
                "depth-stencil and multi-planar formats are out of TextureStore's M3-\u{3b1} scope \
                 (no single block_copy_size)",
            );
        let bytes_per_row = block_size * desc.size.width;
        queue.write_texture(
            texture.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(desc.size.height),
            },
            desc.size,
        );
        self.upload_count += 1;
        install_new(self, texture, 0)
    }

    fn imp_register_mips(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &wgpu::TextureDescriptor<'_>,
        mips: &[&[u8]],
    ) -> Result<u32, TextureError> {
        assert_eq!(
            (desc.dimension, desc.size.depth_or_array_layers, desc.sample_count),
            (wgpu::TextureDimension::D2, 1, 1),
            "TextureStore::register_mips takes a single-layer, single-sample 2D texture"
        );
        if mips.len() != desc.mip_level_count as usize {
            return Err(TextureError::MipCountMismatch);
        }
        let layouts = mip_layouts(desc);
        for (data, (_, bytes_per_row, rows)) in mips.iter().zip(&layouts) {
            if data.len() != (*bytes_per_row as usize) * (*rows as usize) {
                return Err(TextureError::MipSizeMismatch);
            }
        }

        can_register(self)?;
        let _vram_owner = super::vram::owner();
        let texture = device.create_texture(&copyable(desc));
        for (level, (data, (physical, bytes_per_row, rows))) in
            mips.iter().zip(&layouts).enumerate()
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*bytes_per_row),
                    rows_per_image: Some(*rows),
                },
                *physical,
            );
        }
        self.upload_count += 1;
        install_new(self, texture, 0)
    }

    fn imp_register_mips_staged(
        &mut self,
        device: &wgpu::Device,
        desc: &wgpu::TextureDescriptor<'_>,
        source: Arc<dyn MipSource>,
        replace: Option<u32>,
        key: u128,
        on_complete: Option<Box<dyn FnOnce(&wgpu::Texture) + Send + Sync>>,
        base: Option<(wgpu::Texture, i32)>,
        first_level: u32,
    ) -> Result<u32, TextureError> {
        let layouts = check_source(desc, &*source)?;
        if first_level > texture_entry::FIRST_LEVEL_MAX {
            return Err(TextureError::InvalidEntry);
        }
        // The id, and a physical slot for the texture to be bound in once whole:
        // taken now, so a finished texture always has a place and a full table
        // answers before anything is made.
        let id = match replace {
            Some(handle) => {
                let id = validate(self, handle)?;
                if self.ids[id as usize].physical == 0 {
                    take_physical(self, id)?;
                }
                id
            }
            None => {
                can_register(self)?;
                let id = allocate_id(self)?;
                take_physical(self, id)?;
                id
            }
        };
        // A newer upload for the id makes an older, unfinished one moot, and
        // so a finished one whose completion was not taken yet.
        cancel_work(self, id);
        let _vram_owner = super::vram::owner();
        let desc = copyable(desc);
        let texture = device.create_texture(&desc);
        let plan = base.as_ref().and_then(|base| plan_base(&desc, base));
        let (end_level, copy) = match (&base, &plan) {
            (Some(base), Some(plan)) => (
                plan.copy_from,
                Some(encode_base_copy(device, &texture, &desc, base, plan)),
            ),
            _ => (desc.mip_level_count, None),
        };
        let total: u64 = layouts
            .iter()
            .take(end_level as usize)
            .map(|(_, bytes_per_row, rows)| u64::from(*bytes_per_row) * u64::from(*rows))
            .sum();
        self.staged.push(StagedUpload {
            id,
            key,
            texture,
            source,
            layouts,
            level: 0,
            row: 0,
            total,
            written: 0,
            end_level,
            first_level,
            copy,
            on_complete,
        });
        Ok(handle_for(self, id))
    }

    /// A whole texture over `desc`'s levels, made and written before the call
    /// returns, touching no store.
    fn imp_make_mips(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        desc: &wgpu::TextureDescriptor<'_>,
        source: &dyn MipSource,
        base: Option<(wgpu::Texture, i32)>,
    ) -> Result<wgpu::Texture, TextureError> {
        let layouts = check_source(desc, source)?;
        let _vram_owner = super::vram::owner();
        let desc = copyable(desc);
        let texture = device.create_texture(&desc);
        let plan = base.as_ref().and_then(|base| plan_base(&desc, base));
        let end_level = match (&base, &plan) {
            (Some(base), Some(plan)) => {
                queue.submit([encode_base_copy(device, &texture, &desc, base, plan)]);
                plan.copy_from
            }
            _ => desc.mip_level_count,
        };
        for (level, (physical, bytes_per_row, rows)) in
            layouts.iter().enumerate().take(end_level as usize)
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                source.level(level as u32),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*bytes_per_row),
                    rows_per_image: Some(*rows),
                },
                *physical,
            );
        }
        Ok(texture)
    }

    fn imp_replace(&mut self, handle: u32, texture: wgpu::Texture, first_level: u32) -> Result<(), TextureError> {
        let id = validate(self, handle)?;
        cancel_work(self, id);
        bind(self, id, texture, first_level)
    }

    fn imp_vacate(&mut self, handle: u32) -> Result<(), TextureError> {
        let id = validate(self, handle)?;
        cancel_work(self, id);
        unbind(self, id);
        Ok(())
    }

    fn imp_staged_written(&self, handle: u32) -> Option<u64> {
        let id = validate(self, handle).ok()?;
        self.staged
            .iter()
            .find(|job| job.id == id)
            .map(|job| job.written)
    }

    fn imp_take_completed(&mut self) -> Vec<CompletedUpload> {
        std::mem::take(&mut self.completed)
    }

    fn imp_bytes_of(texture: &wgpu::Texture) -> u64 {
        let format = texture.format();
        let (block_width, block_height) = format.block_dimensions();
        let Some(block_size) = format.block_copy_size(None) else {
            return 0;
        };
        (0..texture.mip_level_count())
            .map(|level| {
                let physical = physical_level(texture.size(), format, level);
                u64::from(physical.width / block_width)
                    * u64::from(physical.height / block_height)
                    * u64::from(block_size)
            })
            .sum()
    }

    fn imp_staged_keys(&self) -> Vec<u128> {
        self.staged.iter().map(|job| job.key).collect()
    }

    fn imp_staged_backlog(&self) -> (usize, u64) {
        (
            self.staged.len(),
            self.staged.iter().map(|job| job.total - job.written).sum(),
        )
    }

    fn imp_advance_uploads(
        &mut self,
        queue: &wgpu::Queue,
        budget: UploadBudget,
        priority: Option<&UploadPriorityFn<'_>>,
    ) -> UploadReport {
        // One tick of the id quarantine, whether or not anything is staged.
        self.tick += 1;
        let started = std::time::Instant::now();
        let mut report = UploadReport::default();
        if self.staged.is_empty() {
            return report;
        }
        if let Some(priority) = priority {
            // Rank once per call; ties keep staging order (the sort is stable).
            self.staged.sort_by(|a, b| {
                priority(a.key)
                    .partial_cmp(&priority(b.key))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let mut finished: Vec<StagedUpload> = Vec::new();
        'jobs: while let Some(job) = self.staged.first_mut() {
            loop {
                let spent = report.bytes >= budget.bytes
                    || budget.time.is_some_and(|limit| started.elapsed() >= limit);
                if spent && report.bytes > 0 {
                    break 'jobs;
                }
                // A band is no bigger than what is left of the byte budget, nor
                // than the time left should take at the rate seen so far: the
                // clock is read between bands, so one big band would overshoot it.
                let mut room = budget.bytes.saturating_sub(report.bytes).max(1);
                if let Some(limit) = budget.time {
                    let left = limit.saturating_sub(started.elapsed()).as_nanos() as f64;
                    let rate = if self.upload_rate > 0.0 { self.upload_rate } else { FIRST_BAND_RATE };
                    room = room.min(((left * rate) as usize).max(MIN_BAND));
                }
                let band_started = std::time::Instant::now();
                // The levels a base texture supplies are copied on the GPU, in
                // one submission, before the first band is written.
                if let Some(copy) = job.copy.take() {
                    queue.submit([copy]);
                }
                let Some(written) = job.write_band(queue, room) else {
                    break;
                };
                report.bytes += written;
                let took = band_started.elapsed().as_nanos().max(1) as f64;
                if written >= MIN_BAND / 4 {
                    let rate = written as f64 / took;
                    self.upload_rate = if self.upload_rate > 0.0 {
                        self.upload_rate * 0.8 + rate * 0.2
                    } else {
                        rate
                    };
                }
            }
            // `write_band` has nothing left to write: the texture is whole.
            let job = self.staged.remove(0);
            report.finished += 1;
            finished.push(job);
        }
        // The texture is bound now. Its completion is kept for the caller to
        // run once the store's lock is released: the callback takes the
        // shared-texture table's lock, which is taken before this store's.
        for job in finished {
            self.upload_count += 1;
            bind(self, job.id, job.texture.clone(), job.first_level)
                .expect("a staged upload's physical slot was taken when it was staged");
            let handle = handle_for(self, job.id);
            self.completed.push(CompletedUpload {
                slot: handle,
                texture: job.texture,
                on_complete: job.on_complete,
            });
        }
        report.waiting = self.staged.len();
        report
    }

    fn imp_register_shared(&mut self, texture: wgpu::Texture, first_level: u32) -> Result<u32, TextureError> {
        install_new(self, texture, first_level)
    }

    fn imp_unregister(&mut self, handle: u32) -> Result<(), TextureError> {
        let id = validate(self, handle)?;
        cancel_work(self, id);
        unbind(self, id);
        self.ids[id as usize].live = false;
        // Every handle made so far is stale from here on; the entry carries the
        // new generation and nothing else.
        let generation = entry_of(self, id).generation.wrapping_add(1) & 0xFF;
        let cleared = TextureEntry { generation, ..TextureEntry::default() };
        set_entry(self, id, cleared.pack());
        let until = self.tick + u64::from(self.quarantine_ticks);
        self.quarantine.push_back((id, until));
        Ok(())
    }

    fn imp_texture(&self, handle: u32) -> Option<&wgpu::Texture> {
        let id = validate(self, handle).ok()?;
        self.ids[id as usize].texture.as_ref()
    }

    fn imp_handle_of(&self, id: u32) -> Option<u32> {
        (id != 0 && self.ids.get(id as usize).is_some_and(|record| record.live)).then(|| handle_for(self, id))
    }

    fn imp_is_live(&self, handle: u32) -> bool {
        validate(self, handle).is_ok()
    }

    fn imp_has_physical(&self, handle: u32) -> bool {
        validate(self, handle).is_ok_and(|id| self.ids[id as usize].physical != 0)
    }

    fn imp_set_sampler(&mut self, handle: u32, class: u32) -> Result<(), TextureError> {
        update_entry(self, handle, |entry| {
            if class >= texture_entry::SAMPLER_CLASS_COUNT {
                return Err(TextureError::InvalidEntry);
            }
            entry.sampler = class;
            Ok(())
        })
    }

    fn imp_set_mode(&mut self, handle: u32, mode: u32) -> Result<(), TextureError> {
        update_entry(self, handle, |entry| {
            if mode > texture_entry::MODE_MAX {
                return Err(TextureError::InvalidEntry);
            }
            entry.mode = mode;
            Ok(())
        })
    }

    fn imp_set_payload(&mut self, handle: u32, payload: u32) -> Result<(), TextureError> {
        update_entry(self, handle, |entry| {
            if payload > texture_entry::PAYLOAD_MAX {
                return Err(TextureError::InvalidEntry);
            }
            entry.payload = payload;
            Ok(())
        })
    }

    fn imp_register_tiled(&mut self, pool: u32, table: u32, base_units: u32) -> Result<u32, TextureError> {
        let pool_id = validate(self, pool)?;
        let table_id = validate(self, table)?;
        let (pool_slot, table_slot) = (entry_of(self, pool_id).physical, entry_of(self, table_id).physical);
        if pool_slot == 0 || table_slot == 0 {
            return Err(TextureError::SlotVacant);
        }
        let word1 = texture_entry::pack_tiled_word(table_slot, base_units).ok_or(TextureError::InvalidEntry)?;
        let id = allocate_id(self)?;
        // The id owns no physical slot: `physical` of the record stays 0, so releasing it gives
        // none back, and the entry names the pool's.
        let entry = TextureEntry {
            physical: pool_slot,
            generation: entry_of(self, id).generation,
            mode: texture_entry::MODE_TILED,
            ..TextureEntry::default()
        };
        // Word 1 is the table slot and the block base whole, not a level and a payload.
        set_entry(self, id, [entry.pack()[0], word1]);
        Ok(handle_for(self, id))
    }

    fn imp_changes_since(&self, cursor: TextureCursor, out: &mut Vec<TextureChange>) -> TextureCursor {
        let head = self.journal_head;
        let oldest = head - self.journal.len() as u64;
        if cursor == TextureCursor::NEW || cursor.0 < oldest || cursor.0 > head {
            out.push(TextureChange::Resync);
            return TextureCursor(head);
        }
        if cursor.0 == head {
            return cursor;
        }
        // Each id and each slot once, with its value now.
        let mut keys: Vec<u64> = self
            .journal
            .iter()
            .skip((cursor.0 - oldest) as usize)
            .map(|op| match *op {
                JournalOp::Entry(id) => u64::from(id),
                JournalOp::Physical(slot) => (1 << 32) | u64::from(slot),
            })
            .collect();
        keys.sort_unstable();
        keys.dedup();
        for key in keys {
            let index = key as u32;
            if key >> 32 == 0 {
                out.push(TextureChange::Entry { id: index, words: self.entries[index as usize] });
            } else {
                out.push(TextureChange::Physical { slot: index, texture: self.texture_at(index).cloned() });
            }
        }
        TextureCursor(head)
    }

    fn imp_register_key(&self, registry: &GpuBufferRegistry) -> Result<(), BufferRegistrationError> {
        registry.imp_register_texture_array(TEXTURE_STORE_KEY, self.physical_extent(), BufferAccess::ReadWrite)
    }
}

pub(crate) const API_GPU_ASSETS_TEXTURESTORE: pulsar_scenedb::gpu::assets::TextureStoreGpuAssetsFns = pulsar_scenedb::gpu::assets::TextureStoreGpuAssetsFns {
    new: <TextureStore as TextureStoreGpuAssetsImpl>::imp_new,
    with_reserved_slots: <TextureStore as TextureStoreGpuAssetsImpl>::imp_with_reserved_slots,
    set_id_quarantine: <TextureStore as TextureStoreGpuAssetsImpl>::imp_set_id_quarantine,
    register: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register,
    register_mips: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register_mips,
    register_mips_staged: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register_mips_staged,
    make_mips: <TextureStore as TextureStoreGpuAssetsImpl>::imp_make_mips,
    replace: <TextureStore as TextureStoreGpuAssetsImpl>::imp_replace,
    vacate: <TextureStore as TextureStoreGpuAssetsImpl>::imp_vacate,
    staged_written: <TextureStore as TextureStoreGpuAssetsImpl>::imp_staged_written,
    take_completed: <TextureStore as TextureStoreGpuAssetsImpl>::imp_take_completed,
    bytes_of: <TextureStore as TextureStoreGpuAssetsImpl>::imp_bytes_of,
    staged_keys: <TextureStore as TextureStoreGpuAssetsImpl>::imp_staged_keys,
    staged_backlog: <TextureStore as TextureStoreGpuAssetsImpl>::imp_staged_backlog,
    advance_uploads: <TextureStore as TextureStoreGpuAssetsImpl>::imp_advance_uploads,
    register_shared: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register_shared,
    unregister: <TextureStore as TextureStoreGpuAssetsImpl>::imp_unregister,
    texture: <TextureStore as TextureStoreGpuAssetsImpl>::imp_texture,
    handle_of: <TextureStore as TextureStoreGpuAssetsImpl>::imp_handle_of,
    is_live: <TextureStore as TextureStoreGpuAssetsImpl>::imp_is_live,
    has_physical: <TextureStore as TextureStoreGpuAssetsImpl>::imp_has_physical,
    set_sampler: <TextureStore as TextureStoreGpuAssetsImpl>::imp_set_sampler,
    set_mode: <TextureStore as TextureStoreGpuAssetsImpl>::imp_set_mode,
    set_payload: <TextureStore as TextureStoreGpuAssetsImpl>::imp_set_payload,
    register_tiled: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register_tiled,
    changes_since: <TextureStore as TextureStoreGpuAssetsImpl>::imp_changes_since,
    register_key: <TextureStore as TextureStoreGpuAssetsImpl>::imp_register_key,
};


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_fit_returns_disjoint_offsets_from_a_single_span() {
        let mut r = RangeList::new(1024);
        let a = r.alloc(100, 4).unwrap();
        let b = r.alloc(200, 4).unwrap();
        assert_eq!(a, 0, "first alloc starts at 0");
        assert_eq!(b, 100, "second alloc packed right after the first");
    }

    #[test]
    fn alignment_padding_is_inserted_as_free_space() {
        let mut r = RangeList::new(1024);
        let a = r.alloc(10, 4).unwrap(); // offset 0, consumes [0,10)
        assert_eq!(a, 0);
        // Next alloc at align 16 must skip to 16, leaving [10,16) as a
        // reclaimable pad rather than being silently lost.
        let b = r.alloc(8, 16).unwrap();
        assert_eq!(b, 16, "aligned alloc skips the pad rather than starting at 10");
        // A small alloc that fits exactly in the [10,16) pad must succeed,
        // proving the pad was tracked as free space (not leaked).
        let c = r.alloc(6, 1).unwrap();
        assert_eq!(c, 10, "pad space is still allocatable");
    }

    #[test]
    fn coalescing_merges_both_neighbors_on_free() {
        let mut r = RangeList::new(300);
        let a = r.alloc(100, 1).unwrap(); // [0,100)
        let b = r.alloc(100, 1).unwrap(); // [100,200)
        let c = r.alloc(100, 1).unwrap(); // [200,300)
        assert_eq!((a, b, c), (0, 100, 200));
        r.free(a, 100);
        r.free(c, 100);
        // Freeing the middle span must coalesce with BOTH neighbors into one
        // [0,300) span — provable by a single alloc of the full size.
        r.free(b, 100);
        let whole = r.alloc(300, 1);
        assert_eq!(whole, Some(0), "all three adjacent frees coalesced into one span");
    }

    #[test]
    fn exhausted_arena_returns_none() {
        let mut r = RangeList::new(16);
        assert!(r.alloc(16, 1).is_some());
        assert_eq!(r.alloc(1, 1), None, "no space left");
    }

    #[test]
    fn free_then_realloc_reuses_the_space() {
        let mut r = RangeList::new(64);
        let a = r.alloc(32, 1).unwrap();
        r.free(a, 32);
        let b = r.alloc(32, 1).unwrap();
        assert_eq!(a, b, "freed space reused by the next alloc of the same size");
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "double-free or overlapping free range")]
    fn double_free_panics_in_debug() {
        let mut r = RangeList::new(64);
        let a = r.alloc(32, 1).unwrap();
        r.free(a, 32);
        // Same range freed twice: without the guard this silently corrupts
        // the free list into two overlapping [a, a+32) spans, and a
        // subsequent alloc would hand out overlapping (aliased) offsets.
        r.free(a, 32);
    }
}
