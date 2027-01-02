#![allow(unused_imports)]
use crate::cell::CellStorage;
use crate::handle::Handle;
use crate::liveness::LivenessMask;
use crate::page::ColumnDesc;
use crate::page::LayoutError;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Number of bounds columns; cell-type-specific columns start after these.
pub const SPATIAL_COLUMNS: usize = 6;

/// User-column index of the GPU-mirrored transform column on cells built
/// with [`SpatialCell::with_transform`].
pub const TRANSFORM_COLUMN: usize = SPATIAL_COLUMNS;

/// GPU-mirrored per-instance metadata (M3-α, C5 amendment): cull's
/// token→mesh link. Mirrors row-indexed, beside the transform column, to
/// `gpu::SceneGpuStore`'s instance-info SSBO via `write_instance_info` (the
/// GPU mirror itself lives in `gpu::scene_store` — this type is plain Pod
/// data and stays graphics-free, CONTRACTS C0).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "reflection", derive(pulsar_reflection::Reflectable))]
pub struct InstanceInfo {
    pub mesh_index: u32, // @0 — MeshRegistry index (LOD 0 entry per R9)
    pub flags: u32,      // @4 — bit 0 reserved: near-clip CPU twin (M3-β); rest 0
}

#[doc(hidden)]  const _: () = assert!(std::mem::size_of::<InstanceInfo>() == 8);

// SAFETY: two `u32`s, so all-zero bytes are a value; `Copy`, no `Drop`.
unsafe impl crate::page::Pod for InstanceInfo {}

/// User-column index of the GPU-mirrored instance-info column on cells built
/// with [`SpatialCell::with_transform`] (C5 amendment, M3-α).
pub const INSTANCE_INFO_COLUMN: usize = SPATIAL_COLUMNS + 1;

/// Six inward-normal frustum planes (spec §8.1 frustum query input).
#[derive(Copy, Clone, Debug)]
pub struct Frustum {
    pub planes: [[f32; 4]; 6],
}

/// CellStorage + spatial bounds columns + the §8 query.
///
/// `query_aabb` is the **scalar reference implementation**: M1b's SIMD paths
/// (AVX2/AVX-512/NEON) must produce bit-identical output buffers.
pub struct SpatialCell {
    #[doc(hidden)] pub storage: CellStorage,
    #[cfg(feature = "telemetry")]
    #[doc(hidden)] pub telemetry_cell_id: u32,
}

impl SpatialCell {
    pub fn storage(&self) -> &CellStorage {
        &self.storage
    }

    pub fn storage_mut(&mut self) -> &mut CellStorage {
        &mut self.storage
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SpatialCellSpatialFns via (crate::boundary::api().spatial_spatialcell);
    impl SpatialCell {
        pub fn new(capacity: u32) -> Result<SpatialCell, LayoutError>;
        pub fn alloc(&mut self, bounds: Aabb) -> Option<Handle>;
        /// A spatial cell that also carries a token-registered `[f32; 16]`
        /// transform column (user column [`TRANSFORM_COLUMN`]) and a
        /// token-registered [`InstanceInfo`] column (user column
        /// [`INSTANCE_INFO_COLUMN`], M3-α C5 amendment — cull's token→mesh link)
        /// so it can be registered with `gpu::SceneGpuStore` (which resolves both
        /// mirrored columns token-keyed). Columns: `[6×f32 @0-5, [f32;16] @6,
        /// InstanceInfo @7]`. Stride: 6×4 + 64 + 8 = 96 B ≤ the C2 128 B ceiling.
        pub fn with_transform(capacity: u32) -> Result<SpatialCell, LayoutError>;
        /// Spec §8.2 predicate over all physical rows, writing positionally
        /// aligned row tokens into `out` (spec §8.3): `out[row] = row` on hit,
        /// `NULL_ROW` on miss/dead. `out.len()` must be ≥ `rows_in_use()`.
        /// Returns the hit count. Allocates nothing (spec §8.1).
        ///
        /// Entries `out[rows_in_use()..]` (when `out` is larger than the live
        /// frontier) are **left unchanged** — not zeroed or sentinel-filled.
        /// Re-using an oversized scratch buffer across frames is safe as long as
        /// the caller only reads `out[0..rows_in_use()]`. M1b SIMD paths must
        /// replicate this: no full-buffer clear is performed.
        ///
        /// # Float semantics
        ///
        /// All comparisons use Rust's `<=`/`>=`, which are IEEE 754 **ordered**
        /// comparisons: a NaN bound makes every comparison false, so the row is a
        /// miss. M1b SIMD paths must use **ordered** comparison predicates
        /// (e.g. `_CMP_LE_OQ`/`_CMP_GE_OQ` in AVX, `fcmle`/`fcmge` in NEON) — not
        /// unordered variants — to stay bit-identical to this reference.
        ///
        /// Allocates a per-call liveness `Vec<u64>` snapshot. The §8.1 no-allocation
        /// contract is honored end-to-end by [`Self::query_aabb_in`]: harvest calls
        /// that with words captured into a `Scratchpad` buffer (M2b). This wrapper
        /// captures into a local `Vec` and delegates — kept for callers outside the
        /// harvest path (tests, tools) that don't need the no-alloc discipline.
        pub fn query_aabb(&self, q: &Aabb, out: &mut [u32]) -> u32;
        /// Identical to [`Self::query_aabb`] but scans against caller-provided
        /// liveness words instead of capturing its own snapshot (spec §8.1
        /// no-allocation query path). `liveness_words` must cover rows `0..len`
        /// (`liveness_words.len() == rows_in_use().div_ceil(64)`); typically
        /// produced by `LivenessSnapshot::capture_words` into a `Scratchpad`
        /// u64 buffer. `out.len()` must be ≥ `rows_in_use()`.
        ///
        /// C4 frame-validity contract: `liveness_words` must be captured in the
        /// SAME frame phase as this query, after the phase-boundary fence, and the
        /// returned row tokens are valid for the issuing frame only — compaction
        /// at the boundary invalidates both. A stale under-sized words slice fails
        /// fast (index panic in the kernel), never silently; freshness itself is
        /// the caller's contract (the harvest pipeline recaptures per cell per
        /// frame).
        pub fn query_aabb_in(&self, q: &Aabb, liveness_words: &[u64], out: &mut [u32]) -> u32;
        /// Frustum query (§8.1). Same positional-token output contract as
        /// `query_aabb` (`out[r] = r` on pass, `NULL_ROW` on cull/dead;
        /// `out[rows_in_use()..]` untouched).
        ///
        /// Float semantics: `dot >= 0.0` is an ordered comparison — a NaN plane
        /// normal makes the dot NaN, which compares false, so the row is culled.
        /// M1b SIMD arms must use ordered predicates (`_CMP_GE_OQ` in AVX2).
        ///
        /// Allocates a per-call liveness `Vec<u64>` snapshot; harvest uses
        /// [`Self::query_frustum_in`] with `Scratchpad` words instead — §8.1.
        pub fn query_frustum(&self, f: &Frustum, out: &mut [u32]) -> u32;
        /// Identical to [`Self::query_frustum`] but scans against caller-provided
        /// liveness words instead of capturing its own snapshot (spec §8.1
        /// no-allocation query path). `liveness_words` must cover rows `0..len`
        /// (`liveness_words.len() == rows_in_use().div_ceil(64)`). `out.len()`
        /// must be ≥ `rows_in_use()`.
        ///
        /// C4 frame-validity contract: `liveness_words` must be captured in the
        /// SAME frame phase as this query, after the phase-boundary fence, and the
        /// returned row tokens are valid for the issuing frame only — compaction
        /// at the boundary invalidates both. A stale under-sized words slice fails
        /// fast (index panic in the kernel), never silently; freshness itself is
        /// the caller's contract (the harvest pipeline recaptures per cell per
        /// frame).
        pub fn query_frustum_in(&self, f: &Frustum, liveness_words: &[u64], out: &mut [u32]) -> u32;
        #[cfg(feature = "telemetry")]
        pub fn set_telemetry_cell_id(&mut self, id: u32);
        /// Bench-only seam: identical to [`Self::query_aabb`] except it calls
        /// `crate::simd::aabb_scan_scalar` directly instead of the runtime
        /// dispatcher (`crate::simd::aabb_scan`). Not public API — exists solely
        /// because the dispatcher's backend choice is an internal
        /// `is_x86_feature_detected!` check that cannot be forced to the scalar
        /// arm from outside the crate, and `benches/scenedb_bench.rs`'s
        /// `scalar_aabb_scan_*` needs a genuine (non-AVX2) scalar measurement to
        /// pair against `dispatched_aabb_scan_*`.
        #[doc(hidden)]
        pub fn query_aabb_scalar_for_bench(&self, q: &Aabb, out: &mut [u32]) -> u32;
        /// Bench-only seam: identical to [`Self::query_frustum`] except it calls
        /// `crate::simd::frustum_scan_scalar` directly instead of the runtime
        /// dispatcher (`crate::simd::frustum_scan`). Not public API — same
        /// rationale as [`Self::query_aabb_scalar_for_bench`]: the dispatcher
        /// cannot be forced to the scalar arm from outside the crate, and T7's
        /// scaling study needs a real scalar/dispatched delta for both kernels.
        #[doc(hidden)]
        pub fn query_frustum_scalar_for_bench(&self, f: &Frustum, out: &mut [u32]) -> u32;
        pub fn free(&mut self, handle: Handle) -> bool;
        pub fn compact(&mut self);
        pub fn row_of(&self, handle: Handle) -> Option<u32>;
        pub fn rows_in_use(&self) -> u32;
        pub fn live_count(&self) -> u32;
        pub fn liveness(&self) -> &LivenessMask;
    }
}
