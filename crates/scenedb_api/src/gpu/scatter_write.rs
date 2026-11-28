//! GPU-side scatter-write compute pass (SceneDB#39).
//!
//! [`super::DirtyTrackedSceneBuffer::flush`]'s run-coalescing only reduces
//! `queue.write_buffer` call count when dirty rows are *adjacent*. Real
//! churn workloads (entities despawning/respawning keyed by entity index,
//! not spatial or temporal locality) routinely dirty rows scattered roughly
//! uniformly across the whole capacity — for which coalescing produces
//! close to one run per dirty row, i.e. one `queue.write_buffer` call per
//! row, no better than writing immediately. Measured, not assumed: isolating
//! despawn/insert cost from flush cost at 100k entities/10% churn found
//! despawn+insert together cost under 1% of the per-frame total; the other
//! 99%+ was `flush_gpu_mirror` itself, at ~28ms/frame for exactly this
//! reason (roughly 20,000 individual `write_buffer` calls across two
//! deferred columns, each costing the ~1.4µs/call `write_buffer` itself
//! already measured to cost — see `world_mirror_scale.rs`'s Scenario 4).
//!
//! This moves the scatter itself onto the GPU: every dirty (row, value) pair
//! is packed into two flat, contiguous host-side arrays — `indices` (one
//! `u32` per dirty row) and `values` (that row's element, as `u32` words) —
//! uploaded via exactly two `queue.write_buffer` calls regardless of how
//! many rows are dirty or how scattered they are, then one compute dispatch
//! writes each value to `destination[indices[i]]`. Host-side cost becomes
//! O(dirty count) of cheap CPU packing plus a small, *constant* number of
//! GPU calls, instead of O(dirty count) GPU calls.
//!
//! # One pipeline, every element type
//!
//! The shader has no notion of `T` — it treats every buffer as `array<u32>`
//! and copies a runtime `words_per_element` count per invocation. This
//! requires `size_of::<T>()` to be a multiple of 4 bytes, true for every
//! `Pod` type actually used through the World-mirror path in this crate
//! (`u32`, `[f32; 16]`, and the derive's packed structs — all-`#[gpu]`-field
//! aggregates of such types). [`ScatterWritePipeline::new`] doesn't assert
//! this itself (it has no `T` in scope); [`super::DirtyTrackedSceneBuffer::new`]
//! does, at construction, so a misuse fails immediately and loudly rather
//! than corrupting unrelated words at flush time.
#![allow(unused_imports)]


/// One compute pipeline + its small persistent uniform buffer. Cheap to own
/// per [`super::DirtyTrackedSceneBuffer`] (created once at column
/// registration, not per flush) — not shared globally across columns, to
/// avoid cross-device/cross-column lifetime plumbing for a cost that's
/// already amortized over the column's entire lifetime.
pub struct ScatterWritePipeline {
    #[doc(hidden)] pub pipeline: wgpu::ComputePipeline,
    #[doc(hidden)] pub bind_group_layout: wgpu::BindGroupLayout,
    /// 8 bytes (`words_per_element: u32, dirty_count: u32`), rewritten via
    /// `queue.write_buffer` before every dispatch — one persistent buffer
    /// reused forever, not recreated per call.
    #[doc(hidden)] pub params_buf: wgpu::Buffer,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ScatterWritePipelineGpuScatterWriteFns via (crate::boundary::api().gpu_scatter_write_scatterwritepipeline);
    impl ScatterWritePipeline {
        pub fn new(device: &wgpu::Device) -> ScatterWritePipeline;
        /// Writes `indices[0..dirty_count]` (one `u32` per dirty row) to
        /// `destination`, `words_per_element` words at a time, reading each
        /// row's data from `values[0..dirty_count * words_per_element]` in the
        /// same order as `indices`. Caller owns growing `indices`/`values` to
        /// fit `dirty_count`, and `destination` to cover every row named in
        /// `indices` — this type only knows about buffers and counts, not row/
        /// capacity semantics.
        pub fn dispatch(&self, device: &wgpu::Device, queue: &wgpu::Queue, indices: &wgpu::Buffer, values: &wgpu::Buffer, destination: &wgpu::Buffer, words_per_element: u32, dirty_count: u32);
    }
}
