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
//! This moves the scatter itself onto the GPU: a column's dirty rows and their
//! values are packed into one block of `u32` words, and one compute dispatch
//! writes each value to `destination[row]`.
//!
//! # One upload and one submit, every column
//!
//! A component has a dozen columns, and objects coming and going dirty all of
//! them. An upload, an encoder and a submit of its own for each column made
//! that a fixed cost per changed column (2 to 5 ms a frame while a level
//! streamed). So a flush gathers every column's block in a [`ScatterBatch`],
//! and [`ScatterWritePipeline::submit`] sends them together: one
//! `queue.write_buffer`, one compute pass with one dispatch per column, one
//! submit. The pipeline and the upload buffer belong to the store.
//!
//! # One pipeline, every element type
//!
//! The shader has no notion of `T` — it treats every buffer as `array<u32>`
//! and copies a runtime `words_per_element` count per invocation. This
//! requires `size_of::<T>()` to be a multiple of 4 bytes, true for every
//! `Pod` type actually used through the World-mirror path in this crate
//! (`u32`, `[f32; 16]`, and the derive's packed structs — all-`#[gpu]`-field
//! aggregates of such types). [`super::DirtyTrackedSceneBuffer::new`] asserts
//! it, at construction, so a misuse fails immediately and loudly rather
//! than corrupting unrelated words at flush time.
#![allow(unused_imports)]
use crate::page::Pod;

/// The scattered rows of one flush: a block of words for each column.
///
/// A block is `[words per element, count, row 0, row 1, .., value 0, value 1,
/// ..]`, starting where a storage binding may.
#[derive(Default)]
pub struct ScatterBatch {
    #[doc(hidden)] pub words: Vec<u32>,
    #[doc(hidden)] pub jobs: Vec<ScatterJob>,
}

/// One column's block, and where it goes.
#[doc(hidden)] pub struct ScatterJob {
    /// Its first word and how many it has.
    #[doc(hidden)] pub words: std::ops::Range<usize>,
    #[doc(hidden)] pub count: u32,
    #[doc(hidden)] pub destination: wgpu::Buffer,
    /// Takes `[count, row 0, row 1, ..]` (`super::FlushedRows`).
    #[doc(hidden)] pub flushed: wgpu::Buffer,
}

impl ScatterBatch {
    /// The words before a block's rows.
    #[doc(hidden)] pub const HEADER: usize = 2;
    /// 256 bytes: the largest `min_storage_buffer_offset_alignment` there is.
    const ALIGN: usize = 64;

    /// Have `rows` of `destination` written with their `value`, and listed in
    /// `flushed`. Both buffers cover them already, and `T` is whole words.
    pub fn push<T: Pod>(
        &mut self,
        rows: &[u32],
        value: impl Fn(u32) -> T,
        destination: &wgpu::Buffer,
        flushed: &wgpu::Buffer,
    ) {
        let each = std::mem::size_of::<T>() / 4;
        let first = self.words.len().next_multiple_of(Self::ALIGN);
        let values = first + Self::HEADER + rows.len();
        self.words.resize(first, 0);
        self.words.extend([each as u32, rows.len() as u32]);
        self.words.extend_from_slice(rows);
        self.words.resize(values + rows.len() * each, 0);
        for (&row, words) in rows.iter().zip(self.words[values..].chunks_exact_mut(each)) {
            let value = value(row);
            // SAFETY: `words` is `size_of::<T>()` bytes long, and `T: Pod` is
            // plain bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    std::ptr::from_ref(&value).cast::<u8>(),
                    words.as_mut_ptr().cast::<u8>(),
                    std::mem::size_of::<T>(),
                );
            }
        }
        self.jobs.push(ScatterJob {
            words: first..self.words.len(),
            count: rows.len() as u32,
            destination: destination.clone(),
            flushed: flushed.clone(),
        });
    }
}

/// The compute pipeline that writes a [`ScatterBatch`], and the buffer the
/// batch is uploaded to. One per [`super::SceneGpuStore`].
pub struct ScatterWritePipeline {
    #[doc(hidden)] pub pipeline: wgpu::ComputePipeline,
    #[doc(hidden)] pub bind_group_layout: wgpu::BindGroupLayout,
    /// As large as the largest batch so far needed.
    #[doc(hidden)] pub upload: std::sync::Mutex<super::DynamicGpuBuffer<u32>>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ScatterWritePipelineGpuScatterWriteFns via (crate::boundary::api().gpu_scatter_write_scatterwritepipeline);
    impl ScatterWritePipeline {
        pub fn new(device: &wgpu::Device) -> ScatterWritePipeline;
        /// Uploads `batch` and submits the pass that writes it. Nothing for an
        /// empty batch.
        pub fn submit(&self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &ScatterBatch);
    }
}
