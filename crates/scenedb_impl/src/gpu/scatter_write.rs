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
#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::scatter_write::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::gpu::DynamicGpuBuffer;
const SHADER_SRC: &str = r#"
// `[words per element, count, rows.., values..]` (`ScatterBatch`).
@group(0) @binding(0) var<storage, read> block: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination: array<u32>;

@compute @workgroup_size(64)
fn scatter_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let each = block[0];
    let count = block[1];
    if (i >= count) {
        return;
    }
    let source = 2u + count + i * each;
    let target_word = block[2u + i] * each;
    for (var w: u32 = 0u; w < each; w = w + 1u) {
        destination[target_word + w] = block[source + w];
    }
}
"#;

pub(crate) trait ScatterWritePipelineGpuScatterWriteImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(device: &wgpu::Device) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_submit(&self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &ScatterBatch);
}

impl ScatterWritePipelineGpuScatterWriteImpl for ScatterWritePipeline {
     fn imp_new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scenedb-scatter-write-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SRC.into()),
        });
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scenedb-scatter-write-bgl"),
            entries: &[storage(0, true), storage(1, false)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scenedb-scatter-write-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scenedb-scatter-write-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("scatter_write"),
            compilation_options: Default::default(),
            cache: None,
        });
        // Capacity 1, not 0: a zero-sized buffer is invalid.
        let upload = std::sync::Mutex::new(DynamicGpuBuffer::new(device, "scenedb-scatter-write-upload", 1));
        Self { pipeline, bind_group_layout, upload }
    }

     fn imp_submit(&self, device: &wgpu::Device, queue: &wgpu::Queue, batch: &ScatterBatch) {
        if batch.jobs.is_empty() {
            return;
        }
        profiling::profile_scope_loc!("ScatterWritePipeline::submit");
        let mut upload = self.upload.lock().expect("ScatterWritePipeline upload lock poisoned");
        upload
            .ensure_capacity(device, queue, batch.words.len() as u32)
            .expect("the scatter upload has no max_capacity -- growth cannot fail");
        upload.write(queue, 0, &batch.words);

        let bytes = |words: usize| words as u64 * 4;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("scenedb-scatter-write-encoder"),
        });
        for job in &batch.jobs {
            // The count and the rows, after the element's size.
            encoder.copy_buffer_to_buffer(
                upload.buffer(),
                bytes(job.words.start + 1),
                &job.flushed,
                0,
                bytes(job.count as usize + 1),
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scenedb-scatter-write-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            for job in &batch.jobs {
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("scenedb-scatter-write-bg"),
                    layout: &self.bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: upload.buffer(),
                                offset: bytes(job.words.start),
                                size: std::num::NonZeroU64::new(bytes(job.words.len())),
                            }),
                        },
                        wgpu::BindGroupEntry { binding: 1, resource: job.destination.as_entire_binding() },
                    ],
                });
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(job.count.div_ceil(64), 1, 1);
            }
        }
        queue.submit([encoder.finish()]);
    }

}

pub(crate) const API_GPU_SCATTER_WRITE_SCATTERWRITEPIPELINE: pulsar_scenedb::gpu::scatter_write::ScatterWritePipelineGpuScatterWriteFns = pulsar_scenedb::gpu::scatter_write::ScatterWritePipelineGpuScatterWriteFns {
    new: <ScatterWritePipeline as ScatterWritePipelineGpuScatterWriteImpl>::imp_new,
    submit: <ScatterWritePipeline as ScatterWritePipelineGpuScatterWriteImpl>::imp_submit,
};
