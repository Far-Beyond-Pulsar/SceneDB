#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::generation::*;
#[allow(unused_imports)]
use crate::imps::*;
// M2a §3: slot-indexed SSBO mirroring HandleRegistry::generations()



pub(crate) trait GenerationBufferGpuGenerationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(device: &wgpu::Device, max_slots: u32) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_write(&self, queue: &wgpu::Queue, slot: u32, generation: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild(&self, queue: &wgpu::Queue, generations: &[u32]);
    #[allow(dead_code, clippy::all)]
    fn imp_rebuild_region(&self, queue: &wgpu::Queue, region_base: u32, generations: &[u32]);
}

impl GenerationBufferGpuGenerationImpl for GenerationBuffer {
     fn imp_new(device: &wgpu::Device, max_slots: u32) -> Self {
        let _vram_owner = super::vram::owner();
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scenedb-generations"),
            size: max_slots as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self { buf, max_slots }
    }

    /// Retirement write: the new generation must land here BEFORE the slot
    /// returns to the free pool (C6) — `SceneGpuStore::retire_all` owns that
    /// ordering.
     fn imp_write(&self, queue: &wgpu::Queue, slot: u32, generation: u32) {
        assert!(slot < self.max_slots, "slot {slot} beyond generation-buffer capacity {}", self.max_slots);
        queue.write_buffer(&self.buf, slot as u64 * 4, &generation.to_le_bytes());
    }

    /// Bulk upload from the CPU-authoritative registry (init / Test 14).
     fn imp_rebuild(&self, queue: &wgpu::Queue, generations: &[u32]) {
        assert!(generations.len() as u32 <= self.max_slots);
        queue.write_buffer(&self.buf, 0, super::as_bytes(generations));
    }

    /// Bulk upload from the CPU-authoritative registry into ONE region of the
    /// slot space (M2b-α §2 `register_cell`): the multi-cell analogue of
    /// [`Self::rebuild`], offset by the cell's `region_base` slot.
     fn imp_rebuild_region(&self, queue: &wgpu::Queue, region_base: u32, generations: &[u32]) {
        assert!(region_base as u64 + generations.len() as u64 <= self.max_slots as u64);
        queue.write_buffer(&self.buf, region_base as u64 * 4, super::as_bytes(generations));
    }

}

pub(crate) const API_GPU_GENERATION_GENERATIONBUFFER: pulsar_scenedb::gpu::generation::GenerationBufferGpuGenerationFns = pulsar_scenedb::gpu::generation::GenerationBufferGpuGenerationFns {
    new: <GenerationBuffer as GenerationBufferGpuGenerationImpl>::imp_new,
    write: <GenerationBuffer as GenerationBufferGpuGenerationImpl>::imp_write,
    rebuild: <GenerationBuffer as GenerationBufferGpuGenerationImpl>::imp_rebuild,
    rebuild_region: <GenerationBuffer as GenerationBufferGpuGenerationImpl>::imp_rebuild_region,
};

