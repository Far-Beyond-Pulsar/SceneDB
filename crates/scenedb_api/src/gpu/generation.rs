#![allow(unused_imports)]


/// The lone **slot-indexed** buffer (M2a §3): mirrors
/// `HandleRegistry::generations()` so the GPU validates handles against VRAM
/// exclusively (C6). Sized to max slots ever allocated — can exceed live
/// count after churn; `u32::MAX` tombstones upload as-is and are never
/// reissued.
pub struct GenerationBuffer {
    #[doc(hidden)] pub buf: wgpu::Buffer,
    #[doc(hidden)] pub max_slots: u32,
}

impl GenerationBuffer {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    pub fn max_slots(&self) -> u32 {
        self.max_slots
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GenerationBufferGpuGenerationFns via (crate::boundary::api().gpu_generation_generationbuffer);
    impl GenerationBuffer {
        pub fn new(device: &wgpu::Device, max_slots: u32) -> GenerationBuffer;
        /// Retirement write: the new generation must land here BEFORE the slot
        /// returns to the free pool (C6) — `SceneGpuStore::retire_all` owns that
        /// ordering.
        pub fn write(&self, queue: &wgpu::Queue, slot: u32, generation: u32);
        /// Bulk upload from the CPU-authoritative registry (init / Test 14).
        pub fn rebuild(&self, queue: &wgpu::Queue, generations: &[u32]);
        /// Bulk upload from the CPU-authoritative registry into ONE region of the
        /// slot space (M2b-α §2 `register_cell`): the multi-cell analogue of
        /// [`Self::rebuild`], offset by the cell's `region_base` slot.
        pub fn rebuild_region(&self, queue: &wgpu::Queue, region_base: u32, generations: &[u32]);
    }
}
