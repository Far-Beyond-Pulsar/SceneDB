//! `ComponentId`-addressable growable GPU columns, for `#[gpu]` fields
//! mirrored through [`crate::gpu::world_mirror`] — `World`'s entity count has
//! no ceiling, so a buffer registered at a fixed capacity (`SceneBuffer<T>`,
//! via [`super::SceneGpuStore::register_gpu_buffer`]) is a guaranteed
//! eventual panic for long-running or entity-heavy worlds. This module gives
//! that registration path a growable alternative built on
//! [`super::DynamicGpuBuffer`]'s grow-and-copy mechanics.
//!
//! Cell-mirrored `#[gpu]` columns (the `CellStorage`/`Handle` path) are
//! unaffected — `RegionPool`-based cells are already capacity-planned
//! deliberately, and keep using [`super::SceneGpuStore::register_gpu_buffer`]
//! exactly as before. This is additive, scoped to World-mirrored columns.
#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::growable_scene_buffer::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::gpu::dynamic_buffer::{CapacityError, DynamicGpuBuffer};
use crate::page::Pod;
use std::any::Any;
use std::sync::{Arc, RwLock};









#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
        let (device, queue) = crate::gpu::test_device()?;
        Some((Arc::new(device), Arc::new(queue)))
    }

    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
        let _vram_owner = crate::gpu::vram::owner();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, bytes);
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
        let data = slice.get_mapped_range().expect("mapped range").to_vec();
        staging.unmap();
        data
    }

    #[test]
    fn write_past_capacity_grows_transparently_and_preserves_prior_rows() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: GrowableSceneBuffer<u32> = GrowableSceneBuffer::new(Arc::clone(&device), "test", 2, None);
        assert_eq!(buf.capacity(), 2);
        assert_eq!(buf.epoch(), 0);

        buf.write_row_growing(&queue, 0, &[111]).expect("row 0 fits initial capacity");
        buf.write_row_growing(&queue, 1, &[222]).expect("row 1 fits initial capacity");

        // Row 100 is way past capacity 2 -- must grow transparently, not panic.
        buf.write_row_growing(&queue, 100, &[999]).expect("must grow, not fail (no max_capacity set)");
        assert!(buf.capacity() > 100);
        assert!(buf.epoch() >= 1);

        let mut readback_bytes = Vec::new();
        buf.with_buffer(&mut |b| {
            readback_bytes = readback(&device, &queue, b, (buf.capacity() as u64) * 4);
        });
        let at = |row: usize| -> u32 {
            u32::from_ne_bytes(readback_bytes[row * 4..row * 4 + 4].try_into().unwrap())
        };
        assert_eq!(at(0), 111, "row 0 must survive the growth-triggering write");
        assert_eq!(at(1), 222, "row 1 must survive the growth-triggering write");
        assert_eq!(at(100), 999);
    }

    #[test]
    fn max_capacity_ceiling_is_still_honored_through_the_growing_write_path() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: GrowableSceneBuffer<u32> = GrowableSceneBuffer::new(Arc::clone(&device), "test", 2, Some(4));

        buf.write_row_growing(&queue, 3, &[1]).expect("row 3 fits within max_capacity 4");
        let err = buf
            .write_row_growing(&queue, 10, &[1])
            .expect_err("row 10 exceeds max_capacity 4 -- must error, not silently drop the write");
        assert_eq!(err.max, 4);
    }

    #[test]
    fn reserve_moves_growth_off_the_write_path() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: GrowableSceneBuffer<u32> = GrowableSceneBuffer::new(Arc::clone(&device), "test", 2, None);

        buf.reserve(&queue, 500).expect("reserve");
        assert!(buf.capacity() >= 500);
        let epoch_after_reserve = buf.epoch();

        // Every write in the reserved batch must land with zero further growth.
        for row in 0..500u32 {
            buf.write_row_growing(&queue, row, &[row]).expect("within reserved capacity");
        }
        assert_eq!(buf.epoch(), epoch_after_reserve, "a fully-reserved batch must trigger no further reallocation");
    }

    #[test]
    fn shrink_to_fit_reclaims_capacity_through_the_dispatch_trait() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: GrowableSceneBuffer<u32> = GrowableSceneBuffer::new(Arc::clone(&device), "test", 2, None);
        buf.write_row_growing(&queue, 999, &[42]).expect("grow");
        let grown_capacity = buf.capacity();

        let dispatch: &dyn GrowableGpuBufferDispatch = &buf;
        let shrank = dispatch.shrink_to_fit(&queue, 999, 1.0);
        assert!(shrank);
        assert!(buf.capacity() < grown_capacity);
        assert_eq!(buf.capacity(), 1000);

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 1000 * 4));
        assert_eq!(u32::from_ne_bytes(bytes[999 * 4..999 * 4 + 4].try_into().unwrap()), 42);
    }
}
