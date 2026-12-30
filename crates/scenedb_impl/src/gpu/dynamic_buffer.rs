//! A plain, row-count-agnostic growable SSBO — no `ComponentId`, no
//! `Entity`, no dirty-tracking, no region/cell concept. For pipeline-owned
//! GPU data whose length is decided by a compute pass each frame
//! (visibility lists, compacted indices, indirect draw args) rather than by
//! `World`'s entity count — see the "GPU-native fields on World entities"
//! README section for the full boundary this type exists to formalize:
//! that class of data is explicitly **not** what `#[gpu]` component fields
//! (`gpu::world_mirror`) are for, and previously had no supported home in
//! this crate at all, forcing every consumer to hand-roll their own growable
//! buffer (e.g. Helio's own `GrowableBuffer<T>`, built with no relationship
//! to this crate).
//!
//! A separate, `ComponentId`-addressable growable column type for
//! World-mirrored `#[gpu]` fields (tracked upstream) is expected to share
//! this type's grow-and-copy mechanics rather than reimplementing them — the
//! two differ only in whether they're reachable through `SceneGpuStore` by
//! type, not in how they grow.
#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::dynamic_buffer::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::page::Pod;
use std::marker::PhantomData;



pub(crate) trait CapacityErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl CapacityErrorDisplayImpl for CapacityError {
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "requested capacity {} exceeds configured max_capacity {}",
            self.requested, self.max
        )
    }
}

pub(crate) const API_GPU_DYNAMIC_BUFFER_CAPACITYERROR_DISPLAY: pulsar_scenedb::gpu::dynamic_buffer::CapacityErrorDisplayFns = pulsar_scenedb::gpu::dynamic_buffer::CapacityErrorDisplayFns {
    fwd_display_fmt: <CapacityError as CapacityErrorDisplayImpl>::imp_fwd_display_fmt,
};





fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

#[cfg(test)]
mod elem_align_tests {
    use super::elem_align;

    #[test]
    fn matches_hand_worked_cases() {
        assert_eq!(elem_align::<u8>(), 4, "1-byte T needs 4 elements to guarantee a 4-byte-aligned byte address");
        assert_eq!(elem_align::<[u8; 2]>(), 2, "2-byte T needs 2 elements");
        assert_eq!(elem_align::<[u8; 3]>(), 4, "3-byte T: gcd(3,4)=1, needs 4 elements (12 bytes)");
        assert_eq!(elem_align::<u32>(), 1, "4-byte T is already always aligned — no padding needed");
        assert_eq!(elem_align::<[u8; 16]>(), 1, "any multiple of 4 is already always aligned");
    }
}





#[cfg(test)]
mod tests {
    use super::*;

    fn test_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        crate::gpu::test_device()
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
    fn grow_preserves_existing_contents_and_bumps_epoch_exactly_once() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut buf: DynamicGpuBuffer<u32> = DynamicGpuBuffer::new(&device, "test", 4);
        assert_eq!(buf.capacity(), 4);
        assert_eq!(buf.epoch(), 0);

        buf.write(&queue, 0, &[10, 20, 30, 40]);

        // Grow past capacity -- must copy the existing 4 rows forward.
        let grew = buf.ensure_capacity(&device, &queue, 10).expect("grow");
        assert!(grew, "10 > capacity 4 -- must have reallocated");
        assert!(buf.capacity() >= 10);
        assert_eq!(buf.epoch(), 1);

        let bytes = readback(&device, &queue, buf.buffer(), 4 * 4);
        let values: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(values, vec![10, 20, 30, 40], "grow must preserve existing rows");

        // A second call within the already-grown capacity must be a no-op.
        let grew_again = buf.ensure_capacity(&device, &queue, 8).expect("no-op grow");
        assert!(!grew_again, "8 <= already-grown capacity -- must not reallocate again");
        assert_eq!(buf.epoch(), 1, "epoch must not bump on a no-op ensure_capacity");

        // New rows are writable and readable after growth.
        buf.write(&queue, 4, &[50]);
        let bytes = readback(&device, &queue, buf.buffer(), 5 * 4);
        let last = u32::from_ne_bytes(bytes[16..20].try_into().unwrap());
        assert_eq!(last, 50);
    }

    #[test]
    fn max_capacity_is_a_hard_ceiling_not_a_silent_clamp() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut buf: DynamicGpuBuffer<u32> = DynamicGpuBuffer::new(&device, "test", 4).with_max_capacity(8);

        let err = buf
            .ensure_capacity(&device, &queue, 100)
            .expect_err("100 > max_capacity 8 -- must error, not clamp silently");
        assert_eq!(err.requested, 100);
        assert_eq!(err.max, 8);
        assert_eq!(buf.capacity(), 4, "a failed grow must leave the buffer completely unchanged");
        assert_eq!(buf.epoch(), 0);

        // A request within the ceiling still succeeds and is clamped to
        // exactly max_capacity when doubling would otherwise overshoot it.
        buf.ensure_capacity(&device, &queue, 6).expect("within ceiling");
        assert_eq!(buf.capacity(), 8, "doubling 4->8 exactly hits max_capacity");
    }

    #[test]
    fn device_max_buffer_size_is_a_real_ceiling_not_a_hard_panic() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        // No explicit max_capacity -- this is exactly the World-mirror
        // default (register_gpu_columns_growable never sets one). Request
        // something absurdly larger than any real device's max_buffer_size
        // (u32 elements at 4 bytes each -> ~16 TiB) -- must come back as a
        // normal Err, never a wgpu validation panic.
        let mut buf: DynamicGpuBuffer<u32> = DynamicGpuBuffer::new(&device, "test", 4);
        let device_limit_rows = device.limits().max_buffer_size / 4;
        let err = buf
            .ensure_capacity(&device, &queue, u32::MAX)
            .expect_err("must error via the device's own max_buffer_size, not panic inside wgpu");
        assert_eq!(err.requested, u32::MAX);
        assert_eq!(err.max as u64, device_limit_rows.min(u32::MAX as u64));
        assert_eq!(buf.capacity(), 4, "a failed grow must leave the buffer completely unchanged");
    }

    #[test]
    fn reserve_grows_ahead_of_any_write_and_is_a_true_no_op_once_satisfied() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut buf: DynamicGpuBuffer<u32> = DynamicGpuBuffer::new(&device, "test", 4);
        buf.reserve(&device, &queue, 1000).expect("reserve");
        assert!(buf.capacity() >= 1000);
        let epoch_after_reserve = buf.epoch();

        // Writes within the reserved capacity must never trigger growth.
        buf.write(&queue, 999, &[42]);
        assert_eq!(buf.epoch(), epoch_after_reserve, "a write within reserved capacity must not grow");

        // A second reserve for less than what's already there is a no-op.
        buf.reserve(&device, &queue, 10).expect("no-op reserve");
        assert_eq!(buf.epoch(), epoch_after_reserve);
    }

    #[test]
    fn shrink_to_fit_reclaims_capacity_and_preserves_the_surviving_prefix() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let mut buf: DynamicGpuBuffer<u32> = DynamicGpuBuffer::new(&device, "test", 4);
        buf.ensure_capacity(&device, &queue, 1000).expect("grow to 1000+");
        let grown_capacity = buf.capacity();
        buf.write(&queue, 0, &[111, 222, 333]);

        let shrank = buf.shrink_to_fit(&device, &queue, 2, 1.0); // highest live row = 2 (rows 0,1,2 survive), no slack
        assert!(shrank, "capacity was {grown_capacity}, well above the shrink target");
        assert_eq!(buf.capacity(), 3, "target = (highest_live_row + 1) * slack_factor = 3 * 1.0");

        let bytes = readback(&device, &queue, buf.buffer(), 3 * 4);
        let values: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(values, vec![111, 222, 333], "shrink must preserve the surviving prefix's bytes");

        // Already at (or below) the target -- a true no-op.
        assert!(!buf.shrink_to_fit(&device, &queue, 2, 1.0));
    }

    #[test]
    fn new_with_usage_sets_the_requested_usage_and_survives_growth() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        // VERTEX instead of the default STORAGE -- the shape Helio's mesh
        // pool needs (bound only via the fixed-function vertex stage, never
        // read as a shader storage buffer).
        let mut buf: DynamicGpuBuffer<u32> =
            DynamicGpuBuffer::new_with_usage(&device, "test", 4, wgpu::BufferUsages::VERTEX);
        assert!(buf.buffer().usage().contains(wgpu::BufferUsages::VERTEX));
        assert!(!buf.buffer().usage().contains(wgpu::BufferUsages::STORAGE));
        // COPY_DST/COPY_SRC are always implicitly present -- write/grow rely on them.
        assert!(buf.buffer().usage().contains(wgpu::BufferUsages::COPY_DST));
        assert!(buf.buffer().usage().contains(wgpu::BufferUsages::COPY_SRC));

        // Reallocation (on growth) must carry the same requested usage
        // forward, not silently fall back to the STORAGE default.
        buf.ensure_capacity(&device, &queue, 100).expect("grow");
        assert!(buf.buffer().usage().contains(wgpu::BufferUsages::VERTEX));
        assert!(!buf.buffer().usage().contains(wgpu::BufferUsages::STORAGE));
    }
}

pub(crate) const API_GPU_DYNAMIC_BUFFER_FREE: pulsar_scenedb::gpu::dynamic_buffer::GpuDynamicBufferFreeFns = pulsar_scenedb::gpu::dynamic_buffer::GpuDynamicBufferFreeFns {
    gcd,
};
