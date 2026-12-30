//! Explicit, decoupled diagnostic VRAM readback (design "The `Once` path:
//! CPU asset handles, not VRAM readbacks", operational detail "Explicit VRAM
//! readback (decoupled, diagnostic-only)"):
//!
//! > Standard `get`, `get_mut`, and `Query` iteration operate **strictly on
//! > CPU storage**... They never read from VRAM. VRAM data readback is
//! > decoupled from `get()` and reserved for explicit, low-level GPU
//! > diagnostics or pipeline verification if ever required... where
//! > `device.poll(wgpu::Maintain::Wait)` is the caller's responsibility. It
//! > is never on the hot path and never invoked by the unified surface.
//!
//! Before this module, every real-device test in this crate hand-rolled the
//! same `copy_buffer_to_buffer` → `map_async` → `poll` → `get_mapped_range`
//! sequence in its own private `#[cfg(test)]` helper (over a dozen near-
//! identical copies across `dirty_tracked_scene_buffer.rs`,
//! `dynamic_buffer.rs`, `growable_scene_buffer.rs`, and the `tests/gpu_*.rs`
//! integration suite) — proof the pattern is real and correct, but with no
//! single production entry point a caller outside `#[cfg(test)]` could use.
//! This module is that one entry point: the ONLY sanctioned way to pull
//! bytes back from VRAM in this crate, named and documented as the
//! diagnostic-only operation it is. Nothing in the `get`/`get_mut`/query path
//! calls this, and it never will — see the module doc above.
//!
//! Blocking, by design: [`readback_bytes`] submits the copy and blocks the
//! calling thread on `device.poll(wgpu::PollType::wait_indefinitely())`
//! before returning. That is exactly the cost profile a *diagnostic* read
//! should have (correctness and simplicity over throughput) and exactly why
//! it must never be reachable from `get()`/`get_mut()`/query iteration, which
//! promise a synchronous, VRAM-free, system-RAM-only cost (see `scene_store`
//! module docs, `MirrorMode::Once`).

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::readback::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::ops::Range;

/// Copies `byte_range` out of `src` (a GPU-resident buffer) into a freshly
/// allocated `MAP_READ` staging buffer, submits the copy, blocks on
/// `device.poll(wgpu::PollType::wait_indefinitely())` until it completes, and
/// returns the bytes.
///
/// This is the crate's single sanctioned VRAM readback primitive — see the
/// module doc for why it exists and why it is never called from the
/// `get`/`get_mut`/query path. Every real-device test that previously
/// hand-rolled this sequence now calls this function instead.
///
/// # Panics
///
/// Panics if `byte_range` is empty, out of bounds of `src`, or the map/poll
/// fails (a diagnostic call is expected to succeed on a live device; a
/// caller wrapping this for production telemetry should catch panics or
/// pre-validate the range itself — this function does not soften failures
/// into a `Result`, matching every hand-rolled helper it replaces).
pub fn readback_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    byte_range: Range<u64>,
) -> Vec<u8> {
    let len = byte_range
        .end
        .checked_sub(byte_range.start)
        .expect("readback_bytes: range end must not precede start");
    assert!(len > 0, "readback_bytes: empty range");
    assert!(
        byte_range.end <= src.size(),
        "readback_bytes: range {byte_range:?} exceeds buffer size {}",
        src.size(),
    );

    let _vram_owner = super::vram::owner();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("scenedb-diagnostic-readback-staging"),
        size: len,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scenedb-diagnostic-readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(src, byte_range.start, &staging, 0, len);
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("readback_bytes: map_async failed"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("readback_bytes: device.poll failed");
    let data = slice
        .get_mapped_range()
        .expect("readback_bytes: get_mapped_range failed")
        .to_vec();
    staging.unmap();
    data
}



#[cfg(test)]
mod tests {
    use super::*;

    fn test_device_queue() -> Option<(wgpu::Device, wgpu::Queue)> {
        crate::gpu::test_device()
    }

    #[test]
    fn readback_bytes_round_trips_a_written_range() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let payload: [u8; 16] = [7; 16];
        queue.write_buffer(&buf, 16, &payload);
        let got = readback_bytes(&device, &queue, &buf, 16..32);
        assert_eq!(got, payload.to_vec());
    }

    #[test]
    fn readback_bytes_reads_only_the_requested_range() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &[1u8; 8]);
        queue.write_buffer(&buf, 8, &[2u8; 8]);
        let got = readback_bytes(&device, &queue, &buf, 8..16);
        assert_eq!(got, vec![2u8; 8]);
    }

    #[test]
    fn readback_bytes_rejects_an_out_of_bounds_range() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        gpu_test::assert_panics("exceeds buffer size", || {
            readback_bytes(&device, &queue, &buf, 0..32)
        });
    }

    #[test]
    fn readback_bytes_rejects_an_empty_range() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        gpu_test::assert_panics("empty range", || readback_bytes(&device, &queue, &buf, 4..4));
    }

    #[test]
    fn readback_row_reinterprets_the_row_bytes_as_t() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        queue.write_buffer(&buf, 0, &11u32.to_ne_bytes());
        queue.write_buffer(&buf, 4, &22u32.to_ne_bytes());
        queue.write_buffer(&buf, 8, &33u32.to_ne_bytes());
        assert_eq!(readback_row::<u32>(&device, &queue, &buf, 0), 11);
        assert_eq!(readback_row::<u32>(&device, &queue, &buf, 1), 22);
        assert_eq!(readback_row::<u32>(&device, &queue, &buf, 2), 33);
    }
}

pub(crate) const API_GPU_READBACK_FREE: pulsar_scenedb::gpu::readback::GpuReadbackFreeFns = pulsar_scenedb::gpu::readback::GpuReadbackFreeFns {
    readback_bytes,
};
