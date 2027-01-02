//! Growable, variable-length-per-row GPU pool for `#[gpu]` fields whose
//! Rust type is `Vec<T>` (`T: Pod`) — e.g. a component storing its own
//! vertex array directly, instead of an index into a separate asset
//! registry. Two pieces work together, both reusing already-proven
//! mechanics rather than adding a new one:
//!
//! - A per-entity, row-indexed (`entity.index()`-keyed) handle table
//!   (`{offset, count}` — [`VarLenHandle`], itself a plain fixed-size `Pod`
//!   value). This is nothing new: it's the exact same
//!   `GrowableSceneBuffer<T>` mechanism every scalar `#[gpu]` field already
//!   uses, with `T = VarLenHandle`.
//! - ONE shared, growable pool (this module's [`VarLenGpuPool<T>`], built on
//!   [`super::DynamicGpuBuffer`]'s existing grow-and-copy mechanics) that
//!   every entity's variable-length payload is suballocated from, tracked by
//!   [`super::freelist::RangeList`] — the same allocator
//!   [`super::assets::GeometryArena`] already proved, shared rather than
//!   reimplemented (see that module for the extraction).
//!
//! Each write frees the entity's PREVIOUS allocation (if any — the vec's
//! length may differ from last time) before allocating fresh space, so the
//! pool never accumulates orphaned space from a shrinking/growing field.
//! Despawn (or overwriting with an empty `Vec`) frees the same way — see
//! `world_mirror.rs`'s despawn hook, the only other caller of
//! [`VarLenGpuPool::free_handle`] besides this module's own re-write path.
//!
//! No new `#[gpu(...)]` attribute syntax: a `Vec<T>`-typed `#[gpu]` field is
//! detected by its Rust type alone (`pulsar_scenedb_derive`'s codegen) and
//! routed through this pool automatically. Every OTHER `#[gpu]` field
//! (scalars, fixed-size arrays, structs) is completely unaffected — same
//! generated code, same performance, as before this module existed.
//!
//! `T` is allowed to be any `Pod` element, including ones smaller than
//! `wgpu::COPY_BUFFER_ALIGNMENT` (4 bytes) or whose size doesn't evenly
//! divide it — e.g. `pulsar_world_registry::GpuRepr<bool>`, 1 byte. Every
//! allocation this pool hands out is therefore reserved in units of
//! [`super::dynamic_buffer::elem_align::<T>()`] elements rather than raw
//! element count, and written through [`DynamicGpuBuffer::write_padded`] —
//! together these guarantee every `wgpu::Queue::write_buffer` call this
//! pool issues has a 4-byte-aligned offset AND a 4-byte-aligned length, no
//! matter how small or oddly-sized `T` is. [`VarLenHandle::count`] always
//! stays the true, unpadded element count regardless — the padding is
//! purely a GPU-buffer-layout implementation detail, invisible to callers.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::var_len_pool::*;
#[allow(unused_imports)]
use crate::imps::*;
use super::dynamic_buffer::{elem_align, CapacityError, DynamicGpuBuffer};
use super::freelist::RangeList;
use super::tier::{ByteRange, TierAuditKey, TierAuditRecord, TierEngine, TieredPoolHooks, NO_SLOT};
use crate::page::Pod;
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

/// Rounds `count` up to the nearest multiple of `align` — the element count
/// actually reserved/freed in the freelist for a `count`-element logical
/// row, once `T` is small enough that individual elements don't line up on
/// `wgpu::COPY_BUFFER_ALIGNMENT` (4-byte) boundaries on their own. See
/// [`elem_align`] for where `align` itself comes from. A no-op multiplier
/// (`align == 1`) for every `T` that existed before `#[gpu]` fields allowed
/// arbitrary `Copy` types — zero behavior change for the common case.
fn padded_alloc_len(count: u32, align: u64) -> u64 {
    (count as u64).next_multiple_of(align.max(1))
}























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
    fn write_then_readback_round_trips() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 8);

        let handle = pool
            .write_var_row(&queue, VarLenHandle::default(), &[1, 2, 3])
            .expect("fits initial capacity");
        assert_eq!(handle, VarLenHandle { offset: 0, count: 3 });

        let mut bytes = Vec::new();
        pool.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 3 * 4));
        let got: Vec<u32> = bytes.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![1, 2, 3]);
    }

    #[test]
    fn re_write_with_a_different_length_frees_the_old_slot_and_reuses_it() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 16);

        let h1 = pool.write_var_row(&queue, VarLenHandle::default(), &[1, 2, 3, 4]).unwrap();
        assert_eq!(h1.offset, 0);

        // Shrink: re-write with fewer elements -- must free [0,4) and
        // re-allocate a smaller [0,2) slot, not leak the tail.
        let h2 = pool.write_var_row(&queue, h1, &[9, 9]).unwrap();
        assert_eq!(h2, VarLenHandle { offset: 0, count: 2 }, "reuses the freed slot from the same offset");

        // A second entity's write must now be able to reuse [2,4) (freed by
        // the shrink above), proving the old tail wasn't orphaned.
        let h3 = pool.write_var_row(&queue, VarLenHandle::default(), &[7, 7]).unwrap();
        assert_eq!(h3, VarLenHandle { offset: 2, count: 2 });
    }

    #[test]
    fn exhaustion_grows_the_backing_buffer_transparently() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 2);
        assert_eq!(pool.capacity(), 2);

        // 10 elements doesn't fit the initial capacity of 2 -- must grow,
        // not fail.
        let handle = pool.write_var_row(&queue, VarLenHandle::default(), &(0..10).collect::<Vec<u32>>()).unwrap();
        assert_eq!(handle, VarLenHandle { offset: 0, count: 10 });
        assert!(pool.capacity() >= 10);

        let mut bytes = Vec::new();
        pool.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 10 * 4));
        let got: Vec<u32> = bytes.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, (0..10).collect::<Vec<u32>>());
    }

    #[test]
    fn writing_an_empty_slice_frees_the_previous_allocation_and_allocates_nothing() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 8);

        let h1 = pool.write_var_row(&queue, VarLenHandle::default(), &[1, 2, 3]).unwrap();
        let h2 = pool.write_var_row(&queue, h1, &[]).unwrap();
        assert_eq!(h2, VarLenHandle::default(), "empty write yields the no-allocation sentinel");

        // The freed [0,3) must be fully reusable by a fresh write.
        let h3 = pool.write_var_row(&queue, VarLenHandle::default(), &[5, 5, 5]).unwrap();
        assert_eq!(h3.offset, 0);
    }

    #[test]
    fn free_handle_reclaims_space_with_no_replacement_write() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 8);

        let h1 = pool.write_var_row(&queue, VarLenHandle::default(), &[1, 2, 3, 4]).unwrap();
        pool.free_handle(h1);

        let h2 = pool.write_var_row(&queue, VarLenHandle::default(), &[9, 9, 9, 9]).unwrap();
        assert_eq!(h2.offset, 0, "the space freed by free_handle must be reusable");
    }

    #[test]
    fn read_buffer_derefs_to_the_same_buffer_with_buffer_reaches() {
        // Proves `read_buffer()` isn't a second, divergent path -- it must
        // observe the exact same bytes `with_buffer` (the pre-existing,
        // already-proven-correct accessor) sees, since both just borrow the
        // same lock-guarded `wgpu::Buffer`. This is the accessor a caller
        // like Helio's `MeshBuffers<'a>` (which needs a real `&wgpu::Buffer`-
        // shaped struct field, not a callback) will hold instead.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 8);
        pool.write_var_row(&queue, VarLenHandle::default(), &[11, 22, 33]).unwrap();

        let via_guard = readback(&device, &queue, &pool.read_buffer(), 3 * 4);
        let mut via_closure = Vec::new();
        pool.with_buffer(&mut |b| via_closure = readback(&device, &queue, b, 3 * 4));
        assert_eq!(via_guard, via_closure);

        let got: Vec<u32> =
            via_guard.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![11, 22, 33]);
    }

    #[test]
    fn write_at_offset_overwrites_in_place_without_touching_the_freelist() {
        // The property Helio's dynamic-mesh vertex updates depend on:
        // overwriting an existing allocation's contents must NEVER change
        // its offset (unlike write_var_row's free-then-reallocate), since
        // other GPU-side state (a draw command's vertex_offset) may have
        // already baked in the old offset and would silently read garbage
        // if a same-size "update" ever relocated the data.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<u32> = VarLenGpuPool::new(Arc::clone(&device), "test", 8);

        let h1 = pool.write_var_row(&queue, VarLenHandle::default(), &[1, 2, 3, 4]).unwrap();

        // A second, unrelated allocation right after h1 -- if write_at_offset
        // touched the freelist at all, this would be corrupted by it.
        let h2 = pool.write_var_row(&queue, VarLenHandle::default(), &[100, 200]).unwrap();
        assert_eq!(h2.offset, 4, "second alloc lands right after the first");

        pool.write_at_offset(&queue, h1.offset, &[9, 9, 9, 9]);

        let bytes = readback(&device, &queue, &pool.read_buffer(), 6 * 4);
        let got: Vec<u32> = bytes.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(&got[0..4], &[9, 9, 9, 9], "h1's slot must be overwritten in place, same offset");
        assert_eq!(&got[4..6], &[100, 200], "h2's data, right after h1, must be completely untouched");

        // A fresh allocation afterward must NOT be able to reuse h1's
        // offset -- write_at_offset must not have freed it.
        let h3 = pool.write_var_row(&queue, VarLenHandle::default(), &[7]).unwrap();
        assert_eq!(h3.offset, 6, "h1's range was never freed, so h3 must append past both live allocations");
    }

    // --- Odd-sized-element stress tests -------------------------------
    //
    // `T` is allowed to be ANY `Pod` element, not just 4-byte-or-larger
    // ones -- these push genuinely awkward shapes through the pool to prove
    // `elem_align`/`write_padded` (dynamic_buffer.rs) hold up: 1-byte and
    // 3-byte elements (neither divides 4 evenly), and a small fixed-size
    // "2D block" per row as the honest GPU-representable stand-in for
    // jagged/nested data. A real `Vec<Vec<T>>` field can never reach this
    // pool at all -- `Vec` isn't `Copy`, so it fails `GpuRepr<T>`'s `T:
    // Copy` bound at COMPILE time, before any of this runs. That's Rust's
    // own rule, not a gap: heap-recursive data has no fixed byte layout to
    // copy in the first place. A `Vec<[T; N]>` (this pool already supports
    // arbitrarily many, arbitrarily-shaped fixed rows) is the correct way
    // to put row-major 2D/3D data on the GPU through this mechanism.

    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    struct OneByte(u8);
    // SAFETY: one `u8`, so all-zero bytes are a value; `Copy`, no `Drop`.
    unsafe impl Pod for OneByte {}

    #[repr(transparent)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
    struct ThreeBytes([u8; 3]);
    // SAFETY: one byte array, so all-zero bytes are a value; `Copy`, no `Drop`.
    unsafe impl Pod for ThreeBytes {}

    #[test]
    fn one_byte_elements_survive_every_count_from_zero_through_nine() {
        // 1-byte T: elem_align::<OneByte>() == 4 (see dynamic_buffer.rs's
        // own unit test) -- every count here either divides evenly into
        // that or doesn't, deliberately walking both cases.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<OneByte> = VarLenGpuPool::new(Arc::clone(&device), "test", 4);

        let mut prev = VarLenHandle::default();
        for count in 0..=9u8 {
            let data: Vec<OneByte> = (0..count).map(OneByte).collect();
            prev = pool.write_var_row(&queue, prev, &data).unwrap_or_else(|e| {
                panic!("count {count} failed to allocate/write: {e}")
            });
            assert_eq!(prev.count, count as u32);

            if count > 0 {
                // `copy_buffer_to_buffer` (what `readback` uses) has the
                // exact same COPY_BUFFER_ALIGNMENT size requirement as
                // `write_buffer` -- round the READBACK request up too; this
                // is a test-harness constraint, unrelated to the pool's own
                // (already-padded) internal storage.
                let readback_len = ((prev.offset + prev.count) as u64).next_multiple_of(4);
                let mut bytes = Vec::new();
                pool.with_buffer(&mut |b| bytes = readback(&device, &queue, b, readback_len));
                let got = &bytes[prev.offset as usize..(prev.offset + prev.count) as usize];
                let expected: Vec<u8> = (0..count).collect();
                assert_eq!(got, expected.as_slice(), "count {count} round-tripped the wrong bytes");
            }
        }
    }

    #[test]
    fn three_byte_elements_never_corrupt_a_neighboring_allocation() {
        // The sharpest version of the risk this fix exists for: T's size
        // (3) shares no common factor with 4 beyond 1, so naive offsets
        // land unaligned almost immediately. Two INTERLEAVED entities each
        // repeatedly resize -- if padding ever escaped its own reserved
        // span, this cross-contaminates the other entity's live bytes.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<ThreeBytes> = VarLenGpuPool::new(Arc::clone(&device), "test", 4);

        let row = |tag: u8, count: u8| -> Vec<ThreeBytes> {
            (0..count).map(|i| ThreeBytes([tag, i, tag.wrapping_add(i)])).collect()
        };

        let mut a = pool.write_var_row(&queue, VarLenHandle::default(), &row(0xAA, 3)).unwrap();
        let mut b = pool.write_var_row(&queue, VarLenHandle::default(), &row(0xBB, 1)).unwrap();

        for round in 0..12u8 {
            let a_count = 1 + (round * 7) % 5; // 1..=5, deliberately non-monotonic
            let b_count = 1 + (round * 3) % 4; // 1..=4
            a = pool.write_var_row(&queue, a, &row(0xAA, a_count)).unwrap();
            b = pool.write_var_row(&queue, b, &row(0xBB, b_count)).unwrap();

            let mut bytes = Vec::new();
            pool.with_buffer(&mut |buf| {
                bytes = readback(&device, &queue, buf, pool.capacity() as u64 * 3);
            });

            let a_bytes = &bytes[a.offset as usize * 3..(a.offset as usize + a.count as usize) * 3];
            let expected_a: Vec<u8> = row(0xAA, a_count).iter().flat_map(|e| e.0).collect();
            assert_eq!(a_bytes, expected_a.as_slice(), "round {round}: entity A's live bytes got clobbered");

            let b_bytes = &bytes[b.offset as usize * 3..(b.offset as usize + b.count as usize) * 3];
            let expected_b: Vec<u8> = row(0xBB, b_count).iter().flat_map(|e| e.0).collect();
            assert_eq!(b_bytes, expected_b.as_slice(), "round {round}: entity B's live bytes got clobbered");
        }
    }

    #[test]
    fn fixed_size_2d_blocks_per_row_stand_in_for_jagged_nested_data() {
        // `Vec<[u16; 3]>` -- each logical element is itself a small
        // fixed-shape row (a triangle's 3 UV components, a bone's 3
        // weights, whatever). 6 bytes/element, not a multiple of 4, so
        // this exercises the same padding machinery with a compound
        // element type rather than a single-field newtype.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let pool: VarLenGpuPool<[u16; 3]> = VarLenGpuPool::new(Arc::clone(&device), "test", 4);

        let blocks: Vec<[u16; 3]> = vec![[1, 2, 3], [4, 5, 6], [7, 8, 9]];
        let handle = pool.write_var_row(&queue, VarLenHandle::default(), &blocks).unwrap();
        assert_eq!(handle.count, 3);

        // Same COPY_BUFFER_ALIGNMENT rounding as the 1-byte-element test
        // above -- this is `readback`'s own copy size, not the pool's.
        let readback_len = ((handle.offset + handle.count) as u64 * 6).next_multiple_of(4);
        let mut bytes = Vec::new();
        pool.with_buffer(&mut |b| bytes = readback(&device, &queue, b, readback_len));
        let region = &bytes[handle.offset as usize * 6..(handle.offset as usize + 3) * 6];
        let got: Vec<[u16; 3]> = region
            .chunks_exact(6)
            .map(|c| [
                u16::from_ne_bytes([c[0], c[1]]),
                u16::from_ne_bytes([c[2], c[3]]),
                u16::from_ne_bytes([c[4], c[5]]),
            ])
            .collect();
        assert_eq!(got, blocks);

        // A second entity's block must land right after, not overlapping
        // the first's padded tail.
        let h2 = pool.write_var_row(&queue, VarLenHandle::default(), &[[10, 11, 12]]).unwrap();
        assert!(h2.offset >= handle.offset + handle.count, "second allocation must not overlap the first");
    }
}

pub(crate) const API_GPU_VAR_LEN_POOL_FREE: pulsar_scenedb::gpu::var_len_pool::GpuVarLenPoolFreeFns = pulsar_scenedb::gpu::var_len_pool::GpuVarLenPoolFreeFns {
    padded_alloc_len,
};
