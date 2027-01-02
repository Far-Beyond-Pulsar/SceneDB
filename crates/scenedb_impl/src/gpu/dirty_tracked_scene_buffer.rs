//! Growable, dirty-tracked GPU column for World-mirrored
//! `#[gpu(mirror = DirtyTracked)]` fields (the default `#[gpu]` mode) —
//! writes are recorded (marked dirty, CPU-side) rather than uploaded
//! immediately; [`World::flush_gpu_mirror`](crate::world::World::flush_gpu_mirror)
//! performs the actual, coalesced upload once per call.
//!
//! # Why a CPU-side shadow, not a re-read from `World`'s own storage
//!
//! The cell-mirrored path's `SceneBuffer::sync_region` coalesces dirty rows
//! by reading straight from `CellStorage`'s own per-field SoA columns — those
//! columns are already indexed by the exact row the GPU buffer uses.
//! `World`'s archetype storage has no equivalent: a component's data lives
//! in `Column<T>` at an ARCHETYPE ROW, which moves on migration/compaction
//! and has no relationship to `Entity::index()` (the row every World-mirrored
//! GPU buffer is keyed by). There is no existing "read component `T` for
//! every entity, in `Entity::index()` order" primitive to read from.
//!
//! So this type keeps its own CPU-side shadow — `Vec<T>`, indexed by
//! `Entity::index()` directly, by construction — as the coalescing scan's
//! source of truth. This costs real CPU memory (one shadow row per mirrored
//! row, same size as the GPU element), which is the honest price of
//! deferring/coalescing writes for data that isn't naturally row-indexed on
//! the CPU side the way `CellStorage` already is.
//!
//! # Scope decision: a second coalescing-scan implementation, not a shared one
//!
//! [`Self::flush`]'s run-detection loop mirrors `SceneBuffer::sync_region`'s
//! algorithm (strict adjacency — no `GAP_MERGE_THRESHOLD`-style gap bridging;
//! see that constant's own extensively-benchmarked doc for why strict
//! adjacency is the right default) rather than sharing an implementation
//! with it. Refactoring `SceneBuffer::sync_region` — already shipped,
//! already perf-validated — to serve both this type and the cell-mirrored
//! path wasn't judged worth the risk to land alongside this feature without
//! its own benchmarking pass; a reasonable follow-up, not done here.
//!
//! # Concurrency (Helio#213)
//!
//! [`Self::mark_dirty`] used to take the outer `RwLock`'s **write** lock
//! unconditionally, even when no growth was needed — serializing every
//! concurrent mark against every other one regardless of which (disjoint)
//! rows they targeted. Fixed via [`ShadowRow`]: the shadow is
//! `Vec<ShadowRow<T>>` instead of `Vec<T>`, where each element supports
//! `&self`-based get/set (an `UnsafeCell` under a hand-written `Sync`, not a
//! `Mutex`/`Cell` — `Cell<T>` itself is never `Sync`, which is exactly why a
//! plain `Vec<Cell<T>>` doesn't work here despite every `T` being `Copy`).
//! `mark_dirty`'s common case (row already fits) now only needs the outer
//! lock's **read** side — multiple threads marking *disjoint* rows proceed
//! concurrently, matching [`super::GrowableSceneBuffer::write_row_growing`]'s
//! already-correct read-lock-first shape. Growth still needs the write lock
//! (reallocating `Vec<ShadowRow<T>>` requires exclusive access, same as any
//! `Vec` resize).
//!
//! **Soundness contract** (see [`ShadowRow`]'s own doc for the full
//! argument): two threads must never call `mark_dirty`/`reserve` for the
//! *same* row concurrently — trivially satisfied by every real caller,
//! since a row corresponds to exactly one `Entity`, and `World::insert`'s
//! own `&mut self` signature already prevents two threads from inserting
//! onto the same entity concurrently one layer up. [`Self::flush`] is
//! unaffected by any of this — it holds the outer lock's **write** side for
//! its whole duration, so it never runs concurrently with any `mark_dirty`
//! call (read-path or write-path), and reads every `ShadowRow` through that
//! exclusive access.
//!
//! **What this does NOT fix.** Helio#211's benchmark measured contention
//! through `GrowableSceneBuffer::write_row_growing` (the growable map, not
//! this dirty-tracked one) — a path that *already* used the same
//! read-lock-first shape this fix brings to `mark_dirty`, and it *still*
//! showed per-write cost increasing with thread count. That strongly
//! suggests a meaningful share of the observed contention is `wgpu::Queue`'s
//! own internal synchronization (a `Queue` is `Send + Sync` precisely
//! because `wgpu` serializes submissions to it internally), not solely
//! locking on SceneDB's own side — no amount of restructuring *this*
//! crate's locks removes synchronization that lives inside `wgpu` itself.
//! A genuinely lock-free (not just read-lock-first) redesign, or a
//! batch-writes-per-thread-then-one-call scheme, remain open follow-ups if
//! a future benchmark pass shows this fix + reservation (Helio#212,
//! removing *growth* from the concurrent path entirely) aren't sufficient —
//! deliberately not committed to speculatively here.
#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::dirty_tracked_scene_buffer::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::gpu::dynamic_buffer::CapacityError;
use crate::gpu::scatter_write::{ScatterBatch, ScatterWritePipeline};
use crate::gpu::{DirtyMask, DynamicGpuBuffer, SyncStats};
use crate::page::Pod;
use std::cell::UnsafeCell;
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

    /// A flush of `buf` alone.
    fn flush<T: Pod + Send + Sync + 'static>(
        buf: &DirtyTrackedSceneBuffer<T>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> SyncStats {
        let mut batch = ScatterBatch::default();
        let stats = buf.flush(queue, &mut batch);
        ScatterWritePipeline::new(device).submit(device, queue, &batch);
        stats
    }

    #[test]
    fn marking_dirty_does_not_touch_the_gpu_until_flush() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 8);

        buf.mark_dirty(0, 111);
        buf.mark_dirty(1, 222);
        buf.mark_dirty(5, 555);

        // Before flush: the GPU buffer must still read as all-zero -- the
        // marks are pure CPU-side bookkeeping so far.
        let mut before = Vec::new();
        buf.with_buffer(&mut |b| before = readback(&device, &queue, b, 8 * 4));
        assert!(before.iter().all(|&b| b == 0), "no GPU write must have happened before flush");

        let stats = flush(&buf, &device, &queue);
        // Two runs: [0,1] (adjacent, one coalesced write) and [5,5] --
        // strict adjacency (no gap bridging), matching SceneBuffer::sync_region's
        // GAP_MERGE_THRESHOLD == 0 default.
        assert_eq!(stats.ranges, 2, "row 0-1 coalesce into one run, row 5 is a separate run (gap at 2,3,4)");

        let mut after = Vec::new();
        buf.with_buffer(&mut |b| after = readback(&device, &queue, b, 8 * 4));
        let at = |row: usize| u32::from_ne_bytes(after[row * 4..row * 4 + 4].try_into().unwrap());
        assert_eq!(at(0), 111);
        assert_eq!(at(1), 222);
        assert_eq!(at(2), 0, "never marked -- must stay zero");
        assert_eq!(at(5), 555);

        // A second flush with nothing newly dirty must be a true no-op.
        let stats2 = flush(&buf, &device, &queue);
        assert_eq!(stats2.ranges, 0);
        assert_eq!(stats2.bytes, 0);
    }

    #[test]
    fn mark_dirty_past_capacity_grows_the_shadow_and_the_flush_still_lands_correctly() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 2);

        buf.mark_dirty(0, 1);
        buf.mark_dirty(50, 999); // far past initial capacity of 2

        let stats = flush(&buf, &device, &queue);
        assert_eq!(stats.ranges, 2);

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 51 * 4));
        assert_eq!(u32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_ne_bytes(bytes[200..204].try_into().unwrap()), 999);
    }

    #[test]
    fn reserve_grows_both_shadow_and_gpu_buffer_so_flush_needs_no_further_growth() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 2);

        buf.reserve(&queue, 500).expect("reserve");
        for row in 0..500u32 {
            buf.mark_dirty(row, row * 2);
        }
        let stats = flush(&buf, &device, &queue);
        assert_eq!(stats.ranges, 1, "500 contiguous dirty rows must coalesce into one range");

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 500 * 4));
        assert_eq!(u32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 0);
        assert_eq!(u32::from_ne_bytes(bytes[996..1000].try_into().unwrap()), 498);
    }

    #[test]
    fn shrink_to_fit_reclaims_both_shadow_and_gpu_buffer() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 2);
        buf.mark_dirty(999, 42);
        flush(&buf, &device, &queue);

        let shrank = buf.shrink_to_fit(&queue, 999, 1.0);
        assert!(shrank);

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, 1000 * 4));
        assert_eq!(bytes.len(), 4000, "buffer must have actually shrunk to exactly 1000 rows");
        assert_eq!(u32::from_ne_bytes(bytes[999 * 4..999 * 4 + 4].try_into().unwrap()), 42);

        // Further marks/flushes must still work correctly post-shrink.
        buf.mark_dirty(500, 777);
        flush(&buf, &device, &queue);
        let mut bytes2 = Vec::new();
        buf.with_buffer(&mut |b| bytes2 = readback(&device, &queue, b, 1000 * 4));
        assert_eq!(u32::from_ne_bytes(bytes2[500 * 4..500 * 4 + 4].try_into().unwrap()), 777);
    }

    #[test]
    fn concurrent_marks_to_disjoint_rows_are_all_correctly_recorded() {
        // The whole point of #213's fix: many threads marking DISJOINT rows
        // concurrently, none lost, none corrupted, via mark_dirty's
        // read-lock-first fast path (ShadowRow's &self get/set) -- not
        // serialized through a write lock for every single mark.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: Arc<DirtyTrackedSceneBuffer<u32>> = Arc::new(DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 4096));
        // Pre-reserve so every thread's marks land in the fast (read-lock)
        // path -- this test is specifically about disjoint-row concurrency,
        // not the (already write-lock-serialized, and already tested
        // elsewhere) growth path.
        buf.reserve(&queue, 4096).expect("reserve");

        const THREADS: u32 = 16;
        const PER_THREAD: u32 = 200;
        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let buf = Arc::clone(&buf);
                scope.spawn(move || {
                    for i in 0..PER_THREAD {
                        let row = t * PER_THREAD + i; // disjoint across threads by construction
                        buf.mark_dirty(row, row * 7);
                    }
                });
            }
        });

        let stats = flush(&buf, &device, &queue);
        assert_eq!(stats.ranges, 1, "every row in [0, THREADS*PER_THREAD) was marked -- one contiguous run");

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, (THREADS * PER_THREAD) as u64 * 4));
        for row in 0..(THREADS * PER_THREAD) {
            let got = u32::from_ne_bytes(bytes[(row * 4) as usize..(row * 4 + 4) as usize].try_into().unwrap());
            assert_eq!(got, row * 7, "row {row} must have survived concurrent marking from whichever thread owned it, uncorrupted by any other thread's marks");
        }
    }

    /// SceneDB#39: scattered rows (well above `SCATTER_RUN_THRESHOLD`, no
    /// two adjacent) must take the GPU-side scatter path and land every
    /// value at exactly the right row, with every untouched row still
    /// reading zero — the real-device correctness proof for
    /// `gpu::scatter_write`, not just the run-count/threshold logic.
    #[test]
    fn scattered_dirty_rows_use_the_scatter_path_and_land_at_the_right_rows() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let capacity = 1000u32;
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", capacity);

        // 40 rows, no two adjacent, spread across the whole capacity --
        // 40 runs, comfortably above SCATTER_RUN_THRESHOLD (4).
        let dirty_rows: Vec<u32> = (0..40u32).map(|i| i * 23 + 1).collect();
        for &row in &dirty_rows {
            buf.mark_dirty(row, row * 1000 + 7);
        }

        let stats = flush(&buf, &device, &queue);
        assert_eq!(stats.ranges, 1, "scatter path reports one GPU operation regardless of how many rows were scattered");
        assert_eq!(stats.bytes, dirty_rows.len() as u64 * 4);

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, capacity as u64 * 4));
        let at = |row: u32| u32::from_ne_bytes(bytes[(row * 4) as usize..(row * 4 + 4) as usize].try_into().unwrap());
        let dirty_set: std::collections::HashSet<u32> = dirty_rows.iter().copied().collect();
        for row in 0..capacity {
            if dirty_set.contains(&row) {
                assert_eq!(at(row), row * 1000 + 7, "scattered row {row} must land at exactly its own offset, not a neighbor's");
            } else {
                assert_eq!(at(row), 0, "row {row} was never marked -- must stay zero, not leak a neighboring scattered write");
            }
        }
    }

    /// Same as above but for a wide, multi-word element type
    /// (`[f32; 16]`, 64 bytes = 16 `u32` words) — the scatter shader's
    /// per-element copy loop (`words_per_element` iterations) is untested
    /// by every other test in this file, which all use plain `u32`
    /// (`words_per_element == 1`, which can't catch an off-by-one in that
    /// loop).
    #[test]
    fn scatter_path_copies_every_word_of_a_wide_multi_word_element() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let capacity = 200u32;
        let buf: DirtyTrackedSceneBuffer<[f32; 16]> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", capacity);

        let dirty_rows: Vec<u32> = (0..30u32).map(|i| i * 5 + 2).collect();
        let value_for = |row: u32| -> [f32; 16] { core::array::from_fn(|w| row as f32 * 100.0 + w as f32) };
        for &row in &dirty_rows {
            buf.mark_dirty(row, value_for(row));
        }
        let stats = flush(&buf, &device, &queue);
        assert_eq!(stats.ranges, 1, "scatter path (40 runs's worth of isolation exceeds the threshold)");

        let mut bytes = Vec::new();
        buf.with_buffer(&mut |b| bytes = readback(&device, &queue, b, capacity as u64 * 64));
        let dirty_set: std::collections::HashSet<u32> = dirty_rows.iter().copied().collect();
        for row in 0..capacity {
            let row_bytes = &bytes[(row as usize) * 64..(row as usize) * 64 + 64];
            let got: [f32; 16] = core::array::from_fn(|w| f32::from_ne_bytes(row_bytes[w * 4..w * 4 + 4].try_into().unwrap()));
            let expected = if dirty_set.contains(&row) { value_for(row) } else { [0.0; 16] };
            assert_eq!(got, expected, "row {row}: every one of the 16 words must match, not just the first");
        }
    }

    #[test]
    fn element_size_not_a_multiple_of_4_bytes_panics_at_construction() {
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct ThreeBytes([u8; 3]);
        // SAFETY: one byte array, so all-zero bytes are a value; `Copy`, no `Drop`.
        unsafe impl Pod for ThreeBytes {}

        let Some((device, _queue)) = test_device() else {
            return;
        };
        gpu_test::assert_panics("multiple of 4 bytes", || {
            DirtyTrackedSceneBuffer::<ThreeBytes>::new(device, "test", 4)
        });
    }

    #[test]
    fn flush_exposes_the_rows_it_wrote_as_a_counted_ascending_list() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "test", 64);
        assert!(buf.flushed_rows().is_none(), "nothing flushed yet");

        buf.mark_dirty(40, 1);
        buf.mark_dirty(3, 2);
        buf.mark_dirty(17, 3);
        flush(&buf, &device, &queue);
        let first = buf.flushed_rows().expect("flushed");
        assert_eq!((first.count, first.sequence), (3, 1));
        let words = readback(&device, &queue, &first.buffer, 4 * 4);
        let words: Vec<u32> = words.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(words, vec![3, 3, 17, 40]);
        assert_eq!(first.rows.as_deref(), Some(&[3, 17, 40][..]), "the CPU has the same list");

        // An empty flush changes nothing; the next real one replaces the list.
        flush(&buf, &device, &queue);
        assert_eq!(buf.flushed_rows().unwrap().sequence, 1);
        buf.mark_dirty(9, 4);
        flush(&buf, &device, &queue);
        let second = buf.flushed_rows().unwrap();
        assert_eq!((second.count, second.sequence), (1, 2));
        let words = readback(&device, &queue, &second.buffer, 2 * 4);
        let words: Vec<u32> = words.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect();
        assert_eq!(words, vec![1, 9]);
        assert_eq!(second.rows.as_deref(), Some(&[9][..]));
        assert_eq!(first.rows.as_deref(), Some(&[3, 17, 40][..]), "a list held on to stays that flush's");
    }

    #[test]
    fn rows_are_visited_in_order_up_to_the_end() {
        use super::super::dirty_tracked_scene_buffer::DirtyTrackedGpuBufferDispatch;
        let Some((device, _queue)) = test_device() else {
            return;
        };
        let buf: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(device, "test", 4);
        for row in 0..4 {
            buf.mark_dirty(row, 10 + row);
        }
        let mut seen = Vec::new();
        buf.visit_rows(1..9, &mut |row, bytes| {
            seen.push((row, u32::from_ne_bytes(bytes.try_into().unwrap())));
        });
        assert_eq!(seen, vec![(1, 11), (2, 12), (3, 13)], "what a flush has yet to upload included");
    }

    #[test]
    fn columns_flushed_together_each_get_their_own_rows() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let narrow: DirtyTrackedSceneBuffer<u32> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "narrow", 256);
        let wide: DirtyTrackedSceneBuffer<[u32; 5]> = DirtyTrackedSceneBuffer::new(Arc::clone(&device), "wide", 256);
        let scatter = ScatterWritePipeline::new(&device);
        // The second round is larger than the upload buffer the first one left.
        for (round, count) in [(1u32, 7u32), (2, 100)] {
            let narrow_rows: Vec<u32> = (0..count).map(|i| i * 2).collect();
            let wide_rows: Vec<u32> = (0..count).map(|i| i * 2 + 1).collect();
            for &row in &narrow_rows {
                narrow.mark_dirty(row, row + round * 1000);
            }
            for &row in &wide_rows {
                wide.mark_dirty(row, core::array::from_fn(|w| row * 10 + w as u32 + round * 10_000));
            }
            let mut batch = ScatterBatch::default();
            narrow.flush(&queue, &mut batch);
            wide.flush(&queue, &mut batch);
            assert_eq!(batch.jobs.len(), 2);
            scatter.submit(&device, &queue, &batch);

            let words = |buffer: &wgpu::Buffer, count: usize| -> Vec<u32> {
                let bytes = readback(&device, &queue, buffer, count as u64 * 4);
                bytes.chunks(4).map(|c| u32::from_ne_bytes(c.try_into().unwrap())).collect()
            };
            let (mut a, mut b) = (Vec::new(), Vec::new());
            narrow.with_buffer(&mut |buffer| a = words(buffer, 256));
            wide.with_buffer(&mut |buffer| b = words(buffer, 256 * 5));
            for row in 0..256u32 {
                let named = narrow_rows.contains(&row);
                assert_eq!(a[row as usize], if named { row + round * 1000 } else { 0 }, "row {row}");
                let named = wide_rows.contains(&row);
                for w in 0..5u32 {
                    let expected = if named { row * 10 + w + round * 10_000 } else { 0 };
                    assert_eq!(b[(row * 5 + w) as usize], expected, "row {row} word {w}");
                }
            }
            for (column, rows) in [(narrow.flushed_rows(), &narrow_rows), (wide.flushed_rows(), &wide_rows)] {
                let listed = words(&column.expect("flushed").buffer, count as usize + 1);
                assert_eq!(listed[0], count);
                assert_eq!(&listed[1..], rows.as_slice());
            }
        }
    }
}
