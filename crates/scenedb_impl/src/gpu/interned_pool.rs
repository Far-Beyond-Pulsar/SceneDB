//! Content-addressed, reference-counted sharing for `Vec<T>`-typed `#[gpu]`
//! fields (design goal: "Arc-semantics asset sharing inside SceneDB" —
//! Pulsar-Native#632). This is the actual dedup mechanism: ten components
//! all naming the same mesh asset must upload and retain that geometry
//! ONCE, not once per component, and free it the instant the last one stops
//! referencing it.
//!
//! # Why this wraps [`VarLenGpuPool`] instead of replacing it
//!
//! [`VarLenGpuPool<T>`] already solves "a growable, suballocated GPU buffer
//! shared across many rows, freeing and reusing space as rows come and go"
//! — the byte-range allocator ([`super::freelist::RangeList`]) and the
//! grow-and-copy backing buffer ([`super::dynamic_buffer::DynamicGpuBuffer`])
//! are exactly the mechanics an interning layer needs too. The ONLY thing
//! missing is keying allocations by CONTENT IDENTITY instead of by row, so
//! this module adds that as a thin layer on top: [`InternedVarLenPool<T>`]
//! owns a `VarLenGpuPool<T>` unchanged and adds an id → allocation intern
//! table plus a per-row "what id is resident here" shadow. Every actual
//! byte of storage still flows through the pool's own proven
//! alloc/write/free path — this module never touches a `wgpu::Buffer`
//! directly.
//!
//! # Contract
//!
//! - **Identity source**: a value's [`crate::handle_ledger::ContentAddressed::
//!   content_id`]. Semantic identity is owned by downstream implementors
//!   (asset wrapper types like Pulsar-Native's `MeshAssetPath`) -- this
//!   module still never PARSES any domain format. One mechanical exception
//!   now lives beside it (`gpu::placement::structural_content_id`): a
//!   byte-fold over a row's own reference list, used when a Heavy-placement
//!   field has no explicit content_id sibling to source identity from -- see
//!   that fn's doc for why it is STRUCTURAL equality, not semantic identity.
//!   [`HandleId::ZERO`] opts a row out of interning entirely (falls back to
//!   a private, unshared allocation for that write -- the zero-value
//!   convention, extended to this feature).
//! - **First writer wins**: the FIRST `upsert_row` call for a given id
//!   allocates and uploads; every subsequent call for the SAME id, from any
//!   row, is a refcount bump and a byte-for-byte no-op upload. This crate
//!   never re-uploads to "fix" a later writer's differing bytes.
//! - **Collision policy**: a later `upsert_row` for an id ALREADY interned,
//!   whose bytes hash to a different [`fingerprint`] than what's on file,
//!   is a same-id-different-bytes collision — first-writer-wins holds (the
//!   ORIGINAL resident bytes are never touched), and a `tracing::warn!`
//!   fires exactly once per id (never once per occurrence — a caller stuck
//!   in a bug loop must not flood logs). This is a defensive backstop, not
//!   a normal-path feature: legitimate content-addressed ids are expected
//!   to change whenever bytes do (see `ContentAddressed`'s own doc), so a
//!   collision here means an upstream id-computation bug, not a supported
//!   "update in place" workflow — there is no update-in-place API, on
//!   purpose (never silently alias old readers onto new bytes).
//! - **Deterministic drop**: refcount 1→0 frees the range back to the
//!   underlying pool's freelist IMMEDIATELY, synchronously, inside whichever
//!   `upsert_row`/`release_row` call caused it — no deferred GC pass, no
//!   epoch to wait out. The freed range becomes available to the very next
//!   allocation.
//! - **Generation guard, presence-based**: [`InternedVarLenPool::resolve`]
//!   returns `None` once an id's refcount reaches zero. `HandleId`s are
//!   never reassigned to different content in this design (see the
//!   collision policy above), so "is this id still resident" is a complete
//!   staleness check on its own — no wrapping generation counter needed on
//!   top of it (contrast `gpu::generation`'s slot-reuse guard, which exists
//!   specifically because ITS keys — GPU slot indices — legitimately DO get
//!   reassigned to different content over a `World`'s lifetime; content ids
//!   structurally never do).
//!
//! # What is NOT covered (deliberately)
//!
//! No knowledge of what `T` represents (a vertex, an index, anything else)
//! — this module compares opaque [`HandleId`]s and moves opaque `T` bytes,
//! nothing more. No cross-pool coordination: `StaticMeshComponent`'s
//! `vertices`/`indices` fields intern into TWO separate
//! `InternedVarLenPool`s (one per buffer key, same as the plain var-len
//! path already splits vertex/index storage) that happen to be keyed by the
//! same content id — this module has no notion that they're "the same
//! asset", and doesn't need one; each pool's own refcount is independently
//! correct.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::interned_pool::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use super::tier::{TierAuditKey, TierAuditRecord, TierEngine, TieredInternedHooks, StaticSnapshot};
use super::dynamic_buffer::CapacityError;
use super::var_len_pool::VarLenGpuPool;
use super::VarLenHandle;
use crate::handle_ledger::HandleId;
use crate::page::Pod;







pub(crate) trait InternStateGpuInternedPoolImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_id_at_row(&self, row: usize) -> HandleId;
    #[allow(dead_code, clippy::all)]
    fn imp_private_at_row(&self, row: usize) -> VarLenHandle;
    #[allow(dead_code, clippy::all)]
    fn imp_set_row(&mut self, row: usize, id: HandleId, private: VarLenHandle);
}

impl InternStateGpuInternedPoolImpl for InternState {
    fn imp_id_at_row(&self, row: usize) -> HandleId {
        self.id_by_row.get(row).copied().unwrap_or(HandleId::ZERO)
    }

    fn imp_private_at_row(&self, row: usize) -> VarLenHandle {
        self.private_by_row.get(row).copied().unwrap_or_default()
    }

    /// Sets both shadows for `row` together — always called as a pair (see
    /// `upsert_row`/`release_row`), so the two Vecs never drift out of
    /// length-sync with each other.
    fn imp_set_row(&mut self, row: usize, id: HandleId, private: VarLenHandle) {
        if row >= self.id_by_row.len() {
            self.id_by_row.resize(row + 1, HandleId::ZERO);
            self.private_by_row.resize(row + 1, VarLenHandle::default());
        }
        self.id_by_row[row] = id;
        self.private_by_row[row] = private;
    }

}

pub(crate) const API_GPU_INTERNED_POOL_INTERNSTATE: pulsar_scenedb::gpu::interned_pool::InternStateGpuInternedPoolFns = pulsar_scenedb::gpu::interned_pool::InternStateGpuInternedPoolFns {
    id_at_row: <InternState as InternStateGpuInternedPoolImpl>::imp_id_at_row,
    private_at_row: <InternState as InternStateGpuInternedPoolImpl>::imp_private_at_row,
    set_row: <InternState as InternStateGpuInternedPoolImpl>::imp_set_row,
};




fn warn_content_collision(id: HandleId) {
    tracing::warn!(
        target: "pulsar_scenedb::gpu::interned_pool",
        "InternedVarLenPool: content id {id:?} uploaded with DIFFERENT bytes than                      its first writer -- first-writer-wins, original resident bytes kept unchanged.                      This means an upstream content-id computation produced the same id for two                      different payloads (a real bug there), not a supported update-in-place path.                      This diagnostic fires once per id."
    );
}







#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc as StdArc;

    fn test_device() -> Option<(StdArc<wgpu::Device>, StdArc<wgpu::Queue>)> {
        let (device, queue) = crate::gpu::test_device()?;
        Some((StdArc::new(device), StdArc::new(queue)))
    }

    fn pool(device: &StdArc<wgpu::Device>) -> InternedVarLenPool<u32> {
        InternedVarLenPool::new(Arc::new(VarLenGpuPool::new(StdArc::clone(device), "test", 8)))
    }

    /// The `count` elements at `offset` of the pool's buffer.
    fn resident(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p: &InternedVarLenPool<u32>,
        offset: u32,
        count: u32,
    ) -> Vec<u32> {
        let size = u64::from(count) * 4;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(
            &p.underlying().read_buffer(),
            u64::from(offset) * 4,
            &staging,
            0,
            size,
        );
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = slice.get_mapped_range().expect("mapped range").to_vec();
        data.chunks(4)
            .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Elements of a `u32` patch block.
    const BLOCK: usize = PATCH_BLOCK_BYTES / 4;

    #[test]
    fn a_patch_writes_only_the_blocks_that_changed() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        p.set_patchable();
        let mut data: Vec<u32> = (0..10 * BLOCK as u32).collect();
        let first = p.upsert_row(&queue, 0, HandleId(1), &data);
        assert_eq!(p.uploaded_bytes(), data.len() as u64 * 4);

        data[3 * BLOCK + 5] = 7;
        data[7 * BLOCK] = 9;
        let second = p.upsert_row(&queue, 0, HandleId(2), &data);
        assert_eq!(second, first, "written over the old range");
        assert_eq!(p.uploaded_bytes(), (data.len() + 2 * BLOCK) as u64 * 4);
        assert_eq!(p.resolve(HandleId(1)), None);
        assert_eq!(p.audit(), vec![(HandleId(2), 1, data.len() as u64 * 4)]);
        assert_eq!(
            resident(&device, &queue, &p, second.offset, second.count),
            data
        );
    }

    #[test]
    fn content_another_row_holds_is_not_patched() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        p.set_patchable();
        let data: Vec<u32> = (0..2 * BLOCK as u32).collect();
        let shared = p.upsert_row(&queue, 0, HandleId(1), &data);
        p.upsert_row(&queue, 1, HandleId(1), &data);
        let mut edited = data.clone();
        edited[0] = 99;
        let own = p.upsert_row(&queue, 1, HandleId(2), &edited);
        assert_ne!(own.offset, shared.offset);
        assert_eq!(
            resident(&device, &queue, &p, shared.offset, shared.count),
            data
        );
        assert_eq!(resident(&device, &queue, &p, own.offset, own.count), edited);
    }

    #[test]
    fn a_patched_range_shrinks_and_grows_in_place_and_is_freed_whole() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        p.set_patchable();
        let data: Vec<u32> = (0..8 * BLOCK as u32).collect();
        p.upsert_row(&queue, 0, HandleId(1), &data);

        // Past the range: a new one, with room.
        let mut longer = data.clone();
        longer.push(1);
        let moved = p.upsert_row(&queue, 0, HandleId(2), &longer);
        // Shorter and then longer again, inside the room.
        let short = p.upsert_row(&queue, 0, HandleId(3), &longer[..BLOCK + 3]);
        assert_eq!(
            (short.offset, short.count),
            (moved.offset, BLOCK as u32 + 3)
        );
        longer.extend(0..BLOCK as u32 / 2);
        let grown = p.upsert_row(&queue, 0, HandleId(4), &longer);
        assert_eq!(grown.offset, moved.offset);
        assert_eq!(
            resident(&device, &queue, &p, grown.offset, grown.count),
            longer
        );

        // Everything the row held is free again: the next content starts the pool.
        p.release_row(0);
        let all: Vec<u32> = (0..longer.len() as u32 + 8 * BLOCK as u32).collect();
        assert_eq!(p.upsert_row(&queue, 1, HandleId(5), &all).offset, 0);
    }

    #[test]
    fn a_pool_that_does_not_patch_keeps_content_ids_apart() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let data: Vec<u32> = (0..4 * BLOCK as u32).collect();
        p.upsert_row(&queue, 0, HandleId(1), &data);
        p.upsert_row(&queue, 0, HandleId(2), &data);
        assert_eq!(p.uploaded_bytes(), 2 * data.len() as u64 * 4);
    }

    #[test]
    fn two_rows_same_id_share_one_allocation() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let id = HandleId(1);

        let h1 = p.upsert_row(&queue, 0, id, &[1, 2, 3]);
        let h2 = p.upsert_row(&queue, 1, id, &[1, 2, 3]);
        assert_eq!(h1, h2, "same content id must resolve to the SAME shared range");
        assert_eq!(p.audit(), vec![(id, 2, 3 * 4)]);
    }

    #[test]
    fn last_reference_dropping_frees_the_range() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let id = HandleId(1);

        p.upsert_row(&queue, 0, id, &[1, 2, 3]);
        p.upsert_row(&queue, 1, id, &[1, 2, 3]);
        p.release_row(0);
        assert_eq!(p.audit(), vec![(id, 1, 12)], "one reference still live");
        p.release_row(1);
        assert!(p.audit().is_empty(), "last reference released -- fully torn down");
        assert_eq!(p.resolve(id), None, "resolve after free must be None, never stale data");
    }

    #[test]
    fn a_lease_shares_a_rows_range_and_outlives_it() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = Arc::new(pool(&device));
        let id = HandleId(3);

        let row = p.upsert_row(&queue, 0, id, &[4, 5, 6]);
        let lease = p.acquire_shared(&queue, id, &[4, 5, 6]).unwrap();
        assert_eq!(lease.range(), row, "a lease and a row naming one id share its range");
        assert_eq!(p.audit(), vec![(id, 2, 12)]);
        p.release_row(0);
        assert_eq!(p.resolve(id), Some((row.offset, row.count)), "the lease keeps it resident");
        drop(lease);
        assert!(p.audit().is_empty(), "the last reference was the lease");
        assert_eq!(p.resolve(id), None);
    }

    #[test]
    fn leases_alone_share_and_free() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = Arc::new(pool(&device));
        let id = HandleId(5);
        let a = p.acquire_shared(&queue, id, &[1, 2]).unwrap();
        let b = p.acquire_shared(&queue, id, &[1, 2]).unwrap();
        assert_eq!(a.range(), b.range());
        assert_eq!(p.audit(), vec![(id, 2, 8)]);
        drop(a);
        assert_eq!(p.audit(), vec![(id, 1, 8)]);
        drop(b);
        assert!(p.audit().is_empty());
        // No identity: a private range, freed with the lease.
        let private = p.acquire_shared(&queue, HandleId::ZERO, &[7, 7, 7]).unwrap();
        assert_eq!(private.range().count, 3);
        assert!(p.audit().is_empty(), "a private range is not interned");
        drop(private);
    }

    #[test]
    fn equal_id_rewrite_is_a_true_no_op() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let id = HandleId(7);
        let h1 = p.upsert_row(&queue, 0, id, &[9, 9]);
        let h2 = p.upsert_row(&queue, 0, id, &[9, 9]);
        assert_eq!(h1, h2);
        assert_eq!(p.audit(), vec![(id, 1, 8)], "refcount must not double-count a same-id rewrite of the SAME row");
    }

    #[test]
    fn switching_a_row_to_a_new_id_decrefs_the_old_one() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let a = HandleId(1);
        let b = HandleId(2);
        p.upsert_row(&queue, 0, a, &[1]);
        p.upsert_row(&queue, 0, b, &[2]);
        assert_eq!(p.resolve(a), None, "old id fully released once its only row moved away");
        assert!(p.resolve(b).is_some());
    }

    #[test]
    fn same_id_different_bytes_is_first_writer_wins() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let id = HandleId(5);
        let h1 = p.upsert_row(&queue, 0, id, &[1, 2, 3]);
        // Different row, SAME id, DIFFERENT bytes -- a collision by this
        // module's contract (upstream should never produce this for a
        // correct content-id function; simulated here directly).
        let h2 = p.upsert_row(&queue, 1, id, &[9, 9, 9, 9]);
        assert_eq!(h1, h2, "first writer's range wins; second writer shares it unchanged");
        assert_eq!(p.audit(), vec![(id, 2, 12)], "byte size reflects the FIRST writer's 3 elements, not the second's 4");
    }

    #[test]
    fn zero_id_still_writes_data_privately_just_never_shared() {
        // Zero means "no identity available", not "discard this write" --
        // a component whose content-id resolution failed (no project path,
        // an unresolvable asset, ...) must not silently lose real geometry
        // it already has. It gets an ordinary private allocation instead,
        // exactly like a plain (non-interned) Vec<T> #[gpu] field would.
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let h = p.upsert_row(&queue, 0, HandleId::ZERO, &[1, 2]);
        assert_eq!(h, VarLenHandle { offset: 0, count: 2 }, "zero id still allocates and writes, just privately");
        assert!(p.audit().is_empty(), "a private allocation is never interned/shared, so it's invisible to audit");

        // A second, unrelated zero-id row on a DIFFERENT row gets its OWN
        // private allocation, not accidentally shared with the first.
        let h2 = p.upsert_row(&queue, 1, HandleId::ZERO, &[9, 9, 9]);
        assert_ne!(h, h2);

        // Releasing a private row frees it like any other allocation.
        p.release_row(0);
        let h3 = p.upsert_row(&queue, 2, HandleId::ZERO, &[5, 5]);
        assert_eq!(h3.offset, h.offset, "freed private space is reusable");
    }

    #[test]
    fn zero_id_with_truly_empty_data_allocates_nothing() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        let h = p.upsert_row(&queue, 0, HandleId::ZERO, &[]);
        assert_eq!(h, VarLenHandle::default());
    }

    #[test]
    fn switching_from_private_to_interned_frees_the_private_allocation() {
        let Some((device, queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        p.upsert_row(&queue, 0, HandleId::ZERO, &[1, 2, 3]);
        let id = HandleId(1);
        let shared = p.upsert_row(&queue, 0, id, &[9, 9]);
        assert_eq!(p.audit(), vec![(id, 1, 8)]);
        // The private range [0,3) must be back in the freelist -- proven by
        // a fresh allocation reusing offset 0 (the pool is first-fit).
        assert_eq!(shared.offset, 0, "the freed private space at offset 0 was reused for the new interned entry");
    }

    #[test]
    fn release_of_a_never_written_row_is_a_harmless_no_op() {
        let Some((device, _queue)) = test_device() else {
            return;
        };
        let p = pool(&device);
        p.release_row(999); // never written, way past id_by_row's length
        assert!(p.audit().is_empty());
    }
}






pub(crate) const API_GPU_INTERNED_POOL_FREE: pulsar_scenedb::gpu::interned_pool::GpuInternedPoolFreeFns = pulsar_scenedb::gpu::interned_pool::GpuInternedPoolFreeFns {
    warn_content_collision,
};
