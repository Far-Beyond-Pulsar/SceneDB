#![allow(unused_imports)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;

/// Number of concurrent read-lease slots per cell (spec §9.2, matches the
/// bitmask width). Not bound to thread identity — acquired from a pool, so
/// dynamic pools / work-stealing / nesting all work.
pub const LEASE_SLOTS: usize = 64;

/// Per-cell atomic lease bitmask. A reader acquires a slot for the duration of
/// a query; the frame-boundary compaction checks `any_held()` is false before
/// swap-and-pop (enforced by Layer 2's phase machine in M2).
///
/// **M3-b / contract #32 addendum:** `any_held()` alone used to be able to
/// stall compaction indefinitely behind a revoked-but-undropped lease — the
/// mask bit only ever cleared via a holder's own `Drop`. `Lease::force_release`
/// (called by `gpu::HarvestPipeline::revoke_overdue` on revocation, §9.2.1)
/// now lets `any_held()` clear immediately at revocation time, independent of
/// when the holder actually drops its guard. See `force_release`'s doc for
/// the ABA hazard that a naive "just clear the bit early" fix would introduce
/// and how the idempotency guard avoids it.
pub struct LeaseMask {
    #[doc(hidden)] pub bits: AtomicU64,
}

/// RAII lease guard — releases its slot on drop (or earlier, via
/// `force_release`).
pub struct Lease<'a> {
    #[doc(hidden)] pub mask: &'a LeaseMask,
    #[doc(hidden)] pub slot: u32,
    /// §9.2.1 / contract #32: set exactly once, by whichever of
    /// `force_release`/`Drop` executes first — see `force_release`'s doc.
    #[doc(hidden)] pub force_released: AtomicBool,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct LeaseMaskLeaseFns via (crate::boundary::api().lease_leasemask);
    impl LeaseMask {
        #[must_use]
        pub fn new() -> LeaseMask;
        /// Acquire a free lease slot, or None if the pool is exhausted.
        pub fn acquire(&self) -> Option<Lease<'_>>;
        #[must_use]
        pub fn any_held(&self) -> bool;
        #[doc(hidden)]
        pub fn release(&self, slot: u32);
    }
}

impl Default for LeaseMask {
    fn default() -> Self {
        Self::new()
    }
}

impl Lease<'_> {
    #[inline]
    #[must_use]
    pub fn slot(&self) -> u32 {
        self.slot
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.fwd_drop();
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct LeaseDropFns via (crate::boundary::api().lease_lease_drop);
    impl<'a> Lease<'a> {
        #[doc(hidden)]
        pub fn fwd_drop(&mut self);
    }
}

/// Thread-local scratchpad with the 8-frame / 50% decay policy (spec §9.1).
/// Holds reusable query buffers so the harvest path never touches the heap
/// mid-frame after warm-up.
///
/// The `u32` buffer (`get_u32`) backs query token output (M1b). The `u64`
/// buffer (`get_u64`) backs liveness-word scratch and landed in M2a; wiring
/// it into the harvest path (replacing the per-call `Vec<u64>` snapshot in
/// `query_aabb`/`query_frustum`) is M2b scope.
pub struct Scratchpad {
    #[doc(hidden)] pub u32_buf: Vec<u32>,
    #[doc(hidden)] pub u64_buf: Vec<u64>,
    #[doc(hidden)] pub peak_this_window: usize,
    #[doc(hidden)] pub peak_u64_this_window: usize,
    #[doc(hidden)] pub frames_in_window: u32,
}

/// Frames of sustained low usage before halving (spec §9.1 default).
pub const DECAY_FRAMES: u32 = 8;

impl Scratchpad {
    /// Logical size of the u32 scratch buffer (number of elements it currently
    /// maintains; grows on demand, shrinks on decay).
    #[must_use]
    pub fn buf_len_u32(&self) -> usize {
        self.u32_buf.len()
    }

    /// Logical size of the u64 scratch buffer (number of elements it currently
    /// maintains; grows on demand, shrinks on decay).
    #[must_use]
    pub fn buf_len_u64(&self) -> usize {
        self.u64_buf.len()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ScratchpadLeaseFns via (crate::boundary::api().lease_scratchpad);
    impl Scratchpad {
        #[must_use]
        pub fn new() -> Scratchpad;
        /// Borrow a u32 buffer of at least `len`, growing if needed. The buffer is
        /// not zeroed (callers overwrite `[0..used]`).
        pub fn get_u32(&mut self, len: usize) -> &mut [u32];
        /// Borrow a u64 buffer of at least `len` (liveness words / dirty words;
        /// the M1b §8.1 carry-forward). Not zeroed.
        pub fn get_u64(&mut self, len: usize) -> &mut [u64];
        /// Borrow both scratch buffers simultaneously. `get_u32`/`get_u64` are
        /// exclusive `&mut self` borrows and can't be held at once; the harvest
        /// path needs token output space (`u32`) and a liveness-word snapshot
        /// (`u64`) live together (spec §8.1). `u32_buf` and `u64_buf` are
        /// disjoint fields, so borrowing both from `&mut self` simultaneously is
        /// a legal field-level split borrow. Grows both buffers first, then
        /// returns non-overlapping slices; neither is zeroed. Updates both peaks.
        pub fn get_u32_u64(&mut self, len32: usize, len64: usize) -> (&mut [u32], &mut [u64]);
        /// Advance the decay window. After `DECAY_FRAMES` frames whose peak usage
        /// stayed below 50% of the buffer size, truncates the buffer to half and
        /// *requests* that the allocator release the surplus (via `shrink_to_fit`;
        /// not guaranteed to return memory immediately).
        pub fn end_frame(&mut self);
    }
}

impl Default for Scratchpad {
    fn default() -> Self {
        Self::new()
    }
}
