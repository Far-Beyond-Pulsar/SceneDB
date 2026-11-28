//! Shared first-fit range suballocator (extracted from `gpu::assets`'s
//! `GeometryArena`, where this exact algorithm was already proven — see
//! that module for the original design note). Unit-agnostic: callers decide
//! whether `len`/`align` mean bytes or elements; this type only tracks free
//! spans and never touches a buffer itself.
//!
//! Two real consumers now share this: [`super::assets::GeometryArena`]'s
//! write-once-at-load geometry residency (a hard ceiling, no regrow — see
//! that module), and [`super::var_len_pool::VarLenGpuPool`]'s growable
//! variable-length `#[gpu]` field pool (grows the backing buffer and extends
//! this allocator's free space to match, rather than ever failing outright).

#![allow(unused_imports)]


/// Sorted, non-adjacent free spans over one linear range `[0, total)`.
/// First-fit allocation, free-span coalescing on free.
#[doc(hidden)] pub struct RangeList {
    /// Sorted, non-adjacent free spans: (offset, len).
    #[doc(hidden)] pub free: Vec<(u64, u64)>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RangeListGpuFreelistFns via (crate::boundary::api().gpu_freelist_rangelist);
    impl RangeList {
        #[doc(hidden)]
        pub fn new(total: u64) -> RangeList;
        /// The length of every free span together.
        #[doc(hidden)]
        pub fn free_total(&self) -> u64;
        #[doc(hidden)]
        pub fn alloc(&mut self, len: u64, align: u64) -> Option<u64>;
        #[doc(hidden)]
        pub fn free(&mut self, offset: u64, len: u64);
        /// Extends the tracked range to a new, larger `total`, adding the newly
        /// covered span `[old_total, new_total)` as free. Used by growable
        /// consumers ([`super::var_len_pool::VarLenGpuPool`]) after growing
        /// their backing buffer, to keep this allocator's view in sync -- the
        /// fixed-ceiling consumer ([`super::assets::GeometryArena`]) never calls
        /// this, by design (`ArenaError::Exhausted` is deliberate there, not a
        /// gap this method exists to paper over).
        #[doc(hidden)]
        pub fn extend_total(&mut self, old_total: u64, new_total: u64);
    }
}
