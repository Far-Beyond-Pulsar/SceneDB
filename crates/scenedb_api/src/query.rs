#![allow(unused_imports)]
use crate::archetype::Archetype;
use crate::component::component_id;
use crate::component::Column;
use crate::component::Component;
use crate::entity::Entity;
use crate::world::World;
use std::marker::PhantomData;

/// Types that can be fetched from an archetype row during a query.
///
/// Implementations exist for:
/// - `&T` — shared reference to a component
/// - `&mut T` — mutable reference to a component
/// - `()` — matches every archetype (for counting or iteration without data)
/// - Tuples `(A, B, ...)` up to 8 elements — combine multiple fetches
///
/// # Design: `init_fetch` once per archetype, `fetch` once per row
///
/// Resolving "where does `T`'s data live in this archetype" (looking up
/// `component_id::<T>()`, indexing into `Archetype::columns`, downcasting the
/// type-erased column) is an ARCHETYPE-level fact — every row in a matching
/// archetype shares the exact same answer. [`Self::init_fetch`] computes
/// that once, into [`Self::Fetch`] (typically a raw base pointer);
/// [`Self::fetch`] then reads a single row from it via pure pointer
/// arithmetic — no `component_id` lookup, no `dyn ErasedColumn` virtual
/// dispatch, on the per-entity hot path. An earlier version of this trait
/// had a single `fetch(archetype, row)` method that repeated the
/// column-resolution work on every row — for an N-component query over an
/// archetype with M entities, that's N*M redundant lookups instead of N.
///
/// # Safety
///
/// Both methods are `unsafe`: the caller (always [`QueryIter`] in this
/// crate) guarantees `matches(archetype)` was checked before calling
/// `init_fetch`, that any `Self::Fetch` passed to `fetch` came from
/// `init_fetch` on the SAME archetype, and that `row` is within that
/// archetype's entity count.
pub trait WorldQuery<'w>: Sized {
    /// The type returned by [`fetch`](Self::fetch).
    type Item;

    /// Per-archetype resolved fetch state — e.g. a raw base pointer into a
    /// column's backing storage. Computed once per archetype by
    /// [`Self::init_fetch`], then reused for every row via [`Self::fetch`].
    ///
    /// `Copy` (always a raw pointer or a tuple thereof for every
    /// implementation in this crate) so [`Self::fetch`] takes it BY VALUE,
    /// not by reference: [`QueryIter::next`] calls `Q::fetch` once per row,
    /// and passing the state by reference would mean re-reading it out of
    /// `QueryIter`'s own memory on every single call. By value, the
    /// compiler can (and, per this change's own before/after benchmark,
    /// does) hoist that load out of the per-row loop entirely once
    /// `next()`'s body is inlined into its caller.
    type Fetch: Copy;

    /// Returns `true` if the given archetype contains all the components
    /// required by this query.
    fn matches(archetype: &Archetype) -> bool;

    /// Resolve this query's per-archetype fetch state. Called exactly once
    /// per archetype the iterator visits — never once per row.
    ///
    /// # Safety
    /// - `archetype` must satisfy `Self::matches(archetype)`.
    unsafe fn init_fetch(archetype: &'w Archetype) -> Self::Fetch;

    /// Read component data at `row`, given the per-archetype state from
    /// [`Self::init_fetch`].
    ///
    /// # Safety
    /// - `fetch` must have come from [`Self::init_fetch`] called on the
    ///   same archetype `row` belongs to.
    /// - `row` must be `<` that archetype's entity count.
    unsafe fn fetch(fetch: Self::Fetch, row: usize) -> Self::Item;
}

impl<'w, T: Component> WorldQuery<'w> for &'w T {
    type Item = &'w T;
    /// Base pointer into the column's `Vec<T>` backing storage — `fetch`
    /// becomes `*base.add(row)`, no lookup, no dispatch.
    type Fetch = *const T;

    #[inline]
    fn matches(arch: &Archetype) -> bool {
        let cid = component_id::<T>();
        arch.has_columns(std::slice::from_ref(&cid))
    }

    // SAFETY: caller guarantees `matches(archetype)` -- the column exists
    // and (crate-wide invariant: `Archetype::columns` is dense-indexed by
    // `ComponentId`, and a given id always names the same concrete type
    // everywhere in the crate -- see `column_mut`'s identical assumption)
    // is a `Column<T>`.
    #[inline]
    unsafe fn init_fetch(arch: &'w Archetype) -> Self::Fetch {
        let cid = component_id::<T>();
        let col = arch
            .columns
            .get(cid.0 as usize)
            .and_then(|c| c.as_ref())
            .expect("WorldQuery::init_fetch: matches() must have verified this column exists");
        col.as_any()
            .downcast_ref::<Column<T>>()
            .expect("WorldQuery::init_fetch: column type mismatch -- ComponentId<->T invariant violated")
            .data
            .as_ptr()
    }

    // SAFETY: caller guarantees `fetch` came from `init_fetch` on this
    // archetype and `row` is in bounds -- `fetch.add(row)` is therefore a
    // valid, initialized `T`.
    #[inline]
    unsafe fn fetch(fetch: Self::Fetch, row: usize) -> &'w T {
        unsafe { &*fetch.add(row) }
    }
}

impl<'w, T: Component> WorldQuery<'w> for &'w mut T {
    type Item = &'w mut T;
    type Fetch = *mut T;

    #[inline]
    fn matches(arch: &Archetype) -> bool {
        let cid = component_id::<T>();
        arch.has_columns(std::slice::from_ref(&cid))
    }

    // SAFETY: same column-resolution contract as `&T`'s `init_fetch`. The
    // `*const T -> *mut T` cast here mirrors what the single-method
    // version of this trait already did per-row (via
    // `ErasedColumn::get_raw`, also an immutable read cast to `*mut`) --
    // this redesign moves WHEN that happens (once per archetype, not once
    // per row), not the aliasing contract itself: the caller
    // (`QueryIter`/`World::query`) is responsible for the same "no two live
    // `&mut T` ever alias the same row, and no `&T`/`&mut T` from this
    // query outlives independent access to the same World data" discipline
    // it always was.
    #[inline]
    unsafe fn init_fetch(arch: &'w Archetype) -> Self::Fetch {
        let cid = component_id::<T>();
        let col = arch
            .columns
            .get(cid.0 as usize)
            .and_then(|c| c.as_ref())
            .expect("WorldQuery::init_fetch: matches() must have verified this column exists");
        col.as_any()
            .downcast_ref::<Column<T>>()
            .expect("WorldQuery::init_fetch: column type mismatch -- ComponentId<->T invariant violated")
            .data
            .as_ptr() as *mut T
    }

    // SAFETY: caller guarantees `fetch` came from `init_fetch` on this
    // archetype and `row` is in bounds.
    #[inline]
    unsafe fn fetch(fetch: Self::Fetch, row: usize) -> &'w mut T {
        unsafe { &mut *fetch.add(row) }
    }
}

impl<'w> WorldQuery<'w> for () {
    type Item = ();
    type Fetch = ();
    #[inline]
    fn matches(_arch: &Archetype) -> bool {
        true
    }
    #[inline]
    unsafe fn init_fetch(_arch: &'w Archetype) -> Self::Fetch {}
    #[inline]
    unsafe fn fetch(_fetch: Self::Fetch, _row: usize) -> Self::Item {}
}

macro_rules! impl_world_query_tuple {
    ($($Q:ident),+) => {
        impl<'w, $($Q: WorldQuery<'w>),+> WorldQuery<'w> for ($($Q,)+) {
            type Item = ($($Q::Item,)+);
            type Fetch = ($($Q::Fetch,)+);

            #[inline]
            fn matches(arch: &Archetype) -> bool {
                $($Q::matches(arch))&&+
            }

            // SAFETY: caller guarantees `matches(archetype)`, which chains
            // every $Q::matches -- so each $Q::init_fetch's own contract is
            // satisfied too.
            #[inline]
            unsafe fn init_fetch(arch: &'w Archetype) -> Self::Fetch {
                unsafe { ($($Q::init_fetch(arch),)+) }
            }

            // SAFETY: caller guarantees `fetch` came from this impl's
            // `init_fetch` on the row's archetype and `row` is in bounds --
            // so each element of the destructured tuple is a valid
            // $Q::Fetch for that same archetype, satisfying $Q::fetch's
            // contract.
            #[inline]
            unsafe fn fetch(fetch: Self::Fetch, row: usize) -> Self::Item {
                #[allow(non_snake_case)]
                let ($($Q,)+) = fetch;
                unsafe { ($($Q::fetch($Q, row),)+) }
            }
        }
    };
}

impl_world_query_tuple!(A);

impl_world_query_tuple!(A, B);

impl_world_query_tuple!(A, B, C);

impl_world_query_tuple!(A, B, C, D);

impl_world_query_tuple!(A, B, C, D, E);

impl_world_query_tuple!(A, B, C, D, E, F);

impl_world_query_tuple!(A, B, C, D, E, F, G);

impl_world_query_tuple!(A, B, C, D, E, F, G, H);

/// Iterator over all entities in the [`World`](crate::World) that match a query
/// pattern `Q`.
///
/// Yields `(Entity, Q::Item)` pairs.  Created by [`World::query`](crate::World::query).
///
/// The iterator scans archetypes in order, skipping those that don't match `Q`.
/// Within each matching archetype it walks rows sequentially.
///
/// `Q::matches` and `Q::init_fetch` are evaluated exactly ONCE per
/// archetype (in [`Self::advance_to_next_matching_archetype`], called only
/// on an archetype transition) — never once per entity. The per-entity hot
/// path in [`Iterator::next`] is an index compare, an unchecked slice read
/// for the `Entity`, and `Q::fetch` against the cached per-archetype state
/// — pure pointer arithmetic for `&T`/`&mut T`/tuples thereof, no column
/// lookup, no dispatch.
pub struct QueryIter<'w, Q: WorldQuery<'w>> {
    #[doc(hidden)] pub archetypes: &'w [crate::archetype::Archetype],
    #[doc(hidden)] pub arch_idx: usize,
    #[doc(hidden)] pub row: usize,
    /// `archetypes[arch_idx].entities.len()` for the CURRENT matching
    /// archetype, cached at the last archetype transition. `0` once
    /// iteration is exhausted (`arch_idx` has run past the end).
    #[doc(hidden)] pub current_len: usize,
    /// Base pointer into the CURRENT matching archetype's `entities: Vec<Entity>`,
    /// cached at the same transition as `current_len`/`fetch`. Without this,
    /// every single row would re-index through `self.archetypes[arch_idx].entities`
    /// -- two extra pointer hops (archetype slot, then that archetype's own
    /// `entities` `Vec`'s data pointer) an entity's `Vec<T>` column data
    /// doesn't pay after `Q::init_fetch`'s equivalent caching. `entities`
    /// is the SAME kind of "archetype-level fact, not a per-row one" as a
    /// query column's base pointer, so it gets the identical treatment.
    #[doc(hidden)] pub entities: *const Entity,
    /// `Q`'s resolved per-archetype fetch state (see [`WorldQuery::Fetch`]),
    /// cached at the same transition as `current_len`. `None` only before
    /// the first archetype is found and after iteration is exhausted --
    /// [`Iterator::next`] never reads it in either of those states (it
    /// returns `None` first, via the `current_len == 0` check).
    #[doc(hidden)] pub fetch: Option<Q::Fetch>,
    #[doc(hidden)] pub _marker: PhantomData<Q>,
}

impl<'w, Q: WorldQuery<'w>> QueryIter<'w, Q> {
    #[doc(hidden)] pub fn new(world: &'w World) -> Self {
        let mut iter = Self {
            archetypes: &world.archetypes,
            arch_idx: 0,
            row: 0,
            current_len: 0,
            entities: std::ptr::null(),
            fetch: None,
            _marker: PhantomData,
        };
        iter.advance_to_next_matching_archetype();
        iter
    }

    /// Scans forward from the current `arch_idx` (inclusive) for the next
    /// archetype that both matches `Q` and has at least one entity, and
    /// positions the iterator there (`row = 0`, `current_len` = its entity
    /// count, `entities` = its entity-list base pointer, `fetch` =
    /// `Q::init_fetch` resolved against it). If none remain, leaves
    /// `arch_idx == archetypes.len()`, `current_len = 0`, `fetch = None` —
    /// [`Iterator::next`]'s exhaustion check.
    ///
    /// This is the ONLY place `Q::matches`/`Q::init_fetch` are ever called
    /// — once per archetype visited, never once per entity.
    #[inline]
    #[doc(hidden)] pub fn advance_to_next_matching_archetype(&mut self) {
        while self.arch_idx < self.archetypes.len() {
            // SAFETY: bounds-checked by the loop condition.
            let arch = unsafe { self.archetypes.get_unchecked(self.arch_idx) };
            if !arch.entities.is_empty() && Q::matches(arch) {
                self.current_len = arch.entities.len();
                self.row = 0;
                self.entities = arch.entities.as_ptr();
                // SAFETY: just verified `Q::matches(arch)` on this exact
                // archetype, immediately above.
                self.fetch = Some(unsafe { Q::init_fetch(arch) });
                return;
            }
            self.arch_idx += 1;
        }
        self.current_len = 0;
        self.entities = std::ptr::null();
        self.fetch = None;
    }
}

impl<'w, Q: WorldQuery<'w>> Iterator for QueryIter<'w, Q> {
    type Item = (Entity, Q::Item);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.row >= self.current_len {
            // Exhausted the current matching archetype (or this is the
            // first call and `new()` found nothing) -- move past it and
            // find the next one. `current_len == 0` after this means no
            // matching archetype remains anywhere ahead.
            self.arch_idx += 1;
            self.advance_to_next_matching_archetype();
            if self.current_len == 0 {
                return None;
            }
        }
        // SAFETY: `advance_to_next_matching_archetype` only ever leaves
        // `self.entities` pointing at the CURRENT archetype's `entities`
        // backing storage, with `current_len` equal to its length -- `row`
        // is in bounds (checked above), so `entities.add(row)` is a valid,
        // initialized `Entity`.
        let entity = unsafe { *self.entities.add(self.row) };
        // SAFETY: `self.fetch` is `Some` whenever `current_len > 0` (the
        // invariant `advance_to_next_matching_archetype` maintains, and we
        // already returned `None` above if it were 0), and it was computed
        // via `Q::init_fetch` on THIS exact archetype at the last
        // transition. `row` is in bounds, checked above.
        let fetch = unsafe { self.fetch.unwrap_unchecked() };
        // SAFETY: `fetch` came from `Q::init_fetch` on this archetype (see
        // above) and `row` is in bounds.
        let item = unsafe { Q::fetch(fetch, self.row) };
        self.row += 1;
        Some((entity, item))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // Cheap, exact-if-single-archetype lower bound: at least the
        // remaining rows in the current archetype. Computing the true
        // upper bound would require scanning every remaining archetype's
        // `Q::matches` -- exactly the per-call cost this iterator now
        // avoids -- so the upper bound stays `None` rather than paying for
        // it unconditionally on every `size_hint()` call.
        (self.current_len.saturating_sub(self.row), None)
    }
}

/// Like [`QueryIter`] but yields `Q::Item` alone, without the matching
/// [`Entity`]. Created by [`World::query_items`].
///
/// Exists because [`QueryIter`] unconditionally reads and returns an
/// `Entity` per row even when the caller has no use for it (most query
/// loops care only about component data) -- that read is provably
/// dead-code-eliminable when the caller drops it (as in `for (pos, vel) in
/// ...`, where the tuple's first element is never bound), and optimizing
/// compilers generally do eliminate it, but this type removes the field
/// and the branch entirely rather than relying on that: one less pointer
/// carried in `QueryIter`'s state, one less load on the hot per-row path,
/// for the (common) case the caller only wants component data. Same
/// per-archetype `Q::matches`/`Q::init_fetch` caching as `QueryIter` --
/// this is purely "drop the entity plumbing," not a different iteration
/// strategy.
pub struct QueryItemsIter<'w, Q: WorldQuery<'w>> {
    #[doc(hidden)] pub archetypes: &'w [crate::archetype::Archetype],
    #[doc(hidden)] pub arch_idx: usize,
    #[doc(hidden)] pub row: usize,
    #[doc(hidden)] pub current_len: usize,
    #[doc(hidden)] pub fetch: Option<Q::Fetch>,
    #[doc(hidden)] pub _marker: PhantomData<Q>,
}

impl<'w, Q: WorldQuery<'w>> QueryItemsIter<'w, Q> {
    #[doc(hidden)] pub fn new(world: &'w World) -> Self {
        let mut iter = Self {
            archetypes: &world.archetypes,
            arch_idx: 0,
            row: 0,
            current_len: 0,
            fetch: None,
            _marker: PhantomData,
        };
        iter.advance_to_next_matching_archetype();
        iter
    }

    /// Identical logic to [`QueryIter::advance_to_next_matching_archetype`]
    /// minus the `entities` base-pointer bookkeeping (this iterator never
    /// reads it).
    #[inline]
    #[doc(hidden)] pub fn advance_to_next_matching_archetype(&mut self) {
        while self.arch_idx < self.archetypes.len() {
            // SAFETY: bounds-checked by the loop condition.
            let arch = unsafe { self.archetypes.get_unchecked(self.arch_idx) };
            if !arch.entities.is_empty() && Q::matches(arch) {
                self.current_len = arch.entities.len();
                self.row = 0;
                // SAFETY: just verified `Q::matches(arch)` on this exact
                // archetype, immediately above.
                self.fetch = Some(unsafe { Q::init_fetch(arch) });
                return;
            }
            self.arch_idx += 1;
        }
        self.current_len = 0;
        self.fetch = None;
    }
}

impl<'w, Q: WorldQuery<'w>> Iterator for QueryItemsIter<'w, Q> {
    type Item = Q::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.row >= self.current_len {
            self.arch_idx += 1;
            self.advance_to_next_matching_archetype();
            if self.current_len == 0 {
                return None;
            }
        }
        // SAFETY: identical invariant to `QueryIter::next` -- `self.fetch`
        // is `Some` whenever `current_len > 0`, computed via `Q::init_fetch`
        // on this exact archetype at the last transition, and `row` is in
        // bounds (checked above).
        let fetch = unsafe { self.fetch.unwrap_unchecked() };
        let item = unsafe { Q::fetch(fetch, self.row) };
        self.row += 1;
        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.current_len.saturating_sub(self.row), None)
    }
}

impl World {
    /// Iterate all entities whose components match the query pattern `Q`.
    ///
    /// # Example
    ///
    /// ```
    /// use pulsar_scenedb::{World, QueryIter, WorldQuery};
    ///
    /// # struct Pos(f32, f32);
    /// # struct Vel(f32, f32);
    /// # let mut world = World::new();
    /// for (pos, vel) in world.query::<(&Pos, &Vel)>() {
    ///     // ...
    /// }
    /// ```
    ///
    /// An empty tuple `()` matches every archetype and can be used to iterate
    /// all entities without fetching any component data.
    pub fn query<'w, Q: WorldQuery<'w>>(&'w self) -> QueryIter<'w, Q> {
        QueryIter::new(self)
    }

    /// Like [`query`](Self::query), but yields `Q::Item` alone instead of
    /// `(Entity, Q::Item)` -- for the common case a query loop never
    /// touches the entity handle. See [`QueryItemsIter`]'s doc for why this
    /// is a distinct, slightly cheaper iterator rather than `query(..).map(|(_, item)| item)`.
    ///
    /// # Example
    ///
    /// ```
    /// use pulsar_scenedb::{World, WorldQuery};
    ///
    /// # struct Pos(f32, f32);
    /// # struct Vel(f32, f32);
    /// # let mut world = World::new();
    /// for (pos, vel) in world.query_items::<(&Pos, &Vel)>() {
    ///     // ...
    /// }
    /// ```
    pub fn query_items<'w, Q: WorldQuery<'w>>(&'w self) -> QueryItemsIter<'w, Q> {
        QueryItemsIter::new(self)
    }
}

/// A resolved fetch handed to worker threads. The rows each thread touches are disjoint and the world is
/// exclusively borrowed for the call, so sharing the base pointers is sound.
struct Shared<F>(F);
// SAFETY: see the type's doc; `World::par_for_each` is the only user.
unsafe impl<F> Send for Shared<F> {}
unsafe impl<F> Sync for Shared<F> {}

/// Rows a worker claims at a time: large enough that claiming is noise, small enough to balance.
const PAR_CHUNK_ROWS: usize = 4096;

impl World {
    /// Run `f` on every item matching `Q`, split across `threads` OS threads (`0` means one per available core).
    ///
    /// The world is borrowed exclusively for the call, so the items are ordinary unaliased `&mut`/`&` references
    /// and `f` needs no synchronisation of its own. Rows are handed out in chunks of 4096 from one shared counter,
    /// across archetypes, so an uneven archetype split still balances. The call returns when every row has been
    /// visited; the order is unspecified. Threads are scoped to the call (no pool is kept), so use this for passes
    /// over many rows, not for a handful.
    ///
    /// ```
    /// use pulsar_scenedb::World;
    /// # struct Pos(f32);
    /// # let mut world = World::new();
    /// world.par_for_each::<&mut Pos>(0, |p| p.0 += 1.0);
    /// ```
    pub fn par_for_each<'w, Q>(&'w mut self, threads: usize, f: impl Fn(Q::Item) + Sync)
    where
        Q: WorldQuery<'w>,
        Q::Item: Send,
    {
        let archetypes: &'w [crate::archetype::Archetype] = &self.archetypes;
        let mut segments: Vec<(Shared<Q::Fetch>, usize)> = Vec::new();
        let mut chunks: Vec<(u32, usize, usize)> = Vec::new();
        for arch in archetypes {
            let len = arch.entities.len();
            if len == 0 || !Q::matches(arch) {
                continue;
            }
            // SAFETY: `matches` was just checked on this archetype.
            let fetch = unsafe { Q::init_fetch(arch) };
            let seg = segments.len() as u32;
            segments.push((Shared(fetch), len));
            let mut start = 0;
            while start < len {
                let end = (start + PAR_CHUNK_ROWS).min(len);
                chunks.push((seg, start, end));
                start = end;
            }
        }
        let threads = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            threads
        }
        .min(chunks.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            // Capture the wrappers whole, not their raw-pointer fields (edition 2021 closure captures).
            let segments = &segments;
            loop {
                let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(seg, start, end)) = chunks.get(c) else { break };
                let fetch = segments[seg as usize].0 .0;
                for row in start..end {
                    // SAFETY: `fetch` came from `init_fetch` on the archetype this segment names, `row < len`,
                    // and chunks are disjoint row ranges, so no two items alias.
                    f(unsafe { Q::fetch(fetch, row) });
                }
            }
        };
        if threads <= 1 {
            work();
            return;
        }
        if pool::get().run(threads - 1, &work) {
            return;
        }
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(&work);
            }
            work();
        });
    }
}

// ---------------------------------------------------------------------------
// The worker pool behind `par_for_each`
// ---------------------------------------------------------------------------

/// Parked worker threads, created on the first parallel pass and kept: starting eight threads costs about as
/// much as a pass over a million rows, so a per-call spawn would erase the gain.
mod pool {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    type Job = *const (dyn Fn() + Sync);

    struct State {
        generation: u64,
        job: Option<Job>,
        /// Workers that may still join the current job.
        joiners: usize,
    }
    struct Inner {
        state: Mutex<State>,
        wake: Condvar,
        /// Workers inside the current job.
        running: AtomicUsize,
        /// Mirror of `State::generation`, so idle workers spin on a plain load instead of the mutex.
        gen_hint: std::sync::atomic::AtomicU64,
        panicked: std::sync::atomic::AtomicBool,
        /// One job at a time; a second caller runs on scoped threads instead of waiting.
        busy: Mutex<()>,
    }
    // SAFETY: `Job` is only dereferenced between `run`'s publish and its wait for `running == 0`.
    unsafe impl Send for Inner {}
    unsafe impl Sync for Inner {}

    pub struct Pool {
        inner: Arc<Inner>,
        pub workers: usize,
    }

    static POOL: OnceLock<Pool> = OnceLock::new();

    pub fn get() -> &'static Pool {
        POOL.get_or_init(|| {
            let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).saturating_sub(1).max(1);
            let inner = Arc::new(Inner {
                state: Mutex::new(State { generation: 0, job: None, joiners: 0 }),
                wake: Condvar::new(),
                running: AtomicUsize::new(0),
                gen_hint: std::sync::atomic::AtomicU64::new(0),
                panicked: std::sync::atomic::AtomicBool::new(false),
                busy: Mutex::new(()),
            });
            for i in 0..workers {
                let inner = Arc::clone(&inner);
                std::thread::Builder::new()
                    .name(format!("scenedb-par-{i}"))
                    .spawn(move || worker(&inner))
                    .expect("scenedb: cannot start a parallel-query worker");
            }
            Pool { inner, workers }
        })
    }

    fn worker(inner: &Inner) {
        let mut seen = 0u64;
        loop {
            let job = {
                let mut st = inner.state.lock().unwrap();
                // Short spin first: the next pass of a frame usually follows within microseconds.
                loop {
                    if st.generation != seen {
                        break;
                    }
                    drop(st);
                    let mut woke = false;
                    for _ in 0..4000 {
                        std::hint::spin_loop();
                        if inner.gen_hint.load(Ordering::Acquire) != seen {
                            woke = true;
                            break;
                        }
                    }
                    st = inner.state.lock().unwrap();
                    if !woke && st.generation == seen {
                        st = inner.wake.wait(st).unwrap();
                    }
                }
                seen = st.generation;
                if st.joiners == 0 {
                    continue;
                }
                st.joiners -= 1;
                inner.running.fetch_add(1, Ordering::AcqRel);
                st.job
            };
            if let Some(job) = job {
                // SAFETY: `run` keeps the closure alive until `running` returns to zero.
                let f = unsafe { &*job };
                if catch_unwind(AssertUnwindSafe(f)).is_err() {
                    inner.panicked.store(true, Ordering::Release);
                }
            }
            inner.running.fetch_sub(1, Ordering::AcqRel);
        }
    }

    impl Pool {
        /// Run `f` on the calling thread and on up to `extra` pool workers; returns when all have finished.
        /// `false` if the pool is already running another job (the caller should use its own threads).
        pub fn run(&self, extra: usize, f: &(dyn Fn() + Sync)) -> bool {
            let Ok(_busy) = self.inner.busy.try_lock() else { return false };
            let extra = extra.min(self.workers);
            {
                let mut st = self.inner.state.lock().unwrap();
                st.generation += 1;
                self.inner.gen_hint.store(st.generation, Ordering::Release);
                // SAFETY: lifetime erased; see `Inner`'s Send impl. The wait below outlives every use.
                st.job = Some(unsafe { std::mem::transmute::<&(dyn Fn() + Sync), Job>(f) });
                st.joiners = extra;
            }
            self.inner.wake.notify_all();
            let own = catch_unwind(AssertUnwindSafe(f));
            // Stop late joiners, then wait for those inside.
            self.inner.state.lock().unwrap().joiners = 0;
            while self.inner.running.load(Ordering::Acquire) != 0 {
                std::hint::spin_loop();
            }
            self.inner.state.lock().unwrap().job = None;
            if self.inner.panicked.swap(false, Ordering::AcqRel) || own.is_err() {
                panic!("a parallel query closure panicked");
            }
            true
        }
    }
}
