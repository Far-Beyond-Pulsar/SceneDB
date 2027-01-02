//! Counted-handle plumbing: the CONCEPT of an asset identity whose lifetime
//! is tracked by reference counting, with zero domain knowledge. This crate
//! never learns what a texture, mesh, or material is — it only knows that
//! some `u128`-shaped field values ("handles") name shared resources, and
//! that every insert/overwrite/removal/despawn of a component carrying one
//! is a reference-count transition worth recording. The split is precise:
//!
//! - **Codegen** (`pulsar_scenedb_derive`) detects fields whose Rust type is
//!   syntactically [`HandleId`] (the exact same approach `Vec<T>` detection
//!   already uses for the variable-length `#[gpu]` path — a last-path-
//!   segment name match, because macro expansion has no real type
//!   information; see `scene_store.rs`'s `as_vec_elem_type` doc for the
//!   established reasoning) and generates ONE pure collector function per
//!   struct that copies the current values of those fields out of a value
//!   pointer, plus an inventory-submitted [`HandleLedgerRegistration`] under
//!   the struct's own `ComponentId` — the identical link-time-dispatch shape
//!   `GpuMirrorRegistration` proved (see `gpu::world_mirror`'s "Dispatch
//!   mechanism" section for why compile-time specialization cannot work
//!   inside `World::insert_inner`'s generic body; the same argument applies
//!   verbatim here).
//! - **[`World`](crate::World)** fires the events, at exactly four sites:
//!   an insert that OVERWRITES an existing component reports a swap (release
//!   old unless zero, acquire new unless zero — equal ⇒ nothing), a first
//!   insert acquires, a component removal releases what it took away, and a
//!   despawn collects every dying row's handles into one slice and reports
//!   them as one batch. A `get_mut` write through `DerefMut` reports a swap
//!   against values captured at `get_mut` time, closing the same gap `Mut`'s
//!   GPU hook originally closed for `#[gpu]` fields (see `world.rs`'s `Mut`
//!   doc — without this, mutating a handle field through `get_mut` would
//!   silently bypass accounting, which is a leak or a premature free
//!   depending on direction, i.e. the worst kind of bug: both).
//! - **This module** maintains the counts. Multiset semantics live here:
//!   two components referencing the same content produce two acquires for
//!   one id, and the count reflects 2 — nothing upstream aggregates,
//!   deduplicates, or otherwise interprets before reaching this layer.
//!
//! # Internalized, not attached (SceneDB content-dedup mission)
//!
//! An earlier revision of this module exposed counting through an
//! externally-implemented `HandleLedger` trait, attached to a `World` via
//! `attach_handle_ledger` — the same shape `attach_gpu_mirror`/
//! `attach_change_tracker` use for genuinely optional, swappable
//! capabilities. That shape was the wrong one for handle counting
//! specifically: every consumer of this crate that cares about content
//! identity at all wants counting to simply be correct, always, with zero
//! setup — not a seam some downstream crate implements and might forget to
//! attach (the WIP's own doc even had to name this as a hazard: entities
//! hydrated before attachment would leak accounting silently). So counting
//! moved INTO `World` as always-present state (`world.rs`'s `handle_counts`
//! field, no `Option`, no attach/detach API) and the `HandleLedger` trait
//! was deleted outright rather than kept as an optional observation seam —
//! nothing in this crate or any downstream consumer needs to observe raw
//! acquire/release events from outside `World`; anything that needs to know
//! "is this id still referenced" asks [`crate::World::handle_ref_count`] or
//! [`crate::World::handle_audit`] instead of subscribing to a stream of them.
//! If a real external-observer need ever materializes, add it back as a
//! genuinely optional `Vec` of weak callbacks costing nothing when empty —
//! don't resurrect the trait speculatively.
//!
//! # Zero-value convention
//!
//! `HandleId::ZERO` (all bits clear) means "no asset". Generated collectors
//! copy zero values faithfully (they are pure field snapshots), but every
//! event helper in this module filters zeros AT THE BOUNDARY -- the count
//! table never observes [`HandleId::ZERO`] from any `World` event, ever. A
//! default-initialized component therefore costs zero counting traffic,
//! which is what makes adding a handle field to an existing component
//! invisible until hydrate actually fills it in.
//!
//! # Cost model
//!
//! - **`T` has no `HandleId`-typed fields**: `insert`/`remove`/`despawn`/
//!   `get_mut` each pay one `HashMap` probe (`collect_fn_for`) that misses —
//!   no allocation, no counting work. This is the same "absent means
//!   absent" shape every optional `World` capability already established
//!   (change tracker, change journals, GPU mirror), just without the extra
//!   `Option` check an attach-based capability would also pay, since
//!   counting is unconditional now.
//! - **`T` has handle fields**: each event is O(fields-of-the-type-being-
//!   touched) with NO allocation on the steady-state path (the scratch
//!   buffer the collectors fill is a reused thread-local — see
//!   `with_scratch`), plus one `HashMap` entry op per distinct id touched.
//!
//! # What is NOT covered (deliberately)
//!
//! Replication's `force_spawn_in_archetype` path pushes placeholder rows and
//! lets `Delta::apply` drive subsequent writes through `insert_inner` —
//! those inserts ARE covered, but a peer-authored value landing via
//! `push_default` itself is not reported (it is a `Default::default()`
//! placeholder, whose handle fields are zero by the convention above, and
//! zero produces no events anyway — so in practice nothing escapes; this
//! sentence exists so the next reader doesn't have to re-derive it).

#![allow(unused_imports)]
use crate::component::ComponentId;
use std::cell::RefCell;
use std::collections::HashMap;

/// A plain, fixed-size asset-identity handle — what lands in a component
/// field to say "this slot references content X". `repr(C)` `Pod` newtype
/// over `u128` (same shape and same SAFETY argument as `VarLenHandle`: no
/// padding, every bit pattern valid), so a struct containing one stays a
/// plain `Pod` row on the classic `SceneStore` path AND composes freely
/// with the variable-length path (a struct can carry both a `Vec<T>`
/// `#[gpu]` field and a `HandleId` field — Pulsar-Native's
/// `StaticMeshComponent` is exactly that shape).
///
/// The bits themselves are opaque HERE. Producers (content hashing) and
/// consumers (whatever gives an id meaning) agree on what they mean; this
/// crate only ever compares them for equality and tests them against
/// [`Self::ZERO`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct HandleId(pub u128);

impl HandleId {
    /// The "no asset" sentinel — see the module-level "Zero-value
    /// convention" section for why it exists and who skips it.
    pub const ZERO: HandleId = HandleId(0);

    /// Whether this is the "no asset" sentinel.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.0 == 0
    }
}

// SAFETY: one `u128`, so all-zero bytes are a value; `Copy`, no `Drop`.
unsafe impl crate::page::Pod for HandleId {}

/// A field type that can supply a stable content identity for a SIBLING
/// `Vec<T>`-typed `#[gpu]` field it's paired with via
/// `#[gpu(mirror = Once, content_id = "that_field")]` — see
/// `gpu::interned_pool`'s module doc for the full mechanism this exists to
/// drive (content-addressed dedup of GPU-resident variable-length payloads,
/// e.g. mesh geometry).
///
/// Semantic identity is owned by downstream implementors -- asset wrapper
/// types like Pulsar-Native's `MeshAssetPath` own the hashing and any file
/// I/O it needs; this trait is just the narrow seam the derive macro calls
/// through. (The ONE mechanical id helper in this crate,
/// `gpu::placement::structural_content_id`, deliberately does NOT flow
/// through this trait: it byte-folds a row's own reference list for
/// Heavy-placement fields with no semantic source to name, which is
/// structural equality, not asset identity.)
/// identity does this value carry" without needing to know the concrete
/// type beyond "it implements `ContentAddressed`" (enforced as a normal
/// trait bound on the generated call, the same way `GpuUploadSource`
/// already is for the fixed-size heavy/handle split).
///
/// Two values that are content-IDENTICAL must return the SAME id (so
/// duplicate assets actually dedup); two values that differ must return
/// DIFFERENT ids (or the intern layer's collision policy kicks in — see
/// `gpu::interned_pool`'s doc for what happens then). Returning
/// [`HandleId::ZERO`] opts a value out of interning entirely for that
/// write: the field falls back to behaving like an ordinary (non-shared)
/// `Vec<T>` `#[gpu]` field for that one row, matching the zero-value
/// convention every other handle-shaped field in this crate already
/// follows.
pub trait ContentAddressed {
    fn content_id(&self) -> HandleId;
}

/// Signature of the per-type, macro-generated collector: copies every
/// `HandleId`-typed field's CURRENT value out of `value` (pointing at a
/// live, correctly-aligned instance of the concrete struct the registration
/// was submitted for — the sole caller guarantees this, exactly like
/// `GpuMirrorRegistration::dispatch`'s `data` contract) onto `out`, in field
/// declaration order. Pure: no locks, no user callbacks, no allocation
/// beyond appending to the caller's buffer. Declaration order matters —
/// two collections of the same count are paired positionally, so both sides
/// of a swap are the SAME field ordering by construction. A hand-written
/// collector may also report a list whose length follows the value (one id
/// per entry of a `Vec`); collections of different counts are compared as
/// multisets, so an id present on both sides keeps its reference.
pub type CollectHandlesFn = fn(value: *const (), out: &mut Vec<HandleId>);

/// One `#[derive(SceneStore)]` struct's entry in the handle-counting
/// dispatch table, submitted via `inventory` (same mechanism, same
/// reasoning as `GpuMirrorRegistration` — see `gpu::world_mirror`'s module
/// doc for why a link-time registry beats autoref specialization inside
/// generic `insert_inner` bodies; that argument transfers verbatim). Structs
/// with no `HandleId`-typed fields submit NOTHING and are indistinguishable
/// from types the derive never saw: one `HashMap` miss, once, every event.
pub struct HandleLedgerRegistration {
    /// Resolved lazily, not at `submit!` const-eval time — same reason
    /// `GpuMirrorRegistration::component_id` is a `fn` pointer.
    pub component_id: fn() -> ComponentId,
    /// See [`CollectHandlesFn`].
    pub collect_from_value: CollectHandlesFn,
}

inventory::collect!(HandleLedgerRegistration);

/// A component value that names a handle: its entity and its type.
#[doc(hidden)] pub type Holder = (crate::entity::Entity, ComponentId);

/// The values that started naming one declared asset id since
/// [`World::pump_assets`](crate::World::pump_assets) last asked.
#[derive(Debug, Default)]
#[doc(hidden)] pub struct NewHolders {
    /// May name a value that has gone since.
    #[doc(hidden)] pub holders: Vec<Holder>,
    /// There were too many to list next to the references alive: a world that
    /// is never pumped keeps no more than it has values.
    #[doc(hidden)] pub any: bool,
}

/// The always-present per-`World` multiset of live handle references, keyed
/// by content identity. Owned directly by `World` (`world.rs`'s
/// `handle_counts` field) — no lock, because every `World` mutator already
/// requires `&mut World`, so there is no concurrent access to this table to
/// guard against (contrast `gpu::interned_pool::InternedVarLenPool`, which
/// genuinely is reachable from multiple threads via `Arc<SceneGpuStore>` and
/// is `RwLock`-guarded for exactly that reason).
///
/// A count reaching zero REMOVES the entry rather than leaving a `0` behind
/// — otherwise a long-running `World` that churns through many distinct
/// transient ids would grow this table forever. This also makes
/// [`HandleCounts::get`] and "is this id referenced at all" the same
/// question (`contains_key`), for free.
#[derive(Default)]
#[doc(hidden)] pub struct HandleCounts {
    #[doc(hidden)] pub counts: HashMap<HandleId, i64>,
    /// Ids that have already triggered the release-with-no-prior-acquire
    /// diagnostic below — warned ONCE per id, not once per occurrence, so a
    /// genuinely buggy caller hammering the same id doesn't flood output.
    /// Small and self-cleaning is not worth the complexity here: the
    /// scenario this guards is a caller bug (or `Mut::into_inner`'s
    /// documented escape hatch, exercised deliberately in tests), not a
    /// steady-state path, so an entry lingering here for the `World`'s
    /// lifetime is immaterial.
    #[doc(hidden)] pub warned_underflow: std::collections::HashSet<HandleId>,
    /// Declared asset ids ([`crate::assets::AssetId`]) that gained a
    /// reference since [`World::pump_assets`](crate::World::pump_assets)
    /// last took them, with who took it: the ids it must load, or bind to
    /// those values.
    #[doc(hidden)] pub touched_assets: HashMap<HandleId, NewHolders>,
    /// The declared asset ids whose last reference went since the last
    /// [`Self::take_unused_assets`].
    #[doc(hidden)] pub unused_assets: std::collections::HashSet<HandleId>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct HandleLedgerFreeFns via (crate::boundary::api().handle_ledger_free);
    free {
        /// Looks up the collector for `cid`'s component type, if the derive
        /// generated one (i.e. the struct has ≥1 `HandleId`-typed field, or, from
        /// the content-dedup feature onward, ≥1 `content_id = "..."`-linked `Vec<T>`
        /// field — see `gpu::interned_pool`'s doc). Callers have `cid` in hand
        /// already (archetype indexing computed it), so this is one `HashMap`
        /// probe, not a second `TypeId` resolution — mirrors
        /// `gpu::world_mirror::dispatch_for`'s cost shape exactly.
        #[doc(hidden)]
        pub fn collect_fn_for(id: ComponentId) -> Option<CollectHandlesFn>;
        /// Runs `collect` over `old` and `new` (both pointing at live instances of
        /// the same concrete struct, in declaration-order collection), then reports
        /// the differences: fields whose old and new ids are EQUAL produce nothing
        /// (re-writing a component with unchanged assets must not churn counts),
        /// unequal fields release the old id unless zero and acquire the new id
        /// unless zero. This is THE swap rule from the task contract, kept in ONE
        /// place so the three swap-shaped reporting sites (in-place insert,
        /// rehydrate-replace — which IS an in-place insert — and `get_mut` mutation)
        /// cannot drift apart.
        #[doc(hidden)]
        pub fn report_value_swap(counts: &mut HandleCounts, collect: CollectHandlesFn, old: *const (), new: *const (), holder: Holder);
        /// First-insert path: acquire every nonzero handle `collect` finds. No
        /// comparison, no release — there is nothing to release (the entity did not
        /// have this component before; migration of OTHER components moves values
        /// verbatim and touches no counts, which is exactly why handles are keyed by
        /// CONTENT and not by row position).
        #[doc(hidden)]
        pub fn report_value_acquire(counts: &mut HandleCounts, collect: CollectHandlesFn, value: *const (), holder: Holder);
        /// Whole-value replace path, after [`report_value_swap`]: marks every
        /// declared asset id `value` references as touched even when the replaced
        /// value referenced it too. The new value's asset-derived data may not be
        /// bound (a decoded value carries none), so [`crate::World::pump_assets`]
        /// binds it again. `get_mut` writes, bindings' own included, do not come
        /// through here.
        #[doc(hidden)]
        pub fn report_value_replaced(counts: &mut HandleCounts, collect: CollectHandlesFn, value: *const (), holder: Holder);
        /// Removal path: release every nonzero handle `collect` finds — the exact
        /// inverse of [`report_value_acquire`], called with the value being taken
        /// OUT of the world.
        #[doc(hidden)]
        pub fn report_value_release(counts: &mut HandleCounts, collect: CollectHandlesFn, value: *const ());
    }
}
