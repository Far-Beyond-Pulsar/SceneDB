#![allow(unused_imports)]
use crate::component::Column;
use crate::component::Component;
use crate::component::ComponentId;
use crate::component::ErasedColumn;
use crate::entity::Entity;

/// Opaque index into [`World::archetypes`](crate::World).
///
/// ID 0 is reserved for the empty archetype (entities with no components).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArchetypeId(pub u32);

impl ArchetypeId {
    /// The empty-archetype sentinel (ID 0).
    ///
    /// Every `World` starts with one empty archetype.  Newly spawned entities
    /// live here until a component is inserted.
    pub const EMPTY: ArchetypeId = ArchetypeId(0);
}

/// A sorted, deduplicated set of [`ComponentId`]s that uniquely identifies an
/// archetype.
///
/// Archetypes with the same `ArchetypeKey` share the same column layout and
/// are deduplicated by [`World`](crate::World).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArchetypeKey(pub Vec<ComponentId>);

impl ArchetypeKey {
    pub fn with<T: Component>(&self) -> Self {
        self.with_id(crate::component::component_id::<T>())
    }

    pub fn without<T: Component>(&self) -> Self {
        self.without_id(crate::component::component_id::<T>())
    }

    pub fn contains<T: Component>(&self) -> bool {
        let cid = crate::component::component_id::<T>();
        self.0.contains(&cid)
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ArchetypeKeyArchetypeFns via (crate::boundary::api().archetype_archetypekey);
    impl ArchetypeKey {
        pub fn new(types: Vec<ComponentId>) -> ArchetypeKey;
        /// [`Self::with`] for a component known only by its [`ComponentId`].
        pub fn with_id(&self, cid: ComponentId) -> ArchetypeKey;
        /// [`Self::without`] for a component known only by its [`ComponentId`].
        pub fn without_id(&self, cid: ComponentId) -> ArchetypeKey;
        /// Returns true if `self` has at least all the component types in `other`.
        pub fn superset_of(&self, other: &[ComponentId]) -> bool;
    }
}

/// A group of entities that share the exact same set of component types.
///
/// Entities within an archetype are stored in parallel arrays:
/// - `columns[ComponentId]` â†’ `Vec<T>` for each component type
/// - `entities` â†’ `Vec<Entity>`
///
/// Column data is accessed by row index, which is the same across all columns
/// and the entity vec.  Entity removal uses `swap_remove` â€” the last entity
/// is moved into the vacated slot and its row is updated in the slot map.
pub struct Archetype {
    pub id: ArchetypeId,
    pub key: ArchetypeKey,
    /// Pre-computed, immutable list of this archetype's component IDs.
    /// Populated once in [`Archetype::new`] and never modified.  Used by
    /// the migration routines to iterate columns without heap-allocating
    /// intermediate vectors.
    #[doc(hidden)] pub active_cids: Vec<ComponentId>,
    /// Columns indexed by `ComponentId.0 as usize`.  A `None` slot means the
    /// archetype does not contain that component type.  Dense indexing avoids
    /// hashing overhead on the query path.
    pub columns: Vec<Option<Box<dyn ErasedColumn>>>,
    pub entities: Vec<Entity>,
    /// Bitmask over the first 64 component IDs for fast archetype
    /// filtering during queries.  Bit `i` is set if component ID `i+1`
    /// is present.
    pub mask: u64,
    /// Archetype-graph edges (Bevy/Flecs-style transition cache): "insert
    /// component `cid` onto an entity in THIS archetype" migrates it to
    /// `add_edges[cid.0 as usize]`, once known. Dense `Vec`, not a
    /// `HashMap` -- same reasoning as `columns`/`CellGpuState::dirty_columns`
    /// elsewhere in this crate (see that type's doc): a `Vec` index replaces
    /// hashing on every single migration, which is the hottest repeated
    /// operation an archetype-based ECS has. Populated lazily by
    /// `World::insert_inner` the first time a given (archetype, component)
    /// transition is taken; permanent thereafter (archetypes, once created,
    /// are never removed or renumbered, so a cached edge never goes stale).
    ///
    /// Before this cache existed, EVERY `insert`/`remove` call on an
    /// existing entity rebuilt the destination `ArchetypeKey` from scratch
    /// (`ArchetypeKey::with`/`without`, a fresh heap-allocated `Vec<ComponentId>`
    /// copy of the ENTIRE current key) and then hashed that whole `Vec` to
    /// look it up in `World::archetype_index` -- for a transition already
    /// taken thousands of times before (the common case: repeatedly
    /// tagging/untagging an entity, e.g. a physics "Grounded" marker toggled
    /// every frame). This cache turns a repeated transition into two `Vec`
    /// index reads, zero allocation, zero hashing.
    #[doc(hidden)] pub add_edges: Vec<Option<ArchetypeId>>,
    /// "Remove component `cid`" counterpart to `add_edges` — see its doc.
    #[doc(hidden)] pub remove_edges: Vec<Option<ArchetypeId>>,
}

impl Archetype {
    /// Number of entities in this archetype.
    #[inline]
    pub fn len(&self) -> usize {
        self.entities.len()
    }

    /// Returns `true` if this archetype has no entities.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ArchetypeArchetypeFns via (crate::boundary::api().archetype_archetype);
    impl Archetype {
        /// Cached "insert `cid`" transition target, if this exact transition has
        /// been taken from this archetype before. `None` on a cold edge (never
        /// taken, or `cid` is past the current edge table's high-water mark) --
        /// the caller falls back to the full key-rebuild path and populates the
        /// edge via [`Self::set_add_edge`] for next time.
        #[doc(hidden)]
        pub fn add_edge(&self, cid: ComponentId) -> Option<ArchetypeId>;
        /// Records that inserting `cid` onto an entity in this archetype
        /// migrates it to `target` — grows the dense edge table on demand
        /// (`ComponentId`s are allocated from 1 and dense, so this is a rare,
        /// small, amortized cost, not a per-migration one).
        #[doc(hidden)]
        pub fn set_add_edge(&mut self, cid: ComponentId, target: ArchetypeId);
        /// Cached "remove `cid`" transition target — see [`Self::add_edge`]'s
        /// doc for the shared rationale.
        #[doc(hidden)]
        pub fn remove_edge(&self, cid: ComponentId) -> Option<ArchetypeId>;
        /// Records a "remove `cid`" transition target — see
        /// [`Self::set_add_edge`]'s doc for the shared rationale.
        #[doc(hidden)]
        pub fn set_remove_edge(&mut self, cid: ComponentId, target: ArchetypeId);
        /// True if this archetype has all of the components identified by `ids`.
        #[doc(hidden)]
        pub fn has_columns(&self, ids: &[ComponentId]) -> bool;
    }
}
