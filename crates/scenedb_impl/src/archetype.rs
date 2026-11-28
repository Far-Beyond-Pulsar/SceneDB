#[allow(unused_imports)]
pub use pulsar_scenedb::archetype::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::component::{Column, Component, ComponentId, ErasedColumn};
use crate::entity::Entity;







pub(crate) trait ArchetypeKeyArchetypeImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new(types: Vec<ComponentId>) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_with_id(&self, cid: ComponentId) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_without_id(&self, cid: ComponentId) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_superset_of(&self, other: &[ComponentId]) -> bool;
}

impl ArchetypeKeyArchetypeImpl for ArchetypeKey {
     fn imp_new(mut types: Vec<ComponentId>) -> Self {
        types.sort_unstable();
        types.dedup();
        Self(types)
    }

    /// [`Self::with`] for a component known only by its [`ComponentId`].
     fn imp_with_id(&self, cid: ComponentId) -> Self {
        if self.0.contains(&cid) {
            return self.clone();
        }
        let mut ids = Vec::with_capacity(self.0.len() + 1);
        let mut inserted = false;
        for &id in &self.0 {
            if !inserted && id > cid {
                ids.push(cid);
                inserted = true;
            }
            ids.push(id);
        }
        if !inserted {
            ids.push(cid);
        }
        Self(ids)
    }

    /// [`Self::without`] for a component known only by its [`ComponentId`].
     fn imp_without_id(&self, cid: ComponentId) -> Self {
        let ids: Vec<_> = self.0.iter().copied().filter(|c| *c != cid).collect();
        Self(ids)
    }

    /// Returns true if `self` has at least all the component types in `other`.
     fn imp_superset_of(&self, other: &[ComponentId]) -> bool {
        other.iter().all(|c| self.0.contains(c))
    }

}

pub(crate) const API_ARCHETYPE_ARCHETYPEKEY: pulsar_scenedb::archetype::ArchetypeKeyArchetypeFns = pulsar_scenedb::archetype::ArchetypeKeyArchetypeFns {
    new: <ArchetypeKey as ArchetypeKeyArchetypeImpl>::imp_new,
    with_id: <ArchetypeKey as ArchetypeKeyArchetypeImpl>::imp_with_id,
    without_id: <ArchetypeKey as ArchetypeKeyArchetypeImpl>::imp_without_id,
    superset_of: <ArchetypeKey as ArchetypeKeyArchetypeImpl>::imp_superset_of,
};




pub(crate) trait ArchetypeArchetypeImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn new_empty(id: ArchetypeId) -> Self;
    #[allow(dead_code, clippy::all)]
    fn new(id: ArchetypeId, key: ArchetypeKey) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_add_edge(&self, cid: ComponentId) -> Option<ArchetypeId>;
    #[allow(dead_code, clippy::all)]
    fn imp_set_add_edge(&mut self, cid: ComponentId, target: ArchetypeId);
    #[allow(dead_code, clippy::all)]
    fn imp_remove_edge(&self, cid: ComponentId) -> Option<ArchetypeId>;
    #[allow(dead_code, clippy::all)]
    fn imp_set_remove_edge(&mut self, cid: ComponentId, target: ArchetypeId);
    #[allow(dead_code, clippy::all)]
    fn register_column<T: Component>(&mut self);
    #[allow(dead_code, clippy::all)]
    fn column<T: Component>(&self) -> &Column<T>;
    #[allow(dead_code, clippy::all)]
    fn column_mut<T: Component>(&mut self) -> &mut Column<T>;
    #[allow(dead_code, clippy::all)]
    fn has_column<T: Component>(&self) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_has_columns(&self, ids: &[ComponentId]) -> bool;
    #[allow(dead_code, clippy::all)]
    fn get_erased(&self, cid: ComponentId) -> Option<&dyn ErasedColumn>;
    #[allow(dead_code, clippy::all)]
    fn get_erased_mut(&mut self, cid: ComponentId) -> Option<&mut dyn ErasedColumn>;
    #[allow(dead_code, clippy::all)]
    fn remove_row(&mut self, row: usize) -> Option<Entity>;
}

impl ArchetypeArchetypeImpl for Archetype {
     fn new_empty(id: ArchetypeId) -> Self {
        Self {
            id,
            key: ArchetypeKey(vec![]),
            active_cids: Vec::new(),
            columns: Vec::new(),
            entities: Vec::new(),
            mask: 0,
            add_edges: Vec::new(),
            remove_edges: Vec::new(),
        }
    }

     fn new(id: ArchetypeId, key: ArchetypeKey) -> Self {
        let mask = key
            .0
            .iter()
            .map(|c| c.0)
            .filter(|&i| i <= 64)
            .fold(0u64, |m, i| m | (1u64 << (i - 1)));
        let active_cids = key.0.clone();
        Self {
            id,
            key,
            active_cids,
            columns: Vec::new(),
            entities: Vec::new(),
            mask,
            add_edges: Vec::new(),
            remove_edges: Vec::new(),
        }
    }

    /// Cached "insert `cid`" transition target, if this exact transition has
    /// been taken from this archetype before. `None` on a cold edge (never
    /// taken, or `cid` is past the current edge table's high-water mark) --
    /// the caller falls back to the full key-rebuild path and populates the
    /// edge via [`Self::set_add_edge`] for next time.
    #[inline]
     fn imp_add_edge(&self, cid: ComponentId) -> Option<ArchetypeId> {
        self.add_edges.get(cid.0 as usize).copied().flatten()
    }

    /// Records that inserting `cid` onto an entity in this archetype
    /// migrates it to `target` — grows the dense edge table on demand
    /// (`ComponentId`s are allocated from 1 and dense, so this is a rare,
    /// small, amortized cost, not a per-migration one).
    #[inline]
     fn imp_set_add_edge(&mut self, cid: ComponentId, target: ArchetypeId) {
        let idx = cid.0 as usize;
        if idx >= self.add_edges.len() {
            self.add_edges.resize(idx + 1, None);
        }
        self.add_edges[idx] = Some(target);
    }

    /// Cached "remove `cid`" transition target — see [`Self::add_edge`]'s
    /// doc for the shared rationale.
    #[inline]
     fn imp_remove_edge(&self, cid: ComponentId) -> Option<ArchetypeId> {
        self.remove_edges.get(cid.0 as usize).copied().flatten()
    }

    /// Records a "remove `cid`" transition target — see
    /// [`Self::set_add_edge`]'s doc for the shared rationale.
    #[inline]
     fn imp_set_remove_edge(&mut self, cid: ComponentId, target: ArchetypeId) {
        let idx = cid.0 as usize;
        if idx >= self.remove_edges.len() {
            self.remove_edges.resize(idx + 1, None);
        }
        self.remove_edges[idx] = Some(target);
    }

    /// Register a column for component type `T`.  No-op if already registered.
     fn register_column<T: Component>(&mut self) {
        let cid = crate::component::component_id::<T>();
        let idx = cid.0 as usize;
        for _ in self.columns.len()..=idx {
            self.columns.push(None);
        }
        if self.columns[idx].is_none() {
            self.columns[idx] = Some(Box::new(Column::<T>::new()));
        }
    }

    #[inline]
     fn column<T: Component>(&self) -> &Column<T> {
        let cid = crate::component::component_id::<T>();
        self.columns[cid.0 as usize]
            .as_ref()
            .unwrap_or_else(|| panic!("column not registered for cid={:?}", cid))
            .as_any()
            .downcast_ref::<Column<T>>()
            .expect("column type mismatch")
    }

    #[inline]
     fn column_mut<T: Component>(&mut self) -> &mut Column<T> {
        let cid = crate::component::component_id::<T>();
        let erased = self.columns[cid.0 as usize]
            .as_mut()
            .unwrap_or_else(|| panic!("column not registered for cid={:?}", cid));
        // Debug check: verify the stored TypeId matches T
        assert_eq!(
            ErasedColumn::type_id(erased.as_ref()),
            std::any::TypeId::of::<T>(),
            "column type mismatch for cid={:?}: stored={:?} expected={:?}",
            cid,
            ErasedColumn::type_id(erased.as_ref()),
            std::any::TypeId::of::<T>(),
        );
        erased
            .as_any_mut()
            .downcast_mut::<Column<T>>()
            .unwrap_or_else(|| unreachable!("downcast should match after type_id check"))
    }

     fn has_column<T: Component>(&self) -> bool {
        let cid = crate::component::component_id::<T>();
        let idx = cid.0 as usize;
        idx < self.columns.len() && self.columns[idx].is_some()
    }

    /// True if this archetype has all of the components identified by `ids`.
    #[inline]
     fn imp_has_columns(&self, ids: &[ComponentId]) -> bool {
        for &cid in ids {
            let idx = cid.0 as usize;
            // Fast path: check the bitmask first (only valid for cid â‰¤ 64).
            if cid.0 <= 64 && (self.mask & (1u64 << (cid.0 - 1))) == 0 {
                return false;
            }
            // Verify the Vec slot is populated.
            if idx >= self.columns.len() || self.columns[idx].is_none() {
                return false;
            }
        }
        true
    }

    /// Get an erased column by ComponentId.
    #[inline]
     fn get_erased(&self, cid: ComponentId) -> Option<&dyn ErasedColumn> {
        self.columns
            .get(cid.0 as usize)
            .and_then(|c| c.as_deref())
    }

    /// Get a mutable erased column by ComponentId.
    #[inline]
     fn get_erased_mut(&mut self, cid: ComponentId) -> Option<&mut dyn ErasedColumn> {
        self.columns
            .get_mut(cid.0 as usize)
            .and_then(|c| c.as_mut())
            .map(|b| b.as_mut())
    }

    /// Remove the entity at `row` (swap-remove).  Returns the swapped-in
    /// entity, or `None` if the removed entity was the last one.
     fn remove_row(&mut self, row: usize) -> Option<Entity> {
        let last = self.entities.len() - 1;
        for col in self.columns.iter_mut().filter_map(|c| c.as_mut()) {
            // SAFETY: row is guaranteed < self.len()
            let ptr = unsafe { col.swap_remove_erased(row) };
            // SAFETY: the returned pointer is a valid heap allocation for this
            // column's concrete type.
            unsafe { col.drop_erased(ptr) };
        }
        let moved = if row < last {
            // NOTE: swap_remove returns the *removed* element â€” we want the
            // one that was *moved into* `row` (which is now at position `row`).
            self.entities.swap_remove(row);
            Some(self.entities[row])
        } else {
            self.entities.pop();
            None
        };
        moved
    }

}

pub(crate) const API_ARCHETYPE_ARCHETYPE: pulsar_scenedb::archetype::ArchetypeArchetypeFns = pulsar_scenedb::archetype::ArchetypeArchetypeFns {
    add_edge: <Archetype as ArchetypeArchetypeImpl>::imp_add_edge,
    set_add_edge: <Archetype as ArchetypeArchetypeImpl>::imp_set_add_edge,
    remove_edge: <Archetype as ArchetypeArchetypeImpl>::imp_remove_edge,
    set_remove_edge: <Archetype as ArchetypeArchetypeImpl>::imp_set_remove_edge,
    has_columns: <Archetype as ArchetypeArchetypeImpl>::imp_has_columns,
};
