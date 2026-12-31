//! What a [`World`] holds and how much it is used, for tools and tests.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::World;

/// A reading of a [`World`], from [`World::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldStats {
    /// Entities that are alive.
    pub entities: usize,
    /// Entities the table has a slot for: the most that were ever alive at once.
    pub entity_slots: usize,
    /// Sets of component types that some entity has had.
    pub archetypes: usize,
    /// Those of them that hold an entity now.
    pub archetypes_in_use: usize,
    /// Component values, of every type together.
    pub components: usize,
    /// Bytes the entity lists and component columns are filled with. What a value itself holds on the heap, such as
    /// the text of a `String`, is not counted.
    pub used_bytes: usize,
    /// Bytes those lists and columns have memory for. Memory is kept when entities go, so a world that was once larger
    /// has much more of it than [`Self::used_bytes`].
    pub reserved_bytes: usize,
    /// Queries that were started since [`World::count_queries`] was turned on, or `None` while it is off.
    pub queries: Option<u64>,
    /// Changes since a change tracker was attached ([`World::revision`]), or `None` without one. One call may
    /// count more than once: a removal is two.
    pub changes: Option<u64>,
}

/// Counts queries while it is on. Off, a query pays one load of a flag that nothing writes.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct QueryCounter {
    on: AtomicBool,
    count: AtomicU64,
}

impl QueryCounter {
    #[inline]
    pub(crate) fn add(&self) {
        if self.on.load(Ordering::Relaxed) {
            self.count.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl World {
    /// Turn the counting of queries on or off. It is off at first, since threads that query at once would all write
    /// the same counter. Turned on, it counts from zero; turned on again, it goes on.
    pub fn count_queries(&self, on: bool) {
        let counter = &self.query_counter;
        if on && !counter.on.load(Ordering::Relaxed) {
            counter.count.store(0, Ordering::Relaxed);
        }
        counter.on.store(on, Ordering::Relaxed);
    }

    /// What this world holds and how much it is used. Its cost grows with the number of archetypes, not of entities.
    pub fn stats(&self) -> WorldStats {
        let mut stats = WorldStats {
            entity_slots: self.entity_slots.len(),
            archetypes: self.archetypes.len(),
            queries: (self.query_counter.on.load(Ordering::Relaxed))
                .then(|| self.query_counter.count.load(Ordering::Relaxed)),
            changes: self.has_change_tracker().then(|| self.revision()),
            ..WorldStats::default()
        };
        for archetype in &self.archetypes {
            let entity = size_of::<crate::Entity>();
            stats.entities += archetype.len();
            stats.archetypes_in_use += usize::from(!archetype.is_empty());
            stats.used_bytes += archetype.entities.len() * entity;
            stats.reserved_bytes += archetype.entities.capacity() * entity;
            for column in archetype.columns.iter().flatten() {
                stats.components += column.len();
                stats.used_bytes += column.len() * column.element_size();
                stats.reserved_bytes += column.capacity() * column.element_size();
            }
        }
        stats
    }
}
