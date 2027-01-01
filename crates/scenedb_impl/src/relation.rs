//! Columnar relational indexing over `World` components (design plan §4:
//! "For relational patterns (like `PortalComponent` links or multi-body
//! attachments)... provide a Columnar Relation View").
//!
//! One correction versus the plan's sketch: the pair type is
//! [`crate::Entity`], not `Handle`. `Handle` is this crate's GPU-cell row
//! identity (`registry.rs`/`gpu`); the CPU archetype ECS (`World`,
//! `query.rs`) that actually holds component data like a portal's link
//! field identifies rows with `Entity`. A relation built by scanning
//! `World` components has `Entity` pairs, not `Handle` pairs, by
//! construction — there is no `Handle` in scope to produce one from.
//!
//! [`RelationIndex::build`] takes a link-extractor closure rather than
//! assuming a fixed `PortalComponent` type or field name, per the plan's
//! own decoupling principle (§1.3: "SceneDB remains agnostic to specific
//! subsystems") — it doesn't know what a portal is, only how to ask a
//! caller-supplied component for the `Entity` it points at.

#[allow(unused_imports)]
pub use pulsar_scenedb::relation::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::{HashMap, HashSet};

use crate::component::Component;
use crate::entity::Entity;
use crate::world::World;







pub(crate) trait RelationIndexRelationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_view(&self) -> RelationView<'_>;
}

impl RelationIndexRelationImpl for RelationIndex {
     fn imp_new() -> Self {
        Self::default()
    }

    /// Borrow the current buffers as dense, contiguous slices — the read
    /// path subsystems actually use during harvest.
     fn imp_view(&self) -> RelationView<'_> {
        RelationView {
            pairs: &self.pairs,
            unmatched: &self.unmatched,
            conflicts: &self.conflicts,
        }
    }

}

pub(crate) const API_RELATION_RELATIONINDEX: pulsar_scenedb::relation::RelationIndexRelationFns = pulsar_scenedb::relation::RelationIndexRelationFns {
    new: <RelationIndex as RelationIndexRelationImpl>::imp_new,
    view: <RelationIndex as RelationIndexRelationImpl>::imp_view,
};




#[cfg(test)]
mod tests {
    use super::*;

    // `Component` is blanket-implemented for every `Any + Send + Sync +
    // 'static` type (see `component.rs`) — no manual impl needed here.
    #[derive(Debug)]
    struct PortalLink {
        linked_to: Entity,
    }

    #[test]
    fn reciprocal_links_pair_once_each() {
        crate::link_profiler();
        let mut world = World::new();
        let a = world.spawn();
        let b = world.spawn();
        world.insert(a, PortalLink { linked_to: b });
        world.insert(b, PortalLink { linked_to: a });

        let mut index = RelationIndex::new();
        index.build::<PortalLink>(&world, |c| c.linked_to);
        let view = index.view();

        assert_eq!(view.pairs.len(), 1);
        let (p0, p1) = view.pairs[0];
        assert!((p0 == a && p1 == b) || (p0 == b && p1 == a));
        assert!(view.unmatched.is_empty());
        assert!(view.conflicts.is_empty());
    }

    #[test]
    fn one_sided_link_is_unmatched_and_broken_reciprocity_is_a_conflict() {
        crate::link_profiler();
        let mut world = World::new();
        let lonely = world.spawn();
        let target_without_component = world.spawn();
        world.insert(
            lonely,
            PortalLink {
                linked_to: target_without_component,
            },
        );

        let wants_c = world.spawn();
        let wants_a_instead = world.spawn();
        let actually_linked = world.spawn();
        world.insert(
            wants_c,
            PortalLink {
                linked_to: actually_linked,
            },
        );
        world.insert(
            actually_linked,
            PortalLink {
                linked_to: wants_a_instead,
            },
        );
        world.insert(
            wants_a_instead,
            PortalLink {
                linked_to: actually_linked,
            },
        );

        let mut index = RelationIndex::new();
        index.build::<PortalLink>(&world, |c| c.linked_to);
        let view = index.view();

        assert_eq!(view.pairs.len(), 1);
        let (p0, p1) = view.pairs[0];
        assert!(
            (p0 == actually_linked && p1 == wants_a_instead)
                || (p0 == wants_a_instead && p1 == actually_linked)
        );

        assert_eq!(view.unmatched, &[lonely]);

        assert_eq!(view.conflicts.len(), 1);
        assert_eq!(view.conflicts[0].source, wants_c);
        assert_eq!(view.conflicts[0].target, actually_linked);
        assert_eq!(
            view.conflicts[0].reason,
            ConflictReason::NotReciprocated(wants_a_instead)
        );
    }
}
