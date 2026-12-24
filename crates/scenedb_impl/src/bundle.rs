//! Multi-component insert/spawn in one archetype transition.
//!
//! [`World::spawn`] + N calls to [`World::insert`] is correct but pays for N
//! archetype migrations on a brand-new entity that has never held any
//! component data yet -- each `insert` walks the empty-entity through a new
//! archetype, `migrate_row`-ing every column it already has (zero after the
//! first insert, one after the second, ...), even though there is nothing
//! genuinely "existing" to preserve until the LAST of the N calls. A
//! [`Bundle`] collapses that into: resolve the ONE destination archetype by
//! walking N archetype-graph edges (each edge is a cached `Vec` index read
//! after the first time any entity takes that exact transition -- see
//! [`crate::archetype::Archetype::add_edges`]'s doc), move the entity there
//! once, then push each component's value directly into its column. No
//! column is ever swap-removed and re-pushed, because a freshly spawned
//! entity has no prior column data to move.
//!
//! Implemented for tuples `(A,)` through `(A, B, C, D, E, F, G, H)`.
//!
//! ```
//! # scenedb_impl::install_static();
//! use pulsar_scenedb::World;
//! # struct Pos(f32, f32, f32);
//! # struct Vel(f32, f32, f32);
//! # struct Health(u32);
//! let mut world = World::new();
//! let e = world.spawn_bundle((Pos(0.0, 0.0, 0.0), Vel(0.0, 0.0, 0.0), Health(100)));
//! assert!(world.get::<Health>(e).is_some());
//! ```
#[allow(unused_imports)]
pub use pulsar_scenedb::bundle::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::archetype::ArchetypeId;
use crate::component::Component;
use crate::entity::Entity;
use crate::replication::ChangeTracker;
use crate::world::World;















