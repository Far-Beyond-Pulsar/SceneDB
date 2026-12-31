//! The counts of [`World::stats`].

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::replication::SharedChangeTracker;
use pulsar_scenedb::World;

struct Place([f32; 4]);
struct Health(u32);

fn filled(n: usize) -> (World, Vec<pulsar_scenedb::Entity>) {
    let mut world = World::new();
    let made = (0..n)
        .map(|at| {
            let entity = world.spawn();
            world.insert(entity, Place([at as f32; 4]));
            if at % 2 == 0 {
                world.insert(entity, Health(at as u32));
            }
            entity
        })
        .collect();
    (world, made)
}

#[test]
fn they_follow_what_the_world_holds() {
    let (mut world, made) = filled(100);
    let full = world.stats();
    assert_eq!((full.entities, full.entity_slots), (100, 100));
    assert_eq!(full.components, 150);
    assert_eq!(full.archetypes_in_use, 2);
    let entity = size_of::<pulsar_scenedb::Entity>();
    assert_eq!(full.used_bytes, 100 * entity + 100 * size_of::<Place>() + 50 * size_of::<Health>());
    assert!(full.reserved_bytes >= full.used_bytes);

    for &entity in &made[10..] {
        world.despawn(entity);
    }
    let few = world.stats();
    assert_eq!((few.entities, few.entity_slots, few.components), (10, 100, 15));
    assert!(few.used_bytes < full.used_bytes);
    assert_eq!(few.reserved_bytes, full.reserved_bytes, "the memory is kept for the next ones");

    let place = world.get::<Place>(made[3]).unwrap().0[0];
    assert_eq!((place, world.get::<Health>(made[4]).unwrap().0), (3.0, 4));
}

#[test]
fn queries_are_counted_once_each_while_it_is_on() {
    let (mut world, _) = filled(10);
    assert_eq!(world.query::<&Place>().count(), 10);
    assert_eq!(world.stats().queries, None);

    world.count_queries(true);
    assert_eq!(world.stats().queries, Some(0), "the one before does not count");
    assert_eq!(world.query::<&Place>().count(), 10);
    assert_eq!(world.query_items::<(&Place, &Health)>().count(), 5);
    world.query_mut::<&mut Health>().for_each(|(_, health)| health.0 += 1);
    world.par_for_each::<&mut Place>(2, |place| place.0[0] += 1.0);
    assert_eq!(world.stats().queries, Some(4), "one for each, whatever it finds");
    world.count_queries(true);
    assert_eq!(world.stats().queries, Some(4));

    world.count_queries(false);
    assert_eq!(world.stats().queries, None);
    world.count_queries(true);
    assert_eq!(world.stats().queries, Some(0));
}

#[test]
fn changes_are_counted_with_a_tracker() {
    let (mut world, made) = filled(10);
    assert_eq!(world.stats().changes, None);
    world.attach_change_tracker(SharedChangeTracker::new());
    let before = world.stats().changes.unwrap();
    world.get_mut::<Place>(made[0]).unwrap().0[1] = 5.0;
    assert_eq!(world.stats().changes, Some(before + 1));
    world.remove::<Health>(made[0]);
    let after = world.stats().changes;
    assert!(after > Some(before + 1));
    let _ = world.query::<&Place>().count();
    assert_eq!(world.stats().changes, after, "reading is no change");
}
