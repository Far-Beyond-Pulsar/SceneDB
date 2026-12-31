//! Millions of mixed operations on worlds, each one compared with a plain model of what the world should hold.
//!
//! The other stress tests repeat one kind of operation, or run a few thousand. A mistake that needs a long mixed
//! history (a swapped row that keeps an old value, a slot that is never used again, a value dropped twice) shows
//! only here. The seed is fixed, so a failure repeats.

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::*;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

/// A debug build checks the same things over a shorter history.
const OPERATIONS: usize = if cfg!(debug_assertions) { 2_000_000 } else { 4_000_000 };
const MOST_ENTITIES: usize = 4_000;

/// Plain data, moved between archetypes by a copy of its bytes.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Plain(u64);
/// Too large for the inline copy, so it takes the other path.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Wide([u64; 32]);
/// Owns memory: a second drop or a stale copy of it is a crash or a wrong text.
struct Text(String);
/// Counts how many of its values exist.
struct Counted(u64, Arc<AtomicI64>);
struct Marker;

impl Counted {
    fn new(value: u64, live: &Arc<AtomicI64>) -> Self {
        live.fetch_add(1, Ordering::Relaxed);
        Self(value, Arc::clone(live))
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.1.fetch_sub(1, Ordering::Relaxed);
    }
}

/// What one entity should hold.
#[derive(Clone, Default)]
struct Expected {
    plain: Option<u64>,
    wide: Option<u64>,
    text: Option<u64>,
    counted: Option<u64>,
    marker: bool,
}

/// A world and the model it has to agree with.
struct Checked {
    world: World,
    expected: Vec<(Entity, Expected)>,
    destroyed: Vec<Entity>,
    live: Arc<AtomicI64>,
}

impl Checked {
    fn new() -> Self {
        Self { world: World::new(), expected: Vec::new(), destroyed: Vec::new(), live: Arc::default() }
    }

    /// One random operation. Every returned value is compared with the model at once.
    fn step(&mut self, rng: &mut StdRng) {
        let value: u64 = rng.gen();
        let kind = rng.gen_range(0..100);
        if self.expected.is_empty() || (kind < 8 && self.expected.len() < MOST_ENTITIES) {
            self.expected.push((self.world.spawn(), Expected::default()));
            return;
        }
        let at = rng.gen_range(0..self.expected.len());
        if kind < 15 {
            let (entity, _) = self.expected.swap_remove(at);
            assert!(self.world.despawn(entity));
            assert!(!self.world.despawn(entity), "an entity was destroyed twice");
            // A sample of the old handles, kept for the whole history: their slots are used again many times.
            if self.destroyed.len() < 10_000 {
                self.destroyed.push(entity);
            } else {
                let place = rng.gen_range(0..self.destroyed.len());
                self.destroyed[place] = entity;
            }
            return;
        }
        let (entity, expected) = &mut self.expected[at];
        let (world, entity) = (&mut self.world, *entity);
        match kind {
            15..=26 => {
                world.insert(entity, Plain(value));
                expected.plain = Some(value);
            }
            27..=36 => {
                world.insert(entity, Wide([value; 32]));
                expected.wide = Some(value);
            }
            37..=46 => {
                world.insert(entity, Text(value.to_string()));
                expected.text = Some(value);
            }
            47..=56 => {
                world.insert(entity, Counted::new(value, &self.live));
                expected.counted = Some(value);
            }
            57..=60 => {
                world.insert(entity, Marker);
                expected.marker = true;
            }
            61..=68 => assert_eq!(world.remove::<Plain>(entity).map(|v| v.0), expected.plain.take()),
            69..=75 => assert_eq!(world.remove::<Wide>(entity).map(|v| v.0), expected.wide.take().map(|v| [v; 32])),
            76..=82 => {
                assert_eq!(world.remove::<Text>(entity).map(|v| v.0), expected.text.take().map(|v| v.to_string()))
            }
            83..=89 => assert_eq!(world.remove::<Counted>(entity).map(|v| v.0), expected.counted.take()),
            90..=92 => assert_eq!(world.remove::<Marker>(entity).is_some(), std::mem::take(&mut expected.marker)),
            _ => {
                let plain = world.get_mut::<Plain>(entity);
                assert_eq!(plain.is_some(), expected.plain.is_some());
                if let Some(mut plain) = plain {
                    plain.0 = value;
                    expected.plain = Some(value);
                }
            }
        }
    }

    /// The whole world against the whole model.
    fn check(&self) {
        let world = &self.world;
        world.assert_archetype_consistency();
        for (entity, expected) in &self.expected {
            assert!(world.is_alive(*entity));
            assert_eq!(world.get::<Plain>(*entity).map(|v| v.0), expected.plain);
            assert_eq!(world.get::<Wide>(*entity).map(|v| v.0), expected.wide.map(|v| [v; 32]));
            assert_eq!(world.get::<Text>(*entity).map(|v| v.0.clone()), expected.text.map(|v| v.to_string()));
            assert_eq!(world.get::<Counted>(*entity).map(|v| v.0), expected.counted);
            assert_eq!(world.get::<Marker>(*entity).is_some(), expected.marker);
        }
        for entity in &self.destroyed {
            assert!(!world.is_alive(*entity), "a destroyed entity is alive again");
            assert!(world.get::<Plain>(*entity).is_none(), "a destroyed entity gives the values of a newer one");
        }

        // A query gives each entity that has the components once, with its own values, and nothing else.
        self.assert_query(world.query::<()>().map(|(e, _)| e), |_| true);
        self.assert_query(world.query::<&Marker>().map(|(e, _)| e), |x| x.marker);
        let pairs = world.query::<(&Plain, &Text)>().map(|(e, (plain, text))| {
            let expected = &self.expected.iter().find(|(entity, _)| *entity == e).expect("an entity nobody made").1;
            assert_eq!((Some(plain.0), Some(text.0.clone())), (expected.plain, expected.text.map(|v| v.to_string())));
            e
        });
        self.assert_query(pairs, |x| x.plain.is_some() && x.text.is_some());

        let counted = self.expected.iter().filter(|(_, x)| x.counted.is_some()).count();
        assert_eq!(self.live.load(Ordering::Relaxed), counted as i64, "a value was leaked or dropped twice");
        let slots = world.entity_slots.len();
        assert!(slots <= MOST_ENTITIES, "{slots} slots for at most {MOST_ENTITIES} entities: slots are not used again");
        assert_eq!(slots - world.free_slots.len(), self.expected.len());
    }

    fn assert_query(&self, found: impl Iterator<Item = Entity>, wanted: impl Fn(&Expected) -> bool) {
        let mut found: Vec<Entity> = found.collect();
        let mut wanted: Vec<Entity> = self.expected.iter().filter(|(_, x)| wanted(x)).map(|(e, _)| *e).collect();
        found.sort_by_key(|e| e.0);
        wanted.sort_by_key(|e| e.0);
        assert!(found == wanted, "a query gave {} entities where {} fit", found.len(), wanted.len());
    }

    fn run(&mut self, seed: u64, operations: usize) {
        let mut rng = StdRng::seed_from_u64(seed);
        for operation in 0..operations {
            self.step(&mut rng);
            if operation % (operations / 20) == 0 {
                self.check();
            }
        }
        self.check();
    }

    fn destroy_all(&mut self) {
        for (entity, _) in std::mem::take(&mut self.expected) {
            assert!(self.world.despawn(entity));
        }
        self.check();
    }

    /// The room the world keeps: slots, archetypes, and rows over all archetypes.
    fn room(&self) -> (usize, usize, usize) {
        let archetypes = &self.world.archetypes;
        (self.world.entity_slots.len(), archetypes.len(), archetypes.iter().map(|a| a.entities.capacity()).sum())
    }
}

#[test]
fn millions_of_mixed_operations_keep_the_world_right_and_leave_nothing() {
    let mut checked = Checked::new();
    // A reader that never reads: what it has not read may not pile up either.
    let mut idle = checked.world.open_change_cursor::<Plain>();
    checked.run(1, OPERATIONS / 2);
    checked.destroy_all();
    let room = checked.room();

    // The same history again fits in the room that the first one left.
    checked.run(1, OPERATIONS / 2);
    checked.destroy_all();
    assert_eq!(checked.room(), room, "the same work took more room the second time");

    let mut changes = Vec::new();
    assert_eq!(checked.world.read_changes(&mut idle, &mut changes), change_journal::ChangeRead::Overflowed);
    assert!(changes.is_empty());

    let live = Arc::clone(&checked.live);
    checked.run(2, 10_000);
    assert!(live.load(Ordering::Relaxed) > 0);
    drop(checked);
    assert_eq!(live.load(Ordering::Relaxed), 0, "a dropped world left values behind");
}

/// Two worlds that are changed in turn, as a level in play is beside the one being edited. Their entity ids overlap,
/// so a query that reached into the other world would give a handle that looks right.
#[test]
fn queries_of_two_worlds_never_mix() {
    let (mut first, mut second) = (Checked::new(), Checked::new());
    let (mut a, mut b) = (StdRng::seed_from_u64(3), StdRng::seed_from_u64(4));
    let operations = OPERATIONS / 10;
    for operation in 0..operations {
        first.step(&mut a);
        second.step(&mut b);
        if operation % (operations / 20) == 0 {
            first.check();
            second.check();
        }
    }
    let shared = first.expected.iter().filter(|(e, _)| second.expected.iter().any(|(other, _)| other == e)).count();
    assert!(shared > 0, "the two worlds have to share ids for this to prove anything");

    // Emptying one leaves the other as it was.
    first.destroy_all();
    second.check();
    drop(first);
    second.check();
}
