//! Two worlds with nothing in common but the ids on the wire: a server's, and the one of each player, who hears of
//! it by datagrams of which some are lost.

extern crate scenedb_api as pulsar_scenedb;

use std::collections::VecDeque;

use pulsar_scenedb::cells::world::{SchemaError, WorldFrame, WorldMirror, WorldPublisher, WorldSchema};
use pulsar_scenedb::cells::{Ack, Budget, Cell, Fanout, NetId, Parcel, Part, Range, Viewer};
use pulsar_scenedb::{Entity, ReplicationRegistry, World};
use pulsar_scenedb_derive::Replicate;

#[derive(Replicate, Default, Clone, Debug, PartialEq)]
struct Place {
    #[replicate(encoding = Position, step = 0.01)]
    at: [f64; 3],
    #[replicate(encoding = Quantized, step = 0.01, wrap = 360.0)]
    turn: f32,
    /// Not replicated.
    cache: Vec<u8>,
}

#[derive(Replicate, Clone, Debug, PartialEq)]
struct Body {
    #[replicate(encoding = Quantized, step = 0.5)]
    health: f32,
    #[replicate(encoding = Pod)]
    team: u16,
    #[replicate(encoding = Serialized, condition = Always)]
    name: String,
    #[replicate(encoding = Serialized, condition = OwnerOnly)]
    bag: Vec<u32>,
    #[replicate(encoding = Quantized, step = 1.0, condition = OwnerOnly)]
    gold: u32,
    #[replicate(encoding = Pod, condition = SkipOwner)]
    pose: u8,
    #[replicate(encoding = Pod, condition = ClientAuthority)]
    aim: i16,
    #[replicate(encoding = Pod, condition = InitialOnly)]
    seed: u32,
    #[replicate(encoding = Pod, condition = ClientToServer)]
    input: u32,
}

impl Default for Body {
    fn default() -> Self {
        let (name, bag) = (String::new(), Vec::new());
        Self { health: 100.0, team: 0, name, bag, gold: 0, pose: 0, aim: 0, seed: 0, input: 0 }
    }
}

/// One without any field of a record.
#[derive(Replicate, Default, Clone, Debug, PartialEq)]
struct Label {
    #[replicate(encoding = Serialized)]
    text: String,
}

fn schema() -> WorldSchema {
    let mut registry = ReplicationRegistry::new();
    Label::register_replication(&mut registry);
    Body::register_replication(&mut registry);
    Place::register_replication(&mut registry);
    WorldSchema::new(&registry, 50.0).unwrap()
}

struct Player {
    viewer: Viewer,
    mirror: WorldMirror,
    world: World,
    acks: VecDeque<Option<Ack>>,
    down: VecDeque<Vec<Vec<u8>>>,
}

struct Game {
    world: World,
    publisher: WorldPublisher,
    fanout: Fanout,
    players: Vec<Player>,
    tick: u32,
    seed: u64,
    loss: f64,
}

impl Game {
    fn new(players: u32, loss: f64) -> Self {
        let schema = schema();
        let range = Range { enter: 150.0, exit: 170.0, max_objects: usize::MAX };
        let player = |id| Player {
            viewer: Viewer::new([0.0; 3], id),
            mirror: WorldMirror::new(&schema, id),
            world: World::new(),
            acks: VecDeque::new(),
            down: VecDeque::new(),
        };
        Self {
            world: World::new(),
            publisher: WorldPublisher::new(&schema, 7),
            fanout: Fanout::new(schema.layout(), range),
            players: (0..players).map(player).collect(),
            tick: 0,
            seed: 5,
            loss,
        }
    }

    fn unit(&mut self) -> f64 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn step(&mut self) {
        self.tick += 1;
        let tick = self.tick;
        let made = self.publisher.publish(&self.world);
        self.fanout.begin(tick, [made.frame], made.values, made.gone);
        for player in &mut self.players {
            player.viewer.select(&self.fanout);
        }
        self.fanout.encode();
        let budget = Budget { bytes_per_s: 10_000_000, burst: 1 << 20, datagram: 1150, overhead: 30 };
        for at in 0..self.players.len() {
            let (loses, forgets) = (self.unit() < self.loss, self.unit() < self.loss);
            let player = &mut self.players[at];
            let Player { viewer, mirror, world, acks, down } = player;
            let mut datagrams = Vec::new();
            viewer.pack(&self.fanout, &budget, usize::MAX, u64::from(tick) * 33_333, |parcel| match parcel {
                Parcel::Datagram(datagram) => datagrams.push(datagram.to_vec()),
                Parcel::Values { tick, lasting, bytes } => mirror.read_values(tick, lasting, bytes).unwrap(),
            });
            mirror.entered(viewer.entered());
            mirror.left(tick, viewer.left(), viewer.dropped());
            down.push_back(if loses { Vec::new() } else { datagrams });
            if down.len() > 2 {
                for datagram in down.pop_front().unwrap() {
                    let _ = mirror.read(&datagram);
                }
            }
            mirror.apply(world).unwrap();
            acks.push_back(mirror.ack().filter(|_| !forgets));
            if acks.len() > 2 {
                if let Some(ack) = acks.pop_front().unwrap() {
                    viewer.acknowledge(ack, tick);
                }
            }
        }
    }

    fn settle(&mut self) {
        for _ in 0..60 {
            self.step();
        }
    }

    /// What player `at` has of `entity`.
    fn seen<T: pulsar_scenedb::Component + Clone>(&self, at: usize, entity: Entity) -> Option<T> {
        let player = &self.players[at];
        let there = player.mirror.entity(self.publisher.net_id(entity)?)?;
        player.world.get::<T>(there).cloned()
    }
}

fn entities(world: &World) -> usize {
    world.archetypes.iter().map(|archetype| archetype.entities.len()).sum()
}

fn place(x: f64) -> Place {
    Place { at: [x, 2.0, 3.0], turn: 90.0, cache: vec![1] }
}

#[test]
fn a_player_has_the_components_of_what_is_near() {
    let mut game = Game::new(2, 0.0);
    let hero = game.world.spawn();
    game.publisher.set_owner(hero, Some(1));
    game.world.insert(hero, place(10.0));
    let body = Body {
        health: 77.5,
        team: 3,
        name: "Ada".into(),
        bag: vec![4, 5],
        gold: 250,
        pose: 9,
        aim: -5,
        seed: 1234,
        input: 8,
    };
    game.world.insert(hero, body.clone());
    let far = game.world.spawn();
    game.world.insert(far, place(900.0));
    // Without a position it is no object.
    let nowhere = game.world.spawn();
    game.world.insert(nowhere, Label { text: "no".into() });
    game.settle();
    assert_eq!(game.publisher.len(), 2);
    assert_eq!(game.publisher.net_id(hero).unwrap().server(), 7);
    assert_eq!(game.publisher.entity(game.publisher.net_id(hero).unwrap()), Some(hero));

    let shown = Place { cache: Vec::new(), ..place(10.0) };
    assert_eq!(game.seen::<Place>(0, hero), Some(shown.clone()));
    assert_eq!(game.seen::<Place>(1, hero), Some(shown));
    let other = Body { bag: Vec::new(), gold: 0, input: 0, ..body.clone() };
    assert_eq!(game.seen::<Body>(0, hero), Some(other));
    let own = Body { pose: 0, input: 0, ..body };
    assert_eq!(game.seen::<Body>(1, hero), Some(own));
    assert_eq!(game.seen::<Place>(0, far), None);
    assert_eq!(game.players[0].mirror.owner(game.publisher.net_id(hero).unwrap()), Some(1));

    // The owner's own aim stays, and what was sent once does not change.
    let there = game.players[1].mirror.entity(game.publisher.net_id(hero).unwrap()).unwrap();
    game.players[1].world.get_mut::<Body>(there).unwrap().aim = 99;
    {
        let mut body = game.world.get_mut::<Body>(hero).unwrap();
        (body.aim, body.seed, body.health) = (40, 1, 12.0);
        body.name = "Grace".into();
    }
    game.settle();
    let (other, own) = (game.seen::<Body>(0, hero).unwrap(), game.seen::<Body>(1, hero).unwrap());
    assert_eq!((other.aim, other.seed, other.health, other.name.as_str()), (40, 1234, 12.0, "Grace"));
    assert_eq!((own.aim, own.seed, own.health, own.gold), (99, 1234, 12.0, 250));

    // Nothing is a value too.
    game.world.get_mut::<Body>(hero).unwrap().name.clear();
    game.settle();
    assert_eq!(game.seen::<Body>(0, hero).unwrap().name, "");

    // It passes to the other player.
    game.publisher.set_owner(hero, Some(0));
    game.settle();
    let (new, old) = (game.seen::<Body>(0, hero).unwrap(), game.seen::<Body>(1, hero).unwrap());
    assert_eq!((new.gold, new.bag), (250, vec![4, 5]));
    assert_eq!((old.pose, old.aim), (9, 40));

    // At rest nothing is written: a client's systems see no change.
    let mut cursor = game.players[0].world.open_change_cursor::<Body>();
    let mut changes = Vec::new();
    game.settle();
    let _ = game.players[0].world.read_changes(&mut cursor, &mut changes);
    assert!(changes.is_empty());
}

#[test]
fn components_come_and_go() {
    let mut game = Game::new(1, 0.0);
    let thing = game.world.spawn();
    game.world.insert(thing, place(10.0));
    game.settle();
    assert_eq!(game.seen::<Label>(0, thing), None);
    game.world.insert(thing, Label { text: "x".repeat(5_000) });
    game.settle();
    assert_eq!(game.seen::<Label>(0, thing).unwrap().text.len(), 5_000);
    game.world.remove::<Label>(thing);
    game.settle();
    assert_eq!(game.seen::<Label>(0, thing), None);
    game.world.insert(thing, Label { text: "back".into() });
    game.settle();
    assert_eq!(game.seen::<Label>(0, thing).unwrap().text, "back");
    // Replaced whole, though nothing told which of its fields differ.
    game.world.insert(thing, Label { text: "again".into() });
    game.world.insert(thing, place(20.0));
    game.settle();
    assert_eq!(game.seen::<Label>(0, thing).unwrap().text, "again");
    assert_eq!(game.seen::<Place>(0, thing).unwrap().at, [20.0, 2.0, 3.0]);
    game.world.despawn(thing);
    game.settle();
    assert_eq!((game.publisher.len(), entities(&game.players[0].world)), (0, 0));
}

/// Where the publisher's index has `entity` after a frame: the blocks that were sent with it in them.
fn blocks(made: &WorldFrame, id: NetId) -> Vec<(u32, Cell)> {
    let parts = made.frame.parts.iter();
    let holds = |part: &&Part| made.frame.ids[part.from as usize..][..part.slots as usize].contains(&id);
    parts.filter(holds).map(|part| (part.segment, part.cell)).collect()
}

#[test]
fn a_move_updates_the_cells_once_and_leaves_nothing_behind() {
    let mut game = Game::new(0, 0.0);
    let thing = game.world.spawn();
    game.world.insert(thing, place(10.0));
    // A neighbour keeps the first cell in use.
    let neighbour = game.world.spawn();
    game.world.insert(neighbour, place(12.0));
    let made = game.publisher.publish(&game.world);
    let id = game.publisher.net_id(thing).unwrap();
    let [(first, cell)] = blocks(&made, id)[..] else { panic!("it is in one cell") };
    let quiet = |made: WorldFrame| {
        made.frame.parts.is_empty() && made.frame.closed.is_empty() && made.values.is_empty() && made.gone.is_empty()
    };
    assert!(quiet(game.publisher.publish(&game.world)));

    // Written three times in one frame, it is moved once, to where it was put last.
    for x in [300.0, 600.0, 900.0] {
        game.world.get_mut::<Place>(thing).unwrap().at[0] = x;
    }
    let made = game.publisher.publish(&game.world);
    let [(second, there)] = blocks(&made, id)[..] else { panic!("it is in one cell") };
    assert_ne!((first, cell), (second, there));
    let mut sent: Vec<u32> = made.frame.parts.iter().map(|part| part.segment).collect();
    sent.sort_unstable();
    let mut both = [first, second];
    both.sort_unstable();
    assert_eq!(sent, both, "the cell it left and the one it came to, once each");
    let left = made.frame.parts.iter().find(|part| part.segment == first).unwrap();
    let ids = &made.frame.ids[left.from as usize..][..left.slots as usize];
    let ids: Vec<NetId> = ids.iter().copied().filter(|id| !id.is_none()).collect();
    let stays = game.publisher.net_id(neighbour).unwrap();
    assert_eq!((left.cell, ids), (cell, vec![stays]), "only the neighbour is left there");
    assert!(quiet(game.publisher.publish(&game.world)), "the next frame has nothing to do");

    // The last one to leave closes the cell.
    game.world.get_mut::<Place>(thing).unwrap().at[0] = -900.0;
    let made = game.publisher.publish(&game.world);
    assert_eq!((blocks(&made, id).len(), made.frame.closed), (1, vec![second]));
    assert!(quiet(game.publisher.publish(&game.world)));
}

/// Things walk, change, appear, vanish and come into and out of range while a fifth of everything is lost. When it
/// rests, every player has what is near, as it is, and nothing else.
#[test]
fn a_lively_world_arrives_whole() {
    let mut game = Game::new(3, 0.2);
    let mut things: Vec<Entity> = Vec::new();
    let new = |game: &mut Game| {
        let entity = game.world.spawn();
        let at = [game.unit() * 600.0, 0.0, game.unit() * 600.0];
        game.world.insert(entity, Place { at, ..Place::default() });
        if game.unit() < 0.7 {
            game.world.insert(entity, Body { seed: 5, ..Body::default() });
        }
        entity
    };
    for _ in 0..200 {
        let entity = new(&mut game);
        things.push(entity);
    }
    for round in 0..300 {
        for &entity in &things {
            let (dx, dz) = (game.unit() * 4.0 - 2.0, game.unit() * 4.0 - 2.0);
            let mut place = game.world.get_mut::<Place>(entity).unwrap();
            place.at[0] += dx;
            place.at[2] += dz;
        }
        for _ in 0..5 {
            let at = (game.unit() * things.len() as f64) as usize;
            let (what, owner) = (game.unit(), (game.unit() * 3.0) as u32);
            let entity = things[at];
            if let Some(mut body) = game.world.get_mut::<Body>(entity) {
                body.health = round as f32;
                body.name = format!("{round}");
                body.gold += 1;
            }
            if what < 0.2 {
                game.world.despawn(entity);
                things[at] = new(&mut game);
            } else if what < 0.4 {
                game.world.insert(entity, Label { text: format!("label {round}") });
            } else if what < 0.6 {
                game.world.remove::<Label>(entity);
            } else if what < 0.8 {
                game.publisher.set_owner(entity, Some(owner));
            }
        }
        for at in 0..3 {
            let look = [f64::from(round) * 2.0, 0.0, 200.0 * at as f64];
            game.players[at].viewer.look_from(look);
        }
        game.step();
    }
    game.settle();
    let mut near = 0;
    for at in 0..3 {
        let look = [598.0, 0.0, 200.0 * at as f64];
        for &entity in &things {
            let truth = game.world.get::<Place>(entity).unwrap();
            let distance = (0..3).map(|i| (truth.at[i] - look[i]).powi(2)).sum::<f64>().sqrt();
            let Some(place) = game.seen::<Place>(at, entity) else {
                assert!(distance > 150.0, "player {at} lacks {entity:?} at {distance}");
                continue;
            };
            near += 1;
            assert!((0..3).all(|i| (place.at[i] - truth.at[i]).abs() <= 0.0051), "{place:?} {truth:?}");
            assert_eq!(game.seen::<Label>(at, entity).as_ref(), game.world.get::<Label>(entity));
            let mine = game.players[at].mirror.owner(game.publisher.net_id(entity).unwrap()) == Some(at as u32);
            let (seen, truth) = (game.seen::<Body>(at, entity), game.world.get::<Body>(entity));
            assert_eq!(seen.is_some(), truth.is_some());
            if let (Some(seen), Some(truth)) = (seen, truth) {
                assert_eq!((seen.health, &seen.name, seen.seed), (truth.health, &truth.name, truth.seed));
                assert!(!mine || seen.gold == truth.gold, "{seen:?} {truth:?}");
            }
        }
        // No entity without an object.
        assert_eq!(entities(&game.players[at].world), game.players[at].viewer.objects());
    }
    assert!(near > 60, "{near}");
}

#[test]
fn a_registry_without_a_place_is_refused_and_a_changed_one_differs() {
    let mut registry = ReplicationRegistry::new();
    Label::register_replication(&mut registry);
    assert_eq!(WorldSchema::new(&registry, 50.0).unwrap_err(), SchemaError::NoPosition);
    Place::register_replication(&mut registry);
    let one = WorldSchema::new(&registry, 50.0).unwrap().fingerprint();
    assert_eq!(one, WorldSchema::new(&registry, 50.0).unwrap().fingerprint());
    assert_ne!(one, WorldSchema::new(&registry, 60.0).unwrap().fingerprint());
    assert_ne!(one, schema().fingerprint());
}
