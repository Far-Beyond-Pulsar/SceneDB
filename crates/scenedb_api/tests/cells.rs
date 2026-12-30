//! Replication by cells against a simulated network: datagrams are lost both
//! ways, arrive late, and stop for a while. Whatever a player is told must be
//! what the server had at that tick, and in the end every player has exactly
//! the objects in range.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use scenedb_api::cells::{
    Ack, Anchor, Audience, Budget, Fanout, Layout, Mirror, NetId, Number, Parcel, Place, Publisher, Range, Said, Seen, State,
    Value, Viewer,
};
use scenedb_api::stream::FrameKey;

const STEP: f64 = 1.0 / 2048.0;
/// Ticks a datagram takes one way.
const LATENCY: usize = 2;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

type Values = [f64; 9];
/// What a player must see: what the object is on, where it is there, and its plain bytes.
type Truth = (FrameKey, Values, [u8; 4]);

const LEVEL: FrameKey = FrameKey(0);
const PLANET: FrameKey = FrameKey(300);

/// The layout: a place in the world, a turn, a size, and four plain bytes.
fn layout() -> Layout {
    let place = Number::steps(STEP);
    let turn = Number::degrees(360.0 / 65_536.0);
    let size = Number::steps(1.0 / 1024.0);
    let numbers = [place, place, place, turn, turn, turn, size, size, size];
    Layout::new(50.0, &numbers, 4, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
}

/// The plain bytes of an object: they change now and then, a few at a time.
fn plain(id: NetId, tick: u32) -> [u8; 4] {
    let health = 100 - (tick / 8 + id.object() as u32) % 100;
    [health as u8, id.object() as u8, 0, u8::from(tick % 40 < 3)]
}

/// Objects come from several servers, and their own numbers repeat.
fn net_id(number: u32) -> NetId {
    NetId::new((number % 3) as u16, u64::from(number / 3 + 1))
}

struct Object {
    number: u32,
    on: FrameKey,
    place: Option<Place>,
    values: Values,
    velocity: [f64; 2],
    /// What it says of itself.
    says: BTreeMap<u16, (Audience, Vec<u8>)>,
}

/// What travels to a player. Told and forgotten objects are never lost, and
/// neither are long values.
struct Delivery {
    datagrams: Vec<Vec<u8>>,
    long: Vec<(bool, Vec<u8>)>,
    entered: Vec<NetId>,
    left: Vec<NetId>,
    dropped: Vec<u32>,
    tick: u32,
}

struct Player {
    viewer: Viewer,
    mirror: Mirror,
    on: FrameKey,
    at: [f64; 3],
    knows: HashSet<NetId>,
    /// What each object says, as of which tick, and whether that lasts.
    heard: HashMap<(NetId, u16), (u32, bool, Vec<u8>)>,
    down: VecDeque<Delivery>,
    up: VecDeque<Option<Ack>>,
    budget: Budget,
    /// What the way there takes with each send, and what it did not take yet: up to two datagrams, as a
    /// transport saves it up.
    limit: usize,
    left: usize,
    /// How many sends left something for the limit.
    held_back: usize,
    datagrams: usize,
    bytes: usize,
}

struct World {
    rng: Rng,
    side: f64,
    tick: u32,
    next: u32,
    /// The tick from which the plain bytes rest.
    rests: u32,
    objects: BTreeMap<NetId, Object>,
    /// Every object's state at every tick, as published.
    past: HashMap<(NetId, u32), Truth>,
    /// Where the planet is, if there is one. Every third object is on it and every second player.
    planet: Option<Anchor>,
    publisher: Publisher,
    fanout: Fanout,
    players: Vec<Player>,
    loss: f64,
    said: Vec<Value>,
    gone: Vec<NetId>,
}

fn budget(bytes_per_s: u64) -> Budget {
    Budget {
        bytes_per_s,
        burst: 16_384,
        datagram: 1150,
        overhead: 30,
    }
}

fn close(a: &[f64], b: &[f64]) -> bool {
    (0..3).all(|i| (a[i] - b[i]).abs() <= STEP)
        && (3..6).all(|i| {
            let turn = (a[i] - b[i]).rem_euclid(360.0);
            turn.min(360.0 - turn) < 0.01
        })
        && (6..9).all(|i| (a[i] - b[i]).abs() < 0.001)
}

impl World {
    fn new(objects: usize, players: usize, side: f64, range: Range, loss: f64) -> Self {
        let layout = layout();
        let mut world = Self {
            rng: Rng(42),
            side,
            tick: 0,
            next: 1,
            rests: u32::MAX,
            objects: BTreeMap::new(),
            past: HashMap::new(),
            planet: None,
            fanout: Fanout::new(&layout, range),
            publisher: Publisher::new(&layout),
            players: Vec::new(),
            loss,
            said: Vec::new(),
            gone: Vec::new(),
        };
        for _ in 0..objects {
            world.spawn();
        }
        for i in 0..players {
            let at = [world.rng.unit() * side, 0.0, world.rng.unit() * side];
            world.players.push(Player {
                viewer: Viewer::new(at, i as u32),
                mirror: Mirror::new(&layout),
                on: LEVEL,
                at,
                knows: HashSet::new(),
                heard: HashMap::new(),
                down: VecDeque::new(),
                up: VecDeque::new(),
                budget: budget(10_000_000),
                limit: usize::MAX,
                left: 0,
                held_back: 0,
                datagrams: 0,
                bytes: 0,
            });
        }
        world
    }

    fn spawn(&mut self) {
        let mut unit = || self.rng.unit();
        let values = [
            unit() * self.side,
            unit() * 80.0,
            unit() * self.side,
            0.0,
            unit() * 360.0,
            0.0,
            1.0,
            1.0,
            if unit() < 0.1 { 2.5 } else { 1.0 },
        ];
        let velocity = if unit() < 0.3 {
            [0.0; 2]
        } else {
            [unit() - 0.5, unit() - 0.5]
        };
        let number = self.next;
        let id = net_id(number);
        self.objects.insert(
            id,
            Object {
                number,
                on: if self.planet.is_some() && number % 3 == 0 { PLANET } else { LEVEL },
                place: None,
                values,
                velocity,
                says: BTreeMap::new(),
            },
        );
        self.next += 1;
        self.say(id, 0, Audience::Near, 3);
        match number % 10 {
            0 => self.say(id, 1, Audience::Everyone, 4),
            1 => self.say(id, 2, Audience::Player(number / 10 % 3), 5),
            _ => {}
        }
    }

    /// Object `id` says something new of this length.
    fn say(&mut self, id: NetId, field: u16, to: Audience, length: usize) {
        let new = (self.rng.unit() * 250.0) as u8;
        let bytes = vec![new; length];
        self.said.push(Value {
            object: id,
            field,
            to,
            bytes: bytes.as_slice().into(),
        });
        let object = self.objects.get_mut(&id).expect("it exists");
        object.says.insert(field, (to, bytes));
    }

    /// A few objects say something new; now and then it is long, and now and
    /// then one is for another player from now on.
    fn talk(&mut self) {
        let ids: Vec<NetId> = self.objects.keys().copied().collect();
        for _ in 0..ids.len() / 20 {
            let id = ids[self.rng.below(ids.len())];
            let number = self.objects[&id].number;
            let length = if self.rng.unit() < 0.02 { 3_000 } else { 2 };
            self.say(id, 0, Audience::Near, length);
            if number % 10 == 1 {
                let player = self.rng.below(self.players.len()) as u32;
                self.say(id, 2, Audience::Player(player), 5);
            }
            if number % 10 == 0 {
                self.say(id, 1, Audience::Everyone, 4);
            }
        }
    }

    fn play(&mut self) {
        for object in self.objects.values_mut() {
            // Every seventh one goes away and comes back, tick by tick.
            let sign = if object.number % 7 == 0 && self.tick % 2 == 0 {
                -1.0
            } else {
                1.0
            };
            for (axis, speed) in [0, 2].into_iter().zip(object.velocity) {
                object.values[axis] = (object.values[axis] + sign * speed).rem_euclid(self.side);
            }
            if object.velocity != [0.0; 2] {
                object.values[4] = (object.values[4] + sign * 3.0).rem_euclid(360.0);
            }
        }
        if self.tick % 3 == 0 {
            let ids: Vec<NetId> = self.objects.keys().copied().collect();
            let id = ids[self.rng.below(ids.len())];
            if let Some(place) = self.objects.remove(&id).and_then(|gone| gone.place) {
                self.publisher.remove(place);
            }
            self.gone.push(id);
            self.spawn();
        }
        self.talk();
        for player in &mut self.players {
            player.at[0] = (player.at[0] + 1.5).rem_euclid(self.side);
            player.viewer.look_from(in_world(self.planet, player.on, player.at));
        }
    }

    /// Put a planet into the world, with some of what there is on it.
    fn add_planet(&mut self) {
        // Turned a quarter about y, and out of sight of the level's objects.
        let axes = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
        self.planet = Some(Anchor { origin: [1.0e11, 0.0, 0.0], axes });
        for object in self.objects.values_mut().filter(|object| object.number % 3 == 0) {
            object.on = PLANET;
        }
        for player in self.players.iter_mut().step_by(2) {
            player.on = PLANET;
        }
    }

    /// The planet goes on, as fast as Earth does, and every now and then something leaves it or comes to it.
    fn fly(&mut self) {
        if let Some(planet) = &mut self.planet {
            planet.origin[2] += 1_000.0;
        }
        self.fanout.set_anchor(PLANET, self.planet);
        if self.tick % 5 == 0 {
            let ids: Vec<NetId> = self.objects.keys().copied().collect();
            let id = ids[self.rng.below(ids.len())];
            let object = self.objects.get_mut(&id).expect("it exists");
            object.on = if object.on == LEVEL { PLANET } else { LEVEL };
        }
    }

    /// One send and everything that arrives. `cut`: this player gets nothing.
    fn step(&mut self, cut: Option<usize>) {
        self.tick += 1;
        let tick = self.tick;
        for (&id, object) in &mut self.objects {
            let bytes = plain(id, tick.min(self.rests));
            let state = State { numbers: &object.values, bytes: &bytes };
            assert!(self.publisher.set_in(object.on, id, &mut object.place, state));
            self.past.insert((id, tick), (object.on, object.values, bytes));
        }
        let frame = self.publisher.publish();
        let (said, gone) = (self.said.drain(..), self.gone.drain(..));
        self.fanout.begin(tick, [frame], said, gone);
        for player in &mut self.players {
            player.viewer.select(&self.fanout);
        }
        self.fanout.encode();
        let now_us = u64::from(tick) * 33_333;
        for (i, player) in self.players.iter_mut().enumerate() {
            let (mut datagrams, mut long) = (Vec::new(), Vec::new());
            let (rng, loss) = (&mut self.rng, self.loss);
            player.left = player.left.saturating_add(player.limit).min(player.limit.max(2 * 1180));
            let (mut count, mut bytes) = (0, 0);
            let held_back = player.viewer.pack(
                &self.fanout,
                &player.budget,
                player.left,
                now_us,
                |parcel| {
                    let datagram = match parcel {
                        Parcel::Datagram(datagram) => datagram,
                        Parcel::Values {
                            lasting,
                            bytes: said,
                            ..
                        } => {
                            count += 1;
                            bytes += said.len();
                            long.push((lasting, said.to_vec()));
                            return;
                        }
                    };
                    assert!(datagram.len() <= player.budget.datagram);
                    count += 1;
                    bytes += datagram.len();
                    if rng.unit() >= loss && cut != Some(i) {
                        datagrams.push(datagram.to_vec());
                    }
                },
            );
            let spent = bytes + count * player.budget.overhead;
            assert!(!long.is_empty() || spent <= player.left);
            player.left = player.left.saturating_sub(spent);
            player.held_back += usize::from(held_back);
            player.datagrams += count;
            player.bytes += bytes;
            player.down.push_back(Delivery {
                datagrams,
                long,
                entered: player.viewer.entered().to_vec(),
                left: player.viewer.left().to_vec(),
                dropped: player.viewer.dropped().to_vec(),
                tick,
            });
            if player.down.len() > LATENCY {
                let parcel = player.down.pop_front().unwrap();
                receive(player, parcel, &self.past);
            }
            let ack = player.mirror.ack();
            let heard = rng.unit() >= loss && cut != Some(i);
            player.up.push_back(ack.filter(|_| heard));
            if player.up.len() > LATENCY {
                if let Some(ack) = player.up.pop_front().unwrap() {
                    player.viewer.acknowledge(ack, tick);
                }
            }
        }
    }

    /// Every player has exactly what is in range, where it is.
    fn check(&mut self, range: &Range) {
        for (i, player) in self.players.iter_mut().enumerate() {
            for (id, object) in &self.objects {
                let [x, y, z, ..] = object.values;
                let object_at = in_world(self.planet, object.on, [x, y, z]);
                let player_at = in_world(self.planet, player.on, player.at);
                let distance = (0..3)
                    .map(|axis| (object_at[axis] - player_at[axis]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let knows = player.knows.contains(id);
                assert!(knows || distance > range.enter, "player {i} lacks {id:?}");
                // A cell's diagonal further at most, and what it overhangs.
                assert!(!knows || distance < range.exit + 100.0);
                if knows {
                    let seen = player.mirror.find(*id).expect("a state");
                    let values = seen.state.numbers;
                    assert_eq!(seen.frame, object.on, "player {i}, object {id:?}");
                    assert_eq!(seen.state.bytes, plain(*id, self.tick.min(self.rests)), "{id:?}");
                    assert!(
                        close(values, &object.values),
                        "player {i}, object {id:?}: {values:?} for {:?}",
                        object.values
                    );
                }
                for (&field, (to, bytes)) in &object.says {
                    let expected = match *to {
                        Audience::Near => knows,
                        Audience::Everyone => true,
                        Audience::Player(player) => player as usize == i,
                    };
                    let heard = player.heard.get(&(*id, field)).map(|(_, _, heard)| heard);
                    if expected {
                        assert_eq!(heard, Some(bytes), "player {i}, object {id:?}, {field}");
                    } else if *to == Audience::Near {
                        assert_eq!(heard, None, "player {i}, object {id:?}");
                    }
                }
            }
            let gone = player
                .knows
                .iter()
                .find(|id| !self.objects.contains_key(id));
            assert_eq!(gone, None, "player {i} still has it");
            assert_eq!(player.knows.len(), player.viewer.objects());
        }
    }
}

/// Where the place `at` on `on` is in the world.
fn in_world(planet: Option<Anchor>, on: FrameKey, at: [f64; 3]) -> [f64; 3] {
    match planet {
        Some(Anchor { origin, axes }) if on == PLANET => {
            std::array::from_fn(|i| origin[i] + (0..3).map(|axis| axes[axis][i] * at[axis]).sum::<f64>())
        }
        _ => at,
    }
}

fn receive(player: &mut Player, parcel: Delivery, past: &HashMap<(NetId, u32), Truth>) {
    let heard = &mut player.heard;
    let mut hear = |said: Said<'_>| {
        let new = (said.tick, said.lasting, said.bytes.to_vec());
        let known = heard
            .entry((said.object, said.field))
            .or_insert_with(|| new.clone());
        if known.0 <= said.tick {
            *known = new;
        }
    };
    for (lasting, bytes) in &parcel.long {
        let read = player
            .mirror
            .read_values(parcel.tick, *lasting, bytes, &mut hear);
        assert_eq!(read, Ok(()));
    }
    for datagram in &parcel.datagrams {
        // What cannot be read is a block whose baseline was lost with an
        // earlier subscription; what can be must be the truth.
        let state = |seen: Seen<'_>| {
            let (on, values, bytes) = &past[&(seen.object, seen.tick)];
            assert_eq!(seen.frame, *on, "{seen:?}");
            assert!(close(seen.state.numbers, values), "{seen:?} is {values:?}");
            assert_eq!(seen.state.bytes, bytes, "{seen:?}");
        };
        let _ = player.mirror.read(datagram, state, &mut hear);
    }
    for id in parcel.entered {
        assert!(player.knows.insert(id), "{id:?} entered twice");
    }
    for id in parcel.left {
        assert!(player.knows.remove(&id), "{id:?} left twice");
        player
            .heard
            .retain(|(object, _), (_, lasting, _)| *object != id || *lasting);
    }
    player.mirror.forget(parcel.tick, &parcel.dropped);
}

const RANGE: Range = Range {
    enter: 150.0,
    exit: 170.0,
    max_objects: usize::MAX,
};

#[test]
fn every_player_ends_with_what_is_in_range() {
    let mut world = World::new(600, 12, 800.0, RANGE, 0.2);
    for tick in 0..400 {
        world.play();
        // One player hears nothing for longer than the history lasts.
        world.step((100..150).contains(&tick).then_some(3));
    }
    world.rests = world.tick;
    for _ in 0..80 {
        world.step(None);
    }
    world.check(&RANGE);

    // With everything said and acknowledged, silence.
    let said: usize = world.players.iter().map(|p| p.datagrams).sum();
    for _ in 0..20 {
        world.step(None);
    }
    assert_eq!(said, world.players.iter().map(|p| p.datagrams).sum::<usize>());

    // One object moves after a long rest: a few bytes, not whole segments.
    let bytes: usize = world.players.iter().map(|p| p.bytes).sum();
    let near = world.players[0].at;
    let object = world.objects.values_mut().min_by(|a, b| {
        let far = |o: &Object| (o.values[0] - near[0]).powi(2) + (o.values[2] - near[2]).powi(2);
        far(a).total_cmp(&far(b))
    });
    object.unwrap().values[1] += 0.01;
    world.loss = 0.0;
    for _ in 0..10 {
        world.step(None);
    }
    let sent = world.players.iter().map(|p| p.bytes).sum::<usize>() - bytes;
    assert!(sent > 0 && sent < 40 * world.players.len(), "{sent} bytes");
    world.check(&RANGE);
}

#[test]
fn a_planet_goes_on_and_nothing_is_said_of_what_rests_on_it() {
    let mut world = World::new(600, 12, 800.0, RANGE, 0.2);
    world.add_planet();
    for tick in 0..400 {
        world.play();
        world.fly();
        world.step((100..150).contains(&tick).then_some(2));
    }
    world.rests = world.tick;
    // The planet goes on, with its players.
    let go_on = |world: &mut World| {
        if let Some(planet) = &mut world.planet {
            planet.origin[2] += 1_000.0;
        }
        world.fanout.set_anchor(PLANET, world.planet);
        for player in &mut world.players {
            player.viewer.look_from(in_world(world.planet, player.on, player.at));
        }
        world.step(None);
    };
    for _ in 0..80 {
        go_on(&mut world);
    }
    world.check(&RANGE);
    assert!(world.players.iter().all(|player| player.knows.len() > 5));
    let said: usize = world.players.iter().map(|p| p.datagrams).sum();
    for _ in 0..20 {
        go_on(&mut world);
    }
    assert_eq!(said, world.players.iter().map(|p| p.datagrams).sum::<usize>());
    world.check(&RANGE);
}

#[test]
fn a_small_budget_is_kept_and_starves_nothing() {
    let mut world = World::new(600, 3, 400.0, RANGE, 0.05);
    let limit = 12_000;
    for player in &mut world.players {
        player.budget = budget(limit);
    }
    for _ in 0..300 {
        world.play();
        world.step(None);
    }
    for player in &world.players {
        let spent = player.bytes + player.datagrams * player.budget.overhead;
        let allowed = limit as f64 * 10.0 + player.budget.burst as f64;
        assert!((spent as f64) < allowed, "{spent} of {allowed}");
        // Even so every object in range was heard of in the last seconds.
        assert!(spent as f64 > allowed * 0.8);
    }
    let newest = world.tick;
    for player in &mut world.players {
        for id in player.knows.clone() {
            let Some(seen) = player.mirror.find(id) else { continue };
            let tick = seen.tick;
            let still = world
                .objects
                .get(&id)
                .is_none_or(|o| o.velocity == [0.0; 2]);
            assert!(
                still || newest - tick < 120,
                "{id:?} is {} old",
                newest - tick
            );
        }
    }
    world.rests = world.tick;
    for _ in 0..300 {
        world.step(None);
    }
    world.check(&RANGE);
}

#[test]
fn a_narrow_way_is_kept_to_and_starves_nothing() {
    let mut world = World::new(600, 3, 400.0, RANGE, 0.05);
    for player in &mut world.players {
        player.limit = 500;
    }
    for _ in 0..300 {
        world.play();
        world.step(None);
    }
    for player in &world.players {
        assert!(player.held_back > 250, "{} times", player.held_back);
    }
    world.rests = world.tick;
    for _ in 0..400 {
        world.step(None);
    }
    world.check(&RANGE);
    // At rest there is nothing left to hold back.
    let held_back: Vec<usize> = world.players.iter().map(|p| p.held_back).collect();
    for _ in 0..100 {
        world.step(None);
    }
    let after = world.players.iter().map(|p| p.held_back);
    assert!(after.eq(held_back));
}

#[test]
fn the_nearest_objects_win_when_a_player_may_have_few() {
    let range = Range {
        max_objects: 60,
        ..RANGE
    };
    let mut world = World::new(600, 4, 400.0, range, 0.0);
    for _ in 0..50 {
        world.play();
        world.step(None);
    }
    for player in &world.players {
        assert!(player.viewer.objects() <= 60 + 8);
        assert!(player.viewer.objects() > 30);
    }
}

#[test]
fn a_player_who_starts_over_gets_everything_again() {
    let mut world = World::new(200, 2, 300.0, RANGE, 0.1);
    for _ in 0..50 {
        world.play();
        world.step(None);
    }
    // What is on its way is from before; the client drops it by tick.
    world.rests = world.tick;
    for player in &mut world.players {
        player.viewer.reset();
        player.down.clear();
        player.up.clear();
        player.knows.clear();
        player.heard.clear();
        player.mirror = Mirror::new(&layout());
    }
    for _ in 0..60 {
        world.step(None);
    }
    world.check(&RANGE);
}

/// Whatever arrives, reading it neither panics nor changes what was known, and what is read can only be of the
/// form the layout says.
#[test]
fn a_broken_datagram_does_nothing() {
    let mut world = World::new(300, 1, 200.0, RANGE, 0.0);
    let mut datagrams = Vec::new();
    for tick in 0..60 {
        world.play();
        world.step(None);
        if tick == 50 {
            let on_the_way = world.players[0].down.iter().flat_map(|d| d.datagrams.iter().cloned());
            datagrams.extend(on_the_way);
        }
    }
    assert!(datagrams.len() > 1);
    let mut rng = Rng(7);
    let mirror = &mut world.players[0].mirror;
    let (mut read, mut refused) = (0, 0);
    for round in 0..60_000 {
        let mut datagram = datagrams[rng.below(datagrams.len())].clone();
        match round % 3 {
            0 => datagram.truncate(rng.below(datagram.len())),
            1 => {
                for _ in 0..1 + rng.below(4) {
                    let at = rng.below(datagram.len());
                    datagram[at] = rng.below(256) as u8;
                }
            }
            _ => datagram.iter_mut().skip(3).for_each(|byte| *byte = rng.below(256) as u8),
        }
        let state = |seen: Seen<'_>| {
            assert_eq!((seen.state.numbers.len(), seen.state.bytes.len()), (9, 4));
            assert!(seen.state.numbers.iter().all(|n| n.is_finite()));
        };
        match mirror.read(&datagram, state, |_| {}) {
            Ok(()) => read += 1,
            Err(_) => refused += 1,
        }
    }
    assert!(read > 0 && refused > 1_000, "{read} read, {refused} refused");
}
