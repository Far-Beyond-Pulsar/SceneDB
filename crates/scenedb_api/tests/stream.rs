//! The spatial streaming grid, through its public API: a host that carries out every order, and worlds small
//! enough to work out by hand or by going through every chunk.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use rand::{rngs::StdRng, Rng, SeedableRng};
use scenedb_api::change_journal::ChangeRead;
use scenedb_api::stream::*;

type V3 = [f64; 3];

const LEVEL: FrameKey = FrameKey(1);
const SCENERY: Channel = Channel(0);
const EVERYWHERE: Box3 = Box3 {
    min: [f64::NEG_INFINITY; 3],
    max: [f64::INFINITY; 3],
};

fn at(frame: FrameKey, position: V3) -> Source {
    Source {
        frame,
        position,
        velocity: [0.0; 3],
        range_scale: 1.0,
        priority: 0,
        channels: u64::MAX,
    }
}

fn chunk_in(frame: FrameKey, size: i8, place: [i64; 3], cell_size: f64) -> Chunk {
    let side = cell_size * f64::from(size).exp2();
    Chunk {
        id: ChunkId {
            frame,
            channel: SCENERY,
            tag: Tag(0),
            size,
            place,
        },
        bounds: Box3 {
            min: place.map(|n| n as f64 * side),
            max: place.map(|n| (n + 1) as f64 * side),
        },
        solid: None,
        baseline: 0,
    }
}

/// A chunk of 10 m, of the level.
fn chunk(place: [i64; 3]) -> Chunk {
    chunk_in(LEVEL, 0, place, 10.0)
}

fn solid(mut chunk: Chunk) -> Chunk {
    chunk.solid = Some(chunk.bounds);
    chunk
}

/// Chunks of 10 m in a row along x.
fn row(places: std::ops::Range<i64>) -> Vec<Chunk> {
    places.map(|x| chunk([x, 0, 0])).collect()
}

fn id_of(order: Order) -> ChunkId {
    match order {
        Order::Prepare(id) | Order::Activate(id) | Order::Deactivate(id) | Order::Release(id) => id,
    }
}

/// Carries out the orders of a grid at once, and checks that each fits what came before.
struct Host {
    grid: StreamGrid,
    now: Duration,
    /// What the host has of each chunk.
    has: BTreeMap<ChunkId, ChunkState>,
    orders: Vec<Order>,
    fails: BTreeSet<ChunkId>,
    bytes: u64,
    /// The most memory that was used after an order.
    most: u64,
    cursor: EventCursor,
}

impl Host {
    /// Cells of 10 m, a range of 35 m, leaving at 1.2 times that.
    fn new() -> Self {
        let mut grid = StreamGrid::new();
        let config = ChannelConfig {
            cell_size: 10.0,
            range: 35.0,
            leave_at: 1.2,
            ..Default::default()
        };
        grid.set_channel(SCENERY, config);
        let cursor = grid.open_events();
        Host {
            grid,
            now: Duration::ZERO,
            has: BTreeMap::new(),
            orders: Vec::new(),
            fails: BTreeSet::new(),
            bytes: 1,
            most: 0,
            cursor,
        }
    }

    fn with(chunks: &[Chunk]) -> Self {
        let mut host = Self::new();
        host.grid.add_chunks(chunks);
        host
    }

    fn carry_out(&mut self, order: Order) -> Outcome {
        let id = id_of(order);
        let has = self.has.entry(id).or_default();
        let (from, to) = match order {
            Order::Prepare(_) => (ChunkState::Out, ChunkState::Ready),
            Order::Activate(_) => (ChunkState::Ready, ChunkState::Active),
            Order::Deactivate(_) => (ChunkState::Active, ChunkState::Ready),
            Order::Release(_) => (ChunkState::Ready, ChunkState::Out),
        };
        assert_eq!(*has, from, "{order:?}");
        self.orders.push(order);
        if self.fails.contains(&id) && to > from {
            return Outcome::Failed;
        }
        *has = to;
        Outcome::Done { bytes: self.bytes }
    }

    /// One step with at most `orders` orders.
    fn step(&mut self, orders: usize) {
        self.now += Duration::from_millis(100);
        for _ in 0..orders {
            let Some(order) = self.grid.next(self.now) else {
                return;
            };
            let outcome = self.carry_out(order);
            self.grid.report(order, outcome, Duration::from_micros(100));
            self.most = self.most.max(self.grid.memory(SCENERY));
        }
    }

    /// Steps until there is nothing left to do.
    fn settle(&mut self) {
        for _ in 0..2_000 {
            if !self.grid.has_work() {
                assert_eq!(
                    self.grid.next(self.now),
                    None,
                    "a grid without work has nothing to give"
                );
                return;
            }
            self.step(usize::MAX);
        }
        panic!("the grid does not come to rest");
    }

    fn look_from(&mut self, position: V3) {
        self.grid
            .set_source(SourceKey(0), Some(at(LEVEL, position)));
    }

    fn active(&self) -> BTreeSet<ChunkId> {
        let active = self
            .has
            .iter()
            .filter(|(_, state)| **state == ChunkState::Active);
        let active: BTreeSet<ChunkId> = active.map(|(id, _)| *id).collect();
        let mut said = BTreeSet::new();
        self.grid.visit_loaded(&mut |id, state| {
            if state == ChunkState::Active {
                said.insert(id);
            }
        });
        assert_eq!(
            active, said,
            "the host has something else than the grid says"
        );
        active
    }

    /// The places along x of what is active.
    fn places(&self) -> Vec<i64> {
        self.active().iter().map(|id| id.place[0]).collect()
    }

    fn events(&mut self) -> Vec<ChunkEvent> {
        let mut events = Vec::new();
        assert_eq!(
            self.grid.read_events(&mut self.cursor, &mut events),
            ChangeRead::Complete
        );
        events
    }

    fn kinds(&mut self, id: ChunkId) -> Vec<ChunkEventKind> {
        self.events()
            .iter()
            .filter(|event| event.chunk == id)
            .map(|event| event.kind)
            .collect()
    }
}

// --- What should be loaded, worked out without the grid -------------------------------------------------------

/// Rows of the rotation a quaternion stands for.
fn matrix([x, y, z, w]: [f64; 4]) -> [V3; 3] {
    let n = (x * x + y * y + z * z + w * w).sqrt();
    let [x, y, z, w] = [x / n, y / n, z / n, w / n];
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn times(m: [V3; 3], v: V3) -> V3 {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

fn times_turned(m: [V3; 3], v: V3) -> V3 {
    [0, 1, 2].map(|i| m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2])
}

fn plus(a: V3, b: V3, by: f64) -> V3 {
    [0, 1, 2].map(|i| a[i] + b[i] * by)
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Clone, Copy)]
struct FrameOf {
    key: FrameKey,
    parent: Option<usize>,
    pose: Pose,
}

fn to_root(frames: &[FrameOf], mut frame: usize, (mut at, mut velocity): (V3, V3)) -> (V3, V3) {
    while let Some(parent) = frames[frame].parent {
        let pose = &frames[frame].pose;
        let turn = matrix(pose.rotation);
        let arm = times(turn, at);
        velocity = plus(
            plus(pose.velocity, cross(pose.spin, arm), 1.0),
            times(turn, velocity),
            1.0,
        );
        at = plus(pose.position, arm, 1.0);
        frame = parent;
    }
    (at, velocity)
}

fn from_root(frames: &[FrameOf], frame: usize, moving: (V3, V3)) -> (V3, V3) {
    let Some(parent) = frames[frame].parent else {
        return moving;
    };
    let (at, velocity) = from_root(frames, parent, moving);
    let pose = &frames[frame].pose;
    let turn = matrix(pose.rotation);
    let arm = plus(at, pose.position, -1.0);
    let relative = plus(
        plus(velocity, pose.velocity, -1.0),
        cross(pose.spin, arm),
        -1.0,
    );
    (times_turned(turn, arm), times_turned(turn, relative))
}

/// The least distance of a path from a box, by narrowing down: it has one lowest stretch.
fn path_distance(at: V3, velocity: V3, seconds: f64, b: &Box3) -> f64 {
    let far = |t: f64| {
        let p = plus(at, velocity, t);
        let out = [0, 1, 2].map(|i| (b.min[i] - p[i]).max(p[i] - b.max[i]).max(0.0));
        out.iter().map(|n| n * n).sum::<f64>().sqrt()
    };
    let (mut low, mut high) = (0.0, seconds);
    for _ in 0..100 {
        let (a, b) = (low + (high - low) / 3.0, high - (high - low) / 3.0);
        if far(a) < far(b) {
            high = b;
        } else {
            low = a;
        }
    }
    far(low).min(far(0.0)).min(far(seconds))
}

#[test]
fn what_is_loaded_is_what_going_through_every_chunk_says() {
    let mut rng = StdRng::seed_from_u64(2849);
    let configs = [
        ChannelConfig {
            cell_size: 16.0,
            range: 50.0,
            leave_at: 1.15,
            min_stay: Duration::ZERO,
            memory: u64::MAX,
        },
        ChannelConfig {
            cell_size: 10.0,
            range: 70.0,
            leave_at: 1.3,
            min_stay: Duration::ZERO,
            memory: u64::MAX,
        },
    ];
    let mut checked = [0; 3];
    for world in 0..40 {
        // A tree of frames, each turned, turning and moving.
        let mut frames = vec![FrameOf {
            key: FrameKey(100),
            parent: None,
            pose: Pose::default(),
        }];
        let pose = |rng: &mut StdRng| Pose {
            position: [0; 3].map(|_| rng.gen_range(-300.0..300.0)),
            rotation: [0; 4].map(|_| rng.gen_range(-1.0..1.0)),
            velocity: [0; 3].map(|_| rng.gen_range(-10.0..10.0)),
            spin: [0; 3].map(|_| rng.gen_range(-0.02..0.02)),
        };
        for n in 1..rng.gen_range(1..6_usize) {
            let parent = Some(rng.gen_range(0..n));
            frames.push(FrameOf {
                key: FrameKey(100 + n as u64),
                parent,
                pose: pose(&mut rng),
            });
        }
        let mut host = Host::new();
        for (n, config) in configs.iter().enumerate() {
            host.grid.set_channel(Channel(n as u8), *config);
        }
        for frame in &frames {
            let parent = frame.parent.map(|parent| frames[parent].key);
            host.grid.set_frame(frame.key, parent, frame.pose).unwrap();
        }
        // Chunks whose content is somewhere about their cell.
        let mut chunks: BTreeMap<ChunkId, (usize, Box3)> = BTreeMap::new();
        for _ in 0..600 {
            let frame = rng.gen_range(0..frames.len());
            let channel = rng.gen_range(0..2_u8);
            let size = rng.gen_range(-1..4_i8);
            let side = configs[usize::from(channel)].cell_size * f64::from(size).exp2();
            let place = [0; 3].map(|_| (rng.gen_range(-300.0..300.0_f64) / side).floor() as i64);
            let centre = place.map(|n: i64| (n as f64 + rng.gen_range(0.0..1.0)) * side);
            let half = [0; 3].map(|_| rng.gen_range(0.0..0.5) * side);
            let bounds = Box3 {
                min: plus(centre, half, -1.0),
                max: plus(centre, half, 1.0),
            };
            let tag = Tag(rng.gen_range(0..2));
            let id = ChunkId {
                frame: frames[frame].key,
                channel: Channel(channel),
                tag,
                size,
                place,
            };
            host.grid.add_chunks(&[Chunk {
                id,
                bounds,
                solid: None,
                baseline: 0,
            }]);
            chunks.insert(id, (frame, bounds));
        }
        let mut sources: Vec<(usize, Source)> = Vec::new();
        for round in 0..12 {
            // Some of everything moves.
            for frame in frames.iter_mut().skip(1) {
                if rng.gen_bool(0.4) {
                    frame.pose.position = plus(
                        frame.pose.position,
                        [0; 3].map(|_| rng.gen_range(-40.0..40.0)),
                        1.0,
                    );
                    frame.pose.rotation = [0; 4].map(|_| rng.gen_range(-1.0..1.0));
                }
            }
            for frame in &frames {
                let parent = frame.parent.map(|parent| frames[parent].key);
                host.grid.set_frame(frame.key, parent, frame.pose).unwrap();
            }
            if round == 8 {
                sources.pop();
                host.grid.set_source(SourceKey(sources.len() as u64), None);
            } else if sources.len() < 3 && rng.gen_bool(0.5) {
                sources.push((0, at(frames[0].key, [0.0; 3])));
            }
            for (n, (frame, source)) in sources.iter_mut().enumerate() {
                if rng.gen_bool(0.7) {
                    *frame = rng.gen_range(0..frames.len());
                    source.frame = frames[*frame].key;
                    source.position = [0; 3].map(|_| rng.gen_range(-300.0..300.0));
                    source.velocity = [0; 3].map(|_| {
                        if round % 2 == 0 {
                            0.0
                        } else {
                            rng.gen_range(-40.0..40.0)
                        }
                    });
                    source.range_scale = rng.gen_range(0.5..1.5);
                    source.channels = rng.gen_range(1..4);
                }
                host.grid.set_source(SourceKey(n as u64), Some(*source));
            }
            // A chunk goes now and then.
            if let Some(id) = chunks.keys().nth(rng.gen_range(0..600)).copied() {
                chunks.remove(&id);
                host.grid.remove_chunks(&[id]);
            }
            let before = host.active();
            host.settle();
            let active = host.active();
            assert!(
                active.iter().all(|id| chunks.contains_key(id)),
                "a removed chunk is still there"
            );

            for (id, (frame, bounds)) in &chunks {
                let config = &configs[usize::from(id.channel.0)];
                let range = config.range * f64::from(id.size).exp2();
                let mut nearest = f64::INFINITY;
                // What the grid may be off by: moves it takes no notice of.
                let mut off = 0.0_f64;
                for (from, source) in &sources {
                    if source.channels >> id.channel.0 & 1 == 0 {
                        continue;
                    }
                    let moving = to_root(&frames, *from, (source.position, source.velocity));
                    let (position, velocity) = from_root(&frames, *frame, moving);
                    let range = range * f64::from(source.range_scale);
                    let speed = velocity.iter().map(|n| n * n).sum::<f64>().sqrt();
                    let seconds = (range / speed).min(2.0);
                    let distance = path_distance(position, velocity, seconds, bounds) / range;
                    nearest = nearest.min(distance);
                    // A sixteenth of the smallest cell there could be, for the place and for the end of its way.
                    off = off.max(2.0 * (16.0 * 0.5 / 16.0) / range + 1e-9);
                }
                let is_active = active.contains(id);
                if nearest <= 1.0 - off {
                    assert!(
                        is_active,
                        "world {world} round {round}: {id:?} at {nearest} is missing"
                    );
                    checked[0] += 1;
                } else if nearest > config.leave_at + off {
                    assert!(
                        !is_active,
                        "world {world} round {round}: {id:?} at {nearest} is still there"
                    );
                    checked[1] += 1;
                } else if nearest > 1.0 + off {
                    // At the edge things stay as they were.
                    assert!(
                        !is_active || before.contains(id),
                        "{id:?} at {nearest} came in too early"
                    );
                    checked[2] += 1;
                }
                let area = host.grid.state(*id).unwrap();
                assert_eq!(area == ChunkState::Active, is_active);
            }
            for n in 0..sources.len() {
                assert_eq!(host.grid.area(SourceKey(n as u64)), Area::Ready);
            }
        }
    }
    // The test tests something.
    assert!(checked.iter().all(|n| *n > 1_000), "{checked:?}");
}

// --- Frames ---------------------------------------------------------------------------------------------------

const GALAXY: FrameKey = FrameKey(0xA);
const STAR: FrameKey = FrameKey(0xB);
const PLANET: FrameKey = FrameKey(0xC);
const SHIP: FrameKey = FrameKey(0xD);
const EARTH: f64 = 6_371_000.0;

/// A planet as it goes round its star and turns, `seconds` in.
fn planet(seconds: f64) -> Pose {
    let (year, day) = (
        2.0 * std::f64::consts::PI / 3.156e7,
        2.0 * std::f64::consts::PI / 86_164.0,
    );
    let (orbit, spin): (f64, f64) = (year * seconds, day * seconds);
    let radius = 1.496e11;
    // Turns about an axis that leans.
    let axis = [0.0, 0.917_5, 0.397_741_718_702_857_4];
    let half = (spin * 0.5).sin();
    Pose {
        position: [radius * orbit.cos(), 0.0, radius * orbit.sin()],
        rotation: [
            axis[0] * half,
            axis[1] * half,
            axis[2] * half,
            (spin * 0.5).cos(),
        ],
        velocity: [
            -radius * year * orbit.sin(),
            0.0,
            radius * year * orbit.cos(),
        ],
        spin: axis.map(|n| n * day),
    }
}

fn galaxy() -> Host {
    let mut host = Host::new();
    let still = |position: V3| Pose {
        position,
        ..Pose::default()
    };
    host.grid.set_frame(GALAXY, None, still([0.0; 3])).unwrap();
    // Out here neighbouring 64-bit numbers are 32 km apart.
    host.grid
        .set_frame(STAR, Some(GALAXY), still([2.5e20, 1.0e18, -1.3e20]))
        .unwrap();
    host.grid
        .set_frame(PLANET, Some(STAR), planet(0.0))
        .unwrap();
    host
}

/// A chunk on the surface.
fn ground() -> Chunk {
    let place = [0.6, 0.64, 0.48].map(|n: f64| (n * EARTH / 10.0).floor() as i64);
    chunk_in(PLANET, 0, place, 10.0)
}

#[test]
fn a_turning_planet_far_out_in_a_galaxy_is_exact_to_two_millimetres() {
    let ground = ground();
    // Straight up from a corner of the chunk, so far that the chunk is just in range or just out of it.
    let above = |metres: f64| {
        [
            ground.bounds.max[0] + metres,
            ground.bounds.max[1],
            ground.bounds.max[2],
        ]
    };
    for hour in 0..200 {
        let pose = planet(f64::from(hour) * 3_600.0 * 7.3);
        // It stands still over the ground, and is given in the frame of the star or in that of a ship.
        let arm = |metres: f64| times(matrix(pose.rotation), above(metres));
        let place = |metres: f64| plus(pose.position, arm(metres), 1.0);
        let velocity = plus(pose.velocity, cross(pose.spin, arm(35.0)), 1.0);
        for in_ship in [false, true] {
            for (metres, wanted) in [(35.0 - 0.002, true), (35.0 + 0.002, false)] {
                let mut host = galaxy();
                host.grid.set_frame(PLANET, Some(STAR), pose).unwrap();
                host.grid.add_chunks(&[ground]);
                let source = if in_ship {
                    // The ship flies along near by and is turned some way.
                    let ship = Pose {
                        position: plus(place(metres), [3.0, -4.0, 5.0], 1.0),
                        velocity,
                        ..pose
                    };
                    host.grid
                        .set_frame(
                            SHIP,
                            Some(STAR),
                            Pose {
                                spin: [0.0; 3],
                                ..ship
                            },
                        )
                        .unwrap();
                    let inside = plus(place(metres), ship.position, -1.0);
                    at(SHIP, times_turned(matrix(pose.rotation), inside))
                } else {
                    Source {
                        velocity,
                        ..at(STAR, place(metres))
                    }
                };
                // As if at rest, so that its way does not count.
                host.grid.set_source(SourceKey(1), Some(source));
                host.settle();
                let there = host.grid.state(ground.id) == Some(ChunkState::Active);
                assert_eq!(
                    there, wanted,
                    "hour {hour}, {metres} m, in a ship: {in_ship}"
                );
            }
        }
    }
}

#[test]
fn who_stands_on_a_moving_planet_is_settled() {
    let mut host = galaxy();
    let ground = ground();
    // The planet flies past nothing of what is around the star.
    host.grid
        .add_chunks(&[ground, chunk_in(STAR, 0, [0; 3], 10.0)]);
    // Others that are far away, and some content between them.
    for n in 0..500_u64 {
        let far = Pose {
            position: [1e11 + n as f64 * 1e9, 5e10, 0.0],
            ..Pose::default()
        };
        host.grid
            .set_frame(FrameKey(1_000 + n), Some(STAR), far)
            .unwrap();
        host.grid
            .add_chunks(&[chunk_in(FrameKey(1_000 + n), 0, [0; 3], 10.0)]);
    }
    let mut source = at(PLANET, ground.bounds.max);
    host.grid.set_source(SourceKey(1), Some(source));
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([ground.id]));
    let orders = host.orders.len();
    for tick in 1..2_000 {
        host.now += Duration::from_millis(16);
        host.grid
            .set_frame(PLANET, Some(STAR), planet(f64::from(tick) * 0.016))
            .unwrap();
        source.position[1] += 0.0001;
        host.grid.set_source(SourceKey(1), Some(source));
        assert!(!host.grid.has_work(), "tick {tick}");
    }
    assert_eq!(host.orders.len(), orders);
}

#[test]
fn a_planet_that_comes_by_is_loaded_and_left() {
    let mut host = galaxy();
    let ground = ground();
    host.grid.add_chunks(&[ground]);
    // It waits in the planet's way.
    let there = planet(1_000.0);
    let spot = plus(
        there.position,
        times(matrix(there.rotation), ground.bounds.max),
        1.0,
    );
    host.grid.set_source(SourceKey(1), Some(at(STAR, spot)));
    host.settle();
    assert!(host.active().is_empty());
    let mut active = Vec::new();
    for tick in 0..400 {
        let seconds = 1_000.0 + f64::from(tick - 200) * 0.01;
        host.grid
            .set_frame(PLANET, Some(STAR), planet(seconds))
            .unwrap();
        host.step(usize::MAX);
        if host.grid.state(ground.id) == Some(ChunkState::Active) {
            active.push(seconds);
        }
    }
    // At 30 km/s it looks one range ahead, about a hundredth of a second.
    assert!(
        active
            .iter()
            .any(|seconds| (seconds - 1_000.0).abs() < 0.011),
        "{active:?}"
    );
    host.settle();
    assert!(host.active().is_empty());
}

#[test]
fn frames_that_cannot_be_are_refused() {
    let mut host = galaxy();
    let grid = &mut host.grid;
    let rest = Pose::default();
    assert_eq!(
        grid.set_frame(STAR, Some(PLANET), rest),
        Err(FrameError::Cycle)
    );
    assert_eq!(
        grid.set_frame(STAR, Some(STAR), rest),
        Err(FrameError::Cycle)
    );
    let nobody = FrameKey(77);
    assert_eq!(
        grid.set_frame(SHIP, Some(nobody), rest),
        Err(FrameError::UnknownParent(nobody))
    );
    let no_place = Pose {
        position: [f64::NAN, 0.0, 0.0],
        ..rest
    };
    assert_eq!(
        grid.set_frame(SHIP, Some(STAR), no_place),
        Err(FrameError::NotFinite)
    );
    let no_turn = Pose {
        rotation: [0.0; 4],
        ..rest
    };
    assert_eq!(
        grid.set_frame(SHIP, Some(STAR), no_turn),
        Err(FrameError::NotFinite)
    );
}

#[test]
fn a_frame_changes_its_parent_and_goes() {
    let mut host = galaxy();
    let ground = ground();
    let deck = chunk_in(SHIP, 0, [0; 3], 10.0);
    host.grid.add_chunks(&[ground]);
    host.grid
        .set_frame(
            SHIP,
            Some(PLANET),
            Pose {
                position: ground.bounds.max,
                ..Pose::default()
            },
        )
        .unwrap();
    host.grid.add_chunks(&[deck]);
    host.grid.set_source(SourceKey(1), Some(at(SHIP, [5.0; 3])));
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([ground.id, deck.id]));
    // The ship leaves: its deck stays with it, the ground does not.
    host.grid
        .set_frame(
            SHIP,
            Some(STAR),
            Pose {
                position: [9e9, 0.0, 0.0],
                ..Pose::default()
            },
        )
        .unwrap();
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([deck.id]));
    // A frame goes with everything below it, and its chunks by orders.
    host.grid.remove_frame(STAR);
    assert_eq!(host.grid.state(deck.id), Some(ChunkState::Active));
    host.settle();
    assert!(host.active().is_empty());
    assert_eq!(
        (host.grid.state(deck.id), host.grid.state(ground.id)),
        (None, None)
    );
    assert_eq!(host.grid.area(SourceKey(1)), Area::Unknown);
    // It can come back.
    host.grid.set_frame(SHIP, None, Pose::default()).unwrap();
    host.grid.add_chunks(&[deck]);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([deck.id]));
}

// --- Whose turn it is -----------------------------------------------------------------------------------------

#[test]
fn a_fast_source_does_not_starve_a_slow_one() {
    let near = 1_000_000;
    let mut chunks = row(0..20_000);
    chunks.extend((near..near + 7).map(|x| chunk([x, 0, 0])));
    let mut host = Host::with(&chunks);
    let fast = |x: f64| Source {
        velocity: [2_000.0, 0.0, 0.0],
        ..at(LEVEL, [x, 0.0, 0.0])
    };
    host.grid.set_source(SourceKey(1), Some(fast(0.0)));
    host.settle();
    host.grid.set_source(
        SourceKey(2),
        Some(at(LEVEL, [near as f64 * 10.0 + 35.0, 5.0, 5.0])),
    );
    // The fast one wants twenty new chunks a step, and there is time for six orders.
    let mut steps = 0;
    while host.grid.area(SourceKey(2)) != Area::Ready {
        steps += 1;
        assert!(steps < 15, "the slow source waits for ever");
        host.grid
            .set_source(SourceKey(1), Some(fast(f64::from(steps) * 200.0)));
        host.step(6);
    }
    let fast_ones = host
        .orders
        .iter()
        .filter(|order| id_of(**order).place[0] < near)
        .count();
    assert!(fast_ones > 14, "the fast source got nothing: {fast_ones}");
}

#[test]
fn a_higher_priority_gets_more_but_not_all() {
    let far = 100_000;
    let mut chunks = row(0..60);
    chunks.extend((far..far + 60).map(|x| chunk([x, 0, 0])));
    let mut host = Host::with(&chunks);
    let wide = |x: i64, priority: i8| Source {
        range_scale: 20.0,
        priority,
        ..at(LEVEL, [x as f64 * 10.0, 5.0, 5.0])
    };
    host.grid.set_source(SourceKey(1), Some(wide(0, 2)));
    host.grid.set_source(SourceKey(2), Some(wide(far, 0)));
    host.step(80);
    let of_second = host.active().iter().filter(|id| id.place[0] >= far).count();
    let of_first = host.active().len() - of_second;
    assert!(
        of_first > 2 * of_second && of_second > 0,
        "{of_first} {of_second}"
    );
}

#[test]
fn the_nearest_come_first_and_more_is_given_again() {
    let mut host = Host::with(&row(-10..10));
    host.look_from([5.0, 5.0, 5.0]);
    let mut activated = Vec::new();
    host.now += Duration::from_millis(1);
    let mut slices = 0;
    while let Some(order) = host.grid.next(host.now) {
        if matches!(order, Order::Activate(_)) && slices < 3 {
            // The same order comes back until it is done.
            slices += 1;
            host.grid
                .report(order, Outcome::More, Duration::from_micros(10));
            assert_eq!(host.grid.next(host.now), Some(order));
            assert_eq!(host.grid.state(id_of(order)), Some(ChunkState::Ready));
        }
        if let Order::Activate(id) = order {
            activated.push(id.place[0].abs());
        }
        let outcome = host.carry_out(order);
        host.grid.report(order, outcome, Duration::ZERO);
        // Reports on what was not asked for change nothing.
        host.grid
            .report(order, Outcome::Done { bytes: 1_000 }, Duration::ZERO);
    }
    assert_eq!(activated, [0, 1, 1, 2, 2, 3, 3, 4, 4]);
    assert_eq!(host.grid.memory(SCENERY), 9);
}

#[test]
fn chunks_are_looked_for_ahead_of_the_way() {
    let mut host = Host::with(&row(-10..100));
    let moving = |speed: f64| Source {
        velocity: [speed, 0.0, 0.0],
        ..at(LEVEL, [5.0, 5.0, 5.0])
    };
    host.grid.set_source(SourceKey(0), Some(moving(10.0)));
    host.settle();
    // 20 m ahead.
    assert_eq!(host.places(), (-4..=6).collect::<Vec<_>>());
    host.grid.set_source(SourceKey(0), Some(moving(1_000.0)));
    host.settle();
    // One range ahead at most.
    assert_eq!(host.places(), (-4..=7).collect::<Vec<_>>());
}

// --- Leaving --------------------------------------------------------------------------------------------------

#[test]
fn at_the_edge_nothing_comes_and_goes() {
    let mut host = Host::with(&[chunk([0, 0, 0])]);
    let edge = 10.0 + 35.0;
    host.look_from([edge - 1.0, 5.0, 5.0]);
    host.settle();
    for n in 0..200 {
        // Up to 1.17 times the range.
        host.look_from([edge + if n % 2 == 0 { 6.0 } else { -1.0 }, 5.0, 5.0]);
        host.step(usize::MAX);
    }
    host.settle();
    assert_eq!(
        host.kinds(chunk([0, 0, 0]).id),
        [ChunkEventKind::Ready, ChunkEventKind::Active]
    );
}

#[test]
fn a_chunk_stays_a_while_and_says_so_before_it_leaves() {
    let id = chunk([0, 0, 0]).id;
    let mut host = Host::with(&[chunk([0, 0, 0])]);
    host.look_from([5.0; 3]);
    host.step(usize::MAX);
    let since = host.now;
    assert_eq!(host.grid.state(id), Some(ChunkState::Active));
    host.events();
    // Away and back in time: nothing happens.
    host.look_from([500.0; 3]);
    host.step(usize::MAX);
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.kinds(id), []);

    host.look_from([500.0; 3]);
    let mut left = None;
    while left.is_none() {
        host.step(usize::MAX);
        if host.kinds(id) == [ChunkEventKind::Leaving] {
            left = Some(host.now);
        }
        assert_eq!(
            host.grid.state(id),
            Some(ChunkState::Active),
            "it is there while it is said to leave"
        );
    }
    assert!(left.unwrap() - since >= Duration::from_secs(2));
    // Still the same step.
    assert_eq!(host.grid.next(host.now), None);
    host.step(usize::MAX);
    assert_eq!(host.kinds(id), [ChunkEventKind::Ready, ChunkEventKind::Out]);
    host.settle();
    assert_eq!(host.grid.state(id), Some(ChunkState::Out));
}

#[test]
fn a_chunk_that_was_leaving_can_stay() {
    let id = chunk([0, 0, 0]).id;
    let mut host = Host::with(&[chunk([0, 0, 0])]);
    host.look_from([5.0; 3]);
    host.settle();
    host.now += Duration::from_secs(5);
    host.events();
    host.look_from([500.0; 3]);
    host.step(usize::MAX);
    assert_eq!(host.kinds(id), [ChunkEventKind::Leaving]);
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.kinds(id), [ChunkEventKind::Active]);
    assert_eq!(host.places(), [0]);
}

#[test]
fn removed_chunks_leave_by_orders() {
    let mut host = Host::with(&row(0..3));
    host.look_from([15.0, 5.0, 5.0]);
    host.settle();
    let ids: Vec<ChunkId> = row(0..3).iter().map(|chunk| chunk.id).collect();
    host.grid.remove_chunks(&ids[..2]);
    host.grid.add_chunks(&row(1..2));
    host.settle();
    assert_eq!(host.places(), [1, 2]);
    assert_eq!(host.grid.state(ids[0]), None);
    // One that is not in the world goes at once, or once its preparation is reported.
    host.look_from([1e4; 3]);
    host.settle();
    host.grid.remove_chunks(&ids[1..2]);
    assert_eq!(host.grid.state(ids[1]), None);
    host.look_from([15.0, 5.0, 5.0]);
    host.now += Duration::from_secs(1);
    let order = host.grid.next(host.now).unwrap();
    assert_eq!(order, Order::Prepare(ids[2]));
    host.grid.remove_chunks(&ids[2..]);
    let outcome = host.carry_out(order);
    host.grid.report(order, outcome, Duration::ZERO);
    host.settle();
    assert_eq!(host.grid.state(ids[2]), None);
    assert_eq!(host.grid.memory(SCENERY), 0);
}

// --- Memory ---------------------------------------------------------------------------------------------------

fn field(half: i64) -> Vec<Chunk> {
    (-half..half)
        .flat_map(|x| (-half..half).map(move |z| chunk([x, 0, z])))
        .collect()
}

fn limited(memory: u64) -> ChannelConfig {
    let usual = ChannelConfig {
        cell_size: 10.0,
        range: 100.0,
        leave_at: 1.2,
        ..Default::default()
    };
    ChannelConfig { memory, ..usual }
}

#[test]
fn a_channel_stays_within_its_memory_and_comes_to_rest() {
    let mut host = Host::with(&field(30));
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(1_000));
    host.look_from([5.0; 3]);
    host.settle();
    let active = host.active();
    assert!((60..=100).contains(&active.len()), "{}", active.len());
    // Those that are there are the nearest ones.
    let far = |id: &ChunkId| id.place[0].pow(2) + id.place[2].pow(2);
    let furthest = active.iter().map(far).max().unwrap();
    let missing = field(30)
        .iter()
        .map(|chunk| chunk.id)
        .filter(|id| !active.contains(id))
        .map(|id| far(&id))
        .min();
    assert!(f64::from(missing.unwrap() as i32).sqrt() > f64::from(furthest as i32).sqrt() / 1.35);
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
    let orders = host.orders.len();
    for _ in 0..100 {
        host.step(usize::MAX);
    }
    assert_eq!(host.orders.len(), orders, "a grid at rest changes nothing");
    // In flight too.
    for n in 0..400 {
        host.look_from([f64::from(n % 200) * 2.0 - 200.0, 5.0, 5.0]);
        host.step(50);
    }
    host.settle();
    assert!(host.most <= 1_000, "{}", host.most);
    assert!(host.active().len() >= 60, "{}", host.active().len());

    // With more memory the whole range comes back.
    host.grid.set_channel(SCENERY, limited(u64::MAX));
    host.settle();
    let mut free = Host::with(&field(30));
    free.grid.set_channel(SCENERY, limited(u64::MAX));
    free.look_from([f64::from(199) * 2.0 - 200.0, 5.0, 5.0]);
    free.settle();
    assert!(free.active().is_subset(&host.active()));
    // And with less, what is there leaves.
    host.grid.set_channel(SCENERY, limited(300));
    host.settle();
    assert!(host.grid.memory(SCENERY) <= 300);
}

#[test]
fn a_range_that_memory_cut_grows_back() {
    let mut host = Host::with(&field(30));
    // Heavy chunks on the left, light ones on the right.
    host.grid.set_channel(SCENERY, limited(1_000));
    let run = |host: &mut Host, x: f64| {
        host.look_from([x, 5.0, 5.0]);
        for _ in 0..300 {
            host.now += Duration::from_millis(100);
            while let Some(order) = host.grid.next(host.now) {
                host.bytes = if id_of(order).place[0] < 0 { 50 } else { 1 };
                let outcome = host.carry_out(order);
                host.grid.report(order, outcome, Duration::ZERO);
            }
        }
        host.active().len()
    };
    let heavy = run(&mut host, -150.0);
    let light = run(&mut host, 150.0);
    assert!(heavy <= 20 && light > 250, "{heavy} {light}");
}

#[test]
fn solid_chunks_never_leave_for_memory() {
    let chunks: Vec<Chunk> = field(12)
        .into_iter()
        .map(|chunk| {
            if chunk.id.place[0] < 0 {
                solid(chunk)
            } else {
                chunk
            }
        })
        .collect();
    let mut host = Host::with(&chunks);
    host.look_from([0.0, 5.0, 0.0]);
    host.grid.set_channel(SCENERY, limited(u64::MAX));
    host.settle();
    let solid_ones = |host: &Host| host.active().iter().filter(|id| id.place[0] < 0).count();
    let all = solid_ones(&host);
    assert!(all > 100);
    host.grid.set_channel(SCENERY, limited(20));
    host.settle();
    assert_eq!(solid_ones(&host), all);
    assert_eq!(host.active().len(), all, "what is loose left");
}

#[test]
fn what_is_solid_makes_room_once_it_was_left() {
    let mut chunks: Vec<Chunk> = row(0..20).into_iter().map(solid).collect();
    chunks.extend(row(1_000..1_020));
    let mut host = Host::with(&chunks);
    host.bytes = 10;
    let config = ChannelConfig {
        range: 35.0,
        ..limited(90)
    };
    host.grid.set_channel(SCENERY, config);
    host.look_from([55.0, 5.0, 5.0]);
    host.settle();
    assert_eq!(host.places(), (1..=9).collect::<Vec<_>>());
    // It fits only when all of that is gone, which takes a while.
    host.look_from([10_055.0, 5.0, 5.0]);
    host.settle();
    assert_eq!(host.places(), (1_001..=1_009).collect::<Vec<_>>());
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
    assert!(host.most <= 90, "{}", host.most);
}

#[test]
fn a_chunk_does_not_wait_for_the_room_of_one_that_stays() {
    let ground = solid(chunk([0; 3]));
    let mut host = Host::with(&[ground, chunk([1_000, 0, 0]), chunk([1_001, 0, 0])]);
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(20));
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.places(), [0]);
    host.look_from([10_005.0, 5.0, 5.0]);
    host.step(usize::MAX);
    assert_eq!(host.places(), [0, 1_000]);
    assert_eq!(
        host.grid.area(SourceKey(0)),
        Area::Loading { left: 1 },
        "it waits until the ground has left"
    );
    // The ground is needed after all, and nothing else moves.
    host.grid.set_bodies(&[lying()]);
    host.settle();
    assert_eq!(host.places(), [0, 1_000]);
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
}

#[test]
fn an_area_whose_chunk_never_fits_is_not_loading() {
    let ground = solid(chunk([0; 3]));
    let mut host = Host::with(&[ground]);
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(10));
    host.look_from([5.0; 3]);
    host.settle();
    // The ground takes all there is, and the source is inside this one.
    let mut house = chunk([0; 3]);
    house.id.tag = Tag(1);
    host.grid.add_chunks(&[house]);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([ground.id]));
    assert_eq!(host.grid.area(SourceKey(0)), Area::Failed { chunks: 1 });
    host.grid.set_channel(SCENERY, limited(20));
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([ground.id, house.id]));
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
}

#[test]
fn what_nobody_waits_for_any_more_does_not_cut_the_range() {
    for is_solid in [true, false] {
        let mut old = chunk([0; 3]);
        old.solid = is_solid.then_some(old.bounds);
        let mut host = Host::with(&[old, chunk([500, 0, 0]), chunk([1_000, 0, 0])]);
        host.bytes = 10;
        host.grid.set_channel(SCENERY, limited(10));
        // One was read before, so the grid knows what a chunk takes.
        host.look_from([5_005.0, 5.0, 5.0]);
        host.settle();
        host.look_from([1e5; 3]);
        host.settle();
        assert_eq!(host.places(), []);

        host.look_from([5.0; 3]);
        host.now += Duration::from_millis(100);
        let read = host.grid.next(host.now).unwrap();
        assert_eq!(read, Order::Prepare(old.id));
        // The source goes elsewhere while it is read, near the next one and not inside it.
        host.look_from([9_990.0, 5.0, 5.0]);
        assert_eq!(host.grid.next(host.now), None, "all room is kept");
        let outcome = host.carry_out(read);
        host.grid.report(read, outcome, Duration::ZERO);
        host.settle();
        assert_eq!(host.places(), [1_000], "solid: {is_solid}");
    }
}

#[test]
fn a_chunk_that_does_not_fit_keeps_no_other_source_waiting() {
    // Two rows, each with a chunk its source is inside and the next one: the first source's is further.
    let far = |x| chunk([1_000 + x, 0, 0]);
    let mut host = Host::with(&[chunk([0; 3]), chunk([6, 0, 0]), far(0), far(5)]);
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(20));
    host.look_from([5.0; 3]);
    let other = at(LEVEL, [10_005.0, 5.0, 5.0]);
    host.grid.set_source(SourceKey(1), Some(other));
    host.settle();
    assert_eq!(host.places(), [0, 1_000]);
    for key in [SourceKey(0), SourceKey(1)] {
        assert_eq!(host.grid.area(key), Area::Ready, "{key:?}");
    }
}

// --- Tags, checks and fixed chunks ----------------------------------------------------------------------------

#[test]
fn a_tag_limits_its_chunks() {
    let night = |place| {
        let mut chunk = chunk(place);
        chunk.id.tag = Tag(7);
        chunk
    };
    let (day, night) = (chunk([0; 3]), night([0; 3]));
    let mut host = Host::with(&[day, night]);
    host.look_from([5.0; 3]);
    host.grid.set_tag(Tag(7), ChunkState::Out, Keep::Changes);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([day.id]));
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
    host.grid.set_tag(Tag(7), ChunkState::Ready, Keep::Changes);
    host.settle();
    assert_eq!(host.grid.state(night.id), Some(ChunkState::Ready));
    host.grid.set_tag(Tag(7), ChunkState::Active, Keep::Changes);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([day.id, night.id]));

    // Lowering it takes effect at once, but is said a step before.
    host.events();
    let record = |version| ChunkRecord {
        baseline: 1,
        version,
        bytes: Arc::from(&b"ore"[..]),
    };
    host.grid.put_record(night.id, record(1)).unwrap();
    host.grid.put_record(day.id, record(1)).unwrap();
    host.grid.set_tag(Tag(7), ChunkState::Ready, Keep::Changes);
    host.step(usize::MAX);
    assert_eq!(host.kinds(night.id), [ChunkEventKind::Leaving]);
    host.step(usize::MAX);
    assert_eq!(host.grid.state(night.id), Some(ChunkState::Ready));
    assert_eq!(host.grid.record(night.id), Some(&record(1)));
    host.grid.set_tag(Tag(7), ChunkState::Out, Keep::Nothing);
    assert_eq!(host.grid.record(night.id), None);
    host.grid.put_record(night.id, record(2)).unwrap();
    assert_eq!(host.grid.record(night.id), None);
    assert_eq!(host.grid.record(day.id), Some(&record(1)));
    host.settle();
    assert_eq!(host.grid.state(night.id), Some(ChunkState::Out));
    assert_eq!(host.active(), BTreeSet::from([day.id]));
}

#[test]
fn a_fixed_chunk_is_wanted_without_a_source() {
    let fixed = |place| Chunk {
        id: ChunkId {
            size: ChunkId::FIXED,
            place,
            ..chunk([0; 3]).id
        },
        ..chunk([0; 3])
    };
    let mut host = Host::with(&[fixed([0, 0, 0]), fixed([1, 0, 0]), chunk([0; 3])]);
    host.settle();
    assert_eq!(
        host.active(),
        BTreeSet::from([fixed([0; 3]).id, fixed([1, 0, 0]).id])
    );
    host.grid.remove_chunks(&[fixed([1, 0, 0]).id]);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([fixed([0; 3]).id]));
    let mut found = Vec::new();
    host.grid
        .visit(LEVEL, SCENERY, EVERYWHERE, &mut |id, state| {
            found.push((id, state))
        });
    found.sort();
    assert_eq!(
        found,
        [
            (fixed([0; 3]).id, ChunkState::Active),
            (chunk([0; 3]).id, ChunkState::Out)
        ]
    );
}

#[test]
fn a_ready_check_holds_a_chunk_back_and_no_other() {
    let open = Arc::new(AtomicBool::new(false));
    let mut host = Host::with(&row(0..40));
    let of_check = open.clone();
    host.grid.set_ready_check(
        SCENERY,
        Box::new(move |id| id.place[0] > 15 || of_check.load(Ordering::Relaxed)),
    );
    host.grid.set_source(
        SourceKey(0),
        Some(Source {
            range_scale: 100.0,
            ..at(LEVEL, [0.0; 3])
        }),
    );
    for _ in 0..5 {
        host.step(usize::MAX);
    }
    // More wait than are prepared ahead, and the others came all the same.
    assert_eq!(host.places(), (16..40).collect::<Vec<_>>());
    assert!(host.grid.has_work());
    assert_eq!(host.grid.area(SourceKey(0)), Area::Loading { left: 16 });
    open.store(true, Ordering::Relaxed);
    host.settle();
    assert_eq!(host.active().len(), 40);
}

// --- Bodies ---------------------------------------------------------------------------------------------------

#[test]
fn the_ground_of_bodies_comes_first_and_stays() {
    let mut chunks = row(0..200);
    chunks.push(solid(chunk([1_000, 0, 0])));
    chunks.push(solid(chunk([1_005, 0, 0])));
    let mut host = Host::with(&chunks);
    host.look_from([500.0, 5.0, 5.0]);
    let body = |x: f64, speed: f64| Body {
        frame: LEVEL,
        position: [x, 15.0, 5.0],
        velocity: [speed, 0.0, 0.0],
        radius: 1.0,
    };
    assert!(!host.grid.needs_ground());
    host.grid
        .set_bodies(&[body(10_005.0, 0.0), body(f64::NAN, 0.0)]);
    assert!(
        host.grid.needs_ground(),
        "known before any order is asked for"
    );
    host.step(1);
    assert!(
        host.grid.needs_ground(),
        "it is decoded and not in the world"
    );
    host.step(1);
    assert!(!host.grid.needs_ground());
    assert_eq!(host.places(), [1_000], "before anything a source wants");
    host.settle();
    assert_eq!(
        host.places()
            .iter()
            .filter(|x| **x >= 1_000)
            .collect::<Vec<_>>(),
        [&1_000]
    );
    // It comes near the next one in a second and a half.
    let mut missing = Vec::new();
    let walker = Body {
        position: [10_020.0, 5.0, 5.0],
        ..body(0.0, 20.0)
    };
    host.grid.missing_ground(&walker, 1.0, &mut missing);
    assert_eq!(missing, []);
    host.grid.missing_ground(&walker, 1.6, &mut missing);
    assert_eq!(missing, [chunk([1_005, 0, 0]).id]);
    host.grid.set_bodies(&[walker]);
    host.settle();
    missing.clear();
    host.grid.missing_ground(&walker, 1.6, &mut missing);
    assert_eq!(missing, []);
    host.grid.set_bodies(&[]);
    host.settle();
    assert!(host.places().iter().all(|x| *x < 1_000));
}

/// Something of 1 m that lies on the chunk at 0.
fn lying() -> Body {
    Body {
        frame: LEVEL,
        position: [5.0, 15.0, 5.0],
        velocity: [0.0; 3],
        radius: 1.0,
    }
}

#[test]
fn what_was_read_for_a_body_that_left_comes_in_for_a_source() {
    let ground = solid(chunk([0; 3]));
    let mut host = Host::with(&[ground]);
    host.grid.set_bodies(&[lying()]);
    host.now += Duration::from_secs(1);
    let read = host.grid.next(host.now).unwrap();
    assert_eq!(read, Order::Prepare(ground.id));
    host.grid.set_bodies(&[]);
    assert_eq!(host.grid.next(host.now), None);
    // The source comes while it is still being read.
    host.look_from([5.0; 3]);
    assert_eq!(host.grid.next(host.now), None);
    let outcome = host.carry_out(read);
    host.grid.report(read, outcome, Duration::ZERO);
    host.settle();
    assert_eq!(host.places(), [0]);
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
}

#[test]
fn the_ground_of_a_body_that_left_is_not_needed_at_once() {
    let ground = solid(chunk([0; 3]));
    for is_read_before in [true, false] {
        let mut host = Host::with(&[ground]);
        host.grid.set_bodies(&[lying()]);
        host.look_from([5.0; 3]);
        host.now += Duration::from_secs(1);
        let read = host.grid.next(host.now).unwrap();
        assert_eq!(read, Order::Prepare(ground.id));
        // The source has nothing else to ask for.
        assert_eq!(host.grid.next(host.now), None);
        let outcome = host.carry_out(read);
        if is_read_before {
            host.grid.report(read, outcome, Duration::ZERO);
        }
        assert!(host.grid.needs_ground());
        host.grid.set_bodies(&[]);
        assert!(!host.grid.needs_ground(), "only the source wants it");
        if !is_read_before {
            host.grid.report(read, outcome, Duration::ZERO);
        }
        host.settle();
        assert_eq!(host.places(), [0], "read before: {is_read_before}");
    }
}

#[test]
fn a_body_that_moves_about_asks_for_its_ground_once() {
    let asked = Arc::new(AtomicUsize::new(0));
    let mut host = Host::with(&[solid(chunk([0; 3]))]);
    let of_check = asked.clone();
    host.grid.set_ready_check(
        SCENERY,
        Box::new(move |_| {
            of_check.fetch_add(1, Ordering::Relaxed);
            false
        }),
    );
    for n in 0..20 {
        // Far enough each time that its ground is looked for again.
        let mut body = lying();
        body.position[0] = if n % 2 == 0 { 1.0 } else { 9.0 };
        host.grid.set_bodies(&[body]);
        asked.store(0, Ordering::Relaxed);
        host.step(usize::MAX);
        assert_eq!(asked.load(Ordering::Relaxed), 1, "step {n}");
    }
}

#[test]
fn a_body_in_space_finds_the_ground_of_a_planet_that_comes() {
    let mut host = galaxy();
    let ground = solid(ground());
    host.grid.add_chunks(&[ground]);
    let pose = planet(500.0);
    let touch = plus(
        pose.position,
        times(matrix(pose.rotation), ground.bounds.max),
        1.0,
    );
    // It floats where the ground will be in 0.4 s.
    let body = Body {
        frame: STAR,
        position: touch,
        velocity: [0.0; 3],
        radius: 2.0,
    };
    host.grid
        .set_frame(PLANET, Some(STAR), planet(499.6))
        .unwrap();
    let mut missing = Vec::new();
    host.grid.missing_ground(&body, 0.1, &mut missing);
    assert_eq!(missing, []);
    host.grid.missing_ground(&body, 0.5, &mut missing);
    assert_eq!(missing, [ground.id]);
    host.grid.set_bodies(&[body]);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([ground.id]));
}

// --- Failures, events and records -----------------------------------------------------------------------------

#[test]
fn a_chunk_that_fails_is_not_tried_again_until_it_was_left() {
    let bad = solid(chunk([0; 3]));
    let mut host = Host::with(&[bad, chunk([1, 0, 0])]);
    host.fails.insert(bad.id);
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.grid.area(SourceKey(0)), Area::Failed { chunks: 1 });
    assert_eq!(host.kinds(bad.id), [ChunkEventKind::Failed]);
    let body = Body {
        frame: LEVEL,
        position: [5.0; 3],
        velocity: [0.0; 3],
        radius: 1.0,
    };
    host.grid.set_bodies(&[body]);
    host.settle();
    let mut missing = Vec::new();
    host.grid.missing_ground(&body, 0.1, &mut missing);
    assert_eq!(missing, [bad.id], "the body is held");
    assert!(!host.grid.needs_ground(), "nobody waits for what failed");
    assert_eq!(
        host.orders
            .iter()
            .filter(|order| id_of(**order) == bad.id)
            .count(),
        1
    );

    // Everybody goes away and comes back.
    host.fails.clear();
    host.grid.set_bodies(&[]);
    host.look_from([1e4; 3]);
    host.settle();
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
    assert_eq!(host.places(), [0, 1]);
}

#[test]
fn a_chunk_that_fails_to_activate_is_released() {
    let mut host = Host::with(&[chunk([0; 3])]);
    let id = chunk([0; 3]).id;
    host.look_from([5.0; 3]);
    let prepare = host.grid.next(Duration::from_secs(1)).unwrap();
    host.grid
        .report(prepare, Outcome::Done { bytes: 5 }, Duration::ZERO);
    let activate = host.grid.next(Duration::from_secs(1)).unwrap();
    assert_eq!(activate, Order::Activate(id));
    host.grid.report(activate, Outcome::Failed, Duration::ZERO);
    let release = host.grid.next(Duration::from_secs(1)).unwrap();
    assert_eq!(release, Order::Release(id));
    host.grid
        .report(release, Outcome::Done { bytes: 0 }, Duration::ZERO);
    assert_eq!(host.grid.next(Duration::from_secs(1)), None);
    assert_eq!(host.grid.memory(SCENERY), 0);
    use ChunkEventKind::*;
    assert_eq!(host.kinds(id), [Ready, Failed, Out]);
    // Adding it again is a reason to try again.
    host.grid.add_chunks(&[chunk([0; 3])]);
    host.settle();
    assert_eq!(host.places(), [0]);
}

#[test]
fn a_reader_that_falls_behind_is_told_so() {
    let mut host = Host::with(&row(0..200));
    let mut late = host.grid.open_events();
    let mut found = Vec::new();
    let (mut events, mut x) = (0, 0.0);
    while events <= EVENT_CAPACITY {
        x = if x < 1_900.0 { x + 90.0 } else { 0.0 };
        host.look_from([x, 5.0, 5.0]);
        host.now += Duration::from_secs(3);
        host.settle();
        events += host.events().len();
    }
    assert_eq!(
        host.grid.read_events(&mut late, &mut found),
        ChangeRead::Overflowed
    );
    assert!(found.is_empty());
    // It looks at everything again and goes on from there.
    let mut known = BTreeSet::new();
    host.grid.visit_loaded(&mut |id, state| {
        if state == ChunkState::Active {
            known.insert(id);
        }
    });
    host.look_from([1_000.0, 5.0, 5.0]);
    host.settle();
    assert_eq!(
        host.grid.read_events(&mut late, &mut found),
        ChangeRead::Complete
    );
    for event in found {
        match event.kind {
            ChunkEventKind::Active => known.insert(event.chunk),
            _ => known.remove(&event.chunk),
        };
    }
    assert_eq!(known, host.active());
    // A cursor of another grid is never read as one of this.
    let mut other = StreamGrid::new().open_events();
    assert_eq!(
        host.grid.read_events(&mut other, &mut Vec::new()),
        ChangeRead::Overflowed
    );
    assert_eq!(
        host.grid.read_events(&mut other, &mut Vec::new()),
        ChangeRead::Complete
    );
}

#[test]
fn records_have_one_writer_and_rising_versions() {
    let mut host = Host::with(&row(-4..4));
    let grid = &mut host.grid;
    let id = |x: i64| chunk([x, 0, 0]).id;
    let record = |version: u64, text: &str| ChunkRecord {
        baseline: 3,
        version,
        bytes: Arc::from(text.as_bytes()),
    };
    // Alone, everything is one's own.
    grid.put_record(id(0), record(1, "a")).unwrap();
    // A cut through the centre of a cell: the lower edge belongs to a part, the upper one does not.
    let (low, high) = (
        EVERYWHERE,
        Box3 {
            min: [5.0, f64::NEG_INFINITY, f64::NEG_INFINITY],
            ..EVERYWHERE
        },
    );
    grid.set_authority(LEVEL, low, false);
    grid.set_authority(LEVEL, high, true);
    assert!(grid.is_mine(id(0)) && grid.is_mine(id(3)) && !grid.is_mine(id(-1)));
    let below = Box3 {
        max: [5.0, f64::INFINITY, f64::INFINITY],
        ..EVERYWHERE
    };
    grid.set_authority(LEVEL, EVERYWHERE, false);
    grid.set_authority(LEVEL, below, true);
    assert!(!grid.is_mine(id(0)) && grid.is_mine(id(-1)));
    // Another frame is another matter.
    assert!(grid.is_mine(ChunkId {
        frame: STAR,
        ..id(0)
    }));

    assert_eq!(grid.put_record(id(0), record(9, "b")), Err(NotMine));
    assert_eq!(grid.record(id(0)), Some(&record(1, "a")));
    // The one that decides sends; what is late or came before is ignored.
    grid.receive_record(id(0), record(4, "d"));
    grid.receive_record(id(0), record(3, "c"));
    grid.receive_record(id(0), record(4, "e"));
    assert_eq!(grid.record(id(0)), Some(&record(4, "d")));

    // The hand-over: the record is here, and only then the right to change it.
    grid.set_authority(LEVEL, EVERYWHERE, true);
    grid.put_record(id(0), record(1, "f")).unwrap();
    assert_eq!(
        grid.record(id(0)),
        Some(&record(5, "f")),
        "one's own is always the newest"
    );
    assert_eq!(grid.take_record(id(0)), Some(record(5, "f")));
    assert_eq!((grid.take_record(id(0)), grid.record(id(0))), (None, None));

    // Records outlive the list of chunks.
    grid.put_record(id(1), record(1, "g")).unwrap();
    grid.remove_chunks(&[id(1)]);
    assert_eq!(grid.state(id(1)), None);
    assert_eq!(grid.record(id(1)), Some(&record(1, "g")));
}

// --- Places ---------------------------------------------------------------------------------------------------

#[test]
fn cells_below_zero_and_on_borders() {
    // Around the corner where eight tiles of chunks meet, and one far down.
    let places =
        |from: i64, to: i64| (from..to).flat_map(move |x| (from..to).map(move |y| [x, y, -1 - x]));
    let mut chunks: Vec<Chunk> = places(-9, 9).map(chunk).collect();
    let deep = chunk([-1_000_000_007, -8, -1]);
    chunks.push(deep);
    let mut host = Host::with(&chunks);
    for place in places(-9, 9) {
        assert_eq!(host.grid.state(chunk(place).id), Some(ChunkState::Out));
        assert_eq!(host.grid.chunk(chunk(place).id), Some(chunk(place)));
    }
    assert_eq!(host.grid.state(chunk([9, 9, 9]).id), None);
    for corner in [
        [0.0, 0.0, 0.0],
        [-80.0, -80.0, 80.0],
        [80.0, -80.0, -80.0],
        [-0.0, 40.0, 0.0],
    ] {
        host.look_from(corner);
        host.now += Duration::from_secs(3);
        host.settle();
        let near = |chunk: &&Chunk| path_distance(corner, [0.0; 3], 0.0, &chunk.bounds) <= 35.0;
        let expected: BTreeSet<ChunkId> =
            chunks.iter().filter(near).map(|chunk| chunk.id).collect();
        assert!(expected.is_subset(&host.active()), "{corner:?}");
        let touching = |chunk: &&Chunk| path_distance(corner, [0.0; 3], 0.0, &chunk.bounds) == 0.0;
        let mut found = BTreeSet::new();
        host.grid.visit(
            LEVEL,
            SCENERY,
            Box3 {
                min: corner,
                max: corner,
            },
            &mut |id, _| {
                assert!(found.insert(id));
            },
        );
        assert_eq!(
            found,
            chunks
                .iter()
                .filter(touching)
                .map(|chunk| chunk.id)
                .collect()
        );
    }
    host.look_from(deep.bounds.min);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([deep.id]));
}

#[test]
fn numbers_that_make_no_sense_do_no_harm() {
    let mut odd = chunk([2, 0, 0]);
    odd.bounds = Box3 {
        min: [f64::NEG_INFINITY; 3],
        max: [f64::NAN; 3],
    };
    let mut host = Host::with(&[chunk([0; 3]), odd]);
    host.look_from([5.0; 3]);
    host.look_from([f64::NAN, 0.0, 0.0]);
    host.settle();
    assert_eq!(host.places(), [0, 2]);
    // A source in a frame that is not there wants nothing yet.
    host.grid
        .set_source(SourceKey(5), Some(at(FrameKey(404), [0.0; 3])));
    host.settle();
    assert_eq!(host.grid.area(SourceKey(5)), Area::Unknown);
    let nothing = ChannelConfig {
        cell_size: -1.0,
        range: f64::NAN,
        leave_at: 0.0,
        ..Default::default()
    };
    host.grid.set_channel(SCENERY, nothing);
    host.settle();
}

#[test]
fn whatever_happens_nothing_is_lost_or_kept() {
    for seed in 0..60 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut host = Host::new();
        let memory = if seed % 2 == 0 { u64::MAX } else { 400 };
        let config = ChannelConfig {
            cell_size: 10.0,
            range: 35.0,
            leave_at: 1.2,
            memory,
            ..Default::default()
        };
        host.grid.set_channel(SCENERY, config);
        let frames = [LEVEL, FrameKey(2), FrameKey(3)];
        let any = |rng: &mut StdRng| {
            let size = [0, 0, 0, 1, ChunkId::FIXED][rng.gen_range(0..5)];
            let place = [rng.gen_range(-8..8), 0, rng.gen_range(-8..8)];
            let side = if size == 1 { 1 } else { 0 };
            let mut chunk = chunk_in(frames[rng.gen_range(0..3)], side, place, 10.0);
            (chunk.id.size, chunk.id.tag) = (size, Tag(rng.gen_range(0..2)));
            if rng.gen_bool(0.3) {
                solid(chunk)
            } else {
                chunk
            }
        };
        let place = |rng: &mut StdRng| {
            [
                rng.gen_range(-120.0..120.0),
                5.0,
                rng.gen_range(-120.0..120.0),
            ]
        };
        // Orders the host has and did not answer yet.
        let mut open: Vec<Order> = Vec::new();
        for _ in 0..1_500 {
            match rng.gen_range(0..16) {
                0 => {
                    let some: Vec<Chunk> = (0..20).map(|_| any(&mut rng)).collect();
                    host.grid.add_chunks(&some);
                }
                1 => {
                    let some: Vec<ChunkId> = (0..20).map(|_| any(&mut rng).id).collect();
                    host.grid.remove_chunks(&some);
                }
                2 | 3 => {
                    let source = Source {
                        velocity: [rng.gen_range(-30.0..30.0); 3],
                        ..at(LEVEL, place(&mut rng))
                    };
                    let key = SourceKey(rng.gen_range(0..3));
                    host.grid
                        .set_source(key, rng.gen_bool(0.85).then_some(source));
                }
                4 => {
                    let frame = rng.gen_range(1..3_usize);
                    let pose = Pose {
                        position: place(&mut rng),
                        ..Pose::default()
                    };
                    let parent = if frame == 2 && rng.gen_bool(0.5) {
                        frames[1]
                    } else {
                        LEVEL
                    };
                    // Refused when the parent was just removed.
                    let _ = host.grid.set_frame(frames[frame], Some(parent), pose);
                }
                5 if rng.gen_bool(0.2) => host.grid.remove_frame(frames[rng.gen_range(1..3)]),
                6 => {
                    let limit = [ChunkState::Out, ChunkState::Ready, ChunkState::Active]
                        [rng.gen_range(0..3)];
                    host.grid
                        .set_tag(Tag(rng.gen_range(0..2)), limit, Keep::Changes);
                }
                7 => {
                    let still = Body {
                        frame: LEVEL,
                        position: [0.0; 3],
                        velocity: [0.0; 3],
                        radius: 1.0,
                    };
                    let many = rng.gen_range(0..4);
                    let bodies: Vec<Body> = (0..many)
                        .map(|_| Body {
                            position: place(&mut rng),
                            ..still
                        })
                        .collect();
                    host.grid.set_bodies(&bodies);
                }
                8 => host.now += Duration::from_secs(3),
                _ => {}
            }
            host.now += Duration::from_millis(50);
            for _ in 0..rng.gen_range(0..12) {
                let Some(order) = host.grid.next(host.now) else {
                    break;
                };
                assert!(
                    !open.iter().any(|open| id_of(*open) == id_of(order)),
                    "{order:?} while another is open"
                );
                open.push(order);
            }
            while !open.is_empty() && rng.gen_bool(0.7) {
                let order = open.swap_remove(rng.gen_range(0..open.len()));
                if rng.gen_bool(0.1) && !matches!(order, Order::Prepare(_)) {
                    host.grid.report(order, Outcome::More, Duration::ZERO);
                    continue;
                }
                host.bytes = rng.gen_range(1..20);
                if rng.gen_bool(0.05) {
                    host.fails.insert(id_of(order));
                }
                let outcome = host.carry_out(order);
                host.fails.clear();
                host.grid
                    .report(order, outcome, Duration::from_micros(rng.gen_range(0..500)));
            }
        }
        for order in open {
            let outcome = host.carry_out(order);
            host.grid.report(order, outcome, Duration::ZERO);
        }
        for tag in 0..2 {
            host.grid
                .set_tag(Tag(tag), ChunkState::Active, Keep::Changes);
        }
        host.settle();
        host.active();
        // Nobody waits for something that does not come.
        for key in 0..3 {
            let area = host.grid.area(SourceKey(key));
            assert!(
                !matches!(area, Area::Loading { .. }),
                "seed {seed}, source {key}: {area:?}"
            );
        }
        // Whoever comes now is still served.
        let mut new = solid(chunk([50, 0, 50]));
        new.id.tag = Tag(9);
        host.grid.add_chunks(&[new]);
        host.grid
            .set_source(SourceKey(9), Some(at(LEVEL, [505.0, 5.0, 505.0])));
        host.settle();
        assert!(host.active().contains(&new.id), "seed {seed}");
        host.grid.set_source(SourceKey(9), None);
        // Without anybody only fixed chunks stay.
        host.grid.set_bodies(&[]);
        (0..3).for_each(|key| host.grid.set_source(SourceKey(key), None));
        host.settle();
        assert!(
            host.active().iter().all(|id| id.size == ChunkId::FIXED),
            "seed {seed}"
        );
        host.grid.remove_frame(LEVEL);
        frames
            .iter()
            .for_each(|frame| host.grid.remove_frame(*frame));
        host.settle();
        assert!(host.active().is_empty(), "seed {seed}");
        assert!(
            host.has.values().all(|state| *state == ChunkState::Out),
            "seed {seed}"
        );
        assert_eq!(host.grid.memory(SCENERY), 0, "seed {seed}");
    }
}

#[test]
fn a_source_that_comes_back_before_its_orders_are_done_is_served() {
    let mut host = Host::with(&row(0..40));
    host.look_from([5.0, 5.0, 5.0]);
    let mut open = Vec::new();
    host.now += Duration::from_millis(100);
    while let Some(order) = host.grid.next(host.now) {
        open.push(order);
    }
    assert!(open.len() > 1);
    host.grid.set_source(SourceKey(0), None);
    host.look_from([205.0, 5.0, 5.0]);
    for order in open {
        let outcome = host.carry_out(order);
        host.grid.report(order, outcome, Duration::ZERO);
    }
    host.settle();
    assert_eq!(host.places(), (16..=24).collect::<Vec<_>>());
}

#[test]
fn frames_after_a_removed_one_are_not_mixed_up() {
    let mut host = Host::with(&row(0..5));
    let old = FrameKey(2);
    host.grid
        .set_frame(old, Some(LEVEL), Pose::default())
        .unwrap();
    host.grid.add_chunks(&[chunk_in(old, 0, [500, 0, 0], 10.0)]);
    host.settle();
    host.grid.remove_frame(old);
    host.settle();

    let (planet, ship) = (FrameKey(3), FrameKey(4));
    let far = Pose {
        position: [1_000.0, 0.0, 0.0],
        ..Pose::default()
    };
    host.grid.set_frame(planet, Some(LEVEL), far).unwrap();
    host.grid.set_frame(ship, Some(planet), far).unwrap();
    let chunks = [planet, ship].map(|frame| chunk_in(frame, 0, [0; 3], 10.0));
    host.grid.add_chunks(&chunks);
    host.look_from([2_005.0, 5.0, 5.0]);
    host.settle();
    assert_eq!(host.active(), BTreeSet::from([chunks[1].id]));
}
