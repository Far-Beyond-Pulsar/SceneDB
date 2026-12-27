//! Cost of the streaming grid: a search by sources that move, and asking a grid at rest whether there is work.
//! Chunks of 64 m, a range of 256 m, leaving at 1.15 times that. Every order is done at once and costs the host
//! nothing, so the numbers are the grid's own.
//!
//! * **search**: every source goes 8 m to and fro, twice as far as goes unnoticed. Every step searches for
//!   every source, and nothing comes or goes.
//! * **flight**: every source flies 8 m a step (480 m/s at 60 steps a second), and chunks come and go.
//! * **settled**: `has_work` while nothing moves, and while every source and frame moves too little to matter.
//!
//! `cargo bench -p scenedb_api --bench stream_grid`

use std::hint::black_box;
use std::time::{Duration, Instant};

use scenedb_api::stream::*;

const LEVEL: FrameKey = FrameKey(0);
const CELL: f64 = 64.0;
const STEPS: usize = 2_000;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn world(sides: [i64; 3]) -> Vec<Chunk> {
    let mut chunks = Vec::with_capacity((sides[0] * sides[1] * sides[2]) as usize);
    for z in 0..sides[2] {
        for y in 0..sides[1] {
            for x in 0..sides[0] {
                let place = [x, y, z];
                let bounds = Box3 {
                    min: place.map(|n| n as f64 * CELL + 4.0),
                    max: place.map(|n| (n + 1) as f64 * CELL - 4.0),
                };
                let id = ChunkId {
                    frame: LEVEL,
                    channel: Channel(0),
                    tag: Tag(0),
                    size: 0,
                    place,
                };
                chunks.push(Chunk {
                    id,
                    bounds,
                    solid: None,
                    baseline: 0,
                });
            }
        }
    }
    chunks
}

fn source(frame: FrameKey, position: [f64; 3]) -> Source {
    Source {
        frame,
        position,
        velocity: [0.0; 3],
        range_scale: 1.0,
        priority: 0,
        channels: 1,
    }
}

/// Carry out everything there is. Gives the number of orders.
fn run(grid: &mut StreamGrid, now: &mut Duration) -> usize {
    *now += Duration::from_nanos(16_666_667);
    let mut orders = 0;
    if grid.has_work() {
        while let Some(order) = grid.next(*now) {
            grid.report(order, Outcome::Done { bytes: 0 }, Duration::ZERO);
            orders += 1;
        }
    }
    orders
}

fn settle(grid: &mut StreamGrid, now: &mut Duration) {
    while grid.has_work() {
        run(grid, now);
    }
}

/// The median and the 99th of a hundred, in microseconds.
fn of(mut times: Vec<Duration>) -> (f64, f64) {
    times.sort_unstable();
    let at = |share: f64| times[((times.len() - 1) as f64 * share) as usize].as_secs_f64() * 1e6;
    (at(0.5), at(0.99))
}

/// Nanoseconds of one `has_work`.
fn ask(grid: &StreamGrid) -> f64 {
    let asks = 20_000;
    let start = Instant::now();
    for _ in 0..asks {
        assert!(!black_box(grid).has_work());
    }
    start.elapsed().as_secs_f64() * 1e9 / f64::from(asks)
}

fn main() {
    println!(
        "{:<22} {:>7} {:>9} {:>17} {:>17} {:>11} {:>11} {:>11}",
        "world",
        "sources",
        "add",
        "search step",
        "flight step",
        "orders/step",
        "rest",
        "small moves"
    );
    println!(
        "{:<22} {:>7} {:>9} {:>17} {:>17} {:>11} {:>11} {:>11}",
        "", "", "ms", "us, p50 / p99", "us, p50 / p99", "", "ns", "ns"
    );
    let worlds = [
        ("65,536 flat", [256, 1, 256]),
        ("65,536 in 3D", [64, 32, 32]),
        ("1,000,000 flat", [1_000, 1, 1_000]),
        ("1,000,000 in 3D", [100, 100, 100]),
    ];
    for (name, sides) in worlds {
        let chunks = world(sides);
        for sources in [1_usize, 64] {
            let mut grid = StreamGrid::new();
            grid.set_channel(
                Channel(0),
                ChannelConfig {
                    cell_size: CELL,
                    ..Default::default()
                },
            );
            let start = Instant::now();
            grid.add_chunks(&chunks);
            let add = start.elapsed().as_secs_f64() * 1e3;

            let mut rng = Rng(42);
            let mut at: Vec<[f64; 3]> = (0..sources)
                .map(|_| sides.map(|side| rng.unit() * side as f64 * CELL))
                .collect();
            let mut now = Duration::ZERO;
            let put = |grid: &mut StreamGrid, at: &[[f64; 3]], by: f64| {
                for (n, position) in at.iter().enumerate() {
                    let position = [position[0] + by, position[1], position[2]];
                    grid.set_source(SourceKey(n as u64), Some(source(LEVEL, position)));
                }
            };
            for by in [0.0, 8.0, 0.0] {
                put(&mut grid, &at, by);
                settle(&mut grid, &mut now);
            }
            let rest = ask(&grid);
            put(&mut grid, &at, 0.5);
            let small = ask(&grid);

            let mut times = Vec::with_capacity(STEPS);
            let mut orders = 0;
            for step in 0..STEPS {
                let start = Instant::now();
                put(&mut grid, &at, if step % 2 == 0 { 8.0 } else { 0.0 });
                orders += run(&mut grid, &mut now);
                times.push(start.elapsed());
            }
            assert_eq!(orders, 0, "nothing comes or goes at the edge");
            let search = of(times);

            // To the side and back again, so that they stay in the world.
            let mut times = Vec::with_capacity(STEPS);
            let mut speed = vec![8.0; sources];
            for _ in 0..STEPS {
                for (at, speed) in at.iter_mut().zip(&mut speed) {
                    at[0] += *speed;
                    if at[0] < 0.0 || at[0] > sides[0] as f64 * CELL {
                        *speed = -*speed;
                    }
                }
                let start = Instant::now();
                put(&mut grid, &at, 0.0);
                orders += run(&mut grid, &mut now);
                times.push(start.elapsed());
            }
            let flight = of(times);
            println!(
                "{name:<22} {sources:>7} {add:>9.1} {:>8.1} / {:>6.1} {:>8.1} / {:>6.1} {:>11.2} {rest:>11.1} {small:>11.1}",
                search.0,
                search.1,
                flight.0,
                flight.1,
                orders as f64 / STEPS as f64,
            );
        }
    }
    frames();
}

/// Frames that all move, around one source at rest among them.
fn frames() {
    println!(
        "\n{:<22} {:>17} {:>17} {:>17}",
        "frames, all moving", "poses", "has_work", "next"
    );
    println!(
        "{:<22} {:>17} {:>17} {:>17}",
        "", "us, p50 / p99", "us, p50 / p99", "us, p50 / p99"
    );
    for count in [100_u64, 10_000] {
        let mut grid = StreamGrid::new();
        let mut rng = Rng(7);
        let around = |angle: f64, by: f64| [angle.cos() * by, 0.0, angle.sin() * by];
        let paths: Vec<(f64, f64)> = (0..count)
            .map(|_| (rng.unit() * 6.0, 1e4 + rng.unit() * 1e7))
            .collect();
        for (n, (angle, by)) in paths.iter().enumerate() {
            let key = FrameKey(1 + n as u64);
            grid.set_frame(LEVEL, None, Pose::default()).unwrap();
            grid.set_frame(
                key,
                Some(LEVEL),
                Pose {
                    position: around(*angle, *by),
                    ..Pose::default()
                },
            )
            .unwrap();
            let id = ChunkId {
                frame: key,
                ..ChunkId::default()
            };
            let bounds = Box3 {
                min: [0.0; 3],
                max: [CELL; 3],
            };
            grid.add_chunks(&[Chunk {
                id,
                bounds,
                solid: None,
                baseline: 0,
            }]);
        }
        let mut now = Duration::ZERO;
        grid.set_source(SourceKey(0), Some(source(LEVEL, [0.0; 3])));
        settle(&mut grid, &mut now);
        let [mut poses, mut asks, mut nexts] = [(); 3].map(|()| Vec::new());
        for step in 1..500 {
            let start = Instant::now();
            for (n, (angle, by)) in paths.iter().enumerate() {
                let position = around(angle + f64::from(step) * 1e-5, *by);
                grid.set_frame(
                    FrameKey(1 + n as u64),
                    Some(LEVEL),
                    Pose {
                        position,
                        ..Pose::default()
                    },
                )
                .unwrap();
            }
            poses.push(start.elapsed());
            let start = Instant::now();
            black_box(grid.has_work());
            asks.push(start.elapsed());
            let start = Instant::now();
            run(&mut grid, &mut now);
            black_box(grid.next(now));
            nexts.push(start.elapsed());
        }
        let [poses, asks, nexts] = [poses, asks, nexts].map(of);
        let pair = |(a, b): (f64, f64)| format!("{a:.2} / {b:.2}");
        println!(
            "{count:<22} {:>17} {:>17} {:>17}",
            pair(poses),
            pair(asks),
            pair(nexts)
        );
    }
}
