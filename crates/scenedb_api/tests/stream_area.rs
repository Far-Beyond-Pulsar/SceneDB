//! What a source is told of its area when a channel has a memory limit.

use std::time::Duration;

use scenedb_api::stream::*;

const LEVEL: FrameKey = FrameKey(1);
const LOOSE: Channel = Channel(0);
const SOURCE: SourceKey = SourceKey(0);
/// What each chunk takes.
const BYTES: u64 = 10;

/// A chunk of 10 m, `x` chunks along the row.
fn chunk(x: i64, tag: u32) -> Chunk {
    let at = x as f64 * 10.0;
    Chunk {
        id: ChunkId {
            frame: LEVEL,
            channel: LOOSE,
            tag: Tag(tag),
            size: 0,
            place: [x, 0, 0],
        },
        bounds: Box3 {
            min: [at, 0.0, 0.0],
            max: [at + 10.0, 10.0, 10.0],
        },
        solid: None,
        baseline: 0,
    }
}

fn solid(mut chunk: Chunk) -> Chunk {
    chunk.solid = Some(chunk.bounds);
    chunk
}

struct Host {
    grid: StreamGrid,
    now: Duration,
    /// Cannot be prepared.
    broken: Option<ChunkId>,
}

impl Host {
    fn new(chunks: &[Chunk], memory: u64) -> Self {
        let mut host = Host {
            grid: StreamGrid::new(),
            now: Duration::ZERO,
            broken: None,
        };
        host.limit(memory);
        host.grid.add_chunks(chunks);
        host
    }

    fn limit(&mut self, memory: u64) {
        let config = ChannelConfig {
            cell_size: 10.0,
            range: 35.0,
            memory,
            ..Default::default()
        };
        self.grid.set_channel(LOOSE, config);
    }

    /// Look from inside the chunks at `x`.
    fn look_from(&mut self, x: i64) {
        let source = Source {
            frame: LEVEL,
            position: [x as f64 * 10.0 + 5.0, 5.0, 5.0],
            velocity: [0.0; 3],
            range_scale: 1.0,
            priority: 0,
            channels: 1 << LOOSE.0,
        };
        self.grid.set_source(SOURCE, Some(source));
    }

    /// Carry out all orders of one step.
    fn step(&mut self) {
        self.now += Duration::from_millis(100);
        while let Some(order) = self.grid.next(self.now) {
            let outcome = match order {
                Order::Prepare(id) if self.broken == Some(id) => Outcome::Failed,
                _ => Outcome::Done { bytes: BYTES },
            };
            self.grid.report(order, outcome, Duration::ZERO);
        }
    }

    fn settle(&mut self) {
        for _ in 0..1_000 {
            if !self.grid.has_work() {
                return;
            }
            self.step();
        }
        panic!("the grid does not come to rest");
    }

    fn is_here(&self, chunk: &Chunk) -> bool {
        self.grid.state(chunk.id) == Some(ChunkState::Active)
    }

    fn area(&self) -> Area {
        self.grid.area(SOURCE)
    }
}

#[test]
fn an_area_is_ready_without_the_chunk_that_does_not_fit() {
    let (ground, house) = (solid(chunk(0, 0)), chunk(0, 1));
    let mut host = Host::new(&[ground], BYTES);
    host.look_from(0);
    host.settle();
    // The ground takes all there is, and the source is inside this one.
    host.grid.add_chunks(&[house]);
    host.settle();
    assert!(host.is_here(&ground) && !host.is_here(&house));
    assert_eq!(host.area(), Area::Ready);
    host.limit(2 * BYTES);
    assert_ne!(host.area(), Area::Ready, "nobody looked again");
    host.settle();
    assert!(host.is_here(&ground) && host.is_here(&house));
    assert_eq!(host.area(), Area::Ready);
}

#[test]
fn an_area_loads_while_what_leaves_makes_room() {
    let (old, new) = (chunk(0, 0), chunk(1_000, 0));
    let mut host = Host::new(&[old, new], BYTES);
    host.look_from(0);
    host.settle();
    assert!(host.is_here(&old));
    host.look_from(1_000);
    host.step();
    assert!(!host.is_here(&new));
    assert_eq!(host.area(), Area::Loading { left: 1 });
    host.settle();
    assert!(host.is_here(&new));
    assert_eq!(host.area(), Area::Ready);
}

#[test]
fn a_chunk_that_failed_is_told_beside_one_that_does_not_fit() {
    let (ground, house, broken) = (solid(chunk(0, 0)), chunk(0, 1), solid(chunk(0, 2)));
    let mut host = Host::new(&[ground], BYTES);
    host.broken = Some(broken.id);
    host.look_from(0);
    host.settle();
    host.grid.add_chunks(&[house, broken]);
    host.settle();
    assert!(!host.is_here(&house));
    assert_eq!(host.area(), Area::Failed { chunks: 1 });
}

/// What is solid has no limit, so it is still to come however full the channel is.
#[test]
fn an_area_loads_until_what_is_solid_is_there() {
    let (ground, house, floor) = (solid(chunk(0, 0)), chunk(0, 1), solid(chunk(0, 2)));
    let mut host = Host::new(&[ground], BYTES);
    host.look_from(0);
    host.settle();
    host.grid.add_chunks(&[house]);
    host.settle();
    host.grid.add_chunks(&[floor]);
    host.now += Duration::from_millis(100);
    // It was asked for, and nothing was answered.
    assert_eq!(host.grid.next(host.now), Some(Order::Prepare(floor.id)));
    assert_eq!(host.area(), Area::Loading { left: 1 });
}
