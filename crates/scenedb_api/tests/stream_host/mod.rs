//! What the tests of the spatial streaming grid share: small worlds and a host that carries out every order.

// Each test program has this module and uses a part of it.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use scenedb_api::change_journal::ChangeRead;
use scenedb_api::stream::*;

pub type V3 = [f64; 3];

pub const LEVEL: FrameKey = FrameKey(1);
pub const SCENERY: Channel = Channel(0);
pub const EVERYWHERE: Box3 = Box3 {
    min: [f64::NEG_INFINITY; 3],
    max: [f64::INFINITY; 3],
};

pub fn at(frame: FrameKey, position: V3) -> Source {
    Source {
        frame,
        position,
        velocity: [0.0; 3],
        range_scale: 1.0,
        priority: 0,
        channels: u64::MAX,
    }
}

pub fn chunk_in(frame: FrameKey, size: i8, place: [i64; 3], cell_size: f64) -> Chunk {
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
pub fn chunk(place: [i64; 3]) -> Chunk {
    chunk_in(LEVEL, 0, place, 10.0)
}

pub fn solid(mut chunk: Chunk) -> Chunk {
    chunk.solid = Some(chunk.bounds);
    chunk
}

/// Chunks of 10 m in a row along x.
pub fn row(places: std::ops::Range<i64>) -> Vec<Chunk> {
    places.map(|x| chunk([x, 0, 0])).collect()
}

pub fn id_of(order: Order) -> ChunkId {
    match order {
        Order::Prepare(id) | Order::Activate(id) | Order::Deactivate(id) | Order::Release(id) => id,
    }
}

/// Carries out the orders of a grid at once, and checks that each fits what came before.
pub struct Host {
    pub grid: StreamGrid,
    pub now: Duration,
    /// What the host has of each chunk.
    pub has: BTreeMap<ChunkId, ChunkState>,
    pub orders: Vec<Order>,
    pub fails: BTreeSet<ChunkId>,
    pub bytes: u64,
    /// What a chunk takes that is not in the world, if that is something else.
    pub ready_bytes: Option<u64>,
    /// The most memory that was used after an order.
    pub most: u64,
    pub cursor: EventCursor,
}

impl Host {
    /// Cells of 10 m, a range of 35 m, leaving at 1.2 times that.
    pub fn new() -> Self {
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
            ready_bytes: None,
            most: 0,
            cursor,
        }
    }

    pub fn with(chunks: &[Chunk]) -> Self {
        let mut host = Self::new();
        host.grid.add_chunks(chunks);
        host
    }

    pub fn carry_out(&mut self, order: Order) -> Outcome {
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
        let ready = self.ready_bytes.filter(|_| to != ChunkState::Active);
        Outcome::Done {
            bytes: ready.unwrap_or(self.bytes),
        }
    }

    /// One step with at most `orders` orders.
    pub fn step(&mut self, orders: usize) {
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
    pub fn settle(&mut self) {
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

    pub fn look_from(&mut self, position: V3) {
        self.grid
            .set_source(SourceKey(0), Some(at(LEVEL, position)));
    }

    pub fn active(&self) -> BTreeSet<ChunkId> {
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
    pub fn places(&self) -> Vec<i64> {
        self.active().iter().map(|id| id.place[0]).collect()
    }

    pub fn events(&mut self) -> Vec<ChunkEvent> {
        let mut events = Vec::new();
        assert_eq!(
            self.grid.read_events(&mut self.cursor, &mut events),
            ChangeRead::Complete
        );
        events
    }

    pub fn kinds(&mut self, id: ChunkId) -> Vec<ChunkEventKind> {
        self.events()
            .iter()
            .filter(|event| event.chunk == id)
            .map(|event| event.kind)
            .collect()
    }
}
