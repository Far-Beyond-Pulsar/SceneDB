//! Once warm, the streaming grid allocates nothing: not for a search, an order, a report, a moving frame or a
//! body. The counter is the one of the API's `alloc_gate.rs`; see there for how it stays clear of other threads.
//!
//! This is here and not beside it because a library that is loaded has an allocator of its own, which a counter
//! in the test does not see. So this test links the implementation in.

// `telemetry` allocates by design.
#![cfg(not(feature = "telemetry"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Duration;

use scenedb_impl::stream::*;

struct CountingAlloc;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static COUNT: Cell<u64> = const { Cell::new(0) };
}

fn bump_if_armed() {
    if ARMED.with(Cell::get) {
        COUNT.with(|count| count.set(count.get() + 1));
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        bump_if_armed();
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        bump_if_armed();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn counted(f: impl FnOnce()) -> u64 {
    let before = COUNT.with(Cell::get);
    ARMED.with(|armed| armed.set(true));
    f();
    ARMED.with(|armed| armed.set(false));
    COUNT.with(Cell::get) - before
}

const LEVEL: FrameKey = FrameKey(1);
const PLATFORM: FrameKey = FrameKey(2);

/// One round of four sources, a hundred bodies and a moving frame over the same way, with every order done.
fn round(grid: &mut StreamGrid, now: &mut Duration, orders: &mut usize) {
    for step in 0..400 {
        let turn = f64::from(step) / 400.0 * std::f64::consts::TAU;
        let there = |by: f64, n: f64| [(turn + n).sin() * by, 5.0, (turn + n).cos() * by];
        let pose = Pose {
            position: there(300.0, 0.3),
            ..Pose::default()
        };
        grid.set_frame(PLATFORM, Some(LEVEL), pose).unwrap();
        for n in 0..4_u8 {
            let source = Source {
                frame: LEVEL,
                position: there(500.0, f64::from(n)),
                velocity: [10.0, 0.0, 5.0],
                range_scale: 1.0,
                priority: 0,
                channels: 1,
            };
            grid.set_source(SourceKey(n.into()), Some(source));
        }
        let mut bodies = [Body {
            frame: LEVEL,
            position: [0.0; 3],
            velocity: [1.0, 0.0, 0.0],
            radius: 1.0,
        }; 100];
        for (n, body) in bodies.iter_mut().enumerate() {
            body.position = there(400.0, n as f64 * 0.01);
        }
        grid.set_bodies(&bodies);
        *now += Duration::from_millis(100);
        if !grid.has_work() {
            continue;
        }
        while let Some(order) = grid.next(*now) {
            *orders += 1;
            grid.report(
                order,
                Outcome::Done { bytes: 100 },
                Duration::from_micros(10),
            );
        }
    }
}

#[test]
fn a_warm_grid_allocates_nothing() {
    scenedb_impl::install_static();
    let mut grid = StreamGrid::new();
    let config = ChannelConfig {
        cell_size: 20.0,
        range: 100.0,
        memory: 12_000,
        ..Default::default()
    };
    grid.set_channel(Channel(0), config);
    let mut chunks = Vec::new();
    for x in -40..40_i64 {
        for z in -40..40 {
            let place = [x, 0, z];
            let min = place.map(|n| n as f64 * 20.0);
            let bounds = Box3 {
                min,
                max: min.map(|n| n + 20.0),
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
                solid: (x % 2 == 0).then_some(bounds),
                baseline: 0,
            });
        }
    }
    let on_platform = Chunk {
        id: ChunkId {
            frame: PLATFORM,
            ..chunks[0].id
        },
        ..chunks[0]
    };
    grid.add_chunks(&chunks);
    grid.add_chunks(&[on_platform]);
    let (mut now, mut orders) = (Duration::ZERO, 0);

    // The first round finds how much memory it takes. It also shows that the counter sees the grid's.
    let cold = counted(|| round(&mut grid, &mut now, &mut orders));
    assert!(
        cold > 0,
        "the counter does not see what the implementation allocates"
    );
    // The events are kept in a ring that grows to its full length first.
    while orders < 3 * EVENT_CAPACITY {
        round(&mut grid, &mut now, &mut orders);
    }
    let before = orders;
    let warm = counted(|| round(&mut grid, &mut now, &mut orders));
    assert!(orders - before > 500, "{} orders", orders - before);
    assert_eq!(
        warm,
        0,
        "a warm grid allocated in {} orders",
        orders - before
    );
}
