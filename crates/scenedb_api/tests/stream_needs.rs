//! The spatial streaming grid under a memory limit, and what bodies need of it.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use scenedb_api::stream::*;

mod stream_host;
use stream_host::*;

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
fn a_limit_that_falls_twice_at_once_is_kept() {
    let mut host = Host::with(&row(2..4));
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(20));
    host.look_from([5.0; 3]);
    host.settle();
    assert_eq!(host.places(), [2, 3]);
    // Both leave for the first limit, and the source wants them again after the second one.
    host.grid.set_channel(SCENERY, limited(5));
    host.grid.set_channel(SCENERY, limited(0));
    host.settle();
    assert!(host.places().is_empty(), "{:?}", host.places());
    assert_eq!(host.grid.memory(SCENERY), 0);
}

#[test]
fn what_was_on_its_way_in_leaves_for_a_limit_that_fell() {
    let mut host = Host::with(&row(2..3));
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(20));
    host.look_from([5.0; 3]);
    host.step(1);
    let order = host.grid.next(host.now).unwrap();
    assert!(matches!(order, Order::Activate(_)), "{order:?}");
    host.grid.set_channel(SCENERY, limited(0));
    let outcome = host.carry_out(order);
    host.grid.report(order, outcome, Duration::ZERO);
    host.settle();
    assert!(host.places().is_empty(), "{:?}", host.places());
    assert_eq!(host.grid.memory(SCENERY), 0);
}

#[test]
fn a_chunk_that_takes_more_in_the_world_does_not_come_and_go() {
    // The source is inside the first one, and near the second.
    for place in [0, 2] {
        let mut host = Host::with(&row(place..place + 1));
        (host.bytes, host.ready_bytes) = (10, Some(5));
        host.grid.set_channel(SCENERY, limited(7));
        host.look_from([5.0; 3]);
        host.settle();
        assert!(host.places().is_empty(), "{place}");
        assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
        // It came once, as nobody could know, and is not tried again.
        assert_eq!(host.orders.len(), 4, "{:?}", host.orders);
        host.look_from([6.0, 5.0, 5.0]);
        host.settle();
        assert_eq!(host.orders.len(), 4, "{:?}", host.orders);

        // Its content is smaller now: nobody knows before it is added again.
        host.bytes = 6;
        host.settle();
        assert!(host.places().is_empty(), "{place}");
        host.grid.add_chunks(&row(place..place + 1));
        host.settle();
        assert_eq!(host.places(), [place]);
        assert_eq!(host.grid.memory(SCENERY), 6);
    }
}

#[test]
fn a_chunk_of_unknown_size_is_tried_though_the_usual_one_does_not_fit() {
    let mut host = Host::with(&row(0..1));
    host.bytes = 10;
    host.grid.set_channel(SCENERY, limited(7));
    host.look_from([5.0; 3]);
    host.settle();
    assert!(host.places().is_empty(), "{:?}", host.places());
    host.bytes = 6;
    host.grid.add_chunks(&row(0..1));
    host.settle();
    assert_eq!(host.places(), [0]);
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
    assert_eq!(host.grid.area(SourceKey(0)), Area::Ready);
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
        assert!(host.places().is_empty(), "{:?}", host.places());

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
    let far = |x: i64| chunk([1_000 + x, 0, 0]);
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
