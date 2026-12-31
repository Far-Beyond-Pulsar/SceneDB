//! How it stands with each chunk, as a debug view is told.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use scenedb_api::stream::*;

mod stream_host;
use stream_host::*;

/// By place along x. Each chunk is told of once.
fn reports(host: &Host) -> BTreeMap<i64, ChunkReport> {
    let mut all = BTreeMap::new();
    host.grid.visit_reports(&mut |report| {
        let before = all.insert(report.chunk.place[0], report);
        assert_eq!(before, None, "told twice");
    });
    all
}

fn places(all: &BTreeMap<i64, ChunkReport>, is: impl Fn(&ChunkReport) -> bool) -> Vec<i64> {
    let found = all.iter().filter(|(_, report)| is(report));
    found.map(|(place, _)| *place).collect()
}

#[test]
fn a_chunk_is_told_of_from_when_it_is_wanted_until_it_is_out() {
    let mut host = Host::with(&row(0..100));
    host.bytes = 7;
    host.look_from([4.0, 5.0, 5.0]);
    assert!(reports(&host).is_empty(), "nothing was looked at yet");
    // One order a step: the rest waits, for as long as it is.
    host.step(1);
    host.step(1);
    let some = reports(&host);
    assert_eq!(some.keys().copied().collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert!(some
        .values()
        .all(|it| it.holder == Holder::Source(SourceKey(0)) && !it.failed));
    let out = places(&some, |it| it.state == ChunkState::Out);
    assert!(!out.is_empty() && out.len() < 4, "{some:?}");
    for place in out {
        assert_eq!(some[&place].since, Duration::from_millis(100), "{place}");
        assert_eq!(some[&place].bytes, 0);
    }
    host.settle();
    let all = reports(&host);
    assert_eq!(all.keys().copied().collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert!(all
        .values()
        .all(|it| it.state == ChunkState::Active && it.bytes == 7 && !it.ordered));

    // What is left behind has nobody, and what comes waits anew.
    host.look_from([505.0, 5.0, 5.0]);
    host.step(1);
    let both = reports(&host);
    assert_eq!(
        places(&both, |it| it.holder == Holder::Nobody),
        [0, 1, 2, 3]
    );
    assert_eq!(both[&51].since, Duration::ZERO);
    host.settle();
    let there = reports(&host);
    assert_eq!(
        there.keys().copied().collect::<BTreeSet<_>>(),
        host.places().into_iter().collect()
    );

    // Back again: it waits from now on, not from when it was wanted first.
    host.look_from([4.0, 5.0, 5.0]);
    host.step(1);
    assert_eq!(reports(&host)[&3].since, Duration::ZERO);
}

#[test]
fn it_says_whom_a_chunk_is_for() {
    let mut chunks = row(0..10);
    chunks[1] = solid(chunks[1]);
    let mut fixed = chunk([0, 0, 0]);
    fixed.id.size = ChunkId::FIXED;
    // Told apart from the others by its place, which a fixed chunk may have.
    fixed.id.place = [77, 0, 0];
    chunks.push(fixed);
    let mut host = Host::with(&chunks);
    host.look_from([4.0, 5.0, 5.0]);
    let near = at(LEVEL, [45.0, 5.0, 5.0]);
    host.grid.set_source(SourceKey(8), Some(near));
    host.grid.set_bodies(&[Body {
        frame: LEVEL,
        position: [15.0, 5.0, 5.0],
        velocity: [0.0; 3],
        radius: 1.0,
    }]);
    host.settle();
    let all = reports(&host);
    assert_eq!(all[&77].holder, Holder::Fixed);
    assert_eq!(all[&1].holder, Holder::Body);
    assert_eq!(all[&0].holder, Holder::Source(SourceKey(0)));
    // Both see it: the nearer one counts.
    assert_eq!(all[&3].holder, Holder::Source(SourceKey(8)));
}

#[test]
fn it_says_what_is_being_read_what_failed_and_what_is_held_back() {
    let mut chunks = row(0..4);
    chunks[2].id.tag = Tag(5);
    let mut host = Host::with(&chunks);
    host.fails.insert(chunks[1].id);
    host.grid.set_tag(Tag(5), ChunkState::Out, Keep::Changes);
    host.look_from([4.0, 5.0, 5.0]);
    let order = host.grid.next(host.now).unwrap();
    let read = id_of(order).place[0];
    let all = reports(&host);
    assert_eq!(places(&all, |it| it.ordered), [read]);
    assert!(!all.contains_key(&2), "its tag keeps it out: nobody waits");
    let outcome = host.carry_out(order);
    host.grid.report(order, outcome, Duration::ZERO);
    host.settle();
    assert_eq!(places(&reports(&host), |it| it.failed), [1]);
}
