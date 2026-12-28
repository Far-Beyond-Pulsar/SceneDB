//! The records of what play changed, through the grid's public API: listing them, handing them over, versions that
//! outlast a crash, and the limit on their memory.

use std::collections::BTreeMap;
use std::sync::Arc;

use scenedb_api::stream::*;

const LEVEL: FrameKey = FrameKey(1);
const SHIP: FrameKey = FrameKey(2);
const EVERYWHERE: Box3 = Box3 {
    min: [f64::NEG_INFINITY; 3],
    max: [f64::INFINITY; 3],
};

/// Cells of 10 m.
fn grid() -> StreamGrid {
    let mut grid = StreamGrid::new();
    let config = ChannelConfig {
        cell_size: 10.0,
        ..Default::default()
    };
    grid.set_channel(Channel(0), config);
    grid
}

fn id(frame: FrameKey, x: i64) -> ChunkId {
    ChunkId {
        frame,
        place: [x, 0, 0],
        ..Default::default()
    }
}

fn record(version: u64, text: &str) -> ChunkRecord {
    ChunkRecord {
        baseline: 3,
        version,
        bytes: Arc::from(text.as_bytes()),
    }
}

/// From `min` to `max` along x.
fn along_x(min: f64, max: f64) -> Box3 {
    let mut within = EVERYWHERE;
    (within.min[0], within.max[0]) = (min, max);
    within
}

fn all(grid: &StreamGrid) -> BTreeMap<ChunkId, ChunkRecord> {
    let mut all = BTreeMap::new();
    grid.visit_records(&mut |chunk, record| {
        assert!(all.insert(chunk, record.clone()).is_none(), "told twice");
    });
    all
}

fn within(grid: &StreamGrid, frame: FrameKey, within: Box3) -> Vec<ChunkId> {
    let mut found = Vec::new();
    grid.visit_records_in(frame, within, &mut |chunk, record| {
        assert_eq!(grid.record(chunk), Some(record));
        found.push(chunk);
    });
    found.sort();
    found
}

/// What the records take, counted from nothing.
fn bytes_of(grid: &StreamGrid) -> u64 {
    let mut fresh = self::grid();
    for (chunk, record) in all(grid) {
        fresh.receive_record(chunk, record).unwrap();
    }
    fresh.record_bytes()
}

#[test]
fn the_list_is_complete_after_every_change() {
    let mut grid = grid();
    assert_eq!((all(&grid).len(), grid.record_bytes()), (0, 0));

    grid.put_record(id(LEVEL, 0), record(1, "a")).unwrap();
    // The same place of another frame, layer, channel or size is another chunk.
    let others = [
        id(SHIP, 0),
        ChunkId {
            tag: Tag(1),
            ..id(LEVEL, 0)
        },
        ChunkId {
            channel: Channel(1),
            ..id(LEVEL, 0)
        },
        ChunkId {
            size: 1,
            ..id(LEVEL, 0)
        },
    ];
    for chunk in others {
        grid.receive_record(chunk, record(7, "copy")).unwrap();
    }
    grid.put_record(id(LEVEL, 0), record(1, "longer")).unwrap();
    let mut expected: BTreeMap<_, _> = others.map(|chunk| (chunk, record(7, "copy"))).into();
    expected.insert(id(LEVEL, 0), record(2, "longer"));
    assert_eq!(all(&grid), expected);
    assert_eq!(grid.record_bytes(), bytes_of(&grid));

    // One that is refused changes nothing.
    assert_eq!(
        grid.receive_record(id(SHIP, 0), record(7, "late")),
        Err(RecordRefused::NotNewer)
    );
    assert_eq!(all(&grid), expected);

    grid.take_record(id(LEVEL, 0)).unwrap();
    expected.remove(&id(LEVEL, 0));
    assert_eq!(all(&grid), expected);
    assert_eq!(grid.record_bytes(), bytes_of(&grid));

    // A layer that keeps nothing.
    grid.set_tag(Tag(1), ChunkState::Out, Keep::Nothing);
    expected.remove(&others[1]);
    assert_eq!(all(&grid), expected);
    assert_eq!(grid.record_bytes(), bytes_of(&grid));

    grid.drop_records(LEVEL, EVERYWHERE);
    grid.drop_records(SHIP, EVERYWHERE);
    assert_eq!((all(&grid).len(), grid.record_bytes()), (0, 0));
}

#[test]
fn a_region_is_listed_and_dropped_as_the_right_to_change_it_is_given() {
    let mut grid = grid();
    for x in -3..3 {
        grid.put_record(id(LEVEL, x), record(1, "level")).unwrap();
        grid.put_record(id(SHIP, x), record(1, "ship")).unwrap();
    }
    // The centre of cell 0 is on the lower edge, that of cell 2 on the upper one.
    let region = along_x(5.0, 25.0);
    grid.set_authority(LEVEL, EVERYWHERE, false);
    grid.set_authority(LEVEL, region, true);
    let mine: Vec<ChunkId> = (-3..3)
        .map(|x| id(LEVEL, x))
        .filter(|chunk| grid.is_mine(*chunk))
        .collect();
    assert_eq!(mine, [id(LEVEL, 0), id(LEVEL, 1)]);
    assert_eq!(within(&grid, LEVEL, region), mine);

    assert_eq!(grid.drop_records(LEVEL, region), 2);
    assert!(within(&grid, LEVEL, region).is_empty());
    assert_eq!(within(&grid, LEVEL, EVERYWHERE).len(), 4);
    assert_eq!(within(&grid, SHIP, EVERYWHERE).len(), 6);
    assert_eq!(grid.record_bytes(), bytes_of(&grid));
    // Whose they are is another matter.
    assert!(grid.is_mine(id(LEVEL, 0)) && !grid.is_mine(id(LEVEL, 2)));

    let no_box = along_x(f64::NAN, 25.0);
    assert_eq!(grid.drop_records(SHIP, no_box), 0);
    assert!(within(&grid, SHIP, no_box).is_empty());
}

#[test]
fn a_fixed_chunk_is_in_the_region_with_the_origin() {
    let mut grid = grid();
    let fixed = ChunkId {
        size: ChunkId::FIXED,
        ..id(LEVEL, 1_000)
    };
    grid.put_record(fixed, record(1, "everywhere")).unwrap();
    assert_eq!(within(&grid, LEVEL, along_x(0.0, 1.0)), [fixed]);
    assert_eq!(grid.drop_records(LEVEL, along_x(1.0, f64::INFINITY)), 0);
    assert_eq!(grid.drop_records(LEVEL, along_x(0.0, 1.0)), 1);
}

/// Send what `from` has of `region`, and give how many were news.
fn send(from: &StreamGrid, to: &mut StreamGrid, region: Box3) -> usize {
    let mut news = 0;
    from.visit_records_in(LEVEL, region, &mut |chunk, record| {
        news += usize::from(to.receive_record(chunk, record.clone()).is_ok());
    });
    news
}

/// A neighbour that saw everything the old owner said takes what the new one says.
#[test]
fn a_region_is_handed_over_and_versions_go_on() {
    let region = along_x(0.0, 100.0);
    let [mut old, mut new, mut neighbour] = [grid(), grid(), grid()];
    new.set_authority(LEVEL, EVERYWHERE, false);
    neighbour.set_authority(LEVEL, EVERYWHERE, false);
    let first = ChunkRecord::first_version(3);
    for x in 0..3 {
        old.put_record(id(LEVEL, x), record(first, "a")).unwrap();
    }
    assert_eq!(send(&old, &mut new, region), 3);
    // One changes while the copies are on their way.
    old.put_record(id(LEVEL, 1), record(first, "b")).unwrap();
    old.set_authority(LEVEL, region, false);
    assert_eq!(
        old.put_record(id(LEVEL, 1), record(first, "too late")),
        Err(RecordRefused::NotMine)
    );
    assert_eq!(send(&old, &mut new, region), 1);
    send(&old, &mut neighbour, region);

    // The new owner's own epoch is lower: its versions go on from the old one's.
    new.set_authority(LEVEL, region, true);
    let own = record(ChunkRecord::first_version(1), "c");
    new.put_record(id(LEVEL, 1), own).unwrap();
    assert_eq!(send(&new, &mut neighbour, region), 1);
    assert_eq!(send(&new, &mut old, region), 1);
    for grid in [&old, &new, &neighbour] {
        assert_eq!(grid.record(id(LEVEL, 1)), Some(&record(first + 2, "c")));
    }
}

/// It lost its latest changes, and others have them.
#[test]
fn who_comes_back_with_a_new_epoch_is_heard() {
    let [mut before, mut other] = [grid(), grid()];
    other.set_authority(LEVEL, EVERYWHERE, false);
    let first = ChunkRecord::first_version(1);
    before.put_record(id(LEVEL, 0), record(first, "a")).unwrap();
    let stored = before.record(id(LEVEL, 0)).unwrap().clone();
    for _ in 0..1_000 {
        before.put_record(id(LEVEL, 0), record(first, "b")).unwrap();
    }
    send(&before, &mut other, EVERYWHERE);

    let mut after = grid();
    after.put_record(id(LEVEL, 0), stored.clone()).unwrap();
    assert_eq!(after.record(id(LEVEL, 0)), Some(&stored), "as it was kept");
    let next = ChunkRecord::first_version(stored.epoch() + 1);
    after.put_record(id(LEVEL, 0), record(next, "c")).unwrap();
    assert_eq!(send(&after, &mut other, EVERYWHERE), 1);
    assert_eq!(other.record(id(LEVEL, 0)), Some(&record(next, "c")));
}

#[test]
fn an_epoch_is_above_every_count_of_the_one_before() {
    let last_of = |epoch| ChunkRecord::first_version(epoch + 1) - 1;
    for epoch in [0, 1, 77, ChunkRecord::LAST_EPOCH - 1] {
        assert_eq!(record(last_of(epoch), "").epoch(), epoch);
        assert_eq!(record(ChunkRecord::first_version(epoch), "").epoch(), epoch);
    }
    // There is none after the last one, and it does not begin again at 0.
    let last = ChunkRecord::first_version(ChunkRecord::LAST_EPOCH);
    assert_eq!(ChunkRecord::first_version(u32::MAX), last);
}

#[test]
fn a_record_that_does_not_fit_is_refused_and_none_is_lost() {
    let mut grid = grid();
    let text = |length: usize| "x".repeat(length);
    grid.put_record(id(LEVEL, 0), record(1, &text(100)))
        .unwrap();
    let one = grid.record_bytes();
    assert!(one > 100, "its place in the list counts");
    grid.set_record_limit(2 * one);
    grid.receive_record(id(LEVEL, 1), record(1, &text(100)))
        .unwrap();
    let before = all(&grid);

    // A new one, even without content, and larger ones in place of both.
    let full = Err(RecordRefused::Full);
    assert_eq!(grid.put_record(id(LEVEL, 2), record(1, "")), full);
    assert_eq!(grid.receive_record(id(LEVEL, 2), record(1, "")), full);
    let larger = record(9, &text(101));
    assert_eq!(grid.put_record(id(LEVEL, 0), larger.clone()), full);
    assert_eq!(grid.receive_record(id(LEVEL, 1), larger.clone()), full);
    assert_eq!(all(&grid), before);
    assert_eq!(grid.record_bytes(), 2 * one);

    // A limit below what is there drops nothing, and what takes no more is kept.
    grid.set_record_limit(0);
    assert_eq!(all(&grid), before);
    grid.put_record(id(LEVEL, 0), record(1, &text(100)))
        .unwrap();
    grid.receive_record(id(LEVEL, 1), record(2, &text(50)))
        .unwrap();
    assert_eq!(grid.record_bytes(), 2 * one - 50);

    // Room is what has gone.
    grid.set_record_limit(2 * one);
    grid.take_record(id(LEVEL, 1)).unwrap();
    grid.put_record(id(LEVEL, 2), record(1, &text(100)))
        .unwrap();
    assert_eq!(grid.put_record(id(LEVEL, 0), larger), full);
    grid.drop_records(LEVEL, along_x(20.0, 30.0));
    grid.put_record(id(LEVEL, 0), record(1, &text(101)))
        .unwrap();
}
