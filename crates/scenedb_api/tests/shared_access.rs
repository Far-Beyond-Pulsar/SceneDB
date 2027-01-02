//! Shared-reference component access (`World::write_shared` / `update_shared`
//! / `read_shared`): torn reads, journal ordering, and structural changes
//! racing with shared writes. Stress tests: they run real threads for a fixed
//! number of operations (no timing assumptions), so a failure is a real
//! interleaving that happened.

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::{ChangeRead, Entity, SharedCell, SharedMiss, SharedPlain, SharedWorld, World};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// A loop's length: far shorter under Miri, which interprets every access.
fn runs(full: u32) -> u32 {
    if cfg!(miri) {
        (full / 2000).max(8)
    } else {
        full
    }
}

/// Miri cannot load a library while running: the implementations are linked in for that run. The
/// nightly Miri job names them as dev-dependencies.
fn link() {
    #[cfg(miri)]
    {
        static LINK: std::sync::Once = std::sync::Once::new();
        LINK.call_once(|| {
            scenedb_impl::install_static();
            profiling::boundary::install(profiling_impl::profiling_impl_api());
        });
    }
}
use std::thread;

/// Eight words that a writer always sets equal: any reader that sees them
/// different has seen a torn value.
#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
struct Eight([u32; 8]);
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: one `u32` array.
unsafe impl SharedPlain for Eight {}
/// The component holding an [`Eight`].
type E = SharedCell<Eight>;

impl Eight {
    fn all(v: u32) -> Self {
        Eight([v; 8])
    }
    fn consistent(&self) -> bool {
        self.0.iter().all(|w| *w == self.0[0])
    }
}

#[derive(Clone, Copy)]
struct Other(u64);

fn world_with(n: usize) -> (World, Vec<Entity>) {
    let mut w = World::new();
    let es = (0..n)
        .map(|_| {
            let e = w.spawn();
            w.insert(e, E::new(Eight::all(0)));
            e
        })
        .collect();
    (w, es)
}

#[test]
fn readers_never_see_a_torn_value() {
    link();
    let (w, es) = world_with(1);
    let w = Arc::new(SharedWorld::new(w));
    let stop = Arc::new(AtomicBool::new(false));
    let e = es[0];
    let writers: Vec<_> = (0..4u32)
        .map(|t| {
            let w = w.clone();
            thread::spawn(move || {
                for i in 0..runs(200_000) {
                    let g = w.shared();
                    g.write::<E>(e, Eight::all(t * 1_000_000 + i)).unwrap();
                }
            })
        })
        .collect();
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let (w, stop) = (w.clone(), stop.clone());
            thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let g = w.shared();
                    let v = g.read::<E>(e).unwrap();
                    assert!(v.consistent(), "torn read: {v:?}");
                    n += 1;
                }
                n
            })
        })
        .collect();
    for h in writers {
        h.join().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    let reads: u64 = readers.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(reads > 0);
}

#[test]
fn updates_from_many_threads_are_atomic() {
    link();
    let (w, es) = world_with(1);
    let w = Arc::new(SharedWorld::new(w));
    let e = es[0];
    let hs: Vec<_> = (0..4)
        .map(|_| {
            let w = w.clone();
            thread::spawn(move || {
                for _ in 0..runs(50_000) {
                    let g = w.shared();
                    g.update::<E>(e, |v| *v = Eight::all(v.0[0] + 1)).unwrap();
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(w.shared().read::<E>(e).unwrap(), Eight::all(4 * runs(50_000)));
}

#[test]
fn misses_are_reported_and_a_plain_get_sees_the_write() {
    link();
    let (mut w, es) = world_with(1);
    w.shared_view().write::<E>(es[0], Eight::all(7)).unwrap();
    // Under `&mut World` (exclusive with shared writers) a plain read is fine.
    assert_eq!(w.get::<E>(es[0]).map(SharedCell::load), Some(Eight::all(7)));
    assert_eq!(w.shared_view().read::<SharedCell<u32x4>>(es[0]), Err(SharedMiss::Missing));
    let dead = w.spawn();
    w.despawn(dead);
    assert_eq!(w.shared_view().write::<E>(dead, Eight::all(1)), Err(SharedMiss::Dead));
}

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(C)]
struct u32x4([u32; 4]);
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: one `u32` array.
unsafe impl SharedPlain for u32x4 {}

#[test]
fn journal_has_one_entry_per_write_and_never_runs_ahead_of_the_value() {
    link();
    const ENTITIES: usize = 8;
    const WRITES: u32 = if cfg!(miri) { 8 } else { 400 }; // even if every writer shares one lane, ENTITIES x WRITES fits in it
    let (w, es) = world_with(ENTITIES);
    let mut cursor = w.open_change_cursor::<E>();
    let w = Arc::new(SharedWorld::new(w));
    let es = Arc::new(es);
    // One writer per entity, writing 1, 2, 3, ...: the k-th journal entry for
    // an entity is pushed after the value k is published.
    let writers: Vec<_> = (0..ENTITIES)
        .map(|i| {
            let (w, es) = (w.clone(), es.clone());
            thread::spawn(move || {
                for k in 1..=WRITES {
                    let g = w.shared();
                    g.write::<E>(es[i], Eight::all(k)).unwrap();
                }
            })
        })
        .collect();
    let mut seen = vec![0u32; ENTITIES];
    let mut out = Vec::new();
    let mut total = 0usize;
    let mut drain = |total: &mut usize| {
        out.clear();
        let g = w.shared();
        assert_eq!(g.read_changes(&mut cursor, &mut out), ChangeRead::Complete);
        for c in &out {
            let i = es.iter().position(|e| *e == c.entity).unwrap();
            seen[i] += 1;
            let v = g.read::<E>(c.entity).unwrap();
            assert!(v.consistent());
            assert!(v.0[0] >= seen[i], "value {} behind journal count {}", v.0[0], seen[i]);
        }
        *total += out.len();
    };
    // Ends when the writers do (a lost entry or a panicked writer fails the final
    // assertion instead of hanging this loop).
    while writers.iter().any(|h| !h.is_finished()) {
        drain(&mut total);
        thread::yield_now();
    }
    for h in writers {
        h.join().unwrap();
    }
    drain(&mut total);
    assert_eq!(total, ENTITIES * WRITES as usize, "exactly one journal entry per write");
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn structural_changes_racing_shared_writes_lose_nothing() {
    link();
    const N: usize = if cfg!(miri) { 16 } else { 64 };
    const WRITES: u32 = if cfg!(miri) { 8 } else { 20_000 };
    let (w, es) = world_with(N);
    let w = Arc::new(SharedWorld::new(w));
    let es = Arc::new(es);
    let done = Arc::new(AtomicBool::new(false));

    // Structural thread: under the write lock, move rows between archetypes
    // (add/remove a second component) and grow the columns by spawning.
    let structural = {
        let (w, es, done) = (w.clone(), es.clone(), done.clone());
        thread::spawn(move || {
            let mut round = 0u64;
            while !done.load(Ordering::Relaxed) {
                let mut g = w.exclusive();
                for (i, e) in es.iter().enumerate() {
                    if (round + i as u64) % 3 == 0 {
                        g.insert(*e, Other(round));
                    } else if g.get::<Other>(*e).is_some() {
                        g.remove::<Other>(*e);
                    }
                }
                for _ in 0..16 {
                    let x = g.spawn();
                    g.insert(x, E::new(Eight::all(0)));
                }
                round += 1;
                drop(g);
                thread::yield_now();
            }
            round
        })
    };

    // One writer thread per 8 entities; each entity gets 1..=WRITES.
    let writers: Vec<_> = (0..N / 8)
        .map(|t| {
            let (w, es) = (w.clone(), es.clone());
            thread::spawn(move || {
                for k in 1..=WRITES {
                    for j in 0..8 {
                        let g = w.shared();
                        let v = Eight::all(k);
                        g.write::<E>(es[t * 8 + j], v).unwrap();
                        let back = g.read::<E>(es[t * 8 + j]).unwrap();
                        assert!(back.consistent() && back.0[0] >= k);
                    }
                }
            })
        })
        .collect();
    for h in writers {
        h.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    let rounds = structural.join().unwrap();
    assert!(rounds > 0, "the structural thread never got the write lock");
    let g = w.shared();
    for e in es.iter() {
        assert_eq!(g.read::<E>(*e).unwrap(), Eight::all(WRITES), "a write was lost across a move");
    }
}

#[test]
fn subscribers_are_handed_the_value_just_written() {
    link();
    use std::sync::atomic::AtomicU32;
    let (mut w, es) = world_with(1);
    let hits = Arc::new(AtomicU32::new(0));
    let h = hits.clone();
    w.subscribe_object(es[0], move |_, ev| {
        if let pulsar_scenedb::ObjectEvent::Changed(c) = ev {
            let v = c.value.unwrap().downcast_ref::<E>().unwrap().load();
            assert!(v.consistent());
            h.fetch_add(1, Ordering::Relaxed);
        }
    });
    let w = Arc::new(SharedWorld::new(w));
    let hs: Vec<_> = (0..2u32)
        .map(|t| {
            let w = w.clone();
            let e = es[0];
            thread::spawn(move || {
                for i in 0..runs(5_000) {
                    let g = w.shared();
                    g.write::<E>(e, Eight::all(t * 100_000 + i)).unwrap();
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(hits.load(Ordering::Relaxed), 2 * runs(5_000));
}

// ---- ordering against structural/exclusive writes ----------------------------

#[test]
fn journal_order_is_exact_across_shared_and_exclusive_writes() {
    link();
    let (w, es) = world_with(1);
    let mut cursor = w.open_change_cursor::<E>();
    let w = SharedWorld::new(w);
    // shared write, then an exclusive remove: the journal must read Mutated, Removed.
    w.shared().write::<E>(es[0], Eight::all(1)).unwrap();
    w.exclusive().remove::<E>(es[0]);
    let mut out = Vec::new();
    assert_eq!(w.shared().read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    let kinds: Vec<_> = out.iter().map(|c| c.kind).collect();
    use pulsar_scenedb::ComponentChangeKind::*;
    assert_eq!(kinds, [Mutated, Removed]);
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn a_backlog_the_staging_lanes_cannot_hold_is_reported_as_overflow_never_silently_dropped() {
    link();
    // One thread uses one lane: more writes than a lane holds, with no read in between.
    let (w, es) = world_with(1);
    let mut cursor = w.open_change_cursor::<E>();
    let w = SharedWorld::new(w);
    let lane = pulsar_scenedb::change_journal::StagedChanges::LANE_CAPACITY as u32;
    for k in 0..lane * 2 {
        w.shared().write::<E>(es[0], Eight::all(k)).unwrap();
    }
    let mut out = Vec::new();
    assert_eq!(
        w.shared().read_changes(&mut cursor, &mut out),
        ChangeRead::Overflowed,
        "records were dropped: the reader must be told to rescan"
    );
    // After the rescan the cursor follows exactly again.
    w.shared().write::<E>(es[0], Eight::all(1)).unwrap();
    out.clear();
    assert_eq!(w.shared().read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    assert_eq!(out.len(), 1);
}

#[test]
#[cfg_attr(miri, ignore = "too slow under Miri")]
fn a_backlog_within_one_lane_is_read_whole_and_in_order() {
    link();
    let (w, es) = world_with(1);
    let mut cursor = w.open_change_cursor::<E>();
    let w = SharedWorld::new(w);
    let n = pulsar_scenedb::change_journal::StagedChanges::LANE_CAPACITY as u32 / 2;
    for k in 0..n {
        w.shared().write::<E>(es[0], Eight::all(k)).unwrap();
    }
    let mut out = Vec::new();
    assert_eq!(w.shared().read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    assert_eq!(out.len(), n as usize);
}

// ---- values that are not whole words ---------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
struct Odd([u8; 7]);
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: one byte array.
unsafe impl SharedPlain for Odd {}

#[test]
fn odd_sized_values_are_never_torn() {
    link();
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, SharedCell::new(Odd([0; 7])));
    let w = Arc::new(SharedWorld::new(w));
    let stop = Arc::new(AtomicBool::new(false));
    let writers: Vec<_> = (1..=3u8)
        .map(|t| {
            let w = w.clone();
            thread::spawn(move || {
                for i in 0..runs(100_000) {
                    w.shared().write::<SharedCell<Odd>>(e, Odd([t.wrapping_add(i as u8); 7])).unwrap();
                }
            })
        })
        .collect();
    let reader = {
        let (w, stop) = (w.clone(), stop.clone());
        thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let v = w.shared().read::<SharedCell<Odd>>(e).unwrap();
                assert!(v.0.iter().all(|b| *b == v.0[0]), "torn: {v:?}");
            }
        })
    };
    for h in writers {
        h.join().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    reader.join().unwrap();
}

// ---- the renderer is not starved ---------------------------------------------

#[test]
#[cfg_attr(miri, ignore = "asserts wall-clock times")]
fn exclusive_access_is_not_starved_by_saturating_writers() {
    link();
    let (w, es) = world_with(8);
    let w = Arc::new(SharedWorld::new(w));
    let stop = Arc::new(AtomicBool::new(false));
    let writers: Vec<_> = (0..8)
        .map(|i| {
            let (w, stop, e) = (w.clone(), stop.clone(), es[i]);
            thread::spawn(move || {
                let mut k = 0u32;
                while !stop.load(Ordering::Relaxed) {
                    k += 1;
                    w.shared().write::<E>(e, Eight::all(k)).unwrap();
                }
            })
        })
        .collect();
    let start = std::time::Instant::now();
    let mut worst = std::time::Duration::ZERO;
    for _ in 0..500 {
        let t = std::time::Instant::now();
        let g = w.exclusive();
        worst = worst.max(t.elapsed());
        assert!(es.iter().all(|e| g.get::<E>(*e).unwrap().load().consistent()));
        drop(g);
        thread::sleep(std::time::Duration::from_micros(50));
    }
    stop.store(true, Ordering::Relaxed);
    for h in writers {
        h.join().unwrap();
    }
    assert!(start.elapsed() < std::time::Duration::from_secs(10), "exclusive access starved");
    assert!(worst < std::time::Duration::from_millis(50), "worst wait {worst:?}");
}

#[test]
fn a_despawned_entitys_row_is_dead_even_with_its_old_generation() {
    link();
    // A despawn frees the slot but leaves its old archetype and row until reused: an entity
    // value rebuilt from the dead entity's index and the slot's *new* generation must not
    // reach whatever now lives in that row.
    let (mut w, es) = world_with(2);
    let (a, b) = (es[0], es[1]);
    w.shared_view().write::<E>(b, Eight::all(7)).unwrap();
    w.despawn(a); // b swap-moves into a's old row; a's slot keeps its stale archetype and row
    let forged = Entity(((a.generation() as u64 + 1) << 32) | a.index() as u64);
    let v = w.shared_view();
    assert_eq!(v.read::<E>(a), Err(SharedMiss::Dead));
    assert_eq!(v.read::<E>(forged), Err(SharedMiss::Dead));
    assert_eq!(v.write::<E>(forged, Eight::all(9)), Err(SharedMiss::Dead));
    assert_eq!(v.read::<E>(b), Ok(Eight::all(7)));
}

#[test]
fn a_panicking_update_does_not_wedge_the_row() {
    link();
    let (w, es) = world_with(1);
    let w = Arc::new(SharedWorld::new(w));
    let e = es[0];
    let w2 = w.clone();
    let r = thread::spawn(move || {
        let _ = w2.shared().update::<E>(e, |_| panic!("closure failed"));
    })
    .join();
    assert!(r.is_err());
    // The stripe was released (value unchanged): reading and writing still work.
    assert_eq!(w.shared().read::<E>(e), Ok(Eight::all(0)));
    w.shared().write::<E>(e, Eight::all(3)).unwrap();
    assert_eq!(w.shared().read::<E>(e), Ok(Eight::all(3)));
    drop(w.exclusive());
}

#[test]
#[cfg_attr(miri, ignore = "leaves the pool's threads running, which Miri reports")]
fn par_for_each_visits_every_row_once_across_archetypes() {
    link();
    #[derive(Clone, Copy)]
    struct A(u32);
    #[derive(Clone, Copy)]
    struct B(u32);
    let mut w = World::new();
    let mut n = 0;
    for i in 0..runs(40_000) {
        let e = w.spawn();
        w.insert(e, A(i));
        if i % 3 == 0 {
            w.insert(e, B(0)); // a second archetype
        }
        n += 1;
    }
    w.par_for_each::<&mut A>(4, |a| a.0 += 1);
    let mut seen = 0u64;
    let mut sum = 0u64;
    for a in w.query_items::<&A>() {
        seen += 1;
        sum += a.0 as u64;
    }
    assert_eq!(seen, n);
    assert_eq!(sum, (0..u64::from(runs(40_000))).map(|i| i + 1).sum::<u64>(), "every row incremented exactly once");
    let mut bs = 0;
    w.par_for_each::<(&mut A, &B)>(0, |(a, _)| {
        a.0 += 1;
    });
    for (_, (_, _)) in w.query::<(&A, &B)>() {
        bs += 1;
    }
    assert_eq!(bs, 13_334);
}

// ---- coalesced cursors ------------------------------------------------------

#[test]
fn a_coalesced_cursor_sees_one_record_per_entity_however_many_writes() {
    link();
    let (w, es) = world_with(3);
    let mut cursor = w.open_change_cursor_coalesced::<E>();
    let w = SharedWorld::new(w);
    for k in 0..runs(1_000) {
        for e in &es {
            w.shared().write::<E>(*e, Eight::all(k)).unwrap();
        }
    }
    let mut out = Vec::new();
    assert_eq!(w.shared().read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    let mut seen: Vec<_> = out.iter().map(|c| c.entity).collect();
    seen.sort_by_key(|e| e.0);
    assert_eq!(seen.len(), 3, "one record per entity");
    for e in &es {
        assert!(seen.contains(e));
    }
    // Nothing new: nothing delivered.
    out.clear();
    w.shared().read_changes(&mut cursor, &mut out);
    assert!(out.is_empty());
    // A write after the read marks it again.
    w.shared().write::<E>(es[1], Eight::all(7)).unwrap();
    w.shared().read_changes(&mut cursor, &mut out);
    assert_eq!(out.iter().map(|c| c.entity).collect::<Vec<_>>(), [es[1]]);
}

#[test]
fn a_coalesced_cursor_keeps_insert_and_remove_in_order() {
    link();
    let (w, es) = world_with(1);
    let mut cursor = w.open_change_cursor_coalesced::<E>();
    let w = SharedWorld::new(w);
    w.shared().write::<E>(es[0], Eight::all(1)).unwrap();
    w.exclusive().remove::<E>(es[0]);
    let mut out = Vec::new();
    assert_eq!(w.shared().read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    use pulsar_scenedb::ComponentChangeKind::*;
    assert_eq!(out.iter().map(|c| c.kind).collect::<Vec<_>>(), [Mutated, Removed]);
}

#[test]
fn a_coalesced_cursor_never_misses_the_last_write_under_load() {
    link();
    const ENTITIES: usize = 16;
    let (w, es) = world_with(ENTITIES);
    let mut cursor = w.open_change_cursor_coalesced::<E>();
    let w = Arc::new(SharedWorld::new(w));
    let es = Arc::new(es);
    let writers: Vec<_> = (0..ENTITIES)
        .map(|i| {
            let (w, es) = (w.clone(), es.clone());
            thread::spawn(move || {
                for k in 1..=runs(20_000) {
                    w.shared().write::<E>(es[i], Eight::all(k)).unwrap();
                }
            })
        })
        .collect();
    // Whenever the reader is told an entity changed, the value it then reads is at least as new as every
    // value the reader has seen for it before; after the writers stop, a final read reports everything left.
    let mut last = vec![0u32; ENTITIES];
    let mut out = Vec::new();
    let mut step = |last: &mut Vec<u32>| {
        out.clear();
        let g = w.shared();
        assert_eq!(g.read_changes(&mut cursor, &mut out), ChangeRead::Complete);
        for c in &out {
            let i = es.iter().position(|e| *e == c.entity).unwrap();
            let v = g.read::<E>(c.entity).unwrap();
            assert!(v.consistent());
            assert!(v.0[0] >= last[i], "value went backwards");
            last[i] = v.0[0];
        }
    };
    while writers.iter().any(|h| !h.is_finished()) {
        step(&mut last);
        thread::yield_now();
    }
    for h in writers {
        h.join().unwrap();
    }
    step(&mut last);
    assert!(last.iter().all(|v| *v == runs(20_000)), "the final value of every entity was reported: {last:?}");
}

// ---- plain reads under `&World` while writers run -----------------------------

#[test]
fn get_queries_and_dyn_reads_are_whole_while_writers_run_under_the_same_world() {
    link();
    const ENTITIES: usize = 8;
    let (w, es) = world_with(ENTITIES);
    let cid = pulsar_scenedb::component::component_id::<E>();
    let w = Arc::new(std::sync::RwLock::new(w));
    let es = Arc::new(es);
    let stop = Arc::new(AtomicBool::new(false));
    let writers: Vec<_> = (0..4usize)
        .map(|t| {
            let (w, es) = (w.clone(), es.clone());
            thread::spawn(move || {
                for k in 1..=runs(50_000) {
                    let g = w.read().unwrap();
                    g.shared_view().write::<E>(es[(t + k as usize) % ENTITIES], Eight::all(k)).unwrap();
                }
            })
        })
        .collect();
    let reader = {
        let (w, es, stop) = (w.clone(), es.clone(), stop.clone());
        thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let g = w.read().unwrap();
                assert!(g.query_items::<&E>().all(|c| c.load().consistent()));
                for e in es.iter() {
                    assert!(g.get::<E>(*e).unwrap().load().consistent());
                    assert!(g.get_dyn(*e, cid).unwrap().downcast_ref::<E>().unwrap().load().consistent());
                }
            }
        })
    };
    for h in writers {
        h.join().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    reader.join().unwrap();
}

#[test]
fn exclusive_access_reads_and_writes_the_value_without_atomics() {
    link();
    let (mut w, es) = world_with(1);
    w.get_mut::<E>(es[0]).unwrap().get_mut().0 = [4; 8];
    for c in w.query_items_mut::<&mut E>() {
        c.get_mut().0[7] = 5;
    }
    assert_eq!(w.shared_view().read::<E>(es[0]).unwrap().0, [4, 4, 4, 4, 4, 4, 4, 5]);
}

// ---- named components --------------------------------------------------------

pulsar_scenedb::shared_component! {
    #[derive(Clone, Debug, Default, PartialEq)]
    struct Named(Eight);
}

impl Default for Eight {
    fn default() -> Self {
        Eight::all(0)
    }
}

#[test]
fn a_named_component_is_written_and_read_by_its_own_name() {
    link();
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, Named::default());
    let mut cursor = w.open_change_cursor_coalesced::<Named>();
    w.shared_view().write::<Named>(e, Eight::all(3)).unwrap();
    assert_eq!(w.get::<Named>(e).unwrap().load(), Eight::all(3));
    let mut out = Vec::new();
    assert_eq!(w.read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    assert_eq!(out.len(), 1);
}

// ---- the change tracker ------------------------------------------------------

#[test]
fn the_change_tracker_sees_every_shared_written_entity_once() {
    link();
    use pulsar_scenedb::replication::SharedChangeTracker;
    const ENTITIES: usize = if cfg!(miri) { 8 } else { 64 };
    let (mut w, es) = world_with(ENTITIES);
    let tracker = SharedChangeTracker::new();
    w.attach_change_tracker(tracker.clone());
    let w = Arc::new(SharedWorld::new(w));
    let es = Arc::new(es);
    let before = tracker.revision();
    let hs: Vec<_> = (0..4)
        .map(|_| {
            let (w, es) = (w.clone(), es.clone());
            thread::spawn(move || {
                for k in 0..runs(500) {
                    for e in es.iter() {
                        w.shared().write::<E>(*e, Eight::all(k)).unwrap();
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert!(tracker.revision() > before);
    let delta = tracker.drain_with_world(&w.exclusive());
    let mut seen: Vec<u64> = delta.component_deltas.iter().map(|d| d.entity.0).collect();
    seen.sort_unstable();
    let mut want: Vec<u64> = es.iter().map(|e| e.0).collect();
    want.sort_unstable();
    assert_eq!(seen, want);
    // Drained: nothing more, and a later write is seen again.
    assert!(tracker.drain_with_world(&w.exclusive()).component_deltas.is_empty());
    w.shared().write::<E>(es[0], Eight::all(1)).unwrap();
    assert_eq!(tracker.drain_with_world(&w.exclusive()).component_deltas.len(), 1);
}

/// An entity index reused while its dirty mark is still set must report the new entity.
#[test]
fn a_mark_left_by_a_despawned_entity_does_not_swallow_its_successors_write() {
    link();
    let (mut w, es) = world_with(1);
    let mut cursor = w.open_change_cursor_coalesced::<E>();
    w.shared_view().write::<E>(es[0], Eight::all(1)).unwrap();
    let pending = pulsar_scenedb::change_journal::StagedChanges::new();
    let cid = pulsar_scenedb::component::component_id::<E>();
    pending.watch_coalesced(cid);
    assert!(pending.mark_dirty(cid, es[0]));
    w.despawn(es[0]);
    let next = w.spawn();
    assert_eq!(next.index(), es[0].index(), "the index is reused");
    w.insert(next, E::new(Eight::all(0)));
    assert!(pending.mark_dirty(cid, next));
    let mut marked = Vec::new();
    pending.drain_dirty(|_, e| marked.push(e));
    assert_eq!(marked, [next]);
    w.shared_view().write::<E>(next, Eight::all(2)).unwrap();
    let mut out = Vec::new();
    assert_eq!(w.read_changes(&mut cursor, &mut out), ChangeRead::Complete);
    assert!(out.iter().any(|c| c.entity == next && c.kind == pulsar_scenedb::ComponentChangeKind::Mutated));
}

#[test]
fn a_batch_over_the_limit_writes_nothing() {
    link();
    let (w, es) = world_with(1);
    let items = vec![(es[0], Eight::all(9)); pulsar_scenedb::MAX_BATCH + 1];
    let v = w.shared_view();
    assert_eq!(v.write_batch::<E>(&items), Err(pulsar_scenedb::BatchTooLarge));
    assert_eq!(v.read::<E>(es[0]), Ok(Eight::all(0)));
    assert_eq!(v.write_batch::<E>(&items[..3]), Ok(0));
    assert_eq!(v.read::<E>(es[0]), Ok(Eight::all(9)));
}
