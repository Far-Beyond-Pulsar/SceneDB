//! A second comparison, built to be fair to ECSs whose parallelism lives inside their scheduler.
//!
//! `shared_hammer` models threads *outside* an ECS writing into it while a renderer takes the world; for that,
//! a lock around the world is the only option a scheduler-based ECS has. This program is the other case, the one
//! those ECSs are built for: one pass that updates every entity of one component, as parallel as the engine
//! allows. Same data (one 32-byte component, 1 000 000 entities), same work per entity (overwrite it), release
//! build, median of repeated passes.
//!
//!   bevy_ecs, 1 thread           `Query::iter_mut`
//!   bevy_ecs, N threads          `Query::par_iter_mut` on a task pool of N threads (its idiomatic parallel path)
//!   SceneDB, 1 thread, query     `World::query_items_mut::<&mut T>` (the like-for-like of `iter_mut`; SceneDB has no parallel query)
//!   SceneDB, 1 thread, by handle `World::get_mut` per entity under `&mut World` (random access by entity)
//!   SceneDB, N threads, shared   N threads each overwrite their slice through `SharedWorld` (the new path)
//!
//! Neither side's numbers say anything about the other's *other* workloads; bevy's pass has no per-write
//! atomics or hooks, SceneDB's shared write has both, and that shows.
//!
//! `cargo run --release --example bulk_compare -- --threads 8 --entities 1000000 --passes 9`

extern crate scenedb_api as pulsar_scenedb;

use bevy_ecs::component::Component as BevyComponent;
use pulsar_scenedb::{Entity, SharedCell, SharedPlain, SharedWorld, World};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
#[repr(C)]
struct Eight([u32; 8]);
unsafe impl SharedPlain for Eight {}
#[derive(BevyComponent, Clone, Copy)]
struct BevyEight([u32; 8]);

fn arg(name: &str, default: usize) -> usize {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let threads = arg("--threads", 8);
    let n = arg("--entities", 1_000_000);
    let passes = arg("--passes", 9);
    println!("bulk_compare: {n} entities, {passes} passes, {threads} threads, median pass");
    println!("| engine / mode | threads | M writes/s | ms per pass |");
    println!("|---|---:|---:|---:|");
    let row = |name: &str, t: usize, secs: f64| {
        println!("| {name} | {t} | {:.1} | {:.2} |", n as f64 / secs / 1e6, secs * 1e3);
    };

    // ---- bevy_ecs ----
    let mut bw = bevy_ecs::world::World::new();
    bw.spawn_batch((0..n).map(|_| BevyEight([0; 8])));
    let mut q = bw.query::<&mut BevyEight>();
    let mut t1 = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        for mut c in q.iter_mut(&mut bw) {
            c.0 = [p as u32 + 1; 8];
        }
        t1.push(t.elapsed().as_secs_f64());
    }
    row("bevy_ecs `iter_mut`", 1, median(t1));

    bevy_tasks::ComputeTaskPool::get_or_init(|| {
        bevy_tasks::TaskPoolBuilder::new().num_threads(threads).build()
    });
    let mut tn = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        q.par_iter_mut(&mut bw).for_each(|mut c| c.0 = [p as u32 + 1; 8]);
        tn.push(t.elapsed().as_secs_f64());
    }
    row("bevy_ecs `par_iter_mut`", threads, median(tn));
    drop(bw);

    others(n, passes, threads, &row);

    // ---- SceneDB ----
    let mut w = World::new();
    let es: Vec<Entity> = (0..n)
        .map(|_| {
            let e = w.spawn();
            w.insert(e, Eight([0; 8]));
            e
        })
        .collect();
    let mut t1 = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        for e in &es {
            if let Some(mut c) = w.get_mut::<Eight>(*e) {
                c.0 = [p as u32 + 1; 8];
            }
        }
        t1.push(t.elapsed().as_secs_f64());
    }
    row("SceneDB `get_mut` under `&mut World`", 1, median(t1));

    let mut tq = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        for c in w.query_items_mut::<&mut Eight>() {
            c.0 = [p as u32 + 1; 8];
        }
        tq.push(t.elapsed().as_secs_f64());
    }
    row("SceneDB `query_items_mut::<&mut T>`", 1, median(tq));

    let mut tp = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        w.par_for_each::<&mut Eight>(threads, |c| c.0 = [p as u32 + 1; 8]);
        tp.push(t.elapsed().as_secs_f64());
    }
    row("SceneDB `par_for_each`", threads, median(tp));

    drop(w);
    let mut w = World::new();
    let es: Vec<Entity> = (0..n)
        .map(|_| {
            let e = w.spawn();
            w.insert(e, SharedCell::new(Eight([0; 8])));
            e
        })
        .collect();
    let sw = Arc::new(SharedWorld::new(w));
    let es = Arc::new(es);
    let mut tn = Vec::new();
    for p in 0..passes {
        let t = Instant::now();
        let hs: Vec<_> = (0..threads)
            .map(|k| {
                let (sw, es) = (sw.clone(), es.clone());
                std::thread::spawn(move || {
                    let g = sw.shared();
                    let per = es.len().div_ceil(threads);
                    for e in es.iter().skip(k * per).take(per) {
                        let _ = g.write::<SharedCell<Eight>>(*e, Eight([p as u32 + 1; 8]));
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        tn.push(t.elapsed().as_secs_f64());
    }
    row("SceneDB shared writes", threads, median(tn));
}

// ---- the other Rust ECSs and Flecs ------------------------------------------------------------
//
// Each is used the way its own documentation does the same job: a single-threaded iteration, and the
// parallel iteration the library ships. The three libraries that run on rayon share one global pool of
// `threads` workers; bevy has its own pool of the same size.

#[derive(Clone, Copy)]
struct HecsEight([u32; 8]);
#[derive(Clone, Copy)]
struct LegionEight([u32; 8]);
#[derive(Clone, Copy, shipyard::Component)]
struct YardEight([u32; 8]);

#[cfg(not(target_arch = "aarch64"))]
#[derive(Clone, Copy, flecs_ecs::prelude::Component)]
struct FlecsEight([u32; 8]);

fn others(n: usize, passes: usize, threads: usize, row: &dyn Fn(&str, usize, f64)) {
    use rayon::prelude::*;
    let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();

    // hecs
    {
        let mut w = hecs::World::new();
        w.spawn_batch((0..n).map(|_| (HecsEight([0; 8]),)));
        let mut t1 = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            for c in w.query_mut::<&mut HecsEight>() {
                c.0 = [p as u32 + 1; 8];
            }
            t1.push(t.elapsed().as_secs_f64());
        }
        row("hecs `query_mut`", 1, median(t1));
        let mut tn = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            let mut q = w.query::<&mut HecsEight>();
            let batches: Vec<_> = q.iter_batched(8192).collect();
            batches.into_par_iter().for_each(|b| {
                for c in b {
                    c.0 = [p as u32 + 1; 8];
                }
            });
            tn.push(t.elapsed().as_secs_f64());
        }
        row("hecs `iter_batched` + rayon", threads, median(tn));
    }

    // legion
    {
        use legion::IntoQuery;
        let mut w = legion::World::default();
        w.extend((0..n).map(|_| (LegionEight([0; 8]),)).collect::<Vec<_>>());
        let mut q = <&mut LegionEight>::query();
        let mut t1 = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            q.for_each_mut(&mut w, |c| c.0 = [p as u32 + 1; 8]);
            t1.push(t.elapsed().as_secs_f64());
        }
        row("legion `for_each_mut`", 1, median(t1));
        let mut tn = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            q.par_for_each_mut(&mut w, |c| c.0 = [p as u32 + 1; 8]);
            tn.push(t.elapsed().as_secs_f64());
        }
        row("legion `par_for_each_mut`", threads, median(tn));
    }

    // shipyard
    {
        use shipyard::{IntoIter, ViewMut};
        let mut w = shipyard::World::new();
        w.bulk_add_entity((0..n).map(|_| YardEight([0; 8])));
        let mut t1 = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            w.run(|mut v: ViewMut<YardEight>| {
                for c in (&mut v).iter() {
                    c.0 = [p as u32 + 1; 8];
                }
            });
            t1.push(t.elapsed().as_secs_f64());
        }
        row("shipyard `iter`", 1, median(t1));
        let mut tn = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            w.run(|mut v: ViewMut<YardEight>| {
                (&mut v).par_iter().for_each(|c| c.0 = [p as u32 + 1; 8]);
            });
            tn.push(t.elapsed().as_secs_f64());
        }
        row("shipyard `par_iter`", threads, median(tn));
    }

    // Flecs (C library, through its Rust bindings)
    #[cfg(not(target_arch = "aarch64"))]
    {
        use flecs_ecs::prelude::*;
        let w = World::new();
        w.component::<FlecsEight>();
        for _ in 0..n {
            w.entity().set(FlecsEight([0; 8]));
        }
        let q = w.new_query::<&mut FlecsEight>();
        let mut t1 = Vec::new();
        for p in 0..passes {
            let t = Instant::now();
            q.each(|c| c.0 = [p as u32 + 1; 8]);
            t1.push(t.elapsed().as_secs_f64());
        }
        row("flecs `query.each`", 1, median(t1));
    }
}
