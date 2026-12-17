//! The paths that shared access must leave alone, measured so the same file can run on a build
//! without the shared module and on one with it (`get`, `get_mut`, in-place `insert`, spawn,
//! a 2-component query). Compare the two outputs; they must agree within noise.
//!
//! `cargo bench --bench existing_paths`

extern crate scenedb_api as pulsar_scenedb;

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use pulsar_scenedb::World;

#[derive(Clone, Copy)]
struct Pos([f32; 4]);
#[derive(Clone, Copy)]
struct Vel([f32; 4]);

fn world(n: usize) -> (World, Vec<pulsar_scenedb::Entity>) {
    let mut w = World::new();
    let es = (0..n)
        .map(|_| {
            let e = w.spawn();
            w.insert(e, Pos([0.0; 4]));
            w.insert(e, Vel([1.0; 4]));
            e
        })
        .collect();
    (w, es)
}

fn existing(c: &mut Criterion) {
    let mut g = c.benchmark_group("existing_paths");
    let (mut w, es) = world(4096);
    g.bench_function("get", |b| {
        b.iter(|| {
            let mut s = 0.0f32;
            for e in &es {
                s += w.get::<Pos>(*e).unwrap().0[0];
            }
            black_box(s)
        })
    });
    g.bench_function("get_mut", |b| {
        b.iter(|| {
            for e in &es {
                w.get_mut::<Pos>(*e).unwrap().0[0] += 1.0;
            }
        })
    });
    g.bench_function("get_mut_journaled", |b| {
        let mut w = World::new();
        let es: Vec<_> = (0..4096)
            .map(|_| {
                let e = w.spawn();
                w.insert(e, Pos([0.0; 4]));
                e
            })
            .collect();
        let mut cursor = w.open_change_cursor::<Pos>();
        let mut out = Vec::new();
        b.iter(|| {
            for e in &es {
                w.get_mut::<Pos>(*e).unwrap().0[0] += 1.0;
            }
            out.clear();
            let _ = w.read_changes(&mut cursor, &mut out);
        })
    });
    g.bench_function("insert_in_place", |b| {
        b.iter(|| {
            for e in &es {
                w.insert(*e, Pos([2.0; 4]));
            }
        })
    });
    g.bench_function("query_pos_vel", |b| {
        b.iter(|| {
            let mut s = 0.0f32;
            for (_, (p, v)) in w.query::<(&Pos, &Vel)>() {
                s += p.0[0] + v.0[0];
            }
            black_box(s)
        })
    });
    g.bench_function("spawn_insert_2", |b| {
        b.iter(|| {
            let mut w = World::new();
            for _ in 0..256 {
                let e = w.spawn();
                w.insert(e, Pos([0.0; 4]));
                w.insert(e, Vel([1.0; 4]));
            }
            black_box(w)
        })
    });
    g.finish();
}

criterion_group!(benches, existing);
criterion_main!(benches);
