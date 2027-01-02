//! What a shared-writable component costs a reader that walks all of them: a
//! query over a plain 48-byte transform against the same value in a
//! `SharedCell` (56 bytes, read with `load()`), and one lookup by entity.
//!
//! `cargo build --release -p scenedb_api --example shared_read_bench`

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::{Entity, SharedCell, SharedPlain, World};
use std::hint::black_box;
use std::time::Instant;

#[derive(Clone, Copy)]
#[repr(C)]
struct Value {
    position: [f64; 3],
    rotation: [f32; 3],
    scale: [f32; 3],
}
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: `repr(C)`, 24 + 12 + 12 bytes at alignment 8.
unsafe impl SharedPlain for Value {}

fn value(i: usize) -> Value {
    Value { position: [i as f64, 1.0, 2.0], rotation: [0.0; 3], scale: [1.0; 3] }
}

/// Median nanoseconds per entity over `passes` runs.
fn median(passes: usize, entities: usize, mut pass: impl FnMut() -> f64) -> f64 {
    let mut times: Vec<f64> = (0..passes)
        .map(|_| {
            let t = Instant::now();
            black_box(pass());
            t.elapsed().as_nanos() as f64 / entities as f64
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[passes / 2]
}

fn main() {
    println!("| entities | walk: plain ns | walk: shared ns | lookup: plain ns | lookup: shared ns |");
    println!("|---:|---:|---:|---:|---:|");
    for n in [1_000usize, 10_000, 100_000, 1_000_000] {
        let passes = (20_000_000 / n).clamp(21, 2001);
        let mut plain = World::new();
        let p: Vec<Entity> = (0..n)
            .map(|i| {
                let e = plain.spawn();
                plain.insert(e, value(i));
                e
            })
            .collect();
        let mut shared = World::new();
        let s: Vec<Entity> = (0..n)
            .map(|i| {
                let e = shared.spawn();
                shared.insert(e, SharedCell::new(value(i)));
                e
            })
            .collect();
        // Every field, as the renderer's row build and physics read it.
        let sum = |v: &Value| v.position[0] + v.position[1] + v.position[2] + (v.rotation[0] + v.scale[0]) as f64;
        let walk_plain = median(passes, n, || plain.query::<&Value>().map(|(_, v)| sum(v)).sum());
        let walk_shared = median(passes, n, || shared.query::<&SharedCell<Value>>().map(|(_, c)| sum(&c.load())).sum());
        // By entity, in a scattered order.
        let look_plain = median(passes, n, || (0..n).map(|i| sum(plain.get::<Value>(p[i * 7919 % n]).unwrap())).sum());
        let look_shared = median(passes, n, || (0..n).map(|i| sum(&shared.get::<SharedCell<Value>>(s[i * 7919 % n]).unwrap().load())).sum());
        println!("| {n} | {walk_plain:.2} | {walk_shared:.2} | {look_plain:.2} | {look_shared:.2} |");
    }
}
