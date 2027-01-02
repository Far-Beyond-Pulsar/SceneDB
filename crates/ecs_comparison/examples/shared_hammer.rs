//! `shared_hammer`: the stress and measurement application for shared-reference
//! component access (`SharedWorld`), compared on identical workloads with the
//! write-lock path SceneDB had before, `bevy_ecs` behind a lock (the only way
//! to write a component from a thread outside its schedule), and a hand-rolled
//! seqlock array with no ECS at all (the upper bound for what a store can do).
//!
//! Workload per cell (fixed wall time, bounded memory): `W` writer threads
//! each store an 8-word value (all words equal, so a torn read is detectable);
//! one *observer* thread reads continuously and checks every value; one
//! *frame* thread plays the renderer: it takes exclusive access every ~250 us,
//! reads every entity, holds it 20 us (a GPU flush) and records how long it
//! waited to get in. Modes: `disjoint` (each writer owns its own entities) and
//! `hot` (every writer hits one entity). At the end each disjoint cell checks
//! every entity holds its writer's last value. Any torn read or lost write
//! makes the run exit non-zero.
//!
//! ```text
//! cargo run --release -p ecs_comparison --features gpu --example shared_hammer -- [--secs 2] [--writers 1,2,4,8] [--entities 64] [--json out.json]
//! ```
//!
//! Output is a markdown table; with `--json` it also writes the cells as JSON
//! (small, overwritten each run).

extern crate scenedb_api as pulsar_scenedb;

use bevy_ecs::component::Component as BevyComponent;
use pulsar_scenedb::replication::SharedChangeTracker;
use pulsar_scenedb::{Entity, SharedCell, SharedPlain, SharedWorld, World};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, RwLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq)]
#[repr(C)]
struct Eight([u32; 8]);
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: one `u32` array.
unsafe impl SharedPlain for Eight {}
type E = SharedCell<Eight>;
#[derive(BevyComponent, Clone, Copy)]
struct BevyEight([u32; 8]);

fn all(v: u32) -> [u32; 8] {
    [v; 8]
}
fn consistent(v: &[u32; 8]) -> bool {
    v.iter().all(|w| *w == v[0])
}

/// What a backend must offer. `write`/`observe` run concurrently with each other;
/// `frame` takes whatever "exclusive" means for the backend.
trait Backend: Sync + Send {
    fn write(&self, ent: usize, v: u32);
    fn observe(&self, ent: usize) -> [u32; 8];
    /// Exclusive pass over every entity; returns (lock wait ns, consistent).
    fn frame(&self, entities: usize, hold: Duration) -> (u64, bool);
    fn value(&self, ent: usize) -> [u32; 8];
    /// How many writes one call may carry (1: the backend has no batch path).
    fn batch(&self) -> usize {
        1
    }
    fn write_run(&self, run: &[(usize, u32)]) {
        for &(e, v) in run {
            self.write(e, v);
        }
    }
}

fn hold_for(d: Duration) {
    let t = Instant::now();
    while t.elapsed() < d {
        std::hint::spin_loop();
    }
}

// ---- SceneDB, before: RwLock<World>, write lock + get_mut -----------------

struct SceneLocked {
    w: RwLock<World>,
    es: Vec<Entity>,
}
impl SceneLocked {
    fn new(n: usize) -> Self {
        let mut w = World::new();
        let es = (0..n)
            .map(|_| {
                let e = w.spawn();
                w.insert(e, E::new(Eight(all(0))));
                e
            })
            .collect();
        Self { w: RwLock::new(w), es }
    }
}
impl Backend for SceneLocked {
    fn write(&self, ent: usize, v: u32) {
        let mut g = self.w.write().unwrap();
        g.get_mut::<E>(self.es[ent]).unwrap().get_mut().0 = all(v);
    }
    fn observe(&self, ent: usize) -> [u32; 8] {
        self.w.read().unwrap().get::<E>(self.es[ent]).unwrap().load().0
    }
    fn frame(&self, n: usize, hold: Duration) -> (u64, bool) {
        let t = Instant::now();
        let g = self.w.write().unwrap();
        let wait = t.elapsed().as_nanos() as u64;
        let ok = (0..n).all(|i| consistent(&g.get::<E>(self.es[i]).unwrap().load().0));
        hold_for(hold);
        (wait, ok)
    }
    fn value(&self, ent: usize) -> [u32; 8] {
        self.observe(ent)
    }
}

// ---- SceneDB, new: SharedWorld, read lock + write_shared -------------------

struct SceneShared {
    batched: bool,
    /// Drained by the frame thread when attached, as the editor's sync does.
    tracker: Option<SharedChangeTracker>,
    w: SharedWorld,
    es: Vec<Entity>,
    /// With a journal: the frame thread (the renderer) drains it every frame, as a real consumer does.
    cursor: Mutex<Option<pulsar_scenedb::ChangeCursor>>,
}
impl SceneShared {
    fn new(n: usize, journal: bool, batched: bool, coalesced: bool, tracked: bool) -> Self {
        let mut w = World::new();
        let es: Vec<_> = (0..n)
            .map(|_| {
                let e = w.spawn();
                w.insert(e, E::new(Eight(all(0))));
                e
            })
            .collect();
        let mut cursor = None;
        if journal {
            // The frame thread drains it every frame (a renderer-like consumer).
            cursor = Some(if coalesced { w.open_change_cursor_coalesced::<E>() } else { w.open_change_cursor::<E>() });
        }
        let tracker = tracked.then(SharedChangeTracker::new);
        if let Some(t) = &tracker {
            w.attach_change_tracker(t.clone());
        }
        Self { batched, tracker, w: SharedWorld::new(w), es, cursor: Mutex::new(cursor) }
    }
}
impl Backend for SceneShared {
    fn batch(&self) -> usize {
        if self.batched { 32 } else { 1 }
    }
    fn write_run(&self, run: &[(usize, u32)]) {
        let mut items = [(self.es[0], Eight(all(0))); 32];
        for (slot, &(e, v)) in items.iter_mut().zip(run) {
            *slot = (self.es[e], Eight(all(v)));
        }
        self.w.write_many::<E>(&items[..run.len().min(32)]);
    }
    #[inline]
    fn write(&self, ent: usize, v: u32) {
        self.w.shared().write::<E>(self.es[ent], Eight(all(v))).unwrap();
    }
    fn observe(&self, ent: usize) -> [u32; 8] {
        self.w.shared().read::<E>(self.es[ent]).unwrap().0
    }
    fn frame(&self, n: usize, hold: Duration) -> (u64, bool) {
        let t = Instant::now();
        let g = self.w.exclusive();
        let wait = t.elapsed().as_nanos() as u64;
        let ok = (0..n).all(|i| consistent(&g.get::<E>(self.es[i]).unwrap().load().0));
        hold_for(hold);
        if let Some(c) = self.cursor.lock().unwrap().as_mut() {
            let mut out = Vec::new();
            let _ = g.read_changes(c, &mut out);
        }
        if let Some(t) = &self.tracker {
            let _ = t.drain_with_world(&g);
        }
        (wait, ok)
    }
    fn value(&self, ent: usize) -> [u32; 8] {
        self.observe(ent)
    }
}

// ---- shared, journal, change tracker and GPU mirror: how the editor's scene is built --------

#[cfg(feature = "gpu")]
mod mirrored {
    use super::*;

    #[derive(pulsar_scenedb_derive::SceneStore, Clone, Copy)]
    struct Words {
        #[gpu]
        v: [u32; 8],
    }
    // SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: one `u32` array.
    unsafe impl SharedPlain for Words {}

    pulsar_scenedb::shared_component! {
        struct Mirrored(Words);
    }
    pulsar_scenedb::shared_gpu_forward!(Mirrored);

    pub struct SceneMirrored {
        w: SharedWorld,
        es: Vec<Entity>,
        cursor: Mutex<pulsar_scenedb::ChangeCursor>,
        tracker: Option<SharedChangeTracker>,
        queue: Arc<wgpu::Queue>,
    }

    impl SceneMirrored {
        pub fn new(n: usize, tracked: bool) -> Self {
            use pulsar_scenedb::gpu::{EngineGpuContext, GpuMirrorHandle, RegionClassConfig, SceneGpuConfig, SceneGpuStore};
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            }))
            .expect("adapter");
            let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).expect("device");
            let ctx = EngineGpuContext::new(Arc::new(device), Arc::new(queue));
            let mut store = SceneGpuStore::new(
                &ctx,
                SceneGpuConfig {
                    classes: vec![RegionClassConfig { capacity: n as u32 * 2, max_resident_cells: 1 }],
                    tombstone_headroom: 8,
                    max_cells_metadata: 16,
                },
            );
            Words::register_gpu_columns_growable(&mut store, n as u32 * 2, ctx.device());
            let mut w = World::new();
            w.attach_gpu_mirror(GpuMirrorHandle::new(Arc::new(store), Arc::clone(ctx.queue())));
            let es = (0..n)
                .map(|_| {
                    let e = w.spawn();
                    w.insert(e, Mirrored::new(Words { v: all(0) }));
                    e
                })
                .collect();
            let cursor = Mutex::new(w.open_change_cursor_coalesced::<Mirrored>());
            let tracker = tracked.then(SharedChangeTracker::new);
            if let Some(t) = &tracker {
                w.attach_change_tracker(t.clone());
            }
            Self { w: SharedWorld::new(w), es, cursor, tracker, queue: Arc::clone(ctx.queue()) }
        }
    }

    impl Backend for SceneMirrored {
        fn write(&self, ent: usize, v: u32) {
            self.w.shared().write::<Mirrored>(self.es[ent], Words { v: all(v) }).unwrap();
        }
        fn observe(&self, ent: usize) -> [u32; 8] {
            self.w.shared().read::<Mirrored>(self.es[ent]).unwrap().v
        }
        fn frame(&self, n: usize, hold: Duration) -> (u64, bool) {
            let t = Instant::now();
            let g = self.w.exclusive();
            let wait = t.elapsed().as_nanos() as u64;
            let ok = (0..n).all(|i| consistent(&g.get::<Mirrored>(self.es[i]).unwrap().load().v));
            let mut out = Vec::new();
            let _ = g.read_changes(&mut self.cursor.lock().unwrap(), &mut out);
            if let Some(tracker) = &self.tracker {
                let _ = tracker.drain_with_world(&g);
            }
            g.flush_gpu_mirror(&self.queue);
            hold_for(hold);
            self.queue.submit([]);
            (wait, ok)
        }
        fn value(&self, ent: usize) -> [u32; 8] {
            self.observe(ent)
        }
    }
}

// ---- bevy_ecs behind a lock -------------------------------------------------

struct BevyLocked {
    w: RwLock<bevy_ecs::world::World>,
    es: Vec<bevy_ecs::entity::Entity>,
}
impl BevyLocked {
    fn new(n: usize) -> Self {
        let mut w = bevy_ecs::world::World::new();
        let es = (0..n).map(|_| w.spawn(BevyEight(all(0))).id()).collect();
        Self { w: RwLock::new(w), es }
    }
}
impl Backend for BevyLocked {
    fn write(&self, ent: usize, v: u32) {
        let mut g = self.w.write().unwrap();
        g.get_mut::<BevyEight>(self.es[ent]).unwrap().0 = all(v);
    }
    fn observe(&self, ent: usize) -> [u32; 8] {
        self.w.read().unwrap().get::<BevyEight>(self.es[ent]).unwrap().0
    }
    fn frame(&self, n: usize, hold: Duration) -> (u64, bool) {
        let t = Instant::now();
        let g = self.w.write().unwrap();
        let wait = t.elapsed().as_nanos() as u64;
        let ok = (0..n).all(|i| consistent(&g.get::<BevyEight>(self.es[i]).unwrap().0));
        hold_for(hold);
        (wait, ok)
    }
    fn value(&self, ent: usize) -> [u32; 8] {
        self.observe(ent)
    }
}

// ---- hand-rolled per-row seqlock, no ECS ------------------------------------

#[repr(align(64))]
struct Row {
    seq: AtomicU32,
    words: [AtomicU32; 8],
}
struct RawSeqlock {
    rows: Vec<Row>,

}
impl RawSeqlock {
    fn new(n: usize) -> Self {
        Self {
            rows: (0..n).map(|_| Row { seq: AtomicU32::new(0), words: Default::default() }).collect(),

        }
    }
}
impl Backend for RawSeqlock {
    fn write(&self, ent: usize, v: u32) {
        let r = &self.rows[ent];
        let s = loop {
            let s = r.seq.load(Ordering::Relaxed);
            if s & 1 == 0 && r.seq.compare_exchange_weak(s, s + 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                break s;
            }
            std::hint::spin_loop();
        };
        std::sync::atomic::fence(Ordering::Release);
        for w in &r.words {
            w.store(v, Ordering::Relaxed);
        }
        r.seq.store(s + 2, Ordering::Release);
    }
    fn observe(&self, ent: usize) -> [u32; 8] {
        self.read_row(ent)
    }
    fn frame(&self, n: usize, hold: Duration) -> (u64, bool) {
        let t = Instant::now();
        let wait = t.elapsed().as_nanos() as u64;
        let ok = (0..n).all(|i| consistent(&self.read_row(i)));
        hold_for(hold);
        (wait, ok)
    }
    fn value(&self, ent: usize) -> [u32; 8] {
        self.read_row(ent)
    }
}
impl RawSeqlock {
    fn read_row(&self, ent: usize) -> [u32; 8] {
        let r = &self.rows[ent];
        loop {
            let s1 = r.seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                let mut out = [0u32; 8];
                for (o, w) in out.iter_mut().zip(&r.words) {
                    *o = w.load(Ordering::Relaxed);
                }
                std::sync::atomic::fence(Ordering::Acquire);
                if r.seq.load(Ordering::Relaxed) == s1 {
                    return out;
                }
            }
            std::hint::spin_loop();
        }
    }
}

// ---- the harness --------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Disjoint,
    Hot,
}

#[derive(Default, Clone)]
struct Cell {
    backend: &'static str,
    mode: &'static str,
    writers: usize,
    writes_per_s: f64,
    write_p50_ns: u64,
    write_p99_ns: u64,
    observes_per_s: f64,
    frames: u64,
    frame_wait_p50_us: f64,
    frame_wait_p99_us: f64,
    frame_wait_max_us: f64,
    torn: u64,
    lost: u64,
}

fn pct(v: &mut Vec<u64>, p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p) as usize]
}

fn run(name: &'static str, b: Arc<dyn Backend>, mode: Mode, writers: usize, entities: usize, secs: f64) -> Cell {
    let stop = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(writers + 3));
    let torn = Arc::new(AtomicU64::new(0));
    let per_writer = (entities / writers.max(1)).max(1);

    let writer_handles: Vec<_> = (0..writers)
        .map(|t| {
            let (b, stop, start) = (b.clone(), stop.clone(), start.clone());
            std::thread::spawn(move || {
                let mut last = vec![0u32; per_writer];
                let mut lat = Vec::with_capacity(1 << 16);
                let (mut n, mut k) = (0u64, 0usize);
                start.wait();
                let bsz = b.batch();
                let mut run: Vec<(usize, u32)> = Vec::with_capacity(bsz);
                while !stop.load(Ordering::Relaxed) {
                    if bsz > 1 {
                        run.clear();
                        for _ in 0..bsz {
                            let slot = k % per_writer;
                            let ent = if mode == Mode::Hot { 0 } else { t * per_writer + slot };
                            n += 1;
                            let v = (n as u32).wrapping_add(t as u32 * 0x1000_0000) | 1;
                            run.push((ent, v));
                            last[slot] = v;
                            k += 1;
                        }
                        let t0 = Instant::now();
                        b.write_run(&run);
                        if lat.len() < (1 << 16) {
                            lat.push(t0.elapsed().as_nanos() as u64 / bsz as u64);
                        }
                        continue;
                    }
                    let slot = k % per_writer;
                    let ent = if mode == Mode::Hot { 0 } else { t * per_writer + slot };
                    n += 1;
                    let v = (n as u32).wrapping_add(t as u32 * 0x1000_0000) | 1;
                    if n % 128 == 0 {
                        let t0 = Instant::now();
                        b.write(ent, v);
                        if lat.len() < (1 << 16) {
                            lat.push(t0.elapsed().as_nanos() as u64);
                        }
                    } else {
                        b.write(ent, v);
                    }
                    last[slot] = v;
                    k += 1;
                }
                (n, lat, last)
            })
        })
        .collect();

    let observer = {
        let (b, stop, start, torn) = (b.clone(), stop.clone(), start.clone(), torn.clone());
        std::thread::spawn(move || {
            let (mut n, mut e) = (0u64, 0usize);
            start.wait();
            while !stop.load(Ordering::Relaxed) {
                if !consistent(&b.observe(e % entities)) {
                    torn.fetch_add(1, Ordering::Relaxed);
                }
                n += 1;
                e += 7;
            }
            n
        })
    };

    let frame = {
        let (b, stop, start, torn) = (b.clone(), stop.clone(), start.clone(), torn.clone());
        std::thread::spawn(move || {
            let mut waits = Vec::new();
            start.wait();
            while !stop.load(Ordering::Relaxed) {
                let (w, ok) = b.frame(entities, Duration::from_micros(20));
                if !ok {
                    torn.fetch_add(1, Ordering::Relaxed);
                }
                waits.push(w);
                std::thread::sleep(Duration::from_micros(250));
            }
            waits
        })
    };

    start.wait();
    let t0 = Instant::now();
    std::thread::sleep(Duration::from_secs_f64(secs));
    stop.store(true, Ordering::Relaxed);
    let elapsed = t0.elapsed().as_secs_f64();

    let mut total = 0u64;
    let mut lat = Vec::new();
    let mut lost = 0u64;
    for (t, h) in writer_handles.into_iter().enumerate() {
        let (n, l, last) = h.join().unwrap();
        total += n;
        lat.extend(l);
        if mode == Mode::Disjoint {
            for (slot, v) in last.iter().enumerate() {
                if *v != 0 && b.value(t * per_writer + slot) != all(*v) {
                    lost += 1;
                }
            }
        }
    }
    let observes = observer.join().unwrap();
    let mut waits = frame.join().unwrap();
    let us = |ns: u64| ns as f64 / 1000.0;
    Cell {
        backend: name,
        mode: if mode == Mode::Hot { "hot" } else { "disjoint" },
        writers,
        writes_per_s: total as f64 / elapsed,
        write_p50_ns: pct(&mut lat, 0.5),
        write_p99_ns: pct(&mut lat, 0.99),
        observes_per_s: observes as f64 / elapsed,
        frames: waits.len() as u64,
        frame_wait_p50_us: us(pct(&mut waits, 0.5)),
        frame_wait_p99_us: us(pct(&mut waits, 0.99)),
        frame_wait_max_us: us(pct(&mut waits, 1.0)),
        torn: torn.load(Ordering::Relaxed),
        lost,
    }
}

fn main() {
    let mut secs = 2.0f64;
    let mut writers = vec![1usize, 2, 4, 8];
    let mut entities = 64usize;
    let mut json: Option<String> = None;
    let mut repeats = 3usize;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--secs" => { secs = args[i + 1].parse().unwrap(); i += 1; }
            "--writers" => { writers = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect(); i += 1; }
            "--entities" => { entities = args[i + 1].parse().unwrap(); i += 1; }
            "--json" => { json = Some(args[i + 1].clone()); i += 1; }
            "--repeats" => { repeats = args[i + 1].parse().unwrap(); i += 1; }
            other => panic!("unknown argument {other}"),
        }
        i += 1;
    }
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    println!("shared_hammer: {cores} logical cores, {secs}s per cell, {entities} entities\n");
    println!("| backend | mode | writers | writes/s | write p50 ns | write p99 ns | observes/s | frame wait p50 us | p99 us | max us | torn | lost |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut cells = Vec::new();
    for mode in [Mode::Disjoint, Mode::Hot] {
        for &w in &writers {
            #[allow(unused_mut)]
            let mut names = vec![
                "scenedb write-lock (before)",
                "scenedb shared (new)",
                "scenedb shared + journal",
                "scenedb shared, batched writes",
                "scenedb shared + coalesced journal",
                "bevy_ecs RwLock<World>",
                "raw seqlock, no ECS, no lock",
                "scenedb shared + coalesced journal + change tracker",
            ];
            #[cfg(feature = "gpu")]
            names.extend([
                "scenedb shared + coalesced journal + GPU mirror",
                "scenedb shared + coalesced journal + GPU mirror + change tracker",
            ]);
            for (idx, name) in names.iter().enumerate() {
                // Median run (by writes/s) of `repeats` fresh runs; torn/lost summed over all of them.
                let mut runs: Vec<Cell> = (0..repeats)
                    .map(|_| {
                        let b: Arc<dyn Backend> = match idx {
                            0 => Arc::new(SceneLocked::new(entities)),
                            1 => Arc::new(SceneShared::new(entities, false, false, false, false)),
                            2 => Arc::new(SceneShared::new(entities, true, false, false, false)),
                            3 => Arc::new(SceneShared::new(entities, false, true, false, false)),
                            4 => Arc::new(SceneShared::new(entities, true, false, true, false)),
                            5 => Arc::new(BevyLocked::new(entities)),
                            7 => Arc::new(SceneShared::new(entities, true, false, true, true)),
                            #[cfg(feature = "gpu")]
                            8 => Arc::new(mirrored::SceneMirrored::new(entities, false)),
                            #[cfg(feature = "gpu")]
                            9 => Arc::new(mirrored::SceneMirrored::new(entities, true)),
                            _ => Arc::new(RawSeqlock::new(entities)),
                        };
                        run(name, b, mode, w, entities, secs)
                    })
                    .collect();
                let bad: u64 = runs.iter().map(|c| c.torn + c.lost).sum();
                runs.sort_by(|a, b| a.writes_per_s.partial_cmp(&b.writes_per_s).unwrap());
                let mut c = runs[runs.len() / 2].clone();
                c.torn = bad;
                c.lost = 0;
                println!(
                    "| {} | {} | {} | {:.2}M | {} | {} | {:.2}M | {:.1} | {:.1} | {:.1} | {} | {} |",
                    c.backend, c.mode, c.writers, c.writes_per_s / 1e6, c.write_p50_ns, c.write_p99_ns,
                    c.observes_per_s / 1e6, c.frame_wait_p50_us, c.frame_wait_p99_us, c.frame_wait_max_us, c.torn, c.lost
                );
                cells.push(c);
            }
        }
    }
    if let Some(path) = json {
        let rows: Vec<String> = cells.iter().map(|c| format!(
            "{{\"backend\":\"{}\",\"mode\":\"{}\",\"writers\":{},\"writes_per_s\":{:.0},\"write_p50_ns\":{},\"write_p99_ns\":{},\"observes_per_s\":{:.0},\"frame_wait_p50_us\":{:.1},\"frame_wait_p99_us\":{:.1},\"frame_wait_max_us\":{:.1},\"torn\":{},\"lost\":{}}}",
            c.backend, c.mode, c.writers, c.writes_per_s, c.write_p50_ns, c.write_p99_ns, c.observes_per_s,
            c.frame_wait_p50_us, c.frame_wait_p99_us, c.frame_wait_max_us, c.torn, c.lost)).collect();
        std::fs::write(&path, format!("[{}]\n", rows.join(",\n"))).unwrap();
    }
    let bad: u64 = cells.iter().map(|c| c.torn + c.lost).sum();
    if bad != 0 {
        eprintln!("FAILED: {bad} torn reads or lost writes");
        std::process::exit(1);
    }
    let _ = Mutex::new(());
}
