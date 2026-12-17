# Shared-reference component access

`SharedWorld` / `SharedView` (`scenedb_api/src/shared.rs`): write and read plain-data components (first `Transform`-like
values) from several threads through a shared gate, while a renderer or anything else that needs `&mut World` takes the
exclusive side as before. Structural changes (spawn, despawn, add/remove component, column growth) are unchanged and
still need `&mut World`.

## API

```rust
unsafe impl SharedPlain for Xf {}            // Copy, no Drop, no handles (words fast path if size % 4 == 0 && align >= 4)
let world = SharedWorld::new(world);

world.shared().write(e, Xf { .. })?;               // any number of threads at once
world.shared().update::<Xf>(e, |v| v.x += 1.0)?;   // atomic read-modify-write; closure runs inside the row's stripe
let v: Xf = world.shared().read(e)?;               // never torn
world.write_many(&[(e1, xf1), (e2, xf2)]);          // one gate entry per 64 writes instead of one per write
let g = world.shared(); let slot = g.slot::<Xf>(e)?; slot.write(xf);   // row looked up once, written many times
let mut w = world.exclusive();                      // &mut World: get, query, spawn, GPU flush; excludes every shared guard
// or, inside one phase of a frame, with no gate: let view = world.shared_view();  (borrows &mut World for the view's life)
```

### Compile-time enforcement

The contract the callee cannot check is *no plain `&T` of a component while a shared writer may run* (`get` and queries
hand out `&T`). It is a type error instead of a rule:

- the raw calls on `World` are `pub(crate) unsafe`;
- `SharedView` (what `SharedWorld::shared()` and `World::shared_view()` give) has `write`, `update`, `read`, `is_alive`
  and the change-journal calls, and **no** `get`, no query and no `Deref` to `World`;
- a plain `&World` is reachable only through `SharedWorld::exclusive()` or while no view exists (`shared_view` holds the
  `&mut World` borrow for the view's life).

Not checked by the compiler: that a type's `SharedPlain` impl is true (no handle fields; debug-asserted); that `update`
closures are short and do not touch the world; that a thread holding a `shared()` guard does not call `shared()` or
`exclusive()` again (as with any lock). The crate is a `dylib`, so `compile_fail` doc tests do not run.

## Design

* **Storage unchanged.** The value is overwritten in place in its archetype column (`Vec<T>`). No field is added to a
  column, row or entity slot. The only addition to `World` is `shared_stripes: OnceLock<..>`, created by the first shared
  call and read by nothing else.
* **Per-row seqlock, striped.** 1024 cache-line-sized `AtomicU32` sequences per world; a row maps to a stripe by hashing
  the address of its value (stable while any `&World` exists). Writer: CAS even -> odd (acquire), release fence, value as
  relaxed atomic words (bytes when the type is not word-shaped), store the next even number (release). Reader: load
  (acquire), relaxed atomic loads, acquire fence, reload, retry if changed or odd. Every access to the value is atomic, so
  there is no data race in the language's sense (Boehm, MSPC 2012). Two rows on one stripe share it: a retry or a short
  wait, never a wrong value.
* **The gate prefers the exclusive side and shards its readers.** A shared guard announces itself on one of 32
  cache-line counters chosen by the thread's stack address (no shared counter to bounce, no statics); `exclusive()` sets a
  flag that new shared callers wait on, then waits for the counters to drain (Dekker pattern, all `SeqCst`). A renderer
  taking the world every frame therefore waits only for views already inside (nanoseconds each), never for the writers'
  duty cycle.
* **Write hooks**, in the order `get_mut` runs them minus the handle ledger:

  | hook | made safe by |
  |---|---|
  | GPU mirror upload | inside the stripe (mirror and row agree on the last writer); the mirror's buffers are internally locked |
  | change tracker | its existing `Mutex` (still a serial point when replication is attached; not staged) |
  | change journal | lock-free staging: 16 lanes of 4 096-slot multi-producer queues (allocated on the first shared write of a watched component), chosen by writing thread; the next journal access (`record`, `read`, `open`), which holds the journal mutex, drains them first, so an entity's insert / mutate / remove order is exact. A writer never takes the journal lock: if its lane stays full after a short bounded spin, the records are dropped and every cursor's next read returns `ChangeRead::Overflowed` (rescan), the same answer as a reader that fell behind the 65 536-entry ring. A reader that reads at least once per 4 096 shared writes per writer thread never sees it |
  | object subscriptions | callbacks get a copy of the value just written, never the shared slot |
  | handle ledger | not supported (type contract) |

* **Cost to code that does not use it: none on the data paths.** `get`, `get_mut`, `insert`, queries read the same
  memory with the same instructions. A *journaled* write on the existing paths pays one relaxed load of a flag (false until
  a shared writer has ever staged a record). Measured below.

## Tests

`tests/shared_access.rs` (stress, fixed operation counts): torn reads (4 writers x 200k, 3 readers checking an 8-word
value), odd-sized (7-byte) values, atomic `update` from 4 threads (200k increments, exact), journal (one entry per write;
an entry is never seen before its value), exact journal order across shared and exclusive writes, a backlog within one staging lane read whole and in order, a backlog past a lane reported as `Overflowed` and followed exactly afterwards, `par_for_each` visiting every row exactly once across archetypes, structural change racing shared writes (migrations between archetypes and column
growth while 8 threads write; nothing lost across a move), subscribers see consistent values, and an exclusive acquirer
is not starved by 8 saturating writers (worst wait < 50 ms over 500 acquisitions).
`tests/shared_loom.rs`: the seqlock protocol model-checked with loom (1 writer + 1 reader, and 2 writers; preemption
bound 3). `tests/shared_gpu_mirror.rs` (`--features gpu`, needs a GPU): 4 threads write 8 mirrored rows 2 000 times each,
then the GPU buffer is read back and must equal the CPU row for every row. `examples/shared_hammer.rs` is the long-running
application (below). Not done: Miri (boundary dylib), ThreadSanitizer (nightly only here), any non-x86 run.

## The hammer (measurements)

`cargo run --release -p scenedb_api --example shared_hammer -- --secs 1.5 --repeats 3 --writers 1,2,4,8` (see its
header). Per cell: W writer threads (8-word values), one observer (continuous reads, checks every value), one frame
thread (takes exclusive access every ~250 us, reads all entities, holds 20 us, records the wait). Disjoint = each
writer owns its entities; hot = all writers hit one entity. Any torn read or lost write fails the run; none occurred.
Machine: 32 logical cores, Windows 11, release, 2026-12-17, a busy desktop. Each figure is the median of three
whole runs of the application, each cell inside a run being the median of 3 x 1.5 s. Treat < 15 % as noise.

Writes per second, all writers combined. "exclusive lock" is `RwLock<World>` with `get_mut`. "batched" is
`SharedWorld::write_many` (one gate entry per run of 32 writes here). "+ journal" has a consumer: the frame thread
drains the journal every frame, as a renderer does.

| writers | exclusive lock | shared | shared, batched | shared + journal | bevy_ecs `RwLock<World>` | raw seqlock, no ECS |
|---|---:|---:|---:|---:|---:|---:|
| 1 disjoint | 14.0M | 25.1M | 31.3M | 8.8M | 11.4M | 71.7M |
| 2 disjoint | 9.1M | 51.3M | 68.6M | 17.4M | 9.7M | 137.6M |
| 4 disjoint | 6.0M | 108.5M | 146.1M | 33.9M | 7.3M | 291.4M |
| 8 disjoint | 3.6M | 222.3M | 309.4M | 31.0M | 5.1M | 683.6M |
| 1 hot | 14.4M | 44.1M | 65.0M | 9.0M | 13.0M | 178.6M |
| 2 hot | 9.4M | 25.5M | 46.0M | 16.7M | 10.0M | 40.6M |
| 4 hot | 6.3M | 18.0M | 33.9M | 15.5M | 7.1M | 21.3M |
| 8 hot | 3.8M | 8.3M | 16.1M | 7.1M | 5.1M | 11.7M |

At 8 disjoint writers: frame (renderer) wait for exclusive access, median 0.8 us shared against 2.4 us exclusive lock
(bevy 1.2 us). The 99th percentile is at this desktop's scheduler-noise floor and moves between runs (shared 30-39 us,
exclusive lock 39-50 us, bevy 25-34 us; an earlier run on a quieter desktop gave 2 us for shared): compare medians.
Write p99 at 8 disjoint writers: exclusive lock 38.1 us, shared 0.3 us, batched 0.05 us, bevy 23.8 us. Observer reads
at 8 disjoint writers: exclusive lock 0.5M/s, shared 16.1M/s, with a journal 30.3M/s.

### Bulk pass against other ECSs (`examples/bulk_compare.rs`)

One pass overwriting a 32-byte component on 1 000 000 entities, as parallel as each engine allows, each used as its own
documentation does this job (bevy_ecs `iter_mut` / `par_iter_mut`, hecs `query_mut` / `iter_batched` + rayon,
legion `for_each_mut` / `par_for_each_mut`, shipyard `iter` / `par_iter`, Flecs `query.each`; the rayon-based ones
share one global pool of N threads, bevy has its own pool of N). Millions of entities per second, median of 5 runs of
15 passes:

| engine / mode | 1 thread | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| SceneDB `query_items` (1 thread) | 1247 | 1134 | 1213 | 1156 |
| SceneDB `par_for_each` | 1332 | 1161 | 2101 | 1769 |
| bevy_ecs `iter_mut` (1 thread) | 835 | 830 | 820 | 856 |
| bevy_ecs `par_iter_mut` | 949 | 1243 | 1491 | 1364 |
| hecs `query_mut` (1 thread) | 1058 | 1083 | 1104 | 1022 |
| hecs `iter_batched` + rayon | 1112 | 1779 | 2156 | 2625 |
| legion `for_each_mut` (1 thread) | 1095 | 1163 | 1196 | 1167 |
| legion `par_for_each_mut` | 1082 | 1722 | 2203 | 1938 |
| shipyard `iter` (1 thread) | 1231 | 1398 | 1268 | 1220 |
| shipyard `par_iter` | 1310 | 1909 | 2520 | 2170 |
| Flecs `query.each` (1 thread) | 1143 | 1347 | 1197 | 1127 |

SceneDB's single-thread query is level with the best single-thread passes. `par_for_each` (a persistent worker pool,
rows handed out in chunks of 4 096 from one counter) is ahead of bevy_ecs's parallel iterator and behind hecs and
shipyard at 8 threads. The data fits in cache, and the spread of every engine from run to run is 20-40 %. Not run:
EnTT and Unity DOTS.

### Where SceneDB wins

Disjoint rows scale with writers (25M -> 222M/s) while an exclusively locked world falls (14.0M -> 3.6M/s), 62x at 8
writers; write tails are two to three orders lower; observers read 30x more. Even one writer is 1.8x the locked path.

### Where it does not win

* **A raw seqlock array with no ECS and no lock is 2.2x-3.1x faster** (684M vs 309M batched, 222M plain at 8 disjoint
  writers): the entity lookup, the gate and the hook checks. Entering the gate is two `SeqCst` read-modify-writes per
  guard; `write_many` pays them once per 64 writes.
* **One hot row, 8 writers**: 8.3M (16.1M batched), between bevy behind a lock (5.1M) and a plain-spin raw seqlock
  (11.7M); the row lock backs off exponentially (capped at 16 pauses). One cache line is the limit; runs vary 7-15M.
* **A watched component costs about 7x at 8 writers** (222M -> 31M): each record is a slot claim plus stamp and the
  drain is single-threaded. At one writer the journal is capped by the 4 096-slot lane per frame.
* **Parallel bulk passes** trail hecs, shipyard and legion at 8 threads (above).
* bevy_ecs cannot write one component from threads outside its schedule except behind a lock; that row is "the best a
  lock-wrapped ECS does", not a claim about its scheduler.

### Existing paths (`benches/existing_paths.rs`)

Criterion means of the same bench binary, run on the base commit (alternated rounds) and with the feature built in
(three runs):

| path (x4096 unless noted) | without | with |
|---|---:|---:|
| `get` | 25.4-43.5 us | 24.4-24.5 us |
| `get_mut` | 158-165 us | 151-160 us |
| `get_mut` + journal on, drained each pass | 245-255 us | 228-237 us |
| `insert` in place | 76-91 us | 72.9-73.7 us |
| 2-component query | 2.27-2.34 us | 2.23-2.24 us |
| spawn + 2 inserts x256 | 23.2-24.0 us | 22.4-22.6 us |

No path is slower. The two measurements were taken at different times on a desktop of varying load; the claim is "not
slower", not a speed-up.

### Replication (`benches/replication_bench.rs`, same machine and day)

delta apply 16.7 us (1 000 entities) and 168 us (10 000); full snapshot capture 104 us and 1.19 ms; Pod f32x3
encode / decode 32.4 / 1.09 ns; string 32.9 / 33.9 ns; Vec<u32> x16 611 / 48.9 ns.

## Survey: how other ECSs handle it

None offers a concurrent write to one component from outside its own scheduling model. They avoid the problem by
scheduling, deferral or exclusive access, which is why this is a new, narrow mechanism rather than a port.

| ECS | model | source |
|---|---|---|
| Bevy | the scheduler runs systems in parallel only when their declared accesses cannot conflict (archetype-level since the parallelism-strategy change); `par_iter_mut` splits one system's query into batches, each thread mutating only its own entities; no shared write to one component | [migration guide](https://cocalc.com/github/bevyengine/bevy/blob/main/release-content/migration-guides/parallelism_strategy_changes.md), [cheatbook par_iter](https://bevy-cheatbook.github.io/programming/par-iter.html) |
| flecs | `progress` puts the world in readonly mode so worker threads iterate safely; structural changes go to per-thread stages (command queues) merged at sync points; a `no_readonly` system leaves the mode | [manual (a fork's copy; official: flecs.dev)](https://github.com/NrdyBhu1/flecs/blob/master/docs/Manual.md), [Rust binding example](https://rust-digger.code-maven.com/src/flecs_ecs-0.1.3/examples/flecs/systems/system_immediate.rs) |
| EnTT | registry is not internally synchronized; the wiki's multithreading section describes running views over disjoint pools in parallel and leaves synchronization to the user (not re-read for this survey) | [Crash Course](https://github.com/skypjack/entt/wiki/Crash-Course:-entity-component-system) |
| Unity DOTS | a job-safety system rejects parallel writes through `ComponentLookup`; `NativeDisableParallelForRestriction` turns the check off on the user's promise that no two iterations write one entity | [attribute docs](https://docs.unity.com/en-us/engine/7000.0/script-reference/unity/collections/nativedisableparallelforrestrictionattribute.md), [ComponentLookup](https://docs.unity.com/en-us/engine/7000.0/script-reference/unity/entities/componentlookup1.md), [common errors](https://docs.unity3d.com/Packages/com.unity.entities@1.3/manual/common-errors.html) |
| MassEntity (a commercial engine's entity framework) | processors declare read/write access; deferred commands for structural change | not searched; from the framework's public documentation, unverified here |
| seqlock technique | Boehm, "Can seqlocks get along with programming language memory models?", MSPC 2012: make every value access atomic so the speculative read is not a data race | [record](https://researchr.org/publication/Boehm12), DOI 10.1145/2247684.2247688 (paper body not read; the protocol here is the standard formulation) |

The closest analogue to this feature is Unity's `NativeDisableParallelForRestriction` (an unchecked promise);
`SharedView` replaces the promise with a type that has no plain read.

## Unverified / open

* Only Windows x86-64 measured and tested; ARM (consoles, phones, headsets) relies on the fences in `shared.rs` and the
  loom model, neither run there.
* `Vec::as_ptr` provenance for the in-place atomic store: the call returns the allocation's own pointer and forms no slice reference, so write provenance is kept; a strict
  aliasing-model checker (Miri) has not been run.
* Handle-carrying components and the replication change tracker are not lock-free (documented above).
* Journal overflow (a full ring or a staging lane) is reported as `Overflowed`; readers must keep up or rescan.
* `world_state` fails 2 tests on `gpu/vram.rs` statics and `scenedb_impl --lib` fails
  `classify_with_undrained_transitions_panics_in_debug` in release: both exist without this branch (the second is the
  known release-only `should_panic`).
* Follow-up: the collab net thread (`ui_level_editor/src/core/collab/core.rs`) is not switched; it holds
  `Arc<RwLock<SceneDb>>`, so it needs a `SharedWorld` inside `SceneDb` first.
* Review fixes (Copilot, PR 98), all in this branch with tests: the stripe sequence is 64-bit (a 32-bit one repeats
  after 2^31 writes to a hot stripe); stripes are keyed by entity index, so components of one entity that share a GPU
  buffer row are serialised; a despawned slot's stale row is rejected by checking the archetype row's entity; the
  stripe is released on unwind (`Held` guard); the gate refuses to count past 2^31 leaked guards; the journal drain
  runs to each lane's claimed position (waiting for an in-flight producer) instead of a fixed budget; only components
  with an open cursor are staged; the lanes are allocated on the first shared write; subscriptions are delivered in
  commit order under a per-stripe flag (callbacks must not write a row of their own stripe); `SharedPlain` now
  requires no padding bytes.
* `ObjectResolver` (`fn(&World, Entity) -> Entity`) is called with `&World` while shared writers may run; it must not
  read a component that is written shared. A safe resolver can break this; not enforced by a type.
* Linux (WSL, rustc 1.99.1, 32 cores) runs the same tests green; its hammer numbers have the same shape (shared 104M vs
  write-lock 7.8M at 4 disjoint writers) but `bevy_ecs` behind a lock is faster there than on Windows (19.8M), the
  single hot row at 4 writers is 9M for all three SceneDB paths against 20.7M for bevy's lock.
* CI builds in release and preloads the system SQLite: `profiling_impl`'s bundled SQLite is not resolved inside the
  shared library on Linux standalone (the engine process supplies it), and debug builds share generic instances
  between the shared libraries by symbol, which the implementation libraries do not export.
