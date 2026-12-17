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
  | change journal | lock-free staging: 8 lanes of bounded multi-producer queues chosen by entity index; the next journal access (`record`, `read`, `open`), which holds the journal mutex, drains them first, so an entity's insert / mutate / remove order is exact. A full lane falls back to the mutex (which drains before appending) |
  | object subscriptions | callbacks get a copy of the value just written, never the shared slot |
  | handle ledger | not supported (type contract) |

* **Cost to code that does not use it: none on the data paths.** `get`, `get_mut`, `insert`, queries read the same
  memory with the same instructions. A *journaled* write on the existing paths pays one relaxed load of a flag (false until
  a shared writer has ever staged a record). Measured below.

## Tests

`tests/shared_access.rs` (stress, fixed operation counts): torn reads (4 writers x 200k, 3 readers checking an 8-word
value), odd-sized (7-byte) values, atomic `update` from 4 threads (200k increments, exact), journal (one entry per write;
an entry is never seen before its value), exact journal order across shared and exclusive writes, a full staging lane
(20 000 writes to one entity, none lost), structural change racing shared writes (migrations between archetypes and column
growth while 8 threads write; nothing lost across a move), subscribers see consistent values, and an exclusive acquirer
is not starved by 8 saturating writers (worst wait < 50 ms over 500 acquisitions).
`tests/shared_loom.rs`: the seqlock protocol model-checked with loom (1 writer + 1 reader, and 2 writers; preemption
bound 3). `tests/shared_gpu_mirror.rs` (`--features gpu`, needs a GPU): 4 threads write 8 mirrored rows 2 000 times each,
then the GPU buffer is read back and must equal the CPU row for every row. `examples/shared_hammer.rs` is the long-running
application (below). Not done: Miri (boundary dylib), ThreadSanitizer (nightly only here), any non-x86 run.

## The hammer (measurements)

`cargo run -p scenedb_api --example shared_hammer -- --secs 1.5 --repeats 3 --writers 1,2,4,8` (see its header). Per
cell: W writer threads (8-word values), one observer (continuous reads, checks every value), one frame thread (takes
exclusive access every ~250 us, reads all entities, holds 20 us, records the wait). Disjoint = each writer owns its
entities; hot = all writers hit one entity. Any torn read or lost write fails the run. Machine: 32 logical cores,
Windows, release; each cell is the median of 3 runs of 1.5 s. Treat < 15 % as noise.

Writes per second, all writers combined. "shared + journal" has a consumer: the frame thread drains the journal every frame, as a renderer does. Journal records are staged on 16 lanes chosen by the writing thread; the gate leaves with a release decrement; an unwatched world skips the subscription call.

| writers | before (write lock + `get_mut`) | shared | shared + journal | bevy_ecs `RwLock<World>` | raw seqlock, no ECS, no lock |
|---|---:|---:|---:|---:|---:|
| 1 disjoint | 12.0M | 26.7M | 15.4M | 12.2M | 66M |
| 2 disjoint | 9.4M | 54.7M | 28.7M | 9.3M | 124M |
| 4 disjoint | 6.2M | 107M | 34.2M | 7.1M | 284M |
| 8 disjoint | 3.6M | 206M | 23.9M | 4.7M | 709M |
| 1 hot | 15.5M | 47M | 28.4M | 14.1M | 180M |
| 8 hot | 3.7M | 3.9M (3.9-7.2M over runs) | 3.5M | 4.6M | 12.7M |

Frame thread (renderer) wait for exclusive access, p99, 8 disjoint writers: before 44.8 us, shared 2.3 us, shared +
journal 153 us (bevy 36.7 us). Write p99 at 8 disjoint writers: before 39.6 us, shared 0.3 us, bevy 23.4 us. Observer
reads at 8 disjoint writers: before 0.47M/s, shared 15.7M/s. The full table is the application's output (about 4 min).

### Where SceneDB wins

Disjoint rows scale with writers (28M -> 195M/s) while a write-locked world falls (14.7M -> 3.6M/s), 55x at 8 writers;
write tails are three orders lower; the renderer's wait is smaller than before. Even one writer is 1.9x the old path (the
exclusive gate it replaces cost more than the sharded one).

### Where it loses (honest)

* **Against a raw seqlock array with no ECS and no lock SceneDB is 2.3x-3.3x slower** (e.g. 195M vs 644M at 8 disjoint
  writers): the price of entity lookup, the sharded gate (two `SeqCst` read-modify-writes per op) and the hook checks. The
  earlier "within noise of raw" claim was made against a raw array that took a `std` `RwLock` per operation; it was not the
  upper bound.
* **One hot row, 8 writers**: 3.8M, equal to the old locked path and below bevy behind a lock (4.9M) and the raw seqlock
  (11.7M). The stripe CAS convoys; there is no fix short of not writing one row from 8 threads.
* **The journal still costs about 9x at 8 writers** (206M -> 23.9M): lanes remove the shared counter, but each record
  is still a slot claim plus stamp, and the drain (under the journal mutex, at the next read) is single-threaded. It scales
  (18M -> 33M) and beats the old path, but it is the dominant cost of an observed component. The replication change
  tracker, if attached, is still one mutex.
* **Frame wait with the journal on** is worse than without (p99 153 us at 8 writers; max 0.5 ms): not understood. The frame
  thread does not touch the journal; suspected cache and scheduler pressure from the drains. Unresolved.
* bevy_ecs cannot write one component from threads outside its schedule except behind a lock; that row is "the best a
  lock-wrapped ECS does", not a claim about its scheduler. Flecs, EnTT, DOTS and MassEntity were not run (no offline
  build of them here); the survey below is design only. None of them offers this operation, so there are no published
  numbers to match.

### Existing paths: before / after (`benches/existing_paths.rs`)

The same bench binary built on commit 4fb8cf6 ("before") and on this branch ("after"), run from separate folders and
alternated, 3 rounds, criterion means (the machine was busier than for the earlier run, so absolute values differ):

| path (x4096 unless noted) | before | after |
|---|---:|---:|
| `get` | 25.4-43.5 us | 25.4-27.2 us |
| `get_mut` | 158-165 us | 151-159 us |
| `get_mut` + journal on, drained each pass | 245-255 us | 237-239 us |
| `insert` in place | 76-91 us | 77-81 us |
| 2-component query | 2.27-2.34 us | 2.28-2.33 us |
| spawn + 2 inserts x256 | 23.2-24.0 us | 23.2-24.4 us |

Unchanged within noise (the 43.5 us first "before" `get` is a cold-start outlier).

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
* Journal ring overflow (65 536 entries) is the existing `Overflowed` behaviour; readers must keep up or rescan.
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
