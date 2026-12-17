# Shared-reference component access

`SharedWorld` / `SharedView` (`scenedb_api/src/shared.rs`): write and read fixed-size plain-data components (first
`Transform`-like values) from several threads through a *read* lock, while a renderer or anything else that needs
`&mut World` takes the write lock as before. Structural changes (spawn, despawn, add/remove component, column growth)
are unchanged and still need `&mut World`.

## API

```rust
unsafe impl SharedPlain for Xf {}            // Copy, no Drop, no handles, size % 4 == 0, align >= 4 (const-asserted)
let world = SharedWorld::new(world);

world.shared().write(e, Xf { .. })?;         // any number of threads at once
world.shared().update::<Xf>(e, |v| v.x += 1.0)?;   // atomic read-modify-write, closure runs inside the row's stripe
let v: Xf = world.shared().read(e)?;         // never torn
let w: &mut World = &mut *world.exclusive(); // everything else: get, query, spawn, GPU flush
// or, inside one phase of a frame, with no lock: let view = world.shared_view();  (borrows &mut World)
```

### Compile-time enforcement

The one contract that cannot be checked by the callee is *no plain `&T` of a component while a shared writer may run*
(`get` and queries hand out `&T`). It is a type error instead of a rule:

- the raw calls on `World` are `pub(crate) unsafe`;
- `SharedView` (what `SharedWorld::shared()` and `World::shared_view()` give) has `write`, `update`, `read`,
  `is_alive` and the change-journal calls, and **no** `get`, no query and no `Deref` to `World`;
- a plain `&World` is reachable only through `SharedWorld::exclusive()` (write lock, excludes every view) or while no
  view exists (`shared_view` holds the `&mut World` borrow for the view's life).

Unchecked by the compiler: that a type's `SharedPlain` impl is true (no handle fields; debug-asserted); `update`
closures must be short and not touch the world. Doc tests of the two `compile_fail` examples do not run (the crate is a
`dylib`).

## Design

* **Storage unchanged.** The value is overwritten in place in its archetype column (`Vec<T>`). No field is added to a
  column, row or entity slot. The only addition to `World` is `shared_stripes: OnceLock<..>`, created by the first shared
  call and read by nothing else.
* **Per-row seqlock, striped.** 1024 cache-line-sized `AtomicU32` sequences per world; a row maps to a stripe by hashing
  the address of its value (stable while any `&World` exists). Writer: CAS even -> odd (acquire), release fence, value as
  relaxed `u32` stores, store next even (release). Reader: load (acquire), relaxed `u32` loads, acquire fence, reload,
  retry if changed or odd. Every access to the value is atomic, so there is no data race in the language's sense
  (Boehm, MSPC 2012). Two rows on one stripe share it: a retry or a short wait, never a wrong value.
* **Write hooks**, in the same order as `get_mut` minus the handle ledger:

  | hook | made safe by |
  |---|---|
  | GPU mirror upload | inside the stripe (mirror and row agree on the last writer); the mirror's buffers are internally locked |
  | change tracker | its existing `Mutex` |
  | change journal | its existing `Mutex`, recorded after the value is published: whoever sees an entry reads that write or a later one |
  | object subscriptions | callbacks get a copy of the value just written, never the shared slot |
  | handle ledger | not supported (type contract) |

* **Cost to code that does not use it: none.** `get`, `get_mut`, `insert`, queries read the same memory with the same
  instructions. Measured, section "Existing paths" below.

## Tests

`tests/shared_access.rs` (stress, fixed operation counts): torn reads (4 writers x 200k writes, 3 readers checking an
8-word value), atomic `update` from 4 threads (200k increments, exact), journal (one entry per write; an entry is never
seen before its value), structural change racing shared writes (migrations between archetypes and column growth under the
write lock while 8 threads write; no write is lost across a move), subscribers get consistent values. `examples/shared_hammer.rs`
is the long-running application (below). Not run: loom (the stripe uses `AtomicU32::from_ptr` on column memory, which
loom cannot model), Miri (the crate is a boundary dylib), ThreadSanitizer (nightly only here).

## The hammer (measurements)

`cargo run -p scenedb_api --example shared_hammer -- --secs 2 --writers 1,2,4,8` (see its header). Per cell: W writer
threads (8-word values), one observer thread (continuous reads, checks every value), one frame thread (takes exclusive
access every ~250 us, reads all entities, holds 20 us, records the wait). Disjoint = each writer owns entities; hot = all
writers hit one entity. Any torn read or lost write fails the run. Machine: 32 logical cores, Windows, release,
2 s per cell, one run (numbers vary a few percent; treat < 15 % as noise).

| writers | before (RwLock write + `get_mut`) | shared | shared + journal | bevy_ecs `RwLock<World>` | raw seqlock, no ECS |
|---|---:|---:|---:|---:|---:|
| 1 disjoint | 14.0M/s | 12.4M | 10.9M | 12.5M | 16.6M |
| 2 disjoint | 11.3M | 17.4M | 10.9M | 11.5M | 19.6M |
| 4 disjoint | 6.6M | 17.9M | 8.0M | 8.6M | 21.1M |
| 8 disjoint | 5.0M | 19.8M | 5.7M | 6.3M | 18.9M |
| 1 hot | 13.5M | 18.8M | 13.9M | 13.3M | 16.4M |
| 8 hot | 5.1M | 8.4M | 5.8M | 6.2M | 8.9M |

Writes per second, all writers combined. Observer reads/s at 8 disjoint writers: before 0.54M, shared 2.7M, shared +
journal 17.7M, bevy 0.61M, raw seqlock 2.4M. Write p99 at 8 disjoint writers: before 16.9 us, shared 1.5 us, bevy 12.2 us.
Full table: run the application (about 90 s).

### Where SceneDB wins

Past two writers the shared path scales (12 -> 20M/s) while a write-locked world falls (14 -> 5M/s), 4x at 8 writers;
write tail latency is 10x lower; the observer thread reads 5x more. It matches the hand-rolled seqlock array within
noise at 8 writers and is within 1.3x of it at 1-4.

### Where it loses (honest)

* **One writer, disjoint rows: slower than the write lock** (12.4M vs 14.0M; 10.9M with a journal). The shared write
  pays the stripe hash, a CAS, a copy in and out, and (journal on) a mutex push. The gain is only when threads overlap.
* **The journal is a serial point.** `shared + journal` is not faster than the locked path at 4+ writers (8.0M vs 6.6M at
  4, 5.7M vs 5.0M at 8): every write takes the journal's `Mutex`. A lock-free ring would fix it; not built.
* **The frame thread waits longer for exclusive access.** With writers saturating the read lock, the lock-holder (the
  renderer) waits p99 224 us at 8 writers, against 31 us for the old path (writers there queue behind it). The old path
  stalls the *writers*; this one can stall the *renderer*. In the hammer the writers run 100 % duty; a network thread at
  125 Hz will not, but the lock is `std::sync::RwLock` and its fairness is the platform's. Fix if it matters: a
  write-preferring lock or an epoch gate in `SharedWorld::exclusive`.
* **Hot single row, 8 writers**: 8.4M, roughly the raw seqlock (8.9M); both are limited by one cache line.
* bevy_ecs cannot write one component from threads outside its schedule except behind a lock; the number is "the best a
  lock-wrapped ECS does", not a claim about its scheduler (which runs systems with disjoint access in parallel and needs
  no lock inside them). Flecs, EnTT, DOTS and the MassEntity framework were not run here; the survey below is design only.
  No published numbers for concurrent same-component writes exist for any of them (none offers it); there is nothing to
  match.

### Existing paths: before / after (`benches/existing_paths.rs`)

Same bench binary on `main` and on this branch, built into separate folders and alternated (3 rounds each, criterion
means):

| path | before | after |
|---|---:|---:|
| `get` x4096 | 25.2-25.9 us | 25.1-25.8 us |
| `get_mut` x4096 | 133-138 us | 134-137 us |
| `insert` in place x4096 | 75.5-76.9 us | 75.4-79.4 us |
| 2-component query | 2.31-2.39 us | 2.29-2.32 us |
| spawn + 2 inserts x256 | 23.1-23.3 us | 23.4-23.6 us |

Unchanged within noise. (A first single "after" reading of `get` 44 us was noise; alternating removed it.)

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

* Only Windows x86-64 measured; weaker memory models (ARM) rely on the fences in `shared.rs`, untested here.
* `Vec::as_ptr` provenance for the in-place atomic store: sound in practice (the allocation is ours); a strict
  aliasing-model checker has not been run.
* GPU mirror under shared writes: hooks are wired and compile (`--features gpu`), and the mirror is `Sync`, but no test
  drives a live mirror from several writer threads.
* Journal ring overflow under shared write rates (65 536 entries) is the existing `Overflowed` behaviour; readers must
  keep up or rescan.
* Follow-up: the collab net thread (`ui_level_editor/src/core/collab/core.rs`) is not switched; it holds `Arc<RwLock<SceneDb>>`,
  so it needs a `SharedWorld` inside `SceneDb` first.
