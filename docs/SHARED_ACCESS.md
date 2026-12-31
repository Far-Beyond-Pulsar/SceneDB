# Shared-reference component access

`SharedCell<V>`, `SharedComponent`, `SharedView`, `SharedWorld` (`scenedb_api/src/shared.rs`): write plain-data
components through `&World` from several threads, while anything holding `&World` reads them. Structural changes
(spawn, despawn, add/remove component, column growth) still need `&mut World`. The design (storage, seqlock, write
hooks, batches) is documented at the top of `shared.rs`; moving readers over is `docs/SHARED_READERS.md`.

## Tests

`tests/shared_access.rs` (stress: torn reads, plain `get`/query/`get_dyn` reads under an `RwLock` beside writers,
journal and tracker completeness, despawn/index reuse, batches), `tests/shared_loom.rs` (seqlock and the dirty-mark
handshake), `tests/shared_gpu_mirror.rs` (`--features gpu`: mirror equals the row, batches uploaded whole),
`crates/ecs_comparison/examples/shared_hammer.rs`. Not done: Miri, ThreadSanitizer.

## The hammer (measurements)

`cargo run --release -p ecs_comparison --example shared_hammer -- --secs 1.5 --repeats 3 --writers 1,2,4,8` (see its
header). Per cell: W writer threads (8-word values), one observer (continuous reads, checks every value), one frame
thread (takes exclusive access every ~250 us, reads all entities, holds 20 us, records the wait). Disjoint = each
writer owns its entities; hot = all writers hit one entity. Any torn read or lost write fails the run; none occurred.
Machine: 32 logical cores, Windows 11, release, 2026-12-17, a busy desktop. Each figure is the median of three
whole runs of the application, each cell inside a run being the median of 3 x 1.5 s. Treat < 15 % as noise.

Writes per second, all writers combined. "exclusive lock" is `RwLock<World>` with `get_mut`. "batched" is
`SharedWorld::write_many` (one gate entry per run of 32 writes here). "+ journal" has a consumer: the frame thread
drains the journal every frame, as a renderer does; "+ coalesced" is the same with `open_change_cursor_coalesced`.

| writers | exclusive lock | shared | shared, batched | + journal | + coalesced journal | bevy_ecs `RwLock<World>` | raw seqlock, no ECS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 disjoint | 14.6M | 25.7M | 30.4M | 8.8M | 22.0M | 11.6M | 74.7M |
| 2 disjoint | 9.1M | 54.0M | 68.4M | 17.6M | 43.5M | 10.0M | 146.1M |
| 4 disjoint | 6.2M | 110.7M | 149.3M | 34.7M | 103.9M | 7.3M | 293.6M |
| 8 disjoint | 3.5M | 230.0M | 335.1M | 31.4M | 209.9M | 5.1M | 616.7M |
| 1 hot | 15.2M | 44.5M | 66.5M | 9.0M | 44.6M | 12.7M | 186.7M |
| 2 hot | 9.4M | 25.7M | 41.8M | 16.8M | 24.4M | 10.3M | 41.6M |
| 4 hot | 6.2M | 15.5M | 26.9M | 13.5M | 15.5M | 7.3M | 21.9M |
| 8 hot | 3.7M | 5.0M | 8.2M | 5.2M | 5.4M | 4.9M | 12.1M |

(median of three runs of the application; the hot-row cell at 8 writers varied between 5M and 8M across runs.)

At 8 disjoint writers: frame (renderer) wait for exclusive access, median 0.8 us shared and coalesced against 2.3 us
exclusive lock (bevy 1.1 us, plain journal 1.4 us). The 99th percentile is at this desktop's scheduler-noise floor and
moves between runs (shared 3-30 us, exclusive lock 43-46 us, bevy 28-31 us): compare medians. Write p99: exclusive lock
38.2 us, shared 0.3 us, batched 0.09 us, bevy 22.4 us. Observer reads: exclusive lock 0.5M/s, shared 15.3M/s.

### Bulk pass against other ECSs (`crates/ecs_comparison/examples/bulk_compare.rs`)

One pass overwriting a 32-byte component on 1 000 000 entities, as parallel as each engine allows, each used as its own
documentation does this job (bevy_ecs `iter_mut` / `par_iter_mut`, hecs `query_mut` / `iter_batched` + rayon,
legion `for_each_mut` / `par_for_each_mut`, shipyard `iter` / `par_iter`, Flecs `query.each`; the rayon-based ones
share one global pool of N threads, bevy has its own pool of N). Millions of entities per second, median of 5 runs of
15 passes:

| engine / mode | 1 thread | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| SceneDB `query_items` (1 thread) | 1243 | 1217 | 1141 | 1261 |
| SceneDB `par_for_each` | 1388 | 1396 | 2418 | 2847 |
| bevy_ecs `iter_mut` (1 thread) | 930 | 854 | 908 | 933 |
| bevy_ecs `par_iter_mut` | 971 | 1240 | 1428 | 1607 |
| hecs `query_mut` (1 thread) | 1183 | 1149 | 1166 | 1104 |
| hecs `iter_batched` + rayon | 1228 | 2112 | 2371 | 1565 |
| legion `for_each_mut` (1 thread) | 1283 | 1307 | 1309 | 1361 |
| legion `par_for_each_mut` | 1320 | 1970 | 2551 | 1907 |
| shipyard `iter` (1 thread) | 1314 | 1319 | 1282 | 1335 |
| shipyard `par_iter` | 1280 | 1814 | 2246 | 1577 |
| Flecs `query.each` (1 thread) | 1253 | 1272 | 1303 | 1325 |

SceneDB's single-thread query is level with the best single-thread passes. `par_for_each` runs on a parked worker
pool kept by the implementation; each thread starts on its own contiguous run of 4 096-row chunks, so the same thread
meets the same rows pass after pass and finds them warm in its cache, and a thread that finishes early takes chunks
from the others. It leads at 8 threads, is level with legion at 4, and trails hecs and legion at 2 (1 396M against
2 112M and 1 970M). The data fits in cache, and the spread of every engine from run to run is 20-40 %. Not run: EnTT and
Unity DOTS.

### Where SceneDB wins

Disjoint rows scale with writers (25.7M -> 230M/s) while an exclusively locked world falls (14.6M -> 3.5M/s), 66x at 8
writers; write tails are two to three orders lower; observers read 30x more. Even one writer is 1.8x the locked path.
A coalesced change cursor keeps 91 % of that rate (210M against 230M) where a plain journal keeps 14 %.

### Where it does not win

* **A raw seqlock array with no ECS and no lock is 1.8x-2.7x faster** (617M vs 335M batched, 230M plain at 8 disjoint
  writers): the entity lookup, the gate and the hook checks. Entering the gate is two `SeqCst` read-modify-writes per
  guard; `write_many` pays them once per 64 writes.
* **One hot row, 8 writers**: about 5M (8M batched), level with bevy behind a lock and below a plain-spin raw seqlock
  (12M); the row lock backs off exponentially (capped at 16 pauses). One cache line is the limit.
* **A plain change cursor costs about 7x at 8 writers** (230M -> 31M): each record is a slot claim plus stamp and the
  drain is single-threaded. A coalesced cursor does not: it delivers each changed entity once per read, not each write.
* **A coalesced cursor does not preserve write order or count**: between two reads, many writes to an entity are one
  `Mutated`, delivered in entity-index order; insert and remove records keep their exact order.
* **Parallel bulk passes at 1-2 threads** trail hecs and legion (above).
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

* The per-row cell implementation has not been compiled or run yet.
* Only Windows x86-64 has been measured; ARM relies on the fences in `shared.rs` and the loom models.
* No Miri or ThreadSanitizer run.
* Telemetry raw-byte rows copy a shared cell with 32-bit atomic loads; the 64-bit sequence inside it is then read at
  a different width than it is written (debug view only; the values are not used).
* Journal overflow is reported as `Overflowed`; readers must keep up or rescan.
* The collab net thread (`ui_level_editor/src/core/collab/core.rs`) is not switched to shared writes.
* Before this branch, `world_state` failed 2 tests on `gpu/vram.rs` statics and `scenedb_impl --lib` failed
  `classify_with_undrained_transitions_panics_in_debug` in release.
