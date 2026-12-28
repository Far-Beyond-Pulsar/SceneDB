# The API / implementation boundary: SceneDB fully migrated

Status: **approved by the owner, 2026-11-28 (D1-D4). SceneDB is migrated as described here**; what is still open is
in section 7. SceneDB is the template for profiling, WGPUI, the UI components, reflection and Helio.

## 1. The model

```text
engine, plugins ──> scenedb_api (dylib) ──loads──> scenedb_impl (cdylib)
                    public API                     everything else
                          ▲                               │
                          └──────── links, for the same types
```

- **`scenedb_api`** is the shared library itself (`crate-type = ["dylib"]`, file name `scenedb_api.<ext>`): public
  types, public signatures, tables of function pointers, and code the compiler must build with a caller's types.
  There is no wrapper crate. It anchors the lower shared libraries (`use profiling_dylib as _;`, and the reflection
  and WGPUI ones under their features). Dependents name it `pulsar_scenedb = { package = "scenedb_api", .. }`.
- **`scenedb_impl`**: all other code and all state. Nothing depends on it.
- A call passes the real Rust types through a function pointer. Nothing is converted, copied or serialized.
- Libraries are loaded once and never unloaded. The per-call "loaded?" check stays.

## 2. What goes where

| Code | Side |
|---|---|
| Public types, including any private type a public type holds by value | dylib (`scenedb_api`) |
| Public non-generic function | signature in the dylib, body in `impl` |
| Generic function or generic `impl` block | dylib (the compiler needs it) |
| Non-generic work a generic function needs | body in `impl`, reached through a `#[doc(hidden)]` entry |
| Types used only inside implementations | `impl` |
| Trait impls (`Drop`, `Clone`, ...) on public types | dylib, one line calling through the table |
| `static` and `thread_local!` | `impl` |
| Trivial accessor: one field read or bit operation (`Handle::index`) | dylib (decision D1) |

Two consequences of Rust's rules:

- `impl` cannot add methods to a dylib type. A private method becomes a free function in `impl`
  (`fn is_live(this: &HandleRegistry, ..)`).
- A field `impl` reaches becomes `#[doc(hidden)] pub`. It is not API.

## 3. Layout and direction (owner, 2026-11-28)

**The existing crate became the implementation** (`scenedb_impl`); the thin `scenedb_api` holds only what must be
public.

```text
SceneDB/crates/
  scenedb_api/           the dylib: types, public signatures, boundary! tables, generic code; tests, benches
  scenedb_impl/          the former pulsar_scenedb: bodies stay where they were; unit tests of internals
  pulsar_scenedb_derive/ the derive
```

- Types are defined once, in the API. Private fields the implementation reaches are `#[doc(hidden)] pub`. Fields of
  a type that implements `Deref` get names that cannot hide the target's (`Mut`'s `__guard_value`).
- `impl World { .. }` in the implementation is `impl WorldImpl for World { .. }`, a trait private to it. A method
  that has an API forwarder is named `imp_<name>` there, because an inherent method wins over a trait method:
  `x.name()` would cross the table again. Free functions need no rename (a local item shadows the glob import).
- **Check after any change:** mark the forwarders `#[deprecated]` in `pulsar_boundary` for one `cargo check -p
  scenedb_impl`; every warning is a call from the implementation that crosses the table. It must report none. It
  does not see trait impls that forward (`Default` calling `new`), nor generic API code the implementation
  instantiates, whose hidden entries it calls through the table.
- A unit test binary of the implementation installs its own table before the tests (`src/lib.rs`), so it never
  loads the library as a second copy.

### Features

| Feature | Dependencies it owns |
|---|---|
| (always) | `pulsar_boundary` (`libloading`), `profiling`, `profiling_dylib`, `ahash`, `inventory`, the derive |
| `reflection` (default) | `pulsar_reflection`, `reflection_dylib`, the derive's `pulsar_reflection_codegen` |
| `gpu` (implies `reflection`) | `wgpu`, `wgpui_dylib`, `serde_json` |
| `telemetry` (implies `gpu`) | `serde`; in the implementation also `socket2` |

`scenedb_impl` has the same features, forwarding to the API's. A compile-time assertion (`scenedb_api::FEATURES`)
refuses a build where the sets differ; `tools/plugin_builder` enables on the implementation what its package
selection gives the API.

## 4. Shared wiring

Every library repeats the same two things. Only these are shared:

| Repeated | By hand today | Shared form |
|---|---|---|
| Find, load once, never unload, check the build, explain a failure | `boundary.rs`, ~80 lines | `load!` |
| Each function: table field, forwarding method, table value, body | four places | declaration plus body |

One small crate, **`pulsar_boundary`**, with **`macro_rules!` only**: no proc macros, no build scripts, no
registries, no knowledge of any library. Target: under 300 lines.

In the dylib, a module declares its boundary once; this reads like the API it is:

```rust
pulsar_boundary::boundary! {
    table RegistryApi in registry;          // field of the root table
    impl HandleRegistry {
        /// Allocate a slot pointing at `row`.
        pub fn allocate(&mut self, row: u32) -> Handle;
        /// Current row for a handle. None if stale.
        pub fn row_of(&self, handle: Handle) -> Option<u32>;
    }
}
```

It generates `struct RegistryApi { .. }` and the forwarding methods. In `impl`, the code stays plain Rust:

```rust
pub(crate) const API: RegistryApi = RegistryApi { allocate, row_of };

fn allocate(this: &mut HandleRegistry, row: u32) -> Handle { /* body */ }
fn row_of(this: &HandleRegistry, handle: Handle) -> Option<u32> { /* body */ }
```

The compiler enforces the pairing: a missing entry or a different signature does not compile. Adding a function
means one declaration, one body and its name in `API`.

Root table and loading, once per library:

```rust
pulsar_boundary::load! {                    // dylib: api(), the loader, the build anchor
    library: "scenedb_impl",
    tables: { registry: crate::registry::RegistryApi, world: crate::world::WorldApi },
}
pulsar_boundary::export!(entry, scenedb_api::boundary, API);   // impl: the exported symbol, anchor call
```

**Not shared:** what a library puts in its tables, its types, its tests. No generated bodies.

**Gate before adopting it:** rewrite `HandleRegistry` with the macros. Keep them only if (a) the declarations
handle `&self`, `&mut self`, `self`, no receiver, returned references with lifetimes, and docs and `cfg`
attributes without special cases; (b) a mistake gives a compile error that points at the declaration or body;
(c) the expanded call is the same as the hand-written one. Otherwise keep it written by hand and share only
loading. This is unproven.

**Home:** it sits below all six, so it should be its own small repository (decision D2).

## 5. SceneDB specifics

- **State** (about 25 globals) moves to `impl` with the module that owns it.
- **Generic code that reads state** crosses once. `component_id::<T>()` is the hot one: today it reads a
  thread-local cache, then `World::get::<T>` uses the result. As planned, the cache moves to `impl` and
  `component_id` makes one call with the `TypeId`, name, size and alignment. That adds one call to `get`; it is
  measured before and after (decision D3).
- **Registration lists** (`inventory`): the `collect!` declarations stay in the dylib, because plugins' `submit!`
  must reach them; `impl` reads them through the dylib it links. `Handle`'s own reflection registration also stays
  with the type, so reflection sees it before the implementation is loaded.
- **`runtime.rs`** exists to share state between copies of SceneDB in different binaries. With one dylib and state
  in `impl`, it should have no purpose. Delete it only when nothing links a second copy (games and static builds,
  section 7).
- **Third-party packages:** `wgpu`, `ahash` and reflection stay, because public types and signatures use them.
  `socket2` leaves with telemetry. What SceneDB's migration removes from consumer builds is mainly **its own
  implementation code**.

## 6. How the migration was done

In one pass: a throwaway rewriter moved types, wrote the `boundary!` declarations and tables and turned the
`impl` blocks into private traits; generic code and its helpers were then resolved from the compiler's errors.
`boundary!` gained two forms: `impl<'a> Type<'a>` and `unsafe free`.

## 7. Open before SceneDB can be called finished

- **Games and the static build** also use SceneDB. Packaging must ship `scenedb_impl`, and the static build has no
  dylib for it to link. Either the static build links the implementation directly (a second way to fill the same
  table, with `scenedb_impl` also built as a library crate), or it is dropped (decision D4).
- **Debug builds** of the shared libraries do not link on Windows ARM64 (the `wgpui_dylib` export limit). Until the
  WGPUI migration relieves it, SceneDB is built and tested in release.
- **macOS and Linux** are untried.
- **Build scripts that use SceneDB** (`pulsar_game`, `pulsar_script_conformance`) link the shared dylibs. The
  release `build-override` in Pulsar's `Cargo.toml` makes Cargo build each library once; with another profile the
  host and target copies have one file name. A debug `cargo check` still has to link `wgpui_dylib` for them, which
  fails (`LNK1189`).
- **A package selection without `tools/plugin_builder`** (`cargo check --workspace`) has to enable the API's
  features on the implementation itself (`--features scenedb_impl/telemetry`).
- **Doctests** (including the `compile_fail` tests of the frame phases) do not run: Cargo runs none for a dylib.
  `cargo test -p scenedb_impl --doc` runs the implementation's own, which link it in with `install_static`.
- **Builds that do not use `plugin_builder`** (`just build`) do not build `scenedb_impl`.

## 8. Checks at every step, and "done"

1. SceneDB's tests pass through the loaded `impl`.
2. The workspace check passes; the lockfile has no unexpected change (the `wgpu` branch can float).
3. The release plugin build and `tools/load_tester` pass.
4. `scenedb_impl` is not in the editor's `cargo tree`.
5. **Rebuild reliability:** change only a body, rebuild only `scenedb_impl` with the same package selection as the
   full build, and run the unchanged binaries.
6. A mismatched build is refused at load (not tested yet).
7. Benchmarks of the hot paths touched, against the previous step.

**Done** means every non-generic body and every global is in `impl`; each exception left in the dylib is listed
with its reason; lines on each side are reported; and the editor runs a project.

### Build rule

`scenedb_dylib`'s hash depends on how Cargo resolves it. Build `scenedb_impl` with the same package selection as
the engine (`plugin_builder` does). The build check compares crate hashes, **not source**: a changed struct layout
can keep the same hash. After changing a shared type, rebuild both sides.

## 9. Template for the other five

1. Inventory: public, generic, globals, registrations, third-party types in public signatures.
2. Create `<name>_impl`; `load!` and `export!`.
3. Move leaf modules, then state, then the core, then GPU or platform code.
4. Run section 8 at every step.
5. One library at a time, bottom-up where it matters; each gets approval before the next starts.

Each may expose something SceneDB does not (GPUI's closure-heavy API above all). A new mechanism goes into
`pulsar_boundary` only when a second library needs it.

## 10. Decisions

| | Question | Recommendation |
|---|---|---|
| D1 | May trivial accessors stay in the dylib? | Yes, only one field read or bit operation: calling out costs more than the work. Each is listed: `World::is_alive`, `has_column_id`, `get_erased` and `get_erased_mut`, which every typed read and write of a component asks |
| D2 | Where does `pulsar_boundary` live? | In the Pulsar-Profiling repository (`crates/pulsar_boundary`), the lowest shared library, so every library reaches it by git. A path that leaves a repository breaks its git consumers (#97). Its own repository remains possible |
| D3 | Accept one extra call in generic paths such as `World::get`, so the id cache is `impl` state? | The cache is `impl` state and there is no extra call: the root table holds a reference to it (`component_ids`), and the API reads it in place |
| D4 | Games and the static build | Games ship `scenedb_impl`; the static build links the implementation directly. Prototype both in step 0, because they shape the macros |
