# Migrating readers to shared-writable components

A component written through `&World` is stored as a `SharedCell<V>` (or a named newtype over one). The only
read through `&` is `load()`, an atomic whole-value copy, so a plain `&V` cannot be taken from a shared borrow and
old field reads stop compiling. Follow the compile errors.

## Which types

| Type | Shared | Why |
|---|---|---|
| `pulsar_scene_model::components::Transform` (object, parent-relative) | **yes** | gizmo drag (`interaction/drag_update.rs` via `set_world_transform`), nudge (`interaction/nudge.rs`), the inspector and AI tools (`scene_edit::set_transform`), class child relayout, collaboration, physics writeback |
| `Visibility`, `Name`, `Parent`, `Selected`, component property structs | no | edited rarely, or hold strings/vectors (cannot be `SharedPlain`); stay under the write lock |

Add another type only when something writes it at interaction rate.

## Declaring it

```rust
// before
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform { pub position: [f64; 3], pub rotation: [f32; 3], pub scale: [f32; 3] }

// after
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct TransformValue { pub position: [f64; 3], pub rotation: [f32; 3], pub scale: [f32; 3] }
// SAFETY: Copy, no handles, 24 + 12 + 12 bytes with no padding.
unsafe impl pulsar_scenedb::SharedPlain for TransformValue {}

pulsar_scenedb::shared_component! {
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Transform(TransformValue);
}
```

`Transform` keeps its name, so `ComponentId`, journal cursors, `#[component_methods] impl Transform` and the
hand-written GPU registrations stay. `Default` moves to `TransformValue`. `Transform` is no longer `Copy`.
Never insert a bare `TransformValue`: it is a different component.

## Read shapes

| Before | After |
|---|---|
| `let p = world.get::<Transform>(e)?.position;` | `let p = world.get::<Transform>(e)?.load().position;` |
| `world.get::<Transform>(e).copied()` | `world.get::<Transform>(e).map(\|t\| t.load())` (a `TransformValue`) |
| `for (e, t) in world.query::<&Transform>() { t.position }` | same query; `let t = t.load();` then `t.position` |
| `world.query::<(&mut Transform,)>()` on `&World` | `world.query_mut::<(&mut Transform,)>()` (needs `&mut World`); `t.get_mut().position` |
| `world.query::<&mut Anything>()` on `&mut World` | `world.query_mut::<&mut Anything>()` (every `&mut` query, shared or not) |
| `world.par_for_each::<&mut Transform>(0, \|t\| t.position[0] += 1.0)` | `... \|t\| t.get_mut().position[0] += 1.0)` (no atomics) |
| `world.get_dyn(e, cid)?.downcast_ref::<Transform>()?.position` | `...downcast_ref::<Transform>()?.load().position` |
| object subscriber: `value.downcast_ref::<Transform>()` | same downcast, then `.load()` |
| `fn position(&self) -> Vec3 { DVec3::from(self.position) }` | `DVec3::from(self.load().position)` |
| GPU dispatch: `TransformRow::from(unsafe { &*(data as *const Transform) })` | `TransformRow::from(&unsafe { &*(data as *const Transform) }.load())` |

Load once into a local and use the local. Two `load()`s may see two different writes.

## Write shapes

| Before (needs the write lock) | After, `&mut World` | After, shared (read lock) |
|---|---|---|
| `world.insert(e, Transform { .. })` | `world.insert(e, Transform::new(TransformValue { .. }))` | not possible: insert is structural |
| `world.get_mut::<Transform>(e)?.position = p` | `world.get_mut::<Transform>(e)?.get_mut().position = p` | `world.shared_view().update::<Transform>(e, \|t\| t.position = p)?` |
| `*transform = value;` | `transform.set(value)` | `world.shared_view().write::<Transform>(e, value)?` |
| many objects moved together | loop | `world.shared_view().write_batch::<Transform>(&[(e, v), ..])?` |

## How the engine's scene exposes writers

The scene is `SharedScene = Arc<RwLock<SceneDb>>`. No second lock and no `SharedWorld` are needed: the read guard
is the writer handle's source.

```rust
let scene = shared_scene.read();                 // concurrent with every reader and the renderer
let writer = scene.world.shared_view();          // &SharedView
writer.write_batch::<Transform>(&moves)?;        // at most MAX_BATCH (16 384) rows
```

* `SharedView` cannot spawn, despawn, insert or remove. Those keep `scene.write()`.
* A batch reaches the GPU whole or not at all, also when the renderer flushes under `read()`
  (`scene_renderer.rs` does). A `write()` holder sees it whole or not at all. Another `read()` holder, a journal
  consumer included, can see part of a batch and sees the rest on its next look.
* Rows written shared are uploaded by `flush_gpu_mirror`, not at the write. Flush through `World::flush_gpu_mirror`
  or `SceneDb::step`, not through the store directly.
* Open the renderer's and other "what changed" cursors on `Transform` with `open_change_cursor_coalesced`. A plain
  cursor still works but queues one record per write and overflows (rescan) under a long drag.
* The change tracker folds shared writes in when it is next locked: `drain`, `drain_with_world` and `revision` see
  them with no change to callers.
* Shared writes do not consult `MotionGate`; a shared writer that must respect it reads the gate first.

## Do not widen the exclusive sections

Today's concurrent plain readers stay under `read()`: after the migration they are safe there beside writers.
Do not "fix" a compile error by taking `write()`. The frame should need at most one short exclusive section, for
structural changes; the GPU flush runs under `read()`.

## Reader sites (found by search; the compiler is the authority)

Engine repository:

* `pulsar_scene_model`: `components.rs` (type, GPU dispatch), `transform_script.rs`, `hierarchy_transform.rs`,
  `pivots.rs`, `frames.rs`, `level_instances.rs`
* `engine_backend`: `scene/{mod,runtime_level,sublevels,sublevel_display}.rs`,
  `subsystems/render/helio_renderer/{renderer,animated_content,interaction}.rs`,
  `interaction/{drag_update,nudge,proxy,picking,math,tests}.rs`, `services/core_project_builder/templates.rs`
  (generated code), `tests/transform_motion_gate.rs`
* `ui_level_editor`: `core/scene_edit/{mod,objects,classes,origin,create,default_level}`, `core/collab/{core,watch}.rs`,
  `core/native_scripts.rs`, `state/scene.rs`, `ui/{selection,save,hierarchy,viewport/helio_viewport}`,
  `ai/tools/{objects,classes}.rs`, `workspace/panels/properties.rs`, tests
* `ui_scene_inspector`: `utils/{detail,builtins}.rs`, `tests.rs`
* `pulsar_game` (`camera_selection.rs`, `scripts.rs`, `scripting`), `pulsar_world_registry` (`object_feed.rs`,
  `instances.rs`, bench, test), `pulsar_class` (`world.rs`, test), `helio_component/static_move_watch.rs`,
  `pulsar_package` tests

Plugin repositories (`plugins/vendor/*`):

* physics: `runtime.rs`, `behavior.rs`, `components/skeletal_rig.rs`, `runtime/writeback_bench.rs`
* physics2d: `sim.rs`, `character.rs`; character: `lib.rs`
* skm_editor: `editor/src/{editor,core,rendering,ui_components,anim_editors}`, `component/src/{notifies,phase3_tests}.rs`
  (it has its own `Transform` in `skeletal_assets`: check which one each site means).
  `component/src/component.rs:1181` uses `query::<&mut AnimationComponent>` and needs `query_mut`
* voxel `component/src/presets.rs`; splines (component, editor, test); meshes (component `ray_scene.rs`,
  `import/rig.rs`, editor, tests); lights, foliage, fog, post, sky, water, sprites, decals, particles, portals,
  ui_editor (level editor files and tests)
* `plugins/installed/tests`

Users of the previous `SharedPlain` API (it wrote bare components): `pulsar_state_sync/tests/scenedb_shared.rs`,
`physics_plugin/src/runtime/shared_micro.rs`. Insert `SharedCell::new(v)` and use
`write::<SharedCell<V>>` / `read::<SharedCell<V>>`.
